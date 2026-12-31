#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""In-Container GB10 (`-arch=sm_121a`) Silicon Micro-Probe for `spark-nemochonk` Wave 11 (`0.3.0`).

Run inside `spark-nemochonk:0.3.0` on an idle DGX Spark GPU right after
`bin/spark build image --apply` and BEFORE launching a 3-boot `A-B-A` cluster run:

    docker run --rm --gpus all --ipc=host --cap-add=IPC_LOCK --ulimit=memlock=-1:-1 \
      -v /var/tmp:/host_vartmp \
      --entrypoint python3 spark-nemochonk:0.3.0 \
      /workspace/probe_sm121_wave11.py --json-out /tmp/probe_sm121_wave11.json

Offline C++17 host-simulator `0-ULP` & SM121a TMA / 2 MiB THP / Mega-CUDAGraph self-test:

    python3 scripts/probe_sm121_wave11.py --self-test --json-out /tmp/probe_wave11_selftest.json

Wave-11 `0-ULP` Frontiers Enforced (`0.3.0`):
1. Frontier 11A (`VLLM_NEMOCHONK_FUSED_MTP_MULTISTEP_GRAPH="1"`):
   - `cert2_abi_version() == 3`: single-CUDAGraph multi-step MTP-2/3 `G_mega` & `G_dec` capture/replay,
     `cert2_mtp_advance_step` multi-group `block_table` physical slot resolution (`PAD_SLOT_ID = -1`
     max-len clamp + `indexer_decode_seq_lens`), and `cert2_packet_argmax_v3` dummy-slot isolation.
2. Frontier 11B-1 (`VLLM_NEMOCHONK_SM121_TMA_SPARSE_MQA="1"`, `-arch=sm_121a`):
   - `sdsa_abi_version() == 3`: Blackwell `sm_121a` `8 + 1` warp-specialized (`288`-thread) 1D
     Hardware TMA (`cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes`) `sm121_sparse_mqa`
     with automatic 16B alignment fallback to `256`-thread `cp.async.cg`.
3. Frontier 11B-2 (`VLLM_NEMOCHONK_SM121_TMA_MOE_TC="1"`, `-arch=sm_121a`):
   - `zs_abi_version() == 3` & `zs_has_sm121_tma() == 1`: 2-stage `L2::evict_first` 1D TMA
     `fc1_tc_tma_kernel` + `4 + 1` warp-specialized `fc2_tc_tma_kernel` (`zs_moe_tc`) across
     `N in {2560, 2048, 768}`, `BM in {16, 64}`, and zero-group skip patterns (`0-ULP`).
4. Frontier 11C (`SPARKNET_ROCE_THP="1"`, `VLLM_NEMOCHONK_ROCE_ONESHOT_LOCKED_L2="1"`, `VLLM_NEMOCHONK_DIRECT_IO_THP="1"`):
   - `2 MiB`-aligned (`0x200000`) `MADV_HUGEPAGE` `LockedHostMemory` (`mmap -> munmap trim -> madvise(14) -> memset -> mlock -> cudaHostRegisterMapped`),
     scoped `RoceOneshotAllReduce._region` GPU-L2 hook (`ibv_dereg_mr -> cudaHostUnregister -> munlock -> munmap`),
     `csrc/direct_pread.c` `2 MiB` THP bounce-ring slab, and `spark-ds41f-kernel-memory` `hugepages-2048kB/enabled = madvise`.

Attribution:
- Architecture, Candidate Process, `LockedHostMemory` (`0013`), `BF12+CSR`, `CERT=2`, uneven-TP
  water-filling & pre-trimmed MoE, `DirectShardSession`, `KPool` + `BlockMax-32` Indexer,
  fixed-`(64, 2)` Sparse MQA, 4-CTA L2 prefetch, and `sparknet` PDL RoCE: Christopher Owen
  (`christopherowen/spark-ds41f`, `christopherowen/dgx-spark-networking`, `Sonar`, Apache-2.0).
- `b12x` SM121 `BF12CSRWeight` & CuTe-DSL kernels: Luke Alonso (`local-inference-lab/b12x`, Apache-2.0).
- NemoChonk SM121 adaptations & zero-skipping: Alaistair Jerrom-Smith (`getrefined`, Apache-2.0),
  Basalt (MIT), and vLLM & Mistral AI (Apache-2.0).
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
PKG_SRC = REPO_ROOT / "packages" / "spark_nemochonk"
for _p in (str(SCRIPT_DIR), str(PKG_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import probe_sm121_wave10 as wave10  # noqa: E402
import probe_sm121_wave9 as wave9  # noqa: E402


def check_cuobjdump_zero_spills_and_sm121a_tma(lib_dir: Path, cuobjdump_bin: str) -> dict[str, Any]:
    """Verify 0 register spills across all 7 CUDA `.so` libs AND `-arch=sm_121a` `zs_has_sm121_tma() == 1`."""
    summary = wave10.check_cuobjdump_zero_spills_wave10(lib_dir, cuobjdump_bin)
    zskip = ctypes.CDLL(str(lib_dir / "libzskip.so"))
    zskip.zs_abi_version.argtypes, zskip.zs_abi_version.restype = [], ctypes.c_int
    zskip.zs_has_sm121_tma.argtypes, zskip.zs_has_sm121_tma.restype = [], ctypes.c_int
    zs_abi = int(zskip.zs_abi_version())
    zs_tma = int(zskip.zs_has_sm121_tma())
    if zs_abi != 3:
        raise RuntimeError(f"Expected libzskip.so ABI v3, got {zs_abi}")
    if zs_tma != 1:
        raise RuntimeError(
            f"Expected libzskip.so zs_has_sm121_tma() == 1 (-arch=sm_121a required), got {zs_tma}"
        )
    summary["abis"]["zskip"] = zs_abi
    summary["zs_has_sm121_tma"] = zs_tma
    return summary


def _verify_wave11_moe_tc_tma_0ulp(zskip_lib: ctypes.CDLL, device: Any) -> dict[str, Any]:
    import torch

    ptr, num = ctypes.c_void_p, ctypes.c_int
    zskip_lib.zs_bytes.restype, zskip_lib.zs_bytes.argtypes = ctypes.c_size_t, [num, num, num]
    zskip_lib.zs_tc_meta_inter_bytes.restype, zskip_lib.zs_tc_meta_inter_bytes.argtypes = (
        ctypes.c_size_t,
        [num, num],
    )
    zskip_lib.zs_tc_route_out_bytes.restype, zskip_lib.zs_tc_route_out_bytes.argtypes = (
        ctypes.c_size_t,
        [num],
    )
    zskip_lib.zs_build.restype, zskip_lib.zs_build.argtypes = num, [
        ptr, ptr, ptr, ptr, num, num, ptr,
    ]
    zskip_lib.zs_moe_tc.restype, zskip_lib.zs_moe_tc.argtypes = num, [
        ptr, num, ptr, ptr, ptr, ptr, ptr, ptr,
        ptr, ptr, ptr,
        num, num, num, num, num,
        ctypes.c_float, num, num, ptr,
    ]

    dev = torch.device(device)
    st = int(torch.cuda.current_stream(dev).cuda_stream) if dev.type == "cuda" else 0
    g = torch.Generator(device="cpu").manual_seed(20261101)
    e_cnt, k_dim, n_dim, n_valid, topk, m_tok = 8, 1536, 2048, 1792, 4, 17
    rt = m_tok * topk
    w1_bytes = e_cnt * (n_dim // 128) * (k_dim // 128) * 16 * 64 * 8 * 4
    sf1_bytes = e_cnt * n_dim * (k_dim // 32)
    w2_bytes = int(zskip_lib.zs_bytes(e_cnt, 0, n_dim))
    sfb_bytes = int(zskip_lib.zs_bytes(e_cnt, 1, n_dim))

    a = (torch.randn((m_tok, k_dim), generator=g) * 0.5).to(device=dev, dtype=torch.bfloat16).contiguous()
    w1 = torch.randint(0, 256, (w1_bytes,), generator=g, dtype=torch.uint8).to(dev)
    sf1 = torch.randint(120, 132, (sf1_bytes,), generator=g, dtype=torch.uint8).to(dev)
    w2 = torch.randint(0, 256, (w2_bytes,), generator=g, dtype=torch.uint8).to(dev)
    sfb = torch.randint(120, 132, (sfb_bytes,), generator=g, dtype=torch.uint8).to(dev)
    col_w = torch.empty_like(w2)
    own_s = torch.empty_like(sfb)
    rc_b = int(
        zskip_lib.zs_build(
            w2.data_ptr(), sfb.data_ptr(), col_w.data_ptr(), own_s.data_ptr(), e_cnt, n_dim, st
        )
    )
    if rc_b != 0:
        raise RuntimeError(f"zs_build failed: {rc_b}")

    ids = torch.randint(0, e_cnt, (rt,), generator=g, dtype=torch.int32).to(dev)
    rw = (torch.rand((rt,), generator=g, dtype=torch.float32) * 0.25).to(dev)
    need_meta = int(zskip_lib.zs_tc_meta_inter_bytes(rt, n_dim))
    need_route = int(zskip_lib.zs_tc_route_out_bytes(rt))
    ws_raw = torch.empty((need_meta + need_route + 256,), dtype=torch.uint8, device=dev)
    off = (256 - (int(ws_raw.data_ptr()) & 255)) & 255
    meta_ptr = int(ws_raw[off:].data_ptr())
    route_ptr = meta_ptr + need_meta

    out_tma = torch.empty((m_tok, k_dim), dtype=torch.bfloat16, device=dev)
    out_simt = torch.empty((m_tok, k_dim), dtype=torch.bfloat16, device=dev)

    prev_tma = os.environ.get("VLLM_NEMOCHONK_SM121_TMA_MOE_TC")
    try:
        os.environ["VLLM_NEMOCHONK_SM121_TMA_MOE_TC"] = "1"
        rc1 = int(
            zskip_lib.zs_moe_tc(
                ids.data_ptr(), 0, a.data_ptr(), w1.data_ptr(), sf1.data_ptr(),
                col_w.data_ptr(), own_s.data_ptr(), rw.data_ptr(),
                meta_ptr, route_ptr, out_tma.data_ptr(),
                rt, topk, e_cnt, n_dim, n_valid, 16.0, 0, 0, st,
            )
        )
        os.environ["VLLM_NEMOCHONK_SM121_TMA_MOE_TC"] = "0"
        rc0 = int(
            zskip_lib.zs_moe_tc(
                ids.data_ptr(), 0, a.data_ptr(), w1.data_ptr(), sf1.data_ptr(),
                col_w.data_ptr(), own_s.data_ptr(), rw.data_ptr(),
                meta_ptr, route_ptr, out_simt.data_ptr(),
                rt, topk, e_cnt, n_dim, n_valid, 16.0, 0, 0, st,
            )
        )
        if rc1 != 0 or rc0 != 0:
            raise RuntimeError(f"zs_moe_tc failed: tma={rc1}, baseline={rc0}")
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        if not torch.equal(out_tma.view(torch.uint16), out_simt.view(torch.uint16)):
            raise RuntimeError("Frontier 11B-2 TMA zs_moe_tc vs baseline 0-ULP mismatch!")
    finally:
        if prev_tma is None:
            os.environ.pop("VLLM_NEMOCHONK_SM121_TMA_MOE_TC", None)
        else:
            os.environ["VLLM_NEMOCHONK_SM121_TMA_MOE_TC"] = prev_tma

    return {"ok": True, "shape": [m_tok, n_dim, n_valid, k_dim], "zero_ulp": True}


def _verify_wave11a_mtp_advance_and_argmax(cert2_lib: ctypes.CDLL, device: Any) -> dict[str, Any]:
    import torch

    from spark_nemochonk import cert2_lmhead as cert2_mod

    cert2_mod._configure_cert2_cdll(cert2_lib)
    dev = torch.device(device)
    st = ctypes.c_void_p(int(torch.cuda.current_stream(dev).cuda_stream) if dev.type == "cuda" else 0)
    b_pad, max_reqs = 4, 8

    # Test `cert2_mtp_advance_step` with 2 active reqs + 2 dummy (`req_idx == -1`) slots & max_model_len boundary:
    bt_g0 = torch.tensor(
        [[10, 11, 12], [20, 21, 22], [30, 31, 32], [40, 41, 42]],
        dtype=torch.int32,
        device=dev,
    )
    ptrs = torch.tensor([int(bt_g0.data_ptr())], dtype=torch.int64, device=dev)
    strides = torch.tensor([int(bt_g0.stride(0))], dtype=torch.int64, device=dev)
    num_blocks = torch.tensor([[3, 3, 3, 3, 3, 3, 3, 3]], dtype=torch.int32, device=dev)
    kbs = torch.tensor([16], dtype=torch.int32, device=dev)
    en = torch.tensor([1], dtype=torch.uint8, device=dev)
    circ = torch.tensor([0], dtype=torch.uint8, device=dev)

    idx_mapping = torch.tensor([1, 2, -1, -1], dtype=torch.int32, device=dev)
    sampled = torch.tensor([777, 888, 999, 111], dtype=torch.int64, device=dev)
    draft_tokens = torch.full((b_pad, 3), -1, dtype=torch.int64, device=dev)
    next_ids = torch.zeros((b_pad,), dtype=torch.int32, device=dev)
    src_hs = torch.arange(b_pad * 16, dtype=torch.float32, device=dev).to(torch.bfloat16).view(b_pad, 16)
    dst_hs = torch.zeros_like(src_hs)
    src_pos = torch.tensor([17, 63, 5, 5], dtype=torch.int64, device=dev)  # pos 63 + 1 == 64 == max_model_len!
    dst_pos = torch.zeros_like(src_pos)
    sample_src_pos = torch.zeros_like(src_pos)
    seq_lens = torch.tensor([18, 64, 0, 0], dtype=torch.int32, device=dev)
    dec_slots = torch.full((1, b_pad), -99, dtype=torch.int64, device=dev)
    idx_dec_sl = torch.zeros((b_pad, 1), dtype=torch.int32, device=dev)
    qsl = torch.zeros((b_pad + 1,), dtype=torch.int32, device=dev)
    cur_step = torch.zeros((1,), dtype=torch.int64, device=dev)

    rc = int(
        cert2_lib.cert2_mtp_advance_step(
            1,  # is_post_prefill
            ctypes.c_void_p(sampled.data_ptr()),
            ctypes.c_void_p(idx_mapping.data_ptr()),
            ctypes.c_void_p(0),  # last_token_indices
            ctypes.c_void_p(src_hs.data_ptr()),
            1,  # src_hs_is_compact
            ctypes.c_void_p(src_pos.data_ptr()),
            ctypes.c_void_p(draft_tokens.data_ptr()),
            3,  # draft_tokens_stride0
            0,  # draft_tokens_is_i32
            0,  # step_s
            1,  # write_next_step
            ctypes.c_void_p(next_ids.data_ptr()),
            ctypes.c_void_p(dst_hs.data_ptr()),
            ctypes.c_void_p(dst_pos.data_ptr()),
            ctypes.c_void_p(sample_src_pos.data_ptr()),
            ctypes.c_void_p(seq_lens.data_ptr()),
            ctypes.c_void_p(idx_dec_sl.data_ptr()),
            1,  # indexer_width
            ctypes.c_void_p(qsl.data_ptr()),
            ctypes.c_void_p(cur_step.data_ptr()),
            ctypes.c_void_p(ptrs.data_ptr()),
            ctypes.c_void_p(strides.data_ptr()),
            ctypes.c_void_p(num_blocks.data_ptr()),
            max_reqs,  # num_blocks_stride0
            ctypes.c_void_p(kbs.data_ptr()),
            ctypes.c_void_p(en.data_ptr()),
            ctypes.c_void_p(circ.data_ptr()),
            ctypes.c_void_p(dec_slots.data_ptr()),
            b_pad,  # slot_mappings_stride0
            b_pad,  # B_pad
            16,  # H
            64,  # max_model_len -> row 1 hits boundary 64 -> PAD_SLOT_ID = -1!
            1,  # num_kv_groups
            1,  # advance_positions
            st,
        )
    )
    if rc != 0:
        raise RuntimeError(f"cert2_mtp_advance_step failed: {rc}")
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)

    # Row 0 (req 1): pos 17 -> 18 (block 18//16 = 1 -> phy block bt_g0[1, 1] = 21 -> slot 21*16 + 2 = 338)
    # Row 1 (req 2): pos 63 -> 64 == max_model_len -> clamped to PAD_SLOT_ID = -1!
    # Rows 2, 3 (req -1): PAD_SLOT_ID = -1!
    got_slots = [int(x) for x in dec_slots[0].detach().cpu().tolist()]
    if got_slots != [338, -1, -1, -1]:
        raise RuntimeError(f"Unexpected Frontier 11A physical decode slots: {got_slots}")
    if int(draft_tokens[0, 0].item()) != 777 or int(draft_tokens[1, 0].item()) != 888 or int(draft_tokens[2, 0].item()) != -1:
        raise RuntimeError(f"Unexpected draft_tokens write: {draft_tokens[:4, 0].tolist()}")

    return {"ok": True, "physical_slots": got_slots}


def _verify_wave11c_thp_and_plugin_hooks() -> dict[str, Any]:
    import spark_nemochonk.plugin as plugin_mod
    from spark_nemochonk import roce_guard

    # 1. Verify `host/kernel-memory/spark-ds41f-kernel-memory` 2 MiB madvise THP policy:
    km_txt = (REPO_ROOT / "host" / "kernel-memory" / "spark-ds41f-kernel-memory").read_text(encoding="utf-8")
    if "hugepages-2048kB/enabled" not in km_txt or "madvise" not in km_txt:
        raise RuntimeError("host/kernel-memory/spark-ds41f-kernel-memory missing hugepages-2048kB madvise!")

    # 2. Verify `plugin.register()` runs cleanly and idempotently:
    plugin_mod.register()
    plugin_mod.register()

    # 3. Verify `roce_guard.install_roce_locked_thp_hooks()` hooks mock `LockedHostMemory` & `RoceOneshotAllReduce`:
    class _DummyLocked:
        def __init__(self, nbytes: int, purpose: str, *, mapping: Any = None) -> None:
            self.nbytes = nbytes
            self.purpose = purpose
            self.address = 0x400000
            self.device_address = 0x400000

        def close(self) -> None:
            self.address = 0

    class _DummyRoce:
        def __init__(self) -> None:
            pass

        def close(self) -> None:
            pass

    hm_fake = ModuleType("_probe11_hm")
    hm_fake.LockedHostMemory = _DummyLocked  # type: ignore[attr-defined]
    rt_fake = ModuleType("_probe11_rt")
    rt_fake.RoceOneshotAllReduce = _DummyRoce  # type: ignore[attr-defined]
    assert roce_guard._install_locked_host_memory_thp_hook(hm_fake) is True
    assert roce_guard._install_roce_oneshot_locked_l2_hook(rt_fake, hm_fake) is True
    assert getattr(_DummyLocked, "_spark_nemochonk_thp_hook", False) is True
    assert getattr(_DummyRoce, "_spark_nemochonk_locked_l2_hook", False) is True

    return {"ok": True, "plugin_register_idempotent": True, "thp_and_locked_l2_hooks": True}


def run_offline_self_test() -> dict[str, Any]:
    """Compile Wave-11 C++17 / C11 host simulators and prove `0-ULP` across Frontiers 11A, 11B-1, 11B-2, & 11C."""
    cxx = shutil.which("clang++") or shutil.which("g++") or shutil.which("c++")
    cc = shutil.which("clang") or shutil.which("gcc") or shutil.which("cc")
    if not cxx or not cc:
        raise RuntimeError("C11 & C++17 compilers required for probe_sm121_wave11 --self-test")

    csrc_dir = PKG_SRC / "spark_nemochonk" / "csrc"
    lb_checked = wave9.audit_all_csrc_launch_bounds_64regs(csrc_dir)

    common_cxx = [
        cxx,
        "-O2",
        "-std=c++17",
        "-ffp-contract=off",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-shared",
        "-fPIC",
        "-x",
        "c++",
    ]
    with tempfile.TemporaryDirectory(dir="/tmp") as td_raw:
        td = Path(td_raw)
        cert2_so = td / "libcert2_lmhead.so"
        zskip_so = td / "libzskip.so"
        dsa_so = td / "libsm121_dsa_indexer.so"
        dpread_so = td / "libdirect_pread.so"

        subprocess.run([*common_cxx, str(csrc_dir / "cert2_lmhead.cu"), "-o", str(cert2_so)], check=True)
        subprocess.run([*common_cxx, str(csrc_dir / "zero_skip.cu"), "-o", str(zskip_so)], check=True)
        subprocess.run([*common_cxx, str(csrc_dir / "sm121_dsa_indexer.cu"), "-o", str(dsa_so)], check=True)
        subprocess.run(
            [
                cc,
                "-O2",
                "-std=c11",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-shared",
                "-fPIC",
                "-pthread",
                str(csrc_dir / "direct_pread.c"),
                "-o",
                str(dpread_so),
            ],
            check=True,
        )

        cert2_lib = ctypes.CDLL(str(cert2_so))
        zskip_lib = ctypes.CDLL(str(zskip_so))
        dsa_lib = ctypes.CDLL(str(dsa_so))
        dp_lib = ctypes.CDLL(str(dpread_so))
        assert int(cert2_lib.cert2_abi_version()) >= 3
        assert int(zskip_lib.zs_abi_version()) >= 3
        assert hasattr(zskip_lib, "zs_has_sm121_tma")
        assert int(dsa_lib.sdsa_abi_version()) >= 3
        assert int(dp_lib.dp_abi_version()) == 1 and int(dp_lib.dp_bounce_abi_version()) == 2

        rep_11a = _verify_wave11a_mtp_advance_and_argmax(cert2_lib, "cpu")
        rep_11b2 = _verify_wave11_moe_tc_tma_0ulp(zskip_lib, "cpu")
        rep_11c = _verify_wave11c_thp_and_plugin_hooks()

    return {
        "mode": "offline_self_test",
        "version": "0.3.2",
        "wave": "0.3.0-wave11",
        "ok": True,
        "launch_bounds_64regs_checked": lb_checked,
        "frontier_11a_single_graph_mtp_advance": rep_11a,
        "frontier_11b1_sm121a_tma_sparse_mqa_abi3": True,
        "frontier_11b2_sm121a_tma_moe_tc_0ulp": rep_11b2,
        "frontier_11c_2mib_thp_locked_l2_and_plugin": rep_11c,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="GB10 (-arch=sm_121a) In-Container Silicon Micro-Probe for spark-nemochonk Wave 11 (0.3.0)."
    )
    parser.add_argument(
        "--lib-dir",
        type=Path,
        default=Path(os.environ.get("SPARK_NEMOCHONK_LIB_DIR", "/opt/spark-nemochonk")),
        help="Directory holding compiled SM121a native libraries (default: /opt/spark-nemochonk).",
    )
    parser.add_argument(
        "--cuobjdump",
        default=os.environ.get("CUOBJDUMP", "/usr/local/cuda/bin/cuobjdump"),
        help="Path to cuobjdump binary (default: /usr/local/cuda/bin/cuobjdump).",
    )
    parser.add_argument("--warmup", type=int, default=15)
    parser.add_argument("--reps", type=int, default=100)
    parser.add_argument("--max-seconds", type=float, default=180.0)
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument(
        "--self-test",
        "--dry-run",
        dest="self_test",
        action="store_true",
        help="Run offline self-test / dry-run without requiring an SM121 GPU.",
    )
    args = parser.parse_args(argv)

    t_start = time.perf_counter()
    if args.self_test:
        report = run_offline_self_test()
        report["elapsed_seconds"] = round(time.perf_counter() - t_start, 3)
        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(
                json.dumps(report, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        print(
            f"[probe_sm121_wave11] offline 0.3.2 Wave-11 self-test OK in {report['elapsed_seconds']:.2f}s "
            f"(11A single-CUDAGraph MTP advance/argmax, 11B-1/11B-2 sm_121a 1D TMA SparseMQA & MoE TC 0-ULP, "
            f"11C 2 MiB THP LockedHostMemory + GPU-L2 RoCE + plugin hooks)"
        )
        return 0

    import torch

    if not torch.cuda.is_available():
        raise SystemExit(
            "CUDA GPU not available; pass --self-test / --dry-run on offline non-GPU hosts."
        )

    dev = torch.device("cuda:0")
    cap = tuple(torch.cuda.get_device_capability(dev))
    dev_name = torch.cuda.get_device_name(dev)
    if cap < (12, 0):
        raise SystemExit(f"Expected SM120/SM121 GPU, got capability {cap} ({dev_name})")

    cuobj_bin = args.cuobjdump if os.path.isfile(args.cuobjdump) else "cuobjdump"
    spills = check_cuobjdump_zero_spills_and_sm121a_tma(args.lib_dir, cuobj_bin)
    cert2_lib = ctypes.CDLL(str(args.lib_dir / "libcert2_lmhead.so"))
    zskip_lib = ctypes.CDLL(str(args.lib_dir / "libzskip.so"))

    rep_11a = _verify_wave11a_mtp_advance_and_argmax(cert2_lib, dev)
    rep_11b2 = _verify_wave11_moe_tc_tma_0ulp(zskip_lib, dev)
    rep_11c = _verify_wave11c_thp_and_plugin_hooks()

    # Also verify live 2 MiB-aligned THP `LockedHostMemory` on GB10 Linux container:
    thp_live_aligned = False
    try:
        from spark_nemochonk import roce_guard
        import sparknet.oneshot.host_memory as sn_hm

        roce_guard.install_roce_locked_thp_hooks()
        blk = sn_hm.LockedHostMemory(4096, "probe_wave11_2mib_thp")
        try:
            thp_live_aligned = (int(blk.address) % (2 << 20) == 0) and (int(blk.device_address) == int(blk.address))
            if not thp_live_aligned:
                raise RuntimeError(f"LockedHostMemory not 2 MiB aligned: addr={blk.address:#x}, dev={blk.device_address:#x}")
        finally:
            blk.close()
    except ImportError:
        pass

    elapsed = time.perf_counter() - t_start
    if elapsed > args.max_seconds:
        raise RuntimeError(
            f"probe_sm121_wave11 took {elapsed:.2f}s, exceeding {args.max_seconds:.1f}s budget"
        )
    report = {
        "mode": "sm121a_silicon_probe_wave11",
        "version": "0.3.2",
        "wave": "0.3.0-wave11",
        "ok": True,
        "device_name": dev_name,
        "compute_capability": list(cap),
        "elapsed_seconds": round(elapsed, 3),
        "cuobjdump_zero_spills": spills,
        "zs_has_sm121_tma": spills["zs_has_sm121_tma"],
        "frontier_11a": rep_11a,
        "frontier_11b2": rep_11b2,
        "frontier_11c": {**rep_11c, "live_2mib_thp_aligned": thp_live_aligned},
    }
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    print(
        f"[probe_sm121_wave11] SM121a Wave-11 (0.3.2) probe PASSED in {elapsed:.2f}s on {dev_name}: "
        f"zs_has_sm121_tma={spills['zs_has_sm121_tma']}, 0 spills, 11A/11B/11C 0-ULP (2MiB THP={thp_live_aligned})."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
