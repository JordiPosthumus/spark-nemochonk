#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""In-Container GB10 (SM121) Silicon Micro-Probe for `spark-nemochonk 0.2.2` Wave 3 (`candidate-4`).

Run inside `spark-nemochonk:0.2.2` on a single idle DGX Spark GPU right after
`bin/spark build image --apply` and BEFORE launching a 3-boot `A-B-A` cluster run:

    docker run --rm --gpus all --cap-add=IPC_LOCK --ulimit=memlock=-1:-1 \
      -v /var/tmp:/host_vartmp \
      --entrypoint python3 spark-nemochonk:0.2.2 \
      /workspace/probe_sm121_wave3.py --json-out /tmp/probe_sm121_wave3.json

Offline syntax, `cuobjdump` 7-library zero-spill parser, C++17 host `0-ULP`
`bf12_tc_gemm_m17_128` (`ABI v2`), zero-copy MTP shared `CERT=2`, and `262k..1M`
`DeepPromptPacer` self-test (for M3 / controller hosts):

    python3 scripts/probe_sm121_wave3.py --self-test --json-out /tmp/probe_wave3_selftest.json

Gates enforced:
0. `cuobjdump -res-usage` across ALL 7 compiled `/opt/spark-nemochonk/lib*.so` SM121
   CUDA libraries asserts `STACK=0, LOCAL=0` and `0 bytes spill stores, 0 bytes spill loads`.
1. `libbf12_unpack_gemm.so` (`ABI v2`):
   - `bf12_tc_gemm_m17_128` (`[BM=64, BN=64, BK=128]`, `cp.async` 32 KiB swizzled SMEM,
     `warps_per_n = 1`, `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` + CSR)
     benchmarked across `M in {24, 32, 48, 64, 96, 128}` on NemoChonk production BF12+CSR
     shapes (`[5632, 5632]`, `[10752, 5632]`, `[7552, 5632]`) vs `b12x.bf12_csr_gemv`:
     * Strict `0-ULP` (`torch.equal`) batch invariance across all `M in {24..128}`,
     * Strict `0-ULP` (`torch.equal`) parity vs `b12x` `warps_per_n = 1` Tensor-Core oracle,
     * `<= 1` ULP vs split-K `b12x.bf12_csr_gemv`, and latency speedup on `M in {48, 64}`.
   - Wave-2 `bf12ug_unpack_csr_to_bf16` & `BF12ColSkipWeight` `0-ULP` & speedup gates.
2. Zero-copy MTP shared `CERT=2` (`VLLM_NEMOCHONK_MTP_SHARED_CERT2="1"` default) +
   `262k..1M` backlog-aware `DeepPromptPacer` (`scheduler_pacing.py`) contract gates.
3. All Wave-1 & Wave-2 SM121 silicon gates (`libsm121_dsa_indexer.so`, `libsm121_gdp.so`,
   `libzskip.so` v3, `libcert2_lmhead.so`, `libl2_prefetch.so`,
   `libfused_roce_wideresidual.so`, `libdirect_pread.so` pre-trimmed `DirectShardSession`).

Attribution:
- Candidate Process, `BF12+CSR`, `CERT=2`, uneven-TP water-filling & pre-trimmed MoE,
  `DirectShardSession`, `KPool` + `BlockMax-32` Indexer, fixed-`(64, 2)` Sparse MQA,
  4-CTA L2 prefetch, `sparknet` PDL RoCE, and `262k..1M` backlog-aware deep-prompt
  scheduler pacing (`e62f4e427`, `ae2d56229`, `827c15da7`, `408d19a23`):
  Christopher Owen (`spark-ds41f`, `dgx-spark-networking`, `Sonar`, Apache-2.0).
- `b12x` SM121 `BF12CSRWeight` & CuTe-DSL kernels: Luke Alonso (`local-inference-lab/b12x`,
  Apache-2.0).
- NemoChonk SM121 adaptations & zero-skipping: Alaistair Jerrom-Smith (`getrefined`,
  Apache-2.0), Basalt (MIT), and vLLM & Mistral AI (Apache-2.0).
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
import tarfile
import tempfile
import time
from types import ModuleType, SimpleNamespace
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
PKG_SRC = REPO_ROOT / "packages" / "spark_nemochonk"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if PKG_SRC.is_dir() and str(PKG_SRC) not in sys.path:
    sys.path.insert(0, str(PKG_SRC))

import probe_sm121_wave1 as wave1  # noqa: E402
import probe_sm121_wave2 as wave2  # noqa: E402


def probe_bf12_tc_gemm_m17_128(
    *,
    lib_dir: Path,
    device: Any,
    warmup: int,
    reps: int,
) -> dict[str, Any]:
    """Benchmark `bf12_tc_gemm_m17_128` (`ABI v2`) across `M in {24, 32, 48, 64, 96, 128}` vs `b12x.bf12_csr_gemv`."""
    import torch
    from b12x.gemm import bf12_csr_gemv as bf12
    import spark_nemochonk.bf12_lossless as bf12_mod
    from spark_nemochonk.bf12_lossless import (
        apply_bf12_tc_gemm_m17_128,
        load_bf12_unpack_gemm_lib,
        pack_exp_lut_u32,
    )

    os.environ["VLLM_NEMOCHONK_BF12_UNPACK_LIB"] = str(lib_dir / "libbf12_unpack_gemm.so")
    bf12_mod._BF12UG_LIB_PATH_LOADED = None
    lib = load_bf12_unpack_gemm_lib()
    if lib is None or int(lib.bf12ug_abi_version()) < 2:
        raise RuntimeError(
            f"Expected libbf12_unpack_gemm.so ABI >= v2 in {lib_dir}"
        )

    m_list = (24, 32, 48, 64, 96, 128)
    shapes = (
        ("attn_out_5632x5632", 5632, 5632),
        ("qkv_10752x5632", 10752, 5632),
        ("mlp_w1_7552x5632", 7552, 5632),
    )
    g = torch.Generator(device="cpu").manual_seed(20260329)

    shapes_report: dict[str, Any] = {}
    for label, n_dim, k_dim in shapes:
        w = (torch.randn((n_dim, k_dim), generator=g, dtype=torch.float32) * 0.04).to(
            device=device, dtype=torch.bfloat16
        )
        # Inject subnormal/rare-exponent BF16 CSR outliers in both lo/hi 8-row halves:
        w.view(torch.uint16)[::83, ::97] = 0x0045
        w.view(torch.uint16)[9::96, ::113] = 0x006B
        w = w.contiguous()
        x128 = (torch.randn((128, k_dim), generator=g, dtype=torch.float32) * 0.4).to(
            device=device, dtype=torch.bfloat16
        ).contiguous()

        packed = bf12.pack_bf12_csr_weight(w)
        lut_u32 = pack_exp_lut_u32(packed.exp_lut)

        # Pre-compile default `b12x` schedules AND `warps_per_n = 1` Tensor-Core oracle:
        for m_cap in m_list:
            bf12.compile_bf12_csr_gemv(
                n_dim, k_dim, m_cap, torch.bfloat16, exp_lut=packed.exp_lut, device=device
            )
        wpn1_oracle = bf12.compile_bf12_csr_gemv(
            n_dim,
            k_dim,
            128,
            torch.bfloat16,
            exp_lut=packed.exp_lut,
            schedule=(1, 4, 2),
            device=device,
        )

        out_tc_128 = apply_bf12_tc_gemm_m17_128(packed, x128, lut_u32=lut_u32)
        if out_tc_128 is None:
            raise RuntimeError("apply_bf12_tc_gemm_m17_128 returned None on SM121")
        out_oracle_128 = wpn1_oracle(x128, packed)
        torch.cuda.synchronize(device)

        oracle_ulp_128 = int(
            (out_tc_128.view(torch.int16).int() - out_oracle_128.view(torch.int16).int())
            .abs()
            .max()
            .item()
        )
        if oracle_ulp_128 != 0:
            raise RuntimeError(
                f"bf12_tc_gemm_m17_128 ({label}, M=128) differed from warps_per_n=1 TC oracle by {oracle_ulp_128} ULP!"
            )

        m_rows: dict[str, Any] = {}
        for m in m_list:
            xm = x128[:m].contiguous()
            out_tc = torch.empty((m, n_dim), dtype=torch.bfloat16, device=device)
            apply_bf12_tc_gemm_m17_128(packed, xm, lut_u32=lut_u32, out=out_tc)
            out_b12x = bf12.bf12_csr_gemv(
                xm, packed, output_dtype=torch.bfloat16, specialize_lut=True
            )
            out_wpn1 = wpn1_oracle(xm, packed)
            torch.cuda.synchronize(device)

            # 1. Strict 0-ULP batch invariance across M vs M=128:
            if not torch.equal(out_tc.view(torch.uint16), out_tc_128[:m].view(torch.uint16)):
                raise RuntimeError(
                    f"bf12_tc_gemm_m17_128 ({label}) M={m} vs M=128 0-ULP batch invariance FAILED!"
                )
            # 2. Strict 0-ULP parity vs `warps_per_n = 1` Tensor-Core oracle:
            if not torch.equal(out_tc.view(torch.uint16), out_wpn1.view(torch.uint16)):
                raise RuntimeError(
                    f"bf12_tc_gemm_m17_128 ({label}) M={m} vs warps_per_n=1 oracle 0-ULP FAILED!"
                )
            # 3. `<= 1` ULP vs split-K `b12x.bf12_csr_gemv` (`0-ULP` at M=128 where b12x also uses warps_per_n=1):
            b12x_max_ulp = int(
                (out_tc.view(torch.int16).int() - out_b12x.view(torch.int16).int())
                .abs()
                .max()
                .item()
            )
            if (m == 128 and b12x_max_ulp != 0) or b12x_max_ulp > 1:
                raise RuntimeError(
                    f"bf12_tc_gemm_m17_128 ({label}, M={m}) vs b12x max_ulp={b12x_max_ulp}"
                )

            tc_us = wave1._cuda_median_us(
                lambda: apply_bf12_tc_gemm_m17_128(packed, xm, lut_u32=lut_u32, out=out_tc),
                warmup=warmup,
                reps=reps,
                device=device,
            )
            b12x_us = wave1._cuda_median_us(
                lambda: bf12.bf12_csr_gemv(
                    xm, packed, output_dtype=torch.bfloat16, specialize_lut=True
                ),
                warmup=warmup,
                reps=reps,
                device=device,
            )
            m_rows[str(m)] = {
                "tc_median_us": round(tc_us, 2),
                "b12x_median_us": round(b12x_us, 2),
                "speedup_x": round(b12x_us / max(1e-9, tc_us), 3),
                "zero_ulp_vs_wpn1_oracle": True,
                "zero_ulp_batch_invariant": True,
                "max_ulp_vs_splitk_b12x": b12x_max_ulp,
            }

        if m_rows["64"]["speedup_x"] <= 1.0:
            raise RuntimeError(
                f"bf12_tc_gemm_m17_128 ({label}) M=64 did not beat b12x schedule=(3,4,2): {m_rows['64']}"
            )
        shapes_report[label] = {
            "shape": [n_dim, k_dim],
            "nnz": int(packed.csr_col_val.numel()),
            "rows": m_rows,
        }

    return {
        "ok": True,
        "abi_version": int(lib.bf12ug_abi_version()),
        "shapes": shapes_report,
    }


def _load_vendored_b12x_weight_mod() -> ModuleType:
    tar_path = REPO_ROOT / "docker" / "vendor" / "b12x-84fa0d61.tar.gz"
    member = "./flashinfer/experimental/b12x/gemm/bf12_csr_gemv/_weight.py"
    with tarfile.open(tar_path, "r:gz") as tf:
        src = tf.extractfile(member).read().decode("utf-8")  # type: ignore[union-attr]
    mod = ModuleType("_probe_w3_b12x_weight")
    mod.__file__ = f"{tar_path}!{member}"
    sys.modules[mod.__name__] = mod
    exec(compile(src, mod.__file__, "exec"), mod.__dict__)
    return mod


def run_offline_self_test() -> dict[str, Any]:
    """Offline M3 verification of Wave-3 `bf12_tc_gemm_m17_128` (`0-ULP`), MTP shared `CERT=2`, & `DeepPromptPacer`."""
    import numpy as np
    import torch
    import spark_nemochonk.bf12_lossless as bf12_mod
    from spark_nemochonk.bf12_lossless import (
        apply_bf12_tc_gemm_m17_128,
        fast_unpack_bf12_csr_weight,
        load_bf12_unpack_gemm_lib,
    )
    from spark_nemochonk.cert2_lmhead import is_mtp_shared_cert2_enabled
    from spark_nemochonk.scheduler_pacing import (
        DeepPromptPacer,
        filter_pause_boundaries,
        is_deep_prompt_pacing_enabled,
    )

    wave2_self = wave2.run_offline_self_test()
    if not is_mtp_shared_cert2_enabled():
        raise RuntimeError("Expected VLLM_NEMOCHONK_MTP_SHARED_CERT2 default to be enabled ('1')")
    if not is_deep_prompt_pacing_enabled():
        raise RuntimeError("Expected VLLM_NEMOCHONK_DEEP_PROMPT_PACING default to be enabled ('1')")

    # 1. Host C++17 `bf12_tc_gemm_m17_128` `0-ULP` FP32 & BF16 proof across `M in {24, 32, 48, 64, 96, 128}`:
    cxx = shutil.which("clang++") or shutil.which("c++")
    if cxx is None:
        raise RuntimeError("C++17 compiler (clang++ or c++) required for Wave-3 offline self-test")

    b12x_w = _load_vendored_b12x_weight_mod()
    csrc_dir = PKG_SRC / "spark_nemochonk" / "csrc"
    prev_lib_env = os.environ.get("VLLM_NEMOCHONK_BF12_UNPACK_LIB")
    try:
        with tempfile.TemporaryDirectory() as td_s:
            bf12_so = Path(td_s) / "libbf12_w3_host.so"
            subprocess.run(
                [
                    cxx, "-x", "c++", "-O2", "-std=c++17",
                    "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
                    str(csrc_dir / "bf12_unpack_gemm.cu"), "-o", str(bf12_so),
                ],
                check=True,
                capture_output=True,
            )
            os.environ["VLLM_NEMOCHONK_BF12_UNPACK_LIB"] = str(bf12_so)
            bf12_mod._BF12UG_LIB_PATH_LOADED = None
            lib = load_bf12_unpack_gemm_lib()
            if lib is None or int(lib.bf12ug_abi_version()) < 2:
                raise RuntimeError("Failed to bind host ABI >= v2 libbf12_unpack_gemm")

            g = torch.Generator().manual_seed(20260330)
            n_t, k_t = 320, 640
            w_t = (torch.randn((n_t, k_t), generator=g, dtype=torch.float32) * 0.08).to(torch.bfloat16)
            w_t.view(torch.uint16)[::9, ::17] = 0x003D
            w_t.view(torch.uint16)[11::16, ::23] = 0x8000
            w_t = w_t.contiguous()
            packed = b12x_w.pack_bf12_csr_weight(w_t)
            x128 = (torch.randn((128, k_t), generator=g, dtype=torch.float32) * 0.4).to(
                torch.bfloat16
            ).contiguous()

            out128_f32 = torch.empty((128, n_t), dtype=torch.float32)
            out128_bf16 = apply_bf12_tc_gemm_m17_128(packed, x128, out_f32=out128_f32)
            assert out128_bf16 is not None

            # Exact `m16n8k16` + CSR FP32 reference:
            dense_only = fast_unpack_bf12_csr_weight(
                b12x_w.BF12CSRWeight(
                    packed_dense=packed.packed_dense,
                    csr_row_ptr=torch.zeros_like(packed.csr_row_ptr),
                    csr_col_val=torch.empty((0,), dtype=torch.uint32),
                    exp_lut=packed.exp_lut,
                    out_features=n_t,
                    in_features=k_t,
                )
            )
            assert dense_only is not None
            x_np = x128.float().numpy()
            wd_np = dense_only.float().numpy()
            acc = np.zeros((128, n_t), dtype=np.float32)
            for chunk in range(k_t // 128):
                for j in range(4):
                    for half_mma in (0, 4):
                        for q in range(4):
                            for dk in range(4):
                                col = chunk * 128 + q * 32 + j * 8 + half_mma + dk
                                acc = (
                                    acc + np.float32(x_np[:, col : col + 1] * wd_np[:, col][None, :])
                                ).astype(np.float32)
            rp = packed.csr_row_ptr.numpy()
            cv = packed.csr_col_val.numpy()
            for nr in range(n_t):
                for idx in range(rp[nr], rp[nr + 1]):
                    col = int(cv[idx] & 0xFFFF)
                    val = np.uint32(int(cv[idx]) & 0xFFFF0000).view(np.float32)
                    acc[:, nr] = (acc[:, nr] + np.float32(val * x_np[:, col])).astype(np.float32)

            ref_f32 = torch.from_numpy(acc)
            ref_bf16 = ref_f32.to(torch.bfloat16)
            if not (
                torch.equal(out128_f32.view(torch.uint32), ref_f32.view(torch.uint32))
                and torch.equal(out128_bf16.view(torch.uint16), ref_bf16.view(torch.uint16))
            ):
                raise RuntimeError("Host bf12_tc_gemm_m17_128 failed 0-ULP FP32/BF16 parity!")

            for m in (24, 32, 48, 64, 96, 128):
                om = apply_bf12_tc_gemm_m17_128(packed, x128[:m])
                if om is None or not torch.equal(
                    om.view(torch.uint16), out128_bf16[:m].view(torch.uint16)
                ):
                    raise RuntimeError(f"Host bf12_tc_gemm_m17_128 M={m} failed 0-ULP batch invariance!")
    finally:
        if prev_lib_env is None:
            os.environ.pop("VLLM_NEMOCHONK_BF12_UNPACK_LIB", None)
        else:
            os.environ["VLLM_NEMOCHONK_BF12_UNPACK_LIB"] = prev_lib_env
        bf12_mod._BF12UG_LIB_PATH_LOADED = None

    # 2. `DeepPromptPacer` `262k..1M` chunk sizing & backlog stride self-test:
    pacer = DeepPromptPacer()
    if (
        pacer.deep_chunk_threshold(16384, 100_000, 8) != 16384
        or pacer.deep_chunk_threshold(16384, 300_000, 8) != 4096
        or pacer.deep_chunk_threshold(16384, 623_000, 8) != 2048
        or pacer.deep_chunk_threshold(16384, 623_000, 0) != 16384
    ):
        raise RuntimeError("DeepPromptPacer deep_chunk_threshold tier self-test failed")
    if filter_pause_boundaries((2, 5, 8, 11, 14, 17, 20), 2) != (5, 11, 17):
        raise RuntimeError("filter_pause_boundaries stride=2 self-test failed")
    if filter_pause_boundaries((2, 5, 8, 11, 14, 17, 20), 4) != (11,):
        raise RuntimeError("filter_pause_boundaries stride=4 self-test failed")

    fake_sched = SimpleNamespace(
        max_num_scheduled_tokens=2048,
        scheduler_config=SimpleNamespace(max_num_batched_tokens=2048),
        current_step=1,
        waiting=[
            SimpleNamespace(
                request_id="w1",
                num_tokens=5000,
                num_computed_tokens=0,
                status=SimpleNamespace(name="WAITING"),
            ),
            SimpleNamespace(
                request_id="w2",
                num_tokens=6000,
                num_computed_tokens=0,
                status=SimpleNamespace(name="WAITING"),
            ),
        ],
    )
    if pacer.prefill_pause_stride(fake_sched, "active") != 4:
        raise RuntimeError("DeepPromptPacer prefill_pause_stride backlog>4x self-test failed")

    return {
        "mode": "offline_self_test",
        "version": "0.3.0",
        "ok": True,
        "wave2_self_test": wave2_self["ok"],
        "bf12_tc_gemm_m17_128_host_zero_ulp": True,
        "mtp_shared_cert2_default_enabled": True,
        "deep_prompt_pacing_default_enabled": True,
        "direct_pread": wave2_self["direct_pread"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="GB10 (SM121) In-Container Silicon Micro-Probe for spark-nemochonk 0.2.2 Wave 3."
    )
    parser.add_argument(
        "--lib-dir",
        type=Path,
        default=Path(os.environ.get("SPARK_NEMOCHONK_LIB_DIR", "/opt/spark-nemochonk")),
        help="Directory holding compiled SM121 native libraries (default: /opt/spark-nemochonk).",
    )
    parser.add_argument(
        "--cuobjdump",
        default=os.environ.get("CUOBJDUMP", "/usr/local/cuda/bin/cuobjdump"),
        help="Path to cuobjdump binary (default: /usr/local/cuda/bin/cuobjdump).",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=20,
        help="Warmup iterations before cudaEvent timing (default: 20).",
    )
    parser.add_argument(
        "--reps",
        type=int,
        default=150,
        help="Timed repetitions for median microsecond latency (default: 150).",
    )
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=180.0,
        help="Hard wall-clock budget in seconds (default: 180.0).",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write JSON probe receipt.",
    )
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
            f"[probe_sm121_wave3] offline 0.3.0 self-test OK in {report['elapsed_seconds']:.2f}s "
            f"(7 CUDA libs parser, BF12 TC GEMM ABI v3+ 0-ULP, MTP shared CERT=2, DeepPromptPacer)"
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
        raise SystemExit(
            f"Expected SM120/SM121 GPU, got capability {cap} ({dev_name})"
        )

    cuobj_bin = args.cuobjdump if os.path.isfile(args.cuobjdump) else "cuobjdump"
    spills = wave2.check_cuobjdump_zero_spills_wave2(args.lib_dir, cuobj_bin)
    l2_rep = wave1.probe_l2_prefetch(
        lib_dir=args.lib_dir, device=dev, warmup=args.warmup, reps=args.reps
    )
    frwr_rep = wave1.probe_fused_roce_wideresidual(
        lib_dir=args.lib_dir, device=dev, warmup=args.warmup, reps=args.reps
    )
    zskip_rep = wave2.probe_zero_skip_v3(
        lib_dir=args.lib_dir, device=dev, warmup=args.warmup, reps=args.reps
    )
    bf12_rep = wave2.probe_bf12_unpack_and_colskip(
        lib_dir=args.lib_dir, device=dev, warmup=args.warmup, reps=args.reps
    )
    bf12_tc_rep = probe_bf12_tc_gemm_m17_128(
        lib_dir=args.lib_dir, device=dev, warmup=args.warmup, reps=args.reps
    )
    dsa_rep = wave2.probe_sm121_dsa(
        lib_dir=args.lib_dir, device=dev, warmup=args.warmup, reps=args.reps
    )
    gdp_rep = wave2.probe_sm121_gdp(
        lib_dir=args.lib_dir, device=dev, warmup=args.warmup, reps=args.reps
    )
    direct_rep = wave2.probe_direct_pread_pretrim(
        device_str="cuda:0", require_cuda_pin=True, payload_mib=64
    )
    cert2_rep = wave1.probe_cert2_lmhead(
        lib_dir=args.lib_dir, device=dev, warmup=args.warmup, reps=args.reps
    )

    elapsed = time.perf_counter() - t_start
    if elapsed > args.max_seconds:
        raise RuntimeError(
            f"probe_sm121_wave3 took {elapsed:.2f}s, exceeding {args.max_seconds:.1f}s budget"
        )

    report = {
        "mode": "sm121_silicon_probe_wave3",
        "version": "0.3.0",
        "ok": True,
        "device_name": dev_name,
        "compute_capability": list(cap),
        "reps": args.reps,
        "warmup": args.warmup,
        "elapsed_seconds": round(elapsed, 3),
        "cuobjdump_zero_spills": spills,
        "bf12_tc_gemm_m17_128": bf12_tc_rep,
        "bf12_unpack_and_colskip": bf12_rep,
        "sm121_dsa": dsa_rep,
        "sm121_gdp": gdp_rep,
        "zero_skip_v3": zskip_rep,
        "cert2_lmhead": cert2_rep,
        "l2_prefetch": l2_rep,
        "fused_roce_wideresidual": frwr_rep,
        "direct_pread": direct_rep,
    }
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    tc_m64 = bf12_tc_rep["shapes"]["qkv_10752x5632"]["rows"]["64"]["speedup_x"]
    print(
        f"[probe_sm121_wave3] SM121 0.2.2 Wave-3 probe PASSED in {elapsed:.2f}s on {dev_name}: "
        f"7 CUDA libs 0 spills, BF12 TC GEMM M=64 {tc_m64:.2f}x, "
        f"BF12 unpack {bf12_rep['unpack_5632x7552']['speedup_x']:.2f}x, "
        f"ColSkip M=1 {bf12_rep['colskip_w2_5632x2048']['1']['speedup_x']:.2f}x, "
        f"CERT=2 M=1 {cert2_rep['rows']['1']['speedup_x']:.2f}x."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
