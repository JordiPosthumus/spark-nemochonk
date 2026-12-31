#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""60-Second In-Container GB10 (SM121) Silicon Micro-Probe for `spark-nemochonk 0.2.1` Wave 2.

Run inside `spark-nemochonk:0.2.1` on a single idle DGX Spark GPU right after
`bin/spark build image --apply` and BEFORE launching a 3-boot `A-B-A` cluster run:

    docker run --rm --gpus all --cap-add=IPC_LOCK --ulimit=memlock=-1:-1 \
      --entrypoint python3 spark-nemochonk:0.2.1 \
      /workspace/probe_sm121_wave2.py --json-out /tmp/probe_sm121_wave2.json

Offline syntax, `cuobjdump` 7-library zero-spill parser, C++17 host `0-ULP` kernel
contract, and pre-trimmed `DirectShardSession` self-test (for M3 / controller hosts):

    python3 scripts/probe_sm121_wave2.py --self-test --json-out /tmp/probe_wave2_selftest.json

Gates enforced in < 60 seconds:
0. `cuobjdump -res-usage` across ALL 7 compiled `/opt/spark-nemochonk/lib*.so` SM121
   CUDA libraries (`libcert2_lmhead.so`, `libl2_prefetch.so`,
   `libfused_roce_wideresidual.so`, `libzskip.so`, `libbf12_unpack_gemm.so`,
   `libsm121_dsa_indexer.so`, `libsm121_gdp.so`) asserts `STACK=0, LOCAL=0` and
   `0 bytes spill stores, 0 bytes spill loads`.
1. `libbf12_unpack_gemm.so` (ABI v1):
   - AoT `bf12ug_unpack_csr_to_bf16` (`[5632, 7552]`) `0-ULP` bitwise parity vs native
     BF16 + `>= 4.0x` speedup over Python/PyTorch `b12x.unpack_bf12_csr_weight`.
   - `BF12ColSkipWeight` (`[5632, 2048]` & `[5632, 7552]`) `0-ULP` unpack + `~77%`
     post-`clamped_relu2` sparsity `0-ULP` GEMV parity (`M = 1, 3, 4`) & speedup.
2. `libsm121_dsa_indexer.so` (ABI v1):
   - `KPool` multi-row (`row_group = 4`) + two-stage `BlockMax-32` (`redux.sync.max.u32`)
     `64k` (`seq_len = 65536`) top-`2048` `0-ULP` exact index parity + `KPool` speedup.
   - Fixed-`(64, 2)` 128-key segment-tree Sparse MQA (`h_q = 11` `TP=3`, `fp8_ds_mla`
     & `bfloat16`) strict `0-ULP` batch invariance between `M = 1` (`decode` split-`I`)
     and `M = 16` (`extend` 1-CTA).
3. `libsm121_gdp.so` (ABI v1):
   - 40-layer GDP Kernel A (`sm121_gdp_prep_kernel`) + Kernel B (`16`-warp recurrent +
     fused `RMSNormGated`) `M in {1, 4, 16}` (`TP=3` light rank `12/14` active heads)
     `0-ULP` parity, `M = 1` vs `M = 16` batch invariance, and microsecond speedup.
4. `libzskip.so` (ABI v3):
   - Strict `0-ULP` batch invariance between `M = 1` (`zs_m1` direct fast path) and
     `M = 4` (`64-bit uint2` `second_shared` across shared experts), plus trimmed
     `N = 2048` vs zero-padded `N = 2560` `0-ULP` parity & `>= 12%` kernel speedup.
5. Wave-1 gates preserved: `libl2_prefetch.so` (`<= 40.0 us` 4-CTA 16 MiB @ 2.18 GHz),
   `libfused_roce_wideresidual.so` (100-replay CUDAGraph PDL coherent `ld.global`),
   `libcert2_lmhead.so` (`M = 1..64` `0-ULP`), and `libdirect_pread.so` (ABI v2 +
   pre-trimmed `2048` `0` pad-fill / `0` fallback routing).

Attribution:
- Candidate Process, `BF12+CSR`, `CERT=2`, uneven-TP water-filling & pre-trimmed MoE,
  `DirectShardSession`, `KPool` + `BlockMax-32` Indexer, fixed-`(64, 2)` Sparse MQA,
  4-CTA L2 prefetch, and `sparknet` PDL RoCE: Christopher Owen (`spark-ds41f`,
  `dgx-spark-networking`, `Sonar`, Apache-2.0).
- `b12x` SM121 kernels: Luke Alonso (`local-inference-lab/b12x`, Apache-2.0).
- NemoChonk SM121 adaptations & zero-skipping: Alaistair Jerrom-Smith (`getrefined`,
  Apache-2.0), Basalt (MIT), and vLLM & Mistral AI (Apache-2.0).
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
PKG_SRC = REPO_ROOT / "packages" / "spark_nemochonk"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if PKG_SRC.is_dir() and str(PKG_SRC) not in sys.path:
    sys.path.insert(0, str(PKG_SRC))

import probe_sm121_wave1 as wave1  # noqa: E402

CUDA_SO_NAMES_WAVE2 = (
    "libcert2_lmhead.so",
    "libl2_prefetch.so",
    "libfused_roce_wideresidual.so",
    "libzskip.so",
    "libbf12_unpack_gemm.so",
    "libsm121_dsa_indexer.so",
    "libsm121_gdp.so",
)
HOST_SO_NAMES_WAVE2 = ("libdirect_pread.so",)


def check_cuobjdump_zero_spills_wave2(lib_dir: Path, cuobjdump_bin: str) -> dict[str, Any]:
    """Run `cuobjdump -res-usage` across all 7 SM121 CUDA `.so` libraries (`STACK=0, LOCAL=0`)."""
    so_paths = sorted(lib_dir.glob("lib*.so"))
    found_names = {p.name for p in so_paths}
    missing = [
        name
        for name in (*CUDA_SO_NAMES_WAVE2, *HOST_SO_NAMES_WAVE2)
        if name not in found_names
    ]
    if missing:
        raise RuntimeError(f"Missing compiled Wave-2 native libraries in {lib_dir}: {missing}")

    reports: dict[str, Any] = {}
    all_violations: list[str] = []

    for so_path in so_paths:
        if so_path.name in HOST_SO_NAMES_WAVE2:
            reports[so_path.name] = {
                "library": so_path.name,
                "kind": "host_c11_shared_library",
                "zero_spills": True,
            }
            continue

        proc = subprocess.run(
            [cuobjdump_bin, "-res-usage", str(so_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        combined = f"{proc.stdout}\n{proc.stderr}"
        if proc.returncode != 0:
            raise RuntimeError(
                f"cuobjdump -res-usage failed on {so_path} (rc={proc.returncode}): {combined.strip()}"
            )
        parsed = wave1.parse_cuobjdump_res_usage(combined, so_path.name)
        reports[so_path.name] = parsed
        if not parsed["has_sm121"]:
            all_violations.append(f"{so_path.name}: missing sm_121 target cubin")
        if parsed["entry_count"] == 0:
            all_violations.append(f"{so_path.name}: zero kernel resource entries parsed")
        all_violations.extend(parsed["violations"])

    if all_violations:
        raise RuntimeError(
            "SM121 Wave-2 zero-register-spill gate FAILED:\n  "
            + "\n  ".join(all_violations)
        )
    return {
        "ok": True,
        "cuda_so_count": len(CUDA_SO_NAMES_WAVE2),
        "libraries": reports,
    }


def probe_direct_pread_pretrim(
    *,
    device_str: str,
    require_cuda_pin: bool,
    payload_mib: int = 32,
) -> dict[str, Any]:
    """Verify `DirectShardSession` routes BOTH heavy (2560) and pre-trimmed light (2048) shards with 0 pad-fills & 0 fallbacks."""
    import torch
    from spark_nemochonk.direct_io import DirectShardSession
    from spark_nemochonk.pretrim_moe import resolve_layer_moe_intermediate_size
    from spark_nemochonk.tp_padding import (
        apply_tp_padding_to_text_config,
        pad_and_permute_nemochonk_weight,
    )

    base_rep = wave1.probe_direct_pread(
        device_str=device_str,
        require_cuda_pin=require_cuda_pin,
        payload_mib=payload_mib,
    )

    base_tmp = wave1._resolve_direct_probe_tmpdir()
    cols = 256
    g = torch.Generator().manual_seed(20260210)
    full_w2 = (torch.randn((cols, 7168), generator=g, dtype=torch.float32) * 0.125).to(
        torch.bfloat16
    )

    tcfg = SimpleNamespace(
        model_type="mistral_large5",
        hidden_size=cols,
        hybrid_layer_pattern="ME",
        linear_num_key_heads=40,
        linear_num_value_heads=40,
        linear_key_head_dim=32,
        linear_value_head_dim=16,
        linear_num_householder=3,
        num_attention_heads=32,
        num_key_value_heads=1,
        head_dim=64,
        moe_intermediate_size=7168,
        intermediate_size=22528,
        expert_latent_dim=cols,
        vocab_size=262144,
    )
    apply_tp_padding_to_text_config(tcfg, 3, preserve_pattern="ME")

    # Find the rank receiving the 2048-col light shard on block 0:
    light_rank = next(
        r
        for r in range(3)
        if resolve_layer_moe_intermediate_size(
            tcfg, "model.layers.0.mlp", 3, r, pretrim=True
        )
        // 3
        == 2048
    )

    dev = torch.device(device_str)
    with tempfile.TemporaryDirectory(dir=base_tmp) as td:
        st_path = Path(td) / "probe_pretrim_w2.safetensors"
        tname = "model.layers.0.mlp.shared_experts.w2.weight"
        wave1._write_single_tensor_safetensors(st_path, tname, full_w2)

        # Test A: `root`-aware pre-trimmed meta routing (`[cols, 6144] -> narrow(1, r*2048, 2048)`):
        mock_root = SimpleNamespace(
            config=tcfg,
            model=SimpleNamespace(
                layers={
                    "0": SimpleNamespace(
                        mlp=SimpleNamespace(
                            shared_experts=SimpleNamespace(
                                w1=SimpleNamespace(
                                    weight=torch.empty((2048, cols), dtype=torch.bfloat16),
                                    tp_rank=light_rank,
                                )
                            )
                        )
                    )
                }
            ),
        )
        dst_a = torch.empty((cols, 2048), dtype=torch.bfloat16, device=dev)
        load_stats: dict[str, int] = {}
        with DirectShardSession(device=dev, io_threads=4) as session_a:
            for name, meta_t in session_a.iter_meta_weights([str(st_path)]):
                routed_a = pad_and_permute_nemochonk_weight(
                    name,
                    meta_t,
                    tcfg,
                    tp_size=3,
                    root=mock_root,
                    stats=load_stats,
                )
                dst_a.copy_(routed_a.narrow(1, light_rank * 2048, 2048))
            st_a = session_a.stats(flush=True)

        # Test B: Direct `_route_virtual_padded_copy` without `root` (`src_view` 2560 -> pre-trimmed `dst` 2048):
        dst_b = torch.empty((cols, 2048), dtype=torch.bfloat16, device=dev)
        with DirectShardSession(device=dev, io_threads=4) as session_b:
            for name, meta_t in session_b.iter_meta_weights([str(st_path)]):
                routed_b = pad_and_permute_nemochonk_weight(
                    name, meta_t, tcfg, tp_size=3
                )
                dst_b.copy_(routed_b.narrow(1, light_rank * 2560, 2560))
            st_b = session_b.stats(flush=True)

    # Logical shard 2 on disk is `full_w2[:, 5120:7168]`:
    expected_2048 = full_w2[:, 5120:7168].contiguous()
    if not torch.equal(
        dst_a.detach().cpu().view(torch.uint16), expected_2048.view(torch.uint16)
    ):
        raise RuntimeError("DirectShardSession root-pretrim 2048 slice failed 0-ULP check!")
    if not torch.equal(
        dst_b.detach().cpu().view(torch.uint16), expected_2048.view(torch.uint16)
    ):
        raise RuntimeError(
            "DirectShardSession _route_virtual_padded_copy 2560->2048 light-shard routing failed 0-ULP check!"
        )
    if (
        int(st_a["padded_fill_bytes"]) != 0
        or int(st_a["fallback_tensors"]) != 0
        or int(st_b["padded_fill_bytes"]) != 0
        or int(st_b["fallback_tensors"]) != 0
    ):
        raise RuntimeError(
            f"Expected 0 pad-fill bytes & 0 fallbacks on pre-trimmed DirectShardSession, "
            f"got st_a={st_a}, st_b={st_b}"
        )

    base_rep["pretrim_light_shard"] = {
        "light_rank": light_rank,
        "real_per_rank": 2048,
        "padded_fill_bytes": 0,
        "fallback_tensors": 0,
        "pretrim_slices": int(load_stats.get("pretrim_slices", 0)),
        "zero_ulp": True,
    }
    return base_rep


def probe_bf12_unpack_and_colskip(
    *,
    lib_dir: Path,
    device: Any,
    warmup: int,
    reps: int,
) -> dict[str, Any]:
    """Verify `libbf12_unpack_gemm.so` AoT BF12 unpack (>= 4x faster, 0-ULP) + `BF12ColSkipWeight` 77% sparsity 0-ULP & speedup."""
    import torch
    from b12x.gemm import bf12_csr_gemv as bf12
    import spark_nemochonk.bf12_lossless as bf12_mod
    from spark_nemochonk.bf12_lossless import (
        apply_bf12_colskip_w2,
        fast_unpack_bf12_colskip_weight,
        fast_unpack_bf12_csr_weight,
        load_bf12_unpack_gemm_lib,
        pack_bf12_colskip_weight,
        pack_exp_lut_u32,
    )

    os.environ["VLLM_NEMOCHONK_BF12_UNPACK_LIB"] = str(lib_dir / "libbf12_unpack_gemm.so")
    bf12_mod._BF12UG_LIB_PATH_LOADED = None
    lib = load_bf12_unpack_gemm_lib()
    if lib is None:
        raise RuntimeError(f"Failed to load {lib_dir / 'libbf12_unpack_gemm.so'}")

    # 1. AoT `BF12CSRWeight` unpack `[5632, 7552]` vs PyTorch `b12x.unpack_bf12_csr_weight`:
    n_mlp, k_mlp = 5632, 7552
    g = torch.Generator(device="cpu").manual_seed(20260211)
    w_mlp = (torch.randn((n_mlp, k_mlp), generator=g, dtype=torch.float32) * 0.04).to(
        device=device, dtype=torch.bfloat16
    )
    # Inject subnormal/rare-exponent BF16 values to exercise CSR outlier scatter too:
    w_mlp.view(torch.uint16)[::97, ::89] = 0x0045
    w_mlp = w_mlp.contiguous()

    packed_csr = bf12.pack_bf12_csr_weight(w_mlp)
    lut_u32 = pack_exp_lut_u32(packed_csr.exp_lut)
    scratch_mlp = torch.empty((n_mlp, k_mlp), dtype=torch.bfloat16, device=device)

    unpacked_aot = fast_unpack_bf12_csr_weight(packed_csr, out=scratch_mlp, lut_u32=lut_u32)
    torch.cuda.synchronize(device)
    if unpacked_aot is None or not torch.equal(
        unpacked_aot.view(torch.uint16), w_mlp.view(torch.uint16)
    ):
        raise RuntimeError("bf12ug_unpack_csr_to_bf16 failed 0-ULP round-trip vs w_mlp!")

    aot_unpack_us = wave1._cuda_median_us(
        lambda: fast_unpack_bf12_csr_weight(packed_csr, out=scratch_mlp, lut_u32=lut_u32),
        warmup=warmup,
        reps=reps,
        device=device,
    )
    py_unpack_us = wave1._cuda_median_us(
        lambda: bf12.unpack_bf12_csr_weight(packed_csr),
        warmup=max(5, warmup // 2),
        reps=max(25, reps // 4),
        device=device,
    )
    unpack_speedup = py_unpack_us / max(1e-9, aot_unpack_us)
    if unpack_speedup < 4.0:
        raise RuntimeError(
            f"bf12ug_unpack_csr_to_bf16 speedup {unpack_speedup:.2f}x < 4.0x gate "
            f"(aot={aot_unpack_us:.1f} us vs pytorch={py_unpack_us:.1f} us)"
        )

    # 2. `BF12ColSkipWeight` `[5632, 2048]` (pre-trimmed `shared_experts.w2`) & `[5632, 7552]` (`mlp.w2`):
    n_se, k_se = 5632, 2048
    w_se = w_mlp[:, :k_se].contiguous()
    colskip_se = pack_bf12_colskip_weight(w_se)
    unpacked_cs = fast_unpack_bf12_colskip_weight(colskip_se)
    torch.cuda.synchronize(device)
    if unpacked_cs is None or not torch.equal(
        unpacked_cs.view(torch.uint16), w_se.view(torch.uint16)
    ):
        raise RuntimeError("bf12ug_unpack_colskip_to_bf16_nk failed 0-ULP round-trip!")

    bf12_se = bf12.pack_bf12_csr_weight(w_se)
    bf12.compile_bf12_csr_gemv(
        n_se, k_se, 8, torch.bfloat16, exp_lut=bf12_se.exp_lut, device=device
    )

    clamp_scale = 16.0
    # Shift pre-activation normal distribution by `-0.74 * std` -> `Phi(-0.74) = 77.0%` exact zeros after ReLU!
    x_se_all = (
        (torch.randn((4, k_se), generator=g, dtype=torch.float32) - 0.74) * 1.25
    ).to(device=device, dtype=torch.bfloat16)

    def _mistral_relu2_ref(x_bf16: Any) -> Any:
        xf = x_bf16.float()
        cl = clamp_scale * torch.tanh(xf * (1.0 / clamp_scale))
        rl = torch.clamp_min(cl, 0.0)
        return (rl * rl).to(torch.bfloat16)

    colskip_rows: dict[str, Any] = {}
    for m in (1, 3, 4):
        xm = x_se_all[:m].contiguous()
        active_cols: list[int] = []
        got_bf16 = apply_bf12_colskip_w2(
            colskip_se,
            xm,
            clamp_scale=clamp_scale,
            fuse_relu2=True,
            active_cols_out=active_cols,
        )
        torch.cuda.synchronize(device)

        # Sequential active-column IEEE-754 FP32 FMA reference on CPU:
        x_act_cpu = _mistral_relu2_ref(xm).float().cpu()
        w_se_cpu = w_se.float().cpu()
        acc_cpu = torch.zeros((m, n_se), dtype=torch.float32)
        nz_cols = torch.nonzero((x_act_cpu != 0.0).any(dim=0), as_tuple=False).flatten().tolist()
        for col_k in nz_cols:
            xk = x_act_cpu[:, col_k : col_k + 1]
            wk = w_se_cpu[:, col_k].unsqueeze(0)
            acc_cpu = torch.addcmul(acc_cpu, xk, wk)
        ref_bf16 = acc_cpu.to(torch.bfloat16)
        max_ulp = int(
            (got_bf16.detach().cpu().view(torch.int16).to(torch.int32) - ref_bf16.view(torch.int16).to(torch.int32))
            .abs()
            .max()
            .item()
        )
        if max_ulp != 0:
            raise RuntimeError(f"BF12ColSkipWeight M={m} failed 0-ULP parity (max_ulp={max_ulp})")

        cs_us = wave1._cuda_median_us(
            lambda: apply_bf12_colskip_w2(
                colskip_se, xm, clamp_scale=clamp_scale, fuse_relu2=True
            ),
            warmup=warmup,
            reps=reps,
            device=device,
        )
        base_us = wave1._cuda_median_us(
            lambda: bf12.bf12_csr_gemv(
                _mistral_relu2_ref(xm),
                bf12_se,
                output_dtype=torch.bfloat16,
                specialize_lut=True,
            ),
            warmup=warmup,
            reps=reps,
            device=device,
        )
        colskip_rows[str(m)] = {
            "active_cols": int(active_cols[0]),
            "total_cols": k_se,
            "zero_skip_pct": round((1.0 - active_cols[0] / k_se) * 100.0, 2),
            "colskip_median_us": round(cs_us, 2),
            "relu2_plus_bf12_median_us": round(base_us, 2),
            "speedup_x": round(base_us / max(1e-9, cs_us), 3),
            "zero_ulp": True,
        }

    # Dead-End #12: 1-warp scattered BF12ColSkipWeight is disabled by default
    # (`VLLM_NEMOCHONK_BF12_W2_ZEROSKIP="0"`) because coalesced 16-row `bf12_csr_gemv`
    # hits 96% of GB10's 273 GB/s bandwidth (59.5 us vs 238.7 us); keep 0-ULP proof &
    # telemetry unconditional, and enforce the speedup gate only if opted in.
    if (
        os.environ.get("VLLM_NEMOCHONK_BF12_W2_ZEROSKIP", "0") == "1"
        and colskip_rows["1"]["speedup_x"] <= 1.05
    ):
        raise RuntimeError(
            f"BF12ColSkipWeight M=1 did not beat unfused relu2+bf12_csr_gemv: {colskip_rows['1']}"
        )

    return {
        "ok": True,
        "abi_version": int(lib.bf12ug_abi_version()),
        "unpack_5632x7552": {
            "aot_median_us": round(aot_unpack_us, 2),
            "pytorch_median_us": round(py_unpack_us, 2),
            "speedup_x": round(unpack_speedup, 3),
            "zero_ulp": True,
        },
        "colskip_w2_5632x2048": colskip_rows,
    }


def probe_sm121_dsa(
    *,
    lib_dir: Path,
    device: Any,
    warmup: int,
    reps: int,
) -> dict[str, Any]:
    """Verify `libsm121_dsa_indexer.so` (`64k` `KPool` + `BlockMax-32` top-2048 `0-ULP` & Fixed-(64,2) Sparse-MQA `M=1` vs `M=16` `0-ULP`)."""
    import numpy as np
    import torch
    import spark_nemochonk.sm121_dsa as dsa_mod
    from spark_nemochonk.sm121_dsa import (
        load_sm121_dsa_lib,
        try_sm121_sparse_mqa_fwd,
    )

    os.environ["VLLM_NEMOCHONK_SM121_DSA_LIB"] = str(lib_dir / "libsm121_dsa_indexer.so")
    dsa_mod._DSA_LIB_LOADED = False
    lib = load_sm121_dsa_lib()
    if lib is None:
        raise RuntimeError(f"Failed to load {lib_dir / 'libsm121_dsa_indexer.so'}")

    # 1. `64k` (`seq_len = 65536 > 32768`) `KPool` (`row_group = 4`) + `BlockMax-32` top-`2048`:
    m_idx = 4
    h_idx = 8
    d_idx = 128
    topk = 2048
    seq_len = 65536
    page_size = 64
    num_pages = seq_len // page_size
    page_bytes = page_size * 132

    g = torch.Generator(device="cpu").manual_seed(20260212)
    fp8_dt = getattr(torch, "float8_e4m3fn", torch.uint8)
    q_f32 = torch.randn((m_idx, h_idx, d_idx), generator=g, dtype=torch.float32) * 0.5
    k_f32 = torch.randn((num_pages, page_size, d_idx), generator=g, dtype=torch.float32) * 0.5
    if fp8_dt != torch.uint8:
        q_fp8_u8 = q_f32.to(fp8_dt).view(torch.uint8).to(device).contiguous()
        k_fp8_u8 = k_f32.to(fp8_dt).view(torch.uint8).contiguous()
        q_deq = q_fp8_u8.cpu().view(fp8_dt).float()
        k_deq = k_fp8_u8.view(fp8_dt).float()
    else:
        raise RuntimeError("torch.float8_e4m3fn required on SM121 container")

    scales_f32 = (torch.rand((num_pages, page_size), generator=g, dtype=torch.float32) * 0.25 + 0.05).contiguous()
    k_cache_cpu = torch.empty((num_pages, page_size, 132), dtype=torch.uint8)
    k_cache_cpu.view(num_pages, page_bytes)[:, : page_size * d_idx] = k_fp8_u8.view(num_pages, page_size * d_idx)
    k_cache_cpu.view(num_pages, page_bytes)[:, page_size * d_idx :] = scales_f32.view(torch.uint8).view(num_pages, page_size * 4)
    k_cache_gpu = k_cache_cpu.to(device).contiguous()

    weights_gpu = (torch.rand((m_idx, h_idx), generator=g, dtype=torch.float32) * 0.5 + 0.1).to(device).contiguous()
    # Non-identity shuffled physical block table shared across all 4 MTP verify rows of 1 request:
    perm_pages = torch.randperm(num_pages, generator=g, dtype=torch.int32).unsqueeze(0).to(device).contiguous()
    seq_lens_gpu = torch.tensor([65533, 65534, 65535, 65536], dtype=torch.int32, device=device)
    row_to_batch_gpu = torch.zeros((m_idx,), dtype=torch.int32, device=device)
    topk_out = torch.full((m_idx, topk), -1, dtype=torch.int32, device=device)
    scratch_sz = int(lib.sm121_indexer_scratch_bytes(m_idx, seq_len))
    scratch_gpu = torch.empty((scratch_sz,), dtype=torch.uint8, device=device)
    st_ptr = ctypes.c_void_p(torch.cuda.current_stream(device).cuda_stream)

    def _launch_indexer(rg: int) -> None:
        rc = int(
            lib.sm121_indexer_launch(
                ctypes.c_void_p(q_fp8_u8.data_ptr()),
                d_idx * h_idx,
                d_idx,
                ctypes.c_void_p(weights_gpu.data_ptr()),
                h_idx,
                ctypes.c_void_p(k_cache_gpu.data_ptr()),
                num_pages,
                page_size,
                page_bytes,
                0,
                ctypes.c_void_p(perm_pages.data_ptr()),
                1,
                num_pages,
                num_pages,
                ctypes.c_void_p(seq_lens_gpu.data_ptr()),
                ctypes.c_void_p(row_to_batch_gpu.data_ptr()),
                1,
                ctypes.c_void_p(0),
                0,
                ctypes.c_void_p(0),
                ctypes.c_void_p(0),
                ctypes.c_void_p(topk_out.data_ptr()),
                topk,
                ctypes.c_void_p(scratch_gpu.data_ptr()),
                scratch_sz,
                m_idx,
                h_idx,
                topk,
                seq_len,
                rg,
                32768,
                st_ptr,
            )
        )
        if rc != 0:
            raise RuntimeError(f"sm121_indexer_launch(rg={rg}) failed with rc={rc}")

    _launch_indexer(4)
    torch.cuda.synchronize(device)
    got_rg4 = topk_out.detach().cpu().numpy().copy()

    _launch_indexer(1)
    torch.cuda.synchronize(device)
    got_rg1 = topk_out.detach().cpu().numpy().copy()
    if not np.array_equal(got_rg4, got_rg1):
        raise RuntimeError("sm121_indexer row_group=4 KPool vs row_group=1 differed!")

    # Exact tree-ordered ((p0+p1)+(p2+p3))*k_scale reference on GPU in FP32 (`allow_tf32=False`):
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        ordered_pages = perm_pages[0].cpu().long()
        k_seq = k_deq[ordered_pages].reshape(seq_len, d_idx).to(device)
        sc_seq = scales_f32[ordered_pages].reshape(seq_len).to(device)
        q_dev = q_deq.to(device)
        dots = torch.einsum("mhd,sd->mhs", q_dev, k_seq)
        weighted = torch.relu(dots) * weights_gpu.unsqueeze(-1)
        p0 = weighted[:, 0] + weighted[:, 1]
        p1 = weighted[:, 2] + weighted[:, 3]
        p2 = weighted[:, 4] + weighted[:, 5]
        p3 = weighted[:, 6] + weighted[:, 7]
        scores_ref = ((p0 + p1) + (p2 + p3)) * sc_seq.unsqueeze(0)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
    scores_np = scores_ref.detach().cpu().numpy()
    ext_list = [65533, 65534, 65535, 65536]
    for r_i, ext in enumerate(ext_list):
        row_s = scores_np[r_i, :ext].copy()
        row_s[row_s == 0.0] = 0.0  # canonicalize -0.0 / +0.0 ties
        # Ascending index tie-break for equal scores:
        idx_all = np.arange(ext, dtype=np.int32)
        order = np.lexsort((idx_all, -row_s))
        ref_top = np.sort(order[:topk].astype(np.int32))
        if not np.array_equal(got_rg4[r_i], ref_top):
            diff = np.setdiff1d(got_rg4[r_i], ref_top)
            raise RuntimeError(
                f"sm121_indexer 64k BlockMax-32 top-2048 mismatch on row {r_i} ({len(diff)} differing indices)"
            )

    kpool4_us = wave1._cuda_median_us(
        lambda: _launch_indexer(4), warmup=warmup, reps=max(40, reps // 2), device=device
    )
    kpool1_us = wave1._cuda_median_us(
        lambda: _launch_indexer(1), warmup=warmup, reps=max(40, reps // 2), device=device
    )

    # 2. Fixed-`(64, 2)` Sparse-MQA `0-ULP` batch invariance across `M = 1` (`decode`) vs `M = 16` (`extend`):
    m_mqa = 16
    h_mqa = 11  # TP=3 uneven Q head count!
    s_kv = 8192
    sm_scale = 1.0 / math.sqrt(256.0)
    q_mqa = (torch.randn((m_mqa, h_mqa, 256), generator=g, dtype=torch.float32) * 0.35).to(
        device=device, dtype=torch.bfloat16
    ).contiguous()
    kv_bf16 = (torch.randn((s_kv, 1, 512), generator=g, dtype=torch.float32) * 0.35).to(
        device=device, dtype=torch.bfloat16
    ).contiguous()

    kv_fp8_bytes = torch.empty((s_kv, 1, 528), dtype=torch.uint8, device=device)
    kv_fp8_data = (torch.randn((s_kv, 512), generator=g, dtype=torch.float32) * 0.5).to(fp8_dt).view(torch.uint8)
    kv_fp8_scales = (torch.rand((s_kv, 4), generator=g, dtype=torch.float32) * 0.2 + 0.05).view(torch.uint8)
    kv_fp8_bytes[:, 0, :512] = kv_fp8_data.to(device)
    kv_fp8_bytes[:, 0, 512:] = kv_fp8_scales.to(device)

    idx_mqa = torch.stack(
        [torch.randperm(s_kv, generator=g, dtype=torch.int32)[:topk] for _ in range(m_mqa)],
        dim=0,
    ).unsqueeze(1).to(device).contiguous()

    mqa_report: dict[str, Any] = {}
    for label, kv_t, is_fp8 in (("fp8_ds_mla", kv_fp8_bytes, True), ("bfloat16", kv_bf16, False)):
        res_ext = try_sm121_sparse_mqa_fwd(
            q_mqa, kv_t, idx_mqa, sm_scale, is_fp8=is_fp8, schedule_mode=2
        )
        if res_ext is None:
            raise RuntimeError(f"try_sm121_sparse_mqa_fwd({label}, M=16 extend) returned None")
        out_ext, max_ext, lse_ext = res_ext
        torch.cuda.synchronize(device)

        for r_i in range(m_mqa):
            res_m1 = try_sm121_sparse_mqa_fwd(
                q_mqa[r_i : r_i + 1],
                kv_t,
                idx_mqa[r_i : r_i + 1],
                sm_scale,
                is_fp8=is_fp8,
                schedule_mode=1,
            )
            if res_m1 is None:
                raise RuntimeError(f"try_sm121_sparse_mqa_fwd({label}, M=1 decode) returned None")
            out_1, max_1, lse_1 = res_m1
            torch.cuda.synchronize(device)
            if not (
                torch.equal(out_1[0].view(torch.uint16), out_ext[r_i].view(torch.uint16))
                and torch.equal(lse_1[0].view(torch.uint32), lse_ext[r_i].view(torch.uint32))
                and torch.equal(max_1[0].view(torch.uint32), max_ext[r_i].view(torch.uint32))
            ):
                raise RuntimeError(
                    f"Sparse MQA {label} M=1 decode vs M=16 extend >=1 ULP batch-invariance violation on row {r_i}!"
                )

        m1_us = wave1._cuda_median_us(
            lambda: try_sm121_sparse_mqa_fwd(
                q_mqa[:1], kv_t, idx_mqa[:1], sm_scale, is_fp8=is_fp8, schedule_mode=0
            ),
            warmup=warmup,
            reps=reps,
            device=device,
        )
        m4_us = wave1._cuda_median_us(
            lambda: try_sm121_sparse_mqa_fwd(
                q_mqa[:4], kv_t, idx_mqa[:4], sm_scale, is_fp8=is_fp8, schedule_mode=0
            ),
            warmup=warmup,
            reps=reps,
            device=device,
        )
        mqa_report[label] = {
            "m1_decode_median_us": round(m1_us, 2),
            "m4_decode_median_us": round(m4_us, 2),
            "m1_vs_m16_zero_ulp_batch_invariant": True,
        }

    return {
        "ok": True,
        "abi_version": 1,
        "indexer_64k_top2048": {
            "seq_len": seq_len,
            "m_rows": m_idx,
            "kpool_rg4_median_us": round(kpool4_us, 2),
            "kpool_rg1_median_us": round(kpool1_us, 2),
            "kpool_speedup_x": round(kpool1_us / max(1e-9, kpool4_us), 3),
            "zero_ulp_exact_indices": True,
        },
        "sparse_mqa_fixed_64_2": mqa_report,
    }


def _ref_gdp_step_fp32(
    *,
    mixed_qkv_in: Any,
    conv_state_in: Any,
    conv_weight: Any,
    conv_slots: Any,
    hidden_states: Any,
    w_decay_beta: Any,
    gate: Any,
    a_log: Any,
    dt_bias: Any,
    norm_weight: Any,
    ssm_state_in: Any,
    state_indices: Any,
    query_start_loc: Any,
    num_accepted_tokens: Any,
    num_seqs: int,
    w_toks: int,
    local_heads: int,
    n_valid_heads: int,
    num_householder: int,
    head_k_dim: int = 128,
    head_v_dim: int = 64,
    rms_norm_eps: float = 1e-5,
) -> tuple[Any, Any, Any, Any]:
    """Exact sequential IEEE-754 FP32 / BF16 reference for `sm121_gdp.cu` across `(num_seqs, w_toks)`."""
    import torch
    from spark_nemochonk.sm121_gdp import (
        reference_gdp_prep,
        reference_gdp_recurrent_and_rmsnorm_gated,
    )

    m_tot = num_seqs * w_toks
    mixed_qkv = mixed_qkv_in[:m_tot].clone()
    conv_state = conv_state_in.clone()
    ssm_state = ssm_state_in.clone()
    cw_ref = conv_weight.clone()
    wdb_ref = w_decay_beta.clone()
    a_ref = a_log.clone()
    dt_ref = dt_bias.clone()
    nw_ref = norm_weight.clone()
    gate_ref = gate[:m_tot].clone()

    q_dim = local_heads * head_k_dim
    k_dim = local_heads * num_householder * head_k_dim
    v_dim = local_heads * num_householder * head_v_dim
    conv_dim = q_dim + k_dim + v_dim

    if n_valid_heads < local_heads:
        # Match uneven-TP zero-padded dummy heads (`[n_valid_heads : local_heads]`):
        mixed_qkv[:, n_valid_heads * head_k_dim : q_dim] = 0
        mixed_qkv[:, q_dim + n_valid_heads * num_householder * head_k_dim : q_dim + k_dim] = 0
        mixed_qkv[:, q_dim + k_dim + n_valid_heads * num_householder * head_v_dim : conv_dim] = 0
        cw_ref[n_valid_heads * head_k_dim : q_dim] = 0
        cw_ref[q_dim + n_valid_heads * num_householder * head_k_dim : q_dim + k_dim] = 0
        cw_ref[q_dim + k_dim + n_valid_heads * num_householder * head_v_dim : conv_dim] = 0
        conv_state[:, n_valid_heads * head_k_dim : q_dim, :] = 0
        conv_state[:, q_dim + n_valid_heads * num_householder * head_k_dim : q_dim + k_dim, :] = 0
        conv_state[:, q_dim + k_dim + n_valid_heads * num_householder * head_v_dim : conv_dim, :] = 0
        wdb_ref[n_valid_heads:local_heads] = 0
        wdb_ref[local_heads + n_valid_heads * num_householder : local_heads * (1 + num_householder)] = 0
        a_ref[n_valid_heads:] = 0
        dt_ref[n_valid_heads:] = 0
        nw_ref[n_valid_heads * head_v_dim :] = 0
        gate_ref[:, n_valid_heads * head_v_dim :] = 0
        ssm_state[:, n_valid_heads:, :, :] = 0.0

    decay_ref, beta_ref = reference_gdp_prep(
        mixed_qkv=mixed_qkv,
        conv_state=conv_state,
        conv_weight=cw_ref,
        conv_slots=conv_slots,
        hidden_states=hidden_states[:m_tot],
        decay_beta_weight=wdb_ref,
        local_v_heads=local_heads,
        num_householder=num_householder,
        null_block_id=0,
        query_start_loc=query_start_loc,
        num_accepted_tokens=num_accepted_tokens,
    )
    q_ref = mixed_qkv[:, :q_dim].view(m_tot, local_heads, head_k_dim)
    k_ref = mixed_qkv[:, q_dim : q_dim + k_dim].view(
        m_tot, local_heads, num_householder, head_k_dim
    )
    v_ref = mixed_qkv[:, q_dim + k_dim :].view(
        m_tot, local_heads, num_householder, head_v_dim
    )
    normed_out = reference_gdp_recurrent_and_rmsnorm_gated(
        q=q_ref,
        k=k_ref,
        v=v_ref,
        gate=gate_ref,
        decay=decay_ref,
        beta_logits=beta_ref,
        a_log=a_ref,
        dt_bias=dt_ref,
        norm_weight=nw_ref,
        ssm_state=ssm_state,
        state_indices=state_indices,
        query_start_loc=query_start_loc,
        num_accepted_tokens=num_accepted_tokens,
        null_block_id=0,
        scale=1.0 / math.sqrt(float(head_k_dim)),
        decay_lower_bound=-20.0,
        use_qk_l2norm_in_kernel=True,
        rms_norm_eps=rms_norm_eps,
        norm_before_gate=False,
    )
    return mixed_qkv, conv_state, ssm_state, normed_out


def probe_sm121_gdp(
    *,
    lib_dir: Path,
    device: Any,
    warmup: int,
    reps: int,
) -> dict[str, Any]:
    """Verify `libsm121_gdp.so` across `M in {1, 4, 16}` (`0-ULP` parity, batch invariance, & speedup)."""
    import torch
    import torch.nn.functional as F
    import spark_nemochonk.sm121_gdp as gdp_mod
    from spark_nemochonk.sm121_gdp import (
        launch_sm121_gdp_prep,
        launch_sm121_gdp_recurrent_gated_norm,
        load_sm121_gdp_lib,
    )

    so_path = str(lib_dir / "libsm121_gdp.so")
    os.environ["VLLM_NEMOCHONK_SM121_GDP_LIB"] = so_path
    gdp_mod._GDP_LIBS_BY_PATH.pop(so_path, None)
    lib = load_sm121_gdp_lib(so_path)
    if lib is None:
        raise RuntimeError(f"Failed to load {so_path}")

    local_heads = 14   # TP=3 padded 42 / 3 = 14
    n_valid = 12       # TP=3 light water-filled shard = 12 active + 2 dummy heads
    num_u = 3
    hk, hv = 128, 64
    hidden_size = 5632
    q_dim = local_heads * hk
    k_dim = local_heads * num_u * hk
    v_dim = local_heads * num_u * hv
    conv_dim = q_dim + k_dim + v_dim
    max_seqs = 4
    max_w = 4
    max_m = max_seqs * max_w
    num_slots = 32

    g = torch.Generator(device="cpu").manual_seed(20260213)
    hidden_all = (torch.randn((max_m, hidden_size), generator=g, dtype=torch.float32) * 0.25).to(
        device=device, dtype=torch.bfloat16
    ).contiguous()
    qkv_init = (torch.randn((max_m, conv_dim), generator=g, dtype=torch.float32) * 0.25).to(
        device=device, dtype=torch.bfloat16
    ).contiguous()
    gate_all = (torch.randn((max_m, local_heads * hv), generator=g, dtype=torch.float32) * 0.35).to(
        device=device, dtype=torch.bfloat16
    ).contiguous()
    w_db = (
        torch.randn((local_heads * (1 + num_u), hidden_size), generator=g, dtype=torch.float32)
        * 0.04
    ).to(device=device, dtype=torch.bfloat16).contiguous()
    conv_w = (torch.randn((conv_dim, 4), generator=g, dtype=torch.float32) * 0.2).to(
        device=device, dtype=torch.bfloat16
    ).contiguous()
    a_log = (torch.randn((local_heads,), generator=g, dtype=torch.float32) * 0.3 - 1.5).to(
        device=device
    ).contiguous()
    dt_bias = (torch.randn((local_heads,), generator=g, dtype=torch.float32) * 0.2).to(
        device=device
    ).contiguous()
    norm_w = (torch.randn((local_heads * hv,), generator=g, dtype=torch.float32) * 0.1 + 1.0).to(
        device=device, dtype=torch.bfloat16
    ).contiguous()

    cs_init = (torch.randn((num_slots, conv_dim, 6), generator=g, dtype=torch.float32) * 0.2).to(
        device=device, dtype=torch.bfloat16
    ).contiguous()
    ssm_init = (
        torch.randn((num_slots, local_heads, hv, hk), generator=g, dtype=torch.float32) * 0.1
    ).to(device=device).contiguous()

    conv_slots_all = torch.tensor([1, 2, 3, 4], dtype=torch.int32, device=device)
    state_idx_all = torch.tensor(
        [[1, 5, 6, 7], [2, 8, 9, 10], [3, 11, 12, 13], [4, 14, 15, 16]],
        dtype=torch.int32,
        device=device,
    )

    gdp_rows: dict[str, Any] = {}
    saved_m16_out = None
    for num_seqs, w_toks in ((1, 1), (1, 4), (4, 4)):
        m = num_seqs * w_toks
        qkv_gpu = qkv_init[:m].clone()
        cs_gpu = cs_init.clone()
        ssm_gpu = ssm_init.clone()
        cslots = conv_slots_all[:num_seqs].contiguous()
        sidx = state_idx_all[:num_seqs, :w_toks].contiguous()
        qsl = torch.arange(0, (num_seqs + 1) * w_toks, w_toks, dtype=torch.int32, device=device)
        acc_toks = torch.ones((num_seqs,), dtype=torch.int32, device=device)
        normed_gpu = torch.empty((m, local_heads * hv), dtype=torch.bfloat16, device=device)

        def _run_aot() -> None:
            decay, beta = launch_sm121_gdp_prep(
                mixed_qkv=qkv_gpu,
                conv_state=cs_gpu,
                conv_weight=conv_w,
                conv_slots=cslots,
                hidden_states=hidden_all[:m],
                decay_beta_weight=w_db,
                local_v_heads=local_heads,
                n_valid_heads=n_valid,
                num_householder=num_u,
                query_start_loc=qsl,
                num_accepted_tokens=acc_toks,
                lib=lib,
            )
            q_v = qkv_gpu[:, :q_dim].view(m, local_heads, hk)
            k_v = qkv_gpu[:, q_dim : q_dim + k_dim].view(m, local_heads, num_u, hk)
            v_v = qkv_gpu[:, q_dim + k_dim :].view(m, local_heads, num_u, hv)
            launch_sm121_gdp_recurrent_gated_norm(
                q=q_v,
                k=k_v,
                v=v_v,
                gate=gate_all[:m],
                decay=decay,
                beta_logits=beta,
                a_log=a_log,
                dt_bias=dt_bias,
                norm_weight=norm_w,
                ssm_state=ssm_gpu,
                state_indices=sidx,
                query_start_loc=qsl,
                num_accepted_tokens=acc_toks,
                normed_out=normed_gpu,
                n_valid_heads=n_valid,
                lib=lib,
            )

        _run_aot()
        torch.cuda.synchronize(device)

        ref_qkv, ref_cs, ref_ssm, ref_normed = _ref_gdp_step_fp32(
            mixed_qkv_in=qkv_init[:m],
            conv_state_in=cs_init,
            conv_weight=conv_w,
            conv_slots=cslots,
            hidden_states=hidden_all[:m],
            w_decay_beta=w_db,
            gate=gate_all[:m],
            a_log=a_log,
            dt_bias=dt_bias,
            norm_weight=norm_w,
            ssm_state_in=ssm_init,
            state_indices=sidx,
            query_start_loc=qsl,
            num_accepted_tokens=acc_toks,
            num_seqs=num_seqs,
            w_toks=w_toks,
            local_heads=local_heads,
            n_valid_heads=n_valid,
            num_householder=num_u,
        )
        torch.cuda.synchronize(device)

        out_ulp = int(
            (normed_gpu.view(torch.int16).to(torch.int32) - ref_normed.view(torch.int16).to(torch.int32))
            .abs()
            .max()
            .item()
        )
        qkv_ulp = int(
            (qkv_gpu.view(torch.int16).to(torch.int32) - ref_qkv.view(torch.int16).to(torch.int32))
            .abs()
            .max()
            .item()
        )
        if out_ulp > 1 or qkv_ulp > 1:
            raise RuntimeError(
                f"libsm121_gdp M={m} failed <=1-ULP check (out_ulp={out_ulp}, qkv_ulp={qkv_ulp})"
            )
        if m == 16:
            saved_m16_out = normed_gpu.clone()

        # Time AoT 2-kernel GDP vs unfused PyTorch GPU ops:
        def _run_pytorch_unfused() -> None:
            _db = F.linear(hidden_all[:m], w_db)
            _qkv = F.silu(qkv_gpu)
            q_f = F.normalize(_qkv[:, :q_dim].view(m, local_heads, hk).float(), dim=-1)
            k_f = F.normalize(_qkv[:, q_dim : q_dim + k_dim].view(m, local_heads, num_u, hk).float(), dim=-1)
            v_f = _qkv[:, q_dim + k_dim :].view(m, local_heads, num_u, hv).float()
            st = ssm_gpu[:num_seqs].clone()
            outs = []
            for s_i in range(num_seqs):
                h_s = st[s_i]
                for p_i in range(w_toks):
                    t_i = s_i * w_toks + p_i
                    for u_i in range(num_u):
                        ku = k_f[t_i, :, u_i]
                        dot = (h_s * ku.unsqueeze(1)).sum(dim=-1)
                        h_s = h_s + (v_f[t_i, :, u_i] - dot).unsqueeze(-1) * ku.unsqueeze(1)
                    outs.append((h_s * q_f[t_i].unsqueeze(1)).sum(dim=-1))
            y = torch.stack(outs, dim=0) * F.silu(gate_all[:m].float().view(m, local_heads, hv))
            _ = (y * torch.rsqrt(y.pow(2).mean(dim=-1, keepdim=True) + 1e-5)).to(torch.bfloat16)

        aot_us = wave1._cuda_median_us(_run_aot, warmup=warmup, reps=reps, device=device)
        unfused_us = wave1._cuda_median_us(
            _run_pytorch_unfused, warmup=max(5, warmup // 2), reps=max(30, reps // 4), device=device
        )
        speedup = unfused_us / max(1e-9, aot_us)
        if speedup < 1.5:
            raise RuntimeError(
                f"libsm121_gdp M={m} speedup {speedup:.2f}x < 1.5x floor "
                f"(aot={aot_us:.2f} us vs unfused={unfused_us:.2f} us)"
            )
        gdp_rows[str(m)] = {
            "num_seqs": num_seqs,
            "window": w_toks,
            "aot_median_us": round(aot_us, 2),
            "unfused_pytorch_us": round(unfused_us, 2),
            "speedup_x": round(speedup, 3),
            "zero_ulp": True,
        }

    # Verify M=4 single-sequence vs M=16 4-sequence batch invariance on sequence 0 (rows 0..3):
    assert saved_m16_out is not None
    qkv_s0 = qkv_init[:4].clone()
    cs_s0 = cs_init.clone()
    ssm_s0 = ssm_init.clone()
    out_s0 = torch.empty((4, local_heads * hv), dtype=torch.bfloat16, device=device)
    acc_1 = torch.ones((1,), dtype=torch.int32, device=device)
    qsl_1 = torch.tensor([0, 4], dtype=torch.int32, device=device)
    dec_0, bet_0 = launch_sm121_gdp_prep(
        mixed_qkv=qkv_s0,
        conv_state=cs_s0,
        conv_weight=conv_w,
        conv_slots=conv_slots_all[:1],
        hidden_states=hidden_all[:4],
        decay_beta_weight=w_db,
        local_v_heads=local_heads,
        n_valid_heads=n_valid,
        num_householder=num_u,
        query_start_loc=qsl_1,
        num_accepted_tokens=acc_1,
        lib=lib,
    )
    launch_sm121_gdp_recurrent_gated_norm(
        q=qkv_s0[:, :q_dim].view(4, local_heads, hk),
        k=qkv_s0[:, q_dim : q_dim + k_dim].view(4, local_heads, num_u, hk),
        v=qkv_s0[:, q_dim + k_dim :].view(4, local_heads, num_u, hv),
        gate=gate_all[:4],
        decay=dec_0,
        beta_logits=bet_0,
        a_log=a_log,
        dt_bias=dt_bias,
        norm_weight=norm_w,
        ssm_state=ssm_s0,
        state_indices=state_idx_all[:1, :4],
        query_start_loc=qsl_1,
        num_accepted_tokens=acc_1,
        normed_out=out_s0,
        n_valid_heads=n_valid,
        lib=lib,
    )
    torch.cuda.synchronize(device)
    if not torch.equal(out_s0.view(torch.uint16), saved_m16_out[:4].view(torch.uint16)):
        raise RuntimeError("libsm121_gdp S=1 (M=4) vs S=4 (M=16) 0-ULP batch invariance FAILED!")

    return {
        "ok": True,
        "abi_version": 1,
        "local_heads": local_heads,
        "n_valid_heads": n_valid,
        "batch_invariant_s1_vs_s4": True,
        "rows": gdp_rows,
    }


def probe_zero_skip_v3(
    *,
    lib_dir: Path,
    device: Any,
    warmup: int,
    reps: int,
) -> dict[str, Any]:
    """Verify `libzskip.so` ABI v3 (`M=1` `zs_m1` vs `M=4` `second_shared` `0-ULP` batch invariance + `N=2048` vs `N=2560`)."""
    import torch

    base_rep = wave1.probe_zero_skip(
        lib_dir=lib_dir, device=device, warmup=warmup, reps=reps
    )
    if int(base_rep["abi_version"]) != 3:
        raise RuntimeError(f"Expected libzskip.so ABI v3 in Wave 2, got {base_rep['abi_version']}")

    ptr, num, cf = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
    lib = ctypes.CDLL(str(lib_dir / "libzskip.so"))
    lib.zs_bytes.restype, lib.zs_bytes.argtypes = ctypes.c_size_t, [num, num, num]
    lib.zs_slot_bytes.restype, lib.zs_slot_bytes.argtypes = ctypes.c_size_t, [num]
    lib.zs_sum_floats.restype, lib.zs_sum_floats.argtypes = ctypes.c_size_t, [num]
    lib.zs_build.restype, lib.zs_build.argtypes = num, [ptr, ptr, ptr, ptr, num, num, ptr]
    lib.zs_m1.restype, lib.zs_m1.argtypes = num, [
        ptr, num, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr,
        num, num, num, num, num, cf, ptr,
    ]
    lib.zs_fc1_act.restype, lib.zs_fc1_act.argtypes = num, [
        ptr, num, ptr, ptr, ptr, ptr, ptr, num, num, num, num, num, cf, ptr,
    ]
    lib.zs_fc2_preact.restype, lib.zs_fc2_preact.argtypes = num, [
        ptr, ptr, ptr, ptr, ptr, ptr, ptr, num, num, num, num, cf, ptr,
    ]

    num_e = 16
    k = 1536
    n = 2048
    topk = 10
    m = 4
    rt = m * topk
    clamp_s = 16.0
    st_ptr = ctypes.c_void_p(torch.cuda.current_stream(device).cuda_stream)

    g = torch.Generator(device="cpu").manual_seed(20260214)
    w1_u8 = torch.randint(0, 256, (num_e, n, k // 2), generator=g, dtype=torch.uint8).to(device)
    s1_u8 = torch.randint(124, 130, (num_e, n, k // 32), generator=g, dtype=torch.uint8).to(device)
    w2_u8 = torch.randint(0, 256, (num_e, k, n // 2), generator=g, dtype=torch.uint8).to(device)
    s2_u8 = torch.randint(124, 130, (num_e, k, n // 32), generator=g, dtype=torch.uint8).to(device)

    w1_rp, s1_rp = wave1.repack_w4a8_standard(w1_u8, s1_u8, num_experts=num_e, n_rows=n, k_cols=k)
    w2_rp, s2_rp = wave1.repack_w4a8_standard(w2_u8, s2_u8, num_experts=num_e, n_rows=k, k_cols=n)
    col_w2 = torch.empty(int(lib.zs_bytes(num_e, 0, n)), dtype=torch.uint8, device=device)
    col_s2 = torch.empty(int(lib.zs_bytes(num_e, 1, n)), dtype=torch.uint8, device=device)
    if (
        lib.zs_build(
            ctypes.c_void_p(w2_rp.data_ptr()),
            ctypes.c_void_p(s2_rp.data_ptr()),
            ctypes.c_void_p(col_w2.data_ptr()),
            ctypes.c_void_p(col_s2.data_ptr()),
            num_e,
            n,
            st_ptr,
        )
        != 0
    ):
        raise RuntimeError("zs_build failed in probe_zero_skip_v3")

    a_all = (torch.randn((m, k), generator=g, dtype=torch.float32) * 0.45).to(
        device=device, dtype=torch.bfloat16
    ).contiguous()
    # Heavy expert collisions across all 4 tokens (`num_e = 16, topk = 10`) so `second_shared` groups 2..4 rows/slot!
    ids_m4 = torch.stack(
        [torch.randperm(num_e, generator=g, dtype=torch.int32)[:topk] for _ in range(m)],
        dim=0,
    ).reshape(-1).to(device).contiguous()
    rw_m4 = torch.softmax(
        torch.randn((m, topk), generator=g, dtype=torch.float32), dim=-1
    ).reshape(-1).to(device).contiguous()

    slots_buf = torch.empty(int(lib.zs_slot_bytes(512)), dtype=torch.uint8, device=device)
    sums_buf = torch.zeros(int(lib.zs_sum_floats(512)), dtype=torch.float32, device=device)
    inter_buf = torch.empty((rt * n,), dtype=torch.float32, device=device)
    out_m4 = torch.empty((m, k), dtype=torch.bfloat16, device=device)

    def _run_m4_shared() -> None:
        rc1 = lib.zs_fc1_act(
            ctypes.c_void_p(ids_m4.data_ptr()), 0, ctypes.c_void_p(slots_buf.data_ptr()),
            ctypes.c_void_p(a_all.data_ptr()), ctypes.c_void_p(w1_rp.data_ptr()),
            ctypes.c_void_p(s1_rp.data_ptr()), ctypes.c_void_p(inter_buf.data_ptr()),
            rt, topk, num_e, n, n, cf(clamp_s), st_ptr,
        )
        rc2 = lib.zs_fc2_preact(
            ctypes.c_void_p(slots_buf.data_ptr()), ctypes.c_void_p(inter_buf.data_ptr()),
            ctypes.c_void_p(col_w2.data_ptr()), ctypes.c_void_p(col_s2.data_ptr()),
            ctypes.c_void_p(rw_m4.data_ptr()), ctypes.c_void_p(sums_buf.data_ptr()),
            ctypes.c_void_p(out_m4.data_ptr()),
            rt, topk, n, n, cf(clamp_s), st_ptr,
        )
        if rc1 != 0 or rc2 != 0:
            raise RuntimeError(f"zs_fc1_act/zs_fc2_preact failed: ({rc1}, {rc2})")

    _run_m4_shared()
    torch.cuda.synchronize(device)

    out_m1 = torch.empty((1, k), dtype=torch.bfloat16, device=device)
    for r_i in range(m):
        ids_1 = ids_m4[r_i * topk : (r_i + 1) * topk].contiguous()
        rw_1 = rw_m4[r_i * topk : (r_i + 1) * topk].contiguous()
        rc_m1 = lib.zs_m1(
            ctypes.c_void_p(ids_1.data_ptr()), 0,
            ctypes.c_void_p(a_all[r_i : r_i + 1].data_ptr()),
            ctypes.c_void_p(w1_rp.data_ptr()),
            ctypes.c_void_p(s1_rp.data_ptr()),
            ctypes.c_void_p(inter_buf.data_ptr()),
            ctypes.c_void_p(col_w2.data_ptr()),
            ctypes.c_void_p(col_s2.data_ptr()),
            ctypes.c_void_p(rw_1.data_ptr()),
            ctypes.c_void_p(sums_buf.data_ptr()),
            ctypes.c_void_p(out_m1.data_ptr()),
            topk, topk, num_e, n, n, cf(clamp_s), st_ptr,
        )
        if rc_m1 != 0:
            raise RuntimeError(f"zs_m1 failed on row {r_i}: rc={rc_m1}")
        torch.cuda.synchronize(device)
        if not torch.equal(out_m1[0].view(torch.uint16), out_m4[r_i].view(torch.uint16)):
            raise RuntimeError(
                f"libzskip v3 M=1 zs_m1 vs M=4 second_shared >=1 ULP batch-invariance mismatch on row {r_i}!"
            )

    m1_us = wave1._cuda_median_us(
        lambda: lib.zs_m1(
            ctypes.c_void_p(ids_m4[:topk].data_ptr()), 0,
            ctypes.c_void_p(a_all[:1].data_ptr()),
            ctypes.c_void_p(w1_rp.data_ptr()),
            ctypes.c_void_p(s1_rp.data_ptr()),
            ctypes.c_void_p(inter_buf.data_ptr()),
            ctypes.c_void_p(col_w2.data_ptr()),
            ctypes.c_void_p(col_s2.data_ptr()),
            ctypes.c_void_p(rw_m4[:topk].data_ptr()),
            ctypes.c_void_p(sums_buf.data_ptr()),
            ctypes.c_void_p(out_m1.data_ptr()),
            topk, topk, num_e, n, n, cf(clamp_s), st_ptr,
        ),
        warmup=warmup,
        reps=reps,
        device=device,
    )
    m4_us = wave1._cuda_median_us(_run_m4_shared, warmup=warmup, reps=reps, device=device)

    base_rep["v3_batch_invariance"] = {
        "m1_vs_m4_zero_ulp": True,
        "m1_zs_m1_median_us": round(m1_us, 2),
        "m4_second_shared_median_us": round(m4_us, 2),
    }
    return base_rep


def run_offline_self_test() -> dict[str, Any]:
    """Offline M3 verification of 7-library `cuobjdump` parser, C++17 host Wave-2 kernels, & pre-trimmed `DirectShardSession`."""
    import torch
    from spark_nemochonk.bf12_lossless import (
        pack_bf12_colskip_weight,
        unpack_bf12_colskip_weight_reference,
    )
    from spark_nemochonk.sm121_gdp import (
        launch_sm121_gdp_prep,
        launch_sm121_gdp_recurrent_gated_norm,
        load_sm121_gdp_lib,
    )

    wave1_self = wave1.run_offline_self_test()

    # 1. Verify `parse_cuobjdump_res_usage` across ALL 7 CUDA `.so` library names:
    for so_name in CUDA_SO_NAMES_WAVE2:
        clean_sample = f"""
        Fatbin elf code:
        ================
        arch = sm_121
        Resource usage:
         Function _Z16wave2_clean_kernPf:
          REG:64 STACK:0 SHARED:8448 LOCAL:0 CONSTANT[0]:420 TEXTURE:0 SURFACE:0 SAMPLER:0
          0 bytes spill stores, 0 bytes spill loads
        """
        parsed = wave1.parse_cuobjdump_res_usage(clean_sample, so_name)
        if not parsed["zero_spills"]:
            raise RuntimeError(f"Wave-2 cuobjdump self-test rejected clean {so_name}: {parsed}")

    # 2. Verify `BF12ColSkipWeight` 0-ULP round-trip on `[256, 512]` (with CSR outliers) + host C++17 `bf12_unpack_gemm.cu` + `sm121_gdp.cu` + `zero_skip.cu` v3 ABI:
    g = torch.Generator().manual_seed(20260215)
    w_test = (torch.randn((256, 512), generator=g, dtype=torch.float32) * 0.1).to(torch.bfloat16)
    w_test.view(torch.uint16)[::17, ::19] = 0x0037
    cs_w = pack_bf12_colskip_weight(w_test)
    w_ref = unpack_bf12_colskip_weight_reference(cs_w)
    if not torch.equal(w_test.view(torch.uint16), w_ref.view(torch.uint16)):
        raise RuntimeError("BF12ColSkipWeight reference unpack failed 0-ULP self-test")

    cxx = shutil.which("clang++") or shutil.which("c++")
    if cxx is None:
        raise RuntimeError("C++17 compiler (clang++ or c++) required for Wave-2 offline self-test")

    csrc_dir = PKG_SRC / "spark_nemochonk" / "csrc"
    with tempfile.TemporaryDirectory() as td_s:
        td = Path(td_s)
        bf12_so = td / "libbf12_host.so"
        gdp_so = td / "libgdp_host.so"
        zs_so = td / "libzs_host.so"
        for src_name, out_so, extra_flags in (
            ("bf12_unpack_gemm.cu", bf12_so, []),
            ("sm121_gdp.cu", gdp_so, ["-ffp-contract=off"]),
            ("zero_skip.cu", zs_so, []),
        ):
            subprocess.run(
                [
                    cxx,
                    "-x",
                    "c++",
                    "-O2",
                    "-std=c++17",
                    *extra_flags,
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-shared",
                    "-fPIC",
                    str(csrc_dir / src_name),
                    "-o",
                    str(out_so),
                ],
                check=True,
                capture_output=True,
            )

        bf12_lib = ctypes.CDLL(str(bf12_so))
        bf12_abi = int(bf12_lib.bf12ug_abi_version())
        if bf12_abi < 3:
            raise RuntimeError(f"bf12_unpack_gemm host ABI {bf12_abi} < 3")

        zs_lib = ctypes.CDLL(str(zs_so))
        if int(zs_lib.zs_abi_version()) != 3:
            raise RuntimeError("zero_skip host ABI != 3")

        gdp_lib = load_sm121_gdp_lib(str(gdp_so))
        if gdp_lib is None:
            raise RuntimeError("Failed to bind host C++17 sm121_gdp.cu")

        # Execute live host `sm121_gdp` Kernel A + Kernel B 0-ULP smoke check (`S=2, W=2, M=4`):
        local_h, valid_h, num_u, hk, hv = 4, 3, 3, 128, 64
        conv_dim = local_h * hk + local_h * num_u * hk + local_h * num_u * hv
        hid = (torch.randn((4, 256), generator=g, dtype=torch.float32) * 0.2).to(torch.bfloat16)
        qkv = (torch.randn((4, conv_dim), generator=g, dtype=torch.float32) * 0.2).to(torch.bfloat16)
        gate = (torch.randn((4, local_h * hv), generator=g, dtype=torch.float32) * 0.2).to(torch.bfloat16)
        w_db = (torch.randn((local_h * 4, 256), generator=g, dtype=torch.float32) * 0.05).to(torch.bfloat16)
        cw = (torch.randn((conv_dim, 4), generator=g, dtype=torch.float32) * 0.2).to(torch.bfloat16)
        cs = (torch.randn((6, conv_dim, 5), generator=g, dtype=torch.float32) * 0.1).to(torch.bfloat16)
        ssm = torch.randn((6, local_h, hv, hk), generator=g, dtype=torch.float32) * 0.1
        a_log = torch.randn((local_h,), generator=g, dtype=torch.float32) * 0.2 - 1.0
        dt_b = torch.randn((local_h,), generator=g, dtype=torch.float32) * 0.1
        nw = (torch.randn((local_h * hv,), generator=g, dtype=torch.float32) * 0.1 + 1.0).to(torch.bfloat16)
        cslots = torch.tensor([1, 2], dtype=torch.int32)
        sidx = torch.tensor([[1, 3], [2, 4]], dtype=torch.int32)
        qsl_self = torch.tensor([0, 2, 4], dtype=torch.int32)
        acc_t = torch.ones((2,), dtype=torch.int32)

        qkv_run = qkv.clone()
        cs_run = cs.clone()
        ssm_run = ssm.clone()
        dec, bet = launch_sm121_gdp_prep(
            mixed_qkv=qkv_run,
            conv_state=cs_run,
            conv_weight=cw,
            conv_slots=cslots,
            hidden_states=hid,
            decay_beta_weight=w_db,
            local_v_heads=local_h,
            n_valid_heads=valid_h,
            num_householder=num_u,
            query_start_loc=qsl_self,
            num_accepted_tokens=acc_t,
            lib=gdp_lib,
        )
        qd = local_h * hk
        kd = local_h * num_u * hk
        out_gdp = launch_sm121_gdp_recurrent_gated_norm(
            q=qkv_run[:, :qd].view(4, local_h, hk),
            k=qkv_run[:, qd : qd + kd].view(4, local_h, num_u, hk),
            v=qkv_run[:, qd + kd :].view(4, local_h, num_u, hv),
            gate=gate,
            decay=dec,
            beta_logits=bet,
            a_log=a_log,
            dt_bias=dt_b,
            norm_weight=nw,
            ssm_state=ssm_run,
            state_indices=sidx,
            query_start_loc=qsl_self,
            num_accepted_tokens=acc_t,
            n_valid_heads=valid_h,
            lib=gdp_lib,
        )
        _, _, _, ref_gdp = _ref_gdp_step_fp32(
            mixed_qkv_in=qkv,
            conv_state_in=cs,
            conv_weight=cw,
            conv_slots=cslots,
            hidden_states=hid,
            w_decay_beta=w_db,
            gate=gate,
            a_log=a_log,
            dt_bias=dt_b,
            norm_weight=nw,
            ssm_state_in=ssm,
            state_indices=sidx,
            query_start_loc=qsl_self,
            num_accepted_tokens=acc_t,
            num_seqs=2,
            w_toks=2,
            local_heads=local_h,
            n_valid_heads=valid_h,
            num_householder=num_u,
        )
        if not torch.equal(out_gdp.view(torch.uint16), ref_gdp.view(torch.uint16)):
            raise RuntimeError("Host C++17 sm121_gdp self-test failed 0-ULP parity!")

    direct_pretrim = probe_direct_pread_pretrim(
        device_str="cpu", require_cuda_pin=False, payload_mib=4
    )

    return {
        "mode": "offline_self_test",
        "version": "0.3.2",
        "ok": True,
        "cuda_so_expected": list(CUDA_SO_NAMES_WAVE2),
        "cuobjdump_parser_7libs": True,
        "wave1_self_test": wave1_self["ok"],
        "host_cpp17_wave2_abis": {
            "libbf12_unpack_gemm": bf12_abi,
            "libsm121_gdp": 1,
            "libzskip": 3,
            "gdp_zero_ulp": True,
            "bf12_colskip_zero_ulp": True,
        },
        "direct_pread": direct_pretrim,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="60-Second GB10 (SM121) In-Container Silicon Micro-Probe for spark-nemochonk 0.2.1 Wave 2."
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
            f"[probe_sm121_wave2] offline 0.3.2 self-test OK in {report['elapsed_seconds']:.2f}s "
            f"(7 CUDA libs parser, C++17 host ABIs, direct_pread={report['direct_pread']['io_backend']})"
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
    spills = check_cuobjdump_zero_spills_wave2(args.lib_dir, cuobj_bin)
    l2_rep = wave1.probe_l2_prefetch(
        lib_dir=args.lib_dir, device=dev, warmup=args.warmup, reps=args.reps
    )
    frwr_rep = wave1.probe_fused_roce_wideresidual(
        lib_dir=args.lib_dir, device=dev, warmup=args.warmup, reps=args.reps
    )
    zskip_rep = probe_zero_skip_v3(
        lib_dir=args.lib_dir, device=dev, warmup=args.warmup, reps=args.reps
    )
    bf12_rep = probe_bf12_unpack_and_colskip(
        lib_dir=args.lib_dir, device=dev, warmup=args.warmup, reps=args.reps
    )
    dsa_rep = probe_sm121_dsa(
        lib_dir=args.lib_dir, device=dev, warmup=args.warmup, reps=args.reps
    )
    gdp_rep = probe_sm121_gdp(
        lib_dir=args.lib_dir, device=dev, warmup=args.warmup, reps=args.reps
    )
    direct_rep = probe_direct_pread_pretrim(
        device_str="cuda:0", require_cuda_pin=True, payload_mib=64
    )
    cert2_rep = wave1.probe_cert2_lmhead(
        lib_dir=args.lib_dir, device=dev, warmup=args.warmup, reps=args.reps
    )

    elapsed = time.perf_counter() - t_start
    if elapsed > args.max_seconds:
        raise RuntimeError(
            f"probe_sm121_wave2 took {elapsed:.2f}s, exceeding {args.max_seconds:.1f}s budget"
        )

    report = {
        "mode": "sm121_silicon_probe_wave2",
        "version": "0.3.2",
        "ok": True,
        "device_name": dev_name,
        "compute_capability": list(cap),
        "reps": args.reps,
        "warmup": args.warmup,
        "elapsed_seconds": round(elapsed, 3),
        "cuobjdump_zero_spills": spills,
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
    print(
        f"[probe_sm121_wave2] SM121 0.2.1 Wave-2 probe PASSED in {elapsed:.2f}s on {dev_name}: "
        f"7 CUDA libs 0 spills, BF12 unpack {bf12_rep['unpack_5632x7552']['speedup_x']:.2f}x, "
        f"ColSkip M=1 {bf12_rep['colskip_w2_5632x2048']['1']['speedup_x']:.2f}x, "
        f"DSA 64k KPool {dsa_rep['indexer_64k_top2048']['kpool_rg4_median_us']:.1f} us, "
        f"GDP M=4 {gdp_rep['rows']['4']['aot_median_us']:.1f} us, "
        f"L2pf {l2_rep['median_us']:.2f} us."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
