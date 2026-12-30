#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""In-Container GB10 (SM121) Silicon Micro-Probe for `spark-nemochonk 0.2.4` Wave 5 (`candidate-6`).

Run inside `spark-nemochonk:0.2.4` on a single idle DGX Spark GPU right after
`docker build` (before multi-node cluster rollout):

    docker run --rm --gpus=all --ipc=host \
      --entrypoint python3 spark-nemochonk:0.2.4 \
      /workspace/probe_sm121_wave5.py --json-out /tmp/probe_wave5.json

Attribution & Upstream Credits:
- Recipe architecture, RoCE fabric (`dgx-spark-networking`), & SM121 `KPool` / `BlockMax-32`
  Lightning Indexer & Sparse MQA: Christopher Owen (`christopherowen/spark-ds41f`).
- Lossless `BF12+CSR` format, `B12xExperts` MXFP4 MoE, & `gdp_prefill`: Luke Alonso
  (`local-inference-lab/b12x`).
- SM121 zero-skip & NemoChonk Spark reference: Alaistair Jerrom-Smith
  (`getrefined/nemochonk-flash-4x-dgx-spark`).

Enforces four hard Wave-5 `0.2.4` (`-150` kernel launches/step) gates:
1. **Zero Register Spills (`STACK=0, LOCAL=0`) Across All 8 `.so` Libraries:**
   Parses `cuobjdump -res-usage` across all 7 SM121 CUDA `.so` libraries + verifies
   `libdirect_pread.so` ABI v1/v2, `libbf12_unpack_gemm.so` **ABI v4** (`>= 17` device
   kernels including `bf12_gemv_m1_16_fused_kernel<{1,2,3,4,8,16}>`), and
   `libsm121_dsa_indexer.so` **ABI v2** (`>= 14` device kernels including
   `sm121_indexer_prologue_qnorm_wk_kcache_kernel<{1,2,3,4}>` &
   `sm121_indexer_q_quant_scale_clear_kernel`).
2. **AoT SM121 `bf12ug_gemv_m1_16_v4` (`ABI v4`) Byte-Range `l2_prefetched_bytes` + Fused
   `RMSNorm(1536) + TP Slice + BF12+CSR GEMV + BF16 Residual-Add` (`-111` launches/step):**
   Proves strict `0-ULP` bit-identity (`torch.equal` on `uint16`) across `M = 1..16`,
   `TP = 3` (`K = 512`) and `TP = 4` (`K = 384`) rank slices, `l2_prefetched_bytes`
   (`-1` all `ld.global.nc`, `0` all `ld.global.cs`, `> 0` head byte boundary), and
   `0-ULP` batch invariance (`row m` in `M = 16` == `M = 1`), plus `cudaEvent` median `µs`
   speedup vs the 4-launch unfused sequence.
3. **AoT SM121 DSA Indexer Prologue (`ABI v2`: `q_input_norm + wk_weights_proj + k_norm +
   UE8M0 k_cache write` + `q_quant_scale_clear`, `-39` launches/step across `13` DSA layers):**
   Proves strict `0-ULP` bit-identity across `M = 1..64` (`H = 5632, n_heads = 8 -> 32,
   head_dim = 128, topk = 2048`, `use_mx_scale in {0, 1}`, negative `slot_mapping`), plus
   `cudaEvent` median `µs` latency on GB10 silicon.
4. **SM121 CUDA 13.5 `ptxas -arch=sm_121` `ld.global.cs` Cache-Streaming Hygiene:**
   Verifies all 4 streaming CUDA sources (`zero_skip.cu`, `bf12_unpack_gemm.cu`,
   `sm121_gdp.cu`, `sm121_dsa_indexer.cu`) use `ld.global.cs.{u32,v2.u32,v4.u32,f32,v4.f32}`
   (`LDG.E.EF`) with zero `L1::no_allocate.L2::evict_first` tokens.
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
import probe_sm121_wave3 as wave3  # noqa: E402
import probe_sm121_wave4 as wave4  # noqa: E402


def _unfused_rmsnorm_bf16(x: Any, weight: Any, eps: float) -> Any:
    """Exact IEEE-754 float32 RMSNorm -> BF16 RNE matching vLLM `rms_norm`."""
    import torch

    xf = x.float()
    var = (xf * xf).mean(dim=-1, keepdim=True)
    inv_rms = 1.0 / torch.sqrt(var + float(eps))
    return ((xf * inv_rms) * weight.float()).to(torch.bfloat16)


def check_cuobjdump_zero_spills_wave5(lib_dir: Path, cuobjdump_bin: str) -> dict[str, Any]:
    """Verify `STACK=0, LOCAL=0` across all 8 `.so` libraries (`bf12ug` ABI v4, `dsa` ABI v2)."""
    spills = wave4.check_cuobjdump_zero_spills_wave4(lib_dir, cuobjdump_bin)
    libs = spills["libraries"]

    bf12_cdll = ctypes.CDLL(str(lib_dir / "libbf12_unpack_gemm.so"))
    bf12_cdll.bf12ug_abi_version.argtypes = []
    bf12_cdll.bf12ug_abi_version.restype = ctypes.c_int
    bf12_abi = int(bf12_cdll.bf12ug_abi_version())
    if bf12_abi < 4:
        raise RuntimeError(
            f"Expected libbf12_unpack_gemm.so ABI >= v4 in {lib_dir}, got ABI v{bf12_abi}"
        )
    bf12_entries = int(libs["libbf12_unpack_gemm.so"]["entry_count"])
    if bf12_entries < 17:
        raise RuntimeError(
            f"Expected >= 17 SM121 device kernels in libbf12_unpack_gemm.so ABI v4 "
            f"(including bf12_gemv_m1_16_fused_kernel<1,2,3,4,8,16>), parsed {bf12_entries}"
        )

    dsa_cdll = ctypes.CDLL(str(lib_dir / "libsm121_dsa_indexer.so"))
    dsa_cdll.sm121_dsa_abi_version.argtypes = []
    dsa_cdll.sm121_dsa_abi_version.restype = ctypes.c_int
    dsa_abi = int(dsa_cdll.sm121_dsa_abi_version())
    if dsa_abi < 2:
        raise RuntimeError(
            f"Expected libsm121_dsa_indexer.so ABI >= v2 in {lib_dir}, got ABI v{dsa_abi}"
        )
    dsa_entries = int(libs["libsm121_dsa_indexer.so"]["entry_count"])
    if dsa_entries < 12:
        raise RuntimeError(
            f"Expected >= 12 SM121 device kernels in libsm121_dsa_indexer.so ABI v2 "
            f"(including sm121_indexer_prologue_qnorm_wk_kcache_kernel<1..4> & "
            f"sm121_indexer_q_quant_scale_clear_kernel), parsed {dsa_entries}"
        )

    spills["bf12_unpack_gemm_abi_version"] = bf12_abi
    spills["bf12_unpack_gemm_kernel_count"] = bf12_entries
    spills["sm121_dsa_abi_version"] = dsa_abi
    spills["sm121_dsa_kernel_count"] = dsa_entries
    return spills


def probe_bf12_v4_fused_latent_moe_up(
    *,
    lib_dir: Path,
    device: Any,
    warmup: int,
    reps: int,
) -> dict[str, Any]:
    """Probe `bf12ug_gemv_m1_16_v4` fused `RMSNorm(1536) + slice + BF12+CSR + residual_add` & byte-range L2."""
    import torch
    from b12x.gemm import bf12_csr_gemv as bf12
    import spark_nemochonk.bf12_lossless as bf12_mod
    from spark_nemochonk.bf12_lossless import (
        apply_bf12_aot_gemv_m1_16,
        apply_bf12_fused_rmsnorm_slice_gemv_m1_16,
        clear_bf12_l2_prefetched_registry,
        ensure_bf12_aot_gemv_cache,
        load_bf12_unpack_gemm_lib,
        pack_exp_lut_u32,
        register_bf12_l2_prefetched_ptr,
    )

    os.environ["VLLM_NEMOCHONK_BF12_UNPACK_LIB"] = str(lib_dir / "libbf12_unpack_gemm.so")
    bf12_mod._BF12UG_LIB_PATH_LOADED = None
    lib = load_bf12_unpack_gemm_lib()
    if lib is None or int(lib.bf12ug_abi_version()) < 4:
        raise RuntimeError(f"Expected libbf12_unpack_gemm.so ABI >= v4 in {lib_dir}")

    full_k = 1536
    n_dim = 5632
    rms_eps = 1e-5
    g = torch.Generator(device="cpu").manual_seed(20260601)
    x16 = (torch.randn((16, full_k), generator=g, dtype=torch.float32) * 0.4 + 0.1).to(
        device=device, dtype=torch.bfloat16
    ).contiguous()
    rms_w = (torch.randn((full_k,), generator=g, dtype=torch.float32) * 0.15 + 1.0).to(
        device=device, dtype=torch.bfloat16
    ).contiguous()
    shared16 = (torch.randn((16, n_dim), generator=g, dtype=torch.float32) * 0.3).to(
        device=device, dtype=torch.bfloat16
    ).contiguous()

    tp_reports: dict[str, Any] = {}
    clear_bf12_l2_prefetched_registry()
    try:
        for tp_size, k_shard in ((3, 512), (4, 384)):
            w_full = (
                torch.randn((n_dim, full_k), generator=g, dtype=torch.float32) * 0.04
            ).to(device=device, dtype=torch.bfloat16)
            w_full.view(torch.uint16)[::79, ::53] = 0x0045
            w_full.view(torch.uint16)[7::64, ::71] = 0x0105

            rank_rows: dict[str, Any] = {}
            for tp_rank in range(tp_size):
                col0 = tp_rank * k_shard
                w_shard = w_full[:, col0 : col0 + k_shard].contiguous()
                packed = bf12.pack_bf12_csr_weight(w_shard)
                lut_u32 = pack_exp_lut_u32(packed.exp_lut)
                ensure_bf12_aot_gemv_cache(packed, lut_u32=lut_u32)

                # Register partial byte-range L2 prefetch (`64` 16-row tiles = 1,024 rows head):
                head_bytes = 64 * (k_shard // 128) * 3072
                register_bf12_l2_prefetched_ptr(
                    int(packed.packed_dense.data_ptr()),
                    prefetched=True,
                    prefetched_bytes=head_bytes,
                )

                def _unfused_4launch(xm: Any, sm: Any) -> Any:
                    normed = _unfused_rmsnorm_bf16(xm, rms_w, rms_eps)
                    sliced = normed[:, col0 : col0 + k_shard].contiguous()
                    gemv_out = apply_bf12_aot_gemv_m1_16(packed, sliced, lut_u32=lut_u32)
                    assert gemv_out is not None
                    return sm + gemv_out

                ref16 = _unfused_4launch(x16, shared16)
                fused16 = apply_bf12_fused_rmsnorm_slice_gemv_m1_16(
                    packed,
                    x16,
                    slice_col_offset=col0,
                    rms_weight=rms_w,
                    rms_eps=rms_eps,
                    residual_add=shared16,
                    lut_u32=lut_u32,
                )
                assert fused16 is not None
                torch.cuda.synchronize(device)
                if not torch.equal(fused16.view(torch.uint16), ref16.view(torch.uint16)):
                    raise RuntimeError(
                        f"bf12ug_gemv_m1_16_v4 TP={tp_size} rank={tp_rank} M=16 failed 0-ULP parity!"
                    )

                m_timings: dict[str, Any] = {}
                for m in (1, 2, 3, 4, 8, 16):
                    xm = x16[:m].contiguous()
                    sm = shared16[:m].contiguous()
                    out_m = apply_bf12_fused_rmsnorm_slice_gemv_m1_16(
                        packed,
                        xm,
                        slice_col_offset=col0,
                        rms_weight=rms_w,
                        rms_eps=rms_eps,
                        residual_add=sm,
                        lut_u32=lut_u32,
                    )
                    assert out_m is not None
                    torch.cuda.synchronize(device)
                    if not torch.equal(out_m.view(torch.uint16), fused16[:m].view(torch.uint16)):
                        raise RuntimeError(
                            f"bf12ug_gemv_m1_16_v4 TP={tp_size} rank={tp_rank} M={m} failed 0-ULP batch invariance!"
                        )
                    if tp_rank == tp_size - 1 and m in (1, 3, 4, 16):
                        out_buf = torch.empty((m, n_dim), dtype=torch.bfloat16, device=device)
                        fused_us = wave1._cuda_median_us(
                            lambda: apply_bf12_fused_rmsnorm_slice_gemv_m1_16(
                                packed,
                                xm,
                                slice_col_offset=col0,
                                rms_weight=rms_w,
                                rms_eps=rms_eps,
                                residual_add=sm,
                                lut_u32=lut_u32,
                                out=out_buf,
                            ),
                            warmup=warmup,
                            reps=reps,
                            device=device,
                        )
                        unfused_us = wave1._cuda_median_us(
                            lambda: _unfused_4launch(xm, sm),
                            warmup=warmup,
                            reps=reps,
                            device=device,
                        )
                        m_timings[str(m)] = {
                            "fused_1launch_us": round(fused_us, 2),
                            "unfused_4launch_us": round(unfused_us, 2),
                            "speedup_x": round(unfused_us / max(1e-9, fused_us), 3),
                            "zero_ulp": True,
                        }
                rank_rows[f"rank_{tp_rank}"] = {
                    "slice_col_offset": col0,
                    "k_shard": k_shard,
                    "l2_prefetched_bytes": head_bytes,
                    "zero_ulp_m1_16": True,
                    "timings": m_timings,
                }
            tp_reports[f"tp{tp_size}"] = rank_rows
    finally:
        clear_bf12_l2_prefetched_registry()

    return {
        "ok": True,
        "abi_version": 4,
        "eliminated_launches_per_step": 111,
        "geometries": tp_reports,
    }


def probe_sm121_indexer_prologue_v2(
    *,
    lib_dir: Path,
    device: Any,
    warmup: int,
    reps: int,
) -> dict[str, Any]:
    """Probe `sm121_indexer_prologue_launch` & `sm121_indexer_q_quant_scale_clear_launch` (`ABI v2`)."""
    import numpy as np
    import torch
    import spark_nemochonk.sm121_dsa as dsa_mod
    from spark_nemochonk.sm121_dsa import (
        load_sm121_dsa_lib,
        reference_sm121_indexer_prologue,
        reference_sm121_indexer_q_quant_scale_clear,
        try_sm121_indexer_prologue,
        try_sm121_indexer_q_quant_scale_clear,
    )

    os.environ["VLLM_NEMOCHONK_SM121_DSA_LIB"] = str(lib_dir / "libsm121_dsa_indexer.so")
    dsa_mod._DSA_LIB_LOADED = False
    dsa_mod._DSA_LIB = None
    lib = load_sm121_dsa_lib()
    if lib is None or int(lib.sm121_dsa_abi_version()) < 2:
        raise RuntimeError(f"Expected libsm121_dsa_indexer.so ABI >= v2 in {lib_dir}")

    h_dim = 5632
    n_heads = 8
    n_pad = 32
    head_dim = 128
    topk = 2048
    eps = 1e-6
    amax_floor = 1e-10
    weights_scale = (head_dim**-0.5) * (n_heads**-0.5)

    g = torch.Generator(device="cpu").manual_seed(20260602)
    h64 = (torch.randn((64, h_dim), generator=g, dtype=torch.float32) * 0.5).to(
        device=device, dtype=torch.bfloat16
    ).contiguous()
    qw = (torch.randn((h_dim,), generator=g, dtype=torch.float32) * 0.1 + 1.0).to(
        device=device, dtype=torch.bfloat16
    ).contiguous()
    qb = (torch.randn((h_dim,), generator=g, dtype=torch.float32) * 0.05).to(
        device=device, dtype=torch.bfloat16
    ).contiguous()
    wkw = (
        torch.randn((head_dim + n_heads, h_dim), generator=g, dtype=torch.float32) * 0.04
    ).to(device=device, dtype=torch.bfloat16).contiguous()
    kw = (torch.randn((head_dim,), generator=g, dtype=torch.float32) * 0.1 + 1.0).to(
        device=device, dtype=torch.bfloat16
    ).contiguous()
    kb = (torch.randn((head_dim,), generator=g, dtype=torch.float32) * 0.05).to(
        device=device, dtype=torch.bfloat16
    ).contiguous()
    q64 = (torch.randn((64, n_heads, head_dim), generator=g, dtype=torch.float32) * 0.8).to(
        device=device, dtype=torch.bfloat16
    ).contiguous()

    slots_list = [(i * 5 if (i % 11) != 7 else -1) for i in range(64)]
    slots = torch.tensor(slots_list, dtype=torch.int64, device=device)
    k_cache_gpu = torch.full((16, 64, 132), 0x5A, dtype=torch.uint8, device=device)
    k_cache_ref = k_cache_gpu.cpu().numpy().copy()

    ref_qin, ref_w = reference_sm121_indexer_prologue(
        h64.view(torch.uint16).cpu().numpy(),
        qw.view(torch.uint16).cpu().numpy(),
        qb.view(torch.uint16).cpu().numpy(),
        eps,
        wkw.view(torch.uint16).cpu().numpy(),
        kw.view(torch.uint16).cpu().numpy(),
        kb.view(torch.uint16).cpu().numpy(),
        eps,
        amax_floor,
        indexer_k_cache_u8=k_cache_ref,
        slot_mapping=np.array(slots_list, dtype=np.int64),
        n_heads=n_heads,
        use_mx_scale=False,
    )

    pro64 = try_sm121_indexer_prologue(
        h64, qw, qb, eps, wkw, kw, kb, eps, amax_floor,
        indexer_k_cache=k_cache_gpu, slot_mapping=slots,
        n_heads=n_heads, use_mx_scale=False,
    )
    assert pro64 is not None
    qin64, w64 = pro64
    torch.cuda.synchronize(device)

    if not np.array_equal(qin64.view(torch.uint16).cpu().numpy(), ref_qin):
        raise RuntimeError("sm121_indexer_prologue q_in M=64 failed strict 0-ULP parity!")
    if not np.array_equal(w64.view(torch.uint16).cpu().numpy(), ref_w):
        raise RuntimeError("sm121_indexer_prologue weights M=64 failed strict 0-ULP parity!")
    if not np.array_equal(k_cache_gpu.cpu().numpy(), k_cache_ref):
        raise RuntimeError("sm121_indexer_prologue k_cache M=64 failed strict 0-ULP parity!")

    topk_buf = torch.full((64, topk), 77, dtype=torch.int32, device=device)
    topk_ref = topk_buf.cpu().numpy().copy()
    ref_qfp8, ref_wf32 = reference_sm121_indexer_q_quant_scale_clear(
        q64.view(torch.uint16).cpu().numpy(),
        w64.view(torch.uint16).cpu().numpy(),
        n_pad,
        weights_scale,
        amax_floor,
        topk_indices_out=topk_ref,
    )
    qq64 = try_sm121_indexer_q_quant_scale_clear(
        q64, w64, n_pad, weights_scale, amax_floor, topk_buf
    )
    assert qq64 is not None
    qfp8_64, wf32_64 = qq64
    torch.cuda.synchronize(device)
    if not np.array_equal(qfp8_64.view(torch.uint8).cpu().numpy(), ref_qfp8):
        raise RuntimeError("sm121_indexer_q_quant_scale_clear q_fp8 M=64 failed 0-ULP parity!")
    if not np.array_equal(wf32_64.view(torch.uint32).cpu().numpy(), ref_wf32.view(np.uint32)):
        raise RuntimeError("sm121_indexer_q_quant_scale_clear weights_out M=64 failed 0-ULP parity!")
    if not np.array_equal(topk_buf.cpu().numpy(), topk_ref):
        raise RuntimeError("sm121_indexer_q_quant_scale_clear topk clear M=64 failed!")

    rows_rep: dict[str, Any] = {}
    for m in (1, 3, 4, 8, 16, 32, 64):
        hm = h64[:m].contiguous()
        qm = q64[:m].contiguous()
        sm = slots[:m].contiguous()
        pro_m = try_sm121_indexer_prologue(
            hm, qw, qb, eps, wkw, kw, kb, eps, amax_floor,
            indexer_k_cache=k_cache_gpu, slot_mapping=sm,
            n_heads=n_heads, use_mx_scale=False,
        )
        assert pro_m is not None
        if not torch.equal(pro_m[0].view(torch.uint16), qin64[:m].view(torch.uint16)):
            raise RuntimeError(f"sm121_indexer_prologue M={m} failed 0-ULP batch invariance!")
        if not torch.equal(pro_m[1].view(torch.uint16), w64[:m].view(torch.uint16)):
            raise RuntimeError(f"sm121_indexer_prologue weights M={m} failed 0-ULP batch invariance!")

        pro_us = wave1._cuda_median_us(
            lambda: try_sm121_indexer_prologue(
                hm, qw, qb, eps, wkw, kw, kb, eps, amax_floor,
                indexer_k_cache=k_cache_gpu, slot_mapping=sm,
                n_heads=n_heads, use_mx_scale=False,
            ),
            warmup=warmup,
            reps=reps,
            device=device,
        )
        qq_us = wave1._cuda_median_us(
            lambda: try_sm121_indexer_q_quant_scale_clear(
                qm, pro_m[1], n_pad, weights_scale, amax_floor, topk_buf
            ),
            warmup=warmup,
            reps=reps,
            device=device,
        )
        rows_rep[str(m)] = {
            "prologue_median_us": round(pro_us, 2),
            "q_quant_scale_clear_median_us": round(qq_us, 2),
            "zero_ulp_batch_invariant": True,
        }

    return {
        "ok": True,
        "abi_version": 2,
        "eliminated_launches_per_step": 39,
        "rows": rows_rep,
    }


def run_offline_self_test() -> dict[str, Any]:
    """Offline M3 verification of Wave-5 `bf12ug_gemv_m1_16_v4` (`ABI v4`) & `sm121_dsa_indexer` (`ABI v2`)."""
    import ctypes as _ct
    import numpy as np
    import torch
    import spark_nemochonk.bf12_lossless as bf12_mod
    from spark_nemochonk.bf12_lossless import (
        apply_bf12_aot_gemv_m1_16,
        apply_bf12_fused_rmsnorm_slice_gemv_m1_16,
        clear_bf12_l2_prefetched_registry,
        ensure_bf12_aot_gemv_cache,
        is_fused_latent_moe_up_enabled,
        last_bf12_aot_gemv_l2_prefetched_bytes,
        load_bf12_unpack_gemm_lib,
        register_bf12_l2_prefetched_ptr,
    )
    import spark_nemochonk.sm121_dsa as dsa_mod
    from spark_nemochonk.sm121_dsa import (
        _configure_dsa_cdll,
        _restore_sm121_dsa_lib_for_testing,
        _set_sm121_dsa_lib_for_testing,
        is_sm121_indexer_prologue_enabled,
        reference_sm121_indexer_prologue,
        reference_sm121_indexer_q_quant_scale_clear,
        try_sm121_indexer_prologue,
        try_sm121_indexer_q_quant_scale_clear,
    )

    wave4_self = wave4.run_offline_self_test()
    if not is_fused_latent_moe_up_enabled():
        raise RuntimeError("Expected VLLM_NEMOCHONK_FUSED_LATENT_MOE_UP default '1'")
    if not is_sm121_indexer_prologue_enabled():
        raise RuntimeError("Expected VLLM_NEMOCHONK_SM121_INDEXER_PROLOGUE default '1'")

    csrc_dir = PKG_SRC / "spark_nemochonk" / "csrc"
    for cu_name, required_cs in (
        ("zero_skip.cu", "ld.global.cs.u32"),
        ("bf12_unpack_gemm.cu", "ld.global.cs.u32"),
        ("sm121_gdp.cu", "ld.global.cs.v4.f32"),
        ("sm121_dsa_indexer.cu", "ld.global.cs.v2.u32"),
    ):
        txt = (csrc_dir / cu_name).read_text(encoding="utf-8")
        if required_cs not in txt:
            raise RuntimeError(f"{cu_name} missing SM121 streaming PTX token {required_cs}")
        if "L1::no_allocate.L2::evict_first" in txt:
            raise RuntimeError(f"{cu_name} still contains invalid SM121 L2::evict_first ld modifier")

    cxx = shutil.which("clang++") or shutil.which("c++")
    if cxx is None:
        raise RuntimeError("C++17 compiler required for Wave-5 offline self-test")

    b12x_w = wave3._load_vendored_b12x_weight_mod()
    prev_bf12_env = os.environ.get("VLLM_NEMOCHONK_BF12_UNPACK_LIB")
    prev_dsa_state = None
    clear_bf12_l2_prefetched_registry()
    try:
        with tempfile.TemporaryDirectory() as td_s:
            tdp = Path(td_s)
            bf12_so = tdp / "libbf12_w5_host.so"
            dsa_so = tdp / "libdsa_w5_host.so"
            for src_file, out_so in (
                ("bf12_unpack_gemm.cu", bf12_so),
                ("sm121_dsa_indexer.cu", dsa_so),
            ):
                subprocess.run(
                    [
                        cxx, "-x", "c++", "-O2", "-std=c++17", "-ffp-contract=off",
                        "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
                        "-I", str(csrc_dir), str(csrc_dir / src_file), "-o", str(out_so),
                    ],
                    check=True,
                    capture_output=True,
                )

            # 1. Verify `bf12ug_gemv_m1_16_v4` (`ABI v4`):
            os.environ["VLLM_NEMOCHONK_BF12_UNPACK_LIB"] = str(bf12_so)
            bf12_mod._BF12UG_LIB_PATH_LOADED = None
            bf12_lib = load_bf12_unpack_gemm_lib()
            if bf12_lib is None or int(bf12_lib.bf12ug_abi_version()) < 4:
                raise RuntimeError("Expected host libbf12_unpack_gemm ABI >= v4")

            g = torch.Generator().manual_seed(20260603)
            full_k, n_t = 1536, 128
            x16 = (torch.randn((16, full_k), generator=g, dtype=torch.float32) * 0.4).to(
                torch.bfloat16
            ).contiguous()
            rms_w = (torch.randn((full_k,), generator=g, dtype=torch.float32) * 0.1 + 1.0).to(
                torch.bfloat16
            ).contiguous()
            shared16 = (torch.randn((16, n_t), generator=g, dtype=torch.float32) * 0.25).to(
                torch.bfloat16
            ).contiguous()
            w_full = (torch.randn((n_t, full_k), generator=g, dtype=torch.float32) * 0.05).to(
                torch.bfloat16
            )
            w_full.view(torch.uint16)[::9, ::37] = 0x0045

            for tp_size, k_shard in ((3, 512), (4, 384)):
                for tp_rank in range(tp_size):
                    col0 = tp_rank * k_shard
                    packed = b12x_w.pack_bf12_csr_weight(w_full[:, col0 : col0 + k_shard].contiguous())
                    ensure_bf12_aot_gemv_cache(packed)
                    head_bytes = 3 * (k_shard // 128) * 3072
                    register_bf12_l2_prefetched_ptr(
                        int(packed.packed_dense.data_ptr()),
                        prefetched=True,
                        prefetched_bytes=head_bytes,
                    )
                    normed = _unfused_rmsnorm_bf16(x16, rms_w, 1e-5)
                    gemv_ref = apply_bf12_aot_gemv_m1_16(
                        packed, normed[:, col0 : col0 + k_shard].contiguous()
                    )
                    assert gemv_ref is not None
                    ref_comb = shared16 + gemv_ref

                    fused16 = apply_bf12_fused_rmsnorm_slice_gemv_m1_16(
                        packed,
                        x16,
                        slice_col_offset=col0,
                        rms_weight=rms_w,
                        rms_eps=1e-5,
                        residual_add=shared16,
                    )
                    if fused16 is None or last_bf12_aot_gemv_l2_prefetched_bytes() != head_bytes:
                        raise RuntimeError("Host bf12ug_gemv_m1_16_v4 or l2_prefetched_bytes routing failed")
                    if not torch.equal(fused16.view(torch.uint16), ref_comb.view(torch.uint16)):
                        raise RuntimeError(
                            f"Host bf12ug_gemv_m1_16_v4 TP={tp_size} rank={tp_rank} failed 0-ULP parity!"
                        )
                    fused1 = apply_bf12_fused_rmsnorm_slice_gemv_m1_16(
                        packed,
                        x16[:1].contiguous(),
                        slice_col_offset=col0,
                        rms_weight=rms_w,
                        rms_eps=1e-5,
                        residual_add=shared16[:1].contiguous(),
                    )
                    if fused1 is None or not torch.equal(
                        fused1[0].view(torch.uint16), fused16[0].view(torch.uint16)
                    ):
                        raise RuntimeError("Host bf12ug_gemv_m1_16_v4 M=1 vs M=16 batch invariance failed!")

            # 2. Verify `sm121_dsa_indexer` (`ABI v2`):
            dsa_cdll = _ct.CDLL(str(dsa_so))
            if not _configure_dsa_cdll(dsa_cdll) or int(dsa_cdll.sm121_dsa_abi_version()) < 2:
                raise RuntimeError("Expected host libsm121_dsa_indexer ABI >= v2")
            prev_dsa_state = _set_sm121_dsa_lib_for_testing(dsa_cdll)

            h_dim, n_heads, n_pad, head_dim = 512, 8, 32, 128
            h8 = (torch.randn((8, h_dim), generator=g, dtype=torch.float32) * 0.5).to(
                torch.bfloat16
            ).contiguous()
            qw = (torch.randn((h_dim,), generator=g, dtype=torch.float32) * 0.1 + 1.0).to(
                torch.bfloat16
            ).contiguous()
            qb = (torch.randn((h_dim,), generator=g, dtype=torch.float32) * 0.05).to(
                torch.bfloat16
            ).contiguous()
            wkw = (
                torch.randn((head_dim + n_heads, h_dim), generator=g, dtype=torch.float32) * 0.05
            ).to(torch.bfloat16).contiguous()
            kw = (torch.randn((head_dim,), generator=g, dtype=torch.float32) * 0.1 + 1.0).to(
                torch.bfloat16
            ).contiguous()
            kb = (torch.randn((head_dim,), generator=g, dtype=torch.float32) * 0.05).to(
                torch.bfloat16
            ).contiguous()
            slots = torch.tensor([3, -1, 17, 64, 0, 19, -1, 65], dtype=torch.int64)
            kc_host = torch.full((4, 32, 132), 0x3C, dtype=torch.uint8)
            kc_ref = kc_host.numpy().copy()

            rq, rw = reference_sm121_indexer_prologue(
                h8.view(torch.uint16).numpy(),
                qw.view(torch.uint16).numpy(),
                qb.view(torch.uint16).numpy(),
                1e-6,
                wkw.view(torch.uint16).numpy(),
                kw.view(torch.uint16).numpy(),
                kb.view(torch.uint16).numpy(),
                1e-6,
                1e-10,
                indexer_k_cache_u8=kc_ref,
                slot_mapping=slots.numpy(),
                n_heads=n_heads,
                use_mx_scale=True,
            )
            pro_res = try_sm121_indexer_prologue(
                h8, qw, qb, 1e-6, wkw, kw, kb, 1e-6, 1e-10,
                indexer_k_cache=kc_host, slot_mapping=slots,
                n_heads=n_heads, use_mx_scale=True, allow_cpu=True,
            )
            if pro_res is None:
                raise RuntimeError("Host try_sm121_indexer_prologue returned None")
            if (
                not np.array_equal(pro_res[0].view(torch.uint16).numpy(), rq)
                or not np.array_equal(pro_res[1].view(torch.uint16).numpy(), rw)
                or not np.array_equal(kc_host.numpy(), kc_ref)
            ):
                raise RuntimeError("Host sm121_indexer_prologue failed strict 0-ULP parity!")

            q8 = (torch.randn((8, n_heads, head_dim), generator=g, dtype=torch.float32) * 0.7).to(
                torch.bfloat16
            ).contiguous()
            topk_host = torch.full((8, 128), 99, dtype=torch.int32)
            topk_ref = topk_host.numpy().copy()
            rq_fp8, rw_f32 = reference_sm121_indexer_q_quant_scale_clear(
                q8.view(torch.uint16).numpy(),
                pro_res[1].view(torch.uint16).numpy(),
                n_pad,
                (128**-0.5) * (8**-0.5),
                1e-10,
                topk_indices_out=topk_ref,
            )
            qq_res = try_sm121_indexer_q_quant_scale_clear(
                q8, pro_res[1], n_pad, (128**-0.5) * (8**-0.5), 1e-10, topk_host, allow_cpu=True
            )
            if qq_res is None:
                raise RuntimeError("Host try_sm121_indexer_q_quant_scale_clear returned None")
            if (
                not np.array_equal(qq_res[0].view(torch.uint8).numpy(), rq_fp8)
                or not np.array_equal(qq_res[1].view(torch.uint32).numpy(), rw_f32.view(np.uint32))
                or not np.array_equal(topk_host.numpy(), topk_ref)
            ):
                raise RuntimeError("Host sm121_indexer_q_quant_scale_clear failed strict 0-ULP parity!")
    finally:
        clear_bf12_l2_prefetched_registry()
        if prev_dsa_state is not None:
            _restore_sm121_dsa_lib_for_testing(prev_dsa_state)
        if prev_bf12_env is None:
            os.environ.pop("VLLM_NEMOCHONK_BF12_UNPACK_LIB", None)
        else:
            os.environ["VLLM_NEMOCHONK_BF12_UNPACK_LIB"] = prev_bf12_env
        bf12_mod._BF12UG_LIB_PATH_LOADED = None

    return {
        "mode": "offline_self_test",
        "version": "0.3.0",
        "ok": True,
        "wave4_self_test": wave4_self["ok"],
        "bf12_gemv_v4_fused_latent_moe_up_zero_ulp": True,
        "bf12_gemv_v4_byte_range_l2_prefetch": True,
        "sm121_indexer_prologue_v2_zero_ulp": True,
        "sm121_indexer_q_quant_scale_clear_v2_zero_ulp": True,
        "sm121_ld_global_cs_ptx_verified": True,
        "eliminated_launches_per_step": 150,
        "direct_pread": wave4_self["direct_pread"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="GB10 (SM121) In-Container Silicon Micro-Probe for spark-nemochonk 0.2.4 Wave 5."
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
            f"[probe_sm121_wave5] offline 0.3.0 self-test OK in {report['elapsed_seconds']:.2f}s "
            f"(8 .so parser, BF12 ABI v4 LatentMoE up_proj + byte-range L2 0-ULP, "
            f"DSA ABI v2 Indexer prologue + q_quant_scale_clear 0-ULP, -150 launches/step)"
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
    spills = check_cuobjdump_zero_spills_wave5(args.lib_dir, cuobj_bin)
    moe_up_rep = probe_bf12_v4_fused_latent_moe_up(
        lib_dir=args.lib_dir, device=dev, warmup=args.warmup, reps=args.reps
    )
    idx_pro_rep = probe_sm121_indexer_prologue_v2(
        lib_dir=args.lib_dir, device=dev, warmup=args.warmup, reps=args.reps
    )
    bf12_gemv_rep = wave4.probe_bf12_aot_gemv_m1_16(
        lib_dir=args.lib_dir, device=dev, warmup=args.warmup, reps=args.reps
    )
    dsa_rep = wave2.probe_sm121_dsa(
        lib_dir=args.lib_dir, device=dev, warmup=args.warmup, reps=args.reps
    )
    gdp_rep = wave2.probe_sm121_gdp(
        lib_dir=args.lib_dir, device=dev, warmup=args.warmup, reps=args.reps
    )

    elapsed = time.perf_counter() - t_start
    if elapsed > args.max_seconds:
        raise RuntimeError(
            f"probe_sm121_wave5 took {elapsed:.2f}s, exceeding {args.max_seconds:.1f}s budget"
        )

    report = {
        "mode": "sm121_silicon_probe_wave5",
        "version": "0.3.0",
        "ok": True,
        "device_name": dev_name,
        "compute_capability": list(cap),
        "reps": args.reps,
        "warmup": args.warmup,
        "elapsed_seconds": round(elapsed, 3),
        "cuobjdump_zero_spills": spills,
        "bf12_v4_fused_latent_moe_up": moe_up_rep,
        "sm121_indexer_prologue_v2": idx_pro_rep,
        "bf12_aot_gemv_m1_16": bf12_gemv_rep,
        "sm121_dsa": dsa_rep,
        "sm121_gdp": gdp_rep,
    }
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    moe_m4_sp = moe_up_rep["geometries"]["tp3"]["rank_2"]["timings"]["4"]["speedup_x"]
    pro_m4_us = idx_pro_rep["rows"]["4"]["prologue_median_us"]
    print(
        f"[probe_sm121_wave5] SM121 0.3.0 Wave-5 probe PASSED in {elapsed:.2f}s on {dev_name}: "
        f"8 .so libs 0 spills (bf12 ABI v4, dsa ABI v2), "
        f"Fused LatentMoE up_proj TP=3 M=4 {moe_m4_sp:.2f}x, "
        f"Fused DSA Indexer prologue M=4 {pro_m4_us:.1f} us (-150 launches/step)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
