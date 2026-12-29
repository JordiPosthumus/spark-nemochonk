#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""In-Container GB10 (SM121) Silicon Micro-Probe for `spark-nemochonk 0.2.3` Wave 4 (`candidate-5`).

Run inside `spark-nemochonk:0.2.3` on a single idle DGX Spark GPU right after
`bin/spark build image --apply` and BEFORE launching a 3-boot `A-B-A` cluster run:

    docker run --rm --gpus all --cap-add=IPC_LOCK --ulimit=memlock=-1:-1 \
      -v /var/tmp:/host_vartmp \
      --entrypoint python3 spark-nemochonk:0.2.3 \
      /workspace/probe_sm121_wave4.py --json-out /tmp/probe_sm121_wave4.json

Offline syntax, `cuobjdump` 8-library zero-spill parser (`7` CUDA `.so` + `1` C11 host `.so`),
C++17 host `0-ULP` `bf12_gemv_m1_16` (`ABI v3`), pre-cached C pointer & `l2_prefetch`
`stream_l2_evict` routing, and 40-layer GDP streaming L2 PTX + 100% SMEM carveout
self-test (for M3 / controller hosts):

    python3 scripts/probe_sm121_wave4.py --self-test --json-out /tmp/probe_wave4_selftest.json

Gates enforced:
0. `cuobjdump -res-usage` across ALL 8 compiled `/opt/spark-nemochonk/lib*.so` libraries
   (`7` SM121 CUDA `.so` libraries including `libbf12_unpack_gemm.so` `ABI v3` &
   `libsm121_gdp.so` + `libdirect_pread.so`) asserts `STACK=0, LOCAL=0` and
   `0 bytes spill stores, 0 bytes spill loads`.
1. `libbf12_unpack_gemm.so` (`ABI v3`):
   - `bf12_gemv_m1_16_kernel<M_CAP>` (`M_CAP in {1, 2, 3, 4, 8, 16}`, `8` warps/CTA =
     `8` output rows/CTA, zero split-K SMEM reduction barriers, `M_CAP x 1024` BF16
     SMEM activation tiling with 100% SMEM carveout, `L2::evict_first` streaming on
     cold weights & `ld.global.nc` on `l2_prefetch` weights) benchmarked across
     `M in {1, 2, 3, 4, 8, 12, 16}` on `[5632, 5632]` and `[19008, 5632]` (with CSR
     outliers planted) vs `b12x.bf12_csr_gemv`:
     * Strict `0-ULP` (`torch.equal`, 0-bit diff) batch invariance (`M=1` row 0 vs
       `M=2, 3, 4, 8, 12, 16` row 0, and `out_m` vs `out_16[:m]`),
     * `<= 1` BF16 ULP vs `torch.matmul(x.float(), w.float().T)` (`allow_tf32=False`),
     * Strict `0-ULP` (`torch.equal`) vs warp-32 sequential+butterfly FP32 reference,
     * Strict `0-ULP` (`torch.equal`) between `stream_l2_evict=1` and `stream_l2_evict=0`,
     * Median `us` latency vs `b12x.bf12_csr_gemv` (`min_speedup = 0.92` sanity floor).
2. `libsm121_gdp.so` (`ABI v1`):
   - 40-layer GDP `sm121_gdp_recurrent_gated_norm_kernel` streaming `ssm_state` PTX
     (`ld.global.nc.L1::no_allocate.L2::evict_first.v4.f32` + `st.global.cs.v4.f32`)
     and 100% SMEM carveout on `sm121_gdp_prep_kernel` & `sm121_gdp_recurrent_gated_norm_kernel`.
3. All Wave-1, Wave-2, and Wave-3 SM121 silicon gates preserved (`bf12_tc_gemm_m17_128`,
   `bf12_unpack_and_colskip`, `libsm121_dsa_indexer.so`, `libsm121_gdp.so`,
   `libzskip.so` v3, `libcert2_lmhead.so`, `libl2_prefetch.so`,
   `libfused_roce_wideresidual.so`, `libdirect_pread.so`).

Attribution:
- Candidate Process, `BF12+CSR`, `CERT=2`, uneven-TP water-filling & pre-trimmed MoE,
  `DirectShardSession`, `KPool` + `BlockMax-32` Indexer, fixed-`(64, 2)` Sparse MQA,
  4-CTA L2 prefetch, `sparknet` PDL RoCE, and `262k..1M` backlog-aware deep-prompt
  scheduler pacing: Christopher Owen (`christopherowen/spark-ds41f`,
  `christopherowen/dgx-spark-networking`, `Sonar`, Apache-2.0).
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
import probe_sm121_wave2 as wave2  # noqa: E402
import probe_sm121_wave3 as wave3  # noqa: E402


def warp32_bf12_csr_gemv_reference(
    x_bf16: Any,
    packed: Any,
    *,
    bias_bf16: Any = None,
) -> tuple[Any, Any]:
    """Exact warp-32 sequential FMA + CSR stride-32 + 5-step butterfly FP32 & BF16 reference."""
    import torch
    from spark_nemochonk.bf12_lossless import fast_unpack_bf12_csr_weight

    m_rows = int(x_bf16.shape[0])
    n_rows = int(packed.out_features)
    k_cols = int(packed.in_features)
    kc_count = k_cols // 128
    dev = x_bf16.device

    dense_only = SimpleNamespace(
        packed_dense=packed.packed_dense,
        csr_row_ptr=packed.csr_row_ptr,
        csr_col_val=packed.csr_col_val[:0],
        exp_lut=packed.exp_lut,
        out_features=n_rows,
        in_features=k_cols,
    )
    w_dense = fast_unpack_bf12_csr_weight(dense_only)
    if w_dense is None:
        raise RuntimeError("fast_unpack_bf12_csr_weight returned None in warp32 reference")

    x_4d = x_bf16.float().view(m_rows, kc_count, 32, 4)
    w_4d = w_dense.float().view(n_rows, kc_count, 32, 4)
    has_subnormal_lut = 0 in tuple(int(v) for v in packed.exp_lut[:15])

    lane_acc = torch.zeros((m_rows, n_rows, 32), dtype=torch.float32, device=dev)
    if has_subnormal_lut and dev.type == "cpu":
        for kc in range(kc_count):
            for d in range(4):
                xv = x_4d[:, kc, :, d].double().unsqueeze(1)
                wv = w_4d[:, kc, :, d].double().unsqueeze(0)
                lane_acc = (wv * xv + lane_acc.double()).float()
    else:
        for kc in range(kc_count):
            for d in range(4):
                lane_acc = torch.addcmul(
                    lane_acc,
                    w_4d[:, kc, :, d].unsqueeze(0),
                    x_4d[:, kc, :, d].unsqueeze(1),
                )

    nnz = int(packed.csr_col_val.numel())
    if nnz > 0:
        rp_cpu = packed.csr_row_ptr.detach().cpu().numpy()
        cv_cpu = packed.csr_col_val.detach().cpu().numpy()
        x_f64_cpu = x_bf16.detach().cpu().float().double()
        lane_cpu = lane_acc.detach().cpu()
        nz_rows = (rp_cpu[1:] > rp_cpu[:-1]).nonzero()[0]
        for row_i in nz_rows.tolist():
            s_p = max(0, min(int(rp_cpu[row_i]), nnz))
            e_p = max(s_p, min(int(rp_cpu[row_i + 1]), nnz))
            for idx in range(s_p, e_p):
                lane = (idx - s_p) & 31
                entry = int(cv_cpu[idx])
                col = entry & 0xFFFF
                if col < k_cols:
                    val_u32 = torch.tensor(entry & 0xFFFF0000, dtype=torch.uint32)
                    val_f64 = float(val_u32.view(torch.float32).item())
                    cur_f64 = lane_cpu[:, row_i, lane].double()
                    lane_cpu[:, row_i, lane] = (val_f64 * x_f64_cpu[:, col] + cur_f64).float()
        lane_acc = lane_cpu.to(dev)

    cur = lane_acc
    for off in (16, 8, 4, 2, 1):
        cur = cur[:, :, :off] + cur[:, :, off : 2 * off]
    sum_f32 = cur[:, :, 0].contiguous()

    out_bf16 = sum_f32.to(torch.bfloat16)
    if bias_bf16 is not None:
        b_f32 = bias_bf16.float().unsqueeze(0)
        out_f32 = (sum_f32 + b_f32).contiguous()
        out_bf16 = (out_bf16.float() + b_f32).to(torch.bfloat16).contiguous()
    else:
        out_f32 = sum_f32
    return out_f32, out_bf16


def check_cuobjdump_zero_spills_wave4(lib_dir: Path, cuobjdump_bin: str) -> dict[str, Any]:
    """Verify `STACK=0, LOCAL=0` across all 8 `.so` libraries (`libbf12_unpack_gemm.so` ABI v3!)."""
    spills = wave2.check_cuobjdump_zero_spills_wave2(lib_dir, cuobjdump_bin)
    libs = spills["libraries"]
    total_so_count = len(wave2.CUDA_SO_NAMES_WAVE2) + len(wave2.HOST_SO_NAMES_WAVE2)
    if len(libs) < total_so_count:
        raise RuntimeError(
            f"Expected >= {total_so_count} .so libraries in {lib_dir}, got {len(libs)}"
        )

    bf12_so = lib_dir / "libbf12_unpack_gemm.so"
    bf12_cdll = ctypes.CDLL(str(bf12_so))
    bf12_cdll.bf12ug_abi_version.argtypes = []
    bf12_cdll.bf12ug_abi_version.restype = ctypes.c_int
    abi_ver = int(bf12_cdll.bf12ug_abi_version())
    if abi_ver < 3:
        raise RuntimeError(
            f"Expected libbf12_unpack_gemm.so ABI >= v3 in {lib_dir}, got ABI v{abi_ver}"
        )

    bf12_entries = int(libs["libbf12_unpack_gemm.so"]["entry_count"])
    if bf12_entries < 11:
        raise RuntimeError(
            f"Expected >= 11 SM121 device kernels in libbf12_unpack_gemm.so ABI v3 "
            f"(including bf12_gemv_m1_16_kernel<1,2,3,4,8,16>), parsed {bf12_entries}"
        )
    spills["total_so_count"] = total_so_count
    spills["bf12_unpack_gemm_abi_version"] = abi_ver
    spills["bf12_unpack_gemm_kernel_count"] = bf12_entries
    return spills


def probe_bf12_aot_gemv_m1_16(
    *,
    lib_dir: Path,
    device: Any,
    warmup: int,
    reps: int,
    min_speedup: float = 0.92,
) -> dict[str, Any]:
    """Probe `bf12_gemv_m1_16_kernel` (`ABI v3`) across `M in {1, 2, 3, 4, 8, 12, 16}` on `[5632, 5632]` and `[19008, 5632]`."""
    import torch
    from b12x.gemm import bf12_csr_gemv as bf12
    import spark_nemochonk.bf12_lossless as bf12_mod
    from spark_nemochonk.bf12_lossless import (
        apply_bf12_aot_gemv_m1_16,
        ensure_bf12_aot_gemv_cache,
        load_bf12_unpack_gemm_lib,
        pack_exp_lut_u32,
    )

    os.environ["VLLM_NEMOCHONK_BF12_UNPACK_LIB"] = str(lib_dir / "libbf12_unpack_gemm.so")
    bf12_mod._BF12UG_LIB_PATH_LOADED = None
    lib = load_bf12_unpack_gemm_lib()
    if lib is None or int(lib.bf12ug_abi_version()) < 3:
        raise RuntimeError(
            f"Expected libbf12_unpack_gemm.so ABI >= v3 in {lib_dir}"
        )

    m_list = (1, 2, 3, 4, 8, 12, 16)
    shapes = (
        ("attn_out_5632x5632", 5632, 5632),
        ("gdp_wqkv_gate_19008x5632", 19008, 5632),
    )
    g = torch.Generator(device="cpu").manual_seed(20260501)

    shapes_report: dict[str, Any] = {}
    for label, n_dim, k_dim in shapes:
        w = (
            torch.randn((n_dim, k_dim), generator=g, dtype=torch.float32) * 0.04 + 0.015
        ).to(device=device, dtype=torch.bfloat16)
        # Plant subnormal and rare-exponent BF16 CSR outliers across both 8-row halves:
        w.view(torch.uint16)[::83, ::97] = 0x0045
        w.view(torch.uint16)[9::96, ::113] = 0x0105
        w = w.contiguous()
        x16 = (
            torch.randn((16, k_dim), generator=g, dtype=torch.float32) * 0.4 + 0.15
        ).to(device=device, dtype=torch.bfloat16).contiguous()

        packed = bf12.pack_bf12_csr_weight(w)
        lut_u32 = pack_exp_lut_u32(packed.exp_lut)
        ensure_bf12_aot_gemv_cache(packed, lut_u32=lut_u32)

        for m_cap in (8, 16):
            bf12.compile_bf12_csr_gemv(
                n_dim, k_dim, m_cap, torch.bfloat16, exp_lut=packed.exp_lut, device=device
            )

        # 1. Exact warp-32 sequential+butterfly FP32 & BF16 reference (`0-ULP`) + IEEE-754 matmul (`<= 1` ULP):
        ref16_f32, ref16_bf16 = warp32_bf12_csr_gemv_reference(x16, packed)
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            matmul16_bf16 = torch.matmul(x16.float(), w.float().t()).to(torch.bfloat16)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32

        out_m1 = torch.empty((1, n_dim), dtype=torch.bfloat16, device=device)
        apply_bf12_aot_gemv_m1_16(packed, x16[:1].contiguous(), lut_u32=lut_u32, out=out_m1)
        out_m16_f32 = torch.empty((16, n_dim), dtype=torch.float32, device=device)
        out_m16 = torch.empty((16, n_dim), dtype=torch.bfloat16, device=device)
        apply_bf12_aot_gemv_m1_16(
            packed, x16, lut_u32=lut_u32, out=out_m16, out_f32=out_m16_f32
        )
        out_m16_l2keep = torch.empty((16, n_dim), dtype=torch.bfloat16, device=device)
        apply_bf12_aot_gemv_m1_16(
            packed, x16, lut_u32=lut_u32, out=out_m16_l2keep, stream_l2_evict=0
        )
        torch.cuda.synchronize(device)

        if not torch.equal(out_m16.view(torch.uint16), out_m16_l2keep.view(torch.uint16)):
            raise RuntimeError(
                f"bf12_gemv_m1_16 ({label}) stream_l2_evict=1 vs stream_l2_evict=0 differed!"
            )
        if not (
            torch.equal(out_m16_f32.view(torch.uint32), ref16_f32.view(torch.uint32))
            and torch.equal(out_m16.view(torch.uint16), ref16_bf16.view(torch.uint16))
        ):
            raise RuntimeError(
                f"bf12_gemv_m1_16 ({label}, M=16) failed strict 0-ULP parity vs warp-32 FP32 reference!"
            )

        m_rows: dict[str, Any] = {}
        for m in m_list:
            xm = x16[:m].contiguous()
            out_aot = torch.empty((m, n_dim), dtype=torch.bfloat16, device=device)
            apply_bf12_aot_gemv_m1_16(packed, xm, lut_u32=lut_u32, out=out_aot)
            out_b12x = bf12.bf12_csr_gemv(
                xm, packed, output_dtype=torch.bfloat16, specialize_lut=True
            )
            torch.cuda.synchronize(device)

            # A. Strict 0-ULP (`torch.equal`) batch invariance (`M=1` row 0 vs `M` row 0 AND `out_aot` vs `out_m16[:m]`):
            if not torch.equal(out_aot[0].view(torch.uint16), out_m1[0].view(torch.uint16)):
                raise RuntimeError(
                    f"bf12_gemv_m1_16 ({label}) M=1 row 0 vs M={m} row 0 0-ULP batch invariance FAILED!"
                )
            if not torch.equal(out_aot.view(torch.uint16), out_m16[:m].view(torch.uint16)):
                raise RuntimeError(
                    f"bf12_gemv_m1_16 ({label}) M={m} vs M=16[:{m}] 0-ULP batch invariance FAILED!"
                )

            # B. Strict 0-ULP (`torch.equal`) vs warp-32 sequential+butterfly FP32 reference:
            if not torch.equal(out_aot.view(torch.uint16), ref16_bf16[:m].view(torch.uint16)):
                raise RuntimeError(
                    f"bf12_gemv_m1_16 ({label}, M={m}) vs warp-32 reference 0-ULP FAILED!"
                )

            # C. `<= 1` BF16 ULP vs `torch.matmul(x.float(), w.float().T)` (`allow_tf32=False`):
            matmul_max_ulp = int(
                (out_aot.view(torch.int16).int() - matmul16_bf16[:m].view(torch.int16).int())
                .abs()
                .max()
                .item()
            )
            if matmul_max_ulp > 1:
                raise RuntimeError(
                    f"bf12_gemv_m1_16 ({label}, M={m}) vs FP32 matmul max_ulp={matmul_max_ulp} > 1!"
                )

            b12x_max_ulp = int(
                (out_aot.view(torch.int16).int() - out_b12x.view(torch.int16).int())
                .abs()
                .max()
                .item()
            )
            if b12x_max_ulp > 1:
                raise RuntimeError(
                    f"bf12_gemv_m1_16 ({label}, M={m}) vs b12x max_ulp={b12x_max_ulp} > 1!"
                )

            aot_us = wave1._cuda_median_us(
                lambda: apply_bf12_aot_gemv_m1_16(packed, xm, lut_u32=lut_u32, out=out_aot),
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
            speedup_x = b12x_us / max(1e-9, aot_us)
            if speedup_x < min_speedup:
                raise RuntimeError(
                    f"bf12_gemv_m1_16 ({label}, M={m}) speedup {speedup_x:.3f}x < "
                    f"{min_speedup:.2f}x sanity floor (aot={aot_us:.2f} us vs b12x={b12x_us:.2f} us)"
                )
            m_rows[str(m)] = {
                "aot_median_us": round(aot_us, 2),
                "b12x_median_us": round(b12x_us, 2),
                "speedup_x": round(speedup_x, 3),
                "zero_ulp_batch_invariant": True,
                "zero_ulp_vs_warp32_ref": True,
                "max_ulp_vs_fp32_matmul": matmul_max_ulp,
                "max_ulp_vs_splitk_b12x": b12x_max_ulp,
            }

        shapes_report[label] = {
            "shape": [n_dim, k_dim],
            "nnz": int(packed.csr_col_val.numel()),
            "min_speedup_floor": min_speedup,
            "rows": m_rows,
        }

    return {
        "ok": True,
        "abi_version": int(lib.bf12ug_abi_version()),
        "shapes": shapes_report,
    }


def run_offline_self_test() -> dict[str, Any]:
    """Offline M3 verification of Wave-4 `bf12_gemv_m1_16` (`ABI v3`, `0-ULP`), `l2_prefetch` flag routing, & GDP L2 PTX."""
    import torch
    import spark_nemochonk.bf12_lossless as bf12_mod
    from spark_nemochonk.bf12_lossless import (
        apply_bf12_aot_gemv_m1_16,
        clear_bf12_l2_prefetched_registry,
        ensure_bf12_aot_gemv_cache,
        is_bf12_aot_gemv_enabled,
        is_bf12_aot_gemv_stream_l2_enabled,
        last_bf12_aot_gemv_stream_l2_evict,
        load_bf12_unpack_gemm_lib,
        register_bf12_l2_prefetched_weight,
    )

    wave3_self = wave3.run_offline_self_test()
    if not is_bf12_aot_gemv_enabled():
        raise RuntimeError("Expected VLLM_NEMOCHONK_BF12_AOT_GEMV default to be enabled ('1')")
    if not is_bf12_aot_gemv_stream_l2_enabled():
        raise RuntimeError("Expected VLLM_NEMOCHONK_BF12_AOT_GEMV_STREAM_L2 default to be enabled ('1')")

    cxx = shutil.which("clang++") or shutil.which("c++")
    if cxx is None:
        raise RuntimeError("C++17 compiler (clang++ or c++) required for Wave-4 offline self-test")

    csrc_dir = PKG_SRC / "spark_nemochonk" / "csrc"
    gdp_src = (csrc_dir / "sm121_gdp.cu").read_text(encoding="utf-8")
    for required_gdp_token in (
        "ld.global.cs.v4.f32",
        "st.global.cs.v4.f32",
        "cudaFuncAttributePreferredSharedMemoryCarveout",
    ):
        if required_gdp_token not in gdp_src:
            raise RuntimeError(f"sm121_gdp.cu missing Wave-4 token: {required_gdp_token}")

    b12x_w = wave3._load_vendored_b12x_weight_mod()
    prev_lib_env = os.environ.get("VLLM_NEMOCHONK_BF12_UNPACK_LIB")
    clear_bf12_l2_prefetched_registry()
    try:
        with tempfile.TemporaryDirectory() as td_s:
            bf12_so = Path(td_s) / "libbf12_w4_host.so"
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
            if lib is None or int(lib.bf12ug_abi_version()) < 3:
                raise RuntimeError("Failed to bind host ABI >= v3 libbf12_unpack_gemm")

            g = torch.Generator().manual_seed(20260502)
            n_t, k_t = 320, 1536  # 12 K-chunks = 1 full 8-chunk SMEM stage + 4-chunk tail stage
            w_t = (torch.randn((n_t, k_t), generator=g, dtype=torch.float32) * 0.06).to(torch.bfloat16)
            w_t.view(torch.uint16)[::9, ::17] = 0x0045
            w_t.view(torch.uint16)[11::16, ::23] = 0x0105
            w_t.view(torch.uint16)[3::16, ::31] = 0x8000
            w_t = w_t.contiguous()
            packed = b12x_w.pack_bf12_csr_weight(w_t)
            cache = ensure_bf12_aot_gemv_cache(packed)
            if (
                cache.packed_dense_ptr != int(packed.packed_dense.data_ptr())
                or cache.n_rows != n_t
                or cache.k_cols != k_t
                or cache.l2_prefetched_flag is not False
            ):
                raise RuntimeError("BF12AotGemvCache pointer/flag pre-caching failed")

            x16 = (torch.randn((16, k_t), generator=g, dtype=torch.float32) * 0.4).to(
                torch.bfloat16
            ).contiguous()
            ref16_f32, ref16_bf16 = warp32_bf12_csr_gemv_reference(x16, packed)
            matmul16_bf16 = torch.matmul(x16.float(), w_t.float().t()).to(torch.bfloat16)

            out16_f32 = torch.empty((16, n_t), dtype=torch.float32)
            out16_bf16 = apply_bf12_aot_gemv_m1_16(packed, x16, out_f32=out16_f32)
            if out16_bf16 is None or last_bf12_aot_gemv_stream_l2_evict() != 1:
                raise RuntimeError("Expected cold BF12CSRWeight to pass stream_l2_evict=1")
            if not (
                torch.equal(out16_f32.view(torch.uint32), ref16_f32.view(torch.uint32))
                and torch.equal(out16_bf16.view(torch.uint16), ref16_bf16.view(torch.uint16))
            ):
                raise RuntimeError("Host bf12_gemv_m1_16 M=16 failed strict 0-ULP FP32/BF16 parity!")

            out1_bf16 = apply_bf12_aot_gemv_m1_16(packed, x16[:1].contiguous())
            assert out1_bf16 is not None
            for m in (1, 2, 3, 4, 8, 12, 16):
                om = apply_bf12_aot_gemv_m1_16(packed, x16[:m].contiguous())
                if om is None:
                    raise RuntimeError(f"Host bf12_gemv_m1_16 M={m} returned None")
                if not torch.equal(om[0].view(torch.uint16), out1_bf16[0].view(torch.uint16)):
                    raise RuntimeError(f"Host bf12_gemv_m1_16 M=1 vs M={m} row 0 failed 0-ULP batch invariance!")
                if not torch.equal(om.view(torch.uint16), out16_bf16[:m].view(torch.uint16)):
                    raise RuntimeError(f"Host bf12_gemv_m1_16 M={m} vs M=16[:{m}] failed 0-ULP batch invariance!")
                max_ulp = int(
                    (om.view(torch.int16).int() - matmul16_bf16[:m].view(torch.int16).int())
                    .abs()
                    .max()
                    .item()
                )
                if max_ulp > 1:
                    raise RuntimeError(f"Host bf12_gemv_m1_16 M={m} vs FP32 matmul max_ulp={max_ulp} > 1!")

            # Verify `l2_prefetch` registration flips `l2_prefetched_flag` -> `stream_l2_evict == 0`:
            register_bf12_l2_prefetched_weight(packed, prefetched=True)
            if not cache.l2_prefetched_flag or not getattr(packed, "l2_prefetched_flag", False):
                raise RuntimeError("register_bf12_l2_prefetched_weight did not set l2_prefetched_flag")
            out3_l2 = apply_bf12_aot_gemv_m1_16(packed, x16[:3].contiguous())
            if out3_l2 is None or last_bf12_aot_gemv_stream_l2_evict() != 0:
                raise RuntimeError("Expected l2_prefetch-registered BF12CSRWeight to pass stream_l2_evict=0")
            if not torch.equal(out3_l2.view(torch.uint16), out16_bf16[:3].view(torch.uint16)):
                raise RuntimeError("stream_l2_evict=0 output differed from stream_l2_evict=1!")
    finally:
        clear_bf12_l2_prefetched_registry()
        if prev_lib_env is None:
            os.environ.pop("VLLM_NEMOCHONK_BF12_UNPACK_LIB", None)
        else:
            os.environ["VLLM_NEMOCHONK_BF12_UNPACK_LIB"] = prev_lib_env
        bf12_mod._BF12UG_LIB_PATH_LOADED = None

    return {
        "mode": "offline_self_test",
        "version": "0.2.4",
        "ok": True,
        "wave3_self_test": wave3_self["ok"],
        "bf12_gemv_m1_16_abi3_host_zero_ulp": True,
        "bf12_aot_gemv_default_enabled": True,
        "bf12_aot_gemv_l2_prefetch_routing": True,
        "gdp_streaming_l2_ptx_and_carveout": True,
        "direct_pread": wave3_self["direct_pread"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="GB10 (SM121) In-Container Silicon Micro-Probe for spark-nemochonk 0.2.3 Wave 4."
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
            f"[probe_sm121_wave4] offline 0.2.4 self-test OK in {report['elapsed_seconds']:.2f}s "
            f"(8 .so parser, BF12 AoT GEMV ABI v3+ M=1..16 0-ULP, L2 prefetch routing, GDP L2 PTX)"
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
    spills = check_cuobjdump_zero_spills_wave4(args.lib_dir, cuobj_bin)
    bf12_gemv_rep = probe_bf12_aot_gemv_m1_16(
        lib_dir=args.lib_dir, device=dev, warmup=args.warmup, reps=args.reps
    )
    bf12_tc_rep = wave3.probe_bf12_tc_gemm_m17_128(
        lib_dir=args.lib_dir, device=dev, warmup=args.warmup, reps=args.reps
    )
    bf12_rep = wave2.probe_bf12_unpack_and_colskip(
        lib_dir=args.lib_dir, device=dev, warmup=args.warmup, reps=args.reps
    )
    dsa_rep = wave2.probe_sm121_dsa(
        lib_dir=args.lib_dir, device=dev, warmup=args.warmup, reps=args.reps
    )
    gdp_rep = wave2.probe_sm121_gdp(
        lib_dir=args.lib_dir, device=dev, warmup=args.warmup, reps=args.reps
    )
    zskip_rep = wave2.probe_zero_skip_v3(
        lib_dir=args.lib_dir, device=dev, warmup=args.warmup, reps=args.reps
    )
    l2_rep = wave1.probe_l2_prefetch(
        lib_dir=args.lib_dir, device=dev, warmup=args.warmup, reps=args.reps
    )
    frwr_rep = wave1.probe_fused_roce_wideresidual(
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
            f"probe_sm121_wave4 took {elapsed:.2f}s, exceeding {args.max_seconds:.1f}s budget"
        )

    report = {
        "mode": "sm121_silicon_probe_wave4",
        "version": "0.2.4",
        "ok": True,
        "device_name": dev_name,
        "compute_capability": list(cap),
        "reps": args.reps,
        "warmup": args.warmup,
        "elapsed_seconds": round(elapsed, 3),
        "cuobjdump_zero_spills": spills,
        "bf12_aot_gemv_m1_16": bf12_gemv_rep,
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
    gemv_m1 = bf12_gemv_rep["shapes"]["gdp_wqkv_gate_19008x5632"]["rows"]["1"]["speedup_x"]
    gemv_m3 = bf12_gemv_rep["shapes"]["gdp_wqkv_gate_19008x5632"]["rows"]["3"]["speedup_x"]
    tc_m64 = bf12_tc_rep["shapes"]["qkv_10752x5632"]["rows"]["64"]["speedup_x"]
    print(
        f"[probe_sm121_wave4] SM121 0.2.4 Wave-4 probe PASSED in {elapsed:.2f}s on {dev_name}: "
        f"8 .so libs 0 spills, BF12 AoT GEMV 19008x5632 M=1 {gemv_m1:.2f}x / M=3 {gemv_m3:.2f}x, "
        f"BF12 TC GEMM M=64 {tc_m64:.2f}x, GDP M=4 {gdp_rep['rows']['4']['aot_median_us']:.1f} us."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
