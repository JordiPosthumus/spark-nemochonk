# SPDX-License-Identifier: Apache-2.0
"""Offline M3 `0-ULP` Bitwise Verification Suite for Wave 12B (`lane-12b-dsa-indexer-tma`).

Verifies (`clang++ -x c++ -std=c++17 -O2 -ffp-contract=off -D__CUDACC__=1 -D__CUDA_ARCH__=1210
-Wall -Wextra -Werror` AND `!__CUDACC__` C++17 host simulation):
1. `sdsa_abi_version() == 4` (preserving `sm121_dsa_abi_version() == 2` and all v1/v2/v3 entrypoints),
   `sdsa_has_sm121_tma()`, `sm121_indexer_v4_launch(..., enable_tma)`, `__launch_bounds__(160, 3)`
   (`T * B = 480 <= 1536`, `136` regs/thread budget, `Carveout = 100`), and `<= 28.5 KiB/CTA`
   bank-conflict-free SMEM (`k_smem[2][32][9]` `144 B` `+4`-bank stride + `warp_partial_smem[R][4][33]`).
2. `4 + 1` Warp-Specialized (`160`-thread) `sm_121a` 1D TMA `L2::evict_first`
   `sm121_indexer_score_kpool_tma_kernel<R>` (`VLLM_NEMOCHONK_SM121_TMA_INDEXER`, default `"1"`,
   also respecting `VLLM_NEMOCHONK_SM121_TMA`):
   - `same_k` MTP verify (`R in {1, 3, 4}`, `1` TMA micro-step per superblock across `R` rows).
   - `!same_k` distinct-request MTP draft batches (`sampled_c8` / `sampled_c16` with shared prefix
     + diverged pages, deduplicating non-adjacent rows into `1..R` pipelined micro-steps).
   - Negative / masked `block_table` `-1` zero-TMA skip (`0` TMA bytes, `-INFINITY` / `kDsaOrdNegInf`).
   - `ext = 65,536` `BlockMax-32` 2-stage pruning with exact float ties, FP8 quiet NaNs (`0x7F`/`0xFF`),
     and `+/-0.0f` (`0-ULP` exact `topk_out` `int32` & raw/selected `float32` score equality + streaming
     `st.global.cs.f32` when `max_ext > blockmax_threshold`).
   - Hybrid `page_stride_bytes` (`BLHNC` layer-strided `k_cache`) and unaligned `+4B` base/stride
     instant fallback to `sm121_indexer_score_kpool_kernel`.
3. Lifted `sm121_indexer_q_quant_scale_clear` token cap (`64 -> 65,535`, `-12` Triton launches per
   `M = 2048` prefill chunk) and 3-rank TP-sharded prefill `q_input_norm + q_quant_scale_clear`
   (`q_input_norm` & `q_quant_scale_clear` strictly on `[rank_s:rank_e]`, `wk_weights_proj` +
   `k_norm_cache_write` full `[M]`, and `wq_b` kept `[M, H]` batch-invariant -> `100% 0-ULP` parity!).

Attribution:
- Modeled on Christopher Owen's SM121 `KPool` + `BlockMax-32` Lightning Indexer architecture and
  `0-ULP` Candidate Process in `christopherowen/spark-ds41f` (Apache-2.0, Copyright 2026 Christopher Owen).
"""

from __future__ import annotations

import ctypes
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
PKG_ROOT = REPO_ROOT / "packages" / "spark_nemochonk"
CSRC_DIR = PKG_ROOT / "spark_nemochonk" / "csrc"

if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

import spark_nemochonk.sm121_dsa as dsa_mod  # noqa: E402

ORD_NEG_INF = np.uint32(0x007FFFFF)
NEG_INF_F32 = np.array([0xFF800000], dtype=np.uint32).view(np.float32)[0]
SB_TMA_BYTES = 32 * 128 + 32 * 4  # 4,224 B per valid micro-step


_CUDA_RUNTIME_STUB = r"""
#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#ifndef __global__
#define __global__
#endif
#ifndef __device__
#define __device__
#endif
#ifndef __host__
#define __host__
#endif
#ifndef __shared__
#define __shared__
#endif
#ifndef __constant__
#define __constant__
#endif
#ifndef __forceinline__
#define __forceinline__ inline
#endif
#ifndef __restrict__
#define __restrict__ __restrict
#endif
#ifndef __align__
#define __align__(n) __attribute__((aligned(n)))
#endif
#ifndef __launch_bounds__
#define __launch_bounds__(...)
#endif

struct dim3 {
    unsigned int x, y, z;
    constexpr dim3(unsigned int vx = 1, unsigned int vy = 1, unsigned int vz = 1)
        : x(vx), y(vy), z(vz) {}
};

struct uint2 { unsigned int x, y; };
struct uint4 { unsigned int x, y, z, w; };
struct int4  { int x, y, z, w; };
struct float2 { float x, y; };
struct float4 { float x, y, z, w; };
inline float4 make_float4(float a, float b, float c, float d) { return {a, b, c, d}; }

enum cudaError_t { cudaSuccess = 0, cudaErrorInvalidValue = 1 };
typedef void* cudaStream_t;

enum cudaFuncAttribute {
    cudaFuncAttributeMaxDynamicSharedMemorySize = 8,
    cudaFuncAttributePreferredSharedMemoryCarveout = 9
};

template <typename T>
inline cudaError_t cudaFuncSetAttribute(T*, cudaFuncAttribute, int) {
    return cudaSuccess;
}
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
inline cudaError_t cudaGetDevice(int* dev) {
    if (dev) *dev = 0;
    return cudaSuccess;
}

static constexpr dim3 blockIdx(0, 0, 0);
static constexpr dim3 blockDim(256, 1, 1);
static constexpr dim3 gridDim(1, 1, 1);
static constexpr dim3 threadIdx(0, 0, 0);

inline void __syncthreads() {}
inline void __syncwarp(unsigned int = 0xffffffffu) {}
inline void __threadfence() {}
inline void __threadfence_block() {}

template <typename T>
inline T __shfl_xor_sync(unsigned int, T v, int, int = 32) { return v; }
template <typename T>
inline T __shfl_down_sync(unsigned int, T v, unsigned int, int = 32) { return v; }
template <typename T>
inline T __shfl_up_sync(unsigned int, T v, unsigned int, int = 32) { return v; }
template <typename T>
inline T __shfl_sync(unsigned int, T v, int, int = 32) { return v; }
inline unsigned int __ballot_sync(unsigned int, int pred) { return pred ? 1u : 0u; }
inline int __popc(unsigned int x) { return __builtin_popcount(x); }
inline int __ffs(int x) { return __builtin_ffs(x); }
inline int __clz(int x) { return x ? __builtin_clz(static_cast<unsigned int>(x)) : 32; }

template <typename T>
inline T __ldg(const T* p) { return *p; }
inline size_t __cvta_generic_to_shared(const void* p) { return reinterpret_cast<size_t>(p); }

inline float __uint_as_float(unsigned int u) {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}
inline unsigned int __float_as_uint(float f) {
    unsigned int u = 0u;
    std::memcpy(&u, &f, sizeof(unsigned int));
    return u;
}

template <typename T>
inline T atomicAdd(T* addr, T val) {
    T old = *addr;
    *addr = old + val;
    return old;
}
inline unsigned int atomicInc(unsigned int* addr, unsigned int limit) {
    unsigned int old = *addr;
    *addr = (old >= limit) ? 0u : (old + 1u);
    return old;
}

inline float __fmaf_rn(float a, float b, float c) { return std::fma(a, b, c); }
inline float __fadd_rn(float a, float b) { return a + b; }
inline float __fsub_rn(float a, float b) { return a - b; }
inline float __fmul_rn(float a, float b) { return a * b; }
inline float __fdiv_rn(float a, float b) { return a / b; }
inline float __fsqrt_rn(float a) { return std::sqrt(a); }
inline float rsqrtf(float a) { return 1.0f / std::sqrt(a); }
"""

_CHEVRON_RE = re.compile(r"<<<[^;{}]+?>>>\s*\(", re.DOTALL)


def _strip_cuda_launch_chevrons(src: str) -> str:
    out: list[str] = []
    pos = 0
    for m in _CHEVRON_RE.finditer(src):
        out.append(src[pos : m.start()])
        inner = m.group(0)[3:]
        close_idx = inner.rfind(">>>")
        cfg = [part.strip() for part in inner[:close_idx].split(",")]
        casts = ", ".join(f"(void)({expr})" for expr in cfg if expr)
        arg_start = m.end()
        depth = 0
        idx = arg_start
        while idx < len(src):
            ch = src[idx]
            if ch == "(":
                depth += 1
            elif ch == ")":
                if depth == 0:
                    break
                depth -= 1
            elif ch == "," and depth == 0:
                break
            idx += 1
        first_arg = src[arg_start:idx]
        out.append(f"(({casts}, {first_arg})")
        pos = idx
    out.append(src[pos:])
    return "".join(out)


def _preprocess_cu_for_clang_cudacc(cu_path: Path) -> str:
    src = cu_path.read_text(encoding="utf-8")
    src = src.replace(
        "extern __shared__ uint8_t raw_smem[];",
        "alignas(16) static uint8_t raw_smem[sizeof(MqaDynamicSmem)];",
    )
    return _strip_cuda_launch_chevrons(src)


@pytest.fixture(scope="module")
def compiled_dsa_v4_libs() -> dict[str, Any]:
    """Compile `sm121_dsa_indexer.cu` under BOTH `-D__CUDACC__=1 -D__CUDA_ARCH__=1210` AND `!__CUDACC__`."""
    clang = shutil.which("clang++") or shutil.which("g++")
    assert clang is not None, "C++17 compiler (clang++/g++) is required"

    tmpdir = Path(tempfile.mkdtemp(prefix="lane_12b_dsa_indexer_tma_"))
    try:
        (tmpdir / "cuda_runtime.h").write_text(_CUDA_RUNTIME_STUB, encoding="utf-8")
        dsa_cu = CSRC_DIR / "sm121_dsa_indexer.cu"
        dsa_prep_cpp = tmpdir / "sm121_dsa_cudacc.cpp"
        dsa_prep_cpp.write_text(_preprocess_cu_for_clang_cudacc(dsa_cu), encoding="utf-8")

        cudacc_1210_flags = [
            clang,
            "-x",
            "c++",
            "-std=c++17",
            "-O2",
            "-ffp-contract=off",
            "-D__CUDACC__=1",
            "-D__CUDA_ARCH__=1210",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{tmpdir}",
            f"-I{CSRC_DIR}",
        ]

        # 1. Pure GPU device + kernel-launch `-Werror` compile (WITHOUT `SM121_CLANG_HOST_SIM`):
        subprocess.run(
            [*cudacc_1210_flags, "-c", str(dsa_prep_cpp), "-o", str(tmpdir / "dsa_gpu_1210.o")],
            check=True,
        )

        # 2. Executable `-D__CUDACC__=1 -D__CUDA_ARCH__=1210 -DSM121_CLANG_HOST_SIM=1` `.so`:
        dsa_cudacc_1210_so = tmpdir / "libsm121_dsa_cudacc_1210.so"
        subprocess.run(
            [
                *cudacc_1210_flags,
                "-DSM121_CLANG_HOST_SIM=1",
                "-shared",
                "-fPIC",
                str(dsa_prep_cpp),
                "-o",
                str(dsa_cudacc_1210_so),
            ],
            check=True,
        )

        # 3. Pre-Blackwell `-D__CUDACC__=1 -D__CUDA_ARCH__=890` `.so` (`sdsa_has_sm121_tma() == 0`):
        dsa_cudacc_890_so = tmpdir / "libsm121_dsa_cudacc_890.so"
        subprocess.run(
            [
                clang,
                "-x",
                "c++",
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-D__CUDACC__=1",
                "-D__CUDA_ARCH__=890",
                "-DSM121_CLANG_HOST_SIM=1",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{tmpdir}",
                f"-I{CSRC_DIR}",
                "-shared",
                "-fPIC",
                str(dsa_prep_cpp),
                "-o",
                str(dsa_cudacc_890_so),
            ],
            check=True,
        )

        # 4. Pure `!__CUDACC__` C++17 host simulator `.so`:
        dsa_host_so = tmpdir / "libsm121_dsa_host.so"
        subprocess.run(
            [
                clang,
                "-x",
                "c++",
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{CSRC_DIR}",
                "-shared",
                "-fPIC",
                str(dsa_cu),
                "-o",
                str(dsa_host_so),
            ],
            check=True,
        )

        cudacc_lib = ctypes.CDLL(str(dsa_cudacc_1210_so))
        assert dsa_mod._configure_dsa_cdll(cudacc_lib)
        sm89_lib = ctypes.CDLL(str(dsa_cudacc_890_so))
        assert dsa_mod._configure_dsa_cdll(sm89_lib)
        host_lib = ctypes.CDLL(str(dsa_host_so))
        assert dsa_mod._configure_dsa_cdll(host_lib)

        yield {
            "tmpdir": tmpdir,
            "clang": clang,
            "cudacc_lib": cudacc_lib,
            "sm89_lib": sm89_lib,
            "host_lib": host_lib,
        }
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


# ============================================================================
# Exact Independent IEEE-754 `0-ULP` Reference Oracles for Indexer Scoring
# ============================================================================

_FP8_LUT = dsa_mod.reference_fp8_e4m3fn_lut_f32()


def _f32_to_ord_u32_np(scores_f32: np.ndarray) -> np.ndarray:
    """Vectorized exact reference for `dsa_f32_to_ord_u32` (`-0.0 == +0.0 -> 0x80000000`, `NaN -> 0x007FFFFF`)."""
    s = np.asarray(scores_f32, dtype=np.float32)
    bits = s.view(np.uint32).copy()
    is_zero = s == 0.0
    is_nan = (bits & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    is_neg = (bits & np.uint32(0x80000000)) != np.uint32(0)
    pos_ord = bits | np.uint32(0x80000000)
    neg_ord = ~bits
    out = np.where(is_neg, neg_ord, pos_ord).astype(np.uint32)
    out = np.where(is_zero, np.uint32(0x80000000), out)
    out = np.where(is_nan, ORD_NEG_INF, out)
    return out


def _reference_indexer_scores_bmax_topk(
    q_u8: np.ndarray,
    weights_f32: np.ndarray,
    k_cache_pages_u8: np.ndarray,
    page_size: int,
    use_mx_scale: bool,
    block_table_i32: np.ndarray,
    batch_rows: np.ndarray,
    exts: np.ndarray,
    topk: int,
    max_width: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact sequential `c8 = 0..7`, `u = 0..15` FP32 FMA + 4-warp pair-tree reference oracle."""
    m_rows, h_q, head_dim = q_u8.shape
    assert head_dim == 128 and (h_q % 8) == 0
    eff_width = max(1, int(max_width))
    num_sb = (eff_width + 31) // 32
    score_stride = num_sb * 32
    num_pages = int(k_cache_pages_u8.shape[0])
    bt_rows, table_width = block_table_i32.shape

    q_f32 = _FP8_LUT[q_u8]  # [M, H_q, 128]
    scores_ref = np.full((m_rows, score_stride), NEG_INF_F32, dtype=np.float32)
    bmax_ref = np.full((m_rows, num_sb), ORD_NEG_INF, dtype=np.uint32)
    topk_ref = np.full((m_rows, topk), -1, dtype=np.int32)

    # Pre-decode all physical pages `[num_pages, page_size, 128]` FP32 keys + `[num_pages, page_size]` scales:
    page_keys_u8 = k_cache_pages_u8[:, : page_size * 128].reshape(num_pages, page_size, 128)
    page_keys_f32 = _FP8_LUT[page_keys_u8]
    raw_sc_u32 = (
        k_cache_pages_u8[:, page_size * 128 : page_size * 132]
        .copy()
        .view(np.uint32)
        .reshape(num_pages, page_size)
    )
    if use_mx_scale:
        sc_bits = ((raw_sc_u32 & np.uint32(0xFF)) << np.uint32(23)).astype(np.uint32)
        page_scales_f32 = sc_bits.view(np.float32)
    else:
        page_scales_f32 = raw_sc_u32.view(np.float32)

    for r in range(m_rows):
        ext = min(max(0, int(exts[r])), eff_width)
        brow = int(batch_rows[r])
        active_sb = (ext + 31) // 32
        for sb in range(active_sb):
            p0 = sb * 32
            lpage = p0 // page_size
            poff = p0 % page_size
            pg = -1
            if 0 <= brow < bt_rows and 0 <= lpage < table_width:
                cand = int(block_table_i32[brow, lpage])
                if 0 <= cand < num_pages:
                    pg = cand
            if pg < 0:
                scores_ref[r, p0 : p0 + 32] = NEG_INF_F32
                bmax_ref[r, sb] = ORD_NEG_INF
                continue

            kf_sb = page_keys_f32[pg, poff : poff + 32]  # [32, 128]
            ks_sb = page_scales_f32[pg, poff : poff + 32]  # [32]
            n_valid = min(32, ext - p0)

            warp_acc = np.zeros((4, n_valid), dtype=np.float32)
            for h_base in range(0, h_q, 8):
                for w in range(4):
                    h0 = h_base + 2 * w
                    h1 = h0 + 1
                    q0 = q_f32[r, h0]
                    q1 = q_f32[r, h1]
                    dot0 = np.zeros((n_valid,), dtype=np.float32)
                    dot1 = np.zeros((n_valid,), dtype=np.float32)
                    # Exact sequential d = 0..127 FP32 FMA (`fma(q[d], kf[d], acc)`):
                    for d in range(128):
                        kv_d = kf_sb[:n_valid, d].astype(np.float64)
                        dot0 = (np.float64(q0[d]) * kv_d + dot0.astype(np.float64)).astype(np.float32)
                        dot1 = (np.float64(q1[d]) * kv_d + dot1.astype(np.float64)).astype(np.float32)
                    r0 = np.where(dot0 > np.float32(0.0), dot0, np.float32(0.0))
                    r1 = np.where(dot1 > np.float32(0.0), dot1, np.float32(0.0))
                    c_even = (r0 * np.float32(weights_f32[r, h0])).astype(np.float32)
                    c_odd = (r1 * np.float32(weights_f32[r, h1])).astype(np.float32)
                    p_sum = (c_even + c_odd).astype(np.float32)
                    if h_base == 0:
                        warp_acc[w] = p_sum
                    else:
                        warp_acc[w] = (warp_acc[w] + p_sum).astype(np.float32)

            sum01 = (warp_acc[0] + warp_acc[1]).astype(np.float32)
            sum23 = (warp_acc[2] + warp_acc[3]).astype(np.float32)
            sum8 = (sum01 + sum23).astype(np.float32)
            sb_scores = (sum8 * ks_sb[:n_valid]).astype(np.float32)
            scores_ref[r, p0 : p0 + n_valid] = sb_scores
            if n_valid < 32:
                scores_ref[r, p0 + n_valid : p0 + 32] = NEG_INF_F32
            ords = _f32_to_ord_u32_np(scores_ref[r, p0 : p0 + 32])
            if n_valid < 32:
                ords[n_valid:] = ORD_NEG_INF
            bmax_ref[r, sb] = np.max(ords)

        if ext > 0:
            row_ords = _f32_to_ord_u32_np(scores_ref[r, :ext])
            selectable = np.flatnonzero(row_ords > ORD_NEG_INF)
            if selectable.size > 0:
                sel_ords = row_ords[selectable]
                # Sort descending by `ord`, breaking ties by lowest index, then emit ascending by index:
                order = np.lexsort((selectable, -sel_ords.astype(np.int64)))
                chosen = np.sort(selectable[order[: min(topk, selectable.size)]]).astype(np.int32)
                topk_ref[r, : chosen.size] = chosen

    return scores_ref, bmax_ref, topk_ref


def _alloc_aligned_k_cache(
    pages_flat_u8: np.ndarray,
    page_size: int,
    *,
    page_stride_bytes: int | None = None,
    base_misalign_bytes: int = 0,
) -> tuple[torch.Tensor, np.ndarray]:
    """Allocate a `[num_pages, page_size, 132]` view with exact base alignment & `page_stride_bytes`."""
    num_pages = int(pages_flat_u8.shape[0])
    min_page_bytes = page_size * dsa_mod.INDEXER_FP8_ROW_BYTES
    assert pages_flat_u8.shape == (num_pages, min_page_bytes)
    stride_b = min_page_bytes if page_stride_bytes is None else int(page_stride_bytes)
    assert stride_b >= min_page_bytes

    total_bytes = num_pages * stride_b + 64
    raw = torch.full((total_bytes,), 0x7E, dtype=torch.uint8)
    want_mod = base_misalign_bytes & 15
    off = 0
    while (int(raw[off].data_ptr()) & 15) != want_mod:
        off += 1

    arena = raw[off : off + num_pages * stride_b].view(num_pages, stride_b)
    arena[:, :min_page_bytes] = torch.from_numpy(pages_flat_u8)
    # Build `[num_pages, page_size, 132]` strided tensor with `stride(0) == stride_b`, `stride(1) == 132`, `stride(2) == 1`:
    view_3d = torch.as_strided(
        raw[off:],
        size=(num_pages, page_size, dsa_mod.INDEXER_FP8_ROW_BYTES),
        stride=(stride_b, dsa_mod.INDEXER_FP8_ROW_BYTES, 1),
    )
    assert (int(view_3d.data_ptr()) & 15) == want_mod
    assert int(view_3d.stride(0)) == stride_b
    # Keep `raw` alive via attribute on returned tensor wrapper not possible on Tensor view directly;
    # `as_strided` shares `raw.untyped_storage()`, so `raw`'s storage stays alive automatically!
    return view_3d, pages_flat_u8


def _make_random_k_pages(
    rng: np.random.Generator,
    num_pages: int,
    page_size: int,
    *,
    use_mx_scale: bool = False,
) -> np.ndarray:
    min_page_bytes = page_size * dsa_mod.INDEXER_FP8_ROW_BYTES
    pages = np.zeros((num_pages, min_page_bytes), dtype=np.uint8)
    kb = rng.integers(0, 256, size=(num_pages, page_size * 128), dtype=np.uint8)
    kb[(kb & 0x7F) == 0x7F] = 0x38  # finite E4M3FN by default
    pages[:, : page_size * 128] = kb
    if use_mx_scale:
        exps = rng.integers(123, 130, size=(num_pages, page_size), dtype=np.uint32)
        sc_words = (exps * np.uint32(0x01010101)).astype(np.uint32)
    else:
        sc_words = rng.uniform(0.02, 0.35, size=(num_pages, page_size)).astype(np.float32).view(np.uint32)
    pages[:, page_size * 128 :] = sc_words.view(np.uint8).reshape(num_pages, page_size * 4)
    return pages


def _invoke_indexer_v4_direct(
    lib: ctypes.CDLL,
    *,
    q_u8: torch.Tensor,
    weights_f32: torch.Tensor,
    k_cache: torch.Tensor,
    use_mx_scale: bool,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor | None,
    row_to_batch: torch.Tensor | None = None,
    batch_group_div: int = 1,
    cu_seq_lens: torch.Tensor | None = None,
    num_reqs: int = 0,
    cu_seqlen_ks: torch.Tensor | None = None,
    cu_seqlen_ke: torch.Tensor | None = None,
    topk: int = 2048,
    max_width: int,
    row_group: int = 0,
    blockmax_threshold: int = dsa_mod.BLOCKMAX_THRESHOLD,
    enable_tma: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Call `sm121_indexer_v4_launch` and return `(topk_out, scores_view, bmax_view)` from `scratch`."""
    total_m, h_q, _ = (int(x) for x in q_u8.shape)
    num_pages, page_size, _ = (int(x) for x in k_cache.shape)
    eff_w = max(1, int(max_width))
    num_sb = (eff_w + 31) // 32
    score_stride = num_sb * 32
    scores_bytes = ((total_m * score_stride * 4) + 255) & ~255
    scratch_bytes = int(lib.sm121_indexer_scratch_bytes(max(1, total_m), eff_w)) + 512
    scratch = torch.zeros((scratch_bytes,), dtype=torch.uint8)
    topk_out = torch.full((total_m, topk), -77, dtype=torch.int32)

    rc = int(
        lib.sm121_indexer_v4_launch(
            ctypes.c_void_p(int(q_u8.data_ptr())),
            int(q_u8.stride(0)),
            int(q_u8.stride(1)),
            ctypes.c_void_p(int(weights_f32.data_ptr())),
            int(weights_f32.stride(0)),
            ctypes.c_void_p(int(k_cache.data_ptr())),
            num_pages,
            page_size,
            int(k_cache.stride(0)),
            1 if use_mx_scale else 0,
            ctypes.c_void_p(int(block_table.data_ptr())),
            int(block_table.shape[0]),
            int(block_table.stride(0)),
            int(block_table.shape[1]),
            ctypes.c_void_p(int(seq_lens.data_ptr())) if seq_lens is not None else ctypes.c_void_p(0),
            ctypes.c_void_p(int(row_to_batch.data_ptr())) if row_to_batch is not None else ctypes.c_void_p(0),
            int(batch_group_div),
            ctypes.c_void_p(int(cu_seq_lens.data_ptr())) if cu_seq_lens is not None else ctypes.c_void_p(0),
            int(num_reqs),
            ctypes.c_void_p(int(cu_seqlen_ks.data_ptr())) if cu_seqlen_ks is not None else ctypes.c_void_p(0),
            ctypes.c_void_p(int(cu_seqlen_ke.data_ptr())) if cu_seqlen_ke is not None else ctypes.c_void_p(0),
            ctypes.c_void_p(int(topk_out.data_ptr())),
            int(topk_out.stride(0)),
            ctypes.c_void_p(int(scratch.data_ptr())),
            scratch_bytes,
            total_m,
            h_q,
            int(topk),
            eff_w,
            int(row_group),
            int(blockmax_threshold),
            int(enable_tma),
            ctypes.c_void_p(0),
        )
    )
    assert rc == 0, f"sm121_indexer_v4_launch failed with rc={rc}"

    scores_view = (
        scratch[: total_m * score_stride * 4]
        .view(torch.float32)
        .reshape(total_m, score_stride)
        .clone()
    )
    bmax_view = (
        scratch[scores_bytes : scores_bytes + total_m * num_sb * 4]
        .view(torch.uint32)
        .reshape(total_m, num_sb)
        .clone()
    )
    return topk_out, scores_view, bmax_view


# ============================================================================
# 1. ABI v4, `sdsa_has_sm121_tma()`, Launch Bounds, & SMEM Budget Audit
# ============================================================================


def test_abi_v4_symbols_launch_bounds_and_smem_budget(
    compiled_dsa_v4_libs: dict[str, Any],
) -> None:
    cudacc_lib = compiled_dsa_v4_libs["cudacc_lib"]
    sm89_lib = compiled_dsa_v4_libs["sm89_lib"]
    host_lib = compiled_dsa_v4_libs["host_lib"]

    for lib in (cudacc_lib, host_lib):
        assert int(lib.sm121_dsa_abi_version()) == 2
        assert int(lib.sdsa_abi_version()) == 4
        assert int(lib.sdsa_has_sm121_tma()) == 1
        assert int(lib._sm121_dsa_abi) == 4
        for sym in (
            "sm121_indexer_launch",
            "sm121_indexer_v4_launch",
            "sm121_indexer_scratch_bytes",
            "sm121_indexer_prologue_launch",
            "sm121_indexer_q_quant_scale_clear_launch",
            "sm121_sparse_mqa_launch",
            "sm121_sparse_mqa_v3_launch",
        ):
            assert hasattr(lib, sym), f"Missing ABI symbol {sym}"

    # Under `__CUDA_ARCH__ == 890 < 1200`, `sdsa_has_sm121_tma()` must report `0`
    # and `sm121_indexer_v4_launch(..., enable_tma=1)` must auto-fallback cleanly to SIMT:
    assert int(sm89_lib.sm121_dsa_abi_version()) == 2
    assert int(sm89_lib.sdsa_abi_version()) == 4
    assert int(sm89_lib.sdsa_has_sm121_tma()) == 0

    src = (CSRC_DIR / "sm121_dsa_indexer.cu").read_text(encoding="utf-8")
    const_map = {
        "kIndexerScoreThreads": 128,
        "kIndexerTmaThreads": 160,
        "kIndexerTopKThreads": 512,
        "kMqaCtaThreads": 256,
        "kMqaTmaThreads": 288,
        "kIndexerPrologueThreads": 256,
    }
    lb_matches = re.findall(r"__launch_bounds__\(\s*([A-Za-z0-9_]+)\s*,\s*([0-9]+)\s*\)", src)
    assert len(lb_matches) >= 10
    seen_160_3 = False
    for t_tok, b_tok in lb_matches:
        t_val = int(t_tok) if t_tok.isdigit() else const_map[t_tok]
        b_val = int(b_tok)
        assert t_val * b_val <= 1536, f"__launch_bounds__({t_val}, {b_val}) exceeds 1536 threads/SM"
        if t_val == 160 and b_val == 3:
            seen_160_3 = True
    assert seen_160_3, "Missing __launch_bounds__(160, 3) on sm121_indexer_score_kpool_tma_kernel"

    # Verify SMEM arrays, 144B (+4-bank) key stride, L2::evict_first TMA, math_warps_sync_128, & streaming stores:
    assert "Pack16 k_smem[2][kIndexerSuperblock][9];" in src
    assert "float warp_partial_smem[R][4][kIndexerSuperblock + 1];" in src
    assert "cp_async_bulk_g2s_evict_first(" in src
    assert "math_warps_sync_128();" in src
    assert "tma_fence_acq_rel_cta();" in src
    assert "tma_fence_view_async_shared();" in src
    assert "st.global.cs.f32" in src


# ============================================================================
# 2. `same_k` MTP Verify (`R in {1, 3, 4}`, `1` Micro-Step/SB, `0-ULP`)
# ============================================================================


@pytest.mark.parametrize("row_group", [1, 3, 4])
@pytest.mark.parametrize("use_mx_scale", [False, True])
def test_tma_indexer_same_k_mtp_verify_zero_ulp_and_single_microstep(
    compiled_dsa_v4_libs: dict[str, Any],
    row_group: int,
    use_mx_scale: bool,
) -> None:
    """Prove `0-ULP` parity & exact `1` TMA micro-step/superblock on `same_k` MTP verify (`R in {1, 3, 4}`)."""
    for lib in (compiled_dsa_v4_libs["cudacc_lib"], compiled_dsa_v4_libs["host_lib"]):
        rng = np.random.default_rng(12000 + row_group * 97 + int(use_mx_scale))
        num_decodes = 3
        total_m = num_decodes * row_group
        h_q = 16 if (row_group == 3 and use_mx_scale) else 8
        page_size = 64
        num_pages = 24
        max_blocks_per_req = 7
        max_width = max_blocks_per_req * page_size  # 448
        topk = 128

        q_np = rng.integers(0, 256, size=(total_m, h_q, 128), dtype=np.uint8)
        q_np[(q_np & 0x7F) == 0x7F] = 0x3C
        w_np = rng.normal(0.05, 0.25, size=(total_m, h_q)).astype(np.float32)
        pages_np = _make_random_k_pages(rng, num_pages, page_size, use_mx_scale=use_mx_scale)
        k_cache, _ = _alloc_aligned_k_cache(pages_np, page_size)

        bt_np = np.zeros((num_decodes, max_blocks_per_req), dtype=np.int32)
        for req in range(num_decodes):
            bt_np[req] = rng.choice(num_pages, size=max_blocks_per_req, replace=False).astype(np.int32)

        # Request-aligned MTP verify causal lengths `[base + 0, ..., base + R - 1]`:
        base_lens = [385, 257, 412]
        sl_2d = np.zeros((num_decodes, row_group), dtype=np.int32)
        for req in range(num_decodes):
            for dr in range(row_group):
                sl_2d[req, dr] = base_lens[req] + dr
        sl_1d_np = sl_2d.reshape(-1)
        batch_rows_np = np.repeat(np.arange(num_decodes, dtype=np.int32), row_group)

        q_t = torch.from_numpy(q_np)
        w_t = torch.from_numpy(w_np)
        bt_t = torch.from_numpy(bt_np)
        sl_t = torch.from_numpy(sl_1d_np)

        topk_tma, scores_tma, bmax_tma = _invoke_indexer_v4_direct(
            lib,
            q_u8=q_t,
            weights_f32=w_t,
            k_cache=k_cache,
            use_mx_scale=use_mx_scale,
            block_table=bt_t,
            seq_lens=sl_t,
            batch_group_div=row_group,
            topk=topk,
            max_width=max_width,
            row_group=row_group,
            enable_tma=1,
        )
        assert int(lib.sm121_indexer_last_used_tma()) == 1
        tma_steps = int(lib.sm121_indexer_last_tma_microsteps())
        tma_bytes = int(lib.sm121_indexer_last_tma_bytes())
        assert int(lib.sm121_indexer_last_stream_cs_stores()) == 0  # max_ext <= 32768

        # Exact expected `1` micro-step per active superblock of each request (`R`-way KPool reuse!):
        expected_steps = sum((int(sl_2d[req, -1]) + 31) // 32 for req in range(num_decodes))
        assert tma_steps == expected_steps
        assert tma_bytes == expected_steps * SB_TMA_BYTES

        topk_simt, scores_simt, bmax_simt = _invoke_indexer_v4_direct(
            lib,
            q_u8=q_t,
            weights_f32=w_t,
            k_cache=k_cache,
            use_mx_scale=use_mx_scale,
            block_table=bt_t,
            seq_lens=sl_t,
            batch_group_div=row_group,
            topk=topk,
            max_width=max_width,
            row_group=row_group,
            enable_tma=0,
        )
        assert int(lib.sm121_indexer_last_used_tma()) == 0

        scores_ref, bmax_ref, topk_ref = _reference_indexer_scores_bmax_topk(
            q_np, w_np, pages_np, page_size, use_mx_scale, bt_np, batch_rows_np, sl_1d_np, topk, max_width
        )

        assert torch.equal(topk_tma, topk_simt)
        np.testing.assert_array_equal(topk_tma.numpy(), topk_ref)

        for r in range(total_m):
            active_sb = (int(sl_1d_np[r]) + 31) // 32
            active_cols = active_sb * 32
            assert torch.equal(
                scores_tma[r, :active_cols].view(torch.uint32),
                scores_simt[r, :active_cols].view(torch.uint32),
            )
            np.testing.assert_array_equal(
                scores_tma[r, :active_cols].view(torch.uint32).numpy(),
                scores_ref[r, :active_cols].view(np.uint32),
            )
            np.testing.assert_array_equal(bmax_tma[r, :active_sb].numpy(), bmax_ref[r, :active_sb])


# ============================================================================
# 3. `!same_k` Distinct-Request MTP Draft Batches (`sampled_c8` & `sampled_c16`)
# ============================================================================


@pytest.mark.parametrize("concurrency,row_group", [(8, 3), (8, 4), (16, 4)])
def test_tma_indexer_not_same_k_distinct_request_mtp_draft_batches_c8_c16(
    compiled_dsa_v4_libs: dict[str, Any],
    concurrency: int,
    row_group: int,
) -> None:
    """Verify `!same_k` distinct-request MTP draft steps (`c=8/16`) with shared prefix + diverged pages."""
    lib = compiled_dsa_v4_libs["cudacc_lib"]
    prev = dsa_mod._set_sm121_dsa_lib_for_testing(lib)
    try:
        rng = np.random.default_rng(31000 + concurrency * 19 + row_group)
        h_q = 8
        page_size = 64
        num_pages = 80
        shared_prefix_pages = [3, 17]  # 128 shared system-prompt prefix tokens
        max_blocks = 8
        max_width = max_blocks * page_size  # 512
        topk = 96

        q_np = rng.integers(0, 256, size=(concurrency, h_q, 128), dtype=np.uint8)
        q_np[(q_np & 0x7F) == 0x7F] = 0x38
        w_np = rng.normal(0.02, 0.3, size=(concurrency, h_q)).astype(np.float32)
        pages_np = _make_random_k_pages(rng, num_pages, page_size, use_mx_scale=False)
        k_cache, _ = _alloc_aligned_k_cache(pages_np, page_size)

        bt_np = np.full((concurrency, max_blocks), -1, dtype=np.int32)
        seq_lens_np = np.zeros((concurrency,), dtype=np.int32)
        avail_pages = [p for p in range(num_pages) if p not in shared_prefix_pages and p != 41]

        for req in range(concurrency):
            # All requests share pages 0..1; even non-adjacent requests (e.g. req 0 and req 2) also share page 2!
            bt_np[req, 0] = shared_prefix_pages[0]
            bt_np[req, 1] = shared_prefix_pages[1]
            bt_np[req, 2] = 41 if (req % 2 == 0) else avail_pages[(req * 5) % len(avail_pages)]
            chosen = rng.choice(avail_pages, size=max_blocks - 3, replace=False)
            bt_np[req, 3:] = chosen.astype(np.int32)
            # Ragged lengths spanning `140 .. 505`:
            seq_lens_np[req] = 140 + ((req * 73) % (max_width - 145))

        q_t = torch.from_numpy(q_np)
        w_t = torch.from_numpy(w_np)
        bt_t = torch.from_numpy(bt_np)
        sl_t = torch.from_numpy(seq_lens_np)

        topk_tma, scores_tma, bmax_tma = _invoke_indexer_v4_direct(
            lib,
            q_u8=q_t,
            weights_f32=w_t,
            k_cache=k_cache,
            use_mx_scale=False,
            block_table=bt_t,
            seq_lens=sl_t,
            batch_group_div=1,
            topk=topk,
            max_width=max_width,
            row_group=row_group,
            enable_tma=1,
        )
        assert int(lib.sm121_indexer_last_used_tma()) == 1
        tma_steps = int(lib.sm121_indexer_last_tma_microsteps())

        # Compute exact expected grouped micro-steps across all `row_group` clusters and superblocks:
        expected_steps = 0
        for r0 in range(0, concurrency, row_group):
            r1 = min(concurrency, r0 + row_group)
            grp_max_ext = int(np.max(seq_lens_np[r0:r1]))
            for sb in range((grp_max_ext + 31) // 32):
                p0 = sb * 32
                lp = p0 // page_size
                uniq_pgs = {
                    int(bt_np[r, lp])
                    for r in range(r0, r1)
                    if p0 < int(seq_lens_np[r]) and int(bt_np[r, lp]) >= 0
                }
                expected_steps += len(uniq_pgs)
        assert tma_steps == expected_steps
        assert int(lib.sm121_indexer_last_tma_bytes()) == expected_steps * SB_TMA_BYTES

        topk_simt, scores_simt, bmax_simt = _invoke_indexer_v4_direct(
            lib,
            q_u8=q_t,
            weights_f32=w_t,
            k_cache=k_cache,
            use_mx_scale=False,
            block_table=bt_t,
            seq_lens=sl_t,
            batch_group_div=1,
            topk=topk,
            max_width=max_width,
            row_group=row_group,
            enable_tma=0,
        )
        assert int(lib.sm121_indexer_last_used_tma()) == 0
        assert torch.equal(topk_tma, topk_simt)

        batch_rows_np = np.arange(concurrency, dtype=np.int32)
        scores_ref, bmax_ref, topk_ref = _reference_indexer_scores_bmax_topk(
            q_np, w_np, pages_np, page_size, False, bt_np, batch_rows_np, seq_lens_np, topk, max_width
        )
        np.testing.assert_array_equal(topk_tma.numpy(), topk_ref)
        for r in range(concurrency):
            active_sb = (int(seq_lens_np[r]) + 31) // 32
            assert torch.equal(
                scores_tma[r, : active_sb * 32].view(torch.uint32),
                scores_simt[r, : active_sb * 32].view(torch.uint32),
            )
            np.testing.assert_array_equal(
                scores_tma[r, : active_sb * 32].view(torch.uint32).numpy(),
                scores_ref[r, : active_sb * 32].view(np.uint32),
            )
            np.testing.assert_array_equal(bmax_tma[r, :active_sb].numpy(), bmax_ref[r, :active_sb])

        # Also verify end-to-end Python `try_sm121_dsa_indexer_from_metadata` dispatch:
        topk_py = torch.full((concurrency, topk), -9, dtype=torch.int32)
        meta = SimpleNamespace(
            num_decode_tokens=concurrency,
            num_decodes=concurrency,
            num_prefill_tokens=0,
            max_seq_len=max_width,
            decode=SimpleNamespace(block_table=bt_t, seq_lens=sl_t, requires_padding=False),
            prefill=None,
        )
        ok = dsa_mod.try_sm121_dsa_indexer_from_metadata(
            q_fp8=q_t,
            weights=w_t,
            kv_cache=k_cache,
            metadata=meta,
            topk_indices_buffer=topk_py,
            topk_tokens=topk,
            use_mx_scale=False,
            dcp_world_size=1,
            allow_cpu_for_testing=True,
        )
        assert ok is True
        assert int(lib.sm121_indexer_last_used_tma()) == 1
        assert torch.equal(topk_py, topk_tma)
    finally:
        dsa_mod._restore_sm121_dsa_lib_for_testing(prev)


# ============================================================================
# 4. Negative / Masked `block_table` `-1` Zero-TMA Skip
# ============================================================================


def test_tma_indexer_negative_block_table_zero_tma_bytes_and_mixed_masking(
    compiled_dsa_v4_libs: dict[str, Any],
) -> None:
    """Verify `block_table == -1` unmapped pages emit `0` TMA bytes and write `-INFINITY` / `kDsaOrdNegInf`."""
    lib = compiled_dsa_v4_libs["cudacc_lib"]
    rng = np.random.default_rng(44001)
    m_rows = 4
    h_q = 8
    page_size = 64
    num_pages = 12
    max_blocks = 4
    max_width = max_blocks * page_size  # 256
    topk = 64

    q_np = rng.integers(0, 256, size=(m_rows, h_q, 128), dtype=np.uint8)
    q_np[(q_np & 0x7F) == 0x7F] = 0x38
    w_np = rng.uniform(0.05, 0.3, size=(m_rows, h_q)).astype(np.float32)
    pages_np = _make_random_k_pages(rng, num_pages, page_size)
    k_cache, _ = _alloc_aligned_k_cache(pages_np, page_size)
    sl_np = np.array([256, 200, 192, 150], dtype=np.int32)

    # Case A: 100% unmapped `-1` `block_table` -> strictly `0` TMA micro-steps & `0` TMA bytes!
    bt_all_neg = torch.full((m_rows, max_blocks), -1, dtype=torch.int32)
    topk_neg, scores_neg, bmax_neg = _invoke_indexer_v4_direct(
        lib,
        q_u8=torch.from_numpy(q_np),
        weights_f32=torch.from_numpy(w_np),
        k_cache=k_cache,
        use_mx_scale=False,
        block_table=bt_all_neg,
        seq_lens=torch.from_numpy(sl_np),
        topk=topk,
        max_width=max_width,
        row_group=4,
        enable_tma=1,
    )
    assert int(lib.sm121_indexer_last_used_tma()) == 1
    assert int(lib.sm121_indexer_last_tma_microsteps()) == 0
    assert int(lib.sm121_indexer_last_tma_bytes()) == 0
    assert torch.all(topk_neg == -1)
    for r in range(m_rows):
        active_sb = (int(sl_np[r]) + 31) // 32
        assert torch.all(torch.isneginf(scores_neg[r, : active_sb * 32]))
        np.testing.assert_array_equal(
            bmax_neg[r, :active_sb].numpy(),
            np.full((active_sb,), ORD_NEG_INF, dtype=np.uint32),
        )

    # Case B: Mixed valid + `-1` (and out-of-range `>= num_pages`) pages within the same `R = 4` group:
    bt_mixed_np = np.array(
        [
            [2, -1, 5, 9],
            [2, -1, -1, 9],
            [-1, 7, 5, -5],
            [-1, -1, 999, -1],  # `999 >= num_pages` treated identically to `-1` (`0` TMA bytes!)
        ],
        dtype=np.int32,
    )
    bt_mixed_t = torch.from_numpy(bt_mixed_np)
    topk_tma, scores_tma, bmax_tma = _invoke_indexer_v4_direct(
        lib,
        q_u8=torch.from_numpy(q_np),
        weights_f32=torch.from_numpy(w_np),
        k_cache=k_cache,
        use_mx_scale=False,
        block_table=bt_mixed_t,
        seq_lens=torch.from_numpy(sl_np),
        topk=topk,
        max_width=max_width,
        row_group=4,
        enable_tma=1,
    )
    assert int(lib.sm121_indexer_last_used_tma()) == 1

    expected_valid_steps = 0
    for sb in range(max_width // 32):
        p0 = sb * 32
        lp = p0 // page_size
        valid_pgs = {
            int(bt_mixed_np[r, lp])
            for r in range(m_rows)
            if p0 < int(sl_np[r]) and 0 <= int(bt_mixed_np[r, lp]) < num_pages
        }
        expected_valid_steps += len(valid_pgs)
    assert int(lib.sm121_indexer_last_tma_microsteps()) == expected_valid_steps
    assert int(lib.sm121_indexer_last_tma_bytes()) == expected_valid_steps * SB_TMA_BYTES

    topk_simt, scores_simt, bmax_simt = _invoke_indexer_v4_direct(
        lib,
        q_u8=torch.from_numpy(q_np),
        weights_f32=torch.from_numpy(w_np),
        k_cache=k_cache,
        use_mx_scale=False,
        block_table=bt_mixed_t,
        seq_lens=torch.from_numpy(sl_np),
        topk=topk,
        max_width=max_width,
        row_group=4,
        enable_tma=0,
    )
    scores_ref, bmax_ref, topk_ref = _reference_indexer_scores_bmax_topk(
        q_np, w_np, pages_np, page_size, False, bt_mixed_np, np.arange(m_rows), sl_np, topk, max_width
    )
    assert torch.equal(topk_tma, topk_simt)
    np.testing.assert_array_equal(topk_tma.numpy(), topk_ref)
    for r in range(m_rows):
        active_sb = (int(sl_np[r]) + 31) // 32
        assert torch.equal(
            scores_tma[r, : active_sb * 32].view(torch.uint32),
            scores_simt[r, : active_sb * 32].view(torch.uint32),
        )
        np.testing.assert_array_equal(bmax_tma[r, :active_sb].numpy(), bmax_ref[r, :active_sb])


# ============================================================================
# 5. `ext = 65,536` `BlockMax-32` 2-Stage Pruning + Ties / NaNs / `+/-0.0f`
# ============================================================================


@pytest.mark.parametrize("topk", [512, 2048])
def test_tma_indexer_ext_65536_blockmax32_ties_nans_signed_zeros_zero_ulp(
    compiled_dsa_v4_libs: dict[str, Any],
    topk: int,
) -> None:
    """Prove `0-ULP` `topk_out` `int32` & score equality + `st.global.cs.f32` at `ext = 65,536`."""
    lib = compiled_dsa_v4_libs["cudacc_lib"]
    rng = np.random.default_rng(65536 + topk)
    ext = 65536  # > 32,768 BLOCKMAX_THRESHOLD -> triggers 2-stage BlockMax-32 + st.global.cs.f32!
    page_size = 64
    # Reuse a 64-page physical pool mapped repeatedly across 1,024 logical pages + special pages
    # to construct massive cross-superblock score ties, FP8 quiet NaNs (`0x7F`/`0xFF`), and `+/-0.0f`!
    num_pages = 64
    logical_pages = ext // page_size  # 1,024
    m_rows = 3  # R = 3 MTP verify sharing 65,536-token context
    h_q = 8

    q_np = rng.integers(0, 256, size=(m_rows, h_q, 128), dtype=np.uint8)
    q_np[(q_np & 0x7F) == 0x7F] = 0x38
    # Row 1: mix negative and positive weights so `relu(dot <= 0) * (-w)` emits IEEE `-0.0f`
    # alongside `+0.0f` (`relu(dot <= 0) * (+w)`), exercising `-0.0f == +0.0f` canonicalization!
    w_np = rng.uniform(0.05, 0.35, size=(m_rows, h_q)).astype(np.float32)
    w_np[1, ::2] = -0.25

    pages_np = _make_random_k_pages(rng, num_pages, page_size, use_mx_scale=False)
    # Page 0: all-zero keys -> produces exact `0.0f` / `-0.0f` multi-thousand-way ties!
    pages_np[0, : page_size * 128] = 0x00
    # Page 1: negative keys (`0xB8 = -1.0` against positive Q on row 2) + FP8 quiet NaNs `0x7F` & `0xFF`:
    pages_np[1, : page_size * 128] = 0xB8
    pages_np[1, 3 * 128 + 17] = 0x7F   # +NaN key at offset 3
    pages_np[1, 35 * 128 + 91] = 0xFF  # -NaN key at offset 35 (second superblock of page 1!)
    q_np[2, :] = 0x38  # +1.0 across all heads/dims on row 2 -> negative dot -> ReLU 0 -> +0.0f ties!

    k_cache, _ = _alloc_aligned_k_cache(pages_np, page_size)

    # Repeating physical pages across 1,024 logical pages guarantees 16+ exact float32 score ties
    # for EVERY surviving score across widely separated superblocks!
    bt_row = np.array([(lp * 13 + (lp // 37)) % num_pages for lp in range(logical_pages)], dtype=np.int32)
    bt_row[5] = 0
    bt_row[19] = 1
    bt_row[511] = 1
    bt_row[1023] = 0
    bt_np = bt_row[None, :]  # [1, 1024] shared across all 3 MTP verify rows

    sl_np = np.array([ext - 2, ext - 1, ext], dtype=np.int32)
    q_t = torch.from_numpy(q_np)
    w_t = torch.from_numpy(w_np)
    bt_t = torch.from_numpy(bt_np)
    sl_t = torch.from_numpy(sl_np)

    # 1. 2-stage `BlockMax-32` (`blockmax_threshold = 32768 < 65536`) with `160`-thread TMA:
    topk_tma, scores_tma, bmax_tma = _invoke_indexer_v4_direct(
        lib,
        q_u8=q_t,
        weights_f32=w_t,
        k_cache=k_cache,
        use_mx_scale=False,
        block_table=bt_t,
        seq_lens=sl_t,
        batch_group_div=m_rows,
        topk=topk,
        max_width=ext,
        row_group=3,
        blockmax_threshold=32768,
        enable_tma=1,
    )
    assert int(lib.sm121_indexer_last_used_tma()) == 1
    assert int(lib.sm121_indexer_last_tma_microsteps()) == ext // 32  # 2,048 shared micro-steps!
    assert int(lib.sm121_indexer_last_stream_cs_stores()) == m_rows * ext  # streaming st.global.cs.f32 active!

    # 2. 1-stage dense Top-K (`blockmax_threshold = 131072 > 65536`) with `128`-thread SIMT:
    topk_dense_simt, scores_simt, bmax_simt = _invoke_indexer_v4_direct(
        lib,
        q_u8=q_t,
        weights_f32=w_t,
        k_cache=k_cache,
        use_mx_scale=False,
        block_table=bt_t,
        seq_lens=sl_t,
        batch_group_div=m_rows,
        topk=topk,
        max_width=ext,
        row_group=3,
        blockmax_threshold=131072,
        enable_tma=0,
    )
    assert int(lib.sm121_indexer_last_used_tma()) == 0

    # 3. Independent Python IEEE-754 `0-ULP` reference oracle:
    scores_ref, bmax_ref, topk_ref = _reference_indexer_scores_bmax_topk(
        q_np, w_np, pages_np, page_size, False, bt_np, np.zeros(m_rows, dtype=np.int32), sl_np, topk, ext
    )

    # Strict `0-ULP` equality on `topk_out` `int32` indices, all 65,536 raw `float32` scores, & selected scores:
    assert torch.equal(topk_tma, topk_dense_simt)
    np.testing.assert_array_equal(topk_tma.numpy(), topk_ref)
    assert torch.equal(scores_tma.view(torch.uint32), scores_simt.view(torch.uint32))
    np.testing.assert_array_equal(scores_tma.view(torch.uint32).numpy(), scores_ref.view(np.uint32))
    np.testing.assert_array_equal(bmax_tma.numpy(), bmax_ref)

    # Confirm NaN positions (`lp in {19, 511}`, offsets `{3, 35}`) were NEVER selected in `topk_out`:
    nan_positions = {19 * 64 + 3, 19 * 64 + 35, 511 * 64 + 3, 511 * 64 + 35}
    selected_set = set(topk_tma.numpy().reshape(-1).tolist())
    assert nan_positions.isdisjoint(selected_set)

    # Confirm selected `topk` scores per row match 100% `0-ULP` (`uint32` bits):
    for r in range(m_rows):
        valid_sel = topk_tma[r][topk_tma[r] >= 0].long()
        assert valid_sel.numel() == topk
        # Ascending index order guaranteed by contiguous-slice radix compaction:
        assert torch.all(valid_sel[1:] > valid_sel[:-1])
        gathered_tma_u32 = scores_tma[r, valid_sel].view(torch.uint32).numpy()
        gathered_ref_u32 = scores_ref[r, valid_sel.numpy()].view(np.uint32)
        np.testing.assert_array_equal(gathered_tma_u32, gathered_ref_u32)


# ============================================================================
# 6. Hybrid `page_stride_bytes` & Unaligned `+4B` / Env-Toggle Fallbacks
# ============================================================================


def test_tma_indexer_hybrid_page_stride_and_unaligned_4b_and_env_fallbacks(
    compiled_dsa_v4_libs: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify hybrid strided `page_stride_bytes` TMA fast path + `+4B` base/stride & env fallbacks."""
    lib = compiled_dsa_v4_libs["cudacc_lib"]
    prev = dsa_mod._set_sm121_dsa_lib_for_testing(lib)
    try:
        rng = np.random.default_rng(77007)
        m_rows = 4
        h_q = 8
        page_size = 64
        num_pages = 16
        max_blocks = 5
        max_width = max_blocks * page_size  # 320
        topk = 64

        q_np = rng.integers(0, 256, size=(m_rows, h_q, 128), dtype=np.uint8)
        q_np[(q_np & 0x7F) == 0x7F] = 0x38
        w_np = rng.uniform(0.05, 0.25, size=(m_rows, h_q)).astype(np.float32)
        pages_np = _make_random_k_pages(rng, num_pages, page_size, use_mx_scale=True)

        bt_np = np.array([[14, 2, 11, 0, 7]], dtype=np.int32)
        sl_np = np.array([290, 291, 292, 293], dtype=np.int32)
        q_t = torch.from_numpy(q_np)
        w_t = torch.from_numpy(w_np)
        bt_t = torch.from_numpy(bt_np)
        sl_t = torch.from_numpy(sl_np)

        # 1. Hybrid 16B-aligned `page_stride_bytes = 3 * (64 * 132) + 64 = 25,408` (`BLHNC` layer-interleaved pool):
        hybrid_stride = 3 * (page_size * dsa_mod.INDEXER_FP8_ROW_BYTES) + 64
        assert (hybrid_stride & 15) == 0
        k_hybrid, _ = _alloc_aligned_k_cache(
            pages_np, page_size, page_stride_bytes=hybrid_stride, base_misalign_bytes=0
        )
        topk_hyb, scores_hyb, _ = _invoke_indexer_v4_direct(
            lib,
            q_u8=q_t,
            weights_f32=w_t,
            k_cache=k_hybrid,
            use_mx_scale=True,
            block_table=bt_t,
            seq_lens=sl_t,
            batch_group_div=m_rows,
            topk=topk,
            max_width=max_width,
            row_group=4,
            enable_tma=1,
        )
        assert int(lib.sm121_indexer_last_used_tma()) == 1

        scores_ref, _, topk_ref = _reference_indexer_scores_bmax_topk(
            q_np, w_np, pages_np, page_size, True, bt_np, np.zeros(m_rows, dtype=np.int32), sl_np, topk, max_width
        )
        np.testing.assert_array_equal(topk_hyb.numpy(), topk_ref)

        # 2. Unaligned `+4B` `k_cache` base pointer -> instant fallback to `sm121_indexer_score_kpool_kernel`:
        k_mis_base, _ = _alloc_aligned_k_cache(
            pages_np, page_size, page_stride_bytes=hybrid_stride, base_misalign_bytes=4
        )
        topk_mis_base, scores_mis_base, _ = _invoke_indexer_v4_direct(
            lib,
            q_u8=q_t,
            weights_f32=w_t,
            k_cache=k_mis_base,
            use_mx_scale=True,
            block_table=bt_t,
            seq_lens=sl_t,
            batch_group_div=m_rows,
            topk=topk,
            max_width=max_width,
            row_group=4,
            enable_tma=1,
        )
        assert int(lib.sm121_indexer_last_used_tma()) == 0
        assert torch.equal(topk_mis_base, topk_hyb)
        assert torch.equal(scores_mis_base.view(torch.uint32), scores_hyb.view(torch.uint32))

        # 3. Unaligned `+4B` `page_stride_bytes` (`8448 + 4 = 8452`) -> instant fallback with `0-ULP` parity:
        k_mis_stride, _ = _alloc_aligned_k_cache(
            pages_np,
            page_size,
            page_stride_bytes=page_size * dsa_mod.INDEXER_FP8_ROW_BYTES + 4,
            base_misalign_bytes=0,
        )
        topk_mis_stride, scores_mis_stride, _ = _invoke_indexer_v4_direct(
            lib,
            q_u8=q_t,
            weights_f32=w_t,
            k_cache=k_mis_stride,
            use_mx_scale=True,
            block_table=bt_t,
            seq_lens=sl_t,
            batch_group_div=m_rows,
            topk=topk,
            max_width=max_width,
            row_group=4,
            enable_tma=1,
        )
        assert int(lib.sm121_indexer_last_used_tma()) == 0
        assert torch.equal(topk_mis_stride, topk_hyb)
        assert torch.equal(scores_mis_stride.view(torch.uint32), scores_hyb.view(torch.uint32))

        # 4. `VLLM_NEMOCHONK_SM121_TMA_INDEXER="0"` & `VLLM_NEMOCHONK_SM121_TMA="0"` toggles:
        meta = SimpleNamespace(
            num_decode_tokens=m_rows,
            num_decodes=1,
            num_prefill_tokens=0,
            max_seq_len=max_width,
            decode=SimpleNamespace(
                block_table=bt_t, seq_lens=sl_t.view(1, m_rows), requires_padding=False
            ),
            prefill=None,
        )
        for env_key in ("VLLM_NEMOCHONK_SM121_TMA_INDEXER", "VLLM_NEMOCHONK_SM121_TMA"):
            monkeypatch.setenv("VLLM_NEMOCHONK_SM121_TMA_INDEXER", "1")
            monkeypatch.setenv("VLLM_NEMOCHONK_SM121_TMA", "1")
            monkeypatch.setenv(env_key, "0")
            assert not dsa_mod.is_sm121_tma_indexer_enabled()
            out_env = torch.full((m_rows, topk), -1, dtype=torch.int32)
            assert dsa_mod.try_sm121_dsa_indexer_from_metadata(
                q_fp8=q_t,
                weights=w_t,
                kv_cache=k_hybrid,
                metadata=meta,
                topk_indices_buffer=out_env,
                topk_tokens=topk,
                use_mx_scale=True,
                dcp_world_size=1,
                allow_cpu_for_testing=True,
            )
            assert int(lib.sm121_indexer_last_used_tma()) == 0
            assert torch.equal(out_env, topk_hyb)
    finally:
        dsa_mod._restore_sm121_dsa_lib_for_testing(prev)


# ============================================================================
# 7. Lifted `q_quant_scale_clear` Cap (`M = 2048` & `M <= 65,535`, `0-ULP`)
# ============================================================================


def test_q_quant_scale_clear_lifted_cap_m2048_and_m65535_zero_ulp(
    compiled_dsa_v4_libs: dict[str, Any],
) -> None:
    """Verify `try_sm121_indexer_q_quant_scale_clear` at `M = 2048`, `M = 65535`, & `M = 65536 -> None`."""
    lib = compiled_dsa_v4_libs["cudacc_lib"]
    prev = dsa_mod._set_sm121_dsa_lib_for_testing(lib)
    try:
        assert dsa_mod.INDEXER_PROLOGUE_MAX_M == 64
        assert dsa_mod.INDEXER_Q_QUANT_MAX_M == 65535

        g = torch.Generator(device="cpu").manual_seed(204812)
        m_chunk = 2048
        n_heads = 8
        n_pad = 32
        topk = 256
        amax_floor = 1e-10
        weights_scale = (128**-0.5) * (8**-0.5)

        q_2048 = (torch.randn((m_chunk, n_heads, 128), generator=g, dtype=torch.float32) * 1.4).to(
            torch.bfloat16
        )
        q_2048[0, 0].zero_()          # exercises `amax_floor`
        q_2048[1023, 5].fill_(600.0)  # exercises `+448.0` saturation
        q_2048[2047, 7].fill_(-600.0) # exercises `-448.0` saturation
        w_2048 = (torch.randn((m_chunk, n_heads), generator=g, dtype=torch.float32) * 0.35).to(
            torch.bfloat16
        )

        topk_buf = torch.full((m_chunk + 4, topk), 99, dtype=torch.int32)
        topk_ref = topk_buf.numpy().copy()

        rq_fp8, rw_f32 = dsa_mod.reference_sm121_indexer_q_quant_scale_clear(
            q_2048.view(torch.uint16).numpy(),
            w_2048.view(torch.uint16).numpy(),
            n_pad,
            weights_scale,
            amax_floor,
            topk_indices_out=topk_ref[:m_chunk],
        )

        res_2048 = dsa_mod.try_sm121_indexer_q_quant_scale_clear(
            q_2048, w_2048, n_pad, weights_scale, amax_floor, topk_buf, allow_cpu=True
        )
        assert res_2048 is not None
        got_q_fp8, got_w_f32 = res_2048
        np.testing.assert_array_equal(got_q_fp8.view(torch.uint8).numpy(), rq_fp8)
        np.testing.assert_array_equal(got_w_f32.view(torch.uint32).numpy(), rw_f32.view(np.uint32))
        assert torch.all(topk_buf[:m_chunk] == -1)
        assert torch.all(topk_buf[m_chunk:] == 99)

        # Boundary `M = 65535` succeeds (`n_pad = 8` for compact memory), `M = 65536` returns `None`:
        q_max = q_2048.repeat(33, 1, 1)[:65535].contiguous()
        w_max = w_2048.repeat(33, 1)[:65535].contiguous()
        res_max = dsa_mod.try_sm121_indexer_q_quant_scale_clear(
            q_max, w_max, 8, weights_scale, amax_floor, None, allow_cpu=True
        )
        assert res_max is not None
        assert res_max[0].shape == (65535, 8, 128)
        assert torch.equal(
            res_max[0][:m_chunk].view(torch.uint8),
            got_q_fp8[:, :8, :].view(torch.uint8),
        )
        assert torch.equal(
            res_max[1][:m_chunk].view(torch.uint32),
            got_w_f32[:, :8].view(torch.uint32),
        )

        q_over = torch.cat([q_max, q_max[:1]], dim=0)
        w_over = torch.cat([w_max, w_max[:1]], dim=0)
        assert (
            dsa_mod.try_sm121_indexer_q_quant_scale_clear(
                q_over, w_over, 8, weights_scale, amax_floor, None, allow_cpu=True
            )
            is None
        )
    finally:
        dsa_mod._restore_sm121_dsa_lib_for_testing(prev)


# ============================================================================
# 8. `3x` TP-Sharded Prefill `q_input_norm + q_quant_scale_clear` `0-ULP` Parity
# ============================================================================


class _PeerAllGatherGroup:
    """Deterministic synchronous multi-rank `all_gather(dim=0)` simulator across `tp_size` shards."""

    def __init__(self, shards: list[torch.Tensor]) -> None:
        self._shards = shards

    def all_gather(self, local_tensor: torch.Tensor, dim: int = 0) -> torch.Tensor:
        assert dim == 0
        return torch.cat(self._shards, dim=0)


@pytest.mark.parametrize("m_prefill", [2048, 301])
def test_tp3_sharded_prefill_q_input_norm_and_q_quant_scale_clear_zero_ulp(
    compiled_dsa_v4_libs: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    m_prefill: int,
) -> None:
    """Prove 3-rank TP-sharded `q_input_norm + q_quant_scale_clear` achieves `3x` row sharding & `0-ULP` parity."""
    lib = compiled_dsa_v4_libs["cudacc_lib"]
    prev = dsa_mod._set_sm121_dsa_lib_for_testing(lib)
    monkeypatch.setenv("VLLM_NEMOCHONK_SM121_DSA_ALLOW_CPU", "1")
    monkeypatch.setenv("VLLM_NEMOCHONK_SM121_INDEXER", "1")
    monkeypatch.setenv("VLLM_NEMOCHONK_SM121_INDEXER_PROLOGUE", "1")
    monkeypatch.setenv("VLLM_NEMOCHONK_SM121_INDEXER_TP_SHARD", "1")
    monkeypatch.setenv("VLLM_NEMOCHONK_SM121_TMA_INDEXER", "1")
    try:
        g = torch.Generator(device="cpu").manual_seed(91000 + m_prefill)
        rng = np.random.default_rng(92000 + m_prefill)
        h_dim = 512
        n_heads = 8
        n_pad = 32
        head_dim = 128
        topk = 64
        page_size = 64
        tp_size = 3

        hidden = (torch.randn((m_prefill, h_dim), generator=g, dtype=torch.float32) * 0.8).to(
            torch.bfloat16
        )
        q_norm_w = (torch.randn((h_dim,), generator=g, dtype=torch.float32) * 0.1 + 1.0).to(
            torch.bfloat16
        )
        q_norm_b = (torch.randn((h_dim,), generator=g, dtype=torch.float32) * 0.05).to(
            torch.bfloat16
        )
        wk_w = (torch.randn((head_dim + n_heads, h_dim), generator=g, dtype=torch.float32) * 0.06).to(
            torch.bfloat16
        )
        wqb_w = (torch.randn((n_heads * head_dim, h_dim), generator=g, dtype=torch.float32) * 0.05).to(
            torch.bfloat16
        )
        k_norm_w = (torch.randn((head_dim,), generator=g, dtype=torch.float32) * 0.1 + 1.0).to(
            torch.bfloat16
        )
        k_norm_b = (torch.randn((head_dim,), generator=g, dtype=torch.float32) * 0.04).to(
            torch.bfloat16
        )

        # Build ragged 2-request prefill metadata (2 chunks for `m_prefill == 301`, 1 chunk for `2048`):
        req0_len = m_prefill // 2
        req1_len = m_prefill - req0_len
        num_pages = (m_prefill + page_size - 1) // page_size + 6
        pages_init_np = _make_random_k_pages(rng, num_pages, page_size, use_mx_scale=False)

        req0_blks = (req0_len + page_size - 1) // page_size
        req1_blks = (req1_len + page_size - 1) // page_size
        max_blks = max(req0_blks, req1_blks)
        perm_pages = rng.permutation(num_pages).astype(np.int32)
        bt_np = np.full((2, max_blks), -1, dtype=np.int32)
        bt_np[0, :req0_blks] = perm_pages[:req0_blks]
        bt_np[1, :req1_blks] = perm_pages[req0_blks : req0_blks + req1_blks]
        bt_t = torch.from_numpy(bt_np)

        slot_mapping_np = np.empty((m_prefill,), dtype=np.int64)
        ks_all = np.empty((m_prefill,), dtype=np.int32)
        ke_all = np.empty((m_prefill,), dtype=np.int32)
        for i in range(req0_len):
            slot_mapping_np[i] = int(bt_np[0, i // page_size]) * page_size + (i % page_size)
            ks_all[i] = 0
            ke_all[i] = i + 1
        for i in range(req1_len):
            tok = req0_len + i
            slot_mapping_np[tok] = int(bt_np[1, i // page_size]) * page_size + (i % page_size)
            ks_all[tok] = req0_len
            ke_all[tok] = req0_len + i + 1
        cu_sl_t = torch.tensor([0, req0_len, m_prefill], dtype=torch.int32)

        if m_prefill == 301:
            split_pt = 190  # crosses rank boundary `rows_per_rank = 101` (`[0:101], [101:202], [202:301]`)!
            chunks = [
                SimpleNamespace(
                    token_start=0,
                    token_end=split_pt,
                    block_table=bt_t,
                    cu_seq_lens=cu_sl_t,
                    cu_seqlen_ks=torch.from_numpy(ks_all[:split_pt].copy()),
                    cu_seqlen_ke=torch.from_numpy(ke_all[:split_pt].copy()),
                    num_reqs=2,
                    total_seq_lens=m_prefill,
                ),
                SimpleNamespace(
                    token_start=split_pt,
                    token_end=m_prefill,
                    block_table=bt_t,
                    cu_seq_lens=cu_sl_t,
                    cu_seqlen_ks=torch.from_numpy(ks_all[split_pt:].copy()),
                    cu_seqlen_ke=torch.from_numpy(ke_all[split_pt:].copy()),
                    num_reqs=2,
                    total_seq_lens=m_prefill,
                ),
            ]
        else:
            chunks = [
                SimpleNamespace(
                    token_start=0,
                    token_end=m_prefill,
                    block_table=bt_t,
                    cu_seq_lens=cu_sl_t,
                    cu_seqlen_ks=torch.from_numpy(ks_all),
                    cu_seqlen_ke=torch.from_numpy(ke_all),
                    num_reqs=2,
                    total_seq_lens=m_prefill,
                )
            ]

        meta = SimpleNamespace(
            num_decode_tokens=0,
            num_decodes=0,
            num_prefill_tokens=m_prefill,
            decode=None,
            prefill=SimpleNamespace(chunks=chunks),
        )

        # Track `q_quant_scale_clear` C launches & row counts:
        q_quant_c_rows: list[int] = []
        orig_qq_c = lib.sm121_indexer_q_quant_scale_clear_launch

        def _spy_qq_c(*args: Any) -> int:
            q_quant_c_rows.append(int(args[16]))  # `int M` is argument 16
            return int(orig_qq_c(*args))

        monkeypatch.setattr(lib, "sm121_indexer_q_quant_scale_clear_launch", _spy_qq_c)

        def _write_k_cache_exact(k_bf16: torch.Tensor, cache_3d: torch.Tensor) -> None:
            k_f32 = dsa_mod.reference_bf16_u16_to_f32(k_bf16.view(torch.uint16).numpy())
            kw_f32 = dsa_mod.reference_bf16_u16_to_f32(k_norm_w.view(torch.uint16).numpy())
            kb_f32 = dsa_mod.reference_bf16_u16_to_f32(k_norm_b.view(torch.uint16).numpy())
            for tok in range(int(k_bf16.shape[0])):
                slot = int(slot_mapping_np[tok])
                b_idx, b_off = divmod(slot, page_size)
                row = k_f32[tok]
                mean = np.mean(row, dtype=np.float32)
                var = np.mean((row - mean) ** 2, dtype=np.float32)
                rstd = np.float32(1.0) / np.sqrt(var + np.float32(1e-6))
                yn = ((row - mean) * rstd * kw_f32 + kb_f32).astype(np.float32)
                yn_bf16 = dsa_mod.reference_bf16_u16_to_f32(dsa_mod.reference_f32_to_bf16_u16_rne(yn))
                _, q_sc, sc_bits = dsa_mod.reference_ue8m0_scale_from_amax(
                    np.max(np.abs(yn_bf16)), amax_floor=1e-10
                )
                q_u8 = dsa_mod.reference_f32_to_fp8_e4m3fn_u8((yn_bf16 * q_sc).astype(np.float32))
                sc_u8 = np.array([np.uint32(int(sc_bits))], dtype=np.uint32).view(np.uint8)
                flat_blk = cache_3d[b_idx].view(-1)
                flat_blk[b_off * 128 : (b_off + 1) * 128] = torch.from_numpy(q_u8)
                flat_blk[page_size * 128 + b_off * 4 : page_size * 128 + (b_off + 1) * 4] = (
                    torch.from_numpy(sc_u8)
                )

        class MistralLarge5Indexer(nn.Module):
            def __init__(self, k_cache_t: torch.Tensor) -> None:
                super().__init__()
                self.use_fused_fp8 = True
                self.n_heads = n_heads
                self.n_heads_padded = n_pad
                self.head_dim = head_dim
                self.topk_tokens = topk
                self.weights_scale = (head_dim**-0.5) * (n_heads**-0.5)
                self.q_amax_floor = 1e-10
                self.k_amax_floor = 1e-10
                self.q_norm_rows: list[int] = []
                self.wk_rows: list[int] = []
                self.wqb_shapes: list[tuple[int, int]] = []
                self.k_write_rows: list[int] = []

                ln = nn.LayerNorm(h_dim, eps=1e-6, dtype=torch.bfloat16)
                ln.weight.data.copy_(q_norm_w)
                ln.bias.data.copy_(q_norm_b)
                self._ln = ln

                self.k_norm = nn.LayerNorm(head_dim, eps=1e-6, dtype=torch.bfloat16)
                self.k_norm.weight.data.copy_(k_norm_w)
                self.k_norm.bias.data.copy_(k_norm_b)

                self.k_cache = SimpleNamespace(
                    kv_cache=k_cache_t,
                    prefix="model.layers.0.self_attn.indexer.k_cache",
                )
                self.topk_indices_buffer = torch.full((m_prefill + 8, topk), 55, dtype=torch.int32)
                self._nemochonk_runtime_attn_metadata = meta
                self._nemochonk_tp_context: Any = None

            def q_input_norm(self, x: torch.Tensor) -> torch.Tensor:
                self.q_norm_rows.append(int(x.shape[0]))
                return self._ln(x)

            def wk_weights_proj(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
                self.wk_rows.append(int(x.shape[0]))
                return torch.nn.functional.linear(x, wk_w), None

            def _k_norm_cache_write(self, k: torch.Tensor, kv_c: torch.Tensor, _pref: Any) -> None:
                self.k_write_rows.append(int(k.shape[0]))
                _write_k_cache_exact(k, kv_c)

            def wq_b(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
                self.wqb_shapes.append((int(x.shape[0]), int(x.shape[1])))
                # Simulate a cuBLASLt batch-size-dependent heuristic: if `x.shape[0] != m_prefill`,
                # perturb the output by 1 ULP so any non-batch-invariant `wq_b` call would FAIL `0-ULP`!
                out = torch.nn.functional.linear(x.float(), wqb_w.float()).to(torch.bfloat16)
                if int(x.shape[0]) != m_prefill:
                    out.view(torch.uint16).add_(1)
                return out, None

            def indexer_op(
                self,
                _h: torch.Tensor,
                q_fp8: torch.Tensor,
                _k: Any,
                weights: torch.Tensor,
            ) -> torch.Tensor:
                ok = dsa_mod.try_sm121_dsa_indexer_from_metadata(
                    q_fp8=q_fp8,
                    weights=weights,
                    kv_cache=self.k_cache.kv_cache,
                    metadata=self._nemochonk_runtime_attn_metadata,
                    topk_indices_buffer=self.topk_indices_buffer,
                    topk_tokens=self.topk_tokens,
                    use_mx_scale=False,
                    dcp_world_size=1,
                    allow_cpu_for_testing=True,
                )
                assert ok is True
                return self.topk_indices_buffer

            def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
                raise AssertionError("Hooked wrapped_ml5_indexer_forward should handle prefill!")

        # 1. Run `TP = 1` unsharded reference (`M = 2048` / `301`):
        kc_tp1, _ = _alloc_aligned_k_cache(pages_init_np.copy(), page_size)
        mod_tp1 = MistralLarge5Indexer(kc_tp1)
        root1 = nn.Module()
        root1.idx = mod_tp1
        assert dsa_mod._install_ml5_indexer_prologue_hooks(root=root1)

        q_quant_c_rows.clear()
        _ = mod_tp1(hidden)
        assert mod_tp1.q_norm_rows == [m_prefill]
        assert mod_tp1.wk_rows == [m_prefill]
        assert mod_tp1.k_write_rows == [m_prefill]
        assert mod_tp1.wqb_shapes == [(m_prefill, h_dim)]
        assert q_quant_c_rows == [m_prefill]  # AoT C kernel handled `M = 2048` with 0 Triton calls!
        assert int(lib.sm121_indexer_last_used_tma()) == 1

        # 2. Run 3-rank `TP = 3` sharded prefill (`[683, 683, 682]` for `2048`; `[101, 101, 99]` for `301`):
        rows_per_rank = (m_prefill + tp_size - 1) // tp_size
        expected_local_rows = [
            min(m_prefill, (r + 1) * rows_per_rank) - min(m_prefill, r * rows_per_rank)
            for r in range(tp_size)
        ]

        # Pre-compute each rank's `local_topk` shard in a 2-phase collective simulation:
        # Since `all_gather` is called at the end of `try_sm121_dsa_indexer_from_metadata`, we run
        # each rank capturing its `local_topk` first, then verify full `all_gather` across all 3 ranks!
        captured_shards: list[torch.Tensor] = [
            torch.full((rows_per_rank, topk), -1, dtype=torch.int32) for _ in range(tp_size)
        ]

        class _CaptureThenGatherGroup:
            def __init__(self, my_rank: int) -> None:
                self._r = my_rank

            def all_gather(self, local_tensor: torch.Tensor, dim: int = 0) -> torch.Tensor:
                assert dim == 0
                captured_shards[self._r].copy_(local_tensor)
                return torch.cat(captured_shards, dim=0)

        rank_mods: list[MistralLarge5Indexer] = []
        rank_kcaches: list[torch.Tensor] = []
        q_quant_c_rows.clear()

        for r in range(tp_size):
            kc_r, _ = _alloc_aligned_k_cache(pages_init_np.copy(), page_size)
            mod_r = MistralLarge5Indexer(kc_r)
            mod_r._nemochonk_tp_context = (tp_size, r, _CaptureThenGatherGroup(r))
            rank_mods.append(mod_r)
            rank_kcaches.append(kc_r)
            _ = mod_r(hidden)

        # Verify each rank ran `q_input_norm` & `q_quant_scale_clear` ONLY on `[rank_s:rank_e]` (`3x` reduction!),
        # while keeping `wk_weights_proj` + `k_norm_cache_write` full `[M]` and `wq_b` `[M, H]` batch-invariant:
        assert [m.q_norm_rows for m in rank_mods] == [[cnt] for cnt in expected_local_rows]
        assert q_quant_c_rows == expected_local_rows
        for r, mod_r in enumerate(rank_mods):
            assert mod_r.wk_rows == [m_prefill]
            assert mod_r.k_write_rows == [m_prefill]
            assert mod_r.wqb_shapes == [(m_prefill, h_dim)]
            # Every rank's `indexer_k_cache` is 100% populated and bitwise identical to `TP = 1`:
            assert torch.equal(rank_kcaches[r], kc_tp1)

        # Re-run with all 3 peer shards populated in `_PeerAllGatherGroup` (synchronous collective)
        # so Ranks 0, 1, and 2 ALL receive the complete gathered `topk_indices_buffer`:
        full_group = _PeerAllGatherGroup([s.clone() for s in captured_shards])
        for r in range(tp_size):
            kc_r2, _ = _alloc_aligned_k_cache(pages_init_np.copy(), page_size)
            mod_r2 = MistralLarge5Indexer(kc_r2)
            mod_r2._nemochonk_tp_context = (tp_size, r, full_group)
            _ = mod_r2(hidden)
            assert int(lib.sm121_indexer_last_used_tma()) == 1
            assert torch.equal(
                mod_r2.topk_indices_buffer[:m_prefill],
                mod_tp1.topk_indices_buffer[:m_prefill],
            )
            # Trailing rows `>= m_prefill` remain untouched (`55`):
            assert torch.all(mod_r2.topk_indices_buffer[m_prefill:] == 55)

        # 3. Verify `VLLM_NEMOCHONK_SM121_INDEXER_TP_SHARD="0"` falls back cleanly to unsharded `[m_prefill]`:
        monkeypatch.setenv("VLLM_NEMOCHONK_SM121_INDEXER_TP_SHARD", "0")
        q_quant_c_rows.clear()
        kc_off, _ = _alloc_aligned_k_cache(pages_init_np.copy(), page_size)
        mod_off = MistralLarge5Indexer(kc_off)
        mod_off._nemochonk_tp_context = (tp_size, 1, full_group)
        _ = mod_off(hidden)
        assert mod_off.q_norm_rows == [m_prefill]
        assert q_quant_c_rows == [m_prefill]
        assert torch.equal(
            mod_off.topk_indices_buffer[:m_prefill],
            mod_tp1.topk_indices_buffer[:m_prefill],
        )
    finally:
        dsa_mod._restore_sm121_dsa_lib_for_testing(prev)
