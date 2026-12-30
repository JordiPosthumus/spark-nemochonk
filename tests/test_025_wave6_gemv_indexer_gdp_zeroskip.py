# SPDX-License-Identifier: Apache-2.0
"""Wave-6 (`spark-nemochonk 0.2.5` / `candidate-7`) Offline M3 `0-ULP` Verification Suite.

Covers all three high-leverage `0-ULP` Wave-6 targets via dual-mode `clang++ -x c++ -O2
-std=c++17 -Wall -Wextra -Werror` host simulation AND `-D__CUDACC__=1 -D__CUDA_ARCH__=1210`
device-kernel verification on M3:

1. **Target 1 — 16-Row/CTA Coalesced `exp_lh` `bf12_gemv_m1_16_kernel` (`csrc/bf12_unpack_gemm.cu`):**
   - Proves `0-ULP` FP32 & BF16 bitwise identity across EVERY `M = 1..16` (with & without
     CSR outliers across both 8-row halves, `-0.0`, subnormals, and with & without BF16 bias)
     against legacy 8-row/CTA `bf12ug_host_gemv_m1_16_legacy_8row` AND `warp32_bf12_csr_gemv_reference`.
   - Proves exact `-50.0%` `exp_lh` 32B sector reads (`2.00 B/weight -> 1.50 B/weight`,
     eliminating `+33.3%` duplicate `exp_lh` sector traffic = `-25.0%` dense BF12 weight
     traffic / `-16.7%+` total trunk traffic) and `-50.0%` `s_x` loads & CTA count for `M = 1..8`.

2. **Target 2 — `TP=3` Query-Sharded Replicated `MistralLarge5Indexer` Prefill + Hardware
   SM89/SM121 `cvt.rn.f16x2.e4m3x2` FP8 Decode (`sm121_dsa.py`, `csrc/sm121_dsa_common.cuh`,
   `csrc/sm121_dsa_indexer.cu`):**
   - **2A:** Multi-rank `TP = 1, 3, 4` simulation across single-sequence, multi-sequence
     prefix-cached ragged chunks, multi-chunk prefill steps spanning rank boundaries, non-divisible
     token counts (`M = 96, 197, 301`), `BlockMax-32` (`seq_len > 32768`), `use_mx_scale in {0, 1}`,
     and exact float score ties: proves `100% 0-ULP` bit-identical `topk_indices_buffer` vs `TP = 1`,
     exact `ceil(M / TP)` per-rank row scoring (`3.0x` reduction on `TP=3`), and clean gating on
     `VLLM_NEMOCHONK_SM121_INDEXER_TP_SHARD`, `M < 96`, and mixed `num_decode_tokens > 0`.
   - **2B:** Compiles `csrc/sm121_dsa_common.cuh` under `-D__CUDACC__=1 -D__CUDA_ARCH__=1210`
     with hardware-faithful `<cuda_fp8.h>` (`cvt.rn.f16x2.e4m3x2` canonicalizing `0x7F`/`0xFF` to
     unsigned `0x7FFF`): proves `dsa_fp8_e4m3fn_to_f32` and `dsa_fp8x4_e4m3fn_to_f32x4` match
     host software reference `0-ULP` (`uint32` bit-for-bit, including `-0.0`, all 14 subnormals,
     all 240 normals, and signed `0x7F -> 0x7FC00000u` / `0xFF -> 0xFFC00000u` quiet NaNs!)
     across all 256 bytes, all 65,536 byte pairs, and 16,384 packed `uint32_t` words.

3. **Target 3 — Zero-Copy `gdp_prefill` (`-3.08 GiB/chunk`, `-80` H2D Syncs/Chunk in
   `patches/vllm/0010`) + Active-Expert-Only `zs_tile_active` (`M = 49..256`) &
   `MAX_SLOTS = 2048` (`csrc/zero_skip.cu`, `zero_skip.py`):**
   - **3A:** Applies all 22 vLLM patches (`0001..0022`) with `patch -p1 --fuzz=0` and 0 hunk
     offsets, executes `_b12x_gdp_row_contiguous`, `_b12x_gdp_scalar_i32`, and `_run_b12x_gdp_prefill`
     from patched `gdp.py`, proving `0` `.contiguous()` copies on `MistralGDPAttention._split_qkv`
     and `_decay_beta` views (`3.08 GiB/chunk` saved across 40 GDP layers) and `0` per-call
     `torch.tensor` H2D syncs (`80` syncs/chunk saved).
   - **3B:** Proves `zs_tile_active` (`int32` & `int64` `topk_ids`) re-tiles ONLY unique active
     experts across `E = 512`, `N in {2560, 2048, 1792, 1024, 768}`, and `M in {49, 64, 128, 256}`
     with `0-ULP` bit-for-bit identical tile words, verifies `zero_skip.py` end-to-end hook
     routing (`M <= 48` `zero_skip`, `49 <= M <= 256` `zs_tile_active`, `M > 256` `zs_tile`),
     and proves widened `MAX_SLOTS = 2048` (`M = 64, 96`, `rt = 640, 960 > 512`) achieves
     `100% 0-ULP` FP32 & BF16 batch invariance vs `zs_m1` (`M = 1`).

Attribution:
- Modeled on Christopher Owen's `0-ULP` Candidate Process & SM121 architecture in
  `christopherowen/spark-ds41f` & `christopherowen/dgx-spark-networking` (Apache-2.0).
"""

from __future__ import annotations

import ctypes
import dataclasses
import json
import os
from pathlib import Path
import py_compile
import re
import shutil
import subprocess
import sys
import tempfile
import types
from types import SimpleNamespace
from typing import Any
import unittest

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
PKG_SRC = REPO_ROOT / "packages" / "spark_nemochonk"
CSRC_DIR = PKG_SRC / "spark_nemochonk" / "csrc"
SCRIPTS_DIR = REPO_ROOT / "scripts"
TESTS_DIR = REPO_ROOT / "tests"
for _p in (PKG_SRC, REPO_ROOT, SCRIPTS_DIR, TESTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import probe_sm121_wave3 as wave3  # noqa: E402
import probe_sm121_wave4 as wave4  # noqa: E402
import probe_sm121_wave6 as wave6  # noqa: E402
import spark_nemochonk  # noqa: E402
import spark_nemochonk.bf12_lossless as bf12_mod  # noqa: E402
from spark_nemochonk import sm121_dsa, zero_skip  # noqa: E402
from spark_nemochonk.bf12_lossless import (  # noqa: E402
    apply_bf12_aot_gemv_m1_16,
    apply_bf12_fused_rmsnorm_slice_gemv_m1_16,
    load_bf12_unpack_gemm_lib,
    pack_exp_lut_u32,
)
from spark_nemochonk.sm121_dsa import (  # noqa: E402
    INDEXER_FP8_ROW_BYTES,
    INDEXER_HEAD_DIM,
    _configure_dsa_cdll,
    _restore_sm121_dsa_lib_for_testing,
    _set_sm121_dsa_lib_for_testing,
    reference_fp8_e4m3fn_lut_f32,
    try_sm121_dsa_indexer_from_metadata,
)


_HUNK_HEADER_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def _parse_unified_diff_files(
    patch_text: str,
) -> list[tuple[str, bool, list[tuple[int, int, int, int, list[str]]]]]:
    lines = patch_text.splitlines(keepends=True)
    files: list[tuple[str, bool, list[tuple[int, int, int, int, list[str]]]]] = []
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        is_new = False
        if line.startswith("diff --git "):
            i += 1
            while i < n and not lines[i].startswith("--- ") and not lines[i].startswith("diff --git "):
                if lines[i].startswith("new file mode"):
                    is_new = True
                i += 1
            if i >= n or lines[i].startswith("diff --git "):
                continue
        if line.startswith("--- ") or (i < n and lines[i].startswith("--- ")):
            if lines[i].strip() == "--- /dev/null":
                is_new = True
            i += 1
            assert i < n and lines[i].startswith("+++ "), f"Malformed diff header near line {i}"
            plus_target = lines[i].split()[1]
            rel_path = plus_target[2:] if plus_target.startswith("b/") else plus_target
            i += 1
            hunks: list[tuple[int, int, int, int, list[str]]] = []
            while i < n and not lines[i].startswith("diff --git ") and not lines[i].startswith("--- "):
                m_h = _HUNK_HEADER_RE.match(lines[i])
                if not m_h:
                    i += 1
                    continue
                old_s = int(m_h.group(1))
                old_n = int(m_h.group(2)) if m_h.group(2) is not None else 1
                new_s = int(m_h.group(3))
                new_n = int(m_h.group(4)) if m_h.group(4) is not None else 1
                i += 1
                hlines: list[str] = []
                rem_old, rem_new = old_n, new_n
                while i < n and (rem_old > 0 or rem_new > 0):
                    hl = lines[i]
                    if hl.startswith("\\"):
                        hlines.append(hl)
                        i += 1
                        continue
                    tag = hl[0] if hl else ""
                    if tag == " ":
                        rem_old -= 1
                        rem_new -= 1
                    elif tag == "-":
                        rem_old -= 1
                    elif tag == "+":
                        rem_new -= 1
                    else:
                        break
                    hlines.append(hl)
                    i += 1
                if i < n and lines[i].startswith("\\"):
                    hlines.append(lines[i])
                    i += 1
                hunks.append((old_s, old_n, new_s, new_n, hlines))
            files.append((rel_path, is_new, hunks))
            continue
        i += 1
    return files


def _reconstruct_pre_series_base_files(
    vllm_patches: list[tuple[str, str]],
) -> tuple[dict[str, str], set[str]]:
    created_files: set[str] = set()
    base_slots: dict[str, list[str | None]] = {}
    cur_state: dict[str, list[tuple[int | None, str]]] = {}

    def _ensure_len(rel: str, target_len: int) -> None:
        bs = base_slots.setdefault(rel, [])
        cs = cur_state.setdefault(rel, [])
        while len(cs) < target_len:
            orig_idx = len(bs)
            bs.append(None)
            cs.append((orig_idx, f"# stub-line-{orig_idx + 1}\n"))

    for pname, ptext in vllm_patches:
        for rel_path, is_new, hunks in _parse_unified_diff_files(ptext):
            if is_new:
                created_files.add(rel_path)
                continue
            if rel_path in created_files:
                continue

            delta = 0
            for old_s, old_n, _new_s, _new_n, hlines in hunks:
                cur_pos = (old_s - 1) + delta
                _ensure_len(rel_path, cur_pos + old_n)
                cs = cur_state[rel_path]
                bs = base_slots[rel_path]

                pre_lines = [hl[1:] for hl in hlines if hl and hl[0] in (" ", "-")]
                assert len(pre_lines) == old_n, f"{pname}:{rel_path} old_n mismatch"
                for k_off, expected_txt in enumerate(pre_lines):
                    orig_idx, actual_txt = cs[cur_pos + k_off]
                    if orig_idx is not None and bs[orig_idx] is None:
                        bs[orig_idx] = expected_txt
                    else:
                        assert actual_txt == expected_txt, (
                            f"Patch conflict in {pname} on {rel_path} at line {old_s + k_off}: "
                            f"expected {expected_txt!r}, found {actual_txt!r}"
                        )

                post_entries: list[tuple[int | None, str]] = []
                read_k = 0
                for hl in hlines:
                    if not hl or hl.startswith("\\"):
                        continue
                    if hl[0] == " ":
                        post_entries.append((cs[cur_pos + read_k][0], hl[1:]))
                        read_k += 1
                    elif hl[0] == "-":
                        read_k += 1
                    elif hl[0] == "+":
                        post_entries.append((None, hl[1:]))
                cs[cur_pos : cur_pos + old_n] = post_entries
                delta += len(post_entries) - old_n

    rendered: dict[str, str] = {}
    for rel, slots in base_slots.items():
        rendered[rel] = "".join(
            s if s is not None else f"# stub-line-{idx + 1}\n"
            for idx, s in enumerate(slots)
        )
    return rendered, created_files


_CUDA_RUNTIME_STUB = r"""
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

using std::isnan;
using std::max;
using std::min;

#define __global__
#define __device__
#define __host__
#define __shared__
#define __restrict__
#define __align__(n) __attribute__((aligned(n)))
#define __forceinline__ inline
#define __launch_bounds__(...)

struct dim3 {
    unsigned int x, y, z;
    constexpr dim3(unsigned int vx = 1, unsigned int vy = 1, unsigned int vz = 1)
        : x(vx), y(vy), z(vz) {}
};
struct alignas(8) uint2 { uint32_t x, y; };
struct uint3 { unsigned int x, y, z; };
struct alignas(16) uint4 { uint32_t x, y, z, w; };
struct int4 { int32_t x, y, z, w; };
struct alignas(8) float2 { float x, y; };
struct alignas(16) float4 { float x, y, z, w; };
inline uint2 make_uint2(uint32_t x, uint32_t y) { return uint2{x, y}; }
inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return uint4{x, y, z, w}; }
inline float2 make_float2(float x, float y) { return float2{x, y}; }
inline float4 make_float4(float x, float y, float z, float w) { return float4{x, y, z, w}; }

extern uint3 threadIdx;
extern uint3 blockIdx;
extern dim3 blockDim;
extern dim3 gridDim;

#define CUDART_VERSION 13050
typedef int cudaError_t;
typedef void* cudaStream_t;
constexpr cudaError_t cudaSuccess = 0;
enum cudaFuncAttribute {
    cudaFuncAttributeMaxDynamicSharedMemorySize = 8,
    cudaFuncAttributePreferredSharedMemoryCarveout = 9
};
enum cudaMemcpyKind {
    cudaMemcpyHostToDevice = 1,
    cudaMemcpyDeviceToHost = 2
};
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
inline cudaError_t cudaGetDevice(int* dev) { if (dev) *dev = 0; return cudaSuccess; }
inline cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaMemcpyAsync(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t = nullptr) {
    return cudaSuccess;
}
template <typename F>
inline cudaError_t cudaFuncSetAttribute(F*, cudaFuncAttribute, int) { return cudaSuccess; }
inline void __syncthreads() {}
inline void __syncwarp(uint32_t = 0xFFFFFFFFu) {}
inline void __threadfence() {}
inline float __fmaf_rn(float a, float b, float c) { return std::fmaf(a, b, c); }
inline float __fadd_rn(float a, float b) { return a + b; }
inline float __fsub_rn(float a, float b) { return a - b; }
inline float __fmul_rn(float a, float b) { return a * b; }
inline float __fdiv_rn(float a, float b) { return a / b; }
inline float __fsqrt_rn(float a) { return std::sqrt(a); }
inline uint32_t __float_as_uint(float f) { uint32_t u = 0; std::memcpy(&u, &f, 4); return u; }
inline float __uint_as_float(uint32_t u) { float f = 0.0f; std::memcpy(&f, &u, 4); return f; }
inline uint32_t __byte_perm(uint32_t a, uint32_t b, uint32_t s) { (void)b; (void)s; return a; }
template <typename T>
inline T __shfl_sync(uint32_t, T v, int, int = 32) { return v; }
template <typename T>
inline T __shfl_up_sync(uint32_t, T v, unsigned int, int = 32) { return v; }
template <typename T>
inline T __shfl_down_sync(uint32_t, T v, unsigned int, int = 32) { return v; }
template <typename T>
inline T __shfl_xor_sync(uint32_t, T v, int, int = 32) { return v; }
inline uint32_t __ballot_sync(uint32_t, int p) { return p ? 1u : 0u; }
inline int __popc(uint32_t v) { return __builtin_popcount(v); }
inline int __ffs(int v) { return __builtin_ffs(v); }
inline int atomicAdd(int* addr, int val) { int old = *addr; *addr += val; return old; }
inline uint32_t atomicAdd(uint32_t* addr, uint32_t val) { uint32_t old = *addr; *addr += val; return old; }
inline float atomicAdd(float* addr, float val) { float old = *addr; *addr += val; return old; }
inline uint32_t atomicInc(uint32_t* addr, uint32_t val) { (void)val; return (*addr)++; }
inline uint32_t __cvta_generic_to_shared(const void*) { return 0u; }
template <typename T>
inline T __ldg(const T* p) { return *p; }
"""

_CUDA_BF16_STUB = r"""
#pragma once
#include <cstdint>
struct __nv_bfloat16 { uint16_t x; };
inline __nv_bfloat16 __float2bfloat16_rn(float) { return __nv_bfloat16{0}; }
inline float __bfloat162float(__nv_bfloat16) { return 0.0f; }
"""

# Hardware-accurate `<cuda_fp16.h>` + `<cuda_fp8.h>` stub faithfully modeling SM89/SM121
# `cvt.rn.f16x2.e4m3x2` + `cvt.f32.f16`, including NVIDIA PTX's unsigned canonical quiet
# NaN `0x7FFF` on BOTH `0x7F` and `0xFF` so our SWAR NaN guard is exercised for real!
_CUDA_FP16_STUB = r"""
#pragma once
#include <cstdint>
#include <cstring>
#include "cuda_runtime.h"

struct __half_raw { uint16_t x; };
struct __half2_raw { uint16_t x; uint16_t y; };
struct __half { uint16_t x; };
struct __half2 { uint16_t x; uint16_t y; };

inline float __half2float(__half h) {
    const uint32_t sign = (static_cast<uint32_t>(h.x) & 0x8000u) << 16;
    const uint32_t exp  = (static_cast<uint32_t>(h.x) >> 10) & 0x1Fu;
    const uint32_t mant = static_cast<uint32_t>(h.x) & 0x03FFu;
    uint32_t out = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            out = sign;
        } else {
            uint32_t m = mant;
            uint32_t e = 127u - 14u;
            while ((m & 0x0400u) == 0u) { m <<= 1; --e; }
            m &= 0x03FFu;
            out = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        out = (mant == 0u) ? (sign | 0x7F800000u) : 0x7FC00000u;
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

inline float2 __half22float2(__half2 h2) {
    __half lo{h2.x};
    __half hi{h2.y};
    return float2{__half2float(lo), __half2float(hi)};
}
"""

_CUDA_FP8_STUB = r"""
#pragma once
#include <cstdint>
#include "cuda_fp16.h"

typedef uint8_t __nv_fp8_storage_t;
typedef uint16_t __nv_fp8x2_storage_t;
enum __nv_fp8_interpretation_t { __NV_E4M3 = 0, __NV_E5M2 = 1 };

// Faithful SM89/SM121 `cvt.rn.f16x2.e4m3x2` single-lane model:
// Note `0x7F` and `0xFF` both map to unsigned canonical `0x7FFF` in PTX hardware!
inline __half_raw __nv_cvt_fp8_to_halfraw(__nv_fp8_storage_t x, __nv_fp8_interpretation_t) {
    const uint16_t sign = static_cast<uint16_t>(x & 0x80u) << 8;
    const uint16_t exp  = static_cast<uint16_t>((x >> 3) & 0x0Fu);
    const uint16_t mant = static_cast<uint16_t>(x & 0x07u);
    if (exp == 15u && mant == 7u) {
        return __half_raw{0x7FFFu};  // unsigned canonical PTX NaN
    }
    if (exp == 0u) {
        if (mant == 0u) return __half_raw{sign};
        uint16_t m = mant;
        uint16_t e = 9u;  // mant*2^-9 -> fp16 exp = 9 - shift_count (6..8) when normalized to bit 3
        while ((m & 0x08u) == 0u) { m <<= 1; --e; }
        return __half_raw{static_cast<uint16_t>(sign | (e << 10) | ((m & 0x07u) << 7))};
    }
    return __half_raw{static_cast<uint16_t>(sign | ((exp + 8u) << 10) | (mant << 7))};
}

inline __half2_raw __nv_cvt_fp8x2_to_halfraw2(__nv_fp8x2_storage_t x, __nv_fp8_interpretation_t interp) {
    const __half_raw lo = __nv_cvt_fp8_to_halfraw(static_cast<uint8_t>(x & 0xFFu), interp);
    const __half_raw hi = __nv_cvt_fp8_to_halfraw(static_cast<uint8_t>((x >> 8) & 0xFFu), interp);
    return __half2_raw{lo.x, hi.x};
}
"""

_HW_FP8_TEST_CPP = r"""
#include "sm121_dsa_common.cuh"
#include <cstdint>

extern "C" int dsa_has_hw_fp8_compiled() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890) && DSA_HAS_CUDA_FP8_HEADER
    return 1;
#else
    return 0;
#endif
}

extern "C" void eval_hw_fp8_all256(uint32_t* out_bits) {
    for (int b = 0; b < 256; ++b) {
        const float f = spark_nemochonk_dsa::dsa_fp8_e4m3fn_to_f32(static_cast<uint8_t>(b));
        out_bits[b] = spark_nemochonk_dsa::dsa_f32_to_u32(f);
    }
}

extern "C" void eval_hw_fp8x4_batch(const uint32_t* in_words, int count, uint32_t* out_bits4) {
    for (int i = 0; i < count; ++i) {
        float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
        spark_nemochonk_dsa::dsa_fp8x4_e4m3fn_to_f32x4(in_words[i], f0, f1, f2, f3);
        out_bits4[i * 4 + 0] = spark_nemochonk_dsa::dsa_f32_to_u32(f0);
        out_bits4[i * 4 + 1] = spark_nemochonk_dsa::dsa_f32_to_u32(f1);
        out_bits4[i * 4 + 2] = spark_nemochonk_dsa::dsa_f32_to_u32(f2);
        out_bits4[i * 4 + 3] = spark_nemochonk_dsa::dsa_f32_to_u32(f3);
    }
}
"""


def _write_cuda_stubs(stub_dir: Path) -> None:
    stub_dir.mkdir(parents=True, exist_ok=True)
    (stub_dir / "cuda_runtime.h").write_text(_CUDA_RUNTIME_STUB, encoding="utf-8")
    (stub_dir / "cuda_bf16.h").write_text(_CUDA_BF16_STUB, encoding="utf-8")
    (stub_dir / "cuda_fp16.h").write_text(_CUDA_FP16_STUB, encoding="utf-8")
    (stub_dir / "cuda_fp8.h").write_text(_CUDA_FP8_STUB, encoding="utf-8")


def _typecheck_cudacc_file(cxx: str, cu_path: Path, stub_dir: Path, out_cpp: Path) -> None:
    raw_cu = cu_path.read_text(encoding="utf-8")

    def _rewrite_chevron(m_ch: re.Match[str]) -> str:
        fn_expr = m_ch.group(1)
        cfg_args = [a.strip() for a in m_ch.group(2).split(",") if a.strip()]
        evals = ", ".join(f"(void)({a})" for a in cfg_args)
        return f"({evals}, {fn_expr})("

    chevron_stripped = re.sub(
        r"([A-Za-z0-9_:]+(?:\s*<[^<>]+>)?)\s*<<<([^\n;{}]+?)>>>\s*\(",
        _rewrite_chevron,
        raw_cu,
    )

    def _strip_ptx_asm(m_asm: re.Match[str]) -> str:
        body = m_asm.group(0)
        out_vars = re.findall(r'"=[rfihl]"\s*\(\s*([A-Za-z0-9_\[\]\.]+)\s*\)', body)
        in_exprs = re.findall(r'"[rfihln]"\s*\(\s*([^()]+)\s*\)', body)
        stmts = [f"(void)({e.strip()});" for e in in_exprs if e.strip()]
        stmts.extend([f"{v} = 0;" for v in out_vars])
        return "{ " + " ".join(stmts) + " }"

    stripped = re.sub(
        r"asm(?:\s+volatile)?\s*\([\s\S]*?\)\s*;",
        _strip_ptx_asm,
        chevron_stripped,
    )
    stripped = stripped.replace(
        "extern __shared__ uint8_t raw_smem[];",
        "static uint8_t raw_smem[sizeof(MqaDynamicSmem)];",
    )
    stripped = re.sub(
        r"\bextern\s+__shared__\s+([A-Za-z0-9_:]+)\s+([A-Za-z0-9_]+)\s*\[\s*\]\s*;",
        r"static \1 \2[1];",
        stripped,
    )
    stripped = re.sub(r"__shared__\s+alignas\(([^)]+)\)", r"alignas(\1) static", stripped)
    out_cpp.write_text(stripped, encoding="utf-8")
    res = subprocess.run(
        [
            cxx,
            "-x",
            "c++",
            "-std=c++17",
            "-fsyntax-only",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wno-unused-parameter",
            "-Wno-unused-function",
            "-D__CUDACC__=1",
            "-D__CUDA_ARCH__=1210",
            "-I",
            str(CSRC_DIR),
            "-I",
            str(stub_dir),
            str(out_cpp),
        ],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise AssertionError(f"clang++ -D__CUDACC__ failed on {cu_path.name}:\n{res.stderr}")


class Wave6Candidate7Tests(unittest.TestCase):
    """Comprehensive `0-ULP` M3 proof suite for Wave 6 (`0.2.5` / `candidate-7`)."""

    _tmpdir: tempfile.TemporaryDirectory[str]
    build_dir: Path
    cxx: str
    bf12_so: Path
    zskip_so: Path
    dsa_so: Path
    hw_fp8_so: Path
    b12x_weight_mod: Any

    @classmethod
    def setUpClass(cls) -> None:
        cxx = shutil.which("clang++") or shutil.which("c++")
        if cxx is None:
            raise RuntimeError("clang++ / c++ compiler required")
        cls.cxx = cxx
        cls._tmpdir = tempfile.TemporaryDirectory(prefix="wave6_cand7_", dir="/tmp")
        cls.build_dir = Path(cls._tmpdir.name)

        stub_dir = cls.build_dir / "cuda_stubs"
        _write_cuda_stubs(stub_dir)

        cls.bf12_so = cls.build_dir / "libbf12_unpack_gemm_host.dylib"
        cls.zskip_so = cls.build_dir / "libzskip_host.dylib"
        cls.dsa_so = cls.build_dir / "libsm121_dsa_host.dylib"
        cls.hw_fp8_so = cls.build_dir / "libhw_fp8_sm121.dylib"

        dsa_cpp = cls.build_dir / "dsa_host_bridge.cpp"
        dsa_cpp.write_text(wave6._DSA_HOST_BRIDGE_CPP, encoding="utf-8")
        hw_fp8_cpp = cls.build_dir / "hw_fp8_sm121.cpp"
        hw_fp8_cpp.write_text(_HW_FP8_TEST_CPP, encoding="utf-8")

        common_flags = [
            cxx, "-O2", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
        ]
        subprocess.run(
            [*common_flags, "-x", "c++", str(CSRC_DIR / "bf12_unpack_gemm.cu"), "-o", str(cls.bf12_so)],
            check=True,
        )
        subprocess.run(
            [*common_flags, "-x", "c++", str(CSRC_DIR / "zero_skip.cu"), "-o", str(cls.zskip_so)],
            check=True,
        )
        subprocess.run(
            [*common_flags, "-I", str(CSRC_DIR), str(dsa_cpp), "-o", str(cls.dsa_so)],
            check=True,
        )
        subprocess.run(
            [
                *common_flags,
                "-D__CUDACC__=1",
                "-D__CUDA_ARCH__=1210",
                "-I",
                str(CSRC_DIR),
                "-I",
                str(stub_dir),
                str(hw_fp8_cpp),
                "-o",
                str(cls.hw_fp8_so),
            ],
            check=True,
        )

        # Device-mode `-D__CUDACC__=1 -D__CUDA_ARCH__=1210` `-Werror` AST type-check across all modified CUDA files:
        for cu_name in ("bf12_unpack_gemm.cu", "sm121_dsa_indexer.cu", "zero_skip.cu"):
            _typecheck_cudacc_file(
                cxx,
                CSRC_DIR / cu_name,
                stub_dir,
                cls.build_dir / f"devcheck_{cu_name}.cpp",
            )

        cls.b12x_weight_mod = wave3._load_vendored_b12x_weight_mod()

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    # -----------------------------------------------------------------------
    # TARGET 1: 16-row/CTA Coalesced `exp_lh` `bf12_gemv_m1_16_kernel`
    # -----------------------------------------------------------------------
    def test_target1_bf12_gemv_tile16_zero_ulp_all_m1_16_and_50pct_exp_sector_reduction(
        self,
    ) -> None:
        prev_env = os.environ.get("VLLM_NEMOCHONK_BF12_UNPACK_LIB")
        os.environ["VLLM_NEMOCHONK_BF12_UNPACK_LIB"] = str(self.bf12_so)
        bf12_mod._BF12UG_LIB_PATH_LOADED = None
        try:
            lib = load_bf12_unpack_gemm_lib()
            self.assertIsNotNone(lib)
            assert lib is not None
            self.assertGreaterEqual(int(lib.bf12ug_abi_version()), 4)

            vp, ci, cf, u32, i64p = (
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_float,
                ctypes.c_uint32,
                ctypes.POINTER(ctypes.c_int64),
            )
            lib.bf12ug_host_set_f32_tap.argtypes = [vp]
            lib.bf12ug_host_set_f32_tap.restype = None
            lib.bf12ug_host_last_gemv_stats.argtypes = [i64p, i64p, i64p, i64p]
            lib.bf12ug_host_last_gemv_stats.restype = None
            lib.bf12ug_host_gemv_m1_16_legacy_8row.argtypes = [
                vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, u32, u32, u32, u32, ci,
            ]
            lib.bf12ug_host_gemv_m1_16_legacy_8row.restype = ci
            lib.bf12ug_host_gemv_m1_16_v4_legacy_8row.argtypes = [
                vp, ci, ci, vp, cf,
                vp, vp, vp, vp, vp, vp, vp,
                ci, ci, ci, ci, u32, u32, u32, u32, ci,
            ]
            lib.bf12ug_host_gemv_m1_16_v4_legacy_8row.restype = ci

            g = torch.Generator().manual_seed(20260801)
            # Test both 12-chunk (`1536`, 8-chunk full stage + 4-chunk tail) and 8-chunk (`1024`, exact full stage),
            # with CSR outliers planted in both `half = 0` (`rows 0..7`) and `half = 1` (`rows 8..15`), AND without CSR (`nnz == 0`):
            for n_rows, k_cols, with_outliers, with_bias in (
                (320, 1536, True, True),
                (320, 1536, True, False),
                (256, 1024, False, True),
                (256, 1024, False, False),
            ):
                if with_outliers:
                    w = (torch.randn((n_rows, k_cols), generator=g, dtype=torch.float32) * 0.05).to(torch.bfloat16)
                    w.view(torch.uint16)[0::16, 0::19] = 0x0045   # subnormal in half=0
                    w.view(torch.uint16)[7::16, 3::23] = 0x8000   # -0.0 in half=0
                    w.view(torch.uint16)[8::16, 5::17] = 0x0105   # rare normal exp in half=1
                    w.view(torch.uint16)[15::16, 7::29] = 0x807F  # -subnormal in half=1
                else:
                    # Constrain to 4 exponents so `nnz == 0` exactly:
                    w = (torch.randint(1, 8, (n_rows, k_cols), generator=g, dtype=torch.int32).float() * 0.125).to(
                        torch.bfloat16
                    )
                w = w.contiguous()
                packed = self.b12x_weight_mod.pack_bf12_csr_weight(w)
                if with_outliers:
                    self.assertGreater(int(packed.csr_col_val.numel()), 0)
                else:
                    self.assertEqual(int(packed.csr_col_val.numel()), 0)

                bias = (
                    (torch.randn((n_rows,), generator=g, dtype=torch.float32) * 0.03)
                    .to(torch.bfloat16)
                    .contiguous()
                    if with_bias
                    else None
                )
                l0, l1, l2, l3 = pack_exp_lut_u32(packed.exp_lut)
                x16 = (torch.randn((16, k_cols), generator=g, dtype=torch.float32) * 0.45).to(
                    torch.bfloat16
                ).contiguous()

                ref16_f32, ref16_bf16 = wave4.warp32_bf12_csr_gemv_reference(
                    x16, packed, bias_bf16=bias
                )

                out16_f32 = torch.empty((16, n_rows), dtype=torch.float32)
                out16_bf16 = apply_bf12_aot_gemv_m1_16(
                    packed, x16, bias=bias, out_f32=out16_f32
                )
                self.assertIsNotNone(out16_bf16)
                assert out16_bf16 is not None
                self.assertTrue(torch.equal(out16_f32.view(torch.uint32), ref16_f32.view(torch.uint32)))
                self.assertTrue(torch.equal(out16_bf16.view(torch.uint16), ref16_bf16.view(torch.uint16)))

                # Exhaustively verify every M in 1..16!
                for m in range(1, 17):
                    xm = x16[:m].contiguous()
                    got_f32 = torch.empty((m, n_rows), dtype=torch.float32)
                    got_bf16 = apply_bf12_aot_gemv_m1_16(
                        packed, xm, bias=bias, out_f32=got_f32
                    )
                    assert got_bf16 is not None

                    exp_b = ctypes.c_int64(0)
                    wt_b = ctypes.c_int64(0)
                    sx_l = ctypes.c_int64(0)
                    ctas = ctypes.c_int64(0)
                    lib.bf12ug_host_last_gemv_stats(
                        ctypes.byref(exp_b), ctypes.byref(wt_b), ctypes.byref(sx_l), ctypes.byref(ctas)
                    )

                    leg_bf16 = torch.empty((m, n_rows), dtype=torch.bfloat16)
                    leg_f32 = torch.empty((m, n_rows), dtype=torch.float32)
                    nnz = int(packed.csr_col_val.numel())
                    rc = int(
                        lib.bf12ug_host_gemv_m1_16_legacy_8row(
                            xm.data_ptr(),
                            packed.packed_dense.data_ptr(),
                            packed.csr_row_ptr.data_ptr(),
                            packed.csr_col_val.data_ptr() if nnz > 0 else 0,
                            bias.data_ptr() if bias is not None else 0,
                            leg_bf16.data_ptr(),
                            leg_f32.data_ptr(),
                            m,
                            n_rows,
                            k_cols,
                            nnz,
                            l0,
                            l1,
                            l2,
                            l3,
                            1,
                        )
                    )
                    self.assertEqual(rc, 0)
                    leg_exp_b = ctypes.c_int64(0)
                    leg_wt_b = ctypes.c_int64(0)
                    leg_sx_l = ctypes.c_int64(0)
                    leg_ctas = ctypes.c_int64(0)
                    lib.bf12ug_host_last_gemv_stats(
                        ctypes.byref(leg_exp_b),
                        ctypes.byref(leg_wt_b),
                        ctypes.byref(leg_sx_l),
                        ctypes.byref(leg_ctas),
                    )

                    # 100% 0-ULP FP32 & BF16 parity against legacy 8-row/CTA, warp32 ref, and M=16 batch slice:
                    self.assertTrue(torch.equal(got_f32.view(torch.uint32), leg_f32.view(torch.uint32)))
                    self.assertTrue(torch.equal(got_bf16.view(torch.uint16), leg_bf16.view(torch.uint16)))
                    self.assertTrue(torch.equal(got_f32.view(torch.uint32), out16_f32[:m].view(torch.uint32)))
                    self.assertTrue(torch.equal(got_bf16.view(torch.uint16), out16_bf16[:m].view(torch.uint16)))

                    if m <= 8:
                        # Exact 1.50 B/weight vs 2.00 B/weight (`-50%` exp_lh sector reads, `-50%` s_x loads & CTAs):
                        total_weights = n_rows * k_cols
                        self.assertEqual(exp_b.value * 2, leg_exp_b.value)
                        self.assertEqual(wt_b.value * 2, total_weights * 3)  # 1.50 B/weight!
                        self.assertEqual(leg_wt_b.value, total_weights * 2)  # 2.00 B/weight previously!
                        self.assertEqual(sx_l.value * 2, leg_sx_l.value)
                        self.assertEqual(ctas.value, n_rows // 16)
                        self.assertEqual(leg_ctas.value, n_rows // 8)

            # Also verify ABI v4 `bf12_gemv_m1_16_fused_kernel` (`routed_expert_norm(1536)` + TP slice + CSR + `residual_add` + byte-range `l2_prefetched_bytes`)
            # across every M = 1..16!
            full_k_f, k_f, n_f = 1536, 512, 320
            w_f = (torch.randn((n_f, k_f), generator=g, dtype=torch.float32) * 0.05).to(torch.bfloat16)
            w_f.view(torch.uint16)[0::16, 0::19] = 0x0045
            w_f.view(torch.uint16)[8::16, 5::17] = 0x0105
            w_f = w_f.contiguous()
            packed_f = self.b12x_weight_mod.pack_bf12_csr_weight(w_f)
            fl0, fl1, fl2, fl3 = pack_exp_lut_u32(packed_f.exp_lut)
            x16_full = (torch.randn((16, full_k_f), generator=g, dtype=torch.float32) * 0.45).to(torch.bfloat16).contiguous()
            rms_w_f = (torch.randn((full_k_f,), generator=g, dtype=torch.float32) * 0.15 + 1.0).to(torch.bfloat16).contiguous()
            res16_f = (torch.randn((16, n_f), generator=g, dtype=torch.float32) * 0.25).to(torch.bfloat16).contiguous()
            bias_f = (torch.randn((n_f,), generator=g, dtype=torch.float32) * 0.03).to(torch.bfloat16).contiguous()
            for col_off_f in (0, 512, 1024):
                for m in range(1, 17):
                    xm_f = x16_full[:m].contiguous()
                    resm_f = res16_f[:m].contiguous()
                    got_f32_f = torch.empty((m, n_f), dtype=torch.float32)
                    got_bf16_f = apply_bf12_fused_rmsnorm_slice_gemv_m1_16(
                        packed_f,
                        xm_f,
                        slice_col_offset=col_off_f,
                        rms_weight=rms_w_f,
                        rms_eps=1e-5,
                        residual_add=resm_f,
                        bias=bias_f,
                        out_f32=got_f32_f,
                        l2_prefetched_bytes=12288,
                    )
                    assert got_bf16_f is not None
                    f_exp_b, f_wt_b, f_sx_l, f_ctas = (
                        ctypes.c_int64(0),
                        ctypes.c_int64(0),
                        ctypes.c_int64(0),
                        ctypes.c_int64(0),
                    )
                    lib.bf12ug_host_last_gemv_stats(
                        ctypes.byref(f_exp_b), ctypes.byref(f_wt_b), ctypes.byref(f_sx_l), ctypes.byref(f_ctas)
                    )
                    leg_bf16_f = torch.empty((m, n_f), dtype=torch.bfloat16)
                    leg_f32_f = torch.empty((m, n_f), dtype=torch.float32)
                    nnz_f = int(packed_f.csr_col_val.numel())
                    rc_f = int(
                        lib.bf12ug_host_gemv_m1_16_v4_legacy_8row(
                            xm_f.data_ptr(),
                            full_k_f,
                            col_off_f,
                            rms_w_f.data_ptr(),
                            1e-5,
                            packed_f.packed_dense.data_ptr(),
                            packed_f.csr_row_ptr.data_ptr(),
                            packed_f.csr_col_val.data_ptr() if nnz_f > 0 else 0,
                            bias_f.data_ptr(),
                            resm_f.data_ptr(),
                            leg_bf16_f.data_ptr(),
                            leg_f32_f.data_ptr(),
                            m,
                            n_f,
                            k_f,
                            nnz_f,
                            fl0,
                            fl1,
                            fl2,
                            fl3,
                            12288,
                        )
                    )
                    self.assertEqual(rc_f, 0)
                    fl_exp_b, fl_wt_b, fl_sx_l, fl_ctas = (
                        ctypes.c_int64(0),
                        ctypes.c_int64(0),
                        ctypes.c_int64(0),
                        ctypes.c_int64(0),
                    )
                    lib.bf12ug_host_last_gemv_stats(
                        ctypes.byref(fl_exp_b), ctypes.byref(fl_wt_b), ctypes.byref(fl_sx_l), ctypes.byref(fl_ctas)
                    )
                    self.assertTrue(torch.equal(got_f32_f.view(torch.uint32), leg_f32_f.view(torch.uint32)))
                    self.assertTrue(torch.equal(got_bf16_f.view(torch.uint16), leg_bf16_f.view(torch.uint16)))
                    if m <= 8:
                        self.assertEqual(f_exp_b.value * 2, fl_exp_b.value)
                        self.assertEqual(f_wt_b.value * 2, (n_f * k_f) * 3)
                        self.assertEqual(f_sx_l.value * 2, fl_sx_l.value)
                        self.assertEqual(f_ctas.value, n_f // 16)
                        self.assertEqual(fl_ctas.value, n_f // 8)
        finally:
            if prev_env is None:
                os.environ.pop("VLLM_NEMOCHONK_BF12_UNPACK_LIB", None)
            else:
                os.environ["VLLM_NEMOCHONK_BF12_UNPACK_LIB"] = prev_env
            bf12_mod._BF12UG_LIB_PATH_LOADED = None

    # -----------------------------------------------------------------------
    # TARGET 2B: Hardware SM89/SM121 `<cuda_fp8.h>` `cvt.rn.f16x2.e4m3x2` `0-ULP`
    # -----------------------------------------------------------------------
    def test_target2b_hardware_sm121_fp8_e4m3fn_decode_all_256_bytes_and_packed_x4_0ulp(
        self,
    ) -> None:
        hw_lib = ctypes.CDLL(str(self.hw_fp8_so))
        hw_lib.dsa_has_hw_fp8_compiled.argtypes = []
        hw_lib.dsa_has_hw_fp8_compiled.restype = ctypes.c_int
        hw_lib.eval_hw_fp8_all256.argtypes = [ctypes.POINTER(ctypes.c_uint32)]
        hw_lib.eval_hw_fp8_all256.restype = None
        hw_lib.eval_hw_fp8x4_batch.argtypes = [
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        hw_lib.eval_hw_fp8x4_batch.restype = None

        # Confirm `#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890) && DSA_HAS_CUDA_FP8_HEADER` was active!
        self.assertEqual(int(hw_lib.dsa_has_hw_fp8_compiled()), 1)

        ref_lut_u32 = reference_fp8_e4m3fn_lut_f32().view(np.uint32)
        self.assertEqual(int(ref_lut_u32[0x7F]), 0x7FC00000)
        self.assertEqual(int(ref_lut_u32[0xFF]), 0xFFC00000)

        # 1. Exhaustive scalar 256-byte `0-ULP` bitwise check:
        got_256 = np.zeros((256,), dtype=np.uint32)
        hw_lib.eval_hw_fp8_all256(got_256.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)))
        np.testing.assert_array_equal(got_256, ref_lut_u32)

        # 2. Exhaustive 65,536 byte-pair + adversarial NaN-in-every-byte-lane packed `uint32_t` x4 check:
        b0 = np.repeat(np.arange(256, dtype=np.uint32), 256)
        b1 = np.tile(np.arange(256, dtype=np.uint32), 256)
        rng = np.random.default_rng(20260802)
        b2 = rng.integers(0, 256, size=65536, dtype=np.uint32)
        b3 = rng.integers(0, 256, size=65536, dtype=np.uint32)
        packed_words = (b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)).astype(np.uint32)

        got_x4 = np.zeros((65536 * 4,), dtype=np.uint32)
        hw_lib.eval_hw_fp8x4_batch(
            packed_words.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            65536,
            got_x4.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        )
        expected_x4 = np.stack(
            [ref_lut_u32[b0], ref_lut_u32[b1], ref_lut_u32[b2], ref_lut_u32[b3]],
            axis=1,
        ).reshape(-1)
        np.testing.assert_array_equal(got_x4, expected_x4)

    # -----------------------------------------------------------------------
    # TARGET 2A: `TP=1, 3, 4` Query-Sharded Replicated `MistralLarge5Indexer` Prefill
    # -----------------------------------------------------------------------
    def test_target2a_tp_query_sharded_prefill_indexer_0ulp_across_tp1_tp3_tp4_and_blockmax(
        self,
    ) -> None:
        dsa_cdll = ctypes.CDLL(str(self.dsa_so))
        self.assertTrue(_configure_dsa_cdll(dsa_cdll))
        prev_dsa = _set_sm121_dsa_lib_for_testing(dsa_cdll)
        try:
            g = torch.Generator().manual_seed(20260803)

            # Case A: Non-divisible `M = 197` 2-chunk multi-sequence prefill (with prefix cache + planted score ties)
            # across `TP = 3` (`66, 66, 65` rows) and `TP = 4` (`50, 50, 50, 47` rows) and `use_mx_scale in {False, True}`:
            m_tot, h_q, page_sz, num_pg, topk_k = 197, 8, 64, 16, 48
            q_fp8 = torch.randint(0, 254, (m_tot, h_q, INDEXER_HEAD_DIM), generator=g, dtype=torch.uint8)
            weights = torch.randn((m_tot, h_q), generator=g, dtype=torch.float32).abs() + 0.05
            kv_cache = torch.randint(0, 254, (num_pg, page_sz, INDEXER_FP8_ROW_BYTES), generator=g, dtype=torch.uint8)
            # Duplicate page 2 into page 3 to force exact score ties -> tests lowest-index tie-break invariance!
            kv_cache[3].copy_(kv_cache[2])
            kv_cache[:, :, 128:] = 127

            # Chunk 0: tokens [0..101) (seq0 = 55 tokens with 32 prefix-cached -> ks=0, ke=33..87; seq1 = 46 tokens -> ks=87, ke=88..133)
            bt0 = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=torch.int32)
            cu0 = torch.tensor([0, 87, 180], dtype=torch.int32)
            ks0 = torch.tensor([0] * 55 + [87] * 46, dtype=torch.int32)
            ke0 = torch.tensor(list(range(33, 88)) + list(range(88, 134)), dtype=torch.int32)

            # Chunk 1: tokens [101..197) (seq1 continuation = 47 tokens -> ks=87, ke=134..180; seq2 = 49 tokens -> ks=180, ke=181..229)
            bt1 = torch.tensor([[4, 5, 6, 7], [8, 9, 10, 11]], dtype=torch.int32)
            cu1 = torch.tensor([87, 180, 240], dtype=torch.int32)
            ks1 = torch.tensor([87] * 47 + [180] * 49, dtype=torch.int32)
            ke1 = torch.tensor(list(range(134, 181)) + list(range(181, 230)), dtype=torch.int32)

            chunks = [
                SimpleNamespace(
                    token_start=0, token_end=101, block_table=bt0, cu_seq_lens=cu0,
                    num_reqs=2, total_seq_lens=180, cu_seqlen_ks=ks0, cu_seqlen_ke=ke0,
                ),
                SimpleNamespace(
                    token_start=101, token_end=197, block_table=bt1, cu_seq_lens=cu1,
                    num_reqs=2, total_seq_lens=153, cu_seqlen_ks=ks1, cu_seqlen_ke=ke1,
                ),
            ]
            meta = SimpleNamespace(
                num_decode_tokens=0,
                num_decodes=0,
                num_prefill_tokens=m_tot,
                decode=None,
                prefill=SimpleNamespace(chunks=chunks),
            )

            for mx_scale in (False, True):
                if not mx_scale:
                    # Valid FP32 scale `1.0f` (`0x3F800000` little-endian = `00, 00, 80, 3F`):
                    kv_cache[:, :, 128] = 0x00
                    kv_cache[:, :, 129] = 0x00
                    kv_cache[:, :, 130] = 0x80
                    kv_cache[:, :, 131] = 0x3F
                else:
                    kv_cache[:, :, 128:] = 127

                ref_buf = torch.full((m_tot + 8, topk_k), -5, dtype=torch.int32)
                self.assertTrue(
                    try_sm121_dsa_indexer_from_metadata(
                        q_fp8=q_fp8, weights=weights, kv_cache=kv_cache, metadata=meta,
                        topk_indices_buffer=ref_buf, topk_tokens=topk_k, use_mx_scale=mx_scale,
                        tp_size=1, tp_rank=0, tp_group=None, allow_cpu_for_testing=True,
                    )
                )
                # Trailing rows `[m_tot:]` untouched:
                self.assertTrue(bool((ref_buf[m_tot:] == -5).all().item()))

                for tp_w in (3, 4):
                    rows_per_r = (m_tot + tp_w - 1) // tp_w
                    local_shards: list[torch.Tensor] = []
                    for r in range(tp_w):
                        captured: list[torch.Tensor] = []

                        class _CapGrp:
                            @staticmethod
                            def all_gather(inp: torch.Tensor, dim: int = 0) -> torch.Tensor:
                                assert dim == 0 and tuple(inp.shape) == (rows_per_r, topk_k)
                                captured.append(inp.clone())
                                return inp.repeat((tp_w, 1))

                        tmp = torch.full((m_tot + 8, topk_k), -5, dtype=torch.int32)
                        self.assertTrue(
                            try_sm121_dsa_indexer_from_metadata(
                                q_fp8=q_fp8, weights=weights, kv_cache=kv_cache, metadata=meta,
                                topk_indices_buffer=tmp, topk_tokens=topk_k, use_mx_scale=mx_scale,
                                tp_size=tp_w, tp_rank=r, tp_group=_CapGrp(),
                                allow_cpu_for_testing=True,
                            )
                        )
                        self.assertEqual(len(captured), 1)
                        local_shards.append(captured[0])

                    full_gathered = torch.cat(local_shards, dim=0)
                    self.assertEqual(tuple(full_gathered.shape), (tp_w * rows_per_r, topk_k))

                    class _FullGrp:
                        @staticmethod
                        def all_gather(inp: torch.Tensor, dim: int = 0) -> torch.Tensor:
                            assert dim == 0
                            return full_gathered

                    for r in range(tp_w):
                        got_buf = torch.full((m_tot + 8, topk_k), -5, dtype=torch.int32)
                        self.assertTrue(
                            try_sm121_dsa_indexer_from_metadata(
                                q_fp8=q_fp8, weights=weights, kv_cache=kv_cache, metadata=meta,
                                topk_indices_buffer=got_buf, topk_tokens=topk_k, use_mx_scale=mx_scale,
                                tp_size=tp_w, tp_rank=r, tp_group=_FullGrp(),
                                allow_cpu_for_testing=True,
                            )
                        )
                        self.assertTrue(
                            torch.equal(got_buf, ref_buf),
                            f"TP={tp_w} rank={r} mx={mx_scale} differed from TP=1!",
                        )

            # Case B: `BlockMax-32` (`seq_len = 33024 > 32768`) deep-context TP=3 sharded prefill (`M = 96`):
            m_deep, sl_deep, topk_deep = 96, 33024, 128
            pages_deep = (sl_deep + page_sz - 1) // page_sz  # 516 logical pages mapped onto 16 physical pages
            bt_deep = (torch.arange(pages_deep, dtype=torch.int32) % num_pg).unsqueeze(0).contiguous()
            cu_deep = torch.tensor([0, sl_deep], dtype=torch.int32)
            ks_deep = torch.zeros((m_deep,), dtype=torch.int32)
            ke_deep = torch.arange(sl_deep - m_deep + 1, sl_deep + 1, dtype=torch.int32)
            meta_deep = SimpleNamespace(
                num_decode_tokens=0,
                num_decodes=0,
                num_prefill_tokens=m_deep,
                decode=None,
                prefill=SimpleNamespace(
                    chunks=[
                        SimpleNamespace(
                            token_start=0, token_end=m_deep, block_table=bt_deep,
                            cu_seq_lens=cu_deep, num_reqs=1, total_seq_lens=sl_deep,
                            cu_seqlen_ks=ks_deep, cu_seqlen_ke=ke_deep,
                        )
                    ]
                ),
            )
            kv_cache[:, :, 128:] = 127
            ref_deep = torch.empty((m_deep, topk_deep), dtype=torch.int32)
            self.assertTrue(
                try_sm121_dsa_indexer_from_metadata(
                    q_fp8=q_fp8[:m_deep], weights=weights[:m_deep], kv_cache=kv_cache,
                    metadata=meta_deep, topk_indices_buffer=ref_deep, topk_tokens=topk_deep,
                    use_mx_scale=True, tp_size=1, tp_rank=0, tp_group=None, allow_cpu_for_testing=True,
                )
            )
            shards_deep: list[torch.Tensor] = []
            for r in range(3):
                class _DeepCap:
                    @staticmethod
                    def all_gather(inp: torch.Tensor, dim: int = 0) -> torch.Tensor:
                        shards_deep.append(inp.clone())
                        return inp.repeat((3, 1))

                tmp_d = torch.empty((m_deep, topk_deep), dtype=torch.int32)
                self.assertTrue(
                    try_sm121_dsa_indexer_from_metadata(
                        q_fp8=q_fp8[:m_deep], weights=weights[:m_deep], kv_cache=kv_cache,
                        metadata=meta_deep, topk_indices_buffer=tmp_d, topk_tokens=topk_deep,
                        use_mx_scale=True, tp_size=3, tp_rank=r, tp_group=_DeepCap(),
                        allow_cpu_for_testing=True,
                    )
                )
            gathered_deep = torch.cat(shards_deep, dim=0)
            self.assertTrue(torch.equal(gathered_deep[:m_deep], ref_deep))

            # Case C: Verify env kill-switch (`VLLM_NEMOCHONK_SM121_INDEXER_TP_SHARD=0`) and `M < 96` bypass `all_gather`:
            ag_calls = [0]

            class _CountingGrp:
                @staticmethod
                def all_gather(inp: torch.Tensor, dim: int = 0) -> torch.Tensor:
                    ag_calls[0] += 1
                    return inp.repeat((3, 1))

            prev_shard_env = os.environ.get("VLLM_NEMOCHONK_SM121_INDEXER_TP_SHARD")
            try:
                os.environ["VLLM_NEMOCHONK_SM121_INDEXER_TP_SHARD"] = "0"
                out_off = torch.full((m_tot + 8, topk_k), -5, dtype=torch.int32)
                self.assertTrue(
                    try_sm121_dsa_indexer_from_metadata(
                        q_fp8=q_fp8, weights=weights, kv_cache=kv_cache, metadata=meta,
                        topk_indices_buffer=out_off, topk_tokens=topk_k, use_mx_scale=True,
                        tp_size=3, tp_rank=1, tp_group=_CountingGrp(), allow_cpu_for_testing=True,
                    )
                )
                self.assertEqual(ag_calls[0], 0)
                self.assertTrue(torch.equal(out_off, ref_buf))
            finally:
                if prev_shard_env is None:
                    os.environ.pop("VLLM_NEMOCHONK_SM121_INDEXER_TP_SHARD", None)
                else:
                    os.environ["VLLM_NEMOCHONK_SM121_INDEXER_TP_SHARD"] = prev_shard_env

            # Small prefill `M = 64 < 96` also runs locally without `all_gather` overhead:
            meta_small = SimpleNamespace(
                num_decode_tokens=0,
                num_decodes=0,
                num_prefill_tokens=64,
                decode=None,
                prefill=SimpleNamespace(
                    chunks=[
                        SimpleNamespace(
                            token_start=0, token_end=64, block_table=bt0, cu_seq_lens=cu0,
                            num_reqs=2, total_seq_lens=180, cu_seqlen_ks=ks0[:64], cu_seqlen_ke=ke0[:64],
                        )
                    ]
                ),
            )
            out_small = torch.empty((64, topk_k), dtype=torch.int32)
            self.assertTrue(
                try_sm121_dsa_indexer_from_metadata(
                    q_fp8=q_fp8[:64], weights=weights[:64], kv_cache=kv_cache, metadata=meta_small,
                    topk_indices_buffer=out_small, topk_tokens=topk_k, use_mx_scale=True,
                    tp_size=3, tp_rank=2, tp_group=_CountingGrp(), allow_cpu_for_testing=True,
                )
            )
            self.assertEqual(ag_calls[0], 0)
        finally:
            _restore_sm121_dsa_lib_for_testing(prev_dsa)

    # -----------------------------------------------------------------------
    # TARGET 3A: Zero-Copy `gdp_prefill` & Zero-Sync Scalar Cache (`patches/vllm/0010` + `0022`)
    # -----------------------------------------------------------------------
    def test_target3a_vllm_22_patches_zero_fuzz_and_gdp_prefill_zero_copy_zero_sync(
        self,
    ) -> None:
        vllm_dir = REPO_ROOT / "patches" / "vllm"
        vllm_series = [
            ln.strip()
            for ln in (vllm_dir / "series").read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
        self.assertEqual(len(vllm_series), 23)

        vllm_patches = [
            (fname, (vllm_dir / fname).read_text(encoding="utf-8"))
            for fname in vllm_series
        ]
        base_files, created_files = _reconstruct_pre_series_base_files(vllm_patches)

        with tempfile.TemporaryDirectory(dir="/tmp") as td_s:
            vllm_work = Path(td_s) / "vllm_tree"
            vllm_work.mkdir()
            for rel, content in base_files.items():
                dst = vllm_work / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_text(content, encoding="utf-8")

            for fname in vllm_series:
                res = subprocess.run(
                    [
                        "patch", "-p1", "--fuzz=0", "--no-backup-if-mismatch",
                        "--batch", "-d", str(vllm_work), "-i", str(vllm_dir / fname),
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                self.assertNotIn("offset", res.stdout.lower(), f"{fname} had hunk offset: {res.stdout}")
                self.assertNotIn("fuzz", res.stdout.lower(), f"{fname} used fuzz: {res.stdout}")

            for rel in sorted(created_files):
                if rel.endswith(".py"):
                    py_compile.compile(str(vllm_work / rel), doraise=True)

            gdp_src = (vllm_work / "vllm/models/mistral/mistral_large5/nvidia/gdp.py").read_text(
                encoding="utf-8"
            )

        # Extract `_B12X_GDP_PREFILL_CACHE` .. `_run_b12x_gdp_prefill` block from patched `gdp.py` and execute live!
        m_start = gdp_src.index("_B12X_GDP_PREFILL_CACHE: dict[tuple, tuple] = {}")
        m_end = gdp_src.index("def compute_log_decay(")
        snippet = gdp_src[m_start:m_end]

        bound_calls: list[dict[str, Any]] = []

        class _FakePreparedState:
            layout = SimpleNamespace(
                scratch_specs=lambda: (
                    SimpleNamespace(shape=(256,), dtype=torch.uint8, device=torch.device("cpu")),
                )
            )

            @staticmethod
            def bind(**kw: Any) -> dict[str, Any]:
                return kw

            @staticmethod
            def run(binding: Any) -> None:
                pass

        class _FakeSession:
            def __init__(self, **kw: Any) -> None:
                pass

            def __enter__(self) -> "_FakeSession":
                return self

            def __exit__(self, *_a: Any) -> None:
                pass

            @staticmethod
            def prepare(reqs: Any) -> str:
                for req in reqs:
                    req["prepare_call"](_FakePreparedState())
                return "guard"

        class _FakeDecl:
            @staticmethod
            def request(*, name: str, prepare_call: Any) -> dict[str, Any]:
                return {"name": name, "prepare_call": prepare_call}

        class _FakeGdpPrefill:
            Caps = lambda **kw: SimpleNamespace(**kw)  # noqa: E731

            @staticmethod
            def invocation_from_tensors(**kw: Any) -> tuple[Any, ...]:
                return tuple((k, str(v.dtype)) for k, v in sorted(kw.items()) if v is not None)

            @staticmethod
            def plan(caps: Any, invocation: Any) -> _FakeDecl:
                return _FakeDecl()

            @staticmethod
            def bind(decl: Any, **kw: Any) -> dict[str, Any]:
                bound_calls.append(kw)
                return kw

            @staticmethod
            def run(binding: Any, **kw: Any) -> None:
                binding["output"].fill_(1.25)

        fake_b12x_prep = types.ModuleType("b12x.preparation")
        fake_b12x_prep.PreparationSession = _FakeSession  # type: ignore[attr-defined]
        fake_b12x_ptypes = types.ModuleType("b12x.preparation.types")
        fake_b12x_ptypes.PreparedCall = lambda *, run: SimpleNamespace(run=run)  # type: ignore[attr-defined]
        fake_b12x_seq = types.ModuleType("b12x.sequence")
        fake_b12x_seq.gdp_prefill = _FakeGdpPrefill  # type: ignore[attr-defined]
        fake_b12x = types.ModuleType("b12x")
        fake_b12x.preparation = fake_b12x_prep  # type: ignore[attr-defined]
        fake_b12x.sequence = fake_b12x_seq  # type: ignore[attr-defined]

        saved_mods = {
            k: sys.modules.get(k)
            for k in ("b12x", "b12x.preparation", "b12x.preparation.types", "b12x.sequence")
        }
        try:
            sys.modules["b12x"] = fake_b12x
            sys.modules["b12x.preparation"] = fake_b12x_prep
            sys.modules["b12x.preparation.types"] = fake_b12x_ptypes
            sys.modules["b12x.sequence"] = fake_b12x_seq

            ns: dict[str, Any] = {"torch": torch, "NULL_BLOCK_ID": 0}
            exec(compile(snippet, "<patched_gdp_0010>", "exec"), ns)
            run_prefill_fn = ns["_run_b12x_gdp_prefill"]
            row_contig_fn = ns["_b12x_gdp_row_contiguous"]

            # Simulate exact TP=3 `MistralGDPAttention` `[M=128, 14*704]` `mixed_qkv` split + `[M=128, 14*4]` `decay_beta` split
            # across a mixed `num_decode_tokens = 4` + `124` prefill tokens batch!
            tot_m, dec_m, heads, num_u, hk, hv = 128, 4, 14, 3, 128, 64
            mixed_qkv = torch.randn((tot_m, heads * (hk + num_u * hk + num_u * hv)), dtype=torch.bfloat16)
            q_s, k_s, v_s = mixed_qkv.split([heads * hk, heads * num_u * hk, heads * num_u * hv], dim=-1)
            q = q_s.view(tot_m, heads, hk)[dec_m:]
            k = k_s.view(tot_m, heads, num_u, hk)[dec_m:]
            v = v_s.view(tot_m, heads, num_u, hv)[dec_m:]
            self.assertFalse(q.is_contiguous())
            self.assertFalse(k.is_contiguous())
            self.assertFalse(v.is_contiguous())

            decay_beta = torch.randn((tot_m, heads * (1 + num_u)), dtype=torch.float32)
            dec_raw, beta_raw = decay_beta.split([heads, heads * num_u], dim=-1)
            decay = dec_raw[dec_m:]
            beta_logits = beta_raw.unflatten(-1, (heads, num_u))[dec_m:]
            self.assertFalse(decay.is_contiguous())
            self.assertFalse(beta_logits.is_contiguous())

            output_full = torch.zeros((tot_m, heads, hv), dtype=torch.bfloat16)
            out_pf = output_full[dec_m:]
            ssm_state = torch.zeros((16, heads, hv, hk), dtype=torch.float32)
            pf_indices = torch.tensor([2, 5], dtype=torch.int32)
            pf_has_state = torch.tensor([True, False], dtype=torch.bool)
            pf_starts = torch.tensor([0, 60, 124], dtype=torch.int32)
            a_log = torch.zeros((heads,), dtype=torch.float32)
            dt_bias = torch.zeros((heads,), dtype=torch.float32)

            # First call primes `_B12X_GDP_INT32_IOTA`; subsequent 40 calls must allocate 0 scalar tensors!
            run_prefill_fn(
                q, k, v, decay, beta_logits, a_log, dt_bias, -20.0,
                ssm_state, pf_indices, pf_has_state, pf_starts, out_pf,
            )
            orig_torch_tensor = torch.tensor
            tensor_calls = [0]

            def _forbid_torch_tensor(*a: Any, **kw: Any) -> Any:
                tensor_calls[0] += 1
                return orig_torch_tensor(*a, **kw)

            torch.tensor = _forbid_torch_tensor  # type: ignore[assignment]
            try:
                for _layer_i in range(40):
                    run_prefill_fn(
                        q, k, v, decay, beta_logits, a_log, dt_bias, -20.0,
                        ssm_state, pf_indices, pf_has_state, pf_starts, out_pf,
                    )
            finally:
                torch.tensor = orig_torch_tensor  # type: ignore[assignment]

            self.assertEqual(tensor_calls[0], 0, "Expected 0 torch.tensor H2D calls across 40 GDP layers!")
            last_b = bound_calls[-1]
            # Verify 100% zero-copy pointer identity on q, k, v, decay, beta_logits, cu_seqlens, final_idx, output:
            self.assertEqual(last_b["q"].data_ptr(), q.data_ptr())
            self.assertEqual(last_b["k"].data_ptr(), k.data_ptr())
            self.assertEqual(last_b["v"].data_ptr(), v.data_ptr())
            self.assertEqual(last_b["a"].data_ptr(), decay.data_ptr())
            self.assertEqual(last_b["b"].data_ptr(), beta_logits.data_ptr())
            self.assertEqual(last_b["cu_seqlens"].data_ptr(), pf_starts.data_ptr())
            self.assertEqual(last_b["final_state_indices"].data_ptr(), pf_indices.data_ptr())
            self.assertEqual(last_b["output"].data_ptr(), out_pf.data_ptr())
            self.assertEqual(tuple(last_b["num_seqs"].shape), (1,))
            self.assertEqual(int(last_b["num_seqs"].item()), 2)
            self.assertEqual(tuple(last_b["num_tokens"].shape), (1,))
            self.assertEqual(int(last_b["num_tokens"].item()), 124)
            self.assertEqual(last_b["initial_state_indices"].tolist(), [2, 0])

            # Verify non-row-contiguous (inner transposed) input still falls back safely to `.contiguous()`:
            non_row_c = q.transpose(1, 2)
            fixed_c = row_contig_fn(non_row_c, align_16b=True)
            self.assertTrue(fixed_c.is_contiguous())
            self.assertTrue(torch.equal(fixed_c, non_row_c))
        finally:
            for k, old_m in saved_mods.items():
                if old_m is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = old_m

    # -----------------------------------------------------------------------
    # TARGET 3B: Active-Expert-Only `zs_tile_active` (`M = 49..256`) & `MAX_SLOTS = 2048`
    # -----------------------------------------------------------------------
    def test_target3b_zero_skip_active_tile_m49_256_and_max_slots_2048_0ulp(
        self,
    ) -> None:
        zs_lib = ctypes.CDLL(str(self.zskip_so))
        vp, ci, cf, csz = ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_size_t
        zs_lib.zs_abi_version.restype, zs_lib.zs_abi_version.argtypes = ci, []
        zs_lib.zs_bytes.restype, zs_lib.zs_bytes.argtypes = csz, [ci, ci, ci]
        zs_lib.zs_slot_bytes.restype, zs_lib.zs_slot_bytes.argtypes = csz, [ci]
        zs_lib.zs_sum_floats.restype, zs_lib.zs_sum_floats.argtypes = csz, [ci]
        zs_lib.zs_build.restype, zs_lib.zs_build.argtypes = ci, [vp, vp, vp, vp, ci, ci, vp]
        zs_lib.zs_tile.restype, zs_lib.zs_tile.argtypes = ci, [vp, vp, ci, ci, vp]
        zs_lib.zs_tile_active.restype, zs_lib.zs_tile_active.argtypes = ci, [
            vp, vp, vp, ci, ci, vp, ci, ci, vp,
        ]
        zs_lib.zs_m1.restype, zs_lib.zs_m1.argtypes = ci, [
            vp, ci, vp, vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, ci, cf, vp,
        ]
        zs_lib.zs_fc1_act.restype, zs_lib.zs_fc1_act.argtypes = ci, [
            vp, ci, vp, vp, vp, vp, vp, ci, ci, ci, ci, ci, cf, vp,
        ]
        zs_lib.zs_fc2_preact.restype, zs_lib.zs_fc2_preact.argtypes = ci, [
            vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, cf, vp,
        ]
        zs_lib.zs_host_set_f32_tap.restype, zs_lib.zs_host_set_f32_tap.argtypes = None, [vp]
        zs_lib.zs_host_last_tiled_experts.restype, zs_lib.zs_host_last_tiled_experts.argtypes = ci, []

        self.assertEqual(int(zs_lib.zs_abi_version()), 3)
        g = torch.Generator().manual_seed(20260804)

        # 1. `zs_tile_active` `0-ULP` active-expert parity across `E = 128` (and `E = 512`), `int32` & `int64`:
        for e_cnt, n_inter, id_dt in (
            (512, 768, torch.int32),
            (128, 2560, torch.int32),
            (128, 2048, torch.int64),
        ):
            wb = int(zs_lib.zs_bytes(e_cnt, 0, n_inter))
            sb = int(zs_lib.zs_bytes(e_cnt, 1, n_inter))
            w2_src = torch.randint(0, 256, (wb,), generator=g, dtype=torch.uint8)
            sfb_src = torch.full((sb,), 0x7F, dtype=torch.uint8)
            col_w = torch.empty((wb,), dtype=torch.uint8)
            own_s = torch.empty((sb,), dtype=torch.uint8)
            out_full = torch.empty((wb,), dtype=torch.uint8)
            out_act = torch.full((wb,), 0xAA, dtype=torch.uint8)
            mask_buf = torch.empty((int(zs_lib.zs_slot_bytes(2048)),), dtype=torch.uint8)

            self.assertEqual(
                int(zs_lib.zs_build(w2_src.data_ptr(), sfb_src.data_ptr(), col_w.data_ptr(), own_s.data_ptr(), e_cnt, n_inter, 0)),
                0,
            )
            self.assertEqual(
                int(zs_lib.zs_tile(col_w.data_ptr(), out_full.data_ptr(), e_cnt, n_inter, 0)),
                0,
            )
            self.assertTrue(torch.equal(out_full, w2_src))

            # Skewed M=64, topk=10 batch (~42 unique active experts + `-1` invalid sentinel ignored cleanly):
            pool = torch.randperm(e_cnt, generator=g)[:42]
            ids = pool[torch.randint(0, 42, (64, 10), generator=g)].to(id_dt).contiguous()
            ids[0, 0] = -1
            expected_active = sorted(int(x) for x in torch.unique(ids).tolist() if 0 <= int(x) < e_cnt)

            self.assertEqual(
                int(
                    zs_lib.zs_tile_active(
                        col_w.data_ptr(),
                        out_act.data_ptr(),
                        ids.data_ptr(),
                        1 if id_dt == torch.int64 else 0,
                        int(ids.numel()),
                        mask_buf.data_ptr(),
                        e_cnt,
                        n_inter,
                        0,
                    )
                ),
                0,
            )
            self.assertEqual(int(zs_lib.zs_host_last_tiled_experts()), len(expected_active))
            per_e = wb // e_cnt
            for eid in expected_active:
                self.assertTrue(
                    torch.equal(
                        out_act[eid * per_e : (eid + 1) * per_e],
                        out_full[eid * per_e : (eid + 1) * per_e],
                    )
                )

        # 2. Widened `MAX_SLOTS = 2048` (`M = 64, topk = 10 -> rt = 640 > 512` and `M = 96, topk = 10 -> rt = 960 > 512`):
        # Prove 100% `0-ULP` FP32 & BF16 batch invariance between `M = 1` (`zs_m1`) and `M = 96` (`zs_fc1_act + zs_fc2_preact`)!
        e_m, n_m, k_m, topk_m, m_big = 32, 768, 1536, 10, 96
        rt_big = m_big * topk_m  # 960 > old 512 limit!
        w1_bytes = e_m * (n_m // 256) * (k_m // 128) * 16384
        s1_bytes = e_m * (n_m // 256) * (k_m // 128) * 1024
        w2_bytes = int(zs_lib.zs_bytes(e_m, 0, n_m))
        s2_bytes = int(zs_lib.zs_bytes(e_m, 1, n_m))

        w1_t = torch.randint(0, 256, (w1_bytes,), generator=g, dtype=torch.uint8)
        sf1_t = torch.randint(125, 129, (s1_bytes,), generator=g, dtype=torch.uint8)
        w2_raw = torch.randint(0, 256, (w2_bytes,), generator=g, dtype=torch.uint8)
        sf2_raw = torch.randint(125, 129, (s2_bytes,), generator=g, dtype=torch.uint8)
        w2_col = torch.empty((w2_bytes,), dtype=torch.uint8)
        sf2_col = torch.empty((s2_bytes,), dtype=torch.uint8)
        self.assertEqual(
            int(zs_lib.zs_build(w2_raw.data_ptr(), sf2_raw.data_ptr(), w2_col.data_ptr(), sf2_col.data_ptr(), e_m, n_m, 0)),
            0,
        )

        a_big = (torch.randn((m_big, k_m), generator=g, dtype=torch.float32) * 0.4).to(torch.bfloat16).contiguous()
        ids_big = torch.randint(0, e_m, (m_big, topk_m), generator=g, dtype=torch.int32).contiguous()
        rw_big = (torch.rand((m_big, topk_m), generator=g, dtype=torch.float32) * 0.3 + 0.05).contiguous()

        slots_buf = torch.empty((int(zs_lib.zs_slot_bytes(2048)),), dtype=torch.uint8)
        inter_big = torch.empty((rt_big * n_m,), dtype=torch.float32)
        sum_big = torch.zeros((int(zs_lib.zs_sum_floats(2048)),), dtype=torch.float32)
        out_big = torch.empty((m_big, k_m), dtype=torch.bfloat16)
        tap_big = torch.empty((m_big, k_m), dtype=torch.float32)

        zs_lib.zs_host_set_f32_tap(tap_big.data_ptr())
        try:
            self.assertEqual(
                int(
                    zs_lib.zs_fc1_act(
                        ids_big.data_ptr(), 0, slots_buf.data_ptr(), a_big.data_ptr(),
                        w1_t.data_ptr(), sf1_t.data_ptr(), inter_big.data_ptr(),
                        rt_big, topk_m, e_m, n_m, n_m, 16.0, 0,
                    )
                ),
                0,
            )
            self.assertEqual(
                int(
                    zs_lib.zs_fc2_preact(
                        slots_buf.data_ptr(), inter_big.data_ptr(), w2_col.data_ptr(), sf2_col.data_ptr(),
                        rw_big.data_ptr(), sum_big.data_ptr(), out_big.data_ptr(),
                        rt_big, topk_m, n_m, n_m, 16.0, 0,
                    )
                ),
                0,
            )

            # Compare sample rows `(0, 17, 55, 95)` against single-token `zs_m1` (`0-ULP` FP32 & BF16!):
            for check_row in (0, 17, 55, 95):
                tap_1 = torch.empty((1, k_m), dtype=torch.float32)
                out_1 = torch.empty((1, k_m), dtype=torch.bfloat16)
                inter_1 = torch.empty((topk_m * n_m,), dtype=torch.float32)
                zs_lib.zs_host_set_f32_tap(tap_1.data_ptr())
                self.assertEqual(
                    int(
                        zs_lib.zs_m1(
                            ids_big[check_row].contiguous().data_ptr(),
                            0,
                            a_big[check_row : check_row + 1].contiguous().data_ptr(),
                            w1_t.data_ptr(),
                            sf1_t.data_ptr(),
                            inter_1.data_ptr(),
                            w2_col.data_ptr(),
                            sf2_col.data_ptr(),
                            rw_big[check_row].contiguous().data_ptr(),
                            sum_big.data_ptr(),
                            out_1.data_ptr(),
                            topk_m,
                            topk_m,
                            e_m,
                            n_m,
                            n_m,
                            16.0,
                            0,
                        )
                    ),
                    0,
                )
                self.assertTrue(
                    torch.equal(tap_big[check_row].view(torch.uint32), tap_1[0].view(torch.uint32)),
                    f"Row {check_row} FP32 differed between M=96 (rt=960) and M=1!",
                )
                self.assertTrue(
                    torch.equal(out_big[check_row].view(torch.uint16), out_1[0].view(torch.uint16)),
                    f"Row {check_row} BF16 differed between M=96 (rt=960) and M=1!",
                )
        finally:
            zs_lib.zs_host_set_f32_tap(0)

        # 3. End-to-end `zero_skip.maybe_install_multi_tp_zero_skip()` routing check (`zs_tile_active` for M=64..256 vs `zs_tile` for M=300):
        def _mk_mod(name: str, **attrs: Any) -> types.ModuleType:
            m = types.ModuleType(name)
            for k_a, v_a in attrs.items():
                setattr(m, k_a, v_a)
            return m

        b12x_seen: list[tuple[int, torch.Tensor]] = []

        def _fake_run_b12x_moe_plan(*, hidden_states: torch.Tensor, prepared: Any, **kw: Any) -> torch.Tensor:
            m_cur = int(hidden_states.shape[0])
            tids = kw.get("topk_ids")
            w2_e = prepared.w2_fp4.view(prepared.num_experts, -1)
            if isinstance(tids, torch.Tensor):
                # Read ONLY `w2_fp4[expert_id]` for active experts in `tids[:m_cur]`, just like b12x dynamic kernel!
                uniq = torch.unique(tids[:m_cur])
                snap = torch.stack([w2_e[int(e)].clone() for e in uniq], dim=0)
            else:
                snap = w2_e.clone()
            b12x_seen.append((m_cur, snap))
            return hidden_states

        class _FakeB12xExperts:
            def process_weights_after_loading(self, layer: Any) -> None:
                pass

        fake_vllm_b12x = _mk_mod(
            "vllm.model_executor.layers.fused_moe.b12x",
            _run_b12x_moe_plan=_fake_run_b12x_moe_plan,
            B12xExperts=_FakeB12xExperts,
        )
        fake_td = _mk_mod("b12x.moe._shared.kernels.tiny_decode", tiny_decode_max_tokens=lambda *a, **kw: 16)
        fake_tuning = _mk_mod("b12x.moe.fused_moe._tuning", _sm121_clamped_relu2_default_config=lambda q, c, d: c)
        fake_impl = _mk_mod("b12x.moe.fused_moe._impl", _launch_tiny_decode_flat=lambda **kw: None)
        fake_kernels = _mk_mod("b12x.moe._shared.kernels", tiny_decode=fake_td)
        fake_shared = _mk_mod("b12x.moe._shared", kernels=fake_kernels)
        fake_fmoe = _mk_mod("b12x.moe.fused_moe", _impl=fake_impl, _tuning=fake_tuning)
        fake_moe = _mk_mod("b12x.moe", fused_moe=fake_fmoe, _shared=fake_shared)
        fake_b12x_root = _mk_mod("b12x", moe=fake_moe)
        fake_vllm_fmoe = _mk_mod("vllm.model_executor.layers.fused_moe", b12x=fake_vllm_b12x)
        fake_vllm_layers = _mk_mod("vllm.model_executor.layers", fused_moe=fake_vllm_fmoe)
        fake_vllm_me = _mk_mod("vllm.model_executor", layers=fake_vllm_layers)
        fake_vllm_root = _mk_mod("vllm", model_executor=fake_vllm_me)

        inject_mods = (
            fake_b12x_root, fake_moe, fake_fmoe, fake_impl, fake_tuning, fake_shared, fake_kernels, fake_td,
            fake_vllm_root, fake_vllm_me, fake_vllm_layers, fake_vllm_fmoe, fake_vllm_b12x,
        )
        saved_sys = {m.__name__: sys.modules.get(m.__name__) for m in inject_mods}
        prev_zs_lib = os.environ.get("VLLM_NEMOCHONK_ZERO_SKIP_LIB")
        prev_zs_rows = os.environ.get("VLLM_NEMOCHONK_ZERO_SKIP_ROWS")
        orig_cur_stream = torch.cuda.current_stream
        orig_capturing = torch.cuda.is_current_stream_capturing
        try:
            for m in inject_mods:
                sys.modules[m.__name__] = m
            zero_skip._INSTALLED = False
            os.environ["VLLM_NEMOCHONK_ZERO_SKIP_LIB"] = str(self.zskip_so)
            os.environ["VLLM_NEMOCHONK_ZERO_SKIP_ROWS"] = "48"
            torch.cuda.current_stream = lambda *_a, **_k: SimpleNamespace(cuda_stream=0)  # type: ignore[assignment]
            torch.cuda.is_current_stream_capturing = lambda: False  # type: ignore[assignment]

            self.assertTrue(zero_skip.maybe_install_multi_tp_zero_skip())

            @dataclasses.dataclass
            class _PrepObj:
                num_experts: int
                hidden_size: int
                intermediate_size: int
                w1_fp4: torch.Tensor
                w1_blockscale: torch.Tensor
                w2_fp4: torch.Tensor
                w2_blockscale: torch.Tensor

            e_hook, n_hook = 16, 768
            orig_w2_hook = torch.randint(1, 255, (e_hook, 1536, n_hook // 2), generator=g, dtype=torch.uint8)
            orig_w2_ref = orig_w2_hook.clone().view(e_hook, -1)
            prep = _PrepObj(
                num_experts=e_hook,
                hidden_size=1536,
                intermediate_size=n_hook,
                w1_fp4=torch.ones((e_hook, n_hook, 768), dtype=torch.uint8),
                w1_blockscale=torch.full((e_hook, n_hook, 48), 0x7F, dtype=torch.uint8),
                w2_fp4=orig_w2_hook,
                w2_blockscale=torch.full((e_hook, 1536, n_hook // 32), 0x7F, dtype=torch.uint8),
            )

            # Call with `M = 64` and padded `[96, 10]` `topk_ids` where live rows `[:64]` touch only 5 experts,
            # while trailing padded rows `[64:96]` contain other experts — proves live slicing `topk_ids[:m_rows]`!
            hs64 = torch.zeros((64, 1536), dtype=torch.bfloat16)
            tids_padded = torch.full((96, 10), 15, dtype=torch.int32)
            tids_padded[:64] = torch.tensor([1, 3, 5, 7, 9, 1, 3, 5, 7, 9], dtype=torch.int32)
            fake_vllm_b12x._run_b12x_moe_plan(hidden_states=hs64, prepared=prep, topk_ids=tids_padded)
            self.assertEqual(int(zs_lib.zs_host_last_tiled_experts()), 5)
            _, snap64 = b12x_seen[-1]
            expected_5 = torch.stack([orig_w2_ref[e] for e in (1, 3, 5, 7, 9)], dim=0)
            self.assertTrue(torch.equal(snap64, expected_5))

            # Call with `M = 300 > 256` -> dispatches full `zs_tile` across all 16 experts:
            hs300 = torch.zeros((300, 1536), dtype=torch.bfloat16)
            tids300 = torch.zeros((300, 10), dtype=torch.int32)
            fake_vllm_b12x._run_b12x_moe_plan(hidden_states=hs300, prepared=prep, topk_ids=tids300)
            self.assertEqual(int(zs_lib.zs_host_last_tiled_experts()), e_hook)
        finally:
            zero_skip._INSTALLED = False
            torch.cuda.current_stream = orig_cur_stream  # type: ignore[assignment]
            torch.cuda.is_current_stream_capturing = orig_capturing  # type: ignore[assignment]
            if prev_zs_lib is None:
                os.environ.pop("VLLM_NEMOCHONK_ZERO_SKIP_LIB", None)
            else:
                os.environ["VLLM_NEMOCHONK_ZERO_SKIP_LIB"] = prev_zs_lib
            if prev_zs_rows is None:
                os.environ.pop("VLLM_NEMOCHONK_ZERO_SKIP_ROWS", None)
            else:
                os.environ["VLLM_NEMOCHONK_ZERO_SKIP_ROWS"] = prev_zs_rows
            for name, old_m in saved_sys.items():
                if old_m is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = old_m

    # -----------------------------------------------------------------------
    # STANDING INVARIANTS, ZERO-SPILL AUDIT, & `probe_sm121_wave6.py --self-test`
    # -----------------------------------------------------------------------
    def test_wave6_standing_invariants_static_zero_spill_audit_and_probe_selftest(
        self,
    ) -> None:
        # 1. Version `0.3.1` & cluster config standing invariants (`VLLM_HUMMING_BATCH_INVARIANT="1"`, `--limit-mm-per-prompt "{}"`):
        self.assertEqual(spark_nemochonk.__version__, "0.3.1")
        cluster_doc = json.loads((REPO_ROOT / "config" / "cluster.json").read_text(encoding="utf-8"))
        self.assertEqual(cluster_doc["container"]["image"], "spark-nemochonk:0.3.1")
        self.assertEqual(
            cluster_doc["container"]["expected_labels"]["local.spark-nemochonk.spark_nemochonk.version"],
            "0.3.1",
        )
        env = cluster_doc["environment"]
        self.assertEqual(env["VLLM_HUMMING_BATCH_INVARIANT"], "1")
        self.assertEqual(env["VLLM_NEMOCHONK_FUSED_LATENT_MOE_UP"], "1")
        self.assertEqual(env["VLLM_NEMOCHONK_SM121_INDEXER_PROLOGUE"], "1")
        self.assertEqual(env["VLLM_NEMOCHONK_SM121_INDEXER_TP_SHARD"], "1")
        self.assertEqual(env["VLLM_NEMOCHONK_ZERO_SKIP_ACTIVE_TILE_MAX_ROWS"], "256")
        serve_args = cluster_doc["serve_args"]
        self.assertEqual(serve_args[serve_args.index("--limit-mm-per-prompt") + 1], "{}")

        # 2. Upfront Christopher Owen attribution across modified/new files:
        for rel_path in (
            "packages/spark_nemochonk/spark_nemochonk/csrc/bf12_unpack_gemm.cu",
            "packages/spark_nemochonk/spark_nemochonk/csrc/sm121_dsa_common.cuh",
            "packages/spark_nemochonk/spark_nemochonk/csrc/sm121_dsa_indexer.cu",
            "packages/spark_nemochonk/spark_nemochonk/csrc/zero_skip.cu",
            "packages/spark_nemochonk/spark_nemochonk/sm121_dsa.py",
            "scripts/probe_sm121_wave6.py",
        ):
            txt = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
            self.assertIn("Christopher Owen", txt, f"Missing Christopher Owen attribution in {rel_path}")
            self.assertIn("christopherowen/spark-ds41f", txt, f"Missing spark-ds41f attribution in {rel_path}")

        # 3. Dockerfile includes `0.3.1`, `probe_sm121_wave1..wave6.py`, `ABI v4+` & `ABI v2+`:
        dockerfile = (REPO_ROOT / "docker" / "Dockerfile").read_text(encoding="utf-8")
        self.assertIn("ARG SPARK_NEMOCHONK_VERSION=0.3.1", dockerfile)
        self.assertIn("bf12ug.bf12ug_abi_version() == 6", dockerfile)
        self.assertIn("dsa.sm121_dsa_abi_version() == 2", dockerfile)
        self.assertIn("/workspace/probe_sm121_wave5.py", dockerfile)
        self.assertIn("/opt/spark-nemochonk/probe_sm121_wave5.py", dockerfile)
        self.assertIn("/workspace/probe_sm121_wave6.py", dockerfile)
        self.assertIn("/opt/spark-nemochonk/probe_sm121_wave6.py", dockerfile)

        # 4. Static SM121 `>= 64` regs/thread `__launch_bounds__` audit across all CUDA files:
        cuda_files = (
            "zero_skip.cu",
            "cert2_lmhead.cu",
            "l2_prefetch.cu",
            "fused_roce_wideresidual.cu",
            "sm121_dsa_common.cuh",
            "sm121_dsa_indexer.cu",
            "bf12_unpack_gemm.cu",
            "sm121_gdp.cu",
        )
        const_map: dict[str, int] = {}
        for fn in cuda_files:
            txt = (CSRC_DIR / fn).read_text(encoding="utf-8")
            for m_c in re.finditer(r"constexpr\s+int\s+([A-Za-z0-9_]+)\s*=\s*(\d+)\s*;", txt):
                const_map[m_c.group(1)] = int(m_c.group(2))
        lb_re = re.compile(r"__launch_bounds__\(\s*([A-Za-z0-9_]+)\s*(?:,\s*([A-Za-z0-9_]+))?\s*\)")
        for fn in cuda_files:
            txt = (CSRC_DIR / fn).read_text(encoding="utf-8")
            for m_lb in lb_re.finditer(txt):
                t_raw, b_raw = m_lb.group(1), m_lb.group(2)
                if t_raw in ("a", "T", "THREADS", "kThreadsPerCTA") and t_raw not in const_map:
                    continue
                threads = int(t_raw) if t_raw.isdigit() else const_map[t_raw]
                min_blocks = 1 if b_raw is None else (int(b_raw) if b_raw.isdigit() else const_map[b_raw])
                max_regs = 65536 // (threads * min_blocks)
                self.assertGreaterEqual(max_regs, 64, f"{fn} __launch_bounds__({threads}, {min_blocks}) < 64 regs")

        # 5. Execute `scripts/probe_sm121_wave6.py --self-test --json-out`:
        with tempfile.TemporaryDirectory(dir="/tmp") as td_s:
            json_out = Path(td_s) / "probe_wave6.json"
            proc = subprocess.run(
                [sys.executable, str(SCRIPTS_DIR / "probe_sm121_wave6.py"), "--self-test", "--json-out", str(json_out)],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertIn("self-test OK", proc.stdout)
            doc = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertTrue(doc["ok"])
            self.assertEqual(doc["version"], "0.3.1")
            self.assertTrue(doc["bf12_gemv_v4_fused_tile16_zero_ulp"])
            self.assertEqual(doc["bf12_gemv_exp_sector_reduction_pct"], 50.0)
            self.assertEqual(doc["bf12_gemv_dense_weight_bytes_per_elem"], 1.5)
            self.assertTrue(doc["sm121_indexer_tp_shard_zero_ulp_tp3_tp4"])
            self.assertTrue(doc["gdp_prefill_zero_copy_and_cached_scalars"])
            self.assertTrue(doc["zero_skip_active_tile_and_max_slots_2048"])


if __name__ == "__main__":
    unittest.main()
