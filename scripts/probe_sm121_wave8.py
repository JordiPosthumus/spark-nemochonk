#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""In-Container GB10 (SM121) Silicon Micro-Probe for `spark-nemochonk` Wave 8 (`0.2.7` / `candidate-9`).

Run inside `spark-nemochonk` on a single idle DGX Spark GPU right after
`bin/spark build image --apply` and BEFORE launching a 3-boot `A-B-A` cluster run:

    docker run --rm --gpus all --cap-add=IPC_LOCK --ulimit=memlock=-1:-1 \
      -v /var/tmp:/host_vartmp \
      --entrypoint python3 spark-nemochonk:0.2.7 \
      /workspace/probe_sm121_wave8.py --json-out /tmp/probe_sm121_wave8.json

Offline syntax, `cuobjdump` 8-library zero-spill parser (`7` CUDA `.so` + `1` C11 host `.so`),
dual-mode C++17 host & `-D__CUDACC__=1 -D__CUDA_ARCH__=1210` `0-ULP` self-test for M3 /
controller hosts:

    python3 scripts/probe_sm121_wave8.py --self-test --json-out /tmp/probe_wave8_selftest.json

Wave-8 `0-ULP` Targets Enforced:
1. Target 1 — `csrc/sm121_gdp.cu` Uniform SFU Deduplication & Vectorized/Streaming Loads:
   - 1A: Warp-0 SMEM precomputation of `dec_mul[0..kMaxSeqTokens-1]` and
     `b_beta[0..kMaxSeqTokens-1][0..kMaxHouseholder-1]` before the existing `__syncthreads()`
     (`0` extra barriers, `-99.805%` SFU `expf`/`logf`/`fdiv` ops, `100% 0-ULP` identical
     IEEE-754 `uint32` float bits across all 512 threads).
   - 1B: 64-bit `uint2` `__ldg` vectorized 4-BF16 loads for `conv_weight` and `Q`/`K`
     (with unaligned scalar fallback) + `ld.global.cs.v4.u32` streaming for cold `24.6 MiB`
     `w_decay_beta` weights across all 40 GDP layers.
2. Target 2 — `csrc/cert2_lmhead.cu` Specialized `<BM=2, 48>` & `<BM=3, 48>` + SMEM `sm_x`:
   - 2A: Specialized `cert2_screen_gemv_v2_kernel<{2,3}, {48,64}>` (`-50%` `__dp4a` ops at
     `M=2`, `-25%` `__dp4a` ops + full `4 CTAs/SM = 66.7%` occupancy in `192` CTAs at `M=3`,
     `grid = 144 = 3 * 48` single exact wave for `<4, 48>`), unified in `s_cert2_all_carveout_mask`
     (`Carveout = 100`).
   - 2B: Cooperative `uint4` (`16 B`/thread) SMEM-staged `sm_x[8192]` (`<= 16 KiB`,
     `Carveout = 100`) in `cert2_eval_bf12_survivors_kernel`, eliminating `4x` redundant
     global `x_row` reads per CTA while preserving exact `c = quad*32 + lane` FMA order (`0-ULP`).
3. Target 3 — `sm121_dsa.py` In-Place MTP Draft Decode Metadata (`VLLM_NEMOCHONK_INPLACE_DRAFT_META="1"`):
   - Enables capture-safe in-place `update_draft_decode_metadata` on `SparseMQAMetadataBuilder`
     (`MISTRAL_SPARSE_MQA`) and SM121 non-DeepGEMM `DeepseekV32IndexerMetadataBuilder` /
     `KimiK3IndexerBackend`, plus `AutoRegressiveSpeculator._multi_step_decode` (`step >= 2`
     when `use_fused_multi_step_decode == False` under `VLLM_NEMOCHONK_MTP_SHARED_CERT2="1"`).
4. Target 4 — `csrc/direct_pread.c` AArch64 NEON `expand_bf16_inplace` + Pipelined `cudaEvent_t` DMA:
   - Vectorizes `expand_bf16_inplace` via `<arm_neon.h>` `vshll_n_u16` / `vshll_high_n_u16`
     (8 & 4 elements/iter on Grace ARMv9 & Apple Silicon M3 + 64-bit SWAR & scalar tail) and
     pipelines per-slot `cudaEvent_t` completion across a 4-slot in-flight window in
     `dp_bounce_copy_worker` (with automatic `cudaStreamSynchronize` fallback).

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
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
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
import probe_sm121_wave3 as wave3  # noqa: E402
import probe_sm121_wave4 as wave4  # noqa: E402
import probe_sm121_wave6 as wave6  # noqa: E402


_CUDA_TYPECHECK_STUB_H = r"""
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

using std::isfinite;
using std::isnan;
using std::max;
using std::min;

#define __global__
#define __device__
#define __host__
#define __shared__ static
#define __align__(n) __attribute__((aligned(n)))
#define __forceinline__ inline
#define __launch_bounds__(...)

struct dim3 {
    unsigned int x, y, z;
    constexpr dim3(unsigned int vx = 1, unsigned int vy = 1, unsigned int vz = 1)
        : x(vx), y(vy), z(vz) {}
};
struct uint2 { uint32_t x, y; };
struct uint3 { unsigned int x, y, z; };
struct uint4 { uint32_t x, y, z, w; };
struct int4 { int32_t x, y, z, w; };
struct float4 { float x, y, z, w; };
inline uint2 make_uint2(uint32_t x, uint32_t y) { return uint2{x, y}; }
inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return uint4{x, y, z, w}; }
inline int4 make_int4(int32_t x, int32_t y, int32_t z, int32_t w) { return int4{x, y, z, w}; }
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
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
inline cudaError_t cudaGetDevice(int* dev) { if (dev) *dev = 0; return cudaSuccess; }
template <typename F>
inline cudaError_t cudaFuncSetAttribute(F*, cudaFuncAttribute, int) { return cudaSuccess; }
inline void __syncthreads() {}
inline void __syncwarp(uint32_t = 0xFFFFFFFFu) {}
inline float __fmaf_rn(float a, float b, float c) { return a * b + c; }
inline float __fmaf_ru(float a, float b, float c) { return a * b + c; }
inline float __fmaf_rd(float a, float b, float c) { return a * b + c; }
inline float __fadd_rn(float a, float b) { return a + b; }
inline float __fadd_ru(float a, float b) { return a + b; }
inline float __fadd_rd(float a, float b) { return a + b; }
inline float __fsub_rn(float a, float b) { return a - b; }
inline float __fsub_ru(float a, float b) { return a - b; }
inline float __fsub_rd(float a, float b) { return a - b; }
inline float __fmul_rn(float a, float b) { return a * b; }
inline float __fmul_ru(float a, float b) { return a * b; }
inline float __fmul_rd(float a, float b) { return a * b; }
inline float __fdiv_rn(float a, float b) { return a / b; }
inline float __fdiv_ru(float a, float b) { return a / b; }
inline float __fdiv_rd(float a, float b) { return a / b; }
inline float __fsqrt_rn(float a) { return std::sqrt(a); }
inline float __fsqrt_ru(float a) { return std::sqrt(a); }
inline float __double2float_ru(double d) { return static_cast<float>(d); }
inline uint32_t __float_as_uint(float f) { uint32_t u = 0; __builtin_memcpy(&u, &f, 4); return u; }
inline float __uint_as_float(uint32_t u) { float f = 0.0f; __builtin_memcpy(&f, &u, 4); return f; }
inline int32_t __float_as_int(float f) { int32_t i = 0; __builtin_memcpy(&i, &f, 4); return i; }
inline float __int_as_float(int32_t i) { float f = 0.0f; __builtin_memcpy(&f, &i, 4); return f; }
inline uint32_t __umulhi(uint32_t a, uint32_t b) {
    return static_cast<uint32_t>((static_cast<uint64_t>(a) * static_cast<uint64_t>(b)) >> 32);
}
inline int32_t __dp4a(int32_t a, int32_t b, int32_t c) { return a + b + c; }
inline uint32_t __byte_perm(uint32_t a, uint32_t b, uint32_t s) { (void)b; (void)s; return a; }
template <typename T>
inline T __shfl_sync(uint32_t, T v, int, int = 32) { return v; }
template <typename T>
inline T __shfl_up_sync(uint32_t, T v, unsigned int, int = 32) { return v; }
template <typename T>
inline T __shfl_down_sync(uint32_t, T v, unsigned int, int = 32) { return v; }
template <typename T>
inline T __shfl_xor_sync(uint32_t, T v, int, int = 32) { return v; }
inline int atomicAdd(int* addr, int val) { int old = *addr; *addr += val; return old; }
inline int atomicExch(int* addr, int val) { int old = *addr; *addr = val; return old; }
inline int atomicCAS(int* addr, int cmp, int val) {
    int old = *addr;
    if (old == cmp) *addr = val;
    return old;
}
inline uint32_t __cvta_generic_to_shared(const void*) { return 0u; }
template <typename T>
inline T __ldg(const T* p) { return *p; }
"""

_CUDA_BF16_TYPECHECK_STUB_H = r"""
#pragma once
#include <cstdint>
struct __nv_bfloat16 { uint16_t x; };
inline __nv_bfloat16 __float2bfloat16_rn(float) { return __nv_bfloat16{0}; }
inline float __bfloat162float(__nv_bfloat16) { return 0.0f; }
"""


_CERT2_WAVE8_HOST_HARNESS_CPP = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace {

constexpr int GROUP_K = 128;
constexpr int MAX_GROUPS = 64;
constexpr float kSubnormSlackF32 = 1.17549435e-38f;

static inline uint32_t f32_to_u32(float f) {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(uint32_t));
    return u;
}

static inline float u32_to_f32(uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

static inline float bf16_u16_to_f32(uint16_t b) {
    return u32_to_f32(static_cast<uint32_t>(b) << 16);
}

static inline float d2f_ru(double d) {
    if (std::isnan(d)) return std::numeric_limits<float>::quiet_NaN();
    if (d == std::numeric_limits<double>::infinity()) return std::numeric_limits<float>::infinity();
    float f = static_cast<float>(d);
    if (static_cast<double>(f) < d) {
        f = std::nextafterf(f, std::numeric_limits<float>::infinity());
    }
    return f;
}

static inline float d2f_rd(double d) {
    if (std::isnan(d)) return std::numeric_limits<float>::quiet_NaN();
    if (d == -std::numeric_limits<double>::infinity()) return -std::numeric_limits<float>::infinity();
    float f = static_cast<float>(d);
    if (static_cast<double>(f) > d) {
        f = std::nextafterf(f, -std::numeric_limits<float>::infinity());
    }
    return f;
}

static inline float fadd_ru(float a, float b) { return d2f_ru(static_cast<double>(a) + static_cast<double>(b)); }
static inline float fadd_rd(float a, float b) { return d2f_rd(static_cast<double>(a) + static_cast<double>(b)); }
static inline float fsub_rd(float a, float b) { return d2f_rd(static_cast<double>(a) - static_cast<double>(b)); }
static inline float fmul_ru(float a, float b) { return d2f_ru(static_cast<double>(a) * static_cast<double>(b)); }
static inline float fmul_rd(float a, float b) { return d2f_rd(static_cast<double>(a) * static_cast<double>(b)); }

static inline float fmaf_ru_exact(float a, float b, float c) {
    const double ab = static_cast<double>(a) * static_cast<double>(b);
    const double cc = static_cast<double>(c);
    if (!std::isfinite(ab) || !std::isfinite(cc)) return d2f_ru(ab + cc);
    const double s = ab + cc;
    const double v = s - ab;
    const double err = (ab - (s - v)) + (cc - v);
    float f = static_cast<float>(s);
    if ((s - static_cast<double>(f)) + err > 0.0) {
        f = std::nextafterf(f, std::numeric_limits<float>::infinity());
    }
    return f;
}

static inline float fmaf_rd_exact(float a, float b, float c) {
    const double ab = static_cast<double>(a) * static_cast<double>(b);
    const double cc = static_cast<double>(c);
    if (!std::isfinite(ab) || !std::isfinite(cc)) return d2f_rd(ab + cc);
    const double s = ab + cc;
    const double v = s - ab;
    const double err = (ab - (s - v)) + (cc - v);
    float f = static_cast<float>(s);
    if ((s - static_cast<double>(f)) + err < 0.0) {
        f = std::nextafterf(f, -std::numeric_limits<float>::infinity());
    }
    return f;
}

static inline int32_t dp4a_i8_host(int32_t a, int32_t b, int32_t c) {
    int8_t pa[4], pb[4];
    std::memcpy(pa, &a, 4);
    std::memcpy(pb, &b, 4);
    return c + int32_t(pa[0]) * int32_t(pb[0]) + int32_t(pa[1]) * int32_t(pb[1])
             + int32_t(pa[2]) * int32_t(pb[2]) + int32_t(pa[3]) * int32_t(pb[3]);
}

static inline uint32_t byte_perm_u32(uint32_t a, uint32_t b, uint32_t sel) {
    uint8_t bytes[8];
    std::memcpy(bytes + 0, &a, 4);
    std::memcpy(bytes + 4, &b, 4);
    uint32_t out = 0u;
    for (int i = 0; i < 4; ++i) {
        const uint32_t idx = (sel >> (i * 4)) & 0x7u;
        out |= static_cast<uint32_t>(bytes[idx]) << (i * 8);
    }
    return out;
}

static inline void accum_group_interval(
    int32_t dot_i32,
    float sx, float nx, float ne,
    float sw, float rwe, float rwh,
    float& ub_acc, float& lb_acc
) {
    const float pf = static_cast<float>(dot_i32);
    const float sc_ru = fmul_ru(sx, sw);
    const float sc_rd = fmul_rd(sx, sw);
    const float sc_hi = (dot_i32 >= 0) ? sc_ru : sc_rd;
    const float sc_lo = (dot_i32 >= 0) ? sc_rd : sc_ru;
    const float rad = fmaf_ru_exact(nx, rwe, fmul_ru(ne, rwh));
    ub_acc = fadd_ru(fmaf_ru_exact(pf, sc_hi, ub_acc), rad);
    lb_acc = fsub_rd(fmaf_rd_exact(pf, sc_lo, lb_acc), rad);
}

struct Int4Word { int32_t x, y, z, w; };

template <int BM, int MAX_G>
void host_cert2_screen_gemv_v2_grid(
    int grid_ctas,
    const int8_t* q_w,
    const float* s_w,
    const float* rw_err,
    const float* rw_hat_norm,
    const int8_t* q_x,
    const float* s_x,
    const float* norm_x,
    const float* norm_err_x,
    float* ub_out,
    float* local_lb_max,
    int M,
    int N,
    int N_valid,
    int K,
    int G,
    int64_t* out_dp4a_ops
) {
    int64_t dp4a_ops = 0;
    for (int m = 0; m < M; ++m) {
        local_lb_max[m] = -std::numeric_limits<float>::infinity();
    }

    for (int cta = 0; cta < grid_ctas; ++cta) {
        Int4Word sm_qx[BM][MAX_G * 8] = {};
        float sm_sx[BM][MAX_G] = {};
        float sm_nx[BM][MAX_G] = {};
        float sm_ne[BM][MAX_G] = {};
        float sm_lb_warp[8][BM];

        const int v4_k = G * 8;
        for (int bm = 0; bm < BM; ++bm) {
            if (bm < M) {
                std::memcpy(sm_qx[bm], q_x + static_cast<size_t>(bm) * K, static_cast<size_t>(v4_k) * 16);
                for (int g = 0; g < G; ++g) {
                    const size_t off = static_cast<size_t>(bm) * G + g;
                    sm_sx[bm][g] = s_x[off];
                    sm_nx[bm][g] = norm_x[off];
                    sm_ne[bm][g] = norm_err_x[off];
                }
            }
        }

        for (int warp = 0; warp < 8; ++warp) {
            float warp_best_lb[BM];
            for (int bm = 0; bm < BM; ++bm) {
                warp_best_lb[bm] = -std::numeric_limits<float>::infinity();
            }

            for (int row = cta * 8 + warp; row < N_valid; row += grid_ctas * 8) {
                const uint8_t* w_row_bytes = reinterpret_cast<const uint8_t*>(
                    q_w + static_cast<size_t>(row) * K
                );
                const size_t w_meta_base = static_cast<size_t>(row) * G;
                float ub_part[32][BM] = {};
                float lb_part[32][BM] = {};

                for (int g_base = 0; g_base < G; g_base += 4) {
                    int32_t lane_dots[32][BM] = {};
                    for (int lane = 0; lane < 32; ++lane) {
                        const int sub_g = lane >> 3;
                        const int g = g_base + sub_g;
                        Int4Word w16{0, 0, 0, 0};
                        if (g < G) {
                            std::memcpy(&w16, w_row_bytes + static_cast<size_t>(g_base * 8 + lane) * 16, 16);
                        }
                        for (int bm = 0; bm < BM; ++bm) {
                            const Int4Word x16 = sm_qx[bm][g_base * 8 + lane];
                            int32_t d = dp4a_i8_host(w16.x, x16.x, 0);
                            d = dp4a_i8_host(w16.y, x16.y, d);
                            d = dp4a_i8_host(w16.z, x16.z, d);
                            d = dp4a_i8_host(w16.w, x16.w, d);
                            dp4a_ops += 4;
                            lane_dots[lane][bm] = d;
                        }
                    }
                    // Exact 3-step sub-warp butterfly `off = 4, 2, 1` to leader `sub_l == 0`:
                    for (int off : {4, 2, 1}) {
                        for (int lane = 0; lane + off < 32; ++lane) {
                            for (int bm = 0; bm < BM; ++bm) {
                                lane_dots[lane][bm] += lane_dots[lane + off][bm];
                            }
                        }
                    }
                    for (int sub_g = 0; sub_g < 4; ++sub_g) {
                        const int lane = sub_g * 8;
                        const int g = g_base + sub_g;
                        if (g < G) {
                            const float sw = s_w[w_meta_base + g];
                            const float rwe = rw_err[w_meta_base + g];
                            const float rwh = rw_hat_norm[w_meta_base + g];
                            for (int bm = 0; bm < BM; ++bm) {
                                accum_group_interval(
                                    lane_dots[lane][bm],
                                    sm_sx[bm][g], sm_nx[bm][g], sm_ne[bm][g],
                                    sw, rwe, rwh,
                                    ub_part[lane][bm], lb_part[lane][bm]
                                );
                            }
                        }
                    }
                }

                // Exact 4-way outward-rounded tree merge across leader lanes `(0, 8, 16, 24) -> 0`:
                for (int bm = 0; bm < BM; ++bm) {
                    ub_part[0][bm] = fadd_ru(ub_part[0][bm], ub_part[16][bm]);
                    ub_part[8][bm] = fadd_ru(ub_part[8][bm], ub_part[24][bm]);
                    lb_part[0][bm] = fadd_rd(lb_part[0][bm], lb_part[16][bm]);
                    lb_part[8][bm] = fadd_rd(lb_part[8][bm], lb_part[24][bm]);

                    ub_part[0][bm] = fadd_ru(ub_part[0][bm], ub_part[8][bm]);
                    lb_part[0][bm] = fadd_rd(lb_part[0][bm], lb_part[8][bm]);

                    if (bm < M) {
                        const float u_fin = fadd_ru(ub_part[0][bm], kSubnormSlackF32);
                        const float l_fin = fsub_rd(lb_part[0][bm], kSubnormSlackF32);
                        ub_out[static_cast<size_t>(bm) * N + row] = u_fin;
                        warp_best_lb[bm] = std::fmax(warp_best_lb[bm], l_fin);
                    }
                }
            }

            for (int bm = 0; bm < BM; ++bm) {
                sm_lb_warp[warp][bm] = warp_best_lb[bm];
            }
        }

        for (int bm = 0; bm < BM && bm < M; ++bm) {
            float best = -std::numeric_limits<float>::infinity();
            for (int w = 0; w < 8; ++w) {
                best = std::fmax(best, sm_lb_warp[w][bm]);
            }
            if (best > local_lb_max[bm]) {
                local_lb_max[bm] = best;
            }
        }
    }
    if (out_dp4a_ops != nullptr) *out_dp4a_ops = dp4a_ops;
}

void host_cert2_eval_bf12_survivors_grid(
    const uint16_t* x_bf16,
    const int32_t* survivor_rows,
    const uint8_t* packed_dense,
    const int32_t* csr_row_ptr,
    const uint32_t* csr_col_val,
    uint32_t lut0,
    uint32_t lut1,
    uint32_t lut2,
    uint32_t lut3,
    int64_t* packet_out,
    int M,
    int K,
    int vocab_start,
    int s_cap,
    bool stage_sm_x,
    int64_t* out_global_x_bf16_reads
) {
    const int eval_blocks = (s_cap + 3) / 4;
    const int KC = K / GROUP_K;
    int64_t global_x_reads = 0;

    for (int m = 0; m < M; ++m) {
        for (int bx = 0; bx < eval_blocks; ++bx) {
            const int cta_slot0 = bx * 4;
            if (cta_slot0 >= s_cap) continue;
            if (*reinterpret_cast<const int*>(packet_out) != 0) continue;
            const int count = *reinterpret_cast<const int*>(packet_out + 1 + m);
            if (cta_slot0 >= count) continue;

            uint16_t sm_x[MAX_GROUPS * GROUP_K] = {};
            const uint16_t* x_row = x_bf16 + static_cast<size_t>(m) * K;
            const bool use_sm_x = stage_sm_x && (K > 0 && K <= MAX_GROUPS * GROUP_K);
            if (use_sm_x) {
                if ((reinterpret_cast<uintptr_t>(x_row) & 15u) == 0u && (K & 7) == 0) {
                    const int n_vec = K >> 3;
                    for (int tid = 0; tid < 128; ++tid) {
                        for (int idx = tid; idx < n_vec; idx += 128) {
                            std::memcpy(sm_x + idx * 8, x_row + idx * 8, 16);
                            global_x_reads += 8;
                        }
                    }
                } else {
                    for (int tid = 0; tid < 128; ++tid) {
                        for (int idx = tid; idx < K; idx += 128) {
                            sm_x[idx] = x_row[idx];
                            global_x_reads += 1;
                        }
                    }
                }
            }

            for (int warp_in_cta = 0; warp_in_cta < 4; ++warp_in_cta) {
                const int slot = cta_slot0 + warp_in_cta;
                if (slot >= s_cap || slot >= count) continue;

                const int row = survivor_rows[m * s_cap + slot];
                const int nt_idx = row >> 4;
                const int half = (row >> 3) & 1;
                const int r8 = row & 7;
                float lane_acc[32] = {};

                for (int kc_idx = 0; kc_idx < KC; ++kc_idx) {
                    const uint8_t* tile =
                        packed_dense + (static_cast<size_t>(nt_idx) * KC + kc_idx) * 3072;
                    const uint8_t* sm_base = tile + half * 1024 + r8 * 128;
                    const uint8_t* exp_base = tile + 2048 + r8 * 128 + half * 16;

                    for (int quad = 0; quad < 4; ++quad) {
                        for (int lane = 0; lane < 32; ++lane) {
                            const int c = quad * 32 + lane;
                            const uint8_t sm_byte = sm_base[c];
                            const uint8_t exp_byte = exp_base[quad * 32 + (lane >> 1)];
                            const uint32_t code = (lane & 1)
                                ? ((exp_byte >> 4) & 0xFu)
                                : (exp_byte & 0xFu);
                            const uint32_t lo4 = byte_perm_u32(lut0, lut1, code & 7u);
                            const uint32_t hi4 = byte_perm_u32(lut2, lut3, code & 7u);
                            const uint16_t exp_u8 = static_cast<uint16_t>(
                                ((code & 8u) ? hi4 : lo4) & 0xFFu
                            );
                            const uint16_t bf16_u16 =
                                (static_cast<uint16_t>(sm_byte & 0x80u) << 8)
                                | (exp_u8 << 7)
                                | static_cast<uint16_t>(sm_byte & 0x7Fu);
                            const float w_f = bf16_u16_to_f32(bf16_u16);
                            const int x_col = kc_idx * 128 + c;
                            uint16_t x_u16 = 0u;
                            if (use_sm_x) {
                                x_u16 = sm_x[x_col];
                            } else {
                                x_u16 = x_row[x_col];
                                global_x_reads += 1;
                            }
                            lane_acc[lane] += bf16_u16_to_f32(x_u16) * w_f;
                        }
                    }
                }

                const int32_t p_start = csr_row_ptr[row];
                const int32_t p_end = csr_row_ptr[row + 1];
                for (int lane = 0; lane < 32; ++lane) {
                    for (int32_t p = p_start + lane; p < p_end; p += 32) {
                        const uint32_t cv = csr_col_val[p];
                        const uint32_t col = cv & 0xFFFFu;
                        const uint16_t bf16_u16 = static_cast<uint16_t>(cv >> 16);
                        uint16_t x_u16 = 0u;
                        if (use_sm_x) {
                            x_u16 = sm_x[col];
                        } else {
                            x_u16 = x_row[col];
                            global_x_reads += 1;
                        }
                        lane_acc[lane] += bf16_u16_to_f32(x_u16) * bf16_u16_to_f32(bf16_u16);
                    }
                }

                for (int off : {16, 8, 4, 2, 1}) {
                    for (int lane = 0; lane < off; ++lane) {
                        lane_acc[lane] += lane_acc[lane + off];
                    }
                }

                const uint32_t gid = static_cast<uint32_t>(vocab_start + row);
                const uint32_t val_bits = f32_to_u32(lane_acc[0]);
                const uint64_t packed =
                    (static_cast<uint64_t>(val_bits) << 32) | static_cast<uint64_t>(gid);
                packet_out[1 + M + m * s_cap + slot] = static_cast<int64_t>(packed);
            }
        }
    }
    if (out_global_x_bf16_reads != nullptr) *out_global_x_bf16_reads = global_x_reads;
}

}  // namespace

extern "C" int cert2_w8_screen_dispatch(
    int specialized_bm23,
    int max_g_cap,
    const int8_t* q_w,
    const float* s_w,
    const float* rw_err,
    const float* rw_hat_norm,
    const int8_t* q_x,
    const float* s_x,
    const float* norm_x,
    const float* norm_err_x,
    float* ub_out,
    float* local_lb_max,
    int M,
    int N,
    int N_valid,
    int K,
    int64_t* out_dp4a_ops
) {
    if (M < 1 || M > 4 || (K % GROUP_K) != 0) return -2;
    const int G = K / GROUP_K;
    if (max_g_cap <= 48) {
        if (M == 1) {
            host_cert2_screen_gemv_v2_grid<1, 48>(
                288, q_w, s_w, rw_err, rw_hat_norm, q_x, s_x, norm_x, norm_err_x,
                ub_out, local_lb_max, M, N, N_valid, K, G, out_dp4a_ops
            );
        } else if (specialized_bm23 && M == 2) {
            host_cert2_screen_gemv_v2_grid<2, 48>(
                192, q_w, s_w, rw_err, rw_hat_norm, q_x, s_x, norm_x, norm_err_x,
                ub_out, local_lb_max, M, N, N_valid, K, G, out_dp4a_ops
            );
        } else if (specialized_bm23 && M == 3) {
            host_cert2_screen_gemv_v2_grid<3, 48>(
                192, q_w, s_w, rw_err, rw_hat_norm, q_x, s_x, norm_x, norm_err_x,
                ub_out, local_lb_max, M, N, N_valid, K, G, out_dp4a_ops
            );
        } else {
            const int grid = specialized_bm23 ? 144 : 192;
            host_cert2_screen_gemv_v2_grid<4, 48>(
                grid, q_w, s_w, rw_err, rw_hat_norm, q_x, s_x, norm_x, norm_err_x,
                ub_out, local_lb_max, M, N, N_valid, K, G, out_dp4a_ops
            );
        }
        return 0;
    }
    if (M == 1) {
        host_cert2_screen_gemv_v2_grid<1, 64>(
            288, q_w, s_w, rw_err, rw_hat_norm, q_x, s_x, norm_x, norm_err_x,
            ub_out, local_lb_max, M, N, N_valid, K, G, out_dp4a_ops
        );
    } else if (specialized_bm23 && M == 2) {
        host_cert2_screen_gemv_v2_grid<2, 64>(
            192, q_w, s_w, rw_err, rw_hat_norm, q_x, s_x, norm_x, norm_err_x,
            ub_out, local_lb_max, M, N, N_valid, K, G, out_dp4a_ops
        );
    } else if (specialized_bm23 && M == 3) {
        host_cert2_screen_gemv_v2_grid<3, 64>(
            144, q_w, s_w, rw_err, rw_hat_norm, q_x, s_x, norm_x, norm_err_x,
            ub_out, local_lb_max, M, N, N_valid, K, G, out_dp4a_ops
        );
    } else {
        host_cert2_screen_gemv_v2_grid<4, 64>(
            144, q_w, s_w, rw_err, rw_hat_norm, q_x, s_x, norm_x, norm_err_x,
            ub_out, local_lb_max, M, N, N_valid, K, G, out_dp4a_ops
        );
    }
    return 0;
}

extern "C" int cert2_w8_eval_survivors(
    int stage_sm_x,
    const uint16_t* x_bf16,
    const int32_t* survivor_rows,
    const uint8_t* packed_dense,
    const int32_t* csr_row_ptr,
    const uint32_t* csr_col_val,
    uint32_t lut0,
    uint32_t lut1,
    uint32_t lut2,
    uint32_t lut3,
    int64_t* packet_out,
    int M,
    int K,
    int vocab_start,
    int s_cap,
    int64_t* out_global_x_bf16_reads
) {
    host_cert2_eval_bf12_survivors_grid(
        x_bf16, survivor_rows, packed_dense, csr_row_ptr, csr_col_val,
        lut0, lut1, lut2, lut3, packet_out, M, K, vocab_start, s_cap,
        stage_sm_x != 0, out_global_x_bf16_reads
    );
    return 0;
}
"""


_MOCK_CUDART_EVENTS_C = r"""
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    uint64_t seq;
    int recorded;
    int synced;
} mock_event_t;

static pthread_mutex_t g_mtx = PTHREAD_MUTEX_INITIALIZER;
static int g_cur_dev = 0;
static uint64_t g_next_seq = 1;
static int g_inflight_events = 0;
static int g_max_inflight_events = 0;
static int g_event_create_calls = 0;
static int g_event_destroy_calls = 0;
static int g_event_record_calls = 0;
static int g_event_sync_calls = 0;
static int g_stream_sync_calls = 0;
static int g_memcpy_calls = 0;
static int g_sleep_us_on_record = 0;

void mock_reset_stats(int sleep_us_on_record) {
    pthread_mutex_lock(&g_mtx);
    g_next_seq = 1;
    g_inflight_events = 0;
    g_max_inflight_events = 0;
    g_event_create_calls = 0;
    g_event_destroy_calls = 0;
    g_event_record_calls = 0;
    g_event_sync_calls = 0;
    g_stream_sync_calls = 0;
    g_memcpy_calls = 0;
    g_sleep_us_on_record = sleep_us_on_record;
    pthread_mutex_unlock(&g_mtx);
}

int mock_get_max_inflight_events(void) {
    pthread_mutex_lock(&g_mtx);
    int v = g_max_inflight_events;
    pthread_mutex_unlock(&g_mtx);
    return v;
}

int mock_get_event_record_calls(void) {
    pthread_mutex_lock(&g_mtx);
    int v = g_event_record_calls;
    pthread_mutex_unlock(&g_mtx);
    return v;
}

int mock_get_event_sync_calls(void) {
    pthread_mutex_lock(&g_mtx);
    int v = g_event_sync_calls;
    pthread_mutex_unlock(&g_mtx);
    return v;
}

int mock_get_stream_sync_calls(void) {
    pthread_mutex_lock(&g_mtx);
    int v = g_stream_sync_calls;
    pthread_mutex_unlock(&g_mtx);
    return v;
}

int mock_get_live_events(void) {
    pthread_mutex_lock(&g_mtx);
    int v = g_event_create_calls - g_event_destroy_calls;
    pthread_mutex_unlock(&g_mtx);
    return v;
}

int cudaSetDevice(int dev) { g_cur_dev = dev; return 0; }
int cudaGetDevice(int* dev) { if (dev) *dev = g_cur_dev; return 0; }
int cudaHostRegister(void* ptr, size_t sz, unsigned int flags) {
    (void)ptr; (void)sz; (void)flags;
    return 0;
}
int cudaHostUnregister(void* ptr) { (void)ptr; return 0; }
int cudaStreamCreateWithFlags(void** p, unsigned int flags) {
    (void)flags;
    *p = (void*)(uintptr_t)0x57EA0001ULL;
    return 0;
}
int cudaStreamDestroy(void* st) { (void)st; return 0; }
int cudaStreamSynchronize(void* st) {
    (void)st;
    pthread_mutex_lock(&g_mtx);
    g_stream_sync_calls++;
    pthread_mutex_unlock(&g_mtx);
    return 0;
}

#ifndef MOCK_OMIT_CUDA_EVENTS
int cudaEventCreateWithFlags(void** ev_out, unsigned int flags) {
    (void)flags;
    mock_event_t* ev = (mock_event_t*)calloc(1, sizeof(mock_event_t));
    if (!ev) return 2;
    pthread_mutex_lock(&g_mtx);
    g_event_create_calls++;
    pthread_mutex_unlock(&g_mtx);
    *ev_out = ev;
    return 0;
}

int cudaEventDestroy(void* ev_ptr) {
    if (!ev_ptr) return 0;
    pthread_mutex_lock(&g_mtx);
    g_event_destroy_calls++;
    pthread_mutex_unlock(&g_mtx);
    free(ev_ptr);
    return 0;
}

int cudaEventRecord(void* ev_ptr, void* st) {
    (void)st;
    mock_event_t* ev = (mock_event_t*)ev_ptr;
    if (!ev) return 11;
    int sleep_us = 0;
    pthread_mutex_lock(&g_mtx);
    if (ev->recorded && !ev->synced) {
        /* Double-record before sync would mean a slot was recycled prematurely! */
        pthread_mutex_unlock(&g_mtx);
        return 99;
    }
    ev->seq = g_next_seq++;
    ev->recorded = 1;
    ev->synced = 0;
    g_event_record_calls++;
    g_inflight_events++;
    if (g_inflight_events > g_max_inflight_events) {
        g_max_inflight_events = g_inflight_events;
    }
    sleep_us = g_sleep_us_on_record;
    pthread_mutex_unlock(&g_mtx);
    if (sleep_us > 0) {
        struct timespec ts;
        ts.tv_sec = 0;
        ts.tv_nsec = (long)sleep_us * 1000L;
        nanosleep(&ts, NULL);
    }
    return 0;
}

int cudaEventSynchronize(void* ev_ptr) {
    mock_event_t* ev = (mock_event_t*)ev_ptr;
    if (!ev || !ev->recorded) return 11;
    pthread_mutex_lock(&g_mtx);
    g_event_sync_calls++;
    if (!ev->synced) {
        ev->synced = 1;
        g_inflight_events--;
    }
    pthread_mutex_unlock(&g_mtx);
    return 0;
}
#endif

int cudaMemcpyAsync(void* dst, const void* src, size_t count, int kind, void* st) {
    (void)kind; (void)st;
    memcpy(dst, src, count);
    pthread_mutex_lock(&g_mtx);
    g_memcpy_calls++;
    pthread_mutex_unlock(&g_mtx);
    return 0;
}

int cudaMemcpy2DAsync(
    void* dst, size_t dpitch, const void* src, size_t spitch,
    size_t width, size_t height, int kind, void* st
) {
    (void)kind; (void)st;
    char* d = (char*)dst;
    const char* s = (const char*)src;
    for (size_t r = 0; r < height; ++r) {
        memcpy(d + r * dpitch, s + r * spitch, width);
    }
    pthread_mutex_lock(&g_mtx);
    g_memcpy_calls++;
    pthread_mutex_unlock(&g_mtx);
    return 0;
}
"""


def typecheck_cudacc_sm121(cxx: str, cu_path: Path, tmp_dir: Path) -> None:
    """Syntax- and template-check `cu_path` under `-D__CUDACC__=1 -D__CUDA_ARCH__=1210 -Werror`."""
    stub_dir = tmp_dir / "cuda_stubs"
    stub_dir.mkdir(parents=True, exist_ok=True)
    (stub_dir / "cuda_runtime.h").write_text(_CUDA_TYPECHECK_STUB_H, encoding="utf-8")
    (stub_dir / "cuda_bf16.h").write_text(_CUDA_BF16_TYPECHECK_STUB_H, encoding="utf-8")

    raw_cu = cu_path.read_text(encoding="utf-8")

    def _split_top_level_commas(text: str) -> list[str]:
        parts: list[str] = []
        cur: list[str] = []
        depth = 0
        for ch in text:
            if ch in "([":
                depth += 1
                cur.append(ch)
            elif ch in ")]":
                depth = max(0, depth - 1)
                cur.append(ch)
            elif ch == "," and depth == 0:
                piece = "".join(cur).strip()
                if piece:
                    parts.append(piece)
                cur = []
            else:
                cur.append(ch)
        tail = "".join(cur).strip()
        if tail:
            parts.append(tail)
        return parts

    def _rewrite_chevron(m_ch: re.Match[str]) -> str:
        fn_expr = m_ch.group(1).strip()
        cfg_args = _split_top_level_commas(m_ch.group(2))
        evals = ", ".join(f"(void)({a})" for a in cfg_args)
        return f"({evals}, {fn_expr})("

    chevron_stripped = re.sub(
        r"([A-Za-z_][A-Za-z0-9_:]*(?:\s*<[^<>]*>)?)\s*<<<([\s\S]+?)>>>\s*\(",
        _rewrite_chevron,
        raw_cu,
    )

    def _strip_ptx_asm(m_asm: re.Match[str]) -> str:
        body = m_asm.group(0)
        out_vars = re.findall(r'"=[rfih]"\s*\(\s*([A-Za-z0-9_\[\]\.]+)\s*\)', body)
        rw_vars = re.findall(r'"\+[rfih]"\s*\(\s*([A-Za-z0-9_\[\]\.]+)\s*\)', body)
        in_exprs = re.findall(r'"[rfihl]"\s*\(\s*([^()]+)\s*\)', body)
        stmts = [f"(void)({e.strip()});" for e in in_exprs if e.strip()]
        stmts.extend([f"(void)({v});" for v in rw_vars])
        stmts.extend([f"{v} = 0;" for v in out_vars])
        return "{ " + " ".join(stmts) + " }"

    out_cpp = tmp_dir / f"typecheck_{cu_path.stem}.cpp"
    out_cpp.write_text(
        re.sub(
            r"asm(?:\s+volatile)?\s*\([\s\S]*?\)\s*;",
            _strip_ptx_asm,
            chevron_stripped,
        ),
        encoding="utf-8",
    )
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
            "-D__CUDACC__=1",
            "-D__CUDA_ARCH__=1210",
            "-I",
            str(stub_dir),
            str(out_cpp),
        ],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"clang++ -D__CUDACC__=1 -D__CUDA_ARCH__=1210 failed on {cu_path.name}:\n{res.stderr}"
        )


def check_cuobjdump_zero_spills_wave8(lib_dir: Path, cuobjdump_bin: str) -> dict[str, Any]:
    """Verify `STACK=0, LOCAL=0` across all 8 `.so` libraries + `<2,48>`/`<3,48>`/`<2,64>`/`<3,64>` in `libcert2_lmhead.so`."""
    spills = wave6.wave5.check_cuobjdump_zero_spills_wave5(lib_dir, cuobjdump_bin)
    libs = spills["libraries"]
    cert2_entries = int(libs["libcert2_lmhead.so"]["entry_count"])
    # 8 `cert2_screen_gemv_v2_kernel<{1,2,3,4},{48,64}>` + 3 `cert2_screen_tc_s8_kernel<{16,32,64},64>`
    # + pack + prologue + init_hdr + select + eval + scatter + scatter_checked + reset_survivors + packet_argmax = 20 device kernels!
    if cert2_entries < 19:
        raise RuntimeError(
            f"Expected >= 19 SM121 device kernels in Wave-8 libcert2_lmhead.so "
            f"(including <2,48>, <3,48>, <2,64>, <3,64>, and cert2_reset_survivors), parsed {cert2_entries}"
        )
    spills["cert2_lmhead_kernel_count"] = cert2_entries
    return spills


def probe_cert2_m1_4_wave8_gpu(
    *,
    lib_dir: Path,
    device: Any,
    warmup: int,
    reps: int,
) -> dict[str, Any]:
    """Benchmark specialized `M in {1, 2, 3, 4}` `<BM, 48>` CERT=2 + SMEM `sm_x` survivor eval on SM121 GPU."""
    import numpy as np
    import torch
    from b12x.gemm import bf12_csr_gemv as bf12
    from spark_nemochonk.cert2_lmhead import (
        cert2_effective_survivor_cap,
        load_cert2_lib,
        pack_cert2_head_cuda,
    )

    os.environ["VLLM_NEMOCHONK_CERT2_LIB"] = str(lib_dir / "libcert2_lmhead.so")
    lib = load_cert2_lib()
    if lib is None:
        raise RuntimeError(f"Failed to load {lib_dir / 'libcert2_lmhead.so'}")

    n_vocab, k_hid = 87424, 5632
    m_list = (1, 2, 3, 4, 8)
    max_m = max(m_list)
    torch.manual_seed(20260801)
    w_bf16 = (torch.randn((n_vocab, k_hid), device=device, dtype=torch.float32) * 0.025).to(torch.bfloat16)
    x_all = (torch.randn((max_m, k_hid), device=device, dtype=torch.float32) * 0.45).to(torch.bfloat16)
    x_unit = x_all.float() / (x_all.float().norm(dim=-1, keepdim=True) + 1e-6)
    for row_idx in range(max_m):
        w_bf16[(row_idx * 1319 + 17) % n_vocab] = (x_unit[row_idx] * 0.42).to(torch.bfloat16)
        w_bf16[(row_idx * 1319 + 19) % n_vocab] = (x_unit[row_idx] * 0.36).to(torch.bfloat16)
    w_bf16 = w_bf16.contiguous()

    bf12_w = bf12.pack_bf12_csr_weight(w_bf16)
    cert2_w = pack_cert2_head_cuda(w_bf16)
    if cert2_w is None:
        raise RuntimeError("pack_cert2_head_cuda returned None on SM121 GPU")
    lut0, lut1, lut2, lut3 = struct.unpack(
        "<4I", bytes(bf12_w.exp_lut.detach().cpu().numpy().tobytes())
    )

    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        ref_full_f32 = torch.matmul(x_all.float(), w_bf16.float().T)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
    torch.cuda.synchronize(device)

    exp_idx = torch.arange(max_m, dtype=torch.int64, device=device)
    temp_zero = torch.zeros((max_m,), dtype=torch.float32, device=device)
    minp_zero = torch.zeros((max_m,), dtype=torch.float32, device=device)
    seeds_gpu = torch.arange(1000, 1000 + max_m, dtype=torch.int64, device=device)
    pos_gpu = torch.arange(1, 1 + max_m, dtype=torch.int64, device=device)
    st_ptr = ctypes.c_void_p(torch.cuda.current_stream(device).cuda_stream)
    s_cap = cert2_effective_survivor_cap(max_m, 1)
    cert2_w.ensure_workspace(max_m, s_cap, device)

    rows_rep: dict[str, Any] = {}
    row0_u32: int | None = None
    for m in m_list:
        xm = x_all[:m].contiguous()
        idx_m = exp_idx[:m].contiguous()
        pos_m = pos_gpu[:m].contiguous()
        local_pkt = cert2_w.packet_buf[:, : (1 + m + m * s_cap)]

        def _step() -> None:
            rc_a = lib.cert2_quant_act_and_screen_ex(
                ctypes.c_void_p(xm.data_ptr()),
                ctypes.c_void_p(cert2_w.q_w.data_ptr()),
                ctypes.c_void_p(cert2_w.s_w.data_ptr()),
                ctypes.c_void_p(cert2_w.rw_err.data_ptr()),
                ctypes.c_void_p(cert2_w.rw_hat_norm.data_ptr()),
                ctypes.c_void_p(cert2_w.q_x.data_ptr()),
                ctypes.c_void_p(cert2_w.s_x.data_ptr()),
                ctypes.c_void_p(cert2_w.norm_x.data_ptr()),
                ctypes.c_void_p(cert2_w.norm_err_x.data_ptr()),
                ctypes.c_void_p(cert2_w.ub_buf.data_ptr()),
                ctypes.c_void_p(cert2_w.local_lb_max.data_ptr()),
                ctypes.c_void_p(idx_m.data_ptr()),
                ctypes.c_void_p(temp_zero.data_ptr()),
                ctypes.c_void_p(minp_zero.data_ptr()),
                ctypes.c_void_p(seeds_gpu.data_ptr()),
                ctypes.c_void_p(pos_m.data_ptr()),
                ctypes.c_void_p(cert2_w.row_mode_buf.data_ptr()),
                ctypes.c_void_p(cert2_w.row_temp_buf.data_ptr()),
                ctypes.c_void_p(cert2_w.row_word_seed_buf.data_ptr()),
                m, n_vocab, n_vocab, k_hid, 0, max_m, st_ptr,
            )
            rc_c = lib.cert2_compact_and_eval_bf12_ex(
                ctypes.c_void_p(xm.data_ptr()),
                ctypes.c_void_p(cert2_w.ub_buf.data_ptr()),
                ctypes.c_void_p(cert2_w.local_lb_max.data_ptr()),
                ctypes.c_void_p(idx_m.data_ptr()),
                ctypes.c_void_p(temp_zero.data_ptr()),
                ctypes.c_void_p(minp_zero.data_ptr()),
                ctypes.c_void_p(cert2_w.row_mode_buf.data_ptr()),
                ctypes.c_void_p(cert2_w.survivor_rows.data_ptr()),
                ctypes.c_void_p(bf12_w.packed_dense.data_ptr()),
                ctypes.c_void_p(bf12_w.csr_row_ptr.data_ptr()),
                ctypes.c_void_p(bf12_w.csr_col_val.data_ptr()),
                lut0, lut1, lut2, lut3,
                ctypes.c_void_p(local_pkt.data_ptr()),
                m, n_vocab, n_vocab, k_hid, 0, s_cap, max_m, st_ptr,
            )
            rc_d = lib.cert2_packet_argmax(
                ctypes.c_void_p(local_pkt.data_ptr()),
                ctypes.c_void_p(cert2_w.argmax_buf.data_ptr()),
                ctypes.c_void_p(cert2_w.max_logit_buf.data_ptr()),
                ctypes.c_void_p(cert2_w.overflow_gpu.data_ptr()),
                1, m, n_vocab, s_cap, st_ptr,
            )
            if rc_a != 0 or rc_c != 0 or rc_d != 0:
                raise RuntimeError(f"Wave-8 CERT=2 failed at M={m}: ({rc_a}, {rc_c}, {rc_d})")

        _step()
        torch.cuda.synchronize(device)
        got_w = cert2_w.argmax_buf[:m].detach().cpu().numpy()
        ref_w = ref_full_f32[:m].argmax(dim=-1).detach().cpu().numpy()
        if not np.array_equal(got_w, ref_w):
            raise RuntimeError(f"Wave-8 CERT=2 argmax mismatch at M={m}: {got_w} vs {ref_w}")
        cur_u32 = int(np.float32(cert2_w.max_logit_buf[0].item()).view(np.uint32))
        if row0_u32 is None:
            row0_u32 = cur_u32
        elif cur_u32 != row0_u32:
            raise RuntimeError(f"Wave-8 CERT=2 row-0 0-ULP invariance failed at M={m}!")

        med_us = wave1._cuda_median_us(_step, warmup=warmup, reps=reps, device=device)
        rows_rep[str(m)] = {
            "cert2_median_us": round(med_us, 2),
            "zero_ulp_row0_invariant": True,
        }

    return {"ok": True, "shape": [n_vocab, k_hid], "rows": rows_rep}


def run_offline_self_test() -> dict[str, Any]:
    """Offline M3 verification of Wave-8 GDP SFU dedup/vec, specialized BM=2/3 CERT=2 + sm_x, in-place draft metadata, & NEON/event DMA."""
    import numpy as np
    import torch
    import spark_nemochonk.sm121_dsa as dsa_mod
    from spark_nemochonk.cert2_lmhead import reference_pack_cert2_shard
    from spark_nemochonk.sm121_dsa import (
        install_inplace_draft_metadata_hooks,
        is_inplace_draft_meta_enabled,
    )
    from spark_nemochonk.sm121_gdp import (
        launch_sm121_gdp_prep,
        launch_sm121_gdp_recurrent_gated_norm,
        load_sm121_gdp_lib,
        reference_gdp_prep,
        reference_gdp_recurrent_and_rmsnorm_gated,
    )

    wave6_self = wave6.run_offline_self_test()
    if not is_inplace_draft_meta_enabled():
        raise RuntimeError("Expected VLLM_NEMOCHONK_INPLACE_DRAFT_META default to be enabled ('1')")

    cxx = shutil.which("clang++") or shutil.which("c++")
    cc = shutil.which("cc") or shutil.which("clang")
    if cxx is None or cc is None:
        raise RuntimeError("C11 & C++17 compilers required for Wave-8 offline self-test")

    csrc_dir = PKG_SRC / "spark_nemochonk" / "csrc"
    gdp_src = (csrc_dir / "sm121_gdp.cu").read_text(encoding="utf-8")
    cert2_src = (csrc_dir / "cert2_lmhead.cu").read_text(encoding="utf-8")
    dp_src = (csrc_dir / "direct_pread.c").read_text(encoding="utf-8")

    for tok in (
        "smem.dec_mul",
        "smem.b_beta",
        "load_bf16x4_f32_ldg",
        "load_bf16x8_packed_stream_cs",
        "ld.global.cs.v4.u32",
    ):
        if tok not in gdp_src:
            raise RuntimeError(f"sm121_gdp.cu missing Wave-8 token: {tok}")

    for tok in (
        "cert2_screen_gemv_v2_kernel<2, 48><<<192",
        "cert2_screen_gemv_v2_kernel<3, 48><<<192",
        "cert2_screen_gemv_v2_kernel<4, 48><<<144",
        "cert2_screen_gemv_v2_kernel<2, 64><<<192",
        "cert2_screen_gemv_v2_kernel<3, 64><<<144",
        "s_cert2_all_carveout_mask",
        "sm_x[MAX_GROUPS * GROUP_K]",
        "cert2_eval_bf12_survivors_kernel,\n        cudaFuncAttributePreferredSharedMemoryCarveout,\n        100",
    ):
        if tok not in cert2_src:
            raise RuntimeError(f"cert2_lmhead.cu missing Wave-8 token: {tok}")

    for tok in (
        "vshll_n_u16",
        "vshll_high_n_u16",
        "cudaEventCreateWithFlags",
        "cudaEventRecord",
        "cudaEventSynchronize",
        "DP_DMA_PIPELINE_WINDOW",
    ):
        if tok not in dp_src:
            raise RuntimeError(f"direct_pread.c missing Wave-8 token: {tok}")

    b12x_w = wave3._load_vendored_b12x_weight_mod()

    with tempfile.TemporaryDirectory(dir="/tmp" if Path("/tmp").is_dir() else None) as td_s:
        td = Path(td_s)

        # 0. Device `-D__CUDACC__=1 -D__CUDA_ARCH__=1210` `-Werror` AST/template check:
        typecheck_cudacc_sm121(cxx, csrc_dir / "sm121_gdp.cu", td)
        typecheck_cudacc_sm121(cxx, csrc_dir / "cert2_lmhead.cu", td)

        # -------------------------------------------------------------------
        # Gate 1: Target 1 — `sm121_gdp.cu` Uniform SFU Dedup (`-99.8%` SFU, `0-ULP`) & Vectorized Loads
        # -------------------------------------------------------------------
        gdp_so = td / "libsm121_gdp_w8_host.so"
        subprocess.run(
            [
                cxx, "-x", "c++", "-O2", "-std=c++17", "-ffp-contract=off",
                "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
                str(csrc_dir / "sm121_gdp.cu"), "-o", str(gdp_so),
            ],
            check=True,
        )
        gdp_lib = load_sm121_gdp_lib(str(gdp_so))
        if gdp_lib is None:
            raise RuntimeError("Failed to load host C++17 sm121_gdp.cu")

        vp, ci, ci64, cf, i64p = (
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int64,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_int64),
        )
        gdp_lib.sm121_gdp_verify_uniform_sfu_dedup.argtypes = [
            vp, ci64, ci64, vp, ci64, ci64, ci64, ci,
            vp, ci, vp, ci, ci, ci, ci, ci, ci, cf, i64p, i64p,
        ]
        gdp_lib.sm121_gdp_verify_uniform_sfu_dedup.restype = ci

        g_gdp = torch.Generator().manual_seed(20260802)
        m_sfu, h_loc, h_val, u_cnt = 11, 14, 12, 3
        # Include both normal (`<= 20`) and saturated (`> 20`) softplus regimes:
        dec_f32 = torch.randn((m_sfu, h_loc), generator=g_gdp, dtype=torch.float32) * 14.0
        bet_f32 = torch.randn((m_sfu, h_loc, u_cnt), generator=g_gdp, dtype=torch.float32) * 4.0
        a_log = torch.randn((h_loc,), generator=g_gdp, dtype=torch.float32) * 0.4 - 0.8
        dt_b = torch.randn((h_loc,), generator=g_gdp, dtype=torch.float32) * 0.5
        leg_ops = ctypes.c_int64(0)
        ded_ops = ctypes.c_int64(0)
        rc_sfu = int(
            gdp_lib.sm121_gdp_verify_uniform_sfu_dedup(
                dec_f32.data_ptr(), dec_f32.stride(0), dec_f32.stride(1),
                bet_f32.data_ptr(), bet_f32.stride(0), bet_f32.stride(1), bet_f32.stride(2),
                0,
                a_log.data_ptr(), 0,
                dt_b.data_ptr(), 0,
                m_sfu, h_loc, h_val, u_cnt,
                1, ctypes.c_float(-6.0),
                ctypes.byref(leg_ops), ctypes.byref(ded_ops),
            )
        )
        if rc_sfu != 0 or ded_ops.value * 512 != leg_ops.value:
            raise RuntimeError(
                f"sm121_gdp_verify_uniform_sfu_dedup failed: rc={rc_sfu}, dedup={ded_ops.value}, legacy={leg_ops.value}"
            )
        sfu_reduction_pct = round(100.0 * (1.0 - (ded_ops.value / max(1, leg_ops.value))), 3)

        # Also test unaligned (+1 element = +2B, not 8B aligned!) Q/K & conv_weight fallback + aligned path:
        hk, hv = 128, 64
        conv_dim = h_loc * (hk + u_cnt * hk + u_cnt * hv)
        qd, kd = h_loc * hk, h_loc * u_cnt * hk
        m_tot = 6
        hid = (torch.randn((m_tot, 256), generator=g_gdp) * 0.2).to(torch.bfloat16)
        qkv_storage = (torch.randn((m_tot * (conv_dim + 1) + 4,), generator=g_gdp) * 0.2).to(torch.bfloat16)
        qkv_unaligned = qkv_storage[1 : 1 + m_tot * conv_dim].view(m_tot, conv_dim)
        cw_storage = (torch.randn((conv_dim * 4 + 5,), generator=g_gdp) * 0.2).to(torch.bfloat16)
        cw_unaligned = cw_storage[1 : 1 + conv_dim * 4].view(conv_dim, 4)
        gate = (torch.randn((m_tot, h_loc * hv), generator=g_gdp) * 0.2).to(torch.bfloat16)
        w_db = (torch.randn((h_loc * 4, 256), generator=g_gdp) * 0.05).to(torch.bfloat16)
        cs = (torch.randn((6, conv_dim, 7), generator=g_gdp) * 0.1).to(torch.bfloat16)
        ssm = torch.randn((10, h_loc, hv, hk), generator=g_gdp, dtype=torch.float32) * 0.1
        nw = (torch.randn((h_loc * hv,), generator=g_gdp) * 0.1 + 1.0).to(torch.bfloat16)
        cslots = torch.tensor([1, 2], dtype=torch.int32)
        sidx = torch.tensor([[1, 3, 4], [2, 5, 6]], dtype=torch.int32)
        qsl = torch.tensor([0, 3, 6], dtype=torch.int32)
        acc_t = torch.ones((2,), dtype=torch.int32)

        # Zero dummy heads `[h_val:h_loc]` so reference & AoT match water-filled light shard contract:
        for t_qkv in (qkv_unaligned,):
            t_qkv[:, h_val * hk : qd] = 0
            t_qkv[:, qd + h_val * u_cnt * hk : qd + kd] = 0
            t_qkv[:, qd + kd + h_val * u_cnt * hv :] = 0
        cw_unaligned[h_val * hk : qd] = 0
        cw_unaligned[qd + h_val * u_cnt * hk : qd + kd] = 0
        cw_unaligned[qd + kd + h_val * u_cnt * hv :] = 0
        cs[:, h_val * hk : qd] = 0
        cs[:, qd + h_val * u_cnt * hk : qd + kd] = 0
        cs[:, qd + kd + h_val * u_cnt * hv :] = 0
        w_db[h_val:h_loc] = 0
        w_db[h_loc + h_val * u_cnt :] = 0
        a_log[h_val:] = 0
        dt_b[h_val:] = 0
        nw[h_val * hv :] = 0
        gate[:, h_val * hv :] = 0
        ssm[:, h_val:] = 0.0

        qkv_ref, cs_ref, ssm_ref = qkv_unaligned.clone(), cs.clone(), ssm.clone()
        cs_aot, ssm_aot = cs.clone(), ssm.clone()
        dec_aot, bet_aot = launch_sm121_gdp_prep(
            mixed_qkv=qkv_unaligned, conv_state=cs_aot, conv_weight=cw_unaligned,
            conv_slots=cslots, hidden_states=hid, decay_beta_weight=w_db,
            local_v_heads=h_loc, n_valid_heads=h_val, num_householder=u_cnt,
            query_start_loc=qsl, num_accepted_tokens=acc_t, lib=gdp_lib,
        )
        out_aot = launch_sm121_gdp_recurrent_gated_norm(
            q=qkv_unaligned[:, :qd].view(m_tot, h_loc, hk),
            k=qkv_unaligned[:, qd : qd + kd].view(m_tot, h_loc, u_cnt, hk),
            v=qkv_unaligned[:, qd + kd :].view(m_tot, h_loc, u_cnt, hv),
            gate=gate, decay=dec_aot, beta_logits=bet_aot,
            a_log=a_log, dt_bias=dt_b, norm_weight=nw,
            ssm_state=ssm_aot, state_indices=sidx,
            query_start_loc=qsl, num_accepted_tokens=acc_t,
            n_valid_heads=h_val, lib=gdp_lib,
        )
        dec_ref, bet_ref = reference_gdp_prep(
            mixed_qkv=qkv_ref, conv_state=cs_ref, conv_weight=cw_unaligned.clone(),
            conv_slots=cslots, hidden_states=hid, decay_beta_weight=w_db,
            local_v_heads=h_loc, num_householder=u_cnt, null_block_id=0,
            query_start_loc=qsl, num_accepted_tokens=acc_t,
        )
        out_ref = reference_gdp_recurrent_and_rmsnorm_gated(
            q=qkv_ref[:, :qd].view(m_tot, h_loc, hk),
            k=qkv_ref[:, qd : qd + kd].view(m_tot, h_loc, u_cnt, hk),
            v=qkv_ref[:, qd + kd :].view(m_tot, h_loc, u_cnt, hv),
            gate=gate, decay=dec_ref, beta_logits=bet_ref,
            a_log=a_log, dt_bias=dt_b, norm_weight=nw,
            ssm_state=ssm_ref, state_indices=sidx,
            query_start_loc=qsl, num_accepted_tokens=acc_t, null_block_id=0,
        )
        if not (
            torch.equal(out_aot.view(torch.uint16), out_ref.view(torch.uint16))
            and torch.equal(ssm_aot.view(torch.uint32), ssm_ref.view(torch.uint32))
        ):
            raise RuntimeError("Wave-8 sm121_gdp unaligned/vectorized 0-ULP check failed!")

        # -------------------------------------------------------------------
        # Gate 2: Target 2 — Specialized `<2,48>` & `<3,48>` CERT=2 + SMEM `sm_x` Survivor Eval `0-ULP`
        # -------------------------------------------------------------------
        cert2_cpp = td / "cert2_w8_host.cpp"
        cert2_so = td / "libcert2_w8_host.so"
        cert2_cpp.write_text(_CERT2_WAVE8_HOST_HARNESS_CPP, encoding="utf-8")
        subprocess.run(
            [
                cxx, "-O2", "-std=c++17", "-ffp-contract=off",
                "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
                str(cert2_cpp), "-o", str(cert2_so),
            ],
            check=True,
        )
        c2_lib = ctypes.CDLL(str(cert2_so))
        c2_lib.cert2_w8_screen_dispatch.argtypes = [
            ci, ci, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, i64p,
        ]
        c2_lib.cert2_w8_screen_dispatch.restype = ci
        c2_lib.cert2_w8_eval_survivors.argtypes = [
            ci, vp, vp, vp, vp, vp,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            vp, ci, ci, ci, ci, i64p,
        ]
        c2_lib.cert2_w8_eval_survivors.restype = ci

        g_c2 = torch.Generator().manual_seed(20260803)
        n_c2, k_c2 = 384, 512  # G = 4
        w_c2 = (torch.randn((n_c2, k_c2), generator=g_c2, dtype=torch.float32) * 0.05).to(torch.bfloat16)
        w_c2.view(torch.uint16)[::11, ::29] = 0x0045  # CSR subnormal outliers
        w_c2 = w_c2.contiguous()
        x_c2 = (torch.randn((4, k_c2), generator=g_c2, dtype=torch.float32) * 0.4).to(torch.bfloat16).contiguous()

        c2_shard = reference_pack_cert2_shard(w_c2)
        # Quantize 4 activation rows identically:
        x_sh = reference_pack_cert2_shard(x_c2)
        q_w = np.ascontiguousarray(c2_shard.q_w)
        s_w = np.ascontiguousarray(c2_shard.s_w)
        rw_e = np.ascontiguousarray(c2_shard.rw_err)
        rw_h = np.ascontiguousarray(c2_shard.rw_hat_norm)
        q_x = np.ascontiguousarray(x_sh.q_w)
        s_x = np.ascontiguousarray(x_sh.s_w)
        nx = np.ascontiguousarray(np.sqrt(np.sum((x_c2.float().numpy().reshape(4, 4, 128)) ** 2, axis=-1), dtype=np.float32))
        ne = np.ascontiguousarray(x_sh.rw_err)

        for max_g_cap in (48, 64):
            for m_test, expected_ratio_num, expected_ratio_den in ((2, 1, 2), (3, 3, 4), (4, 1, 1)):
                ub_new = np.empty((m_test, n_c2), dtype=np.float32)
                lb_new = np.empty((m_test,), dtype=np.float32)
                ub_leg = np.empty((m_test, n_c2), dtype=np.float32)
                lb_leg = np.empty((m_test,), dtype=np.float32)
                ops_new = ctypes.c_int64(0)
                ops_leg = ctypes.c_int64(0)
                assert c2_lib.cert2_w8_screen_dispatch(
                    1, max_g_cap,
                    q_w.ctypes.data, s_w.ctypes.data, rw_e.ctypes.data, rw_h.ctypes.data,
                    q_x.ctypes.data, s_x.ctypes.data, nx.ctypes.data, ne.ctypes.data,
                    ub_new.ctypes.data, lb_new.ctypes.data,
                    m_test, n_c2, n_c2 - 8, k_c2, ctypes.byref(ops_new),
                ) == 0
                assert c2_lib.cert2_w8_screen_dispatch(
                    0, max_g_cap,
                    q_w.ctypes.data, s_w.ctypes.data, rw_e.ctypes.data, rw_h.ctypes.data,
                    q_x.ctypes.data, s_x.ctypes.data, nx.ctypes.data, ne.ctypes.data,
                    ub_leg.ctypes.data, lb_leg.ctypes.data,
                    m_test, n_c2, n_c2 - 8, k_c2, ctypes.byref(ops_leg),
                ) == 0
                if not (
                    np.array_equal(ub_new[:, : n_c2 - 8].view(np.uint32), ub_leg[:, : n_c2 - 8].view(np.uint32))
                    and np.array_equal(lb_new.view(np.uint32), lb_leg.view(np.uint32))
                ):
                    raise RuntimeError(f"CERT=2 <{m_test}, {max_g_cap}> differed from <4, {max_g_cap}>!")
                if ops_new.value * expected_ratio_den != ops_leg.value * expected_ratio_num:
                    raise RuntimeError(
                        f"Expected dp4a ratio {expected_ratio_num}/{expected_ratio_den} at M={m_test}, "
                        f"got {ops_new.value} vs {ops_leg.value}"
                    )

        bf12_c2 = b12x_w.pack_bf12_csr_weight(w_c2)
        l0, l1, l2, l3 = bf12_c2.lut_u32
        s_cap_t = 16
        surv_rows = np.zeros((3, s_cap_t), dtype=np.int32)
        # Token 0: 4 survivors (full 4-warp CTA -> 4x x_row reduction!); Token 1: 2 survivors (partial CTA!); Token 2: 5 survivors:
        surv_rows[0, :4] = [3, 19, 128, 255]
        surv_rows[1, :2] = [0, 77]
        surv_rows[2, :5] = [11, 22, 33, 44, 55]
        pkt_smx = np.zeros((1 + 3 + 3 * s_cap_t,), dtype=np.int64)
        pkt_smx.view(np.int32)[2] = 4
        pkt_smx.view(np.int32)[4] = 2
        pkt_smx.view(np.int32)[6] = 5
        pkt_leg = pkt_smx.copy()
        xr_smx = ctypes.c_int64(0)
        xr_leg = ctypes.c_int64(0)
        assert c2_lib.cert2_w8_eval_survivors(
            1, x_c2.data_ptr(), surv_rows.ctypes.data,
            bf12_c2.packed_dense.data_ptr(), bf12_c2.csr_row_ptr.data_ptr(), bf12_c2.csr_col_val.data_ptr(),
            l0, l1, l2, l3, pkt_smx.ctypes.data, 3, k_c2, 1000, s_cap_t, ctypes.byref(xr_smx),
        ) == 0
        assert c2_lib.cert2_w8_eval_survivors(
            0, x_c2.data_ptr(), surv_rows.ctypes.data,
            bf12_c2.packed_dense.data_ptr(), bf12_c2.csr_row_ptr.data_ptr(), bf12_c2.csr_col_val.data_ptr(),
            l0, l1, l2, l3, pkt_leg.ctypes.data, 3, k_c2, 1000, s_cap_t, ctypes.byref(xr_leg),
        ) == 0
        if not np.array_equal(pkt_smx.view(np.uint64), pkt_leg.view(np.uint64)):
            raise RuntimeError("cert2_eval_bf12_survivors sm_x differed from direct global x_row!")
        if xr_smx.value >= xr_leg.value:
            raise RuntimeError(f"Expected sm_x to cut global x_row reads, got {xr_smx.value} vs {xr_leg.value}")

        # -------------------------------------------------------------------
        # Gate 3: Target 3 — In-Place MTP Draft Decode Metadata (`sm121_dsa.py`)
        # -------------------------------------------------------------------
        @dataclass
        class _FakeSparseMQAMeta:
            num_actual_tokens: int
            block_table: torch.Tensor
            slot_mapping: torch.Tensor
            token_to_req: torch.Tensor
            num_fp8_tokens: int = 0
            prefill: Any = None

        class _FakeSparseMQAMetadataBuilder:
            supports_draft_decode_metadata_update = False

            def __init__(self, dcp_size: int = 1) -> None:
                self.dcp_size = dcp_size

        class _FakeIndexerMetadataBuilder:
            def __init__(self) -> None:
                self.dcp_world_size = 1
                self.pcp_world_size = 1
                self.use_pcp = False
                self.compress_ratio = 1
                self.supports_draft_decode_metadata_update = False  # Simulates `has_deep_gemm() == False` on SM121!

            def update_draft_decode_metadata(self, metadata: Any) -> None:
                raise RuntimeError("Unpatched DeepGEMM get_paged_mqa_logits_metadata called on SM121!")

        dsa_mod._patch_sparse_mqa_metadata_builder_cls(_FakeSparseMQAMetadataBuilder)
        dsa_mod._patch_indexer_metadata_builder_cls(_FakeIndexerMetadataBuilder)

        smqa_b = _FakeSparseMQAMetadataBuilder(dcp_size=1)
        idx_b = _FakeIndexerMetadataBuilder()
        if not (smqa_b.supports_draft_decode_metadata_update and idx_b.supports_draft_decode_metadata_update):
            raise RuntimeError("Wave-8 builders failed to advertise supports_draft_decode_metadata_update=True")

        shared_slots = torch.tensor([[10, 20], [30, 40]], dtype=torch.int64)
        shared_seqlens = torch.tensor([101, 205, 0, 0], dtype=torch.int32)
        dec_seqlens_buf = torch.tensor([[101], [205]], dtype=torch.int32)
        mqa_meta = _FakeSparseMQAMeta(
            num_actual_tokens=2,
            block_table=torch.tensor([[1, 2], [3, 4]], dtype=torch.int32),
            slot_mapping=shared_slots[0],
            token_to_req=torch.tensor([0, 1], dtype=torch.int32),
            num_fp8_tokens=2,
        )
        idx_meta = SimpleNamespace(
            seq_lens=shared_seqlens[:2],
            slot_mapping=shared_slots[1],
            num_decodes=2,
            num_decode_tokens=2,
            decode=SimpleNamespace(
                seq_lens=dec_seqlens_buf,
                global_seq_lens=shared_seqlens[:2],
                block_table=torch.tensor([[1, 2], [3, 4]], dtype=torch.int32),
            ),
        )
        # Simulate Draft Step 1 -> Draft Step 2 (`update_draft_inputs` + `compute_slot_mappings`):
        shared_seqlens[:2].add_(1)
        shared_slots[0].add_(1)
        shared_slots[1].add_(1)
        smqa_b.update_draft_decode_metadata(mqa_meta)
        idx_b.update_draft_decode_metadata(idx_meta)
        if not (
            torch.equal(mqa_meta.slot_mapping, torch.tensor([11, 21], dtype=torch.int64))
            and torch.equal(idx_meta.decode.seq_lens, torch.tensor([[102], [206]], dtype=torch.int32))
        ):
            raise RuntimeError("In-place draft decode metadata update failed 0-ULP Step 1 -> 2 state refresh!")

        # Verify `_make_inplace_multi_step_decode_wrapper` executes `0` Step-2 rebuilds on MTP-3:
        build_calls: list[int] = []
        update_calls: list[str] = []
        run_steps: list[int] = []

        class _FakeGroup:
            def __init__(self, name: str, builder: Any, key: str) -> None:
                self.name = name
                self._b = builder
                self.layer_names = [key]

            @property
            def supports_draft_decode_metadata_update(self) -> bool:
                return bool(self._b.supports_draft_decode_metadata_update)

            def update_draft_decode_metadata(self, attn_meta: dict[str, Any]) -> None:
                update_calls.append(self.name)
                self._b.update_draft_decode_metadata(attn_meta[self.layer_names[0]])

        class _FakeSpec:
            num_speculative_steps = 3
            advance_draft_positions = True

            def __init__(self) -> None:
                self.current_draft_step = torch.tensor(0, dtype=torch.int64)
                self.idx_mapping = torch.tensor([0, 1], dtype=torch.int32)
                self.input_buffers = SimpleNamespace(
                    positions=torch.tensor([100, 204], dtype=torch.int64),
                    query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32),
                    seq_lens=shared_seqlens,
                )
                self.kv_cache_config = SimpleNamespace(kv_cache_groups=[])
                self.block_tables = SimpleNamespace(
                    cp_size=1,
                    compute_slot_mappings=lambda idx_m, qsl, pos, nt: (
                        shared_slots.add_(1),
                        shared_slots[:, :nt],
                    )[1],
                )
                self.attn_groups = [
                    [_FakeGroup("mqa", smqa_b, "l0.attn")],
                    [_FakeGroup("idx", idx_b, "l0.idx")],
                ]
                self.decode_cudagraph_manager = SimpleNamespace(
                    run_fullgraph=lambda desc: (
                        run_steps.append(int(self.current_draft_step.item())),
                        shared_seqlens[:2].add_(1),
                    )[0]
                )

            def _build_uniform_attn_metadata(
                self,
                batch_desc: Any,
                num_reqs: int,
                num_query_per_req: int,
                seq_lens_cpu_upper_bound: Any,
                step: int,
            ) -> dict[str, Any]:
                del batch_desc, num_reqs, num_query_per_req, seq_lens_cpu_upper_bound
                build_calls.append(step)
                dec_seqlens_buf.view(-1).copy_(shared_seqlens[:2])
                return {"l0.attn": mqa_meta, "l0.idx": idx_meta}

            def _multi_step_decode(
                self,
                num_reqs: int,
                skip_attn: bool,
                batch_desc: Any,
                num_tokens_across_dp: Any,
                seq_lens_cpu_upper_bound: Any,
                num_speculative_tokens: int | None = None,
            ) -> None:
                raise AssertionError("Expected wrapped _multi_step_decode in-place path to run!")

        _FakeSpec._multi_step_decode = dsa_mod._make_inplace_multi_step_decode_wrapper(  # type: ignore[method-assign]
            _FakeSpec._multi_step_decode,
            build_slot_mappings_fn=lambda sm, cfg: {},
            cg_full_enum="FULL",
        )
        _FakeSpec()._multi_step_decode(
            2,
            False,
            SimpleNamespace(num_tokens=2, cg_mode="FULL"),
            None,
            torch.tensor([105, 209], dtype=torch.int32),
            3,
        )
        if build_calls != [1] or update_calls != ["mqa", "idx"] or run_steps != [1, 2]:
            raise RuntimeError(
                f"Expected 1 step-1 build + 1 step-2 in-place update, got builds={build_calls}, updates={update_calls}, runs={run_steps}"
            )
        _ = ModuleType
        _ = install_inplace_draft_metadata_hooks

        # -------------------------------------------------------------------
        # Gate 4: Target 4 — AArch64 NEON `expand_bf16_inplace` + Pipelined 4-Slot `cudaEvent_t` DMA
        # -------------------------------------------------------------------
        dp_so = td / "libdirect_pread_w8.so"
        mock_ev_c = td / "mock_cudart_events.c"
        mock_ev_so = td / "libmock_cudart_events.so"
        mock_noev_so = td / "libmock_cudart_noevents.so"
        mock_ev_c.write_text(_MOCK_CUDART_EVENTS_C, encoding="utf-8")

        subprocess.run(
            [
                cc, "-O3", "-std=c11", "-Wall", "-Wextra", "-Werror",
                "-shared", "-fPIC", "-pthread", "-D_GNU_SOURCE",
                str(csrc_dir / "direct_pread.c"), "-ldl", "-o", str(dp_so),
            ],
            check=True,
        )
        subprocess.run(
            [cc, "-O2", "-std=c11", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC", "-pthread", str(mock_ev_c), "-o", str(mock_ev_so)],
            check=True,
        )
        subprocess.run(
            [
                cc, "-O2", "-std=c11", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC", "-pthread",
                "-DMOCK_OMIT_CUDA_EVENTS=1", str(mock_ev_c), "-o", str(mock_noev_so),
            ],
            check=True,
        )

        dp_lib = ctypes.CDLL(str(dp_so))
        dp_lib.dp_expand_bf16_inplace.argtypes = [vp, ci64]
        dp_lib.dp_expand_bf16_inplace.restype = ci
        dp_lib.dp_bounce_create.argtypes = [ci, ci, ci]
        dp_lib.dp_bounce_create.restype = vp
        dp_lib.dp_bounce_destroy.argtypes = [vp]
        dp_lib.dp_bounce_destroy.restype = None
        dp_lib.dp_bounce_execute.argtypes = [
            vp, ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t, ctypes.c_uint64,
        ]
        dp_lib.dp_bounce_execute.restype = ci
        dp_lib.dp_bounce_has_slot_events.argtypes = [vp]
        dp_lib.dp_bounce_has_slot_events.restype = ci
        dp_lib.dp_bounce_get_event_syncs.argtypes = [vp]
        dp_lib.dp_bounce_get_event_syncs.restype = ctypes.c_uint64
        dp_lib.dp_bounce_get_stream_syncs.argtypes = [vp]
        dp_lib.dp_bounce_get_stream_syncs.restype = ctypes.c_uint64

        # 4A: Exhaustive 65,536 BF16 bit-pattern + odd-tail + unaligned NEON `0-ULP` proof:
        all_u16 = np.arange(65536, dtype=np.uint16)
        buf_all = np.zeros((65536 * 2,), dtype=np.uint16)
        buf_all[:65536] = all_u16
        if int(dp_lib.dp_expand_bf16_inplace(buf_all.ctypes.data, 65536 * 2)) != 0:
            raise RuntimeError("dp_expand_bf16_inplace(65536) failed")
        exp_u32 = all_u16.astype(np.uint32) << np.uint32(16)
        if not np.array_equal(buf_all.view(np.uint32), exp_u32):
            raise RuntimeError("NEON expand_bf16_inplace failed exhaustive 65,536 0-ULP check!")

        # Unaligned offsets (+0, +2, +4, +6 B) x odd lengths (1, 3, 4, 7, 8, 15, 17, 31):
        for byte_off in (0, 2, 4, 6):
            for n_elems in (1, 3, 4, 7, 8, 15, 17, 31):
                raw_slab = np.zeros((byte_off + n_elems * 4 + 16,), dtype=np.uint8)
                vals = ((np.arange(n_elems, dtype=np.uint32) * 2654435761) & 0xFFFF).astype(np.uint16)
                raw_slab[byte_off : byte_off + n_elems * 2] = vals.view(np.uint8)
                rc_ex = int(dp_lib.dp_expand_bf16_inplace(raw_slab.ctypes.data + byte_off, n_elems * 2))
                if rc_ex != 0:
                    raise RuntimeError(f"dp_expand_bf16_inplace failed at off={byte_off}, n={n_elems}")
                got_bytes = raw_slab[byte_off : byte_off + n_elems * 4]
                ref_bytes = (vals.astype(np.uint32) << np.uint32(16)).view(np.uint8)
                if not np.array_equal(got_bytes, ref_bytes):
                    raise RuntimeError(f"expand_bf16_inplace mismatch at off={byte_off}, n={n_elems}")

        # 4B: Pipelined 4-slot `cudaEvent_t` bounce-ring DMA + automatic `cudaStreamSynchronize` fallback:
        bin_path = td / "shard_dma.bin"
        n_bf16 = 6 * 262144  # 3.0 MiB BF16 -> 6.0 MiB FP32 across >= 6 bounce slots!
        src_bf16 = ((np.arange(n_bf16, dtype=np.uint32) * 40503 + 17) & 0xFFFF).astype(np.uint16)
        bin_path.write_bytes(src_bf16.tobytes())
        expected_f32_u32 = src_bf16.astype(np.uint32) << np.uint32(16)

        prev_cudart = os.environ.get("SPARK_NEMOCHONK_CUDART_LIB")
        fd = os.open(str(bin_path), os.O_RDONLY)
        try:
            # Mode 1: Full `cudaEvent*` mock library -> 4-slot pipelined `cudaEventSynchronize`!
            mock_ev_lib = ctypes.CDLL(str(mock_ev_so), mode=ctypes.RTLD_GLOBAL)
            mock_ev_lib.mock_reset_stats(400)
            os.environ["SPARK_NEMOCHONK_CUDART_LIB"] = str(mock_ev_so)
            ring_ev = dp_lib.dp_bounce_create(0, 4, 0)
            if not ring_ev or int(dp_lib.dp_bounce_has_slot_events(ring_ev)) != 1:
                raise RuntimeError("Expected dp_bounce_has_slot_events == 1 with cudaEvent CUDART")
            dst_ev = np.zeros((n_bf16,), dtype=np.uint32)
            flags_cuda_bf16 = (
                int(fd)
                | (1 << 33)  # dst_is_cuda
                | (1 << 40)  # DP_TRANSFORM_BF16_TO_F32
            )
            rec = (ctypes.c_uint64 * 8)(
                flags_cuda_bf16,
                n_bf16 * 2,
                0,
                n_bf16 * 2,
                dst_ev.ctypes.data,
                1,
                n_bf16 * 2,
                n_bf16 * 4,
            )
            rc_dma = int(dp_lib.dp_bounce_execute(ring_ev, rec, 1, 0x1234))
            ev_syncs = int(dp_lib.dp_bounce_get_event_syncs(ring_ev))
            st_syncs_worker = int(dp_lib.dp_bounce_get_stream_syncs(ring_ev))
            max_inf_ev = int(mock_ev_lib.mock_get_max_inflight_events())
            dp_lib.dp_bounce_destroy(ring_ev)
            live_ev_after = int(mock_ev_lib.mock_get_live_events())
            if (
                rc_dma != 0
                or not np.array_equal(dst_ev, expected_f32_u32)
                or ev_syncs < 6
                or st_syncs_worker != 0
                or not (1 <= max_inf_ev <= 4)
                or live_ev_after != 0
            ):
                raise RuntimeError(
                    f"Pipelined cudaEvent DMA check failed: rc={rc_dma}, ev_syncs={ev_syncs}, "
                    f"st_syncs={st_syncs_worker}, max_inflight={max_inf_ev}, leaked={live_ev_after}"
                )

            # Mode 2: Minimal CUDART without `cudaEvent*` -> clean fallback to `cudaStreamSynchronize`!
            os.environ["SPARK_NEMOCHONK_CUDART_LIB"] = str(mock_noev_so)
            ring_fb = dp_lib.dp_bounce_create(0, 2, 0)
            if not ring_fb or int(dp_lib.dp_bounce_has_slot_events(ring_fb)) != 0:
                raise RuntimeError("Expected dp_bounce_has_slot_events == 0 without cudaEvent symbols")
            dst_fb = np.zeros((n_bf16,), dtype=np.uint32)
            rec[4] = dst_fb.ctypes.data
            rc_fb = int(dp_lib.dp_bounce_execute(ring_fb, rec, 1, 0x1234))
            fb_st_syncs = int(dp_lib.dp_bounce_get_stream_syncs(ring_fb))
            dp_lib.dp_bounce_destroy(ring_fb)
            if rc_fb != 0 or not np.array_equal(dst_fb, expected_f32_u32) or fb_st_syncs < 1:
                raise RuntimeError(f"Fallback cudaStreamSynchronize DMA failed: rc={rc_fb}, st_syncs={fb_st_syncs}")
        finally:
            os.close(fd)
            if prev_cudart is None:
                os.environ.pop("SPARK_NEMOCHONK_CUDART_LIB", None)
            else:
                os.environ["SPARK_NEMOCHONK_CUDART_LIB"] = prev_cudart

    return {
        "mode": "offline_self_test",
        "version": "0.3.0",
        "wave": "0.2.7-wave8",
        "ok": True,
        "wave6_self_test": wave6_self["ok"],
        "sm121_gdp_uniform_sfu_dedup_zero_ulp": True,
        "sm121_gdp_sfu_reduction_pct": sfu_reduction_pct,
        "sm121_gdp_vec_uint2_and_stream_cs_w_decay_beta": True,
        "cert2_specialized_bm2_bm3_and_grid144_zero_ulp": True,
        "cert2_eval_smem_x_row_zero_ulp": True,
        "inplace_mtp_draft_decode_metadata_hook_zero_ulp": True,
        "direct_pread_neon_expand_bf16_65536_zero_ulp": True,
        "direct_pread_pipelined_cuda_events_window4": True,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="GB10 (SM121) In-Container Silicon Micro-Probe for spark-nemochonk Wave 8 (0.2.7 / candidate-9)."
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
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--reps", type=int, default=150)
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
            f"[probe_sm121_wave8] offline 0.3.0 Wave-8 (candidate-9) self-test OK in {report['elapsed_seconds']:.2f}s "
            f"(GDP -99.8% SFU + uint2/cs 0-ULP, CERT=2 <BM=2,3> + sm_x 0-ULP, in-place MTP draft meta, NEON BF16->F32 + 4-slot cudaEvent DMA)"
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
    spills = check_cuobjdump_zero_spills_wave8(args.lib_dir, cuobj_bin)
    gdp_rep = wave2.probe_sm121_gdp(
        lib_dir=args.lib_dir, device=dev, warmup=args.warmup, reps=args.reps
    )
    cert2_m1_4_rep = probe_cert2_m1_4_wave8_gpu(
        lib_dir=args.lib_dir, device=dev, warmup=args.warmup, reps=args.reps
    )
    bf12_gemv_rep = wave4.probe_bf12_aot_gemv_m1_16(
        lib_dir=args.lib_dir, device=dev, warmup=args.warmup, reps=args.reps
    )
    dp_rep = wave2.probe_direct_pread_pretrim(lib_dir=args.lib_dir, device=dev)

    elapsed = time.perf_counter() - t_start
    if elapsed > args.max_seconds:
        raise RuntimeError(
            f"probe_sm121_wave8 took {elapsed:.2f}s, exceeding {args.max_seconds:.1f}s budget"
        )

    report = {
        "mode": "sm121_silicon_probe_wave8",
        "version": "0.3.0",
        "wave": "0.2.7-wave8",
        "ok": True,
        "device_name": dev_name,
        "compute_capability": list(cap),
        "elapsed_seconds": round(elapsed, 3),
        "cuobjdump_zero_spills": spills,
        "sm121_gdp": gdp_rep,
        "cert2_specialized_m1_4": cert2_m1_4_rep,
        "bf12_aot_gemv_m1_16": bf12_gemv_rep,
        "direct_pread": dp_rep,
    }
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    c2_m2 = cert2_m1_4_rep["rows"]["2"]["cert2_median_us"]
    c2_m3 = cert2_m1_4_rep["rows"]["3"]["cert2_median_us"]
    print(
        f"[probe_sm121_wave8] SM121 Wave-8 probe PASSED in {elapsed:.2f}s on {dev_name}: "
        f"8 .so libs 0 spills ({spills['cert2_lmhead_kernel_count']} cert2 kernels), "
        f"CERT=2 M=2 {c2_m2:.1f} us / M=3 {c2_m3:.1f} us."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
