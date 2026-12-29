# SPDX-License-Identifier: Apache-2.0
"""Offline M3 `0-ULP` C++17 & Pytest Verification Suite for `candidate-4`:
SM121 Multi-Row / Tensor-Core `CERT=2` (`M = 1..64` + Coupled Gumbel-Max) & Earned MTP `DraftDepth`.

Attribution & Lineage:
- Verifies ports/adaptations of **Christopher Owen's** `M = 1..64` `CERT=2` vocabulary
  screening, Philox4x32-10 Coupled Gumbel-Max, scheduler-picked `DraftDepth`, and
  stop-drafts-at-end (`christopherowen/spark-ds41f`: `vocab.py` @ `408d19a23`,
  `32151eb3c`, `03e2d903d`, `aec4f0959`; `scheduler/draft_depth.py` @ `8166a0688`,
  `5fa4f4fe6`, `77a49416f`; `08090aa25`).

Proves offline on macOS / ARM64 (`clang++ -O2 -std=c++17`):
1. SM121 `m16n8k32.row.col.s32.s8.s8.s32` Tensor-Core INT8 (`5 <= M <= 64`:
   `<BM=16, BN=128>`, `<BM=32, BN=64>`, `<BM=64, BN=64>`, `BK=128`) & persistent SIMT
   `128-bit int4` (`M <= 4`) IEEE-754 outward-rounded screening across
   `M in {1, 4, 5, 12, 16, 24, 48, 64}` (plus full `M = 1..64` sweep) on uneven
   `TP=3` (`87,424` rows/rank, `262,144` valid + `128` Rank-2 pad rows) and even
   `TP=4` (`65,536` rows/rank, `262,144` valid):
   - Zero shared-memory bank conflicts (`32` distinct banks across all `32` warp lanes);
   - Zero false negatives (`100%` true top / `min_p` / Coupled Gumbel-Max survivor inclusion);
   - `0-ULP` bitwise `uint32` logit and `argmax` equivalence + deterministic rank-symmetric
     overflow fallback + SparkNet one-shot RDMA packet sizing compliance.
2. Earned MTP `DraftDepth` (`short = 2 -> most = 3` after `2` consecutive full-block
   acceptances, immediate `3 -> 2` demotion on partial rejection or `> 2` concurrent
   requests, sync & 2-step-in-flight `AsyncScheduler` hooks, CUDA-graph `decode_max_reqs`
   registration) and EOS early sequential MTP draft stop (`0-ULP` rejection-sampling
   target distribution invariance).
"""

from __future__ import annotations

from collections import deque
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
from types import SimpleNamespace
import unittest

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
PKG_SRC = REPO_ROOT / "packages" / "spark_nemochonk"
if str(PKG_SRC) not in sys.path:
    sys.path.insert(0, str(PKG_SRC))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from scripts import recipe  # noqa: E402
from spark_nemochonk.cert2_lmhead import (  # noqa: E402
    _ACTIVE_CERT2_CTX,
    cert2_effective_survivor_cap,
    cert2_max_rows,
    install_cert2_logits_processor_hook,
    install_cert2_runner_sample_hook,
    install_mtp_shared_cert2_hook,
    reference_coupled_gumbel_screen_and_gather_tp,
    reference_pack_cert2_shard,
    reference_philox_gumbel_noise,
    reference_philox_randint32_vec,
    reference_philox_randint64,
    reference_screen_and_gather_tp,
)
from spark_nemochonk.draft_depth import (  # noqa: E402
    DraftDepth,
    decode_rows,
    earned_draft_long,
    earned_draft_max_reqs,
    earned_draft_short,
    earned_draft_streak,
    fill_skipped_eos_draft_columns,
    install_earned_draft_depth_hooks,
    is_earned_draft_depth_enabled,
    is_eos_draft_stop_enabled,
    run_sequential_draft_steps_with_eos_stop,
    short_block,
)


_CAND4_HOST_HARNESS_CPP = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

namespace {

constexpr int GROUP_K = 128;
constexpr float kSubnormSlackF32 = 1.17549435e-38f;  // 2^-126 (FLT_MIN)

static inline uint32_t f32_to_u32(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(uint32_t));
    return u;
}

static inline float u32_to_f32(uint32_t u) {
    float f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

static inline float bf16_u16_to_f32(uint16_t b) {
    return u32_to_f32(static_cast<uint32_t>(b) << 16);
}

// Bit-exact IEEE-754 directed rounding (`_ru` toward +inf, `_rd` toward -inf)
// computed via exact binary64 / Knuth TwoSum so compiler `-O2` optimizations
// never reorder or ignore FPU rounding-mode state.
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
static inline float fsub_ru(float a, float b) { return d2f_ru(static_cast<double>(a) - static_cast<double>(b)); }
static inline float fsub_rd(float a, float b) { return d2f_rd(static_cast<double>(a) - static_cast<double>(b)); }
static inline float fmul_ru(float a, float b) { return d2f_ru(static_cast<double>(a) * static_cast<double>(b)); }
static inline float fmul_rd(float a, float b) { return d2f_rd(static_cast<double>(a) * static_cast<double>(b)); }
static inline float fdiv_ru(float a, float b) { return d2f_ru(static_cast<double>(a) / static_cast<double>(b)); }
static inline float fdiv_rd(float a, float b) { return d2f_rd(static_cast<double>(a) / static_cast<double>(b)); }
static inline float fsqrt_ru(float a) { return d2f_ru(std::sqrt(static_cast<double>(a))); }

// Exact IEEE-754 single-rounding `fmaf_ru` / `fmaf_rd`:
// `double(a) * double(b)` has <= 48 significand bits (100% exact in binary64),
// and Knuth TwoSum recovers the exact residual `err` of `ab + double(c)`.
static inline float fmaf_ru_exact(float a, float b, float c) {
    const double ab = static_cast<double>(a) * static_cast<double>(b);
    const double cc = static_cast<double>(c);
    if (!std::isfinite(ab) || !std::isfinite(cc)) {
        return d2f_ru(ab + cc);
    }
    const double s = ab + cc;
    const double v = s - ab;
    const double err = (ab - (s - v)) + (cc - v);
    float f = static_cast<float>(s);
    const double diff = (s - static_cast<double>(f)) + err;
    if (diff > 0.0) {
        f = std::nextafterf(f, std::numeric_limits<float>::infinity());
    }
    return f;
}

static inline float fmaf_rd_exact(float a, float b, float c) {
    const double ab = static_cast<double>(a) * static_cast<double>(b);
    const double cc = static_cast<double>(c);
    if (!std::isfinite(ab) || !std::isfinite(cc)) {
        return d2f_rd(ab + cc);
    }
    const double s = ab + cc;
    const double v = s - ab;
    const double err = (ab - (s - v)) + (cc - v);
    float f = static_cast<float>(s);
    const double diff = (s - static_cast<double>(f)) + err;
    if (diff < 0.0) {
        f = std::nextafterf(f, -std::numeric_limits<float>::infinity());
    }
    return f;
}

static inline float trunc16_ru(float s) {
    constexpr uint32_t kMinScaleBits = 0x04800000u;  // exact 2^-118
    if (!(s > 0.0f)) {
        return u32_to_f32(kMinScaleBits);
    }
    uint32_t u = f32_to_u32(s);
    if ((u & 0xFFu) != 0u) {
        u = (u + 0xFFu) & 0xFFFFFF00u;
    }
    if (u < kMinScaleBits) {
        u = kMinScaleBits;
    }
    return u32_to_f32(u);
}

static inline int8_t quant_i8_rn(float val, float scale) {
    float qf = std::nearbyintf(val / scale);
    int qi = static_cast<int>(qf);
    if (qi > 127) qi = 127;
    if (qi < -127) qi = -127;
    return static_cast<int8_t>(qi);
}

static inline int32_t dp4a_u32_s8(uint32_t a, uint32_t b, int32_t c) {
    int8_t pa[4], pb[4];
    std::memcpy(pa, &a, 4);
    std::memcpy(pb, &b, 4);
    return c + int32_t(pa[0]) * int32_t(pb[0])
             + int32_t(pa[1]) * int32_t(pb[1])
             + int32_t(pa[2]) * int32_t(pb[2])
             + int32_t(pa[3]) * int32_t(pb[3]);
}

static inline uint32_t umulhi_u32(uint32_t a, uint32_t b) {
    return static_cast<uint32_t>((static_cast<uint64_t>(a) * static_cast<uint64_t>(b)) >> 32);
}

static inline uint32_t philox4x32_10(
    uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3, uint32_t k0, uint32_t k1
) {
    for (int r = 0; r < 10; ++r) {
        const uint32_t a = c0;
        const uint32_t b = c2;
        c0 = umulhi_u32(0xCD9E8D57u, b) ^ c1 ^ k0;
        c2 = umulhi_u32(0xD2511F53u, a) ^ c3 ^ k1;
        c1 = 0xCD9E8D57u * b;
        c3 = 0xD2511F53u * a;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    return c0;
}

static inline uint32_t randint64_philox(int64_t seed, int64_t offset) {
    const uint64_t key = static_cast<uint64_t>(seed);
    const uint64_t off = static_cast<uint64_t>(offset);
    return philox4x32_10(
        static_cast<uint32_t>(off),
        static_cast<uint32_t>(off >> 32),
        0u,
        0u,
        static_cast<uint32_t>(key),
        static_cast<uint32_t>(key >> 32)
    );
}

static inline uint32_t randint32_philox(uint32_t word_seed, int32_t col) {
    return philox4x32_10(static_cast<uint32_t>(col), 0u, 0u, 0u, word_seed, 0u);
}

static inline float gumbel_noise_f32(uint32_t word) {
    const int32_t sw = static_cast<int32_t>(word);
    const int32_t x = (sw < 0) ? (-sw - 1) : sw;
    const float scale = u32_to_f32(0x2FFFFFFFu);  // 4.6566127342e-10f
    const float u = std::fmax(static_cast<float>(x) * scale, scale);
    return static_cast<float>(-std::log(-std::log1p(-static_cast<double>(u))));
}

static inline float coupled_gumbel_hi(float u_fin, float T, float g_noise) {
    if (!std::isfinite(u_fin) || !std::isfinite(g_noise) || !(T > 0.0f)) {
        return std::numeric_limits<float>::infinity();
    }
    constexpr float kEps16 = 16.0f * 1.1920928955078125e-7f;
    constexpr float kPadFloor = 1.0e-5f;
    const float q_div = fdiv_ru(u_fin, T);
    const float pad_q = fmaf_ru_exact(kEps16, std::fmax(std::fabs(u_fin), std::fabs(q_div)), kPadFloor);
    const float q_hi = fadd_ru(q_div, pad_q);
    const float pad_g = fmaf_ru_exact(kEps16, std::fabs(g_noise), kPadFloor);
    return fadd_ru(fadd_ru(q_hi, g_noise), pad_g);
}

static inline float coupled_gumbel_lo(float l_fin, float T, float g_noise) {
    if (!std::isfinite(l_fin) || !std::isfinite(g_noise) || !(T > 0.0f)) {
        return -std::numeric_limits<float>::infinity();
    }
    constexpr float kEps16 = 16.0f * 1.1920928955078125e-7f;
    constexpr float kPadFloor = 1.0e-5f;
    const float q_div = fdiv_rd(l_fin, T);
    const float pad_q = fmaf_ru_exact(kEps16, std::fmax(std::fabs(l_fin), std::fabs(q_div)), kPadFloor);
    const float q_lo = fsub_rd(q_div, pad_q);
    const float pad_g = fmaf_ru_exact(kEps16, std::fabs(g_noise), kPadFloor);
    return fsub_rd(fadd_rd(q_lo, g_noise), pad_g);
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

// Exact 32-lane warp emulator for `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`
static inline void warp_mma_m16n8k32_s8(
    int32_t d[32][4],
    const uint32_t a_reg[32][4],
    const uint32_t b_reg[32][2]
) {
    for (int lane = 0; lane < 32; ++lane) {
        const int q = lane >> 2;
        const int c = lane & 3;
        int32_t d0 = d[lane][0];
        int32_t d1 = d[lane][1];
        int32_t d2 = d[lane][2];
        int32_t d3 = d[lane][3];
        for (int t = 0; t < 4; ++t) {
            const int src_a = (q << 2) + t;
            const int src_b0 = ((2 * c) << 2) + t;
            const int src_b1 = ((2 * c + 1) << 2) + t;
            d0 = dp4a_u32_s8(a_reg[src_a][2], b_reg[src_b0][1], dp4a_u32_s8(a_reg[src_a][0], b_reg[src_b0][0], d0));
            d1 = dp4a_u32_s8(a_reg[src_a][2], b_reg[src_b1][1], dp4a_u32_s8(a_reg[src_a][0], b_reg[src_b1][0], d1));
            d2 = dp4a_u32_s8(a_reg[src_a][3], b_reg[src_b0][1], dp4a_u32_s8(a_reg[src_a][1], b_reg[src_b0][0], d2));
            d3 = dp4a_u32_s8(a_reg[src_a][3], b_reg[src_b1][1], dp4a_u32_s8(a_reg[src_a][1], b_reg[src_b1][0], d3));
        }
        d[lane][0] = d0;
        d[lane][1] = d1;
        d[lane][2] = d2;
        d[lane][3] = d3;
    }
}

template <int BM, int BN>
void run_tc_s8_cta(
    int block_x,
    int block_y,
    const int8_t* q_w,
    const float* s_w,
    const float* rw_err,
    const float* rw_hat_norm,
    const int8_t* q_x,
    const float* s_x,
    const float* norm_x,
    const float* norm_err_x,
    const int32_t* row_mode_in,
    const float* row_temp_in,
    const uint32_t* row_wseed_in,
    float* ub_out,
    float* cta_lb_out,  // [BM]
    int M,
    int N,
    int N_valid,
    int K,
    int G,
    int vocab_start
) {
    constexpr int kWarps = 8;
    constexpr int kWarpsM = BM / 16;
    constexpr int kWarpsN = kWarps / kWarpsM;
    constexpr int kWarpN = BN / kWarpsN;
    constexpr int kMmaN = kWarpN / 8;
    constexpr int kStrideU32 = 36;

    const int n0 = block_x * BN;
    const int m0 = block_y * BM;
    for (int bm = 0; bm < BM; ++bm) {
        cta_lb_out[bm] = -std::numeric_limits<float>::infinity();
    }
    if (n0 >= N_valid || m0 >= M) return;

    uint32_t sm_qx[2][BM][kStrideU32];
    uint32_t sm_qw[2][BN][kStrideU32];
    float sm_xmeta[2][3][BM];
    float sm_wmeta[2][3][BN];

    auto load_stage = [&](int stage, int g) {
        for (int bm = 0; bm < BM; ++bm) {
            std::memset(sm_qx[stage][bm], 0, sizeof(sm_qx[stage][bm]));
            const int gm = m0 + bm;
            if (gm < M) {
                std::memcpy(sm_qx[stage][bm], q_x + static_cast<size_t>(gm) * K + g * GROUP_K, GROUP_K);
                const size_t x_off = static_cast<size_t>(gm) * G + g;
                sm_xmeta[stage][0][bm] = s_x[x_off];
                sm_xmeta[stage][1][bm] = norm_x[x_off];
                sm_xmeta[stage][2][bm] = norm_err_x[x_off];
            } else {
                sm_xmeta[stage][0][bm] = 0.0f;
                sm_xmeta[stage][1][bm] = 0.0f;
                sm_xmeta[stage][2][bm] = 0.0f;
            }
        }
        for (int bn = 0; bn < BN; ++bn) {
            std::memset(sm_qw[stage][bn], 0, sizeof(sm_qw[stage][bn]));
            const int gn = n0 + bn;
            if (gn < N_valid) {
                std::memcpy(sm_qw[stage][bn], q_w + static_cast<size_t>(gn) * K + g * GROUP_K, GROUP_K);
                const size_t w_off = static_cast<size_t>(gn) * G + g;
                sm_wmeta[stage][0][bn] = s_w[w_off];
                sm_wmeta[stage][1][bn] = rw_err[w_off];
                sm_wmeta[stage][2][bn] = rw_hat_norm[w_off];
            } else {
                sm_wmeta[stage][0][bn] = 0.0f;
                sm_wmeta[stage][1][bn] = 0.0f;
                sm_wmeta[stage][2][bn] = 0.0f;
            }
        }
    };

    float ub_acc[kWarps][32][kMmaN][4];
    float lb_acc[kWarps][32][kMmaN][4];
    std::memset(ub_acc, 0, sizeof(ub_acc));
    std::memset(lb_acc, 0, sizeof(lb_acc));

    load_stage(0, 0);
    for (int g = 0; g < G; ++g) {
        const int cur = g & 1;
        if (g + 1 < G) {
            load_stage(cur ^ 1, g + 1);
        }
        for (int warp = 0; warp < kWarps; ++warp) {
            const int warp_m = warp % kWarpsM;
            const int warp_n = warp / kWarpsM;
            const int m_base = warp_m * 16;
            const int n_base = warp_n * kWarpN;

            int32_t dot_i32[kMmaN][32][4];
            std::memset(dot_i32, 0, sizeof(dot_i32));

            for (int ks = 0; ks < 4; ++ks) {
                const int k_u32 = ks * 8;
                uint32_t a_reg[32][4];
                for (int lane = 0; lane < 32; ++lane) {
                    const int q_l = lane >> 2;
                    const int c_l = lane & 3;
                    a_reg[lane][0] = sm_qx[cur][m_base + q_l][k_u32 + c_l];
                    a_reg[lane][1] = sm_qx[cur][m_base + q_l + 8][k_u32 + c_l];
                    a_reg[lane][2] = sm_qx[cur][m_base + q_l][k_u32 + 4 + c_l];
                    a_reg[lane][3] = sm_qx[cur][m_base + q_l + 8][k_u32 + 4 + c_l];
                }
                for (int nt = 0; nt < kMmaN; ++nt) {
                    uint32_t b_reg[32][2];
                    for (int lane = 0; lane < 32; ++lane) {
                        const int q_l = lane >> 2;
                        const int c_l = lane & 3;
                        const int bn_row = n_base + nt * 8 + q_l;
                        b_reg[lane][0] = sm_qw[cur][bn_row][k_u32 + c_l];
                        b_reg[lane][1] = sm_qw[cur][bn_row][k_u32 + 4 + c_l];
                    }
                    warp_mma_m16n8k32_s8(dot_i32[nt], a_reg, b_reg);
                }
            }

            for (int lane = 0; lane < 32; ++lane) {
                const int q_l = lane >> 2;
                const int c_l = lane & 3;
                const int r0 = m_base + q_l;
                const int r1 = r0 + 8;
                const float sx0 = sm_xmeta[cur][0][r0];
                const float nx0 = sm_xmeta[cur][1][r0];
                const float ne0 = sm_xmeta[cur][2][r0];
                const float sx1 = sm_xmeta[cur][0][r1];
                const float nx1 = sm_xmeta[cur][1][r1];
                const float ne1 = sm_xmeta[cur][2][r1];

                for (int nt = 0; nt < kMmaN; ++nt) {
                    const int c0 = n_base + nt * 8 + 2 * c_l;
                    const int c1 = c0 + 1;
                    accum_group_interval(
                        dot_i32[nt][lane][0], sx0, nx0, ne0,
                        sm_wmeta[cur][0][c0], sm_wmeta[cur][1][c0], sm_wmeta[cur][2][c0],
                        ub_acc[warp][lane][nt][0], lb_acc[warp][lane][nt][0]
                    );
                    accum_group_interval(
                        dot_i32[nt][lane][1], sx0, nx0, ne0,
                        sm_wmeta[cur][0][c1], sm_wmeta[cur][1][c1], sm_wmeta[cur][2][c1],
                        ub_acc[warp][lane][nt][1], lb_acc[warp][lane][nt][1]
                    );
                    accum_group_interval(
                        dot_i32[nt][lane][2], sx1, nx1, ne1,
                        sm_wmeta[cur][0][c0], sm_wmeta[cur][1][c0], sm_wmeta[cur][2][c0],
                        ub_acc[warp][lane][nt][2], lb_acc[warp][lane][nt][2]
                    );
                    accum_group_interval(
                        dot_i32[nt][lane][3], sx1, nx1, ne1,
                        sm_wmeta[cur][0][c1], sm_wmeta[cur][1][c1], sm_wmeta[cur][2][c1],
                        ub_acc[warp][lane][nt][3], lb_acc[warp][lane][nt][3]
                    );
                }
            }
        }
    }

    for (int warp = 0; warp < kWarps; ++warp) {
        const int warp_m = warp % kWarpsM;
        const int warp_n = warp / kWarpsM;
        const int m_base = warp_m * 16;
        const int n_base = warp_n * kWarpN;

        for (int lane = 0; lane < 32; ++lane) {
            const int q_l = lane >> 2;
            const int c_l = lane & 3;
            const int r0 = m_base + q_l;
            const int r1 = r0 + 8;
            const int gm0 = m0 + r0;
            const int gm1 = m0 + r1;

            for (int nt = 0; nt < kMmaN; ++nt) {
                const int gn0 = n0 + n_base + nt * 8 + 2 * c_l;
                const int gn1 = gn0 + 1;

                if (gm0 < M) {
                    const int32_t mode0 = (row_mode_in != nullptr) ? row_mode_in[gm0] : 0;
                    const float temp0 = (row_temp_in != nullptr) ? row_temp_in[gm0] : 0.0f;
                    const uint32_t ws0 = (row_wseed_in != nullptr) ? row_wseed_in[gm0] : 0u;
                    if (gn0 < N_valid) {
                        float u0 = fadd_ru(ub_acc[warp][lane][nt][0], kSubnormSlackF32);
                        float l0 = fsub_rd(lb_acc[warp][lane][nt][0], kSubnormSlackF32);
                        if (mode0 == 1) {
                            const float gn_val = gumbel_noise_f32(randint32_philox(ws0, vocab_start + gn0));
                            u0 = coupled_gumbel_hi(u0, temp0, gn_val);
                            l0 = coupled_gumbel_lo(l0, temp0, gn_val);
                        }
                        ub_out[static_cast<size_t>(gm0) * N + gn0] = u0;
                        cta_lb_out[r0] = std::fmax(cta_lb_out[r0], l0);
                    }
                    if (gn1 < N_valid) {
                        float u1 = fadd_ru(ub_acc[warp][lane][nt][1], kSubnormSlackF32);
                        float l1 = fsub_rd(lb_acc[warp][lane][nt][1], kSubnormSlackF32);
                        if (mode0 == 1) {
                            const float gn_val = gumbel_noise_f32(randint32_philox(ws0, vocab_start + gn1));
                            u1 = coupled_gumbel_hi(u1, temp0, gn_val);
                            l1 = coupled_gumbel_lo(l1, temp0, gn_val);
                        }
                        ub_out[static_cast<size_t>(gm0) * N + gn1] = u1;
                        cta_lb_out[r0] = std::fmax(cta_lb_out[r0], l1);
                    }
                }
                if (gm1 < M) {
                    const int32_t mode1 = (row_mode_in != nullptr) ? row_mode_in[gm1] : 0;
                    const float temp1 = (row_temp_in != nullptr) ? row_temp_in[gm1] : 0.0f;
                    const uint32_t ws1 = (row_wseed_in != nullptr) ? row_wseed_in[gm1] : 0u;
                    if (gn0 < N_valid) {
                        float u2 = fadd_ru(ub_acc[warp][lane][nt][2], kSubnormSlackF32);
                        float l2 = fsub_rd(lb_acc[warp][lane][nt][2], kSubnormSlackF32);
                        if (mode1 == 1) {
                            const float gn_val = gumbel_noise_f32(randint32_philox(ws1, vocab_start + gn0));
                            u2 = coupled_gumbel_hi(u2, temp1, gn_val);
                            l2 = coupled_gumbel_lo(l2, temp1, gn_val);
                        }
                        ub_out[static_cast<size_t>(gm1) * N + gn0] = u2;
                        cta_lb_out[r1] = std::fmax(cta_lb_out[r1], l2);
                    }
                    if (gn1 < N_valid) {
                        float u3 = fadd_ru(ub_acc[warp][lane][nt][3], kSubnormSlackF32);
                        float l3 = fsub_rd(lb_acc[warp][lane][nt][3], kSubnormSlackF32);
                        if (mode1 == 1) {
                            const float gn_val = gumbel_noise_f32(randint32_philox(ws1, vocab_start + gn1));
                            u3 = coupled_gumbel_hi(u3, temp1, gn_val);
                            l3 = coupled_gumbel_lo(l3, temp1, gn_val);
                        }
                        ub_out[static_cast<size_t>(gm1) * N + gn1] = u3;
                        cta_lb_out[r1] = std::fmax(cta_lb_out[r1], l3);
                    }
                }
            }
        }
    }
}

void run_simt_v2_range(
    int row_begin,
    int row_end,
    const int8_t* q_w,
    const float* s_w,
    const float* rw_err,
    const float* rw_hat_norm,
    const int8_t* q_x,
    const float* s_x,
    const float* norm_x,
    const float* norm_err_x,
    const int32_t* row_mode_in,
    const float* row_temp_in,
    const uint32_t* row_wseed_in,
    float* ub_out,
    float* local_lb_part,  // [M]
    int M,
    int N,
    int K,
    int G,
    int vocab_start
) {
    for (int m = 0; m < M; ++m) {
        local_lb_part[m] = -std::numeric_limits<float>::infinity();
    }
    for (int row = row_begin; row < row_end; ++row) {
        for (int m = 0; m < M; ++m) {
            float ub_sub[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float lb_sub[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int g_base = 0; g_base < G; g_base += 4) {
                for (int sub_g = 0; sub_g < 4; ++sub_g) {
                    const int g = g_base + sub_g;
                    if (g >= G) continue;
                    const uint32_t* w32 = reinterpret_cast<const uint32_t*>(
                        q_w + static_cast<size_t>(row) * K + g * GROUP_K
                    );
                    const uint32_t* x32 = reinterpret_cast<const uint32_t*>(
                        q_x + static_cast<size_t>(m) * K + g * GROUP_K
                    );
                    int32_t dot = 0;
                    for (int u = 0; u < 32; ++u) {
                        dot = dp4a_u32_s8(w32[u], x32[u], dot);
                    }
                    const size_t x_off = static_cast<size_t>(m) * G + g;
                    const size_t w_off = static_cast<size_t>(row) * G + g;
                    accum_group_interval(
                        dot,
                        s_x[x_off], norm_x[x_off], norm_err_x[x_off],
                        s_w[w_off], rw_err[w_off], rw_hat_norm[w_off],
                        ub_sub[sub_g], lb_sub[sub_g]
                    );
                }
            }
            const float ub_02 = fadd_ru(ub_sub[0], ub_sub[2]);
            const float ub_13 = fadd_ru(ub_sub[1], ub_sub[3]);
            const float lb_02 = fadd_rd(lb_sub[0], lb_sub[2]);
            const float lb_13 = fadd_rd(lb_sub[1], lb_sub[3]);
            float u_fin = fadd_ru(fadd_ru(ub_02, ub_13), kSubnormSlackF32);
            float l_fin = fsub_rd(fadd_rd(lb_02, lb_13), kSubnormSlackF32);
            if (row_mode_in != nullptr && row_mode_in[m] == 1) {
                const float gn_val = gumbel_noise_f32(
                    randint32_philox(row_wseed_in[m], vocab_start + row)
                );
                u_fin = coupled_gumbel_hi(u_fin, row_temp_in[m], gn_val);
                l_fin = coupled_gumbel_lo(l_fin, row_temp_in[m], gn_val);
            }
            ub_out[static_cast<size_t>(m) * N + row] = u_fin;
            local_lb_part[m] = std::fmax(local_lb_part[m], l_fin);
        }
    }
}

}  // namespace

// Verify 100% shared-memory bank-conflict-free 36-word stride across all 32 warp lanes.
extern "C" int host_verify_tc_smem_bank_freedom() {
    constexpr int kStrideU32 = 36;
    for (int ks = 0; ks < 4; ++ks) {
        const int k_u32 = ks * 8;
        for (int m_base : {0, 16, 32, 48}) {
            uint32_t mask_a0 = 0, mask_a1 = 0, mask_a2 = 0, mask_a3 = 0;
            for (int lane = 0; lane < 32; ++lane) {
                const int q_l = lane >> 2;
                const int c_l = lane & 3;
                mask_a0 |= (1u << (((m_base + q_l) * kStrideU32 + k_u32 + c_l) & 31));
                mask_a1 |= (1u << (((m_base + q_l + 8) * kStrideU32 + k_u32 + c_l) & 31));
                mask_a2 |= (1u << (((m_base + q_l) * kStrideU32 + k_u32 + 4 + c_l) & 31));
                mask_a3 |= (1u << (((m_base + q_l + 8) * kStrideU32 + k_u32 + 4 + c_l) & 31));
            }
            if (mask_a0 != 0xFFFFFFFFu || mask_a1 != 0xFFFFFFFFu ||
                mask_a2 != 0xFFFFFFFFu || mask_a3 != 0xFFFFFFFFu) {
                return -1;
            }
        }
        for (int n_base = 0; n_base < 128; n_base += 8) {
            uint32_t mask_b0 = 0, mask_b1 = 0;
            for (int lane = 0; lane < 32; ++lane) {
                const int q_l = lane >> 2;
                const int c_l = lane & 3;
                mask_b0 |= (1u << (((n_base + q_l) * kStrideU32 + k_u32 + c_l) & 31));
                mask_b1 |= (1u << (((n_base + q_l) * kStrideU32 + k_u32 + 4 + c_l) & 31));
            }
            if (mask_b0 != 0xFFFFFFFFu || mask_b1 != 0xFFFFFFFFu) {
                return -2;
            }
        }
    }
    return 0;
}

extern "C" uint32_t host_philox_randint64(int64_t seed, int64_t offset) {
    return randint64_philox(seed, offset);
}

extern "C" uint32_t host_philox_randint32(uint32_t word_seed, int32_t col) {
    return randint32_philox(word_seed, col);
}

extern "C" int host_cert2_pack_weights(
    const uint16_t* w_bf16,
    int N,
    int K,
    int8_t* q_w,
    float* s_w,
    float* rw_err,
    float* rw_hat_norm
) {
    if (N <= 0 || K <= 0 || (K % GROUP_K) != 0) return -2;
    const int G = K / GROUP_K;
    const double u_fp32 = 1.1920928955078125e-7;
    const double ku = static_cast<double>(K) * u_fp32;
    const double gamma_k = ku / (1.0 - ku);

    const unsigned hw = std::max(1u, std::min(8u, std::thread::hardware_concurrency()));
    std::vector<std::thread> pool;
    pool.reserve(hw);
    for (unsigned tid = 0; tid < hw; ++tid) {
        const int r_lo = static_cast<int>((static_cast<size_t>(tid) * N) / hw);
        const int r_hi = static_cast<int>((static_cast<size_t>(tid + 1) * N) / hw);
        pool.emplace_back([=]() {
            for (int row = r_lo; row < r_hi; ++row) {
                for (int g = 0; g < G; ++g) {
                    const size_t base = static_cast<size_t>(row) * K + g * GROUP_K;
                    float vals[GROUP_K];
                    float amax = 0.0f;
                    for (int c = 0; c < GROUP_K; ++c) {
                        vals[c] = bf16_u16_to_f32(w_bf16[base + c]);
                        amax = std::fmax(amax, std::fabs(vals[c]));
                    }
                    const float scale = trunc16_ru(fdiv_ru(amax, 127.0f));
                    double sum_w2 = 0.0, sum_err2 = 0.0, sum_what2 = 0.0;
                    for (int c = 0; c < GROUP_K; ++c) {
                        const int8_t q = quant_i8_rn(vals[c], scale);
                        q_w[base + c] = q;
                        const float w_hat = scale * static_cast<float>(q);
                        const double wd = static_cast<double>(vals[c]);
                        const double whd = static_cast<double>(w_hat);
                        const double ed = wd - whd;
                        sum_w2 += wd * wd;
                        sum_err2 += ed * ed;
                        sum_what2 += whd * whd;
                    }
                    const size_t m_idx = static_cast<size_t>(row) * G + g;
                    s_w[m_idx] = scale;
                    rw_err[m_idx] = d2f_ru(std::sqrt(sum_err2) + gamma_k * std::sqrt(sum_w2));
                    rw_hat_norm[m_idx] = d2f_ru(std::sqrt(sum_what2));
                }
            }
        });
    }
    for (auto& th : pool) th.join();
    return 0;
}

extern "C" int host_cert2_quant_act_and_screen(
    const uint16_t* x_bf16,
    const int8_t* q_w,
    const float* s_w,
    const float* rw_err,
    const float* rw_hat_norm,
    const int64_t* expanded_idx_mapping,
    const float* temp_in,
    const float* min_p_in,
    const int64_t* seeds_in,
    const int64_t* pos_in,
    float* ub_out,
    float* local_lb_max,
    int M,
    int N,
    int N_valid,
    int K,
    int vocab_start,
    int max_num_reqs
) {
    if (M <= 0 || N <= 0 || K <= 0 || (K % GROUP_K) != 0) return -2;
    const int G = K / GROUP_K;

    std::vector<int8_t> q_x(static_cast<size_t>(M) * K);
    std::vector<float> s_x(static_cast<size_t>(M) * G);
    std::vector<float> norm_x(static_cast<size_t>(M) * G);
    std::vector<float> norm_err_x(static_cast<size_t>(M) * G);
    std::vector<int32_t> row_mode(M, 0);
    std::vector<float> row_temp(M, 0.0f);
    std::vector<uint32_t> row_wseed(M, 0u);

    const bool gumbel_avail = (
        expanded_idx_mapping != nullptr && temp_in != nullptr &&
        min_p_in != nullptr && seeds_in != nullptr && pos_in != nullptr && max_num_reqs > 0
    );

    for (int m = 0; m < M; ++m) {
        local_lb_max[m] = -std::numeric_limits<float>::infinity();
        if (gumbel_avail) {
            const int64_t r = expanded_idx_mapping[m];
            if (r >= 0 && r < max_num_reqs) {
                row_temp[m] = temp_in[r];
                if (temp_in[r] > 0.0f && !(min_p_in[r] > 0.0f)) {
                    row_mode[m] = 1;
                    row_wseed[m] = randint64_philox(seeds_in[r], pos_in[m]);
                }
            }
        }
        for (int g = 0; g < G; ++g) {
            const size_t base = static_cast<size_t>(m) * K + g * GROUP_K;
            float vals[GROUP_K];
            float amax = 0.0f;
            for (int c = 0; c < GROUP_K; ++c) {
                vals[c] = bf16_u16_to_f32(x_bf16[base + c]);
                amax = std::fmax(amax, std::fabs(vals[c]));
            }
            const float scale = trunc16_ru(fdiv_ru(amax, 127.0f));
            float lane_nx2[32] = {0.0f};
            float lane_ne2[32] = {0.0f};
            for (int lane = 0; lane < 32; ++lane) {
                float nx2 = 0.0f, ne2 = 0.0f;
                for (int j = 0; j < 4; ++j) {
                    const int c = lane * 4 + j;
                    const int8_t q = quant_i8_rn(vals[c], scale);
                    q_x[base + c] = q;
                    const float x_hat = scale * static_cast<float>(q);
                    const float e_hi = std::fmax(fsub_ru(vals[c], x_hat), fsub_ru(x_hat, vals[c]));
                    nx2 = fadd_ru(nx2, fmul_ru(vals[c], vals[c]));
                    ne2 = fadd_ru(ne2, fmul_ru(e_hi, e_hi));
                }
                lane_nx2[lane] = nx2;
                lane_ne2[lane] = ne2;
            }
            for (int off = 16; off > 0; off >>= 1) {
                for (int l = 0; l < off; ++l) {
                    lane_nx2[l] = fadd_ru(lane_nx2[l], lane_nx2[l + off]);
                    lane_ne2[l] = fadd_ru(lane_ne2[l], lane_ne2[l + off]);
                }
            }
            const size_t x_off = static_cast<size_t>(m) * G + g;
            s_x[x_off] = scale;
            norm_x[x_off] = fsqrt_ru(lane_nx2[0]);
            norm_err_x[x_off] = fsqrt_ru(lane_ne2[0]);
        }
    }

    for (int m = 0; m < M; ++m) {
        for (int i = N_valid; i < N; ++i) {
            ub_out[static_cast<size_t>(m) * N + i] = -std::numeric_limits<float>::infinity();
        }
    }
    if (N_valid <= 0) return 0;

    const unsigned hw = std::max(1u, std::min(8u, std::thread::hardware_concurrency()));

    if (M <= 4) {
        std::vector<std::vector<float>> parts(hw, std::vector<float>(M, -std::numeric_limits<float>::infinity()));
        std::vector<std::thread> pool;
        for (unsigned tid = 0; tid < hw; ++tid) {
            const int r_lo = static_cast<int>((static_cast<size_t>(tid) * N_valid) / hw);
            const int r_hi = static_cast<int>((static_cast<size_t>(tid + 1) * N_valid) / hw);
            pool.emplace_back([&, tid, r_lo, r_hi]() {
                run_simt_v2_range(
                    r_lo, r_hi, q_w, s_w, rw_err, rw_hat_norm,
                    q_x.data(), s_x.data(), norm_x.data(), norm_err_x.data(),
                    row_mode.data(), row_temp.data(), row_wseed.data(),
                    ub_out, parts[tid].data(), M, N, K, G, vocab_start
                );
            });
        }
        for (auto& th : pool) th.join();
        for (unsigned tid = 0; tid < hw; ++tid) {
            for (int m = 0; m < M; ++m) {
                local_lb_max[m] = std::fmax(local_lb_max[m], parts[tid][m]);
            }
        }
    } else if (M <= 16) {
        const int n_tiles = (N_valid + 127) / 128;
        std::vector<std::vector<float>> parts(hw, std::vector<float>(M, -std::numeric_limits<float>::infinity()));
        std::vector<std::thread> pool;
        for (unsigned tid = 0; tid < hw; ++tid) {
            const int bx_lo = static_cast<int>((static_cast<size_t>(tid) * n_tiles) / hw);
            const int bx_hi = static_cast<int>((static_cast<size_t>(tid + 1) * n_tiles) / hw);
            pool.emplace_back([&, tid, bx_lo, bx_hi]() {
                float cta_lb[16];
                for (int bx = bx_lo; bx < bx_hi; ++bx) {
                    run_tc_s8_cta<16, 128>(
                        bx, 0, q_w, s_w, rw_err, rw_hat_norm,
                        q_x.data(), s_x.data(), norm_x.data(), norm_err_x.data(),
                        row_mode.data(), row_temp.data(), row_wseed.data(),
                        ub_out, cta_lb, M, N, N_valid, K, G, vocab_start
                    );
                    for (int m = 0; m < M; ++m) {
                        parts[tid][m] = std::fmax(parts[tid][m], cta_lb[m]);
                    }
                }
            });
        }
        for (auto& th : pool) th.join();
        for (unsigned tid = 0; tid < hw; ++tid) {
            for (int m = 0; m < M; ++m) {
                local_lb_max[m] = std::fmax(local_lb_max[m], parts[tid][m]);
            }
        }
    } else if (M <= 32) {
        const int n_tiles = (N_valid + 63) / 64;
        std::vector<std::vector<float>> parts(hw, std::vector<float>(M, -std::numeric_limits<float>::infinity()));
        std::vector<std::thread> pool;
        for (unsigned tid = 0; tid < hw; ++tid) {
            const int bx_lo = static_cast<int>((static_cast<size_t>(tid) * n_tiles) / hw);
            const int bx_hi = static_cast<int>((static_cast<size_t>(tid + 1) * n_tiles) / hw);
            pool.emplace_back([&, tid, bx_lo, bx_hi]() {
                float cta_lb[32];
                for (int bx = bx_lo; bx < bx_hi; ++bx) {
                    run_tc_s8_cta<32, 64>(
                        bx, 0, q_w, s_w, rw_err, rw_hat_norm,
                        q_x.data(), s_x.data(), norm_x.data(), norm_err_x.data(),
                        row_mode.data(), row_temp.data(), row_wseed.data(),
                        ub_out, cta_lb, M, N, N_valid, K, G, vocab_start
                    );
                    for (int m = 0; m < M; ++m) {
                        parts[tid][m] = std::fmax(parts[tid][m], cta_lb[m]);
                    }
                }
            });
        }
        for (auto& th : pool) th.join();
        for (unsigned tid = 0; tid < hw; ++tid) {
            for (int m = 0; m < M; ++m) {
                local_lb_max[m] = std::fmax(local_lb_max[m], parts[tid][m]);
            }
        }
    } else {
        const int n_tiles = (N_valid + 63) / 64;
        const int m_tiles = (M + 63) / 64;
        std::vector<std::vector<float>> parts(hw, std::vector<float>(M, -std::numeric_limits<float>::infinity()));
        std::vector<std::thread> pool;
        for (unsigned tid = 0; tid < hw; ++tid) {
            const int bx_lo = static_cast<int>((static_cast<size_t>(tid) * n_tiles) / hw);
            const int bx_hi = static_cast<int>((static_cast<size_t>(tid + 1) * n_tiles) / hw);
            pool.emplace_back([&, tid, bx_lo, bx_hi]() {
                float cta_lb[64];
                for (int by = 0; by < m_tiles; ++by) {
                    for (int bx = bx_lo; bx < bx_hi; ++bx) {
                        run_tc_s8_cta<64, 64>(
                            bx, by, q_w, s_w, rw_err, rw_hat_norm,
                            q_x.data(), s_x.data(), norm_x.data(), norm_err_x.data(),
                            row_mode.data(), row_temp.data(), row_wseed.data(),
                            ub_out, cta_lb, M, N, N_valid, K, G, vocab_start
                        );
                        for (int bm = 0; bm < 64 && (by * 64 + bm) < M; ++bm) {
                            parts[tid][by * 64 + bm] = std::fmax(parts[tid][by * 64 + bm], cta_lb[bm]);
                        }
                    }
                }
            });
        }
        for (auto& th : pool) th.join();
        for (unsigned tid = 0; tid < hw; ++tid) {
            for (int m = 0; m < M; ++m) {
                local_lb_max[m] = std::fmax(local_lb_max[m], parts[tid][m]);
            }
        }
    }
    return 0;
}

// Exact 32-lane warp FP32 dot product + survivor packet builder + overflow flag
extern "C" int host_cert2_select_and_eval_packet(
    const uint16_t* x_bf16,
    const uint16_t* w_bf16,
    const float* ub_in,
    const float* global_lb_star,
    const int64_t* expanded_idx_mapping,
    const float* temp_in,
    const float* min_p_in,
    int coupled_gumbel_enabled,
    int64_t* packet_out,
    int M,
    int N,
    int N_valid,
    int K,
    int vocab_start,
    int s_cap,
    int max_num_reqs
) {
    if (M <= 0 || N <= 0 || (K % GROUP_K) != 0 || s_cap <= 0 || max_num_reqs <= 0) return -2;
    const int KC = K / GROUP_K;
    for (int i = 0; i <= M; ++i) {
        packet_out[i] = 0;
    }

    int32_t any_ovf = 0;
    for (int m = 0; m < M; ++m) {
        const int64_t req_idx = expanded_idx_mapping[m];
        if (req_idx < 0 || req_idx >= max_num_reqs) {
            any_ovf = 1;
            continue;
        }
        const float T = temp_in[req_idx];
        const float mp = min_p_in[req_idx];
        const float lb_star = global_lb_star[m];
        const bool is_coupled = (coupled_gumbel_enabled != 0) && (T > 0.0f) && !(mp > 0.0f);

        float cutoff_lo = lb_star;
        constexpr float kEps8 = 8.0f * 1.1920928955078125e-7f;
        constexpr float kTiny = 1.0e-37f;
        if (T > 0.0f && !is_coupled && mp > 0.0f) {
            float q_lo = fdiv_rd(lb_star, T);
            float pad_lo = fadd_ru(fmul_ru(kEps8, std::fabs(q_lo)), kTiny);
            q_lo = fsub_rd(q_lo, pad_lo);
            float log_mp = std::log(mp);
            float pad_log = fadd_ru(fmul_ru(kEps8, std::fabs(log_mp)), kTiny);
            float log_mp_lo = fsub_rd(log_mp, pad_log);
            cutoff_lo = fadd_rd(q_lo, log_mp_lo);
        }

        int32_t count = 0;
        for (int i = 0; i < N_valid; ++i) {
            const float ub = ub_in[static_cast<size_t>(m) * N + i];
            bool survives = false;
            if (T <= 0.0f || is_coupled) {
                survives = (ub >= lb_star);
            } else if (!(mp > 0.0f)) {
                survives = true;
            } else {
                float q_hi = fdiv_ru(ub, T);
                float pad_hi = fadd_ru(fmul_ru(kEps8, std::fabs(q_hi)), kTiny);
                q_hi = fadd_ru(q_hi, pad_hi);
                survives = (q_hi >= cutoff_lo);
            }
            if (survives) {
                if (count < s_cap) {
                    // Exact 32-lane warp butterfly FP32 dot product:
                    const uint16_t* xr = x_bf16 + static_cast<size_t>(m) * K;
                    const uint16_t* wr = w_bf16 + static_cast<size_t>(i) * K;
                    float lane_acc[32] = {0.0f};
                    for (int kc = 0; kc < KC; ++kc) {
                        for (int quad = 0; quad < 4; ++quad) {
                            const int base_c = kc * 128 + quad * 32;
                            for (int l = 0; l < 32; ++l) {
                                lane_acc[l] += bf16_u16_to_f32(xr[base_c + l]) *
                                               bf16_u16_to_f32(wr[base_c + l]);
                            }
                        }
                    }
                    for (int off = 16; off > 0; off >>= 1) {
                        for (int l = 0; l < off; ++l) {
                            lane_acc[l] += lane_acc[l + off];
                        }
                    }
                    const uint32_t gid = static_cast<uint32_t>(vocab_start + i);
                    const uint32_t v_bits = f32_to_u32(lane_acc[0]);
                    const uint64_t packed = (static_cast<uint64_t>(v_bits) << 32) | static_cast<uint64_t>(gid);
                    packet_out[1 + M + static_cast<size_t>(m) * s_cap + count] = static_cast<int64_t>(packed);
                } else {
                    any_ovf = 1;
                }
                ++count;
            }
        }
        std::memcpy(packet_out + 1 + m, &count, sizeof(int32_t));
    }
    if (any_ovf != 0) {
        std::memcpy(packet_out, &any_ovf, sizeof(int32_t));
    }
    return 0;
}

// Multi-threaded exact 32-lane warp FP32 GEMM reference (0-ULP match with `bf12_csr_gemv` / `cert2_eval_bf12_survivors`)
extern "C" int host_exact_warp32_gemm(
    const uint16_t* x_bf16,
    const uint16_t* w_bf16,
    float* y_out,
    int M,
    int N_valid,
    int K
) {
    const int KC = K / GROUP_K;
    const unsigned hw = std::max(1u, std::min(8u, std::thread::hardware_concurrency()));
    std::vector<std::thread> pool;
    for (unsigned tid = 0; tid < hw; ++tid) {
        const int r_lo = static_cast<int>((static_cast<size_t>(tid) * N_valid) / hw);
        const int r_hi = static_cast<int>((static_cast<size_t>(tid + 1) * N_valid) / hw);
        pool.emplace_back([=]() {
            for (int i = r_lo; i < r_hi; ++i) {
                const uint16_t* wr = w_bf16 + static_cast<size_t>(i) * K;
                for (int m = 0; m < M; ++m) {
                    const uint16_t* xr = x_bf16 + static_cast<size_t>(m) * K;
                    float lane_acc[32] = {0.0f};
                    for (int kc = 0; kc < KC; ++kc) {
                        for (int quad = 0; quad < 4; ++quad) {
                            const int base_c = kc * 128 + quad * 32;
                            for (int l = 0; l < 32; ++l) {
                                lane_acc[l] += bf16_u16_to_f32(xr[base_c + l]) *
                                               bf16_u16_to_f32(wr[base_c + l]);
                            }
                        }
                    }
                    for (int off = 16; off > 0; off >>= 1) {
                        for (int l = 0; l < off; ++l) {
                            lane_acc[l] += lane_acc[l + off];
                        }
                    }
                    y_out[static_cast<size_t>(m) * N_valid + i] = lane_acc[0];
                }
            }
        });
    }
    for (auto& th : pool) th.join();
    return 0;
}

extern "C" int host_cert2_packet_argmax(
    const int64_t* gathered_packets,
    int64_t* argmax_out,
    float* max_logit_out,
    int32_t* any_overflow_out,
    int tp_size,
    int M,
    int org_vocab_size,
    int s_cap
) {
    const size_t pkt_stride = static_cast<size_t>(1 + M + M * s_cap);
    for (int r = 0; r < tp_size; ++r) {
        int32_t hdr = 0;
        std::memcpy(&hdr, gathered_packets + static_cast<size_t>(r) * pkt_stride, sizeof(int32_t));
        if (hdr != 0) {
            for (int m = 0; m < M; ++m) {
                argmax_out[m] = -1;
                max_logit_out[m] = -std::numeric_limits<float>::infinity();
            }
            *any_overflow_out = 1;
            return 0;
        }
    }
    int32_t any_bad = 0;
    for (int m = 0; m < M; ++m) {
        float best_v = -std::numeric_limits<float>::infinity();
        uint32_t best_g = 0xFFFFFFFFu;
        bool bad = false;
        for (int r = 0; r < tp_size; ++r) {
            const int64_t* pkt = gathered_packets + static_cast<size_t>(r) * pkt_stride;
            int32_t cnt = 0;
            std::memcpy(&cnt, pkt + 1 + m, sizeof(int32_t));
            if (cnt < 0 || cnt > s_cap) {
                bad = true;
                break;
            }
            const int64_t* payload = pkt + 1 + M + static_cast<size_t>(m) * s_cap;
            for (int s = 0; s < cnt; ++s) {
                const uint64_t entry = static_cast<uint64_t>(payload[s]);
                const uint32_t gid = static_cast<uint32_t>(entry & 0xFFFFFFFFull);
                const float val = u32_to_f32(static_cast<uint32_t>(entry >> 32));
                if (gid < static_cast<uint32_t>(org_vocab_size) && !std::isnan(val)) {
                    if (best_g == 0xFFFFFFFFu || val > best_v || (val == best_v && gid < best_g)) {
                        best_v = val;
                        best_g = gid;
                    }
                }
            }
        }
        if (bad || best_g == 0xFFFFFFFFu) {
            any_bad = 1;
            argmax_out[m] = -1;
            max_logit_out[m] = -std::numeric_limits<float>::infinity();
        } else {
            argmax_out[m] = static_cast<int64_t>(best_g);
            max_logit_out[m] = best_v;
        }
    }
    *any_overflow_out = any_bad;
    return 0;
}

extern "C" int host_cert2_scatter_survivors_checked(
    const int64_t* gathered_packets,
    float* logits_out,
    int32_t* any_overflow_out,
    int tp_size,
    int M,
    int org_vocab_size,
    int s_cap
) {
    const size_t pkt_stride = static_cast<size_t>(1 + M + M * s_cap);
    int32_t ovf = 0;
    for (int r = 0; r < tp_size; ++r) {
        int32_t hdr = 0;
        std::memcpy(&hdr, gathered_packets + static_cast<size_t>(r) * pkt_stride, sizeof(int32_t));
        if (hdr != 0) ovf = 1;
    }
    for (int m = 0; m < M; ++m) {
        int total_m = 0;
        for (int r = 0; r < tp_size; ++r) {
            const int64_t* pkt = gathered_packets + static_cast<size_t>(r) * pkt_stride;
            int32_t cnt = 0;
            std::memcpy(&cnt, pkt + 1 + m, sizeof(int32_t));
            if (cnt < 0 || cnt > s_cap) ovf = 1;
            else total_m += cnt;
        }
        if (total_m <= 0) ovf = 1;
    }
    *any_overflow_out = ovf;
    if (ovf != 0) return 0;

    for (int r = 0; r < tp_size; ++r) {
        const int64_t* pkt = gathered_packets + static_cast<size_t>(r) * pkt_stride;
        for (int m = 0; m < M; ++m) {
            int32_t cnt = 0;
            std::memcpy(&cnt, pkt + 1 + m, sizeof(int32_t));
            const int64_t* payload = pkt + 1 + M + static_cast<size_t>(m) * s_cap;
            float* row_out = logits_out + static_cast<size_t>(m) * org_vocab_size;
            for (int s = 0; s < cnt; ++s) {
                const uint64_t entry = static_cast<uint64_t>(payload[s]);
                const uint32_t gid = static_cast<uint32_t>(entry & 0xFFFFFFFFull);
                const float val = u32_to_f32(static_cast<uint32_t>(entry >> 32));
                if (gid < static_cast<uint32_t>(org_vocab_size)) {
                    row_out[gid] = val;
                }
            }
        }
    }
    return 0;
}
"""


class Candidate4TcCert2AndDraftDepthTest(unittest.TestCase):
    """Offline `0-ULP` C++17 & Python proof suite for `candidate-4`."""

    _tmpdir: tempfile.TemporaryDirectory[str] | None = None
    _lib: ctypes.CDLL | None = None

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory(prefix="cand4_tc_cert2_")
        src_path = Path(cls._tmpdir.name) / "cand4_harness.cpp"
        so_path = Path(cls._tmpdir.name) / "libcand4_harness.dylib"
        src_path.write_text(_CAND4_HOST_HARNESS_CPP, encoding="utf-8")

        subprocess.run(
            [
                "clang++",
                "-O2",
                "-std=c++17",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-shared",
                "-fPIC",
                "-pthread",
                str(src_path),
                "-o",
                str(so_path),
            ],
            check=True,
            capture_output=True,
            text=True,
        )

        lib = ctypes.CDLL(str(so_path))
        vp = ctypes.c_void_p
        ci = ctypes.c_int
        ci32 = ctypes.c_int32
        ci64 = ctypes.c_int64
        cu32 = ctypes.c_uint32

        lib.host_verify_tc_smem_bank_freedom.argtypes = []
        lib.host_verify_tc_smem_bank_freedom.restype = ci

        lib.host_philox_randint64.argtypes = [ci64, ci64]
        lib.host_philox_randint64.restype = cu32

        lib.host_philox_randint32.argtypes = [cu32, ci32]
        lib.host_philox_randint32.restype = cu32

        lib.host_cert2_pack_weights.argtypes = [vp, ci, ci, vp, vp, vp, vp]
        lib.host_cert2_pack_weights.restype = ci

        lib.host_cert2_quant_act_and_screen.argtypes = [
            vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
            ci, ci, ci, ci, ci, ci,
        ]
        lib.host_cert2_quant_act_and_screen.restype = ci

        lib.host_cert2_select_and_eval_packet.argtypes = [
            vp, vp, vp, vp, vp, vp, vp, ci, vp,
            ci, ci, ci, ci, ci, ci, ci,
        ]
        lib.host_cert2_select_and_eval_packet.restype = ci

        lib.host_exact_warp32_gemm.argtypes = [vp, vp, vp, ci, ci, ci]
        lib.host_exact_warp32_gemm.restype = ci

        lib.host_cert2_packet_argmax.argtypes = [vp, vp, vp, vp, ci, ci, ci, ci]
        lib.host_cert2_packet_argmax.restype = ci

        lib.host_cert2_scatter_survivors_checked.argtypes = [vp, vp, vp, ci, ci, ci, ci]
        lib.host_cert2_scatter_survivors_checked.restype = ci

        cls._lib = lib

    @classmethod
    def tearDownClass(cls) -> None:
        cls._lib = None
        if cls._tmpdir is not None:
            cls._tmpdir.cleanup()
            cls._tmpdir = None

    def _run_tp_cert2_harness(
        self,
        *,
        w_shards_u16: list[np.ndarray],
        packed_shards: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]],
        x_u16: np.ndarray,
        exact_full_logits: np.ndarray,
        exp_idx: np.ndarray,
        temps: np.ndarray,
        min_ps: np.ndarray,
        seeds: np.ndarray | None,
        positions: np.ndarray | None,
        org_vocab_size: int,
        s_cap: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
        """Execute C++17 SIMT/TC `m16n8k32` `s8` screen + TP gather across all shards."""
        assert self._lib is not None
        lib = self._lib
        tp_size = len(packed_shards)
        m, k = x_u16.shape
        max_num_reqs = int(temps.shape[0])

        ub_per_rank: list[np.ndarray] = []
        local_lbs = np.empty((tp_size, m), dtype=np.float32)

        seeds_ptr = ctypes.c_void_p(seeds.ctypes.data) if seeds is not None else ctypes.c_void_p(0)
        pos_ptr = ctypes.c_void_p(positions.ctypes.data) if positions is not None else ctypes.c_void_p(0)
        exp_ptr = ctypes.c_void_p(exp_idx.ctypes.data)
        temp_ptr = ctypes.c_void_p(temps.ctypes.data)
        minp_ptr = ctypes.c_void_p(min_ps.ctypes.data)

        for r, (q_w, s_w, rw_err, rw_hat, v_start, n_valid) in enumerate(packed_shards):
            n_shard = q_w.shape[0]
            ub_r = np.empty((m, n_shard), dtype=np.float32)
            lb_r = np.empty((m,), dtype=np.float32)
            rc = lib.host_cert2_quant_act_and_screen(
                ctypes.c_void_p(x_u16.ctypes.data),
                ctypes.c_void_p(q_w.ctypes.data),
                ctypes.c_void_p(s_w.ctypes.data),
                ctypes.c_void_p(rw_err.ctypes.data),
                ctypes.c_void_p(rw_hat.ctypes.data),
                exp_ptr if seeds is not None else ctypes.c_void_p(0),
                temp_ptr if seeds is not None else ctypes.c_void_p(0),
                minp_ptr if seeds is not None else ctypes.c_void_p(0),
                seeds_ptr,
                pos_ptr,
                ctypes.c_void_p(ub_r.ctypes.data),
                ctypes.c_void_p(lb_r.ctypes.data),
                m,
                n_shard,
                n_valid,
                k,
                v_start,
                max_num_reqs if seeds is not None else 0,
            )
            self.assertEqual(rc, 0)
            if n_valid < n_shard:
                # Uneven-TP padding rows (e.g. Rank 2's 128 pad rows on TP=3) must stay -inf:
                self.assertTrue(np.all(np.isneginf(ub_r[:, n_valid:])))
            ub_per_rank.append(ub_r)
            local_lbs[r] = lb_r

        global_lb_star = np.max(local_lbs, axis=0).astype(np.float32)
        pkt_words = 1 + m + m * s_cap
        gathered_pkts = np.zeros((tp_size, pkt_words), dtype=np.int64)

        for r, (q_w, _, _, _, v_start, n_valid) in enumerate(packed_shards):
            rc = lib.host_cert2_select_and_eval_packet(
                ctypes.c_void_p(x_u16.ctypes.data),
                ctypes.c_void_p(w_shards_u16[r].ctypes.data),
                ctypes.c_void_p(ub_per_rank[r].ctypes.data),
                ctypes.c_void_p(global_lb_star.ctypes.data),
                exp_ptr,
                temp_ptr,
                minp_ptr,
                1 if seeds is not None else 0,
                ctypes.c_void_p(gathered_pkts[r].ctypes.data),
                m,
                q_w.shape[0],
                n_valid,
                k,
                v_start,
                s_cap,
                max_num_reqs,
            )
            self.assertEqual(rc, 0)

        argmax_out = np.empty((m,), dtype=np.int64)
        max_logit_out = np.empty((m,), dtype=np.float32)
        ovf_argmax = np.zeros((1,), dtype=np.int32)
        rc = lib.host_cert2_packet_argmax(
            ctypes.c_void_p(gathered_pkts.ctypes.data),
            ctypes.c_void_p(argmax_out.ctypes.data),
            ctypes.c_void_p(max_logit_out.ctypes.data),
            ctypes.c_void_p(ovf_argmax.ctypes.data),
            tp_size,
            m,
            org_vocab_size,
            s_cap,
        )
        self.assertEqual(rc, 0)

        logits_out = np.full((m, org_vocab_size), -np.inf, dtype=np.float32)
        ovf_scatter = np.zeros((1,), dtype=np.int32)
        rc = lib.host_cert2_scatter_survivors_checked(
            ctypes.c_void_p(gathered_pkts.ctypes.data),
            ctypes.c_void_p(logits_out.ctypes.data),
            ctypes.c_void_p(ovf_scatter.ctypes.data),
            tp_size,
            m,
            org_vocab_size,
            s_cap,
        )
        self.assertEqual(rc, 0)
        self.assertEqual(int(ovf_argmax[0]), int(ovf_scatter[0]))

        if int(ovf_scatter[0]) != 0:
            # Rank-symmetric deterministic fallback to exact `bf12_csr_gemv` (`exact_full_logits`):
            logits_out = exact_full_logits.copy()
            argmax_out = np.argmax(exact_full_logits, axis=-1).astype(np.int64)
            max_logit_out = np.max(exact_full_logits, axis=-1).astype(np.float32)

        ub_concat = np.concatenate(
            [ub_per_rank[r][:, : packed_shards[r][5]] for r in range(tp_size)],
            axis=-1,
        )
        return logits_out, argmax_out, max_logit_out, ub_concat, int(ovf_scatter[0])

    def test_tc_smem_bank_conflict_freedom_and_philox_parity(self) -> None:
        """Prove 0 shared-memory bank conflicts for 36-word stride and Philox4x32-10 bit-identity."""
        assert self._lib is not None
        self.assertEqual(self._lib.host_verify_tc_smem_bank_freedom(), 0)

        rng = np.random.default_rng(20261229)
        cols = np.arange(0, 512, dtype=np.int32)
        for seed in (0, 1, 42, -987654321012345, int(rng.integers(0, 2**62))):
            for pos in (0, 1, 17, 4096, 1048575):
                py_ws = int(reference_philox_randint64(seed, pos))
                cpp_ws = int(self._lib.host_philox_randint64(seed, pos))
                self.assertEqual(py_ws, cpp_ws)
                py_vec = reference_philox_randint32_vec(np.uint32(py_ws), cols)
                for idx in (0, 1, 7, 63, 128, 255, 511):
                    cpp_w = int(self._lib.host_philox_randint32(np.uint32(py_ws), int(cols[idx])))
                    self.assertEqual(int(py_vec[idx]), cpp_w)

    def test_full_vocab_tp3_87424_and_tp4_65536_tc_cert2_zero_ulp_m1_to_64(self) -> None:
        """Prove 0 false negatives & 0-ULP bitwise match across M in {1,4,5,12,16,24,48,64} on full TP=3 (87,424/rank) & TP=4 (65,536/rank)."""
        assert self._lib is not None
        lib = self._lib
        org_vocab = 262_144
        k = 256  # G = 2 x 128-col groups (exercises full 2-stage ping-pong BK=128 pipeline across full 262,144 vocab)
        g = k // 128
        m_widths = (1, 4, 5, 12, 16, 24, 48, 64)

        torch.manual_seed(20261229)
        # Realistic LLM lm_head logit dynamic range (std ~ 4.6 -> top logits ~ 20..24) + signed outliers so greedy, min_p & Coupled Gumbel exercise tight races without white-noise flat-spectrum overflow:
        w_full_bf16 = (torch.randn((org_vocab, k), dtype=torch.float32) * 0.25).to(torch.bfloat16)
        # Inject exact tie pairs across shard boundaries to verify deterministic lowest-gid tie-breaking:
        w_full_bf16[87_424] = w_full_bf16[17]
        w_full_bf16[196_608] = w_full_bf16[17]
        x_max_bf16 = (torch.randn((64, k), dtype=torch.float32) * 1.15).to(torch.bfloat16)
        # Make row 3 align strongly with weight row 17 (creating an exact 3-shard tie at gids 17, 87424, 196608!):
        x_max_bf16[3] = (w_full_bf16[17].to(torch.float32) * 6.0).to(torch.bfloat16)

        w_full_u16 = np.ascontiguousarray(w_full_bf16.view(torch.uint16).numpy())
        x_max_u16 = np.ascontiguousarray(x_max_bf16.view(torch.uint16).numpy())

        exact_all = np.empty((64, org_vocab), dtype=np.float32)
        rc = lib.host_exact_warp32_gemm(
            ctypes.c_void_p(x_max_u16.ctypes.data),
            ctypes.c_void_p(w_full_u16.ctypes.data),
            ctypes.c_void_p(exact_all.ctypes.data),
            64,
            org_vocab,
            k,
        )
        self.assertEqual(rc, 0)

        geometries = (
            # Uneven TP=3: 87,424 rows/rank (262,272 padded, 128 padding rows on Rank 2 -> n_valid=87,296)
            ("tp3", 3, 87_424),
            # Even TP=4: 65,536 rows/rank (262,144 exact)
            ("tp4", 4, 65_536),
        )

        total_logits_checked = 0
        for shape_label, tp_size, shard_n in geometries:
            w_shards_u16: list[np.ndarray] = []
            packed_shards: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]] = []
            for r in range(tp_size):
                v_start = r * shard_n
                n_valid = max(0, min(shard_n, org_vocab - v_start))
                w_sh = np.zeros((shard_n, k), dtype=np.uint16)
                if n_valid > 0:
                    w_sh[:n_valid] = w_full_u16[v_start : v_start + n_valid]
                else:  # pragma: no cover
                    pass
                if n_valid < shard_n:
                    # Put large non-zero garbage in Rank-2 padding rows to prove `n_valid` masks them out 100%!
                    w_sh[n_valid:] = np.uint16(0x4120)  # +10.0 in BF16

                q_w = np.empty((shard_n, k), dtype=np.int8)
                s_w = np.empty((shard_n, g), dtype=np.float32)
                rw_err = np.empty((shard_n, g), dtype=np.float32)
                rw_hat = np.empty((shard_n, g), dtype=np.float32)
                rc = lib.host_cert2_pack_weights(
                    ctypes.c_void_p(w_sh.ctypes.data),
                    shard_n,
                    k,
                    ctypes.c_void_p(q_w.ctypes.data),
                    ctypes.c_void_p(s_w.ctypes.data),
                    ctypes.c_void_p(rw_err.ctypes.data),
                    ctypes.c_void_p(rw_hat.ctypes.data),
                )
                self.assertEqual(rc, 0)
                w_shards_u16.append(w_sh)
                packed_shards.append((q_w, s_w, rw_err, rw_hat, v_start, n_valid))

            for m in m_widths:
                x_sub = np.ascontiguousarray(x_max_u16[:m])
                exact_sub = exact_all[:m]
                s_cap = cert2_effective_survivor_cap(m, tp_size)

                # 1. Greedy (`T = 0`) + raw UB soundness proof across all M * 262,144 cells:
                exp_idx_g = np.zeros((m,), dtype=np.int64)
                temps_g = np.zeros((1,), dtype=np.float32)
                minp_g = np.zeros((1,), dtype=np.float32)
                _, argmax_g, max_val_g, ub_g, ovf_g = self._run_tp_cert2_harness(
                    w_shards_u16=w_shards_u16,
                    packed_shards=packed_shards,
                    x_u16=x_sub,
                    exact_full_logits=exact_sub,
                    exp_idx=exp_idx_g,
                    temps=temps_g,
                    min_ps=minp_g,
                    seeds=None,
                    positions=None,
                    org_vocab_size=org_vocab,
                    s_cap=s_cap,
                )
                self.assertEqual(ovf_g, 0, f"{shape_label} M={m} unexpectedly overflowed on greedy")
                # Prove UB[m, v] >= exact_logit[m, v] across EVERY single cell (`0` interval violations):
                self.assertTrue(
                    bool(np.all(ub_g >= exact_sub)),
                    f"{shape_label} M={m} UB violated exact FP32 logit!",
                )
                ref_argmax = np.argmax(exact_sub, axis=-1).astype(np.int64)
                ref_max_val = np.max(exact_sub, axis=-1).astype(np.float32)
                np.testing.assert_array_equal(argmax_g, ref_argmax)
                np.testing.assert_array_equal(max_val_g.view(np.uint32), ref_max_val.view(np.uint32))
                if m >= 4:
                    # Row 3 had an exact 3-shard tie at gids (17, 87424, 196608) -> must pick lowest gid 17!
                    self.assertEqual(int(argmax_g[3]), 17)
                total_logits_checked += m * org_vocab

                # 2. Mixed Greedy + `min_p > 0` (`T=1.0, min_p=0.05` and `T=0.8, min_p=0.02`) 0-ULP post-min_p proof:
                temps_mp = np.array([0.0, 1.0, 0.8, 1.0], dtype=np.float32)
                minps_mp = np.array([0.0, 0.05, 0.02, 0.01], dtype=np.float32)
                exp_idx_mp = (np.arange(m, dtype=np.int64) % 4).astype(np.int64)
                logits_mp, _, _, _, ovf_mp = self._run_tp_cert2_harness(
                    w_shards_u16=w_shards_u16,
                    packed_shards=packed_shards,
                    x_u16=x_sub,
                    exact_full_logits=exact_sub,
                    exp_idx=exp_idx_mp,
                    temps=temps_mp,
                    min_ps=minps_mp,
                    seeds=None,
                    positions=None,
                    org_vocab_size=org_vocab,
                    s_cap=s_cap,
                )
                self.assertEqual(ovf_mp, 0, f"{shape_label} M={m} unexpectedly overflowed on min_p")
                for row_m in range(m):
                    req_r = int(exp_idx_mp[row_m])
                    t_v = float(temps_mp[req_r])
                    mp_v = float(minps_mp[req_r])
                    if t_v <= 0.0:
                        self.assertEqual(
                            int(np.argmax(logits_mp[row_m])),
                            int(ref_argmax[row_m]),
                        )
                        self.assertEqual(
                            int(np.max(logits_mp[row_m]).view(np.uint32)),
                            int(ref_max_val[row_m].view(np.uint32)),
                        )
                    else:
                        # True post-min_p filter in FP32 (`logit / T >= max_logit / T + log(min_p)`):
                        scaled_ref = (exact_sub[row_m] / np.float32(t_v)).astype(np.float32)
                        thresh = np.float32(np.max(scaled_ref) + np.float32(np.log(mp_v)))
                        true_keep = scaled_ref >= thresh
                        # ZERO FALSE NEGATIVES: every true survivor must NOT be -inf in `logits_mp`
                        # and must match `exact_sub` 0-ULP (`uint32` bit-exact)!
                        self.assertTrue(
                            bool(np.all(np.isfinite(logits_mp[row_m, true_keep]))),
                            f"{shape_label} M={m} row={row_m} had a min_p false negative!",
                        )
                        np.testing.assert_array_equal(
                            logits_mp[row_m, true_keep].view(np.uint32),
                            exact_sub[row_m, true_keep].view(np.uint32),
                        )
                        # After applying the same min_p mask, all 262,144 columns are 0-ULP bitwise identical:
                        post_ref = np.where(true_keep, exact_sub[row_m], np.float32(-np.inf))
                        scaled_got = (logits_mp[row_m] / np.float32(t_v)).astype(np.float32)
                        post_got = np.where(scaled_got >= thresh, logits_mp[row_m], np.float32(-np.inf))
                        np.testing.assert_array_equal(
                            post_got.view(np.uint32),
                            post_ref.view(np.uint32),
                        )

                # 3. Coupled Gumbel-Max (`T > 0, min_p = 0.0` with Philox4x32-10 `(seed, pos)`) 0-ULP winner proof:
                temps_cg = np.array([0.0, 1.0, 0.7, 1.2], dtype=np.float32)
                minps_cg = np.array([0.0, 0.0, 0.0, 0.05], dtype=np.float32)  # mixed greedy + Coupled Gumbel + min_p!
                seeds_cg = np.array([101, 20261229, 999991, 77777], dtype=np.int64)
                pos_cg = (np.arange(m, dtype=np.int64) + 500).astype(np.int64)
                logits_cg, _, _, _, ovf_cg = self._run_tp_cert2_harness(
                    w_shards_u16=w_shards_u16,
                    packed_shards=packed_shards,
                    x_u16=x_sub,
                    exact_full_logits=exact_sub,
                    exp_idx=exp_idx_mp,
                    temps=temps_cg,
                    min_ps=minps_cg,
                    seeds=seeds_cg,
                    positions=pos_cg,
                    org_vocab_size=org_vocab,
                    s_cap=s_cap,
                )
                self.assertEqual(ovf_cg, 0)
                all_gids = np.arange(org_vocab, dtype=np.int32)
                for row_m in range(m):
                    req_r = int(exp_idx_mp[row_m])
                    t_v = float(temps_cg[req_r])
                    mp_v = float(minps_cg[req_r])
                    if t_v <= 0.0:
                        self.assertEqual(int(np.argmax(logits_cg[row_m])), int(ref_argmax[row_m]))
                    elif mp_v <= 0.0:
                        ws = reference_philox_randint64(int(seeds_cg[req_r]), int(pos_cg[row_m]))
                        g_noise = reference_philox_gumbel_noise(ws, all_gids)
                        ref_scores = (exact_sub[row_m] / np.float32(t_v) + g_noise).astype(np.float32)
                        got_scores = (logits_cg[row_m] / np.float32(t_v) + g_noise).astype(np.float32)
                        ref_win = int(np.argmax(ref_scores))
                        got_win = int(np.argmax(got_scores))
                        self.assertEqual(got_win, ref_win, f"{shape_label} M={m} row={row_m} Coupled Gumbel winner mismatch")
                        self.assertEqual(
                            int(logits_cg[row_m, got_win].view(np.uint32)),
                            int(exact_sub[row_m, ref_win].view(np.uint32)),
                        )

        self.assertGreaterEqual(total_logits_checked, 91_226_112)

    def test_full_k5632_g44_nemo_dim_and_deterministic_overflow_fallback(self) -> None:
        """Verify full NemoChonk K=5,632 (G=44 groups) across M in {1,4,5,12,16,24,48,64} + rank-asymmetric overflow fallback."""
        assert self._lib is not None
        lib = self._lib
        k = 5632
        g = k // 128  # 44 groups
        shard_n = 384
        tp_size = 3
        org_vocab = tp_size * shard_n - 128  # 1,024 valid + 128 Rank-2 padding rows!

        torch.manual_seed(424242)
        w_full = (torch.randn((org_vocab, k), dtype=torch.float32) * 0.04).to(torch.bfloat16)
        x_all = (torch.randn((64, k), dtype=torch.float32) * 0.5).to(torch.bfloat16)
        # Row 0 = all-zeros activation -> every weight row ties at logit 0.0 -> forces deterministic overflow when s_cap < shard_n!
        x_all[0].zero_()

        w_u16 = np.ascontiguousarray(w_full.view(torch.uint16).numpy())
        x_u16 = np.ascontiguousarray(x_all.view(torch.uint16).numpy())
        exact_all = np.empty((64, org_vocab), dtype=np.float32)
        self.assertEqual(
            lib.host_exact_warp32_gemm(
                ctypes.c_void_p(x_u16.ctypes.data),
                ctypes.c_void_p(w_u16.ctypes.data),
                ctypes.c_void_p(exact_all.ctypes.data),
                64,
                org_vocab,
                k,
            ),
            0,
        )

        w_shards_u16: list[np.ndarray] = []
        packed_shards: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]] = []
        ref_py_shards = []
        for r in range(tp_size):
            v_start = r * shard_n
            n_valid = max(0, min(shard_n, org_vocab - v_start))
            w_sh_bf16 = torch.zeros((shard_n, k), dtype=torch.bfloat16)
            if n_valid > 0:
                w_sh_bf16[:n_valid] = w_full[v_start : v_start + n_valid]
            if n_valid < shard_n:
                w_sh_bf16[n_valid:] = 7.5
            ref_py_shards.append(
                reference_pack_cert2_shard(w_sh_bf16, vocab_start=v_start, n_valid=n_valid)
            )
            w_sh_u16 = np.ascontiguousarray(w_sh_bf16.view(torch.uint16).numpy())
            q_w = np.empty((shard_n, k), dtype=np.int8)
            s_w = np.empty((shard_n, g), dtype=np.float32)
            rw_err = np.empty((shard_n, g), dtype=np.float32)
            rw_hat = np.empty((shard_n, g), dtype=np.float32)
            self.assertEqual(
                lib.host_cert2_pack_weights(
                    ctypes.c_void_p(w_sh_u16.ctypes.data),
                    shard_n,
                    k,
                    ctypes.c_void_p(q_w.ctypes.data),
                    ctypes.c_void_p(s_w.ctypes.data),
                    ctypes.c_void_p(rw_err.ctypes.data),
                    ctypes.c_void_p(rw_hat.ctypes.data),
                ),
                0,
            )
            # C++17 weight packer must match Python reference_pack_cert2_shard 0-ULP:
            np.testing.assert_array_equal(q_w, ref_py_shards[-1].q_w)
            np.testing.assert_array_equal(s_w.view(np.uint32), ref_py_shards[-1].s_w.view(np.uint32))
            np.testing.assert_array_equal(rw_err.view(np.uint32), ref_py_shards[-1].rw_err.view(np.uint32))
            np.testing.assert_array_equal(rw_hat.view(np.uint32), ref_py_shards[-1].rw_hat_norm.view(np.uint32))
            w_shards_u16.append(w_sh_u16)
            packed_shards.append((q_w, s_w, rw_err, rw_hat, v_start, n_valid))

        # 1. With s_cap = 64 (< 384), row 0 (zero vector -> 384 survivors on rank 0) MUST trigger deterministic overflow fallback:
        for m in (1, 4, 5, 12, 16, 24, 48, 64):
            exp_idx = np.zeros((m,), dtype=np.int64)
            temps = np.array([1.0], dtype=np.float32)
            min_ps = np.array([0.05], dtype=np.float32)
            logits_fb, argmax_fb, _, _, ovf_flag = self._run_tp_cert2_harness(
                w_shards_u16=w_shards_u16,
                packed_shards=packed_shards,
                x_u16=np.ascontiguousarray(x_u16[:m]),
                exact_full_logits=exact_all[:m],
                exp_idx=exp_idx,
                temps=temps,
                min_ps=min_ps,
                seeds=None,
                positions=None,
                org_vocab_size=org_vocab,
                s_cap=64,
            )
            self.assertEqual(ovf_flag, 1, f"Expected overflow fallback at M={m}")
            np.testing.assert_array_equal(logits_fb.view(np.uint32), exact_all[:m].view(np.uint32))
            np.testing.assert_array_equal(argmax_fb, np.argmax(exact_all[:m], axis=-1))

        # 2. Non-zero rows `x_all[1:64]` (plus row 63 duplicated to 64 rows) at s_cap=512: zero overflow across M in {1,4,5,12,16,24,48,64}:
        x_nz_bf16 = torch.cat([x_all[1:], x_all[1:2]], dim=0)
        x_nz_u16 = np.ascontiguousarray(x_nz_bf16.view(torch.uint16).numpy())
        exact_nz = np.concatenate([exact_all[1:], exact_all[1:2]], axis=0)
        for m in (1, 4, 5, 12, 16, 24, 48, 64):
            exp_idx = np.zeros((m,), dtype=np.int64)
            temps = np.array([0.0], dtype=np.float32)
            min_ps = np.array([0.0], dtype=np.float32)
            _, argmax_ok, max_ok, ub_ok, ovf_ok = self._run_tp_cert2_harness(
                w_shards_u16=w_shards_u16,
                packed_shards=packed_shards,
                x_u16=np.ascontiguousarray(x_nz_u16[:m]),
                exact_full_logits=exact_nz[:m],
                exp_idx=exp_idx,
                temps=temps,
                min_ps=min_ps,
                seeds=None,
                positions=None,
                org_vocab_size=org_vocab,
                s_cap=512,
            )
            self.assertEqual(ovf_ok, 0)
            self.assertTrue(bool(np.all(ub_ok >= exact_nz[:m])))
            np.testing.assert_array_equal(argmax_ok, np.argmax(exact_nz[:m], axis=-1))
            np.testing.assert_array_equal(max_ok.view(np.uint32), np.max(exact_nz[:m], axis=-1).view(np.uint32))

        # 3. Also cross-check Python `reference_coupled_gumbel_screen_and_gather_tp` at K=5,632:
        cg_logits, cg_winners, cg_stats = reference_coupled_gumbel_screen_and_gather_tp(
            x_nz_bf16[:16],
            ref_py_shards,
            [0.9] * 16,
            [12345 + i for i in range(16)],
            [100 + i for i in range(16)],
            org_vocab_size=org_vocab,
            s_cap=512,
        )
        self.assertFalse(cg_stats["overflow"])
        all_gids = np.arange(org_vocab, dtype=np.int32)
        for row_m in range(16):
            ws = reference_philox_randint64(12345 + row_m, 100 + row_m)
            gn = reference_philox_gumbel_noise(ws, all_gids)
            true_win = int(np.argmax((exact_nz[row_m] / np.float32(0.9) + gn).astype(np.float32)))
            self.assertEqual(int(cg_winners[row_m]), true_win)
            self.assertEqual(
                int(cg_logits[row_m, true_win].view(np.uint32)),
                int(exact_nz[row_m, true_win].view(np.uint32)),
            )

    def test_sparknet_rdma_allgather_packet_budget_across_shapes_and_m1_to_64(self) -> None:
        """Prove `gathered_pkt` (`[tp_size, 1 + M + M * s_eff]` int64) fits inside SparkNet RDMA across every recipe shape & M=1..64."""
        doc = json.loads((REPO_ROOT / "config" / "cluster.json").read_text(encoding="utf-8"))
        old_ag = os.environ.get("SPARKNET_ROCE_ALLGATHER_MAX_BYTES")
        try:
            for shape_name in sorted(doc["shapes"]):
                resolved = recipe.resolve(doc, shape_name)
                tp_size = int(resolved["serve_args"][resolved["serve_args"].index("--tensor-parallel-size") + 1])
                env = resolved["environment"]
                self.assertEqual(env["VLLM_NEMOCHONK_CERT2_MAX_M"], "64")
                budget = int(env.get("SPARKNET_ROCE_ALLGATHER_MAX_BYTES", str(2 << 20)))
                os.environ["SPARKNET_ROCE_ALLGATHER_MAX_BYTES"] = str(budget)
                for m in range(1, 65):
                    s_eff = cert2_effective_survivor_cap(m, tp_size)
                    self.assertGreaterEqual(s_eff, 32)
                    lb_gather_bytes = tp_size * m * 4
                    pkt_gather_bytes = tp_size * (1 + m + m * s_eff) * 8
                    self.assertLessEqual(lb_gather_bytes, 2048)
                    self.assertLessEqual(
                        pkt_gather_bytes,
                        budget,
                        f"{shape_name} (TP={tp_size}) M={m} s_eff={s_eff} exceeded SparkNet RDMA budget {budget}",
                    )
        finally:
            if old_ag is None:
                os.environ.pop("SPARKNET_ROCE_ALLGATHER_MAX_BYTES", None)
            else:
                os.environ["SPARKNET_ROCE_ALLGATHER_MAX_BYTES"] = old_ag

    def test_earned_draft_depth_streak_promotion_and_immediate_demotion(self) -> None:
        """Prove `2 -> 2 -> 3` promotion after 2 full acceptances and immediate `3 -> 2` demotion on partial rejection or `>2` reqs."""
        old_vals = {
            k: os.environ.pop(k, None)
            for k in (
                "VLLM_NEMOCHONK_EARNED_DRAFT_DEPTH",
                "VLLM_NEMOCHONK_EARNED_DRAFT_SHORT",
                "VLLM_NEMOCHONK_EARNED_DRAFT_LONG",
                "VLLM_NEMOCHONK_EARNED_DRAFT_STREAK",
                "VLLM_NEMOCHONK_EARNED_DRAFT_MAX_REQS",
                "VLLM_NEMOCHONK_EOS_DRAFT_STOP",
            )
        }
        try:
            self.assertTrue(is_earned_draft_depth_enabled())
            self.assertEqual(earned_draft_short(), 2)
            self.assertEqual(earned_draft_long(), 3)
            self.assertEqual(earned_draft_streak(), 2)
            self.assertEqual(earned_draft_max_reqs(), 2)
            self.assertTrue(is_eos_draft_stop_enabled())
            self.assertEqual(short_block(3), 2)
            self.assertEqual(decode_rows(1, 3), 4)
            self.assertEqual(decode_rows(2, 3), 8)
            self.assertEqual(decode_rows(3, 3), 9)
            self.assertEqual(decode_rows(16, 3), 48)

            dd = DraftDepth()
            # Initial step starts at 2:
            self.assertEqual(dd.choose(["req-a"]), 2)
            self.assertEqual(dd.offered("req-a"), 2)

            # 1st full-block acceptance (2 of 2): streak=1 -> NEXT step MUST stay at 2 (`2 -> 2`)!
            dd.observe("req-a", 2)
            self.assertEqual(dd.streak("req-a"), 1)
            self.assertEqual(dd.choose(["req-a"]), 2)

            # Partial rejection on 2nd step (1 of 2 accepted): resets streak to 0!
            dd.observe("req-a", 1)
            self.assertEqual(dd.streak("req-a"), 0)
            self.assertEqual(dd.choose(["req-a"]), 2)

            # Now 2 consecutive full-block acceptances (`2 -> 2 -> 3`!):
            dd.observe("req-a", 2)
            self.assertEqual(dd.choose(["req-a"]), 2)
            dd.observe("req-a", 2)
            self.assertEqual(dd.streak("req-a"), 2)
            self.assertEqual(dd.choose(["req-a"]), 3)
            self.assertEqual(dd.offered("req-a"), 3)

            # Sustains 3 when all 3 drafts are accepted:
            dd.observe("req-a", 3)
            self.assertEqual(dd.streak("req-a"), 3)
            self.assertEqual(dd.choose(["req-a"]), 3)

            # Dual-stream (`2 <= max_long_requests`): one streaking request brings the 2-stream batch to 3:
            self.assertEqual(dd.choose(["req-a", "req-b"]), 3)
            self.assertEqual(dd.offered("req-b"), 3)

            # Concurrency > 2 (`3` requests): immediately clamps batch to `2` (`3 -> 2`) while keeping `req-a`'s earned streak!
            self.assertEqual(dd.choose(["req-a", "req-b", "req-c"]), 2)
            self.assertEqual(dd.offered("req-a"), 2)
            # When `req-b` and `req-c` finish, `req-a` immediately resumes `3`:
            self.assertEqual(dd.choose(["req-a"]), 3)

            # Partial rejection while at `MTP = 3` (`2` of `3` accepted = 3rd draft rejected!):
            # MUST immediately demote `3 -> 2`!
            dd.observe("req-a", 2)
            self.assertEqual(dd.streak("req-a"), 0)
            self.assertEqual(dd.choose(["req-a"]), 2)

            # Re-earn 3, then test `0` accepted and `forget()`:
            dd.observe("req-a", 2)
            self.assertEqual(dd.choose(["req-a"]), 2)
            dd.observe("req-a", 2)
            self.assertEqual(dd.choose(["req-a"]), 3)
            dd.forget("req-a")
            self.assertEqual(dd.streak("req-a"), 0)
            self.assertEqual(dd.offered("req-a"), 2)
            self.assertEqual(dd.choose(["req-a"]), 2)
        finally:
            for k, v in old_vals.items():
                if v is not None:
                    os.environ[k] = v

    def test_vllm_scheduler_async_queue_and_eos_draft_stop_zero_ulp_invariance(self) -> None:
        """Verify Scheduler / AsyncScheduler hooks, CUDA-graph query_len registration, EOS early draft stop, and 0-ULP rejection invariance."""
        import spark_nemochonk.cert2_lmhead as c2_mod
        import spark_nemochonk.draft_depth as dd_mod

        # 1. `run_sequential_draft_steps_with_eos_stop` + `0-ULP` probabilistic & greedy rejection invariance:
        eos_id = 2
        vocab_size = 64
        draft_tokens = torch.zeros((2, 3), dtype=torch.int64)
        draft_logits = torch.zeros((4, 3, vocab_size), dtype=torch.float32)
        idx_map = torch.tensor([1, 3], dtype=torch.int64)

        # Case A: Single-stream (`num_reqs = 1`), drafter emits `eos_id` on step 0 -> executes ONLY 1 MTP pass (skips steps 1 & 2)!
        calls_a: list[int] = []

        def step_a(s: int) -> torch.Tensor:
            calls_a.append(s)
            draft_logits[idx_map[:1], s] = torch.linspace(-2.0, 2.0, vocab_size)
            return torch.tensor([eos_id if s == 0 else 19], dtype=torch.int64)

        out_a, ran_a = run_sequential_draft_steps_with_eos_stop(
            step_a,
            num_reqs=1,
            num_speculative_tokens=3,
            eos_token_ids=eos_id,
            draft_tokens=draft_tokens,
            draft_logits=draft_logits,
            idx_mapping=idx_map[:1],
        )
        self.assertEqual(ran_a, 1)
        self.assertEqual(calls_a, [0])
        np.testing.assert_array_equal(out_a.numpy(), np.array([[eos_id, eos_id, eos_id]], dtype=np.int64))
        # Skipped columns 1 & 2 must form exact valid probability distributions `sum_v exp(draft_logits) == 1.0` (`q(eos) == 1.0`):
        for col in (1, 2):
            probs_col = torch.softmax(draft_logits[1, col], dim=-1)
            self.assertEqual(float(probs_col[eos_id].item()), 1.0)
            self.assertEqual(float(probs_col.sum().item()), 1.0)

        # Case B: Single-stream (`num_reqs = 1`), drafter emits non-EOS on step 0 and `eos_id` on step 1 -> executes 2 passes (skips step 2)!
        calls_b: list[int] = []

        def step_b(s: int) -> torch.Tensor:
            calls_b.append(s)
            return torch.tensor([11 if s == 0 else (eos_id if s == 1 else 29)], dtype=torch.int64)

        out_b, ran_b = run_sequential_draft_steps_with_eos_stop(
            step_b,
            num_reqs=1,
            num_speculative_tokens=3,
            eos_token_ids=[eos_id, 99],
            draft_tokens=draft_tokens,
        )
        self.assertEqual(ran_b, 2)
        self.assertEqual(calls_b, [0, 1])
        np.testing.assert_array_equal(out_b.numpy(), np.array([[11, eos_id, eos_id]], dtype=np.int64))

        # Case C: `ignore_eos=True` -> MUST NOT stop early (executes all 3 passes):
        calls_c: list[int] = []
        out_c, ran_c = run_sequential_draft_steps_with_eos_stop(
            lambda s: (calls_c.append(s) or torch.tensor([eos_id], dtype=torch.int64)),
            num_reqs=1,
            num_speculative_tokens=3,
            eos_token_ids=eos_id,
            draft_tokens=draft_tokens,
            ignore_eos_flags=[True],
        )
        self.assertEqual(ran_c, 3)
        self.assertEqual(calls_c, [0, 1, 2])
        self.assertEqual(tuple(out_c.shape), (1, 3))

        # Mathematical `0-ULP` Target Distribution Invariance Proof for One-Hot Point-Mass Proposal `q = delta_eos`:
        # For ANY target distribution `p` on `{0..V-1}` and ANY proper proposal `q`, speculative rejection sampling
        # accepts `d ~ q` with prob `min(1, p(d)/q(d))` and otherwise resamples from `(p - q)_+ / sum_v (p(v) - q(v))_+`.
        # With `q(eos) = 1, q(v != eos) = 0`:
        # - `d = eos` with prob `1`; accepted with prob `min(1, p(eos) / 1) = p(eos)`.
        # - Rejected with prob `1 - p(eos)`; residual `(p(v) - q(v))_+` is `0` at `v = eos` and `p(v)` for `v != eos`,
        #   normalizing to `p(v) / (1 - p(eos))` -> marginal probability of every token `v in 0..V-1` is `(1 - p(eos)) * p(v)/(1 - p(eos)) = p(v)`
        #   (and `p(eos)` for `v = eos`) == `p(v)` IDENTICALLY!
        torch.manual_seed(7)
        raw_target_logits = torch.randn((vocab_size,), dtype=torch.float64)
        p_target = torch.softmax(raw_target_logits, dim=-1)
        q_onehot = torch.zeros_like(p_target)
        q_onehot[eos_id] = 1.0
        accept_prob = min(1.0, float(p_target[eos_id] / q_onehot[eos_id]))
        residual = torch.clamp(p_target - q_onehot, min=0.0)
        marginal = accept_prob * q_onehot + (1.0 - accept_prob) * (residual / residual.sum())
        np.testing.assert_allclose(marginal.numpy(), p_target.numpy(), rtol=0.0, atol=1e-15)

        # 2. Test vLLM V1 `VllmConfig`, `Scheduler` / `AsyncScheduler` (2-step async pipeline),
        # `AutoRegressiveSpeculator` EOS stop hook, and `CERT=2` Coupled Gumbel-Max runner context propagation:
        saved_mods: dict[str, Any] = {}
        mod_names = (
            "vllm",
            "vllm.config",
            "vllm.config.vllm",
            "vllm.v1",
            "vllm.v1.core",
            "vllm.v1.core.sched",
            "vllm.v1.core.sched.scheduler",
            "vllm.v1.worker",
            "vllm.v1.worker.gpu",
            "vllm.v1.worker.gpu.model_runner",
            "vllm.v1.worker.gpu.spec_decode",
            "vllm.v1.worker.gpu.spec_decode.autoregressive",
            "vllm.v1.worker.gpu.spec_decode.autoregressive.speculator",
            "vllm.v1.worker.gpu.spec_decode.eagle",
            "vllm.v1.worker.gpu.spec_decode.eagle.speculator",
            "vllm.model_executor",
            "vllm.model_executor.layers",
            "vllm.model_executor.layers.logits_processor",
        )
        for name in mod_names:
            saved_mods[name] = sys.modules.get(name)

        try:
            class FakeVllmConfig:
                def __init__(self, num_spec: int, max_seqs: int) -> None:
                    self.speculative_config = SimpleNamespace(num_speculative_tokens=num_spec)
                    self.scheduler_config = SimpleNamespace(max_num_seqs=max_seqs)

                def get_decode_cudagraph_query_lens(self, decode_query_len: int) -> dict[int, int]:
                    return {decode_query_len: self.scheduler_config.max_num_seqs}

            class FakeRequest:
                def __init__(self, request_id: str) -> None:
                    self.request_id = request_id
                    self.spec_token_ids: list[int] = []
                    self.num_stale_output_tokens = 0
                    self._finished = False

                def is_finished(self) -> bool:
                    return self._finished

            class FakeScheduler:
                def __init__(self, num_spec_tokens: int = 3, max_seqs: int = 16) -> None:
                    self.num_spec_tokens = num_spec_tokens
                    self.num_sampled_tokens_per_step = 1
                    self.scheduler_config = SimpleNamespace(max_num_seqs=max_seqs)
                    self.dynamic_sd_lookup = None
                    self.running: list[FakeRequest] = []
                    self.waiting: list[FakeRequest] = []
                    self.requests: dict[str, FakeRequest] = {}

                def add_running(self, req_id: str) -> FakeRequest:
                    r = FakeRequest(req_id)
                    self.running.append(r)
                    self.requests[req_id] = r
                    return r

                def _update_after_schedule(self, scheduler_output: Any) -> None:
                    pass

                def schedule(self) -> Any:
                    num_sched: dict[str, int] = {}
                    spec_sched: dict[str, list[int]] = {}
                    for r in self.running:
                        num_sched[r.request_id] = 1 + len(r.spec_token_ids)
                        if r.spec_token_ids:
                            spec_sched[r.request_id] = list(r.spec_token_ids)
                    out = SimpleNamespace(
                        num_scheduled_tokens=num_sched,
                        scheduled_spec_decode_tokens=spec_sched,
                        num_spec_tokens_to_schedule=self.num_spec_tokens,
                    )
                    self._update_after_schedule(out)
                    return out

                def update_from_output(self, scheduler_output: Any, model_runner_output: Any) -> str:
                    return "ok"

                def _free_request(self, request: FakeRequest) -> None:
                    self.requests.pop(request.request_id, None)
                    if request in self.running:
                        self.running.remove(request)

            class FakeAsyncScheduler(FakeScheduler):
                def _update_after_schedule(self, scheduler_output: Any) -> None:
                    super()._update_after_schedule(scheduler_output)
                    placeholders = [-1] * int(scheduler_output.num_spec_tokens_to_schedule)
                    for r in self.running:
                        if r.request_id in scheduler_output.num_scheduled_tokens:
                            r.spec_token_ids = list(placeholders)

            class FakeAutoRegressiveSpeculator:
                def __init__(self, eos_id_val: int) -> None:
                    self.num_speculative_steps = 3
                    self.vllm_config = SimpleNamespace(
                        model_config=SimpleNamespace(
                            hf_text_config=SimpleNamespace(eos_token_id=eos_id_val)
                        )
                    )
                    self.draft_tokens = torch.zeros((8, 3), dtype=torch.int64)
                    self.draft_logits = torch.zeros((8, 3, 32), dtype=torch.float32)
                    self.emitted_by_step = [10, 20, 30]
                    self.forward_steps_executed: list[int] = []

                def on_prefill_end(self, num_reqs: int) -> None:
                    pass

                def sample_draft(self, step_idx: int, num_reqs: int) -> torch.Tensor:
                    tok = int(self.emitted_by_step[step_idx])
                    return torch.full((num_reqs,), tok, dtype=torch.int64)

                def propose(
                    self,
                    input_batch: Any,
                    *args: Any,
                    num_speculative_tokens: int | None = None,
                    dummy_run: bool = False,
                    last_sampled: torch.Tensor | None = None,
                    **kwargs: Any,
                ) -> torch.Tensor:
                    k_steps = self.num_speculative_steps if num_speculative_tokens is None else num_speculative_tokens
                    n_r = int(input_batch.num_reqs)
                    self.forward_steps_executed = [0]
                    d0 = self.sample_draft(0, n_r)
                    self.draft_tokens[:n_r, 0] = d0
                    self.on_prefill_end(n_r)
                    if k_steps <= 1:
                        return self.draft_tokens[:n_r, :k_steps]
                    for s in range(1, k_steps):
                        self.forward_steps_executed.append(s)
                        ds = self.sample_draft(s, n_r)
                        self.draft_tokens[:n_r, s] = ds
                    return self.draft_tokens[:n_r, :k_steps]

            captured_coupled_ctx: list[Any] = []

            class FakeRunner:
                def __init__(self) -> None:
                    self.speculator = None
                    self.rejection_sampler = None
                    self.sampler = SimpleNamespace(
                        compute_nans=False,
                        return_sampling_mask=False,
                        use_fp64_gumbel=False,
                        get_logprobs_dims=lambda _idx: None,
                        trace_replay_state=None,
                        logits_processors=(),
                        thinking_budget_state=None,
                        sampling_states=SimpleNamespace(
                            temperature=SimpleNamespace(
                                np=np.array([0.8, 0.0], dtype=np.float32),
                                gpu=torch.tensor([0.8, 0.0], dtype=torch.float32),
                            ),
                            min_p=SimpleNamespace(
                                np=np.array([0.0, 0.0], dtype=np.float32),
                                gpu=torch.tensor([0.0, 0.0], dtype=torch.float32),
                            ),
                            seeds=SimpleNamespace(
                                gpu=torch.tensor([4242, 99], dtype=torch.int64),
                            ),
                            top_k=SimpleNamespace(np=np.array([0, 0], dtype=np.int32)),
                            top_p=SimpleNamespace(np=np.array([1.0, 1.0], dtype=np.float32)),
                        ),
                    )

                def sample(self, hidden_states: Any, input_batch: Any, grammar_output: Any) -> str:
                    captured_coupled_ctx.append(_ACTIVE_CERT2_CTX.get())
                    return "sampled"

            m_vllm = types.ModuleType("vllm")
            m_cfg = types.ModuleType("vllm.config")
            m_cfg_vllm = types.ModuleType("vllm.config.vllm")
            m_cfg_vllm.VllmConfig = FakeVllmConfig  # type: ignore[attr-defined]
            m_v1 = types.ModuleType("vllm.v1")
            m_core = types.ModuleType("vllm.v1.core")
            m_sched_pkg = types.ModuleType("vllm.v1.core.sched")
            m_sched_mod = types.ModuleType("vllm.v1.core.sched.scheduler")
            m_sched_mod.Scheduler = FakeScheduler  # type: ignore[attr-defined]
            m_w = types.ModuleType("vllm.v1.worker")
            m_gpu = types.ModuleType("vllm.v1.worker.gpu")
            m_mr = types.ModuleType("vllm.v1.worker.gpu.model_runner")
            m_mr.GPUModelRunner = FakeRunner  # type: ignore[attr-defined]
            m_sd = types.ModuleType("vllm.v1.worker.gpu.spec_decode")
            m_ar_pkg = types.ModuleType("vllm.v1.worker.gpu.spec_decode.autoregressive")
            m_ar_mod = types.ModuleType("vllm.v1.worker.gpu.spec_decode.autoregressive.speculator")
            m_ar_mod.AutoRegressiveSpeculator = FakeAutoRegressiveSpeculator  # type: ignore[attr-defined]
            m_ea_pkg = types.ModuleType("vllm.v1.worker.gpu.spec_decode.eagle")
            m_ea_mod = types.ModuleType("vllm.v1.worker.gpu.spec_decode.eagle.speculator")
            m_ea_mod.EagleSpeculator = FakeAutoRegressiveSpeculator  # type: ignore[attr-defined]
            m_me = types.ModuleType("vllm.model_executor")
            m_layers = types.ModuleType("vllm.model_executor.layers")
            m_lp = types.ModuleType("vllm.model_executor.layers.logits_processor")
            m_lp.LogitsProcessor = SimpleNamespace(get_top_tokens=lambda *_a, **_k: None)  # type: ignore[attr-defined]

            for m_name, m_obj in (
                ("vllm", m_vllm),
                ("vllm.config", m_cfg),
                ("vllm.config.vllm", m_cfg_vllm),
                ("vllm.v1", m_v1),
                ("vllm.v1.core", m_core),
                ("vllm.v1.core.sched", m_sched_pkg),
                ("vllm.v1.core.sched.scheduler", m_sched_mod),
                ("vllm.v1.worker", m_w),
                ("vllm.v1.worker.gpu", m_gpu),
                ("vllm.v1.worker.gpu.model_runner", m_mr),
                ("vllm.v1.worker.gpu.spec_decode", m_sd),
                ("vllm.v1.worker.gpu.spec_decode.autoregressive", m_ar_pkg),
                ("vllm.v1.worker.gpu.spec_decode.autoregressive.speculator", m_ar_mod),
                ("vllm.v1.worker.gpu.spec_decode.eagle", m_ea_pkg),
                ("vllm.v1.worker.gpu.spec_decode.eagle.speculator", m_ea_mod),
                ("vllm.model_executor", m_me),
                ("vllm.model_executor.layers", m_layers),
                ("vllm.model_executor.layers.logits_processor", m_lp),
            ):
                sys.modules[m_name] = m_obj

            dd_mod._VLLM_CONFIG_DRAFT_HOOK_INSTALLED = False
            dd_mod._SCHEDULER_DRAFT_HOOK_INSTALLED = False
            dd_mod._SPECULATOR_EOS_HOOK_INSTALLED = False
            c2_mod._LOGITS_TOP_TOKENS_HOOK_INSTALLED = False
            c2_mod._MTP_SHARED_CERT2_HOOK_INSTALLED = False
            c2_mod._RUNNER_SAMPLE_HOOK_INSTALLED = False

            self.assertEqual(install_earned_draft_depth_hooks(), (True, True, True))
            self.assertTrue(install_cert2_logits_processor_hook())
            self.assertTrue(install_mtp_shared_cert2_hook())
            self.assertTrue(install_cert2_runner_sample_hook())

            # A. `VllmConfig.get_decode_cudagraph_query_lens` registers BOTH query_len=3 (16 reqs) and query_len=4 (2 reqs):
            vcfg = FakeVllmConfig(num_spec=3, max_seqs=16)
            self.assertEqual(vcfg.get_decode_cudagraph_query_lens(4), {3: 16, 4: 2})

            # B. `AsyncScheduler` 2-in-flight pipeline simulation:
            sched = FakeAsyncScheduler(num_spec_tokens=3, max_seqs=16)
            req_a = sched.add_running("a")
            in_flight: deque[Any] = deque()

            # Step 0 & Step 1 scheduled before Step 0 completes -> both get `num_spec_tokens_to_schedule == 2` and `2` placeholders:
            s0 = sched.schedule()
            in_flight.append(s0)
            self.assertEqual(s0.num_spec_tokens_to_schedule, 2)
            self.assertEqual(len(req_a.spec_token_ids), 2)

            s1 = sched.schedule()
            in_flight.append(s1)
            self.assertEqual(s1.num_spec_tokens_to_schedule, 2)
            self.assertEqual(s1.scheduled_spec_decode_tokens["a"], [-1, -1])

            # Step 0 finishes (prefill had 0 scheduled drafts -> streak still 0):
            sched.update_from_output(
                in_flight.popleft(),
                SimpleNamespace(req_ids=["a"], sampled_token_ids=[[100]]),
            )
            # Step 2 scheduled -> still 2:
            s2 = sched.schedule()
            in_flight.append(s2)
            self.assertEqual(s2.num_spec_tokens_to_schedule, 2)

            # Step 1 finishes with all 2 drafts accepted (`len(sampled) == 3`) -> streak = 1:
            sched.update_from_output(
                in_flight.popleft(),
                SimpleNamespace(req_ids=["a"], sampled_token_ids=[[101, 102, 103]]),
            )
            # Step 3 scheduled -> streak == 1 < 2 -> MUST stay at 2 (`2 -> 2`)!
            s3 = sched.schedule()
            in_flight.append(s3)
            self.assertEqual(s3.num_spec_tokens_to_schedule, 2)

            # Step 2 finishes with all 2 drafts accepted -> streak = 2!
            sched.update_from_output(
                in_flight.popleft(),
                SimpleNamespace(req_ids=["a"], sampled_token_ids=[[104, 105, 106]]),
            )
            # Step 4 scheduled -> streak == 2 >= 2 -> PROMOTES to 3 (`2 -> 2 -> 3`) and lays out 3 placeholders!
            s4 = sched.schedule()
            in_flight.append(s4)
            self.assertEqual(s4.num_spec_tokens_to_schedule, 3)
            self.assertEqual(len(req_a.spec_token_ids), 3)

            # Step 3 (which verified 2 drafts while in-flight!) finishes with 2 accepted -> MUST NOT falsely demote!
            sched.update_from_output(
                in_flight.popleft(),
                SimpleNamespace(req_ids=["a"], sampled_token_ids=[[107, 108, 109]]),
            )
            s5 = sched.schedule()
            in_flight.append(s5)
            self.assertEqual(s5.num_spec_tokens_to_schedule, 3)
            self.assertEqual(len(s5.scheduled_spec_decode_tokens["a"]), 3)

            # Step 4 finishes (verified 2 drafts from s3) -> still 3; now s5 (which verified 3 drafts!) has 2 of 3 accepted (partial rejection!):
            sched.update_from_output(
                in_flight.popleft(),
                SimpleNamespace(req_ids=["a"], sampled_token_ids=[[110, 111, 112]]),
            )
            sched.update_from_output(
                in_flight.popleft(),
                SimpleNamespace(req_ids=["a"], sampled_token_ids=[[113, 114, 115]]),  # 2 accepted of 3 offered!
            )
            # Next schedule MUST immediately demote `3 -> 2` and trim `req_a.spec_token_ids` to 2!
            s6 = sched.schedule()
            self.assertEqual(s6.num_spec_tokens_to_schedule, 2)
            self.assertEqual(len(s6.scheduled_spec_decode_tokens["a"]), 2)
            self.assertEqual(len(req_a.spec_token_ids), 2)

            # Freeing request forgets its DraftDepth record:
            sched._free_request(req_a)
            self.assertEqual(sched._nemochonk_draft_depth.streak("a"), 0)

            # C. `AutoRegressiveSpeculator` EOS stop hook:
            spec = FakeAutoRegressiveSpeculator(eos_id_val=2)
            ib1 = SimpleNamespace(num_reqs=1, idx_mapping=torch.tensor([0], dtype=torch.int64))
            # Step 0 emits EOS (2) -> stops after step 0 (`forward_steps_executed == [0]`):
            spec.emitted_by_step = [2, 20, 30]
            d_out0 = spec.propose(ib1, num_speculative_tokens=3)
            self.assertEqual(spec.forward_steps_executed, [0])
            np.testing.assert_array_equal(d_out0.numpy(), np.array([[2, 2, 2]], dtype=np.int64))

            # Step 1 emits EOS (2) -> stops after step 1 (`forward_steps_executed == [0, 1]`):
            spec.emitted_by_step = [15, 2, 30]
            d_out1 = spec.propose(ib1, num_speculative_tokens=3)
            self.assertEqual(spec.forward_steps_executed, [0, 1])
            np.testing.assert_array_equal(d_out1.numpy(), np.array([[15, 2, 2]], dtype=np.int64))

            # No EOS emitted -> executes all 3 steps `[0, 1, 2]`:
            spec.emitted_by_step = [15, 25, 35]
            d_out3 = spec.propose(ib1, num_speculative_tokens=3)
            self.assertEqual(spec.forward_steps_executed, [0, 1, 2])
            np.testing.assert_array_equal(d_out3.numpy(), np.array([[15, 25, 35]], dtype=np.int64))

            # D. `GPUModelRunner.sample` propagates `seeds_gpu` and `pos_gpu` for Coupled Gumbel-Max (`T=0.8, min_p=0.0`, `M=2`):
            runner = FakeRunner()
            cg_batch = SimpleNamespace(
                num_reqs=2,
                num_draft_tokens=0,
                idx_mapping_np=np.array([0, 1], dtype=np.int32),
                idx_mapping=torch.tensor([0, 1], dtype=torch.int64),
                expanded_idx_mapping=torch.tensor([0, 1], dtype=torch.int64),
                logits_indices=torch.tensor([2, 5], dtype=torch.int64),
                positions=torch.tensor([10, 11, 12, 20, 21, 22], dtype=torch.int64),
            )
            self.assertEqual(runner.sample(torch.zeros((6, 16)), cg_batch, None), "sampled")
            self.assertEqual(len(captured_coupled_ctx), 1)
            self.assertIsNotNone(captured_coupled_ctx[0].seeds_gpu)
            np.testing.assert_array_equal(
                captured_coupled_ctx[0].pos_gpu.numpy(),
                np.array([12, 22], dtype=np.int64),
            )
            self.assertEqual(cert2_max_rows(), 64)
        finally:
            for name, prev in saved_mods.items():
                if prev is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = prev


if __name__ == "__main__":
    unittest.main()
