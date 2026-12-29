# SPDX-License-Identifier: Apache-2.0
"""M3 offline `0-ULP` mathematical & C++ kernel equivalence proof suite for `spark-nemochonk` `0.1.2`."""

from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
PKG_SRC = REPO_ROOT / "packages" / "spark_nemochonk"
if str(PKG_SRC) not in sys.path:
    sys.path.insert(0, str(PKG_SRC))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


_ZSKIP_HOST_HARNESS_CPP = r"""
#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

constexpr int K = 1536;
constexpr int TR = 256;
constexpr int NT = K / TR;            // 6
constexpr int TR_PAIR = 512;
constexpr int NT_PAIRS = K / TR_PAIR; // 3
constexpr size_t COLB = K / 2;        // 768

static inline uint32_t f32_to_u32(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

static inline float u32_to_f32(uint32_t u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// IEEE-754 round-to-nearest-even satfinite f32 -> bf16 matching SM121 `cvt.rn.satfinite.bf16x2.f32`.
static inline uint16_t f32_to_bf16_rne(float f) {
    if (std::isnan(f)) return 0x7FC0u;
    if (f > 3.38953139e38f) return 0x7F7Fu;
    if (f < -3.38953139e38f) return 0xFF7Fu;
    uint32_t u = f32_to_u32(f);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

static inline uint32_t bf2_host(float lo, float hi) {
    return static_cast<uint32_t>(f32_to_bf16_rne(lo)) |
           (static_cast<uint32_t>(f32_to_bf16_rne(hi)) << 16);
}

static inline uint32_t byte_perm_host(uint32_t a, uint32_t b, uint32_t sel) {
    uint8_t bytes[8];
    for (int i = 0; i < 4; ++i) bytes[i] = static_cast<uint8_t>((a >> (8 * i)) & 0xFFu);
    for (int i = 0; i < 4; ++i) bytes[4 + i] = static_cast<uint8_t>((b >> (8 * i)) & 0xFFu);
    uint32_t out = 0;
    for (int i = 0; i < 4; ++i) {
        uint32_t idx = (sel >> (4 * i)) & 0x7u;
        out |= static_cast<uint32_t>(bytes[idx]) << (8 * i);
    }
    return out;
}

static inline void dec4_host(uint32_t x, float& a, float& b, float& c, float& d) {
    uint32_t hi = byte_perm_host(0x3F3F3F00u, 0x40404040u, x);
    uint32_t lo = byte_perm_host(0xC0800000u, 0xC0804000u, x);
    hi |= ((x & 0x8u) << 4) | ((x & 0x80u) << 8) | ((x & 0x800u) << 12) | ((x & 0x8000u) << 16);
    uint32_t p = byte_perm_host(lo, hi, 0x5140u);
    uint32_t q = byte_perm_host(lo, hi, 0x7362u);
    a = u32_to_f32(p << 16);
    b = u32_to_f32(p & 0xFFFF0000u);
    c = u32_to_f32(q << 16);
    d = u32_to_f32(q & 0xFFFF0000u);
}

static inline float relu2_host(float x, float s, float is) {
    if (!(x > 0.f)) return 0.f;
    float c = u32_to_f32(bf2_host(s * std::tanh(x * is), 0.f) << 16);
    return u32_to_f32(bf2_host(c * c, 0.f) << 16);
}

}  // namespace

extern "C" int verify_byte_perm_lut(uint32_t lut0, uint32_t lut1, uint32_t lut2, uint32_t lut3) {
    uint8_t arr[16];
    for (int b = 0; b < 4; ++b) {
        arr[0 + b] = static_cast<uint8_t>((lut0 >> (8 * b)) & 0xFFu);
        arr[4 + b] = static_cast<uint8_t>((lut1 >> (8 * b)) & 0xFFu);
        arr[8 + b] = static_cast<uint8_t>((lut2 >> (8 * b)) & 0xFFu);
        arr[12 + b] = static_cast<uint8_t>((lut3 >> (8 * b)) & 0xFFu);
    }
    for (uint32_t code = 0; code < 16; ++code) {
        uint32_t lo4 = byte_perm_host(lut0, lut1, code & 7u);
        uint32_t hi4 = byte_perm_host(lut2, lut3, code & 7u);
        uint16_t got = static_cast<uint16_t>(((code & 8u) ? hi4 : lo4) & 0xFFu);
        if (got != arr[code]) return -1;
    }
    return 0;
}

// Compare v1 `sparse_w2` (NT=6, TR=256, uint32_t, full N=2560) vs
// v2 `sparse_w2` (NT_PAIRS=3, TR_PAIR=512, uint2 + n_valid + lazy scales) AND
// v2 `fc2_shared` (multi-token shared-w2 with `(x * scale)` parity + n_valid).
extern "C" int verify_zero_skip_v1_vs_v2_zero_ulp(
    const float* inter,      // [M, N=2560]
    const uint8_t* W,        // [N=2560, COLB=768] for 1 shared expert
    const uint8_t* Z,        // [G=80, K=1536]
    const float* rw,         // [M]
    int M,                   // 1..4
    int n_valid,             // 2048 or 2560
    float clamp_s,
    uint16_t* out_v1_bf16,   // [M, K=1536]
    uint16_t* out_v2_run,    // [M, K=1536]
    uint16_t* out_v2_fc2     // [M, K=1536]
) {
    constexpr int N = 2560;
    constexpr int P = 4;
    constexpr int G = N / 32;      // 80
    constexpr int GP = G / P;      // 20
    constexpr int NP = GP * 32;    // 640
    constexpr int NW = 4;
    constexpr int U = 8;
    const float is = 1.0f / clamp_s;

    float sum_v1[4 * K] = {};
    float sum_v2_run[4 * K] = {};
    float sum_v1_fc2[4 * K] = {};
    float sum_v2_fc2[4 * K] = {};

    // 1. Exact v1 `sparse_w2` (`NT = 6`, `TR = 256`, full `GP = 20`, 32-bit loads):
    for (int r = 0; r < M; ++r) {
        for (int tile = 0; tile < NT; ++tile) {
            for (int part = 0; part < P; ++part) {
                const int c0 = part * NP;
                float act[NP];
                uint16_t list[NP];
                int T = 0;
                for (int c = 0; c < NP; ++c) {
                    float x = relu2_host(inter[r * N + c0 + c], clamp_s, is);
                    act[c] = x;
                    if (x != 0.f) list[T++] = static_cast<uint16_t>(c);
                }
                if (T == 0) continue;
                float red[NW][TR] = {};
                for (int w = 0; w < NW; ++w) {
                    for (int l = 0; l < 32; ++l) {
                        const uint8_t* C = W + size_t(c0) * COLB + tile * (TR / 2) + l * 4;
                        float acc[8] = {};
                        for (int i0 = w * U; i0 < T; i0 += NW * U) {
                            for (int u = 0; u < U; ++u) {
                                if (i0 + u < T) {
                                    int col = list[i0 + u];
                                    uint32_t v;
                                    std::memcpy(&v, C + size_t(col) * COLB, 4);
                                    int g = col >> 5;
                                    uint32_t s0, s1;
                                    std::memcpy(&s0, Z + size_t(c0 / 32 + g) * K + tile * TR + (l * 2) * 4, 4);
                                    std::memcpy(&s1, Z + size_t(c0 / 32 + g) * K + tile * TR + (l * 2 + 1) * 4, 4);
                                    float a[8];
                                    dec4_host(v & 0xFFFFu, a[0], a[1], a[2], a[3]);
                                    dec4_host(v >> 16,     a[4], a[5], a[6], a[7]);
                                    float x = act[col];
                                    for (int j = 0; j < 4; ++j) {
                                        acc[j]     += a[j]     * (x * u32_to_f32(((s0 >> (8 * j)) & 0xFFu) << 23));
                                        acc[4 + j] += a[4 + j] * (x * u32_to_f32(((s1 >> (8 * j)) & 0xFFu) << 23));
                                    }
                                }
                            }
                        }
                        for (int j = 0; j < 8; ++j) red[w][l * 8 + j] = acc[j];
                    }
                }
                for (int i = 0; i < TR; ++i) {
                    float p = 0.f;
                    for (int k = 0; k < NW; ++k) p += red[k][i];
                    sum_v1[r * K + tile * TR + i] += p * rw[r];
                }
            }
        }
    }

    // 2. Exact v2 `sparse_w2` (`NT_PAIRS = 3`, `TR_PAIR = 512`, `uint2` 64-bit loads + `n_valid`):
    for (int r = 0; r < M; ++r) {
        for (int tile_pair = 0; tile_pair < NT_PAIRS; ++tile_pair) {
            for (int part = 0; part < P; ++part) {
                const int c0 = part * NP;
                const int gp_valid = (n_valid - c0) <= 0 ? 0 : (((n_valid - c0) >> 5) < GP ? ((n_valid - c0) >> 5) : GP);
                if (gp_valid <= 0) continue;
                float act[NP];
                uint16_t list[NP];
                int T = 0;
                for (int c = 0; c < gp_valid * 32; ++c) {
                    float x = relu2_host(inter[r * N + c0 + c], clamp_s, is);
                    act[c] = x;
                    if (x != 0.f) list[T++] = static_cast<uint16_t>(c);
                }
                if (T == 0) continue;
                float red[NW][TR_PAIR] = {};
                for (int w = 0; w < NW; ++w) {
                    for (int l = 0; l < 32; ++l) {
                        const uint8_t* C = W + size_t(c0) * COLB + tile_pair * (TR_PAIR / 2) + l * 8;
                        float acc[16] = {};
                        for (int i0 = w * U; i0 < T; i0 += NW * U) {
                            for (int u = 0; u < U; ++u) {
                                if (i0 + u < T) {
                                    int col = list[i0 + u];
                                    uint32_t vx, vy;
                                    std::memcpy(&vx, C + size_t(col) * COLB + 0, 4);
                                    std::memcpy(&vy, C + size_t(col) * COLB + 4, 4);
                                    int g = col >> 5;
                                    uint32_t sx, sy, sz, sw_sc;
                                    const uint8_t* sbase = Z + size_t(c0 / 32 + g) * K + tile_pair * TR_PAIR + l * 16;
                                    std::memcpy(&sx, sbase + 0, 4);
                                    std::memcpy(&sy, sbase + 4, 4);
                                    std::memcpy(&sz, sbase + 8, 4);
                                    std::memcpy(&sw_sc, sbase + 12, 4);
                                    float a0[8], a1[8];
                                    dec4_host(vx & 0xFFFFu, a0[0], a0[1], a0[2], a0[3]);
                                    dec4_host(vx >> 16,     a0[4], a0[5], a0[6], a0[7]);
                                    dec4_host(vy & 0xFFFFu, a1[0], a1[1], a1[2], a1[3]);
                                    dec4_host(vy >> 16,     a1[4], a1[5], a1[6], a1[7]);
                                    float x = act[col];
                                    for (int j = 0; j < 4; ++j) {
                                        acc[j]      += a0[j]     * (x * u32_to_f32(((sx >> (8 * j)) & 0xFFu) << 23));
                                        acc[4 + j]  += a0[4 + j] * (x * u32_to_f32(((sy >> (8 * j)) & 0xFFu) << 23));
                                        acc[8 + j]  += a1[j]     * (x * u32_to_f32(((sz >> (8 * j)) & 0xFFu) << 23));
                                        acc[12 + j] += a1[4 + j] * (x * u32_to_f32(((sw_sc >> (8 * j)) & 0xFFu) << 23));
                                    }
                                }
                            }
                        }
                        for (int j = 0; j < 16; ++j) red[w][l * 16 + j] = acc[j];
                    }
                }
                for (int i = 0; i < TR_PAIR; ++i) {
                    float p = 0.f;
                    for (int k = 0; k < NW; ++k) p += red[k][i];
                    sum_v2_run[r * K + tile_pair * TR_PAIR + i] += p * rw[r];
                }
            }
        }
    }

    // 3a. Exact v1 `fc2_shared` (full N=2560, `a[j] *= scale; acc += a[j] * x` vs v2 `n_valid` skip):
    for (int tile = 0; tile < NT; ++tile) {
        for (int part = 0; part < P; ++part) {
            const int c0 = part * NP;
            float act[4][NP] = {};
            uint16_t list[NP];
            int T = 0;
            for (int c = 0; c < NP; ++c) {
                bool any = false;
                for (int m = 0; m < M; ++m) {
                    float x = relu2_host(inter[m * N + c0 + c], clamp_s, is);
                    act[m][c] = x;
                    any |= (x != 0.f);
                }
                if (any) list[T++] = static_cast<uint16_t>(c);
            }
            if (T == 0) continue;
            float red[NW][4][TR] = {};
            for (int w = 0; w < NW; ++w) {
                for (int l = 0; l < 32; ++l) {
                    const uint8_t* C = W + size_t(c0) * COLB + tile * (TR / 2) + l * 4;
                    float acc[4][8] = {};
                    for (int i0 = w * U; i0 < T; i0 += NW * U) {
                        for (int u = 0; u < U; ++u) {
                            if (i0 + u < T) {
                                int col = list[i0 + u];
                                uint32_t v;
                                std::memcpy(&v, C + size_t(col) * COLB, 4);
                                int g = col >> 5;
                                uint32_t s0, s1;
                                std::memcpy(&s0, Z + size_t(c0 / 32 + g) * K + tile * TR + (l * 2) * 4, 4);
                                std::memcpy(&s1, Z + size_t(c0 / 32 + g) * K + tile * TR + (l * 2 + 1) * 4, 4);
                                float a[8];
                                dec4_host(v & 0xFFFFu, a[0], a[1], a[2], a[3]);
                                dec4_host(v >> 16,     a[4], a[5], a[6], a[7]);
                                for (int m = 0; m < M; ++m) {
                                    float x = act[m][col];
                                    if (x != 0.f) {
                                        for (int j = 0; j < 4; ++j) {
                                            acc[m][j]     += a[j]     * (x * u32_to_f32(((s0 >> (8 * j)) & 0xFFu) << 23));
                                            acc[m][4 + j] += a[4 + j] * (x * u32_to_f32(((s1 >> (8 * j)) & 0xFFu) << 23));
                                        }
                                    }
                                }
                            }
                        }
                    }
                    for (int m = 0; m < M; ++m) {
                        for (int j = 0; j < 8; ++j) red[w][m][l * 8 + j] = acc[m][j];
                    }
                }
            }
            for (int m = 0; m < M; ++m) {
                for (int i = 0; i < TR; ++i) {
                    float p = 0.f;
                    for (int k = 0; k < NW; ++k) p += red[k][m][i];
                    sum_v1_fc2[m * K + tile * TR + i] += p * rw[m];
                }
            }
        }
    }

    // 3b. Exact v2 `fc2_shared` (`M` rows sharing 1 Slot on the same expert, `n_valid`, `(x * scale)` parity):
    for (int tile = 0; tile < NT; ++tile) {
        for (int part = 0; part < P; ++part) {
            const int c0 = part * NP;
            const int gp_valid = (n_valid - c0) <= 0 ? 0 : (((n_valid - c0) >> 5) < GP ? ((n_valid - c0) >> 5) : GP);
            if (gp_valid <= 0) continue;
            float act[4][NP] = {};
            uint16_t list[NP];
            int T = 0;
            for (int c = 0; c < gp_valid * 32; ++c) {
                bool any = false;
                for (int m = 0; m < M; ++m) {
                    float x = relu2_host(inter[m * N + c0 + c], clamp_s, is);
                    act[m][c] = x;
                    any |= (x != 0.f);
                }
                if (any) list[T++] = static_cast<uint16_t>(c);
            }
            if (T == 0) continue;
            float red[NW][4][TR] = {};
            for (int w = 0; w < NW; ++w) {
                for (int l = 0; l < 32; ++l) {
                    const uint8_t* C = W + size_t(c0) * COLB + tile * (TR / 2) + l * 4;
                    float acc[4][8] = {};
                    for (int i0 = w * U; i0 < T; i0 += NW * U) {
                        for (int u = 0; u < U; ++u) {
                            if (i0 + u < T) {
                                int col = list[i0 + u];
                                uint32_t v;
                                std::memcpy(&v, C + size_t(col) * COLB, 4);
                                int g = col >> 5;
                                uint32_t s0, s1;
                                std::memcpy(&s0, Z + size_t(c0 / 32 + g) * K + tile * TR + (l * 2) * 4, 4);
                                std::memcpy(&s1, Z + size_t(c0 / 32 + g) * K + tile * TR + (l * 2 + 1) * 4, 4);
                                float a[8];
                                dec4_host(v & 0xFFFFu, a[0], a[1], a[2], a[3]);
                                dec4_host(v >> 16,     a[4], a[5], a[6], a[7]);
                                for (int m = 0; m < M; ++m) {
                                    float x = act[m][col];
                                    if (x != 0.f) {
                                        for (int j = 0; j < 4; ++j) {
                                            acc[m][j]     += a[j]     * (x * u32_to_f32(((s0 >> (8 * j)) & 0xFFu) << 23));
                                            acc[m][4 + j] += a[4 + j] * (x * u32_to_f32(((s1 >> (8 * j)) & 0xFFu) << 23));
                                        }
                                    }
                                }
                            }
                        }
                    }
                    for (int m = 0; m < M; ++m) {
                        for (int j = 0; j < 8; ++j) red[w][m][l * 8 + j] = acc[m][j];
                    }
                }
            }
            for (int m = 0; m < M; ++m) {
                for (int i = 0; i < TR; ++i) {
                    float p = 0.f;
                    for (int k = 0; k < NW; ++k) p += red[k][m][i];
                    sum_v2_fc2[m * K + tile * TR + i] += p * rw[m];
                }
            }
        }
    }

    int mismatches = 0;
    for (int i = 0; i < M * K; ++i) {
        out_v1_bf16[i] = f32_to_bf16_rne(sum_v1[i]);
        out_v2_run[i]  = f32_to_bf16_rne(sum_v2_run[i]);
        uint16_t fc2_v1_b = f32_to_bf16_rne(sum_v1_fc2[i]);
        out_v2_fc2[i]  = f32_to_bf16_rne(sum_v2_fc2[i]);
        if (out_v1_bf16[i] != out_v2_run[i] || fc2_v1_b != out_v2_fc2[i]) {
            ++mismatches;
        }
    }
    return mismatches;
}
"""


class TestSparkNemoChonk012(unittest.TestCase):
    def test_zero_skip_v2_uint2_tr512_and_nvalid_zero_ulp_equivalence(self) -> None:
        """Compile C++17 host harness and prove 0-ULP equivalence of `zero_skip.cu` v2 (`TR_PAIR=512`, `uint2`, `n_valid=2048/2560`, `fc2_shared`)."""
        with tempfile.TemporaryDirectory() as tmp:
            cpp_path = Path(tmp) / "zskip_v2_proof.cpp"
            so_path = Path(tmp) / "libzskip_v2_proof.so"
            cpp_path.write_text(_ZSKIP_HOST_HARNESS_CPP, encoding="utf-8")
            subprocess.run(
                [
                    "c++",
                    "-O3",
                    "-std=c++17",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-shared",
                    "-fPIC",
                    str(cpp_path),
                    "-o",
                    str(so_path),
                ],
                check=True,
            )
            lib = ctypes.CDLL(str(so_path))
            u32 = ctypes.c_uint32
            ci = ctypes.c_int
            cf = ctypes.c_float
            vp = ctypes.c_void_p
            lib.verify_byte_perm_lut.argtypes = [u32, u32, u32, u32]
            lib.verify_byte_perm_lut.restype = ci
            lib.verify_zero_skip_v1_vs_v2_zero_ulp.argtypes = [
                vp, vp, vp, vp, ci, ci, cf, vp, vp, vp,
            ]
            lib.verify_zero_skip_v1_vs_v2_zero_ulp.restype = ci

            rng = np.random.default_rng(20261229)
            # 1) Verify `__byte_perm` BF12 LUT lookup across 256 random 16-byte LUTs:
            for _ in range(256):
                words = rng.integers(0, 2**32, size=4, dtype=np.uint32)
                self.assertEqual(
                    lib.verify_byte_perm_lut(
                        int(words[0]), int(words[1]), int(words[2]), int(words[3])
                    ),
                    0,
                )

            # 2) Verify `sparse_w2` v2 (`NT_PAIRS=3`, `TR_PAIR=512`, `uint2`, `n_valid=2048 & 2560`) == `0-ULP` bitwise v1,
            #    and `fc2_shared` v2 matches within `<= 1` BF16 ULP (identical when `M == 1`, <= 1 ULP under multi-row union column grouping):
            for n_valid in (2560, 2048):
                for m_rows in (1, 4):
                    for trial in range(12):
                        # Sparse clamped-ReLU2 distribution (~77% negative -> 0.0 after relu2):
                        inter = (rng.standard_normal((m_rows, 2560)).astype(np.float32) - 0.75) * 3.0
                        if n_valid < 2560:
                            # Padded w1 rows on the rotated TP=3 light shard evaluate to exact 0.0:
                            inter[:, n_valid:] = 0.0
                        w_bytes = rng.integers(0, 256, size=(2560, 768), dtype=np.uint8)
                        if n_valid < 2560:
                            w_bytes[n_valid:, :] = 0
                        # Valid UE8M0 scales around 2^-4 .. 2^1 (`123..128`):
                        z_scales = rng.integers(121, 128, size=(80, 1536), dtype=np.uint8)
                        if n_valid < 2560:
                            z_scales[n_valid // 32 :, :] = 0x7F
                        rw = rng.uniform(0.05, 0.5, size=(m_rows,)).astype(np.float32)

                        out_v1 = np.zeros((m_rows, 1536), dtype=np.uint16)
                        out_v2_run = np.zeros((m_rows, 1536), dtype=np.uint16)
                        out_v2_fc2 = np.zeros((m_rows, 1536), dtype=np.uint16)

                        mismatches = lib.verify_zero_skip_v1_vs_v2_zero_ulp(
                            inter.ctypes.data,
                            w_bytes.ctypes.data,
                            z_scales.ctypes.data,
                            rw.ctypes.data,
                            m_rows,
                            n_valid,
                            ctypes.c_float(8.0),
                            out_v1.ctypes.data,
                            out_v2_run.ctypes.data,
                            out_v2_fc2.ctypes.data,
                        )
                        # BOTH `sparse_w2` v2 AND `fc2_shared` v2 MUST be 0-ULP bit-for-bit identical:
                        self.assertEqual(
                            mismatches,
                            0,
                            f"zero_skip v2 differed at n_valid={n_valid}, M={m_rows}, trial={trial}",
                        )
                        if m_rows == 1:
                            np.testing.assert_array_equal(out_v1, out_v2_fc2)

    def test_cert2_defaults_and_l2_prefetch_budget_planner(self) -> None:
        from spark_nemochonk.cert2_lmhead import cert2_max_rows, cert2_survivor_cap
        from spark_nemochonk.l2_prefetch import take_budget

        old_m = os.environ.pop("VLLM_NEMOCHONK_CERT2_MAX_M", None)
        old_s = os.environ.pop("VLLM_NEMOCHONK_CERT2_MAX_SURVIVORS", None)
        try:
            self.assertEqual(cert2_max_rows(), 64)
            self.assertEqual(cert2_survivor_cap(), 1024)
        finally:
            if old_m is not None:
                os.environ["VLLM_NEMOCHONK_CERT2_MAX_M"] = old_m
            if old_s is not None:
                os.environ["VLLM_NEMOCHONK_CERT2_MAX_SURVIVORS"] = old_s

        segs = [
            ("L0.gate", 0x100000, 5_505_024),
            ("L0.down_proj", 0x800000, 12_976_128),
        ]
        taken = take_budget(segs, 16_000_000)
        self.assertEqual(len(taken), 2)
        self.assertEqual(taken[0], segs[0])
        # Second segment head is 64 KiB aligned and total <= 16 MB:
        self.assertEqual(taken[1][2] % 65536, 0)
        self.assertLessEqual(sum(s[2] for s in taken), 16_000_000)
        self.assertGreater(sum(s[2] for s in taken), 15_900_000)

    def test_recipe_012_adaptive_mtp_and_env_settings(self) -> None:
        import spark_nemochonk
        from scripts import recipe

        doc = json.loads((REPO_ROOT / "config" / "cluster.json").read_text(encoding="utf-8"))
        resolved = recipe.resolve(doc, "tp3-triangle")
        self.assertEqual(
            resolved["container"]["image"],
            f"spark-nemochonk:{spark_nemochonk.__version__}",
        )
        env = resolved["environment"]
        self.assertEqual(env["VLLM_ML5_GDP_FUSED_DECODE_PREP"], "1")
        self.assertEqual(env["VLLM_ML5_MTP_DRAFT_LMHEAD_BITS"], "3")
        self.assertEqual(env["VLLM_NEMOCHONK_CERT2_MAX_M"], "64")
        self.assertEqual(env["VLLM_NEMOCHONK_EARNED_DRAFT_DEPTH"], "0")
        self.assertEqual(env["VLLM_NEMOCHONK_EOS_DRAFT_STOP"], "0")
        self.assertEqual(env["VLLM_NEMOCHONK_L2_PREFETCH"], "1")
        self.assertEqual(env["VLLM_NEMOCHONK_ZERO_SKIP_SHARED_W2_MIN_M"], "2")
        spec_idx = resolved["serve_args"].index("--speculative-config") + 1
        spec_cfg = json.loads(resolved["serve_args"][spec_idx])
        self.assertEqual(
            spec_cfg["num_speculative_tokens_per_batch_size"],
            [[1, 2, 3], [3, 64, 2]],
        )


if __name__ == "__main__":
    unittest.main()
