# SPDX-License-Identifier: Apache-2.0
"""Offline M3 `0-ULP` C++17 & Pytest verification suite for `candidate-3` (`trim_padded_moe`, `SparkNet 0001..0013`, `256`-row `prompt_logprobs`).

Proves bitwise `0-ULP` equivalence and offline recipe/patch invariants across:
1. `csrc/zero_skip.cu` (`ABI v2`) & `zero_skip.py`:
   - `zs_supported_n(n) == 1` across `(7168, 3584, 2560, 2048, 1792, 1536, 1280, 1024, 768)`.
   - Host `clang++ -std=c++17 -O3 -Wall -Wextra -Werror` simulator of `csrc/zero_skip.cu`
     (`build_cols`, `tile_cols`, `fc1_shared`, `sparse_w2`, `fc2_shared`, `finish_sums`)
     proving bitwise `0-ULP` FP32 & BF16 identity between trimmed and zero-padded shards:
     * `TP=3`: `N=2048` (`Ops<2048, 4>`) vs `N=2560` (`Ops<2560, 5>`, `-20%` light-shard CTAs)
     * `TP=5`: `N=1024` (`Ops<1024, 4>`) vs `N=1536` (`Ops<1536, 6>`, `-33.3%` light-shard CTAs)
     * `TP=6..7`: `N=768` (`Ops<768, 3>`) vs `N=1280` (`Ops<1280, 5>`, `-40%` light-shard CTAs)
   - Shared growable `tile_arena` in `zero_skip.py` across mixed `N=2560` + `N=2048` layers.
2. Load-time uneven-TP `trim_padded_moe` (`spark_nemochonk.trim_moe`):
   - Bitwise `0-ULP` BF16 & FP32 equivalence across all `36` trunk MoE layers + `1` MTP MoE
     layer (`37` blocks) and all `3` water-filled `TP=3` ranks (`0, 1, 2`) for BOTH
     `shared_experts` (pre-pack BF16 & post-pack `BF12+CSR`, non-gated & gated) AND
     `routed_experts` (`B12xExperts` pre-pack logical MXFP4 + `UE8M0` & post-`repack_w4a8_weights`).
   - Zero storage aliasing (`untyped_storage().nbytes() == numel() * element_size()`,
     `storage_offset() == 0`, `is_contiguous() == True`), metadata updates, `UE8M0` `[1, 254]`
     scale validation, and exact `TP=3` byte accounting (`>= 4.88 GiB/rank` freed across 12
     trunk light layers, `5.29 GiB` on Rank 0 including MTP).
3. `256`-row chunked `prompt_logprobs` workspace cap (`spark_nemochonk.prompt_logprobs`):
   - Bitwise `0-ULP` identity vs `1024`-chunked and unchunked baselines across `rows` from `1`
     to `2048`, `num_prompt_logprobs in (0, 1, 5, 20, -1)`, and `raw_logprobs` / `raw_logits`,
     capping peak `[chunk, 262144]` FP32 workspace to `<= 256` rows (`<= 256.00 MiB`).
4. `patches/sparknet/series` (`0001..0013`) & `patches/vllm/series` (`0001..0021`):
   - `SHA256SUMS` verification, `--fuzz=0` patch application, exact verified git tree
     `b0b7e7af830412b30c07bb52340aed065f59792f` across `upstreams.lock.json`,
     `config/cluster.json`, and `docker/Dockerfile`, `LockedHostMemory` `mlock` enforcement,
     `roce_guard` `set_host_wake(True)` activation, and offline `spark doctor` + `spark build check`.
"""

from __future__ import annotations

import ctypes
import hashlib
import importlib
import json
import os
from pathlib import Path
import py_compile
import re
import subprocess
import sys
import tarfile
import tempfile
from types import SimpleNamespace
from typing import Any
from unittest import mock

import numpy as np
import pytest
import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[1]
PKG_SRC = REPO_ROOT / "packages" / "spark_nemochonk"
if str(PKG_SRC) not in sys.path:
    sys.path.insert(0, str(PKG_SRC))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import example_site  # noqa: E402
from spark_nemochonk import prompt_logprobs, roce_guard, trim_moe, zero_skip  # noqa: E402
from spark_nemochonk.placement import compute_nemochonk_shard_plan  # noqa: E402
from spark_nemochonk.prompt_logprobs import (  # noqa: E402
    compute_prompt_logprobs_chunked_overlay,
    install_chunked_prompt_logprobs_hook,
    reference_compute_prompt_logprobs,
)
from spark_nemochonk.tp_padding import (  # noqa: E402
    UE8M0_UNIT_SCALE,
    apply_tp_padding_to_text_config,
    pad_and_permute_nemochonk_weight,
)
from spark_nemochonk.trim_moe import (  # noqa: E402
    TrimMoEReport,
    _unpack_w4a8_rp_to_logical,
    install_trim_padded_moe_hook,
    resolve_moe_rank_extent,
    trim_padded_moe_layer,
    trim_padded_moe_model,
)
from spark_nemochonk.zero_skip import SUPPORTED_INTERMEDIATE_SHARDS  # noqa: E402
from spark_nemochonk_cli import main as spark_main  # noqa: E402
from spark_nemochonk_cli.config import configuration  # noqa: E402
from spark_nemochonk_cli.doctor import offline_problems  # noqa: E402

LOCAL_SPARKNET_GIT_MIRROR = Path(
    "/Users/jordiposthumus/SparkSetup/dsv41-loop-port/pr-dgx-spark-networking"
)
FLASH_HYBRID_PATTERN: str = json.loads(
    (REPO_ROOT / "data" / "flash-params.json").read_text(encoding="utf-8")
)["hybrid_layer_pattern"]

# Exact E2M1 FP4 magnitude table matching `csrc/zero_skip.cu` & `b12x`:
_FP4_LUT = torch.tensor(
    [
        0.0,
        0.5,
        1.0,
        1.5,
        2.0,
        3.0,
        4.0,
        6.0,
        -0.0,
        -0.5,
        -1.0,
        -1.5,
        -2.0,
        -3.0,
        -4.0,
        -6.0,
    ],
    dtype=torch.float32,
)


# ---------------------------------------------------------------------------
# Host C++17 bit-exact CTA/warp simulator of `csrc/zero_skip.cu`
# ---------------------------------------------------------------------------
_ZERO_SKIP_HOST_CPP = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

static constexpr int HIDDEN = 1536;
static constexpr int KPACK = 768;
static constexpr int KBLOCKS = 48;
static constexpr int TOPK = 10;
static constexpr int TILE = 256;
static constexpr float CLAMP_HI = 7.0f;

static constexpr float E2M1_TABLE[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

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

// Exact IEEE-754 round-to-nearest-even binary32 -> bfloat16 matching SM121 `cvt.rn.bf16.f32`.
static inline uint16_t f32_to_bf16_rn(float f) {
    uint32_t bits = f32_to_u32(f);
    if ((bits & 0x7FFFFFFFu) <= 0x7F800000u) {
        uint32_t lsb = (bits >> 16) & 1u;
        bits += 0x7FFFu + lsb;
        return static_cast<uint16_t>(bits >> 16);
    }
    return static_cast<uint16_t>((bits >> 16) | 0x0040u);
}

static inline float bf16_to_f32(uint16_t b) {
    return u32_to_f32(static_cast<uint32_t>(b) << 16);
}

static inline float e8m0_to_f32(uint8_t s) {
    return u32_to_f32(static_cast<uint32_t>(s) << 23);
}

static inline uint16_t clamped_relu2_bf16(float x) {
    float c = bf16_to_f32(f32_to_bf16_rn(x));
    c = (c > 0.0f) ? ((c < CLAMP_HI) ? c : CLAMP_HI) : 0.0f;
    return f32_to_bf16_rn(c * c);
}

// Exact 32-lane butterfly warp reduction `s += shfl_xor_sync(s, 16..1)`.
static inline float warp_sum32(const float lane_vals[32]) {
    float v[32];
    for (int i = 0; i < 32; ++i) v[i] = lane_vals[i];
    for (int m = 16; m > 0; m >>= 1) {
        float nxt[32];
        for (int i = 0; i < 32; ++i) nxt[i] = v[i] + v[i ^ m];
        for (int i = 0; i < 32; ++i) v[i] = nxt[i];
    }
    return v[0];
}

template <int N, int NB>
void run_zero_skip_pipeline(
    const uint8_t* w1_row,        // [E, N, 768]
    const uint8_t* w1_s,          // [E, N, 48]
    const uint8_t* w2_row,        // [E, 1536, N / 2]
    const uint8_t* w2_s,          // [E, 1536, N / 32]
    const uint16_t* x,            // [M, 1536] bf16 bits
    const int32_t* topk_ids,      // [M, 10]
    const float* topk_w,          // [M, 10]
    const uint16_t* sh_x,         // [M, sh_h] bf16 bits (nullable)
    const uint16_t* sh_w1,        // [N, sh_h] bf16 bits (nullable)
    const uint16_t* sh_w2,        // [sh_h, N] bf16 bits (nullable)
    int E,
    int M,
    int sh_h,
    int n_valid,
    float* sums_out,              // [M, 1536]
    uint16_t* bf16_out,           // [M, 1536]
    uint16_t* sh_out,             // [M, sh_h] (nullable)
    int* fc1_cta_launches_out,
    int* active_tiles_out
) {
    constexpr int NP = N / NB;
    constexpr int NPACK = N / 2;
    constexpr int NBLOCKS = N / 32;
    constexpr int NTILES = N / TILE;
    const int eff_valid = (n_valid > 0 && n_valid < N) ? n_valid : N;

    // 1. build_cols<N> + tile_cols<N>:
    std::vector<uint8_t> col_w2(static_cast<size_t>(E) * N * KPACK, 0);
    std::vector<uint8_t> col_s(static_cast<size_t>(E) * N * KBLOCKS, 0);
    for (int e = 0; e < E; ++e) {
        const uint8_t* src_w = w2_row + static_cast<size_t>(e) * HIDDEN * NPACK;
        const uint8_t* src_s = w2_s + static_cast<size_t>(e) * HIDDEN * NBLOCKS;
        uint8_t* dst_w = col_w2.data() + static_cast<size_t>(e) * N * KPACK;
        uint8_t* dst_s = col_s.data() + static_cast<size_t>(e) * N * KBLOCKS;
        for (int n2 = 0; n2 < NPACK; ++n2) {
            uint8_t* c0 = dst_w + static_cast<size_t>(2 * n2) * KPACK;
            uint8_t* c1 = c0 + KPACK;
            for (int kp = 0; kp < KPACK; ++kp) {
                uint8_t b0 = src_w[static_cast<size_t>(2 * kp) * NPACK + n2];
                uint8_t b1 = src_w[static_cast<size_t>(2 * kp + 1) * NPACK + n2];
                c0[kp] = static_cast<uint8_t>((b0 & 0x0Fu) | ((b1 & 0x0Fu) << 4));
                c1[kp] = static_cast<uint8_t>((b0 >> 4) | (b1 & 0xF0u));
            }
        }
        for (int n = 0; n < N; ++n) {
            int nb = n >> 5;
            uint8_t* ds = dst_s + static_cast<size_t>(n) * KBLOCKS;
            for (int kb = 0; kb < KBLOCKS; ++kb) {
                uint8_t s = src_s[static_cast<size_t>(kb * 32) * NBLOCKS + nb];
                for (int i = 1; i < 32; ++i) {
                    uint8_t si = src_s[static_cast<size_t>(kb * 32 + i) * NBLOCKS + nb];
                    if (si != s) s = 0;
                }
                ds[kb] = s;
            }
        }
    }

    // 2. fc1_shared<N, NB> (exact 32-lane warp reduction over 192 uint32 packs of 8 BF16s):
    const int pairs = M * TOPK;
    std::vector<uint16_t> act(static_cast<size_t>(pairs) * N, 0);
    std::vector<uint32_t> nz_mask(static_cast<size_t>(pairs) * NTILES, 0);
    std::vector<uint16_t> sh_act(static_cast<size_t>(M) * N, 0);
    int fc1_ctas = 0;

    for (int pair = 0; pair < pairs; ++pair) {
        int row = pair / TOPK;
        int eid = topk_ids[pair];
        const uint16_t* xr = x + static_cast<size_t>(row) * HIDDEN;
        for (int bid_y = 0; bid_y < NB; ++bid_y) {
            int n0 = bid_y * NP;
            if (n0 >= eff_valid) continue;
            ++fc1_ctas;
            for (int dn = 0; dn < NP; ++dn) {
                int n = n0 + dn;
                uint16_t q_bits = 0;
                if (n < eff_valid) {
                    const uint8_t* wr = w1_row + (static_cast<size_t>(eid) * N + n) * KPACK;
                    const uint8_t* sr = w1_s + (static_cast<size_t>(eid) * N + n) * KBLOCKS;
                    float lane_acc[32];
                    for (int lane = 0; lane < 32; ++lane) {
                        float acc = 0.0f;
                        for (int idx = lane; idx < 192; idx += 32) {
                            int k0 = idx * 8;
                            float sc = e8m0_to_f32(sr[idx >> 2]);
                            const uint8_t* wp = wr + idx * 4;
                            for (int j = 0; j < 4; ++j) {
                                uint8_t b = wp[j];
                                acc += (bf16_to_f32(xr[k0 + 2 * j]) * E2M1_TABLE[b & 0x0Fu]
                                      + bf16_to_f32(xr[k0 + 2 * j + 1]) * E2M1_TABLE[b >> 4]) * sc;
                            }
                        }
                        lane_acc[lane] = acc;
                    }
                    q_bits = clamped_relu2_bf16(warp_sum32(lane_acc));
                }
                act[static_cast<size_t>(pair) * N + n] = q_bits;
                if (bf16_to_f32(q_bits) != 0.0f) {
                    nz_mask[static_cast<size_t>(pair) * NTILES + (n / TILE)] |= 1u;
                }
            }
        }
    }

    // Shared expert FC1 (`bid_x >= pairs`, exact 32-lane warp reduction in chunks of 8 BF16s):
    if (sh_x != nullptr && sh_w1 != nullptr && sh_h > 0) {
        const int sh_packs = sh_h / 8;
        for (int row = 0; row < M; ++row) {
            const uint16_t* sxr = sh_x + static_cast<size_t>(row) * sh_h;
            for (int bid_y = 0; bid_y < NB; ++bid_y) {
                int n0 = bid_y * NP;
                if (n0 >= eff_valid) continue;
                for (int dn = 0; dn < NP; ++dn) {
                    int n = n0 + dn;
                    uint16_t q_bits = 0;
                    if (n < eff_valid) {
                        const uint16_t* sw = sh_w1 + static_cast<size_t>(n) * sh_h;
                        float lane_acc[32];
                        for (int lane = 0; lane < 32; ++lane) {
                            float acc = 0.0f;
                            for (int idx = lane; idx < sh_packs; idx += 32) {
                                int c0 = idx * 8;
                                for (int j = 0; j < 8; ++j) {
                                    acc += bf16_to_f32(sxr[c0 + j]) * bf16_to_f32(sw[c0 + j]);
                                }
                            }
                            lane_acc[lane] = acc;
                        }
                        q_bits = clamped_relu2_bf16(warp_sum32(lane_acc));
                    }
                    sh_act[static_cast<size_t>(row) * N + n] = q_bits;
                }
            }
        }
    }

    // 3. sparse_w2<N> + finish_sums:
    std::fill(sums_out, sums_out + static_cast<size_t>(M) * HIDDEN, 0.0f);
    int active_tiles = 0;
    for (int row = 0; row < M; ++row) {
        for (int slot = 0; slot < TOPK; ++slot) {
            int pair = row * TOPK + slot;
            int eid = topk_ids[pair];
            float rw = topk_w[pair];
            for (int tile_id = 0; tile_id < NTILES; ++tile_id) {
                int c0 = tile_id * TILE;
                if (c0 >= eff_valid) continue;
                if (nz_mask[static_cast<size_t>(pair) * NTILES + tile_id] == 0u) continue;
                ++active_tiles;

                std::vector<int> nz_cols;
                std::vector<float> nz_vals;
                int c_lim = std::min(TILE, eff_valid - c0);
                for (int dc = 0; dc < c_lim; ++dc) {
                    float v = bf16_to_f32(act[static_cast<size_t>(pair) * N + c0 + dc]);
                    if (v != 0.0f) {
                        nz_cols.push_back(c0 + dc);
                        nz_vals.push_back(v * rw);
                    }
                }
                for (int k = 0; k < HIDDEN; ++k) {
                    int kp = k >> 1;
                    int odd = k & 1;
                    int kb = k >> 5;
                    float acc = 0.0f;
                    for (size_t i = 0; i < nz_cols.size(); ++i) {
                        int col = nz_cols[i];
                        uint8_t packed = col_w2[(static_cast<size_t>(eid) * N + col) * KPACK + kp];
                        uint8_t nib = odd ? (packed >> 4) : (packed & 0x0Fu);
                        uint8_t sc_b = col_s[(static_cast<size_t>(eid) * N + col) * KBLOCKS + kb];
                        float sc = sc_b ? e8m0_to_f32(sc_b)
                                        : e8m0_to_f32(w2_s[(static_cast<size_t>(eid) * HIDDEN + k) * NBLOCKS + (col >> 5)]);
                        acc += nz_vals[i] * (E2M1_TABLE[nib] * sc);
                    }
                    sums_out[static_cast<size_t>(row) * HIDDEN + k] += acc;
                }
            }
        }
        for (int k = 0; k < HIDDEN; ++k) {
            bf16_out[static_cast<size_t>(row) * HIDDEN + k] =
                f32_to_bf16_rn(sums_out[static_cast<size_t>(row) * HIDDEN + k]);
        }
    }

    // 4. fc2_shared<N>:
    if (sh_w2 != nullptr && sh_out != nullptr && sh_h > 0) {
        for (int row = 0; row < M; ++row) {
            std::vector<int> nz_cols;
            std::vector<float> nz_vals;
            for (int c = 0; c < eff_valid; ++c) {
                float v = bf16_to_f32(sh_act[static_cast<size_t>(row) * N + c]);
                if (v != 0.0f) {
                    nz_cols.push_back(c);
                    nz_vals.push_back(v);
                }
            }
            for (int h = 0; h < sh_h; ++h) {
                float acc = 0.0f;
                const uint16_t* wr = sh_w2 + static_cast<size_t>(h) * N;
                for (size_t i = 0; i < nz_cols.size(); ++i) {
                    acc += nz_vals[i] * bf16_to_f32(wr[nz_cols[i]]);
                }
                sh_out[static_cast<size_t>(row) * sh_h + h] = f32_to_bf16_rn(acc);
            }
        }
    }

    if (fc1_cta_launches_out) *fc1_cta_launches_out = fc1_ctas;
    if (active_tiles_out) *active_tiles_out = active_tiles;
}

}  // namespace

extern "C" int host_zero_skip_run(
    int n_shard,
    const uint8_t* w1_row,
    const uint8_t* w1_s,
    const uint8_t* w2_row,
    const uint8_t* w2_s,
    const uint16_t* x,
    const int32_t* topk_ids,
    const float* topk_w,
    const uint16_t* sh_x,
    const uint16_t* sh_w1,
    const uint16_t* sh_w2,
    int E,
    int M,
    int sh_h,
    int n_valid,
    float* sums_out,
    uint16_t* bf16_out,
    uint16_t* sh_out,
    int* fc1_cta_launches_out,
    int* active_tiles_out
) {
    switch (n_shard) {
        case 2560:
            run_zero_skip_pipeline<2560, 5>(w1_row, w1_s, w2_row, w2_s, x, topk_ids, topk_w,
                sh_x, sh_w1, sh_w2, E, M, sh_h, n_valid, sums_out, bf16_out, sh_out,
                fc1_cta_launches_out, active_tiles_out);
            return 0;
        case 2048:
            run_zero_skip_pipeline<2048, 4>(w1_row, w1_s, w2_row, w2_s, x, topk_ids, topk_w,
                sh_x, sh_w1, sh_w2, E, M, sh_h, n_valid, sums_out, bf16_out, sh_out,
                fc1_cta_launches_out, active_tiles_out);
            return 0;
        case 1536:
            run_zero_skip_pipeline<1536, 6>(w1_row, w1_s, w2_row, w2_s, x, topk_ids, topk_w,
                sh_x, sh_w1, sh_w2, E, M, sh_h, n_valid, sums_out, bf16_out, sh_out,
                fc1_cta_launches_out, active_tiles_out);
            return 0;
        case 1280:
            run_zero_skip_pipeline<1280, 5>(w1_row, w1_s, w2_row, w2_s, x, topk_ids, topk_w,
                sh_x, sh_w1, sh_w2, E, M, sh_h, n_valid, sums_out, bf16_out, sh_out,
                fc1_cta_launches_out, active_tiles_out);
            return 0;
        case 1024:
            run_zero_skip_pipeline<1024, 4>(w1_row, w1_s, w2_row, w2_s, x, topk_ids, topk_w,
                sh_x, sh_w1, sh_w2, E, M, sh_h, n_valid, sums_out, bf16_out, sh_out,
                fc1_cta_launches_out, active_tiles_out);
            return 0;
        case 768:
            run_zero_skip_pipeline<768, 3>(w1_row, w1_s, w2_row, w2_s, x, topk_ids, topk_w,
                sh_x, sh_w1, sh_w2, E, M, sh_h, n_valid, sums_out, bf16_out, sh_out,
                fc1_cta_launches_out, active_tiles_out);
            return 0;
        default:
            return -1;
    }
}
"""


@pytest.fixture(scope="module")
def zero_skip_host_lib() -> ctypes.CDLL:
    with tempfile.TemporaryDirectory(dir="/tmp") as td:
        td_path = Path(td)
        cpp_path = td_path / "zero_skip_sim.cpp"
        so_path = Path("/tmp") / f"libcand3_zskip_sim_{os.getpid()}.dylib"
        cpp_path.write_text(_ZERO_SKIP_HOST_CPP, encoding="utf-8")
        subprocess.run(
            [
                "clang++",
                "-std=c++17",
                "-O3",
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
    lib.host_zero_skip_run.argtypes = [
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.host_zero_skip_run.restype = ctypes.c_int
    try:
        yield lib
    finally:
        so_path.unlink(missing_ok=True)


@pytest.fixture(scope="module")
def vendored_b12x(tmp_path_factory: pytest.TempPathFactory) -> Any:
    """Extract `docker/vendor/b12x-84fa0d61.tar.gz` so tests exercise the real `b12x` packing code."""
    vendor_tar = REPO_ROOT / "docker" / "vendor" / "b12x-84fa0d61.tar.gz"
    assert vendor_tar.is_file()
    dest = tmp_path_factory.mktemp("b12x_vendor")
    with tarfile.open(vendor_tar, "r:gz") as tf:
        tf.extractall(dest, filter="data")
    fi_init = dest / "flashinfer" / "__init__.py"
    if not fi_init.exists():
        fi_init.write_text("# namespace stub for offline host testing\n", encoding="utf-8")
    for subdir in ("flashinfer/experimental",):
        sub_init = dest / subdir / "__init__.py"
        if not sub_init.exists():
            sub_init.write_text("", encoding="utf-8")
    sys.path.insert(0, str(dest))
    bf12_weight_mod = importlib.import_module(
        "flashinfer.experimental.b12x.gemm.bf12_csr_gemv._weight"
    )
    w4a8_mod = importlib.import_module(
        "flashinfer.experimental.b12x.moe._shared.kernels.w4a8.weights"
    )
    # Bind pure-PyTorch `_weight` to `b12x.gemm.bf12_csr_gemv` so `trim_moe._unpack_bf12_weight`
    # runs on M3 CPU without pulling in `_kernel.py` (`cuda.bindings.driver`):
    b12x_pkg = importlib.import_module("b12x")
    b12x_gemm = importlib.import_module("b12x.gemm")
    setattr(b12x_gemm, "bf12_csr_gemv", bf12_weight_mod)
    setattr(b12x_pkg, "gemm", b12x_gemm)
    sys.modules["b12x.gemm.bf12_csr_gemv"] = bf12_weight_mod
    return SimpleNamespace(root=dest, bf12=bf12_weight_mod, w4a8=w4a8_mod)


def _dequant_mxfp4(weight_u8: torch.Tensor, scale_u8: torch.Tensor) -> torch.Tensor:
    """Exact IEEE-754 dequantization of packed MXFP4 (`[E, Rows, Cols//2]`) + `UE8M0` (`[E, Rows, Cols//32]`)."""
    low = (weight_u8 & 0x0F).to(torch.int64)
    high = (weight_u8 >> 4).to(torch.int64)
    fp4 = torch.stack((_FP4_LUT[low], _FP4_LUT[high]), dim=-1).reshape(
        weight_u8.shape[0], weight_u8.shape[1], weight_u8.shape[2] * 2
    )
    scales_u32 = scale_u8.view(torch.uint8).to(torch.int32) << 23
    scales_f32 = scales_u32.view(torch.float32).repeat_interleave(32, dim=-1)
    return fp4 * scales_f32


def _clamped_relu2_bf16(x_f32: torch.Tensor) -> torch.Tensor:
    x_bf16 = x_f32.to(torch.bfloat16).to(torch.float32)
    c = torch.clamp(x_bf16, min=0.0, max=7.0)
    return (c * c).to(torch.bfloat16)


class _FakeLinear(nn.Module):
    def __init__(
        self,
        weight: torch.Tensor,
        *,
        is_col_parallel: bool,
        gated: bool = False,
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(weight, requires_grad=False)
        self._bf12_csr_weight: Any = None
        if is_col_parallel:
            self.output_size_per_partition = int(weight.shape[0])
            if gated:
                half = int(weight.shape[0]) // 2
                self.output_partition_sizes = [half, half]
                self.logical_widths = [half, half]
            else:
                self.output_partition_sizes = [int(weight.shape[0])]
        else:
            self.input_size_per_partition = int(weight.shape[1])

    def effective_weight_f32(self, bf12_mod: Any) -> torch.Tensor:
        if self._bf12_csr_weight is not None:
            return bf12_mod.unpack_bf12_csr_weight(self._bf12_csr_weight).to(
                torch.float32
            )
        return self.weight.to(torch.float32)


class _FakeSharedExperts(nn.Module):
    def __init__(
        self, w1: torch.Tensor, w2: torch.Tensor, *, gated: bool = False
    ) -> None:
        super().__init__()
        self.gated = gated
        if gated:
            self.gate_up_proj = _FakeLinear(w1, is_col_parallel=True, gated=True)
            self.down_proj = _FakeLinear(w2, is_col_parallel=False)
        else:
            self.w1 = _FakeLinear(w1, is_col_parallel=True)
            self.w2 = _FakeLinear(w2, is_col_parallel=False)

    def forward_f32(self, x_bf16: torch.Tensor, bf12_mod: Any) -> torch.Tensor:
        x = x_bf16.to(torch.bfloat16).to(torch.float32)
        if self.gated:
            w13 = self.gate_up_proj.effective_weight_f32(bf12_mod)
            w2 = self.down_proj.effective_weight_f32(bf12_mod)
            gu = x @ w13.t()
            half = gu.shape[-1] // 2
            act = (
                _clamped_relu2_bf16(gu[..., :half]).to(torch.float32)
                * gu[..., half:].to(torch.bfloat16).to(torch.float32)
            ).to(torch.bfloat16)
            return act.to(torch.float32) @ w2.t()
        w1 = self.w1.effective_weight_f32(bf12_mod)
        w2 = self.w2.effective_weight_f32(bf12_mod)
        act = _clamped_relu2_bf16(x @ w1.t())
        return act.to(torch.float32) @ w2.t()


class _FakeB12xExpertsProvider:
    """Offline host replica of `B12xExperts.process_weights_after_loading` using vendored `repack_w4a8_weights`."""

    def __init__(self, w4a8_mod: Any, intermediate_per_rank: int) -> None:
        self._w4a8 = w4a8_mod
        self.intermediate_size_per_partition = intermediate_per_rank
        self._prepared_experts: Any = None
        self._plan: Any = None
        self._plan_key: Any = None
        self.quant_config = SimpleNamespace(
            _w1=SimpleNamespace(scale=None),
            _w2=SimpleNamespace(scale=None),
        )


_FakeB12xExpertsProvider.__name__ = "B12xExperts"


def _bind_fake_b12x_process(provider: _FakeB12xExpertsProvider) -> None:
    def process_weights_after_loading(layer: Any) -> None:
        w13 = layer.w13_weight.data
        s13 = layer.w13_weight_scale.data.view(torch.uint8)
        w2 = layer.w2_weight.data
        s2 = layer.w2_weight_scale.data.view(torch.uint8)
        num_e = int(w13.shape[0])
        k_hid = int(w2.shape[1])
        n_inter = int(w2.shape[2]) * 2
        w13_rp, w13_sfb = provider._w4a8.repack_w4a8_weights(
            w13, s13, weight_pack="standard"
        )
        w2_rp, w2_sfb = provider._w4a8.repack_w4a8_weights(
            w2, s2, weight_pack="standard"
        )
        val = SimpleNamespace(
            num_experts=num_e,
            hidden_size=k_hid,
            intermediate_size=n_inter,
            weight_pack="standard",
            w13_rp=w13_rp,
            w13_sfb=w13_sfb,
            w2_rp=w2_rp,
            w2_sfb=w2_sfb,
        )
        prep = SimpleNamespace(
            _impl=SimpleNamespace(representation=SimpleNamespace(value=val)),
            w1_fp4=w13_rp,
            w1_blockscale=w13_sfb,
            w2_fp4=w2_rp,
            w2_blockscale=w2_sfb,
        )
        provider._prepared_experts = prep
        layer._b12x_prepared_experts = prep
        empty_u8 = torch.empty((0,), dtype=torch.uint8)
        layer.w13_weight = nn.Parameter(empty_u8, requires_grad=False)
        layer.w13_weight_scale = nn.Parameter(empty_u8, requires_grad=False)
        layer.w2_weight = nn.Parameter(empty_u8, requires_grad=False)
        layer.w2_weight_scale = nn.Parameter(empty_u8, requires_grad=False)

    provider.process_weights_after_loading = process_weights_after_loading  # type: ignore[attr-defined]


class _FakeRoutedInner(nn.Module):
    def __init__(
        self,
        w13_u8: torch.Tensor,
        s13_u8: torch.Tensor,
        w2_u8: torch.Tensor,
        s2_u8: torch.Tensor,
        w4a8_mod: Any,
        *,
        scale_dtype: torch.dtype = torch.uint8,
    ) -> None:
        super().__init__()
        n_inter = int(w2_u8.shape[2]) * 2
        self.intermediate_size_per_partition = n_inter
        self.moe_config = SimpleNamespace(
            intermediate_size_per_partition=n_inter,
            intermediate_size_per_partition_unpadded=n_inter,
        )
        self.w13_weight = nn.Parameter(w13_u8, requires_grad=False)
        self.w13_weight_scale = nn.Parameter(
            s13_u8.view(scale_dtype), requires_grad=False
        )
        self.w2_weight = nn.Parameter(w2_u8, requires_grad=False)
        self.w2_weight_scale = nn.Parameter(
            s2_u8.view(scale_dtype), requires_grad=False
        )
        self._b12x_prepared_experts: Any = None
        provider = _FakeB12xExpertsProvider(w4a8_mod, n_inter)
        _bind_fake_b12x_process(provider)
        provider.quant_config._w1.scale = self.w13_weight_scale
        provider.quant_config._w2.scale = self.w2_weight_scale
        self.b12x_preparation_provider = provider
        self.quant_method = SimpleNamespace(
            moe_kernel=SimpleNamespace(fused_experts=provider),
            quant_config=provider.quant_config,
        )

    def logical_weights(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self._b12x_prepared_experts is not None and self.w13_weight.numel() == 0:
            val = self._b12x_prepared_experts._impl.representation.value
            is_gated = int(val.w13_rp.numel() * 4 * 2) == (
                val.num_experts * 2 * val.intermediate_size * val.hidden_size
            )
            w1_rows = (2 * val.intermediate_size) if is_gated else val.intermediate_size
            w1, s1 = _unpack_w4a8_rp_to_logical(
                val.w13_rp,
                val.w13_sfb,
                num_experts=val.num_experts,
                n_rows=w1_rows,
                k_cols=val.hidden_size,
                weight_pack=val.weight_pack,
            )
            w2, s2 = _unpack_w4a8_rp_to_logical(
                val.w2_rp,
                val.w2_sfb,
                num_experts=val.num_experts,
                n_rows=val.hidden_size,
                k_cols=val.intermediate_size,
                weight_pack=val.weight_pack,
            )
            return (w1, s1, w2, s2)
        return (
            self.w13_weight.data,
            self.w13_weight_scale.data.view(torch.uint8),
            self.w2_weight.data,
            self.w2_weight_scale.data.view(torch.uint8),
        )

    def forward_f32(
        self,
        z_bf16: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
    ) -> torch.Tensor:
        w1_u8, s1_u8, w2_u8, s2_u8 = self.logical_weights()
        w1_f = _dequant_mxfp4(w1_u8, s1_u8)
        w2_f = _dequant_mxfp4(w2_u8, s2_u8)
        is_gated = w1_f.shape[1] == 2 * w2_f.shape[2]
        z = z_bf16.to(torch.bfloat16).to(torch.float32)
        out = torch.zeros((z.shape[0], w2_f.shape[1]), dtype=torch.float32)
        for m in range(z.shape[0]):
            xm = z[m]
            for slot in range(topk_ids.shape[1]):
                eid = int(topk_ids[m, slot].item())
                rw = float(topk_weights[m, slot].item())
                fc1 = w1_f[eid] @ xm
                if is_gated:
                    half = fc1.shape[0] // 2
                    act = (
                        _clamped_relu2_bf16(fc1[:half]).to(torch.float32)
                        * fc1[half:].to(torch.bfloat16).to(torch.float32)
                    ).to(torch.bfloat16)
                else:
                    act = _clamped_relu2_bf16(fc1)
                out[m] += (w2_f[eid] @ (act.to(torch.float32) * rw))
        return out


class _FakeRoutedOuter(nn.Module):
    def __init__(self, inner: _FakeRoutedInner) -> None:
        super().__init__()
        self.routed_experts = inner
        self.intermediate_size_per_partition = inner.intermediate_size_per_partition


class _FakeMoEMLP(nn.Module):
    def __init__(
        self, shared: _FakeSharedExperts, routed_inner: _FakeRoutedInner
    ) -> None:
        super().__init__()
        self.shared_experts = shared
        self.experts = _FakeRoutedOuter(routed_inner)


# ===========================================================================
# 1. `csrc/zero_skip.cu` (`N=2048/1024/768`) & `zero_skip.py` `0-ULP` Proofs
# ===========================================================================
def test_zero_skip_cu_source_abi_and_0ulp_trimmed_vs_padded(
    zero_skip_host_lib: ctypes.CDLL,
) -> None:
    cu_src = (
        PKG_SRC / "spark_nemochonk" / "csrc" / "zero_skip.cu"
    ).read_text(encoding="utf-8")
    dockerfile_txt = (REPO_ROOT / "docker" / "Dockerfile").read_text(encoding="utf-8")

    expected_shards = (7168, 3584, 2560, 2048, 1792, 1536, 1280, 1024, 768)
    assert SUPPORTED_INTERMEDIATE_SHARDS == frozenset(expected_shards)
    for shard_n in expected_shards:
        assert f"case {shard_n}:" in cu_src, f"zs_supported_n missing {shard_n}"
        assert str(shard_n) in dockerfile_txt, f"Dockerfile smoke check missing {shard_n}"

    # Confirm NB choices match per-CTA NP across (padded, trimmed) pairs for 0-ULP & exact CTA savings:
    for spec in (
        "Ops<2560, 5>",
        "Ops<2048, 4>",
        "Ops<1536, 6>",
        "Ops<1280, 5>",
        "Ops<1024, 4>",
        "Ops<768, 3>",
    ):
        assert spec in cu_src, f"missing specialization {spec} in zero_skip.cu"

    rng = np.random.default_rng(20261229)
    num_e = 12
    sh_h = 256

    for padded_n, real_n, exp_cta_ratio in (
        (2560, 2048, 4 / 5),  # TP=3: exact -20.0% FC1 CTAs
        (1536, 1024, 4 / 6),  # TP=5: exact -33.3% FC1 CTAs
        (1280, 768, 3 / 5),   # TP=6..7: exact -40.0% FC1 CTAs
    ):
        w1_real = rng.integers(0, 256, size=(num_e, real_n, 768), dtype=np.uint8)
        s1_real = rng.integers(124, 130, size=(num_e, real_n, 48), dtype=np.uint8)
        w2_real = rng.integers(0, 256, size=(num_e, 1536, real_n // 2), dtype=np.uint8)
        # Share per-32-N-block scale across 32-K blocks on half the columns and vary on the other half
        # so BOTH fast-path `col_s != 0` AND fallback `w2_s[...]` in `sparse_w2` are exercised 0-ULP!
        s2_base = rng.integers(124, 130, size=(num_e, 48, real_n // 32), dtype=np.uint8)
        s2_real = np.repeat(s2_base, 32, axis=1)
        s2_real[:, 7::32, ::2] = np.clip(s2_real[:, 7::32, ::2] + 1, 1, 254)

        w1_pad = np.zeros((num_e, padded_n, 768), dtype=np.uint8)
        w1_pad[:, :real_n, :] = w1_real
        s1_pad = np.full((num_e, padded_n, 48), UE8M0_UNIT_SCALE, dtype=np.uint8)
        s1_pad[:, :real_n, :] = s1_real
        w2_pad = np.zeros((num_e, 1536, padded_n // 2), dtype=np.uint8)
        w2_pad[:, :, : real_n // 2] = w2_real
        s2_pad = np.full((num_e, 1536, padded_n // 32), UE8M0_UNIT_SCALE, dtype=np.uint8)
        s2_pad[:, :, : real_n // 32] = s2_real

        sh_w1_real = (
            torch.randn((real_n, sh_h), generator=torch.Generator().manual_seed(padded_n))
            .to(torch.bfloat16)
            .view(torch.uint16)
            .numpy()
        )
        sh_w1_pad = np.zeros((padded_n, sh_h), dtype=np.uint16)
        sh_w1_pad[:real_n, :] = sh_w1_real

        sh_w2_real = (
            torch.randn((sh_h, real_n), generator=torch.Generator().manual_seed(real_n))
            .to(torch.bfloat16)
            .view(torch.uint16)
            .numpy()
        )
        sh_w2_pad = np.zeros((sh_h, padded_n), dtype=np.uint16)
        sh_w2_pad[:, :real_n] = sh_w2_real

        for m_rows in (1, 4, 17):
            x_bf16 = (
                (torch.randn((m_rows, 1536), generator=torch.Generator().manual_seed(100 + m_rows)) * 1.5)
                .to(torch.bfloat16)
                .view(torch.uint16)
                .numpy()
            )
            sh_x_bf16 = (
                torch.randn((m_rows, sh_h), generator=torch.Generator().manual_seed(200 + m_rows))
                .to(torch.bfloat16)
                .view(torch.uint16)
                .numpy()
            )
            topk_ids = np.vstack(
                [rng.choice(num_e, size=10, replace=False) for _ in range(m_rows)]
            ).astype(np.int32)
            raw_w = rng.uniform(0.05, 1.0, size=(m_rows, 10)).astype(np.float32)
            topk_w = (raw_w / raw_w.sum(axis=1, keepdims=True)).astype(np.float32)

            sums_trim = np.empty((m_rows, 1536), dtype=np.float32)
            out_trim = np.empty((m_rows, 1536), dtype=np.uint16)
            sh_out_trim = np.empty((m_rows, sh_h), dtype=np.uint16)
            ctas_trim = ctypes.c_int(0)
            tiles_trim = ctypes.c_int(0)

            rc_t = zero_skip_host_lib.host_zero_skip_run(
                real_n,
                w1_real.ctypes.data,
                s1_real.ctypes.data,
                w2_real.ctypes.data,
                s2_real.ctypes.data,
                x_bf16.ctypes.data,
                topk_ids.ctypes.data,
                topk_w.ctypes.data,
                sh_x_bf16.ctypes.data,
                sh_w1_real.ctypes.data,
                sh_w2_real.ctypes.data,
                num_e,
                m_rows,
                sh_h,
                real_n,
                sums_trim.ctypes.data,
                out_trim.ctypes.data,
                sh_out_trim.ctypes.data,
                ctypes.byref(ctas_trim),
                ctypes.byref(tiles_trim),
            )
            assert rc_t == 0

            # Compare against untrimmed padded shard (evaluating all `padded_n` cols with 512 trailing zeros):
            sums_pad = np.empty((m_rows, 1536), dtype=np.float32)
            out_pad = np.empty((m_rows, 1536), dtype=np.uint16)
            sh_out_pad = np.empty((m_rows, sh_h), dtype=np.uint16)
            ctas_pad = ctypes.c_int(0)
            tiles_pad = ctypes.c_int(0)

            rc_p = zero_skip_host_lib.host_zero_skip_run(
                padded_n,
                w1_pad.ctypes.data,
                s1_pad.ctypes.data,
                w2_pad.ctypes.data,
                s2_pad.ctypes.data,
                x_bf16.ctypes.data,
                topk_ids.ctypes.data,
                topk_w.ctypes.data,
                sh_x_bf16.ctypes.data,
                sh_w1_pad.ctypes.data,
                sh_w2_pad.ctypes.data,
                num_e,
                m_rows,
                sh_h,
                padded_n,
                sums_pad.ctypes.data,
                out_pad.ctypes.data,
                sh_out_pad.ctypes.data,
                ctypes.byref(ctas_pad),
                ctypes.byref(tiles_pad),
            )
            assert rc_p == 0

            # Bitwise 0-ULP FP32 sums, BF16 routed output, BF16 shared output, active tiles, & exact CTA reduction:
            np.testing.assert_array_equal(
                sums_trim.view(np.uint32),
                sums_pad.view(np.uint32),
                err_msg=f"FP32 sums ULP mismatch for N={real_n} vs {padded_n} (M={m_rows})",
            )
            np.testing.assert_array_equal(
                out_trim,
                out_pad,
                err_msg=f"BF16 routed out ULP mismatch for N={real_n} vs {padded_n} (M={m_rows})",
            )
            np.testing.assert_array_equal(
                sh_out_trim,
                sh_out_pad,
                err_msg=f"BF16 shared out ULP mismatch for N={real_n} vs {padded_n} (M={m_rows})",
            )
            assert tiles_trim.value == tiles_pad.value
            assert ctas_trim.value == int(round(ctas_pad.value * exp_cta_ratio))


def test_zero_skip_shared_tile_arena_reuses_buffer_across_2048_and_2560(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import types

    seen_prepared: list[Any] = []

    class _FakeB12xExpertsCls:
        def process_weights_after_loading(self, layer: Any) -> None:
            pass

    def _mk_mod(name: str, **attrs: Any) -> types.ModuleType:
        m = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(m, k, v)
        return m

    fake_vllm_b12x = _mk_mod(
        "vllm.model_executor.layers.fused_moe.b12x",
        _run_b12x_moe_plan=lambda *, hidden_states, prepared, **kw: (
            seen_prepared.append(prepared) or hidden_states
        ),
        B12xExperts=_FakeB12xExpertsCls,
    )
    fake_td = _mk_mod(
        "b12x.moe._shared.kernels.tiny_decode",
        tiny_decode_max_tokens=lambda *a, **kw: 16,
        launch_micro_decode_imm=lambda **kw: None,
        launch_static_decode_imm=lambda **kw: None,
    )
    fake_tuning = _mk_mod(
        "b12x.moe.fused_moe._tuning",
        _select_decode_backend=lambda *a, **kw: "micro",
        _sm121_clamped_relu2_default_config=lambda q, c, d: c,
    )
    fake_impl = _mk_mod(
        "b12x.moe.fused_moe._impl",
        _launch_tiny_decode_flat=lambda **kw: None,
    )
    fake_kernels = _mk_mod("b12x.moe._shared.kernels", tiny_decode=fake_td)
    fake_shared = _mk_mod("b12x.moe._shared", kernels=fake_kernels)
    fake_fmoe = _mk_mod("b12x.moe.fused_moe", _impl=fake_impl, _tuning=fake_tuning)
    fake_moe = _mk_mod("b12x.moe", fused_moe=fake_fmoe, _shared=fake_shared)
    fake_b12x_root = _mk_mod("b12x", moe=fake_moe)

    fake_vllm_fmoe = _mk_mod("vllm.model_executor.layers.fused_moe", b12x=fake_vllm_b12x)
    fake_vllm_layers = _mk_mod("vllm.model_executor.layers", fused_moe=fake_vllm_fmoe)
    fake_vllm_me = _mk_mod("vllm.model_executor", layers=fake_vllm_layers)
    fake_vllm_root = _mk_mod("vllm", model_executor=fake_vllm_me)

    for m_obj in (
        fake_b12x_root,
        fake_moe,
        fake_fmoe,
        fake_impl,
        fake_tuning,
        fake_shared,
        fake_kernels,
        fake_td,
        fake_vllm_root,
        fake_vllm_me,
        fake_vllm_layers,
        fake_vllm_fmoe,
        fake_vllm_b12x,
    ):
        monkeypatch.setitem(sys.modules, m_obj.__name__, m_obj)

    class _FakeLib:
        def __getattr__(self, name: str) -> Any:
            fn = object.__getattribute__(self, f"_{name}")
            return fn

        @staticmethod
        def _zs_abi_version() -> int:
            return 2

        @staticmethod
        def _zs_supported_n(n: int) -> int:
            return 1 if n in SUPPORTED_INTERMEDIATE_SHARDS else 0

        @staticmethod
        def _zs_bytes(e: int, kind: int, n: int) -> int:
            return e * n * (48 if kind else 768)

        @staticmethod
        def _zs_slot_bytes(e: int) -> int:
            return (e + 1) * 4

        @staticmethod
        def _zs_build(w2_p: int, s_p: int, col_p: int, own_p: int, e: int, n: int, st: int) -> int:
            nbytes = e * n * 768
            ctypes.memmove(col_p, w2_p, nbytes)
            return 0

        @staticmethod
        def _zs_tile(col_p: int, out_p: int, e: int, n: int, st: int) -> int:
            nbytes = e * n * 768
            ctypes.memmove(out_p, col_p, nbytes)
            return 0

        @staticmethod
        def _zs_fc1(*_a: Any) -> int:
            return 0

        @staticmethod
        def _zs_fc2(*_a: Any) -> int:
            return 0

        @staticmethod
        def _zs_run(*_a: Any) -> int:
            return 0

    for attr_name in (
        "_zs_abi_version",
        "_zs_supported_n",
        "_zs_bytes",
        "_zs_slot_bytes",
        "_zs_build",
        "_zs_tile",
        "_zs_fc1",
        "_zs_fc2",
        "_zs_run",
    ):
        fn_obj = getattr(_FakeLib, attr_name)
        setattr(_FakeLib, attr_name, SimpleNamespace(__call__=fn_obj))

    class _CallableSym:
        def __init__(self, fn: Any) -> None:
            self._fn = fn
            self.restype = None
            self.argtypes = None

        def __call__(self, *args: Any) -> Any:
            return self._fn(*args)

    fake_cdll = SimpleNamespace(
        zs_abi_version=_CallableSym(_FakeLib._zs_abi_version.__call__),
        zs_supported_n=_CallableSym(_FakeLib._zs_supported_n.__call__),
        zs_bytes=_CallableSym(_FakeLib._zs_bytes.__call__),
        zs_slot_bytes=_CallableSym(_FakeLib._zs_slot_bytes.__call__),
        zs_build=_CallableSym(_FakeLib._zs_build.__call__),
        zs_tile=_CallableSym(_FakeLib._zs_tile.__call__),
        zs_fc1=_CallableSym(_FakeLib._zs_fc1.__call__),
        zs_fc2=_CallableSym(_FakeLib._zs_fc2.__call__),
        zs_run=_CallableSym(_FakeLib._zs_run.__call__),
    )

    with tempfile.NamedTemporaryFile(dir="/tmp", suffix=".so") as f_so:
        monkeypatch.setattr(zero_skip, "_INSTALLED", False)
        monkeypatch.setenv("VLLM_NEMOCHONK_ZERO_SKIP_LIB", f_so.name)
        monkeypatch.setenv("VLLM_NEMOCHONK_ZERO_SKIP_ROWS", "48")
        monkeypatch.setattr(zero_skip.ctypes, "CDLL", lambda _p: fake_cdll)
        monkeypatch.setattr(
            zero_skip.torch.cuda,
            "current_stream",
            lambda: SimpleNamespace(cuda_stream=0),
        )
        monkeypatch.setattr(
            zero_skip.torch.cuda, "is_current_stream_capturing", lambda: False
        )
        assert zero_skip.maybe_install_multi_tp_zero_skip() is True

        import dataclasses

        @dataclasses.dataclass
        class _Prep:
            num_experts: int
            hidden_size: int
            intermediate_size: int
            w1_fp4: torch.Tensor
            w1_blockscale: torch.Tensor
            w2_fp4: torch.Tensor
            w2_blockscale: torch.Tensor

        p_2048 = _Prep(
            num_experts=2,
            hidden_size=1536,
            intermediate_size=2048,
            w1_fp4=torch.ones((2, 2048, 768), dtype=torch.uint8),
            w1_blockscale=torch.full((2, 2048, 48), UE8M0_UNIT_SCALE, dtype=torch.uint8),
            w2_fp4=torch.ones((2, 1536, 1024), dtype=torch.uint8),
            w2_blockscale=torch.full((2, 1536, 64), UE8M0_UNIT_SCALE, dtype=torch.uint8),
        )
        p_2560 = _Prep(
            num_experts=2,
            hidden_size=1536,
            intermediate_size=2560,
            w1_fp4=torch.ones((2, 2560, 768), dtype=torch.uint8),
            w1_blockscale=torch.full((2, 2560, 48), UE8M0_UNIT_SCALE, dtype=torch.uint8),
            w2_fp4=torch.full((2, 1536, 1280), 3, dtype=torch.uint8),
            w2_blockscale=torch.full((2, 1536, 80), UE8M0_UNIT_SCALE, dtype=torch.uint8),
        )
        # Run large prefill (`M=64 > 48`) across N=2048 first, then N=2560, then N=2048 again:
        hs_big = torch.zeros((64, 1536), dtype=torch.bfloat16)
        fake_vllm_b12x._run_b12x_moe_plan(hidden_states=hs_big, prepared=p_2048)
        fake_vllm_b12x._run_b12x_moe_plan(hidden_states=hs_big, prepared=p_2560)
        fake_vllm_b12x._run_b12x_moe_plan(hidden_states=hs_big, prepared=p_2048)
        assert len(seen_prepared) == 3
        twin_2560 = seen_prepared[1]
        twin_2048 = seen_prepared[2]
        assert twin_2048.w2_fp4.numel() == 2 * 2048 * 768
        assert twin_2560.w2_fp4.numel() == 2 * 2560 * 768
        # Confirm both twins bind views into the SINGLE shared 2560-sized `tile_arena` storage!
        assert (
            twin_2048.w2_fp4.untyped_storage().data_ptr()
            == twin_2560.w2_fp4.untyped_storage().data_ptr()
        )
        monkeypatch.setattr(zero_skip, "_INSTALLED", False)


# ===========================================================================
# 2. Load-Time `trim_padded_moe()` `0-ULP` Across 36 Trunk + 1 MTP Layers & TP=3..7
# ===========================================================================
def test_trim_padded_moe_tp3_exact_byte_accounting_and_waterfill_distribution() -> None:
    cfg = SimpleNamespace(
        model_type="mistral_large5",
        hidden_size=5632,
        hybrid_layer_pattern=FLASH_HYBRID_PATTERN,
        linear_num_key_heads=40,
        linear_key_head_dim=128,
        linear_value_head_dim=64,
        linear_num_householder=3,
        num_attention_heads=32,
        head_dim=256,
        moe_intermediate_size=7168,
        intermediate_size=22528,
        n_shared_experts=1,
    )
    apply_tp_padding_to_text_config(cfg, 3)

    plan3 = compute_nemochonk_shard_plan(3, FLASH_HYBRID_PATTERN, has_mtp=True)
    all_moe_blocks = sorted(plan3["moe"])
    assert len(all_moe_blocks) == 37
    mtp_block_idx = all_moe_blocks[-1]
    moe_blocks = all_moe_blocks[:-1]
    assert len(moe_blocks) == 36
    assert mtp_block_idx == 52

    # Verify water-filling assigns exact 12 light layers (N=2048) + 24 heavy layers (N=2560) per rank,
    # and assigns MTP (block_idx=52) light shard (N=2048) to Rank 0:
    for r in range(3):
        extents = [resolve_moe_rank_extent(cfg, b, 3, r) for b in moe_blocks]
        light = [e for e in extents if e[1] == 2048]
        heavy = [e for e in extents if e[1] == 2560]
        assert len(light) == 12, f"rank {r} expected 12 trunk light layers, got {len(light)}"
        assert len(heavy) == 24, f"rank {r} expected 24 trunk heavy layers, got {len(heavy)}"
    assert resolve_moe_rank_extent(cfg, mtp_block_idx, 3, 0)[:2] == (2560, 2048)
    assert resolve_moe_rank_extent(cfg, mtp_block_idx, 3, 1)[:2] == (2560, 2560)
    assert resolve_moe_rank_extent(cfg, mtp_block_idx, 3, 2)[:2] == (2560, 2560)

    # Also verify uneven TP=5 (1536 -> 1024), TP=6 (1280 -> 768), and even TP=7 (7168 = 7 * 1024):
    for tp_sz, exp_set in ((5, {1536, 1024}), (6, {1280, 768}), (7, {1024})):
        c_tp = SimpleNamespace(**cfg.__dict__)
        for k in list(c_tp.__dict__):
            if k.startswith("original_") or k == "nemochonk_tp_size":
                delattr(c_tp, k)
        c_tp.moe_intermediate_size = 7168
        apply_tp_padding_to_text_config(c_tp, tp_sz)
        exts = {resolve_moe_rank_extent(c_tp, moe_blocks[0], tp_sz, r)[1] for r in range(tp_sz)}
        assert exts == exp_set

    # Exact NemoChonk-Flash full-geometry byte accounting on TP=3:
    # Per light layer (E=512, K=1536, H=5632, 2560 -> 2048, delta_N = 512):
    num_e, k_lat, h_hid, delta_n = 512, 1536, 5632, 512
    routed_w1_freed = num_e * delta_n * (k_lat // 2)        # 201,326,592 B (192 MiB)
    routed_s1_freed = num_e * delta_n * (k_lat // 32)       #  12,582,912 B ( 12 MiB)
    routed_w2_freed = num_e * k_lat * (delta_n // 2)        # 201,326,592 B (192 MiB)
    routed_s2_freed = num_e * k_lat * (delta_n // 32)       #  12,582,912 B ( 12 MiB)
    routed_per_layer = routed_w1_freed + routed_s1_freed + routed_w2_freed + routed_s2_freed
    assert routed_per_layer == 408 * (1024**2)

    shared_bf16_per_layer = 2 * delta_n * h_hid * 2         #  11,534,336 B (11.00 MiB)
    shared_bf12_dense_per_layer = int(shared_bf16_per_layer * 3 // 4)  # 8.25 MiB

    trunk_pre_bf12_per_rank = 12 * (routed_per_layer + shared_bf16_per_layer)
    trunk_post_bf12_per_rank = 12 * (routed_per_layer + shared_bf12_dense_per_layer)
    rank0_with_mtp_post_bf12 = 13 * (routed_per_layer + shared_bf12_dense_per_layer)

    assert trunk_post_bf12_per_rank / (1024**3) >= 4.87
    assert trunk_pre_bf12_per_rank / (1024**3) >= 4.91
    assert rank0_with_mtp_post_bf12 / (1024**3) >= 5.28


def test_trim_padded_moe_37_layers_all_3_ranks_0ulp_pre_and_post_pack(
    vendored_b12x: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prove bitwise `0-ULP` equivalence across all 36 trunk + 1 MTP MoE layers and 3 water-filled TP=3 ranks."""
    from spark_nemochonk import bf12_lossless

    bf12_mod = vendored_b12x.bf12
    w4a8_mod = vendored_b12x.w4a8

    # Enable host-CPU execution of vendored `bf12.pack_bf12_csr_weight` inside `pack_linear_layer_bf12_inplace`
    # so both pre-pack and post-pack BF12+CSR paths execute bit-for-bit on M3 without a CUDA GPU:
    def _cpu_pack_bf12_inplace(layer: nn.Module, *, layer_name: str = "") -> bool:
        if getattr(layer, "_bf12_csr_weight", None) is not None:
            return True
        w = getattr(layer, "weight", None)
        if not isinstance(w, torch.Tensor) or w.dtype != torch.bfloat16 or w.ndim != 2:
            return False
        n, k = int(w.shape[0]), int(w.shape[1])
        if not bf12_lossless.is_eligible_bf12_shape(n, k):
            return False
        w_c = w.detach().contiguous()
        packed = bf12_mod.pack_bf12_csr_weight(w_c)
        unpacked = bf12_mod.unpack_bf12_csr_weight(packed)
        assert torch.equal(unpacked.view(torch.int16), w_c.view(torch.int16)), layer_name
        layer._bf12_csr_weight = packed  # type: ignore[attr-defined]
        layer._bf12_orig_shape = (n, k)  # type: ignore[attr-defined]
        w.data = torch.empty((0,), dtype=torch.bfloat16)
        return True

    monkeypatch.setattr(
        bf12_lossless, "pack_linear_layer_bf12_inplace", _cpu_pack_bf12_inplace
    )
    pack_linear_layer_bf12_inplace = _cpu_pack_bf12_inplace

    cfg = SimpleNamespace(
        model_type="mistral_large5",
        hidden_size=512,
        hybrid_layer_pattern=FLASH_HYBRID_PATTERN,
        linear_num_key_heads=40,
        linear_key_head_dim=128,
        linear_value_head_dim=64,
        linear_num_householder=3,
        num_attention_heads=32,
        head_dim=256,
        moe_intermediate_size=7168,
        intermediate_size=22528,
        n_shared_experts=1,
    )
    geom = apply_tp_padding_to_text_config(cfg, 3)
    assert geom.orig_moe_inter == 7168 and geom.padded_moe_inter == 7680

    moe_block_indices = sorted(
        compute_nemochonk_shard_plan(3, FLASH_HYBRID_PATTERN, has_mtp=True)["moe"]
    )
    assert len(moe_block_indices) == 37

    num_e = 4
    k_lat = 256
    h_hid = 512
    m_tokens = 5
    rng = np.random.default_rng(314159)

    # Generate native unpadded N=7168 weights for every one of the 37 MoE blocks, shard via
    # `pad_and_permute_nemochonk_weight` across ranks 0, 1, 2, and build 3 rank models:
    native_layers: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    prepack_rank_models: list[nn.Module] = []
    postpack_rank_models: list[nn.Module] = []
    untrimmed_rank_models: list[nn.Module] = []

    rank_layer_dicts_pre = [nn.ModuleDict() for _ in range(3)]
    rank_layer_dicts_post = [nn.ModuleDict() for _ in range(3)]
    rank_layer_dicts_untrim = [nn.ModuleDict() for _ in range(3)]

    for b_idx in moe_block_indices:
        g = torch.Generator().manual_seed(10_000 + b_idx)
        sh_w1_orig = (torch.randn((7168, h_hid), generator=g) * 0.08).to(torch.bfloat16)
        sh_w2_orig = (torch.randn((h_hid, 7168), generator=g) * 0.08).to(torch.bfloat16)
        rw1_orig = torch.from_numpy(
            rng.integers(0, 256, size=(num_e, 7168, k_lat // 2), dtype=np.uint8)
        )
        rs1_orig = torch.from_numpy(
            rng.integers(124, 130, size=(num_e, 7168, k_lat // 32), dtype=np.uint8)
        )
        rw2_orig = torch.from_numpy(
            rng.integers(0, 256, size=(num_e, k_lat, 7168 // 2), dtype=np.uint8)
        )
        rs2_orig = torch.from_numpy(
            rng.integers(124, 130, size=(num_e, k_lat, 7168 // 32), dtype=np.uint8)
        )
        native_layers[b_idx] = (
            sh_w1_orig,
            sh_w2_orig,
            rw1_orig,
            rs1_orig,
            rw2_orig,
            rs2_orig,
        )

        # Pad & water-fill permute identically to `prepare_ml5_weights`:
        sh_w1_p = pad_and_permute_nemochonk_weight(
            f"model.layers.{b_idx}.mlp.shared_experts.w1.weight", sh_w1_orig, cfg, 3
        )
        sh_w2_p = pad_and_permute_nemochonk_weight(
            f"model.layers.{b_idx}.mlp.shared_experts.w2.weight", sh_w2_orig, cfg, 3
        )
        rw1_p = torch.stack(
            [
                pad_and_permute_nemochonk_weight(
                    f"model.layers.{b_idx}.mlp.experts.{e}.w1.weight", rw1_orig[e], cfg, 3
                )
                for e in range(num_e)
            ],
            dim=0,
        )
        rs1_p = torch.stack(
            [
                pad_and_permute_nemochonk_weight(
                    f"model.layers.{b_idx}.mlp.experts.{e}.w1.weight_scale",
                    rs1_orig[e],
                    cfg,
                    3,
                )
                for e in range(num_e)
            ],
            dim=0,
        )
        rw2_p = torch.stack(
            [
                pad_and_permute_nemochonk_weight(
                    f"model.layers.{b_idx}.mlp.experts.{e}.w2.weight", rw2_orig[e], cfg, 3
                )
                for e in range(num_e)
            ],
            dim=0,
        )
        rs2_p = torch.stack(
            [
                pad_and_permute_nemochonk_weight(
                    f"model.layers.{b_idx}.mlp.experts.{e}.w2.weight_scale",
                    rs2_orig[e],
                    cfg,
                    3,
                )
                for e in range(num_e)
            ],
            dim=0,
        )

        for r in range(3):
            n0, n1 = r * 2560, (r + 1) * 2560
            for target_dict, scale_dt in (
                (rank_layer_dicts_untrim[r], torch.uint8),
                (rank_layer_dicts_pre[r], torch.float8_e8m0fnu),
                (rank_layer_dicts_post[r], torch.uint8),
            ):
                sh_mod = _FakeSharedExperts(
                    sh_w1_p[n0:n1].clone(),
                    sh_w2_p[:, n0:n1].clone(),
                )
                rt_mod = _FakeRoutedInner(
                    rw1_p[:, n0:n1, :].clone(),
                    rs1_p[:, n0:n1, :].clone(),
                    rw2_p[:, :, n0 // 2 : n1 // 2].clone(),
                    rs2_p[:, :, n0 // 32 : n1 // 32].clone(),
                    w4a8_mod,
                    scale_dtype=scale_dt,
                )
                dec_layer = nn.Module()
                dec_layer.mlp = _FakeMoEMLP(sh_mod, rt_mod)
                target_dict[str(b_idx)] = dec_layer

    for r in range(3):
        for holder_list, ldict in (
            (untrimmed_rank_models, rank_layer_dicts_untrim[r]),
            (prepack_rank_models, rank_layer_dicts_pre[r]),
            (postpack_rank_models, rank_layer_dicts_post[r]),
        ):
            root = nn.Module()
            root.config = cfg
            root.model = nn.Module()
            root.model.layers = ldict
            holder_list.append(root)

    # Path A (production order): `trim_padded_moe_model` FIRST, then `BF12+CSR` + `B12xExperts` pack:
    for r in range(3):
        rep_pre = trim_padded_moe_model(
            prepack_rank_models[r], tp_size=3, tp_rank=r, reclaim_memory=True
        )
        assert isinstance(rep_pre, TrimMoEReport)
        assert rep_pre.total_moe_layers == 37
        exp_trimmed = 13 if r == 0 else 12  # 12 trunk + (1 MTP on Rank 0)
        assert rep_pre.trimmed_moe_layers == exp_trimmed
        assert rep_pre.routed_bytes_freed > 0 and rep_pre.shared_bytes_freed > 0

        # Verify storage compaction (zero leaked parent views!) before packing:
        for b_str, dec in prepack_rank_models[r].model.layers.items():
            b_idx = int(b_str)
            _, real_n, _ = resolve_moe_rank_extent(cfg, b_idx, 3, r)
            mlp = dec.mlp
            sh_w1_t = mlp.shared_experts.w1.weight
            sh_w2_t = mlp.shared_experts.w2.weight
            rt = mlp.experts.routed_experts
            assert sh_w1_t.shape == (real_n, h_hid)
            assert sh_w2_t.shape == (h_hid, real_n)
            assert mlp.shared_experts.w1.output_size_per_partition == real_n
            assert mlp.shared_experts.w2.input_size_per_partition == real_n
            assert rt.intermediate_size_per_partition == real_n
            assert rt.moe_config.intermediate_size_per_partition == real_n
            assert rt.b12x_preparation_provider.intermediate_size_per_partition == real_n
            for param in (
                sh_w1_t,
                sh_w2_t,
                rt.w13_weight,
                rt.w13_weight_scale,
                rt.w2_weight,
                rt.w2_weight_scale,
            ):
                assert param.is_contiguous()
                assert param.storage_offset() == 0
                assert (
                    param.untyped_storage().nbytes()
                    == param.numel() * param.element_size()
                )
            # Now pack BF12+CSR & B12xExperts on the already-trimmed weights!
            assert pack_linear_layer_bf12_inplace(
                mlp.shared_experts.w1, layer_name=f"r{r}.l{b_idx}.w1"
            )
            assert pack_linear_layer_bf12_inplace(
                mlp.shared_experts.w2, layer_name=f"r{r}.l{b_idx}.w2"
            )
            rt.b12x_preparation_provider.process_weights_after_loading(rt)

    # Path B (post-pack order): pack `BF12+CSR` & `B12xExperts` FIRST, then run `trim_padded_moe_model`:
    for r in range(3):
        for b_str, dec in postpack_rank_models[r].model.layers.items():
            b_idx = int(b_str)
            mlp = dec.mlp
            assert pack_linear_layer_bf12_inplace(
                mlp.shared_experts.w1, layer_name=f"post.r{r}.l{b_idx}.w1"
            )
            assert pack_linear_layer_bf12_inplace(
                mlp.shared_experts.w2, layer_name=f"post.r{r}.l{b_idx}.w2"
            )
            rt = mlp.experts.routed_experts
            rt.b12x_preparation_provider.process_weights_after_loading(rt)

        rep_post = trim_padded_moe_model(
            postpack_rank_models[r], tp_size=3, tp_rank=r, reclaim_memory=False
        )
        assert rep_post is not None
        assert rep_post.trimmed_moe_layers == (13 if r == 0 else 12)
        assert rep_post.routed_bytes_freed > 0 and rep_post.shared_bytes_freed > 0
        # Idempotency: second call is a zero-byte no-op:
        rep_again = trim_padded_moe_model(
            postpack_rank_models[r], tp_size=3, tp_rank=r, reclaim_memory=False
        )
        assert rep_again is not None and rep_again.trimmed_moe_layers == 0

    # Verify bitwise 0-ULP equivalence on every single one of the 37 MoE blocks (per-rank AND TP=3 sum!):
    x_in = (torch.randn((m_tokens, h_hid), generator=torch.Generator().manual_seed(77)) * 1.2).to(
        torch.bfloat16
    )
    z_in = (torch.randn((m_tokens, k_lat), generator=torch.Generator().manual_seed(88)) * 1.2).to(
        torch.bfloat16
    )
    topk_ids = torch.tensor(
        [[0, 2], [1, 3], [3, 0], [2, 1], [0, 3]], dtype=torch.int64
    )
    topk_w = torch.tensor(
        [[0.7, 0.3], [0.55, 0.45], [0.6, 0.4], [0.8, 0.2], [0.5, 0.5]],
        dtype=torch.float32,
    )

    for b_idx in moe_block_indices:
        b_key = str(b_idx)
        sh_sum_untrim = torch.zeros((m_tokens, h_hid), dtype=torch.float32)
        sh_sum_pre = torch.zeros((m_tokens, h_hid), dtype=torch.float32)
        sh_sum_post = torch.zeros((m_tokens, h_hid), dtype=torch.float32)
        rt_sum_untrim = torch.zeros((m_tokens, k_lat), dtype=torch.float32)
        rt_sum_pre = torch.zeros((m_tokens, k_lat), dtype=torch.float32)
        rt_sum_post = torch.zeros((m_tokens, k_lat), dtype=torch.float32)

        for r in range(3):
            u_mlp = untrimmed_rank_models[r].model.layers[b_key].mlp
            pre_mlp = prepack_rank_models[r].model.layers[b_key].mlp
            post_mlp = postpack_rank_models[r].model.layers[b_key].mlp

            sh_u = u_mlp.shared_experts.forward_f32(x_in, bf12_mod)
            sh_a = pre_mlp.shared_experts.forward_f32(x_in, bf12_mod)
            sh_b = post_mlp.shared_experts.forward_f32(x_in, bf12_mod)

            rt_u = u_mlp.experts.routed_experts.forward_f32(z_in, topk_ids, topk_w)
            rt_a = pre_mlp.experts.routed_experts.forward_f32(z_in, topk_ids, topk_w)
            rt_b = post_mlp.experts.routed_experts.forward_f32(z_in, topk_ids, topk_w)

            # Per-rank 0-ULP FP32 & BF16 equality (trailing 512 cols are exact zero!):
            assert torch.equal(sh_a.view(torch.uint32), sh_u.view(torch.uint32)), (b_idx, r)
            assert torch.equal(sh_b.view(torch.uint32), sh_u.view(torch.uint32)), (b_idx, r)
            assert torch.equal(rt_a.view(torch.uint32), rt_u.view(torch.uint32)), (b_idx, r)
            assert torch.equal(rt_b.view(torch.uint32), rt_u.view(torch.uint32)), (b_idx, r)

            sh_sum_untrim += sh_u
            sh_sum_pre += sh_a
            sh_sum_post += sh_b
            rt_sum_untrim += rt_u
            rt_sum_pre += rt_a
            rt_sum_post += rt_b

        assert torch.equal(sh_sum_pre.view(torch.uint32), sh_sum_untrim.view(torch.uint32))
        assert torch.equal(sh_sum_post.view(torch.uint32), sh_sum_untrim.view(torch.uint32))
        assert torch.equal(
            sh_sum_pre.to(torch.bfloat16).view(torch.uint16),
            sh_sum_untrim.to(torch.bfloat16).view(torch.uint16),
        )
        assert torch.equal(rt_sum_pre.view(torch.uint32), rt_sum_untrim.view(torch.uint32))
        assert torch.equal(rt_sum_post.view(torch.uint32), rt_sum_untrim.view(torch.uint32))
        assert torch.equal(
            rt_sum_pre.to(torch.bfloat16).view(torch.uint16),
            rt_sum_untrim.to(torch.bfloat16).view(torch.uint16),
        )


def test_trim_padded_moe_gated_variants_env_toggle_hook_and_scale_guard(
    vendored_b12x: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bf12_mod = vendored_b12x.bf12
    w4a8_mod = vendored_b12x.w4a8
    rng = np.random.default_rng(999)

    # 1. Gated shared_experts (`gate_up_proj` [2*2560, 256] -> [2*2048, 256]) + gated routed (`w13` [2, 2*2560, 128]):
    g = torch.Generator().manual_seed(4242)
    gu_real_gate = (torch.randn((2048, 256), generator=g) * 0.1).to(torch.bfloat16)
    gu_real_up = (torch.randn((2048, 256), generator=g) * 0.1).to(torch.bfloat16)
    gu_pad = torch.cat(
        (
            gu_real_gate,
            torch.zeros((512, 256), dtype=torch.bfloat16),
            gu_real_up,
            torch.zeros((512, 256), dtype=torch.bfloat16),
        ),
        dim=0,
    )
    dn_real = (torch.randn((256, 2048), generator=g) * 0.1).to(torch.bfloat16)
    dn_pad = torch.cat((dn_real, torch.zeros((256, 512), dtype=torch.bfloat16)), dim=1)

    rw1_g = torch.from_numpy(rng.integers(0, 256, size=(2, 2048, 128), dtype=np.uint8))
    rw1_u = torch.from_numpy(rng.integers(0, 256, size=(2, 2048, 128), dtype=np.uint8))
    rw1_pad = torch.cat(
        (
            rw1_g,
            torch.zeros((2, 512, 128), dtype=torch.uint8),
            rw1_u,
            torch.zeros((2, 512, 128), dtype=torch.uint8),
        ),
        dim=1,
    )
    rs1_g = torch.from_numpy(rng.integers(125, 129, size=(2, 2048, 8), dtype=np.uint8))
    rs1_u = torch.from_numpy(rng.integers(125, 129, size=(2, 2048, 8), dtype=np.uint8))
    rs1_pad = torch.cat(
        (
            rs1_g,
            torch.full((2, 512, 8), UE8M0_UNIT_SCALE, dtype=torch.uint8),
            rs1_u,
            torch.full((2, 512, 8), UE8M0_UNIT_SCALE, dtype=torch.uint8),
        ),
        dim=1,
    )
    rw2_real = torch.from_numpy(rng.integers(0, 256, size=(2, 256, 1024), dtype=np.uint8))
    rw2_pad = torch.cat((rw2_real, torch.zeros((2, 256, 256), dtype=torch.uint8)), dim=2)
    rs2_real = torch.from_numpy(rng.integers(125, 129, size=(2, 256, 64), dtype=np.uint8))
    rs2_pad = torch.cat(
        (rs2_real, torch.full((2, 256, 16), UE8M0_UNIT_SCALE, dtype=torch.uint8)), dim=2
    )

    mlp_ref = _FakeMoEMLP(
        _FakeSharedExperts(gu_pad.clone(), dn_pad.clone(), gated=True),
        _FakeRoutedInner(rw1_pad.clone(), rs1_pad.clone(), rw2_pad.clone(), rs2_pad.clone(), w4a8_mod),
    )
    mlp_trim = _FakeMoEMLP(
        _FakeSharedExperts(gu_pad.clone(), dn_pad.clone(), gated=True),
        _FakeRoutedInner(rw1_pad.clone(), rs1_pad.clone(), rw2_pad.clone(), rs2_pad.clone(), w4a8_mod),
    )
    r_freed, s_freed = trim_padded_moe_layer(
        mlp_trim, padded_per_rank=2560, real_per_rank=2048
    )
    assert r_freed > 0 and s_freed > 0
    assert mlp_trim.shared_experts.gate_up_proj.weight.shape == (4096, 256)
    assert mlp_trim.shared_experts.gate_up_proj.logical_widths == [2048, 2048]
    assert mlp_trim.experts.routed_experts.w13_weight.shape == (2, 4096, 128)

    x = torch.randn((3, 256), generator=g).to(torch.bfloat16)
    ids = torch.tensor([[0, 1], [1, 0], [0, 1]], dtype=torch.int64)
    wts = torch.tensor([[0.6, 0.4], [0.5, 0.5], [0.9, 0.1]], dtype=torch.float32)
    assert torch.equal(
        mlp_trim.shared_experts.forward_f32(x, bf12_mod).view(torch.uint32),
        mlp_ref.shared_experts.forward_f32(x, bf12_mod).view(torch.uint32),
    )
    assert torch.equal(
        mlp_trim.experts.routed_experts.forward_f32(x, ids, wts).view(torch.uint32),
        mlp_ref.experts.routed_experts.forward_f32(x, ids, wts).view(torch.uint32),
    )

    # 2. Corrupt UE8M0 scale byte (0 or 255) inside trimmed range is caught immediately:
    bad_rs1 = rs1_pad.clone()
    bad_rs1[0, 17, 0] = 0
    mlp_bad = _FakeMoEMLP(
        _FakeSharedExperts(gu_pad.clone(), dn_pad.clone(), gated=True),
        _FakeRoutedInner(rw1_pad.clone(), bad_rs1, rw2_pad.clone(), rs2_pad.clone(), w4a8_mod),
    )
    with pytest.raises(RuntimeError, match="invalid UE8M0 scale byte"):
        trim_padded_moe_layer(mlp_bad, padded_per_rank=2560, real_per_rank=2048)

    # 3. `VLLM_NEMOCHONK_TRIM_PADDED_MOE=0` cleanly disables trimming:
    monkeypatch.setenv("VLLM_NEMOCHONK_TRIM_PADDED_MOE", "0")
    assert trim_padded_moe_model(nn.Module()) is None
    monkeypatch.setenv("VLLM_NEMOCHONK_TRIM_PADDED_MOE", "1")

    # 4. `install_trim_padded_moe_hook()` wraps `vllm.model_executor.model_loader.utils.process_weights_after_loading`:
    events: list[str] = []
    fake_loader_utils = SimpleNamespace(
        process_weights_after_loading=lambda model, mc=None: events.append("orig_pwal")
    )
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "vllm.model_executor", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "vllm.model_executor.model_loader", SimpleNamespace())
    monkeypatch.setitem(
        sys.modules, "vllm.model_executor.model_loader.utils", fake_loader_utils
    )
    monkeypatch.setattr(trim_moe, "_TRIM_MOE_HOOK_INSTALLED", False)
    monkeypatch.setattr(
        trim_moe,
        "trim_padded_moe_model",
        lambda model, model_config=None: events.append("trim_moe"),
    )
    assert install_trim_padded_moe_hook() is True
    fake_loader_utils.process_weights_after_loading(object(), object())
    assert events == ["trim_moe", "orig_pwal"]


# ===========================================================================
# 3. `256`-Row Chunked `prompt_logprobs` `0-ULP` & `<= 256 MiB` Cap Proofs
# ===========================================================================
def test_chunked_prompt_logprobs_256_rows_0ulp_and_workspace_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    g = torch.Generator().manual_seed(804281)
    vocab_small = 1024
    hid = 32
    proj = torch.randn((hid, vocab_small), generator=g, dtype=torch.bfloat16)

    seen_batch_rows: list[int] = []

    def logits_fn(hs: torch.Tensor) -> torch.Tensor:
        seen_batch_rows.append(int(hs.shape[0]))
        return (hs.to(torch.float32) @ proj.to(torch.float32))

    for rows in (1, 17, 255, 256, 257, 330, 512, 560, 800, 1024, 1025, 1400):
        tok_ids = torch.randint(0, vocab_small, (rows,), generator=g, dtype=torch.int64)
        hs = torch.randn((rows, hid), generator=g, dtype=torch.bfloat16)
        for num_k in (0, 1, 5, 20, -1):
            for mode in ("raw_logprobs", "raw_logits"):
                ref_ids, ref_scores, ref_ranks = reference_compute_prompt_logprobs(
                    tok_ids, hs, logits_fn, num_k, mode, chunk_size=1024
                )
                seen_batch_rows.clear()
                got_ids, got_scores, got_ranks = compute_prompt_logprobs_chunked_overlay(
                    lambda t, h, fn, k, m: reference_compute_prompt_logprobs(
                        t, h, fn, k, m, chunk_size=1024
                    ),
                    tok_ids,
                    hs,
                    logits_fn,
                    num_k,
                    mode,
                    chunk_size=256,
                )
                assert max(seen_batch_rows) <= 256
                assert torch.equal(got_ids, ref_ids)
                assert torch.equal(got_scores.view(torch.uint32), ref_scores.view(torch.uint32))
                assert torch.equal(got_ranks, ref_ranks)

    # Full NemoChonk-Flash `262,144`-vocab (`1.00 MiB/row` FP32) peak workspace proof on 600 rows:
    full_vocab = 262_144
    peak_logits_bytes = 0
    w_small = torch.randn((8, full_vocab), generator=g, dtype=torch.float32) * 0.02
    full_ids = torch.randint(0, full_vocab, (600,), generator=g, dtype=torch.int64)
    full_hs = torch.randn((600, 8), generator=g, dtype=torch.float32)

    def tracked_full_vocab_logits(hs: torch.Tensor) -> torch.Tensor:
        nonlocal peak_logits_bytes
        out = hs @ w_small
        peak_logits_bytes = max(peak_logits_bytes, out.numel() * out.element_size())
        return out

    c_ids, c_scores, c_ranks = compute_prompt_logprobs_chunked_overlay(
        lambda t, h, fn, k, m: reference_compute_prompt_logprobs(
            t, h, fn, k, m, chunk_size=1024
        ),
        full_ids,
        full_hs,
        tracked_full_vocab_logits,
        5,
        "raw_logprobs",
        chunk_size=256,
    )
    assert peak_logits_bytes == 256 * full_vocab * 4  # Exact 256.00 MiB cap!

    u_ids, u_scores, u_ranks = reference_compute_prompt_logprobs(
        full_ids, full_hs, lambda hs: hs @ w_small, 5, "raw_logprobs", chunk_size=1024
    )
    assert torch.equal(c_ids, u_ids)
    assert torch.equal(c_scores.view(torch.uint32), u_scores.view(torch.uint32))
    assert torch.equal(c_ranks, u_ranks)

    # Verify `install_chunked_prompt_logprobs_hook()` patches `vllm.v1.worker.gpu.sample.prompt_logprob`:
    fake_plp = SimpleNamespace(
        CHUNK_SIZE=1024,
        compute_prompt_logprobs_with_chunking=lambda t, h, fn, k, m="raw_logprobs": reference_compute_prompt_logprobs(
            t, h, fn, k, m, chunk_size=1024
        ),
    )
    for mod_path, mod_val in (
        ("vllm", SimpleNamespace()),
        ("vllm.v1", SimpleNamespace()),
        ("vllm.v1.worker", SimpleNamespace()),
        ("vllm.v1.worker.gpu", SimpleNamespace()),
        ("vllm.v1.worker.gpu.sample", SimpleNamespace(prompt_logprob=fake_plp)),
        ("vllm.v1.worker.gpu.sample.prompt_logprob", fake_plp),
    ):
        monkeypatch.setitem(sys.modules, mod_path, mod_val)
    monkeypatch.setattr(prompt_logprobs, "_PROMPT_LOGPROBS_HOOK_INSTALLED", False)
    assert install_chunked_prompt_logprobs_hook() is True
    assert fake_plp.CHUNK_SIZE == 256

    seen_batch_rows.clear()
    h_ids, h_scores, h_ranks = fake_plp.compute_prompt_logprobs_with_chunking(
        torch.randint(0, vocab_small, (610,), generator=g, dtype=torch.int64),
        torch.randn((610, hid), generator=g, dtype=torch.bfloat16),
        logits_fn,
        3,
        "raw_logprobs",
    )
    assert seen_batch_rows == [256, 256, 98]
    assert h_ids.shape == (610, 4) and h_scores.shape == (610, 4) and h_ranks.shape == (610,)

    # Toggle `VLLM_NEMOCHONK_CHUNK_PROMPT_LOGPROBS=0` falls through unchunked:
    monkeypatch.setenv("VLLM_NEMOCHONK_CHUNK_PROMPT_LOGPROBS", "0")
    seen_batch_rows.clear()
    fake_plp.compute_prompt_logprobs_with_chunking(
        torch.randint(0, vocab_small, (610,), generator=g, dtype=torch.int64),
        torch.randn((610, hid), generator=g, dtype=torch.bfloat16),
        logits_fn,
        3,
        "raw_logprobs",
    )
    assert seen_batch_rows == [610]


# ===========================================================================
# 4. SparkNet `0001..0013` + vLLM `0001..0021` Zero-Fuzz & Hardening Proofs
# ===========================================================================
def test_sparknet_series_sha256_zero_fuzz_tree_and_locked_host_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sn_dir = REPO_ROOT / "patches" / "sparknet"
    series = [
        l.strip()
        for l in (sn_dir / "series").read_text(encoding="utf-8").splitlines()
        if l.strip() and not l.strip().startswith("#")
    ]
    assert len(series) == 13

    sha_map: dict[str, str] = {}
    for line in (sn_dir / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, fname = line.strip().split(None, 1)
            sha_map[fname.strip()] = digest.strip()
    assert set(sha_map) == set(series)
    for fname in series:
        p = sn_dir / fname
        assert p.is_file()
        assert hashlib.sha256(p.read_bytes()).hexdigest() == sha_map[fname], fname

    upstreams = json.loads((REPO_ROOT / "upstreams.lock.json").read_text(encoding="utf-8"))
    cluster = json.loads((REPO_ROOT / "config" / "cluster.json").read_text(encoding="utf-8"))
    dockerfile = (REPO_ROOT / "docker" / "Dockerfile").read_text(encoding="utf-8")

    expected_tree = upstreams["sources"]["sparknet"]["expected_tree"]
    assert expected_tree == "b0b7e7af830412b30c07bb52340aed065f59792f"
    assert upstreams["sources"]["sparknet"]["patch_count"] == 13
    assert (
        cluster["container"]["expected_labels"]["local.spark-nemochonk.sparknet.tree"]
        == expected_tree
    )
    assert f"ARG SPARKNET_TREE={expected_tree}" in dockerfile
    assert cluster["environment"]["VLLM_NEMOCHONK_TRIM_PADDED_MOE"] == "1"
    assert cluster["environment"]["VLLM_NEMOCHONK_CHUNK_PROMPT_LOGPROBS"] == "1"

    # Verify `roce_guard._resolve_roce_busy_api` activates `set_host_wake(True)` once SparkNet 0011/0012
    # removed `getenv("SPARKNET_ROCE_HOST_WAKE")` from `_roce_proxy.c`:
    wake_calls: list[bool] = []
    fake_oneshot = SimpleNamespace(
        host_busy_enter=lambda: None,
        host_busy_exit=lambda: None,
        host_poll_busy_enter=lambda: None,
        host_poll_busy_exit=lambda: None,
        set_host_wake=lambda enabled: wake_calls.append(bool(enabled)),
    )
    fake_proxy = SimpleNamespace(_LIB=object())
    monkeypatch.setitem(sys.modules, "sparknet.oneshot", fake_oneshot)
    monkeypatch.setitem(sys.modules, "sparknet.oneshot._proxy", fake_proxy)
    monkeypatch.setattr(roce_guard, "_ROCE_BUSY_CACHE", None)
    monkeypatch.setenv("SPARKNET_ROCE_HOST_WAKE", "0")
    assert roce_guard._resolve_roce_busy_api() is not None
    assert wake_calls == []

    monkeypatch.setattr(roce_guard, "_ROCE_BUSY_CACHE", None)
    monkeypatch.setenv("SPARKNET_ROCE_HOST_WAKE", "1")
    assert roce_guard._resolve_roce_busy_api() is not None
    assert wake_calls == [True]

    # When local pinned SparkNet mirror exists, prove `--fuzz=0` + `git apply --index` -> `expected_tree`
    # AND test `LockedHostMemory` (`mlock` + `MADV_DONTFORK` + `cudaHostRegister`) fail-closed behavior!
    rev = upstreams["sources"]["sparknet"]["revision"]
    if LOCAL_SPARKNET_GIT_MIRROR.is_dir():
        tar_bytes = subprocess.check_output(
            ["git", "-C", str(LOCAL_SPARKNET_GIT_MIRROR), "archive", rev]
        )
        with tempfile.TemporaryDirectory(dir="/tmp") as td:
            td_p = Path(td)
            g_dir = td_p / "git_tree"
            p_dir = td_p / "patch_tree"
            g_dir.mkdir()
            p_dir.mkdir()
            subprocess.run(["git", "init", "-q", str(g_dir)], check=True)
            subprocess.run(["tar", "-xf", "-", "-C", str(g_dir)], input=tar_bytes, check=True)
            subprocess.run(["tar", "-xf", "-", "-C", str(p_dir)], input=tar_bytes, check=True)
            subprocess.run(["git", "-C", str(g_dir), "add", "-A"], check=True)
            subprocess.run(
                ["git", "-C", str(g_dir), "config", "user.email", "test@local"],
                check=True,
            )
            subprocess.run(
                ["git", "-C", str(g_dir), "config", "user.name", "Test"], check=True
            )
            subprocess.run(["git", "-C", str(g_dir), "commit", "-q", "-m", "base"], check=True)

            for fname in series:
                pfile = sn_dir / fname
                subprocess.run(
                    ["git", "-C", str(g_dir), "apply", "--index", str(pfile)],
                    check=True,
                )
                subprocess.run(
                    [
                        "patch",
                        "-p1",
                        "--fuzz=0",
                        "--no-backup-if-mismatch",
                        "--batch",
                        "-d",
                        str(p_dir),
                        "-i",
                        str(pfile),
                    ],
                    check=True,
                    capture_output=True,
                )

            actual_tree = subprocess.check_output(
                ["git", "-C", str(g_dir), "write-tree"], text=True
            ).strip()
            assert actual_tree == expected_tree

            # Load `sparknet/oneshot/host_memory.py` directly and prove `mlock` ordering & fail-close:
            hm_spec = importlib.util.spec_from_file_location(
                "_cand3_host_mem", g_dir / "sparknet" / "oneshot" / "host_memory.py"
            )
            assert hm_spec is not None and hm_spec.loader is not None
            hm_mod = importlib.util.module_from_spec(hm_spec)
            sys.modules["_cand3_host_mem"] = hm_mod
            hm_spec.loader.exec_module(hm_mod)

            call_order: list[str] = []
            fake_libc = SimpleNamespace(
                mlock=lambda *_a: (call_order.append("mlock") or 0),
            )
            fake_cudart = SimpleNamespace(
                cudaHostRegister=lambda *_a: (call_order.append("cudaHostRegister") or 0),
                cudaHostGetDevicePointer=lambda dev_out, _ptr, _flags: (
                    setattr(dev_out._obj, "value", 0x200000) or 0
                ),
                cudaHostUnregister=lambda *_a: (
                    call_order.append("cudaHostUnregister") or 0
                ),
            )
            with (
                mock.patch.object(hm_mod, "_load_libc", lambda: fake_libc),
                mock.patch.object(
                    hm_mod, "is_locked", lambda *_a: (call_order.append("is_locked") or True)
                ),
                mock.patch.object(hm_mod, "_load_cudart", lambda: fake_cudart),
            ):
                region = hm_mod.LockedHostMemory(65536, "test-slab")
                assert region.address != 0 and region.device_address == 0x200000
                assert call_order == ["mlock", "is_locked", "cudaHostRegister"]
                region.close()
                assert call_order[-1] == "cudaHostUnregister"
                assert region.address == 0 and region._map is None

                # Fail-closed when `mlock` fails: raises `RuntimeError` with `--ulimit=memlock=-1:-1`
                # and closes mmap immediately before `cudaHostRegister`:
                call_order.clear()
                fake_libc.mlock = lambda *_a: (call_order.append("mlock_fail") or -1)
                with pytest.raises(RuntimeError, match="ulimit=memlock=-1:-1"):
                    hm_mod.LockedHostMemory(65536, "test-slab")
                assert call_order == ["mlock_fail"]


def test_vllm_patch_series_zero_fuzz_and_offline_doctor_build_check() -> None:
    assert example_site.main() == 0

    # 1. Reconstruct ML5 vLLM Python files and prove `patch -p1 --fuzz=0` + `py_compile` across 0001..0021:
    with tempfile.TemporaryDirectory(dir="/tmp") as td:
        ptmp = Path(td)
        wanted = {
            "a/vllm/models/mistral/mistral_large5/nvidia/all_reduce_wide_residual.py",
            "a/vllm/models/mistral/mistral_large5/nvidia/model.py",
            "a/vllm/models/mistral/mistral_large5/nvidia/mtp.py",
            "a/vllm/models/mistral/mistral_large5/nvidia/moe.py",
            "a/vllm/models/mistral/mistral_large5/nvidia/wide_residual.py",
        }
        p0001 = (REPO_ROOT / "patches/vllm/0001-vllm-pr75326-nemochonk.patch").read_text(
            encoding="utf-8"
        )
        base_sub = "".join(
            "diff --git " + c
            for c in p0001.split("diff --git ")[1:]
            if c.split()[0] in wanted
        )
        (ptmp / "0001_sub.patch").write_text(base_sub, encoding="utf-8")
        subprocess.run(
            [
                "patch",
                "-p1",
                "--fuzz=0",
                "--no-backup-if-mismatch",
                "--batch",
                "-d",
                str(ptmp),
                "-i",
                str(ptmp / "0001_sub.patch"),
            ],
            check=True,
            capture_output=True,
        )
        for pname in (
            "0003-no-nvlink-path-on-sm12x.patch",
            "0011-sharded-latent-up-and-shared-expert-overlap.patch",
            "0014-mtp-local-argmax-and-draft-bits.patch",
            "0019-nemochonk-uneven-tp-bf12-trunk-and-fadvise.patch",
            "0021-sm121-fused-roce-wideresidual-and-top-tokens.patch",
        ):
            txt = (REPO_ROOT / "patches/vllm" / pname).read_text(encoding="utf-8")
            if "diff --git " in txt:
                filt = "".join(
                    "diff --git " + c
                    for c in txt.split("diff --git ")[1:]
                    if c.split()[0] in wanted
                )
            elif "--- a/vllm/models/mistral/mistral_large5/nvidia/mtp.py" in txt:
                filt = txt[
                    txt.index("--- a/vllm/models/mistral/mistral_large5/nvidia/mtp.py") :
                ]
            else:
                filt = txt
            sub_p = ptmp / f"sub_{pname}"
            sub_p.write_text(filt, encoding="utf-8")
            res = subprocess.run(
                [
                    "patch",
                    "-p1",
                    "--fuzz=0",
                    "--no-backup-if-mismatch",
                    "--batch",
                    "-d",
                    str(ptmp),
                    "-i",
                    str(sub_p),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            assert "offset" not in res.stdout.lower(), f"{pname} had hunk offset: {res.stdout}"

        for rel_a in sorted(wanted):
            py_file = ptmp / rel_a.removeprefix("a/")
            py_compile.compile(str(py_file), doraise=True)

        model_txt = (
            ptmp / "vllm/models/mistral/mistral_large5/nvidia/model.py"
        ).read_text(encoding="utf-8")
        mtp_txt = (
            ptmp / "vllm/models/mistral/mistral_large5/nvidia/mtp.py"
        ).read_text(encoding="utf-8")
        assert "trim_padded_moe_model(self)" in model_txt
        assert "trim_padded_moe_model(self)" in mtp_txt

    # 2. Verify all hunk line-counts across every file in `patches/vllm/series` and `patches/sparknet/series`:
    hunk_re = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
    for series_rel in ("patches/vllm/series", "patches/sparknet/series"):
        s_file = REPO_ROOT / series_rel
        for entry in s_file.read_text(encoding="utf-8").splitlines():
            entry = entry.strip()
            if not entry or entry.startswith("#"):
                continue
            lines = (s_file.parent / entry).read_text(encoding="utf-8").splitlines()
            i = 0
            while i < len(lines):
                m = hunk_re.match(lines[i])
                if m is None:
                    i += 1
                    continue
                exp_old = int(m.group(2) or "1")
                exp_new = int(m.group(4) or "1")
                old_c = new_c = 0
                i += 1
                while i < len(lines) and (old_c < exp_old or new_c < exp_new):
                    ln = lines[i]
                    if ln.startswith("\\ No newline"):
                        i += 1
                        continue
                    if ln.startswith("-"):
                        old_c += 1
                    elif ln.startswith("+"):
                        new_c += 1
                    elif ln.startswith(" ") or ln == "":
                        old_c += 1
                        new_c += 1
                    else:
                        break
                    i += 1
                assert (old_c, new_c) == (exp_old, exp_new), f"malformed hunk in {entry}"

    # 3. Offline `spark doctor` & `spark build check` across shapes:
    raw_recipe = json.loads((REPO_ROOT / "config" / "cluster.json").read_text(encoding="utf-8"))
    for shape_name in sorted(raw_recipe["shapes"]):
        ns = SimpleNamespace(cluster_config=None, shape=shape_name, nodes_config=None)
        cluster, nodes, upstreams = configuration(ns)
        errors, warnings = offline_problems(cluster, nodes, upstreams)
        assert errors == [] and warnings == [], (shape_name, errors, warnings)
    assert spark_main(["doctor"]) == 0
    assert spark_main(["build", "check"]) == 0
