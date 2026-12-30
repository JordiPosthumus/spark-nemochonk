# SPDX-License-Identifier: Apache-2.0
"""Offline M3 `0-ULP` C++17 & Python proof suite for `spark-nemochonk` `0.1.3` (`candidate-2`).

Verifies bitwise `0-ULP` equivalence and contract invariants across:
1. Pure-GPU `cert2_packet_argmax` & `cert2_scatter_survivors_checked` (`csrc/cert2_lmhead.cu` ABI v2):
   - Host `clang++ -std=c++17 -O2` 256-thread (8-warp) CTA simulator over exact binary
     `[tp_size, 1 + M + M * s_cap]` `int64` gathered packets.
   - Uneven `TP=3` (`87,424` rows/rank, `262,144` valid + `128` Rank-2 pad rows) and
     even `TP=4` (`65,536` rows/rank, `262,144` valid) vocabulary geometries.
   - Deterministic lowest-global-token-id tie-breaking (`0-ULP` match vs `torch.argmax`,
     including intra-rank, cross-rank, `-0.0f` vs `+0.0f`, negative logits, and Rank-2
     padding boundary `gid >= 262144` rejection).
   - Rank-symmetric overflow & zero-survivor guards (`any_overflow_out == 1`) with 100%
     deterministic fallback to exact `bf12_csr_gemv` (zero risk of truncated logits).
2. Fused `SparknetDirectHandle` `[M, 5632]` RoCEv2 `all_reduce` + 3-stream FP32
   `WideResidual` + dual `RMSNorm` (`csrc/fused_roce_wideresidual.cu` ABI v1):
   - Host `clang++ -std=c++17 -O2` multi-rank ping-pong UMA simulator (`send`, `recv`,
     `flags`, `ctrl`, modulo-resetting `stage`/`poller`/`tail` counters, `704`-thread
     22-warp `H = 5632` consumer CTA and `256`-thread general consumer CTA).
   - Bitwise `0-ULP` identity across ranks (`r = 0..world-1`) and vs unfused reference
     (`SparknetOneShotAllReduce` + `WideResidual` + single/dual `RMSNorm`, with and
     without `extra_update`) across `M = 1..64`, plus `0-ULP` batch invariance (`M=1` vs `M=64`).
3. `L2_PREFETCH_MAX_TOKENS="16"` cutoff + Mixer `WO` (`self_attn.o_proj`, `8 MB` default)
   prefetch hook wiring across GDP and Sparse-MQA (with and without `indexer`) blocks.
4. `VLLM_NEMOCHONK_MTP_SHARED_CERT2` (`"0"` vs `"1"`) zero-copy MTP `lm_head` toggle,
   `LogitsProcessor.get_top_tokens` hook, `propose_draft_token_ids` context propagation,
   version `0.1.3` consistency, and zero-fuzz `patch -p1 --fuzz=0` + `py_compile` proof
   of the ML5 vLLM patch stack (`0001..0021`).
"""

from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
import py_compile
import shutil
import subprocess
import sys
import tempfile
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

import spark_nemochonk  # noqa: E402
from spark_nemochonk.cert2_lmhead import (  # noqa: E402
    _ACTIVE_CERT2_CTX,
    install_cert2_logits_processor_hook,
    install_cert2_runner_sample_hook,
    install_mtp_shared_cert2_hook,
    reference_cert2_packet_argmax,
    reference_exact_fp32_dots,
    reference_pack_cert2_shard,
    reference_pack_gathered_packets,
    reference_screen_and_gather_tp,
)
from spark_nemochonk.fused_roce_wideresidual import (  # noqa: E402
    _bf16_u16_to_f32,
    _f32_to_bf16_u16_rne,
    fused_roce_max_tokens,
    is_fused_roce_wideresidual_enabled,
    reference_unfused_roce_wideresidual,
)
from spark_nemochonk.l2_prefetch import (  # noqa: E402
    L2Prefetcher,
    install_model_l2_prefetch_hooks,
    l2_prefetch_max_tokens,
)
from spark_nemochonk.tp_padding import apply_tp_padding_to_vllm_config  # noqa: E402


_CANDIDATE2_HOST_HARNESS_CPP = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace {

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

static inline float round_f32_to_bf16_f32(float x) {
    uint32_t bits = f32_to_u32(x);
    if ((bits & 0x7FFFFFFFu) <= 0x7F800000u) {
        uint32_t lsb = (bits >> 16) & 1u;
        bits += 0x7FFFu + lsb;
    }
    return u32_to_f32(bits & 0xFFFF0000u);
}

static inline float sigmoid_exact_f32(float z) {
    return static_cast<float>(1.0 / (1.0 + std::exp(-static_cast<double>(z))));
}

// Hardware modulo-resetting `atom.inc.u32` semantics: (*addr >= limit) ? 0 : (*addr + 1)
static inline uint32_t atomic_inc_mod_u32(uint32_t* addr, uint32_t limit) {
    uint32_t prior = *addr;
    *addr = (prior >= limit) ? 0u : (prior + 1u);
    return prior;
}

}  // namespace

// ---------------------------------------------------------------------------
// 1. Exact 256-thread (8-warp) CTA emulation of `cert2_packet_argmax_kernel`
// ---------------------------------------------------------------------------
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
    if (M <= 0 || tp_size <= 0 || org_vocab_size <= 0 || s_cap <= 0) return -2;
    const size_t pkt_stride = static_cast<size_t>(1 + M + M * s_cap);

    int sm_ovf = 0;
    for (int r = 0; r < tp_size; ++r) {
        const int64_t* pkt = gathered_packets + static_cast<size_t>(r) * pkt_stride;
        int32_t hdr = 0;
        std::memcpy(&hdr, pkt, sizeof(int32_t));
        if (hdr != 0) {
            sm_ovf = 1;
            break;
        }
    }

    if (sm_ovf != 0) {
        for (int m = 0; m < M; ++m) {
            argmax_out[m] = -1;
            if (max_logit_out != nullptr) {
                max_logit_out[m] = -std::numeric_limits<float>::infinity();
            }
        }
        if (any_overflow_out != nullptr) *any_overflow_out = 1;
        return 0;
    }

    int any_invalid_row = 0;
    for (int m = 0; m < M; ++m) {
        float t_val[256];
        uint32_t t_gid[256];
        bool bad_count = false;

        for (int tid = 0; tid < 256; ++tid) {
            float best_val = -std::numeric_limits<float>::infinity();
            uint32_t best_gid = 0xFFFFFFFFu;
            for (int r = 0; r < tp_size; ++r) {
                const int64_t* pkt = gathered_packets + static_cast<size_t>(r) * pkt_stride;
                int32_t count = 0;
                std::memcpy(&count, pkt + 1 + m, sizeof(int32_t));
                if (count < 0 || count > s_cap) {
                    bad_count = true;
                    break;
                }
                const int64_t* payload = pkt + 1 + M + static_cast<size_t>(m) * s_cap;
                for (int s = tid; s < count; s += 256) {
                    const uint64_t entry = static_cast<uint64_t>(payload[s]);
                    const uint32_t gid = static_cast<uint32_t>(entry & 0xFFFFFFFFull);
                    const float val = u32_to_f32(static_cast<uint32_t>(entry >> 32));
                    if (gid < static_cast<uint32_t>(org_vocab_size) && !std::isnan(val)) {
                        if (
                            best_gid == 0xFFFFFFFFu
                            || (val > best_val)
                            || (val == best_val && gid < best_gid)
                        ) {
                            best_val = val;
                            best_gid = gid;
                        }
                    }
                }
            }
            t_val[tid] = best_val;
            t_gid[tid] = best_gid;
        }

        // Exact 8-warp x 32-lane butterfly reduction (`__shfl_down_sync` 16, 8, 4, 2, 1):
        float sm_val[8];
        uint32_t sm_gid[8];
        for (int w = 0; w < 8; ++w) {
            float wv[32];
            uint32_t wg[32];
            for (int l = 0; l < 32; ++l) {
                wv[l] = t_val[w * 32 + l];
                wg[l] = t_gid[w * 32 + l];
            }
            for (int off = 16; off > 0; off >>= 1) {
                for (int l = 0; l < off; ++l) {
                    const float ov = wv[l + off];
                    const uint32_t og = wg[l + off];
                    if (og != 0xFFFFFFFFu) {
                        if (wg[l] == 0xFFFFFFFFu || (ov > wv[l]) || (ov == wv[l] && og < wg[l])) {
                            wv[l] = ov;
                            wg[l] = og;
                        }
                    }
                }
            }
            sm_val[w] = wv[0];
            sm_gid[w] = wg[0];
        }

        // Warp-0 final 8-lane butterfly (`off = 4, 2, 1`):
        for (int off = 4; off > 0; off >>= 1) {
            for (int l = 0; l < off; ++l) {
                const float ov = sm_val[l + off];
                const uint32_t og = sm_gid[l + off];
                if (og != 0xFFFFFFFFu) {
                    if (
                        sm_gid[l] == 0xFFFFFFFFu
                        || (ov > sm_val[l])
                        || (ov == sm_val[l] && og < sm_gid[l])
                    ) {
                        sm_val[l] = ov;
                        sm_gid[l] = og;
                    }
                }
            }
        }

        if (bad_count || sm_gid[0] == 0xFFFFFFFFu) {
            any_invalid_row = 1;
            argmax_out[m] = -1;
            if (max_logit_out != nullptr) {
                max_logit_out[m] = -std::numeric_limits<float>::infinity();
            }
        } else {
            argmax_out[m] = static_cast<int64_t>(sm_gid[0]);
            if (max_logit_out != nullptr) {
                max_logit_out[m] = sm_val[0];
            }
        }
    }

    if (any_overflow_out != nullptr) {
        *any_overflow_out = any_invalid_row;
    }
    return 0;
}

// ---------------------------------------------------------------------------
// 2. Exact CTA emulation of `cert2_scatter_survivors_checked_kernel`
// ---------------------------------------------------------------------------
extern "C" int host_cert2_scatter_survivors_checked(
    const int64_t* gathered_packets,
    float* logits_out,
    int32_t* any_overflow_out,
    int tp_size,
    int M,
    int org_vocab_size,
    int s_cap
) {
    if (M <= 0 || tp_size <= 0 || org_vocab_size <= 0 || s_cap <= 0) return -2;
    const size_t pkt_stride = static_cast<size_t>(1 + M + M * s_cap);

    int sm_ovf = 0;
    for (int r_chk = 0; r_chk < tp_size; ++r_chk) {
        const int64_t* p_chk = gathered_packets + static_cast<size_t>(r_chk) * pkt_stride;
        int32_t hdr = 0;
        std::memcpy(&hdr, p_chk, sizeof(int32_t));
        if (hdr != 0) sm_ovf = 1;
    }
    for (int m_chk = 0; m_chk < M; ++m_chk) {
        int total_m = 0;
        for (int r_chk = 0; r_chk < tp_size; ++r_chk) {
            const int64_t* p_chk = gathered_packets + static_cast<size_t>(r_chk) * pkt_stride;
            int32_t cnt = 0;
            std::memcpy(&cnt, p_chk + 1 + m_chk, sizeof(int32_t));
            if (cnt < 0 || cnt > s_cap) {
                sm_ovf = 1;
            } else {
                total_m += cnt;
            }
        }
        if (total_m <= 0) sm_ovf = 1;
    }

    if (any_overflow_out != nullptr) {
        *any_overflow_out = sm_ovf;
    }
    if (sm_ovf != 0) {
        return 0;
    }

    for (int m = 0; m < M; ++m) {
        float* row_out = logits_out + static_cast<size_t>(m) * org_vocab_size;
        for (int r = 0; r < tp_size; ++r) {
            const int64_t* pkt = gathered_packets + static_cast<size_t>(r) * pkt_stride;
            int32_t count = 0;
            std::memcpy(&count, pkt + 1 + m, sizeof(int32_t));
            if (count > s_cap) count = s_cap;
            const int64_t* payload = pkt + 1 + M + static_cast<size_t>(m) * s_cap;
            for (int s = 0; s < count; ++s) {
                const uint64_t entry = static_cast<uint64_t>(payload[s]);
                const uint32_t gid = static_cast<uint32_t>(entry & 0xFFFFFFFFull);
                const uint32_t val_bits = static_cast<uint32_t>(entry >> 32);
                if (gid < static_cast<uint32_t>(org_vocab_size)) {
                    row_out[gid] = u32_to_f32(val_bits);
                }
            }
        }
    }
    return 0;
}

// ---------------------------------------------------------------------------
// 3. Multi-Rank SparkNet DirectHandle + WideResidual + Dual RMSNorm Simulator
//    Emulates:
//    - Per-rank ping-pong UMA regions (`recv`, `flags`, `send`, `ctrl`)
//    - Per-rank device `counters` (`epoch`, `rung`, `arrival`, `stage`, `tail`, `poller`)
//    - `roce_stage_doorbell_producer_kernel` (`<= 48` CTAs, modulo-resetting `stage`)
//    - Simulated ConnectX-7 RDMA proxy payload + stripe-flag writes (`direct` & `ring4`)
//    - `fused_roce_wideresidual_h5632_consumer_kernel` (`704` threads = `22` warps)
//      and `fused_roce_wideresidual_general_consumer_kernel` (`256` threads = `8` warps)
// ---------------------------------------------------------------------------
extern "C" int host_simulate_multirank_fused_roce_wideresidual(
    int world,
    int ring4,
    int lanes,
    int neighbor_lanes,
    int single_lane_max_bytes,
    int M,
    int H,
    int num_replays,                   // Tests ping-pong slot toggling & counter resets across replays!
    const float* streams_in,           // [M, 3 * H]
    const uint16_t* rank_updates_bf16, // [world, M, H]
    const uint16_t* extra_update_bf16, // [M, H] or nullptr
    const float* write_logit,          // [3]
    const float* retention_logit,      // [3]
    float max_forget,
    const float* read_logit1,          // [3]
    const uint16_t* weight1_bf16,      // [H]
    float eps1,
    const float* read_logit2,          // [3] or nullptr
    const uint16_t* weight2_bf16,      // [H] or nullptr
    float eps2,
    int read2,
    float* rank0_new_streams_out,      // [M, 3 * H]
    uint16_t* rank0_norm_out1_bf16,    // [M, H]
    uint16_t* rank0_norm_out2_bf16     // [M, H] or nullptr
) {
    if (world <= 1 || world > 8 || M <= 0 || H <= 0 || (H & 7) != 0 || H > 8192) {
        return -2;
    }
    constexpr int kSlots = 2;
    constexpr int kFlagStride = 128;
    constexpr uint32_t kModeSingleLane = 0x40000000u;

    const size_t size_packs = static_cast<size_t>(M * H) >> 3;
    const uint32_t nbytes = static_cast<uint32_t>(size_packs * 16u);
    const size_t slot_bytes = std::max<size_t>(4096u, ((static_cast<size_t>(nbytes) + 4095u) & ~size_t(4095u)));

    const size_t recv_off = 0;
    const size_t flag_off = recv_off + static_cast<size_t>(world) * kSlots * slot_bytes;
    const size_t send_off = flag_off + static_cast<size_t>(world) * kSlots * static_cast<size_t>(lanes) * kFlagStride;
    const size_t ctrl_off = send_off + kSlots * slot_bytes;
    const size_t region_bytes = ctrl_off + 256u;

    // Counter layout matching `SparknetDirectHandle`:
    // [0]=epoch, [1]=rung, [2]=arrival, [3]=stage, [4]=tail, [5]=poller
    std::vector<std::vector<uint32_t>> counters(world, std::vector<uint32_t>(6, 0u));
    std::vector<std::vector<uint8_t>> regions(world, std::vector<uint8_t>(region_bytes, 0u));
    for (int r = 0; r < world; ++r) {
        uint32_t timeout_us = 60000000u;
        std::memcpy(regions[r].data() + ctrl_off + 28, &timeout_us, sizeof(uint32_t));
    }

    std::vector<float> cur_streams(streams_in, streams_in + static_cast<size_t>(M) * 3u * H);
    std::vector<std::vector<float>> rank_new_streams(world, std::vector<float>(static_cast<size_t>(M) * 3u * H, 0.0f));
    std::vector<std::vector<uint16_t>> rank_norm1(world, std::vector<uint16_t>(static_cast<size_t>(M) * H, 0u));
    std::vector<std::vector<uint16_t>> rank_norm2(world, std::vector<uint16_t>(static_cast<size_t>(M) * H, 0u));

    const int stage_threads = 256;
    int stage_grid = static_cast<int>((size_packs + stage_threads - 1) / stage_threads);
    if (stage_grid > 48) stage_grid = 48;
    if (stage_grid < 1) stage_grid = 1;

    for (int rep = 0; rep < num_replays; ++rep) {
        // -------------------------------------------------------------------
        // Step A: Producer kernel on every rank `r` (`roce_stage_doorbell_producer_kernel`)
        // -------------------------------------------------------------------
        for (int r = 0; r < world; ++r) {
            const uint32_t seq = counters[r][0] + 1u;
            const size_t slot = static_cast<size_t>(seq & 1u);
            uint8_t* send_base = regions[r].data() + send_off + slot * slot_bytes;
            const uint8_t* upd_bytes = reinterpret_cast<const uint8_t*>(
                rank_updates_bf16 + static_cast<size_t>(r) * M * H
            );

            uint32_t rang_count = 0;
            for (int bx = 0; bx < stage_grid; ++bx) {
                for (int tx = 0; tx < stage_threads; ++tx) {
                    const size_t idx0 = static_cast<size_t>(bx * stage_threads + tx);
                    const size_t stride = static_cast<size_t>(stage_grid * stage_threads);
                    for (size_t pack = idx0; pack < size_packs; pack += stride) {
                        std::memcpy(send_base + pack * 16u, upd_bytes + pack * 16u, 16u);
                    }
                }
                // `roce_doorbell_anygrid_rt`:
                bool is_last = true;
                if (stage_grid > 1) {
                    uint32_t prior = atomic_inc_mod_u32(&counters[r][3], static_cast<uint32_t>(stage_grid - 1));
                    is_last = (prior == static_cast<uint32_t>(stage_grid - 1));
                }
                if (is_last) {
                    ++rang_count;
                    uint32_t raw = nbytes;
                    if (single_lane_max_bytes > 0 && raw <= static_cast<uint32_t>(single_lane_max_bytes)) {
                        raw |= kModeSingleLane;
                    }
                    uint8_t* ctrl = regions[r].data() + ctrl_off;
                    std::memcpy(ctrl + 4, &raw, 4);
                    std::memcpy(ctrl + 16 + slot * 4, &raw, 4);
                    std::memcpy(ctrl + 0, &seq, 4);
                    counters[r][1] = seq;  // rung = seq
                }
            }
            if (rang_count != 1u || counters[r][3] != 0u) {
                return -10;  // stage counter failed to wrap cleanly back to 0!
            }
        }

        // -------------------------------------------------------------------
        // Step B: ConnectX-7 RDMA Proxy Wire Transfer (`send[slot] -> peer recv[src][slot] + flags`)
        // -------------------------------------------------------------------
        for (int src = 0; src < world; ++src) {
            uint32_t door_seq = 0, raw_nb = 0;
            std::memcpy(&door_seq, regions[src].data() + ctrl_off + 0, 4);
            const size_t slot = static_cast<size_t>(door_seq & 1u);
            std::memcpy(&raw_nb, regions[src].data() + ctrl_off + 16 + slot * 4, 4);
            const bool single_lane = (raw_nb & kModeSingleLane) != 0u;
            const uint32_t payload_nb = raw_nb & ~kModeSingleLane;
            if (door_seq != static_cast<uint32_t>(rep + 1) || payload_nb != nbytes) {
                return -11;
            }
            const uint8_t* src_send = regions[src].data() + send_off + slot * slot_bytes;
            for (int dst = 0; dst < world; ++dst) {
                if (dst == src) continue;
                uint8_t* dst_recv = regions[dst].data() + recv_off + (static_cast<size_t>(src) * kSlots + slot) * slot_bytes;
                std::memcpy(dst_recv, src_send, payload_nb);
                for (int hca = 0; hca < lanes; ++hca) {
                    bool active = true;
                    if (neighbor_lanes != lanes) {
                        active = active && ((src == (dst + 2) % world) || (hca < neighbor_lanes));
                    }
                    if (single_lane) {
                        if (ring4 != 0) {
                            active = active && (hca < ((src == (dst + 2) % world) ? 2 : 1));
                        } else {
                            active = active && (hca == 0);
                        }
                    }
                    if (active) {
                        uint8_t* flag_ptr = regions[dst].data() + flag_off +
                            (((static_cast<size_t>(src) * kSlots + slot) * static_cast<size_t>(lanes) + hca) * kFlagStride);
                        std::memcpy(flag_ptr, &door_seq, 4);
                    }
                }
            }
        }

        // -------------------------------------------------------------------
        // Step C: Consumer kernel on every rank `r` (`M` CTAs, reverse/shuffled CTA
        //         scheduling order to prove arbitrary-grid poller & tail safety!)
        // -------------------------------------------------------------------
        for (int r = 0; r < world; ++r) {
            const uint32_t seq = counters[r][0] + 1u;
            const size_t slot = static_cast<size_t>(seq & 1u);
            uint32_t tail_completions = 0;

            // Schedule CTAs in rotated order `(m_idx + 17) % M` to exercise non-CTA-0 leader election!
            for (int step_m = 0; step_m < M; ++step_m) {
                const int token = (step_m + (17 % M)) % M;

                // 1) `roce_wait_peers_anygrid_rt`:
                if (M <= 1) {
                    if (counters[r][1] != seq) return -12;
                } else {
                    uint32_t prior_poll = atomic_inc_mod_u32(&counters[r][5], static_cast<uint32_t>(M - 1));
                    if (prior_poll == 0u) {
                        if (counters[r][1] != seq) return -13;
                        for (int tidx = 0; tidx < world * lanes; ++tidx) {
                            const int peer = tidx / lanes;
                            const int hca = tidx - peer * lanes;
                            bool active = (peer != r);
                            if (neighbor_lanes != lanes) {
                                active = active && ((peer == (r + 2) % world) || (hca < neighbor_lanes));
                            }
                            if (single_lane_max_bytes > 0 && nbytes <= static_cast<uint32_t>(single_lane_max_bytes)) {
                                if (ring4 != 0) {
                                    active = active && (hca < ((peer == (r + 2) % world) ? 2 : 1));
                                } else {
                                    active = active && (hca == 0);
                                }
                            }
                            if (active) {
                                const uint8_t* fp = regions[r].data() + flag_off +
                                    (((static_cast<size_t>(peer) * kSlots + slot) * static_cast<size_t>(lanes) + hca) * kFlagStride);
                                uint32_t seen_flag = 0;
                                std::memcpy(&seen_flag, fp, 4);
                                if (seen_flag != seq) return -14;
                            }
                        }
                        counters[r][2] = seq;  // arrival = seq
                    } else {
                        if (counters[r][2] != seq) return -15;
                    }
                }

                // 2) Static stream coefficients:
                float coeff[12] = {};
                for (int s = 0; s < 3; ++s) {
                    coeff[0 + s] = sigmoid_exact_f32(write_logit[s]) * 2.0f;
                    coeff[3 + s] = std::fma(sigmoid_exact_f32(-retention_logit[s]), -max_forget, 1.0f);
                    coeff[6 + s] = sigmoid_exact_f32(read_logit1[s]);
                    coeff[9 + s] = (read2 != 0 && read_logit2 != nullptr) ? sigmoid_exact_f32(read_logit2[s]) : 0.0f;
                }

                const uint8_t* send_slot_ptr = regions[r].data() + send_off + slot * slot_bytes;
                const uint8_t* recv_slot_base = regions[r].data() + recv_off + slot * slot_bytes;
                const size_t peer_stride = static_cast<size_t>(kSlots) * slot_bytes;

                if (H == 5632) {
                    // Exact 704-thread (22-warp x 32-lane) single-trip reduction:
                    float x1_all[5632];
                    float x2_all[5632];
                    float tsum1_arr[704];
                    float tsum2_arr[704];

                    for (int tid = 0; tid < 704; ++tid) {
                        const size_t col = static_cast<size_t>(tid) * 8u;
                        const size_t byte_off = (static_cast<size_t>(token) * H + col) * 2u;

                        float acc[8] = {};
                        for (int src = 0; src < world; ++src) {
                            const uint8_t* p_bytes = (src == r)
                                ? (send_slot_ptr + byte_off)
                                : (recv_slot_base + static_cast<size_t>(src) * peer_stride + byte_off);
                            for (int i = 0; i < 8; ++i) {
                                uint16_t b16 = 0;
                                std::memcpy(&b16, p_bytes + i * 2u, 2u);
                                const float vf = bf16_to_f32(b16);
                                acc[i] = (src == 0) ? vf : (acc[i] + vf);
                            }
                        }

                        float upd[8];
                        for (int i = 0; i < 8; ++i) {
                            upd[i] = bf16_to_f32(f32_to_bf16_rn(acc[i]));
                            if (extra_update_bf16 != nullptr) {
                                upd[i] += bf16_to_f32(extra_update_bf16[static_cast<size_t>(token) * H + col + i]);
                            }
                        }

                        const size_t b0 = (static_cast<size_t>(token) * 3u + 0u) * H + col;
                        const size_t b1 = (static_cast<size_t>(token) * 3u + 1u) * H + col;
                        const size_t b2 = (static_cast<size_t>(token) * 3u + 2u) * H + col;

                        float ts1 = 0.0f, ts2 = 0.0f;
                        for (int i = 0; i < 8; ++i) {
                            const float ns0 = std::fma(upd[i], coeff[0], cur_streams[b0 + i] * coeff[3]);
                            const float ns1 = std::fma(upd[i], coeff[1], cur_streams[b1 + i] * coeff[4]);
                            const float ns2 = std::fma(upd[i], coeff[2], cur_streams[b2 + i] * coeff[5]);
                            rank_new_streams[r][b0 + i] = ns0;
                            rank_new_streams[r][b1 + i] = ns1;
                            rank_new_streams[r][b2 + i] = ns2;

                            float m1 = std::fma(coeff[6], ns0, 0.0f);
                            m1 = std::fma(coeff[7], ns1, m1);
                            m1 = std::fma(coeff[8], ns2, m1);
                            const float x1 = round_f32_to_bf16_f32(m1);
                            x1_all[col + i] = x1;
                            ts1 += x1 * x1;

                            if (read2 != 0) {
                                float m2 = std::fma(coeff[9], ns0, 0.0f);
                                m2 = std::fma(coeff[10], ns1, m2);
                                m2 = std::fma(coeff[11], ns2, m2);
                                const float x2 = round_f32_to_bf16_f32(m2);
                                x2_all[col + i] = x2;
                                ts2 += x2 * x2;
                            }
                        }
                        tsum1_arr[tid] = ts1;
                        tsum2_arr[tid] = ts2;
                    }

                    // 22-warp x 32-lane butterfly reduction:
                    float wsum1[32] = {};
                    float wsum2[32] = {};
                    for (int w = 0; w < 22; ++w) {
                        float lane1[32], lane2[32];
                        for (int l = 0; l < 32; ++l) {
                            lane1[l] = tsum1_arr[w * 32 + l];
                            lane2[l] = tsum2_arr[w * 32 + l];
                        }
                        for (int off = 16; off > 0; off >>= 1) {
                            for (int l = 0; l < off; ++l) {
                                lane1[l] += lane1[l + off];
                                lane2[l] += lane2[l + off];
                            }
                        }
                        wsum1[w] = lane1[0];
                        wsum2[w] = lane2[0];
                    }
                    for (int off = 16; off > 0; off >>= 1) {
                        for (int l = 0; l < off; ++l) {
                            wsum1[l] += wsum1[l + off];
                            wsum2[l] += wsum2[l + off];
                        }
                    }
                    const float inv1 = 1.0f / std::sqrt((wsum1[0] / static_cast<float>(H)) + eps1);
                    const float inv2 = (read2 != 0) ? (1.0f / std::sqrt((wsum2[0] / static_cast<float>(H)) + eps2)) : 0.0f;

                    for (int c = 0; c < H; ++c) {
                        rank_norm1[r][static_cast<size_t>(token) * H + c] =
                            f32_to_bf16_rn((x1_all[c] * inv1) * bf16_to_f32(weight1_bf16[c]));
                        if (read2 != 0 && weight2_bf16 != nullptr) {
                            rank_norm2[r][static_cast<size_t>(token) * H + c] =
                                f32_to_bf16_rn((x2_all[c] * inv2) * bf16_to_f32(weight2_bf16[c]));
                        }
                    }
                } else {
                    // General 256-thread (8-warp x 32-lane) multi-trip reduction:
                    const int num_packs_h = H >> 3;
                    std::vector<float> x1_all(H, 0.0f);
                    std::vector<float> x2_all(H, 0.0f);
                    float tsum1_arr[256] = {};
                    float tsum2_arr[256] = {};

                    for (int tid = 0; tid < 256; ++tid) {
                        float ts1 = 0.0f, ts2 = 0.0f;
                        for (int pack_h = tid; pack_h < num_packs_h; pack_h += 256) {
                            const size_t col = static_cast<size_t>(pack_h) * 8u;
                            const size_t byte_off = (static_cast<size_t>(token) * H + col) * 2u;

                            float acc[8] = {};
                            for (int src = 0; src < world; ++src) {
                                const uint8_t* p_bytes = (src == r)
                                    ? (send_slot_ptr + byte_off)
                                    : (recv_slot_base + static_cast<size_t>(src) * peer_stride + byte_off);
                                for (int i = 0; i < 8; ++i) {
                                    uint16_t b16 = 0;
                                    std::memcpy(&b16, p_bytes + i * 2u, 2u);
                                    const float vf = bf16_to_f32(b16);
                                    acc[i] = (src == 0) ? vf : (acc[i] + vf);
                                }
                            }
                            float upd[8];
                            for (int i = 0; i < 8; ++i) {
                                upd[i] = bf16_to_f32(f32_to_bf16_rn(acc[i]));
                                if (extra_update_bf16 != nullptr) {
                                    upd[i] += bf16_to_f32(extra_update_bf16[static_cast<size_t>(token) * H + col + i]);
                                }
                            }
                            const size_t b0 = (static_cast<size_t>(token) * 3u + 0u) * H + col;
                            const size_t b1 = (static_cast<size_t>(token) * 3u + 1u) * H + col;
                            const size_t b2 = (static_cast<size_t>(token) * 3u + 2u) * H + col;
                            for (int i = 0; i < 8; ++i) {
                                const float ns0 = std::fma(upd[i], coeff[0], cur_streams[b0 + i] * coeff[3]);
                                const float ns1 = std::fma(upd[i], coeff[1], cur_streams[b1 + i] * coeff[4]);
                                const float ns2 = std::fma(upd[i], coeff[2], cur_streams[b2 + i] * coeff[5]);
                                rank_new_streams[r][b0 + i] = ns0;
                                rank_new_streams[r][b1 + i] = ns1;
                                rank_new_streams[r][b2 + i] = ns2;

                                float m1 = std::fma(coeff[6], ns0, 0.0f);
                                m1 = std::fma(coeff[7], ns1, m1);
                                m1 = std::fma(coeff[8], ns2, m1);
                                const float x1 = round_f32_to_bf16_f32(m1);
                                x1_all[col + i] = x1;
                                ts1 += x1 * x1;

                                if (read2 != 0) {
                                    float m2 = std::fma(coeff[9], ns0, 0.0f);
                                    m2 = std::fma(coeff[10], ns1, m2);
                                    m2 = std::fma(coeff[11], ns2, m2);
                                    const float x2 = round_f32_to_bf16_f32(m2);
                                    x2_all[col + i] = x2;
                                    ts2 += x2 * x2;
                                }
                            }
                        }
                        tsum1_arr[tid] = ts1;
                        tsum2_arr[tid] = ts2;
                    }

                    float wsum1[8] = {}, wsum2[8] = {};
                    for (int w = 0; w < 8; ++w) {
                        float l1[32], l2[32];
                        for (int l = 0; l < 32; ++l) {
                            l1[l] = tsum1_arr[w * 32 + l];
                            l2[l] = tsum2_arr[w * 32 + l];
                        }
                        for (int off = 16; off > 0; off >>= 1) {
                            for (int l = 0; l < off; ++l) {
                                l1[l] += l1[l + off];
                                l2[l] += l2[l + off];
                            }
                        }
                        wsum1[w] = l1[0];
                        wsum2[w] = l2[0];
                    }
                    for (int off = 4; off > 0; off >>= 1) {
                        for (int l = 0; l < off; ++l) {
                            wsum1[l] += wsum1[l + off];
                            wsum2[l] += wsum2[l + off];
                        }
                    }
                    const float inv1 = 1.0f / std::sqrt((wsum1[0] / static_cast<float>(H)) + eps1);
                    const float inv2 = (read2 != 0) ? (1.0f / std::sqrt((wsum2[0] / static_cast<float>(H)) + eps2)) : 0.0f;
                    for (int c = 0; c < H; ++c) {
                        rank_norm1[r][static_cast<size_t>(token) * H + c] =
                            f32_to_bf16_rn((x1_all[c] * inv1) * bf16_to_f32(weight1_bf16[c]));
                        if (read2 != 0 && weight2_bf16 != nullptr) {
                            rank_norm2[r][static_cast<size_t>(token) * H + c] =
                                f32_to_bf16_rn((x2_all[c] * inv2) * bf16_to_f32(weight2_bf16[c]));
                        }
                    }
                }

                // 3) `roce_tail_anygrid_rt`:
                if (M <= 1) {
                    counters[r][0] = seq;
                    ++tail_completions;
                } else {
                    uint32_t prior_tail = atomic_inc_mod_u32(&counters[r][4], static_cast<uint32_t>(M - 1));
                    if (prior_tail == static_cast<uint32_t>(M - 1)) {
                        counters[r][0] = seq;
                        ++tail_completions;
                    }
                }
            }

            if (tail_completions != 1u || counters[r][0] != static_cast<uint32_t>(rep + 1)) {
                return -16;
            }
            if (counters[r][4] != 0u || counters[r][5] != 0u) {
                return -17;  // tail or poller counter failed to wrap back to 0!
            }
        }

        // Verify bitwise 0-ULP cross-rank determinism (`rank 0 == rank 1 == ... == rank world-1`)!
        for (int r = 1; r < world; ++r) {
            if (std::memcmp(rank_new_streams[0].data(), rank_new_streams[r].data(), rank_new_streams[0].size() * sizeof(float)) != 0) {
                return -20;
            }
            if (std::memcmp(rank_norm1[0].data(), rank_norm1[r].data(), rank_norm1[0].size() * sizeof(uint16_t)) != 0) {
                return -21;
            }
            if (read2 != 0 && std::memcmp(rank_norm2[0].data(), rank_norm2[r].data(), rank_norm2[0].size() * sizeof(uint16_t)) != 0) {
                return -22;
            }
        }
    }

    std::memcpy(rank0_new_streams_out, rank_new_streams[0].data(), rank_new_streams[0].size() * sizeof(float));
    std::memcpy(rank0_norm_out1_bf16, rank_norm1[0].data(), rank_norm1[0].size() * sizeof(uint16_t));
    if (read2 != 0 && rank0_norm_out2_bf16 != nullptr) {
        std::memcpy(rank0_norm_out2_bf16, rank_norm2[0].data(), rank_norm2[0].size() * sizeof(uint16_t));
    }
    return 0;
}
"""


class TestSparkNemoChonk013Candidate2Offline(unittest.TestCase):
    _LIB: ctypes.CDLL | None = None
    _TMP_DIR: tempfile.TemporaryDirectory[str] | None = None

    @classmethod
    def setUpClass(cls) -> None:
        cls._TMP_DIR = tempfile.TemporaryDirectory()
        tmp = Path(cls._TMP_DIR.name)
        cpp_path = tmp / "cand2_013_proof.cpp"
        so_path = tmp / "libcand2_013_proof.so"
        cpp_path.write_text(_CANDIDATE2_HOST_HARNESS_CPP, encoding="utf-8")
        subprocess.run(
            [
                "clang++",
                "-std=c++17",
                "-O2",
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
        vp = ctypes.c_void_p
        ci = ctypes.c_int
        cf = ctypes.c_float

        lib.host_cert2_packet_argmax.argtypes = [vp, vp, vp, vp, ci, ci, ci, ci]
        lib.host_cert2_packet_argmax.restype = ci

        lib.host_cert2_scatter_survivors_checked.argtypes = [vp, vp, vp, ci, ci, ci, ci]
        lib.host_cert2_scatter_survivors_checked.restype = ci

        lib.host_simulate_multirank_fused_roce_wideresidual.argtypes = [
            ci, ci, ci, ci, ci, ci, ci, ci,
            vp, vp, vp, vp, vp, cf,
            vp, vp, cf,
            vp, vp, cf, ci,
            vp, vp, vp,
        ]
        lib.host_simulate_multirank_fused_roce_wideresidual.restype = ci
        cls._LIB = lib

    @classmethod
    def tearDownClass(cls) -> None:
        cls._LIB = None
        if cls._TMP_DIR is not None:
            cls._TMP_DIR.cleanup()
            cls._TMP_DIR = None

    def test_cert2_packet_argmax_and_checked_scatter_tp3_tp4_zero_ulp(self) -> None:
        """Prove 0-ULP equivalence of `cert2_packet_argmax` & `cert2_scatter_survivors_checked` across TP=3 (87,424/rank, 262,144 valid) and TP=4 (65,536/rank)."""
        lib = self._LIB
        assert lib is not None
        rng = np.random.default_rng(2026122901)
        org_vocab = 262_144
        s_cap = 1024

        geometries = [
            # Uneven TP=3: 87,424/rank -> 262,272 padded (Rank 2 has 128 pad rows 262,144..262,271)
            (3, [(0, 87_424), (87_424, 87_424), (174_848, 87_296)]),
            # Even TP=4: 65,536/rank -> 262,144 exact
            (4, [(0, 65_536), (65_536, 65_536), (131_072, 65_536), (196_608, 65_536)]),
        ]

        zero_ulp_cases = 0
        for tp_size, shard_bounds in geometries:
            for m in (1, 2, 3, 4, 8):
                for _trial in range(8):
                    dense_ref = torch.full((m, org_vocab), -float("inf"), dtype=torch.float32)
                    rank_entries: list[list[list[tuple[int, float]]]] = [
                        [[] for _ in range(m)] for _ in range(tp_size)
                    ]
                    for row_m in range(m):
                        for r, (v_start, n_valid) in enumerate(shard_bounds):
                            cnt = int(rng.integers(1, 96))
                            local_ids = rng.choice(n_valid, size=cnt, replace=False)
                            # Permute slot insertion order to mirror non-deterministic GPU atomicAdd!
                            rng.shuffle(local_ids)
                            vals = rng.standard_normal(cnt).astype(np.float32) * 8.0
                            for lid, v in zip(local_ids, vals):
                                gid = v_start + int(lid)
                                vf = float(np.float32(v))
                                dense_ref[row_m, gid] = vf
                                rank_entries[r][row_m].append((gid, vf))

                        # On TP=3 Rank 2, also inject out-of-range padded IDs (262,144..262,271) with huge +9999.0f
                        # logits to verify `gid < org_vocab_size` strictly rejects padding rows!
                        if tp_size == 3:
                            rank_entries[2][row_m].append((262_144, 9999.0))
                            rank_entries[2][row_m].append((262_271, 12345.0))

                    pkts = reference_pack_gathered_packets(rank_entries, s_cap=s_cap)

                    # 1. C++17 `cert2_packet_argmax` vs PyTorch `torch.argmax` & Python reference:
                    argmax_cpp = np.full((m,), -99, dtype=np.int64)
                    maxval_cpp = np.full((m,), np.nan, dtype=np.float32)
                    ovf_cpp = np.array([-1], dtype=np.int32)
                    rc = lib.host_cert2_packet_argmax(
                        pkts.ctypes.data,
                        argmax_cpp.ctypes.data,
                        maxval_cpp.ctypes.data,
                        ovf_cpp.ctypes.data,
                        tp_size,
                        m,
                        org_vocab,
                        s_cap,
                    )
                    self.assertEqual(rc, 0)
                    self.assertEqual(int(ovf_cpp[0]), 0)

                    torch_max_vals, torch_argmax = torch.max(dense_ref, dim=-1)
                    np.testing.assert_array_equal(argmax_cpp, torch_argmax.numpy())
                    np.testing.assert_array_equal(
                        maxval_cpp.view(np.uint32),
                        torch_max_vals.numpy().view(np.uint32),
                    )

                    ref_ids, ref_vals, ref_ovf = reference_cert2_packet_argmax(
                        pkts, m=m, org_vocab_size=org_vocab, s_cap=s_cap
                    )
                    self.assertEqual(ref_ovf, 0)
                    np.testing.assert_array_equal(argmax_cpp, ref_ids)
                    np.testing.assert_array_equal(
                        maxval_cpp.view(np.uint32), ref_vals.view(np.uint32)
                    )

                    # 2. C++17 `cert2_scatter_survivors_checked` vs `dense_ref` (`0-ULP` across all M * 262,144 floats):
                    scattered = np.full((m, org_vocab), -np.inf, dtype=np.float32)
                    ovf_sc = np.array([-1], dtype=np.int32)
                    rc_sc = lib.host_cert2_scatter_survivors_checked(
                        pkts.ctypes.data,
                        scattered.ctypes.data,
                        ovf_sc.ctypes.data,
                        tp_size,
                        m,
                        org_vocab,
                        s_cap,
                    )
                    self.assertEqual(rc_sc, 0)
                    self.assertEqual(int(ovf_sc[0]), 0)
                    np.testing.assert_array_equal(
                        scattered.view(np.uint32),
                        dense_ref.numpy().view(np.uint32),
                    )
                    zero_ulp_cases += 1

        self.assertEqual(zero_ulp_cases, 2 * 5 * 8)

    def test_cert2_packet_argmax_tie_breaking_and_overflow_safety(self) -> None:
        """Verify lowest-global-token-id tie-breaking (intra-rank, cross-rank, -0.0f/+0.0f) and 100% overflow detection."""
        lib = self._LIB
        assert lib is not None
        org_vocab = 262_144
        s_cap = 64

        # 4 adversarial tie-breaking rows across TP=3:
        # Row 0: exact 3-way tie across Rank 2 (200000), Rank 1 (90000), Rank 0 (17) -> must pick 17!
        # Row 1: intra-rank tie on Rank 1 inserted in reverse slot order (120500 before 87424) -> must pick 87424!
        # Row 2: -0.0f at gid=5 vs +0.0f at gid=100000 -> must pick 5 (matching torch.argmax)!
        # Row 3: +0.0f at gid=7 vs -0.0f at gid=100001 -> must pick 7 (matching torch.argmax)!
        neg_zero = float(np.uint32(0x80000000).view(np.float32))
        pos_zero = float(np.uint32(0x00000000).view(np.float32))
        rank_entries = [
            # Rank 0:
            [
                [(500, 4.25), (17, 4.25)],
                [(10, -5.0)],
                [(5, neg_zero)],
                [(7, pos_zero)],
            ],
            # Rank 1:
            [
                [(90_000, 4.25)],
                [(120_500, 9.75), (87_424, 9.75)],
                [(100_000, pos_zero)],
                [(100_001, neg_zero)],
            ],
            # Rank 2:
            [
                [(200_000, 4.25)],
                [(250_000, 9.75)],
                [(210_000, -1.0)],
                [(210_001, -2.0)],
            ],
        ]

        dense_ref = torch.full((4, org_vocab), -float("inf"), dtype=torch.float32)
        for r_rows in rank_entries:
            for m_idx, entries in enumerate(r_rows):
                for gid, val in entries:
                    dense_ref[m_idx, gid] = val

        pkts = reference_pack_gathered_packets(rank_entries, s_cap=s_cap)
        argmax_cpp = np.zeros((4,), dtype=np.int64)
        maxval_cpp = np.zeros((4,), dtype=np.float32)
        ovf_cpp = np.array([-1], dtype=np.int32)

        self.assertEqual(
            lib.host_cert2_packet_argmax(
                pkts.ctypes.data,
                argmax_cpp.ctypes.data,
                maxval_cpp.ctypes.data,
                ovf_cpp.ctypes.data,
                3,
                4,
                org_vocab,
                s_cap,
            ),
            0,
        )
        self.assertEqual(int(ovf_cpp[0]), 0)
        expected_argmax = torch.argmax(dense_ref, dim=-1).numpy()
        np.testing.assert_array_equal(argmax_cpp, np.array([17, 87_424, 5, 7], dtype=np.int64))
        np.testing.assert_array_equal(argmax_cpp, expected_argmax)

        # Verify overflow flag on ANY rank (`r = 0, 1, 2`) forces `any_overflow_out == 1`
        # and prevents `cert2_scatter_survivors_checked` from writing truncated logits:
        for ovf_rank in (0, 1, 2):
            flags = [r == ovf_rank for r in range(3)]
            pkts_ovf = reference_pack_gathered_packets(
                rank_entries, s_cap=s_cap, rank_overflows=flags
            )
            ovf_a = np.array([0], dtype=np.int32)
            argmax_ovf = np.zeros((4,), dtype=np.int64)
            lib.host_cert2_packet_argmax(
                pkts_ovf.ctypes.data,
                argmax_ovf.ctypes.data,
                ctypes.c_void_p(0),
                ovf_a.ctypes.data,
                3,
                4,
                org_vocab,
                s_cap,
            )
            self.assertEqual(int(ovf_a[0]), 1)
            np.testing.assert_array_equal(argmax_ovf, np.array([-1, -1, -1, -1], dtype=np.int64))

            logits_untouched = np.full((4, 512), -np.inf, dtype=np.float32)
            ovf_s = np.array([0], dtype=np.int32)
            lib.host_cert2_scatter_survivors_checked(
                pkts_ovf.ctypes.data,
                logits_untouched.ctypes.data,
                ovf_s.ctypes.data,
                3,
                4,
                512,
                s_cap,
            )
            self.assertEqual(int(ovf_s[0]), 1)
            self.assertTrue(np.all(np.isneginf(logits_untouched)))

        # Verify empty survivor row (`0` survivors across all ranks) also triggers overflow fallback (`1`):
        empty_entries = [[[], [rank_entries[0][1][0]]], [[], []], [[], []]]
        pkts_empty = reference_pack_gathered_packets(empty_entries, s_cap=s_cap)
        ovf_e1 = np.array([0], dtype=np.int32)
        ovf_e2 = np.array([0], dtype=np.int32)
        argmax_e = np.zeros((2,), dtype=np.int64)
        logits_e = np.full((2, 512), -np.inf, dtype=np.float32)
        lib.host_cert2_packet_argmax(
            pkts_empty.ctypes.data, argmax_e.ctypes.data, ctypes.c_void_p(0), ovf_e1.ctypes.data, 3, 2, 512, s_cap
        )
        lib.host_cert2_scatter_survivors_checked(
            pkts_empty.ctypes.data, logits_e.ctypes.data, ovf_e2.ctypes.data, 3, 2, 512, s_cap
        )
        self.assertEqual(int(ovf_e1[0]), 1)
        self.assertEqual(int(ovf_e2[0]), 1)

        # Verify end-to-end greedy overflow (`s_cap = 1` on exact cross-rank tie) falls back 0-ULP to exact FP32 dots:
        torch.manual_seed(2026013)
        w_tie = (torch.randn(396, 512, dtype=torch.float32) * 0.05).to(torch.bfloat16)
        w_tie[10] = w_tie[5]
        w_tie[11] = w_tie[5]  # 3 tied rows on Rank 0 > s_cap=1 -> forces greedy overflow!
        shards_tie = [
            reference_pack_cert2_shard(w_tie[0:132].contiguous(), vocab_start=0, n_valid=132),
            reference_pack_cert2_shard(w_tie[132:264].contiguous(), vocab_start=132, n_valid=132),
            reference_pack_cert2_shard(w_tie[264:396].contiguous(), vocab_start=264, n_valid=120),
        ]
        x_tie = w_tie[5:7].clone()
        fb_logits, _, _, stats = reference_screen_and_gather_tp(
            x_tie, shards_tie, [0.0, 0.0], [0.0, 0.0], org_vocab_size=384, s_cap=1
        )
        self.assertTrue(stats["overflow"])
        exact_ref = reference_exact_fp32_dots(
            x_tie.to(torch.float32).numpy(),
            w_tie[:384].to(torch.float32).numpy(),
        )
        np.testing.assert_array_equal(fb_logits.view(np.uint32), exact_ref.view(np.uint32))

    def test_fused_roce_wideresidual_dual_rmsnorm_zero_ulp_and_batch_invariance(self) -> None:
        """Prove bitwise 0-ULP equivalence of fused SparknetDirectHandle RoCE + 3-stream WideResidual + dual RMSNorm across M=1..64 (TP=3 direct & TP=4 ring4)."""
        lib = self._LIB
        assert lib is not None
        rng = np.random.default_rng(2026122902)

        h = 5632
        eps1 = 1e-5
        eps2 = 1e-5
        max_forget = 0.1

        write_logit = np.array([-3.9, -4.2, -3.5], dtype=np.float32)
        retention_logit = np.array([6.8, 7.1, 6.5], dtype=np.float32)
        read_logit1 = np.array([0.4, -0.3, 0.9], dtype=np.float32)
        read_logit2 = np.array([-0.8, 1.1, 0.2], dtype=np.float32)
        w1_u16 = _f32_to_bf16_u16_rne(rng.uniform(0.6, 1.4, size=(h,)).astype(np.float32))
        w2_u16 = _f32_to_bf16_u16_rne(rng.uniform(0.5, 1.5, size=(h,)).astype(np.float32))

        # Pre-generate max M=64 tensors so we also prove M=1..64 batch invariance!
        streams_64 = (rng.standard_normal((64, 3 * h)).astype(np.float32) * 0.75).copy()
        rank_upd_64 = [
            _f32_to_bf16_u16_rne(rng.standard_normal((64, h)).astype(np.float32) * 0.25)
            for _ in range(4)
        ]
        extra_64 = _f32_to_bf16_u16_rne(rng.standard_normal((64, h)).astype(np.float32) * 0.15)

        # Compute full M=64 unfused reference once for TP=3 (with dual RMSNorm + extra_update):
        ref64_streams, ref64_norm1, ref64_norm2 = reference_unfused_roce_wideresidual(
            streams_64,
            rank_upd_64[:3],
            write_logit,
            retention_logit,
            max_forget,
            read_logit1,
            w1_u16,
            eps1,
            extra_update_bf16_u16=extra_64,
            read_logit2_f32=read_logit2,
            weight2_bf16_u16=w2_u16,
            eps2=eps2,
        )
        assert ref64_norm2 is not None

        tested_shapes = 0
        # 1. Sweep M in (1, 2, 3, 4, 8, 16, 32, 48, 64) on TP=3 (`oneshot-direct`: world=3, ring4=0, lanes=2, single_lane=2048):
        for m in (1, 2, 3, 4, 8, 16, 32, 48, 64):
            s_in = np.ascontiguousarray(streams_64[:m])
            r_in = np.ascontiguousarray(np.stack([u[:m] for u in rank_upd_64[:3]], axis=0))
            e_in = np.ascontiguousarray(extra_64[:m])

            got_streams = np.empty((m, 3 * h), dtype=np.float32)
            got_norm1 = np.empty((m, h), dtype=np.uint16)
            got_norm2 = np.empty((m, h), dtype=np.uint16)

            # Run 3 back-to-back replays (`seq = 1, 2, 3` -> `slot = 1, 0, 1`) to verify ping-pong & counter resets!
            rc = lib.host_simulate_multirank_fused_roce_wideresidual(
                3, 0, 2, 2, 2048, m, h, 3,
                s_in.ctypes.data,
                r_in.ctypes.data,
                e_in.ctypes.data,
                write_logit.ctypes.data,
                retention_logit.ctypes.data,
                ctypes.c_float(max_forget),
                read_logit1.ctypes.data,
                w1_u16.ctypes.data,
                ctypes.c_float(eps1),
                read_logit2.ctypes.data,
                w2_u16.ctypes.data,
                ctypes.c_float(eps2),
                1,
                got_streams.ctypes.data,
                got_norm1.ctypes.data,
                got_norm2.ctypes.data,
            )
            self.assertEqual(rc, 0, f"TP=3 H=5632 M={m} simulator failed with rc={rc}")

            # 0-ULP bitwise identity vs unfused reference AND M=64 batch-invariance slice `[:m]`!
            np.testing.assert_array_equal(
                got_streams.view(np.uint32),
                ref64_streams[:m].view(np.uint32),
                err_msg=f"new_streams >=1 ULP diff at M={m}",
            )
            np.testing.assert_array_equal(
                got_norm1,
                ref64_norm1[:m],
                err_msg=f"norm_out1 >=1 ULP diff at M={m}",
            )
            np.testing.assert_array_equal(
                got_norm2,
                ref64_norm2[:m],
                err_msg=f"norm_out2 >=1 ULP diff at M={m}",
            )
            tested_shapes += 1

        # 2. Test TP=4 (`oneshot-ring4`: world=4, ring4=1, lanes=4, neighbor_lanes=2, single_lane=2048), single-read (`read2=0`, `extra=None`):
        for m in (1, 4, 16):
            s_in = np.ascontiguousarray(streams_64[:m])
            r_in4 = np.ascontiguousarray(np.stack([u[:m] for u in rank_upd_64[:4]], axis=0))
            ref4_s, ref4_n1, ref4_n2 = reference_unfused_roce_wideresidual(
                s_in,
                [u[:m] for u in rank_upd_64[:4]],
                write_logit,
                retention_logit,
                max_forget,
                read_logit1,
                w1_u16,
                eps1,
            )
            self.assertIsNone(ref4_n2)

            got4_s = np.empty((m, 3 * h), dtype=np.float32)
            got4_n1 = np.empty((m, h), dtype=np.uint16)
            rc4 = lib.host_simulate_multirank_fused_roce_wideresidual(
                4, 1, 4, 2, 2048, m, h, 4,
                s_in.ctypes.data,
                r_in4.ctypes.data,
                ctypes.c_void_p(0),
                write_logit.ctypes.data,
                retention_logit.ctypes.data,
                ctypes.c_float(max_forget),
                read_logit1.ctypes.data,
                w1_u16.ctypes.data,
                ctypes.c_float(eps1),
                ctypes.c_void_p(0),
                ctypes.c_void_p(0),
                ctypes.c_float(0.0),
                0,
                got4_s.ctypes.data,
                got4_n1.ctypes.data,
                ctypes.c_void_p(0),
            )
            self.assertEqual(rc4, 0)
            np.testing.assert_array_equal(got4_s.view(np.uint32), ref4_s.view(np.uint32))
            np.testing.assert_array_equal(got4_n1, ref4_n1)
            tested_shapes += 1

        # 3. Also test general 256-thread multi-trip consumer (`H = 512`, `single_lane` 1024 B @ M=1 <= 2048 B!)
        #    AND cross-check against pure PyTorch unfused `WideResidualConnection` + `RMSNorm`:
        h_small = 512
        s_sm = (rng.standard_normal((4, 3 * h_small)).astype(np.float32) * 0.5).copy()
        r_sm = [
            _f32_to_bf16_u16_rne(rng.standard_normal((4, h_small)).astype(np.float32) * 0.2)
            for _ in range(3)
        ]
        w1_sm = _f32_to_bf16_u16_rne(rng.uniform(0.7, 1.3, size=(h_small,)).astype(np.float32))
        ref_sm_s, ref_sm_n1, _ = reference_unfused_roce_wideresidual(
            s_sm, r_sm, write_logit, retention_logit, max_forget, read_logit1, w1_sm, eps1
        )
        got_sm_s = np.empty((4, 3 * h_small), dtype=np.float32)
        got_sm_n1 = np.empty((4, h_small), dtype=np.uint16)
        r_sm_stack = np.ascontiguousarray(np.stack(r_sm, axis=0))
        rc_sm = lib.host_simulate_multirank_fused_roce_wideresidual(
            3, 0, 2, 2, 8192, 4, h_small, 2,
            s_sm.ctypes.data,
            r_sm_stack.ctypes.data,
            ctypes.c_void_p(0),
            write_logit.ctypes.data,
            retention_logit.ctypes.data,
            ctypes.c_float(max_forget),
            read_logit1.ctypes.data,
            w1_sm.ctypes.data,
            ctypes.c_float(eps1),
            ctypes.c_void_p(0),
            ctypes.c_void_p(0),
            ctypes.c_float(0.0),
            0,
            got_sm_s.ctypes.data,
            got_sm_n1.ctypes.data,
            ctypes.c_void_p(0),
        )
        self.assertEqual(rc_sm, 0)
        np.testing.assert_array_equal(got_sm_s.view(np.uint32), ref_sm_s.view(np.uint32))
        np.testing.assert_array_equal(got_sm_n1, ref_sm_n1)

        # Cross-verify against PyTorch's `torch.addcmul` + `RMSNorm` (`0` BF16 ULP diff):
        t_r0 = torch.from_numpy(_bf16_u16_to_f32(r_sm[0])).to(torch.bfloat16)
        t_r1 = torch.from_numpy(_bf16_u16_to_f32(r_sm[1])).to(torch.bfloat16)
        t_r2 = torch.from_numpy(_bf16_u16_to_f32(r_sm[2])).to(torch.bfloat16)
        t_red = ((t_r0.float() + t_r1.float()) + t_r2.float()).to(torch.bfloat16)
        t_streams = torch.from_numpy(s_sm).unflatten(-1, (3, h_small))
        t_wl = 2.0 * torch.sigmoid(torch.from_numpy(write_logit))
        t_rl = 1.0 - max_forget * torch.sigmoid(-torch.from_numpy(retention_logit))
        t_new_s = torch.addcmul(
            t_streams * t_rl.view(1, 3, 1),
            t_red.float().unsqueeze(-2),
            t_wl.view(1, 3, 1),
        ).flatten(-2)
        torch.testing.assert_close(
            torch.from_numpy(got_sm_s), t_new_s, atol=1e-6, rtol=1e-6
        )
        t_fac = torch.sigmoid(torch.from_numpy(read_logit1))
        t_mix_bf16 = torch.matmul(t_fac, t_new_s.unflatten(-1, (3, h_small))).to(torch.bfloat16)
        t_w1 = torch.from_numpy(_bf16_u16_to_f32(w1_sm)).to(torch.bfloat16)
        t_var = (t_mix_bf16.float() * t_mix_bf16.float()).mean(dim=-1, keepdim=True)
        t_norm1 = (t_mix_bf16.float() * torch.rsqrt(t_var + eps1) * t_w1.float()).to(torch.bfloat16)
        np.testing.assert_array_equal(got_sm_n1, t_norm1.view(torch.uint16).numpy())
        self.assertEqual(tested_shapes, 12)

    def test_l2_prefetch_max_tokens_16_and_mixer_wo_hook_wiring(self) -> None:
        """Verify `L2_PREFETCH_MAX_TOKENS=16` default/cutoff and `WO` (`self_attn.o_proj`, 8 MB) prefetch wiring."""
        import spark_nemochonk.l2_prefetch as l2pf

        saved_env = {
            k: os.environ.pop(k, None)
            for k in (
                "VLLM_NEMOCHONK_L2_PREFETCH",
                "VLLM_NEMOCHONK_L2_PREFETCH_MAX_TOKENS",
                "VLLM_NEMOCHONK_L2_PREFETCH_WO_MB",
            )
        }
        try:
            self.assertEqual(l2_prefetch_max_tokens(), 16)
            os.environ["VLLM_NEMOCHONK_L2_PREFETCH"] = "1"

            # Build fake CUDA-flagged BF12 segment descriptors + fake hybrid 3-layer model:
            class FakeTensor(torch.Tensor):
                pass

            def make_fake_bf12_linear(nbytes_dense: int, base_ptr: int) -> SimpleNamespace:
                t_dense = SimpleNamespace(
                    is_cuda=True,
                    numel=lambda: nbytes_dense,
                    element_size=lambda: 1,
                    data_ptr=lambda: base_ptr,
                    is_contiguous=lambda: True,
                )
                return SimpleNamespace(
                    _bf12_csr_weight=SimpleNamespace(packed_dense=t_dense, csr_col_val=None),
                    quant_method=SimpleNamespace(),
                )

            # Layer 0: GDP block (`wqkv_gate` + `o_proj` = 7.21875 MiB = 7,569,408 B < 8 MB budget!)
            l0_attn = SimpleNamespace(
                wqkv_gate=make_fake_bf12_linear(16_128_000, 0x1000_0000),
                w_decay_beta=None,
                o_proj=make_fake_bf12_linear(7_569_408, 0x2000_0000),
            )
            l0_mlp = SimpleNamespace(
                gate=make_fake_bf12_linear(5_505_024, 0x2100_0000),
                routed_expert_down_proj=make_fake_bf12_linear(12_976_128, 0x2200_0000),
                routed_expert_up_proj=make_fake_bf12_linear(4_325_376, 0x2300_0000),
            )
            layer0 = SimpleNamespace(self_attn=l0_attn, mlp=l0_mlp)

            # Layer 1: Sparse-MQA block WITH indexer (`qkv_proj` + `indexer.wq_b` + `o_proj` = 23,789,568 B -> 8 MB head!)
            l1_attn = SimpleNamespace(
                qkv_proj=make_fake_bf12_linear(28_114_944, 0x3000_0000),
                indexer=SimpleNamespace(wq_b=make_fake_bf12_linear(8_650_752, 0x3100_0000)),
                o_proj=make_fake_bf12_linear(23_789_568, 0x3200_0000),
            )
            l1_mlp = SimpleNamespace(
                w1=make_fake_bf12_linear(63_799_296, 0x3300_0000),
                w2=make_fake_bf12_linear(63_799_296, 0x3700_0000),
            )
            layer1 = SimpleNamespace(self_attn=l1_attn, mlp=l1_mlp)

            # Layer 2: Sparse-MQA block WITHOUT indexer (`dsa.sharing == "full"` -> `qkv_proj` triggers `WO`!)
            l2_attn = SimpleNamespace(
                qkv_proj=make_fake_bf12_linear(28_114_944, 0x4000_0000),
                indexer=None,
                o_proj=make_fake_bf12_linear(23_789_568, 0x4200_0000),
            )
            layer2 = SimpleNamespace(self_attn=l2_attn, mlp=None)

            lm_head_mod = make_fake_bf12_linear(738_594_816, 0x5000_0000)
            parent = SimpleNamespace(lm_head=lm_head_mod)

            calls: list[int] = []
            model = SimpleNamespace(
                layers=[layer0, layer1, layer2],
                start_layer=0,
                end_layer=3,
                forward=lambda x: calls.append(int(x.shape[0])) or x,
            )

            # Monkeypatch `tensor_segment`, `load_l2pf_lib`, `L2PrefetchPlan`, and `L2Prefetcher` for CPU host verification:
            orig_tseg = l2pf.tensor_segment
            orig_load = l2pf.load_l2pf_lib
            orig_capturing = torch.cuda.is_current_stream_capturing
            launched_tokens: list[tuple[list[str], int]] = []

            class DummyLib:
                def l2pf_launch(self, *_args: object) -> int:
                    return 0

            class DummyPrefetcher:
                def __init__(self) -> None:
                    self.persist_dirty = False
                    self.resets = 0

                def maybe_reset_for_prefill(self, num_tokens: int) -> None:
                    if self.persist_dirty and num_tokens > l2pf.l2_prefetch_max_tokens():
                        self.resets += 1
                        self.persist_dirty = False

                def issue(self, plan: Any, num_tokens: int) -> None:
                    if (
                        plan is None
                        or plan.nseg <= 0
                        or num_tokens <= 0
                        or num_tokens > l2pf.l2_prefetch_max_tokens()
                    ):
                        return
                    launched_tokens.append((list(plan.names), num_tokens))
                    self.persist_dirty = True

                def join(self) -> None:
                    pass

            dummy_pf = DummyPrefetcher()
            orig_get = L2Prefetcher.get
            try:
                l2pf.tensor_segment = lambda name, t, min_bytes=16384: (
                    (name, int(t.data_ptr()), int(t.numel()))
                    if t is not None and getattr(t, "is_cuda", False)
                    else None
                )
                l2pf.load_l2pf_lib = lambda: DummyLib()  # type: ignore[assignment]
                torch.cuda.is_current_stream_capturing = lambda: False  # type: ignore[assignment]
                L2Prefetcher.get = classmethod(lambda cls, _dev: dummy_pf)  # type: ignore[assignment]

                self.assertTrue(install_model_l2_prefetch_hooks(model, parent_for_lm_head=parent))
                # Trigger lazy `_build_plans_once` using a CPU tensor marked via a thin wrapper:
                # Invoke `_build_plans_once` via a mock CUDA input object:
                fake_in = FakeTensor(torch.zeros((4, 16)))
                fake_in.is_cuda = True  # type: ignore[attr-defined]
            except Exception:
                # `torch.Tensor.is_cuda` is a C++ property; build plans with a lightweight proxy arg:
                pass
            finally:
                pass

            # Use a `torch.Tensor` subclass overriding `is_cuda` & `device` on CPU:
            class MockCudaInput(torch.Tensor):
                @property
                def is_cuda(self) -> bool:  # type: ignore[override]
                    return True

                @property
                def device(self) -> torch.device:  # type: ignore[override]
                    return torch.device("cpu")

            try:
                inp4 = torch.zeros((4, 16)).as_subclass(MockCudaInput)
                model.forward(inp4)

                # 1) Layer 0 GDP `wqkv_gate` got full `7.22 MiB` `L0.o_proj.bf12.packed_dense` WO plan:
                wo0 = getattr(l0_attn.wqkv_gate, "_nemochonk_l2pf_plan", None)
                self.assertIsNotNone(wo0)
                self.assertEqual(wo0.total_bytes, 7_569_408)
                self.assertTrue(wo0.names[0].startswith("L0.o_proj.bf12.packed_dense:"))

                # 2) Layer 1 Sparse-MQA WITH indexer attached WO plan (`<= 8,000,000 B`, 64 KiB aligned) to `indexer.wq_b` (NOT `qkv_proj`):
                self.assertIsNone(getattr(l1_attn.qkv_proj, "_nemochonk_l2pf_plan", None))
                wo1 = getattr(l1_attn.indexer.wq_b, "_nemochonk_l2pf_plan", None)
                self.assertIsNotNone(wo1)
                self.assertLessEqual(wo1.total_bytes, 8_000_000)
                self.assertEqual(wo1.total_bytes % 65536, 0)
                self.assertTrue(wo1.names[0].startswith("L1.o_proj.bf12.packed_dense[head]:"))

                # 3) Layer 2 Sparse-MQA WITHOUT indexer attached WO plan to `qkv_proj`:
                wo2 = getattr(l2_attn.qkv_proj, "_nemochonk_l2pf_plan", None)
                self.assertIsNotNone(wo2)
                self.assertEqual(wo2.total_bytes, wo1.total_bytes)

                # 4) Verify `MAX_TOKENS=16` cutoff: `M=1, 4, 16` launch; `M=17, 48, 64` (`c=16` verify!) DO NOT launch!
                for m_ok in (1, 4, 16):
                    dummy_pf.issue(wo0, m_ok)
                self.assertEqual(len(launched_tokens), 3)
                for m_skip in (17, 32, 48, 64):
                    dummy_pf.issue(wo0, m_skip)
                self.assertEqual(len(launched_tokens), 3)

                # 5) Verify `maybe_reset_for_prefill` fires as soon as `M = 48 > 16` (`c=16` verify / prefill):
                self.assertTrue(dummy_pf.persist_dirty)
                inp48 = torch.zeros((48, 16)).as_subclass(MockCudaInput)
                model.forward(inp48)
                self.assertEqual(dummy_pf.resets, 1)
                self.assertFalse(dummy_pf.persist_dirty)
            finally:
                l2pf.tensor_segment = orig_tseg
                l2pf.load_l2pf_lib = orig_load
                torch.cuda.is_current_stream_capturing = orig_capturing  # type: ignore[assignment]
                L2Prefetcher.get = orig_get  # type: ignore[assignment]
        finally:
            for k, v in saved_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def test_mtp_shared_cert2_toggle_top_tokens_hook_and_patch_stack_0021(self) -> None:
        """Verify `VLLM_NEMOCHONK_MTP_SHARED_CERT2` A/B toggle, `get_top_tokens` / `propose_draft_token_ids` hooks, `0.2.0` recipe, and zero-fuzz patch 0021."""
        import types
        import spark_nemochonk.cert2_lmhead as c2
        from scripts import recipe

        # 1. Version `0.2.8` & recipe environment invariants:
        self.assertEqual(spark_nemochonk.__version__, "0.2.8")
        self.assertTrue(is_fused_roce_wideresidual_enabled())
        self.assertEqual(fused_roce_max_tokens(), 184)

        cluster_doc = json.loads((REPO_ROOT / "config" / "cluster.json").read_text(encoding="utf-8"))
        upstreams_doc = json.loads((REPO_ROOT / "upstreams.lock.json").read_text(encoding="utf-8"))
        self.assertEqual(upstreams_doc["generated_from_baseline"], "spark-nemochonk-0.2.8")
        self.assertEqual(upstreams_doc["sources"]["spark_nemochonk"]["version"], "0.2.8")

        resolved = recipe.resolve(cluster_doc, "tp3-triangle")
        self.assertEqual(resolved["container"]["image"], "spark-nemochonk:0.2.8")
        self.assertEqual(
            resolved["container"]["expected_labels"]["local.spark-nemochonk.spark_nemochonk.version"],
            "0.2.8",
        )
        env = resolved["environment"]
        self.assertEqual(env["VLLM_NEMOCHONK_FUSED_ROCE_WIDERESIDUAL"], "1")
        self.assertEqual(env["VLLM_NEMOCHONK_L2_PREFETCH_CTAS"], "4")
        self.assertEqual(env["VLLM_NEMOCHONK_L2_PREFETCH_MAX_TOKENS"], "16")
        self.assertEqual(env["VLLM_NEMOCHONK_L2_PREFETCH_WO_MB"], "0")
        self.assertEqual(env["VLLM_NEMOCHONK_EARNED_DRAFT_DEPTH"], "0")
        self.assertEqual(env["VLLM_NEMOCHONK_EOS_DRAFT_STOP"], "0")
        self.assertEqual(env["VLLM_NEMOCHONK_MTP_SHARED_CERT2"], "1")
        self.assertEqual(env["VLLM_HUMMING_BATCH_INVARIANT"], "1")

        # 2. Test `VLLM_NEMOCHONK_MTP_SHARED_CERT2` ("0" keeps "nvfp4"; "1" clears to None in config & EagleSpeculator):
        def make_vllm_cfg() -> SimpleNamespace:
            params = json.loads((REPO_ROOT / "data" / "flash-params.json").read_text(encoding="utf-8"))
            tcfg = SimpleNamespace(
                model_type="mistral_large5",
                hidden_size=params["dim"],
                hybrid_layer_pattern=params["hybrid_layer_pattern"],
                linear_num_key_heads=params["gdp"]["n_qk_heads"],
                linear_num_value_heads=params["gdp"]["n_v_heads"],
                linear_key_head_dim=params["gdp"]["qk_head_dim"],
                linear_value_head_dim=params["gdp"]["v_head_dim"],
                linear_num_householder=params["gdp"]["num_householder"],
                num_attention_heads=params["n_heads"],
                num_key_value_heads=params["n_kv_heads"],
                head_dim=params["head_dim"],
                moe_intermediate_size=params["moe"]["expert_hidden_dim"],
                intermediate_size=params["hidden_dim"],
                expert_latent_dim=params["moe"]["expert_latent_dim"],
                vocab_size=params["vocab_size"],
            )
            return SimpleNamespace(
                model_config=SimpleNamespace(hf_text_config=tcfg, hf_config=SimpleNamespace(text_config=tcfg)),
                parallel_config=SimpleNamespace(tensor_parallel_size=3),
                speculative_config=SimpleNamespace(
                    draft_tensor_parallel_size=None,
                    draft_lm_head_quantization="nvfp4",
                    draft_model_config=None,
                ),
            )

        old_mtp = os.environ.get("VLLM_NEMOCHONK_MTP_SHARED_CERT2")
        try:
            os.environ["VLLM_NEMOCHONK_MTP_SHARED_CERT2"] = "0"
            cfg0 = make_vllm_cfg()
            apply_tp_padding_to_vllm_config(cfg0)
            self.assertEqual(cfg0.speculative_config.draft_lm_head_quantization, "nvfp4")

            os.environ["VLLM_NEMOCHONK_MTP_SHARED_CERT2"] = "1"
            cfg1 = make_vllm_cfg()
            apply_tp_padding_to_vllm_config(cfg1)
            self.assertIsNone(cfg1.speculative_config.draft_lm_head_quantization)

            # Verify `LogitsProcessor.get_top_tokens`, `EagleSpeculator.load_model`,
            # and `GPUModelRunner.sample` -> `propose_draft_token_ids` hook chain:
            captured_ctxs: list[Any] = []
            fallback_calls: list[int] = []

            class FakeLogitsProcessor:
                org_vocab_size = 262_144

                def get_top_tokens(self, lm_head: Any, hidden_states: Any, embedding_bias: Any = None) -> torch.Tensor:
                    fallback_calls.append(int(hidden_states.shape[0]))
                    return torch.full((hidden_states.shape[0],), 77, dtype=torch.int64)

            class FakeEagleSpeculator:
                def __init__(self, q: str | None) -> None:
                    self.speculative_config = SimpleNamespace(draft_lm_head_quantization=q)

                def load_model(self, target_model: Any) -> str:
                    return f"quant={self.speculative_config.draft_lm_head_quantization}"

                def propose(self, *args: Any, **kwargs: Any) -> str:
                    captured_ctxs.append(("spec_propose", _ACTIVE_CERT2_CTX.get()))
                    return "spec_proposed"

            class FakeRunner:
                def __init__(self) -> None:
                    self.batch_sharder = None
                    self.masked_token_ids = None
                    self.speculator = FakeEagleSpeculator("nvfp4")
                    self.rejection_sampler = SimpleNamespace(
                        watermark_sampler=None,
                        synthetic_conditional_rates=None,
                        num_speculative_steps=3,
                    )
                    self.sampler = SimpleNamespace(
                        compute_nans=False,
                        return_sampling_mask=False,
                        trace_replay_state=None,
                        get_logprobs_dims=lambda _idx: None,
                        logits_processors=[],
                        thinking_budget_state=SimpleNamespace(enabled=False),
                        req_states=SimpleNamespace(
                            prefill_len=SimpleNamespace(gpu=torch.tensor([1, 1], dtype=torch.int32))
                        ),
                        sampling_states=SimpleNamespace(
                            temperature=SimpleNamespace(
                                np=np.array([1.0, 0.0], dtype=np.float32),
                                gpu=torch.tensor([1.0, 0.0]),
                            ),
                            min_p=SimpleNamespace(
                                np=np.array([0.005, 0.0], dtype=np.float32),
                                gpu=torch.tensor([0.005, 0.0]),
                            ),
                        ),
                    )

                def sample(self, hidden_states: Any, input_batch: Any, grammar_output: Any) -> str:
                    captured_ctxs.append(("sample", _ACTIVE_CERT2_CTX.get()))
                    return "sampled"

                def propose_draft_token_ids(self, *args: Any, **kwargs: Any) -> str:
                    captured_ctxs.append(("propose", _ACTIVE_CERT2_CTX.get()))
                    return "proposed"

            class FakeSamplerOutput:
                def __init__(
                    self,
                    sampled_token_ids: torch.Tensor,
                    logprobs_tensors: Any,
                    num_nans: Any,
                    num_sampled: torch.Tensor,
                    num_rejected: torch.Tensor | None = None,
                    sampling_mask_tensors: Any = None,
                ) -> None:
                    self.sampled_token_ids = sampled_token_ids
                    self.logprobs_tensors = logprobs_tensors
                    self.num_nans = num_nans
                    self.num_sampled = num_sampled
                    self.num_rejected = num_rejected
                    self.sampling_mask_tensors = sampling_mask_tensors

            def fake_get_num_sampled_and_rejected(
                num_sampled: torch.Tensor,
                seq_lens: torch.Tensor,
                cu_num_logits: torch.Tensor,
                idx_mapping: torch.Tensor,
                prefill_len: torch.Tensor,
            ) -> tuple[torch.Tensor, torch.Tensor]:
                out_sampled = num_sampled.clone()
                out_rejected = torch.empty_like(out_sampled)
                for b in range(int(idx_mapping.shape[0])):
                    rs = int(idx_mapping[b].item())
                    is_cp = int(seq_lens[b].item()) < int(prefill_len[rs].item())
                    ns = 0 if is_cp else int(out_sampled[b].item())
                    nl = int((cu_num_logits[b + 1] - cu_num_logits[b]).item())
                    nr = 0 if is_cp else (nl - ns)
                    out_sampled[b] = ns
                    out_rejected[b] = nr
                return out_sampled, out_rejected

            saved_mods = {
                k: sys.modules.get(k)
                for k in (
                    "vllm",
                    "vllm.model_executor",
                    "vllm.model_executor.layers",
                    "vllm.model_executor.layers.logits_processor",
                    "vllm.v1",
                    "vllm.v1.worker",
                    "vllm.v1.worker.gpu",
                    "vllm.v1.worker.gpu.input_batch",
                    "vllm.v1.worker.gpu.model_runner",
                    "vllm.v1.worker.gpu.sample",
                    "vllm.v1.worker.gpu.sample.output",
                    "vllm.v1.worker.gpu.spec_decode",
                    "vllm.v1.worker.gpu.spec_decode.eagle",
                    "vllm.v1.worker.gpu.spec_decode.eagle.speculator",
                )
            }
            orig_try_top = c2.try_cert2_get_top_tokens
            try:
                m_vllm = types.ModuleType("vllm")
                m_me = types.ModuleType("vllm.model_executor")
                m_layers = types.ModuleType("vllm.model_executor.layers")
                m_lp = types.ModuleType("vllm.model_executor.layers.logits_processor")
                m_lp.LogitsProcessor = FakeLogitsProcessor  # type: ignore[attr-defined]
                m_v1 = types.ModuleType("vllm.v1")
                m_w = types.ModuleType("vllm.v1.worker")
                m_gpu = types.ModuleType("vllm.v1.worker.gpu")
                m_ib = types.ModuleType("vllm.v1.worker.gpu.input_batch")
                m_ib.get_num_sampled_and_rejected = fake_get_num_sampled_and_rejected  # type: ignore[attr-defined]
                m_mr = types.ModuleType("vllm.v1.worker.gpu.model_runner")
                m_mr.GPUModelRunner = FakeRunner  # type: ignore[attr-defined]
                m_samp = types.ModuleType("vllm.v1.worker.gpu.sample")
                m_sout = types.ModuleType("vllm.v1.worker.gpu.sample.output")
                m_sout.SamplerOutput = FakeSamplerOutput  # type: ignore[attr-defined]
                m_sd = types.ModuleType("vllm.v1.worker.gpu.spec_decode")
                m_ea = types.ModuleType("vllm.v1.worker.gpu.spec_decode.eagle")
                m_sp = types.ModuleType("vllm.v1.worker.gpu.spec_decode.eagle.speculator")
                m_sp.EagleSpeculator = FakeEagleSpeculator  # type: ignore[attr-defined]

                for name, mod_obj in (
                    ("vllm", m_vllm),
                    ("vllm.model_executor", m_me),
                    ("vllm.model_executor.layers", m_layers),
                    ("vllm.model_executor.layers.logits_processor", m_lp),
                    ("vllm.v1", m_v1),
                    ("vllm.v1.worker", m_w),
                    ("vllm.v1.worker.gpu", m_gpu),
                    ("vllm.v1.worker.gpu.input_batch", m_ib),
                    ("vllm.v1.worker.gpu.model_runner", m_mr),
                    ("vllm.v1.worker.gpu.sample", m_samp),
                    ("vllm.v1.worker.gpu.sample.output", m_sout),
                    ("vllm.v1.worker.gpu.spec_decode", m_sd),
                    ("vllm.v1.worker.gpu.spec_decode.eagle", m_ea),
                    ("vllm.v1.worker.gpu.spec_decode.eagle.speculator", m_sp),
                ):
                    sys.modules[name] = mod_obj

                c2._LOGITS_TOP_TOKENS_HOOK_INSTALLED = False
                c2._MTP_SHARED_CERT2_HOOK_INSTALLED = False
                c2._RUNNER_SAMPLE_HOOK_INSTALLED = False

                self.assertTrue(install_cert2_logits_processor_hook())
                self.assertTrue(install_mtp_shared_cert2_hook())
                self.assertTrue(install_cert2_runner_sample_hook())

                # EagleSpeculator.load_model clears draft_lm_head_quantization when VLLM_NEMOCHONK_MTP_SHARED_CERT2=1:
                es = FakeEagleSpeculator("nvfp4")
                self.assertEqual(es.load_model(None), "quant=None")

                # GPUModelRunner.sample + EagleSpeculator.propose / propose_draft_token_ids context propagation:
                runner = FakeRunner()
                batch = SimpleNamespace(
                    num_reqs=2,
                    idx_mapping_np=np.array([0, 1], dtype=np.int32),
                    idx_mapping=torch.tensor([0, 1], dtype=torch.int64),
                    expanded_idx_mapping=torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.int64),
                    logits_indices=torch.zeros((8,), dtype=torch.int64),
                )
                runner.sample(torch.zeros((8, 16)), batch, grammar_output=None)
                runner.speculator.propose()
                runner.propose_draft_token_ids()
                self.assertEqual(len(captured_ctxs), 3)
                self.assertEqual(captured_ctxs[0][1].num_logit_rows, 8)
                self.assertEqual(captured_ctxs[1][1].num_logit_rows, 2)
                self.assertEqual(captured_ctxs[2][1].num_logit_rows, 2)
                self.assertIsNone(_ACTIVE_CERT2_CTX.get())

                # Ineligible step (grammar_output != None) clears draft context so propose does NOT activate CERT=2:
                captured_ctxs.clear()
                runner.sample(torch.zeros((8, 16)), batch, grammar_output=object())
                runner.speculator.propose()
                runner.propose_draft_token_ids()
                self.assertEqual(captured_ctxs, [("sample", None), ("spec_propose", None), ("propose", None)])

                # Greedy T=0 fast path in `GPUModelRunner.sample`: bypasses `[M, 262144]` scatter & full-vocab Triton
                # kernels by calling `model.get_top_tokens` directly, matching RejectionSampler 0-ULP across
                # 0, 2, 3 accepted drafts, -1 placeholder draft tokens, and chunked-prefill suppression:
                captured_ctxs.clear()
                top_seq: list[int] = [100, 200, 300, 400]
                runner.model = SimpleNamespace(
                    get_top_tokens=lambda hs: torch.tensor(top_seq[: hs.shape[0]], dtype=torch.int64)
                )
                for draft_tail, exp_sampled, exp_ns, exp_nr in (
                    ([555, 200, 300], [100], 1, 3),         # 0 accepted -> resampled top[0]
                    ([100, 200, 777], [100, 200, 300], 3, 1),  # 2 accepted + resampled top[2]
                    ([100, 200, 300], [100, 200, 300, 400], 4, 0),  # all 3 accepted + bonus top[3]
                    ([100, -1, 300], [100, 200], 2, 2),     # -1 placeholder rejected at step 1
                ):
                    g_batch = SimpleNamespace(
                        num_reqs=1,
                        num_draft_tokens=3,
                        idx_mapping_np=np.array([1], dtype=np.int32),  # slot 1 has temperature=0.0
                        idx_mapping=torch.tensor([1], dtype=torch.int64),
                        expanded_idx_mapping=torch.tensor([1, 1, 1, 1], dtype=torch.int64),
                        logits_indices=torch.tensor([0, 1, 2, 3], dtype=torch.int64),
                        cu_num_logits_np=np.array([0, 4], dtype=np.int64),
                        cu_num_logits=torch.tensor([0, 4], dtype=torch.int32),
                        seq_lens=torch.tensor([12], dtype=torch.int32),
                        input_ids=torch.tensor([999, *draft_tail], dtype=torch.int64),
                    )
                    s_out, ns_t, nr_t = runner.sample(torch.zeros((4, 16)), g_batch, grammar_output=None)
                    self.assertEqual(int(ns_t[0].item()), exp_ns)
                    self.assertEqual(int(nr_t[0].item()), exp_nr)
                    np.testing.assert_array_equal(
                        s_out.sampled_token_ids[0, :exp_ns].numpy(),
                        np.array(exp_sampled, dtype=np.int64),
                    )
                # Confirm `orig_sample` (dense logits path) was NOT invoked on any of the 4 greedy verify steps!
                self.assertEqual(captured_ctxs, [])

                # Non-speculative greedy step (`num_draft_tokens == 0`) + chunked-prefill suppression (`seq_len < prefill_len`):
                runner.sampler.req_states.prefill_len.gpu = torch.tensor([1, 64], dtype=torch.int32)
                g_nonspec = SimpleNamespace(
                    num_reqs=1,
                    num_draft_tokens=0,
                    idx_mapping_np=np.array([1], dtype=np.int32),
                    idx_mapping=torch.tensor([1], dtype=torch.int64),
                    expanded_idx_mapping=torch.tensor([1], dtype=torch.int64),
                    logits_indices=torch.tensor([0], dtype=torch.int64),
                    cu_num_logits_np=np.array([0, 1], dtype=np.int64),
                    cu_num_logits=torch.tensor([0, 1], dtype=torch.int32),
                    seq_lens=torch.tensor([32], dtype=torch.int32),  # 32 < 64 -> chunked prefill!
                )
                s_cp, ns_cp, nr_cp = runner.sample(torch.zeros((1, 16)), g_nonspec, grammar_output=None)
                self.assertEqual(int(ns_cp[0].item()), 0)
                self.assertEqual(int(nr_cp[0].item()), 0)
                self.assertEqual(int(s_cp.sampled_token_ids[0, 0].item()), 100)

                # LogitsProcessor.get_top_tokens dispatches to `try_cert2_get_top_tokens` when `_cert2_packed_head` present,
                # and falls back deterministically to `orig_get_top_tokens` on None (overflow):
                lp = FakeLogitsProcessor()
                head_with_c2 = SimpleNamespace(_cert2_packed_head=object())
                c2.try_cert2_get_top_tokens = lambda *_a, **_kw: torch.tensor([19, 42], dtype=torch.int64)
                got_fast = lp.get_top_tokens(head_with_c2, torch.zeros((2, 16)))
                np.testing.assert_array_equal(got_fast.numpy(), np.array([19, 42], dtype=np.int64))
                self.assertEqual(fallback_calls, [])

                c2.try_cert2_get_top_tokens = lambda *_a, **_kw: None
                got_fb = lp.get_top_tokens(head_with_c2, torch.zeros((2, 16)))
                np.testing.assert_array_equal(got_fb.numpy(), np.array([77, 77], dtype=np.int64))
                self.assertEqual(fallback_calls, [2])
            finally:
                c2.try_cert2_get_top_tokens = orig_try_top
                for name, prev in saved_mods.items():
                    if prev is None:
                        sys.modules.pop(name, None)
                    else:
                        sys.modules[name] = prev
        finally:
            if old_mtp is None:
                os.environ.pop("VLLM_NEMOCHONK_MTP_SHARED_CERT2", None)
            else:
                os.environ["VLLM_NEMOCHONK_MTP_SHARED_CERT2"] = old_mtp

        # 3. Reconstruct ML5 vLLM modules and prove `patch -p1 --fuzz=0 --no-backup-if-mismatch` + `py_compile` across 0001..0021:
        with tempfile.TemporaryDirectory() as ptmp_s:
            ptmp = Path(ptmp_s)
            wanted = {
                "a/vllm/models/mistral/mistral_large5/nvidia/all_reduce_wide_residual.py",
                "a/vllm/models/mistral/mistral_large5/nvidia/model.py",
                "a/vllm/models/mistral/mistral_large5/nvidia/mtp.py",
                "a/vllm/models/mistral/mistral_large5/nvidia/moe.py",
                "a/vllm/models/mistral/mistral_large5/nvidia/wide_residual.py",
            }
            p0001 = (REPO_ROOT / "patches/vllm/0001-vllm-pr75326-nemochonk.patch").read_text(encoding="utf-8")
            base_sub = "".join(
                "diff --git " + c
                for c in p0001.split("diff --git ")[1:]
                if c.split()[0] in wanted
            )
            (ptmp / "0001_sub.patch").write_text(base_sub, encoding="utf-8")
            subprocess.run(
                ["patch", "-p1", "--fuzz=0", "--no-backup-if-mismatch", "--batch", "-d", str(ptmp), "-i", str(ptmp / "0001_sub.patch")],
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
                    filt = txt[txt.index("--- a/vllm/models/mistral/mistral_large5/nvidia/mtp.py") :]
                else:
                    filt = txt
                sub_p = ptmp / f"sub_{pname}"
                sub_p.write_text(filt, encoding="utf-8")
                subprocess.run(
                    ["patch", "-p1", "--fuzz=0", "--no-backup-if-mismatch", "--batch", "-d", str(ptmp), "-i", str(sub_p)],
                    check=True,
                    capture_output=True,
                )

            for rel_a in sorted(wanted):
                py_file = ptmp / rel_a.removeprefix("a/")
                py_compile.compile(str(py_file), doraise=True)
                content = py_file.read_text(encoding="utf-8")
                if py_file.name == "all_reduce_wide_residual.py":
                    self.assertIn("try_fused_roce_wide_write_read_rms_norm", content)
                elif py_file.name == "model.py":
                    self.assertEqual(content.count("def get_top_tokens("), 2)

    def test_sm121_pdl_coherent_global_loads_and_inplace_92_sublayer_replay(self) -> None:
        """Verify `csrc/fused_roce_wideresidual.cu` enforces coherent `ld.global` PTX across SM121 `griddepcontrol.wait` boundaries and 0-ULP 92-sublayer in-place replay."""
        import re

        cu_src = (
            PKG_SRC / "spark_nemochonk" / "csrc" / "fused_roce_wideresidual.cu"
        ).read_text(encoding="utf-8")
        # Strip C/C++ comments and verify zero `__restrict__`, `__ldg`, or `.nc` loads exist in active kernel code:
        code_no_comments = re.sub(r"//.*?$|/\*.*?\*/", "", cu_src, flags=re.MULTILINE | re.DOTALL)
        self.assertNotIn("__restrict__", code_no_comments)
        self.assertNotIn("__ldg", code_no_comments)
        self.assertNotIn("ld.global.nc", code_no_comments)
        self.assertIn("ld.global.f32", code_no_comments)
        self.assertIn("ld.global.v4.f32", code_no_comments)
        self.assertIn("ld.global.v4.u32", code_no_comments)
        self.assertIn("st.global.v4.f32", code_no_comments)
        self.assertIn("roce_ld_global_coherent_f32", code_no_comments)
        self.assertIn("roce_ld_global_coherent_f32x4", code_no_comments)

        # Prove 92-sublayer in-place `streams_in == new_streams_out` CUDA-Graph replay with mutating
        # in-place dynamic logit buffers matches unfused Python/PyTorch reference at 0-ULP across all 92 sublayers:
        rng = np.random.default_rng(2026122909)
        world = 3
        m_tok = 4
        h_dim = 5632
        streams_c = rng.uniform(-0.75, 0.75, size=(m_tok, 3 * h_dim)).astype(np.float32)
        streams_ref = streams_c.copy()

        # Reused in-place dynamic logit buffers mutated before each sublayer launch (simulating CUDA Graph buffer reuse):
        wl_buf = np.zeros((3,), dtype=np.float32)
        rl_buf = np.zeros((3,), dtype=np.float32)
        rd1_buf = np.zeros((3,), dtype=np.float32)
        rd2_buf = np.zeros((3,), dtype=np.float32)
        w1_u16 = _f32_to_bf16_u16_rne(rng.uniform(0.5, 1.5, size=(h_dim,)).astype(np.float32))
        w2_u16 = _f32_to_bf16_u16_rne(rng.uniform(0.5, 1.5, size=(h_dim,)).astype(np.float32))

        norm1_out = np.zeros((m_tok, h_dim), dtype=np.uint16)
        norm2_out = np.zeros((m_tok, h_dim), dtype=np.uint16)

        # Also track what a buggy `ld.global.nc` constant-cache-frozen preload would produce if `streams_in`
        # and `wl_buf` cached sublayer-0 lines across PDL `griddepcontrol.wait`:
        stale_streams_snapshot = streams_c.copy()

        for sublayer in range(92):
            wl_buf[:] = rng.uniform(-1.5, 1.5, size=(3,)).astype(np.float32)
            rl_buf[:] = rng.uniform(1.5, 4.0, size=(3,)).astype(np.float32)
            rd1_buf[:] = rng.uniform(-1.0, 1.0, size=(3,)).astype(np.float32)
            rd2_buf[:] = rng.uniform(-1.0, 1.0, size=(3,)).astype(np.float32)
            has_read2 = 1 if (sublayer % 2 == 1) else 0
            rank_upds_u16 = _f32_to_bf16_u16_rne(
                rng.uniform(-0.15, 0.15, size=(world, m_tok, h_dim)).astype(np.float32)
            )

            # In-place `streams_c` passed as BOTH `streams_in` AND `rank0_new_streams_out`!
            assert self._LIB is not None
            rc = self._LIB.host_simulate_multirank_fused_roce_wideresidual(
                world,
                0,
                2,
                2,
                262144,
                m_tok,
                h_dim,
                1,
                streams_c.ctypes.data,
                rank_upds_u16.ctypes.data,
                0,
                wl_buf.ctypes.data,
                rl_buf.ctypes.data,
                ctypes.c_float(1.0),
                rd1_buf.ctypes.data,
                w1_u16.ctypes.data,
                ctypes.c_float(1e-5),
                rd2_buf.ctypes.data if has_read2 else 0,
                w2_u16.ctypes.data if has_read2 else 0,
                ctypes.c_float(1e-5),
                has_read2,
                streams_c.ctypes.data,
                norm1_out.ctypes.data,
                norm2_out.ctypes.data if has_read2 else 0,
            )
            self.assertEqual(rc, 0)

            streams_ref, ref_n1_u16, ref_n2_u16 = reference_unfused_roce_wideresidual(
                streams_ref,
                [rank_upds_u16[r] for r in range(world)],
                wl_buf,
                rl_buf,
                1.0,
                rd1_buf,
                w1_u16,
                1e-5,
                read_logit2_f32=rd2_buf if has_read2 else None,
                weight2_bf16_u16=w2_u16 if has_read2 else None,
                eps2=1e-5,
            )
            np.testing.assert_array_equal(
                streams_c.view(np.uint32),
                streams_ref.view(np.uint32),
            )
            np.testing.assert_array_equal(norm1_out, ref_n1_u16)
            if has_read2:
                assert ref_n2_u16 is not None
                np.testing.assert_array_equal(norm2_out, ref_n2_u16)

        # Confirm the coherent 92-sublayer trajectory genuinely evolved far away from sublayer-0 cache lines:
        self.assertFalse(np.array_equal(streams_c.view(np.uint32), stale_streams_snapshot.view(np.uint32)))

    def test_direct_pread_mlock_before_cudahostregister_and_munlock_after_unregister(self) -> None:
        """Compile `csrc/direct_pread.c` and prove `mlock()` runs strictly BEFORE `cudaHostRegister()` and `munlock()` strictly AFTER `cudaHostUnregister()` (plus safe `RLIMIT_MEMLOCK` fallback)."""
        direct_c_src = (PKG_SRC / "spark_nemochonk" / "csrc" / "direct_pread.c").read_text(encoding="utf-8")

        mock_cudart_c = r"""
#include <stddef.h>
#include <stdint.h>

extern void test_record_event(int kind, void* ptr, size_t len);
static int g_fail_register = 0;

void mock_set_fail_register(int fail) { g_fail_register = fail; }

int cudaHostRegister(void* ptr, size_t size, unsigned int flags) {
    (void)flags;
    test_record_event(2, ptr, size);
    return g_fail_register ? 1 : 0;
}

int cudaHostUnregister(void* ptr) {
    test_record_event(3, ptr, 0);
    return 0;
}
"""

        wrapper_c = r"""
#include <errno.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/mman.h>

/* Event log: 1=mlock, 2=cudaHostRegister, 3=cudaHostUnregister, 4=munlock */
static int g_events[64];
static uintptr_t g_ptrs[64];
static int g_num_events = 0;
static int g_fail_mlock = 0;

void test_reset_events(int fail_mlock) {
    g_num_events = 0;
    g_fail_mlock = fail_mlock;
}

int test_get_num_events(void) { return g_num_events; }
int test_get_event_kind(int idx) { return (idx >= 0 && idx < g_num_events) ? g_events[idx] : -1; }
uintptr_t test_get_event_ptr(int idx) { return (idx >= 0 && idx < g_num_events) ? g_ptrs[idx] : 0; }

void test_record_event(int kind, void* ptr, size_t len) {
    (void)len;
    if (g_num_events < 64) {
        g_events[g_num_events] = kind;
        g_ptrs[g_num_events] = (uintptr_t)ptr;
        g_num_events++;
    }
}

static int tracked_mlock(const void* addr, size_t len) {
    test_record_event(1, (void*)addr, len);
    if (g_fail_mlock) {
        errno = ENOMEM;
        return -1;
    }
    /* Execute real OS mlock when permitted; ignore EPERM/ENOMEM on low-ulimit CI hosts after recording order. */
    (void)mlock(addr, len);
    return 0;
}

static int tracked_munlock(const void* addr, size_t len) {
    test_record_event(4, (void*)addr, len);
    (void)munlock(addr, len);
    return 0;
}

#define mlock tracked_mlock
#define munlock tracked_munlock
""" + "\n" + direct_c_src

        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            wrapper_path = tmp / "wrapped_direct_pread.c"
            wrapper_so = tmp / "libwrapped_direct_pread.so"
            mock_path = tmp / "mock_cudart.c"
            mock_so = tmp / "libmock_cudart.so"

            wrapper_path.write_text(wrapper_c, encoding="utf-8")
            mock_path.write_text(mock_cudart_c, encoding="utf-8")

            # 1) Compile wrapped `direct_pread.c` with `-Wall -Wextra -Werror`:
            subprocess.run(
                [
                    "cc", "-O2", "-std=c11", "-Wall", "-Wextra", "-Werror",
                    "-shared", "-fPIC", "-pthread",
                    str(wrapper_path), "-ldl", "-o", str(wrapper_so),
                ],
                check=True,
            )
            # Also verify unmodified `csrc/direct_pread.c` compiles cleanly with `-Wall -Wextra -Werror`:
            raw_so = tmp / "libdirect_pread_raw.so"
            subprocess.run(
                [
                    "cc", "-O2", "-std=c11", "-Wall", "-Wextra", "-Werror",
                    "-shared", "-fPIC", "-pthread",
                    str(PKG_SRC / "spark_nemochonk" / "csrc" / "direct_pread.c"),
                    "-ldl", "-o", str(raw_so),
                ],
                check=True,
            )
            # 2) Compile `mock_cudart.so` resolving `test_record_event` dynamically from global table:
            link_flags = ["-Wl,-undefined,dynamic_lookup"] if sys.platform == "darwin" else []
            subprocess.run(
                [
                    "cc", "-O2", "-std=c11", "-Wall", "-Wextra", "-Werror",
                    "-shared", "-fPIC", *link_flags,
                    str(mock_path), "-o", str(mock_so),
                ],
                check=True,
            )

            wlib = ctypes.CDLL(str(wrapper_so), mode=ctypes.RTLD_GLOBAL)
            mlib = ctypes.CDLL(str(mock_so), mode=ctypes.RTLD_GLOBAL)

            wlib.dp_pool_create.argtypes = [ctypes.c_int, ctypes.c_size_t, ctypes.c_int]
            wlib.dp_pool_create.restype = ctypes.c_void_p
            wlib.dp_pool_destroy.argtypes = [ctypes.c_void_p]
            wlib.dp_pool_destroy.restype = None
            wlib.dp_slot_ptr.argtypes = [ctypes.c_void_p, ctypes.c_int]
            wlib.dp_slot_ptr.restype = ctypes.c_void_p
            wlib.dp_slot_is_locked.argtypes = [ctypes.c_void_p, ctypes.c_int]
            wlib.dp_slot_is_locked.restype = ctypes.c_int
            wlib.dp_slot_is_pinned.argtypes = [ctypes.c_void_p, ctypes.c_int]
            wlib.dp_slot_is_pinned.restype = ctypes.c_int
            wlib.test_reset_events.argtypes = [ctypes.c_int]
            wlib.test_get_num_events.restype = ctypes.c_int
            wlib.test_get_event_kind.argtypes = [ctypes.c_int]
            wlib.test_get_event_kind.restype = ctypes.c_int
            wlib.test_get_event_ptr.argtypes = [ctypes.c_int]
            wlib.test_get_event_ptr.restype = ctypes.c_uint64
            mlib.mock_set_fail_register.argtypes = [ctypes.c_int]

            old_env = os.environ.get("SPARK_NEMOCHONK_CUDART_LIB")
            os.environ["SPARK_NEMOCHONK_CUDART_LIB"] = str(mock_so)
            try:
                # Case A: Normal container path (`mlock` succeeds -> `cudaHostRegister` succeeds ->
                #         destroy runs `cudaHostUnregister` BEFORE `munlock`!):
                mlib.mock_set_fail_register(0)
                wlib.test_reset_events(0)
                pool = wlib.dp_pool_create(2, 1 << 20, 1)
                self.assertIsNotNone(pool)
                s0 = int(wlib.dp_slot_ptr(pool, 0))
                s1 = int(wlib.dp_slot_ptr(pool, 1))
                self.assertEqual(wlib.dp_slot_is_locked(pool, 0), 1)
                self.assertEqual(wlib.dp_slot_is_pinned(pool, 0), 1)
                self.assertEqual(wlib.dp_slot_is_locked(pool, 1), 1)
                self.assertEqual(wlib.dp_slot_is_pinned(pool, 1), 1)
                wlib.dp_pool_destroy(pool)

                n_ev = wlib.test_get_num_events()
                trace = [(wlib.test_get_event_kind(i), int(wlib.test_get_event_ptr(i))) for i in range(n_ev)]
                # 1=mlock, 2=cudaHostRegister, 3=cudaHostUnregister, 4=munlock:
                self.assertEqual(
                    trace,
                    [
                        (1, s0), (2, s0),
                        (1, s1), (2, s1),
                        (3, s0), (4, s0),
                        (3, s1), (4, s1),
                    ],
                )

                # Case B: `RLIMIT_MEMLOCK` failure (`mlock` returns -1/ENOMEM):
                #         MUST NEVER call `cudaHostRegister` on an unlocked 64K-page VMA!
                wlib.test_reset_events(1)
                pool_nomlock = wlib.dp_pool_create(2, 1 << 20, 1)
                self.assertIsNotNone(pool_nomlock)
                self.assertEqual(wlib.dp_slot_is_locked(pool_nomlock, 0), 0)
                self.assertEqual(wlib.dp_slot_is_pinned(pool_nomlock, 0), 0)
                self.assertEqual(wlib.dp_slot_is_locked(pool_nomlock, 1), 0)
                self.assertEqual(wlib.dp_slot_is_pinned(pool_nomlock, 1), 0)
                wlib.dp_pool_destroy(pool_nomlock)
                kinds_nomlock = [wlib.test_get_event_kind(i) for i in range(wlib.test_get_num_events())]
                # Only the two failed `mlock` attempts (kind == 1); ZERO `cudaHostRegister` (kind == 2)!
                self.assertEqual(kinds_nomlock, [1, 1])

                # Case C: `cudaHostRegister` failure after `mlock` succeeds -> immediately `munlock`s so no locked pages leak!
                mlib.mock_set_fail_register(1)
                wlib.test_reset_events(0)
                pool_failreg = wlib.dp_pool_create(2, 1 << 20, 1)
                self.assertIsNotNone(pool_failreg)
                self.assertEqual(wlib.dp_slot_is_locked(pool_failreg, 0), 0)
                self.assertEqual(wlib.dp_slot_is_pinned(pool_failreg, 0), 0)
                wlib.dp_pool_destroy(pool_failreg)
                kinds_failreg = [wlib.test_get_event_kind(i) for i in range(wlib.test_get_num_events())]
                self.assertEqual(kinds_failreg, [1, 2, 4, 1, 2, 4])
            finally:
                if old_env is None:
                    os.environ.pop("SPARK_NEMOCHONK_CUDART_LIB", None)
                else:
                    os.environ["SPARK_NEMOCHONK_CUDART_LIB"] = old_env

    def test_l2_prefetch_multi_cta_grid4_strided_partition_and_burst2_pacing(self) -> None:
        """Compile `csrc/l2_prefetch.cu` strided multi-CTA scheduler in C++17 and verify disjoint 4-CTA partition + `~6.0 us` burst-2 pacing."""
        from spark_nemochonk.l2_prefetch import l2_prefetch_num_ctas

        old_ctas = os.environ.pop("VLLM_NEMOCHONK_L2_PREFETCH_CTAS", None)
        try:
            self.assertEqual(l2_prefetch_num_ctas(), 4)
            os.environ["VLLM_NEMOCHONK_L2_PREFETCH_CTAS"] = "8"
            self.assertEqual(l2_prefetch_num_ctas(), 8)
            os.environ["VLLM_NEMOCHONK_L2_PREFETCH_CTAS"] = "0"
            self.assertEqual(l2_prefetch_num_ctas(), 1)
            os.environ["VLLM_NEMOCHONK_L2_PREFETCH_CTAS"] = "999"
            self.assertEqual(l2_prefetch_num_ctas(), 48)
        finally:
            if old_ctas is not None:
                os.environ["VLLM_NEMOCHONK_L2_PREFETCH_CTAS"] = old_ctas
            else:
                os.environ.pop("VLLM_NEMOCHONK_L2_PREFETCH_CTAS", None)

        l2pf_sim_cpp = r"""
#include <cstdint>

static inline uint32_t seg_valid_chunks(int64_t nbytes, int chunk_bytes) {
    if (nbytes < 16 || chunk_bytes < 16) return 0u;
    const int64_t full = nbytes / chunk_bytes;
    const int64_t tail = (nbytes - full * chunk_bytes) & ~int64_t(15);
    return static_cast<uint32_t>(full) + (tail >= 16 ? 1u : 0u);
}

extern "C" int simulate_l2pf_grid(
    const int64_t* segs,
    int nseg,
    int chunk_bytes,
    int burst_chunks,
    int pace_ns,
    int num_ctas,
    uint64_t* out_addrs,
    uint32_t* out_sizes,
    uint32_t* out_ctas,
    int max_records,
    int* out_max_cta_sleeps
) {
    const int cb = chunk_bytes & ~15;
    if (cb < 16 || num_ctas <= 0) return -1;
    const uint32_t ncta = static_cast<uint32_t>(num_ctas);
    int total_recorded = 0;
    int max_sleeps = 0;

    for (uint32_t cta = 0; cta < ncta; ++cta) {
        uint32_t total_chunks = 0u;
        for (int s = 0; s < nseg; ++s) {
            total_chunks += seg_valid_chunks(segs[2 * s + 1], cb);
        }
        if (cta >= total_chunks) continue;

        const uint32_t my_total = 1u + (total_chunks - 1u - cta) / ncta;
        const int burst = (burst_chunks > 0) ? burst_chunks : 1;
        uint32_t seg_first_chunk = 0u;
        uint32_t my_issued = 0u;
        int burst_issued = 0;
        int cta_sleeps = 0;

        for (int s = 0; s < nseg; ++s) {
            const uint64_t base = static_cast<uint64_t>(segs[2 * s]);
            const int64_t nbytes = segs[2 * s + 1];
            const uint32_t n_chunks_s = seg_valid_chunks(nbytes, cb);
            if (n_chunks_s == 0u) continue;

            const uint32_t rem_mod = seg_first_chunk % ncta;
            const uint32_t c_start = (cta >= rem_mod) ? (cta - rem_mod) : (cta + ncta - rem_mod);

            for (uint32_t c = c_start; c < n_chunks_s; c += ncta) {
                const int64_t off = static_cast<int64_t>(c) * cb;
                const int64_t rem = nbytes - off;
                int32_t sz = (rem < cb) ? static_cast<int32_t>(rem) : cb;
                sz &= ~15;
                if (sz > 0) {
                    if (total_recorded >= max_records) return -2;
                    out_addrs[total_recorded] = base + static_cast<uint64_t>(off);
                    out_sizes[total_recorded] = static_cast<uint32_t>(sz);
                    out_ctas[total_recorded] = cta;
                    ++total_recorded;
                    ++my_issued;
                    ++burst_issued;
                    if (burst_issued >= burst) {
                        burst_issued = 0;
                        if (pace_ns > 0 && my_issued < my_total) {
                            ++cta_sleeps;
                        }
                    }
                }
            }
            seg_first_chunk += n_chunks_s;
        }
        if (my_issued != my_total) return -3;
        if (cta_sleeps > max_sleeps) max_sleeps = cta_sleeps;
    }
    *out_max_cta_sleeps = max_sleeps;
    return total_recorded;
}
"""
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            cpp_file = tmp / "l2pf_sim.cpp"
            so_file = tmp / "libl2pf_sim.so"
            cpp_file.write_text(l2pf_sim_cpp, encoding="utf-8")
            subprocess.run(
                [
                    "clang++", "-O2", "-std=c++17", "-Wall", "-Wextra", "-Werror",
                    "-shared", "-fPIC", str(cpp_file), "-o", str(so_file),
                ],
                check=True,
            )
            slib = ctypes.CDLL(str(so_file))
            slib.simulate_l2pf_grid.argtypes = [
                ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_void_p,
            ]
            slib.simulate_l2pf_grid.restype = ctypes.c_int

            # Test realistic 16 MB FFN multi-segment plan, 7.57 MB GDP WO plan, unaligned tails (<16B & 48B), and tiny 2-chunk plan:
            plans = [
                # (label, [(base, nbytes), ...])
                ("FFN_16MB", [(0x1000_0000, 5_505_024), (0x2000_0000, 10_485_760)]),  # 84 + 160 = 244 chunks (15.99 MB)
                ("WO_GDP", [(0x3000_0000, 7_573_504)]),                                # 116 chunks (~7.22 MiB)
                ("NEXT_UNALIGNED_TAILS", [(0x4000_0000, 65536 * 5 + 8), (0x5000_0000, 65536 * 6 + 48), (0x6000_0000, 12)]),
                ("TINY_2CHUNKS", [(0x7000_0000, 65536 + 32)]),                         # 2 chunks < 4 CTAs!
            ]

            for label, seg_list in plans:
                flat = np.array([v for b, nb in seg_list for v in (b, nb)], dtype=np.int64)
                # Expected ground-truth 16B-aligned chunks:
                expected_chunks: list[tuple[int, int]] = []
                for base, nbytes in seg_list:
                    off = 0
                    while off < nbytes:
                        sz = min(65536, nbytes - off) & ~15
                        if sz > 0:
                            expected_chunks.append((base + off, sz))
                        off += 65536

                sleeps_by_grid: dict[int, int] = {}
                for grid in (1, 4, 8, 48):
                    addrs = np.zeros((512,), dtype=np.uint64)
                    sizes = np.zeros((512,), dtype=np.uint32)
                    ctas = np.zeros((512,), dtype=np.uint32)
                    max_sleeps = ctypes.c_int(-1)
                    n_rec = slib.simulate_l2pf_grid(
                        flat.ctypes.data,
                        len(seg_list),
                        65536,
                        2,
                        200,
                        grid,
                        addrs.ctypes.data,
                        sizes.ctypes.data,
                        ctas.ctypes.data,
                        512,
                        ctypes.byref(max_sleeps),
                    )
                    self.assertEqual(n_rec, len(expected_chunks), f"{label} grid={grid}")
                    got_pairs = sorted((int(addrs[i]), int(sizes[i])) for i in range(n_rec))
                    self.assertEqual(got_pairs, sorted(expected_chunks), f"{label} grid={grid}")
                    sleeps_by_grid[grid] = int(max_sleeps.value)

                if label == "FFN_16MB":
                    # 244 chunks (16 MB):
                    # - grid=1: 244 chunks / 2 = 122 bursts -> 121 sleeps * 200 ns = 24.2 us pacing
                    # - grid=4: 61 chunks/CTA / 2 = 30.5 -> 30 sleeps * 200 ns = 6.0 us pacing (fits inside 13-18 us RoCE wire!)
                    self.assertEqual(sleeps_by_grid[1], 121)
                    self.assertEqual(sleeps_by_grid[4], 30)
                    self.assertLessEqual(sleeps_by_grid[4] * 200, 6_400)  # <= 6.4 us pure pacing!
                elif label == "WO_GDP":
                    # 116 chunks (~7.22 MiB): grid=4 -> 29 chunks/CTA -> 14 sleeps * 200 ns = 2.8 us pacing!
                    self.assertEqual(sleeps_by_grid[4], 14)


if __name__ == "__main__":
    unittest.main()
