# SPDX-License-Identifier: Apache-2.0
"""Offline M3 `0-ULP` C++17 & Python proof suite for `candidate-6`:
AoT SM121 DSA Lightning Indexer (`KPool` Multi-Row + `BlockMax-32`) &
Fixed-`(64, 2)` Segment-Tree Batch-Invariant Sparse MQA.

Attribution:
- Tests the exact SM121 device algorithms adapted from Christopher Owen's
  `christopherowen/spark-ds41f` (`tilelang/indexer.py`,
  `2026-11-21-decode-indexer-multirow-kpool`,
  `2026-11-21-indexer-blockmax-pruning` @ `408d19a23`, `tilelang/sparse_mla.py` @
  `408d19a23`, and `one-attention-kernel` @ `5a37dc20f` / `9cc6b88bb`) for
  Mistral 5 Flash (`NemoChonk-Flash-422B-A24B-Preview`).

Proves offline on M3 via `clang++ -O2 -std=c++17 -ffp-contract=off -Wall -Wextra -Werror`
compiling `csrc/sm121_dsa_common.cuh` directly:
1. 100% `0-ULP` OCP `float8_e4m3fn -> float32`, IEEE-754 RNE `float32 -> bfloat16`, and
   order-preserving `uint32` score key bijection (`-0.0f == +0.0f` canonicalized).
2. 100% `0-ULP` top-`2048` index set, ascending position order, & lowest-index tie-break
   equivalence between `BlockMax-32` two-stage pruning + multi-row `KPool` scoring
   (`row_group in {1, 3, 4}`) and brute-force dense scoring across
   `seq_len in {0, 1, 31, 32, 33, 2048, 4096, 32768, 32769, 33000, 131072}`, causal masks,
   multi-request ragged `!same_k` boundaries, prefill `cu_seq_lens` binary-search chunks,
   `use_mx_scale in {0, 1}`, and adversarial exact float ties (including 131,072-way ties),
   plus exact `3x / 4x` `KPool` page-load reduction on MTP verify steps.
3. Strict `0-ULP` Sparse MQA batch invariance: `M = 1` multi-CTA 16-split `decode` vs
   `M = 3`, `M = 16`, `M = 48` 1-CTA `extend` produce 100% identical `uint16` BF16 bits
   (and `float32` `lse` / `max_logits` bits) across `TP = 3` (`11` Q heads, including
   `10` valid + `1` zero-padded head), `TP = 4` (`8` Q heads), and `TP = 1` (`32` Q heads)
   for both `fp8_ds_mla` (`528`-byte rows) and `bfloat16` (`512`-element rows).
4. Runtime overlay hook wiring (`spark_nemochonk/sm121_dsa.py`), env toggles
   (`VLLM_NEMOCHONK_SM121_INDEXER`, `VLLM_NEMOCHONK_SM121_SPARSE_MQA`), automatic Triton /
   `SparseAttnIndexer` fallbacks, `plugin.py` registration, and `Dockerfile` AoT build.
"""

from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
PKG_SRC = REPO_ROOT / "packages" / "spark_nemochonk"
CSRC_DIR = PKG_SRC / "spark_nemochonk" / "csrc"
if str(PKG_SRC) not in sys.path:
    sys.path.insert(0, str(PKG_SRC))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from spark_nemochonk import sm121_dsa  # noqa: E402
from spark_nemochonk.sm121_dsa import (  # noqa: E402
    FP8_MQA_ROW_BYTES,
    INDEXER_FP8_ROW_BYTES,
    INDEXER_HEAD_DIM,
    MQA_HEAD_DIM,
    _make_sparse_attn_indexer_op_wrapper,
    _make_sparse_mqa_wrapper,
    _restore_sm121_dsa_lib_for_testing,
    _set_sm121_dsa_lib_for_testing,
    install_sm121_dsa_hooks,
    is_sm121_indexer_enabled,
    is_sm121_sparse_mqa_enabled,
    reference_bf16_u16_to_f32,
    reference_f32_to_bf16_u16_rne,
    reference_fp8_e4m3fn_lut_f32,
    try_sm121_dsa_indexer_from_metadata,
    try_sm121_sparse_mqa_fwd,
)


_CAND6_HOST_HARNESS_CPP = r"""
#include "sm121_dsa_common.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <vector>

namespace {

using namespace spark_nemochonk_dsa;

// Exact 32-lane balanced binary summation tree matching `sm121_warp_tree_sum_f32` (`__shfl_down_sync` 16, 8, 4, 2, 1):
static inline float host_warp_tree_sum32(const float lane_vals[32]) {
    float v[32];
    for (int l = 0; l < 32; ++l) v[l] = lane_vals[l];
    for (int off = 16; off > 0; off >>= 1) {
        for (int l = 0; l < off; ++l) {
            v[l] = dsa_fadd_rn(v[l], v[l + off]);
        }
    }
    return v[0];
}

// Exact 512-thread CTA 4-pass 8-bit `uint32_t` radix threshold + lowest-index tie-break compaction
// mirroring `exact_radix_topk_compact` in `csrc/sm121_dsa_indexer.cu` thread-for-thread!
template <typename KeyFn, typename MapIdxFn>
static int host_cta512_exact_radix_topk_compact(
    int n_items,
    int topk,
    KeyFn load_key,
    MapIdxFn map_idx,
    int32_t* out_indices,
    bool pad_trailing_neg1
) {
    if (n_items <= 0) {
        if (pad_trailing_neg1) {
            for (int i = 0; i < topk; ++i) out_indices[i] = -1;
        }
        return 0;
    }

    uint32_t thr = kDsaOrdNegInf + 1u;
    uint32_t need_eq = 0u;
    uint32_t want_prefix = 0u;
    uint32_t cur_above = 0u;

    for (int pass = 0; pass < 4; ++pass) {
        uint32_t hist[257] = {};
        const int shift = 24 - 8 * pass;

        for (int tx = 0; tx < kIndexerTopKThreads; ++tx) {
            for (int i = tx; i < n_items; i += kIndexerTopKThreads) {
                const uint32_t key = load_key(i);
                if (key > kDsaOrdNegInf) {
                    if (pass == 0 || (key >> (shift + 8)) == want_prefix) {
                        const uint32_t digit = (key >> shift) & 0xFFu;
                        ++hist[digit];
                    }
                }
            }
        }

        // Reverse suffix scan: `hist[b] = sum_{d = b}^{255} count[d]`, `hist[256] = 0`:
        uint32_t running = 0u;
        for (int b = 255; b >= 0; --b) {
            running += hist[b];
            hist[b] = running;
        }
        hist[256] = 0u;

        if (pass == 0 && hist[0] <= static_cast<uint32_t>(topk)) {
            thr = kDsaOrdNegInf + 1u;
            need_eq = hist[0];
            break;
        }

        uint32_t chosen_digit = 0u;
        for (int b = 0; b < 256; ++b) {
            const uint32_t ge_b = cur_above + hist[b];
            const uint32_t gt_b = cur_above + hist[b + 1];
            if (ge_b >= static_cast<uint32_t>(topk) && gt_b < static_cast<uint32_t>(topk)) {
                chosen_digit = static_cast<uint32_t>(b);
            }
        }
        cur_above += hist[chosen_digit + 1];
        want_prefix = (want_prefix << 8) | chosen_digit;
        if (pass == 3) {
            thr = want_prefix;
            need_eq = static_cast<uint32_t>(topk) - cur_above;
        }
    }

    // Contiguous-slice 512-thread ordered compaction (`own = ceil_div(n_items, 512)`):
    const int own = (n_items + kIndexerTopKThreads - 1) / kIndexerTopKThreads;
    uint32_t t_gt[kIndexerTopKThreads] = {};
    uint32_t t_eq[kIndexerTopKThreads] = {};

    for (int tx = 0; tx < kIndexerTopKThreads; ++tx) {
        const int i_start = tx * own;
        const int i_end = std::min(i_start + own, n_items);
        for (int i = i_start; i < i_end; ++i) {
            const uint32_t key = load_key(i);
            if (key > thr) {
                ++t_gt[tx];
            } else if (key == thr) {
                ++t_eq[tx];
            }
        }
    }

    int sel_eq_arr[kIndexerTopKThreads] = {};
    int eq_prefix = 0;
    for (int tx = 0; tx < kIndexerTopKThreads; ++tx) {
        int sel = static_cast<int>(need_eq) - eq_prefix;
        if (sel < 0) sel = 0;
        if (sel > static_cast<int>(t_eq[tx])) sel = static_cast<int>(t_eq[tx]);
        sel_eq_arr[tx] = sel;
        eq_prefix += static_cast<int>(t_eq[tx]);
    }

    int out_pos_arr[kIndexerTopKThreads] = {};
    int out_prefix = 0;
    for (int tx = 0; tx < kIndexerTopKThreads; ++tx) {
        out_pos_arr[tx] = out_prefix;
        out_prefix += static_cast<int>(t_gt[tx]) + sel_eq_arr[tx];
    }
    const int total_written = out_prefix;

    for (int tx = 0; tx < kIndexerTopKThreads; ++tx) {
        const int my_keep = static_cast<int>(t_gt[tx]) + sel_eq_arr[tx];
        if (my_keep <= 0) continue;
        const int i_start = tx * own;
        const int i_end = std::min(i_start + own, n_items);
        int taken_eq = 0;
        int out_pos = out_pos_arr[tx];
        for (int i = i_start; i < i_end; ++i) {
            const uint32_t key = load_key(i);
            if (key > thr || (key == thr && taken_eq < sel_eq_arr[tx])) {
                if (key == thr) ++taken_eq;
                out_indices[out_pos++] = map_idx(i);
            }
        }
    }

    if (pad_trailing_neg1) {
        for (int i = total_written; i < topk; ++i) {
            out_indices[i] = -1;
        }
    }
    return total_written;
}

template <int R>
static void host_run_kpool_score_subbatch(
    const uint8_t* q_fp8,
    int64_t q_stride_row,
    int64_t q_stride_head,
    const float* weights,
    int64_t w_stride_row,
    const uint8_t* k_cache,
    int num_pages,
    int page_size,
    int64_t page_stride_bytes,
    int use_mx_scale,
    const int32_t* block_table,
    int bt_rows,
    int64_t bt_stride,
    int table_width,
    const int32_t* seq_lens,
    const int32_t* row_to_batch,
    int batch_group_div,
    const int32_t* cu_seq_lens,
    int num_reqs,
    const int32_t* cu_seqlen_ks,
    const int32_t* cu_seqlen_ke,
    float* scores_out,
    int64_t score_stride,
    uint32_t* bmax_out,
    int64_t bmax_stride,
    int m_offset,
    int m_rows,
    int total_m,
    int h_q,
    int max_width,
    int num_k_ctas,
    int64_t& io_kpool_sb_loads
) {
    const int row_blocks = (m_rows + R - 1) / R;
    const int total_blocks = num_k_ctas * row_blocks;

    for (int by = 0; by < row_blocks; ++by) {
        for (int bx = 0; bx < num_k_ctas; ++bx) {
            const int linear_block = by * num_k_ctas + bx;
            if (linear_block >= total_blocks) continue;
            const int cta = linear_block / row_blocks;
            const int rb = linear_block % row_blocks;
            const int local_row0 = rb * R;
            const int global_row0 = m_offset + local_row0;

            int batch_rows[R];
            int exts[R];
            int max_ext = 0;
            for (int r = 0; r < R; ++r) {
                const int grow = global_row0 + r;
                if (local_row0 + r < m_rows && grow < total_m) {
                    dsa_resolve_row_meta(
                        grow, seq_lens, row_to_batch, batch_group_div,
                        cu_seq_lens, num_reqs, cu_seqlen_ks, cu_seqlen_ke,
                        max_width, batch_rows[r], exts[r]
                    );
                    if (exts[r] > max_ext) max_ext = exts[r];
                } else {
                    batch_rows[r] = 0;
                    exts[r] = 0;
                }
            }

            const int active_num_sb = (max_ext + kIndexerSuperblock - 1) / kIndexerSuperblock;
            if (max_ext <= 0 || cta >= active_num_sb) continue;

            // Simulated SMEM buffers matching `sm121_indexer_score_kpool_kernel`:
            float q_smem[R][kIndexerHeadTile][kIndexerHeadDim] = {};
            float w_smem[R][kIndexerHeadTile] = {};
            uint8_t k_smem[kIndexerSuperblock][kIndexerHeadDim] = {};
            uint32_t kscale_smem[kIndexerSuperblock] = {};

            auto load_q_tile = [&](int h_base) {
                for (int r = 0; r < R; ++r) {
                    const int grow = global_row0 + r;
                    for (int h = 0; h < kIndexerHeadTile; ++h) {
                        const bool ok = (local_row0 + r < m_rows && grow < total_m && (h_base + h) < h_q);
                        w_smem[r][h] = ok ? weights[static_cast<int64_t>(grow) * w_stride_row + (h_base + h)] : 0.0f;
                        for (int d = 0; d < kIndexerHeadDim; ++d) {
                            q_smem[r][h][d] = ok
                                ? dsa_fp8_e4m3fn_to_f32(q_fp8[static_cast<int64_t>(grow) * q_stride_row + static_cast<int64_t>(h_base + h) * q_stride_head + d])
                                : 0.0f;
                        }
                    }
                }
            };
            if (h_q <= kIndexerHeadTile) load_q_tile(0);

            auto load_kpool_sb = [&](int phys_page, int page_off0) {
                if (phys_page >= 0 && phys_page < num_pages) {
                    ++io_kpool_sb_loads;
                    const uint8_t* pbase = k_cache + static_cast<int64_t>(phys_page) * page_stride_bytes;
                    for (int kl = 0; kl < kIndexerSuperblock; ++kl) {
                        std::memcpy(k_smem[kl], pbase + static_cast<int64_t>(page_off0 + kl) * kIndexerHeadDim, kIndexerHeadDim);
                        std::memcpy(
                            &kscale_smem[kl],
                            pbase + static_cast<int64_t>(page_size) * kIndexerHeadDim + static_cast<int64_t>(page_off0 + kl) * 4,
                            sizeof(uint32_t)
                        );
                    }
                } else {
                    std::memset(k_smem, 0, sizeof(k_smem));
                    std::memset(kscale_smem, 0, sizeof(kscale_smem));
                }
            };

            for (int sb = cta; sb < active_num_sb; sb += num_k_ctas) {
                const int p0 = sb * kIndexerSuperblock;
                const int lpage = p0 / page_size;
                int shared_pg = -1;
                bool same_k = true;
                for (int r = 0; r < R; ++r) {
                    if (p0 < exts[r]) {
                        const int brow = batch_rows[r];
                        if (brow < 0 || brow >= bt_rows || lpage < 0 || lpage >= table_width) {
                            same_k = false;
                            break;
                        }
                        const int pg = block_table[static_cast<int64_t>(brow) * bt_stride + lpage];
                        if (pg < 0 || pg >= num_pages) {
                            same_k = false;
                            break;
                        }
                        if (shared_pg == -1) shared_pg = pg;
                        else if (pg != shared_pg) {
                            same_k = false;
                            break;
                        }
                    }
                }

                if (same_k && shared_pg >= 0) {
                    // ONE shared `KPool` superblock load across all `R` rows!
                    load_kpool_sb(shared_pg, p0 % page_size);
                    float warp_partial[R][4][kIndexerSuperblock] = {};

                    for (int h_base = 0; h_base < h_q; h_base += kIndexerHeadTile) {
                        if (h_q > kIndexerHeadTile) load_q_tile(h_base);
                        for (int w = 0; w < 4; ++w) {
                            const int h0 = w * 2;
                            const int h1 = w * 2 + 1;
                            for (int lane = 0; lane < kIndexerSuperblock; ++lane) {
                                float dot0[R] = {};
                                float dot1[R] = {};
                                for (int d = 0; d < kIndexerHeadDim; ++d) {
                                    const float kf = dsa_fp8_e4m3fn_to_f32(k_smem[lane][d]);
                                    for (int r = 0; r < R; ++r) {
                                        dot0[r] = dsa_fmaf_rn(q_smem[r][h0][d], kf, dot0[r]);
                                        dot1[r] = dsa_fmaf_rn(q_smem[r][h1][d], kf, dot1[r]);
                                    }
                                }
                                for (int r = 0; r < R; ++r) {
                                    const float ce = dsa_indexer_relu_weighted(dot0[r], w_smem[r][h0]);
                                    const float co = dsa_indexer_relu_weighted(dot1[r], w_smem[r][h1]);
                                    const float ps = dsa_fadd_rn(ce, co);
                                    warp_partial[r][w][lane] = (h_base == 0) ? ps : dsa_fadd_rn(warp_partial[r][w][lane], ps);
                                }
                            }
                        }
                    }

                    for (int r = 0; r < R; ++r) {
                        const int lrow = local_row0 + r;
                        const int grow = global_row0 + r;
                        if (lrow >= m_rows || grow >= total_m || p0 >= exts[r]) continue;
                        uint32_t sb_max = kDsaOrdNegInf;
                        for (int lane = 0; lane < kIndexerSuperblock; ++lane) {
                            const int j = p0 + lane;
                            float score = dsa_neg_inf();
                            if (j < exts[r]) {
                                const float k_scale = dsa_decode_k_scale(kscale_smem[lane], use_mx_scale);
                                const float sum8 = dsa_indexer_tree_sum4(
                                    warp_partial[r][0][lane],
                                    warp_partial[r][1][lane],
                                    warp_partial[r][2][lane],
                                    warp_partial[r][3][lane]
                                );
                                score = dsa_fmul_rn(sum8, k_scale);
                            }
                            if (j < score_stride) {
                                scores_out[static_cast<int64_t>(lrow) * score_stride + j] = score;
                            }
                            const uint32_t ord = (j < exts[r]) ? dsa_f32_to_ord_u32(score) : kDsaOrdNegInf;
                            if (ord > sb_max) sb_max = ord;
                        }
                        if (sb < bmax_stride) {
                            bmax_out[static_cast<int64_t>(lrow) * bmax_stride + sb] = sb_max;
                        }
                    }
                } else {
                    // Fallback `!same_k` with 1-register `loaded_page` deduplication:
                    int loaded_page = -2;
                    for (int r = 0; r < R; ++r) {
                        const int lrow = local_row0 + r;
                        const int grow = global_row0 + r;
                        if (lrow >= m_rows || grow >= total_m || p0 >= exts[r]) continue;
                        const int brow = batch_rows[r];
                        int cur_pg = -1;
                        if (brow >= 0 && brow < bt_rows && lpage >= 0 && lpage < table_width) {
                            cur_pg = block_table[static_cast<int64_t>(brow) * bt_stride + lpage];
                            if (cur_pg < 0 || cur_pg >= num_pages) cur_pg = -1;
                        }
                        if (cur_pg != loaded_page) {
                            load_kpool_sb(cur_pg, p0 % page_size);
                            loaded_page = (cur_pg >= 0) ? cur_pg : -2;
                        }

                        float warp_partial[4][kIndexerSuperblock] = {};
                        for (int h_base = 0; h_base < h_q; h_base += kIndexerHeadTile) {
                            if (h_q > kIndexerHeadTile) load_q_tile(h_base);
                            for (int w = 0; w < 4; ++w) {
                                const int h0 = w * 2;
                                const int h1 = w * 2 + 1;
                                for (int lane = 0; lane < kIndexerSuperblock; ++lane) {
                                    float dot0 = 0.0f;
                                    float dot1 = 0.0f;
                                    if (cur_pg >= 0) {
                                        for (int d = 0; d < kIndexerHeadDim; ++d) {
                                            const float kf = dsa_fp8_e4m3fn_to_f32(k_smem[lane][d]);
                                            dot0 = dsa_fmaf_rn(q_smem[r][h0][d], kf, dot0);
                                            dot1 = dsa_fmaf_rn(q_smem[r][h1][d], kf, dot1);
                                        }
                                    }
                                    const float ce = dsa_indexer_relu_weighted(dot0, w_smem[r][h0]);
                                    const float co = dsa_indexer_relu_weighted(dot1, w_smem[r][h1]);
                                    const float ps = dsa_fadd_rn(ce, co);
                                    warp_partial[w][lane] = (h_base == 0) ? ps : dsa_fadd_rn(warp_partial[w][lane], ps);
                                }
                            }
                        }

                        uint32_t sb_max = kDsaOrdNegInf;
                        for (int lane = 0; lane < kIndexerSuperblock; ++lane) {
                            const int j = p0 + lane;
                            float score = dsa_neg_inf();
                            if (j < exts[r] && cur_pg >= 0) {
                                const float k_scale = dsa_decode_k_scale(kscale_smem[lane], use_mx_scale);
                                const float sum8 = dsa_indexer_tree_sum4(
                                    warp_partial[0][lane],
                                    warp_partial[1][lane],
                                    warp_partial[2][lane],
                                    warp_partial[3][lane]
                                );
                                score = dsa_fmul_rn(sum8, k_scale);
                            }
                            if (j < score_stride) {
                                scores_out[static_cast<int64_t>(lrow) * score_stride + j] = score;
                            }
                            const uint32_t ord = (j < exts[r] && cur_pg >= 0)
                                ? dsa_f32_to_ord_u32(score)
                                : kDsaOrdNegInf;
                            if (ord > sb_max) sb_max = ord;
                        }
                        if (sb < bmax_stride) {
                            bmax_out[static_cast<int64_t>(lrow) * bmax_stride + sb] = sb_max;
                        }
                    }
                }
            }
        }
    }
}

// Compute ONE fixed 128-key segment `(seg * 128 .. seg * 128 + 127)` (`SEG_CHUNKS = 2` x `BLOCK_I = 64`)
// for one 16-head block (`h0 .. h0 + 15`) of row `row`, matching `mqa_chunk_qk_softmax` + `mqa_chunk_pv_accum`!
static void host_compute_mqa_segment_128(
    const uint16_t* q_bf16,
    int64_t stride_q_token,
    int64_t stride_q_head,
    const uint8_t* kv_u8,
    int64_t stride_kv_bytes,
    int64_t s_kv,
    const int32_t* row_indices,
    int eff_topk,
    int row,
    int h0,
    int h_q,
    int seg,
    float sm_scale_log2,
    bool is_fp8,
    float out_m_g[kMqaBlockH],
    float out_l_g[kMqaBlockH],
    float out_O_g[kMqaBlockH][kMqaHeadDim]
) {
    const float ninf = dsa_neg_inf();
    for (int h = 0; h < kMqaBlockH; ++h) {
        out_m_g[h] = ninf;
        out_l_g[h] = 0.0f;
        for (int d = 0; d < kMqaHeadDim; ++d) out_O_g[h][d] = 0.0f;
    }

    const int seg_start = seg * kMqaSegmentKeys;
    if (seg_start >= eff_topk) return;

    float q_block[kMqaBlockH][kMqaHeadDim] = {};
    for (int h = 0; h < kMqaBlockH; ++h) {
        if (h0 + h < h_q) {
            for (int d = 0; d < kMqaHeadDim; ++d) {
                q_block[h][d] = dsa_bf16_to_f32(
                    q_bf16[static_cast<int64_t>(row) * stride_q_token + static_cast<int64_t>(h0 + h) * stride_q_head + d]
                );
            }
        }
    }

    const int chunks_in_seg = ((seg_start + kMqaBlockI) < eff_topk) ? 2 : 1;
    for (int c = 0; c < chunks_in_seg; ++c) {
        const int chunk_start = seg_start + c * kMqaBlockI;

        int32_t idx_arr[kMqaBlockI];
        bool valid_arr[kMqaBlockI];
        for (int i = 0; i < kMqaBlockI; ++i) {
            const int pos = chunk_start + i;
            if (pos < eff_topk) {
                const int32_t idx = row_indices[pos];
                if (idx >= 0 && static_cast<int64_t>(idx) < s_kv) {
                    idx_arr[i] = idx;
                    valid_arr[i] = true;
                } else {
                    idx_arr[i] = -1;
                    valid_arr[i] = false;
                }
            } else {
                idx_arr[i] = -1;
                valid_arr[i] = false;
            }
        }

        float scores[kMqaBlockH][kMqaBlockI];
        float sv0_arr[kMqaBlockI] = {};
        float sv1_arr[kMqaBlockI] = {};
        for (int h = 0; h < kMqaBlockH; ++h) {
            for (int i = 0; i < kMqaBlockI; ++i) scores[h][i] = ninf;
        }

        for (int i = 0; i < kMqaBlockI; ++i) {
            if (!valid_arr[i]) continue;
            const uint8_t* row_ptr = kv_u8 + static_cast<int64_t>(idx_arr[i]) * stride_kv_bytes;
            if (is_fp8) {
                float sk0 = 0.0f, sk1 = 0.0f;
                std::memcpy(&sk0, row_ptr + 512, 4);
                std::memcpy(&sk1, row_ptr + 516, 4);
                std::memcpy(&sv0_arr[i], row_ptr + 520, 4);
                std::memcpy(&sv1_arr[i], row_ptr + 524, 4);

                float kf0[128], kf1[128];
                for (int d = 0; d < 128; ++d) {
                    kf0[d] = dsa_fp8_e4m3fn_to_f32(row_ptr[d]);
                    kf1[d] = dsa_fp8_e4m3fn_to_f32(row_ptr[128 + d]);
                }
                for (int h = 0; h < kMqaBlockH; ++h) {
                    if (h0 + h >= h_q) continue;
                    float dot0 = 0.0f, dot1 = 0.0f;
                    for (int d = 0; d < 128; ++d) {
                        dot0 = dsa_fmaf_rn(q_block[h][d], kf0[d], dot0);
                        dot1 = dsa_fmaf_rn(q_block[h][128 + d], kf1[d], dot1);
                    }
                    const float qk = dsa_fmaf_rn(dot0, sk0, dsa_fmul_rn(dot1, sk1));
                    scores[h][i] = dsa_fmul_rn(qk, sm_scale_log2);
                }
            } else {
                float kf0[128], kf1[128];
                for (int d = 0; d < 128; ++d) {
                    uint16_t b0 = 0u, b1 = 0u;
                    std::memcpy(&b0, row_ptr + d * 2, 2);
                    std::memcpy(&b1, row_ptr + (128 + d) * 2, 2);
                    kf0[d] = dsa_bf16_to_f32(b0);
                    kf1[d] = dsa_bf16_to_f32(b1);
                }
                for (int h = 0; h < kMqaBlockH; ++h) {
                    if (h0 + h >= h_q) continue;
                    float dot0 = 0.0f, dot1 = 0.0f;
                    for (int d = 0; d < 128; ++d) {
                        dot0 = dsa_fmaf_rn(q_block[h][d], kf0[d], dot0);
                        dot1 = dsa_fmaf_rn(q_block[h][128 + d], kf1[d], dot1);
                    }
                    scores[h][i] = dsa_fmul_rn(dsa_fadd_rn(dot0, dot1), sm_scale_log2);
                }
            }
        }

        // Stage 2 + Stage 3: 64-key online softmax + `O_g = O_g * alpha + P * V`:
        float p_half[2][kMqaBlockH][kMqaBlockI] = {};
        float alpha_h[kMqaBlockH] = {};

        for (int h = 0; h < kMqaBlockH; ++h) {
            float tile_max = ninf;
            for (int i = 0; i < kMqaBlockI; ++i) {
                tile_max = dsa_fmax(tile_max, scores[h][i]);
            }
            const float m_prev = out_m_g[h];
            const float m_new = dsa_fmax(m_prev, tile_max);
            const float alpha = (m_prev == ninf) ? 0.0f : dsa_exp2f(dsa_fsub_rn(m_prev, m_new));
            alpha_h[h] = alpha;

            float lane_pairs[32];
            for (int l = 0; l < 32; ++l) {
                const float p0 = (scores[h][l] == ninf) ? 0.0f : dsa_exp2f(dsa_fsub_rn(scores[h][l], m_new));
                const float p1 = (scores[h][l + 32] == ninf) ? 0.0f : dsa_exp2f(dsa_fsub_rn(scores[h][l + 32], m_new));
                lane_pairs[l] = dsa_fadd_rn(p0, p1);
                if (is_fp8) {
                    p_half[0][h][l]      = dsa_round_bf16_f32(dsa_fmul_rn(p0, sv0_arr[l]));
                    p_half[0][h][l + 32] = dsa_round_bf16_f32(dsa_fmul_rn(p1, sv0_arr[l + 32]));
                    p_half[1][h][l]      = dsa_round_bf16_f32(dsa_fmul_rn(p0, sv1_arr[l]));
                    p_half[1][h][l + 32] = dsa_round_bf16_f32(dsa_fmul_rn(p1, sv1_arr[l + 32]));
                } else {
                    const float pb0 = dsa_round_bf16_f32(p0);
                    const float pb1 = dsa_round_bf16_f32(p1);
                    p_half[0][h][l]      = pb0;
                    p_half[0][h][l + 32] = pb1;
                    p_half[1][h][l]      = pb0;
                    p_half[1][h][l + 32] = pb1;
                }
            }
            const float row_sum = host_warp_tree_sum32(lane_pairs);
            out_l_g[h] = dsa_fmaf_rn(out_l_g[h], alpha, row_sum);
            out_m_g[h] = m_new;

            for (int d = 0; d < kMqaHeadDim; ++d) {
                out_O_g[h][d] = dsa_fmul_rn(out_O_g[h][d], alpha);
            }
        }

        for (int i = 0; i < kMqaBlockI; ++i) {
            if (!valid_arr[i]) continue;
            const uint8_t* row_ptr = kv_u8 + static_cast<int64_t>(idx_arr[i]) * stride_kv_bytes;
            float vf[kMqaHeadDim];
            if (is_fp8) {
                for (int d = 0; d < kMqaHeadDim; ++d) {
                    vf[d] = dsa_fp8_e4m3fn_to_f32(row_ptr[256 + d]);
                }
            } else {
                for (int d = 0; d < kMqaHeadDim; ++d) {
                    uint16_t bv = 0u;
                    std::memcpy(&bv, row_ptr + (256 + d) * 2, 2);
                    vf[d] = dsa_bf16_to_f32(bv);
                }
            }
            for (int h = 0; h < kMqaBlockH; ++h) {
                const float pw0 = p_half[0][h][i];
                const float pw1 = p_half[1][h][i];
                for (int d = 0; d < 128; ++d) {
                    out_O_g[h][d] = dsa_fmaf_rn(pw0, vf[d], out_O_g[h][d]);
                }
                for (int d = 128; d < 256; ++d) {
                    out_O_g[h][d] = dsa_fmaf_rn(pw1, vf[d], out_O_g[h][d]);
                }
            }
        }
    }
}

}  // namespace

// ---------------------------------------------------------------------------
// 1. IEEE-754 & FP8 / BF16 / `ord_u32` Verification Exports
// ---------------------------------------------------------------------------

extern "C" void host_eval_fp8_lut_f32(float* out256) {
    for (int b = 0; b < 256; ++b) {
        out256[b] = spark_nemochonk_dsa::dsa_fp8_e4m3fn_to_f32(static_cast<uint8_t>(b));
    }
}

extern "C" void host_eval_f32_to_bf16_rn(const float* in_f32, uint16_t* out_u16, int n) {
    for (int i = 0; i < n; ++i) {
        out_u16[i] = spark_nemochonk_dsa::dsa_f32_to_bf16_rn(in_f32[i]);
    }
}

extern "C" void host_eval_f32_to_ord_u32(const float* in_f32, uint32_t* out_u32, int n) {
    for (int i = 0; i < n; ++i) {
        out_u32[i] = spark_nemochonk_dsa::dsa_f32_to_ord_u32(in_f32[i]);
    }
}

// ---------------------------------------------------------------------------
// 2. Ground-Truth Brute-Force Dense Indexer Oracle
// ---------------------------------------------------------------------------

extern "C" int host_brute_force_indexer_reference(
    const uint8_t* q_fp8,
    int64_t q_stride_row,
    int64_t q_stride_head,
    const float* weights,
    int64_t w_stride_row,
    const uint8_t* k_cache,
    int num_pages,
    int page_size,
    int64_t page_stride_bytes,
    int use_mx_scale,
    const int32_t* block_table,
    int bt_rows,
    int64_t bt_stride,
    int table_width,
    const int32_t* seq_lens,
    const int32_t* row_to_batch,
    int batch_group_div,
    const int32_t* cu_seq_lens,
    int num_reqs,
    const int32_t* cu_seqlen_ks,
    const int32_t* cu_seqlen_ke,
    int32_t* topk_out,
    int64_t topk_stride,
    float* dense_scores_out,  // optional [total_m, max_width]
    int total_m,
    int h_q,
    int topk,
    int max_width
) {
    using namespace spark_nemochonk_dsa;
    if (total_m <= 0) return 0;

    for (int m = 0; m < total_m; ++m) {
        int brow = 0;
        int ext = 0;
        dsa_resolve_row_meta(
            m, seq_lens, row_to_batch, batch_group_div,
            cu_seq_lens, num_reqs, cu_seqlen_ks, cu_seqlen_ke,
            max_width, brow, ext
        );

        std::vector<float> q_row(static_cast<size_t>(h_q) * kIndexerHeadDim, 0.0f);
        std::vector<float> w_row(static_cast<size_t>(h_q), 0.0f);
        for (int h = 0; h < h_q; ++h) {
            w_row[h] = weights[static_cast<int64_t>(m) * w_stride_row + h];
            for (int d = 0; d < kIndexerHeadDim; ++d) {
                q_row[h * kIndexerHeadDim + d] = dsa_fp8_e4m3fn_to_f32(
                    q_fp8[static_cast<int64_t>(m) * q_stride_row + static_cast<int64_t>(h) * q_stride_head + d]
                );
            }
        }

        std::vector<float> scores(static_cast<size_t>(std::max(0, ext)), dsa_neg_inf());
        for (int j = 0; j < ext; ++j) {
            const int lpage = j / page_size;
            const int poff = j % page_size;
            int pg = -1;
            if (brow >= 0 && brow < bt_rows && lpage >= 0 && lpage < table_width) {
                pg = block_table[static_cast<int64_t>(brow) * bt_stride + lpage];
            }
            if (pg >= 0 && pg < num_pages) {
                const uint8_t* pbase = k_cache + static_cast<int64_t>(pg) * page_stride_bytes;
                const uint8_t* kptr = pbase + static_cast<int64_t>(poff) * kIndexerHeadDim;
                uint32_t raw_sc = 0u;
                std::memcpy(&raw_sc, pbase + static_cast<int64_t>(page_size) * kIndexerHeadDim + static_cast<int64_t>(poff) * 4, 4);
                const float k_scale = dsa_decode_k_scale(raw_sc, use_mx_scale);

                float total_pair_acc = 0.0f;
                for (int h_base = 0; h_base < h_q; h_base += 8) {
                    float wp[4] = {};
                    for (int w = 0; w < 4; ++w) {
                        const int h0 = h_base + w * 2;
                        const int h1 = h_base + w * 2 + 1;
                        float dot0 = 0.0f, dot1 = 0.0f;
                        for (int d = 0; d < kIndexerHeadDim; ++d) {
                            const float kf = dsa_fp8_e4m3fn_to_f32(kptr[d]);
                            if (h0 < h_q) dot0 = dsa_fmaf_rn(q_row[h0 * kIndexerHeadDim + d], kf, dot0);
                            if (h1 < h_q) dot1 = dsa_fmaf_rn(q_row[h1 * kIndexerHeadDim + d], kf, dot1);
                        }
                        const float ce = (h0 < h_q) ? dsa_indexer_relu_weighted(dot0, w_row[h0]) : 0.0f;
                        const float co = (h1 < h_q) ? dsa_indexer_relu_weighted(dot1, w_row[h1]) : 0.0f;
                        wp[w] = dsa_fadd_rn(ce, co);
                    }
                    const float sum8 = dsa_indexer_tree_sum4(wp[0], wp[1], wp[2], wp[3]);
                    total_pair_acc = (h_base == 0) ? sum8 : dsa_fadd_rn(total_pair_acc, sum8);
                }
                scores[j] = dsa_fmul_rn(total_pair_acc, k_scale);
            }
        }

        if (dense_scores_out != nullptr) {
            float* dst_s = dense_scores_out + static_cast<int64_t>(m) * max_width;
            for (int j = 0; j < max_width; ++j) {
                dst_s[j] = (j < ext) ? scores[j] : dsa_neg_inf();
            }
        }

        // Exact reference top-k: `(ord_u32(score) DESC, pos ASC)`, then emit winners in ascending `pos` order:
        std::vector<int32_t> selectable;
        selectable.reserve(static_cast<size_t>(std::max(0, ext)));
        for (int j = 0; j < ext; ++j) {
            if (dsa_f32_to_ord_u32(scores[j]) > kDsaOrdNegInf) {
                selectable.push_back(static_cast<int32_t>(j));
            }
        }
        std::stable_sort(
            selectable.begin(),
            selectable.end(),
            [&](int32_t a, int32_t b) {
                return dsa_f32_to_ord_u32(scores[a]) > dsa_f32_to_ord_u32(scores[b]);
            }
        );
        const int keep = std::min(static_cast<int>(selectable.size()), topk);
        selectable.resize(static_cast<size_t>(keep));
        std::sort(selectable.begin(), selectable.end());

        int32_t* row_out = topk_out + static_cast<int64_t>(m) * topk_stride;
        for (int i = 0; i < keep; ++i) row_out[i] = selectable[i];
        for (int i = keep; i < topk; ++i) row_out[i] = -1;
    }
    return 0;
}

// ---------------------------------------------------------------------------
// 3. Exact CTA-Level Simulator of AoT SM121 `KPool` + `BlockMax-32` Indexer
// ---------------------------------------------------------------------------

extern "C" int host_simulate_sm121_indexer_kpool_blockmax(
    const uint8_t* q_fp8,
    int64_t q_stride_row,
    int64_t q_stride_head,
    const float* weights,
    int64_t w_stride_row,
    const uint8_t* k_cache,
    int num_pages,
    int page_size,
    int64_t page_stride_bytes,
    int use_mx_scale,
    const int32_t* block_table,
    int bt_rows,
    int64_t bt_stride,
    int table_width,
    const int32_t* seq_lens,
    const int32_t* row_to_batch,
    int batch_group_div,
    const int32_t* cu_seq_lens,
    int num_reqs,
    const int32_t* cu_seqlen_ks,
    const int32_t* cu_seqlen_ke,
    int32_t* topk_out,
    int64_t topk_stride,
    float* kpool_scores_out,   // optional [total_m, max_width]
    int64_t* kpool_sb_loads_out,
    int total_m,
    int h_q,
    int topk,
    int max_width,
    int row_group,
    int blockmax_threshold,
    int max_tile_m_override
) {
    using namespace spark_nemochonk_dsa;
    if (total_m <= 0) return 0;
    if (page_size <= 0 || (page_size % 32) != 0 || h_q <= 0 || (h_q % 8) != 0 || h_q > 64) return -2;
    if (topk <= 0 || topk > kIndexerMaxTopK) return -3;

    const int eff_width = std::max(1, max_width);
    const int num_sb = (eff_width + kIndexerSuperblock - 1) / kIndexerSuperblock;
    const int64_t score_stride = static_cast<int64_t>(num_sb) * kIndexerSuperblock;
    const int64_t bmax_stride = static_cast<int64_t>(num_sb);

    int rg = row_group;
    if (rg != 1 && rg != 3 && rg != 4) {
        if (total_m == 1) rg = 1;
        else if (total_m > 96 || ((total_m + 3) / 4) < ((total_m + 2) / 3)) rg = 4;
        else rg = 3;
    }

    int max_tile_m = (max_tile_m_override > 0) ? max_tile_m_override : total_m;
    if (max_tile_m < total_m && max_tile_m >= 12) {
        max_tile_m = (max_tile_m / 12) * 12;
    }
    if (max_tile_m < 1) max_tile_m = 1;

    // Deliberately initialize scratch with poison NaNs/0xDEADBEEF to prove ZERO uninitialized reads!
    std::vector<float> scores_scratch(static_cast<size_t>(max_tile_m) * static_cast<size_t>(score_stride), dsa_u32_to_f32(0x7FC0BEEFu));
    std::vector<uint32_t> bmax_scratch(static_cast<size_t>(max_tile_m) * static_cast<size_t>(bmax_stride), 0xDEADBEEFu);

    const int eff_bm_thr = (blockmax_threshold > 0) ? blockmax_threshold : kIndexerBlockMaxThreshold;
    const int target_total_ctas = (eff_width > 262144) ? 288 : 144;
    int64_t total_sb_loads = 0;

    for (int m0 = 0; m0 < total_m; m0 += max_tile_m) {
        const int cur_m = std::min(max_tile_m, total_m - m0);
        const int row_blocks = (cur_m + rg - 1) / rg;
        int num_k_ctas = std::max(1, target_total_ctas / std::max(1, row_blocks));
        if (num_k_ctas > num_sb) num_k_ctas = num_sb;

        if (rg == 1) {
            host_run_kpool_score_subbatch<1>(
                q_fp8, q_stride_row, q_stride_head, weights, w_stride_row,
                k_cache, num_pages, page_size, page_stride_bytes, use_mx_scale,
                block_table, bt_rows, bt_stride, table_width,
                seq_lens, row_to_batch, batch_group_div,
                cu_seq_lens, num_reqs, cu_seqlen_ks, cu_seqlen_ke,
                scores_scratch.data(), score_stride, bmax_scratch.data(), bmax_stride,
                m0, cur_m, total_m, h_q, eff_width, num_k_ctas, total_sb_loads
            );
        } else if (rg == 3) {
            host_run_kpool_score_subbatch<3>(
                q_fp8, q_stride_row, q_stride_head, weights, w_stride_row,
                k_cache, num_pages, page_size, page_stride_bytes, use_mx_scale,
                block_table, bt_rows, bt_stride, table_width,
                seq_lens, row_to_batch, batch_group_div,
                cu_seq_lens, num_reqs, cu_seqlen_ks, cu_seqlen_ke,
                scores_scratch.data(), score_stride, bmax_scratch.data(), bmax_stride,
                m0, cur_m, total_m, h_q, eff_width, num_k_ctas, total_sb_loads
            );
        } else {
            host_run_kpool_score_subbatch<4>(
                q_fp8, q_stride_row, q_stride_head, weights, w_stride_row,
                k_cache, num_pages, page_size, page_stride_bytes, use_mx_scale,
                block_table, bt_rows, bt_stride, table_width,
                seq_lens, row_to_batch, batch_group_div,
                cu_seq_lens, num_reqs, cu_seqlen_ks, cu_seqlen_ke,
                scores_scratch.data(), score_stride, bmax_scratch.data(), bmax_stride,
                m0, cur_m, total_m, h_q, eff_width, num_k_ctas, total_sb_loads
            );
        }

        // Exact `sm121_indexer_topk_row_kernel` per row:
        for (int local_r = 0; local_r < cur_m; ++local_r) {
            const int grow = m0 + local_r;
            int unused_brow = 0;
            int ext = 0;
            dsa_resolve_row_meta(
                grow, seq_lens, row_to_batch, batch_group_div,
                cu_seq_lens, num_reqs, cu_seqlen_ks, cu_seqlen_ke,
                eff_width, unused_brow, ext
            );

            const float* row_scores = scores_scratch.data() + static_cast<int64_t>(local_r) * score_stride;
            const uint32_t* row_bmax = bmax_scratch.data() + static_cast<int64_t>(local_r) * bmax_stride;
            int32_t* row_out = topk_out + static_cast<int64_t>(grow) * topk_stride;

            if (kpool_scores_out != nullptr) {
                float* dst_s = kpool_scores_out + static_cast<int64_t>(grow) * max_width;
                for (int j = 0; j < max_width; ++j) {
                    dst_s[j] = (j < ext) ? row_scores[j] : dsa_neg_inf();
                }
            }

            if (ext <= eff_bm_thr) {
                host_cta512_exact_radix_topk_compact(
                    ext,
                    topk,
                    [&](int pos) -> uint32_t { return dsa_f32_to_ord_u32(row_scores[pos]); },
                    [&](int pos) -> int32_t { return static_cast<int32_t>(pos); },
                    row_out,
                    true
                );
            } else {
                int32_t sm_super_blocks[kIndexerMaxTopK];
                std::fill(sm_super_blocks, sm_super_blocks + kIndexerMaxTopK, -999);
                const int row_num_sb = (ext + kIndexerSuperblock - 1) / kIndexerSuperblock;
                const int k_sb = host_cta512_exact_radix_topk_compact(
                    row_num_sb,
                    topk,
                    [&](int sb) -> uint32_t { return row_bmax[sb]; },
                    [&](int sb) -> int32_t { return static_cast<int32_t>(sb); },
                    sm_super_blocks,
                    false
                );
                const int n_cand = k_sb * kIndexerSuperblock;
                host_cta512_exact_radix_topk_compact(
                    n_cand,
                    topk,
                    [&](int cand) -> uint32_t {
                        const int sb_id = sm_super_blocks[cand >> 5];
                        const int pos = (sb_id << 5) + (cand & 31);
                        return (sb_id >= 0 && pos < ext) ? dsa_f32_to_ord_u32(row_scores[pos]) : kDsaOrdNegInf;
                    },
                    [&](int cand) -> int32_t {
                        const int sb_id = sm_super_blocks[cand >> 5];
                        return static_cast<int32_t>((sb_id << 5) + (cand & 31));
                    },
                    row_out,
                    true
                );
            }
        }
    }

    if (kpool_sb_loads_out != nullptr) {
        *kpool_sb_loads_out = total_sb_loads;
    }
    return 0;
}

// ---------------------------------------------------------------------------
// 4. Exact CTA-Level Simulator of AoT SM121 Fixed-`(64, 2)` Sparse MQA
//    (`schedule_mode`: `0=auto`, `1=force multi-CTA split-I decode`, `2=force 1-CTA extend`)
// ---------------------------------------------------------------------------

extern "C" int host_simulate_sm121_sparse_mqa(
    const uint16_t* q_bf16,
    int64_t stride_q_token,
    int64_t stride_q_head,
    const uint8_t* kv_u8,
    int64_t stride_kv_bytes,
    int64_t s_kv,
    const int32_t* indices,
    int64_t stride_indices_token,
    const int32_t* topk_length,
    uint16_t* out_bf16,
    int64_t stride_out_token,
    int64_t stride_out_head,
    float* max_logits_out,
    float* lse_out,
    int64_t stride_lse_token,
    int64_t stride_lse_head,
    int s_q,
    int h_q,
    int index_topk,
    float sm_scale,
    int is_fp8,
    int schedule_mode,
    int decode_max_m
) {
    using namespace spark_nemochonk_dsa;
    if (s_q <= 0) return 0;
    if (h_q < 1 || h_q > 128 || index_topk < 0) return -2;

    const int num_head_groups = (h_q + kMqaBlockH - 1) / kMqaBlockH;
    const int num_segments = std::max(1, (index_topk + kMqaSegmentKeys - 1) / kMqaSegmentKeys);
    const int eff_dec_max_m = (decode_max_m >= 0) ? decode_max_m : kMqaDefaultDecodeMaxM;

    bool use_decode = false;
    if (schedule_mode == 1) use_decode = true;
    else if (schedule_mode == 2) use_decode = false;
    else use_decode = (num_segments > 1) && (s_q <= eff_dec_max_m);

    const float sm_scale_log2 = dsa_fmul_rn(sm_scale, kLog2Ef);

    if (!use_decode) {
        // Single-CTA `extend`: fold segments `0 .. active_segments - 1` directly in registers:
        for (int row = 0; row < s_q; ++row) {
            int eff_topk = index_topk;
            if (topk_length != nullptr && topk_length[row] < eff_topk) eff_topk = topk_length[row];
            if (eff_topk < 0) eff_topk = 0;
            const int active_segs = (eff_topk + kMqaSegmentKeys - 1) / kMqaSegmentKeys;
            const int32_t* row_indices = indices + static_cast<int64_t>(row) * stride_indices_token;

            for (int hg_idx = 0; hg_idx < num_head_groups; ++hg_idx) {
                const int h0 = hg_idx * kMqaBlockH;
                float M_acc[kMqaBlockH];
                float L_acc[kMqaBlockH] = {};
                float O_acc[kMqaBlockH][kMqaHeadDim] = {};
                for (int h = 0; h < kMqaBlockH; ++h) M_acc[h] = dsa_neg_inf();

                for (int seg = 0; seg < active_segs; ++seg) {
                    float m_g[kMqaBlockH];
                    float l_g[kMqaBlockH];
                    float O_g[kMqaBlockH][kMqaHeadDim];
                    host_compute_mqa_segment_128(
                        q_bf16, stride_q_token, stride_q_head,
                        kv_u8, stride_kv_bytes, s_kv,
                        row_indices, eff_topk, row, h0, h_q, seg,
                        sm_scale_log2, is_fp8 != 0,
                        m_g, l_g, O_g
                    );
                    for (int h = 0; h < kMqaBlockH; ++h) {
                        for (int lane = 0; lane < 32; ++lane) {
                            float m_tmp = M_acc[h];
                            float l_tmp = L_acc[h];
                            dsa_mqa_fold_segment_8(m_tmp, l_tmp, &O_acc[h][lane * 8], m_g[h], l_g[h], &O_g[h][lane * 8]);
                            if (lane == 31) {
                                M_acc[h] = m_tmp;
                                L_acc[h] = l_tmp;
                            }
                        }
                    }
                }

                for (int h = 0; h < kMqaBlockH; ++h) {
                    const int hg = h0 + h;
                    if (hg >= h_q) continue;
                    float max_l = dsa_neg_inf();
                    float lse_v = dsa_pos_inf();
                    for (int lane = 0; lane < 32; ++lane) {
                        uint16_t obf[8];
                        dsa_mqa_finalize_8(M_acc[h], L_acc[h], &O_acc[h][lane * 8], obf, max_l, lse_v);
                        uint16_t* dst = out_bf16 + static_cast<int64_t>(row) * stride_out_token + static_cast<int64_t>(hg) * stride_out_head + lane * 8;
                        std::memcpy(dst, obf, 16);
                    }
                    const int64_t loff = static_cast<int64_t>(row) * stride_lse_token + static_cast<int64_t>(hg) * stride_lse_head;
                    lse_out[loff] = lse_v;
                    max_logits_out[loff] = max_l;
                }
            }
        }
    } else {
        // Multi-CTA split-`I` `decode`: launch `s_q * num_head_groups * num_segments` split CTAs
        // writing `[s_q, num_segments, h_q, 256]` `PartialO` + `[s_q, num_segments, h_q, 2]` `PartialStats`
        // (scheduled in REVERSE segment order `num_segments - 1 .. 0` to prove CTA completion order independence!),
        // then run `sm121_sparse_mqa_merge_kernel` folding `seg = 0 .. num_segments - 1`!
        std::vector<float> partial_o(static_cast<size_t>(s_q) * num_segments * h_q * kMqaHeadDim, dsa_u32_to_f32(0x7FC0DEADu));
        std::vector<float> partial_stats(static_cast<size_t>(s_q) * num_segments * h_q * 2, dsa_u32_to_f32(0x7FC0DEADu));

        for (int seg = num_segments - 1; seg >= 0; --seg) {
            for (int row = 0; row < s_q; ++row) {
                int eff_topk = index_topk;
                if (topk_length != nullptr && topk_length[row] < eff_topk) eff_topk = topk_length[row];
                if (eff_topk < 0) eff_topk = 0;
                const int32_t* row_indices = indices + static_cast<int64_t>(row) * stride_indices_token;

                for (int hg_idx = 0; hg_idx < num_head_groups; ++hg_idx) {
                    const int h0 = hg_idx * kMqaBlockH;
                    float m_g[kMqaBlockH];
                    float l_g[kMqaBlockH];
                    float O_g[kMqaBlockH][kMqaHeadDim];
                    host_compute_mqa_segment_128(
                        q_bf16, stride_q_token, stride_q_head,
                        kv_u8, stride_kv_bytes, s_kv,
                        row_indices, eff_topk, row, h0, h_q, seg,
                        sm_scale_log2, is_fp8 != 0,
                        m_g, l_g, O_g
                    );
                    for (int h = 0; h < kMqaBlockH; ++h) {
                        const int hg = h0 + h;
                        if (hg >= h_q) continue;
                        const size_t base = (static_cast<size_t>(row) * num_segments + seg) * h_q + hg;
                        std::memcpy(&partial_o[base * kMqaHeadDim], O_g[h], kMqaHeadDim * sizeof(float));
                        partial_stats[base * 2 + 0] = m_g[h];
                        partial_stats[base * 2 + 1] = l_g[h];
                    }
                }
            }
        }

        // `sm121_sparse_mqa_merge_kernel`:
        for (int row = 0; row < s_q; ++row) {
            for (int hg_idx = 0; hg_idx < num_head_groups; ++hg_idx) {
                const int h0 = hg_idx * kMqaBlockH;
                for (int h = 0; h < kMqaBlockH; ++h) {
                    const int hg = h0 + h;
                    if (hg >= h_q) continue;
                    for (int lane = 0; lane < 32; ++lane) {
                        float M_acc = dsa_neg_inf();
                        float L_acc = 0.0f;
                        float O_acc[8] = {};
                        for (int seg = 0; seg < num_segments; ++seg) {
                            const size_t base = (static_cast<size_t>(row) * num_segments + seg) * h_q + hg;
                            dsa_mqa_fold_segment_8(
                                M_acc,
                                L_acc,
                                O_acc,
                                partial_stats[base * 2 + 0],
                                partial_stats[base * 2 + 1],
                                &partial_o[base * kMqaHeadDim + lane * 8]
                            );
                        }
                        uint16_t obf[8];
                        float max_l = dsa_neg_inf();
                        float lse_v = dsa_pos_inf();
                        dsa_mqa_finalize_8(M_acc, L_acc, O_acc, obf, max_l, lse_v);
                        uint16_t* dst = out_bf16 + static_cast<int64_t>(row) * stride_out_token + static_cast<int64_t>(hg) * stride_out_head + lane * 8;
                        std::memcpy(dst, obf, 16);
                        if (lane == 0) {
                            const int64_t loff = static_cast<int64_t>(row) * stride_lse_token + static_cast<int64_t>(hg) * stride_lse_head;
                            lse_out[loff] = lse_v;
                            max_logits_out[loff] = max_l;
                        }
                    }
                }
            }
        }
    }
    return 0;
}
"""


def _pack_fp8_ds_mla_rows(
    rng: np.random.Generator,
    s_kv: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build exact 528-byte `fp8_ds_mla` KV rows `[K0(128)|K1(128)|V0(128)|V1(128)|4 fp32 power-of-2 scales]`."""
    lut = reference_fp8_e4m3fn_lut_f32()
    # Valid non-NaN FP8 E4M3FN byte codes (`(b & 0x7F) != 0x7F`):
    raw = rng.integers(0, 256, size=(s_kv, 512), dtype=np.uint8)
    nan_mask = (raw & np.uint8(0x7F)) == np.uint8(0x7F)
    raw[nan_mask] = np.uint8(0x7E)

    # Power-of-two FP32 scales `2^e` for `e in [-8, -2]`:
    exps = rng.integers(-8, -1, size=(s_kv, 4), dtype=np.int32)
    scales_u32 = ((exps + 127).astype(np.uint32)) << np.uint32(23)
    scales_f32 = scales_u32.view(np.float32)

    kv_u8 = np.zeros((s_kv, FP8_MQA_ROW_BYTES), dtype=np.uint8)
    kv_u8[:, :512] = raw
    kv_u8[:, 512:] = scales_f32.view(np.uint8).reshape(s_kv, 16)

    # Also return exact float64 dequantized K and V `[s_kv, 256]` for numerical cross-check:
    vals_f64 = lut[raw].astype(np.float64)
    sc_f64 = scales_f32.astype(np.float64)
    k_f64 = np.concatenate(
        [vals_f64[:, 0:128] * sc_f64[:, 0:1], vals_f64[:, 128:256] * sc_f64[:, 1:2]],
        axis=1,
    )
    v_f64 = np.concatenate(
        [vals_f64[:, 256:384] * sc_f64[:, 2:3], vals_f64[:, 384:512] * sc_f64[:, 3:4]],
        axis=1,
    )
    return kv_u8, k_f64, v_f64


def _pack_indexer_paged_k_cache(
    rng: np.random.Generator,
    num_pages: int,
    page_size: int,
    *,
    extra_stride_bytes: int = 0,
    use_mx_scale: bool = False,
) -> np.ndarray:
    """Build planar paged FP8 indexer cache `[num_pages, page_stride_bytes]` (`uint8`)."""
    payload_bytes = page_size * INDEXER_FP8_ROW_BYTES
    stride_bytes = payload_bytes + extra_stride_bytes
    buf = rng.integers(0, 256, size=(num_pages, stride_bytes), dtype=np.uint8)

    fp8_plane = rng.integers(0, 256, size=(num_pages, page_size * INDEXER_HEAD_DIM), dtype=np.uint8)
    fp8_plane[(fp8_plane & np.uint8(0x7F)) == np.uint8(0x7F)] = np.uint8(0x38)
    buf[:, : page_size * INDEXER_HEAD_DIM] = fp8_plane

    exps = rng.integers(-7, 2, size=(num_pages, page_size), dtype=np.int32)
    biased = (exps + 127).astype(np.uint32)
    if use_mx_scale:
        words = biased | (biased << 8) | (biased << 16) | (biased << 24)
    else:
        words = biased << np.uint32(23)
    buf[:, page_size * INDEXER_HEAD_DIM : payload_bytes] = words.view(np.uint8).reshape(
        num_pages, page_size * 4
    )
    return buf


class TestCand6SM121DsaAndIndexer(unittest.TestCase):
    _TMP_DIR: tempfile.TemporaryDirectory[str] | None = None
    _LIB: ctypes.CDLL | None = None

    @classmethod
    def setUpClass(cls) -> None:
        cls._TMP_DIR = tempfile.TemporaryDirectory()
        tmp = Path(cls._TMP_DIR.name)
        cpp_path = tmp / "cand6_sm121_dsa_proof.cpp"
        so_path = tmp / "libcand6_sm121_dsa_proof.so"
        cpp_path.write_text(_CAND6_HOST_HARNESS_CPP, encoding="utf-8")

        subprocess.run(
            [
                "clang++",
                "-O2",
                "-std=c++17",
                "-ffp-contract=off",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{CSRC_DIR}",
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
        ci64 = ctypes.c_int64
        cf = ctypes.c_float

        lib.host_eval_fp8_lut_f32.argtypes = [vp]
        lib.host_eval_fp8_lut_f32.restype = None
        lib.host_eval_f32_to_bf16_rn.argtypes = [vp, vp, ci]
        lib.host_eval_f32_to_bf16_rn.restype = None
        lib.host_eval_f32_to_ord_u32.argtypes = [vp, vp, ci]
        lib.host_eval_f32_to_ord_u32.restype = None

        lib.host_brute_force_indexer_reference.argtypes = [
            vp, ci64, ci64, vp, ci64,
            vp, ci, ci, ci64, ci,
            vp, ci, ci64, ci,
            vp, vp, ci,
            vp, ci, vp, vp,
            vp, ci64, vp,
            ci, ci, ci, ci,
        ]
        lib.host_brute_force_indexer_reference.restype = ci

        lib.host_simulate_sm121_indexer_kpool_blockmax.argtypes = [
            vp, ci64, ci64, vp, ci64,
            vp, ci, ci, ci64, ci,
            vp, ci, ci64, ci,
            vp, vp, ci,
            vp, ci, vp, vp,
            vp, ci64, vp, vp,
            ci, ci, ci, ci, ci, ci, ci,
        ]
        lib.host_simulate_sm121_indexer_kpool_blockmax.restype = ci

        lib.host_simulate_sm121_sparse_mqa.argtypes = [
            vp, ci64, ci64,
            vp, ci64, ci64,
            vp, ci64, vp,
            vp, ci64, ci64,
            vp, vp, ci64, ci64,
            ci, ci, ci, cf, ci, ci, ci,
        ]
        lib.host_simulate_sm121_sparse_mqa.restype = ci
        cls._LIB = lib

    @classmethod
    def tearDownClass(cls) -> None:
        cls._LIB = None
        if cls._TMP_DIR is not None:
            cls._TMP_DIR.cleanup()
            cls._TMP_DIR = None

    def test_fp8_e4m3fn_bf16_rne_and_ord_u32_bijection_zero_ulp(self) -> None:
        """Prove 0-ULP equivalence of `dsa_fp8_e4m3fn_to_f32`, `dsa_f32_to_bf16_rn`, and `dsa_f32_to_ord_u32`."""
        assert self._LIB is not None

        # 1) All 256 byte values of OCP `float8_e4m3fn` vs PyTorch `torch.float8_e4m3fn`:
        cpp_lut = np.zeros((256,), dtype=np.float32)
        self._LIB.host_eval_fp8_lut_f32(cpp_lut.ctypes.data)
        py_lut = reference_fp8_e4m3fn_lut_f32()
        torch_lut = (
            torch.arange(256, dtype=torch.uint8)
            .view(torch.float8_e4m3fn)
            .to(torch.float32)
            .numpy()
        )
        # Finite entries (254 codes; 0x7F and 0xFF are NaN):
        finite_codes = [b for b in range(256) if (b & 0x7F) != 0x7F]
        np.testing.assert_array_equal(
            cpp_lut[finite_codes].view(np.uint32),
            torch_lut[finite_codes].view(np.uint32),
        )
        np.testing.assert_array_equal(
            cpp_lut[finite_codes].view(np.uint32),
            py_lut[finite_codes].view(np.uint32),
        )
        self.assertTrue(np.isnan(cpp_lut[0x7F]))
        self.assertTrue(np.isnan(cpp_lut[0xFF]))

        # 2) BF16 round-to-nearest-even vs PyTorch `.to(torch.bfloat16)`:
        rng = np.random.default_rng(2026122961)
        specials = np.array(
            [
                -np.inf,
                -3.38953139e38,
                -1.0,
                -0.0,
                +0.0,
                1.0,
                1.0 + 2.0**-8,      # exact midpoint -> round to even!
                1.0 + 3.0 * 2.0**-8,  # exact midpoint -> round to even!
                3.38953139e38,
                np.inf,
            ],
            dtype=np.float32,
        )
        rand_f32 = rng.standard_normal(8192).astype(np.float32) * 17.5
        test_f32 = np.concatenate([specials, rand_f32])
        cpp_bf16 = np.zeros((test_f32.shape[0],), dtype=np.uint16)
        self._LIB.host_eval_f32_to_bf16_rn(test_f32.ctypes.data, cpp_bf16.ctypes.data, test_f32.shape[0])
        torch_bf16 = torch.from_numpy(test_f32).to(torch.bfloat16).view(torch.uint16).numpy()
        np.testing.assert_array_equal(cpp_bf16, torch_bf16)
        np.testing.assert_array_equal(cpp_bf16, reference_f32_to_bf16_u16_rne(test_f32))

        # 3) Order-preserving `dsa_f32_to_ord_u32` bijection (`-0.0f == +0.0f` canonicalized):
        ordered_f32 = np.array(
            [-np.inf, -3.4028235e38, -100.0, -1e-30, -1e-45, -0.0, +0.0, 1e-45, 1e-30, 100.0, 3.4028235e38, np.inf],
            dtype=np.float32,
        )
        ord_u32 = np.zeros((ordered_f32.shape[0],), dtype=np.uint32)
        self._LIB.host_eval_f32_to_ord_u32(ordered_f32.ctypes.data, ord_u32.ctypes.data, ordered_f32.shape[0])
        self.assertEqual(int(ord_u32[0]), 0x007FFFFF)  # -inf == kDsaOrdNegInf
        self.assertGreater(int(ord_u32[1]), 0x007FFFFF)
        self.assertEqual(int(ord_u32[5]), int(ord_u32[6]))  # -0.0f and +0.0f tie identically!
        for i in range(len(ordered_f32) - 1):
            if i == 5:
                continue
            self.assertLess(int(ord_u32[i]), int(ord_u32[i + 1]))

    def test_indexer_blockmax32_and_kpool_multirow_zero_ulp_vs_bruteforce(self) -> None:
        """Prove 100% 0-ULP top-2048 set, ascending order, & tie-break equivalence across seq_len={2048,4096,33000,131072} and row_group={1,3,4}."""
        assert self._LIB is not None
        rng = np.random.default_rng(2026122962)
        topk = 2048
        h_q = 8

        # A) Core required matrix: `seq_len in {2048, 4096, 33000, 131072}` x `row_group in {1, 3, 4}`:
        page_size = 64
        max_seq = 131072
        num_pages = (max_seq // page_size) + 64
        extra_stride = 528  # simulates packed hybrid `[MQA 528B | Indexer 132B]` non-compact block stride!
        k_cache = _pack_indexer_paged_k_cache(
            rng, num_pages, page_size, extra_stride_bytes=extra_stride, use_mx_scale=False
        )
        page_stride_bytes = int(k_cache.shape[1])

        for base_seq_len in (2048, 4096, 33000, 131072):
            # Build a 2-request MTP verify batch of `M = 6` rows (e.g. 2 requests x 3 MTP tokens, OR tested across rg=1,3,4):
            # Request 0 has causal lengths `[base_seq_len - 2, base_seq_len - 1, base_seq_len]`;
            # Request 1 has causal lengths `[max(1, base_seq_len - 17), max(1, base_seq_len - 16), max(1, base_seq_len - 15)]`!
            # Note: under `rg = 4`, row-block 0 (`rows 0..3`) straddles Request 0 (`0..2`) and Request 1 (`3`),
            # exercising BOTH the `same_k` fast path (`rg = 3`) AND the `!same_k` `loaded_page` dedup path (`rg = 4`)!
            m_rows = 6
            table_width = (base_seq_len + page_size - 1) // page_size
            req0_pages = rng.permutation(num_pages)[:table_width].astype(np.int32)
            req1_pages = rng.permutation(num_pages)[:table_width].astype(np.int32)
            block_table = np.stack(
                [req0_pages, req0_pages, req0_pages, req1_pages, req1_pages, req1_pages],
                axis=0,
            )
            seq_lens = np.array(
                [
                    max(1, base_seq_len - 2),
                    max(1, base_seq_len - 1),
                    base_seq_len,
                    max(1, base_seq_len - 17),
                    max(1, base_seq_len - 16),
                    max(1, base_seq_len - 15),
                ],
                dtype=np.int32,
            )

            q_fp8 = rng.integers(0, 256, size=(m_rows, h_q, INDEXER_HEAD_DIM), dtype=np.uint8)
            q_fp8[(q_fp8 & np.uint8(0x7F)) == np.uint8(0x7F)] = np.uint8(0x30)
            # Include BOTH positive and negative head weights (matching `MistralLarge5Indexer.wk_weights_proj`):
            weights = rng.uniform(-0.25, 0.45, size=(m_rows, h_q)).astype(np.float32)

            ref_topk = np.full((m_rows, topk), -2, dtype=np.int32)
            ref_scores = np.full((m_rows, base_seq_len), -np.inf, dtype=np.float32)
            rc_ref = self._LIB.host_brute_force_indexer_reference(
                q_fp8.ctypes.data,
                h_q * INDEXER_HEAD_DIM,
                INDEXER_HEAD_DIM,
                weights.ctypes.data,
                h_q,
                k_cache.ctypes.data,
                num_pages,
                page_size,
                page_stride_bytes,
                0,
                block_table.ctypes.data,
                m_rows,
                table_width,
                table_width,
                seq_lens.ctypes.data,
                0,
                1,
                0,
                0,
                0,
                0,
                ref_topk.ctypes.data,
                topk,
                ref_scores.ctypes.data,
                m_rows,
                h_q,
                topk,
                base_seq_len,
            )
            self.assertEqual(rc_ref, 0)

            sb_loads_by_rg: dict[int, int] = {}
            for rg in (1, 3, 4):
                got_topk = np.full((m_rows, topk), -2, dtype=np.int32)
                got_scores = np.full((m_rows, base_seq_len), -np.inf, dtype=np.float32)
                sb_loads = ctypes.c_int64(0)
                rc = self._LIB.host_simulate_sm121_indexer_kpool_blockmax(
                    q_fp8.ctypes.data,
                    h_q * INDEXER_HEAD_DIM,
                    INDEXER_HEAD_DIM,
                    weights.ctypes.data,
                    h_q,
                    k_cache.ctypes.data,
                    num_pages,
                    page_size,
                    page_stride_bytes,
                    0,
                    block_table.ctypes.data,
                    m_rows,
                    table_width,
                    table_width,
                    seq_lens.ctypes.data,
                    0,
                    1,
                    0,
                    0,
                    0,
                    0,
                    got_topk.ctypes.data,
                    topk,
                    got_scores.ctypes.data,
                    ctypes.byref(sb_loads),
                    m_rows,
                    h_q,
                    topk,
                    base_seq_len,
                    rg,
                    32768,
                    0,
                )
                self.assertEqual(rc, 0)
                sb_loads_by_rg[rg] = int(sb_loads.value)

                # 1) 0-ULP FP32 score identity across every single visible & masked position:
                np.testing.assert_array_equal(
                    got_scores.view(np.uint32),
                    ref_scores.view(np.uint32),
                    err_msg=f"0-ULP score mismatch at seq_len={base_seq_len}, row_group={rg}",
                )
                # 2) 0-ULP top-2048 index & tie-break identity:
                np.testing.assert_array_equal(
                    got_topk,
                    ref_topk,
                    err_msg=f"0-ULP top-2048 mismatch at seq_len={base_seq_len}, row_group={rg}",
                )
                # 3) Verify winners are strictly ascending and bounded by `[0, seq_lens[m])`:
                for m in range(m_rows):
                    valid_n = min(int(seq_lens[m]), topk)
                    valid_part = got_topk[m, :valid_n]
                    self.assertTrue(np.all(valid_part >= 0) and np.all(valid_part < seq_lens[m]))
                    self.assertTrue(np.all(np.diff(valid_part) > 0))
                    np.testing.assert_array_equal(
                        got_topk[m, valid_n:],
                        np.full((topk - valid_n,), -1, dtype=np.int32),
                    )

            # Prove `row_group = 3` (`2 x 3` aligned requests) reads `KPool` 3x fewer times than `row_group = 1`!
            self.assertLessEqual(sb_loads_by_rg[3] * 3, sb_loads_by_rg[1] + 4)

        # B) Prove `row_group = 4` (`1 x 4` MTP=3 verify) reads `KPool` 4x fewer times than `row_group = 1`,
        #    and test sub-batch `m_tile` row-tiling + `use_mx_scale = 1` + `page_size = 256`:
        ps256 = 256
        seq_mtp3 = 33000
        np256 = (seq_mtp3 + ps256 - 1) // ps256 + 4
        k_cache_mx = _pack_indexer_paged_k_cache(rng, np256, ps256, use_mx_scale=True)
        tw256 = (seq_mtp3 + ps256 - 1) // ps256
        bt_1x4 = np.tile(rng.permutation(np256)[:tw256].astype(np.int32), (8, 1))
        # Request 0 (rows 0..3) and Request 1 (rows 4..7):
        bt_1x4[4:8] = np.tile(rng.permutation(np256)[:tw256].astype(np.int32), (4, 1))
        sl_2x4 = np.array(
            [32997, 32998, 32999, 33000, 32766, 32767, 32768, 32769],
            dtype=np.int32,
        )  # straddles exact 32768/32769 BlockMax-32 threshold inside one batch!
        q_2x4 = rng.integers(0, 250, size=(8, h_q, INDEXER_HEAD_DIM), dtype=np.uint8)
        w_2x4 = rng.uniform(-0.1, 0.3, size=(8, h_q)).astype(np.float32)

        ref_2x4 = np.full((8, topk), -2, dtype=np.int32)
        self.assertEqual(
            self._LIB.host_brute_force_indexer_reference(
                q_2x4.ctypes.data, h_q * INDEXER_HEAD_DIM, INDEXER_HEAD_DIM,
                w_2x4.ctypes.data, h_q,
                k_cache_mx.ctypes.data, np256, ps256, int(k_cache_mx.shape[1]), 1,
                bt_1x4.ctypes.data, 8, tw256, tw256,
                sl_2x4.ctypes.data, 0, 1,
                0, 0, 0, 0,
                ref_2x4.ctypes.data, topk, 0,
                8, h_q, topk, seq_mtp3,
            ),
            0,
        )
        loads_rg1 = ctypes.c_int64(0)
        loads_rg4 = ctypes.c_int64(0)
        got_rg1 = np.full((8, topk), -2, dtype=np.int32)
        got_rg4 = np.full((8, topk), -2, dtype=np.int32)
        for rg_cur, out_cur, ld_cur, tile_ov in ((1, got_rg1, loads_rg1, 0), (4, got_rg4, loads_rg4, 4)):
            self.assertEqual(
                self._LIB.host_simulate_sm121_indexer_kpool_blockmax(
                    q_2x4.ctypes.data, h_q * INDEXER_HEAD_DIM, INDEXER_HEAD_DIM,
                    w_2x4.ctypes.data, h_q,
                    k_cache_mx.ctypes.data, np256, ps256, int(k_cache_mx.shape[1]), 1,
                    bt_1x4.ctypes.data, 8, tw256, tw256,
                    sl_2x4.ctypes.data, 0, 1,
                    0, 0, 0, 0,
                    out_cur.ctypes.data, topk, 0, ctypes.byref(ld_cur),
                    8, h_q, topk, seq_mtp3, rg_cur, 32768, tile_ov,
                ),
                0,
            )
        np.testing.assert_array_equal(got_rg1, ref_2x4)
        np.testing.assert_array_equal(got_rg4, ref_2x4)
        # Exact analytical KPool superblock load counts:
        # - Req 0 (`32997..33000`): all 4 rows span `1032` superblocks -> rg=1 loads `4 * 1032 = 4128`, rg=4 loads `1032` (exact 4x!)
        # - Req 1 (`32766..32769`): rows 4..6 span `1024` superblocks, row 7 (`32769`) spans `1025` -> rg=1 loads `3*1024 + 1025 = 4097`, rg=4 loads `1025`!
        self.assertEqual(int(loads_rg1.value), 4 * 1032 + 3 * 1024 + 1025)
        self.assertEqual(int(loads_rg4.value), 1032 + 1025)

        # C) Adversarial Exact Float Tie Stress Suite (`seq_len = 131072`, `BlockMax-32` active!)
        #    - Row 0: ALL 131,072 tokens share the EXACT same physical page repeated -> periodic 64-token
        #      exact float ties across 2,048 identical pages (`2,048`-way exact float ties at every score level!)
        #    - Row 1: Constant identical key across all 131,072 tokens (`131,072`-way tie -> MUST pick `{0..2047}`)
        #    - Row 2: `-0.0f` vs `+0.0f` ties (all `dot <= 0` so `relu(dot) == 0.0f`, mixed `±0.0f` scales -> MUST pick `{0..2047}`)
        #    - Row 3: Empty / padded row `seq_len = 0` (`-> all -1`), Row 4: `seq_len = 33` (`-> {0..32} + -1`).
        tie_pages = 4
        tie_cache = np.zeros((tie_pages, page_size * INDEXER_FP8_ROW_BYTES), dtype=np.uint8)
        # Page 0: random keys (repeated 2,048 times -> 2,048-way exact ties across 131,072 tokens!):
        p0_fp8 = rng.integers(1, 120, size=(page_size, INDEXER_HEAD_DIM), dtype=np.uint8)
        tie_cache[0, : page_size * INDEXER_HEAD_DIM] = p0_fp8.reshape(-1)
        tie_cache[0, page_size * INDEXER_HEAD_DIM :] = np.full((page_size,), 1.0, dtype=np.float32).view(np.uint8)
        # Page 1: all 64 keys identical (`0x38` = 1.0f, scale = 1.0f) -> 131,072-way constant tie!
        tie_cache[1, : page_size * INDEXER_HEAD_DIM] = np.uint8(0x38)
        tie_cache[1, page_size * INDEXER_HEAD_DIM :] = np.full((page_size,), 1.0, dtype=np.float32).view(np.uint8)
        # Page 2: all negative keys (`0xB8` = -1.0f) with alternating `-1.0f` and `+1.0f` scale signs so `0.0f * (-1.0f) = -0.0f` vs `+0.0f`!
        tie_cache[2, : page_size * INDEXER_HEAD_DIM] = np.uint8(0xB8)
        alt_scales = np.where((np.arange(page_size) & 1) == 0, -0.0, +0.0).astype(np.float32)
        tie_cache[2, page_size * INDEXER_HEAD_DIM :] = alt_scales.view(np.uint8)

        tw_tie = 131072 // page_size  # 2048
        bt_tie = np.zeros((5, tw_tie), dtype=np.int32)
        bt_tie[0, :] = 0
        bt_tie[1, :] = 1
        bt_tie[2, :] = 2
        bt_tie[3, :] = 0
        bt_tie[4, :] = 0
        sl_tie = np.array([131072, 131072, 131072, 0, 33], dtype=np.int32)

        q_tie = np.full((5, h_q, INDEXER_HEAD_DIM), 0x38, dtype=np.uint8)  # +1.0f everywhere -> dot with Page 2 is -128 -> relu = 0.0f!
        q_tie[0] = rng.integers(1, 120, size=(h_q, INDEXER_HEAD_DIM), dtype=np.uint8)
        w_tie = np.full((5, h_q), 0.125, dtype=np.float32)

        ref_tie = np.full((5, topk), -2, dtype=np.int32)
        self._LIB.host_brute_force_indexer_reference(
            q_tie.ctypes.data, h_q * INDEXER_HEAD_DIM, INDEXER_HEAD_DIM,
            w_tie.ctypes.data, h_q,
            tie_cache.ctypes.data, tie_pages, page_size, int(tie_cache.shape[1]), 0,
            bt_tie.ctypes.data, 5, tw_tie, tw_tie,
            sl_tie.ctypes.data, 0, 1,
            0, 0, 0, 0,
            ref_tie.ctypes.data, topk, 0,
            5, h_q, topk, 131072,
        )
        # Confirm Row 1 (131,072-way constant positive tie) and Row 2 (131,072-way -0.0/+0.0 tie) select exact `[0..2047]`:
        np.testing.assert_array_equal(ref_tie[1], np.arange(topk, dtype=np.int32))
        np.testing.assert_array_equal(ref_tie[2], np.arange(topk, dtype=np.int32))
        np.testing.assert_array_equal(ref_tie[3], np.full((topk,), -1, dtype=np.int32))
        np.testing.assert_array_equal(ref_tie[4, :33], np.arange(33, dtype=np.int32))
        np.testing.assert_array_equal(ref_tie[4, 33:], np.full((topk - 33,), -1, dtype=np.int32))

        for rg in (1, 3, 4):
            got_tie = np.full((5, topk), -2, dtype=np.int32)
            self.assertEqual(
                self._LIB.host_simulate_sm121_indexer_kpool_blockmax(
                    q_tie.ctypes.data, h_q * INDEXER_HEAD_DIM, INDEXER_HEAD_DIM,
                    w_tie.ctypes.data, h_q,
                    tie_cache.ctypes.data, tie_pages, page_size, int(tie_cache.shape[1]), 0,
                    bt_tie.ctypes.data, 5, tw_tie, tw_tie,
                    sl_tie.ctypes.data, 0, 1,
                    0, 0, 0, 0,
                    got_tie.ctypes.data, topk, 0, 0,
                    5, h_q, topk, 131072, rg, 32768, 0,
                ),
                0,
            )
            np.testing.assert_array_equal(got_tie, ref_tie, err_msg=f"Adversarial tie failed at rg={rg}")

        # D) Prefill multi-request chunk `cu_seq_lens` / `cu_seqlen_ks` / `cu_seqlen_ke` binary-search proof
        #    (including a 0-length dummy request slot at req 0 and a 33,000-token request at req 1!):
        cu_seq_lens = np.array([0, 0, 33000, 37096], dtype=np.int32)  # 3 reqs: 0 tok, 33000 tok, 4096 tok
        bt_pf = np.zeros((3, (33000 + page_size - 1) // page_size), dtype=np.int32)
        bt_pf[1, :] = rng.permutation(num_pages)[: bt_pf.shape[1]].astype(np.int32)
        bt_pf[2, : 4096 // page_size] = rng.permutation(num_pages)[: 4096 // page_size].astype(np.int32)
        # 5 prefill query tokens: 3 at tail of req 1 (`32998..33000`), 2 at tail of req 2 (`4095..4096`):
        ks_pf = np.array([0, 0, 0, 33000, 33000], dtype=np.int32)
        ke_pf = np.array([32998, 32999, 33000, 33000 + 4095, 33000 + 4096], dtype=np.int32)
        q_pf = rng.integers(1, 200, size=(5, h_q, INDEXER_HEAD_DIM), dtype=np.uint8)
        w_pf = rng.uniform(-0.2, 0.3, size=(5, h_q)).astype(np.float32)

        ref_pf = np.full((5, topk), -2, dtype=np.int32)
        got_pf = np.full((5, topk), -2, dtype=np.int32)
        self.assertEqual(
            self._LIB.host_brute_force_indexer_reference(
                q_pf.ctypes.data, h_q * INDEXER_HEAD_DIM, INDEXER_HEAD_DIM,
                w_pf.ctypes.data, h_q,
                k_cache.ctypes.data, num_pages, page_size, page_stride_bytes, 0,
                bt_pf.ctypes.data, 3, bt_pf.shape[1], bt_pf.shape[1],
                0, 0, 1,
                cu_seq_lens.ctypes.data, 3, ks_pf.ctypes.data, ke_pf.ctypes.data,
                ref_pf.ctypes.data, topk, 0,
                5, h_q, topk, 33000,
            ),
            0,
        )
        self.assertEqual(
            self._LIB.host_simulate_sm121_indexer_kpool_blockmax(
                q_pf.ctypes.data, h_q * INDEXER_HEAD_DIM, INDEXER_HEAD_DIM,
                w_pf.ctypes.data, h_q,
                k_cache.ctypes.data, num_pages, page_size, page_stride_bytes, 0,
                bt_pf.ctypes.data, 3, bt_pf.shape[1], bt_pf.shape[1],
                0, 0, 1,
                cu_seq_lens.ctypes.data, 3, ks_pf.ctypes.data, ke_pf.ctypes.data,
                got_pf.ctypes.data, topk, 0, 0,
                5, h_q, topk, 33000, 4, 32768, 0,
            ),
            0,
        )
        np.testing.assert_array_equal(got_pf, ref_pf)

    def test_sparse_mqa_fixed_64x2_segment_tree_zero_ulp_batch_invariance(self) -> None:
        """Prove strict 0-ULP batch invariance (`M=1` multi-split decode vs `M=3`, `M=16`, `M=48` 1-CTA extend) across TP=3 (11 heads) & TP=4 (8 heads) for FP8 & BF16 KV."""
        assert self._LIB is not None
        rng = np.random.default_rng(2026122963)

        s_kv = 4096
        index_topk = 2048
        sm_scale = MQA_HEAD_DIM**-0.5

        kv_fp8, k_fp8_f64, v_fp8_f64 = _pack_fp8_ds_mla_rows(rng, s_kv)
        kv_bf16_f32 = rng.standard_normal((s_kv, 2 * MQA_HEAD_DIM)).astype(np.float32) * 0.5
        kv_bf16_u16 = reference_f32_to_bf16_u16_rne(kv_bf16_f32)
        kv_bf16_f64 = reference_bf16_u16_to_f32(kv_bf16_u16).astype(np.float64)

        # Test TP=4 (`8` Q heads), TP=3 (`11` Q heads, with head 10 zero-padded as on the rotated light shard!), and TP=1 (`32` Q heads = 2 head blocks):
        for h_q, zero_last_head in ((8, False), (11, False), (11, True), (32, False)):
            for is_fp8 in (True, False):
                # 3 distinct probe query cases:
                # - Probe 0: full `topk = 2048` valid indices (all 16 segments of 128 keys active)
                # - Probe 1: partial `topk_length = 705` (5 full segments + 1 partial 65-key segment across 2 chunks) + `-1` masked holes
                # - Probe 2: empty `topk_length = 0` (`out == 0`, `lse == +inf`, `max_logits == -inf`)
                probe_q_f32 = rng.standard_normal((3, h_q, MQA_HEAD_DIM)).astype(np.float32) * 0.6
                if zero_last_head:
                    probe_q_f32[:, -1, :] = 0.0
                probe_q_u16 = reference_f32_to_bf16_u16_rne(probe_q_f32)

                probe_indices = np.zeros((3, index_topk), dtype=np.int32)
                probe_indices[0] = np.sort(rng.choice(s_kv, size=index_topk, replace=False)).astype(np.int32)
                probe_indices[1] = rng.integers(0, s_kv, size=index_topk, dtype=np.int32)
                probe_indices[1, 17::29] = -1          # masked `-1` holes
                probe_indices[1, 31::53] = s_kv + 99   # out-of-range masked entries
                probe_indices[2] = -1
                probe_tl = np.array([2048, 705, 0], dtype=np.int32)

                kv_ptr = kv_fp8.ctypes.data if is_fp8 else kv_bf16_u16.ctypes.data
                kv_stride_bytes = FP8_MQA_ROW_BYTES if is_fp8 else (2 * MQA_HEAD_DIM * 2)

                for probe_id in range(3):
                    # 1) Baseline: `M = 1` multi-CTA 16-split `decode` (`schedule_mode = 1`):
                    q_m1 = probe_q_u16[probe_id : probe_id + 1].copy()
                    idx_m1 = probe_indices[probe_id : probe_id + 1].copy()
                    tl_m1 = probe_tl[probe_id : probe_id + 1].copy()
                    out_m1 = np.full((1, h_q, MQA_HEAD_DIM), 0x7FC0, dtype=np.uint16)
                    max_m1 = np.zeros((1, h_q), dtype=np.float32)
                    lse_m1 = np.zeros((1, h_q), dtype=np.float32)

                    rc_m1 = self._LIB.host_simulate_sm121_sparse_mqa(
                        q_m1.ctypes.data,
                        h_q * MQA_HEAD_DIM,
                        MQA_HEAD_DIM,
                        kv_ptr,
                        kv_stride_bytes,
                        s_kv,
                        idx_m1.ctypes.data,
                        index_topk,
                        tl_m1.ctypes.data,
                        out_m1.ctypes.data,
                        h_q * MQA_HEAD_DIM,
                        MQA_HEAD_DIM,
                        max_m1.ctypes.data,
                        lse_m1.ctypes.data,
                        h_q,
                        1,
                        1,
                        h_q,
                        index_topk,
                        ctypes.c_float(sm_scale),
                        1 if is_fp8 else 0,
                        1,  # force multi-CTA split-I decode
                        7,
                    )
                    self.assertEqual(rc_m1, 0)

                    if probe_id == 2:
                        # Empty row contract (`MLADCPManager`): `out == 0`, `lse == +inf`, `max_logits == -inf`:
                        np.testing.assert_array_equal(out_m1, np.zeros_like(out_m1))
                        self.assertTrue(np.all(np.isposinf(lse_m1)))
                        self.assertTrue(np.all(np.isneginf(max_m1)))
                    else:
                        # Numerical cross-check against float64 exact softmax attention (`< 1e-2` BF16 tolerance):
                        q_f64 = reference_bf16_u16_to_f32(q_m1[0]).astype(np.float64)
                        eff_len = int(tl_m1[0])
                        sel = idx_m1[0, :eff_len]
                        valid = (sel >= 0) & (sel < s_kv)
                        valid_rows = sel[valid]
                        k_ref = k_fp8_f64[valid_rows] if is_fp8 else kv_bf16_f64[valid_rows, :MQA_HEAD_DIM]
                        v_ref = v_fp8_f64[valid_rows] if is_fp8 else kv_bf16_f64[valid_rows, MQA_HEAD_DIM:]
                        logits_f64 = (q_f64 @ k_ref.T) * sm_scale
                        logits_shift = logits_f64 - logits_f64.max(axis=1, keepdims=True)
                        probs_f64 = np.exp(logits_shift)
                        probs_f64 /= probs_f64.sum(axis=1, keepdims=True)
                        out_ref_f64 = probs_f64 @ v_ref
                        out_got_f64 = reference_bf16_u16_to_f32(out_m1[0]).astype(np.float64)
                        np.testing.assert_allclose(out_got_f64, out_ref_f64, rtol=1.5e-2, atol=1.5e-2)

                    # 2) Compare `M = 1` multi-split `decode` against `M in {3, 16, 48}` 1-CTA `extend`
                    #    (AND `M = 3` auto/split `decode`, plus strided `qkv` view on `M = 16`!):
                    for m_batch, sched_mode in ((3, 1), (3, 2), (16, 2), (48, 2)):
                        # Embed the probe row at 3 different positions `[0, m_batch // 2, m_batch - 1]`
                        # surrounded by noisy high-magnitude random neighbor rows:
                        slots = sorted({0, m_batch // 2, m_batch - 1})
                        # Simulate packed `[Q | K | V]` non-contiguous token stride on `M = 16`:
                        pad_cols = (2 * MQA_HEAD_DIM) if m_batch == 16 else 0
                        q_stride_tok = h_q * MQA_HEAD_DIM + pad_cols
                        q_packed = reference_f32_to_bf16_u16_rne(
                            (rng.standard_normal((m_batch, q_stride_tok)).astype(np.float32)) * 4.0
                        )
                        idx_batch = rng.integers(-1, s_kv + 5, size=(m_batch, index_topk), dtype=np.int32)
                        tl_batch = rng.integers(0, index_topk + 1, size=(m_batch,), dtype=np.int32)

                        for sl in slots:
                            q_packed[sl, : h_q * MQA_HEAD_DIM] = q_m1[0].reshape(-1)
                            idx_batch[sl] = idx_m1[0]
                            tl_batch[sl] = tl_m1[0]

                        out_b = np.full((m_batch, h_q, MQA_HEAD_DIM), 0xDEAD, dtype=np.uint16)
                        max_b = np.zeros((m_batch, h_q), dtype=np.float32)
                        lse_b = np.zeros((m_batch, h_q), dtype=np.float32)

                        rc_b = self._LIB.host_simulate_sm121_sparse_mqa(
                            q_packed.ctypes.data,
                            q_stride_tok,
                            MQA_HEAD_DIM,
                            kv_ptr,
                            kv_stride_bytes,
                            s_kv,
                            idx_batch.ctypes.data,
                            index_topk,
                            tl_batch.ctypes.data,
                            out_b.ctypes.data,
                            h_q * MQA_HEAD_DIM,
                            MQA_HEAD_DIM,
                            max_b.ctypes.data,
                            lse_b.ctypes.data,
                            h_q,
                            1,
                            m_batch,
                            h_q,
                            index_topk,
                            ctypes.c_float(sm_scale),
                            1 if is_fp8 else 0,
                            sched_mode,
                            7,
                        )
                        self.assertEqual(rc_b, 0)

                        for sl in slots:
                            np.testing.assert_array_equal(
                                out_b[sl],
                                out_m1[0],
                                err_msg=(
                                    f"0-ULP BF16 batch-invariance violation at h_q={h_q}, "
                                    f"is_fp8={is_fp8}, probe={probe_id}, M={m_batch}, sched={sched_mode}, slot={sl}"
                                ),
                            )
                            np.testing.assert_array_equal(
                                lse_b[sl].view(np.uint32),
                                lse_m1[0].view(np.uint32),
                                err_msg=f"0-ULP LSE mismatch at h_q={h_q}, is_fp8={is_fp8}, M={m_batch}",
                            )
                            np.testing.assert_array_equal(
                                max_b[sl].view(np.uint32),
                                max_m1[0].view(np.uint32),
                                err_msg=f"0-ULP max_logits mismatch at h_q={h_q}, is_fp8={is_fp8}, M={m_batch}",
                            )

    def test_sm121_dsa_runtime_hooks_env_gates_fallbacks_and_dockerfile(self) -> None:
        """Verify `spark_nemochonk.sm121_dsa` env gates, ABI dispatch, automatic fallbacks, `plugin.py`, and `Dockerfile`."""
        # 1) Static inspection of `csrc/sm121_dsa_indexer.cu`, `docker/Dockerfile`, `plugin.py`, and `config/cluster.json`:
        cu_src = (CSRC_DIR / "sm121_dsa_indexer.cu").read_text(encoding="utf-8")
        cuh_src = (CSRC_DIR / "sm121_dsa_common.cuh").read_text(encoding="utf-8")
        self.assertIn("christopherowen/spark-ds41f", cu_src)
        self.assertIn("christopherowen/spark-ds41f", cuh_src)
        # SM121 score kernel uses a warp-converged shuffle max (hardware `redux.sync`
        # stalled on GB10 in the per-row BlockMax-32 branch); retain the documented lineage.
        self.assertIn("SM121/GB10 hardware stalls in `redux.sync.max.u32`", cu_src)
        self.assertIn("__shfl_xor_sync", cu_src)
        self.assertIn("cp.async.cg.shared.global", cu_src)
        self.assertIn("__launch_bounds__(kIndexerScoreThreads, 3)", cu_src)
        self.assertIn("sm121_dsa_abi_version", cu_src)

        dockerfile_txt = (REPO_ROOT / "docker" / "Dockerfile").read_text(encoding="utf-8")
        self.assertIn("sm121_dsa_indexer.cu", dockerfile_txt)
        self.assertIn("/opt/spark-nemochonk/libsm121_dsa_indexer.so", dockerfile_txt)
        self.assertIn("-arch=sm_121", dockerfile_txt)
        self.assertIn("sm121_dsa_abi_version() == 2", dockerfile_txt)

        plugin_txt = (PKG_SRC / "spark_nemochonk" / "plugin.py").read_text(encoding="utf-8")
        self.assertIn("install_sm121_dsa_hooks", plugin_txt)

        cluster_doc = json.loads((REPO_ROOT / "config" / "cluster.json").read_text(encoding="utf-8"))
        # Canonical default disabled the custom scalar-FP32 score kernel after
        # the 2026-12-31 Ring 1 arms isolated its depth-scaling prefill cost.
        self.assertEqual(cluster_doc["environment"]["VLLM_NEMOCHONK_SM121_INDEXER"], "0")
        self.assertEqual(cluster_doc["environment"]["VLLM_NEMOCHONK_SM121_SPARSE_MQA"], "1")

        # 2) Env gate toggles (`VLLM_NEMOCHONK_SM121_INDEXER` and `VLLM_NEMOCHONK_SM121_SPARSE_MQA`):
        saved_idx = os.environ.get("VLLM_NEMOCHONK_SM121_INDEXER")
        saved_mqa = os.environ.get("VLLM_NEMOCHONK_SM121_SPARSE_MQA")
        try:
            os.environ.pop("VLLM_NEMOCHONK_SM121_INDEXER", None)
            os.environ.pop("VLLM_NEMOCHONK_SM121_SPARSE_MQA", None)
            self.assertTrue(is_sm121_indexer_enabled())
            self.assertTrue(is_sm121_sparse_mqa_enabled())

            os.environ["VLLM_NEMOCHONK_SM121_INDEXER"] = "0"
            os.environ["VLLM_NEMOCHONK_SM121_SPARSE_MQA"] = "off"
            self.assertFalse(is_sm121_indexer_enabled())
            self.assertFalse(is_sm121_sparse_mqa_enabled())
        finally:
            if saved_idx is None:
                os.environ.pop("VLLM_NEMOCHONK_SM121_INDEXER", None)
            else:
                os.environ["VLLM_NEMOCHONK_SM121_INDEXER"] = saved_idx
            if saved_mqa is None:
                os.environ.pop("VLLM_NEMOCHONK_SM121_SPARSE_MQA", None)
            else:
                os.environ["VLLM_NEMOCHONK_SM121_SPARSE_MQA"] = saved_mqa

        # 3) Mocked library + CUDA-like proxy check for wrapper fallbacks & hook installation on CPU host:
        triton_calls: list[tuple[bool, int]] = []

        def fake_triton_fp8(q, kv, indices, sm_scale, attn_sink=None, topk_length=None, out=None, num_splits=None):
            triton_calls.append((True, int(q.shape[0])))
            out_t = out if out is not None else torch.zeros_like(q)
            return out_t, torch.zeros((q.shape[0], q.shape[1])), torch.zeros((q.shape[0], q.shape[1]))

        def fake_triton_bf16(q, kv, indices, sm_scale, attn_sink=None, topk_length=None, out=None, num_splits=None):
            triton_calls.append((False, int(q.shape[0])))
            out_t = out if out is not None else torch.zeros_like(q)
            return out_t, torch.zeros((q.shape[0], q.shape[1])), torch.zeros((q.shape[0], q.shape[1]))

        wrapped_fp8 = _make_sparse_mqa_wrapper(fake_triton_fp8, is_fp8=True)
        wrapped_bf16 = _make_sparse_mqa_wrapper(fake_triton_bf16, is_fp8=False)
        # Idempotent re-wrap check:
        self.assertIs(_make_sparse_mqa_wrapper(wrapped_fp8, is_fp8=True), wrapped_fp8)

        # CPU tensors automatically fall back cleanly to Triton without error:
        q_cpu = torch.zeros((3, 11, MQA_HEAD_DIM), dtype=torch.bfloat16)
        kv_cpu_fp8 = torch.zeros((64, 1, FP8_MQA_ROW_BYTES), dtype=torch.uint8)
        kv_cpu_bf16 = torch.zeros((64, 1, 2 * MQA_HEAD_DIM), dtype=torch.bfloat16)
        idx_cpu = torch.zeros((3, 1, 2048), dtype=torch.int32)
        prev_lib = _set_sm121_dsa_lib_for_testing(None)
        try:
            wrapped_fp8(q_cpu, kv_cpu_fp8, idx_cpu, MQA_HEAD_DIM**-0.5)
            wrapped_bf16(q_cpu, kv_cpu_bf16, idx_cpu, MQA_HEAD_DIM**-0.5)
            self.assertEqual(triton_calls, [(True, 3), (False, 3)])

            # Unsupported `attn_sink` or non-CUDA tensor returns `None` from `try_sm121_sparse_mqa_fwd`
            # and `False` from `try_sm121_dsa_indexer_from_metadata`:
            self.assertIsNone(
                try_sm121_sparse_mqa_fwd(
                    q_cpu, kv_cpu_fp8, idx_cpu, 0.0625, attn_sink=torch.zeros(11), is_fp8=True
                )
            )
            self.assertFalse(
                try_sm121_dsa_indexer_from_metadata(
                    q_fp8=torch.zeros((4, 8, 128), dtype=torch.uint8),
                    weights=torch.zeros((4, 8), dtype=torch.float32),
                    kv_cache=torch.zeros((16, 64, 132), dtype=torch.uint8),
                    metadata=SimpleNamespace(num_decode_tokens=4, num_decodes=1),
                    topk_indices_buffer=torch.zeros((4, 2048), dtype=torch.int32),
                    topk_tokens=2048,
                )
            )

            # Custom-op wrapper delegates cleanly to fallback when `k is not None` or on CPU:
            fallback_op_calls: list[int] = []

            def fake_sparse_attn_indexer_op(
                hidden_states,
                k_cache_prefix,
                kv_cache,
                q_fp8,
                k,
                weights,
                quant_block_size,
                scale_fmt,
                topk_tokens,
                head_dim,
                max_model_len,
                total_seq_lens,
                topk_indices_buffer,
            ):
                fallback_op_calls.append(int(q_fp8.shape[0]))

            wrapped_op = _make_sparse_attn_indexer_op_wrapper(fake_sparse_attn_indexer_op)
            wrapped_op(
                torch.zeros((4, 5632)),
                "model.layers.0.self_attn.indexer.k_cache",
                torch.zeros((16, 64, 132), dtype=torch.uint8),
                torch.zeros((4, 8, 128), dtype=torch.uint8),
                None,
                torch.zeros((4, 8), dtype=torch.float32),
                128,
                "ue8m0",
                2048,
                128,
                1048576,
                1048576,
                torch.zeros((4, 2048), dtype=torch.int32),
            )
            self.assertEqual(fallback_op_calls, [4])

            # Verify live `SparseMQAImpl` instance upgrade via `install_sm121_dsa_hooks(root=...)`:
            class SparseMQAImpl:
                def __init__(self):
                    self.is_fp8 = True
                    self.kernel = fake_triton_fp8
                    self.prefill_kernel = fake_triton_bf16

            fake_triton_fp8.__name__ = "triton_sparse_mqa_fp8_fwd"
            fake_triton_bf16.__name__ = "triton_sparse_mqa_fwd"
            fake_attn_mod = SimpleNamespace(impl=SparseMQAImpl())
            fake_root = SimpleNamespace(modules=lambda: [fake_attn_mod])
            self.assertTrue(install_sm121_dsa_hooks(root=fake_root))
            self.assertTrue(getattr(fake_attn_mod.impl.kernel, "_spark_nemochonk_sm121_mqa_wrapped", False))
            self.assertTrue(getattr(fake_attn_mod.impl.prefill_kernel, "_spark_nemochonk_sm121_mqa_wrapped", False))

            # Verify decode `row_group` selector (`MTP=3` 1x4 -> rg=4, `MTP=2` 8x3 -> rg=3, single 1x1 -> rg=1, ragged -> auto 0):
            self.assertEqual(sm121_dsa._choose_decode_row_group(1, 1), 1)
            self.assertEqual(sm121_dsa._choose_decode_row_group(1, 4), 4)
            self.assertEqual(sm121_dsa._choose_decode_row_group(4, 16), 4)
            self.assertEqual(sm121_dsa._choose_decode_row_group(8, 24), 3)
            self.assertEqual(sm121_dsa._choose_decode_row_group(16, 48), 3)
            self.assertEqual(sm121_dsa._choose_decode_row_group(3, 10), 0)
        finally:
            _restore_sm121_dsa_lib_for_testing(prev_lib)


if __name__ == "__main__":
    unittest.main()
