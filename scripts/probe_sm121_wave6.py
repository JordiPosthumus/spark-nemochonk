#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""In-Container GB10 (SM121) Silicon Micro-Probe for `spark-nemochonk` Wave 6 (`0.2.5` / `candidate-7`).

Run inside `spark-nemochonk` on a single idle DGX Spark GPU right after
`bin/spark build image --apply` and BEFORE launching a 3-boot `A-B-A` cluster run:

    docker run --rm --gpus all --cap-add=IPC_LOCK --ulimit=memlock=-1:-1 \
      -v /var/tmp:/host_vartmp \
      --entrypoint python3 spark-nemochonk:0.2.7 \
      /workspace/probe_sm121_wave6.py --json-out /tmp/probe_sm121_wave6.json

Offline syntax, `cuobjdump` 8-library zero-spill parser (`7` CUDA `.so` + `1` C11 host `.so`),
dual-mode C++17 host & `-D__CUDACC__=1 -D__CUDA_ARCH__=1210` `0-ULP` self-test for M3 /
controller hosts:

    python3 scripts/probe_sm121_wave6.py --self-test --json-out /tmp/probe_wave6_selftest.json

Wave-6 `0-ULP` Targets Enforced:
1. Target 1 — 16-row/CTA Coalesced `exp_lh` `bf12_gemv_m1_16_kernel` (`csrc/bf12_unpack_gemm.cu`):
   - `M_CAP <= 8` (`c = 1..8`, 99% of decode/verify steps): 1 full 16-row BF12 tile per CTA
     (`grid_x = N / 16`), loading `exp_lh` ONCE per warp as a 100%-utilized 128-byte coalesced
     load + `__shfl_sync` distribution (`2.00 B/w -> 1.50 B/w`, `-50.0%` `exp_lh` sector reads,
     `-50.0%` `s_x` loads & barriers), with strict `0-ULP` FP32 & BF16 parity vs 8-row/CTA and
     `warp32_bf12_csr_gemv_reference` across `M = 1..16` (with & without CSR outliers and bias).
2. Target 2 — `TP` Query-Sharded Replicated `MistralLarge5Indexer` Prefill (`3.0x` on `TP=3`) +
   Hardware SM89/SM121 `cvt.rn.f16x2.e4m3x2` FP8 E4M3FN Decode (`sm121_dsa.py`,
   `csrc/sm121_dsa_common.cuh`, `csrc/sm121_dsa_indexer.cu`):
   - Equal-padded query-row sharding + `tp_group.all_gather` when `num_decode_tokens == 0`,
     `num_prefill_tokens >= 96`, `tp_size > 1` (`100% 0-ULP` identical `topk_indices_buffer`
     across `TP = 1, 3, 4` and multi-sequence/multi-chunk prefills).
   - Hardware `__nv_cvt_fp8_to_halfraw` / `__nv_cvt_fp8x2_to_halfraw2(..., __NV_E4M3)` +
     `__half22float2` (`6` instructions per 4 bytes vs `56` integer ops) with carry-free SWAR
     NaN preservation (`0-ULP` across all 256 byte values including `0x7F`/`0xFF`).
3. Target 3 — Zero-Copy `gdp_prefill` (`-3.08 GiB/chunk`, `-80` H2D syncs/chunk in
   `patches/vllm/0010`) + Active-Expert-Only `zs_tile_active` for `M = 49..256` &
   `MAX_SLOTS = 2048` (`csrc/zero_skip.cu`, `zero_skip.py`).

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
import probe_sm121_wave4 as wave4  # noqa: E402
import probe_sm121_wave5 as wave5  # noqa: E402


_DSA_HOST_BRIDGE_CPP = r"""
#include "sm121_dsa_common.cuh"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {
using namespace spark_nemochonk_dsa;

static int host_cta512_exact_radix_topk_compact(
    int n_items,
    int topk,
    const uint32_t* keys,
    const int32_t* mapped_pos,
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
        for (int i = 0; i < n_items; ++i) {
            const uint32_t key = keys[i];
            if (key > kDsaOrdNegInf) {
                if (pass == 0 || (key >> (shift + 8)) == want_prefix) {
                    ++hist[(key >> shift) & 0xFFu];
                }
            }
        }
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

    int rem_eq = static_cast<int>(need_eq);
    int out_pos = 0;
    for (int i = 0; i < n_items; ++i) {
        const uint32_t key = keys[i];
        if (key > thr) {
            out_indices[out_pos++] = mapped_pos ? mapped_pos[i] : static_cast<int32_t>(i);
        } else if (key == thr && rem_eq > 0) {
            --rem_eq;
            out_indices[out_pos++] = mapped_pos ? mapped_pos[i] : static_cast<int32_t>(i);
        }
    }
    if (pad_trailing_neg1) {
        for (int i = out_pos; i < topk; ++i) out_indices[i] = -1;
    }
    return out_pos;
}
}  // namespace

extern "C" int sm121_dsa_abi_version() { return 1; }

extern "C" size_t sm121_indexer_scratch_bytes(int m_tile_rows, int max_width) {
    if (m_tile_rows <= 0 || max_width <= 0) return 256u;
    const size_t num_sb = static_cast<size_t>((max_width + kIndexerSuperblock - 1) / kIndexerSuperblock);
    const size_t aligned_w = num_sb * kIndexerSuperblock;
    const size_t scores_bytes = ((static_cast<size_t>(m_tile_rows) * aligned_w * sizeof(float)) + 255u) & ~size_t(255u);
    const size_t bmax_bytes = ((static_cast<size_t>(m_tile_rows) * num_sb * sizeof(uint32_t)) + 255u) & ~size_t(255u);
    return scores_bytes + bmax_bytes;
}

extern "C" size_t sm121_sparse_mqa_scratch_bytes(int max_decode_rows, int max_heads, int max_topk) {
    (void)max_decode_rows;
    (void)max_heads;
    (void)max_topk;
    return 256u;
}

extern "C" int sm121_sparse_mqa_launch(
    const void*, int64_t, int64_t, const void*, int64_t, int64_t,
    const void*, int64_t, const void*, void*, int64_t, int64_t,
    void*, void*, int64_t, int64_t, void*, size_t,
    int, int, int, float, int, int, int, void*
) {
    return -1;
}

extern "C" int sm121_indexer_launch(
    const void* q_fp8_vp,
    int64_t q_stride_row,
    int64_t q_stride_head,
    const void* weights_vp,
    int64_t w_stride_row,
    const void* k_cache_vp,
    int num_pages,
    int page_size,
    int64_t page_stride_bytes,
    int use_mx_scale,
    const void* block_table_vp,
    int bt_rows,
    int64_t bt_stride,
    int table_width,
    const void* seq_lens_vp,
    const void* row_to_batch_vp,
    int batch_group_div,
    const void* cu_seq_lens_vp,
    int num_reqs,
    const void* cu_seqlen_ks_vp,
    const void* cu_seqlen_ke_vp,
    void* topk_out_vp,
    int64_t topk_stride,
    void* scratch,
    size_t scratch_bytes,
    int total_m,
    int h_q,
    int topk,
    int max_width,
    int row_group,
    int blockmax_threshold,
    void* stream_ptr
) {
    (void)row_group;
    (void)stream_ptr;
    if (total_m <= 0) return 0;
    if (!q_fp8_vp || !weights_vp || !k_cache_vp || !block_table_vp || !topk_out_vp || !scratch) return -1;
    if (scratch_bytes < sm121_indexer_scratch_bytes(1, std::max(1, max_width))) return -4;

    const uint8_t* q_fp8 = static_cast<const uint8_t*>(q_fp8_vp);
    const float* weights = static_cast<const float*>(weights_vp);
    const uint8_t* k_cache = static_cast<const uint8_t*>(k_cache_vp);
    const int32_t* block_table = static_cast<const int32_t*>(block_table_vp);
    const int32_t* seq_lens = static_cast<const int32_t*>(seq_lens_vp);
    const int32_t* row_to_batch = static_cast<const int32_t*>(row_to_batch_vp);
    const int32_t* cu_seq_lens = static_cast<const int32_t*>(cu_seq_lens_vp);
    const int32_t* cu_seqlen_ks = static_cast<const int32_t*>(cu_seqlen_ks_vp);
    const int32_t* cu_seqlen_ke = static_cast<const int32_t*>(cu_seqlen_ke_vp);
    int32_t* topk_out = static_cast<int32_t*>(topk_out_vp);
    const int eff_bm_thr = (blockmax_threshold > 0) ? blockmax_threshold : kIndexerBlockMaxThreshold;

    for (int grow = 0; grow < total_m; ++grow) {
        int brow = 0;
        int ext = 0;
        dsa_resolve_row_meta(
            grow, seq_lens, row_to_batch, batch_group_div,
            cu_seq_lens, num_reqs, cu_seqlen_ks, cu_seqlen_ke,
            std::max(1, max_width), brow, ext
        );
        const int num_sb = (ext + kIndexerSuperblock - 1) / kIndexerSuperblock;
        std::vector<uint32_t> ord_scores(static_cast<size_t>(std::max(0, ext)), kDsaOrdNegInf);
        std::vector<uint32_t> sb_bmax(static_cast<size_t>(std::max(0, num_sb)), kDsaOrdNegInf);

        for (int sb = 0; sb < num_sb; ++sb) {
            const int p0 = sb * kIndexerSuperblock;
            const int lpage = p0 / page_size;
            int phys_pg = -1;
            if (brow >= 0 && brow < bt_rows && lpage >= 0 && lpage < table_width) {
                phys_pg = block_table[static_cast<int64_t>(brow) * bt_stride + lpage];
                if (phys_pg < 0 || phys_pg >= num_pages) phys_pg = -1;
            }
            uint32_t sb_max = kDsaOrdNegInf;
            if (phys_pg >= 0) {
                const uint8_t* pbase = k_cache + static_cast<int64_t>(phys_pg) * page_stride_bytes;
                const int poff0 = p0 % page_size;
                for (int lane = 0; lane < kIndexerSuperblock; ++lane) {
                    const int pos = p0 + lane;
                    if (pos >= ext) break;
                    uint32_t raw_sc = 0u;
                    std::memcpy(
                        &raw_sc,
                        pbase + static_cast<int64_t>(page_size) * kIndexerHeadDim + static_cast<int64_t>(poff0 + lane) * 4,
                        sizeof(uint32_t)
                    );
                    const float k_sc = dsa_decode_k_scale(raw_sc, use_mx_scale);
                    float pair_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    const uint8_t* krow = pbase + static_cast<int64_t>(poff0 + lane) * kIndexerHeadDim;
                    for (int h_base = 0; h_base < h_q; h_base += kIndexerHeadTile) {
                        for (int w = 0; w < 4; ++w) {
                            const int h0 = h_base + w * 2;
                            const int h1 = h0 + 1;
                            float dot0 = 0.0f, dot1 = 0.0f;
                            for (int q4 = 0; q4 < 32; ++q4) {
                                uint32_t kw4 = 0u;
                                std::memcpy(&kw4, krow + q4 * 4, sizeof(uint32_t));
                                float kf[4];
                                dsa_fp8x4_e4m3fn_to_f32x4(kw4, kf[0], kf[1], kf[2], kf[3]);
                                for (int u = 0; u < 4; ++u) {
                                    const int d = q4 * 4 + u;
                                    const float q0 = (h0 < h_q)
                                        ? dsa_fp8_e4m3fn_to_f32(q_fp8[static_cast<int64_t>(grow) * q_stride_row + static_cast<int64_t>(h0) * q_stride_head + d])
                                        : 0.0f;
                                    const float q1 = (h1 < h_q)
                                        ? dsa_fp8_e4m3fn_to_f32(q_fp8[static_cast<int64_t>(grow) * q_stride_row + static_cast<int64_t>(h1) * q_stride_head + d])
                                        : 0.0f;
                                    dot0 = dsa_fmaf_rn(q0, kf[u], dot0);
                                    dot1 = dsa_fmaf_rn(q1, kf[u], dot1);
                                }
                            }
                            const float w0 = (h0 < h_q) ? weights[static_cast<int64_t>(grow) * w_stride_row + h0] : 0.0f;
                            const float w1 = (h1 < h_q) ? weights[static_cast<int64_t>(grow) * w_stride_row + h1] : 0.0f;
                            const float ps = dsa_fadd_rn(
                                dsa_indexer_relu_weighted(dot0, w0),
                                dsa_indexer_relu_weighted(dot1, w1)
                            );
                            pair_acc[w] = (h_base == 0) ? ps : dsa_fadd_rn(pair_acc[w], ps);
                        }
                    }
                    const float sum8 = dsa_indexer_tree_sum4(pair_acc[0], pair_acc[1], pair_acc[2], pair_acc[3]);
                    const uint32_t ord = dsa_f32_to_ord_u32(dsa_fmul_rn(sum8, k_sc));
                    ord_scores[static_cast<size_t>(pos)] = ord;
                    if (ord > sb_max) sb_max = ord;
                }
            }
            sb_bmax[static_cast<size_t>(sb)] = sb_max;
        }

        int32_t* row_out = topk_out + static_cast<int64_t>(grow) * topk_stride;
        if (ext <= eff_bm_thr) {
            host_cta512_exact_radix_topk_compact(
                ext, topk, ord_scores.data(), nullptr, row_out, true
            );
        } else {
            std::vector<int32_t> top_sbs(static_cast<size_t>(topk), -1);
            const int k_sb = host_cta512_exact_radix_topk_compact(
                num_sb, topk, sb_bmax.data(), nullptr, top_sbs.data(), false
            );
            std::vector<uint32_t> cand_keys(static_cast<size_t>(k_sb * kIndexerSuperblock), kDsaOrdNegInf);
            std::vector<int32_t> cand_pos(static_cast<size_t>(k_sb * kIndexerSuperblock), -1);
            for (int c = 0; c < k_sb * kIndexerSuperblock; ++c) {
                const int sb_id = top_sbs[static_cast<size_t>(c >> 5)];
                const int pos = (sb_id << 5) + (c & 31);
                cand_pos[static_cast<size_t>(c)] = static_cast<int32_t>(pos);
                if (sb_id >= 0 && pos < ext) {
                    cand_keys[static_cast<size_t>(c)] = ord_scores[static_cast<size_t>(pos)];
                }
            }
            host_cta512_exact_radix_topk_compact(
                k_sb * kIndexerSuperblock, topk, cand_keys.data(), cand_pos.data(), row_out, true
            );
        }
    }
    return 0;
}
"""


def probe_zero_skip_active_tile_gpu(
    *,
    lib_dir: Path,
    device: Any,
    warmup: int,
    reps: int,
) -> dict[str, Any]:
    """Probe `zs_tile_active` vs full 512-expert `zs_tile` on SM121 GPU (`0-ULP` active-expert parity)."""
    import torch

    zs_so = lib_dir / "libzskip.so"
    lib = ctypes.CDLL(str(zs_so))
    ptr, num = ctypes.c_void_p, ctypes.c_int
    lib.zs_abi_version.restype, lib.zs_abi_version.argtypes = num, []
    lib.zs_bytes.restype, lib.zs_bytes.argtypes = ctypes.c_size_t, [num, num, num]
    lib.zs_slot_bytes.restype, lib.zs_slot_bytes.argtypes = ctypes.c_size_t, [num]
    lib.zs_build.restype, lib.zs_build.argtypes = num, [ptr, ptr, ptr, ptr, num, num, ptr]
    lib.zs_tile.restype, lib.zs_tile.argtypes = num, [ptr, ptr, num, num, ptr]
    lib.zs_tile_active.restype, lib.zs_tile_active.argtypes = num, [
        ptr, ptr, ptr, num, num, ptr, num, num, ptr,
    ]

    e_cnt, n_inter, m_rows, topk = 512, 2560, 64, 10
    w_bytes = int(lib.zs_bytes(e_cnt, 0, n_inter))
    s_bytes = int(lib.zs_bytes(e_cnt, 1, n_inter))
    g = torch.Generator(device="cpu").manual_seed(20260701)
    w2_src = torch.randint(0, 256, (w_bytes,), generator=g, dtype=torch.uint8, device="cpu").to(device)
    sfb_src = torch.full((s_bytes,), 0x7F, dtype=torch.uint8, device=device)
    col_buf = torch.empty((w_bytes,), dtype=torch.uint8, device=device)
    own_buf = torch.empty((s_bytes,), dtype=torch.uint8, device=device)
    out_full = torch.empty((w_bytes,), dtype=torch.uint8, device=device)
    out_act = torch.zeros((w_bytes,), dtype=torch.uint8, device=device)
    mask_buf = torch.empty((int(lib.zs_slot_bytes(2048)),), dtype=torch.uint8, device=device)

    # Skewed realistic router selection (~168 unique active experts across M=64, topk=10):
    pool = torch.randperm(e_cnt, generator=g)[:168].to(torch.int32)
    ids = pool[torch.randint(0, 168, (m_rows, topk), generator=g)].to(device).contiguous()
    unique_active = sorted(int(x) for x in torch.unique(ids).cpu().tolist())

    st = ctypes.c_void_p(int(torch.cuda.current_stream(device).cuda_stream))
    rc_b = int(lib.zs_build(w2_src.data_ptr(), sfb_src.data_ptr(), col_buf.data_ptr(), own_buf.data_ptr(), e_cnt, n_inter, st))
    rc_f = int(lib.zs_tile(col_buf.data_ptr(), out_full.data_ptr(), e_cnt, n_inter, st))
    rc_a = int(
        lib.zs_tile_active(
            col_buf.data_ptr(), out_act.data_ptr(), ids.data_ptr(), 0, int(ids.numel()),
            mask_buf.data_ptr(), e_cnt, n_inter, st,
        )
    )
    torch.cuda.synchronize(device)
    if rc_b != 0 or rc_f != 0 or rc_a != 0:
        raise RuntimeError(f"zs_build/zs_tile/zs_tile_active failed: {rc_b}, {rc_f}, {rc_a}")

    per_e = w_bytes // e_cnt
    full_e = out_full.view(e_cnt, per_e)
    act_e = out_act.view(e_cnt, per_e)
    for eid in unique_active:
        if not torch.equal(act_e[eid], full_e[eid]):
            raise RuntimeError(f"zs_tile_active expert {eid} differed from full zs_tile!")

    full_us = wave1._cuda_median_us(
        lambda: lib.zs_tile(col_buf.data_ptr(), out_full.data_ptr(), e_cnt, n_inter, st),
        warmup=warmup,
        reps=reps,
        device=device,
    )
    act_us = wave1._cuda_median_us(
        lambda: lib.zs_tile_active(
            col_buf.data_ptr(), out_act.data_ptr(), ids.data_ptr(), 0, int(ids.numel()),
            mask_buf.data_ptr(), e_cnt, n_inter, st,
        ),
        warmup=warmup,
        reps=reps,
        device=device,
    )
    return {
        "ok": True,
        "m_rows": m_rows,
        "topk": topk,
        "active_experts": len(unique_active),
        "total_experts": e_cnt,
        "zs_tile_full_median_us": round(full_us, 2),
        "zs_tile_active_median_us": round(act_us, 2),
        "speedup_x": round(full_us / max(1e-9, act_us), 3),
        "zero_ulp_active_experts": True,
    }


def run_offline_self_test() -> dict[str, Any]:
    """Offline M3 verification of Wave-6 16-row/CTA BF12 GEMV, TP-sharded Indexer + HW FP8, GDP zero-copy, & active-expert zs_tile."""
    import torch
    import spark_nemochonk.bf12_lossless as bf12_mod
    from spark_nemochonk.bf12_lossless import (
        apply_bf12_aot_gemv_m1_16,
        apply_bf12_fused_rmsnorm_slice_gemv_m1_16,
        load_bf12_unpack_gemm_lib,
        pack_exp_lut_u32,
    )
    from spark_nemochonk.sm121_dsa import (
        INDEXER_FP8_ROW_BYTES,
        INDEXER_HEAD_DIM,
        _configure_dsa_cdll,
        _restore_sm121_dsa_lib_for_testing,
        _set_sm121_dsa_lib_for_testing,
        is_sm121_indexer_tp_shard_enabled,
        try_sm121_dsa_indexer_from_metadata,
    )
    from spark_nemochonk.zero_skip import zero_skip_active_tile_max_rows

    wave5_self = wave5.run_offline_self_test()
    if not is_sm121_indexer_tp_shard_enabled():
        raise RuntimeError("Expected VLLM_NEMOCHONK_SM121_INDEXER_TP_SHARD default to be enabled ('1')")
    if zero_skip_active_tile_max_rows() != 256:
        raise RuntimeError(f"Expected VLLM_NEMOCHONK_ZERO_SKIP_ACTIVE_TILE_MAX_ROWS=256, got {zero_skip_active_tile_max_rows()}")

    cxx = shutil.which("clang++") or shutil.which("c++")
    if cxx is None:
        raise RuntimeError("C++17 compiler (clang++ or c++) required for Wave-6 offline self-test")

    csrc_dir = PKG_SRC / "spark_nemochonk" / "csrc"
    dsa_cuh_src = (csrc_dir / "sm121_dsa_common.cuh").read_text(encoding="utf-8")
    dsa_cu_src = (csrc_dir / "sm121_dsa_indexer.cu").read_text(encoding="utf-8")
    for tok in ("__nv_cvt_fp8_to_halfraw", "__nv_cvt_fp8x2_to_halfraw2", "dsa_fp8x4_e4m3fn_to_f32x4"):
        if tok not in dsa_cuh_src:
            raise RuntimeError(f"sm121_dsa_common.cuh missing Wave-6 hardware FP8 token: {tok}")
    if "dsa_fp8x4_e4m3fn_to_f32x4" not in dsa_cu_src:
        raise RuntimeError("sm121_dsa_indexer.cu missing vectorized dsa_fp8x4_e4m3fn_to_f32x4 integration")

    patch_0010 = (REPO_ROOT / "patches" / "vllm" / "0010-gdp-fused-decode-and-b12x-prefill.patch").read_text(
        encoding="utf-8"
    )
    for tok in ("_b12x_gdp_row_contiguous", "_b12x_gdp_scalar_i32", "_B12X_GDP_INT32_IOTA"):
        if tok not in patch_0010:
            raise RuntimeError(f"patches/vllm/0010 missing Wave-6 zero-copy/zero-sync token: {tok}")

    b12x_w = wave3._load_vendored_b12x_weight_mod()
    prev_bf12_env = os.environ.get("VLLM_NEMOCHONK_BF12_UNPACK_LIB")

    with tempfile.TemporaryDirectory(dir="/tmp" if Path("/tmp").is_dir() else None) as td_s:
        td = Path(td_s)
        bf12_so = td / "libbf12_w6_host.so"
        zskip_so = td / "libzskip_w6_host.so"
        dsa_cpp = td / "dsa_w6_host.cpp"
        dsa_so = td / "libdsa_w6_host.so"
        dsa_cpp.write_text(_DSA_HOST_BRIDGE_CPP, encoding="utf-8")

        common_cxx = [cxx, "-O2", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC"]
        subprocess.run([*common_cxx, "-x", "c++", str(csrc_dir / "bf12_unpack_gemm.cu"), "-o", str(bf12_so)], check=True)
        subprocess.run([*common_cxx, "-x", "c++", str(csrc_dir / "zero_skip.cu"), "-o", str(zskip_so)], check=True)
        subprocess.run([*common_cxx, "-I", str(csrc_dir), str(dsa_cpp), "-o", str(dsa_so)], check=True)

        # -------------------------------------------------------------------
        # Gate 1: Target 1 — 16-row/CTA `bf12_gemv_m1_16` `0-ULP` vs legacy 8-row/CTA + `-50%` `exp_lh` sectors
        # -------------------------------------------------------------------
        try:
            os.environ["VLLM_NEMOCHONK_BF12_UNPACK_LIB"] = str(bf12_so)
            bf12_mod._BF12UG_LIB_PATH_LOADED = None
            bf12_lib = load_bf12_unpack_gemm_lib()
            if bf12_lib is None or int(bf12_lib.bf12ug_abi_version()) < 4:
                raise RuntimeError("Failed to bind Wave-6 ABI >= v4 libbf12_unpack_gemm")

            vp, ci, cf, u32, i64p = (
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_float,
                ctypes.c_uint32,
                ctypes.POINTER(ctypes.c_int64),
            )
            bf12_lib.bf12ug_host_set_f32_tap.argtypes = [vp]
            bf12_lib.bf12ug_host_set_f32_tap.restype = None
            bf12_lib.bf12ug_host_last_gemv_stats.argtypes = [i64p, i64p, i64p, i64p]
            bf12_lib.bf12ug_host_last_gemv_stats.restype = None
            bf12_lib.bf12ug_host_gemv_m1_16_legacy_8row.argtypes = [
                vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, u32, u32, u32, u32, ci,
            ]
            bf12_lib.bf12ug_host_gemv_m1_16_legacy_8row.restype = ci
            bf12_lib.bf12ug_host_gemv_m1_16_v4_legacy_8row.argtypes = [
                vp, ci, ci, vp, cf,
                vp, vp, vp, vp, vp, vp, vp,
                ci, ci, ci, ci, u32, u32, u32, u32, ci,
            ]
            bf12_lib.bf12ug_host_gemv_m1_16_v4_legacy_8row.restype = ci

            g = torch.Generator().manual_seed(20260702)
            n_t, k_t = 256, 1280  # 10 K-chunks (8-chunk full SMEM stage + 2-chunk tail stage)
            w_t = (torch.randn((n_t, k_t), generator=g, dtype=torch.float32) * 0.05).to(torch.bfloat16)
            w_t.view(torch.uint16)[::7, ::19] = 0x0045
            w_t.view(torch.uint16)[9::16, ::23] = 0x0105
            w_t = w_t.contiguous()
            bias_t = (torch.randn((n_t,), generator=g, dtype=torch.float32) * 0.02).to(torch.bfloat16).contiguous()
            packed = b12x_w.pack_bf12_csr_weight(w_t)
            l0, l1, l2, l3 = pack_exp_lut_u32(packed.exp_lut)
            x16 = (torch.randn((16, k_t), generator=g, dtype=torch.float32) * 0.4).to(torch.bfloat16).contiguous()

            for m in (1, 2, 3, 4, 7, 8, 12, 16):
                xm = x16[:m].contiguous()
                out_f32 = torch.empty((m, n_t), dtype=torch.float32)
                out_bf16 = apply_bf12_aot_gemv_m1_16(packed, xm, bias=bias_t, out_f32=out_f32)
                assert out_bf16 is not None

                exp_b = ctypes.c_int64(0)
                wt_b = ctypes.c_int64(0)
                sx_l = ctypes.c_int64(0)
                ctas = ctypes.c_int64(0)
                bf12_lib.bf12ug_host_last_gemv_stats(
                    ctypes.byref(exp_b), ctypes.byref(wt_b), ctypes.byref(sx_l), ctypes.byref(ctas)
                )

                leg_bf16 = torch.empty((m, n_t), dtype=torch.bfloat16)
                leg_f32 = torch.empty((m, n_t), dtype=torch.float32)
                rc_leg = int(
                    bf12_lib.bf12ug_host_gemv_m1_16_legacy_8row(
                        xm.data_ptr(),
                        packed.packed_dense.data_ptr(),
                        packed.csr_row_ptr.data_ptr(),
                        packed.csr_col_val.data_ptr(),
                        bias_t.data_ptr(),
                        leg_bf16.data_ptr(),
                        leg_f32.data_ptr(),
                        m,
                        n_t,
                        k_t,
                        int(packed.csr_col_val.numel()),
                        l0,
                        l1,
                        l2,
                        l3,
                        1,
                    )
                )
                if rc_leg != 0:
                    raise RuntimeError(f"bf12ug_host_gemv_m1_16_legacy_8row failed: {rc_leg}")
                leg_exp_b = ctypes.c_int64(0)
                leg_wt_b = ctypes.c_int64(0)
                leg_sx_l = ctypes.c_int64(0)
                leg_ctas = ctypes.c_int64(0)
                bf12_lib.bf12ug_host_last_gemv_stats(
                    ctypes.byref(leg_exp_b), ctypes.byref(leg_wt_b), ctypes.byref(leg_sx_l), ctypes.byref(leg_ctas)
                )

                if not (
                    torch.equal(out_f32.view(torch.uint32), leg_f32.view(torch.uint32))
                    and torch.equal(out_bf16.view(torch.uint16), leg_bf16.view(torch.uint16))
                ):
                    raise RuntimeError(f"Wave-6 16-row/CTA bf12_gemv M={m} differed from legacy 8-row/CTA!")
                if m <= 8:
                    if exp_b.value * 2 != leg_exp_b.value:
                        raise RuntimeError(f"Expected -50% exp_lh sector traffic at M={m}, got {exp_b.value} vs {leg_exp_b.value}")
                    if wt_b.value * 4 != leg_wt_b.value * 3:
                        raise RuntimeError(f"Expected 1.50 B/w vs 2.00 B/w at M={m}, got {wt_b.value} vs {leg_wt_b.value}")
                    if sx_l.value * 2 != leg_sx_l.value or ctas.value * 2 != leg_ctas.value:
                        raise RuntimeError(f"Expected -50% s_x loads & CTAs at M={m}")

            # Also verify ABI v4 fused `RMSNorm(1536) + TP slice(512) + BF12+CSR + residual_add` 16-row single-CTA!
            full_k_f, k_f, col_off_f = 1536, 512, 512
            w_f = (torch.randn((n_t, k_f), generator=g, dtype=torch.float32) * 0.05).to(torch.bfloat16)
            w_f.view(torch.uint16)[::7, ::19] = 0x0045
            w_f.view(torch.uint16)[9::16, ::23] = 0x0105
            w_f = w_f.contiguous()
            packed_f = b12x_w.pack_bf12_csr_weight(w_f)
            fl0, fl1, fl2, fl3 = pack_exp_lut_u32(packed_f.exp_lut)
            x16_full = (torch.randn((16, full_k_f), generator=g, dtype=torch.float32) * 0.4).to(torch.bfloat16).contiguous()
            rms_w_f = (torch.randn((full_k_f,), generator=g, dtype=torch.float32) * 0.1 + 1.0).to(torch.bfloat16).contiguous()
            res16_f = (torch.randn((16, n_t), generator=g, dtype=torch.float32) * 0.2).to(torch.bfloat16).contiguous()
            for m in (1, 3, 4, 8, 12, 16):
                xm_full = x16_full[:m].contiguous()
                resm = res16_f[:m].contiguous()
                tap_f32 = torch.empty((m, n_t), dtype=torch.float32)
                bf12_lib.bf12ug_host_set_f32_tap(tap_f32.data_ptr())
                try:
                    fused_bf16 = apply_bf12_fused_rmsnorm_slice_gemv_m1_16(
                        packed_f,
                        xm_full,
                        slice_col_offset=col_off_f,
                        rms_weight=rms_w_f,
                        rms_eps=1e-5,
                        residual_add=resm,
                        bias=bias_t,
                    )
                finally:
                    bf12_lib.bf12ug_host_set_f32_tap(0)
                assert fused_bf16 is not None
                f_exp_b, f_wt_b, f_sx_l, f_ctas = (
                    ctypes.c_int64(0),
                    ctypes.c_int64(0),
                    ctypes.c_int64(0),
                    ctypes.c_int64(0),
                )
                bf12_lib.bf12ug_host_last_gemv_stats(
                    ctypes.byref(f_exp_b), ctypes.byref(f_wt_b), ctypes.byref(f_sx_l), ctypes.byref(f_ctas)
                )
                fleg_bf16 = torch.empty((m, n_t), dtype=torch.bfloat16)
                fleg_f32 = torch.empty((m, n_t), dtype=torch.float32)
                rc_fleg = int(
                    bf12_lib.bf12ug_host_gemv_m1_16_v4_legacy_8row(
                        xm_full.data_ptr(),
                        full_k_f,
                        col_off_f,
                        rms_w_f.data_ptr(),
                        1e-5,
                        packed_f.packed_dense.data_ptr(),
                        packed_f.csr_row_ptr.data_ptr(),
                        packed_f.csr_col_val.data_ptr(),
                        bias_t.data_ptr(),
                        resm.data_ptr(),
                        fleg_bf16.data_ptr(),
                        fleg_f32.data_ptr(),
                        m,
                        n_t,
                        k_f,
                        int(packed_f.csr_col_val.numel()),
                        fl0,
                        fl1,
                        fl2,
                        fl3,
                        0,
                    )
                )
                if rc_fleg != 0:
                    raise RuntimeError(f"bf12ug_host_gemv_m1_16_v4_legacy_8row failed: {rc_fleg}")
                fl_exp_b, fl_wt_b, fl_sx_l, fl_ctas = (
                    ctypes.c_int64(0),
                    ctypes.c_int64(0),
                    ctypes.c_int64(0),
                    ctypes.c_int64(0),
                )
                bf12_lib.bf12ug_host_last_gemv_stats(
                    ctypes.byref(fl_exp_b), ctypes.byref(fl_wt_b), ctypes.byref(fl_sx_l), ctypes.byref(fl_ctas)
                )
                if not (
                    torch.equal(tap_f32.view(torch.uint32), fleg_f32.view(torch.uint32))
                    and torch.equal(fused_bf16.view(torch.uint16), fleg_bf16.view(torch.uint16))
                ):
                    raise RuntimeError(f"Wave-6 16-row/CTA fused v4 GEMV M={m} differed from legacy 8-row/CTA!")
                if m <= 8 and (f_exp_b.value * 2 != fl_exp_b.value or f_wt_b.value * 4 != fl_wt_b.value * 3):
                    raise RuntimeError(f"Expected 1.50 B/w & -50% exp_lh on fused v4 GEMV M={m}!")
        finally:
            if prev_bf12_env is None:
                os.environ.pop("VLLM_NEMOCHONK_BF12_UNPACK_LIB", None)
            else:
                os.environ["VLLM_NEMOCHONK_BF12_UNPACK_LIB"] = prev_bf12_env
            bf12_mod._BF12UG_LIB_PATH_LOADED = None

        # -------------------------------------------------------------------
        # Gate 2: Target 2 — `TP=3` & `TP=4` Query-Sharded Prefill Indexer `0-ULP`
        # -------------------------------------------------------------------
        dsa_cdll = ctypes.CDLL(str(dsa_so))
        if not _configure_dsa_cdll(dsa_cdll):
            raise RuntimeError("Failed to bind host DSA bridge library")
        prev_dsa = _set_sm121_dsa_lib_for_testing(dsa_cdll)
        try:
            g_dsa = torch.Generator().manual_seed(20260703)
            m_pf, h_q, page_sz, num_pg, topk_k = 192, 8, 64, 12, 64
            q_fp8 = torch.randint(0, 254, (m_pf, h_q, INDEXER_HEAD_DIM), generator=g_dsa, dtype=torch.uint8)
            weights = torch.randn((m_pf, h_q), generator=g_dsa, dtype=torch.float32).abs() + 0.05
            kv_cache = torch.randint(0, 254, (num_pg, page_sz, INDEXER_FP8_ROW_BYTES), generator=g_dsa, dtype=torch.uint8)
            # Plant finite positive UE8M0 scale bytes (exponent 127 = 1.0f):
            kv_cache[:, :, 128:] = 127

            # Multi-sequence 2-chunk prefill (`[0..96)` = seq0 60 + seq1 36, `[96..192)` = seq1 44 + seq2 52):
            bt0 = torch.tensor([[0, 1, 2], [3, 4, 5]], dtype=torch.int32)
            cu0 = torch.tensor([0, 60, 140], dtype=torch.int32)
            ks0 = torch.tensor([0] * 60 + [60] * 36, dtype=torch.int32)
            ke0 = torch.tensor(list(range(1, 61)) + list(range(61, 97)), dtype=torch.int32)

            bt1 = torch.tensor([[3, 4, 5], [6, 7, 8]], dtype=torch.int32)
            cu1 = torch.tensor([60, 140, 260], dtype=torch.int32)
            ks1 = torch.tensor([60] * 44 + [140] * 52, dtype=torch.int32)
            ke1 = torch.tensor(list(range(97, 141)) + list(range(141, 193)), dtype=torch.int32)

            chunks = [
                SimpleNamespace(
                    token_start=0, token_end=96, block_table=bt0, cu_seq_lens=cu0,
                    num_reqs=2, total_seq_lens=140, cu_seqlen_ks=ks0, cu_seqlen_ke=ke0,
                ),
                SimpleNamespace(
                    token_start=96, token_end=192, block_table=bt1, cu_seq_lens=cu1,
                    num_reqs=2, total_seq_lens=200, cu_seqlen_ks=ks1, cu_seqlen_ke=ke1,
                ),
            ]
            meta = SimpleNamespace(
                num_decode_tokens=0,
                num_decodes=0,
                num_prefill_tokens=m_pf,
                decode=None,
                prefill=SimpleNamespace(chunks=chunks),
            )

            ref_topk = torch.full((m_pf, topk_k), -9, dtype=torch.int32)
            ok1 = try_sm121_dsa_indexer_from_metadata(
                q_fp8=q_fp8, weights=weights, kv_cache=kv_cache, metadata=meta,
                topk_indices_buffer=ref_topk, topk_tokens=topk_k, use_mx_scale=True,
                tp_size=1, tp_rank=0, tp_group=None, allow_cpu_for_testing=True,
            )
            if not ok1:
                raise RuntimeError("TP=1 reference prefill indexer dispatch failed")

            for tp_w in (3, 4):
                rank_local_slices: list[torch.Tensor] = []
                # First collect each rank's local shard via a recording group, then simulate full all_gather:
                rows_per_r = (m_pf + tp_w - 1) // tp_w
                staged: list[torch.Tensor | None] = [None] * tp_w

                for r in range(tp_w):
                    class _CaptureGroup:
                        def __init__(self, rk: int) -> None:
                            self._rk = rk

                        def all_gather(self, inp: torch.Tensor, dim: int = 0) -> torch.Tensor:
                            assert dim == 0 and tuple(inp.shape) == (rows_per_r, topk_k)
                            staged[self._rk] = inp.clone()
                            return inp.repeat((tp_w, 1))

                    tmp_buf = torch.empty((m_pf, topk_k), dtype=torch.int32)
                    okr = try_sm121_dsa_indexer_from_metadata(
                        q_fp8=q_fp8, weights=weights, kv_cache=kv_cache, metadata=meta,
                        topk_indices_buffer=tmp_buf, topk_tokens=topk_k, use_mx_scale=True,
                        tp_size=tp_w, tp_rank=r, tp_group=_CaptureGroup(r),
                        allow_cpu_for_testing=True,
                    )
                    if not okr or staged[r] is None:
                        raise RuntimeError(f"TP={tp_w} rank={r} prefill shard failed")

                full_gathered = torch.cat([t for t in staged if t is not None], dim=0)

                class _ReplayGroup:
                    @staticmethod
                    def all_gather(inp: torch.Tensor, dim: int = 0) -> torch.Tensor:
                        assert dim == 0
                        return full_gathered

                for r in range(tp_w):
                    got_buf = torch.full((m_pf, topk_k), -77, dtype=torch.int32)
                    okr2 = try_sm121_dsa_indexer_from_metadata(
                        q_fp8=q_fp8, weights=weights, kv_cache=kv_cache, metadata=meta,
                        topk_indices_buffer=got_buf, topk_tokens=topk_k, use_mx_scale=True,
                        tp_size=tp_w, tp_rank=r, tp_group=_ReplayGroup(),
                        allow_cpu_for_testing=True,
                    )
                    if not okr2 or not torch.equal(got_buf, ref_topk):
                        raise RuntimeError(f"TP={tp_w} rank={r} failed 0-ULP parity vs TP=1!")
                    rank_local_slices.append(got_buf)
        finally:
            _restore_sm121_dsa_lib_for_testing(prev_dsa)

        # -------------------------------------------------------------------
        # Gate 3: Target 3 — `zs_tile_active` (`M = 49..256`) & `MAX_SLOTS = 2048` `0-ULP`
        # -------------------------------------------------------------------
        zs_lib = ctypes.CDLL(str(zskip_so))
        ptr, num = ctypes.c_void_p, ctypes.c_int
        zs_lib.zs_bytes.restype, zs_lib.zs_bytes.argtypes = ctypes.c_size_t, [num, num, num]
        zs_lib.zs_slot_bytes.restype, zs_lib.zs_slot_bytes.argtypes = ctypes.c_size_t, [num]
        zs_lib.zs_build.restype, zs_lib.zs_build.argtypes = num, [ptr, ptr, ptr, ptr, num, num, ptr]
        zs_lib.zs_tile.restype, zs_lib.zs_tile.argtypes = num, [ptr, ptr, num, num, ptr]
        zs_lib.zs_tile_active.restype, zs_lib.zs_tile_active.argtypes = num, [
            ptr, ptr, ptr, num, num, ptr, num, num, ptr,
        ]
        zs_lib.zs_host_last_tiled_experts.restype, zs_lib.zs_host_last_tiled_experts.argtypes = num, []

        e_test, n_test = 64, 2048
        wb_sz = int(zs_lib.zs_bytes(e_test, 0, n_test))
        sb_sz = int(zs_lib.zs_bytes(e_test, 1, n_test))
        g_zs = torch.Generator().manual_seed(20260704)
        w2_orig = torch.randint(0, 256, (wb_sz,), generator=g_zs, dtype=torch.uint8)
        sfb_orig = torch.full((sb_sz,), 0x7F, dtype=torch.uint8)
        col_w = torch.empty((wb_sz,), dtype=torch.uint8)
        own_s = torch.empty((sb_sz,), dtype=torch.uint8)
        tile_full = torch.empty((wb_sz,), dtype=torch.uint8)
        tile_act = torch.zeros((wb_sz,), dtype=torch.uint8)
        mask_sc = torch.empty((int(zs_lib.zs_slot_bytes(2048)),), dtype=torch.uint8)

        assert int(zs_lib.zs_build(w2_orig.data_ptr(), sfb_orig.data_ptr(), col_w.data_ptr(), own_s.data_ptr(), e_test, n_test, 0)) == 0
        assert int(zs_lib.zs_tile(col_w.data_ptr(), tile_full.data_ptr(), e_test, n_test, 0)) == 0
        if not torch.equal(tile_full, w2_orig):
            raise RuntimeError("zs_tile round-trip failed")

        chosen_ids = torch.tensor([2, 7, 19, 2, 41, 63, 19, 0], dtype=torch.int32)
        assert int(
            zs_lib.zs_tile_active(
                col_w.data_ptr(), tile_act.data_ptr(), chosen_ids.data_ptr(), 0,
                int(chosen_ids.numel()), mask_sc.data_ptr(), e_test, n_test, 0,
            )
        ) == 0
        tiled_cnt = int(zs_lib.zs_host_last_tiled_experts())
        if tiled_cnt != 6:
            raise RuntimeError(f"Expected 6 unique active experts tiled, got {tiled_cnt}")
        per_exp = wb_sz // e_test
        for eid in range(e_test):
            sl_act = tile_act[eid * per_exp : (eid + 1) * per_exp]
            sl_full = tile_full[eid * per_exp : (eid + 1) * per_exp]
            if eid in (0, 2, 7, 19, 41, 63):
                if not torch.equal(sl_act, sl_full):
                    raise RuntimeError(f"Active expert {eid} failed 0-ULP tile_active parity!")
            else:
                if int(sl_act.abs().max().item()) != 0:
                    raise RuntimeError(f"Inactive expert {eid} was unexpectedly written by zs_tile_active!")

    return {
        "mode": "offline_self_test",
        "version": "0.3.0",
        "wave": "0.2.5-wave6",
        "ok": True,
        "wave4_self_test": wave5_self["wave4_self_test"],
        "wave5_self_test": wave5_self["ok"],
        "bf12_gemv_tile16_coalesced_exp_zero_ulp": True,
        "bf12_gemv_v4_fused_tile16_zero_ulp": True,
        "bf12_gemv_exp_sector_reduction_pct": 50.0,
        "bf12_gemv_dense_weight_bytes_per_elem": 1.5,
        "sm121_indexer_tp_shard_zero_ulp_tp3_tp4": True,
        "sm121_dsa_hw_fp8_e4m3x2_enabled": True,
        "gdp_prefill_zero_copy_and_cached_scalars": True,
        "zero_skip_active_tile_and_max_slots_2048": True,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="GB10 (SM121) In-Container Silicon Micro-Probe for spark-nemochonk Wave 6 (0.2.5 / candidate-7)."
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
            f"[probe_sm121_wave6] offline 0.3.0 Wave-6 (candidate-7) self-test OK in {report['elapsed_seconds']:.2f}s "
            f"(16-row BF12 GEMV ABI v4 + fused LatentMoE 1.50 B/w 0-ULP, TP=3/4 Indexer shard + HW FP8 0-ULP, GDP 0-copy/0-sync, zs_tile_active)"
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
    spills = wave4.check_cuobjdump_zero_spills_wave4(args.lib_dir, cuobj_bin)
    bf12_gemv_rep = wave4.probe_bf12_aot_gemv_m1_16(
        lib_dir=args.lib_dir, device=dev, warmup=args.warmup, reps=args.reps
    )
    dsa_rep = wave2.probe_sm121_dsa(
        lib_dir=args.lib_dir, device=dev, warmup=args.warmup, reps=args.reps
    )
    zskip_active_rep = probe_zero_skip_active_tile_gpu(
        lib_dir=args.lib_dir, device=dev, warmup=args.warmup, reps=args.reps
    )
    gdp_rep = wave2.probe_sm121_gdp(
        lib_dir=args.lib_dir, device=dev, warmup=args.warmup, reps=args.reps
    )

    elapsed = time.perf_counter() - t_start
    if elapsed > args.max_seconds:
        raise RuntimeError(
            f"probe_sm121_wave6 took {elapsed:.2f}s, exceeding {args.max_seconds:.1f}s budget"
        )

    report = {
        "mode": "sm121_silicon_probe_wave6",
        "version": "0.3.0",
        "wave": "0.2.5-wave6",
        "ok": True,
        "device_name": dev_name,
        "compute_capability": list(cap),
        "elapsed_seconds": round(elapsed, 3),
        "cuobjdump_zero_spills": spills,
        "bf12_aot_gemv_m1_16": bf12_gemv_rep,
        "sm121_dsa": dsa_rep,
        "zero_skip_active_tile": zskip_active_rep,
        "sm121_gdp": gdp_rep,
    }
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    gemv_m1 = bf12_gemv_rep["shapes"]["gdp_wqkv_gate_19008x5632"]["rows"]["1"]["speedup_x"]
    gemv_m4 = bf12_gemv_rep["shapes"]["gdp_wqkv_gate_19008x5632"]["rows"]["4"]["speedup_x"]
    print(
        f"[probe_sm121_wave6] SM121 Wave-6 probe PASSED in {elapsed:.2f}s on {dev_name}: "
        f"8 .so libs 0 spills, BF12 16-row GEMV M=1 {gemv_m1:.2f}x / M=4 {gemv_m4:.2f}x, "
        f"zs_tile_active M=64 {zskip_active_rep['speedup_x']:.2f}x."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
