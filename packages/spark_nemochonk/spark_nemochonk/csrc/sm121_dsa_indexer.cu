// SPDX-License-Identifier: Apache-2.0
// AoT SM121 (GB10) CUDA Lightning Indexer (`KPool` Multi-Row + `BlockMax-32` Pruning)
// & `0-ULP` Batch-Invariant Sparse MQA (`BLOCK_I = 64, SEG_CHUNKS = 2`) for NemoChonk-Flash.
//
// Attribution & Provenance:
// - Adapted from Christopher Owen's released SM121 Sparse Attention & Lightning Indexer
//   architecture in `christopherowen/spark-ds41f` (Apache-2.0, Copyright 2026 Christopher Owen):
//   * `packages/spark_ds41/spark_ds41/tilelang/indexer.py` @ `408d19a23`
//   * `experiments/2026-11-21-decode-indexer-multirow-kpool/README.md` @ `408d19a23`
//     (request-aligned `row_group = 3 / 4` multi-row `KPool` reuse, 1-register `loaded_page`
//     fallback dedup, `<= 158`-register budget, and 48-SM wave-aligned `144 / 288` CTA grids)
//   * `experiments/2026-11-21-indexer-blockmax-pruning/README.md` @ `408d19a23`
//     (pigeonhole-exact `BlockMax-32` two-stage pruning via SM121 `redux.sync.max.u32`
//     order-preserving superblock maxima + deterministic lowest-index radix compaction)
//   * `packages/spark_ds41/spark_ds41/tilelang/sparse_mla.py` @ `408d19a23` &
//     `one-attention-kernel` (`5a37dc20f` / `9cc6b88bb`): fixed `(BLOCK_I = 64, SEG_CHUNKS = 2)`
//     128-key segment-tree reduction folded in deterministic segment order `0, 1, ..., 15`
//     across both multi-CTA split-`I` `decode` (`M < 8`) and single-CTA `extend` (`M >= 8`),
//     achieving strict `0-ULP` batch invariance across all `M` and uneven `TP` geometries.
// - Adapted to Mistral 5 Flash (`mistralai/NemoChonk-Flash-422B-A24B-Preview`, vLLM PR #75326
//   and `getrefined/nemochonk-flash-4x-dgx-spark`).
//
// Build (AoT in `docker/Dockerfile` Stage 4 — zero runtime JIT heap):
//   /usr/local/cuda/bin/nvcc -O3 -arch=sm_121 -std=c++17 -shared \
//     -Xcompiler -fPIC -cudart shared \
//     sm121_dsa_indexer.cu -o /opt/spark-nemochonk/libsm121_dsa_indexer.so

#include "sm121_dsa_common.cuh"

#include <algorithm>
#include <cuda_runtime.h>

namespace {

using namespace spark_nemochonk_dsa;

struct alignas(16) Pack16 {
    uint32_t w[4];
};

__device__ __forceinline__ uint32_t sm121_smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void sm121_cp_async_16(
    void* smem_dst,
    const void* gmem_src,
    bool pred
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t dst_addr = sm121_smem_u32(smem_dst);
    const int src_bytes = pred ? 16 : 0;
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(dst_addr), "l"(gmem_src), "r"(src_bytes)
        : "memory"
    );
#else
    if (pred) {
        *reinterpret_cast<Pack16*>(smem_dst) = *reinterpret_cast<const Pack16*>(gmem_src);
    } else {
        Pack16 z = {{0u, 0u, 0u, 0u}};
        *reinterpret_cast<Pack16*>(smem_dst) = z;
    }
#endif
}

__device__ __forceinline__ void sm121_cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N_WAIT>
__device__ __forceinline__ void sm121_cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
#endif
}

__device__ __forceinline__ uint32_t sm121_warp_redux_max_u32(uint32_t val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t out;
    asm("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(out) : "r"(val));
    return out;
#else
    for (int mask = 16; mask > 0; mask >>= 1) {
        const uint32_t other = __shfl_xor_sync(0xffffffffu, val, mask);
        if (other > val) val = other;
    }
    return val;
#endif
}

// Balanced 32-lane binary summation tree (`off = 16, 8, 4, 2, 1`, broadcast from lane 0)
// matching the host C++17 `tree[l] = dsa_fadd_rn(tree[l], tree[l + off])` reduction to 0-ULP.
__device__ __forceinline__ float sm121_warp_tree_sum_f32(float v) {
    for (int off = 16; off > 0; off >>= 1) {
        const float other = __shfl_down_sync(0xffffffffu, v, off);
        v = dsa_fadd_rn(v, other);
    }
    return __shfl_sync(0xffffffffu, v, 0);
}

__device__ __forceinline__ float sm121_warp_max_f32(float v) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        const float other = __shfl_xor_sync(0xffffffffu, v, mask);
        v = dsa_fmax(v, other);
    }
    return v;
}

// ============================================================================
// PART 1: SM121 Multi-Row `KPool` Scorer + `BlockMax-32` Superblock Emitter
// ============================================================================

__device__ __forceinline__ void stage_indexer_kpool_sb_async(
    const uint8_t* k_cache,
    const uint8_t* aligned_fallback,
    int num_pages,
    int page_size,
    int64_t page_stride_bytes,
    int phys_page,
    int page_off0,
    Pack16 (*k_smem_stage)[8],
    uint32_t* kscale_smem_stage,
    bool aligned_16b,
    int tx
) {
    const bool valid_pg = (phys_page >= 0 && phys_page < num_pages);
    const uint8_t* page_base = valid_pg
        ? (k_cache + static_cast<int64_t>(phys_page) * page_stride_bytes)
        : aligned_fallback;

    if (aligned_16b) {
        // 32 keys * 128 B = 4,096 B = 256 x 16-byte chunks -> 2 `cp.async` loads per thread:
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int idx = pass * kIndexerScoreThreads + tx;
            const int k_local = idx >> 3;
            const int col8 = idx & 7;
            const int swz8 = col8 ^ (k_local & 7);
            const uint8_t* src = valid_pg
                ? (page_base + static_cast<int64_t>(page_off0 + k_local) * kIndexerHeadDim + col8 * 16)
                : aligned_fallback;
            sm121_cp_async_16(&k_smem_stage[k_local][swz8], src, valid_pg);
        }
        // 32 scale words * 4 B = 128 B = 8 x 16-byte chunks:
        if (tx < 8) {
            const int64_t sc_off = static_cast<int64_t>(page_size) * kIndexerHeadDim
                + static_cast<int64_t>(page_off0 + tx * 4) * 4;
            const uint8_t* sc_src = valid_pg ? (page_base + sc_off) : aligned_fallback;
            sm121_cp_async_16(&kscale_smem_stage[tx * 4], sc_src, valid_pg);
        }
    } else {
        // Safe unaligned fallback (unit tests with arbitrary sub-16B byte views):
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int idx = pass * kIndexerScoreThreads + tx;
            const int k_local = idx >> 3;
            const int col8 = idx & 7;
            const int swz8 = col8 ^ (k_local & 7);
            Pack16 tmp = {{0u, 0u, 0u, 0u}};
            if (valid_pg) {
                std::memcpy(
                    &tmp,
                    page_base + static_cast<int64_t>(page_off0 + k_local) * kIndexerHeadDim + col8 * 16,
                    16
                );
            }
            k_smem_stage[k_local][swz8] = tmp;
        }
        if (tx < 32) {
            uint32_t sc = 0u;
            if (valid_pg) {
                const int64_t sc_off = static_cast<int64_t>(page_size) * kIndexerHeadDim
                    + static_cast<int64_t>(page_off0 + tx) * 4;
                std::memcpy(&sc, page_base + sc_off, sizeof(uint32_t));
            }
            kscale_smem_stage[tx] = sc;
        }
    }
}

// Check if all active rows in `0..R-1` (those with `p0 < ext[r]`) map to the same valid physical page:
// Returns `>= 0` shared physical page on `same_k`, or `-2` when rows disagree or hit an invalid page.
template <int R>
__device__ __forceinline__ int resolve_shared_kpool_page(
    const int32_t* block_table,
    int bt_rows,
    int64_t bt_stride,
    int table_width,
    int num_pages,
    int page_size,
    int p0,
    const int (&batch_rows)[R],
    const int (&exts)[R]
) {
    const int lpage = p0 / page_size;
    int shared_pg = -1;
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        if (p0 < exts[r]) {
            const int brow = batch_rows[r];
            if (brow < 0 || brow >= bt_rows || lpage < 0 || lpage >= table_width) {
                return -2;
            }
            const int pg = block_table[static_cast<int64_t>(brow) * bt_stride + lpage];
            if (pg < 0 || pg >= num_pages) {
                return -2;
            }
            if (shared_pg == -1) {
                shared_pg = pg;
            } else if (pg != shared_pg) {
                return -2;
            }
        }
    }
    return shared_pg;
}

template <int R>
__global__ __launch_bounds__(kIndexerScoreThreads, 3) void sm121_indexer_score_kpool_kernel(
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
    int max_width
) {
    const int row_blocks = (m_rows + R - 1) / R;
    const int num_k_ctas = static_cast<int>(gridDim.x);
    const int linear_block = static_cast<int>(blockIdx.y) * num_k_ctas + static_cast<int>(blockIdx.x);
    const int cta = linear_block / row_blocks;
    const int rb = linear_block % row_blocks;
    const int local_row0 = rb * R;
    const int global_row0 = m_offset + local_row0;
    const int tx = static_cast<int>(threadIdx.x);
    const int warp = tx >> 5;
    const int lane = tx & 31;

    int batch_rows[R];
    int exts[R];
    int max_ext = 0;
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const int grow = global_row0 + r;
        if (local_row0 + r < m_rows && grow < total_m) {
            dsa_resolve_row_meta(
                grow,
                seq_lens,
                row_to_batch,
                batch_group_div,
                cu_seq_lens,
                num_reqs,
                cu_seqlen_ks,
                cu_seqlen_ke,
                max_width,
                batch_rows[r],
                exts[r]
            );
            if (exts[r] > max_ext) max_ext = exts[r];
        } else {
            batch_rows[r] = 0;
            exts[r] = 0;
        }
    }

    const int active_num_sb = (max_ext + kIndexerSuperblock - 1) / kIndexerSuperblock;
    if (max_ext <= 0 || cta >= active_num_sb) {
        return;
    }

    __shared__ float q_smem[R][kIndexerHeadTile][kIndexerHeadDim];
    __shared__ float w_smem[R][kIndexerHeadTile];
    __shared__ alignas(16) Pack16 k_smem[2][kIndexerSuperblock][8];
    __shared__ alignas(16) uint32_t kscale_smem[2][kIndexerSuperblock];
    __shared__ float warp_partial_smem[R][4][kIndexerSuperblock];

    const uintptr_t aligned_addr = (reinterpret_cast<uintptr_t>(k_cache) + 15u) & ~uintptr_t(15u);
    const uint8_t* aligned_fallback = (num_pages > 0 && page_stride_bytes >= 32)
        ? reinterpret_cast<const uint8_t*>(aligned_addr)
        : k_cache;
    const bool aligned_16b = ((reinterpret_cast<uintptr_t>(k_cache) & 15u) == 0u)
        && ((static_cast<uint64_t>(page_stride_bytes) & 15ull) == 0ull);

    // Preload & decode the first 8-head Q tile (`h_q == 8` native on Mistral 5 Flash -> zero reload!):
    auto load_q_head_tile = [&](int h_base) {
        for (int idx = tx; idx < R * kIndexerHeadTile * kIndexerHeadDim; idx += kIndexerScoreThreads) {
            const int r = idx / (kIndexerHeadTile * kIndexerHeadDim);
            const int rem = idx - r * (kIndexerHeadTile * kIndexerHeadDim);
            const int h = rem >> 7;
            const int d = rem & 127;
            const int grow = global_row0 + r;
            float qv = 0.0f;
            if (local_row0 + r < m_rows && grow < total_m && (h_base + h) < h_q) {
                const uint8_t qb = q_fp8[
                    static_cast<int64_t>(grow) * q_stride_row
                    + static_cast<int64_t>(h_base + h) * q_stride_head
                    + d
                ];
                qv = dsa_fp8_e4m3fn_to_f32(qb);
            }
            q_smem[r][h][d] = qv;
        }
        if (tx < R * kIndexerHeadTile) {
            const int r = tx / kIndexerHeadTile;
            const int h = tx - r * kIndexerHeadTile;
            const int grow = global_row0 + r;
            float wv = 0.0f;
            if (local_row0 + r < m_rows && grow < total_m && (h_base + h) < h_q) {
                wv = weights[static_cast<int64_t>(grow) * w_stride_row + (h_base + h)];
            }
            w_smem[r][h] = wv;
        }
    };

    if (h_q <= kIndexerHeadTile) {
        load_q_head_tile(0);
        __syncthreads();
    }

    const int n_steps = (active_num_sb - 1 - cta) / num_k_ctas + 1;

    // Prime stage 0 (and stage 1 if `same_k` holds) for double-buffered `cp.async`:
    // Keep two scalar registers (`prefetched_pg0`, `prefetched_pg1`) instead of a
    // runtime-indexed `int[2]` array so `nvcc -O3 -arch=sm_121` emits `STACK=0, LOCAL=0`.
    int prefetched_pg0 = -2;
    int prefetched_pg1 = -2;
    {
        const int sb0 = cta;
        const int p0_0 = sb0 * kIndexerSuperblock;
        const int pg0 = resolve_shared_kpool_page<R>(
            block_table, bt_rows, bt_stride, table_width, num_pages, page_size, p0_0, batch_rows, exts
        );
        if (pg0 >= 0) {
            stage_indexer_kpool_sb_async(
                k_cache, aligned_fallback, num_pages, page_size, page_stride_bytes,
                pg0, p0_0 % page_size, k_smem[0], kscale_smem[0], aligned_16b, tx
            );
            prefetched_pg0 = pg0;
        }
        sm121_cp_async_commit();

        if (n_steps > 1) {
            const int sb1 = cta + num_k_ctas;
            const int p0_1 = sb1 * kIndexerSuperblock;
            const int pg1 = resolve_shared_kpool_page<R>(
                block_table, bt_rows, bt_stride, table_width, num_pages, page_size, p0_1, batch_rows, exts
            );
            if (pg1 >= 0) {
                stage_indexer_kpool_sb_async(
                    k_cache, aligned_fallback, num_pages, page_size, page_stride_bytes,
                    pg1, p0_1 % page_size, k_smem[1], kscale_smem[1], aligned_16b, tx
                );
                prefetched_pg1 = pg1;
            }
            sm121_cp_async_commit();
        }
    }

    for (int st = 0; st < n_steps; ++st) {
        const int cur = st & 1;
        const int sb = cta + st * num_k_ctas;
        const int p0 = sb * kIndexerSuperblock;

        if (st + 1 < n_steps) {
            sm121_cp_async_wait<1>();
        } else {
            sm121_cp_async_wait<0>();
        }
        __syncthreads();

        const int shared_pg = (cur == 0) ? prefetched_pg0 : prefetched_pg1;
        if (shared_pg >= 0) {
            // ---------------------------------------------------------------
            // Fast Path (`same_k == true`): ONE `KPool` superblock read shared
            // across all `R` query rows (`R = 3 / 4` MTP verify or prefill)!
            // ---------------------------------------------------------------
            const float k_scale = dsa_decode_k_scale(kscale_smem[cur][lane], use_mx_scale);
            float pair_acc[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) pair_acc[r] = 0.0f;

            for (int h_base = 0; h_base < h_q; h_base += kIndexerHeadTile) {
                if (h_q > kIndexerHeadTile) {
                    __syncthreads();
                    load_q_head_tile(h_base);
                    __syncthreads();
                }

                float dot0[R];
                float dot1[R];
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    dot0[r] = 0.0f;
                    dot1[r] = 0.0f;
                }

                const int h0 = warp * 2;
                const int h1 = warp * 2 + 1;

                // Decode each 16-byte (`uint4`) FP8 key chunk ONCE in registers and reuse across all `R` rows:
                #pragma unroll
                for (int c8 = 0; c8 < 8; ++c8) {
                    const Pack16 kp = k_smem[cur][lane][c8 ^ (lane & 7)];
                    float kf[16];
                    #pragma unroll
                    for (int u = 0; u < 16; ++u) {
                        const uint8_t kb_u = static_cast<uint8_t>(
                            (kp.w[u >> 2] >> ((u & 3) * 8)) & 0xFFu
                        );
                        kf[u] = dsa_fp8_e4m3fn_to_f32(kb_u);
                    }
                    const int d0 = c8 * 16;
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        #pragma unroll
                        for (int u = 0; u < 16; ++u) {
                            dot0[r] = dsa_fmaf_rn(q_smem[r][h0][d0 + u], kf[u], dot0[r]);
                            dot1[r] = dsa_fmaf_rn(q_smem[r][h1][d0 + u], kf[u], dot1[r]);
                        }
                    }
                }

                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const float c_even = dsa_indexer_relu_weighted(dot0[r], w_smem[r][h0]);
                    const float c_odd  = dsa_indexer_relu_weighted(dot1[r], w_smem[r][h1]);
                    const float p_sum  = dsa_fadd_rn(c_even, c_odd);
                    pair_acc[r] = (h_base == 0) ? p_sum : dsa_fadd_rn(pair_acc[r], p_sum);
                }
            }

            #pragma unroll
            for (int r = 0; r < R; ++r) {
                warp_partial_smem[r][warp][lane] = pair_acc[r];
            }
            __syncthreads();

            // Warp `r` (`0 <= warp < R`) finalizes all 32 keys of row `r` + emits `BlockMax-32` via `redux.sync.max.u32`:
            if (warp < R) {
                const int r = warp;
                const int lrow = local_row0 + r;
                const int grow = global_row0 + r;
                if (lrow < m_rows && grow < total_m && p0 < exts[r]) {
                    const int j = p0 + lane;
                    float score = dsa_neg_inf();
                    if (j < exts[r]) {
                        const float sum8 = dsa_indexer_tree_sum4(
                            warp_partial_smem[r][0][lane],
                            warp_partial_smem[r][1][lane],
                            warp_partial_smem[r][2][lane],
                            warp_partial_smem[r][3][lane]
                        );
                        score = dsa_fmul_rn(sum8, k_scale);
                    }
                    if (j < score_stride) {
                        scores_out[static_cast<int64_t>(lrow) * score_stride + j] = score;
                    }
                    const uint32_t ord = (j < exts[r]) ? dsa_f32_to_ord_u32(score) : kDsaOrdNegInf;
                    const uint32_t sb_max = sm121_warp_redux_max_u32(ord);
                    if (lane == 0 && sb < bmax_stride) {
                        bmax_out[static_cast<int64_t>(lrow) * bmax_stride + sb] = sb_max;
                    }
                }
            }
        } else {
            // ---------------------------------------------------------------
            // Fallback Path (`!same_k` ragged request boundary): 1-register
            // `loaded_page` deduplication across contiguous rows sharing a page!
            // ---------------------------------------------------------------
            const int lpage = p0 / page_size;
            int loaded_page = -2;
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const int lrow = local_row0 + r;
                const int grow = global_row0 + r;
                if (lrow < m_rows && grow < total_m && p0 < exts[r]) {
                    const int brow = batch_rows[r];
                    int cur_pg = -1;
                    if (brow >= 0 && brow < bt_rows && lpage >= 0 && lpage < table_width) {
                        cur_pg = block_table[static_cast<int64_t>(brow) * bt_stride + lpage];
                        if (cur_pg < 0 || cur_pg >= num_pages) cur_pg = -1;
                    }
                    if (cur_pg != loaded_page) {
                        __syncthreads();
                        stage_indexer_kpool_sb_async(
                            k_cache, aligned_fallback, num_pages, page_size, page_stride_bytes,
                            cur_pg, p0 % page_size, k_smem[cur], kscale_smem[cur], aligned_16b, tx
                        );
                        sm121_cp_async_commit();
                        sm121_cp_async_wait<0>();
                        __syncthreads();
                        loaded_page = (cur_pg >= 0) ? cur_pg : -2;
                    }

                    const float k_scale = (cur_pg >= 0)
                        ? dsa_decode_k_scale(kscale_smem[cur][lane], use_mx_scale)
                        : 0.0f;
                    float pair_acc = 0.0f;

                    for (int h_base = 0; h_base < h_q; h_base += kIndexerHeadTile) {
                        if (h_q > kIndexerHeadTile) {
                            __syncthreads();
                            load_q_head_tile(h_base);
                            __syncthreads();
                        }
                        float dot0 = 0.0f;
                        float dot1 = 0.0f;
                        const int h0 = warp * 2;
                        const int h1 = warp * 2 + 1;
                        if (cur_pg >= 0) {
                            #pragma unroll
                            for (int c8 = 0; c8 < 8; ++c8) {
                                const Pack16 kp = k_smem[cur][lane][c8 ^ (lane & 7)];
                                const int d0 = c8 * 16;
                                #pragma unroll
                                for (int u = 0; u < 16; ++u) {
                                    const uint8_t kb_u = static_cast<uint8_t>(
                                        (kp.w[u >> 2] >> ((u & 3) * 8)) & 0xFFu
                                    );
                                    const float kf = dsa_fp8_e4m3fn_to_f32(kb_u);
                                    dot0 = dsa_fmaf_rn(q_smem[r][h0][d0 + u], kf, dot0);
                                    dot1 = dsa_fmaf_rn(q_smem[r][h1][d0 + u], kf, dot1);
                                }
                            }
                        }
                        const float c_even = dsa_indexer_relu_weighted(dot0, w_smem[r][h0]);
                        const float c_odd  = dsa_indexer_relu_weighted(dot1, w_smem[r][h1]);
                        const float p_sum  = dsa_fadd_rn(c_even, c_odd);
                        pair_acc = (h_base == 0) ? p_sum : dsa_fadd_rn(pair_acc, p_sum);
                    }

                    warp_partial_smem[r][warp][lane] = pair_acc;
                    __syncthreads();

                    if (warp == 0) {
                        const int j = p0 + lane;
                        float score = dsa_neg_inf();
                        if (j < exts[r] && cur_pg >= 0) {
                            const float sum8 = dsa_indexer_tree_sum4(
                                warp_partial_smem[r][0][lane],
                                warp_partial_smem[r][1][lane],
                                warp_partial_smem[r][2][lane],
                                warp_partial_smem[r][3][lane]
                            );
                            score = dsa_fmul_rn(sum8, k_scale);
                        }
                        if (j < score_stride) {
                            scores_out[static_cast<int64_t>(lrow) * score_stride + j] = score;
                        }
                        const uint32_t ord = (j < exts[r] && cur_pg >= 0)
                            ? dsa_f32_to_ord_u32(score)
                            : kDsaOrdNegInf;
                        const uint32_t sb_max = sm121_warp_redux_max_u32(ord);
                        if (lane == 0 && sb < bmax_stride) {
                            bmax_out[static_cast<int64_t>(lrow) * bmax_stride + sb] = sb_max;
                        }
                    }
                }
            }
        }

        __syncthreads();

        // Prefetch `st + 2` into `k_smem[cur]` while `st + 1` computes in `k_smem[cur ^ 1]`:
        if (st + 2 < n_steps) {
            const int sb_next = cta + (st + 2) * num_k_ctas;
            const int p0_next = sb_next * kIndexerSuperblock;
            const int pg_next = resolve_shared_kpool_page<R>(
                block_table, bt_rows, bt_stride, table_width, num_pages, page_size, p0_next, batch_rows, exts
            );
            if (cur == 0) {
                prefetched_pg0 = pg_next;
            } else {
                prefetched_pg1 = pg_next;
            }
            if (pg_next >= 0) {
                stage_indexer_kpool_sb_async(
                    k_cache, aligned_fallback, num_pages, page_size, page_stride_bytes,
                    pg_next, p0_next % page_size, k_smem[cur], kscale_smem[cur], aligned_16b, tx
                );
            }
            sm121_cp_async_commit();
        }
    }
}

// ============================================================================
// PART 2: Exact `0-ULP` Two-Stage `BlockMax-32` Top-`K` Radix Selector
// ============================================================================

// Inclusive prefix sum over `values[0 .. COUNT - 1]` (`COUNT` power-of-2 in `{256, 512}`):
template <int COUNT>
__device__ __forceinline__ void block_inclusive_scan_u32(
    uint32_t* values,
    uint32_t* warp_sums,
    int tx
) {
    constexpr int kWarps = COUNT / 32;
    const int warp = tx >> 5;
    const int lane = tx & 31;

    uint32_t v = (tx < COUNT) ? values[tx] : 0u;
    #pragma unroll
    for (int s = 0; s < 5; ++s) {
        const uint32_t prior = __shfl_up_sync(0xffffffffu, v, 1 << s);
        if (lane >= (1 << s)) v += prior;
    }
    if (warp < kWarps && lane == 31) {
        warp_sums[warp] = v;
    }
    __syncthreads();

    if (warp == 0) {
        uint32_t wv = (lane < kWarps) ? warp_sums[lane] : 0u;
        #pragma unroll
        for (int s = 0; (1 << s) < kWarps; ++s) {
            const uint32_t prior = __shfl_up_sync(0xffffffffu, wv, 1 << s);
            if (lane >= (1 << s)) wv += prior;
        }
        if (lane < kWarps) {
            warp_sums[lane] = wv;
        }
    }
    __syncthreads();

    if (tx < COUNT) {
        const uint32_t base = (warp > 0) ? warp_sums[warp - 1] : 0u;
        values[tx] = base + v;
    }
    __syncthreads();
}

// 4-pass 8-bit exact `uint32_t` radix threshold + lowest-index tie-break ordered compaction.
// Emits `min(selectable_count, topk)` indices in strictly ascending `map_idx(i)` order!
template <typename KeyFn, typename MapIdxFn>
__device__ __forceinline__ int exact_radix_topk_compact(
    int n_items,
    int topk,
    int tx,
    KeyFn load_key,
    MapIdxFn map_idx,
    uint32_t* sm_hist,   // [257]
    uint32_t* sm_scan,   // [512]
    uint32_t* sm_warp,   // [32]
    uint32_t* sm_ctrl,   // [8]: [0]=thr, [1]=need_eq, [2]=prefix, [3]=above, [4]=done_early, [5]=digit
    int32_t* out_indices,
    bool pad_trailing_neg1
) {
    if (n_items <= 0) {
        if (pad_trailing_neg1) {
            for (int i = tx; i < topk; i += kIndexerTopKThreads) {
                out_indices[i] = -1;
            }
            __syncthreads();
        }
        return 0;
    }

    if (tx == 0) {
        sm_ctrl[0] = kDsaOrdNegInf + 1u;
        sm_ctrl[1] = 0u;
        sm_ctrl[2] = 0u;
        sm_ctrl[3] = 0u;
        sm_ctrl[4] = 0u;
        sm_ctrl[5] = 0u;
    }
    __syncthreads();

    for (int pass = 0; pass < 4; ++pass) {
        if (sm_ctrl[4] != 0u) break;

        if (tx < 257) sm_hist[tx] = 0u;
        __syncthreads();

        const int shift = 24 - 8 * pass;
        const uint32_t want_prefix = sm_ctrl[2];

        for (int i = tx; i < n_items; i += kIndexerTopKThreads) {
            const uint32_t key = load_key(i);
            if (key > kDsaOrdNegInf) {
                if (pass == 0 || (key >> (shift + 8)) == want_prefix) {
                    const uint32_t digit = (key >> shift) & 0xFFu;
                    atomicAdd(&sm_hist[digit], 1u);
                }
            }
        }
        __syncthreads();

        // Reverse suffix scan: `sm_hist[b]` <- count of keys in current bucket with byte >= `b`, `sm_hist[256] = 0`:
        if (tx < 256) {
            sm_scan[tx] = sm_hist[255 - tx];
        }
        __syncthreads();
        block_inclusive_scan_u32<256>(sm_scan, sm_warp, tx);
        if (tx < 256) {
            sm_hist[255 - tx] = sm_scan[tx];
        }
        if (tx == 0) {
            sm_hist[256] = 0u;
        }
        __syncthreads();

        if (pass == 0 && sm_hist[0] <= static_cast<uint32_t>(topk)) {
            if (tx == 0) {
                sm_ctrl[0] = kDsaOrdNegInf + 1u;
                sm_ctrl[1] = sm_hist[0];
                sm_ctrl[4] = 1u;
            }
            __syncthreads();
            break;
        }

        const uint32_t cur_above = sm_ctrl[3];
        if (tx < 256) {
            const uint32_t ge_b = cur_above + sm_hist[tx];
            const uint32_t gt_b = cur_above + sm_hist[tx + 1];
            if (ge_b >= static_cast<uint32_t>(topk) && gt_b < static_cast<uint32_t>(topk)) {
                sm_ctrl[5] = static_cast<uint32_t>(tx);
            }
        }
        __syncthreads();

        if (tx == 0) {
            const uint32_t d = sm_ctrl[5];
            const uint32_t new_above = cur_above + sm_hist[d + 1];
            const uint32_t new_prefix = (want_prefix << 8) | d;
            sm_ctrl[2] = new_prefix;
            sm_ctrl[3] = new_above;
            if (pass == 3) {
                sm_ctrl[0] = new_prefix;
                sm_ctrl[1] = static_cast<uint32_t>(topk) - new_above;
            }
        }
        __syncthreads();
    }

    // Ordered contiguous-slice compaction (`own = ceil_div(n_items, 512)`):
    // Thread `tx` owns `[i_start, i_end)`, so `tx < tx' => all indices of tx < all indices of tx'`.
    const uint32_t thr = sm_ctrl[0];
    const int need_eq = static_cast<int>(sm_ctrl[1]);
    const int own = (n_items + kIndexerTopKThreads - 1) / kIndexerTopKThreads;
    const int i_start = tx * own;
    const int i_end = (i_start + own < n_items) ? (i_start + own) : n_items;

    uint32_t n_gt = 0u;
    uint32_t n_eq = 0u;
    for (int i = i_start; i < i_end; ++i) {
        const uint32_t key = load_key(i);
        if (key > thr) {
            ++n_gt;
        } else if (key == thr) {
            ++n_eq;
        }
    }

    // Scan 1 (`n_eq` exclusive prefix -> exact lowest-index tie budget `sel_eq`):
    sm_scan[tx] = n_eq;
    __syncthreads();
    block_inclusive_scan_u32<kIndexerTopKThreads>(sm_scan, sm_warp, tx);
    const int eq_before = static_cast<int>(sm_scan[tx] - n_eq);
    int sel_eq = need_eq - eq_before;
    if (sel_eq < 0) sel_eq = 0;
    if (sel_eq > static_cast<int>(n_eq)) sel_eq = static_cast<int>(n_eq);
    __syncthreads();

    // Scan 2 (`n_gt + sel_eq` exclusive prefix -> exact ascending output offset `out_pos`):
    const uint32_t my_keep = n_gt + static_cast<uint32_t>(sel_eq);
    sm_scan[tx] = my_keep;
    __syncthreads();
    block_inclusive_scan_u32<kIndexerTopKThreads>(sm_scan, sm_warp, tx);
    const int total_written = static_cast<int>(sm_scan[kIndexerTopKThreads - 1]);
    int out_pos = static_cast<int>(sm_scan[tx] - my_keep);
    __syncthreads();

    if (my_keep > 0u) {
        int taken_eq = 0;
        for (int i = i_start; i < i_end; ++i) {
            const uint32_t key = load_key(i);
            if (key > thr || (key == thr && taken_eq < sel_eq)) {
                if (key == thr) ++taken_eq;
                out_indices[out_pos++] = map_idx(i);
            }
        }
    }

    if (pad_trailing_neg1 && total_written < topk) {
        for (int i = total_written + tx; i < topk; i += kIndexerTopKThreads) {
            out_indices[i] = -1;
        }
    }
    __syncthreads();
    return total_written;
}

__global__ __launch_bounds__(kIndexerTopKThreads, 1) void sm121_indexer_topk_row_kernel(
    const float* scores,
    int64_t score_stride,
    const uint32_t* bmax,
    int64_t bmax_stride,
    const int32_t* seq_lens,
    const int32_t* row_to_batch,
    int batch_group_div,
    const int32_t* cu_seq_lens,
    int num_reqs,
    const int32_t* cu_seqlen_ks,
    const int32_t* cu_seqlen_ke,
    int32_t* topk_out,
    int64_t topk_stride,
    int m_offset,
    int m_rows,
    int total_m,
    int topk,
    int max_width,
    int blockmax_threshold
) {
    const int local_row = static_cast<int>(blockIdx.x);
    if (local_row >= m_rows) return;
    const int global_row = m_offset + local_row;
    if (global_row >= total_m) return;
    const int tx = static_cast<int>(threadIdx.x);

    int unused_brow = 0;
    int ext = 0;
    dsa_resolve_row_meta(
        global_row,
        seq_lens,
        row_to_batch,
        batch_group_div,
        cu_seq_lens,
        num_reqs,
        cu_seqlen_ks,
        cu_seqlen_ke,
        max_width,
        unused_brow,
        ext
    );

    __shared__ uint32_t sm_hist[257];
    __shared__ uint32_t sm_scan[kIndexerTopKThreads];
    __shared__ uint32_t sm_warp[32];
    __shared__ uint32_t sm_ctrl[8];
    __shared__ int32_t sm_super_blocks[kIndexerMaxTopK];

    const float* row_scores = scores + static_cast<int64_t>(local_row) * score_stride;
    const uint32_t* row_bmax = bmax + static_cast<int64_t>(local_row) * bmax_stride;
    int32_t* row_out = topk_out + static_cast<int64_t>(global_row) * topk_stride;

    if (ext <= blockmax_threshold) {
        // 1-stage direct exact radix selection (`ext <= 32768`):
        exact_radix_topk_compact(
            ext,
            topk,
            tx,
            [&](int pos) -> uint32_t {
                return dsa_f32_to_ord_u32(row_scores[pos]);
            },
            [&](int pos) -> int32_t {
                return static_cast<int32_t>(pos);
            },
            sm_hist,
            sm_scan,
            sm_warp,
            sm_ctrl,
            row_out,
            true
        );
        return;
    }

    // 2-stage pigeonhole-exact `BlockMax-32` pruning (`ext > 32768`):
    // Stage 1: select top-`topk` 32-token superblocks in ascending superblock order into SMEM:
    const int num_sb = (ext + kIndexerSuperblock - 1) / kIndexerSuperblock;
    const int k_sb = exact_radix_topk_compact(
        num_sb,
        topk,
        tx,
        [&](int sb) -> uint32_t {
            return row_bmax[sb];
        },
        [&](int sb) -> int32_t {
            return static_cast<int32_t>(sb);
        },
        sm_hist,
        sm_scan,
        sm_warp,
        sm_ctrl,
        sm_super_blocks,
        false
    );

    // Stage 2: exact radix selection over ONLY the `k_sb * 32` surviving tokens
    // (`sm_super_blocks` is strictly ascending => `pos` is strictly ascending => exact lowest-index ties!):
    const int n_cand = k_sb * kIndexerSuperblock;
    exact_radix_topk_compact(
        n_cand,
        topk,
        tx,
        [&](int cand) -> uint32_t {
            const int sb_id = sm_super_blocks[cand >> 5];
            const int pos = (sb_id << 5) + (cand & 31);
            return (sb_id >= 0 && pos < ext) ? dsa_f32_to_ord_u32(row_scores[pos]) : kDsaOrdNegInf;
        },
        [&](int cand) -> int32_t {
            const int sb_id = sm_super_blocks[cand >> 5];
            return static_cast<int32_t>((sb_id << 5) + (cand & 31));
        },
        sm_hist,
        sm_scan,
        sm_warp,
        sm_ctrl,
        row_out,
        true
    );
}

// ============================================================================
// PART 3: SM121 `0-ULP` Batch-Invariant Sparse MQA (`BLOCK_I = 64, SEG_CHUNKS = 2`)
// ============================================================================

struct MqaDynamicSmem {
    float q[kMqaBlockH][kMqaHeadDim + 4];           // 16 * 260 * 4 = 16,640 B (bank-conflict-free)
    float p[2][kMqaBlockH][kMqaBlockI];             // 2 * 16 * 64 * 4 = 8,192 B (half 0 & half 1 BF16 weights)
    float alpha[kMqaBlockH];                        // 64 B
    int32_t chunk_indices[2][kMqaBlockI];           // 512 B
    uint8_t valid_flags[2][kMqaBlockI];             // 128 B
    alignas(16) uint8_t kv_buf[2][kMqaBlockI * kMqaFp8SmemStride];  // 2 * 34,816 = 69,632 B
};
// Total dynamic SMEM = 95,168 B <= 99 KiB (101,376 B) SM120/SM121 per-block limit!
static_assert(sizeof(MqaDynamicSmem) <= 99 * 1024, "MqaDynamicSmem exceeds SM121 99 KiB limit");

__device__ __forceinline__ void mqa_load_q_block(
    const uint16_t* q_bf16,
    int64_t stride_q_token,
    int64_t stride_q_head,
    int row,
    int h0,
    int h_q,
    MqaDynamicSmem* sm,
    int tx
) {
    for (int idx = tx; idx < kMqaBlockH * kMqaHeadDim; idx += kMqaCtaThreads) {
        const int h = idx >> 8;
        const int d = idx & 255;
        float qv = 0.0f;
        if (h0 + h < h_q) {
            const uint16_t bits = q_bf16[
                static_cast<int64_t>(row) * stride_q_token
                + static_cast<int64_t>(h0 + h) * stride_q_head
                + d
            ];
            qv = dsa_bf16_to_f32(bits);
        }
        sm->q[h][d] = qv;
    }
}

__device__ __forceinline__ void mqa_resolve_chunk_indices(
    const int32_t* row_indices,
    int eff_topk,
    int64_t s_kv,
    int chunk_start,
    MqaDynamicSmem* sm,
    int meta_slot,
    int tx
) {
    if (tx < kMqaBlockI) {
        const int pos = chunk_start + tx;
        int32_t idx = -1;
        uint8_t valid = 0u;
        if (pos < eff_topk) {
            idx = row_indices[pos];
            if (idx >= 0 && static_cast<int64_t>(idx) < s_kv) {
                valid = 1u;
            } else {
                idx = -1;
            }
        }
        sm->chunk_indices[meta_slot][tx] = idx;
        sm->valid_flags[meta_slot][tx] = valid;
    }
}

// Stage 64 FP8 (`fp8_ds_mla`, 528-byte = 33 x 16B) KV rows into `sm->kv_buf[buf_slot]` via `cp.async`:
__device__ __forceinline__ void mqa_stage_fp8_chunk_async(
    const uint8_t* kv_u8,
    const uint8_t* aligned_fallback,
    int64_t stride_kv_bytes,
    MqaDynamicSmem* sm,
    int meta_slot,
    int buf_slot,
    bool aligned_16b,
    int tx
) {
    uint8_t* dst_base = sm->kv_buf[buf_slot];
    // 64 rows * 33 chunks of 16 B = 2,112 x 16B copies across 256 threads (9 iterations):
    constexpr int kTotalCopies = kMqaBlockI * (kMqaFp8RowBytes / 16);  // 64 * 33 = 2112
    if (aligned_16b) {
        #pragma unroll
        for (int e = tx; e < kTotalCopies; e += kMqaCtaThreads) {
            const int i = e / 33;
            const int c16 = e - i * 33;
            const bool valid = (sm->valid_flags[meta_slot][i] != 0u);
            const int32_t idx = sm->chunk_indices[meta_slot][i];
            const uint8_t* src = valid
                ? (kv_u8 + static_cast<int64_t>(idx) * stride_kv_bytes + c16 * 16)
                : aligned_fallback;
            sm121_cp_async_16(dst_base + i * kMqaFp8SmemStride + c16 * 16, src, valid);
        }
    } else {
        for (int e = tx; e < kTotalCopies; e += kMqaCtaThreads) {
            const int i = e / 33;
            const int c16 = e - i * 33;
            Pack16 tmp = {{0u, 0u, 0u, 0u}};
            if (sm->valid_flags[meta_slot][i] != 0u) {
                const int32_t idx = sm->chunk_indices[meta_slot][i];
                std::memcpy(&tmp, kv_u8 + static_cast<int64_t>(idx) * stride_kv_bytes + c16 * 16, 16);
            }
            *reinterpret_cast<Pack16*>(dst_base + i * kMqaFp8SmemStride + c16 * 16) = tmp;
        }
    }
}

// Stage 64 BF16 K-halves (`part == 0`, bytes `0..511`) OR V-halves (`part == 1`, bytes `512..1023`)
// into `sm->kv_buf[buf_slot]` (`64 * 528 = 33,792` B <= `34,816` B) via `cp.async`:
__device__ __forceinline__ void mqa_stage_bf16_half_async(
    const uint8_t* kv_u8,
    const uint8_t* aligned_fallback,
    int64_t stride_kv_bytes,
    int part,
    MqaDynamicSmem* sm,
    int meta_slot,
    int buf_slot,
    bool aligned_16b,
    int tx
) {
    uint8_t* dst_base = sm->kv_buf[buf_slot];
    const int64_t part_byte_off = static_cast<int64_t>(part) * kMqaBf16HalfBytes;
    constexpr int kTotalCopies = kMqaBlockI * (kMqaBf16HalfBytes / 16);  // 64 * 32 = 2048
    if (aligned_16b) {
        #pragma unroll
        for (int e = tx; e < kTotalCopies; e += kMqaCtaThreads) {
            const int i = e >> 5;
            const int c16 = e & 31;
            const bool valid = (sm->valid_flags[meta_slot][i] != 0u);
            const int32_t idx = sm->chunk_indices[meta_slot][i];
            const uint8_t* src = valid
                ? (kv_u8 + static_cast<int64_t>(idx) * stride_kv_bytes + part_byte_off + c16 * 16)
                : aligned_fallback;
            sm121_cp_async_16(dst_base + i * kMqaBf16SmemStride + c16 * 16, src, valid);
        }
    } else {
        for (int e = tx; e < kTotalCopies; e += kMqaCtaThreads) {
            const int i = e >> 5;
            const int c16 = e & 31;
            Pack16 tmp = {{0u, 0u, 0u, 0u}};
            if (sm->valid_flags[meta_slot][i] != 0u) {
                const int32_t idx = sm->chunk_indices[meta_slot][i];
                std::memcpy(
                    &tmp,
                    kv_u8 + static_cast<int64_t>(idx) * stride_kv_bytes + part_byte_off + c16 * 16,
                    16
                );
            }
            *reinterpret_cast<Pack16*>(dst_base + i * kMqaBf16SmemStride + c16 * 16) = tmp;
        }
    }
}

// Compute Stage 1 (`Q * K^T`) + Stage 2 (64-key online-softmax update) for one 64-key chunk:
template <bool IS_FP8>
__device__ __forceinline__ void mqa_chunk_qk_softmax(
    MqaDynamicSmem* sm,
    int meta_slot,
    int k_buf_slot,
    int h0,
    int h_q,
    float sm_scale_log2,
    float (&m_g)[2],
    float (&l_g)[2],
    int warp,
    int lane
) {
    const uint8_t* k_base = sm->kv_buf[k_buf_slot];
    const float ninf = dsa_neg_inf();

    float scores[2][2] = {{ninf, ninf}, {ninf, ninf}};
    float sv0_keys[2] = {1.0f, 1.0f};
    float sv1_keys[2] = {1.0f, 1.0f};

    #pragma unroll
    for (int sub_i = 0; sub_i < 2; ++sub_i) {
        const int key_i = lane + sub_i * 32;
        const bool valid_i = (sm->valid_flags[meta_slot][key_i] != 0u);
        if (!valid_i) continue;

        float dot0[2] = {0.0f, 0.0f};
        float dot1[2] = {0.0f, 0.0f};

        if constexpr (IS_FP8) {
            const uint8_t* row_ptr = k_base + key_i * kMqaFp8SmemStride;
            float sk0 = 0.0f, sk1 = 0.0f;
            std::memcpy(&sk0, row_ptr + 512, sizeof(float));
            std::memcpy(&sk1, row_ptr + 516, sizeof(float));
            std::memcpy(&sv0_keys[sub_i], row_ptr + 520, sizeof(float));
            std::memcpy(&sv1_keys[sub_i], row_ptr + 524, sizeof(float));

            #pragma unroll
            for (int c16 = 0; c16 < 8; ++c16) {
                const Pack16 pk0 = *reinterpret_cast<const Pack16*>(row_ptr + c16 * 16);
                const Pack16 pk1 = *reinterpret_cast<const Pack16*>(row_ptr + 128 + c16 * 16);
                const int d0 = c16 * 16;
                #pragma unroll
                for (int u = 0; u < 16; ++u) {
                    const uint8_t b0_u = static_cast<uint8_t>(
                        (pk0.w[u >> 2] >> ((u & 3) * 8)) & 0xFFu
                    );
                    const uint8_t b1_u = static_cast<uint8_t>(
                        (pk1.w[u >> 2] >> ((u & 3) * 8)) & 0xFFu
                    );
                    const float kf0 = dsa_fp8_e4m3fn_to_f32(b0_u);
                    const float kf1 = dsa_fp8_e4m3fn_to_f32(b1_u);
                    dot0[0] = dsa_fmaf_rn(sm->q[warp * 2 + 0][d0 + u], kf0, dot0[0]);
                    dot0[1] = dsa_fmaf_rn(sm->q[warp * 2 + 1][d0 + u], kf0, dot0[1]);
                    dot1[0] = dsa_fmaf_rn(sm->q[warp * 2 + 0][128 + d0 + u], kf1, dot1[0]);
                    dot1[1] = dsa_fmaf_rn(sm->q[warp * 2 + 1][128 + d0 + u], kf1, dot1[1]);
                }
            }
            #pragma unroll
            for (int sub_h = 0; sub_h < 2; ++sub_h) {
                const int hg = h0 + warp * 2 + sub_h;
                if (hg < h_q) {
                    const float qk_unscaled = dsa_fmaf_rn(dot0[sub_h], sk0, dsa_fmul_rn(dot1[sub_h], sk1));
                    scores[sub_h][sub_i] = dsa_fmul_rn(qk_unscaled, sm_scale_log2);
                }
            }
        } else {
            const uint8_t* row_ptr = k_base + key_i * kMqaBf16SmemStride;
            #pragma unroll
            for (int c8 = 0; c8 < 16; ++c8) {
                const Pack16 pk0 = *reinterpret_cast<const Pack16*>(row_ptr + c8 * 16);
                const Pack16 pk1 = *reinterpret_cast<const Pack16*>(row_ptr + 256 + c8 * 16);
                const int d0 = c8 * 8;
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const uint16_t b0_u = static_cast<uint16_t>(
                        (pk0.w[u >> 1] >> ((u & 1) * 16)) & 0xFFFFu
                    );
                    const uint16_t b1_u = static_cast<uint16_t>(
                        (pk1.w[u >> 1] >> ((u & 1) * 16)) & 0xFFFFu
                    );
                    const float kf0 = dsa_bf16_to_f32(b0_u);
                    const float kf1 = dsa_bf16_to_f32(b1_u);
                    dot0[0] = dsa_fmaf_rn(sm->q[warp * 2 + 0][d0 + u], kf0, dot0[0]);
                    dot0[1] = dsa_fmaf_rn(sm->q[warp * 2 + 1][d0 + u], kf0, dot0[1]);
                    dot1[0] = dsa_fmaf_rn(sm->q[warp * 2 + 0][128 + d0 + u], kf1, dot1[0]);
                    dot1[1] = dsa_fmaf_rn(sm->q[warp * 2 + 1][128 + d0 + u], kf1, dot1[1]);
                }
            }
            #pragma unroll
            for (int sub_h = 0; sub_h < 2; ++sub_h) {
                const int hg = h0 + warp * 2 + sub_h;
                if (hg < h_q) {
                    const float qk_unscaled = dsa_fadd_rn(dot0[sub_h], dot1[sub_h]);
                    scores[sub_h][sub_i] = dsa_fmul_rn(qk_unscaled, sm_scale_log2);
                }
            }
        }
    }

    // Exact 64-key chunk online-softmax update per head (`sub_h = 0, 1` inside warp `warp`):
    #pragma unroll
    for (int sub_h = 0; sub_h < 2; ++sub_h) {
        const int h_local = warp * 2 + sub_h;
        const float pair_max = dsa_fmax(scores[sub_h][0], scores[sub_h][1]);
        const float tile_max = sm121_warp_max_f32(pair_max);
        const float m_prev = m_g[sub_h];
        const float m_new = dsa_fmax(m_prev, tile_max);
        const float alpha = (m_prev == ninf) ? 0.0f : dsa_exp2f(dsa_fsub_rn(m_prev, m_new));

        const float p0 = (scores[sub_h][0] == ninf) ? 0.0f : dsa_exp2f(dsa_fsub_rn(scores[sub_h][0], m_new));
        const float p1 = (scores[sub_h][1] == ninf) ? 0.0f : dsa_exp2f(dsa_fsub_rn(scores[sub_h][1], m_new));

        const float pair_sum = dsa_fadd_rn(p0, p1);
        const float row_sum = sm121_warp_tree_sum_f32(pair_sum);

        l_g[sub_h] = dsa_fmaf_rn(l_g[sub_h], alpha, row_sum);
        m_g[sub_h] = m_new;

        if (lane == 0) {
            sm->alpha[h_local] = alpha;
        }
        if constexpr (IS_FP8) {
            sm->p[0][h_local][lane]      = dsa_round_bf16_f32(dsa_fmul_rn(p0, sv0_keys[0]));
            sm->p[0][h_local][lane + 32] = dsa_round_bf16_f32(dsa_fmul_rn(p1, sv0_keys[1]));
            sm->p[1][h_local][lane]      = dsa_round_bf16_f32(dsa_fmul_rn(p0, sv1_keys[0]));
            sm->p[1][h_local][lane + 32] = dsa_round_bf16_f32(dsa_fmul_rn(p1, sv1_keys[1]));
        } else {
            const float pb0 = dsa_round_bf16_f32(p0);
            const float pb1 = dsa_round_bf16_f32(p1);
            sm->p[0][h_local][lane]      = pb0;
            sm->p[0][h_local][lane + 32] = pb1;
            sm->p[1][h_local][lane]      = pb0;
            sm->p[1][h_local][lane + 32] = pb1;
        }
    }
}

// Compute Stage 3 (`O_g = O_g * alpha + P * V`) across `16` heads x `256` dims (`8` dims/lane):
template <bool IS_FP8>
__device__ __forceinline__ void mqa_chunk_pv_accum(
    const MqaDynamicSmem* sm,
    int meta_slot,
    int v_buf_slot,
    float (&O_g)[2][8],
    int warp,
    int lane
) {
    const int h0_local = warp * 2 + 0;
    const int h1_local = warp * 2 + 1;
    const int half = lane >> 4;   // 0 for dims 0..127, 1 for dims 128..255
    const int d0 = lane * 8;      // 0..248

    const float a0 = sm->alpha[h0_local];
    const float a1 = sm->alpha[h1_local];
    #pragma unroll
    for (int v = 0; v < 8; ++v) {
        O_g[0][v] = dsa_fmul_rn(O_g[0][v], a0);
        O_g[1][v] = dsa_fmul_rn(O_g[1][v], a1);
    }

    const uint8_t* v_base = sm->kv_buf[v_buf_slot];
    for (int i = 0; i < kMqaBlockI; ++i) {
        if (sm->valid_flags[meta_slot][i] == 0u) continue;
        const float p0 = sm->p[half][h0_local][i];
        const float p1 = sm->p[half][h1_local][i];

        float vf[8];
        if constexpr (IS_FP8) {
            const uint8_t* row_v = v_base + i * kMqaFp8SmemStride + 256 + d0;
            const uint2 raw2 = *reinterpret_cast<const uint2*>(row_v);
            #pragma unroll
            for (int v = 0; v < 4; ++v) {
                vf[v] = dsa_fp8_e4m3fn_to_f32(
                    static_cast<uint8_t>((raw2.x >> (v * 8)) & 0xFFu)
                );
                vf[4 + v] = dsa_fp8_e4m3fn_to_f32(
                    static_cast<uint8_t>((raw2.y >> (v * 8)) & 0xFFu)
                );
            }
        } else {
            const uint8_t* row_v = v_base + i * kMqaBf16SmemStride + d0 * 2;
            const Pack16 pv16 = *reinterpret_cast<const Pack16*>(row_v);
            #pragma unroll
            for (int v = 0; v < 8; ++v) {
                const uint16_t bv_u = static_cast<uint16_t>(
                    (pv16.w[v >> 1] >> ((v & 1) * 16)) & 0xFFFFu
                );
                vf[v] = dsa_bf16_to_f32(bv_u);
            }
        }

        #pragma unroll
        for (int v = 0; v < 8; ++v) {
            O_g[0][v] = dsa_fmaf_rn(p0, vf[v], O_g[0][v]);
            O_g[1][v] = dsa_fmaf_rn(p1, vf[v], O_g[1][v]);
        }
    }
}

// Single-CTA `extend` (`M >= 8`): folds all fixed `(64, 2)` 128-key segments `0 .. num_segments - 1`
// in registers with double-buffered SM121 `cp.async` staging.
template <bool IS_FP8>
__global__ __launch_bounds__(kMqaCtaThreads, 1) void sm121_sparse_mqa_extend_kernel(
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
    float sm_scale_log2
) {
    extern __shared__ uint8_t raw_smem[];
    MqaDynamicSmem* sm = reinterpret_cast<MqaDynamicSmem*>(raw_smem);

    const int row = static_cast<int>(blockIdx.x);
    const int hg_idx = static_cast<int>(blockIdx.y);
    if (row >= s_q) return;

    const int h0 = hg_idx * kMqaBlockH;
    const int tx = static_cast<int>(threadIdx.x);
    const int warp = tx >> 5;
    const int lane = tx & 31;

    int eff_topk = index_topk;
    if (topk_length != nullptr) {
        const int tl = topk_length[row];
        if (tl < eff_topk) eff_topk = tl;
    }
    if (eff_topk < 0) eff_topk = 0;

    const int active_chunks = (eff_topk + kMqaBlockI - 1) / kMqaBlockI;
    const int32_t* row_indices = indices + static_cast<int64_t>(row) * stride_indices_token;

    const uintptr_t aligned_addr = (reinterpret_cast<uintptr_t>(kv_u8) + 15u) & ~uintptr_t(15u);
    const uint8_t* aligned_fallback = (s_kv > 0 && stride_kv_bytes >= 32)
        ? reinterpret_cast<const uint8_t*>(aligned_addr)
        : kv_u8;
    const bool aligned_16b = ((reinterpret_cast<uintptr_t>(kv_u8) & 15u) == 0u)
        && ((static_cast<uint64_t>(stride_kv_bytes) & 15ull) == 0ull);

    mqa_load_q_block(q_bf16, stride_q_token, stride_q_head, row, h0, h_q, sm, tx);

    float M_acc[2] = {dsa_neg_inf(), dsa_neg_inf()};
    float L_acc[2] = {0.0f, 0.0f};
    float O_acc[2][8] = {};

    float m_g[2] = {dsa_neg_inf(), dsa_neg_inf()};
    float l_g[2] = {0.0f, 0.0f};
    float O_g[2][8] = {};

    if (active_chunks > 0) {
        if constexpr (IS_FP8) {
            mqa_resolve_chunk_indices(row_indices, eff_topk, s_kv, 0, sm, 0, tx);
            if (active_chunks > 1) {
                mqa_resolve_chunk_indices(row_indices, eff_topk, s_kv, kMqaBlockI, sm, 1, tx);
            }
            __syncthreads();
            mqa_stage_fp8_chunk_async(kv_u8, aligned_fallback, stride_kv_bytes, sm, 0, 0, aligned_16b, tx);
            sm121_cp_async_commit();
            if (active_chunks > 1) {
                mqa_stage_fp8_chunk_async(kv_u8, aligned_fallback, stride_kv_bytes, sm, 1, 1, aligned_16b, tx);
                sm121_cp_async_commit();
            }

            for (int c = 0; c < active_chunks; ++c) {
                const int cur = c & 1;
                if ((c % kMqaSegChunks) == 0) {
                    m_g[0] = dsa_neg_inf();
                    m_g[1] = dsa_neg_inf();
                    l_g[0] = 0.0f;
                    l_g[1] = 0.0f;
                    #pragma unroll
                    for (int v = 0; v < 8; ++v) {
                        O_g[0][v] = 0.0f;
                        O_g[1][v] = 0.0f;
                    }
                }

                if (c + 1 < active_chunks) {
                    sm121_cp_async_wait<1>();
                } else {
                    sm121_cp_async_wait<0>();
                }
                __syncthreads();

                mqa_chunk_qk_softmax<true>(sm, cur, cur, h0, h_q, sm_scale_log2, m_g, l_g, warp, lane);
                __syncthreads();
                mqa_chunk_pv_accum<true>(sm, cur, cur, O_g, warp, lane);
                __syncthreads();

                if (c + 2 < active_chunks) {
                    mqa_resolve_chunk_indices(row_indices, eff_topk, s_kv, (c + 2) * kMqaBlockI, sm, cur, tx);
                    __syncthreads();
                    mqa_stage_fp8_chunk_async(kv_u8, aligned_fallback, stride_kv_bytes, sm, cur, cur, aligned_16b, tx);
                    sm121_cp_async_commit();
                }

                if ((c % kMqaSegChunks) == (kMqaSegChunks - 1) || (c == active_chunks - 1)) {
                    dsa_mqa_fold_segment_8(M_acc[0], L_acc[0], O_acc[0], m_g[0], l_g[0], O_g[0]);
                    dsa_mqa_fold_segment_8(M_acc[1], L_acc[1], O_acc[1], m_g[1], l_g[1], O_g[1]);
                }
            }
        } else {
            // BF16 KV double-buffered K/V ping-pong (`K[c]` in `buf[0]`, `V[c]` overlapped into `buf[1]`):
            mqa_resolve_chunk_indices(row_indices, eff_topk, s_kv, 0, sm, 0, tx);
            __syncthreads();
            mqa_stage_bf16_half_async(kv_u8, aligned_fallback, stride_kv_bytes, 0, sm, 0, 0, aligned_16b, tx);
            sm121_cp_async_commit();

            for (int c = 0; c < active_chunks; ++c) {
                const int meta_cur = c & 1;
                const int meta_nxt = meta_cur ^ 1;
                if ((c % kMqaSegChunks) == 0) {
                    m_g[0] = dsa_neg_inf();
                    m_g[1] = dsa_neg_inf();
                    l_g[0] = 0.0f;
                    l_g[1] = 0.0f;
                    #pragma unroll
                    for (int v = 0; v < 8; ++v) {
                        O_g[0][v] = 0.0f;
                        O_g[1][v] = 0.0f;
                    }
                }

                sm121_cp_async_wait<0>();
                __syncthreads();

                // Overlapped async fetch of `V[c]` into `buf[1]` + next chunk indices while `Q * K[c]^T` runs:
                mqa_stage_bf16_half_async(kv_u8, aligned_fallback, stride_kv_bytes, 1, sm, meta_cur, 1, aligned_16b, tx);
                sm121_cp_async_commit();
                if (c + 1 < active_chunks) {
                    mqa_resolve_chunk_indices(row_indices, eff_topk, s_kv, (c + 1) * kMqaBlockI, sm, meta_nxt, tx);
                }

                mqa_chunk_qk_softmax<false>(sm, meta_cur, 0, h0, h_q, sm_scale_log2, m_g, l_g, warp, lane);
                sm121_cp_async_wait<0>();
                __syncthreads();

                // Overlapped async fetch of `K[c + 1]` into `buf[0]` while `P[c] * V[c]` runs:
                if (c + 1 < active_chunks) {
                    mqa_stage_bf16_half_async(kv_u8, aligned_fallback, stride_kv_bytes, 0, sm, meta_nxt, 0, aligned_16b, tx);
                    sm121_cp_async_commit();
                }

                mqa_chunk_pv_accum<false>(sm, meta_cur, 1, O_g, warp, lane);
                __syncthreads();

                if ((c % kMqaSegChunks) == (kMqaSegChunks - 1) || (c == active_chunks - 1)) {
                    dsa_mqa_fold_segment_8(M_acc[0], L_acc[0], O_acc[0], m_g[0], l_g[0], O_g[0]);
                    dsa_mqa_fold_segment_8(M_acc[1], L_acc[1], O_acc[1], m_g[1], l_g[1], O_g[1]);
                }
            }
        }
    }

    // Write exact BF16 output + natural-log `lse` & `max_logits`:
    const int d0 = lane * 8;
    #pragma unroll
    for (int sub_h = 0; sub_h < 2; ++sub_h) {
        const int hg = h0 + warp * 2 + sub_h;
        if (hg < h_q) {
            uint16_t obf[8];
            float max_l = dsa_neg_inf();
            float lse_v = dsa_pos_inf();
            dsa_mqa_finalize_8(M_acc[sub_h], L_acc[sub_h], O_acc[sub_h], obf, max_l, lse_v);
            uint16_t* dst_o = out_bf16
                + static_cast<int64_t>(row) * stride_out_token
                + static_cast<int64_t>(hg) * stride_out_head
                + d0;
            #pragma unroll
            for (int v = 0; v < 8; ++v) {
                dst_o[v] = obf[v];
            }
            if (lane == 0) {
                const int64_t loff = static_cast<int64_t>(row) * stride_lse_token
                    + static_cast<int64_t>(hg) * stride_lse_head;
                lse_out[loff] = lse_v;
                max_logits_out[loff] = max_l;
            }
        }
    }
}

// Multi-CTA split-`I` `decode` (`M < 8`): 1 CTA per `(row, head_group, seg)` computing the
// EXACT SAME 128-key segment `(O_seg, m_seg, l_seg)` (`SEG_CHUNKS = 2` x `BLOCK_I = 64`).
template <bool IS_FP8>
__global__ __launch_bounds__(kMqaCtaThreads, 1) void sm121_sparse_mqa_decode_split_kernel(
    const uint16_t* q_bf16,
    int64_t stride_q_token,
    int64_t stride_q_head,
    const uint8_t* kv_u8,
    int64_t stride_kv_bytes,
    int64_t s_kv,
    const int32_t* indices,
    int64_t stride_indices_token,
    const int32_t* topk_length,
    float* partial_o,       // [s_q, num_segments, h_q, 256]
    float* partial_stats,   // [s_q, num_segments, h_q, 2]
    int s_q,
    int h_q,
    int index_topk,
    int num_segments,
    float sm_scale_log2
) {
    extern __shared__ uint8_t raw_smem[];
    MqaDynamicSmem* sm = reinterpret_cast<MqaDynamicSmem*>(raw_smem);

    const int row = static_cast<int>(blockIdx.x);
    const int hg_idx = static_cast<int>(blockIdx.y);
    const int seg = static_cast<int>(blockIdx.z);
    if (row >= s_q || seg >= num_segments) return;

    const int h0 = hg_idx * kMqaBlockH;
    const int tx = static_cast<int>(threadIdx.x);
    const int warp = tx >> 5;
    const int lane = tx & 31;

    int eff_topk = index_topk;
    if (topk_length != nullptr) {
        const int tl = topk_length[row];
        if (tl < eff_topk) eff_topk = tl;
    }
    if (eff_topk < 0) eff_topk = 0;

    const int seg_start = seg * kMqaSegmentKeys;
    float m_g[2] = {dsa_neg_inf(), dsa_neg_inf()};
    float l_g[2] = {0.0f, 0.0f};
    float O_g[2][8] = {};

    if (seg_start < eff_topk) {
        const int seg_chunks_active = ((seg_start + kMqaBlockI) < eff_topk) ? 2 : 1;
        const int32_t* row_indices = indices + static_cast<int64_t>(row) * stride_indices_token;

        const uintptr_t aligned_addr = (reinterpret_cast<uintptr_t>(kv_u8) + 15u) & ~uintptr_t(15u);
        const uint8_t* aligned_fallback = (s_kv > 0 && stride_kv_bytes >= 32)
            ? reinterpret_cast<const uint8_t*>(aligned_addr)
            : kv_u8;
        const bool aligned_16b = ((reinterpret_cast<uintptr_t>(kv_u8) & 15u) == 0u)
            && ((static_cast<uint64_t>(stride_kv_bytes) & 15ull) == 0ull);

        mqa_load_q_block(q_bf16, stride_q_token, stride_q_head, row, h0, h_q, sm, tx);

        if constexpr (IS_FP8) {
            mqa_resolve_chunk_indices(row_indices, eff_topk, s_kv, seg_start, sm, 0, tx);
            if (seg_chunks_active > 1) {
                mqa_resolve_chunk_indices(row_indices, eff_topk, s_kv, seg_start + kMqaBlockI, sm, 1, tx);
            }
            __syncthreads();
            mqa_stage_fp8_chunk_async(kv_u8, aligned_fallback, stride_kv_bytes, sm, 0, 0, aligned_16b, tx);
            sm121_cp_async_commit();
            if (seg_chunks_active > 1) {
                mqa_stage_fp8_chunk_async(kv_u8, aligned_fallback, stride_kv_bytes, sm, 1, 1, aligned_16b, tx);
                sm121_cp_async_commit();
            }

            for (int c = 0; c < seg_chunks_active; ++c) {
                if (c + 1 < seg_chunks_active) {
                    sm121_cp_async_wait<1>();
                } else {
                    sm121_cp_async_wait<0>();
                }
                __syncthreads();
                mqa_chunk_qk_softmax<true>(sm, c, c, h0, h_q, sm_scale_log2, m_g, l_g, warp, lane);
                __syncthreads();
                mqa_chunk_pv_accum<true>(sm, c, c, O_g, warp, lane);
                __syncthreads();
            }
        } else {
            mqa_resolve_chunk_indices(row_indices, eff_topk, s_kv, seg_start, sm, 0, tx);
            __syncthreads();
            mqa_stage_bf16_half_async(kv_u8, aligned_fallback, stride_kv_bytes, 0, sm, 0, 0, aligned_16b, tx);
            sm121_cp_async_commit();

            for (int c = 0; c < seg_chunks_active; ++c) {
                const int meta_cur = c & 1;
                const int meta_nxt = meta_cur ^ 1;
                sm121_cp_async_wait<0>();
                __syncthreads();
                mqa_stage_bf16_half_async(kv_u8, aligned_fallback, stride_kv_bytes, 1, sm, meta_cur, 1, aligned_16b, tx);
                sm121_cp_async_commit();
                if (c + 1 < seg_chunks_active) {
                    mqa_resolve_chunk_indices(row_indices, eff_topk, s_kv, seg_start + kMqaBlockI, sm, meta_nxt, tx);
                }

                mqa_chunk_qk_softmax<false>(sm, meta_cur, 0, h0, h_q, sm_scale_log2, m_g, l_g, warp, lane);
                sm121_cp_async_wait<0>();
                __syncthreads();

                if (c + 1 < seg_chunks_active) {
                    mqa_stage_bf16_half_async(kv_u8, aligned_fallback, stride_kv_bytes, 0, sm, meta_nxt, 0, aligned_16b, tx);
                    sm121_cp_async_commit();
                }
                mqa_chunk_pv_accum<false>(sm, meta_cur, 1, O_g, warp, lane);
                __syncthreads();
            }
        }
    }

    // Write unnormalized base-2 segment state `(O_g, m_g, l_g)` to workspace:
    const int d0 = lane * 8;
    #pragma unroll
    for (int sub_h = 0; sub_h < 2; ++sub_h) {
        const int hg = h0 + warp * 2 + sub_h;
        if (hg < h_q) {
            const int64_t base_idx = (static_cast<int64_t>(row) * num_segments + seg) * h_q + hg;
            float* dst_po = partial_o + base_idx * kMqaHeadDim + d0;
            #pragma unroll
            for (int v = 0; v < 8; ++v) {
                dst_po[v] = O_g[sub_h][v];
            }
            if (lane == 0) {
                partial_stats[base_idx * 2 + 0] = m_g[sub_h];
                partial_stats[base_idx * 2 + 1] = l_g[sub_h];
            }
        }
    }
}

// Deterministic segment-order merge (`seg = 0, 1, ..., num_segments - 1`) producing
// 100% `0-ULP` bit-for-bit identical output to `sm121_sparse_mqa_extend_kernel`!
__global__ __launch_bounds__(kMqaCtaThreads, 2) void sm121_sparse_mqa_merge_kernel(
    const float* partial_o,
    const float* partial_stats,
    uint16_t* out_bf16,
    int64_t stride_out_token,
    int64_t stride_out_head,
    float* max_logits_out,
    float* lse_out,
    int64_t stride_lse_token,
    int64_t stride_lse_head,
    int s_q,
    int h_q,
    int num_segments
) {
    const int row = static_cast<int>(blockIdx.x);
    const int hg_idx = static_cast<int>(blockIdx.y);
    if (row >= s_q) return;

    const int h0 = hg_idx * kMqaBlockH;
    const int tx = static_cast<int>(threadIdx.x);
    const int warp = tx >> 5;
    const int lane = tx & 31;
    const int d0 = lane * 8;

    #pragma unroll
    for (int sub_h = 0; sub_h < 2; ++sub_h) {
        const int hg = h0 + warp * 2 + sub_h;
        if (hg < h_q) {
            float M_acc = dsa_neg_inf();
            float L_acc = 0.0f;
            float O_acc[8] = {};

            for (int seg = 0; seg < num_segments; ++seg) {
                const int64_t base_idx = (static_cast<int64_t>(row) * num_segments + seg) * h_q + hg;
                const float m_seg = partial_stats[base_idx * 2 + 0];
                const float l_seg = partial_stats[base_idx * 2 + 1];
                const float* src_po = partial_o + base_idx * kMqaHeadDim + d0;
                float O_seg[8];
                #pragma unroll
                for (int v = 0; v < 8; ++v) {
                    O_seg[v] = src_po[v];
                }
                dsa_mqa_fold_segment_8(M_acc, L_acc, O_acc, m_seg, l_seg, O_seg);
            }

            uint16_t obf[8];
            float max_l = dsa_neg_inf();
            float lse_v = dsa_pos_inf();
            dsa_mqa_finalize_8(M_acc, L_acc, O_acc, obf, max_l, lse_v);

            uint16_t* dst_o = out_bf16
                + static_cast<int64_t>(row) * stride_out_token
                + static_cast<int64_t>(hg) * stride_out_head
                + d0;
            #pragma unroll
            for (int v = 0; v < 8; ++v) {
                dst_o[v] = obf[v];
            }
            if (lane == 0) {
                const int64_t loff = static_cast<int64_t>(row) * stride_lse_token
                    + static_cast<int64_t>(hg) * stride_lse_head;
                lse_out[loff] = lse_v;
                max_logits_out[loff] = max_l;
            }
        }
    }
}

static bool ensure_mqa_smem_configured() {
    static bool s_configured = false;
    if (s_configured) return true;
    const int smem_bytes = static_cast<int>(sizeof(MqaDynamicSmem));
    if (cudaFuncSetAttribute(
            sm121_sparse_mqa_extend_kernel<true>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            smem_bytes) != cudaSuccess) return false;
    if (cudaFuncSetAttribute(
            sm121_sparse_mqa_extend_kernel<false>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            smem_bytes) != cudaSuccess) return false;
    if (cudaFuncSetAttribute(
            sm121_sparse_mqa_decode_split_kernel<true>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            smem_bytes) != cudaSuccess) return false;
    if (cudaFuncSetAttribute(
            sm121_sparse_mqa_decode_split_kernel<false>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            smem_bytes) != cudaSuccess) return false;
    s_configured = true;
    return true;
}

}  // namespace

// ============================================================================
// Extern "C" ABI for `/opt/spark-nemochonk/libsm121_dsa_indexer.so`
// ============================================================================

extern "C" int sm121_dsa_abi_version() {
    return 1;
}

// Compute scratch byte requirement for `m_tile_rows` rows at `max_width`:
// - `Scores`: `[m_tile_rows, aligned_width]` float32
// - `BlockMax`: `[m_tile_rows, num_sb]` uint32
extern "C" size_t sm121_indexer_scratch_bytes(int m_tile_rows, int max_width) {
    if (m_tile_rows <= 0 || max_width <= 0) return 256u;
    const size_t num_sb = static_cast<size_t>((max_width + kIndexerSuperblock - 1) / kIndexerSuperblock);
    const size_t aligned_w = num_sb * kIndexerSuperblock;
    const size_t scores_bytes = ((static_cast<size_t>(m_tile_rows) * aligned_w * sizeof(float)) + 255u) & ~size_t(255u);
    const size_t bmax_bytes = ((static_cast<size_t>(m_tile_rows) * num_sb * sizeof(uint32_t)) + 255u) & ~size_t(255u);
    return scores_bytes + bmax_bytes;
}

// Launch AoT SM121 Multi-Row `KPool` Scorer (`row_group in {0=auto, 1, 3, 4}`) +
// Two-Stage `BlockMax-32` Top-`K` Selector with automatic row-tiling inside `scratch_bytes`:
extern "C" int sm121_indexer_launch(
    const void* q_fp8,
    int64_t q_stride_row,
    int64_t q_stride_head,
    const void* weights,
    int64_t w_stride_row,
    const void* k_cache,
    int num_pages,
    int page_size,
    int64_t page_stride_bytes,
    int use_mx_scale,
    const void* block_table,
    int bt_rows,
    int64_t bt_stride,
    int table_width,
    const void* seq_lens,
    const void* row_to_batch,
    int batch_group_div,
    const void* cu_seq_lens,
    int num_reqs,
    const void* cu_seqlen_ks,
    const void* cu_seqlen_ke,
    void* topk_out,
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
    if (total_m <= 0) return 0;
    if (q_fp8 == nullptr || weights == nullptr || k_cache == nullptr || block_table == nullptr || topk_out == nullptr) {
        return -1;
    }
    if (page_size <= 0 || (page_size % kIndexerSuperblock) != 0 || h_q <= 0 || (h_q % kIndexerHeadTile) != 0 || h_q > 64) {
        return -2;
    }
    if (topk <= 0 || topk > kIndexerMaxTopK) {
        return -3;
    }

    const int eff_width = std::max(1, max_width);
    const int num_sb = (eff_width + kIndexerSuperblock - 1) / kIndexerSuperblock;
    const int64_t score_stride = static_cast<int64_t>(num_sb) * kIndexerSuperblock;
    const int64_t bmax_stride = static_cast<int64_t>(num_sb);

    // Choose request-aligned `row_group in {1, 3, 4}`:
    int rg = row_group;
    if (rg != 1 && rg != 3 && rg != 4) {
        if (total_m == 1) {
            rg = 1;
        } else if (total_m > 96 || ((total_m + 3) / 4) < ((total_m + 2) / 3)) {
            rg = 4;
        } else {
            rg = 3;
        }
    }

    const size_t per_row_bytes = static_cast<size_t>(score_stride) * sizeof(float)
        + static_cast<size_t>(bmax_stride) * sizeof(uint32_t);
    if (scratch == nullptr || scratch_bytes < sm121_indexer_scratch_bytes(1, eff_width)) {
        return -4;
    }

    // Tile `m_rows` in multiples of `12` (`lcm(3, 4) = 12`) so `row_group = 3 / 4` never splits across sub-batches:
    int max_tile_m = static_cast<int>((scratch_bytes > 512u ? (scratch_bytes - 512u) : 0u) / std::max<size_t>(1u, per_row_bytes));
    if (max_tile_m >= total_m) {
        max_tile_m = total_m;
    } else if (max_tile_m >= 12) {
        max_tile_m = (max_tile_m / 12) * 12;
    } else if (max_tile_m >= rg) {
        max_tile_m = (max_tile_m / rg) * rg;
    }
    if (max_tile_m < 1) max_tile_m = 1;

    const size_t scores_bytes = ((static_cast<size_t>(max_tile_m) * static_cast<size_t>(score_stride) * sizeof(float)) + 255u) & ~size_t(255u);
    if (scores_bytes + static_cast<size_t>(max_tile_m) * static_cast<size_t>(bmax_stride) * sizeof(uint32_t) > scratch_bytes) {
        return -4;
    }

    float* scores_buf = reinterpret_cast<float*>(scratch);
    uint32_t* bmax_buf = reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(scratch) + scores_bytes);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int eff_bm_thr = (blockmax_threshold > 0) ? blockmax_threshold : kIndexerBlockMaxThreshold;

    // 48-SM GB10 wave-aligned CTA target (`144` = 3 waves of 48 for `<= 256K`, `288` = 6 waves of 48 for `> 256K`):
    const int target_total_ctas = (eff_width > 262144) ? 288 : 144;

    for (int m0 = 0; m0 < total_m; m0 += max_tile_m) {
        const int cur_m = std::min(max_tile_m, total_m - m0);
        const int row_blocks = (cur_m + rg - 1) / rg;
        int num_k_ctas = std::max(1, target_total_ctas / std::max(1, row_blocks));
        if (num_k_ctas > num_sb) num_k_ctas = num_sb;

        const dim3 score_grid(static_cast<unsigned int>(num_k_ctas), static_cast<unsigned int>(row_blocks), 1u);
        if (rg == 1) {
            sm121_indexer_score_kpool_kernel<1><<<score_grid, kIndexerScoreThreads, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(q_fp8),
                q_stride_row,
                q_stride_head,
                reinterpret_cast<const float*>(weights),
                w_stride_row,
                reinterpret_cast<const uint8_t*>(k_cache),
                num_pages,
                page_size,
                page_stride_bytes,
                use_mx_scale,
                reinterpret_cast<const int32_t*>(block_table),
                bt_rows,
                bt_stride,
                table_width,
                reinterpret_cast<const int32_t*>(seq_lens),
                reinterpret_cast<const int32_t*>(row_to_batch),
                batch_group_div,
                reinterpret_cast<const int32_t*>(cu_seq_lens),
                num_reqs,
                reinterpret_cast<const int32_t*>(cu_seqlen_ks),
                reinterpret_cast<const int32_t*>(cu_seqlen_ke),
                scores_buf,
                score_stride,
                bmax_buf,
                bmax_stride,
                m0,
                cur_m,
                total_m,
                h_q,
                eff_width
            );
        } else if (rg == 3) {
            sm121_indexer_score_kpool_kernel<3><<<score_grid, kIndexerScoreThreads, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(q_fp8),
                q_stride_row,
                q_stride_head,
                reinterpret_cast<const float*>(weights),
                w_stride_row,
                reinterpret_cast<const uint8_t*>(k_cache),
                num_pages,
                page_size,
                page_stride_bytes,
                use_mx_scale,
                reinterpret_cast<const int32_t*>(block_table),
                bt_rows,
                bt_stride,
                table_width,
                reinterpret_cast<const int32_t*>(seq_lens),
                reinterpret_cast<const int32_t*>(row_to_batch),
                batch_group_div,
                reinterpret_cast<const int32_t*>(cu_seq_lens),
                num_reqs,
                reinterpret_cast<const int32_t*>(cu_seqlen_ks),
                reinterpret_cast<const int32_t*>(cu_seqlen_ke),
                scores_buf,
                score_stride,
                bmax_buf,
                bmax_stride,
                m0,
                cur_m,
                total_m,
                h_q,
                eff_width
            );
        } else {
            sm121_indexer_score_kpool_kernel<4><<<score_grid, kIndexerScoreThreads, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(q_fp8),
                q_stride_row,
                q_stride_head,
                reinterpret_cast<const float*>(weights),
                w_stride_row,
                reinterpret_cast<const uint8_t*>(k_cache),
                num_pages,
                page_size,
                page_stride_bytes,
                use_mx_scale,
                reinterpret_cast<const int32_t*>(block_table),
                bt_rows,
                bt_stride,
                table_width,
                reinterpret_cast<const int32_t*>(seq_lens),
                reinterpret_cast<const int32_t*>(row_to_batch),
                batch_group_div,
                reinterpret_cast<const int32_t*>(cu_seq_lens),
                num_reqs,
                reinterpret_cast<const int32_t*>(cu_seqlen_ks),
                reinterpret_cast<const int32_t*>(cu_seqlen_ke),
                scores_buf,
                score_stride,
                bmax_buf,
                bmax_stride,
                m0,
                cur_m,
                total_m,
                h_q,
                eff_width
            );
        }

        sm121_indexer_topk_row_kernel<<<static_cast<unsigned int>(cur_m), kIndexerTopKThreads, 0, stream>>>(
            scores_buf,
            score_stride,
            bmax_buf,
            bmax_stride,
            reinterpret_cast<const int32_t*>(seq_lens),
            reinterpret_cast<const int32_t*>(row_to_batch),
            batch_group_div,
            reinterpret_cast<const int32_t*>(cu_seq_lens),
            num_reqs,
            reinterpret_cast<const int32_t*>(cu_seqlen_ks),
            reinterpret_cast<const int32_t*>(cu_seqlen_ke),
            reinterpret_cast<int32_t*>(topk_out),
            topk_stride,
            m0,
            cur_m,
            total_m,
            topk,
            eff_width,
            eff_bm_thr
        );
    }

    return (cudaGetLastError() == cudaSuccess) ? 0 : -5;
}

// Compute scratch byte requirement for Sparse MQA split-`I` `decode` (`M < 8`):
extern "C" size_t sm121_sparse_mqa_scratch_bytes(int max_decode_rows, int max_heads, int max_topk) {
    if (max_decode_rows <= 0 || max_heads <= 0 || max_topk <= 0) return 256u;
    const size_t num_segs = static_cast<size_t>((max_topk + kMqaSegmentKeys - 1) / kMqaSegmentKeys);
    const size_t po_bytes = ((static_cast<size_t>(max_decode_rows) * num_segs * static_cast<size_t>(max_heads) * kMqaHeadDim * sizeof(float)) + 255u) & ~size_t(255u);
    const size_t ps_bytes = ((static_cast<size_t>(max_decode_rows) * num_segs * static_cast<size_t>(max_heads) * 2u * sizeof(float)) + 255u) & ~size_t(255u);
    return po_bytes + ps_bytes;
}

// Launch AoT SM121 `0-ULP` Batch-Invariant Sparse MQA (`BLOCK_I = 64, SEG_CHUNKS = 2`):
// `schedule_mode`: `0 = auto (s_q <= decode_max_m ? decode : extend)`, `1 = force decode`, `2 = force extend`.
extern "C" int sm121_sparse_mqa_launch(
    const void* q_bf16,
    int64_t stride_q_token,
    int64_t stride_q_head,
    const void* kv_data,
    int64_t stride_kv_bytes,
    int64_t s_kv,
    const void* indices,
    int64_t stride_indices_token,
    const void* topk_length,
    void* out_bf16,
    int64_t stride_out_token,
    int64_t stride_out_head,
    void* max_logits_out,
    void* lse_out,
    int64_t stride_lse_token,
    int64_t stride_lse_head,
    void* scratch,
    size_t scratch_bytes,
    int s_q,
    int h_q,
    int index_topk,
    float sm_scale,
    int is_fp8,
    int schedule_mode,
    int decode_max_m,
    void* stream_ptr
) {
    if (s_q <= 0) return 0;
    if (q_bf16 == nullptr || kv_data == nullptr || indices == nullptr || out_bf16 == nullptr || max_logits_out == nullptr || lse_out == nullptr) {
        return -1;
    }
    if (h_q < 1 || h_q > 128 || index_topk < 0) {
        return -2;
    }
    if (!ensure_mqa_smem_configured()) {
        return -3;
    }

    const int num_head_groups = (h_q + kMqaBlockH - 1) / kMqaBlockH;
    const int num_segments = std::max(1, (index_topk + kMqaSegmentKeys - 1) / kMqaSegmentKeys);
    const int eff_decode_max_m = (decode_max_m >= 0) ? decode_max_m : kMqaDefaultDecodeMaxM;

    bool use_decode = false;
    if (schedule_mode == 1) {
        use_decode = true;
    } else if (schedule_mode == 2) {
        use_decode = false;
    } else {
        use_decode = (num_segments > 1) && (s_q <= eff_decode_max_m);
    }

    const size_t needed_scratch = use_decode ? sm121_sparse_mqa_scratch_bytes(s_q, h_q, std::max(1, index_topk)) : 0u;
    if (use_decode && (scratch == nullptr || scratch_bytes < needed_scratch)) {
        // Safe automatic fallback to 1-CTA `extend` (100% `0-ULP` identical bits!) if scratch is smaller:
        if (schedule_mode == 1) return -4;
        use_decode = false;
    }

    const float sm_scale_log2 = dsa_fmul_rn(sm_scale, kLog2Ef);
    const size_t smem_bytes = sizeof(MqaDynamicSmem);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);

    if (!use_decode) {
        const dim3 grid(static_cast<unsigned int>(s_q), static_cast<unsigned int>(num_head_groups), 1u);
        if (is_fp8 != 0) {
            sm121_sparse_mqa_extend_kernel<true><<<grid, kMqaCtaThreads, smem_bytes, stream>>>(
                reinterpret_cast<const uint16_t*>(q_bf16),
                stride_q_token,
                stride_q_head,
                reinterpret_cast<const uint8_t*>(kv_data),
                stride_kv_bytes,
                s_kv,
                reinterpret_cast<const int32_t*>(indices),
                stride_indices_token,
                reinterpret_cast<const int32_t*>(topk_length),
                reinterpret_cast<uint16_t*>(out_bf16),
                stride_out_token,
                stride_out_head,
                reinterpret_cast<float*>(max_logits_out),
                reinterpret_cast<float*>(lse_out),
                stride_lse_token,
                stride_lse_head,
                s_q,
                h_q,
                index_topk,
                sm_scale_log2
            );
        } else {
            sm121_sparse_mqa_extend_kernel<false><<<grid, kMqaCtaThreads, smem_bytes, stream>>>(
                reinterpret_cast<const uint16_t*>(q_bf16),
                stride_q_token,
                stride_q_head,
                reinterpret_cast<const uint8_t*>(kv_data),
                stride_kv_bytes,
                s_kv,
                reinterpret_cast<const int32_t*>(indices),
                stride_indices_token,
                reinterpret_cast<const int32_t*>(topk_length),
                reinterpret_cast<uint16_t*>(out_bf16),
                stride_out_token,
                stride_out_head,
                reinterpret_cast<float*>(max_logits_out),
                reinterpret_cast<float*>(lse_out),
                stride_lse_token,
                stride_lse_head,
                s_q,
                h_q,
                index_topk,
                sm_scale_log2
            );
        }
    } else {
        const size_t po_bytes = ((static_cast<size_t>(s_q) * static_cast<size_t>(num_segments) * static_cast<size_t>(h_q) * kMqaHeadDim * sizeof(float)) + 255u) & ~size_t(255u);
        float* partial_o = reinterpret_cast<float*>(scratch);
        float* partial_stats = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(scratch) + po_bytes);

        const dim3 split_grid(
            static_cast<unsigned int>(s_q),
            static_cast<unsigned int>(num_head_groups),
            static_cast<unsigned int>(num_segments)
        );
        if (is_fp8 != 0) {
            sm121_sparse_mqa_decode_split_kernel<true><<<split_grid, kMqaCtaThreads, smem_bytes, stream>>>(
                reinterpret_cast<const uint16_t*>(q_bf16),
                stride_q_token,
                stride_q_head,
                reinterpret_cast<const uint8_t*>(kv_data),
                stride_kv_bytes,
                s_kv,
                reinterpret_cast<const int32_t*>(indices),
                stride_indices_token,
                reinterpret_cast<const int32_t*>(topk_length),
                partial_o,
                partial_stats,
                s_q,
                h_q,
                index_topk,
                num_segments,
                sm_scale_log2
            );
        } else {
            sm121_sparse_mqa_decode_split_kernel<false><<<split_grid, kMqaCtaThreads, smem_bytes, stream>>>(
                reinterpret_cast<const uint16_t*>(q_bf16),
                stride_q_token,
                stride_q_head,
                reinterpret_cast<const uint8_t*>(kv_data),
                stride_kv_bytes,
                s_kv,
                reinterpret_cast<const int32_t*>(indices),
                stride_indices_token,
                reinterpret_cast<const int32_t*>(topk_length),
                partial_o,
                partial_stats,
                s_q,
                h_q,
                index_topk,
                num_segments,
                sm_scale_log2
            );
        }

        const dim3 merge_grid(static_cast<unsigned int>(s_q), static_cast<unsigned int>(num_head_groups), 1u);
        sm121_sparse_mqa_merge_kernel<<<merge_grid, kMqaCtaThreads, 0, stream>>>(
            partial_o,
            partial_stats,
            reinterpret_cast<uint16_t*>(out_bf16),
            stride_out_token,
            stride_out_head,
            reinterpret_cast<float*>(max_logits_out),
            reinterpret_cast<float*>(lse_out),
            stride_lse_token,
            stride_lse_head,
            s_q,
            h_q,
            num_segments
        );
    }

    return (cudaGetLastError() == cudaSuccess) ? 0 : -5;
}
