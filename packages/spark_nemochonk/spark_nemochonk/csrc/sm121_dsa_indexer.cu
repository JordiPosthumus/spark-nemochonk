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
//   /usr/local/cuda/bin/nvcc -O3 -arch=sm_121a -std=c++17 -shared \
//     -Xcompiler -fPIC -cudart shared \
//     sm121_dsa_indexer.cu -o /opt/spark-nemochonk/libsm121_dsa_indexer.so

#include "sm121_dsa_common.cuh"
#if defined(__NVCC__) || __has_include("sm121_tma_common.cuh")
#include "sm121_tma_common.cuh"
#else
namespace spark_nemochonk_tma {
inline void mbarrier_init_u64(uint64_t* m, uint32_t c) { if (m) *m = c; }
inline void mbarrier_expect_tx_only(uint64_t*, uint32_t) {}
inline void mbarrier_arrive_u64(uint64_t*) {}
inline void mbarrier_wait_parity(uint64_t*, uint32_t) {}
inline void cp_async_bulk_g2s(void*, const void*, uint32_t, uint64_t*) {}
inline void cp_async_bulk_g2s_evict_first(void*, const void*, uint32_t, uint64_t*) {}
inline void tma_fence_acq_rel_cta() {}
inline void tma_fence_view_async_shared() {}
inline void math_warps_sync_128() {}
inline void math_warps_sync_256() {}
}  // namespace spark_nemochonk_tma
#endif

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <memory>
#include <vector>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif

namespace {

using namespace spark_nemochonk_dsa;

#if defined(__NVCC__) && defined(__CUDA_ARCH_LIST__)
constexpr bool sdsa_nvcc_arch_list_has_sm120() {
    const int archs[] = {__CUDA_ARCH_LIST__};
    for (size_t i = 0; i < sizeof(archs) / sizeof(archs[0]); ++i) {
        if (archs[i] < 1200) return false;
    }
    return (sizeof(archs) / sizeof(archs[0])) > 0u;
}
#endif

static inline int sdsa_compiled_with_sm121_tma() {
#if defined(__NVCC__)
#if defined(__CUDA_ARCH_LIST__)
    return sdsa_nvcc_arch_list_has_sm120() ? 1 : 0;
#elif defined(__CUDA_ARCH__)
    return (__CUDA_ARCH__ >= 1200) ? 1 : 0;
#else
    return 0;
#endif
#elif defined(__CUDACC__) && defined(__CUDA_ARCH__)
    return (__CUDA_ARCH__ >= 1200) ? 1 : 0;
#else
    return 1;
#endif
}

constexpr int kIndexerTmaThreads = 160;  // 4 Math Warps (128 threads) + 1 TMA IO Producer Warp (32 threads)
constexpr int kIndexerQQuantMaxM = 65535;
static_assert(kIndexerTmaThreads == kIndexerScoreThreads + 32, "4 math warps + 1 TMA IO producer warp");

constexpr int kMqaTmaThreads = 288;  // 8 Math Warps (256 threads) + 1 TMA IO Producer Warp (32 threads)
static_assert(kMqaTmaThreads == kMqaCtaThreads + 32, "8 math warps + 1 TMA IO producer warp");
static std::atomic<int> g_last_sparse_mqa_used_tma{0};
static std::atomic<int> g_last_indexer_used_tma{0};
static std::atomic<int64_t> g_last_indexer_tma_bytes{0};
static std::atomic<int64_t> g_last_indexer_tma_microsteps{0};
static std::atomic<int64_t> g_last_indexer_stream_cs_stores{0};

static inline bool dsa_env_flag_enabled(const char* name, bool default_val = true) {
    const char* raw = std::getenv(name);
    if (raw == nullptr) return default_val;
    if (
        raw[0] == '\0'
        || (raw[0] == '0' && raw[1] == '\0')
        || ((raw[0] == 'f' || raw[0] == 'F') && (raw[1] == 'a' || raw[1] == 'A'))
        || ((raw[0] == 'o' || raw[0] == 'O') && (raw[1] == 'f' || raw[1] == 'F'))
        || ((raw[0] == 'n' || raw[0] == 'N') && (raw[1] == 'o' || raw[1] == 'O'))
    ) {
        return false;
    }
    return true;
}

// Shared `0-ULP` logical-to-physical KV row resolver supporting both pre-translated
// `global_indices` (`block_table == nullptr`) and in-register `block_table` page translation.
DSA_HD void mqa_resolve_single_key(
    int32_t tok,
    int32_t req_id,
    const int32_t* block_table,
    int64_t bt_stride0,
    int32_t page_size,
    int64_t block_stride_rows,
    int64_t s_kv,
    int32_t& out_phys_idx,
    uint8_t& out_valid
) {
    int64_t phys_idx = -1;
    if (block_table != nullptr) {
        if (tok >= 0 && req_id >= 0) {
            const int32_t blk = block_table[
                static_cast<int64_t>(req_id) * bt_stride0 + (tok / page_size)
            ];
            if (blk >= 0) {
                phys_idx = static_cast<int64_t>(blk) * block_stride_rows + (tok % page_size);
            }
        }
    } else {
        phys_idx = static_cast<int64_t>(tok);
    }
    if (phys_idx >= 0 && phys_idx < s_kv) {
        out_phys_idx = static_cast<int32_t>(phys_idx);
        out_valid = 1u;
    } else {
        out_phys_idx = -1;
        out_valid = 0u;
    }
}

struct alignas(16) Pack16 {
    uint32_t w[4];
};

// Bank-conflict-free SMEM for `4 + 1` Warp-Specialized (`160`-thread) `sm_121a` 1D TMA Indexer:
// `k_smem[2][32][9]` uses `144 B` key stride (`36` 32-bit words `== +4` banks/key), giving
// `0-way` bank conflicts across every 8-lane `LDS.128` phase while keeping strict sequential
// `c8 = 0..7` `0-ULP` FP32 FMA order (`28,144 B <= 28.5 KiB/CTA` -> `3 CTAs/SM = 82.45 KiB <= 86 KiB`).
template <int R>
struct alignas(16) IndexerTmaSmem {
    float q_smem[R][kIndexerHeadTile][kIndexerHeadDim];
    float w_smem[R][kIndexerHeadTile];
    alignas(16) Pack16 k_smem[2][kIndexerSuperblock][9];
    alignas(16) uint32_t kscale_smem[2][kIndexerSuperblock];
    float warp_partial_smem[R][4][kIndexerSuperblock + 1];
    alignas(16) uint64_t mbar_full[2];
    alignas(16) uint64_t mbar_empty[2];
    int32_t stage_sb[2];
    uint8_t stage_row_mask[2];
    uint8_t stage_is_last_for_sb[2];
};

static_assert(sizeof(IndexerTmaSmem<4>) <= 29184, "IndexerTmaSmem<4> exceeds 28.5 KiB/CTA budget");
static_assert(3 * sizeof(IndexerTmaSmem<4>) <= 86 * 1024, "3 CTAs/SM exceeds 86 KiB SMEM budget");
static_assert((sizeof(Pack16) * 9) == 144, "k_smem key stride must be 144 B (+4 banks/key)");

DSA_HD void dsa_st_global_cs_f32(float* dst, float val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && (defined(__NVCC__) || defined(__CUDA__))
    asm volatile("st.global.cs.f32 [%0], %1;\n" :: "l"(dst), "f"(val) : "memory");
#else
    *dst = val;
#endif
}

DSA_HD void dsa_store_indexer_score(float* dst, float val, bool stream_cs) {
    if (stream_cs) {
        dsa_st_global_cs_f32(dst, val);
    } else {
        *dst = val;
    }
}

struct MqaDynamicSmem {
    float q[kMqaBlockH][kMqaHeadDim + 4];           // 16 * 260 * 4 = 16,640 B (bank-conflict-free)
    float p[2][kMqaBlockH][kMqaBlockI + 1];         // 2 * 16 * 65 * 4 = 8,320 B (+1 pad eliminates 2-way bank conflict!)
    float alpha[kMqaBlockH];                        // 64 B
    int32_t chunk_indices[2][kMqaBlockI];           // 512 B
    uint8_t valid_flags[2][kMqaBlockI];             // 128 B
    uint32_t valid_mask[2][2];                      // 16 B (64-bit chunk validity mask -> short-circuits all-`-1` chunks)
    alignas(16) uint64_t mbar_full[2];              // 16 B (TMA producer -> math warps mbarrier)
    alignas(16) uint64_t mbar_empty[2];             // 16 B (math warps -> TMA producer mbarrier)
    alignas(16) uint8_t kv_buf[2][kMqaBlockI * kMqaFp8SmemStride];  // 2 * 34,816 = 69,632 B
};
// Total dynamic SMEM = 95,344 B <= 99 KiB (101,376 B) SM120/SM121 per-block limit!
static_assert(sizeof(MqaDynamicSmem) <= 99 * 1024, "MqaDynamicSmem exceeds SM121 99 KiB limit");
static_assert((kMqaFp8RowBytes % 16) == 0, "fp8_ds_mla row must be 16B multiple for 1D TMA");
static_assert((kMqaFp8SmemStride % 16) == 0, "SMEM row stride must be 16B multiple for 1D TMA");

static inline size_t dsa_align_up_256(size_t n) {
    return (n + 255u) & ~size_t(255u);
}

static inline size_t compute_prologue_scratch_bytes(int max_m) {
    const size_t cap_m = static_cast<size_t>(
        std::max(kIndexerPrologueMaxM, std::max(1, max_m))
    );
    const size_t k_bytes = dsa_align_up_256(cap_m * static_cast<size_t>(kIndexerHeadDim) * sizeof(uint16_t));
    const size_t cnt_bytes = dsa_align_up_256(cap_m * sizeof(uint32_t));
    return k_bytes + cnt_bytes;
}

#ifdef __CUDACC__

__device__ __forceinline__ uint32_t sm121_smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void sm121_cp_async_16(
    void* smem_dst,
    const void* gmem_src,
    bool pred
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && (defined(__NVCC__) || defined(__CUDA__))
    const uint32_t dst_addr = sm121_smem_u32(smem_dst);
    const int src_bytes = pred ? 16 : 0;
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(dst_addr), "l"(gmem_src), "r"(src_bytes)
        : "memory"
    );
#else
    (void)&sm121_smem_u32;
    if (pred) {
        *reinterpret_cast<Pack16*>(smem_dst) = *reinterpret_cast<const Pack16*>(gmem_src);
    } else {
        Pack16 z = {{0u, 0u, 0u, 0u}};
        *reinterpret_cast<Pack16*>(smem_dst) = z;
    }
#endif
}

__device__ __forceinline__ void sm121_cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && (defined(__NVCC__) || defined(__CUDA__))
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N_WAIT>
__device__ __forceinline__ void sm121_cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && (defined(__NVCC__) || defined(__CUDA__))
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
#endif
}

// Warp-synchronous 32-lane unsigned max via XOR butterfly shuffles.
// NOTE: SM121/GB10 hardware stalls in `redux.sync.max.u32` inside the indexer's
// per-row BlockMax-32 warp branch (observed as a 96%-util / low-power hang at
// warmup and in a standalone m=1 launch). The shuffle tree is bit-exact for
// max(uint32) and avoids the hardware stall; keep it warp-converged.
__device__ __forceinline__ uint32_t sm121_warp_redux_max_u32(uint32_t val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        const uint32_t other = __shfl_xor_sync(0xffffffffu, val, mask);
        if (other > val) val = other;
    }
    return val;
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

                // Decode each 16-byte (`uint4`) FP8 key chunk ONCE in registers via SWAR-NaN-safe
                // hardware `cvt.rn.f16x2.e4m3x2` (`dsa_fp8x4_e4m3fn_to_f32x4`, upgrading
                // `dsa_fp8x2_e4m3fn_to_f32x2`) and reuse across all `R` rows:
                #pragma unroll
                for (int c8 = 0; c8 < 8; ++c8) {
                    const Pack16 kp = k_smem[cur][lane][c8 ^ (lane & 7)];
                    float kf[16];
                    #pragma unroll
                    for (int q4 = 0; q4 < 4; ++q4) {
                        dsa_fp8x4_e4m3fn_to_f32x4(
                            kp.w[q4],
                            kf[q4 * 4 + 0],
                            kf[q4 * 4 + 1],
                            kf[q4 * 4 + 2],
                            kf[q4 * 4 + 3]
                        );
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

            // Warp `r` (`0 <= warp < R`) finalizes all 32 keys of row `r` + emits `BlockMax-32` via `redux.sync.max.u32`.
            // Unroll `r = 0 .. R - 1` with `if (warp == r)` so `exts[r]` is compile-time indexed (`STACK=0, LOCAL=0`)!
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                if (warp == r) {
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
                                for (int q4 = 0; q4 < 4; ++q4) {
                                    float kf0, kf1, kf2, kf3;
                                    dsa_fp8x4_e4m3fn_to_f32x4(kp.w[q4], kf0, kf1, kf2, kf3);
                                    const int du = d0 + q4 * 4;
                                    dot0 = dsa_fmaf_rn(q_smem[r][h0][du + 0], kf0, dot0);
                                    dot1 = dsa_fmaf_rn(q_smem[r][h1][du + 0], kf0, dot1);
                                    dot0 = dsa_fmaf_rn(q_smem[r][h0][du + 1], kf1, dot0);
                                    dot1 = dsa_fmaf_rn(q_smem[r][h1][du + 1], kf1, dot1);
                                    dot0 = dsa_fmaf_rn(q_smem[r][h0][du + 2], kf2, dot0);
                                    dot1 = dsa_fmaf_rn(q_smem[r][h1][du + 2], kf2, dot1);
                                    dot0 = dsa_fmaf_rn(q_smem[r][h0][du + 3], kf3, dot0);
                                    dot1 = dsa_fmaf_rn(q_smem[r][h1][du + 3], kf3, dot1);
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
// PART 1B (ABI v4, Wave 12B): Blackwell `sm_121a` `4 + 1` Warp-Specialized
// (`160` Threads = `4` Math Warps + `1` TMA IO Warp, `__launch_bounds__(160, 3)`)
// 1D Hardware TMA `L2::evict_first` `sm121_indexer_score_kpool_tma_kernel<R>`
// ============================================================================

template <int R>
__global__ __launch_bounds__(kIndexerTmaThreads, 3) void sm121_indexer_score_kpool_tma_kernel(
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
    int blockmax_threshold
) {
    const int row_blocks = (m_rows + R - 1) / R;
    const int num_k_ctas = static_cast<int>(gridDim.x);
    const int linear_block = static_cast<int>(blockIdx.y) * num_k_ctas + static_cast<int>(blockIdx.x);
    const int cta = linear_block / row_blocks;
    const int rb = linear_block % row_blocks;
    const int local_row0 = rb * R;
    const int global_row0 = m_offset + local_row0;
    const int tid = static_cast<int>(threadIdx.x);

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

    __shared__ IndexerTmaSmem<R> sm;

    const bool use_stream_store = (max_ext > blockmax_threshold);
    const int n_sb_steps = (active_num_sb - 1 - cta) / num_k_ctas + 1;

    auto load_q_head_tile = [&](int h_base) {
        for (int idx = tid; idx < R * kIndexerHeadTile * kIndexerHeadDim; idx += kIndexerScoreThreads) {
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
            sm.q_smem[r][h][d] = qv;
        }
        if (tid < R * kIndexerHeadTile) {
            const int r = tid / kIndexerHeadTile;
            const int h = tid - r * kIndexerHeadTile;
            const int grow = global_row0 + r;
            float wv = 0.0f;
            if (local_row0 + r < m_rows && grow < total_m && (h_base + h) < h_q) {
                wv = weights[static_cast<int64_t>(grow) * w_stride_row + (h_base + h)];
            }
            sm.w_smem[r][h] = wv;
        }
    };

    if (tid < kIndexerScoreThreads && h_q <= kIndexerHeadTile) {
        load_q_head_tile(0);
    }
    if (tid == 0) {
        spark_nemochonk_tma::mbarrier_init_u64(&sm.mbar_full[0], 1u);
        spark_nemochonk_tma::mbarrier_init_u64(&sm.mbar_full[1], 1u);
        spark_nemochonk_tma::mbarrier_init_u64(&sm.mbar_empty[0], 1u);
        spark_nemochonk_tma::mbarrier_init_u64(&sm.mbar_empty[1], 1u);
    }
    __syncthreads();  // Last CTA-wide sync: Producer Warp 4 & Math Warps 0..3 diverge cleanly!

    // -----------------------------------------------------------------------
    // Unified Micro-Step TMA Producer Queue (Warp 4, `tid in [128, 159]`)
    // -----------------------------------------------------------------------
    if (tid >= kIndexerScoreThreads) {
        const int io_lane = tid - kIndexerScoreThreads;
        constexpr uint32_t kSbTmaBytes = static_cast<uint32_t>(
            kIndexerSuperblock * kIndexerHeadDim + kIndexerSuperblock * sizeof(uint32_t)
        );
        int ustep = 0;

        for (int sb_idx = 0; sb_idx < n_sb_steps; ++sb_idx) {
            const int sb = cta + sb_idx * num_k_ctas;
            const int p0 = sb * kIndexerSuperblock;
            const int lpage = p0 / page_size;
            const int page_off0 = p0 % page_size;

            int group_pg[R];
            uint8_t group_mask[R];
            int num_groups = 0;
            #pragma unroll
            for (int g = 0; g < R; ++g) {
                group_pg[g] = -1;
                group_mask[g] = 0u;
            }

            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const int lrow = local_row0 + r;
                const int grow = global_row0 + r;
                if (lrow < m_rows && grow < total_m && p0 < exts[r]) {
                    const int brow = batch_rows[r];
                    int pg = -1;
                    if (brow >= 0 && brow < bt_rows && lpage >= 0 && lpage < table_width) {
                        const int cand = block_table[static_cast<int64_t>(brow) * bt_stride + lpage];
                        if (cand >= 0 && cand < num_pages) {
                            pg = cand;
                        }
                    }
                    if (pg >= 0) {
                        int matched = -1;
                        #pragma unroll
                        for (int g = 0; g < R; ++g) {
                            if (g < num_groups && group_pg[g] == pg) {
                                matched = g;
                            }
                        }
                        if (matched >= 0) {
                            #pragma unroll
                            for (int g = 0; g < R; ++g) {
                                if (g == matched) {
                                    group_mask[g] = static_cast<uint8_t>(group_mask[g] | (1u << r));
                                }
                            }
                        } else {
                            #pragma unroll
                            for (int g = 0; g < R; ++g) {
                                if (g == num_groups) {
                                    group_pg[g] = pg;
                                    group_mask[g] = static_cast<uint8_t>(1u << r);
                                }
                            }
                            ++num_groups;
                        }
                    } else {
                        // Unmapped / masked `pg < 0` row: emit 0 TMA bytes, write `-INFINITY` / `kDsaOrdNegInf` directly!
                        const int j = p0 + io_lane;
                        if (j < score_stride) {
                            dsa_store_indexer_score(
                                scores_out + static_cast<int64_t>(lrow) * score_stride + j,
                                dsa_neg_inf(),
                                use_stream_store
                            );
                        }
                        if (io_lane == 0 && sb < bmax_stride) {
                            bmax_out[static_cast<int64_t>(lrow) * bmax_stride + sb] = kDsaOrdNegInf;
                        }
                    }
                }
            }

            if (num_groups > 0) {
                #pragma unroll
                for (int g = 0; g < R; ++g) {
                    if (g < num_groups) {
                        const int buf = ustep & 1;
                        if (ustep >= 2) {
                            const uint32_t empty_parity = static_cast<uint32_t>(((ustep - 2) >> 1) & 1);
                            spark_nemochonk_tma::mbarrier_wait_parity(&sm.mbar_empty[buf], empty_parity);
                        }
                        if (io_lane == 0) {
                            spark_nemochonk_tma::mbarrier_expect_tx_only(&sm.mbar_full[buf], kSbTmaBytes);
                        }
                        __syncwarp();

                        const uint8_t* page_base = k_cache + static_cast<int64_t>(group_pg[g]) * page_stride_bytes;
                        spark_nemochonk_tma::cp_async_bulk_g2s_evict_first(
                            &sm.k_smem[buf][io_lane][0],
                            page_base + static_cast<int64_t>(page_off0 + io_lane) * kIndexerHeadDim,
                            static_cast<uint32_t>(kIndexerHeadDim),
                            &sm.mbar_full[buf]
                        );
                        if (io_lane == 0) {
                            spark_nemochonk_tma::cp_async_bulk_g2s_evict_first(
                                &sm.kscale_smem[buf][0],
                                page_base
                                    + static_cast<int64_t>(page_size) * kIndexerHeadDim
                                    + static_cast<int64_t>(page_off0) * 4,
                                static_cast<uint32_t>(kIndexerSuperblock * sizeof(uint32_t)),
                                &sm.mbar_full[buf]
                            );
                            sm.stage_sb[buf] = sb;
                            sm.stage_row_mask[buf] = group_mask[g];
                            sm.stage_is_last_for_sb[buf] = (g + 1 == num_groups) ? 1u : 0u;
                        }

                        spark_nemochonk_tma::tma_fence_acq_rel_cta();
                        __syncwarp();
                        if (io_lane == 0) {
                            spark_nemochonk_tma::mbarrier_arrive_u64(&sm.mbar_full[buf]);
                        }
                        ++ustep;
                    }
                }
            } else {
                // Zero valid pages at `sb`: advance consumer `sb_done` with 0 TMA bytes!
                const int buf = ustep & 1;
                if (ustep >= 2) {
                    const uint32_t empty_parity = static_cast<uint32_t>(((ustep - 2) >> 1) & 1);
                    spark_nemochonk_tma::mbarrier_wait_parity(&sm.mbar_empty[buf], empty_parity);
                }
                if (io_lane == 0) {
                    sm.stage_sb[buf] = sb;
                    sm.stage_row_mask[buf] = 0u;
                    sm.stage_is_last_for_sb[buf] = 1u;
                }
                spark_nemochonk_tma::tma_fence_acq_rel_cta();
                __syncwarp();
                if (io_lane == 0) {
                    spark_nemochonk_tma::mbarrier_arrive_u64(&sm.mbar_full[buf]);
                }
                ++ustep;
            }
        }
        return;
    }

    // -----------------------------------------------------------------------
    // Consumer Math Warps 0..3 (`tid < 128`, synced via `math_warps_sync_128()`)
    // -----------------------------------------------------------------------
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int h0 = warp * 2;
    const int h1 = warp * 2 + 1;

    int ustep = 0;
    int sb_done = 0;
    while (sb_done < n_sb_steps) {
        const int buf = ustep & 1;
        const uint32_t full_parity = static_cast<uint32_t>((ustep >> 1) & 1);
        spark_nemochonk_tma::mbarrier_wait_parity(&sm.mbar_full[buf], full_parity);

        const int sb = sm.stage_sb[buf];
        const uint32_t row_mask = sm.stage_row_mask[buf];
        const uint8_t is_last_sb = sm.stage_is_last_for_sb[buf];

        if (row_mask != 0u) {
            const int p0 = sb * kIndexerSuperblock;
            const float k_scale = dsa_decode_k_scale(sm.kscale_smem[buf][lane], use_mx_scale);
            const bool is_single_row = ((row_mask & (row_mask - 1u)) == 0u);

            if (is_single_row) {
                const int r0 = __ffs(static_cast<int>(row_mask)) - 1;
                float pair_acc = 0.0f;

                for (int h_base = 0; h_base < h_q; h_base += kIndexerHeadTile) {
                    if (h_q > kIndexerHeadTile) {
                        spark_nemochonk_tma::math_warps_sync_128();
                        load_q_head_tile(h_base);
                        spark_nemochonk_tma::math_warps_sync_128();
                    }
                    const float* q_h0 = &sm.q_smem[r0][h0][0];
                    const float* q_h1 = &sm.q_smem[r0][h1][0];
                    float dot0 = 0.0f;
                    float dot1 = 0.0f;

                    // Strict sequential `c8 = 0..7` order preserving 100% `0-ULP` FP32 FMA parity!
                    #pragma unroll
                    for (int c8 = 0; c8 < 8; ++c8) {
                        const Pack16 kp = sm.k_smem[buf][lane][c8];
                        const int d0 = c8 * 16;
                        #pragma unroll
                        for (int q4 = 0; q4 < 4; ++q4) {
                            float kf0, kf1, kf2, kf3;
                            dsa_fp8x4_e4m3fn_to_f32x4(kp.w[q4], kf0, kf1, kf2, kf3);
                            const int du = d0 + q4 * 4;
                            dot0 = dsa_fmaf_rn(q_h0[du + 0], kf0, dot0);
                            dot1 = dsa_fmaf_rn(q_h1[du + 0], kf0, dot1);
                            dot0 = dsa_fmaf_rn(q_h0[du + 1], kf1, dot0);
                            dot1 = dsa_fmaf_rn(q_h1[du + 1], kf1, dot1);
                            dot0 = dsa_fmaf_rn(q_h0[du + 2], kf2, dot0);
                            dot1 = dsa_fmaf_rn(q_h1[du + 2], kf2, dot1);
                            dot0 = dsa_fmaf_rn(q_h0[du + 3], kf3, dot0);
                            dot1 = dsa_fmaf_rn(q_h1[du + 3], kf3, dot1);
                        }
                    }

                    const float c_even = dsa_indexer_relu_weighted(dot0, sm.w_smem[r0][h0]);
                    const float c_odd  = dsa_indexer_relu_weighted(dot1, sm.w_smem[r0][h1]);
                    const float p_sum  = dsa_fadd_rn(c_even, c_odd);
                    pair_acc = (h_base == 0) ? p_sum : dsa_fadd_rn(pair_acc, p_sum);
                }

                sm.warp_partial_smem[r0][warp][lane] = pair_acc;
                spark_nemochonk_tma::math_warps_sync_128();

                if (warp == 0) {
                    int ext_r0 = 0;
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        if (r == r0) ext_r0 = exts[r];
                    }
                    const int lrow = local_row0 + r0;
                    const int j = p0 + lane;
                    float score = dsa_neg_inf();
                    if (j < ext_r0) {
                        const float sum8 = dsa_indexer_tree_sum4(
                            sm.warp_partial_smem[r0][0][lane],
                            sm.warp_partial_smem[r0][1][lane],
                            sm.warp_partial_smem[r0][2][lane],
                            sm.warp_partial_smem[r0][3][lane]
                        );
                        score = dsa_fmul_rn(sum8, k_scale);
                    }
                    if (j < score_stride) {
                        dsa_store_indexer_score(
                            scores_out + static_cast<int64_t>(lrow) * score_stride + j,
                            score,
                            use_stream_store
                        );
                    }
                    const uint32_t ord = (j < ext_r0) ? dsa_f32_to_ord_u32(score) : kDsaOrdNegInf;
                    const uint32_t sb_max = sm121_warp_redux_max_u32(ord);
                    if (lane == 0 && sb < bmax_stride) {
                        bmax_out[static_cast<int64_t>(lrow) * bmax_stride + sb] = sb_max;
                    }
                }
            } else if constexpr (R > 1) {
                float pair_acc[R];
                #pragma unroll
                for (int r = 0; r < R; ++r) pair_acc[r] = 0.0f;

                for (int h_base = 0; h_base < h_q; h_base += kIndexerHeadTile) {
                    if (h_q > kIndexerHeadTile) {
                        spark_nemochonk_tma::math_warps_sync_128();
                        load_q_head_tile(h_base);
                        spark_nemochonk_tma::math_warps_sync_128();
                    }

                    float dot0[R];
                    float dot1[R];
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        dot0[r] = 0.0f;
                        dot1[r] = 0.0f;
                    }

                    // Strict sequential `c8 = 0..7` order preserving 100% `0-ULP` FP32 FMA parity!
                    #pragma unroll
                    for (int c8 = 0; c8 < 8; ++c8) {
                        const Pack16 kp = sm.k_smem[buf][lane][c8];
                        float kf[16];
                        #pragma unroll
                        for (int q4 = 0; q4 < 4; ++q4) {
                            dsa_fp8x4_e4m3fn_to_f32x4(
                                kp.w[q4],
                                kf[q4 * 4 + 0],
                                kf[q4 * 4 + 1],
                                kf[q4 * 4 + 2],
                                kf[q4 * 4 + 3]
                            );
                        }
                        const int d0 = c8 * 16;
                        #pragma unroll
                        for (int r = 0; r < R; ++r) {
                            if ((row_mask & (1u << r)) != 0u) {
                                #pragma unroll
                                for (int u = 0; u < 16; ++u) {
                                    dot0[r] = dsa_fmaf_rn(sm.q_smem[r][h0][d0 + u], kf[u], dot0[r]);
                                    dot1[r] = dsa_fmaf_rn(sm.q_smem[r][h1][d0 + u], kf[u], dot1[r]);
                                }
                            }
                        }
                    }

                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        if ((row_mask & (1u << r)) != 0u) {
                            const float c_even = dsa_indexer_relu_weighted(dot0[r], sm.w_smem[r][h0]);
                            const float c_odd  = dsa_indexer_relu_weighted(dot1[r], sm.w_smem[r][h1]);
                            const float p_sum  = dsa_fadd_rn(c_even, c_odd);
                            pair_acc[r] = (h_base == 0) ? p_sum : dsa_fadd_rn(pair_acc[r], p_sum);
                        }
                    }
                }

                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    if ((row_mask & (1u << r)) != 0u) {
                        sm.warp_partial_smem[r][warp][lane] = pair_acc[r];
                    }
                }
                spark_nemochonk_tma::math_warps_sync_128();

                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    if (warp == r && ((row_mask & (1u << r)) != 0u)) {
                        const int lrow = local_row0 + r;
                        const int j = p0 + lane;
                        float score = dsa_neg_inf();
                        if (j < exts[r]) {
                            const float sum8 = dsa_indexer_tree_sum4(
                                sm.warp_partial_smem[r][0][lane],
                                sm.warp_partial_smem[r][1][lane],
                                sm.warp_partial_smem[r][2][lane],
                                sm.warp_partial_smem[r][3][lane]
                            );
                            score = dsa_fmul_rn(sum8, k_scale);
                        }
                        if (j < score_stride) {
                            dsa_store_indexer_score(
                                scores_out + static_cast<int64_t>(lrow) * score_stride + j,
                                score,
                                use_stream_store
                            );
                        }
                        const uint32_t ord = (j < exts[r]) ? dsa_f32_to_ord_u32(score) : kDsaOrdNegInf;
                        const uint32_t sb_max = sm121_warp_redux_max_u32(ord);
                        if (lane == 0 && sb < bmax_stride) {
                            bmax_out[static_cast<int64_t>(lrow) * bmax_stride + sb] = sb_max;
                        }
                    }
                }
            }
        }

        spark_nemochonk_tma::tma_fence_view_async_shared();
        spark_nemochonk_tma::math_warps_sync_128();
        if (tid == 0) {
            spark_nemochonk_tma::mbarrier_arrive_u64(&sm.mbar_empty[buf]);
        }

        if (is_last_sb != 0u) {
            ++sb_done;
        }
        ++ustep;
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
    int32_t req_id,
    const int32_t* block_table,
    int64_t bt_stride0,
    int32_t page_size,
    int64_t block_stride_rows,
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
            mqa_resolve_single_key(
                row_indices[pos],
                req_id,
                block_table,
                bt_stride0,
                page_size,
                block_stride_rows,
                s_kv,
                idx,
                valid
            );
        }
        sm->chunk_indices[meta_slot][tx] = idx;
        sm->valid_flags[meta_slot][tx] = valid;
        const uint32_t vmask = __ballot_sync(0xffffffffu, valid != 0u);
        if ((tx & 31) == 0) {
            sm->valid_mask[meta_slot][tx >> 5] = vmask;
        }
    }
}

__device__ __forceinline__ bool mqa_chunk_has_any_valid(const MqaDynamicSmem* sm, int meta_slot) {
    return ((sm->valid_mask[meta_slot][0] | sm->valid_mask[meta_slot][1]) != 0u);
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
                for (int q4 = 0; q4 < 4; ++q4) {
                    float kf0[4], kf1[4];
                    dsa_fp8x4_e4m3fn_to_f32x4(pk0.w[q4], kf0[0], kf0[1], kf0[2], kf0[3]);
                    dsa_fp8x4_e4m3fn_to_f32x4(pk1.w[q4], kf1[0], kf1[1], kf1[2], kf1[3]);
                    const int du = d0 + q4 * 4;
                    #pragma unroll
                    for (int b4 = 0; b4 < 4; ++b4) {
                        dot0[0] = dsa_fmaf_rn(sm->q[warp * 2 + 0][du + b4], kf0[b4], dot0[0]);
                        dot0[1] = dsa_fmaf_rn(sm->q[warp * 2 + 1][du + b4], kf0[b4], dot0[1]);
                        dot1[0] = dsa_fmaf_rn(sm->q[warp * 2 + 0][128 + du + b4], kf1[b4], dot1[0]);
                        dot1[1] = dsa_fmaf_rn(sm->q[warp * 2 + 1][128 + du + b4], kf1[b4], dot1[1]);
                    }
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
            dsa_fp8x4_e4m3fn_to_f32x4(raw2.x, vf[0], vf[1], vf[2], vf[3]);
            dsa_fp8x4_e4m3fn_to_f32x4(raw2.y, vf[4], vf[5], vf[6], vf[7]);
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
// in registers with double-buffered SM121 `cp.async` staging, optional in-register `block_table`
// page translation, and `chunk_any_valid == 0` short-circuiting.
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
    const int32_t* token_to_req,
    const int32_t* block_table,
    int64_t bt_stride0,
    int32_t page_size,
    int64_t block_stride_rows,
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
    const int32_t req_id = (block_table != nullptr)
        ? ((token_to_req != nullptr) ? token_to_req[row] : static_cast<int32_t>(row))
        : 0;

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
            mqa_resolve_chunk_indices(
                row_indices, eff_topk, s_kv, req_id, block_table, bt_stride0,
                page_size, block_stride_rows, 0, sm, 0, tx
            );
            if (active_chunks > 1) {
                mqa_resolve_chunk_indices(
                    row_indices, eff_topk, s_kv, req_id, block_table, bt_stride0,
                    page_size, block_stride_rows, kMqaBlockI, sm, 1, tx
                );
            }
            __syncthreads();
            if (mqa_chunk_has_any_valid(sm, 0)) {
                mqa_stage_fp8_chunk_async(kv_u8, aligned_fallback, stride_kv_bytes, sm, 0, 0, aligned_16b, tx);
            }
            sm121_cp_async_commit();
            if (active_chunks > 1) {
                if (mqa_chunk_has_any_valid(sm, 1)) {
                    mqa_stage_fp8_chunk_async(kv_u8, aligned_fallback, stride_kv_bytes, sm, 1, 1, aligned_16b, tx);
                }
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

                if (mqa_chunk_has_any_valid(sm, cur)) {
                    mqa_chunk_qk_softmax<true>(sm, cur, cur, h0, h_q, sm_scale_log2, m_g, l_g, warp, lane);
                    __syncthreads();
                    mqa_chunk_pv_accum<true>(sm, cur, cur, O_g, warp, lane);
                    __syncthreads();
                }

                if (c + 2 < active_chunks) {
                    mqa_resolve_chunk_indices(
                        row_indices, eff_topk, s_kv, req_id, block_table, bt_stride0,
                        page_size, block_stride_rows, (c + 2) * kMqaBlockI, sm, cur, tx
                    );
                    __syncthreads();
                    if (mqa_chunk_has_any_valid(sm, cur)) {
                        mqa_stage_fp8_chunk_async(kv_u8, aligned_fallback, stride_kv_bytes, sm, cur, cur, aligned_16b, tx);
                    }
                    sm121_cp_async_commit();
                }

                if ((c % kMqaSegChunks) == (kMqaSegChunks - 1) || (c == active_chunks - 1)) {
                    dsa_mqa_fold_segment_8(M_acc[0], L_acc[0], O_acc[0], m_g[0], l_g[0], O_g[0]);
                    dsa_mqa_fold_segment_8(M_acc[1], L_acc[1], O_acc[1], m_g[1], l_g[1], O_g[1]);
                }
            }
        } else {
            // BF16 KV double-buffered K/V ping-pong (`K[c]` in `buf[0]`, `V[c]` overlapped into `buf[1]`):
            mqa_resolve_chunk_indices(
                row_indices, eff_topk, s_kv, req_id, block_table, bt_stride0,
                page_size, block_stride_rows, 0, sm, 0, tx
            );
            __syncthreads();
            if (mqa_chunk_has_any_valid(sm, 0)) {
                mqa_stage_bf16_half_async(kv_u8, aligned_fallback, stride_kv_bytes, 0, sm, 0, 0, aligned_16b, tx);
            }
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

                const bool cur_any_valid = mqa_chunk_has_any_valid(sm, meta_cur);

                // Overlapped async fetch of `V[c]` into `buf[1]` + next chunk indices while `Q * K[c]^T` runs:
                if (cur_any_valid) {
                    mqa_stage_bf16_half_async(kv_u8, aligned_fallback, stride_kv_bytes, 1, sm, meta_cur, 1, aligned_16b, tx);
                    sm121_cp_async_commit();
                }
                if (c + 1 < active_chunks) {
                    mqa_resolve_chunk_indices(
                        row_indices, eff_topk, s_kv, req_id, block_table, bt_stride0,
                        page_size, block_stride_rows, (c + 1) * kMqaBlockI, sm, meta_nxt, tx
                    );
                }

                if (cur_any_valid) {
                    mqa_chunk_qk_softmax<false>(sm, meta_cur, 0, h0, h_q, sm_scale_log2, m_g, l_g, warp, lane);
                    sm121_cp_async_wait<0>();
                }
                __syncthreads();

                // Overlapped async fetch of `K[c + 1]` into `buf[0]` while `P[c] * V[c]` runs:
                if (c + 1 < active_chunks) {
                    if (mqa_chunk_has_any_valid(sm, meta_nxt)) {
                        mqa_stage_bf16_half_async(kv_u8, aligned_fallback, stride_kv_bytes, 0, sm, meta_nxt, 0, aligned_16b, tx);
                    }
                    sm121_cp_async_commit();
                }

                if (cur_any_valid) {
                    mqa_chunk_pv_accum<false>(sm, meta_cur, 1, O_g, warp, lane);
                }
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

// Multi-CTA split-`I` `decode` (`M <= decode_max_m`): 1 CTA per `(row, head_group, seg)` computing
// the EXACT SAME 128-key segment `(O_seg, m_seg, l_seg)` (`SEG_CHUNKS = 2` x `BLOCK_I = 64`).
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
    const int32_t* token_to_req,
    const int32_t* block_table,
    int64_t bt_stride0,
    int32_t page_size,
    int64_t block_stride_rows,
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
        const int32_t req_id = (block_table != nullptr)
            ? ((token_to_req != nullptr) ? token_to_req[row] : static_cast<int32_t>(row))
            : 0;

        const uintptr_t aligned_addr = (reinterpret_cast<uintptr_t>(kv_u8) + 15u) & ~uintptr_t(15u);
        const uint8_t* aligned_fallback = (s_kv > 0 && stride_kv_bytes >= 32)
            ? reinterpret_cast<const uint8_t*>(aligned_addr)
            : kv_u8;
        const bool aligned_16b = ((reinterpret_cast<uintptr_t>(kv_u8) & 15u) == 0u)
            && ((static_cast<uint64_t>(stride_kv_bytes) & 15ull) == 0ull);

        if constexpr (IS_FP8) {
            mqa_resolve_chunk_indices(
                row_indices, eff_topk, s_kv, req_id, block_table, bt_stride0,
                page_size, block_stride_rows, seg_start, sm, 0, tx
            );
            if (seg_chunks_active > 1) {
                mqa_resolve_chunk_indices(
                    row_indices, eff_topk, s_kv, req_id, block_table, bt_stride0,
                    page_size, block_stride_rows, seg_start + kMqaBlockI, sm, 1, tx
                );
            }
            __syncthreads();
            const bool valid0 = mqa_chunk_has_any_valid(sm, 0);
            const bool valid1 = (seg_chunks_active > 1) && mqa_chunk_has_any_valid(sm, 1);
            if (valid0 || valid1) {
                mqa_load_q_block(q_bf16, stride_q_token, stride_q_head, row, h0, h_q, sm, tx);
                if (valid0) {
                    mqa_stage_fp8_chunk_async(kv_u8, aligned_fallback, stride_kv_bytes, sm, 0, 0, aligned_16b, tx);
                }
                sm121_cp_async_commit();
                if (seg_chunks_active > 1) {
                    if (valid1) {
                        mqa_stage_fp8_chunk_async(kv_u8, aligned_fallback, stride_kv_bytes, sm, 1, 1, aligned_16b, tx);
                    }
                    sm121_cp_async_commit();
                }

                for (int c = 0; c < seg_chunks_active; ++c) {
                    if (c + 1 < seg_chunks_active) {
                        sm121_cp_async_wait<1>();
                    } else {
                        sm121_cp_async_wait<0>();
                    }
                    __syncthreads();
                    if (mqa_chunk_has_any_valid(sm, c)) {
                        mqa_chunk_qk_softmax<true>(sm, c, c, h0, h_q, sm_scale_log2, m_g, l_g, warp, lane);
                        __syncthreads();
                        mqa_chunk_pv_accum<true>(sm, c, c, O_g, warp, lane);
                        __syncthreads();
                    }
                }
            }
        } else {
            mqa_load_q_block(q_bf16, stride_q_token, stride_q_head, row, h0, h_q, sm, tx);
            mqa_resolve_chunk_indices(
                row_indices, eff_topk, s_kv, req_id, block_table, bt_stride0,
                page_size, block_stride_rows, seg_start, sm, 0, tx
            );
            __syncthreads();
            if (mqa_chunk_has_any_valid(sm, 0)) {
                mqa_stage_bf16_half_async(kv_u8, aligned_fallback, stride_kv_bytes, 0, sm, 0, 0, aligned_16b, tx);
            }
            sm121_cp_async_commit();

            for (int c = 0; c < seg_chunks_active; ++c) {
                const int meta_cur = c & 1;
                const int meta_nxt = meta_cur ^ 1;
                sm121_cp_async_wait<0>();
                __syncthreads();
                const bool cur_any_valid = mqa_chunk_has_any_valid(sm, meta_cur);
                if (cur_any_valid) {
                    mqa_stage_bf16_half_async(kv_u8, aligned_fallback, stride_kv_bytes, 1, sm, meta_cur, 1, aligned_16b, tx);
                    sm121_cp_async_commit();
                }
                if (c + 1 < seg_chunks_active) {
                    mqa_resolve_chunk_indices(
                        row_indices, eff_topk, s_kv, req_id, block_table, bt_stride0,
                        page_size, block_stride_rows, seg_start + kMqaBlockI, sm, meta_nxt, tx
                    );
                }

                if (cur_any_valid) {
                    mqa_chunk_qk_softmax<false>(sm, meta_cur, 0, h0, h_q, sm_scale_log2, m_g, l_g, warp, lane);
                    sm121_cp_async_wait<0>();
                }
                __syncthreads();

                if (c + 1 < seg_chunks_active) {
                    if (mqa_chunk_has_any_valid(sm, meta_nxt)) {
                        mqa_stage_bf16_half_async(kv_u8, aligned_fallback, stride_kv_bytes, 0, sm, meta_nxt, 0, aligned_16b, tx);
                    }
                    sm121_cp_async_commit();
                }
                if (cur_any_valid) {
                    mqa_chunk_pv_accum<false>(sm, meta_cur, 1, O_g, warp, lane);
                }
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

// ============================================================================
// PART 3B (Track 11B-1): Blackwell `sm_121a` Warp-Specialized (`8 + 1` Warps =
// `288` Threads) 1D Hardware TMA (`cp.async.bulk`) `sm121_sparse_mqa` (`fp8_ds_mla`,
// `<= 64` x `528 B` TMA ops/chunk vs `2,112` `LDGSTS` = `33x` G2S op reduction!)
// ============================================================================

__device__ __forceinline__ void mqa_tma_producer_warp_loop(
    const uint8_t* kv_u8,
    int64_t stride_kv_bytes,
    int64_t s_kv,
    const int32_t* row_indices,
    int eff_topk,
    int32_t req_id,
    const int32_t* block_table,
    int64_t bt_stride0,
    int32_t page_size,
    int64_t block_stride_rows,
    int c_begin,
    int n_chunks,
    MqaDynamicSmem* sm,
    int io_lane
) {
    for (int step = 0; step < n_chunks; ++step) {
        const int buf = step & 1;
        if (step >= 2) {
            const uint32_t empty_parity = static_cast<uint32_t>(((step - 2) >> 1) & 1);
            spark_nemochonk_tma::mbarrier_wait_parity(&sm->mbar_empty[buf], empty_parity);
        }

        const int chunk_start = (c_begin + step) * kMqaBlockI;
        const int pos0 = chunk_start + io_lane;
        const int pos1 = chunk_start + 32 + io_lane;

        int32_t phys0 = -1;
        uint8_t val0 = 0u;
        if (pos0 < eff_topk) {
            mqa_resolve_single_key(
                row_indices[pos0], req_id, block_table, bt_stride0,
                page_size, block_stride_rows, s_kv, phys0, val0
            );
        }

        int32_t phys1 = -1;
        uint8_t val1 = 0u;
        if (pos1 < eff_topk) {
            mqa_resolve_single_key(
                row_indices[pos1], req_id, block_table, bt_stride0,
                page_size, block_stride_rows, s_kv, phys1, val1
            );
        }

        const uint32_t vmask0 = __ballot_sync(0xffffffffu, val0 != 0u);
        const uint32_t vmask1 = __ballot_sync(0xffffffffu, val1 != 0u);
        const uint32_t n_valid = static_cast<uint32_t>(__popc(vmask0) + __popc(vmask1));

        if (io_lane == 0) {
            spark_nemochonk_tma::mbarrier_expect_tx_only(
                &sm->mbar_full[buf],
                n_valid * static_cast<uint32_t>(kMqaFp8RowBytes)
            );
        }
        __syncwarp();

        uint8_t* dst_base = sm->kv_buf[buf];
        if (val0 != 0u) {
            spark_nemochonk_tma::cp_async_bulk_g2s(
                dst_base + io_lane * kMqaFp8SmemStride,
                kv_u8 + static_cast<int64_t>(phys0) * stride_kv_bytes,
                static_cast<uint32_t>(kMqaFp8RowBytes),
                &sm->mbar_full[buf]
            );
        }
        if (val1 != 0u) {
            spark_nemochonk_tma::cp_async_bulk_g2s(
                dst_base + (32 + io_lane) * kMqaFp8SmemStride,
                kv_u8 + static_cast<int64_t>(phys1) * stride_kv_bytes,
                static_cast<uint32_t>(kMqaFp8RowBytes),
                &sm->mbar_full[buf]
            );
        }

        sm->valid_flags[buf][io_lane] = val0;
        sm->valid_flags[buf][32 + io_lane] = val1;
        if (io_lane == 0) {
            sm->valid_mask[buf][0] = vmask0;
            sm->valid_mask[buf][1] = vmask1;
        }

        // MANDATORY CTA-scope fence + warp sync before `mbarrier_arrive` so generic-proxy
        // `st.shared` metadata writes (`valid_flags`, `valid_mask`) are ordered before release!
        spark_nemochonk_tma::tma_fence_acq_rel_cta();
        __syncwarp();
        if (io_lane == 0) {
            spark_nemochonk_tma::mbarrier_arrive_u64(&sm->mbar_full[buf]);
        }
    }
}

__global__ __launch_bounds__(288, 1) void sm121_sparse_mqa_extend_tma_kernel(
    const uint16_t* q_bf16,
    int64_t stride_q_token,
    int64_t stride_q_head,
    const uint8_t* kv_u8,
    int64_t stride_kv_bytes,
    int64_t s_kv,
    const int32_t* indices,
    int64_t stride_indices_token,
    const int32_t* topk_length,
    const int32_t* token_to_req,
    const int32_t* block_table,
    int64_t bt_stride0,
    int32_t page_size,
    int64_t block_stride_rows,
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
    const int tid = static_cast<int>(threadIdx.x);

    int eff_topk = index_topk;
    if (topk_length != nullptr) {
        const int tl = topk_length[row];
        if (tl < eff_topk) eff_topk = tl;
    }
    if (eff_topk < 0) eff_topk = 0;

    const int active_chunks = (eff_topk + kMqaBlockI - 1) / kMqaBlockI;

    if (active_chunks > 0) {
        if (tid < kMqaCtaThreads) {
            mqa_load_q_block(q_bf16, stride_q_token, stride_q_head, row, h0, h_q, sm, tid);
        }
        if (tid == 0) {
            spark_nemochonk_tma::mbarrier_init_u64(&sm->mbar_full[0], 1u);
            spark_nemochonk_tma::mbarrier_init_u64(&sm->mbar_full[1], 1u);
            spark_nemochonk_tma::mbarrier_init_u64(&sm->mbar_empty[0], 8u);
            spark_nemochonk_tma::mbarrier_init_u64(&sm->mbar_empty[1], 8u);
        }
        __syncthreads();  // Last CTA-wide sync: Warp 8 & Warps 0..7 diverge cleanly below!

        if (tid >= kMqaCtaThreads) {
            const int32_t* row_indices = indices + static_cast<int64_t>(row) * stride_indices_token;
            const int32_t req_id = (block_table != nullptr)
                ? ((token_to_req != nullptr) ? token_to_req[row] : static_cast<int32_t>(row))
                : 0;
            mqa_tma_producer_warp_loop(
                kv_u8, stride_kv_bytes, s_kv, row_indices, eff_topk,
                req_id, block_table, bt_stride0, page_size, block_stride_rows,
                0, active_chunks, sm, tid - kMqaCtaThreads
            );
            return;
        }
    } else if (tid >= kMqaCtaThreads) {
        return;
    }

    const int warp = tid >> 5;
    const int lane = tid & 31;

    float M_acc[2] = {dsa_neg_inf(), dsa_neg_inf()};
    float L_acc[2] = {0.0f, 0.0f};
    float O_acc[2][8] = {};

    float m_g[2] = {dsa_neg_inf(), dsa_neg_inf()};
    float l_g[2] = {0.0f, 0.0f};
    float O_g[2][8] = {};

    for (int c = 0; c < active_chunks; ++c) {
        const int buf = c & 1;
        const uint32_t full_parity = static_cast<uint32_t>((c >> 1) & 1);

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

        spark_nemochonk_tma::mbarrier_wait_parity(&sm->mbar_full[buf], full_parity);

        if (mqa_chunk_has_any_valid(sm, buf)) {
            mqa_chunk_qk_softmax<true>(sm, buf, buf, h0, h_q, sm_scale_log2, m_g, l_g, warp, lane);
            // Synchronize ONLY the 256 math threads (`bar.sync 1, 256;`) — NEVER `__syncthreads()`!
            spark_nemochonk_tma::math_warps_sync_256();
            mqa_chunk_pv_accum<true>(sm, buf, buf, O_g, warp, lane);
        }

        spark_nemochonk_tma::tma_fence_view_async_shared();
        __syncwarp();
        if (lane == 0) {
            spark_nemochonk_tma::mbarrier_arrive_u64(&sm->mbar_empty[buf]);
        }

        if ((c % kMqaSegChunks) == (kMqaSegChunks - 1) || (c == active_chunks - 1)) {
            dsa_mqa_fold_segment_8(M_acc[0], L_acc[0], O_acc[0], m_g[0], l_g[0], O_g[0]);
            dsa_mqa_fold_segment_8(M_acc[1], L_acc[1], O_acc[1], m_g[1], l_g[1], O_g[1]);
        }
    }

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

__global__ __launch_bounds__(288, 1) void sm121_sparse_mqa_decode_split_tma_kernel(
    const uint16_t* q_bf16,
    int64_t stride_q_token,
    int64_t stride_q_head,
    const uint8_t* kv_u8,
    int64_t stride_kv_bytes,
    int64_t s_kv,
    const int32_t* indices,
    int64_t stride_indices_token,
    const int32_t* topk_length,
    const int32_t* token_to_req,
    const int32_t* block_table,
    int64_t bt_stride0,
    int32_t page_size,
    int64_t block_stride_rows,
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
    const int tid = static_cast<int>(threadIdx.x);

    int eff_topk = index_topk;
    if (topk_length != nullptr) {
        const int tl = topk_length[row];
        if (tl < eff_topk) eff_topk = tl;
    }
    if (eff_topk < 0) eff_topk = 0;

    const int seg_start = seg * kMqaSegmentKeys;
    const int seg_chunks_active = (seg_start < eff_topk)
        ? (((seg_start + kMqaBlockI) < eff_topk) ? 2 : 1)
        : 0;

    if (seg_chunks_active > 0) {
        if (tid < kMqaCtaThreads) {
            mqa_load_q_block(q_bf16, stride_q_token, stride_q_head, row, h0, h_q, sm, tid);
        }
        if (tid == 0) {
            spark_nemochonk_tma::mbarrier_init_u64(&sm->mbar_full[0], 1u);
            spark_nemochonk_tma::mbarrier_init_u64(&sm->mbar_full[1], 1u);
            spark_nemochonk_tma::mbarrier_init_u64(&sm->mbar_empty[0], 8u);
            spark_nemochonk_tma::mbarrier_init_u64(&sm->mbar_empty[1], 8u);
        }
        __syncthreads();

        if (tid >= kMqaCtaThreads) {
            const int32_t* row_indices = indices + static_cast<int64_t>(row) * stride_indices_token;
            const int32_t req_id = (block_table != nullptr)
                ? ((token_to_req != nullptr) ? token_to_req[row] : static_cast<int32_t>(row))
                : 0;
            mqa_tma_producer_warp_loop(
                kv_u8, stride_kv_bytes, s_kv, row_indices, eff_topk,
                req_id, block_table, bt_stride0, page_size, block_stride_rows,
                seg * kMqaSegChunks, seg_chunks_active, sm, tid - kMqaCtaThreads
            );
            return;
        }
    } else if (tid >= kMqaCtaThreads) {
        return;
    }

    const int warp = tid >> 5;
    const int lane = tid & 31;

    float m_g[2] = {dsa_neg_inf(), dsa_neg_inf()};
    float l_g[2] = {0.0f, 0.0f};
    float O_g[2][8] = {};

    for (int c = 0; c < seg_chunks_active; ++c) {
        const int buf = c & 1;
        spark_nemochonk_tma::mbarrier_wait_parity(&sm->mbar_full[buf], 0u);

        if (mqa_chunk_has_any_valid(sm, buf)) {
            mqa_chunk_qk_softmax<true>(sm, buf, buf, h0, h_q, sm_scale_log2, m_g, l_g, warp, lane);
            spark_nemochonk_tma::math_warps_sync_256();
            mqa_chunk_pv_accum<true>(sm, buf, buf, O_g, warp, lane);
        }

        spark_nemochonk_tma::tma_fence_view_async_shared();
        __syncwarp();
        if (lane == 0) {
            spark_nemochonk_tma::mbarrier_arrive_u64(&sm->mbar_empty[buf]);
        }
    }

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

static bool ensure_mqa_tma_smem_configured() {
#if defined(__NVCC__) && defined(__CUDA_ARCH_LIST__) && (__CUDA_ARCH_LIST__ < 1200)
    return false;
#else
    static int s_tma_state = -1;
    if (s_tma_state >= 0) return (s_tma_state == 1);
    const int smem_bytes = static_cast<int>(sizeof(MqaDynamicSmem));
    if (cudaFuncSetAttribute(
            sm121_sparse_mqa_extend_tma_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            smem_bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        s_tma_state = 0;
        return false;
    }
    if (cudaFuncSetAttribute(
            sm121_sparse_mqa_decode_split_tma_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            smem_bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        s_tma_state = 0;
        return false;
    }
    s_tma_state = 1;
    return true;
#endif
}

static void ensure_indexer_smem_carveout() {
    static std::atomic<uint64_t> s_carveout_mask{0};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        return;
    }
    const uint64_t dev_bit = 1ULL << static_cast<unsigned>(dev);
    if ((s_carveout_mask.load(std::memory_order_relaxed) & dev_bit) != 0ULL) {
        return;
    }
    (void)cudaFuncSetAttribute(
        sm121_indexer_score_kpool_kernel<1>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        100
    );
    (void)cudaFuncSetAttribute(
        sm121_indexer_score_kpool_kernel<3>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        100
    );
    (void)cudaFuncSetAttribute(
        sm121_indexer_score_kpool_kernel<4>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        100
    );
    (void)cudaFuncSetAttribute(
        sm121_indexer_score_kpool_tma_kernel<1>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        100
    );
    (void)cudaFuncSetAttribute(
        sm121_indexer_score_kpool_tma_kernel<3>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        100
    );
    (void)cudaFuncSetAttribute(
        sm121_indexer_score_kpool_tma_kernel<4>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        100
    );
    (void)cudaFuncSetAttribute(
        sm121_indexer_topk_row_kernel,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        100
    );
    (void)cudaGetLastError();
    s_carveout_mask.fetch_or(dev_bit, std::memory_order_relaxed);
}

// ============================================================================
// PART 4 (ABI v2): Fused SM121 DSA Indexer Prologue (`q_input_norm` +
// `wk_weights_proj` + `k_norm` + UE8M0 FP8 `k_cache` Write) &
// AoT SM121 `q_quant_scale_clear` Across 13 DSA Layers (`1 <= M <= 64`)
// ============================================================================

__device__ __forceinline__ void dsa_fence_acq_rel_gpu() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700) && (defined(__NVCC__) || defined(__CUDA__))
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
#else
    __threadfence();
#endif
}

__device__ __forceinline__ uint32_t dsa_atomic_inc_acq_rel_gpu_u32(uint32_t* addr, uint32_t limit) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700) && (defined(__NVCC__) || defined(__CUDA__))
    uint32_t prior = 0u;
    asm volatile(
        "atom.acq_rel.gpu.global.inc.u32 %0, [%1], %2;"
        : "=r"(prior)
        : "l"(addr), "r"(limit)
        : "memory"
    );
    return prior;
#else
    return atomicInc(addr, limit);
#endif
}

__device__ __forceinline__ void dsa_st_global_coherent_u16(uint16_t* dst, uint16_t v) {
#if defined(__CUDA_ARCH__) && (defined(__NVCC__) || defined(__CUDA__))
    asm volatile("st.global.u16 [%0], %1;" :: "l"(dst), "h"(v) : "memory");
#else
    *dst = v;
#endif
}

__device__ __forceinline__ uint32_t dsa_ld_global_coherent_u32(const uint32_t* src) {
#if defined(__CUDA_ARCH__) && (defined(__NVCC__) || defined(__CUDA__))
    uint32_t v = 0u;
    asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(src) : "memory");
    return v;
#else
    return *src;
#endif
}

__device__ __forceinline__ uint2 dsa_ld_stream_u2(const void* src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && (defined(__NVCC__) || defined(__CUDA__))
    if ((reinterpret_cast<uintptr_t>(src) & 7u) == 0u) {
        uint2 v = {0u, 0u};
        asm(
            "ld.global.cs.v2.u32 {%0, %1}, [%2];"
            : "=r"(v.x), "=r"(v.y)
            : "l"(src)
        );
        return v;
    }
#endif
    const uint16_t* p = static_cast<const uint16_t*>(src);
    uint2 v;
    v.x = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 16);
    v.y = static_cast<uint32_t>(p[2]) | (static_cast<uint32_t>(p[3]) << 16);
    return v;
}

__device__ __forceinline__ Pack16 dsa_ld_bf16x8_pack16(const uint16_t* src) {
    Pack16 out = {{0u, 0u, 0u, 0u}};
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && (defined(__NVCC__) || defined(__CUDA__))
    if ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) {
        asm(
            "ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
            : "=r"(out.w[0]), "=r"(out.w[1]), "=r"(out.w[2]), "=r"(out.w[3])
            : "l"(src)
        );
        return out;
    }
#endif
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        out.w[w] = static_cast<uint32_t>(src[2 * w]) |
                   (static_cast<uint32_t>(src[2 * w + 1]) << 16);
    }
    return out;
}

__device__ __forceinline__ void dsa_st_bf16x8_pack16(uint16_t* dst, const Pack16& p) {
    if ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) {
        *reinterpret_cast<Pack16*>(dst) = p;
        return;
    }
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        dst[2 * w]     = static_cast<uint16_t>(p.w[w] & 0xFFFFu);
        dst[2 * w + 1] = static_cast<uint16_t>(p.w[w] >> 16);
    }
}

template <int R_TOK>
__global__ __launch_bounds__(kIndexerPrologueThreads, 3)
void sm121_indexer_prologue_qnorm_wk_kcache_kernel(
    const uint16_t* hidden_states,
    int64_t stride_h_row,
    const uint16_t* q_norm_w,
    const uint16_t* q_norm_b,
    float q_norm_eps,
    const uint16_t* wk_weight_bf16,
    const uint16_t* k_norm_w,
    const uint16_t* k_norm_b,
    float k_norm_eps,
    float k_amax_floor,
    uint16_t* q_in_bf16_out,
    uint16_t* weights_bf16_out,
    uint8_t* indexer_k_cache,
    int cache_num_blocks,
    int cache_block_size,
    int64_t cache_block_stride_bytes,
    int use_mx_scale,
    const void* slot_mapping,
    int num_slot_tokens,
    int slot_is_i64,
    uint16_t* k_scratch,
    uint32_t* arrival_cnt,
    int M,
    int H,
    int n_heads
) {
    const int bx = static_cast<int>(blockIdx.x);
    const int bg = static_cast<int>(blockIdx.y);
    const int m0 = bg * R_TOK;
    if (m0 >= M) return;
    const int m_cnt = (m0 + R_TOK <= M) ? R_TOK : (M - m0);
    const int tid = static_cast<int>(threadIdx.x);  // 0..255 (8 warps)
    const int warp = tid >> 5;                      // 0..7
    const int lane = tid & 31;                      // 0..31

    __shared__ __align__(16) uint2 s_x[R_TOK][8 * 32];
    __shared__ float s_wsum[8];
    __shared__ float s_stats[2];
    __shared__ uint32_t s_is_last_k_cta[1];

    // -----------------------------------------------------------------------
    // CTA `bx == 0`: Exact `0-ULP` Batch-Invariant 256-Thread `q_input_norm`
    // (`LayerNorm(H, eps=q_norm_eps)`, `H <= 8192`, `H % 8 == 0`, e.g. 5632)
    // -----------------------------------------------------------------------
    if (bx == 0) {
        const float inv_h = static_cast<float>(H);
        for (int dm = 0; dm < m_cnt; ++dm) {
            const int tok = m0 + dm;
            const uint16_t* row_in = hidden_states + static_cast<int64_t>(tok) * stride_h_row;
            uint16_t* row_out = q_in_bf16_out + static_cast<int64_t>(tok) * H;

            float x_reg[4][8];
            float t_sum = 0.0f;
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int col = (it * kIndexerPrologueThreads + tid) * 8;
                if (col < H) {
                    const Pack16 p = dsa_ld_bf16x8_pack16(row_in + col);
                    #pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        const float v0 = dsa_bf16_to_f32(static_cast<uint16_t>(p.w[w] & 0xFFFFu));
                        const float v1 = dsa_bf16_to_f32(static_cast<uint16_t>(p.w[w] >> 16));
                        x_reg[it][2 * w + 0] = v0;
                        x_reg[it][2 * w + 1] = v1;
                        t_sum = dsa_fadd_rn(t_sum, v0);
                        t_sum = dsa_fadd_rn(t_sum, v1);
                    }
                } else {
                    #pragma unroll
                    for (int d = 0; d < 8; ++d) x_reg[it][d] = 0.0f;
                }
            }

            const float w_sum = sm121_warp_tree_sum_f32(t_sum);
            if (lane == 0) {
                s_wsum[warp] = w_sum;
            }
            __syncthreads();

            if (warp == 0 && lane == 0) {
                const float tot = dsa_fadd_rn(
                    dsa_fadd_rn(dsa_fadd_rn(s_wsum[0], s_wsum[4]), dsa_fadd_rn(s_wsum[2], s_wsum[6])),
                    dsa_fadd_rn(dsa_fadd_rn(s_wsum[1], s_wsum[5]), dsa_fadd_rn(s_wsum[3], s_wsum[7]))
                );
                s_stats[0] = dsa_fdiv_rn(tot, inv_h);
            }
            __syncthreads();

            const float mean = s_stats[0];
            float t_var = 0.0f;
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int col = (it * kIndexerPrologueThreads + tid) * 8;
                if (col < H) {
                    #pragma unroll
                    for (int d = 0; d < 8; ++d) {
                        const float df = dsa_fsub_rn(x_reg[it][d], mean);
                        t_var = dsa_fadd_rn(t_var, dsa_fmul_rn(df, df));
                    }
                }
            }

            const float w_var = sm121_warp_tree_sum_f32(t_var);
            if (lane == 0) {
                s_wsum[warp] = w_var;
            }
            __syncthreads();

            if (warp == 0 && lane == 0) {
                const float tot_v = dsa_fadd_rn(
                    dsa_fadd_rn(dsa_fadd_rn(s_wsum[0], s_wsum[4]), dsa_fadd_rn(s_wsum[2], s_wsum[6])),
                    dsa_fadd_rn(dsa_fadd_rn(s_wsum[1], s_wsum[5]), dsa_fadd_rn(s_wsum[3], s_wsum[7]))
                );
                const float var = dsa_fdiv_rn(tot_v, inv_h);
                s_stats[1] = dsa_fdiv_rn(1.0f, dsa_fsqrt_rn(dsa_fadd_rn(var, q_norm_eps)));
            }
            __syncthreads();

            const float rstd = s_stats[1];
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int col = (it * kIndexerPrologueThreads + tid) * 8;
                if (col < H) {
                    const Pack16 pw = dsa_ld_bf16x8_pack16(q_norm_w + col);
                    const Pack16 pb = dsa_ld_bf16x8_pack16(q_norm_b + col);
                    Pack16 po;
                    #pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        const float wl = dsa_bf16_to_f32(static_cast<uint16_t>(pw.w[w] & 0xFFFFu));
                        const float wh = dsa_bf16_to_f32(static_cast<uint16_t>(pw.w[w] >> 16));
                        const float bl = dsa_bf16_to_f32(static_cast<uint16_t>(pb.w[w] & 0xFFFFu));
                        const float bh = dsa_bf16_to_f32(static_cast<uint16_t>(pb.w[w] >> 16));
                        const float yl = dsa_fadd_rn(
                            dsa_fmul_rn(dsa_fmul_rn(dsa_fsub_rn(x_reg[it][2 * w + 0], mean), rstd), wl),
                            bl
                        );
                        const float yh = dsa_fadd_rn(
                            dsa_fmul_rn(dsa_fmul_rn(dsa_fsub_rn(x_reg[it][2 * w + 1], mean), rstd), wh),
                            bh
                        );
                        const uint16_t ol = dsa_f32_to_bf16_rn(yl);
                        const uint16_t oh = dsa_f32_to_bf16_rn(yh);
                        po.w[w] = static_cast<uint32_t>(ol) | (static_cast<uint32_t>(oh) << 16);
                    }
                    dsa_st_bf16x8_pack16(row_out + col, po);
                }
            }
            if (dm + 1 < m_cnt) {
                __syncthreads();
            }
        }
        return;
    }

    // -----------------------------------------------------------------------
    // CTAs `bx >= 1`: 1-Warp-Per-Row `0-ULP` Batch-Invariant `wk_weights_proj`
    // (`bx in 1..16` = 128 `k` rows + last-CTA `k_norm` & `indexer_k_cache`
    // scatter; `bx > 16` = `n_heads` `weights` rows)
    // -----------------------------------------------------------------------
    const int out_r = (bx - 1) * 8 + warp;
    const int total_out = kIndexerHeadDim + n_heads;
    const bool out_valid = (out_r < total_out);

    float acc[R_TOK];
    #pragma unroll
    for (int dm = 0; dm < R_TOK; ++dm) {
        acc[dm] = 0.0f;
    }

    for (int c_stage = 0; c_stage < H; c_stage += 1024) {
        const int stage_cols = (c_stage + 1024 <= H) ? 1024 : (H - c_stage);
        const int u4_valid = stage_cols >> 3;

        constexpr int kTotalU4Slots = R_TOK * 128;
        constexpr int kStageIters = (kTotalU4Slots + kIndexerPrologueThreads - 1) / kIndexerPrologueThreads;
        #pragma unroll
        for (int it = 0; it < kStageIters; ++it) {
            const int idx = it * kIndexerPrologueThreads + tid;
            if (idx < kTotalU4Slots) {
                const int dm = idx >> 7;
                const int c_u4 = idx & 127;
                if (c_u4 < u4_valid) {
                    Pack16 p = {{0u, 0u, 0u, 0u}};
                    if (dm < m_cnt) {
                        const uint16_t* src = hidden_states
                            + static_cast<int64_t>(m0 + dm) * stride_h_row
                            + (c_stage + c_u4 * 8);
                        p = dsa_ld_bf16x8_pack16(src);
                    }
                    *reinterpret_cast<Pack16*>(&s_x[dm][c_u4 * 2]) = p;
                }
            }
        }
        __syncthreads();

        if (out_valid) {
            const int stage_chunks = stage_cols >> 7;
            const uint16_t* w_row_base = wk_weight_bf16 + static_cast<size_t>(out_r) * H + c_stage;
            for (int sc = 0; sc < stage_chunks; ++sc) {
                const uint2 w4 = dsa_ld_stream_u2(w_row_base + sc * 128 + lane * 4);
                const float wf0 = dsa_bf16_to_f32(static_cast<uint16_t>(w4.x & 0xFFFFu));
                const float wf1 = dsa_bf16_to_f32(static_cast<uint16_t>(w4.x >> 16));
                const float wf2 = dsa_bf16_to_f32(static_cast<uint16_t>(w4.y & 0xFFFFu));
                const float wf3 = dsa_bf16_to_f32(static_cast<uint16_t>(w4.y >> 16));
                const int sx_col = sc * 32 + lane;

                #pragma unroll
                for (int dm = 0; dm < R_TOK; ++dm) {
                    const uint2 x4 = s_x[dm][sx_col];
                    const float xf0 = dsa_bf16_to_f32(static_cast<uint16_t>(x4.x & 0xFFFFu));
                    const float xf1 = dsa_bf16_to_f32(static_cast<uint16_t>(x4.x >> 16));
                    const float xf2 = dsa_bf16_to_f32(static_cast<uint16_t>(x4.y & 0xFFFFu));
                    const float xf3 = dsa_bf16_to_f32(static_cast<uint16_t>(x4.y >> 16));
                    acc[dm] = dsa_fmaf_rn(wf0, xf0, acc[dm]);
                    acc[dm] = dsa_fmaf_rn(wf1, xf1, acc[dm]);
                    acc[dm] = dsa_fmaf_rn(wf2, xf2, acc[dm]);
                    acc[dm] = dsa_fmaf_rn(wf3, xf3, acc[dm]);
                }
            }
        }

        if (c_stage + 1024 < H) {
            __syncthreads();
        }
    }

    uint16_t out_bf16_vals[R_TOK];
    #pragma unroll
    for (int dm = 0; dm < R_TOK; ++dm) {
        const float sum_dm = sm121_warp_tree_sum_f32(acc[dm]);
        out_bf16_vals[dm] = dsa_f32_to_bf16_rn(sum_dm);
    }

    if (bx > 16) {
        if (out_valid && lane == 0) {
            const int h_idx = out_r - kIndexerHeadDim;
            #pragma unroll
            for (int dm = 0; dm < R_TOK; ++dm) {
                if (dm < m_cnt) {
                    weights_bf16_out[static_cast<size_t>(m0 + dm) * n_heads + h_idx] = out_bf16_vals[dm];
                }
            }
        }
        return;
    }

    // `bx in 1..16` (`16 * 8 = 128` `k` rows): publish BF16 `k` elements to coherent L2 scratch
    // and let the 16th arriving CTA fuse `k_norm(128)` + UE8M0 FP8 `indexer_k_cache` scatter!
    if (lane == 0) {
        #pragma unroll
        for (int dm = 0; dm < R_TOK; ++dm) {
            if (dm < m_cnt) {
                dsa_st_global_coherent_u16(
                    k_scratch + static_cast<size_t>(m0 + dm) * kIndexerHeadDim + out_r,
                    out_bf16_vals[dm]
                );
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        dsa_fence_acq_rel_gpu();
        const uint32_t prior = dsa_atomic_inc_acq_rel_gpu_u32(&arrival_cnt[bg], 15u);
        s_is_last_k_cta[0] = (prior == 15u) ? 1u : 0u;
    }
    __syncthreads();

    if (s_is_last_k_cta[0] == 0u) {
        return;
    }
    dsa_fence_acq_rel_gpu();

    if (warp < m_cnt) {
        const int tok = m0 + warp;
        int64_t slot_idx = -1;
        if (slot_mapping != nullptr && tok < num_slot_tokens) {
            slot_idx = (slot_is_i64 != 0)
                ? static_cast<const int64_t*>(slot_mapping)[tok]
                : static_cast<int64_t>(static_cast<const int32_t*>(slot_mapping)[tok]);
        }
        if (slot_idx < 0 || indexer_k_cache == nullptr || cache_block_size <= 0) {
            return;
        }
        const int64_t block_idx = slot_idx / static_cast<int64_t>(cache_block_size);
        const int64_t block_off = slot_idx % static_cast<int64_t>(cache_block_size);
        if (block_idx < 0 || block_idx >= static_cast<int64_t>(cache_num_blocks)) {
            return;
        }

        const int d0 = lane * 4;
        const uint32_t* ks_u32 = reinterpret_cast<const uint32_t*>(
            k_scratch + static_cast<size_t>(tok) * kIndexerHeadDim + d0
        );
        const uint32_t kw01 = dsa_ld_global_coherent_u32(ks_u32 + 0);
        const uint32_t kw23 = dsa_ld_global_coherent_u32(ks_u32 + 1);

        float kv[4];
        kv[0] = dsa_bf16_to_f32(static_cast<uint16_t>(kw01 & 0xFFFFu));
        kv[1] = dsa_bf16_to_f32(static_cast<uint16_t>(kw01 >> 16));
        kv[2] = dsa_bf16_to_f32(static_cast<uint16_t>(kw23 & 0xFFFFu));
        kv[3] = dsa_bf16_to_f32(static_cast<uint16_t>(kw23 >> 16));

        float lsum = dsa_fadd_rn(dsa_fadd_rn(kv[0], kv[1]), dsa_fadd_rn(kv[2], kv[3]));
        const float mean = dsa_fdiv_rn(sm121_warp_tree_sum_f32(lsum), 128.0f);

        float df0 = dsa_fsub_rn(kv[0], mean);
        float df1 = dsa_fsub_rn(kv[1], mean);
        float df2 = dsa_fsub_rn(kv[2], mean);
        float df3 = dsa_fsub_rn(kv[3], mean);
        float lvar = dsa_fadd_rn(
            dsa_fadd_rn(dsa_fmul_rn(df0, df0), dsa_fmul_rn(df1, df1)),
            dsa_fadd_rn(dsa_fmul_rn(df2, df2), dsa_fmul_rn(df3, df3))
        );
        const float var = dsa_fdiv_rn(sm121_warp_tree_sum_f32(lvar), 128.0f);
        const float rstd = dsa_fdiv_rn(1.0f, dsa_fsqrt_rn(dsa_fadd_rn(var, k_norm_eps)));

        float amax_lane = 0.0f;
        #pragma unroll
        for (int d = 0; d < 4; ++d) {
            const float w_f = dsa_bf16_to_f32(k_norm_w[d0 + d]);
            const float b_f = dsa_bf16_to_f32(k_norm_b[d0 + d]);
            const float df = dsa_fsub_rn(kv[d], mean);
            const float yn = dsa_fadd_rn(dsa_fmul_rn(dsa_fmul_rn(df, rstd), w_f), b_f);
            // Match `_fused_indexer_k_norm_cache_kernel` line 5448 (`normed.to(bf16).to(f32)`):
            const float yn_bf16 = dsa_round_bf16_f32(yn);
            kv[d] = yn_bf16;
            amax_lane = dsa_fmax(amax_lane, dsa_fabs(yn_bf16));
        }

        const float amax = sm121_warp_max_f32(amax_lane);
        float k_scale = 0.0f;
        float quant_scale = 0.0f;
        uint32_t scale_bits = 0u;
        dsa_ue8m0_scale_from_amax(amax, k_amax_floor, k_scale, quant_scale, scale_bits);

        const uint8_t q0 = dsa_f32_to_fp8_e4m3fn_rn_sat(dsa_fmul_rn(kv[0], quant_scale));
        const uint8_t q1 = dsa_f32_to_fp8_e4m3fn_rn_sat(dsa_fmul_rn(kv[1], quant_scale));
        const uint8_t q2 = dsa_f32_to_fp8_e4m3fn_rn_sat(dsa_fmul_rn(kv[2], quant_scale));
        const uint8_t q3 = dsa_f32_to_fp8_e4m3fn_rn_sat(dsa_fmul_rn(kv[3], quant_scale));

        uint8_t* block_base = indexer_k_cache + block_idx * cache_block_stride_bytes;
        uint8_t* fp8_dst = block_base + block_off * kIndexerHeadDim + d0;
        if ((reinterpret_cast<uintptr_t>(fp8_dst) & 3u) == 0u) {
            const uint32_t pack4 = static_cast<uint32_t>(q0)
                | (static_cast<uint32_t>(q1) << 8)
                | (static_cast<uint32_t>(q2) << 16)
                | (static_cast<uint32_t>(q3) << 24);
            *reinterpret_cast<uint32_t*>(fp8_dst) = pack4;
        } else {
            fp8_dst[0] = q0;
            fp8_dst[1] = q1;
            fp8_dst[2] = q2;
            fp8_dst[3] = q3;
        }

        if (lane == 0) {
            const uint32_t sc_word = dsa_encode_k_scale_word(scale_bits, use_mx_scale);
            uint8_t* sc_dst = block_base
                + static_cast<int64_t>(cache_block_size) * kIndexerHeadDim
                + block_off * 4;
            if ((reinterpret_cast<uintptr_t>(sc_dst) & 3u) == 0u) {
                *reinterpret_cast<uint32_t*>(sc_dst) = sc_word;
            } else {
                std::memcpy(sc_dst, &sc_word, sizeof(uint32_t));
            }
        }
    }
}

// AoT SM121 replacement for Triton `mistral_large5_indexer_q_quant_scale` (`1 <= M <= 64`):
// `[M, n_heads, 128] -> [M, n_heads_padded, 128]` FP8 `e4m3fn` + UE8M0 `weights_out` + `-1` `topk` clear.
__global__ __launch_bounds__(256, 4)
void sm121_indexer_q_quant_scale_clear_kernel(
    const uint16_t* q_bf16,
    int64_t q_s0,
    int64_t q_s1,
    const void* weights_in,
    int64_t w_in_s0,
    int weights_is_f32,
    uint8_t* q_fp8_out,
    int64_t q_fp8_s0,
    int64_t q_fp8_s1,
    float* weights_f32_out,
    int64_t w_out_s0,
    int32_t* topk_indices_out,
    int64_t topk_stride,
    int topk_tokens,
    float weights_scale,
    float q_amax_floor,
    int M,
    int n_heads,
    int n_heads_padded
) {
    const int token = static_cast<int>(blockIdx.x);
    if (token >= M) return;

    const int tid = static_cast<int>(threadIdx.x);  // 0..255 (8 warps)
    const int warp = tid >> 5;                      // 0..7
    const int lane = tid & 31;                      // 0..31
    const int d0 = lane * 4;

    // 1. Active Q heads `0 .. n_heads - 1` (1 warp per head -> 0 `__syncthreads()`!):
    for (int head = warp; head < n_heads; head += 8) {
        const uint16_t* q_src = q_bf16
            + static_cast<int64_t>(token) * q_s0
            + static_cast<int64_t>(head) * q_s1
            + d0;
        float qv[4];
        float amax_lane = 0.0f;
        #pragma unroll
        for (int d = 0; d < 4; ++d) {
            const float v = dsa_bf16_to_f32(q_src[d]);
            qv[d] = v;
            amax_lane = dsa_fmax(amax_lane, dsa_fabs(v));
        }
        const float amax = sm121_warp_max_f32(amax_lane);
        float q_scale = 0.0f;
        float quant_scale = 0.0f;
        uint32_t q_scale_bits = 0u;
        dsa_ue8m0_scale_from_amax(amax, q_amax_floor, q_scale, quant_scale, q_scale_bits);

        const uint8_t f0 = dsa_f32_to_fp8_e4m3fn_rn_sat(dsa_fmul_rn(qv[0], quant_scale));
        const uint8_t f1 = dsa_f32_to_fp8_e4m3fn_rn_sat(dsa_fmul_rn(qv[1], quant_scale));
        const uint8_t f2 = dsa_f32_to_fp8_e4m3fn_rn_sat(dsa_fmul_rn(qv[2], quant_scale));
        const uint8_t f3 = dsa_f32_to_fp8_e4m3fn_rn_sat(dsa_fmul_rn(qv[3], quant_scale));

        uint8_t* q_dst = q_fp8_out
            + static_cast<int64_t>(token) * q_fp8_s0
            + static_cast<int64_t>(head) * q_fp8_s1
            + d0;
        if ((reinterpret_cast<uintptr_t>(q_dst) & 3u) == 0u) {
            *reinterpret_cast<uint32_t*>(q_dst) = static_cast<uint32_t>(f0)
                | (static_cast<uint32_t>(f1) << 8)
                | (static_cast<uint32_t>(f2) << 16)
                | (static_cast<uint32_t>(f3) << 24);
        } else {
            q_dst[0] = f0;
            q_dst[1] = f1;
            q_dst[2] = f2;
            q_dst[3] = f3;
        }

        if (lane == 0) {
            const float w_in = (weights_is_f32 != 0)
                ? static_cast<const float*>(weights_in)[static_cast<int64_t>(token) * w_in_s0 + head]
                : dsa_bf16_to_f32(
                      static_cast<const uint16_t*>(weights_in)[static_cast<int64_t>(token) * w_in_s0 + head]
                  );
            weights_f32_out[static_cast<int64_t>(token) * w_out_s0 + head] =
                dsa_fmul_rn(dsa_fmul_rn(w_in, q_scale), weights_scale);
        }
    }

    // 2. Zero-pad `[n_heads .. n_heads_padded - 1]` (e.g. `8 -> 32` for DeepGEMM MQA-logits layout):
    const int pad_heads = n_heads_padded - n_heads;
    if (pad_heads > 0) {
        uint8_t* pad_base = q_fp8_out
            + static_cast<int64_t>(token) * q_fp8_s0
            + static_cast<int64_t>(n_heads) * q_fp8_s1;
        if (q_fp8_s1 == kIndexerHeadDim && ((reinterpret_cast<uintptr_t>(pad_base) & 15u) == 0u)) {
            const Pack16 z16 = {{0u, 0u, 0u, 0u}};
            const int n_packs = pad_heads * (kIndexerHeadDim / 16);
            for (int p = tid; p < n_packs; p += 256) {
                reinterpret_cast<Pack16*>(pad_base)[p] = z16;
            }
        } else {
            const int n_bytes = pad_heads * kIndexerHeadDim;
            for (int idx = tid; idx < n_bytes; idx += 256) {
                const int ph = n_heads + (idx >> 7);
                const int pd = idx & 127;
                q_fp8_out[static_cast<int64_t>(token) * q_fp8_s0 + static_cast<int64_t>(ph) * q_fp8_s1 + pd] = 0u;
            }
        }
        for (int ph = n_heads + tid; ph < n_heads_padded; ph += 256) {
            weights_f32_out[static_cast<int64_t>(token) * w_out_s0 + ph] = 0.0f;
        }
    }

    // 3. Vectorized `-1` fill on `topk_indices_buffer[token, :topk_tokens]`:
    if (topk_indices_out != nullptr && topk_tokens > 0) {
        int32_t* row_topk = topk_indices_out + static_cast<int64_t>(token) * topk_stride;
        if (((reinterpret_cast<uintptr_t>(row_topk) & 15u) == 0u) && ((topk_tokens & 3) == 0)) {
            const Pack16 neg1 = {{0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu}};
            const int n_packs = topk_tokens >> 2;
            for (int p = tid; p < n_packs; p += 256) {
                reinterpret_cast<Pack16*>(row_topk)[p] = neg1;
            }
        } else {
            for (int i = tid; i < topk_tokens; i += 256) {
                row_topk[i] = -1;
            }
        }
    }
}

#endif  // __CUDACC__

#if !defined(__CUDACC__) || defined(SM121_CLANG_HOST_SIM)
// Bit-identical C++17 host execution for offline M3 `0-ULP` unit testing

static inline float host_warp_tree_sum32_f32(const float (&vals)[32]) {
    float v[32];
    for (int l = 0; l < 32; ++l) v[l] = vals[l];
    for (int off = 16; off > 0; off >>= 1) {
        for (int l = 0; l < off; ++l) {
            v[l] = dsa_fadd_rn(v[l], v[l + off]);
        }
    }
    return v[0];
}

static void host_indexer_prologue(
    const uint16_t* hidden_states,
    int64_t stride_h_row,
    const uint16_t* q_norm_w,
    const uint16_t* q_norm_b,
    float q_norm_eps,
    const uint16_t* wk_weight_bf16,
    const uint16_t* k_norm_w,
    const uint16_t* k_norm_b,
    float k_norm_eps,
    float k_amax_floor,
    uint16_t* q_in_bf16_out,
    uint16_t* weights_bf16_out,
    uint8_t* indexer_k_cache,
    int cache_num_blocks,
    int cache_block_size,
    int64_t cache_block_stride_bytes,
    int use_mx_scale,
    const void* slot_mapping,
    int num_slot_tokens,
    int slot_is_i64,
    int M,
    int H,
    int n_heads
) {
    const float inv_h = static_cast<float>(H);

    // 1. Exact 256-thread (`8`-warp x `32`-lane) `q_input_norm` tree per token:
    for (int tok = 0; tok < M; ++tok) {
        const uint16_t* row_in = hidden_states + static_cast<int64_t>(tok) * stride_h_row;
        uint16_t* row_out = q_in_bf16_out + static_cast<int64_t>(tok) * H;

        float s_wsum[8]{};
        for (int warp = 0; warp < 8; ++warp) {
            float lane_sums[32]{};
            for (int lane = 0; lane < 32; ++lane) {
                const int tid = warp * 32 + lane;
                float t_sum = 0.0f;
                for (int it = 0; it < 4; ++it) {
                    const int col = (it * kIndexerPrologueThreads + tid) * 8;
                    if (col < H) {
                        for (int d = 0; d < 8; ++d) {
                            t_sum = dsa_fadd_rn(t_sum, dsa_bf16_to_f32(row_in[col + d]));
                        }
                    }
                }
                lane_sums[lane] = t_sum;
            }
            s_wsum[warp] = host_warp_tree_sum32_f32(lane_sums);
        }
        const float tot_sum = dsa_fadd_rn(
            dsa_fadd_rn(dsa_fadd_rn(s_wsum[0], s_wsum[4]), dsa_fadd_rn(s_wsum[2], s_wsum[6])),
            dsa_fadd_rn(dsa_fadd_rn(s_wsum[1], s_wsum[5]), dsa_fadd_rn(s_wsum[3], s_wsum[7]))
        );
        const float mean = dsa_fdiv_rn(tot_sum, inv_h);

        float s_wvar[8]{};
        for (int warp = 0; warp < 8; ++warp) {
            float lane_vars[32]{};
            for (int lane = 0; lane < 32; ++lane) {
                const int tid = warp * 32 + lane;
                float t_var = 0.0f;
                for (int it = 0; it < 4; ++it) {
                    const int col = (it * kIndexerPrologueThreads + tid) * 8;
                    if (col < H) {
                        for (int d = 0; d < 8; ++d) {
                            const float df = dsa_fsub_rn(dsa_bf16_to_f32(row_in[col + d]), mean);
                            t_var = dsa_fadd_rn(t_var, dsa_fmul_rn(df, df));
                        }
                    }
                }
                lane_vars[lane] = t_var;
            }
            s_wvar[warp] = host_warp_tree_sum32_f32(lane_vars);
        }
        const float tot_var = dsa_fadd_rn(
            dsa_fadd_rn(dsa_fadd_rn(s_wvar[0], s_wvar[4]), dsa_fadd_rn(s_wvar[2], s_wvar[6])),
            dsa_fadd_rn(dsa_fadd_rn(s_wvar[1], s_wvar[5]), dsa_fadd_rn(s_wvar[3], s_wvar[7]))
        );
        const float var = dsa_fdiv_rn(tot_var, inv_h);
        const float rstd = dsa_fdiv_rn(1.0f, dsa_fsqrt_rn(dsa_fadd_rn(var, q_norm_eps)));

        for (int col = 0; col < H; ++col) {
            const float xv = dsa_bf16_to_f32(row_in[col]);
            const float wv = dsa_bf16_to_f32(q_norm_w[col]);
            const float bv = dsa_bf16_to_f32(q_norm_b[col]);
            const float yv = dsa_fadd_rn(dsa_fmul_rn(dsa_fmul_rn(dsa_fsub_rn(xv, mean), rstd), wv), bv);
            row_out[col] = dsa_f32_to_bf16_rn(yv);
        }

        // 2. Exact 1-warp-per-row (`32`-lane) `wk_weights_proj` (`128 + n_heads` rows):
        uint16_t k_bf16[kIndexerHeadDim]{};
        const int total_out = kIndexerHeadDim + n_heads;
        const int num_chunks = H >> 7;
        for (int out_r = 0; out_r < total_out; ++out_r) {
            const uint16_t* w_row = wk_weight_bf16 + static_cast<size_t>(out_r) * H;
            float lane_acc[32]{};
            for (int kc = 0; kc < num_chunks; ++kc) {
                for (int lane = 0; lane < 32; ++lane) {
                    const int c0 = kc * 128 + lane * 4;
                    float a = lane_acc[lane];
                    for (int d = 0; d < 4; ++d) {
                        a = dsa_fmaf_rn(
                            dsa_bf16_to_f32(w_row[c0 + d]),
                            dsa_bf16_to_f32(row_in[c0 + d]),
                            a
                        );
                    }
                    lane_acc[lane] = a;
                }
            }
            const uint16_t y_bf16 = dsa_f32_to_bf16_rn(host_warp_tree_sum32_f32(lane_acc));
            if (out_r < kIndexerHeadDim) {
                k_bf16[out_r] = y_bf16;
            } else {
                weights_bf16_out[static_cast<size_t>(tok) * n_heads + (out_r - kIndexerHeadDim)] = y_bf16;
            }
        }

        // 3. Exact 1-warp (`32` lanes x `4` elems) `k_norm` + UE8M0 FP8 `indexer_k_cache` scatter:
        int64_t slot_idx = -1;
        if (slot_mapping != nullptr && tok < num_slot_tokens) {
            slot_idx = (slot_is_i64 != 0)
                ? static_cast<const int64_t*>(slot_mapping)[tok]
                : static_cast<int64_t>(static_cast<const int32_t*>(slot_mapping)[tok]);
        }
        if (slot_idx >= 0 && indexer_k_cache != nullptr && cache_block_size > 0) {
            const int64_t block_idx = slot_idx / static_cast<int64_t>(cache_block_size);
            const int64_t block_off = slot_idx % static_cast<int64_t>(cache_block_size);
            if (block_idx >= 0 && block_idx < static_cast<int64_t>(cache_num_blocks)) {
                float kf[kIndexerHeadDim];
                for (int d = 0; d < kIndexerHeadDim; ++d) {
                    kf[d] = dsa_bf16_to_f32(k_bf16[d]);
                }

                float k_lsum[32]{};
                for (int lane = 0; lane < 32; ++lane) {
                    const int d0 = lane * 4;
                    k_lsum[lane] = dsa_fadd_rn(
                        dsa_fadd_rn(kf[d0 + 0], kf[d0 + 1]),
                        dsa_fadd_rn(kf[d0 + 2], kf[d0 + 3])
                    );
                }
                const float k_mean = dsa_fdiv_rn(host_warp_tree_sum32_f32(k_lsum), 128.0f);

                float k_lvar[32]{};
                for (int lane = 0; lane < 32; ++lane) {
                    const int d0 = lane * 4;
                    const float df0 = dsa_fsub_rn(kf[d0 + 0], k_mean);
                    const float df1 = dsa_fsub_rn(kf[d0 + 1], k_mean);
                    const float df2 = dsa_fsub_rn(kf[d0 + 2], k_mean);
                    const float df3 = dsa_fsub_rn(kf[d0 + 3], k_mean);
                    k_lvar[lane] = dsa_fadd_rn(
                        dsa_fadd_rn(dsa_fmul_rn(df0, df0), dsa_fmul_rn(df1, df1)),
                        dsa_fadd_rn(dsa_fmul_rn(df2, df2), dsa_fmul_rn(df3, df3))
                    );
                }
                const float k_var = dsa_fdiv_rn(host_warp_tree_sum32_f32(k_lvar), 128.0f);
                const float k_rstd = dsa_fdiv_rn(1.0f, dsa_fsqrt_rn(dsa_fadd_rn(k_var, k_norm_eps)));

                float amax = 0.0f;
                for (int d = 0; d < kIndexerHeadDim; ++d) {
                    const float yn = dsa_fadd_rn(
                        dsa_fmul_rn(dsa_fmul_rn(dsa_fsub_rn(kf[d], k_mean), k_rstd), dsa_bf16_to_f32(k_norm_w[d])),
                        dsa_bf16_to_f32(k_norm_b[d])
                    );
                    const float yn_bf16 = dsa_round_bf16_f32(yn);
                    kf[d] = yn_bf16;
                    amax = dsa_fmax(amax, dsa_fabs(yn_bf16));
                }

                float k_scale = 0.0f;
                float quant_scale = 0.0f;
                uint32_t scale_bits = 0u;
                dsa_ue8m0_scale_from_amax(amax, k_amax_floor, k_scale, quant_scale, scale_bits);

                uint8_t* block_base = indexer_k_cache + block_idx * cache_block_stride_bytes;
                uint8_t* fp8_dst = block_base + block_off * kIndexerHeadDim;
                for (int d = 0; d < kIndexerHeadDim; ++d) {
                    fp8_dst[d] = dsa_f32_to_fp8_e4m3fn_rn_sat(dsa_fmul_rn(kf[d], quant_scale));
                }
                const uint32_t sc_word = dsa_encode_k_scale_word(scale_bits, use_mx_scale);
                uint8_t* sc_dst = block_base
                    + static_cast<int64_t>(cache_block_size) * kIndexerHeadDim
                    + block_off * 4;
                std::memcpy(sc_dst, &sc_word, sizeof(uint32_t));
            }
        }
    }
}

static void host_indexer_q_quant_scale_clear(
    const uint16_t* q_bf16,
    int64_t q_s0,
    int64_t q_s1,
    const void* weights_in,
    int64_t w_in_s0,
    int weights_is_f32,
    uint8_t* q_fp8_out,
    int64_t q_fp8_s0,
    int64_t q_fp8_s1,
    float* weights_f32_out,
    int64_t w_out_s0,
    int32_t* topk_indices_out,
    int64_t topk_stride,
    int topk_tokens,
    float weights_scale,
    float q_amax_floor,
    int M,
    int n_heads,
    int n_heads_padded
) {
    for (int token = 0; token < M; ++token) {
        for (int head = 0; head < n_heads; ++head) {
            const uint16_t* q_src = q_bf16
                + static_cast<int64_t>(token) * q_s0
                + static_cast<int64_t>(head) * q_s1;
            float qv[kIndexerHeadDim];
            float amax = 0.0f;
            for (int d = 0; d < kIndexerHeadDim; ++d) {
                qv[d] = dsa_bf16_to_f32(q_src[d]);
                amax = dsa_fmax(amax, dsa_fabs(qv[d]));
            }
            float q_scale = 0.0f;
            float quant_scale = 0.0f;
            uint32_t q_scale_bits = 0u;
            dsa_ue8m0_scale_from_amax(amax, q_amax_floor, q_scale, quant_scale, q_scale_bits);

            uint8_t* q_dst = q_fp8_out
                + static_cast<int64_t>(token) * q_fp8_s0
                + static_cast<int64_t>(head) * q_fp8_s1;
            for (int d = 0; d < kIndexerHeadDim; ++d) {
                q_dst[d] = dsa_f32_to_fp8_e4m3fn_rn_sat(dsa_fmul_rn(qv[d], quant_scale));
            }

            const float w_in = (weights_is_f32 != 0)
                ? static_cast<const float*>(weights_in)[static_cast<int64_t>(token) * w_in_s0 + head]
                : dsa_bf16_to_f32(
                      static_cast<const uint16_t*>(weights_in)[static_cast<int64_t>(token) * w_in_s0 + head]
                  );
            weights_f32_out[static_cast<int64_t>(token) * w_out_s0 + head] =
                dsa_fmul_rn(dsa_fmul_rn(w_in, q_scale), weights_scale);
        }

        for (int ph = n_heads; ph < n_heads_padded; ++ph) {
            uint8_t* q_dst = q_fp8_out
                + static_cast<int64_t>(token) * q_fp8_s0
                + static_cast<int64_t>(ph) * q_fp8_s1;
            std::memset(q_dst, 0, kIndexerHeadDim);
            weights_f32_out[static_cast<int64_t>(token) * w_out_s0 + ph] = 0.0f;
        }

        if (topk_indices_out != nullptr && topk_tokens > 0) {
            int32_t* row_topk = topk_indices_out + static_cast<int64_t>(token) * topk_stride;
            for (int i = 0; i < topk_tokens; ++i) {
                row_topk[i] = -1;
            }
        }
    }
}

struct alignas(16) HostAlignedMqaSmem {
    MqaDynamicSmem sm;
};

static void host_mqa_load_q_block(
    const uint16_t* q_bf16,
    int64_t stride_q_token,
    int64_t stride_q_head,
    int row,
    int h0,
    int h_q,
    MqaDynamicSmem* sm
) {
    for (int h = 0; h < kMqaBlockH; ++h) {
        for (int d = 0; d < kMqaHeadDim; ++d) {
            float qv = 0.0f;
            if (h0 + h < h_q) {
                qv = dsa_bf16_to_f32(
                    q_bf16[
                        static_cast<int64_t>(row) * stride_q_token
                        + static_cast<int64_t>(h0 + h) * stride_q_head
                        + d
                    ]
                );
            }
            sm->q[h][d] = qv;
        }
    }
}

static void host_mqa_resolve_chunk_indices(
    const int32_t* row_indices,
    int eff_topk,
    int64_t s_kv,
    int32_t req_id,
    const int32_t* block_table,
    int64_t bt_stride0,
    int32_t page_size,
    int64_t block_stride_rows,
    int chunk_start,
    MqaDynamicSmem* sm,
    int meta_slot
) {
    uint32_t vmask0 = 0u;
    uint32_t vmask1 = 0u;
    for (int tx = 0; tx < kMqaBlockI; ++tx) {
        const int pos = chunk_start + tx;
        int32_t idx = -1;
        uint8_t valid = 0u;
        if (pos < eff_topk) {
            mqa_resolve_single_key(
                row_indices[pos],
                req_id,
                block_table,
                bt_stride0,
                page_size,
                block_stride_rows,
                s_kv,
                idx,
                valid
            );
        }
        sm->chunk_indices[meta_slot][tx] = idx;
        sm->valid_flags[meta_slot][tx] = valid;
        if (valid != 0u) {
            if (tx < 32) {
                vmask0 |= (1u << tx);
            } else {
                vmask1 |= (1u << (tx - 32));
            }
        }
    }
    sm->valid_mask[meta_slot][0] = vmask0;
    sm->valid_mask[meta_slot][1] = vmask1;
}

static void host_mqa_stage_fp8_chunk_simt(
    const uint8_t* kv_u8,
    int64_t stride_kv_bytes,
    MqaDynamicSmem* sm,
    int meta_slot,
    int buf_slot
) {
    uint8_t* dst_base = sm->kv_buf[buf_slot];
    for (int i = 0; i < kMqaBlockI; ++i) {
        uint8_t* dst_row = dst_base + i * kMqaFp8SmemStride;
        if (sm->valid_flags[meta_slot][i] != 0u) {
            const int32_t idx = sm->chunk_indices[meta_slot][i];
            std::memcpy(
                dst_row,
                kv_u8 + static_cast<int64_t>(idx) * stride_kv_bytes,
                kMqaFp8RowBytes
            );
        } else {
            std::memset(dst_row, 0, kMqaFp8RowBytes);
        }
    }
}

static void host_mqa_stage_bf16_half_simt(
    const uint8_t* kv_u8,
    int64_t stride_kv_bytes,
    int part,
    MqaDynamicSmem* sm,
    int meta_slot,
    int buf_slot
) {
    uint8_t* dst_base = sm->kv_buf[buf_slot];
    const int64_t part_off = static_cast<int64_t>(part) * kMqaBf16HalfBytes;
    for (int i = 0; i < kMqaBlockI; ++i) {
        uint8_t* dst_row = dst_base + i * kMqaBf16SmemStride;
        if (sm->valid_flags[meta_slot][i] != 0u) {
            const int32_t idx = sm->chunk_indices[meta_slot][i];
            std::memcpy(
                dst_row,
                kv_u8 + static_cast<int64_t>(idx) * stride_kv_bytes + part_off,
                kMqaBf16HalfBytes
            );
        } else {
            std::memset(dst_row, 0, kMqaBf16HalfBytes);
        }
    }
}

// Host simulation of Warp 8 (`tid in [256, 287]`) TMA IO Producer issuing 1 chunk into `buf`:
static void host_mqa_tma_producer_step(
    const uint8_t* kv_u8,
    int64_t stride_kv_bytes,
    int64_t s_kv,
    const int32_t* row_indices,
    int eff_topk,
    int32_t req_id,
    const int32_t* block_table,
    int64_t bt_stride0,
    int32_t page_size,
    int64_t block_stride_rows,
    int c_begin,
    int step,
    MqaDynamicSmem* sm
) {
    const int buf = step & 1;
    if (step >= 2) {
        const uint32_t empty_parity = static_cast<uint32_t>(((step - 2) >> 1) & 1);
        spark_nemochonk_tma::mbarrier_wait_parity(&sm->mbar_empty[buf], empty_parity);
    }

    const int chunk_start = (c_begin + step) * kMqaBlockI;
    int32_t phys0[32];
    int32_t phys1[32];
    uint8_t val0[32];
    uint8_t val1[32];
    uint32_t vmask0 = 0u;
    uint32_t vmask1 = 0u;

    for (int io_lane = 0; io_lane < 32; ++io_lane) {
        const int pos0 = chunk_start + io_lane;
        const int pos1 = chunk_start + 32 + io_lane;
        phys0[io_lane] = -1;
        val0[io_lane] = 0u;
        if (pos0 < eff_topk) {
            mqa_resolve_single_key(
                row_indices[pos0], req_id, block_table, bt_stride0,
                page_size, block_stride_rows, s_kv, phys0[io_lane], val0[io_lane]
            );
        }
        phys1[io_lane] = -1;
        val1[io_lane] = 0u;
        if (pos1 < eff_topk) {
            mqa_resolve_single_key(
                row_indices[pos1], req_id, block_table, bt_stride0,
                page_size, block_stride_rows, s_kv, phys1[io_lane], val1[io_lane]
            );
        }
        if (val0[io_lane] != 0u) vmask0 |= (1u << io_lane);
        if (val1[io_lane] != 0u) vmask1 |= (1u << io_lane);
    }

    const uint32_t n_valid = static_cast<uint32_t>(
        __builtin_popcount(vmask0) + __builtin_popcount(vmask1)
    );
    spark_nemochonk_tma::mbarrier_expect_tx_only(
        &sm->mbar_full[buf],
        n_valid * static_cast<uint32_t>(kMqaFp8RowBytes)
    );

    uint8_t* dst_base = sm->kv_buf[buf];
    for (int io_lane = 0; io_lane < 32; ++io_lane) {
        if (val0[io_lane] != 0u) {
            spark_nemochonk_tma::cp_async_bulk_g2s(
                dst_base + io_lane * kMqaFp8SmemStride,
                kv_u8 + static_cast<int64_t>(phys0[io_lane]) * stride_kv_bytes,
                static_cast<uint32_t>(kMqaFp8RowBytes),
                &sm->mbar_full[buf]
            );
        }
        if (val1[io_lane] != 0u) {
            spark_nemochonk_tma::cp_async_bulk_g2s(
                dst_base + (32 + io_lane) * kMqaFp8SmemStride,
                kv_u8 + static_cast<int64_t>(phys1[io_lane]) * stride_kv_bytes,
                static_cast<uint32_t>(kMqaFp8RowBytes),
                &sm->mbar_full[buf]
            );
        }
        sm->valid_flags[buf][io_lane] = val0[io_lane];
        sm->valid_flags[buf][32 + io_lane] = val1[io_lane];
    }
    sm->valid_mask[buf][0] = vmask0;
    sm->valid_mask[buf][1] = vmask1;

    spark_nemochonk_tma::tma_fence_acq_rel_cta();
    spark_nemochonk_tma::mbarrier_arrive_u64(&sm->mbar_full[buf]);
}

template <bool IS_FP8>
static void host_mqa_chunk_qk_softmax_8warps(
    MqaDynamicSmem* sm,
    int meta_slot,
    int k_buf_slot,
    int h0,
    int h_q,
    float sm_scale_log2,
    float (&m_g)[8][2],
    float (&l_g)[8][2]
) {
    const uint8_t* k_base = sm->kv_buf[k_buf_slot];
    const float ninf = dsa_neg_inf();

    for (int warp = 0; warp < 8; ++warp) {
        float lane_scores[32][2][2];
        float lane_sv0[32][2];
        float lane_sv1[32][2];

        for (int lane = 0; lane < 32; ++lane) {
            lane_scores[lane][0][0] = ninf;
            lane_scores[lane][0][1] = ninf;
            lane_scores[lane][1][0] = ninf;
            lane_scores[lane][1][1] = ninf;
            lane_sv0[lane][0] = 1.0f;
            lane_sv0[lane][1] = 1.0f;
            lane_sv1[lane][0] = 1.0f;
            lane_sv1[lane][1] = 1.0f;

            for (int sub_i = 0; sub_i < 2; ++sub_i) {
                const int key_i = lane + sub_i * 32;
                if (sm->valid_flags[meta_slot][key_i] == 0u) continue;

                float dot0[2] = {0.0f, 0.0f};
                float dot1[2] = {0.0f, 0.0f};

                if constexpr (IS_FP8) {
                    const uint8_t* row_ptr = k_base + key_i * kMqaFp8SmemStride;
                    float sk0 = 0.0f, sk1 = 0.0f;
                    std::memcpy(&sk0, row_ptr + 512, sizeof(float));
                    std::memcpy(&sk1, row_ptr + 516, sizeof(float));
                    std::memcpy(&lane_sv0[lane][sub_i], row_ptr + 520, sizeof(float));
                    std::memcpy(&lane_sv1[lane][sub_i], row_ptr + 524, sizeof(float));

                    for (int c16 = 0; c16 < 8; ++c16) {
                        Pack16 pk0, pk1;
                        std::memcpy(&pk0, row_ptr + c16 * 16, sizeof(Pack16));
                        std::memcpy(&pk1, row_ptr + 128 + c16 * 16, sizeof(Pack16));
                        const int d0 = c16 * 16;
                        for (int q4 = 0; q4 < 4; ++q4) {
                            float kf0[4], kf1[4];
                            dsa_fp8x4_e4m3fn_to_f32x4(pk0.w[q4], kf0[0], kf0[1], kf0[2], kf0[3]);
                            dsa_fp8x4_e4m3fn_to_f32x4(pk1.w[q4], kf1[0], kf1[1], kf1[2], kf1[3]);
                            const int du = d0 + q4 * 4;
                            for (int b4 = 0; b4 < 4; ++b4) {
                                dot0[0] = dsa_fmaf_rn(sm->q[warp * 2 + 0][du + b4], kf0[b4], dot0[0]);
                                dot0[1] = dsa_fmaf_rn(sm->q[warp * 2 + 1][du + b4], kf0[b4], dot0[1]);
                                dot1[0] = dsa_fmaf_rn(sm->q[warp * 2 + 0][128 + du + b4], kf1[b4], dot1[0]);
                                dot1[1] = dsa_fmaf_rn(sm->q[warp * 2 + 1][128 + du + b4], kf1[b4], dot1[1]);
                            }
                        }
                    }
                    for (int sub_h = 0; sub_h < 2; ++sub_h) {
                        const int hg = h0 + warp * 2 + sub_h;
                        if (hg < h_q) {
                            const float qk_unscaled = dsa_fmaf_rn(
                                dot0[sub_h], sk0, dsa_fmul_rn(dot1[sub_h], sk1)
                            );
                            lane_scores[lane][sub_h][sub_i] = dsa_fmul_rn(qk_unscaled, sm_scale_log2);
                        }
                    }
                } else {
                    const uint8_t* row_ptr = k_base + key_i * kMqaBf16SmemStride;
                    for (int c8 = 0; c8 < 16; ++c8) {
                        Pack16 pk0, pk1;
                        std::memcpy(&pk0, row_ptr + c8 * 16, sizeof(Pack16));
                        std::memcpy(&pk1, row_ptr + 256 + c8 * 16, sizeof(Pack16));
                        const int d0 = c8 * 8;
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
                    for (int sub_h = 0; sub_h < 2; ++sub_h) {
                        const int hg = h0 + warp * 2 + sub_h;
                        if (hg < h_q) {
                            const float qk_unscaled = dsa_fadd_rn(dot0[sub_h], dot1[sub_h]);
                            lane_scores[lane][sub_h][sub_i] = dsa_fmul_rn(qk_unscaled, sm_scale_log2);
                        }
                    }
                }
            }
        }

        for (int sub_h = 0; sub_h < 2; ++sub_h) {
            const int h_local = warp * 2 + sub_h;
            float tile_max = ninf;
            for (int lane = 0; lane < 32; ++lane) {
                const float pm = dsa_fmax(
                    lane_scores[lane][sub_h][0],
                    lane_scores[lane][sub_h][1]
                );
                tile_max = dsa_fmax(tile_max, pm);
            }
            const float m_prev = m_g[warp][sub_h];
            const float m_new = dsa_fmax(m_prev, tile_max);
            const float alpha = (m_prev == ninf) ? 0.0f : dsa_exp2f(dsa_fsub_rn(m_prev, m_new));

            float pair_sums[32];
            for (int lane = 0; lane < 32; ++lane) {
                const float s0 = lane_scores[lane][sub_h][0];
                const float s1 = lane_scores[lane][sub_h][1];
                const float p0 = (s0 == ninf) ? 0.0f : dsa_exp2f(dsa_fsub_rn(s0, m_new));
                const float p1 = (s1 == ninf) ? 0.0f : dsa_exp2f(dsa_fsub_rn(s1, m_new));
                pair_sums[lane] = dsa_fadd_rn(p0, p1);
                if constexpr (IS_FP8) {
                    sm->p[0][h_local][lane]      = dsa_round_bf16_f32(dsa_fmul_rn(p0, lane_sv0[lane][0]));
                    sm->p[0][h_local][lane + 32] = dsa_round_bf16_f32(dsa_fmul_rn(p1, lane_sv0[lane][1]));
                    sm->p[1][h_local][lane]      = dsa_round_bf16_f32(dsa_fmul_rn(p0, lane_sv1[lane][0]));
                    sm->p[1][h_local][lane + 32] = dsa_round_bf16_f32(dsa_fmul_rn(p1, lane_sv1[lane][1]));
                } else {
                    const float pb0 = dsa_round_bf16_f32(p0);
                    const float pb1 = dsa_round_bf16_f32(p1);
                    sm->p[0][h_local][lane]      = pb0;
                    sm->p[0][h_local][lane + 32] = pb1;
                    sm->p[1][h_local][lane]      = pb0;
                    sm->p[1][h_local][lane + 32] = pb1;
                }
            }
            const float row_sum = host_warp_tree_sum32_f32(pair_sums);
            l_g[warp][sub_h] = dsa_fmaf_rn(l_g[warp][sub_h], alpha, row_sum);
            m_g[warp][sub_h] = m_new;
            sm->alpha[h_local] = alpha;
        }
    }
}

template <bool IS_FP8>
static void host_mqa_chunk_pv_accum_8warps(
    const MqaDynamicSmem* sm,
    int meta_slot,
    int v_buf_slot,
    float (&O_g)[8][2][32][8]
) {
    const uint8_t* v_base = sm->kv_buf[v_buf_slot];
    for (int warp = 0; warp < 8; ++warp) {
        const int h0_local = warp * 2 + 0;
        const int h1_local = warp * 2 + 1;
        const float a0 = sm->alpha[h0_local];
        const float a1 = sm->alpha[h1_local];

        for (int lane = 0; lane < 32; ++lane) {
            const int half = lane >> 4;
            const int d0 = lane * 8;
            for (int v = 0; v < 8; ++v) {
                O_g[warp][0][lane][v] = dsa_fmul_rn(O_g[warp][0][lane][v], a0);
                O_g[warp][1][lane][v] = dsa_fmul_rn(O_g[warp][1][lane][v], a1);
            }

            for (int i = 0; i < kMqaBlockI; ++i) {
                if (sm->valid_flags[meta_slot][i] == 0u) continue;
                const float p0 = sm->p[half][h0_local][i];
                const float p1 = sm->p[half][h1_local][i];

                float vf[8];
                if constexpr (IS_FP8) {
                    const uint8_t* row_v = v_base + i * kMqaFp8SmemStride + 256 + d0;
                    uint32_t rw0 = 0u, rw1 = 0u;
                    std::memcpy(&rw0, row_v + 0, sizeof(uint32_t));
                    std::memcpy(&rw1, row_v + 4, sizeof(uint32_t));
                    dsa_fp8x4_e4m3fn_to_f32x4(rw0, vf[0], vf[1], vf[2], vf[3]);
                    dsa_fp8x4_e4m3fn_to_f32x4(rw1, vf[4], vf[5], vf[6], vf[7]);
                } else {
                    const uint8_t* row_v = v_base + i * kMqaBf16SmemStride + d0 * 2;
                    Pack16 pv16;
                    std::memcpy(&pv16, row_v, sizeof(Pack16));
                    for (int v = 0; v < 8; ++v) {
                        const uint16_t bv_u = static_cast<uint16_t>(
                            (pv16.w[v >> 1] >> ((v & 1) * 16)) & 0xFFFFu
                        );
                        vf[v] = dsa_bf16_to_f32(bv_u);
                    }
                }
                for (int v = 0; v < 8; ++v) {
                    O_g[warp][0][lane][v] = dsa_fmaf_rn(p0, vf[v], O_g[warp][0][lane][v]);
                    O_g[warp][1][lane][v] = dsa_fmaf_rn(p1, vf[v], O_g[warp][1][lane][v]);
                }
            }
        }
    }
}

static void host_run_mqa_segment_range(
    const uint16_t* q_bf16,
    int64_t stride_q_token,
    int64_t stride_q_head,
    const uint8_t* kv_u8,
    int64_t stride_kv_bytes,
    int64_t s_kv,
    const int32_t* row_indices,
    int eff_topk,
    int32_t req_id,
    const int32_t* block_table,
    int64_t bt_stride0,
    int32_t page_size,
    int64_t block_stride_rows,
    int row,
    int h0,
    int h_q,
    int c_begin,
    int n_chunks,
    float sm_scale_log2,
    bool is_fp8,
    bool use_tma,
    bool fold_segments,
    MqaDynamicSmem* sm,
    float (&out_M)[8][2],
    float (&out_L)[8][2],
    float (&out_O)[8][2][32][8]
) {
    for (int w = 0; w < 8; ++w) {
        for (int sh = 0; sh < 2; ++sh) {
            out_M[w][sh] = dsa_neg_inf();
            out_L[w][sh] = 0.0f;
            for (int l = 0; l < 32; ++l) {
                for (int v = 0; v < 8; ++v) {
                    out_O[w][sh][l][v] = 0.0f;
                }
            }
        }
    }
    if (n_chunks <= 0) return;

    host_mqa_load_q_block(q_bf16, stride_q_token, stride_q_head, row, h0, h_q, sm);

    float m_g[8][2];
    float l_g[8][2];
    float O_g[8][2][32][8];
    auto reset_seg = [&]() {
        for (int w = 0; w < 8; ++w) {
            for (int sh = 0; sh < 2; ++sh) {
                m_g[w][sh] = dsa_neg_inf();
                l_g[w][sh] = 0.0f;
                for (int l = 0; l < 32; ++l) {
                    for (int v = 0; v < 8; ++v) {
                        O_g[w][sh][l][v] = 0.0f;
                    }
                }
            }
        }
    };
    reset_seg();

    if (use_tma) {
        // Exact 288-thread (`8 + 1` warps) 2-stage TMA + `mbarrier` state-machine pipeline:
        spark_nemochonk_tma::mbarrier_init_u64(&sm->mbar_full[0], 1u);
        spark_nemochonk_tma::mbarrier_init_u64(&sm->mbar_full[1], 1u);
        spark_nemochonk_tma::mbarrier_init_u64(&sm->mbar_empty[0], 8u);
        spark_nemochonk_tma::mbarrier_init_u64(&sm->mbar_empty[1], 8u);

        // Warp 8 primes double-buffered stages 0 and 1 ahead of Warps 0..7:
        host_mqa_tma_producer_step(
            kv_u8, stride_kv_bytes, s_kv, row_indices, eff_topk,
            req_id, block_table, bt_stride0, page_size, block_stride_rows,
            c_begin, 0, sm
        );
        if (n_chunks > 1) {
            host_mqa_tma_producer_step(
                kv_u8, stride_kv_bytes, s_kv, row_indices, eff_topk,
                req_id, block_table, bt_stride0, page_size, block_stride_rows,
                c_begin, 1, sm
            );
        }

        for (int step = 0; step < n_chunks; ++step) {
            const int buf = step & 1;
            const uint32_t full_parity = static_cast<uint32_t>((step >> 1) & 1);
            if (fold_segments && (step % kMqaSegChunks) == 0) {
                reset_seg();
            }

            spark_nemochonk_tma::mbarrier_wait_parity(&sm->mbar_full[buf], full_parity);
            if ((sm->valid_mask[buf][0] | sm->valid_mask[buf][1]) != 0u) {
                host_mqa_chunk_qk_softmax_8warps<true>(
                    sm, buf, buf, h0, h_q, sm_scale_log2, m_g, l_g
                );
                spark_nemochonk_tma::math_warps_sync_256();
                host_mqa_chunk_pv_accum_8warps<true>(sm, buf, buf, O_g);
            }

            spark_nemochonk_tma::tma_fence_view_async_shared();
            // `lane == 0` of each of the 8 Math Warps arrives on `mbar_empty[buf]`:
            for (int w = 0; w < 8; ++w) {
                spark_nemochonk_tma::mbarrier_arrive_u64(&sm->mbar_empty[buf]);
            }

            // Warp 8 refills `buf` for `step + 2` once `mbar_empty[buf]` parity flips:
            if (step + 2 < n_chunks) {
                host_mqa_tma_producer_step(
                    kv_u8, stride_kv_bytes, s_kv, row_indices, eff_topk,
                    req_id, block_table, bt_stride0, page_size, block_stride_rows,
                    c_begin, step + 2, sm
                );
            }

            if (fold_segments && ((step % kMqaSegChunks) == (kMqaSegChunks - 1) || step == n_chunks - 1)) {
                for (int w = 0; w < 8; ++w) {
                    for (int sh = 0; sh < 2; ++sh) {
                        const float m_prior = out_M[w][sh];
                        const float l_prior = out_L[w][sh];
                        float m_upd = m_prior;
                        float l_upd = l_prior;
                        for (int l = 0; l < 32; ++l) {
                            m_upd = m_prior;
                            l_upd = l_prior;
                            dsa_mqa_fold_segment_8(
                                m_upd, l_upd, out_O[w][sh][l],
                                m_g[w][sh], l_g[w][sh], O_g[w][sh][l]
                            );
                        }
                        out_M[w][sh] = m_upd;
                        out_L[w][sh] = l_upd;
                    }
                }
            }
        }
    } else {
        // 256-thread SIMT `cp.async.cg` v3 baseline:
        for (int step = 0; step < n_chunks; ++step) {
            const int buf = step & 1;
            if (fold_segments && (step % kMqaSegChunks) == 0) {
                reset_seg();
            }
            host_mqa_resolve_chunk_indices(
                row_indices, eff_topk, s_kv, req_id, block_table, bt_stride0,
                page_size, block_stride_rows, (c_begin + step) * kMqaBlockI, sm, buf
            );
            if ((sm->valid_mask[buf][0] | sm->valid_mask[buf][1]) != 0u) {
                if (is_fp8) {
                    host_mqa_stage_fp8_chunk_simt(kv_u8, stride_kv_bytes, sm, buf, buf);
                    host_mqa_chunk_qk_softmax_8warps<true>(
                        sm, buf, buf, h0, h_q, sm_scale_log2, m_g, l_g
                    );
                    host_mqa_chunk_pv_accum_8warps<true>(sm, buf, buf, O_g);
                } else {
                    host_mqa_stage_bf16_half_simt(kv_u8, stride_kv_bytes, 0, sm, buf, 0);
                    host_mqa_chunk_qk_softmax_8warps<false>(
                        sm, buf, 0, h0, h_q, sm_scale_log2, m_g, l_g
                    );
                    host_mqa_stage_bf16_half_simt(kv_u8, stride_kv_bytes, 1, sm, buf, 1);
                    host_mqa_chunk_pv_accum_8warps<false>(sm, buf, 1, O_g);
                }
            }

            if (fold_segments && ((step % kMqaSegChunks) == (kMqaSegChunks - 1) || step == n_chunks - 1)) {
                for (int w = 0; w < 8; ++w) {
                    for (int sh = 0; sh < 2; ++sh) {
                        const float m_prior = out_M[w][sh];
                        const float l_prior = out_L[w][sh];
                        float m_upd = m_prior;
                        float l_upd = l_prior;
                        for (int l = 0; l < 32; ++l) {
                            m_upd = m_prior;
                            l_upd = l_prior;
                            dsa_mqa_fold_segment_8(
                                m_upd, l_upd, out_O[w][sh][l],
                                m_g[w][sh], l_g[w][sh], O_g[w][sh][l]
                            );
                        }
                        out_M[w][sh] = m_upd;
                        out_L[w][sh] = l_upd;
                    }
                }
            }
        }
    }

    if (!fold_segments) {
        for (int w = 0; w < 8; ++w) {
            for (int sh = 0; sh < 2; ++sh) {
                out_M[w][sh] = m_g[w][sh];
                out_L[w][sh] = l_g[w][sh];
                for (int l = 0; l < 32; ++l) {
                    for (int v = 0; v < 8; ++v) {
                        out_O[w][sh][l][v] = O_g[w][sh][l][v];
                    }
                }
            }
        }
    }
}

static void host_sparse_mqa_v3(
    const uint16_t* q_bf16,
    int64_t stride_q_token,
    int64_t stride_q_head,
    const uint8_t* kv_u8,
    int64_t stride_kv_bytes,
    int64_t s_kv,
    const int32_t* indices,
    int64_t stride_indices_token,
    const int32_t* topk_length,
    const int32_t* token_to_req,
    const int32_t* block_table,
    int64_t bt_stride0,
    int32_t page_size,
    int64_t block_stride_rows,
    uint16_t* out_bf16,
    int64_t stride_out_token,
    int64_t stride_out_head,
    float* max_logits_out,
    float* lse_out,
    int64_t stride_lse_token,
    int64_t stride_lse_head,
    void* scratch,
    int s_q,
    int h_q,
    int index_topk,
    int num_head_groups,
    int num_segments,
    float sm_scale_log2,
    bool is_fp8,
    bool use_decode,
    bool use_tma
) {
    std::unique_ptr<HostAlignedMqaSmem> sm_box(new HostAlignedMqaSmem{});
    MqaDynamicSmem* sm = &sm_box->sm;

    if (!use_decode) {
        for (int row = 0; row < s_q; ++row) {
            int eff_topk = index_topk;
            if (topk_length != nullptr) {
                const int tl = topk_length[row];
                if (tl < eff_topk) eff_topk = tl;
            }
            if (eff_topk < 0) eff_topk = 0;
            const int active_chunks = (eff_topk + kMqaBlockI - 1) / kMqaBlockI;
            const int32_t* row_indices = indices + static_cast<int64_t>(row) * stride_indices_token;
            const int32_t req_id = (block_table != nullptr)
                ? ((token_to_req != nullptr) ? token_to_req[row] : static_cast<int32_t>(row))
                : 0;

            for (int hg_idx = 0; hg_idx < num_head_groups; ++hg_idx) {
                const int h0 = hg_idx * kMqaBlockH;
                float M_acc[8][2];
                float L_acc[8][2];
                float O_acc[8][2][32][8];
                host_run_mqa_segment_range(
                    q_bf16, stride_q_token, stride_q_head,
                    kv_u8, stride_kv_bytes, s_kv,
                    row_indices, eff_topk, req_id,
                    block_table, bt_stride0, page_size, block_stride_rows,
                    row, h0, h_q, 0, active_chunks,
                    sm_scale_log2, is_fp8, use_tma, /*fold_segments=*/true,
                    sm, M_acc, L_acc, O_acc
                );

                for (int w = 0; w < 8; ++w) {
                    for (int sh = 0; sh < 2; ++sh) {
                        const int hg = h0 + w * 2 + sh;
                        if (hg >= h_q) continue;
                        for (int lane = 0; lane < 32; ++lane) {
                            uint16_t obf[8];
                            float max_l = dsa_neg_inf();
                            float lse_v = dsa_pos_inf();
                            dsa_mqa_finalize_8(
                                M_acc[w][sh], L_acc[w][sh], O_acc[w][sh][lane],
                                obf, max_l, lse_v
                            );
                            uint16_t* dst_o = out_bf16
                                + static_cast<int64_t>(row) * stride_out_token
                                + static_cast<int64_t>(hg) * stride_out_head
                                + lane * 8;
                            for (int v = 0; v < 8; ++v) dst_o[v] = obf[v];
                            if (lane == 0) {
                                const int64_t loff = static_cast<int64_t>(row) * stride_lse_token
                                    + static_cast<int64_t>(hg) * stride_lse_head;
                                lse_out[loff] = lse_v;
                                max_logits_out[loff] = max_l;
                            }
                        }
                    }
                }
            }
        }
    } else {
        const size_t po_bytes = ((static_cast<size_t>(s_q) * static_cast<size_t>(num_segments)
            * static_cast<size_t>(h_q) * kMqaHeadDim * sizeof(float)) + 255u) & ~size_t(255u);
        float* partial_o = reinterpret_cast<float*>(scratch);
        float* partial_stats = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(scratch) + po_bytes);

        for (int row = 0; row < s_q; ++row) {
            int eff_topk = index_topk;
            if (topk_length != nullptr) {
                const int tl = topk_length[row];
                if (tl < eff_topk) eff_topk = tl;
            }
            if (eff_topk < 0) eff_topk = 0;
            const int32_t* row_indices = indices + static_cast<int64_t>(row) * stride_indices_token;
            const int32_t req_id = (block_table != nullptr)
                ? ((token_to_req != nullptr) ? token_to_req[row] : static_cast<int32_t>(row))
                : 0;

            for (int hg_idx = 0; hg_idx < num_head_groups; ++hg_idx) {
                const int h0 = hg_idx * kMqaBlockH;
                for (int seg = 0; seg < num_segments; ++seg) {
                    const int seg_start = seg * kMqaSegmentKeys;
                    const int seg_chunks = (seg_start < eff_topk)
                        ? (((seg_start + kMqaBlockI) < eff_topk) ? 2 : 1)
                        : 0;
                    float m_seg[8][2];
                    float l_seg[8][2];
                    float O_seg[8][2][32][8];
                    host_run_mqa_segment_range(
                        q_bf16, stride_q_token, stride_q_head,
                        kv_u8, stride_kv_bytes, s_kv,
                        row_indices, eff_topk, req_id,
                        block_table, bt_stride0, page_size, block_stride_rows,
                        row, h0, h_q, seg * kMqaSegChunks, seg_chunks,
                        sm_scale_log2, is_fp8, use_tma, /*fold_segments=*/false,
                        sm, m_seg, l_seg, O_seg
                    );

                    for (int w = 0; w < 8; ++w) {
                        for (int sh = 0; sh < 2; ++sh) {
                            const int hg = h0 + w * 2 + sh;
                            if (hg >= h_q) continue;
                            const int64_t base_idx =
                                (static_cast<int64_t>(row) * num_segments + seg) * h_q + hg;
                            partial_stats[base_idx * 2 + 0] = m_seg[w][sh];
                            partial_stats[base_idx * 2 + 1] = l_seg[w][sh];
                            for (int lane = 0; lane < 32; ++lane) {
                                float* dst_po = partial_o + base_idx * kMqaHeadDim + lane * 8;
                                for (int v = 0; v < 8; ++v) dst_po[v] = O_seg[w][sh][lane][v];
                            }
                        }
                    }
                }

                // Merge segments in deterministic order `0 .. num_segments - 1`:
                for (int w = 0; w < 8; ++w) {
                    for (int sh = 0; sh < 2; ++sh) {
                        const int hg = h0 + w * 2 + sh;
                        if (hg >= h_q) continue;
                        for (int lane = 0; lane < 32; ++lane) {
                            float M_acc = dsa_neg_inf();
                            float L_acc = 0.0f;
                            float O_acc[8] = {};
                            for (int seg = 0; seg < num_segments; ++seg) {
                                const int64_t base_idx =
                                    (static_cast<int64_t>(row) * num_segments + seg) * h_q + hg;
                                const float ms = partial_stats[base_idx * 2 + 0];
                                const float ls = partial_stats[base_idx * 2 + 1];
                                const float* src_po = partial_o + base_idx * kMqaHeadDim + lane * 8;
                                dsa_mqa_fold_segment_8(M_acc, L_acc, O_acc, ms, ls, src_po);
                            }
                            uint16_t obf[8];
                            float max_l = dsa_neg_inf();
                            float lse_v = dsa_pos_inf();
                            dsa_mqa_finalize_8(M_acc, L_acc, O_acc, obf, max_l, lse_v);
                            uint16_t* dst_o = out_bf16
                                + static_cast<int64_t>(row) * stride_out_token
                                + static_cast<int64_t>(hg) * stride_out_head
                                + lane * 8;
                            for (int v = 0; v < 8; ++v) dst_o[v] = obf[v];
                            if (lane == 0) {
                                const int64_t loff = static_cast<int64_t>(row) * stride_lse_token
                                    + static_cast<int64_t>(hg) * stride_lse_head;
                                lse_out[loff] = lse_v;
                                max_logits_out[loff] = max_l;
                            }
                        }
                    }
                }
            }
        }
    }
}

// ============================================================================
// Host C++17 `0-ULP` Simulation for `sm121_indexer_v4_launch` (`ABI v4`)
// Exercises BOTH `160`-thread (`4 + 1` warp-specialized) 2-stage `mbarrier`
// 1D TMA `L2::evict_first` micro-step queue AND `128`-thread SIMT fallback +
// 512-thread CTA 4-pass 8-bit `uint32_t` radix `BlockMax-32` Top-`K` selector.
// ============================================================================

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

static void host_indexer_topk_rows(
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
    int32_t sm_super_blocks[kIndexerMaxTopK];
    for (int local_row = 0; local_row < m_rows; ++local_row) {
        const int global_row = m_offset + local_row;
        if (global_row >= total_m) continue;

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

        const float* row_scores = scores + static_cast<int64_t>(local_row) * score_stride;
        const uint32_t* row_bmax = bmax + static_cast<int64_t>(local_row) * bmax_stride;
        int32_t* row_out = topk_out + static_cast<int64_t>(global_row) * topk_stride;

        if (ext <= blockmax_threshold) {
            host_cta512_exact_radix_topk_compact(
                ext,
                topk,
                [&](int pos) -> uint32_t {
                    return dsa_f32_to_ord_u32(row_scores[pos]);
                },
                [&](int pos) -> int32_t {
                    return static_cast<int32_t>(pos);
                },
                row_out,
                true
            );
        } else {
            const int num_sb = (ext + kIndexerSuperblock - 1) / kIndexerSuperblock;
            const int k_sb = host_cta512_exact_radix_topk_compact(
                num_sb,
                topk,
                [&](int sb) -> uint32_t {
                    return row_bmax[sb];
                },
                [&](int sb) -> int32_t {
                    return static_cast<int32_t>(sb);
                },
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

template <int R>
static void host_indexer_score_kpool_simt_subbatch(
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
    int num_k_ctas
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

            float q_smem[R][kIndexerHeadTile][kIndexerHeadDim] = {};
            float w_smem[R][kIndexerHeadTile] = {};
            alignas(16) Pack16 k_smem[kIndexerSuperblock][8] = {};
            alignas(16) uint32_t kscale_smem[kIndexerSuperblock] = {};

            auto load_q_tile = [&](int h_base) {
                for (int r = 0; r < R; ++r) {
                    const int grow = global_row0 + r;
                    for (int h = 0; h < kIndexerHeadTile; ++h) {
                        const bool ok = (local_row0 + r < m_rows && grow < total_m && (h_base + h) < h_q);
                        w_smem[r][h] = ok
                            ? weights[static_cast<int64_t>(grow) * w_stride_row + (h_base + h)]
                            : 0.0f;
                        for (int d = 0; d < kIndexerHeadDim; ++d) {
                            q_smem[r][h][d] = ok
                                ? dsa_fp8_e4m3fn_to_f32(
                                      q_fp8[
                                          static_cast<int64_t>(grow) * q_stride_row
                                          + static_cast<int64_t>(h_base + h) * q_stride_head
                                          + d
                                      ]
                                  )
                                : 0.0f;
                        }
                    }
                }
            };
            if (h_q <= kIndexerHeadTile) load_q_tile(0);

            auto stage_sb_simt = [&](int phys_page, int page_off0) {
                if (phys_page >= 0 && phys_page < num_pages) {
                    const uint8_t* pbase = k_cache + static_cast<int64_t>(phys_page) * page_stride_bytes;
                    for (int kl = 0; kl < kIndexerSuperblock; ++kl) {
                        for (int col8 = 0; col8 < 8; ++col8) {
                            std::memcpy(
                                &k_smem[kl][col8 ^ (kl & 7)],
                                pbase + static_cast<int64_t>(page_off0 + kl) * kIndexerHeadDim + col8 * 16,
                                16
                            );
                        }
                        std::memcpy(
                            &kscale_smem[kl],
                            pbase
                                + static_cast<int64_t>(page_size) * kIndexerHeadDim
                                + static_cast<int64_t>(page_off0 + kl) * 4,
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
                    stage_sb_simt(shared_pg, p0 % page_size);
                    float warp_partial[R][4][kIndexerSuperblock] = {};

                    for (int h_base = 0; h_base < h_q; h_base += kIndexerHeadTile) {
                        if (h_q > kIndexerHeadTile) load_q_tile(h_base);
                        for (int w = 0; w < 4; ++w) {
                            const int h0 = w * 2;
                            const int h1 = w * 2 + 1;
                            for (int lane = 0; lane < kIndexerSuperblock; ++lane) {
                                float dot0[R] = {};
                                float dot1[R] = {};
                                for (int c8 = 0; c8 < 8; ++c8) {
                                    const Pack16 kp = k_smem[lane][c8 ^ (lane & 7)];
                                    float kf[16];
                                    for (int q4 = 0; q4 < 4; ++q4) {
                                        dsa_fp8x4_e4m3fn_to_f32x4(
                                            kp.w[q4],
                                            kf[q4 * 4 + 0],
                                            kf[q4 * 4 + 1],
                                            kf[q4 * 4 + 2],
                                            kf[q4 * 4 + 3]
                                        );
                                    }
                                    const int d0 = c8 * 16;
                                    for (int r = 0; r < R; ++r) {
                                        for (int u = 0; u < 16; ++u) {
                                            dot0[r] = dsa_fmaf_rn(q_smem[r][h0][d0 + u], kf[u], dot0[r]);
                                            dot1[r] = dsa_fmaf_rn(q_smem[r][h1][d0 + u], kf[u], dot1[r]);
                                        }
                                    }
                                }
                                for (int r = 0; r < R; ++r) {
                                    const float ce = dsa_indexer_relu_weighted(dot0[r], w_smem[r][h0]);
                                    const float co = dsa_indexer_relu_weighted(dot1[r], w_smem[r][h1]);
                                    const float ps = dsa_fadd_rn(ce, co);
                                    warp_partial[r][w][lane] =
                                        (h_base == 0) ? ps : dsa_fadd_rn(warp_partial[r][w][lane], ps);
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
                            stage_sb_simt(cur_pg, p0 % page_size);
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
                                        for (int c8 = 0; c8 < 8; ++c8) {
                                            const Pack16 kp = k_smem[lane][c8 ^ (lane & 7)];
                                            const int d0 = c8 * 16;
                                            for (int q4 = 0; q4 < 4; ++q4) {
                                                float kf0, kf1, kf2, kf3;
                                                dsa_fp8x4_e4m3fn_to_f32x4(kp.w[q4], kf0, kf1, kf2, kf3);
                                                const int du = d0 + q4 * 4;
                                                dot0 = dsa_fmaf_rn(q_smem[r][h0][du + 0], kf0, dot0);
                                                dot1 = dsa_fmaf_rn(q_smem[r][h1][du + 0], kf0, dot1);
                                                dot0 = dsa_fmaf_rn(q_smem[r][h0][du + 1], kf1, dot0);
                                                dot1 = dsa_fmaf_rn(q_smem[r][h1][du + 1], kf1, dot1);
                                                dot0 = dsa_fmaf_rn(q_smem[r][h0][du + 2], kf2, dot0);
                                                dot1 = dsa_fmaf_rn(q_smem[r][h1][du + 2], kf2, dot1);
                                                dot0 = dsa_fmaf_rn(q_smem[r][h0][du + 3], kf3, dot0);
                                                dot1 = dsa_fmaf_rn(q_smem[r][h1][du + 3], kf3, dot1);
                                            }
                                        }
                                    }
                                    const float ce = dsa_indexer_relu_weighted(dot0, w_smem[r][h0]);
                                    const float co = dsa_indexer_relu_weighted(dot1, w_smem[r][h1]);
                                    const float ps = dsa_fadd_rn(ce, co);
                                    warp_partial[w][lane] =
                                        (h_base == 0) ? ps : dsa_fadd_rn(warp_partial[w][lane], ps);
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

struct HostIndexerMicroStep {
    int sb;
    int pg;
    uint8_t row_mask;
    uint8_t is_last_for_sb;
};

template <int R>
static void host_indexer_score_kpool_tma_subbatch(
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
    int blockmax_threshold,
    int num_k_ctas,
    int64_t& io_tma_bytes,
    int64_t& io_tma_microsteps,
    int64_t& io_stream_cs_stores
) {
    const int row_blocks = (m_rows + R - 1) / R;
    const int total_blocks = num_k_ctas * row_blocks;
    constexpr uint32_t kSbTmaBytes = static_cast<uint32_t>(
        kIndexerSuperblock * kIndexerHeadDim + kIndexerSuperblock * sizeof(uint32_t)
    );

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

            alignas(16) IndexerTmaSmem<R> sm{};
            const bool use_stream_store = (max_ext > blockmax_threshold);
            const int n_sb_steps = (active_num_sb - 1 - cta) / num_k_ctas + 1;

            auto load_q_tile = [&](int h_base) {
                for (int r = 0; r < R; ++r) {
                    const int grow = global_row0 + r;
                    for (int h = 0; h < kIndexerHeadTile; ++h) {
                        const bool ok = (local_row0 + r < m_rows && grow < total_m && (h_base + h) < h_q);
                        sm.w_smem[r][h] = ok
                            ? weights[static_cast<int64_t>(grow) * w_stride_row + (h_base + h)]
                            : 0.0f;
                        for (int d = 0; d < kIndexerHeadDim; ++d) {
                            sm.q_smem[r][h][d] = ok
                                ? dsa_fp8_e4m3fn_to_f32(
                                      q_fp8[
                                          static_cast<int64_t>(grow) * q_stride_row
                                          + static_cast<int64_t>(h_base + h) * q_stride_head
                                          + d
                                      ]
                                  )
                                : 0.0f;
                        }
                    }
                }
            };
            if (h_q <= kIndexerHeadTile) load_q_tile(0);

            spark_nemochonk_tma::mbarrier_init_u64(&sm.mbar_full[0], 1u);
            spark_nemochonk_tma::mbarrier_init_u64(&sm.mbar_full[1], 1u);
            spark_nemochonk_tma::mbarrier_init_u64(&sm.mbar_empty[0], 1u);
            spark_nemochonk_tma::mbarrier_init_u64(&sm.mbar_empty[1], 1u);

            // Build the exact micro-step schedule of Producer Warp 4 (`tid in [128, 159]`):
            std::vector<HostIndexerMicroStep> uqueue;
            uqueue.reserve(static_cast<size_t>(n_sb_steps) * R);

            for (int sb_idx = 0; sb_idx < n_sb_steps; ++sb_idx) {
                const int sb = cta + sb_idx * num_k_ctas;
                const int p0 = sb * kIndexerSuperblock;
                const int lpage = p0 / page_size;

                int group_pg[R];
                uint8_t group_mask[R];
                int num_groups = 0;
                for (int g = 0; g < R; ++g) {
                    group_pg[g] = -1;
                    group_mask[g] = 0u;
                }

                for (int r = 0; r < R; ++r) {
                    const int lrow = local_row0 + r;
                    const int grow = global_row0 + r;
                    if (lrow < m_rows && grow < total_m && p0 < exts[r]) {
                        const int brow = batch_rows[r];
                        int pg = -1;
                        if (brow >= 0 && brow < bt_rows && lpage >= 0 && lpage < table_width) {
                            const int cand = block_table[static_cast<int64_t>(brow) * bt_stride + lpage];
                            if (cand >= 0 && cand < num_pages) {
                                pg = cand;
                            }
                        }
                        if (pg >= 0) {
                            int matched = -1;
                            for (int g = 0; g < num_groups; ++g) {
                                if (group_pg[g] == pg) {
                                    matched = g;
                                    break;
                                }
                            }
                            if (matched >= 0) {
                                group_mask[matched] = static_cast<uint8_t>(group_mask[matched] | (1u << r));
                            } else {
                                group_pg[num_groups] = pg;
                                group_mask[num_groups] = static_cast<uint8_t>(1u << r);
                                ++num_groups;
                            }
                        } else {
                            // Unmapped / masked `pg < 0` row: 0 TMA bytes, write `-INFINITY` / `kDsaOrdNegInf` directly!
                            for (int io_lane = 0; io_lane < kIndexerSuperblock; ++io_lane) {
                                const int j = p0 + io_lane;
                                if (j < score_stride) {
                                    dsa_store_indexer_score(
                                        scores_out + static_cast<int64_t>(lrow) * score_stride + j,
                                        dsa_neg_inf(),
                                        use_stream_store
                                    );
                                    if (use_stream_store) ++io_stream_cs_stores;
                                }
                            }
                            if (sb < bmax_stride) {
                                bmax_out[static_cast<int64_t>(lrow) * bmax_stride + sb] = kDsaOrdNegInf;
                            }
                        }
                    }
                }

                if (num_groups > 0) {
                    for (int g = 0; g < num_groups; ++g) {
                        uqueue.push_back(HostIndexerMicroStep{
                            sb,
                            group_pg[g],
                            group_mask[g],
                            static_cast<uint8_t>((g + 1 == num_groups) ? 1u : 0u),
                        });
                    }
                } else {
                    uqueue.push_back(HostIndexerMicroStep{sb, -1, 0u, 1u});
                }
            }

            const int total_usteps = static_cast<int>(uqueue.size());
            auto producer_issue_ustep = [&](int ustep) {
                const int buf = ustep & 1;
                if (ustep >= 2) {
                    const uint32_t empty_parity = static_cast<uint32_t>(((ustep - 2) >> 1) & 1);
                    spark_nemochonk_tma::mbarrier_wait_parity(&sm.mbar_empty[buf], empty_parity);
                }
                const HostIndexerMicroStep& ms = uqueue[static_cast<size_t>(ustep)];
                if (ms.row_mask != 0u && ms.pg >= 0) {
                    const int page_off0 = (ms.sb * kIndexerSuperblock) % page_size;
                    spark_nemochonk_tma::mbarrier_expect_tx_only(&sm.mbar_full[buf], kSbTmaBytes);
                    const uint8_t* page_base = k_cache + static_cast<int64_t>(ms.pg) * page_stride_bytes;
                    for (int io_lane = 0; io_lane < kIndexerSuperblock; ++io_lane) {
                        spark_nemochonk_tma::cp_async_bulk_g2s_evict_first(
                            &sm.k_smem[buf][io_lane][0],
                            page_base + static_cast<int64_t>(page_off0 + io_lane) * kIndexerHeadDim,
                            static_cast<uint32_t>(kIndexerHeadDim),
                            &sm.mbar_full[buf]
                        );
                    }
                    spark_nemochonk_tma::cp_async_bulk_g2s_evict_first(
                        &sm.kscale_smem[buf][0],
                        page_base
                            + static_cast<int64_t>(page_size) * kIndexerHeadDim
                            + static_cast<int64_t>(page_off0) * 4,
                        static_cast<uint32_t>(kIndexerSuperblock * sizeof(uint32_t)),
                        &sm.mbar_full[buf]
                    );
                    io_tma_bytes += static_cast<int64_t>(kSbTmaBytes);
                    ++io_tma_microsteps;
                }
                sm.stage_sb[buf] = ms.sb;
                sm.stage_row_mask[buf] = ms.row_mask;
                sm.stage_is_last_for_sb[buf] = ms.is_last_for_sb;
                spark_nemochonk_tma::tma_fence_acq_rel_cta();
                spark_nemochonk_tma::mbarrier_arrive_u64(&sm.mbar_full[buf]);
            };

            // Prime double-buffered stages 0 and 1 ahead of Consumer Math Warps 0..3:
            if (total_usteps > 0) producer_issue_ustep(0);
            if (total_usteps > 1) producer_issue_ustep(1);

            int sb_done = 0;
            for (int ustep = 0; ustep < total_usteps; ++ustep) {
                const int buf = ustep & 1;
                const uint32_t full_parity = static_cast<uint32_t>((ustep >> 1) & 1);
                spark_nemochonk_tma::mbarrier_wait_parity(&sm.mbar_full[buf], full_parity);

                const int sb = sm.stage_sb[buf];
                const uint32_t row_mask = sm.stage_row_mask[buf];
                const uint8_t is_last_sb = sm.stage_is_last_for_sb[buf];

                if (row_mask != 0u) {
                    const int p0 = sb * kIndexerSuperblock;
                    const bool is_single_row = ((row_mask & (row_mask - 1u)) == 0u);

                    if (is_single_row) {
                        const int r0 = __builtin_ffs(static_cast<int>(row_mask)) - 1;
                        for (int h_base = 0; h_base < h_q; h_base += kIndexerHeadTile) {
                            if (h_q > kIndexerHeadTile) load_q_tile(h_base);
                            for (int warp = 0; warp < 4; ++warp) {
                                const int h0 = warp * 2;
                                const int h1 = warp * 2 + 1;
                                for (int lane = 0; lane < kIndexerSuperblock; ++lane) {
                                    float dot0 = 0.0f;
                                    float dot1 = 0.0f;
                                    for (int c8 = 0; c8 < 8; ++c8) {
                                        const Pack16 kp = sm.k_smem[buf][lane][c8];
                                        const int d0 = c8 * 16;
                                        for (int q4 = 0; q4 < 4; ++q4) {
                                            float kf0, kf1, kf2, kf3;
                                            dsa_fp8x4_e4m3fn_to_f32x4(kp.w[q4], kf0, kf1, kf2, kf3);
                                            const int du = d0 + q4 * 4;
                                            dot0 = dsa_fmaf_rn(sm.q_smem[r0][h0][du + 0], kf0, dot0);
                                            dot1 = dsa_fmaf_rn(sm.q_smem[r0][h1][du + 0], kf0, dot1);
                                            dot0 = dsa_fmaf_rn(sm.q_smem[r0][h0][du + 1], kf1, dot0);
                                            dot1 = dsa_fmaf_rn(sm.q_smem[r0][h1][du + 1], kf1, dot1);
                                            dot0 = dsa_fmaf_rn(sm.q_smem[r0][h0][du + 2], kf2, dot0);
                                            dot1 = dsa_fmaf_rn(sm.q_smem[r0][h1][du + 2], kf2, dot1);
                                            dot0 = dsa_fmaf_rn(sm.q_smem[r0][h0][du + 3], kf3, dot0);
                                            dot1 = dsa_fmaf_rn(sm.q_smem[r0][h1][du + 3], kf3, dot1);
                                        }
                                    }
                                    const float ce = dsa_indexer_relu_weighted(dot0, sm.w_smem[r0][h0]);
                                    const float co = dsa_indexer_relu_weighted(dot1, sm.w_smem[r0][h1]);
                                    const float ps = dsa_fadd_rn(ce, co);
                                    sm.warp_partial_smem[r0][warp][lane] =
                                        (h_base == 0) ? ps : dsa_fadd_rn(sm.warp_partial_smem[r0][warp][lane], ps);
                                }
                            }
                        }

                        const int lrow = local_row0 + r0;
                        uint32_t sb_max = kDsaOrdNegInf;
                        for (int lane = 0; lane < kIndexerSuperblock; ++lane) {
                            const int j = p0 + lane;
                            float score = dsa_neg_inf();
                            if (j < exts[r0]) {
                                const float k_scale = dsa_decode_k_scale(sm.kscale_smem[buf][lane], use_mx_scale);
                                const float sum8 = dsa_indexer_tree_sum4(
                                    sm.warp_partial_smem[r0][0][lane],
                                    sm.warp_partial_smem[r0][1][lane],
                                    sm.warp_partial_smem[r0][2][lane],
                                    sm.warp_partial_smem[r0][3][lane]
                                );
                                score = dsa_fmul_rn(sum8, k_scale);
                            }
                            if (j < score_stride) {
                                dsa_store_indexer_score(
                                    scores_out + static_cast<int64_t>(lrow) * score_stride + j,
                                    score,
                                    use_stream_store
                                );
                                if (use_stream_store) ++io_stream_cs_stores;
                            }
                            const uint32_t ord = (j < exts[r0]) ? dsa_f32_to_ord_u32(score) : kDsaOrdNegInf;
                            if (ord > sb_max) sb_max = ord;
                        }
                        if (sb < bmax_stride) {
                            bmax_out[static_cast<int64_t>(lrow) * bmax_stride + sb] = sb_max;
                        }
                    } else if constexpr (R > 1) {
                        for (int h_base = 0; h_base < h_q; h_base += kIndexerHeadTile) {
                            if (h_q > kIndexerHeadTile) load_q_tile(h_base);
                            for (int warp = 0; warp < 4; ++warp) {
                                const int h0 = warp * 2;
                                const int h1 = warp * 2 + 1;
                                for (int lane = 0; lane < kIndexerSuperblock; ++lane) {
                                    float dot0[R] = {};
                                    float dot1[R] = {};
                                    for (int c8 = 0; c8 < 8; ++c8) {
                                        const Pack16 kp = sm.k_smem[buf][lane][c8];
                                        float kf[16];
                                        for (int q4 = 0; q4 < 4; ++q4) {
                                            dsa_fp8x4_e4m3fn_to_f32x4(
                                                kp.w[q4],
                                                kf[q4 * 4 + 0],
                                                kf[q4 * 4 + 1],
                                                kf[q4 * 4 + 2],
                                                kf[q4 * 4 + 3]
                                            );
                                        }
                                        const int d0 = c8 * 16;
                                        for (int r = 0; r < R; ++r) {
                                            if ((row_mask & (1u << r)) != 0u) {
                                                for (int u = 0; u < 16; ++u) {
                                                    dot0[r] = dsa_fmaf_rn(sm.q_smem[r][h0][d0 + u], kf[u], dot0[r]);
                                                    dot1[r] = dsa_fmaf_rn(sm.q_smem[r][h1][d0 + u], kf[u], dot1[r]);
                                                }
                                            }
                                        }
                                    }
                                    for (int r = 0; r < R; ++r) {
                                        if ((row_mask & (1u << r)) != 0u) {
                                            const float ce = dsa_indexer_relu_weighted(dot0[r], sm.w_smem[r][h0]);
                                            const float co = dsa_indexer_relu_weighted(dot1[r], sm.w_smem[r][h1]);
                                            const float ps = dsa_fadd_rn(ce, co);
                                            sm.warp_partial_smem[r][warp][lane] = (h_base == 0)
                                                ? ps
                                                : dsa_fadd_rn(sm.warp_partial_smem[r][warp][lane], ps);
                                        }
                                    }
                                }
                            }
                        }

                        for (int r = 0; r < R; ++r) {
                            if ((row_mask & (1u << r)) != 0u) {
                                const int lrow = local_row0 + r;
                                uint32_t sb_max = kDsaOrdNegInf;
                                for (int lane = 0; lane < kIndexerSuperblock; ++lane) {
                                    const int j = p0 + lane;
                                    float score = dsa_neg_inf();
                                    if (j < exts[r]) {
                                        const float k_scale = dsa_decode_k_scale(sm.kscale_smem[buf][lane], use_mx_scale);
                                        const float sum8 = dsa_indexer_tree_sum4(
                                            sm.warp_partial_smem[r][0][lane],
                                            sm.warp_partial_smem[r][1][lane],
                                            sm.warp_partial_smem[r][2][lane],
                                            sm.warp_partial_smem[r][3][lane]
                                        );
                                        score = dsa_fmul_rn(sum8, k_scale);
                                    }
                                    if (j < score_stride) {
                                        dsa_store_indexer_score(
                                            scores_out + static_cast<int64_t>(lrow) * score_stride + j,
                                            score,
                                            use_stream_store
                                        );
                                        if (use_stream_store) ++io_stream_cs_stores;
                                    }
                                    const uint32_t ord = (j < exts[r]) ? dsa_f32_to_ord_u32(score) : kDsaOrdNegInf;
                                    if (ord > sb_max) sb_max = ord;
                                }
                                if (sb < bmax_stride) {
                                    bmax_out[static_cast<int64_t>(lrow) * bmax_stride + sb] = sb_max;
                                }
                            }
                        }
                    }
                }

                spark_nemochonk_tma::tma_fence_view_async_shared();
                spark_nemochonk_tma::math_warps_sync_128();
                spark_nemochonk_tma::mbarrier_arrive_u64(&sm.mbar_empty[buf]);

                if (ustep + 2 < total_usteps) {
                    producer_issue_ustep(ustep + 2);
                }
                if (is_last_sb != 0u) {
                    ++sb_done;
                }
            }
            assert(sb_done == n_sb_steps);
        }
    }
}

static void host_indexer_v4(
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
    float* scores_buf,
    int64_t score_stride,
    uint32_t* bmax_buf,
    int64_t bmax_stride,
    int total_m,
    int max_tile_m,
    int num_sb,
    int h_q,
    int topk,
    int eff_width,
    int rg,
    int eff_bm_thr,
    bool use_tma
) {
    const int target_total_ctas = (eff_width > 262144) ? 288 : 144;
    int64_t tma_bytes = 0;
    int64_t tma_microsteps = 0;
    int64_t stream_cs_stores = 0;

    for (int m0 = 0; m0 < total_m; m0 += max_tile_m) {
        const int cur_m = std::min(max_tile_m, total_m - m0);
        const int row_blocks = (cur_m + rg - 1) / rg;
        int num_k_ctas = std::max(1, target_total_ctas / std::max(1, row_blocks));
        if (num_k_ctas > num_sb) num_k_ctas = num_sb;

        if (use_tma) {
            if (rg == 1) {
                host_indexer_score_kpool_tma_subbatch<1>(
                    q_fp8, q_stride_row, q_stride_head, weights, w_stride_row,
                    k_cache, num_pages, page_size, page_stride_bytes, use_mx_scale,
                    block_table, bt_rows, bt_stride, table_width,
                    seq_lens, row_to_batch, batch_group_div,
                    cu_seq_lens, num_reqs, cu_seqlen_ks, cu_seqlen_ke,
                    scores_buf, score_stride, bmax_buf, bmax_stride,
                    m0, cur_m, total_m, h_q, eff_width, eff_bm_thr, num_k_ctas,
                    tma_bytes, tma_microsteps, stream_cs_stores
                );
            } else if (rg == 3) {
                host_indexer_score_kpool_tma_subbatch<3>(
                    q_fp8, q_stride_row, q_stride_head, weights, w_stride_row,
                    k_cache, num_pages, page_size, page_stride_bytes, use_mx_scale,
                    block_table, bt_rows, bt_stride, table_width,
                    seq_lens, row_to_batch, batch_group_div,
                    cu_seq_lens, num_reqs, cu_seqlen_ks, cu_seqlen_ke,
                    scores_buf, score_stride, bmax_buf, bmax_stride,
                    m0, cur_m, total_m, h_q, eff_width, eff_bm_thr, num_k_ctas,
                    tma_bytes, tma_microsteps, stream_cs_stores
                );
            } else {
                host_indexer_score_kpool_tma_subbatch<4>(
                    q_fp8, q_stride_row, q_stride_head, weights, w_stride_row,
                    k_cache, num_pages, page_size, page_stride_bytes, use_mx_scale,
                    block_table, bt_rows, bt_stride, table_width,
                    seq_lens, row_to_batch, batch_group_div,
                    cu_seq_lens, num_reqs, cu_seqlen_ks, cu_seqlen_ke,
                    scores_buf, score_stride, bmax_buf, bmax_stride,
                    m0, cur_m, total_m, h_q, eff_width, eff_bm_thr, num_k_ctas,
                    tma_bytes, tma_microsteps, stream_cs_stores
                );
            }
        } else {
            if (rg == 1) {
                host_indexer_score_kpool_simt_subbatch<1>(
                    q_fp8, q_stride_row, q_stride_head, weights, w_stride_row,
                    k_cache, num_pages, page_size, page_stride_bytes, use_mx_scale,
                    block_table, bt_rows, bt_stride, table_width,
                    seq_lens, row_to_batch, batch_group_div,
                    cu_seq_lens, num_reqs, cu_seqlen_ks, cu_seqlen_ke,
                    scores_buf, score_stride, bmax_buf, bmax_stride,
                    m0, cur_m, total_m, h_q, eff_width, num_k_ctas
                );
            } else if (rg == 3) {
                host_indexer_score_kpool_simt_subbatch<3>(
                    q_fp8, q_stride_row, q_stride_head, weights, w_stride_row,
                    k_cache, num_pages, page_size, page_stride_bytes, use_mx_scale,
                    block_table, bt_rows, bt_stride, table_width,
                    seq_lens, row_to_batch, batch_group_div,
                    cu_seq_lens, num_reqs, cu_seqlen_ks, cu_seqlen_ke,
                    scores_buf, score_stride, bmax_buf, bmax_stride,
                    m0, cur_m, total_m, h_q, eff_width, num_k_ctas
                );
            } else {
                host_indexer_score_kpool_simt_subbatch<4>(
                    q_fp8, q_stride_row, q_stride_head, weights, w_stride_row,
                    k_cache, num_pages, page_size, page_stride_bytes, use_mx_scale,
                    block_table, bt_rows, bt_stride, table_width,
                    seq_lens, row_to_batch, batch_group_div,
                    cu_seq_lens, num_reqs, cu_seqlen_ks, cu_seqlen_ke,
                    scores_buf, score_stride, bmax_buf, bmax_stride,
                    m0, cur_m, total_m, h_q, eff_width, num_k_ctas
                );
            }
        }

        host_indexer_topk_rows(
            scores_buf, score_stride, bmax_buf, bmax_stride,
            seq_lens, row_to_batch, batch_group_div,
            cu_seq_lens, num_reqs, cu_seqlen_ks, cu_seqlen_ke,
            topk_out, topk_stride,
            m0, cur_m, total_m, topk, eff_width, eff_bm_thr
        );
    }

    g_last_indexer_tma_bytes.store(tma_bytes, std::memory_order_relaxed);
    g_last_indexer_tma_microsteps.store(tma_microsteps, std::memory_order_relaxed);
    g_last_indexer_stream_cs_stores.store(stream_cs_stores, std::memory_order_relaxed);
}

#endif  // !__CUDACC__ || SM121_CLANG_HOST_SIM

}  // namespace

// ============================================================================
// Extern "C" ABI for `/opt/spark-nemochonk/libsm121_dsa_indexer.so` (`ABI v4`)
// ============================================================================

extern "C" int sm121_dsa_abi_version() {
    return 2;
}

extern "C" int sdsa_abi_version() {
    return 4;
}

extern "C" int sdsa_has_sm121_tma() {
    return sdsa_compiled_with_sm121_tma();
}

extern "C" int sm121_sparse_mqa_last_used_tma() {
    return g_last_sparse_mqa_used_tma.load(std::memory_order_relaxed);
}

extern "C" int sm121_indexer_last_used_tma() {
    return g_last_indexer_used_tma.load(std::memory_order_relaxed);
}

extern "C" int64_t sm121_indexer_last_tma_bytes() {
    return g_last_indexer_tma_bytes.load(std::memory_order_relaxed);
}

extern "C" int64_t sm121_indexer_last_tma_microsteps() {
    return g_last_indexer_tma_microsteps.load(std::memory_order_relaxed);
}

extern "C" int64_t sm121_indexer_last_stream_cs_stores() {
    return g_last_indexer_stream_cs_stores.load(std::memory_order_relaxed);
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

// Launch AoT SM121a Multi-Row `KPool` Scorer (`4 + 1` Warp-Specialized `160`-thread 1D TMA
// `L2::evict_first` with instant fallback to `128`-thread `sm121_indexer_score_kpool_kernel`, ABI v4) +
// Two-Stage `BlockMax-32` Top-`K` Selector with automatic row-tiling inside `scratch_bytes`.
// `enable_tma`: `< 0 = env default`, `0 = force 128-thread SIMT`, `> 0 = request 160-thread TMA`.
extern "C" int sm121_indexer_v4_launch(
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
    int enable_tma,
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

    const int eff_bm_thr = (blockmax_threshold > 0) ? blockmax_threshold : kIndexerBlockMaxThreshold;
    const bool aligned_16b = ((reinterpret_cast<uintptr_t>(k_cache) & 15u) == 0u)
        && (page_stride_bytes > 0)
        && ((static_cast<uint64_t>(page_stride_bytes) & 15ull) == 0ull)
        && ((page_size % kIndexerSuperblock) == 0);
    const bool tma_requested = (enable_tma > 0) || (
        enable_tma < 0
        && dsa_env_flag_enabled("VLLM_NEMOCHONK_SM121_TMA_INDEXER", true)
        && dsa_env_flag_enabled("VLLM_NEMOCHONK_SM121_TMA", true)
    );
    const bool use_tma = (sdsa_compiled_with_sm121_tma() != 0) && aligned_16b && tma_requested;
    g_last_indexer_used_tma.store(use_tma ? 1 : 0, std::memory_order_relaxed);
    float* scores_buf = reinterpret_cast<float*>(scratch);
    uint32_t* bmax_buf = reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(scratch) + scores_bytes);

#if defined(__CUDACC__) && !defined(SM121_CLANG_HOST_SIM)
    ensure_indexer_smem_carveout();
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);

    // 48-SM GB10 wave-aligned CTA target (`144` = 3 waves of 48 for `<= 256K`, `288` = 6 waves of 48 for `> 256K`):
    const int target_total_ctas = (eff_width > 262144) ? 288 : 144;

    for (int m0 = 0; m0 < total_m; m0 += max_tile_m) {
        const int cur_m = std::min(max_tile_m, total_m - m0);
        const int row_blocks = (cur_m + rg - 1) / rg;
        int num_k_ctas = std::max(1, target_total_ctas / std::max(1, row_blocks));
        if (num_k_ctas > num_sb) num_k_ctas = num_sb;

        const dim3 score_grid(static_cast<unsigned int>(num_k_ctas), static_cast<unsigned int>(row_blocks), 1u);
        if (use_tma) {
            if (rg == 1) {
                sm121_indexer_score_kpool_tma_kernel<1><<<score_grid, kIndexerTmaThreads, 0, stream>>>(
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
                    eff_width,
                    eff_bm_thr
                );
            } else if (rg == 3) {
                sm121_indexer_score_kpool_tma_kernel<3><<<score_grid, kIndexerTmaThreads, 0, stream>>>(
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
                    eff_width,
                    eff_bm_thr
                );
            } else {
                sm121_indexer_score_kpool_tma_kernel<4><<<score_grid, kIndexerTmaThreads, 0, stream>>>(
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
                    eff_width,
                    eff_bm_thr
                );
            }
        } else if (rg == 1) {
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
#else
#ifdef __CUDACC__
    (void)&ensure_indexer_smem_carveout;
    (void)&sm121_indexer_score_kpool_kernel<1>;
    (void)&sm121_indexer_score_kpool_kernel<3>;
    (void)&sm121_indexer_score_kpool_kernel<4>;
    (void)&sm121_indexer_score_kpool_tma_kernel<1>;
    (void)&sm121_indexer_score_kpool_tma_kernel<3>;
    (void)&sm121_indexer_score_kpool_tma_kernel<4>;
    (void)&sm121_indexer_topk_row_kernel;
#endif
    (void)stream_ptr;
    host_indexer_v4(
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
        reinterpret_cast<int32_t*>(topk_out),
        topk_stride,
        scores_buf,
        score_stride,
        bmax_buf,
        bmax_stride,
        total_m,
        max_tile_m,
        num_sb,
        h_q,
        topk,
        eff_width,
        rg,
        eff_bm_thr,
        use_tma
    );
    return 0;
#endif
}

// ABI v1/v2/v3 backward-compatible entrypoint forwarding to `sm121_indexer_v4_launch`:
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
    return sm121_indexer_v4_launch(
        q_fp8,
        q_stride_row,
        q_stride_head,
        weights,
        w_stride_row,
        k_cache,
        num_pages,
        page_size,
        page_stride_bytes,
        use_mx_scale,
        block_table,
        bt_rows,
        bt_stride,
        table_width,
        seq_lens,
        row_to_batch,
        batch_group_div,
        cu_seq_lens,
        num_reqs,
        cu_seqlen_ks,
        cu_seqlen_ke,
        topk_out,
        topk_stride,
        scratch,
        scratch_bytes,
        total_m,
        h_q,
        topk,
        max_width,
        row_group,
        blockmax_threshold,
        /*enable_tma=*/-1,
        stream_ptr
    );
}

// Compute scratch byte requirement for Sparse MQA split-`I` `decode` (`M < 8`):
extern "C" size_t sm121_sparse_mqa_scratch_bytes(int max_decode_rows, int max_heads, int max_topk) {
    if (max_decode_rows <= 0 || max_heads <= 0 || max_topk <= 0) return 256u;
    const size_t num_segs = static_cast<size_t>((max_topk + kMqaSegmentKeys - 1) / kMqaSegmentKeys);
    const size_t po_bytes = ((static_cast<size_t>(max_decode_rows) * num_segs * static_cast<size_t>(max_heads) * kMqaHeadDim * sizeof(float)) + 255u) & ~size_t(255u);
    const size_t ps_bytes = ((static_cast<size_t>(max_decode_rows) * num_segs * static_cast<size_t>(max_heads) * 2u * sizeof(float)) + 255u) & ~size_t(255u);
    return po_bytes + ps_bytes;
}

// Launch AoT SM121 `0-ULP` Batch-Invariant Sparse MQA (`BLOCK_I = 64, SEG_CHUNKS = 2`, ABI v3):
// Supports optional in-register `block_table` page translation (`block_table != nullptr`,
// eliminating Triton `triton_convert_req_index_to_global_index`) and Blackwell `sm_121a`
// `8 + 1` Warp-Specialized (`288` threads) 1D Hardware TMA (`cp.async.bulk`) on `fp8_ds_mla`.
// `schedule_mode`: `0 = auto (s_q <= decode_max_m ? decode : extend)`, `1 = force decode`, `2 = force extend`.
// `enable_tma`: `< 0 = env default`, `0 = force 256-thread cp.async.cg`, `> 0 = request 288-thread TMA`.
extern "C" int sm121_sparse_mqa_v3_launch(
    const void* q_bf16,
    int64_t stride_q_token,
    int64_t stride_q_head,
    const void* kv_data,
    int64_t stride_kv_bytes,
    int64_t s_kv,
    const void* indices,
    int64_t stride_indices_token,
    const void* topk_length,
    const void* token_to_req,
    const void* block_table,
    int64_t bt_stride0,
    int32_t page_size,
    int64_t block_stride_rows,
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
    int enable_tma,
    void* stream_ptr
) {
    static_assert(
        (kMqaFp8RowBytes % 16) == 0 && (kMqaFp8SmemStride % 16) == 0,
        "SM121a 1D TMA requires 16-byte aligned FP8 row bytes (528) and SMEM stride (544)"
    );
    if (s_q <= 0) return 0;
    if (q_bf16 == nullptr || kv_data == nullptr || indices == nullptr || out_bf16 == nullptr || max_logits_out == nullptr || lse_out == nullptr) {
        return -1;
    }
    if (h_q < 1 || h_q > 128 || index_topk < 0) {
        return -2;
    }
    if (block_table != nullptr && (page_size <= 0 || block_stride_rows <= 0 || bt_stride0 <= 0)) {
        return -2;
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

    const bool aligned_16b = ((reinterpret_cast<uintptr_t>(kv_data) & 15u) == 0u)
        && (stride_kv_bytes > 0)
        && ((static_cast<uint64_t>(stride_kv_bytes) & 15ull) == 0ull);
    const bool tma_requested = (enable_tma > 0) || (
        enable_tma < 0
        && dsa_env_flag_enabled("VLLM_NEMOCHONK_SM121_TMA_SPARSE_MQA", true)
        && dsa_env_flag_enabled("VLLM_NEMOCHONK_SM121_TMA", true)
    );
    const float sm_scale_log2 = dsa_fmul_rn(sm_scale, kLog2Ef);

#if defined(__CUDACC__) && !defined(SM121_CLANG_HOST_SIM)
    const bool use_tma = (is_fp8 != 0) && aligned_16b && tma_requested && ensure_mqa_tma_smem_configured();
    if (!use_tma && !ensure_mqa_smem_configured()) {
        return -3;
    }
    g_last_sparse_mqa_used_tma.store(use_tma ? 1 : 0, std::memory_order_relaxed);

    const size_t smem_bytes = sizeof(MqaDynamicSmem);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);

    if (!use_decode) {
        const dim3 grid(static_cast<unsigned int>(s_q), static_cast<unsigned int>(num_head_groups), 1u);
        if (use_tma) {
            sm121_sparse_mqa_extend_tma_kernel<<<grid, kMqaTmaThreads, smem_bytes, stream>>>(
                reinterpret_cast<const uint16_t*>(q_bf16),
                stride_q_token,
                stride_q_head,
                reinterpret_cast<const uint8_t*>(kv_data),
                stride_kv_bytes,
                s_kv,
                reinterpret_cast<const int32_t*>(indices),
                stride_indices_token,
                reinterpret_cast<const int32_t*>(topk_length),
                reinterpret_cast<const int32_t*>(token_to_req),
                reinterpret_cast<const int32_t*>(block_table),
                bt_stride0,
                page_size,
                block_stride_rows,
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
        } else if (is_fp8 != 0) {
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
                reinterpret_cast<const int32_t*>(token_to_req),
                reinterpret_cast<const int32_t*>(block_table),
                bt_stride0,
                page_size,
                block_stride_rows,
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
                reinterpret_cast<const int32_t*>(token_to_req),
                reinterpret_cast<const int32_t*>(block_table),
                bt_stride0,
                page_size,
                block_stride_rows,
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
        if (use_tma) {
            sm121_sparse_mqa_decode_split_tma_kernel<<<split_grid, kMqaTmaThreads, smem_bytes, stream>>>(
                reinterpret_cast<const uint16_t*>(q_bf16),
                stride_q_token,
                stride_q_head,
                reinterpret_cast<const uint8_t*>(kv_data),
                stride_kv_bytes,
                s_kv,
                reinterpret_cast<const int32_t*>(indices),
                stride_indices_token,
                reinterpret_cast<const int32_t*>(topk_length),
                reinterpret_cast<const int32_t*>(token_to_req),
                reinterpret_cast<const int32_t*>(block_table),
                bt_stride0,
                page_size,
                block_stride_rows,
                partial_o,
                partial_stats,
                s_q,
                h_q,
                index_topk,
                num_segments,
                sm_scale_log2
            );
        } else if (is_fp8 != 0) {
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
                reinterpret_cast<const int32_t*>(token_to_req),
                reinterpret_cast<const int32_t*>(block_table),
                bt_stride0,
                page_size,
                block_stride_rows,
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
                reinterpret_cast<const int32_t*>(token_to_req),
                reinterpret_cast<const int32_t*>(block_table),
                bt_stride0,
                page_size,
                block_stride_rows,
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
#else
#ifdef __CUDACC__
    (void)&ensure_mqa_smem_configured;
    (void)&ensure_mqa_tma_smem_configured;
    (void)&sm121_sparse_mqa_merge_kernel;
#endif
    (void)stream_ptr;
    const bool use_tma = (is_fp8 != 0) && aligned_16b && tma_requested;
    g_last_sparse_mqa_used_tma.store(use_tma ? 1 : 0, std::memory_order_relaxed);
    host_sparse_mqa_v3(
        reinterpret_cast<const uint16_t*>(q_bf16),
        stride_q_token,
        stride_q_head,
        reinterpret_cast<const uint8_t*>(kv_data),
        stride_kv_bytes,
        s_kv,
        reinterpret_cast<const int32_t*>(indices),
        stride_indices_token,
        reinterpret_cast<const int32_t*>(topk_length),
        reinterpret_cast<const int32_t*>(token_to_req),
        reinterpret_cast<const int32_t*>(block_table),
        bt_stride0,
        page_size,
        block_stride_rows,
        reinterpret_cast<uint16_t*>(out_bf16),
        stride_out_token,
        stride_out_head,
        reinterpret_cast<float*>(max_logits_out),
        reinterpret_cast<float*>(lse_out),
        stride_lse_token,
        stride_lse_head,
        scratch,
        s_q,
        h_q,
        index_topk,
        num_head_groups,
        num_segments,
        sm_scale_log2,
        is_fp8 != 0,
        use_decode,
        use_tma
    );
    return 0;
#endif
}

// ABI v1/v2 backward-compatible entrypoint forwarding to `sm121_sparse_mqa_v3_launch`:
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
    return sm121_sparse_mqa_v3_launch(
        q_bf16,
        stride_q_token,
        stride_q_head,
        kv_data,
        stride_kv_bytes,
        s_kv,
        indices,
        stride_indices_token,
        topk_length,
        /*token_to_req=*/nullptr,
        /*block_table=*/nullptr,
        /*bt_stride0=*/0,
        /*page_size=*/0,
        /*block_stride_rows=*/0,
        out_bf16,
        stride_out_token,
        stride_out_head,
        max_logits_out,
        lse_out,
        stride_lse_token,
        stride_lse_head,
        scratch,
        scratch_bytes,
        s_q,
        h_q,
        index_topk,
        sm_scale,
        is_fp8,
        schedule_mode,
        decode_max_m,
        /*enable_tma=*/-1,
        stream_ptr
    );
}

// ============================================================================
// ABI v2 Entrypoints: Fused SM121 DSA Indexer Prologue (`1 <= M <= 64`) &
// AoT SM121 `q_quant_scale_clear` (`-39` Kernel / Triton Launches per Step)
// ============================================================================

extern "C" size_t sm121_indexer_prologue_scratch_bytes(int max_m) {
    return compute_prologue_scratch_bytes(max_m);
}

extern "C" int sm121_indexer_prologue_launch(
    const void* hidden_states,
    int64_t stride_h_row,
    const void* q_norm_w,
    const void* q_norm_b,
    float q_norm_eps,
    const void* wk_weight_bf16,
    const void* k_norm_w,
    const void* k_norm_b,
    float k_norm_eps,
    float k_amax_floor,
    void* q_in_bf16_out,
    void* weights_bf16_out,
    void* indexer_k_cache,
    int cache_num_blocks,
    int cache_block_size,
    int64_t cache_block_stride_bytes,
    int use_mx_scale,
    const void* slot_mapping,
    int num_slot_tokens,
    int slot_is_i64,
    void* scratch,
    size_t scratch_bytes,
    int M,
    int H,
    int n_heads,
    void* stream_ptr
) {
    if (M <= 0) return 0;
    if (M > kIndexerPrologueMaxM) return -2;
    if (
        hidden_states == nullptr
        || q_norm_w == nullptr
        || q_norm_b == nullptr
        || wk_weight_bf16 == nullptr
        || k_norm_w == nullptr
        || k_norm_b == nullptr
        || q_in_bf16_out == nullptr
        || weights_bf16_out == nullptr
    ) {
        return -1;
    }
    if (H <= 0 || H > 8192 || (H % 128) != 0 || n_heads <= 0 || n_heads > 64) {
        return -2;
    }
    if (stride_h_row < static_cast<int64_t>(H)) {
        return -2;
    }

    const int eff_slot_tokens = (slot_mapping != nullptr && num_slot_tokens > 0) ? num_slot_tokens : 0;
    if (eff_slot_tokens > 0) {
        if (
            indexer_k_cache == nullptr
            || cache_num_blocks <= 0
            || cache_block_size <= 0
            || cache_block_stride_bytes < static_cast<int64_t>(cache_block_size) * (kIndexerHeadDim + 4)
        ) {
            return -3;
        }
    }

#if defined(__CUDACC__) && !defined(SM121_CLANG_HOST_SIM)
    const size_t req_scratch = compute_prologue_scratch_bytes(M);
    if (scratch == nullptr || scratch_bytes < req_scratch) {
        return -4;
    }

    const size_t cap_m = static_cast<size_t>(std::max(kIndexerPrologueMaxM, std::max(1, M)));
    const size_t k_bytes = dsa_align_up_256(cap_m * static_cast<size_t>(kIndexerHeadDim) * sizeof(uint16_t));
    uint16_t* k_scratch = reinterpret_cast<uint16_t*>(scratch);
    uint32_t* arrival_cnt = reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(scratch) + k_bytes);

    int r_tok = 4;
    if (M == 1) {
        r_tok = 1;
    } else if (M == 2) {
        r_tok = 2;
    } else if ((M % 3) == 0 && (M % 4) != 0 && M <= 15) {
        r_tok = 3;
    }

    const int w_ctas = (n_heads + 7) / 8;
    const int grid_x = 1 + 16 + w_ctas;
    const int grid_y = (M + r_tok - 1) / r_tok;
    const dim3 grid(static_cast<unsigned int>(grid_x), static_cast<unsigned int>(grid_y), 1u);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);

    #define LAUNCH_PROLOGUE(RT)                                                          \
        sm121_indexer_prologue_qnorm_wk_kcache_kernel<RT><<<grid, kIndexerPrologueThreads, 0, stream>>>( \
                reinterpret_cast<const uint16_t*>(hidden_states),                        \
                stride_h_row,                                                            \
                reinterpret_cast<const uint16_t*>(q_norm_w),                             \
                reinterpret_cast<const uint16_t*>(q_norm_b),                             \
                q_norm_eps,                                                              \
                reinterpret_cast<const uint16_t*>(wk_weight_bf16),                       \
                reinterpret_cast<const uint16_t*>(k_norm_w),                             \
                reinterpret_cast<const uint16_t*>(k_norm_b),                             \
                k_norm_eps,                                                              \
                k_amax_floor,                                                            \
                reinterpret_cast<uint16_t*>(q_in_bf16_out),                              \
                reinterpret_cast<uint16_t*>(weights_bf16_out),                           \
                reinterpret_cast<uint8_t*>(indexer_k_cache),                             \
                cache_num_blocks,                                                        \
                cache_block_size,                                                        \
                cache_block_stride_bytes,                                                \
                use_mx_scale,                                                            \
                (eff_slot_tokens > 0) ? slot_mapping : nullptr,                          \
                eff_slot_tokens,                                                         \
                slot_is_i64,                                                             \
                k_scratch,                                                               \
                arrival_cnt,                                                             \
                M,                                                                       \
                H,                                                                       \
                n_heads                                                                  \
            )

    if (r_tok == 1) {
        LAUNCH_PROLOGUE(1);
    } else if (r_tok == 2) {
        LAUNCH_PROLOGUE(2);
    } else if (r_tok == 3) {
        LAUNCH_PROLOGUE(3);
    } else {
        LAUNCH_PROLOGUE(4);
    }
    #undef LAUNCH_PROLOGUE

    return (cudaGetLastError() == cudaSuccess) ? 0 : -5;
#else
#ifdef __CUDACC__
    (void)&sm121_indexer_prologue_qnorm_wk_kcache_kernel<1>;
    (void)&sm121_indexer_prologue_qnorm_wk_kcache_kernel<2>;
    (void)&sm121_indexer_prologue_qnorm_wk_kcache_kernel<3>;
    (void)&sm121_indexer_prologue_qnorm_wk_kcache_kernel<4>;
#endif
    (void)scratch;
    (void)scratch_bytes;
    (void)stream_ptr;
    host_indexer_prologue(
        reinterpret_cast<const uint16_t*>(hidden_states),
        stride_h_row,
        reinterpret_cast<const uint16_t*>(q_norm_w),
        reinterpret_cast<const uint16_t*>(q_norm_b),
        q_norm_eps,
        reinterpret_cast<const uint16_t*>(wk_weight_bf16),
        reinterpret_cast<const uint16_t*>(k_norm_w),
        reinterpret_cast<const uint16_t*>(k_norm_b),
        k_norm_eps,
        k_amax_floor,
        reinterpret_cast<uint16_t*>(q_in_bf16_out),
        reinterpret_cast<uint16_t*>(weights_bf16_out),
        reinterpret_cast<uint8_t*>(indexer_k_cache),
        cache_num_blocks,
        cache_block_size,
        cache_block_stride_bytes,
        use_mx_scale,
        (eff_slot_tokens > 0) ? slot_mapping : nullptr,
        eff_slot_tokens,
        slot_is_i64,
        M,
        H,
        n_heads
    );
    return 0;
#endif
}

extern "C" int sm121_indexer_q_quant_scale_clear_launch(
    const void* q_bf16,
    int64_t q_s0,
    int64_t q_s1,
    const void* weights_in,
    int64_t w_in_s0,
    int weights_is_f32,
    void* q_fp8_out,
    int64_t q_fp8_s0,
    int64_t q_fp8_s1,
    void* weights_f32_out,
    int64_t w_out_s0,
    void* topk_indices_out,
    int64_t topk_stride,
    int topk_tokens,
    float weights_scale,
    float q_amax_floor,
    int M,
    int n_heads,
    int n_heads_padded,
    void* stream_ptr
) {
    if (M <= 0) return 0;
    if (M > kIndexerQQuantMaxM) return -2;
    if (
        q_bf16 == nullptr
        || weights_in == nullptr
        || q_fp8_out == nullptr
        || weights_f32_out == nullptr
    ) {
        return -1;
    }
    if (n_heads <= 0 || n_heads_padded < n_heads || n_heads_padded > 64) {
        return -2;
    }
    if (topk_indices_out != nullptr && topk_tokens < 0) {
        return -3;
    }

#if defined(__CUDACC__) && !defined(SM121_CLANG_HOST_SIM)
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    sm121_indexer_q_quant_scale_clear_kernel<<<static_cast<unsigned int>(M), 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(q_bf16),
        q_s0,
        q_s1,
        weights_in,
        w_in_s0,
        weights_is_f32,
        reinterpret_cast<uint8_t*>(q_fp8_out),
        q_fp8_s0,
        q_fp8_s1,
        reinterpret_cast<float*>(weights_f32_out),
        w_out_s0,
        reinterpret_cast<int32_t*>(topk_indices_out),
        topk_stride,
        topk_tokens,
        weights_scale,
        q_amax_floor,
        M,
        n_heads,
        n_heads_padded
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -5;
#else
#ifdef __CUDACC__
    (void)&sm121_indexer_q_quant_scale_clear_kernel;
#endif
    (void)stream_ptr;
    host_indexer_q_quant_scale_clear(
        reinterpret_cast<const uint16_t*>(q_bf16),
        q_s0,
        q_s1,
        weights_in,
        w_in_s0,
        weights_is_f32,
        reinterpret_cast<uint8_t*>(q_fp8_out),
        q_fp8_s0,
        q_fp8_s1,
        reinterpret_cast<float*>(weights_f32_out),
        w_out_s0,
        reinterpret_cast<int32_t*>(topk_indices_out),
        topk_stride,
        topk_tokens,
        weights_scale,
        q_amax_floor,
        M,
        n_heads,
        n_heads_padded
    );
    return 0;
#endif
}
