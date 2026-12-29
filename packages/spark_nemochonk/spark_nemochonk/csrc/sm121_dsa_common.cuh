// SPDX-License-Identifier: Apache-2.0
// SM121 (GB10) Lossless `0-ULP` DSA Lightning Indexer (`KPool` Multi-Row + `BlockMax-32`)
// and Fixed-`(64, 2)` Segment-Tree Batch-Invariant Sparse MQA Core Math Header.
//
// Architectural Attribution & Lineage:
// - Adapted from Christopher Owen's released SM121 Sparse Attention & Lightning Indexer
//   designs in `christopherowen/spark-ds41f` (Apache-2.0, Copyright 2026 Christopher Owen):
//   1. `packages/spark_ds41/spark_ds41/tilelang/indexer.py` @ `408d19a23`
//   2. `experiments/2026-11-21-decode-indexer-multirow-kpool/README.md` @ `408d19a23`
//      (request-aligned `row_group = 3 / 4` multi-row `KPool` reuse + 1-register
//      `loaded_page` fallback deduplication + 48-SM wave-aligned `144 / 288` CTA grids)
//   3. `experiments/2026-11-21-indexer-blockmax-pruning/README.md` @ `408d19a23`
//      (pigeonhole-exact `BlockMax-32` two-stage pruning via hardware `redux.sync.max.u32`
//      order-preserving keys + deterministic lowest-index tie-breaking radix compaction)
//   4. `packages/spark_ds41/spark_ds41/tilelang/sparse_mla.py` @ `408d19a23` and
//      `one-attention-kernel` (`5a37dc20f` / `9cc6b88bb`): fixed `(BLOCK_I, SEG_CHUNKS)`
//      segment-tree online-softmax reduction folded in deterministic segment order
//      `0, 1, ..., num_segments - 1` across both multi-CTA split-`I` `decode` and
//      single-CTA `extend`, guaranteeing strict `0-ULP` batch invariance across all `M`
//      and uneven `TP` head counts (`BLOCK_H = 16` covering `TP=3` 11 heads & `TP=4` 8 heads).
// - Adapted to Mistral 5 Flash (`mistralai/NemoChonk-Flash-422B-A24B-Preview`, vLLM PR #75326
//   and `getrefined/nemochonk-flash-4x-dgx-spark`):
//   - `MistralLarge5Indexer`: `n_heads = 8` (padded up to `64` supported), `head_dim = 128`,
//     `topk = 2048`, planar paged FP8 cache `[num_pages, page_size, 132]` (`page_size * 128`
//     E4M3FN bytes + `page_size * 4` FP32 or UE8M0x4 scale bytes, arbitrary `page_stride_bytes`).
//   - `MistralSparseMQAAttention`: `head_dim = v_head_dim = 256`, `n_kv_heads = 1`,
//     `fp8_ds_mla` 528-byte rows (`[K0(128) | K1(128) | V0(128) | V1(128) | 4 fp32 scales]`)
//     and `bfloat16` 512-element rows (`[K(256) | V(256)]`).

#ifndef SPARK_NEMOCHONK_SM121_DSA_COMMON_CUH_
#define SPARK_NEMOCHONK_SM121_DSA_COMMON_CUH_

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#if defined(__has_include)
#if __has_include(<cuda_fp8.h>) && __has_include(<cuda_fp16.h>)
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#define DSA_HAS_CUDA_FP8_HEADER 1
#endif
#endif
#ifndef DSA_HAS_CUDA_FP8_HEADER
#define DSA_HAS_CUDA_FP8_HEADER 0
#endif
#define DSA_HD __host__ __device__ __forceinline__
#define DSA_UNROLL _Pragma("unroll")
#else
#define DSA_HAS_CUDA_FP8_HEADER 0
#define DSA_HD static inline
#define DSA_UNROLL
#endif

namespace spark_nemochonk_dsa {

// Mistral 5 Flash DSA Indexer constants:
constexpr int kIndexerHeadDim = 128;
constexpr int kIndexerHeadTile = 8;
constexpr int kIndexerSuperblock = 32;
constexpr int kIndexerBlockMaxThreshold = 32768;
constexpr int kIndexerDefaultTopK = 2048;
constexpr int kIndexerMaxTopK = 4096;
constexpr int kIndexerTopKThreads = 512;
constexpr int kIndexerScoreThreads = 128;
constexpr int kIndexerPrologueMaxM = 64;
constexpr int kIndexerPrologueThreads = 256;
constexpr float kFp8E4M3Max = 448.0f;

// Mistral 5 Flash Sparse MQA fixed `0-ULP` segment-tree constants:
constexpr int kMqaHeadDim = 256;
constexpr int kMqaGroupSize = 128;
constexpr int kMqaFp8RowBytes = 528;
constexpr int kMqaFp8SmemStride = 544;   // 34 * 16B (32-bank conflict-free row stride)
constexpr int kMqaBf16HalfBytes = 512;   // 256 * 2B (K half or V half of 1 row)
constexpr int kMqaBf16SmemStride = 528;  // 33 * 16B (odd 32-bit bank stride -> conflict-free)
constexpr int kMqaBlockH = 16;
constexpr int kMqaBlockI = 64;
constexpr int kMqaSegChunks = 2;
constexpr int kMqaSegmentKeys = kMqaBlockI * kMqaSegChunks;  // 128 keys/segment
constexpr int kMqaCtaThreads = 256;                          // 8 warps x 32 lanes
constexpr int kMqaDefaultDecodeMaxM = 47;                    // M <= 47 -> split-I decode (saturates 48 SMs!), M >= 48 -> extend

// Base-2 <-> natural-log conversion constants matching `vllm.triton_utils` (`LOG2E`, `LOGE2`):
constexpr float kLog2Ef = 1.4426950408889634f;
constexpr float kLogE2f = 0.6931471805599453f;

// Order-preserving uint32 key of IEEE-754 `-INFINITY` (`0xFF800000u -> ~0xFF800000u = 0x007FFFFFu`).
// Every finite float32 value in `[-FLT_MAX, +FLT_MAX]` maps strictly above `kDsaOrdNegInf`.
constexpr uint32_t kDsaOrdNegInf = 0x007FFFFFu;

DSA_HD uint32_t dsa_f32_to_u32(float f) {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(uint32_t));
    return u;
}

DSA_HD float dsa_u32_to_f32(uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

DSA_HD float dsa_neg_inf() {
    return dsa_u32_to_f32(0xFF800000u);
}

DSA_HD float dsa_pos_inf() {
    return dsa_u32_to_f32(0x7F800000u);
}

// Explicit IEEE-754 round-to-nearest-even FP32 operations preventing compiler FMA contraction drift:
DSA_HD float dsa_fadd_rn(float a, float b) {
#if defined(__CUDA_ARCH__)
    return __fadd_rn(a, b);
#else
    return a + b;
#endif
}

DSA_HD float dsa_fsub_rn(float a, float b) {
#if defined(__CUDA_ARCH__)
    return __fsub_rn(a, b);
#else
    return a - b;
#endif
}

DSA_HD float dsa_fmul_rn(float a, float b) {
#if defined(__CUDA_ARCH__)
    return __fmul_rn(a, b);
#else
    return a * b;
#endif
}

DSA_HD float dsa_fdiv_rn(float a, float b) {
#if defined(__CUDA_ARCH__)
    return __fdiv_rn(a, b);
#else
    return a / b;
#endif
}

DSA_HD float dsa_fmaf_rn(float a, float b, float c) {
#if defined(__CUDA_ARCH__)
    return __fmaf_rn(a, b, c);
#else
    return std::fma(a, b, c);
#endif
}

DSA_HD float dsa_fmax(float a, float b) {
#if defined(__CUDA_ARCH__)
    return fmaxf(a, b);
#else
    return (a >= b || std::isnan(b)) ? a : b;
#endif
}

DSA_HD float dsa_exp2f(float x) {
#if defined(__CUDA_ARCH__)
    return exp2f(x);
#else
    return std::exp2(x);
#endif
}

DSA_HD float dsa_log2f(float x) {
#if defined(__CUDA_ARCH__)
    return log2f(x);
#else
    return std::log2(x);
#endif
}

DSA_HD float dsa_fsqrt_rn(float a) {
#if defined(__CUDA_ARCH__)
    return __fsqrt_rn(a);
#else
    return std::sqrt(a);
#endif
}

DSA_HD float dsa_fabs(float a) {
#if defined(__CUDA_ARCH__)
    return fabsf(a);
#else
    return std::fabs(a);
#endif
}

// Exact Mistral 5 Flash `_ue8m0_scale_from_amax` (`vllm/.../nvidia/indexer.py`):
//   amax = maximum(amax, amax_floor)
//   scale = bitcast_f32((bitcast_u32(amax / 448.0f) + 0x007FFFFFu) & 0x7F800000u)
//   quant_scale = (scale == 0.0f) ? 0.0f : (1.0f / scale)
DSA_HD void dsa_ue8m0_scale_from_amax(
    float amax,
    float amax_floor,
    float& out_scale,
    float& out_quant_scale,
    uint32_t& out_scale_bits
) {
    const float eff_amax = dsa_fmax(amax, amax_floor);
    const float raw = dsa_fdiv_rn(eff_amax, kFp8E4M3Max);
    const uint32_t scale_bits = (dsa_f32_to_u32(raw) + 0x007FFFFFu) & 0x7F800000u;
    const float scale = dsa_u32_to_f32(scale_bits);
    out_scale = scale;
    out_quant_scale = (scale == 0.0f) ? 0.0f : dsa_fdiv_rn(1.0f, scale);
    out_scale_bits = scale_bits;
}

// Encode planar 4-byte scale word in `MistralIndexerCache` (FP32 scale or `pack_ue8m0_x4`):
DSA_HD uint32_t dsa_encode_k_scale_word(uint32_t scale_bits, int use_mx_scale) {
    if (use_mx_scale != 0) {
        const uint32_t exp_u8 = (scale_bits >> 23) & 0xFFu;
        return exp_u8 * 0x01010101u;
    }
    return scale_bits;
}

// Exact IEEE-754 round-to-nearest-even + finite-saturating `float32 -> float8_e4m3fn` (`0-ULP`
// parity with `torch.clamp(val, -448.0, 448.0).to(torch.float8_e4m3fn)` & `cvt.rn.satfinite.e4m3x2.f32`).
DSA_HD uint8_t dsa_f32_to_fp8_e4m3fn_rn_sat(float val) {
    const uint32_t raw_bits = dsa_f32_to_u32(val);
    const uint32_t sign = (raw_bits >> 24) & 0x80u;
    const uint32_t abs_bits = raw_bits & 0x7FFFFFFFu;
    if (abs_bits > 0x7F800000u) {
        return static_cast<uint8_t>(sign | 0x7Fu);
    }
    if (abs_bits >= 0x43E00000u) {  // |val| >= 448.0f
        return static_cast<uint8_t>(sign | 0x7Eu);
    }
    if (abs_bits == 0u) {
        return static_cast<uint8_t>(sign);
    }
    const uint32_t f32_exp = (abs_bits >> 23) & 0xFFu;
    const uint32_t f32_mant = abs_bits & 0x7FFFFFu;
    if (f32_exp < 121u) {
        const uint32_t sig = (f32_exp > 0u) ? ((1u << 23) | f32_mant) : (f32_mant << 1);
        const uint32_t shift = 141u - f32_exp;
        if (shift > 25u) {
            return static_cast<uint8_t>(sign);
        }
        uint32_t q = sig >> shift;
        const uint32_t rem = sig & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1u);
        if (rem > half || (rem == half && (q & 1u) != 0u)) {
            ++q;
        }
        return static_cast<uint8_t>(sign | q);
    }
    uint32_t e8 = f32_exp - 120u;
    uint32_t q = f32_mant >> 20;
    const uint32_t rem = f32_mant & 0xFFFFFu;
    if (rem > 0x80000u || (rem == 0x80000u && (q & 1u) != 0u)) {
        ++q;
        if (q == 8u) {
            q = 0u;
            ++e8;
        }
    }
    if (e8 > 15u || (e8 == 15u && q >= 7u)) {
        return static_cast<uint8_t>(sign | 0x7Eu);
    }
    return static_cast<uint8_t>(sign | (e8 << 3) | q);
}

// Exact IEEE-754 round-to-nearest-even binary32 -> bfloat16 matching SM121 `cvt.rn.bf16.f32`.
DSA_HD uint16_t dsa_f32_to_bf16_rn(float f) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && (defined(__NVCC__) || defined(__CUDA__))
    uint16_t out;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(out) : "f"(f));
    return out;
#else
    uint32_t bits = dsa_f32_to_u32(f);
    if ((bits & 0x7FFFFFFFu) <= 0x7F800000u) {
        uint32_t lsb = (bits >> 16) & 1u;
        bits += 0x7FFFu + lsb;
        return static_cast<uint16_t>(bits >> 16);
    }
    return static_cast<uint16_t>((bits >> 16) | 0x0040u);
#endif
}

DSA_HD float dsa_bf16_to_f32(uint16_t b) {
    return dsa_u32_to_f32(static_cast<uint32_t>(b) << 16);
}

DSA_HD float dsa_round_bf16_f32(float f) {
    return dsa_bf16_to_f32(dsa_f32_to_bf16_rn(f));
}

// Exact OCP `float8_e4m3fn` -> IEEE-754 `float32` (0-ULP across all 256 byte values,
// including `0x7F -> 0x7FC00000u` and `0xFF -> 0xFFC00000u` signed quiet NaNs).
// On SM89+ / SM121 (`__CUDA_ARCH__ >= 890`), lowers finite E4M3FN bytes directly to
// hardware `cvt.rn.f16x2.e4m3x2` + `cvt.f32.f16` via `<cuda_fp8.h>`.
DSA_HD float dsa_fp8_e4m3fn_to_f32_sw(uint8_t b) {
    const uint32_t sign = (static_cast<uint32_t>(b) & 0x80u) << 24;
    const uint32_t exp  = (static_cast<uint32_t>(b) >> 3) & 0x0Fu;
    const uint32_t mant = static_cast<uint32_t>(b) & 0x07u;
    if (exp == 15u && mant == 7u) {
        return dsa_u32_to_f32(sign | 0x7FC00000u);
    }
    if (exp == 0u) {
        if (mant == 0u) {
            return dsa_u32_to_f32(sign);
        }
        const float mag = static_cast<float>(mant) * (1.0f / 512.0f);
        return (sign != 0u) ? -mag : mag;
    }
    return dsa_u32_to_f32(sign | ((exp + 120u) << 23) | (mant << 20));
}

DSA_HD float dsa_fp8_e4m3fn_to_f32(uint8_t b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890) && DSA_HAS_CUDA_FP8_HEADER
    if ((b & 0x7Fu) == 0x7Fu) {
        return dsa_u32_to_f32(((static_cast<uint32_t>(b) & 0x80u) << 24) | 0x7FC00000u);
    }
    const __half_raw hr = __nv_cvt_fp8_to_halfraw(
        static_cast<__nv_fp8_storage_t>(b),
        __NV_E4M3
    );
    __half h;
    std::memcpy(&h, &hr, sizeof(h));
    return __half2float(h);
#else
    return dsa_fp8_e4m3fn_to_f32_sw(b);
#endif
}

// Hardware SM89+/SM121 paired `float8_e4m3fn x 2 -> float16x2 -> float32 x 2` (`0-ULP` across all
// 256^2 pairs, with carry-free SWAR NaN guard preserving signed `0x7F`/`0xFF` quiet NaNs).
DSA_HD void dsa_fp8x2_e4m3fn_to_f32x2(uint16_t pair_u16, float& f0, float& f1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890) && DSA_HAS_CUDA_FP8_HEADER
    if ((((static_cast<uint32_t>(pair_u16) & 0x7F7Fu) + 0x0101u) & 0x8080u) == 0u) {
        const __half2_raw h01_raw = __nv_cvt_fp8x2_to_halfraw2(
            static_cast<__nv_fp8x2_storage_t>(pair_u16),
            __NV_E4M3
        );
        __half2 h01;
        std::memcpy(&h01, &h01_raw, sizeof(h01));
        const float2 f01 = __half22float2(h01);
        f0 = f01.x;
        f1 = f01.y;
        return;
    }
#endif
    f0 = dsa_fp8_e4m3fn_to_f32_sw(static_cast<uint8_t>(pair_u16 & 0xFFu));
    f1 = dsa_fp8_e4m3fn_to_f32_sw(static_cast<uint8_t>((pair_u16 >> 8) & 0xFFu));
}

// Vectorized 4-byte OCP `float8_e4m3fn` -> 4x IEEE-754 `float32` (`0-ULP` across all 256^4 words):
// On SM89+ / SM121 (`__CUDA_ARCH__ >= 890`), decodes 4 bytes in `6` hardware instructions
// (`2x cvt.rn.f16x2.e4m3x2` + `4x cvt.f32.f16` vs `56` branchy integer ops = `9x` reduction),
// with a 2-instruction carry-free SWAR NaN check `((packed4 & 0x7F7F7F7Fu) + 0x01010101u) & 0x80808080u`
// preserving exact `0x7F`/`0xFF` NaN sign & payload bits.
DSA_HD void dsa_fp8x4_e4m3fn_to_f32x4(
    uint32_t packed4,
    float& out0,
    float& out1,
    float& out2,
    float& out3
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890) && DSA_HAS_CUDA_FP8_HEADER
    if ((((packed4 & 0x7F7F7F7Fu) + 0x01010101u) & 0x80808080u) == 0u) {
        const __half2_raw h01_raw = __nv_cvt_fp8x2_to_halfraw2(
            static_cast<__nv_fp8x2_storage_t>(packed4 & 0xFFFFu),
            __NV_E4M3
        );
        const __half2_raw h23_raw = __nv_cvt_fp8x2_to_halfraw2(
            static_cast<__nv_fp8x2_storage_t>(packed4 >> 16),
            __NV_E4M3
        );
        __half2 h01, h23;
        std::memcpy(&h01, &h01_raw, sizeof(h01));
        std::memcpy(&h23, &h23_raw, sizeof(h23));
        const float2 f01 = __half22float2(h01);
        const float2 f23 = __half22float2(h23);
        out0 = f01.x;
        out1 = f01.y;
        out2 = f23.x;
        out3 = f23.y;
        return;
    }
#endif
    out0 = dsa_fp8_e4m3fn_to_f32_sw(static_cast<uint8_t>(packed4 & 0xFFu));
    out1 = dsa_fp8_e4m3fn_to_f32_sw(static_cast<uint8_t>((packed4 >> 8) & 0xFFu));
    out2 = dsa_fp8_e4m3fn_to_f32_sw(static_cast<uint8_t>((packed4 >> 16) & 0xFFu));
    out3 = dsa_fp8_e4m3fn_to_f32_sw(static_cast<uint8_t>((packed4 >> 24) & 0xFFu));
}

// Order-preserving bijection over IEEE-754 float32 scores (`-0.0f` and `+0.0f` canonicalized
// to `0x80000000u` so IEEE-equal zeros tie identically and break ties by lowest token index).
DSA_HD uint32_t dsa_f32_to_ord_u32(float s) {
    if (s == 0.0f) {
        return 0x80000000u;
    }
    const uint32_t bits = dsa_f32_to_u32(s);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return kDsaOrdNegInf;
    }
    return (bits & 0x80000000u) ? (~bits) : (bits | 0x80000000u);
}

// Decode planar 4-byte scale word in `MistralIndexerCache` (FP32 scale or packed UE8M0x4):
DSA_HD float dsa_decode_k_scale(uint32_t raw_word, int use_mx_scale) {
    if (use_mx_scale != 0) {
        return dsa_u32_to_f32((raw_word & 0xFFu) << 23);
    }
    return dsa_u32_to_f32(raw_word);
}

// Resolve `(batch_row, causal_seq_len)` for query row `global_row` across:
// 1. Flattened decode (`row_to_batch == nullptr && cu_seq_lens == nullptr && batch_group_div <= 1`)
// 2. Unflattened 2D `[B, next_n]` decode (`batch_group_div == next_n`)
// 3. Explicit `row_to_batch` mapping
// 4. Prefill chunk (`cu_seq_lens [num_reqs + 1]`, `cu_seqlen_ks [M]`, `cu_seqlen_ke [M]`) via
//    upper-bound binary search (`O(log num_reqs)`, zero KV gather copy!).
DSA_HD void dsa_resolve_row_meta(
    int global_row,
    const int32_t* seq_lens,
    const int32_t* row_to_batch,
    int batch_group_div,
    const int32_t* cu_seq_lens,
    int num_reqs,
    const int32_t* cu_seqlen_ks,
    const int32_t* cu_seqlen_ke,
    int max_width,
    int& out_batch_row,
    int& out_extent
) {
    if (cu_seq_lens != nullptr && cu_seqlen_ks != nullptr && cu_seqlen_ke != nullptr) {
        const int ks = cu_seqlen_ks[global_row];
        const int ke = cu_seqlen_ke[global_row];
        int ext = ke - ks;
        if (ext <= 0 || num_reqs <= 0) {
            out_batch_row = 0;
            out_extent = 0;
            return;
        }
        if (ext > max_width) ext = max_width;
        int lo = 0;
        int hi = num_reqs;
        while (lo + 1 < hi) {
            const int mid = (lo + hi) >> 1;
            if (cu_seq_lens[mid] <= ks) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        out_batch_row = lo;
        out_extent = ext;
        return;
    }

    int ext = (seq_lens != nullptr) ? seq_lens[global_row] : 0;
    if (ext < 0) ext = 0;
    if (ext > max_width) ext = max_width;
    out_extent = ext;

    if (row_to_batch != nullptr) {
        out_batch_row = row_to_batch[global_row];
    } else if (batch_group_div > 1) {
        out_batch_row = global_row / batch_group_div;
    } else {
        out_batch_row = global_row;
    }
}

// Exact deterministic 8-head indexer score combine matching the 4-warp pair reduction:
// Warp `w in 0..3` sums heads `(2*w, 2*w+1)`: `pair_w = relu(dot_{2w}) * w_{2w} + relu(dot_{2w+1}) * w_{2w+1}`,
// then reduces `((pair_0 + pair_1) + (pair_2 + pair_3))` (summed over 8-head blocks if `h_q > 8`),
// and scales once by `k_scale`.
DSA_HD float dsa_indexer_relu_weighted(float dot, float w) {
    const float r = (dot > 0.0f) ? dot : 0.0f;
    return dsa_fmul_rn(r, w);
}

DSA_HD float dsa_indexer_tree_sum4(float p0, float p1, float p2, float p3) {
    return dsa_fadd_rn(dsa_fadd_rn(p0, p1), dsa_fadd_rn(p2, p3));
}

// Exact `0-ULP` segment fold step used identically in `extend` and `decode_merge`:
DSA_HD void dsa_mqa_fold_segment_8(
    float& M_acc,
    float& L_acc,
    float O_acc[8],
    float m_seg,
    float l_seg,
    const float O_seg[8]
) {
    const float ninf = dsa_neg_inf();
    if (m_seg == ninf || !(l_seg > 0.0f)) {
        return;
    }
    if (M_acc == ninf) {
        M_acc = m_seg;
        L_acc = l_seg;
        DSA_UNROLL
        for (int v = 0; v < 8; ++v) {
            O_acc[v] = O_seg[v];
        }
        return;
    }
    const float M_new = dsa_fmax(M_acc, m_seg);
    const float a = dsa_exp2f(dsa_fsub_rn(M_acc, M_new));
    const float b = dsa_exp2f(dsa_fsub_rn(m_seg, M_new));
    L_acc = dsa_fmaf_rn(l_seg, b, dsa_fmul_rn(L_acc, a));
    M_acc = M_new;
    DSA_UNROLL
    for (int v = 0; v < 8; ++v) {
        O_acc[v] = dsa_fmaf_rn(O_seg[v], b, dsa_fmul_rn(O_acc[v], a));
    }
}

// Exact `0-ULP` final normalization -> BF16 RNE output + natural-log `lse` (`+inf` when empty) & `max_logits`:
DSA_HD void dsa_mqa_finalize_8(
    float M_acc,
    float L_acc,
    const float O_acc[8],
    uint16_t out_bf16[8],
    float& out_max_logit,
    float& out_lse
) {
    const float ninf = dsa_neg_inf();
    if (L_acc > 0.0f && M_acc != ninf) {
        DSA_UNROLL
        for (int v = 0; v < 8; ++v) {
            out_bf16[v] = dsa_f32_to_bf16_rn(dsa_fdiv_rn(O_acc[v], L_acc));
        }
        out_lse = dsa_fmul_rn(dsa_fadd_rn(M_acc, dsa_log2f(L_acc)), kLogE2f);
        out_max_logit = dsa_fmul_rn(M_acc, kLogE2f);
    } else {
        DSA_UNROLL
        for (int v = 0; v < 8; ++v) {
            out_bf16[v] = 0u;
        }
        out_lse = dsa_pos_inf();  // +inf on empty rows matching MLADCPManager
        out_max_logit = ninf;
    }
}

}  // namespace spark_nemochonk_dsa

#endif  // SPARK_NEMOCHONK_SM121_DSA_COMMON_CUH_
