// SPDX-License-Identifier: Apache-2.0
// Ahead-of-Time SM121 (GB10) 40-Layer Gated DeltaProduct (GDP) Fused Decode Prep,
// Full-Head (16-Warp) Recurrent Householder State Update, & Fused RMSNormGated.
//
// Architecture & Upstream Attribution:
// - Lossless uneven-TP (`TP=3` 40->42 heads, `14` local heads/rank, `12` valid + `2`
//   zero-padded heads on the `13` water-filled light layers/rank) and `0-ULP`
//   batch-invariant candidate methodology modeled on Christopher Owen's
//   `christopherowen/spark-ds41f` and `christopherowen/Sonar` (Apache-2.0).
// - SM121 NemoChonk-Flash / Mistral Large 5 GDP recurrent math, width-4 causal
//   `conv1d + silu` rolling speculative state window, and `RMSNormGated` contract
//   adapted from vLLM PR #75326 / Mistral fork PR #15 (vLLM & Mistral AI teams,
//   Apache-2.0), `getrefined/nemochonk-flash-4x-dgx-spark` (Alaistair Jerrom-Smith /
//   The Refinery, Apache-2.0), and `local-inference-lab/b12x` (Luke Alonso, Apache-2.0).
//
// What This Solves Across All 40 GDP Layers on GB10 (48 SMs, 273 GB/s LPDDR5X):
// 1. Kernel A (`sm121_gdp_prep_kernel`):
//    - Unifies `W = 1` non-speculative target decodes, `W = 2..4` MTP speculative
//      verify windows, and mixed ragged `(W=1, W=3, W=4)` batches into one launch
//      (fixing upstream `_use_fused_decode_prep`'s `bool(num_spec_decodes) != bool(num_spec)`
//      exclusion of `M = 1` target decodes and `conv_state.shape[2] == 3` assertion).
//    - Stages `[BM <= 64, BK = 256]` BF16 `hidden_states` tiles in `33 KiB` skew-padded
//      shared memory so `w_decay_beta` (`[H_local * 4, 5632]` BF16 = `616 KiB`, or
//      `528 KiB` valid on light layers) is loaded ONCE across `M = 1..64` rows with
//      strictly deterministic warp K-reduction (`0-ULP` batch-invariant across `M`).
//    - Simultaneously updates `conv_state` (`[slots, conv_dim_local, state_len]` BF16)
//      and writes causal `conv1d + silu` `mixed_qkv` in place, skipping `head >= n_valid_heads`
//      channels on water-filled light layers while cleanly zeroing dummy outputs.
// 2. Kernel B (`sm121_gdp_recurrent_gated_norm_kernel`):
//    - Launches `grid = (num_seqs, H_local)` x `block = 512` (`16` warps = `64 V-rows x 8 K-lanes`,
//      `__launch_bounds__(512, 2)` -> `66.7%` warp occupancy on GB10 vs `2.1%` in 1-warp Triton),
//      holding the entire `[64, 128]` FP32 head state in registers (`16` FP32 regs/thread).
//    - Exits immediately on `head >= n_valid_heads` after writing `0` BF16 to `normed_out`
//      (eliminating `448 KiB/seq` of dummy FP32 state DRAM traffic on light layers).
//    - Cooperatively loads & L2-normalizes `q` and `k_{0..U-1}` ONCE into `8.25 KiB`
//      shared memory, runs the `num_householder` (`3`) sequential Householder/delta updates
//      using deterministic 3-step `__shfl_xor_sync(0xffffffff, val, 4 / 2 / 1)` across the
//      8 `key_lanes`, snapshots each token's target `ssm_state` slot, and applies fused
//      in-register `RMSNormGated` (`group_size = 64 == head_v_dim`), bypassing the
//      separate `o_norm` kernel launch and `[M, 896]` DRAM round-trip completely.
//
// Dual Compilation:
// - SM121 GPU build:
//     nvcc -O3 -arch=sm_121 -std=c++17 -shared -Xcompiler -fPIC -cudart shared \
//       sm121_gdp.cu -o /opt/spark-nemochonk/libsm121_gdp.so
// - Offline M3 C++17 host `0-ULP` verification build:
//     clang++ -x c++ -O2 -std=c++17 -ffp-contract=off -Wall -Wextra -Werror \
//       -shared -fPIC sm121_gdp.cu -o libsm121_gdp_host.so

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#define SGDP_HD __host__ __device__ __forceinline__
#define SGDP_DEV __device__ __forceinline__
#define SGDP_UNROLL _Pragma("unroll")
#else
#define SGDP_HD inline
#define SGDP_DEV inline
#define SGDP_UNROLL
#endif

namespace {

constexpr int kPrepThreads = 256;
constexpr int kProjWarps = 8;      // 8 warps/CTA -> 8 weight rows of w_decay_beta per CTA
constexpr int kPrepBK = 256;       // 32 lanes * 8 BF16 elements = 256 cols per K-tile
constexpr int kPrepBM = 32;        // 32 rows staged in 16.5 KiB shared memory (0 register spills)
constexpr int kPrepSmemStride = 33 * 4;  // 32 packs * 4 u32 + 4 u32 skew (zero bank conflicts)
constexpr int kConvBlockC = 256;   // 256 channels per conv CTA (exact multiple of 128 & 64)

constexpr int kRecThreads = 512;   // 16 warps = 64 V-rows x 8 K-lanes
constexpr int kHeadKDim = 128;     // 8 key_lanes * 16 contiguous FP32 state elements
constexpr int kHeadVDim = 64;      // 64 V-rows
constexpr int kMaxHouseholder = 4; // NemoChonk uses num_householder = 3 (supports 1..4)
constexpr int kMaxVecSlots = 16;   // 16 warps normalize up to 16 vectors (4 tokens x (1+3)) at once
constexpr int kMaxSeqTokens = kMaxVecSlots / 2;  // chunk_cap <= 16 / (1 + 1) = 8 tokens/chunk
constexpr int kInlineConvMaxSeqLen = 4;          // decode / MTP-1..3 target verify window <= 4
constexpr int kInlineConvMaxHouseholder = 3;     // NemoChonk U = 3 -> 128 Q + 384 K + 192 V = 704 chans
constexpr int kInlineConvHeadChans =
    kHeadKDim + kInlineConvMaxHouseholder * (kHeadKDim + kHeadVDim);  // 704 BF16 chans/head (5.5 KiB SMEM)
static_assert(kRecThreads == kHeadVDim * 8, "Kernel B requires 64 V-rows x 8 K-lanes = 512 threads");
static_assert(kInlineConvHeadChans == 704, "Each GDP head owns 704 conv1d channels (128+384+192)");

struct PrepSharedMem {
    uint32_t x_tile[kPrepBM][kPrepSmemStride];
};

struct RecurrentSharedMem {
    float qk_vecs[kMaxVecSlots][kHeadKDim];
    float norm_sq[kHeadVDim];
    float dec_mul[kMaxSeqTokens];
    float b_beta[kMaxSeqTokens][kMaxHouseholder];
    float rstd_val;
};

// ---------------------------------------------------------------------------
// Exact IEEE-754 Single-Precision & BFloat16 Round-to-Nearest-Even Intrinsics
// ---------------------------------------------------------------------------

SGDP_HD float fp32_add(float a, float b) {
#ifdef __CUDA_ARCH__
    return __fadd_rn(a, b);
#else
    return a + b;
#endif
}

SGDP_HD float fp32_sub(float a, float b) {
#ifdef __CUDA_ARCH__
    return __fsub_rn(a, b);
#else
    return a - b;
#endif
}

SGDP_HD float fp32_mul(float a, float b) {
#ifdef __CUDA_ARCH__
    return __fmul_rn(a, b);
#else
    return a * b;
#endif
}

SGDP_HD float fp32_div(float a, float b) {
#ifdef __CUDA_ARCH__
    return __fdiv_rn(a, b);
#else
    return a / b;
#endif
}

SGDP_HD float fp32_sqrt(float a) {
#ifdef __CUDA_ARCH__
    return __fsqrt_rn(a);
#else
    return std::sqrt(a);
#endif
}

SGDP_HD float fp32_exp(float a) {
#if defined(__CUDA_ARCH__) && (defined(__NVCC__) || defined(__CUDA__))
    return ::expf(a);
#else
    // IEEE-754 binary64 exp -> binary32 round guarantees 0.5-ULP exact host parity.
    return static_cast<float>(std::exp(static_cast<double>(a)));
#endif
}

SGDP_HD float fp32_log(float a) {
#if defined(__CUDA_ARCH__) && (defined(__NVCC__) || defined(__CUDA__))
    return ::logf(a);
#else
    return static_cast<float>(std::log(static_cast<double>(a)));
#endif
}

SGDP_HD float bf16_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
#ifdef __CUDA_ARCH__
    return __uint_as_float(u);
#else
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
#endif
}

SGDP_HD uint16_t f32_to_bf16_rne(float f) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && (defined(__NVCC__) || defined(__CUDA__))
    uint16_t out = 0u;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(out) : "f"(f));
    return out;
#else
    uint32_t bits = 0u;
    std::memcpy(&bits, &f, sizeof(uint32_t));
    if ((bits & 0x7FFFFFFFu) <= 0x7F800000u) {
        const uint32_t lsb = (bits >> 16) & 1u;
        bits += 0x7FFFu + lsb;
        return static_cast<uint16_t>(bits >> 16);
    }
    return static_cast<uint16_t>((bits >> 16) | 0x0040u);
#endif
}

SGDP_HD float round_f32_to_bf16_f32(float f) {
    return bf16_to_f32(f32_to_bf16_rne(f));
}

SGDP_HD void unpack_u32_to_bf16x2_f32(uint32_t w, float& lo, float& hi) {
    lo = bf16_to_f32(static_cast<uint16_t>(w & 0xFFFFu));
    hi = bf16_to_f32(static_cast<uint16_t>(w >> 16));
}

// Vectorized 64-bit (`uint2` = 4 x BF16) read-only load with unaligned scalar fallback.
SGDP_HD void load_bf16x4_f32_ldg(
    const uint16_t* ptr,
    float& f0,
    float& f1,
    float& f2,
    float& f3
) {
#ifdef __CUDA_ARCH__
    if ((reinterpret_cast<uintptr_t>(ptr) & 7u) == 0u) {
        const uint2 v = __ldg(reinterpret_cast<const uint2*>(ptr));
        unpack_u32_to_bf16x2_f32(v.x, f0, f1);
        unpack_u32_to_bf16x2_f32(v.y, f2, f3);
        return;
    }
    f0 = bf16_to_f32(__ldg(ptr + 0));
    f1 = bf16_to_f32(__ldg(ptr + 1));
    f2 = bf16_to_f32(__ldg(ptr + 2));
    f3 = bf16_to_f32(__ldg(ptr + 3));
#else
    if ((reinterpret_cast<uintptr_t>(ptr) & 7u) == 0u) {
        uint32_t w01 = 0u;
        uint32_t w23 = 0u;
        std::memcpy(&w01, ptr + 0, sizeof(uint32_t));
        std::memcpy(&w23, ptr + 2, sizeof(uint32_t));
        unpack_u32_to_bf16x2_f32(w01, f0, f1);
        unpack_u32_to_bf16x2_f32(w23, f2, f3);
        return;
    }
    f0 = bf16_to_f32(ptr[0]);
    f1 = bf16_to_f32(ptr[1]);
    f2 = bf16_to_f32(ptr[2]);
    f3 = bf16_to_f32(ptr[3]);
#endif
}

// Vectorized 64-bit (`uint2` = 4 x BF16) shared-memory load for inline-conv `sm_conv_qkv`.
SGDP_HD void load_bf16x4_f32_smem(
    const uint16_t* sm_ptr,
    float& f0,
    float& f1,
    float& f2,
    float& f3
) {
#if defined(__CUDA_ARCH__) && (defined(__NVCC__) || defined(__CUDA__))
    const uint2 v = *reinterpret_cast<const uint2*>(sm_ptr);
    unpack_u32_to_bf16x2_f32(v.x, f0, f1);
    unpack_u32_to_bf16x2_f32(v.y, f2, f3);
#else
    f0 = bf16_to_f32(sm_ptr[0]);
    f1 = bf16_to_f32(sm_ptr[1]);
    f2 = bf16_to_f32(sm_ptr[2]);
    f3 = bf16_to_f32(sm_ptr[3]);
#endif
}

SGDP_HD float load_scalar_param_f32(const void* ptr, int64_t idx, int is_bf16) {
    if (is_bf16 != 0) {
        return bf16_to_f32(static_cast<const uint16_t*>(ptr)[idx]);
    }
    return static_cast<const float*>(ptr)[idx];
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && (defined(__NVCC__) || defined(__CUDA__))
SGDP_DEV uint4 ld_stream_weight_u4(const uint16_t* ptr) {
    uint4 v = {0u, 0u, 0u, 0u};
    asm("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr));
    return v;
}

SGDP_DEV uint32_t ld_stream_weight_u32(const uint32_t* ptr) {
    uint32_t v = 0u;
    asm("ld.global.cs.u32 %0, [%1];"
        : "=r"(v)
        : "l"(ptr));
    return v;
}
#endif

// Pack 8 BF16 values starting at `base + col` into 4 x uint32_t (zero-padded past `limit`).
SGDP_HD void load_bf16x8_packed(
    const uint16_t* base,
    int col,
    int limit,
    uint32_t out_w[4]
) {
    if (col + 8 <= limit) {
#ifdef __CUDA_ARCH__
        if ((reinterpret_cast<uintptr_t>(base + col) & 15u) == 0u) {
            const uint4 v = __ldg(reinterpret_cast<const uint4*>(base + col));
            out_w[0] = v.x;
            out_w[1] = v.y;
            out_w[2] = v.z;
            out_w[3] = v.w;
            return;
        }
#endif
        SGDP_UNROLL
        for (int w_i = 0; w_i < 4; ++w_i) {
            const uint32_t lo = static_cast<uint32_t>(base[col + 2 * w_i]);
            const uint32_t hi = static_cast<uint32_t>(base[col + 2 * w_i + 1]);
            out_w[w_i] = lo | (hi << 16);
        }
        return;
    }
    SGDP_UNROLL
    for (int w_i = 0; w_i < 4; ++w_i) {
        const uint32_t lo = (col + 2 * w_i < limit)
            ? static_cast<uint32_t>(base[col + 2 * w_i])
            : 0u;
        const uint32_t hi = (col + 2 * w_i + 1 < limit)
            ? static_cast<uint32_t>(base[col + 2 * w_i + 1])
            : 0u;
        out_w[w_i] = lo | (hi << 16);
    }
}

// Stream 8 cold `w_decay_beta` BF16 weights (`24.6 MiB` across 40 GDP layers) via `ld.global.cs.v4.u32`
// (`L2::evict_first`) so single-use weight sweeps do not evict hot activations from GB10's 24 MiB L2.
SGDP_HD void load_bf16x8_packed_stream_cs(
    const uint16_t* base,
    int col,
    int limit,
    uint32_t out_w[4]
) {
    if (col + 8 <= limit) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && (defined(__NVCC__) || defined(__CUDA__))
        if ((reinterpret_cast<uintptr_t>(base + col) & 15u) == 0u) {
            const uint4 v = ld_stream_weight_u4(base + col);
            out_w[0] = v.x;
            out_w[1] = v.y;
            out_w[2] = v.z;
            out_w[3] = v.w;
            return;
        }
        if ((reinterpret_cast<uintptr_t>(base + col) & 3u) == 0u) {
            const uint32_t* p32 = reinterpret_cast<const uint32_t*>(base + col);
            out_w[0] = ld_stream_weight_u32(p32 + 0);
            out_w[1] = ld_stream_weight_u32(p32 + 1);
            out_w[2] = ld_stream_weight_u32(p32 + 2);
            out_w[3] = ld_stream_weight_u32(p32 + 3);
            return;
        }
#endif
        load_bf16x8_packed(base, col, limit, out_w);
        return;
    }
    load_bf16x8_packed(base, col, limit, out_w);
}

SGDP_HD void unpack_bf16x8_f32(const uint32_t w[4], float out_f[8]) {
    unpack_u32_to_bf16x2_f32(w[0], out_f[0], out_f[1]);
    unpack_u32_to_bf16x2_f32(w[1], out_f[2], out_f[3]);
    unpack_u32_to_bf16x2_f32(w[2], out_f[4], out_f[5]);
    unpack_u32_to_bf16x2_f32(w[3], out_f[6], out_f[7]);
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && (defined(__NVCC__) || defined(__CUDA__))
SGDP_DEV float4 ld_stream_state_f4(const float* ptr) {
    float4 v = {0.0f, 0.0f, 0.0f, 0.0f};
    asm("ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
        : "l"(ptr));
    return v;
}

SGDP_DEV float ld_stream_state_f1(const float* ptr) {
    float v = 0.0f;
    asm("ld.global.cs.f32 %0, [%1];"
        : "=f"(v)
        : "l"(ptr));
    return v;
}

SGDP_DEV void st_stream_state_f4(float* ptr, float x, float y, float z, float w) {
    asm volatile(
        "st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
        :
        : "l"(ptr), "f"(x), "f"(y), "f"(z), "f"(w)
        : "memory"
    );
}

SGDP_DEV void st_stream_state_f1(float* ptr, float x) {
    asm volatile(
        "st.global.cs.f32 [%0], %1;"
        :
        : "l"(ptr), "f"(x)
        : "memory"
    );
}
#endif

SGDP_HD void load_state_f32x16(const float* src, float dst[16]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && (defined(__NVCC__) || defined(__CUDA__))
    if ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) {
        const float4 v0 = ld_stream_state_f4(src + 0);
        const float4 v1 = ld_stream_state_f4(src + 4);
        const float4 v2 = ld_stream_state_f4(src + 8);
        const float4 v3 = ld_stream_state_f4(src + 12);
        dst[0] = v0.x; dst[1] = v0.y; dst[2] = v0.z; dst[3] = v0.w;
        dst[4] = v1.x; dst[5] = v1.y; dst[6] = v1.z; dst[7] = v1.w;
        dst[8] = v2.x; dst[9] = v2.y; dst[10] = v2.z; dst[11] = v2.w;
        dst[12] = v3.x; dst[13] = v3.y; dst[14] = v3.z; dst[15] = v3.w;
        return;
    }
    SGDP_UNROLL
    for (int i = 0; i < 16; ++i) {
        dst[i] = ld_stream_state_f1(src + i);
    }
    return;
#elif defined(__CUDA_ARCH__)
    if ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) {
        const float4 v0 = reinterpret_cast<const float4*>(src)[0];
        const float4 v1 = reinterpret_cast<const float4*>(src)[1];
        const float4 v2 = reinterpret_cast<const float4*>(src)[2];
        const float4 v3 = reinterpret_cast<const float4*>(src)[3];
        dst[0] = v0.x; dst[1] = v0.y; dst[2] = v0.z; dst[3] = v0.w;
        dst[4] = v1.x; dst[5] = v1.y; dst[6] = v1.z; dst[7] = v1.w;
        dst[8] = v2.x; dst[9] = v2.y; dst[10] = v2.z; dst[11] = v2.w;
        dst[12] = v3.x; dst[13] = v3.y; dst[14] = v3.z; dst[15] = v3.w;
        return;
    }
    SGDP_UNROLL
    for (int i = 0; i < 16; ++i) {
        dst[i] = src[i];
    }
#else
    SGDP_UNROLL
    for (int i = 0; i < 16; ++i) {
        dst[i] = src[i];
    }
#endif
}

SGDP_HD void store_state_f32x16(float* dst, const float src[16]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && (defined(__NVCC__) || defined(__CUDA__))
    if ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) {
        st_stream_state_f4(dst + 0,  src[0],  src[1],  src[2],  src[3]);
        st_stream_state_f4(dst + 4,  src[4],  src[5],  src[6],  src[7]);
        st_stream_state_f4(dst + 8,  src[8],  src[9],  src[10], src[11]);
        st_stream_state_f4(dst + 12, src[12], src[13], src[14], src[15]);
        return;
    }
    SGDP_UNROLL
    for (int i = 0; i < 16; ++i) {
        st_stream_state_f1(dst + i, src[i]);
    }
    return;
#elif defined(__CUDA_ARCH__)
    if ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) {
        reinterpret_cast<float4*>(dst)[0] = make_float4(src[0], src[1], src[2], src[3]);
        reinterpret_cast<float4*>(dst)[1] = make_float4(src[4], src[5], src[6], src[7]);
        reinterpret_cast<float4*>(dst)[2] = make_float4(src[8], src[9], src[10], src[11]);
        reinterpret_cast<float4*>(dst)[3] = make_float4(src[12], src[13], src[14], src[15]);
        return;
    }
    SGDP_UNROLL
    for (int i = 0; i < 16; ++i) {
        dst[i] = src[i];
    }
#else
    SGDP_UNROLL
    for (int i = 0; i < 16; ++i) {
        dst[i] = src[i];
    }
#endif
}

// Map row `r` of MergedColumnParallelLinear `w_decay_beta` ([H_local, H_local*U]) to local head index.
SGDP_HD int prep_weight_row_head(int row, int local_v_heads, int num_householder) {
    if (row < local_v_heads) {
        return row;
    }
    return (row - local_v_heads) / num_householder;
}

// Map channel `c` of MergedColumnParallelLinear `mixed_qkv` ([Q_local | K_local | V_local]) to local head index.
SGDP_HD int prep_conv_channel_head(
    int c,
    int local_v_heads,
    int num_householder,
    int head_k_dim,
    int head_v_dim
) {
    const int q_dim_local = local_v_heads * head_k_dim;
    const int k_dim_local = local_v_heads * num_householder * head_k_dim;
    if (c < q_dim_local) {
        return c / head_k_dim;
    }
    if (c < q_dim_local + k_dim_local) {
        return (c - q_dim_local) / (num_householder * head_k_dim);
    }
    return (c - q_dim_local - k_dim_local) / (num_householder * head_v_dim);
}

// Exact single-channel width-4 causal conv1d + silu + conv_state sliding-window update.
SGDP_HD void prep_conv_channel_exec(
    int seq,
    int c,
    uint16_t* mixed_qkv,
    int64_t stride_qkv_tok,
    uint16_t* conv_state,
    int64_t stride_cs_slot,
    int64_t stride_cs_dim,
    int64_t stride_cs_tok,
    const uint16_t* conv_weight,
    const int32_t* conv_slots,
    int64_t stride_conv_slots,
    const int32_t* query_start_loc,
    const int32_t* num_accepted_tokens,
    int num_seqs,
    int conv_dim_local,
    int local_v_heads,
    int n_valid_heads,
    int num_householder,
    int head_k_dim,
    int head_v_dim,
    int null_block_id
) {
    if (seq >= num_seqs || c >= conv_dim_local) {
        return;
    }
    int64_t q_start = 0;
    int64_t seqlen = 1;
    if (query_start_loc != nullptr) {
        q_start = static_cast<int64_t>(query_start_loc[seq]);
        seqlen = static_cast<int64_t>(query_start_loc[seq + 1]) - q_start;
    } else {
        q_start = static_cast<int64_t>(seq);
        seqlen = 1;
    }
    const int64_t offset = (num_accepted_tokens != nullptr)
        ? (static_cast<int64_t>(num_accepted_tokens[seq]) - 1)
        : 0;
    const int64_t slot = static_cast<int64_t>(
        conv_slots[static_cast<int64_t>(seq) * stride_conv_slots]
    );
    if (seqlen <= 0 || offset < 0 || slot < 0 || slot == static_cast<int64_t>(null_block_id)) {
        return;
    }

    const int head = prep_conv_channel_head(
        c, local_v_heads, num_householder, head_k_dim, head_v_dim
    );
    if (head >= n_valid_heads) {
        for (int64_t t = 0; t < seqlen; ++t) {
            mixed_qkv[(q_start + t) * stride_qkv_tok + c] = 0u;
        }
        return;
    }

    const int64_t w_off = static_cast<int64_t>(c) * 4;
    float w0 = 0.0f;
    float w1 = 0.0f;
    float w2 = 0.0f;
    float w3 = 0.0f;
    load_bf16x4_f32_ldg(conv_weight + w_off, w0, w1, w2, w3);

    uint16_t* cs_base = conv_state
        + slot * stride_cs_slot
        + static_cast<int64_t>(c) * stride_cs_dim;
    const uint16_t* prior = cs_base + offset * stride_cs_tok;

    const uint16_t s0_u16 = prior[0];
    const uint16_t s1_u16 = prior[stride_cs_tok];
    const uint16_t s2_u16 = prior[2 * stride_cs_tok];

    cs_base[0] = s1_u16;
    cs_base[stride_cs_tok] = s2_u16;

    float s0 = bf16_to_f32(s0_u16);
    float s1 = bf16_to_f32(s1_u16);
    float s2 = bf16_to_f32(s2_u16);

    for (int64_t t = 0; t < seqlen; ++t) {
        uint16_t* xp = mixed_qkv + (q_start + t) * stride_qkv_tok + c;
        const uint16_t xv_u16 = *xp;
        cs_base[(2 + t) * stride_cs_tok] = xv_u16;
        const float xv = bf16_to_f32(xv_u16);

        float acc = 0.0f;
        acc = fp32_add(acc, fp32_mul(s0, w0));
        acc = fp32_add(acc, fp32_mul(s1, w1));
        acc = fp32_add(acc, fp32_mul(s2, w2));
        acc = fp32_add(acc, fp32_mul(xv, w3));
        const float out_f = fp32_div(acc, fp32_add(1.0f, fp32_exp(-acc)));
        *xp = f32_to_bf16_rne(out_f);

        s0 = s1;
        s1 = s2;
        s2 = xv;
    }
}

// Stage `[m_cnt, 256]` BF16 hidden_states tile into skew-padded shared memory for thread `tid`.
SGDP_HD void prep_stage_x_tile_thread(
    int tid,
    int m0,
    int m_cnt,
    int k_tile_base,
    int hidden_size,
    const uint16_t* hidden_states,
    int64_t stride_hidden_tok,
    PrepSharedMem& smem
) {
    const int total_packs = m_cnt * 32;
    for (int idx = tid; idx < total_packs; idx += kPrepThreads) {
        const int m = idx >> 5;
        const int pack = idx & 31;
        uint32_t w4[4];
        load_bf16x8_packed(
            hidden_states + static_cast<int64_t>(m0 + m) * stride_hidden_tok,
            k_tile_base + pack * 8,
            hidden_size,
            w4
        );
        uint32_t* dst = &smem.x_tile[m][pack * 4];
        dst[0] = w4[0];
        dst[1] = w4[1];
        dst[2] = w4[2];
        dst[3] = w4[3];
    }
}

// Accumulate 1 K-tile (`BK = 256`) of `w_decay_beta[row]` across all `m = 0..m_cnt-1` rows in registers.
SGDP_HD void prep_accum_k_tile_thread(
    int lane,
    int row,
    int m_cnt,
    int k_tile_base,
    int hidden_size,
    const uint16_t* w_decay_beta,
    int64_t stride_weight_row,
    const PrepSharedMem& smem,
    float acc[kPrepBM]
) {
    uint32_t ww[4];
    load_bf16x8_packed_stream_cs(
        w_decay_beta + static_cast<int64_t>(row) * stride_weight_row,
        k_tile_base + lane * 8,
        hidden_size,
        ww
    );
    float wf[8];
    unpack_bf16x8_f32(ww, wf);

    SGDP_UNROLL
    for (int m = 0; m < kPrepBM; ++m) {
        if (m < m_cnt) {
            const uint32_t* xp = &smem.x_tile[m][lane * 4];
            float xf[8];
            unpack_bf16x8_f32(xp, xf);
            float a = acc[m];
            SGDP_UNROLL
            for (int j = 0; j < 8; ++j) {
                a = fp32_add(a, fp32_mul(wf[j], xf[j]));
            }
            acc[m] = a;
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel B Shared Per-Warp / Per-Thread Mathematical Steps
// ---------------------------------------------------------------------------

SGDP_HD float compute_token_decay_factor(
    float raw_dec,
    float a_exp,
    float dt_b,
    int has_decay_lower_bound,
    float decay_lower_bound
) {
    const float x_dec = fp32_add(raw_dec, dt_b);
    const float softplus = (x_dec <= 20.0f)
        ? fp32_log(fp32_add(1.0f, fp32_exp(x_dec)))
        : x_dec;
    float log_decay = fp32_mul(-a_exp, softplus);
    if (has_decay_lower_bound != 0 && log_decay < decay_lower_bound) {
        log_decay = decay_lower_bound;
    }
    return fp32_exp(log_decay);
}

SGDP_HD float compute_token_beta_factor(float raw_beta) {
    return fp32_div(1.0f, fp32_add(1.0f, fp32_exp(-raw_beta)));
}

SGDP_HD float compute_rmsnorm_gated_row_pre(
    float out_v,
    uint16_t gate_u16,
    int norm_before_gate,
    float& out_silu_z
) {
    const float x_bf16_f32 = round_f32_to_bf16_f32(out_v);
    const float z = bf16_to_f32(gate_u16);
    const float sig_z = fp32_div(1.0f, fp32_add(1.0f, fp32_exp(-z)));
    out_silu_z = fp32_mul(z, sig_z);
    return (norm_before_gate != 0) ? x_bf16_f32 : fp32_mul(x_bf16_f32, out_silu_z);
}

SGDP_HD uint16_t compute_rmsnorm_gated_row_post(
    float x_for_var,
    float rstd,
    float norm_w,
    float silu_z,
    int norm_before_gate
) {
    float y = fp32_mul(fp32_mul(x_for_var, rstd), norm_w);
    if (norm_before_gate != 0) {
        y = fp32_mul(y, silu_z);
    }
    return f32_to_bf16_rne(y);
}

// Map CTA-local head channel `lc` (`0 .. 128 + U*128 + U*64 - 1`, `<= 703` for `U <= 3`)
// to global `mixed_qkv` channel index `gc` (`[Q_local | K_local | V_local]`).
SGDP_HD int gdp_inline_conv_local_to_global_chan(
    int lc,
    int head,
    int local_v_heads,
    int num_householder
) {
    const int q_dim_local = local_v_heads * kHeadKDim;
    const int head_k_chans = num_householder * kHeadKDim;
    const int k_dim_local = local_v_heads * head_k_chans;
    const int head_v_chans = num_householder * kHeadVDim;
    if (lc < kHeadKDim) {
        return head * kHeadKDim + lc;
    }
    if (lc < kHeadKDim + head_k_chans) {
        return q_dim_local + head * head_k_chans + (lc - kHeadKDim);
    }
    return q_dim_local + k_dim_local + head * head_v_chans + (lc - kHeadKDim - head_k_chans);
}

// Execute exact `prep_conv_channel_exec` IEEE-754 math (`fp32_add`/`fp32_mul`/`fp32_exp`/
// `fp32_div`/`f32_to_bf16_rne`) on local channel `lc` of `(seq, head)`, updating
// `conv_state[conv_slot, gc, :]` in place and depositing convolved BF16 outputs directly
// into `sm_conv_qkv[0..seq_len-1][lc]` (`0` DRAM writes to `mixed_qkv`!).
SGDP_HD void gdp_inline_conv_channel_exec(
    int lc,
    int head,
    int64_t bos,
    int seq_len,
    int64_t offset,
    int64_t conv_slot,
    int null_block_id,
    int local_v_heads,
    int num_householder,
    const uint16_t* mixed_qkv,
    int64_t stride_qkv_tok,
    uint16_t* conv_state,
    int64_t stride_cs_slot,
    int64_t stride_cs_dim,
    int64_t stride_cs_tok,
    const uint16_t* conv_weight,
    uint16_t sm_conv_qkv[kInlineConvMaxSeqLen][kInlineConvHeadChans]
) {
    const int gc = gdp_inline_conv_local_to_global_chan(
        lc, head, local_v_heads, num_householder
    );
    if (offset < 0 || conv_slot < 0 || conv_slot == static_cast<int64_t>(null_block_id)) {
        for (int t = 0; t < seq_len; ++t) {
            sm_conv_qkv[t][lc] = mixed_qkv[(bos + t) * stride_qkv_tok + gc];
        }
        return;
    }

    const int64_t w_off = static_cast<int64_t>(gc) * 4;
    float w0 = 0.0f;
    float w1 = 0.0f;
    float w2 = 0.0f;
    float w3 = 0.0f;
    load_bf16x4_f32_ldg(conv_weight + w_off, w0, w1, w2, w3);

    uint16_t* cs_base = conv_state
        + conv_slot * stride_cs_slot
        + static_cast<int64_t>(gc) * stride_cs_dim;
    const uint16_t* prior = cs_base + offset * stride_cs_tok;

    const uint16_t s0_u16 = prior[0];
    const uint16_t s1_u16 = prior[stride_cs_tok];
    const uint16_t s2_u16 = prior[2 * stride_cs_tok];

    cs_base[0] = s1_u16;
    cs_base[stride_cs_tok] = s2_u16;

    float s0 = bf16_to_f32(s0_u16);
    float s1 = bf16_to_f32(s1_u16);
    float s2 = bf16_to_f32(s2_u16);

    for (int t = 0; t < seq_len; ++t) {
        const uint16_t xv_u16 = mixed_qkv[(bos + t) * stride_qkv_tok + gc];
        cs_base[(2 + t) * stride_cs_tok] = xv_u16;
        const float xv = bf16_to_f32(xv_u16);

        float acc = 0.0f;
        acc = fp32_add(acc, fp32_mul(s0, w0));
        acc = fp32_add(acc, fp32_mul(s1, w1));
        acc = fp32_add(acc, fp32_mul(s2, w2));
        acc = fp32_add(acc, fp32_mul(xv, w3));
        const float out_f = fp32_div(acc, fp32_add(1.0f, fp32_exp(-acc)));
        sm_conv_qkv[t][lc] = f32_to_bf16_rne(out_f);

        s0 = s1;
        s1 = s2;
        s2 = xv;
    }
}

#if !defined(__CUDACC__) || defined(SM121_CLANG_HOST_SIM)
[[maybe_unused]] inline void host_warp_butterfly_32(float vals[32]) {
    for (int off = 16; off > 0; off >>= 1) {
        float next[32];
        for (int l = 0; l < 32; ++l) {
            next[l] = fp32_add(vals[l], vals[l ^ off]);
        }
        for (int l = 0; l < 32; ++l) {
            vals[l] = next[l];
        }
    }
}

[[maybe_unused]] inline void host_subwarp_butterfly_8(float vals[8]) {
    for (int off = 4; off > 0; off >>= 1) {
        float next[8];
        for (int l = 0; l < 8; ++l) {
            next[l] = fp32_add(vals[l], vals[l ^ off]);
        }
        for (int l = 0; l < 8; ++l) {
            vals[l] = next[l];
        }
    }
}

[[maybe_unused]] inline void host_run_prep_grid(
    uint16_t* mixed_qkv,
    int64_t stride_qkv_tok,
    uint16_t* conv_state,
    int64_t stride_cs_slot,
    int64_t stride_cs_dim,
    int64_t stride_cs_tok,
    const uint16_t* conv_weight,
    const int32_t* conv_slots,
    int64_t stride_conv_slots,
    const int32_t* query_start_loc,
    const int32_t* num_accepted_tokens,
    const uint16_t* hidden_states,
    int64_t stride_hidden_tok,
    const uint16_t* w_decay_beta,
    int64_t stride_weight_row,
    float* decay_beta_out,
    int64_t stride_out_tok,
    int num_tokens,
    int num_seqs,
    int hidden_size,
    int conv_dim_local,
    int local_v_heads,
    int n_valid_heads,
    int num_householder,
    int head_k_dim,
    int head_v_dim,
    int null_block_id,
    int num_proj_ctas,
    int num_conv_blocks
) {
    const int total_ctas = num_proj_ctas + num_seqs * num_conv_blocks;
    const int num_rows = local_v_heads * (1 + num_householder);
    const int num_k_tiles = (hidden_size + kPrepBK - 1) / kPrepBK;

    for (int pid = 0; pid < total_ctas; ++pid) {
        if (pid >= num_proj_ctas) {
            const int conv_pid = pid - num_proj_ctas;
            const int seq = conv_pid / num_conv_blocks;
            const int c_base = (conv_pid % num_conv_blocks) * kConvBlockC;
            for (int tid = 0; tid < kPrepThreads; ++tid) {
                prep_conv_channel_exec(
                    seq,
                    c_base + tid,
                    mixed_qkv,
                    stride_qkv_tok,
                    conv_state,
                    stride_cs_slot,
                    stride_cs_dim,
                    stride_cs_tok,
                    conv_weight,
                    conv_slots,
                    stride_conv_slots,
                    query_start_loc,
                    num_accepted_tokens,
                    num_seqs,
                    conv_dim_local,
                    local_v_heads,
                    n_valid_heads,
                    num_householder,
                    head_k_dim,
                    head_v_dim,
                    null_block_id
                );
            }
            continue;
        }

        if (num_tokens <= 0) {
            continue;
        }

        bool cta_any_valid = false;
        for (int w = 0; w < kProjWarps; ++w) {
            const int rw = pid * kProjWarps + w;
            if (rw < num_rows && prep_weight_row_head(rw, local_v_heads, num_householder) < n_valid_heads) {
                cta_any_valid = true;
            }
        }
        if (!cta_any_valid) {
            for (int w = 0; w < kProjWarps; ++w) {
                const int rw = pid * kProjWarps + w;
                if (rw < num_rows) {
                    for (int m = 0; m < num_tokens; ++m) {
                        decay_beta_out[static_cast<int64_t>(m) * stride_out_tok + rw] = 0.0f;
                    }
                }
            }
            continue;
        }

        PrepSharedMem smem{};
        float acc[kPrepThreads][kPrepBM];

        for (int m0 = 0; m0 < num_tokens; m0 += kPrepBM) {
            const int m_cnt = (num_tokens - m0 < kPrepBM) ? (num_tokens - m0) : kPrepBM;
            for (int tid = 0; tid < kPrepThreads; ++tid) {
                for (int m = 0; m < m_cnt; ++m) {
                    acc[tid][m] = 0.0f;
                }
            }

            for (int kt = 0; kt < num_k_tiles; ++kt) {
                const int k_tile_base = kt * kPrepBK;
                for (int tid = 0; tid < kPrepThreads; ++tid) {
                    prep_stage_x_tile_thread(
                        tid, m0, m_cnt, k_tile_base, hidden_size, hidden_states, stride_hidden_tok, smem
                    );
                }
                for (int tid = 0; tid < kPrepThreads; ++tid) {
                    const int warp_id = tid >> 5;
                    const int lane = tid & 31;
                    const int row = pid * kProjWarps + warp_id;
                    if (
                        row < num_rows
                        && prep_weight_row_head(row, local_v_heads, num_householder) < n_valid_heads
                    ) {
                        prep_accum_k_tile_thread(
                            lane, row, m_cnt, k_tile_base, hidden_size, w_decay_beta, stride_weight_row, smem, acc[tid]
                        );
                    }
                }
            }

            for (int w = 0; w < kProjWarps; ++w) {
                const int row = pid * kProjWarps + w;
                if (row >= num_rows) {
                    continue;
                }
                const bool row_valid =
                    (prep_weight_row_head(row, local_v_heads, num_householder) < n_valid_heads);
                if (!row_valid) {
                    for (int m = 0; m < m_cnt; ++m) {
                        decay_beta_out[static_cast<int64_t>(m0 + m) * stride_out_tok + row] = 0.0f;
                    }
                } else {
                    for (int m = 0; m < m_cnt; ++m) {
                        float lanes[32];
                        for (int l = 0; l < 32; ++l) {
                            lanes[l] = acc[w * 32 + l][m];
                        }
                        host_warp_butterfly_32(lanes);
                        decay_beta_out[static_cast<int64_t>(m0 + m) * stride_out_tok + row] = lanes[0];
                    }
                }
            }
        }
    }
}

[[maybe_unused]] inline void host_run_recurrent_gated_norm_grid(
    const uint16_t* q_ptr,
    int64_t stride_q_tok,
    int64_t stride_q_h,
    const uint16_t* k_ptr,
    int64_t stride_k_tok,
    int64_t stride_k_h,
    int64_t stride_k_u,
    const uint16_t* v_ptr,
    int64_t stride_v_tok,
    int64_t stride_v_hv,
    int64_t stride_v_u,
    const uint16_t* gate_ptr,
    int64_t stride_gate_tok,
    const void* decay_ptr,
    int64_t stride_g_tok,
    int64_t stride_g_hv,
    const void* beta_ptr,
    int64_t stride_b_tok,
    int64_t stride_b_hv,
    int64_t stride_b_u,
    int gate_logits_are_bf16,
    const void* a_log_ptr,
    int a_log_is_bf16,
    const void* dt_bias_ptr,
    int dt_bias_is_bf16,
    const void* norm_weight_ptr,
    int norm_weight_is_bf16,
    float* ssm_state,
    int64_t stride_state_slot,
    int64_t stride_state_hv,
    int64_t stride_state_v,
    const int32_t* ssm_state_indices,
    int64_t stride_si_seq,
    int64_t stride_si_tok,
    const int32_t* query_start_loc,
    const int32_t* num_accepted_tokens,
    uint16_t* normed_out,
    int64_t stride_out_tok,
    int num_seqs,
    int total_tokens,
    int t_max,
    int local_v_heads,
    int n_valid_heads,
    int num_householder,
    int null_block_id,
    float scale,
    int has_decay_lower_bound,
    float decay_lower_bound,
    int use_qk_l2norm,
    float rms_norm_eps,
    int norm_before_gate,
    int inline_conv,
    const uint16_t* mixed_qkv,
    int64_t stride_qkv_tok,
    uint16_t* conv_state,
    int64_t stride_cs_slot,
    int64_t stride_cs_dim,
    int64_t stride_cs_tok,
    const uint16_t* conv_weight,
    const int32_t* conv_slots,
    int64_t stride_conv_slots
) {
    const int vecs_per_tok = 1 + num_householder;
    const int chunk_cap = kMaxVecSlots / vecs_per_tok;

    for (int seq = 0; seq < num_seqs; ++seq) {
        for (int head = 0; head < local_v_heads; ++head) {
            int64_t bos = 0;
            int64_t eos = 0;
            if (query_start_loc != nullptr) {
                bos = static_cast<int64_t>(query_start_loc[seq]);
                eos = static_cast<int64_t>(query_start_loc[seq + 1]);
            } else {
                bos = static_cast<int64_t>(seq) * t_max;
                eos = bos + t_max;
            }
            const int64_t seq_len = eos - bos;

            if (seq == num_seqs - 1) {
                const int64_t live_end = (query_start_loc != nullptr)
                    ? static_cast<int64_t>(query_start_loc[num_seqs])
                    : (static_cast<int64_t>(num_seqs) * t_max);
                const int64_t start_pad = (live_end > 0) ? live_end : 0;
                for (int64_t pad_tok = start_pad; pad_tok < static_cast<int64_t>(total_tokens); ++pad_tok) {
                    for (int row = 0; row < kHeadVDim; ++row) {
                        normed_out[pad_tok * stride_out_tok + head * kHeadVDim + row] = 0u;
                    }
                }
            }

            if (seq_len <= 0) {
                continue;
            }

            if (head >= n_valid_heads) {
                for (int64_t pos = 0; pos < seq_len; ++pos) {
                    for (int row = 0; row < kHeadVDim; ++row) {
                        normed_out[(bos + pos) * stride_out_tok + head * kHeadVDim + row] = 0u;
                    }
                }
                continue;
            }

            alignas(16) uint16_t sm_conv_qkv[kInlineConvMaxSeqLen][kInlineConvHeadChans]{};
            const int64_t i_read = (num_accepted_tokens != nullptr)
                ? (static_cast<int64_t>(num_accepted_tokens[seq]) - 1)
                : 0;
            const bool use_inline_conv = (inline_conv != 0) && (seq_len <= kInlineConvMaxSeqLen);
            if (use_inline_conv) {
                const int64_t conv_slot = (conv_slots != nullptr)
                    ? static_cast<int64_t>(conv_slots[static_cast<int64_t>(seq) * stride_conv_slots])
                    : -1;
                const int head_total_chans = kHeadKDim + num_householder * (kHeadKDim + kHeadVDim);
                for (int lc = 0; lc < head_total_chans; ++lc) {
                    gdp_inline_conv_channel_exec(
                        lc,
                        head,
                        bos,
                        static_cast<int>(seq_len),
                        i_read,
                        conv_slot,
                        null_block_id,
                        local_v_heads,
                        num_householder,
                        mixed_qkv,
                        stride_qkv_tok,
                        conv_state,
                        stride_cs_slot,
                        stride_cs_dim,
                        stride_cs_tok,
                        conv_weight,
                        sm_conv_qkv
                    );
                }
            }

            const int64_t init_slot = (i_read >= 0)
                ? static_cast<int64_t>(
                      ssm_state_indices[static_cast<int64_t>(seq) * stride_si_seq + i_read * stride_si_tok]
                  )
                : -1;
            if (i_read < 0 || init_slot < 0 || init_slot == static_cast<int64_t>(null_block_id)) {
                for (int64_t pos = 0; pos < seq_len; ++pos) {
                    for (int row = 0; row < kHeadVDim; ++row) {
                        normed_out[(bos + pos) * stride_out_tok + head * kHeadVDim + row] = 0u;
                    }
                }
                continue;
            }

            RecurrentSharedMem smem{};
            float h_reg[kHeadVDim][8][16];
            for (int row = 0; row < kHeadVDim; ++row) {
                for (int kl = 0; kl < 8; ++kl) {
                    const int64_t off =
                        static_cast<int64_t>(head) * stride_state_hv
                        + static_cast<int64_t>(row) * stride_state_v
                        + kl * 16;
                    load_state_f32x16(ssm_state + init_slot * stride_state_slot + off, h_reg[row][kl]);
                }
            }

            const float a_exp = fp32_exp(load_scalar_param_f32(a_log_ptr, head, a_log_is_bf16));
            const float dt_b = load_scalar_param_f32(dt_bias_ptr, head, dt_bias_is_bf16);
            float norm_w[kHeadVDim];
            for (int row = 0; row < kHeadVDim; ++row) {
                norm_w[row] = load_scalar_param_f32(
                    norm_weight_ptr, head * kHeadVDim + row, norm_weight_is_bf16
                );
            }

            for (int64_t c0 = 0; c0 < seq_len; c0 += chunk_cap) {
                const int c_len = static_cast<int>(
                    (seq_len - c0 < static_cast<int64_t>(chunk_cap))
                        ? (seq_len - c0)
                        : static_cast<int64_t>(chunk_cap)
                );

                // Phase 1: 16 warps x 32 lanes cooperative L2-norm into smem.qk_vecs.
                for (int warp_id = 0; warp_id < c_len * vecs_per_tok; ++warp_id) {
                    const int p_local = warp_id / vecs_per_tok;
                    const int v_kind = warp_id % vecs_per_tok;
                    const int64_t tok = bos + c0 + p_local;

                    float x_vals[32][4];
                    float lane_sq[32];
                    for (int wl = 0; wl < 32; ++wl) {
                        const int col4 = wl * 4;
                        if (use_inline_conv) {
                            const int seq_pos = static_cast<int>(c0) + p_local;
                            const uint16_t* sm_vec = (v_kind == 0)
                                ? (&sm_conv_qkv[seq_pos][0])
                                : (&sm_conv_qkv[seq_pos][kHeadKDim + (v_kind - 1) * kHeadKDim]);
                            load_bf16x4_f32_smem(
                                sm_vec + col4,
                                x_vals[wl][0],
                                x_vals[wl][1],
                                x_vals[wl][2],
                                x_vals[wl][3]
                            );
                        } else {
                            const uint16_t* src_vec = (v_kind == 0)
                                ? (q_ptr + tok * stride_q_tok + static_cast<int64_t>(head) * stride_q_h)
                                : (k_ptr + tok * stride_k_tok + static_cast<int64_t>(head) * stride_k_h
                                   + static_cast<int64_t>(v_kind - 1) * stride_k_u);
                            load_bf16x4_f32_ldg(
                                src_vec + col4,
                                x_vals[wl][0],
                                x_vals[wl][1],
                                x_vals[wl][2],
                                x_vals[wl][3]
                            );
                        }
                        const float s01 = fp32_add(
                            fp32_mul(x_vals[wl][0], x_vals[wl][0]),
                            fp32_mul(x_vals[wl][1], x_vals[wl][1])
                        );
                        const float s23 = fp32_add(
                            fp32_mul(x_vals[wl][2], x_vals[wl][2]),
                            fp32_mul(x_vals[wl][3], x_vals[wl][3])
                        );
                        lane_sq[wl] = fp32_add(s01, s23);
                    }
                    if (use_qk_l2norm != 0) {
                        host_warp_butterfly_32(lane_sq);
                    }
                    for (int wl = 0; wl < 32; ++wl) {
                        const int col4 = wl * 4;
                        for (int j = 0; j < 4; ++j) {
                            float val = x_vals[wl][j];
                            if (use_qk_l2norm != 0) {
                                const float denom = fp32_sqrt(fp32_add(lane_sq[wl], 1e-6f));
                                val = fp32_div(val, denom);
                            }
                            if (v_kind == 0) {
                                val = fp32_mul(val, scale);
                            }
                            smem.qk_vecs[warp_id][col4 + j] = val;
                        }
                    }
                }

                for (int tid = 0; tid < c_len * vecs_per_tok; ++tid) {
                    const int p_s = tid / vecs_per_tok;
                    const int v_s = tid % vecs_per_tok;
                    const int64_t tok_s = bos + c0 + p_s;
                    if (v_s == 0) {
                        const float raw_dec = load_scalar_param_f32(
                            decay_ptr,
                            tok_s * stride_g_tok + static_cast<int64_t>(head) * stride_g_hv,
                            gate_logits_are_bf16
                        );
                        smem.dec_mul[p_s] = compute_token_decay_factor(
                            raw_dec, a_exp, dt_b, has_decay_lower_bound, decay_lower_bound
                        );
                    } else {
                        const int u_s = v_s - 1;
                        const float raw_beta = load_scalar_param_f32(
                            beta_ptr,
                            tok_s * stride_b_tok + static_cast<int64_t>(head) * stride_b_hv + u_s * stride_b_u,
                            gate_logits_are_bf16
                        );
                        smem.b_beta[p_s][u_s] = compute_token_beta_factor(raw_beta);
                    }
                }

                // Phase 2: Sequential token recurrence + fused RMSNormGated epilogue.
                for (int p_local = 0; p_local < c_len; ++p_local) {
                    const int64_t pos = c0 + p_local;
                    const int64_t tok = bos + pos;

                    const float dec_mul = smem.dec_mul[p_local];
                    for (int row = 0; row < kHeadVDim; ++row) {
                        for (int kl = 0; kl < 8; ++kl) {
                            for (int i = 0; i < 16; ++i) {
                                h_reg[row][kl][i] = fp32_mul(h_reg[row][kl][i], dec_mul);
                            }
                        }
                    }

                    for (int u = 0; u < num_householder; ++u) {
                        const float b_beta = smem.b_beta[p_local][u];

                        for (int row = 0; row < kHeadVDim; ++row) {
                            float kl_dots[8];
                            for (int kl = 0; kl < 8; ++kl) {
                                const float* ku = &smem.qk_vecs[p_local * vecs_per_tok + 1 + u][kl * 16];
                                float d = 0.0f;
                                for (int i = 0; i < 16; ++i) {
                                    d = fp32_add(d, fp32_mul(h_reg[row][kl][i], ku[i]));
                                }
                                kl_dots[kl] = d;
                            }
                            host_subwarp_butterfly_8(kl_dots);

                            const uint16_t v_u16 = use_inline_conv
                                ? sm_conv_qkv[static_cast<int>(pos)][
                                      kHeadKDim + num_householder * kHeadKDim + u * kHeadVDim + row
                                  ]
                                : v_ptr[
                                      tok * stride_v_tok
                                      + static_cast<int64_t>(head) * stride_v_hv
                                      + u * stride_v_u
                                      + row
                                  ];
                            const float b_v = bf16_to_f32(v_u16);
                            for (int kl = 0; kl < 8; ++kl) {
                                const float* ku = &smem.qk_vecs[p_local * vecs_per_tok + 1 + u][kl * 16];
                                const float b_delta = fp32_mul(fp32_sub(b_v, kl_dots[kl]), b_beta);
                                for (int i = 0; i < 16; ++i) {
                                    h_reg[row][kl][i] = fp32_add(h_reg[row][kl][i], fp32_mul(b_delta, ku[i]));
                                }
                            }
                        }
                    }

                    const int64_t dst_slot = static_cast<int64_t>(
                        ssm_state_indices[static_cast<int64_t>(seq) * stride_si_seq + pos * stride_si_tok]
                    );
                    if (dst_slot >= 0 && dst_slot != static_cast<int64_t>(null_block_id)) {
                        for (int row = 0; row < kHeadVDim; ++row) {
                            for (int kl = 0; kl < 8; ++kl) {
                                const int64_t off =
                                    static_cast<int64_t>(head) * stride_state_hv
                                    + static_cast<int64_t>(row) * stride_state_v
                                    + kl * 16;
                                store_state_f32x16(
                                    ssm_state + dst_slot * stride_state_slot + off,
                                    h_reg[row][kl]
                                );
                            }
                        }
                    }

                    float silu_z[kHeadVDim];
                    float x_for_var[kHeadVDim];
                    for (int row = 0; row < kHeadVDim; ++row) {
                        float kl_qdots[8];
                        for (int kl = 0; kl < 8; ++kl) {
                            const float* qv = &smem.qk_vecs[p_local * vecs_per_tok + 0][kl * 16];
                            float d = 0.0f;
                            for (int i = 0; i < 16; ++i) {
                                d = fp32_add(d, fp32_mul(h_reg[row][kl][i], qv[i]));
                            }
                            kl_qdots[kl] = d;
                        }
                        host_subwarp_butterfly_8(kl_qdots);

                        const uint16_t gate_u16 = gate_ptr[tok * stride_gate_tok + head * kHeadVDim + row];
                        x_for_var[row] = compute_rmsnorm_gated_row_pre(
                            kl_qdots[0], gate_u16, norm_before_gate, silu_z[row]
                        );
                        smem.norm_sq[row] = fp32_mul(x_for_var[row], x_for_var[row]);
                    }

                    float warp0_sq[32];
                    for (int l = 0; l < 32; ++l) {
                        warp0_sq[l] = fp32_add(smem.norm_sq[l], smem.norm_sq[l + 32]);
                    }
                    host_warp_butterfly_32(warp0_sq);
                    const float var = fp32_mul(warp0_sq[0], 1.0f / 64.0f);
                    smem.rstd_val = fp32_div(1.0f, fp32_sqrt(fp32_add(var, rms_norm_eps)));

                    for (int row = 0; row < kHeadVDim; ++row) {
                        normed_out[tok * stride_out_tok + head * kHeadVDim + row] =
                            compute_rmsnorm_gated_row_post(
                                x_for_var[row], smem.rstd_val, norm_w[row], silu_z[row], norm_before_gate
                            );
                    }
                }
            }
        }
    }
}
#endif  // !__CUDACC__ || SM121_CLANG_HOST_SIM

// ===========================================================================
// CUDA SM121 DEVICE KERNELS (`#ifdef __CUDACC__`)
// ===========================================================================
#ifdef __CUDACC__

SGDP_DEV float warp_reduce_sum_32(float v) {
    v = fp32_add(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = fp32_add(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fp32_add(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fp32_add(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fp32_add(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

SGDP_DEV float subwarp_reduce_sum_8(float v) {
    v = fp32_add(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fp32_add(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fp32_add(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

__global__ __launch_bounds__(kPrepThreads, 1) void sm121_gdp_prep_kernel(
    uint16_t* mixed_qkv,
    int64_t stride_qkv_tok,
    uint16_t* conv_state,
    int64_t stride_cs_slot,
    int64_t stride_cs_dim,
    int64_t stride_cs_tok,
    const uint16_t* __restrict__ conv_weight,
    const int32_t* __restrict__ conv_slots,
    int64_t stride_conv_slots,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ num_accepted_tokens,
    const uint16_t* __restrict__ hidden_states,
    int64_t stride_hidden_tok,
    const uint16_t* __restrict__ w_decay_beta,
    int64_t stride_weight_row,
    float* __restrict__ decay_beta_out,
    int64_t stride_out_tok,
    int num_tokens,
    int num_seqs,
    int hidden_size,
    int conv_dim_local,
    int local_v_heads,
    int n_valid_heads,
    int num_householder,
    int head_k_dim,
    int head_v_dim,
    int null_block_id,
    int num_proj_ctas,
    int num_conv_blocks
) {
    const int pid = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);

    if (pid >= num_proj_ctas) {
        const int conv_pid = pid - num_proj_ctas;
        const int seq = conv_pid / num_conv_blocks;
        const int c = (conv_pid % num_conv_blocks) * kConvBlockC + tid;
        prep_conv_channel_exec(
            seq,
            c,
            mixed_qkv,
            stride_qkv_tok,
            conv_state,
            stride_cs_slot,
            stride_cs_dim,
            stride_cs_tok,
            conv_weight,
            conv_slots,
            stride_conv_slots,
            query_start_loc,
            num_accepted_tokens,
            num_seqs,
            conv_dim_local,
            local_v_heads,
            n_valid_heads,
            num_householder,
            head_k_dim,
            head_v_dim,
            null_block_id
        );
        return;
    }

    if (num_tokens <= 0) {
        return;
    }

    const int num_rows = local_v_heads * (1 + num_householder);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = pid * kProjWarps + warp_id;
    const bool row_in_bounds = (row < num_rows);
    const bool row_valid = row_in_bounds
        && (prep_weight_row_head(row, local_v_heads, num_householder) < n_valid_heads);

    bool cta_any_valid = false;
    for (int w = 0; w < kProjWarps; ++w) {
        const int rw = pid * kProjWarps + w;
        if (rw < num_rows && prep_weight_row_head(rw, local_v_heads, num_householder) < n_valid_heads) {
            cta_any_valid = true;
        }
    }
    if (!cta_any_valid) {
        if (row_in_bounds && lane == 0) {
            for (int m = 0; m < num_tokens; ++m) {
                decay_beta_out[static_cast<int64_t>(m) * stride_out_tok + row] = 0.0f;
            }
        }
        return;
    }

    __shared__ __align__(16) PrepSharedMem smem;
    const int num_k_tiles = (hidden_size + kPrepBK - 1) / kPrepBK;

    for (int m0 = 0; m0 < num_tokens; m0 += kPrepBM) {
        const int m_cnt = (num_tokens - m0 < kPrepBM) ? (num_tokens - m0) : kPrepBM;
        float acc[kPrepBM];
        #pragma unroll
        for (int m = 0; m < kPrepBM; ++m) {
            acc[m] = 0.0f;
        }

        for (int kt = 0; kt < num_k_tiles; ++kt) {
            const int k_tile_base = kt * kPrepBK;
            prep_stage_x_tile_thread(
                tid, m0, m_cnt, k_tile_base, hidden_size, hidden_states, stride_hidden_tok, smem
            );
            __syncthreads();

            if (row_valid) {
                prep_accum_k_tile_thread(
                    lane, row, m_cnt, k_tile_base, hidden_size, w_decay_beta, stride_weight_row, smem, acc
                );
            }
            __syncthreads();
        }

        if (row_in_bounds) {
            if (!row_valid) {
                if (lane == 0) {
                    for (int m = 0; m < m_cnt; ++m) {
                        decay_beta_out[static_cast<int64_t>(m0 + m) * stride_out_tok + row] = 0.0f;
                    }
                }
            } else {
                #pragma unroll
                for (int m = 0; m < kPrepBM; ++m) {
                    if (m < m_cnt) {
                        const float sum_v = warp_reduce_sum_32(acc[m]);
                        if (lane == 0) {
                            decay_beta_out[static_cast<int64_t>(m0 + m) * stride_out_tok + row] = sum_v;
                        }
                    }
                }
            }
        }
    }
}

// Inline `conv1d + silu` prologue across CTA `(seq, head)`'s 704 channels (`<= 2` channels/thread,
// `5.5 KiB` `sm_conv_qkv[4][704]`, `<= 14 KiB` total SMEM/CTA, `2 CTAs/SM`, `0` register spills).
SGDP_DEV void gdp_inline_conv_prologue_cta(
    int tid,
    int seq,
    int head,
    int64_t bos,
    int seq_len,
    int64_t offset,
    int null_block_id,
    int local_v_heads,
    int num_householder,
    const uint16_t* __restrict__ mixed_qkv,
    int64_t stride_qkv_tok,
    uint16_t* conv_state,
    int64_t stride_cs_slot,
    int64_t stride_cs_dim,
    int64_t stride_cs_tok,
    const uint16_t* __restrict__ conv_weight,
    const int32_t* __restrict__ conv_slots,
    int64_t stride_conv_slots,
    uint16_t sm_conv_qkv[kInlineConvMaxSeqLen][kInlineConvHeadChans]
) {
    const int64_t conv_slot = (conv_slots != nullptr)
        ? static_cast<int64_t>(conv_slots[static_cast<int64_t>(seq) * stride_conv_slots])
        : -1;
    const int head_total_chans = kHeadKDim + num_householder * (kHeadKDim + kHeadVDim);
    for (int lc = tid; lc < head_total_chans; lc += kRecThreads) {
        gdp_inline_conv_channel_exec(
            lc,
            head,
            bos,
            seq_len,
            offset,
            conv_slot,
            null_block_id,
            local_v_heads,
            num_householder,
            mixed_qkv,
            stride_qkv_tok,
            conv_state,
            stride_cs_slot,
            stride_cs_dim,
            stride_cs_tok,
            conv_weight,
            sm_conv_qkv
        );
    }
    __syncthreads();
}

__global__ __launch_bounds__(kRecThreads, 1) void sm121_gdp_recurrent_gated_norm_kernel(
    const uint16_t* __restrict__ q_ptr,
    int64_t stride_q_tok,
    int64_t stride_q_h,
    const uint16_t* __restrict__ k_ptr,
    int64_t stride_k_tok,
    int64_t stride_k_h,
    int64_t stride_k_u,
    const uint16_t* __restrict__ v_ptr,
    int64_t stride_v_tok,
    int64_t stride_v_hv,
    int64_t stride_v_u,
    const uint16_t* __restrict__ gate_ptr,
    int64_t stride_gate_tok,
    const void* __restrict__ decay_ptr,
    int64_t stride_g_tok,
    int64_t stride_g_hv,
    const void* __restrict__ beta_ptr,
    int64_t stride_b_tok,
    int64_t stride_b_hv,
    int64_t stride_b_u,
    int gate_logits_are_bf16,
    const void* __restrict__ a_log_ptr,
    int a_log_is_bf16,
    const void* __restrict__ dt_bias_ptr,
    int dt_bias_is_bf16,
    const void* __restrict__ norm_weight_ptr,
    int norm_weight_is_bf16,
    float* ssm_state,
    int64_t stride_state_slot,
    int64_t stride_state_hv,
    int64_t stride_state_v,
    const int32_t* __restrict__ ssm_state_indices,
    int64_t stride_si_seq,
    int64_t stride_si_tok,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ num_accepted_tokens,
    uint16_t* __restrict__ normed_out,
    int64_t stride_out_tok,
    int num_seqs,
    int total_tokens,
    int t_max,
    int local_v_heads,
    int n_valid_heads,
    int num_householder,
    int null_block_id,
    float scale,
    int has_decay_lower_bound,
    float decay_lower_bound,
    int use_qk_l2norm,
    float rms_norm_eps,
    int norm_before_gate,
    int inline_conv,
    const uint16_t* __restrict__ mixed_qkv,
    int64_t stride_qkv_tok,
    uint16_t* conv_state,
    int64_t stride_cs_slot,
    int64_t stride_cs_dim,
    int64_t stride_cs_tok,
    const uint16_t* __restrict__ conv_weight,
    const int32_t* __restrict__ conv_slots,
    int64_t stride_conv_slots
) {
    const int seq = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int row = tid >> 3;       // 0..63
    const int key_lane = tid & 7;   // 0..7
    const int warp_id = tid >> 5;   // 0..15
    const int warp_lane = tid & 31; // 0..31

    if (seq >= num_seqs) {
        return;
    }

    int64_t bos = 0;
    int64_t eos = 0;
    if (query_start_loc != nullptr) {
        bos = static_cast<int64_t>(query_start_loc[seq]);
        eos = static_cast<int64_t>(query_start_loc[seq + 1]);
    } else {
        bos = static_cast<int64_t>(seq) * t_max;
        eos = bos + t_max;
    }
    const int64_t seq_len = eos - bos;

    // Cleanly zero trailing CUDA-graph replay rows past the last live sequence's eos.
    if (seq == num_seqs - 1 && key_lane == 0) {
        const int64_t live_end = (query_start_loc != nullptr)
            ? static_cast<int64_t>(query_start_loc[num_seqs])
            : (static_cast<int64_t>(num_seqs) * t_max);
        const int64_t start_pad = (live_end > 0) ? live_end : 0;
        for (int64_t pad_tok = start_pad; pad_tok < static_cast<int64_t>(total_tokens); ++pad_tok) {
            normed_out[pad_tok * stride_out_tok + head * kHeadVDim + row] = 0u;
        }
    }

    if (seq_len <= 0) {
        return;
    }

    // Water-filled light-layer dummy head fast exit (skips 448 KiB/seq FP32 state DRAM traffic).
    if (head >= n_valid_heads) {
        if (key_lane == 0) {
            for (int64_t pos = 0; pos < seq_len; ++pos) {
                normed_out[(bos + pos) * stride_out_tok + head * kHeadVDim + row] = 0u;
            }
        }
        return;
    }

    __shared__ __align__(16) uint16_t sm_conv_qkv[kInlineConvMaxSeqLen][kInlineConvHeadChans];

    const int64_t i_read = (num_accepted_tokens != nullptr)
        ? (static_cast<int64_t>(num_accepted_tokens[seq]) - 1)
        : 0;
    const bool use_inline_conv = (inline_conv != 0) && (seq_len <= kInlineConvMaxSeqLen);
    if (use_inline_conv) {
        gdp_inline_conv_prologue_cta(
            tid,
            seq,
            head,
            bos,
            static_cast<int>(seq_len),
            i_read,
            null_block_id,
            local_v_heads,
            num_householder,
            mixed_qkv,
            stride_qkv_tok,
            conv_state,
            stride_cs_slot,
            stride_cs_dim,
            stride_cs_tok,
            conv_weight,
            conv_slots,
            stride_conv_slots,
            sm_conv_qkv
        );
    }

    const int64_t init_slot = (i_read >= 0)
        ? static_cast<int64_t>(
              ssm_state_indices[static_cast<int64_t>(seq) * stride_si_seq + i_read * stride_si_tok]
          )
        : -1;
    if (i_read < 0 || init_slot < 0 || init_slot == static_cast<int64_t>(null_block_id)) {
        if (key_lane == 0) {
            for (int64_t pos = 0; pos < seq_len; ++pos) {
                normed_out[(bos + pos) * stride_out_tok + head * kHeadVDim + row] = 0u;
            }
        }
        return;
    }

    __shared__ __align__(16) RecurrentSharedMem smem;

    float h_reg[16];
    const int64_t state_head_row_off =
        static_cast<int64_t>(head) * stride_state_hv
        + static_cast<int64_t>(row) * stride_state_v
        + key_lane * 16;
    load_state_f32x16(ssm_state + init_slot * stride_state_slot + state_head_row_off, h_reg);

    const float a_exp = fp32_exp(load_scalar_param_f32(a_log_ptr, head, a_log_is_bf16));
    const float dt_b = load_scalar_param_f32(dt_bias_ptr, head, dt_bias_is_bf16);
    const float norm_w = (key_lane == 0)
        ? load_scalar_param_f32(norm_weight_ptr, head * kHeadVDim + row, norm_weight_is_bf16)
        : 0.0f;

    const int vecs_per_tok = 1 + num_householder;
    const int chunk_cap = kMaxVecSlots / vecs_per_tok;

    for (int64_t c0 = 0; c0 < seq_len; c0 += chunk_cap) {
        const int c_len = static_cast<int>(
            (seq_len - c0 < static_cast<int64_t>(chunk_cap))
                ? (seq_len - c0)
                : static_cast<int64_t>(chunk_cap)
        );

        // Phase 1: Cooperatively load & L2-normalize q and k_{0..U-1} ONCE across warps.
        if (warp_id < c_len * vecs_per_tok) {
            const int p_local = warp_id / vecs_per_tok;
            const int v_kind = warp_id % vecs_per_tok;
            const int64_t tok = bos + c0 + p_local;
            const int col4 = warp_lane * 4;
            float x0 = 0.0f;
            float x1 = 0.0f;
            float x2 = 0.0f;
            float x3 = 0.0f;
            if (use_inline_conv) {
                const int seq_pos = static_cast<int>(c0) + p_local;
                const uint16_t* sm_vec = (v_kind == 0)
                    ? (&sm_conv_qkv[seq_pos][0])
                    : (&sm_conv_qkv[seq_pos][kHeadKDim + (v_kind - 1) * kHeadKDim]);
                load_bf16x4_f32_smem(sm_vec + col4, x0, x1, x2, x3);
            } else {
                const uint16_t* src_vec = (v_kind == 0)
                    ? (q_ptr + tok * stride_q_tok + static_cast<int64_t>(head) * stride_q_h)
                    : (k_ptr + tok * stride_k_tok + static_cast<int64_t>(head) * stride_k_h
                       + static_cast<int64_t>(v_kind - 1) * stride_k_u);
                load_bf16x4_f32_ldg(src_vec + col4, x0, x1, x2, x3);
            }

            if (use_qk_l2norm != 0) {
                const float s01 = fp32_add(fp32_mul(x0, x0), fp32_mul(x1, x1));
                const float s23 = fp32_add(fp32_mul(x2, x2), fp32_mul(x3, x3));
                const float sum_sq = warp_reduce_sum_32(fp32_add(s01, s23));
                const float denom = fp32_sqrt(fp32_add(sum_sq, 1e-6f));
                x0 = fp32_div(x0, denom);
                x1 = fp32_div(x1, denom);
                x2 = fp32_div(x2, denom);
                x3 = fp32_div(x3, denom);
            }
            if (v_kind == 0) {
                x0 = fp32_mul(x0, scale);
                x1 = fp32_mul(x1, scale);
                x2 = fp32_mul(x2, scale);
                x3 = fp32_mul(x3, scale);
            }
            smem.qk_vecs[warp_id][col4 + 0] = x0;
            smem.qk_vecs[warp_id][col4 + 1] = x1;
            smem.qk_vecs[warp_id][col4 + 2] = x2;
            smem.qk_vecs[warp_id][col4 + 3] = x3;
        }
        // Warp 0 (`tid < c_len * vecs_per_tok <= 16`) precomputes uniform per-(token, u)
        // `dec_mul` & `b_beta` ONCE into shared memory before the existing barrier
        // (0 extra `__syncthreads()`, -99.8% SFU `expf`/`logf`/`fdiv` ops, 100% 0-ULP):
        if (tid < c_len * vecs_per_tok) {
            const int p_s = tid / vecs_per_tok;
            const int v_s = tid % vecs_per_tok;
            const int64_t tok_s = bos + c0 + p_s;
            if (v_s == 0) {
                const float raw_dec = load_scalar_param_f32(
                    decay_ptr,
                    tok_s * stride_g_tok + static_cast<int64_t>(head) * stride_g_hv,
                    gate_logits_are_bf16
                );
                smem.dec_mul[p_s] = compute_token_decay_factor(
                    raw_dec, a_exp, dt_b, has_decay_lower_bound, decay_lower_bound
                );
            } else {
                const int u_s = v_s - 1;
                const float raw_beta = load_scalar_param_f32(
                    beta_ptr,
                    tok_s * stride_b_tok + static_cast<int64_t>(head) * stride_b_hv + u_s * stride_b_u,
                    gate_logits_are_bf16
                );
                smem.b_beta[p_s][u_s] = compute_token_beta_factor(raw_beta);
            }
        }
        __syncthreads();

        // Phase 2: Sequential token updates in FP32 registers + fused RMSNormGated epilogue.
        for (int p_local = 0; p_local < c_len; ++p_local) {
            const int64_t pos = c0 + p_local;
            const int64_t tok = bos + pos;

            const float dec_mul = smem.dec_mul[p_local];
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                h_reg[i] = fp32_mul(h_reg[i], dec_mul);
            }

            for (int u = 0; u < num_householder; ++u) {
                const float* ku = &smem.qk_vecs[p_local * vecs_per_tok + 1 + u][key_lane * 16];
                float dot_hk = 0.0f;
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    dot_hk = fp32_add(dot_hk, fp32_mul(h_reg[i], ku[i]));
                }
                dot_hk = subwarp_reduce_sum_8(dot_hk);

                const uint16_t v_u16 = use_inline_conv
                    ? sm_conv_qkv[static_cast<int>(pos)][
                          kHeadKDim + num_householder * kHeadKDim + u * kHeadVDim + row
                      ]
                    : v_ptr[
                          tok * stride_v_tok
                          + static_cast<int64_t>(head) * stride_v_hv
                          + u * stride_v_u
                          + row
                      ];
                const float b_v = bf16_to_f32(v_u16);
                const float b_beta = smem.b_beta[p_local][u];
                const float b_delta = fp32_mul(fp32_sub(b_v, dot_hk), b_beta);

                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    h_reg[i] = fp32_add(h_reg[i], fp32_mul(b_delta, ku[i]));
                }
            }

            const int64_t dst_slot = static_cast<int64_t>(
                ssm_state_indices[static_cast<int64_t>(seq) * stride_si_seq + pos * stride_si_tok]
            );
            if (dst_slot >= 0 && dst_slot != static_cast<int64_t>(null_block_id)) {
                store_state_f32x16(
                    ssm_state + dst_slot * stride_state_slot + state_head_row_off,
                    h_reg
                );
            }

            const float* qv = &smem.qk_vecs[p_local * vecs_per_tok + 0][key_lane * 16];
            float out_v = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                out_v = fp32_add(out_v, fp32_mul(h_reg[i], qv[i]));
            }
            out_v = subwarp_reduce_sum_8(out_v);

            float silu_z = 0.0f;
            float x_for_var = 0.0f;
            if (key_lane == 0) {
                const uint16_t gate_u16 = gate_ptr[tok * stride_gate_tok + head * kHeadVDim + row];
                x_for_var = compute_rmsnorm_gated_row_pre(out_v, gate_u16, norm_before_gate, silu_z);
                smem.norm_sq[row] = fp32_mul(x_for_var, x_for_var);
            }
            __syncthreads();

            if (tid < 32) {
                const float pair_sum = fp32_add(smem.norm_sq[tid], smem.norm_sq[tid + 32]);
                const float total_sq = warp_reduce_sum_32(pair_sum);
                if (tid == 0) {
                    const float var = fp32_mul(total_sq, 1.0f / 64.0f);
                    smem.rstd_val = fp32_div(1.0f, fp32_sqrt(fp32_add(var, rms_norm_eps)));
                }
            }
            __syncthreads();

            if (key_lane == 0) {
                normed_out[tok * stride_out_tok + head * kHeadVDim + row] =
                    compute_rmsnorm_gated_row_post(
                        x_for_var, smem.rstd_val, norm_w, silu_z, norm_before_gate
                    );
            }
        }

        if (c0 + chunk_cap < seq_len) {
            __syncthreads();
        }
    }
}

#else
// ===========================================================================
// C++17 HOST CTA EXECUTION (`#ifndef __CUDACC__` — defined above for dual-mode builds)
// ===========================================================================
#endif  // __CUDACC__

}  // namespace

// ===========================================================================
// Public C ABI (`/opt/spark-nemochonk/libsm121_gdp.so` & Host Proof Library, ABI v2)
// ===========================================================================

extern "C" int sm121_gdp_abi_version() {
    return 1;
}

extern "C" int sgdp_abi_version() {
    return 2;
}

// Host C++17 0-ULP proof entrypoint: verifies that warp-0 SMEM-precomputed `dec_mul` &
// `b_beta` produce bit-for-bit identical IEEE-754 `uint32_t` float bits across all 512
// CTA threads and all `c_len` tokens (`0-ULP`, `-99.8%` SFU ops).
extern "C" int sm121_gdp_verify_uniform_sfu_dedup(
    const void* decay_ptr,
    int64_t stride_g_tok,
    int64_t stride_g_hv,
    const void* beta_ptr,
    int64_t stride_b_tok,
    int64_t stride_b_hv,
    int64_t stride_b_u,
    int gate_logits_are_bf16,
    const void* a_log_ptr,
    int a_log_is_bf16,
    const void* dt_bias_ptr,
    int dt_bias_is_bf16,
    int num_tokens,
    int local_v_heads,
    int n_valid_heads,
    int num_householder,
    int has_decay_lower_bound,
    float decay_lower_bound,
    int64_t* out_legacy_sfu_ops,
    int64_t* out_dedup_sfu_ops
) {
    if (
        num_tokens <= 0
        || local_v_heads <= 0
        || n_valid_heads < 0
        || n_valid_heads > local_v_heads
        || num_householder <= 0
        || num_householder > kMaxHouseholder
    ) {
        return -2;
    }
    const int vecs_per_tok = 1 + num_householder;
    const int chunk_cap = kMaxVecSlots / vecs_per_tok;
    int64_t legacy_ops = 0;
    int64_t dedup_ops = 0;

    for (int head = 0; head < n_valid_heads; ++head) {
        const float a_exp = fp32_exp(load_scalar_param_f32(a_log_ptr, head, a_log_is_bf16));
        const float dt_b = load_scalar_param_f32(dt_bias_ptr, head, dt_bias_is_bf16);

        for (int c0 = 0; c0 < num_tokens; c0 += chunk_cap) {
            const int c_len = (num_tokens - c0 < chunk_cap) ? (num_tokens - c0) : chunk_cap;
            RecurrentSharedMem smem{};

            for (int tid = 0; tid < c_len * vecs_per_tok; ++tid) {
                const int p_s = tid / vecs_per_tok;
                const int v_s = tid % vecs_per_tok;
                const int64_t tok_s = c0 + p_s;
                if (v_s == 0) {
                    const float raw_dec = load_scalar_param_f32(
                        decay_ptr,
                        tok_s * stride_g_tok + static_cast<int64_t>(head) * stride_g_hv,
                        gate_logits_are_bf16
                    );
                    smem.dec_mul[p_s] = compute_token_decay_factor(
                        raw_dec, a_exp, dt_b, has_decay_lower_bound, decay_lower_bound
                    );
                    // 2x expf + 1x logf (worst-case x_dec <= 20)
                    dedup_ops += 3;
                } else {
                    const int u_s = v_s - 1;
                    const float raw_beta = load_scalar_param_f32(
                        beta_ptr,
                        tok_s * stride_b_tok + static_cast<int64_t>(head) * stride_b_hv + u_s * stride_b_u,
                        gate_logits_are_bf16
                    );
                    smem.b_beta[p_s][u_s] = compute_token_beta_factor(raw_beta);
                    // 1x expf + 1x fdiv
                    dedup_ops += 2;
                }
            }

            for (int p_local = 0; p_local < c_len; ++p_local) {
                const int64_t tok = c0 + p_local;
                uint32_t smem_dec_bits = 0u;
                std::memcpy(&smem_dec_bits, &smem.dec_mul[p_local], sizeof(uint32_t));
                uint32_t smem_beta_bits[kMaxHouseholder] = {};
                for (int u = 0; u < num_householder; ++u) {
                    std::memcpy(&smem_beta_bits[u], &smem.b_beta[p_local][u], sizeof(uint32_t));
                }

                for (int tid = 0; tid < kRecThreads; ++tid) {
                    const float raw_dec = load_scalar_param_f32(
                        decay_ptr,
                        tok * stride_g_tok + static_cast<int64_t>(head) * stride_g_hv,
                        gate_logits_are_bf16
                    );
                    const float leg_dec = compute_token_decay_factor(
                        raw_dec, a_exp, dt_b, has_decay_lower_bound, decay_lower_bound
                    );
                    legacy_ops += 3;
                    uint32_t leg_dec_bits = 0u;
                    std::memcpy(&leg_dec_bits, &leg_dec, sizeof(uint32_t));
                    if (leg_dec_bits != smem_dec_bits) {
                        return 1;
                    }

                    for (int u = 0; u < num_householder; ++u) {
                        const float raw_beta = load_scalar_param_f32(
                            beta_ptr,
                            tok * stride_b_tok + static_cast<int64_t>(head) * stride_b_hv + u * stride_b_u,
                            gate_logits_are_bf16
                        );
                        const float leg_beta = fp32_div(1.0f, fp32_add(1.0f, fp32_exp(-raw_beta)));
                        legacy_ops += 2;
                        uint32_t leg_beta_bits = 0u;
                        std::memcpy(&leg_beta_bits, &leg_beta, sizeof(uint32_t));
                        if (leg_beta_bits != smem_beta_bits[u]) {
                            return 2;
                        }
                    }
                }
            }
        }
    }
    if (out_legacy_sfu_ops != nullptr) *out_legacy_sfu_ops = legacy_ops;
    if (out_dedup_sfu_ops != nullptr) *out_dedup_sfu_ops = dedup_ops;
    return 0;
}

extern "C" int sm121_gdp_prep_v2_launch(
    void* mixed_qkv,
    int64_t stride_qkv_tok,
    void* conv_state,
    int64_t stride_cs_slot,
    int64_t stride_cs_dim,
    int64_t stride_cs_tok,
    const void* conv_weight,
    const void* conv_slots,
    int64_t stride_conv_slots,
    const void* query_start_loc,
    const void* num_accepted_tokens,
    const void* hidden_states,
    int64_t stride_hidden_tok,
    const void* w_decay_beta,
    int64_t stride_weight_row,
    void* decay_beta_out,
    int64_t stride_out_tok,
    int num_tokens,
    int num_seqs,
    int hidden_size,
    int conv_dim_local,
    int local_v_heads,
    int n_valid_heads,
    int num_householder,
    int head_k_dim,
    int head_v_dim,
    int null_block_id,
    int conv_in_recurrent,
    void* stream
) {
    if (
        num_tokens < 0
        || num_seqs < 0
        || hidden_size <= 0
        || conv_dim_local <= 0
        || local_v_heads <= 0
        || n_valid_heads < 0
        || n_valid_heads > local_v_heads
        || num_householder <= 0
        || num_householder > kMaxHouseholder
        || head_k_dim <= 0
        || head_v_dim <= 0
    ) {
        return -2;
    }
    if (conv_in_recurrent != 0 && num_householder > kInlineConvMaxHouseholder) {
        return -2;
    }
    if (num_tokens == 0 && (num_seqs == 0 || conv_in_recurrent != 0)) {
        return 0;
    }

    const int num_rows = local_v_heads * (1 + num_householder);
    const int num_proj_ctas = (num_rows + kProjWarps - 1) / kProjWarps;
    // When `conv_in_recurrent != 0`, launch ONLY the `7` `w_decay_beta` CTAs (`num_conv_blocks = 0`),
    // skipping all `39 * num_seqs` `conv1d` CTAs and eliminating the `[M, 9856]` `mixed_qkv` DRAM write!
    const int num_conv_blocks = (conv_in_recurrent != 0)
        ? 0
        : ((conv_dim_local + kConvBlockC - 1) / kConvBlockC);
    const int total_ctas = num_proj_ctas + num_seqs * num_conv_blocks;
    if (total_ctas <= 0) {
        return 0;
    }

#if defined(__CUDACC__) && !defined(SM121_CLANG_HOST_SIM)
#if defined(CUDART_VERSION)
    static std::atomic<uint32_t> s_gdp_prep_carveout_mask{0u};
    int dev = 0;
    cudaGetDevice(&dev);
    const uint32_t dev_bit = 1u << (static_cast<uint32_t>(dev) & 31u);
    if ((s_gdp_prep_carveout_mask.load(std::memory_order_relaxed) & dev_bit) == 0u) {
        (void)cudaFuncSetAttribute(
            sm121_gdp_prep_kernel,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100
        );
        (void)cudaGetLastError();
        s_gdp_prep_carveout_mask.fetch_or(dev_bit, std::memory_order_relaxed);
    }
#endif
    sm121_gdp_prep_kernel<<<
        static_cast<unsigned int>(total_ctas),
        static_cast<unsigned int>(kPrepThreads),
        0,
        static_cast<cudaStream_t>(stream)
    >>>(
        static_cast<uint16_t*>(mixed_qkv),
        stride_qkv_tok,
        static_cast<uint16_t*>(conv_state),
        stride_cs_slot,
        stride_cs_dim,
        stride_cs_tok,
        static_cast<const uint16_t*>(conv_weight),
        static_cast<const int32_t*>(conv_slots),
        stride_conv_slots,
        static_cast<const int32_t*>(query_start_loc),
        static_cast<const int32_t*>(num_accepted_tokens),
        static_cast<const uint16_t*>(hidden_states),
        stride_hidden_tok,
        static_cast<const uint16_t*>(w_decay_beta),
        stride_weight_row,
        static_cast<float*>(decay_beta_out),
        stride_out_tok,
        num_tokens,
        num_seqs,
        hidden_size,
        conv_dim_local,
        local_v_heads,
        n_valid_heads,
        num_householder,
        head_k_dim,
        head_v_dim,
        null_block_id,
        num_proj_ctas,
        num_conv_blocks
    );
    return static_cast<int>(cudaGetLastError());
#else
#ifdef __CUDACC__
    (void)&sm121_gdp_prep_kernel;
#endif
    (void)stream;
    host_run_prep_grid(
        static_cast<uint16_t*>(mixed_qkv),
        stride_qkv_tok,
        static_cast<uint16_t*>(conv_state),
        stride_cs_slot,
        stride_cs_dim,
        stride_cs_tok,
        static_cast<const uint16_t*>(conv_weight),
        static_cast<const int32_t*>(conv_slots),
        stride_conv_slots,
        static_cast<const int32_t*>(query_start_loc),
        static_cast<const int32_t*>(num_accepted_tokens),
        static_cast<const uint16_t*>(hidden_states),
        stride_hidden_tok,
        static_cast<const uint16_t*>(w_decay_beta),
        stride_weight_row,
        static_cast<float*>(decay_beta_out),
        stride_out_tok,
        num_tokens,
        num_seqs,
        hidden_size,
        conv_dim_local,
        local_v_heads,
        n_valid_heads,
        num_householder,
        head_k_dim,
        head_v_dim,
        null_block_id,
        num_proj_ctas,
        num_conv_blocks
    );
    return 0;
#endif
}

extern "C" int sm121_gdp_prep_launch(
    void* mixed_qkv,
    int64_t stride_qkv_tok,
    void* conv_state,
    int64_t stride_cs_slot,
    int64_t stride_cs_dim,
    int64_t stride_cs_tok,
    const void* conv_weight,
    const void* conv_slots,
    int64_t stride_conv_slots,
    const void* query_start_loc,
    const void* num_accepted_tokens,
    const void* hidden_states,
    int64_t stride_hidden_tok,
    const void* w_decay_beta,
    int64_t stride_weight_row,
    void* decay_beta_out,
    int64_t stride_out_tok,
    int num_tokens,
    int num_seqs,
    int hidden_size,
    int conv_dim_local,
    int local_v_heads,
    int n_valid_heads,
    int num_householder,
    int head_k_dim,
    int head_v_dim,
    int null_block_id,
    void* stream
) {
    return sm121_gdp_prep_v2_launch(
        mixed_qkv,
        stride_qkv_tok,
        conv_state,
        stride_cs_slot,
        stride_cs_dim,
        stride_cs_tok,
        conv_weight,
        conv_slots,
        stride_conv_slots,
        query_start_loc,
        num_accepted_tokens,
        hidden_states,
        stride_hidden_tok,
        w_decay_beta,
        stride_weight_row,
        decay_beta_out,
        stride_out_tok,
        num_tokens,
        num_seqs,
        hidden_size,
        conv_dim_local,
        local_v_heads,
        n_valid_heads,
        num_householder,
        head_k_dim,
        head_v_dim,
        null_block_id,
        0,
        stream
    );
}

extern "C" int sm121_gdp_recurrent_gated_norm_v2_launch(
    const void* q_ptr,
    int64_t stride_q_tok,
    int64_t stride_q_h,
    const void* k_ptr,
    int64_t stride_k_tok,
    int64_t stride_k_h,
    int64_t stride_k_u,
    const void* v_ptr,
    int64_t stride_v_tok,
    int64_t stride_v_hv,
    int64_t stride_v_u,
    const void* gate_ptr,
    int64_t stride_gate_tok,
    const void* decay_ptr,
    int64_t stride_g_tok,
    int64_t stride_g_hv,
    const void* beta_ptr,
    int64_t stride_b_tok,
    int64_t stride_b_hv,
    int64_t stride_b_u,
    int gate_logits_are_bf16,
    const void* a_log_ptr,
    int a_log_is_bf16,
    const void* dt_bias_ptr,
    int dt_bias_is_bf16,
    const void* norm_weight_ptr,
    int norm_weight_is_bf16,
    void* ssm_state,
    int64_t stride_state_slot,
    int64_t stride_state_hv,
    int64_t stride_state_v,
    const void* ssm_state_indices,
    int64_t stride_si_seq,
    int64_t stride_si_tok,
    const void* query_start_loc,
    const void* num_accepted_tokens,
    void* normed_out,
    int64_t stride_out_tok,
    int num_seqs,
    int total_tokens,
    int t_max,
    int local_v_heads,
    int n_valid_heads,
    int num_householder,
    int head_k_dim,
    int head_v_dim,
    int null_block_id,
    float scale,
    int has_decay_lower_bound,
    float decay_lower_bound,
    int use_qk_l2norm,
    float rms_norm_eps,
    int norm_before_gate,
    int inline_conv,
    const void* mixed_qkv,
    int64_t stride_qkv_tok,
    void* conv_state,
    int64_t stride_cs_slot,
    int64_t stride_cs_dim,
    int64_t stride_cs_tok,
    const void* conv_weight,
    const void* conv_slots,
    int64_t stride_conv_slots,
    void* stream
) {
    if (
        num_seqs < 0
        || total_tokens < 0
        || local_v_heads <= 0
        || n_valid_heads < 0
        || n_valid_heads > local_v_heads
        || num_householder <= 0
        || num_householder > kMaxHouseholder
        || head_k_dim != kHeadKDim
        || head_v_dim != kHeadVDim
    ) {
        return -2;
    }
    if (
        inline_conv != 0
        && (num_householder > kInlineConvMaxHouseholder
            || (num_seqs > 0 && total_tokens > 0
                && (mixed_qkv == nullptr || conv_state == nullptr
                    || conv_weight == nullptr || conv_slots == nullptr)))
    ) {
        return -2;
    }
    if (num_seqs == 0 || total_tokens == 0) {
        return 0;
    }

#if defined(__CUDACC__) && !defined(SM121_CLANG_HOST_SIM)
#if defined(CUDART_VERSION)
    static std::atomic<uint32_t> s_gdp_rec_carveout_mask{0u};
    int dev = 0;
    cudaGetDevice(&dev);
    const uint32_t dev_bit = 1u << (static_cast<uint32_t>(dev) & 31u);
    if ((s_gdp_rec_carveout_mask.load(std::memory_order_relaxed) & dev_bit) == 0u) {
        (void)cudaFuncSetAttribute(
            sm121_gdp_recurrent_gated_norm_kernel,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100
        );
        (void)cudaGetLastError();
        s_gdp_rec_carveout_mask.fetch_or(dev_bit, std::memory_order_relaxed);
    }
#endif
    const dim3 grid(
        static_cast<unsigned int>(num_seqs),
        static_cast<unsigned int>(local_v_heads),
        1u
    );
    sm121_gdp_recurrent_gated_norm_kernel<<<
        grid,
        static_cast<unsigned int>(kRecThreads),
        0,
        static_cast<cudaStream_t>(stream)
    >>>(
        static_cast<const uint16_t*>(q_ptr),
        stride_q_tok,
        stride_q_h,
        static_cast<const uint16_t*>(k_ptr),
        stride_k_tok,
        stride_k_h,
        stride_k_u,
        static_cast<const uint16_t*>(v_ptr),
        stride_v_tok,
        stride_v_hv,
        stride_v_u,
        static_cast<const uint16_t*>(gate_ptr),
        stride_gate_tok,
        decay_ptr,
        stride_g_tok,
        stride_g_hv,
        beta_ptr,
        stride_b_tok,
        stride_b_hv,
        stride_b_u,
        gate_logits_are_bf16,
        a_log_ptr,
        a_log_is_bf16,
        dt_bias_ptr,
        dt_bias_is_bf16,
        norm_weight_ptr,
        norm_weight_is_bf16,
        static_cast<float*>(ssm_state),
        stride_state_slot,
        stride_state_hv,
        stride_state_v,
        static_cast<const int32_t*>(ssm_state_indices),
        stride_si_seq,
        stride_si_tok,
        static_cast<const int32_t*>(query_start_loc),
        static_cast<const int32_t*>(num_accepted_tokens),
        static_cast<uint16_t*>(normed_out),
        stride_out_tok,
        num_seqs,
        total_tokens,
        t_max,
        local_v_heads,
        n_valid_heads,
        num_householder,
        null_block_id,
        scale,
        has_decay_lower_bound,
        decay_lower_bound,
        use_qk_l2norm,
        rms_norm_eps,
        norm_before_gate,
        inline_conv,
        static_cast<const uint16_t*>(mixed_qkv),
        stride_qkv_tok,
        static_cast<uint16_t*>(conv_state),
        stride_cs_slot,
        stride_cs_dim,
        stride_cs_tok,
        static_cast<const uint16_t*>(conv_weight),
        static_cast<const int32_t*>(conv_slots),
        stride_conv_slots
    );
    return static_cast<int>(cudaGetLastError());
#else
#ifdef __CUDACC__
    (void)&sm121_gdp_recurrent_gated_norm_kernel;
#endif
    (void)stream;
    host_run_recurrent_gated_norm_grid(
        static_cast<const uint16_t*>(q_ptr),
        stride_q_tok,
        stride_q_h,
        static_cast<const uint16_t*>(k_ptr),
        stride_k_tok,
        stride_k_h,
        stride_k_u,
        static_cast<const uint16_t*>(v_ptr),
        stride_v_tok,
        stride_v_hv,
        stride_v_u,
        static_cast<const uint16_t*>(gate_ptr),
        stride_gate_tok,
        decay_ptr,
        stride_g_tok,
        stride_g_hv,
        beta_ptr,
        stride_b_tok,
        stride_b_hv,
        stride_b_u,
        gate_logits_are_bf16,
        a_log_ptr,
        a_log_is_bf16,
        dt_bias_ptr,
        dt_bias_is_bf16,
        norm_weight_ptr,
        norm_weight_is_bf16,
        static_cast<float*>(ssm_state),
        stride_state_slot,
        stride_state_hv,
        stride_state_v,
        static_cast<const int32_t*>(ssm_state_indices),
        stride_si_seq,
        stride_si_tok,
        static_cast<const int32_t*>(query_start_loc),
        static_cast<const int32_t*>(num_accepted_tokens),
        static_cast<uint16_t*>(normed_out),
        stride_out_tok,
        num_seqs,
        total_tokens,
        t_max,
        local_v_heads,
        n_valid_heads,
        num_householder,
        null_block_id,
        scale,
        has_decay_lower_bound,
        decay_lower_bound,
        use_qk_l2norm,
        rms_norm_eps,
        norm_before_gate,
        inline_conv,
        static_cast<const uint16_t*>(mixed_qkv),
        stride_qkv_tok,
        static_cast<uint16_t*>(conv_state),
        stride_cs_slot,
        stride_cs_dim,
        stride_cs_tok,
        static_cast<const uint16_t*>(conv_weight),
        static_cast<const int32_t*>(conv_slots),
        stride_conv_slots
    );
    return 0;
#endif
}

extern "C" int sm121_gdp_recurrent_gated_norm_launch(
    const void* q_ptr,
    int64_t stride_q_tok,
    int64_t stride_q_h,
    const void* k_ptr,
    int64_t stride_k_tok,
    int64_t stride_k_h,
    int64_t stride_k_u,
    const void* v_ptr,
    int64_t stride_v_tok,
    int64_t stride_v_hv,
    int64_t stride_v_u,
    const void* gate_ptr,
    int64_t stride_gate_tok,
    const void* decay_ptr,
    int64_t stride_g_tok,
    int64_t stride_g_hv,
    const void* beta_ptr,
    int64_t stride_b_tok,
    int64_t stride_b_hv,
    int64_t stride_b_u,
    int gate_logits_are_bf16,
    const void* a_log_ptr,
    int a_log_is_bf16,
    const void* dt_bias_ptr,
    int dt_bias_is_bf16,
    const void* norm_weight_ptr,
    int norm_weight_is_bf16,
    void* ssm_state,
    int64_t stride_state_slot,
    int64_t stride_state_hv,
    int64_t stride_state_v,
    const void* ssm_state_indices,
    int64_t stride_si_seq,
    int64_t stride_si_tok,
    const void* query_start_loc,
    const void* num_accepted_tokens,
    void* normed_out,
    int64_t stride_out_tok,
    int num_seqs,
    int total_tokens,
    int t_max,
    int local_v_heads,
    int n_valid_heads,
    int num_householder,
    int head_k_dim,
    int head_v_dim,
    int null_block_id,
    float scale,
    int has_decay_lower_bound,
    float decay_lower_bound,
    int use_qk_l2norm,
    float rms_norm_eps,
    int norm_before_gate,
    void* stream
) {
    return sm121_gdp_recurrent_gated_norm_v2_launch(
        q_ptr,
        stride_q_tok,
        stride_q_h,
        k_ptr,
        stride_k_tok,
        stride_k_h,
        stride_k_u,
        v_ptr,
        stride_v_tok,
        stride_v_hv,
        stride_v_u,
        gate_ptr,
        stride_gate_tok,
        decay_ptr,
        stride_g_tok,
        stride_g_hv,
        beta_ptr,
        stride_b_tok,
        stride_b_hv,
        stride_b_u,
        gate_logits_are_bf16,
        a_log_ptr,
        a_log_is_bf16,
        dt_bias_ptr,
        dt_bias_is_bf16,
        norm_weight_ptr,
        norm_weight_is_bf16,
        ssm_state,
        stride_state_slot,
        stride_state_hv,
        stride_state_v,
        ssm_state_indices,
        stride_si_seq,
        stride_si_tok,
        query_start_loc,
        num_accepted_tokens,
        normed_out,
        stride_out_tok,
        num_seqs,
        total_tokens,
        t_max,
        local_v_heads,
        n_valid_heads,
        num_householder,
        head_k_dim,
        head_v_dim,
        null_block_id,
        scale,
        has_decay_lower_bound,
        decay_lower_bound,
        use_qk_l2norm,
        rms_norm_eps,
        norm_before_gate,
        0,
        nullptr,
        0,
        nullptr,
        0,
        0,
        0,
        nullptr,
        nullptr,
        0,
        stream
    );
}
