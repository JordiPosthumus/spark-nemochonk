// SPDX-License-Identifier: Apache-2.0
// Ahead-of-Time SM121 (GB10) lossless BF12+CSR fast unpacker & fused Clamped-ReLU^2
// per-column zero-skipping GEMV (`ABI v1`).
//
// Attribution & Provenance:
// - Lossless packed-BF16 trunk concept & SM121 L2 cache discipline modeled on
//   Christopher Owen's `christopherowen/spark-ds41f` (Apache-2.0).
// - Exact `BF12CSRWeight` `[N/16, K/128, 3072]` dense tile layout (`sm_lo`, `sm_hi`,
//   `exp_lh`), 4-bit exponent LUT (`code == 15 -> +0.0 / CSR outlier`), and
//   `prmt.b32` register LUT decoder compatible with Luke Alonso's
//   `local-inference-lab/b12x` (`b12x.gemm.bf12_csr_gemv`, Apache-2.0).
// - Non-gated `ClampedReLU2FeedForward.w2` per-column zero-skipping adapted from
//   Alaistair Jerrom-Smith's `getrefined/nemochonk-flash-4x-dgx-spark` (Apache-2.0)
//   and Basalt's column-major zero-skipping concept (MIT).
//
// Dual-mode build:
// - Production SM121 shared library:
//     nvcc -O3 -arch=sm_121 -std=c++17 -shared -Xcompiler -fPIC -cudart shared \
//       bf12_unpack_gemm.cu -o /opt/spark-nemochonk/libbf12_unpack_gemm.so
// - Offline M3 C++17 `0-ULP` host verification library:
//     clang++ -x c++ -O2 -std=c++17 -Wall -Wextra -Werror -shared -fPIC \
//       bf12_unpack_gemm.cu -o libbf12_unpack_gemm_host.dylib

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#ifdef __CUDACC__
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#define BF12UG_HD __host__ __device__ __forceinline__
#define BF12UG_DEV __device__ __forceinline__
#else
#define BF12UG_HD inline
#define BF12UG_DEV inline

struct alignas(8) uint2 {
    uint32_t x;
    uint32_t y;
};

struct alignas(16) uint4 {
    uint32_t x;
    uint32_t y;
    uint32_t z;
    uint32_t w;
};
#endif

namespace {

constexpr int kBf12TileN = 16;
constexpr int kBf12ChunkK = 128;
constexpr int kBf12ChunkBytes = 3072;
constexpr int kBf12MaxIndex = 65535;
constexpr int kRowGroupM = 8;
constexpr int kColSkipWarpCols = 128;  // 32 lanes x 4 output cols/lane
[[maybe_unused]] constexpr int kColSkipUnroll = 8;

BF12UG_HD uint32_t f32_to_u32(float f) {
#ifdef __CUDA_ARCH__
    return __float_as_uint(f);
#else
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
#endif
}

BF12UG_HD float u32_to_f32(uint32_t u) {
#ifdef __CUDA_ARCH__
    return __uint_as_float(u);
#else
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
#endif
}

BF12UG_HD float bf16_to_f32(uint16_t b) {
    return u32_to_f32(static_cast<uint32_t>(b) << 16);
}

// Exact IEEE-754 round-to-nearest-even binary32 -> bfloat16 matching `cvt.rn.bf16.f32`
// and PyTorch `.to(torch.bfloat16)` across normals, subnormals, +/-0.0, +/-Inf, and NaN.
BF12UG_HD uint16_t f32_to_bf16_rn(float val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint16_t r;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(val));
    return r;
#else
    uint32_t bits = f32_to_u32(val);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040u);
    }
    if ((bits & 0x7FFFFFFFu) == 0x7F800000u) {
        return static_cast<uint16_t>(bits >> 16);
    }
    const uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return static_cast<uint16_t>(bits >> 16);
#endif
}

BF12UG_HD uint32_t prmt_b32(uint32_t a, uint32_t b, uint32_t sel) {
#ifdef __CUDA_ARCH__
    return __byte_perm(a, b, sel);
#else
    uint8_t bytes[8];
    for (int i = 0; i < 4; ++i) {
        bytes[i] = static_cast<uint8_t>((a >> (8 * i)) & 0xFFu);
        bytes[4 + i] = static_cast<uint8_t>((b >> (8 * i)) & 0xFFu);
    }
    uint32_t out = 0;
    for (int i = 0; i < 4; ++i) {
        const uint32_t nib = (sel >> (4 * i)) & 0xFu;
        uint8_t chosen = bytes[nib & 0x7u];
        if ((nib & 0x8u) != 0u) {
            chosen = (chosen & 0x80u) ? 0xFFu : 0x00u;
        }
        out |= static_cast<uint32_t>(chosen) << (8 * i);
    }
    return out;
#endif
}

BF12UG_HD uint32_t ld_stream_u32(const void* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t v;
    asm("ld.global.nc.L1::no_allocate.L2::evict_first.u32 %0, [%1];"
        : "=r"(v)
        : "l"(ptr));
    return v;
#elif defined(__CUDA_ARCH__)
    return __ldg(static_cast<const uint32_t*>(ptr));
#else
    uint32_t v = 0;
    std::memcpy(&v, ptr, sizeof(v));
    return v;
#endif
}

BF12UG_HD uint4 ld_stream_u4(const void* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 v;
    asm("ld.global.nc.L1::no_allocate.L2::evict_first.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr));
    return v;
#elif defined(__CUDA_ARCH__)
    return __ldg(static_cast<const uint4*>(ptr));
#else
    uint4 v{};
    std::memcpy(&v, ptr, sizeof(v));
    return v;
#endif
}

// Decode 4 packed BF12 weights (`sm4` = 4 sign+mantissa bytes, `nib4_u16` = 4 4-bit
// exponent LUT codes in bits [15:0]) into two packed `bf16x2` words (`out01`, `out23`),
// matching `b12x` `_decode_bf12x4_lut` bit-for-bit across all 65,536 BF16 values.
BF12UG_HD void decode_bf12x4_lut(
    uint32_t sm4,
    uint32_t nib4_u16,
    uint32_t lut0,
    uint32_t lut1,
    uint32_t lut2,
    uint32_t lut3,
    uint32_t& out01,
    uint32_t& out23
) {
    const uint32_t sel3 = nib4_u16 & 0x7777u;
    const uint32_t lo4 = prmt_b32(lut0, lut1, sel3);
    const uint32_t hi4 = prmt_b32(lut2, lut3, sel3);
    const uint32_t b3 = (nib4_u16 >> 3) & 0x1111u;
    const uint32_t mask4 = prmt_b32(0x0000FF00u, 0u, b3);
    const uint32_t e4 = (mask4 & hi4) | (~mask4 & lo4);

    const uint32_t sm_m = sm4 & 0x7F7F7F7Fu;
    const uint32_t sm_s = sm4 & 0x80808080u;
    const uint32_t bf01_sm = prmt_b32(sm_m, sm_s, 0x5140u);
    const uint32_t bf23_sm = prmt_b32(sm_m, sm_s, 0x7362u);
    const uint32_t e01 = prmt_b32(e4, 0u, 0x4140u) << 7;
    const uint32_t e23 = prmt_b32(e4, 0u, 0x4342u) << 7;
    out01 = bf01_sm | e01;
    out23 = bf23_sm | e23;
}

// Exact Mistral/vLLM `_clamped_relu2_kernel` formula (`vllm/.../nvidia/mlp.py`):
//   x = float32(h1_bf16)
//   clamped = clamp_scale * tanhf(x * inv_clamp_scale)
//   relu = maximum(0.0f, clamped, PropagateNan.ALL)
//   out_bf16 = bf16_rne(relu * relu)
BF12UG_HD float mistral_clamped_relu2_f32(
    uint16_t h1_bf16,
    float clamp_scale,
    float inv_clamp_scale
) {
    const float x = bf16_to_f32(h1_bf16);
    const float clamped = clamp_scale * ::tanhf(x * inv_clamp_scale);
#ifdef __CUDA_ARCH__
    const float relu = isnan(clamped) ? clamped : (clamped > 0.0f ? clamped : 0.0f);
#else
    const float relu = std::isnan(clamped) ? clamped : (clamped > 0.0f ? clamped : 0.0f);
#endif
    const uint16_t sq_bf16 = f32_to_bf16_rn(relu * relu);
    return bf16_to_f32(sq_bf16);
}

BF12UG_HD int csr_find_row(const int32_t* row_ptr, int num_rows, int idx) {
    int lo = 0;
    int hi = num_rows;
    while (lo + 1 < hi) {
        const int mid = (lo + hi) >> 1;
        if (row_ptr[mid] <= idx) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

struct WorkspaceLayout {
    float* x_act;          // [M, K]
    uint16_t* active_cols; // [num_rg, K]
    int32_t* active_cnts;  // [num_rg]
};

static inline size_t align_up_256(size_t n) {
    return (n + 255u) & ~static_cast<size_t>(255u);
}

static inline size_t compute_workspace_bytes(int max_m, int max_k) {
    if (max_m <= 0 || max_k <= 0) return 256u;
    const size_t num_rg = static_cast<size_t>((max_m + kRowGroupM - 1) / kRowGroupM);
    const size_t x_bytes = align_up_256(static_cast<size_t>(max_m) * static_cast<size_t>(max_k) * sizeof(float));
    const size_t cols_bytes = align_up_256(num_rg * static_cast<size_t>(max_k) * sizeof(uint16_t));
    const size_t cnt_bytes = align_up_256(num_rg * sizeof(int32_t));
    return x_bytes + cols_bytes + cnt_bytes;
}

static inline WorkspaceLayout slice_workspace(void* ws, int m, int k) {
    const size_t num_rg = static_cast<size_t>((m + kRowGroupM - 1) / kRowGroupM);
    uint8_t* base = static_cast<uint8_t*>(ws);
    const size_t x_bytes = align_up_256(static_cast<size_t>(m) * static_cast<size_t>(k) * sizeof(float));
    const size_t cols_bytes = align_up_256(num_rg * static_cast<size_t>(k) * sizeof(uint16_t));
    WorkspaceLayout out{};
    out.x_act = reinterpret_cast<float*>(base);
    out.active_cols = reinterpret_cast<uint16_t*>(base + x_bytes);
    out.active_cnts = reinterpret_cast<int32_t*>(base + x_bytes + cols_bytes);
    return out;
}

#ifdef __CUDACC__

// ---------------------------------------------------------------------------
// Target 1: `BF12CSRWeight` -> BF16 `[N, K]` AoT SM121 Unpack Kernels
// ---------------------------------------------------------------------------
__global__ void bf12_dense_unpack_kernel(
    const uint8_t* __restrict__ packed_dense,
    uint16_t* __restrict__ out_bf16,
    int K,
    int kc_count,
    uint32_t lut0,
    uint32_t lut1,
    uint32_t lut2,
    uint32_t lut3
) {
    __shared__ __align__(16) uint4 s_exp[64];

    const int tile_idx = static_cast<int>(blockIdx.x);
    const int nt = tile_idx / kc_count;
    const int kc = tile_idx % kc_count;
    const int tid = static_cast<int>(threadIdx.x);  // 0..127

    const uint8_t* tile_base =
        packed_dense + static_cast<size_t>(tile_idx) * kBf12ChunkBytes;

    if (tid < 64) {
        s_exp[tid] = ld_stream_u4(tile_base + 2048 + tid * 16);
    }
    __syncthreads();

    const int row_in_tile = tid >> 3;       // 0..15
    const int half = row_in_tile >> 3;      // 0..1
    const int g = row_in_tile & 7;          // 0..7
    const int seg = tid & 7;                // 0..7 (16 BF16 cols per thread)
    const int q = seg >> 1;                 // 0..3
    const int sub = seg & 1;                // 0..1

    const uint4 sm16 = ld_stream_u4(tile_base + half * 1024 + g * 128 + seg * 16);
    const uint2 exp8 = reinterpret_cast<const uint2*>(s_exp)[(g * 4 + q) * 4 + half * 2 + sub];

    uint4 out0, out1;
    decode_bf12x4_lut(sm16.x, exp8.x & 0xFFFFu, lut0, lut1, lut2, lut3, out0.x, out0.y);
    decode_bf12x4_lut(sm16.y, exp8.x >> 16,     lut0, lut1, lut2, lut3, out0.z, out0.w);
    decode_bf12x4_lut(sm16.z, exp8.y & 0xFFFFu, lut0, lut1, lut2, lut3, out1.x, out1.y);
    decode_bf12x4_lut(sm16.w, exp8.y >> 16,     lut0, lut1, lut2, lut3, out1.z, out1.w);

    const size_t row = static_cast<size_t>(nt * kBf12TileN + row_in_tile);
    const size_t col = static_cast<size_t>(kc * kBf12ChunkK + seg * 16);
    uint4* dst = reinterpret_cast<uint4*>(out_bf16 + row * static_cast<size_t>(K) + col);
    dst[0] = out0;
    dst[1] = out1;
}

__global__ void bf12_csr_scatter_kernel(
    const int32_t* __restrict__ csr_row_ptr,
    const uint32_t* __restrict__ csr_col_val,
    uint16_t* __restrict__ out_bf16,
    int N,
    int K,
    int nnz
) {
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= nnz) return;
    const int row = csr_find_row(csr_row_ptr, N, idx);
    const uint32_t cv = ld_stream_u32(csr_col_val + idx);
    const uint32_t col = cv & 0xFFFFu;
    if (col < static_cast<uint32_t>(K)) {
        out_bf16[static_cast<size_t>(row) * static_cast<size_t>(K) + col] =
            static_cast<uint16_t>(cv >> 16);
    }
}

// ---------------------------------------------------------------------------
// Target 2: `BF12ColSkipWeight` `[K, N]` -> Transposed `[N, K]` Unpack Kernels
// ---------------------------------------------------------------------------
__global__ void bf12_colskip_dense_unpack_nk_kernel(
    const uint8_t* __restrict__ sm_u8,
    const uint8_t* __restrict__ exp4_u8,
    uint16_t* __restrict__ out_bf16_nk,
    int N,
    int K,
    int grid_n,
    uint32_t lut0,
    uint32_t lut1,
    uint32_t lut2,
    uint32_t lut3
) {
    __shared__ uint16_t s_tile[32][33];

    const int tile_idx = static_cast<int>(blockIdx.x);
    const int bk = tile_idx / grid_n;
    const int bn = tile_idx % grid_n;
    const int tid = static_cast<int>(threadIdx.x);  // 0..255

    const int dk_r = tid >> 3;        // 0..31
    const int dn_grp = tid & 7;       // 0..7 (4 N-cols per thread)
    const int k_r = bk * 32 + dk_r;
    const int n_r = bn * 32 + dn_grp * 4;

    if (k_r < K && n_r < N) {
        const uint32_t sm4 = ld_stream_u32(sm_u8 + static_cast<size_t>(k_r) * N + n_r);
        const uint8_t* exp_ptr = exp4_u8 + static_cast<size_t>(k_r) * (N / 2) + (n_r / 2);
        const uint32_t exp_word = ld_stream_u32(
            reinterpret_cast<const void*>(reinterpret_cast<uintptr_t>(exp_ptr) & ~uintptr_t(3u))
        );
        const uint32_t exp2 = ((reinterpret_cast<uintptr_t>(exp_ptr) & 2u) != 0u)
            ? (exp_word >> 16)
            : (exp_word & 0xFFFFu);

        uint32_t w01, w23;
        decode_bf12x4_lut(sm4, exp2, lut0, lut1, lut2, lut3, w01, w23);
        s_tile[dk_r][dn_grp * 4 + 0] = static_cast<uint16_t>(w01 & 0xFFFFu);
        s_tile[dk_r][dn_grp * 4 + 1] = static_cast<uint16_t>(w01 >> 16);
        s_tile[dk_r][dn_grp * 4 + 2] = static_cast<uint16_t>(w23 & 0xFFFFu);
        s_tile[dk_r][dn_grp * 4 + 3] = static_cast<uint16_t>(w23 >> 16);
    }
    __syncthreads();

    const int dn_w = tid >> 3;        // 0..31
    const int dk_grp = tid & 7;       // 0..7 (4 K-cols per thread)
    const int n_w = bn * 32 + dn_w;
    const int k_w = bk * 32 + dk_grp * 4;

    if (n_w < N && k_w < K) {
        const uint32_t p0 = static_cast<uint32_t>(s_tile[dk_grp * 4 + 0][dn_w]) |
                            (static_cast<uint32_t>(s_tile[dk_grp * 4 + 1][dn_w]) << 16);
        const uint32_t p1 = static_cast<uint32_t>(s_tile[dk_grp * 4 + 2][dn_w]) |
                            (static_cast<uint32_t>(s_tile[dk_grp * 4 + 3][dn_w]) << 16);
        *reinterpret_cast<uint2*>(out_bf16_nk + static_cast<size_t>(n_w) * K + k_w) =
            make_uint2(p0, p1);
    }
}

__global__ void bf12_colskip_csr_scatter_nk_kernel(
    const int32_t* __restrict__ csr_row_ptr,
    const uint32_t* __restrict__ csr_col_val,
    uint16_t* __restrict__ out_bf16_nk,
    int N,
    int K,
    int nnz
) {
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= nnz) return;
    const int k = csr_find_row(csr_row_ptr, K, idx);
    const uint32_t cv = ld_stream_u32(csr_col_val + idx);
    const uint32_t n = cv & 0xFFFFu;
    if (n < static_cast<uint32_t>(N)) {
        out_bf16_nk[static_cast<size_t>(n) * static_cast<size_t>(K) + static_cast<size_t>(k)] =
            static_cast<uint16_t>(cv >> 16);
    }
}

// ---------------------------------------------------------------------------
// Target 2: Stage-1 Fused Clamped-ReLU^2 + Active Column Compaction Kernel
// ---------------------------------------------------------------------------
__global__ void bf12_stage1_relu2_compact_kernel(
    const uint16_t* __restrict__ x_in_bf16,
    float* __restrict__ x_act_out,
    uint16_t* __restrict__ active_cols_out,
    int32_t* __restrict__ active_cnts_out,
    int M,
    int K,
    int fuse_relu2,
    float clamp_scale,
    float inv_clamp_scale
) {
    // Supports K up to 16,384 (512 32-column groups).
    __shared__ uint32_t s_mask[512];
    __shared__ int32_t s_pre[513];
    __shared__ int32_t s_warp_sum[16];

    const int rg = static_cast<int>(blockIdx.x);
    const int m0 = rg * kRowGroupM;
    const int m_cnt = min(kRowGroupM, M - m0);
    const int tid = static_cast<int>(threadIdx.x);  // 0..255 (8 warps)
    const int w = tid >> 5;
    const int l = tid & 31;
    const int G = (K + 31) >> 5;

    for (int g = w; g < G; g += 8) {
        const int k = g * 32 + l;
        bool any_nz = false;
        if (k < K) {
            for (int dm = 0; dm < m_cnt; ++dm) {
                const uint16_t raw =
                    x_in_bf16[static_cast<size_t>(m0 + dm) * static_cast<size_t>(K) + k];
                const float val = fuse_relu2
                    ? mistral_clamped_relu2_f32(raw, clamp_scale, inv_clamp_scale)
                    : bf16_to_f32(raw);
                x_act_out[static_cast<size_t>(m0 + dm) * static_cast<size_t>(K) + k] = val;
                any_nz = any_nz || (val != 0.0f);
            }
        }
        const uint32_t m_bits = __ballot_sync(~0u, any_nz);
        if (l == 0) {
            s_mask[g] = m_bits;
        }
    }
    __syncthreads();

    // Two-level prefix scan over G <= 512 groups (16 blocks of 32 groups):
    if (w == 0 && l < 16) {
        int blk_sum = 0;
        const int g_base = l * 32;
        for (int i = 0; i < 32 && (g_base + i) < G; ++i) {
            blk_sum += __popc(s_mask[g_base + i]);
        }
        int scan = blk_sum;
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            const int up = __shfl_up_sync(0xFFFFu, scan, off);
            if (l >= off) scan += up;
        }
        s_warp_sum[l] = scan - blk_sum;
    }
    __syncthreads();

    for (int blk = w; blk < 16; blk += 8) {
        const int g = blk * 32 + l;
        const int cnt = (g < G) ? __popc(s_mask[g]) : 0;
        int scan = cnt;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int up = __shfl_up_sync(~0u, scan, off);
            if (l >= off) scan += up;
        }
        if (g < G) {
            s_pre[g] = s_warp_sum[blk] + (scan - cnt);
        }
        if (g == G - 1) {
            s_pre[G] = s_warp_sum[blk] + scan;
        }
    }
    __syncthreads();

    const int T = (G > 0) ? s_pre[G] : 0;
    if (tid == 0) {
        active_cnts_out[rg] = T;
    }
    uint16_t* rg_cols = active_cols_out + static_cast<size_t>(rg) * static_cast<size_t>(K);
    for (int g = w; g < G; g += 8) {
        const uint32_t m_bits = s_mask[g];
        if (((m_bits >> l) & 1u) != 0u) {
            const int pos = s_pre[g] + __popc(m_bits & ((1u << l) - 1u));
            rg_cols[pos] = static_cast<uint16_t>(g * 32 + l);
        }
    }
}

// ---------------------------------------------------------------------------
// Target 2: Stage-2 Per-Column Zero-Skipping BF12+CSR GEMV Kernel (`0-ULP`)
// ---------------------------------------------------------------------------
template <int M_SPEC>
__device__ __forceinline__ void bf12_colskip_gemv_body(
    const float* __restrict__ x_act,
    const uint8_t* __restrict__ sm_u8,
    const uint8_t* __restrict__ exp4_u8,
    const int32_t* __restrict__ csr_row_ptr,
    const uint32_t* __restrict__ csr_col_val,
    const uint16_t* __restrict__ bias_bf16,
    const uint16_t* __restrict__ active_cols,
    const int32_t* __restrict__ active_cnts,
    uint16_t* __restrict__ out_bf16,
    float* __restrict__ out_f32_opt,
    int M,
    int N,
    int K,
    int nnz,
    uint32_t lut0,
    uint32_t lut1,
    uint32_t lut2,
    uint32_t lut3,
    uint16_t* s_row_bf16
) {
    const int bn = static_cast<int>(blockIdx.x);
    const int rg = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);  // 0..31 (1 warp = 128 output cols)
    const int n0 = bn * kColSkipWarpCols;
    const int col = n0 + lane * 4;
    const bool lane_valid = (col < N);
    const int m0 = rg * kRowGroupM;
    const int m_cnt = (M_SPEC > 0) ? M_SPEC : min(kRowGroupM, M - m0);

    constexpr int MAX_M = (M_SPEC > 0) ? M_SPEC : kRowGroupM;
    float acc[MAX_M][4];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        acc[m][0] = 0.0f;
        acc[m][1] = 0.0f;
        acc[m][2] = 0.0f;
        acc[m][3] = 0.0f;
    }

    const int T = active_cnts[rg];
    const uint16_t* rg_cols = active_cols + static_cast<size_t>(rg) * static_cast<size_t>(K);
    const int exp_words_valid = min(16, max(0, (N - n0) / 8));

    for (int i0 = 0; i0 < T; i0 += kColSkipUnroll) {
        int c[kColSkipUnroll];
        uint32_t sm4[kColSkipUnroll];
        uint32_t exp2[kColSkipUnroll];

        #pragma unroll
        for (int u = 0; u < kColSkipUnroll; ++u) {
            const bool ok = (i0 + u) < T;
            const int k = ok ? static_cast<int>(rg_cols[i0 + u]) : -1;
            c[u] = k;
            sm4[u] = (ok && lane_valid)
                ? ld_stream_u32(sm_u8 + static_cast<size_t>(k) * static_cast<size_t>(N) + col)
                : 0u;
            const uint32_t raw_e = (ok && lane < exp_words_valid)
                ? ld_stream_u32(
                      exp4_u8 + static_cast<size_t>(k) * static_cast<size_t>(N / 2) +
                      (n0 / 2) + lane * 4
                  )
                : 0u;
            const uint32_t pair_e = __shfl_sync(~0u, raw_e, lane >> 1);
            exp2[u] = (lane & 1) ? (pair_e >> 16) : (pair_e & 0xFFFFu);
        }

        #pragma unroll
        for (int u = 0; u < kColSkipUnroll; ++u) {
            const int k = c[u];
            if (k >= 0) {
                uint32_t w01 = 0u, w23 = 0u;
                decode_bf12x4_lut(sm4[u], exp2[u], lut0, lut1, lut2, lut3, w01, w23);
                uint16_t wb[4] = {
                    static_cast<uint16_t>(w01 & 0xFFFFu),
                    static_cast<uint16_t>(w01 >> 16),
                    static_cast<uint16_t>(w23 & 0xFFFFu),
                    static_cast<uint16_t>(w23 >> 16),
                };

                if (nnz > 0) {
                    const int s_ptr = csr_row_ptr[k];
                    const int e_ptr = csr_row_ptr[k + 1];
                    if (s_ptr < e_ptr) {
                        s_row_bf16[lane * 4 + 0] = wb[0];
                        s_row_bf16[lane * 4 + 1] = wb[1];
                        s_row_bf16[lane * 4 + 2] = wb[2];
                        s_row_bf16[lane * 4 + 3] = wb[3];
                        __syncwarp();
                        for (int idx = s_ptr + lane; idx < e_ptr; idx += 32) {
                            const uint32_t cv = ld_stream_u32(csr_col_val + idx);
                            const int rel_n = static_cast<int>(cv & 0xFFFFu) - n0;
                            if (static_cast<uint32_t>(rel_n) < 128u) {
                                s_row_bf16[rel_n] = static_cast<uint16_t>(cv >> 16);
                            }
                        }
                        __syncwarp();
                        wb[0] = s_row_bf16[lane * 4 + 0];
                        wb[1] = s_row_bf16[lane * 4 + 1];
                        wb[2] = s_row_bf16[lane * 4 + 2];
                        wb[3] = s_row_bf16[lane * 4 + 3];
                        __syncwarp();
                    }
                }

                const float wf0 = bf16_to_f32(wb[0]);
                const float wf1 = bf16_to_f32(wb[1]);
                const float wf2 = bf16_to_f32(wb[2]);
                const float wf3 = bf16_to_f32(wb[3]);

                #pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (M_SPEC > 0 || m < m_cnt) {
                        const float xm =
                            x_act[static_cast<size_t>(m0 + m) * static_cast<size_t>(K) + k];
                        if (xm != 0.0f) {
                            acc[m][0] = fmaf(xm, wf0, acc[m][0]);
                            acc[m][1] = fmaf(xm, wf1, acc[m][1]);
                            acc[m][2] = fmaf(xm, wf2, acc[m][2]);
                            acc[m][3] = fmaf(xm, wf3, acc[m][3]);
                        }
                    }
                }
            }
        }
    }

    if (!lane_valid) return;

    float bias_f[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (bias_bf16 != nullptr) {
        const uint2 b2 = *reinterpret_cast<const uint2*>(bias_bf16 + col);
        bias_f[0] = bf16_to_f32(static_cast<uint16_t>(b2.x & 0xFFFFu));
        bias_f[1] = bf16_to_f32(static_cast<uint16_t>(b2.x >> 16));
        bias_f[2] = bf16_to_f32(static_cast<uint16_t>(b2.y & 0xFFFFu));
        bias_f[3] = bf16_to_f32(static_cast<uint16_t>(b2.y >> 16));
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (M_SPEC > 0 || m < m_cnt) {
            const size_t out_off = static_cast<size_t>(m0 + m) * static_cast<size_t>(N) + col;
            if (out_f32_opt != nullptr) {
                out_f32_opt[out_off + 0] = acc[m][0];
                out_f32_opt[out_off + 1] = acc[m][1];
                out_f32_opt[out_off + 2] = acc[m][2];
                out_f32_opt[out_off + 3] = acc[m][3];
            }
            uint16_t y0 = f32_to_bf16_rn(acc[m][0]);
            uint16_t y1 = f32_to_bf16_rn(acc[m][1]);
            uint16_t y2 = f32_to_bf16_rn(acc[m][2]);
            uint16_t y3 = f32_to_bf16_rn(acc[m][3]);
            if (bias_bf16 != nullptr) {
                y0 = f32_to_bf16_rn(bf16_to_f32(y0) + bias_f[0]);
                y1 = f32_to_bf16_rn(bf16_to_f32(y1) + bias_f[1]);
                y2 = f32_to_bf16_rn(bf16_to_f32(y2) + bias_f[2]);
                y3 = f32_to_bf16_rn(bf16_to_f32(y3) + bias_f[3]);
            }
            *reinterpret_cast<uint2*>(out_bf16 + out_off) = make_uint2(
                static_cast<uint32_t>(y0) | (static_cast<uint32_t>(y1) << 16),
                static_cast<uint32_t>(y2) | (static_cast<uint32_t>(y3) << 16)
            );
        }
    }
}

template <int M_SPEC>
__global__ void bf12_colskip_gemv_kernel(
    const float* __restrict__ x_act,
    const uint8_t* __restrict__ sm_u8,
    const uint8_t* __restrict__ exp4_u8,
    const int32_t* __restrict__ csr_row_ptr,
    const uint32_t* __restrict__ csr_col_val,
    const uint16_t* __restrict__ bias_bf16,
    const uint16_t* __restrict__ active_cols,
    const int32_t* __restrict__ active_cnts,
    uint16_t* __restrict__ out_bf16,
    float* __restrict__ out_f32_opt,
    int M,
    int N,
    int K,
    int nnz,
    uint32_t lut0,
    uint32_t lut1,
    uint32_t lut2,
    uint32_t lut3
) {
    __shared__ uint16_t s_row_bf16[128];
    bf12_colskip_gemv_body<M_SPEC>(
        x_act,
        sm_u8,
        exp4_u8,
        csr_row_ptr,
        csr_col_val,
        bias_bf16,
        active_cols,
        active_cnts,
        out_bf16,
        out_f32_opt,
        M,
        N,
        K,
        nnz,
        lut0,
        lut1,
        lut2,
        lut3,
        s_row_bf16
    );
}

#else  // !__CUDACC__ — Bit-exact C++17 host CTA/warp execution of the identical kernels

static void host_unpack_csr_to_bf16(
    const uint8_t* packed_dense,
    const int32_t* csr_row_ptr,
    const uint32_t* csr_col_val,
    uint16_t* out_bf16,
    int N,
    int K,
    int nnz,
    uint32_t lut0,
    uint32_t lut1,
    uint32_t lut2,
    uint32_t lut3
) {
    const int nt_count = N / kBf12TileN;
    const int kc_count = K / kBf12ChunkK;
    const int num_tiles = nt_count * kc_count;

    for (int tile_idx = 0; tile_idx < num_tiles; ++tile_idx) {
        const int nt = tile_idx / kc_count;
        const int kc = tile_idx % kc_count;
        const uint8_t* tile_base =
            packed_dense + static_cast<size_t>(tile_idx) * kBf12ChunkBytes;

        alignas(16) uint4 s_exp[64];
        for (int tid = 0; tid < 64; ++tid) {
            s_exp[tid] = ld_stream_u4(tile_base + 2048 + tid * 16);
        }

        for (int tid = 0; tid < 128; ++tid) {
            const int row_in_tile = tid >> 3;
            const int half = row_in_tile >> 3;
            const int g = row_in_tile & 7;
            const int seg = tid & 7;
            const int q = seg >> 1;
            const int sub = seg & 1;

            const uint4 sm16 = ld_stream_u4(tile_base + half * 1024 + g * 128 + seg * 16);
            uint2 exp8{};
            std::memcpy(
                &exp8,
                reinterpret_cast<const uint8_t*>(s_exp) + ((g * 4 + q) * 4 + half * 2 + sub) * 8,
                sizeof(exp8)
            );

            uint4 out0{}, out1{};
            decode_bf12x4_lut(sm16.x, exp8.x & 0xFFFFu, lut0, lut1, lut2, lut3, out0.x, out0.y);
            decode_bf12x4_lut(sm16.y, exp8.x >> 16,     lut0, lut1, lut2, lut3, out0.z, out0.w);
            decode_bf12x4_lut(sm16.z, exp8.y & 0xFFFFu, lut0, lut1, lut2, lut3, out1.x, out1.y);
            decode_bf12x4_lut(sm16.w, exp8.y >> 16,     lut0, lut1, lut2, lut3, out1.z, out1.w);

            const size_t row = static_cast<size_t>(nt * kBf12TileN + row_in_tile);
            const size_t col = static_cast<size_t>(kc * kBf12ChunkK + seg * 16);
            uint16_t* dst = out_bf16 + row * static_cast<size_t>(K) + col;
            std::memcpy(dst, &out0, sizeof(out0));
            std::memcpy(dst + 8, &out1, sizeof(out1));
        }
    }

    for (int idx = 0; idx < nnz; ++idx) {
        const int row = csr_find_row(csr_row_ptr, N, idx);
        const uint32_t cv = ld_stream_u32(csr_col_val + idx);
        const uint32_t col = cv & 0xFFFFu;
        if (col < static_cast<uint32_t>(K)) {
            out_bf16[static_cast<size_t>(row) * static_cast<size_t>(K) + col] =
                static_cast<uint16_t>(cv >> 16);
        }
    }
}

static void host_unpack_colskip_to_bf16_nk(
    const uint8_t* sm_u8,
    const uint8_t* exp4_u8,
    const int32_t* csr_row_ptr,
    const uint32_t* csr_col_val,
    uint16_t* out_bf16_nk,
    int N,
    int K,
    int nnz,
    uint32_t lut0,
    uint32_t lut1,
    uint32_t lut2,
    uint32_t lut3
) {
    const int grid_k = (K + 31) / 32;
    const int grid_n = (N + 31) / 32;

    for (int bk = 0; bk < grid_k; ++bk) {
        for (int bn = 0; bn < grid_n; ++bn) {
            uint16_t s_tile[32][33]{};
            for (int tid = 0; tid < 256; ++tid) {
                const int dk_r = tid >> 3;
                const int dn_grp = tid & 7;
                const int k_r = bk * 32 + dk_r;
                const int n_r = bn * 32 + dn_grp * 4;
                if (k_r < K && n_r < N) {
                    const uint32_t sm4 =
                        ld_stream_u32(sm_u8 + static_cast<size_t>(k_r) * N + n_r);
                    uint16_t exp2_u16 = 0;
                    std::memcpy(
                        &exp2_u16,
                        exp4_u8 + static_cast<size_t>(k_r) * (N / 2) + (n_r / 2),
                        sizeof(exp2_u16)
                    );
                    uint32_t w01 = 0, w23 = 0;
                    decode_bf12x4_lut(sm4, exp2_u16, lut0, lut1, lut2, lut3, w01, w23);
                    s_tile[dk_r][dn_grp * 4 + 0] = static_cast<uint16_t>(w01 & 0xFFFFu);
                    s_tile[dk_r][dn_grp * 4 + 1] = static_cast<uint16_t>(w01 >> 16);
                    s_tile[dk_r][dn_grp * 4 + 2] = static_cast<uint16_t>(w23 & 0xFFFFu);
                    s_tile[dk_r][dn_grp * 4 + 3] = static_cast<uint16_t>(w23 >> 16);
                }
            }
            for (int tid = 0; tid < 256; ++tid) {
                const int dn_w = tid >> 3;
                const int dk_grp = tid & 7;
                const int n_w = bn * 32 + dn_w;
                const int k_w = bk * 32 + dk_grp * 4;
                if (n_w < N && k_w < K) {
                    uint16_t* dst = out_bf16_nk + static_cast<size_t>(n_w) * K + k_w;
                    dst[0] = s_tile[dk_grp * 4 + 0][dn_w];
                    dst[1] = s_tile[dk_grp * 4 + 1][dn_w];
                    dst[2] = s_tile[dk_grp * 4 + 2][dn_w];
                    dst[3] = s_tile[dk_grp * 4 + 3][dn_w];
                }
            }
        }
    }

    for (int idx = 0; idx < nnz; ++idx) {
        const int k = csr_find_row(csr_row_ptr, K, idx);
        const uint32_t cv = ld_stream_u32(csr_col_val + idx);
        const uint32_t n = cv & 0xFFFFu;
        if (n < static_cast<uint32_t>(N)) {
            out_bf16_nk[static_cast<size_t>(n) * static_cast<size_t>(K) + static_cast<size_t>(k)] =
                static_cast<uint16_t>(cv >> 16);
        }
    }
}

static void host_colskip_gemv(
    const uint16_t* x_in_bf16,
    const uint8_t* sm_u8,
    const uint8_t* exp4_u8,
    const int32_t* csr_row_ptr,
    const uint32_t* csr_col_val,
    const uint16_t* bias_bf16,
    WorkspaceLayout ws,
    uint16_t* out_bf16,
    float* out_f32_opt,
    int* active_cols_read_out,
    int M,
    int N,
    int K,
    int nnz,
    uint32_t lut0,
    uint32_t lut1,
    uint32_t lut2,
    uint32_t lut3,
    int fuse_relu2,
    float clamp_scale
) {
    const int num_rg = (M + kRowGroupM - 1) / kRowGroupM;
    const float inv_clamp_scale = 1.0f / clamp_scale;
    int total_active_cols_read = 0;

    // Stage 1: exact `mistral_clamped_relu2_f32` + sorted active-column compaction per row-group.
    for (int rg = 0; rg < num_rg; ++rg) {
        const int m0 = rg * kRowGroupM;
        const int m_cnt = std::min(kRowGroupM, M - m0);
        uint16_t* rg_cols = ws.active_cols + static_cast<size_t>(rg) * static_cast<size_t>(K);
        int T = 0;
        for (int k = 0; k < K; ++k) {
            bool any_nz = false;
            for (int dm = 0; dm < m_cnt; ++dm) {
                const uint16_t raw =
                    x_in_bf16[static_cast<size_t>(m0 + dm) * static_cast<size_t>(K) + k];
                const float val = fuse_relu2
                    ? mistral_clamped_relu2_f32(raw, clamp_scale, inv_clamp_scale)
                    : bf16_to_f32(raw);
                ws.x_act[static_cast<size_t>(m0 + dm) * static_cast<size_t>(K) + k] = val;
                any_nz = any_nz || (val != 0.0f);
            }
            if (any_nz) {
                rg_cols[T++] = static_cast<uint16_t>(k);
            }
        }
        ws.active_cnts[rg] = T;
        total_active_cols_read += T;
    }

    if (active_cols_read_out != nullptr) {
        *active_cols_read_out = total_active_cols_read;
    }

    // Stage 2: exact warp-per-128-cols `decode_bf12x4_lut` + in-order CSR outlier override + `fmaf`.
    const int num_bn = (N + kColSkipWarpCols - 1) / kColSkipWarpCols;
    for (int rg = 0; rg < num_rg; ++rg) {
        const int m0 = rg * kRowGroupM;
        const int m_cnt = std::min(kRowGroupM, M - m0);
        const int T = ws.active_cnts[rg];
        const uint16_t* rg_cols =
            ws.active_cols + static_cast<size_t>(rg) * static_cast<size_t>(K);

        for (int bn = 0; bn < num_bn; ++bn) {
            const int n0 = bn * kColSkipWarpCols;
            float acc[kRowGroupM][kColSkipWarpCols]{};

            for (int i = 0; i < T; ++i) {
                const int k = static_cast<int>(rg_cols[i]);
                uint16_t s_row_bf16[kColSkipWarpCols]{};

                for (int lane = 0; lane < 32; ++lane) {
                    const int col = n0 + lane * 4;
                    if (col < N) {
                        const uint32_t sm4 = ld_stream_u32(
                            sm_u8 + static_cast<size_t>(k) * static_cast<size_t>(N) + col
                        );
                        uint16_t exp2_u16 = 0;
                        std::memcpy(
                            &exp2_u16,
                            exp4_u8 + static_cast<size_t>(k) * static_cast<size_t>(N / 2) +
                                (col / 2),
                            sizeof(exp2_u16)
                        );
                        uint32_t w01 = 0, w23 = 0;
                        decode_bf12x4_lut(sm4, exp2_u16, lut0, lut1, lut2, lut3, w01, w23);
                        s_row_bf16[lane * 4 + 0] = static_cast<uint16_t>(w01 & 0xFFFFu);
                        s_row_bf16[lane * 4 + 1] = static_cast<uint16_t>(w01 >> 16);
                        s_row_bf16[lane * 4 + 2] = static_cast<uint16_t>(w23 & 0xFFFFu);
                        s_row_bf16[lane * 4 + 3] = static_cast<uint16_t>(w23 >> 16);
                    }
                }

                if (nnz > 0) {
                    const int s_ptr = csr_row_ptr[k];
                    const int e_ptr = csr_row_ptr[k + 1];
                    for (int idx = s_ptr; idx < e_ptr; ++idx) {
                        const uint32_t cv = ld_stream_u32(csr_col_val + idx);
                        const int rel_n = static_cast<int>(cv & 0xFFFFu) - n0;
                        if (static_cast<uint32_t>(rel_n) < static_cast<uint32_t>(kColSkipWarpCols)) {
                            s_row_bf16[rel_n] = static_cast<uint16_t>(cv >> 16);
                        }
                    }
                }

                for (int dm = 0; dm < m_cnt; ++dm) {
                    const float xm =
                        ws.x_act[static_cast<size_t>(m0 + dm) * static_cast<size_t>(K) + k];
                    if (xm != 0.0f) {
                        const int dn_lim = std::min(kColSkipWarpCols, N - n0);
                        for (int dn = 0; dn < dn_lim; ++dn) {
                            acc[dm][dn] = ::fmaf(xm, bf16_to_f32(s_row_bf16[dn]), acc[dm][dn]);
                        }
                    }
                }
            }

            const int dn_lim = std::min(kColSkipWarpCols, N - n0);
            for (int dm = 0; dm < m_cnt; ++dm) {
                const size_t row_off =
                    static_cast<size_t>(m0 + dm) * static_cast<size_t>(N) + n0;
                for (int dn = 0; dn < dn_lim; ++dn) {
                    if (out_f32_opt != nullptr) {
                        out_f32_opt[row_off + dn] = acc[dm][dn];
                    }
                    uint16_t y = f32_to_bf16_rn(acc[dm][dn]);
                    if (bias_bf16 != nullptr) {
                        y = f32_to_bf16_rn(bf16_to_f32(y) + bf16_to_f32(bias_bf16[n0 + dn]));
                    }
                    out_bf16[row_off + dn] = y;
                }
            }
        }
    }
}

#endif  // __CUDACC__

}  // namespace

extern "C" int bf12ug_abi_version() {
    return 1;
}

extern "C" size_t bf12ug_workspace_bytes(int max_m, int max_k) {
    return compute_workspace_bytes(max_m, max_k);
}

extern "C" int bf12ug_unpack_csr_to_bf16(
    const void* packed_dense,
    const void* csr_row_ptr,
    const void* csr_col_val,
    void* out_bf16,
    int N,
    int K,
    int nnz,
    uint32_t lut0,
    uint32_t lut1,
    uint32_t lut2,
    uint32_t lut3,
    void* stream
) {
    if (packed_dense == nullptr || out_bf16 == nullptr) return -1;
    if (N <= 0 || K <= 0 || (N % kBf12TileN) != 0 || (K % kBf12ChunkK) != 0 || K > kBf12MaxIndex) {
        return -2;
    }
    if (nnz < 0 || (nnz > 0 && (csr_row_ptr == nullptr || csr_col_val == nullptr))) {
        return -3;
    }

#ifdef __CUDACC__
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    const int nt_count = N / kBf12TileN;
    const int kc_count = K / kBf12ChunkK;
    bf12_dense_unpack_kernel<<<nt_count * kc_count, 128, 0, st>>>(
        static_cast<const uint8_t*>(packed_dense),
        static_cast<uint16_t*>(out_bf16),
        K,
        kc_count,
        lut0,
        lut1,
        lut2,
        lut3
    );
    if (nnz > 0) {
        bf12_csr_scatter_kernel<<<(nnz + 255) / 256, 256, 0, st>>>(
            static_cast<const int32_t*>(csr_row_ptr),
            static_cast<const uint32_t*>(csr_col_val),
            static_cast<uint16_t*>(out_bf16),
            N,
            K,
            nnz
        );
    }
    return static_cast<int>(cudaGetLastError());
#else
    (void)stream;
    host_unpack_csr_to_bf16(
        static_cast<const uint8_t*>(packed_dense),
        static_cast<const int32_t*>(csr_row_ptr),
        static_cast<const uint32_t*>(csr_col_val),
        static_cast<uint16_t*>(out_bf16),
        N,
        K,
        nnz,
        lut0,
        lut1,
        lut2,
        lut3
    );
    return 0;
#endif
}

extern "C" int bf12ug_unpack_colskip_to_bf16_nk(
    const void* sm_u8,
    const void* exp4_u8,
    const void* csr_row_ptr,
    const void* csr_col_val,
    void* out_bf16_nk,
    int N,
    int K,
    int nnz,
    uint32_t lut0,
    uint32_t lut1,
    uint32_t lut2,
    uint32_t lut3,
    void* stream
) {
    if (sm_u8 == nullptr || exp4_u8 == nullptr || out_bf16_nk == nullptr) return -1;
    if (N <= 0 || K <= 0 || (N % 16) != 0 || (K % 16) != 0 || N > kBf12MaxIndex) {
        return -2;
    }
    if (nnz < 0 || (nnz > 0 && (csr_row_ptr == nullptr || csr_col_val == nullptr))) {
        return -3;
    }

#ifdef __CUDACC__
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    const int grid_k = (K + 31) / 32;
    const int grid_n = (N + 31) / 32;
    bf12_colskip_dense_unpack_nk_kernel<<<grid_k * grid_n, 256, 0, st>>>(
        static_cast<const uint8_t*>(sm_u8),
        static_cast<const uint8_t*>(exp4_u8),
        static_cast<uint16_t*>(out_bf16_nk),
        N,
        K,
        grid_n,
        lut0,
        lut1,
        lut2,
        lut3
    );
    if (nnz > 0) {
        bf12_colskip_csr_scatter_nk_kernel<<<(nnz + 255) / 256, 256, 0, st>>>(
            static_cast<const int32_t*>(csr_row_ptr),
            static_cast<const uint32_t*>(csr_col_val),
            static_cast<uint16_t*>(out_bf16_nk),
            N,
            K,
            nnz
        );
    }
    return static_cast<int>(cudaGetLastError());
#else
    (void)stream;
    host_unpack_colskip_to_bf16_nk(
        static_cast<const uint8_t*>(sm_u8),
        static_cast<const uint8_t*>(exp4_u8),
        static_cast<const int32_t*>(csr_row_ptr),
        static_cast<const uint32_t*>(csr_col_val),
        static_cast<uint16_t*>(out_bf16_nk),
        N,
        K,
        nnz,
        lut0,
        lut1,
        lut2,
        lut3
    );
    return 0;
#endif
}

extern "C" int bf12ug_colskip_gemv(
    const void* x_in_bf16,
    const void* sm_u8,
    const void* exp4_u8,
    const void* csr_row_ptr,
    const void* csr_col_val,
    const void* bias_bf16,
    void* workspace,
    void* out_bf16,
    void* out_f32_optional,
    int* active_cols_read_out,
    int M,
    int N,
    int K,
    int nnz,
    uint32_t lut0,
    uint32_t lut1,
    uint32_t lut2,
    uint32_t lut3,
    int fuse_relu2,
    float clamp_scale,
    void* stream
) {
    if (M == 0) {
        if (active_cols_read_out != nullptr) *active_cols_read_out = 0;
        return 0;
    }
    if (x_in_bf16 == nullptr || sm_u8 == nullptr || exp4_u8 == nullptr ||
        workspace == nullptr || out_bf16 == nullptr) {
        return -1;
    }
    if (M < 0 || N <= 0 || K <= 0 || (N % 16) != 0 || (K % 16) != 0 ||
        N > kBf12MaxIndex || K > 16384) {
        return -2;
    }
    if (nnz < 0 || (nnz > 0 && (csr_row_ptr == nullptr || csr_col_val == nullptr))) {
        return -3;
    }

    const WorkspaceLayout ws = slice_workspace(workspace, M, K);

#ifdef __CUDACC__
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    const int num_rg = (M + kRowGroupM - 1) / kRowGroupM;
    const float inv_clamp_scale = 1.0f / clamp_scale;

    bf12_stage1_relu2_compact_kernel<<<num_rg, 256, 0, st>>>(
        static_cast<const uint16_t*>(x_in_bf16),
        ws.x_act,
        ws.active_cols,
        ws.active_cnts,
        M,
        K,
        fuse_relu2,
        clamp_scale,
        inv_clamp_scale
    );

    const dim3 grid(static_cast<unsigned>((N + kColSkipWarpCols - 1) / kColSkipWarpCols),
                    static_cast<unsigned>(num_rg));
    if (M == 1) {
        bf12_colskip_gemv_kernel<1><<<grid, 32, 0, st>>>(
            ws.x_act, static_cast<const uint8_t*>(sm_u8), static_cast<const uint8_t*>(exp4_u8),
            static_cast<const int32_t*>(csr_row_ptr), static_cast<const uint32_t*>(csr_col_val),
            static_cast<const uint16_t*>(bias_bf16), ws.active_cols, ws.active_cnts,
            static_cast<uint16_t*>(out_bf16), static_cast<float*>(out_f32_optional),
            M, N, K, nnz, lut0, lut1, lut2, lut3
        );
    } else if (M == 2) {
        bf12_colskip_gemv_kernel<2><<<grid, 32, 0, st>>>(
            ws.x_act, static_cast<const uint8_t*>(sm_u8), static_cast<const uint8_t*>(exp4_u8),
            static_cast<const int32_t*>(csr_row_ptr), static_cast<const uint32_t*>(csr_col_val),
            static_cast<const uint16_t*>(bias_bf16), ws.active_cols, ws.active_cnts,
            static_cast<uint16_t*>(out_bf16), static_cast<float*>(out_f32_optional),
            M, N, K, nnz, lut0, lut1, lut2, lut3
        );
    } else if (M == 3) {
        bf12_colskip_gemv_kernel<3><<<grid, 32, 0, st>>>(
            ws.x_act, static_cast<const uint8_t*>(sm_u8), static_cast<const uint8_t*>(exp4_u8),
            static_cast<const int32_t*>(csr_row_ptr), static_cast<const uint32_t*>(csr_col_val),
            static_cast<const uint16_t*>(bias_bf16), ws.active_cols, ws.active_cnts,
            static_cast<uint16_t*>(out_bf16), static_cast<float*>(out_f32_optional),
            M, N, K, nnz, lut0, lut1, lut2, lut3
        );
    } else if (M == 4) {
        bf12_colskip_gemv_kernel<4><<<grid, 32, 0, st>>>(
            ws.x_act, static_cast<const uint8_t*>(sm_u8), static_cast<const uint8_t*>(exp4_u8),
            static_cast<const int32_t*>(csr_row_ptr), static_cast<const uint32_t*>(csr_col_val),
            static_cast<const uint16_t*>(bias_bf16), ws.active_cols, ws.active_cnts,
            static_cast<uint16_t*>(out_bf16), static_cast<float*>(out_f32_optional),
            M, N, K, nnz, lut0, lut1, lut2, lut3
        );
    } else {
        bf12_colskip_gemv_kernel<0><<<grid, 32, 0, st>>>(
            ws.x_act, static_cast<const uint8_t*>(sm_u8), static_cast<const uint8_t*>(exp4_u8),
            static_cast<const int32_t*>(csr_row_ptr), static_cast<const uint32_t*>(csr_col_val),
            static_cast<const uint16_t*>(bias_bf16), ws.active_cols, ws.active_cnts,
            static_cast<uint16_t*>(out_bf16), static_cast<float*>(out_f32_optional),
            M, N, K, nnz, lut0, lut1, lut2, lut3
        );
    }

    if (active_cols_read_out != nullptr) {
        int32_t host_cnts[64]{};
        const int copy_rg = (num_rg <= 64) ? num_rg : 64;
        cudaMemcpyAsync(
            host_cnts,
            ws.active_cnts,
            static_cast<size_t>(copy_rg) * sizeof(int32_t),
            cudaMemcpyDeviceToHost,
            st
        );
        cudaStreamSynchronize(st);
        int total = 0;
        for (int i = 0; i < copy_rg; ++i) total += host_cnts[i];
        *active_cols_read_out = total;
    }

    return static_cast<int>(cudaGetLastError());
#else
    (void)stream;
    host_colskip_gemv(
        static_cast<const uint16_t*>(x_in_bf16),
        static_cast<const uint8_t*>(sm_u8),
        static_cast<const uint8_t*>(exp4_u8),
        static_cast<const int32_t*>(csr_row_ptr),
        static_cast<const uint32_t*>(csr_col_val),
        static_cast<const uint16_t*>(bias_bf16),
        ws,
        static_cast<uint16_t*>(out_bf16),
        static_cast<float*>(out_f32_optional),
        active_cols_read_out,
        M,
        N,
        K,
        nnz,
        lut0,
        lut1,
        lut2,
        lut3,
        fuse_relu2,
        clamp_scale
    );
    return 0;
#endif
}
