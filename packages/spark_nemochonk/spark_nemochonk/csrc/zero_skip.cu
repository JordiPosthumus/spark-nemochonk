// SPDX-License-Identifier: Apache-2.0
// Multi-TP templated zero-skipping & shared-row expert CUDA kernel for SM121 (GB10) — v3.
//
// Generalized from Alaistair Jerrom-Smith's `getrefined/nemochonk-flash-4x-dgx-spark`
// patches 0120 & 0122 (Apache-2.0; column-major zero-skip concept from Basalt, MIT),
// Luke Alonso's `local-inference-lab/b12x` SM121 cache-policy intrinsics (Apache-2.0),
// and uneven-TP load-time `trim_padded_moe` geometry from Christopher Owen's
// `christopherowen/spark-ds41f` (`408d19a23`, Apache-2.0) across all TP1..TP8 full
// and trimmed shard widths N in {7168, 3584, 2560, 2048, 1792, 1536, 1280, 1024, 768}.
//
// v3 SM121 upgrades (`zs_abi_version() == 3`):
//   1. GB10 24 MiB L2 Cache Protection: all streaming cold expert weight & UE8M0 scale
//      loads (`w1`, `sf`, `W`, `Z`) use inline PTX
//      `ld.global.cs.{u32,v2.u32,v4.u32}` (`LDG.E.EF` evict-first in L1 & L2), preventing
//      512-expert MoE scans from evicting `L2::evict_last`-prefetched BF12 trunk weights
//      and hot activations.
//   2. Full-bandwidth `64-bit uint2` (`TR_PAIR = 512`, `NT_PAIRS = 3`, `256 B/warp`)
//      `fc2_shared` / `second_shared` across `M = 2..48` (`MIN_M` lowered `32 -> 2`) with
//      static-quarter warp column partitioning (`w = (c >> 3) & 3`) and deterministic
//      router-slot `finish_sums_slots` (`j = 0 .. topk - 1`), guaranteeing 100% `0-ULP`
//      FP32 & BF16 bitwise batch invariance between `sparse_w2` (`M = 1`) and
//      `second_shared` (`M = 2..48`) under `VLLM_HUMMING_BATCH_INVARIANT=1`.
//   3. `M == 1` (`rt == topk`) fast path (`zs_m1`): skips `group_slots<<<1, 256>>>`
//      completely (`-37` serial kernel launches per MTP draft step across 36+1 MoE
//      layers) and fuses `clamped_relu2` (`tanhf`) into `fc1` (`1x` instead of `3x`
//      across `NT_PAIRS = 3` CTAs).
//   4. Wave-7 AoT SM121 `0-ULP` BF16 Tensor-Core grouped-MoE (`zs_moe_tc`:
//      `group_tiles_tc` + `fc1_tc_kernel` + `fc2_tc_kernel` + `finish_route_sums_tc_kernel`
//      using `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` and `mul.rn.bf16x2`
//      exact `E2M1 * 2^(UE8M0-127)` decoding for `2 <= UE8M0 <= 252`): streams `w1`
//      and column-major `W` + `S` directly once per `BM in {16, 64}` expert tile at
//      `M > 48`, skipping all-zero 32-col / 16-col groups in `fc2_tc`, eliminating
//      `63.0 GiB/chunk` of `zs_tile` DRAM re-tiling at `M = 2048` (`-294 ms/chunk`),
//      and freeing `tile_arena` (`+0.94..1.69 GiB/rank` UMA) with strict `0-ULP`
//      batch invariance across all `M`.
//
// Dual-mode build:
// - Production SM121 shared library:
//     nvcc -O3 -arch=sm_121 -std=c++17 -shared -Xcompiler -fPIC -cudart shared \
//       zero_skip.cu -o /opt/spark-nemochonk/libzskip.so
// - Offline M3 C++17 `0-ULP` host verification library:
//     clang++ -x c++ -O2 -std=c++17 -Wall -Wextra -Werror -shared -fPIC \
//       zero_skip.cu -o libzskip_host.dylib

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#ifdef __CUDACC__
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#if !defined(__NVCC__) && !defined(__launch_bounds__)
#define __launch_bounds__(...)
#endif
#define ZS_HD __host__ __device__ __forceinline__
#define ZS_DEV __device__ __forceinline__
#else
#define ZS_HD inline
#define ZS_DEV inline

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

struct alignas(8) float2 {
    float x;
    float y;
};

struct alignas(16) float4 {
    float x;
    float y;
    float z;
    float w;
};
#endif

namespace {

constexpr int K = 1536;
constexpr int TR = 256;
constexpr int NT = K / TR;            // 6 (used by build_cols / tile_cols)
constexpr int TR_PAIR = 512;
constexpr int NT_PAIRS = K / TR_PAIR; // 3 (used by both sparse_w2 and fc2_shared v3)
constexpr int KT1 = K / 128;          // 12
constexpr int MR = 4;
constexpr int MAX_SLOTS = 2048;
constexpr size_t COLB = K / 2;        // 768

struct Slot {
    int id;
    int n;
    int r[MR];
};

[[maybe_unused]] ZS_HD uint32_t f32_as_u32(float f) {
#ifdef __CUDA_ARCH__
    return __float_as_uint(f);
#else
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
#endif
}

ZS_HD float u32_as_f32(uint32_t u) {
#ifdef __CUDA_ARCH__
    return __uint_as_float(u);
#else
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
#endif
}

ZS_HD uint32_t byte_perm_u32(uint32_t a, uint32_t b, uint32_t sel) {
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
        const uint32_t idx = (sel >> (4 * i)) & 0x7u;
        out |= static_cast<uint32_t>(bytes[idx]) << (8 * i);
    }
    return out;
#endif
}

// Bijective 512-float SMEM bank-conflict-free swizzle (`0` extra SMEM bytes):
// eliminates the 16-way bank conflict on `red[w][l * 16 + j]` writes and `red[k][i]` reads.
ZS_HD int swiz512(int seg, int j) {
    return (j << 5) | ((seg & 1) << 4) | ((seg >> 1) ^ j);
}

ZS_HD int swiz512_idx(int i) {
    return swiz512(i >> 4, i & 15);
}

// Streaming cold expert weight/scale global loads with SM121 `ld.global.cs` (`LDG.E.EF` evict-first).
ZS_HD uint32_t ld_stream_u32(const void* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t v;
    asm("ld.global.cs.u32 %0, [%1];"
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

ZS_HD uint2 ld_stream_u2(const void* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint2 v;
    asm("ld.global.cs.v2.u32 {%0, %1}, [%2];"
        : "=r"(v.x), "=r"(v.y)
        : "l"(ptr));
    return v;
#elif defined(__CUDA_ARCH__)
    return __ldg(static_cast<const uint2*>(ptr));
#else
    uint2 v{};
    std::memcpy(&v, ptr, sizeof(v));
    return v;
#endif
}

ZS_HD uint4 ld_stream_u4(const void* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 v;
    asm("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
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

ZS_HD void swp(uint32_t& a, uint32_t& b, int s, uint32_t m) {
    const uint32_t t = ((a >> s) ^ b) & m;
    b ^= t;
    a ^= t << s;
}

[[maybe_unused]] ZS_HD uint32_t unsplit(uint32_t x) {
    uint32_t r = 0;
    for (int i = 0; i < 4; i++) {
        r |= ((x >> (8 * i)) & 15u) << (4 * i) | ((x >> (8 * i + 4)) & 15u) << (4 * i + 16);
    }
    return r;
}

ZS_HD void dec4(uint32_t x, float& a, float& b, float& c, float& d) {
    uint32_t hi = byte_perm_u32(0x3F3F3F00u, 0x40404040u, x);
    const uint32_t lo = byte_perm_u32(0xC0800000u, 0xC0804000u, x);
    hi |= ((x & 0x8u) << 4) | ((x & 0x80u) << 8) | ((x & 0x800u) << 12) | ((x & 0x8000u) << 16);
    const uint32_t p = byte_perm_u32(lo, hi, 0x5140u);
    const uint32_t q = byte_perm_u32(lo, hi, 0x7362u);
    a = u32_as_f32(p << 16);
    b = u32_as_f32(p & 0xFFFF0000u);
    c = u32_as_f32(q << 16);
    d = u32_as_f32(q & 0xFFFF0000u);
}

[[maybe_unused]] ZS_HD uint16_t f32_to_bf16_satfinite_rn(float f) {
#ifdef __CUDA_ARCH__
    uint32_t r;
    asm("cvt.rn.satfinite.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(0.0f), "f"(f));
    return static_cast<uint16_t>(r & 0xFFFFu);
#else
    if (std::isnan(f)) return 0x7FC0u;
    if (f > 3.38953139e38f) return 0x7F7Fu;
    if (f < -3.38953139e38f) return 0xFF7Fu;
    uint32_t u = f32_as_u32(f);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
#endif
}

ZS_HD uint32_t bf2(float lo, float hi) {
#ifdef __CUDA_ARCH__
    uint32_t r;
    asm("cvt.rn.satfinite.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
#else
    return static_cast<uint32_t>(f32_to_bf16_satfinite_rn(lo)) |
           (static_cast<uint32_t>(f32_to_bf16_satfinite_rn(hi)) << 16);
#endif
}

// Exact Mistral/Humming CLAMPED_RELU2_NO_MUL: bf16(bf16(s * tanhf(x / s))^2).
ZS_HD float relu2(float x, float s, float is) {
    if (!(x > 0.f)) return 0.f;
    const float c = u32_as_f32(bf2(s * ::tanhf(x * is), 0.f) << 16);
    return u32_as_f32(bf2(c * c, 0.f) << 16);
}

ZS_HD uint16_t relu2_bf16_u16(float x, float s, float is) {
    if (!(x > 0.f)) return 0u;
    const float c = u32_as_f32(bf2(s * ::tanhf(x * is), 0.f) << 16);
    return static_cast<uint16_t>(bf2(c * c, 0.f) & 0xFFFFu);
}

[[maybe_unused]] ZS_HD float bf16_u16_to_f32(uint16_t b) {
    return u32_as_f32(static_cast<uint32_t>(b) << 16);
}

[[maybe_unused]] ZS_HD float fadd_fmul_rn_f32(float acc, float a, float b) {
#ifdef __CUDA_ARCH__
    return __fadd_rn(acc, __fmul_rn(a, b));
#else
    volatile float prod = a * b;
    volatile float sum = acc + prod;
    return sum;
#endif
}

// Bank-conflict-free 16-word `uint4` SMEM swizzle for `[BM, 128]` BF16 activation staging.
ZS_HD int tc_swiz_u4(int r, int c) {
    return (c ^ (c >> 2)) ^ ((r & 1) << 2);
}

// Decode 4 packed FP4 E2M1 nibbles (`bits [15:0]`) into two unscaled `bf16x2` words (`p`, `q`)
// corresponding to `{0, +-0.5, +-1, +-1.5, +-2, +-3, +-4, +-6}` (`UE8M0 == 127` unit scale).
ZS_HD void dec4_unscaled_bf16x2(uint32_t x, uint32_t& p, uint32_t& q) {
    uint32_t hi = byte_perm_u32(0x3F3F3F00u, 0x40404040u, x);
    const uint32_t lo = byte_perm_u32(0xC0800000u, 0xC0804000u, x);
    hi |= byte_perm_u32(0x00008000u, 0u, (x >> 3) & 0x1111u);
    p = byte_perm_u32(lo, hi, 0x5140u);
    q = byte_perm_u32(lo, hi, 0x7362u);
}

// 0-ULP exact `bf16x2` multiplication by normal UE8M0 power-of-two scales `2^(s_u8 - 127)`
// (`2 <= s0_u8, s1_u8 <= 252` guarantees biased BF16 exponent in `[1, 254]` with 1 mantissa bit).
ZS_HD uint32_t mul_bf16x2_ue8m0_pair(uint32_t bf2_unscaled, uint32_t s0_u8, uint32_t s1_u8) {
    const uint32_t sf_bf2 = ((s0_u8 & 0xFFu) << 7) | ((s1_u8 & 0xFFu) << 23);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t out;
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(out) : "r"(bf2_unscaled), "r"(sf_bf2));
    return out;
#else
    (void)sf_bf2;
    const float v0 = u32_as_f32(bf2_unscaled << 16) * u32_as_f32((s0_u8 & 0xFFu) << 23);
    const float v1 = u32_as_f32(bf2_unscaled & 0xFFFF0000u) * u32_as_f32((s1_u8 & 0xFFu) << 23);
    return bf2(v0, v1);
#endif
}

ZS_HD void dec4_scaled_bf16x2(uint32_t x, uint32_t s_u8, uint32_t& out01, uint32_t& out23) {
    uint32_t p = 0u, q = 0u;
    dec4_unscaled_bf16x2(x, p, q);
    out01 = mul_bf16x2_ue8m0_pair(p, s_u8, s_u8);
    out23 = mul_bf16x2_ue8m0_pair(q, s_u8, s_u8);
}

struct ZsTcWorkspaceLayout {
    uint16_t* inter_bf16;   // [rt, N]
    int32_t* sorted_r;      // [rt]
    int32_t* rank_tmp;      // [rt]
    int32_t* tile_expert;   // [max_tiles]
    int32_t* tile_offset;   // [max_tiles]
    int32_t* tile_count;    // [max_tiles]
    int32_t* num_tiles_dev; // [1]
    uint8_t* group_mask;    // [max_tiles * (N / 32)]
};

static inline size_t zs_align_256(size_t n) {
    return (n + 255u) & ~static_cast<size_t>(255u);
}

static inline int zs_tc_max_tiles(int max_rt) {
    const int cap_rt = (max_rt > 0) ? max_rt : 1;
    return (cap_rt + 15) / 16 + 512;
}

static inline size_t zs_compute_tc_meta_inter_bytes(int max_rt, int n) {
    if (max_rt <= 0 || n <= 0) return 256u;
    const size_t rt_u = static_cast<size_t>(max_rt);
    const size_t n_u = static_cast<size_t>(n);
    const size_t mt_u = static_cast<size_t>(zs_tc_max_tiles(max_rt));
    const size_t g_u = static_cast<size_t>(n / 32);
    return zs_align_256(rt_u * n_u * sizeof(uint16_t)) +
           zs_align_256(rt_u * sizeof(int32_t)) +
           zs_align_256(rt_u * sizeof(int32_t)) +
           zs_align_256(mt_u * sizeof(int32_t)) +
           zs_align_256(mt_u * sizeof(int32_t)) +
           zs_align_256(mt_u * sizeof(int32_t)) +
           zs_align_256(sizeof(int32_t)) +
           zs_align_256(mt_u * g_u * sizeof(uint8_t));
}

static inline ZsTcWorkspaceLayout zs_slice_tc_workspace(void* ws, int max_rt, int n) {
    const size_t rt_u = static_cast<size_t>(max_rt);
    const size_t n_u = static_cast<size_t>(n);
    const size_t mt_u = static_cast<size_t>(zs_tc_max_tiles(max_rt));
    uint8_t* p = static_cast<uint8_t*>(ws);
    ZsTcWorkspaceLayout out{};
    out.inter_bf16 = reinterpret_cast<uint16_t*>(p);
    p += zs_align_256(rt_u * n_u * sizeof(uint16_t));
    out.sorted_r = reinterpret_cast<int32_t*>(p);
    p += zs_align_256(rt_u * sizeof(int32_t));
    out.rank_tmp = reinterpret_cast<int32_t*>(p);
    p += zs_align_256(rt_u * sizeof(int32_t));
    out.tile_expert = reinterpret_cast<int32_t*>(p);
    p += zs_align_256(mt_u * sizeof(int32_t));
    out.tile_offset = reinterpret_cast<int32_t*>(p);
    p += zs_align_256(mt_u * sizeof(int32_t));
    out.tile_count = reinterpret_cast<int32_t*>(p);
    p += zs_align_256(mt_u * sizeof(int32_t));
    out.num_tiles_dev = reinterpret_cast<int32_t*>(p);
    p += zs_align_256(sizeof(int32_t));
    out.group_mask = reinterpret_cast<uint8_t*>(p);
    return out;
}

#ifdef __CUDACC__

template <class ID>
__global__ void group_slots(const ID* ids, Slot* slots, int rt, int E) {
    __shared__ int cnt[512], base[512], sum[33];
    __shared__ short rank[MAX_SLOTS];
    const int t = threadIdx.x;
    for (int i = t; i < 512; i += 256) cnt[i] = 0;
    __syncthreads();
    for (int i = t; i < rt; i += 256) {
        long long v = ids[i];
        if (v >= 0 && v < E) rank[i] = atomicAdd(&cnt[v], 1);
    }
    __syncthreads();
    if (t < 32) {
        int a = 0;
        for (int k = 0; k < 16; k++) a += (cnt[t * 16 + k] + MR - 1) / MR;
        sum[t] = a;
    }
    __syncthreads();
    for (int e = t; e < 512; e += 256) {
        int a = 0;
        for (int k = 0; k < e / 16; k++) a += sum[k];
        for (int k = (e & ~15); k < e; k++) a += (cnt[k] + MR - 1) / MR;
        base[e] = a;
    }
    __syncthreads();
    const int used = base[511] + (cnt[511] + MR - 1) / MR;
    for (int q = t; q < rt; q += 256) {
        if (q >= used) slots[q].n = 0;
    }
    for (int i = t; i < rt; i += 256) {
        long long v = ids[i];
        if (v < 0 || v >= E) continue;
        int k = rank[i], q = k / MR;
        Slot* o = slots + base[v] + q;
        o->r[k % MR] = i;
        if (k % MR == 0) {
            o->id = int(v);
            o->n = min(MR, cnt[v] - q * MR);
        }
    }
}

// Deterministic router-slot reduction (`j = 0 .. topk - 1`) over per-slot `sum[rt, K]`.
__global__ void finish_sums_slots(float* sum, uint32_t* out, int m_tokens, int topk) {
    constexpr int kWordsPerRow = K / 2;
    const int total_words = m_tokens * kWordsPerRow;
    float2* sum2 = reinterpret_cast<float2*>(sum);
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x;
         idx < total_words;
         idx += gridDim.x * blockDim.x) {
        const int tok = idx / kWordsPerRow;
        const int col2 = idx % kWordsPerRow;
        float sx = 0.0f;
        float sy = 0.0f;
        const size_t base_r = static_cast<size_t>(tok) * static_cast<size_t>(topk);
        for (int j = 0; j < topk; ++j) {
            float2* p = &sum2[(base_r + static_cast<size_t>(j)) * kWordsPerRow + col2];
            const float2 v = *p;
            sx += v.x;
            sy += v.y;
            *p = make_float2(0.0f, 0.0f);
        }
        out[idx] = bf2(sx, sy);
    }
}

template <int N>
__global__ void build_cols(
    const uint32_t* src, const uint8_t* sfb, uint8_t* dst, uint8_t* dsc, int presplit
) {
    constexpr int G = N / 32;
    constexpr int KT = N / 128;
    constexpr size_t WB = size_t(N) * COLB;
    constexpr size_t SB = size_t(G) * K;
    const int b = blockIdx.x, kt = b % KT, nt = (b / KT) % NT, t = threadIdx.x, l = t & 31, w = t >> 5;
    const size_t e = b / (KT * NT);
    const uint32_t* S = src + (e * NT * KT + nt * KT + kt) * 4096;
    const uint8_t* F = sfb + (e * NT * KT + nt * KT + kt) * 1024;
    uint8_t* D = dst + e * WB;
    uint8_t* Q = dsc + e * SB;
    for (int g = w; g < 16; g += 8) {
        uint32_t v[8];
        #pragma unroll
        for (int r = 0; r < 8; r++) {
            uint32_t x = S[(g >> 2) << 10 | (l >> 2) << 7 | r << 4 | (g & 3) << 2 | (l & 3)];
            v[r] = presplit ? unsplit(x) : x;
        }
        #pragma unroll
        for (int i = 0; i < 4; i++) swp(v[i], v[i + 4], 16, 0xFFFFu);
        #pragma unroll
        for (int i = 0; i < 8; i += 4) {
            swp(v[i], v[i + 2], 8, 0xFF00FFu);
            swp(v[i + 1], v[i + 3], 8, 0xFF00FFu);
        }
        #pragma unroll
        for (int i = 0; i < 8; i += 2) swp(v[i], v[i + 1], 4, 0x0F0F0F0Fu);
        #pragma unroll
        for (int c = 0; c < 8; c++) {
            *(uint32_t*)(D + size_t(kt * 128 + g * 8 + c) * COLB + nt * 128 + l * 4) = v[c];
        }
    }
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        Q[size_t(kt * 4 + k) * K + nt * 256 + t] = F[(t >> 5) * 128 + ((t >> 3) & 3) * 32 + (t & 7) * 4 + k];
    }
}

template <int N>
__global__ void tile_cols(const uint8_t* src, uint32_t* dst) {
    constexpr int KT = N / 128;
    constexpr size_t WB = size_t(N) * COLB;
    __shared__ __align__(16) uint32_t sm[4096];
    const int b = blockIdx.x, kt = b % KT, nt = (b / KT) % NT, t = threadIdx.x, l = t & 31, w = t >> 5;
    const size_t e = b / (KT * NT);
    const uint8_t* S = src + e * WB + nt * 128 + l * 4;
    uint32_t* D = dst + (e * NT * KT + nt * KT + kt) * 4096;
    for (int g = w; g < 16; g += 8) {
        uint32_t v[8];
        #pragma unroll
        for (int c = 0; c < 8; c++) v[c] = ld_stream_u32(S + size_t(kt * 128 + g * 8 + c) * COLB);
        #pragma unroll
        for (int i = 0; i < 4; i++) swp(v[i], v[i + 4], 16, 0xFFFFu);
        #pragma unroll
        for (int i = 0; i < 8; i += 4) {
            swp(v[i], v[i + 2], 8, 0xFF00FFu);
            swp(v[i + 1], v[i + 3], 8, 0xFF00FFu);
        }
        #pragma unroll
        for (int i = 0; i < 8; i += 2) swp(v[i], v[i + 1], 4, 0x0F0F0F0Fu);
        #pragma unroll
        for (int r = 0; r < 8; r++) {
            sm[(g >> 2) << 10 | (l >> 2) << 7 | r << 4 | (g & 3) << 2 | (l & 3)] = v[r];
        }
    }
    __syncthreads();
    for (int i = t; i < 1024; i += 256) ((uint4*)D)[i] = ((uint4*)sm)[i];
}

template <class ID>
__global__ __launch_bounds__(256, 2) void mark_active_experts(
    const ID* __restrict__ ids,
    uint8_t* __restrict__ active_mask,
    int rt,
    int E
) {
    const int t = static_cast<int>(threadIdx.x);
    for (int e = t; e < E; e += 256) {
        active_mask[e] = 0u;
    }
    __syncthreads();
    for (int i = t; i < rt; i += 256) {
        const long long v = static_cast<long long>(ids[i]);
        if (v >= 0 && v < E) {
            active_mask[v] = 1u;
        }
    }
}

// Active-expert-only `tile_cols` for `M = (rows + 1)..256`: static grid `E * NT * KT`
// (`100%` CUDAGraph capture & replay safe, `0` D2H/H2D syncs) where inactive experts
// exit in 1 cached byte check before issuing any global weight loads or scratch writes.
template <int N>
__global__ __launch_bounds__(256, 2) void tile_cols_masked(
    const uint8_t* __restrict__ src,
    const uint8_t* __restrict__ active_mask,
    uint32_t* __restrict__ dst
) {
    constexpr int KT = N / 128;
    constexpr size_t WB = size_t(N) * COLB;
    const int b = blockIdx.x;
    const size_t e = static_cast<size_t>(b / (KT * NT));
    if (active_mask[e] == 0u) return;
    __shared__ __align__(16) uint32_t sm[4096];
    const int kt = b % KT, nt = (b / KT) % NT, t = threadIdx.x, l = t & 31, w = t >> 5;
    const uint8_t* S = src + e * WB + nt * 128 + l * 4;
    uint32_t* D = dst + (e * NT * KT + nt * KT + kt) * 4096;
    for (int g = w; g < 16; g += 8) {
        uint32_t v[8];
        #pragma unroll
        for (int c = 0; c < 8; c++) v[c] = ld_stream_u32(S + size_t(kt * 128 + g * 8 + c) * COLB);
        #pragma unroll
        for (int i = 0; i < 4; i++) swp(v[i], v[i + 4], 16, 0xFFFFu);
        #pragma unroll
        for (int i = 0; i < 8; i += 4) {
            swp(v[i], v[i + 2], 8, 0xFF00FFu);
            swp(v[i + 1], v[i + 3], 8, 0xFF00FFu);
        }
        #pragma unroll
        for (int i = 0; i < 8; i += 2) swp(v[i], v[i + 1], 4, 0x0F0F0F0Fu);
        #pragma unroll
        for (int r = 0; r < 8; r++) {
            sm[(g >> 2) << 10 | (l >> 2) << 7 | r << 4 | (g & 3) << 2 | (l & 3)] = v[r];
        }
    }
    __syncthreads();
    for (int i = t; i < 1024; i += 256) ((uint4*)D)[i] = ((uint4*)sm)[i];
}

// v3 `sparse_w2`: `NT_PAIRS = 3` (`TR_PAIR = 512`), 64-bit `uint2` (`256 B/warp`)
// `ld.global.cs` streaming loads, static-quarter warp column
// assignment (`w = (c >> 3) & 3`), and per-slot `sum[r, K]` output.
template <int N, class ID, int NW, int U, int P, bool PREACT>
__global__ void sparse_w2(
    const float* inter, const uint8_t* W, const uint8_t* Z, const ID* ids,
    const float* rw, float* out, int E, int n_valid, float s, float is
) {
    static_assert(NW == 4, "static-quarter warp column assignment expects NW == 4");
    constexpr int G = N / 32;
    constexpr int GP = G / P;
    static_assert(GP < 32, "GP must fit in one 32-lane warp scan");
    constexpr int NP = GP * 32;
    constexpr size_t WB = size_t(N) * COLB;
    constexpr size_t SB = size_t(G) * K;
    __shared__ float act[NP];
    __shared__ uint32_t mask[GP];
    __shared__ uint16_t list_w[NW][NP / 4];
    __shared__ __align__(16) uint32_t sc[GP][TR_PAIR / 4];
    __shared__ float red[NW][TR_PAIR];

    const int b = blockIdx.x, part = b % P, tile_pair = (b / P) % NT_PAIRS, r = b / (P * NT_PAIRS);
    const int t = threadIdx.x, w = t >> 5, l = t & 31, c0 = part * NP;
    const int gp_valid = min(GP, max(0, (n_valid - c0) >> 5));
    if (gp_valid <= 0) return;

    const long long id = ids[r];
    if (id < 0 || id >= E) return;

    for (int g = w; g < gp_valid; g += NW) {
        const float raw = inter[size_t(r) * N + c0 + g * 32 + l];
        const float x = PREACT ? raw : relu2(raw, s, is);
        act[g * 32 + l] = x;
        const uint32_t m = __ballot_sync(~0u, x != 0.f);
        if (!l) mask[g] = m;
    }
    __syncthreads();

    const uint32_t g_mask = (l < gp_valid) ? mask[l] : 0u;
    if (__ballot_sync(~0u, g_mask != 0u) == 0u) return;

    // Static-quarter warp column scan (`w` owns byte `w` of every `mask[g]`):
    const uint32_t mw = (g_mask >> (8 * w)) & 0xFFu;
    const int cnt = __popc(mw);
    int scan = cnt;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int n_up = __shfl_up_sync(~0u, scan, off);
        if (l >= off) scan += n_up;
    }
    const int pre_g = scan - cnt;
    const int T_w = __shfl_sync(~0u, scan, gp_valid - 1);
    if (l < gp_valid && mw != 0u) {
        uint32_t bits = mw;
        int dst = pre_g;
        while (bits != 0u) {
            const int bit = __ffs(bits) - 1;
            list_w[w][dst++] = static_cast<uint16_t>(l * 32 + w * 8 + bit);
            bits &= (bits - 1u);
        }
    }

    const uint8_t* X = W + size_t(id) * WB;
    const uint8_t* Y = Z + size_t(id) * SB;
    for (int g = w; g < gp_valid; g += NW) {
        if (mask[g] != 0u) {
            reinterpret_cast<uint4*>(sc[g])[l] = ld_stream_u4(
                reinterpret_cast<const uint4*>(Y + size_t(c0 / 32 + g) * K + tile_pair * TR_PAIR) + l
            );
        }
    }
    __syncthreads();

    const uint8_t* C = X + size_t(c0) * COLB + tile_pair * (TR_PAIR / 2) + l * 8;
    float acc[16] = {};
    int cur_g = -1;
    uint4 s4 = make_uint4(0u, 0u, 0u, 0u);

    for (int i0 = 0; i0 < T_w; i0 += U) {
        uint2 v[U];
        int c[U];
        #pragma unroll
        for (int u = 0; u < U; u++) {
            const bool ok = (i0 + u) < T_w;
            c[u] = ok ? static_cast<int>(list_w[w][i0 + u]) : -1;
            v[u] = ok ? ld_stream_u2(C + size_t(c[u]) * COLB) : make_uint2(0u, 0u);
        }
        #pragma unroll
        for (int u = 0; u < U; u++) {
            if (c[u] >= 0) {
                const float x = act[c[u]];
                const int g = c[u] >> 5;
                if (g != cur_g) {
                    cur_g = g;
                    s4 = reinterpret_cast<const uint4*>(sc[g])[l];
                }
                float a0[8], a1[8];
                dec4(v[u].x & 0xFFFFu, a0[0], a0[1], a0[2], a0[3]);
                dec4(v[u].x >> 16,     a0[4], a0[5], a0[6], a0[7]);
                dec4(v[u].y & 0xFFFFu, a1[0], a1[1], a1[2], a1[3]);
                dec4(v[u].y >> 16,     a1[4], a1[5], a1[6], a1[7]);
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    acc[j]      += a0[j]     * (x * u32_as_f32(((s4.x >> (8 * j)) & 0xFFu) << 23));
                    acc[4 + j]  += a0[4 + j] * (x * u32_as_f32(((s4.y >> (8 * j)) & 0xFFu) << 23));
                    acc[8 + j]  += a1[j]     * (x * u32_as_f32(((s4.z >> (8 * j)) & 0xFFu) << 23));
                    acc[12 + j] += a1[4 + j] * (x * u32_as_f32(((s4.w >> (8 * j)) & 0xFFu) << 23));
                }
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < 16; j++) red[w][swiz512(l, j)] = acc[j];
    __syncthreads();
    const float r_weight = rw[r];
    for (int i = t; i < TR_PAIR; i += NW * 32) {
        const int si = swiz512_idx(i);
        float p = 0.0f;
        for (int k = 0; k < NW; k++) p += red[k][si];
        atomicAdd(&out[size_t(r) * K + tile_pair * TR_PAIR + i], p * r_weight);
    }
}

template <int N, int M, int P, int UK, bool FUSE_RELU2>
__device__ __forceinline__ void first_shared(
    const Slot& q, const __nv_bfloat16* a, const uint8_t* w1, const uint8_t* sf,
    float* inter, int topk, int nt, int part, float s, float is, float (*sx)[K / P]
) {
    constexpr int NT1 = N / 256;
    constexpr size_t W1B = size_t(NT1) * KT1 * 16384;
    constexpr size_t S1B = size_t(NT1) * KT1 * 1024;
    constexpr int KP = KT1 / P, C = K / P;
    const int t = threadIdx.x, n8c = t >> 5, r8 = (t >> 2) & 7, cg = t & 3;
    if constexpr (C == 1536) {
        // Hot BF16 activations stay in L1/L2 via `__ldg`; cold `w1`/`sf` use `ld_stream_*`.
        if (t < 192) {
            #pragma unroll
            for (int m = 0; m < M; m++) {
                const uint4 v4 = __ldg(
                    reinterpret_cast<const uint4*>(a + size_t(q.r[m] / topk) * K + part * C) + t
                );
                const int b8 = t * 8;
                sx[m][b8 + 0] = u32_as_f32(v4.x << 16);
                sx[m][b8 + 1] = u32_as_f32(v4.x & 0xFFFF0000u);
                sx[m][b8 + 2] = u32_as_f32(v4.y << 16);
                sx[m][b8 + 3] = u32_as_f32(v4.y & 0xFFFF0000u);
                sx[m][b8 + 4] = u32_as_f32(v4.z << 16);
                sx[m][b8 + 5] = u32_as_f32(v4.z & 0xFFFF0000u);
                sx[m][b8 + 6] = u32_as_f32(v4.w << 16);
                sx[m][b8 + 7] = u32_as_f32(v4.w & 0xFFFF0000u);
            }
        }
    } else {
        #pragma unroll
        for (int m = 0; m < M; m++) {
            const uint32_t* x = (const uint32_t*)(a + size_t(q.r[m] / topk) * K + part * C);
            for (int i = t; i < C / 2; i += 256) {
                const uint32_t v = x[i];
                sx[m][2 * i] = u32_as_f32(v << 16);
                sx[m][2 * i + 1] = u32_as_f32(v & 0xFFFF0000u);
            }
        }
    }
    __syncthreads();
    float acc[M][4] = {};
    const uint8_t* W = w1 + size_t(q.id) * W1B;
    const uint8_t* F = sf + size_t(q.id) * S1B;
    for (int k0 = 0; k0 < KP; k0 += UK) {
        uint32_t sv[UK][4];
        uint4 ww[UK][4];
        #pragma unroll
        for (int u = 0; u < UK; u++) {
            const int T = nt * KT1 + part * KP + k0 + u;
            const uint8_t* f = F + size_t(T) * 1024 + n8c * 128 + r8 * 4;
            #pragma unroll
            for (int v = 0; v < 4; v++) {
                sv[u][v] = ld_stream_u32(f + v * 32);
                ww[u][v] = ld_stream_u4(
                    reinterpret_cast<const uint4*>(W + size_t(T) * 16384) +
                    (v << 8 | n8c << 5 | r8 << 2 | cg)
                );
            }
        }
        #pragma unroll
        for (int u = 0; u < UK; u++)
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            uint32_t w[4] = {ww[u][k].x, ww[u][k].y, ww[u][k].z, ww[u][k].w};
            float4 x[M][2];
            #pragma unroll
            for (int m = 0; m < M; m++) {
                const float4* p = (const float4*)&sx[m][(k0 + u) * 128 + k * 32 + cg * 8];
                x[m][0] = p[0];
                x[m][1] = p[1];
            }
            #pragma unroll
            for (int v = 0; v < 4; v++) {
                float b[8];
                dec4(w[v] & 0xFFFFu, b[0], b[1], b[2], b[3]);
                dec4(w[v] >> 16,     b[4], b[5], b[6], b[7]);
                const float sc_val = u32_as_f32(((sv[u][v] >> (8 * k)) & 0xFFu) << 23);
                #pragma unroll
                for (int m = 0; m < M; m++) {
                    acc[m][v] += sc_val * (
                        b[0] * x[m][0].x + b[1] * x[m][0].y + b[2] * x[m][0].z + b[3] * x[m][0].w +
                        b[4] * x[m][1].x + b[5] * x[m][1].y + b[6] * x[m][1].z + b[7] * x[m][1].w
                    );
                }
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < M; m++) {
        #pragma unroll
        for (int v = 0; v < 4; v++) {
            float y = acc[m][v];
            y += __shfl_xor_sync(~0u, y, 1);
            y += __shfl_xor_sync(~0u, y, 2);
            if (!cg) {
                float* o = inter + size_t(q.r[m]) * N + nt * 256 + n8c * 32 + v * 8 + r8;
                if constexpr (P == 1) {
                    *o = FUSE_RELU2 ? relu2(y, s, is) : y;
                } else {
                    atomicAdd(o, y);
                }
            }
        }
    }
}

template <int N, int P, int UK, bool FUSE_RELU2>
__global__ void fc1_shared(
    const Slot* slots, const __nv_bfloat16* a, const uint8_t* w1, const uint8_t* sf,
    float* inter, int topk, int n_valid, float s, float is
) {
    constexpr int NT1 = N / 256;
    __shared__ __align__(16) float sx[MR][K / P];
    const int b = blockIdx.x;
    const int nt = (b / P) % NT1, part = b % P;
    if (nt * 256 >= n_valid) return;
    const Slot q = slots[b / (NT1 * P)];
    if (!q.n) return;
    if (q.n == 1) first_shared<N, 1, P, UK, FUSE_RELU2>(q, a, w1, sf, inter, topk, nt, part, s, is, sx);
    else if (q.n == 2) first_shared<N, 2, P, UK, FUSE_RELU2>(q, a, w1, sf, inter, topk, nt, part, s, is, sx);
    else if (q.n == 3) first_shared<N, 3, P, UK, FUSE_RELU2>(q, a, w1, sf, inter, topk, nt, part, s, is, sx);
    else first_shared<N, 4, P, UK, FUSE_RELU2>(q, a, w1, sf, inter, topk, nt, part, s, is, sx);
}

// `M == 1` (`rt == topk`) fast-path FC1: maps `r -> ids[r]` directly without `group_slots<<<1, 256>>>`
// and fuses `relu2` once (`1x` `tanhf` instead of `3x` across `NT_PAIRS = 3` CTAs).
template <int N, class ID, int P, int UK, bool FUSE_RELU2>
__global__ void fc1_m1_direct(
    const ID* ids, const __nv_bfloat16* a, const uint8_t* w1, const uint8_t* sf,
    float* inter, int topk, int E, int n_valid, float s, float is
) {
    constexpr int NT1 = N / 256;
    __shared__ __align__(16) float sx[1][K / P];
    const int b = blockIdx.x;
    const int nt = (b / P) % NT1, part = b % P;
    if (nt * 256 >= n_valid) return;
    const int r = b / (NT1 * P);
    const long long eid = ids[r];
    if (eid < 0 || eid >= E) return;
    Slot q{};
    q.id = static_cast<int>(eid);
    q.n = 1;
    q.r[0] = r;
    first_shared<N, 1, P, UK, FUSE_RELU2>(q, a, w1, sf, inter, topk, nt, part, s, is, sx);
}

// v3 `second_shared`: upgraded to `TR_PAIR = 512`, `NT_PAIRS = 3`, 64-bit `uint2` (`256 B/warp`)
// `ld_stream_u2` loads + `uint4` register scale cache `s4` + static-quarter warp column order,
// matching `sparse_w2` bit-for-bit (`0-ULP` batch invariance across `M = 1..48`).
template <int M, int NW, int U, int NP, int GP>
__device__ __forceinline__ void second_shared(
    const Slot& q, const uint8_t* C, int T_w, const float (*act)[NP],
    const uint16_t (*list_w)[NP / 4], const uint32_t (*sc)[TR_PAIR / 4],
    float (*red)[MR][TR_PAIR], const float* rw, float* out, int tile_pair
) {
    const int t = threadIdx.x, w = t >> 5, l = t & 31;
    float acc[M][16] = {};
    int cur_g = -1;
    uint4 s4 = make_uint4(0u, 0u, 0u, 0u);

    for (int i0 = 0; i0 < T_w; i0 += U) {
        uint2 v[U];
        int c[U];
        #pragma unroll
        for (int u = 0; u < U; u++) {
            const bool ok = (i0 + u) < T_w;
            c[u] = ok ? static_cast<int>(list_w[w][i0 + u]) : -1;
            v[u] = ok ? ld_stream_u2(C + size_t(c[u]) * COLB) : make_uint2(0u, 0u);
        }
        #pragma unroll
        for (int u = 0; u < U; u++) {
            if (c[u] >= 0) {
                const int g = c[u] >> 5;
                if (g != cur_g) {
                    cur_g = g;
                    s4 = reinterpret_cast<const uint4*>(sc[g])[l];
                }
                float a0[8], a1[8];
                dec4(v[u].x & 0xFFFFu, a0[0], a0[1], a0[2], a0[3]);
                dec4(v[u].x >> 16,     a0[4], a0[5], a0[6], a0[7]);
                dec4(v[u].y & 0xFFFFu, a1[0], a1[1], a1[2], a1[3]);
                dec4(v[u].y >> 16,     a1[4], a1[5], a1[6], a1[7]);
                #pragma unroll
                for (int m = 0; m < M; m++) {
                    const float x = act[m][c[u]];
                    if (x != 0.f) {
                        #pragma unroll
                        for (int j = 0; j < 4; j++) {
                            acc[m][j]      += a0[j]     * (x * u32_as_f32(((s4.x >> (8 * j)) & 0xFFu) << 23));
                            acc[m][4 + j]  += a0[4 + j] * (x * u32_as_f32(((s4.y >> (8 * j)) & 0xFFu) << 23));
                            acc[m][8 + j]  += a1[j]     * (x * u32_as_f32(((s4.z >> (8 * j)) & 0xFFu) << 23));
                            acc[m][12 + j] += a1[4 + j] * (x * u32_as_f32(((s4.w >> (8 * j)) & 0xFFu) << 23));
                        }
                    }
                }
            }
        }
    }
    // `act`, `list_w`, and `sc` are dead past this barrier; `red` reuses the shared-memory union.
    __syncthreads();
    #pragma unroll
    for (int m = 0; m < M; m++) {
        #pragma unroll
        for (int j = 0; j < 16; j++) red[w][m][swiz512(l, j)] = acc[m][j];
    }
    __syncthreads();
    #pragma unroll
    for (int m = 0; m < M; m++) {
        const int r = q.r[m];
        const float r_weight = rw[r];
        for (int i = t; i < TR_PAIR; i += NW * 32) {
            const int si = swiz512_idx(i);
            float p = 0.0f;
            #pragma unroll
            for (int k = 0; k < NW; k++) p += red[k][m][si];
            atomicAdd(&out[size_t(r) * K + tile_pair * TR_PAIR + i], p * r_weight);
        }
    }
}

template <int N, int NW, int U, int P, bool PREACT>
__global__ __launch_bounds__(128, 3) void fc2_shared(
    const Slot* slots, const float* inter, const uint8_t* W, const uint8_t* Z,
    const float* rw, float* out, int n_valid, float s, float is
) {
    static_assert(NW == 4, "static-quarter warp column assignment expects NW == 4");
    constexpr int G = N / 32;
    constexpr int GP = G / P;
    static_assert(GP < 32, "GP must fit in one 32-lane warp scan");
    constexpr int NP = GP * 32;
    constexpr size_t WB = size_t(N) * COLB;
    constexpr size_t SB = size_t(G) * K;

    union SharedUnion {
        struct {
            float act[MR][NP];
            uint32_t mask[GP];
            uint16_t list_w[NW][NP / 4];
            __align__(16) uint32_t sc[GP][TR_PAIR / 4];
        } in;
        float red[NW][MR][TR_PAIR];
    };
    __shared__ __align__(16) SharedUnion smem;

    const int b = blockIdx.x, part = b % P, tile_pair = (b / P) % NT_PAIRS;
    const int t = threadIdx.x, w = t >> 5, l = t & 31, c0 = part * NP;
    const int gp_valid = min(GP, max(0, (n_valid - c0) >> 5));
    if (gp_valid <= 0) return;

    const Slot q = slots[b / (P * NT_PAIRS)];
    if (!q.n) return;

    for (int g = w; g < gp_valid; g += NW) {
        bool any = false;
        #pragma unroll
        for (int m = 0; m < MR; m++) {
            if (m < q.n) {
                const float raw = inter[size_t(q.r[m]) * N + c0 + g * 32 + l];
                const float x = PREACT ? raw : relu2(raw, s, is);
                smem.in.act[m][g * 32 + l] = x;
                any = any || (x != 0.f);
            }
        }
        const uint32_t u = __ballot_sync(~0u, any);
        if (!l) smem.in.mask[g] = u;
    }
    __syncthreads();

    const uint32_t g_mask = (l < gp_valid) ? smem.in.mask[l] : 0u;
    if (__ballot_sync(~0u, g_mask != 0u) == 0u) return;

    const uint32_t mw = (g_mask >> (8 * w)) & 0xFFu;
    const int cnt = __popc(mw);
    int scan = cnt;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int n_up = __shfl_up_sync(~0u, scan, off);
        if (l >= off) scan += n_up;
    }
    const int pre_g = scan - cnt;
    const int T_w = __shfl_sync(~0u, scan, gp_valid - 1);
    if (l < gp_valid && mw != 0u) {
        uint32_t bits = mw;
        int dst = pre_g;
        while (bits != 0u) {
            const int bit = __ffs(bits) - 1;
            smem.in.list_w[w][dst++] = static_cast<uint16_t>(l * 32 + w * 8 + bit);
            bits &= (bits - 1u);
        }
    }

    const uint8_t* Y = Z + size_t(q.id) * SB;
    for (int g = w; g < gp_valid; g += NW) {
        if (smem.in.mask[g] != 0u) {
            reinterpret_cast<uint4*>(smem.in.sc[g])[l] = ld_stream_u4(
                reinterpret_cast<const uint4*>(Y + size_t(c0 / 32 + g) * K + tile_pair * TR_PAIR) + l
            );
        }
    }
    __syncthreads();

    const uint8_t* C = W + size_t(q.id) * WB + size_t(c0) * COLB + tile_pair * (TR_PAIR / 2) + l * 8;
    if (q.n == 1) second_shared<1, NW, U, NP, GP>(q, C, T_w, smem.in.act, smem.in.list_w, smem.in.sc, smem.red, rw, out, tile_pair);
    else if (q.n == 2) second_shared<2, NW, U, NP, GP>(q, C, T_w, smem.in.act, smem.in.list_w, smem.in.sc, smem.red, rw, out, tile_pair);
    else if (q.n == 3) second_shared<3, NW, U, NP, GP>(q, C, T_w, smem.in.act, smem.in.list_w, smem.in.sc, smem.red, rw, out, tile_pair);
    else second_shared<4, NW, U, NP, GP>(q, C, T_w, smem.in.act, smem.in.list_w, smem.in.sc, smem.red, rw, out, tile_pair);
}

// ---------------------------------------------------------------------------
// Wave-7 AoT SM121 `0-ULP` BF16 Tensor-Core Grouped-MoE Kernels (`M > 48`)
// ---------------------------------------------------------------------------
__device__ __forceinline__ void zs_mma_m16n8k16_bf16_f32(
    float& d0,
    float& d1,
    float& d2,
    float& d3,
    uint32_t a0,
    uint32_t a1,
    uint32_t a2,
    uint32_t a3,
    uint32_t b0,
    uint32_t b1
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1)
    );
#else
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = lane >> 2;
    const int q = lane & 3;
    const int c0 = 2 * q;
    const int c1 = c0 + 1;
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int la = (g << 2) + t;
        const int lb0 = (c0 << 2) + t;
        const int lb1 = (c1 << 2) + t;
        const uint32_t wa0 = __shfl_sync(~0u, a0, la);
        const uint32_t wa1 = __shfl_sync(~0u, a1, la);
        const uint32_t wa2 = __shfl_sync(~0u, a2, la);
        const uint32_t wa3 = __shfl_sync(~0u, a3, la);
        const uint32_t wb0_0 = __shfl_sync(~0u, b0, lb0);
        const uint32_t wb1_0 = __shfl_sync(~0u, b1, lb0);
        const uint32_t wb0_1 = __shfl_sync(~0u, b0, lb1);
        const uint32_t wb1_1 = __shfl_sync(~0u, b1, lb1);

        const float a_lo0 = bf16_u16_to_f32(static_cast<uint16_t>(wa0 & 0xFFFFu));
        const float a_lo1 = bf16_u16_to_f32(static_cast<uint16_t>(wa0 >> 16));
        const float a_lo2 = bf16_u16_to_f32(static_cast<uint16_t>(wa2 & 0xFFFFu));
        const float a_lo3 = bf16_u16_to_f32(static_cast<uint16_t>(wa2 >> 16));
        const float a_hi0 = bf16_u16_to_f32(static_cast<uint16_t>(wa1 & 0xFFFFu));
        const float a_hi1 = bf16_u16_to_f32(static_cast<uint16_t>(wa1 >> 16));
        const float a_hi2 = bf16_u16_to_f32(static_cast<uint16_t>(wa3 & 0xFFFFu));
        const float a_hi3 = bf16_u16_to_f32(static_cast<uint16_t>(wa3 >> 16));

        const float b_e0 = bf16_u16_to_f32(static_cast<uint16_t>(wb0_0 & 0xFFFFu));
        const float b_e1 = bf16_u16_to_f32(static_cast<uint16_t>(wb0_0 >> 16));
        const float b_e2 = bf16_u16_to_f32(static_cast<uint16_t>(wb1_0 & 0xFFFFu));
        const float b_e3 = bf16_u16_to_f32(static_cast<uint16_t>(wb1_0 >> 16));
        const float b_o0 = bf16_u16_to_f32(static_cast<uint16_t>(wb0_1 & 0xFFFFu));
        const float b_o1 = bf16_u16_to_f32(static_cast<uint16_t>(wb0_1 >> 16));
        const float b_o2 = bf16_u16_to_f32(static_cast<uint16_t>(wb1_1 & 0xFFFFu));
        const float b_o3 = bf16_u16_to_f32(static_cast<uint16_t>(wb1_1 >> 16));

        d0 = fadd_fmul_rn_f32(d0, a_lo0, b_e0);
        d0 = fadd_fmul_rn_f32(d0, a_lo1, b_e1);
        d0 = fadd_fmul_rn_f32(d0, a_lo2, b_e2);
        d0 = fadd_fmul_rn_f32(d0, a_lo3, b_e3);

        d1 = fadd_fmul_rn_f32(d1, a_lo0, b_o0);
        d1 = fadd_fmul_rn_f32(d1, a_lo1, b_o1);
        d1 = fadd_fmul_rn_f32(d1, a_lo2, b_o2);
        d1 = fadd_fmul_rn_f32(d1, a_lo3, b_o3);

        d2 = fadd_fmul_rn_f32(d2, a_hi0, b_e0);
        d2 = fadd_fmul_rn_f32(d2, a_hi1, b_e1);
        d2 = fadd_fmul_rn_f32(d2, a_hi2, b_e2);
        d2 = fadd_fmul_rn_f32(d2, a_hi3, b_e3);

        d3 = fadd_fmul_rn_f32(d3, a_hi0, b_o0);
        d3 = fadd_fmul_rn_f32(d3, a_hi1, b_o1);
        d3 = fadd_fmul_rn_f32(d3, a_hi2, b_o2);
        d3 = fadd_fmul_rn_f32(d3, a_hi3, b_o3);
    }
#endif
}

template <class ID, int BM, int G_GROUPS>
__global__ __launch_bounds__(256, 2) void group_tiles_tc_kernel(
    const ID* __restrict__ ids,
    int32_t* __restrict__ rank_tmp,
    int32_t* __restrict__ sorted_r,
    int32_t* __restrict__ tile_expert,
    int32_t* __restrict__ tile_offset,
    int32_t* __restrict__ tile_count,
    int32_t* __restrict__ num_tiles_dev,
    uint8_t* __restrict__ group_mask,
    int rt,
    int E
) {
    __shared__ int cnt[512];
    __shared__ int tile_base[512];
    __shared__ int row_base[512];
    __shared__ int sum_tiles[32];
    __shared__ int sum_rows[32];

    const int t = static_cast<int>(threadIdx.x);
    for (int e = t; e < 512; e += 256) {
        cnt[e] = 0;
    }
    __syncthreads();

    for (int i = t; i < rt; i += 256) {
        const long long v = static_cast<long long>(ids[i]);
        if (v >= 0 && v < E) {
            rank_tmp[i] = atomicAdd(&cnt[v], 1);
        }
    }
    __syncthreads();

    if (t < 32) {
        int at = 0;
        int ar = 0;
        for (int k = 0; k < 16; ++k) {
            const int c = cnt[t * 16 + k];
            at += (c + BM - 1) / BM;
            ar += c;
        }
        sum_tiles[t] = at;
        sum_rows[t] = ar;
    }
    __syncthreads();

    for (int e = t; e < 512; e += 256) {
        int at = 0;
        int ar = 0;
        for (int k = 0; k < e / 16; ++k) {
            at += sum_tiles[k];
            ar += sum_rows[k];
        }
        for (int k = (e & ~15); k < e; ++k) {
            const int c = cnt[k];
            at += (c + BM - 1) / BM;
            ar += c;
        }
        tile_base[e] = at;
        row_base[e] = ar;
    }
    __syncthreads();

    const int total_tiles = tile_base[511] + (cnt[511] + BM - 1) / BM;
    if (t == 0) {
        *num_tiles_dev = total_tiles;
    }

    const size_t total_mask_bytes = static_cast<size_t>(total_tiles) * static_cast<size_t>(G_GROUPS);
    for (size_t idx = static_cast<size_t>(t); idx < total_mask_bytes; idx += 256u) {
        group_mask[idx] = 0u;
    }

    for (int e = t; e < E; e += 256) {
        const int c = cnt[e];
        const int nt = (c + BM - 1) / BM;
        const int tb = tile_base[e];
        const int rb = row_base[e];
        for (int q = 0; q < nt; ++q) {
            tile_expert[tb + q] = e;
            tile_offset[tb + q] = rb + q * BM;
            tile_count[tb + q] = min(BM, c - q * BM);
        }
    }

    for (int i = t; i < rt; i += 256) {
        const long long v = static_cast<long long>(ids[i]);
        if (v >= 0 && v < E) {
            sorted_r[row_base[v] + rank_tmp[i]] = i;
        }
    }
}

// AoT SM121 BF16 Tensor-Core `fc1_tc_kernel<N, BM>` (`[BM in {16, 64}, BN=64, BK=128]`):
// Streams `w1` (`N256/K128` QMMA-repacked) + `w1_blockscale` once per `BM`-token expert tile,
// decodes `E2M1 * 2^(UE8M0-127)` 0-ULP into BF16, executes `mma.m16n8k16.f32.bf16.bf16.f32`,
// fuses `clamped_relu2`, and writes 2-bit-per-32-col half-group activity flags to `group_mask`.
template <int N, int BM>
__global__ __launch_bounds__(128, 3) void fc1_tc_kernel(
    const int32_t* __restrict__ sorted_r,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_offset,
    const int32_t* __restrict__ tile_count,
    const int32_t* __restrict__ num_tiles_dev,
    const __nv_bfloat16* __restrict__ a,
    const uint8_t* __restrict__ w1,
    const uint8_t* __restrict__ sf,
    uint16_t* __restrict__ inter_bf16,
    uint8_t* __restrict__ group_mask,
    int topk,
    float s,
    float is
) {
    static_assert(BM == 16 || BM == 64, "BM must be 16 or 64");
    constexpr int NT1 = N / 256;
    constexpr int G_GROUPS = N / 32;
    constexpr int kMTiles = BM / 8;
    constexpr size_t W1B = static_cast<size_t>(NT1) * KT1 * 16384u;
    constexpr size_t S1B = static_cast<size_t>(NT1) * KT1 * 1024u;

    const int tile_id = static_cast<int>(blockIdx.y);
    if (tile_id >= *num_tiles_dev) return;

    const int valid_m = tile_count[tile_id];
    if (valid_m <= 0) return;

    __shared__ int s_r[BM];
    __shared__ uint8_t s_nz[4];
    __shared__ __align__(16) uint4 s_x[BM][16];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int q = lane & 3;

    const int bx = static_cast<int>(blockIdx.x);
    const int nt = bx >> 2;
    const int cta_sub = bx & 3;
    const int n8c = cta_sub * 2 + (warp >> 1);
    const int half16 = warp & 1;

    const int eid = tile_expert[tile_id];
    const int t_off = tile_offset[tile_id];
    for (int m = tid; m < BM; m += 128) {
        s_r[m] = (m < valid_m) ? sorted_r[t_off + m] : -1;
    }
    __syncthreads();

    const uint8_t* W1_e = w1 + static_cast<size_t>(eid) * W1B;
    const uint8_t* F1_e = sf + static_cast<size_t>(eid) * S1B;
    const uint16_t* a_u16 = reinterpret_cast<const uint16_t*>(a);

    float acc[kMTiles][4];
    #pragma unroll
    for (int mt = 0; mt < kMTiles; ++mt) {
        acc[mt][0] = 0.0f;
        acc[mt][1] = 0.0f;
        acc[mt][2] = 0.0f;
        acc[mt][3] = 0.0f;
    }

    for (int kt = 0; kt < KT1; ++kt) {
        constexpr int kVecs = BM * 16;
        for (int idx = tid; idx < kVecs; idx += 128) {
            const int r = idx >> 4;
            const int c = idx & 15;
            const int rs = s_r[r];
            uint4 v4 = make_uint4(0u, 0u, 0u, 0u);
            if (rs >= 0) {
                v4 = __ldg(
                    reinterpret_cast<const uint4*>(
                        a_u16 + static_cast<size_t>(rs / topk) * K + kt * 128
                    ) + c
                );
            }
            s_x[r][tc_swiz_u4(r, c)] = v4;
        }
        __syncthreads();

        const int T = nt * KT1 + kt;
        const uint8_t* f = F1_e + static_cast<size_t>(T) * 1024u + n8c * 128 + g * 4;
        const uint32_t sv_lo = ld_stream_u32(f + (2 * half16 + 0) * 32);
        const uint32_t sv_hi = ld_stream_u32(f + (2 * half16 + 1) * 32);
        const uint4* w_tile = reinterpret_cast<const uint4*>(W1_e + static_cast<size_t>(T) * 16384u);

        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint4* w4_ptr = w_tile + ((k << 8) | (n8c << 5) | (g << 2) | q);
            const uint2 w_pair = ld_stream_u2(reinterpret_cast<const uint2*>(w4_ptr) + half16);
            const uint32_t sc_lo = (sv_lo >> (8 * k)) & 0xFFu;
            const uint32_t sc_hi = (sv_hi >> (8 * k)) & 0xFFu;

            uint32_t al0, al1, al2, al3;
            uint32_t ah0, ah1, ah2, ah3;
            dec4_scaled_bf16x2(w_pair.x & 0xFFFFu, sc_lo, al0, al1);
            dec4_scaled_bf16x2(w_pair.x >> 16,     sc_lo, al2, al3);
            dec4_scaled_bf16x2(w_pair.y & 0xFFFFu, sc_hi, ah0, ah1);
            dec4_scaled_bf16x2(w_pair.y >> 16,     sc_hi, ah2, ah3);

            #pragma unroll
            for (int mt = 0; mt < kMTiles; ++mt) {
                const int r_m = mt * 8 + g;
                const uint4 bx = s_x[r_m][tc_swiz_u4(r_m, k * 4 + q)];
                zs_mma_m16n8k16_bf16_f32(
                    acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3],
                    al0, ah0, al1, ah1, bx.x, bx.y
                );
                zs_mma_m16n8k16_bf16_f32(
                    acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3],
                    al2, ah2, al3, ah3, bx.z, bx.w
                );
            }
        }

        if (kt + 1 < KT1) {
            __syncthreads();
        }
    }

    const int col_lo = nt * 256 + n8c * 32 + half16 * 16 + g;
    const int col_hi = col_lo + 8;
    bool any_nz = false;

    #pragma unroll
    for (int mt = 0; mt < kMTiles; ++mt) {
        const int tok0 = mt * 8 + 2 * q + 0;
        const int tok1 = tok0 + 1;
        if (tok0 < valid_m) {
            const int rs0 = s_r[tok0];
            const uint16_t y_lo0 = relu2_bf16_u16(acc[mt][0], s, is);
            const uint16_t y_hi0 = relu2_bf16_u16(acc[mt][2], s, is);
            inter_bf16[static_cast<size_t>(rs0) * N + col_lo] = y_lo0;
            inter_bf16[static_cast<size_t>(rs0) * N + col_hi] = y_hi0;
            any_nz = any_nz || (y_lo0 != 0u) || (y_hi0 != 0u);
        }
        if (tok1 < valid_m) {
            const int rs1 = s_r[tok1];
            const uint16_t y_lo1 = relu2_bf16_u16(acc[mt][1], s, is);
            const uint16_t y_hi1 = relu2_bf16_u16(acc[mt][3], s, is);
            inter_bf16[static_cast<size_t>(rs1) * N + col_lo] = y_lo1;
            inter_bf16[static_cast<size_t>(rs1) * N + col_hi] = y_hi1;
            any_nz = any_nz || (y_lo1 != 0u) || (y_hi1 != 0u);
        }
    }

    const uint32_t warp_nz = __ballot_sync(~0u, any_nz ? 1 : 0);
    if (lane == 0) {
        s_nz[warp] = (warp_nz != 0u) ? static_cast<uint8_t>(1u << half16) : 0u;
    }
    __syncthreads();
    if (tid < 2) {
        group_mask[static_cast<size_t>(tile_id) * G_GROUPS + bx * 2 + tid] =
            static_cast<uint8_t>(s_nz[tid * 2] | s_nz[tid * 2 + 1]);
    }
}

// AoT SM121 BF16 Tensor-Core `fc2_tc_kernel<N, BM>` (`[BM in {16, 64}, BH=64, BK_STEP=16]`):
// Reads column-major `W` + `S` directly once per `BM`-token expert tile (no `zs_tile` / no `tile_arena`),
// skipping 100% of DRAM bytes & Tensor-Core MMAs on all-zero 32-col groups and 16-col half-groups,
// using bank-conflict-free 12-word (`48 B`) shared-memory strides.
template <int N, int BM>
__global__ __launch_bounds__(128, 3) void fc2_tc_kernel(
    const int32_t* __restrict__ sorted_r,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_offset,
    const int32_t* __restrict__ tile_count,
    const int32_t* __restrict__ num_tiles_dev,
    const uint16_t* __restrict__ inter_bf16,
    const uint8_t* __restrict__ group_mask,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ S,
    const float* __restrict__ rw,
    float* __restrict__ route_out_f32,
    uint16_t* __restrict__ per_route_out_bf16,
    int n_valid,
    int write_per_route_bf16
) {
    static_assert(BM == 16 || BM == 64, "BM must be 16 or 64");
    constexpr int G_GROUPS = N / 32;
    constexpr int kMTiles = BM / 8;
    constexpr int kSmemStrideU32 = 12;  // gcd(12, 32) == 4 -> 32-bank bijection across (g in 0..7, q in 0..3)
    constexpr int kSmemStrideU16 = kSmemStrideU32 * 2;
    constexpr size_t WB = static_cast<size_t>(N) * COLB;
    constexpr size_t SB = static_cast<size_t>(G_GROUPS) * K;

    const int tile_id = static_cast<int>(blockIdx.y);
    if (tile_id >= *num_tiles_dev) return;

    const int valid_m = tile_count[tile_id];
    if (valid_m <= 0) return;

    __shared__ int s_r[BM];
    __shared__ uint8_t s_gmask[G_GROUPS];
    __shared__ __align__(16) uint8_t s_scale[64];
    __shared__ __align__(16) uint32_t s_w[64][kSmemStrideU32];
    __shared__ __align__(16) uint32_t s_act[BM][kSmemStrideU32];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int q = lane & 3;
    const int h0 = static_cast<int>(blockIdx.x) * 64;
    const int gp_valid = min(G_GROUPS, max(0, n_valid >> 5));

    const int eid = tile_expert[tile_id];
    const int t_off = tile_offset[tile_id];
    for (int m = tid; m < BM; m += 128) {
        s_r[m] = (m < valid_m) ? sorted_r[t_off + m] : -1;
    }
    for (int grp = tid; grp < gp_valid; grp += 128) {
        s_gmask[grp] = group_mask[static_cast<size_t>(tile_id) * G_GROUPS + grp];
    }
    __syncthreads();

    const uint8_t* W_e = W + static_cast<size_t>(eid) * WB;
    const uint8_t* S_e = S + static_cast<size_t>(eid) * SB;
    uint16_t* sw16 = reinterpret_cast<uint16_t*>(&s_w[0][0]);

    float acc[kMTiles][4];
    #pragma unroll
    for (int mt = 0; mt < kMTiles; ++mt) {
        acc[mt][0] = 0.0f;
        acc[mt][1] = 0.0f;
        acc[mt][2] = 0.0f;
        acc[mt][3] = 0.0f;
    }

    for (int grp = 0; grp < gp_valid; ++grp) {
        const uint8_t gm = s_gmask[grp];
        if (gm == 0u) continue;

        __syncthreads();
        if (tid < 16) {
            reinterpret_cast<uint32_t*>(s_scale)[tid] = ld_stream_u32(
                S_e + static_cast<size_t>(grp) * K + h0 + tid * 4
            );
        }
        __syncthreads();

        for (int half16 = 0; half16 < 2; ++half16) {
            if (((gm >> half16) & 1u) == 0u) continue;
            if (half16 == 1 && (gm & 1u) != 0u) {
                __syncthreads();
            }

            const int c0 = grp * 32 + half16 * 16;
            const int col_l = tid >> 3;
            const int seg = tid & 7;

            const uint32_t w8 = ld_stream_u32(
                W_e + static_cast<size_t>(c0 + col_l) * COLB +
                static_cast<size_t>(h0 >> 1) + static_cast<size_t>(seg) * 4u
            );
            const uint2 sc8 = reinterpret_cast<const uint2*>(s_scale)[seg];

            uint32_t u01, u23, u45, u67;
            dec4_unscaled_bf16x2(w8 & 0xFFFFu, u01, u23);
            dec4_unscaled_bf16x2(w8 >> 16,     u45, u67);
            const uint32_t b01 = mul_bf16x2_ue8m0_pair(u01, sc8.x & 0xFFu, (sc8.x >> 8) & 0xFFu);
            const uint32_t b23 = mul_bf16x2_ue8m0_pair(u23, (sc8.x >> 16) & 0xFFu, (sc8.x >> 24) & 0xFFu);
            const uint32_t b45 = mul_bf16x2_ue8m0_pair(u45, sc8.y & 0xFFu, (sc8.y >> 8) & 0xFFu);
            const uint32_t b67 = mul_bf16x2_ue8m0_pair(u67, (sc8.y >> 16) & 0xFFu, (sc8.y >> 24) & 0xFFu);

            const int dh0 = seg * 8;
            sw16[(dh0 + 0) * kSmemStrideU16 + col_l] = static_cast<uint16_t>(b01 & 0xFFFFu);
            sw16[(dh0 + 1) * kSmemStrideU16 + col_l] = static_cast<uint16_t>(b01 >> 16);
            sw16[(dh0 + 2) * kSmemStrideU16 + col_l] = static_cast<uint16_t>(b23 & 0xFFFFu);
            sw16[(dh0 + 3) * kSmemStrideU16 + col_l] = static_cast<uint16_t>(b23 >> 16);
            sw16[(dh0 + 4) * kSmemStrideU16 + col_l] = static_cast<uint16_t>(b45 & 0xFFFFu);
            sw16[(dh0 + 5) * kSmemStrideU16 + col_l] = static_cast<uint16_t>(b45 >> 16);
            sw16[(dh0 + 6) * kSmemStrideU16 + col_l] = static_cast<uint16_t>(b67 & 0xFFFFu);
            sw16[(dh0 + 7) * kSmemStrideU16 + col_l] = static_cast<uint16_t>(b67 >> 16);

            constexpr int kActVecs = BM * 2;
            for (int idx = tid; idx < kActVecs; idx += 128) {
                const int r = idx >> 1;
                const int h8 = idx & 1;
                const int rs = s_r[r];
                uint4 a4 = make_uint4(0u, 0u, 0u, 0u);
                if (rs >= 0) {
                    a4 = __ldg(
                        reinterpret_cast<const uint4*>(
                            inter_bf16 + static_cast<size_t>(rs) * N + c0
                        ) + h8
                    );
                }
                s_act[r][h8 * 4 + 0] = a4.x;
                s_act[r][h8 * 4 + 1] = a4.y;
                s_act[r][h8 * 4 + 2] = a4.z;
                s_act[r][h8 * 4 + 3] = a4.w;
            }
            __syncthreads();

            const uint32_t a0 = s_w[warp * 16 + g][q];
            const uint32_t a1 = s_w[warp * 16 + g + 8][q];
            const uint32_t a2 = s_w[warp * 16 + g][4 + q];
            const uint32_t a3 = s_w[warp * 16 + g + 8][4 + q];

            #pragma unroll
            for (int mt = 0; mt < kMTiles; ++mt) {
                const int r_m = mt * 8 + g;
                zs_mma_m16n8k16_bf16_f32(
                    acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3],
                    a0, a1, a2, a3,
                    s_act[r_m][q], s_act[r_m][4 + q]
                );
            }
        }
    }

    const int h_lo = h0 + warp * 16 + g;
    const int h_hi = h_lo + 8;

    #pragma unroll
    for (int mt = 0; mt < kMTiles; ++mt) {
        const int tok0 = mt * 8 + 2 * q + 0;
        const int tok1 = tok0 + 1;
        if (tok0 < valid_m) {
            const int rs0 = s_r[tok0];
            const float w0 = rw[rs0];
            const float v_lo = acc[mt][0] * w0;
            const float v_hi = acc[mt][2] * w0;
            if (write_per_route_bf16) {
                per_route_out_bf16[static_cast<size_t>(rs0) * K + h_lo] = f32_to_bf16_satfinite_rn(v_lo);
                per_route_out_bf16[static_cast<size_t>(rs0) * K + h_hi] = f32_to_bf16_satfinite_rn(v_hi);
            } else {
                route_out_f32[static_cast<size_t>(rs0) * K + h_lo] = v_lo;
                route_out_f32[static_cast<size_t>(rs0) * K + h_hi] = v_hi;
            }
        }
        if (tok1 < valid_m) {
            const int rs1 = s_r[tok1];
            const float w1_r = rw[rs1];
            const float v_lo = acc[mt][1] * w1_r;
            const float v_hi = acc[mt][3] * w1_r;
            if (write_per_route_bf16) {
                per_route_out_bf16[static_cast<size_t>(rs1) * K + h_lo] = f32_to_bf16_satfinite_rn(v_lo);
                per_route_out_bf16[static_cast<size_t>(rs1) * K + h_hi] = f32_to_bf16_satfinite_rn(v_hi);
            } else {
                route_out_f32[static_cast<size_t>(rs1) * K + h_lo] = v_lo;
                route_out_f32[static_cast<size_t>(rs1) * K + h_hi] = v_hi;
            }
        }
    }
}

template <class ID>
__global__ __launch_bounds__(256, 2) void finish_route_sums_tc_kernel(
    const ID* __restrict__ ids,
    const float* __restrict__ route_out_f32,
    uint32_t* __restrict__ out_bf16x2,
    int m_tokens,
    int topk,
    int E
) {
    constexpr int kWordsPerRow = K / 2;
    const int total_words = m_tokens * kWordsPerRow;
    const float2* sum2 = reinterpret_cast<const float2*>(route_out_f32);
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x;
         idx < total_words;
         idx += gridDim.x * blockDim.x) {
        const int tok = idx / kWordsPerRow;
        const int col2 = idx % kWordsPerRow;
        float sx = 0.0f;
        float sy = 0.0f;
        const size_t base_r = static_cast<size_t>(tok) * static_cast<size_t>(topk);
        for (int j = 0; j < topk; ++j) {
            const long long eid = static_cast<long long>(ids[base_r + static_cast<size_t>(j)]);
            if (eid >= 0 && eid < E) {
                const float2 v = sum2[(base_r + static_cast<size_t>(j)) * kWordsPerRow + col2];
                sx += v.x;
                sy += v.y;
            }
        }
        out_bf16x2[idx] = bf2(sx, sy);
    }
}

template <class ID>
__global__ __launch_bounds__(256, 2) void zero_invalid_routes_bf16_kernel(
    const ID* __restrict__ ids,
    uint32_t* __restrict__ per_route_bf16x2,
    int rt,
    int E
) {
    constexpr int kWordsPerRow = K / 2;
    const int total_words = rt * kWordsPerRow;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x;
         idx < total_words;
         idx += gridDim.x * blockDim.x) {
        const int r = idx / kWordsPerRow;
        const long long eid = static_cast<long long>(ids[r]);
        if (eid < 0 || eid >= E) {
            per_route_bf16x2[idx] = 0u;
        }
    }
}

__global__ __launch_bounds__(256, 2) void zero_u32_words_kernel(
    uint32_t* __restrict__ dst,
    int total_words
) {
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x;
         idx < total_words;
         idx += gridDim.x * blockDim.x) {
        dst[idx] = 0u;
    }
}

template <int N, int P>
struct Ops {
    static constexpr int G = N / 32;
    static constexpr int KT = N / 128;
    static constexpr int NT1 = N / 256;
    static constexpr size_t WB = size_t(N) * COLB;
    static constexpr size_t SB = size_t(G) * K;

    static size_t bytes(int E, int scales) { return size_t(E) * (scales ? SB : WB); }

    static int build(const void* w2, const void* sfb, void* W, void* S, int E, cudaStream_t st) {
        build_cols<N><<<E * NT * KT, 256, 0, st>>>(
            (const uint32_t*)w2, (const uint8_t*)sfb, (uint8_t*)W, (uint8_t*)S, 0
        );
        return int(cudaGetLastError());
    }

    static int tile(const void* W, void* w2, int E, cudaStream_t st) {
        tile_cols<N><<<E * NT * KT, 256, 0, st>>>((const uint8_t*)W, (uint32_t*)w2);
        return int(cudaGetLastError());
    }

    static int tile_active(
        const void* W, void* w2, const void* ids, int id64, int rt,
        void* mask_scratch, int E, cudaStream_t st
    ) {
        if (E <= 0 || E > 512 || rt < 0 || mask_scratch == nullptr) return -1;
        if (rt == 0) return 0;
        uint8_t* active_mask = static_cast<uint8_t*>(mask_scratch);
        if (id64) {
            mark_active_experts<int64_t><<<1, 256, 0, st>>>(
                static_cast<const int64_t*>(ids), active_mask, rt, E
            );
        } else {
            mark_active_experts<int32_t><<<1, 256, 0, st>>>(
                static_cast<const int32_t*>(ids), active_mask, rt, E
            );
        }
        tile_cols_masked<N><<<E * NT * KT, 256, 0, st>>>(
            static_cast<const uint8_t*>(W), active_mask, static_cast<uint32_t*>(w2)
        );
        return int(cudaGetLastError());
    }

    template <bool PREACT>
    static int launch_run(
        const void* inter, const void* W, const void* S, const void* ids, int id64,
        const void* rw, void* sum, void* out, int rt, int topk, int E, int n_valid, float s, cudaStream_t st
    ) {
        if (n_valid > 0) {
            const int B = rt * NT_PAIRS * P;
            if (id64) {
                sparse_w2<N, int64_t, 4, 8, P, PREACT><<<B, 128, 0, st>>>(
                    (const float*)inter, (const uint8_t*)W, (const uint8_t*)S,
                    (const int64_t*)ids, (const float*)rw, (float*)sum, E, n_valid, s, 1.f / s
                );
            } else {
                sparse_w2<N, int32_t, 4, 8, P, PREACT><<<B, 128, 0, st>>>(
                    (const float*)inter, (const uint8_t*)W, (const uint8_t*)S,
                    (const int32_t*)ids, (const float*)rw, (float*)sum, E, n_valid, s, 1.f / s
                );
            }
        }
        const int m_tokens = rt / topk;
        const int words = m_tokens * (K / 2);
        finish_sums_slots<<<(words + 255) / 256, 256, 0, st>>>(
            (float*)sum, (uint32_t*)out, m_tokens, topk
        );
        return int(cudaGetLastError());
    }

    static int run(
        const void* inter, const void* W, const void* S, const void* ids, int id64,
        const void* rw, void* sum, void* out, int rt, int topk, int E, int n_valid, float s, cudaStream_t st
    ) {
        return launch_run<false>(inter, W, S, ids, id64, rw, sum, out, rt, topk, E, n_valid, s, st);
    }

    static int m1(
        const void* ids, int id64, const void* a, const void* w1, const void* sf,
        void* inter, const void* W, const void* S, const void* rw, void* sum, void* out,
        int rt, int topk, int E, int n_valid, float s, cudaStream_t st
    ) {
        if (rt > 512 || E > 512 || rt != topk) return -1;
        if (n_valid > 0) {
            if (id64) {
                fc1_m1_direct<N, int64_t, 1, 2, true><<<rt * NT1, 256, 0, st>>>(
                    (const int64_t*)ids, (const __nv_bfloat16*)a, (const uint8_t*)w1,
                    (const uint8_t*)sf, (float*)inter, topk, E, n_valid, s, 1.f / s
                );
            } else {
                fc1_m1_direct<N, int32_t, 1, 2, true><<<rt * NT1, 256, 0, st>>>(
                    (const int32_t*)ids, (const __nv_bfloat16*)a, (const uint8_t*)w1,
                    (const uint8_t*)sf, (float*)inter, topk, E, n_valid, s, 1.f / s
                );
            }
        }
        return launch_run<true>(inter, W, S, ids, id64, rw, sum, out, rt, topk, E, n_valid, s, st);
    }

    static void ensure_shared_smem_carveout() {
#ifdef CUDART_VERSION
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
            fc1_shared<N, 1, 2, false>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100
        );
        (void)cudaFuncSetAttribute(
            fc1_shared<N, 1, 2, true>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100
        );
        (void)cudaFuncSetAttribute(
            fc2_shared<N, 4, 8, P, false>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100
        );
        (void)cudaFuncSetAttribute(
            fc2_shared<N, 4, 8, P, true>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100
        );
        (void)cudaGetLastError();
        s_carveout_mask.fetch_or(dev_bit, std::memory_order_relaxed);
#endif
    }

    template <bool FUSE_RELU2>
    static int launch_fc1(
        const void* ids, int id64, void* slots, const void* a, const void* w1,
        const void* sf, void* inter, int rt, int topk, int E, int n_valid, float s, cudaStream_t st
    ) {
        if (rt > MAX_SLOTS || E > 512) return -1;
        ensure_shared_smem_carveout();
        if (id64) group_slots<int64_t><<<1, 256, 0, st>>>((const int64_t*)ids, (Slot*)slots, rt, E);
        else group_slots<int32_t><<<1, 256, 0, st>>>((const int32_t*)ids, (Slot*)slots, rt, E);
        if (n_valid > 0) {
            const float is = FUSE_RELU2 ? (1.f / s) : 0.f;
            fc1_shared<N, 1, 2, FUSE_RELU2><<<rt * NT1, 256, 0, st>>>(
                (const Slot*)slots, (const __nv_bfloat16*)a, (const uint8_t*)w1,
                (const uint8_t*)sf, (float*)inter, topk, n_valid, s, is
            );
        }
        return int(cudaGetLastError());
    }

    static int fc1(
        const void* ids, int id64, void* slots, const void* a, const void* w1,
        const void* sf, void* inter, int rt, int topk, int E, int n_valid, cudaStream_t st
    ) {
        return launch_fc1<false>(ids, id64, slots, a, w1, sf, inter, rt, topk, E, n_valid, 1.f, st);
    }

    static int fc1_act(
        const void* ids, int id64, void* slots, const void* a, const void* w1,
        const void* sf, void* inter, int rt, int topk, int E, int n_valid, float s, cudaStream_t st
    ) {
        return launch_fc1<true>(ids, id64, slots, a, w1, sf, inter, rt, topk, E, n_valid, s, st);
    }

    template <bool PREACT>
    static int launch_fc2(
        const void* slots, const void* inter, const void* W, const void* S,
        const void* rw, void* sum, void* out, int rt, int topk, int n_valid, float s, cudaStream_t st
    ) {
        if (n_valid > 0) {
            ensure_shared_smem_carveout();
            fc2_shared<N, 4, 8, P, PREACT><<<rt * NT_PAIRS * P, 128, 0, st>>>(
                (const Slot*)slots, (const float*)inter, (const uint8_t*)W,
                (const uint8_t*)S, (const float*)rw, (float*)sum, n_valid, s, 1.f / s
            );
        }
        const int m_tokens = rt / topk;
        const int words = m_tokens * (K / 2);
        finish_sums_slots<<<(words + 255) / 256, 256, 0, st>>>(
            (float*)sum, (uint32_t*)out, m_tokens, topk
        );
        return int(cudaGetLastError());
    }

    static int fc2(
        const void* slots, const void* inter, const void* W, const void* S,
        const void* rw, void* sum, void* out, int rt, int topk, int n_valid, float s, cudaStream_t st
    ) {
        return launch_fc2<false>(slots, inter, W, S, rw, sum, out, rt, topk, n_valid, s, st);
    }

    static int fc2_preact(
        const void* slots, const void* inter, const void* W, const void* S,
        const void* rw, void* sum, void* out, int rt, int topk, int n_valid, float s, cudaStream_t st
    ) {
        return launch_fc2<true>(slots, inter, W, S, rw, sum, out, rt, topk, n_valid, s, st);
    }

    static void ensure_tc_smem_carveout() {
#ifdef CUDART_VERSION
        static std::atomic<uint64_t> s_tc_carveout_mask{0};
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
            return;
        }
        const uint64_t dev_bit = 1ULL << static_cast<unsigned>(dev);
        if ((s_tc_carveout_mask.load(std::memory_order_relaxed) & dev_bit) != 0ULL) {
            return;
        }
        (void)cudaFuncSetAttribute(
            fc1_tc_kernel<N, 16>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100
        );
        (void)cudaFuncSetAttribute(
            fc1_tc_kernel<N, 64>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100
        );
        (void)cudaFuncSetAttribute(
            fc2_tc_kernel<N, 16>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100
        );
        (void)cudaFuncSetAttribute(
            fc2_tc_kernel<N, 64>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100
        );
        (void)cudaGetLastError();
        s_tc_carveout_mask.fetch_or(dev_bit, std::memory_order_relaxed);
#endif
    }

    template <class ID, int BM>
    static int launch_moe_tc_typed(
        const ID* ids,
        const __nv_bfloat16* a,
        const uint8_t* w1,
        const uint8_t* sf,
        const uint8_t* W,
        const uint8_t* S,
        const float* rw,
        void* tc_meta_inter_ws,
        float* route_out_f32,
        void* out_bf16,
        int rt,
        int topk,
        int E,
        int n_valid,
        float s,
        int write_per_route_bf16,
        cudaStream_t st
    ) {
        const ZsTcWorkspaceLayout ws = zs_slice_tc_workspace(tc_meta_inter_ws, rt, N);
        const int max_tiles = (rt + BM - 1) / BM + E;

        group_tiles_tc_kernel<ID, BM, G><<<1, 256, 0, st>>>(
            ids,
            ws.rank_tmp,
            ws.sorted_r,
            ws.tile_expert,
            ws.tile_offset,
            ws.tile_count,
            ws.num_tiles_dev,
            ws.group_mask,
            rt,
            E
        );

        const int n_valid_clamped = min(N, max(0, n_valid));
        if (n_valid_clamped > 0) {
            ensure_tc_smem_carveout();
            const dim3 grid_fc1(
                static_cast<unsigned>((n_valid_clamped + 63) / 64),
                static_cast<unsigned>(max_tiles)
            );
            fc1_tc_kernel<N, BM><<<grid_fc1, 128, 0, st>>>(
                ws.sorted_r,
                ws.tile_expert,
                ws.tile_offset,
                ws.tile_count,
                ws.num_tiles_dev,
                a,
                w1,
                sf,
                ws.inter_bf16,
                ws.group_mask,
                topk,
                s,
                1.0f / s
            );

            const dim3 grid_fc2(
                static_cast<unsigned>(K / 64),
                static_cast<unsigned>(max_tiles)
            );
            fc2_tc_kernel<N, BM><<<grid_fc2, 128, 0, st>>>(
                ws.sorted_r,
                ws.tile_expert,
                ws.tile_offset,
                ws.tile_count,
                ws.num_tiles_dev,
                ws.inter_bf16,
                ws.group_mask,
                W,
                S,
                rw,
                route_out_f32,
                static_cast<uint16_t*>(out_bf16),
                n_valid_clamped,
                write_per_route_bf16
            );

            if (write_per_route_bf16) {
                const int words = rt * (K / 2);
                zero_invalid_routes_bf16_kernel<ID><<<(words + 255) / 256, 256, 0, st>>>(
                    ids,
                    static_cast<uint32_t*>(out_bf16),
                    rt,
                    E
                );
            } else {
                const int m_tokens = rt / topk;
                const int words = m_tokens * (K / 2);
                finish_route_sums_tc_kernel<ID><<<(words + 255) / 256, 256, 0, st>>>(
                    ids,
                    route_out_f32,
                    static_cast<uint32_t*>(out_bf16),
                    m_tokens,
                    topk,
                    E
                );
            }
        } else {
            const int out_rows = write_per_route_bf16 ? rt : (rt / topk);
            const int words = out_rows * (K / 2);
            if (words > 0) {
                zero_u32_words_kernel<<<(words + 255) / 256, 256, 0, st>>>(
                    static_cast<uint32_t*>(out_bf16),
                    words
                );
            }
        }
        return int(cudaGetLastError());
    }

    static int moe_tc(
        const void* ids,
        int id64,
        const void* a,
        const void* w1,
        const void* sf,
        const void* W,
        const void* S,
        const void* rw,
        void* tc_meta_inter_ws,
        void* route_out_f32,
        void* out_bf16,
        int rt,
        int topk,
        int E,
        int n_valid,
        float s,
        int write_per_route_bf16,
        int bm_preference,
        cudaStream_t st
    ) {
        if (rt < 0 || topk <= 0 || (rt % topk) != 0 || E <= 0 || E > 512) return -1;
        if (rt == 0) return 0;
        if (tc_meta_inter_ws == nullptr || out_bf16 == nullptr) return -1;
        if (!write_per_route_bf16 && route_out_f32 == nullptr) return -1;

        const int m_tokens = rt / topk;
        const bool use_bm16 = (bm_preference == 16) || (bm_preference != 64 && m_tokens <= 256);
        if (id64) {
            if (use_bm16) {
                return launch_moe_tc_typed<int64_t, 16>(
                    static_cast<const int64_t*>(ids),
                    static_cast<const __nv_bfloat16*>(a),
                    static_cast<const uint8_t*>(w1),
                    static_cast<const uint8_t*>(sf),
                    static_cast<const uint8_t*>(W),
                    static_cast<const uint8_t*>(S),
                    static_cast<const float*>(rw),
                    tc_meta_inter_ws,
                    static_cast<float*>(route_out_f32),
                    out_bf16,
                    rt, topk, E, n_valid, s, write_per_route_bf16, st
                );
            }
            return launch_moe_tc_typed<int64_t, 64>(
                static_cast<const int64_t*>(ids),
                static_cast<const __nv_bfloat16*>(a),
                static_cast<const uint8_t*>(w1),
                static_cast<const uint8_t*>(sf),
                static_cast<const uint8_t*>(W),
                static_cast<const uint8_t*>(S),
                static_cast<const float*>(rw),
                tc_meta_inter_ws,
                static_cast<float*>(route_out_f32),
                out_bf16,
                rt, topk, E, n_valid, s, write_per_route_bf16, st
            );
        }
        if (use_bm16) {
            return launch_moe_tc_typed<int32_t, 16>(
                static_cast<const int32_t*>(ids),
                static_cast<const __nv_bfloat16*>(a),
                static_cast<const uint8_t*>(w1),
                static_cast<const uint8_t*>(sf),
                static_cast<const uint8_t*>(W),
                static_cast<const uint8_t*>(S),
                static_cast<const float*>(rw),
                tc_meta_inter_ws,
                static_cast<float*>(route_out_f32),
                out_bf16,
                rt, topk, E, n_valid, s, write_per_route_bf16, st
            );
        }
        return launch_moe_tc_typed<int32_t, 64>(
            static_cast<const int32_t*>(ids),
            static_cast<const __nv_bfloat16*>(a),
            static_cast<const uint8_t*>(w1),
            static_cast<const uint8_t*>(sf),
            static_cast<const uint8_t*>(W),
            static_cast<const uint8_t*>(S),
            static_cast<const float*>(rw),
            tc_meta_inter_ws,
            static_cast<float*>(route_out_f32),
            out_bf16,
            rt, topk, E, n_valid, s, write_per_route_bf16, st
        );
    }
};

#else  // !__CUDACC__ — Bit-exact C++17 host CTA/warp simulator of v3 `zero_skip.cu`

static float* g_host_f32_tap = nullptr;
static int g_host_kernel_launches = 0;
static int g_host_relu2_evals = 0;
static int g_host_tiled_experts = 0;
static int g_host_tc_tiles = 0;
static int64_t g_host_tc_skipped_half_groups = 0;
static int64_t g_host_tc_total_half_groups = 0;

static void host_warp_mma_m16n8k16_bf16_f32(
    float (&d0)[32],
    float (&d1)[32],
    float (&d2)[32],
    float (&d3)[32],
    const uint32_t (&a0)[32],
    const uint32_t (&a1)[32],
    const uint32_t (&a2)[32],
    const uint32_t (&a3)[32],
    const uint32_t (&b0)[32],
    const uint32_t (&b1)[32]
) {
    float mat_a[16][16];
    float mat_b[16][8];
    for (int lane = 0; lane < 32; ++lane) {
        const int g = lane >> 2;
        const int q = lane & 3;
        mat_a[g][2 * q + 0]     = bf16_u16_to_f32(static_cast<uint16_t>(a0[lane] & 0xFFFFu));
        mat_a[g][2 * q + 1]     = bf16_u16_to_f32(static_cast<uint16_t>(a0[lane] >> 16));
        mat_a[g + 8][2 * q + 0] = bf16_u16_to_f32(static_cast<uint16_t>(a1[lane] & 0xFFFFu));
        mat_a[g + 8][2 * q + 1] = bf16_u16_to_f32(static_cast<uint16_t>(a1[lane] >> 16));
        mat_a[g][2 * q + 8]     = bf16_u16_to_f32(static_cast<uint16_t>(a2[lane] & 0xFFFFu));
        mat_a[g][2 * q + 9]     = bf16_u16_to_f32(static_cast<uint16_t>(a2[lane] >> 16));
        mat_a[g + 8][2 * q + 8] = bf16_u16_to_f32(static_cast<uint16_t>(a3[lane] & 0xFFFFu));
        mat_a[g + 8][2 * q + 9] = bf16_u16_to_f32(static_cast<uint16_t>(a3[lane] >> 16));

        mat_b[2 * q + 0][g] = bf16_u16_to_f32(static_cast<uint16_t>(b0[lane] & 0xFFFFu));
        mat_b[2 * q + 1][g] = bf16_u16_to_f32(static_cast<uint16_t>(b0[lane] >> 16));
        mat_b[2 * q + 8][g] = bf16_u16_to_f32(static_cast<uint16_t>(b1[lane] & 0xFFFFu));
        mat_b[2 * q + 9][g] = bf16_u16_to_f32(static_cast<uint16_t>(b1[lane] >> 16));
    }

    for (int lane = 0; lane < 32; ++lane) {
        const int g = lane >> 2;
        const int q = lane & 3;
        const int c0 = 2 * q;
        const int c1 = c0 + 1;
        for (int qq = 0; qq < 4; ++qq) {
            for (int kk_base : {2 * qq, 2 * qq + 8}) {
                for (int dk = 0; dk < 2; ++dk) {
                    const int k = kk_base + dk;
                    d0[lane] = fadd_fmul_rn_f32(d0[lane], mat_a[g][k],     mat_b[k][c0]);
                    d1[lane] = fadd_fmul_rn_f32(d1[lane], mat_a[g][k],     mat_b[k][c1]);
                    d2[lane] = fadd_fmul_rn_f32(d2[lane], mat_a[g + 8][k], mat_b[k][c0]);
                    d3[lane] = fadd_fmul_rn_f32(d3[lane], mat_a[g + 8][k], mat_b[k][c1]);
                }
            }
        }
    }
}

static long long host_read_id(const void* ids, int id64, int idx) {
    if (id64) return static_cast<long long>(static_cast<const int64_t*>(ids)[idx]);
    return static_cast<long long>(static_cast<const int32_t*>(ids)[idx]);
}

static void host_group_slots(const void* ids, int id64, Slot* slots, int rt, int E) {
    ++g_host_kernel_launches;
    int cnt[512]{};
    int base[512]{};
    int rank[MAX_SLOTS]{};
    for (int i = 0; i < rt; ++i) {
        const long long v = host_read_id(ids, id64, i);
        if (v >= 0 && v < E) {
            rank[i] = cnt[v]++;
        }
    }
    int running = 0;
    for (int e = 0; e < 512; ++e) {
        base[e] = running;
        running += (cnt[e] + MR - 1) / MR;
    }
    const int used = running;
    for (int q = 0; q < rt; ++q) {
        if (q >= used) slots[q].n = 0;
    }
    for (int i = 0; i < rt; ++i) {
        const long long v = host_read_id(ids, id64, i);
        if (v < 0 || v >= E) continue;
        const int k = rank[i];
        const int q = k / MR;
        Slot* o = slots + base[v] + q;
        o->r[k % MR] = i;
        if (k % MR == 0) {
            o->id = static_cast<int>(v);
            o->n = std::min(MR, cnt[v] - q * MR);
        }
    }
}

static void host_finish_sums_slots(float* sum, uint32_t* out, int m_tokens, int topk) {
    ++g_host_kernel_launches;
    constexpr int kWordsPerRow = K / 2;
    for (int tok = 0; tok < m_tokens; ++tok) {
        for (int col2 = 0; col2 < kWordsPerRow; ++col2) {
            float sx = 0.0f;
            float sy = 0.0f;
            for (int j = 0; j < topk; ++j) {
                float* p = sum + (static_cast<size_t>(tok) * topk + j) * K + col2 * 2;
                sx += p[0];
                sy += p[1];
                p[0] = 0.0f;
                p[1] = 0.0f;
            }
            if (g_host_f32_tap != nullptr) {
                g_host_f32_tap[static_cast<size_t>(tok) * K + col2 * 2 + 0] = sx;
                g_host_f32_tap[static_cast<size_t>(tok) * K + col2 * 2 + 1] = sy;
            }
            out[static_cast<size_t>(tok) * kWordsPerRow + col2] = bf2(sx, sy);
        }
    }
}

template <int N, int P>
struct HostOps {
    static constexpr int G = N / 32;
    static constexpr int GP = G / P;
    static constexpr int NP = GP * 32;
    static constexpr int KT = N / 128;
    static constexpr int NT1 = N / 256;
    static constexpr int NW = 4;
    static constexpr int U = 8;
    static constexpr size_t WB = size_t(N) * COLB;
    static constexpr size_t SB = size_t(G) * K;
    static constexpr size_t W1B = size_t(NT1) * KT1 * 16384;
    static constexpr size_t S1B = size_t(NT1) * KT1 * 1024;

    static size_t bytes(int E, int scales) { return size_t(E) * (scales ? SB : WB); }

    static int build(const void* w2, const void* sfb, void* W, void* S, int E) {
        const uint32_t* src = static_cast<const uint32_t*>(w2);
        const uint8_t* sfb_u8 = static_cast<const uint8_t*>(sfb);
        uint8_t* dst = static_cast<uint8_t*>(W);
        uint8_t* dsc = static_cast<uint8_t*>(S);
        const int total_b = E * NT * KT;

        for (int b = 0; b < total_b; ++b) {
            const int kt = b % KT;
            const int nt = (b / KT) % NT;
            const size_t e = static_cast<size_t>(b / (KT * NT));
            const uint32_t* S_tile = src + (e * NT * KT + nt * KT + kt) * 4096;
            const uint8_t* F_tile = sfb_u8 + (e * NT * KT + nt * KT + kt) * 1024;
            uint8_t* D = dst + e * WB;
            uint8_t* Q = dsc + e * SB;

            for (int t = 0; t < 256; ++t) {
                const int l = t & 31;
                const int w = t >> 5;
                for (int g = w; g < 16; g += 8) {
                    uint32_t v[8];
                    for (int r = 0; r < 8; ++r) {
                        v[r] = S_tile[(g >> 2) << 10 | (l >> 2) << 7 | r << 4 | (g & 3) << 2 | (l & 3)];
                    }
                    for (int i = 0; i < 4; ++i) swp(v[i], v[i + 4], 16, 0xFFFFu);
                    for (int i = 0; i < 8; i += 4) {
                        swp(v[i], v[i + 2], 8, 0xFF00FFu);
                        swp(v[i + 1], v[i + 3], 8, 0xFF00FFu);
                    }
                    for (int i = 0; i < 8; i += 2) swp(v[i], v[i + 1], 4, 0x0F0F0F0Fu);
                    for (int c = 0; c < 8; ++c) {
                        std::memcpy(
                            D + size_t(kt * 128 + g * 8 + c) * COLB + nt * 128 + l * 4,
                            &v[c],
                            sizeof(uint32_t)
                        );
                    }
                }
                for (int k = 0; k < 4; ++k) {
                    Q[size_t(kt * 4 + k) * K + nt * 256 + t] =
                        F_tile[(t >> 5) * 128 + ((t >> 3) & 3) * 32 + (t & 7) * 4 + k];
                }
            }
        }
        return 0;
    }

    static int tile(const void* W, void* w2, int E) {
        const uint8_t* src = static_cast<const uint8_t*>(W);
        uint32_t* dst = static_cast<uint32_t*>(w2);
        const int total_b = E * NT * KT;
        g_host_tiled_experts = E;

        for (int b = 0; b < total_b; ++b) {
            const int kt = b % KT;
            const int nt = (b / KT) % NT;
            const size_t e = static_cast<size_t>(b / (KT * NT));
            uint32_t sm[4096]{};

            for (int t = 0; t < 256; ++t) {
                const int l = t & 31;
                const int w = t >> 5;
                const uint8_t* S_tile = src + e * WB + nt * 128 + l * 4;
                for (int g = w; g < 16; g += 8) {
                    uint32_t v[8];
                    for (int c = 0; c < 8; ++c) {
                        v[c] = ld_stream_u32(S_tile + size_t(kt * 128 + g * 8 + c) * COLB);
                    }
                    for (int i = 0; i < 4; ++i) swp(v[i], v[i + 4], 16, 0xFFFFu);
                    for (int i = 0; i < 8; i += 4) {
                        swp(v[i], v[i + 2], 8, 0xFF00FFu);
                        swp(v[i + 1], v[i + 3], 8, 0xFF00FFu);
                    }
                    for (int i = 0; i < 8; i += 2) swp(v[i], v[i + 1], 4, 0x0F0F0F0Fu);
                    for (int r = 0; r < 8; ++r) {
                        sm[(g >> 2) << 10 | (l >> 2) << 7 | r << 4 | (g & 3) << 2 | (l & 3)] = v[r];
                    }
                }
            }
            std::memcpy(dst + (e * NT * KT + nt * KT + kt) * 4096, sm, sizeof(sm));
        }
        return 0;
    }

    static int tile_active(
        const void* W, void* w2, const void* ids, int id64, int rt,
        void* mask_scratch, int E
    ) {
        if (E <= 0 || E > 512 || rt < 0 || mask_scratch == nullptr) return -1;
        g_host_tiled_experts = 0;
        if (rt == 0) return 0;

        uint8_t* active_mask = static_cast<uint8_t*>(mask_scratch);
        std::memset(active_mask, 0, static_cast<size_t>(E));
        for (int i = 0; i < rt; ++i) {
            const long long v = host_read_id(ids, id64, i);
            if (v >= 0 && v < E) {
                active_mask[v] = 1u;
            }
        }
        int active_cnt = 0;
        for (int e = 0; e < E; ++e) {
            if (active_mask[e] != 0u) ++active_cnt;
        }
        g_host_tiled_experts = active_cnt;

        const uint8_t* src = static_cast<const uint8_t*>(W);
        uint32_t* dst = static_cast<uint32_t*>(w2);
        const int total_b = E * NT * KT;

        for (int b = 0; b < total_b; ++b) {
            const size_t e = static_cast<size_t>(b / (KT * NT));
            if (active_mask[e] == 0u) continue;
            const int kt = b % KT;
            const int nt = (b / KT) % NT;
            uint32_t sm[4096]{};

            for (int t = 0; t < 256; ++t) {
                const int l = t & 31;
                const int w = t >> 5;
                const uint8_t* S_tile = src + e * WB + nt * 128 + l * 4;
                for (int g = w; g < 16; g += 8) {
                    uint32_t v[8];
                    for (int c = 0; c < 8; ++c) {
                        v[c] = ld_stream_u32(S_tile + size_t(kt * 128 + g * 8 + c) * COLB);
                    }
                    for (int i = 0; i < 4; ++i) swp(v[i], v[i + 4], 16, 0xFFFFu);
                    for (int i = 0; i < 8; i += 4) {
                        swp(v[i], v[i + 2], 8, 0xFF00FFu);
                        swp(v[i + 1], v[i + 3], 8, 0xFF00FFu);
                    }
                    for (int i = 0; i < 8; i += 2) swp(v[i], v[i + 1], 4, 0x0F0F0F0Fu);
                    for (int r = 0; r < 8; ++r) {
                        sm[(g >> 2) << 10 | (l >> 2) << 7 | r << 4 | (g & 3) << 2 | (l & 3)] = v[r];
                    }
                }
            }
            std::memcpy(dst + (e * NT * KT + nt * KT + kt) * 4096, sm, sizeof(sm));
        }
        return 0;
    }

    static void exec_first_shared_cta(
        const Slot& q, const uint16_t* a_bf16, const uint8_t* w1, const uint8_t* sf,
        float* inter, int topk, int nt, bool fuse_relu2, float s, float is
    ) {
        if (q.n <= 0) return;
        float sx[MR][K]{};
        for (int m = 0; m < q.n; ++m) {
            const uint16_t* ar = a_bf16 + static_cast<size_t>(q.r[m] / topk) * K;
            for (int col = 0; col < K; ++col) {
                sx[m][col] = u32_as_f32(static_cast<uint32_t>(ar[col]) << 16);
            }
        }

        const uint8_t* W = w1 + static_cast<size_t>(q.id) * W1B;
        const uint8_t* F = sf + static_cast<size_t>(q.id) * S1B;
        float cg_acc[256][MR][4]{};

        for (int t = 0; t < 256; ++t) {
            const int n8c = t >> 5;
            const int r8 = (t >> 2) & 7;
            const int cg = t & 3;
            for (int k0 = 0; k0 < KT1; k0 += 2) {
                uint32_t sv[2][4];
                uint4 ww[2][4];
                for (int u = 0; u < 2; ++u) {
                    const int T = nt * KT1 + k0 + u;
                    const uint8_t* f = F + static_cast<size_t>(T) * 1024 + n8c * 128 + r8 * 4;
                    for (int v = 0; v < 4; ++v) {
                        sv[u][v] = ld_stream_u32(f + v * 32);
                        ww[u][v] = ld_stream_u4(
                            reinterpret_cast<const uint8_t*>(W + static_cast<size_t>(T) * 16384) +
                            static_cast<size_t>(v << 8 | n8c << 5 | r8 << 2 | cg) * sizeof(uint4)
                        );
                    }
                }
                for (int u = 0; u < 2; ++u) {
                    for (int k = 0; k < 4; ++k) {
                        const uint32_t w_words[4] = {ww[u][k].x, ww[u][k].y, ww[u][k].z, ww[u][k].w};
                        for (int v = 0; v < 4; ++v) {
                            float b[8];
                            dec4(w_words[v] & 0xFFFFu, b[0], b[1], b[2], b[3]);
                            dec4(w_words[v] >> 16,     b[4], b[5], b[6], b[7]);
                            const float sc_val = u32_as_f32(((sv[u][v] >> (8 * k)) & 0xFFu) << 23);
                            const int x_base = (k0 + u) * 128 + k * 32 + cg * 8;
                            for (int m = 0; m < q.n; ++m) {
                                const float* xp = &sx[m][x_base];
                                cg_acc[t][m][v] += sc_val * (
                                    b[0] * xp[0] + b[1] * xp[1] + b[2] * xp[2] + b[3] * xp[3] +
                                    b[4] * xp[4] + b[5] * xp[5] + b[6] * xp[6] + b[7] * xp[7]
                                );
                            }
                        }
                    }
                }
            }
        }

        // Exact 4-lane butterfly reduction (`y += xor 1; y += xor 2` -> `(cg0 + cg1) + (cg2 + cg3)`):
        for (int base_t = 0; base_t < 256; base_t += 4) {
            const int n8c = base_t >> 5;
            const int r8 = (base_t >> 2) & 7;
            for (int m = 0; m < q.n; ++m) {
                for (int v = 0; v < 4; ++v) {
                    const float y01 = cg_acc[base_t + 0][m][v] + cg_acc[base_t + 1][m][v];
                    const float y23 = cg_acc[base_t + 2][m][v] + cg_acc[base_t + 3][m][v];
                    const float y = y01 + y23;
                    float out_val = y;
                    if (fuse_relu2) {
                        ++g_host_relu2_evals;
                        out_val = relu2(y, s, is);
                    }
                    inter[static_cast<size_t>(q.r[m]) * N + nt * 256 + n8c * 32 + v * 8 + r8] = out_val;
                }
            }
        }
    }

    static int run_impl(
        const void* inter, const void* W, const void* S, const void* ids, int id64,
        const void* rw, void* sum, void* out, int rt, int topk, int E, int n_valid,
        float s, bool preact
    ) {
        if (n_valid > 0) {
            ++g_host_kernel_launches;
            const float* inter_f = static_cast<const float*>(inter);
            const uint8_t* W_u8 = static_cast<const uint8_t*>(W);
            const uint8_t* Z_u8 = static_cast<const uint8_t*>(S);
            const float* rw_f = static_cast<const float*>(rw);
            float* sum_f = static_cast<float*>(sum);
            const float is = 1.0f / s;
            const int B = rt * NT_PAIRS * P;

            for (int b = 0; b < B; ++b) {
                const int part = b % P;
                const int tile_pair = (b / P) % NT_PAIRS;
                const int r = b / (P * NT_PAIRS);
                const int c0 = part * NP;
                const int gp_valid = std::min(GP, std::max(0, (n_valid - c0) >> 5));
                if (gp_valid <= 0) continue;
                const long long id = host_read_id(ids, id64, r);
                if (id < 0 || id >= E) continue;

                float act[NP]{};
                uint32_t mask[GP]{};
                bool any_part = false;
                for (int g = 0; g < gp_valid; ++g) {
                    uint32_t m_bits = 0u;
                    for (int l = 0; l < 32; ++l) {
                        const float raw = inter_f[static_cast<size_t>(r) * N + c0 + g * 32 + l];
                        float x = raw;
                        if (!preact) {
                            ++g_host_relu2_evals;
                            x = relu2(raw, s, is);
                        }
                        act[g * 32 + l] = x;
                        if (x != 0.0f) m_bits |= (1u << l);
                    }
                    mask[g] = m_bits;
                    any_part = any_part || (m_bits != 0u);
                }
                if (!any_part) continue;

                uint16_t list_w[NW][NP / 4]{};
                int T_w[NW]{};
                for (int w = 0; w < NW; ++w) {
                    int dst = 0;
                    for (int g = 0; g < gp_valid; ++g) {
                        const uint32_t mw = (mask[g] >> (8 * w)) & 0xFFu;
                        for (int bit = 0; bit < 8; ++bit) {
                            if ((mw >> bit) & 1u) {
                                list_w[w][dst++] = static_cast<uint16_t>(g * 32 + w * 8 + bit);
                            }
                        }
                    }
                    T_w[w] = dst;
                }

                const uint8_t* X = W_u8 + static_cast<size_t>(id) * WB;
                const uint8_t* Y = Z_u8 + static_cast<size_t>(id) * SB;
                float red[NW][TR_PAIR]{};

                for (int w = 0; w < NW; ++w) {
                    for (int l = 0; l < 32; ++l) {
                        const uint8_t* C =
                            X + static_cast<size_t>(c0) * COLB + tile_pair * (TR_PAIR / 2) + l * 8;
                        float acc[16]{};
                        for (int i0 = 0; i0 < T_w[w]; i0 += U) {
                            for (int u = 0; u < U; ++u) {
                                if (i0 + u < T_w[w]) {
                                    const int col = static_cast<int>(list_w[w][i0 + u]);
                                    const uint2 v = ld_stream_u2(C + static_cast<size_t>(col) * COLB);
                                    const int g = col >> 5;
                                    const uint4 s4 = ld_stream_u4(
                                        Y + static_cast<size_t>(c0 / 32 + g) * K +
                                        tile_pair * TR_PAIR + l * 16
                                    );
                                    float a0[8], a1[8];
                                    dec4(v.x & 0xFFFFu, a0[0], a0[1], a0[2], a0[3]);
                                    dec4(v.x >> 16,     a0[4], a0[5], a0[6], a0[7]);
                                    dec4(v.y & 0xFFFFu, a1[0], a1[1], a1[2], a1[3]);
                                    dec4(v.y >> 16,     a1[4], a1[5], a1[6], a1[7]);
                                    const float x = act[col];
                                    for (int j = 0; j < 4; ++j) {
                                        acc[j]      += a0[j]     * (x * u32_as_f32(((s4.x >> (8 * j)) & 0xFFu) << 23));
                                        acc[4 + j]  += a0[4 + j] * (x * u32_as_f32(((s4.y >> (8 * j)) & 0xFFu) << 23));
                                        acc[8 + j]  += a1[j]     * (x * u32_as_f32(((s4.z >> (8 * j)) & 0xFFu) << 23));
                                        acc[12 + j] += a1[4 + j] * (x * u32_as_f32(((s4.w >> (8 * j)) & 0xFFu) << 23));
                                    }
                                }
                            }
                        }
                        for (int j = 0; j < 16; ++j) red[w][swiz512(l, j)] = acc[j];
                    }
                }

                const float r_weight = rw_f[r];
                for (int i = 0; i < TR_PAIR; ++i) {
                    const int si = swiz512_idx(i);
                    float p = 0.0f;
                    for (int k = 0; k < NW; ++k) p += red[k][si];
                    sum_f[static_cast<size_t>(r) * K + tile_pair * TR_PAIR + i] += p * r_weight;
                }
            }
        }
        host_finish_sums_slots(static_cast<float*>(sum), static_cast<uint32_t*>(out), rt / topk, topk);
        return 0;
    }

    static int fc1_impl(
        const void* ids, int id64, void* slots, const void* a, const void* w1,
        const void* sf, void* inter, int rt, int topk, int E, int n_valid,
        bool fuse_relu2, float s
    ) {
        if (rt > MAX_SLOTS || E > 512) return -1;
        g_host_kernel_launches = 0;
        g_host_relu2_evals = 0;
        Slot* slot_arr = static_cast<Slot*>(slots);
        host_group_slots(ids, id64, slot_arr, rt, E);
        if (n_valid > 0) {
            ++g_host_kernel_launches;
            const float is = fuse_relu2 ? (1.0f / s) : 0.0f;
            for (int b = 0; b < rt * NT1; ++b) {
                const int nt = b % NT1;
                if (nt * 256 >= n_valid) continue;
                const Slot q = slot_arr[b / NT1];
                if (!q.n) continue;
                exec_first_shared_cta(
                    q, static_cast<const uint16_t*>(a), static_cast<const uint8_t*>(w1),
                    static_cast<const uint8_t*>(sf), static_cast<float*>(inter),
                    topk, nt, fuse_relu2, s, is
                );
            }
        }
        return 0;
    }

    static int m1(
        const void* ids, int id64, const void* a, const void* w1, const void* sf,
        void* inter, const void* W, const void* S, const void* rw, void* sum, void* out,
        int rt, int topk, int E, int n_valid, float s
    ) {
        if (rt > 512 || E > 512 || rt != topk) return -1;
        g_host_kernel_launches = 0;
        g_host_relu2_evals = 0;
        if (n_valid > 0) {
            // Skips `group_slots<<<1, 256>>>` completely and fuses `relu2` once inside `fc1_m1_direct`!
            ++g_host_kernel_launches;
            const float is = 1.0f / s;
            for (int b = 0; b < rt * NT1; ++b) {
                const int nt = b % NT1;
                if (nt * 256 >= n_valid) continue;
                const int r = b / NT1;
                const long long eid = host_read_id(ids, id64, r);
                if (eid < 0 || eid >= E) continue;
                Slot q{};
                q.id = static_cast<int>(eid);
                q.n = 1;
                q.r[0] = r;
                exec_first_shared_cta(
                    q, static_cast<const uint16_t*>(a), static_cast<const uint8_t*>(w1),
                    static_cast<const uint8_t*>(sf), static_cast<float*>(inter),
                    topk, nt, true, s, is
                );
            }
        }
        return run_impl(inter, W, S, ids, id64, rw, sum, out, rt, topk, E, n_valid, s, true);
    }

    static int fc2_impl(
        const void* slots, const void* inter, const void* W, const void* S,
        const void* rw, void* sum, void* out, int rt, int topk, int n_valid,
        float s, bool preact
    ) {
        if (n_valid > 0) {
            ++g_host_kernel_launches;
            const Slot* slot_arr = static_cast<const Slot*>(slots);
            const float* inter_f = static_cast<const float*>(inter);
            const uint8_t* W_u8 = static_cast<const uint8_t*>(W);
            const uint8_t* Z_u8 = static_cast<const uint8_t*>(S);
            const float* rw_f = static_cast<const float*>(rw);
            float* sum_f = static_cast<float*>(sum);
            const float is = 1.0f / s;
            const int B = rt * NT_PAIRS * P;

            for (int b = 0; b < B; ++b) {
                const int part = b % P;
                const int tile_pair = (b / P) % NT_PAIRS;
                const int c0 = part * NP;
                const int gp_valid = std::min(GP, std::max(0, (n_valid - c0) >> 5));
                if (gp_valid <= 0) continue;
                const Slot q = slot_arr[b / (P * NT_PAIRS)];
                if (!q.n) continue;

                float act[MR][NP]{};
                uint32_t mask[GP]{};
                bool any_part = false;
                for (int g = 0; g < gp_valid; ++g) {
                    uint32_t m_bits = 0u;
                    for (int l = 0; l < 32; ++l) {
                        bool any_m = false;
                        for (int m = 0; m < q.n; ++m) {
                            const float raw =
                                inter_f[static_cast<size_t>(q.r[m]) * N + c0 + g * 32 + l];
                            float x = raw;
                            if (!preact) {
                                ++g_host_relu2_evals;
                                x = relu2(raw, s, is);
                            }
                            act[m][g * 32 + l] = x;
                            any_m = any_m || (x != 0.0f);
                        }
                        if (any_m) m_bits |= (1u << l);
                    }
                    mask[g] = m_bits;
                    any_part = any_part || (m_bits != 0u);
                }
                if (!any_part) continue;

                uint16_t list_w[NW][NP / 4]{};
                int T_w[NW]{};
                for (int w = 0; w < NW; ++w) {
                    int dst = 0;
                    for (int g = 0; g < gp_valid; ++g) {
                        const uint32_t mw = (mask[g] >> (8 * w)) & 0xFFu;
                        for (int bit = 0; bit < 8; ++bit) {
                            if ((mw >> bit) & 1u) {
                                list_w[w][dst++] = static_cast<uint16_t>(g * 32 + w * 8 + bit);
                            }
                        }
                    }
                    T_w[w] = dst;
                }

                const uint8_t* X = W_u8 + static_cast<size_t>(q.id) * WB;
                const uint8_t* Y = Z_u8 + static_cast<size_t>(q.id) * SB;
                float red[NW][MR][TR_PAIR]{};

                for (int w = 0; w < NW; ++w) {
                    for (int l = 0; l < 32; ++l) {
                        const uint8_t* C =
                            X + static_cast<size_t>(c0) * COLB + tile_pair * (TR_PAIR / 2) + l * 8;
                        float acc[MR][16]{};
                        for (int i0 = 0; i0 < T_w[w]; i0 += U) {
                            for (int u = 0; u < U; ++u) {
                                if (i0 + u < T_w[w]) {
                                    const int col = static_cast<int>(list_w[w][i0 + u]);
                                    const uint2 v = ld_stream_u2(C + static_cast<size_t>(col) * COLB);
                                    const int g = col >> 5;
                                    const uint4 s4 = ld_stream_u4(
                                        Y + static_cast<size_t>(c0 / 32 + g) * K +
                                        tile_pair * TR_PAIR + l * 16
                                    );
                                    float a0[8], a1[8];
                                    dec4(v.x & 0xFFFFu, a0[0], a0[1], a0[2], a0[3]);
                                    dec4(v.x >> 16,     a0[4], a0[5], a0[6], a0[7]);
                                    dec4(v.y & 0xFFFFu, a1[0], a1[1], a1[2], a1[3]);
                                    dec4(v.y >> 16,     a1[4], a1[5], a1[6], a1[7]);
                                    for (int m = 0; m < q.n; ++m) {
                                        const float x = act[m][col];
                                        if (x != 0.0f) {
                                            for (int j = 0; j < 4; ++j) {
                                                acc[m][j]      += a0[j]     * (x * u32_as_f32(((s4.x >> (8 * j)) & 0xFFu) << 23));
                                                acc[m][4 + j]  += a0[4 + j] * (x * u32_as_f32(((s4.y >> (8 * j)) & 0xFFu) << 23));
                                                acc[m][8 + j]  += a1[j]     * (x * u32_as_f32(((s4.z >> (8 * j)) & 0xFFu) << 23));
                                                acc[m][12 + j] += a1[4 + j] * (x * u32_as_f32(((s4.w >> (8 * j)) & 0xFFu) << 23));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        for (int m = 0; m < q.n; ++m) {
                            for (int j = 0; j < 16; ++j) red[w][m][swiz512(l, j)] = acc[m][j];
                        }
                    }
                }

                for (int m = 0; m < q.n; ++m) {
                    const int r = q.r[m];
                    const float r_weight = rw_f[r];
                    for (int i = 0; i < TR_PAIR; ++i) {
                        const int si = swiz512_idx(i);
                        float p = 0.0f;
                        for (int k = 0; k < NW; ++k) p += red[k][m][si];
                        sum_f[static_cast<size_t>(r) * K + tile_pair * TR_PAIR + i] += p * r_weight;
                    }
                }
            }
        }
        host_finish_sums_slots(static_cast<float*>(sum), static_cast<uint32_t*>(out), rt / topk, topk);
        return 0;
    }

    template <int BM>
    static int moe_tc_impl(
        const void* ids,
        int id64,
        const uint16_t* a_u16,
        const uint8_t* w1_u8,
        const uint8_t* sf_u8,
        const uint8_t* W_u8,
        const uint8_t* S_u8,
        const float* rw_f,
        void* tc_meta_inter_ws,
        float* route_out_f32,
        void* out_bf16,
        int rt,
        int topk,
        int E,
        int n_valid,
        float s,
        int write_per_route_bf16
    ) {
        constexpr int kMTiles = BM / 8;
        constexpr int kSmemStrideU32 = 12;
        constexpr int kSmemStrideU16 = kSmemStrideU32 * 2;
        const ZsTcWorkspaceLayout ws = zs_slice_tc_workspace(tc_meta_inter_ws, rt, N);

        g_host_kernel_launches = 0;
        g_host_relu2_evals = 0;
        g_host_tc_tiles = 0;
        g_host_tc_skipped_half_groups = 0;
        g_host_tc_total_half_groups = 0;

        // 1. Exact host mirror of `group_tiles_tc_kernel`:
        ++g_host_kernel_launches;
        int cnt[512]{};
        int tile_base[512]{};
        int row_base[512]{};
        for (int i = 0; i < rt; ++i) {
            const long long v = host_read_id(ids, id64, i);
            if (v >= 0 && v < E) {
                ws.rank_tmp[i] = cnt[v]++;
            }
        }
        int run_t = 0;
        int run_r = 0;
        for (int e = 0; e < 512; ++e) {
            tile_base[e] = run_t;
            row_base[e] = run_r;
            run_t += (cnt[e] + BM - 1) / BM;
            run_r += cnt[e];
        }
        const int total_tiles = run_t;
        *ws.num_tiles_dev = total_tiles;
        g_host_tc_tiles = total_tiles;
        std::memset(ws.group_mask, 0, static_cast<size_t>(total_tiles) * G);
        for (int e = 0; e < E; ++e) {
            const int c = cnt[e];
            const int nt = (c + BM - 1) / BM;
            for (int q = 0; q < nt; ++q) {
                ws.tile_expert[tile_base[e] + q] = e;
                ws.tile_offset[tile_base[e] + q] = row_base[e] + q * BM;
                ws.tile_count[tile_base[e] + q] = std::min(BM, c - q * BM);
            }
        }
        for (int i = 0; i < rt; ++i) {
            const long long v = host_read_id(ids, id64, i);
            if (v >= 0 && v < E) {
                ws.sorted_r[row_base[v] + ws.rank_tmp[i]] = i;
            }
        }

        const int n_valid_clamped = std::min(N, std::max(0, n_valid));
        if (n_valid_clamped <= 0) {
            const int out_rows = write_per_route_bf16 ? rt : (rt / topk);
            std::memset(out_bf16, 0, static_cast<size_t>(out_rows) * K * sizeof(uint16_t));
            if (g_host_f32_tap != nullptr) {
                std::memset(g_host_f32_tap, 0, static_cast<size_t>(out_rows) * K * sizeof(float));
            }
            return 0;
        }

        // 2. Exact host mirror of `fc1_tc_kernel<N, BM>`:
        ++g_host_kernel_launches;
        const float is = 1.0f / s;
        const int n_bx = (n_valid_clamped + 63) / 64;
        for (int tile_id = 0; tile_id < total_tiles; ++tile_id) {
            const int valid_m = ws.tile_count[tile_id];
            if (valid_m <= 0) continue;
            const int eid = ws.tile_expert[tile_id];
            const int t_off = ws.tile_offset[tile_id];
            int s_r[BM];
            for (int m = 0; m < BM; ++m) {
                s_r[m] = (m < valid_m) ? ws.sorted_r[t_off + m] : -1;
            }

            const uint8_t* W1_e = w1_u8 + static_cast<size_t>(eid) * W1B;
            const uint8_t* F1_e = sf_u8 + static_cast<size_t>(eid) * S1B;

            for (int bx = 0; bx < n_bx; ++bx) {
                const int nt = bx >> 2;
                const int cta_sub = bx & 3;
                float acc[4][kMTiles][4][32]{};
                alignas(16) uint4 s_x[BM][16]{};

                for (int kt = 0; kt < KT1; ++kt) {
                    for (int r = 0; r < BM; ++r) {
                        for (int c = 0; c < 16; ++c) {
                            uint4 v4{};
                            if (s_r[r] >= 0) {
                                std::memcpy(
                                    &v4,
                                    a_u16 + static_cast<size_t>(s_r[r] / topk) * K + kt * 128 + c * 8,
                                    sizeof(uint4)
                                );
                            }
                            s_x[r][tc_swiz_u4(r, c)] = v4;
                        }
                    }

                    const int T = nt * KT1 + kt;
                    const uint4* w_tile = reinterpret_cast<const uint4*>(
                        W1_e + static_cast<size_t>(T) * 16384u
                    );

                    for (int warp = 0; warp < 4; ++warp) {
                        const int n8c = cta_sub * 2 + (warp >> 1);
                        const int half16 = warp & 1;

                        for (int k = 0; k < 4; ++k) {
                            uint32_t al0[32], al1[32], al2[32], al3[32];
                            uint32_t ah0[32], ah1[32], ah2[32], ah3[32];
                            for (int lane = 0; lane < 32; ++lane) {
                                const int g = lane >> 2;
                                const int q = lane & 3;
                                const uint8_t* f =
                                    F1_e + static_cast<size_t>(T) * 1024u + n8c * 128 + g * 4;
                                const uint32_t sv_lo = ld_stream_u32(f + (2 * half16 + 0) * 32);
                                const uint32_t sv_hi = ld_stream_u32(f + (2 * half16 + 1) * 32);
                                const uint4* w4_ptr =
                                    w_tile + ((k << 8) | (n8c << 5) | (g << 2) | q);
                                const uint2 w_pair = ld_stream_u2(
                                    reinterpret_cast<const uint2*>(w4_ptr) + half16
                                );
                                const uint32_t sc_lo = (sv_lo >> (8 * k)) & 0xFFu;
                                const uint32_t sc_hi = (sv_hi >> (8 * k)) & 0xFFu;
                                dec4_scaled_bf16x2(w_pair.x & 0xFFFFu, sc_lo, al0[lane], al1[lane]);
                                dec4_scaled_bf16x2(w_pair.x >> 16,     sc_lo, al2[lane], al3[lane]);
                                dec4_scaled_bf16x2(w_pair.y & 0xFFFFu, sc_hi, ah0[lane], ah1[lane]);
                                dec4_scaled_bf16x2(w_pair.y >> 16,     sc_hi, ah2[lane], ah3[lane]);
                            }

                            for (int mt = 0; mt < kMTiles; ++mt) {
                                uint32_t bx0[32], bx1[32], bx2[32], bx3[32];
                                for (int lane = 0; lane < 32; ++lane) {
                                    const int g = lane >> 2;
                                    const int q = lane & 3;
                                    const int r_m = mt * 8 + g;
                                    const uint4 bx_v = s_x[r_m][tc_swiz_u4(r_m, k * 4 + q)];
                                    bx0[lane] = bx_v.x;
                                    bx1[lane] = bx_v.y;
                                    bx2[lane] = bx_v.z;
                                    bx3[lane] = bx_v.w;
                                }
                                host_warp_mma_m16n8k16_bf16_f32(
                                    acc[warp][mt][0], acc[warp][mt][1],
                                    acc[warp][mt][2], acc[warp][mt][3],
                                    al0, ah0, al1, ah1, bx0, bx1
                                );
                                host_warp_mma_m16n8k16_bf16_f32(
                                    acc[warp][mt][0], acc[warp][mt][1],
                                    acc[warp][mt][2], acc[warp][mt][3],
                                    al2, ah2, al3, ah3, bx2, bx3
                                );
                            }
                        }
                    }
                }

                uint8_t s_nz[4]{};
                for (int warp = 0; warp < 4; ++warp) {
                    const int n8c = cta_sub * 2 + (warp >> 1);
                    const int half16 = warp & 1;
                    bool warp_any = false;
                    for (int lane = 0; lane < 32; ++lane) {
                        const int g = lane >> 2;
                        const int q = lane & 3;
                        const int col_lo = nt * 256 + n8c * 32 + half16 * 16 + g;
                        const int col_hi = col_lo + 8;
                        for (int mt = 0; mt < kMTiles; ++mt) {
                            const int tok0 = mt * 8 + 2 * q + 0;
                            const int tok1 = tok0 + 1;
                            if (tok0 < valid_m) {
                                const int rs0 = s_r[tok0];
                                ++g_host_relu2_evals;
                                ++g_host_relu2_evals;
                                const uint16_t y_lo0 = relu2_bf16_u16(acc[warp][mt][0][lane], s, is);
                                const uint16_t y_hi0 = relu2_bf16_u16(acc[warp][mt][2][lane], s, is);
                                ws.inter_bf16[static_cast<size_t>(rs0) * N + col_lo] = y_lo0;
                                ws.inter_bf16[static_cast<size_t>(rs0) * N + col_hi] = y_hi0;
                                warp_any = warp_any || (y_lo0 != 0u) || (y_hi0 != 0u);
                            }
                            if (tok1 < valid_m) {
                                const int rs1 = s_r[tok1];
                                ++g_host_relu2_evals;
                                ++g_host_relu2_evals;
                                const uint16_t y_lo1 = relu2_bf16_u16(acc[warp][mt][1][lane], s, is);
                                const uint16_t y_hi1 = relu2_bf16_u16(acc[warp][mt][3][lane], s, is);
                                ws.inter_bf16[static_cast<size_t>(rs1) * N + col_lo] = y_lo1;
                                ws.inter_bf16[static_cast<size_t>(rs1) * N + col_hi] = y_hi1;
                                warp_any = warp_any || (y_lo1 != 0u) || (y_hi1 != 0u);
                            }
                        }
                    }
                    s_nz[warp] = warp_any ? static_cast<uint8_t>(1u << half16) : 0u;
                }
                ws.group_mask[static_cast<size_t>(tile_id) * G + bx * 2 + 0] =
                    static_cast<uint8_t>(s_nz[0] | s_nz[1]);
                ws.group_mask[static_cast<size_t>(tile_id) * G + bx * 2 + 1] =
                    static_cast<uint8_t>(s_nz[2] | s_nz[3]);
            }
        }

        // 3. Exact host mirror of `fc2_tc_kernel<N, BM>`:
        ++g_host_kernel_launches;
        const int gp_valid = std::min(G, std::max(0, n_valid_clamped >> 5));
        for (int tile_id = 0; tile_id < total_tiles; ++tile_id) {
            const int valid_m = ws.tile_count[tile_id];
            if (valid_m <= 0) continue;
            const int eid = ws.tile_expert[tile_id];
            const int t_off = ws.tile_offset[tile_id];
            int s_r[BM];
            for (int m = 0; m < BM; ++m) {
                s_r[m] = (m < valid_m) ? ws.sorted_r[t_off + m] : -1;
            }
            for (int grp = 0; grp < gp_valid; ++grp) {
                const uint8_t gm = ws.group_mask[static_cast<size_t>(tile_id) * G + grp];
                g_host_tc_total_half_groups += 2;
                if ((gm & 1u) == 0u) ++g_host_tc_skipped_half_groups;
                if ((gm & 2u) == 0u) ++g_host_tc_skipped_half_groups;
            }

            const uint8_t* W_e = W_u8 + static_cast<size_t>(eid) * WB;
            const uint8_t* S_e = S_u8 + static_cast<size_t>(eid) * SB;

            for (int h_bx = 0; h_bx < (K / 64); ++h_bx) {
                const int h0 = h_bx * 64;
                float acc[4][kMTiles][4][32]{};
                alignas(16) uint8_t s_scale[64]{};
                alignas(16) uint32_t s_w[64][kSmemStrideU32]{};
                alignas(16) uint32_t s_act[BM][kSmemStrideU32]{};
                uint16_t* sw16 = reinterpret_cast<uint16_t*>(&s_w[0][0]);

                for (int grp = 0; grp < gp_valid; ++grp) {
                    const uint8_t gm = ws.group_mask[static_cast<size_t>(tile_id) * G + grp];
                    if (gm == 0u) continue;
                    std::memcpy(s_scale, S_e + static_cast<size_t>(grp) * K + h0, 64);

                    for (int half16 = 0; half16 < 2; ++half16) {
                        if (((gm >> half16) & 1u) == 0u) continue;
                        const int c0 = grp * 32 + half16 * 16;

                        for (int tid = 0; tid < 128; ++tid) {
                            const int col_l = tid >> 3;
                            const int seg = tid & 7;
                            const uint32_t w8 = ld_stream_u32(
                                W_e + static_cast<size_t>(c0 + col_l) * COLB +
                                static_cast<size_t>(h0 >> 1) + static_cast<size_t>(seg) * 4u
                            );
                            uint2 sc8{};
                            std::memcpy(&sc8, s_scale + seg * 8, sizeof(uint2));
                            uint32_t u01, u23, u45, u67;
                            dec4_unscaled_bf16x2(w8 & 0xFFFFu, u01, u23);
                            dec4_unscaled_bf16x2(w8 >> 16,     u45, u67);
                            const uint32_t b01 = mul_bf16x2_ue8m0_pair(u01, sc8.x & 0xFFu, (sc8.x >> 8) & 0xFFu);
                            const uint32_t b23 = mul_bf16x2_ue8m0_pair(u23, (sc8.x >> 16) & 0xFFu, (sc8.x >> 24) & 0xFFu);
                            const uint32_t b45 = mul_bf16x2_ue8m0_pair(u45, sc8.y & 0xFFu, (sc8.y >> 8) & 0xFFu);
                            const uint32_t b67 = mul_bf16x2_ue8m0_pair(u67, (sc8.y >> 16) & 0xFFu, (sc8.y >> 24) & 0xFFu);
                            const int dh0 = seg * 8;
                            sw16[(dh0 + 0) * kSmemStrideU16 + col_l] = static_cast<uint16_t>(b01 & 0xFFFFu);
                            sw16[(dh0 + 1) * kSmemStrideU16 + col_l] = static_cast<uint16_t>(b01 >> 16);
                            sw16[(dh0 + 2) * kSmemStrideU16 + col_l] = static_cast<uint16_t>(b23 & 0xFFFFu);
                            sw16[(dh0 + 3) * kSmemStrideU16 + col_l] = static_cast<uint16_t>(b23 >> 16);
                            sw16[(dh0 + 4) * kSmemStrideU16 + col_l] = static_cast<uint16_t>(b45 & 0xFFFFu);
                            sw16[(dh0 + 5) * kSmemStrideU16 + col_l] = static_cast<uint16_t>(b45 >> 16);
                            sw16[(dh0 + 6) * kSmemStrideU16 + col_l] = static_cast<uint16_t>(b67 & 0xFFFFu);
                            sw16[(dh0 + 7) * kSmemStrideU16 + col_l] = static_cast<uint16_t>(b67 >> 16);
                        }

                        for (int r = 0; r < BM; ++r) {
                            for (int h8 = 0; h8 < 2; ++h8) {
                                uint4 a4{};
                                if (s_r[r] >= 0) {
                                    std::memcpy(
                                        &a4,
                                        ws.inter_bf16 + static_cast<size_t>(s_r[r]) * N + c0 + h8 * 8,
                                        sizeof(uint4)
                                    );
                                }
                                s_act[r][h8 * 4 + 0] = a4.x;
                                s_act[r][h8 * 4 + 1] = a4.y;
                                s_act[r][h8 * 4 + 2] = a4.z;
                                s_act[r][h8 * 4 + 3] = a4.w;
                            }
                        }

                        for (int warp = 0; warp < 4; ++warp) {
                            uint32_t a0[32], a1[32], a2[32], a3[32];
                            for (int lane = 0; lane < 32; ++lane) {
                                const int g = lane >> 2;
                                const int q = lane & 3;
                                a0[lane] = s_w[warp * 16 + g][q];
                                a1[lane] = s_w[warp * 16 + g + 8][q];
                                a2[lane] = s_w[warp * 16 + g][4 + q];
                                a3[lane] = s_w[warp * 16 + g + 8][4 + q];
                            }
                            for (int mt = 0; mt < kMTiles; ++mt) {
                                uint32_t b0[32], b1[32];
                                for (int lane = 0; lane < 32; ++lane) {
                                    const int g = lane >> 2;
                                    const int q = lane & 3;
                                    const int r_m = mt * 8 + g;
                                    b0[lane] = s_act[r_m][q];
                                    b1[lane] = s_act[r_m][4 + q];
                                }
                                host_warp_mma_m16n8k16_bf16_f32(
                                    acc[warp][mt][0], acc[warp][mt][1],
                                    acc[warp][mt][2], acc[warp][mt][3],
                                    a0, a1, a2, a3, b0, b1
                                );
                            }
                        }
                    }
                }

                uint16_t* out_u16 = static_cast<uint16_t*>(out_bf16);
                for (int warp = 0; warp < 4; ++warp) {
                    for (int lane = 0; lane < 32; ++lane) {
                        const int g = lane >> 2;
                        const int q = lane & 3;
                        const int h_lo = h0 + warp * 16 + g;
                        const int h_hi = h_lo + 8;
                        for (int mt = 0; mt < kMTiles; ++mt) {
                            const int tok0 = mt * 8 + 2 * q + 0;
                            const int tok1 = tok0 + 1;
                            if (tok0 < valid_m) {
                                const int rs0 = s_r[tok0];
                                const float w0 = rw_f[rs0];
                                const float v_lo = acc[warp][mt][0][lane] * w0;
                                const float v_hi = acc[warp][mt][2][lane] * w0;
                                if (write_per_route_bf16) {
                                    out_u16[static_cast<size_t>(rs0) * K + h_lo] = f32_to_bf16_satfinite_rn(v_lo);
                                    out_u16[static_cast<size_t>(rs0) * K + h_hi] = f32_to_bf16_satfinite_rn(v_hi);
                                    if (g_host_f32_tap != nullptr) {
                                        g_host_f32_tap[static_cast<size_t>(rs0) * K + h_lo] = v_lo;
                                        g_host_f32_tap[static_cast<size_t>(rs0) * K + h_hi] = v_hi;
                                    }
                                } else {
                                    route_out_f32[static_cast<size_t>(rs0) * K + h_lo] = v_lo;
                                    route_out_f32[static_cast<size_t>(rs0) * K + h_hi] = v_hi;
                                }
                            }
                            if (tok1 < valid_m) {
                                const int rs1 = s_r[tok1];
                                const float w1_r = rw_f[rs1];
                                const float v_lo = acc[warp][mt][1][lane] * w1_r;
                                const float v_hi = acc[warp][mt][3][lane] * w1_r;
                                if (write_per_route_bf16) {
                                    out_u16[static_cast<size_t>(rs1) * K + h_lo] = f32_to_bf16_satfinite_rn(v_lo);
                                    out_u16[static_cast<size_t>(rs1) * K + h_hi] = f32_to_bf16_satfinite_rn(v_hi);
                                    if (g_host_f32_tap != nullptr) {
                                        g_host_f32_tap[static_cast<size_t>(rs1) * K + h_lo] = v_lo;
                                        g_host_f32_tap[static_cast<size_t>(rs1) * K + h_hi] = v_hi;
                                    }
                                } else {
                                    route_out_f32[static_cast<size_t>(rs1) * K + h_lo] = v_lo;
                                    route_out_f32[static_cast<size_t>(rs1) * K + h_hi] = v_hi;
                                }
                            }
                        }
                    }
                }
            }
        }

        // 4. Exact host mirror of `finish_route_sums_tc_kernel` / `zero_invalid_routes_bf16_kernel`:
        ++g_host_kernel_launches;
        if (write_per_route_bf16) {
            uint16_t* out_u16 = static_cast<uint16_t*>(out_bf16);
            for (int r = 0; r < rt; ++r) {
                const long long eid = host_read_id(ids, id64, r);
                if (eid < 0 || eid >= E) {
                    std::memset(out_u16 + static_cast<size_t>(r) * K, 0, K * sizeof(uint16_t));
                    if (g_host_f32_tap != nullptr) {
                        std::memset(g_host_f32_tap + static_cast<size_t>(r) * K, 0, K * sizeof(float));
                    }
                }
            }
        } else {
            uint32_t* out_u32 = static_cast<uint32_t*>(out_bf16);
            const int m_tokens = rt / topk;
            for (int tok = 0; tok < m_tokens; ++tok) {
                for (int col2 = 0; col2 < (K / 2); ++col2) {
                    float sx = 0.0f;
                    float sy = 0.0f;
                    for (int j = 0; j < topk; ++j) {
                        const int r = tok * topk + j;
                        const long long eid = host_read_id(ids, id64, r);
                        if (eid >= 0 && eid < E) {
                            sx += route_out_f32[static_cast<size_t>(r) * K + col2 * 2 + 0];
                            sy += route_out_f32[static_cast<size_t>(r) * K + col2 * 2 + 1];
                        }
                    }
                    if (g_host_f32_tap != nullptr) {
                        g_host_f32_tap[static_cast<size_t>(tok) * K + col2 * 2 + 0] = sx;
                        g_host_f32_tap[static_cast<size_t>(tok) * K + col2 * 2 + 1] = sy;
                    }
                    out_u32[static_cast<size_t>(tok) * (K / 2) + col2] = bf2(sx, sy);
                }
            }
        }
        return 0;
    }

    static int moe_tc(
        const void* ids,
        int id64,
        const void* a,
        const void* w1,
        const void* sf,
        const void* W,
        const void* S,
        const void* rw,
        void* tc_meta_inter_ws,
        void* route_out_f32,
        void* out_bf16,
        int rt,
        int topk,
        int E,
        int n_valid,
        float s,
        int write_per_route_bf16,
        int bm_preference
    ) {
        if (rt < 0 || topk <= 0 || (rt % topk) != 0 || E <= 0 || E > 512) return -1;
        if (rt == 0) return 0;
        if (tc_meta_inter_ws == nullptr || out_bf16 == nullptr) return -1;
        if (!write_per_route_bf16 && route_out_f32 == nullptr) return -1;
        const int m_tokens = rt / topk;
        const bool use_bm16 = (bm_preference == 16) || (bm_preference != 64 && m_tokens <= 256);
        if (use_bm16) {
            return moe_tc_impl<16>(
                ids, id64,
                static_cast<const uint16_t*>(a),
                static_cast<const uint8_t*>(w1),
                static_cast<const uint8_t*>(sf),
                static_cast<const uint8_t*>(W),
                static_cast<const uint8_t*>(S),
                static_cast<const float*>(rw),
                tc_meta_inter_ws,
                static_cast<float*>(route_out_f32),
                out_bf16,
                rt, topk, E, n_valid, s, write_per_route_bf16
            );
        }
        return moe_tc_impl<64>(
            ids, id64,
            static_cast<const uint16_t*>(a),
            static_cast<const uint8_t*>(w1),
            static_cast<const uint8_t*>(sf),
            static_cast<const uint8_t*>(W),
            static_cast<const uint8_t*>(S),
            static_cast<const float*>(rw),
            tc_meta_inter_ws,
            static_cast<float*>(route_out_f32),
            out_bf16,
            rt, topk, E, n_valid, s, write_per_route_bf16
        );
    }
};

#endif  // __CUDACC__

}  // namespace

#ifdef __CUDACC__
#define DISPATCH_N(N_VAL, CALL) \
    switch (N_VAL) { \
        case 7168: return Ops<7168, 16>::CALL; \
        case 3584: return Ops<3584, 8>::CALL; \
        case 2560: return Ops<2560, 5>::CALL; \
        case 2048: return Ops<2048, 4>::CALL; \
        case 1792: return Ops<1792, 4>::CALL; \
        case 1536: return Ops<1536, 6>::CALL; \
        case 1280: return Ops<1280, 5>::CALL; \
        case 1024: return Ops<1024, 4>::CALL; \
        case 768:  return Ops<768, 3>::CALL; \
        default: return -2; \
    }
#else
#define DISPATCH_N(N_VAL, CALL) \
    switch (N_VAL) { \
        case 7168: return HostOps<7168, 16>::CALL; \
        case 3584: return HostOps<3584, 8>::CALL; \
        case 2560: return HostOps<2560, 5>::CALL; \
        case 2048: return HostOps<2048, 4>::CALL; \
        case 1792: return HostOps<1792, 4>::CALL; \
        case 1536: return HostOps<1536, 6>::CALL; \
        case 1280: return HostOps<1280, 5>::CALL; \
        case 1024: return HostOps<1024, 4>::CALL; \
        case 768:  return HostOps<768, 3>::CALL; \
        default: return -2; \
    }

extern "C" void zs_host_set_f32_tap(float* tap) { g_host_f32_tap = tap; }
extern "C" int zs_host_last_kernel_launches() { return g_host_kernel_launches; }
extern "C" int zs_host_last_relu2_evals() { return g_host_relu2_evals; }
extern "C" int zs_host_last_tiled_experts() { return g_host_tiled_experts; }
extern "C" int zs_host_last_tc_tiles() { return g_host_tc_tiles; }
extern "C" int64_t zs_host_last_tc_skipped_half_groups() { return g_host_tc_skipped_half_groups; }
extern "C" int64_t zs_host_last_tc_total_half_groups() { return g_host_tc_total_half_groups; }
extern "C" uint32_t zs_host_eval_fp4_pair_bf16x2(uint32_t nib2_u8, uint32_t s0_u8, uint32_t s1_u8) {
    uint32_t p = 0u, q = 0u;
    dec4_unscaled_bf16x2(nib2_u8 & 0xFFu, p, q);
    (void)q;
    return mul_bf16x2_ue8m0_pair(p, s0_u8, s1_u8);
}
#endif

extern "C" int zs_abi_version() {
    return 3;
}

extern "C" int zs_supported_n(int n) {
    switch (n) {
        case 7168:
        case 3584:
        case 2560:
        case 2048:
        case 1792:
        case 1536:
        case 1280:
        case 1024:
        case 768:
            return 1;
        default:
            return 0;
    }
}

extern "C" size_t zs_bytes(int E, int scales, int n) {
#ifdef __CUDACC__
    switch (n) {
        case 7168: return Ops<7168, 16>::bytes(E, scales);
        case 3584: return Ops<3584, 8>::bytes(E, scales);
        case 2560: return Ops<2560, 5>::bytes(E, scales);
        case 2048: return Ops<2048, 4>::bytes(E, scales);
        case 1792: return Ops<1792, 4>::bytes(E, scales);
        case 1536: return Ops<1536, 6>::bytes(E, scales);
        case 1280: return Ops<1280, 5>::bytes(E, scales);
        case 1024: return Ops<1024, 4>::bytes(E, scales);
        case 768:  return Ops<768, 3>::bytes(E, scales);
        default: return 0;
    }
#else
    switch (n) {
        case 7168: return HostOps<7168, 16>::bytes(E, scales);
        case 3584: return HostOps<3584, 8>::bytes(E, scales);
        case 2560: return HostOps<2560, 5>::bytes(E, scales);
        case 2048: return HostOps<2048, 4>::bytes(E, scales);
        case 1792: return HostOps<1792, 4>::bytes(E, scales);
        case 1536: return HostOps<1536, 6>::bytes(E, scales);
        case 1280: return HostOps<1280, 5>::bytes(E, scales);
        case 1024: return HostOps<1024, 4>::bytes(E, scales);
        case 768:  return HostOps<768, 3>::bytes(E, scales);
        default: return 0;
    }
#endif
}

extern "C" size_t zs_slot_bytes(int rt) {
    return size_t(rt) * sizeof(Slot);
}

extern "C" size_t zs_sum_floats(int max_rt) {
    const int cap = (max_rt > 0) ? max_rt : MAX_SLOTS;
    return static_cast<size_t>(cap) * static_cast<size_t>(K);
}

extern "C" int zs_build(const void* w2, const void* sfb, void* W, void* S, int E, int n, void* st) {
#ifdef __CUDACC__
    DISPATCH_N(n, build(w2, sfb, W, S, E, (cudaStream_t)st));
#else
    (void)st;
    DISPATCH_N(n, build(w2, sfb, W, S, E));
#endif
}

extern "C" int zs_tile(const void* W, void* w2, int E, int n, void* st) {
#ifdef __CUDACC__
    DISPATCH_N(n, tile(W, w2, E, (cudaStream_t)st));
#else
    (void)st;
    DISPATCH_N(n, tile(W, w2, E));
#endif
}

extern "C" int zs_tile_active(
    const void* W, void* w2, const void* ids, int id64, int rt,
    void* mask_scratch, int E, int n, void* st
) {
#ifdef __CUDACC__
    DISPATCH_N(n, tile_active(W, w2, ids, id64, rt, mask_scratch, E, (cudaStream_t)st));
#else
    (void)st;
    DISPATCH_N(n, tile_active(W, w2, ids, id64, rt, mask_scratch, E));
#endif
}

extern "C" int zs_run(
    const void* inter, const void* W, const void* S, const void* ids, int id64,
    const void* rw, void* sum, void* out, int rt, int topk, int E, int n, int n_valid, float s, void* st
) {
#ifdef __CUDACC__
    DISPATCH_N(n, run(inter, W, S, ids, id64, rw, sum, out, rt, topk, E, n_valid, s, (cudaStream_t)st));
#else
    (void)st;
    DISPATCH_N(n, run_impl(inter, W, S, ids, id64, rw, sum, out, rt, topk, E, n_valid, s, false));
#endif
}

extern "C" int zs_m1(
    const void* ids, int id64, const void* a, const void* w1, const void* sf,
    void* inter, const void* W, const void* S, const void* rw, void* sum, void* out,
    int rt, int topk, int E, int n, int n_valid, float s, void* st
) {
#ifdef __CUDACC__
    DISPATCH_N(n, m1(ids, id64, a, w1, sf, inter, W, S, rw, sum, out, rt, topk, E, n_valid, s, (cudaStream_t)st));
#else
    (void)st;
    DISPATCH_N(n, m1(ids, id64, a, w1, sf, inter, W, S, rw, sum, out, rt, topk, E, n_valid, s));
#endif
}

extern "C" int zs_fc1(
    const void* ids, int id64, void* slots, const void* a, const void* w1,
    const void* sf, void* inter, int rt, int topk, int E, int n, int n_valid, void* st
) {
#ifdef __CUDACC__
    DISPATCH_N(n, fc1(ids, id64, slots, a, w1, sf, inter, rt, topk, E, n_valid, (cudaStream_t)st));
#else
    (void)st;
    DISPATCH_N(n, fc1_impl(ids, id64, slots, a, w1, sf, inter, rt, topk, E, n_valid, false, 1.0f));
#endif
}

extern "C" int zs_fc1_act(
    const void* ids, int id64, void* slots, const void* a, const void* w1,
    const void* sf, void* inter, int rt, int topk, int E, int n, int n_valid, float s, void* st
) {
#ifdef __CUDACC__
    DISPATCH_N(n, fc1_act(ids, id64, slots, a, w1, sf, inter, rt, topk, E, n_valid, s, (cudaStream_t)st));
#else
    (void)st;
    DISPATCH_N(n, fc1_impl(ids, id64, slots, a, w1, sf, inter, rt, topk, E, n_valid, true, s));
#endif
}

extern "C" int zs_fc2(
    const void* slots, const void* inter, const void* W, const void* S,
    const void* rw, void* sum, void* out, int rt, int topk, int n, int n_valid, float s, void* st
) {
#ifdef __CUDACC__
    DISPATCH_N(n, fc2(slots, inter, W, S, rw, sum, out, rt, topk, n_valid, s, (cudaStream_t)st));
#else
    (void)st;
    DISPATCH_N(n, fc2_impl(slots, inter, W, S, rw, sum, out, rt, topk, n_valid, s, false));
#endif
}

extern "C" int zs_fc2_preact(
    const void* slots, const void* inter, const void* W, const void* S,
    const void* rw, void* sum, void* out, int rt, int topk, int n, int n_valid, float s, void* st
) {
#ifdef __CUDACC__
    DISPATCH_N(n, fc2_preact(slots, inter, W, S, rw, sum, out, rt, topk, n_valid, s, (cudaStream_t)st));
#else
    (void)st;
    DISPATCH_N(n, fc2_impl(slots, inter, W, S, rw, sum, out, rt, topk, n_valid, s, true));
#endif
}

extern "C" size_t zs_tc_meta_inter_bytes(int max_rt, int n) {
    if (!zs_supported_n(n)) return 0u;
    return zs_compute_tc_meta_inter_bytes(max_rt, n);
}

extern "C" size_t zs_tc_route_out_bytes(int max_rt) {
    if (max_rt <= 0) return 256u;
    return zs_align_256(static_cast<size_t>(max_rt) * static_cast<size_t>(K) * sizeof(float));
}

extern "C" int zs_moe_tc(
    const void* ids,
    int id64,
    const void* a,
    const void* w1,
    const void* sf,
    const void* W,
    const void* S,
    const void* rw,
    void* tc_meta_inter_ws,
    void* route_out_f32,
    void* out_bf16,
    int rt,
    int topk,
    int E,
    int n,
    int n_valid,
    float s,
    int write_per_route_bf16,
    int bm_preference,
    void* st
) {
#ifdef __CUDACC__
    DISPATCH_N(
        n,
        moe_tc(
            ids, id64, a, w1, sf, W, S, rw,
            tc_meta_inter_ws, route_out_f32, out_bf16,
            rt, topk, E, n_valid, s, write_per_route_bf16, bm_preference,
            (cudaStream_t)st
        )
    );
#else
    (void)st;
    DISPATCH_N(
        n,
        moe_tc(
            ids, id64, a, w1, sf, W, S, rw,
            tc_meta_inter_ws, route_out_f32, out_bf16,
            rt, topk, E, n_valid, s, write_per_route_bf16, bm_preference
        )
    );
#endif
}
