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
};

#else  // !__CUDACC__ — Bit-exact C++17 host CTA/warp simulator of v3 `zero_skip.cu`

static float* g_host_f32_tap = nullptr;
static int g_host_kernel_launches = 0;
static int g_host_relu2_evals = 0;
static int g_host_tiled_experts = 0;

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
