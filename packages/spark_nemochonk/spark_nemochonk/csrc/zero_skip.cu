// SPDX-License-Identifier: Apache-2.0
// Multi-TP templated zero-skipping & shared-row expert CUDA kernel for SM121 (GB10) — v2.
//
// Generalized from getrefined/nemochonk-flash-4x-dgx-spark patches 0120 & 0122
// (Apache-2.0; column-major zero-skip concept from Basalt, MIT) and uneven-TP
// load-time `trim_padded_moe` geometry from Christopher Owen's
// `christopherowen/spark-ds41f` (`408d19a23`, Apache-2.0) across all TP1..TP8
// full and trimmed shard widths N in {7168, 3584, 2560, 2048, 1792, 1536, 1280, 1024, 768},
// with v2 SM121 upgrades:
//   1. Per-(layer, rank) `n_valid` static zero-pad skipping in BOTH `fc1_shared` (`w1`) and
//      `sparse_w2`/`fc2_shared` (`w2`), eliminating 442.4 KB/expert of padded DRAM reads on
//      whichever physical rank holds the rotated TP=3 light shard (`n_valid = 2048`).
//   2. 5-cycle Warp-0 Kogge-Stone `__shfl_up_sync` prefix scan + `T == 0` early exit +
//      lazy `mask[g] != 0` scale loading.
//   3. `NT_PAIRS = 3` (`TR_PAIR = 512` rows, 64-bit `uint2` 256B/warp coalesced `w2` loads +
//      `uint4` register scale caching) in `sparse_w2` (`m == 1` draft), preserving exact
//      0-ULP FP32 column summation order.
//   4. 1-pass `128-bit uint4` BF16 activation load in `first_shared` (`K = 1536`) and
//      bit-exact `(x * scale)` `0-ULP` parenthesization parity in `second_shared` (`m >= 2`).
//
// Build:
//   nvcc -O3 -arch=sm_121 -std=c++17 -shared -Xcompiler -fPIC -cudart shared \
//     zero_skip.cu -o /opt/spark-nemochonk/libzskip.so

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {

constexpr int K = 1536;
constexpr int TR = 256;
constexpr int NT = K / TR;           // 6
constexpr int TR_PAIR = 512;
constexpr int NT_PAIRS = K / TR_PAIR; // 3
constexpr int KT1 = K / 128;         // 12
constexpr int MR = 4;
constexpr size_t COLB = K / 2;       // 768

struct Slot {
    int id;
    int n;
    int r[MR];
};

__device__ __forceinline__ void swp(uint32_t& a, uint32_t& b, int s, uint32_t m) {
    uint32_t t = ((a >> s) ^ b) & m;
    b ^= t;
    a ^= t << s;
}

__device__ __forceinline__ uint32_t unsplit(uint32_t x) {
    uint32_t r = 0;
    for (int i = 0; i < 4; i++) {
        r |= ((x >> (8 * i)) & 15u) << (4 * i) | ((x >> (8 * i + 4)) & 15u) << (4 * i + 16);
    }
    return r;
}

__device__ __forceinline__ void dec4(uint32_t x, float& a, float& b, float& c, float& d) {
    uint32_t hi = __byte_perm(0x3F3F3F00u, 0x40404040u, x);
    uint32_t lo = __byte_perm(0xC0800000u, 0xC0804000u, x);
    hi |= ((x & 0x8u) << 4) | ((x & 0x80u) << 8) | ((x & 0x800u) << 12) | ((x & 0x8000u) << 16);
    uint32_t p = __byte_perm(lo, hi, 0x5140u);
    uint32_t q = __byte_perm(lo, hi, 0x7362u);
    a = __uint_as_float(p << 16);
    b = __uint_as_float(p & 0xFFFF0000u);
    c = __uint_as_float(q << 16);
    d = __uint_as_float(q & 0xFFFF0000u);
}

__device__ __forceinline__ uint32_t bf2(float lo, float hi) {
    uint32_t r;
    asm("cvt.rn.satfinite.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}

// Exact Mistral/Humming CLAMPED_RELU2_NO_MUL: bf16(bf16(s * tanhf(x / s))^2).
__device__ __forceinline__ float relu2(float x, float s, float is) {
    if (!(x > 0.f)) return 0.f;
    float c = __uint_as_float(bf2(s * tanhf(x * is), 0.f) << 16);
    return __uint_as_float(bf2(c * c, 0.f) << 16);
}

template <class ID>
__global__ void group_slots(const ID* ids, Slot* slots, int rt, int E) {
    __shared__ int cnt[512], base[512], sum[33];
    __shared__ short rank[512];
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

__global__ void finish_sums(float* sum, uint32_t* out, int words) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < words; i += gridDim.x * blockDim.x) {
        float2 v = ((float2*)sum)[i];
        out[i] = bf2(v.x, v.y);
        ((float2*)sum)[i] = make_float2(0.f, 0.f);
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
        for (int r = 0; r < 8; r++) {
            uint32_t x = S[(g >> 2) << 10 | (l >> 2) << 7 | r << 4 | (g & 3) << 2 | (l & 3)];
            v[r] = presplit ? unsplit(x) : x;
        }
        for (int i = 0; i < 4; i++) swp(v[i], v[i + 4], 16, 0xFFFFu);
        for (int i = 0; i < 8; i += 4) {
            swp(v[i], v[i + 2], 8, 0xFF00FFu);
            swp(v[i + 1], v[i + 3], 8, 0xFF00FFu);
        }
        for (int i = 0; i < 8; i += 2) swp(v[i], v[i + 1], 4, 0x0F0F0F0Fu);
        for (int c = 0; c < 8; c++) {
            *(uint32_t*)(D + size_t(kt * 128 + g * 8 + c) * COLB + nt * 128 + l * 4) = v[c];
        }
    }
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
        for (int c = 0; c < 8; c++) v[c] = __ldg((const uint32_t*)(S + size_t(kt * 128 + g * 8 + c) * COLB));
        for (int i = 0; i < 4; i++) swp(v[i], v[i + 4], 16, 0xFFFFu);
        for (int i = 0; i < 8; i += 4) {
            swp(v[i], v[i + 2], 8, 0xFF00FFu);
            swp(v[i + 1], v[i + 3], 8, 0xFF00FFu);
        }
        for (int i = 0; i < 8; i += 2) swp(v[i], v[i + 1], 4, 0x0F0F0F0Fu);
        for (int r = 0; r < 8; r++) {
            sm[(g >> 2) << 10 | (l >> 2) << 7 | r << 4 | (g & 3) << 2 | (l & 3)] = v[r];
        }
    }
    __syncthreads();
    for (int i = t; i < 1024; i += 256) ((uint4*)D)[i] = ((uint4*)sm)[i];
}

// v2 `sparse_w2`: `NT_PAIRS = 3` (`TR_PAIR = 512`), 64-bit `uint2` (`256 B`/warp) coalesced
// loads, `uint4` register scale cache, Kogge-Stone warp scan, and `n_valid` static pad skip.
template <int N, class ID, int NW, int U, int P>
__global__ void sparse_w2(
    const float* inter, const uint8_t* W, const uint8_t* Z, const ID* ids,
    const float* rw, float* out, int topk, int E, int n_valid, float s, float is
) {
    constexpr int G = N / 32;
    constexpr int GP = G / P;
    static_assert(GP < 32, "GP must fit in one 32-lane warp scan");
    constexpr int NP = GP * 32;
    constexpr size_t WB = size_t(N) * COLB;
    constexpr size_t SB = size_t(G) * K;
    __shared__ float act[NP];
    __shared__ uint32_t mask[GP];
    __shared__ int pre[GP + 1];
    __shared__ uint16_t list[NP];
    __shared__ __align__(16) uint32_t sc[GP][TR_PAIR / 4];
    __shared__ float red[NW][TR_PAIR];

    const int b = blockIdx.x, part = b % P, tile_pair = (b / P) % NT_PAIRS, r = b / (P * NT_PAIRS);
    const int t = threadIdx.x, w = t >> 5, l = t & 31, c0 = part * NP;
    const int gp_valid = min(GP, max(0, (n_valid - c0) >> 5));
    if (gp_valid <= 0) return;

    const long long id = ids[r];
    if (id < 0 || id >= E) return;

    for (int g = w; g < gp_valid; g += NW) {
        float x = relu2(inter[size_t(r) * N + c0 + g * 32 + l], s, is);
        act[g * 32 + l] = x;
        uint32_t m = __ballot_sync(~0u, x != 0.f);
        if (!l) mask[g] = m;
    }
    __syncthreads();
    if (w == 0) {
        const int cnt = (l < gp_valid) ? __popc(mask[l]) : 0;
        int scan = cnt;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int n_up = __shfl_up_sync(~0u, scan, off);
            if (l >= off) scan += n_up;
        }
        if (l <= gp_valid) pre[l] = scan - cnt;
    }
    __syncthreads();
    const int T = pre[gp_valid];
    if (T == 0) return;

    const uint8_t* X = W + size_t(id) * WB;
    const uint8_t* Y = Z + size_t(id) * SB;
    for (int g = w; g < gp_valid; g += NW) {
        const uint32_t m = mask[g];
        if (m != 0u) {
            reinterpret_cast<uint4*>(sc[g])[l] =
                reinterpret_cast<const uint4*>(Y + size_t(c0 / 32 + g) * K + tile_pair * TR_PAIR)[l];
            if ((m >> l) & 1u) {
                list[pre[g] + __popc(m & ((1u << l) - 1u))] = static_cast<uint16_t>(g * 32 + l);
            }
        }
    }
    __syncthreads();

    const uint8_t* C = X + size_t(c0) * COLB + tile_pair * (TR_PAIR / 2) + l * 8;
    float acc[16] = {};
    int cur_g = -1;
    uint4 s4 = make_uint4(0u, 0u, 0u, 0u);

    for (int i0 = w * U; i0 < T; i0 += NW * U) {
        uint2 v[U];
        int c[U];
        #pragma unroll
        for (int u = 0; u < U; u++) {
            bool ok = i0 + u < T;
            c[u] = ok ? list[i0 + u] : -1;
            v[u] = ok ? __ldg(reinterpret_cast<const uint2*>(C + size_t(c[u]) * COLB)) : make_uint2(0u, 0u);
        }
        #pragma unroll
        for (int u = 0; u < U; u++) {
            if (c[u] >= 0) {
                float x = act[c[u]];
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
                    acc[j]      += a0[j]     * (x * __uint_as_float(((s4.x >> (8 * j)) & 0xFFu) << 23));
                    acc[4 + j]  += a0[4 + j] * (x * __uint_as_float(((s4.y >> (8 * j)) & 0xFFu) << 23));
                    acc[8 + j]  += a1[j]     * (x * __uint_as_float(((s4.z >> (8 * j)) & 0xFFu) << 23));
                    acc[12 + j] += a1[4 + j] * (x * __uint_as_float(((s4.w >> (8 * j)) & 0xFFu) << 23));
                }
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < 16; j++) red[w][l * 16 + j] = acc[j];
    __syncthreads();
    for (int i = t; i < TR_PAIR; i += NW * 32) {
        float p = 0;
        for (int k = 0; k < NW; k++) p += red[k][i];
        atomicAdd(&out[size_t(r / topk) * K + tile_pair * TR_PAIR + i], p * rw[r]);
    }
}

template <int N, int M, int P, int UK>
__device__ __forceinline__ void first_shared(
    const Slot& q, const __nv_bfloat16* a, const uint8_t* w1, const uint8_t* sf,
    float* inter, int topk, int nt, int part, float (*sx)[K / P]
) {
    constexpr int NT1 = N / 256;
    constexpr size_t W1B = size_t(NT1) * KT1 * 16384;
    constexpr size_t S1B = size_t(NT1) * KT1 * 1024;
    constexpr int KP = KT1 / P, C = K / P;
    const int t = threadIdx.x, n8c = t >> 5, r8 = (t >> 2) & 7, cg = t & 3;
    if constexpr (C == 1536) {
        // 1-pass 128-bit `uint4` load (192 threads x 8 BF16s = 1536 elements):
        if (t < 192) {
            #pragma unroll
            for (int m = 0; m < M; m++) {
                const uint4 v4 = __ldg(reinterpret_cast<const uint4*>(a + size_t(q.r[m] / topk) * K + part * C) + t);
                const int b8 = t * 8;
                sx[m][b8 + 0] = __uint_as_float(v4.x << 16);
                sx[m][b8 + 1] = __uint_as_float(v4.x & 0xFFFF0000u);
                sx[m][b8 + 2] = __uint_as_float(v4.y << 16);
                sx[m][b8 + 3] = __uint_as_float(v4.y & 0xFFFF0000u);
                sx[m][b8 + 4] = __uint_as_float(v4.z << 16);
                sx[m][b8 + 5] = __uint_as_float(v4.z & 0xFFFF0000u);
                sx[m][b8 + 6] = __uint_as_float(v4.w << 16);
                sx[m][b8 + 7] = __uint_as_float(v4.w & 0xFFFF0000u);
            }
        }
    } else {
        for (int m = 0; m < M; m++) {
            const uint32_t* x = (const uint32_t*)(a + size_t(q.r[m] / topk) * K + part * C);
            for (int i = t; i < C / 2; i += 256) {
                uint32_t v = x[i];
                sx[m][2 * i] = __uint_as_float(v << 16);
                sx[m][2 * i + 1] = __uint_as_float(v & 0xFFFF0000u);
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
                sv[u][v] = __ldg((const uint32_t*)(f + v * 32));
                ww[u][v] = __ldg((const uint4*)(W + size_t(T) * 16384) + (v << 8 | n8c << 5 | r8 << 2 | cg));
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
                dec4(w[v] & 0xFFFF, b[0], b[1], b[2], b[3]);
                dec4(w[v] >> 16, b[4], b[5], b[6], b[7]);
                float s = __uint_as_float(((sv[u][v] >> (8 * k)) & 0xFFu) << 23);
                #pragma unroll
                for (int m = 0; m < M; m++) {
                    acc[m][v] += s * (
                        b[0] * x[m][0].x + b[1] * x[m][0].y + b[2] * x[m][0].z + b[3] * x[m][0].w +
                        b[4] * x[m][1].x + b[5] * x[m][1].y + b[6] * x[m][1].z + b[7] * x[m][1].w
                    );
                }
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < M; m++) {
        for (int v = 0; v < 4; v++) {
            float y = acc[m][v];
            y += __shfl_xor_sync(~0u, y, 1);
            y += __shfl_xor_sync(~0u, y, 2);
            if (!cg) {
                float* o = inter + size_t(q.r[m]) * N + nt * 256 + n8c * 32 + v * 8 + r8;
                if (P == 1) *o = y; else atomicAdd(o, y);
            }
        }
    }
}

template <int N, int P, int UK>
__global__ void fc1_shared(
    const Slot* slots, const __nv_bfloat16* a, const uint8_t* w1, const uint8_t* sf,
    float* inter, int topk, int n_valid
) {
    constexpr int NT1 = N / 256;
    __shared__ __align__(16) float sx[MR][K / P];
    const int b = blockIdx.x;
    const int nt = (b / P) % NT1, part = b % P;
    if (nt * 256 >= n_valid) return;
    const Slot q = slots[b / (NT1 * P)];
    if (!q.n) return;
    if (q.n == 1) first_shared<N, 1, P, UK>(q, a, w1, sf, inter, topk, nt, part, sx);
    else if (q.n == 2) first_shared<N, 2, P, UK>(q, a, w1, sf, inter, topk, nt, part, sx);
    else if (q.n == 3) first_shared<N, 3, P, UK>(q, a, w1, sf, inter, topk, nt, part, sx);
    else first_shared<N, 4, P, UK>(q, a, w1, sf, inter, topk, nt, part, sx);
}

template <int M, int NW, int U, int NP>
__device__ __forceinline__ void second_shared(
    const Slot& q, const uint8_t* C, int T, const float (*act)[NP],
    const uint16_t* list, const uint32_t (*sc)[TR / 4], float (*red)[MR][TR],
    const float* rw, float* out, int topk, int tile
) {
    const int t = threadIdx.x, w = t >> 5, l = t & 31;
    float acc[M][8] = {};
    int cur_g = -1;
    uint32_t s0 = 0u, s1 = 0u;
    for (int i0 = w * U; i0 < T; i0 += NW * U) {
        uint32_t v[U];
        int c[U];
        #pragma unroll
        for (int u = 0; u < U; u++) {
            bool ok = i0 + u < T;
            c[u] = ok ? list[i0 + u] : -1;
            v[u] = ok ? __ldg((const uint32_t*)(C + size_t(c[u]) * COLB)) : 0u;
        }
        #pragma unroll
        for (int u = 0; u < U; u++) {
            if (c[u] >= 0) {
                const int g = c[u] >> 5;
                if (g != cur_g) {
                    cur_g = g;
                    const uint2 s2 = reinterpret_cast<const uint2*>(sc[g])[l];
                    s0 = s2.x;
                    s1 = s2.y;
                }
                float a[8];
                dec4(v[u] & 0xFFFF, a[0], a[1], a[2], a[3]);
                dec4(v[u] >> 16, a[4], a[5], a[6], a[7]);
                #pragma unroll
                for (int m = 0; m < M; m++) {
                    float x = act[m][c[u]];
                    if (x != 0.f) {
                        #pragma unroll
                        for (int j = 0; j < 4; j++) {
                            acc[m][j]     += a[j]     * (x * __uint_as_float(((s0 >> (8 * j)) & 0xFFu) << 23));
                            acc[m][4 + j] += a[4 + j] * (x * __uint_as_float(((s1 >> (8 * j)) & 0xFFu) << 23));
                        }
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < M; m++) {
        for (int j = 0; j < 8; j++) red[w][m][l * 8 + j] = acc[m][j];
    }
    __syncthreads();
    for (int m = 0; m < M; m++) {
        for (int i = t; i < TR; i += NW * 32) {
            float p = 0;
            for (int k = 0; k < NW; k++) p += red[k][m][i];
            atomicAdd(&out[size_t(q.r[m] / topk) * K + tile * TR + i], p * rw[q.r[m]]);
        }
    }
}

template <int N, int NW, int U, int P>
__global__ void fc2_shared(
    const Slot* slots, const float* inter, const uint8_t* W, const uint8_t* Z,
    const float* rw, float* out, int topk, int n_valid, float s, float is
) {
    constexpr int G = N / 32;
    constexpr int GP = G / P;
    static_assert(GP < 32, "GP must fit in one 32-lane warp scan");
    constexpr int NP = GP * 32;
    constexpr size_t WB = size_t(N) * COLB;
    constexpr size_t SB = size_t(G) * K;
    __shared__ float act[MR][NP];
    __shared__ uint32_t mask[GP];
    __shared__ int pre[GP + 1];
    __shared__ uint16_t list[NP];
    __shared__ __align__(16) uint32_t sc[GP][TR / 4];
    __shared__ float red[NW][MR][TR];

    const int b = blockIdx.x, part = b % P, tile = (b / P) % NT;
    const int t = threadIdx.x, w = t >> 5, l = t & 31, c0 = part * NP;
    const int gp_valid = min(GP, max(0, (n_valid - c0) >> 5));
    if (gp_valid <= 0) return;

    const Slot q = slots[b / (P * NT)];
    if (!q.n) return;

    for (int g = w; g < gp_valid; g += NW) {
        bool any = false;
        for (int m = 0; m < q.n; m++) {
            float x = relu2(inter[size_t(q.r[m]) * N + c0 + g * 32 + l], s, is);
            act[m][g * 32 + l] = x;
            any |= x != 0.f;
        }
        uint32_t u = __ballot_sync(~0u, any);
        if (!l) mask[g] = u;
    }
    __syncthreads();
    if (w == 0) {
        const int cnt = (l < gp_valid) ? __popc(mask[l]) : 0;
        int scan = cnt;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int n_up = __shfl_up_sync(~0u, scan, off);
            if (l >= off) scan += n_up;
        }
        if (l <= gp_valid) pre[l] = scan - cnt;
    }
    __syncthreads();
    const int T = pre[gp_valid];
    if (T == 0) return;

    const uint8_t* Y = Z + size_t(q.id) * SB;
    for (int g = w; g < gp_valid; g += NW) {
        uint32_t m = mask[g];
        if (m != 0u) {
            reinterpret_cast<uint2*>(sc[g])[l] =
                reinterpret_cast<const uint2*>(Y + size_t(c0 / 32 + g) * K + tile * TR)[l];
            if ((m >> l) & 1u) {
                list[pre[g] + __popc(m & ((1u << l) - 1u))] = static_cast<uint16_t>(g * 32 + l);
            }
        }
    }
    __syncthreads();
    const uint8_t* C = W + size_t(q.id) * WB + size_t(c0) * COLB + tile * (TR / 2) + l * 4;
    if (q.n == 1) second_shared<1, NW, U, NP>(q, C, T, act, list, sc, red, rw, out, topk, tile);
    else if (q.n == 2) second_shared<2, NW, U, NP>(q, C, T, act, list, sc, red, rw, out, topk, tile);
    else if (q.n == 3) second_shared<3, NW, U, NP>(q, C, T, act, list, sc, red, rw, out, topk, tile);
    else second_shared<4, NW, U, NP>(q, C, T, act, list, sc, red, rw, out, topk, tile);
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

    static int run(
        const void* inter, const void* W, const void* S, const void* ids, int id64,
        const void* rw, void* sum, void* out, int rt, int topk, int E, int n_valid, float s, cudaStream_t st
    ) {
        const int B = rt * NT_PAIRS * P;
        if (id64) {
            sparse_w2<N, int64_t, 4, 8, P><<<B, 128, 0, st>>>(
                (const float*)inter, (const uint8_t*)W, (const uint8_t*)S,
                (const int64_t*)ids, (const float*)rw, (float*)sum, topk, E, n_valid, s, 1.f / s
            );
        } else {
            sparse_w2<N, int32_t, 4, 8, P><<<B, 128, 0, st>>>(
                (const float*)inter, (const uint8_t*)W, (const uint8_t*)S,
                (const int32_t*)ids, (const float*)rw, (float*)sum, topk, E, n_valid, s, 1.f / s
            );
        }
        int words = rt / topk * K / 2;
        finish_sums<<<(words + 255) / 256, 256, 0, st>>>((float*)sum, (uint32_t*)out, words);
        return int(cudaGetLastError());
    }

    static int fc1(
        const void* ids, int id64, void* slots, const void* a, const void* w1,
        const void* sf, void* inter, int rt, int topk, int E, int n_valid, cudaStream_t st
    ) {
        if (rt > 512 || E > 512) return -1;
        if (id64) group_slots<int64_t><<<1, 256, 0, st>>>((const int64_t*)ids, (Slot*)slots, rt, E);
        else group_slots<int32_t><<<1, 256, 0, st>>>((const int32_t*)ids, (Slot*)slots, rt, E);
        if (n_valid > 0) {
            fc1_shared<N, 1, 2><<<rt * NT1, 256, 0, st>>>(
                (const Slot*)slots, (const __nv_bfloat16*)a, (const uint8_t*)w1,
                (const uint8_t*)sf, (float*)inter, topk, n_valid
            );
        }
        return int(cudaGetLastError());
    }

    static int fc2(
        const void* slots, const void* inter, const void* W, const void* S,
        const void* rw, void* sum, void* out, int rt, int topk, int n_valid, float s, cudaStream_t st
    ) {
        if (n_valid > 0) {
            fc2_shared<N, 4, 8, P><<<rt * NT * P, 128, 0, st>>>(
                (const Slot*)slots, (const float*)inter, (const uint8_t*)W,
                (const uint8_t*)S, (const float*)rw, (float*)sum, topk, n_valid, s, 1.f / s
            );
        }
        int words = rt / topk * K / 2;
        finish_sums<<<(words + 255) / 256, 256, 0, st>>>((float*)sum, (uint32_t*)out, words);
        return int(cudaGetLastError());
    }
};

}  // namespace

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

extern "C" int zs_abi_version() {
    return 2;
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
}

extern "C" size_t zs_slot_bytes(int rt) {
    return size_t(rt) * sizeof(Slot);
}

extern "C" int zs_build(const void* w2, const void* sfb, void* W, void* S, int E, int n, void* st) {
    DISPATCH_N(n, build(w2, sfb, W, S, E, (cudaStream_t)st));
}

extern "C" int zs_tile(const void* W, void* w2, int E, int n, void* st) {
    DISPATCH_N(n, tile(W, w2, E, (cudaStream_t)st));
}

extern "C" int zs_run(
    const void* inter, const void* W, const void* S, const void* ids, int id64,
    const void* rw, void* sum, void* out, int rt, int topk, int E, int n, int n_valid, float s, void* st
) {
    DISPATCH_N(n, run(inter, W, S, ids, id64, rw, sum, out, rt, topk, E, n_valid, s, (cudaStream_t)st));
}

extern "C" int zs_fc1(
    const void* ids, int id64, void* slots, const void* a, const void* w1,
    const void* sf, void* inter, int rt, int topk, int E, int n, int n_valid, void* st
) {
    DISPATCH_N(n, fc1(ids, id64, slots, a, w1, sf, inter, rt, topk, E, n_valid, (cudaStream_t)st));
}

extern "C" int zs_fc2(
    const void* slots, const void* inter, const void* W, const void* S,
    const void* rw, void* sum, void* out, int rt, int topk, int n, int n_valid, float s, void* st
) {
    DISPATCH_N(n, fc2(slots, inter, W, S, rw, sum, out, rt, topk, n_valid, s, (cudaStream_t)st));
}
