// SPDX-License-Identifier: Apache-2.0
// Exact 0-ULP outward-rounded 128-column group INT8 screening + BF12+CSR survivor
// refinement for NemoChonk-Flash's untied FP32 vocabulary projection (`lm_head`),
// spanning `M = 1..64` (`c = 1..16` decode/verify batches) + Coupled Gumbel-Max.
//
// Attribution & Lineage:
// - Modeled on and adapted from Christopher Owen's `CERT=2` certified two-pass
//   vocabulary screening (`M = 1..64`) and Coupled Gumbel-Max Philox4x32-10 sampling
//   in `christopherowen/spark-ds41f`:
//   * `packages/spark_ds41/spark_ds41/tilelang/vocab.py` (`408d19a23`, `32151eb3c`,
//     `03e2d903d`)
//   * `packages/spark_ds41/spark_ds41/sampling/tilelang_sampling.py` (`408d19a23`)
//   * `experiments/2026-12-22-sampled-head-screen-rows/README.md` (`aec4f0959`)
// - Lossless `BF12+CSR` tile layout compatible with `local-inference-lab/b12x`
//   (`Luke Alonso & contributors`).
//
// Mathematical guarantee (IEEE-754 binary32 directed rounding):
// - Every 128-column group scale `s` is rounded UP via `trunc16_ru` so its low 8
//   mantissa bits are zero (`s >= 2^-118`). Every product `s * q` (`|q| <= 127`,
//   7 bits) has <= 23 significand bits and is 0-ULP exact in FP32.
// - Every 128-element INT8 group dot product `I = sum_{c=0}^{127} q_x[c] * q_w[c]`
//   satisfies `|I| <= 128 * 127^2 = 2,064,512 < 2^24`, so `float(I)` is 0-ULP exact.
// - Using hardware `__fmaf_ru`/`__fmaf_rd`, `__fadd_ru`/`_rd`, `__fsub_ru`/`_rd`,
//   `__fmul_ru`/`_rd`, `__fdiv_ru`/`_rd`, `__fsqrt_ru`, and offline FP64->FP32
//   `__double2float_ru` group error + Higham gamma_K summation bounds,
//   `UB[m, i] >= y[m, i] >= LB[m, i]` holds unconditionally for every valid IEEE-754
//   FP32 accumulation order of `x @ W^T`.
// - Dual-regime SM121 architecture:
//   * `1 <= M <= 4`: Ultra-low-latency persistent SIMT `128-bit int4` (`4x __dp4a`,
//     4 groups/warp) kernel (`cert2_screen_gemv_v2_kernel`).
//   * `5 <= M <= 64`: AoT SM121 Tensor-Core INT8 MMA kernel
//     (`cert2_screen_tc_s8_kernel<BM, BN>` using
//     `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` across
//     `<BM=16, BN=64>` (24.9 KiB/CTA -> 3 CTAs/SM), `<BM=32, BN=64>` (30.1 KiB/CTA ->
//     3 CTAs/SM), and `<BM=64, BN=64>` (39.5 KiB/CTA -> 2 CTAs/SM) with 100% SMEM
//     carveout (`cudaFuncAttributePreferredSharedMemoryCarveout = 100`), `BK=128`
//     2-stage `cp.async.cg.shared.global` pipelining, and bank-conflict-free 36-word
//     shared-memory strides), streaming `q_w` `[N_shard, 5632]` from DRAM strictly
//     ONCE for all `M` rows simultaneously.
//   * Per-row Greedy (`T <= 0`), `min_p > 0` (`T > 0, min_p > 0`), and Philox4x32-10
//     Coupled Gumbel-Max (`T > 0, min_p == 0`) outward-rounded certification.
//
// Build:
//   nvcc -O3 -arch=sm_121 -std=c++17 -shared -Xcompiler -fPIC -cudart shared \
//     cert2_lmhead.cu -o /opt/spark-nemochonk/libcert2_lmhead.so

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace {

constexpr int GROUP_K = 128;
constexpr int MAX_GROUPS = 64;  // K <= 8192 (NemoChonk K = 5632 -> G = 44 <= 48)
constexpr float kSubnormSlackF32 = 1.17549435e-38f;  // FLT_MIN = 2^-126

enum Cert2RowMode : int32_t {
    kCert2ModeRawLogit = 0,       // Greedy (T <= 0) or min_p > 0
    kCert2ModeCoupledGumbel = 1,  // T > 0, min_p <= 0 with Philox4x32-10 Coupled Gumbel-Max
};

__device__ __forceinline__ float bf16_u16_to_f32(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

// Streaming cold `538.5 MiB` `lm_head` INT8 weight/bound loads via SM121 `ld.global.cs`
// (`LDG.E.EF` evict-first in L1 & L2) so vocabulary screening never wipes GB10's 24 MiB L2.
__device__ __forceinline__ int4 cert2_ld_stream_i4(const int4* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t x, y, z, w;
    asm("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(x), "=r"(y), "=r"(z), "=r"(w)
        : "l"(ptr));
    return make_int4(
        static_cast<int>(x),
        static_cast<int>(y),
        static_cast<int>(z),
        static_cast<int>(w)
    );
#elif defined(__CUDA_ARCH__)
    return __ldg(ptr);
#else
    return *ptr;
#endif
}

__device__ __forceinline__ float cert2_ld_stream_f32(const float* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    float v;
    asm("ld.global.cs.f32 %0, [%1];"
        : "=f"(v)
        : "l"(ptr));
    return v;
#elif defined(__CUDA_ARCH__)
    return __ldg(ptr);
#else
    return *ptr;
#endif
}

// Round a positive FP32 scale UP to <= 16 significand bits (low 8 mantissa bits zero),
// floored at exact 2^-118 (0x04800000) so `s * q` (`|q| <= 127`) is strictly normal & 0-ULP exact.
__device__ __forceinline__ float trunc16_ru(float s) {
    constexpr uint32_t kMinScaleBits = 0x04800000u;  // exact 2^-118
    if (!(s > 0.0f)) {
        return __uint_as_float(kMinScaleBits);
    }
    uint32_t u = __float_as_uint(s);
    if ((u & 0xFFu) != 0u) {
        u = (u + 0xFFu) & 0xFFFFFF00u;
    }
    if (u < kMinScaleBits) {
        u = kMinScaleBits;
    }
    return __uint_as_float(u);
}

__device__ __forceinline__ int8_t quant_i8_rn(float val, float scale) {
    float qf = nearbyintf(val / scale);
    int qi = static_cast<int>(qf);
    if (qi > 127) qi = 127;
    if (qi < -127) qi = -127;
    return static_cast<int8_t>(qi);
}

__device__ __forceinline__ void atomic_max_float(float* addr, float val) {
    int* addr_i = reinterpret_cast<int*>(addr);
    int old_i = *addr_i;
    while (val > __int_as_float(old_i)) {
        int assumed = old_i;
        old_i = atomicCAS(addr_i, assumed, __float_as_int(val));
        if (old_i == assumed) break;
    }
}

__device__ __forceinline__ int32_t dp4a_i8(int32_t a, int32_t b, int32_t c) {
#if __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#else
    const int8_t* pa = reinterpret_cast<const int8_t*>(&a);
    const int8_t* pb = reinterpret_cast<const int8_t*>(&b);
    return c + int32_t(pa[0]) * int32_t(pb[0]) + int32_t(pa[1]) * int32_t(pb[1])
             + int32_t(pa[2]) * int32_t(pb[2]) + int32_t(pa[3]) * int32_t(pb[3]);
#endif
}

// ---------------------------------------------------------------------------
// Triton 3.5/3.7-compatible Philox4x32-10 & Gumbel-Max noise helpers
// Adapted with credit from Christopher Owen (`christopherowen/spark-ds41f`,
// `packages/spark_ds41/spark_ds41/sampling/tilelang_sampling.py`).
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint32_t cert2_philox4x32_10(
    uint32_t c0,
    uint32_t c1,
    uint32_t c2,
    uint32_t c3,
    uint32_t k0,
    uint32_t k1
) {
    #pragma unroll
    for (int round = 0; round < 10; ++round) {
        const uint32_t a = c0;
        const uint32_t b = c2;
        c0 = __umulhi(0xCD9E8D57u, b) ^ c1 ^ k0;
        c2 = __umulhi(0xD2511F53u, a) ^ c3 ^ k1;
        c1 = 0xCD9E8D57u * b;
        c3 = 0xD2511F53u * a;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    return c0;
}

__device__ __forceinline__ uint32_t cert2_randint64(int64_t seed, int64_t offset) {
    const uint64_t key = static_cast<uint64_t>(seed);
    const uint64_t off = static_cast<uint64_t>(offset);
    return cert2_philox4x32_10(
        static_cast<uint32_t>(off),
        static_cast<uint32_t>(off >> 32),
        0u,
        0u,
        static_cast<uint32_t>(key),
        static_cast<uint32_t>(key >> 32)
    );
}

__device__ __forceinline__ uint32_t cert2_randint32(uint32_t word_seed, int32_t col) {
    return cert2_philox4x32_10(
        static_cast<uint32_t>(col),
        0u,
        0u,
        0u,
        word_seed,
        0u
    );
}

__device__ __forceinline__ float cert2_gumbel_noise_f32(uint32_t word) {
#if __CUDA_ARCH__ >= 800
    float noise;
    asm("{\n"
        ".reg .b32 x, s, u, v, t, e, m, k, a, r, f, p, q, l, y;\n"
        "shr.s32 s, %1, 31;\n"
        "xor.b32 x, s, %1;\n"
        "cvt.rn.f32.s32 u, x;\n"
        "mul.rn.f32 u, u, 0f2FFFFFFF;\n"
        "max.f32 u, u, 0f2FFFFFFF;\n"
        "sub.rn.f32 v, 0f00000000, u;\n"
        "add.rz.ftz.f32 t, v, 0f3F800000;\n"
        "add.s32 e, t, -1061158912;\n"
        "and.b32 e, e, -8388608;\n"
        "sub.s32 m, v, e;\n"
        "sub.s32 k, 1082130432, e;\n"
        "fma.rn.ftz.f32 a, 0f3E800000, k, 0fBF800000;\n"
        "add.rn.f32 r, a, m;\n"
        "cvt.rn.f32.s32 f, e;\n"
        "mul.rn.f32 f, f, 0f34000000;\n"
        "fma.rn.ftz.f32 p, 0fBD39BF78, r, 0f3DD80012;\n"
        "fma.rn.ftz.f32 p, p, r, 0fBE0778E0;\n"
        "fma.rn.ftz.f32 p, p, r, 0f3E146475;\n"
        "fma.rn.ftz.f32 p, p, r, 0fBE2A68DD;\n"
        "fma.rn.ftz.f32 p, p, r, 0f3E4CAF9E;\n"
        "fma.rn.ftz.f32 p, p, r, 0fBE800042;\n"
        "fma.rn.ftz.f32 p, p, r, 0f3EAAAAE6;\n"
        "fma.rn.ftz.f32 p, p, r, 0fBF000000;\n"
        "mul.rn.f32 q, r, p;\n"
        "fma.rn.ftz.f32 q, q, r, r;\n"
        "fma.rn.ftz.f32 l, f, 0f3F317218, q;\n"
        "sub.rn.f32 y, 0f00000000, l;\n"
        "add.s32 e, y, -1059760811;\n"
        "and.b32 e, e, -8388608;\n"
        "sub.s32 m, y, e;\n"
        "cvt.rn.f32.s32 f, e;\n"
        "mul.rn.f32 f, f, 0f34000000;\n"
        "add.rn.f32 r, m, 0fBF800000;\n"
        "fma.rn.ftz.f32 p, 0fBE055027, r, 0f3E1039F6;\n"
        "fma.rn.ftz.f32 p, p, r, 0fBDF8CDCC;\n"
        "fma.rn.ftz.f32 p, p, r, 0f3E0F2955;\n"
        "fma.rn.ftz.f32 p, p, r, 0fBE2AD8B9;\n"
        "fma.rn.ftz.f32 p, p, r, 0f3E4CED0B;\n"
        "fma.rn.ftz.f32 p, p, r, 0fBE7FFF22;\n"
        "fma.rn.ftz.f32 p, p, r, 0f3EAAAA78;\n"
        "fma.rn.ftz.f32 p, p, r, 0fBF000000;\n"
        "mul.rn.f32 q, r, p;\n"
        "fma.rn.ftz.f32 q, q, r, r;\n"
        "fma.rn.ftz.f32 l, f, 0f3F317218, q;\n"
        "sub.rn.f32 %0, 0f00000000, l;\n"
        "}"
        : "=f"(noise)
        : "r"(word));
    return noise;
#else
    const int32_t sw = static_cast<int32_t>(word);
    const int32_t x = (sw < 0) ? (-sw - 1) : sw;
    constexpr float kScale = 4.6566127342e-10f;  // 0x2FFFFFFF
    const float u = fmaxf(static_cast<float>(x) * kScale, kScale);
    return -logf(-log1pf(-u));
#endif
}

__device__ __forceinline__ float cert2_coupled_gumbel_hi(float u_fin, float T, float g_noise) {
    if (!isfinite(u_fin) || !isfinite(g_noise) || !(T > 0.0f)) {
        return INFINITY;
    }
    constexpr float kEps16 = 16.0f * 1.1920928955078125e-7f;
    constexpr float kPadFloor = 1.0e-5f;
    const float q_div = __fdiv_ru(u_fin, T);
    const float pad_q = __fmaf_ru(kEps16, fmaxf(fabsf(u_fin), fabsf(q_div)), kPadFloor);
    const float q_hi = __fadd_ru(q_div, pad_q);
    const float pad_g = __fmaf_ru(kEps16, fabsf(g_noise), kPadFloor);
    return __fadd_ru(__fadd_ru(q_hi, g_noise), pad_g);
}

__device__ __forceinline__ float cert2_coupled_gumbel_lo(float l_fin, float T, float g_noise) {
    if (!isfinite(l_fin) || !isfinite(g_noise) || !(T > 0.0f)) {
        return -INFINITY;
    }
    constexpr float kEps16 = 16.0f * 1.1920928955078125e-7f;
    constexpr float kPadFloor = 1.0e-5f;
    const float q_div = __fdiv_rd(l_fin, T);
    const float pad_q = __fmaf_ru(kEps16, fmaxf(fabsf(l_fin), fabsf(q_div)), kPadFloor);
    const float q_lo = __fsub_rd(q_div, pad_q);
    const float pad_g = __fmaf_ru(kEps16, fabsf(g_noise), kPadFloor);
    return __fsub_rd(__fadd_rd(q_lo, g_noise), pad_g);
}

// ---------------------------------------------------------------------------
// SM121 Tensor-Core INT8 MMA (`mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`)
// & `cp.async.cg.shared.global` 16-byte DMA helpers
// ---------------------------------------------------------------------------

__device__ __forceinline__ void mma_m16n8k32_s8(
    int32_t& d0,
    int32_t& d1,
    int32_t& d2,
    int32_t& d3,
    uint32_t a0,
    uint32_t a1,
    uint32_t a2,
    uint32_t a3,
    uint32_t b0,
    uint32_t b1
) {
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1)
    );
#else
    const int lane = threadIdx.x & 31;
    const int q = lane >> 2;
    const int c = lane & 3;
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int src_a = (q << 2) + t;
        const int src_b0 = ((2 * c) << 2) + t;
        const int src_b1 = ((2 * c + 1) << 2) + t;
        const int32_t qa0 = static_cast<int32_t>(__shfl_sync(~0u, a0, src_a));
        const int32_t qa1 = static_cast<int32_t>(__shfl_sync(~0u, a1, src_a));
        const int32_t qa2 = static_cast<int32_t>(__shfl_sync(~0u, a2, src_a));
        const int32_t qa3 = static_cast<int32_t>(__shfl_sync(~0u, a3, src_a));
        const int32_t qb0_even = static_cast<int32_t>(__shfl_sync(~0u, b0, src_b0));
        const int32_t qb1_even = static_cast<int32_t>(__shfl_sync(~0u, b1, src_b0));
        const int32_t qb0_odd = static_cast<int32_t>(__shfl_sync(~0u, b0, src_b1));
        const int32_t qb1_odd = static_cast<int32_t>(__shfl_sync(~0u, b1, src_b1));
        d0 = dp4a_i8(qa2, qb1_even, dp4a_i8(qa0, qb0_even, d0));
        d1 = dp4a_i8(qa2, qb1_odd,  dp4a_i8(qa0, qb0_odd,  d1));
        d2 = dp4a_i8(qa3, qb1_even, dp4a_i8(qa1, qb0_even, d2));
        d3 = dp4a_i8(qa3, qb1_odd,  dp4a_i8(qa1, qb0_odd,  d3));
    }
#endif
}

__device__ __forceinline__ void cp_async_cg_16b(
    void* smem_dst,
    const void* gmem_src,
    bool pred
) {
#if __CUDA_ARCH__ >= 800
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    const int src_bytes = pred ? 16 : 0;
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :
        : "r"(smem_addr), "l"(gmem_src), "r"(src_bytes)
        : "memory"
    );
#else
    if (pred) {
        *reinterpret_cast<int4*>(smem_dst) = *reinterpret_cast<const int4*>(gmem_src);
    } else {
        *reinterpret_cast<int4*>(smem_dst) = make_int4(0, 0, 0, 0);
    }
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int KEEP_GROUPS>
__device__ __forceinline__ void cp_async_wait() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(KEEP_GROUPS) : "memory");
#endif
}

// Outward-rounded group interval update using `__fmaf_ru` / `__fmaf_rd`.
__device__ __forceinline__ void cert2_accum_group_interval(
    int32_t dot_i32,
    float sx,
    float nx,
    float ne,
    float sw,
    float rwe,
    float rwh,
    float& ub_acc,
    float& lb_acc
) {
    const float pf = static_cast<float>(dot_i32);  // 0-ULP exact: |dot_i32| <= 2,064,512 < 2^24
    const float sc_ru = __fmul_ru(sx, sw);
    const float sc_rd = __fmul_rd(sx, sw);
    const float sc_hi = (dot_i32 >= 0) ? sc_ru : sc_rd;
    const float sc_lo = (dot_i32 >= 0) ? sc_rd : sc_ru;
    const float rad = __fmaf_ru(nx, rwe, __fmul_ru(ne, rwh));
    ub_acc = __fadd_ru(__fmaf_ru(pf, sc_hi, ub_acc), rad);
    lb_acc = __fsub_rd(__fmaf_rd(pf, sc_lo, lb_acc), rad);
}

// 1 warp (32 lanes) packs one (row, 128-col group) of BF16 weights into INT8 + exact bounds.
__global__ void cert2_pack_weights_kernel(
    const uint16_t* __restrict__ w_bf16,
    int N,
    int K,
    int G,
    double gamma_k,
    int8_t* __restrict__ q_w,
    float* __restrict__ s_w,
    float* __restrict__ rw_err,
    float* __restrict__ rw_hat_norm
) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp_id = (blockIdx.x * blockDim.x + tid) >> 5;
    const int total_groups = N * G;
    if (warp_id >= total_groups) return;

    const int row = warp_id / G;
    const int g = warp_id % G;
    const size_t base = static_cast<size_t>(row) * K + g * GROUP_K;

    float vals[4];
    float local_amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int c = lane * 4 + j;
        float v = bf16_u16_to_f32(w_bf16[base + c]);
        vals[j] = v;
        local_amax = fmaxf(local_amax, fabsf(v));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_amax = fmaxf(local_amax, __shfl_xor_sync(~0u, local_amax, off));
    }

    const float scale = trunc16_ru(__fdiv_ru(local_amax, 127.0f));
    int8_t q4[4];
    double sum_w2 = 0.0;
    double sum_err2 = 0.0;
    double sum_what2 = 0.0;

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int8_t q = quant_i8_rn(vals[j], scale);
        q4[j] = q;
        float w_hat = scale * static_cast<float>(q);
        double wd = static_cast<double>(vals[j]);
        double whd = static_cast<double>(w_hat);
        double ed = wd - whd;
        sum_w2 += wd * wd;
        sum_err2 += ed * ed;
        sum_what2 += whd * whd;
    }

    uint32_t packed_q =
        (static_cast<uint32_t>(static_cast<uint8_t>(q4[0]))) |
        (static_cast<uint32_t>(static_cast<uint8_t>(q4[1])) << 8) |
        (static_cast<uint32_t>(static_cast<uint8_t>(q4[2])) << 16) |
        (static_cast<uint32_t>(static_cast<uint8_t>(q4[3])) << 24);
    reinterpret_cast<uint32_t*>(q_w + base)[lane] = packed_q;

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_w2 += __shfl_down_sync(~0u, sum_w2, off);
        sum_err2 += __shfl_down_sync(~0u, sum_err2, off);
        sum_what2 += __shfl_down_sync(~0u, sum_what2, off);
    }

    if (lane == 0) {
        const size_t idx = static_cast<size_t>(row) * G + g;
        s_w[idx] = scale;
        double err_bound = sqrt(sum_err2) + gamma_k * sqrt(sum_w2);
        rw_err[idx] = __double2float_ru(err_bound);
        rw_hat_norm[idx] = __double2float_ru(sqrt(sum_what2));
    }
}

// Multi-warp prologue (8 warps/CTA): quantizes BF16 activations via 64-bit `uint2` loads,
// initializes `local_lb_max[0..M-1] = -INFINITY`, and (when Coupled Gumbel-Max pointers
// are supplied) precomputes per-row `(row_mode, row_temp, row_word_seed)`.
__global__ void cert2_prologue_quant_act_kernel(
    const uint16_t* __restrict__ x_bf16,
    int M,
    int K,
    int G,
    int8_t* __restrict__ q_x,
    float* __restrict__ s_x,
    float* __restrict__ norm_x,
    float* __restrict__ norm_err_x,
    float* __restrict__ local_lb_max,
    const int64_t* __restrict__ expanded_idx_mapping,
    const float* __restrict__ temp_gpu,
    const float* __restrict__ min_p_gpu,
    const int64_t* __restrict__ seeds_gpu,
    const int64_t* __restrict__ pos_gpu,
    int max_num_reqs,
    int32_t* __restrict__ row_mode_out,
    float* __restrict__ row_temp_out,
    uint32_t* __restrict__ row_word_seed_out
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int m = blockIdx.y;
    const int g = blockIdx.x * 8 + warp;

    if (blockIdx.x == 0 && blockIdx.y == 0) {
        const bool gumbel_avail = (
            expanded_idx_mapping != nullptr
            && temp_gpu != nullptr
            && min_p_gpu != nullptr
            && seeds_gpu != nullptr
            && pos_gpu != nullptr
            && max_num_reqs > 0
        );
        for (int i = tid; i < M; i += blockDim.x) {
            local_lb_max[i] = -INFINITY;
            if (row_mode_out != nullptr && row_temp_out != nullptr && row_word_seed_out != nullptr) {
                int32_t mode = kCert2ModeRawLogit;
                float t_val = 0.0f;
                uint32_t wseed = 0u;
                if (gumbel_avail) {
                    const int64_t req_idx = expanded_idx_mapping[i];
                    if (req_idx >= 0 && req_idx < max_num_reqs) {
                        t_val = temp_gpu[req_idx];
                        const float mp = min_p_gpu[req_idx];
                        if (t_val > 0.0f && !(mp > 0.0f)) {
                            mode = kCert2ModeCoupledGumbel;
                            wseed = cert2_randint64(seeds_gpu[req_idx], pos_gpu[i]);
                        }
                    }
                }
                row_mode_out[i] = mode;
                row_temp_out[i] = t_val;
                row_word_seed_out[i] = wseed;
            }
        }
    }
    if (m >= M || g >= G) return;

    const size_t base = static_cast<size_t>(m) * K + g * GROUP_K;
    const uint2 raw2 = __ldg(reinterpret_cast<const uint2*>(x_bf16 + base) + lane);
    float vals[4];
    vals[0] = bf16_u16_to_f32(static_cast<uint16_t>(raw2.x & 0xFFFFu));
    vals[1] = bf16_u16_to_f32(static_cast<uint16_t>(raw2.x >> 16));
    vals[2] = bf16_u16_to_f32(static_cast<uint16_t>(raw2.y & 0xFFFFu));
    vals[3] = bf16_u16_to_f32(static_cast<uint16_t>(raw2.y >> 16));

    float local_amax = fmaxf(
        fmaxf(fabsf(vals[0]), fabsf(vals[1])),
        fmaxf(fabsf(vals[2]), fabsf(vals[3]))
    );
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_amax = fmaxf(local_amax, __shfl_xor_sync(~0u, local_amax, off));
    }

    const float scale = trunc16_ru(__fdiv_ru(local_amax, 127.0f));
    int8_t q4[4];
    float nx2 = 0.0f;
    float ne2 = 0.0f;

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int8_t q = quant_i8_rn(vals[j], scale);
        q4[j] = q;
        float x_hat = scale * static_cast<float>(q);
        float e_hi = fmaxf(__fsub_ru(vals[j], x_hat), __fsub_ru(x_hat, vals[j]));
        nx2 = __fadd_ru(nx2, __fmul_ru(vals[j], vals[j]));
        ne2 = __fadd_ru(ne2, __fmul_ru(e_hi, e_hi));
    }

    uint32_t packed_q =
        (static_cast<uint32_t>(static_cast<uint8_t>(q4[0]))) |
        (static_cast<uint32_t>(static_cast<uint8_t>(q4[1])) << 8) |
        (static_cast<uint32_t>(static_cast<uint8_t>(q4[2])) << 16) |
        (static_cast<uint32_t>(static_cast<uint8_t>(q4[3])) << 24);
    reinterpret_cast<uint32_t*>(q_x + base)[lane] = packed_q;

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float other_nx2 = __shfl_down_sync(~0u, nx2, off);
        float other_ne2 = __shfl_down_sync(~0u, ne2, off);
        nx2 = __fadd_ru(nx2, other_nx2);
        ne2 = __fadd_ru(ne2, other_ne2);
    }

    if (lane == 0) {
        const size_t idx = static_cast<size_t>(m) * G + g;
        s_x[idx] = scale;
        norm_x[idx] = __fsqrt_ru(nx2);
        norm_err_x[idx] = __fsqrt_ru(ne2);
    }
}

// Persistent 128-bit `int4` (`4x __dp4a`, 4 groups/warp) outward-rounded screening GEMV (`M <= 4`).
template <int BM, int MAX_G>
__global__ __launch_bounds__(256, (BM == 1) ? 6 : ((MAX_G <= 48) ? 4 : 3))
void cert2_screen_gemv_v2_kernel(
    const int8_t* __restrict__ q_w,
    const float* __restrict__ s_w,
    const float* __restrict__ rw_err,
    const float* __restrict__ rw_hat_norm,
    const int8_t* __restrict__ q_x,
    const float* __restrict__ s_x,
    const float* __restrict__ norm_x,
    const float* __restrict__ norm_err_x,
    const int32_t* __restrict__ row_mode_in,
    const float* __restrict__ row_temp_in,
    const uint32_t* __restrict__ row_word_seed_in,
    float* __restrict__ ub_out,
    float* __restrict__ local_lb_max,
    int M,
    int N,
    int N_valid,
    int K,
    int G,
    int m0,
    int vocab_start
) {
    __shared__ __align__(16) int4 sm_qx[BM][MAX_G * 8];
    __shared__ float sm_sx[BM][MAX_G];
    __shared__ float sm_nx[BM][MAX_G];
    __shared__ float sm_ne[BM][MAX_G];
    __shared__ int32_t sm_mode[BM];
    __shared__ float sm_temp[BM];
    __shared__ uint32_t sm_wseed[BM];
    __shared__ float sm_lb_warp[8][BM];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int sub_g = lane >> 3;   // 0..3 (quarter-warp group index)
    const int sub_l = lane & 7;    // 0..7 (8 lanes x 16B = 128B group)
    const int v4_k = G * 8;

    #pragma unroll
    for (int bm = 0; bm < BM; ++bm) {
        if (m0 + bm < M) {
            const int4* src_q = reinterpret_cast<const int4*>(
                q_x + static_cast<size_t>(m0 + bm) * K
            );
            for (int idx = tid; idx < v4_k; idx += 256) {
                sm_qx[bm][idx] = src_q[idx];
            }
            for (int g = tid; g < G; g += 256) {
                const size_t off = static_cast<size_t>(m0 + bm) * G + g;
                sm_sx[bm][g] = s_x[off];
                sm_nx[bm][g] = norm_x[off];
                sm_ne[bm][g] = norm_err_x[off];
            }
            if (tid == 0) {
                sm_mode[bm] = (row_mode_in != nullptr) ? row_mode_in[m0 + bm] : kCert2ModeRawLogit;
                sm_temp[bm] = (row_temp_in != nullptr) ? row_temp_in[m0 + bm] : 0.0f;
                sm_wseed[bm] = (row_word_seed_in != nullptr) ? row_word_seed_in[m0 + bm] : 0u;
            }
        }
    }
    __syncthreads();

    float warp_best_lb[BM];
    #pragma unroll
    for (int bm = 0; bm < BM; ++bm) {
        warp_best_lb[bm] = -INFINITY;
    }

    for (int row = blockIdx.x * 8 + warp; row < N_valid; row += gridDim.x * 8) {
        const int4* w_row = reinterpret_cast<const int4*>(
            q_w + static_cast<size_t>(row) * K
        );
        const size_t w_meta_base = static_cast<size_t>(row) * G;
        float ub_part[BM];
        float lb_part[BM];
        #pragma unroll
        for (int bm = 0; bm < BM; ++bm) {
            ub_part[bm] = 0.0f;
            lb_part[bm] = 0.0f;
        }

        for (int g_base = 0; g_base < G; g_base += 4) {
            const int g = g_base + sub_g;
            const bool g_ok = (g < G);
            const int4 w16 = g_ok ? cert2_ld_stream_i4(w_row + g_base * 8 + lane) : make_int4(0, 0, 0, 0);

            float sw = 0.0f, rwe = 0.0f, rwh = 0.0f;
            if (sub_l == 0 && g_ok) {
                sw = cert2_ld_stream_f32(s_w + w_meta_base + g);
                rwe = cert2_ld_stream_f32(rw_err + w_meta_base + g);
                rwh = cert2_ld_stream_f32(rw_hat_norm + w_meta_base + g);
            }

            int32_t dots[BM];
            #pragma unroll
            for (int bm = 0; bm < BM; ++bm) {
                const int4 x16 = sm_qx[bm][g_base * 8 + lane];
                int32_t d = dp4a_i8(w16.x, x16.x, 0);
                d = dp4a_i8(w16.y, x16.y, d);
                d = dp4a_i8(w16.z, x16.z, d);
                d = dp4a_i8(w16.w, x16.w, d);
                d += __shfl_down_sync(~0u, d, 4);
                d += __shfl_down_sync(~0u, d, 2);
                d += __shfl_down_sync(~0u, d, 1);
                dots[bm] = d;
            }

            if (sub_l == 0 && g_ok) {
                #pragma unroll
                for (int bm = 0; bm < BM; ++bm) {
                    cert2_accum_group_interval(
                        dots[bm],
                        sm_sx[bm][g],
                        sm_nx[bm][g],
                        sm_ne[bm][g],
                        sw,
                        rwe,
                        rwh,
                        ub_part[bm],
                        lb_part[bm]
                    );
                }
            }
        }

        // Outward-rounded 4-way tree merge across leader lanes (0, 8, 16, 24) -> lane 0:
        #pragma unroll
        for (int bm = 0; bm < BM; ++bm) {
            ub_part[bm] = __fadd_ru(ub_part[bm], __shfl_down_sync(~0u, ub_part[bm], 16));
            lb_part[bm] = __fadd_rd(lb_part[bm], __shfl_down_sync(~0u, lb_part[bm], 16));
            ub_part[bm] = __fadd_ru(ub_part[bm], __shfl_down_sync(~0u, ub_part[bm], 8));
            lb_part[bm] = __fadd_rd(lb_part[bm], __shfl_down_sync(~0u, lb_part[bm], 8));
        }

        if (lane == 0) {
            #pragma unroll
            for (int bm = 0; bm < BM; ++bm) {
                if (m0 + bm < M) {
                    float u_fin = __fadd_ru(ub_part[bm], kSubnormSlackF32);
                    float l_fin = __fsub_rd(lb_part[bm], kSubnormSlackF32);
                    if (sm_mode[bm] == kCert2ModeCoupledGumbel) {
                        const uint32_t word = cert2_randint32(sm_wseed[bm], vocab_start + row);
                        const float g_noise = cert2_gumbel_noise_f32(word);
                        u_fin = cert2_coupled_gumbel_hi(u_fin, sm_temp[bm], g_noise);
                        l_fin = cert2_coupled_gumbel_lo(l_fin, sm_temp[bm], g_noise);
                    }
                    ub_out[static_cast<size_t>(m0 + bm) * N + row] = u_fin;
                    warp_best_lb[bm] = fmaxf(warp_best_lb[bm], l_fin);
                }
            }
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (int bm = 0; bm < BM; ++bm) {
            sm_lb_warp[warp][bm] = warp_best_lb[bm];
        }
    }
    __syncthreads();
    if (warp == 0 && lane < BM && (m0 + lane) < M) {
        float best = -INFINITY;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            best = fmaxf(best, sm_lb_warp[w][lane]);
        }
        if (best > -INFINITY) {
            atomic_max_float(local_lb_max + (m0 + lane), best);
        }
    }
}

// ---------------------------------------------------------------------------
// AoT SM121 Tensor-Core INT8 MMA (`mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`)
// Multi-Row Screening Kernel for `5 <= M <= 64` (`BM in {16, 32, 64}`, `BK = 128`).
// Streams `q_w` `[N_valid, K]` from DRAM into shared memory ONCE across all `M` rows.
// ---------------------------------------------------------------------------
template <int BM, int BN>
__global__ __launch_bounds__(256, 2)
void cert2_screen_tc_s8_kernel(
    const int8_t* __restrict__ q_w,
    const float* __restrict__ s_w,
    const float* __restrict__ rw_err,
    const float* __restrict__ rw_hat_norm,
    const int8_t* __restrict__ q_x,
    const float* __restrict__ s_x,
    const float* __restrict__ norm_x,
    const float* __restrict__ norm_err_x,
    const int32_t* __restrict__ row_mode_in,
    const float* __restrict__ row_temp_in,
    const uint32_t* __restrict__ row_word_seed_in,
    float* __restrict__ ub_out,
    float* __restrict__ local_lb_max,
    int M,
    int N,
    int N_valid,
    int K,
    int G,
    int vocab_start
) {
    static_assert(BM == 16 || BM == 32 || BM == 64, "BM must be 16, 32, or 64");
    static_assert(BN == 64 || BN == 128, "BN must be 64 or 128");
    constexpr int kThreads = 256;
    constexpr int kWarps = kThreads >> 5;           // 8 warps/CTA
    constexpr int kWarpsM = BM / 16;                // 1, 2, or 4 (each warp covers 16 M rows)
    constexpr int kWarpsN = kWarps / kWarpsM;       // 8, 4, or 2
    constexpr int kWarpN = BN / kWarpsN;            // 16 or 32
    constexpr int kMmaN = kWarpN / 8;               // 2 or 4 (`m16n8k32` tiles per warp)
    constexpr int kStrideU32 = 36;                  // 32 words (128 B) + 4-word pad (16 B aligned, 0 bank conflicts)

    const int n0 = static_cast<int>(blockIdx.x) * BN;
    const int m0 = static_cast<int>(blockIdx.y) * BM;
    if (n0 >= N_valid || m0 >= M) return;

    __shared__ __align__(16) uint32_t sm_qx[2][BM][kStrideU32];
    __shared__ __align__(16) uint32_t sm_qw[2][BN][kStrideU32];
    __shared__ float sm_xmeta[2][3][BM];  // [stage][0=sx, 1=nx, 2=ne][bm]
    __shared__ float sm_wmeta[2][3][BN];  // [stage][0=sw, 1=rwe, 2=rwh][bn]
    __shared__ int32_t sm_mode[BM];
    __shared__ float sm_temp[BM];
    __shared__ uint32_t sm_wseed[BM];
    __shared__ float sm_lb[BM][kWarpsN];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int q_lane = lane >> 2;        // 0..7
    const int c_lane = lane & 3;         // 0..3
    const int warp_m = warp % kWarpsM;   // 0 .. kWarpsM - 1
    const int warp_n = warp / kWarpsM;   // 0 .. kWarpsN - 1

    if (tid < BM) {
        const int gm = m0 + tid;
        sm_mode[tid] = (gm < M && row_mode_in != nullptr) ? row_mode_in[gm] : kCert2ModeRawLogit;
        sm_temp[tid] = (gm < M && row_temp_in != nullptr) ? row_temp_in[gm] : 0.0f;
        sm_wseed[tid] = (gm < M && row_word_seed_in != nullptr) ? row_word_seed_in[gm] : 0u;
    }

    auto issue_stage_load = [&](int stage, int g) {
        // 1. Load BM x 128 B of quantized activations `q_x` (8 x 16B `int4` per row):
        constexpr int kTotalQxVecs = BM * 8;
        #pragma unroll
        for (int idx = tid; idx < kTotalQxVecs; idx += kThreads) {
            const int bm = idx >> 3;
            const int vec = idx & 7;
            const int gm = m0 + bm;
            const bool valid = (gm < M);
            const int8_t* src_ptr = valid
                ? (q_x + static_cast<size_t>(gm) * K + g * GROUP_K + vec * 16)
                : q_x;
            cp_async_cg_16b(&sm_qx[stage][bm][vec * 4], src_ptr, valid);
        }

        // 2. Load BN x 128 B of quantized weights `q_w` (8 x 16B `int4` per vocab row):
        constexpr int kTotalQwVecs = BN * 8;
        #pragma unroll
        for (int idx = tid; idx < kTotalQwVecs; idx += kThreads) {
            const int bn = idx >> 3;
            const int vec = idx & 7;
            const int gn = n0 + bn;
            const bool valid = (gn < N_valid);
            const int8_t* src_ptr = valid
                ? (q_w + static_cast<size_t>(gn) * K + g * GROUP_K + vec * 16)
                : q_w;
            cp_async_cg_16b(&sm_qw[stage][bn][vec * 4], src_ptr, valid);
        }

        // 3. Load group scales & error bounds (disjoint thread ranges: `0..BM-1` and `64..64+BN-1`):
        if (tid < BM) {
            const int gm = m0 + tid;
            if (gm < M) {
                const size_t x_off = static_cast<size_t>(gm) * G + g;
                sm_xmeta[stage][0][tid] = __ldg(s_x + x_off);
                sm_xmeta[stage][1][tid] = __ldg(norm_x + x_off);
                sm_xmeta[stage][2][tid] = __ldg(norm_err_x + x_off);
            } else {
                sm_xmeta[stage][0][tid] = 0.0f;
                sm_xmeta[stage][1][tid] = 0.0f;
                sm_xmeta[stage][2][tid] = 0.0f;
            }
        } else if (tid >= 64 && tid < 64 + BN) {
            const int bn = tid - 64;
            const int gn = n0 + bn;
            if (gn < N_valid) {
                const size_t w_off = static_cast<size_t>(gn) * G + g;
                sm_wmeta[stage][0][bn] = __ldg(s_w + w_off);
                sm_wmeta[stage][1][bn] = __ldg(rw_err + w_off);
                sm_wmeta[stage][2][bn] = __ldg(rw_hat_norm + w_off);
            } else {
                sm_wmeta[stage][0][bn] = 0.0f;
                sm_wmeta[stage][1][bn] = 0.0f;
                sm_wmeta[stage][2][bn] = 0.0f;
            }
        }
        cp_async_commit();
    };

    float ub_acc[kMmaN][4];
    float lb_acc[kMmaN][4];
    #pragma unroll
    for (int nt = 0; nt < kMmaN; ++nt) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            ub_acc[nt][r] = 0.0f;
            lb_acc[nt][r] = 0.0f;
        }
    }

    // Prime stage 0 (`g = 0`):
    issue_stage_load(0, 0);

    for (int g = 0; g < G; ++g) {
        const int cur_stage = g & 1;
        if (g + 1 < G) {
            issue_stage_load(cur_stage ^ 1, g + 1);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        int32_t dot_i32[kMmaN][4];
        #pragma unroll
        for (int nt = 0; nt < kMmaN; ++nt) {
            dot_i32[nt][0] = 0;
            dot_i32[nt][1] = 0;
            dot_i32[nt][2] = 0;
            dot_i32[nt][3] = 0;
        }

        const int m_base = warp_m * 16;
        const int n_base = warp_n * kWarpN;

        // 4 x `k=32` Tensor-Core INT8 MMA steps = exact `BK = 128` group dot products!
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k_u32 = ks * 8;
            const uint32_t a0 = sm_qx[cur_stage][m_base + q_lane][k_u32 + c_lane];
            const uint32_t a1 = sm_qx[cur_stage][m_base + q_lane + 8][k_u32 + c_lane];
            const uint32_t a2 = sm_qx[cur_stage][m_base + q_lane][k_u32 + 4 + c_lane];
            const uint32_t a3 = sm_qx[cur_stage][m_base + q_lane + 8][k_u32 + 4 + c_lane];

            #pragma unroll
            for (int nt = 0; nt < kMmaN; ++nt) {
                const int bn_row = n_base + nt * 8 + q_lane;
                const uint32_t b0 = sm_qw[cur_stage][bn_row][k_u32 + c_lane];
                const uint32_t b1 = sm_qw[cur_stage][bn_row][k_u32 + 4 + c_lane];
                mma_m16n8k32_s8(
                    dot_i32[nt][0],
                    dot_i32[nt][1],
                    dot_i32[nt][2],
                    dot_i32[nt][3],
                    a0, a1, a2, a3,
                    b0, b1
                );
            }
        }

        // Apply IEEE-754 outward-rounded (`__fmaf_ru` / `__fmaf_rd`) group bounds:
        const int r0 = m_base + q_lane;
        const int r1 = m_base + q_lane + 8;
        const float sx0 = sm_xmeta[cur_stage][0][r0];
        const float nx0 = sm_xmeta[cur_stage][1][r0];
        const float ne0 = sm_xmeta[cur_stage][2][r0];
        const float sx1 = sm_xmeta[cur_stage][0][r1];
        const float nx1 = sm_xmeta[cur_stage][1][r1];
        const float ne1 = sm_xmeta[cur_stage][2][r1];

        #pragma unroll
        for (int nt = 0; nt < kMmaN; ++nt) {
            const int c0 = n_base + nt * 8 + 2 * c_lane;
            const int c1 = c0 + 1;
            const float sw0  = sm_wmeta[cur_stage][0][c0];
            const float rwe0 = sm_wmeta[cur_stage][1][c0];
            const float rwh0 = sm_wmeta[cur_stage][2][c0];
            const float sw1  = sm_wmeta[cur_stage][0][c1];
            const float rwe1 = sm_wmeta[cur_stage][1][c1];
            const float rwh1 = sm_wmeta[cur_stage][2][c1];

            cert2_accum_group_interval(
                dot_i32[nt][0], sx0, nx0, ne0, sw0, rwe0, rwh0, ub_acc[nt][0], lb_acc[nt][0]
            );
            cert2_accum_group_interval(
                dot_i32[nt][1], sx0, nx0, ne0, sw1, rwe1, rwh1, ub_acc[nt][1], lb_acc[nt][1]
            );
            cert2_accum_group_interval(
                dot_i32[nt][2], sx1, nx1, ne1, sw0, rwe0, rwh0, ub_acc[nt][2], lb_acc[nt][2]
            );
            cert2_accum_group_interval(
                dot_i32[nt][3], sx1, nx1, ne1, sw1, rwe1, rwh1, ub_acc[nt][3], lb_acc[nt][3]
            );
        }

        if (g + 1 < G) {
            __syncthreads();
        }
    }

    // Epilogue: add subnormal slack, apply optional Coupled Gumbel-Max interval,
    // store `ub_out[gm, gn]`, and reduce per-row `local_lb_max[gm]`.
    const int r0 = warp_m * 16 + q_lane;
    const int r1 = r0 + 8;
    const int gm0 = m0 + r0;
    const int gm1 = m0 + r1;
    const int n_base = warp_n * kWarpN;

    float best_lb0 = -INFINITY;
    float best_lb1 = -INFINITY;

    #pragma unroll
    for (int nt = 0; nt < kMmaN; ++nt) {
        const int gn0 = n0 + n_base + nt * 8 + 2 * c_lane;
        const int gn1 = gn0 + 1;

        if (gm0 < M) {
            const int32_t mode0 = sm_mode[r0];
            const float temp0 = sm_temp[r0];
            const uint32_t wseed0 = sm_wseed[r0];
            if (gn0 < N_valid) {
                float u0 = __fadd_ru(ub_acc[nt][0], kSubnormSlackF32);
                float l0 = __fsub_rd(lb_acc[nt][0], kSubnormSlackF32);
                if (mode0 == kCert2ModeCoupledGumbel) {
                    const float g_noise = cert2_gumbel_noise_f32(
                        cert2_randint32(wseed0, vocab_start + gn0)
                    );
                    u0 = cert2_coupled_gumbel_hi(u0, temp0, g_noise);
                    l0 = cert2_coupled_gumbel_lo(l0, temp0, g_noise);
                }
                ub_out[static_cast<size_t>(gm0) * N + gn0] = u0;
                best_lb0 = fmaxf(best_lb0, l0);
            }
            if (gn1 < N_valid) {
                float u1 = __fadd_ru(ub_acc[nt][1], kSubnormSlackF32);
                float l1 = __fsub_rd(lb_acc[nt][1], kSubnormSlackF32);
                if (mode0 == kCert2ModeCoupledGumbel) {
                    const float g_noise = cert2_gumbel_noise_f32(
                        cert2_randint32(wseed0, vocab_start + gn1)
                    );
                    u1 = cert2_coupled_gumbel_hi(u1, temp0, g_noise);
                    l1 = cert2_coupled_gumbel_lo(l1, temp0, g_noise);
                }
                ub_out[static_cast<size_t>(gm0) * N + gn1] = u1;
                best_lb0 = fmaxf(best_lb0, l1);
            }
        }

        if (gm1 < M) {
            const int32_t mode1 = sm_mode[r1];
            const float temp1 = sm_temp[r1];
            const uint32_t wseed1 = sm_wseed[r1];
            if (gn0 < N_valid) {
                float u2 = __fadd_ru(ub_acc[nt][2], kSubnormSlackF32);
                float l2 = __fsub_rd(lb_acc[nt][2], kSubnormSlackF32);
                if (mode1 == kCert2ModeCoupledGumbel) {
                    const float g_noise = cert2_gumbel_noise_f32(
                        cert2_randint32(wseed1, vocab_start + gn0)
                    );
                    u2 = cert2_coupled_gumbel_hi(u2, temp1, g_noise);
                    l2 = cert2_coupled_gumbel_lo(l2, temp1, g_noise);
                }
                ub_out[static_cast<size_t>(gm1) * N + gn0] = u2;
                best_lb1 = fmaxf(best_lb1, l2);
            }
            if (gn1 < N_valid) {
                float u3 = __fadd_ru(ub_acc[nt][3], kSubnormSlackF32);
                float l3 = __fsub_rd(lb_acc[nt][3], kSubnormSlackF32);
                if (mode1 == kCert2ModeCoupledGumbel) {
                    const float g_noise = cert2_gumbel_noise_f32(
                        cert2_randint32(wseed1, vocab_start + gn1)
                    );
                    u3 = cert2_coupled_gumbel_hi(u3, temp1, g_noise);
                    l3 = cert2_coupled_gumbel_lo(l3, temp1, g_noise);
                }
                ub_out[static_cast<size_t>(gm1) * N + gn1] = u3;
                best_lb1 = fmaxf(best_lb1, l3);
            }
        }
    }

    // Reduce across the 4 lanes `c_lane = 0..3` sharing `q_lane`:
    #pragma unroll
    for (int off = 2; off > 0; off >>= 1) {
        best_lb0 = fmaxf(best_lb0, __shfl_xor_sync(~0u, best_lb0, off));
        best_lb1 = fmaxf(best_lb1, __shfl_xor_sync(~0u, best_lb1, off));
    }

    if (c_lane == 0) {
        sm_lb[r0][warp_n] = best_lb0;
        sm_lb[r1][warp_n] = best_lb1;
    }
    __syncthreads();

    if (tid < BM && (m0 + tid) < M) {
        float best = -INFINITY;
        #pragma unroll
        for (int wn = 0; wn < kWarpsN; ++wn) {
            best = fmaxf(best, sm_lb[tid][wn]);
        }
        if (best > -INFINITY) {
            atomic_max_float(local_lb_max + (m0 + tid), best);
        }
    }
}

__global__ void cert2_init_packet_header_kernel(int64_t* packet_out, int M) {
    for (int i = threadIdx.x; i <= M; i += blockDim.x) {
        packet_out[i] = 0;
    }
}

__global__ void cert2_select_survivors_kernel(
    const float* __restrict__ ub_in,
    const float* __restrict__ global_lb_star,
    const int64_t* __restrict__ expanded_idx_mapping,
    const float* __restrict__ temp_gpu,
    const float* __restrict__ min_p_gpu,
    const int32_t* __restrict__ row_mode_in,
    int32_t* __restrict__ survivor_rows,
    int64_t* __restrict__ packet_out,
    int M,
    int N,
    int N_valid,
    int s_cap,
    int max_num_reqs
) {
    const int m = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M || i >= N_valid) return;

    const int64_t req_idx = expanded_idx_mapping[m];
    if (req_idx < 0 || req_idx >= max_num_reqs) {
        atomicExch(reinterpret_cast<int*>(packet_out), 1);
        return;
    }
    const float T = temp_gpu[req_idx];
    const float lb_star = global_lb_star[m];
    const float ub = ub_in[static_cast<size_t>(m) * N + i];
    const int32_t row_mode = (row_mode_in != nullptr) ? row_mode_in[m] : kCert2ModeRawLogit;

    bool survives = false;
    if (T <= 0.0f || row_mode == kCert2ModeCoupledGumbel) {
        // Greedy (`T <= 0`) OR Coupled Gumbel-Max (`ub` is `s_hi`, `lb_star` is `max_v s_lo`).
        survives = (ub >= lb_star);
    } else {
        const float mp = min_p_gpu[req_idx];
        if (!(mp > 0.0f) || (mp >= 1.0f && ub >= lb_star)) {
            survives = (mp <= 0.0f) ? true : (ub >= lb_star);
        }
        if (mp > 0.0f) {
            constexpr float kEps8 = 8.0f * 1.1920928955078125e-7f;
            constexpr float kTiny = 1.0e-37f;

            float q_lo = __fdiv_rd(lb_star, T);
            float pad_lo = __fadd_ru(__fmul_ru(kEps8, fabsf(q_lo)), kTiny);
            q_lo = __fsub_rd(q_lo, pad_lo);

            float log_mp = logf(mp);
            float pad_log = __fadd_ru(__fmul_ru(kEps8, fabsf(log_mp)), kTiny);
            float log_mp_lo = __fsub_rd(log_mp, pad_log);
            float cutoff_lo = __fadd_rd(q_lo, log_mp_lo);

            float q_hi = __fdiv_ru(ub, T);
            float pad_hi = __fadd_ru(__fmul_ru(kEps8, fabsf(q_hi)), kTiny);
            q_hi = __fadd_ru(q_hi, pad_hi);

            survives = (q_hi >= cutoff_lo);
        }
    }

    if (survives) {
        int* count_ptr = reinterpret_cast<int*>(packet_out + 1 + m);
        int slot = atomicAdd(count_ptr, 1);
        if (slot < s_cap) {
            survivor_rows[m * s_cap + slot] = i;
        } else {
            atomicExch(reinterpret_cast<int*>(packet_out), 1);
        }
    }
}

// 1 warp (32 lanes) evaluates one surviving (token m, local_row) directly from packed BF12+CSR
// using register `__byte_perm` (`prmt.b32`) LUT extraction (zero local-memory spills) and
// CTA-shared `sm_x` (`<= 16 KiB`, 100% SMEM carveout) eliminating 4x redundant global `x_row` reads.
__global__ void cert2_eval_bf12_survivors_kernel(
    const uint16_t* __restrict__ x_bf16,
    const int32_t* __restrict__ survivor_rows,
    const uint8_t* __restrict__ packed_dense,
    const int32_t* __restrict__ csr_row_ptr,
    const uint32_t* __restrict__ csr_col_val,
    uint32_t lut0,
    uint32_t lut1,
    uint32_t lut2,
    uint32_t lut3,
    int64_t* __restrict__ packet_out,
    int M,
    int K,
    int KC,
    int vocab_start,
    int s_cap
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_in_cta = tid >> 5;
    const int lane = tid & 31;
    const int cta_slot0 = static_cast<int>(blockIdx.x) * 4;
    const int slot = cta_slot0 + warp_in_cta;
    const int m = static_cast<int>(blockIdx.y);
    if (m >= M || cta_slot0 >= s_cap) return;

    if (*reinterpret_cast<const int*>(packet_out) != 0) return;
    const int count = *reinterpret_cast<const int*>(packet_out + 1 + m);
    if (cta_slot0 >= count) return;

    __shared__ __align__(16) uint16_t sm_x[MAX_GROUPS * GROUP_K];
    const uint16_t* x_row = x_bf16 + static_cast<size_t>(m) * K;
    const bool use_sm_x = (K > 0 && K <= MAX_GROUPS * GROUP_K);
    if (use_sm_x) {
        if ((reinterpret_cast<uintptr_t>(x_row) & 15u) == 0u && (K & 7) == 0) {
            const uint4* src_v4 = reinterpret_cast<const uint4*>(x_row);
            uint4* dst_v4 = reinterpret_cast<uint4*>(sm_x);
            const int n_vec = K >> 3;
            for (int idx = tid; idx < n_vec; idx += 128) {
                dst_v4[idx] = __ldg(src_v4 + idx);
            }
        } else {
            for (int idx = tid; idx < K; idx += 128) {
                sm_x[idx] = __ldg(x_row + idx);
            }
        }
        __syncthreads();
    }

    if (slot >= s_cap || slot >= count) return;

    const int row = survivor_rows[m * s_cap + slot];
    const int nt_idx = row >> 4;
    const int half = (row >> 3) & 1;
    const int r8 = row & 7;

    float acc = 0.0f;
    for (int kc_idx = 0; kc_idx < KC; ++kc_idx) {
        const uint8_t* tile =
            packed_dense + (static_cast<size_t>(nt_idx) * KC + kc_idx) * 3072;
        const uint8_t* sm_base = tile + half * 1024 + r8 * 128;
        const uint8_t* exp_base = tile + 2048 + r8 * 128 + half * 16;

        #pragma unroll
        for (int quad = 0; quad < 4; ++quad) {
            const int c = quad * 32 + lane;
            const uint8_t sm_byte = __ldg(sm_base + c);
            const uint8_t exp_byte = __ldg(exp_base + quad * 32 + (lane >> 1));
            const uint32_t code = (lane & 1) ? ((exp_byte >> 4) & 0xFu) : (exp_byte & 0xFu);
            const uint32_t lo4 = __byte_perm(lut0, lut1, code & 7u);
            const uint32_t hi4 = __byte_perm(lut2, lut3, code & 7u);
            const uint16_t exp_u8 = static_cast<uint16_t>(((code & 8u) ? hi4 : lo4) & 0xFFu);
            const uint16_t bf16_u16 =
                (static_cast<uint16_t>(sm_byte & 0x80u) << 8) |
                (exp_u8 << 7) |
                static_cast<uint16_t>(sm_byte & 0x7Fu);
            const float w_f = bf16_u16_to_f32(bf16_u16);
            const int x_col = kc_idx * 128 + c;
            const uint16_t x_u16 = use_sm_x ? sm_x[x_col] : __ldg(x_row + x_col);
            const float x_f = bf16_u16_to_f32(x_u16);
            acc += x_f * w_f;
        }
    }

    const int32_t p_start = __ldg(csr_row_ptr + row);
    const int32_t p_end = __ldg(csr_row_ptr + row + 1);
    for (int32_t p = p_start + lane; p < p_end; p += 32) {
        const uint32_t cv = __ldg(csr_col_val + p);
        const uint32_t col = cv & 0xFFFFu;
        const uint16_t bf16_u16 = static_cast<uint16_t>(cv >> 16);
        const uint16_t x_u16 = use_sm_x ? sm_x[col] : __ldg(x_row + col);
        acc += bf16_u16_to_f32(x_u16) * bf16_u16_to_f32(bf16_u16);
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(~0u, acc, off);
    }

    if (lane == 0) {
        const uint32_t gid = static_cast<uint32_t>(vocab_start + row);
        const uint32_t val_bits = __float_as_uint(acc);
        const uint64_t packed = (static_cast<uint64_t>(val_bits) << 32) | static_cast<uint64_t>(gid);
        packet_out[1 + M + m * s_cap + slot] = static_cast<int64_t>(packed);
    }
}

__global__ void cert2_scatter_survivors_kernel(
    const int64_t* __restrict__ gathered_packets,
    float* __restrict__ logits_out,
    int tp_size,
    int M,
    int org_vocab_size,
    int s_cap
) {
    const int m = blockIdx.x;
    const int r = blockIdx.y;
    if (m >= M || r >= tp_size) return;

    const size_t pkt_stride = static_cast<size_t>(1 + M + M * s_cap);
    const int64_t* pkt = gathered_packets + static_cast<size_t>(r) * pkt_stride;
    int count = *reinterpret_cast<const int*>(pkt + 1 + m);
    if (count < 0) count = 0;
    if (count > s_cap) count = s_cap;

    const int64_t* payload = pkt + 1 + M + static_cast<size_t>(m) * s_cap;
    float* row_out = logits_out + static_cast<size_t>(m) * org_vocab_size;

    for (int s = threadIdx.x; s < count; s += blockDim.x) {
        const uint64_t entry = static_cast<uint64_t>(payload[s]);
        const uint32_t gid = static_cast<uint32_t>(entry & 0xFFFFFFFFull);
        const uint32_t val_bits = static_cast<uint32_t>(entry >> 32);
        if (gid < static_cast<uint32_t>(org_vocab_size)) {
            row_out[gid] = __uint_as_float(val_bits);
        }
    }
}

// Device-side overflow-checked survivor scatter: verifies all `tp_size` packet headers
// and non-empty row survivor counts in-kernel (zero `aten::ne`/`aten::any` launches),
// writes `any_overflow_out[0]`, and skips partial scatter on overflow.
__global__ void cert2_scatter_survivors_checked_kernel(
    const int64_t* __restrict__ gathered_packets,
    float* __restrict__ logits_out,
    int32_t* __restrict__ any_overflow_out,
    int tp_size,
    int M,
    int org_vocab_size,
    int s_cap
) {
    const int m = blockIdx.x;
    const int r = blockIdx.y;
    if (m >= M || r >= tp_size) return;

    const size_t pkt_stride = static_cast<size_t>(1 + M + M * s_cap);
    __shared__ int sm_ovf;
    if (threadIdx.x == 0) {
        sm_ovf = 0;
    }
    __syncthreads();

    int local_bad = 0;
    for (int r_chk = threadIdx.x; r_chk < tp_size; r_chk += blockDim.x) {
        const int64_t* p_chk = gathered_packets + static_cast<size_t>(r_chk) * pkt_stride;
        if (*reinterpret_cast<const int*>(p_chk) != 0) {
            local_bad = 1;
        }
    }
    for (int m_chk = threadIdx.x; m_chk < M; m_chk += blockDim.x) {
        int total_m = 0;
        for (int r_chk = 0; r_chk < tp_size; ++r_chk) {
            const int64_t* p_chk = gathered_packets + static_cast<size_t>(r_chk) * pkt_stride;
            int cnt = *reinterpret_cast<const int*>(p_chk + 1 + m_chk);
            if (cnt < 0 || cnt > s_cap) {
                local_bad = 1;
            } else {
                total_m += cnt;
            }
        }
        if (total_m <= 0) {
            local_bad = 1;
        }
    }
    if (local_bad != 0) {
        atomicExch(&sm_ovf, 1);
    }
    __syncthreads();

    if (m == 0 && r == 0 && threadIdx.x == 0 && any_overflow_out != nullptr) {
        *any_overflow_out = sm_ovf;
    }
    if (sm_ovf != 0) {
        return;
    }

    const int64_t* pkt = gathered_packets + static_cast<size_t>(r) * pkt_stride;
    int count = *reinterpret_cast<const int*>(pkt + 1 + m);
    if (count > s_cap) count = s_cap;

    const int64_t* payload = pkt + 1 + M + static_cast<size_t>(m) * s_cap;
    float* row_out = logits_out + static_cast<size_t>(m) * org_vocab_size;

    for (int s = threadIdx.x; s < count; s += blockDim.x) {
        const uint64_t entry = static_cast<uint64_t>(payload[s]);
        const uint32_t gid = static_cast<uint32_t>(entry & 0xFFFFFFFFull);
        const uint32_t val_bits = static_cast<uint32_t>(entry >> 32);
        if (gid < static_cast<uint32_t>(org_vocab_size)) {
            row_out[gid] = __uint_as_float(val_bits);
        }
    }
}

// Sparse survivor reset (`<= 3,072` floats = `12 KiB` instead of `67.1 MiB` `torch.full(-inf)`):
// resets ONLY the previously scattered survivor `gid`s back to `-INFINITY` in a persistent
// per-device `[max_m, org_vocab_size]` FP32 logits buffer prior to scattering the next step.
__global__ __launch_bounds__(256, 2) void cert2_reset_survivors_kernel(
    const int64_t* __restrict__ prev_gathered_packets,
    float* __restrict__ logits_buf,
    int tp_size,
    int prev_m,
    int org_vocab_size,
    int s_cap
) {
    const int m = blockIdx.x;
    const int r = blockIdx.y;
    if (m >= prev_m || r >= tp_size) return;

    const size_t pkt_stride = static_cast<size_t>(1 + prev_m + prev_m * s_cap);
    const int64_t* pkt = prev_gathered_packets + static_cast<size_t>(r) * pkt_stride;
    int count = *reinterpret_cast<const int*>(pkt + 1 + m);
    if (count < 0) count = 0;
    if (count > s_cap) count = s_cap;

    const int64_t* payload = pkt + 1 + prev_m + static_cast<size_t>(m) * s_cap;
    float* row_out = logits_buf + static_cast<size_t>(m) * org_vocab_size;

    for (int s = threadIdx.x; s < count; s += blockDim.x) {
        const uint64_t entry = static_cast<uint64_t>(payload[s]);
        const uint32_t gid = static_cast<uint32_t>(entry & 0xFFFFFFFFull);
        if (gid < static_cast<uint32_t>(org_vocab_size)) {
            row_out[gid] = -INFINITY;
        }
    }
}

// Pure-GPU 1-CTA (256 threads = 8 warps) argmax directly over gathered CERT=2 packets.
// Eliminates `[M, 262144]` `-inf` fill + scatter + full-vocab argmax on
// `get_top_tokens` / greedy `T=0` steps across `M = 1..64` while matching `torch.argmax`
// 0-ULP with deterministic lowest-global-token-id tie-breaking.
__global__ void cert2_packet_argmax_kernel(
    const int64_t* __restrict__ gathered_packets,
    int64_t* __restrict__ argmax_out,
    float* __restrict__ max_logit_out,
    int32_t* __restrict__ any_overflow_out,
    int tp_size,
    int M,
    int org_vocab_size,
    int s_cap
) {
    if (blockIdx.x != 0) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const size_t pkt_stride = static_cast<size_t>(1 + M + M * s_cap);

    __shared__ int sm_ovf;
    __shared__ float sm_val[8];
    __shared__ uint32_t sm_gid[8];

    if (tid == 0) {
        int ovf = 0;
        for (int r = 0; r < tp_size; ++r) {
            const int64_t* pkt = gathered_packets + static_cast<size_t>(r) * pkt_stride;
            if (*reinterpret_cast<const int*>(pkt) != 0) {
                ovf = 1;
                break;
            }
        }
        sm_ovf = ovf;
    }
    __syncthreads();

    if (sm_ovf != 0) {
        for (int m = tid; m < M; m += blockDim.x) {
            argmax_out[m] = -1;
            if (max_logit_out != nullptr) {
                max_logit_out[m] = -INFINITY;
            }
        }
        if (tid == 0 && any_overflow_out != nullptr) {
            *any_overflow_out = 1;
        }
        return;
    }

    int any_invalid_row = 0;
    for (int m = 0; m < M; ++m) {
        float best_val = -INFINITY;
        uint32_t best_gid = 0xFFFFFFFFu;
        bool bad_count = false;

        for (int r = 0; r < tp_size; ++r) {
            const int64_t* pkt = gathered_packets + static_cast<size_t>(r) * pkt_stride;
            const int count = *reinterpret_cast<const int*>(pkt + 1 + m);
            if (count < 0 || count > s_cap) {
                bad_count = true;
                break;
            }
            const int64_t* payload = pkt + 1 + M + static_cast<size_t>(m) * s_cap;
            for (int s = tid; s < count; s += blockDim.x) {
                const uint64_t entry = static_cast<uint64_t>(payload[s]);
                const uint32_t gid = static_cast<uint32_t>(entry & 0xFFFFFFFFull);
                const float val = __uint_as_float(static_cast<uint32_t>(entry >> 32));
                if (gid < static_cast<uint32_t>(org_vocab_size) && !isnan(val)) {
                    if (
                        best_gid == 0xFFFFFFFFu
                        || (val > best_val)
                        || (val == best_val && gid < best_gid)
                    ) {
                        best_val = val;
                        best_gid = gid;
                    }
                }
            }
        }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float o_val = __shfl_down_sync(~0u, best_val, off);
            const uint32_t o_gid = __shfl_down_sync(~0u, best_gid, off);
            if (o_gid != 0xFFFFFFFFu) {
                if (
                    best_gid == 0xFFFFFFFFu
                    || (o_val > best_val)
                    || (o_val == best_val && o_gid < best_gid)
                ) {
                    best_val = o_val;
                    best_gid = o_gid;
                }
            }
        }

        if (lane == 0) {
            sm_val[warp] = best_val;
            sm_gid[warp] = best_gid;
        }
        __syncthreads();

        if (warp == 0) {
            float v = (lane < 8) ? sm_val[lane] : -INFINITY;
            uint32_t g = (lane < 8) ? sm_gid[lane] : 0xFFFFFFFFu;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(~0u, v, off);
                const uint32_t og = __shfl_down_sync(~0u, g, off);
                if (og != 0xFFFFFFFFu) {
                    if (
                        g == 0xFFFFFFFFu
                        || (ov > v)
                        || (ov == v && og < g)
                    ) {
                        v = ov;
                        g = og;
                    }
                }
            }
            if (lane == 0) {
                if (bad_count || g == 0xFFFFFFFFu) {
                    any_invalid_row = 1;
                    argmax_out[m] = -1;
                    if (max_logit_out != nullptr) {
                        max_logit_out[m] = -INFINITY;
                    }
                } else {
                    argmax_out[m] = static_cast<int64_t>(g);
                    if (max_logit_out != nullptr) {
                        max_logit_out[m] = v;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (tid == 0 && any_overflow_out != nullptr) {
        *any_overflow_out = any_invalid_row;
    }
}

void ensure_cert2_all_smem_carveout() {
#ifdef CUDART_VERSION
    static std::atomic<uint32_t> s_cert2_all_carveout_mask{0u};
    std::atomic<uint32_t>& s_gemv_carveout_mask = s_cert2_all_carveout_mask;
    (void)s_gemv_carveout_mask;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 32) {
        return;
    }
    const uint32_t dev_bit = 1u << static_cast<uint32_t>(dev);
    if ((s_cert2_all_carveout_mask.load(std::memory_order_relaxed) & dev_bit) != 0u) {
        return;
    }
    (void)cudaFuncSetAttribute(
        cert2_screen_gemv_v2_kernel<1, 48>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        100
    );
    (void)cudaFuncSetAttribute(
        cert2_screen_gemv_v2_kernel<2, 48>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        100
    );
    (void)cudaFuncSetAttribute(
        cert2_screen_gemv_v2_kernel<3, 48>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        100
    );
    (void)cudaFuncSetAttribute(
        cert2_screen_gemv_v2_kernel<4, 48>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        100
    );
    (void)cudaFuncSetAttribute(
        cert2_screen_gemv_v2_kernel<1, 64>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        100
    );
    (void)cudaFuncSetAttribute(
        cert2_screen_gemv_v2_kernel<2, 64>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        100
    );
    (void)cudaFuncSetAttribute(
        cert2_screen_gemv_v2_kernel<3, 64>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        100
    );
    (void)cudaFuncSetAttribute(
        cert2_screen_gemv_v2_kernel<4, 64>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        100
    );
    (void)cudaFuncSetAttribute(
        cert2_screen_tc_s8_kernel<16, 64>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        100
    );
    (void)cudaFuncSetAttribute(
        cert2_screen_tc_s8_kernel<32, 64>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        100
    );
    (void)cudaFuncSetAttribute(
        cert2_screen_tc_s8_kernel<64, 64>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        100
    );
    (void)cudaFuncSetAttribute(
        cert2_eval_bf12_survivors_kernel,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        100
    );
    (void)cudaGetLastError();
    s_cert2_all_carveout_mask.fetch_or(dev_bit, std::memory_order_relaxed);
#endif
}

int launch_cert2_quant_act_and_screen_impl(
    const void* x_bf16,
    const int8_t* q_w,
    const float* s_w,
    const float* rw_err,
    const float* rw_hat_norm,
    int8_t* q_x,
    float* s_x,
    float* norm_x,
    float* norm_err_x,
    float* ub_out,
    float* local_lb_max,
    const int64_t* expanded_idx_mapping,
    const float* temp_gpu,
    const float* min_p_gpu,
    const int64_t* seeds_gpu,
    const int64_t* pos_gpu,
    int32_t* row_mode_buf,
    float* row_temp_buf,
    uint32_t* row_word_seed_buf,
    int M,
    int N,
    int N_valid,
    int K,
    int vocab_start,
    int max_num_reqs,
    void* stream
) {
    if (M <= 0 || N <= 0 || K <= 0 || (K % GROUP_K) != 0 || (K / GROUP_K) > MAX_GROUPS) {
        return -2;
    }
    const int G = K / GROUP_K;
    cudaStream_t st = static_cast<cudaStream_t>(stream);

    const int g_blocks = (G + 7) / 8;
    cert2_prologue_quant_act_kernel<<<dim3(g_blocks, M), 256, 0, st>>>(
        static_cast<const uint16_t*>(x_bf16),
        M,
        K,
        G,
        q_x,
        s_x,
        norm_x,
        norm_err_x,
        local_lb_max,
        expanded_idx_mapping,
        temp_gpu,
        min_p_gpu,
        seeds_gpu,
        pos_gpu,
        max_num_reqs,
        row_mode_buf,
        row_temp_buf,
        row_word_seed_buf
    );

    if (N_valid <= 0) {
        return static_cast<int>(cudaGetLastError());
    }

    ensure_cert2_all_smem_carveout();

    if (M <= 4) {
        // Ultra-low-latency persistent SIMT `128-bit int4` (`4x __dp4a`) path for `M = 1..4`
        // with specialized `BM in {1, 2, 3, 4}` (0 wasted `__dp4a` ops on dummy rows, 100% SMEM
        // carveout -> 6 CTAs/SM at M=1, 4 CTAs/SM = 192 CTAs at M=2,3, and 144 CTAs = 1 exact
        // 3-CTA/SM wave across 48 SMs at M=4).
        if (G <= 48) {
            if (M == 1) {
                cert2_screen_gemv_v2_kernel<1, 48><<<288, 256, 0, st>>>(
                    q_w, s_w, rw_err, rw_hat_norm, q_x, s_x, norm_x, norm_err_x,
                    row_mode_buf, row_temp_buf, row_word_seed_buf,
                    ub_out, local_lb_max, M, N, N_valid, K, G, 0, vocab_start
                );
            } else if (M == 2) {
                cert2_screen_gemv_v2_kernel<2, 48><<<192, 256, 0, st>>>(
                    q_w, s_w, rw_err, rw_hat_norm, q_x, s_x, norm_x, norm_err_x,
                    row_mode_buf, row_temp_buf, row_word_seed_buf,
                    ub_out, local_lb_max, M, N, N_valid, K, G, 0, vocab_start
                );
            } else if (M == 3) {
                cert2_screen_gemv_v2_kernel<3, 48><<<192, 256, 0, st>>>(
                    q_w, s_w, rw_err, rw_hat_norm, q_x, s_x, norm_x, norm_err_x,
                    row_mode_buf, row_temp_buf, row_word_seed_buf,
                    ub_out, local_lb_max, M, N, N_valid, K, G, 0, vocab_start
                );
            } else {
                cert2_screen_gemv_v2_kernel<4, 48><<<144, 256, 0, st>>>(
                    q_w, s_w, rw_err, rw_hat_norm, q_x, s_x, norm_x, norm_err_x,
                    row_mode_buf, row_temp_buf, row_word_seed_buf,
                    ub_out, local_lb_max, M, N, N_valid, K, G, 0, vocab_start
                );
            }
        } else {
            if (M == 1) {
                cert2_screen_gemv_v2_kernel<1, 64><<<288, 256, 0, st>>>(
                    q_w, s_w, rw_err, rw_hat_norm, q_x, s_x, norm_x, norm_err_x,
                    row_mode_buf, row_temp_buf, row_word_seed_buf,
                    ub_out, local_lb_max, M, N, N_valid, K, G, 0, vocab_start
                );
            } else if (M == 2) {
                cert2_screen_gemv_v2_kernel<2, 64><<<192, 256, 0, st>>>(
                    q_w, s_w, rw_err, rw_hat_norm, q_x, s_x, norm_x, norm_err_x,
                    row_mode_buf, row_temp_buf, row_word_seed_buf,
                    ub_out, local_lb_max, M, N, N_valid, K, G, 0, vocab_start
                );
            } else if (M == 3) {
                cert2_screen_gemv_v2_kernel<3, 64><<<144, 256, 0, st>>>(
                    q_w, s_w, rw_err, rw_hat_norm, q_x, s_x, norm_x, norm_err_x,
                    row_mode_buf, row_temp_buf, row_word_seed_buf,
                    ub_out, local_lb_max, M, N, N_valid, K, G, 0, vocab_start
                );
            } else {
                cert2_screen_gemv_v2_kernel<4, 64><<<144, 256, 0, st>>>(
                    q_w, s_w, rw_err, rw_hat_norm, q_x, s_x, norm_x, norm_err_x,
                    row_mode_buf, row_temp_buf, row_word_seed_buf,
                    ub_out, local_lb_max, M, N, N_valid, K, G, 0, vocab_start
                );
            }
        }
    } else if (M <= 16) {
        // `5 <= M <= 16`: SM121 Tensor-Core `m16n8k32` `s8` (`BM=16, BN=64, BK=128`, 24.9 KiB/CTA -> 3 CTAs/SM).
        const int n_tiles = (N_valid + 63) / 64;
        cert2_screen_tc_s8_kernel<16, 64><<<dim3(n_tiles, 1), 256, 0, st>>>(
            q_w, s_w, rw_err, rw_hat_norm, q_x, s_x, norm_x, norm_err_x,
            row_mode_buf, row_temp_buf, row_word_seed_buf,
            ub_out, local_lb_max, M, N, N_valid, K, G, vocab_start
        );
    } else if (M <= 32) {
        // `17 <= M <= 32`: SM121 Tensor-Core `m16n8k32` `s8` (`BM=32, BN=64, BK=128`, 30.1 KiB/CTA -> 3 CTAs/SM).
        const int n_tiles = (N_valid + 63) / 64;
        cert2_screen_tc_s8_kernel<32, 64><<<dim3(n_tiles, 1), 256, 0, st>>>(
            q_w, s_w, rw_err, rw_hat_norm, q_x, s_x, norm_x, norm_err_x,
            row_mode_buf, row_temp_buf, row_word_seed_buf,
            ub_out, local_lb_max, M, N, N_valid, K, G, vocab_start
        );
    } else {
        // `33 <= M <= 64` (and safe grid-Y generalization above 64):
        // SM121 Tensor-Core `m16n8k32` `s8` (`BM=64, BN=64, BK=128`, 39.5 KiB/CTA -> 2 CTAs/SM).
        const int n_tiles = (N_valid + 63) / 64;
        const int m_tiles = (M + 63) / 64;
        cert2_screen_tc_s8_kernel<64, 64><<<dim3(n_tiles, m_tiles), 256, 0, st>>>(
            q_w, s_w, rw_err, rw_hat_norm, q_x, s_x, norm_x, norm_err_x,
            row_mode_buf, row_temp_buf, row_word_seed_buf,
            ub_out, local_lb_max, M, N, N_valid, K, G, vocab_start
        );
    }
    return static_cast<int>(cudaGetLastError());
}

int launch_cert2_compact_and_eval_bf12_impl(
    const void* x_bf16,
    const float* ub_in,
    const float* global_lb_star,
    const int64_t* expanded_idx_mapping,
    const float* temp_gpu,
    const float* min_p_gpu,
    const int32_t* row_mode_in,
    int32_t* survivor_rows,
    const uint8_t* bf12_packed_dense,
    const int32_t* bf12_csr_row_ptr,
    const uint32_t* bf12_csr_col_val,
    uint32_t lut0,
    uint32_t lut1,
    uint32_t lut2,
    uint32_t lut3,
    int64_t* packet_out,
    int M,
    int N,
    int N_valid,
    int K,
    int vocab_start,
    int s_cap,
    int max_num_reqs,
    void* stream
) {
    if (
        M <= 0
        || N <= 0
        || K <= 0
        || (K % GROUP_K) != 0
        || (K / GROUP_K) > MAX_GROUPS
        || s_cap <= 0
        || max_num_reqs <= 0
    ) {
        return -2;
    }
    ensure_cert2_all_smem_carveout();
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    cert2_init_packet_header_kernel<<<1, 128, 0, st>>>(packet_out, M);

    const int sel_blocks = (max(1, N_valid) + 255) / 256;
    cert2_select_survivors_kernel<<<dim3(sel_blocks, M), 256, 0, st>>>(
        ub_in,
        global_lb_star,
        expanded_idx_mapping,
        temp_gpu,
        min_p_gpu,
        row_mode_in,
        survivor_rows,
        packet_out,
        M,
        N,
        N_valid,
        s_cap,
        max_num_reqs
    );

    const int eval_blocks = (s_cap + 3) / 4;
    cert2_eval_bf12_survivors_kernel<<<dim3(eval_blocks, M), 128, 0, st>>>(
        static_cast<const uint16_t*>(x_bf16),
        survivor_rows,
        bf12_packed_dense,
        bf12_csr_row_ptr,
        bf12_csr_col_val,
        lut0,
        lut1,
        lut2,
        lut3,
        packet_out,
        M,
        K,
        K / GROUP_K,
        vocab_start,
        s_cap
    );
    return static_cast<int>(cudaGetLastError());
}

}  // namespace

extern "C" int cert2_abi_version() {
    return 2;
}

extern "C" int cert2_pack_weights(
    const void* w_bf16,
    int N,
    int K,
    int8_t* q_w,
    float* s_w,
    float* rw_err,
    float* rw_hat_norm,
    void* stream
) {
    if (N <= 0 || K <= 0 || (K % GROUP_K) != 0 || (K / GROUP_K) > MAX_GROUPS) {
        return -2;
    }
    const int G = K / GROUP_K;
    const double u_fp32 = 1.1920928955078125e-7;  // exact 2^-23 (FLT_EPSILON)
    const double ku = static_cast<double>(K) * u_fp32;
    const double gamma_k = ku / (1.0 - ku);

    const int total_warps = N * G;
    const int warps_per_cta = 8;
    const int blocks = (total_warps + warps_per_cta - 1) / warps_per_cta;
    cert2_pack_weights_kernel<<<blocks, warps_per_cta * 32, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint16_t*>(w_bf16),
        N,
        K,
        G,
        gamma_k,
        q_w,
        s_w,
        rw_err,
        rw_hat_norm
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int cert2_quant_act_and_screen(
    const void* x_bf16,
    const int8_t* q_w,
    const float* s_w,
    const float* rw_err,
    const float* rw_hat_norm,
    int8_t* q_x,
    float* s_x,
    float* norm_x,
    float* norm_err_x,
    float* ub_out,
    float* local_lb_max,
    int M,
    int N,
    int N_valid,
    int K,
    void* stream
) {
    return launch_cert2_quant_act_and_screen_impl(
        x_bf16,
        q_w,
        s_w,
        rw_err,
        rw_hat_norm,
        q_x,
        s_x,
        norm_x,
        norm_err_x,
        ub_out,
        local_lb_max,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        M,
        N,
        N_valid,
        K,
        0,
        0,
        stream
    );
}

extern "C" int cert2_quant_act_and_screen_ex(
    const void* x_bf16,
    const int8_t* q_w,
    const float* s_w,
    const float* rw_err,
    const float* rw_hat_norm,
    int8_t* q_x,
    float* s_x,
    float* norm_x,
    float* norm_err_x,
    float* ub_out,
    float* local_lb_max,
    const int64_t* expanded_idx_mapping,
    const float* temp_gpu,
    const float* min_p_gpu,
    const int64_t* seeds_gpu,
    const int64_t* pos_gpu,
    int32_t* row_mode_buf,
    float* row_temp_buf,
    uint32_t* row_word_seed_buf,
    int M,
    int N,
    int N_valid,
    int K,
    int vocab_start,
    int max_num_reqs,
    void* stream
) {
    return launch_cert2_quant_act_and_screen_impl(
        x_bf16,
        q_w,
        s_w,
        rw_err,
        rw_hat_norm,
        q_x,
        s_x,
        norm_x,
        norm_err_x,
        ub_out,
        local_lb_max,
        expanded_idx_mapping,
        temp_gpu,
        min_p_gpu,
        seeds_gpu,
        pos_gpu,
        row_mode_buf,
        row_temp_buf,
        row_word_seed_buf,
        M,
        N,
        N_valid,
        K,
        vocab_start,
        max_num_reqs,
        stream
    );
}

extern "C" int cert2_compact_and_eval_bf12(
    const void* x_bf16,
    const float* ub_in,
    const float* global_lb_star,
    const int64_t* expanded_idx_mapping,
    const float* temp_gpu,
    const float* min_p_gpu,
    int32_t* survivor_rows,
    const uint8_t* bf12_packed_dense,
    const int32_t* bf12_csr_row_ptr,
    const uint32_t* bf12_csr_col_val,
    uint32_t lut0,
    uint32_t lut1,
    uint32_t lut2,
    uint32_t lut3,
    int64_t* packet_out,
    int M,
    int N,
    int N_valid,
    int K,
    int vocab_start,
    int s_cap,
    int max_num_reqs,
    void* stream
) {
    return launch_cert2_compact_and_eval_bf12_impl(
        x_bf16,
        ub_in,
        global_lb_star,
        expanded_idx_mapping,
        temp_gpu,
        min_p_gpu,
        nullptr,
        survivor_rows,
        bf12_packed_dense,
        bf12_csr_row_ptr,
        bf12_csr_col_val,
        lut0,
        lut1,
        lut2,
        lut3,
        packet_out,
        M,
        N,
        N_valid,
        K,
        vocab_start,
        s_cap,
        max_num_reqs,
        stream
    );
}

extern "C" int cert2_compact_and_eval_bf12_ex(
    const void* x_bf16,
    const float* ub_in,
    const float* global_lb_star,
    const int64_t* expanded_idx_mapping,
    const float* temp_gpu,
    const float* min_p_gpu,
    const int32_t* row_mode_in,
    int32_t* survivor_rows,
    const uint8_t* bf12_packed_dense,
    const int32_t* bf12_csr_row_ptr,
    const uint32_t* bf12_csr_col_val,
    uint32_t lut0,
    uint32_t lut1,
    uint32_t lut2,
    uint32_t lut3,
    int64_t* packet_out,
    int M,
    int N,
    int N_valid,
    int K,
    int vocab_start,
    int s_cap,
    int max_num_reqs,
    void* stream
) {
    return launch_cert2_compact_and_eval_bf12_impl(
        x_bf16,
        ub_in,
        global_lb_star,
        expanded_idx_mapping,
        temp_gpu,
        min_p_gpu,
        row_mode_in,
        survivor_rows,
        bf12_packed_dense,
        bf12_csr_row_ptr,
        bf12_csr_col_val,
        lut0,
        lut1,
        lut2,
        lut3,
        packet_out,
        M,
        N,
        N_valid,
        K,
        vocab_start,
        s_cap,
        max_num_reqs,
        stream
    );
}

extern "C" int cert2_scatter_survivors(
    const int64_t* gathered_packets,
    float* logits_out,
    int tp_size,
    int M,
    int org_vocab_size,
    int s_cap,
    void* stream
) {
    if (M <= 0 || tp_size <= 0 || org_vocab_size <= 0 || s_cap <= 0) {
        return -2;
    }
    cert2_scatter_survivors_kernel<<<dim3(M, tp_size), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        gathered_packets,
        logits_out,
        tp_size,
        M,
        org_vocab_size,
        s_cap
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int cert2_scatter_survivors_checked(
    const int64_t* gathered_packets,
    float* logits_out,
    int32_t* any_overflow_out,
    int tp_size,
    int M,
    int org_vocab_size,
    int s_cap,
    void* stream
) {
    if (M <= 0 || tp_size <= 0 || org_vocab_size <= 0 || s_cap <= 0) {
        return -2;
    }
    cert2_scatter_survivors_checked_kernel<<<dim3(M, tp_size), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        gathered_packets,
        logits_out,
        any_overflow_out,
        tp_size,
        M,
        org_vocab_size,
        s_cap
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int cert2_packet_argmax(
    const int64_t* gathered_packets,
    int64_t* argmax_out,
    float* max_logit_out,
    int32_t* any_overflow_out,
    int tp_size,
    int M,
    int org_vocab_size,
    int s_cap,
    void* stream
) {
    if (M <= 0 || tp_size <= 0 || org_vocab_size <= 0 || s_cap <= 0) {
        return -2;
    }
    cert2_packet_argmax_kernel<<<1, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        gathered_packets,
        argmax_out,
        max_logit_out,
        any_overflow_out,
        tp_size,
        M,
        org_vocab_size,
        s_cap
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int cert2_reset_survivors(
    const int64_t* prev_gathered_packets,
    float* logits_buf,
    int tp_size,
    int prev_m,
    int org_vocab_size,
    int s_cap,
    void* stream
) {
    if (prev_m <= 0 || tp_size <= 0 || org_vocab_size <= 0 || s_cap <= 0) {
        return -2;
    }
    const dim3 grid(
        static_cast<unsigned>(prev_m),
        static_cast<unsigned>(tp_size)
    );
    cert2_reset_survivors_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        prev_gathered_packets,
        logits_buf,
        tp_size,
        prev_m,
        org_vocab_size,
        s_cap
    );
    return static_cast<int>(cudaGetLastError());
}
