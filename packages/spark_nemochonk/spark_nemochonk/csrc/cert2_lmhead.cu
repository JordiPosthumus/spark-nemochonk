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
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#ifdef __CUDACC__
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif

#if defined(__NVCC__) || __has_include("sm121_tma_common.cuh")
#include "sm121_tma_common.cuh"
#else
namespace spark_nemochonk_tma {
inline uint64_t host_mbar_pack(
    uint32_t init_arrivals,
    uint32_t rem_arrivals,
    uint32_t rem_tx_bytes,
    uint32_t parity
) {
    return (static_cast<uint64_t>(init_arrivals & 0xFFFFu))
        | (static_cast<uint64_t>(rem_arrivals & 0xFFFFu) << 16)
        | (static_cast<uint64_t>(rem_tx_bytes & 0x7FFFFFFFu) << 32)
        | (static_cast<uint64_t>(parity & 1u) << 63);
}
inline void host_mbar_unpack(
    uint64_t word,
    uint32_t& init_arrivals,
    uint32_t& rem_arrivals,
    uint32_t& rem_tx_bytes,
    uint32_t& parity
) {
    init_arrivals = static_cast<uint32_t>(word & 0xFFFFull);
    rem_arrivals = static_cast<uint32_t>((word >> 16) & 0xFFFFull);
    rem_tx_bytes = static_cast<uint32_t>((word >> 32) & 0x7FFFFFFFull);
    parity = static_cast<uint32_t>((word >> 63) & 1ull);
}
inline void host_mbar_try_advance(uint64_t* mbar_smem) {
    uint32_t init_arr = 0u, rem_arr = 0u, rem_tx = 0u, parity = 0u;
    host_mbar_unpack(*mbar_smem, init_arr, rem_arr, rem_tx, parity);
    if (init_arr > 0u && rem_arr == 0u && rem_tx == 0u) {
        parity ^= 1u;
        rem_arr = init_arr;
        *mbar_smem = host_mbar_pack(init_arr, rem_arr, 0u, parity);
    }
}
inline void mbarrier_init_u64(uint64_t* mbar_smem, uint32_t arrive_count) {
    assert(mbar_smem != nullptr && arrive_count > 0u && arrive_count <= 0xFFFFu);
    *mbar_smem = host_mbar_pack(arrive_count, arrive_count, 0u, 0u);
}
inline void mbarrier_expect_tx_only(uint64_t* mbar_smem, uint32_t tx_bytes) {
    uint32_t init_arr = 0u, rem_arr = 0u, rem_tx = 0u, parity = 0u;
    host_mbar_unpack(*mbar_smem, init_arr, rem_arr, rem_tx, parity);
    rem_tx += tx_bytes;
    *mbar_smem = host_mbar_pack(init_arr, rem_arr, rem_tx, parity);
    host_mbar_try_advance(mbar_smem);
}
inline void mbarrier_arrive_u64(uint64_t* mbar_smem) {
    uint32_t init_arr = 0u, rem_arr = 0u, rem_tx = 0u, parity = 0u;
    host_mbar_unpack(*mbar_smem, init_arr, rem_arr, rem_tx, parity);
    assert(rem_arr > 0u && "mbarrier_arrive_u64 underflow");
    --rem_arr;
    *mbar_smem = host_mbar_pack(init_arr, rem_arr, rem_tx, parity);
    host_mbar_try_advance(mbar_smem);
}
inline void mbarrier_wait_parity(uint64_t* mbar_smem, uint32_t parity) {
    uint32_t init_arr = 0u, rem_arr = 0u, rem_tx = 0u, cur_parity = 0u;
    host_mbar_unpack(*mbar_smem, init_arr, rem_arr, rem_tx, cur_parity);
    assert(cur_parity != (parity & 1u) && "mbarrier_wait_parity deadlock in host simulation");
    (void)init_arr;
    (void)rem_arr;
    (void)rem_tx;
    (void)cur_parity;
}
inline void cp_async_bulk_g2s(
    void* smem_dst,
    const void* gmem_src,
    uint32_t nbytes,
    uint64_t* mbar_smem
) {
    assert((reinterpret_cast<uintptr_t>(smem_dst) & 15u) == 0u);
    assert((reinterpret_cast<uintptr_t>(gmem_src) & 15u) == 0u);
    assert((nbytes & 15u) == 0u);
    std::memcpy(smem_dst, gmem_src, nbytes);
    uint32_t init_arr = 0u, rem_arr = 0u, rem_tx = 0u, parity = 0u;
    host_mbar_unpack(*mbar_smem, init_arr, rem_arr, rem_tx, parity);
    assert(rem_tx >= nbytes && "cp_async_bulk_g2s exceeded mbarrier expected tx_bytes");
    rem_tx -= nbytes;
    *mbar_smem = host_mbar_pack(init_arr, rem_arr, rem_tx, parity);
    host_mbar_try_advance(mbar_smem);
}
inline void cp_async_bulk_g2s_evict_first(
    void* smem_dst,
    const void* gmem_src,
    uint32_t nbytes,
    uint64_t* mbar_smem
) {
    cp_async_bulk_g2s(smem_dst, gmem_src, nbytes, mbar_smem);
}
inline void tma_fence_acq_rel_cta() {}
inline void tma_fence_view_async_shared() {}
inline void math_warps_sync_128() {}
inline void math_warps_sync_256() {}
}  // namespace spark_nemochonk_tma

using spark_nemochonk_tma::cp_async_bulk_g2s;
using spark_nemochonk_tma::cp_async_bulk_g2s_evict_first;
using spark_nemochonk_tma::math_warps_sync_128;
using spark_nemochonk_tma::math_warps_sync_256;
using spark_nemochonk_tma::mbarrier_arrive_u64;
using spark_nemochonk_tma::mbarrier_expect_tx_only;
using spark_nemochonk_tma::mbarrier_init_u64;
using spark_nemochonk_tma::mbarrier_wait_parity;
using spark_nemochonk_tma::tma_fence_acq_rel_cta;
using spark_nemochonk_tma::tma_fence_view_async_shared;
#endif

namespace {

template <int BM, int BN>
struct alignas(16) Cert2TcTmaSmem {
    static constexpr int kWarpsM = BM / 16;
    static constexpr int kWarpsN = 8 / kWarpsM;
    static constexpr int kStrideU32 = 36;  // 32 words (128 B) + 4-word pad (144 B, 16B-aligned)
    alignas(16) uint32_t sm_qx[2][BM][kStrideU32];
    alignas(16) uint32_t sm_qw[2][BN][kStrideU32];
    alignas(16) float sm_xmeta4[2][BM][4];
    alignas(16) float sm_wmeta4[2][BN][4];
    alignas(8) uint64_t mbar_full[2];
    alignas(8) uint64_t mbar_empty[2];
    int32_t sm_mode[BM];
    float sm_temp[BM];
    uint32_t sm_wseed[BM];
    float sm_lb[BM][kWarpsN];
};

static_assert(sizeof(Cert2TcTmaSmem<16, 64>) <= 65536, "Cert2TcTmaSmem<16, 64> must fit in 64 KiB");
static_assert(sizeof(Cert2TcTmaSmem<32, 64>) <= 65536, "Cert2TcTmaSmem<32, 64> must fit in 64 KiB");
static_assert(sizeof(Cert2TcTmaSmem<64, 64>) <= 65536, "Cert2TcTmaSmem<64, 64> must fit in 64 KiB");

static std::atomic<int> g_last_screen_used_tma{0};

#if defined(__NVCC__) && defined(__CUDA_ARCH_LIST__)
constexpr bool cert2_nvcc_arch_list_has_sm120() {
    const int archs[] = {__CUDA_ARCH_LIST__};
    for (size_t i = 0; i < sizeof(archs) / sizeof(archs[0]); ++i) {
        if (archs[i] < 1200) return false;
    }
    return (sizeof(archs) / sizeof(archs[0])) > 0u;
}
#endif

inline int cert2_compiled_with_sm121_tma() {
#if defined(__NVCC__)
#if defined(__CUDA_ARCH_LIST__)
    return cert2_nvcc_arch_list_has_sm120() ? 1 : 0;
#elif defined(__CUDA_ARCH__)
    return (__CUDA_ARCH__ >= 1200) ? 1 : 0;
#else
    return 0;
#endif
#elif defined(__CUDA_ARCH__)
    return (__CUDA_ARCH__ >= 1200) ? 1 : 0;
#else
    return 1;
#endif
}

inline bool cert2_env_flag_enabled(const char* name, bool default_val = true) {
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

inline bool cert2_is_tma_enabled() {
    return cert2_env_flag_enabled("VLLM_NEMOCHONK_SM121_TMA", true)
        && cert2_env_flag_enabled("VLLM_NEMOCHONK_SM121_TMA_CERT2", true);
}

inline size_t cert2_query_tma_smem_bytes(int bm) {
    if (bm <= 16) return sizeof(Cert2TcTmaSmem<16, 64>);
    if (bm <= 32) return sizeof(Cert2TcTmaSmem<32, 64>);
    return sizeof(Cert2TcTmaSmem<64, 64>);
}

}  // namespace

#ifdef __CUDACC__

namespace {

constexpr int GROUP_K = 128;
constexpr int MAX_GROUPS = 64;  // K <= 8192 (NemoChonk K = 5632 -> G = 44 <= 48)
constexpr float kSubnormSlackF32 = 1.17549435e-38f;  // FLT_MIN = 2^-126

enum Cert2RowMode : int32_t {
    kCert2ModeInactive = -1,      // Padded dummy CUDAGraph slot (req_idx < 0 when is_draft != 0)
    kCert2ModeRawLogit = 0,       // Greedy (T <= 0) or min_p > 0
    kCert2ModeCoupledGumbel = 1,  // T > 0, min_p <= 0 with Philox4x32-10 Coupled Gumbel-Max
};

__device__ __forceinline__ int64_t cert2_read_idx(
    const void* idx_mapping,
    int idx_mapping_is_i32,
    int m
) {
    if (idx_mapping == nullptr) {
        return 0;
    }
    if (idx_mapping_is_i32 != 0) {
        return static_cast<int64_t>(
            static_cast<const int32_t*>(idx_mapping)[m]
        );
    }
    return static_cast<const int64_t*>(idx_mapping)[m];
}

__device__ __forceinline__ int64_t cert2_read_pos(
    const void* pos_gpu,
    int pos_is_i32,
    int m
) {
    if (pos_gpu == nullptr) {
        return 0;
    }
    if (pos_is_i32 != 0) {
        return static_cast<int64_t>(
            static_cast<const int32_t*>(pos_gpu)[m]
        );
    }
    return static_cast<const int64_t*>(pos_gpu)[m];
}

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

// Single 16B-aligned `ld.global.cs.v4.f32` metadata load (`11` loads/row at K=5632, G=44 = `-66.7%`
// metadata load instructions vs 3x unaligned scalar `ld.global.cs.f32`, `0` 32B sector straddles).
__device__ __forceinline__ float4 cert2_ld_stream_f32x4(const float4* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    float x, y, z, w;
    asm("ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];"
        : "=f"(x), "=f"(y), "=f"(z), "=f"(w)
        : "l"(ptr));
    return make_float4(x, y, z, w);
#elif defined(__CUDA_ARCH__)
    return __ldg(ptr);
#else
    return *ptr;
#endif
}

#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 1200)
__device__ __forceinline__ void sm121_cp_async_bulk_g2s(
    void* smem_dst,
    const void* gmem_src,
    uint32_t nbytes,
    uint64_t* mbar_smem
) {
    cp_async_bulk_g2s(smem_dst, gmem_src, nbytes, mbar_smem);
}

__device__ __forceinline__ void sm121_cp_async_bulk_g2s_evict_first(
    void* smem_dst,
    const void* gmem_src,
    uint32_t nbytes,
    uint64_t* mbar_smem
) {
    cp_async_bulk_g2s_evict_first(smem_dst, gmem_src, nbytes, mbar_smem);
}
#endif

__device__ __forceinline__ unsigned long long cert2_atomic_cas_u64(
    unsigned long long* addr,
    unsigned long long compare,
    unsigned long long val
) {
#if defined(__NVCC__)
    return atomicCAS(addr, compare, val);
#else
    unsigned long long old = *addr;
    if (old == compare) {
        *addr = val;
    }
    return old;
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
    float* __restrict__ rw_hat_norm,
    float4* __restrict__ wmeta4_out = nullptr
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
        const double err_bound = sqrt(sum_err2) + gamma_k * sqrt(sum_w2);
        const float rwe_f = __double2float_ru(err_bound);
        const float rwh_f = __double2float_ru(sqrt(sum_what2));
        if (s_w != nullptr) s_w[idx] = scale;
        if (rw_err != nullptr) rw_err[idx] = rwe_f;
        if (rw_hat_norm != nullptr) rw_hat_norm[idx] = rwh_f;
        if (wmeta4_out != nullptr) {
            wmeta4_out[idx] = make_float4(scale, rwe_f, rwh_f, 0.0f);
        }
    }
}

__global__ __launch_bounds__(256, 4) void cert2_pack_wmeta4_from_planar_kernel(
    const float* __restrict__ s_w,
    const float* __restrict__ rw_err,
    const float* __restrict__ rw_hat_norm,
    float4* __restrict__ wmeta4_out,
    size_t total_groups
) {
    const size_t idx =
        static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) +
        static_cast<size_t>(threadIdx.x);
    if (idx < total_groups) {
        wmeta4_out[idx] = make_float4(s_w[idx], rw_err[idx], rw_hat_norm[idx], 0.0f);
    }
}

// Multi-warp prologue (8 warps/CTA): quantizes BF16 activations via 64-bit `uint2` loads,
// initializes `local_lb_max[0..M-1] = -INFINITY`, optionally clears `packet_out[0..M] = 0`
// (eliminating `cert2_init_packet_header_kernel`), and precomputes per-row
// `(row_mode, row_temp, row_word_seed)` supporting direct `int32`/`int64` `idx_mapping`.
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
    const void* __restrict__ expanded_idx_mapping,
    const float* __restrict__ temp_gpu,
    const float* __restrict__ min_p_gpu,
    const int64_t* __restrict__ seeds_gpu,
    const void* __restrict__ pos_gpu,
    int max_num_reqs,
    int32_t* __restrict__ row_mode_out,
    float* __restrict__ row_temp_out,
    uint32_t* __restrict__ row_word_seed_out,
    int64_t* __restrict__ packet_out = nullptr,
    int idx_mapping_is_i32 = 0,
    int pos_is_i32 = 0,
    int is_draft = 0,
    float4* __restrict__ xmeta4_out = nullptr,
    int32_t* __restrict__ survivor_counts_to_zero = nullptr
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int m = blockIdx.y;
    const int g = blockIdx.x * 8 + warp;

    if (blockIdx.x == 0 && blockIdx.y == 0) {
        if (packet_out != nullptr) {
            for (int i = tid; i <= M; i += blockDim.x) {
                packet_out[i] = 0;
            }
        }
        if (survivor_counts_to_zero != nullptr) {
            for (int i = tid; i < M; i += blockDim.x) {
                survivor_counts_to_zero[i] = 0;
            }
        }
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
                if (expanded_idx_mapping != nullptr) {
                    const int64_t req_idx = cert2_read_idx(
                        expanded_idx_mapping, idx_mapping_is_i32, i
                    );
                    if (req_idx < 0 && is_draft != 0) {
                        mode = kCert2ModeInactive;
                    } else if (gumbel_avail && req_idx >= 0 && req_idx < max_num_reqs) {
                        t_val = temp_gpu[req_idx];
                        const float mp = min_p_gpu[req_idx];
                        if (t_val > 0.0f && !(mp > 0.0f)) {
                            mode = kCert2ModeCoupledGumbel;
                            wseed = cert2_randint64(
                                seeds_gpu[req_idx],
                                cert2_read_pos(pos_gpu, pos_is_i32, i)
                            );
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
    if (is_draft != 0 && expanded_idx_mapping != nullptr) {
        if (cert2_read_idx(expanded_idx_mapping, idx_mapping_is_i32, m) < 0) {
            const size_t base = static_cast<size_t>(m) * K + g * GROUP_K;
            reinterpret_cast<uint32_t*>(q_x + base)[lane] = 0u;
            if (lane == 0) {
                const size_t idx = static_cast<size_t>(m) * G + g;
                const float min_sc = __uint_as_float(0x04800000u);
                if (s_x != nullptr) s_x[idx] = min_sc;
                if (norm_x != nullptr) norm_x[idx] = 0.0f;
                if (norm_err_x != nullptr) norm_err_x[idx] = 0.0f;
                if (xmeta4_out != nullptr) {
                    xmeta4_out[idx] = make_float4(min_sc, 0.0f, 0.0f, 0.0f);
                }
            }
            return;
        }
    }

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
        const float nx_f = __fsqrt_ru(nx2);
        const float ne_f = __fsqrt_ru(ne2);
        if (s_x != nullptr) s_x[idx] = scale;
        if (norm_x != nullptr) norm_x[idx] = nx_f;
        if (norm_err_x != nullptr) norm_err_x[idx] = ne_f;
        if (xmeta4_out != nullptr) {
            xmeta4_out[idx] = make_float4(scale, nx_f, ne_f, 0.0f);
        }
    }
}

// Persistent 128-bit `int4` (`4x __dp4a`, 4 groups/warp) outward-rounded screening GEMV (`M <= 4`).
template <int BM, int MAX_G>
// `<4, 48>` is the only Wave-13D `wmeta4` instantiation whose register demand
// exceeds the 64-register cap of a 4-CTA/SM launch bound; it spills 8 B at 256
// threads.  Its grid is 144 blocks, i.e. one block per SM on GB10, so a
// 3-CTA/SM bound costs no occupancy and removes the spill.
__global__ __launch_bounds__(256, (BM == 1) ? 6 : ((BM == 4 || MAX_G > 48) ? 3 : 4))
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
    int vocab_start,
    const void* __restrict__ idx_mapping = nullptr,
    int idx_mapping_is_i32 = 0,
    int is_draft = 0,
    const float4* __restrict__ wmeta4 = nullptr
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
                int32_t mode = (row_mode_in != nullptr) ? row_mode_in[m0 + bm] : kCert2ModeRawLogit;
                if (is_draft != 0 && idx_mapping != nullptr) {
                    if (cert2_read_idx(idx_mapping, idx_mapping_is_i32, m0 + bm) < 0) {
                        mode = kCert2ModeInactive;
                    }
                }
                sm_mode[bm] = mode;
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
                if (wmeta4 != nullptr) {
                    const float4 wm = cert2_ld_stream_f32x4(wmeta4 + w_meta_base + g);
                    sw = wm.x;
                    rwe = wm.y;
                    rwh = wm.z;
                } else {
                    sw = cert2_ld_stream_f32(s_w + w_meta_base + g);
                    rwe = cert2_ld_stream_f32(rw_err + w_meta_base + g);
                    rwh = cert2_ld_stream_f32(rw_hat_norm + w_meta_base + g);
                }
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
                if (m0 + bm < M && sm_mode[bm] != kCert2ModeInactive) {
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
    int vocab_start,
    const void* __restrict__ idx_mapping = nullptr,
    int idx_mapping_is_i32 = 0,
    int is_draft = 0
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
        int32_t mode = (gm < M && row_mode_in != nullptr) ? row_mode_in[gm] : kCert2ModeRawLogit;
        if (gm < M && is_draft != 0 && idx_mapping != nullptr) {
            if (cert2_read_idx(idx_mapping, idx_mapping_is_i32, gm) < 0) {
                mode = kCert2ModeInactive;
            }
        }
        sm_mode[tid] = mode;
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

        if (gm0 < M && sm_mode[r0] != kCert2ModeInactive) {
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

        if (gm1 < M && sm_mode[r1] != kCert2ModeInactive) {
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
    const void* __restrict__ expanded_idx_mapping,
    const float* __restrict__ temp_gpu,
    const float* __restrict__ min_p_gpu,
    const int32_t* __restrict__ row_mode_in,
    int32_t* __restrict__ survivor_rows,
    int64_t* __restrict__ packet_out,
    int M,
    int N,
    int N_valid,
    int s_cap,
    int max_num_reqs,
    int lb_tp_size = 1,
    int idx_mapping_is_i32 = 0,
    int is_draft = 0
) {
    const int m = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M || i >= N_valid) return;

    const int64_t req_idx = cert2_read_idx(expanded_idx_mapping, idx_mapping_is_i32, m);
    if (req_idx < 0) {
        // Dummy padded CUDAGraph row (m >= actual_num_reqs): leave count_ptr[m] == 0,
        // NEVER poison packet_out[0] on draft batches!
        if (is_draft != 0) {
            return;
        }
        atomicExch(reinterpret_cast<int*>(packet_out), 1);
        return;
    }
    if (req_idx >= max_num_reqs) {
        atomicExch(reinterpret_cast<int*>(packet_out), 1);
        return;
    }
    const float T = temp_gpu[req_idx];
    float lb_star = global_lb_star[m];
    for (int r = 1; r < lb_tp_size; ++r) {
        lb_star = fmaxf(lb_star, global_lb_star[r * M + m]);
    }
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
    int s_cap,
    int is_draft = 0
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_in_cta = tid >> 5;
    const int lane = tid & 31;
    const int cta_slot0 = static_cast<int>(blockIdx.x) * 4;
    const int slot = cta_slot0 + warp_in_cta;
    const int m = static_cast<int>(blockIdx.y);
    if (m >= M || cta_slot0 >= s_cap) return;

    if (is_draft == 0 && *reinterpret_cast<const int*>(packet_out) != 0) return;
    const int raw_count = *reinterpret_cast<const int*>(packet_out + 1 + m);
    const int count = (is_draft != 0) ? min(max(raw_count, 0), s_cap) : raw_count;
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
    if (r == 0 && threadIdx.x == 0 && org_vocab_size > 0) {
        row_out[0] = -INFINITY;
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
        row_word_seed_buf,
        nullptr,
        0,
        0,
        0,
        nullptr,
        nullptr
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
                    ub_out, local_lb_max, M, N, N_valid, K, G, 0, vocab_start,
                    nullptr, 0, 0, nullptr
                );
            } else if (M == 2) {
                cert2_screen_gemv_v2_kernel<2, 48><<<192, 256, 0, st>>>(
                    q_w, s_w, rw_err, rw_hat_norm, q_x, s_x, norm_x, norm_err_x,
                    row_mode_buf, row_temp_buf, row_word_seed_buf,
                    ub_out, local_lb_max, M, N, N_valid, K, G, 0, vocab_start,
                    nullptr, 0, 0, nullptr
                );
            } else if (M == 3) {
                cert2_screen_gemv_v2_kernel<3, 48><<<192, 256, 0, st>>>(
                    q_w, s_w, rw_err, rw_hat_norm, q_x, s_x, norm_x, norm_err_x,
                    row_mode_buf, row_temp_buf, row_word_seed_buf,
                    ub_out, local_lb_max, M, N, N_valid, K, G, 0, vocab_start,
                    nullptr, 0, 0, nullptr
                );
            } else {
                cert2_screen_gemv_v2_kernel<4, 48><<<144, 256, 0, st>>>(
                    q_w, s_w, rw_err, rw_hat_norm, q_x, s_x, norm_x, norm_err_x,
                    row_mode_buf, row_temp_buf, row_word_seed_buf,
                    ub_out, local_lb_max, M, N, N_valid, K, G, 0, vocab_start,
                    nullptr, 0, 0, nullptr
                );
            }
        } else {
            if (M == 1) {
                cert2_screen_gemv_v2_kernel<1, 64><<<288, 256, 0, st>>>(
                    q_w, s_w, rw_err, rw_hat_norm, q_x, s_x, norm_x, norm_err_x,
                    row_mode_buf, row_temp_buf, row_word_seed_buf,
                    ub_out, local_lb_max, M, N, N_valid, K, G, 0, vocab_start,
                    nullptr, 0, 0, nullptr
                );
            } else if (M == 2) {
                cert2_screen_gemv_v2_kernel<2, 64><<<192, 256, 0, st>>>(
                    q_w, s_w, rw_err, rw_hat_norm, q_x, s_x, norm_x, norm_err_x,
                    row_mode_buf, row_temp_buf, row_word_seed_buf,
                    ub_out, local_lb_max, M, N, N_valid, K, G, 0, vocab_start,
                    nullptr, 0, 0, nullptr
                );
            } else if (M == 3) {
                cert2_screen_gemv_v2_kernel<3, 64><<<144, 256, 0, st>>>(
                    q_w, s_w, rw_err, rw_hat_norm, q_x, s_x, norm_x, norm_err_x,
                    row_mode_buf, row_temp_buf, row_word_seed_buf,
                    ub_out, local_lb_max, M, N, N_valid, K, G, 0, vocab_start,
                    nullptr, 0, 0, nullptr
                );
            } else {
                cert2_screen_gemv_v2_kernel<4, 64><<<144, 256, 0, st>>>(
                    q_w, s_w, rw_err, rw_hat_norm, q_x, s_x, norm_x, norm_err_x,
                    row_mode_buf, row_temp_buf, row_word_seed_buf,
                    ub_out, local_lb_max, M, N, N_valid, K, G, 0, vocab_start,
                    nullptr, 0, 0, nullptr
                );
            }
        }
    } else if (M <= 16) {
        // `5 <= M <= 16`: SM121 Tensor-Core `m16n8k32` `s8` (`BM=16, BN=64, BK=128`, 24.9 KiB/CTA -> 3 CTAs/SM).
        const int n_tiles = (N_valid + 63) / 64;
        cert2_screen_tc_s8_kernel<16, 64><<<dim3(n_tiles, 1), 256, 0, st>>>(
            q_w, s_w, rw_err, rw_hat_norm, q_x, s_x, norm_x, norm_err_x,
            row_mode_buf, row_temp_buf, row_word_seed_buf,
            ub_out, local_lb_max, M, N, N_valid, K, G, vocab_start,
            nullptr, 0, 0
        );
    } else if (M <= 32) {
        // `17 <= M <= 32`: SM121 Tensor-Core `m16n8k32` `s8` (`BM=32, BN=64, BK=128`, 30.1 KiB/CTA -> 3 CTAs/SM).
        const int n_tiles = (N_valid + 63) / 64;
        cert2_screen_tc_s8_kernel<32, 64><<<dim3(n_tiles, 1), 256, 0, st>>>(
            q_w, s_w, rw_err, rw_hat_norm, q_x, s_x, norm_x, norm_err_x,
            row_mode_buf, row_temp_buf, row_word_seed_buf,
            ub_out, local_lb_max, M, N, N_valid, K, G, vocab_start,
            nullptr, 0, 0
        );
    } else {
        // `33 <= M <= 64` (and safe grid-Y generalization above 64):
        // SM121 Tensor-Core `m16n8k32` `s8` (`BM=64, BN=64, BK=128`, 39.5 KiB/CTA -> 2 CTAs/SM).
        const int n_tiles = (N_valid + 63) / 64;
        const int m_tiles = (M + 63) / 64;
        cert2_screen_tc_s8_kernel<64, 64><<<dim3(n_tiles, m_tiles), 256, 0, st>>>(
            q_w, s_w, rw_err, rw_hat_norm, q_x, s_x, norm_x, norm_err_x,
            row_mode_buf, row_temp_buf, row_word_seed_buf,
            ub_out, local_lb_max, M, N, N_valid, K, G, vocab_start,
            nullptr, 0, 0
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
        max_num_reqs,
        1,
        0,
        0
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
        s_cap,
        0
    );
    return static_cast<int>(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// ABI v3 (Track 10B-2 + Frontier 11A):
// - Single-launch `M <= 4` inline activation group quantize + `4x __dp4a` screen
//   + last-CTA `local_lb_max` reduction + `packet_out[0..M] = 0` clear
// - Per-row fused `cert2_reset_and_scatter_survivors_kernel` (`grid = max(M, prev_m)`)
// - Capture-safe draft `cert2_scatter_survivors_v3_kernel` & `cert2_packet_argmax_v3_kernel`
// - Step `0` sample extractor & `mtp_advance_step_kernel<IS_POST_PREFILL>`
// ---------------------------------------------------------------------------

template <int BM, int MAX_G>
__global__ __launch_bounds__(256, 3)
void cert2_screen_gemv_inline_quant_v3_kernel(
    const uint16_t* __restrict__ x_bf16,
    const int8_t* __restrict__ q_w,
    const float* __restrict__ s_w,
    const float* __restrict__ rw_err,
    const float* __restrict__ rw_hat_norm,
    float* __restrict__ ub_out,
    float* __restrict__ local_lb_max,
    float* __restrict__ cta_lb_buf,
    int32_t* __restrict__ cta_arrival_cnt,
    int64_t* __restrict__ packet_out,
    const void* __restrict__ idx_mapping,
    int idx_mapping_is_i32,
    const float* __restrict__ temp_gpu,
    const float* __restrict__ min_p_gpu,
    const int64_t* __restrict__ seeds_gpu,
    const void* __restrict__ pos_gpu,
    int pos_is_i32,
    int32_t* __restrict__ row_mode_out,
    int M,
    int N,
    int N_valid,
    int K,
    int G,
    int vocab_start,
    int max_num_reqs,
    int is_draft,
    const float4* __restrict__ wmeta4 = nullptr,
    int32_t* __restrict__ survivor_counts_to_zero = nullptr
) {
    __shared__ __align__(16) int4 sm_qx[BM][MAX_G * 8];
    __shared__ float sm_sx[BM][MAX_G];
    __shared__ float sm_nx[BM][MAX_G];
    __shared__ float sm_ne[BM][MAX_G];
    __shared__ int32_t sm_mode[BM];
    __shared__ float sm_temp[BM];
    __shared__ uint32_t sm_wseed[BM];
    __shared__ float sm_lb_warp[8][BM];
    __shared__ int sm_is_last_cta;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int sub_g = lane >> 3;
    const int sub_l = lane & 7;

    if (blockIdx.x == 0 && packet_out != nullptr) {
        for (int i = tid; i <= M; i += 256) {
            packet_out[i] = 0;
        }
    }
    if (blockIdx.x == 0 && survivor_counts_to_zero != nullptr) {
        for (int i = tid; i < M; i += 256) {
            survivor_counts_to_zero[i] = 0;
        }
    }

    const bool gumbel_avail = (
        idx_mapping != nullptr
        && temp_gpu != nullptr
        && min_p_gpu != nullptr
        && seeds_gpu != nullptr
        && pos_gpu != nullptr
        && max_num_reqs > 0
    );

    #pragma unroll
    for (int bm = 0; bm < BM; ++bm) {
        if (bm < M) {
            int32_t mode = kCert2ModeRawLogit;
            float t_val = 0.0f;
            uint32_t wseed = 0u;
            if (idx_mapping != nullptr) {
                const int64_t req_idx = cert2_read_idx(idx_mapping, idx_mapping_is_i32, bm);
                if (req_idx < 0 && is_draft != 0) {
                    mode = kCert2ModeInactive;
                } else if (gumbel_avail && req_idx >= 0 && req_idx < max_num_reqs) {
                    t_val = temp_gpu[req_idx];
                    const float mp = min_p_gpu[req_idx];
                    if (t_val > 0.0f && !(mp > 0.0f)) {
                        mode = kCert2ModeCoupledGumbel;
                        wseed = cert2_randint64(
                            seeds_gpu[req_idx],
                            cert2_read_pos(pos_gpu, pos_is_i32, bm)
                        );
                    }
                }
            }
            if (tid == 0) {
                sm_mode[bm] = mode;
                sm_temp[bm] = t_val;
                sm_wseed[bm] = wseed;
                if (blockIdx.x == 0 && row_mode_out != nullptr) {
                    row_mode_out[bm] = mode;
                }
            }

            if (mode != kCert2ModeInactive) {
                uint32_t* sm_qx_u32 = reinterpret_cast<uint32_t*>(sm_qx[bm]);
                for (int g = warp; g < G; g += 8) {
                    const size_t base = static_cast<size_t>(bm) * K + g * GROUP_K;
                    const uint2 raw2 = __ldg(
                        reinterpret_cast<const uint2*>(x_bf16 + base) + lane
                    );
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
                        const int8_t q = quant_i8_rn(vals[j], scale);
                        q4[j] = q;
                        const float x_hat = scale * static_cast<float>(q);
                        const float e_hi = fmaxf(
                            __fsub_ru(vals[j], x_hat), __fsub_ru(x_hat, vals[j])
                        );
                        nx2 = __fadd_ru(nx2, __fmul_ru(vals[j], vals[j]));
                        ne2 = __fadd_ru(ne2, __fmul_ru(e_hi, e_hi));
                    }

                    const uint32_t packed_q =
                        (static_cast<uint32_t>(static_cast<uint8_t>(q4[0]))) |
                        (static_cast<uint32_t>(static_cast<uint8_t>(q4[1])) << 8) |
                        (static_cast<uint32_t>(static_cast<uint8_t>(q4[2])) << 16) |
                        (static_cast<uint32_t>(static_cast<uint8_t>(q4[3])) << 24);
                    sm_qx_u32[g * 32 + lane] = packed_q;

                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        const float other_nx2 = __shfl_down_sync(~0u, nx2, off);
                        const float other_ne2 = __shfl_down_sync(~0u, ne2, off);
                        nx2 = __fadd_ru(nx2, other_nx2);
                        ne2 = __fadd_ru(ne2, other_ne2);
                    }
                    if (lane == 0) {
                        sm_sx[bm][g] = scale;
                        sm_nx[bm][g] = __fsqrt_ru(nx2);
                        sm_ne[bm][g] = __fsqrt_ru(ne2);
                    }
                }
            } else {
                for (int idx = tid; idx < G * 8; idx += 256) {
                    sm_qx[bm][idx] = make_int4(0, 0, 0, 0);
                }
                for (int g = tid; g < G; g += 256) {
                    sm_sx[bm][g] = __uint_as_float(0x04800000u);
                    sm_nx[bm][g] = 0.0f;
                    sm_ne[bm][g] = 0.0f;
                }
            }
        }
    }
    __syncthreads();

    float warp_best_lb[BM];
    #pragma unroll
    for (int bm = 0; bm < BM; ++bm) {
        warp_best_lb[bm] = -INFINITY;
    }

    for (int row = static_cast<int>(blockIdx.x) * 8 + warp; row < N_valid; row += static_cast<int>(gridDim.x) * 8) {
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
            const int4 w16 = g_ok
                ? cert2_ld_stream_i4(w_row + g_base * 8 + lane)
                : make_int4(0, 0, 0, 0);

            float sw = 0.0f, rwe = 0.0f, rwh = 0.0f;
            if (sub_l == 0 && g_ok) {
                if (wmeta4 != nullptr) {
                    const float4 wm = cert2_ld_stream_f32x4(wmeta4 + w_meta_base + g);
                    sw = wm.x;
                    rwe = wm.y;
                    rwh = wm.z;
                } else {
                    sw = cert2_ld_stream_f32(s_w + w_meta_base + g);
                    rwe = cert2_ld_stream_f32(rw_err + w_meta_base + g);
                    rwh = cert2_ld_stream_f32(rw_hat_norm + w_meta_base + g);
                }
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
                if (bm < M && sm_mode[bm] != kCert2ModeInactive) {
                    float u_fin = __fadd_ru(ub_part[bm], kSubnormSlackF32);
                    float l_fin = __fsub_rd(lb_part[bm], kSubnormSlackF32);
                    if (sm_mode[bm] == kCert2ModeCoupledGumbel) {
                        const uint32_t word = cert2_randint32(sm_wseed[bm], vocab_start + row);
                        const float g_noise = cert2_gumbel_noise_f32(word);
                        u_fin = cert2_coupled_gumbel_hi(u_fin, sm_temp[bm], g_noise);
                        l_fin = cert2_coupled_gumbel_lo(l_fin, sm_temp[bm], g_noise);
                    }
                    ub_out[static_cast<size_t>(bm) * N + row] = u_fin;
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

    if (warp == 0 && lane < BM) {
        float best = -INFINITY;
        if (lane < M && sm_mode[lane] != kCert2ModeInactive) {
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                best = fmaxf(best, sm_lb_warp[w][lane]);
            }
        }
        cta_lb_buf[static_cast<int>(blockIdx.x) * BM + lane] = best;
    }
    __syncthreads();

    if (tid == 0) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        asm volatile("membar.gl;\n" ::: "memory");
#endif
        const int arrived = atomicAdd(reinterpret_cast<int*>(cta_arrival_cnt), 1) + 1;
        sm_is_last_cta = (arrived == static_cast<int>(gridDim.x)) ? 1 : 0;
    }
    __syncthreads();

    if (sm_is_last_cta != 0) {
        if (warp < BM && warp < M) {
            float best = -INFINITY;
            if (sm_mode[warp] != kCert2ModeInactive) {
                const int n_ctas = static_cast<int>(gridDim.x);
                for (int c = lane; c < n_ctas; c += 32) {
                    best = fmaxf(best, cta_lb_buf[c * BM + warp]);
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    best = fmaxf(best, __shfl_down_sync(~0u, best, off));
                }
            }
            if (lane == 0) {
                local_lb_max[warp] = best;
            }
        }
        __syncthreads();
        if (tid == 0) {
            *cta_arrival_cnt = 0;
        }
    }
}

// Capture-safe per-row draft/target survivor scatter (`grid = M`, `block = 256`).
// On `is_draft != 0`: skips dummy rows (`req_idx < 0`), clamps `eff_count = min(max(cnt, 0), s_cap)`
// without early-returning on `*pkt != 0`, and writes `row_out[0] = 0.0f` if a valid row ever had
// `0` total survivors across all ranks so `gumbel_sample` softmax is never `NaN`.
__global__ __launch_bounds__(256, 2) void cert2_scatter_survivors_v3_kernel(
    const int64_t* __restrict__ gathered_packets,
    float* __restrict__ logits_out,
    const void* __restrict__ idx_mapping,
    int idx_mapping_is_i32,
    int tp_size,
    int M,
    int org_vocab_size,
    int s_cap,
    int is_draft
) {
    const int m = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (m >= M) return;

    if (is_draft != 0 && idx_mapping != nullptr) {
        if (cert2_read_idx(idx_mapping, idx_mapping_is_i32, m) < 0) {
            return;
        }
    }

    const size_t pkt_stride = static_cast<size_t>(1 + M + M * s_cap);
    float* row_out = logits_out + static_cast<size_t>(m) * org_vocab_size;
    int total_scattered = 0;

    for (int r = 0; r < tp_size; ++r) {
        const int64_t* pkt = gathered_packets + static_cast<size_t>(r) * pkt_stride;
        int count = *reinterpret_cast<const int*>(pkt + 1 + m);
        if (count < 0) count = 0;
        if (count > s_cap) count = s_cap;
        total_scattered += count;

        const int64_t* payload = pkt + 1 + M + static_cast<size_t>(m) * s_cap;
        for (int s = tid; s < count; s += 256) {
            const uint64_t entry = static_cast<uint64_t>(payload[s]);
            const uint32_t gid = static_cast<uint32_t>(entry & 0xFFFFFFFFull);
            const uint32_t val_bits = static_cast<uint32_t>(entry >> 32);
            if (gid < static_cast<uint32_t>(org_vocab_size)) {
                row_out[gid] = __uint_as_float(val_bits);
            }
        }
    }

    if (is_draft != 0 && total_scattered == 0 && tid == 0 && org_vocab_size > 0) {
        row_out[0] = 0.0f;
    }
}

// Track 10B-2 fused per-row sparse survivor reset + checked/draft scatter (`grid = max(M, prev_m)`):
// CTA `m` resets `prev_gathered_packets` survivors in row `m < prev_m` back to `-INFINITY`,
// synchronizes intra-CTA, and scatters `gathered_packets` survivors into row `m < M` in 1 launch!
__global__ __launch_bounds__(256, 2) void cert2_reset_and_scatter_survivors_kernel(
    const int64_t* __restrict__ prev_gathered_packets,
    int prev_tp_size,
    int prev_m,
    int prev_s_cap,
    const int64_t* __restrict__ gathered_packets,
    float* __restrict__ logits_buf,
    int32_t* __restrict__ any_overflow_out,
    const void* __restrict__ idx_mapping,
    int idx_mapping_is_i32,
    int tp_size,
    int M,
    int org_vocab_size,
    int s_cap,
    int is_draft
) {
    const int m = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int max_m = (M > prev_m) ? M : prev_m;
    if (m >= max_m) return;

    float* row_out = logits_buf + static_cast<size_t>(m) * org_vocab_size;

    // Phase 1: Sparse reset of previous call's survivor indices on row `m < prev_m`.
    if (prev_gathered_packets != nullptr && m < prev_m && prev_tp_size > 0 && prev_s_cap > 0) {
        const size_t prev_stride = static_cast<size_t>(1 + prev_m + prev_m * prev_s_cap);
        for (int r = 0; r < prev_tp_size; ++r) {
            const int64_t* prev_pkt = prev_gathered_packets + static_cast<size_t>(r) * prev_stride;
            int cnt = *reinterpret_cast<const int*>(prev_pkt + 1 + m);
            if (cnt < 0) cnt = 0;
            if (cnt > prev_s_cap) cnt = prev_s_cap;
            const int64_t* prev_payload = prev_pkt + 1 + prev_m + static_cast<size_t>(m) * prev_s_cap;
            for (int s = tid; s < cnt; s += 256) {
                const uint64_t entry = static_cast<uint64_t>(prev_payload[s]);
                const uint32_t gid = static_cast<uint32_t>(entry & 0xFFFFFFFFull);
                if (gid < static_cast<uint32_t>(org_vocab_size)) {
                    row_out[gid] = -INFINITY;
                }
            }
        }
        if (tid == 0 && org_vocab_size > 0) {
            row_out[0] = -INFINITY;
        }
    }
    if (m >= M) {
        return;
    }
    __syncthreads();

    const size_t pkt_stride = static_cast<size_t>(1 + M + M * s_cap);

    // Phase 2A: Target verification (`is_draft == 0`) — full device overflow check across all ranks & rows.
    if (is_draft == 0) {
        __shared__ int sm_ovf;
        if (tid == 0) {
            sm_ovf = 0;
        }
        __syncthreads();

        int local_bad = 0;
        for (int r_chk = tid; r_chk < tp_size; r_chk += 256) {
            const int64_t* p_chk = gathered_packets + static_cast<size_t>(r_chk) * pkt_stride;
            if (*reinterpret_cast<const int*>(p_chk) != 0) {
                local_bad = 1;
            }
        }
        for (int m_chk = tid; m_chk < M; m_chk += 256) {
            int total_m = 0;
            for (int r_chk = 0; r_chk < tp_size; ++r_chk) {
                const int64_t* p_chk = gathered_packets + static_cast<size_t>(r_chk) * pkt_stride;
                const int cnt = *reinterpret_cast<const int*>(p_chk + 1 + m_chk);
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

        if (m == 0 && tid == 0 && any_overflow_out != nullptr) {
            *any_overflow_out = sm_ovf;
        }
        if (sm_ovf != 0) {
            return;
        }

        for (int r = 0; r < tp_size; ++r) {
            const int64_t* pkt = gathered_packets + static_cast<size_t>(r) * pkt_stride;
            int count = *reinterpret_cast<const int*>(pkt + 1 + m);
            if (count > s_cap) count = s_cap;
            const int64_t* payload = pkt + 1 + M + static_cast<size_t>(m) * s_cap;
            for (int s = tid; s < count; s += 256) {
                const uint64_t entry = static_cast<uint64_t>(payload[s]);
                const uint32_t gid = static_cast<uint32_t>(entry & 0xFFFFFFFFull);
                const uint32_t val_bits = static_cast<uint32_t>(entry >> 32);
                if (gid < static_cast<uint32_t>(org_vocab_size)) {
                    row_out[gid] = __uint_as_float(val_bits);
                }
            }
        }
        return;
    }

    // Phase 2B: Draft speculation (`is_draft != 0`) — capture-safe clamped scatter.
    if (idx_mapping != nullptr && cert2_read_idx(idx_mapping, idx_mapping_is_i32, m) < 0) {
        return;
    }
    int total_scattered = 0;
    for (int r = 0; r < tp_size; ++r) {
        const int64_t* pkt = gathered_packets + static_cast<size_t>(r) * pkt_stride;
        int count = *reinterpret_cast<const int*>(pkt + 1 + m);
        if (count < 0) count = 0;
        if (count > s_cap) count = s_cap;
        total_scattered += count;
        const int64_t* payload = pkt + 1 + M + static_cast<size_t>(m) * s_cap;
        for (int s = tid; s < count; s += 256) {
            const uint64_t entry = static_cast<uint64_t>(payload[s]);
            const uint32_t gid = static_cast<uint32_t>(entry & 0xFFFFFFFFull);
            const uint32_t val_bits = static_cast<uint32_t>(entry >> 32);
            if (gid < static_cast<uint32_t>(org_vocab_size)) {
                row_out[gid] = __uint_as_float(val_bits);
            }
        }
    }
    if (total_scattered == 0 && tid == 0 && org_vocab_size > 0) {
        row_out[0] = 0.0f;
    }
}

// Capture-safe `greedy_fast=True` argmax over gathered `CERT=2` packets (`is_draft != 0` supported).
// When `is_draft != 0`: clamps `eff_count = min(max(cnt, 0), s_cap)` without aborting on `*pkt != 0`,
// and emits `argmax_out[m] = 0` (`max_logit_out[m] = 0.0f`) whenever `req_idx < 0` (dummy CUDAGraph slot)
// or `0` total survivors so step `s+1`'s `VocabParallelEmbedding` never sees `-1`.
__global__ __launch_bounds__(256, 2) void cert2_packet_argmax_v3_kernel(
    const int64_t* __restrict__ gathered_packets,
    const void* __restrict__ idx_mapping,
    int idx_mapping_is_i32,
    int64_t* __restrict__ argmax_out,
    float* __restrict__ max_logit_out,
    int32_t* __restrict__ any_overflow_out,
    int tp_size,
    int M,
    int org_vocab_size,
    int s_cap,
    int is_draft
) {
    if (blockIdx.x != 0) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const size_t pkt_stride = static_cast<size_t>(1 + M + M * s_cap);

    __shared__ int sm_ovf;
    __shared__ float sm_val[8];
    __shared__ uint32_t sm_gid[8];

    if (tid == 0) {
        int ovf = 0;
        if (is_draft == 0) {
            for (int r = 0; r < tp_size; ++r) {
                const int64_t* pkt = gathered_packets + static_cast<size_t>(r) * pkt_stride;
                if (*reinterpret_cast<const int*>(pkt) != 0) {
                    ovf = 1;
                    break;
                }
            }
        }
        sm_ovf = ovf;
    }
    __syncthreads();

    if (sm_ovf != 0) {
        for (int m = tid; m < M; m += 256) {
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
        const bool dummy_row = (
            is_draft != 0
            && idx_mapping != nullptr
            && cert2_read_idx(idx_mapping, idx_mapping_is_i32, m) < 0
        );
        if (dummy_row) {
            if (tid == 0) {
                argmax_out[m] = 0;
                if (max_logit_out != nullptr) {
                    max_logit_out[m] = 0.0f;
                }
            }
            __syncthreads();
            continue;
        }

        float best_val = -INFINITY;
        uint32_t best_gid = 0xFFFFFFFFu;
        bool bad_count = false;

        for (int r = 0; r < tp_size; ++r) {
            const int64_t* pkt = gathered_packets + static_cast<size_t>(r) * pkt_stride;
            const int raw_count = *reinterpret_cast<const int*>(pkt + 1 + m);
            int count = raw_count;
            if (is_draft != 0) {
                count = min(max(raw_count, 0), s_cap);
            } else if (raw_count < 0 || raw_count > s_cap) {
                bad_count = true;
                break;
            }
            const int64_t* payload = pkt + 1 + M + static_cast<size_t>(m) * s_cap;
            for (int s = tid; s < count; s += 256) {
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
                    if (is_draft != 0) {
                        argmax_out[m] = 0;
                        if (max_logit_out != nullptr) {
                            max_logit_out[m] = 0.0f;
                        }
                    } else {
                        any_invalid_row = 1;
                        argmax_out[m] = -1;
                        if (max_logit_out != nullptr) {
                            max_logit_out[m] = -INFINITY;
                        }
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
        *any_overflow_out = (is_draft != 0) ? 0 : any_invalid_row;
    }
}

// Step 0 post-forward sample extractor for `G_mega`: gathers `last_hidden_states[last_token_indices[m]]`
// into `[B_pad, H]` `sample_hs_out` via 128-bit `uint4`, saves `saved_base_positions_out[m]`,
// and prepares `sample_src_positions_out[m] = base_pos + 1` before step 0 `CERT=2` + `gumbel_sample`.
__global__ __launch_bounds__(256, 4) void cert2_extract_step0_sample_inputs_kernel(
    const uint16_t* __restrict__ last_hidden_states,
    const int32_t* __restrict__ idx_mapping,
    const int64_t* __restrict__ last_token_indices,
    const int64_t* __restrict__ positions,
    uint16_t* __restrict__ sample_hs_out,
    int64_t* __restrict__ sample_src_positions_out,
    int64_t* __restrict__ saved_base_positions_out,
    int B_pad,
    int H
) {
    const int m = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (m >= B_pad) return;

    const int32_t req_idx = (idx_mapping != nullptr) ? idx_mapping[m] : m;
    const bool valid_req = (req_idx >= 0);
    const int64_t src_row = valid_req ? last_token_indices[m] : 0;

    if (sample_hs_out != nullptr && last_hidden_states != nullptr && H > 0) {
        const uint16_t* src_ptr = last_hidden_states + src_row * H;
        uint16_t* dst_ptr = sample_hs_out + static_cast<int64_t>(m) * H;
        if (
            (H & 7) == 0
            && (reinterpret_cast<uintptr_t>(src_ptr) & 15u) == 0u
            && (reinterpret_cast<uintptr_t>(dst_ptr) & 15u) == 0u
        ) {
            const uint4* src_v4 = reinterpret_cast<const uint4*>(src_ptr);
            uint4* dst_v4 = reinterpret_cast<uint4*>(dst_ptr);
            const int n_vec = H >> 3;
            for (int v = tid; v < n_vec; v += 256) {
                dst_v4[v] = valid_req ? src_v4[v] : make_uint4(0u, 0u, 0u, 0u);
            }
        } else {
            for (int c = tid; c < H; c += 256) {
                dst_ptr[c] = valid_req ? src_ptr[c] : static_cast<uint16_t>(0u);
            }
        }
    }

    if (tid == 0) {
        const int64_t base_pos = (valid_req && positions != nullptr) ? positions[src_row] : 0;
        if (saved_base_positions_out != nullptr) {
            saved_base_positions_out[m] = base_pos;
        }
        if (sample_src_positions_out != nullptr) {
            sample_src_positions_out[m] = valid_req ? (base_pos + 1) : 0;
        }
    }
}

__device__ __forceinline__ void mtp_advance_step_row_impl(
    bool is_post_prefill,
    int m,
    int tid,
    int64_t base_pos,
    bool* sm_in_bounds_ptr,
    const int64_t* __restrict__ sampled_tokens,
    const int32_t* __restrict__ idx_mapping,
    const int64_t* __restrict__ last_token_indices,
    const uint16_t* __restrict__ src_hidden_states,
    int src_hs_is_compact,
    void* __restrict__ draft_tokens,
    int draft_tokens_stride0,
    int draft_tokens_is_i32,
    int step_s,
    int write_next_step,
    int32_t* __restrict__ next_input_ids,
    uint16_t* __restrict__ next_hidden_states,
    int64_t* __restrict__ positions,
    int64_t* __restrict__ sample_src_positions,
    int32_t* __restrict__ seq_lens,
    int32_t* __restrict__ indexer_decode_seq_lens,
    int indexer_width,
    int32_t* __restrict__ query_start_loc,
    int64_t* __restrict__ current_draft_step_gpu,
    const int64_t* __restrict__ block_table_ptrs,
    const int64_t* __restrict__ block_table_strides,
    const int32_t* __restrict__ num_blocks_gpu,
    int num_blocks_stride0,
    const int32_t* __restrict__ kernel_block_sizes,
    const uint8_t* __restrict__ slot_mapping_enabled,
    const uint8_t* __restrict__ slot_mapping_circular,
    int64_t* __restrict__ decode_slot_mappings,
    int64_t slot_mappings_stride0,
    int B_pad,
    int H,
    int max_model_len,
    int num_kv_groups,
    int advance_positions
) {
    const int32_t req_idx = idx_mapping[m];
    const bool valid_req = (req_idx >= 0);
    const int64_t tok = (valid_req && sampled_tokens != nullptr) ? sampled_tokens[m] : 0;

    // 1. Record draft_tokens[m, step_s] for active requests:
    if (tid == 0 && valid_req && draft_tokens != nullptr) {
        if (draft_tokens_is_i32 != 0) {
            static_cast<int32_t*>(draft_tokens)[m * draft_tokens_stride0 + step_s] =
                static_cast<int32_t>(tok);
        } else {
            static_cast<int64_t*>(draft_tokens)[m * draft_tokens_stride0 + step_s] = tok;
        }
    }
    if (write_next_step == 0) {
        return;
    }

    // 2. Vectorized 128-bit feedback hidden_states copy ([H=5632] BF16 = 704 x uint4):
    if (src_hidden_states != nullptr && next_hidden_states != nullptr && H > 0) {
        const int64_t src_row = (is_post_prefill && src_hs_is_compact == 0)
            ? (valid_req ? last_token_indices[m] : 0)
            : static_cast<int64_t>(m);
        const uint16_t* src_ptr = src_hidden_states + src_row * H;
        uint16_t* dst_ptr = next_hidden_states + static_cast<int64_t>(m) * H;
        if (
            (H & 7) == 0
            && (reinterpret_cast<uintptr_t>(src_ptr) & 15u) == 0u
            && (reinterpret_cast<uintptr_t>(dst_ptr) & 15u) == 0u
        ) {
            const uint4* src_v4 = reinterpret_cast<const uint4*>(src_ptr);
            uint4* dst_v4 = reinterpret_cast<uint4*>(dst_ptr);
            const int n_vec = H >> 3;
            for (int v = tid; v < n_vec; v += 256) {
                dst_v4[v] = valid_req ? src_v4[v] : make_uint4(0u, 0u, 0u, 0u);
            }
        } else {
            for (int c = tid; c < H; c += 256) {
                dst_ptr[c] = valid_req ? src_ptr[c] : static_cast<uint16_t>(0u);
            }
        }
    }

    // 3. Advance positions, sample_src_positions, seq_lens, query_start_loc, & current_draft_step:
    if (tid == 0) {
        if (m == 0 && current_draft_step_gpu != nullptr) {
            *current_draft_step_gpu = static_cast<int64_t>(step_s + 1);
        }
        if (is_post_prefill && query_start_loc != nullptr) {
            query_start_loc[m] = m;
            if (m == B_pad - 1) {
                query_start_loc[B_pad] = B_pad;
            }
        }
        if (next_input_ids != nullptr) {
            next_input_ids[m] = valid_req ? static_cast<int32_t>(tok) : 0;
        }

        const int64_t next_pos = (valid_req && advance_positions != 0) ? (base_pos + 1) : base_pos;
        const bool in_bounds = valid_req && (next_pos >= 0) && (next_pos < max_model_len);
        *sm_in_bounds_ptr = in_bounds;

        if (!valid_req) {
            if (positions != nullptr) positions[m] = 0;
            if (sample_src_positions != nullptr) sample_src_positions[m] = 0;
            if (seq_lens != nullptr) seq_lens[m] = 0;
        } else {
            if (positions != nullptr) {
                positions[m] = in_bounds ? next_pos : static_cast<int64_t>(max_model_len - 1);
            }
            if (sample_src_positions != nullptr) {
                sample_src_positions[m] = (advance_positions != 0) ? (next_pos + 1) : (base_pos + 1);
            }
            if (seq_lens != nullptr) {
                int32_t next_sl = (advance_positions != 0) ? (seq_lens[m] + 1) : seq_lens[m];
                if (next_sl > max_model_len) next_sl = max_model_len;
                seq_lens[m] = next_sl;
            }
        }

        if (indexer_decode_seq_lens != nullptr && indexer_width > 0 && seq_lens != nullptr) {
            const int32_t sl_val = seq_lens[m];
            for (int w = 0; w < indexer_width; ++w) {
                const int32_t v = valid_req ? (sl_val + w + (1 - indexer_width)) : 0;
                indexer_decode_seq_lens[m * indexer_width + w] = (v > 0) ? v : 0;
            }
        }
    }
    __syncthreads();

    // 4. Multi-group KV block-table slot resolution (Group 0: SparseMQA, Group 1: Indexer):
    if (tid < num_kv_groups && decode_slot_mappings != nullptr) {
        int64_t slot = -1;  // PAD_SLOT_ID
        if (valid_req && slot_mapping_enabled[tid] != 0u) {
            const int64_t pos_m = positions[m];
            const int32_t kbs = kernel_block_sizes[tid];
            const bool circ = (slot_mapping_circular[tid] != 0u);
            const int64_t blk_idx = circ ? 0 : (pos_m / kbs);
            const int64_t blk_off = pos_m % kbs;
            const int32_t n_blks = num_blocks_gpu[tid * num_blocks_stride0 + req_idx];
            if (*sm_in_bounds_ptr && blk_idx >= 0 && blk_idx < n_blks) {
                const int32_t* bt = reinterpret_cast<const int32_t*>(
                    static_cast<uintptr_t>(block_table_ptrs[tid])
                );
                const int32_t phys_blk = bt[req_idx * block_table_strides[tid] + blk_idx];
                slot = static_cast<int64_t>(phys_blk) * kbs + blk_off;
            }
        }
        decode_slot_mappings[tid * slot_mappings_stride0 + m] = slot;
    }
}

template <bool IS_POST_PREFILL>
__global__ __launch_bounds__(256, 4) void mtp_advance_step_kernel(
    const int64_t* __restrict__ sampled_tokens,
    const int32_t* __restrict__ idx_mapping,
    const int64_t* __restrict__ last_token_indices,
    const uint16_t* __restrict__ src_hidden_states,
    int src_hs_is_compact,
    const int64_t* __restrict__ src_positions,
    void* __restrict__ draft_tokens,
    int draft_tokens_stride0,
    int draft_tokens_is_i32,
    int step_s,
    int write_next_step,
    int32_t* __restrict__ next_input_ids,
    uint16_t* __restrict__ next_hidden_states,
    int64_t* __restrict__ positions,
    int64_t* __restrict__ sample_src_positions,
    int32_t* __restrict__ seq_lens,
    int32_t* __restrict__ indexer_decode_seq_lens,
    int indexer_width,
    int32_t* __restrict__ query_start_loc,
    int64_t* __restrict__ current_draft_step_gpu,
    const int64_t* __restrict__ block_table_ptrs,
    const int64_t* __restrict__ block_table_strides,
    const int32_t* __restrict__ num_blocks_gpu,
    int num_blocks_stride0,
    const int32_t* __restrict__ kernel_block_sizes,
    const uint8_t* __restrict__ slot_mapping_enabled,
    const uint8_t* __restrict__ slot_mapping_circular,
    int64_t* __restrict__ decode_slot_mappings,
    int64_t slot_mappings_stride0,
    int B_pad,
    int H,
    int max_model_len,
    int num_kv_groups,
    int advance_positions
) {
    __shared__ bool sm_in_bounds;
    const int m = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (m >= B_pad) return;

    const int32_t req_idx = idx_mapping[m];
    const bool valid_req = (req_idx >= 0);
    int64_t base_pos = 0;
    if (valid_req) {
        if constexpr (IS_POST_PREFILL) {
            if (src_positions != nullptr && src_positions != positions) {
                base_pos = src_positions[m];
            } else if (positions != nullptr) {
                const int64_t p_idx = (last_token_indices != nullptr) ? last_token_indices[m] : m;
                base_pos = positions[p_idx];
            }
        } else if (positions != nullptr) {
            base_pos = positions[m];
        }
    }

    mtp_advance_step_row_impl(
        IS_POST_PREFILL,
        m,
        tid,
        base_pos,
        &sm_in_bounds,
        sampled_tokens,
        idx_mapping,
        last_token_indices,
        src_hidden_states,
        src_hs_is_compact,
        draft_tokens,
        draft_tokens_stride0,
        draft_tokens_is_i32,
        step_s,
        write_next_step,
        next_input_ids,
        next_hidden_states,
        positions,
        sample_src_positions,
        seq_lens,
        indexer_decode_seq_lens,
        indexer_width,
        query_start_loc,
        current_draft_step_gpu,
        block_table_ptrs,
        block_table_strides,
        num_blocks_gpu,
        num_blocks_stride0,
        kernel_block_sizes,
        slot_mapping_enabled,
        slot_mapping_circular,
        decode_slot_mappings,
        slot_mappings_stride0,
        B_pad,
        H,
        max_model_len,
        num_kv_groups,
        advance_positions
    );
}

// Race-free 1-CTA post-prefill transition when `src_positions` aliases `positions` in-place
// (`q_prev > 1, B_pad > 1`, where `last_token_indices[0] < B_pad`): snapshots all `B_pad`
// `positions[last_token_indices[m]]` values into SMEM before writing `positions[0..B_pad-1]`.
__global__ __launch_bounds__(256, 4) void mtp_advance_step_post_prefill_inplace_kernel(
    const int64_t* __restrict__ sampled_tokens,
    const int32_t* __restrict__ idx_mapping,
    const int64_t* __restrict__ last_token_indices,
    const uint16_t* __restrict__ src_hidden_states,
    int src_hs_is_compact,
    void* __restrict__ draft_tokens,
    int draft_tokens_stride0,
    int draft_tokens_is_i32,
    int step_s,
    int write_next_step,
    int32_t* __restrict__ next_input_ids,
    uint16_t* __restrict__ next_hidden_states,
    int64_t* __restrict__ positions,
    int64_t* __restrict__ sample_src_positions,
    int32_t* __restrict__ seq_lens,
    int32_t* __restrict__ indexer_decode_seq_lens,
    int indexer_width,
    int32_t* __restrict__ query_start_loc,
    int64_t* __restrict__ current_draft_step_gpu,
    const int64_t* __restrict__ block_table_ptrs,
    const int64_t* __restrict__ block_table_strides,
    const int32_t* __restrict__ num_blocks_gpu,
    int num_blocks_stride0,
    const int32_t* __restrict__ kernel_block_sizes,
    const uint8_t* __restrict__ slot_mapping_enabled,
    const uint8_t* __restrict__ slot_mapping_circular,
    int64_t* __restrict__ decode_slot_mappings,
    int64_t slot_mappings_stride0,
    int B_pad,
    int H,
    int max_model_len,
    int num_kv_groups,
    int advance_positions
) {
    if (blockIdx.x != 0) return;
    __shared__ int64_t sm_base_pos[64];
    __shared__ bool sm_in_bounds;
    const int tid = static_cast<int>(threadIdx.x);
    for (int m = tid; m < B_pad && m < 64; m += 256) {
        const bool valid = (idx_mapping[m] >= 0);
        if (valid && positions != nullptr) {
            const int64_t p_idx = (last_token_indices != nullptr) ? last_token_indices[m] : m;
            sm_base_pos[m] = positions[p_idx];
        } else {
            sm_base_pos[m] = 0;
        }
    }
    __syncthreads();

    for (int m = 0; m < B_pad && m < 64; ++m) {
        mtp_advance_step_row_impl(
            true,
            m,
            tid,
            sm_base_pos[m],
            &sm_in_bounds,
            sampled_tokens,
            idx_mapping,
            last_token_indices,
            src_hidden_states,
            src_hs_is_compact,
            draft_tokens,
            draft_tokens_stride0,
            draft_tokens_is_i32,
            step_s,
            write_next_step,
            next_input_ids,
            next_hidden_states,
            positions,
            sample_src_positions,
            seq_lens,
            indexer_decode_seq_lens,
            indexer_width,
            query_start_loc,
            current_draft_step_gpu,
            block_table_ptrs,
            block_table_strides,
            num_blocks_gpu,
            num_blocks_stride0,
            kernel_block_sizes,
            slot_mapping_enabled,
            slot_mapping_circular,
            decode_slot_mappings,
            slot_mappings_stride0,
            B_pad,
            H,
            max_model_len,
            num_kv_groups,
            advance_positions
        );
        __syncthreads();
    }
}

void ensure_cert2_v3_smem_carveout() {
#ifdef CUDART_VERSION
    static std::atomic<uint32_t> s_cert2_v3_carveout_mask{0u};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 32) {
        return;
    }
    const uint32_t dev_bit = 1u << static_cast<uint32_t>(dev);
    if ((s_cert2_v3_carveout_mask.load(std::memory_order_relaxed) & dev_bit) != 0u) {
        return;
    }
    (void)cudaFuncSetAttribute(
        cert2_screen_gemv_inline_quant_v3_kernel<1, 48>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        100
    );
    (void)cudaFuncSetAttribute(
        cert2_screen_gemv_inline_quant_v3_kernel<2, 48>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        100
    );
    (void)cudaFuncSetAttribute(
        cert2_screen_gemv_inline_quant_v3_kernel<3, 48>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        100
    );
    (void)cudaFuncSetAttribute(
        cert2_screen_gemv_inline_quant_v3_kernel<4, 48>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        100
    );
    (void)cudaFuncSetAttribute(
        cert2_screen_gemv_inline_quant_v3_kernel<1, 64>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        100
    );
    (void)cudaFuncSetAttribute(
        cert2_screen_gemv_inline_quant_v3_kernel<2, 64>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        100
    );
    (void)cudaFuncSetAttribute(
        cert2_screen_gemv_inline_quant_v3_kernel<3, 64>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        100
    );
    (void)cudaFuncSetAttribute(
        cert2_screen_gemv_inline_quant_v3_kernel<4, 64>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        100
    );
    (void)cudaFuncSetAttribute(
        mtp_advance_step_kernel<true>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        100
    );
    (void)cudaFuncSetAttribute(
        mtp_advance_step_kernel<false>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        100
    );
    (void)cudaFuncSetAttribute(
        mtp_advance_step_post_prefill_inplace_kernel,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        100
    );
    (void)cudaGetLastError();
    s_cert2_v3_carveout_mask.fetch_or(dev_bit, std::memory_order_relaxed);
#endif
}

// ---------------------------------------------------------------------------
// ABI v4 (Wave 13 — Lane 13D):
// 1. `8 + 1` (`288`-thread) warp-specialized 2-stage `L2::evict_first` `-arch=sm_121a`
//    1D TMA `cert2_screen_tc_s8_tma_kernel<BM, BN>` (`M = 5..64`, `<= 41.3 KiB <= 64 KiB`
//    SMEM, `Carveout = 100`, `__launch_bounds__(288, 2)` -> `<= 112 <= 120` regs/thread,
//    `bar.sync 1, 256` math-only barrier eliminating `87` of `88` full-CTA `__syncthreads()`).
// 2. Mathematically zero-overflow (`P(overflow) === 0`), zero-host-sync, `96–120 B`
//    AllGather greedy (`T = 0`) Target/Draft local-then-global argmax:
//    `cert2_select_survivors_unbounded_kernel` + `cert2_eval_bf12_survivors_local_argmax_kernel`
//    + `cert2_reduce_rank_argmax_kernel`.
// ---------------------------------------------------------------------------

template <int BM, int BN>
__global__ __launch_bounds__(288, 2)
void cert2_screen_tc_s8_tma_kernel(
    const int8_t* __restrict__ q_w,
    const float* __restrict__ wmeta4,
    const int8_t* __restrict__ q_x,
    const float* __restrict__ xmeta4,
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
    int vocab_start,
    const void* __restrict__ idx_mapping = nullptr,
    int idx_mapping_is_i32 = 0,
    int is_draft = 0
) {
    static_assert(BM == 16 || BM == 32 || BM == 64, "BM must be 16, 32, or 64");
    static_assert(BN == 64, "BN must be 64");
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1200)
    (void)q_w;
    (void)wmeta4;
    (void)q_x;
    (void)xmeta4;
    (void)row_mode_in;
    (void)row_temp_in;
    (void)row_word_seed_in;
    (void)ub_out;
    (void)local_lb_max;
    (void)M;
    (void)N;
    (void)N_valid;
    (void)K;
    (void)G;
    (void)vocab_start;
    (void)idx_mapping;
    (void)idx_mapping_is_i32;
    (void)is_draft;
    return;
#else
    constexpr int kAllThreads = 288;            // 8 Math Warps (256) + 1 TMA Producer Warp (32)
    constexpr int kMathWarps = 8;
    constexpr int kWarpsM = BM / 16;            // 1, 2, or 4
    constexpr int kWarpsN = kMathWarps / kWarpsM;  // 8, 4, or 2
    constexpr int kWarpN = BN / kWarpsN;        // 8, 16, or 32
    constexpr int kMmaN = kWarpN / 8;           // 1, 2, or 4
    constexpr int kStrideU32 = 36;

    const int n0 = static_cast<int>(blockIdx.x) * BN;
    const int m0 = static_cast<int>(blockIdx.y) * BM;
    if (n0 >= N_valid || m0 >= M) return;

    const int valid_n = min(BN, max(0, N_valid - n0));
    const int valid_m = min(BM, max(0, M - m0));

    __shared__ __align__(16) Cert2TcTmaSmem<BM, BN> sm;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (tid < BM) {
        const int gm = m0 + tid;
        int32_t mode = (gm < M && row_mode_in != nullptr) ? row_mode_in[gm] : kCert2ModeRawLogit;
        if (gm < M && is_draft != 0 && idx_mapping != nullptr) {
            if (cert2_read_idx(idx_mapping, idx_mapping_is_i32, gm) < 0) {
                mode = kCert2ModeInactive;
            }
        }
        sm.sm_mode[tid] = mode;
        sm.sm_temp[tid] = (gm < M && row_temp_in != nullptr) ? row_temp_in[gm] : 0.0f;
        sm.sm_wseed[tid] = (gm < M && row_word_seed_in != nullptr) ? row_word_seed_in[gm] : 0u;
    }

    // Pre-zero ragged tail rows `[valid_m, BM)` and `[valid_n, BN)` once across both stages:
    const int tail_m = BM - valid_m;
    const int total_tail_qx_u32 = tail_m * kStrideU32;
    for (int idx = tid; idx < total_tail_qx_u32; idx += kAllThreads) {
        const int bm = valid_m + (idx / kStrideU32);
        const int col = idx % kStrideU32;
        sm.sm_qx[0][bm][col] = 0u;
        sm.sm_qx[1][bm][col] = 0u;
    }
    for (int bm = valid_m + tid; bm < BM; bm += kAllThreads) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            sm.sm_xmeta4[0][bm][c] = 0.0f;
            sm.sm_xmeta4[1][bm][c] = 0.0f;
        }
    }

    const int tail_n = BN - valid_n;
    const int total_tail_qw_u32 = tail_n * kStrideU32;
    for (int idx = tid; idx < total_tail_qw_u32; idx += kAllThreads) {
        const int bn = valid_n + (idx / kStrideU32);
        const int col = idx % kStrideU32;
        sm.sm_qw[0][bn][col] = 0u;
        sm.sm_qw[1][bn][col] = 0u;
    }
    for (int bn = valid_n + tid; bn < BN; bn += kAllThreads) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            sm.sm_wmeta4[0][bn][c] = 0.0f;
            sm.sm_wmeta4[1][bn][c] = 0.0f;
        }
    }

    if (tid == 0) {
        mbarrier_init_u64(&sm.mbar_full[0], 1u);
        mbarrier_init_u64(&sm.mbar_full[1], 1u);
        mbarrier_init_u64(&sm.mbar_empty[0], 1u);
        mbarrier_init_u64(&sm.mbar_empty[1], 1u);
    }
    // Single full-CTA barrier (the ONLY `__syncthreads()` in the kernel, eliminating 87 of 88!):
    __syncthreads();

    // Producer Warp `8` (`tid in [256, 287]`): 1D TMA `L2::evict_first` on cold `q_w` + `wmeta4`
    // and normal 1D TMA on hot `q_x` + `xmeta4` across the 2-stage SMEM ring.
    if (warp == 8) {
        const int io_lane = lane;
        const uint32_t stage_tx_bytes =
            static_cast<uint32_t>(valid_n + valid_m) * 144u;
        for (int g = 0; g < G; ++g) {
            const int st = g & 1;
            if (g >= 2) {
                const uint32_t empty_parity = static_cast<uint32_t>(((g - 2) >> 1) & 1);
                if (io_lane == 0) {
                    mbarrier_wait_parity(&sm.mbar_empty[st], empty_parity);
                }
                __syncwarp();
            }
            if (io_lane == 0) {
                mbarrier_expect_tx_only(&sm.mbar_full[st], stage_tx_bytes);
            }
            __syncwarp();

            for (int bn = io_lane; bn < valid_n; bn += 32) {
                const size_t gn = static_cast<size_t>(n0 + bn);
                sm121_cp_async_bulk_g2s_evict_first(
                    &sm.sm_qw[st][bn][0],
                    q_w + gn * static_cast<size_t>(K) + static_cast<size_t>(g * GROUP_K),
                    128u,
                    &sm.mbar_full[st]
                );
                sm121_cp_async_bulk_g2s_evict_first(
                    &sm.sm_wmeta4[st][bn][0],
                    wmeta4 + (gn * static_cast<size_t>(G) + static_cast<size_t>(g)) * 4u,
                    16u,
                    &sm.mbar_full[st]
                );
            }

            for (int bm = io_lane; bm < valid_m; bm += 32) {
                const size_t gm = static_cast<size_t>(m0 + bm);
                sm121_cp_async_bulk_g2s(
                    &sm.sm_qx[st][bm][0],
                    q_x + gm * static_cast<size_t>(K) + static_cast<size_t>(g * GROUP_K),
                    128u,
                    &sm.mbar_full[st]
                );
                sm121_cp_async_bulk_g2s(
                    &sm.sm_xmeta4[st][bm][0],
                    xmeta4 + (gm * static_cast<size_t>(G) + static_cast<size_t>(g)) * 4u,
                    16u,
                    &sm.mbar_full[st]
                );
            }

            tma_fence_acq_rel_cta();
            __syncwarp();
            if (io_lane == 0) {
                mbarrier_arrive_u64(&sm.mbar_full[st]);
            }
        }
        return;
    }

    // Consumer Math Warps `0..7` (`tid < 256`):
    const int q_lane = lane >> 2;        // 0..7
    const int c_lane = lane & 3;         // 0..3
    const int warp_m = warp % kWarpsM;   // 0 .. kWarpsM - 1
    const int warp_n = warp / kWarpsM;   // 0 .. kWarpsN - 1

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

    const int m_base = warp_m * 16;
    const int n_base = warp_n * kWarpN;
    const int r0 = m_base + q_lane;
    const int r1 = r0 + 8;

    for (int g = 0; g < G; ++g) {
        const int cur_stage = g & 1;
        const uint32_t full_parity = static_cast<uint32_t>((g >> 1) & 1);
        if (lane == 0) {
            mbarrier_wait_parity(&sm.mbar_full[cur_stage], full_parity);
        }
        __syncwarp();

        int32_t dot_i32[kMmaN][4];
        #pragma unroll
        for (int nt = 0; nt < kMmaN; ++nt) {
            dot_i32[nt][0] = 0;
            dot_i32[nt][1] = 0;
            dot_i32[nt][2] = 0;
            dot_i32[nt][3] = 0;
        }

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k_u32 = ks * 8;
            const uint32_t a0 = sm.sm_qx[cur_stage][r0][k_u32 + c_lane];
            const uint32_t a1 = sm.sm_qx[cur_stage][r1][k_u32 + c_lane];
            const uint32_t a2 = sm.sm_qx[cur_stage][r0][k_u32 + 4 + c_lane];
            const uint32_t a3 = sm.sm_qx[cur_stage][r1][k_u32 + 4 + c_lane];

            #pragma unroll
            for (int nt = 0; nt < kMmaN; ++nt) {
                const int bn_row = n_base + nt * 8 + q_lane;
                const uint32_t b0 = sm.sm_qw[cur_stage][bn_row][k_u32 + c_lane];
                const uint32_t b1 = sm.sm_qw[cur_stage][bn_row][k_u32 + 4 + c_lane];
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

        const float sx0 = sm.sm_xmeta4[cur_stage][r0][0];
        const float nx0 = sm.sm_xmeta4[cur_stage][r0][1];
        const float ne0 = sm.sm_xmeta4[cur_stage][r0][2];
        const float sx1 = sm.sm_xmeta4[cur_stage][r1][0];
        const float nx1 = sm.sm_xmeta4[cur_stage][r1][1];
        const float ne1 = sm.sm_xmeta4[cur_stage][r1][2];

        #pragma unroll
        for (int nt = 0; nt < kMmaN; ++nt) {
            const int c0 = n_base + nt * 8 + 2 * c_lane;
            const int c1 = c0 + 1;
            const float sw0  = sm.sm_wmeta4[cur_stage][c0][0];
            const float rwe0 = sm.sm_wmeta4[cur_stage][c0][1];
            const float rwh0 = sm.sm_wmeta4[cur_stage][c0][2];
            const float sw1  = sm.sm_wmeta4[cur_stage][c1][0];
            const float rwe1 = sm.sm_wmeta4[cur_stage][c1][1];
            const float rwh1 = sm.sm_wmeta4[cur_stage][c1][2];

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

        tma_fence_view_async_shared();
        __syncwarp();
        math_warps_sync_256();
        if (tid == 0) {
            mbarrier_arrive_u64(&sm.mbar_empty[cur_stage]);
        }
    }

    const int gm0 = m0 + r0;
    const int gm1 = m0 + r1;
    float best_lb0 = -INFINITY;
    float best_lb1 = -INFINITY;

    #pragma unroll
    for (int nt = 0; nt < kMmaN; ++nt) {
        const int gn0 = n0 + n_base + nt * 8 + 2 * c_lane;
        const int gn1 = gn0 + 1;

        if (gm0 < M && sm.sm_mode[r0] != kCert2ModeInactive) {
            const int32_t mode0 = sm.sm_mode[r0];
            const float temp0 = sm.sm_temp[r0];
            const uint32_t wseed0 = sm.sm_wseed[r0];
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

        if (gm1 < M && sm.sm_mode[r1] != kCert2ModeInactive) {
            const int32_t mode1 = sm.sm_mode[r1];
            const float temp1 = sm.sm_temp[r1];
            const uint32_t wseed1 = sm.sm_wseed[r1];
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

    #pragma unroll
    for (int off = 2; off > 0; off >>= 1) {
        best_lb0 = fmaxf(best_lb0, __shfl_xor_sync(~0u, best_lb0, off));
        best_lb1 = fmaxf(best_lb1, __shfl_xor_sync(~0u, best_lb1, off));
    }

    if (c_lane == 0) {
        sm.sm_lb[r0][warp_n] = best_lb0;
        sm.sm_lb[r1][warp_n] = best_lb1;
    }
    math_warps_sync_256();

    if (tid < BM && (m0 + tid) < M) {
        float best = -INFINITY;
        #pragma unroll
        for (int wn = 0; wn < kWarpsN; ++wn) {
            best = fmaxf(best, sm.sm_lb[tid][wn]);
        }
        if (best > -INFINITY) {
            atomic_max_float(local_lb_max + (m0 + tid), best);
        }
    }
#endif
}

__global__ __launch_bounds__(128, 4) void cert2_zero_i32_kernel(int32_t* buf, int n) {
    for (int i = static_cast<int>(threadIdx.x); i < n; i += static_cast<int>(blockDim.x)) {
        buf[i] = 0;
    }
}

// Unbounded-shard greedy (`T = 0`) survivor compaction into `greedy_survivor_rows[M, row_stride]`
// (`row_stride >= N_valid`, `P(overflow) === 0` unconditionally even on uniform `x = 0` or `NaN`/`Inf`).
// Also initializes `local_argmax_out[m] = (-INFINITY, 0xFFFFFFFFu)` at `blockIdx.x == 0, threadIdx.x == 0`
// so zero extra launches are required before `cert2_eval_bf12_survivors_local_argmax_kernel`.
__global__ __launch_bounds__(256, 4) void cert2_select_survivors_unbounded_kernel(
    const float* __restrict__ ub_in,
    const float* __restrict__ lb_in,
    int lb_tp_size,
    const void* __restrict__ expanded_idx_mapping,
    int idx_mapping_is_i32,
    int32_t* __restrict__ greedy_survivor_rows,
    int32_t* __restrict__ survivor_counts,
    int64_t* __restrict__ local_argmax_out,
    int M,
    int N,
    int N_valid,
    int row_stride,
    int is_draft
) {
    const int m = static_cast<int>(blockIdx.y);
    const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (m >= M) return;

    if (blockIdx.x == 0 && threadIdx.x == 0 && local_argmax_out != nullptr) {
        constexpr uint64_t kEmptyPacked = (0xFF800000ull << 32) | 0xFFFFFFFFull;
        local_argmax_out[m] = static_cast<int64_t>(kEmptyPacked);
    }
    if (i >= N_valid) return;

    if (is_draft != 0 && expanded_idx_mapping != nullptr) {
        if (cert2_read_idx(expanded_idx_mapping, idx_mapping_is_i32, m) < 0) {
            return;
        }
    }

    float lb_star = lb_in[m];
    for (int r = 1; r < lb_tp_size; ++r) {
        const float v = lb_in[r * M + m];
        if (isnan(v)) {
            lb_star = v;
        } else if (!isnan(lb_star)) {
            lb_star = fmaxf(lb_star, v);
        }
    }

    const float ub = ub_in[static_cast<size_t>(m) * N + i];
    const bool survives = (ub >= lb_star) || isnan(ub) || isnan(lb_star);
    if (survives) {
        const int slot = atomicAdd(survivor_counts + m, 1);
        if (slot < row_stride) {
            greedy_survivor_rows[static_cast<size_t>(m) * row_stride + slot] = i;
        }
    }
}

// Multi-CTA `0-ULP` BF12+CSR local survivor evaluator & local argmax reducer:
// Evaluates all `survivor_counts[m]` local survivors on rank `r` and reduces locally under strict
// total order `(val_a > val_b) || (val_a == val_b && gid_a < gid_b)` into 1 packed `int64`
// `(val_bits << 32) | gid` per row `m` (`M * 8 B` = `32 B` at `M = 4`!).
__global__ __launch_bounds__(256, 3) void cert2_eval_bf12_survivors_local_argmax_kernel(
    const uint16_t* __restrict__ x_bf16,
    const int32_t* __restrict__ greedy_survivor_rows,
    const int32_t* __restrict__ survivor_counts,
    const uint8_t* __restrict__ packed_dense,
    const int32_t* __restrict__ csr_row_ptr,
    const uint32_t* __restrict__ csr_col_val,
    uint32_t lut0,
    uint32_t lut1,
    uint32_t lut2,
    uint32_t lut3,
    int64_t* __restrict__ local_argmax_out,
    int M,
    int K,
    int KC,
    int vocab_start,
    int row_stride
) {
    const int m = static_cast<int>(blockIdx.y);
    if (m >= M) return;

    const int raw_count = survivor_counts[m];
    const int count = min(max(raw_count, 0), row_stride);
    const int cta_slot0 = static_cast<int>(blockIdx.x) * 8;
    if (count <= 0 || cta_slot0 >= count) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_in_cta = tid >> 5;
    const int lane = tid & 31;

    __shared__ __align__(16) uint16_t sm_x[MAX_GROUPS * GROUP_K];
    __shared__ float sm_val[8];
    __shared__ uint32_t sm_gid[8];

    const uint16_t* x_row = x_bf16 + static_cast<size_t>(m) * K;
    const bool use_sm_x = (K > 0 && K <= MAX_GROUPS * GROUP_K);
    if (use_sm_x) {
        if ((reinterpret_cast<uintptr_t>(x_row) & 15u) == 0u && (K & 7) == 0) {
            const uint4* src_v4 = reinterpret_cast<const uint4*>(x_row);
            uint4* dst_v4 = reinterpret_cast<uint4*>(sm_x);
            const int n_vec = K >> 3;
            for (int idx = tid; idx < n_vec; idx += 256) {
                dst_v4[idx] = __ldg(src_v4 + idx);
            }
        } else {
            for (int idx = tid; idx < K; idx += 256) {
                sm_x[idx] = __ldg(x_row + idx);
            }
        }
        __syncthreads();
    }

    float warp_best_val = -INFINITY;
    uint32_t warp_best_gid = 0xFFFFFFFFu;
    const int slot_stride = static_cast<int>(gridDim.x) * 8;

    for (int slot = cta_slot0 + warp_in_cta; slot < count; slot += slot_stride) {
        const int row = greedy_survivor_rows[static_cast<size_t>(m) * row_stride + slot];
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

        if (lane == 0 && !isnan(acc)) {
            const uint32_t gid = static_cast<uint32_t>(vocab_start + row);
            if (
                warp_best_gid == 0xFFFFFFFFu
                || (acc > warp_best_val)
                || (acc == warp_best_val && gid < warp_best_gid)
            ) {
                warp_best_val = acc;
                warp_best_gid = gid;
            }
        }
    }

    if (lane == 0) {
        sm_val[warp_in_cta] = warp_best_val;
        sm_gid[warp_in_cta] = warp_best_gid;
    }
    __syncthreads();

    if (warp_in_cta == 0) {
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
        if (lane == 0 && g != 0xFFFFFFFFu) {
            const uint64_t new_packed =
                (static_cast<uint64_t>(__float_as_uint(v)) << 32)
                | static_cast<uint64_t>(g);
            if (count <= 8) {
                // Only `blockIdx.x == 0` is active when `count <= 8`: single plain 64-bit store (0 atomics!).
                local_argmax_out[m] = static_cast<int64_t>(new_packed);
            } else {
                unsigned long long* addr_ull =
                    reinterpret_cast<unsigned long long*>(local_argmax_out + m);
                unsigned long long old_ull = *addr_ull;
                while (true) {
                    const uint32_t old_gid = static_cast<uint32_t>(old_ull & 0xFFFFFFFFull);
                    const float old_val = __uint_as_float(static_cast<uint32_t>(old_ull >> 32));
                    const bool better = (old_gid == 0xFFFFFFFFu)
                        || (v > old_val)
                        || (v == old_val && g < old_gid);
                    if (!better) break;
                    const unsigned long long prev = cert2_atomic_cas_u64(
                        addr_ull,
                        old_ull,
                        static_cast<unsigned long long>(new_packed)
                    );
                    if (prev == old_ull) break;
                    old_ull = prev;
                }
            }
        }
    }
}

// Cross-rank reducer over `TP * M * 8 B` (`96 B` on `TP=3, M=4`) gathered local argmax winners
// with exact `(val_a > val_b) || (val_a == val_b && gid_a < gid_b)` lowest-`gid` tie-break
// and row-0 fallback on all-NaN inputs (`0` overflow, `0` host stream drains).
__global__ __launch_bounds__(256, 4) void cert2_reduce_rank_argmax_kernel(
    const int64_t* __restrict__ gathered_local_argmax,
    const void* __restrict__ idx_mapping,
    int idx_mapping_is_i32,
    int64_t* __restrict__ argmax_out,
    float* __restrict__ max_logit_out,
    int tp_size,
    int M,
    int org_vocab_size,
    int is_draft
) {
    if (blockIdx.x != 0) return;
    const int tid = static_cast<int>(threadIdx.x);
    for (int m = tid; m < M; m += 256) {
        if (is_draft != 0 && idx_mapping != nullptr) {
            if (cert2_read_idx(idx_mapping, idx_mapping_is_i32, m) < 0) {
                argmax_out[m] = 0;
                if (max_logit_out != nullptr) {
                    max_logit_out[m] = 0.0f;
                }
                continue;
            }
        }

        float best_val = -INFINITY;
        uint32_t best_gid = 0xFFFFFFFFu;
        for (int r = 0; r < tp_size; ++r) {
            const uint64_t entry = static_cast<uint64_t>(
                gathered_local_argmax[static_cast<size_t>(r) * M + m]
            );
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

        if (best_gid == 0xFFFFFFFFu) {
            argmax_out[m] = 0;
            if (max_logit_out != nullptr) {
                max_logit_out[m] = (is_draft != 0) ? 0.0f : NAN;
            }
        } else {
            argmax_out[m] = static_cast<int64_t>(best_gid);
            if (max_logit_out != nullptr) {
                max_logit_out[m] = best_val;
            }
        }
    }
}

void ensure_cert2_v4_smem_carveout() {
#ifdef CUDART_VERSION
    static std::atomic<uint32_t> s_cert2_v4_carveout_mask{0u};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 32) {
        return;
    }
    const uint32_t dev_bit = 1u << static_cast<uint32_t>(dev);
    if ((s_cert2_v4_carveout_mask.load(std::memory_order_relaxed) & dev_bit) != 0u) {
        return;
    }
    (void)cudaFuncSetAttribute(
        cert2_screen_tc_s8_tma_kernel<16, 64>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        100
    );
    (void)cudaFuncSetAttribute(
        cert2_screen_tc_s8_tma_kernel<32, 64>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        100
    );
    (void)cudaFuncSetAttribute(
        cert2_screen_tc_s8_tma_kernel<64, 64>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        100
    );
    (void)cudaFuncSetAttribute(
        cert2_eval_bf12_survivors_local_argmax_kernel,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        100
    );
    (void)cudaGetLastError();
    s_cert2_v4_carveout_mask.fetch_or(dev_bit, std::memory_order_relaxed);
#endif
}

}  // namespace

extern "C" int cert2_abi_version() {
    return 4;
}

extern "C" int cert2_has_sm121_tma() {
    return cert2_compiled_with_sm121_tma();
}

extern "C" int cert2_last_screen_used_tma() {
    return g_last_screen_used_tma.load(std::memory_order_relaxed);
}

extern "C" size_t cert2_screen_tma_smem_bytes(int bm) {
    return cert2_query_tma_smem_bytes(bm);
}

extern "C" int cert2_pack_weights_v4(
    const void* w_bf16,
    int N,
    int K,
    int8_t* q_w,
    float* s_w,
    float* rw_err,
    float* rw_hat_norm,
    float* wmeta4,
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
        rw_hat_norm,
        reinterpret_cast<float4*>(wmeta4)
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int cert2_pack_wmeta4_from_planar(
    const float* s_w,
    const float* rw_err,
    const float* rw_hat_norm,
    float* wmeta4,
    int N,
    int G,
    void* stream
) {
    if (N <= 0 || G <= 0 || G > MAX_GROUPS || s_w == nullptr || rw_err == nullptr || rw_hat_norm == nullptr || wmeta4 == nullptr) {
        return -2;
    }
    const size_t total = static_cast<size_t>(N) * static_cast<size_t>(G);
    const unsigned int blocks = static_cast<unsigned int>((total + 255u) / 256u);
    cert2_pack_wmeta4_from_planar_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        s_w,
        rw_err,
        rw_hat_norm,
        reinterpret_cast<float4*>(wmeta4),
        total
    );
    return static_cast<int>(cudaGetLastError());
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
        rw_hat_norm,
        nullptr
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

extern "C" int cert2_quant_act_and_screen_v3(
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
    float* cta_lb_buf,
    int32_t* cta_arrival_cnt,
    int64_t* packet_out,
    const void* expanded_idx_mapping,
    int idx_mapping_is_i32,
    const float* temp_gpu,
    const float* min_p_gpu,
    const int64_t* seeds_gpu,
    const void* pos_gpu,
    int pos_is_i32,
    int32_t* row_mode_buf,
    float* row_temp_buf,
    uint32_t* row_word_seed_buf,
    int M,
    int N,
    int N_valid,
    int K,
    int vocab_start,
    int max_num_reqs,
    int is_draft,
    int use_inline_gemv_quant,
    void* stream
) {
    if (M <= 0 || N <= 0 || K <= 0 || (K % GROUP_K) != 0 || (K / GROUP_K) > MAX_GROUPS) {
        return -2;
    }
    const int G = K / GROUP_K;
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    ensure_cert2_all_smem_carveout();
    ensure_cert2_v3_smem_carveout();

    if (
        M <= 4
        && N_valid > 0
        && use_inline_gemv_quant != 0
        && cta_lb_buf != nullptr
        && cta_arrival_cnt != nullptr
    ) {
        const uint16_t* x_u16 = static_cast<const uint16_t*>(x_bf16);
        if (G <= 48) {
            if (M == 1) {
                cert2_screen_gemv_inline_quant_v3_kernel<1, 48><<<288, 256, 0, st>>>(
                    x_u16, q_w, s_w, rw_err, rw_hat_norm, ub_out, local_lb_max,
                    cta_lb_buf, cta_arrival_cnt, packet_out,
                    expanded_idx_mapping, idx_mapping_is_i32,
                    temp_gpu, min_p_gpu, seeds_gpu, pos_gpu, pos_is_i32,
                    row_mode_buf, M, N, N_valid, K, G, vocab_start, max_num_reqs, is_draft,
                    nullptr, nullptr
                );
            } else if (M == 2) {
                cert2_screen_gemv_inline_quant_v3_kernel<2, 48><<<192, 256, 0, st>>>(
                    x_u16, q_w, s_w, rw_err, rw_hat_norm, ub_out, local_lb_max,
                    cta_lb_buf, cta_arrival_cnt, packet_out,
                    expanded_idx_mapping, idx_mapping_is_i32,
                    temp_gpu, min_p_gpu, seeds_gpu, pos_gpu, pos_is_i32,
                    row_mode_buf, M, N, N_valid, K, G, vocab_start, max_num_reqs, is_draft,
                    nullptr, nullptr
                );
            } else if (M == 3) {
                cert2_screen_gemv_inline_quant_v3_kernel<3, 48><<<192, 256, 0, st>>>(
                    x_u16, q_w, s_w, rw_err, rw_hat_norm, ub_out, local_lb_max,
                    cta_lb_buf, cta_arrival_cnt, packet_out,
                    expanded_idx_mapping, idx_mapping_is_i32,
                    temp_gpu, min_p_gpu, seeds_gpu, pos_gpu, pos_is_i32,
                    row_mode_buf, M, N, N_valid, K, G, vocab_start, max_num_reqs, is_draft,
                    nullptr, nullptr
                );
            } else {
                cert2_screen_gemv_inline_quant_v3_kernel<4, 48><<<144, 256, 0, st>>>(
                    x_u16, q_w, s_w, rw_err, rw_hat_norm, ub_out, local_lb_max,
                    cta_lb_buf, cta_arrival_cnt, packet_out,
                    expanded_idx_mapping, idx_mapping_is_i32,
                    temp_gpu, min_p_gpu, seeds_gpu, pos_gpu, pos_is_i32,
                    row_mode_buf, M, N, N_valid, K, G, vocab_start, max_num_reqs, is_draft,
                    nullptr, nullptr
                );
            }
        } else {
            if (M == 1) {
                cert2_screen_gemv_inline_quant_v3_kernel<1, 64><<<288, 256, 0, st>>>(
                    x_u16, q_w, s_w, rw_err, rw_hat_norm, ub_out, local_lb_max,
                    cta_lb_buf, cta_arrival_cnt, packet_out,
                    expanded_idx_mapping, idx_mapping_is_i32,
                    temp_gpu, min_p_gpu, seeds_gpu, pos_gpu, pos_is_i32,
                    row_mode_buf, M, N, N_valid, K, G, vocab_start, max_num_reqs, is_draft,
                    nullptr, nullptr
                );
            } else if (M == 2) {
                cert2_screen_gemv_inline_quant_v3_kernel<2, 64><<<192, 256, 0, st>>>(
                    x_u16, q_w, s_w, rw_err, rw_hat_norm, ub_out, local_lb_max,
                    cta_lb_buf, cta_arrival_cnt, packet_out,
                    expanded_idx_mapping, idx_mapping_is_i32,
                    temp_gpu, min_p_gpu, seeds_gpu, pos_gpu, pos_is_i32,
                    row_mode_buf, M, N, N_valid, K, G, vocab_start, max_num_reqs, is_draft,
                    nullptr, nullptr
                );
            } else if (M == 3) {
                cert2_screen_gemv_inline_quant_v3_kernel<3, 64><<<144, 256, 0, st>>>(
                    x_u16, q_w, s_w, rw_err, rw_hat_norm, ub_out, local_lb_max,
                    cta_lb_buf, cta_arrival_cnt, packet_out,
                    expanded_idx_mapping, idx_mapping_is_i32,
                    temp_gpu, min_p_gpu, seeds_gpu, pos_gpu, pos_is_i32,
                    row_mode_buf, M, N, N_valid, K, G, vocab_start, max_num_reqs, is_draft,
                    nullptr, nullptr
                );
            } else {
                cert2_screen_gemv_inline_quant_v3_kernel<4, 64><<<144, 256, 0, st>>>(
                    x_u16, q_w, s_w, rw_err, rw_hat_norm, ub_out, local_lb_max,
                    cta_lb_buf, cta_arrival_cnt, packet_out,
                    expanded_idx_mapping, idx_mapping_is_i32,
                    temp_gpu, min_p_gpu, seeds_gpu, pos_gpu, pos_is_i32,
                    row_mode_buf, M, N, N_valid, K, G, vocab_start, max_num_reqs, is_draft,
                    nullptr, nullptr
                );
            }
        }
        return static_cast<int>(cudaGetLastError());
    }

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
        row_word_seed_buf,
        packet_out,
        idx_mapping_is_i32,
        pos_is_i32,
        is_draft,
        nullptr,
        nullptr
    );

    if (N_valid <= 0) {
        return static_cast<int>(cudaGetLastError());
    }

    if (M <= 4) {
        if (G <= 48) {
            if (M == 1) {
                cert2_screen_gemv_v2_kernel<1, 48><<<288, 256, 0, st>>>(
                    q_w, s_w, rw_err, rw_hat_norm, q_x, s_x, norm_x, norm_err_x,
                    row_mode_buf, row_temp_buf, row_word_seed_buf,
                    ub_out, local_lb_max, M, N, N_valid, K, G, 0, vocab_start,
                    expanded_idx_mapping, idx_mapping_is_i32, is_draft, nullptr
                );
            } else if (M == 2) {
                cert2_screen_gemv_v2_kernel<2, 48><<<192, 256, 0, st>>>(
                    q_w, s_w, rw_err, rw_hat_norm, q_x, s_x, norm_x, norm_err_x,
                    row_mode_buf, row_temp_buf, row_word_seed_buf,
                    ub_out, local_lb_max, M, N, N_valid, K, G, 0, vocab_start,
                    expanded_idx_mapping, idx_mapping_is_i32, is_draft, nullptr
                );
            } else if (M == 3) {
                cert2_screen_gemv_v2_kernel<3, 48><<<192, 256, 0, st>>>(
                    q_w, s_w, rw_err, rw_hat_norm, q_x, s_x, norm_x, norm_err_x,
                    row_mode_buf, row_temp_buf, row_word_seed_buf,
                    ub_out, local_lb_max, M, N, N_valid, K, G, 0, vocab_start,
                    expanded_idx_mapping, idx_mapping_is_i32, is_draft, nullptr
                );
            } else {
                cert2_screen_gemv_v2_kernel<4, 48><<<144, 256, 0, st>>>(
                    q_w, s_w, rw_err, rw_hat_norm, q_x, s_x, norm_x, norm_err_x,
                    row_mode_buf, row_temp_buf, row_word_seed_buf,
                    ub_out, local_lb_max, M, N, N_valid, K, G, 0, vocab_start,
                    expanded_idx_mapping, idx_mapping_is_i32, is_draft, nullptr
                );
            }
        } else {
            if (M == 1) {
                cert2_screen_gemv_v2_kernel<1, 64><<<288, 256, 0, st>>>(
                    q_w, s_w, rw_err, rw_hat_norm, q_x, s_x, norm_x, norm_err_x,
                    row_mode_buf, row_temp_buf, row_word_seed_buf,
                    ub_out, local_lb_max, M, N, N_valid, K, G, 0, vocab_start,
                    expanded_idx_mapping, idx_mapping_is_i32, is_draft, nullptr
                );
            } else if (M == 2) {
                cert2_screen_gemv_v2_kernel<2, 64><<<192, 256, 0, st>>>(
                    q_w, s_w, rw_err, rw_hat_norm, q_x, s_x, norm_x, norm_err_x,
                    row_mode_buf, row_temp_buf, row_word_seed_buf,
                    ub_out, local_lb_max, M, N, N_valid, K, G, 0, vocab_start,
                    expanded_idx_mapping, idx_mapping_is_i32, is_draft, nullptr
                );
            } else if (M == 3) {
                cert2_screen_gemv_v2_kernel<3, 64><<<144, 256, 0, st>>>(
                    q_w, s_w, rw_err, rw_hat_norm, q_x, s_x, norm_x, norm_err_x,
                    row_mode_buf, row_temp_buf, row_word_seed_buf,
                    ub_out, local_lb_max, M, N, N_valid, K, G, 0, vocab_start,
                    expanded_idx_mapping, idx_mapping_is_i32, is_draft, nullptr
                );
            } else {
                cert2_screen_gemv_v2_kernel<4, 64><<<144, 256, 0, st>>>(
                    q_w, s_w, rw_err, rw_hat_norm, q_x, s_x, norm_x, norm_err_x,
                    row_mode_buf, row_temp_buf, row_word_seed_buf,
                    ub_out, local_lb_max, M, N, N_valid, K, G, 0, vocab_start,
                    expanded_idx_mapping, idx_mapping_is_i32, is_draft, nullptr
                );
            }
        }
    } else if (M <= 16) {
        const int n_tiles = (N_valid + 63) / 64;
        cert2_screen_tc_s8_kernel<16, 64><<<dim3(n_tiles, 1), 256, 0, st>>>(
            q_w, s_w, rw_err, rw_hat_norm, q_x, s_x, norm_x, norm_err_x,
            row_mode_buf, row_temp_buf, row_word_seed_buf,
            ub_out, local_lb_max, M, N, N_valid, K, G, vocab_start,
            expanded_idx_mapping, idx_mapping_is_i32, is_draft
        );
    } else if (M <= 32) {
        const int n_tiles = (N_valid + 63) / 64;
        cert2_screen_tc_s8_kernel<32, 64><<<dim3(n_tiles, 1), 256, 0, st>>>(
            q_w, s_w, rw_err, rw_hat_norm, q_x, s_x, norm_x, norm_err_x,
            row_mode_buf, row_temp_buf, row_word_seed_buf,
            ub_out, local_lb_max, M, N, N_valid, K, G, vocab_start,
            expanded_idx_mapping, idx_mapping_is_i32, is_draft
        );
    } else {
        const int n_tiles = (N_valid + 63) / 64;
        const int m_tiles = (M + 63) / 64;
        cert2_screen_tc_s8_kernel<64, 64><<<dim3(n_tiles, m_tiles), 256, 0, st>>>(
            q_w, s_w, rw_err, rw_hat_norm, q_x, s_x, norm_x, norm_err_x,
            row_mode_buf, row_temp_buf, row_word_seed_buf,
            ub_out, local_lb_max, M, N, N_valid, K, G, vocab_start,
            expanded_idx_mapping, idx_mapping_is_i32, is_draft
        );
    }
    return static_cast<int>(cudaGetLastError());
}

extern "C" int cert2_compact_and_eval_bf12_v3(
    const void* x_bf16,
    const float* ub_in,
    const float* lb_in,
    int lb_tp_size,
    const void* expanded_idx_mapping,
    int idx_mapping_is_i32,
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
    int is_draft,
    int skip_packet_init,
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
        || lb_tp_size <= 0
    ) {
        return -2;
    }
    ensure_cert2_all_smem_carveout();
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (skip_packet_init == 0) {
        cert2_init_packet_header_kernel<<<1, 128, 0, st>>>(packet_out, M);
    }

    const int sel_blocks = (max(1, N_valid) + 255) / 256;
    cert2_select_survivors_kernel<<<dim3(sel_blocks, M), 256, 0, st>>>(
        ub_in,
        lb_in,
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
        max_num_reqs,
        lb_tp_size,
        idx_mapping_is_i32,
        is_draft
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
        s_cap,
        is_draft
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int cert2_scatter_survivors_v3(
    const int64_t* gathered_packets,
    float* logits_out,
    const void* idx_mapping,
    int idx_mapping_is_i32,
    int tp_size,
    int M,
    int org_vocab_size,
    int s_cap,
    int is_draft,
    void* stream
) {
    if (M <= 0 || tp_size <= 0 || org_vocab_size <= 0 || s_cap <= 0) {
        return -2;
    }
    cert2_scatter_survivors_v3_kernel<<<dim3(M, 1), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        gathered_packets,
        logits_out,
        idx_mapping,
        idx_mapping_is_i32,
        tp_size,
        M,
        org_vocab_size,
        s_cap,
        is_draft
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int cert2_reset_and_scatter_survivors(
    const int64_t* prev_gathered_packets,
    int prev_tp_size,
    int prev_m,
    int prev_s_cap,
    const int64_t* gathered_packets,
    float* logits_buf,
    int32_t* any_overflow_out,
    const void* idx_mapping,
    int idx_mapping_is_i32,
    int tp_size,
    int M,
    int org_vocab_size,
    int s_cap,
    int is_draft,
    void* stream
) {
    if (M <= 0 || tp_size <= 0 || org_vocab_size <= 0 || s_cap <= 0) {
        return -2;
    }
    const int grid_m = (M > prev_m) ? M : prev_m;
    cert2_reset_and_scatter_survivors_kernel<<<dim3(grid_m, 1), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        prev_gathered_packets,
        prev_tp_size,
        prev_m,
        prev_s_cap,
        gathered_packets,
        logits_buf,
        any_overflow_out,
        idx_mapping,
        idx_mapping_is_i32,
        tp_size,
        M,
        org_vocab_size,
        s_cap,
        is_draft
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int cert2_packet_argmax_v3(
    const int64_t* gathered_packets,
    const void* idx_mapping,
    int idx_mapping_is_i32,
    int64_t* argmax_out,
    float* max_logit_out,
    int32_t* any_overflow_out,
    int tp_size,
    int M,
    int org_vocab_size,
    int s_cap,
    int is_draft,
    void* stream
) {
    if (M <= 0 || tp_size <= 0 || org_vocab_size <= 0 || s_cap <= 0) {
        return -2;
    }
    cert2_packet_argmax_v3_kernel<<<1, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        gathered_packets,
        idx_mapping,
        idx_mapping_is_i32,
        argmax_out,
        max_logit_out,
        any_overflow_out,
        tp_size,
        M,
        org_vocab_size,
        s_cap,
        is_draft
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int cert2_extract_step0_sample_inputs(
    const void* last_hidden_states,
    const int32_t* idx_mapping,
    const int64_t* last_token_indices,
    const int64_t* positions,
    void* sample_hs_out,
    int64_t* sample_src_positions_out,
    int64_t* saved_base_positions_out,
    int B_pad,
    int H,
    void* stream
) {
    if (B_pad <= 0 || H < 0) {
        return -2;
    }
    cert2_extract_step0_sample_inputs_kernel<<<dim3(B_pad, 1), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint16_t*>(last_hidden_states),
        idx_mapping,
        last_token_indices,
        positions,
        static_cast<uint16_t*>(sample_hs_out),
        sample_src_positions_out,
        saved_base_positions_out,
        B_pad,
        H
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int cert2_mtp_advance_step(
    int is_post_prefill,
    const int64_t* sampled_tokens,
    const int32_t* idx_mapping,
    const int64_t* last_token_indices,
    const void* src_hidden_states,
    int src_hs_is_compact,
    const int64_t* src_positions,
    void* draft_tokens,
    int draft_tokens_stride0,
    int draft_tokens_is_i32,
    int step_s,
    int write_next_step,
    int32_t* next_input_ids,
    void* next_hidden_states,
    int64_t* positions,
    int64_t* sample_src_positions,
    int32_t* seq_lens,
    int32_t* indexer_decode_seq_lens,
    int indexer_width,
    int32_t* query_start_loc,
    int64_t* current_draft_step_gpu,
    const int64_t* block_table_ptrs,
    const int64_t* block_table_strides,
    const int32_t* num_blocks_gpu,
    int num_blocks_stride0,
    const int32_t* kernel_block_sizes,
    const uint8_t* slot_mapping_enabled,
    const uint8_t* slot_mapping_circular,
    int64_t* decode_slot_mappings,
    int64_t slot_mappings_stride0,
    int B_pad,
    int H,
    int max_model_len,
    int num_kv_groups,
    int advance_positions,
    void* stream
) {
    if (B_pad <= 0 || H < 0 || max_model_len <= 0 || num_kv_groups < 0 || num_kv_groups > 256) {
        return -2;
    }
    ensure_cert2_v3_smem_carveout();
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (is_post_prefill != 0) {
        if (
            last_token_indices != nullptr
            && (src_positions == nullptr || src_positions == positions)
            && B_pad > 1
            && B_pad <= 64
        ) {
            mtp_advance_step_post_prefill_inplace_kernel<<<1, 256, 0, st>>>(
                sampled_tokens,
                idx_mapping,
                last_token_indices,
                static_cast<const uint16_t*>(src_hidden_states),
                src_hs_is_compact,
                draft_tokens,
                draft_tokens_stride0,
                draft_tokens_is_i32,
                step_s,
                write_next_step,
                next_input_ids,
                static_cast<uint16_t*>(next_hidden_states),
                positions,
                sample_src_positions,
                seq_lens,
                indexer_decode_seq_lens,
                indexer_width,
                query_start_loc,
                current_draft_step_gpu,
                block_table_ptrs,
                block_table_strides,
                num_blocks_gpu,
                num_blocks_stride0,
                kernel_block_sizes,
                slot_mapping_enabled,
                slot_mapping_circular,
                decode_slot_mappings,
                slot_mappings_stride0,
                B_pad,
                H,
                max_model_len,
                num_kv_groups,
                advance_positions
            );
        } else {
            mtp_advance_step_kernel<true><<<dim3(B_pad, 1), 256, 0, st>>>(
                sampled_tokens,
                idx_mapping,
                last_token_indices,
                static_cast<const uint16_t*>(src_hidden_states),
                src_hs_is_compact,
                src_positions,
                draft_tokens,
                draft_tokens_stride0,
                draft_tokens_is_i32,
                step_s,
                write_next_step,
                next_input_ids,
                static_cast<uint16_t*>(next_hidden_states),
                positions,
                sample_src_positions,
                seq_lens,
                indexer_decode_seq_lens,
                indexer_width,
                query_start_loc,
                current_draft_step_gpu,
                block_table_ptrs,
                block_table_strides,
                num_blocks_gpu,
                num_blocks_stride0,
                kernel_block_sizes,
                slot_mapping_enabled,
                slot_mapping_circular,
                decode_slot_mappings,
                slot_mappings_stride0,
                B_pad,
                H,
                max_model_len,
                num_kv_groups,
                advance_positions
            );
        }
    } else {
        mtp_advance_step_kernel<false><<<dim3(B_pad, 1), 256, 0, st>>>(
            sampled_tokens,
            idx_mapping,
            last_token_indices,
            static_cast<const uint16_t*>(src_hidden_states),
            src_hs_is_compact,
            src_positions,
            draft_tokens,
            draft_tokens_stride0,
            draft_tokens_is_i32,
            step_s,
            write_next_step,
            next_input_ids,
            static_cast<uint16_t*>(next_hidden_states),
            positions,
            sample_src_positions,
            seq_lens,
            indexer_decode_seq_lens,
            indexer_width,
            query_start_loc,
            current_draft_step_gpu,
            block_table_ptrs,
            block_table_strides,
            num_blocks_gpu,
            num_blocks_stride0,
            kernel_block_sizes,
            slot_mapping_enabled,
            slot_mapping_circular,
            decode_slot_mappings,
            slot_mappings_stride0,
            B_pad,
            H,
            max_model_len,
            num_kv_groups,
            advance_positions
        );
    }
    return static_cast<int>(cudaGetLastError());
}

extern "C" int cert2_quant_act_and_screen_v4(
    const void* x_bf16,
    const int8_t* q_w,
    const float* s_w,
    const float* rw_err,
    const float* rw_hat_norm,
    const float* wmeta4,
    int8_t* q_x,
    float* s_x,
    float* norm_x,
    float* norm_err_x,
    float* xmeta4,
    float* ub_out,
    float* local_lb_max,
    float* cta_lb_buf,
    int32_t* cta_arrival_cnt,
    int64_t* packet_out,
    int32_t* survivor_counts_to_zero,
    const void* expanded_idx_mapping,
    int idx_mapping_is_i32,
    const float* temp_gpu,
    const float* min_p_gpu,
    const int64_t* seeds_gpu,
    const void* pos_gpu,
    int pos_is_i32,
    int32_t* row_mode_buf,
    float* row_temp_buf,
    uint32_t* row_word_seed_buf,
    int M,
    int N,
    int N_valid,
    int K,
    int vocab_start,
    int max_num_reqs,
    int is_draft,
    int use_inline_gemv_quant,
    void* stream
) {
    if (M <= 0 || N <= 0 || K <= 0 || (K % GROUP_K) != 0 || (K / GROUP_K) > MAX_GROUPS) {
        return -2;
    }
    const int G = K / GROUP_K;
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    ensure_cert2_all_smem_carveout();
    ensure_cert2_v3_smem_carveout();
    ensure_cert2_v4_smem_carveout();

    const float4* wmeta4_aligned = (
        wmeta4 != nullptr && (reinterpret_cast<uintptr_t>(wmeta4) & 15u) == 0u
    )
        ? reinterpret_cast<const float4*>(wmeta4)
        : nullptr;
    float4* xmeta4_aligned = (
        xmeta4 != nullptr && (reinterpret_cast<uintptr_t>(xmeta4) & 15u) == 0u
    )
        ? reinterpret_cast<float4*>(xmeta4)
        : nullptr;

    if (
        M <= 4
        && N_valid > 0
        && use_inline_gemv_quant != 0
        && cta_lb_buf != nullptr
        && cta_arrival_cnt != nullptr
        && (wmeta4_aligned != nullptr || (s_w != nullptr && rw_err != nullptr && rw_hat_norm != nullptr))
    ) {
        g_last_screen_used_tma.store(0, std::memory_order_relaxed);
        const uint16_t* x_u16 = static_cast<const uint16_t*>(x_bf16);
        if (G <= 48) {
            if (M == 1) {
                cert2_screen_gemv_inline_quant_v3_kernel<1, 48><<<288, 256, 0, st>>>(
                    x_u16, q_w, s_w, rw_err, rw_hat_norm, ub_out, local_lb_max,
                    cta_lb_buf, cta_arrival_cnt, packet_out,
                    expanded_idx_mapping, idx_mapping_is_i32,
                    temp_gpu, min_p_gpu, seeds_gpu, pos_gpu, pos_is_i32,
                    row_mode_buf, M, N, N_valid, K, G, vocab_start, max_num_reqs, is_draft,
                    wmeta4_aligned, survivor_counts_to_zero
                );
            } else if (M == 2) {
                cert2_screen_gemv_inline_quant_v3_kernel<2, 48><<<192, 256, 0, st>>>(
                    x_u16, q_w, s_w, rw_err, rw_hat_norm, ub_out, local_lb_max,
                    cta_lb_buf, cta_arrival_cnt, packet_out,
                    expanded_idx_mapping, idx_mapping_is_i32,
                    temp_gpu, min_p_gpu, seeds_gpu, pos_gpu, pos_is_i32,
                    row_mode_buf, M, N, N_valid, K, G, vocab_start, max_num_reqs, is_draft,
                    wmeta4_aligned, survivor_counts_to_zero
                );
            } else if (M == 3) {
                cert2_screen_gemv_inline_quant_v3_kernel<3, 48><<<192, 256, 0, st>>>(
                    x_u16, q_w, s_w, rw_err, rw_hat_norm, ub_out, local_lb_max,
                    cta_lb_buf, cta_arrival_cnt, packet_out,
                    expanded_idx_mapping, idx_mapping_is_i32,
                    temp_gpu, min_p_gpu, seeds_gpu, pos_gpu, pos_is_i32,
                    row_mode_buf, M, N, N_valid, K, G, vocab_start, max_num_reqs, is_draft,
                    wmeta4_aligned, survivor_counts_to_zero
                );
            } else {
                cert2_screen_gemv_inline_quant_v3_kernel<4, 48><<<144, 256, 0, st>>>(
                    x_u16, q_w, s_w, rw_err, rw_hat_norm, ub_out, local_lb_max,
                    cta_lb_buf, cta_arrival_cnt, packet_out,
                    expanded_idx_mapping, idx_mapping_is_i32,
                    temp_gpu, min_p_gpu, seeds_gpu, pos_gpu, pos_is_i32,
                    row_mode_buf, M, N, N_valid, K, G, vocab_start, max_num_reqs, is_draft,
                    wmeta4_aligned, survivor_counts_to_zero
                );
            }
        } else {
            if (M == 1) {
                cert2_screen_gemv_inline_quant_v3_kernel<1, 64><<<288, 256, 0, st>>>(
                    x_u16, q_w, s_w, rw_err, rw_hat_norm, ub_out, local_lb_max,
                    cta_lb_buf, cta_arrival_cnt, packet_out,
                    expanded_idx_mapping, idx_mapping_is_i32,
                    temp_gpu, min_p_gpu, seeds_gpu, pos_gpu, pos_is_i32,
                    row_mode_buf, M, N, N_valid, K, G, vocab_start, max_num_reqs, is_draft,
                    wmeta4_aligned, survivor_counts_to_zero
                );
            } else if (M == 2) {
                cert2_screen_gemv_inline_quant_v3_kernel<2, 64><<<192, 256, 0, st>>>(
                    x_u16, q_w, s_w, rw_err, rw_hat_norm, ub_out, local_lb_max,
                    cta_lb_buf, cta_arrival_cnt, packet_out,
                    expanded_idx_mapping, idx_mapping_is_i32,
                    temp_gpu, min_p_gpu, seeds_gpu, pos_gpu, pos_is_i32,
                    row_mode_buf, M, N, N_valid, K, G, vocab_start, max_num_reqs, is_draft,
                    wmeta4_aligned, survivor_counts_to_zero
                );
            } else if (M == 3) {
                cert2_screen_gemv_inline_quant_v3_kernel<3, 64><<<144, 256, 0, st>>>(
                    x_u16, q_w, s_w, rw_err, rw_hat_norm, ub_out, local_lb_max,
                    cta_lb_buf, cta_arrival_cnt, packet_out,
                    expanded_idx_mapping, idx_mapping_is_i32,
                    temp_gpu, min_p_gpu, seeds_gpu, pos_gpu, pos_is_i32,
                    row_mode_buf, M, N, N_valid, K, G, vocab_start, max_num_reqs, is_draft,
                    wmeta4_aligned, survivor_counts_to_zero
                );
            } else {
                cert2_screen_gemv_inline_quant_v3_kernel<4, 64><<<144, 256, 0, st>>>(
                    x_u16, q_w, s_w, rw_err, rw_hat_norm, ub_out, local_lb_max,
                    cta_lb_buf, cta_arrival_cnt, packet_out,
                    expanded_idx_mapping, idx_mapping_is_i32,
                    temp_gpu, min_p_gpu, seeds_gpu, pos_gpu, pos_is_i32,
                    row_mode_buf, M, N, N_valid, K, G, vocab_start, max_num_reqs, is_draft,
                    wmeta4_aligned, survivor_counts_to_zero
                );
            }
        }
        return static_cast<int>(cudaGetLastError());
    }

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
        row_word_seed_buf,
        packet_out,
        idx_mapping_is_i32,
        pos_is_i32,
        is_draft,
        xmeta4_aligned,
        survivor_counts_to_zero
    );

    if (N_valid <= 0) {
        g_last_screen_used_tma.store(0, std::memory_order_relaxed);
        return static_cast<int>(cudaGetLastError());
    }

    if (M <= 4) {
        g_last_screen_used_tma.store(0, std::memory_order_relaxed);
        if (G <= 48) {
            if (M == 1) {
                cert2_screen_gemv_v2_kernel<1, 48><<<288, 256, 0, st>>>(
                    q_w, s_w, rw_err, rw_hat_norm, q_x, s_x, norm_x, norm_err_x,
                    row_mode_buf, row_temp_buf, row_word_seed_buf,
                    ub_out, local_lb_max, M, N, N_valid, K, G, 0, vocab_start,
                    expanded_idx_mapping, idx_mapping_is_i32, is_draft, wmeta4_aligned
                );
            } else if (M == 2) {
                cert2_screen_gemv_v2_kernel<2, 48><<<192, 256, 0, st>>>(
                    q_w, s_w, rw_err, rw_hat_norm, q_x, s_x, norm_x, norm_err_x,
                    row_mode_buf, row_temp_buf, row_word_seed_buf,
                    ub_out, local_lb_max, M, N, N_valid, K, G, 0, vocab_start,
                    expanded_idx_mapping, idx_mapping_is_i32, is_draft, wmeta4_aligned
                );
            } else if (M == 3) {
                cert2_screen_gemv_v2_kernel<3, 48><<<192, 256, 0, st>>>(
                    q_w, s_w, rw_err, rw_hat_norm, q_x, s_x, norm_x, norm_err_x,
                    row_mode_buf, row_temp_buf, row_word_seed_buf,
                    ub_out, local_lb_max, M, N, N_valid, K, G, 0, vocab_start,
                    expanded_idx_mapping, idx_mapping_is_i32, is_draft, wmeta4_aligned
                );
            } else {
                cert2_screen_gemv_v2_kernel<4, 48><<<144, 256, 0, st>>>(
                    q_w, s_w, rw_err, rw_hat_norm, q_x, s_x, norm_x, norm_err_x,
                    row_mode_buf, row_temp_buf, row_word_seed_buf,
                    ub_out, local_lb_max, M, N, N_valid, K, G, 0, vocab_start,
                    expanded_idx_mapping, idx_mapping_is_i32, is_draft, wmeta4_aligned
                );
            }
        } else {
            if (M == 1) {
                cert2_screen_gemv_v2_kernel<1, 64><<<288, 256, 0, st>>>(
                    q_w, s_w, rw_err, rw_hat_norm, q_x, s_x, norm_x, norm_err_x,
                    row_mode_buf, row_temp_buf, row_word_seed_buf,
                    ub_out, local_lb_max, M, N, N_valid, K, G, 0, vocab_start,
                    expanded_idx_mapping, idx_mapping_is_i32, is_draft, wmeta4_aligned
                );
            } else if (M == 2) {
                cert2_screen_gemv_v2_kernel<2, 64><<<192, 256, 0, st>>>(
                    q_w, s_w, rw_err, rw_hat_norm, q_x, s_x, norm_x, norm_err_x,
                    row_mode_buf, row_temp_buf, row_word_seed_buf,
                    ub_out, local_lb_max, M, N, N_valid, K, G, 0, vocab_start,
                    expanded_idx_mapping, idx_mapping_is_i32, is_draft, wmeta4_aligned
                );
            } else if (M == 3) {
                cert2_screen_gemv_v2_kernel<3, 64><<<144, 256, 0, st>>>(
                    q_w, s_w, rw_err, rw_hat_norm, q_x, s_x, norm_x, norm_err_x,
                    row_mode_buf, row_temp_buf, row_word_seed_buf,
                    ub_out, local_lb_max, M, N, N_valid, K, G, 0, vocab_start,
                    expanded_idx_mapping, idx_mapping_is_i32, is_draft, wmeta4_aligned
                );
            } else {
                cert2_screen_gemv_v2_kernel<4, 64><<<144, 256, 0, st>>>(
                    q_w, s_w, rw_err, rw_hat_norm, q_x, s_x, norm_x, norm_err_x,
                    row_mode_buf, row_temp_buf, row_word_seed_buf,
                    ub_out, local_lb_max, M, N, N_valid, K, G, 0, vocab_start,
                    expanded_idx_mapping, idx_mapping_is_i32, is_draft, wmeta4_aligned
                );
            }
        }
        return static_cast<int>(cudaGetLastError());
    }

    const bool can_use_tma =
        (cert2_compiled_with_sm121_tma() != 0)
        && cert2_is_tma_enabled()
        && (wmeta4_aligned != nullptr)
        && (xmeta4_aligned != nullptr)
        && (q_w != nullptr)
        && (q_x != nullptr)
        && ((reinterpret_cast<uintptr_t>(q_w) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(q_x) & 15u) == 0u);

    const int n_tiles = (N_valid + 63) / 64;
    if (can_use_tma) {
        g_last_screen_used_tma.store(1, std::memory_order_relaxed);
        if (M <= 16) {
            cert2_screen_tc_s8_tma_kernel<16, 64><<<dim3(n_tiles, 1), 288, 0, st>>>(
                q_w, wmeta4, q_x, xmeta4,
                row_mode_buf, row_temp_buf, row_word_seed_buf,
                ub_out, local_lb_max, M, N, N_valid, K, G, vocab_start,
                expanded_idx_mapping, idx_mapping_is_i32, is_draft
            );
        } else if (M <= 32) {
            cert2_screen_tc_s8_tma_kernel<32, 64><<<dim3(n_tiles, 1), 288, 0, st>>>(
                q_w, wmeta4, q_x, xmeta4,
                row_mode_buf, row_temp_buf, row_word_seed_buf,
                ub_out, local_lb_max, M, N, N_valid, K, G, vocab_start,
                expanded_idx_mapping, idx_mapping_is_i32, is_draft
            );
        } else {
            const int m_tiles = (M + 63) / 64;
            cert2_screen_tc_s8_tma_kernel<64, 64><<<dim3(n_tiles, m_tiles), 288, 0, st>>>(
                q_w, wmeta4, q_x, xmeta4,
                row_mode_buf, row_temp_buf, row_word_seed_buf,
                ub_out, local_lb_max, M, N, N_valid, K, G, vocab_start,
                expanded_idx_mapping, idx_mapping_is_i32, is_draft
            );
        }
    } else {
        g_last_screen_used_tma.store(0, std::memory_order_relaxed);
        if (M <= 16) {
            cert2_screen_tc_s8_kernel<16, 64><<<dim3(n_tiles, 1), 256, 0, st>>>(
                q_w, s_w, rw_err, rw_hat_norm, q_x, s_x, norm_x, norm_err_x,
                row_mode_buf, row_temp_buf, row_word_seed_buf,
                ub_out, local_lb_max, M, N, N_valid, K, G, vocab_start,
                expanded_idx_mapping, idx_mapping_is_i32, is_draft
            );
        } else if (M <= 32) {
            cert2_screen_tc_s8_kernel<32, 64><<<dim3(n_tiles, 1), 256, 0, st>>>(
                q_w, s_w, rw_err, rw_hat_norm, q_x, s_x, norm_x, norm_err_x,
                row_mode_buf, row_temp_buf, row_word_seed_buf,
                ub_out, local_lb_max, M, N, N_valid, K, G, vocab_start,
                expanded_idx_mapping, idx_mapping_is_i32, is_draft
            );
        } else {
            const int m_tiles = (M + 63) / 64;
            cert2_screen_tc_s8_kernel<64, 64><<<dim3(n_tiles, m_tiles), 256, 0, st>>>(
                q_w, s_w, rw_err, rw_hat_norm, q_x, s_x, norm_x, norm_err_x,
                row_mode_buf, row_temp_buf, row_word_seed_buf,
                ub_out, local_lb_max, M, N, N_valid, K, G, vocab_start,
                expanded_idx_mapping, idx_mapping_is_i32, is_draft
            );
        }
    }
    return static_cast<int>(cudaGetLastError());
}

extern "C" int cert2_local_argmax_bf12_v4(
    const void* x_bf16,
    const float* ub_in,
    const float* lb_in,
    int lb_tp_size,
    const void* expanded_idx_mapping,
    int idx_mapping_is_i32,
    int32_t* greedy_survivor_rows,
    int32_t* survivor_counts,
    const uint8_t* bf12_packed_dense,
    const int32_t* bf12_csr_row_ptr,
    const uint32_t* bf12_csr_col_val,
    uint32_t lut0,
    uint32_t lut1,
    uint32_t lut2,
    uint32_t lut3,
    int64_t* local_argmax_out,
    int M,
    int N,
    int N_valid,
    int K,
    int vocab_start,
    int row_stride,
    int is_draft,
    int skip_count_init,
    void* stream
) {
    if (
        M <= 0
        || N <= 0
        || N_valid < 0
        || N_valid > N
        || row_stride < N_valid
        || K <= 0
        || (K % GROUP_K) != 0
        || (K / GROUP_K) > MAX_GROUPS
        || lb_tp_size <= 0
        || greedy_survivor_rows == nullptr
        || survivor_counts == nullptr
        || local_argmax_out == nullptr
    ) {
        return -2;
    }
    ensure_cert2_all_smem_carveout();
    ensure_cert2_v4_smem_carveout();
    cudaStream_t st = static_cast<cudaStream_t>(stream);

    if (skip_count_init == 0) {
        cert2_zero_i32_kernel<<<1, 128, 0, st>>>(survivor_counts, M);
    }

    const int sel_blocks = (max(1, N_valid) + 255) / 256;
    cert2_select_survivors_unbounded_kernel<<<dim3(sel_blocks, M), 256, 0, st>>>(
        ub_in,
        lb_in,
        lb_tp_size,
        expanded_idx_mapping,
        idx_mapping_is_i32,
        greedy_survivor_rows,
        survivor_counts,
        local_argmax_out,
        M,
        N,
        N_valid,
        row_stride,
        is_draft
    );

    if (N_valid > 0) {
        const int ctas_per_row = min(32, max(1, 96 / M));
        cert2_eval_bf12_survivors_local_argmax_kernel<<<dim3(ctas_per_row, M), 256, 0, st>>>(
            static_cast<const uint16_t*>(x_bf16),
            greedy_survivor_rows,
            survivor_counts,
            bf12_packed_dense,
            bf12_csr_row_ptr,
            bf12_csr_col_val,
            lut0,
            lut1,
            lut2,
            lut3,
            local_argmax_out,
            M,
            K,
            K / GROUP_K,
            vocab_start,
            row_stride
        );
    }
    return static_cast<int>(cudaGetLastError());
}

extern "C" int cert2_reduce_rank_argmax_v4(
    const int64_t* gathered_local_argmax,
    const void* idx_mapping,
    int idx_mapping_is_i32,
    int64_t* argmax_out,
    float* max_logit_out,
    int tp_size,
    int M,
    int org_vocab_size,
    int is_draft,
    void* stream
) {
    if (
        M <= 0
        || tp_size <= 0
        || org_vocab_size <= 0
        || gathered_local_argmax == nullptr
        || argmax_out == nullptr
    ) {
        return -2;
    }
    cert2_reduce_rank_argmax_kernel<<<1, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        gathered_local_argmax,
        idx_mapping,
        idx_mapping_is_i32,
        argmax_out,
        max_logit_out,
        tp_size,
        M,
        org_vocab_size,
        is_draft
    );
    return static_cast<int>(cudaGetLastError());
}

#else  // !defined(__CUDACC__)

// ---------------------------------------------------------------------------
// Bit-Accurate Pure-C++17 (`-ffp-contract=off`) Host Implementation of ABI v2 + v3 + v4
// Enables offline `0-ULP` execution of all `cert2_*` & `mtp_advance_step` C symbols
// (including `wmeta4`, 2-stage `mbarrier` `Cert2TcTmaSmem<BM, 64>` TMA ring simulation,
// and unbounded `local_argmax -> reduce_rank_argmax`) on non-CUDA hosts (e.g., Apple Silicon M3 Ultra).
// ---------------------------------------------------------------------------
#include <algorithm>
#include <cstring>
#include <limits>
#include <vector>

namespace {

constexpr int GROUP_K = 128;
constexpr int MAX_GROUPS = 64;
constexpr float kSubnormSlackF32 = 1.17549435e-38f;

enum Cert2RowMode : int32_t {
    kCert2ModeInactive = -1,
    kCert2ModeRawLogit = 0,
    kCert2ModeCoupledGumbel = 1,
};

inline uint32_t host_f32_to_u32(float f) {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(uint32_t));
    return u;
}

inline float host_u32_to_f32(uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

inline float host_bf16_u16_to_f32(uint16_t bits) {
    return host_u32_to_f32(static_cast<uint32_t>(bits) << 16);
}

inline float host_d2f_ru(double d) {
    if (std::isnan(d)) return std::numeric_limits<float>::quiet_NaN();
    if (d == std::numeric_limits<double>::infinity()) return std::numeric_limits<float>::infinity();
    if (d == -std::numeric_limits<double>::infinity()) return -std::numeric_limits<float>::infinity();
    float f = static_cast<float>(d);
    if (static_cast<double>(f) < d) {
        f = std::nextafterf(f, std::numeric_limits<float>::infinity());
    }
    return f;
}

inline float host_d2f_rd(double d) {
    if (std::isnan(d)) return std::numeric_limits<float>::quiet_NaN();
    if (d == std::numeric_limits<double>::infinity()) return std::numeric_limits<float>::infinity();
    if (d == -std::numeric_limits<double>::infinity()) return -std::numeric_limits<float>::infinity();
    float f = static_cast<float>(d);
    if (static_cast<double>(f) > d) {
        f = std::nextafterf(f, -std::numeric_limits<float>::infinity());
    }
    return f;
}

inline float host_fadd_ru(float a, float b) {
    return host_d2f_ru(static_cast<double>(a) + static_cast<double>(b));
}
inline float host_fadd_rd(float a, float b) {
    return host_d2f_rd(static_cast<double>(a) + static_cast<double>(b));
}
inline float host_fsub_ru(float a, float b) {
    return host_d2f_ru(static_cast<double>(a) - static_cast<double>(b));
}
inline float host_fsub_rd(float a, float b) {
    return host_d2f_rd(static_cast<double>(a) - static_cast<double>(b));
}
inline float host_fmul_ru(float a, float b) {
    return host_d2f_ru(static_cast<double>(a) * static_cast<double>(b));
}
inline float host_fmul_rd(float a, float b) {
    return host_d2f_rd(static_cast<double>(a) * static_cast<double>(b));
}
inline float host_fdiv_ru(float a, float b) {
    return host_d2f_ru(static_cast<double>(a) / static_cast<double>(b));
}
inline float host_fdiv_rd(float a, float b) {
    return host_d2f_rd(static_cast<double>(a) / static_cast<double>(b));
}
inline float host_fmaf_ru(float a, float b, float c) {
    return host_d2f_ru(std::fma(static_cast<double>(a), static_cast<double>(b), static_cast<double>(c)));
}
inline float host_fmaf_rd(float a, float b, float c) {
    return host_d2f_rd(std::fma(static_cast<double>(a), static_cast<double>(b), static_cast<double>(c)));
}
inline float host_fsqrt_ru(float a) {
    return host_d2f_ru(std::sqrt(static_cast<double>(a)));
}

inline float host_trunc16_ru(float s) {
    constexpr uint32_t kMinScaleBits = 0x04800000u;
    if (!(s > 0.0f)) {
        return host_u32_to_f32(kMinScaleBits);
    }
    uint32_t u = host_f32_to_u32(s);
    if ((u & 0xFFu) != 0u) {
        u = (u + 0xFFu) & 0xFFFFFF00u;
    }
    if (u < kMinScaleBits) {
        u = kMinScaleBits;
    }
    return host_u32_to_f32(u);
}

inline int8_t host_quant_i8_rn(float val, float scale) {
    const float qf = std::nearbyintf(val / scale);
    int qi = static_cast<int>(qf);
    if (qi > 127) qi = 127;
    if (qi < -127) qi = -127;
    return static_cast<int8_t>(qi);
}

inline int64_t host_read_idx(const void* idx_mapping, int is_i32, int m) {
    if (idx_mapping == nullptr) return 0;
    if (is_i32 != 0) return static_cast<int64_t>(static_cast<const int32_t*>(idx_mapping)[m]);
    return static_cast<const int64_t*>(idx_mapping)[m];
}

inline int64_t host_read_pos(const void* pos_gpu, int is_i32, int m) {
    if (pos_gpu == nullptr) return 0;
    if (is_i32 != 0) return static_cast<int64_t>(static_cast<const int32_t*>(pos_gpu)[m]);
    return static_cast<const int64_t*>(pos_gpu)[m];
}

inline uint32_t host_umulhi(uint32_t a, uint32_t b) {
    return static_cast<uint32_t>((static_cast<uint64_t>(a) * static_cast<uint64_t>(b)) >> 32);
}

inline uint32_t host_philox4x32_10(
    uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3, uint32_t k0, uint32_t k1
) {
    for (int round = 0; round < 10; ++round) {
        const uint32_t a = c0;
        const uint32_t b = c2;
        c0 = host_umulhi(0xCD9E8D57u, b) ^ c1 ^ k0;
        c2 = host_umulhi(0xD2511F53u, a) ^ c3 ^ k1;
        c1 = 0xCD9E8D57u * b;
        c3 = 0xD2511F53u * a;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    return c0;
}

inline uint32_t host_randint64(int64_t seed, int64_t offset) {
    const uint64_t key = static_cast<uint64_t>(seed);
    const uint64_t off = static_cast<uint64_t>(offset);
    return host_philox4x32_10(
        static_cast<uint32_t>(off), static_cast<uint32_t>(off >> 32), 0u, 0u,
        static_cast<uint32_t>(key), static_cast<uint32_t>(key >> 32)
    );
}

inline uint32_t host_randint32(uint32_t word_seed, int32_t col) {
    return host_philox4x32_10(static_cast<uint32_t>(col), 0u, 0u, 0u, word_seed, 0u);
}

inline float host_gumbel_noise_f32(uint32_t word) {
    const int32_t sw = static_cast<int32_t>(word);
    const int32_t x = (sw < 0) ? (-sw - 1) : sw;
    const float kScale = host_u32_to_f32(0x2FFFFFFFu);
    const float u = std::fmax(static_cast<float>(x) * kScale, kScale);
    return static_cast<float>(-std::log(-std::log1p(-static_cast<double>(u))));
}

inline float host_coupled_gumbel_hi(float u_fin, float T, float g_noise) {
    if (!std::isfinite(u_fin) || !std::isfinite(g_noise) || !(T > 0.0f)) {
        return std::numeric_limits<float>::infinity();
    }
    constexpr float kEps16 = 16.0f * 1.1920928955078125e-7f;
    constexpr float kPadFloor = 1.0e-5f;
    const float q_div = host_fdiv_ru(u_fin, T);
    const float pad_q = host_fmaf_ru(kEps16, std::fmax(std::fabs(u_fin), std::fabs(q_div)), kPadFloor);
    const float q_hi = host_fadd_ru(q_div, pad_q);
    const float pad_g = host_fmaf_ru(kEps16, std::fabs(g_noise), kPadFloor);
    return host_fadd_ru(host_fadd_ru(q_hi, g_noise), pad_g);
}

inline float host_coupled_gumbel_lo(float l_fin, float T, float g_noise) {
    if (!std::isfinite(l_fin) || !std::isfinite(g_noise) || !(T > 0.0f)) {
        return -std::numeric_limits<float>::infinity();
    }
    constexpr float kEps16 = 16.0f * 1.1920928955078125e-7f;
    constexpr float kPadFloor = 1.0e-5f;
    const float q_div = host_fdiv_rd(l_fin, T);
    const float pad_q = host_fmaf_ru(kEps16, std::fmax(std::fabs(l_fin), std::fabs(q_div)), kPadFloor);
    const float q_lo = host_fsub_rd(q_div, pad_q);
    const float pad_g = host_fmaf_ru(kEps16, std::fabs(g_noise), kPadFloor);
    return host_fsub_rd(host_fadd_rd(q_lo, g_noise), pad_g);
}

inline void host_accum_group_interval(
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
    const float pf = static_cast<float>(dot_i32);
    const float sc_ru = host_fmul_ru(sx, sw);
    const float sc_rd = host_fmul_rd(sx, sw);
    const float sc_hi = (dot_i32 >= 0) ? sc_ru : sc_rd;
    const float sc_lo = (dot_i32 >= 0) ? sc_rd : sc_ru;
    const float rad = host_fmaf_ru(nx, rwe, host_fmul_ru(ne, rwh));
    ub_acc = host_fadd_ru(host_fmaf_ru(pf, sc_hi, ub_acc), rad);
    lb_acc = host_fsub_rd(host_fmaf_rd(pf, sc_lo, lb_acc), rad);
}

inline uint8_t host_lut_byte(uint32_t lut0, uint32_t lut1, uint32_t lut2, uint32_t lut3, uint32_t code) {
    const uint32_t idx = code & 15u;
    const uint32_t word = (idx < 4u) ? lut0 : ((idx < 8u) ? lut1 : ((idx < 12u) ? lut2 : lut3));
    return static_cast<uint8_t>((word >> ((idx & 3u) * 8u)) & 0xFFu);
}

inline int32_t host_dp4a_u32(uint32_t a, uint32_t b, int32_t acc) {
    int8_t pa[4], pb[4];
    std::memcpy(pa, &a, sizeof(uint32_t));
    std::memcpy(pb, &b, sizeof(uint32_t));
    return acc
        + static_cast<int32_t>(pa[0]) * static_cast<int32_t>(pb[0])
        + static_cast<int32_t>(pa[1]) * static_cast<int32_t>(pb[1])
        + static_cast<int32_t>(pa[2]) * static_cast<int32_t>(pb[2])
        + static_cast<int32_t>(pa[3]) * static_cast<int32_t>(pb[3]);
}

template <int BM>
void host_screen_tc_s8_tma_grid(
    const int8_t* q_w,
    const float* wmeta4,
    const int8_t* q_x,
    const float* xmeta4,
    const std::vector<int32_t>& modes,
    const std::vector<float>& temps,
    const std::vector<uint32_t>& wseeds,
    float* ub_out,
    float* local_lb_max,
    int M,
    int N,
    int N_valid,
    int K,
    int G,
    int vocab_start
) {
    constexpr int BN = 64;
    const int n_tiles = (N_valid + BN - 1) / BN;
    const int m_tiles = (M + BM - 1) / BM;

    for (int by = 0; by < m_tiles; ++by) {
        const int m0 = by * BM;
        const int valid_m = std::min(BM, std::max(0, M - m0));
        for (int bx = 0; bx < n_tiles; ++bx) {
            const int n0 = bx * BN;
            const int valid_n = std::min(BN, std::max(0, N_valid - n0));
            if (valid_m <= 0 || valid_n <= 0) continue;

            alignas(16) Cert2TcTmaSmem<BM, BN> sm{};
            mbarrier_init_u64(&sm.mbar_full[0], 1u);
            mbarrier_init_u64(&sm.mbar_full[1], 1u);
            mbarrier_init_u64(&sm.mbar_empty[0], 1u);
            mbarrier_init_u64(&sm.mbar_empty[1], 1u);

            const uint32_t stage_tx_bytes =
                static_cast<uint32_t>(valid_n + valid_m) * 144u;

            auto produce_stage = [&](int gp) {
                const int stp = gp & 1;
                if (gp >= 2) {
                    const uint32_t empty_parity = static_cast<uint32_t>(((gp - 2) >> 1) & 1);
                    mbarrier_wait_parity(&sm.mbar_empty[stp], empty_parity);
                }
                mbarrier_expect_tx_only(&sm.mbar_full[stp], stage_tx_bytes);
                for (int bn = 0; bn < valid_n; ++bn) {
                    const size_t gn = static_cast<size_t>(n0 + bn);
                    cp_async_bulk_g2s_evict_first(
                        &sm.sm_qw[stp][bn][0],
                        q_w + gn * static_cast<size_t>(K) + static_cast<size_t>(gp * GROUP_K),
                        128u,
                        &sm.mbar_full[stp]
                    );
                    cp_async_bulk_g2s_evict_first(
                        &sm.sm_wmeta4[stp][bn][0],
                        wmeta4 + (gn * static_cast<size_t>(G) + static_cast<size_t>(gp)) * 4u,
                        16u,
                        &sm.mbar_full[stp]
                    );
                }
                for (int bm = 0; bm < valid_m; ++bm) {
                    const size_t gm = static_cast<size_t>(m0 + bm);
                    cp_async_bulk_g2s(
                        &sm.sm_qx[stp][bm][0],
                        q_x + gm * static_cast<size_t>(K) + static_cast<size_t>(gp * GROUP_K),
                        128u,
                        &sm.mbar_full[stp]
                    );
                    cp_async_bulk_g2s(
                        &sm.sm_xmeta4[stp][bm][0],
                        xmeta4 + (gm * static_cast<size_t>(G) + static_cast<size_t>(gp)) * 4u,
                        16u,
                        &sm.mbar_full[stp]
                    );
                }
                tma_fence_acq_rel_cta();
                mbarrier_arrive_u64(&sm.mbar_full[stp]);
            };

            float tile_ub[BM][BN]{};
            float tile_lb[BM][BN]{};

            // Prime stage 0 (`g = 0`) and overlap prefetch of `g + 1` into `st ^ 1` before consuming `st`:
            produce_stage(0);
            for (int g = 0; g < G; ++g) {
                if (g + 1 < G) {
                    produce_stage(g + 1);
                }
                const int cur_stage = g & 1;
                const uint32_t full_parity = static_cast<uint32_t>((g >> 1) & 1);
                mbarrier_wait_parity(&sm.mbar_full[cur_stage], full_parity);

                for (int bm = 0; bm < valid_m; ++bm) {
                    const float sx = sm.sm_xmeta4[cur_stage][bm][0];
                    const float nx = sm.sm_xmeta4[cur_stage][bm][1];
                    const float ne = sm.sm_xmeta4[cur_stage][bm][2];
                    for (int bn = 0; bn < valid_n; ++bn) {
                        int32_t dot = 0;
                        for (int w = 0; w < 32; ++w) {
                            dot = host_dp4a_u32(
                                sm.sm_qx[cur_stage][bm][w],
                                sm.sm_qw[cur_stage][bn][w],
                                dot
                            );
                        }
                        host_accum_group_interval(
                            dot,
                            sx, nx, ne,
                            sm.sm_wmeta4[cur_stage][bn][0],
                            sm.sm_wmeta4[cur_stage][bn][1],
                            sm.sm_wmeta4[cur_stage][bn][2],
                            tile_ub[bm][bn],
                            tile_lb[bm][bn]
                        );
                    }
                }

                tma_fence_view_async_shared();
                math_warps_sync_256();
                mbarrier_arrive_u64(&sm.mbar_empty[cur_stage]);
            }

            for (int bm = 0; bm < valid_m; ++bm) {
                const int gm = m0 + bm;
                if (modes[gm] == kCert2ModeInactive) continue;
                float best_lb = local_lb_max[gm];
                for (int bn = 0; bn < valid_n; ++bn) {
                    const int gn = n0 + bn;
                    float ub_fin = host_fadd_ru(tile_ub[bm][bn], kSubnormSlackF32);
                    float lb_fin = host_fsub_rd(tile_lb[bm][bn], kSubnormSlackF32);
                    if (modes[gm] == kCert2ModeCoupledGumbel) {
                        const float g_noise = host_gumbel_noise_f32(
                            host_randint32(wseeds[gm], vocab_start + gn)
                        );
                        ub_fin = host_coupled_gumbel_hi(ub_fin, temps[gm], g_noise);
                        lb_fin = host_coupled_gumbel_lo(lb_fin, temps[gm], g_noise);
                    }
                    ub_out[static_cast<size_t>(gm) * N + gn] = ub_fin;
                    best_lb = std::fmax(best_lb, lb_fin);
                }
                local_lb_max[gm] = best_lb;
            }
        }
    }
}

int host_quant_act_and_screen_impl(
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
    int64_t* packet_out,
    const void* expanded_idx_mapping,
    int idx_mapping_is_i32,
    const float* temp_gpu,
    const float* min_p_gpu,
    const int64_t* seeds_gpu,
    const void* pos_gpu,
    int pos_is_i32,
    int32_t* row_mode_buf,
    float* row_temp_buf,
    uint32_t* row_word_seed_buf,
    int M,
    int N,
    int N_valid,
    int K,
    int vocab_start,
    int max_num_reqs,
    int is_draft,
    const float* wmeta4 = nullptr,
    float* xmeta4 = nullptr,
    int32_t* survivor_counts_to_zero = nullptr,
    bool allow_tma_sim = false
) {
    if (M <= 0 || N <= 0 || K <= 0 || (K % GROUP_K) != 0 || (K / GROUP_K) > MAX_GROUPS) {
        return -2;
    }
    const int G = K / GROUP_K;
    const uint16_t* x_u16 = static_cast<const uint16_t*>(x_bf16);

    if (packet_out != nullptr) {
        for (int i = 0; i <= M; ++i) {
            packet_out[i] = 0;
        }
    }
    if (survivor_counts_to_zero != nullptr) {
        for (int i = 0; i < M; ++i) {
            survivor_counts_to_zero[i] = 0;
        }
    }

    std::vector<int8_t> local_qx;
    std::vector<float> local_sx;
    std::vector<float> local_nx;
    std::vector<float> local_ne;
    if (q_x == nullptr) { local_qx.resize(static_cast<size_t>(M) * K); q_x = local_qx.data(); }
    if (s_x == nullptr) { local_sx.resize(static_cast<size_t>(M) * G); s_x = local_sx.data(); }
    if (norm_x == nullptr) { local_nx.resize(static_cast<size_t>(M) * G); norm_x = local_nx.data(); }
    if (norm_err_x == nullptr) { local_ne.resize(static_cast<size_t>(M) * G); norm_err_x = local_ne.data(); }

    std::vector<int32_t> modes(M, kCert2ModeRawLogit);
    std::vector<float> temps(M, 0.0f);
    std::vector<uint32_t> wseeds(M, 0u);
    const bool gumbel_avail = (
        expanded_idx_mapping != nullptr
        && temp_gpu != nullptr
        && min_p_gpu != nullptr
        && seeds_gpu != nullptr
        && pos_gpu != nullptr
        && max_num_reqs > 0
    );

    for (int m = 0; m < M; ++m) {
        local_lb_max[m] = -std::numeric_limits<float>::infinity();
        if (expanded_idx_mapping != nullptr) {
            const int64_t req_idx = host_read_idx(expanded_idx_mapping, idx_mapping_is_i32, m);
            if (req_idx < 0 && is_draft != 0) {
                modes[m] = kCert2ModeInactive;
            } else if (gumbel_avail && req_idx >= 0 && req_idx < max_num_reqs) {
                const float t_val = temp_gpu[req_idx];
                const float mp = min_p_gpu[req_idx];
                temps[m] = t_val;
                if (t_val > 0.0f && !(mp > 0.0f)) {
                    modes[m] = kCert2ModeCoupledGumbel;
                    wseeds[m] = host_randint64(
                        seeds_gpu[req_idx],
                        host_read_pos(pos_gpu, pos_is_i32, m)
                    );
                }
            }
        }
        if (row_mode_buf != nullptr) row_mode_buf[m] = modes[m];
        if (row_temp_buf != nullptr) row_temp_buf[m] = temps[m];
        if (row_word_seed_buf != nullptr) row_word_seed_buf[m] = wseeds[m];

        if (modes[m] == kCert2ModeInactive) {
            std::memset(q_x + static_cast<size_t>(m) * K, 0, static_cast<size_t>(K));
            for (int g = 0; g < G; ++g) {
                const size_t idx = static_cast<size_t>(m) * G + g;
                const float min_sc = host_u32_to_f32(0x04800000u);
                s_x[idx] = min_sc;
                norm_x[idx] = 0.0f;
                norm_err_x[idx] = 0.0f;
                if (xmeta4 != nullptr) {
                    xmeta4[idx * 4u + 0u] = min_sc;
                    xmeta4[idx * 4u + 1u] = 0.0f;
                    xmeta4[idx * 4u + 2u] = 0.0f;
                    xmeta4[idx * 4u + 3u] = 0.0f;
                }
            }
            continue;
        }

        for (int g = 0; g < G; ++g) {
            const size_t base = static_cast<size_t>(m) * K + g * GROUP_K;
            float amax = 0.0f;
            for (int c = 0; c < GROUP_K; ++c) {
                amax = std::fmax(amax, std::fabs(host_bf16_u16_to_f32(x_u16[base + c])));
            }
            const float scale = host_trunc16_ru(host_fdiv_ru(amax, 127.0f));
            float lane_nx2[32];
            float lane_ne2[32];
            for (int lane = 0; lane < 32; ++lane) {
                float nx2 = 0.0f;
                float ne2 = 0.0f;
                for (int j = 0; j < 4; ++j) {
                    const float v = host_bf16_u16_to_f32(x_u16[base + lane * 4 + j]);
                    const int8_t q = host_quant_i8_rn(v, scale);
                    q_x[base + lane * 4 + j] = q;
                    const float x_hat = scale * static_cast<float>(q);
                    const float e_hi = std::fmax(host_fsub_ru(v, x_hat), host_fsub_ru(x_hat, v));
                    nx2 = host_fadd_ru(nx2, host_fmul_ru(v, v));
                    ne2 = host_fadd_ru(ne2, host_fmul_ru(e_hi, e_hi));
                }
                lane_nx2[lane] = nx2;
                lane_ne2[lane] = ne2;
            }
            for (int off = 16; off > 0; off >>= 1) {
                for (int l = 0; l < off; ++l) {
                    lane_nx2[l] = host_fadd_ru(lane_nx2[l], lane_nx2[l + off]);
                    lane_ne2[l] = host_fadd_ru(lane_ne2[l], lane_ne2[l + off]);
                }
            }
            const size_t idx = static_cast<size_t>(m) * G + g;
            const float nx_f = host_fsqrt_ru(lane_nx2[0]);
            const float ne_f = host_fsqrt_ru(lane_ne2[0]);
            s_x[idx] = scale;
            norm_x[idx] = nx_f;
            norm_err_x[idx] = ne_f;
            if (xmeta4 != nullptr) {
                xmeta4[idx * 4u + 0u] = scale;
                xmeta4[idx * 4u + 1u] = nx_f;
                xmeta4[idx * 4u + 2u] = ne_f;
                xmeta4[idx * 4u + 3u] = 0.0f;
            }
        }
    }

    if (N_valid <= 0) {
        g_last_screen_used_tma.store(0, std::memory_order_relaxed);
        return 0;
    }

    const bool use_wmeta4 = (
        wmeta4 != nullptr && (reinterpret_cast<uintptr_t>(wmeta4) & 15u) == 0u
    );
    const bool can_use_tma =
        allow_tma_sim
        && (M >= 5)
        && (cert2_compiled_with_sm121_tma() != 0)
        && cert2_is_tma_enabled()
        && use_wmeta4
        && (xmeta4 != nullptr)
        && ((reinterpret_cast<uintptr_t>(xmeta4) & 15u) == 0u)
        && (q_w != nullptr)
        && ((reinterpret_cast<uintptr_t>(q_w) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(q_x) & 15u) == 0u);

    if (can_use_tma) {
        g_last_screen_used_tma.store(1, std::memory_order_relaxed);
        if (M <= 16) {
            host_screen_tc_s8_tma_grid<16>(
                q_w, wmeta4, q_x, xmeta4, modes, temps, wseeds,
                ub_out, local_lb_max, M, N, N_valid, K, G, vocab_start
            );
        } else if (M <= 32) {
            host_screen_tc_s8_tma_grid<32>(
                q_w, wmeta4, q_x, xmeta4, modes, temps, wseeds,
                ub_out, local_lb_max, M, N, N_valid, K, G, vocab_start
            );
        } else {
            host_screen_tc_s8_tma_grid<64>(
                q_w, wmeta4, q_x, xmeta4, modes, temps, wseeds,
                ub_out, local_lb_max, M, N, N_valid, K, G, vocab_start
            );
        }
        return 0;
    }

    g_last_screen_used_tma.store(0, std::memory_order_relaxed);
    for (int m = 0; m < M; ++m) {
        if (modes[m] == kCert2ModeInactive) continue;
        float best_lb = -std::numeric_limits<float>::infinity();
        for (int row = 0; row < N_valid; ++row) {
            float ub_fin = 0.0f;
            float lb_fin = 0.0f;
            if (M <= 4) {
                // Exact 4-quarter-warp (`sub_g = 0..3`) accumulation + 2-level tree merge matching `gemv_v2` & `inline_quant_v3`:
                float ub_part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float lb_part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (int g = 0; g < G; ++g) {
                    const int sub_g = g & 3;
                    const size_t x_base = static_cast<size_t>(m) * K + g * GROUP_K;
                    const size_t w_base = static_cast<size_t>(row) * K + g * GROUP_K;
                    int32_t dot = 0;
                    for (int c = 0; c < GROUP_K; ++c) {
                        dot += static_cast<int32_t>(q_x[x_base + c]) * static_cast<int32_t>(q_w[w_base + c]);
                    }
                    const size_t xm = static_cast<size_t>(m) * G + g;
                    const size_t wm = static_cast<size_t>(row) * G + g;
                    const float sw  = use_wmeta4 ? wmeta4[wm * 4u + 0u] : s_w[wm];
                    const float rwe = use_wmeta4 ? wmeta4[wm * 4u + 1u] : rw_err[wm];
                    const float rwh = use_wmeta4 ? wmeta4[wm * 4u + 2u] : rw_hat_norm[wm];
                    host_accum_group_interval(
                        dot, s_x[xm], norm_x[xm], norm_err_x[xm],
                        sw, rwe, rwh,
                        ub_part[sub_g], lb_part[sub_g]
                    );
                }
                const float ub02 = host_fadd_ru(ub_part[0], ub_part[2]);
                const float ub13 = host_fadd_ru(ub_part[1], ub_part[3]);
                const float lb02 = host_fadd_rd(lb_part[0], lb_part[2]);
                const float lb13 = host_fadd_rd(lb_part[1], lb_part[3]);
                ub_fin = host_fadd_ru(host_fadd_ru(ub02, ub13), kSubnormSlackF32);
                lb_fin = host_fsub_rd(host_fadd_rd(lb02, lb13), kSubnormSlackF32);
            } else {
                // Exact sequential `g = 0..G-1` accumulation matching `cert2_screen_tc_s8_kernel`:
                float ub_acc = 0.0f;
                float lb_acc = 0.0f;
                for (int g = 0; g < G; ++g) {
                    const size_t x_base = static_cast<size_t>(m) * K + g * GROUP_K;
                    const size_t w_base = static_cast<size_t>(row) * K + g * GROUP_K;
                    int32_t dot = 0;
                    for (int c = 0; c < GROUP_K; ++c) {
                        dot += static_cast<int32_t>(q_x[x_base + c]) * static_cast<int32_t>(q_w[w_base + c]);
                    }
                    const size_t xm = static_cast<size_t>(m) * G + g;
                    const size_t wm = static_cast<size_t>(row) * G + g;
                    const float sw  = use_wmeta4 ? wmeta4[wm * 4u + 0u] : s_w[wm];
                    const float rwe = use_wmeta4 ? wmeta4[wm * 4u + 1u] : rw_err[wm];
                    const float rwh = use_wmeta4 ? wmeta4[wm * 4u + 2u] : rw_hat_norm[wm];
                    host_accum_group_interval(
                        dot, s_x[xm], norm_x[xm], norm_err_x[xm],
                        sw, rwe, rwh,
                        ub_acc, lb_acc
                    );
                }
                ub_fin = host_fadd_ru(ub_acc, kSubnormSlackF32);
                lb_fin = host_fsub_rd(lb_acc, kSubnormSlackF32);
            }

            if (modes[m] == kCert2ModeCoupledGumbel) {
                const float g_noise = host_gumbel_noise_f32(
                    host_randint32(wseeds[m], vocab_start + row)
                );
                ub_fin = host_coupled_gumbel_hi(ub_fin, temps[m], g_noise);
                lb_fin = host_coupled_gumbel_lo(lb_fin, temps[m], g_noise);
            }
            ub_out[static_cast<size_t>(m) * N + row] = ub_fin;
            best_lb = std::fmax(best_lb, lb_fin);
        }
        local_lb_max[m] = best_lb;
    }
    return 0;
}

int host_compact_and_eval_bf12_impl(
    const void* x_bf16,
    const float* ub_in,
    const float* lb_in,
    int lb_tp_size,
    const void* expanded_idx_mapping,
    int idx_mapping_is_i32,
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
    int is_draft,
    int skip_packet_init
) {
    if (
        M <= 0 || N <= 0 || K <= 0 || (K % GROUP_K) != 0
        || (K / GROUP_K) > MAX_GROUPS || s_cap <= 0 || max_num_reqs <= 0 || lb_tp_size <= 0
    ) {
        return -2;
    }
    if (skip_packet_init == 0) {
        for (int i = 0; i <= M; ++i) {
            packet_out[i] = 0;
        }
    }

    int* ovf_ptr = reinterpret_cast<int*>(packet_out);
    for (int m = 0; m < M; ++m) {
        const int64_t req_idx = host_read_idx(expanded_idx_mapping, idx_mapping_is_i32, m);
        if (req_idx < 0) {
            if (is_draft != 0) {
                continue;
            }
            *ovf_ptr = 1;
            continue;
        }
        if (req_idx >= max_num_reqs) {
            *ovf_ptr = 1;
            continue;
        }

        const float T = temp_gpu[req_idx];
        float lb_star = lb_in[m];
        for (int r = 1; r < lb_tp_size; ++r) {
            lb_star = std::fmax(lb_star, lb_in[r * M + m]);
        }
        const int32_t row_mode = (row_mode_in != nullptr) ? row_mode_in[m] : kCert2ModeRawLogit;
        int* count_ptr = reinterpret_cast<int*>(packet_out + 1 + m);

        for (int i = 0; i < N_valid; ++i) {
            const float ub = ub_in[static_cast<size_t>(m) * N + i];
            bool survives = false;
            if (T <= 0.0f || row_mode == kCert2ModeCoupledGumbel) {
                survives = (ub >= lb_star);
            } else {
                const float mp = min_p_gpu[req_idx];
                if (!(mp > 0.0f) || (mp >= 1.0f && ub >= lb_star)) {
                    survives = (mp <= 0.0f) ? true : (ub >= lb_star);
                }
                if (mp > 0.0f) {
                    constexpr float kEps8 = 8.0f * 1.1920928955078125e-7f;
                    constexpr float kTiny = 1.0e-37f;
                    float q_lo = host_fdiv_rd(lb_star, T);
                    const float pad_lo = host_fadd_ru(host_fmul_ru(kEps8, std::fabs(q_lo)), kTiny);
                    q_lo = host_fsub_rd(q_lo, pad_lo);
                    const float log_mp = std::log(mp);
                    const float pad_log = host_fadd_ru(host_fmul_ru(kEps8, std::fabs(log_mp)), kTiny);
                    const float log_mp_lo = host_fsub_rd(log_mp, pad_log);
                    const float cutoff_lo = host_fadd_rd(q_lo, log_mp_lo);
                    float q_hi = host_fdiv_ru(ub, T);
                    const float pad_hi = host_fadd_ru(host_fmul_ru(kEps8, std::fabs(q_hi)), kTiny);
                    q_hi = host_fadd_ru(q_hi, pad_hi);
                    survives = (q_hi >= cutoff_lo);
                }
            }
            if (survives) {
                const int slot = (*count_ptr)++;
                if (slot < s_cap) {
                    survivor_rows[m * s_cap + slot] = i;
                } else {
                    *ovf_ptr = 1;
                }
            }
        }
    }

    if (is_draft == 0 && *ovf_ptr != 0) {
        return 0;
    }

    const uint16_t* x_u16 = static_cast<const uint16_t*>(x_bf16);
    const int KC = K / GROUP_K;
    for (int m = 0; m < M; ++m) {
        const int raw_cnt = *reinterpret_cast<const int*>(packet_out + 1 + m);
        const int cnt = (is_draft != 0) ? std::min(std::max(raw_cnt, 0), s_cap) : std::min(raw_cnt, s_cap);
        const uint16_t* x_row = x_u16 + static_cast<size_t>(m) * K;
        for (int slot = 0; slot < cnt; ++slot) {
            const int row = survivor_rows[m * s_cap + slot];
            const int nt_idx = row >> 4;
            const int half = (row >> 3) & 1;
            const int r8 = row & 7;
            float lane_acc[32];
            for (int l = 0; l < 32; ++l) lane_acc[l] = 0.0f;

            for (int kc_idx = 0; kc_idx < KC; ++kc_idx) {
                const uint8_t* tile =
                    bf12_packed_dense + (static_cast<size_t>(nt_idx) * KC + kc_idx) * 3072;
                const uint8_t* sm_base = tile + half * 1024 + r8 * 128;
                const uint8_t* exp_base = tile + 2048 + r8 * 128 + half * 16;
                for (int quad = 0; quad < 4; ++quad) {
                    for (int lane = 0; lane < 32; ++lane) {
                        const int c = quad * 32 + lane;
                        const uint8_t sm_byte = sm_base[c];
                        const uint8_t exp_byte = exp_base[quad * 32 + (lane >> 1)];
                        const uint32_t code = (lane & 1) ? ((exp_byte >> 4) & 0xFu) : (exp_byte & 0xFu);
                        const uint16_t exp_u8 = static_cast<uint16_t>(
                            host_lut_byte(lut0, lut1, lut2, lut3, code)
                        );
                        const uint16_t bf16_u16 =
                            (static_cast<uint16_t>(sm_byte & 0x80u) << 8) |
                            (exp_u8 << 7) |
                            static_cast<uint16_t>(sm_byte & 0x7Fu);
                        const float w_f = host_bf16_u16_to_f32(bf16_u16);
                        const float x_f = host_bf16_u16_to_f32(x_row[kc_idx * 128 + c]);
                        lane_acc[lane] += x_f * w_f;
                    }
                }
            }

            const int32_t p_start = bf12_csr_row_ptr[row];
            const int32_t p_end = bf12_csr_row_ptr[row + 1];
            for (int lane = 0; lane < 32; ++lane) {
                for (int32_t p = p_start + lane; p < p_end; p += 32) {
                    const uint32_t cv = bf12_csr_col_val[p];
                    const uint32_t col = cv & 0xFFFFu;
                    const uint16_t bf16_u16 = static_cast<uint16_t>(cv >> 16);
                    lane_acc[lane] += host_bf16_u16_to_f32(x_row[col]) * host_bf16_u16_to_f32(bf16_u16);
                }
            }

            for (int off = 16; off > 0; off >>= 1) {
                for (int l = 0; l < off; ++l) {
                    lane_acc[l] += lane_acc[l + off];
                }
            }

            const uint32_t gid = static_cast<uint32_t>(vocab_start + row);
            const uint32_t val_bits = host_f32_to_u32(lane_acc[0]);
            const uint64_t packed = (static_cast<uint64_t>(val_bits) << 32) | static_cast<uint64_t>(gid);
            packet_out[1 + M + m * s_cap + slot] = static_cast<int64_t>(packed);
        }
    }
    return 0;
}

}  // namespace

extern "C" int cert2_abi_version() {
    return 4;
}

extern "C" int cert2_has_sm121_tma() {
    return cert2_compiled_with_sm121_tma();
}

extern "C" int cert2_last_screen_used_tma() {
    return g_last_screen_used_tma.load(std::memory_order_relaxed);
}

extern "C" size_t cert2_screen_tma_smem_bytes(int bm) {
    return cert2_query_tma_smem_bytes(bm);
}

extern "C" int cert2_pack_weights_v4(
    const void* w_bf16,
    int N,
    int K,
    int8_t* q_w,
    float* s_w,
    float* rw_err,
    float* rw_hat_norm,
    float* wmeta4,
    void* stream
) {
    (void)stream;
    if (N <= 0 || K <= 0 || (K % GROUP_K) != 0 || (K / GROUP_K) > MAX_GROUPS) {
        return -2;
    }
    const int G = K / GROUP_K;
    const double u_fp32 = 1.1920928955078125e-7;
    const double ku = static_cast<double>(K) * u_fp32;
    const double gamma_k = ku / (1.0 - ku);
    const uint16_t* w_u16 = static_cast<const uint16_t*>(w_bf16);

    for (int row = 0; row < N; ++row) {
        for (int g = 0; g < G; ++g) {
            const size_t base = static_cast<size_t>(row) * K + g * GROUP_K;
            float amax = 0.0f;
            for (int c = 0; c < GROUP_K; ++c) {
                amax = std::fmax(amax, std::fabs(host_bf16_u16_to_f32(w_u16[base + c])));
            }
            const float scale = host_trunc16_ru(host_fdiv_ru(amax, 127.0f));
            double lane_w2[32] = {0.0};
            double lane_err2[32] = {0.0};
            double lane_what2[32] = {0.0};
            for (int lane = 0; lane < 32; ++lane) {
                for (int j = 0; j < 4; ++j) {
                    const float v = host_bf16_u16_to_f32(w_u16[base + lane * 4 + j]);
                    const int8_t q = host_quant_i8_rn(v, scale);
                    q_w[base + lane * 4 + j] = q;
                    const float w_hat = scale * static_cast<float>(q);
                    const double wd = static_cast<double>(v);
                    const double whd = static_cast<double>(w_hat);
                    const double ed = wd - whd;
                    lane_w2[lane] += wd * wd;
                    lane_err2[lane] += ed * ed;
                    lane_what2[lane] += whd * whd;
                }
            }
            for (int off = 16; off > 0; off >>= 1) {
                for (int l = 0; l < off; ++l) {
                    lane_w2[l] += lane_w2[l + off];
                    lane_err2[l] += lane_err2[l + off];
                    lane_what2[l] += lane_what2[l + off];
                }
            }
            const size_t idx = static_cast<size_t>(row) * G + g;
            const double err_bound = std::sqrt(lane_err2[0]) + gamma_k * std::sqrt(lane_w2[0]);
            const float rwe_f = host_d2f_ru(err_bound);
            const float rwh_f = host_d2f_ru(std::sqrt(lane_what2[0]));
            if (s_w != nullptr) s_w[idx] = scale;
            if (rw_err != nullptr) rw_err[idx] = rwe_f;
            if (rw_hat_norm != nullptr) rw_hat_norm[idx] = rwh_f;
            if (wmeta4 != nullptr) {
                wmeta4[idx * 4u + 0u] = scale;
                wmeta4[idx * 4u + 1u] = rwe_f;
                wmeta4[idx * 4u + 2u] = rwh_f;
                wmeta4[idx * 4u + 3u] = 0.0f;
            }
        }
    }
    return 0;
}

extern "C" int cert2_pack_wmeta4_from_planar(
    const float* s_w,
    const float* rw_err,
    const float* rw_hat_norm,
    float* wmeta4,
    int N,
    int G,
    void* stream
) {
    (void)stream;
    if (N <= 0 || G <= 0 || G > MAX_GROUPS || s_w == nullptr || rw_err == nullptr || rw_hat_norm == nullptr || wmeta4 == nullptr) {
        return -2;
    }
    const size_t total = static_cast<size_t>(N) * static_cast<size_t>(G);
    for (size_t idx = 0; idx < total; ++idx) {
        wmeta4[idx * 4u + 0u] = s_w[idx];
        wmeta4[idx * 4u + 1u] = rw_err[idx];
        wmeta4[idx * 4u + 2u] = rw_hat_norm[idx];
        wmeta4[idx * 4u + 3u] = 0.0f;
    }
    return 0;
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
    (void)stream;
    if (N <= 0 || K <= 0 || (K % GROUP_K) != 0 || (K / GROUP_K) > MAX_GROUPS) {
        return -2;
    }
    const int G = K / GROUP_K;
    const double u_fp32 = 1.1920928955078125e-7;
    const double ku = static_cast<double>(K) * u_fp32;
    const double gamma_k = ku / (1.0 - ku);
    const uint16_t* w_u16 = static_cast<const uint16_t*>(w_bf16);

    for (int row = 0; row < N; ++row) {
        for (int g = 0; g < G; ++g) {
            const size_t base = static_cast<size_t>(row) * K + g * GROUP_K;
            float amax = 0.0f;
            for (int c = 0; c < GROUP_K; ++c) {
                amax = std::fmax(amax, std::fabs(host_bf16_u16_to_f32(w_u16[base + c])));
            }
            const float scale = host_trunc16_ru(host_fdiv_ru(amax, 127.0f));
            double lane_w2[32] = {0.0};
            double lane_err2[32] = {0.0};
            double lane_what2[32] = {0.0};
            for (int lane = 0; lane < 32; ++lane) {
                for (int j = 0; j < 4; ++j) {
                    const float v = host_bf16_u16_to_f32(w_u16[base + lane * 4 + j]);
                    const int8_t q = host_quant_i8_rn(v, scale);
                    q_w[base + lane * 4 + j] = q;
                    const float w_hat = scale * static_cast<float>(q);
                    const double wd = static_cast<double>(v);
                    const double whd = static_cast<double>(w_hat);
                    const double ed = wd - whd;
                    lane_w2[lane] += wd * wd;
                    lane_err2[lane] += ed * ed;
                    lane_what2[lane] += whd * whd;
                }
            }
            for (int off = 16; off > 0; off >>= 1) {
                for (int l = 0; l < off; ++l) {
                    lane_w2[l] += lane_w2[l + off];
                    lane_err2[l] += lane_err2[l + off];
                    lane_what2[l] += lane_what2[l + off];
                }
            }
            const size_t idx = static_cast<size_t>(row) * G + g;
            s_w[idx] = scale;
            const double err_bound = std::sqrt(lane_err2[0]) + gamma_k * std::sqrt(lane_w2[0]);
            rw_err[idx] = host_d2f_ru(err_bound);
            rw_hat_norm[idx] = host_d2f_ru(std::sqrt(lane_what2[0]));
        }
    }
    return 0;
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
    (void)stream;
    return host_quant_act_and_screen_impl(
        x_bf16, q_w, s_w, rw_err, rw_hat_norm, q_x, s_x, norm_x, norm_err_x,
        ub_out, local_lb_max, nullptr, nullptr, 0, nullptr, nullptr, nullptr,
        nullptr, 0, nullptr, nullptr, nullptr, M, N, N_valid, K, 0, 0, 0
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
    (void)stream;
    return host_quant_act_and_screen_impl(
        x_bf16, q_w, s_w, rw_err, rw_hat_norm, q_x, s_x, norm_x, norm_err_x,
        ub_out, local_lb_max, nullptr, expanded_idx_mapping, 0, temp_gpu, min_p_gpu,
        seeds_gpu, pos_gpu, 0, row_mode_buf, row_temp_buf, row_word_seed_buf,
        M, N, N_valid, K, vocab_start, max_num_reqs, 0
    );
}

extern "C" int cert2_quant_act_and_screen_v3(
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
    float* cta_lb_buf,
    int32_t* cta_arrival_cnt,
    int64_t* packet_out,
    const void* expanded_idx_mapping,
    int idx_mapping_is_i32,
    const float* temp_gpu,
    const float* min_p_gpu,
    const int64_t* seeds_gpu,
    const void* pos_gpu,
    int pos_is_i32,
    int32_t* row_mode_buf,
    float* row_temp_buf,
    uint32_t* row_word_seed_buf,
    int M,
    int N,
    int N_valid,
    int K,
    int vocab_start,
    int max_num_reqs,
    int is_draft,
    int use_inline_gemv_quant,
    void* stream
) {
    (void)cta_lb_buf;
    (void)use_inline_gemv_quant;
    (void)stream;
    if (cta_arrival_cnt != nullptr) {
        *cta_arrival_cnt = 0;
    }
    return host_quant_act_and_screen_impl(
        x_bf16, q_w, s_w, rw_err, rw_hat_norm, q_x, s_x, norm_x, norm_err_x,
        ub_out, local_lb_max, packet_out, expanded_idx_mapping, idx_mapping_is_i32,
        temp_gpu, min_p_gpu, seeds_gpu, pos_gpu, pos_is_i32,
        row_mode_buf, row_temp_buf, row_word_seed_buf,
        M, N, N_valid, K, vocab_start, max_num_reqs, is_draft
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
    (void)stream;
    return host_compact_and_eval_bf12_impl(
        x_bf16, ub_in, global_lb_star, 1, expanded_idx_mapping, 0, temp_gpu, min_p_gpu,
        nullptr, survivor_rows, bf12_packed_dense, bf12_csr_row_ptr, bf12_csr_col_val,
        lut0, lut1, lut2, lut3, packet_out, M, N, N_valid, K, vocab_start, s_cap, max_num_reqs, 0, 0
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
    (void)stream;
    return host_compact_and_eval_bf12_impl(
        x_bf16, ub_in, global_lb_star, 1, expanded_idx_mapping, 0, temp_gpu, min_p_gpu,
        row_mode_in, survivor_rows, bf12_packed_dense, bf12_csr_row_ptr, bf12_csr_col_val,
        lut0, lut1, lut2, lut3, packet_out, M, N, N_valid, K, vocab_start, s_cap, max_num_reqs, 0, 0
    );
}

extern "C" int cert2_compact_and_eval_bf12_v3(
    const void* x_bf16,
    const float* ub_in,
    const float* lb_in,
    int lb_tp_size,
    const void* expanded_idx_mapping,
    int idx_mapping_is_i32,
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
    int is_draft,
    int skip_packet_init,
    void* stream
) {
    (void)stream;
    return host_compact_and_eval_bf12_impl(
        x_bf16, ub_in, lb_in, lb_tp_size, expanded_idx_mapping, idx_mapping_is_i32,
        temp_gpu, min_p_gpu, row_mode_in, survivor_rows,
        bf12_packed_dense, bf12_csr_row_ptr, bf12_csr_col_val,
        lut0, lut1, lut2, lut3, packet_out, M, N, N_valid, K,
        vocab_start, s_cap, max_num_reqs, is_draft, skip_packet_init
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
    (void)stream;
    if (M <= 0 || tp_size <= 0 || org_vocab_size <= 0 || s_cap <= 0) return -2;
    const size_t pkt_stride = static_cast<size_t>(1 + M + M * s_cap);
    for (int r = 0; r < tp_size; ++r) {
        const int64_t* pkt = gathered_packets + static_cast<size_t>(r) * pkt_stride;
        for (int m = 0; m < M; ++m) {
            int count = *reinterpret_cast<const int*>(pkt + 1 + m);
            if (count < 0) count = 0;
            if (count > s_cap) count = s_cap;
            const int64_t* payload = pkt + 1 + M + static_cast<size_t>(m) * s_cap;
            float* row_out = logits_out + static_cast<size_t>(m) * org_vocab_size;
            for (int s = 0; s < count; ++s) {
                const uint64_t entry = static_cast<uint64_t>(payload[s]);
                const uint32_t gid = static_cast<uint32_t>(entry & 0xFFFFFFFFull);
                const uint32_t val_bits = static_cast<uint32_t>(entry >> 32);
                if (gid < static_cast<uint32_t>(org_vocab_size)) {
                    row_out[gid] = host_u32_to_f32(val_bits);
                }
            }
        }
    }
    return 0;
}

extern "C" int cert2_scatter_survivors_v3(
    const int64_t* gathered_packets,
    float* logits_out,
    const void* idx_mapping,
    int idx_mapping_is_i32,
    int tp_size,
    int M,
    int org_vocab_size,
    int s_cap,
    int is_draft,
    void* stream
) {
    (void)stream;
    if (M <= 0 || tp_size <= 0 || org_vocab_size <= 0 || s_cap <= 0) return -2;
    const size_t pkt_stride = static_cast<size_t>(1 + M + M * s_cap);
    for (int m = 0; m < M; ++m) {
        if (is_draft != 0 && idx_mapping != nullptr) {
            if (host_read_idx(idx_mapping, idx_mapping_is_i32, m) < 0) continue;
        }
        float* row_out = logits_out + static_cast<size_t>(m) * org_vocab_size;
        int total_scattered = 0;
        for (int r = 0; r < tp_size; ++r) {
            const int64_t* pkt = gathered_packets + static_cast<size_t>(r) * pkt_stride;
            int count = *reinterpret_cast<const int*>(pkt + 1 + m);
            if (count < 0) count = 0;
            if (count > s_cap) count = s_cap;
            total_scattered += count;
            const int64_t* payload = pkt + 1 + M + static_cast<size_t>(m) * s_cap;
            for (int s = 0; s < count; ++s) {
                const uint64_t entry = static_cast<uint64_t>(payload[s]);
                const uint32_t gid = static_cast<uint32_t>(entry & 0xFFFFFFFFull);
                const uint32_t val_bits = static_cast<uint32_t>(entry >> 32);
                if (gid < static_cast<uint32_t>(org_vocab_size)) {
                    row_out[gid] = host_u32_to_f32(val_bits);
                }
            }
        }
        if (is_draft != 0 && total_scattered == 0 && org_vocab_size > 0) {
            row_out[0] = 0.0f;
        }
    }
    return 0;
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
    (void)stream;
    if (M <= 0 || tp_size <= 0 || org_vocab_size <= 0 || s_cap <= 0) return -2;
    const size_t pkt_stride = static_cast<size_t>(1 + M + M * s_cap);
    int ovf = 0;
    for (int r = 0; r < tp_size; ++r) {
        const int64_t* p_chk = gathered_packets + static_cast<size_t>(r) * pkt_stride;
        if (*reinterpret_cast<const int*>(p_chk) != 0) ovf = 1;
    }
    for (int m = 0; m < M; ++m) {
        int total_m = 0;
        for (int r = 0; r < tp_size; ++r) {
            const int64_t* p_chk = gathered_packets + static_cast<size_t>(r) * pkt_stride;
            const int cnt = *reinterpret_cast<const int*>(p_chk + 1 + m);
            if (cnt < 0 || cnt > s_cap) ovf = 1;
            else total_m += cnt;
        }
        if (total_m <= 0) ovf = 1;
    }
    if (any_overflow_out != nullptr) *any_overflow_out = ovf;
    if (ovf != 0) return 0;
    return cert2_scatter_survivors(gathered_packets, logits_out, tp_size, M, org_vocab_size, s_cap, nullptr);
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
    (void)stream;
    if (prev_m <= 0 || tp_size <= 0 || org_vocab_size <= 0 || s_cap <= 0) return -2;
    const float neg_inf = -std::numeric_limits<float>::infinity();
    const size_t pkt_stride = static_cast<size_t>(1 + prev_m + prev_m * s_cap);
    for (int m = 0; m < prev_m; ++m) {
        float* row_out = logits_buf + static_cast<size_t>(m) * org_vocab_size;
        for (int r = 0; r < tp_size; ++r) {
            const int64_t* pkt = prev_gathered_packets + static_cast<size_t>(r) * pkt_stride;
            int count = *reinterpret_cast<const int*>(pkt + 1 + m);
            if (count < 0) count = 0;
            if (count > s_cap) count = s_cap;
            const int64_t* payload = pkt + 1 + prev_m + static_cast<size_t>(m) * s_cap;
            for (int s = 0; s < count; ++s) {
                const uint64_t entry = static_cast<uint64_t>(payload[s]);
                const uint32_t gid = static_cast<uint32_t>(entry & 0xFFFFFFFFull);
                if (gid < static_cast<uint32_t>(org_vocab_size)) {
                    row_out[gid] = neg_inf;
                }
            }
        }
        row_out[0] = neg_inf;
    }
    return 0;
}

extern "C" int cert2_reset_and_scatter_survivors(
    const int64_t* prev_gathered_packets,
    int prev_tp_size,
    int prev_m,
    int prev_s_cap,
    const int64_t* gathered_packets,
    float* logits_buf,
    int32_t* any_overflow_out,
    const void* idx_mapping,
    int idx_mapping_is_i32,
    int tp_size,
    int M,
    int org_vocab_size,
    int s_cap,
    int is_draft,
    void* stream
) {
    (void)stream;
    if (M <= 0 || tp_size <= 0 || org_vocab_size <= 0 || s_cap <= 0) return -2;
    if (prev_gathered_packets != nullptr && prev_m > 0 && prev_tp_size > 0 && prev_s_cap > 0) {
        cert2_reset_survivors(prev_gathered_packets, logits_buf, prev_tp_size, prev_m, org_vocab_size, prev_s_cap, nullptr);
    }
    if (is_draft != 0) {
        return cert2_scatter_survivors_v3(
            gathered_packets, logits_buf, idx_mapping, idx_mapping_is_i32,
            tp_size, M, org_vocab_size, s_cap, 1, nullptr
        );
    }
    return cert2_scatter_survivors_checked(
        gathered_packets, logits_buf, any_overflow_out, tp_size, M, org_vocab_size, s_cap, nullptr
    );
}

extern "C" int cert2_packet_argmax_v3(
    const int64_t* gathered_packets,
    const void* idx_mapping,
    int idx_mapping_is_i32,
    int64_t* argmax_out,
    float* max_logit_out,
    int32_t* any_overflow_out,
    int tp_size,
    int M,
    int org_vocab_size,
    int s_cap,
    int is_draft,
    void* stream
) {
    (void)stream;
    if (M <= 0 || tp_size <= 0 || org_vocab_size <= 0 || s_cap <= 0) return -2;
    const float neg_inf = -std::numeric_limits<float>::infinity();
    const size_t pkt_stride = static_cast<size_t>(1 + M + M * s_cap);

    if (is_draft == 0) {
        for (int r = 0; r < tp_size; ++r) {
            const int64_t* pkt = gathered_packets + static_cast<size_t>(r) * pkt_stride;
            if (*reinterpret_cast<const int*>(pkt) != 0) {
                for (int m = 0; m < M; ++m) {
                    argmax_out[m] = -1;
                    if (max_logit_out != nullptr) max_logit_out[m] = neg_inf;
                }
                if (any_overflow_out != nullptr) *any_overflow_out = 1;
                return 0;
            }
        }
    }

    int any_invalid = 0;
    for (int m = 0; m < M; ++m) {
        if (is_draft != 0 && idx_mapping != nullptr) {
            if (host_read_idx(idx_mapping, idx_mapping_is_i32, m) < 0) {
                argmax_out[m] = 0;
                if (max_logit_out != nullptr) max_logit_out[m] = 0.0f;
                continue;
            }
        }
        float best_val = neg_inf;
        uint32_t best_gid = 0xFFFFFFFFu;
        bool bad_cnt = false;
        for (int r = 0; r < tp_size; ++r) {
            const int64_t* pkt = gathered_packets + static_cast<size_t>(r) * pkt_stride;
            const int raw_cnt = *reinterpret_cast<const int*>(pkt + 1 + m);
            int cnt = raw_cnt;
            if (is_draft != 0) {
                cnt = std::min(std::max(raw_cnt, 0), s_cap);
            } else if (raw_cnt < 0 || raw_cnt > s_cap) {
                bad_cnt = true;
                break;
            }
            const int64_t* payload = pkt + 1 + M + static_cast<size_t>(m) * s_cap;
            for (int s = 0; s < cnt; ++s) {
                const uint64_t entry = static_cast<uint64_t>(payload[s]);
                const uint32_t gid = static_cast<uint32_t>(entry & 0xFFFFFFFFull);
                const float val = host_u32_to_f32(static_cast<uint32_t>(entry >> 32));
                if (gid < static_cast<uint32_t>(org_vocab_size) && !std::isnan(val)) {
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
        if (bad_cnt || best_gid == 0xFFFFFFFFu) {
            if (is_draft != 0) {
                argmax_out[m] = 0;
                if (max_logit_out != nullptr) max_logit_out[m] = 0.0f;
            } else {
                any_invalid = 1;
                argmax_out[m] = -1;
                if (max_logit_out != nullptr) max_logit_out[m] = neg_inf;
            }
        } else {
            argmax_out[m] = static_cast<int64_t>(best_gid);
            if (max_logit_out != nullptr) max_logit_out[m] = best_val;
        }
    }
    if (any_overflow_out != nullptr) {
        *any_overflow_out = (is_draft != 0) ? 0 : any_invalid;
    }
    return 0;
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
    return cert2_packet_argmax_v3(
        gathered_packets, nullptr, 0, argmax_out, max_logit_out, any_overflow_out,
        tp_size, M, org_vocab_size, s_cap, 0, stream
    );
}

extern "C" int cert2_extract_step0_sample_inputs(
    const void* last_hidden_states,
    const int32_t* idx_mapping,
    const int64_t* last_token_indices,
    const int64_t* positions,
    void* sample_hs_out,
    int64_t* sample_src_positions_out,
    int64_t* saved_base_positions_out,
    int B_pad,
    int H,
    void* stream
) {
    (void)stream;
    if (B_pad <= 0 || H < 0) return -2;
    const uint16_t* src_hs = static_cast<const uint16_t*>(last_hidden_states);
    uint16_t* dst_hs = static_cast<uint16_t*>(sample_hs_out);
    for (int m = 0; m < B_pad; ++m) {
        const bool valid_req = (idx_mapping == nullptr) || (idx_mapping[m] >= 0);
        const int64_t src_row = valid_req ? last_token_indices[m] : 0;
        if (dst_hs != nullptr && src_hs != nullptr && H > 0) {
            if (valid_req) {
                std::memcpy(dst_hs + static_cast<size_t>(m) * H, src_hs + static_cast<size_t>(src_row) * H, static_cast<size_t>(H) * sizeof(uint16_t));
            } else {
                std::memset(dst_hs + static_cast<size_t>(m) * H, 0, static_cast<size_t>(H) * sizeof(uint16_t));
            }
        }
        const int64_t base_pos = (valid_req && positions != nullptr) ? positions[src_row] : 0;
        if (saved_base_positions_out != nullptr) saved_base_positions_out[m] = base_pos;
        if (sample_src_positions_out != nullptr) sample_src_positions_out[m] = valid_req ? (base_pos + 1) : 0;
    }
    return 0;
}

extern "C" int cert2_mtp_advance_step(
    int is_post_prefill,
    const int64_t* sampled_tokens,
    const int32_t* idx_mapping,
    const int64_t* last_token_indices,
    const void* src_hidden_states,
    int src_hs_is_compact,
    const int64_t* src_positions,
    void* draft_tokens,
    int draft_tokens_stride0,
    int draft_tokens_is_i32,
    int step_s,
    int write_next_step,
    int32_t* next_input_ids,
    void* next_hidden_states,
    int64_t* positions,
    int64_t* sample_src_positions,
    int32_t* seq_lens,
    int32_t* indexer_decode_seq_lens,
    int indexer_width,
    int32_t* query_start_loc,
    int64_t* current_draft_step_gpu,
    const int64_t* block_table_ptrs,
    const int64_t* block_table_strides,
    const int32_t* num_blocks_gpu,
    int num_blocks_stride0,
    const int32_t* kernel_block_sizes,
    const uint8_t* slot_mapping_enabled,
    const uint8_t* slot_mapping_circular,
    int64_t* decode_slot_mappings,
    int64_t slot_mappings_stride0,
    int B_pad,
    int H,
    int max_model_len,
    int num_kv_groups,
    int advance_positions,
    void* stream
) {
    (void)stream;
    if (B_pad <= 0 || H < 0 || max_model_len <= 0 || num_kv_groups < 0 || num_kv_groups > 256) {
        return -2;
    }

    // Snapshot base_pos across all B_pad rows first so in-place post-prefill `positions` updates never alias:
    std::vector<int64_t> base_pos_snap(static_cast<size_t>(B_pad), 0);
    for (int m = 0; m < B_pad; ++m) {
        if (idx_mapping[m] >= 0) {
            if (is_post_prefill != 0) {
                if (src_positions != nullptr && src_positions != positions) {
                    base_pos_snap[m] = src_positions[m];
                } else if (positions != nullptr) {
                    const int64_t p_idx = (last_token_indices != nullptr) ? last_token_indices[m] : m;
                    base_pos_snap[m] = positions[p_idx];
                }
            } else if (positions != nullptr) {
                base_pos_snap[m] = positions[m];
            }
        }
    }

    const uint16_t* src_hs = static_cast<const uint16_t*>(src_hidden_states);
    uint16_t* dst_hs = static_cast<uint16_t*>(next_hidden_states);

    for (int m = 0; m < B_pad; ++m) {
        const int32_t req_idx = idx_mapping[m];
        const bool valid_req = (req_idx >= 0);
        const int64_t tok = (valid_req && sampled_tokens != nullptr) ? sampled_tokens[m] : 0;

        if (valid_req && draft_tokens != nullptr) {
            if (draft_tokens_is_i32 != 0) {
                static_cast<int32_t*>(draft_tokens)[m * draft_tokens_stride0 + step_s] =
                    static_cast<int32_t>(tok);
            } else {
                static_cast<int64_t*>(draft_tokens)[m * draft_tokens_stride0 + step_s] = tok;
            }
        }
        if (write_next_step == 0) {
            continue;
        }

        if (src_hs != nullptr && dst_hs != nullptr && H > 0) {
            const int64_t src_row = (is_post_prefill != 0 && src_hs_is_compact == 0)
                ? (valid_req ? last_token_indices[m] : 0)
                : static_cast<int64_t>(m);
            if (valid_req) {
                std::memmove(
                    dst_hs + static_cast<size_t>(m) * H,
                    src_hs + static_cast<size_t>(src_row) * H,
                    static_cast<size_t>(H) * sizeof(uint16_t)
                );
            } else {
                std::memset(
                    dst_hs + static_cast<size_t>(m) * H,
                    0,
                    static_cast<size_t>(H) * sizeof(uint16_t)
                );
            }
        }

        if (m == 0 && current_draft_step_gpu != nullptr) {
            *current_draft_step_gpu = static_cast<int64_t>(step_s + 1);
        }
        if (is_post_prefill != 0 && query_start_loc != nullptr) {
            query_start_loc[m] = m;
            if (m == B_pad - 1) query_start_loc[B_pad] = B_pad;
        }
        if (next_input_ids != nullptr) {
            next_input_ids[m] = valid_req ? static_cast<int32_t>(tok) : 0;
        }

        const int64_t base_pos = base_pos_snap[m];
        const int64_t next_pos = (valid_req && advance_positions != 0) ? (base_pos + 1) : base_pos;
        const bool in_bounds = valid_req && (next_pos >= 0) && (next_pos < max_model_len);

        if (!valid_req) {
            if (positions != nullptr) positions[m] = 0;
            if (sample_src_positions != nullptr) sample_src_positions[m] = 0;
            if (seq_lens != nullptr) seq_lens[m] = 0;
        } else {
            if (positions != nullptr) {
                positions[m] = in_bounds ? next_pos : static_cast<int64_t>(max_model_len - 1);
            }
            if (sample_src_positions != nullptr) {
                sample_src_positions[m] = (advance_positions != 0) ? (next_pos + 1) : (base_pos + 1);
            }
            if (seq_lens != nullptr) {
                int32_t next_sl = (advance_positions != 0) ? (seq_lens[m] + 1) : seq_lens[m];
                if (next_sl > max_model_len) next_sl = max_model_len;
                seq_lens[m] = next_sl;
            }
        }

        if (indexer_decode_seq_lens != nullptr && indexer_width > 0 && seq_lens != nullptr) {
            const int32_t sl_val = seq_lens[m];
            for (int w = 0; w < indexer_width; ++w) {
                const int32_t v = valid_req ? (sl_val + w + (1 - indexer_width)) : 0;
                indexer_decode_seq_lens[m * indexer_width + w] = (v > 0) ? v : 0;
            }
        }

        if (decode_slot_mappings != nullptr) {
            for (int g = 0; g < num_kv_groups; ++g) {
                int64_t slot = -1;
                if (valid_req && slot_mapping_enabled[g] != 0u) {
                    const int64_t pos_m = positions[m];
                    const int32_t kbs = kernel_block_sizes[g];
                    const bool circ = (slot_mapping_circular[g] != 0u);
                    const int64_t blk_idx = circ ? 0 : (pos_m / kbs);
                    const int64_t blk_off = pos_m % kbs;
                    const int32_t n_blks = num_blocks_gpu[g * num_blocks_stride0 + req_idx];
                    if (in_bounds && blk_idx >= 0 && blk_idx < n_blks) {
                        const int32_t* bt = reinterpret_cast<const int32_t*>(
                            static_cast<uintptr_t>(block_table_ptrs[g])
                        );
                        const int32_t phys_blk = bt[req_idx * block_table_strides[g] + blk_idx];
                        slot = static_cast<int64_t>(phys_blk) * kbs + blk_off;
                    }
                }
                decode_slot_mappings[g * slot_mappings_stride0 + m] = slot;
            }
        }
    }
    return 0;
}

extern "C" int cert2_quant_act_and_screen_v4(
    const void* x_bf16,
    const int8_t* q_w,
    const float* s_w,
    const float* rw_err,
    const float* rw_hat_norm,
    const float* wmeta4,
    int8_t* q_x,
    float* s_x,
    float* norm_x,
    float* norm_err_x,
    float* xmeta4,
    float* ub_out,
    float* local_lb_max,
    float* cta_lb_buf,
    int32_t* cta_arrival_cnt,
    int64_t* packet_out,
    int32_t* survivor_counts_to_zero,
    const void* expanded_idx_mapping,
    int idx_mapping_is_i32,
    const float* temp_gpu,
    const float* min_p_gpu,
    const int64_t* seeds_gpu,
    const void* pos_gpu,
    int pos_is_i32,
    int32_t* row_mode_buf,
    float* row_temp_buf,
    uint32_t* row_word_seed_buf,
    int M,
    int N,
    int N_valid,
    int K,
    int vocab_start,
    int max_num_reqs,
    int is_draft,
    int use_inline_gemv_quant,
    void* stream
) {
    (void)cta_lb_buf;
    (void)use_inline_gemv_quant;
    (void)stream;
    if (cta_arrival_cnt != nullptr) {
        *cta_arrival_cnt = 0;
    }
    return host_quant_act_and_screen_impl(
        x_bf16, q_w, s_w, rw_err, rw_hat_norm, q_x, s_x, norm_x, norm_err_x,
        ub_out, local_lb_max, packet_out, expanded_idx_mapping, idx_mapping_is_i32,
        temp_gpu, min_p_gpu, seeds_gpu, pos_gpu, pos_is_i32,
        row_mode_buf, row_temp_buf, row_word_seed_buf,
        M, N, N_valid, K, vocab_start, max_num_reqs, is_draft,
        wmeta4, xmeta4, survivor_counts_to_zero, true
    );
}

extern "C" int cert2_local_argmax_bf12_v4(
    const void* x_bf16,
    const float* ub_in,
    const float* lb_in,
    int lb_tp_size,
    const void* expanded_idx_mapping,
    int idx_mapping_is_i32,
    int32_t* greedy_survivor_rows,
    int32_t* survivor_counts,
    const uint8_t* bf12_packed_dense,
    const int32_t* bf12_csr_row_ptr,
    const uint32_t* bf12_csr_col_val,
    uint32_t lut0,
    uint32_t lut1,
    uint32_t lut2,
    uint32_t lut3,
    int64_t* local_argmax_out,
    int M,
    int N,
    int N_valid,
    int K,
    int vocab_start,
    int row_stride,
    int is_draft,
    int skip_count_init,
    void* stream
) {
    (void)stream;
    if (
        M <= 0
        || N <= 0
        || N_valid < 0
        || N_valid > N
        || row_stride < N_valid
        || K <= 0
        || (K % GROUP_K) != 0
        || (K / GROUP_K) > MAX_GROUPS
        || lb_tp_size <= 0
        || greedy_survivor_rows == nullptr
        || survivor_counts == nullptr
        || local_argmax_out == nullptr
    ) {
        return -2;
    }

    if (skip_count_init == 0) {
        for (int m = 0; m < M; ++m) {
            survivor_counts[m] = 0;
        }
    }

    constexpr uint64_t kEmptyPacked = (0xFF800000ull << 32) | 0xFFFFFFFFull;
    for (int m = 0; m < M; ++m) {
        local_argmax_out[m] = static_cast<int64_t>(kEmptyPacked);
        if (is_draft != 0 && expanded_idx_mapping != nullptr) {
            if (host_read_idx(expanded_idx_mapping, idx_mapping_is_i32, m) < 0) {
                continue;
            }
        }
        if (N_valid <= 0) continue;

        float lb_star = lb_in[m];
        for (int r = 1; r < lb_tp_size; ++r) {
            const float v = lb_in[r * M + m];
            if (std::isnan(v)) {
                lb_star = v;
            } else if (!std::isnan(lb_star)) {
                lb_star = std::fmax(lb_star, v);
            }
        }

        int cnt = survivor_counts[m];
        for (int i = 0; i < N_valid; ++i) {
            const float ub = ub_in[static_cast<size_t>(m) * N + i];
            const bool survives = (ub >= lb_star) || std::isnan(ub) || std::isnan(lb_star);
            if (survives) {
                if (cnt < row_stride) {
                    greedy_survivor_rows[static_cast<size_t>(m) * row_stride + cnt] = i;
                }
                ++cnt;
            }
        }
        survivor_counts[m] = cnt;
    }

    if (N_valid <= 0) return 0;

    const uint16_t* x_u16 = static_cast<const uint16_t*>(x_bf16);
    const int KC = K / GROUP_K;
    for (int m = 0; m < M; ++m) {
        const int cnt = std::min(std::max(survivor_counts[m], 0), row_stride);
        if (cnt <= 0) continue;

        const uint16_t* x_row = x_u16 + static_cast<size_t>(m) * K;
        float best_val = -std::numeric_limits<float>::infinity();
        uint32_t best_gid = 0xFFFFFFFFu;

        for (int slot = 0; slot < cnt; ++slot) {
            const int row = greedy_survivor_rows[static_cast<size_t>(m) * row_stride + slot];
            const int nt_idx = row >> 4;
            const int half = (row >> 3) & 1;
            const int r8 = row & 7;
            float lane_acc[32];
            for (int l = 0; l < 32; ++l) lane_acc[l] = 0.0f;

            for (int kc_idx = 0; kc_idx < KC; ++kc_idx) {
                const uint8_t* tile =
                    bf12_packed_dense + (static_cast<size_t>(nt_idx) * KC + kc_idx) * 3072;
                const uint8_t* sm_base = tile + half * 1024 + r8 * 128;
                const uint8_t* exp_base = tile + 2048 + r8 * 128 + half * 16;
                for (int quad = 0; quad < 4; ++quad) {
                    for (int lane = 0; lane < 32; ++lane) {
                        const int c = quad * 32 + lane;
                        const uint8_t sm_byte = sm_base[c];
                        const uint8_t exp_byte = exp_base[quad * 32 + (lane >> 1)];
                        const uint32_t code = (lane & 1) ? ((exp_byte >> 4) & 0xFu) : (exp_byte & 0xFu);
                        const uint16_t exp_u8 = static_cast<uint16_t>(
                            host_lut_byte(lut0, lut1, lut2, lut3, code)
                        );
                        const uint16_t bf16_u16 =
                            (static_cast<uint16_t>(sm_byte & 0x80u) << 8) |
                            (exp_u8 << 7) |
                            static_cast<uint16_t>(sm_byte & 0x7Fu);
                        const float w_f = host_bf16_u16_to_f32(bf16_u16);
                        const float x_f = host_bf16_u16_to_f32(x_row[kc_idx * 128 + c]);
                        lane_acc[lane] += x_f * w_f;
                    }
                }
            }

            const int32_t p_start = bf12_csr_row_ptr[row];
            const int32_t p_end = bf12_csr_row_ptr[row + 1];
            for (int lane = 0; lane < 32; ++lane) {
                for (int32_t p = p_start + lane; p < p_end; p += 32) {
                    const uint32_t cv = bf12_csr_col_val[p];
                    const uint32_t col = cv & 0xFFFFu;
                    const uint16_t bf16_u16 = static_cast<uint16_t>(cv >> 16);
                    lane_acc[lane] += host_bf16_u16_to_f32(x_row[col]) * host_bf16_u16_to_f32(bf16_u16);
                }
            }

            for (int off = 16; off > 0; off >>= 1) {
                for (int l = 0; l < off; ++l) {
                    lane_acc[l] += lane_acc[l + off];
                }
            }

            const float val = lane_acc[0];
            const uint32_t gid = static_cast<uint32_t>(vocab_start + row);
            if (!std::isnan(val)) {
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

        if (best_gid != 0xFFFFFFFFu) {
            const uint32_t val_bits = host_f32_to_u32(best_val);
            const uint64_t packed =
                (static_cast<uint64_t>(val_bits) << 32) | static_cast<uint64_t>(best_gid);
            local_argmax_out[m] = static_cast<int64_t>(packed);
        }
    }
    return 0;
}

extern "C" int cert2_reduce_rank_argmax_v4(
    const int64_t* gathered_local_argmax,
    const void* idx_mapping,
    int idx_mapping_is_i32,
    int64_t* argmax_out,
    float* max_logit_out,
    int tp_size,
    int M,
    int org_vocab_size,
    int is_draft,
    void* stream
) {
    (void)stream;
    if (
        M <= 0
        || tp_size <= 0
        || org_vocab_size <= 0
        || gathered_local_argmax == nullptr
        || argmax_out == nullptr
    ) {
        return -2;
    }

    for (int m = 0; m < M; ++m) {
        if (is_draft != 0 && idx_mapping != nullptr) {
            if (host_read_idx(idx_mapping, idx_mapping_is_i32, m) < 0) {
                argmax_out[m] = 0;
                if (max_logit_out != nullptr) {
                    max_logit_out[m] = 0.0f;
                }
                continue;
            }
        }

        float best_val = -std::numeric_limits<float>::infinity();
        uint32_t best_gid = 0xFFFFFFFFu;
        for (int r = 0; r < tp_size; ++r) {
            const uint64_t entry = static_cast<uint64_t>(
                gathered_local_argmax[static_cast<size_t>(r) * M + m]
            );
            const uint32_t gid = static_cast<uint32_t>(entry & 0xFFFFFFFFull);
            const float val = host_u32_to_f32(static_cast<uint32_t>(entry >> 32));
            if (gid < static_cast<uint32_t>(org_vocab_size) && !std::isnan(val)) {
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

        if (best_gid == 0xFFFFFFFFu) {
            argmax_out[m] = 0;
            if (max_logit_out != nullptr) {
                max_logit_out[m] = (is_draft != 0)
                    ? 0.0f
                    : std::numeric_limits<float>::quiet_NaN();
            }
        } else {
            argmax_out[m] = static_cast<int64_t>(best_gid);
            if (max_logit_out != nullptr) {
                max_logit_out[m] = best_val;
            }
        }
    }
    return 0;
}

#endif  // __CUDACC__
