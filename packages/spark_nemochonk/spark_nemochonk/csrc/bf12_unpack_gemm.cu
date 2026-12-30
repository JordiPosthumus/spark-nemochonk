// SPDX-License-Identifier: Apache-2.0
// Ahead-of-Time SM121 (GB10) lossless BF12+CSR fast unpacker, zero-split-K
// warp-specialized BF12+CSR decode GEMV for M = 1..16 (with byte-range L2
// eviction protection & fused RMSNorm + strided TP slice + BF16 residual-add
// epilogue), cp.async SMEM-staged BF12+CSR Tensor-Core GEMM for M = 17..128,
// & fused Clamped-ReLU^2 per-column zero-skipping GEMV (`ABI v4`).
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
// Dual-mode build:
// - Production SM121a shared library (`ABI v6`):
//     nvcc -O3 -arch=sm_121a -std=c++17 -shared -Xcompiler -fPIC -cudart shared \
//       bf12_unpack_gemm.cu -o /opt/spark-nemochonk/libbf12_unpack_gemm.so
// - Offline M3 C++17 `0-ULP` host & `-D__CUDACC__=1 -D__CUDA_ARCH__=1210` verification library:
//     clang++ -x c++ -O2 -std=c++17 -ffp-contract=off -Wall -Wextra -Werror -shared -fPIC \
//       bf12_unpack_gemm.cu -o libbf12_unpack_gemm_host.dylib

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#if defined(__NVCC__)
#define BF12UG_HAS_CUDA_RUNTIME 1
#define BF12UG_NVCC_PTX 1
#elif defined(__CUDACC__) && defined(__has_include)
#if __has_include(<cuda_runtime.h>)
#define BF12UG_HAS_CUDA_RUNTIME 1
#else
#define BF12UG_HAS_CUDA_RUNTIME 0
#endif
#define BF12UG_NVCC_PTX 0
#else
#define BF12UG_HAS_CUDA_RUNTIME 0
#define BF12UG_NVCC_PTX 0
#endif

#if BF12UG_HAS_CUDA_RUNTIME
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#if !defined(__NVCC__) && !defined(__launch_bounds__)
#define __launch_bounds__(...)
#endif
#define BF12UG_HD __host__ __device__ __forceinline__
#define BF12UG_DEV __device__ __forceinline__
#else
#ifdef __CUDACC__
using std::isnan;
using std::max;
using std::min;
#ifndef __global__
#define __global__ [[maybe_unused]]
#endif
#ifndef __device__
#define __device__ [[maybe_unused]]
#endif
#ifndef __host__
#define __host__
#endif
#ifndef __shared__
#define __shared__ static
#endif
#ifndef __restrict__
#define __restrict__
#endif
#ifndef __align__
#define __align__(n) __attribute__((aligned(n)))
#endif
#ifndef __forceinline__
#define __forceinline__ inline
#endif
#ifndef __launch_bounds__
#define __launch_bounds__(...)
#endif
#endif  // __CUDACC__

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

#ifdef __CUDACC__
struct dim3 {
    unsigned int x, y, z;
    constexpr dim3(unsigned int vx = 1u, unsigned int vy = 1u, unsigned int vz = 1u)
        : x(vx), y(vy), z(vz) {}
};
struct uint3 {
    unsigned int x, y, z;
};
[[maybe_unused]] static uint3 threadIdx{0u, 0u, 0u};
[[maybe_unused]] static uint3 blockIdx{0u, 0u, 0u};
[[maybe_unused]] static dim3 blockDim{1u, 1u, 1u};
[[maybe_unused]] static dim3 gridDim{1u, 1u, 1u};
[[maybe_unused]] inline uint2 make_uint2(uint32_t x, uint32_t y) { return uint2{x, y}; }
[[maybe_unused]] inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) {
    return uint4{x, y, z, w};
}
[[maybe_unused]] inline void __syncthreads() {}
[[maybe_unused]] inline void __syncwarp(uint32_t = 0xFFFFFFFFu) {}
template <typename T>
[[maybe_unused]] inline T __shfl_sync(uint32_t, T v, int, int = 32) { return v; }
template <typename T>
[[maybe_unused]] inline T __shfl_up_sync(uint32_t, T v, unsigned int, int = 32) { return v; }
template <typename T>
[[maybe_unused]] inline T __shfl_down_sync(uint32_t, T v, unsigned int, int = 32) { return v; }
template <typename T>
[[maybe_unused]] inline T __shfl_xor_sync(uint32_t, T v, int, int = 32) { return v; }
[[maybe_unused]] inline uint32_t __ballot_sync(uint32_t, int p) { return p ? 1u : 0u; }
[[maybe_unused]] inline int __popc(uint32_t v) { return __builtin_popcount(v); }
template <typename T>
[[maybe_unused]] inline T __ldg(const T* p) { return *p; }
#endif  // __CUDACC__
#endif  // BF12UG_HAS_CUDA_RUNTIME

#if defined(__NVCC__) || (__has_include("sm121_tma_common.cuh") && (!defined(__CUDACC__) || BF12UG_HAS_CUDA_RUNTIME))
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
    uint8_t* dst_b = static_cast<uint8_t*>(smem_dst);
    const uint8_t* src_b = static_cast<const uint8_t*>(gmem_src);
    for (uint32_t i = 0u; i < nbytes; ++i) {
        dst_b[i] = src_b[i];
    }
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

extern "C" {

struct Bf12RoceDoorbellArgs {
    int32_t* counters;
    uint64_t region_base;
    int64_t send_off;
    int64_t ctrl_off;
    int64_t slot_bytes;
    int32_t stage_idx;
    int32_t rung_idx;
    int32_t single_lane_max_bytes;
    int32_t also_write_out_bf16;
    int32_t enable_pdl;
    int32_t reserved0;
};

struct Bf12TailBf16Args {
    const uint16_t* tail_w_bf16;
    float* tail_out_f32;
    int64_t tail_out_stride;
    int32_t tail_n_rows;
    int32_t tail_valid_heads;
    int32_t tail_num_householder;
    int32_t reserved0;
};

struct Bf12Fp8KvWriteArgs {
    uint8_t* kv_cache;
    const void* slot_mapping;
    uint32_t* group_counters;
    int64_t block_stride_bytes;
    int32_t block_size;
    int32_t max_blocks;
    int32_t slot_is_i64;
    int32_t kv_row_offset;
    float amax_floor;
    int32_t reserved0;
};

}  // extern "C"

namespace {

constexpr uint32_t kBf12RoceModeExchange = 0x80000000u;
constexpr uint32_t kBf12RoceModeSingleLane = 0x40000000u;
constexpr float kBf12Fp8E4M3Max = 448.0f;
constexpr int kBf12Fp8MqaRowBytes = 528;
constexpr int kBf12Fp8MqaGroupCols = 128;

constexpr int kBf12TileN = 16;
constexpr int kBf12ChunkK = 128;
constexpr int kBf12ChunkBytes = 3072;
constexpr int kBf12MaxIndex = 65535;
constexpr int kRowGroupM = 8;
constexpr int kColSkipWarpCols = 128;  // 32 lanes x 4 output cols/lane
[[maybe_unused]] constexpr int kColSkipUnroll = 8;
constexpr int kTcBM = 64;
constexpr int kTcBN = 64;
[[maybe_unused]] constexpr int kTcBK = 128;
[[maybe_unused]] constexpr int kTcThreads = 128;
constexpr int kTcMTiles = 8;  // kTcBM / 8 = 8 `m16n8k16` tiles along M per warp
constexpr int kTcTmaBN = 128;
constexpr int kTcTmaWarpsN = 8;
[[maybe_unused]] constexpr int kTcTmaMathThreads = 256;
[[maybe_unused]] constexpr int kTcTmaThreads = 288;  // 8 Math Warps (256) + 1 TMA IO Producer Warp (32)
[[maybe_unused]] constexpr int kGemvThreads = 256;  // 8 warps = 8 output rows/CTA (half of 16-row BF12 tile)
constexpr int kGemvRowsPerCta = 8;
constexpr int kGemvStageChunks = 8;     // 8 x 128 = 1024 K-cols staged in SMEM per barrier

struct alignas(16) Bf12TcTmaSmem {
    union {
        alignas(16) uint8_t s_w[2][8][3088];
        alignas(16) uint16_t s_out[64][136];
    } u;
    alignas(16) uint4 s_x[2][64][18];
    alignas(16) float s_inv_rms[64];
    alignas(8) uint64_t mbar_full[2];
    alignas(8) uint64_t mbar_empty[2];
};
static_assert(sizeof(Bf12TcTmaSmem) == 86560, "Bf12TcTmaSmem must equal 86,560 B (84.53 KiB <= 96 KiB)");

static std::atomic<int> g_last_tc_used_tma{0};

#if defined(__NVCC__) && defined(__CUDA_ARCH_LIST__)
constexpr bool bf12ug_nvcc_arch_list_has_sm120() {
    const int archs[] = {__CUDA_ARCH_LIST__};
    for (size_t i = 0; i < sizeof(archs) / sizeof(archs[0]); ++i) {
        if (archs[i] < 1200) return false;
    }
    return (sizeof(archs) / sizeof(archs[0])) > 0u;
}
#endif

static inline int bf12ug_compiled_with_sm121_tma() {
#if defined(__NVCC__)
#if defined(__CUDA_ARCH_LIST__)
    return bf12ug_nvcc_arch_list_has_sm120() ? 1 : 0;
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

static inline bool bf12ug_env_flag_enabled(const char* name, bool default_val = true) {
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

static inline bool bf12ug_is_tma_bf12_tc_enabled() {
    return bf12ug_env_flag_enabled("VLLM_NEMOCHONK_SM121_TMA", true)
        && bf12ug_env_flag_enabled("VLLM_NEMOCHONK_SM121_TMA_BF12_TC", true);
}

BF12UG_HD int tc_swiz_u4(int r, int c) {
    return (c ^ (c >> 2)) ^ ((r & 1) << 2);
}

BF12UG_HD uint32_t lop3_ca_u32(uint32_t mask, uint32_t hi, uint32_t lo) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 500) && BF12UG_NVCC_PTX
    uint32_t out;
    asm("lop3.b32 %0, %1, %2, %3, 0xca;" : "=r"(out) : "r"(mask), "r"(hi), "r"(lo));
    return out;
#else
    return (mask & hi) | (~mask & lo);
#endif
}

BF12UG_HD float fadd_fmul_rn(float acc, float a, float b) {
#if defined(__CUDA_ARCH__) && BF12UG_HAS_CUDA_RUNTIME
    return __fadd_rn(acc, __fmul_rn(a, b));
#else
    volatile float prod = a * b;
    volatile float sum = acc + prod;
    return sum;
#endif
}

BF12UG_HD float fma_rn_f32(float a, float b, float c) {
#if defined(__CUDA_ARCH__) && BF12UG_HAS_CUDA_RUNTIME
    return __fmaf_rn(a, b, c);
#else
    return std::fmaf(a, b, c);
#endif
}

BF12UG_HD float fadd_rn_f32(float a, float b) {
#if defined(__CUDA_ARCH__) && BF12UG_HAS_CUDA_RUNTIME
    return __fadd_rn(a, b);
#else
    volatile float sum = a + b;
    return sum;
#endif
}

BF12UG_HD float fmul_rn_f32(float a, float b) {
#if defined(__CUDA_ARCH__) && BF12UG_HAS_CUDA_RUNTIME
    return __fmul_rn(a, b);
#else
    volatile float prod = a * b;
    return prod;
#endif
}

BF12UG_HD float fdiv_rn_f32(float a, float b) {
#if defined(__CUDA_ARCH__) && BF12UG_NVCC_PTX
    float out;
    asm("div.rn.f32 %0, %1, %2;" : "=f"(out) : "f"(a), "f"(b));
    return out;
#else
    volatile float quot = a / b;
    return quot;
#endif
}

BF12UG_HD float fsqrt_rn_f32(float a) {
#if defined(__CUDA_ARCH__) && BF12UG_NVCC_PTX
    float out;
    asm("sqrt.rn.f32 %0, %1;" : "=f"(out) : "f"(a));
    return out;
#else
    return std::sqrt(a);
#endif
}

// Per-CTA byte-range L2 eviction policy for `BF12CSRWeight.packed_dense` (`[N/16, K/128, 3072]` uint8):
// - `l2_prefetched_bytes < 0` (`-1`): entire tensor protected in L2 -> `0` (`ld.global.nc.u32`)
// - `l2_prefetched_bytes == 0`: cold tensor -> `1` (`ld.global.cs.u32` -> `LDG.E.EF` evict-first)
// - `l2_prefetched_bytes > 0`: protect `nt_idx` tiles inside the prefetched `[0, l2_prefetched_bytes)`
//   head and stream the un-prefetched tail with `ld.global.cs` so large weights never thrash GB10's 24 MiB L2.
BF12UG_HD int resolve_cta_l2_evict(int nt_idx, int kc_count, int l2_prefetched_bytes) {
    if (l2_prefetched_bytes < 0) {
        return 0;
    }
    if (l2_prefetched_bytes == 0) {
        return 1;
    }
    const size_t tile_byte_off =
        static_cast<size_t>(nt_idx) *
        static_cast<size_t>(kc_count) *
        static_cast<size_t>(kBf12ChunkBytes);
    return (tile_byte_off < static_cast<size_t>(l2_prefetched_bytes)) ? 0 : 1;
}

[[maybe_unused]] BF12UG_HD uint32_t f32_to_u32(float f) {
#if defined(__CUDA_ARCH__) && BF12UG_HAS_CUDA_RUNTIME
    return __float_as_uint(f);
#else
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
#endif
}

BF12UG_HD float u32_to_f32(uint32_t u) {
#if defined(__CUDA_ARCH__) && BF12UG_HAS_CUDA_RUNTIME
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
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && BF12UG_NVCC_PTX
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
#if defined(__CUDA_ARCH__) && BF12UG_HAS_CUDA_RUNTIME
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
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && BF12UG_NVCC_PTX
    uint32_t v;
    asm("ld.global.cs.u32 %0, [%1];"
        : "=r"(v)
        : "l"(ptr));
    return v;
#elif defined(__CUDA_ARCH__) && (defined(__NVCC__) || defined(__CUDACC_VER_MAJOR__))
    return __ldg(static_cast<const uint32_t*>(ptr));
#else
    uint32_t v = 0;
    std::memcpy(&v, ptr, sizeof(v));
    return v;
#endif
}

BF12UG_HD uint4 ld_stream_u4(const void* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && BF12UG_NVCC_PTX
    uint4 v;
    asm("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr));
    return v;
#elif defined(__CUDA_ARCH__) && (defined(__NVCC__) || defined(__CUDACC_VER_MAJOR__))
    return __ldg(static_cast<const uint4*>(ptr));
#else
    uint4 v{};
    std::memcpy(&v, ptr, sizeof(v));
    return v;
#endif
}

BF12UG_HD uint32_t ld_bf12_u32(const void* ptr, int stream_l2_evict) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && BF12UG_NVCC_PTX
    (void)stream_l2_evict;
    uint32_t v;
    asm("ld.global.cs.u32 %0, [%1];"
        : "=r"(v)
        : "l"(ptr));
    return v;
#elif defined(__CUDA_ARCH__) && (defined(__NVCC__) || defined(__CUDACC_VER_MAJOR__))
    (void)stream_l2_evict;
    return __ldg(static_cast<const uint32_t*>(ptr));
#else
    (void)stream_l2_evict;
    uint32_t v = 0;
    std::memcpy(&v, ptr, sizeof(v));
    return v;
#endif
}

[[maybe_unused]] BF12UG_HD uint4 ld_nc_u4(const void* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && BF12UG_NVCC_PTX
    uint4 v;
    asm("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr));
    return v;
#elif defined(__CUDA_ARCH__) && (defined(__NVCC__) || defined(__CUDACC_VER_MAJOR__))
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
    const uint32_t e4 = lop3_ca_u32(mask4, hi4, lo4);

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
    float x,
    float clamp_scale,
    float inv_clamp_scale
) {
    const float clamped = clamp_scale * ::tanhf(x * inv_clamp_scale);
#if defined(__CUDA_ARCH__) && BF12UG_HAS_CUDA_RUNTIME
    const float relu = isnan(clamped) ? clamped : (clamped > 0.0f ? clamped : 0.0f);
#else
    const float relu = std::isnan(clamped) ? clamped : (clamped > 0.0f ? clamped : 0.0f);
#endif
    const uint16_t sq_bf16 = f32_to_bf16_rn(relu * relu);
    return bf16_to_f32(sq_bf16);
}

BF12UG_HD float mistral_clamped_relu2_f32(
    uint16_t h1_bf16,
    float clamp_scale,
    float inv_clamp_scale
) {
    return mistral_clamped_relu2_f32(bf16_to_f32(h1_bf16), clamp_scale, inv_clamp_scale);
}

BF12UG_HD void bf12_eval_epilogue_val(
    float sum_val,
    float bias_f,
    bool has_bias,
    const uint16_t* residual_add_bf16,
    size_t out_idx,
    float relu2_clamp_scale,
    float inv_clamp_scale,
    float& f_out,
    uint16_t& y_out
) {
    uint16_t y = f32_to_bf16_rn(sum_val);
    float fo = sum_val;
    if (has_bias) {
        fo = fadd_rn_f32(sum_val, bias_f);
        y = f32_to_bf16_rn(fadd_rn_f32(bf16_to_f32(y), bias_f));
    }
    if (residual_add_bf16 != nullptr) {
        const float res_f = bf16_to_f32(residual_add_bf16[out_idx]);
        fo = fadd_rn_f32(res_f, bf16_to_f32(y));
        y = f32_to_bf16_rn(fo);
    }
    if (relu2_clamp_scale > 0.0f) {
        fo = mistral_clamped_relu2_f32(bf16_to_f32(y), relu2_clamp_scale, inv_clamp_scale);
        y = f32_to_bf16_rn(fo);
    }
    f_out = fo;
    y_out = y;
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

// Map row `row` of MergedColumnParallelLinear `w_decay_beta` ([H_local, H_local * U])
// to local head index, matching `sm121_gdp.cu`'s `prep_weight_row_head` bit-for-bit.
BF12UG_HD int bf12_tail_row_head(int row, int tail_n_rows, int num_householder) {
    const int eff_hh = (num_householder > 0) ? num_householder : 3;
    const int rows_per_head = 1 + eff_hh;
    if (tail_n_rows > 0 && (tail_n_rows % rows_per_head) == 0) {
        const int local_v_heads = tail_n_rows / rows_per_head;
        if (row < local_v_heads) {
            return row;
        }
        return (row - local_v_heads) / eff_hh;
    }
    return row / rows_per_head;
}

BF12UG_HD bool bf12_tail_is_row_valid(
    int row,
    int tail_n_rows,
    int tail_valid_heads,
    int tail_num_householder
) {
    if (row < 0 || row >= tail_n_rows) {
        return false;
    }
    if (tail_valid_heads < 0) {
        return true;
    }
    return bf12_tail_row_head(row, tail_n_rows, tail_num_householder) < tail_valid_heads;
}

// Exact IEEE-754 round-to-nearest-even + finite-saturating `float32 -> float8_e4m3fn`
// (`0-ULP` parity with `cvt.rn.satfinite.e4m3x2.f32` and `torch.clamp(..., -448, 448).to(float8_e4m3fn)`).
[[maybe_unused]] BF12UG_HD uint8_t bf12_f32_to_fp8_e4m3fn_rn_sat(float val) {
    const uint32_t raw_bits = f32_to_u32(val);
    const uint32_t sign = (raw_bits >> 24) & 0x80u;
    const uint32_t abs_bits = raw_bits & 0x7FFFFFFFu;
    if (abs_bits > 0x7F800000u) {
        return static_cast<uint8_t>(sign | 0x7Fu);
    }
    if (abs_bits >= 0x43E00000u) {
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

BF12UG_HD float bf12_clamp_fp8_e4m3_range(float v) {
    if (v > kBf12Fp8E4M3Max) return kBf12Fp8E4M3Max;
    if (v < -kBf12Fp8E4M3Max) return -kBf12Fp8E4M3Max;
    return v;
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

__device__ __forceinline__ void cp_async_cg_16b(
    void* smem_dst,
    const void* gmem_src,
    bool pred
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && BF12UG_NVCC_PTX
    if ((reinterpret_cast<uintptr_t>(gmem_src) & 15u) == 0u) {
        const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
        const int src_bytes = pred ? 16 : 0;
        asm volatile(
            "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
            :
            : "r"(smem_addr), "l"(gmem_src), "r"(src_bytes)
            : "memory"
        );
    } else if (pred) {
        const uint16_t* s16 = static_cast<const uint16_t*>(gmem_src);
        const uint32_t w0 = static_cast<uint32_t>(s16[0]) | (static_cast<uint32_t>(s16[1]) << 16);
        const uint32_t w1 = static_cast<uint32_t>(s16[2]) | (static_cast<uint32_t>(s16[3]) << 16);
        const uint32_t w2 = static_cast<uint32_t>(s16[4]) | (static_cast<uint32_t>(s16[5]) << 16);
        const uint32_t w3 = static_cast<uint32_t>(s16[6]) | (static_cast<uint32_t>(s16[7]) << 16);
        *reinterpret_cast<uint4*>(smem_dst) = make_uint4(w0, w1, w2, w3);
    } else {
        *reinterpret_cast<uint4*>(smem_dst) = make_uint4(0u, 0u, 0u, 0u);
    }
#else
    if (pred) {
        uint4 v{};
        std::memcpy(&v, gmem_src, sizeof(v));
        *reinterpret_cast<uint4*>(smem_dst) = v;
    } else {
        *reinterpret_cast<uint4*>(smem_dst) = make_uint4(0u, 0u, 0u, 0u);
    }
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && BF12UG_NVCC_PTX
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N_WAIT>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && BF12UG_NVCC_PTX
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
#endif
}

__device__ __forceinline__ void mma_m16n8k16_bf16_f32(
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
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && BF12UG_NVCC_PTX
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

        const float a_lo0 = bf16_to_f32(static_cast<uint16_t>(wa0 & 0xFFFFu));
        const float a_lo1 = bf16_to_f32(static_cast<uint16_t>(wa0 >> 16));
        const float a_lo2 = bf16_to_f32(static_cast<uint16_t>(wa2 & 0xFFFFu));
        const float a_lo3 = bf16_to_f32(static_cast<uint16_t>(wa2 >> 16));
        const float a_hi0 = bf16_to_f32(static_cast<uint16_t>(wa1 & 0xFFFFu));
        const float a_hi1 = bf16_to_f32(static_cast<uint16_t>(wa1 >> 16));
        const float a_hi2 = bf16_to_f32(static_cast<uint16_t>(wa3 & 0xFFFFu));
        const float a_hi3 = bf16_to_f32(static_cast<uint16_t>(wa3 >> 16));

        const float b_e0 = bf16_to_f32(static_cast<uint16_t>(wb0_0 & 0xFFFFu));
        const float b_e1 = bf16_to_f32(static_cast<uint16_t>(wb0_0 >> 16));
        const float b_e2 = bf16_to_f32(static_cast<uint16_t>(wb1_0 & 0xFFFFu));
        const float b_e3 = bf16_to_f32(static_cast<uint16_t>(wb1_0 >> 16));
        const float b_o0 = bf16_to_f32(static_cast<uint16_t>(wb0_1 & 0xFFFFu));
        const float b_o1 = bf16_to_f32(static_cast<uint16_t>(wb0_1 >> 16));
        const float b_o2 = bf16_to_f32(static_cast<uint16_t>(wb1_1 & 0xFFFFu));
        const float b_o3 = bf16_to_f32(static_cast<uint16_t>(wb1_1 >> 16));

        d0 += a_lo0 * b_e0 + a_lo1 * b_e1 + a_lo2 * b_e2 + a_lo3 * b_e3;
        d1 += a_lo0 * b_o0 + a_lo1 * b_o1 + a_lo2 * b_o2 + a_lo3 * b_o3;
        d2 += a_hi0 * b_e0 + a_hi1 * b_e1 + a_hi2 * b_e2 + a_hi3 * b_e3;
        d3 += a_hi0 * b_o0 + a_hi1 * b_o1 + a_hi2 * b_o2 + a_hi3 * b_o3;
    }
#endif
}

// ---------------------------------------------------------------------------
// Target 1: `BF12CSRWeight` -> BF16 `[N, K]` AoT SM121 Unpack Kernels
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(128, 4) void bf12_dense_unpack_kernel(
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

__global__ __launch_bounds__(256, 2) void bf12_csr_scatter_kernel(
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
__global__ __launch_bounds__(256, 2) void bf12_colskip_dense_unpack_nk_kernel(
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

__global__ __launch_bounds__(256, 2) void bf12_colskip_csr_scatter_nk_kernel(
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
__global__ __launch_bounds__(256, 2) void bf12_stage1_relu2_compact_kernel(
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
__global__ __launch_bounds__(32, 8) void bf12_colskip_gemv_kernel(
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

// ---------------------------------------------------------------------------
// Target 1 (Wave 3): AoT SM121 `cp.async` SMEM-Staged `BF12+CSR` Tensor-Core
// GEMM for `M = 17..128` (`[BM=64, BN=64, BK=128]`, `warps_per_n = 1`, `4` warps)
// ---------------------------------------------------------------------------
__device__ __forceinline__ void bf12_tc_substep_j(
    float (&acc)[kTcMTiles][4],
    const uint4 (&s_x_stage)[kTcBM][16],
    uint32_t sm_lo_a,
    uint32_t sm_lo_b,
    uint32_t sm_hi_a,
    uint32_t sm_hi_b,
    uint32_t exp_lo_w,
    uint32_t exp_hi_w,
    uint32_t lut0,
    uint32_t lut1,
    uint32_t lut2,
    uint32_t lut3,
    int group,
    int quad,
    int j
) {
    uint32_t al0, al1, al2, al3;
    uint32_t ah0, ah1, ah2, ah3;
    decode_bf12x4_lut(sm_lo_a, exp_lo_w & 0xFFFFu, lut0, lut1, lut2, lut3, al0, al1);
    decode_bf12x4_lut(sm_lo_b, exp_lo_w >> 16,     lut0, lut1, lut2, lut3, al2, al3);
    decode_bf12x4_lut(sm_hi_a, exp_hi_w & 0xFFFFu, lut0, lut1, lut2, lut3, ah0, ah1);
    decode_bf12x4_lut(sm_hi_b, exp_hi_w >> 16,     lut0, lut1, lut2, lut3, ah2, ah3);

    const int u4_col = quad * 4 + j;
    #pragma unroll
    for (int mt = 0; mt < kTcMTiles; ++mt) {
        const int r_m = mt * 8 + group;
        const uint4 b = s_x_stage[r_m][tc_swiz_u4(r_m, u4_col)];
        mma_m16n8k16_bf16_f32(
            acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3],
            al0, ah0, al1, ah1, b.x, b.y
        );
        mma_m16n8k16_bf16_f32(
            acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3],
            al2, ah2, al3, ah3, b.z, b.w
        );
    }
}

__global__ __launch_bounds__(128, 3) void bf12_tc_gemm_m17_128_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ packed_dense,
    const int32_t* __restrict__ csr_row_ptr,
    const uint32_t* __restrict__ csr_col_val,
    const uint16_t* __restrict__ bias_bf16,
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
    // 2 x 64 x 256B = 32.0 KiB static shared memory (`<= 48 KiB`, 2 CTAs/SM eligible).
    // Bijective `tc_swiz_u4(r, c)` achieves 0 bank conflicts on both `cp.async` and `ld.shared.v4.u32`.
    __shared__ __align__(16) uint4 s_x[2][kTcBM][16];

    const int bx = static_cast<int>(blockIdx.x);
    const int by = static_cast<int>(blockIdx.y);
    const int m_base = by * kTcBM;
    if (m_base >= M) return;

    const int tid = static_cast<int>(threadIdx.x);  // 0..127 (4 warps)
    const int warp = tid >> 5;                      // 0..3 (each warp owns 16 N-rows, warps_per_n = 1)
    const int lane = tid & 31;                      // 0..31
    const int group = lane >> 2;                    // 0..7
    const int quad = lane & 3;                      // 0..3

    const int nt_count = N / kBf12TileN;
    const int kc_count = K / kBf12ChunkK;
    const int n_tile_raw = bx * 4 + warp;
    const bool valid_tile = (n_tile_raw < nt_count);
    const int n_tile = valid_tile ? n_tile_raw : (nt_count - 1);
    const int first = n_tile * kBf12TileN;

    const uint8_t* w_tile_base =
        packed_dense +
        static_cast<size_t>(n_tile) * static_cast<size_t>(kc_count) * kBf12ChunkBytes +
        static_cast<size_t>(lane) * 32u;

    auto issue_x_stage = [&](int stage, int chunk_k) {
        #pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int idx = v * kTcThreads + tid;
            const int r = idx >> 4;   // 0..63
            const int c = idx & 15;   // 0..15 (8 BF16 = 16 B)
            const int gm = m_base + r;
            const bool valid = (gm < M);
            const uint16_t* src = valid
                ? (x_bf16 + static_cast<size_t>(gm) * static_cast<size_t>(K) +
                   chunk_k * kBf12ChunkK + c * 8)
                : x_bf16;
            cp_async_cg_16b(&s_x[stage][r][tc_swiz_u4(r, c)], src, valid);
        }
        cp_async_commit();
    };

    float acc[kTcMTiles][4];
    #pragma unroll
    for (int mt = 0; mt < kTcMTiles; ++mt) {
        acc[mt][0] = 0.0f;
        acc[mt][1] = 0.0f;
        acc[mt][2] = 0.0f;
        acc[mt][3] = 0.0f;
    }

    // Prime stage 0 (`chunk = 0`):
    issue_x_stage(0, 0);

    for (int chunk = 0; chunk < kc_count; ++chunk) {
        const int cur_stage = chunk & 1;
        if (chunk + 1 < kc_count) {
            issue_x_stage(cur_stage ^ 1, chunk + 1);
        }

        // Stream this warp's `[16, 128]` BF12 weight tile (`3,072 B`) bypassing L1 (`L2::evict_first`)
        // while `cp.async` populates `s_x` in parallel:
        const uint8_t* cbase = w_tile_base + static_cast<size_t>(chunk) * kBf12ChunkBytes;
        uint4 sm_lo0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 sm_lo1 = make_uint4(0u, 0u, 0u, 0u);
        uint4 sm_hi0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 sm_hi1 = make_uint4(0u, 0u, 0u, 0u);
        uint4 exp_lo = make_uint4(0u, 0u, 0u, 0u);
        uint4 exp_hi = make_uint4(0u, 0u, 0u, 0u);
        if (valid_tile) {
            sm_lo0 = ld_stream_u4(cbase + 0);
            sm_lo1 = ld_stream_u4(cbase + 16);
            sm_hi0 = ld_stream_u4(cbase + 1024 + 0);
            sm_hi1 = ld_stream_u4(cbase + 1024 + 16);
            exp_lo = ld_stream_u4(cbase + 2048 + 0);
            exp_hi = ld_stream_u4(cbase + 2048 + 16);
        }

        if (chunk + 1 < kc_count) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        if (valid_tile) {
            bf12_tc_substep_j(
                acc, s_x[cur_stage],
                sm_lo0.x, sm_lo0.y, sm_hi0.x, sm_hi0.y, exp_lo.x, exp_hi.x,
                lut0, lut1, lut2, lut3, group, quad, 0
            );
            bf12_tc_substep_j(
                acc, s_x[cur_stage],
                sm_lo0.z, sm_lo0.w, sm_hi0.z, sm_hi0.w, exp_lo.y, exp_hi.y,
                lut0, lut1, lut2, lut3, group, quad, 1
            );
            bf12_tc_substep_j(
                acc, s_x[cur_stage],
                sm_lo1.x, sm_lo1.y, sm_hi1.x, sm_hi1.y, exp_lo.z, exp_hi.z,
                lut0, lut1, lut2, lut3, group, quad, 2
            );
            bf12_tc_substep_j(
                acc, s_x[cur_stage],
                sm_lo1.z, sm_lo1.w, sm_hi1.z, sm_hi1.w, exp_lo.w, exp_hi.w,
                lut0, lut1, lut2, lut3, group, quad, 3
            );
        }

        if (chunk + 1 < kc_count) {
            __syncthreads();
        }
    }

    if (!valid_tile) return;

    // Exact FP32 CSR outlier accumulation (`packed_dense` stores `+0.0` at outlier cells;
    // each warp owns its 16 rows exclusively with `warps_per_n = 1` -> 0 barriers!):
    const int f_lo = first + group;
    const int f_hi = first + 8 + group;
    if (nnz > 0 && (m_base + quad * 2) < M) {
        const int s_lo = max(0, min(csr_row_ptr[f_lo], nnz));
        const int e_lo = max(s_lo, min(csr_row_ptr[f_lo + 1], nnz));
        for (int idx = s_lo; idx < e_lo; ++idx) {
            const uint32_t entry = ld_stream_u32(csr_col_val + idx);
            const int col = static_cast<int>(entry & 0xFFFFu);
            if (col < K) {
                const float val = u32_to_f32(entry & 0xFFFF0000u);
                #pragma unroll
                for (int mt = 0; mt < kTcMTiles; ++mt) {
                    const int r0 = m_base + mt * 8 + quad * 2;
                    const int r1 = r0 + 1;
                    if (r0 < M) {
                        const float x0 = bf16_to_f32(
                            x_bf16[static_cast<size_t>(r0) * static_cast<size_t>(K) + col]
                        );
                        acc[mt][0] = fadd_fmul_rn(acc[mt][0], val, x0);
                    }
                    if (r1 < M) {
                        const float x1 = bf16_to_f32(
                            x_bf16[static_cast<size_t>(r1) * static_cast<size_t>(K) + col]
                        );
                        acc[mt][1] = fadd_fmul_rn(acc[mt][1], val, x1);
                    }
                }
            }
        }

        const int s_hi = max(0, min(csr_row_ptr[f_hi], nnz));
        const int e_hi = max(s_hi, min(csr_row_ptr[f_hi + 1], nnz));
        for (int idx2 = s_hi; idx2 < e_hi; ++idx2) {
            const uint32_t entry = ld_stream_u32(csr_col_val + idx2);
            const int col = static_cast<int>(entry & 0xFFFFu);
            if (col < K) {
                const float val = u32_to_f32(entry & 0xFFFF0000u);
                #pragma unroll
                for (int mt = 0; mt < kTcMTiles; ++mt) {
                    const int r0 = m_base + mt * 8 + quad * 2;
                    const int r1 = r0 + 1;
                    if (r0 < M) {
                        const float x0 = bf16_to_f32(
                            x_bf16[static_cast<size_t>(r0) * static_cast<size_t>(K) + col]
                        );
                        acc[mt][2] = fadd_fmul_rn(acc[mt][2], val, x0);
                    }
                    if (r1 < M) {
                        const float x1 = bf16_to_f32(
                            x_bf16[static_cast<size_t>(r1) * static_cast<size_t>(K) + col]
                        );
                        acc[mt][3] = fadd_fmul_rn(acc[mt][3], val, x1);
                    }
                }
            }
        }
    }

    const float bias_lo = (bias_bf16 != nullptr) ? bf16_to_f32(bias_bf16[f_lo]) : 0.0f;
    const float bias_hi = (bias_bf16 != nullptr) ? bf16_to_f32(bias_bf16[f_hi]) : 0.0f;

    #pragma unroll
    for (int mt = 0; mt < kTcMTiles; ++mt) {
        const int r0 = m_base + mt * 8 + quad * 2;
        const int r1 = r0 + 1;
        if (r0 < M) {
            const size_t row_off0 = static_cast<size_t>(r0) * static_cast<size_t>(N);
            if (out_f32_opt != nullptr) {
                out_f32_opt[row_off0 + f_lo] = (bias_bf16 != nullptr) ? (acc[mt][0] + bias_lo) : acc[mt][0];
                out_f32_opt[row_off0 + f_hi] = (bias_bf16 != nullptr) ? (acc[mt][2] + bias_hi) : acc[mt][2];
            }
            if (out_bf16 != nullptr) {
                uint16_t y_lo = f32_to_bf16_rn(acc[mt][0]);
                uint16_t y_hi = f32_to_bf16_rn(acc[mt][2]);
                if (bias_bf16 != nullptr) {
                    y_lo = f32_to_bf16_rn(bf16_to_f32(y_lo) + bias_lo);
                    y_hi = f32_to_bf16_rn(bf16_to_f32(y_hi) + bias_hi);
                }
                out_bf16[row_off0 + f_lo] = y_lo;
                out_bf16[row_off0 + f_hi] = y_hi;
            }
        }
        if (r1 < M) {
            const size_t row_off1 = static_cast<size_t>(r1) * static_cast<size_t>(N);
            if (out_f32_opt != nullptr) {
                out_f32_opt[row_off1 + f_lo] = (bias_bf16 != nullptr) ? (acc[mt][1] + bias_lo) : acc[mt][1];
                out_f32_opt[row_off1 + f_hi] = (bias_bf16 != nullptr) ? (acc[mt][3] + bias_hi) : acc[mt][3];
            }
            if (out_bf16 != nullptr) {
                uint16_t y_lo = f32_to_bf16_rn(acc[mt][1]);
                uint16_t y_hi = f32_to_bf16_rn(acc[mt][3]);
                if (bias_bf16 != nullptr) {
                    y_lo = f32_to_bf16_rn(bf16_to_f32(y_lo) + bias_lo);
                    y_hi = f32_to_bf16_rn(bf16_to_f32(y_hi) + bias_hi);
                }
                out_bf16[row_off1 + f_lo] = y_lo;
                out_bf16[row_off1 + f_hi] = y_hi;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Target 1 (Wave 4 / Wave 5 / Wave 6): AoT SM121 Zero-Split-K Warp-Specialized
// `BF12+CSR` Decode GEMV (`ABI v4`) for `M = 1..16`:
// - `M_CAP <= 8` (`c = 1..8`, 99% of decode & MTP verify steps): 1 full 16-row
//   BF12 tile per CTA (`grid_x = N / 16`, `8` warps where warp `r8` holds
//   `acc_lo[M_CAP], acc_hi[M_CAP]`), loading `exp_lh` ONCE per warp as a
//   100%-utilized 128-byte coalesced load + `__shfl_sync` distribution (`1.50 B/w`
//   vs `2.00 B/w`, `-50%` `exp_lh` sector reads, `-50%` `s_x` loads & barriers)
//   across BOTH `bf12_gemv_m1_16_kernel` AND `bf12_gemv_m1_16_fused_kernel`.
// - `M_CAP == 16` (`9 <= M <= 16`): `8` rows/CTA (`grid_x = N / 8`) keeping `<= 16`
//   FP32 accumulator registers per thread (`0` spills under `__launch_bounds__(256, 3)`).
// ---------------------------------------------------------------------------
template <int M_CAP>
__device__ __forceinline__ void bf12_gemv_accum_chunk(
    float (&acc)[M_CAP],
    const uint2 (&s_x)[M_CAP][kGemvStageChunks * 32],
    uint32_t sm4,
    uint32_t nib4,
    uint32_t lut0,
    uint32_t lut1,
    uint32_t lut2,
    uint32_t lut3,
    int sx_col
) {
    uint32_t w01 = 0u;
    uint32_t w23 = 0u;
    decode_bf12x4_lut(sm4, nib4, lut0, lut1, lut2, lut3, w01, w23);
    const float wf0 = bf16_to_f32(static_cast<uint16_t>(w01 & 0xFFFFu));
    const float wf1 = bf16_to_f32(static_cast<uint16_t>(w01 >> 16));
    const float wf2 = bf16_to_f32(static_cast<uint16_t>(w23 & 0xFFFFu));
    const float wf3 = bf16_to_f32(static_cast<uint16_t>(w23 >> 16));

    #pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        const uint2 x4 = s_x[m][sx_col];
        const float xf0 = bf16_to_f32(static_cast<uint16_t>(x4.x & 0xFFFFu));
        const float xf1 = bf16_to_f32(static_cast<uint16_t>(x4.x >> 16));
        const float xf2 = bf16_to_f32(static_cast<uint16_t>(x4.y & 0xFFFFu));
        const float xf3 = bf16_to_f32(static_cast<uint16_t>(x4.y >> 16));
        acc[m] = fma_rn_f32(wf0, xf0, acc[m]);
        acc[m] = fma_rn_f32(wf1, xf1, acc[m]);
        acc[m] = fma_rn_f32(wf2, xf2, acc[m]);
        acc[m] = fma_rn_f32(wf3, xf3, acc[m]);
    }
}

template <int M_CAP>
__device__ __forceinline__ void bf12_gemv_accum_chunk_pair(
    float (&acc_lo)[M_CAP],
    float (&acc_hi)[M_CAP],
    const uint2 (&s_x)[M_CAP][kGemvStageChunks * 32],
    uint32_t sm4_lo,
    uint32_t sm4_hi,
    uint32_t nib4_lo,
    uint32_t nib4_hi,
    uint32_t lut0,
    uint32_t lut1,
    uint32_t lut2,
    uint32_t lut3,
    int sx_col
) {
    uint32_t wl01 = 0u, wl23 = 0u;
    uint32_t wh01 = 0u, wh23 = 0u;
    decode_bf12x4_lut(sm4_lo, nib4_lo, lut0, lut1, lut2, lut3, wl01, wl23);
    decode_bf12x4_lut(sm4_hi, nib4_hi, lut0, lut1, lut2, lut3, wh01, wh23);

    const float wfl0 = bf16_to_f32(static_cast<uint16_t>(wl01 & 0xFFFFu));
    const float wfl1 = bf16_to_f32(static_cast<uint16_t>(wl01 >> 16));
    const float wfl2 = bf16_to_f32(static_cast<uint16_t>(wl23 & 0xFFFFu));
    const float wfl3 = bf16_to_f32(static_cast<uint16_t>(wl23 >> 16));

    const float wfh0 = bf16_to_f32(static_cast<uint16_t>(wh01 & 0xFFFFu));
    const float wfh1 = bf16_to_f32(static_cast<uint16_t>(wh01 >> 16));
    const float wfh2 = bf16_to_f32(static_cast<uint16_t>(wh23 & 0xFFFFu));
    const float wfh3 = bf16_to_f32(static_cast<uint16_t>(wh23 >> 16));

    #pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        const uint2 x4 = s_x[m][sx_col];
        const float xf0 = bf16_to_f32(static_cast<uint16_t>(x4.x & 0xFFFFu));
        const float xf1 = bf16_to_f32(static_cast<uint16_t>(x4.x >> 16));
        const float xf2 = bf16_to_f32(static_cast<uint16_t>(x4.y & 0xFFFFu));
        const float xf3 = bf16_to_f32(static_cast<uint16_t>(x4.y >> 16));

        acc_lo[m] = fma_rn_f32(wfl0, xf0, acc_lo[m]);
        acc_lo[m] = fma_rn_f32(wfl1, xf1, acc_lo[m]);
        acc_lo[m] = fma_rn_f32(wfl2, xf2, acc_lo[m]);
        acc_lo[m] = fma_rn_f32(wfl3, xf3, acc_lo[m]);

        acc_hi[m] = fma_rn_f32(wfh0, xf0, acc_hi[m]);
        acc_hi[m] = fma_rn_f32(wfh1, xf1, acc_hi[m]);
        acc_hi[m] = fma_rn_f32(wfh2, xf2, acc_hi[m]);
        acc_hi[m] = fma_rn_f32(wfh3, xf3, acc_hi[m]);
    }
}

template <int M_CAP>
__device__ __forceinline__ void bf12_gemv_finalize_row(
    float (&acc)[M_CAP],
    const uint16_t* __restrict__ x_bf16,
    const int32_t* __restrict__ csr_row_ptr,
    const uint32_t* __restrict__ csr_col_val,
    const uint16_t* __restrict__ bias_bf16,
    uint16_t* __restrict__ out_bf16,
    float* __restrict__ out_f32_opt,
    int row,
    int lane,
    int M,
    int N,
    int K,
    int nnz,
    int stream_l2_evict
) {
    if (nnz > 0) {
        const int s_ptr = max(0, min(csr_row_ptr[row], nnz));
        const int e_ptr = max(s_ptr, min(csr_row_ptr[row + 1], nnz));
        for (int idx = s_ptr + lane; idx < e_ptr; idx += 32) {
            const uint32_t entry = ld_bf12_u32(csr_col_val + idx, stream_l2_evict);
            const int col = static_cast<int>(entry & 0xFFFFu);
            if (col < K) {
                const float val = u32_to_f32(entry & 0xFFFF0000u);
                #pragma unroll
                for (int m = 0; m < M_CAP; ++m) {
                    if (m < M) {
                        const float xm = bf16_to_f32(
                            x_bf16[static_cast<size_t>(m) * static_cast<size_t>(K) + col]
                        );
                        acc[m] = fma_rn_f32(val, xm, acc[m]);
                    }
                }
            }
        }
    }

    const float bias_f = (bias_bf16 != nullptr) ? bf16_to_f32(bias_bf16[row]) : 0.0f;
    #pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        float sum_m = acc[m];
        sum_m = fadd_rn_f32(sum_m, __shfl_down_sync(~0u, sum_m, 16));
        sum_m = fadd_rn_f32(sum_m, __shfl_down_sync(~0u, sum_m, 8));
        sum_m = fadd_rn_f32(sum_m, __shfl_down_sync(~0u, sum_m, 4));
        sum_m = fadd_rn_f32(sum_m, __shfl_down_sync(~0u, sum_m, 2));
        sum_m = fadd_rn_f32(sum_m, __shfl_down_sync(~0u, sum_m, 1));
        if (lane == 0 && m < M) {
            const size_t out_idx = static_cast<size_t>(m) * static_cast<size_t>(N) + row;
            if (out_f32_opt != nullptr) {
                out_f32_opt[out_idx] = (bias_bf16 != nullptr)
                    ? fadd_rn_f32(sum_m, bias_f)
                    : sum_m;
            }
            if (out_bf16 != nullptr) {
                uint16_t y = f32_to_bf16_rn(sum_m);
                if (bias_bf16 != nullptr) {
                    y = f32_to_bf16_rn(fadd_rn_f32(bf16_to_f32(y), bias_f));
                }
                out_bf16[out_idx] = y;
            }
        }
    }
}

template <int M_CAP>
__global__ __launch_bounds__(256, 3) void bf12_gemv_m1_16_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ packed_dense,
    const int32_t* __restrict__ csr_row_ptr,
    const uint32_t* __restrict__ csr_col_val,
    const uint16_t* __restrict__ bias_bf16,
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
    int l2_prefetched_bytes
) {
    // Stage M_CAP x 1024 BF16 activations (2 KiB @ M_CAP=1 .. 32 KiB @ M_CAP=16 -> 3..6 CTAs/SM).
    __shared__ __align__(16) uint2 s_x[M_CAP][kGemvStageChunks * 32];

    const int tid = static_cast<int>(threadIdx.x);  // 0..255 (8 warps)
    const int r8 = tid >> 5;                        // 0..7
    const int lane = tid & 31;                      // 0..31
    const int kc_count = K / kBf12ChunkK;
    const uint32_t exp_shift = static_cast<uint32_t>((lane & 1) * 16);
    const bool x_aligned16 = ((reinterpret_cast<uintptr_t>(x_bf16) & 15u) == 0u);

    auto stage_sx_tile = [&](int kc_base, int stage_chunks) {
        const int u4_valid = stage_chunks * 16;  // 16..128 uint4s (128..1024 BF16s)
        constexpr int kTotalU4Slots = M_CAP * 128;
        constexpr int kStageIters = (kTotalU4Slots + kGemvThreads - 1) / kGemvThreads;
        #pragma unroll
        for (int it = 0; it < kStageIters; ++it) {
            const int idx = it * kGemvThreads + tid;
            if (idx < kTotalU4Slots) {
                const int m = idx >> 7;
                const int c_u4 = idx & 127;
                if (c_u4 < u4_valid) {
                    uint4 v = make_uint4(0u, 0u, 0u, 0u);
                    if (m < M) {
                        const uint16_t* src =
                            x_bf16 +
                            static_cast<size_t>(m) * static_cast<size_t>(K) +
                            static_cast<size_t>(kc_base * kBf12ChunkK + c_u4 * 8);
                        if (x_aligned16) {
                            v = ld_nc_u4(src);
                        } else {
                            const uint32_t w0 =
                                static_cast<uint32_t>(src[0]) | (static_cast<uint32_t>(src[1]) << 16);
                            const uint32_t w1 =
                                static_cast<uint32_t>(src[2]) | (static_cast<uint32_t>(src[3]) << 16);
                            const uint32_t w2 =
                                static_cast<uint32_t>(src[4]) | (static_cast<uint32_t>(src[5]) << 16);
                            const uint32_t w3 =
                                static_cast<uint32_t>(src[6]) | (static_cast<uint32_t>(src[7]) << 16);
                            v = make_uint4(w0, w1, w2, w3);
                        }
                    }
                    *reinterpret_cast<uint4*>(&s_x[m][c_u4 * 2]) = v;
                }
            }
        }
    };

    if constexpr (M_CAP <= 8) {
        // 1 full 16-row BF12 tile per CTA: warp `r8` computes `row_lo = tile*16 + r8`
        // AND `row_hi = tile*16 + 8 + r8`, reading `exp_lh` ONCE as a 128-byte coalesced load!
        const int nt_idx = static_cast<int>(blockIdx.x);
        const int row_lo = nt_idx * kBf12TileN + r8;
        const int row_hi = row_lo + kGemvRowsPerCta;
        const bool lo_valid = (row_lo < N);
        const bool hi_valid = (row_hi < N);
        const int stream_l2_evict = resolve_cta_l2_evict(nt_idx, kc_count, l2_prefetched_bytes);

        const uint8_t* tile0 =
            packed_dense +
            static_cast<size_t>(nt_idx) * static_cast<size_t>(kc_count) * kBf12ChunkBytes;
        const uint8_t* sm_lo_ptr = tile0 + r8 * 128 + lane * 4;
        const uint8_t* sm_hi_ptr = tile0 + 1024 + r8 * 128 + lane * 4;
        const uint8_t* exp_lh_ptr = tile0 + 2048 + r8 * 128 + lane * 4;
        const int src_lo = ((lane >> 3) << 3) | ((lane >> 1) & 3);
        const int src_hi = src_lo | 4;

        float acc_lo[M_CAP];
        float acc_hi[M_CAP];
        #pragma unroll
        for (int m = 0; m < M_CAP; ++m) {
            acc_lo[m] = 0.0f;
            acc_hi[m] = 0.0f;
        }

        for (int kc_base = 0; kc_base < kc_count; kc_base += kGemvStageChunks) {
            const int stage_chunks = min(kGemvStageChunks, kc_count - kc_base);
            stage_sx_tile(kc_base, stage_chunks);
            __syncthreads();

            if (lo_valid) {
                if (stage_chunks == kGemvStageChunks) {
                    #pragma unroll
                    for (int sc2 = 0; sc2 < kGemvStageChunks; sc2 += 2) {
                        const uint32_t sm4_lo_0 = ld_bf12_u32(sm_lo_ptr, stream_l2_evict);
                        const uint32_t sm4_hi_0 = hi_valid ? ld_bf12_u32(sm_hi_ptr, stream_l2_evict) : 0u;
                        const uint32_t raw_e_0  = ld_bf12_u32(exp_lh_ptr, stream_l2_evict);

                        const uint32_t sm4_lo_1 = ld_bf12_u32(sm_lo_ptr + kBf12ChunkBytes, stream_l2_evict);
                        const uint32_t sm4_hi_1 = hi_valid
                            ? ld_bf12_u32(sm_hi_ptr + kBf12ChunkBytes, stream_l2_evict)
                            : 0u;
                        const uint32_t raw_e_1  = ld_bf12_u32(exp_lh_ptr + kBf12ChunkBytes, stream_l2_evict);

                        sm_lo_ptr += 2 * kBf12ChunkBytes;
                        sm_hi_ptr += 2 * kBf12ChunkBytes;
                        exp_lh_ptr += 2 * kBf12ChunkBytes;

                        const uint32_t exp_lo_0 = __shfl_sync(~0u, raw_e_0, src_lo);
                        const uint32_t exp_hi_0 = __shfl_sync(~0u, raw_e_0, src_hi);
                        bf12_gemv_accum_chunk_pair<M_CAP>(
                            acc_lo, acc_hi, s_x,
                            sm4_lo_0, sm4_hi_0,
                            (exp_lo_0 >> exp_shift) & 0xFFFFu,
                            (exp_hi_0 >> exp_shift) & 0xFFFFu,
                            lut0, lut1, lut2, lut3, sc2 * 32 + lane
                        );

                        const uint32_t exp_lo_1 = __shfl_sync(~0u, raw_e_1, src_lo);
                        const uint32_t exp_hi_1 = __shfl_sync(~0u, raw_e_1, src_hi);
                        bf12_gemv_accum_chunk_pair<M_CAP>(
                            acc_lo, acc_hi, s_x,
                            sm4_lo_1, sm4_hi_1,
                            (exp_lo_1 >> exp_shift) & 0xFFFFu,
                            (exp_hi_1 >> exp_shift) & 0xFFFFu,
                            lut0, lut1, lut2, lut3, (sc2 + 1) * 32 + lane
                        );
                    }
                } else {
                    for (int sc = 0; sc < stage_chunks; ++sc) {
                        const uint32_t sm4_lo = ld_bf12_u32(sm_lo_ptr, stream_l2_evict);
                        const uint32_t sm4_hi = hi_valid ? ld_bf12_u32(sm_hi_ptr, stream_l2_evict) : 0u;
                        const uint32_t raw_e  = ld_bf12_u32(exp_lh_ptr, stream_l2_evict);
                        sm_lo_ptr += kBf12ChunkBytes;
                        sm_hi_ptr += kBf12ChunkBytes;
                        exp_lh_ptr += kBf12ChunkBytes;

                        const uint32_t exp_lo = __shfl_sync(~0u, raw_e, src_lo);
                        const uint32_t exp_hi = __shfl_sync(~0u, raw_e, src_hi);
                        bf12_gemv_accum_chunk_pair<M_CAP>(
                            acc_lo, acc_hi, s_x,
                            sm4_lo, sm4_hi,
                            (exp_lo >> exp_shift) & 0xFFFFu,
                            (exp_hi >> exp_shift) & 0xFFFFu,
                            lut0, lut1, lut2, lut3, sc * 32 + lane
                        );
                    }
                }
            }

            if (kc_base + kGemvStageChunks < kc_count) {
                __syncthreads();
            }
        }

        if (lo_valid) {
            bf12_gemv_finalize_row<M_CAP>(
                acc_lo, x_bf16, csr_row_ptr, csr_col_val, bias_bf16,
                out_bf16, out_f32_opt, row_lo, lane, M, N, K, nnz, stream_l2_evict
            );
        }
        if (hi_valid) {
            bf12_gemv_finalize_row<M_CAP>(
                acc_hi, x_bf16, csr_row_ptr, csr_col_val, bias_bf16,
                out_bf16, out_f32_opt, row_hi, lane, M, N, K, nnz, stream_l2_evict
            );
        }
    } else {
        // M_CAP == 16: 8 rows/CTA keeping <= 16 FP32 accumulators/thread (`0` spills at 3 CTAs/SM).
        const int half_tile = static_cast<int>(blockIdx.x);
        const int nt_idx = half_tile >> 1;
        const int half = half_tile & 1;
        const int row = nt_idx * kBf12TileN + half * kGemvRowsPerCta + r8;
        const bool row_valid = (row < N);
        const int stream_l2_evict = resolve_cta_l2_evict(nt_idx, kc_count, l2_prefetched_bytes);

        const uint8_t* tile0 =
            packed_dense +
            static_cast<size_t>(nt_idx) * static_cast<size_t>(kc_count) * kBf12ChunkBytes;
        const uint8_t* sm_ptr = tile0 + half * 1024 + r8 * 128 + lane * 4;
        const uint8_t* exp_ptr =
            tile0 + 2048 + r8 * 128 + (lane >> 3) * 32 + half * 16 + ((lane >> 1) & 3) * 4;

        float acc[M_CAP];
        #pragma unroll
        for (int m = 0; m < M_CAP; ++m) {
            acc[m] = 0.0f;
        }

        for (int kc_base = 0; kc_base < kc_count; kc_base += kGemvStageChunks) {
            const int stage_chunks = min(kGemvStageChunks, kc_count - kc_base);
            stage_sx_tile(kc_base, stage_chunks);
            __syncthreads();

            if (row_valid) {
                if (stage_chunks == kGemvStageChunks) {
                    #pragma unroll
                    for (int sc2 = 0; sc2 < kGemvStageChunks; sc2 += 2) {
                        const uint32_t sm4_0 = ld_bf12_u32(sm_ptr, stream_l2_evict);
                        const uint32_t exp_0 = ld_bf12_u32(exp_ptr, stream_l2_evict);
                        const uint32_t sm4_1 = ld_bf12_u32(sm_ptr + kBf12ChunkBytes, stream_l2_evict);
                        const uint32_t exp_1 = ld_bf12_u32(exp_ptr + kBf12ChunkBytes, stream_l2_evict);
                        sm_ptr += 2 * kBf12ChunkBytes;
                        exp_ptr += 2 * kBf12ChunkBytes;

                        bf12_gemv_accum_chunk<M_CAP>(
                            acc, s_x, sm4_0, (exp_0 >> exp_shift) & 0xFFFFu,
                            lut0, lut1, lut2, lut3, sc2 * 32 + lane
                        );
                        bf12_gemv_accum_chunk<M_CAP>(
                            acc, s_x, sm4_1, (exp_1 >> exp_shift) & 0xFFFFu,
                            lut0, lut1, lut2, lut3, (sc2 + 1) * 32 + lane
                        );
                    }
                } else {
                    for (int sc = 0; sc < stage_chunks; ++sc) {
                        const uint32_t sm4 = ld_bf12_u32(sm_ptr, stream_l2_evict);
                        const uint32_t exp_w = ld_bf12_u32(exp_ptr, stream_l2_evict);
                        sm_ptr += kBf12ChunkBytes;
                        exp_ptr += kBf12ChunkBytes;
                        bf12_gemv_accum_chunk<M_CAP>(
                            acc, s_x, sm4, (exp_w >> exp_shift) & 0xFFFFu,
                            lut0, lut1, lut2, lut3, sc * 32 + lane
                        );
                    }
                }
            }

            if (kc_base + kGemvStageChunks < kc_count) {
                __syncthreads();
            }
        }

        if (row_valid) {
            bf12_gemv_finalize_row<M_CAP>(
                acc, x_bf16, csr_row_ptr, csr_col_val, bias_bf16,
                out_bf16, out_f32_opt, row, lane, M, N, K, nnz, stream_l2_evict
            );
        }
    }
}

__device__ __forceinline__ uint4 load_bf16x8_u4(const uint16_t* src) {
    if ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) {
        return ld_nc_u4(src);
    }
    const uint32_t w0 = static_cast<uint32_t>(src[0]) | (static_cast<uint32_t>(src[1]) << 16);
    const uint32_t w1 = static_cast<uint32_t>(src[2]) | (static_cast<uint32_t>(src[3]) << 16);
    const uint32_t w2 = static_cast<uint32_t>(src[4]) | (static_cast<uint32_t>(src[5]) << 16);
    const uint32_t w3 = static_cast<uint32_t>(src[6]) | (static_cast<uint32_t>(src[7]) << 16);
    return make_uint4(w0, w1, w2, w3);
}

__device__ __forceinline__ uint32_t scale_bf16x2_rmsnorm(uint32_t x_pair, uint32_t w_pair, float inv_rms) {
    const float x0 = bf16_to_f32(static_cast<uint16_t>(x_pair & 0xFFFFu));
    const float x1 = bf16_to_f32(static_cast<uint16_t>(x_pair >> 16));
    const float w0 = bf16_to_f32(static_cast<uint16_t>(w_pair & 0xFFFFu));
    const float w1 = bf16_to_f32(static_cast<uint16_t>(w_pair >> 16));
    const uint16_t y0 = f32_to_bf16_rn(fmul_rn_f32(fmul_rn_f32(x0, inv_rms), w0));
    const uint16_t y1 = f32_to_bf16_rn(fmul_rn_f32(fmul_rn_f32(x1, inv_rms), w1));
    return static_cast<uint32_t>(y0) | (static_cast<uint32_t>(y1) << 16);
}

template <int M_CAP>
__device__ __forceinline__ void bf12_gemv_finalize_fused_row(
    float (&acc)[M_CAP],
    const uint16_t* __restrict__ x_full_bf16,
    int full_k,
    int slice_col_offset,
    const uint16_t* __restrict__ rms_weight_bf16,
    const float (&s_inv_rms)[M_CAP],
    const int32_t* __restrict__ csr_row_ptr,
    const uint32_t* __restrict__ csr_col_val,
    const uint16_t* __restrict__ bias_bf16,
    const uint16_t* __restrict__ residual_add_bf16,
    uint16_t* __restrict__ out_bf16,
    float* __restrict__ out_f32_opt,
    int row,
    int lane,
    int M,
    int N,
    int K,
    int nnz,
    int stream_l2_evict
) {
    // 3. Exact CSR BF16 outlier accumulation over the sliced & RMSNorm-scaled activation column:
    if (nnz > 0) {
        const int s_ptr = max(0, min(csr_row_ptr[row], nnz));
        const int e_ptr = max(s_ptr, min(csr_row_ptr[row + 1], nnz));
        for (int idx = s_ptr + lane; idx < e_ptr; idx += 32) {
            const uint32_t entry = ld_bf12_u32(csr_col_val + idx, stream_l2_evict);
            const int col = static_cast<int>(entry & 0xFFFFu);
            if (col < K) {
                const float val = u32_to_f32(entry & 0xFFFF0000u);
                const size_t full_col = static_cast<size_t>(slice_col_offset + col);
                const float wf = (rms_weight_bf16 != nullptr)
                    ? bf16_to_f32(rms_weight_bf16[full_col])
                    : 1.0f;
                #pragma unroll
                for (int m = 0; m < M_CAP; ++m) {
                    if (m < M) {
                        uint16_t x_u16 = x_full_bf16[
                            static_cast<size_t>(m) * static_cast<size_t>(full_k) + full_col
                        ];
                        if (rms_weight_bf16 != nullptr) {
                            x_u16 = f32_to_bf16_rn(
                                fmul_rn_f32(fmul_rn_f32(bf16_to_f32(x_u16), s_inv_rms[m]), wf)
                            );
                        }
                        acc[m] = fma_rn_f32(val, bf16_to_f32(x_u16), acc[m]);
                    }
                }
            }
        }
    }

    // 4. Deterministic 5-step warp butterfly + optional bias + optional `0-ULP` BF16 `residual_add`:
    const float bias_f = (bias_bf16 != nullptr) ? bf16_to_f32(bias_bf16[row]) : 0.0f;
    #pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        float sum_m = acc[m];
        sum_m = fadd_rn_f32(sum_m, __shfl_down_sync(~0u, sum_m, 16));
        sum_m = fadd_rn_f32(sum_m, __shfl_down_sync(~0u, sum_m, 8));
        sum_m = fadd_rn_f32(sum_m, __shfl_down_sync(~0u, sum_m, 4));
        sum_m = fadd_rn_f32(sum_m, __shfl_down_sync(~0u, sum_m, 2));
        sum_m = fadd_rn_f32(sum_m, __shfl_down_sync(~0u, sum_m, 1));
        if (lane == 0 && m < M) {
            const size_t out_idx = static_cast<size_t>(m) * static_cast<size_t>(N) + row;
            uint16_t y = f32_to_bf16_rn(sum_m);
            float f_out = sum_m;
            if (bias_bf16 != nullptr) {
                f_out = fadd_rn_f32(sum_m, bias_f);
                y = f32_to_bf16_rn(fadd_rn_f32(bf16_to_f32(y), bias_f));
            }
            if (residual_add_bf16 != nullptr) {
                const float res_f = bf16_to_f32(residual_add_bf16[out_idx]);
                f_out = fadd_rn_f32(res_f, bf16_to_f32(y));
                y = f32_to_bf16_rn(f_out);
            }
            if (out_f32_opt != nullptr) {
                out_f32_opt[out_idx] = f_out;
            }
            if (out_bf16 != nullptr) {
                out_bf16[out_idx] = y;
            }
        }
    }
}

// ABI v4 Fused Strided Input `RMSNorm(full_k)` + TP Rank Column Slice + `BF12+CSR` GEMV
// + BF16 `residual_add` Epilogue (`MistralLatentMoE.routed_expert_up_proj`, 37 MoE layers),
// unified with Wave-6 16-row single-CTA `1.50 B/weight` coalesced `exp_lh` for `M_CAP <= 8`.
template <int M_CAP>
__global__ __launch_bounds__(256, 3) void bf12_gemv_m1_16_fused_kernel(
    const uint16_t* __restrict__ x_full_bf16,
    int full_k,
    int slice_col_offset,
    const uint16_t* __restrict__ rms_weight_bf16,
    float rms_eps,
    const uint8_t* __restrict__ packed_dense,
    const int32_t* __restrict__ csr_row_ptr,
    const uint32_t* __restrict__ csr_col_val,
    const uint16_t* __restrict__ bias_bf16,
    const uint16_t* __restrict__ residual_add_bf16,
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
    int l2_prefetched_bytes
) {
    __shared__ __align__(16) uint2 s_x[M_CAP][kGemvStageChunks * 32];
    __shared__ float s_inv_rms[M_CAP];

    const int tid = static_cast<int>(threadIdx.x);  // 0..255 (8 warps)
    const int r8 = tid >> 5;                        // 0..7
    const int lane = tid & 31;                      // 0..31
    const int kc_count = K / kBf12ChunkK;
    const uint32_t exp_shift = static_cast<uint32_t>((lane & 1) * 16);

    // 1. Optional `0-ULP` batch-invariant 1-warp-per-row `RMSNorm` over `full_k` (e.g. 1536):
    if (rms_weight_bf16 != nullptr) {
        for (int m = r8; m < M_CAP; m += kGemvRowsPerCta) {
            float sq = 0.0f;
            if (m < M) {
                const uint16_t* row_src =
                    x_full_bf16 + static_cast<size_t>(m) * static_cast<size_t>(full_k);
                for (int c_base = 0; c_base < full_k; c_base += kBf12ChunkK) {
                    const int c0 = c_base + lane * 4;
                    if (c0 + 3 < full_k) {
                        #pragma unroll
                        for (int d = 0; d < 4; ++d) {
                            const float xf = bf16_to_f32(row_src[c0 + d]);
                            sq = fadd_rn_f32(sq, fmul_rn_f32(xf, xf));
                        }
                    } else {
                        for (int d = 0; d < 4 && (c0 + d) < full_k; ++d) {
                            const float xf = bf16_to_f32(row_src[c0 + d]);
                            sq = fadd_rn_f32(sq, fmul_rn_f32(xf, xf));
                        }
                    }
                }
                sq = fadd_rn_f32(sq, __shfl_down_sync(~0u, sq, 16));
                sq = fadd_rn_f32(sq, __shfl_down_sync(~0u, sq, 8));
                sq = fadd_rn_f32(sq, __shfl_down_sync(~0u, sq, 4));
                sq = fadd_rn_f32(sq, __shfl_down_sync(~0u, sq, 2));
                sq = fadd_rn_f32(sq, __shfl_down_sync(~0u, sq, 1));
                if (lane == 0) {
                    const float var = fdiv_rn_f32(sq, static_cast<float>(full_k));
                    s_inv_rms[m] = fdiv_rn_f32(1.0f, fsqrt_rn_f32(fadd_rn_f32(var, rms_eps)));
                }
            } else if (lane == 0) {
                s_inv_rms[m] = 0.0f;
            }
        }
        __syncthreads();
    }

    // 2. Strided TP-rank column slice `[slice_col_offset : slice_col_offset + K]` + inline BF16 RMSNorm scale:
    auto stage_fused_sx_tile = [&](int kc_base, int stage_chunks) {
        const int u4_valid = stage_chunks * 16;
        constexpr int kTotalU4Slots = M_CAP * 128;
        constexpr int kStageIters = (kTotalU4Slots + kGemvThreads - 1) / kGemvThreads;
        #pragma unroll
        for (int it = 0; it < kStageIters; ++it) {
            const int idx = it * kGemvThreads + tid;
            if (idx < kTotalU4Slots) {
                const int m = idx >> 7;
                const int c_u4 = idx & 127;
                if (c_u4 < u4_valid) {
                    uint4 v = make_uint4(0u, 0u, 0u, 0u);
                    if (m < M) {
                        const size_t full_col =
                            static_cast<size_t>(slice_col_offset + kc_base * kBf12ChunkK + c_u4 * 8);
                        v = load_bf16x8_u4(
                            x_full_bf16 + static_cast<size_t>(m) * static_cast<size_t>(full_k) + full_col
                        );
                        if (rms_weight_bf16 != nullptr) {
                            const uint4 wv = load_bf16x8_u4(rms_weight_bf16 + full_col);
                            const float inv_m = s_inv_rms[m];
                            v.x = scale_bf16x2_rmsnorm(v.x, wv.x, inv_m);
                            v.y = scale_bf16x2_rmsnorm(v.y, wv.y, inv_m);
                            v.z = scale_bf16x2_rmsnorm(v.z, wv.z, inv_m);
                            v.w = scale_bf16x2_rmsnorm(v.w, wv.w, inv_m);
                        }
                    }
                    *reinterpret_cast<uint4*>(&s_x[m][c_u4 * 2]) = v;
                }
            }
        }
    };

    if constexpr (M_CAP <= 8) {
        // 1 full 16-row BF12 tile per CTA (`grid_x = N / 16`): `1.50 B/w` coalesced `exp_lh` + `-50%` RMSNorm/s_x!
        const int nt_idx = static_cast<int>(blockIdx.x);
        const int row_lo = nt_idx * kBf12TileN + r8;
        const int row_hi = row_lo + kGemvRowsPerCta;
        const bool lo_valid = (row_lo < N);
        const bool hi_valid = (row_hi < N);
        const int stream_l2_evict = resolve_cta_l2_evict(nt_idx, kc_count, l2_prefetched_bytes);

        const uint8_t* tile0 =
            packed_dense +
            static_cast<size_t>(nt_idx) * static_cast<size_t>(kc_count) * kBf12ChunkBytes;
        const uint8_t* sm_lo_ptr = tile0 + r8 * 128 + lane * 4;
        const uint8_t* sm_hi_ptr = tile0 + 1024 + r8 * 128 + lane * 4;
        const uint8_t* exp_lh_ptr = tile0 + 2048 + r8 * 128 + lane * 4;
        const int src_lo = ((lane >> 3) << 3) | ((lane >> 1) & 3);
        const int src_hi = src_lo | 4;

        float acc_lo[M_CAP];
        float acc_hi[M_CAP];
        #pragma unroll
        for (int m = 0; m < M_CAP; ++m) {
            acc_lo[m] = 0.0f;
            acc_hi[m] = 0.0f;
        }

        for (int kc_base = 0; kc_base < kc_count; kc_base += kGemvStageChunks) {
            const int stage_chunks = min(kGemvStageChunks, kc_count - kc_base);
            stage_fused_sx_tile(kc_base, stage_chunks);
            __syncthreads();

            if (lo_valid) {
                if (stage_chunks == kGemvStageChunks) {
                    #pragma unroll
                    for (int sc2 = 0; sc2 < kGemvStageChunks; sc2 += 2) {
                        const uint32_t sm4_lo_0 = ld_bf12_u32(sm_lo_ptr, stream_l2_evict);
                        const uint32_t sm4_hi_0 = hi_valid ? ld_bf12_u32(sm_hi_ptr, stream_l2_evict) : 0u;
                        const uint32_t raw_e_0  = ld_bf12_u32(exp_lh_ptr, stream_l2_evict);

                        const uint32_t sm4_lo_1 = ld_bf12_u32(sm_lo_ptr + kBf12ChunkBytes, stream_l2_evict);
                        const uint32_t sm4_hi_1 = hi_valid
                            ? ld_bf12_u32(sm_hi_ptr + kBf12ChunkBytes, stream_l2_evict)
                            : 0u;
                        const uint32_t raw_e_1  = ld_bf12_u32(exp_lh_ptr + kBf12ChunkBytes, stream_l2_evict);

                        sm_lo_ptr += 2 * kBf12ChunkBytes;
                        sm_hi_ptr += 2 * kBf12ChunkBytes;
                        exp_lh_ptr += 2 * kBf12ChunkBytes;

                        const uint32_t exp_lo_0 = __shfl_sync(~0u, raw_e_0, src_lo);
                        const uint32_t exp_hi_0 = __shfl_sync(~0u, raw_e_0, src_hi);
                        bf12_gemv_accum_chunk_pair<M_CAP>(
                            acc_lo, acc_hi, s_x,
                            sm4_lo_0, sm4_hi_0,
                            (exp_lo_0 >> exp_shift) & 0xFFFFu,
                            (exp_hi_0 >> exp_shift) & 0xFFFFu,
                            lut0, lut1, lut2, lut3, sc2 * 32 + lane
                        );

                        const uint32_t exp_lo_1 = __shfl_sync(~0u, raw_e_1, src_lo);
                        const uint32_t exp_hi_1 = __shfl_sync(~0u, raw_e_1, src_hi);
                        bf12_gemv_accum_chunk_pair<M_CAP>(
                            acc_lo, acc_hi, s_x,
                            sm4_lo_1, sm4_hi_1,
                            (exp_lo_1 >> exp_shift) & 0xFFFFu,
                            (exp_hi_1 >> exp_shift) & 0xFFFFu,
                            lut0, lut1, lut2, lut3, (sc2 + 1) * 32 + lane
                        );
                    }
                } else {
                    for (int sc = 0; sc < stage_chunks; ++sc) {
                        const uint32_t sm4_lo = ld_bf12_u32(sm_lo_ptr, stream_l2_evict);
                        const uint32_t sm4_hi = hi_valid ? ld_bf12_u32(sm_hi_ptr, stream_l2_evict) : 0u;
                        const uint32_t raw_e  = ld_bf12_u32(exp_lh_ptr, stream_l2_evict);
                        sm_lo_ptr += kBf12ChunkBytes;
                        sm_hi_ptr += kBf12ChunkBytes;
                        exp_lh_ptr += kBf12ChunkBytes;

                        const uint32_t exp_lo = __shfl_sync(~0u, raw_e, src_lo);
                        const uint32_t exp_hi = __shfl_sync(~0u, raw_e, src_hi);
                        bf12_gemv_accum_chunk_pair<M_CAP>(
                            acc_lo, acc_hi, s_x,
                            sm4_lo, sm4_hi,
                            (exp_lo >> exp_shift) & 0xFFFFu,
                            (exp_hi >> exp_shift) & 0xFFFFu,
                            lut0, lut1, lut2, lut3, sc * 32 + lane
                        );
                    }
                }
            }

            if (kc_base + kGemvStageChunks < kc_count) {
                __syncthreads();
            }
        }

        if (lo_valid) {
            bf12_gemv_finalize_fused_row<M_CAP>(
                acc_lo, x_full_bf16, full_k, slice_col_offset, rms_weight_bf16, s_inv_rms,
                csr_row_ptr, csr_col_val, bias_bf16, residual_add_bf16,
                out_bf16, out_f32_opt, row_lo, lane, M, N, K, nnz, stream_l2_evict
            );
        }
        if (hi_valid) {
            bf12_gemv_finalize_fused_row<M_CAP>(
                acc_hi, x_full_bf16, full_k, slice_col_offset, rms_weight_bf16, s_inv_rms,
                csr_row_ptr, csr_col_val, bias_bf16, residual_add_bf16,
                out_bf16, out_f32_opt, row_hi, lane, M, N, K, nnz, stream_l2_evict
            );
        }
    } else {
        // M_CAP == 16: 8 rows/CTA keeping <= 16 FP32 accumulators/thread (`0` spills at 3 CTAs/SM).
        const int half_tile = static_cast<int>(blockIdx.x);
        const int nt_idx = half_tile >> 1;
        const int half = half_tile & 1;
        const int row = nt_idx * kBf12TileN + half * kGemvRowsPerCta + r8;
        const bool row_valid = (row < N);
        const int stream_l2_evict = resolve_cta_l2_evict(nt_idx, kc_count, l2_prefetched_bytes);

        const uint8_t* tile0 =
            packed_dense +
            static_cast<size_t>(nt_idx) * static_cast<size_t>(kc_count) * kBf12ChunkBytes;
        const uint8_t* sm_ptr = tile0 + half * 1024 + r8 * 128 + lane * 4;
        const uint8_t* exp_ptr =
            tile0 + 2048 + r8 * 128 + (lane >> 3) * 32 + half * 16 + ((lane >> 1) & 3) * 4;

        float acc[M_CAP];
        #pragma unroll
        for (int m = 0; m < M_CAP; ++m) {
            acc[m] = 0.0f;
        }

        for (int kc_base = 0; kc_base < kc_count; kc_base += kGemvStageChunks) {
            const int stage_chunks = min(kGemvStageChunks, kc_count - kc_base);
            stage_fused_sx_tile(kc_base, stage_chunks);
            __syncthreads();

            if (row_valid) {
                if (stage_chunks == kGemvStageChunks) {
                    #pragma unroll
                    for (int sc2 = 0; sc2 < kGemvStageChunks; sc2 += 2) {
                        const uint32_t sm4_0 = ld_bf12_u32(sm_ptr, stream_l2_evict);
                        const uint32_t exp_0 = ld_bf12_u32(exp_ptr, stream_l2_evict);
                        const uint32_t sm4_1 = ld_bf12_u32(sm_ptr + kBf12ChunkBytes, stream_l2_evict);
                        const uint32_t exp_1 = ld_bf12_u32(exp_ptr + kBf12ChunkBytes, stream_l2_evict);
                        sm_ptr += 2 * kBf12ChunkBytes;
                        exp_ptr += 2 * kBf12ChunkBytes;

                        bf12_gemv_accum_chunk<M_CAP>(
                            acc, s_x, sm4_0, (exp_0 >> exp_shift) & 0xFFFFu,
                            lut0, lut1, lut2, lut3, sc2 * 32 + lane
                        );
                        bf12_gemv_accum_chunk<M_CAP>(
                            acc, s_x, sm4_1, (exp_1 >> exp_shift) & 0xFFFFu,
                            lut0, lut1, lut2, lut3, (sc2 + 1) * 32 + lane
                        );
                    }
                } else {
                    for (int sc = 0; sc < stage_chunks; ++sc) {
                        const uint32_t sm4 = ld_bf12_u32(sm_ptr, stream_l2_evict);
                        const uint32_t exp_w = ld_bf12_u32(exp_ptr, stream_l2_evict);
                        sm_ptr += kBf12ChunkBytes;
                        exp_ptr += kBf12ChunkBytes;
                        bf12_gemv_accum_chunk<M_CAP>(
                            acc, s_x, sm4, (exp_w >> exp_shift) & 0xFFFFu,
                            lut0, lut1, lut2, lut3, sc * 32 + lane
                        );
                    }
                }
            }

            if (kc_base + kGemvStageChunks < kc_count) {
                __syncthreads();
            }
        }

        if (row_valid) {
            bf12_gemv_finalize_fused_row<M_CAP>(
                acc, x_full_bf16, full_k, slice_col_offset, rms_weight_bf16, s_inv_rms,
                csr_row_ptr, csr_col_val, bias_bf16, residual_add_bf16,
                out_bf16, out_f32_opt, row, lane, M, N, K, nnz, stream_l2_evict
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Wave 10 (`ABI v5`):
// 1. Track 10A-1: Fused `BF12` GEMV -> SparkNet `send[(counters[0] + 1) & 1]`
//    (`128-bit` SMEM-coalesced `st.global.v4.u32`) + Last-CTA RDMA Doorbell.
// 2. Track 10C-1: Optional Trailing BF16 `w_decay_beta` CTAs on `wqkv_gate`
//    (`0-ULP` match to `sm121_gdp.cu`'s `prep_accum_k_tile_thread`).
// 3. Track 10D-2: Optional Trailing-CTA 4-group `fp8_ds_mla` KV Cache Write
//    on `qkv_proj` (`UE8M0` power-of-two scale + `cvt.rn.satfinite.e4m3x2.f32`).
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint8_t* bf12_roce_ptr(uint64_t address) {
    return reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(address));
}

__device__ __forceinline__ void bf12_pdl_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && BF12UG_NVCC_PTX
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void bf12_pdl_trigger() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && BF12UG_NVCC_PTX
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ uint32_t bf12_roce_ld_relaxed_gpu_u32(const void* p) {
#if defined(__CUDA_ARCH__) && BF12UG_NVCC_PTX
    uint32_t v;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
#else
    uint32_t v = 0u;
    std::memcpy(&v, p, sizeof(uint32_t));
    return v;
#endif
}

__device__ __forceinline__ uint32_t bf12_roce_atomic_inc_acq_rel_gpu_u32(void* p, uint32_t limit) {
#if defined(__CUDA_ARCH__) && BF12UG_NVCC_PTX
    uint32_t prior;
    asm volatile("atom.acq_rel.gpu.global.inc.u32 %0, [%1], %2;" : "=r"(prior) : "l"(p), "r"(limit) : "memory");
    return prior;
#else
    uint32_t* u = static_cast<uint32_t*>(p);
    const uint32_t prior = *u;
    *u = (prior >= limit) ? 0u : (prior + 1u);
    return prior;
#endif
}

__device__ __forceinline__ void bf12_roce_st_relaxed_sys_u32(void* p, uint32_t x) {
#if defined(__CUDA_ARCH__) && BF12UG_NVCC_PTX
    asm volatile("st.relaxed.sys.global.u32 [%0], %1;" :: "l"(p), "r"(x) : "memory");
#else
    std::memcpy(p, &x, sizeof(uint32_t));
#endif
}

__device__ __forceinline__ void bf12_roce_st_release_sys_u32(void* p, uint32_t x) {
#if defined(__CUDA_ARCH__) && BF12UG_NVCC_PTX
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(x) : "memory");
#else
    std::memcpy(p, &x, sizeof(uint32_t));
#endif
}

__device__ __forceinline__ void bf12_roce_st_release_gpu_u32(void* p, uint32_t x) {
#if defined(__CUDA_ARCH__) && BF12UG_NVCC_PTX
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(x) : "memory");
#else
    std::memcpy(p, &x, sizeof(uint32_t));
#endif
}

__device__ __forceinline__ void bf12_roce_fence_acq_rel_gpu() {
#if defined(__CUDA_ARCH__) && BF12UG_NVCC_PTX
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
#endif
}

__device__ __forceinline__ void bf12_roce_fence_acq_rel_sys() {
#if defined(__CUDA_ARCH__) && BF12UG_NVCC_PTX
    asm volatile("fence.acq_rel.sys;" ::: "memory");
#endif
}

__device__ __forceinline__ void bf12_st_global_v4_u32(void* dst, uint4 p) {
#if defined(__CUDA_ARCH__) && BF12UG_NVCC_PTX
    asm volatile(
        "st.global.v4.u32 [%0], {%1, %2, %3, %4};"
        :: "l"(dst), "r"(p.x), "r"(p.y), "r"(p.z), "r"(p.w)
        : "memory"
    );
#else
    std::memcpy(dst, &p, sizeof(uint4));
#endif
}

__device__ __forceinline__ uint2 bf12_ld_global_coherent_u2(const void* src) {
    uint2 v;
#if defined(__CUDA_ARCH__) && BF12UG_NVCC_PTX
    asm volatile(
        "ld.global.v2.u32 {%0, %1}, [%2];"
        : "=r"(v.x), "=r"(v.y)
        : "l"(src)
        : "memory"
    );
#else
    std::memcpy(&v, src, sizeof(uint2));
#endif
    return v;
}

__device__ __forceinline__ float bf12_dev_fabsf(float x) {
#ifdef __NVCC__
    return fabsf(x);
#else
    return std::fabs(x);
#endif
}

__device__ __forceinline__ float bf12_dev_fmaxf(float a, float b) {
#ifdef __NVCC__
    return fmaxf(a, b);
#else
    return (a >= b) ? a : b;
#endif
}

__device__ __forceinline__ uint16_t bf12_cvt_rn_satfinite_e4m3x2_f32(float val_lo, float val_hi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890) && BF12UG_NVCC_PTX
    uint16_t out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(out) : "f"(val_hi), "f"(val_lo));
    return out;
#else
    const uint16_t lo = static_cast<uint16_t>(bf12_f32_to_fp8_e4m3fn_rn_sat(val_lo));
    const uint16_t hi = static_cast<uint16_t>(bf12_f32_to_fp8_e4m3fn_rn_sat(val_hi));
    return static_cast<uint16_t>(lo | (hi << 8));
#endif
}

__device__ __forceinline__ void bf12_roce_doorbell_anygrid_rt(
    void* stage_counter,
    uint32_t roce_grid_ctas,
    uint8_t* ctrl,
    uint32_t nbytes,
    uint32_t seq,
    int single_lane_max_bytes,
    void* rung
) {
    if (roce_grid_ctas > 1u) {
        bf12_roce_fence_acq_rel_gpu();
        const uint32_t prior = bf12_roce_atomic_inc_acq_rel_gpu_u32(stage_counter, roce_grid_ctas - 1u);
        if (prior + 1u != roce_grid_ctas) {
            return;
        }
    }
    bf12_roce_fence_acq_rel_sys();
    uint32_t raw = nbytes;
    if (
        single_lane_max_bytes > 0
        && (raw & ~(kBf12RoceModeExchange | kBf12RoceModeSingleLane))
            <= static_cast<uint32_t>(single_lane_max_bytes)
    ) {
        raw |= kBf12RoceModeSingleLane;
    }
    const int64_t slot = static_cast<int64_t>(seq & 1u);
    bf12_roce_st_relaxed_sys_u32(ctrl + 4, raw);
    bf12_roce_st_relaxed_sys_u32(ctrl + 16 + slot * 4, raw);
    bf12_roce_st_release_sys_u32(ctrl, seq);
    if (rung != nullptr) {
        bf12_roce_st_release_gpu_u32(rung, seq);
    }
    bf12_pdl_trigger();
}

template <int M_CAP>
__device__ __forceinline__ void bf12_gemv_finalize_row_v5(
    float (&acc)[M_CAP],
    const uint16_t* __restrict__ x_bf16,
    const int32_t* __restrict__ csr_row_ptr,
    const uint32_t* __restrict__ csr_col_val,
    const uint16_t* __restrict__ bias_bf16,
    uint16_t* __restrict__ out_bf16,
    float* __restrict__ out_f32_opt,
    uint16_t* s_roce_col_dst,
    int roce_col_stride,
    bool write_dram_bf16,
    int row,
    int lane,
    int M,
    int N,
    int K,
    int nnz,
    int stream_l2_evict
) {
    if (nnz > 0) {
        const int s_ptr = max(0, min(csr_row_ptr[row], nnz));
        const int e_ptr = max(s_ptr, min(csr_row_ptr[row + 1], nnz));
        for (int idx = s_ptr + lane; idx < e_ptr; idx += 32) {
            const uint32_t entry = ld_bf12_u32(csr_col_val + idx, stream_l2_evict);
            const int col = static_cast<int>(entry & 0xFFFFu);
            if (col < K) {
                const float val = u32_to_f32(entry & 0xFFFF0000u);
                #pragma unroll
                for (int m = 0; m < M_CAP; ++m) {
                    if (m < M) {
                        const float xm = bf16_to_f32(
                            x_bf16[static_cast<size_t>(m) * static_cast<size_t>(K) + col]
                        );
                        acc[m] = fma_rn_f32(val, xm, acc[m]);
                    }
                }
            }
        }
    }

    const float bias_f = (bias_bf16 != nullptr) ? bf16_to_f32(bias_bf16[row]) : 0.0f;
    #pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        float sum_m = acc[m];
        sum_m = fadd_rn_f32(sum_m, __shfl_down_sync(~0u, sum_m, 16));
        sum_m = fadd_rn_f32(sum_m, __shfl_down_sync(~0u, sum_m, 8));
        sum_m = fadd_rn_f32(sum_m, __shfl_down_sync(~0u, sum_m, 4));
        sum_m = fadd_rn_f32(sum_m, __shfl_down_sync(~0u, sum_m, 2));
        sum_m = fadd_rn_f32(sum_m, __shfl_down_sync(~0u, sum_m, 1));
        if (lane == 0 && m < M) {
            const size_t out_idx = static_cast<size_t>(m) * static_cast<size_t>(N) + row;
            if (out_f32_opt != nullptr) {
                out_f32_opt[out_idx] = (bias_bf16 != nullptr)
                    ? fadd_rn_f32(sum_m, bias_f)
                    : sum_m;
            }
            uint16_t y = f32_to_bf16_rn(sum_m);
            if (bias_bf16 != nullptr) {
                y = f32_to_bf16_rn(fadd_rn_f32(bf16_to_f32(y), bias_f));
            }
            if (s_roce_col_dst != nullptr) {
                s_roce_col_dst[m * roce_col_stride] = y;
            }
            if (write_dram_bf16 && out_bf16 != nullptr) {
                out_bf16[out_idx] = y;
            }
        }
    }
}

template <int M_CAP>
__device__ __forceinline__ void bf12_gemv_finalize_fused_row_v5(
    float (&acc)[M_CAP],
    const uint16_t* __restrict__ x_full_bf16,
    int full_k,
    int slice_col_offset,
    const uint16_t* __restrict__ rms_weight_bf16,
    const float (&s_inv_rms)[M_CAP],
    const int32_t* __restrict__ csr_row_ptr,
    const uint32_t* __restrict__ csr_col_val,
    const uint16_t* __restrict__ bias_bf16,
    const uint16_t* __restrict__ residual_add_bf16,
    uint16_t* __restrict__ out_bf16,
    float* __restrict__ out_f32_opt,
    uint16_t* s_roce_col_dst,
    int roce_col_stride,
    bool write_dram_bf16,
    int row,
    int lane,
    int M,
    int N,
    int K,
    int nnz,
    int stream_l2_evict
) {
    if (nnz > 0) {
        const int s_ptr = max(0, min(csr_row_ptr[row], nnz));
        const int e_ptr = max(s_ptr, min(csr_row_ptr[row + 1], nnz));
        for (int idx = s_ptr + lane; idx < e_ptr; idx += 32) {
            const uint32_t entry = ld_bf12_u32(csr_col_val + idx, stream_l2_evict);
            const int col = static_cast<int>(entry & 0xFFFFu);
            if (col < K) {
                const float val = u32_to_f32(entry & 0xFFFF0000u);
                const size_t full_col = static_cast<size_t>(slice_col_offset + col);
                const float wf = (rms_weight_bf16 != nullptr)
                    ? bf16_to_f32(rms_weight_bf16[full_col])
                    : 1.0f;
                #pragma unroll
                for (int m = 0; m < M_CAP; ++m) {
                    if (m < M) {
                        uint16_t x_u16 = x_full_bf16[
                            static_cast<size_t>(m) * static_cast<size_t>(full_k) + full_col
                        ];
                        if (rms_weight_bf16 != nullptr) {
                            x_u16 = f32_to_bf16_rn(
                                fmul_rn_f32(fmul_rn_f32(bf16_to_f32(x_u16), s_inv_rms[m]), wf)
                            );
                        }
                        acc[m] = fma_rn_f32(val, bf16_to_f32(x_u16), acc[m]);
                    }
                }
            }
        }
    }

    const float bias_f = (bias_bf16 != nullptr) ? bf16_to_f32(bias_bf16[row]) : 0.0f;
    #pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        float sum_m = acc[m];
        sum_m = fadd_rn_f32(sum_m, __shfl_down_sync(~0u, sum_m, 16));
        sum_m = fadd_rn_f32(sum_m, __shfl_down_sync(~0u, sum_m, 8));
        sum_m = fadd_rn_f32(sum_m, __shfl_down_sync(~0u, sum_m, 4));
        sum_m = fadd_rn_f32(sum_m, __shfl_down_sync(~0u, sum_m, 2));
        sum_m = fadd_rn_f32(sum_m, __shfl_down_sync(~0u, sum_m, 1));
        if (lane == 0 && m < M) {
            const size_t out_idx = static_cast<size_t>(m) * static_cast<size_t>(N) + row;
            uint16_t y = f32_to_bf16_rn(sum_m);
            float f_out = sum_m;
            if (bias_bf16 != nullptr) {
                f_out = fadd_rn_f32(sum_m, bias_f);
                y = f32_to_bf16_rn(fadd_rn_f32(bf16_to_f32(y), bias_f));
            }
            if (residual_add_bf16 != nullptr) {
                const float res_f = bf16_to_f32(residual_add_bf16[out_idx]);
                f_out = fadd_rn_f32(res_f, bf16_to_f32(y));
                y = f32_to_bf16_rn(f_out);
            }
            if (out_f32_opt != nullptr) {
                out_f32_opt[out_idx] = f_out;
            }
            if (s_roce_col_dst != nullptr) {
                s_roce_col_dst[m * roce_col_stride] = y;
            }
            if (write_dram_bf16 && out_bf16 != nullptr) {
                out_bf16[out_idx] = y;
            }
        }
    }
}

template <int M_CAP, int ROCE_COLS>
__device__ __forceinline__ void bf12_gemv_roce_flush_and_doorbell(
    const uint16_t (&s_roce_out)[M_CAP][ROCE_COLS],
    const Bf12RoceDoorbellArgs& roce,
    uint32_t seq,
    int tid,
    int col_base,
    int M,
    int N,
    uint32_t roce_grid_ctas
) {
    __syncthreads();
    uint8_t* region = bf12_roce_ptr(roce.region_base);
    uint8_t* send_slot_base =
        region + roce.send_off + static_cast<int64_t>(seq & 1u) * roce.slot_bytes;
    if constexpr (M_CAP <= 8) {
        if (tid < 2 * M) {
            const int m = tid >> 1;
            const int sub = tid & 1;
            const uint4 pack_v = *reinterpret_cast<const uint4*>(&s_roce_out[m][sub * 8]);
            const size_t byte_off =
                (static_cast<size_t>(m) * static_cast<size_t>(N)
                 + static_cast<size_t>(col_base + sub * 8)) * 2u;
            bf12_st_global_v4_u32(send_slot_base + byte_off, pack_v);
        }
    } else {
        if (tid < M) {
            const int m = tid;
            const uint4 pack_v = *reinterpret_cast<const uint4*>(&s_roce_out[m][0]);
            const size_t byte_off =
                (static_cast<size_t>(m) * static_cast<size_t>(N)
                 + static_cast<size_t>(col_base)) * 2u;
            bf12_st_global_v4_u32(send_slot_base + byte_off, pack_v);
        }
    }
    __syncthreads();
    if (tid == 0) {
        const uint32_t nbytes =
            static_cast<uint32_t>(M) * static_cast<uint32_t>(N) * 2u;
        bf12_roce_doorbell_anygrid_rt(
            &roce.counters[roce.stage_idx],
            roce_grid_ctas,
            region + roce.ctrl_off,
            nbytes,
            seq,
            roce.single_lane_max_bytes,
            &roce.counters[roce.rung_idx]
        );
    }
}

template <int M_CAP>
__device__ __forceinline__ void bf12_gemv_exec_fp8_kv_epilogue(
    const uint16_t* out_bf16,
    const Bf12Fp8KvWriteArgs& fp8_kv,
    uint32_t* s_last_flag,
    int cta_idx,
    int tid,
    int r8,
    int lane,
    int M,
    int N
) {
    const int kv_row_offset = (fp8_kv.kv_row_offset > 0) ? fp8_kv.kv_row_offset : (N - 512);
    if (kv_row_offset < 0 || kv_row_offset + 512 > N) return;
    constexpr int kRowsPerCta = (M_CAP <= 8) ? kBf12TileN : kGemvRowsPerCta;
    constexpr int kGroupCtas = kBf12Fp8MqaGroupCols / kRowsPerCta;  // 8 (M<=8) or 16 (M=9..16)
    const int base_cta_kv = kv_row_offset / kRowsPerCta;
    const int rel_cta = cta_idx - base_cta_kv;
    if (rel_cta < 0 || rel_cta >= 4 * kGroupCtas) return;

    const int g = rel_cta / kGroupCtas;
    __syncthreads();
    if (tid == 0) {
        bf12_roce_fence_acq_rel_gpu();
        const uint32_t prior = bf12_roce_atomic_inc_acq_rel_gpu_u32(
            &fp8_kv.group_counters[g],
            static_cast<uint32_t>(kGroupCtas - 1)
        );
        s_last_flag[0] = (prior == static_cast<uint32_t>(kGroupCtas - 1)) ? 1u : 0u;
    }
    __syncthreads();
    if (s_last_flag[0] == 0u) return;

    const int64_t max_slots = (fp8_kv.max_blocks > 0 && fp8_kv.block_size > 0)
        ? (static_cast<int64_t>(fp8_kv.max_blocks) * static_cast<int64_t>(fp8_kv.block_size))
        : -1ll;
    const int group_col_base = kv_row_offset + g * kBf12Fp8MqaGroupCols;

    for (int m = r8; m < M; m += kGemvRowsPerCta) {
        int64_t slot = -1ll;
        if (fp8_kv.slot_is_i64 != 0) {
            slot = static_cast<const int64_t*>(fp8_kv.slot_mapping)[m];
        } else {
            slot = static_cast<int64_t>(static_cast<const int32_t*>(fp8_kv.slot_mapping)[m]);
        }
        if (slot < 0ll || (max_slots > 0ll && slot >= max_slots)) {
            continue;
        }

        const uint16_t* src4 =
            out_bf16 + static_cast<size_t>(m) * static_cast<size_t>(N)
            + static_cast<size_t>(group_col_base + lane * 4);
        const uint2 raw4 = bf12_ld_global_coherent_u2(src4);
        const float v0 = bf16_to_f32(static_cast<uint16_t>(raw4.x & 0xFFFFu));
        const float v1 = bf16_to_f32(static_cast<uint16_t>(raw4.x >> 16));
        const float v2 = bf16_to_f32(static_cast<uint16_t>(raw4.y & 0xFFFFu));
        const float v3 = bf16_to_f32(static_cast<uint16_t>(raw4.y >> 16));

        float amax_lane = bf12_dev_fmaxf(
            bf12_dev_fmaxf(bf12_dev_fabsf(v0), bf12_dev_fabsf(v1)),
            bf12_dev_fmaxf(bf12_dev_fabsf(v2), bf12_dev_fabsf(v3))
        );
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax_lane = bf12_dev_fmaxf(amax_lane, __shfl_sync(0xffffffffu, amax_lane, lane ^ off));
        }
        const float amax = bf12_dev_fmaxf(amax_lane, fp8_kv.amax_floor);
        const uint32_t s_bits =
            (f32_to_u32(fdiv_rn_f32(amax, kBf12Fp8E4M3Max)) + 0x007FFFFFu) & 0x7F800000u;
        const float scale = u32_to_f32(s_bits);
        const float quant_scale = (scale == 0.0f) ? 0.0f : fdiv_rn_f32(1.0f, scale);

        const float c0 = bf12_clamp_fp8_e4m3_range(fmul_rn_f32(v0, quant_scale));
        const float c1 = bf12_clamp_fp8_e4m3_range(fmul_rn_f32(v1, quant_scale));
        const float c2 = bf12_clamp_fp8_e4m3_range(fmul_rn_f32(v2, quant_scale));
        const float c3 = bf12_clamp_fp8_e4m3_range(fmul_rn_f32(v3, quant_scale));

        const uint16_t q01 = bf12_cvt_rn_satfinite_e4m3x2_f32(c0, c1);
        const uint16_t q23 = bf12_cvt_rn_satfinite_e4m3x2_f32(c2, c3);
        const uint32_t pack4 = static_cast<uint32_t>(q01) | (static_cast<uint32_t>(q23) << 16);

        const int64_t blk_idx = slot / static_cast<int64_t>(fp8_kv.block_size);
        const int64_t blk_off = slot % static_cast<int64_t>(fp8_kv.block_size);
        uint8_t* row_dst =
            fp8_kv.kv_cache
            + blk_idx * fp8_kv.block_stride_bytes
            + blk_off * static_cast<int64_t>(kBf12Fp8MqaRowBytes);
        *reinterpret_cast<uint32_t*>(row_dst + g * kBf12Fp8MqaGroupCols + lane * 4) = pack4;
        if (lane == 0) {
            reinterpret_cast<uint32_t*>(row_dst + 512)[g] = s_bits;
        }
    }
}

template <int M_CAP, bool FUSE_ROCE_DOORBELL, bool HAS_TAIL_BF16, bool HAS_FP8_KV>
__global__ __launch_bounds__(256, 3) void bf12_gemv_m1_16_v5_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ packed_dense,
    const int32_t* __restrict__ csr_row_ptr,
    const uint32_t* __restrict__ csr_col_val,
    const uint16_t* __restrict__ bias_bf16,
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
    int l2_prefetched_bytes,
    int base_grid_x,
    Bf12RoceDoorbellArgs roce,
    Bf12TailBf16Args tail,
    Bf12Fp8KvWriteArgs fp8_kv
) {
    (void)roce;
    (void)tail;
    (void)fp8_kv;
    if constexpr (FUSE_ROCE_DOORBELL) {
        bf12_pdl_wait();
    }

    constexpr int kRoceCols = (M_CAP <= 8) ? 16 : 8;
    __shared__ __align__(16) uint2 s_x[M_CAP][kGemvStageChunks * 32];
    __shared__ __align__(16) uint16_t s_roce_out[FUSE_ROCE_DOORBELL ? M_CAP : 1][FUSE_ROCE_DOORBELL ? kRoceCols : 1];
    __shared__ uint32_t s_fp8_last[1];

    const int cta_idx = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int r8 = tid >> 5;
    const int lane = tid & 31;
    const int kc_count = K / kBf12ChunkK;
    const uint32_t exp_shift = static_cast<uint32_t>((lane & 1) * 16);
    const bool x_aligned16 = ((reinterpret_cast<uintptr_t>(x_bf16) & 15u) == 0u);

    auto stage_sx_tile = [&](int kc_base, int stage_chunks) {
        const int u4_valid = stage_chunks * 16;
        constexpr int kTotalU4Slots = M_CAP * 128;
        constexpr int kStageIters = (kTotalU4Slots + kGemvThreads - 1) / kGemvThreads;
        #pragma unroll
        for (int it = 0; it < kStageIters; ++it) {
            const int idx = it * kGemvThreads + tid;
            if (idx < kTotalU4Slots) {
                const int m = idx >> 7;
                const int c_u4 = idx & 127;
                if (c_u4 < u4_valid) {
                    uint4 v = make_uint4(0u, 0u, 0u, 0u);
                    if (m < M) {
                        const uint16_t* src =
                            x_bf16 +
                            static_cast<size_t>(m) * static_cast<size_t>(K) +
                            static_cast<size_t>(kc_base * kBf12ChunkK + c_u4 * 8);
                        if (x_aligned16) {
                            v = ld_nc_u4(src);
                        } else {
                            const uint32_t w0 =
                                static_cast<uint32_t>(src[0]) | (static_cast<uint32_t>(src[1]) << 16);
                            const uint32_t w1 =
                                static_cast<uint32_t>(src[2]) | (static_cast<uint32_t>(src[3]) << 16);
                            const uint32_t w2 =
                                static_cast<uint32_t>(src[4]) | (static_cast<uint32_t>(src[5]) << 16);
                            const uint32_t w3 =
                                static_cast<uint32_t>(src[6]) | (static_cast<uint32_t>(src[7]) << 16);
                            v = make_uint4(w0, w1, w2, w3);
                        }
                    }
                    *reinterpret_cast<uint4*>(&s_x[m][c_u4 * 2]) = v;
                }
            }
        }
    };

    // Track 10C-1: Optional trailing BF16 `w_decay_beta` CTAs (`cta_idx >= base_grid_x`):
    if constexpr (HAS_TAIL_BF16) {
        if (cta_idx >= base_grid_x) {
            const int tail_cta = cta_idx - base_grid_x;
            const int tail_row = tail_cta * kGemvRowsPerCta + r8;
            const int64_t tail_stride = (tail.tail_out_stride > 0)
                ? tail.tail_out_stride
                : static_cast<int64_t>(tail.tail_n_rows);
            const bool row_in_bounds = (tail_row < tail.tail_n_rows);
            const bool row_valid = bf12_tail_is_row_valid(
                tail_row, tail.tail_n_rows, tail.tail_valid_heads, tail.tail_num_householder
            );

            bool cta_any_valid = false;
            #pragma unroll
            for (int w = 0; w < kGemvRowsPerCta; ++w) {
                if (bf12_tail_is_row_valid(
                        tail_cta * kGemvRowsPerCta + w,
                        tail.tail_n_rows,
                        tail.tail_valid_heads,
                        tail.tail_num_householder
                    )) {
                    cta_any_valid = true;
                }
            }
            if (!cta_any_valid) {
                if (row_in_bounds && lane == 0) {
                    for (int m = 0; m < M; ++m) {
                        tail.tail_out_f32[static_cast<int64_t>(m) * tail_stride + tail_row] = 0.0f;
                    }
                }
                return;
            }

            float t_acc[M_CAP];
            #pragma unroll
            for (int m = 0; m < M_CAP; ++m) {
                t_acc[m] = 0.0f;
            }

            const bool w_aligned16 = ((reinterpret_cast<uintptr_t>(tail.tail_w_bf16) & 15u) == 0u);
            for (int kc_base = 0; kc_base < kc_count; kc_base += kGemvStageChunks) {
                const int stage_chunks = min(kGemvStageChunks, kc_count - kc_base);
                stage_sx_tile(kc_base, stage_chunks);
                __syncthreads();

                if (row_valid) {
                    const uint16_t* w_row_base =
                        tail.tail_w_bf16 + static_cast<size_t>(tail_row) * static_cast<size_t>(K);
                    const int num_256_tiles = (stage_chunks + 1) >> 1;
                    for (int kt_sub = 0; kt_sub < num_256_tiles; ++kt_sub) {
                        const int col = kc_base * kBf12ChunkK + kt_sub * 256 + lane * 8;
                        uint4 ww = make_uint4(0u, 0u, 0u, 0u);
                        const bool has_hi_chunk = (kt_sub * 2 + 1) < stage_chunks;
                        if (col + 8 <= K) {
                            if (w_aligned16) {
                                ww = ld_stream_u4(w_row_base + col);
                            } else {
                                const uint16_t* wp = w_row_base + col;
                                ww.x = static_cast<uint32_t>(wp[0]) | (static_cast<uint32_t>(wp[1]) << 16);
                                ww.y = static_cast<uint32_t>(wp[2]) | (static_cast<uint32_t>(wp[3]) << 16);
                                ww.z = static_cast<uint32_t>(wp[4]) | (static_cast<uint32_t>(wp[5]) << 16);
                                ww.w = static_cast<uint32_t>(wp[6]) | (static_cast<uint32_t>(wp[7]) << 16);
                            }
                        }
                        const float wf[8] = {
                            bf16_to_f32(static_cast<uint16_t>(ww.x & 0xFFFFu)),
                            bf16_to_f32(static_cast<uint16_t>(ww.x >> 16)),
                            bf16_to_f32(static_cast<uint16_t>(ww.y & 0xFFFFu)),
                            bf16_to_f32(static_cast<uint16_t>(ww.y >> 16)),
                            bf16_to_f32(static_cast<uint16_t>(ww.z & 0xFFFFu)),
                            bf16_to_f32(static_cast<uint16_t>(ww.z >> 16)),
                            bf16_to_f32(static_cast<uint16_t>(ww.w & 0xFFFFu)),
                            bf16_to_f32(static_cast<uint16_t>(ww.w >> 16)),
                        };
                        const bool lane_in_k = (lane < 16) || has_hi_chunk;
                        #pragma unroll
                        for (int m = 0; m < M_CAP; ++m) {
                            if (m < M) {
                                const uint4 xx = lane_in_k
                                    ? *reinterpret_cast<const uint4*>(&s_x[m][kt_sub * 64 + lane * 2])
                                    : make_uint4(0u, 0u, 0u, 0u);
                                const float xf[8] = {
                                    bf16_to_f32(static_cast<uint16_t>(xx.x & 0xFFFFu)),
                                    bf16_to_f32(static_cast<uint16_t>(xx.x >> 16)),
                                    bf16_to_f32(static_cast<uint16_t>(xx.y & 0xFFFFu)),
                                    bf16_to_f32(static_cast<uint16_t>(xx.y >> 16)),
                                    bf16_to_f32(static_cast<uint16_t>(xx.z & 0xFFFFu)),
                                    bf16_to_f32(static_cast<uint16_t>(xx.z >> 16)),
                                    bf16_to_f32(static_cast<uint16_t>(xx.w & 0xFFFFu)),
                                    bf16_to_f32(static_cast<uint16_t>(xx.w >> 16)),
                                };
                                float a = t_acc[m];
                                #pragma unroll
                                for (int j = 0; j < 8; ++j) {
                                    a = fadd_rn_f32(a, fmul_rn_f32(wf[j], xf[j]));
                                }
                                t_acc[m] = a;
                            }
                        }
                    }
                }

                if (kc_base + kGemvStageChunks < kc_count) {
                    __syncthreads();
                }
            }

            if (row_in_bounds) {
                if (!row_valid) {
                    if (lane == 0) {
                        for (int m = 0; m < M; ++m) {
                            tail.tail_out_f32[static_cast<int64_t>(m) * tail_stride + tail_row] = 0.0f;
                        }
                    }
                } else {
                    #pragma unroll
                    for (int m = 0; m < M_CAP; ++m) {
                        if (m < M) {
                            float sum_v = t_acc[m];
                            sum_v = fadd_rn_f32(sum_v, __shfl_down_sync(~0u, sum_v, 16));
                            sum_v = fadd_rn_f32(sum_v, __shfl_down_sync(~0u, sum_v, 8));
                            sum_v = fadd_rn_f32(sum_v, __shfl_down_sync(~0u, sum_v, 4));
                            sum_v = fadd_rn_f32(sum_v, __shfl_down_sync(~0u, sum_v, 2));
                            sum_v = fadd_rn_f32(sum_v, __shfl_down_sync(~0u, sum_v, 1));
                            if (lane == 0) {
                                tail.tail_out_f32[static_cast<int64_t>(m) * tail_stride + tail_row] = sum_v;
                            }
                        }
                    }
                }
            }
            return;
        }
    }

    uint32_t roce_seq = 0u;
    if constexpr (FUSE_ROCE_DOORBELL) {
        roce_seq = bf12_roce_ld_relaxed_gpu_u32(&roce.counters[0]) + 1u;
    }
    const bool write_dram_bf16 = !FUSE_ROCE_DOORBELL || (roce.also_write_out_bf16 != 0) || HAS_FP8_KV;

    int col_base = 0;
    if constexpr (M_CAP <= 8) {
        const int nt_idx = cta_idx;
        col_base = nt_idx * kBf12TileN;
        const int row_lo = col_base + r8;
        const int row_hi = row_lo + kGemvRowsPerCta;
        const bool lo_valid = (row_lo < N);
        const bool hi_valid = (row_hi < N);
        const int stream_l2_evict = resolve_cta_l2_evict(nt_idx, kc_count, l2_prefetched_bytes);

        const uint8_t* tile0 =
            packed_dense +
            static_cast<size_t>(nt_idx) * static_cast<size_t>(kc_count) * kBf12ChunkBytes;
        const uint8_t* sm_lo_ptr = tile0 + r8 * 128 + lane * 4;
        const uint8_t* sm_hi_ptr = tile0 + 1024 + r8 * 128 + lane * 4;
        const uint8_t* exp_lh_ptr = tile0 + 2048 + r8 * 128 + lane * 4;
        const int src_lo = ((lane >> 3) << 3) | ((lane >> 1) & 3);
        const int src_hi = src_lo | 4;

        float acc_lo[M_CAP];
        float acc_hi[M_CAP];
        #pragma unroll
        for (int m = 0; m < M_CAP; ++m) {
            acc_lo[m] = 0.0f;
            acc_hi[m] = 0.0f;
        }

        for (int kc_base = 0; kc_base < kc_count; kc_base += kGemvStageChunks) {
            const int stage_chunks = min(kGemvStageChunks, kc_count - kc_base);
            stage_sx_tile(kc_base, stage_chunks);
            __syncthreads();

            if (lo_valid) {
                if (stage_chunks == kGemvStageChunks) {
                    #pragma unroll
                    for (int sc2 = 0; sc2 < kGemvStageChunks; sc2 += 2) {
                        const uint32_t sm4_lo_0 = ld_bf12_u32(sm_lo_ptr, stream_l2_evict);
                        const uint32_t sm4_hi_0 = hi_valid ? ld_bf12_u32(sm_hi_ptr, stream_l2_evict) : 0u;
                        const uint32_t raw_e_0  = ld_bf12_u32(exp_lh_ptr, stream_l2_evict);

                        const uint32_t sm4_lo_1 = ld_bf12_u32(sm_lo_ptr + kBf12ChunkBytes, stream_l2_evict);
                        const uint32_t sm4_hi_1 = hi_valid
                            ? ld_bf12_u32(sm_hi_ptr + kBf12ChunkBytes, stream_l2_evict)
                            : 0u;
                        const uint32_t raw_e_1  = ld_bf12_u32(exp_lh_ptr + kBf12ChunkBytes, stream_l2_evict);

                        sm_lo_ptr += 2 * kBf12ChunkBytes;
                        sm_hi_ptr += 2 * kBf12ChunkBytes;
                        exp_lh_ptr += 2 * kBf12ChunkBytes;

                        const uint32_t exp_lo_0 = __shfl_sync(~0u, raw_e_0, src_lo);
                        const uint32_t exp_hi_0 = __shfl_sync(~0u, raw_e_0, src_hi);
                        bf12_gemv_accum_chunk_pair<M_CAP>(
                            acc_lo, acc_hi, s_x,
                            sm4_lo_0, sm4_hi_0,
                            (exp_lo_0 >> exp_shift) & 0xFFFFu,
                            (exp_hi_0 >> exp_shift) & 0xFFFFu,
                            lut0, lut1, lut2, lut3, sc2 * 32 + lane
                        );

                        const uint32_t exp_lo_1 = __shfl_sync(~0u, raw_e_1, src_lo);
                        const uint32_t exp_hi_1 = __shfl_sync(~0u, raw_e_1, src_hi);
                        bf12_gemv_accum_chunk_pair<M_CAP>(
                            acc_lo, acc_hi, s_x,
                            sm4_lo_1, sm4_hi_1,
                            (exp_lo_1 >> exp_shift) & 0xFFFFu,
                            (exp_hi_1 >> exp_shift) & 0xFFFFu,
                            lut0, lut1, lut2, lut3, (sc2 + 1) * 32 + lane
                        );
                    }
                } else {
                    for (int sc = 0; sc < stage_chunks; ++sc) {
                        const uint32_t sm4_lo = ld_bf12_u32(sm_lo_ptr, stream_l2_evict);
                        const uint32_t sm4_hi = hi_valid ? ld_bf12_u32(sm_hi_ptr, stream_l2_evict) : 0u;
                        const uint32_t raw_e  = ld_bf12_u32(exp_lh_ptr, stream_l2_evict);
                        sm_lo_ptr += kBf12ChunkBytes;
                        sm_hi_ptr += kBf12ChunkBytes;
                        exp_lh_ptr += kBf12ChunkBytes;

                        const uint32_t exp_lo = __shfl_sync(~0u, raw_e, src_lo);
                        const uint32_t exp_hi = __shfl_sync(~0u, raw_e, src_hi);
                        bf12_gemv_accum_chunk_pair<M_CAP>(
                            acc_lo, acc_hi, s_x,
                            sm4_lo, sm4_hi,
                            (exp_lo >> exp_shift) & 0xFFFFu,
                            (exp_hi >> exp_shift) & 0xFFFFu,
                            lut0, lut1, lut2, lut3, sc * 32 + lane
                        );
                    }
                }
            }

            if (kc_base + kGemvStageChunks < kc_count) {
                __syncthreads();
            }
        }

        if (lo_valid) {
            bf12_gemv_finalize_row_v5<M_CAP>(
                acc_lo, x_bf16, csr_row_ptr, csr_col_val, bias_bf16,
                out_bf16, out_f32_opt,
                FUSE_ROCE_DOORBELL ? &s_roce_out[0][r8] : nullptr,
                kRoceCols, write_dram_bf16,
                row_lo, lane, M, N, K, nnz, stream_l2_evict
            );
        }
        if (hi_valid) {
            bf12_gemv_finalize_row_v5<M_CAP>(
                acc_hi, x_bf16, csr_row_ptr, csr_col_val, bias_bf16,
                out_bf16, out_f32_opt,
                FUSE_ROCE_DOORBELL ? &s_roce_out[0][kGemvRowsPerCta + r8] : nullptr,
                kRoceCols, write_dram_bf16,
                row_hi, lane, M, N, K, nnz, stream_l2_evict
            );
        }
    } else {
        const int half_tile = cta_idx;
        const int nt_idx = half_tile >> 1;
        const int half = half_tile & 1;
        col_base = nt_idx * kBf12TileN + half * kGemvRowsPerCta;
        const int row = col_base + r8;
        const bool row_valid = (row < N);
        const int stream_l2_evict = resolve_cta_l2_evict(nt_idx, kc_count, l2_prefetched_bytes);

        const uint8_t* tile0 =
            packed_dense +
            static_cast<size_t>(nt_idx) * static_cast<size_t>(kc_count) * kBf12ChunkBytes;
        const uint8_t* sm_ptr = tile0 + half * 1024 + r8 * 128 + lane * 4;
        const uint8_t* exp_ptr =
            tile0 + 2048 + r8 * 128 + (lane >> 3) * 32 + half * 16 + ((lane >> 1) & 3) * 4;

        float acc[M_CAP];
        #pragma unroll
        for (int m = 0; m < M_CAP; ++m) {
            acc[m] = 0.0f;
        }

        for (int kc_base = 0; kc_base < kc_count; kc_base += kGemvStageChunks) {
            const int stage_chunks = min(kGemvStageChunks, kc_count - kc_base);
            stage_sx_tile(kc_base, stage_chunks);
            __syncthreads();

            if (row_valid) {
                if (stage_chunks == kGemvStageChunks) {
                    #pragma unroll
                    for (int sc2 = 0; sc2 < kGemvStageChunks; sc2 += 2) {
                        const uint32_t sm4_0 = ld_bf12_u32(sm_ptr, stream_l2_evict);
                        const uint32_t exp_0 = ld_bf12_u32(exp_ptr, stream_l2_evict);
                        const uint32_t sm4_1 = ld_bf12_u32(sm_ptr + kBf12ChunkBytes, stream_l2_evict);
                        const uint32_t exp_1 = ld_bf12_u32(exp_ptr + kBf12ChunkBytes, stream_l2_evict);
                        sm_ptr += 2 * kBf12ChunkBytes;
                        exp_ptr += 2 * kBf12ChunkBytes;

                        bf12_gemv_accum_chunk<M_CAP>(
                            acc, s_x, sm4_0, (exp_0 >> exp_shift) & 0xFFFFu,
                            lut0, lut1, lut2, lut3, sc2 * 32 + lane
                        );
                        bf12_gemv_accum_chunk<M_CAP>(
                            acc, s_x, sm4_1, (exp_1 >> exp_shift) & 0xFFFFu,
                            lut0, lut1, lut2, lut3, (sc2 + 1) * 32 + lane
                        );
                    }
                } else {
                    for (int sc = 0; sc < stage_chunks; ++sc) {
                        const uint32_t sm4 = ld_bf12_u32(sm_ptr, stream_l2_evict);
                        const uint32_t exp_w = ld_bf12_u32(exp_ptr, stream_l2_evict);
                        sm_ptr += kBf12ChunkBytes;
                        exp_ptr += kBf12ChunkBytes;
                        bf12_gemv_accum_chunk<M_CAP>(
                            acc, s_x, sm4, (exp_w >> exp_shift) & 0xFFFFu,
                            lut0, lut1, lut2, lut3, sc * 32 + lane
                        );
                    }
                }
            }

            if (kc_base + kGemvStageChunks < kc_count) {
                __syncthreads();
            }
        }

        if (row_valid) {
            bf12_gemv_finalize_row_v5<M_CAP>(
                acc, x_bf16, csr_row_ptr, csr_col_val, bias_bf16,
                out_bf16, out_f32_opt,
                FUSE_ROCE_DOORBELL ? &s_roce_out[0][r8] : nullptr,
                kRoceCols, write_dram_bf16,
                row, lane, M, N, K, nnz, stream_l2_evict
            );
        }
    }

    if constexpr (HAS_FP8_KV) {
        bf12_gemv_exec_fp8_kv_epilogue<M_CAP>(
            out_bf16, fp8_kv, s_fp8_last, cta_idx, tid, r8, lane, M, N
        );
    }

    if constexpr (FUSE_ROCE_DOORBELL) {
        bf12_gemv_roce_flush_and_doorbell<M_CAP, kRoceCols>(
            s_roce_out, roce, roce_seq, tid, col_base, M, N, static_cast<uint32_t>(base_grid_x)
        );
    }
}

template <int M_CAP, bool FUSE_ROCE_DOORBELL>
__global__ __launch_bounds__(256, 3) void bf12_gemv_m1_16_fused_v5_kernel(
    const uint16_t* __restrict__ x_full_bf16,
    int full_k,
    int slice_col_offset,
    const uint16_t* __restrict__ rms_weight_bf16,
    float rms_eps,
    const uint8_t* __restrict__ packed_dense,
    const int32_t* __restrict__ csr_row_ptr,
    const uint32_t* __restrict__ csr_col_val,
    const uint16_t* __restrict__ bias_bf16,
    const uint16_t* __restrict__ residual_add_bf16,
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
    int l2_prefetched_bytes,
    Bf12RoceDoorbellArgs roce
) {
    (void)roce;
    if constexpr (FUSE_ROCE_DOORBELL) {
        bf12_pdl_wait();
    }

    constexpr int kRoceCols = (M_CAP <= 8) ? 16 : 8;
    __shared__ __align__(16) uint2 s_x[M_CAP][kGemvStageChunks * 32];
    __shared__ float s_inv_rms[M_CAP];
    __shared__ __align__(16) uint16_t s_roce_out[FUSE_ROCE_DOORBELL ? M_CAP : 1][FUSE_ROCE_DOORBELL ? kRoceCols : 1];

    const int tid = static_cast<int>(threadIdx.x);
    const int r8 = tid >> 5;
    const int lane = tid & 31;
    const int kc_count = K / kBf12ChunkK;
    const uint32_t exp_shift = static_cast<uint32_t>((lane & 1) * 16);

    uint32_t roce_seq = 0u;
    if constexpr (FUSE_ROCE_DOORBELL) {
        roce_seq = bf12_roce_ld_relaxed_gpu_u32(&roce.counters[0]) + 1u;
    }
    const bool write_dram_bf16 = !FUSE_ROCE_DOORBELL || (roce.also_write_out_bf16 != 0);

    if (rms_weight_bf16 != nullptr) {
        for (int m = r8; m < M_CAP; m += kGemvRowsPerCta) {
            float sq = 0.0f;
            if (m < M) {
                const uint16_t* row_src =
                    x_full_bf16 + static_cast<size_t>(m) * static_cast<size_t>(full_k);
                for (int c_base = 0; c_base < full_k; c_base += kBf12ChunkK) {
                    const int c0 = c_base + lane * 4;
                    if (c0 + 3 < full_k) {
                        #pragma unroll
                        for (int d = 0; d < 4; ++d) {
                            const float xf = bf16_to_f32(row_src[c0 + d]);
                            sq = fadd_rn_f32(sq, fmul_rn_f32(xf, xf));
                        }
                    } else {
                        for (int d = 0; d < 4 && (c0 + d) < full_k; ++d) {
                            const float xf = bf16_to_f32(row_src[c0 + d]);
                            sq = fadd_rn_f32(sq, fmul_rn_f32(xf, xf));
                        }
                    }
                }
                sq = fadd_rn_f32(sq, __shfl_down_sync(~0u, sq, 16));
                sq = fadd_rn_f32(sq, __shfl_down_sync(~0u, sq, 8));
                sq = fadd_rn_f32(sq, __shfl_down_sync(~0u, sq, 4));
                sq = fadd_rn_f32(sq, __shfl_down_sync(~0u, sq, 2));
                sq = fadd_rn_f32(sq, __shfl_down_sync(~0u, sq, 1));
                if (lane == 0) {
                    const float var = fdiv_rn_f32(sq, static_cast<float>(full_k));
                    s_inv_rms[m] = fdiv_rn_f32(1.0f, fsqrt_rn_f32(fadd_rn_f32(var, rms_eps)));
                }
            } else if (lane == 0) {
                s_inv_rms[m] = 0.0f;
            }
        }
        __syncthreads();
    }

    auto stage_fused_sx_tile = [&](int kc_base, int stage_chunks) {
        const int u4_valid = stage_chunks * 16;
        constexpr int kTotalU4Slots = M_CAP * 128;
        constexpr int kStageIters = (kTotalU4Slots + kGemvThreads - 1) / kGemvThreads;
        #pragma unroll
        for (int it = 0; it < kStageIters; ++it) {
            const int idx = it * kGemvThreads + tid;
            if (idx < kTotalU4Slots) {
                const int m = idx >> 7;
                const int c_u4 = idx & 127;
                if (c_u4 < u4_valid) {
                    uint4 v = make_uint4(0u, 0u, 0u, 0u);
                    if (m < M) {
                        const size_t full_col =
                            static_cast<size_t>(slice_col_offset + kc_base * kBf12ChunkK + c_u4 * 8);
                        v = load_bf16x8_u4(
                            x_full_bf16 + static_cast<size_t>(m) * static_cast<size_t>(full_k) + full_col
                        );
                        if (rms_weight_bf16 != nullptr) {
                            const uint4 wv = load_bf16x8_u4(rms_weight_bf16 + full_col);
                            const float inv_m = s_inv_rms[m];
                            v.x = scale_bf16x2_rmsnorm(v.x, wv.x, inv_m);
                            v.y = scale_bf16x2_rmsnorm(v.y, wv.y, inv_m);
                            v.z = scale_bf16x2_rmsnorm(v.z, wv.z, inv_m);
                            v.w = scale_bf16x2_rmsnorm(v.w, wv.w, inv_m);
                        }
                    }
                    *reinterpret_cast<uint4*>(&s_x[m][c_u4 * 2]) = v;
                }
            }
        }
    };

    int col_base = 0;
    if constexpr (M_CAP <= 8) {
        const int nt_idx = static_cast<int>(blockIdx.x);
        col_base = nt_idx * kBf12TileN;
        const int row_lo = col_base + r8;
        const int row_hi = row_lo + kGemvRowsPerCta;
        const bool lo_valid = (row_lo < N);
        const bool hi_valid = (row_hi < N);
        const int stream_l2_evict = resolve_cta_l2_evict(nt_idx, kc_count, l2_prefetched_bytes);

        const uint8_t* tile0 =
            packed_dense +
            static_cast<size_t>(nt_idx) * static_cast<size_t>(kc_count) * kBf12ChunkBytes;
        const uint8_t* sm_lo_ptr = tile0 + r8 * 128 + lane * 4;
        const uint8_t* sm_hi_ptr = tile0 + 1024 + r8 * 128 + lane * 4;
        const uint8_t* exp_lh_ptr = tile0 + 2048 + r8 * 128 + lane * 4;
        const int src_lo = ((lane >> 3) << 3) | ((lane >> 1) & 3);
        const int src_hi = src_lo | 4;

        float acc_lo[M_CAP];
        float acc_hi[M_CAP];
        #pragma unroll
        for (int m = 0; m < M_CAP; ++m) {
            acc_lo[m] = 0.0f;
            acc_hi[m] = 0.0f;
        }

        for (int kc_base = 0; kc_base < kc_count; kc_base += kGemvStageChunks) {
            const int stage_chunks = min(kGemvStageChunks, kc_count - kc_base);
            stage_fused_sx_tile(kc_base, stage_chunks);
            __syncthreads();

            if (lo_valid) {
                if (stage_chunks == kGemvStageChunks) {
                    #pragma unroll
                    for (int sc2 = 0; sc2 < kGemvStageChunks; sc2 += 2) {
                        const uint32_t sm4_lo_0 = ld_bf12_u32(sm_lo_ptr, stream_l2_evict);
                        const uint32_t sm4_hi_0 = hi_valid ? ld_bf12_u32(sm_hi_ptr, stream_l2_evict) : 0u;
                        const uint32_t raw_e_0  = ld_bf12_u32(exp_lh_ptr, stream_l2_evict);

                        const uint32_t sm4_lo_1 = ld_bf12_u32(sm_lo_ptr + kBf12ChunkBytes, stream_l2_evict);
                        const uint32_t sm4_hi_1 = hi_valid
                            ? ld_bf12_u32(sm_hi_ptr + kBf12ChunkBytes, stream_l2_evict)
                            : 0u;
                        const uint32_t raw_e_1  = ld_bf12_u32(exp_lh_ptr + kBf12ChunkBytes, stream_l2_evict);

                        sm_lo_ptr += 2 * kBf12ChunkBytes;
                        sm_hi_ptr += 2 * kBf12ChunkBytes;
                        exp_lh_ptr += 2 * kBf12ChunkBytes;

                        const uint32_t exp_lo_0 = __shfl_sync(~0u, raw_e_0, src_lo);
                        const uint32_t exp_hi_0 = __shfl_sync(~0u, raw_e_0, src_hi);
                        bf12_gemv_accum_chunk_pair<M_CAP>(
                            acc_lo, acc_hi, s_x,
                            sm4_lo_0, sm4_hi_0,
                            (exp_lo_0 >> exp_shift) & 0xFFFFu,
                            (exp_hi_0 >> exp_shift) & 0xFFFFu,
                            lut0, lut1, lut2, lut3, sc2 * 32 + lane
                        );

                        const uint32_t exp_lo_1 = __shfl_sync(~0u, raw_e_1, src_lo);
                        const uint32_t exp_hi_1 = __shfl_sync(~0u, raw_e_1, src_hi);
                        bf12_gemv_accum_chunk_pair<M_CAP>(
                            acc_lo, acc_hi, s_x,
                            sm4_lo_1, sm4_hi_1,
                            (exp_lo_1 >> exp_shift) & 0xFFFFu,
                            (exp_hi_1 >> exp_shift) & 0xFFFFu,
                            lut0, lut1, lut2, lut3, (sc2 + 1) * 32 + lane
                        );
                    }
                } else {
                    for (int sc = 0; sc < stage_chunks; ++sc) {
                        const uint32_t sm4_lo = ld_bf12_u32(sm_lo_ptr, stream_l2_evict);
                        const uint32_t sm4_hi = hi_valid ? ld_bf12_u32(sm_hi_ptr, stream_l2_evict) : 0u;
                        const uint32_t raw_e  = ld_bf12_u32(exp_lh_ptr, stream_l2_evict);
                        sm_lo_ptr += kBf12ChunkBytes;
                        sm_hi_ptr += kBf12ChunkBytes;
                        exp_lh_ptr += kBf12ChunkBytes;

                        const uint32_t exp_lo = __shfl_sync(~0u, raw_e, src_lo);
                        const uint32_t exp_hi = __shfl_sync(~0u, raw_e, src_hi);
                        bf12_gemv_accum_chunk_pair<M_CAP>(
                            acc_lo, acc_hi, s_x,
                            sm4_lo, sm4_hi,
                            (exp_lo >> exp_shift) & 0xFFFFu,
                            (exp_hi >> exp_shift) & 0xFFFFu,
                            lut0, lut1, lut2, lut3, sc * 32 + lane
                        );
                    }
                }
            }

            if (kc_base + kGemvStageChunks < kc_count) {
                __syncthreads();
            }
        }

        if (lo_valid) {
            bf12_gemv_finalize_fused_row_v5<M_CAP>(
                acc_lo, x_full_bf16, full_k, slice_col_offset, rms_weight_bf16, s_inv_rms,
                csr_row_ptr, csr_col_val, bias_bf16, residual_add_bf16,
                out_bf16, out_f32_opt,
                FUSE_ROCE_DOORBELL ? &s_roce_out[0][r8] : nullptr,
                kRoceCols, write_dram_bf16,
                row_lo, lane, M, N, K, nnz, stream_l2_evict
            );
        }
        if (hi_valid) {
            bf12_gemv_finalize_fused_row_v5<M_CAP>(
                acc_hi, x_full_bf16, full_k, slice_col_offset, rms_weight_bf16, s_inv_rms,
                csr_row_ptr, csr_col_val, bias_bf16, residual_add_bf16,
                out_bf16, out_f32_opt,
                FUSE_ROCE_DOORBELL ? &s_roce_out[0][kGemvRowsPerCta + r8] : nullptr,
                kRoceCols, write_dram_bf16,
                row_hi, lane, M, N, K, nnz, stream_l2_evict
            );
        }
    } else {
        const int half_tile = static_cast<int>(blockIdx.x);
        const int nt_idx = half_tile >> 1;
        const int half = half_tile & 1;
        col_base = nt_idx * kBf12TileN + half * kGemvRowsPerCta;
        const int row = col_base + r8;
        const bool row_valid = (row < N);
        const int stream_l2_evict = resolve_cta_l2_evict(nt_idx, kc_count, l2_prefetched_bytes);

        const uint8_t* tile0 =
            packed_dense +
            static_cast<size_t>(nt_idx) * static_cast<size_t>(kc_count) * kBf12ChunkBytes;
        const uint8_t* sm_ptr = tile0 + half * 1024 + r8 * 128 + lane * 4;
        const uint8_t* exp_ptr =
            tile0 + 2048 + r8 * 128 + (lane >> 3) * 32 + half * 16 + ((lane >> 1) & 3) * 4;

        float acc[M_CAP];
        #pragma unroll
        for (int m = 0; m < M_CAP; ++m) {
            acc[m] = 0.0f;
        }

        for (int kc_base = 0; kc_base < kc_count; kc_base += kGemvStageChunks) {
            const int stage_chunks = min(kGemvStageChunks, kc_count - kc_base);
            stage_fused_sx_tile(kc_base, stage_chunks);
            __syncthreads();

            if (row_valid) {
                if (stage_chunks == kGemvStageChunks) {
                    #pragma unroll
                    for (int sc2 = 0; sc2 < kGemvStageChunks; sc2 += 2) {
                        const uint32_t sm4_0 = ld_bf12_u32(sm_ptr, stream_l2_evict);
                        const uint32_t exp_0 = ld_bf12_u32(exp_ptr, stream_l2_evict);
                        const uint32_t sm4_1 = ld_bf12_u32(sm_ptr + kBf12ChunkBytes, stream_l2_evict);
                        const uint32_t exp_1 = ld_bf12_u32(exp_ptr + kBf12ChunkBytes, stream_l2_evict);
                        sm_ptr += 2 * kBf12ChunkBytes;
                        exp_ptr += 2 * kBf12ChunkBytes;

                        bf12_gemv_accum_chunk<M_CAP>(
                            acc, s_x, sm4_0, (exp_0 >> exp_shift) & 0xFFFFu,
                            lut0, lut1, lut2, lut3, sc2 * 32 + lane
                        );
                        bf12_gemv_accum_chunk<M_CAP>(
                            acc, s_x, sm4_1, (exp_1 >> exp_shift) & 0xFFFFu,
                            lut0, lut1, lut2, lut3, (sc2 + 1) * 32 + lane
                        );
                    }
                } else {
                    for (int sc = 0; sc < stage_chunks; ++sc) {
                        const uint32_t sm4 = ld_bf12_u32(sm_ptr, stream_l2_evict);
                        const uint32_t exp_w = ld_bf12_u32(exp_ptr, stream_l2_evict);
                        sm_ptr += kBf12ChunkBytes;
                        exp_ptr += kBf12ChunkBytes;
                        bf12_gemv_accum_chunk<M_CAP>(
                            acc, s_x, sm4, (exp_w >> exp_shift) & 0xFFFFu,
                            lut0, lut1, lut2, lut3, sc * 32 + lane
                        );
                    }
                }
            }

            if (kc_base + kGemvStageChunks < kc_count) {
                __syncthreads();
            }
        }

        if (row_valid) {
            bf12_gemv_finalize_fused_row_v5<M_CAP>(
                acc, x_full_bf16, full_k, slice_col_offset, rms_weight_bf16, s_inv_rms,
                csr_row_ptr, csr_col_val, bias_bf16, residual_add_bf16,
                out_bf16, out_f32_opt,
                FUSE_ROCE_DOORBELL ? &s_roce_out[0][r8] : nullptr,
                kRoceCols, write_dram_bf16,
                row, lane, M, N, K, nnz, stream_l2_evict
            );
        }
    }

    if constexpr (FUSE_ROCE_DOORBELL) {
        bf12_gemv_roce_flush_and_doorbell<M_CAP, kRoceCols>(
            s_roce_out, roce, roce_seq, tid, col_base, M, N, static_cast<uint32_t>(gridDim.x)
        );
    }
}

// ---------------------------------------------------------------------------
// Wave 12A (`ABI v6`):
// 1. `8 + 1` Warp-Specialized (`288` Threads) `BN = 128` 2-Stage `L2::evict_first`
//    1D TMA `bf12_tc_gemm_m17_128_tma_kernel` (`Bf12TcTmaSmem` = `86,560 B`).
// 2. Non-divergent `128-bit` SMEM-coalesced `v4.u32` epilogue + `gridDim.x * gridDim.y`
//    fused `RMSNorm(full_k) + slice + up_proj + residual_add + SparkNet RoCE Doorbell`
//    extended to `M = 17..128` (plus `128`-thread non-TMA v6 fallback for unaligned `x`
//    or TMA toggle `"0"`).
// 3. Fused `ClampedReLU2FeedForward.w1` + `mistral_clamped_relu2_f32` epilogue across
//    `M = 1..16` (`bf12_gemv_m1_16_v6_kernel`) and `M = 17..128` (`bf12ug_tc_gemm_m17_128_v6`).
// ---------------------------------------------------------------------------

__device__ __forceinline__ void bf12_tc_tma_substep_j(
    float (&acc)[kTcMTiles][4],
    const uint4 (&s_x_stage)[kTcBM][18],
    uint32_t sm_lo_a,
    uint32_t sm_lo_b,
    uint32_t sm_hi_a,
    uint32_t sm_hi_b,
    uint32_t exp_lo_w,
    uint32_t exp_hi_w,
    uint32_t lut0,
    uint32_t lut1,
    uint32_t lut2,
    uint32_t lut3,
    int group,
    int sx_qbase,
    int j
) {
    uint32_t al0, al1, al2, al3;
    uint32_t ah0, ah1, ah2, ah3;
    decode_bf12x4_lut(sm_lo_a, exp_lo_w & 0xFFFFu, lut0, lut1, lut2, lut3, al0, al1);
    decode_bf12x4_lut(sm_lo_b, exp_lo_w >> 16,     lut0, lut1, lut2, lut3, al2, al3);
    decode_bf12x4_lut(sm_hi_a, exp_hi_w & 0xFFFFu, lut0, lut1, lut2, lut3, ah0, ah1);
    decode_bf12x4_lut(sm_hi_b, exp_hi_w >> 16,     lut0, lut1, lut2, lut3, ah2, ah3);

    const int sx_col = sx_qbase + j;
    #pragma unroll
    for (int mt = 0; mt < kTcMTiles; ++mt) {
        const int r_m = mt * 8 + group;
        const uint4 b = s_x_stage[r_m][sx_col];
        mma_m16n8k16_bf16_f32(
            acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3],
            al0, ah0, al1, ah1, b.x, b.y
        );
        mma_m16n8k16_bf16_f32(
            acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3],
            al2, ah2, al3, ah3, b.z, b.w
        );
    }
}

template <bool FUSE_ROCE_DOORBELL>
__global__ __launch_bounds__(288, 1) void bf12_tc_gemm_m17_128_tma_kernel(
    const uint16_t* __restrict__ x_full_bf16,
    int full_k,
    int slice_col_offset,
    const uint16_t* __restrict__ rms_weight_bf16,
    float rms_eps,
    const uint8_t* __restrict__ packed_dense,
    const int32_t* __restrict__ csr_row_ptr,
    const uint32_t* __restrict__ csr_col_val,
    const uint16_t* __restrict__ bias_bf16,
    const uint16_t* __restrict__ residual_add_bf16,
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
    int l2_prefetched_bytes,
    float relu2_clamp_scale,
    Bf12RoceDoorbellArgs roce
) {
    (void)roce;
#ifdef __NVCC__
    extern __shared__ __align__(16) uint8_t raw_smem[];
#else
    __shared__ __align__(16) uint8_t raw_smem[sizeof(Bf12TcTmaSmem)];
#endif
    Bf12TcTmaSmem* sm = reinterpret_cast<Bf12TcTmaSmem*>(raw_smem);

    uint32_t roce_seq = 0u;
    if constexpr (FUSE_ROCE_DOORBELL) {
        bf12_pdl_wait();
        roce_seq = bf12_roce_ld_relaxed_gpu_u32(&roce.counters[0]) + 1u;
    }

    const int bx = static_cast<int>(blockIdx.x);
    const int by = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);  // 0..287 (8 math warps + 1 TMA IO warp)
    const int warp = tid >> 5;                      // 0..8
    const int lane = tid & 31;                      // 0..31

    const int m_base = by * kTcBM;
    const int valid_m = min(kTcBM, max(0, M - m_base));
    const int n_col_base = bx * kTcTmaBN;
    const int valid_n = min(kTcTmaBN, max(0, N - n_col_base));
    const int nt_count = N / kBf12TileN;
    const int kc_count = K / kBf12ChunkK;
    const int n_tile_base = bx * kTcTmaWarpsN;
    const int n_valid_w = min(kTcTmaWarpsN, max(0, nt_count - n_tile_base));

    // Zero tail `s_x` rows `r in [valid_m, 64)` across both double-buffer stages:
    const int tail_rows = kTcBM - valid_m;
    const int total_tail_u4 = tail_rows * 18;
    for (int idx = tid; idx < total_tail_u4; idx += kTcTmaThreads) {
        const int r = valid_m + (idx / 18);
        const int c = idx % 18;
        sm->s_x[0][r][c] = make_uint4(0u, 0u, 0u, 0u);
        sm->s_x[1][r][c] = make_uint4(0u, 0u, 0u, 0u);
    }

    // Exact `0-ULP` 32-lane butterfly `s_inv_rms[0..valid_m-1]` over `full_k`:
    if (rms_weight_bf16 != nullptr) {
        for (int r = warp; r < valid_m; r += 9) {
            const uint16_t* row_src =
                x_full_bf16 + static_cast<size_t>(m_base + r) * static_cast<size_t>(full_k);
            float sq = 0.0f;
            for (int c_base = 0; c_base < full_k; c_base += kBf12ChunkK) {
                const int c0 = c_base + lane * 4;
                if (c0 + 3 < full_k) {
                    #pragma unroll
                    for (int d = 0; d < 4; ++d) {
                        const float xf = bf16_to_f32(row_src[c0 + d]);
                        sq = fadd_rn_f32(sq, fmul_rn_f32(xf, xf));
                    }
                } else {
                    for (int d = 0; d < 4 && (c0 + d) < full_k; ++d) {
                        const float xf = bf16_to_f32(row_src[c0 + d]);
                        sq = fadd_rn_f32(sq, fmul_rn_f32(xf, xf));
                    }
                }
            }
            sq = fadd_rn_f32(sq, __shfl_down_sync(~0u, sq, 16));
            sq = fadd_rn_f32(sq, __shfl_down_sync(~0u, sq, 8));
            sq = fadd_rn_f32(sq, __shfl_down_sync(~0u, sq, 4));
            sq = fadd_rn_f32(sq, __shfl_down_sync(~0u, sq, 2));
            sq = fadd_rn_f32(sq, __shfl_down_sync(~0u, sq, 1));
            if (lane == 0) {
                const float var = fdiv_rn_f32(sq, static_cast<float>(full_k));
                sm->s_inv_rms[r] = fdiv_rn_f32(1.0f, fsqrt_rn_f32(fadd_rn_f32(var, rms_eps)));
            }
        }
    }

    if (tid == 0) {
        mbarrier_init_u64(&sm->mbar_full[0], 1u);
        mbarrier_init_u64(&sm->mbar_full[1], 1u);
        mbarrier_init_u64(&sm->mbar_empty[0], 1u);
        mbarrier_init_u64(&sm->mbar_empty[1], 1u);
    }
    // Single CTA-wide barrier (the LAST `__syncthreads()` in the kernel!):
    __syncthreads();

    // Producer Warp `8` (`tid in [256, 287]`):
    if (warp == 8) {
        const int io_lane = lane;
        const uint32_t stage_tx_bytes =
            static_cast<uint32_t>(n_valid_w) * static_cast<uint32_t>(kBf12ChunkBytes) +
            static_cast<uint32_t>(valid_m) * 256u;
        const int total_x_halves = valid_m * 2;

        for (int chunk = 0; chunk < kc_count; ++chunk) {
            const int st = chunk & 1;
            if (chunk >= 2) {
                const uint32_t empty_parity = static_cast<uint32_t>(((chunk - 2) >> 1) & 1);
                if (io_lane == 0) {
                    mbarrier_wait_parity(&sm->mbar_empty[st], empty_parity);
                }
                __syncwarp();
            }
            if (io_lane == 0) {
                mbarrier_expect_tx_only(&sm->mbar_full[st], stage_tx_bytes);
            }
            __syncwarp();

            if (io_lane < n_valid_w) {
                const int nt_idx = n_tile_base + io_lane;
                const int l2_evict_policy = resolve_cta_l2_evict(nt_idx, kc_count, l2_prefetched_bytes);
                const uint8_t* gmem_w =
                    packed_dense +
                    (static_cast<size_t>(nt_idx) * static_cast<size_t>(kc_count) +
                     static_cast<size_t>(chunk)) * static_cast<size_t>(kBf12ChunkBytes);
                if (l2_evict_policy != 0) {
                    cp_async_bulk_g2s_evict_first(
                        &sm->u.s_w[st][io_lane][0], gmem_w, 3072u, &sm->mbar_full[st]
                    );
                } else {
                    cp_async_bulk_g2s(
                        &sm->u.s_w[st][io_lane][0], gmem_w, 3072u, &sm->mbar_full[st]
                    );
                }
            }

            const size_t x_chunk_col = static_cast<size_t>(slice_col_offset + chunk * kBf12ChunkK);
            for (int h_idx = io_lane; h_idx < total_x_halves; h_idx += 32) {
                const int r = h_idx >> 1;
                const int h = h_idx & 1;
                const uint16_t* gmem_x =
                    x_full_bf16 +
                    static_cast<size_t>(m_base + r) * static_cast<size_t>(full_k) +
                    x_chunk_col + static_cast<size_t>(h * 64);
                cp_async_bulk_g2s(&sm->s_x[st][r][h * 9], gmem_x, 128u, &sm->mbar_full[st]);
            }

            tma_fence_acq_rel_cta();
            __syncwarp();
            if (io_lane == 0) {
                mbarrier_arrive_u64(&sm->mbar_full[st]);
            }
        }
        return;
    }

    // Consumer Math Warps `0..7` (`tid < 256`):
    const int group = lane >> 2;
    const int quad = lane & 3;
    const int sx_qbase = (quad >> 1) * 9 + (quad & 1) * 4;
    const int n_tile_raw = n_tile_base + warp;
    const bool valid_tile = (n_tile_raw < nt_count);
    const int c16_rms = tid & 15;
    const int sx_col_rms = c16_rms + (c16_rms >> 3);
    const int r_base_rms = tid >> 4;

    float acc[kTcMTiles][4];
    #pragma unroll
    for (int mt = 0; mt < kTcMTiles; ++mt) {
        acc[mt][0] = 0.0f;
        acc[mt][1] = 0.0f;
        acc[mt][2] = 0.0f;
        acc[mt][3] = 0.0f;
    }

    for (int chunk = 0; chunk < kc_count; ++chunk) {
        const int st = chunk & 1;
        const uint32_t full_parity = static_cast<uint32_t>((chunk >> 1) & 1);
        if (lane == 0) {
            mbarrier_wait_parity(&sm->mbar_full[st], full_parity);
        }
        __syncwarp();

        if (rms_weight_bf16 != nullptr) {
            const size_t full_col =
                static_cast<size_t>(slice_col_offset + chunk * kBf12ChunkK + c16_rms * 8);
            const uint4 wv = load_bf16x8_u4(rms_weight_bf16 + full_col);
            for (int r = r_base_rms; r < valid_m; r += 16) {
                const float inv_m = sm->s_inv_rms[r];
                uint4 v = sm->s_x[st][r][sx_col_rms];
                v.x = scale_bf16x2_rmsnorm(v.x, wv.x, inv_m);
                v.y = scale_bf16x2_rmsnorm(v.y, wv.y, inv_m);
                v.z = scale_bf16x2_rmsnorm(v.z, wv.z, inv_m);
                v.w = scale_bf16x2_rmsnorm(v.w, wv.w, inv_m);
                sm->s_x[st][r][sx_col_rms] = v;
            }
            math_warps_sync_256();
        }

        if (valid_tile) {
            const uint8_t* s_cbase = &sm->u.s_w[st][warp][lane * 32];
            const uint4 sm_lo0 = *reinterpret_cast<const uint4*>(s_cbase + 0);
            const uint4 sm_lo1 = *reinterpret_cast<const uint4*>(s_cbase + 16);
            const uint4 sm_hi0 = *reinterpret_cast<const uint4*>(s_cbase + 1024 + 0);
            const uint4 sm_hi1 = *reinterpret_cast<const uint4*>(s_cbase + 1024 + 16);
            const uint4 exp_lo = *reinterpret_cast<const uint4*>(s_cbase + 2048 + 0);
            const uint4 exp_hi = *reinterpret_cast<const uint4*>(s_cbase + 2048 + 16);

            bf12_tc_tma_substep_j(
                acc, sm->s_x[st],
                sm_lo0.x, sm_lo0.y, sm_hi0.x, sm_hi0.y, exp_lo.x, exp_hi.x,
                lut0, lut1, lut2, lut3, group, sx_qbase, 0
            );
            bf12_tc_tma_substep_j(
                acc, sm->s_x[st],
                sm_lo0.z, sm_lo0.w, sm_hi0.z, sm_hi0.w, exp_lo.y, exp_hi.y,
                lut0, lut1, lut2, lut3, group, sx_qbase, 1
            );
            bf12_tc_tma_substep_j(
                acc, sm->s_x[st],
                sm_lo1.x, sm_lo1.y, sm_hi1.x, sm_hi1.y, exp_lo.z, exp_hi.z,
                lut0, lut1, lut2, lut3, group, sx_qbase, 2
            );
            bf12_tc_tma_substep_j(
                acc, sm->s_x[st],
                sm_lo1.z, sm_lo1.w, sm_hi1.z, sm_hi1.w, exp_lo.w, exp_hi.w,
                lut0, lut1, lut2, lut3, group, sx_qbase, 3
            );
        }

        tma_fence_view_async_shared();
        math_warps_sync_256();
        if (tid == 0) {
            mbarrier_arrive_u64(&sm->mbar_empty[st]);
        }
    }

    // CSR scalar epilogue + stage `[valid_m, valid_n]` into `sm->u.s_out` (reused AFTER Warp 8
    // exited and `math_warps_sync_256()` completed; `!valid_tile` warps MUST NOT early-return!):
    if (valid_tile) {
        const int first = n_tile_raw * kBf12TileN;
        const int f_lo = first + group;
        const int f_hi = first + 8 + group;
        const int local_c_lo = warp * kBf12TileN + group;
        const int local_c_hi = local_c_lo + 8;
        const int stream_l2_evict = resolve_cta_l2_evict(n_tile_raw, kc_count, l2_prefetched_bytes);

        if (nnz > 0 && (quad * 2) < valid_m) {
            const int s_lo = max(0, min(csr_row_ptr[f_lo], nnz));
            const int e_lo = max(s_lo, min(csr_row_ptr[f_lo + 1], nnz));
            for (int idx = s_lo; idx < e_lo; ++idx) {
                const uint32_t entry = ld_bf12_u32(csr_col_val + idx, stream_l2_evict);
                const int col = static_cast<int>(entry & 0xFFFFu);
                if (col < K) {
                    const float val = u32_to_f32(entry & 0xFFFF0000u);
                    const size_t full_col = static_cast<size_t>(slice_col_offset + col);
                    const float wf = (rms_weight_bf16 != nullptr)
                        ? bf16_to_f32(rms_weight_bf16[full_col])
                        : 1.0f;
                    #pragma unroll
                    for (int mt = 0; mt < kTcMTiles; ++mt) {
                        const int lr0 = mt * 8 + quad * 2;
                        const int lr1 = lr0 + 1;
                        if (lr0 < valid_m) {
                            uint16_t x0_u16 = x_full_bf16[
                                static_cast<size_t>(m_base + lr0) * static_cast<size_t>(full_k) + full_col
                            ];
                            if (rms_weight_bf16 != nullptr) {
                                x0_u16 = f32_to_bf16_rn(
                                    fmul_rn_f32(fmul_rn_f32(bf16_to_f32(x0_u16), sm->s_inv_rms[lr0]), wf)
                                );
                            }
                            acc[mt][0] = fadd_fmul_rn(acc[mt][0], val, bf16_to_f32(x0_u16));
                        }
                        if (lr1 < valid_m) {
                            uint16_t x1_u16 = x_full_bf16[
                                static_cast<size_t>(m_base + lr1) * static_cast<size_t>(full_k) + full_col
                            ];
                            if (rms_weight_bf16 != nullptr) {
                                x1_u16 = f32_to_bf16_rn(
                                    fmul_rn_f32(fmul_rn_f32(bf16_to_f32(x1_u16), sm->s_inv_rms[lr1]), wf)
                                );
                            }
                            acc[mt][1] = fadd_fmul_rn(acc[mt][1], val, bf16_to_f32(x1_u16));
                        }
                    }
                }
            }

            const int s_hi = max(0, min(csr_row_ptr[f_hi], nnz));
            const int e_hi = max(s_hi, min(csr_row_ptr[f_hi + 1], nnz));
            for (int idx2 = s_hi; idx2 < e_hi; ++idx2) {
                const uint32_t entry = ld_bf12_u32(csr_col_val + idx2, stream_l2_evict);
                const int col = static_cast<int>(entry & 0xFFFFu);
                if (col < K) {
                    const float val = u32_to_f32(entry & 0xFFFF0000u);
                    const size_t full_col = static_cast<size_t>(slice_col_offset + col);
                    const float wf = (rms_weight_bf16 != nullptr)
                        ? bf16_to_f32(rms_weight_bf16[full_col])
                        : 1.0f;
                    #pragma unroll
                    for (int mt = 0; mt < kTcMTiles; ++mt) {
                        const int lr0 = mt * 8 + quad * 2;
                        const int lr1 = lr0 + 1;
                        if (lr0 < valid_m) {
                            uint16_t x0_u16 = x_full_bf16[
                                static_cast<size_t>(m_base + lr0) * static_cast<size_t>(full_k) + full_col
                            ];
                            if (rms_weight_bf16 != nullptr) {
                                x0_u16 = f32_to_bf16_rn(
                                    fmul_rn_f32(fmul_rn_f32(bf16_to_f32(x0_u16), sm->s_inv_rms[lr0]), wf)
                                );
                            }
                            acc[mt][2] = fadd_fmul_rn(acc[mt][2], val, bf16_to_f32(x0_u16));
                        }
                        if (lr1 < valid_m) {
                            uint16_t x1_u16 = x_full_bf16[
                                static_cast<size_t>(m_base + lr1) * static_cast<size_t>(full_k) + full_col
                            ];
                            if (rms_weight_bf16 != nullptr) {
                                x1_u16 = f32_to_bf16_rn(
                                    fmul_rn_f32(fmul_rn_f32(bf16_to_f32(x1_u16), sm->s_inv_rms[lr1]), wf)
                                );
                            }
                            acc[mt][3] = fadd_fmul_rn(acc[mt][3], val, bf16_to_f32(x1_u16));
                        }
                    }
                }
            }
        }

        const bool has_bias = (bias_bf16 != nullptr);
        const float bias_lo = has_bias ? bf16_to_f32(bias_bf16[f_lo]) : 0.0f;
        const float bias_hi = has_bias ? bf16_to_f32(bias_bf16[f_hi]) : 0.0f;
        const float inv_clamp_scale = (relu2_clamp_scale > 0.0f) ? (1.0f / relu2_clamp_scale) : 0.0f;

        #pragma unroll
        for (int mt = 0; mt < kTcMTiles; ++mt) {
            const int lr0 = mt * 8 + quad * 2;
            const int lr1 = lr0 + 1;
            if (lr0 < valid_m) {
                const size_t row_off0 = static_cast<size_t>(m_base + lr0) * static_cast<size_t>(N);
                float fo_lo = 0.0f, fo_hi = 0.0f;
                uint16_t y_lo = 0u, y_hi = 0u;
                bf12_eval_epilogue_val(
                    acc[mt][0], bias_lo, has_bias, residual_add_bf16, row_off0 + f_lo,
                    relu2_clamp_scale, inv_clamp_scale, fo_lo, y_lo
                );
                bf12_eval_epilogue_val(
                    acc[mt][2], bias_hi, has_bias, residual_add_bf16, row_off0 + f_hi,
                    relu2_clamp_scale, inv_clamp_scale, fo_hi, y_hi
                );
                if (out_f32_opt != nullptr) {
                    out_f32_opt[row_off0 + f_lo] = fo_lo;
                    out_f32_opt[row_off0 + f_hi] = fo_hi;
                }
                sm->u.s_out[lr0][local_c_lo] = y_lo;
                sm->u.s_out[lr0][local_c_hi] = y_hi;
            }
            if (lr1 < valid_m) {
                const size_t row_off1 = static_cast<size_t>(m_base + lr1) * static_cast<size_t>(N);
                float fo_lo = 0.0f, fo_hi = 0.0f;
                uint16_t y_lo = 0u, y_hi = 0u;
                bf12_eval_epilogue_val(
                    acc[mt][1], bias_lo, has_bias, residual_add_bf16, row_off1 + f_lo,
                    relu2_clamp_scale, inv_clamp_scale, fo_lo, y_lo
                );
                bf12_eval_epilogue_val(
                    acc[mt][3], bias_hi, has_bias, residual_add_bf16, row_off1 + f_hi,
                    relu2_clamp_scale, inv_clamp_scale, fo_hi, y_hi
                );
                if (out_f32_opt != nullptr) {
                    out_f32_opt[row_off1 + f_lo] = fo_lo;
                    out_f32_opt[row_off1 + f_hi] = fo_hi;
                }
                sm->u.s_out[lr1][local_c_lo] = y_lo;
                sm->u.s_out[lr1][local_c_hi] = y_hi;
            }
        }
    }

    // Non-divergent barrier across all 8 math warps (including `!valid_tile` warps):
    math_warps_sync_256();

    const bool write_dram_bf16 = !FUSE_ROCE_DOORBELL || (roce.also_write_out_bf16 != 0);
    const bool out_aligned16 =
        (out_bf16 != nullptr) && ((reinterpret_cast<uintptr_t>(out_bf16) & 15u) == 0u);
    uint8_t* region = nullptr;
    uint8_t* send_slot_base = nullptr;
    if constexpr (FUSE_ROCE_DOORBELL) {
        region = bf12_roce_ptr(roce.region_base);
        send_slot_base =
            region + roce.send_off + static_cast<int64_t>(roce_seq & 1u) * roce.slot_bytes;
    }

    const int n_vecs = valid_n >> 3;  // `valid_n` is always a multiple of 16 -> `n_vecs` `128-bit` stores/row
    const int total_vecs = valid_m * n_vecs;
    for (int v_idx = tid; v_idx < total_vecs; v_idx += kTcTmaMathThreads) {
        const int lr = v_idx / n_vecs;
        const int vc = (v_idx % n_vecs) * 8;
        const uint4 pack_v = *reinterpret_cast<const uint4*>(&sm->u.s_out[lr][vc]);
        const size_t elem_off =
            static_cast<size_t>(m_base + lr) * static_cast<size_t>(N) +
            static_cast<size_t>(n_col_base + vc);
        if constexpr (FUSE_ROCE_DOORBELL) {
            bf12_st_global_v4_u32(send_slot_base + elem_off * 2u, pack_v);
        }
        if (write_dram_bf16 && out_bf16 != nullptr) {
            if (out_aligned16) {
                bf12_st_global_v4_u32(out_bf16 + elem_off, pack_v);
            } else {
                uint16_t* dst16 = out_bf16 + elem_off;
                #pragma unroll
                for (int d = 0; d < 8; ++d) {
                    dst16[d] = sm->u.s_out[lr][vc + d];
                }
            }
        }
    }

    if constexpr (FUSE_ROCE_DOORBELL) {
        math_warps_sync_256();
        if (tid == 0) {
            const uint32_t roce_grid_ctas =
                static_cast<uint32_t>(gridDim.x) * static_cast<uint32_t>(gridDim.y);
            const uint32_t nbytes =
                static_cast<uint32_t>(M) * static_cast<uint32_t>(N) * 2u;
            bf12_roce_doorbell_anygrid_rt(
                &roce.counters[roce.stage_idx],
                roce_grid_ctas,
                region + roce.ctrl_off,
                nbytes,
                roce_seq,
                roce.single_lane_max_bytes,
                &roce.counters[roce.rung_idx]
            );
        }
    }
}

struct alignas(16) Bf12TcV6FallbackSmem {
    union {
        alignas(16) uint4 s_x[2][kTcBM][16];
        alignas(16) uint16_t s_out[kTcBM][72];
    } u;
    alignas(16) float s_inv_rms[kTcBM];
};

template <bool FUSE_ROCE_DOORBELL>
__global__ __launch_bounds__(128, 2) void bf12_tc_gemm_m17_128_v6_fallback_kernel(
    const uint16_t* __restrict__ x_full_bf16,
    int full_k,
    int slice_col_offset,
    const uint16_t* __restrict__ rms_weight_bf16,
    float rms_eps,
    const uint8_t* __restrict__ packed_dense,
    const int32_t* __restrict__ csr_row_ptr,
    const uint32_t* __restrict__ csr_col_val,
    const uint16_t* __restrict__ bias_bf16,
    const uint16_t* __restrict__ residual_add_bf16,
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
    int l2_prefetched_bytes,
    float relu2_clamp_scale,
    Bf12RoceDoorbellArgs roce
) {
    (void)roce;
    __shared__ __align__(16) Bf12TcV6FallbackSmem sm;

    uint32_t roce_seq = 0u;
    if constexpr (FUSE_ROCE_DOORBELL) {
        bf12_pdl_wait();
        roce_seq = bf12_roce_ld_relaxed_gpu_u32(&roce.counters[0]) + 1u;
    }

    const int bx = static_cast<int>(blockIdx.x);
    const int by = static_cast<int>(blockIdx.y);
    const int m_base = by * kTcBM;
    const int valid_m = min(kTcBM, max(0, M - m_base));
    const int n_col_base = bx * kTcBN;
    const int valid_n = min(kTcBN, max(0, N - n_col_base));

    const int tid = static_cast<int>(threadIdx.x);  // 0..127 (4 warps)
    const int warp = tid >> 5;                      // 0..3
    const int lane = tid & 31;                      // 0..31
    const int group = lane >> 2;
    const int quad = lane & 3;

    const int nt_count = N / kBf12TileN;
    const int kc_count = K / kBf12ChunkK;
    const int n_tile_raw = bx * 4 + warp;
    const bool valid_tile = (n_tile_raw < nt_count);
    const int n_tile = valid_tile ? n_tile_raw : (nt_count - 1);
    const int stream_l2_evict = resolve_cta_l2_evict(n_tile, kc_count, l2_prefetched_bytes);

    if (rms_weight_bf16 != nullptr) {
        for (int r = warp; r < valid_m; r += 4) {
            const uint16_t* row_src =
                x_full_bf16 + static_cast<size_t>(m_base + r) * static_cast<size_t>(full_k);
            float sq = 0.0f;
            for (int c_base = 0; c_base < full_k; c_base += kBf12ChunkK) {
                const int c0 = c_base + lane * 4;
                if (c0 + 3 < full_k) {
                    #pragma unroll
                    for (int d = 0; d < 4; ++d) {
                        const float xf = bf16_to_f32(row_src[c0 + d]);
                        sq = fadd_rn_f32(sq, fmul_rn_f32(xf, xf));
                    }
                } else {
                    for (int d = 0; d < 4 && (c0 + d) < full_k; ++d) {
                        const float xf = bf16_to_f32(row_src[c0 + d]);
                        sq = fadd_rn_f32(sq, fmul_rn_f32(xf, xf));
                    }
                }
            }
            sq = fadd_rn_f32(sq, __shfl_down_sync(~0u, sq, 16));
            sq = fadd_rn_f32(sq, __shfl_down_sync(~0u, sq, 8));
            sq = fadd_rn_f32(sq, __shfl_down_sync(~0u, sq, 4));
            sq = fadd_rn_f32(sq, __shfl_down_sync(~0u, sq, 2));
            sq = fadd_rn_f32(sq, __shfl_down_sync(~0u, sq, 1));
            if (lane == 0) {
                const float var = fdiv_rn_f32(sq, static_cast<float>(full_k));
                sm.s_inv_rms[r] = fdiv_rn_f32(1.0f, fsqrt_rn_f32(fadd_rn_f32(var, rms_eps)));
            }
        }
        __syncthreads();
    }

    const uint8_t* w_tile_base =
        packed_dense +
        static_cast<size_t>(n_tile) * static_cast<size_t>(kc_count) * kBf12ChunkBytes +
        static_cast<size_t>(lane) * 32u;

    auto stage_x_chunk = [&](int stage, int chunk_k) {
        #pragma unroll
        for (int v_it = 0; v_it < 8; ++v_it) {
            const int idx = v_it * kTcThreads + tid;
            const int r = idx >> 4;
            const int c = idx & 15;
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            if (r < valid_m) {
                const size_t full_col =
                    static_cast<size_t>(slice_col_offset + chunk_k * kBf12ChunkK + c * 8);
                val = load_bf16x8_u4(
                    x_full_bf16 + static_cast<size_t>(m_base + r) * static_cast<size_t>(full_k) + full_col
                );
                if (rms_weight_bf16 != nullptr) {
                    const uint4 wv = load_bf16x8_u4(rms_weight_bf16 + full_col);
                    const float inv_m = sm.s_inv_rms[r];
                    val.x = scale_bf16x2_rmsnorm(val.x, wv.x, inv_m);
                    val.y = scale_bf16x2_rmsnorm(val.y, wv.y, inv_m);
                    val.z = scale_bf16x2_rmsnorm(val.z, wv.z, inv_m);
                    val.w = scale_bf16x2_rmsnorm(val.w, wv.w, inv_m);
                }
            }
            sm.u.s_x[stage][r][tc_swiz_u4(r, c)] = val;
        }
    };

    float acc[kTcMTiles][4];
    #pragma unroll
    for (int mt = 0; mt < kTcMTiles; ++mt) {
        acc[mt][0] = 0.0f;
        acc[mt][1] = 0.0f;
        acc[mt][2] = 0.0f;
        acc[mt][3] = 0.0f;
    }

    stage_x_chunk(0, 0);
    for (int chunk = 0; chunk < kc_count; ++chunk) {
        const int cur_stage = chunk & 1;
        if (chunk + 1 < kc_count) {
            stage_x_chunk(cur_stage ^ 1, chunk + 1);
        }
        const uint8_t* cbase = w_tile_base + static_cast<size_t>(chunk) * kBf12ChunkBytes;
        uint4 sm_lo0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 sm_lo1 = make_uint4(0u, 0u, 0u, 0u);
        uint4 sm_hi0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 sm_hi1 = make_uint4(0u, 0u, 0u, 0u);
        uint4 exp_lo = make_uint4(0u, 0u, 0u, 0u);
        uint4 exp_hi = make_uint4(0u, 0u, 0u, 0u);
        if (valid_tile) {
            sm_lo0 = ld_stream_u4(cbase + 0);
            sm_lo1 = ld_stream_u4(cbase + 16);
            sm_hi0 = ld_stream_u4(cbase + 1024 + 0);
            sm_hi1 = ld_stream_u4(cbase + 1024 + 16);
            exp_lo = ld_stream_u4(cbase + 2048 + 0);
            exp_hi = ld_stream_u4(cbase + 2048 + 16);
        }
        __syncthreads();

        if (valid_tile) {
            bf12_tc_substep_j(
                acc, sm.u.s_x[cur_stage],
                sm_lo0.x, sm_lo0.y, sm_hi0.x, sm_hi0.y, exp_lo.x, exp_hi.x,
                lut0, lut1, lut2, lut3, group, quad, 0
            );
            bf12_tc_substep_j(
                acc, sm.u.s_x[cur_stage],
                sm_lo0.z, sm_lo0.w, sm_hi0.z, sm_hi0.w, exp_lo.y, exp_hi.y,
                lut0, lut1, lut2, lut3, group, quad, 1
            );
            bf12_tc_substep_j(
                acc, sm.u.s_x[cur_stage],
                sm_lo1.x, sm_lo1.y, sm_hi1.x, sm_hi1.y, exp_lo.z, exp_hi.z,
                lut0, lut1, lut2, lut3, group, quad, 2
            );
            bf12_tc_substep_j(
                acc, sm.u.s_x[cur_stage],
                sm_lo1.z, sm_lo1.w, sm_hi1.z, sm_hi1.w, exp_lo.w, exp_hi.w,
                lut0, lut1, lut2, lut3, group, quad, 3
            );
        }
        __syncthreads();
    }

    if (valid_tile) {
        const int first = n_tile_raw * kBf12TileN;
        const int f_lo = first + group;
        const int f_hi = first + 8 + group;
        const int local_c_lo = warp * kBf12TileN + group;
        const int local_c_hi = local_c_lo + 8;

        if (nnz > 0 && (quad * 2) < valid_m) {
            const int s_lo = max(0, min(csr_row_ptr[f_lo], nnz));
            const int e_lo = max(s_lo, min(csr_row_ptr[f_lo + 1], nnz));
            for (int idx = s_lo; idx < e_lo; ++idx) {
                const uint32_t entry = ld_bf12_u32(csr_col_val + idx, stream_l2_evict);
                const int col = static_cast<int>(entry & 0xFFFFu);
                if (col < K) {
                    const float val = u32_to_f32(entry & 0xFFFF0000u);
                    const size_t full_col = static_cast<size_t>(slice_col_offset + col);
                    const float wf = (rms_weight_bf16 != nullptr)
                        ? bf16_to_f32(rms_weight_bf16[full_col])
                        : 1.0f;
                    #pragma unroll
                    for (int mt = 0; mt < kTcMTiles; ++mt) {
                        const int lr0 = mt * 8 + quad * 2;
                        const int lr1 = lr0 + 1;
                        if (lr0 < valid_m) {
                            uint16_t x0_u16 = x_full_bf16[
                                static_cast<size_t>(m_base + lr0) * static_cast<size_t>(full_k) + full_col
                            ];
                            if (rms_weight_bf16 != nullptr) {
                                x0_u16 = f32_to_bf16_rn(
                                    fmul_rn_f32(fmul_rn_f32(bf16_to_f32(x0_u16), sm.s_inv_rms[lr0]), wf)
                                );
                            }
                            acc[mt][0] = fadd_fmul_rn(acc[mt][0], val, bf16_to_f32(x0_u16));
                        }
                        if (lr1 < valid_m) {
                            uint16_t x1_u16 = x_full_bf16[
                                static_cast<size_t>(m_base + lr1) * static_cast<size_t>(full_k) + full_col
                            ];
                            if (rms_weight_bf16 != nullptr) {
                                x1_u16 = f32_to_bf16_rn(
                                    fmul_rn_f32(fmul_rn_f32(bf16_to_f32(x1_u16), sm.s_inv_rms[lr1]), wf)
                                );
                            }
                            acc[mt][1] = fadd_fmul_rn(acc[mt][1], val, bf16_to_f32(x1_u16));
                        }
                    }
                }
            }

            const int s_hi = max(0, min(csr_row_ptr[f_hi], nnz));
            const int e_hi = max(s_hi, min(csr_row_ptr[f_hi + 1], nnz));
            for (int idx2 = s_hi; idx2 < e_hi; ++idx2) {
                const uint32_t entry = ld_bf12_u32(csr_col_val + idx2, stream_l2_evict);
                const int col = static_cast<int>(entry & 0xFFFFu);
                if (col < K) {
                    const float val = u32_to_f32(entry & 0xFFFF0000u);
                    const size_t full_col = static_cast<size_t>(slice_col_offset + col);
                    const float wf = (rms_weight_bf16 != nullptr)
                        ? bf16_to_f32(rms_weight_bf16[full_col])
                        : 1.0f;
                    #pragma unroll
                    for (int mt = 0; mt < kTcMTiles; ++mt) {
                        const int lr0 = mt * 8 + quad * 2;
                        const int lr1 = lr0 + 1;
                        if (lr0 < valid_m) {
                            uint16_t x0_u16 = x_full_bf16[
                                static_cast<size_t>(m_base + lr0) * static_cast<size_t>(full_k) + full_col
                            ];
                            if (rms_weight_bf16 != nullptr) {
                                x0_u16 = f32_to_bf16_rn(
                                    fmul_rn_f32(fmul_rn_f32(bf16_to_f32(x0_u16), sm.s_inv_rms[lr0]), wf)
                                );
                            }
                            acc[mt][2] = fadd_fmul_rn(acc[mt][2], val, bf16_to_f32(x0_u16));
                        }
                        if (lr1 < valid_m) {
                            uint16_t x1_u16 = x_full_bf16[
                                static_cast<size_t>(m_base + lr1) * static_cast<size_t>(full_k) + full_col
                            ];
                            if (rms_weight_bf16 != nullptr) {
                                x1_u16 = f32_to_bf16_rn(
                                    fmul_rn_f32(fmul_rn_f32(bf16_to_f32(x1_u16), sm.s_inv_rms[lr1]), wf)
                                );
                            }
                            acc[mt][3] = fadd_fmul_rn(acc[mt][3], val, bf16_to_f32(x1_u16));
                        }
                    }
                }
            }
        }

        const bool has_bias = (bias_bf16 != nullptr);
        const float bias_lo = has_bias ? bf16_to_f32(bias_bf16[f_lo]) : 0.0f;
        const float bias_hi = has_bias ? bf16_to_f32(bias_bf16[f_hi]) : 0.0f;
        const float inv_clamp_scale = (relu2_clamp_scale > 0.0f) ? (1.0f / relu2_clamp_scale) : 0.0f;

        #pragma unroll
        for (int mt = 0; mt < kTcMTiles; ++mt) {
            const int lr0 = mt * 8 + quad * 2;
            const int lr1 = lr0 + 1;
            if (lr0 < valid_m) {
                const size_t row_off0 = static_cast<size_t>(m_base + lr0) * static_cast<size_t>(N);
                float fo_lo = 0.0f, fo_hi = 0.0f;
                uint16_t y_lo = 0u, y_hi = 0u;
                bf12_eval_epilogue_val(
                    acc[mt][0], bias_lo, has_bias, residual_add_bf16, row_off0 + f_lo,
                    relu2_clamp_scale, inv_clamp_scale, fo_lo, y_lo
                );
                bf12_eval_epilogue_val(
                    acc[mt][2], bias_hi, has_bias, residual_add_bf16, row_off0 + f_hi,
                    relu2_clamp_scale, inv_clamp_scale, fo_hi, y_hi
                );
                if (out_f32_opt != nullptr) {
                    out_f32_opt[row_off0 + f_lo] = fo_lo;
                    out_f32_opt[row_off0 + f_hi] = fo_hi;
                }
                sm.u.s_out[lr0][local_c_lo] = y_lo;
                sm.u.s_out[lr0][local_c_hi] = y_hi;
            }
            if (lr1 < valid_m) {
                const size_t row_off1 = static_cast<size_t>(m_base + lr1) * static_cast<size_t>(N);
                float fo_lo = 0.0f, fo_hi = 0.0f;
                uint16_t y_lo = 0u, y_hi = 0u;
                bf12_eval_epilogue_val(
                    acc[mt][1], bias_lo, has_bias, residual_add_bf16, row_off1 + f_lo,
                    relu2_clamp_scale, inv_clamp_scale, fo_lo, y_lo
                );
                bf12_eval_epilogue_val(
                    acc[mt][3], bias_hi, has_bias, residual_add_bf16, row_off1 + f_hi,
                    relu2_clamp_scale, inv_clamp_scale, fo_hi, y_hi
                );
                if (out_f32_opt != nullptr) {
                    out_f32_opt[row_off1 + f_lo] = fo_lo;
                    out_f32_opt[row_off1 + f_hi] = fo_hi;
                }
                sm.u.s_out[lr1][local_c_lo] = y_lo;
                sm.u.s_out[lr1][local_c_hi] = y_hi;
            }
        }
    }

    __syncthreads();

    const bool write_dram_bf16 = !FUSE_ROCE_DOORBELL || (roce.also_write_out_bf16 != 0);
    const bool out_aligned16 =
        (out_bf16 != nullptr) && ((reinterpret_cast<uintptr_t>(out_bf16) & 15u) == 0u);
    uint8_t* region = nullptr;
    uint8_t* send_slot_base = nullptr;
    if constexpr (FUSE_ROCE_DOORBELL) {
        region = bf12_roce_ptr(roce.region_base);
        send_slot_base =
            region + roce.send_off + static_cast<int64_t>(roce_seq & 1u) * roce.slot_bytes;
    }

    const int n_vecs = valid_n >> 3;
    const int total_vecs = valid_m * n_vecs;
    for (int v_idx = tid; v_idx < total_vecs; v_idx += kTcThreads) {
        const int lr = v_idx / n_vecs;
        const int vc = (v_idx % n_vecs) * 8;
        const uint4 pack_v = *reinterpret_cast<const uint4*>(&sm.u.s_out[lr][vc]);
        const size_t elem_off =
            static_cast<size_t>(m_base + lr) * static_cast<size_t>(N) +
            static_cast<size_t>(n_col_base + vc);
        if constexpr (FUSE_ROCE_DOORBELL) {
            bf12_st_global_v4_u32(send_slot_base + elem_off * 2u, pack_v);
        }
        if (write_dram_bf16 && out_bf16 != nullptr) {
            if (out_aligned16) {
                bf12_st_global_v4_u32(out_bf16 + elem_off, pack_v);
            } else {
                uint16_t* dst16 = out_bf16 + elem_off;
                #pragma unroll
                for (int d = 0; d < 8; ++d) {
                    dst16[d] = sm.u.s_out[lr][vc + d];
                }
            }
        }
    }

    if constexpr (FUSE_ROCE_DOORBELL) {
        __syncthreads();
        if (tid == 0) {
            const uint32_t roce_grid_ctas =
                static_cast<uint32_t>(gridDim.x) * static_cast<uint32_t>(gridDim.y);
            const uint32_t nbytes =
                static_cast<uint32_t>(M) * static_cast<uint32_t>(N) * 2u;
            bf12_roce_doorbell_anygrid_rt(
                &roce.counters[roce.stage_idx],
                roce_grid_ctas,
                region + roce.ctrl_off,
                nbytes,
                roce_seq,
                roce.single_lane_max_bytes,
                &roce.counters[roce.rung_idx]
            );
        }
    }
}

template <int M_CAP>
__device__ __forceinline__ void bf12_gemv_finalize_fused_row_v6(
    float (&acc)[M_CAP],
    const uint16_t* __restrict__ x_full_bf16,
    int full_k,
    int slice_col_offset,
    const uint16_t* __restrict__ rms_weight_bf16,
    const float (&s_inv_rms)[M_CAP],
    const int32_t* __restrict__ csr_row_ptr,
    const uint32_t* __restrict__ csr_col_val,
    const uint16_t* __restrict__ bias_bf16,
    const uint16_t* __restrict__ residual_add_bf16,
    uint16_t* __restrict__ out_bf16,
    float* __restrict__ out_f32_opt,
    uint16_t* s_roce_col_dst,
    int roce_col_stride,
    bool write_dram_bf16,
    int row,
    int lane,
    int M,
    int N,
    int K,
    int nnz,
    int stream_l2_evict,
    float relu2_clamp_scale
) {
    if (nnz > 0) {
        const int s_ptr = max(0, min(csr_row_ptr[row], nnz));
        const int e_ptr = max(s_ptr, min(csr_row_ptr[row + 1], nnz));
        for (int idx = s_ptr + lane; idx < e_ptr; idx += 32) {
            const uint32_t entry = ld_bf12_u32(csr_col_val + idx, stream_l2_evict);
            const int col = static_cast<int>(entry & 0xFFFFu);
            if (col < K) {
                const float val = u32_to_f32(entry & 0xFFFF0000u);
                const size_t full_col = static_cast<size_t>(slice_col_offset + col);
                const float wf = (rms_weight_bf16 != nullptr)
                    ? bf16_to_f32(rms_weight_bf16[full_col])
                    : 1.0f;
                #pragma unroll
                for (int m = 0; m < M_CAP; ++m) {
                    if (m < M) {
                        uint16_t x_u16 = x_full_bf16[
                            static_cast<size_t>(m) * static_cast<size_t>(full_k) + full_col
                        ];
                        if (rms_weight_bf16 != nullptr) {
                            x_u16 = f32_to_bf16_rn(
                                fmul_rn_f32(fmul_rn_f32(bf16_to_f32(x_u16), s_inv_rms[m]), wf)
                            );
                        }
                        acc[m] = fma_rn_f32(val, bf16_to_f32(x_u16), acc[m]);
                    }
                }
            }
        }
    }

    const bool has_bias = (bias_bf16 != nullptr);
    const float bias_f = has_bias ? bf16_to_f32(bias_bf16[row]) : 0.0f;
    const float inv_clamp_scale = (relu2_clamp_scale > 0.0f) ? (1.0f / relu2_clamp_scale) : 0.0f;

    #pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        float sum_m = acc[m];
        sum_m = fadd_rn_f32(sum_m, __shfl_down_sync(~0u, sum_m, 16));
        sum_m = fadd_rn_f32(sum_m, __shfl_down_sync(~0u, sum_m, 8));
        sum_m = fadd_rn_f32(sum_m, __shfl_down_sync(~0u, sum_m, 4));
        sum_m = fadd_rn_f32(sum_m, __shfl_down_sync(~0u, sum_m, 2));
        sum_m = fadd_rn_f32(sum_m, __shfl_down_sync(~0u, sum_m, 1));
        if (lane == 0 && m < M) {
            const size_t out_idx = static_cast<size_t>(m) * static_cast<size_t>(N) + row;
            float f_out = 0.0f;
            uint16_t y = 0u;
            bf12_eval_epilogue_val(
                sum_m, bias_f, has_bias, residual_add_bf16, out_idx,
                relu2_clamp_scale, inv_clamp_scale, f_out, y
            );
            if (out_f32_opt != nullptr) {
                out_f32_opt[out_idx] = f_out;
            }
            if (s_roce_col_dst != nullptr) {
                s_roce_col_dst[m * roce_col_stride] = y;
            }
            if (write_dram_bf16 && out_bf16 != nullptr) {
                out_bf16[out_idx] = y;
            }
        }
    }
}

template <int M_CAP, bool FUSE_ROCE_DOORBELL>
__global__ __launch_bounds__(256, 3) void bf12_gemv_m1_16_v6_kernel(
    const uint16_t* __restrict__ x_full_bf16,
    int full_k,
    int slice_col_offset,
    const uint16_t* __restrict__ rms_weight_bf16,
    float rms_eps,
    const uint8_t* __restrict__ packed_dense,
    const int32_t* __restrict__ csr_row_ptr,
    const uint32_t* __restrict__ csr_col_val,
    const uint16_t* __restrict__ bias_bf16,
    const uint16_t* __restrict__ residual_add_bf16,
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
    int l2_prefetched_bytes,
    float relu2_clamp_scale,
    Bf12RoceDoorbellArgs roce
) {
    (void)roce;
    if constexpr (FUSE_ROCE_DOORBELL) {
        bf12_pdl_wait();
    }

    constexpr int kRoceCols = (M_CAP <= 8) ? 16 : 8;
    __shared__ __align__(16) uint2 s_x[M_CAP][kGemvStageChunks * 32];
    __shared__ float s_inv_rms[M_CAP];
    __shared__ __align__(16) uint16_t s_roce_out[FUSE_ROCE_DOORBELL ? M_CAP : 1][FUSE_ROCE_DOORBELL ? kRoceCols : 1];

    const int tid = static_cast<int>(threadIdx.x);
    const int r8 = tid >> 5;
    const int lane = tid & 31;
    const int kc_count = K / kBf12ChunkK;
    const uint32_t exp_shift = static_cast<uint32_t>((lane & 1) * 16);

    uint32_t roce_seq = 0u;
    if constexpr (FUSE_ROCE_DOORBELL) {
        roce_seq = bf12_roce_ld_relaxed_gpu_u32(&roce.counters[0]) + 1u;
    }
    const bool write_dram_bf16 = !FUSE_ROCE_DOORBELL || (roce.also_write_out_bf16 != 0);

    if (rms_weight_bf16 != nullptr) {
        for (int m = r8; m < M_CAP; m += kGemvRowsPerCta) {
            float sq = 0.0f;
            if (m < M) {
                const uint16_t* row_src =
                    x_full_bf16 + static_cast<size_t>(m) * static_cast<size_t>(full_k);
                for (int c_base = 0; c_base < full_k; c_base += kBf12ChunkK) {
                    const int c0 = c_base + lane * 4;
                    if (c0 + 3 < full_k) {
                        #pragma unroll
                        for (int d = 0; d < 4; ++d) {
                            const float xf = bf16_to_f32(row_src[c0 + d]);
                            sq = fadd_rn_f32(sq, fmul_rn_f32(xf, xf));
                        }
                    } else {
                        for (int d = 0; d < 4 && (c0 + d) < full_k; ++d) {
                            const float xf = bf16_to_f32(row_src[c0 + d]);
                            sq = fadd_rn_f32(sq, fmul_rn_f32(xf, xf));
                        }
                    }
                }
                sq = fadd_rn_f32(sq, __shfl_down_sync(~0u, sq, 16));
                sq = fadd_rn_f32(sq, __shfl_down_sync(~0u, sq, 8));
                sq = fadd_rn_f32(sq, __shfl_down_sync(~0u, sq, 4));
                sq = fadd_rn_f32(sq, __shfl_down_sync(~0u, sq, 2));
                sq = fadd_rn_f32(sq, __shfl_down_sync(~0u, sq, 1));
                if (lane == 0) {
                    const float var = fdiv_rn_f32(sq, static_cast<float>(full_k));
                    s_inv_rms[m] = fdiv_rn_f32(1.0f, fsqrt_rn_f32(fadd_rn_f32(var, rms_eps)));
                }
            } else if (lane == 0) {
                s_inv_rms[m] = 0.0f;
            }
        }
        __syncthreads();
    }

    auto stage_fused_sx_tile = [&](int kc_base, int stage_chunks) {
        const int u4_valid = stage_chunks * 16;
        constexpr int kTotalU4Slots = M_CAP * 128;
        constexpr int kStageIters = (kTotalU4Slots + kGemvThreads - 1) / kGemvThreads;
        #pragma unroll
        for (int it = 0; it < kStageIters; ++it) {
            const int idx = it * kGemvThreads + tid;
            if (idx < kTotalU4Slots) {
                const int m = idx >> 7;
                const int c_u4 = idx & 127;
                if (c_u4 < u4_valid) {
                    uint4 v = make_uint4(0u, 0u, 0u, 0u);
                    if (m < M) {
                        const size_t full_col =
                            static_cast<size_t>(slice_col_offset + kc_base * kBf12ChunkK + c_u4 * 8);
                        v = load_bf16x8_u4(
                            x_full_bf16 + static_cast<size_t>(m) * static_cast<size_t>(full_k) + full_col
                        );
                        if (rms_weight_bf16 != nullptr) {
                            const uint4 wv = load_bf16x8_u4(rms_weight_bf16 + full_col);
                            const float inv_m = s_inv_rms[m];
                            v.x = scale_bf16x2_rmsnorm(v.x, wv.x, inv_m);
                            v.y = scale_bf16x2_rmsnorm(v.y, wv.y, inv_m);
                            v.z = scale_bf16x2_rmsnorm(v.z, wv.z, inv_m);
                            v.w = scale_bf16x2_rmsnorm(v.w, wv.w, inv_m);
                        }
                    }
                    *reinterpret_cast<uint4*>(&s_x[m][c_u4 * 2]) = v;
                }
            }
        }
    };

    int col_base = 0;
    if constexpr (M_CAP <= 8) {
        const int nt_idx = static_cast<int>(blockIdx.x);
        col_base = nt_idx * kBf12TileN;
        const int row_lo = col_base + r8;
        const int row_hi = row_lo + kGemvRowsPerCta;
        const bool lo_valid = (row_lo < N);
        const bool hi_valid = (row_hi < N);
        const int stream_l2_evict = resolve_cta_l2_evict(nt_idx, kc_count, l2_prefetched_bytes);

        const uint8_t* tile0 =
            packed_dense +
            static_cast<size_t>(nt_idx) * static_cast<size_t>(kc_count) * kBf12ChunkBytes;
        const uint8_t* sm_lo_ptr = tile0 + r8 * 128 + lane * 4;
        const uint8_t* sm_hi_ptr = tile0 + 1024 + r8 * 128 + lane * 4;
        const uint8_t* exp_lh_ptr = tile0 + 2048 + r8 * 128 + lane * 4;
        const int src_lo = ((lane >> 3) << 3) | ((lane >> 1) & 3);
        const int src_hi = src_lo | 4;

        float acc_lo[M_CAP];
        float acc_hi[M_CAP];
        #pragma unroll
        for (int m = 0; m < M_CAP; ++m) {
            acc_lo[m] = 0.0f;
            acc_hi[m] = 0.0f;
        }

        for (int kc_base = 0; kc_base < kc_count; kc_base += kGemvStageChunks) {
            const int stage_chunks = min(kGemvStageChunks, kc_count - kc_base);
            stage_fused_sx_tile(kc_base, stage_chunks);
            __syncthreads();

            if (lo_valid) {
                for (int sc = 0; sc < stage_chunks; ++sc) {
                    const uint32_t sm4_lo = ld_bf12_u32(sm_lo_ptr, stream_l2_evict);
                    const uint32_t sm4_hi = hi_valid ? ld_bf12_u32(sm_hi_ptr, stream_l2_evict) : 0u;
                    const uint32_t raw_e  = ld_bf12_u32(exp_lh_ptr, stream_l2_evict);
                    sm_lo_ptr += kBf12ChunkBytes;
                    sm_hi_ptr += kBf12ChunkBytes;
                    exp_lh_ptr += kBf12ChunkBytes;

                    const uint32_t exp_lo = __shfl_sync(~0u, raw_e, src_lo);
                    const uint32_t exp_hi = __shfl_sync(~0u, raw_e, src_hi);
                    bf12_gemv_accum_chunk_pair<M_CAP>(
                        acc_lo, acc_hi, s_x,
                        sm4_lo, sm4_hi,
                        (exp_lo >> exp_shift) & 0xFFFFu,
                        (exp_hi >> exp_shift) & 0xFFFFu,
                        lut0, lut1, lut2, lut3, sc * 32 + lane
                    );
                }
            }

            if (kc_base + kGemvStageChunks < kc_count) {
                __syncthreads();
            }
        }

        if (lo_valid) {
            bf12_gemv_finalize_fused_row_v6<M_CAP>(
                acc_lo, x_full_bf16, full_k, slice_col_offset, rms_weight_bf16, s_inv_rms,
                csr_row_ptr, csr_col_val, bias_bf16, residual_add_bf16,
                out_bf16, out_f32_opt,
                FUSE_ROCE_DOORBELL ? &s_roce_out[0][r8] : nullptr,
                kRoceCols, write_dram_bf16,
                row_lo, lane, M, N, K, nnz, stream_l2_evict, relu2_clamp_scale
            );
        }
        if (hi_valid) {
            bf12_gemv_finalize_fused_row_v6<M_CAP>(
                acc_hi, x_full_bf16, full_k, slice_col_offset, rms_weight_bf16, s_inv_rms,
                csr_row_ptr, csr_col_val, bias_bf16, residual_add_bf16,
                out_bf16, out_f32_opt,
                FUSE_ROCE_DOORBELL ? &s_roce_out[0][kGemvRowsPerCta + r8] : nullptr,
                kRoceCols, write_dram_bf16,
                row_hi, lane, M, N, K, nnz, stream_l2_evict, relu2_clamp_scale
            );
        }
    } else {
        const int half_tile = static_cast<int>(blockIdx.x);
        const int nt_idx = half_tile >> 1;
        const int half = half_tile & 1;
        col_base = nt_idx * kBf12TileN + half * kGemvRowsPerCta;
        const int row = col_base + r8;
        const bool row_valid = (row < N);
        const int stream_l2_evict = resolve_cta_l2_evict(nt_idx, kc_count, l2_prefetched_bytes);

        const uint8_t* tile0 =
            packed_dense +
            static_cast<size_t>(nt_idx) * static_cast<size_t>(kc_count) * kBf12ChunkBytes;
        const uint8_t* sm_ptr = tile0 + half * 1024 + r8 * 128 + lane * 4;
        const uint8_t* exp_ptr =
            tile0 + 2048 + r8 * 128 + (lane >> 3) * 32 + half * 16 + ((lane >> 1) & 3) * 4;

        float acc[M_CAP];
        #pragma unroll
        for (int m = 0; m < M_CAP; ++m) {
            acc[m] = 0.0f;
        }

        for (int kc_base = 0; kc_base < kc_count; kc_base += kGemvStageChunks) {
            const int stage_chunks = min(kGemvStageChunks, kc_count - kc_base);
            stage_fused_sx_tile(kc_base, stage_chunks);
            __syncthreads();

            if (row_valid) {
                for (int sc = 0; sc < stage_chunks; ++sc) {
                    const uint32_t sm4 = ld_bf12_u32(sm_ptr, stream_l2_evict);
                    const uint32_t exp_w = ld_bf12_u32(exp_ptr, stream_l2_evict);
                    sm_ptr += kBf12ChunkBytes;
                    exp_ptr += kBf12ChunkBytes;
                    bf12_gemv_accum_chunk<M_CAP>(
                        acc, s_x, sm4, (exp_w >> exp_shift) & 0xFFFFu,
                        lut0, lut1, lut2, lut3, sc * 32 + lane
                    );
                }
            }

            if (kc_base + kGemvStageChunks < kc_count) {
                __syncthreads();
            }
        }

        if (row_valid) {
            bf12_gemv_finalize_fused_row_v6<M_CAP>(
                acc, x_full_bf16, full_k, slice_col_offset, rms_weight_bf16, s_inv_rms,
                csr_row_ptr, csr_col_val, bias_bf16, residual_add_bf16,
                out_bf16, out_f32_opt,
                FUSE_ROCE_DOORBELL ? &s_roce_out[0][r8] : nullptr,
                kRoceCols, write_dram_bf16,
                row, lane, M, N, K, nnz, stream_l2_evict, relu2_clamp_scale
            );
        }
    }

    if constexpr (FUSE_ROCE_DOORBELL) {
        bf12_gemv_roce_flush_and_doorbell<M_CAP, kRoceCols>(
            s_roce_out, roce, roce_seq, tid, col_base, M, N, static_cast<uint32_t>(gridDim.x)
        );
    }
}

#if !BF12UG_HAS_CUDA_RUNTIME
[[maybe_unused]] static void bf12ug_force_instantiate_device_ast() {
    auto p0 = &bf12_tc_gemm_m17_128_tma_kernel<false>;
    auto p1 = &bf12_tc_gemm_m17_128_tma_kernel<true>;
    auto p2 = &bf12_tc_gemm_m17_128_v6_fallback_kernel<false>;
    auto p3 = &bf12_tc_gemm_m17_128_v6_fallback_kernel<true>;
    auto g1 = &bf12_gemv_m1_16_v6_kernel<1, false>;
    auto g2 = &bf12_gemv_m1_16_v6_kernel<2, false>;
    auto g3 = &bf12_gemv_m1_16_v6_kernel<3, false>;
    auto g4 = &bf12_gemv_m1_16_v6_kernel<4, false>;
    auto g8 = &bf12_gemv_m1_16_v6_kernel<8, false>;
    auto g16 = &bf12_gemv_m1_16_v6_kernel<16, false>;
    auto gr1 = &bf12_gemv_m1_16_v6_kernel<1, true>;
    auto gr4 = &bf12_gemv_m1_16_v6_kernel<4, true>;
    auto gr8 = &bf12_gemv_m1_16_v6_kernel<8, true>;
    auto gr16 = &bf12_gemv_m1_16_v6_kernel<16, true>;
    auto k_v4_1 = &bf12_gemv_m1_16_kernel<1>;
    auto k_v4_8 = &bf12_gemv_m1_16_kernel<8>;
    auto k_v4_16 = &bf12_gemv_m1_16_kernel<16>;
    auto k_f_1 = &bf12_gemv_m1_16_fused_kernel<1>;
    auto k_f_8 = &bf12_gemv_m1_16_fused_kernel<8>;
    auto k_f_16 = &bf12_gemv_m1_16_fused_kernel<16>;
    auto k_v5 = &bf12_gemv_m1_16_v5_kernel<4, true, true, true>;
    auto k_fv5 = &bf12_gemv_m1_16_fused_v5_kernel<4, true>;
    auto k_cs = &bf12_colskip_gemv_kernel<1>;
    (void)p0; (void)p1; (void)p2; (void)p3;
    (void)g1; (void)g2; (void)g3; (void)g4; (void)g8; (void)g16;
    (void)gr1; (void)gr4; (void)gr8; (void)gr16;
    (void)k_v4_1; (void)k_v4_8; (void)k_v4_16;
    (void)k_f_1; (void)k_f_8; (void)k_f_16;
    (void)k_v5; (void)k_fv5; (void)k_cs;
}
#endif

#endif  // __CUDACC__

#if !BF12UG_HAS_CUDA_RUNTIME  // Bit-exact C++17 host CTA/warp execution of the identical kernels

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
    // Exact PTX ISA 8.x `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` warp simulation.
    float mat_a[16][16]{};
    float mat_b[16][8]{};

    for (int lane = 0; lane < 32; ++lane) {
        const int g = lane >> 2;  // 0..7
        const int q = lane & 3;   // 0..3
        mat_a[g][2 * q + 0]     = bf16_to_f32(static_cast<uint16_t>(a0[lane] & 0xFFFFu));
        mat_a[g][2 * q + 1]     = bf16_to_f32(static_cast<uint16_t>(a0[lane] >> 16));
        mat_a[g + 8][2 * q + 0] = bf16_to_f32(static_cast<uint16_t>(a1[lane] & 0xFFFFu));
        mat_a[g + 8][2 * q + 1] = bf16_to_f32(static_cast<uint16_t>(a1[lane] >> 16));
        mat_a[g][2 * q + 8]     = bf16_to_f32(static_cast<uint16_t>(a2[lane] & 0xFFFFu));
        mat_a[g][2 * q + 9]     = bf16_to_f32(static_cast<uint16_t>(a2[lane] >> 16));
        mat_a[g + 8][2 * q + 8] = bf16_to_f32(static_cast<uint16_t>(a3[lane] & 0xFFFFu));
        mat_a[g + 8][2 * q + 9] = bf16_to_f32(static_cast<uint16_t>(a3[lane] >> 16));

        mat_b[2 * q + 0][g] = bf16_to_f32(static_cast<uint16_t>(b0[lane] & 0xFFFFu));
        mat_b[2 * q + 1][g] = bf16_to_f32(static_cast<uint16_t>(b0[lane] >> 16));
        mat_b[2 * q + 8][g] = bf16_to_f32(static_cast<uint16_t>(b1[lane] & 0xFFFFu));
        mat_b[2 * q + 9][g] = bf16_to_f32(static_cast<uint16_t>(b1[lane] >> 16));
    }

    for (int lane = 0; lane < 32; ++lane) {
        const int g = lane >> 2;
        const int q = lane & 3;
        const int c0 = 2 * q;
        const int c1 = c0 + 1;
        // Accumulate across the 4 `quad` column pairs (matching sequential K-order within `k=16`):
        for (int qq = 0; qq < 4; ++qq) {
            for (int kk_base : {2 * qq, 2 * qq + 8}) {
                for (int dk = 0; dk < 2; ++dk) {
                    const int k = kk_base + dk;
                    d0[lane] = fadd_fmul_rn(d0[lane], mat_a[g][k],     mat_b[k][c0]);
                    d1[lane] = fadd_fmul_rn(d1[lane], mat_a[g][k],     mat_b[k][c1]);
                    d2[lane] = fadd_fmul_rn(d2[lane], mat_a[g + 8][k], mat_b[k][c0]);
                    d3[lane] = fadd_fmul_rn(d3[lane], mat_a[g + 8][k], mat_b[k][c1]);
                }
            }
        }
    }
}

static void host_tc_gemm_m17_128(
    const uint16_t* x_bf16,
    const uint8_t* packed_dense,
    const int32_t* csr_row_ptr,
    const uint32_t* csr_col_val,
    const uint16_t* bias_bf16,
    uint16_t* out_bf16,
    float* out_f32_opt,
    int M,
    int N,
    int K,
    int nnz,
    uint32_t lut0,
    uint32_t lut1,
    uint32_t lut2,
    uint32_t lut3
) {
    const int grid_x = (N + kTcBN - 1) / kTcBN;
    const int grid_y = (M + kTcBM - 1) / kTcBM;
    const int nt_count = N / kBf12TileN;
    const int kc_count = K / kBf12ChunkK;

    for (int by = 0; by < grid_y; ++by) {
        const int m_base = by * kTcBM;
        for (int bx = 0; bx < grid_x; ++bx) {
            alignas(16) uint4 s_x[2][kTcBM][16]{};

            auto stage_x_host = [&](int stage, int chunk_k) {
                for (int tid = 0; tid < kTcThreads; ++tid) {
                    for (int v = 0; v < 8; ++v) {
                        const int idx = v * kTcThreads + tid;
                        const int r = idx >> 4;
                        const int c = idx & 15;
                        const int gm = m_base + r;
                        uint4 val{};
                        if (gm < M) {
                            std::memcpy(
                                &val,
                                x_bf16 + static_cast<size_t>(gm) * static_cast<size_t>(K) +
                                    chunk_k * kBf12ChunkK + c * 8,
                                sizeof(val)
                            );
                        }
                        s_x[stage][r][tc_swiz_u4(r, c)] = val;
                    }
                }
            };

            float acc[4][kTcMTiles][4][32]{};
            stage_x_host(0, 0);

            for (int chunk = 0; chunk < kc_count; ++chunk) {
                const int cur_stage = chunk & 1;
                if (chunk + 1 < kc_count) {
                    stage_x_host(cur_stage ^ 1, chunk + 1);
                }

                for (int warp = 0; warp < 4; ++warp) {
                    const int n_tile_raw = bx * 4 + warp;
                    if (n_tile_raw >= nt_count) continue;

                    const uint8_t* tile_base =
                        packed_dense +
                        (static_cast<size_t>(n_tile_raw) * static_cast<size_t>(kc_count) + chunk) *
                            kBf12ChunkBytes;

                    uint4 sm_lo0[32], sm_lo1[32], sm_hi0[32], sm_hi1[32], exp_lo[32], exp_hi[32];
                    for (int lane = 0; lane < 32; ++lane) {
                        const uint8_t* cbase = tile_base + static_cast<size_t>(lane) * 32u;
                        sm_lo0[lane] = ld_stream_u4(cbase + 0);
                        sm_lo1[lane] = ld_stream_u4(cbase + 16);
                        sm_hi0[lane] = ld_stream_u4(cbase + 1024 + 0);
                        sm_hi1[lane] = ld_stream_u4(cbase + 1024 + 16);
                        exp_lo[lane] = ld_stream_u4(cbase + 2048 + 0);
                        exp_hi[lane] = ld_stream_u4(cbase + 2048 + 16);
                    }

                    for (int j = 0; j < 4; ++j) {
                        uint32_t al0[32], al1[32], al2[32], al3[32];
                        uint32_t ah0[32], ah1[32], ah2[32], ah3[32];
                        for (int lane = 0; lane < 32; ++lane) {
                            const uint32_t sml_a = (j == 0) ? sm_lo0[lane].x :
                                                   (j == 1) ? sm_lo0[lane].z :
                                                   (j == 2) ? sm_lo1[lane].x : sm_lo1[lane].z;
                            const uint32_t sml_b = (j == 0) ? sm_lo0[lane].y :
                                                   (j == 1) ? sm_lo0[lane].w :
                                                   (j == 2) ? sm_lo1[lane].y : sm_lo1[lane].w;
                            const uint32_t smh_a = (j == 0) ? sm_hi0[lane].x :
                                                   (j == 1) ? sm_hi0[lane].z :
                                                   (j == 2) ? sm_hi1[lane].x : sm_hi1[lane].z;
                            const uint32_t smh_b = (j == 0) ? sm_hi0[lane].y :
                                                   (j == 1) ? sm_hi0[lane].w :
                                                   (j == 2) ? sm_hi1[lane].y : sm_hi1[lane].w;
                            const uint32_t el = (j == 0) ? exp_lo[lane].x :
                                                (j == 1) ? exp_lo[lane].y :
                                                (j == 2) ? exp_lo[lane].z : exp_lo[lane].w;
                            const uint32_t eh = (j == 0) ? exp_hi[lane].x :
                                                (j == 1) ? exp_hi[lane].y :
                                                (j == 2) ? exp_hi[lane].z : exp_hi[lane].w;

                            decode_bf12x4_lut(sml_a, el & 0xFFFFu, lut0, lut1, lut2, lut3, al0[lane], al1[lane]);
                            decode_bf12x4_lut(sml_b, el >> 16,     lut0, lut1, lut2, lut3, al2[lane], al3[lane]);
                            decode_bf12x4_lut(smh_a, eh & 0xFFFFu, lut0, lut1, lut2, lut3, ah0[lane], ah1[lane]);
                            decode_bf12x4_lut(smh_b, eh >> 16,     lut0, lut1, lut2, lut3, ah2[lane], ah3[lane]);
                        }

                        for (int mt = 0; mt < kTcMTiles; ++mt) {
                            uint32_t bx0[32], by0[32], bz0[32], bw0[32];
                            for (int lane = 0; lane < 32; ++lane) {
                                const int group = lane >> 2;
                                const int quad = lane & 3;
                                const int r_m = mt * 8 + group;
                                const uint4 b = s_x[cur_stage][r_m][tc_swiz_u4(r_m, quad * 4 + j)];
                                bx0[lane] = b.x;
                                by0[lane] = b.y;
                                bz0[lane] = b.z;
                                bw0[lane] = b.w;
                            }
                            host_warp_mma_m16n8k16_bf16_f32(
                                acc[warp][mt][0], acc[warp][mt][1], acc[warp][mt][2], acc[warp][mt][3],
                                al0, ah0, al1, ah1, bx0, by0
                            );
                            host_warp_mma_m16n8k16_bf16_f32(
                                acc[warp][mt][0], acc[warp][mt][1], acc[warp][mt][2], acc[warp][mt][3],
                                al2, ah2, al3, ah3, bz0, bw0
                            );
                        }
                    }
                }
            }

            // CSR outliers & epilogue per warp:
            for (int warp = 0; warp < 4; ++warp) {
                const int n_tile_raw = bx * 4 + warp;
                if (n_tile_raw >= nt_count) continue;
                const int first = n_tile_raw * kBf12TileN;

                for (int lane = 0; lane < 32; ++lane) {
                    const int group = lane >> 2;
                    const int quad = lane & 3;
                    const int f_lo = first + group;
                    const int f_hi = first + 8 + group;

                    if (nnz > 0 && (m_base + quad * 2) < M) {
                        const int s_lo = std::max(0, std::min(csr_row_ptr[f_lo], nnz));
                        const int e_lo = std::max(s_lo, std::min(csr_row_ptr[f_lo + 1], nnz));
                        for (int idx = s_lo; idx < e_lo; ++idx) {
                            const uint32_t entry = ld_stream_u32(csr_col_val + idx);
                            const int col = static_cast<int>(entry & 0xFFFFu);
                            if (col < K) {
                                const float val = u32_to_f32(entry & 0xFFFF0000u);
                                for (int mt = 0; mt < kTcMTiles; ++mt) {
                                    const int r0 = m_base + mt * 8 + quad * 2;
                                    const int r1 = r0 + 1;
                                    if (r0 < M) {
                                        const float x0 = bf16_to_f32(
                                            x_bf16[static_cast<size_t>(r0) * static_cast<size_t>(K) + col]
                                        );
                                        acc[warp][mt][0][lane] = fadd_fmul_rn(acc[warp][mt][0][lane], val, x0);
                                    }
                                    if (r1 < M) {
                                        const float x1 = bf16_to_f32(
                                            x_bf16[static_cast<size_t>(r1) * static_cast<size_t>(K) + col]
                                        );
                                        acc[warp][mt][1][lane] = fadd_fmul_rn(acc[warp][mt][1][lane], val, x1);
                                    }
                                }
                            }
                        }

                        const int s_hi = std::max(0, std::min(csr_row_ptr[f_hi], nnz));
                        const int e_hi = std::max(s_hi, std::min(csr_row_ptr[f_hi + 1], nnz));
                        for (int idx2 = s_hi; idx2 < e_hi; ++idx2) {
                            const uint32_t entry = ld_stream_u32(csr_col_val + idx2);
                            const int col = static_cast<int>(entry & 0xFFFFu);
                            if (col < K) {
                                const float val = u32_to_f32(entry & 0xFFFF0000u);
                                for (int mt = 0; mt < kTcMTiles; ++mt) {
                                    const int r0 = m_base + mt * 8 + quad * 2;
                                    const int r1 = r0 + 1;
                                    if (r0 < M) {
                                        const float x0 = bf16_to_f32(
                                            x_bf16[static_cast<size_t>(r0) * static_cast<size_t>(K) + col]
                                        );
                                        acc[warp][mt][2][lane] = fadd_fmul_rn(acc[warp][mt][2][lane], val, x0);
                                    }
                                    if (r1 < M) {
                                        const float x1 = bf16_to_f32(
                                            x_bf16[static_cast<size_t>(r1) * static_cast<size_t>(K) + col]
                                        );
                                        acc[warp][mt][3][lane] = fadd_fmul_rn(acc[warp][mt][3][lane], val, x1);
                                    }
                                }
                            }
                        }
                    }

                    const float bias_lo = (bias_bf16 != nullptr) ? bf16_to_f32(bias_bf16[f_lo]) : 0.0f;
                    const float bias_hi = (bias_bf16 != nullptr) ? bf16_to_f32(bias_bf16[f_hi]) : 0.0f;
                    for (int mt = 0; mt < kTcMTiles; ++mt) {
                        const int r0 = m_base + mt * 8 + quad * 2;
                        const int r1 = r0 + 1;
                        if (r0 < M) {
                            const size_t row_off0 = static_cast<size_t>(r0) * static_cast<size_t>(N);
                            if (out_f32_opt != nullptr) {
                                out_f32_opt[row_off0 + f_lo] = (bias_bf16 != nullptr)
                                    ? (acc[warp][mt][0][lane] + bias_lo)
                                    : acc[warp][mt][0][lane];
                                out_f32_opt[row_off0 + f_hi] = (bias_bf16 != nullptr)
                                    ? (acc[warp][mt][2][lane] + bias_hi)
                                    : acc[warp][mt][2][lane];
                            }
                            if (out_bf16 != nullptr) {
                                uint16_t y_lo = f32_to_bf16_rn(acc[warp][mt][0][lane]);
                                uint16_t y_hi = f32_to_bf16_rn(acc[warp][mt][2][lane]);
                                if (bias_bf16 != nullptr) {
                                    y_lo = f32_to_bf16_rn(bf16_to_f32(y_lo) + bias_lo);
                                    y_hi = f32_to_bf16_rn(bf16_to_f32(y_hi) + bias_hi);
                                }
                                out_bf16[row_off0 + f_lo] = y_lo;
                                out_bf16[row_off0 + f_hi] = y_hi;
                            }
                        }
                        if (r1 < M) {
                            const size_t row_off1 = static_cast<size_t>(r1) * static_cast<size_t>(N);
                            if (out_f32_opt != nullptr) {
                                out_f32_opt[row_off1 + f_lo] = (bias_bf16 != nullptr)
                                    ? (acc[warp][mt][1][lane] + bias_lo)
                                    : acc[warp][mt][1][lane];
                                out_f32_opt[row_off1 + f_hi] = (bias_bf16 != nullptr)
                                    ? (acc[warp][mt][3][lane] + bias_hi)
                                    : acc[warp][mt][3][lane];
                            }
                            if (out_bf16 != nullptr) {
                                uint16_t y_lo = f32_to_bf16_rn(acc[warp][mt][1][lane]);
                                uint16_t y_hi = f32_to_bf16_rn(acc[warp][mt][3][lane]);
                                if (bias_bf16 != nullptr) {
                                    y_lo = f32_to_bf16_rn(bf16_to_f32(y_lo) + bias_lo);
                                    y_hi = f32_to_bf16_rn(bf16_to_f32(y_hi) + bias_hi);
                                }
                                out_bf16[row_off1 + f_lo] = y_lo;
                                out_bf16[row_off1 + f_hi] = y_hi;
                            }
                        }
                    }
                }
            }
        }
    }
}

static float* g_host_f32_tap = nullptr;
static int64_t g_host_last_gemv_exp_sector_bytes = 0;
static int64_t g_host_last_gemv_weight_sector_bytes = 0;
static int64_t g_host_last_gemv_sx_u2_loads = 0;
static int64_t g_host_last_gemv_cta_count = 0;

template <int M_CAP>
static void host_gemv_finalize_v4_row(
    float (&acc_lanes)[32][M_CAP],
    const uint16_t* x_full_bf16,
    int full_k,
    int slice_col_offset,
    const uint16_t* rms_weight_bf16,
    const float (&s_inv_rms)[M_CAP],
    const int32_t* csr_row_ptr,
    const uint32_t* csr_col_val,
    const uint16_t* bias_bf16,
    const uint16_t* residual_add_bf16,
    uint16_t* out_bf16,
    float* out_f32_opt,
    int row,
    int M,
    int N,
    int K,
    int nnz,
    int stream_l2_evict
) {
    if (nnz > 0) {
        const int s_ptr = std::max(0, std::min(csr_row_ptr[row], nnz));
        const int e_ptr = std::max(s_ptr, std::min(csr_row_ptr[row + 1], nnz));
        for (int lane = 0; lane < 32; ++lane) {
            for (int idx = s_ptr + lane; idx < e_ptr; idx += 32) {
                const uint32_t entry = ld_bf12_u32(csr_col_val + idx, stream_l2_evict);
                const int col = static_cast<int>(entry & 0xFFFFu);
                if (col < K) {
                    const float val = u32_to_f32(entry & 0xFFFF0000u);
                    const size_t full_col = static_cast<size_t>(slice_col_offset + col);
                    const float wf = (rms_weight_bf16 != nullptr)
                        ? bf16_to_f32(rms_weight_bf16[full_col])
                        : 1.0f;
                    for (int m = 0; m < M_CAP; ++m) {
                        if (m < M) {
                            uint16_t x_u16 = x_full_bf16[
                                static_cast<size_t>(m) * static_cast<size_t>(full_k) + full_col
                            ];
                            if (rms_weight_bf16 != nullptr) {
                                x_u16 = f32_to_bf16_rn(
                                    fmul_rn_f32(fmul_rn_f32(bf16_to_f32(x_u16), s_inv_rms[m]), wf)
                                );
                            }
                            acc_lanes[lane][m] = fma_rn_f32(val, bf16_to_f32(x_u16), acc_lanes[lane][m]);
                        }
                    }
                }
            }
        }
    }

    float* eff_out_f32 = (out_f32_opt != nullptr) ? out_f32_opt : g_host_f32_tap;
    const float bias_f = (bias_bf16 != nullptr) ? bf16_to_f32(bias_bf16[row]) : 0.0f;
    for (int m = 0; m < M_CAP; ++m) {
        float lanes[32];
        for (int lane = 0; lane < 32; ++lane) {
            lanes[lane] = acc_lanes[lane][m];
        }
        for (int off = 16; off >= 1; off >>= 1) {
            for (int lane = 0; lane < off; ++lane) {
                lanes[lane] = fadd_rn_f32(lanes[lane], lanes[lane + off]);
            }
        }
        if (m < M) {
            const float sum_m = lanes[0];
            const size_t out_idx = static_cast<size_t>(m) * static_cast<size_t>(N) + row;
            uint16_t y = f32_to_bf16_rn(sum_m);
            float f_out = sum_m;
            if (bias_bf16 != nullptr) {
                f_out = fadd_rn_f32(sum_m, bias_f);
                y = f32_to_bf16_rn(fadd_rn_f32(bf16_to_f32(y), bias_f));
            }
            if (residual_add_bf16 != nullptr) {
                const float res_f = bf16_to_f32(residual_add_bf16[out_idx]);
                f_out = fadd_rn_f32(res_f, bf16_to_f32(y));
                y = f32_to_bf16_rn(f_out);
            }
            if (eff_out_f32 != nullptr) {
                eff_out_f32[out_idx] = f_out;
            }
            if (out_bf16 != nullptr) {
                out_bf16[out_idx] = y;
            }
        }
    }
}

template <int M_CAP, bool FORCE_8ROW = false>
static void host_gemv_m1_16_v4_impl(
    const uint16_t* x_full_bf16,
    int full_k,
    int slice_col_offset,
    const uint16_t* rms_weight_bf16,
    float rms_eps,
    const uint8_t* packed_dense,
    const int32_t* csr_row_ptr,
    const uint32_t* csr_col_val,
    const uint16_t* bias_bf16,
    const uint16_t* residual_add_bf16,
    uint16_t* out_bf16,
    float* out_f32_opt,
    int M,
    int N,
    int K,
    int nnz,
    uint32_t lut0,
    uint32_t lut1,
    uint32_t lut2,
    uint32_t lut3,
    int l2_prefetched_bytes
) {
    const int kc_count = K / kBf12ChunkK;
    g_host_last_gemv_exp_sector_bytes = 0;
    g_host_last_gemv_weight_sector_bytes = 0;
    g_host_last_gemv_sx_u2_loads = 0;
    g_host_last_gemv_cta_count = 0;

    float s_inv_rms[M_CAP]{};
    if (rms_weight_bf16 != nullptr) {
        for (int m = 0; m < M_CAP; ++m) {
            if (m < M) {
                const uint16_t* row_src =
                    x_full_bf16 + static_cast<size_t>(m) * static_cast<size_t>(full_k);
                float lane_sq[32]{};
                for (int c_base = 0; c_base < full_k; c_base += kBf12ChunkK) {
                    for (int lane = 0; lane < 32; ++lane) {
                        const int c0 = c_base + lane * 4;
                        for (int d = 0; d < 4 && (c0 + d) < full_k; ++d) {
                            const float xf = bf16_to_f32(row_src[c0 + d]);
                            lane_sq[lane] = fadd_rn_f32(lane_sq[lane], fmul_rn_f32(xf, xf));
                        }
                    }
                }
                for (int off = 16; off >= 1; off >>= 1) {
                    for (int lane = 0; lane < off; ++lane) {
                        lane_sq[lane] = fadd_rn_f32(lane_sq[lane], lane_sq[lane + off]);
                    }
                }
                const float var = fdiv_rn_f32(lane_sq[0], static_cast<float>(full_k));
                s_inv_rms[m] = fdiv_rn_f32(1.0f, fsqrt_rn_f32(fadd_rn_f32(var, rms_eps)));
            }
        }
    }

    auto stage_host_sx = [&](uint2 (&s_x)[M_CAP][kGemvStageChunks * 32], int kc_base, int stage_chunks) {
        const int elems_valid = stage_chunks * kBf12ChunkK;
        const int u2_valid = stage_chunks * 32;
        for (int m = 0; m < M_CAP; ++m) {
            uint16_t* sx_row = reinterpret_cast<uint16_t*>(&s_x[m][0]);
            if (m < M) {
                const size_t base_col = static_cast<size_t>(slice_col_offset + kc_base * kBf12ChunkK);
                const uint16_t* row_src =
                    x_full_bf16 + static_cast<size_t>(m) * static_cast<size_t>(full_k) + base_col;
                if (rms_weight_bf16 != nullptr) {
                    const float inv_m = s_inv_rms[m];
                    for (int c = 0; c < elems_valid; ++c) {
                        const float xf = bf16_to_f32(row_src[c]);
                        const float wf = bf16_to_f32(rms_weight_bf16[base_col + static_cast<size_t>(c)]);
                        sx_row[c] = f32_to_bf16_rn(fmul_rn_f32(fmul_rn_f32(xf, inv_m), wf));
                    }
                } else {
                    std::memcpy(sx_row, row_src, static_cast<size_t>(elems_valid) * sizeof(uint16_t));
                }
            } else {
                std::memset(&s_x[m][0], 0, static_cast<size_t>(u2_valid) * sizeof(uint2));
            }
        }
    };

    if constexpr (M_CAP <= 8 && !FORCE_8ROW) {
        // Exact host CTA/warp mirror of 16-row/CTA `bf12_gemv_m1_16[_fused]_kernel<M_CAP>` (`M_CAP <= 8`):
        const int grid_x = (N + kBf12TileN - 1) / kBf12TileN;
        g_host_last_gemv_cta_count = grid_x;

        for (int nt_idx = 0; nt_idx < grid_x; ++nt_idx) {
            const int stream_l2_evict = resolve_cta_l2_evict(nt_idx, kc_count, l2_prefetched_bytes);
            alignas(16) uint2 s_x[M_CAP][kGemvStageChunks * 32]{};
            float acc_lo[kGemvRowsPerCta][32][M_CAP]{};
            float acc_hi[kGemvRowsPerCta][32][M_CAP]{};

            for (int kc_base = 0; kc_base < kc_count; kc_base += kGemvStageChunks) {
                const int stage_chunks = std::min(kGemvStageChunks, kc_count - kc_base);
                stage_host_sx(s_x, kc_base, stage_chunks);

                const uint8_t* tile0 =
                    packed_dense +
                    static_cast<size_t>(nt_idx) * static_cast<size_t>(kc_count) * kBf12ChunkBytes;

                for (int r8 = 0; r8 < kGemvRowsPerCta; ++r8) {
                    const int row_lo = nt_idx * kBf12TileN + r8;
                    const int row_hi = row_lo + kGemvRowsPerCta;
                    if (row_lo >= N) continue;
                    const bool hi_valid = (row_hi < N);

                    for (int sc = 0; sc < stage_chunks; ++sc) {
                        const int kc = kc_base + sc;
                        const uint8_t* tile_base =
                            tile0 + static_cast<size_t>(kc) * kBf12ChunkBytes;

                        uint32_t raw_e[32];
                        uint32_t sm4_lo[32];
                        uint32_t sm4_hi[32];
                        for (int lane = 0; lane < 32; ++lane) {
                            sm4_lo[lane] = ld_bf12_u32(
                                tile_base + r8 * 128 + lane * 4,
                                stream_l2_evict
                            );
                            sm4_hi[lane] = hi_valid
                                ? ld_bf12_u32(
                                      tile_base + 1024 + r8 * 128 + lane * 4,
                                      stream_l2_evict
                                  )
                                : 0u;
                            raw_e[lane] = ld_bf12_u32(
                                tile_base + 2048 + r8 * 128 + lane * 4,
                                stream_l2_evict
                            );
                        }
                        g_host_last_gemv_exp_sector_bytes += 128;
                        g_host_last_gemv_weight_sector_bytes += (128 + (hi_valid ? 128 : 0) + 128);

                        for (int lane = 0; lane < 32; ++lane) {
                            const int src_lo = ((lane >> 3) << 3) | ((lane >> 1) & 3);
                            const int src_hi = src_lo | 4;
                            const uint32_t exp_shift = static_cast<uint32_t>((lane & 1) * 16);
                            const uint32_t nib4_lo = (raw_e[src_lo] >> exp_shift) & 0xFFFFu;
                            const uint32_t nib4_hi = (raw_e[src_hi] >> exp_shift) & 0xFFFFu;

                            uint32_t wl01 = 0u, wl23 = 0u;
                            uint32_t wh01 = 0u, wh23 = 0u;
                            decode_bf12x4_lut(sm4_lo[lane], nib4_lo, lut0, lut1, lut2, lut3, wl01, wl23);
                            decode_bf12x4_lut(sm4_hi[lane], nib4_hi, lut0, lut1, lut2, lut3, wh01, wh23);

                            const float wfl0 = bf16_to_f32(static_cast<uint16_t>(wl01 & 0xFFFFu));
                            const float wfl1 = bf16_to_f32(static_cast<uint16_t>(wl01 >> 16));
                            const float wfl2 = bf16_to_f32(static_cast<uint16_t>(wl23 & 0xFFFFu));
                            const float wfl3 = bf16_to_f32(static_cast<uint16_t>(wl23 >> 16));

                            const float wfh0 = bf16_to_f32(static_cast<uint16_t>(wh01 & 0xFFFFu));
                            const float wfh1 = bf16_to_f32(static_cast<uint16_t>(wh01 >> 16));
                            const float wfh2 = bf16_to_f32(static_cast<uint16_t>(wh23 & 0xFFFFu));
                            const float wfh3 = bf16_to_f32(static_cast<uint16_t>(wh23 >> 16));

                            const int sx_col = sc * 32 + lane;
                            for (int m = 0; m < M_CAP; ++m) {
                                const uint2 x4 = s_x[m][sx_col];
                                ++g_host_last_gemv_sx_u2_loads;
                                const float xf0 = bf16_to_f32(static_cast<uint16_t>(x4.x & 0xFFFFu));
                                const float xf1 = bf16_to_f32(static_cast<uint16_t>(x4.x >> 16));
                                const float xf2 = bf16_to_f32(static_cast<uint16_t>(x4.y & 0xFFFFu));
                                const float xf3 = bf16_to_f32(static_cast<uint16_t>(x4.y >> 16));

                                float alo = acc_lo[r8][lane][m];
                                alo = fma_rn_f32(wfl0, xf0, alo);
                                alo = fma_rn_f32(wfl1, xf1, alo);
                                alo = fma_rn_f32(wfl2, xf2, alo);
                                alo = fma_rn_f32(wfl3, xf3, alo);
                                acc_lo[r8][lane][m] = alo;

                                float ahi = acc_hi[r8][lane][m];
                                ahi = fma_rn_f32(wfh0, xf0, ahi);
                                ahi = fma_rn_f32(wfh1, xf1, ahi);
                                ahi = fma_rn_f32(wfh2, xf2, ahi);
                                ahi = fma_rn_f32(wfh3, xf3, ahi);
                                acc_hi[r8][lane][m] = ahi;
                            }
                        }
                    }
                }
            }

            for (int r8 = 0; r8 < kGemvRowsPerCta; ++r8) {
                const int row_lo = nt_idx * kBf12TileN + r8;
                const int row_hi = row_lo + kGemvRowsPerCta;
                if (row_lo < N) {
                    host_gemv_finalize_v4_row<M_CAP>(
                        acc_lo[r8], x_full_bf16, full_k, slice_col_offset, rms_weight_bf16, s_inv_rms,
                        csr_row_ptr, csr_col_val, bias_bf16, residual_add_bf16,
                        out_bf16, out_f32_opt, row_lo, M, N, K, nnz, stream_l2_evict
                    );
                }
                if (row_hi < N) {
                    host_gemv_finalize_v4_row<M_CAP>(
                        acc_hi[r8], x_full_bf16, full_k, slice_col_offset, rms_weight_bf16, s_inv_rms,
                        csr_row_ptr, csr_col_val, bias_bf16, residual_add_bf16,
                        out_bf16, out_f32_opt, row_hi, M, N, K, nnz, stream_l2_evict
                    );
                }
            }
        }
    } else {
        // 8-row/CTA (`M_CAP == 16` or baseline reference comparison):
        const int grid_x = (N + kGemvRowsPerCta - 1) / kGemvRowsPerCta;
        g_host_last_gemv_cta_count = grid_x;

        for (int half_tile = 0; half_tile < grid_x; ++half_tile) {
            const int nt_idx = half_tile >> 1;
            const int half = half_tile & 1;
            const int stream_l2_evict = resolve_cta_l2_evict(nt_idx, kc_count, l2_prefetched_bytes);
            alignas(16) uint2 s_x[M_CAP][kGemvStageChunks * 32]{};
            float acc[kGemvRowsPerCta][32][M_CAP]{};

            for (int kc_base = 0; kc_base < kc_count; kc_base += kGemvStageChunks) {
                const int stage_chunks = std::min(kGemvStageChunks, kc_count - kc_base);
                stage_host_sx(s_x, kc_base, stage_chunks);

                const uint8_t* tile0 =
                    packed_dense +
                    static_cast<size_t>(nt_idx) * static_cast<size_t>(kc_count) * kBf12ChunkBytes;

                for (int r8 = 0; r8 < kGemvRowsPerCta; ++r8) {
                    const int row = nt_idx * kBf12TileN + half * kGemvRowsPerCta + r8;
                    if (row >= N) continue;

                    for (int sc = 0; sc < stage_chunks; ++sc) {
                        const int kc = kc_base + sc;
                        const uint8_t* tile_base =
                            tile0 + static_cast<size_t>(kc) * kBf12ChunkBytes;
                        g_host_last_gemv_exp_sector_bytes += 128;
                        g_host_last_gemv_weight_sector_bytes += (128 + 128);
                        for (int lane = 0; lane < 32; ++lane) {
                            const uint32_t sm4 = ld_bf12_u32(
                                tile_base + half * 1024 + r8 * 128 + lane * 4,
                                stream_l2_evict
                            );
                            const uint32_t exp_word = ld_bf12_u32(
                                tile_base + 2048 + r8 * 128 + (lane >> 3) * 32 +
                                    half * 16 + ((lane >> 1) & 3) * 4,
                                stream_l2_evict
                            );
                            const uint32_t nib4 =
                                (exp_word >> static_cast<uint32_t>((lane & 1) * 16)) & 0xFFFFu;

                            uint32_t w01 = 0u;
                            uint32_t w23 = 0u;
                            decode_bf12x4_lut(sm4, nib4, lut0, lut1, lut2, lut3, w01, w23);
                            const float wf0 = bf16_to_f32(static_cast<uint16_t>(w01 & 0xFFFFu));
                            const float wf1 = bf16_to_f32(static_cast<uint16_t>(w01 >> 16));
                            const float wf2 = bf16_to_f32(static_cast<uint16_t>(w23 & 0xFFFFu));
                            const float wf3 = bf16_to_f32(static_cast<uint16_t>(w23 >> 16));

                            const int sx_col = sc * 32 + lane;
                            for (int m = 0; m < M_CAP; ++m) {
                                const uint2 x4 = s_x[m][sx_col];
                                ++g_host_last_gemv_sx_u2_loads;
                                const float xf0 = bf16_to_f32(static_cast<uint16_t>(x4.x & 0xFFFFu));
                                const float xf1 = bf16_to_f32(static_cast<uint16_t>(x4.x >> 16));
                                const float xf2 = bf16_to_f32(static_cast<uint16_t>(x4.y & 0xFFFFu));
                                const float xf3 = bf16_to_f32(static_cast<uint16_t>(x4.y >> 16));
                                float a = acc[r8][lane][m];
                                a = fma_rn_f32(wf0, xf0, a);
                                a = fma_rn_f32(wf1, xf1, a);
                                a = fma_rn_f32(wf2, xf2, a);
                                a = fma_rn_f32(wf3, xf3, a);
                                acc[r8][lane][m] = a;
                            }
                        }
                    }
                }
            }

            for (int r8 = 0; r8 < kGemvRowsPerCta; ++r8) {
                const int row = nt_idx * kBf12TileN + half * kGemvRowsPerCta + r8;
                if (row < N) {
                    host_gemv_finalize_v4_row<M_CAP>(
                        acc[r8], x_full_bf16, full_k, slice_col_offset, rms_weight_bf16, s_inv_rms,
                        csr_row_ptr, csr_col_val, bias_bf16, residual_add_bf16,
                        out_bf16, out_f32_opt, row, M, N, K, nnz, stream_l2_evict
                    );
                }
            }
        }
    }
}

static void host_gemv_m1_16_v4(
    const uint16_t* x_full_bf16,
    int full_k,
    int slice_col_offset,
    const uint16_t* rms_weight_bf16,
    float rms_eps,
    const uint8_t* packed_dense,
    const int32_t* csr_row_ptr,
    const uint32_t* csr_col_val,
    const uint16_t* bias_bf16,
    const uint16_t* residual_add_bf16,
    uint16_t* out_bf16,
    float* out_f32_opt,
    int M,
    int N,
    int K,
    int nnz,
    uint32_t lut0,
    uint32_t lut1,
    uint32_t lut2,
    uint32_t lut3,
    int l2_prefetched_bytes
) {
    if (M == 1) {
        host_gemv_m1_16_v4_impl<1>(
            x_full_bf16, full_k, slice_col_offset, rms_weight_bf16, rms_eps,
            packed_dense, csr_row_ptr, csr_col_val, bias_bf16, residual_add_bf16,
            out_bf16, out_f32_opt, M, N, K, nnz, lut0, lut1, lut2, lut3, l2_prefetched_bytes
        );
    } else if (M == 2) {
        host_gemv_m1_16_v4_impl<2>(
            x_full_bf16, full_k, slice_col_offset, rms_weight_bf16, rms_eps,
            packed_dense, csr_row_ptr, csr_col_val, bias_bf16, residual_add_bf16,
            out_bf16, out_f32_opt, M, N, K, nnz, lut0, lut1, lut2, lut3, l2_prefetched_bytes
        );
    } else if (M == 3) {
        host_gemv_m1_16_v4_impl<3>(
            x_full_bf16, full_k, slice_col_offset, rms_weight_bf16, rms_eps,
            packed_dense, csr_row_ptr, csr_col_val, bias_bf16, residual_add_bf16,
            out_bf16, out_f32_opt, M, N, K, nnz, lut0, lut1, lut2, lut3, l2_prefetched_bytes
        );
    } else if (M == 4) {
        host_gemv_m1_16_v4_impl<4>(
            x_full_bf16, full_k, slice_col_offset, rms_weight_bf16, rms_eps,
            packed_dense, csr_row_ptr, csr_col_val, bias_bf16, residual_add_bf16,
            out_bf16, out_f32_opt, M, N, K, nnz, lut0, lut1, lut2, lut3, l2_prefetched_bytes
        );
    } else if (M <= 8) {
        host_gemv_m1_16_v4_impl<8>(
            x_full_bf16, full_k, slice_col_offset, rms_weight_bf16, rms_eps,
            packed_dense, csr_row_ptr, csr_col_val, bias_bf16, residual_add_bf16,
            out_bf16, out_f32_opt, M, N, K, nnz, lut0, lut1, lut2, lut3, l2_prefetched_bytes
        );
    } else {
        host_gemv_m1_16_v4_impl<16>(
            x_full_bf16, full_k, slice_col_offset, rms_weight_bf16, rms_eps,
            packed_dense, csr_row_ptr, csr_col_val, bias_bf16, residual_add_bf16,
            out_bf16, out_f32_opt, M, N, K, nnz, lut0, lut1, lut2, lut3, l2_prefetched_bytes
        );
    }
}

static uint32_t host_bf12_atomic_inc_mod_u32(uint32_t* addr, uint32_t limit) {
    const uint32_t prior = *addr;
    *addr = (prior >= limit) ? 0u : (prior + 1u);
    return prior;
}

static void host_bf12_tail_bf16_sim(
    const uint16_t* x_bf16,
    int M,
    int K,
    const Bf12TailBf16Args& tail
) {
    const int tail_ctas = (tail.tail_n_rows + kGemvRowsPerCta - 1) / kGemvRowsPerCta;
    const int64_t tail_stride = (tail.tail_out_stride > 0)
        ? tail.tail_out_stride
        : static_cast<int64_t>(tail.tail_n_rows);
    const int num_k_tiles = (K + 255) / 256;

    for (int t_cta = 0; t_cta < tail_ctas; ++t_cta) {
        bool cta_any_valid = false;
        for (int w = 0; w < kGemvRowsPerCta; ++w) {
            if (bf12_tail_is_row_valid(
                    t_cta * kGemvRowsPerCta + w,
                    tail.tail_n_rows,
                    tail.tail_valid_heads,
                    tail.tail_num_householder
                )) {
                cta_any_valid = true;
            }
        }
        for (int r8 = 0; r8 < kGemvRowsPerCta; ++r8) {
            const int row = t_cta * kGemvRowsPerCta + r8;
            if (row >= tail.tail_n_rows) continue;
            const bool row_valid = cta_any_valid && bf12_tail_is_row_valid(
                row, tail.tail_n_rows, tail.tail_valid_heads, tail.tail_num_householder
            );
            if (!row_valid) {
                for (int m = 0; m < M; ++m) {
                    tail.tail_out_f32[static_cast<int64_t>(m) * tail_stride + row] = 0.0f;
                }
                continue;
            }
            const uint16_t* w_row =
                tail.tail_w_bf16 + static_cast<size_t>(row) * static_cast<size_t>(K);
            for (int m = 0; m < M; ++m) {
                const uint16_t* x_row =
                    x_bf16 + static_cast<size_t>(m) * static_cast<size_t>(K);
                float lane_acc[32]{};
                for (int kt = 0; kt < num_k_tiles; ++kt) {
                    const int k_base = kt * 256;
                    for (int lane = 0; lane < 32; ++lane) {
                        const int col = k_base + lane * 8;
                        float a = lane_acc[lane];
                        for (int j = 0; j < 8; ++j) {
                            const float wf = (col + j < K) ? bf16_to_f32(w_row[col + j]) : 0.0f;
                            const float xf = (col + j < K) ? bf16_to_f32(x_row[col + j]) : 0.0f;
                            a = fadd_rn_f32(a, fmul_rn_f32(wf, xf));
                        }
                        lane_acc[lane] = a;
                    }
                }
                for (int off = 16; off >= 1; off >>= 1) {
                    for (int lane = 0; lane < off; ++lane) {
                        lane_acc[lane] = fadd_rn_f32(lane_acc[lane], lane_acc[lane + off]);
                    }
                }
                tail.tail_out_f32[static_cast<int64_t>(m) * tail_stride + row] = lane_acc[0];
            }
        }
    }
    g_host_last_gemv_cta_count += tail_ctas;
}

static void host_bf12_fp8_kv_epilogue_sim(
    const uint16_t* src_bf16,
    int M,
    int N,
    const Bf12Fp8KvWriteArgs& fp8_kv
) {
    const int kv_row_offset = (fp8_kv.kv_row_offset > 0) ? fp8_kv.kv_row_offset : (N - 512);
    if (kv_row_offset < 0 || kv_row_offset + 512 > N) return;
    const int rows_per_cta = (M <= 8) ? kBf12TileN : kGemvRowsPerCta;
    const int group_ctas = kBf12Fp8MqaGroupCols / rows_per_cta;
    const int64_t max_slots = (fp8_kv.max_blocks > 0 && fp8_kv.block_size > 0)
        ? (static_cast<int64_t>(fp8_kv.max_blocks) * static_cast<int64_t>(fp8_kv.block_size))
        : -1ll;

    for (int g = 0; g < 4; ++g) {
        bool last_cta_fired = false;
        for (int c = 0; c < group_ctas; ++c) {
            const uint32_t prior = host_bf12_atomic_inc_mod_u32(
                &fp8_kv.group_counters[g],
                static_cast<uint32_t>(group_ctas - 1)
            );
            if (prior == static_cast<uint32_t>(group_ctas - 1)) {
                last_cta_fired = true;
            }
        }
        if (!last_cta_fired) continue;

        const int group_col_base = kv_row_offset + g * kBf12Fp8MqaGroupCols;
        for (int m = 0; m < M; ++m) {
            int64_t slot = -1ll;
            if (fp8_kv.slot_is_i64 != 0) {
                slot = static_cast<const int64_t*>(fp8_kv.slot_mapping)[m];
            } else {
                slot = static_cast<int64_t>(static_cast<const int32_t*>(fp8_kv.slot_mapping)[m]);
            }
            if (slot < 0ll || (max_slots > 0ll && slot >= max_slots)) continue;

            const uint16_t* row_src =
                src_bf16 + static_cast<size_t>(m) * static_cast<size_t>(N) + group_col_base;
            float vals[kBf12Fp8MqaGroupCols];
            float warp_max = 0.0f;
            for (int c = 0; c < kBf12Fp8MqaGroupCols; ++c) {
                vals[c] = bf16_to_f32(row_src[c]);
                const float av = std::fabs(vals[c]);
                if (av > warp_max) warp_max = av;
            }
            const float amax = (warp_max >= fp8_kv.amax_floor) ? warp_max : fp8_kv.amax_floor;
            const uint32_t s_bits =
                (f32_to_u32(fdiv_rn_f32(amax, kBf12Fp8E4M3Max)) + 0x007FFFFFu) & 0x7F800000u;
            const float scale = u32_to_f32(s_bits);
            const float quant_scale = (scale == 0.0f) ? 0.0f : fdiv_rn_f32(1.0f, scale);

            const int64_t blk_idx = slot / static_cast<int64_t>(fp8_kv.block_size);
            const int64_t blk_off = slot % static_cast<int64_t>(fp8_kv.block_size);
            uint8_t* row_dst =
                fp8_kv.kv_cache
                + blk_idx * fp8_kv.block_stride_bytes
                + blk_off * static_cast<int64_t>(kBf12Fp8MqaRowBytes);
            for (int c = 0; c < kBf12Fp8MqaGroupCols; ++c) {
                const float clamped = bf12_clamp_fp8_e4m3_range(fmul_rn_f32(vals[c], quant_scale));
                row_dst[g * kBf12Fp8MqaGroupCols + c] = bf12_f32_to_fp8_e4m3fn_rn_sat(clamped);
            }
            std::memcpy(row_dst + 512 + g * 4, &s_bits, sizeof(uint32_t));
        }
    }
}

static void host_bf12_roce_stage_doorbell_sim(
    const uint16_t* gemv_bf16,
    int M,
    int N,
    int base_grid_x,
    const Bf12RoceDoorbellArgs& roce
) {
    uint32_t* u_counters = reinterpret_cast<uint32_t*>(roce.counters);
    uint8_t* region = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(roce.region_base));
    const uint32_t seq = u_counters[0] + 1u;
    const int64_t slot = static_cast<int64_t>(seq & 1u);
    uint8_t* send_slot_base = region + roce.send_off + slot * roce.slot_bytes;
    uint8_t* ctrl = region + roce.ctrl_off;

    const int cols_per_cta = (M <= 8) ? kBf12TileN : kGemvRowsPerCta;
    const uint32_t nbytes = static_cast<uint32_t>(M) * static_cast<uint32_t>(N) * 2u;

    for (int cta = 0; cta < base_grid_x; ++cta) {
        const int col_base = cta * cols_per_cta;
        for (int m = 0; m < M; ++m) {
            const size_t elem_off = static_cast<size_t>(m) * static_cast<size_t>(N) + col_base;
            std::memcpy(
                send_slot_base + elem_off * 2u,
                gemv_bf16 + elem_off,
                static_cast<size_t>(cols_per_cta) * sizeof(uint16_t)
            );
        }
        bool ring_now = true;
        if (base_grid_x > 1) {
            const uint32_t prior = host_bf12_atomic_inc_mod_u32(
                &u_counters[roce.stage_idx],
                static_cast<uint32_t>(base_grid_x - 1)
            );
            ring_now = (prior + 1u == static_cast<uint32_t>(base_grid_x));
        }
        if (ring_now) {
            uint32_t raw = nbytes;
            if (
                roce.single_lane_max_bytes > 0
                && (raw & ~(kBf12RoceModeExchange | kBf12RoceModeSingleLane))
                    <= static_cast<uint32_t>(roce.single_lane_max_bytes)
            ) {
                raw |= kBf12RoceModeSingleLane;
            }
            std::memcpy(ctrl + 4, &raw, sizeof(uint32_t));
            std::memcpy(ctrl + 16 + slot * 4, &raw, sizeof(uint32_t));
            std::memcpy(ctrl, &seq, sizeof(uint32_t));
            u_counters[roce.rung_idx] = seq;
        }
    }
}

static int64_t g_host_last_tc_tma_g2s_calls = 0;
static int64_t g_host_last_tc_tma_g2s_bytes = 0;
static int64_t g_host_last_tc_tma_evict_first_bytes = 0;
static int64_t g_host_last_tc_mbar_waits = 0;
static int64_t g_host_last_tc_roce_ctas = 0;

static void host_compute_row_inv_rms_32lane(
    const uint16_t* row_src,
    int full_k,
    float rms_eps,
    float& out_inv_rms
) {
    float lane_sq[32]{};
    for (int c_base = 0; c_base < full_k; c_base += kBf12ChunkK) {
        for (int lane = 0; lane < 32; ++lane) {
            const int c0 = c_base + lane * 4;
            for (int d = 0; d < 4 && (c0 + d) < full_k; ++d) {
                const float xf = bf16_to_f32(row_src[c0 + d]);
                lane_sq[lane] = fadd_rn_f32(lane_sq[lane], fmul_rn_f32(xf, xf));
            }
        }
    }
    for (int off = 16; off >= 1; off >>= 1) {
        for (int lane = 0; lane < off; ++lane) {
            lane_sq[lane] = fadd_rn_f32(lane_sq[lane], lane_sq[lane + off]);
        }
    }
    const float var = fdiv_rn_f32(lane_sq[0], static_cast<float>(full_k));
    out_inv_rms = fdiv_rn_f32(1.0f, fsqrt_rn_f32(fadd_rn_f32(var, rms_eps)));
}

static uint32_t host_scale_bf16x2_rmsnorm(uint32_t x_pair, uint32_t w_pair, float inv_rms) {
    const float x0 = bf16_to_f32(static_cast<uint16_t>(x_pair & 0xFFFFu));
    const float x1 = bf16_to_f32(static_cast<uint16_t>(x_pair >> 16));
    const float w0 = bf16_to_f32(static_cast<uint16_t>(w_pair & 0xFFFFu));
    const float w1 = bf16_to_f32(static_cast<uint16_t>(w_pair >> 16));
    const uint16_t y0 = f32_to_bf16_rn(fmul_rn_f32(fmul_rn_f32(x0, inv_rms), w0));
    const uint16_t y1 = f32_to_bf16_rn(fmul_rn_f32(fmul_rn_f32(x1, inv_rms), w1));
    return static_cast<uint32_t>(y0) | (static_cast<uint32_t>(y1) << 16);
}

static void host_roce_cta_arrive_and_maybe_ring(
    const Bf12RoceDoorbellArgs& roce,
    uint32_t roce_seq,
    uint32_t roce_grid_ctas,
    int M,
    int N
) {
    ++g_host_last_tc_roce_ctas;
    uint32_t* u_counters = reinterpret_cast<uint32_t*>(roce.counters);
    uint8_t* region = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(roce.region_base));
    uint8_t* ctrl = region + roce.ctrl_off;
    const int64_t slot = static_cast<int64_t>(roce_seq & 1u);
    bool ring_now = true;
    if (roce_grid_ctas > 1u) {
        const uint32_t prior = host_bf12_atomic_inc_mod_u32(
            &u_counters[roce.stage_idx],
            roce_grid_ctas - 1u
        );
        ring_now = (prior + 1u == roce_grid_ctas);
    }
    if (ring_now) {
        uint32_t raw = static_cast<uint32_t>(M) * static_cast<uint32_t>(N) * 2u;
        if (
            roce.single_lane_max_bytes > 0
            && (raw & ~(kBf12RoceModeExchange | kBf12RoceModeSingleLane))
                <= static_cast<uint32_t>(roce.single_lane_max_bytes)
        ) {
            raw |= kBf12RoceModeSingleLane;
        }
        std::memcpy(ctrl + 4, &raw, sizeof(uint32_t));
        std::memcpy(ctrl + 16 + slot * 4, &raw, sizeof(uint32_t));
        std::memcpy(ctrl, &roce_seq, sizeof(uint32_t));
        u_counters[roce.rung_idx] = roce_seq;
    }
}

static void host_tc_gemm_m17_128_tma(
    const uint16_t* x_full_bf16,
    int full_k,
    int slice_col_offset,
    const uint16_t* rms_weight_bf16,
    float rms_eps,
    const uint8_t* packed_dense,
    const int32_t* csr_row_ptr,
    const uint32_t* csr_col_val,
    const uint16_t* bias_bf16,
    const uint16_t* residual_add_bf16,
    uint16_t* out_bf16,
    float* out_f32_opt,
    int M,
    int N,
    int K,
    int nnz,
    uint32_t lut0,
    uint32_t lut1,
    uint32_t lut2,
    uint32_t lut3,
    int l2_prefetched_bytes,
    float relu2_clamp_scale,
    const Bf12RoceDoorbellArgs* roce_args
) {
    g_host_last_tc_tma_g2s_calls = 0;
    g_host_last_tc_tma_g2s_bytes = 0;
    g_host_last_tc_tma_evict_first_bytes = 0;
    g_host_last_tc_mbar_waits = 0;
    g_host_last_tc_roce_ctas = 0;

    const int grid_x = (N + kTcTmaBN - 1) / kTcTmaBN;
    const int grid_y = (M + kTcBM - 1) / kTcBM;
    const int nt_count = N / kBf12TileN;
    const int kc_count = K / kBf12ChunkK;
    const bool has_roce = (roce_args != nullptr);
    const uint32_t roce_grid_ctas =
        static_cast<uint32_t>(grid_x) * static_cast<uint32_t>(grid_y);
    uint32_t roce_seq = 0u;
    uint8_t* send_slot_base = nullptr;
    if (has_roce) {
        uint32_t* u_counters = reinterpret_cast<uint32_t*>(roce_args->counters);
        roce_seq = u_counters[0] + 1u;
        uint8_t* region = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(roce_args->region_base));
        send_slot_base =
            region + roce_args->send_off + static_cast<int64_t>(roce_seq & 1u) * roce_args->slot_bytes;
    }
    const bool write_dram_bf16 = !has_roce || (roce_args->also_write_out_bf16 != 0);
    float* eff_out_f32 = (out_f32_opt != nullptr) ? out_f32_opt : g_host_f32_tap;

    for (int by = 0; by < grid_y; ++by) {
        const int m_base = by * kTcBM;
        const int valid_m = std::min(kTcBM, std::max(0, M - m_base));
        for (int bx = 0; bx < grid_x; ++bx) {
            alignas(16) Bf12TcTmaSmem sm{};
            const int n_col_base = bx * kTcTmaBN;
            const int valid_n = std::min(kTcTmaBN, std::max(0, N - n_col_base));
            const int n_tile_base = bx * kTcTmaWarpsN;
            const int n_valid_w = std::min(kTcTmaWarpsN, std::max(0, nt_count - n_tile_base));

            // Zero tail `s_x` rows `r in [valid_m, 64)`:
            for (int r = valid_m; r < kTcBM; ++r) {
                for (int c = 0; c < 18; ++c) {
                    sm.s_x[0][r][c] = uint4{0u, 0u, 0u, 0u};
                    sm.s_x[1][r][c] = uint4{0u, 0u, 0u, 0u};
                }
            }

            if (rms_weight_bf16 != nullptr) {
                for (int r = 0; r < valid_m; ++r) {
                    host_compute_row_inv_rms_32lane(
                        x_full_bf16 + static_cast<size_t>(m_base + r) * static_cast<size_t>(full_k),
                        full_k,
                        rms_eps,
                        sm.s_inv_rms[r]
                    );
                }
            }

            mbarrier_init_u64(&sm.mbar_full[0], 1u);
            mbarrier_init_u64(&sm.mbar_full[1], 1u);
            mbarrier_init_u64(&sm.mbar_empty[0], 1u);
            mbarrier_init_u64(&sm.mbar_empty[1], 1u);

            const uint32_t stage_tx_bytes =
                static_cast<uint32_t>(n_valid_w) * static_cast<uint32_t>(kBf12ChunkBytes) +
                static_cast<uint32_t>(valid_m) * 256u;

            auto producer_issue_chunk = [&](int chunk) {
                const int st = chunk & 1;
                if (chunk >= 2) {
                    const uint32_t empty_parity = static_cast<uint32_t>(((chunk - 2) >> 1) & 1);
                    mbarrier_wait_parity(&sm.mbar_empty[st], empty_parity);
                    ++g_host_last_tc_mbar_waits;
                }
                mbarrier_expect_tx_only(&sm.mbar_full[st], stage_tx_bytes);
                for (int w = 0; w < n_valid_w; ++w) {
                    const int nt_idx = n_tile_base + w;
                    const int l2_evict_policy =
                        resolve_cta_l2_evict(nt_idx, kc_count, l2_prefetched_bytes);
                    const uint8_t* gmem_w =
                        packed_dense +
                        (static_cast<size_t>(nt_idx) * static_cast<size_t>(kc_count) +
                         static_cast<size_t>(chunk)) * static_cast<size_t>(kBf12ChunkBytes);
                    if (l2_evict_policy != 0) {
                        cp_async_bulk_g2s_evict_first(
                            &sm.u.s_w[st][w][0], gmem_w, 3072u, &sm.mbar_full[st]
                        );
                        g_host_last_tc_tma_evict_first_bytes += 3072;
                    } else {
                        cp_async_bulk_g2s(
                            &sm.u.s_w[st][w][0], gmem_w, 3072u, &sm.mbar_full[st]
                        );
                    }
                    ++g_host_last_tc_tma_g2s_calls;
                    g_host_last_tc_tma_g2s_bytes += 3072;
                }
                const size_t x_chunk_col =
                    static_cast<size_t>(slice_col_offset + chunk * kBf12ChunkK);
                for (int r = 0; r < valid_m; ++r) {
                    for (int h = 0; h < 2; ++h) {
                        const uint16_t* gmem_x =
                            x_full_bf16 +
                            static_cast<size_t>(m_base + r) * static_cast<size_t>(full_k) +
                            x_chunk_col + static_cast<size_t>(h * 64);
                        cp_async_bulk_g2s(
                            &sm.s_x[st][r][h * 9], gmem_x, 128u, &sm.mbar_full[st]
                        );
                        ++g_host_last_tc_tma_g2s_calls;
                        g_host_last_tc_tma_g2s_bytes += 128;
                    }
                }
                tma_fence_acq_rel_cta();
                mbarrier_arrive_u64(&sm.mbar_full[st]);
            };

            // Prime 2-stage TMA lookahead (`chunk = 0` and `chunk = 1` simultaneously in flight):
            if (kc_count > 0) producer_issue_chunk(0);
            if (kc_count > 1) producer_issue_chunk(1);

            float acc[kTcTmaWarpsN][kTcMTiles][4][32]{};

            for (int chunk = 0; chunk < kc_count; ++chunk) {
                const int st = chunk & 1;
                const uint32_t full_parity = static_cast<uint32_t>((chunk >> 1) & 1);
                mbarrier_wait_parity(&sm.mbar_full[st], full_parity);
                ++g_host_last_tc_mbar_waits;

                if (rms_weight_bf16 != nullptr) {
                    for (int c16 = 0; c16 < 16; ++c16) {
                        const size_t full_col =
                            static_cast<size_t>(slice_col_offset + chunk * kBf12ChunkK + c16 * 8);
                        uint4 wv{};
                        std::memcpy(&wv, rms_weight_bf16 + full_col, sizeof(uint4));
                        const int sx_col = c16 + (c16 >> 3);
                        for (int r = 0; r < valid_m; ++r) {
                            const float inv_m = sm.s_inv_rms[r];
                            uint4 v = sm.s_x[st][r][sx_col];
                            v.x = host_scale_bf16x2_rmsnorm(v.x, wv.x, inv_m);
                            v.y = host_scale_bf16x2_rmsnorm(v.y, wv.y, inv_m);
                            v.z = host_scale_bf16x2_rmsnorm(v.z, wv.z, inv_m);
                            v.w = host_scale_bf16x2_rmsnorm(v.w, wv.w, inv_m);
                            sm.s_x[st][r][sx_col] = v;
                        }
                    }
                    math_warps_sync_256();
                }

                for (int warp = 0; warp < kTcTmaWarpsN; ++warp) {
                    const int n_tile_raw = n_tile_base + warp;
                    if (n_tile_raw >= nt_count) continue;

                    uint4 sm_lo0[32], sm_lo1[32], sm_hi0[32], sm_hi1[32], exp_lo[32], exp_hi[32];
                    for (int lane = 0; lane < 32; ++lane) {
                        const uint8_t* s_cbase = &sm.u.s_w[st][warp][lane * 32];
                        std::memcpy(&sm_lo0[lane], s_cbase + 0, sizeof(uint4));
                        std::memcpy(&sm_lo1[lane], s_cbase + 16, sizeof(uint4));
                        std::memcpy(&sm_hi0[lane], s_cbase + 1024 + 0, sizeof(uint4));
                        std::memcpy(&sm_hi1[lane], s_cbase + 1024 + 16, sizeof(uint4));
                        std::memcpy(&exp_lo[lane], s_cbase + 2048 + 0, sizeof(uint4));
                        std::memcpy(&exp_hi[lane], s_cbase + 2048 + 16, sizeof(uint4));
                    }

                    for (int j = 0; j < 4; ++j) {
                        uint32_t al0[32], al1[32], al2[32], al3[32];
                        uint32_t ah0[32], ah1[32], ah2[32], ah3[32];
                        for (int lane = 0; lane < 32; ++lane) {
                            const uint32_t sml_a = (j == 0) ? sm_lo0[lane].x :
                                                   (j == 1) ? sm_lo0[lane].z :
                                                   (j == 2) ? sm_lo1[lane].x : sm_lo1[lane].z;
                            const uint32_t sml_b = (j == 0) ? sm_lo0[lane].y :
                                                   (j == 1) ? sm_lo0[lane].w :
                                                   (j == 2) ? sm_lo1[lane].y : sm_lo1[lane].w;
                            const uint32_t smh_a = (j == 0) ? sm_hi0[lane].x :
                                                   (j == 1) ? sm_hi0[lane].z :
                                                   (j == 2) ? sm_hi1[lane].x : sm_hi1[lane].z;
                            const uint32_t smh_b = (j == 0) ? sm_hi0[lane].y :
                                                   (j == 1) ? sm_hi0[lane].w :
                                                   (j == 2) ? sm_hi1[lane].y : sm_hi1[lane].w;
                            const uint32_t el = (j == 0) ? exp_lo[lane].x :
                                                (j == 1) ? exp_lo[lane].y :
                                                (j == 2) ? exp_lo[lane].z : exp_lo[lane].w;
                            const uint32_t eh = (j == 0) ? exp_hi[lane].x :
                                                (j == 1) ? exp_hi[lane].y :
                                                (j == 2) ? exp_hi[lane].z : exp_hi[lane].w;

                            decode_bf12x4_lut(sml_a, el & 0xFFFFu, lut0, lut1, lut2, lut3, al0[lane], al1[lane]);
                            decode_bf12x4_lut(sml_b, el >> 16,     lut0, lut1, lut2, lut3, al2[lane], al3[lane]);
                            decode_bf12x4_lut(smh_a, eh & 0xFFFFu, lut0, lut1, lut2, lut3, ah0[lane], ah1[lane]);
                            decode_bf12x4_lut(smh_b, eh >> 16,     lut0, lut1, lut2, lut3, ah2[lane], ah3[lane]);
                        }

                        for (int mt = 0; mt < kTcMTiles; ++mt) {
                            uint32_t bx0[32], by0[32], bz0[32], bw0[32];
                            for (int lane = 0; lane < 32; ++lane) {
                                const int group = lane >> 2;
                                const int quad = lane & 3;
                                const int sx_qbase = (quad >> 1) * 9 + (quad & 1) * 4;
                                const int r_m = mt * 8 + group;
                                const uint4 b = sm.s_x[st][r_m][sx_qbase + j];
                                bx0[lane] = b.x;
                                by0[lane] = b.y;
                                bz0[lane] = b.z;
                                bw0[lane] = b.w;
                            }
                            host_warp_mma_m16n8k16_bf16_f32(
                                acc[warp][mt][0], acc[warp][mt][1], acc[warp][mt][2], acc[warp][mt][3],
                                al0, ah0, al1, ah1, bx0, by0
                            );
                            host_warp_mma_m16n8k16_bf16_f32(
                                acc[warp][mt][0], acc[warp][mt][1], acc[warp][mt][2], acc[warp][mt][3],
                                al2, ah2, al3, ah3, bz0, bw0
                            );
                        }
                    }
                }

                tma_fence_view_async_shared();
                math_warps_sync_256();
                mbarrier_arrive_u64(&sm.mbar_empty[st]);

                if (chunk + 2 < kc_count) {
                    producer_issue_chunk(chunk + 2);
                }
            }

            // Epilogue: CSR outliers + stage `[valid_m, valid_n]` into `sm.u.s_out` (reusing union AFTER Warp 8 exited):
            const bool has_bias = (bias_bf16 != nullptr);
            const float inv_clamp_scale =
                (relu2_clamp_scale > 0.0f) ? (1.0f / relu2_clamp_scale) : 0.0f;

            for (int warp = 0; warp < kTcTmaWarpsN; ++warp) {
                const int n_tile_raw = n_tile_base + warp;
                if (n_tile_raw >= nt_count) continue;
                const int first = n_tile_raw * kBf12TileN;
                const int stream_l2_evict =
                    resolve_cta_l2_evict(n_tile_raw, kc_count, l2_prefetched_bytes);

                for (int lane = 0; lane < 32; ++lane) {
                    const int group = lane >> 2;
                    const int quad = lane & 3;
                    const int f_lo = first + group;
                    const int f_hi = first + 8 + group;
                    const int local_c_lo = warp * kBf12TileN + group;
                    const int local_c_hi = local_c_lo + 8;

                    if (nnz > 0 && (quad * 2) < valid_m) {
                        const int s_lo = std::max(0, std::min(csr_row_ptr[f_lo], nnz));
                        const int e_lo = std::max(s_lo, std::min(csr_row_ptr[f_lo + 1], nnz));
                        for (int idx = s_lo; idx < e_lo; ++idx) {
                            const uint32_t entry = ld_bf12_u32(csr_col_val + idx, stream_l2_evict);
                            const int col = static_cast<int>(entry & 0xFFFFu);
                            if (col < K) {
                                const float val = u32_to_f32(entry & 0xFFFF0000u);
                                const size_t full_col = static_cast<size_t>(slice_col_offset + col);
                                const float wf = (rms_weight_bf16 != nullptr)
                                    ? bf16_to_f32(rms_weight_bf16[full_col])
                                    : 1.0f;
                                for (int mt = 0; mt < kTcMTiles; ++mt) {
                                    const int lr0 = mt * 8 + quad * 2;
                                    const int lr1 = lr0 + 1;
                                    if (lr0 < valid_m) {
                                        uint16_t x0_u16 = x_full_bf16[
                                            static_cast<size_t>(m_base + lr0) * static_cast<size_t>(full_k) + full_col
                                        ];
                                        if (rms_weight_bf16 != nullptr) {
                                            x0_u16 = f32_to_bf16_rn(
                                                fmul_rn_f32(fmul_rn_f32(bf16_to_f32(x0_u16), sm.s_inv_rms[lr0]), wf)
                                            );
                                        }
                                        acc[warp][mt][0][lane] = fadd_fmul_rn(acc[warp][mt][0][lane], val, bf16_to_f32(x0_u16));
                                    }
                                    if (lr1 < valid_m) {
                                        uint16_t x1_u16 = x_full_bf16[
                                            static_cast<size_t>(m_base + lr1) * static_cast<size_t>(full_k) + full_col
                                        ];
                                        if (rms_weight_bf16 != nullptr) {
                                            x1_u16 = f32_to_bf16_rn(
                                                fmul_rn_f32(fmul_rn_f32(bf16_to_f32(x1_u16), sm.s_inv_rms[lr1]), wf)
                                            );
                                        }
                                        acc[warp][mt][1][lane] = fadd_fmul_rn(acc[warp][mt][1][lane], val, bf16_to_f32(x1_u16));
                                    }
                                }
                            }
                        }

                        const int s_hi = std::max(0, std::min(csr_row_ptr[f_hi], nnz));
                        const int e_hi = std::max(s_hi, std::min(csr_row_ptr[f_hi + 1], nnz));
                        for (int idx2 = s_hi; idx2 < e_hi; ++idx2) {
                            const uint32_t entry = ld_bf12_u32(csr_col_val + idx2, stream_l2_evict);
                            const int col = static_cast<int>(entry & 0xFFFFu);
                            if (col < K) {
                                const float val = u32_to_f32(entry & 0xFFFF0000u);
                                const size_t full_col = static_cast<size_t>(slice_col_offset + col);
                                const float wf = (rms_weight_bf16 != nullptr)
                                    ? bf16_to_f32(rms_weight_bf16[full_col])
                                    : 1.0f;
                                for (int mt = 0; mt < kTcMTiles; ++mt) {
                                    const int lr0 = mt * 8 + quad * 2;
                                    const int lr1 = lr0 + 1;
                                    if (lr0 < valid_m) {
                                        uint16_t x0_u16 = x_full_bf16[
                                            static_cast<size_t>(m_base + lr0) * static_cast<size_t>(full_k) + full_col
                                        ];
                                        if (rms_weight_bf16 != nullptr) {
                                            x0_u16 = f32_to_bf16_rn(
                                                fmul_rn_f32(fmul_rn_f32(bf16_to_f32(x0_u16), sm.s_inv_rms[lr0]), wf)
                                            );
                                        }
                                        acc[warp][mt][2][lane] = fadd_fmul_rn(acc[warp][mt][2][lane], val, bf16_to_f32(x0_u16));
                                    }
                                    if (lr1 < valid_m) {
                                        uint16_t x1_u16 = x_full_bf16[
                                            static_cast<size_t>(m_base + lr1) * static_cast<size_t>(full_k) + full_col
                                        ];
                                        if (rms_weight_bf16 != nullptr) {
                                            x1_u16 = f32_to_bf16_rn(
                                                fmul_rn_f32(fmul_rn_f32(bf16_to_f32(x1_u16), sm.s_inv_rms[lr1]), wf)
                                            );
                                        }
                                        acc[warp][mt][3][lane] = fadd_fmul_rn(acc[warp][mt][3][lane], val, bf16_to_f32(x1_u16));
                                    }
                                }
                            }
                        }
                    }

                    const float bias_lo = has_bias ? bf16_to_f32(bias_bf16[f_lo]) : 0.0f;
                    const float bias_hi = has_bias ? bf16_to_f32(bias_bf16[f_hi]) : 0.0f;
                    for (int mt = 0; mt < kTcMTiles; ++mt) {
                        const int lr0 = mt * 8 + quad * 2;
                        const int lr1 = lr0 + 1;
                        if (lr0 < valid_m) {
                            const size_t row_off0 =
                                static_cast<size_t>(m_base + lr0) * static_cast<size_t>(N);
                            float fo_lo = 0.0f, fo_hi = 0.0f;
                            uint16_t y_lo = 0u, y_hi = 0u;
                            bf12_eval_epilogue_val(
                                acc[warp][mt][0][lane], bias_lo, has_bias, residual_add_bf16,
                                row_off0 + f_lo, relu2_clamp_scale, inv_clamp_scale, fo_lo, y_lo
                            );
                            bf12_eval_epilogue_val(
                                acc[warp][mt][2][lane], bias_hi, has_bias, residual_add_bf16,
                                row_off0 + f_hi, relu2_clamp_scale, inv_clamp_scale, fo_hi, y_hi
                            );
                            if (eff_out_f32 != nullptr) {
                                eff_out_f32[row_off0 + f_lo] = fo_lo;
                                eff_out_f32[row_off0 + f_hi] = fo_hi;
                            }
                            sm.u.s_out[lr0][local_c_lo] = y_lo;
                            sm.u.s_out[lr0][local_c_hi] = y_hi;
                        }
                        if (lr1 < valid_m) {
                            const size_t row_off1 =
                                static_cast<size_t>(m_base + lr1) * static_cast<size_t>(N);
                            float fo_lo = 0.0f, fo_hi = 0.0f;
                            uint16_t y_lo = 0u, y_hi = 0u;
                            bf12_eval_epilogue_val(
                                acc[warp][mt][1][lane], bias_lo, has_bias, residual_add_bf16,
                                row_off1 + f_lo, relu2_clamp_scale, inv_clamp_scale, fo_lo, y_lo
                            );
                            bf12_eval_epilogue_val(
                                acc[warp][mt][3][lane], bias_hi, has_bias, residual_add_bf16,
                                row_off1 + f_hi, relu2_clamp_scale, inv_clamp_scale, fo_hi, y_hi
                            );
                            if (eff_out_f32 != nullptr) {
                                eff_out_f32[row_off1 + f_lo] = fo_lo;
                                eff_out_f32[row_off1 + f_hi] = fo_hi;
                            }
                            sm.u.s_out[lr1][local_c_lo] = y_lo;
                            sm.u.s_out[lr1][local_c_hi] = y_hi;
                        }
                    }
                }
            }

            math_warps_sync_256();

            const int n_vecs = valid_n >> 3;
            for (int lr = 0; lr < valid_m; ++lr) {
                for (int vn = 0; vn < n_vecs; ++vn) {
                    const int vc = vn * 8;
                    const uint4 pack_v = *reinterpret_cast<const uint4*>(&sm.u.s_out[lr][vc]);
                    const size_t elem_off =
                        static_cast<size_t>(m_base + lr) * static_cast<size_t>(N) +
                        static_cast<size_t>(n_col_base + vc);
                    if (has_roce) {
                        std::memcpy(send_slot_base + elem_off * 2u, &pack_v, sizeof(uint4));
                    }
                    if (write_dram_bf16 && out_bf16 != nullptr) {
                        std::memcpy(out_bf16 + elem_off, &pack_v, sizeof(uint4));
                    }
                }
            }

            if (has_roce) {
                math_warps_sync_256();
                host_roce_cta_arrive_and_maybe_ring(*roce_args, roce_seq, roce_grid_ctas, M, N);
            }
        }
    }
}

static void host_tc_gemm_m17_128_v6_fallback(
    const uint16_t* x_full_bf16,
    int full_k,
    int slice_col_offset,
    const uint16_t* rms_weight_bf16,
    float rms_eps,
    const uint8_t* packed_dense,
    const int32_t* csr_row_ptr,
    const uint32_t* csr_col_val,
    const uint16_t* bias_bf16,
    const uint16_t* residual_add_bf16,
    uint16_t* out_bf16,
    float* out_f32_opt,
    int M,
    int N,
    int K,
    int nnz,
    uint32_t lut0,
    uint32_t lut1,
    uint32_t lut2,
    uint32_t lut3,
    int l2_prefetched_bytes,
    float relu2_clamp_scale,
    const Bf12RoceDoorbellArgs* roce_args
) {
    g_host_last_tc_tma_g2s_calls = 0;
    g_host_last_tc_tma_g2s_bytes = 0;
    g_host_last_tc_tma_evict_first_bytes = 0;
    g_host_last_tc_mbar_waits = 0;
    g_host_last_tc_roce_ctas = 0;

    const int grid_x = (N + kTcBN - 1) / kTcBN;
    const int grid_y = (M + kTcBM - 1) / kTcBM;
    const int nt_count = N / kBf12TileN;
    const int kc_count = K / kBf12ChunkK;
    const bool has_roce = (roce_args != nullptr);
    const uint32_t roce_grid_ctas =
        static_cast<uint32_t>(grid_x) * static_cast<uint32_t>(grid_y);
    uint32_t roce_seq = 0u;
    uint8_t* send_slot_base = nullptr;
    if (has_roce) {
        uint32_t* u_counters = reinterpret_cast<uint32_t*>(roce_args->counters);
        roce_seq = u_counters[0] + 1u;
        uint8_t* region = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(roce_args->region_base));
        send_slot_base =
            region + roce_args->send_off + static_cast<int64_t>(roce_seq & 1u) * roce_args->slot_bytes;
    }
    const bool write_dram_bf16 = !has_roce || (roce_args->also_write_out_bf16 != 0);
    float* eff_out_f32 = (out_f32_opt != nullptr) ? out_f32_opt : g_host_f32_tap;
    const bool has_bias = (bias_bf16 != nullptr);
    const float inv_clamp_scale =
        (relu2_clamp_scale > 0.0f) ? (1.0f / relu2_clamp_scale) : 0.0f;

    for (int by = 0; by < grid_y; ++by) {
        const int m_base = by * kTcBM;
        const int valid_m = std::min(kTcBM, std::max(0, M - m_base));
        float s_inv_rms[kTcBM]{};
        if (rms_weight_bf16 != nullptr) {
            for (int r = 0; r < valid_m; ++r) {
                host_compute_row_inv_rms_32lane(
                    x_full_bf16 + static_cast<size_t>(m_base + r) * static_cast<size_t>(full_k),
                    full_k,
                    rms_eps,
                    s_inv_rms[r]
                );
            }
        }

        for (int bx = 0; bx < grid_x; ++bx) {
            const int n_col_base = bx * kTcBN;
            const int valid_n = std::min(kTcBN, std::max(0, N - n_col_base));
            alignas(16) uint4 s_x[2][kTcBM][16]{};

            auto stage_x_host = [&](int stage, int chunk_k) {
                for (int r = 0; r < kTcBM; ++r) {
                    for (int c = 0; c < 16; ++c) {
                        uint4 val{};
                        if (r < valid_m) {
                            const size_t full_col = static_cast<size_t>(
                                slice_col_offset + chunk_k * kBf12ChunkK + c * 8
                            );
                            std::memcpy(
                                &val,
                                x_full_bf16 +
                                    static_cast<size_t>(m_base + r) * static_cast<size_t>(full_k) +
                                    full_col,
                                sizeof(uint4)
                            );
                            if (rms_weight_bf16 != nullptr) {
                                uint4 wv{};
                                std::memcpy(&wv, rms_weight_bf16 + full_col, sizeof(uint4));
                                val.x = host_scale_bf16x2_rmsnorm(val.x, wv.x, s_inv_rms[r]);
                                val.y = host_scale_bf16x2_rmsnorm(val.y, wv.y, s_inv_rms[r]);
                                val.z = host_scale_bf16x2_rmsnorm(val.z, wv.z, s_inv_rms[r]);
                                val.w = host_scale_bf16x2_rmsnorm(val.w, wv.w, s_inv_rms[r]);
                            }
                        }
                        s_x[stage][r][tc_swiz_u4(r, c)] = val;
                    }
                }
            };

            float acc[4][kTcMTiles][4][32]{};
            stage_x_host(0, 0);

            for (int chunk = 0; chunk < kc_count; ++chunk) {
                const int cur_stage = chunk & 1;
                if (chunk + 1 < kc_count) {
                    stage_x_host(cur_stage ^ 1, chunk + 1);
                }

                for (int warp = 0; warp < 4; ++warp) {
                    const int n_tile_raw = bx * 4 + warp;
                    if (n_tile_raw >= nt_count) continue;
                    const uint8_t* tile_base =
                        packed_dense +
                        (static_cast<size_t>(n_tile_raw) * static_cast<size_t>(kc_count) + chunk) *
                            kBf12ChunkBytes;

                    uint4 sm_lo0[32], sm_lo1[32], sm_hi0[32], sm_hi1[32], exp_lo[32], exp_hi[32];
                    for (int lane = 0; lane < 32; ++lane) {
                        const uint8_t* cbase = tile_base + static_cast<size_t>(lane) * 32u;
                        sm_lo0[lane] = ld_stream_u4(cbase + 0);
                        sm_lo1[lane] = ld_stream_u4(cbase + 16);
                        sm_hi0[lane] = ld_stream_u4(cbase + 1024 + 0);
                        sm_hi1[lane] = ld_stream_u4(cbase + 1024 + 16);
                        exp_lo[lane] = ld_stream_u4(cbase + 2048 + 0);
                        exp_hi[lane] = ld_stream_u4(cbase + 2048 + 16);
                    }

                    for (int j = 0; j < 4; ++j) {
                        uint32_t al0[32], al1[32], al2[32], al3[32];
                        uint32_t ah0[32], ah1[32], ah2[32], ah3[32];
                        for (int lane = 0; lane < 32; ++lane) {
                            const uint32_t sml_a = (j == 0) ? sm_lo0[lane].x :
                                                   (j == 1) ? sm_lo0[lane].z :
                                                   (j == 2) ? sm_lo1[lane].x : sm_lo1[lane].z;
                            const uint32_t sml_b = (j == 0) ? sm_lo0[lane].y :
                                                   (j == 1) ? sm_lo0[lane].w :
                                                   (j == 2) ? sm_lo1[lane].y : sm_lo1[lane].w;
                            const uint32_t smh_a = (j == 0) ? sm_hi0[lane].x :
                                                   (j == 1) ? sm_hi0[lane].z :
                                                   (j == 2) ? sm_hi1[lane].x : sm_hi1[lane].z;
                            const uint32_t smh_b = (j == 0) ? sm_hi0[lane].y :
                                                   (j == 1) ? sm_hi0[lane].w :
                                                   (j == 2) ? sm_hi1[lane].y : sm_hi1[lane].w;
                            const uint32_t el = (j == 0) ? exp_lo[lane].x :
                                                (j == 1) ? exp_lo[lane].y :
                                                (j == 2) ? exp_lo[lane].z : exp_lo[lane].w;
                            const uint32_t eh = (j == 0) ? exp_hi[lane].x :
                                                (j == 1) ? exp_hi[lane].y :
                                                (j == 2) ? exp_hi[lane].z : exp_hi[lane].w;

                            decode_bf12x4_lut(sml_a, el & 0xFFFFu, lut0, lut1, lut2, lut3, al0[lane], al1[lane]);
                            decode_bf12x4_lut(sml_b, el >> 16,     lut0, lut1, lut2, lut3, al2[lane], al3[lane]);
                            decode_bf12x4_lut(smh_a, eh & 0xFFFFu, lut0, lut1, lut2, lut3, ah0[lane], ah1[lane]);
                            decode_bf12x4_lut(smh_b, eh >> 16,     lut0, lut1, lut2, lut3, ah2[lane], ah3[lane]);
                        }

                        for (int mt = 0; mt < kTcMTiles; ++mt) {
                            uint32_t bx0[32], by0[32], bz0[32], bw0[32];
                            for (int lane = 0; lane < 32; ++lane) {
                                const int group = lane >> 2;
                                const int quad = lane & 3;
                                const int r_m = mt * 8 + group;
                                const uint4 b = s_x[cur_stage][r_m][tc_swiz_u4(r_m, quad * 4 + j)];
                                bx0[lane] = b.x;
                                by0[lane] = b.y;
                                bz0[lane] = b.z;
                                bw0[lane] = b.w;
                            }
                            host_warp_mma_m16n8k16_bf16_f32(
                                acc[warp][mt][0], acc[warp][mt][1], acc[warp][mt][2], acc[warp][mt][3],
                                al0, ah0, al1, ah1, bx0, by0
                            );
                            host_warp_mma_m16n8k16_bf16_f32(
                                acc[warp][mt][0], acc[warp][mt][1], acc[warp][mt][2], acc[warp][mt][3],
                                al2, ah2, al3, ah3, bz0, bw0
                            );
                        }
                    }
                }
            }

            alignas(16) uint16_t s_out[kTcBM][72]{};
            for (int warp = 0; warp < 4; ++warp) {
                const int n_tile_raw = bx * 4 + warp;
                if (n_tile_raw >= nt_count) continue;
                const int first = n_tile_raw * kBf12TileN;
                const int stream_l2_evict =
                    resolve_cta_l2_evict(n_tile_raw, kc_count, l2_prefetched_bytes);

                for (int lane = 0; lane < 32; ++lane) {
                    const int group = lane >> 2;
                    const int quad = lane & 3;
                    const int f_lo = first + group;
                    const int f_hi = first + 8 + group;
                    const int local_c_lo = warp * kBf12TileN + group;
                    const int local_c_hi = local_c_lo + 8;

                    if (nnz > 0 && (quad * 2) < valid_m) {
                        const int s_lo = std::max(0, std::min(csr_row_ptr[f_lo], nnz));
                        const int e_lo = std::max(s_lo, std::min(csr_row_ptr[f_lo + 1], nnz));
                        for (int idx = s_lo; idx < e_lo; ++idx) {
                            const uint32_t entry = ld_bf12_u32(csr_col_val + idx, stream_l2_evict);
                            const int col = static_cast<int>(entry & 0xFFFFu);
                            if (col < K) {
                                const float val = u32_to_f32(entry & 0xFFFF0000u);
                                const size_t full_col = static_cast<size_t>(slice_col_offset + col);
                                const float wf = (rms_weight_bf16 != nullptr)
                                    ? bf16_to_f32(rms_weight_bf16[full_col])
                                    : 1.0f;
                                for (int mt = 0; mt < kTcMTiles; ++mt) {
                                    const int lr0 = mt * 8 + quad * 2;
                                    const int lr1 = lr0 + 1;
                                    if (lr0 < valid_m) {
                                        uint16_t x0_u16 = x_full_bf16[
                                            static_cast<size_t>(m_base + lr0) * static_cast<size_t>(full_k) + full_col
                                        ];
                                        if (rms_weight_bf16 != nullptr) {
                                            x0_u16 = f32_to_bf16_rn(
                                                fmul_rn_f32(fmul_rn_f32(bf16_to_f32(x0_u16), s_inv_rms[lr0]), wf)
                                            );
                                        }
                                        acc[warp][mt][0][lane] = fadd_fmul_rn(acc[warp][mt][0][lane], val, bf16_to_f32(x0_u16));
                                    }
                                    if (lr1 < valid_m) {
                                        uint16_t x1_u16 = x_full_bf16[
                                            static_cast<size_t>(m_base + lr1) * static_cast<size_t>(full_k) + full_col
                                        ];
                                        if (rms_weight_bf16 != nullptr) {
                                            x1_u16 = f32_to_bf16_rn(
                                                fmul_rn_f32(fmul_rn_f32(bf16_to_f32(x1_u16), s_inv_rms[lr1]), wf)
                                            );
                                        }
                                        acc[warp][mt][1][lane] = fadd_fmul_rn(acc[warp][mt][1][lane], val, bf16_to_f32(x1_u16));
                                    }
                                }
                            }
                        }

                        const int s_hi = std::max(0, std::min(csr_row_ptr[f_hi], nnz));
                        const int e_hi = std::max(s_hi, std::min(csr_row_ptr[f_hi + 1], nnz));
                        for (int idx2 = s_hi; idx2 < e_hi; ++idx2) {
                            const uint32_t entry = ld_bf12_u32(csr_col_val + idx2, stream_l2_evict);
                            const int col = static_cast<int>(entry & 0xFFFFu);
                            if (col < K) {
                                const float val = u32_to_f32(entry & 0xFFFF0000u);
                                const size_t full_col = static_cast<size_t>(slice_col_offset + col);
                                const float wf = (rms_weight_bf16 != nullptr)
                                    ? bf16_to_f32(rms_weight_bf16[full_col])
                                    : 1.0f;
                                for (int mt = 0; mt < kTcMTiles; ++mt) {
                                    const int lr0 = mt * 8 + quad * 2;
                                    const int lr1 = lr0 + 1;
                                    if (lr0 < valid_m) {
                                        uint16_t x0_u16 = x_full_bf16[
                                            static_cast<size_t>(m_base + lr0) * static_cast<size_t>(full_k) + full_col
                                        ];
                                        if (rms_weight_bf16 != nullptr) {
                                            x0_u16 = f32_to_bf16_rn(
                                                fmul_rn_f32(fmul_rn_f32(bf16_to_f32(x0_u16), s_inv_rms[lr0]), wf)
                                            );
                                        }
                                        acc[warp][mt][2][lane] = fadd_fmul_rn(acc[warp][mt][2][lane], val, bf16_to_f32(x0_u16));
                                    }
                                    if (lr1 < valid_m) {
                                        uint16_t x1_u16 = x_full_bf16[
                                            static_cast<size_t>(m_base + lr1) * static_cast<size_t>(full_k) + full_col
                                        ];
                                        if (rms_weight_bf16 != nullptr) {
                                            x1_u16 = f32_to_bf16_rn(
                                                fmul_rn_f32(fmul_rn_f32(bf16_to_f32(x1_u16), s_inv_rms[lr1]), wf)
                                            );
                                        }
                                        acc[warp][mt][3][lane] = fadd_fmul_rn(acc[warp][mt][3][lane], val, bf16_to_f32(x1_u16));
                                    }
                                }
                            }
                        }
                    }

                    const float bias_lo = has_bias ? bf16_to_f32(bias_bf16[f_lo]) : 0.0f;
                    const float bias_hi = has_bias ? bf16_to_f32(bias_bf16[f_hi]) : 0.0f;
                    for (int mt = 0; mt < kTcMTiles; ++mt) {
                        const int lr0 = mt * 8 + quad * 2;
                        const int lr1 = lr0 + 1;
                        if (lr0 < valid_m) {
                            const size_t row_off0 =
                                static_cast<size_t>(m_base + lr0) * static_cast<size_t>(N);
                            float fo_lo = 0.0f, fo_hi = 0.0f;
                            uint16_t y_lo = 0u, y_hi = 0u;
                            bf12_eval_epilogue_val(
                                acc[warp][mt][0][lane], bias_lo, has_bias, residual_add_bf16,
                                row_off0 + f_lo, relu2_clamp_scale, inv_clamp_scale, fo_lo, y_lo
                            );
                            bf12_eval_epilogue_val(
                                acc[warp][mt][2][lane], bias_hi, has_bias, residual_add_bf16,
                                row_off0 + f_hi, relu2_clamp_scale, inv_clamp_scale, fo_hi, y_hi
                            );
                            if (eff_out_f32 != nullptr) {
                                eff_out_f32[row_off0 + f_lo] = fo_lo;
                                eff_out_f32[row_off0 + f_hi] = fo_hi;
                            }
                            s_out[lr0][local_c_lo] = y_lo;
                            s_out[lr0][local_c_hi] = y_hi;
                        }
                        if (lr1 < valid_m) {
                            const size_t row_off1 =
                                static_cast<size_t>(m_base + lr1) * static_cast<size_t>(N);
                            float fo_lo = 0.0f, fo_hi = 0.0f;
                            uint16_t y_lo = 0u, y_hi = 0u;
                            bf12_eval_epilogue_val(
                                acc[warp][mt][1][lane], bias_lo, has_bias, residual_add_bf16,
                                row_off1 + f_lo, relu2_clamp_scale, inv_clamp_scale, fo_lo, y_lo
                            );
                            bf12_eval_epilogue_val(
                                acc[warp][mt][3][lane], bias_hi, has_bias, residual_add_bf16,
                                row_off1 + f_hi, relu2_clamp_scale, inv_clamp_scale, fo_hi, y_hi
                            );
                            if (eff_out_f32 != nullptr) {
                                eff_out_f32[row_off1 + f_lo] = fo_lo;
                                eff_out_f32[row_off1 + f_hi] = fo_hi;
                            }
                            s_out[lr1][local_c_lo] = y_lo;
                            s_out[lr1][local_c_hi] = y_hi;
                        }
                    }
                }
            }

            const int n_vecs = valid_n >> 3;
            for (int lr = 0; lr < valid_m; ++lr) {
                for (int vn = 0; vn < n_vecs; ++vn) {
                    const int vc = vn * 8;
                    const uint4 pack_v = *reinterpret_cast<const uint4*>(&s_out[lr][vc]);
                    const size_t elem_off =
                        static_cast<size_t>(m_base + lr) * static_cast<size_t>(N) +
                        static_cast<size_t>(n_col_base + vc);
                    if (has_roce) {
                        std::memcpy(send_slot_base + elem_off * 2u, &pack_v, sizeof(uint4));
                    }
                    if (write_dram_bf16 && out_bf16 != nullptr) {
                        std::memcpy(out_bf16 + elem_off, &pack_v, sizeof(uint4));
                    }
                }
            }

            if (has_roce) {
                host_roce_cta_arrive_and_maybe_ring(*roce_args, roce_seq, roce_grid_ctas, M, N);
            }
        }
    }
}

static void host_apply_relu2_inplace_on_outputs(
    uint16_t* out_bf16,
    float* out_f32_opt,
    int M,
    int N,
    float relu2_clamp_scale
) {
    if (!(relu2_clamp_scale > 0.0f)) return;
    const float inv_clamp_scale = 1.0f / relu2_clamp_scale;
    float* eff_out_f32 = (out_f32_opt != nullptr) ? out_f32_opt : g_host_f32_tap;
    const size_t total = static_cast<size_t>(M) * static_cast<size_t>(N);
    for (size_t i = 0; i < total; ++i) {
        const uint16_t y_pre = out_bf16[i];
        const float fo =
            mistral_clamped_relu2_f32(bf16_to_f32(y_pre), relu2_clamp_scale, inv_clamp_scale);
        out_bf16[i] = f32_to_bf16_rn(fo);
        if (eff_out_f32 != nullptr) {
            eff_out_f32[i] = fo;
        }
    }
}

#endif  // !BF12UG_HAS_CUDA_RUNTIME

}  // namespace

extern "C" int bf12ug_abi_version() {
    return 6;
}

extern "C" int bf12ug_has_sm121_tma() {
    return bf12ug_compiled_with_sm121_tma();
}

extern "C" int bf12ug_last_tc_used_tma() {
    return g_last_tc_used_tma.load(std::memory_order_relaxed);
}

extern "C" size_t bf12ug_tc_tma_smem_bytes() {
    return sizeof(Bf12TcTmaSmem);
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

#if BF12UG_HAS_CUDA_RUNTIME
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

#if BF12UG_HAS_CUDA_RUNTIME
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

#if BF12UG_HAS_CUDA_RUNTIME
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

#if BF12UG_HAS_CUDA_RUNTIME
namespace {

bool ensure_bf12_tc_tma_smem_configured() {
#if defined(__NVCC__) && defined(__CUDA_ARCH_LIST__) && (__CUDA_ARCH_LIST__ < 1200)
    return false;
#elif defined(CUDART_VERSION)
    static std::atomic<uint32_t> s_tma_cfg_mask{0u};
    static std::atomic<uint32_t> s_tma_ok_mask{0u};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 32) {
        (void)cudaGetLastError();
        return false;
    }
    const uint32_t dev_bit = 1u << static_cast<uint32_t>(dev);
    if ((s_tma_cfg_mask.load(std::memory_order_relaxed) & dev_bit) != 0u) {
        return (s_tma_ok_mask.load(std::memory_order_relaxed) & dev_bit) != 0u;
    }
    // `cudaFuncAttributeMaxDynamicSharedMemorySize` == 8 in CUDA Runtime API:
#ifdef __NVCC__
    constexpr cudaFuncAttribute kMaxDynSmemAttr = cudaFuncAttributeMaxDynamicSharedMemorySize;
#else
    constexpr cudaFuncAttribute kMaxDynSmemAttr = static_cast<cudaFuncAttribute>(8);
#endif
    const int smem_bytes = static_cast<int>(sizeof(Bf12TcTmaSmem));
    bool ok = true;
    if (cudaFuncSetAttribute(
            bf12_tc_gemm_m17_128_tma_kernel<false>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100) != cudaSuccess) {
        ok = false;
    }
    if (cudaFuncSetAttribute(
            bf12_tc_gemm_m17_128_tma_kernel<true>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100) != cudaSuccess) {
        ok = false;
    }
    if (cudaFuncSetAttribute(
            bf12_tc_gemm_m17_128_tma_kernel<false>,
            kMaxDynSmemAttr,
            smem_bytes) != cudaSuccess) {
        ok = false;
    }
    if (cudaFuncSetAttribute(
            bf12_tc_gemm_m17_128_tma_kernel<true>,
            kMaxDynSmemAttr,
            smem_bytes) != cudaSuccess) {
        ok = false;
    }
    (void)cudaGetLastError();
    if (ok) {
        s_tma_ok_mask.fetch_or(dev_bit, std::memory_order_relaxed);
    }
    s_tma_cfg_mask.fetch_or(dev_bit, std::memory_order_relaxed);
    return ok;
#else
    return true;
#endif
}

void ensure_bf12_tc_fallback_carveout() {
#if defined(CUDART_VERSION)
    static std::atomic<uint32_t> s_fb_carveout_mask{0u};
    int dev = 0;
    cudaGetDevice(&dev);
    const uint32_t dev_bit = 1u << (static_cast<uint32_t>(dev) & 31u);
    if ((s_fb_carveout_mask.load(std::memory_order_relaxed) & dev_bit) == 0u) {
        (void)cudaFuncSetAttribute(
            bf12_tc_gemm_m17_128_kernel,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100
        );
        (void)cudaFuncSetAttribute(
            bf12_tc_gemm_m17_128_v6_fallback_kernel<false>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100
        );
        (void)cudaFuncSetAttribute(
            bf12_tc_gemm_m17_128_v6_fallback_kernel<true>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100
        );
        (void)cudaGetLastError();
        s_fb_carveout_mask.fetch_or(dev_bit, std::memory_order_relaxed);
    }
#endif
}

int launch_bf12_tc_gemm_tma_v6(
    dim3 grid,
    cudaStream_t st,
    bool has_roce,
    const uint16_t* x_p,
    int full_k,
    int slice_col_offset,
    const uint16_t* rw_p,
    float rms_eps,
    const uint8_t* pd_p,
    const int32_t* rp_p,
    const uint32_t* cv_p,
    const uint16_t* b_p,
    const uint16_t* res_p,
    uint16_t* out_p,
    float* out_f_p,
    int M,
    int N,
    int K,
    int nnz,
    uint32_t lut0,
    uint32_t lut1,
    uint32_t lut2,
    uint32_t lut3,
    int l2_prefetched_bytes,
    float relu2_clamp_scale,
    const Bf12RoceDoorbellArgs& roce_v
) {
#if defined(__NVCC__) || defined(BF12UG_HAS_LAUNCH_EX)
    cudaLaunchAttribute attr_pdl = {};
    attr_pdl.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr_pdl.val.programmaticStreamSerializationAllowed = 1;

    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(static_cast<unsigned int>(kTcTmaThreads), 1u, 1u);
    cfg.dynamicSmemBytes = sizeof(Bf12TcTmaSmem);
    cfg.stream = st;
    if (has_roce && roce_v.enable_pdl != 0) {
        cfg.attrs = &attr_pdl;
        cfg.numAttrs = 1u;
    }
    if (has_roce) {
        return static_cast<int>(cudaLaunchKernelEx(
            &cfg, bf12_tc_gemm_m17_128_tma_kernel<true>,
            x_p, full_k, slice_col_offset, rw_p, rms_eps,
            pd_p, rp_p, cv_p, b_p, res_p, out_p, out_f_p,
            M, N, K, nnz, lut0, lut1, lut2, lut3,
            l2_prefetched_bytes, relu2_clamp_scale, roce_v
        ));
    }
    return static_cast<int>(cudaLaunchKernelEx(
        &cfg, bf12_tc_gemm_m17_128_tma_kernel<false>,
        x_p, full_k, slice_col_offset, rw_p, rms_eps,
        pd_p, rp_p, cv_p, b_p, res_p, out_p, out_f_p,
        M, N, K, nnz, lut0, lut1, lut2, lut3,
        l2_prefetched_bytes, relu2_clamp_scale, roce_v
    ));
#else
    if (has_roce) {
        auto kfn = bf12_tc_gemm_m17_128_tma_kernel<true>;
        kfn<<<grid, kTcTmaThreads, sizeof(Bf12TcTmaSmem), st>>>(
            x_p, full_k, slice_col_offset, rw_p, rms_eps,
            pd_p, rp_p, cv_p, b_p, res_p, out_p, out_f_p,
            M, N, K, nnz, lut0, lut1, lut2, lut3,
            l2_prefetched_bytes, relu2_clamp_scale, roce_v
        );
    } else {
        auto kfn = bf12_tc_gemm_m17_128_tma_kernel<false>;
        kfn<<<grid, kTcTmaThreads, sizeof(Bf12TcTmaSmem), st>>>(
            x_p, full_k, slice_col_offset, rw_p, rms_eps,
            pd_p, rp_p, cv_p, b_p, res_p, out_p, out_f_p,
            M, N, K, nnz, lut0, lut1, lut2, lut3,
            l2_prefetched_bytes, relu2_clamp_scale, roce_v
        );
    }
    return static_cast<int>(cudaGetLastError());
#endif
}

int launch_bf12_tc_gemm_fallback_v6(
    dim3 grid,
    cudaStream_t st,
    bool has_roce,
    const uint16_t* x_p,
    int full_k,
    int slice_col_offset,
    const uint16_t* rw_p,
    float rms_eps,
    const uint8_t* pd_p,
    const int32_t* rp_p,
    const uint32_t* cv_p,
    const uint16_t* b_p,
    const uint16_t* res_p,
    uint16_t* out_p,
    float* out_f_p,
    int M,
    int N,
    int K,
    int nnz,
    uint32_t lut0,
    uint32_t lut1,
    uint32_t lut2,
    uint32_t lut3,
    int l2_prefetched_bytes,
    float relu2_clamp_scale,
    const Bf12RoceDoorbellArgs& roce_v
) {
#if defined(__NVCC__) || defined(BF12UG_HAS_LAUNCH_EX)
    cudaLaunchAttribute attr_pdl = {};
    attr_pdl.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr_pdl.val.programmaticStreamSerializationAllowed = 1;

    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(static_cast<unsigned int>(kTcThreads), 1u, 1u);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = st;
    if (has_roce && roce_v.enable_pdl != 0) {
        cfg.attrs = &attr_pdl;
        cfg.numAttrs = 1u;
    }
    if (has_roce) {
        return static_cast<int>(cudaLaunchKernelEx(
            &cfg, bf12_tc_gemm_m17_128_v6_fallback_kernel<true>,
            x_p, full_k, slice_col_offset, rw_p, rms_eps,
            pd_p, rp_p, cv_p, b_p, res_p, out_p, out_f_p,
            M, N, K, nnz, lut0, lut1, lut2, lut3,
            l2_prefetched_bytes, relu2_clamp_scale, roce_v
        ));
    }
    return static_cast<int>(cudaLaunchKernelEx(
        &cfg, bf12_tc_gemm_m17_128_v6_fallback_kernel<false>,
        x_p, full_k, slice_col_offset, rw_p, rms_eps,
        pd_p, rp_p, cv_p, b_p, res_p, out_p, out_f_p,
        M, N, K, nnz, lut0, lut1, lut2, lut3,
        l2_prefetched_bytes, relu2_clamp_scale, roce_v
    ));
#else
    if (has_roce) {
        auto kfn = bf12_tc_gemm_m17_128_v6_fallback_kernel<true>;
        kfn<<<grid, kTcThreads, 0, st>>>(
            x_p, full_k, slice_col_offset, rw_p, rms_eps,
            pd_p, rp_p, cv_p, b_p, res_p, out_p, out_f_p,
            M, N, K, nnz, lut0, lut1, lut2, lut3,
            l2_prefetched_bytes, relu2_clamp_scale, roce_v
        );
    } else {
        auto kfn = bf12_tc_gemm_m17_128_v6_fallback_kernel<false>;
        kfn<<<grid, kTcThreads, 0, st>>>(
            x_p, full_k, slice_col_offset, rw_p, rms_eps,
            pd_p, rp_p, cv_p, b_p, res_p, out_p, out_f_p,
            M, N, K, nnz, lut0, lut1, lut2, lut3,
            l2_prefetched_bytes, relu2_clamp_scale, roce_v
        );
    }
    return static_cast<int>(cudaGetLastError());
#endif
}

}  // namespace
#endif  // BF12UG_HAS_CUDA_RUNTIME

extern "C" int bf12ug_tc_gemm_m17_128_v6(
    const void* x_full_bf16,
    int full_k,
    int slice_col_offset,
    const void* rms_weight_bf16,
    float rms_eps,
    const void* packed_dense,
    const void* csr_row_ptr,
    const void* csr_col_val,
    const void* bias_bf16,
    const void* residual_add_bf16,
    void* out_bf16,
    void* out_f32_optional,
    int M,
    int N,
    int K,
    int nnz,
    uint32_t lut0,
    uint32_t lut1,
    uint32_t lut2,
    uint32_t lut3,
    int l2_prefetched_bytes,
    float relu2_clamp_scale,
    const Bf12RoceDoorbellArgs* roce_args,
    void* stream
) {
    const bool has_roce = (roce_args != nullptr);
    if (M == 0) return 0;
    if (x_full_bf16 == nullptr || packed_dense == nullptr) return -1;
    if (!has_roce && out_bf16 == nullptr && out_f32_optional == nullptr) return -1;
    if (M < 0 || N <= 0 || K <= 0 || (N % kBf12TileN) != 0 || (K % kBf12ChunkK) != 0 ||
        K > kBf12MaxIndex) {
        return -2;
    }
    if (nnz < 0 || (nnz > 0 && (csr_row_ptr == nullptr || csr_col_val == nullptr))) {
        return -3;
    }
    if (full_k < K || slice_col_offset < 0 || slice_col_offset + K > full_k) {
        return -4;
    }
    if (rms_weight_bf16 != nullptr && (!std::isfinite(rms_eps) || rms_eps < 0.0f)) {
        return -5;
    }
    if (has_roce) {
        const int64_t nbytes64 = static_cast<int64_t>(M) * static_cast<int64_t>(N) * 2ll;
        if (roce_args->counters == nullptr || roce_args->slot_bytes <= 0 ||
            nbytes64 > roce_args->slot_bytes) {
            return -6;
        }
    }
    if (!std::isfinite(relu2_clamp_scale)) {
        return -9;
    }

    const bool tma_preconditions_ok =
        (bf12ug_compiled_with_sm121_tma() != 0) &&
        bf12ug_is_tma_bf12_tc_enabled() &&
        ((reinterpret_cast<uintptr_t>(packed_dense) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(x_full_bf16) & 15u) == 0u) &&
        ((full_k & 7) == 0) &&
        ((slice_col_offset & 7) == 0) &&
        ((N % 16) == 0) &&
        ((K % 128) == 0);

    const bool unfused_v3 =
        (rms_weight_bf16 == nullptr) &&
        (residual_add_bf16 == nullptr) &&
        (full_k == K) &&
        (slice_col_offset == 0) &&
        !(relu2_clamp_scale > 0.0f) &&
        !has_roce;

#if BF12UG_HAS_CUDA_RUNTIME
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    const uint16_t* x_p = static_cast<const uint16_t*>(x_full_bf16);
    const uint16_t* rw_p = static_cast<const uint16_t*>(rms_weight_bf16);
    const uint8_t* pd_p = static_cast<const uint8_t*>(packed_dense);
    const int32_t* rp_p = static_cast<const int32_t*>(csr_row_ptr);
    const uint32_t* cv_p = static_cast<const uint32_t*>(csr_col_val);
    const uint16_t* b_p = static_cast<const uint16_t*>(bias_bf16);
    const uint16_t* res_p = static_cast<const uint16_t*>(residual_add_bf16);
    uint16_t* out_p = static_cast<uint16_t*>(out_bf16);
    float* out_f_p = static_cast<float*>(out_f32_optional);
    Bf12RoceDoorbellArgs roce_v{};
    if (has_roce) roce_v = *roce_args;

    if (tma_preconditions_ok && ensure_bf12_tc_tma_smem_configured()) {
        g_last_tc_used_tma.store(1, std::memory_order_relaxed);
        const dim3 grid_tma(
            static_cast<unsigned>((N + kTcTmaBN - 1) / kTcTmaBN),
            static_cast<unsigned>((M + kTcBM - 1) / kTcBM)
        );
        return launch_bf12_tc_gemm_tma_v6(
            grid_tma, st, has_roce,
            x_p, full_k, slice_col_offset, rw_p, rms_eps,
            pd_p, rp_p, cv_p, b_p, res_p, out_p, out_f_p,
            M, N, K, nnz, lut0, lut1, lut2, lut3,
            l2_prefetched_bytes, relu2_clamp_scale, roce_v
        );
    }

    g_last_tc_used_tma.store(0, std::memory_order_relaxed);
    ensure_bf12_tc_fallback_carveout();
    const dim3 grid_fb(
        static_cast<unsigned>((N + kTcBN - 1) / kTcBN),
        static_cast<unsigned>((M + kTcBM - 1) / kTcBM)
    );
    if (unfused_v3 && ((reinterpret_cast<uintptr_t>(x_full_bf16) & 15u) == 0u)) {
        bf12_tc_gemm_m17_128_kernel<<<grid_fb, kTcThreads, 0, st>>>(
            x_p, pd_p, rp_p, cv_p, b_p, out_p, out_f_p,
            M, N, K, nnz, lut0, lut1, lut2, lut3
        );
        return static_cast<int>(cudaGetLastError());
    }
    return launch_bf12_tc_gemm_fallback_v6(
        grid_fb, st, has_roce,
        x_p, full_k, slice_col_offset, rw_p, rms_eps,
        pd_p, rp_p, cv_p, b_p, res_p, out_p, out_f_p,
        M, N, K, nnz, lut0, lut1, lut2, lut3,
        l2_prefetched_bytes, relu2_clamp_scale, roce_v
    );
#else
    (void)stream;
    if (tma_preconditions_ok) {
        g_last_tc_used_tma.store(1, std::memory_order_relaxed);
        host_tc_gemm_m17_128_tma(
            static_cast<const uint16_t*>(x_full_bf16),
            full_k,
            slice_col_offset,
            static_cast<const uint16_t*>(rms_weight_bf16),
            rms_eps,
            static_cast<const uint8_t*>(packed_dense),
            static_cast<const int32_t*>(csr_row_ptr),
            static_cast<const uint32_t*>(csr_col_val),
            static_cast<const uint16_t*>(bias_bf16),
            static_cast<const uint16_t*>(residual_add_bf16),
            static_cast<uint16_t*>(out_bf16),
            static_cast<float*>(out_f32_optional),
            M,
            N,
            K,
            nnz,
            lut0,
            lut1,
            lut2,
            lut3,
            l2_prefetched_bytes,
            relu2_clamp_scale,
            roce_args
        );
        return 0;
    }

    g_last_tc_used_tma.store(0, std::memory_order_relaxed);
    if (unfused_v3 && g_host_f32_tap == nullptr) {
        g_host_last_tc_tma_g2s_calls = 0;
        g_host_last_tc_tma_g2s_bytes = 0;
        g_host_last_tc_tma_evict_first_bytes = 0;
        g_host_last_tc_mbar_waits = 0;
        g_host_last_tc_roce_ctas = 0;
        host_tc_gemm_m17_128(
            static_cast<const uint16_t*>(x_full_bf16),
            static_cast<const uint8_t*>(packed_dense),
            static_cast<const int32_t*>(csr_row_ptr),
            static_cast<const uint32_t*>(csr_col_val),
            static_cast<const uint16_t*>(bias_bf16),
            static_cast<uint16_t*>(out_bf16),
            static_cast<float*>(out_f32_optional),
            M,
            N,
            K,
            nnz,
            lut0,
            lut1,
            lut2,
            lut3
        );
        return 0;
    }

    host_tc_gemm_m17_128_v6_fallback(
        static_cast<const uint16_t*>(x_full_bf16),
        full_k,
        slice_col_offset,
        static_cast<const uint16_t*>(rms_weight_bf16),
        rms_eps,
        static_cast<const uint8_t*>(packed_dense),
        static_cast<const int32_t*>(csr_row_ptr),
        static_cast<const uint32_t*>(csr_col_val),
        static_cast<const uint16_t*>(bias_bf16),
        static_cast<const uint16_t*>(residual_add_bf16),
        static_cast<uint16_t*>(out_bf16),
        static_cast<float*>(out_f32_optional),
        M,
        N,
        K,
        nnz,
        lut0,
        lut1,
        lut2,
        lut3,
        l2_prefetched_bytes,
        relu2_clamp_scale,
        roce_args
    );
    return 0;
#endif
}

extern "C" int bf12ug_tc_gemm_m17_128(
    const void* x_bf16,
    const void* packed_dense,
    const void* csr_row_ptr,
    const void* csr_col_val,
    const void* bias_bf16,
    void* out_bf16,
    void* out_f32_optional,
    int M,
    int N,
    int K,
    int nnz,
    uint32_t lut0,
    uint32_t lut1,
    uint32_t lut2,
    uint32_t lut3,
    void* stream
) {
    return bf12ug_tc_gemm_m17_128_v6(
        x_bf16,
        K,
        0,
        nullptr,
        1e-5f,
        packed_dense,
        csr_row_ptr,
        csr_col_val,
        bias_bf16,
        nullptr,
        out_bf16,
        out_f32_optional,
        M,
        N,
        K,
        nnz,
        lut0,
        lut1,
        lut2,
        lut3,
        0,
        0.0f,
        nullptr,
        stream
    );
}

extern "C" int bf12ug_gemv_m1_16_v4(
    const void* x_full_bf16,
    int full_k,
    int slice_col_offset,
    const void* rms_weight_bf16,
    float rms_eps,
    const void* packed_dense,
    const void* csr_row_ptr,
    const void* csr_col_val,
    const void* bias_bf16,
    const void* residual_add_bf16,
    void* out_bf16,
    void* out_f32_optional,
    int M,
    int N,
    int K,
    int nnz,
    uint32_t lut0,
    uint32_t lut1,
    uint32_t lut2,
    uint32_t lut3,
    int l2_prefetched_bytes,
    void* stream
) {
    if (M == 0) return 0;
    if (x_full_bf16 == nullptr || packed_dense == nullptr ||
        (out_bf16 == nullptr && out_f32_optional == nullptr)) {
        return -1;
    }
    if (M < 0 || M > 16 || N <= 0 || K <= 0 ||
        (N % kBf12TileN) != 0 || (K % kBf12ChunkK) != 0 || K > kBf12MaxIndex) {
        return -2;
    }
    if (nnz < 0 || (nnz > 0 && (csr_row_ptr == nullptr || csr_col_val == nullptr))) {
        return -3;
    }
    if (full_k < K || slice_col_offset < 0 || slice_col_offset + K > full_k) {
        return -4;
    }
    if (rms_weight_bf16 != nullptr && (!std::isfinite(rms_eps) || rms_eps < 0.0f)) {
        return -5;
    }

#if BF12UG_HAS_CUDA_RUNTIME
#if defined(CUDART_VERSION)
    // Request 100% L1/SMEM carveout (~99 KiB/SM on GB10 SM121 vs 48 KiB default) once per device
    // so M_CAP=8 (16 KiB) schedules 5-6 CTAs/SM and M_CAP=16 (32 KiB) schedules 3 CTAs/SM.
    static std::atomic<uint32_t> s_bf12_gemv_carveout_mask{0u};
    int dev = 0;
    cudaGetDevice(&dev);
    const uint32_t dev_bit = 1u << (static_cast<uint32_t>(dev) & 31u);
    if ((s_bf12_gemv_carveout_mask.load(std::memory_order_relaxed) & dev_bit) == 0u) {
        (void)cudaFuncSetAttribute(
            bf12_gemv_m1_16_kernel<1>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100
        );
        (void)cudaFuncSetAttribute(
            bf12_gemv_m1_16_kernel<2>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100
        );
        (void)cudaFuncSetAttribute(
            bf12_gemv_m1_16_kernel<3>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100
        );
        (void)cudaFuncSetAttribute(
            bf12_gemv_m1_16_kernel<4>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100
        );
        (void)cudaFuncSetAttribute(
            bf12_gemv_m1_16_kernel<8>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100
        );
        (void)cudaFuncSetAttribute(
            bf12_gemv_m1_16_kernel<16>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100
        );
        (void)cudaFuncSetAttribute(
            bf12_gemv_m1_16_fused_kernel<1>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100
        );
        (void)cudaFuncSetAttribute(
            bf12_gemv_m1_16_fused_kernel<2>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100
        );
        (void)cudaFuncSetAttribute(
            bf12_gemv_m1_16_fused_kernel<3>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100
        );
        (void)cudaFuncSetAttribute(
            bf12_gemv_m1_16_fused_kernel<4>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100
        );
        (void)cudaFuncSetAttribute(
            bf12_gemv_m1_16_fused_kernel<8>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100
        );
        (void)cudaFuncSetAttribute(
            bf12_gemv_m1_16_fused_kernel<16>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100
        );
        (void)cudaGetLastError();
        s_bf12_gemv_carveout_mask.fetch_or(dev_bit, std::memory_order_relaxed);
    }
#endif
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    const unsigned grid_x_16 = static_cast<unsigned>((N + kBf12TileN - 1) / kBf12TileN);
    const unsigned grid_x_8  = static_cast<unsigned>((N + kGemvRowsPerCta - 1) / kGemvRowsPerCta);
    const uint16_t* x_p = static_cast<const uint16_t*>(x_full_bf16);
    const uint16_t* rw_p = static_cast<const uint16_t*>(rms_weight_bf16);
    const uint8_t* pd_p = static_cast<const uint8_t*>(packed_dense);
    const int32_t* rp_p = static_cast<const int32_t*>(csr_row_ptr);
    const uint32_t* cv_p = static_cast<const uint32_t*>(csr_col_val);
    const uint16_t* b_p = static_cast<const uint16_t*>(bias_bf16);
    const uint16_t* res_p = static_cast<const uint16_t*>(residual_add_bf16);
    uint16_t* out_p = static_cast<uint16_t*>(out_bf16);
    float* out_f_p = static_cast<float*>(out_f32_optional);

    const bool use_fused = (
        rw_p != nullptr ||
        res_p != nullptr ||
        full_k != K ||
        slice_col_offset != 0
    );
    const int m_cap = (M <= 4) ? M : ((M <= 8) ? 8 : 16);
    if (!use_fused) {
        switch (m_cap) {
            case 1:
                bf12_gemv_m1_16_kernel<1><<<grid_x_16, kGemvThreads, 0, st>>>(
                    x_p, pd_p, rp_p, cv_p, b_p, out_p, out_f_p,
                    M, N, K, nnz, lut0, lut1, lut2, lut3, l2_prefetched_bytes
                );
                break;
            case 2:
                bf12_gemv_m1_16_kernel<2><<<grid_x_16, kGemvThreads, 0, st>>>(
                    x_p, pd_p, rp_p, cv_p, b_p, out_p, out_f_p,
                    M, N, K, nnz, lut0, lut1, lut2, lut3, l2_prefetched_bytes
                );
                break;
            case 3:
                bf12_gemv_m1_16_kernel<3><<<grid_x_16, kGemvThreads, 0, st>>>(
                    x_p, pd_p, rp_p, cv_p, b_p, out_p, out_f_p,
                    M, N, K, nnz, lut0, lut1, lut2, lut3, l2_prefetched_bytes
                );
                break;
            case 4:
                bf12_gemv_m1_16_kernel<4><<<grid_x_16, kGemvThreads, 0, st>>>(
                    x_p, pd_p, rp_p, cv_p, b_p, out_p, out_f_p,
                    M, N, K, nnz, lut0, lut1, lut2, lut3, l2_prefetched_bytes
                );
                break;
            case 8:
                bf12_gemv_m1_16_kernel<8><<<grid_x_16, kGemvThreads, 0, st>>>(
                    x_p, pd_p, rp_p, cv_p, b_p, out_p, out_f_p,
                    M, N, K, nnz, lut0, lut1, lut2, lut3, l2_prefetched_bytes
                );
                break;
            default:
                bf12_gemv_m1_16_kernel<16><<<grid_x_8, kGemvThreads, 0, st>>>(
                    x_p, pd_p, rp_p, cv_p, b_p, out_p, out_f_p,
                    M, N, K, nnz, lut0, lut1, lut2, lut3, l2_prefetched_bytes
                );
                break;
        }
    } else {
        switch (m_cap) {
            case 1:
                bf12_gemv_m1_16_fused_kernel<1><<<grid_x_16, kGemvThreads, 0, st>>>(
                    x_p, full_k, slice_col_offset, rw_p, rms_eps,
                    pd_p, rp_p, cv_p, b_p, res_p, out_p, out_f_p,
                    M, N, K, nnz, lut0, lut1, lut2, lut3, l2_prefetched_bytes
                );
                break;
            case 2:
                bf12_gemv_m1_16_fused_kernel<2><<<grid_x_16, kGemvThreads, 0, st>>>(
                    x_p, full_k, slice_col_offset, rw_p, rms_eps,
                    pd_p, rp_p, cv_p, b_p, res_p, out_p, out_f_p,
                    M, N, K, nnz, lut0, lut1, lut2, lut3, l2_prefetched_bytes
                );
                break;
            case 3:
                bf12_gemv_m1_16_fused_kernel<3><<<grid_x_16, kGemvThreads, 0, st>>>(
                    x_p, full_k, slice_col_offset, rw_p, rms_eps,
                    pd_p, rp_p, cv_p, b_p, res_p, out_p, out_f_p,
                    M, N, K, nnz, lut0, lut1, lut2, lut3, l2_prefetched_bytes
                );
                break;
            case 4:
                bf12_gemv_m1_16_fused_kernel<4><<<grid_x_16, kGemvThreads, 0, st>>>(
                    x_p, full_k, slice_col_offset, rw_p, rms_eps,
                    pd_p, rp_p, cv_p, b_p, res_p, out_p, out_f_p,
                    M, N, K, nnz, lut0, lut1, lut2, lut3, l2_prefetched_bytes
                );
                break;
            case 8:
                bf12_gemv_m1_16_fused_kernel<8><<<grid_x_16, kGemvThreads, 0, st>>>(
                    x_p, full_k, slice_col_offset, rw_p, rms_eps,
                    pd_p, rp_p, cv_p, b_p, res_p, out_p, out_f_p,
                    M, N, K, nnz, lut0, lut1, lut2, lut3, l2_prefetched_bytes
                );
                break;
            default:
                bf12_gemv_m1_16_fused_kernel<16><<<grid_x_8, kGemvThreads, 0, st>>>(
                    x_p, full_k, slice_col_offset, rw_p, rms_eps,
                    pd_p, rp_p, cv_p, b_p, res_p, out_p, out_f_p,
                    M, N, K, nnz, lut0, lut1, lut2, lut3, l2_prefetched_bytes
                );
                break;
        }
    }
    return static_cast<int>(cudaGetLastError());
#else
    (void)stream;
    host_gemv_m1_16_v4(
        static_cast<const uint16_t*>(x_full_bf16),
        full_k,
        slice_col_offset,
        static_cast<const uint16_t*>(rms_weight_bf16),
        rms_eps,
        static_cast<const uint8_t*>(packed_dense),
        static_cast<const int32_t*>(csr_row_ptr),
        static_cast<const uint32_t*>(csr_col_val),
        static_cast<const uint16_t*>(bias_bf16),
        static_cast<const uint16_t*>(residual_add_bf16),
        static_cast<uint16_t*>(out_bf16),
        static_cast<float*>(out_f32_optional),
        M,
        N,
        K,
        nnz,
        lut0,
        lut1,
        lut2,
        lut3,
        l2_prefetched_bytes
    );
    return 0;
#endif
}

extern "C" int bf12ug_gemv_m1_16(
    const void* x_bf16,
    const void* packed_dense,
    const void* csr_row_ptr,
    const void* csr_col_val,
    const void* bias_bf16,
    void* out_bf16,
    void* out_f32_optional,
    int M,
    int N,
    int K,
    int nnz,
    uint32_t lut0,
    uint32_t lut1,
    uint32_t lut2,
    uint32_t lut3,
    int stream_l2_evict,
    void* stream
) {
    const int l2_prefetched_bytes = (stream_l2_evict != 0) ? 0 : -1;
    return bf12ug_gemv_m1_16_v4(
        x_bf16,
        K,
        0,
        nullptr,
        1e-5f,
        packed_dense,
        csr_row_ptr,
        csr_col_val,
        bias_bf16,
        nullptr,
        out_bf16,
        out_f32_optional,
        M,
        N,
        K,
        nnz,
        lut0,
        lut1,
        lut2,
        lut3,
        l2_prefetched_bytes,
        stream
    );
}

#if BF12UG_HAS_CUDA_RUNTIME
namespace {

template <int M_CAP, bool FUSE_ROCE_DOORBELL, bool HAS_TAIL_BF16, bool HAS_FP8_KV>
void register_bf12_v5_carveout_one() {
#if defined(CUDART_VERSION)
    (void)cudaFuncSetAttribute(
        bf12_gemv_m1_16_v5_kernel<M_CAP, FUSE_ROCE_DOORBELL, HAS_TAIL_BF16, HAS_FP8_KV>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        100
    );
#endif
}

template <int M_CAP>
void register_bf12_v5_carveout_for_m() {
    register_bf12_v5_carveout_one<M_CAP, true,  false, false>();
    register_bf12_v5_carveout_one<M_CAP, false, true,  false>();
    register_bf12_v5_carveout_one<M_CAP, false, false, true>();
    register_bf12_v5_carveout_one<M_CAP, true,  true,  true>();
#if defined(CUDART_VERSION)
    (void)cudaFuncSetAttribute(
        bf12_gemv_m1_16_fused_v5_kernel<M_CAP, true>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        100
    );
#endif
}

void ensure_bf12_v5_carveout() {
#if defined(CUDART_VERSION)
    static std::atomic<uint32_t> s_bf12_v5_carveout_mask{0u};
    int dev = 0;
    cudaGetDevice(&dev);
    const uint32_t dev_bit = 1u << (static_cast<uint32_t>(dev) & 31u);
    if ((s_bf12_v5_carveout_mask.load(std::memory_order_relaxed) & dev_bit) == 0u) {
        register_bf12_v5_carveout_for_m<1>();
        register_bf12_v5_carveout_for_m<2>();
        register_bf12_v5_carveout_for_m<3>();
        register_bf12_v5_carveout_for_m<4>();
        register_bf12_v5_carveout_for_m<8>();
        register_bf12_v5_carveout_for_m<16>();
        (void)cudaGetLastError();
        s_bf12_v5_carveout_mask.fetch_or(dev_bit, std::memory_order_relaxed);
    }
#endif
}

template <int M_CAP>
int launch_bf12_gemv_v5_specialized(
    int total_grid_x,
    cudaStream_t st,
    bool has_roce,
    bool has_tail,
    bool has_fp8,
    const uint16_t* x_p,
    const uint8_t* pd_p,
    const int32_t* rp_p,
    const uint32_t* cv_p,
    const uint16_t* b_p,
    uint16_t* out_p,
    float* out_f_p,
    int M,
    int N,
    int K,
    int nnz,
    uint32_t lut0,
    uint32_t lut1,
    uint32_t lut2,
    uint32_t lut3,
    int l2_prefetched_bytes,
    int base_grid_x,
    const Bf12RoceDoorbellArgs& roce_v,
    const Bf12TailBf16Args& tail_v,
    const Bf12Fp8KvWriteArgs& fp8_v
) {
#if defined(__NVCC__) || defined(BF12UG_HAS_LAUNCH_EX)
    cudaLaunchAttribute attr_pdl = {};
    attr_pdl.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr_pdl.val.programmaticStreamSerializationAllowed = 1;

    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(static_cast<unsigned int>(total_grid_x), 1u, 1u);
    cfg.blockDim = dim3(static_cast<unsigned int>(kGemvThreads), 1u, 1u);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = st;
    if (has_roce && roce_v.enable_pdl != 0) {
        cfg.attrs = &attr_pdl;
        cfg.numAttrs = 1u;
    }

    if (has_roce && !has_tail && !has_fp8) {
        return static_cast<int>(cudaLaunchKernelEx(
            &cfg,
            bf12_gemv_m1_16_v5_kernel<M_CAP, true, false, false>,
            x_p, pd_p, rp_p, cv_p, b_p, out_p, out_f_p,
            M, N, K, nnz, lut0, lut1, lut2, lut3,
            l2_prefetched_bytes, base_grid_x, roce_v, tail_v, fp8_v
        ));
    }
    if (!has_roce && has_tail && !has_fp8) {
        return static_cast<int>(cudaLaunchKernelEx(
            &cfg,
            bf12_gemv_m1_16_v5_kernel<M_CAP, false, true, false>,
            x_p, pd_p, rp_p, cv_p, b_p, out_p, out_f_p,
            M, N, K, nnz, lut0, lut1, lut2, lut3,
            l2_prefetched_bytes, base_grid_x, roce_v, tail_v, fp8_v
        ));
    }
    if (!has_roce && !has_tail && has_fp8) {
        return static_cast<int>(cudaLaunchKernelEx(
            &cfg,
            bf12_gemv_m1_16_v5_kernel<M_CAP, false, false, true>,
            x_p, pd_p, rp_p, cv_p, b_p, out_p, out_f_p,
            M, N, K, nnz, lut0, lut1, lut2, lut3,
            l2_prefetched_bytes, base_grid_x, roce_v, tail_v, fp8_v
        ));
    }
    return static_cast<int>(cudaLaunchKernelEx(
        &cfg,
        bf12_gemv_m1_16_v5_kernel<M_CAP, true, true, true>,
        x_p, pd_p, rp_p, cv_p, b_p, out_p, out_f_p,
        M, N, K, nnz, lut0, lut1, lut2, lut3,
        l2_prefetched_bytes, base_grid_x, roce_v, tail_v, fp8_v
    ));
#else
    const unsigned gx = static_cast<unsigned>(total_grid_x);
    if (has_roce && !has_tail && !has_fp8) {
        auto kfn = bf12_gemv_m1_16_v5_kernel<M_CAP, true, false, false>;
        kfn<<<gx, kGemvThreads, 0, st>>>(
            x_p, pd_p, rp_p, cv_p, b_p, out_p, out_f_p,
            M, N, K, nnz, lut0, lut1, lut2, lut3,
            l2_prefetched_bytes, base_grid_x, roce_v, tail_v, fp8_v
        );
    } else if (!has_roce && has_tail && !has_fp8) {
        auto kfn = bf12_gemv_m1_16_v5_kernel<M_CAP, false, true, false>;
        kfn<<<gx, kGemvThreads, 0, st>>>(
            x_p, pd_p, rp_p, cv_p, b_p, out_p, out_f_p,
            M, N, K, nnz, lut0, lut1, lut2, lut3,
            l2_prefetched_bytes, base_grid_x, roce_v, tail_v, fp8_v
        );
    } else if (!has_roce && !has_tail && has_fp8) {
        auto kfn = bf12_gemv_m1_16_v5_kernel<M_CAP, false, false, true>;
        kfn<<<gx, kGemvThreads, 0, st>>>(
            x_p, pd_p, rp_p, cv_p, b_p, out_p, out_f_p,
            M, N, K, nnz, lut0, lut1, lut2, lut3,
            l2_prefetched_bytes, base_grid_x, roce_v, tail_v, fp8_v
        );
    } else {
        auto kfn = bf12_gemv_m1_16_v5_kernel<M_CAP, true, true, true>;
        kfn<<<gx, kGemvThreads, 0, st>>>(
            x_p, pd_p, rp_p, cv_p, b_p, out_p, out_f_p,
            M, N, K, nnz, lut0, lut1, lut2, lut3,
            l2_prefetched_bytes, base_grid_x, roce_v, tail_v, fp8_v
        );
    }
    return static_cast<int>(cudaGetLastError());
#endif
}

template <int M_CAP>
int launch_bf12_gemv_fused_v5_specialized(
    int base_grid_x,
    cudaStream_t st,
    const uint16_t* x_p,
    int full_k,
    int slice_col_offset,
    const uint16_t* rw_p,
    float rms_eps,
    const uint8_t* pd_p,
    const int32_t* rp_p,
    const uint32_t* cv_p,
    const uint16_t* b_p,
    const uint16_t* res_p,
    uint16_t* out_p,
    float* out_f_p,
    int M,
    int N,
    int K,
    int nnz,
    uint32_t lut0,
    uint32_t lut1,
    uint32_t lut2,
    uint32_t lut3,
    int l2_prefetched_bytes,
    const Bf12RoceDoorbellArgs& roce_v
) {
#if defined(__NVCC__) || defined(BF12UG_HAS_LAUNCH_EX)
    cudaLaunchAttribute attr_pdl = {};
    attr_pdl.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr_pdl.val.programmaticStreamSerializationAllowed = 1;

    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(static_cast<unsigned int>(base_grid_x), 1u, 1u);
    cfg.blockDim = dim3(static_cast<unsigned int>(kGemvThreads), 1u, 1u);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = st;
    if (roce_v.enable_pdl != 0) {
        cfg.attrs = &attr_pdl;
        cfg.numAttrs = 1u;
    }
    return static_cast<int>(cudaLaunchKernelEx(
        &cfg, bf12_gemv_m1_16_fused_v5_kernel<M_CAP, true>,
        x_p, full_k, slice_col_offset, rw_p, rms_eps,
        pd_p, rp_p, cv_p, b_p, res_p, out_p, out_f_p,
        M, N, K, nnz, lut0, lut1, lut2, lut3, l2_prefetched_bytes, roce_v
    ));
#else
    const unsigned gx = static_cast<unsigned>(base_grid_x);
    auto kfn = bf12_gemv_m1_16_fused_v5_kernel<M_CAP, true>;
    kfn<<<gx, kGemvThreads, 0, st>>>(
        x_p, full_k, slice_col_offset, rw_p, rms_eps,
        pd_p, rp_p, cv_p, b_p, res_p, out_p, out_f_p,
        M, N, K, nnz, lut0, lut1, lut2, lut3, l2_prefetched_bytes, roce_v
    );
    return static_cast<int>(cudaGetLastError());
#endif
}

template <int M_CAP>
void register_bf12_v6_gemv_carveout_for_m() {
#if defined(CUDART_VERSION)
    (void)cudaFuncSetAttribute(
        bf12_gemv_m1_16_v6_kernel<M_CAP, false>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        100
    );
    (void)cudaFuncSetAttribute(
        bf12_gemv_m1_16_v6_kernel<M_CAP, true>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        100
    );
#endif
}

void ensure_bf12_v6_gemv_carveout() {
#if defined(CUDART_VERSION)
    static std::atomic<uint32_t> s_bf12_v6_carveout_mask{0u};
    int dev = 0;
    cudaGetDevice(&dev);
    const uint32_t dev_bit = 1u << (static_cast<uint32_t>(dev) & 31u);
    if ((s_bf12_v6_carveout_mask.load(std::memory_order_relaxed) & dev_bit) == 0u) {
        register_bf12_v6_gemv_carveout_for_m<1>();
        register_bf12_v6_gemv_carveout_for_m<2>();
        register_bf12_v6_gemv_carveout_for_m<3>();
        register_bf12_v6_gemv_carveout_for_m<4>();
        register_bf12_v6_gemv_carveout_for_m<8>();
        register_bf12_v6_gemv_carveout_for_m<16>();
        (void)cudaGetLastError();
        s_bf12_v6_carveout_mask.fetch_or(dev_bit, std::memory_order_relaxed);
    }
#endif
}

template <int M_CAP>
int launch_bf12_gemv_v6_specialized(
    int base_grid_x,
    cudaStream_t st,
    bool has_roce,
    const uint16_t* x_p,
    int full_k,
    int slice_col_offset,
    const uint16_t* rw_p,
    float rms_eps,
    const uint8_t* pd_p,
    const int32_t* rp_p,
    const uint32_t* cv_p,
    const uint16_t* b_p,
    const uint16_t* res_p,
    uint16_t* out_p,
    float* out_f_p,
    int M,
    int N,
    int K,
    int nnz,
    uint32_t lut0,
    uint32_t lut1,
    uint32_t lut2,
    uint32_t lut3,
    int l2_prefetched_bytes,
    float relu2_clamp_scale,
    const Bf12RoceDoorbellArgs& roce_v
) {
#if defined(__NVCC__) || defined(BF12UG_HAS_LAUNCH_EX)
    cudaLaunchAttribute attr_pdl = {};
    attr_pdl.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr_pdl.val.programmaticStreamSerializationAllowed = 1;

    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(static_cast<unsigned int>(base_grid_x), 1u, 1u);
    cfg.blockDim = dim3(static_cast<unsigned int>(kGemvThreads), 1u, 1u);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = st;
    if (has_roce && roce_v.enable_pdl != 0) {
        cfg.attrs = &attr_pdl;
        cfg.numAttrs = 1u;
    }
    if (has_roce) {
        return static_cast<int>(cudaLaunchKernelEx(
            &cfg, bf12_gemv_m1_16_v6_kernel<M_CAP, true>,
            x_p, full_k, slice_col_offset, rw_p, rms_eps,
            pd_p, rp_p, cv_p, b_p, res_p, out_p, out_f_p,
            M, N, K, nnz, lut0, lut1, lut2, lut3,
            l2_prefetched_bytes, relu2_clamp_scale, roce_v
        ));
    }
    return static_cast<int>(cudaLaunchKernelEx(
        &cfg, bf12_gemv_m1_16_v6_kernel<M_CAP, false>,
        x_p, full_k, slice_col_offset, rw_p, rms_eps,
        pd_p, rp_p, cv_p, b_p, res_p, out_p, out_f_p,
        M, N, K, nnz, lut0, lut1, lut2, lut3,
        l2_prefetched_bytes, relu2_clamp_scale, roce_v
    ));
#else
    const unsigned gx = static_cast<unsigned>(base_grid_x);
    if (has_roce) {
        auto kfn = bf12_gemv_m1_16_v6_kernel<M_CAP, true>;
        kfn<<<gx, kGemvThreads, 0, st>>>(
            x_p, full_k, slice_col_offset, rw_p, rms_eps,
            pd_p, rp_p, cv_p, b_p, res_p, out_p, out_f_p,
            M, N, K, nnz, lut0, lut1, lut2, lut3,
            l2_prefetched_bytes, relu2_clamp_scale, roce_v
        );
    } else {
        auto kfn = bf12_gemv_m1_16_v6_kernel<M_CAP, false>;
        kfn<<<gx, kGemvThreads, 0, st>>>(
            x_p, full_k, slice_col_offset, rw_p, rms_eps,
            pd_p, rp_p, cv_p, b_p, res_p, out_p, out_f_p,
            M, N, K, nnz, lut0, lut1, lut2, lut3,
            l2_prefetched_bytes, relu2_clamp_scale, roce_v
        );
    }
    return static_cast<int>(cudaGetLastError());
#endif
}

}  // namespace
#endif  // BF12UG_HAS_CUDA_RUNTIME

extern "C" int bf12ug_gemv_m1_16_v5(
    const void* x_bf16,
    const void* packed_dense,
    const void* csr_row_ptr,
    const void* csr_col_val,
    const void* bias_bf16,
    void* out_bf16,
    void* out_f32_optional,
    int M,
    int N,
    int K,
    int nnz,
    uint32_t lut0,
    uint32_t lut1,
    uint32_t lut2,
    uint32_t lut3,
    int l2_prefetched_bytes,
    const Bf12RoceDoorbellArgs* roce_args,
    const Bf12TailBf16Args* tail_args,
    const Bf12Fp8KvWriteArgs* fp8_kv_args,
    void* stream
) {
    const bool has_roce = (roce_args != nullptr);
    const bool has_tail = (tail_args != nullptr && tail_args->tail_n_rows > 0);
    const bool has_fp8  = (fp8_kv_args != nullptr);

    if (!has_roce && !has_tail && !has_fp8) {
        return bf12ug_gemv_m1_16_v4(
            x_bf16, K, 0, nullptr, 1e-5f,
            packed_dense, csr_row_ptr, csr_col_val, bias_bf16, nullptr,
            out_bf16, out_f32_optional,
            M, N, K, nnz, lut0, lut1, lut2, lut3,
            l2_prefetched_bytes, stream
        );
    }

    if (M == 0) return 0;
    if (x_bf16 == nullptr || packed_dense == nullptr) return -1;
    if (!has_roce && out_bf16 == nullptr && out_f32_optional == nullptr) return -1;
    if (has_fp8 && out_bf16 == nullptr) return -1;
    if (M < 0 || M > 16 || N <= 0 || K <= 0 ||
        (N % kBf12TileN) != 0 || (K % kBf12ChunkK) != 0 || K > kBf12MaxIndex) {
        return -2;
    }
    if (nnz < 0 || (nnz > 0 && (csr_row_ptr == nullptr || csr_col_val == nullptr))) {
        return -3;
    }
    if (has_roce) {
        const int64_t nbytes64 = static_cast<int64_t>(M) * static_cast<int64_t>(N) * 2ll;
        if (roce_args->counters == nullptr || roce_args->slot_bytes <= 0 ||
            nbytes64 > roce_args->slot_bytes) {
            return -6;
        }
    }
    if (has_tail) {
        if (tail_args->tail_w_bf16 == nullptr || tail_args->tail_out_f32 == nullptr ||
            tail_args->tail_n_rows <= 0) {
            return -7;
        }
    }
    if (has_fp8) {
        const int kv_off = (fp8_kv_args->kv_row_offset > 0) ? fp8_kv_args->kv_row_offset : (N - 512);
        if (fp8_kv_args->kv_cache == nullptr || fp8_kv_args->slot_mapping == nullptr ||
            fp8_kv_args->group_counters == nullptr || fp8_kv_args->block_size <= 0 ||
            fp8_kv_args->block_stride_bytes < static_cast<int64_t>(fp8_kv_args->block_size) * kBf12Fp8MqaRowBytes ||
            kv_off < 0 || kv_off + 512 > N || (kv_off % kBf12Fp8MqaGroupCols) != 0 ||
            !std::isfinite(fp8_kv_args->amax_floor) || fp8_kv_args->amax_floor < 0.0f) {
            return -8;
        }
    }

    const int base_grid_x = (M <= 8)
        ? ((N + kBf12TileN - 1) / kBf12TileN)
        : ((N + kGemvRowsPerCta - 1) / kGemvRowsPerCta);
    const int tail_ctas = has_tail
        ? ((tail_args->tail_n_rows + kGemvRowsPerCta - 1) / kGemvRowsPerCta)
        : 0;
    const int total_grid_x = base_grid_x + tail_ctas;

#if BF12UG_HAS_CUDA_RUNTIME
    ensure_bf12_v5_carveout();
    Bf12RoceDoorbellArgs roce_v{};
    if (has_roce) roce_v = *roce_args;
    Bf12TailBf16Args tail_v{};
    if (has_tail) tail_v = *tail_args;
    Bf12Fp8KvWriteArgs fp8_v{};
    if (has_fp8) fp8_v = *fp8_kv_args;

    cudaStream_t st = static_cast<cudaStream_t>(stream);
    const uint16_t* x_p = static_cast<const uint16_t*>(x_bf16);
    const uint8_t* pd_p = static_cast<const uint8_t*>(packed_dense);
    const int32_t* rp_p = static_cast<const int32_t*>(csr_row_ptr);
    const uint32_t* cv_p = static_cast<const uint32_t*>(csr_col_val);
    const uint16_t* b_p = static_cast<const uint16_t*>(bias_bf16);
    uint16_t* out_p = static_cast<uint16_t*>(out_bf16);
    float* out_f_p = static_cast<float*>(out_f32_optional);

    const int m_cap = (M <= 4) ? M : ((M <= 8) ? 8 : 16);
    switch (m_cap) {
        case 1:
            return launch_bf12_gemv_v5_specialized<1>(
                total_grid_x, st, has_roce, has_tail, has_fp8,
                x_p, pd_p, rp_p, cv_p, b_p, out_p, out_f_p,
                M, N, K, nnz, lut0, lut1, lut2, lut3,
                l2_prefetched_bytes, base_grid_x, roce_v, tail_v, fp8_v
            );
        case 2:
            return launch_bf12_gemv_v5_specialized<2>(
                total_grid_x, st, has_roce, has_tail, has_fp8,
                x_p, pd_p, rp_p, cv_p, b_p, out_p, out_f_p,
                M, N, K, nnz, lut0, lut1, lut2, lut3,
                l2_prefetched_bytes, base_grid_x, roce_v, tail_v, fp8_v
            );
        case 3:
            return launch_bf12_gemv_v5_specialized<3>(
                total_grid_x, st, has_roce, has_tail, has_fp8,
                x_p, pd_p, rp_p, cv_p, b_p, out_p, out_f_p,
                M, N, K, nnz, lut0, lut1, lut2, lut3,
                l2_prefetched_bytes, base_grid_x, roce_v, tail_v, fp8_v
            );
        case 4:
            return launch_bf12_gemv_v5_specialized<4>(
                total_grid_x, st, has_roce, has_tail, has_fp8,
                x_p, pd_p, rp_p, cv_p, b_p, out_p, out_f_p,
                M, N, K, nnz, lut0, lut1, lut2, lut3,
                l2_prefetched_bytes, base_grid_x, roce_v, tail_v, fp8_v
            );
        case 8:
            return launch_bf12_gemv_v5_specialized<8>(
                total_grid_x, st, has_roce, has_tail, has_fp8,
                x_p, pd_p, rp_p, cv_p, b_p, out_p, out_f_p,
                M, N, K, nnz, lut0, lut1, lut2, lut3,
                l2_prefetched_bytes, base_grid_x, roce_v, tail_v, fp8_v
            );
        default:
            return launch_bf12_gemv_v5_specialized<16>(
                total_grid_x, st, has_roce, has_tail, has_fp8,
                x_p, pd_p, rp_p, cv_p, b_p, out_p, out_f_p,
                M, N, K, nnz, lut0, lut1, lut2, lut3,
                l2_prefetched_bytes, base_grid_x, roce_v, tail_v, fp8_v
            );
    }
#else
    (void)stream;
    (void)total_grid_x;
    uint16_t* out_p = static_cast<uint16_t*>(out_bf16);
    const bool need_temp_bf16 = has_roce && (roce_args->also_write_out_bf16 == 0 || out_p == nullptr);
    uint16_t* tmp_buf = nullptr;
    if (need_temp_bf16) {
        tmp_buf = new uint16_t[static_cast<size_t>(M) * static_cast<size_t>(N)]();
    }
    uint16_t* target_bf16 = need_temp_bf16 ? tmp_buf : out_p;

    host_gemv_m1_16_v4(
        static_cast<const uint16_t*>(x_bf16),
        K,
        0,
        nullptr,
        1e-5f,
        static_cast<const uint8_t*>(packed_dense),
        static_cast<const int32_t*>(csr_row_ptr),
        static_cast<const uint32_t*>(csr_col_val),
        static_cast<const uint16_t*>(bias_bf16),
        nullptr,
        target_bf16,
        static_cast<float*>(out_f32_optional),
        M,
        N,
        K,
        nnz,
        lut0,
        lut1,
        lut2,
        lut3,
        l2_prefetched_bytes
    );

    if (has_tail) {
        host_bf12_tail_bf16_sim(
            static_cast<const uint16_t*>(x_bf16),
            M,
            K,
            *tail_args
        );
    }
    if (has_fp8) {
        host_bf12_fp8_kv_epilogue_sim(
            target_bf16,
            M,
            N,
            *fp8_kv_args
        );
    }
    if (has_roce) {
        host_bf12_roce_stage_doorbell_sim(
            target_bf16,
            M,
            N,
            base_grid_x,
            *roce_args
        );
    }
    delete[] tmp_buf;
    return 0;
#endif
}

extern "C" int bf12ug_gemv_m1_16_fused_v5(
    const void* x_full_bf16,
    int full_k,
    int slice_col_offset,
    const void* rms_weight_bf16,
    float rms_eps,
    const void* packed_dense,
    const void* csr_row_ptr,
    const void* csr_col_val,
    const void* bias_bf16,
    const void* residual_add_bf16,
    void* out_bf16,
    void* out_f32_optional,
    int M,
    int N,
    int K,
    int nnz,
    uint32_t lut0,
    uint32_t lut1,
    uint32_t lut2,
    uint32_t lut3,
    int l2_prefetched_bytes,
    const Bf12RoceDoorbellArgs* roce_args,
    void* stream
) {
    if (roce_args == nullptr) {
        return bf12ug_gemv_m1_16_v4(
            x_full_bf16, full_k, slice_col_offset, rms_weight_bf16, rms_eps,
            packed_dense, csr_row_ptr, csr_col_val, bias_bf16, residual_add_bf16,
            out_bf16, out_f32_optional,
            M, N, K, nnz, lut0, lut1, lut2, lut3,
            l2_prefetched_bytes, stream
        );
    }

    if (M == 0) return 0;
    if (x_full_bf16 == nullptr || packed_dense == nullptr) return -1;
    if (M < 0 || M > 16 || N <= 0 || K <= 0 ||
        (N % kBf12TileN) != 0 || (K % kBf12ChunkK) != 0 || K > kBf12MaxIndex) {
        return -2;
    }
    if (nnz < 0 || (nnz > 0 && (csr_row_ptr == nullptr || csr_col_val == nullptr))) {
        return -3;
    }
    if (full_k < K || slice_col_offset < 0 || slice_col_offset + K > full_k) {
        return -4;
    }
    if (rms_weight_bf16 != nullptr && (!std::isfinite(rms_eps) || rms_eps < 0.0f)) {
        return -5;
    }
    const int64_t nbytes64 = static_cast<int64_t>(M) * static_cast<int64_t>(N) * 2ll;
    if (roce_args->counters == nullptr || roce_args->slot_bytes <= 0 ||
        nbytes64 > roce_args->slot_bytes) {
        return -6;
    }

    const int base_grid_x = (M <= 8)
        ? ((N + kBf12TileN - 1) / kBf12TileN)
        : ((N + kGemvRowsPerCta - 1) / kGemvRowsPerCta);

#if BF12UG_HAS_CUDA_RUNTIME
    ensure_bf12_v5_carveout();
    const Bf12RoceDoorbellArgs roce_v = *roce_args;
    cudaStream_t st = static_cast<cudaStream_t>(stream);

    const uint16_t* x_p = static_cast<const uint16_t*>(x_full_bf16);
    const uint16_t* rw_p = static_cast<const uint16_t*>(rms_weight_bf16);
    const uint8_t* pd_p = static_cast<const uint8_t*>(packed_dense);
    const int32_t* rp_p = static_cast<const int32_t*>(csr_row_ptr);
    const uint32_t* cv_p = static_cast<const uint32_t*>(csr_col_val);
    const uint16_t* b_p = static_cast<const uint16_t*>(bias_bf16);
    const uint16_t* res_p = static_cast<const uint16_t*>(residual_add_bf16);
    uint16_t* out_p = static_cast<uint16_t*>(out_bf16);
    float* out_f_p = static_cast<float*>(out_f32_optional);

    const int m_cap = (M <= 4) ? M : ((M <= 8) ? 8 : 16);
    switch (m_cap) {
        case 1:
            return launch_bf12_gemv_fused_v5_specialized<1>(
                base_grid_x, st, x_p, full_k, slice_col_offset, rw_p, rms_eps,
                pd_p, rp_p, cv_p, b_p, res_p, out_p, out_f_p,
                M, N, K, nnz, lut0, lut1, lut2, lut3, l2_prefetched_bytes, roce_v
            );
        case 2:
            return launch_bf12_gemv_fused_v5_specialized<2>(
                base_grid_x, st, x_p, full_k, slice_col_offset, rw_p, rms_eps,
                pd_p, rp_p, cv_p, b_p, res_p, out_p, out_f_p,
                M, N, K, nnz, lut0, lut1, lut2, lut3, l2_prefetched_bytes, roce_v
            );
        case 3:
            return launch_bf12_gemv_fused_v5_specialized<3>(
                base_grid_x, st, x_p, full_k, slice_col_offset, rw_p, rms_eps,
                pd_p, rp_p, cv_p, b_p, res_p, out_p, out_f_p,
                M, N, K, nnz, lut0, lut1, lut2, lut3, l2_prefetched_bytes, roce_v
            );
        case 4:
            return launch_bf12_gemv_fused_v5_specialized<4>(
                base_grid_x, st, x_p, full_k, slice_col_offset, rw_p, rms_eps,
                pd_p, rp_p, cv_p, b_p, res_p, out_p, out_f_p,
                M, N, K, nnz, lut0, lut1, lut2, lut3, l2_prefetched_bytes, roce_v
            );
        case 8:
            return launch_bf12_gemv_fused_v5_specialized<8>(
                base_grid_x, st, x_p, full_k, slice_col_offset, rw_p, rms_eps,
                pd_p, rp_p, cv_p, b_p, res_p, out_p, out_f_p,
                M, N, K, nnz, lut0, lut1, lut2, lut3, l2_prefetched_bytes, roce_v
            );
        default:
            return launch_bf12_gemv_fused_v5_specialized<16>(
                base_grid_x, st, x_p, full_k, slice_col_offset, rw_p, rms_eps,
                pd_p, rp_p, cv_p, b_p, res_p, out_p, out_f_p,
                M, N, K, nnz, lut0, lut1, lut2, lut3, l2_prefetched_bytes, roce_v
            );
    }
#else
    (void)stream;
    uint16_t* out_p = static_cast<uint16_t*>(out_bf16);
    const bool need_temp_bf16 = (roce_args->also_write_out_bf16 == 0 || out_p == nullptr);
    uint16_t* tmp_buf = nullptr;
    if (need_temp_bf16) {
        tmp_buf = new uint16_t[static_cast<size_t>(M) * static_cast<size_t>(N)]();
    }
    uint16_t* target_bf16 = need_temp_bf16 ? tmp_buf : out_p;

    host_gemv_m1_16_v4(
        static_cast<const uint16_t*>(x_full_bf16),
        full_k,
        slice_col_offset,
        static_cast<const uint16_t*>(rms_weight_bf16),
        rms_eps,
        static_cast<const uint8_t*>(packed_dense),
        static_cast<const int32_t*>(csr_row_ptr),
        static_cast<const uint32_t*>(csr_col_val),
        static_cast<const uint16_t*>(bias_bf16),
        static_cast<const uint16_t*>(residual_add_bf16),
        target_bf16,
        static_cast<float*>(out_f32_optional),
        M,
        N,
        K,
        nnz,
        lut0,
        lut1,
        lut2,
        lut3,
        l2_prefetched_bytes
    );

    host_bf12_roce_stage_doorbell_sim(
        target_bf16,
        M,
        N,
        base_grid_x,
        *roce_args
    );
    delete[] tmp_buf;
    return 0;
#endif
}

extern "C" int bf12ug_gemv_m1_16_tail_bf16_v5(
    const void* x_bf16,
    const void* packed_dense,
    const void* csr_row_ptr,
    const void* csr_col_val,
    const void* bias_bf16,
    void* out_bf16,
    void* out_f32_optional,
    int M,
    int N,
    int K,
    int nnz,
    uint32_t lut0,
    uint32_t lut1,
    uint32_t lut2,
    uint32_t lut3,
    int l2_prefetched_bytes,
    const void* tail_w_bf16,
    void* tail_out_f32,
    int tail_n_rows,
    int tail_valid_heads,
    void* stream
) {
    Bf12TailBf16Args tail_args{};
    tail_args.tail_w_bf16 = static_cast<const uint16_t*>(tail_w_bf16);
    tail_args.tail_out_f32 = static_cast<float*>(tail_out_f32);
    tail_args.tail_out_stride = static_cast<int64_t>(tail_n_rows);
    tail_args.tail_n_rows = tail_n_rows;
    tail_args.tail_valid_heads = tail_valid_heads;
    tail_args.tail_num_householder = 3;
    return bf12ug_gemv_m1_16_v5(
        x_bf16, packed_dense, csr_row_ptr, csr_col_val, bias_bf16,
        out_bf16, out_f32_optional,
        M, N, K, nnz, lut0, lut1, lut2, lut3, l2_prefetched_bytes,
        nullptr, (tail_n_rows > 0) ? &tail_args : nullptr, nullptr, stream
    );
}

extern "C" int bf12ug_gemv_m1_16_fp8_kv_v5(
    const void* x_bf16,
    const void* packed_dense,
    const void* csr_row_ptr,
    const void* csr_col_val,
    const void* bias_bf16,
    void* out_bf16,
    void* out_f32_optional,
    int M,
    int N,
    int K,
    int nnz,
    uint32_t lut0,
    uint32_t lut1,
    uint32_t lut2,
    uint32_t lut3,
    int l2_prefetched_bytes,
    void* kv_cache,
    int64_t block_stride_bytes,
    int block_size,
    int max_blocks,
    const void* slot_mapping,
    int slot_is_i64,
    void* group_counters,
    float amax_floor,
    void* stream
) {
    Bf12Fp8KvWriteArgs fp8_args{};
    fp8_args.kv_cache = static_cast<uint8_t*>(kv_cache);
    fp8_args.slot_mapping = slot_mapping;
    fp8_args.group_counters = static_cast<uint32_t*>(group_counters);
    fp8_args.block_stride_bytes = block_stride_bytes;
    fp8_args.block_size = block_size;
    fp8_args.max_blocks = max_blocks;
    fp8_args.slot_is_i64 = slot_is_i64;
    fp8_args.kv_row_offset = N - 512;
    fp8_args.amax_floor = amax_floor;
    return bf12ug_gemv_m1_16_v5(
        x_bf16, packed_dense, csr_row_ptr, csr_col_val, bias_bf16,
        out_bf16, out_f32_optional,
        M, N, K, nnz, lut0, lut1, lut2, lut3, l2_prefetched_bytes,
        nullptr, nullptr, (kv_cache != nullptr) ? &fp8_args : nullptr, stream
    );
}

extern "C" int bf12ug_gemv_m1_16_v6(
    const void* x_full_bf16,
    int full_k,
    int slice_col_offset,
    const void* rms_weight_bf16,
    float rms_eps,
    const void* packed_dense,
    const void* csr_row_ptr,
    const void* csr_col_val,
    const void* bias_bf16,
    const void* residual_add_bf16,
    void* out_bf16,
    void* out_f32_optional,
    int M,
    int N,
    int K,
    int nnz,
    uint32_t lut0,
    uint32_t lut1,
    uint32_t lut2,
    uint32_t lut3,
    int l2_prefetched_bytes,
    float relu2_clamp_scale,
    const Bf12RoceDoorbellArgs* roce_args,
    void* stream
) {
    if (!std::isfinite(relu2_clamp_scale)) {
        return -9;
    }
    if (!(relu2_clamp_scale > 0.0f)) {
        return bf12ug_gemv_m1_16_fused_v5(
            x_full_bf16, full_k, slice_col_offset, rms_weight_bf16, rms_eps,
            packed_dense, csr_row_ptr, csr_col_val, bias_bf16, residual_add_bf16,
            out_bf16, out_f32_optional,
            M, N, K, nnz, lut0, lut1, lut2, lut3,
            l2_prefetched_bytes, roce_args, stream
        );
    }

    const bool has_roce = (roce_args != nullptr);
    if (M == 0) return 0;
    if (x_full_bf16 == nullptr || packed_dense == nullptr) return -1;
    if (!has_roce && out_bf16 == nullptr && out_f32_optional == nullptr) return -1;
    if (M < 0 || M > 16 || N <= 0 || K <= 0 ||
        (N % kBf12TileN) != 0 || (K % kBf12ChunkK) != 0 || K > kBf12MaxIndex) {
        return -2;
    }
    if (nnz < 0 || (nnz > 0 && (csr_row_ptr == nullptr || csr_col_val == nullptr))) {
        return -3;
    }
    if (full_k < K || slice_col_offset < 0 || slice_col_offset + K > full_k) {
        return -4;
    }
    if (rms_weight_bf16 != nullptr && (!std::isfinite(rms_eps) || rms_eps < 0.0f)) {
        return -5;
    }
    if (has_roce) {
        const int64_t nbytes64 = static_cast<int64_t>(M) * static_cast<int64_t>(N) * 2ll;
        if (roce_args->counters == nullptr || roce_args->slot_bytes <= 0 ||
            nbytes64 > roce_args->slot_bytes) {
            return -6;
        }
    }

    const int base_grid_x = (M <= 8)
        ? ((N + kBf12TileN - 1) / kBf12TileN)
        : ((N + kGemvRowsPerCta - 1) / kGemvRowsPerCta);

#if BF12UG_HAS_CUDA_RUNTIME
    ensure_bf12_v6_gemv_carveout();
    Bf12RoceDoorbellArgs roce_v{};
    if (has_roce) roce_v = *roce_args;
    cudaStream_t st = static_cast<cudaStream_t>(stream);

    const uint16_t* x_p = static_cast<const uint16_t*>(x_full_bf16);
    const uint16_t* rw_p = static_cast<const uint16_t*>(rms_weight_bf16);
    const uint8_t* pd_p = static_cast<const uint8_t*>(packed_dense);
    const int32_t* rp_p = static_cast<const int32_t*>(csr_row_ptr);
    const uint32_t* cv_p = static_cast<const uint32_t*>(csr_col_val);
    const uint16_t* b_p = static_cast<const uint16_t*>(bias_bf16);
    const uint16_t* res_p = static_cast<const uint16_t*>(residual_add_bf16);
    uint16_t* out_p = static_cast<uint16_t*>(out_bf16);
    float* out_f_p = static_cast<float*>(out_f32_optional);

    const int m_cap = (M <= 4) ? M : ((M <= 8) ? 8 : 16);
    switch (m_cap) {
        case 1:
            return launch_bf12_gemv_v6_specialized<1>(
                base_grid_x, st, has_roce, x_p, full_k, slice_col_offset, rw_p, rms_eps,
                pd_p, rp_p, cv_p, b_p, res_p, out_p, out_f_p,
                M, N, K, nnz, lut0, lut1, lut2, lut3, l2_prefetched_bytes, relu2_clamp_scale, roce_v
            );
        case 2:
            return launch_bf12_gemv_v6_specialized<2>(
                base_grid_x, st, has_roce, x_p, full_k, slice_col_offset, rw_p, rms_eps,
                pd_p, rp_p, cv_p, b_p, res_p, out_p, out_f_p,
                M, N, K, nnz, lut0, lut1, lut2, lut3, l2_prefetched_bytes, relu2_clamp_scale, roce_v
            );
        case 3:
            return launch_bf12_gemv_v6_specialized<3>(
                base_grid_x, st, has_roce, x_p, full_k, slice_col_offset, rw_p, rms_eps,
                pd_p, rp_p, cv_p, b_p, res_p, out_p, out_f_p,
                M, N, K, nnz, lut0, lut1, lut2, lut3, l2_prefetched_bytes, relu2_clamp_scale, roce_v
            );
        case 4:
            return launch_bf12_gemv_v6_specialized<4>(
                base_grid_x, st, has_roce, x_p, full_k, slice_col_offset, rw_p, rms_eps,
                pd_p, rp_p, cv_p, b_p, res_p, out_p, out_f_p,
                M, N, K, nnz, lut0, lut1, lut2, lut3, l2_prefetched_bytes, relu2_clamp_scale, roce_v
            );
        case 8:
            return launch_bf12_gemv_v6_specialized<8>(
                base_grid_x, st, has_roce, x_p, full_k, slice_col_offset, rw_p, rms_eps,
                pd_p, rp_p, cv_p, b_p, res_p, out_p, out_f_p,
                M, N, K, nnz, lut0, lut1, lut2, lut3, l2_prefetched_bytes, relu2_clamp_scale, roce_v
            );
        default:
            return launch_bf12_gemv_v6_specialized<16>(
                base_grid_x, st, has_roce, x_p, full_k, slice_col_offset, rw_p, rms_eps,
                pd_p, rp_p, cv_p, b_p, res_p, out_p, out_f_p,
                M, N, K, nnz, lut0, lut1, lut2, lut3, l2_prefetched_bytes, relu2_clamp_scale, roce_v
            );
    }
#else
    (void)stream;
    uint16_t* out_p = static_cast<uint16_t*>(out_bf16);
    const bool need_temp_bf16 =
        (out_p == nullptr) || (has_roce && roce_args->also_write_out_bf16 == 0);
    uint16_t* tmp_buf = nullptr;
    if (need_temp_bf16) {
        tmp_buf = new uint16_t[static_cast<size_t>(M) * static_cast<size_t>(N)]();
    }
    uint16_t* target_bf16 = need_temp_bf16 ? tmp_buf : out_p;

    host_gemv_m1_16_v4(
        static_cast<const uint16_t*>(x_full_bf16),
        full_k,
        slice_col_offset,
        static_cast<const uint16_t*>(rms_weight_bf16),
        rms_eps,
        static_cast<const uint8_t*>(packed_dense),
        static_cast<const int32_t*>(csr_row_ptr),
        static_cast<const uint32_t*>(csr_col_val),
        static_cast<const uint16_t*>(bias_bf16),
        static_cast<const uint16_t*>(residual_add_bf16),
        target_bf16,
        static_cast<float*>(out_f32_optional),
        M,
        N,
        K,
        nnz,
        lut0,
        lut1,
        lut2,
        lut3,
        l2_prefetched_bytes
    );
    host_apply_relu2_inplace_on_outputs(
        target_bf16,
        static_cast<float*>(out_f32_optional),
        M,
        N,
        relu2_clamp_scale
    );
    if (has_roce) {
        host_bf12_roce_stage_doorbell_sim(
            target_bf16,
            M,
            N,
            base_grid_x,
            *roce_args
        );
    }
    delete[] tmp_buf;
    return 0;
#endif
}

#if !BF12UG_HAS_CUDA_RUNTIME
extern "C" void bf12ug_host_last_tc_tma_stats(
    int64_t* tma_g2s_calls,
    int64_t* tma_g2s_bytes,
    int64_t* tma_evict_first_bytes,
    int64_t* mbar_waits,
    int64_t* roce_ctas
) {
    if (tma_g2s_calls != nullptr) *tma_g2s_calls = g_host_last_tc_tma_g2s_calls;
    if (tma_g2s_bytes != nullptr) *tma_g2s_bytes = g_host_last_tc_tma_g2s_bytes;
    if (tma_evict_first_bytes != nullptr) *tma_evict_first_bytes = g_host_last_tc_tma_evict_first_bytes;
    if (mbar_waits != nullptr) *mbar_waits = g_host_last_tc_mbar_waits;
    if (roce_ctas != nullptr) *roce_ctas = g_host_last_tc_roce_ctas;
}

extern "C" void bf12ug_host_set_f32_tap(float* tap) {
    g_host_f32_tap = tap;
}

extern "C" void bf12ug_host_last_gemv_stats(
    int64_t* exp_sector_bytes,
    int64_t* weight_sector_bytes,
    int64_t* sx_u2_loads,
    int64_t* cta_count
) {
    if (exp_sector_bytes != nullptr) *exp_sector_bytes = g_host_last_gemv_exp_sector_bytes;
    if (weight_sector_bytes != nullptr) *weight_sector_bytes = g_host_last_gemv_weight_sector_bytes;
    if (sx_u2_loads != nullptr) *sx_u2_loads = g_host_last_gemv_sx_u2_loads;
    if (cta_count != nullptr) *cta_count = g_host_last_gemv_cta_count;
}

extern "C" int bf12ug_host_gemv_m1_16_v4_legacy_8row(
    const void* x_full_bf16,
    int full_k,
    int slice_col_offset,
    const void* rms_weight_bf16,
    float rms_eps,
    const void* packed_dense,
    const void* csr_row_ptr,
    const void* csr_col_val,
    const void* bias_bf16,
    const void* residual_add_bf16,
    void* out_bf16,
    void* out_f32_optional,
    int M,
    int N,
    int K,
    int nnz,
    uint32_t lut0,
    uint32_t lut1,
    uint32_t lut2,
    uint32_t lut3,
    int l2_prefetched_bytes
) {
    if (M == 0) return 0;
    if (x_full_bf16 == nullptr || packed_dense == nullptr ||
        (out_bf16 == nullptr && out_f32_optional == nullptr)) {
        return -1;
    }
    if (M < 0 || M > 16 || N <= 0 || K <= 0 ||
        (N % kBf12TileN) != 0 || (K % kBf12ChunkK) != 0 || K > kBf12MaxIndex) {
        return -2;
    }
    if (nnz < 0 || (nnz > 0 && (csr_row_ptr == nullptr || csr_col_val == nullptr))) {
        return -3;
    }
    if (full_k < K || slice_col_offset < 0 || slice_col_offset + K > full_k) {
        return -4;
    }
    if (rms_weight_bf16 != nullptr && (!std::isfinite(rms_eps) || rms_eps < 0.0f)) {
        return -5;
    }
    const uint16_t* x_p = static_cast<const uint16_t*>(x_full_bf16);
    const uint16_t* rw_p = static_cast<const uint16_t*>(rms_weight_bf16);
    const uint8_t* pd_p = static_cast<const uint8_t*>(packed_dense);
    const int32_t* rp_p = static_cast<const int32_t*>(csr_row_ptr);
    const uint32_t* cv_p = static_cast<const uint32_t*>(csr_col_val);
    const uint16_t* b_p = static_cast<const uint16_t*>(bias_bf16);
    const uint16_t* res_p = static_cast<const uint16_t*>(residual_add_bf16);
    uint16_t* out_p = static_cast<uint16_t*>(out_bf16);
    float* out_f_p = static_cast<float*>(out_f32_optional);
    if (M == 1) {
        host_gemv_m1_16_v4_impl<1, true>(
            x_p, full_k, slice_col_offset, rw_p, rms_eps,
            pd_p, rp_p, cv_p, b_p, res_p, out_p, out_f_p,
            M, N, K, nnz, lut0, lut1, lut2, lut3, l2_prefetched_bytes
        );
    } else if (M == 2) {
        host_gemv_m1_16_v4_impl<2, true>(
            x_p, full_k, slice_col_offset, rw_p, rms_eps,
            pd_p, rp_p, cv_p, b_p, res_p, out_p, out_f_p,
            M, N, K, nnz, lut0, lut1, lut2, lut3, l2_prefetched_bytes
        );
    } else if (M == 3) {
        host_gemv_m1_16_v4_impl<3, true>(
            x_p, full_k, slice_col_offset, rw_p, rms_eps,
            pd_p, rp_p, cv_p, b_p, res_p, out_p, out_f_p,
            M, N, K, nnz, lut0, lut1, lut2, lut3, l2_prefetched_bytes
        );
    } else if (M == 4) {
        host_gemv_m1_16_v4_impl<4, true>(
            x_p, full_k, slice_col_offset, rw_p, rms_eps,
            pd_p, rp_p, cv_p, b_p, res_p, out_p, out_f_p,
            M, N, K, nnz, lut0, lut1, lut2, lut3, l2_prefetched_bytes
        );
    } else if (M <= 8) {
        host_gemv_m1_16_v4_impl<8, true>(
            x_p, full_k, slice_col_offset, rw_p, rms_eps,
            pd_p, rp_p, cv_p, b_p, res_p, out_p, out_f_p,
            M, N, K, nnz, lut0, lut1, lut2, lut3, l2_prefetched_bytes
        );
    } else {
        host_gemv_m1_16_v4_impl<16, true>(
            x_p, full_k, slice_col_offset, rw_p, rms_eps,
            pd_p, rp_p, cv_p, b_p, res_p, out_p, out_f_p,
            M, N, K, nnz, lut0, lut1, lut2, lut3, l2_prefetched_bytes
        );
    }
    return 0;
}

extern "C" int bf12ug_host_gemv_m1_16_legacy_8row(
    const void* x_bf16,
    const void* packed_dense,
    const void* csr_row_ptr,
    const void* csr_col_val,
    const void* bias_bf16,
    void* out_bf16,
    void* out_f32_optional,
    int M,
    int N,
    int K,
    int nnz,
    uint32_t lut0,
    uint32_t lut1,
    uint32_t lut2,
    uint32_t lut3,
    int stream_l2_evict
) {
    const int l2_prefetched_bytes = (stream_l2_evict != 0) ? 0 : -1;
    return bf12ug_host_gemv_m1_16_v4_legacy_8row(
        x_bf16,
        K,
        0,
        nullptr,
        1e-5f,
        packed_dense,
        csr_row_ptr,
        csr_col_val,
        bias_bf16,
        nullptr,
        out_bf16,
        out_f32_optional,
        M,
        N,
        K,
        nnz,
        lut0,
        lut1,
        lut2,
        lut3,
        l2_prefetched_bytes
    );
}
#endif
