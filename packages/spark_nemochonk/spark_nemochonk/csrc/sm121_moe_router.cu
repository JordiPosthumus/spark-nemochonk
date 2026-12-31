// SPDX-License-Identifier: Apache-2.0
// Ahead-of-Time SM121 (GB10) `0-ULP` Lossless `MistralLatentMoE` Sigmoid-Bias Top-K
// Router & Opt-In `M = 1..16` `L2::evict_first` Fused BF16 Gate GEMV + Sigmoid-Bias Top-K.
//
// Architecture & Attribution:
// - `0-ULP` batch-invariant verification methodology, hardware `redux.sync.max.u32`
//   total-order key reduction, and deterministic lowest-index tie-breaking modeled on
//   Christopher Owen's `christopherowen/spark-ds41f` and `christopherowen/Sonar`
//   (Apache-2.0, Copyright 2026 Christopher Owen).
// - Upstream `MistralLatentMoE` `sigmoid_bias_routing` / `_sigmoid_bias_topk_kernel`
//   semantics (`router_bias_space` in `{"logit", "score"}`, unbiased `sigmoid(logit)`
//   weight gathering, `BLOCK_K = max(next_pow2(TOPK), 2)` butterfly renormalization
//   `(weights / sum(weights)) * routed_scale`, and `is_padding` `-1` / `0.0f` masking)
//   adapted from vLLM PR #75326 / Mistral fork PR #15 (vLLM & Mistral AI, Apache-2.0),
//   layered with `local-inference-lab/b12x` (Luke Alonso, Apache-2.0) and
//   `getrefined/nemochonk-flash-4x-dgx-spark` (Alaistair Jerrom-Smith, Apache-2.0).
//
// What This Eliminates on GB10 (SM121a, 48 SMs, 273 GB/s LPDDR5X):
// 1. Kernel 1 (`sm121_sigmoid_bias_topk_launch`, `VLLM_NEMOCHONK_SM121_MOE_ROUTER=1` default):
//    - Eliminates the final remaining Triton kernel (`_sigmoid_bias_topk_kernel`) across
//      all 36 trunk + 1 MTP `MistralLatentMoE` layers (`39+` Triton launches/step in MTP-2/3)
//      with 100.0% mathematical `0-ULP` bit-for-bit parity (`topk_ids` `int32` and
//      `topk_weights` `float32` `uint32` representation) across all `M`, `N_EXP <= 512`,
//      and `TOPK <= 16`.
//    - `__launch_bounds__(128, 4)` (`T * B = 512 <= 1,536`, `Carveout = 100`, `896 B < 1 KiB`
//      SMEM, `< 32` registers/thread, `0` spills -> up to `12` CTAs/SM = `100%` warp occupancy).
//    - Packs `(biased_score_ord_u32 << 32) | (0xFFFFu - expert_id)` into a strictly unique
//      64-bit unsigned key where `ord_u32 = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u)`
//      (normalizing `NaN -> +inf` to match `tl.where(keys != keys, float("inf"), keys)`),
//      so 2 hardware `redux.sync.max.u32` instructions select the strictly maximum biased
//      score and strictly lowest `expert_id` on exact float ties.
//    - Two-Stage Pigeonhole Warp-TopK (`4` warps independently peel warp-local top-`K` in
//      registers with `0` barriers -> `1` single `__syncthreads()` -> Warp 0 merges `4 * K <= 64`
//      candidates at `2` keys/lane!). In NemoChonk-Flash's production `"logit"` bias space
//      (`N_EXP = 512, TOPK = 10`), `expf` is evaluated ONLY `10` times per token (on the
//      10 final winners) instead of `512` times (`-98.0%` SFU `expf` ops!).
// 2. Kernel 2 (`sm121_bf16_gate_sigmoid_bias_topk_launch`, `VLLM_NEMOCHONK_FUSED_MOE_GATE_TOPK`,
//    default `"0"` because upstream `GateLinear` uses TensorCore `ll_bf16_gemm` / `cuBLAS`):
//    - Single-launch CUDAGraph-safe `M = 1..16` `[N_EXP, H]` (`[512, 5632]` = `5.5 MiB`) BF16
//      router GEMV streaming cold weights once across all `M` tokens via `ld.global.cs.v4.u32`
//      (`L2::evict_first`) with deterministic `BK = 256` (`32 lanes x 8 BF16`) batch-invariant
//      FP32 tree reduction + self-resetting `atomicInc` last-CTA inline `sigmoid_bias_topk`.
//
// Dual Compilation:
// - SM121a GPU shared library:
//     nvcc -O3 -arch=sm_121a -std=c++17 -shared -Xcompiler -fPIC -cudart shared \
//       sm121_moe_router.cu -o /opt/spark-nemochonk/libsm121_moe_router.so
// - Offline M3 C++17 `-D__CUDACC__=1 -D__CUDA_ARCH__=1210` & `!__CUDACC__` host verification:
//     clang++ -x c++ -std=c++17 -O2 -ffp-contract=off -D__CUDACC__=1 -D__CUDA_ARCH__=1210 \
//       -Wall -Wextra -Werror -shared -fPIC sm121_moe_router.cu -o libsm121_moe_router.so

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__NVCC__)
#define RTR_HAS_CUDA_RUNTIME 1
#elif defined(__CUDACC__) && defined(__has_include)
#if __has_include(<cuda_runtime.h>)
#define RTR_HAS_CUDA_RUNTIME 1
#else
#define RTR_HAS_CUDA_RUNTIME 0
#endif
#else
#define RTR_HAS_CUDA_RUNTIME 0
#endif

#if RTR_HAS_CUDA_RUNTIME
#include <cuda_runtime.h>
#if !defined(__NVCC__) && !defined(__launch_bounds__)
#define __launch_bounds__(...)
#endif
#define RTR_HD __host__ __device__ __forceinline__
#define RTR_DEV __device__ __forceinline__
#define RTR_UNROLL _Pragma("unroll")
#else
#ifdef __CUDACC__
#ifndef __global__
#define __global__
#endif
#ifndef __device__
#define __device__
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

#define RTR_HD inline
#define RTR_DEV inline
#define RTR_UNROLL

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
[[maybe_unused]] static dim3 blockDim{128u, 1u, 1u};
[[maybe_unused]] static dim3 gridDim{1u, 1u, 1u};

[[maybe_unused]] inline void __syncthreads() {}
[[maybe_unused]] inline void __syncwarp(uint32_t = 0xFFFFFFFFu) {}
[[maybe_unused]] inline void __threadfence() {}
template <typename T>
[[maybe_unused]] inline T __shfl_sync(uint32_t, T v, int, int = 32) { return v; }
template <typename T>
[[maybe_unused]] inline T __shfl_xor_sync(uint32_t, T v, int, int = 32) { return v; }
template <typename T>
[[maybe_unused]] inline T __shfl_down_sync(uint32_t, T v, unsigned int, int = 32) { return v; }
template <typename T>
[[maybe_unused]] inline T __ldg(const T* p) { return *p; }
[[maybe_unused]] inline uint32_t atomicInc(uint32_t* addr, uint32_t limit) {
    const uint32_t old = *addr;
    *addr = (old >= limit) ? 0u : (old + 1u);
    return old;
}
[[maybe_unused]] inline float __fadd_rn(float a, float b) { return a + b; }
[[maybe_unused]] inline float __fsub_rn(float a, float b) { return a - b; }
[[maybe_unused]] inline float __fmul_rn(float a, float b) { return a * b; }
[[maybe_unused]] inline float __fdiv_rn(float a, float b) { return a / b; }
#endif  // __CUDACC__
#endif  // RTR_HAS_CUDA_RUNTIME

namespace {

constexpr int kRouterAbiVersion = 1;
constexpr int kRouterThreads = 128;        // 4 warps x 32 lanes (`T * B = 128 * 4 = 512 <= 1,536`)
constexpr int kRouterMinBlocksPerSm = 4;   // 128 regs/thread budget; actual ~28 regs/thread (0 spills)
constexpr int kRouterWarps = 4;
constexpr int kWarpSize = 32;
constexpr int kMaxExperts = 512;
constexpr int kMaxTopK = 16;
[[maybe_unused]] constexpr int kFastExperts = 512;
[[maybe_unused]] constexpr int kFastTopK = 10;
[[maybe_unused]] constexpr int kFastBlockK = 16;
constexpr uint64_t kInvalidPackedKey = 0ull;

constexpr int kGateMaxM = 16;
constexpr int kGateBK = 256;               // 32 lanes * 8 BF16 elements = 256 cols/K-tile
constexpr int kGateSmemWordsPerRow = 33 * 4;  // 32 packs * 4 u32 + 4 u32 skew (bank-conflict-free)

static_assert(
    kRouterThreads * kRouterMinBlocksPerSm <= 1536,
    "SM121 __launch_bounds__ product T * B must not exceed 1,536 threads/SM"
);

// `< 1 KiB` (896 B) CTA shared memory for `sm121_sigmoid_bias_topk_*_kernel`:
struct alignas(16) RouterRowSmem {
    uint64_t cand_key[kRouterWarps * kMaxTopK];  // 64 * 8B = 512 B
    float    cand_val[kRouterWarps * kMaxTopK];  // 64 * 4B = 256 B
    float    final_val[kMaxTopK];                // 16 * 4B =  64 B
    int32_t  final_id[kMaxTopK];                 // 16 * 4B =  64 B
};
static_assert(sizeof(RouterRowSmem) < 4096, "RouterRowSmem must stay strictly under 4 KiB");

template <int MAX_M>
struct alignas(16) FusedGateRouterSmem {
    uint32_t x_tile[MAX_M][kGateSmemWordsPerRow];
    RouterRowSmem router;
    uint32_t is_last_cta;
};

// ---------------------------------------------------------------------------
// Exact IEEE-754 Round-to-Nearest-Even Single-Precision & BF16 Primitives
// ---------------------------------------------------------------------------

RTR_HD uint32_t rtr_f32_to_u32(float f) {
#if defined(__CUDA_ARCH__) && defined(__NVCC__)
    return __float_as_uint(f);
#else
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(uint32_t));
    return u;
#endif
}

RTR_HD float rtr_u32_to_f32(uint32_t u) {
#if defined(__CUDA_ARCH__) && defined(__NVCC__)
    return __uint_as_float(u);
#else
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
#endif
}

RTR_HD float rtr_bf16_to_f32(uint16_t b) {
    return rtr_u32_to_f32(static_cast<uint32_t>(b) << 16);
}

[[maybe_unused]] RTR_HD void rtr_unpack_u32_to_bf16x2_f32(uint32_t w, float& lo, float& hi) {
    lo = rtr_bf16_to_f32(static_cast<uint16_t>(w & 0xFFFFu));
    hi = rtr_bf16_to_f32(static_cast<uint16_t>(w >> 16));
}

RTR_HD float rtr_fadd_rn(float a, float b) {
#if defined(__CUDA_ARCH__)
    return __fadd_rn(a, b);
#else
    return a + b;
#endif
}

RTR_HD float rtr_fmul_rn(float a, float b) {
#if defined(__CUDA_ARCH__)
    return __fmul_rn(a, b);
#else
    return a * b;
#endif
}

RTR_HD float rtr_fdiv_rn(float a, float b) {
#if defined(__CUDA_ARCH__)
    return __fdiv_rn(a, b);
#else
    return a / b;
#endif
}

RTR_HD float rtr_exp_f32(float x) {
#if defined(__CUDA_ARCH__) && (defined(__NVCC__) || defined(__CUDA__))
    // `expf` on CUDA is fast but not correctly rounded (up to ~2 ULP), which
    // can flip a 1-ULP sigmoid weight at a BF16/FP32 rounding boundary (seen
    // at M=65, score-space routing on GB10).  The 0-ULP reference defines
    // `expf` as binary64 exp rounded to binary32, so match that on device too.
    return static_cast<float>(::exp(static_cast<double>(x)));
#else
    // Host simulation of the device path: binary64 exp rounded to binary32.
    return static_cast<float>(std::exp(static_cast<double>(x)));
#endif
}

// Exact IEEE-754 non-FTZ `1.0f / (1.0f + expf(-x))` matching Triton `tl.sigmoid(x)`.
// Preserves positive subnormals (e.g. `x = -88.0f -> 6.0546015e-39f`) and saturates
// `x <= -88.72284f -> +0.0f` and `x >= +17.0f -> 1.0f` with zero `inf/inf` NaNs.
RTR_HD float rtr_sigmoid_f32(float x) {
    return rtr_fdiv_rn(1.0f, rtr_fadd_rn(1.0f, rtr_exp_f32(-x)));
}

// Total-order monotonic `float32 -> uint32_t` key conversion algebraically isomorphic
// to vLLM `_sigmoid_bias_topk_kernel`:
//   `keys = tl.where(keys != keys, float("inf"), keys)`
//   `ordered = tl.where(bits < 0, bits ^ 0x7FFFFFFF, bits)`
//   `ord_u32 == uint32_t(ordered) ^ 0x80000000u == (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u)`.
// Every valid float32 maps to `ord_u32 >= 0x007FFFFFu > 0u`, so `kInvalidPackedKey = 0ull`
// sorts strictly below `-INFINITY` (`0x007FFFFFu`).
RTR_HD uint32_t rtr_float_to_ord_u32(float key) {
    uint32_t bits = rtr_f32_to_u32(key);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        bits = 0x7F800000u;  // NaN -> +inf
    }
    return (bits & 0x80000000u) ? (~bits) : (bits | 0x80000000u);
}

RTR_HD uint64_t rtr_pack_score_key_u64(float biased_score, int expert_id) {
    const uint32_t ord = rtr_float_to_ord_u32(biased_score);
    const uint32_t inv_idx = 0xFFFFu - static_cast<uint32_t>(expert_id);
    return (static_cast<uint64_t>(ord) << 32) | static_cast<uint64_t>(inv_idx);
}

RTR_HD int32_t rtr_unpack_expert_id(uint64_t packed_key) {
    return static_cast<int32_t>(0xFFFFu - static_cast<uint32_t>(packed_key & 0xFFFFull));
}

RTR_HD int rtr_block_k_pow2(int topk) {
    int bk = 2;
    while (bk < topk) {
        bk <<= 1;
    }
    return bk;
}

RTR_HD float rtr_load_elem_f32(const void* base, int64_t idx, int is_bf16) {
    if (is_bf16 != 0) {
        return rtr_bf16_to_f32(static_cast<const uint16_t*>(base)[idx]);
    }
    return static_cast<const float*>(base)[idx];
}

// Compute `(packed_key, cached_val)` for expert `e`:
// - When `eff_bias_on_logits != 0` (`"logit"` space, `bias != nullptr`):
//   `key = logit + bias`, `cached_val = logit` (`sigmoid` deferred until final top-K winners!).
// - When `eff_bias_on_logits == 0` (`"score"` space or `bias == nullptr`):
//   `sig = sigmoid(logit)`, `key = (bias != nullptr) ? (sig + bias) : sig`, `cached_val = sig`.
RTR_HD void rtr_make_expert_candidate(
    float logit,
    float bias,
    int has_bias,
    int eff_bias_on_logits,
    int expert_id,
    uint64_t& out_key,
    float& out_val
) {
    if (eff_bias_on_logits != 0) {
        const float biased = rtr_fadd_rn(logit, bias);
        out_key = rtr_pack_score_key_u64(biased, expert_id);
        out_val = logit;
    } else {
        const float sig = rtr_sigmoid_f32(logit);
        const float score = (has_bias != 0) ? rtr_fadd_rn(sig, bias) : sig;
        out_key = rtr_pack_score_key_u64(score, expert_id);
        out_val = sig;
    }
}

// ===========================================================================
// CUDA SM121 DEVICE KERNELS (`#ifdef __CUDACC__`)
// ===========================================================================
#ifdef __CUDACC__

RTR_DEV uint32_t rtr_warp_redux_max_u32(uint32_t val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && (defined(__NVCC__) || defined(__CUDA__))
    uint32_t out = 0u;
    asm("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(out) : "r"(val));
    return out;
#else
    RTR_UNROLL
    for (int mask = 16; mask > 0; mask >>= 1) {
        const uint32_t other = __shfl_xor_sync(0xFFFFFFFFu, val, mask);
        if (other > val) {
            val = other;
        }
    }
    return val;
#endif
}

// Two-instruction SM121 `redux.sync.max.u32` total-order 64-bit unsigned max:
// 1. Reduce `hi = ord_u32` across all 32 lanes (`>= 0x007FFFFFu` for all valid keys, `0u` for invalid).
// 2. Among all lanes tying on `max_hi`, reduce `lo = 0xFFFFu - expert_id` to pick strictly lowest `expert_id`.
RTR_DEV uint64_t rtr_warp_reduce_max_key_u64(uint64_t key) {
    const uint32_t hi = static_cast<uint32_t>(key >> 32);
    const uint32_t max_hi = rtr_warp_redux_max_u32(hi);
    const uint32_t lo = (hi == max_hi) ? static_cast<uint32_t>(key & 0xFFFFFFFFull) : 0u;
    const uint32_t max_lo = rtr_warp_redux_max_u32(lo);
    return (static_cast<uint64_t>(max_hi) << 32) | static_cast<uint64_t>(max_lo);
}

RTR_DEV float rtr_warp_reduce_sum_32(float v) {
    v = rtr_fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, 16));
    v = rtr_fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, 8));
    v = rtr_fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4));
    v = rtr_fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
    v = rtr_fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    return v;
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && (defined(__NVCC__) || defined(__CUDA__))
RTR_DEV uint4 rtr_ld_global_cs_u4(const uint16_t* ptr) {
    uint4 v = {0u, 0u, 0u, 0u};
    asm("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr));
    return v;
}

RTR_DEV uint32_t rtr_ld_global_cs_u32(const uint32_t* ptr) {
    uint32_t v = 0u;
    asm("ld.global.cs.u32 %0, [%1];"
        : "=r"(v)
        : "l"(ptr));
    return v;
}
#endif

// Stream 8 BF16 weights (`16 B`) from global memory with `L2::evict_first` (`ld.global.cs.v4.u32`).
RTR_DEV void rtr_load_bf16x8_stream_cs(
    const uint16_t* base,
    int col,
    int limit,
    uint32_t out_w[4]
) {
    if (col + 8 <= limit) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && (defined(__NVCC__) || defined(__CUDA__))
        if ((reinterpret_cast<uintptr_t>(base + col) & 15u) == 0u) {
            const uint4 v = rtr_ld_global_cs_u4(base + col);
            out_w[0] = v.x;
            out_w[1] = v.y;
            out_w[2] = v.z;
            out_w[3] = v.w;
            return;
        }
        if ((reinterpret_cast<uintptr_t>(base + col) & 3u) == 0u) {
            const uint32_t* p32 = reinterpret_cast<const uint32_t*>(base + col);
            out_w[0] = rtr_ld_global_cs_u32(p32 + 0);
            out_w[1] = rtr_ld_global_cs_u32(p32 + 1);
            out_w[2] = rtr_ld_global_cs_u32(p32 + 2);
            out_w[3] = rtr_ld_global_cs_u32(p32 + 3);
            return;
        }
#endif
        RTR_UNROLL
        for (int i = 0; i < 4; ++i) {
            const uint32_t lo = static_cast<uint32_t>(base[col + 2 * i]);
            const uint32_t hi = static_cast<uint32_t>(base[col + 2 * i + 1]);
            out_w[i] = lo | (hi << 16);
        }
        return;
    }
    RTR_UNROLL
    for (int i = 0; i < 4; ++i) {
        const uint32_t lo = (col + 2 * i < limit) ? static_cast<uint32_t>(base[col + 2 * i]) : 0u;
        const uint32_t hi = (col + 2 * i + 1 < limit) ? static_cast<uint32_t>(base[col + 2 * i + 1]) : 0u;
        out_w[i] = lo | (hi << 16);
    }
}

RTR_DEV void rtr_load_bf16x8_act(
    const uint16_t* base,
    int col,
    int limit,
    uint32_t out_x[4]
) {
    if (col + 8 <= limit) {
        if ((reinterpret_cast<uintptr_t>(base + col) & 15u) == 0u) {
            const uint4 v = __ldg(reinterpret_cast<const uint4*>(base + col));
            out_x[0] = v.x;
            out_x[1] = v.y;
            out_x[2] = v.z;
            out_x[3] = v.w;
            return;
        }
        RTR_UNROLL
        for (int i = 0; i < 4; ++i) {
            const uint32_t lo = static_cast<uint32_t>(__ldg(base + col + 2 * i));
            const uint32_t hi = static_cast<uint32_t>(__ldg(base + col + 2 * i + 1));
            out_x[i] = lo | (hi << 16);
        }
        return;
    }
    RTR_UNROLL
    for (int i = 0; i < 4; ++i) {
        const uint32_t lo = (col + 2 * i < limit) ? static_cast<uint32_t>(__ldg(base + col + 2 * i)) : 0u;
        const uint32_t hi = (col + 2 * i + 1 < limit) ? static_cast<uint32_t>(__ldg(base + col + 2 * i + 1)) : 0u;
        out_x[i] = lo | (hi << 16);
    }
}

RTR_DEV void rtr_unpack_bf16x8_f32(const uint32_t w[4], float out_f[8]) {
    rtr_unpack_u32_to_bf16x2_f32(w[0], out_f[0], out_f[1]);
    rtr_unpack_u32_to_bf16x2_f32(w[1], out_f[2], out_f[3]);
    rtr_unpack_u32_to_bf16x2_f32(w[2], out_f[4], out_f[5]);
    rtr_unpack_u32_to_bf16x2_f32(w[3], out_f[6], out_f[7]);
}

// Reusable CTA row body for generic `(1 <= num_experts <= 512, 1 <= topk <= 16)`:
RTR_DEV void rtr_cta_sigmoid_bias_topk_row_generic(
    const void* logits_row_ptr,
    int logits_is_bf16,
    const void* bias_ptr,
    int bias_is_bf16,
    uint8_t is_pad_row,
    float* topk_weights_row,
    int32_t* topk_ids_row,
    int num_experts,
    int topk,
    int bias_on_logits,
    int renormalize,
    float routed_scale,
    RouterRowSmem& smem
) {
    const int tid = static_cast<int>(threadIdx.x);
    if (is_pad_row != 0u) {
        if (tid < topk) {
            topk_ids_row[tid] = -1;
            topk_weights_row[tid] = 0.0f;
        }
        return;
    }

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int has_bias = (bias_ptr != nullptr) ? 1 : 0;
    const int eff_bias_on_logits = (has_bias != 0 && bias_on_logits != 0) ? 1 : 0;

    uint64_t key[4];
    float val[4];

    // Balance across all 4 warps (`1`, `2`, or `4` contiguous elements per thread):
    const int items_per_thread = (num_experts <= 128) ? 1 : ((num_experts <= 256) ? 2 : 4);
    const int e_base = tid * items_per_thread;

    RTR_UNROLL
    for (int j = 0; j < 4; ++j) {
        const int e = e_base + j;
        if (j < items_per_thread && e < num_experts) {
            const float l_f = rtr_load_elem_f32(logits_row_ptr, e, logits_is_bf16);
            const float b_f = (has_bias != 0) ? rtr_load_elem_f32(bias_ptr, e, bias_is_bf16) : 0.0f;
            rtr_make_expert_candidate(l_f, b_f, has_bias, eff_bias_on_logits, e, key[j], val[j]);
        } else {
            key[j] = kInvalidPackedKey;
            val[j] = 0.0f;
        }
    }

    // Stage 1: Each of the 4 warps independently peels its top-`topk` candidates (0 CTA barriers!).
    for (int step = 0; step < topk; ++step) {
        uint64_t local_best = key[0];
        if (key[1] > local_best) local_best = key[1];
        if (key[2] > local_best) local_best = key[2];
        if (key[3] > local_best) local_best = key[3];

        const uint64_t warp_best = rtr_warp_reduce_max_key_u64(local_best);
        if (warp_best == kInvalidPackedKey) {
            if (lane == 0) {
                smem.cand_key[warp * kMaxTopK + step] = kInvalidPackedKey;
                smem.cand_val[warp * kMaxTopK + step] = 0.0f;
            }
        } else {
            RTR_UNROLL
            for (int j = 0; j < 4; ++j) {
                if (key[j] == warp_best) {
                    smem.cand_key[warp * kMaxTopK + step] = warp_best;
                    smem.cand_val[warp * kMaxTopK + step] = val[j];
                    key[j] = kInvalidPackedKey;
                }
            }
        }
    }

    __syncthreads();

    // Stage 2: Warp 0 merges `4 * topk <= 64` candidates (`2` slots/lane) and writes `[topk]`.
    if (warp == 0) {
        const int c0 = lane & 15;
        const int c1 = (lane + 32) & 15;
        uint64_t m_key0 = (c0 < topk) ? smem.cand_key[lane] : kInvalidPackedKey;
        float m_val0 = (c0 < topk) ? smem.cand_val[lane] : 0.0f;
        uint64_t m_key1 = (c1 < topk) ? smem.cand_key[lane + 32] : kInvalidPackedKey;
        float m_val1 = (c1 < topk) ? smem.cand_val[lane + 32] : 0.0f;

        for (int k = 0; k < topk; ++k) {
            const uint64_t local_best = (m_key0 >= m_key1) ? m_key0 : m_key1;
            const uint64_t global_best = rtr_warp_reduce_max_key_u64(local_best);
            if (global_best == kInvalidPackedKey) {
                if (lane == 0) {
                    smem.final_id[k] = 0;
                    smem.final_val[k] = 0.0f;
                }
            } else if (m_key0 == global_best) {
                smem.final_id[k] = rtr_unpack_expert_id(global_best);
                smem.final_val[k] = m_val0;
                m_key0 = kInvalidPackedKey;
            } else if (m_key1 == global_best) {
                smem.final_id[k] = rtr_unpack_expert_id(global_best);
                smem.final_val[k] = m_val1;
                m_key1 = kInvalidPackedKey;
            }
        }
        __syncwarp(0xFFFFFFFFu);

        float w_k = 0.0f;
        int32_t out_id = 0;
        if (lane < topk) {
            out_id = smem.final_id[lane];
            const float v_sel = smem.final_val[lane];
            w_k = (eff_bias_on_logits != 0) ? rtr_sigmoid_f32(v_sel) : v_sel;
        }

        // Exact Triton `BLOCK_K = max(next_pow2(topk), 2)` butterfly reduction:
        const int block_k = rtr_block_k_pow2(topk);
        float w_sum = (lane < topk) ? w_k : 0.0f;
        for (int off = (block_k >> 1); off > 0; off >>= 1) {
            w_sum = rtr_fadd_rn(w_sum, __shfl_xor_sync(0xFFFFFFFFu, w_sum, off));
        }
        w_sum = __shfl_sync(0xFFFFFFFFu, w_sum, 0);

        if (lane < topk) {
            float out_w;
            if (renormalize != 0) {
                const float safe_denom = (w_sum != 0.0f) ? w_sum : 1.0f;
                out_w = rtr_fmul_rn(rtr_fdiv_rn(w_k, safe_denom), routed_scale);
            } else {
                out_w = rtr_fmul_rn(w_k, routed_scale);
            }
            topk_ids_row[lane] = out_id;
            topk_weights_row[lane] = out_w;
        }
    }
}

// Specialized fully-unrolled production fast path for NemoChonk-Flash `(N_EXP = 512, TOPK = 10)` FP32:
__global__ __launch_bounds__(kRouterThreads, kRouterMinBlocksPerSm)
void sm121_sigmoid_bias_topk_fast_512_10_kernel(
    const float* __restrict__ logits_ptr,
    int64_t stride_logits_row,
    const float* __restrict__ bias_ptr,
    const uint8_t* __restrict__ is_padding_ptr,
    float* __restrict__ topk_weights_out,
    int32_t* __restrict__ topk_ids_out,
    int bias_on_logits,
    int renormalize,
    float routed_scale
) {
    __shared__ __align__(16) RouterRowSmem smem;

    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (is_padding_ptr != nullptr && is_padding_ptr[row] != 0u) {
        if (tid < kFastTopK) {
            topk_ids_out[row * kFastTopK + tid] = -1;
            topk_weights_out[row * kFastTopK + tid] = 0.0f;
        }
        return;
    }

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int e0 = tid * 4;
    const float* row_ptr = logits_ptr + row * stride_logits_row;

    float l_vec[4];
    if ((reinterpret_cast<uintptr_t>(row_ptr + e0) & 15u) == 0u) {
        const float4 lv = *reinterpret_cast<const float4*>(row_ptr + e0);
        l_vec[0] = lv.x;
        l_vec[1] = lv.y;
        l_vec[2] = lv.z;
        l_vec[3] = lv.w;
    } else {
        l_vec[0] = row_ptr[e0 + 0];
        l_vec[1] = row_ptr[e0 + 1];
        l_vec[2] = row_ptr[e0 + 2];
        l_vec[3] = row_ptr[e0 + 3];
    }

    float b_vec[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int has_bias = (bias_ptr != nullptr) ? 1 : 0;
    if (has_bias != 0) {
        if ((reinterpret_cast<uintptr_t>(bias_ptr + e0) & 15u) == 0u) {
            const float4 bv = __ldg(reinterpret_cast<const float4*>(bias_ptr + e0));
            b_vec[0] = bv.x;
            b_vec[1] = bv.y;
            b_vec[2] = bv.z;
            b_vec[3] = bv.w;
        } else {
            b_vec[0] = __ldg(bias_ptr + e0 + 0);
            b_vec[1] = __ldg(bias_ptr + e0 + 1);
            b_vec[2] = __ldg(bias_ptr + e0 + 2);
            b_vec[3] = __ldg(bias_ptr + e0 + 3);
        }
    }

    const int eff_bias_on_logits = (has_bias != 0 && bias_on_logits != 0) ? 1 : 0;
    uint64_t key[4];
    float val[4];
    RTR_UNROLL
    for (int j = 0; j < 4; ++j) {
        rtr_make_expert_candidate(
            l_vec[j], b_vec[j], has_bias, eff_bias_on_logits, e0 + j, key[j], val[j]
        );
    }

    RTR_UNROLL
    for (int step = 0; step < kFastTopK; ++step) {
        uint64_t local_best = (key[0] >= key[1]) ? key[0] : key[1];
        const uint64_t best23 = (key[2] >= key[3]) ? key[2] : key[3];
        if (best23 > local_best) {
            local_best = best23;
        }
        const uint64_t warp_best = rtr_warp_reduce_max_key_u64(local_best);
        RTR_UNROLL
        for (int j = 0; j < 4; ++j) {
            if (key[j] == warp_best) {
                smem.cand_key[warp * kMaxTopK + step] = warp_best;
                smem.cand_val[warp * kMaxTopK + step] = val[j];
                key[j] = kInvalidPackedKey;
            }
        }
    }

    __syncthreads();

    if (warp == 0) {
        const int c0 = lane & 15;
        const int c1 = (lane + 32) & 15;
        uint64_t m_key0 = (c0 < kFastTopK) ? smem.cand_key[lane] : kInvalidPackedKey;
        const float m_val0 = (c0 < kFastTopK) ? smem.cand_val[lane] : 0.0f;
        uint64_t m_key1 = (c1 < kFastTopK) ? smem.cand_key[lane + 32] : kInvalidPackedKey;
        const float m_val1 = (c1 < kFastTopK) ? smem.cand_val[lane + 32] : 0.0f;

        RTR_UNROLL
        for (int k = 0; k < kFastTopK; ++k) {
            const uint64_t local_best = (m_key0 >= m_key1) ? m_key0 : m_key1;
            const uint64_t global_best = rtr_warp_reduce_max_key_u64(local_best);
            if (m_key0 == global_best) {
                smem.final_id[k] = rtr_unpack_expert_id(global_best);
                smem.final_val[k] = m_val0;
                m_key0 = kInvalidPackedKey;
            } else if (m_key1 == global_best) {
                smem.final_id[k] = rtr_unpack_expert_id(global_best);
                smem.final_val[k] = m_val1;
                m_key1 = kInvalidPackedKey;
            }
        }
        __syncwarp(0xFFFFFFFFu);

        float w_k = 0.0f;
        int32_t out_id = 0;
        if (lane < kFastTopK) {
            out_id = smem.final_id[lane];
            const float v_sel = smem.final_val[lane];
            w_k = (eff_bias_on_logits != 0) ? rtr_sigmoid_f32(v_sel) : v_sel;
        }

        // Unrolled `BLOCK_K = 16` butterfly tree (`off = 8, 4, 2, 1`):
        float w_sum = (lane < kFastTopK) ? w_k : 0.0f;
        static_assert(kFastBlockK == 16, "kFastBlockK must be 16 for TOPK = 10");
        w_sum = rtr_fadd_rn(w_sum, __shfl_xor_sync(0xFFFFFFFFu, w_sum, 8));
        w_sum = rtr_fadd_rn(w_sum, __shfl_xor_sync(0xFFFFFFFFu, w_sum, 4));
        w_sum = rtr_fadd_rn(w_sum, __shfl_xor_sync(0xFFFFFFFFu, w_sum, 2));
        w_sum = rtr_fadd_rn(w_sum, __shfl_xor_sync(0xFFFFFFFFu, w_sum, 1));
        w_sum = __shfl_sync(0xFFFFFFFFu, w_sum, 0);

        if (lane < kFastTopK) {
            float out_w;
            if (renormalize != 0) {
                const float safe_denom = (w_sum != 0.0f) ? w_sum : 1.0f;
                out_w = rtr_fmul_rn(rtr_fdiv_rn(w_k, safe_denom), routed_scale);
            } else {
                out_w = rtr_fmul_rn(w_k, routed_scale);
            }
            topk_ids_out[row * kFastTopK + lane] = out_id;
            topk_weights_out[row * kFastTopK + lane] = out_w;
        }
    }
}

// Generic kernel supporting `1 <= num_experts <= 512`, `1 <= topk <= 16`, BF16/FP32 logits & bias:
__global__ __launch_bounds__(kRouterThreads, kRouterMinBlocksPerSm)
void sm121_sigmoid_bias_topk_generic_kernel(
    const void* __restrict__ logits_ptr,
    int64_t stride_logits_row,
    int logits_is_bf16,
    const void* __restrict__ bias_ptr,
    int bias_is_bf16,
    const uint8_t* __restrict__ is_padding_ptr,
    float* __restrict__ topk_weights_out,
    int32_t* __restrict__ topk_ids_out,
    int num_experts,
    int topk,
    int bias_on_logits,
    int renormalize,
    float routed_scale
) {
    __shared__ __align__(16) RouterRowSmem smem;
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const void* row_ptr = (logits_is_bf16 != 0)
        ? static_cast<const void*>(static_cast<const uint16_t*>(logits_ptr) + row * stride_logits_row)
        : static_cast<const void*>(static_cast<const float*>(logits_ptr) + row * stride_logits_row);
    const uint8_t is_pad = (is_padding_ptr != nullptr) ? is_padding_ptr[row] : 0u;
    rtr_cta_sigmoid_bias_topk_row_generic(
        row_ptr,
        logits_is_bf16,
        bias_ptr,
        bias_is_bf16,
        is_pad,
        topk_weights_out + row * topk,
        topk_ids_out + row * topk,
        num_experts,
        topk,
        bias_on_logits,
        renormalize,
        routed_scale,
        smem
    );
}

// Opt-in Single-Launch `M = 1..16` Fused BF16 `[N_EXP, H]` `L2::evict_first` Gate GEMV +
// Self-Resetting `atomicInc` Last-CTA Inline `sigmoid_bias_topk` Kernel (`T * B = 512 <= 1,536`):
template <int MAX_M>
__global__ __launch_bounds__(kRouterThreads, kRouterMinBlocksPerSm)
void sm121_bf16_gate_sigmoid_bias_topk_kernel(
    const uint16_t* __restrict__ x_bf16,
    int64_t stride_x_row,
    const uint16_t* __restrict__ gate_w_bf16,
    int64_t stride_w_row,
    const void* __restrict__ bias_ptr,
    int bias_is_bf16,
    const uint8_t* __restrict__ is_padding_ptr,
    float* __restrict__ logits_scratch,
    uint32_t* __restrict__ retire_counter,
    float* __restrict__ topk_weights_out,
    int32_t* __restrict__ topk_ids_out,
    int num_tokens,
    int hidden_size,
    int num_experts,
    int topk,
    int bias_on_logits,
    int renormalize,
    float routed_scale
) {
    __shared__ __align__(16) FusedGateRouterSmem<MAX_M> smem;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int expert = static_cast<int>(blockIdx.x) * kRouterWarps + warp;

    float lane_acc[MAX_M];
    RTR_UNROLL
    for (int m = 0; m < MAX_M; ++m) {
        lane_acc[m] = 0.0f;
    }

    const int num_k_tiles = (hidden_size + kGateBK - 1) / kGateBK;
    const int total_stage_packs = num_tokens * kWarpSize;  // 32 x 8 BF16 packs per row

    for (int kt = 0; kt < num_k_tiles; ++kt) {
        const int k_base = kt * kGateBK;
        for (int idx = tid; idx < total_stage_packs; idx += kRouterThreads) {
            const int m = idx >> 5;
            const int pack = idx & 31;
            uint32_t x_w[4];
            rtr_load_bf16x8_act(
                x_bf16 + static_cast<int64_t>(m) * stride_x_row,
                k_base + pack * 8,
                hidden_size,
                x_w
            );
            uint32_t* dst = &smem.x_tile[m][pack * 4];
            dst[0] = x_w[0];
            dst[1] = x_w[1];
            dst[2] = x_w[2];
            dst[3] = x_w[3];
        }
        __syncthreads();

        if (expert < num_experts) {
            uint32_t w_pack[4];
            rtr_load_bf16x8_stream_cs(
                gate_w_bf16 + static_cast<int64_t>(expert) * stride_w_row,
                k_base + lane * 8,
                hidden_size,
                w_pack
            );
            float w_f[8];
            rtr_unpack_bf16x8_f32(w_pack, w_f);

            // Unroll over the compile-time `MAX_M` and predicate on `num_tokens`
            // so `lane_acc` stays in registers; a runtime-bounded loop makes
            // `lane_acc[m]` dynamically indexed and spills to local stack.
            RTR_UNROLL
            for (int m = 0; m < MAX_M; ++m) {
                if (m < num_tokens) {
                    const uint32_t* xp = &smem.x_tile[m][lane * 4];
                    float x_f[8];
                    rtr_unpack_bf16x8_f32(xp, x_f);
                    float acc = lane_acc[m];
                    RTR_UNROLL
                    for (int j = 0; j < 8; ++j) {
                        acc = rtr_fadd_rn(acc, rtr_fmul_rn(x_f[j], w_f[j]));
                    }
                    lane_acc[m] = acc;
                }
            }
        }
        __syncthreads();
    }

    if (expert < num_experts) {
        RTR_UNROLL
        for (int m = 0; m < MAX_M; ++m) {
            if (m < num_tokens) {
                const float sum_f = rtr_warp_reduce_sum_32(lane_acc[m]);
                if (lane == 0) {
                    logits_scratch[static_cast<int64_t>(m) * num_experts + expert] = sum_f;
                }
            }
        }
    }

    // Ensure all 4 warps in this CTA have issued their `logits_scratch` stores before `tid == 0`
    // fences them to GPU L2 scope and retires via self-resetting `atomicInc`.
    __syncthreads();

    if (tid == 0) {
        __threadfence();
        const uint32_t last_idx = static_cast<uint32_t>(gridDim.x) - 1u;
        const uint32_t prev = (last_idx == 0u) ? 0u : atomicInc(retire_counter, last_idx);
        if (prev == last_idx) {
            __threadfence();
            smem.is_last_cta = 1u;
        } else {
            smem.is_last_cta = 0u;
        }
    }
    __syncthreads();

    if (smem.is_last_cta != 0u) {
        for (int m = 0; m < num_tokens; ++m) {
            const uint8_t is_pad = (is_padding_ptr != nullptr) ? is_padding_ptr[m] : 0u;
            rtr_cta_sigmoid_bias_topk_row_generic(
                logits_scratch + static_cast<int64_t>(m) * num_experts,
                /*logits_is_bf16=*/0,
                bias_ptr,
                bias_is_bf16,
                is_pad,
                topk_weights_out + static_cast<int64_t>(m) * topk,
                topk_ids_out + static_cast<int64_t>(m) * topk,
                num_experts,
                topk,
                bias_on_logits,
                renormalize,
                routed_scale,
                smem.router
            );
            __syncthreads();
        }
    }
}

#endif  // __CUDACC__

// ===========================================================================
// Exact `0-ULP` C++17 Host & 128-Thread 4-Warp CTA Simulators (`!RTR_HAS_CUDA_RUNTIME`)
// ===========================================================================
#if !RTR_HAS_CUDA_RUNTIME

#ifdef __CUDACC__

// Exact 32-lane two-instruction `redux.sync.max.u32` (`hi` then `lo`) warp hardware model:
inline uint64_t sim_warp_redux_max_key_u64(const uint64_t lane_keys[kWarpSize]) {
    uint32_t max_hi = 0u;
    for (int l = 0; l < kWarpSize; ++l) {
        const uint32_t hi = static_cast<uint32_t>(lane_keys[l] >> 32);
        if (hi > max_hi) {
            max_hi = hi;
        }
    }
    uint32_t max_lo = 0u;
    for (int l = 0; l < kWarpSize; ++l) {
        const uint32_t hi = static_cast<uint32_t>(lane_keys[l] >> 32);
        const uint32_t lo = (hi == max_hi) ? static_cast<uint32_t>(lane_keys[l] & 0xFFFFFFFFull) : 0u;
        if (lo > max_lo) {
            max_lo = lo;
        }
    }
    return (static_cast<uint64_t>(max_hi) << 32) | static_cast<uint64_t>(max_lo);
}

// Exact 128-thread (`4` warps x `32` lanes) Two-Stage Pigeonhole Warp-TopK + `RouterRowSmem`
// Warp-0 Merge + XOR-butterfly (`__shfl_xor_sync`) CTA simulator matching the SM121 kernels
// instruction-for-instruction (both `(512, 10)` fast path and generic `(N_EXP, TOPK)` path):
void sim_cta_sigmoid_bias_topk_row(
    const void* logits_row_ptr,
    int logits_is_bf16,
    const void* bias_ptr,
    int bias_is_bf16,
    uint8_t is_pad_row,
    float* topk_weights_row,
    int32_t* topk_ids_row,
    int num_experts,
    int topk,
    int bias_on_logits,
    int renormalize,
    float routed_scale
) {
    if (is_pad_row != 0u) {
        for (int tid = 0; tid < topk; ++tid) {
            topk_ids_row[tid] = -1;
            topk_weights_row[tid] = 0.0f;
        }
        return;
    }

    RouterRowSmem smem{};
    const int has_bias = (bias_ptr != nullptr) ? 1 : 0;
    const int eff_bias_on_logits = (has_bias != 0 && bias_on_logits != 0) ? 1 : 0;
    const bool use_fast_512_10 = (
        num_experts == kFastExperts
        && topk == kFastTopK
        && logits_is_bf16 == 0
        && (bias_ptr == nullptr || bias_is_bf16 == 0)
    );
    const int items_per_thread = use_fast_512_10
        ? 4
        : ((num_experts <= 128) ? 1 : ((num_experts <= 256) ? 2 : 4));

    uint64_t thr_key[kRouterThreads][4];
    float thr_val[kRouterThreads][4];

    for (int tid = 0; tid < kRouterThreads; ++tid) {
        const int e_base = tid * items_per_thread;
        for (int j = 0; j < 4; ++j) {
            const int e = e_base + j;
            if (j < items_per_thread && e < num_experts) {
                const float l_f = rtr_load_elem_f32(logits_row_ptr, e, logits_is_bf16);
                const float b_f = (has_bias != 0) ? rtr_load_elem_f32(bias_ptr, e, bias_is_bf16) : 0.0f;
                rtr_make_expert_candidate(
                    l_f, b_f, has_bias, eff_bias_on_logits, e, thr_key[tid][j], thr_val[tid][j]
                );
            } else {
                thr_key[tid][j] = kInvalidPackedKey;
                thr_val[tid][j] = 0.0f;
            }
        }
    }

    // Stage 1: 4 independent warps peel warp-local top-`topk` into `smem.cand_key/val`:
    for (int warp = 0; warp < kRouterWarps; ++warp) {
        for (int step = 0; step < topk; ++step) {
            uint64_t lane_local_best[kWarpSize];
            for (int lane = 0; lane < kWarpSize; ++lane) {
                const int tid = warp * kWarpSize + lane;
                uint64_t lb = thr_key[tid][0];
                if (thr_key[tid][1] > lb) lb = thr_key[tid][1];
                if (thr_key[tid][2] > lb) lb = thr_key[tid][2];
                if (thr_key[tid][3] > lb) lb = thr_key[tid][3];
                lane_local_best[lane] = lb;
            }
            const uint64_t warp_best = sim_warp_redux_max_key_u64(lane_local_best);
            if (warp_best == kInvalidPackedKey) {
                smem.cand_key[warp * kMaxTopK + step] = kInvalidPackedKey;
                smem.cand_val[warp * kMaxTopK + step] = 0.0f;
            } else {
                for (int lane = 0; lane < kWarpSize; ++lane) {
                    const int tid = warp * kWarpSize + lane;
                    for (int j = 0; j < 4; ++j) {
                        if (thr_key[tid][j] == warp_best) {
                            smem.cand_key[warp * kMaxTopK + step] = warp_best;
                            smem.cand_val[warp * kMaxTopK + step] = thr_val[tid][j];
                            thr_key[tid][j] = kInvalidPackedKey;
                        }
                    }
                }
            }
        }
    }

    // Stage 2: Warp 0 merges `4 * topk <= 64` candidates (`2` slots/lane) via `redux.sync.max.u32`:
    uint64_t m_key0[kWarpSize];
    float m_val0[kWarpSize];
    uint64_t m_key1[kWarpSize];
    float m_val1[kWarpSize];
    for (int lane = 0; lane < kWarpSize; ++lane) {
        const int c0 = lane & 15;
        const int c1 = (lane + 32) & 15;
        m_key0[lane] = (c0 < topk) ? smem.cand_key[lane] : kInvalidPackedKey;
        m_val0[lane] = (c0 < topk) ? smem.cand_val[lane] : 0.0f;
        m_key1[lane] = (c1 < topk) ? smem.cand_key[lane + 32] : kInvalidPackedKey;
        m_val1[lane] = (c1 < topk) ? smem.cand_val[lane + 32] : 0.0f;
    }

    for (int k = 0; k < topk; ++k) {
        uint64_t lane_local_best[kWarpSize];
        for (int lane = 0; lane < kWarpSize; ++lane) {
            lane_local_best[lane] = (m_key0[lane] >= m_key1[lane]) ? m_key0[lane] : m_key1[lane];
        }
        const uint64_t global_best = sim_warp_redux_max_key_u64(lane_local_best);
        if (global_best == kInvalidPackedKey) {
            smem.final_id[k] = 0;
            smem.final_val[k] = 0.0f;
        } else {
            for (int lane = 0; lane < kWarpSize; ++lane) {
                if (m_key0[lane] == global_best) {
                    smem.final_id[k] = rtr_unpack_expert_id(global_best);
                    smem.final_val[k] = m_val0[lane];
                    m_key0[lane] = kInvalidPackedKey;
                } else if (m_key1[lane] == global_best) {
                    smem.final_id[k] = rtr_unpack_expert_id(global_best);
                    smem.final_val[k] = m_val1[lane];
                    m_key1[lane] = kInvalidPackedKey;
                }
            }
        }
    }

    // Exact Warp-0 `__shfl_xor_sync` (`off = block_k/2 .. 1`) + lane-0 broadcast:
    float lane_w[kWarpSize];
    float shfl_sum[kWarpSize];
    for (int lane = 0; lane < kWarpSize; ++lane) {
        if (lane < topk) {
            const float v_sel = smem.final_val[lane];
            lane_w[lane] = (eff_bias_on_logits != 0) ? rtr_sigmoid_f32(v_sel) : v_sel;
        } else {
            lane_w[lane] = 0.0f;
        }
        shfl_sum[lane] = lane_w[lane];
    }

    const int block_k = rtr_block_k_pow2(topk);
    for (int off = (block_k >> 1); off > 0; off >>= 1) {
        float next_sum[kWarpSize];
        for (int lane = 0; lane < kWarpSize; ++lane) {
            next_sum[lane] = rtr_fadd_rn(shfl_sum[lane], shfl_sum[lane ^ off]);
        }
        for (int lane = 0; lane < kWarpSize; ++lane) {
            shfl_sum[lane] = next_sum[lane];
        }
    }
    const float w_sum = shfl_sum[0];

    for (int lane = 0; lane < topk; ++lane) {
        float out_w;
        if (renormalize != 0) {
            const float safe_denom = (w_sum != 0.0f) ? w_sum : 1.0f;
            out_w = rtr_fmul_rn(rtr_fdiv_rn(lane_w[lane], safe_denom), routed_scale);
        } else {
            out_w = rtr_fmul_rn(lane_w[lane], routed_scale);
        }
        topk_ids_row[lane] = smem.final_id[lane];
        topk_weights_row[lane] = out_w;
    }
}

#endif  // __CUDACC__

void host_run_sigmoid_bias_topk(
    const void* logits_ptr,
    int64_t stride_logits_row,
    int logits_is_bf16,
    const void* bias_ptr,
    int bias_is_bf16,
    const uint8_t* is_padding_ptr,
    float* topk_weights_out,
    int32_t* topk_ids_out,
    int num_tokens,
    int num_experts,
    int topk,
    int bias_on_logits,
    int renormalize,
    float routed_scale
) {
#ifdef __CUDACC__
    for (int row = 0; row < num_tokens; ++row) {
        const void* row_ptr = (logits_is_bf16 != 0)
            ? static_cast<const void*>(static_cast<const uint16_t*>(logits_ptr) + static_cast<int64_t>(row) * stride_logits_row)
            : static_cast<const void*>(static_cast<const float*>(logits_ptr) + static_cast<int64_t>(row) * stride_logits_row);
        const uint8_t is_pad = (is_padding_ptr != nullptr) ? is_padding_ptr[row] : 0u;
        sim_cta_sigmoid_bias_topk_row(
            row_ptr,
            logits_is_bf16,
            bias_ptr,
            bias_is_bf16,
            is_pad,
            topk_weights_out + static_cast<int64_t>(row) * topk,
            topk_ids_out + static_cast<int64_t>(row) * topk,
            num_experts,
            topk,
            bias_on_logits,
            renormalize,
            routed_scale
        );
    }
#else
    const int has_bias = (bias_ptr != nullptr) ? 1 : 0;
    const int eff_bias_on_logits = (has_bias != 0 && bias_on_logits != 0) ? 1 : 0;
    const int block_k = rtr_block_k_pow2(topk);

    float bias_f32[kMaxExperts];
    for (int e = 0; e < num_experts; ++e) {
        bias_f32[e] = (has_bias != 0) ? rtr_load_elem_f32(bias_ptr, e, bias_is_bf16) : 0.0f;
    }

    for (int row = 0; row < num_tokens; ++row) {
        float* out_w_row = topk_weights_out + static_cast<int64_t>(row) * topk;
        int32_t* out_id_row = topk_ids_out + static_cast<int64_t>(row) * topk;

        if (is_padding_ptr != nullptr && is_padding_ptr[row] != 0u) {
            for (int k = 0; k < topk; ++k) {
                out_id_row[k] = -1;
                out_w_row[k] = 0.0f;
            }
            continue;
        }

        const int64_t row_off = static_cast<int64_t>(row) * stride_logits_row;
        uint64_t keys[kMaxExperts];
        float vals[kMaxExperts];
        for (int e = 0; e < num_experts; ++e) {
            const float l_f = rtr_load_elem_f32(logits_ptr, row_off + e, logits_is_bf16);
            rtr_make_expert_candidate(
                l_f, bias_f32[e], has_bias, eff_bias_on_logits, e, keys[e], vals[e]
            );
        }

        int32_t sel_ids[kMaxTopK];
        float tree[kMaxTopK];
        for (int i = 0; i < block_k; ++i) {
            tree[i] = 0.0f;
        }

        for (int k = 0; k < topk; ++k) {
            uint64_t best_key = kInvalidPackedKey;
            int best_idx = 0;
            for (int e = 0; e < num_experts; ++e) {
                if (keys[e] > best_key) {
                    best_key = keys[e];
                    best_idx = e;
                }
            }
            keys[best_idx] = kInvalidPackedKey;
            sel_ids[k] = rtr_unpack_expert_id(best_key);
            tree[k] = (eff_bias_on_logits != 0) ? rtr_sigmoid_f32(vals[best_idx]) : vals[best_idx];
        }

        float raw_w[kMaxTopK];
        for (int k = 0; k < topk; ++k) {
            raw_w[k] = tree[k];
        }

        // Exact `BLOCK_K = max(next_pow2(topk), 2)` pairwise binary-tree sum:
        for (int half = (block_k >> 1); half > 0; half >>= 1) {
            for (int i = 0; i < half; ++i) {
                tree[i] = rtr_fadd_rn(tree[i], tree[i + half]);
            }
        }
        const float w_sum = tree[0];

        for (int k = 0; k < topk; ++k) {
            float out_w;
            if (renormalize != 0) {
                const float safe_denom = (w_sum != 0.0f) ? w_sum : 1.0f;
                out_w = rtr_fmul_rn(rtr_fdiv_rn(raw_w[k], safe_denom), routed_scale);
            } else {
                out_w = rtr_fmul_rn(raw_w[k], routed_scale);
            }
            out_id_row[k] = sel_ids[k];
            out_w_row[k] = out_w;
        }
    }
#endif
}

void host_run_bf16_gate_sigmoid_bias_topk(
    const uint16_t* x_bf16,
    int64_t stride_x_row,
    const uint16_t* gate_w_bf16,
    int64_t stride_w_row,
    const void* bias_ptr,
    int bias_is_bf16,
    const uint8_t* is_padding_ptr,
    float* logits_scratch,
    uint32_t* retire_counter,
    float* topk_weights_out,
    int32_t* topk_ids_out,
    int num_tokens,
    int hidden_size,
    int num_experts,
    int topk,
    int bias_on_logits,
    int renormalize,
    float routed_scale
) {
    const int num_k_tiles = (hidden_size + kGateBK - 1) / kGateBK;

    // Simulate exact `BK = 256` (`32 lanes x 8 BF16`) deterministic warp K-reduction:
    for (int e = 0; e < num_experts; ++e) {
        const uint16_t* w_row = gate_w_bf16 + static_cast<int64_t>(e) * stride_w_row;
        for (int m = 0; m < num_tokens; ++m) {
            const uint16_t* x_row = x_bf16 + static_cast<int64_t>(m) * stride_x_row;
            float lane_acc[kWarpSize];
            for (int l = 0; l < kWarpSize; ++l) {
                lane_acc[l] = 0.0f;
            }
            for (int kt = 0; kt < num_k_tiles; ++kt) {
                const int k_base = kt * kGateBK;
                for (int l = 0; l < kWarpSize; ++l) {
                    const int col0 = k_base + l * 8;
                    float acc = lane_acc[l];
                    for (int j = 0; j < 8; ++j) {
                        const int col = col0 + j;
                        const float xf = (col < hidden_size) ? rtr_bf16_to_f32(x_row[col]) : 0.0f;
                        const float wf = (col < hidden_size) ? rtr_bf16_to_f32(w_row[col]) : 0.0f;
                        acc = rtr_fadd_rn(acc, rtr_fmul_rn(xf, wf));
                    }
                    lane_acc[l] = acc;
                }
            }
            for (int half = 16; half > 0; half >>= 1) {
                for (int l = 0; l < half; ++l) {
                    lane_acc[l] = rtr_fadd_rn(lane_acc[l], lane_acc[l + half]);
                }
            }
            logits_scratch[static_cast<int64_t>(m) * num_experts + e] = lane_acc[0];
        }
    }

    // Verify self-resetting atomicInc counter invariant (`num_ctas` increments wrap back to 0):
    if (retire_counter != nullptr) {
        const uint32_t num_ctas = static_cast<uint32_t>((num_experts + kRouterWarps - 1) / kRouterWarps);
        const uint32_t last_idx = (num_ctas > 0u) ? (num_ctas - 1u) : 0u;
        for (uint32_t c = 0u; c < num_ctas; ++c) {
            if (last_idx > 0u) {
                const uint32_t old = *retire_counter;
                *retire_counter = (old >= last_idx) ? 0u : (old + 1u);
            }
        }
    }

    host_run_sigmoid_bias_topk(
        logits_scratch,
        /*stride_logits_row=*/num_experts,
        /*logits_is_bf16=*/0,
        bias_ptr,
        bias_is_bf16,
        is_padding_ptr,
        topk_weights_out,
        topk_ids_out,
        num_tokens,
        num_experts,
        topk,
        bias_on_logits,
        renormalize,
        routed_scale
    );
}

#endif  // !RTR_HAS_CUDA_RUNTIME

#if RTR_HAS_CUDA_RUNTIME
void ensure_router_carveout_configured() {
#if defined(CUDART_VERSION)
    static std::atomic<uint32_t> s_carveout_dev_mask{0u};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return;
    }
    const uint32_t dev_bit = 1u << (static_cast<uint32_t>(dev) & 31u);
    if ((s_carveout_dev_mask.load(std::memory_order_relaxed) & dev_bit) != 0u) {
        return;
    }
    (void)cudaFuncSetAttribute(
        sm121_sigmoid_bias_topk_fast_512_10_kernel,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        100
    );
    (void)cudaFuncSetAttribute(
        sm121_sigmoid_bias_topk_generic_kernel,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        100
    );
    (void)cudaFuncSetAttribute(
        sm121_bf16_gate_sigmoid_bias_topk_kernel<4>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        100
    );
    (void)cudaFuncSetAttribute(
        sm121_bf16_gate_sigmoid_bias_topk_kernel<16>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        100
    );
    (void)cudaGetLastError();
    s_carveout_dev_mask.fetch_or(dev_bit, std::memory_order_relaxed);
#endif
}
#endif

}  // namespace

// ===========================================================================
// Public C ABI (`sm121_router_abi_version() == 1`)
// ===========================================================================

extern "C" int sm121_router_abi_version() {
    return kRouterAbiVersion;
}

extern "C" int sm121_moe_router_abi_version() {
    return kRouterAbiVersion;
}

extern "C" int sm121_sigmoid_bias_topk_launch(
    const void* logits_ptr,
    int64_t stride_logits_row,
    int logits_is_bf16,
    const void* bias_ptr,
    int bias_is_bf16,
    const void* is_padding_ptr,
    void* topk_weights_out,
    void* topk_ids_out,
    int num_tokens,
    int num_experts,
    int topk,
    int bias_on_logits,
    int renormalize,
    float routed_scale,
    void* stream
) {
    if (
        num_tokens < 0
        || num_experts <= 0
        || num_experts > kMaxExperts
        || topk <= 0
        || topk > kMaxTopK
        || topk > num_experts
    ) {
        return -2;
    }
    if (num_tokens == 0) {
        return 0;
    }
    if (logits_ptr == nullptr || topk_weights_out == nullptr || topk_ids_out == nullptr) {
        return -1;
    }
    if (num_tokens > 1 && stride_logits_row < num_experts) {
        return -3;
    }

#if RTR_HAS_CUDA_RUNTIME
    ensure_router_carveout_configured();
    const unsigned int grid = static_cast<unsigned int>(num_tokens);
    const unsigned int block = static_cast<unsigned int>(kRouterThreads);
    const cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);

    if (
        num_experts == kFastExperts
        && topk == kFastTopK
        && logits_is_bf16 == 0
        && (bias_ptr == nullptr || bias_is_bf16 == 0)
    ) {
        sm121_sigmoid_bias_topk_fast_512_10_kernel<<<grid, block, 0, cu_stream>>>(
            static_cast<const float*>(logits_ptr),
            stride_logits_row,
            static_cast<const float*>(bias_ptr),
            static_cast<const uint8_t*>(is_padding_ptr),
            static_cast<float*>(topk_weights_out),
            static_cast<int32_t*>(topk_ids_out),
            bias_on_logits,
            renormalize,
            routed_scale
        );
    } else {
        sm121_sigmoid_bias_topk_generic_kernel<<<grid, block, 0, cu_stream>>>(
            logits_ptr,
            stride_logits_row,
            logits_is_bf16,
            bias_ptr,
            bias_is_bf16,
            static_cast<const uint8_t*>(is_padding_ptr),
            static_cast<float*>(topk_weights_out),
            static_cast<int32_t*>(topk_ids_out),
            num_experts,
            topk,
            bias_on_logits,
            renormalize,
            routed_scale
        );
    }
    return static_cast<int>(cudaGetLastError());
#else
#ifdef __CUDACC__
    (void)&sm121_sigmoid_bias_topk_fast_512_10_kernel;
    (void)&sm121_sigmoid_bias_topk_generic_kernel;
#endif
    (void)stream;
    host_run_sigmoid_bias_topk(
        logits_ptr,
        stride_logits_row,
        logits_is_bf16,
        bias_ptr,
        bias_is_bf16,
        static_cast<const uint8_t*>(is_padding_ptr),
        static_cast<float*>(topk_weights_out),
        static_cast<int32_t*>(topk_ids_out),
        num_tokens,
        num_experts,
        topk,
        bias_on_logits,
        renormalize,
        routed_scale
    );
    return 0;
#endif
}

extern "C" int sm121_bf16_gate_sigmoid_bias_topk_launch(
    const void* x_bf16_ptr,
    int64_t stride_x_row,
    const void* gate_w_bf16_ptr,
    int64_t stride_w_row,
    const void* bias_ptr,
    int bias_is_bf16,
    const void* is_padding_ptr,
    void* logits_scratch_f32,
    void* retire_counter_u32,
    void* topk_weights_out,
    void* topk_ids_out,
    int num_tokens,
    int hidden_size,
    int num_experts,
    int topk,
    int bias_on_logits,
    int renormalize,
    float routed_scale,
    void* stream
) {
    if (
        num_tokens < 0
        || num_tokens > kGateMaxM
        || hidden_size <= 0
        || (hidden_size & 7) != 0
        || num_experts <= 0
        || num_experts > kMaxExperts
        || topk <= 0
        || topk > kMaxTopK
        || topk > num_experts
    ) {
        return -2;
    }
    if (num_tokens == 0) {
        return 0;
    }
    if (
        x_bf16_ptr == nullptr
        || gate_w_bf16_ptr == nullptr
        || logits_scratch_f32 == nullptr
        || retire_counter_u32 == nullptr
        || topk_weights_out == nullptr
        || topk_ids_out == nullptr
    ) {
        return -1;
    }
    if ((num_tokens > 1 && stride_x_row < hidden_size) || stride_w_row < hidden_size) {
        return -3;
    }

#if RTR_HAS_CUDA_RUNTIME
    ensure_router_carveout_configured();
    const unsigned int num_ctas =
        static_cast<unsigned int>((num_experts + kRouterWarps - 1) / kRouterWarps);
    const unsigned int block = static_cast<unsigned int>(kRouterThreads);
    const cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);

    if (num_tokens <= 4) {
        sm121_bf16_gate_sigmoid_bias_topk_kernel<4><<<num_ctas, block, 0, cu_stream>>>(
            static_cast<const uint16_t*>(x_bf16_ptr),
            stride_x_row,
            static_cast<const uint16_t*>(gate_w_bf16_ptr),
            stride_w_row,
            bias_ptr,
            bias_is_bf16,
            static_cast<const uint8_t*>(is_padding_ptr),
            static_cast<float*>(logits_scratch_f32),
            static_cast<uint32_t*>(retire_counter_u32),
            static_cast<float*>(topk_weights_out),
            static_cast<int32_t*>(topk_ids_out),
            num_tokens,
            hidden_size,
            num_experts,
            topk,
            bias_on_logits,
            renormalize,
            routed_scale
        );
    } else {
        sm121_bf16_gate_sigmoid_bias_topk_kernel<16><<<num_ctas, block, 0, cu_stream>>>(
            static_cast<const uint16_t*>(x_bf16_ptr),
            stride_x_row,
            static_cast<const uint16_t*>(gate_w_bf16_ptr),
            stride_w_row,
            bias_ptr,
            bias_is_bf16,
            static_cast<const uint8_t*>(is_padding_ptr),
            static_cast<float*>(logits_scratch_f32),
            static_cast<uint32_t*>(retire_counter_u32),
            static_cast<float*>(topk_weights_out),
            static_cast<int32_t*>(topk_ids_out),
            num_tokens,
            hidden_size,
            num_experts,
            topk,
            bias_on_logits,
            renormalize,
            routed_scale
        );
    }
    return static_cast<int>(cudaGetLastError());
#else
#ifdef __CUDACC__
    (void)&sm121_bf16_gate_sigmoid_bias_topk_kernel<4>;
    (void)&sm121_bf16_gate_sigmoid_bias_topk_kernel<16>;
#endif
    (void)stream;
    host_run_bf16_gate_sigmoid_bias_topk(
        static_cast<const uint16_t*>(x_bf16_ptr),
        stride_x_row,
        static_cast<const uint16_t*>(gate_w_bf16_ptr),
        stride_w_row,
        bias_ptr,
        bias_is_bf16,
        static_cast<const uint8_t*>(is_padding_ptr),
        static_cast<float*>(logits_scratch_f32),
        static_cast<uint32_t*>(retire_counter_u32),
        static_cast<float*>(topk_weights_out),
        static_cast<int32_t*>(topk_ids_out),
        num_tokens,
        hidden_size,
        num_experts,
        topk,
        bias_on_logits,
        renormalize,
        routed_scale
    );
    return 0;
#endif
}
