// SPDX-License-Identifier: Apache-2.0
// Fused SM121 `SparknetDirectHandle` one-shot RoCEv2 `all_reduce` + 3-stream FP32
// `WideResidual` write/read + dual `RMSNorm` + standalone Doorbell-First MoE staging/reduce
// + GB10 `24 MiB` Persisting-L2 `WideResidual` stream window + AoT `704`-thread local
// in-place `WideResidual` + 2-kernel PDL Target Trunk Prologue (`ABI v5`, `H = 5632`).
//
// Architecture & Attribution:
// - Direct RDMA staging, modulo-resetting arbitrary-grid doorbell/poller/tail
//   protocol (`SparknetDirectHandle`, `roce_doorbell_anygrid`, `roce_wait_peers_anygrid`,
//   `roce_tail_anygrid`, single-CTA `fence.acq_rel.sys`), and `0-ULP` rank-ordered
//   (`source = 0 .. world - 1`) FP32 reduction adapted from Christopher Owen's
//   `christopherowen/dgx-spark-networking` (`sparknet` v0.9.4+ patches 0001..0005,
//   Apache-2.0) and `christopherowen/spark-ds41f`.
// - Wave-9 Track 9B (`sparknet_direct_stage_doorbell_launch` +
//   `sparknet_direct_wait_reduce_bf16_launch`): decouples 1-wave (`<= 48` CTAs, `~1.5 us`)
//   `bf16[M, 1536]` staging + ConnectX-7 doorbell (`ctrl[0] = seq`) from the `0-ULP`
//   rank-ordered FP32 wait+reduce consumer so `MistralLatentMoE.shared_experts` runs
//   on all 48 SMs on a single stream `S_main` (`0` side streams, `-148` event nodes/step)
//   while CPU-19 proxy + dual ConnectX-7 200 GbE RDMA transfers complete in flight.
// - Wave-9 Track 9C (`frwr_configure_persisting_l2`, `frwr_reset_stream_access_policy`,
//   `frwr_copy_and_pin_streams_f32_launch`, `fused_roce_wideresidual_v2_launch`):
//   configures GB10's `cudaLimitPersistingL2CacheSize` (`18 MiB` default so `15.26 MiB`
//   `FFN` `L2::evict_last` weight prefetch and `1.03 MiB` `P_streams[:16]` coexist) and
//   attaches `cudaLaunchAttributeAccessPolicyWindow` (`hitRatio = 1.0f`,
//   `hitProp = cudaAccessPropertyPersisting`, `missProp = cudaAccessPropertyStreaming`)
//   strictly on the `WideResidual` consumer launch (`cfg_cons`) and Block-0 copy+pin launch.
// - Two-kernel SM121 Programmatic Dependent Launch (`cudaLaunchKernelEx` with
//   `cudaLaunchAttributeProgrammaticStreamSerialization` + `griddepcontrol`):
//   1. `roce_stage_doorbell_producer_kernel` (`<= 48` CTAs = 1 wave) stages `[M, H]`
//      BF16 partials into SparkNet's L2-cached UMA `send[seq & 1]` slot, rings the
//      ConnectX-7 proxy doorbell (`ctrl[0] = seq`), and triggers PDL dependents.
//   2. `fused_roce_wideresidual_h5632_consumer_kernel` (`M` CTAs, `704` threads = `22` warps
//      at `__launch_bounds__(704, 1)` -> up to `92` registers/thread = `0` local/stack
//      register spills across `48` SMs for `H = 5632`) preloads `[M, 3 * H]` FP32
//      `residual_streams`, `gamma1`, `gamma2`, `extra_update`, and dynamic stream logits
//      BEFORE `griddepcontrol.wait` so reads overlap with the `~18 us` RDMA wire flight.
// - SM121 PDL Coherent Global Load Invariant (Credit: Christopher Owen,
//   `2026-12-28-early-constant-reads`): CUDA's PTX memory model does NOT invalidate
//   the non-coherent constant/RO cache (`LDG.E.CONSTANT`) at `griddepcontrol.wait`.
//   Every dynamic buffer read before or across `pdl_wait()` omits pointer qualification
//   that would invite non-coherent caching and issues explicit coherent `ld.global.*`
//   inline PTX so 92-sublayer in-place CUDA-Graph replays never observe stale lines.
//
// Build (SM121 GPU):
//   nvcc -O3 -arch=sm_121 -std=c++17 -shared -Xcompiler -fPIC -cudart shared \
//     fused_roce_wideresidual.cu -o /opt/spark-nemochonk/libfused_roce_wideresidual.so
//
// Build (Offline C++17 Host Simulator):
//   clang++ -x c++ -O2 -std=c++17 -ffp-contract=off -Wall -Wextra -Werror -shared -fPIC \
//     fused_roce_wideresidual.cu -o libfused_roce_wideresidual_host.so

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif

namespace {

constexpr uint32_t kRoceModeExchange = 0x80000000u;
constexpr uint32_t kRoceModeSingleLane = 0x40000000u;
[[maybe_unused]] constexpr int kRoceCtrlTimeoutUs = 28;
[[maybe_unused]] constexpr int kRoceCtrlWaitedUs = 32;

struct roce_pack {
    uint32_t w[4];
};

}  // namespace

#ifdef __CUDACC__

namespace {

__device__ __forceinline__ uint8_t* roce_ptr(uint64_t address) {
    return reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(address));
}

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ uint32_t roce_ld_relaxed_gpu_u32(const void* p) {
    uint32_t v;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ uint32_t roce_ld_relaxed_sys_u32(const void* p) {
    uint32_t v;
    asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ uint32_t roce_atomic_inc_relaxed_gpu_u32(void* p, uint32_t limit) {
    uint32_t prior;
    asm volatile("atom.relaxed.gpu.global.inc.u32 %0, [%1], %2;" : "=r"(prior) : "l"(p), "r"(limit) : "memory");
    return prior;
}

__device__ __forceinline__ uint32_t roce_atomic_inc_acq_rel_gpu_u32(void* p, uint32_t limit) {
    uint32_t prior;
    asm volatile("atom.acq_rel.gpu.global.inc.u32 %0, [%1], %2;" : "=r"(prior) : "l"(p), "r"(limit) : "memory");
    return prior;
}

__device__ __forceinline__ void roce_st_release_gpu_u32(void* p, uint32_t x) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(x) : "memory");
}

__device__ __forceinline__ void roce_st_relaxed_sys_u32(void* p, uint32_t x) {
    asm volatile("st.relaxed.sys.global.u32 [%0], %1;" :: "l"(p), "r"(x) : "memory");
}

__device__ __forceinline__ void roce_st_release_sys_u32(void* p, uint32_t x) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(x) : "memory");
}

__device__ __forceinline__ void roce_fence_acq_rel_sys() {
    asm volatile("fence.acq_rel.sys;" ::: "memory");
}

__device__ __forceinline__ void roce_fence_acq_rel_gpu() {
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
}

__device__ __forceinline__ void roce_fence_sc_sys() {
    asm volatile("fence.sc.sys;" ::: "memory");
}

__device__ __forceinline__ uint64_t roce_globaltimer() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__device__ __forceinline__ void roce_trap() {
    asm volatile("trap;");
}

__device__ __forceinline__ roce_pack roce_ld_global_pack(const void* src) {
    roce_pack p;
#ifdef __CUDA_ARCH__
    asm volatile(
        "ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(p.w[0]), "=r"(p.w[1]), "=r"(p.w[2]), "=r"(p.w[3])
        : "l"(src)
        : "memory"
    );
#else
    std::memcpy(&p, src, sizeof(roce_pack));
#endif
    return p;
}

__device__ __forceinline__ float roce_ld_global_coherent_f32(const float* src) {
#ifdef __CUDA_ARCH__
    float v;
    asm volatile("ld.global.f32 %0, [%1];" : "=f"(v) : "l"(src) : "memory");
    return v;
#else
    float v;
    std::memcpy(&v, src, sizeof(float));
    return v;
#endif
}

__device__ __forceinline__ int32_t roce_ld_global_coherent_i32(const int32_t* src) {
#ifdef __CUDA_ARCH__
    uint32_t v;
    asm volatile("ld.global.b32 %0, [%1];" : "=r"(v) : "l"(src) : "memory");
    return static_cast<int32_t>(v);
#else
    int32_t v;
    std::memcpy(&v, src, sizeof(int32_t));
    return v;
#endif
}

__device__ __forceinline__ int64_t roce_ld_global_coherent_i64(const int64_t* src) {
#ifdef __CUDA_ARCH__
    uint64_t v;
    asm volatile("ld.global.b64 %0, [%1];" : "=l"(v) : "l"(src) : "memory");
    return static_cast<int64_t>(v);
#else
    int64_t v;
    std::memcpy(&v, src, sizeof(int64_t));
    return v;
#endif
}

__device__ __forceinline__ float4 roce_ld_global_coherent_f32x4(const float* src) {
#ifdef __CUDA_ARCH__
    if ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) {
        float4 v;
        asm volatile(
            "ld.global.v4.f32 {%0, %1, %2, %3}, [%4];"
            : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
            : "l"(src)
            : "memory"
        );
        return v;
    }
    return make_float4(
        roce_ld_global_coherent_f32(src + 0),
        roce_ld_global_coherent_f32(src + 1),
        roce_ld_global_coherent_f32(src + 2),
        roce_ld_global_coherent_f32(src + 3)
    );
#else
    float4 v;
    std::memcpy(&v, src, sizeof(float4));
    return v;
#endif
}

__device__ __forceinline__ void roce_st_global_coherent_f32(float* dst, float v) {
#ifdef __CUDA_ARCH__
    asm volatile("st.global.f32 [%0], %1;" :: "l"(dst), "f"(v) : "memory");
#else
    std::memcpy(dst, &v, sizeof(float));
#endif
}

__device__ __forceinline__ void roce_st_global_coherent_f32x4(
    float* dst,
    float x,
    float y,
    float z,
    float w
) {
#ifdef __CUDA_ARCH__
    if ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) {
        asm volatile(
            "st.global.v4.f32 [%0], {%1, %2, %3, %4};"
            :: "l"(dst), "f"(x), "f"(y), "f"(z), "f"(w)
            : "memory"
        );
        return;
    }
    roce_st_global_coherent_f32(dst + 0, x);
    roce_st_global_coherent_f32(dst + 1, y);
    roce_st_global_coherent_f32(dst + 2, z);
    roce_st_global_coherent_f32(dst + 3, w);
#else
    const float4 v = make_float4(x, y, z, w);
    std::memcpy(dst, &v, sizeof(float4));
#endif
}

__device__ __forceinline__ roce_pack roce_ld_relaxed_sys_pack(const void* src) {
    roce_pack p;
    asm volatile(
        "ld.relaxed.sys.global.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(p.w[0]), "=r"(p.w[1]), "=r"(p.w[2]), "=r"(p.w[3])
        : "l"(src)
        : "memory"
    );
    return p;
}

__device__ __forceinline__ void roce_st_global_pack(void* dst, roce_pack p) {
    asm volatile(
        "st.global.v4.u32 [%0], {%1, %2, %3, %4};"
        :: "l"(dst), "r"(p.w[0]), "r"(p.w[1]), "r"(p.w[2]), "r"(p.w[3])
        : "memory"
    );
}

__device__ __forceinline__ void roce_unpack_bf16x2(uint32_t w, float& lo, float& hi) {
    asm(
        "{\n\t.reg .b16 l, h;\n\tmov.b32 {l, h}, %2;\n\tcvt.f32.bf16 %0, l;\n\tcvt.f32.bf16 %1, h;\n}"
        : "=f"(lo), "=f"(hi)
        : "r"(w)
    );
}

__device__ __forceinline__ uint32_t roce_pack_f32x2_to_bf16x2(float lo, float hi) {
    uint32_t w;
    asm(
        "{\n\t.reg .b16 l, h;\n\tcvt.rn.bf16.f32 l, %1;\n\tcvt.rn.bf16.f32 h, %2;\n\tmov.b32 %0, {l, h};\n}"
        : "=r"(w)
        : "f"(lo), "f"(hi)
    );
    return w;
}

__device__ __forceinline__ float round_f32_to_bf16_f32(float x) {
    uint32_t bits = __float_as_uint(x);
    if ((bits & 0x7FFFFFFFu) <= 0x7F800000u) {
        uint32_t lsb = (bits >> 16) & 1u;
        bits += 0x7FFFu + lsb;
    }
    return __uint_as_float(bits & 0xFFFF0000u);
}

__device__ __forceinline__ uint32_t roce_wait_until_eq_acquire_sys(
    const void* p,
    uint32_t expected,
    const uint8_t* ctrl
) {
    uint64_t start = 0ull, limit = 0ull;
    for (uint32_t polls = 1u;; ++polls) {
        uint32_t seen;
        asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(seen) : "l"(p) : "memory");
        if (seen == expected) {
            return 0u;
        }
        if ((polls & 63u) == 0u) {
            uint64_t now = roce_globaltimer();
            if (start == 0ull) {
                start = now;
                limit = 1000ull * static_cast<uint64_t>(roce_ld_relaxed_sys_u32(ctrl + kRoceCtrlTimeoutUs));
            } else if (now - start >= limit) {
                uint32_t waited = static_cast<uint32_t>((now - start) / 1000ull);
                return waited == 0u ? 1u : waited;
            }
        }
    }
}

__device__ __forceinline__ void roce_wait_device_eq(
    const void* word,
    uint32_t seq,
    const uint8_t* ctrl
) {
    uint64_t start = 0ull, limit = 0ull;
    for (uint32_t polls = 1u;; ++polls) {
        uint32_t seen;
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(seen) : "l"(word) : "memory");
        if (seen == seq) {
            return;
        }
        if ((polls & 63u) == 0u) {
            uint64_t now = roce_globaltimer();
            if (start == 0ull) {
                start = now;
                limit = 1000ull * static_cast<uint64_t>(roce_ld_relaxed_sys_u32(ctrl + kRoceCtrlTimeoutUs));
            } else if (now - start >= limit) {
                roce_trap();
            }
        }
    }
}

// Matches `patches/sparknet/0002` + `0005` (`roce_doorbell_anygrid` with single system-scope fence).
__device__ __forceinline__ uint32_t roce_doorbell_anygrid_rt(
    void* stage_counter,
    uint32_t grid,
    uint8_t* ctrl,
    uint32_t nbytes,
    uint32_t seq,
    int single_lane_max_bytes,
    void* rung
) {
    if (grid > 1u) {
        roce_fence_acq_rel_gpu();
        uint32_t prior = roce_atomic_inc_acq_rel_gpu_u32(stage_counter, grid - 1u);
        if (prior != grid - 1u) {
            return 0u;
        }
    }
    roce_fence_acq_rel_sys();
    uint32_t raw = nbytes;
    if (
        single_lane_max_bytes > 0
        && (raw & ~(kRoceModeExchange | kRoceModeSingleLane)) <= static_cast<uint32_t>(single_lane_max_bytes)
    ) {
        raw |= kRoceModeSingleLane;
    }
    const int64_t slot = static_cast<int64_t>(seq & 1u);
    roce_st_relaxed_sys_u32(ctrl + 4, raw);
    roce_st_relaxed_sys_u32(ctrl + 16 + slot * 4, raw);
    roce_st_release_sys_u32(ctrl, seq);
    if (rung != nullptr) {
        roce_st_release_gpu_u32(rung, seq);
    }
    return 1u;
}

__device__ __forceinline__ void roce_wait_flags_rt(
    int tidx,
    const uint8_t* flags,
    uint32_t seq,
    uint8_t* ctrl,
    uint32_t nbytes,
    int world,
    int rank,
    int lanes,
    int neighbor_lanes,
    int ring4,
    int single_lane_max_bytes,
    int slots,
    int flag_stride
) {
    if (tidx < world * lanes) {
        const int peer = tidx / lanes;
        const int hca = tidx - peer * lanes;
        bool active = (peer != rank);
        if (neighbor_lanes != lanes) {
            active = active && ((peer == (rank + 2) % world) || (hca < neighbor_lanes));
        }
        if (single_lane_max_bytes > 0 && nbytes <= static_cast<uint32_t>(single_lane_max_bytes)) {
            if (ring4 != 0) {
                active = active && (hca < ((peer == (rank + 2) % world) ? 2 : 1));
            } else {
                active = active && (hca == 0);
            }
        }
        if (active) {
            const int64_t slot = static_cast<int64_t>(seq & 1u);
            const uint8_t* flag = flags +
                (((static_cast<int64_t>(peer) * slots + slot) * lanes + hca) * flag_stride);
            const uint32_t waited = roce_wait_until_eq_acquire_sys(flag, seq, ctrl);
            if (waited != 0u) {
                roce_st_relaxed_sys_u32(ctrl + 12, static_cast<uint32_t>(peer));
                roce_st_relaxed_sys_u32(ctrl + 24, static_cast<uint32_t>(hca));
                roce_st_relaxed_sys_u32(ctrl + kRoceCtrlWaitedUs, waited);
                roce_fence_sc_sys();
                roce_st_relaxed_sys_u32(ctrl + 8, seq);
                roce_fence_sc_sys();
                roce_trap();
            }
        }
    }
}

__device__ __forceinline__ void roce_wait_peers_anygrid_rt(
    int tidx,
    uint32_t* s_leader,
    void* poller_counter,
    uint32_t grid,
    const uint8_t* flags,
    uint32_t seq,
    uint8_t* ctrl,
    const void* rung,
    void* arrival,
    uint32_t nbytes,
    int world,
    int rank,
    int lanes,
    int neighbor_lanes,
    int ring4,
    int single_lane_max_bytes,
    int slots,
    int flag_stride
) {
    if (grid <= 1u) {
        if (tidx < world * lanes) {
            roce_wait_device_eq(rung, seq, ctrl);
            roce_wait_flags_rt(
                tidx, flags, seq, ctrl, nbytes, world, rank, lanes,
                neighbor_lanes, ring4, single_lane_max_bytes, slots, flag_stride
            );
        }
        __syncthreads();
        return;
    }
    if (tidx == 0) {
        uint32_t prior = roce_atomic_inc_relaxed_gpu_u32(poller_counter, grid - 1u);
        s_leader[0] = (prior == 0u) ? 1u : 0u;
    }
    __syncthreads();
    if (s_leader[0] != 0u) {
        if (tidx < world * lanes) {
            roce_wait_device_eq(rung, seq, ctrl);
            roce_wait_flags_rt(
                tidx, flags, seq, ctrl, nbytes, world, rank, lanes,
                neighbor_lanes, ring4, single_lane_max_bytes, slots, flag_stride
            );
        }
        __syncthreads();
        if (tidx == 0) {
            roce_st_release_gpu_u32(arrival, seq);
        }
    } else {
        if (tidx == 0) {
            roce_wait_device_eq(arrival, seq, ctrl);
        }
        __syncthreads();
    }
}

__device__ __forceinline__ uint32_t roce_tail_anygrid_rt(
    void* tail_counter,
    uint32_t grid,
    void* epoch,
    uint32_t seq
) {
    if (grid <= 1u) {
        roce_st_release_gpu_u32(epoch, seq);
        return 1u;
    }
    roce_fence_acq_rel_gpu();
    uint32_t prior = roce_atomic_inc_acq_rel_gpu_u32(tail_counter, grid - 1u);
    if (prior == grid - 1u) {
        roce_st_release_gpu_u32(epoch, seq);
        return 1u;
    }
    return 0u;
}

// Strict `0-ULP` rank-ordered (`source = 0 .. world - 1`) FP32 sum -> single BF16x8 RNE pack
// matching `SparknetOneShotAllReduce` (`roce_reduce_pack_bf16`).
__device__ __forceinline__ roce_pack roce_reduce_pack_bf16_packed_rt(
    const uint8_t* send_slot_ptr,
    const uint8_t* recv_slot_base,
    int64_t peer_stride,
    int rank,
    int world,
    int64_t byte_off
) {
    float acc[8];
    if (world == 3) {
        roce_pack p0 = (rank == 0)
            ? roce_ld_global_pack(send_slot_ptr + byte_off)
            : roce_ld_relaxed_sys_pack(recv_slot_base + 0ll * peer_stride + byte_off);
        roce_pack p1 = (rank == 1)
            ? roce_ld_global_pack(send_slot_ptr + byte_off)
            : roce_ld_relaxed_sys_pack(recv_slot_base + 1ll * peer_stride + byte_off);
        roce_pack p2 = (rank == 2)
            ? roce_ld_global_pack(send_slot_ptr + byte_off)
            : roce_ld_relaxed_sys_pack(recv_slot_base + 2ll * peer_stride + byte_off);
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            float lo0, hi0, lo1, hi1, lo2, hi2;
            roce_unpack_bf16x2(p0.w[w], lo0, hi0);
            roce_unpack_bf16x2(p1.w[w], lo1, hi1);
            roce_unpack_bf16x2(p2.w[w], lo2, hi2);
            acc[2 * w]     = __fadd_rn(__fadd_rn(lo0, lo1), lo2);
            acc[2 * w + 1] = __fadd_rn(__fadd_rn(hi0, hi1), hi2);
        }
    } else if (world == 4) {
        roce_pack p0 = (rank == 0)
            ? roce_ld_global_pack(send_slot_ptr + byte_off)
            : roce_ld_relaxed_sys_pack(recv_slot_base + 0ll * peer_stride + byte_off);
        roce_pack p1 = (rank == 1)
            ? roce_ld_global_pack(send_slot_ptr + byte_off)
            : roce_ld_relaxed_sys_pack(recv_slot_base + 1ll * peer_stride + byte_off);
        roce_pack p2 = (rank == 2)
            ? roce_ld_global_pack(send_slot_ptr + byte_off)
            : roce_ld_relaxed_sys_pack(recv_slot_base + 2ll * peer_stride + byte_off);
        roce_pack p3 = (rank == 3)
            ? roce_ld_global_pack(send_slot_ptr + byte_off)
            : roce_ld_relaxed_sys_pack(recv_slot_base + 3ll * peer_stride + byte_off);
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            float lo0, hi0, lo1, hi1, lo2, hi2, lo3, hi3;
            roce_unpack_bf16x2(p0.w[w], lo0, hi0);
            roce_unpack_bf16x2(p1.w[w], lo1, hi1);
            roce_unpack_bf16x2(p2.w[w], lo2, hi2);
            roce_unpack_bf16x2(p3.w[w], lo3, hi3);
            acc[2 * w]     = __fadd_rn(__fadd_rn(__fadd_rn(lo0, lo1), lo2), lo3);
            acc[2 * w + 1] = __fadd_rn(__fadd_rn(__fadd_rn(hi0, hi1), hi2), hi3);
        }
    } else {
        for (int src = 0; src < world; ++src) {
            roce_pack p = (src == rank)
                ? roce_ld_global_pack(send_slot_ptr + byte_off)
                : roce_ld_relaxed_sys_pack(
                      recv_slot_base + static_cast<int64_t>(src) * peer_stride + byte_off
                  );
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                float lo, hi;
                roce_unpack_bf16x2(p.w[w], lo, hi);
                if (src == 0) {
                    acc[2 * w] = lo;
                    acc[2 * w + 1] = hi;
                } else {
                    acc[2 * w]     = __fadd_rn(acc[2 * w], lo);
                    acc[2 * w + 1] = __fadd_rn(acc[2 * w + 1], hi);
                }
            }
        }
    }
    roce_pack out_pack;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        out_pack.w[w] = roce_pack_f32x2_to_bf16x2(acc[2 * w], acc[2 * w + 1]);
    }
    return out_pack;
}

__device__ __forceinline__ void roce_reduce_pack_bf16_rt(
    const uint8_t* send_slot_ptr,
    const uint8_t* recv_slot_base,
    int64_t peer_stride,
    int rank,
    int world,
    int64_t byte_off,
    float (&out_f32)[8]
) {
    const roce_pack packed = roce_reduce_pack_bf16_packed_rt(
        send_slot_ptr,
        recv_slot_base,
        peer_stride,
        rank,
        world,
        byte_off
    );
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        roce_unpack_bf16x2(packed.w[w], out_f32[2 * w], out_f32[2 * w + 1]);
    }
}

__device__ __forceinline__ float sigmoid_exact_f32(float z) {
    // IEEE-754 double-precision exp -> binary32 round guarantees 0-ULP platform parity.
    return static_cast<float>(1.0 / (1.0 + exp(-static_cast<double>(z))));
}

// Kernel 1A (Primary PDL Producer): 1-wave (`<= 48` CTAs) staging into `send[seq & 1]` + doorbell.
__global__ __launch_bounds__(256, 4)
void roce_stage_doorbell_producer_kernel(
    const uint8_t* update_bytes,
    int32_t* counters,
    uint64_t region_base,
    int64_t send_off,
    int64_t ctrl_off,
    int64_t slot_bytes,
    int stage_idx,
    int rung_idx,
    int single_lane_max_bytes,
    int size_packs,
    uint32_t nbytes
) {
    pdl_wait();
    const uint32_t seq = roce_ld_relaxed_gpu_u32(&counters[0]) + 1u;
    const int64_t slot = static_cast<int64_t>(seq & 1u);
    uint8_t* send_base = roce_ptr(region_base) + send_off + slot * slot_bytes;

    const int idx0 = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int stride = static_cast<int>(gridDim.x * blockDim.x);
    for (int pack = idx0; pack < size_packs; pack += stride) {
        const int64_t byte_off = static_cast<int64_t>(pack) * 16ll;
        roce_st_global_pack(send_base + byte_off, roce_ld_global_pack(update_bytes + byte_off));
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        roce_doorbell_anygrid_rt(
            &counters[stage_idx],
            static_cast<uint32_t>(gridDim.x),
            roce_ptr(region_base) + ctrl_off,
            nbytes,
            seq,
            single_lane_max_bytes,
            &counters[rung_idx]
        );
    }
    pdl_trigger();
}

// Kernel 1B (Standalone Doorbell-First Consumer): 1-wave (`<= 48` CTAs) peer arrival wait +
// grid-strided `0-ULP` rank-ordered FP32 reduce -> BF16 store + `roce_tail_anygrid_rt`.
__global__ __launch_bounds__(256, 4)
void roce_wait_reduce_bf16_consumer_kernel(
    int32_t* counters,
    uint64_t region_base,
    int64_t recv_off,
    int64_t flag_off,
    int64_t send_off,
    int64_t ctrl_off,
    int64_t slot_bytes,
    int tail_idx,
    int rung_idx,
    int arrival_idx,
    int poller_idx,
    int rank,
    int world,
    int single_lane_max_bytes,
    int ring4,
    int lanes,
    int neighbor_lanes,
    int slots,
    int flag_stride,
    int size_packs,
    uint32_t nbytes,
    uint8_t* dst_bytes
) {
    __shared__ uint32_t s_leader[1];

    pdl_wait();
    const uint32_t seq = roce_ld_relaxed_gpu_u32(&counters[0]) + 1u;
    const int64_t slot = static_cast<int64_t>(seq & 1u);
    uint8_t* region = roce_ptr(region_base);

    roce_wait_peers_anygrid_rt(
        static_cast<int>(threadIdx.x),
        s_leader,
        &counters[poller_idx],
        static_cast<uint32_t>(gridDim.x),
        region + flag_off,
        seq,
        region + ctrl_off,
        &counters[rung_idx],
        &counters[arrival_idx],
        nbytes,
        world,
        rank,
        lanes,
        neighbor_lanes,
        ring4,
        single_lane_max_bytes,
        slots,
        flag_stride
    );

    const uint8_t* send_slot_ptr = region + send_off + slot * slot_bytes;
    const uint8_t* recv_slot_base = region + recv_off + slot * slot_bytes;
    const int64_t peer_stride = static_cast<int64_t>(slots) * slot_bytes;

    const int idx0 = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int stride = static_cast<int>(gridDim.x * blockDim.x);
    for (int pack = idx0; pack < size_packs; pack += stride) {
        const int64_t byte_off = static_cast<int64_t>(pack) * 16ll;
        float red_f32[8];
        roce_reduce_pack_bf16_rt(
            send_slot_ptr,
            recv_slot_base,
            peer_stride,
            rank,
            world,
            byte_off,
            red_f32
        );
        roce_pack out_pack;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            out_pack.w[w] = roce_pack_f32x2_to_bf16x2(red_f32[2 * w], red_f32[2 * w + 1]);
        }
        roce_st_global_pack(dst_bytes + byte_off, out_pack);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        roce_tail_anygrid_rt(
            &counters[tail_idx],
            static_cast<uint32_t>(gridDim.x),
            &counters[0],
            seq
        );
    }
    pdl_trigger();
}

// Kernel 1C (Block-0 FP32 WideResidual Arena Copy + Persisting-L2 Pinning Kernel):
__global__ __launch_bounds__(256, 4)
void frwr_copy_streams_f32_kernel(
    const float* src_f32,
    float* dst_f32,
    int64_t num_floats
) {
    const int64_t vec_count = num_floats >> 2;
    const int64_t idx0 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t v = idx0; v < vec_count; v += stride) {
        const int64_t off = v << 2;
        const float4 val = roce_ld_global_coherent_f32x4(src_f32 + off);
        roce_st_global_coherent_f32x4(dst_f32 + off, val.x, val.y, val.z, val.w);
    }
    const int64_t tail_base = vec_count << 2;
    if (blockIdx.x == 0 && static_cast<int64_t>(threadIdx.x) < (num_floats - tail_base)) {
        const int64_t off = tail_base + static_cast<int64_t>(threadIdx.x);
        roce_st_global_coherent_f32(dst_f32 + off, roce_ld_global_coherent_f32(src_f32 + off));
    }
}

// Kernel 2A (Specialized H = 5632 Single-Trip Consumer: 704 threads = 22 warps, 1 CTA/SM -> ~92 regs/thread, 0 spills).
template <bool HAS_EXTRA, bool READ2>
__global__ __launch_bounds__(704, 1)
void fused_roce_wideresidual_h5632_consumer_kernel(
    int32_t* counters,
    uint64_t region_base,
    int64_t recv_off,
    int64_t flag_off,
    int64_t send_off,
    int64_t ctrl_off,
    int64_t slot_bytes,
    int tail_idx,
    int rung_idx,
    int arrival_idx,
    int poller_idx,
    int rank,
    int world,
    int single_lane_max_bytes,
    int ring4,
    int lanes,
    int neighbor_lanes,
    int slots,
    int flag_stride,
    uint32_t nbytes,
    const float* streams_in,
    const uint8_t* extra_update_bytes,
    const float* write_logit,
    const float* retention_logit,
    float max_forget,
    const float* read_logit1,
    const uint8_t* weight1_bytes,
    float eps1,
    int store_normed1,
    const float* read_logit2,
    const uint8_t* weight2_bytes,
    float eps2,
    int store_normed2,
    float* new_streams_out,
    uint8_t* norm_out1_bytes,
    uint8_t* norm_out2_bytes
) {
    constexpr int kHidden = 5632;
    constexpr int kWarps = 22;
    const int tid = threadIdx.x;  // 0..703 (1 bf16x8 pack per thread, zero idle lanes)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int token = blockIdx.x;
    const int64_t col = static_cast<int64_t>(tid) * 8ll;
    const int64_t row_pack_byte_off = (static_cast<int64_t>(token) * kHidden + col) * 2ll;

    __shared__ uint32_t s_leader[1];
    __shared__ float sm_coeff[12];  // write[3], ret[3], read1[3], read2[3]
    __shared__ float sm_wsum1[kWarps];
    __shared__ float sm_wsum2[kWarps];
    __shared__ float sm_inv_rms[2];

    if (tid < 3) {
        const float wl = roce_ld_global_coherent_f32(write_logit + tid);
        const float rl = roce_ld_global_coherent_f32(retention_logit + tid);
        const float rd1 = roce_ld_global_coherent_f32(read_logit1 + tid);
        sm_coeff[0 + tid] = __fmul_rn(sigmoid_exact_f32(wl), 2.0f);
        sm_coeff[3 + tid] = __fmaf_rn(sigmoid_exact_f32(-rl), -max_forget, 1.0f);
        sm_coeff[6 + tid] = sigmoid_exact_f32(rd1);
        if constexpr (READ2) {
            sm_coeff[9 + tid] = sigmoid_exact_f32(roce_ld_global_coherent_f32(read_logit2 + tid));
        }
    }

    const roce_pack g1_pack = roce_ld_global_pack(weight1_bytes + col * 2ll);
    roce_pack g2_pack = {{0u, 0u, 0u, 0u}};
    if constexpr (READ2) {
        g2_pack = roce_ld_global_pack(weight2_bytes + col * 2ll);
    }
    roce_pack ext_pack = {{0u, 0u, 0u, 0u}};
    if constexpr (HAS_EXTRA) {
        ext_pack = roce_ld_global_pack(extra_update_bytes + row_pack_byte_off);
    }

    float s0[8], s1[8], s2[8];
    {
        const int64_t base0 = (static_cast<int64_t>(token) * 3ll + 0ll) * kHidden + col;
        const int64_t base1 = (static_cast<int64_t>(token) * 3ll + 1ll) * kHidden + col;
        const int64_t base2 = (static_cast<int64_t>(token) * 3ll + 2ll) * kHidden + col;
        const float4 a0 = roce_ld_global_coherent_f32x4(streams_in + base0);
        const float4 b0 = roce_ld_global_coherent_f32x4(streams_in + base0 + 4);
        const float4 a1 = roce_ld_global_coherent_f32x4(streams_in + base1);
        const float4 b1 = roce_ld_global_coherent_f32x4(streams_in + base1 + 4);
        const float4 a2 = roce_ld_global_coherent_f32x4(streams_in + base2);
        const float4 b2 = roce_ld_global_coherent_f32x4(streams_in + base2 + 4);
        s0[0] = a0.x; s0[1] = a0.y; s0[2] = a0.z; s0[3] = a0.w;
        s0[4] = b0.x; s0[5] = b0.y; s0[6] = b0.z; s0[7] = b0.w;
        s1[0] = a1.x; s1[1] = a1.y; s1[2] = a1.z; s1[3] = a1.w;
        s1[4] = b1.x; s1[5] = b1.y; s1[6] = b1.z; s1[7] = b1.w;
        s2[0] = a2.x; s2[1] = a2.y; s2[2] = a2.z; s2[3] = a2.w;
        s2[4] = b2.x; s2[5] = b2.y; s2[6] = b2.z; s2[7] = b2.w;
    }

    pdl_wait();
    const uint32_t seq = roce_ld_relaxed_gpu_u32(&counters[0]) + 1u;
    const int64_t slot = static_cast<int64_t>(seq & 1u);
    uint8_t* region = roce_ptr(region_base);

    roce_wait_peers_anygrid_rt(
        tid,
        s_leader,
        &counters[poller_idx],
        static_cast<uint32_t>(gridDim.x),
        region + flag_off,
        seq,
        region + ctrl_off,
        &counters[rung_idx],
        &counters[arrival_idx],
        nbytes,
        world,
        rank,
        lanes,
        neighbor_lanes,
        ring4,
        single_lane_max_bytes,
        slots,
        flag_stride
    );

    float upd[8];
    roce_reduce_pack_bf16_rt(
        region + send_off + slot * slot_bytes,
        region + recv_off + slot * slot_bytes,
        static_cast<int64_t>(slots) * slot_bytes,
        rank,
        world,
        row_pack_byte_off,
        upd
    );

    if constexpr (HAS_EXTRA) {
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            float elo, ehi;
            roce_unpack_bf16x2(ext_pack.w[w], elo, ehi);
            upd[2 * w]     = __fadd_rn(upd[2 * w], elo);
            upd[2 * w + 1] = __fadd_rn(upd[2 * w + 1], ehi);
        }
    }

    const float w0 = sm_coeff[0], w1 = sm_coeff[1], w2 = sm_coeff[2];
    const float r0 = sm_coeff[3], r1 = sm_coeff[4], r2 = sm_coeff[5];
    const float f1_0 = sm_coeff[6], f1_1 = sm_coeff[7], f1_2 = sm_coeff[8];
    float f2_0 = 0.0f, f2_1 = 0.0f, f2_2 = 0.0f;
    if constexpr (READ2) {
        f2_0 = sm_coeff[9]; f2_1 = sm_coeff[10]; f2_2 = sm_coeff[11];
    }

    float x1_f32[8];
    float x2_f32[8];
    float tsum1 = 0.0f;
    float tsum2 = 0.0f;

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float ns0 = __fmaf_rn(upd[i], w0, __fmul_rn(s0[i], r0));
        const float ns1 = __fmaf_rn(upd[i], w1, __fmul_rn(s1[i], r1));
        const float ns2 = __fmaf_rn(upd[i], w2, __fmul_rn(s2[i], r2));
        s0[i] = ns0;
        s1[i] = ns1;
        s2[i] = ns2;

        float m1 = __fmaf_rn(f1_0, ns0, 0.0f);
        m1 = __fmaf_rn(f1_1, ns1, m1);
        m1 = __fmaf_rn(f1_2, ns2, m1);
        const float x1 = round_f32_to_bf16_f32(m1);
        x1_f32[i] = x1;
        tsum1 = __fadd_rn(tsum1, __fmul_rn(x1, x1));

        if constexpr (READ2) {
            float m2 = __fmaf_rn(f2_0, ns0, 0.0f);
            m2 = __fmaf_rn(f2_1, ns1, m2);
            m2 = __fmaf_rn(f2_2, ns2, m2);
            const float x2 = round_f32_to_bf16_f32(m2);
            x2_f32[i] = x2;
            tsum2 = __fadd_rn(tsum2, __fmul_rn(x2, x2));
        }
    }

    {
        const int64_t base0 = (static_cast<int64_t>(token) * 3ll + 0ll) * kHidden + col;
        const int64_t base1 = (static_cast<int64_t>(token) * 3ll + 1ll) * kHidden + col;
        const int64_t base2 = (static_cast<int64_t>(token) * 3ll + 2ll) * kHidden + col;
        roce_st_global_coherent_f32x4(new_streams_out + base0,     s0[0], s0[1], s0[2], s0[3]);
        roce_st_global_coherent_f32x4(new_streams_out + base0 + 4, s0[4], s0[5], s0[6], s0[7]);
        roce_st_global_coherent_f32x4(new_streams_out + base1,     s1[0], s1[1], s1[2], s1[3]);
        roce_st_global_coherent_f32x4(new_streams_out + base1 + 4, s1[4], s1[5], s1[6], s1[7]);
        roce_st_global_coherent_f32x4(new_streams_out + base2,     s2[0], s2[1], s2[2], s2[3]);
        roce_st_global_coherent_f32x4(new_streams_out + base2 + 4, s2[4], s2[5], s2[6], s2[7]);
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        tsum1 = __fadd_rn(tsum1, __shfl_down_sync(~0u, tsum1, off));
        if constexpr (READ2) {
            tsum2 = __fadd_rn(tsum2, __shfl_down_sync(~0u, tsum2, off));
        }
    }
    if (lane == 0) {
        sm_wsum1[warp] = tsum1;
        if constexpr (READ2) {
            sm_wsum2[warp] = tsum2;
        }
    }
    __syncthreads();

    if (tid == 0) {
        roce_tail_anygrid_rt(&counters[tail_idx], static_cast<uint32_t>(gridDim.x), &counters[0], seq);
    }

    if (warp == 0) {
        float b1 = (lane < kWarps) ? sm_wsum1[lane] : 0.0f;
        float b2 = 0.0f;
        if constexpr (READ2) {
            b2 = (lane < kWarps) ? sm_wsum2[lane] : 0.0f;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            b1 = __fadd_rn(b1, __shfl_down_sync(~0u, b1, off));
            if constexpr (READ2) {
                b2 = __fadd_rn(b2, __shfl_down_sync(~0u, b2, off));
            }
        }
        if (lane == 0) {
            const float var1 = __fdiv_rn(b1, static_cast<float>(kHidden));
            sm_inv_rms[0] = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(var1, eps1)));
            if constexpr (READ2) {
                const float var2 = __fdiv_rn(b2, static_cast<float>(kHidden));
                sm_inv_rms[1] = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(var2, eps2)));
            }
        }
    }
    __syncthreads();

    const float inv1 = sm_inv_rms[0];
    if (store_normed1 != 0 && norm_out1_bytes != nullptr) {
        roce_pack out1_pack;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            float glo, ghi;
            roce_unpack_bf16x2(g1_pack.w[w], glo, ghi);
            const float y0 = __fmul_rn(__fmul_rn(x1_f32[2 * w], inv1), glo);
            const float y1 = __fmul_rn(__fmul_rn(x1_f32[2 * w + 1], inv1), ghi);
            out1_pack.w[w] = roce_pack_f32x2_to_bf16x2(y0, y1);
        }
        roce_st_global_pack(norm_out1_bytes + row_pack_byte_off, out1_pack);
    }

    if constexpr (READ2) {
        const float inv2 = sm_inv_rms[1];
        if (store_normed2 != 0 && norm_out2_bytes != nullptr) {
            roce_pack out2_pack;
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                float glo, ghi;
                roce_unpack_bf16x2(g2_pack.w[w], glo, ghi);
                const float y0 = __fmul_rn(__fmul_rn(x2_f32[2 * w], inv2), glo);
                const float y1 = __fmul_rn(__fmul_rn(x2_f32[2 * w + 1], inv2), ghi);
                out2_pack.w[w] = roce_pack_f32x2_to_bf16x2(y0, y1);
            }
            roce_st_global_pack(norm_out2_bytes + row_pack_byte_off, out2_pack);
        }
    }
    pdl_trigger();
}

// Kernel 2B (General H % 8 == 0, H <= 8192 Consumer: 256 threads = 8 warps, <= 4 statically unrolled trips, 0 spills).
__global__ __launch_bounds__(256, 1)
void fused_roce_wideresidual_general_consumer_kernel(
    int32_t* counters,
    uint64_t region_base,
    int64_t recv_off,
    int64_t flag_off,
    int64_t send_off,
    int64_t ctrl_off,
    int64_t slot_bytes,
    int tail_idx,
    int rung_idx,
    int arrival_idx,
    int poller_idx,
    int rank,
    int world,
    int single_lane_max_bytes,
    int ring4,
    int lanes,
    int neighbor_lanes,
    int slots,
    int flag_stride,
    uint32_t nbytes,
    const float* streams_in,
    const uint8_t* extra_update_bytes,
    const float* write_logit,
    const float* retention_logit,
    float max_forget,
    const float* read_logit1,
    const uint8_t* weight1_bytes,
    float eps1,
    int store_normed1,
    const float* read_logit2,
    const uint8_t* weight2_bytes,
    float eps2,
    int read2,
    int store_normed2,
    float* new_streams_out,
    uint8_t* norm_out1_bytes,
    uint8_t* norm_out2_bytes,
    int H
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int token = blockIdx.x;
    const int num_packs_h = H >> 3;

    __shared__ uint32_t s_leader[1];
    __shared__ float sm_coeff[12];
    __shared__ float sm_wsum1[8];
    __shared__ float sm_wsum2[8];
    __shared__ float sm_inv_rms[2];

    if (tid < 3) {
        const float wl = roce_ld_global_coherent_f32(write_logit + tid);
        const float rl = roce_ld_global_coherent_f32(retention_logit + tid);
        const float rd1 = roce_ld_global_coherent_f32(read_logit1 + tid);
        sm_coeff[0 + tid] = __fmul_rn(sigmoid_exact_f32(wl), 2.0f);
        sm_coeff[3 + tid] = __fmaf_rn(sigmoid_exact_f32(-rl), -max_forget, 1.0f);
        sm_coeff[6 + tid] = sigmoid_exact_f32(rd1);
        sm_coeff[9 + tid] = (read2 != 0 && read_logit2 != nullptr)
            ? sigmoid_exact_f32(roce_ld_global_coherent_f32(read_logit2 + tid))
            : 0.0f;
    }

    pdl_wait();
    const uint32_t seq = roce_ld_relaxed_gpu_u32(&counters[0]) + 1u;
    const int64_t slot = static_cast<int64_t>(seq & 1u);
    uint8_t* region = roce_ptr(region_base);

    roce_wait_peers_anygrid_rt(
        tid,
        s_leader,
        &counters[poller_idx],
        static_cast<uint32_t>(gridDim.x),
        region + flag_off,
        seq,
        region + ctrl_off,
        &counters[rung_idx],
        &counters[arrival_idx],
        nbytes,
        world,
        rank,
        lanes,
        neighbor_lanes,
        ring4,
        single_lane_max_bytes,
        slots,
        flag_stride
    );

    const float w0 = sm_coeff[0], w1 = sm_coeff[1], w2 = sm_coeff[2];
    const float r0 = sm_coeff[3], r1 = sm_coeff[4], r2 = sm_coeff[5];
    const float f1_0 = sm_coeff[6], f1_1 = sm_coeff[7], f1_2 = sm_coeff[8];
    const float f2_0 = sm_coeff[9], f2_1 = sm_coeff[10], f2_2 = sm_coeff[11];

    float x1_cache[4][8];
    float x2_cache[4][8];
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            x1_cache[t][i] = 0.0f;
            x2_cache[t][i] = 0.0f;
        }
    }
    float tsum1 = 0.0f;
    float tsum2 = 0.0f;

    #pragma unroll
    for (int trip = 0; trip < 4; ++trip) {
        const int pack_h = tid + trip * 256;
        if (pack_h < num_packs_h) {
            const int64_t col = static_cast<int64_t>(pack_h) * 8ll;
            const int64_t row_pack_byte_off = (static_cast<int64_t>(token) * H + col) * 2ll;

            float upd[8];
            roce_reduce_pack_bf16_rt(
                region + send_off + slot * slot_bytes,
                region + recv_off + slot * slot_bytes,
                static_cast<int64_t>(slots) * slot_bytes,
                rank,
                world,
                row_pack_byte_off,
                upd
            );

            if (extra_update_bytes != nullptr) {
                const roce_pack ext_p = roce_ld_global_pack(extra_update_bytes + row_pack_byte_off);
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    float elo, ehi;
                    roce_unpack_bf16x2(ext_p.w[w], elo, ehi);
                    upd[2 * w]     = __fadd_rn(upd[2 * w], elo);
                    upd[2 * w + 1] = __fadd_rn(upd[2 * w + 1], ehi);
                }
            }

            const int64_t base0 = (static_cast<int64_t>(token) * 3ll + 0ll) * H + col;
            const int64_t base1 = (static_cast<int64_t>(token) * 3ll + 1ll) * H + col;
            const int64_t base2 = (static_cast<int64_t>(token) * 3ll + 2ll) * H + col;
            const float4 s0_lo = roce_ld_global_coherent_f32x4(streams_in + base0);
            const float4 s0_hi = roce_ld_global_coherent_f32x4(streams_in + base0 + 4);
            const float4 s1_lo = roce_ld_global_coherent_f32x4(streams_in + base1);
            const float4 s1_hi = roce_ld_global_coherent_f32x4(streams_in + base1 + 4);
            const float4 s2_lo = roce_ld_global_coherent_f32x4(streams_in + base2);
            const float4 s2_hi = roce_ld_global_coherent_f32x4(streams_in + base2 + 4);
            const float s0_in[8] = {s0_lo.x, s0_lo.y, s0_lo.z, s0_lo.w, s0_hi.x, s0_hi.y, s0_hi.z, s0_hi.w};
            const float s1_in[8] = {s1_lo.x, s1_lo.y, s1_lo.z, s1_lo.w, s1_hi.x, s1_hi.y, s1_hi.z, s1_hi.w};
            const float s2_in[8] = {s2_lo.x, s2_lo.y, s2_lo.z, s2_lo.w, s2_hi.x, s2_hi.y, s2_hi.z, s2_hi.w};
            float ns0_arr[8], ns1_arr[8], ns2_arr[8];

            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float ns0 = __fmaf_rn(upd[i], w0, __fmul_rn(s0_in[i], r0));
                const float ns1 = __fmaf_rn(upd[i], w1, __fmul_rn(s1_in[i], r1));
                const float ns2 = __fmaf_rn(upd[i], w2, __fmul_rn(s2_in[i], r2));
                ns0_arr[i] = ns0;
                ns1_arr[i] = ns1;
                ns2_arr[i] = ns2;

                float m1 = __fmaf_rn(f1_0, ns0, 0.0f);
                m1 = __fmaf_rn(f1_1, ns1, m1);
                m1 = __fmaf_rn(f1_2, ns2, m1);
                const float x1 = round_f32_to_bf16_f32(m1);
                x1_cache[trip][i] = x1;
                tsum1 = __fadd_rn(tsum1, __fmul_rn(x1, x1));

                if (read2 != 0) {
                    float m2 = __fmaf_rn(f2_0, ns0, 0.0f);
                    m2 = __fmaf_rn(f2_1, ns1, m2);
                    m2 = __fmaf_rn(f2_2, ns2, m2);
                    const float x2 = round_f32_to_bf16_f32(m2);
                    x2_cache[trip][i] = x2;
                    tsum2 = __fadd_rn(tsum2, __fmul_rn(x2, x2));
                }
            }

            roce_st_global_coherent_f32x4(new_streams_out + base0,     ns0_arr[0], ns0_arr[1], ns0_arr[2], ns0_arr[3]);
            roce_st_global_coherent_f32x4(new_streams_out + base0 + 4, ns0_arr[4], ns0_arr[5], ns0_arr[6], ns0_arr[7]);
            roce_st_global_coherent_f32x4(new_streams_out + base1,     ns1_arr[0], ns1_arr[1], ns1_arr[2], ns1_arr[3]);
            roce_st_global_coherent_f32x4(new_streams_out + base1 + 4, ns1_arr[4], ns1_arr[5], ns1_arr[6], ns1_arr[7]);
            roce_st_global_coherent_f32x4(new_streams_out + base2,     ns2_arr[0], ns2_arr[1], ns2_arr[2], ns2_arr[3]);
            roce_st_global_coherent_f32x4(new_streams_out + base2 + 4, ns2_arr[4], ns2_arr[5], ns2_arr[6], ns2_arr[7]);
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        tsum1 = __fadd_rn(tsum1, __shfl_down_sync(~0u, tsum1, off));
        if (read2 != 0) {
            tsum2 = __fadd_rn(tsum2, __shfl_down_sync(~0u, tsum2, off));
        }
    }
    if (lane == 0) {
        sm_wsum1[warp] = tsum1;
        if (read2 != 0) {
            sm_wsum2[warp] = tsum2;
        }
    }
    __syncthreads();

    if (tid == 0) {
        roce_tail_anygrid_rt(&counters[tail_idx], static_cast<uint32_t>(gridDim.x), &counters[0], seq);
    }

    if (warp == 0) {
        float b1 = (lane < 8) ? sm_wsum1[lane] : 0.0f;
        float b2 = (read2 != 0 && lane < 8) ? sm_wsum2[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            b1 = __fadd_rn(b1, __shfl_down_sync(~0u, b1, off));
            if (read2 != 0) {
                b2 = __fadd_rn(b2, __shfl_down_sync(~0u, b2, off));
            }
        }
        if (lane == 0) {
            const float var1 = __fdiv_rn(b1, static_cast<float>(H));
            sm_inv_rms[0] = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(var1, eps1)));
            if (read2 != 0) {
                const float var2 = __fdiv_rn(b2, static_cast<float>(H));
                sm_inv_rms[1] = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(var2, eps2)));
            }
        }
    }
    __syncthreads();

    const float inv1 = sm_inv_rms[0];
    const float inv2 = sm_inv_rms[1];
    #pragma unroll
    for (int trip = 0; trip < 4; ++trip) {
        const int pack_h = tid + trip * 256;
        if (pack_h < num_packs_h) {
            const int64_t col = static_cast<int64_t>(pack_h) * 8ll;
            const int64_t row_pack_byte_off = (static_cast<int64_t>(token) * H + col) * 2ll;
            if (store_normed1 != 0 && norm_out1_bytes != nullptr) {
                const roce_pack g1_p = roce_ld_global_pack(weight1_bytes + col * 2ll);
                roce_pack out1_p;
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    float glo, ghi;
                    roce_unpack_bf16x2(g1_p.w[w], glo, ghi);
                    const float y0 = __fmul_rn(__fmul_rn(x1_cache[trip][2 * w], inv1), glo);
                    const float y1 = __fmul_rn(__fmul_rn(x1_cache[trip][2 * w + 1], inv1), ghi);
                    out1_p.w[w] = roce_pack_f32x2_to_bf16x2(y0, y1);
                }
                roce_st_global_pack(norm_out1_bytes + row_pack_byte_off, out1_p);
            }
            if (read2 != 0 && store_normed2 != 0 && norm_out2_bytes != nullptr) {
                const roce_pack g2_p = roce_ld_global_pack(weight2_bytes + col * 2ll);
                roce_pack out2_p;
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    float glo, ghi;
                    roce_unpack_bf16x2(g2_p.w[w], glo, ghi);
                    const float y0 = __fmul_rn(__fmul_rn(x2_cache[trip][2 * w], inv2), glo);
                    const float y1 = __fmul_rn(__fmul_rn(x2_cache[trip][2 * w + 1], inv2), ghi);
                    out2_p.w[w] = roce_pack_f32x2_to_bf16x2(y0, y1);
                }
                roce_st_global_pack(norm_out2_bytes + row_pack_byte_off, out2_p);
            }
        }
    }
    pdl_trigger();
}

// ---------------------------------------------------------------------------
// Wave 10 (`ABI v3`):
// - Track 10A-2: `fused_roce_add_rmsnorm_h5632_consumer_kernel` (`grid = M`, `704` threads =
//   `22` warps, `0-ULP` match to 1024-thread 32-warp butterfly RMSNorm / fused_add_rms_norm).
// - Track 10B-1: `mtp_vocab_embed_doorbell_producer_kernel` (`grid = M`, `256` threads) +
//   `mtp_roce_enorm_hnorm_eagle_shard_consumer_kernel` (`grid = M`, `704` threads, computing
//   `norm_h` BEFORE `pdl_wait()` during RDMA flight, `positions[m] == 0` BOS masking,
//   `0-ULP` `inputs_embeds` reduction + `norm_e`, and direct `[M, shard_size]` `eagle_out` write).
// ---------------------------------------------------------------------------

template <bool HAS_RESIDUAL_IN, bool STORE_RESIDUAL_OUT>
__global__ __launch_bounds__(704, 1)
void fused_roce_add_rmsnorm_h5632_consumer_kernel(
    int32_t* counters,
    uint64_t region_base,
    int64_t recv_off,
    int64_t flag_off,
    int64_t send_off,
    int64_t ctrl_off,
    int64_t slot_bytes,
    int tail_idx,
    int rung_idx,
    int arrival_idx,
    int poller_idx,
    int rank,
    int world,
    int single_lane_max_bytes,
    int ring4,
    int lanes,
    int neighbor_lanes,
    int slots,
    int flag_stride,
    uint32_t nbytes,
    const uint8_t* residual_in_bytes,
    uint8_t* residual_out_bytes,
    const uint8_t* weight_bytes,
    float eps,
    uint8_t* norm_out_bytes
) {
    constexpr int kHidden = 5632;
    constexpr int kWarps = 22;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int token = static_cast<int>(blockIdx.x);
    const int64_t col = static_cast<int64_t>(tid) * 8ll;
    const int64_t row_pack_byte_off = (static_cast<int64_t>(token) * kHidden + col) * 2ll;

    __shared__ uint32_t s_leader[1];
    __shared__ float sm_wsum[kWarps];
    __shared__ float sm_inv_rms[1];

    // Preload `gamma` and `residual_in` BEFORE `pdl_wait()` during RDMA flight:
    const roce_pack g_pack = roce_ld_global_pack(weight_bytes + col * 2ll);
    roce_pack res_in_pack = {{0u, 0u, 0u, 0u}};
    if constexpr (HAS_RESIDUAL_IN) {
        res_in_pack = roce_ld_global_pack(residual_in_bytes + row_pack_byte_off);
    }

    pdl_wait();
    const uint32_t seq = roce_ld_relaxed_gpu_u32(&counters[0]) + 1u;
    const int64_t slot = static_cast<int64_t>(seq & 1u);
    uint8_t* region = roce_ptr(region_base);

    roce_wait_peers_anygrid_rt(
        tid,
        s_leader,
        &counters[poller_idx],
        static_cast<uint32_t>(gridDim.x),
        region + flag_off,
        seq,
        region + ctrl_off,
        &counters[rung_idx],
        &counters[arrival_idx],
        nbytes,
        world,
        rank,
        lanes,
        neighbor_lanes,
        ring4,
        single_lane_max_bytes,
        slots,
        flag_stride
    );

    float red_f32[8];
    roce_reduce_pack_bf16_rt(
        region + send_off + slot * slot_bytes,
        region + recv_off + slot * slot_bytes,
        static_cast<int64_t>(slots) * slot_bytes,
        rank,
        world,
        row_pack_byte_off,
        red_f32
    );

    float x_f32[8];
    if constexpr (HAS_RESIDUAL_IN) {
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            float rlo, rhi;
            roce_unpack_bf16x2(res_in_pack.w[w], rlo, rhi);
            x_f32[2 * w]     = round_f32_to_bf16_f32(__fadd_rn(red_f32[2 * w], rlo));
            x_f32[2 * w + 1] = round_f32_to_bf16_f32(__fadd_rn(red_f32[2 * w + 1], rhi));
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            x_f32[i] = red_f32[i];
        }
    }

    if constexpr (STORE_RESIDUAL_OUT) {
        roce_pack res_out_pack;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            res_out_pack.w[w] = roce_pack_f32x2_to_bf16x2(x_f32[2 * w], x_f32[2 * w + 1]);
        }
        roce_st_global_pack(residual_out_bytes + row_pack_byte_off, res_out_pack);
    }

    float tsum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        tsum = __fadd_rn(tsum, __fmul_rn(x_f32[i], x_f32[i]));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        tsum = __fadd_rn(tsum, __shfl_down_sync(~0u, tsum, off));
    }
    if (lane == 0) {
        sm_wsum[warp] = tsum;
    }
    __syncthreads();

    if (tid == 0) {
        roce_tail_anygrid_rt(&counters[tail_idx], static_cast<uint32_t>(gridDim.x), &counters[0], seq);
    }

    if (warp == 0) {
        float b = (lane < kWarps) ? sm_wsum[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            b = __fadd_rn(b, __shfl_down_sync(~0u, b, off));
        }
        if (lane == 0) {
            const float var = __fdiv_rn(b, static_cast<float>(kHidden));
            sm_inv_rms[0] = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(var, eps)));
        }
    }
    __syncthreads();

    const float inv_rms = sm_inv_rms[0];
    roce_pack out_pack;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        float glo, ghi;
        roce_unpack_bf16x2(g_pack.w[w], glo, ghi);
        const float y0 = __fmul_rn(__fmul_rn(x_f32[2 * w], inv_rms), glo);
        const float y1 = __fmul_rn(__fmul_rn(x_f32[2 * w + 1], inv_rms), ghi);
        out_pack.w[w] = roce_pack_f32x2_to_bf16x2(y0, y1);
    }
    roce_st_global_pack(norm_out_bytes + row_pack_byte_off, out_pack);
    pdl_trigger();
}

__device__ __forceinline__ int64_t roce_read_idx_elem(const void* ptr, int is_i64, int idx) {
    if (is_i64 != 0) {
        return roce_ld_global_coherent_i64(static_cast<const int64_t*>(ptr) + idx);
    }
    return static_cast<int64_t>(roce_ld_global_coherent_i32(static_cast<const int32_t*>(ptr) + idx));
}

__device__ __forceinline__ int64_t resolve_vocab_parallel_local_row(
    int64_t tok_id,
    int64_t embed_num_rows,
    int64_t org_vocab_start,
    int64_t org_vocab_end,
    int64_t num_org_vocab_padding,
    int64_t added_vocab_start,
    int64_t added_vocab_end
) {
    int64_t local_row = -1ll;
    if (tok_id >= org_vocab_start && tok_id < org_vocab_end) {
        local_row = tok_id - org_vocab_start;
    } else if (tok_id >= added_vocab_start && tok_id < added_vocab_end) {
        const int64_t org_shard_rows = (org_vocab_end - org_vocab_start) + num_org_vocab_padding;
        local_row = (tok_id - added_vocab_start) + org_shard_rows;
    }
    if (local_row < 0ll || local_row >= embed_num_rows) {
        return -1ll;
    }
    return local_row;
}

__global__ __launch_bounds__(256, 4)
void mtp_vocab_embed_doorbell_producer_kernel(
    int32_t* counters,
    uint64_t region_base,
    int64_t send_off,
    int64_t ctrl_off,
    int64_t slot_bytes,
    int stage_idx,
    int rung_idx,
    int single_lane_max_bytes,
    const void* input_ids_ptr,
    int ids_is_i64,
    const void* positions_ptr,
    int pos_is_i64,
    int mask_bos_pos0,
    const uint8_t* embed_weight_bytes,
    int64_t embed_num_rows,
    int64_t org_vocab_start,
    int64_t org_vocab_end,
    int64_t num_org_vocab_padding,
    int64_t added_vocab_start,
    int64_t added_vocab_end,
    int H,
    uint32_t nbytes
) {
    pdl_wait();
    const uint32_t seq = roce_ld_relaxed_gpu_u32(&counters[0]) + 1u;
    const int64_t slot = static_cast<int64_t>(seq & 1u);
    uint8_t* region = roce_ptr(region_base);
    uint8_t* send_base = region + send_off + slot * slot_bytes;

    const int token = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int row_packs = H >> 3;
    uint8_t* dst_row = send_base + static_cast<int64_t>(token) * static_cast<int64_t>(H) * 2ll;

    bool bos_masked = false;
    if (mask_bos_pos0 != 0 && positions_ptr != nullptr) {
        bos_masked = (roce_read_idx_elem(positions_ptr, pos_is_i64, token) == 0ll);
    }

    int64_t local_row = -1ll;
    if (!bos_masked) {
        const int64_t tok_id = roce_read_idx_elem(input_ids_ptr, ids_is_i64, token);
        local_row = resolve_vocab_parallel_local_row(
            tok_id,
            embed_num_rows,
            org_vocab_start,
            org_vocab_end,
            num_org_vocab_padding,
            added_vocab_start,
            added_vocab_end
        );
    }

    const roce_pack zero_pack = {{0u, 0u, 0u, 0u}};
    if (local_row >= 0ll) {
        const uint8_t* src_row =
            embed_weight_bytes + local_row * static_cast<int64_t>(H) * 2ll;
        for (int p = tid; p < row_packs; p += 256) {
            const int64_t byte_off = static_cast<int64_t>(p) * 16ll;
            roce_st_global_pack(dst_row + byte_off, roce_ld_global_pack(src_row + byte_off));
        }
    } else {
        for (int p = tid; p < row_packs; p += 256) {
            const int64_t byte_off = static_cast<int64_t>(p) * 16ll;
            roce_st_global_pack(dst_row + byte_off, zero_pack);
        }
    }

    __syncthreads();
    if (tid == 0) {
        roce_doorbell_anygrid_rt(
            &counters[stage_idx],
            static_cast<uint32_t>(gridDim.x),
            region + ctrl_off,
            nbytes,
            seq,
            single_lane_max_bytes,
            &counters[rung_idx]
        );
    }
    pdl_trigger();
}

template <bool HAS_ENORM, bool HAS_HNORM>
__global__ __launch_bounds__(704, 1)
void mtp_roce_enorm_hnorm_eagle_shard_consumer_kernel(
    int32_t* counters,
    uint64_t region_base,
    int64_t recv_off,
    int64_t flag_off,
    int64_t send_off,
    int64_t ctrl_off,
    int64_t slot_bytes,
    int tail_idx,
    int rung_idx,
    int arrival_idx,
    int poller_idx,
    int rank,
    int world,
    int single_lane_max_bytes,
    int ring4,
    int lanes,
    int neighbor_lanes,
    int slots,
    int flag_stride,
    uint32_t nbytes,
    const void* positions_ptr,
    int pos_is_i64,
    int mask_bos_pos0,
    const uint8_t* hidden_bytes,
    const uint8_t* enorm_weight_bytes,
    float eps_e,
    const uint8_t* hnorm_weight_bytes,
    float eps_h,
    uint8_t* eagle_out_bytes,
    int tp_rank,
    int shard_size
) {
    constexpr int kHidden = 5632;
    constexpr int kWarps = 22;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int token = static_cast<int>(blockIdx.x);
    const int col = tid * 8;
    const int64_t col64 = static_cast<int64_t>(col);
    const int64_t row_pack_byte_off = (static_cast<int64_t>(token) * kHidden + col64) * 2ll;

    __shared__ uint32_t s_leader[1];
    __shared__ float sm_wsum[kWarps];
    __shared__ float sm_inv_rms[1];

    // 1. Compute `norm_h(hidden_states[token])` BEFORE `pdl_wait()` while RDMA is in flight!
    roce_pack h_pack = roce_ld_global_pack(hidden_bytes + row_pack_byte_off);
    roce_pack ge_pack = {{0u, 0u, 0u, 0u}};
    if constexpr (HAS_ENORM) {
        ge_pack = roce_ld_global_pack(enorm_weight_bytes + col64 * 2ll);
    }
    bool bos_masked = false;
    if (mask_bos_pos0 != 0 && positions_ptr != nullptr) {
        bos_masked = (roce_read_idx_elem(positions_ptr, pos_is_i64, token) == 0ll);
    }

    roce_pack norm_h_pack = h_pack;
    if constexpr (HAS_HNORM) {
        const roce_pack gh_pack = roce_ld_global_pack(hnorm_weight_bytes + col64 * 2ll);
        float h_f32[8];
        float tsum_h = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            roce_unpack_bf16x2(h_pack.w[w], h_f32[2 * w], h_f32[2 * w + 1]);
            tsum_h = __fadd_rn(tsum_h, __fmul_rn(h_f32[2 * w], h_f32[2 * w]));
            tsum_h = __fadd_rn(tsum_h, __fmul_rn(h_f32[2 * w + 1], h_f32[2 * w + 1]));
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            tsum_h = __fadd_rn(tsum_h, __shfl_down_sync(~0u, tsum_h, off));
        }
        if (lane == 0) {
            sm_wsum[warp] = tsum_h;
        }
        __syncthreads();
        if (warp == 0) {
            float bh = (lane < kWarps) ? sm_wsum[lane] : 0.0f;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                bh = __fadd_rn(bh, __shfl_down_sync(~0u, bh, off));
            }
            if (lane == 0) {
                const float var_h = __fdiv_rn(bh, static_cast<float>(kHidden));
                sm_inv_rms[0] = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(var_h, eps_h)));
            }
        }
        __syncthreads();
        const float inv_h = sm_inv_rms[0];
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            float glo, ghi;
            roce_unpack_bf16x2(gh_pack.w[w], glo, ghi);
            const float y0 = __fmul_rn(__fmul_rn(h_f32[2 * w], inv_h), glo);
            const float y1 = __fmul_rn(__fmul_rn(h_f32[2 * w + 1], inv_h), ghi);
            norm_h_pack.w[w] = roce_pack_f32x2_to_bf16x2(y0, y1);
        }
    }

    // 2. Wait for RDMA peer embeddings, reduce `inputs_embeds` in 0-ULP rank order, and compute `norm_e`:
    pdl_wait();
    const uint32_t seq = roce_ld_relaxed_gpu_u32(&counters[0]) + 1u;
    const int64_t slot = static_cast<int64_t>(seq & 1u);
    uint8_t* region = roce_ptr(region_base);

    roce_wait_peers_anygrid_rt(
        tid,
        s_leader,
        &counters[poller_idx],
        static_cast<uint32_t>(gridDim.x),
        region + flag_off,
        seq,
        region + ctrl_off,
        &counters[rung_idx],
        &counters[arrival_idx],
        nbytes,
        world,
        rank,
        lanes,
        neighbor_lanes,
        ring4,
        single_lane_max_bytes,
        slots,
        flag_stride
    );

    const roce_pack zero_pack = {{0u, 0u, 0u, 0u}};
    roce_pack norm_e_pack = zero_pack;
    if constexpr (HAS_ENORM) {
        float e_f32[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        if (!bos_masked) {
            roce_reduce_pack_bf16_rt(
                region + send_off + slot * slot_bytes,
                region + recv_off + slot * slot_bytes,
                static_cast<int64_t>(slots) * slot_bytes,
                rank,
                world,
                row_pack_byte_off,
                e_f32
            );
        }
        float tsum_e = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            tsum_e = __fadd_rn(tsum_e, __fmul_rn(e_f32[i], e_f32[i]));
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            tsum_e = __fadd_rn(tsum_e, __shfl_down_sync(~0u, tsum_e, off));
        }
        if (lane == 0) {
            sm_wsum[warp] = tsum_e;
        }
        __syncthreads();
        if (tid == 0) {
            roce_tail_anygrid_rt(&counters[tail_idx], static_cast<uint32_t>(gridDim.x), &counters[0], seq);
        }
        if (warp == 0) {
            float be = (lane < kWarps) ? sm_wsum[lane] : 0.0f;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                be = __fadd_rn(be, __shfl_down_sync(~0u, be, off));
            }
            if (lane == 0) {
                const float var_e = __fdiv_rn(be, static_cast<float>(kHidden));
                sm_inv_rms[0] = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(var_e, eps_e)));
            }
        }
        __syncthreads();
        if (!bos_masked) {
            const float inv_e = sm_inv_rms[0];
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                float glo, ghi;
                roce_unpack_bf16x2(ge_pack.w[w], glo, ghi);
                const float y0 = __fmul_rn(__fmul_rn(e_f32[2 * w], inv_e), glo);
                const float y1 = __fmul_rn(__fmul_rn(e_f32[2 * w + 1], inv_e), ghi);
                norm_e_pack.w[w] = roce_pack_f32x2_to_bf16x2(y0, y1);
            }
        }
    } else {
        if (!bos_masked) {
            norm_e_pack = roce_reduce_pack_bf16_packed_rt(
                region + send_off + slot * slot_bytes,
                region + recv_off + slot * slot_bytes,
                static_cast<int64_t>(slots) * slot_bytes,
                rank,
                world,
                row_pack_byte_off
            );
        }
        __syncthreads();
        if (tid == 0) {
            roce_tail_anygrid_rt(&counters[tail_idx], static_cast<uint32_t>(gridDim.x), &counters[0], seq);
        }
    }

    // 3. Write rank-specific `[M_d, shard_size]` (`[M_d, 3840]` on TP=3) `eagle_out` slice directly:
    const int rank_start = tp_rank * shard_size;
    const int rank_end = rank_start + shard_size;
    constexpr int kRawTotal = 2 * kHidden;  // 11264
    uint8_t* dst_row =
        eagle_out_bytes + static_cast<int64_t>(token) * static_cast<int64_t>(shard_size) * 2ll;

    if (col >= rank_start && col < rank_end) {
        const int dst_col = col - rank_start;
        roce_st_global_pack(dst_row + static_cast<int64_t>(dst_col) * 2ll, norm_e_pack);
    }
    const int h_global_col = kHidden + col;
    if (h_global_col >= rank_start && h_global_col < rank_end) {
        const int dst_col = h_global_col - rank_start;
        roce_st_global_pack(dst_row + static_cast<int64_t>(dst_col) * 2ll, norm_h_pack);
    }
    if (rank_end > kRawTotal) {
        const int pad_start_global = (rank_start > kRawTotal) ? rank_start : kRawTotal;
        const int pad_packs = (rank_end - pad_start_global) >> 3;
        const int pad_dst_col0 = pad_start_global - rank_start;
        for (int p = tid; p < pad_packs; p += 704) {
            const int dst_col = pad_dst_col0 + p * 8;
            roce_st_global_pack(dst_row + static_cast<int64_t>(dst_col) * 2ll, zero_pack);
        }
    }
    pdl_trigger();
}

// Multi-tile resident-grid (`grid <= 48`, CTA 0 always resident) peer arrival wait:
// CTA 0 waits on `rung == seq` and active peer RDMA flags, then releases `arrival = seq`
// so `stage_counter`, `rung`, and `arrival` remain strictly causal across multi-tile loops.
__device__ __forceinline__ void roce_wait_peers_block0_rt(
    int bidx,
    int tidx,
    uint32_t grid,
    const uint8_t* flags,
    uint32_t seq,
    uint8_t* ctrl,
    const void* rung,
    void* arrival,
    uint32_t nbytes,
    int world,
    int rank,
    int lanes,
    int neighbor_lanes,
    int ring4,
    int single_lane_max_bytes,
    int slots,
    int flag_stride
) {
    if (bidx == 0) {
        if (tidx < world * lanes) {
            if (grid > 1u) {
                roce_wait_device_eq(rung, seq, ctrl);
            }
            roce_wait_flags_rt(
                tidx, flags, seq, ctrl, nbytes, world, rank, lanes,
                neighbor_lanes, ring4, single_lane_max_bytes, slots, flag_stride
            );
        }
        __syncthreads();
        if (grid > 1u && tidx == 0) {
            roce_st_release_gpu_u32(arrival, seq);
        }
    } else {
        if (tidx == 0) {
            roce_wait_device_eq(arrival, seq, ctrl);
        }
        __syncthreads();
    }
}

// Strict `0-ULP` ascending rank-ordered (`source = 0 .. world - 1`) FP32 sum -> BF16x8 RNE pack
// reading `source == rank` directly from register-loaded GPU DRAM `self_pack` (zero host bounce).
__device__ __forceinline__ roce_pack roce_reduce_rs_pack_bf16_packed_rt(
    roce_pack self_pack,
    const uint8_t* recv_slot_base,
    int64_t peer_stride,
    int rank,
    int world,
    int64_t byte_off
) {
    float acc[8];
    if (world == 3) {
        roce_pack p0 = (rank == 0)
            ? self_pack
            : roce_ld_relaxed_sys_pack(recv_slot_base + 0ll * peer_stride + byte_off);
        roce_pack p1 = (rank == 1)
            ? self_pack
            : roce_ld_relaxed_sys_pack(recv_slot_base + 1ll * peer_stride + byte_off);
        roce_pack p2 = (rank == 2)
            ? self_pack
            : roce_ld_relaxed_sys_pack(recv_slot_base + 2ll * peer_stride + byte_off);
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            float lo0, hi0, lo1, hi1, lo2, hi2;
            roce_unpack_bf16x2(p0.w[w], lo0, hi0);
            roce_unpack_bf16x2(p1.w[w], lo1, hi1);
            roce_unpack_bf16x2(p2.w[w], lo2, hi2);
            acc[2 * w]     = __fadd_rn(__fadd_rn(lo0, lo1), lo2);
            acc[2 * w + 1] = __fadd_rn(__fadd_rn(hi0, hi1), hi2);
        }
    } else if (world == 4) {
        roce_pack p0 = (rank == 0)
            ? self_pack
            : roce_ld_relaxed_sys_pack(recv_slot_base + 0ll * peer_stride + byte_off);
        roce_pack p1 = (rank == 1)
            ? self_pack
            : roce_ld_relaxed_sys_pack(recv_slot_base + 1ll * peer_stride + byte_off);
        roce_pack p2 = (rank == 2)
            ? self_pack
            : roce_ld_relaxed_sys_pack(recv_slot_base + 2ll * peer_stride + byte_off);
        roce_pack p3 = (rank == 3)
            ? self_pack
            : roce_ld_relaxed_sys_pack(recv_slot_base + 3ll * peer_stride + byte_off);
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            float lo0, hi0, lo1, hi1, lo2, hi2, lo3, hi3;
            roce_unpack_bf16x2(p0.w[w], lo0, hi0);
            roce_unpack_bf16x2(p1.w[w], lo1, hi1);
            roce_unpack_bf16x2(p2.w[w], lo2, hi2);
            roce_unpack_bf16x2(p3.w[w], lo3, hi3);
            acc[2 * w]     = __fadd_rn(__fadd_rn(__fadd_rn(lo0, lo1), lo2), lo3);
            acc[2 * w + 1] = __fadd_rn(__fadd_rn(__fadd_rn(hi0, hi1), hi2), hi3);
        }
    } else {
        for (int src = 0; src < world; ++src) {
            roce_pack p = (src == rank)
                ? self_pack
                : roce_ld_relaxed_sys_pack(
                      recv_slot_base + static_cast<int64_t>(src) * peer_stride + byte_off
                  );
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                float lo, hi;
                roce_unpack_bf16x2(p.w[w], lo, hi);
                if (src == 0) {
                    acc[2 * w] = lo;
                    acc[2 * w + 1] = hi;
                } else {
                    acc[2 * w]     = __fadd_rn(acc[2 * w], lo);
                    acc[2 * w + 1] = __fadd_rn(acc[2 * w + 1], hi);
                }
            }
        }
    }
    roce_pack out_pack;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        out_pack.w[w] = roce_pack_f32x2_to_bf16x2(acc[2 * w], acc[2 * w + 1]);
    }
    return out_pack;
}

// ABI v4 Kernel 4A: AoT Zero-Copy DirectMesh Multi-Tile `0-ULP` `reduce_scatter`
// (`48` persistent CTAs = `1` wave on GB10's `48` SMs, `__launch_bounds__(256, 3)`, `Carveout = 100`).
// Supports both single-slot sequential and 2-slot double-buffered pipelined execution
// preserving SparkNet's `ROCE_SLOTS = 2` (`pending <= 2`) & `recv` consumption invariants.
__global__ __launch_bounds__(256, 3)
void sparknet_direct_reduce_scatter_0ulp_kernel(
    int32_t* counters,
    uint64_t region_base,
    int64_t recv_off,
    int64_t flag_off,
    int64_t send_off,
    int64_t ctrl_off,
    int64_t slot_bytes,
    int stage_idx,
    int tail_idx,
    int rung_idx,
    int arrival_idx,
    int rank,
    int world,
    int single_lane_max_bytes,
    int ring4,
    int lanes,
    int neighbor_lanes,
    int slots,
    int flag_stride,
    const uint8_t* full_bytes,
    uint8_t* out_local_bytes,
    int num_tokens,
    int m_shard,
    int row_packs,
    int tile_shard,
    int num_tiles,
    uint32_t chunk_bytes,
    int double_slot
) {
    pdl_wait();
    const uint32_t epoch = roce_ld_relaxed_gpu_u32(&counters[0]);
    uint8_t* region = roce_ptr(region_base);
    uint8_t* ctrl = region + ctrl_off;
    const uint8_t* flags = region + flag_off;
    const int64_t peer_stride = static_cast<int64_t>(slots) * slot_bytes;
    const uint32_t grid = static_cast<uint32_t>(gridDim.x);
    const int bidx = static_cast<int>(blockIdx.x);
    const int tidx = static_cast<int>(threadIdx.x);
    const int idx0 = bidx * 256 + tidx;
    const int stride = static_cast<int>(grid) * 256;
    const roce_pack zero_pack = {{0u, 0u, 0u, 0u}};

    auto stage_remote_tile = [&](int t_idx, uint8_t* send_slot) {
        const int t_row_off = t_idx * tile_shard;
        const int rem_rows = m_shard - t_row_off;
        const int v_chunk = (rem_rows < tile_shard) ? rem_rows : tile_shard;
        const int v_packs = v_chunk * row_packs;
        for (int p_idx = idx0; p_idx < v_packs; p_idx += stride) {
            const int r = p_idx / row_packs;
            const int col_pack = p_idx - r * row_packs;
            const int64_t dst_off = static_cast<int64_t>(p_idx) * 16ll;
            for (int step = 1; step < world; ++step) {
                int dest_r = rank + step;
                if (dest_r >= world) dest_r -= world;
                const int g_row = dest_r * m_shard + t_row_off + r;
                const roce_pack pv = (g_row < num_tokens)
                    ? roce_ld_global_pack(
                          full_bytes + (static_cast<int64_t>(g_row) * row_packs + col_pack) * 16ll
                      )
                    : zero_pack;
                roce_st_global_pack(
                    send_slot + static_cast<int64_t>(dest_r) * static_cast<int64_t>(chunk_bytes) + dst_off,
                    pv
                );
            }
        }
    };

    if (double_slot != 0 && num_tiles > 1) {
        constexpr int kPipePacks = 4;
        roce_pack pipe_buf[kPipePacks];
        #pragma unroll
        for (int k = 0; k < kPipePacks; ++k) {
            pipe_buf[k] = zero_pack;
        }

        // Prologue: stage `tile 0` into `slot ((epoch + 1) & 1)` & ring `ROCE_MODE_EXCHANGE` doorbell,
        // then preload `tile 0` local rank slice (`dest_r == rank`) while RDMA transfers `tile 0`.
        const uint32_t seq0 = epoch + 1u;
        stage_remote_tile(0, region + send_off + static_cast<int64_t>(seq0 & 1u) * slot_bytes);
        __syncthreads();
        if (tidx == 0) {
            roce_doorbell_anygrid_rt(
                &counters[stage_idx],
                grid,
                ctrl,
                chunk_bytes | kRoceModeExchange,
                seq0,
                single_lane_max_bytes,
                &counters[rung_idx]
            );
        }
        const int v_chunk0 = (m_shard < tile_shard) ? m_shard : tile_shard;
        const int v_packs0 = v_chunk0 * row_packs;
        #pragma unroll
        for (int k = 0; k < kPipePacks; ++k) {
            const int p_idx = idx0 + k * stride;
            if (p_idx < v_packs0) {
                const int r = p_idx / row_packs;
                const int col_pack = p_idx - r * row_packs;
                const int g_row_self = rank * m_shard + r;
                pipe_buf[k] = (g_row_self < num_tokens)
                    ? roce_ld_global_pack(
                          full_bytes + (static_cast<int64_t>(g_row_self) * row_packs + col_pack) * 16ll
                      )
                    : zero_pack;
            }
        }

        for (int t = 0; t < num_tiles; ++t) {
            const uint32_t seq = epoch + 1u + static_cast<uint32_t>(t);
            const int64_t slot = static_cast<int64_t>(seq & 1u);
            roce_wait_peers_block0_rt(
                bidx, tidx, grid, flags, seq, ctrl,
                &counters[rung_idx], &counters[arrival_idx],
                chunk_bytes, world, rank, lanes, neighbor_lanes,
                ring4, single_lane_max_bytes, slots, flag_stride
            );

            const uint8_t* recv_slot_base = region + recv_off + slot * slot_bytes;
            const int t_row_off = t * tile_shard;
            const int rem_rows = m_shard - t_row_off;
            const int v_chunk = (rem_rows < tile_shard) ? rem_rows : tile_shard;
            const int v_packs = v_chunk * row_packs;
            uint8_t* out_tile_base =
                out_local_bytes + static_cast<int64_t>(t_row_off) * row_packs * 16ll;

            if ((t + 1) < num_tiles) {
                // 1. Consume `recv_slot_base` (`slot`) into `pipe_buf` BEFORE ringing `seq + 1`
                //    so fast peers advancing to `seq + 2` can never race `recv[:, slot]`.
                #pragma unroll
                for (int k = 0; k < kPipePacks; ++k) {
                    const int p_idx = idx0 + k * stride;
                    if (p_idx < v_packs) {
                        pipe_buf[k] = roce_reduce_rs_pack_bf16_packed_rt(
                            pipe_buf[k],
                            recv_slot_base,
                            peer_stride,
                            rank,
                            world,
                            static_cast<int64_t>(p_idx) * 16ll
                        );
                    }
                }
                for (int p_idx = idx0 + kPipePacks * stride; p_idx < v_packs; p_idx += stride) {
                    const int r = p_idx / row_packs;
                    const int col_pack = p_idx - r * row_packs;
                    const int g_row_self = rank * m_shard + t_row_off + r;
                    const roce_pack self_p = (g_row_self < num_tokens)
                        ? roce_ld_global_pack(
                              full_bytes + (static_cast<int64_t>(g_row_self) * row_packs + col_pack) * 16ll
                          )
                        : zero_pack;
                    const roce_pack red_p = roce_reduce_rs_pack_bf16_packed_rt(
                        self_p,
                        recv_slot_base,
                        peer_stride,
                        rank,
                        world,
                        static_cast<int64_t>(p_idx) * 16ll
                    );
                    roce_st_global_pack(out_tile_base + static_cast<int64_t>(p_idx) * 16ll, red_p);
                }

                // 2. Stage `tile t + 1` into alternate slot `((seq + 1) & 1)` (now guaranteed free
                //    by `roce_wait_peers_block0_rt(seq)` -> `pending <= 2 == ROCE_SLOTS` always!)
                //    and ring `ctrl[0] = seq + 1`.
                const uint32_t next_seq = seq + 1u;
                stage_remote_tile(
                    t + 1,
                    region + send_off + static_cast<int64_t>(next_seq & 1u) * slot_bytes
                );
                __syncthreads();
                if (tidx == 0) {
                    roce_doorbell_anygrid_rt(
                        &counters[stage_idx],
                        grid,
                        ctrl,
                        chunk_bytes | kRoceModeExchange,
                        next_seq,
                        single_lane_max_bytes,
                        &counters[rung_idx]
                    );
                }
                if ((t + 1) == (num_tiles - 1)) {
                    pdl_trigger();
                }

                // 3. Overlapped with `tile t + 1` RDMA wire transfer: flush `pipe_buf` -> `out_local[t]`
                //    and preload `tile t + 1`'s local rank slice into `pipe_buf`.
                const int next_row_off = (t + 1) * tile_shard;
                const int next_rem = m_shard - next_row_off;
                const int next_v_chunk = (next_rem < tile_shard) ? next_rem : tile_shard;
                const int next_v_packs = next_v_chunk * row_packs;
                #pragma unroll
                for (int k = 0; k < kPipePacks; ++k) {
                    const int p_idx = idx0 + k * stride;
                    if (p_idx < v_packs) {
                        roce_st_global_pack(
                            out_tile_base + static_cast<int64_t>(p_idx) * 16ll,
                            pipe_buf[k]
                        );
                    }
                    if (p_idx < next_v_packs) {
                        const int r = p_idx / row_packs;
                        const int col_pack = p_idx - r * row_packs;
                        const int g_row_self = rank * m_shard + next_row_off + r;
                        pipe_buf[k] = (g_row_self < num_tokens)
                            ? roce_ld_global_pack(
                                  full_bytes + (static_cast<int64_t>(g_row_self) * row_packs + col_pack) * 16ll
                              )
                            : zero_pack;
                    }
                }
            } else {
                #pragma unroll
                for (int k = 0; k < kPipePacks; ++k) {
                    const int p_idx = idx0 + k * stride;
                    if (p_idx < v_packs) {
                        const roce_pack red_p = roce_reduce_rs_pack_bf16_packed_rt(
                            pipe_buf[k],
                            recv_slot_base,
                            peer_stride,
                            rank,
                            world,
                            static_cast<int64_t>(p_idx) * 16ll
                        );
                        roce_st_global_pack(
                            out_tile_base + static_cast<int64_t>(p_idx) * 16ll,
                            red_p
                        );
                    }
                }
                for (int p_idx = idx0 + kPipePacks * stride; p_idx < v_packs; p_idx += stride) {
                    const int r = p_idx / row_packs;
                    const int col_pack = p_idx - r * row_packs;
                    const int g_row_self = rank * m_shard + t_row_off + r;
                    const roce_pack self_p = (g_row_self < num_tokens)
                        ? roce_ld_global_pack(
                              full_bytes + (static_cast<int64_t>(g_row_self) * row_packs + col_pack) * 16ll
                          )
                        : zero_pack;
                    const roce_pack red_p = roce_reduce_rs_pack_bf16_packed_rt(
                        self_p,
                        recv_slot_base,
                        peer_stride,
                        rank,
                        world,
                        static_cast<int64_t>(p_idx) * 16ll
                    );
                    roce_st_global_pack(out_tile_base + static_cast<int64_t>(p_idx) * 16ll, red_p);
                }
            }
        }
    } else {
        for (int t = 0; t < num_tiles; ++t) {
            const uint32_t seq = epoch + 1u + static_cast<uint32_t>(t);
            const int64_t slot = static_cast<int64_t>(seq & 1u);
            stage_remote_tile(t, region + send_off + slot * slot_bytes);
            __syncthreads();
            if (tidx == 0) {
                roce_doorbell_anygrid_rt(
                    &counters[stage_idx],
                    grid,
                    ctrl,
                    chunk_bytes | kRoceModeExchange,
                    seq,
                    single_lane_max_bytes,
                    &counters[rung_idx]
                );
            }
            if (t == (num_tiles - 1)) {
                pdl_trigger();
            }

            roce_wait_peers_block0_rt(
                bidx, tidx, grid, flags, seq, ctrl,
                &counters[rung_idx], &counters[arrival_idx],
                chunk_bytes, world, rank, lanes, neighbor_lanes,
                ring4, single_lane_max_bytes, slots, flag_stride
            );

            const uint8_t* recv_slot_base = region + recv_off + slot * slot_bytes;
            const int t_row_off = t * tile_shard;
            const int rem_rows = m_shard - t_row_off;
            const int v_chunk = (rem_rows < tile_shard) ? rem_rows : tile_shard;
            const int v_packs = v_chunk * row_packs;
            uint8_t* out_tile_base =
                out_local_bytes + static_cast<int64_t>(t_row_off) * row_packs * 16ll;
            for (int p_idx = idx0; p_idx < v_packs; p_idx += stride) {
                const int r = p_idx / row_packs;
                const int col_pack = p_idx - r * row_packs;
                const int g_row_self = rank * m_shard + t_row_off + r;
                const roce_pack self_p = (g_row_self < num_tokens)
                    ? roce_ld_global_pack(
                          full_bytes + (static_cast<int64_t>(g_row_self) * row_packs + col_pack) * 16ll
                      )
                    : zero_pack;
                const roce_pack red_p = roce_reduce_rs_pack_bf16_packed_rt(
                    self_p,
                    recv_slot_base,
                    peer_stride,
                    rank,
                    world,
                    static_cast<int64_t>(p_idx) * 16ll
                );
                roce_st_global_pack(out_tile_base + static_cast<int64_t>(p_idx) * 16ll, red_p);
            }
            __syncthreads();
        }
    }

    __syncthreads();
    if (tidx == 0) {
        roce_tail_anygrid_rt(
            &counters[tail_idx],
            grid,
            &counters[0],
            epoch + static_cast<uint32_t>(num_tiles)
        );
    }
}

// ABI v4 Kernel 4B: `1 / tp_size` Column-Sliced DirectMesh Transpose (`ROCE_MODE_EXCHANGE`)
// Transposes & exchanges `[m_shard, world * col_shard]` into `[num_tokens, col_shard]`
// (`rank`'s exact `routed_expert_up_proj` column slice `[rank * col_shard : (rank + 1) * col_shard]`),
// sending ONLY `1 / world` of the columns over RoCE (`3.0x` less wire traffic on `TP=3`).
__global__ __launch_bounds__(256, 3)
void sparknet_direct_column_alltoall_0ulp_kernel(
    int32_t* counters,
    uint64_t region_base,
    int64_t recv_off,
    int64_t flag_off,
    int64_t send_off,
    int64_t ctrl_off,
    int64_t slot_bytes,
    int stage_idx,
    int tail_idx,
    int rung_idx,
    int arrival_idx,
    int rank,
    int world,
    int single_lane_max_bytes,
    int ring4,
    int lanes,
    int neighbor_lanes,
    int slots,
    int flag_stride,
    const uint8_t* local_in_bytes,
    uint8_t* out_sliced_bytes,
    int num_tokens,
    int m_shard,
    int col_shard_packs,
    int tile_rows,
    int num_tiles,
    uint32_t chunk_bytes
) {
    pdl_wait();
    const uint32_t epoch = roce_ld_relaxed_gpu_u32(&counters[0]);
    uint8_t* region = roce_ptr(region_base);
    uint8_t* ctrl = region + ctrl_off;
    const uint8_t* flags = region + flag_off;
    const int64_t peer_stride = static_cast<int64_t>(slots) * slot_bytes;
    const uint32_t grid = static_cast<uint32_t>(gridDim.x);
    const int bidx = static_cast<int>(blockIdx.x);
    const int tidx = static_cast<int>(threadIdx.x);
    const int idx0 = bidx * 256 + tidx;
    const int stride = static_cast<int>(grid) * 256;
    const int full_row_packs = world * col_shard_packs;

    for (int t = 0; t < num_tiles; ++t) {
        const uint32_t seq = epoch + 1u + static_cast<uint32_t>(t);
        const int64_t slot = static_cast<int64_t>(seq & 1u);
        uint8_t* send_slot = region + send_off + slot * slot_bytes;
        const int t_row_off = t * tile_rows;
        const int rem_rows = m_shard - t_row_off;
        const int v_rows = (rem_rows < tile_rows) ? rem_rows : tile_rows;
        const int v_packs = v_rows * col_shard_packs;

        // 1. Stage each remote peer's `[v_rows, col_shard]` column slice into `send_slot + dest_r * chunk_bytes`:
        for (int p_idx = idx0; p_idx < v_packs; p_idx += stride) {
            const int r_loc = p_idx / col_shard_packs;
            const int c_pack = p_idx - r_loc * col_shard_packs;
            const int in_row = t_row_off + r_loc;
            const int64_t dst_off = static_cast<int64_t>(p_idx) * 16ll;
            for (int step = 1; step < world; ++step) {
                int dest_r = rank + step;
                if (dest_r >= world) dest_r -= world;
                const int64_t src_pack_idx =
                    static_cast<int64_t>(in_row) * full_row_packs
                    + static_cast<int64_t>(dest_r) * col_shard_packs
                    + c_pack;
                const roce_pack pv = roce_ld_global_pack(local_in_bytes + src_pack_idx * 16ll);
                roce_st_global_pack(
                    send_slot + static_cast<int64_t>(dest_r) * static_cast<int64_t>(chunk_bytes) + dst_off,
                    pv
                );
            }
        }
        __syncthreads();
        if (tidx == 0) {
            roce_doorbell_anygrid_rt(
                &counters[stage_idx],
                grid,
                ctrl,
                chunk_bytes | kRoceModeExchange,
                seq,
                single_lane_max_bytes,
                &counters[rung_idx]
            );
        }
        if (t == (num_tiles - 1)) {
            pdl_trigger();
        }

        // 2. While RDMA transfers remote column slices on the wire, copy local rank's own
        //    `[v_rows, col_shard]` slice directly in GPU DRAM (`0` host bounce):
        for (int p_idx = idx0; p_idx < v_packs; p_idx += stride) {
            const int r_loc = p_idx / col_shard_packs;
            const int c_pack = p_idx - r_loc * col_shard_packs;
            const int in_row = t_row_off + r_loc;
            const int g_row_self = rank * m_shard + in_row;
            if (g_row_self < num_tokens) {
                const int64_t src_pack_idx =
                    static_cast<int64_t>(in_row) * full_row_packs
                    + static_cast<int64_t>(rank) * col_shard_packs
                    + c_pack;
                const int64_t dst_pack_idx =
                    static_cast<int64_t>(g_row_self) * col_shard_packs + c_pack;
                roce_st_global_pack(
                    out_sliced_bytes + dst_pack_idx * 16ll,
                    roce_ld_global_pack(local_in_bytes + src_pack_idx * 16ll)
                );
            }
        }

        // 3. Wait for active peer RDMA flags and scatter received `[v_rows, col_shard]` slices
        //    into `out_sliced[src_r * m_shard + in_row, :]` (`g_row < num_tokens`):
        roce_wait_peers_block0_rt(
            bidx, tidx, grid, flags, seq, ctrl,
            &counters[rung_idx], &counters[arrival_idx],
            chunk_bytes, world, rank, lanes, neighbor_lanes,
            ring4, single_lane_max_bytes, slots, flag_stride
        );

        const uint8_t* recv_slot_base = region + recv_off + slot * slot_bytes;
        for (int p_idx = idx0; p_idx < v_packs; p_idx += stride) {
            const int r_loc = p_idx / col_shard_packs;
            const int c_pack = p_idx - r_loc * col_shard_packs;
            const int in_row = t_row_off + r_loc;
            const int64_t rx_off = static_cast<int64_t>(p_idx) * 16ll;
            for (int step = 1; step < world; ++step) {
                int src_r = rank + step;
                if (src_r >= world) src_r -= world;
                const int g_row = src_r * m_shard + in_row;
                if (g_row < num_tokens) {
                    const roce_pack rx_p = roce_ld_relaxed_sys_pack(
                        recv_slot_base + static_cast<int64_t>(src_r) * peer_stride + rx_off
                    );
                    const int64_t dst_pack_idx =
                        static_cast<int64_t>(g_row) * col_shard_packs + c_pack;
                    roce_st_global_pack(out_sliced_bytes + dst_pack_idx * 16ll, rx_p);
                }
            }
        }
        __syncthreads();
    }

    if (tidx == 0) {
        roce_tail_anygrid_rt(
            &counters[tail_idx],
            grid,
            &counters[0],
            epoch + static_cast<uint32_t>(num_tiles)
        );
    }
}

// ---------------------------------------------------------------------------
// Wave 13 (`ABI v5`):
// - Kernel 5A: `frwr_local_wideresidual_h5632_kernel<HAS_UPDATE, HAS_EXTRA, READ2>`
//   (`__launch_bounds__(704, 1)`, `22` warps, `grid = M` for `M = 1..4096+`, `0` spills).
//   Supports `HAS_UPDATE == false` (Block-0 `wide_reads` + optional `copy_and_pin` into
//   `P_streams[:M]`) and `HAS_UPDATE == true` in-place (`new_streams_out == streams_in`)
//   for both `P_streams[:M]` (`M <= 48`) and Sequence-Parallel `[M_shard, 3*H]` prefill.
// - Kernel 5B: `trunk_roce_seed_wideresidual_h5632_consumer_kernel<READ2>`
//   (`__launch_bounds__(704, 1)`, `22` warps, `grid = M`), paired with
//   `mtp_vocab_embed_doorbell_producer_kernel` (`mask_bos_pos0 = 0`) to collapse
//   7+ Block-0 Target Trunk entry launches (+1 Triton) into 2 PDL-overlapped AoT kernels.
// ---------------------------------------------------------------------------

template <bool HAS_UPDATE, bool HAS_EXTRA, bool READ2>
__global__ __launch_bounds__(704, 1)
void frwr_local_wideresidual_h5632_kernel(
    const float* streams_in,
    const uint8_t* update_bytes,
    const uint8_t* extra_update_bytes,
    const float* write_logit,
    const float* retention_logit,
    float max_forget,
    const float* read_logit1,
    const uint8_t* weight1_bytes,
    float eps1,
    int store_normed1,
    const float* read_logit2,
    const uint8_t* weight2_bytes,
    float eps2,
    int store_normed2,
    float* new_streams_out,
    uint8_t* norm_out1_bytes,
    uint8_t* norm_out2_bytes
) {
    (void)update_bytes;
    (void)extra_update_bytes;
    (void)write_logit;
    (void)retention_logit;
    (void)max_forget;
    (void)read_logit2;
    (void)weight2_bytes;
    (void)eps2;
    (void)store_normed2;
    (void)norm_out2_bytes;

    constexpr int kHidden = 5632;
    constexpr int kWarps = 22;
    const int tid = static_cast<int>(threadIdx.x);  // 0..703 (1 bf16x8 pack per thread, zero idle lanes)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int token = static_cast<int>(blockIdx.x);
    const int64_t col = static_cast<int64_t>(tid) * 8ll;
    const int64_t row_pack_byte_off = (static_cast<int64_t>(token) * kHidden + col) * 2ll;

    __shared__ float sm_coeff[12];  // write[3], ret[3], read1[3], read2[3]
    __shared__ float sm_wsum1[kWarps];
    __shared__ float sm_wsum2[kWarps];
    __shared__ float sm_inv_rms[2];

    if (tid < 3) {
        if constexpr (HAS_UPDATE) {
            const float wl = roce_ld_global_coherent_f32(write_logit + tid);
            const float rl = roce_ld_global_coherent_f32(retention_logit + tid);
            sm_coeff[0 + tid] = __fmul_rn(sigmoid_exact_f32(wl), 2.0f);
            sm_coeff[3 + tid] = __fmaf_rn(sigmoid_exact_f32(-rl), -max_forget, 1.0f);
        } else {
            sm_coeff[0 + tid] = 0.0f;
            sm_coeff[3 + tid] = 0.0f;
        }
        sm_coeff[6 + tid] = (read_logit1 != nullptr)
            ? sigmoid_exact_f32(roce_ld_global_coherent_f32(read_logit1 + tid))
            : 0.0f;
        if constexpr (READ2) {
            sm_coeff[9 + tid] = sigmoid_exact_f32(roce_ld_global_coherent_f32(read_logit2 + tid));
        }
    }

    roce_pack g1_pack = {{0u, 0u, 0u, 0u}};
    if (store_normed1 != 0 && weight1_bytes != nullptr) {
        g1_pack = roce_ld_global_pack(weight1_bytes + col * 2ll);
    }
    roce_pack g2_pack = {{0u, 0u, 0u, 0u}};
    if constexpr (READ2) {
        if (store_normed2 != 0 && weight2_bytes != nullptr) {
            g2_pack = roce_ld_global_pack(weight2_bytes + col * 2ll);
        }
    }

    pdl_wait();
    __syncthreads();

    const int64_t base0 = (static_cast<int64_t>(token) * 3ll + 0ll) * kHidden + col;
    const int64_t base1 = (static_cast<int64_t>(token) * 3ll + 1ll) * kHidden + col;
    const int64_t base2 = (static_cast<int64_t>(token) * 3ll + 2ll) * kHidden + col;

    // Load all 24 FP32 elements at `(token, col..col+7)` into registers BEFORE writing back:
    // guarantees 100% in-place safety when `new_streams_out == streams_in` (zero aliasing).
    float s0[8], s1[8], s2[8];
    {
        const float4 a0 = roce_ld_global_coherent_f32x4(streams_in + base0);
        const float4 b0 = roce_ld_global_coherent_f32x4(streams_in + base0 + 4);
        const float4 a1 = roce_ld_global_coherent_f32x4(streams_in + base1);
        const float4 b1 = roce_ld_global_coherent_f32x4(streams_in + base1 + 4);
        const float4 a2 = roce_ld_global_coherent_f32x4(streams_in + base2);
        const float4 b2 = roce_ld_global_coherent_f32x4(streams_in + base2 + 4);
        s0[0] = a0.x; s0[1] = a0.y; s0[2] = a0.z; s0[3] = a0.w;
        s0[4] = b0.x; s0[5] = b0.y; s0[6] = b0.z; s0[7] = b0.w;
        s1[0] = a1.x; s1[1] = a1.y; s1[2] = a1.z; s1[3] = a1.w;
        s1[4] = b1.x; s1[5] = b1.y; s1[6] = b1.z; s1[7] = b1.w;
        s2[0] = a2.x; s2[1] = a2.y; s2[2] = a2.z; s2[3] = a2.w;
        s2[4] = b2.x; s2[5] = b2.y; s2[6] = b2.z; s2[7] = b2.w;
    }

    if constexpr (HAS_UPDATE) {
        const roce_pack upd_pack = roce_ld_global_pack(update_bytes + row_pack_byte_off);
        float upd[8];
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            roce_unpack_bf16x2(upd_pack.w[w], upd[2 * w], upd[2 * w + 1]);
        }
        if constexpr (HAS_EXTRA) {
            const roce_pack ext_pack = roce_ld_global_pack(extra_update_bytes + row_pack_byte_off);
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                float elo, ehi;
                roce_unpack_bf16x2(ext_pack.w[w], elo, ehi);
                upd[2 * w]     = __fadd_rn(upd[2 * w], elo);
                upd[2 * w + 1] = __fadd_rn(upd[2 * w + 1], ehi);
            }
        }
        const float w0 = sm_coeff[0], w1 = sm_coeff[1], w2 = sm_coeff[2];
        const float r0 = sm_coeff[3], r1 = sm_coeff[4], r2 = sm_coeff[5];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            s0[i] = __fmaf_rn(upd[i], w0, __fmul_rn(s0[i], r0));
            s1[i] = __fmaf_rn(upd[i], w1, __fmul_rn(s1[i], r1));
            s2[i] = __fmaf_rn(upd[i], w2, __fmul_rn(s2[i], r2));
        }
        roce_st_global_coherent_f32x4(new_streams_out + base0,     s0[0], s0[1], s0[2], s0[3]);
        roce_st_global_coherent_f32x4(new_streams_out + base0 + 4, s0[4], s0[5], s0[6], s0[7]);
        roce_st_global_coherent_f32x4(new_streams_out + base1,     s1[0], s1[1], s1[2], s1[3]);
        roce_st_global_coherent_f32x4(new_streams_out + base1 + 4, s1[4], s1[5], s1[6], s1[7]);
        roce_st_global_coherent_f32x4(new_streams_out + base2,     s2[0], s2[1], s2[2], s2[3]);
        roce_st_global_coherent_f32x4(new_streams_out + base2 + 4, s2[4], s2[5], s2[6], s2[7]);
    } else {
        if (new_streams_out != nullptr && new_streams_out != streams_in) {
            roce_st_global_coherent_f32x4(new_streams_out + base0,     s0[0], s0[1], s0[2], s0[3]);
            roce_st_global_coherent_f32x4(new_streams_out + base0 + 4, s0[4], s0[5], s0[6], s0[7]);
            roce_st_global_coherent_f32x4(new_streams_out + base1,     s1[0], s1[1], s1[2], s1[3]);
            roce_st_global_coherent_f32x4(new_streams_out + base1 + 4, s1[4], s1[5], s1[6], s1[7]);
            roce_st_global_coherent_f32x4(new_streams_out + base2,     s2[0], s2[1], s2[2], s2[3]);
            roce_st_global_coherent_f32x4(new_streams_out + base2 + 4, s2[4], s2[5], s2[6], s2[7]);
        }
    }

    const bool do_read1 = (store_normed1 != 0 && read_logit1 != nullptr && weight1_bytes != nullptr && norm_out1_bytes != nullptr);
    if (!do_read1 && !READ2) {
        pdl_trigger();
        return;
    }

    const float f1_0 = sm_coeff[6], f1_1 = sm_coeff[7], f1_2 = sm_coeff[8];
    float f2_0 = 0.0f, f2_1 = 0.0f, f2_2 = 0.0f;
    if constexpr (READ2) {
        f2_0 = sm_coeff[9]; f2_1 = sm_coeff[10]; f2_2 = sm_coeff[11];
    }

    float x1_f32[8];
    float x2_f32[8];
    float tsum1 = 0.0f;
    float tsum2 = 0.0f;

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float m1 = __fmaf_rn(f1_0, s0[i], 0.0f);
        m1 = __fmaf_rn(f1_1, s1[i], m1);
        m1 = __fmaf_rn(f1_2, s2[i], m1);
        const float x1 = round_f32_to_bf16_f32(m1);
        x1_f32[i] = x1;
        tsum1 = __fadd_rn(tsum1, __fmul_rn(x1, x1));

        if constexpr (READ2) {
            float m2 = __fmaf_rn(f2_0, s0[i], 0.0f);
            m2 = __fmaf_rn(f2_1, s1[i], m2);
            m2 = __fmaf_rn(f2_2, s2[i], m2);
            const float x2 = round_f32_to_bf16_f32(m2);
            x2_f32[i] = x2;
            tsum2 = __fadd_rn(tsum2, __fmul_rn(x2, x2));
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        tsum1 = __fadd_rn(tsum1, __shfl_down_sync(~0u, tsum1, off));
        if constexpr (READ2) {
            tsum2 = __fadd_rn(tsum2, __shfl_down_sync(~0u, tsum2, off));
        }
    }
    if (lane == 0) {
        sm_wsum1[warp] = tsum1;
        if constexpr (READ2) {
            sm_wsum2[warp] = tsum2;
        }
    }
    __syncthreads();

    if (warp == 0) {
        float b1 = (lane < kWarps) ? sm_wsum1[lane] : 0.0f;
        float b2 = 0.0f;
        if constexpr (READ2) {
            b2 = (lane < kWarps) ? sm_wsum2[lane] : 0.0f;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            b1 = __fadd_rn(b1, __shfl_down_sync(~0u, b1, off));
            if constexpr (READ2) {
                b2 = __fadd_rn(b2, __shfl_down_sync(~0u, b2, off));
            }
        }
        if (lane == 0) {
            const float var1 = __fdiv_rn(b1, static_cast<float>(kHidden));
            sm_inv_rms[0] = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(var1, eps1)));
            if constexpr (READ2) {
                const float var2 = __fdiv_rn(b2, static_cast<float>(kHidden));
                sm_inv_rms[1] = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(var2, eps2)));
            }
        }
    }
    __syncthreads();

    if (do_read1) {
        const float inv1 = sm_inv_rms[0];
        roce_pack out1_pack;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            float glo, ghi;
            roce_unpack_bf16x2(g1_pack.w[w], glo, ghi);
            const float y0 = __fmul_rn(__fmul_rn(x1_f32[2 * w], inv1), glo);
            const float y1 = __fmul_rn(__fmul_rn(x1_f32[2 * w + 1], inv1), ghi);
            out1_pack.w[w] = roce_pack_f32x2_to_bf16x2(y0, y1);
        }
        roce_st_global_pack(norm_out1_bytes + row_pack_byte_off, out1_pack);
    }

    if constexpr (READ2) {
        const float inv2 = sm_inv_rms[1];
        if (store_normed2 != 0 && norm_out2_bytes != nullptr) {
            roce_pack out2_pack;
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                float glo, ghi;
                roce_unpack_bf16x2(g2_pack.w[w], glo, ghi);
                const float y0 = __fmul_rn(__fmul_rn(x2_f32[2 * w], inv2), glo);
                const float y1 = __fmul_rn(__fmul_rn(x2_f32[2 * w + 1], inv2), ghi);
                out2_pack.w[w] = roce_pack_f32x2_to_bf16x2(y0, y1);
            }
            roce_st_global_pack(norm_out2_bytes + row_pack_byte_off, out2_pack);
        }
    }
    pdl_trigger();
}

template <bool READ2>
__global__ __launch_bounds__(704, 1)
void trunk_roce_seed_wideresidual_h5632_consumer_kernel(
    int32_t* counters,
    uint64_t region_base,
    int64_t recv_off,
    int64_t flag_off,
    int64_t send_off,
    int64_t ctrl_off,
    int64_t slot_bytes,
    int tail_idx,
    int rung_idx,
    int arrival_idx,
    int poller_idx,
    int rank,
    int world,
    int single_lane_max_bytes,
    int ring4,
    int lanes,
    int neighbor_lanes,
    int slots,
    int flag_stride,
    uint32_t nbytes,
    const float* read_logit1,
    const uint8_t* weight1_bytes,
    float eps1,
    int store_normed1,
    const float* read_logit2,
    const uint8_t* weight2_bytes,
    float eps2,
    int store_normed2,
    float* streams_out,
    uint8_t* norm_out1_bytes,
    uint8_t* norm_out2_bytes
) {
    (void)read_logit2;
    (void)weight2_bytes;
    (void)eps2;
    (void)store_normed2;
    (void)norm_out2_bytes;

    constexpr int kHidden = 5632;
    constexpr int kWarps = 22;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int token = static_cast<int>(blockIdx.x);
    const int64_t col = static_cast<int64_t>(tid) * 8ll;
    const int64_t row_pack_byte_off = (static_cast<int64_t>(token) * kHidden + col) * 2ll;

    __shared__ uint32_t s_leader[1];
    __shared__ float sm_coeff[6];  // read1[3], read2[3]
    __shared__ float sm_wsum1[kWarps];
    __shared__ float sm_wsum2[kWarps];
    __shared__ float sm_inv_rms[2];

    // Preload Block-0 `read_logit1/2` and `RMSNorm` `weight1/2` BEFORE `pdl_wait()` during RDMA flight:
    if (tid < 3) {
        sm_coeff[0 + tid] = sigmoid_exact_f32(roce_ld_global_coherent_f32(read_logit1 + tid));
        if constexpr (READ2) {
            sm_coeff[3 + tid] = sigmoid_exact_f32(roce_ld_global_coherent_f32(read_logit2 + tid));
        }
    }
    const roce_pack g1_pack = roce_ld_global_pack(weight1_bytes + col * 2ll);
    roce_pack g2_pack = {{0u, 0u, 0u, 0u}};
    if constexpr (READ2) {
        g2_pack = roce_ld_global_pack(weight2_bytes + col * 2ll);
    }

    pdl_wait();
    const uint32_t seq = roce_ld_relaxed_gpu_u32(&counters[0]) + 1u;
    const int64_t slot = static_cast<int64_t>(seq & 1u);
    uint8_t* region = roce_ptr(region_base);

    roce_wait_peers_anygrid_rt(
        tid,
        s_leader,
        &counters[poller_idx],
        static_cast<uint32_t>(gridDim.x),
        region + flag_off,
        seq,
        region + ctrl_off,
        &counters[rung_idx],
        &counters[arrival_idx],
        nbytes,
        world,
        rank,
        lanes,
        neighbor_lanes,
        ring4,
        single_lane_max_bytes,
        slots,
        flag_stride
    );

    float h_f32[8];
    roce_reduce_pack_bf16_rt(
        region + send_off + slot * slot_bytes,
        region + recv_off + slot * slot_bytes,
        static_cast<int64_t>(slots) * slot_bytes,
        rank,
        world,
        row_pack_byte_off,
        h_f32
    );

    // Seed FP32 `s0 = s1 = s2 = h_f32` into `streams_out` (`P_streams[:M]` when `M <= 48`):
    {
        const int64_t base0 = (static_cast<int64_t>(token) * 3ll + 0ll) * kHidden + col;
        const int64_t base1 = (static_cast<int64_t>(token) * 3ll + 1ll) * kHidden + col;
        const int64_t base2 = (static_cast<int64_t>(token) * 3ll + 2ll) * kHidden + col;
        roce_st_global_coherent_f32x4(streams_out + base0,     h_f32[0], h_f32[1], h_f32[2], h_f32[3]);
        roce_st_global_coherent_f32x4(streams_out + base0 + 4, h_f32[4], h_f32[5], h_f32[6], h_f32[7]);
        roce_st_global_coherent_f32x4(streams_out + base1,     h_f32[0], h_f32[1], h_f32[2], h_f32[3]);
        roce_st_global_coherent_f32x4(streams_out + base1 + 4, h_f32[4], h_f32[5], h_f32[6], h_f32[7]);
        roce_st_global_coherent_f32x4(streams_out + base2,     h_f32[0], h_f32[1], h_f32[2], h_f32[3]);
        roce_st_global_coherent_f32x4(streams_out + base2 + 4, h_f32[4], h_f32[5], h_f32[6], h_f32[7]);
    }

    const float f1_0 = sm_coeff[0], f1_1 = sm_coeff[1], f1_2 = sm_coeff[2];
    float f2_0 = 0.0f, f2_1 = 0.0f, f2_2 = 0.0f;
    if constexpr (READ2) {
        f2_0 = sm_coeff[3]; f2_1 = sm_coeff[4]; f2_2 = sm_coeff[5];
    }

    float x1_f32[8];
    float x2_f32[8];
    float tsum1 = 0.0f;
    float tsum2 = 0.0f;

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float hv = h_f32[i];
        float m1 = __fmaf_rn(f1_0, hv, 0.0f);
        m1 = __fmaf_rn(f1_1, hv, m1);
        m1 = __fmaf_rn(f1_2, hv, m1);
        const float x1 = round_f32_to_bf16_f32(m1);
        x1_f32[i] = x1;
        tsum1 = __fadd_rn(tsum1, __fmul_rn(x1, x1));

        if constexpr (READ2) {
            float m2 = __fmaf_rn(f2_0, hv, 0.0f);
            m2 = __fmaf_rn(f2_1, hv, m2);
            m2 = __fmaf_rn(f2_2, hv, m2);
            const float x2 = round_f32_to_bf16_f32(m2);
            x2_f32[i] = x2;
            tsum2 = __fadd_rn(tsum2, __fmul_rn(x2, x2));
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        tsum1 = __fadd_rn(tsum1, __shfl_down_sync(~0u, tsum1, off));
        if constexpr (READ2) {
            tsum2 = __fadd_rn(tsum2, __shfl_down_sync(~0u, tsum2, off));
        }
    }
    if (lane == 0) {
        sm_wsum1[warp] = tsum1;
        if constexpr (READ2) {
            sm_wsum2[warp] = tsum2;
        }
    }
    __syncthreads();

    if (tid == 0) {
        roce_tail_anygrid_rt(&counters[tail_idx], static_cast<uint32_t>(gridDim.x), &counters[0], seq);
    }

    if (warp == 0) {
        float b1 = (lane < kWarps) ? sm_wsum1[lane] : 0.0f;
        float b2 = 0.0f;
        if constexpr (READ2) {
            b2 = (lane < kWarps) ? sm_wsum2[lane] : 0.0f;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            b1 = __fadd_rn(b1, __shfl_down_sync(~0u, b1, off));
            if constexpr (READ2) {
                b2 = __fadd_rn(b2, __shfl_down_sync(~0u, b2, off));
            }
        }
        if (lane == 0) {
            const float var1 = __fdiv_rn(b1, static_cast<float>(kHidden));
            sm_inv_rms[0] = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(var1, eps1)));
            if constexpr (READ2) {
                const float var2 = __fdiv_rn(b2, static_cast<float>(kHidden));
                sm_inv_rms[1] = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(var2, eps2)));
            }
        }
    }
    __syncthreads();

    const float inv1 = sm_inv_rms[0];
    if (store_normed1 != 0 && norm_out1_bytes != nullptr) {
        roce_pack out1_pack;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            float glo, ghi;
            roce_unpack_bf16x2(g1_pack.w[w], glo, ghi);
            const float y0 = __fmul_rn(__fmul_rn(x1_f32[2 * w], inv1), glo);
            const float y1 = __fmul_rn(__fmul_rn(x1_f32[2 * w + 1], inv1), ghi);
            out1_pack.w[w] = roce_pack_f32x2_to_bf16x2(y0, y1);
        }
        roce_st_global_pack(norm_out1_bytes + row_pack_byte_off, out1_pack);
    }

    if constexpr (READ2) {
        const float inv2 = sm_inv_rms[1];
        if (store_normed2 != 0 && norm_out2_bytes != nullptr) {
            roce_pack out2_pack;
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                float glo, ghi;
                roce_unpack_bf16x2(g2_pack.w[w], glo, ghi);
                const float y0 = __fmul_rn(__fmul_rn(x2_f32[2 * w], inv2), glo);
                const float y1 = __fmul_rn(__fmul_rn(x2_f32[2 * w + 1], inv2), ghi);
                out2_pack.w[w] = roce_pack_f32x2_to_bf16x2(y0, y1);
            }
            roce_st_global_pack(norm_out2_bytes + row_pack_byte_off, out2_pack);
        }
    }
    pdl_trigger();
}

static std::atomic<uint64_t> s_roce_carveout_mask{0ULL};
static std::atomic<size_t> s_max_apw_bytes[64];

inline size_t ensure_frwr_device_setup() {
    size_t max_apw = 0;
#ifdef CUDART_VERSION
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) {
        const uint64_t dev_bit = 1ULL << static_cast<unsigned>(dev);
        if ((s_roce_carveout_mask.load(std::memory_order_acquire) & dev_bit) == 0ULL) {
            (void)cudaFuncSetAttribute(
                roce_stage_doorbell_producer_kernel,
                cudaFuncAttributePreferredSharedMemoryCarveout,
                100
            );
            (void)cudaFuncSetAttribute(
                roce_wait_reduce_bf16_consumer_kernel,
                cudaFuncAttributePreferredSharedMemoryCarveout,
                100
            );
            (void)cudaFuncSetAttribute(
                frwr_copy_streams_f32_kernel,
                cudaFuncAttributePreferredSharedMemoryCarveout,
                100
            );
            (void)cudaFuncSetAttribute(
                fused_roce_wideresidual_h5632_consumer_kernel<false, false>,
                cudaFuncAttributePreferredSharedMemoryCarveout,
                100
            );
            (void)cudaFuncSetAttribute(
                fused_roce_wideresidual_h5632_consumer_kernel<true, false>,
                cudaFuncAttributePreferredSharedMemoryCarveout,
                100
            );
            (void)cudaFuncSetAttribute(
                fused_roce_wideresidual_h5632_consumer_kernel<false, true>,
                cudaFuncAttributePreferredSharedMemoryCarveout,
                100
            );
            (void)cudaFuncSetAttribute(
                fused_roce_wideresidual_h5632_consumer_kernel<true, true>,
                cudaFuncAttributePreferredSharedMemoryCarveout,
                100
            );
            (void)cudaFuncSetAttribute(
                fused_roce_wideresidual_general_consumer_kernel,
                cudaFuncAttributePreferredSharedMemoryCarveout,
                100
            );
            (void)cudaFuncSetAttribute(
                fused_roce_add_rmsnorm_h5632_consumer_kernel<false, false>,
                cudaFuncAttributePreferredSharedMemoryCarveout,
                100
            );
            (void)cudaFuncSetAttribute(
                fused_roce_add_rmsnorm_h5632_consumer_kernel<false, true>,
                cudaFuncAttributePreferredSharedMemoryCarveout,
                100
            );
            (void)cudaFuncSetAttribute(
                fused_roce_add_rmsnorm_h5632_consumer_kernel<true, false>,
                cudaFuncAttributePreferredSharedMemoryCarveout,
                100
            );
            (void)cudaFuncSetAttribute(
                fused_roce_add_rmsnorm_h5632_consumer_kernel<true, true>,
                cudaFuncAttributePreferredSharedMemoryCarveout,
                100
            );
            (void)cudaFuncSetAttribute(
                mtp_vocab_embed_doorbell_producer_kernel,
                cudaFuncAttributePreferredSharedMemoryCarveout,
                100
            );
            (void)cudaFuncSetAttribute(
                mtp_roce_enorm_hnorm_eagle_shard_consumer_kernel<false, false>,
                cudaFuncAttributePreferredSharedMemoryCarveout,
                100
            );
            (void)cudaFuncSetAttribute(
                mtp_roce_enorm_hnorm_eagle_shard_consumer_kernel<true, true>,
                cudaFuncAttributePreferredSharedMemoryCarveout,
                100
            );
            (void)cudaFuncSetAttribute(
                mtp_roce_enorm_hnorm_eagle_shard_consumer_kernel<true, false>,
                cudaFuncAttributePreferredSharedMemoryCarveout,
                100
            );
            (void)cudaFuncSetAttribute(
                mtp_roce_enorm_hnorm_eagle_shard_consumer_kernel<false, true>,
                cudaFuncAttributePreferredSharedMemoryCarveout,
                100
            );
            (void)cudaFuncSetAttribute(
                sparknet_direct_reduce_scatter_0ulp_kernel,
                cudaFuncAttributePreferredSharedMemoryCarveout,
                100
            );
            (void)cudaFuncSetAttribute(
                sparknet_direct_column_alltoall_0ulp_kernel,
                cudaFuncAttributePreferredSharedMemoryCarveout,
                100
            );
            (void)cudaFuncSetAttribute(
                frwr_local_wideresidual_h5632_kernel<false, false, false>,
                cudaFuncAttributePreferredSharedMemoryCarveout,
                100
            );
            (void)cudaFuncSetAttribute(
                frwr_local_wideresidual_h5632_kernel<false, false, true>,
                cudaFuncAttributePreferredSharedMemoryCarveout,
                100
            );
            (void)cudaFuncSetAttribute(
                frwr_local_wideresidual_h5632_kernel<true, false, false>,
                cudaFuncAttributePreferredSharedMemoryCarveout,
                100
            );
            (void)cudaFuncSetAttribute(
                frwr_local_wideresidual_h5632_kernel<true, true, false>,
                cudaFuncAttributePreferredSharedMemoryCarveout,
                100
            );
            (void)cudaFuncSetAttribute(
                frwr_local_wideresidual_h5632_kernel<true, false, true>,
                cudaFuncAttributePreferredSharedMemoryCarveout,
                100
            );
            (void)cudaFuncSetAttribute(
                frwr_local_wideresidual_h5632_kernel<true, true, true>,
                cudaFuncAttributePreferredSharedMemoryCarveout,
                100
            );
            (void)cudaFuncSetAttribute(
                trunk_roce_seed_wideresidual_h5632_consumer_kernel<false>,
                cudaFuncAttributePreferredSharedMemoryCarveout,
                100
            );
            (void)cudaFuncSetAttribute(
                trunk_roce_seed_wideresidual_h5632_consumer_kernel<true>,
                cudaFuncAttributePreferredSharedMemoryCarveout,
                100
            );
            cudaDeviceProp prop{};
            if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
                s_max_apw_bytes[dev].store(
                    static_cast<size_t>(prop.accessPolicyMaxWindowSize),
                    std::memory_order_relaxed
                );
            }
            (void)cudaGetLastError();
            s_roce_carveout_mask.fetch_or(dev_bit, std::memory_order_release);
        }
        max_apw = s_max_apw_bytes[dev].load(std::memory_order_relaxed);
    }
#endif
    return max_apw;
}

}  // namespace

extern "C" int frwr_abi_version() {
    return 5;
}

extern "C" int frwr_configure_persisting_l2(size_t target_bytes) {
#ifdef CUDART_VERSION
    int dev = 0;
    cudaError_t err = cudaGetDevice(&dev);
    if (err != cudaSuccess) {
        return static_cast<int>(err);
    }
    cudaDeviceProp prop{};
    err = cudaGetDeviceProperties(&prop, dev);
    if (err != cudaSuccess) {
        return static_cast<int>(err);
    }
    if (dev >= 0 && dev < 64) {
        s_max_apw_bytes[dev].store(
            static_cast<size_t>(prop.accessPolicyMaxWindowSize),
            std::memory_order_relaxed
        );
    }
    const size_t max_persist = static_cast<size_t>(prop.persistingL2CacheMaxSize);
    if (max_persist == 0) {
        return 0;
    }
    const size_t clamped = std::min<size_t>(max_persist, target_bytes);
    err = cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, clamped);
    return static_cast<int>(err);
#else
    (void)target_bytes;
    return 0;
#endif
}

extern "C" int frwr_reset_stream_access_policy(void* stream) {
#ifdef CUDART_VERSION
    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.base_ptr = nullptr;
    attr.accessPolicyWindow.num_bytes = 0;
    attr.accessPolicyWindow.hitRatio = 0.0f;
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyNormal;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
    cudaError_t err = cudaStreamSetAttribute(
        static_cast<cudaStream_t>(stream),
        cudaStreamAttributeAccessPolicyWindow,
        &attr
    );
    if (err == cudaSuccess) {
        (void)cudaCtxResetPersistingL2Cache();
        (void)cudaGetLastError();
    }
    return static_cast<int>(err);
#else
    (void)stream;
    return 0;
#endif
}

extern "C" int frwr_copy_and_pin_streams_f32_launch(
    const void* src_f32,
    void* dst_f32,
    int64_t num_floats,
    int64_t pin_streams_bytes,
    void* stream
) {
    if (src_f32 == nullptr || dst_f32 == nullptr || num_floats <= 0) {
        return -2;
    }
    const size_t max_apw = ensure_frwr_device_setup();
    const int64_t num_vecs = (num_floats + 3ll) >> 2;
    int grid = static_cast<int>((num_vecs + 255ll) / 256ll);
    if (grid > 48) grid = 48;
    if (grid < 1) grid = 1;

    cudaLaunchAttribute attr_apw = {};
    unsigned int num_attrs = 0u;
    if (pin_streams_bytes > 0 && max_apw > 0) {
        const size_t win_bytes = std::min<size_t>(
            static_cast<size_t>(pin_streams_bytes),
            max_apw
        );
        if (win_bytes > 0) {
            attr_apw.id = cudaLaunchAttributeAccessPolicyWindow;
            attr_apw.val.accessPolicyWindow.base_ptr = dst_f32;
            attr_apw.val.accessPolicyWindow.num_bytes = win_bytes;
            attr_apw.val.accessPolicyWindow.hitRatio = 1.0f;
            attr_apw.val.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
            attr_apw.val.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
            num_attrs = 1u;
        }
    }

    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(static_cast<unsigned int>(grid), 1u, 1u);
    cfg.blockDim = dim3(256u, 1u, 1u);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = static_cast<cudaStream_t>(stream);
    cfg.attrs = (num_attrs > 0u) ? &attr_apw : nullptr;
    cfg.numAttrs = num_attrs;

    cudaError_t err = cudaLaunchKernelEx(
        &cfg,
        frwr_copy_streams_f32_kernel,
        static_cast<const float*>(src_f32),
        static_cast<float*>(dst_f32),
        num_floats
    );
    return static_cast<int>(err);
}

extern "C" int sparknet_direct_stage_doorbell_launch(
    void* counters_ptr,
    uint64_t region_base,
    int64_t send_off,
    int64_t ctrl_off,
    int64_t slot_bytes,
    int stage_idx,
    int rung_idx,
    int single_lane_max_bytes,
    const void* src_bf16,
    int64_t num_bf16_elems,
    int enable_pdl,
    void* stream
) {
    if (
        counters_ptr == nullptr
        || src_bf16 == nullptr
        || num_bf16_elems <= 0
        || (num_bf16_elems & 7ll) != 0ll
        || slot_bytes <= 0
    ) {
        return -2;
    }
    const int64_t size_packs64 = num_bf16_elems >> 3;
    const int64_t nbytes64 = size_packs64 * 16ll;
    if (nbytes64 > slot_bytes || size_packs64 > 0x7FFFFFFFll) {
        return -2;
    }
    (void)ensure_frwr_device_setup();

    const int size_packs = static_cast<int>(size_packs64);
    const uint32_t nbytes = static_cast<uint32_t>(nbytes64);
    constexpr int stage_threads = 256;
    int stage_grid = (size_packs + stage_threads - 1) / stage_threads;
    if (stage_grid > 48) stage_grid = 48;
    if (stage_grid < 1) stage_grid = 1;

    cudaLaunchAttribute attr_pdl = {};
    attr_pdl.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr_pdl.val.programmaticStreamSerializationAllowed = 1;

    cudaLaunchConfig_t cfg_prod = {};
    cfg_prod.gridDim = dim3(static_cast<unsigned int>(stage_grid), 1u, 1u);
    cfg_prod.blockDim = dim3(static_cast<unsigned int>(stage_threads), 1u, 1u);
    cfg_prod.dynamicSmemBytes = 0;
    cfg_prod.stream = static_cast<cudaStream_t>(stream);
    if (enable_pdl != 0) {
        cfg_prod.attrs = &attr_pdl;
        cfg_prod.numAttrs = 1;
    }

    cudaError_t err = cudaLaunchKernelEx(
        &cfg_prod,
        roce_stage_doorbell_producer_kernel,
        static_cast<const uint8_t*>(src_bf16),
        static_cast<int32_t*>(counters_ptr),
        region_base,
        send_off,
        ctrl_off,
        slot_bytes,
        stage_idx,
        rung_idx,
        single_lane_max_bytes,
        size_packs,
        nbytes
    );
    return static_cast<int>(err);
}

extern "C" int sparknet_direct_wait_reduce_bf16_launch(
    void* counters_ptr,
    uint64_t region_base,
    int64_t recv_off,
    int64_t flag_off,
    int64_t send_off,
    int64_t ctrl_off,
    int64_t slot_bytes,
    int tail_idx,
    int rung_idx,
    int arrival_idx,
    int poller_idx,
    int rank,
    int world,
    int single_lane_max_bytes,
    int ring4,
    int lanes,
    int neighbor_lanes,
    int slots,
    int flag_stride,
    void* dst_bf16,
    int64_t num_bf16_elems,
    int enable_pdl,
    void* stream
) {
    if (
        counters_ptr == nullptr
        || dst_bf16 == nullptr
        || num_bf16_elems <= 0
        || (num_bf16_elems & 7ll) != 0ll
        || slot_bytes <= 0
        || world <= 1
        || world > 8
    ) {
        return -2;
    }
    const int64_t size_packs64 = num_bf16_elems >> 3;
    const int64_t nbytes64 = size_packs64 * 16ll;
    if (nbytes64 > slot_bytes || size_packs64 > 0x7FFFFFFFll) {
        return -2;
    }
    (void)ensure_frwr_device_setup();

    const int size_packs = static_cast<int>(size_packs64);
    const uint32_t nbytes = static_cast<uint32_t>(nbytes64);
    constexpr int cons_threads = 256;
    int cons_grid = (size_packs + cons_threads - 1) / cons_threads;
    if (cons_grid > 48) cons_grid = 48;
    if (cons_grid < 1) cons_grid = 1;

    cudaLaunchAttribute attr_pdl = {};
    attr_pdl.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr_pdl.val.programmaticStreamSerializationAllowed = 1;

    cudaLaunchConfig_t cfg_cons = {};
    cfg_cons.gridDim = dim3(static_cast<unsigned int>(cons_grid), 1u, 1u);
    cfg_cons.blockDim = dim3(static_cast<unsigned int>(cons_threads), 1u, 1u);
    cfg_cons.dynamicSmemBytes = 0;
    cfg_cons.stream = static_cast<cudaStream_t>(stream);
    if (enable_pdl != 0) {
        cfg_cons.attrs = &attr_pdl;
        cfg_cons.numAttrs = 1;
    }

    cudaError_t err = cudaLaunchKernelEx(
        &cfg_cons,
        roce_wait_reduce_bf16_consumer_kernel,
        static_cast<int32_t*>(counters_ptr),
        region_base,
        recv_off,
        flag_off,
        send_off,
        ctrl_off,
        slot_bytes,
        tail_idx,
        rung_idx,
        arrival_idx,
        poller_idx,
        rank,
        world,
        single_lane_max_bytes,
        ring4,
        lanes,
        neighbor_lanes,
        slots,
        flag_stride,
        size_packs,
        nbytes,
        static_cast<uint8_t*>(dst_bf16)
    );
    return static_cast<int>(err);
}

extern "C" int fused_roce_wideresidual_v2_launch(
    void* counters_ptr,
    uint64_t region_base,
    int64_t recv_off,
    int64_t flag_off,
    int64_t send_off,
    int64_t ctrl_off,
    int64_t slot_bytes,
    int stage_idx,
    int tail_idx,
    int rung_idx,
    int arrival_idx,
    int poller_idx,
    int rank,
    int world,
    int single_lane_max_bytes,
    int ring4,
    int lanes,
    int neighbor_lanes,
    int slots,
    int flag_stride,
    const void* streams_f32,
    const void* update_bf16,
    const void* extra_update_bf16,
    const void* write_logit_f32,
    const void* retention_logit_f32,
    float max_forget,
    const void* read_logit1_f32,
    const void* weight1_bf16,
    float eps1,
    int store_normed1,
    const void* read_logit2_f32,
    const void* weight2_bf16,
    float eps2,
    int read2,
    int store_normed2,
    void* new_streams_f32,
    void* norm_out1_bf16,
    void* norm_out2_bf16,
    int M,
    int H,
    int enable_pdl,
    void* stream,
    int64_t pin_streams_bytes
) {
    if (M <= 0 || H <= 0 || (H & 7) != 0 || H > 8192 || world <= 1 || world > 8) {
        return -2;
    }
    const size_t max_apw = ensure_frwr_device_setup();

    const int size_packs = (M * H) >> 3;
    const uint32_t nbytes = static_cast<uint32_t>(size_packs) * 16u;
    const int stage_threads = 256;
    int stage_grid = (size_packs + stage_threads - 1) / stage_threads;
    if (stage_grid > 48) stage_grid = 48;
    if (stage_grid < 1) stage_grid = 1;

    cudaStream_t st = static_cast<cudaStream_t>(stream);
    cudaLaunchAttribute attr_pdl = {};
    attr_pdl.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr_pdl.val.programmaticStreamSerializationAllowed = 1;

    // 1. Launch Primary PDL Producer (`roce_stage_doorbell_producer_kernel`, NO accessPolicyWindow):
    cudaLaunchConfig_t cfg_prod = {};
    cfg_prod.gridDim = dim3(static_cast<unsigned int>(stage_grid), 1u, 1u);
    cfg_prod.blockDim = dim3(static_cast<unsigned int>(stage_threads), 1u, 1u);
    cfg_prod.dynamicSmemBytes = 0;
    cfg_prod.stream = st;
    if (enable_pdl != 0) {
        cfg_prod.attrs = &attr_pdl;
        cfg_prod.numAttrs = 1;
    }
    cudaError_t err = cudaLaunchKernelEx(
        &cfg_prod,
        roce_stage_doorbell_producer_kernel,
        static_cast<const uint8_t*>(update_bf16),
        static_cast<int32_t*>(counters_ptr),
        region_base,
        send_off,
        ctrl_off,
        slot_bytes,
        stage_idx,
        rung_idx,
        single_lane_max_bytes,
        size_packs,
        nbytes
    );
    if (err != cudaSuccess) {
        return static_cast<int>(err);
    }

    // 2. Launch Secondary PDL Consumer (`fused_roce_wideresidual_*_consumer_kernel`):
    //    Attach `cudaLaunchAttributeAccessPolicyWindow` strictly on `cfg_cons` when `pin_streams_bytes > 0`!
    cudaLaunchAttribute cons_attrs[2] = {};
    unsigned int num_cons_attrs = 0u;
    if (enable_pdl != 0) {
        cons_attrs[num_cons_attrs] = attr_pdl;
        ++num_cons_attrs;
    }
    if (pin_streams_bytes > 0 && new_streams_f32 != nullptr && max_apw > 0) {
        const size_t win_bytes = std::min<size_t>(
            static_cast<size_t>(pin_streams_bytes),
            max_apw
        );
        if (win_bytes > 0) {
            cudaLaunchAttribute& attr_apw = cons_attrs[num_cons_attrs];
            attr_apw.id = cudaLaunchAttributeAccessPolicyWindow;
            attr_apw.val.accessPolicyWindow.base_ptr = new_streams_f32;
            attr_apw.val.accessPolicyWindow.num_bytes = win_bytes;
            attr_apw.val.accessPolicyWindow.hitRatio = 1.0f;
            attr_apw.val.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
            attr_apw.val.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
            ++num_cons_attrs;
        }
    }

    cudaLaunchConfig_t cfg_cons = {};
    cfg_cons.gridDim = dim3(static_cast<unsigned int>(M), 1u, 1u);
    cfg_cons.blockDim = dim3(H == 5632 ? 704u : 256u, 1u, 1u);
    cfg_cons.dynamicSmemBytes = 0;
    cfg_cons.stream = st;
    cfg_cons.attrs = (num_cons_attrs > 0u) ? cons_attrs : nullptr;
    cfg_cons.numAttrs = num_cons_attrs;

    const bool has_extra = (extra_update_bf16 != nullptr);
    const bool has_read2 = (read2 != 0 && read_logit2_f32 != nullptr && weight2_bf16 != nullptr);

    if (H == 5632) {
        auto launch_h5632 = [&](auto kfn) {
            return cudaLaunchKernelEx(
                &cfg_cons,
                kfn,
                static_cast<int32_t*>(counters_ptr),
                region_base,
                recv_off,
                flag_off,
                send_off,
                ctrl_off,
                slot_bytes,
                tail_idx,
                rung_idx,
                arrival_idx,
                poller_idx,
                rank,
                world,
                single_lane_max_bytes,
                ring4,
                lanes,
                neighbor_lanes,
                slots,
                flag_stride,
                nbytes,
                static_cast<const float*>(streams_f32),
                static_cast<const uint8_t*>(extra_update_bf16),
                static_cast<const float*>(write_logit_f32),
                static_cast<const float*>(retention_logit_f32),
                max_forget,
                static_cast<const float*>(read_logit1_f32),
                static_cast<const uint8_t*>(weight1_bf16),
                eps1,
                store_normed1,
                static_cast<const float*>(read_logit2_f32),
                static_cast<const uint8_t*>(weight2_bf16),
                eps2,
                store_normed2,
                static_cast<float*>(new_streams_f32),
                static_cast<uint8_t*>(norm_out1_bf16),
                static_cast<uint8_t*>(norm_out2_bf16)
            );
        };
        if (!has_extra && !has_read2) {
            err = launch_h5632(fused_roce_wideresidual_h5632_consumer_kernel<false, false>);
        } else if (has_extra && !has_read2) {
            err = launch_h5632(fused_roce_wideresidual_h5632_consumer_kernel<true, false>);
        } else if (!has_extra && has_read2) {
            err = launch_h5632(fused_roce_wideresidual_h5632_consumer_kernel<false, true>);
        } else {
            err = launch_h5632(fused_roce_wideresidual_h5632_consumer_kernel<true, true>);
        }
    } else {
        err = cudaLaunchKernelEx(
            &cfg_cons,
            fused_roce_wideresidual_general_consumer_kernel,
            static_cast<int32_t*>(counters_ptr),
            region_base,
            recv_off,
            flag_off,
            send_off,
            ctrl_off,
            slot_bytes,
            tail_idx,
            rung_idx,
            arrival_idx,
            poller_idx,
            rank,
            world,
            single_lane_max_bytes,
            ring4,
            lanes,
            neighbor_lanes,
            slots,
            flag_stride,
            nbytes,
            static_cast<const float*>(streams_f32),
            static_cast<const uint8_t*>(extra_update_bf16),
            static_cast<const float*>(write_logit_f32),
            static_cast<const float*>(retention_logit_f32),
            max_forget,
            static_cast<const float*>(read_logit1_f32),
            static_cast<const uint8_t*>(weight1_bf16),
            eps1,
            store_normed1,
            static_cast<const float*>(read_logit2_f32),
            static_cast<const uint8_t*>(weight2_bf16),
            eps2,
            has_read2 ? 1 : 0,
            store_normed2,
            static_cast<float*>(new_streams_f32),
            static_cast<uint8_t*>(norm_out1_bf16),
            static_cast<uint8_t*>(norm_out2_bf16),
            H
        );
    }
    return static_cast<int>(err);
}

extern "C" int fused_roce_wideresidual_launch(
    void* counters_ptr,
    uint64_t region_base,
    int64_t recv_off,
    int64_t flag_off,
    int64_t send_off,
    int64_t ctrl_off,
    int64_t slot_bytes,
    int stage_idx,
    int tail_idx,
    int rung_idx,
    int arrival_idx,
    int poller_idx,
    int rank,
    int world,
    int single_lane_max_bytes,
    int ring4,
    int lanes,
    int neighbor_lanes,
    int slots,
    int flag_stride,
    const void* streams_f32,
    const void* update_bf16,
    const void* extra_update_bf16,
    const void* write_logit_f32,
    const void* retention_logit_f32,
    float max_forget,
    const void* read_logit1_f32,
    const void* weight1_bf16,
    float eps1,
    int store_normed1,
    const void* read_logit2_f32,
    const void* weight2_bf16,
    float eps2,
    int read2,
    int store_normed2,
    void* new_streams_f32,
    void* norm_out1_bf16,
    void* norm_out2_bf16,
    int M,
    int H,
    int enable_pdl,
    void* stream
) {
    return fused_roce_wideresidual_v2_launch(
        counters_ptr,
        region_base,
        recv_off,
        flag_off,
        send_off,
        ctrl_off,
        slot_bytes,
        stage_idx,
        tail_idx,
        rung_idx,
        arrival_idx,
        poller_idx,
        rank,
        world,
        single_lane_max_bytes,
        ring4,
        lanes,
        neighbor_lanes,
        slots,
        flag_stride,
        streams_f32,
        update_bf16,
        extra_update_bf16,
        write_logit_f32,
        retention_logit_f32,
        max_forget,
        read_logit1_f32,
        weight1_bf16,
        eps1,
        store_normed1,
        read_logit2_f32,
        weight2_bf16,
        eps2,
        read2,
        store_normed2,
        new_streams_f32,
        norm_out1_bf16,
        norm_out2_bf16,
        M,
        H,
        enable_pdl,
        stream,
        0ll
    );
}

extern "C" int fused_roce_wideresidual_consumer_only_launch(
    void* counters_ptr,
    uint64_t region_base,
    int64_t recv_off,
    int64_t flag_off,
    int64_t send_off,
    int64_t ctrl_off,
    int64_t slot_bytes,
    int tail_idx,
    int rung_idx,
    int arrival_idx,
    int poller_idx,
    int rank,
    int world,
    int single_lane_max_bytes,
    int ring4,
    int lanes,
    int neighbor_lanes,
    int slots,
    int flag_stride,
    const void* streams_f32,
    const void* extra_update_bf16,
    const void* write_logit_f32,
    const void* retention_logit_f32,
    float max_forget,
    const void* read_logit1_f32,
    const void* weight1_bf16,
    float eps1,
    int store_normed1,
    const void* read_logit2_f32,
    const void* weight2_bf16,
    float eps2,
    int read2,
    int store_normed2,
    void* new_streams_f32,
    void* norm_out1_bf16,
    void* norm_out2_bf16,
    int M,
    int H,
    int enable_pdl,
    void* stream,
    int64_t pin_streams_bytes
) {
    if (
        counters_ptr == nullptr
        || streams_f32 == nullptr
        || write_logit_f32 == nullptr
        || retention_logit_f32 == nullptr
        || read_logit1_f32 == nullptr
        || weight1_bf16 == nullptr
        || new_streams_f32 == nullptr
        || M <= 0
        || H <= 0
        || (H & 7) != 0
        || H > 8192
        || world <= 1
        || world > 8
    ) {
        return -2;
    }
    const int size_packs = (M * H) >> 3;
    const uint32_t nbytes = static_cast<uint32_t>(size_packs) * 16u;
    if (slot_bytes <= 0 || static_cast<int64_t>(nbytes) > slot_bytes) {
        return -2;
    }
    const size_t max_apw = ensure_frwr_device_setup();

    cudaStream_t st = static_cast<cudaStream_t>(stream);
    cudaLaunchAttribute attr_pdl = {};
    attr_pdl.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr_pdl.val.programmaticStreamSerializationAllowed = 1;

    cudaLaunchAttribute cons_attrs[2] = {};
    unsigned int num_cons_attrs = 0u;
    if (enable_pdl != 0) {
        cons_attrs[num_cons_attrs] = attr_pdl;
        ++num_cons_attrs;
    }
    if (pin_streams_bytes > 0 && new_streams_f32 != nullptr && max_apw > 0) {
        const size_t win_bytes = std::min<size_t>(
            static_cast<size_t>(pin_streams_bytes),
            max_apw
        );
        if (win_bytes > 0) {
            cudaLaunchAttribute& attr_apw = cons_attrs[num_cons_attrs];
            attr_apw.id = cudaLaunchAttributeAccessPolicyWindow;
            attr_apw.val.accessPolicyWindow.base_ptr = new_streams_f32;
            attr_apw.val.accessPolicyWindow.num_bytes = win_bytes;
            attr_apw.val.accessPolicyWindow.hitRatio = 1.0f;
            attr_apw.val.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
            attr_apw.val.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
            ++num_cons_attrs;
        }
    }

    cudaLaunchConfig_t cfg_cons = {};
    cfg_cons.gridDim = dim3(static_cast<unsigned int>(M), 1u, 1u);
    cfg_cons.blockDim = dim3(H == 5632 ? 704u : 256u, 1u, 1u);
    cfg_cons.dynamicSmemBytes = 0;
    cfg_cons.stream = st;
    cfg_cons.attrs = (num_cons_attrs > 0u) ? cons_attrs : nullptr;
    cfg_cons.numAttrs = num_cons_attrs;

    const bool has_extra = (extra_update_bf16 != nullptr);
    const bool has_read2 = (read2 != 0 && read_logit2_f32 != nullptr && weight2_bf16 != nullptr);
    cudaError_t err = cudaSuccess;

    if (H == 5632) {
        auto launch_h5632 = [&](auto kfn) {
            return cudaLaunchKernelEx(
                &cfg_cons,
                kfn,
                static_cast<int32_t*>(counters_ptr),
                region_base,
                recv_off,
                flag_off,
                send_off,
                ctrl_off,
                slot_bytes,
                tail_idx,
                rung_idx,
                arrival_idx,
                poller_idx,
                rank,
                world,
                single_lane_max_bytes,
                ring4,
                lanes,
                neighbor_lanes,
                slots,
                flag_stride,
                nbytes,
                static_cast<const float*>(streams_f32),
                static_cast<const uint8_t*>(extra_update_bf16),
                static_cast<const float*>(write_logit_f32),
                static_cast<const float*>(retention_logit_f32),
                max_forget,
                static_cast<const float*>(read_logit1_f32),
                static_cast<const uint8_t*>(weight1_bf16),
                eps1,
                store_normed1,
                static_cast<const float*>(read_logit2_f32),
                static_cast<const uint8_t*>(weight2_bf16),
                eps2,
                store_normed2,
                static_cast<float*>(new_streams_f32),
                static_cast<uint8_t*>(norm_out1_bf16),
                static_cast<uint8_t*>(norm_out2_bf16)
            );
        };
        if (!has_extra && !has_read2) {
            err = launch_h5632(fused_roce_wideresidual_h5632_consumer_kernel<false, false>);
        } else if (has_extra && !has_read2) {
            err = launch_h5632(fused_roce_wideresidual_h5632_consumer_kernel<true, false>);
        } else if (!has_extra && has_read2) {
            err = launch_h5632(fused_roce_wideresidual_h5632_consumer_kernel<false, true>);
        } else {
            err = launch_h5632(fused_roce_wideresidual_h5632_consumer_kernel<true, true>);
        }
    } else {
        err = cudaLaunchKernelEx(
            &cfg_cons,
            fused_roce_wideresidual_general_consumer_kernel,
            static_cast<int32_t*>(counters_ptr),
            region_base,
            recv_off,
            flag_off,
            send_off,
            ctrl_off,
            slot_bytes,
            tail_idx,
            rung_idx,
            arrival_idx,
            poller_idx,
            rank,
            world,
            single_lane_max_bytes,
            ring4,
            lanes,
            neighbor_lanes,
            slots,
            flag_stride,
            nbytes,
            static_cast<const float*>(streams_f32),
            static_cast<const uint8_t*>(extra_update_bf16),
            static_cast<const float*>(write_logit_f32),
            static_cast<const float*>(retention_logit_f32),
            max_forget,
            static_cast<const float*>(read_logit1_f32),
            static_cast<const uint8_t*>(weight1_bf16),
            eps1,
            store_normed1,
            static_cast<const float*>(read_logit2_f32),
            static_cast<const uint8_t*>(weight2_bf16),
            eps2,
            has_read2 ? 1 : 0,
            store_normed2,
            static_cast<float*>(new_streams_f32),
            static_cast<uint8_t*>(norm_out1_bf16),
            static_cast<uint8_t*>(norm_out2_bf16),
            H
        );
    }
    return static_cast<int>(err);
}

extern "C" int fused_roce_add_rmsnorm_h5632_consumer_launch(
    void* counters_ptr,
    uint64_t region_base,
    int64_t recv_off,
    int64_t flag_off,
    int64_t send_off,
    int64_t ctrl_off,
    int64_t slot_bytes,
    int tail_idx,
    int rung_idx,
    int arrival_idx,
    int poller_idx,
    int rank,
    int world,
    int single_lane_max_bytes,
    int ring4,
    int lanes,
    int neighbor_lanes,
    int slots,
    int flag_stride,
    const void* residual_in_bf16,
    void* residual_out_bf16,
    const void* weight_bf16,
    float eps,
    void* norm_out_bf16,
    int M,
    int enable_pdl,
    void* stream
) {
    constexpr int kHidden = 5632;
    if (
        counters_ptr == nullptr
        || weight_bf16 == nullptr
        || norm_out_bf16 == nullptr
        || M <= 0
        || world <= 1
        || world > 8
    ) {
        return -2;
    }
    const int64_t nbytes64 = static_cast<int64_t>(M) * kHidden * 2ll;
    if (slot_bytes <= 0 || nbytes64 > slot_bytes || nbytes64 > 0x7FFFFFFFll) {
        return -2;
    }
    (void)ensure_frwr_device_setup();

    cudaLaunchAttribute attr_pdl = {};
    attr_pdl.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr_pdl.val.programmaticStreamSerializationAllowed = 1;

    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(static_cast<unsigned int>(M), 1u, 1u);
    cfg.blockDim = dim3(704u, 1u, 1u);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = static_cast<cudaStream_t>(stream);
    if (enable_pdl != 0) {
        cfg.attrs = &attr_pdl;
        cfg.numAttrs = 1u;
    }

    const uint32_t nbytes = static_cast<uint32_t>(nbytes64);
    const bool has_res_in = (residual_in_bf16 != nullptr);
    const bool store_res_out = (residual_out_bf16 != nullptr);
    auto launch_fn = [&](auto kfn) {
        return cudaLaunchKernelEx(
            &cfg,
            kfn,
            static_cast<int32_t*>(counters_ptr),
            region_base,
            recv_off,
            flag_off,
            send_off,
            ctrl_off,
            slot_bytes,
            tail_idx,
            rung_idx,
            arrival_idx,
            poller_idx,
            rank,
            world,
            single_lane_max_bytes,
            ring4,
            lanes,
            neighbor_lanes,
            slots,
            flag_stride,
            nbytes,
            static_cast<const uint8_t*>(residual_in_bf16),
            static_cast<uint8_t*>(residual_out_bf16),
            static_cast<const uint8_t*>(weight_bf16),
            eps,
            static_cast<uint8_t*>(norm_out_bf16)
        );
    };

    cudaError_t err = cudaSuccess;
    if (!has_res_in && !store_res_out) {
        err = launch_fn(fused_roce_add_rmsnorm_h5632_consumer_kernel<false, false>);
    } else if (!has_res_in && store_res_out) {
        err = launch_fn(fused_roce_add_rmsnorm_h5632_consumer_kernel<false, true>);
    } else if (has_res_in && !store_res_out) {
        err = launch_fn(fused_roce_add_rmsnorm_h5632_consumer_kernel<true, false>);
    } else {
        err = launch_fn(fused_roce_add_rmsnorm_h5632_consumer_kernel<true, true>);
    }
    return static_cast<int>(err);
}

extern "C" int fused_roce_add_rmsnorm_h5632_launch(
    void* counters_ptr,
    uint64_t region_base,
    int64_t recv_off,
    int64_t flag_off,
    int64_t send_off,
    int64_t ctrl_off,
    int64_t slot_bytes,
    int stage_idx,
    int tail_idx,
    int rung_idx,
    int arrival_idx,
    int poller_idx,
    int rank,
    int world,
    int single_lane_max_bytes,
    int ring4,
    int lanes,
    int neighbor_lanes,
    int slots,
    int flag_stride,
    const void* update_bf16,
    const void* residual_in_bf16,
    void* residual_out_bf16,
    const void* weight_bf16,
    float eps,
    void* norm_out_bf16,
    int M,
    int enable_pdl,
    void* stream
) {
    constexpr int kHidden = 5632;
    if (update_bf16 == nullptr || M <= 0) {
        return -2;
    }
    const int rc = sparknet_direct_stage_doorbell_launch(
        counters_ptr,
        region_base,
        send_off,
        ctrl_off,
        slot_bytes,
        stage_idx,
        rung_idx,
        single_lane_max_bytes,
        update_bf16,
        static_cast<int64_t>(M) * kHidden,
        enable_pdl,
        stream
    );
    if (rc != 0) {
        return rc;
    }
    return fused_roce_add_rmsnorm_h5632_consumer_launch(
        counters_ptr,
        region_base,
        recv_off,
        flag_off,
        send_off,
        ctrl_off,
        slot_bytes,
        tail_idx,
        rung_idx,
        arrival_idx,
        poller_idx,
        rank,
        world,
        single_lane_max_bytes,
        ring4,
        lanes,
        neighbor_lanes,
        slots,
        flag_stride,
        residual_in_bf16,
        residual_out_bf16,
        weight_bf16,
        eps,
        norm_out_bf16,
        M,
        enable_pdl,
        stream
    );
}

extern "C" int mtp_vocab_embed_doorbell_producer_launch(
    void* counters_ptr,
    uint64_t region_base,
    int64_t send_off,
    int64_t ctrl_off,
    int64_t slot_bytes,
    int stage_idx,
    int rung_idx,
    int single_lane_max_bytes,
    const void* input_ids,
    int ids_is_i64,
    const void* positions,
    int pos_is_i64,
    int mask_bos_pos0,
    const void* embed_weight_bf16,
    int64_t embed_num_rows,
    int64_t org_vocab_start,
    int64_t org_vocab_end,
    int64_t num_org_vocab_padding,
    int64_t added_vocab_start,
    int64_t added_vocab_end,
    int M,
    int H,
    int enable_pdl,
    void* stream
) {
    if (
        counters_ptr == nullptr
        || input_ids == nullptr
        || embed_weight_bf16 == nullptr
        || embed_num_rows <= 0
        || M <= 0
        || H <= 0
        || (H & 7) != 0
    ) {
        return -2;
    }
    const int64_t nbytes64 = static_cast<int64_t>(M) * static_cast<int64_t>(H) * 2ll;
    if (slot_bytes <= 0 || nbytes64 > slot_bytes || nbytes64 > 0x7FFFFFFFll) {
        return -2;
    }
    (void)ensure_frwr_device_setup();

    cudaLaunchAttribute attr_pdl = {};
    attr_pdl.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr_pdl.val.programmaticStreamSerializationAllowed = 1;

    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(static_cast<unsigned int>(M), 1u, 1u);
    cfg.blockDim = dim3(256u, 1u, 1u);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = static_cast<cudaStream_t>(stream);
    if (enable_pdl != 0) {
        cfg.attrs = &attr_pdl;
        cfg.numAttrs = 1u;
    }

    cudaError_t err = cudaLaunchKernelEx(
        &cfg,
        mtp_vocab_embed_doorbell_producer_kernel,
        static_cast<int32_t*>(counters_ptr),
        region_base,
        send_off,
        ctrl_off,
        slot_bytes,
        stage_idx,
        rung_idx,
        single_lane_max_bytes,
        input_ids,
        ids_is_i64,
        positions,
        pos_is_i64,
        mask_bos_pos0,
        static_cast<const uint8_t*>(embed_weight_bf16),
        embed_num_rows,
        org_vocab_start,
        org_vocab_end,
        num_org_vocab_padding,
        added_vocab_start,
        added_vocab_end,
        H,
        static_cast<uint32_t>(nbytes64)
    );
    return static_cast<int>(err);
}

extern "C" int mtp_roce_enorm_hnorm_eagle_shard_consumer_launch(
    void* counters_ptr,
    uint64_t region_base,
    int64_t recv_off,
    int64_t flag_off,
    int64_t send_off,
    int64_t ctrl_off,
    int64_t slot_bytes,
    int tail_idx,
    int rung_idx,
    int arrival_idx,
    int poller_idx,
    int rank,
    int world,
    int single_lane_max_bytes,
    int ring4,
    int lanes,
    int neighbor_lanes,
    int slots,
    int flag_stride,
    const void* positions,
    int pos_is_i64,
    int mask_bos_pos0,
    const void* hidden_states_bf16,
    const void* enorm_weight_bf16,
    float eps_e,
    const void* hnorm_weight_bf16,
    float eps_h,
    void* eagle_out_bf16,
    int M,
    int tp_rank,
    int shard_size,
    int enable_pdl,
    void* stream
) {
    constexpr int kHidden = 5632;
    if (
        counters_ptr == nullptr
        || hidden_states_bf16 == nullptr
        || eagle_out_bf16 == nullptr
        || M <= 0
        || tp_rank < 0
        || shard_size <= 0
        || (shard_size & 7) != 0
        || world <= 1
        || world > 8
    ) {
        return -2;
    }
    const int64_t nbytes64 = static_cast<int64_t>(M) * kHidden * 2ll;
    if (slot_bytes <= 0 || nbytes64 > slot_bytes || nbytes64 > 0x7FFFFFFFll) {
        return -2;
    }
    (void)ensure_frwr_device_setup();

    cudaLaunchAttribute attr_pdl = {};
    attr_pdl.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr_pdl.val.programmaticStreamSerializationAllowed = 1;

    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(static_cast<unsigned int>(M), 1u, 1u);
    cfg.blockDim = dim3(704u, 1u, 1u);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = static_cast<cudaStream_t>(stream);
    if (enable_pdl != 0) {
        cfg.attrs = &attr_pdl;
        cfg.numAttrs = 1u;
    }

    const uint32_t nbytes = static_cast<uint32_t>(nbytes64);
    const bool has_enorm = (enorm_weight_bf16 != nullptr);
    const bool has_hnorm = (hnorm_weight_bf16 != nullptr);
    auto launch_fn = [&](auto kfn) {
        return cudaLaunchKernelEx(
            &cfg,
            kfn,
            static_cast<int32_t*>(counters_ptr),
            region_base,
            recv_off,
            flag_off,
            send_off,
            ctrl_off,
            slot_bytes,
            tail_idx,
            rung_idx,
            arrival_idx,
            poller_idx,
            rank,
            world,
            single_lane_max_bytes,
            ring4,
            lanes,
            neighbor_lanes,
            slots,
            flag_stride,
            nbytes,
            positions,
            pos_is_i64,
            mask_bos_pos0,
            static_cast<const uint8_t*>(hidden_states_bf16),
            static_cast<const uint8_t*>(enorm_weight_bf16),
            eps_e,
            static_cast<const uint8_t*>(hnorm_weight_bf16),
            eps_h,
            static_cast<uint8_t*>(eagle_out_bf16),
            tp_rank,
            shard_size
        );
    };

    cudaError_t err = cudaSuccess;
    if (has_enorm && has_hnorm) {
        err = launch_fn(mtp_roce_enorm_hnorm_eagle_shard_consumer_kernel<true, true>);
    } else if (!has_enorm && !has_hnorm) {
        err = launch_fn(mtp_roce_enorm_hnorm_eagle_shard_consumer_kernel<false, false>);
    } else if (has_enorm && !has_hnorm) {
        err = launch_fn(mtp_roce_enorm_hnorm_eagle_shard_consumer_kernel<true, false>);
    } else {
        err = launch_fn(mtp_roce_enorm_hnorm_eagle_shard_consumer_kernel<false, true>);
    }
    return static_cast<int>(err);
}

extern "C" int sparknet_direct_reduce_scatter_0ulp_launch(
    void* counters_ptr,
    uint64_t region_base,
    int64_t recv_off,
    int64_t flag_off,
    int64_t send_off,
    int64_t ctrl_off,
    int64_t slot_bytes,
    int stage_idx,
    int tail_idx,
    int rung_idx,
    int arrival_idx,
    int poller_idx,
    int rank,
    int world,
    int single_lane_max_bytes,
    int ring4,
    int lanes,
    int neighbor_lanes,
    int slots,
    int flag_stride,
    const void* full_bf16,
    void* out_local_bf16,
    int num_tokens,
    int width,
    int tile_shard,
    int double_slot,
    int enable_pdl,
    void* stream
) {
    (void)poller_idx;
    if (
        counters_ptr == nullptr
        || full_bf16 == nullptr
        || out_local_bf16 == nullptr
        || num_tokens <= 0
        || width <= 0
        || (width & 7) != 0
        || slot_bytes <= 0
        || world <= 1
        || world > 8
        || rank < 0
        || rank >= world
        || slots < 2
        || lanes < 1
    ) {
        return -2;
    }
    const int m_pad = ((num_tokens + world - 1) / world) * world;
    const int m_shard = m_pad / world;
    const int64_t cap_bytes = std::min<int64_t>(slot_bytes, 2097152ll);
    const int64_t row_bytes = static_cast<int64_t>(width) * 2ll;
    int eff_tile_shard = tile_shard;
    if (eff_tile_shard <= 0) {
        int64_t raw_max_rows = cap_bytes / row_bytes;
        if (row_bytes == 5632ll * 2ll && cap_bytes >= 2097152ll && raw_max_rows > 184ll) {
            raw_max_rows = 184ll;
        }
        eff_tile_shard = static_cast<int>(raw_max_rows / static_cast<int64_t>(world));
    }
    if (eff_tile_shard > m_shard) {
        eff_tile_shard = m_shard;
    }
    if (eff_tile_shard < 1) {
        return -2;
    }
    const int64_t chunk_bytes64 = static_cast<int64_t>(eff_tile_shard) * row_bytes;
    if (
        chunk_bytes64 <= 0
        || (chunk_bytes64 & 15ll) != 0ll
        || chunk_bytes64 * static_cast<int64_t>(world) > slot_bytes
        || chunk_bytes64 > 0x3FFFFFFFll
    ) {
        return -2;
    }
    const int num_tiles = (m_shard + eff_tile_shard - 1) / eff_tile_shard;
    (void)ensure_frwr_device_setup();

    cudaLaunchAttribute attr_pdl = {};
    attr_pdl.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr_pdl.val.programmaticStreamSerializationAllowed = 1;

    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(48u, 1u, 1u);
    cfg.blockDim = dim3(256u, 1u, 1u);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = static_cast<cudaStream_t>(stream);
    if (enable_pdl != 0) {
        cfg.attrs = &attr_pdl;
        cfg.numAttrs = 1u;
    }

    cudaError_t err = cudaLaunchKernelEx(
        &cfg,
        sparknet_direct_reduce_scatter_0ulp_kernel,
        static_cast<int32_t*>(counters_ptr),
        region_base,
        recv_off,
        flag_off,
        send_off,
        ctrl_off,
        slot_bytes,
        stage_idx,
        tail_idx,
        rung_idx,
        arrival_idx,
        rank,
        world,
        single_lane_max_bytes,
        ring4,
        lanes,
        neighbor_lanes,
        slots,
        flag_stride,
        static_cast<const uint8_t*>(full_bf16),
        static_cast<uint8_t*>(out_local_bf16),
        num_tokens,
        m_shard,
        width >> 3,
        eff_tile_shard,
        num_tiles,
        static_cast<uint32_t>(chunk_bytes64),
        double_slot
    );
    return static_cast<int>(err);
}

extern "C" int sparknet_direct_column_alltoall_0ulp_launch(
    void* counters_ptr,
    uint64_t region_base,
    int64_t recv_off,
    int64_t flag_off,
    int64_t send_off,
    int64_t ctrl_off,
    int64_t slot_bytes,
    int stage_idx,
    int tail_idx,
    int rung_idx,
    int arrival_idx,
    int poller_idx,
    int rank,
    int world,
    int single_lane_max_bytes,
    int ring4,
    int lanes,
    int neighbor_lanes,
    int slots,
    int flag_stride,
    const void* local_in_bf16,
    void* out_sliced_bf16,
    int num_tokens,
    int m_shard,
    int col_shard,
    int enable_pdl,
    void* stream
) {
    (void)poller_idx;
    if (
        counters_ptr == nullptr
        || local_in_bf16 == nullptr
        || out_sliced_bf16 == nullptr
        || num_tokens <= 0
        || m_shard <= 0
        || col_shard <= 0
        || (col_shard & 7) != 0
        || slot_bytes <= 0
        || world <= 1
        || world > 8
        || rank < 0
        || rank >= world
        || slots < 2
        || lanes < 1
    ) {
        return -2;
    }
    const int expected_m_shard = (num_tokens + world - 1) / world;
    if (m_shard != expected_m_shard) {
        return -2;
    }
    const int64_t cap_bytes = std::min<int64_t>(slot_bytes, 2097152ll);
    const int64_t slice_row_bytes = static_cast<int64_t>(col_shard) * 2ll;
    const int max_tile_rows = static_cast<int>(
        cap_bytes / (static_cast<int64_t>(world) * slice_row_bytes)
    );
    if (max_tile_rows < 1) {
        return -2;
    }
    const int tile_rows = (m_shard < max_tile_rows) ? m_shard : max_tile_rows;
    const int num_tiles = (m_shard + tile_rows - 1) / tile_rows;
    const int64_t chunk_bytes64 = static_cast<int64_t>(tile_rows) * slice_row_bytes;
    if (
        chunk_bytes64 <= 0
        || (chunk_bytes64 & 15ll) != 0ll
        || chunk_bytes64 * static_cast<int64_t>(world) > slot_bytes
        || chunk_bytes64 > 0x3FFFFFFFll
    ) {
        return -2;
    }
    (void)ensure_frwr_device_setup();

    cudaLaunchAttribute attr_pdl = {};
    attr_pdl.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr_pdl.val.programmaticStreamSerializationAllowed = 1;

    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(48u, 1u, 1u);
    cfg.blockDim = dim3(256u, 1u, 1u);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = static_cast<cudaStream_t>(stream);
    if (enable_pdl != 0) {
        cfg.attrs = &attr_pdl;
        cfg.numAttrs = 1u;
    }

    cudaError_t err = cudaLaunchKernelEx(
        &cfg,
        sparknet_direct_column_alltoall_0ulp_kernel,
        static_cast<int32_t*>(counters_ptr),
        region_base,
        recv_off,
        flag_off,
        send_off,
        ctrl_off,
        slot_bytes,
        stage_idx,
        tail_idx,
        rung_idx,
        arrival_idx,
        rank,
        world,
        single_lane_max_bytes,
        ring4,
        lanes,
        neighbor_lanes,
        slots,
        flag_stride,
        static_cast<const uint8_t*>(local_in_bf16),
        static_cast<uint8_t*>(out_sliced_bf16),
        num_tokens,
        m_shard,
        col_shard >> 3,
        tile_rows,
        num_tiles,
        static_cast<uint32_t>(chunk_bytes64)
    );
    return static_cast<int>(err);
}

extern "C" int frwr_local_wideresidual_h5632_launch(
    const void* streams_f32,
    const void* update_bf16,
    const void* extra_update_bf16,
    const void* write_logit_f32,
    const void* retention_logit_f32,
    float max_forget,
    const void* read_logit1_f32,
    const void* weight1_bf16,
    float eps1,
    int store_normed1,
    const void* read_logit2_f32,
    const void* weight2_bf16,
    float eps2,
    int read2,
    int store_normed2,
    void* new_streams_f32,
    void* norm_out1_bf16,
    void* norm_out2_bf16,
    int M,
    int enable_pdl,
    void* stream,
    int64_t pin_streams_bytes
) {
    if (streams_f32 == nullptr || M <= 0) {
        return -2;
    }
    const bool has_update = (update_bf16 != nullptr);
    const bool has_extra = (extra_update_bf16 != nullptr);
    const bool has_read2 = (read2 != 0 && read_logit2_f32 != nullptr && weight2_bf16 != nullptr);
    if (!has_update && has_extra) {
        return -2;
    }
    if (has_update && (write_logit_f32 == nullptr || retention_logit_f32 == nullptr || new_streams_f32 == nullptr)) {
        return -2;
    }
    if (store_normed1 != 0 && (read_logit1_f32 == nullptr || weight1_bf16 == nullptr || norm_out1_bf16 == nullptr)) {
        return -2;
    }
    if (has_read2 && store_normed2 != 0 && norm_out2_bf16 == nullptr) {
        return -2;
    }
    const size_t max_apw = ensure_frwr_device_setup();

    cudaLaunchAttribute attr_pdl = {};
    attr_pdl.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr_pdl.val.programmaticStreamSerializationAllowed = 1;

    cudaLaunchAttribute launch_attrs[2] = {};
    unsigned int num_attrs = 0u;
    if (enable_pdl != 0) {
        launch_attrs[num_attrs] = attr_pdl;
        ++num_attrs;
    }
    void* pin_base = (new_streams_f32 != nullptr) ? new_streams_f32 : const_cast<void*>(streams_f32);
    if (pin_streams_bytes > 0 && pin_base != nullptr && max_apw > 0) {
        const size_t win_bytes = std::min<size_t>(
            static_cast<size_t>(pin_streams_bytes),
            max_apw
        );
        if (win_bytes > 0) {
            cudaLaunchAttribute& attr_apw = launch_attrs[num_attrs];
            attr_apw.id = cudaLaunchAttributeAccessPolicyWindow;
            attr_apw.val.accessPolicyWindow.base_ptr = pin_base;
            attr_apw.val.accessPolicyWindow.num_bytes = win_bytes;
            attr_apw.val.accessPolicyWindow.hitRatio = 1.0f;
            attr_apw.val.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
            attr_apw.val.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
            ++num_attrs;
        }
    }

    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(static_cast<unsigned int>(M), 1u, 1u);
    cfg.blockDim = dim3(704u, 1u, 1u);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = static_cast<cudaStream_t>(stream);
    cfg.attrs = (num_attrs > 0u) ? launch_attrs : nullptr;
    cfg.numAttrs = num_attrs;

    auto launch_fn = [&](auto kfn) {
        return cudaLaunchKernelEx(
            &cfg,
            kfn,
            static_cast<const float*>(streams_f32),
            static_cast<const uint8_t*>(update_bf16),
            static_cast<const uint8_t*>(extra_update_bf16),
            static_cast<const float*>(write_logit_f32),
            static_cast<const float*>(retention_logit_f32),
            max_forget,
            static_cast<const float*>(read_logit1_f32),
            static_cast<const uint8_t*>(weight1_bf16),
            eps1,
            store_normed1,
            static_cast<const float*>(read_logit2_f32),
            static_cast<const uint8_t*>(weight2_bf16),
            eps2,
            store_normed2,
            static_cast<float*>(new_streams_f32),
            static_cast<uint8_t*>(norm_out1_bf16),
            static_cast<uint8_t*>(norm_out2_bf16)
        );
    };

    cudaError_t err = cudaSuccess;
    if (!has_update) {
        if (!has_read2) {
            err = launch_fn(frwr_local_wideresidual_h5632_kernel<false, false, false>);
        } else {
            err = launch_fn(frwr_local_wideresidual_h5632_kernel<false, false, true>);
        }
    } else if (!has_extra && !has_read2) {
        err = launch_fn(frwr_local_wideresidual_h5632_kernel<true, false, false>);
    } else if (has_extra && !has_read2) {
        err = launch_fn(frwr_local_wideresidual_h5632_kernel<true, true, false>);
    } else if (!has_extra && has_read2) {
        err = launch_fn(frwr_local_wideresidual_h5632_kernel<true, false, true>);
    } else {
        err = launch_fn(frwr_local_wideresidual_h5632_kernel<true, true, true>);
    }
    return static_cast<int>(err);
}

extern "C" int trunk_roce_seed_wideresidual_h5632_consumer_launch(
    void* counters_ptr,
    uint64_t region_base,
    int64_t recv_off,
    int64_t flag_off,
    int64_t send_off,
    int64_t ctrl_off,
    int64_t slot_bytes,
    int tail_idx,
    int rung_idx,
    int arrival_idx,
    int poller_idx,
    int rank,
    int world,
    int single_lane_max_bytes,
    int ring4,
    int lanes,
    int neighbor_lanes,
    int slots,
    int flag_stride,
    const void* read_logit1_f32,
    const void* weight1_bf16,
    float eps1,
    int store_normed1,
    const void* read_logit2_f32,
    const void* weight2_bf16,
    float eps2,
    int read2,
    int store_normed2,
    void* streams_out_f32,
    void* norm_out1_bf16,
    void* norm_out2_bf16,
    int M,
    int enable_pdl,
    void* stream,
    int64_t pin_streams_bytes
) {
    constexpr int kHidden = 5632;
    if (
        counters_ptr == nullptr
        || read_logit1_f32 == nullptr
        || weight1_bf16 == nullptr
        || streams_out_f32 == nullptr
        || (store_normed1 != 0 && norm_out1_bf16 == nullptr)
        || M <= 0
        || world <= 1
        || world > 8
        || rank < 0
        || rank >= world
    ) {
        return -2;
    }
    const bool has_read2 = (read2 != 0 && read_logit2_f32 != nullptr && weight2_bf16 != nullptr);
    if (has_read2 && store_normed2 != 0 && norm_out2_bf16 == nullptr) {
        return -2;
    }
    const int64_t nbytes64 = static_cast<int64_t>(M) * kHidden * 2ll;
    if (slot_bytes <= 0 || nbytes64 > slot_bytes || nbytes64 > 0x7FFFFFFFll) {
        return -2;
    }
    const size_t max_apw = ensure_frwr_device_setup();

    cudaLaunchAttribute attr_pdl = {};
    attr_pdl.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr_pdl.val.programmaticStreamSerializationAllowed = 1;

    cudaLaunchAttribute cons_attrs[2] = {};
    unsigned int num_cons_attrs = 0u;
    if (enable_pdl != 0) {
        cons_attrs[num_cons_attrs] = attr_pdl;
        ++num_cons_attrs;
    }
    if (pin_streams_bytes > 0 && max_apw > 0) {
        const size_t win_bytes = std::min<size_t>(
            static_cast<size_t>(pin_streams_bytes),
            max_apw
        );
        if (win_bytes > 0) {
            cudaLaunchAttribute& attr_apw = cons_attrs[num_cons_attrs];
            attr_apw.id = cudaLaunchAttributeAccessPolicyWindow;
            attr_apw.val.accessPolicyWindow.base_ptr = streams_out_f32;
            attr_apw.val.accessPolicyWindow.num_bytes = win_bytes;
            attr_apw.val.accessPolicyWindow.hitRatio = 1.0f;
            attr_apw.val.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
            attr_apw.val.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
            ++num_cons_attrs;
        }
    }

    cudaLaunchConfig_t cfg_cons = {};
    cfg_cons.gridDim = dim3(static_cast<unsigned int>(M), 1u, 1u);
    cfg_cons.blockDim = dim3(704u, 1u, 1u);
    cfg_cons.dynamicSmemBytes = 0;
    cfg_cons.stream = static_cast<cudaStream_t>(stream);
    cfg_cons.attrs = (num_cons_attrs > 0u) ? cons_attrs : nullptr;
    cfg_cons.numAttrs = num_cons_attrs;

    const uint32_t nbytes = static_cast<uint32_t>(nbytes64);
    auto launch_fn = [&](auto kfn) {
        return cudaLaunchKernelEx(
            &cfg_cons,
            kfn,
            static_cast<int32_t*>(counters_ptr),
            region_base,
            recv_off,
            flag_off,
            send_off,
            ctrl_off,
            slot_bytes,
            tail_idx,
            rung_idx,
            arrival_idx,
            poller_idx,
            rank,
            world,
            single_lane_max_bytes,
            ring4,
            lanes,
            neighbor_lanes,
            slots,
            flag_stride,
            nbytes,
            static_cast<const float*>(read_logit1_f32),
            static_cast<const uint8_t*>(weight1_bf16),
            eps1,
            store_normed1,
            static_cast<const float*>(read_logit2_f32),
            static_cast<const uint8_t*>(weight2_bf16),
            eps2,
            store_normed2,
            static_cast<float*>(streams_out_f32),
            static_cast<uint8_t*>(norm_out1_bf16),
            static_cast<uint8_t*>(norm_out2_bf16)
        );
    };

    cudaError_t err = has_read2
        ? launch_fn(trunk_roce_seed_wideresidual_h5632_consumer_kernel<true>)
        : launch_fn(trunk_roce_seed_wideresidual_h5632_consumer_kernel<false>);
    return static_cast<int>(err);
}

extern "C" int trunk_roce_seed_wideresidual_h5632_launch(
    void* counters_ptr,
    uint64_t region_base,
    int64_t recv_off,
    int64_t flag_off,
    int64_t send_off,
    int64_t ctrl_off,
    int64_t slot_bytes,
    int stage_idx,
    int tail_idx,
    int rung_idx,
    int arrival_idx,
    int poller_idx,
    int rank,
    int world,
    int single_lane_max_bytes,
    int ring4,
    int lanes,
    int neighbor_lanes,
    int slots,
    int flag_stride,
    const void* input_ids,
    int ids_is_i64,
    const void* embed_weight_bf16,
    int64_t embed_num_rows,
    int64_t org_vocab_start,
    int64_t org_vocab_end,
    int64_t num_org_vocab_padding,
    int64_t added_vocab_start,
    int64_t added_vocab_end,
    const void* read_logit1_f32,
    const void* weight1_bf16,
    float eps1,
    int store_normed1,
    const void* read_logit2_f32,
    const void* weight2_bf16,
    float eps2,
    int read2,
    int store_normed2,
    void* streams_out_f32,
    void* norm_out1_bf16,
    void* norm_out2_bf16,
    int M,
    int enable_pdl,
    void* stream,
    int64_t pin_streams_bytes
) {
    constexpr int kHidden = 5632;
    const int rc_prod = mtp_vocab_embed_doorbell_producer_launch(
        counters_ptr,
        region_base,
        send_off,
        ctrl_off,
        slot_bytes,
        stage_idx,
        rung_idx,
        single_lane_max_bytes,
        input_ids,
        ids_is_i64,
        nullptr,
        0,
        0,
        embed_weight_bf16,
        embed_num_rows,
        org_vocab_start,
        org_vocab_end,
        num_org_vocab_padding,
        added_vocab_start,
        added_vocab_end,
        M,
        kHidden,
        enable_pdl,
        stream
    );
    if (rc_prod != 0) {
        return rc_prod;
    }
    return trunk_roce_seed_wideresidual_h5632_consumer_launch(
        counters_ptr,
        region_base,
        recv_off,
        flag_off,
        send_off,
        ctrl_off,
        slot_bytes,
        tail_idx,
        rung_idx,
        arrival_idx,
        poller_idx,
        rank,
        world,
        single_lane_max_bytes,
        ring4,
        lanes,
        neighbor_lanes,
        slots,
        flag_stride,
        read_logit1_f32,
        weight1_bf16,
        eps1,
        store_normed1,
        read_logit2_f32,
        weight2_bf16,
        eps2,
        read2,
        store_normed2,
        streams_out_f32,
        norm_out1_bf16,
        norm_out2_bf16,
        M,
        enable_pdl,
        stream,
        pin_streams_bytes
    );
}

#else  // !__CUDACC__: Exact Bit-Accurate C++17 Multi-CTA & Multi-Rank Proxy Host Simulator (`ABI v5`)

#include <chrono>
#include <thread>

namespace {

static std::atomic<size_t> g_host_persisting_l2_bytes{0};
static std::atomic<int64_t> g_host_reset_count{0};
static std::atomic<uintptr_t> g_host_last_pin_base_ptr{0};
static std::atomic<int64_t> g_host_last_pin_bytes{0};
static std::atomic<int64_t> g_host_cons_pin_count{0};
static std::atomic<int64_t> g_host_copy_pin_count{0};

constexpr size_t kHostMaxPersistingL2Bytes = 24ull * 1024ull * 1024ull;  // GB10 24 MiB L2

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

inline uint16_t host_f32_to_bf16_rn(float f) {
    uint32_t bits = host_f32_to_u32(f);
    if ((bits & 0x7FFFFFFFu) <= 0x7F800000u) {
        uint32_t lsb = (bits >> 16) & 1u;
        bits += 0x7FFFu + lsb;
        return static_cast<uint16_t>(bits >> 16);
    }
    return static_cast<uint16_t>((bits >> 16) | 0x0040u);
}

inline float host_bf16_to_f32(uint16_t b) {
    return host_u32_to_f32(static_cast<uint32_t>(b) << 16);
}

inline void host_unpack_bf16x2(uint32_t w, float& lo, float& hi) {
    lo = host_bf16_to_f32(static_cast<uint16_t>(w & 0xFFFFu));
    hi = host_bf16_to_f32(static_cast<uint16_t>((w >> 16) & 0xFFFFu));
}

inline uint32_t host_pack_f32x2_to_bf16x2(float lo, float hi) {
    const uint32_t l = static_cast<uint32_t>(host_f32_to_bf16_rn(lo));
    const uint32_t h = static_cast<uint32_t>(host_f32_to_bf16_rn(hi));
    return l | (h << 16);
}

inline float host_round_f32_to_bf16_f32(float x) {
    uint32_t bits = host_f32_to_u32(x);
    if ((bits & 0x7FFFFFFFu) <= 0x7F800000u) {
        uint32_t lsb = (bits >> 16) & 1u;
        bits += 0x7FFFu + lsb;
    }
    return host_u32_to_f32(bits & 0xFFFF0000u);
}

inline float host_sigmoid_exact_f32(float z) {
    return static_cast<float>(1.0 / (1.0 + std::exp(-static_cast<double>(z))));
}

inline uint32_t host_atomic_inc_mod_u32(uint32_t* addr, uint32_t limit) {
    uint32_t prior = *addr;
    *addr = (prior >= limit) ? 0u : (prior + 1u);
    return prior;
}

inline void host_stage_doorbell_sim(
    const uint8_t* update_bytes,
    uint32_t* u_counters,
    uint8_t* region,
    int64_t send_off,
    int64_t ctrl_off,
    int64_t slot_bytes,
    int stage_idx,
    int rung_idx,
    int single_lane_max_bytes,
    int size_packs,
    uint32_t nbytes
) {
    constexpr int stage_threads = 256;
    int stage_grid = (size_packs + stage_threads - 1) / stage_threads;
    if (stage_grid > 48) stage_grid = 48;
    if (stage_grid < 1) stage_grid = 1;

    const uint32_t seq = u_counters[0] + 1u;
    const int64_t slot = static_cast<int64_t>(seq & 1u);
    uint8_t* send_base = region + send_off + slot * slot_bytes;
    uint8_t* ctrl = region + ctrl_off;

    for (int cta = 0; cta < stage_grid; ++cta) {
        for (int tid = 0; tid < stage_threads; ++tid) {
            const int idx0 = cta * stage_threads + tid;
            const int stride = stage_grid * stage_threads;
            for (int pack = idx0; pack < size_packs; pack += stride) {
                const int64_t byte_off = static_cast<int64_t>(pack) * 16ll;
                std::memcpy(send_base + byte_off, update_bytes + byte_off, 16);
            }
        }
        bool ring_now = true;
        if (stage_grid > 1) {
            uint32_t prior = host_atomic_inc_mod_u32(
                &u_counters[stage_idx],
                static_cast<uint32_t>(stage_grid - 1)
            );
            ring_now = (prior == static_cast<uint32_t>(stage_grid - 1));
        }
        if (ring_now) {
            uint32_t raw = nbytes;
            if (
                single_lane_max_bytes > 0
                && (raw & ~(kRoceModeExchange | kRoceModeSingleLane)) <= static_cast<uint32_t>(single_lane_max_bytes)
            ) {
                raw |= kRoceModeSingleLane;
            }
            __atomic_store_n(reinterpret_cast<uint32_t*>(ctrl + 4), raw, __ATOMIC_RELAXED);
            __atomic_store_n(reinterpret_cast<uint32_t*>(ctrl + 16 + slot * 4), raw, __ATOMIC_RELAXED);
            __atomic_store_n(reinterpret_cast<uint32_t*>(ctrl), seq, __ATOMIC_RELEASE);
            u_counters[rung_idx] = seq;
        }
    }
}

inline void host_ring_doorbell_word_sim(
    uint8_t* ctrl,
    uint32_t raw_in,
    uint32_t seq,
    int single_lane_max_bytes,
    uint32_t* rung_word
) {
    uint32_t raw = raw_in;
    if (
        single_lane_max_bytes > 0
        && (raw & ~(kRoceModeExchange | kRoceModeSingleLane)) <= static_cast<uint32_t>(single_lane_max_bytes)
    ) {
        raw |= kRoceModeSingleLane;
    }
    const int64_t slot = static_cast<int64_t>(seq & 1u);
    __atomic_store_n(reinterpret_cast<uint32_t*>(ctrl + 4), raw, __ATOMIC_RELAXED);
    __atomic_store_n(reinterpret_cast<uint32_t*>(ctrl + 16 + slot * 4), raw, __ATOMIC_RELAXED);
    __atomic_store_n(reinterpret_cast<uint32_t*>(ctrl), seq, __ATOMIC_RELEASE);
    if (rung_word != nullptr) {
        *rung_word = seq;
    }
}

inline int host_wait_flags_with_ctrl_sim(
    const uint32_t* u_counters,
    uint8_t* region,
    int64_t flag_off,
    int64_t ctrl_off,
    uint32_t seq,
    uint32_t nbytes,
    int rung_idx,
    int world,
    int rank,
    int lanes,
    int neighbor_lanes,
    int ring4,
    int single_lane_max_bytes,
    int slots,
    int flag_stride
) {
    if (u_counters[rung_idx] != seq) {
        return -10;
    }
    const uint8_t* flags = region + flag_off;
    uint8_t* ctrl = region + ctrl_off;
    const int64_t slot = static_cast<int64_t>(seq & 1u);
    for (int tidx = 0; tidx < world * lanes; ++tidx) {
        const int peer = tidx / lanes;
        const int hca = tidx - peer * lanes;
        bool active = (peer != rank);
        if (neighbor_lanes != lanes) {
            active = active && ((peer == (rank + 2) % world) || (hca < neighbor_lanes));
        }
        if (single_lane_max_bytes > 0 && nbytes <= static_cast<uint32_t>(single_lane_max_bytes)) {
            if (ring4 != 0) {
                active = active && (hca < ((peer == (rank + 2) % world) ? 2 : 1));
            } else {
                active = active && (hca == 0);
            }
        }
        if (!active) {
            continue;
        }
        const uint32_t* flag_ptr = reinterpret_cast<const uint32_t*>(
            flags + (((static_cast<int64_t>(peer) * slots + slot) * lanes + hca) * flag_stride)
        );
        if (__atomic_load_n(flag_ptr, __ATOMIC_ACQUIRE) == seq) {
            continue;
        }
        const uint32_t timeout_us = __atomic_load_n(
            reinterpret_cast<const uint32_t*>(ctrl + kRoceCtrlTimeoutUs),
            __ATOMIC_RELAXED
        );
        if (timeout_us == 0u) {
            return -11;
        }
        const auto t_start = std::chrono::steady_clock::now();
        for (uint32_t polls = 1u;; ++polls) {
            if (__atomic_load_n(flag_ptr, __ATOMIC_ACQUIRE) == seq) {
                break;
            }
            if ((polls & 63u) == 0u) {
                if (__atomic_load_n(reinterpret_cast<const uint32_t*>(ctrl + 8), __ATOMIC_ACQUIRE) != 0u) {
                    return -11;
                }
                const auto elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - t_start
                ).count();
                if (elapsed_us >= static_cast<int64_t>(timeout_us)) {
                    const uint32_t waited = elapsed_us <= 0 ? 1u : static_cast<uint32_t>(elapsed_us);
                    __atomic_store_n(reinterpret_cast<uint32_t*>(ctrl + 12), static_cast<uint32_t>(peer), __ATOMIC_RELAXED);
                    __atomic_store_n(reinterpret_cast<uint32_t*>(ctrl + 24), static_cast<uint32_t>(hca), __ATOMIC_RELAXED);
                    __atomic_store_n(reinterpret_cast<uint32_t*>(ctrl + kRoceCtrlWaitedUs), waited, __ATOMIC_RELAXED);
                    __atomic_store_n(reinterpret_cast<uint32_t*>(ctrl + 8), seq, __ATOMIC_RELEASE);
                    return -11;
                }
                std::this_thread::yield();
            }
        }
    }
    return 0;
}

inline int host_verify_wait_flags_sim(
    const uint32_t* u_counters,
    const uint8_t* region,
    int64_t flag_off,
    uint32_t seq,
    uint32_t nbytes,
    int rung_idx,
    int world,
    int rank,
    int lanes,
    int neighbor_lanes,
    int ring4,
    int single_lane_max_bytes,
    int slots,
    int flag_stride
) {
    const uint8_t* flags = region + flag_off;
    if (u_counters[rung_idx] != seq) {
        return -10;
    }
    const int64_t slot = static_cast<int64_t>(seq & 1u);
    for (int tidx = 0; tidx < world * lanes; ++tidx) {
        const int peer = tidx / lanes;
        const int hca = tidx - peer * lanes;
        bool active = (peer != rank);
        if (neighbor_lanes != lanes) {
            active = active && ((peer == (rank + 2) % world) || (hca < neighbor_lanes));
        }
        if (single_lane_max_bytes > 0 && nbytes <= static_cast<uint32_t>(single_lane_max_bytes)) {
            if (ring4 != 0) {
                active = active && (hca < ((peer == (rank + 2) % world) ? 2 : 1));
            } else {
                active = active && (hca == 0);
            }
        }
        if (active) {
            const uint32_t* flag = reinterpret_cast<const uint32_t*>(
                flags + (((static_cast<int64_t>(peer) * slots + slot) * lanes + hca) * flag_stride)
            );
            if (__atomic_load_n(flag, __ATOMIC_ACQUIRE) != seq) {
                return -11;
            }
        }
    }
    return 0;
}

inline roce_pack host_reduce_rs_pack_bf16_packed(
    roce_pack self_pack,
    const uint8_t* recv_slot_base,
    int64_t peer_stride,
    int rank,
    int world,
    int64_t byte_off
) {
    float acc[8] = {};
    for (int src = 0; src < world; ++src) {
        roce_pack p{};
        if (src == rank) {
            p = self_pack;
        } else {
            std::memcpy(
                &p,
                recv_slot_base + static_cast<int64_t>(src) * peer_stride + byte_off,
                sizeof(roce_pack)
            );
        }
        for (int w = 0; w < 4; ++w) {
            float lo = 0.0f, hi = 0.0f;
            host_unpack_bf16x2(p.w[w], lo, hi);
            if (src == 0) {
                acc[2 * w] = lo;
                acc[2 * w + 1] = hi;
            } else {
                acc[2 * w] = acc[2 * w] + lo;
                acc[2 * w + 1] = acc[2 * w + 1] + hi;
            }
        }
    }
    roce_pack out_p{};
    for (int w = 0; w < 4; ++w) {
        out_p.w[w] = host_pack_f32x2_to_bf16x2(acc[2 * w], acc[2 * w + 1]);
    }
    return out_p;
}

inline roce_pack host_reduce_pack_bf16_packed(
    const uint8_t* send_slot_ptr,
    const uint8_t* recv_slot_base,
    int64_t peer_stride,
    int rank,
    int world,
    int64_t byte_off
) {
    float acc[8] = {};
    for (int src = 0; src < world; ++src) {
        roce_pack p{};
        const uint8_t* ptr = (src == rank)
            ? (send_slot_ptr + byte_off)
            : (recv_slot_base + static_cast<int64_t>(src) * peer_stride + byte_off);
        std::memcpy(&p, ptr, sizeof(roce_pack));
        for (int w = 0; w < 4; ++w) {
            float lo = 0.0f, hi = 0.0f;
            host_unpack_bf16x2(p.w[w], lo, hi);
            if (src == 0) {
                acc[2 * w] = lo;
                acc[2 * w + 1] = hi;
            } else {
                acc[2 * w] = acc[2 * w] + lo;
                acc[2 * w + 1] = acc[2 * w + 1] + hi;
            }
        }
    }
    roce_pack out_p{};
    for (int w = 0; w < 4; ++w) {
        out_p.w[w] = host_pack_f32x2_to_bf16x2(acc[2 * w], acc[2 * w + 1]);
    }
    return out_p;
}

inline float host_butterfly_rmsnorm_h5632_sum_sq(const float* rx_5632) {
    float tsum[22][32] = {};
    for (int w = 0; w < 22; ++w) {
        for (int l = 0; l < 32; ++l) {
            const int base = (w * 32 + l) * 8;
            float acc = 0.0f;
            for (int i = 0; i < 8; ++i) {
                acc = acc + (rx_5632[base + i] * rx_5632[base + i]);
            }
            tsum[w][l] = acc;
        }
        for (int off = 16; off > 0; off >>= 1) {
            for (int l = 0; l < off; ++l) {
                tsum[w][l] = tsum[w][l] + tsum[w][l + off];
            }
        }
    }
    float wsum[32] = {};
    for (int w = 0; w < 22; ++w) {
        wsum[w] = tsum[w][0];
    }
    for (int off = 16; off > 0; off >>= 1) {
        for (int l = 0; l < off; ++l) {
            wsum[l] = wsum[l] + wsum[l + off];
        }
    }
    return wsum[0];
}

inline int64_t host_read_idx_elem(const void* ptr, int is_i64, int idx) {
    if (is_i64 != 0) {
        return static_cast<const int64_t*>(ptr)[idx];
    }
    return static_cast<int64_t>(static_cast<const int32_t*>(ptr)[idx]);
}

inline int64_t host_resolve_vocab_parallel_local_row(
    int64_t tok_id,
    int64_t embed_num_rows,
    int64_t org_vocab_start,
    int64_t org_vocab_end,
    int64_t num_org_vocab_padding,
    int64_t added_vocab_start,
    int64_t added_vocab_end
) {
    int64_t local_row = -1ll;
    if (tok_id >= org_vocab_start && tok_id < org_vocab_end) {
        local_row = tok_id - org_vocab_start;
    } else if (tok_id >= added_vocab_start && tok_id < added_vocab_end) {
        const int64_t org_shard_rows = (org_vocab_end - org_vocab_start) + num_org_vocab_padding;
        local_row = (tok_id - added_vocab_start) + org_shard_rows;
    }
    if (local_row < 0ll || local_row >= embed_num_rows) {
        return -1ll;
    }
    return local_row;
}

}  // namespace

extern "C" int frwr_abi_version() {
    return 5;
}

extern "C" size_t frwr_host_last_persisting_l2_bytes() {
    return g_host_persisting_l2_bytes.load(std::memory_order_relaxed);
}

extern "C" int64_t frwr_host_reset_count() {
    return g_host_reset_count.load(std::memory_order_relaxed);
}

extern "C" uintptr_t frwr_host_last_pin_base_ptr() {
    return g_host_last_pin_base_ptr.load(std::memory_order_relaxed);
}

extern "C" int64_t frwr_host_last_pin_bytes() {
    return g_host_last_pin_bytes.load(std::memory_order_relaxed);
}

extern "C" int64_t frwr_host_cons_pin_count() {
    return g_host_cons_pin_count.load(std::memory_order_relaxed);
}

extern "C" int64_t frwr_host_copy_pin_count() {
    return g_host_copy_pin_count.load(std::memory_order_relaxed);
}

extern "C" int frwr_configure_persisting_l2(size_t target_bytes) {
    const size_t clamped = std::min<size_t>(kHostMaxPersistingL2Bytes, target_bytes);
    g_host_persisting_l2_bytes.store(clamped, std::memory_order_relaxed);
    return 0;
}

extern "C" int frwr_reset_stream_access_policy(void* stream) {
    (void)stream;
    g_host_last_pin_base_ptr.store(0, std::memory_order_relaxed);
    g_host_last_pin_bytes.store(0, std::memory_order_relaxed);
    g_host_reset_count.fetch_add(1, std::memory_order_relaxed);
    return 0;
}

extern "C" int frwr_copy_and_pin_streams_f32_launch(
    const void* src_f32,
    void* dst_f32,
    int64_t num_floats,
    int64_t pin_streams_bytes,
    void* stream
) {
    (void)stream;
    if (src_f32 == nullptr || dst_f32 == nullptr || num_floats <= 0) {
        return -2;
    }
    if (src_f32 != dst_f32) {
        std::memmove(dst_f32, src_f32, static_cast<size_t>(num_floats) * sizeof(float));
    }
    if (pin_streams_bytes > 0) {
        const int64_t clamped = static_cast<int64_t>(
            std::min<size_t>(static_cast<size_t>(pin_streams_bytes), kHostMaxPersistingL2Bytes)
        );
        g_host_last_pin_base_ptr.store(reinterpret_cast<uintptr_t>(dst_f32), std::memory_order_relaxed);
        g_host_last_pin_bytes.store(clamped, std::memory_order_relaxed);
        g_host_copy_pin_count.fetch_add(1, std::memory_order_relaxed);
    }
    return 0;
}

extern "C" int sparknet_direct_stage_doorbell_launch(
    void* counters_ptr,
    uint64_t region_base,
    int64_t send_off,
    int64_t ctrl_off,
    int64_t slot_bytes,
    int stage_idx,
    int rung_idx,
    int single_lane_max_bytes,
    const void* src_bf16,
    int64_t num_bf16_elems,
    int enable_pdl,
    void* stream
) {
    (void)enable_pdl;
    (void)stream;
    if (
        counters_ptr == nullptr
        || src_bf16 == nullptr
        || num_bf16_elems <= 0
        || (num_bf16_elems & 7ll) != 0ll
        || slot_bytes <= 0
    ) {
        return -2;
    }
    const int64_t size_packs64 = num_bf16_elems >> 3;
    const int64_t nbytes64 = size_packs64 * 16ll;
    if (nbytes64 > slot_bytes || size_packs64 > 0x7FFFFFFFll) {
        return -2;
    }
    host_stage_doorbell_sim(
        static_cast<const uint8_t*>(src_bf16),
        static_cast<uint32_t*>(counters_ptr),
        reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(region_base)),
        send_off,
        ctrl_off,
        slot_bytes,
        stage_idx,
        rung_idx,
        single_lane_max_bytes,
        static_cast<int>(size_packs64),
        static_cast<uint32_t>(nbytes64)
    );
    return 0;
}

extern "C" int sparknet_direct_wait_reduce_bf16_launch(
    void* counters_ptr,
    uint64_t region_base,
    int64_t recv_off,
    int64_t flag_off,
    int64_t send_off,
    int64_t ctrl_off,
    int64_t slot_bytes,
    int tail_idx,
    int rung_idx,
    int arrival_idx,
    int poller_idx,
    int rank,
    int world,
    int single_lane_max_bytes,
    int ring4,
    int lanes,
    int neighbor_lanes,
    int slots,
    int flag_stride,
    void* dst_bf16,
    int64_t num_bf16_elems,
    int enable_pdl,
    void* stream
) {
    (void)ctrl_off;
    (void)enable_pdl;
    (void)stream;
    if (
        counters_ptr == nullptr
        || dst_bf16 == nullptr
        || num_bf16_elems <= 0
        || (num_bf16_elems & 7ll) != 0ll
        || slot_bytes <= 0
        || world <= 1
        || world > 8
    ) {
        return -2;
    }
    const int64_t size_packs64 = num_bf16_elems >> 3;
    const int64_t nbytes64 = size_packs64 * 16ll;
    if (nbytes64 > slot_bytes || size_packs64 > 0x7FFFFFFFll) {
        return -2;
    }
    const int size_packs = static_cast<int>(size_packs64);
    const uint32_t nbytes = static_cast<uint32_t>(nbytes64);
    int cons_grid = (size_packs + 255) / 256;
    if (cons_grid > 48) cons_grid = 48;
    if (cons_grid < 1) cons_grid = 1;

    uint32_t* u_counters = static_cast<uint32_t*>(counters_ptr);
    uint8_t* region = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(region_base));
    const uint32_t seq = u_counters[0] + 1u;
    const int64_t slot = static_cast<int64_t>(seq & 1u);

    const int rc = host_verify_wait_flags_sim(
        u_counters,
        region,
        flag_off,
        seq,
        nbytes,
        rung_idx,
        world,
        rank,
        lanes,
        neighbor_lanes,
        ring4,
        single_lane_max_bytes,
        slots,
        flag_stride
    );
    if (rc != 0) {
        return rc;
    }

    const uint8_t* send_slot_ptr = region + send_off + slot * slot_bytes;
    const uint8_t* recv_slot_base = region + recv_off + slot * slot_bytes;
    const int64_t peer_stride = static_cast<int64_t>(slots) * slot_bytes;
    uint8_t* dst_bytes = static_cast<uint8_t*>(dst_bf16);

    for (int cta = 0; cta < cons_grid; ++cta) {
        if (cons_grid > 1) {
            uint32_t prior = host_atomic_inc_mod_u32(
                &u_counters[poller_idx],
                static_cast<uint32_t>(cons_grid - 1)
            );
            if (prior == 0u) {
                u_counters[arrival_idx] = seq;
            }
        }
        for (int tid = 0; tid < 256; ++tid) {
            const int idx0 = cta * 256 + tid;
            const int stride = cons_grid * 256;
            for (int pack = idx0; pack < size_packs; pack += stride) {
                const int64_t byte_off = static_cast<int64_t>(pack) * 16ll;
                const roce_pack out_p = host_reduce_pack_bf16_packed(
                    send_slot_ptr,
                    recv_slot_base,
                    peer_stride,
                    rank,
                    world,
                    byte_off
                );
                std::memcpy(dst_bytes + byte_off, &out_p, sizeof(roce_pack));
            }
        }
        if (cons_grid <= 1) {
            u_counters[0] = seq;
        } else {
            uint32_t prior = host_atomic_inc_mod_u32(
                &u_counters[tail_idx],
                static_cast<uint32_t>(cons_grid - 1)
            );
            if (prior == static_cast<uint32_t>(cons_grid - 1)) {
                u_counters[0] = seq;
            }
        }
    }
    return 0;
}

extern "C" int fused_roce_wideresidual_v2_launch(
    void* counters_ptr,
    uint64_t region_base,
    int64_t recv_off,
    int64_t flag_off,
    int64_t send_off,
    int64_t ctrl_off,
    int64_t slot_bytes,
    int stage_idx,
    int tail_idx,
    int rung_idx,
    int arrival_idx,
    int poller_idx,
    int rank,
    int world,
    int single_lane_max_bytes,
    int ring4,
    int lanes,
    int neighbor_lanes,
    int slots,
    int flag_stride,
    const void* streams_f32,
    const void* update_bf16,
    const void* extra_update_bf16,
    const void* write_logit_f32,
    const void* retention_logit_f32,
    float max_forget,
    const void* read_logit1_f32,
    const void* weight1_bf16,
    float eps1,
    int store_normed1,
    const void* read_logit2_f32,
    const void* weight2_bf16,
    float eps2,
    int read2,
    int store_normed2,
    void* new_streams_f32,
    void* norm_out1_bf16,
    void* norm_out2_bf16,
    int M,
    int H,
    int enable_pdl,
    void* stream,
    int64_t pin_streams_bytes
) {
    (void)enable_pdl;
    (void)stream;
    if (M <= 0 || H <= 0 || (H & 7) != 0 || H > 8192 || world <= 1 || world > 8) {
        return -2;
    }
    const int size_packs = (M * H) >> 3;
    const uint32_t nbytes = static_cast<uint32_t>(size_packs) * 16u;
    if (static_cast<int64_t>(nbytes) > slot_bytes) {
        return -2;
    }

    uint32_t* u_counters = static_cast<uint32_t*>(counters_ptr);
    uint8_t* region = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(region_base));

    host_stage_doorbell_sim(
        static_cast<const uint8_t*>(update_bf16),
        u_counters,
        region,
        send_off,
        ctrl_off,
        slot_bytes,
        stage_idx,
        rung_idx,
        single_lane_max_bytes,
        size_packs,
        nbytes
    );

    const uint32_t seq = u_counters[0] + 1u;
    const int64_t slot = static_cast<int64_t>(seq & 1u);
    const int rc = host_verify_wait_flags_sim(
        u_counters,
        region,
        flag_off,
        seq,
        nbytes,
        rung_idx,
        world,
        rank,
        lanes,
        neighbor_lanes,
        ring4,
        single_lane_max_bytes,
        slots,
        flag_stride
    );
    if (rc != 0) {
        return rc;
    }

    if (pin_streams_bytes > 0 && new_streams_f32 != nullptr) {
        const int64_t clamped = static_cast<int64_t>(
            std::min<size_t>(static_cast<size_t>(pin_streams_bytes), kHostMaxPersistingL2Bytes)
        );
        g_host_last_pin_base_ptr.store(
            reinterpret_cast<uintptr_t>(new_streams_f32),
            std::memory_order_relaxed
        );
        g_host_last_pin_bytes.store(clamped, std::memory_order_relaxed);
        g_host_cons_pin_count.fetch_add(1, std::memory_order_relaxed);
    }

    const float* s_in = static_cast<const float*>(streams_f32);
    float* s_out = static_cast<float*>(new_streams_f32);
    const uint8_t* ext_bytes = static_cast<const uint8_t*>(extra_update_bf16);
    const float* wl = static_cast<const float*>(write_logit_f32);
    const float* rl = static_cast<const float*>(retention_logit_f32);
    const float* rd1 = static_cast<const float*>(read_logit1_f32);
    const float* rd2 = static_cast<const float*>(read_logit2_f32);
    const uint8_t* g1_bytes = static_cast<const uint8_t*>(weight1_bf16);
    const uint8_t* g2_bytes = static_cast<const uint8_t*>(weight2_bf16);
    uint8_t* out1_bytes = static_cast<uint8_t*>(norm_out1_bf16);
    uint8_t* out2_bytes = static_cast<uint8_t*>(norm_out2_bf16);
    const bool has_read2 = (read2 != 0 && rd2 != nullptr && g2_bytes != nullptr);

    float coeff[12] = {};
    for (int s = 0; s < 3; ++s) {
        coeff[0 + s] = host_sigmoid_exact_f32(wl[s]) * 2.0f;
        coeff[3 + s] = std::fma(host_sigmoid_exact_f32(-rl[s]), -max_forget, 1.0f);
        coeff[6 + s] = host_sigmoid_exact_f32(rd1[s]);
        coeff[9 + s] = has_read2 ? host_sigmoid_exact_f32(rd2[s]) : 0.0f;
    }

    const uint8_t* send_slot_ptr = region + send_off + slot * slot_bytes;
    const uint8_t* recv_slot_base = region + recv_off + slot * slot_bytes;
    const int64_t peer_stride = static_cast<int64_t>(slots) * slot_bytes;
    const int num_packs_h = H >> 3;

    for (int token = 0; token < M; ++token) {
        if (M > 1) {
            uint32_t prior = host_atomic_inc_mod_u32(
                &u_counters[poller_idx],
                static_cast<uint32_t>(M - 1)
            );
            if (prior == 0u) {
                u_counters[arrival_idx] = seq;
            }
        }

        float row_x1[8192];
        float row_x2[8192];
        for (int p = 0; p < num_packs_h; ++p) {
            const int64_t col = static_cast<int64_t>(p) * 8ll;
            const int64_t row_pack_byte_off = (static_cast<int64_t>(token) * H + col) * 2ll;
            const roce_pack red_p = host_reduce_pack_bf16_packed(
                send_slot_ptr,
                recv_slot_base,
                peer_stride,
                rank,
                world,
                row_pack_byte_off
            );
            float upd[8];
            for (int w = 0; w < 4; ++w) {
                host_unpack_bf16x2(red_p.w[w], upd[2 * w], upd[2 * w + 1]);
            }
            if (ext_bytes != nullptr) {
                roce_pack ext_p{};
                std::memcpy(&ext_p, ext_bytes + row_pack_byte_off, sizeof(roce_pack));
                for (int w = 0; w < 4; ++w) {
                    float elo = 0.0f, ehi = 0.0f;
                    host_unpack_bf16x2(ext_p.w[w], elo, ehi);
                    upd[2 * w] = upd[2 * w] + elo;
                    upd[2 * w + 1] = upd[2 * w + 1] + ehi;
                }
            }

            const int64_t base0 = (static_cast<int64_t>(token) * 3ll + 0ll) * H + col;
            const int64_t base1 = (static_cast<int64_t>(token) * 3ll + 1ll) * H + col;
            const int64_t base2 = (static_cast<int64_t>(token) * 3ll + 2ll) * H + col;
            float s0_loc[8], s1_loc[8], s2_loc[8];
            std::memcpy(s0_loc, s_in + base0, 8 * sizeof(float));
            std::memcpy(s1_loc, s_in + base1, 8 * sizeof(float));
            std::memcpy(s2_loc, s_in + base2, 8 * sizeof(float));

            for (int i = 0; i < 8; ++i) {
                const float ns0 = std::fma(upd[i], coeff[0], s0_loc[i] * coeff[3]);
                const float ns1 = std::fma(upd[i], coeff[1], s1_loc[i] * coeff[4]);
                const float ns2 = std::fma(upd[i], coeff[2], s2_loc[i] * coeff[5]);
                s0_loc[i] = ns0;
                s1_loc[i] = ns1;
                s2_loc[i] = ns2;

                float m1 = std::fma(coeff[6], ns0, 0.0f);
                m1 = std::fma(coeff[7], ns1, m1);
                m1 = std::fma(coeff[8], ns2, m1);
                row_x1[col + i] = host_round_f32_to_bf16_f32(m1);

                if (has_read2) {
                    float m2 = std::fma(coeff[9], ns0, 0.0f);
                    m2 = std::fma(coeff[10], ns1, m2);
                    m2 = std::fma(coeff[11], ns2, m2);
                    row_x2[col + i] = host_round_f32_to_bf16_f32(m2);
                }
            }
            std::memcpy(s_out + base0, s0_loc, 8 * sizeof(float));
            std::memcpy(s_out + base1, s1_loc, 8 * sizeof(float));
            std::memcpy(s_out + base2, s2_loc, 8 * sizeof(float));
        }

        // Exact CTA butterfly warp reduction matching device 22-warp (`H=5632`) and 8-warp (`H!=5632`) trees:
        auto tree_reduce_x2 = [&](const float* rx) -> float {
            if (H == 5632) {
                float tsum[22][32] = {};
                for (int w = 0; w < 22; ++w) {
                    for (int l = 0; l < 32; ++l) {
                        const int base = (w * 32 + l) * 8;
                        float acc = 0.0f;
                        for (int i = 0; i < 8; ++i) {
                            acc = acc + (rx[base + i] * rx[base + i]);
                        }
                        tsum[w][l] = acc;
                    }
                    for (int off = 16; off > 0; off >>= 1) {
                        for (int l = 0; l < off; ++l) {
                            tsum[w][l] = tsum[w][l] + tsum[w][l + off];
                        }
                    }
                }
                float wsum[32] = {};
                for (int w = 0; w < 22; ++w) wsum[w] = tsum[w][0];
                for (int off = 16; off > 0; off >>= 1) {
                    for (int l = 0; l < off; ++l) {
                        wsum[l] = wsum[l] + wsum[l + off];
                    }
                }
                return wsum[0];
            }
            float tsum_flat[256] = {};
            for (int p = 0; p < num_packs_h; ++p) {
                const int tid = p & 255;
                const int base = p * 8;
                float ps = rx[base] * rx[base];
                for (int i = 1; i < 8; ++i) {
                    ps = ps + (rx[base + i] * rx[base + i]);
                }
                tsum_flat[tid] = tsum_flat[tid] + ps;
            }
            for (int w = 0; w < 8; ++w) {
                float* wl_arr = tsum_flat + w * 32;
                for (int off = 16; off > 0; off >>= 1) {
                    for (int l = 0; l < off; ++l) {
                        wl_arr[l] = wl_arr[l] + wl_arr[l + off];
                    }
                }
            }
            float wsum[8];
            for (int w = 0; w < 8; ++w) wsum[w] = tsum_flat[w * 32];
            for (int off = 4; off > 0; off >>= 1) {
                for (int l = 0; l < off; ++l) {
                    wsum[l] = wsum[l] + wsum[l + off];
                }
            }
            return wsum[0];
        };

        const float sum1 = tree_reduce_x2(row_x1);
        const float inv1 = 1.0f / std::sqrt((sum1 / static_cast<float>(H)) + eps1);
        const float inv2 = has_read2
            ? (1.0f / std::sqrt((tree_reduce_x2(row_x2) / static_cast<float>(H)) + eps2))
            : 0.0f;

        if (store_normed1 != 0 && out1_bytes != nullptr) {
            for (int p = 0; p < num_packs_h; ++p) {
                const int64_t col = static_cast<int64_t>(p) * 8ll;
                const int64_t row_pack_byte_off = (static_cast<int64_t>(token) * H + col) * 2ll;
                roce_pack g1_p{};
                std::memcpy(&g1_p, g1_bytes + col * 2ll, sizeof(roce_pack));
                roce_pack o1_p{};
                for (int w = 0; w < 4; ++w) {
                    float glo = 0.0f, ghi = 0.0f;
                    host_unpack_bf16x2(g1_p.w[w], glo, ghi);
                    const float y0 = (row_x1[col + 2 * w] * inv1) * glo;
                    const float y1 = (row_x1[col + 2 * w + 1] * inv1) * ghi;
                    o1_p.w[w] = host_pack_f32x2_to_bf16x2(y0, y1);
                }
                std::memcpy(out1_bytes + row_pack_byte_off, &o1_p, sizeof(roce_pack));
            }
        }
        if (has_read2 && store_normed2 != 0 && out2_bytes != nullptr) {
            for (int p = 0; p < num_packs_h; ++p) {
                const int64_t col = static_cast<int64_t>(p) * 8ll;
                const int64_t row_pack_byte_off = (static_cast<int64_t>(token) * H + col) * 2ll;
                roce_pack g2_p{};
                std::memcpy(&g2_p, g2_bytes + col * 2ll, sizeof(roce_pack));
                roce_pack o2_p{};
                for (int w = 0; w < 4; ++w) {
                    float glo = 0.0f, ghi = 0.0f;
                    host_unpack_bf16x2(g2_p.w[w], glo, ghi);
                    const float y0 = (row_x2[col + 2 * w] * inv2) * glo;
                    const float y1 = (row_x2[col + 2 * w + 1] * inv2) * ghi;
                    o2_p.w[w] = host_pack_f32x2_to_bf16x2(y0, y1);
                }
                std::memcpy(out2_bytes + row_pack_byte_off, &o2_p, sizeof(roce_pack));
            }
        }

        if (M <= 1) {
            u_counters[0] = seq;
        } else {
            uint32_t prior = host_atomic_inc_mod_u32(
                &u_counters[tail_idx],
                static_cast<uint32_t>(M - 1)
            );
            if (prior == static_cast<uint32_t>(M - 1)) {
                u_counters[0] = seq;
            }
        }
    }
    return 0;
}

extern "C" int fused_roce_wideresidual_launch(
    void* counters_ptr,
    uint64_t region_base,
    int64_t recv_off,
    int64_t flag_off,
    int64_t send_off,
    int64_t ctrl_off,
    int64_t slot_bytes,
    int stage_idx,
    int tail_idx,
    int rung_idx,
    int arrival_idx,
    int poller_idx,
    int rank,
    int world,
    int single_lane_max_bytes,
    int ring4,
    int lanes,
    int neighbor_lanes,
    int slots,
    int flag_stride,
    const void* streams_f32,
    const void* update_bf16,
    const void* extra_update_bf16,
    const void* write_logit_f32,
    const void* retention_logit_f32,
    float max_forget,
    const void* read_logit1_f32,
    const void* weight1_bf16,
    float eps1,
    int store_normed1,
    const void* read_logit2_f32,
    const void* weight2_bf16,
    float eps2,
    int read2,
    int store_normed2,
    void* new_streams_f32,
    void* norm_out1_bf16,
    void* norm_out2_bf16,
    int M,
    int H,
    int enable_pdl,
    void* stream
) {
    return fused_roce_wideresidual_v2_launch(
        counters_ptr,
        region_base,
        recv_off,
        flag_off,
        send_off,
        ctrl_off,
        slot_bytes,
        stage_idx,
        tail_idx,
        rung_idx,
        arrival_idx,
        poller_idx,
        rank,
        world,
        single_lane_max_bytes,
        ring4,
        lanes,
        neighbor_lanes,
        slots,
        flag_stride,
        streams_f32,
        update_bf16,
        extra_update_bf16,
        write_logit_f32,
        retention_logit_f32,
        max_forget,
        read_logit1_f32,
        weight1_bf16,
        eps1,
        store_normed1,
        read_logit2_f32,
        weight2_bf16,
        eps2,
        read2,
        store_normed2,
        new_streams_f32,
        norm_out1_bf16,
        norm_out2_bf16,
        M,
        H,
        enable_pdl,
        stream,
        0ll
    );
}

extern "C" int fused_roce_wideresidual_consumer_only_launch(
    void* counters_ptr,
    uint64_t region_base,
    int64_t recv_off,
    int64_t flag_off,
    int64_t send_off,
    int64_t ctrl_off,
    int64_t slot_bytes,
    int tail_idx,
    int rung_idx,
    int arrival_idx,
    int poller_idx,
    int rank,
    int world,
    int single_lane_max_bytes,
    int ring4,
    int lanes,
    int neighbor_lanes,
    int slots,
    int flag_stride,
    const void* streams_f32,
    const void* extra_update_bf16,
    const void* write_logit_f32,
    const void* retention_logit_f32,
    float max_forget,
    const void* read_logit1_f32,
    const void* weight1_bf16,
    float eps1,
    int store_normed1,
    const void* read_logit2_f32,
    const void* weight2_bf16,
    float eps2,
    int read2,
    int store_normed2,
    void* new_streams_f32,
    void* norm_out1_bf16,
    void* norm_out2_bf16,
    int M,
    int H,
    int enable_pdl,
    void* stream,
    int64_t pin_streams_bytes
) {
    (void)ctrl_off;
    (void)enable_pdl;
    (void)stream;
    if (
        counters_ptr == nullptr
        || streams_f32 == nullptr
        || write_logit_f32 == nullptr
        || retention_logit_f32 == nullptr
        || read_logit1_f32 == nullptr
        || weight1_bf16 == nullptr
        || new_streams_f32 == nullptr
        || M <= 0
        || H <= 0
        || (H & 7) != 0
        || H > 8192
        || world <= 1
        || world > 8
    ) {
        return -2;
    }
    const int size_packs = (M * H) >> 3;
    const uint32_t nbytes = static_cast<uint32_t>(size_packs) * 16u;
    if (slot_bytes <= 0 || static_cast<int64_t>(nbytes) > slot_bytes) {
        return -2;
    }

    uint32_t* u_counters = static_cast<uint32_t*>(counters_ptr);
    uint8_t* region = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(region_base));
    const uint32_t seq = u_counters[0] + 1u;
    const int64_t slot = static_cast<int64_t>(seq & 1u);
    const int rc = host_verify_wait_flags_sim(
        u_counters,
        region,
        flag_off,
        seq,
        nbytes,
        rung_idx,
        world,
        rank,
        lanes,
        neighbor_lanes,
        ring4,
        single_lane_max_bytes,
        slots,
        flag_stride
    );
    if (rc != 0) {
        return rc;
    }

    if (pin_streams_bytes > 0 && new_streams_f32 != nullptr) {
        const int64_t clamped = static_cast<int64_t>(
            std::min<size_t>(static_cast<size_t>(pin_streams_bytes), kHostMaxPersistingL2Bytes)
        );
        g_host_last_pin_base_ptr.store(
            reinterpret_cast<uintptr_t>(new_streams_f32),
            std::memory_order_relaxed
        );
        g_host_last_pin_bytes.store(clamped, std::memory_order_relaxed);
        g_host_cons_pin_count.fetch_add(1, std::memory_order_relaxed);
    }

    const float* s_in = static_cast<const float*>(streams_f32);
    float* s_out = static_cast<float*>(new_streams_f32);
    const uint8_t* ext_bytes = static_cast<const uint8_t*>(extra_update_bf16);
    const float* wl = static_cast<const float*>(write_logit_f32);
    const float* rl = static_cast<const float*>(retention_logit_f32);
    const float* rd1 = static_cast<const float*>(read_logit1_f32);
    const float* rd2 = static_cast<const float*>(read_logit2_f32);
    const uint8_t* g1_bytes = static_cast<const uint8_t*>(weight1_bf16);
    const uint8_t* g2_bytes = static_cast<const uint8_t*>(weight2_bf16);
    uint8_t* out1_bytes = static_cast<uint8_t*>(norm_out1_bf16);
    uint8_t* out2_bytes = static_cast<uint8_t*>(norm_out2_bf16);
    const bool has_read2 = (read2 != 0 && rd2 != nullptr && g2_bytes != nullptr);

    float coeff[12] = {};
    for (int s = 0; s < 3; ++s) {
        coeff[0 + s] = host_sigmoid_exact_f32(wl[s]) * 2.0f;
        coeff[3 + s] = std::fma(host_sigmoid_exact_f32(-rl[s]), -max_forget, 1.0f);
        coeff[6 + s] = host_sigmoid_exact_f32(rd1[s]);
        coeff[9 + s] = has_read2 ? host_sigmoid_exact_f32(rd2[s]) : 0.0f;
    }

    const uint8_t* send_slot_ptr = region + send_off + slot * slot_bytes;
    const uint8_t* recv_slot_base = region + recv_off + slot * slot_bytes;
    const int64_t peer_stride = static_cast<int64_t>(slots) * slot_bytes;
    const int num_packs_h = H >> 3;

    for (int token = 0; token < M; ++token) {
        if (M > 1) {
            uint32_t prior = host_atomic_inc_mod_u32(
                &u_counters[poller_idx],
                static_cast<uint32_t>(M - 1)
            );
            if (prior == 0u) {
                u_counters[arrival_idx] = seq;
            }
        }

        float row_x1[8192];
        float row_x2[8192];
        for (int p = 0; p < num_packs_h; ++p) {
            const int64_t col = static_cast<int64_t>(p) * 8ll;
            const int64_t row_pack_byte_off = (static_cast<int64_t>(token) * H + col) * 2ll;
            const roce_pack red_p = host_reduce_pack_bf16_packed(
                send_slot_ptr,
                recv_slot_base,
                peer_stride,
                rank,
                world,
                row_pack_byte_off
            );
            float upd[8];
            for (int w = 0; w < 4; ++w) {
                host_unpack_bf16x2(red_p.w[w], upd[2 * w], upd[2 * w + 1]);
            }
            if (ext_bytes != nullptr) {
                roce_pack ext_p{};
                std::memcpy(&ext_p, ext_bytes + row_pack_byte_off, sizeof(roce_pack));
                for (int w = 0; w < 4; ++w) {
                    float elo = 0.0f, ehi = 0.0f;
                    host_unpack_bf16x2(ext_p.w[w], elo, ehi);
                    upd[2 * w] = upd[2 * w] + elo;
                    upd[2 * w + 1] = upd[2 * w + 1] + ehi;
                }
            }

            const int64_t base0 = (static_cast<int64_t>(token) * 3ll + 0ll) * H + col;
            const int64_t base1 = (static_cast<int64_t>(token) * 3ll + 1ll) * H + col;
            const int64_t base2 = (static_cast<int64_t>(token) * 3ll + 2ll) * H + col;
            float s0_loc[8], s1_loc[8], s2_loc[8];
            std::memcpy(s0_loc, s_in + base0, 8 * sizeof(float));
            std::memcpy(s1_loc, s_in + base1, 8 * sizeof(float));
            std::memcpy(s2_loc, s_in + base2, 8 * sizeof(float));

            for (int i = 0; i < 8; ++i) {
                const float ns0 = std::fma(upd[i], coeff[0], s0_loc[i] * coeff[3]);
                const float ns1 = std::fma(upd[i], coeff[1], s1_loc[i] * coeff[4]);
                const float ns2 = std::fma(upd[i], coeff[2], s2_loc[i] * coeff[5]);
                s0_loc[i] = ns0;
                s1_loc[i] = ns1;
                s2_loc[i] = ns2;

                float m1 = std::fma(coeff[6], ns0, 0.0f);
                m1 = std::fma(coeff[7], ns1, m1);
                m1 = std::fma(coeff[8], ns2, m1);
                row_x1[col + i] = host_round_f32_to_bf16_f32(m1);

                if (has_read2) {
                    float m2 = std::fma(coeff[9], ns0, 0.0f);
                    m2 = std::fma(coeff[10], ns1, m2);
                    m2 = std::fma(coeff[11], ns2, m2);
                    row_x2[col + i] = host_round_f32_to_bf16_f32(m2);
                }
            }
            std::memcpy(s_out + base0, s0_loc, 8 * sizeof(float));
            std::memcpy(s_out + base1, s1_loc, 8 * sizeof(float));
            std::memcpy(s_out + base2, s2_loc, 8 * sizeof(float));
        }

        auto tree_reduce_x2 = [&](const float* rx) -> float {
            if (H == 5632) {
                return host_butterfly_rmsnorm_h5632_sum_sq(rx);
            }
            float tsum_flat[256] = {};
            for (int p = 0; p < num_packs_h; ++p) {
                const int tid = p & 255;
                const int base = p * 8;
                float ps = rx[base] * rx[base];
                for (int i = 1; i < 8; ++i) {
                    ps = ps + (rx[base + i] * rx[base + i]);
                }
                tsum_flat[tid] = tsum_flat[tid] + ps;
            }
            for (int w = 0; w < 8; ++w) {
                float* wl_arr = tsum_flat + w * 32;
                for (int off = 16; off > 0; off >>= 1) {
                    for (int l = 0; l < off; ++l) {
                        wl_arr[l] = wl_arr[l] + wl_arr[l + off];
                    }
                }
            }
            float wsum[8];
            for (int w = 0; w < 8; ++w) wsum[w] = tsum_flat[w * 32];
            for (int off = 4; off > 0; off >>= 1) {
                for (int l = 0; l < off; ++l) {
                    wsum[l] = wsum[l] + wsum[l + off];
                }
            }
            return wsum[0];
        };

        const float sum1 = tree_reduce_x2(row_x1);
        const float inv1 = 1.0f / std::sqrt((sum1 / static_cast<float>(H)) + eps1);
        const float inv2 = has_read2
            ? (1.0f / std::sqrt((tree_reduce_x2(row_x2) / static_cast<float>(H)) + eps2))
            : 0.0f;

        if (store_normed1 != 0 && out1_bytes != nullptr) {
            for (int p = 0; p < num_packs_h; ++p) {
                const int64_t col = static_cast<int64_t>(p) * 8ll;
                const int64_t row_pack_byte_off = (static_cast<int64_t>(token) * H + col) * 2ll;
                roce_pack g1_p{};
                std::memcpy(&g1_p, g1_bytes + col * 2ll, sizeof(roce_pack));
                roce_pack o1_p{};
                for (int w = 0; w < 4; ++w) {
                    float glo = 0.0f, ghi = 0.0f;
                    host_unpack_bf16x2(g1_p.w[w], glo, ghi);
                    const float y0 = (row_x1[col + 2 * w] * inv1) * glo;
                    const float y1 = (row_x1[col + 2 * w + 1] * inv1) * ghi;
                    o1_p.w[w] = host_pack_f32x2_to_bf16x2(y0, y1);
                }
                std::memcpy(out1_bytes + row_pack_byte_off, &o1_p, sizeof(roce_pack));
            }
        }
        if (has_read2 && store_normed2 != 0 && out2_bytes != nullptr) {
            for (int p = 0; p < num_packs_h; ++p) {
                const int64_t col = static_cast<int64_t>(p) * 8ll;
                const int64_t row_pack_byte_off = (static_cast<int64_t>(token) * H + col) * 2ll;
                roce_pack g2_p{};
                std::memcpy(&g2_p, g2_bytes + col * 2ll, sizeof(roce_pack));
                roce_pack o2_p{};
                for (int w = 0; w < 4; ++w) {
                    float glo = 0.0f, ghi = 0.0f;
                    host_unpack_bf16x2(g2_p.w[w], glo, ghi);
                    const float y0 = (row_x2[col + 2 * w] * inv2) * glo;
                    const float y1 = (row_x2[col + 2 * w + 1] * inv2) * ghi;
                    o2_p.w[w] = host_pack_f32x2_to_bf16x2(y0, y1);
                }
                std::memcpy(out2_bytes + row_pack_byte_off, &o2_p, sizeof(roce_pack));
            }
        }

        if (M <= 1) {
            u_counters[0] = seq;
        } else {
            uint32_t prior = host_atomic_inc_mod_u32(
                &u_counters[tail_idx],
                static_cast<uint32_t>(M - 1)
            );
            if (prior == static_cast<uint32_t>(M - 1)) {
                u_counters[0] = seq;
            }
        }
    }
    return 0;
}

extern "C" int fused_roce_add_rmsnorm_h5632_consumer_launch(
    void* counters_ptr,
    uint64_t region_base,
    int64_t recv_off,
    int64_t flag_off,
    int64_t send_off,
    int64_t ctrl_off,
    int64_t slot_bytes,
    int tail_idx,
    int rung_idx,
    int arrival_idx,
    int poller_idx,
    int rank,
    int world,
    int single_lane_max_bytes,
    int ring4,
    int lanes,
    int neighbor_lanes,
    int slots,
    int flag_stride,
    const void* residual_in_bf16,
    void* residual_out_bf16,
    const void* weight_bf16,
    float eps,
    void* norm_out_bf16,
    int M,
    int enable_pdl,
    void* stream
) {
    (void)ctrl_off;
    (void)enable_pdl;
    (void)stream;
    constexpr int kHidden = 5632;
    constexpr int kNumPacks = kHidden >> 3;  // 704
    if (
        counters_ptr == nullptr
        || weight_bf16 == nullptr
        || norm_out_bf16 == nullptr
        || M <= 0
        || world <= 1
        || world > 8
    ) {
        return -2;
    }
    const int64_t nbytes64 = static_cast<int64_t>(M) * kHidden * 2ll;
    if (slot_bytes <= 0 || nbytes64 > slot_bytes || nbytes64 > 0x7FFFFFFFll) {
        return -2;
    }

    uint32_t* u_counters = static_cast<uint32_t*>(counters_ptr);
    uint8_t* region = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(region_base));
    const uint32_t seq = u_counters[0] + 1u;
    const int64_t slot = static_cast<int64_t>(seq & 1u);
    const uint32_t nbytes = static_cast<uint32_t>(nbytes64);

    const int rc = host_verify_wait_flags_sim(
        u_counters,
        region,
        flag_off,
        seq,
        nbytes,
        rung_idx,
        world,
        rank,
        lanes,
        neighbor_lanes,
        ring4,
        single_lane_max_bytes,
        slots,
        flag_stride
    );
    if (rc != 0) {
        return rc;
    }

    const uint8_t* send_slot_ptr = region + send_off + slot * slot_bytes;
    const uint8_t* recv_slot_base = region + recv_off + slot * slot_bytes;
    const int64_t peer_stride = static_cast<int64_t>(slots) * slot_bytes;
    const uint8_t* res_in_bytes = static_cast<const uint8_t*>(residual_in_bf16);
    uint8_t* res_out_bytes = static_cast<uint8_t*>(residual_out_bf16);
    const uint8_t* g_bytes = static_cast<const uint8_t*>(weight_bf16);
    uint8_t* norm_out_bytes = static_cast<uint8_t*>(norm_out_bf16);

    for (int token = 0; token < M; ++token) {
        if (M > 1) {
            uint32_t prior = host_atomic_inc_mod_u32(
                &u_counters[poller_idx],
                static_cast<uint32_t>(M - 1)
            );
            if (prior == 0u) {
                u_counters[arrival_idx] = seq;
            }
        }

        float row_x[kHidden];
        for (int p = 0; p < kNumPacks; ++p) {
            const int64_t col = static_cast<int64_t>(p) * 8ll;
            const int64_t row_pack_byte_off = (static_cast<int64_t>(token) * kHidden + col) * 2ll;
            const roce_pack red_p = host_reduce_pack_bf16_packed(
                send_slot_ptr,
                recv_slot_base,
                peer_stride,
                rank,
                world,
                row_pack_byte_off
            );
            float red_f32[8];
            for (int w = 0; w < 4; ++w) {
                host_unpack_bf16x2(red_p.w[w], red_f32[2 * w], red_f32[2 * w + 1]);
            }
            if (res_in_bytes != nullptr) {
                roce_pack res_in_p{};
                std::memcpy(&res_in_p, res_in_bytes + row_pack_byte_off, sizeof(roce_pack));
                for (int w = 0; w < 4; ++w) {
                    float rlo = 0.0f, rhi = 0.0f;
                    host_unpack_bf16x2(res_in_p.w[w], rlo, rhi);
                    row_x[col + 2 * w] = host_round_f32_to_bf16_f32(red_f32[2 * w] + rlo);
                    row_x[col + 2 * w + 1] = host_round_f32_to_bf16_f32(red_f32[2 * w + 1] + rhi);
                }
            } else {
                for (int i = 0; i < 8; ++i) {
                    row_x[col + i] = red_f32[i];
                }
            }
            if (res_out_bytes != nullptr) {
                roce_pack res_out_p{};
                for (int w = 0; w < 4; ++w) {
                    res_out_p.w[w] = host_pack_f32x2_to_bf16x2(row_x[col + 2 * w], row_x[col + 2 * w + 1]);
                }
                std::memcpy(res_out_bytes + row_pack_byte_off, &res_out_p, sizeof(roce_pack));
            }
        }

        const float sum_sq = host_butterfly_rmsnorm_h5632_sum_sq(row_x);
        const float inv_rms = 1.0f / std::sqrt((sum_sq / static_cast<float>(kHidden)) + eps);
        for (int p = 0; p < kNumPacks; ++p) {
            const int64_t col = static_cast<int64_t>(p) * 8ll;
            const int64_t row_pack_byte_off = (static_cast<int64_t>(token) * kHidden + col) * 2ll;
            roce_pack g_p{};
            std::memcpy(&g_p, g_bytes + col * 2ll, sizeof(roce_pack));
            roce_pack out_p{};
            for (int w = 0; w < 4; ++w) {
                float glo = 0.0f, ghi = 0.0f;
                host_unpack_bf16x2(g_p.w[w], glo, ghi);
                const float y0 = (row_x[col + 2 * w] * inv_rms) * glo;
                const float y1 = (row_x[col + 2 * w + 1] * inv_rms) * ghi;
                out_p.w[w] = host_pack_f32x2_to_bf16x2(y0, y1);
            }
            std::memcpy(norm_out_bytes + row_pack_byte_off, &out_p, sizeof(roce_pack));
        }

        if (M <= 1) {
            u_counters[0] = seq;
        } else {
            uint32_t prior = host_atomic_inc_mod_u32(
                &u_counters[tail_idx],
                static_cast<uint32_t>(M - 1)
            );
            if (prior == static_cast<uint32_t>(M - 1)) {
                u_counters[0] = seq;
            }
        }
    }
    return 0;
}

extern "C" int fused_roce_add_rmsnorm_h5632_launch(
    void* counters_ptr,
    uint64_t region_base,
    int64_t recv_off,
    int64_t flag_off,
    int64_t send_off,
    int64_t ctrl_off,
    int64_t slot_bytes,
    int stage_idx,
    int tail_idx,
    int rung_idx,
    int arrival_idx,
    int poller_idx,
    int rank,
    int world,
    int single_lane_max_bytes,
    int ring4,
    int lanes,
    int neighbor_lanes,
    int slots,
    int flag_stride,
    const void* update_bf16,
    const void* residual_in_bf16,
    void* residual_out_bf16,
    const void* weight_bf16,
    float eps,
    void* norm_out_bf16,
    int M,
    int enable_pdl,
    void* stream
) {
    constexpr int kHidden = 5632;
    if (update_bf16 == nullptr || M <= 0) {
        return -2;
    }
    const int rc = sparknet_direct_stage_doorbell_launch(
        counters_ptr,
        region_base,
        send_off,
        ctrl_off,
        slot_bytes,
        stage_idx,
        rung_idx,
        single_lane_max_bytes,
        update_bf16,
        static_cast<int64_t>(M) * kHidden,
        enable_pdl,
        stream
    );
    if (rc != 0) {
        return rc;
    }
    return fused_roce_add_rmsnorm_h5632_consumer_launch(
        counters_ptr,
        region_base,
        recv_off,
        flag_off,
        send_off,
        ctrl_off,
        slot_bytes,
        tail_idx,
        rung_idx,
        arrival_idx,
        poller_idx,
        rank,
        world,
        single_lane_max_bytes,
        ring4,
        lanes,
        neighbor_lanes,
        slots,
        flag_stride,
        residual_in_bf16,
        residual_out_bf16,
        weight_bf16,
        eps,
        norm_out_bf16,
        M,
        enable_pdl,
        stream
    );
}

extern "C" int mtp_vocab_embed_doorbell_producer_launch(
    void* counters_ptr,
    uint64_t region_base,
    int64_t send_off,
    int64_t ctrl_off,
    int64_t slot_bytes,
    int stage_idx,
    int rung_idx,
    int single_lane_max_bytes,
    const void* input_ids,
    int ids_is_i64,
    const void* positions,
    int pos_is_i64,
    int mask_bos_pos0,
    const void* embed_weight_bf16,
    int64_t embed_num_rows,
    int64_t org_vocab_start,
    int64_t org_vocab_end,
    int64_t num_org_vocab_padding,
    int64_t added_vocab_start,
    int64_t added_vocab_end,
    int M,
    int H,
    int enable_pdl,
    void* stream
) {
    (void)enable_pdl;
    (void)stream;
    if (
        counters_ptr == nullptr
        || input_ids == nullptr
        || embed_weight_bf16 == nullptr
        || embed_num_rows <= 0
        || M <= 0
        || H <= 0
        || (H & 7) != 0
    ) {
        return -2;
    }
    const int64_t nbytes64 = static_cast<int64_t>(M) * static_cast<int64_t>(H) * 2ll;
    if (slot_bytes <= 0 || nbytes64 > slot_bytes || nbytes64 > 0x7FFFFFFFll) {
        return -2;
    }

    uint32_t* u_counters = static_cast<uint32_t*>(counters_ptr);
    uint8_t* region = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(region_base));
    const uint32_t seq = u_counters[0] + 1u;
    const int64_t slot = static_cast<int64_t>(seq & 1u);
    uint8_t* send_base = region + send_off + slot * slot_bytes;
    uint8_t* ctrl = region + ctrl_off;
    const uint8_t* embed_bytes = static_cast<const uint8_t*>(embed_weight_bf16);
    const size_t row_bytes = static_cast<size_t>(H) * 2u;
    const uint32_t nbytes = static_cast<uint32_t>(nbytes64);

    for (int token = 0; token < M; ++token) {
        uint8_t* dst_row = send_base + static_cast<size_t>(token) * row_bytes;
        bool bos_masked = false;
        if (mask_bos_pos0 != 0 && positions != nullptr) {
            bos_masked = (host_read_idx_elem(positions, pos_is_i64, token) == 0ll);
        }
        int64_t local_row = -1ll;
        if (!bos_masked) {
            const int64_t tok_id = host_read_idx_elem(input_ids, ids_is_i64, token);
            local_row = host_resolve_vocab_parallel_local_row(
                tok_id,
                embed_num_rows,
                org_vocab_start,
                org_vocab_end,
                num_org_vocab_padding,
                added_vocab_start,
                added_vocab_end
            );
        }
        if (local_row >= 0ll) {
            std::memcpy(
                dst_row,
                embed_bytes + static_cast<size_t>(local_row) * row_bytes,
                row_bytes
            );
        } else {
            std::memset(dst_row, 0, row_bytes);
        }

        bool ring_now = true;
        if (M > 1) {
            uint32_t prior = host_atomic_inc_mod_u32(
                &u_counters[stage_idx],
                static_cast<uint32_t>(M - 1)
            );
            ring_now = (prior == static_cast<uint32_t>(M - 1));
        }
        if (ring_now) {
            host_ring_doorbell_word_sim(
                ctrl,
                nbytes,
                seq,
                single_lane_max_bytes,
                &u_counters[rung_idx]
            );
        }
    }
    return 0;
}

extern "C" int mtp_roce_enorm_hnorm_eagle_shard_consumer_launch(
    void* counters_ptr,
    uint64_t region_base,
    int64_t recv_off,
    int64_t flag_off,
    int64_t send_off,
    int64_t ctrl_off,
    int64_t slot_bytes,
    int tail_idx,
    int rung_idx,
    int arrival_idx,
    int poller_idx,
    int rank,
    int world,
    int single_lane_max_bytes,
    int ring4,
    int lanes,
    int neighbor_lanes,
    int slots,
    int flag_stride,
    const void* positions,
    int pos_is_i64,
    int mask_bos_pos0,
    const void* hidden_states_bf16,
    const void* enorm_weight_bf16,
    float eps_e,
    const void* hnorm_weight_bf16,
    float eps_h,
    void* eagle_out_bf16,
    int M,
    int tp_rank,
    int shard_size,
    int enable_pdl,
    void* stream
) {
    (void)ctrl_off;
    (void)enable_pdl;
    (void)stream;
    constexpr int kHidden = 5632;
    constexpr int kNumPacks = kHidden >> 3;
    constexpr int kRawTotal = 2 * kHidden;
    if (
        counters_ptr == nullptr
        || hidden_states_bf16 == nullptr
        || eagle_out_bf16 == nullptr
        || M <= 0
        || tp_rank < 0
        || shard_size <= 0
        || (shard_size & 7) != 0
        || world <= 1
        || world > 8
    ) {
        return -2;
    }
    const int64_t nbytes64 = static_cast<int64_t>(M) * kHidden * 2ll;
    if (slot_bytes <= 0 || nbytes64 > slot_bytes || nbytes64 > 0x7FFFFFFFll) {
        return -2;
    }

    uint32_t* u_counters = static_cast<uint32_t*>(counters_ptr);
    uint8_t* region = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(region_base));
    const uint32_t seq = u_counters[0] + 1u;
    const int64_t slot = static_cast<int64_t>(seq & 1u);
    const uint32_t nbytes = static_cast<uint32_t>(nbytes64);

    const int rc = host_verify_wait_flags_sim(
        u_counters,
        region,
        flag_off,
        seq,
        nbytes,
        rung_idx,
        world,
        rank,
        lanes,
        neighbor_lanes,
        ring4,
        single_lane_max_bytes,
        slots,
        flag_stride
    );
    if (rc != 0) {
        return rc;
    }

    const uint8_t* send_slot_ptr = region + send_off + slot * slot_bytes;
    const uint8_t* recv_slot_base = region + recv_off + slot * slot_bytes;
    const int64_t peer_stride = static_cast<int64_t>(slots) * slot_bytes;
    const uint8_t* h_bytes = static_cast<const uint8_t*>(hidden_states_bf16);
    const uint8_t* ge_bytes = static_cast<const uint8_t*>(enorm_weight_bf16);
    const uint8_t* gh_bytes = static_cast<const uint8_t*>(hnorm_weight_bf16);
    uint16_t* eagle_u16 = static_cast<uint16_t*>(eagle_out_bf16);

    const int rank_start = tp_rank * shard_size;
    const int rank_end = rank_start + shard_size;

    for (int token = 0; token < M; ++token) {
        if (M > 1) {
            uint32_t prior = host_atomic_inc_mod_u32(
                &u_counters[poller_idx],
                static_cast<uint32_t>(M - 1)
            );
            if (prior == 0u) {
                u_counters[arrival_idx] = seq;
            }
        }

        const bool bos_masked =
            (mask_bos_pos0 != 0 && positions != nullptr)
            && (host_read_idx_elem(positions, pos_is_i64, token) == 0ll);

        // 1. Pre-pdl_wait `norm_h`:
        uint16_t row_h_u16[kHidden];
        float row_h_f32[kHidden];
        std::memcpy(
            row_h_u16,
            h_bytes + static_cast<int64_t>(token) * kHidden * 2ll,
            kHidden * sizeof(uint16_t)
        );
        if (gh_bytes != nullptr) {
            for (int c = 0; c < kHidden; ++c) {
                row_h_f32[c] = host_bf16_to_f32(row_h_u16[c]);
            }
            const float sum_h = host_butterfly_rmsnorm_h5632_sum_sq(row_h_f32);
            const float inv_h = 1.0f / std::sqrt((sum_h / static_cast<float>(kHidden)) + eps_h);
            const uint16_t* gh_u16 = reinterpret_cast<const uint16_t*>(gh_bytes);
            for (int c = 0; c < kHidden; ++c) {
                const float g = host_bf16_to_f32(gh_u16[c]);
                row_h_u16[c] = host_f32_to_bf16_rn((row_h_f32[c] * inv_h) * g);
            }
        }

        // 2. Post-pdl_wait `inputs_embeds` reduction + `norm_e`:
        uint16_t row_e_u16[kHidden] = {};
        if (!bos_masked) {
            float row_e_f32[kHidden];
            for (int p = 0; p < kNumPacks; ++p) {
                const int64_t col = static_cast<int64_t>(p) * 8ll;
                const int64_t row_pack_byte_off = (static_cast<int64_t>(token) * kHidden + col) * 2ll;
                const roce_pack red_p = host_reduce_pack_bf16_packed(
                    send_slot_ptr,
                    recv_slot_base,
                    peer_stride,
                    rank,
                    world,
                    row_pack_byte_off
                );
                std::memcpy(row_e_u16 + col, &red_p, sizeof(roce_pack));
                for (int w = 0; w < 4; ++w) {
                    host_unpack_bf16x2(red_p.w[w], row_e_f32[col + 2 * w], row_e_f32[col + 2 * w + 1]);
                }
            }
            if (ge_bytes != nullptr) {
                const float sum_e = host_butterfly_rmsnorm_h5632_sum_sq(row_e_f32);
                const float inv_e = 1.0f / std::sqrt((sum_e / static_cast<float>(kHidden)) + eps_e);
                const uint16_t* ge_u16 = reinterpret_cast<const uint16_t*>(ge_bytes);
                for (int c = 0; c < kHidden; ++c) {
                    const float g = host_bf16_to_f32(ge_u16[c]);
                    row_e_u16[c] = host_f32_to_bf16_rn((row_e_f32[c] * inv_e) * g);
                }
            }
        } else if (ge_bytes != nullptr) {
            float zero_e[kHidden] = {};
            (void)host_butterfly_rmsnorm_h5632_sum_sq(zero_e);
        }

        // 3. Write `[M, shard_size]` slice for `tp_rank`:
        uint16_t* dst_u16 = eagle_u16 + static_cast<size_t>(token) * static_cast<size_t>(shard_size);
        for (int s = 0; s < shard_size; ++s) {
            const int gcol = rank_start + s;
            if (gcol < kHidden) {
                dst_u16[s] = row_e_u16[gcol];
            } else if (gcol < kRawTotal) {
                dst_u16[s] = row_h_u16[gcol - kHidden];
            } else {
                dst_u16[s] = 0u;
            }
        }
        (void)rank_end;

        if (M <= 1) {
            u_counters[0] = seq;
        } else {
            uint32_t prior = host_atomic_inc_mod_u32(
                &u_counters[tail_idx],
                static_cast<uint32_t>(M - 1)
            );
            if (prior == static_cast<uint32_t>(M - 1)) {
                u_counters[0] = seq;
            }
        }
    }
    return 0;
}

extern "C" int sparknet_direct_reduce_scatter_0ulp_launch(
    void* counters_ptr,
    uint64_t region_base,
    int64_t recv_off,
    int64_t flag_off,
    int64_t send_off,
    int64_t ctrl_off,
    int64_t slot_bytes,
    int stage_idx,
    int tail_idx,
    int rung_idx,
    int arrival_idx,
    int poller_idx,
    int rank,
    int world,
    int single_lane_max_bytes,
    int ring4,
    int lanes,
    int neighbor_lanes,
    int slots,
    int flag_stride,
    const void* full_bf16,
    void* out_local_bf16,
    int num_tokens,
    int width,
    int tile_shard,
    int double_slot,
    int enable_pdl,
    void* stream
) {
    (void)poller_idx;
    (void)enable_pdl;
    (void)stream;
    if (
        counters_ptr == nullptr
        || full_bf16 == nullptr
        || out_local_bf16 == nullptr
        || num_tokens <= 0
        || width <= 0
        || (width & 7) != 0
        || slot_bytes <= 0
        || world <= 1
        || world > 8
        || rank < 0
        || rank >= world
        || slots < 2
        || lanes < 1
    ) {
        return -2;
    }
    const int m_pad = ((num_tokens + world - 1) / world) * world;
    const int m_shard = m_pad / world;
    const int64_t cap_bytes = std::min<int64_t>(slot_bytes, 2097152ll);
    const int64_t row_bytes = static_cast<int64_t>(width) * 2ll;
    int eff_tile_shard = tile_shard;
    if (eff_tile_shard <= 0) {
        int64_t raw_max_rows = cap_bytes / row_bytes;
        if (row_bytes == 5632ll * 2ll && cap_bytes >= 2097152ll && raw_max_rows > 184ll) {
            raw_max_rows = 184ll;
        }
        eff_tile_shard = static_cast<int>(raw_max_rows / static_cast<int64_t>(world));
    }
    if (eff_tile_shard > m_shard) {
        eff_tile_shard = m_shard;
    }
    if (eff_tile_shard < 1) {
        return -2;
    }
    const int64_t chunk_bytes64 = static_cast<int64_t>(eff_tile_shard) * row_bytes;
    if (
        chunk_bytes64 <= 0
        || (chunk_bytes64 & 15ll) != 0ll
        || chunk_bytes64 * static_cast<int64_t>(world) > slot_bytes
        || chunk_bytes64 > 0x3FFFFFFFll
    ) {
        return -2;
    }
    const uint32_t chunk_bytes = static_cast<uint32_t>(chunk_bytes64);
    const int num_tiles = (m_shard + eff_tile_shard - 1) / eff_tile_shard;
    const int row_packs = width >> 3;
    constexpr int kGrid = 48;
    constexpr int kThreads = 256;
    constexpr int kStride = kGrid * kThreads;

    uint32_t* u_counters = static_cast<uint32_t*>(counters_ptr);
    uint8_t* region = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(region_base));
    uint8_t* ctrl = region + ctrl_off;
    const uint8_t* full_bytes = static_cast<const uint8_t*>(full_bf16);
    uint8_t* out_local_bytes = static_cast<uint8_t*>(out_local_bf16);
    const int64_t peer_stride = static_cast<int64_t>(slots) * slot_bytes;
    const uint32_t epoch = u_counters[0];
    const roce_pack zero_pack = {{0u, 0u, 0u, 0u}};

    auto stage_tile_sim = [&](int t_idx, uint32_t seq) {
        const int64_t slot = static_cast<int64_t>(seq & 1u);
        uint8_t* send_slot = region + send_off + slot * slot_bytes;
        const int t_row_off = t_idx * eff_tile_shard;
        const int rem_rows = m_shard - t_row_off;
        const int v_chunk = (rem_rows < eff_tile_shard) ? rem_rows : eff_tile_shard;
        const int v_packs = v_chunk * row_packs;
        for (int cta = 0; cta < kGrid; ++cta) {
            for (int tid = 0; tid < kThreads; ++tid) {
                const int idx0 = cta * kThreads + tid;
                for (int p_idx = idx0; p_idx < v_packs; p_idx += kStride) {
                    const int r = p_idx / row_packs;
                    const int col_pack = p_idx - r * row_packs;
                    const int64_t dst_off = static_cast<int64_t>(p_idx) * 16ll;
                    for (int step = 1; step < world; ++step) {
                        int dest_r = rank + step;
                        if (dest_r >= world) dest_r -= world;
                        const int g_row = dest_r * m_shard + t_row_off + r;
                        roce_pack pv = zero_pack;
                        if (g_row < num_tokens) {
                            std::memcpy(
                                &pv,
                                full_bytes + (static_cast<int64_t>(g_row) * row_packs + col_pack) * 16ll,
                                sizeof(roce_pack)
                            );
                        }
                        std::memcpy(
                            send_slot + static_cast<int64_t>(dest_r) * static_cast<int64_t>(chunk_bytes) + dst_off,
                            &pv,
                            sizeof(roce_pack)
                        );
                    }
                }
            }
            uint32_t prior = host_atomic_inc_mod_u32(
                &u_counters[stage_idx],
                static_cast<uint32_t>(kGrid - 1)
            );
            if (prior == static_cast<uint32_t>(kGrid - 1)) {
                host_ring_doorbell_word_sim(
                    ctrl,
                    chunk_bytes | kRoceModeExchange,
                    seq,
                    single_lane_max_bytes,
                    &u_counters[rung_idx]
                );
            }
        }
    };

    auto reduce_tile_sim = [&](int t_idx, uint32_t seq) {
        const int64_t slot = static_cast<int64_t>(seq & 1u);
        const uint8_t* recv_slot_base = region + recv_off + slot * slot_bytes;
        const int t_row_off = t_idx * eff_tile_shard;
        const int rem_rows = m_shard - t_row_off;
        const int v_chunk = (rem_rows < eff_tile_shard) ? rem_rows : eff_tile_shard;
        const int v_packs = v_chunk * row_packs;
        uint8_t* out_tile_base =
            out_local_bytes + static_cast<int64_t>(t_row_off) * row_packs * 16ll;
        for (int p_idx = 0; p_idx < v_packs; ++p_idx) {
            const int r = p_idx / row_packs;
            const int col_pack = p_idx - r * row_packs;
            const int g_row_self = rank * m_shard + t_row_off + r;
            roce_pack self_p = zero_pack;
            if (g_row_self < num_tokens) {
                std::memcpy(
                    &self_p,
                    full_bytes + (static_cast<int64_t>(g_row_self) * row_packs + col_pack) * 16ll,
                    sizeof(roce_pack)
                );
            }
            const roce_pack red_p = host_reduce_rs_pack_bf16_packed(
                self_p,
                recv_slot_base,
                peer_stride,
                rank,
                world,
                static_cast<int64_t>(p_idx) * 16ll
            );
            std::memcpy(out_tile_base + static_cast<int64_t>(p_idx) * 16ll, &red_p, sizeof(roce_pack));
        }
    };

    if (double_slot != 0 && num_tiles > 1) {
        stage_tile_sim(0, epoch + 1u);
        for (int t = 0; t < num_tiles; ++t) {
            const uint32_t seq = epoch + 1u + static_cast<uint32_t>(t);
            const int rc = host_wait_flags_with_ctrl_sim(
                u_counters, region, flag_off, ctrl_off, seq, chunk_bytes,
                rung_idx, world, rank, lanes, neighbor_lanes, ring4,
                single_lane_max_bytes, slots, flag_stride
            );
            if (rc != 0) {
                return rc;
            }
            u_counters[arrival_idx] = seq;
            reduce_tile_sim(t, seq);
            if ((t + 1) < num_tiles) {
                stage_tile_sim(t + 1, seq + 1u);
            }
        }
    } else {
        for (int t = 0; t < num_tiles; ++t) {
            const uint32_t seq = epoch + 1u + static_cast<uint32_t>(t);
            stage_tile_sim(t, seq);
            const int rc = host_wait_flags_with_ctrl_sim(
                u_counters, region, flag_off, ctrl_off, seq, chunk_bytes,
                rung_idx, world, rank, lanes, neighbor_lanes, ring4,
                single_lane_max_bytes, slots, flag_stride
            );
            if (rc != 0) {
                return rc;
            }
            u_counters[arrival_idx] = seq;
            reduce_tile_sim(t, seq);
        }
    }

    for (int cta = 0; cta < kGrid; ++cta) {
        uint32_t prior = host_atomic_inc_mod_u32(
            &u_counters[tail_idx],
            static_cast<uint32_t>(kGrid - 1)
        );
        if (prior == static_cast<uint32_t>(kGrid - 1)) {
            u_counters[0] = epoch + static_cast<uint32_t>(num_tiles);
        }
    }
    return 0;
}

extern "C" int sparknet_direct_column_alltoall_0ulp_launch(
    void* counters_ptr,
    uint64_t region_base,
    int64_t recv_off,
    int64_t flag_off,
    int64_t send_off,
    int64_t ctrl_off,
    int64_t slot_bytes,
    int stage_idx,
    int tail_idx,
    int rung_idx,
    int arrival_idx,
    int poller_idx,
    int rank,
    int world,
    int single_lane_max_bytes,
    int ring4,
    int lanes,
    int neighbor_lanes,
    int slots,
    int flag_stride,
    const void* local_in_bf16,
    void* out_sliced_bf16,
    int num_tokens,
    int m_shard,
    int col_shard,
    int enable_pdl,
    void* stream
) {
    (void)poller_idx;
    (void)enable_pdl;
    (void)stream;
    if (
        counters_ptr == nullptr
        || local_in_bf16 == nullptr
        || out_sliced_bf16 == nullptr
        || num_tokens <= 0
        || m_shard <= 0
        || col_shard <= 0
        || (col_shard & 7) != 0
        || slot_bytes <= 0
        || world <= 1
        || world > 8
        || rank < 0
        || rank >= world
        || slots < 2
        || lanes < 1
    ) {
        return -2;
    }
    const int expected_m_shard = (num_tokens + world - 1) / world;
    if (m_shard != expected_m_shard) {
        return -2;
    }
    const int64_t cap_bytes = std::min<int64_t>(slot_bytes, 2097152ll);
    const int64_t slice_row_bytes = static_cast<int64_t>(col_shard) * 2ll;
    const int max_tile_rows = static_cast<int>(
        cap_bytes / (static_cast<int64_t>(world) * slice_row_bytes)
    );
    if (max_tile_rows < 1) {
        return -2;
    }
    const int tile_rows = (m_shard < max_tile_rows) ? m_shard : max_tile_rows;
    const int num_tiles = (m_shard + tile_rows - 1) / tile_rows;
    const int64_t chunk_bytes64 = static_cast<int64_t>(tile_rows) * slice_row_bytes;
    if (
        chunk_bytes64 <= 0
        || (chunk_bytes64 & 15ll) != 0ll
        || chunk_bytes64 * static_cast<int64_t>(world) > slot_bytes
        || chunk_bytes64 > 0x3FFFFFFFll
    ) {
        return -2;
    }
    const uint32_t chunk_bytes = static_cast<uint32_t>(chunk_bytes64);
    const int col_shard_packs = col_shard >> 3;
    const int full_row_packs = world * col_shard_packs;
    constexpr int kGrid = 48;
    constexpr int kThreads = 256;
    constexpr int kStride = kGrid * kThreads;

    uint32_t* u_counters = static_cast<uint32_t*>(counters_ptr);
    uint8_t* region = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(region_base));
    uint8_t* ctrl = region + ctrl_off;
    const uint8_t* local_in_bytes = static_cast<const uint8_t*>(local_in_bf16);
    uint8_t* out_sliced_bytes = static_cast<uint8_t*>(out_sliced_bf16);
    const int64_t peer_stride = static_cast<int64_t>(slots) * slot_bytes;
    const uint32_t epoch = u_counters[0];

    for (int t = 0; t < num_tiles; ++t) {
        const uint32_t seq = epoch + 1u + static_cast<uint32_t>(t);
        const int64_t slot = static_cast<int64_t>(seq & 1u);
        uint8_t* send_slot = region + send_off + slot * slot_bytes;
        const int t_row_off = t * tile_rows;
        const int rem_rows = m_shard - t_row_off;
        const int v_rows = (rem_rows < tile_rows) ? rem_rows : tile_rows;
        const int v_packs = v_rows * col_shard_packs;

        for (int cta = 0; cta < kGrid; ++cta) {
            for (int tid = 0; tid < kThreads; ++tid) {
                const int idx0 = cta * kThreads + tid;
                for (int p_idx = idx0; p_idx < v_packs; p_idx += kStride) {
                    const int r_loc = p_idx / col_shard_packs;
                    const int c_pack = p_idx - r_loc * col_shard_packs;
                    const int in_row = t_row_off + r_loc;
                    const int64_t dst_off = static_cast<int64_t>(p_idx) * 16ll;
                    for (int step = 1; step < world; ++step) {
                        int dest_r = rank + step;
                        if (dest_r >= world) dest_r -= world;
                        const int64_t src_pack_idx =
                            static_cast<int64_t>(in_row) * full_row_packs
                            + static_cast<int64_t>(dest_r) * col_shard_packs
                            + c_pack;
                        std::memcpy(
                            send_slot + static_cast<int64_t>(dest_r) * static_cast<int64_t>(chunk_bytes) + dst_off,
                            local_in_bytes + src_pack_idx * 16ll,
                            sizeof(roce_pack)
                        );
                    }
                }
            }
            uint32_t prior = host_atomic_inc_mod_u32(
                &u_counters[stage_idx],
                static_cast<uint32_t>(kGrid - 1)
            );
            if (prior == static_cast<uint32_t>(kGrid - 1)) {
                host_ring_doorbell_word_sim(
                    ctrl,
                    chunk_bytes | kRoceModeExchange,
                    seq,
                    single_lane_max_bytes,
                    &u_counters[rung_idx]
                );
            }
        }

        // Local self-slice copy (`dest_r == rank`) overlapped with RDMA transfer:
        for (int p_idx = 0; p_idx < v_packs; ++p_idx) {
            const int r_loc = p_idx / col_shard_packs;
            const int c_pack = p_idx - r_loc * col_shard_packs;
            const int in_row = t_row_off + r_loc;
            const int g_row_self = rank * m_shard + in_row;
            if (g_row_self < num_tokens) {
                const int64_t src_pack_idx =
                    static_cast<int64_t>(in_row) * full_row_packs
                    + static_cast<int64_t>(rank) * col_shard_packs
                    + c_pack;
                const int64_t dst_pack_idx =
                    static_cast<int64_t>(g_row_self) * col_shard_packs + c_pack;
                std::memcpy(
                    out_sliced_bytes + dst_pack_idx * 16ll,
                    local_in_bytes + src_pack_idx * 16ll,
                    sizeof(roce_pack)
                );
            }
        }

        const int rc = host_wait_flags_with_ctrl_sim(
            u_counters, region, flag_off, ctrl_off, seq, chunk_bytes,
            rung_idx, world, rank, lanes, neighbor_lanes, ring4,
            single_lane_max_bytes, slots, flag_stride
        );
        if (rc != 0) {
            return rc;
        }
        u_counters[arrival_idx] = seq;

        const uint8_t* recv_slot_base = region + recv_off + slot * slot_bytes;
        for (int p_idx = 0; p_idx < v_packs; ++p_idx) {
            const int r_loc = p_idx / col_shard_packs;
            const int c_pack = p_idx - r_loc * col_shard_packs;
            const int in_row = t_row_off + r_loc;
            const int64_t rx_off = static_cast<int64_t>(p_idx) * 16ll;
            for (int step = 1; step < world; ++step) {
                int src_r = rank + step;
                if (src_r >= world) src_r -= world;
                const int g_row = src_r * m_shard + in_row;
                if (g_row < num_tokens) {
                    const int64_t dst_pack_idx =
                        static_cast<int64_t>(g_row) * col_shard_packs + c_pack;
                    std::memcpy(
                        out_sliced_bytes + dst_pack_idx * 16ll,
                        recv_slot_base + static_cast<int64_t>(src_r) * peer_stride + rx_off,
                        sizeof(roce_pack)
                    );
                }
            }
        }
    }

    for (int cta = 0; cta < kGrid; ++cta) {
        uint32_t prior = host_atomic_inc_mod_u32(
            &u_counters[tail_idx],
            static_cast<uint32_t>(kGrid - 1)
        );
        if (prior == static_cast<uint32_t>(kGrid - 1)) {
            u_counters[0] = epoch + static_cast<uint32_t>(num_tiles);
        }
    }
    return 0;
}

namespace {

struct FrwrSimProxyCluster {
    int world = 0;
    uint8_t* regions[8] = {};
    int64_t recv_off = 0;
    int64_t flag_off = 0;
    int64_t send_off = 0;
    int64_t ctrl_off = 0;
    int64_t slot_bytes = 0;
    int single_lane_max_bytes = 0;
    int ring4 = 0;
    int lanes = 0;
    int neighbor_lanes = 0;
    int slots = 0;
    int flag_stride = 0;
    std::atomic<bool> running{true};
    std::atomic<int> failed_code{0};
    std::atomic<int64_t> ops_posted[8];
    std::atomic<int64_t> bytes_posted[8];
    std::thread workers[8];

    FrwrSimProxyCluster() {
        for (int i = 0; i < 8; ++i) {
            ops_posted[i].store(0, std::memory_order_relaxed);
            bytes_posted[i].store(0, std::memory_order_relaxed);
        }
    }
};

inline void frwr_sim_proxy_worker_loop(FrwrSimProxyCluster* ctx, int r) {
    uint32_t* ctrl_r = reinterpret_cast<uint32_t*>(ctx->regions[r] + ctx->ctrl_off);
    uint32_t last_seq = __atomic_load_n(&ctrl_r[0], __ATOMIC_ACQUIRE);
    while (ctx->running.load(std::memory_order_relaxed)) {
        const uint32_t seq = __atomic_load_n(&ctrl_r[0], __ATOMIC_ACQUIRE);
        if (seq == last_seq) {
            std::this_thread::yield();
            continue;
        }
        uint32_t pending = seq - last_seq;
        if (pending > static_cast<uint32_t>(ctx->slots)) {
            ctx->failed_code.store(-30, std::memory_order_release);
            ctx->running.store(false, std::memory_order_release);
            return;
        }
        for (uint32_t s = last_seq + 1u; pending > 0u; ++s, --pending) {
            const uint32_t raw_nbytes = __atomic_load_n(&ctrl_r[4u + (s & 1u)], __ATOMIC_RELAXED);
            const bool exchange = (raw_nbytes & kRoceModeExchange) != 0u;
            const bool single_lane = (raw_nbytes & kRoceModeSingleLane) != 0u;
            const uint32_t nbytes = raw_nbytes & ~(kRoceModeExchange | kRoceModeSingleLane);
            const int64_t req_bytes = exchange
                ? (static_cast<int64_t>(ctx->world) * static_cast<int64_t>(nbytes))
                : static_cast<int64_t>(nbytes);
            if (nbytes == 0u || (nbytes & 15u) != 0u || req_bytes > ctx->slot_bytes) {
                ctx->failed_code.store(-31, std::memory_order_release);
                ctx->running.store(false, std::memory_order_release);
                return;
            }
            const int64_t slot = static_cast<int64_t>(s & 1u);
            const uint8_t* send_base = ctx->regions[r] + ctx->send_off + slot * ctx->slot_bytes;
            for (int step = 1; step < ctx->world; ++step) {
                int peer = r + step;
                if (peer >= ctx->world) peer -= ctx->world;
                const uint8_t* src_ptr = send_base + (
                    exchange ? (static_cast<int64_t>(peer) * static_cast<int64_t>(nbytes)) : 0ll
                );
                uint8_t* dst_ptr =
                    ctx->regions[peer] + ctx->recv_off
                    + (static_cast<int64_t>(r) * ctx->slots + slot) * ctx->slot_bytes;
                std::memcpy(dst_ptr, src_ptr, static_cast<size_t>(nbytes));
                ctx->bytes_posted[r].fetch_add(static_cast<int64_t>(nbytes), std::memory_order_relaxed);

                for (int hca = 0; hca < ctx->lanes; ++hca) {
                    bool active = true;
                    if (ctx->neighbor_lanes != ctx->lanes) {
                        active = active && ((r == (peer + 2) % ctx->world) || (hca < ctx->neighbor_lanes));
                    }
                    if (single_lane) {
                        if (ctx->ring4 != 0) {
                            active = active && (hca < ((r == (peer + 2) % ctx->world) ? 2 : 1));
                        } else {
                            active = active && (hca == 0);
                        }
                    }
                    if (active) {
                        uint32_t* flag_word = reinterpret_cast<uint32_t*>(
                            ctx->regions[peer] + ctx->flag_off +
                            (((static_cast<int64_t>(r) * ctx->slots + slot) * ctx->lanes + hca) * ctx->flag_stride)
                        );
                        __atomic_store_n(flag_word, s, __ATOMIC_RELEASE);
                    }
                }
            }
            ctx->ops_posted[r].fetch_add(1, std::memory_order_relaxed);
            last_seq = s;
        }
    }
}

}  // namespace

extern "C" void* frwr_sim_proxy_create(
    int world,
    const uint64_t* region_bases,
    int64_t recv_off,
    int64_t flag_off,
    int64_t send_off,
    int64_t ctrl_off,
    int64_t slot_bytes,
    int single_lane_max_bytes,
    int ring4,
    int lanes,
    int neighbor_lanes,
    int slots,
    int flag_stride
) {
    if (world <= 1 || world > 8 || region_bases == nullptr || slot_bytes <= 0 || slots < 2 || lanes < 1) {
        return nullptr;
    }
    auto* ctx = new FrwrSimProxyCluster();
    ctx->world = world;
    for (int r = 0; r < world; ++r) {
        ctx->regions[r] = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(region_bases[r]));
        if (ctx->regions[r] == nullptr) {
            delete ctx;
            return nullptr;
        }
    }
    ctx->recv_off = recv_off;
    ctx->flag_off = flag_off;
    ctx->send_off = send_off;
    ctx->ctrl_off = ctrl_off;
    ctx->slot_bytes = slot_bytes;
    ctx->single_lane_max_bytes = single_lane_max_bytes;
    ctx->ring4 = ring4;
    ctx->lanes = lanes;
    ctx->neighbor_lanes = neighbor_lanes;
    ctx->slots = slots;
    ctx->flag_stride = flag_stride;
    for (int r = 0; r < world; ++r) {
        ctx->workers[r] = std::thread(frwr_sim_proxy_worker_loop, ctx, r);
    }
    return ctx;
}

extern "C" int frwr_sim_proxy_failed(void* cluster_ptr) {
    if (cluster_ptr == nullptr) {
        return -1;
    }
    auto* ctx = static_cast<FrwrSimProxyCluster*>(cluster_ptr);
    return ctx->failed_code.load(std::memory_order_acquire);
}

extern "C" int64_t frwr_sim_proxy_ops_posted(void* cluster_ptr, int rank) {
    if (cluster_ptr == nullptr || rank < 0 || rank >= 8) {
        return -1;
    }
    auto* ctx = static_cast<FrwrSimProxyCluster*>(cluster_ptr);
    return ctx->ops_posted[rank].load(std::memory_order_relaxed);
}

extern "C" int64_t frwr_sim_proxy_bytes_posted(void* cluster_ptr, int rank) {
    if (cluster_ptr == nullptr || rank < 0 || rank >= 8) {
        return -1;
    }
    auto* ctx = static_cast<FrwrSimProxyCluster*>(cluster_ptr);
    return ctx->bytes_posted[rank].load(std::memory_order_relaxed);
}

extern "C" void frwr_sim_proxy_destroy(void* cluster_ptr) {
    if (cluster_ptr == nullptr) {
        return;
    }
    auto* ctx = static_cast<FrwrSimProxyCluster*>(cluster_ptr);
    ctx->running.store(false, std::memory_order_release);
    for (int r = 0; r < ctx->world; ++r) {
        if (ctx->workers[r].joinable()) {
            ctx->workers[r].join();
        }
    }
    delete ctx;
}

extern "C" int frwr_local_wideresidual_h5632_launch(
    const void* streams_f32,
    const void* update_bf16,
    const void* extra_update_bf16,
    const void* write_logit_f32,
    const void* retention_logit_f32,
    float max_forget,
    const void* read_logit1_f32,
    const void* weight1_bf16,
    float eps1,
    int store_normed1,
    const void* read_logit2_f32,
    const void* weight2_bf16,
    float eps2,
    int read2,
    int store_normed2,
    void* new_streams_f32,
    void* norm_out1_bf16,
    void* norm_out2_bf16,
    int M,
    int enable_pdl,
    void* stream,
    int64_t pin_streams_bytes
) {
    (void)enable_pdl;
    (void)stream;
    constexpr int kHidden = 5632;
    constexpr int kNumPacks = kHidden >> 3;  // 704
    if (streams_f32 == nullptr || M <= 0) {
        return -2;
    }
    const bool has_update = (update_bf16 != nullptr);
    const bool has_extra = (extra_update_bf16 != nullptr);
    const bool has_read2 = (read2 != 0 && read_logit2_f32 != nullptr && weight2_bf16 != nullptr);
    if (!has_update && has_extra) {
        return -2;
    }
    if (has_update && (write_logit_f32 == nullptr || retention_logit_f32 == nullptr || new_streams_f32 == nullptr)) {
        return -2;
    }
    if (store_normed1 != 0 && (read_logit1_f32 == nullptr || weight1_bf16 == nullptr || norm_out1_bf16 == nullptr)) {
        return -2;
    }
    if (has_read2 && store_normed2 != 0 && norm_out2_bf16 == nullptr) {
        return -2;
    }

    void* pin_base = (new_streams_f32 != nullptr) ? new_streams_f32 : const_cast<void*>(streams_f32);
    if (pin_streams_bytes > 0 && pin_base != nullptr) {
        const int64_t clamped = static_cast<int64_t>(
            std::min<size_t>(static_cast<size_t>(pin_streams_bytes), kHostMaxPersistingL2Bytes)
        );
        g_host_last_pin_base_ptr.store(reinterpret_cast<uintptr_t>(pin_base), std::memory_order_relaxed);
        g_host_last_pin_bytes.store(clamped, std::memory_order_relaxed);
        if (has_update) {
            g_host_cons_pin_count.fetch_add(1, std::memory_order_relaxed);
        } else {
            g_host_copy_pin_count.fetch_add(1, std::memory_order_relaxed);
        }
    }

    const float* s_in = static_cast<const float*>(streams_f32);
    float* s_out = static_cast<float*>(new_streams_f32);
    const uint8_t* upd_bytes = static_cast<const uint8_t*>(update_bf16);
    const uint8_t* ext_bytes = static_cast<const uint8_t*>(extra_update_bf16);
    const float* wl = static_cast<const float*>(write_logit_f32);
    const float* rl = static_cast<const float*>(retention_logit_f32);
    const float* rd1 = static_cast<const float*>(read_logit1_f32);
    const float* rd2 = static_cast<const float*>(read_logit2_f32);
    const uint8_t* g1_bytes = static_cast<const uint8_t*>(weight1_bf16);
    const uint8_t* g2_bytes = static_cast<const uint8_t*>(weight2_bf16);
    uint8_t* out1_bytes = static_cast<uint8_t*>(norm_out1_bf16);
    uint8_t* out2_bytes = static_cast<uint8_t*>(norm_out2_bf16);

    float coeff[12] = {};
    for (int s = 0; s < 3; ++s) {
        if (has_update) {
            coeff[0 + s] = host_sigmoid_exact_f32(wl[s]) * 2.0f;
            coeff[3 + s] = std::fma(host_sigmoid_exact_f32(-rl[s]), -max_forget, 1.0f);
        }
        coeff[6 + s] = (rd1 != nullptr) ? host_sigmoid_exact_f32(rd1[s]) : 0.0f;
        coeff[9 + s] = has_read2 ? host_sigmoid_exact_f32(rd2[s]) : 0.0f;
    }
    const bool do_read1 = (store_normed1 != 0 && rd1 != nullptr && g1_bytes != nullptr && out1_bytes != nullptr);

    for (int token = 0; token < M; ++token) {
        float row_x1[kHidden];
        float row_x2[kHidden];
        for (int p = 0; p < kNumPacks; ++p) {
            const int64_t col = static_cast<int64_t>(p) * 8ll;
            const int64_t row_pack_byte_off = (static_cast<int64_t>(token) * kHidden + col) * 2ll;
            const int64_t base0 = (static_cast<int64_t>(token) * 3ll + 0ll) * kHidden + col;
            const int64_t base1 = (static_cast<int64_t>(token) * 3ll + 1ll) * kHidden + col;
            const int64_t base2 = (static_cast<int64_t>(token) * 3ll + 2ll) * kHidden + col;

            // Load 24 FP32 elements into local registers BEFORE writing `s_out` (100% in-place safe):
            float s0_loc[8], s1_loc[8], s2_loc[8];
            std::memcpy(s0_loc, s_in + base0, 8 * sizeof(float));
            std::memcpy(s1_loc, s_in + base1, 8 * sizeof(float));
            std::memcpy(s2_loc, s_in + base2, 8 * sizeof(float));

            if (has_update) {
                roce_pack upd_p{};
                std::memcpy(&upd_p, upd_bytes + row_pack_byte_off, sizeof(roce_pack));
                float upd[8];
                for (int w = 0; w < 4; ++w) {
                    host_unpack_bf16x2(upd_p.w[w], upd[2 * w], upd[2 * w + 1]);
                }
                if (has_extra) {
                    roce_pack ext_p{};
                    std::memcpy(&ext_p, ext_bytes + row_pack_byte_off, sizeof(roce_pack));
                    for (int w = 0; w < 4; ++w) {
                        float elo = 0.0f, ehi = 0.0f;
                        host_unpack_bf16x2(ext_p.w[w], elo, ehi);
                        upd[2 * w] = upd[2 * w] + elo;
                        upd[2 * w + 1] = upd[2 * w + 1] + ehi;
                    }
                }
                for (int i = 0; i < 8; ++i) {
                    s0_loc[i] = std::fma(upd[i], coeff[0], s0_loc[i] * coeff[3]);
                    s1_loc[i] = std::fma(upd[i], coeff[1], s1_loc[i] * coeff[4]);
                    s2_loc[i] = std::fma(upd[i], coeff[2], s2_loc[i] * coeff[5]);
                }
                std::memcpy(s_out + base0, s0_loc, 8 * sizeof(float));
                std::memcpy(s_out + base1, s1_loc, 8 * sizeof(float));
                std::memcpy(s_out + base2, s2_loc, 8 * sizeof(float));
            } else if (s_out != nullptr && s_out != s_in) {
                std::memcpy(s_out + base0, s0_loc, 8 * sizeof(float));
                std::memcpy(s_out + base1, s1_loc, 8 * sizeof(float));
                std::memcpy(s_out + base2, s2_loc, 8 * sizeof(float));
            }

            if (do_read1 || has_read2) {
                for (int i = 0; i < 8; ++i) {
                    float m1 = std::fma(coeff[6], s0_loc[i], 0.0f);
                    m1 = std::fma(coeff[7], s1_loc[i], m1);
                    m1 = std::fma(coeff[8], s2_loc[i], m1);
                    row_x1[col + i] = host_round_f32_to_bf16_f32(m1);

                    if (has_read2) {
                        float m2 = std::fma(coeff[9], s0_loc[i], 0.0f);
                        m2 = std::fma(coeff[10], s1_loc[i], m2);
                        m2 = std::fma(coeff[11], s2_loc[i], m2);
                        row_x2[col + i] = host_round_f32_to_bf16_f32(m2);
                    }
                }
            }
        }

        if (do_read1) {
            const float sum1 = host_butterfly_rmsnorm_h5632_sum_sq(row_x1);
            const float inv1 = 1.0f / std::sqrt((sum1 / static_cast<float>(kHidden)) + eps1);
            for (int p = 0; p < kNumPacks; ++p) {
                const int64_t col = static_cast<int64_t>(p) * 8ll;
                const int64_t row_pack_byte_off = (static_cast<int64_t>(token) * kHidden + col) * 2ll;
                roce_pack g1_p{};
                std::memcpy(&g1_p, g1_bytes + col * 2ll, sizeof(roce_pack));
                roce_pack o1_p{};
                for (int w = 0; w < 4; ++w) {
                    float glo = 0.0f, ghi = 0.0f;
                    host_unpack_bf16x2(g1_p.w[w], glo, ghi);
                    const float y0 = (row_x1[col + 2 * w] * inv1) * glo;
                    const float y1 = (row_x1[col + 2 * w + 1] * inv1) * ghi;
                    o1_p.w[w] = host_pack_f32x2_to_bf16x2(y0, y1);
                }
                std::memcpy(out1_bytes + row_pack_byte_off, &o1_p, sizeof(roce_pack));
            }
        }

        if (has_read2 && store_normed2 != 0 && out2_bytes != nullptr) {
            const float sum2 = host_butterfly_rmsnorm_h5632_sum_sq(row_x2);
            const float inv2 = 1.0f / std::sqrt((sum2 / static_cast<float>(kHidden)) + eps2);
            for (int p = 0; p < kNumPacks; ++p) {
                const int64_t col = static_cast<int64_t>(p) * 8ll;
                const int64_t row_pack_byte_off = (static_cast<int64_t>(token) * kHidden + col) * 2ll;
                roce_pack g2_p{};
                std::memcpy(&g2_p, g2_bytes + col * 2ll, sizeof(roce_pack));
                roce_pack o2_p{};
                for (int w = 0; w < 4; ++w) {
                    float glo = 0.0f, ghi = 0.0f;
                    host_unpack_bf16x2(g2_p.w[w], glo, ghi);
                    const float y0 = (row_x2[col + 2 * w] * inv2) * glo;
                    const float y1 = (row_x2[col + 2 * w + 1] * inv2) * ghi;
                    o2_p.w[w] = host_pack_f32x2_to_bf16x2(y0, y1);
                }
                std::memcpy(out2_bytes + row_pack_byte_off, &o2_p, sizeof(roce_pack));
            }
        }
    }
    return 0;
}

extern "C" int trunk_roce_seed_wideresidual_h5632_consumer_launch(
    void* counters_ptr,
    uint64_t region_base,
    int64_t recv_off,
    int64_t flag_off,
    int64_t send_off,
    int64_t ctrl_off,
    int64_t slot_bytes,
    int tail_idx,
    int rung_idx,
    int arrival_idx,
    int poller_idx,
    int rank,
    int world,
    int single_lane_max_bytes,
    int ring4,
    int lanes,
    int neighbor_lanes,
    int slots,
    int flag_stride,
    const void* read_logit1_f32,
    const void* weight1_bf16,
    float eps1,
    int store_normed1,
    const void* read_logit2_f32,
    const void* weight2_bf16,
    float eps2,
    int read2,
    int store_normed2,
    void* streams_out_f32,
    void* norm_out1_bf16,
    void* norm_out2_bf16,
    int M,
    int enable_pdl,
    void* stream,
    int64_t pin_streams_bytes
) {
    (void)enable_pdl;
    (void)stream;
    constexpr int kHidden = 5632;
    constexpr int kNumPacks = kHidden >> 3;  // 704
    if (
        counters_ptr == nullptr
        || read_logit1_f32 == nullptr
        || weight1_bf16 == nullptr
        || streams_out_f32 == nullptr
        || (store_normed1 != 0 && norm_out1_bf16 == nullptr)
        || M <= 0
        || world <= 1
        || world > 8
        || rank < 0
        || rank >= world
    ) {
        return -2;
    }
    const bool has_read2 = (read2 != 0 && read_logit2_f32 != nullptr && weight2_bf16 != nullptr);
    if (has_read2 && store_normed2 != 0 && norm_out2_bf16 == nullptr) {
        return -2;
    }
    const int64_t nbytes64 = static_cast<int64_t>(M) * kHidden * 2ll;
    if (slot_bytes <= 0 || nbytes64 > slot_bytes || nbytes64 > 0x7FFFFFFFll) {
        return -2;
    }

    uint32_t* u_counters = static_cast<uint32_t*>(counters_ptr);
    uint8_t* region = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(region_base));
    const uint32_t seq = u_counters[0] + 1u;
    const int64_t slot = static_cast<int64_t>(seq & 1u);
    const uint32_t nbytes = static_cast<uint32_t>(nbytes64);

    const int rc = host_wait_flags_with_ctrl_sim(
        u_counters,
        region,
        flag_off,
        ctrl_off,
        seq,
        nbytes,
        rung_idx,
        world,
        rank,
        lanes,
        neighbor_lanes,
        ring4,
        single_lane_max_bytes,
        slots,
        flag_stride
    );
    if (rc != 0) {
        return rc;
    }

    if (pin_streams_bytes > 0) {
        const int64_t clamped = static_cast<int64_t>(
            std::min<size_t>(static_cast<size_t>(pin_streams_bytes), kHostMaxPersistingL2Bytes)
        );
        g_host_last_pin_base_ptr.store(
            reinterpret_cast<uintptr_t>(streams_out_f32),
            std::memory_order_relaxed
        );
        g_host_last_pin_bytes.store(clamped, std::memory_order_relaxed);
        g_host_copy_pin_count.fetch_add(1, std::memory_order_relaxed);
    }

    const uint8_t* send_slot_ptr = region + send_off + slot * slot_bytes;
    const uint8_t* recv_slot_base = region + recv_off + slot * slot_bytes;
    const int64_t peer_stride = static_cast<int64_t>(slots) * slot_bytes;
    const float* rd1 = static_cast<const float*>(read_logit1_f32);
    const float* rd2 = static_cast<const float*>(read_logit2_f32);
    const uint8_t* g1_bytes = static_cast<const uint8_t*>(weight1_bf16);
    const uint8_t* g2_bytes = static_cast<const uint8_t*>(weight2_bf16);
    float* s_out = static_cast<float*>(streams_out_f32);
    uint8_t* out1_bytes = static_cast<uint8_t*>(norm_out1_bf16);
    uint8_t* out2_bytes = static_cast<uint8_t*>(norm_out2_bf16);

    float coeff[6] = {};
    for (int s = 0; s < 3; ++s) {
        coeff[0 + s] = host_sigmoid_exact_f32(rd1[s]);
        coeff[3 + s] = has_read2 ? host_sigmoid_exact_f32(rd2[s]) : 0.0f;
    }

    for (int token = 0; token < M; ++token) {
        if (M > 1) {
            uint32_t prior = host_atomic_inc_mod_u32(
                &u_counters[poller_idx],
                static_cast<uint32_t>(M - 1)
            );
            if (prior == 0u) {
                u_counters[arrival_idx] = seq;
            }
        }

        float row_x1[kHidden];
        float row_x2[kHidden];
        for (int p = 0; p < kNumPacks; ++p) {
            const int64_t col = static_cast<int64_t>(p) * 8ll;
            const int64_t row_pack_byte_off = (static_cast<int64_t>(token) * kHidden + col) * 2ll;
            const roce_pack red_p = host_reduce_pack_bf16_packed(
                send_slot_ptr,
                recv_slot_base,
                peer_stride,
                rank,
                world,
                row_pack_byte_off
            );
            float h_f32[8];
            for (int w = 0; w < 4; ++w) {
                host_unpack_bf16x2(red_p.w[w], h_f32[2 * w], h_f32[2 * w + 1]);
            }

            const int64_t base0 = (static_cast<int64_t>(token) * 3ll + 0ll) * kHidden + col;
            const int64_t base1 = (static_cast<int64_t>(token) * 3ll + 1ll) * kHidden + col;
            const int64_t base2 = (static_cast<int64_t>(token) * 3ll + 2ll) * kHidden + col;
            std::memcpy(s_out + base0, h_f32, 8 * sizeof(float));
            std::memcpy(s_out + base1, h_f32, 8 * sizeof(float));
            std::memcpy(s_out + base2, h_f32, 8 * sizeof(float));

            for (int i = 0; i < 8; ++i) {
                const float hv = h_f32[i];
                float m1 = std::fma(coeff[0], hv, 0.0f);
                m1 = std::fma(coeff[1], hv, m1);
                m1 = std::fma(coeff[2], hv, m1);
                row_x1[col + i] = host_round_f32_to_bf16_f32(m1);

                if (has_read2) {
                    float m2 = std::fma(coeff[3], hv, 0.0f);
                    m2 = std::fma(coeff[4], hv, m2);
                    m2 = std::fma(coeff[5], hv, m2);
                    row_x2[col + i] = host_round_f32_to_bf16_f32(m2);
                }
            }
        }

        const float sum1 = host_butterfly_rmsnorm_h5632_sum_sq(row_x1);
        const float inv1 = 1.0f / std::sqrt((sum1 / static_cast<float>(kHidden)) + eps1);
        if (store_normed1 != 0 && out1_bytes != nullptr) {
            for (int p = 0; p < kNumPacks; ++p) {
                const int64_t col = static_cast<int64_t>(p) * 8ll;
                const int64_t row_pack_byte_off = (static_cast<int64_t>(token) * kHidden + col) * 2ll;
                roce_pack g1_p{};
                std::memcpy(&g1_p, g1_bytes + col * 2ll, sizeof(roce_pack));
                roce_pack o1_p{};
                for (int w = 0; w < 4; ++w) {
                    float glo = 0.0f, ghi = 0.0f;
                    host_unpack_bf16x2(g1_p.w[w], glo, ghi);
                    const float y0 = (row_x1[col + 2 * w] * inv1) * glo;
                    const float y1 = (row_x1[col + 2 * w + 1] * inv1) * ghi;
                    o1_p.w[w] = host_pack_f32x2_to_bf16x2(y0, y1);
                }
                std::memcpy(out1_bytes + row_pack_byte_off, &o1_p, sizeof(roce_pack));
            }
        }

        if (has_read2 && store_normed2 != 0 && out2_bytes != nullptr) {
            const float sum2 = host_butterfly_rmsnorm_h5632_sum_sq(row_x2);
            const float inv2 = 1.0f / std::sqrt((sum2 / static_cast<float>(kHidden)) + eps2);
            for (int p = 0; p < kNumPacks; ++p) {
                const int64_t col = static_cast<int64_t>(p) * 8ll;
                const int64_t row_pack_byte_off = (static_cast<int64_t>(token) * kHidden + col) * 2ll;
                roce_pack g2_p{};
                std::memcpy(&g2_p, g2_bytes + col * 2ll, sizeof(roce_pack));
                roce_pack o2_p{};
                for (int w = 0; w < 4; ++w) {
                    float glo = 0.0f, ghi = 0.0f;
                    host_unpack_bf16x2(g2_p.w[w], glo, ghi);
                    const float y0 = (row_x2[col + 2 * w] * inv2) * glo;
                    const float y1 = (row_x2[col + 2 * w + 1] * inv2) * ghi;
                    o2_p.w[w] = host_pack_f32x2_to_bf16x2(y0, y1);
                }
                std::memcpy(out2_bytes + row_pack_byte_off, &o2_p, sizeof(roce_pack));
            }
        }

        if (M <= 1) {
            u_counters[0] = seq;
        } else {
            uint32_t prior = host_atomic_inc_mod_u32(
                &u_counters[tail_idx],
                static_cast<uint32_t>(M - 1)
            );
            if (prior == static_cast<uint32_t>(M - 1)) {
                u_counters[0] = seq;
            }
        }
    }
    return 0;
}

extern "C" int trunk_roce_seed_wideresidual_h5632_launch(
    void* counters_ptr,
    uint64_t region_base,
    int64_t recv_off,
    int64_t flag_off,
    int64_t send_off,
    int64_t ctrl_off,
    int64_t slot_bytes,
    int stage_idx,
    int tail_idx,
    int rung_idx,
    int arrival_idx,
    int poller_idx,
    int rank,
    int world,
    int single_lane_max_bytes,
    int ring4,
    int lanes,
    int neighbor_lanes,
    int slots,
    int flag_stride,
    const void* input_ids,
    int ids_is_i64,
    const void* embed_weight_bf16,
    int64_t embed_num_rows,
    int64_t org_vocab_start,
    int64_t org_vocab_end,
    int64_t num_org_vocab_padding,
    int64_t added_vocab_start,
    int64_t added_vocab_end,
    const void* read_logit1_f32,
    const void* weight1_bf16,
    float eps1,
    int store_normed1,
    const void* read_logit2_f32,
    const void* weight2_bf16,
    float eps2,
    int read2,
    int store_normed2,
    void* streams_out_f32,
    void* norm_out1_bf16,
    void* norm_out2_bf16,
    int M,
    int enable_pdl,
    void* stream,
    int64_t pin_streams_bytes
) {
    constexpr int kHidden = 5632;
    const int rc_prod = mtp_vocab_embed_doorbell_producer_launch(
        counters_ptr,
        region_base,
        send_off,
        ctrl_off,
        slot_bytes,
        stage_idx,
        rung_idx,
        single_lane_max_bytes,
        input_ids,
        ids_is_i64,
        nullptr,
        0,
        0,
        embed_weight_bf16,
        embed_num_rows,
        org_vocab_start,
        org_vocab_end,
        num_org_vocab_padding,
        added_vocab_start,
        added_vocab_end,
        M,
        kHidden,
        enable_pdl,
        stream
    );
    if (rc_prod != 0) {
        return rc_prod;
    }
    return trunk_roce_seed_wideresidual_h5632_consumer_launch(
        counters_ptr,
        region_base,
        recv_off,
        flag_off,
        send_off,
        ctrl_off,
        slot_bytes,
        tail_idx,
        rung_idx,
        arrival_idx,
        poller_idx,
        rank,
        world,
        single_lane_max_bytes,
        ring4,
        lanes,
        neighbor_lanes,
        slots,
        flag_stride,
        read_logit1_f32,
        weight1_bf16,
        eps1,
        store_normed1,
        read_logit2_f32,
        weight2_bf16,
        eps2,
        read2,
        store_normed2,
        streams_out_f32,
        norm_out1_bf16,
        norm_out2_bf16,
        M,
        enable_pdl,
        stream,
        pin_streams_bytes
    );
}

#endif  // __CUDACC__
