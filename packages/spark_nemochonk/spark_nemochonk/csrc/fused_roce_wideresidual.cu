// SPDX-License-Identifier: Apache-2.0
// Fused SM121 `SparknetDirectHandle` one-shot RoCEv2 `all_reduce` + 3-stream FP32
// `WideResidual` write/read + dual `RMSNorm` for NemoChonk-Flash (`H = 5632`).
//
// Architecture & Attribution:
// - Direct RDMA staging, modulo-resetting arbitrary-grid doorbell/poller/tail
//   protocol (`SparknetDirectHandle`, `roce_doorbell_anygrid`, `roce_wait_peers_anygrid`,
//   `roce_tail_anygrid`, single-CTA `fence.acq_rel.sys`), and `0-ULP` rank-ordered
//   (`source = 0 .. world - 1`) FP32 reduction adapted from Christopher Owen's
//   `christopherowen/dgx-spark-networking` (`sparknet` v0.9.4+ patches 0001..0005,
//   Apache-2.0) and `christopherowen/spark-ds41f`.
// - Two-kernel SM121 Programmatic Dependent Launch (`cudaLaunchKernelEx` with
//   `cudaLaunchAttributeProgrammaticStreamSerialization` + `griddepcontrol`):
//   1. `roce_stage_doorbell_producer_kernel` (`<= 48` CTAs = 1 wave) stages `[M, H]`
//      BF16 partials into SparkNet's L2-cached UMA `send[seq & 1]` slot, rings the
//      ConnectX-7 proxy doorbell (`ctrl[0] = seq`), and triggers PDL dependents.
//   2. `fused_roce_wideresidual_consumer_kernel` (`M` CTAs, `704` threads = `22` warps
//      at `__launch_bounds__(704, 1)` -> up to `92` registers/thread = `0` local/stack
//      register spills across `48` SMs for `H = 5632`) preloads cold `[M, 3 * H]` FP32
//      `residual_streams`, `gamma1`,
//      `gamma2`, `extra_update`, and dynamic stream logits BEFORE `griddepcontrol.wait`
//      so DRAM reads overlap with the `~18 us` ConnectX-7 200 GbE RDMA wire flight.
// - SM121 PDL Coherent Global Load Invariant (Credit: Christopher Owen,
//   `2026-12-28-early-constant-reads`): CUDA's PTX memory model does NOT invalidate
//   the non-coherent constant/RO cache (`LDG.E.CONSTANT` / `ld.global.nc`) at
//   `griddepcontrol.wait`. Every dynamic buffer read before or across `pdl_wait()`
//   (`streams_in`, `extra_update`, `write_logit`, `retention_logit`, `read_logit1`,
//   `read_logit2`, and `update`) therefore omits `__restrict__` and issues explicit
//   coherent `ld.global.*` inline PTX so 92-sublayer in-place CUDA-Graph replays never
//   observe stale constant-cache lines.
//
// Build:
//   nvcc -O3 -arch=sm_121 -std=c++17 -shared -Xcompiler -fPIC -cudart shared \
//     fused_roce_wideresidual.cu -o /opt/spark-nemochonk/libfused_roce_wideresidual.so

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cuda_runtime.h>

namespace {

constexpr uint32_t kRoceModeExchange = 0x80000000u;
constexpr uint32_t kRoceModeSingleLane = 0x40000000u;
constexpr int kRoceCtrlTimeoutUs = 28;
constexpr int kRoceCtrlWaitedUs = 32;

struct roce_pack {
    uint32_t w[4];
};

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

// Strict `0-ULP` rank-ordered (`source = 0 .. world - 1`) FP32 sum with single BF16 RNE
// round matching `SparknetOneShotAllReduce` (`roce_reduce_pack_bf16`).
__device__ __forceinline__ void roce_reduce_pack_bf16_rt(
    const uint8_t* send_slot_ptr,
    const uint8_t* recv_slot_base,
    int64_t peer_stride,
    int rank,
    int world,
    int64_t byte_off,
    float (&out_f32)[8]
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
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        uint32_t packed = roce_pack_f32x2_to_bf16x2(acc[2 * w], acc[2 * w + 1]);
        roce_unpack_bf16x2(packed, out_f32[2 * w], out_f32[2 * w + 1]);
    }
}

__device__ __forceinline__ float sigmoid_exact_f32(float z) {
    // IEEE-754 double-precision exp -> binary32 round guarantees 0-ULP platform parity.
    return static_cast<float>(1.0 / (1.0 + exp(-static_cast<double>(z))));
}

// Kernel 1 (Primary PDL Producer): 1-wave (`<= 48` CTAs) staging into `send[seq & 1]` + doorbell.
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

    // -----------------------------------------------------------------------
    // Phase 0 (PDL Overlap Window): Preload cold FP32 `residual_streams`,
    // `RMSNorm` weights, `extra_update`, and dynamic stream logits into registers
    // BEFORE `pdl_wait()` using explicit coherent `ld.global` PTX so `nvcc -O3`
    // never emits stale `LDG.E.CONSTANT` (`ld.global.nc`) across PDL boundaries.
    // -----------------------------------------------------------------------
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

    // -----------------------------------------------------------------------
    // Phase 1: Wait for producer doorbell & peer RDMA arrival flags.
    // -----------------------------------------------------------------------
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

    // -----------------------------------------------------------------------
    // Phase 2: Exact 0-ULP rank-ordered (`0..world-1`) FP32 all-reduce.
    // -----------------------------------------------------------------------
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

    // -----------------------------------------------------------------------
    // Phase 3: 3-stream FP32 WideResidual write + 1 or 2 stream readouts.
    // -----------------------------------------------------------------------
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

    // Store updated FP32 residual streams via coherent 128-bit `st.global.v4.f32` stores.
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

    // -----------------------------------------------------------------------
    // Phase 4: Exact 22-warp RMSNorm reduction + SparkNet epoch release.
    // -----------------------------------------------------------------------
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

    // All threads in this CTA have finished reading `send[slot]` and `recv[peer, slot]`:
    // advance the SparkNet epoch counter cleanly on the shared barrier!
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

}  // namespace

extern "C" int frwr_abi_version() {
    return 1;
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
    if (M <= 0 || H <= 0 || (H & 7) != 0 || H > 8192 || world <= 1 || world > 8) {
        return -2;
    }
#ifdef CUDART_VERSION
    {
        // Pin SMEM carveout = 100 across producer & consumer kernels so SM121 never
        // drains SMs to reconfigure L1/SMEM partitions across 92 PDL transitions/token.
        static std::atomic<uint64_t> s_roce_carveout_mask{0ULL};
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) {
            const uint64_t dev_bit = 1ULL << static_cast<unsigned>(dev);
            if ((s_roce_carveout_mask.load(std::memory_order_relaxed) & dev_bit) == 0ULL) {
                (void)cudaFuncSetAttribute(
                    roce_stage_doorbell_producer_kernel,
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
                (void)cudaGetLastError();
                s_roce_carveout_mask.fetch_or(dev_bit, std::memory_order_relaxed);
            }
        }
    }
#endif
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

    // 1. Launch Primary PDL Producer (`roce_stage_doorbell_producer_kernel`):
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
    cudaLaunchConfig_t cfg_cons = {};
    cfg_cons.gridDim = dim3(static_cast<unsigned int>(M), 1u, 1u);
    cfg_cons.blockDim = dim3(H == 5632 ? 704u : 256u, 1u, 1u);
    cfg_cons.dynamicSmemBytes = 0;
    cfg_cons.stream = st;
    if (enable_pdl != 0) {
        cfg_cons.attrs = &attr_pdl;
        cfg_cons.numAttrs = 1;
    }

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
