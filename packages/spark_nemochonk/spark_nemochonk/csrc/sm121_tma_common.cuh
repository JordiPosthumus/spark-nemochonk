// SPDX-License-Identifier: Apache-2.0
// Blackwell SM120 / SM121a (`-arch=sm_121a` GB10) 1D Hardware TMA (`cp.async.bulk`),
// `mbarrier` Transaction-Byte Synchronization, & Named Math-Warp Barrier Primitives.
//
// Architectural Notes & Memory-Ordering Invariants on SM120/SM121:
// 1. 1D `cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes` requires:
//    - 16-byte alignment on `smem_dst`, `gmem_src`, and `nbytes` (`nbytes % 16 == 0`).
//    - `mbar_smem` 8-byte aligned in CTA shared memory.
// 2. Whenever a producer warp writes generic-proxy shared-memory metadata (e.g.
//    `valid_mask` / `valid_flags`) alongside async-proxy TMA copies, it MUST execute
//    `tma_fence_acq_rel_cta(); __syncwarp();` BEFORE `mbarrier_arrive_u64(&mbar_full)`
//    because `mbarrier` does not implicitly fence generic-proxy `st.shared` writes
//    from non-arriving lanes.
// 3. Whenever consumer math warps finish generic-proxy `ld.shared` reads from a TMA
//    buffer before releasing `mbar_empty`, each consumer warp MUST execute
//    `tma_fence_view_async_shared(); __syncwarp();` BEFORE `lane == 0` calls
//    `mbarrier_arrive_u64(&mbar_empty)`, preventing `ptxas` from hoisting
//    `SYNCS.ARRIVE` ahead of in-flight `LDS` scoreboards.
// 4. Actual SM120+/SM121a PTX inline asm is guarded by:
//      `#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && defined(__NVCC__)`
//    so `nvcc -arch=sm_121a` emits real hardware 1D TMA + `mbarrier` + `bar.sync`,
//    while `-arch=sm_121` fallback or `clang++ -D__CUDACC__=1 -D__CUDA_ARCH__=1210`
//    offline M3 builds exercise an exact 64-bit `mbarrier` C++17 state-machine model.
// 5. `mbarrier.init` executes in the generic proxy.  Every initialized mbarrier
//    that will be completed by async-proxy TMA MUST be followed by
//    `fence.mbarrier_init.release.cluster;` before the CTA publishes it with a
//    barrier and any thread issues TMA.  Omitting it allows TMA to complete
//    against stale barrier state and can manifest as an indefinite MMA/TMA hang
//    (the zero-skip TMA MoE M=2048 BM=64 warmup hang on SM121).

#ifndef SPARK_NEMOCHONK_SM121_TMA_COMMON_CUH_
#define SPARK_NEMOCHONK_SM121_TMA_COMMON_CUH_

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && defined(__NVCC__)
#define SM121_TMA_HW_PTX 1
#else
#define SM121_TMA_HW_PTX 0
#endif

#ifdef __CUDACC__
#include <cuda_runtime.h>
#define SM121_TMA_HD __host__ __device__ __forceinline__
#define SM121_TMA_DEV __device__ __forceinline__
#else
#define SM121_TMA_HD inline
#define SM121_TMA_DEV inline
#endif

namespace spark_nemochonk_tma {

// ---------------------------------------------------------------------------
// Host C++17 64-bit `mbarrier` State-Machine Bit Layout (used when `SM121_TMA_HW_PTX == 0`)
//   bits [15: 0] : init_arrivals   (1..65535)
//   bits [31:16] : rem_arrivals    (0..65535)
//   bits [62:32] : rem_tx_bytes    (0..2^31-1 bytes remaining)
//   bit  [63]    : phase_parity    (0 or 1, flips when rem_arrivals == 0 && rem_tx_bytes == 0)
// ---------------------------------------------------------------------------

SM121_TMA_HD uint64_t host_mbar_pack(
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

SM121_TMA_HD void host_mbar_unpack(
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

SM121_TMA_HD void host_mbar_try_advance(uint64_t* mbar_smem) {
    uint32_t init_arr = 0u, rem_arr = 0u, rem_tx = 0u, parity = 0u;
    host_mbar_unpack(*mbar_smem, init_arr, rem_arr, rem_tx, parity);
    if (init_arr > 0u && rem_arr == 0u && rem_tx == 0u) {
        parity ^= 1u;
        rem_arr = init_arr;
        *mbar_smem = host_mbar_pack(init_arr, rem_arr, 0u, parity);
    }
}

#if SM121_TMA_HW_PTX
SM121_TMA_DEV uint32_t sm121_tma_smem_u32(const void* smem_ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
}
#endif

SM121_TMA_HD void mbarrier_init_u64(uint64_t* mbar_smem, uint32_t arrive_count) {
#if SM121_TMA_HW_PTX
    const uint32_t mbar_u32 = sm121_tma_smem_u32(mbar_smem);
    asm volatile(
        "mbarrier.init.shared::cta.b64 [%0], %1;\n"
        :: "r"(mbar_u32), "r"(arrive_count)
        : "memory"
    );
    // TMA is an async-proxy client of the mbarrier.  Without the proxy-init
    // fence, a TMA issued immediately after __syncthreads() can observe a
    // not-yet-initialized barrier and never complete (observed as an M=2048
    // MoE warmup hang on SM121).
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#else
    assert(mbar_smem != nullptr && arrive_count > 0u && arrive_count <= 0xFFFFu);
    *mbar_smem = host_mbar_pack(arrive_count, arrive_count, 0u, 0u);
#endif
}

SM121_TMA_HD void mbarrier_expect_tx_only(uint64_t* mbar_smem, uint32_t tx_bytes) {
#if SM121_TMA_HW_PTX
    const uint32_t mbar_u32 = sm121_tma_smem_u32(mbar_smem);
    asm volatile(
        "mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%0], %1;\n"
        :: "r"(mbar_u32), "r"(tx_bytes)
        : "memory"
    );
#else
    uint32_t init_arr = 0u, rem_arr = 0u, rem_tx = 0u, parity = 0u;
    host_mbar_unpack(*mbar_smem, init_arr, rem_arr, rem_tx, parity);
    rem_tx += tx_bytes;
    *mbar_smem = host_mbar_pack(init_arr, rem_arr, rem_tx, parity);
    host_mbar_try_advance(mbar_smem);
#endif
}

SM121_TMA_HD void mbarrier_arrive_u64(uint64_t* mbar_smem) {
#if SM121_TMA_HW_PTX
    const uint32_t mbar_u32 = sm121_tma_smem_u32(mbar_smem);
    asm volatile(
        "{\n\t"
        ".reg .b64 state;\n\t"
        "mbarrier.arrive.release.cta.shared::cta.b64 state, [%0];\n\t"
        "}\n"
        :: "r"(mbar_u32)
        : "memory"
    );
#else
    uint32_t init_arr = 0u, rem_arr = 0u, rem_tx = 0u, parity = 0u;
    host_mbar_unpack(*mbar_smem, init_arr, rem_arr, rem_tx, parity);
    assert(rem_arr > 0u && "mbarrier_arrive_u64 underflow");
    --rem_arr;
    *mbar_smem = host_mbar_pack(init_arr, rem_arr, rem_tx, parity);
    host_mbar_try_advance(mbar_smem);
#endif
}

SM121_TMA_HD void mbarrier_wait_parity(uint64_t* mbar_smem, uint32_t parity) {
#if SM121_TMA_HW_PTX
    const uint32_t mbar_u32 = sm121_tma_smem_u32(mbar_smem);
    const uint32_t par_bit = parity & 1u;
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "MBAR_WAIT_LOOP_%=:\n\t"
        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1, 0x989680;\n\t"
        "@!p bra MBAR_WAIT_LOOP_%=;\n\t"
        "}\n"
        :: "r"(mbar_u32), "r"(par_bit)
        : "memory"
    );
#else
    uint32_t init_arr = 0u, rem_arr = 0u, rem_tx = 0u, cur_parity = 0u;
    host_mbar_unpack(*mbar_smem, init_arr, rem_arr, rem_tx, cur_parity);
    assert(cur_parity != (parity & 1u) && "mbarrier_wait_parity deadlock in host simulation");
    (void)init_arr;
    (void)rem_arr;
    (void)rem_tx;
    (void)cur_parity;
#endif
}

SM121_TMA_HD void cp_async_bulk_g2s(
    void* smem_dst,
    const void* gmem_src,
    uint32_t nbytes,
    uint64_t* mbar_smem
) {
#if SM121_TMA_HW_PTX
    const uint32_t dst_u32 = sm121_tma_smem_u32(smem_dst);
    const uint32_t mbar_u32 = sm121_tma_smem_u32(mbar_smem);
    asm volatile(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
        :: "r"(dst_u32), "l"(gmem_src), "r"(nbytes), "r"(mbar_u32)
        : "memory"
    );
#else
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
#endif
}

SM121_TMA_HD void cp_async_bulk_g2s_evict_first(
    void* smem_dst,
    const void* gmem_src,
    uint32_t nbytes,
    uint64_t* mbar_smem
) {
#if SM121_TMA_HW_PTX
    const uint32_t dst_u32 = sm121_tma_smem_u32(smem_dst);
    const uint32_t mbar_u32 = sm121_tma_smem_u32(mbar_smem);
    uint64_t policy = 0ull;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    asm volatile(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
        :: "r"(dst_u32), "l"(gmem_src), "r"(nbytes), "r"(mbar_u32), "l"(policy)
        : "memory"
    );
#else
    cp_async_bulk_g2s(smem_dst, gmem_src, nbytes, mbar_smem);
#endif
}

SM121_TMA_HD void tma_fence_acq_rel_cta() {
#if SM121_TMA_HW_PTX
    asm volatile("fence.acq_rel.cta;\n" ::: "memory");
#endif
}

SM121_TMA_HD void tma_fence_view_async_shared() {
#if SM121_TMA_HW_PTX
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
}

SM121_TMA_HD void math_warps_sync_128() {
#if SM121_TMA_HW_PTX
    asm volatile("bar.sync 1, 128;\n" ::: "memory");
#endif
}

SM121_TMA_HD void math_warps_sync_256() {
#if SM121_TMA_HW_PTX
    asm volatile("bar.sync 1, 256;\n" ::: "memory");
#endif
}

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

#endif  // SPARK_NEMOCHONK_SM121_TMA_COMMON_CUH_
