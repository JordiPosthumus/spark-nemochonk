// SPDX-License-Identifier: Apache-2.0
// Paced multi-CTA (`grid = 4`) SM121 bulk L2 weight prefetcher (`cp.async.bulk.prefetch.L2`).
//
// Modeled on Christopher Owen's `spark-ds41f` `l2_prefetch_kernel.py` (`489e71f58`,
// Apache-2.0), compiled Ahead-of-Time with `nvcc -O3 -arch=sm_121` so serving workers
// incur zero runtime CuTe/MLIR/LLVM JIT latency or resident compiler heap:
// - Launches `<<<num_ctas, 32>>>` (`default 4` CTAs, `threadIdx.x == 0` per CTA) and
//   strides global `64 KiB` chunks across `blockIdx.x` (`global_chunk_idx % gridDim.x == blockIdx.x`).
// - Each CTA issues `burst_chunks = 2` (`128 KiB`) and sleeps `pace_ns = 200 ns` on
//   `%globaltimer` before its next burst, so `12–16 MiB` finishes in `~10–14 us`
//   cleanly inside the `13–18 us` 1-hop `tp3-triangle` RoCE `all_reduce` wire window.
//
// Build:
//   nvcc -O3 -arch=sm_121 -std=c++17 -shared -Xcompiler -fPIC -cudart shared \
//     l2_prefetch.cu -o /opt/spark-nemochonk/libl2_prefetch.so

#include <atomic>
#include <cstdint>
#include <cuda_runtime.h>

namespace {

__device__ __forceinline__ uint64_t globaltimer_ns() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__device__ __forceinline__ uint64_t createpolicy_evict_last() {
    uint64_t policy;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(policy));
    return policy;
}

__device__ __forceinline__ void bulk_prefetch_l2(uint64_t addr, uint32_t size, uint64_t policy) {
    asm volatile(
        "cp.async.bulk.prefetch.L2.global.L2::cache_hint [%0], %1, %2;"
        :
        : "l"(addr), "r"(size), "l"(policy)
        : "memory"
    );
}

__host__ __device__ __forceinline__ uint32_t seg_valid_chunks(int64_t nbytes, int chunk_bytes) {
    if (nbytes < 16 || chunk_bytes < 16) {
        return 0u;
    }
    const int64_t full = nbytes / chunk_bytes;
    const int64_t tail = (nbytes - full * chunk_bytes) & ~int64_t(15);
    return static_cast<uint32_t>(full) + (tail >= 16 ? 1u : 0u);
}

__global__ void l2_prefetch_paced_kernel(
    const int64_t* __restrict__ segs,
    int nseg,
    int chunk_bytes,
    int burst_chunks,
    int pace_ns
) {
    if (threadIdx.x != 0) return;

    const uint32_t cta = blockIdx.x;
    const uint32_t ncta = gridDim.x;
    const int cb = chunk_bytes & ~15;
    if (cb < 16 || ncta == 0u) return;

    uint32_t total_chunks = 0u;
    for (int s = 0; s < nseg; ++s) {
        total_chunks += seg_valid_chunks(segs[2 * s + 1], cb);
    }
    if (cta >= total_chunks) return;

    const uint32_t my_total = 1u + (total_chunks - 1u - cta) / ncta;
    const uint64_t policy = createpolicy_evict_last();
    const int burst = (burst_chunks > 0) ? burst_chunks : 1;

    uint32_t seg_first_chunk = 0u;
    uint32_t my_issued = 0u;
    int burst_issued = 0;

    for (int s = 0; s < nseg; ++s) {
        const uint64_t base = static_cast<uint64_t>(segs[2 * s]);
        const int64_t nbytes = segs[2 * s + 1];
        const uint32_t n_chunks_s = seg_valid_chunks(nbytes, cb);
        if (n_chunks_s == 0u) continue;

        const uint32_t rem_mod = seg_first_chunk % ncta;
        const uint32_t c_start = (cta >= rem_mod) ? (cta - rem_mod) : (cta + ncta - rem_mod);

        for (uint32_t c = c_start; c < n_chunks_s; c += ncta) {
            const int64_t off = static_cast<int64_t>(c) * cb;
            const int64_t rem = nbytes - off;
            int32_t sz = (rem < cb) ? static_cast<int32_t>(rem) : cb;
            sz &= ~15;  // cp.async.bulk.prefetch.L2 requires 16-byte multiple size & address
            if (sz > 0) {
                bulk_prefetch_l2(base + static_cast<uint64_t>(off), static_cast<uint32_t>(sz), policy);
                ++my_issued;
                ++burst_issued;
                if (burst_issued >= burst) {
                    burst_issued = 0;
                    if (pace_ns > 0 && my_issued < my_total) {
                        const uint64_t t0 = globaltimer_ns();
                        while (static_cast<int64_t>(globaltimer_ns() - t0) < static_cast<int64_t>(pace_ns)) {
                        }
                    }
                }
            }
        }
        seg_first_chunk += n_chunks_s;
    }
}

}  // namespace

extern "C" int l2pf_abi_version() {
    return 2;
}

extern "C" int l2pf_launch(
    const int64_t* segs,
    int nseg,
    int chunk_bytes,
    int burst_chunks,
    int pace_ns,
    int num_ctas,
    void* stream
) {
    if (segs == nullptr || nseg <= 0 || (chunk_bytes & ~15) < 16) {
        return 0;
    }
#ifdef CUDART_VERSION
    {
        static std::atomic<uint64_t> s_l2pf_carveout_mask{0ULL};
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) {
            const uint64_t dev_bit = 1ULL << static_cast<unsigned>(dev);
            if ((s_l2pf_carveout_mask.load(std::memory_order_relaxed) & dev_bit) == 0ULL) {
                (void)cudaFuncSetAttribute(
                    l2_prefetch_paced_kernel,
                    cudaFuncAttributePreferredSharedMemoryCarveout,
                    100
                );
                (void)cudaGetLastError();
                s_l2pf_carveout_mask.fetch_or(dev_bit, std::memory_order_relaxed);
            }
        }
    }
#endif
    int grid_ctas = (num_ctas > 0) ? num_ctas : 4;
    if (grid_ctas > 48) {
        grid_ctas = 48;
    }
    l2_prefetch_paced_kernel<<<static_cast<unsigned int>(grid_ctas), 32u, 0, static_cast<cudaStream_t>(stream)>>>(
        segs,
        nseg,
        chunk_bytes,
        burst_chunks,
        pace_ns
    );
    return static_cast<int>(cudaGetLastError());
}
