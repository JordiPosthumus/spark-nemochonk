// SPDX-License-Identifier: Apache-2.0
// Paced 1-CTA SM121 bulk L2 weight prefetcher (`cp.async.bulk.prefetch.L2`).
//
// Modeled on Christopher Owen's `spark-ds41f` L2 prefetcher (Apache-2.0), compiled
// Ahead-of-Time with `nvcc -O3 -arch=sm_121` so serving workers incur zero runtime
// CuTe/MLIR/LLVM JIT latency or resident compiler heap.
//
// Build:
//   nvcc -O3 -arch=sm_121 -std=c++17 -shared -Xcompiler -fPIC -cudart shared \
//     l2_prefetch.cu -o /opt/spark-nemochonk/libl2_prefetch.so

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

__global__ void l2_prefetch_paced_kernel(
    const int64_t* __restrict__ segs,
    int nseg,
    int chunk_bytes,
    int burst_chunks,
    int pace_ns
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;

    const uint64_t policy = createpolicy_evict_last();
    int issued = 0;

    for (int s = 0; s < nseg; ++s) {
        const uint64_t base = static_cast<uint64_t>(segs[2 * s]);
        const int64_t nbytes = segs[2 * s + 1];
        for (int64_t off = 0; off < nbytes; off += chunk_bytes) {
            const int64_t rem = nbytes - off;
            int32_t sz = (rem < chunk_bytes) ? static_cast<int32_t>(rem) : chunk_bytes;
            sz &= ~15;  // cp.async.bulk.prefetch.L2 requires 16-byte multiple size & address
            if (sz > 0) {
                bulk_prefetch_l2(base + static_cast<uint64_t>(off), static_cast<uint32_t>(sz), policy);
                ++issued;
                if (pace_ns > 0 && issued >= burst_chunks) {
                    if ((off + chunk_bytes) < nbytes || (s + 1) < nseg) {
                        const uint64_t t0 = globaltimer_ns();
                        while (static_cast<int64_t>(globaltimer_ns() - t0) < static_cast<int64_t>(pace_ns)) {
                        }
                    }
                }
            }
        }
    }
}

}  // namespace

extern "C" int l2pf_abi_version() {
    return 1;
}

extern "C" int l2pf_launch(
    const int64_t* segs,
    int nseg,
    int chunk_bytes,
    int burst_chunks,
    int pace_ns,
    void* stream
) {
    if (segs == nullptr || nseg <= 0 || chunk_bytes < 16) {
        return 0;
    }
    l2_prefetch_paced_kernel<<<1, 32, 0, static_cast<cudaStream_t>(stream)>>>(
        segs,
        nseg,
        chunk_bytes,
        burst_chunks,
        pace_ns
    );
    return static_cast<int>(cudaGetLastError());
}
