/* SPDX-License-Identifier: Apache-2.0
 * Zero-page-cache O_DIRECT + io_uring / multi-thread pread registered mlock
 * bounce-ring checkpoint reader for unified-memory NVIDIA DGX Spark (GB10)
 * and POSIX hosts.
 *
 * Attribution & Lineage:
 * - Modeled directly on Christopher Owen's `--load-format direct` native engine
 *   in `christopherowen/spark-ds41f` (`packages/spark_ds41/spark_ds41/direct_io/`
 *   `_bounce.c`, `_batch.c`, `_direct.c`, `_storage.c` @ `408d19a23`, Apache-2.0)
 *   and Christopher Owen's commit `29250b971` ("Lock direct_io and kv_uring host
 *   bounce rings with mlock before cudaHostRegister").
 *
 * Key Guarantees:
 * 1. Host bounce rings and staging slabs ALWAYS call `mlock()` BEFORE
 *    `cudaHostRegister()`, and `munlock()` AFTER `cudaHostUnregister()` so host
 *    pages are locked in physical memory before GPU DMA registration on GB10 UMA.
 * 2. Compact 16 x 1 MiB (`16 MiB`) bounce ring reads ONLY the current TP rank's
 *    sub-ranges (`O_DIRECT` + Linux kernel `io_uring` fixed buffers when available,
 *    with automatic multi-threaded `pthread` `O_DIRECT` / `pread` fallback on
 *    seccomp-restricted containers and macOS), overlapped asynchronously with a
 *    dedicated copier thread issuing `cudaMemcpy2DAsync` (CUDA) or strided 2-D
 *    `memcpy` (CPU) plus optional in-slot `BF16 -> FP32` expansion.
 * 3. Immediate `munlock` + `munmap` on teardown -> 0 bytes retained in host heap.
 *
 * Build (Linux):
 *   cc -O3 -std=c11 -Wall -Wextra -shared -fPIC -pthread -D_GNU_SOURCE \
 *     direct_pread.c -ldl -o /opt/spark-nemochonk/libdirect_pread.so
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#if defined(__aarch64__) && (!defined(__BYTE_ORDER__) || (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__))
#include <arm_neon.h>
#endif

#if defined(__linux__) && defined(__has_include)
#if __has_include(<linux/io_uring.h>) && __has_include(<sys/syscall.h>)
#include <linux/io_uring.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#if defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter) && \
    defined(__NR_io_uring_register)
#define DP_HAVE_LINUX_IO_URING 1
#endif
#endif
#endif

#define DP_IO_ALIGN 4096ULL
#define DP_PAGE_ALIGN 65536ULL
#define DP_THP_ALIGN (2ULL << 20)
#define DP_HDR_SCRATCH_BYTES (256ULL << 10)
#define DP_CHUNK_BYTES (4ULL << 20)
#define DP_MAX_THREADS 16

#if defined(__linux__) || defined(DP_FORCE_MADV_HUGEPAGE)
#ifndef MADV_HUGEPAGE
#define MADV_HUGEPAGE 14
#endif
#define DP_USE_MADV_HUGEPAGE 1
#else
#define DP_USE_MADV_HUGEPAGE 0
#endif

#define DP_BOUNCE_SLOTS 16U
#define DP_BOUNCE_SLOT_BYTES (1ULL << 20)
#define DP_BOUNCE_RING_BYTES ((size_t)DP_BOUNCE_SLOTS * (size_t)DP_BOUNCE_SLOT_BYTES)
#define DP_BATCH_CHUNK_BYTES (64ULL << 20)

#define DP_TRANSFORM_RAW 0
#define DP_TRANSFORM_BF16_TO_F32 1

#define DP_CUDA_MEMCPY_HOST_TO_DEVICE 1
#define DP_CUDA_STREAM_NON_BLOCKING 1U
#define DP_CUDA_EVENT_DISABLE_TIMING 2U
#define DP_DMA_PIPELINE_WINDOW 4U

typedef int (*cuda_set_device_fn)(int);
typedef int (*cuda_get_device_fn)(int*);
typedef int (*cuda_host_register_fn)(void*, size_t, unsigned int);
typedef int (*cuda_host_unregister_fn)(void*);
typedef int (*cuda_stream_create_flags_fn)(void**, unsigned int);
typedef int (*cuda_stream_destroy_fn)(void*);
typedef int (*cuda_stream_sync_fn)(void*);
typedef int (*cuda_event_create_flags_fn)(void**, unsigned int);
typedef int (*cuda_event_destroy_fn)(void*);
typedef int (*cuda_event_record_fn)(void*, void*);
typedef int (*cuda_event_sync_fn)(void*);
typedef int (*cuda_memcpy_async_fn)(void*, const void*, size_t, int, void*);
typedef int (*cuda_memcpy_2d_async_fn)(
    void*, size_t, const void*, size_t, size_t, size_t, int, void*
);

typedef struct {
    void* handle;
    cuda_set_device_fn fn_set_device;
    cuda_get_device_fn fn_get_device;
    cuda_host_register_fn fn_register;
    cuda_host_unregister_fn fn_unregister;
    cuda_stream_create_flags_fn fn_stream_create;
    cuda_stream_destroy_fn fn_stream_destroy;
    cuda_stream_sync_fn fn_stream_sync;
    cuda_event_create_flags_fn fn_event_create;
    cuda_event_destroy_fn fn_event_destroy;
    cuda_event_record_fn fn_event_record;
    cuda_event_sync_fn fn_event_sync;
    cuda_memcpy_async_fn fn_memcpy_async;
    cuda_memcpy_2d_async_fn fn_memcpy_2d_async;
} dp_cudart_t;

static void dp_load_cudart(dp_cudart_t* rt) {
    memset(rt, 0, sizeof(*rt));
    const char* override_lib = getenv("SPARK_NEMOCHONK_CUDART_LIB");
    if (override_lib && override_lib[0] != '\0') {
        rt->handle = dlopen(override_lib, RTLD_LAZY | RTLD_LOCAL);
    }
#ifdef __linux__
    const char* libs[] = {"libcudart.so.13", "libcudart.so.12", "libcudart.so", NULL};
    for (int i = 0; libs[i] != NULL && rt->handle == NULL; ++i) {
        rt->handle = dlopen(libs[i], RTLD_LAZY | RTLD_LOCAL);
    }
#endif
    if (!rt->handle) return;
    rt->fn_set_device = (cuda_set_device_fn)dlsym(rt->handle, "cudaSetDevice");
    rt->fn_get_device = (cuda_get_device_fn)dlsym(rt->handle, "cudaGetDevice");
    rt->fn_register = (cuda_host_register_fn)dlsym(rt->handle, "cudaHostRegister");
    rt->fn_unregister = (cuda_host_unregister_fn)dlsym(rt->handle, "cudaHostUnregister");
    rt->fn_stream_create =
        (cuda_stream_create_flags_fn)dlsym(rt->handle, "cudaStreamCreateWithFlags");
    rt->fn_stream_destroy = (cuda_stream_destroy_fn)dlsym(rt->handle, "cudaStreamDestroy");
    rt->fn_stream_sync = (cuda_stream_sync_fn)dlsym(rt->handle, "cudaStreamSynchronize");
    rt->fn_event_create =
        (cuda_event_create_flags_fn)dlsym(rt->handle, "cudaEventCreateWithFlags");
    rt->fn_event_destroy = (cuda_event_destroy_fn)dlsym(rt->handle, "cudaEventDestroy");
    rt->fn_event_record = (cuda_event_record_fn)dlsym(rt->handle, "cudaEventRecord");
    rt->fn_event_sync = (cuda_event_sync_fn)dlsym(rt->handle, "cudaEventSynchronize");
    rt->fn_memcpy_async = (cuda_memcpy_async_fn)dlsym(rt->handle, "cudaMemcpyAsync");
    rt->fn_memcpy_2d_async =
        (cuda_memcpy_2d_async_fn)dlsym(rt->handle, "cudaMemcpy2DAsync");
}

static void dp_warn_mlock_once(size_t bytes, int err_no) {
    static volatile int warned = 0;
    if (__sync_bool_compare_and_swap(&warned, 0, 1)) {
        fprintf(
            stderr,
            "[spark_nemochonk.direct_pread] WARNING: mlock(%zu bytes) failed (errno=%d: %s); "
            "skipping cudaHostRegister on unlocked VMA to prevent GB10 R580 64K-page UVM ATS "
            "stale-TLB corruption (run container with --cap-add=IPC_LOCK --ulimit=memlock=-1:-1).\n",
            bytes,
            err_no,
            strerror(err_no)
        );
    }
}

static void dp_unload_cudart(dp_cudart_t* rt) {
    if (rt->handle) {
        dlclose(rt->handle);
    }
    memset(rt, 0, sizeof(*rt));
}

static size_t round_up_sz(size_t v, size_t a) {
    return ((v + a - 1) / a) * a;
}

static void* alloc_anon_slab(size_t bytes) {
    void* p = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    return (p == MAP_FAILED) ? NULL : p;
}

static int dp_direct_io_thp_enabled(void) {
    const char* raw = getenv("VLLM_NEMOCHONK_DIRECT_IO_THP");
    if (!raw || raw[0] == '\0') return 1;
    if (strcmp(raw, "0") == 0 ||
        strcmp(raw, "false") == 0 || strcmp(raw, "FALSE") == 0 ||
        strcmp(raw, "off") == 0 || strcmp(raw, "OFF") == 0 ||
        strcmp(raw, "no") == 0 || strcmp(raw, "NO") == 0) {
        return 0;
    }
    return 1;
}

static void* alloc_anon_slab_thp(size_t bytes, size_t* out_map_bytes, int enable_thp) {
    if (out_map_bytes) *out_map_bytes = 0;
    if (bytes == 0) return NULL;

    if (enable_thp && bytes >= (size_t)DP_THP_ALIGN) {
        const size_t align = (size_t)DP_THP_ALIGN;
        if (bytes <= SIZE_MAX - (2U * align)) {
            const size_t map_bytes = round_up_sz(bytes, align);
            const size_t over_bytes = map_bytes + align;
            void* raw = mmap(
                NULL,
                over_bytes,
                PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANONYMOUS,
                -1,
                0
            );
            if (raw != MAP_FAILED) {
                const uintptr_t raw_addr = (uintptr_t)raw;
                const uintptr_t aligned_addr =
                    (raw_addr + (uintptr_t)(align - 1U)) & ~(uintptr_t)(align - 1U);
                const size_t head_trim = (size_t)(aligned_addr - raw_addr);
                const size_t tail_trim = over_bytes - map_bytes - head_trim;
                if (head_trim > 0) {
                    (void)munmap((void*)raw_addr, head_trim);
                }
                if (tail_trim > 0) {
                    (void)munmap((void*)(aligned_addr + (uintptr_t)map_bytes), tail_trim);
                }
                void* ptr = (void*)aligned_addr;
#if DP_USE_MADV_HUGEPAGE
                /* Strictly BEFORE memset (first-touch page fault) and BEFORE mlock! */
                (void)madvise(ptr, map_bytes, MADV_HUGEPAGE);
#endif
                if (out_map_bytes) *out_map_bytes = map_bytes;
                return ptr;
            }
        }
    }

    void* fallback = alloc_anon_slab(bytes);
    if (fallback && out_map_bytes) {
        *out_map_bytes = bytes;
    }
    return fallback;
}

static void drop_fadvise_range(int fd, int64_t offset, int64_t len) {
#if defined(__linux__) && defined(POSIX_FADV_DONTNEED)
    (void)posix_fadvise(fd, (off_t)offset, (off_t)len, POSIX_FADV_DONTNEED);
#else
    (void)fd;
    (void)offset;
    (void)len;
#endif
}

static int pread_aligned_chunk_counted(
    int fd,
    int64_t file_size,
    int64_t chunk_off,
    int64_t chunk_len,
    uint8_t* dst,
    uint64_t* out_bytes
) {
    int64_t valid_bytes = file_size - chunk_off;
    if (valid_bytes <= 0) return 0;
    if (valid_bytes > chunk_len) valid_bytes = chunk_len;

    int64_t done = 0;
    while (done < valid_bytes) {
        /* Keep read request 4096-aligned for O_DIRECT even past EOF tail. */
        size_t req = (size_t)(chunk_len - done);
        ssize_t n;
        do {
            n = pread(fd, dst + done, req, (off_t)(chunk_off + done));
        } while (n < 0 && errno == EINTR);

        if (n < 0) {
            return -(errno ? errno : EIO);
        }
        if (n == 0) {
            return -EIO;
        }
        done += (int64_t)n;
        if (out_bytes) *out_bytes += (uint64_t)n;
    }
    return 0;
}

static int pread_aligned_chunk(
    int fd,
    int64_t file_size,
    int64_t chunk_off,
    int64_t chunk_len,
    uint8_t* dst
) {
    return pread_aligned_chunk_counted(fd, file_size, chunk_off, chunk_len, dst, NULL);
}

static int pread_exact_unaligned(
    int fd,
    int64_t file_size,
    int64_t off,
    int64_t len,
    uint8_t* dst,
    uint64_t* out_bytes
) {
    if (off < 0 || len < 0 || off + len > file_size) {
        return -EINVAL;
    }
    int64_t done = 0;
    while (done < len) {
        ssize_t n;
        do {
            n = pread(fd, dst + done, (size_t)(len - done), (off_t)(off + done));
        } while (n < 0 && errno == EINTR);
        if (n < 0) {
            return -(errno ? errno : EIO);
        }
        if (n == 0) {
            return -EIO;
        }
        done += (int64_t)n;
        if (out_bytes) *out_bytes += (uint64_t)n;
    }
    return 0;
}

/* =========================================================================
 * Legacy Double-Buffered Slab Pool (ABI v1 backwards-compatible exports)
 * Updated with Christopher Owen's `29250b971` mlock-before-cudaHostRegister.
 * ========================================================================= */

typedef struct {
    int num_threads;
    size_t slot_cap;
    uint8_t* slots[2];
    bool slots_locked[2];
    bool slots_pinned[2];
    uint8_t* hdr_scratch;

    dp_cudart_t cudart;

    pthread_t threads[DP_MAX_THREADS];
    pthread_mutex_t mtx;
    pthread_cond_t cv_work;
    pthread_cond_t cv_done;

    bool stop;
    bool busy;
    uint64_t job_gen;

    int job_fd;
    int job_is_direct;
    int64_t job_file_size;
    int64_t job_offset;
    int64_t job_length;
    uint8_t* job_dst;
    int64_t total_chunks;
    int64_t next_chunk;
    int active_workers;
    int job_err;
} dp_pool_t;

static void* dp_worker_main(void* arg) {
    dp_pool_t* pool = (dp_pool_t*)arg;
    uint64_t seen_gen = 0;

    for (;;) {
        pthread_mutex_lock(&pool->mtx);
        while (!pool->stop && pool->job_gen == seen_gen) {
            pthread_cond_wait(&pool->cv_work, &pool->mtx);
        }
        if (pool->stop) {
            pthread_mutex_unlock(&pool->mtx);
            return NULL;
        }
        seen_gen = pool->job_gen;
        const int fd = pool->job_fd;
        const int64_t fsize = pool->job_file_size;
        const int64_t base_off = pool->job_offset;
        const int64_t total_len = pool->job_length;
        uint8_t* const base_dst = pool->job_dst;
        const int64_t nchunks = pool->total_chunks;
        pthread_mutex_unlock(&pool->mtx);

        int local_err = 0;
        for (;;) {
            int64_t idx = __atomic_fetch_add(&pool->next_chunk, 1, __ATOMIC_RELAXED);
            if (idx >= nchunks) break;
            if (__atomic_load_n(&pool->job_err, __ATOMIC_RELAXED) != 0) break;

            int64_t rel = idx * (int64_t)DP_CHUNK_BYTES;
            int64_t rem = total_len - rel;
            int64_t clen = (rem < (int64_t)DP_CHUNK_BYTES) ? rem : (int64_t)DP_CHUNK_BYTES;
            int rc = pread_aligned_chunk(fd, fsize, base_off + rel, clen, base_dst + rel);
            if (rc != 0) {
                local_err = rc;
                int expected = 0;
                __atomic_compare_exchange_n(
                    &pool->job_err, &expected, local_err, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED
                );
                break;
            }
        }

        pthread_mutex_lock(&pool->mtx);
        pool->active_workers -= 1;
        if (pool->active_workers == 0) {
            pthread_cond_signal(&pool->cv_done);
        }
        pthread_mutex_unlock(&pool->mtx);
    }
}

int dp_abi_version(void) {
    return 1;
}

int dp_bounce_abi_version(void) {
    return 2;
}

void* dp_pool_create(int num_threads, size_t slot_bytes, int try_pin_cuda) {
    if (num_threads < 1) num_threads = 1;
    if (num_threads > DP_MAX_THREADS) num_threads = DP_MAX_THREADS;
    if (slot_bytes < (1ULL << 20)) slot_bytes = (1ULL << 20);

    dp_pool_t* pool = (dp_pool_t*)calloc(1, sizeof(dp_pool_t));
    if (!pool) return NULL;

    pool->num_threads = num_threads;
    pool->slot_cap = round_up_sz(slot_bytes, DP_PAGE_ALIGN);
    pool->hdr_scratch = (uint8_t*)alloc_anon_slab(DP_HDR_SCRATCH_BYTES);
    pool->slots[0] = (uint8_t*)alloc_anon_slab(pool->slot_cap);
    pool->slots[1] = (uint8_t*)alloc_anon_slab(pool->slot_cap);
    if (!pool->hdr_scratch || !pool->slots[0] || !pool->slots[1]) {
        if (pool->hdr_scratch) munmap(pool->hdr_scratch, DP_HDR_SCRATCH_BYTES);
        if (pool->slots[0]) munmap(pool->slots[0], pool->slot_cap);
        if (pool->slots[1]) munmap(pool->slots[1], pool->slot_cap);
        free(pool);
        return NULL;
    }

    if (try_pin_cuda) {
        dp_load_cudart(&pool->cudart);
        if (pool->cudart.fn_register && pool->cudart.fn_unregister) {
            for (int s = 0; s < 2; ++s) {
                if (mlock(pool->slots[s], pool->slot_cap) == 0) {
                    pool->slots_locked[s] = true;
                    if (pool->cudart.fn_unregister != NULL &&
                        pool->cudart.fn_register(pool->slots[s], pool->slot_cap, 0u) == 0) {
                        pool->slots_pinned[s] = true;
                    } else {
                        (void)munlock(pool->slots[s], pool->slot_cap);
                        pool->slots_locked[s] = false;
                    }
                } else {
                    dp_warn_mlock_once(pool->slot_cap, errno);
                }
            }
        }
    }

    pthread_mutex_init(&pool->mtx, NULL);
    pthread_cond_init(&pool->cv_work, NULL);
    pthread_cond_init(&pool->cv_done, NULL);

    int created = 0;
    for (int t = 0; t < num_threads; ++t) {
        if (pthread_create(&pool->threads[t], NULL, dp_worker_main, pool) != 0) {
            pthread_mutex_lock(&pool->mtx);
            pool->stop = true;
            pthread_cond_broadcast(&pool->cv_work);
            pthread_mutex_unlock(&pool->mtx);
            for (int j = 0; j < created; ++j) {
                pthread_join(pool->threads[j], NULL);
            }
            pthread_cond_destroy(&pool->cv_done);
            pthread_cond_destroy(&pool->cv_work);
            pthread_mutex_destroy(&pool->mtx);
            for (int s = 0; s < 2; ++s) {
                if (pool->slots_pinned[s] && pool->cudart.fn_unregister) {
                    pool->cudart.fn_unregister(pool->slots[s]);
                }
                if (pool->slots_locked[s]) {
                    munlock(pool->slots[s], pool->slot_cap);
                }
                munmap(pool->slots[s], pool->slot_cap);
            }
            munmap(pool->hdr_scratch, DP_HDR_SCRATCH_BYTES);
            dp_unload_cudart(&pool->cudart);
            free(pool);
            return NULL;
        }
        created++;
    }
    return pool;
}

int dp_wait_window(void* pool_ptr) {
    if (!pool_ptr) return -EINVAL;
    dp_pool_t* pool = (dp_pool_t*)pool_ptr;
    int err = 0;
    int fd = -1;
    int is_direct = 0;
    int64_t off = 0, len = 0;

    pthread_mutex_lock(&pool->mtx);
    if (!pool->busy) {
        pthread_mutex_unlock(&pool->mtx);
        return 0;
    }
    while (pool->active_workers > 0) {
        pthread_cond_wait(&pool->cv_done, &pool->mtx);
    }
    err = pool->job_err;
    fd = pool->job_fd;
    is_direct = pool->job_is_direct;
    off = pool->job_offset;
    len = pool->job_length;
    pool->busy = false;
    pthread_mutex_unlock(&pool->mtx);

    if (!is_direct && fd >= 0 && len > 0) {
        drop_fadvise_range(fd, off, len);
    }
    return err;
}

void dp_pool_destroy(void* pool_ptr) {
    if (!pool_ptr) return;
    dp_pool_t* pool = (dp_pool_t*)pool_ptr;
    (void)dp_wait_window(pool);

    pthread_mutex_lock(&pool->mtx);
    pool->stop = true;
    pthread_cond_broadcast(&pool->cv_work);
    pthread_mutex_unlock(&pool->mtx);

    for (int t = 0; t < pool->num_threads; ++t) {
        pthread_join(pool->threads[t], NULL);
    }
    pthread_cond_destroy(&pool->cv_done);
    pthread_cond_destroy(&pool->cv_work);
    pthread_mutex_destroy(&pool->mtx);

    for (int s = 0; s < 2; ++s) {
        if (pool->slots_pinned[s] && pool->cudart.fn_unregister) {
            (void)pool->cudart.fn_unregister(pool->slots[s]);
        }
        if (pool->slots_locked[s] && pool->slots[s]) {
            (void)munlock(pool->slots[s], pool->slot_cap);
        }
        if (pool->slots[s]) {
            munmap(pool->slots[s], pool->slot_cap);
        }
    }
    if (pool->hdr_scratch) {
        munmap(pool->hdr_scratch, DP_HDR_SCRATCH_BYTES);
    }
    dp_unload_cudart(&pool->cudart);
    free(pool);
}

void* dp_slot_ptr(void* pool_ptr, int slot_idx) {
    if (!pool_ptr || (slot_idx != 0 && slot_idx != 1)) return NULL;
    return ((dp_pool_t*)pool_ptr)->slots[slot_idx];
}

size_t dp_slot_capacity(void* pool_ptr) {
    return pool_ptr ? ((dp_pool_t*)pool_ptr)->slot_cap : 0;
}

int dp_slot_is_locked(void* pool_ptr, int slot_idx) {
    if (!pool_ptr || (slot_idx != 0 && slot_idx != 1)) return 0;
    return ((dp_pool_t*)pool_ptr)->slots_locked[slot_idx] ? 1 : 0;
}

int dp_slot_is_pinned(void* pool_ptr, int slot_idx) {
    if (!pool_ptr || (slot_idx != 0 && slot_idx != 1)) return 0;
    return ((dp_pool_t*)pool_ptr)->slots_pinned[slot_idx] ? 1 : 0;
}

void* dp_alloc_oversize(size_t bytes) {
    size_t cap = round_up_sz(bytes, DP_PAGE_ALIGN);
    return alloc_anon_slab(cap);
}

void dp_free_oversize(void* ptr, size_t bytes) {
    if (!ptr) return;
    size_t cap = round_up_sz(bytes, DP_PAGE_ALIGN);
    munmap(ptr, cap);
}

int dp_open_shard(
    const char* path,
    int prefer_direct,
    int* out_is_direct,
    int64_t* out_file_size
) {
    if (!path || !out_is_direct || !out_file_size) return -EINVAL;
    *out_is_direct = 0;
    *out_file_size = 0;

    int fd = -1;
#if defined(__linux__) && defined(O_DIRECT)
    if (prefer_direct) {
        fd = open(path, O_RDONLY | O_DIRECT | O_CLOEXEC);
        if (fd >= 0) {
            struct stat st;
            if (fstat(fd, &st) == 0 && st.st_size > 0) {
                void* probe = NULL;
                if (posix_memalign(&probe, DP_IO_ALIGN, DP_IO_ALIGN) == 0) {
                    ssize_t n;
                    do {
                        n = pread(fd, probe, DP_IO_ALIGN, 0);
                    } while (n < 0 && errno == EINTR);
                    free(probe);
                    if (n > 0) {
                        *out_is_direct = 1;
                        *out_file_size = (int64_t)st.st_size;
                        return fd;
                    }
                }
            }
            close(fd);
            fd = -1;
        }
    }
#else
    (void)prefer_direct;
#endif

    fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return -(errno ? errno : EIO);
    }
    struct stat st;
    if (fstat(fd, &st) != 0) {
        int err = errno ? errno : EIO;
        close(fd);
        return -err;
    }
#if defined(__APPLE__) && defined(F_NOCACHE)
    (void)fcntl(fd, F_NOCACHE, 1);
#endif
    *out_is_direct = 0;
    *out_file_size = (int64_t)st.st_size;
    return fd;
}

void dp_close_shard(int fd, int is_direct) {
    if (fd < 0) return;
    if (!is_direct) {
        drop_fadvise_range(fd, 0, 0);
    }
    close(fd);
}

int dp_read_exact_range(
    void* pool_ptr,
    int fd,
    int is_direct,
    int64_t file_size,
    int64_t offset,
    int64_t length,
    void* dst
) {
    if (!pool_ptr || fd < 0 || offset < 0 || length < 0 || offset + length > file_size) {
        return -EINVAL;
    }
    if (length == 0) return 0;
    dp_pool_t* pool = (dp_pool_t*)pool_ptr;
    uint8_t* out = (uint8_t*)dst;

    while (length > 0) {
        int64_t aligned_off = offset & ~((int64_t)DP_IO_ALIGN - 1);
        int64_t delta = offset - aligned_off;
        int64_t max_payload = (int64_t)DP_HDR_SCRATCH_BYTES - delta;
        int64_t take = (length < max_payload) ? length : max_payload;
        int64_t aligned_len = (int64_t)round_up_sz((size_t)(delta + take), DP_IO_ALIGN);

        int rc = pread_aligned_chunk(fd, file_size, aligned_off, aligned_len, pool->hdr_scratch);
        if (rc != 0) return rc;
        memcpy(out, pool->hdr_scratch + delta, (size_t)take);
        if (!is_direct) {
            drop_fadvise_range(fd, aligned_off, aligned_len);
        }
        out += take;
        offset += take;
        length -= take;
    }
    return 0;
}

int dp_submit_window(
    void* pool_ptr,
    int slot_idx,
    int fd,
    int is_direct,
    int64_t file_size,
    int64_t aligned_offset,
    int64_t aligned_length,
    void* custom_dst
) {
    if (!pool_ptr || fd < 0 || aligned_offset < 0 || aligned_length <= 0) {
        return -EINVAL;
    }
    if ((aligned_offset & ((int64_t)DP_IO_ALIGN - 1)) != 0 ||
        (aligned_length & ((int64_t)DP_IO_ALIGN - 1)) != 0) {
        return -EINVAL;
    }
    dp_pool_t* pool = (dp_pool_t*)pool_ptr;
    uint8_t* dst = (uint8_t*)custom_dst;
    if (!dst) {
        if (slot_idx != 0 && slot_idx != 1) return -EINVAL;
        if ((size_t)aligned_length > pool->slot_cap) return -ENOSPC;
        dst = pool->slots[slot_idx];
    }

    int prev_err = dp_wait_window(pool);
    if (prev_err != 0) return prev_err;

    pthread_mutex_lock(&pool->mtx);
    pool->busy = true;
    pool->job_fd = fd;
    pool->job_is_direct = is_direct;
    pool->job_file_size = file_size;
    pool->job_offset = aligned_offset;
    pool->job_length = aligned_length;
    pool->job_dst = dst;
    pool->total_chunks = (aligned_length + (int64_t)DP_CHUNK_BYTES - 1) / (int64_t)DP_CHUNK_BYTES;
    pool->next_chunk = 0;
    pool->active_workers = pool->num_threads;
    pool->job_err = 0;
    pool->job_gen += 1;
    pthread_cond_broadcast(&pool->cv_work);
    pthread_mutex_unlock(&pool->mtx);
    return 0;
}

/* =========================================================================
 * Candidate-5 TP-Shard-Only Bounce-Ring Direct Executor (`dp_bounce_*`)
 * 16 x 1 MiB mlock + cudaHostRegister ring with Linux io_uring fixed-buffer
 * O_DIRECT + automatic multi-threaded pthread pread fallback & 2D DMA copier.
 * ========================================================================= */

typedef struct {
    int fd;
    bool is_direct;
    bool dst_is_cuda;
    bool expand_bf16;
    int64_t file_size;
    int64_t offset;
    int64_t row_bytes;
    uint8_t* destination;
    int64_t rows;
    int64_t src_stride;
    int64_t dst_stride;
} dp_read_job_t;

typedef struct {
    int fd;
    bool is_direct;
    bool dst_is_cuda;
    bool expand_bf16;
    bool per_row_pread;
    int64_t file_size;
    int64_t read_off;
    int64_t read_len;
    size_t delta;
    size_t required;
    size_t row_bytes;
    int64_t rows;
    size_t src_pitch;
    size_t raw_src_stride;
    size_t dst_pitch;
    uint8_t* dst;
} dp_bounce_slot_t;

#ifdef DP_HAVE_LINUX_IO_URING
typedef struct {
    int ring_fd;
    bool single_mmap;
    bool buffers_registered;
    void* sq_ptr;
    void* cq_ptr;
    struct io_uring_sqe* sqes;
    size_t sq_ring_sz;
    size_t cq_ring_sz;
    size_t sqes_sz;

    unsigned* sq_head;
    unsigned* sq_tail;
    unsigned* sq_ring_mask;
    unsigned* sq_array;

    unsigned* cq_head;
    unsigned* cq_tail;
    unsigned* cq_ring_mask;
    struct io_uring_cqe* cqes;
    unsigned sq_local_tail;
} dp_uring_t;

static int dp_sys_io_uring_setup(unsigned entries, struct io_uring_params* p) {
    return (int)syscall(__NR_io_uring_setup, entries, p);
}

static int dp_sys_io_uring_enter(
    int fd, unsigned to_submit, unsigned min_complete, unsigned flags
) {
    return (int)syscall(__NR_io_uring_enter, fd, to_submit, min_complete, flags, NULL, 0);
}

static int dp_sys_io_uring_register(
    int fd, unsigned opcode, const void* arg, unsigned nr_args
) {
    return (int)syscall(__NR_io_uring_register, fd, opcode, arg, nr_args);
}

static void dp_uring_teardown(dp_uring_t* u) {
    if (!u || u->ring_fd < 0) return;
    if (u->buffers_registered) {
#ifdef IORING_UNREGISTER_BUFFERS
        (void)dp_sys_io_uring_register(u->ring_fd, IORING_UNREGISTER_BUFFERS, NULL, 0);
#endif
        u->buffers_registered = false;
    }
    if (u->sqes && u->sqes != MAP_FAILED) {
        munmap(u->sqes, u->sqes_sz);
    }
    if (u->cq_ptr && u->cq_ptr != MAP_FAILED && !u->single_mmap) {
        munmap(u->cq_ptr, u->cq_ring_sz);
    }
    if (u->sq_ptr && u->sq_ptr != MAP_FAILED) {
        munmap(u->sq_ptr, u->sq_ring_sz);
    }
    close(u->ring_fd);
    memset(u, 0, sizeof(*u));
    u->ring_fd = -1;
}

static bool dp_uring_init(dp_uring_t* u, uint8_t* ring_buffers) {
    memset(u, 0, sizeof(*u));
    u->ring_fd = -1;

    struct io_uring_params params;
    memset(&params, 0, sizeof(params));
    int fd = dp_sys_io_uring_setup(DP_BOUNCE_SLOTS * 2U, &params);
    if (fd < 0) {
        return false;
    }
    u->ring_fd = fd;
    u->sq_ring_sz = params.sq_off.array + params.sq_entries * sizeof(unsigned);
    u->cq_ring_sz = params.cq_off.cqes + params.cq_entries * sizeof(struct io_uring_cqe);
    u->single_mmap = (params.features & IORING_FEAT_SINGLE_MMAP) != 0;
    if (u->single_mmap) {
        if (u->cq_ring_sz > u->sq_ring_sz) u->sq_ring_sz = u->cq_ring_sz;
        u->cq_ring_sz = u->sq_ring_sz;
    }

    u->sq_ptr = mmap(
        NULL,
        u->sq_ring_sz,
        PROT_READ | PROT_WRITE,
        MAP_SHARED | MAP_POPULATE,
        fd,
        (off_t)IORING_OFF_SQ_RING
    );
    if (u->sq_ptr == MAP_FAILED) {
        u->sq_ptr = NULL;
        dp_uring_teardown(u);
        return false;
    }
    if (u->single_mmap) {
        u->cq_ptr = u->sq_ptr;
    } else {
        u->cq_ptr = mmap(
            NULL,
            u->cq_ring_sz,
            PROT_READ | PROT_WRITE,
            MAP_SHARED | MAP_POPULATE,
            fd,
            (off_t)IORING_OFF_CQ_RING
        );
        if (u->cq_ptr == MAP_FAILED) {
            u->cq_ptr = NULL;
            dp_uring_teardown(u);
            return false;
        }
    }

    u->sqes_sz = params.sq_entries * sizeof(struct io_uring_sqe);
    u->sqes = (struct io_uring_sqe*)mmap(
        NULL,
        u->sqes_sz,
        PROT_READ | PROT_WRITE,
        MAP_SHARED | MAP_POPULATE,
        fd,
        (off_t)IORING_OFF_SQES
    );
    if (u->sqes == MAP_FAILED) {
        u->sqes = NULL;
        dp_uring_teardown(u);
        return false;
    }

    uint8_t* sqb = (uint8_t*)u->sq_ptr;
    uint8_t* cqb = (uint8_t*)u->cq_ptr;
    u->sq_head = (unsigned*)(sqb + params.sq_off.head);
    u->sq_tail = (unsigned*)(sqb + params.sq_off.tail);
    u->sq_ring_mask = (unsigned*)(sqb + params.sq_off.ring_mask);
    u->sq_array = (unsigned*)(sqb + params.sq_off.array);

    u->cq_head = (unsigned*)(cqb + params.cq_off.head);
    u->cq_tail = (unsigned*)(cqb + params.cq_off.tail);
    u->cq_ring_mask = (unsigned*)(cqb + params.cq_off.ring_mask);
    u->cqes = (struct io_uring_cqe*)(cqb + params.cq_off.cqes);
    u->sq_local_tail = *u->sq_tail;

    struct iovec iov[DP_BOUNCE_SLOTS];
    for (unsigned i = 0; i < DP_BOUNCE_SLOTS; ++i) {
        iov[i].iov_base = ring_buffers + (size_t)i * DP_BOUNCE_SLOT_BYTES;
        iov[i].iov_len = DP_BOUNCE_SLOT_BYTES;
    }
    if (dp_sys_io_uring_register(fd, IORING_REGISTER_BUFFERS, iov, DP_BOUNCE_SLOTS) == 0) {
        u->buffers_registered = true;
    }
    return true;
}
#endif /* DP_HAVE_LINUX_IO_URING */

typedef struct {
    uint8_t* buffers;
    size_t buffers_map_bytes;
    uint8_t* hdr_scratch;
    int device;
    int num_threads;
    unsigned depth;

    bool thp_enabled;
    bool mem_locked;
    bool cuda_registered;
    bool using_io_uring;
    bool uring_poisoned;

    dp_cudart_t cudart;
    void* cuda_stream;
    void* slot_events[DP_BOUNCE_SLOTS];
    bool has_slot_events;
    uint64_t event_syncs;
    uint64_t stream_syncs;

#ifdef DP_HAVE_LINUX_IO_URING
    dp_uring_t uring;
#endif

    dp_bounce_slot_t slots[DP_BOUNCE_SLOTS];
    pthread_mutex_t exec_mtx;
    pthread_mutex_t mtx;
    pthread_cond_t cv_read;
    pthread_cond_t cv_ready;
    pthread_cond_t cv_avail;
    pthread_cond_t cv_drained;

    pthread_t copier;
    bool copier_started;
    pthread_t readers[DP_MAX_THREADS];
    int readers_started;
    bool stopping;

    unsigned free_slots[DP_BOUNCE_SLOTS];
    unsigned free_count;

    unsigned read_queue[DP_BOUNCE_SLOTS];
    unsigned read_head;
    unsigned read_tail;
    unsigned read_count;

    unsigned ready_slots[DP_BOUNCE_SLOTS];
    unsigned ready_head;
    unsigned ready_tail;
    unsigned ready_count;

    unsigned in_flight;
    unsigned max_inflight;
    int io_err;
    int copy_err;

    uint64_t reads;
    uint64_t physical_bytes;
    uint64_t bounced_bytes;
    uint64_t strided_bytes;
    uint64_t header_physical_bytes;
    uint64_t io_uring_submits;
    uint64_t batches;
    uint64_t descriptors;
    double execution_seconds;
} dp_bounce_t;

typedef struct {
    uint64_t physical_bytes;
    uint64_t header_physical_bytes;
    uint64_t bounced_bytes;
    uint64_t strided_bytes;
    uint64_t reads;
    uint64_t io_uring_submits;
    uint64_t batches;
    uint64_t descriptors;
    uint64_t ring_bytes;
    uint32_t max_inflight;
    uint32_t using_io_uring;
    uint32_t mem_locked;
    uint32_t cuda_registered;
    double execution_seconds;
} dp_bounce_stats_t;

/* Vectorized reverse in-place BF16 -> IEEE-754 FP32 (`(uint32_t)bf16 << 16`) expansion:
 * - AArch64 NEON (`vshll_n_u16` / `vshll_high_n_u16`) on Grace ARMv9 & Apple Silicon M-series
 * - 64-bit 4-element SWAR fallback on little-endian non-AArch64 hosts + exact scalar tail. */
static void expand_bf16_inplace(char* destination, int64_t bytes) {
    int64_t i = bytes / 2;
    if (i <= 0) return;

#if defined(__aarch64__) && (!defined(__BYTE_ORDER__) || (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__))
    if (((uintptr_t)destination & 3U) == 0U) {
        while ((i & 3) != 0) {
            --i;
            uint16_t bf16;
            memcpy(&bf16, destination + 2 * i, sizeof(bf16));
            uint32_t fp32 = (uint32_t)bf16 << 16;
            memcpy(destination + 4 * i, &fp32, sizeof(fp32));
        }
        while (i >= 8) {
            i -= 8;
            const uint16x8_t v16 =
                vld1q_u16((const uint16_t*)(const void*)(destination + 2 * i));
            const uint32x4_t lo32 = vshll_n_u16(vget_low_u16(v16), 16);
            const uint32x4_t hi32 = vshll_high_n_u16(v16, 16);
            vst1q_u32((uint32_t*)(void*)(destination + 4 * i), lo32);
            vst1q_u32((uint32_t*)(void*)(destination + 4 * (i + 4)), hi32);
        }
        if (i >= 4) {
            i -= 4;
            const uint16x4_t v16_4 =
                vld1_u16((const uint16_t*)(const void*)(destination + 2 * i));
            const uint32x4_t v32_4 = vshll_n_u16(v16_4, 16);
            vst1q_u32((uint32_t*)(void*)(destination + 4 * i), v32_4);
        }
    }
#endif

#if !defined(__BYTE_ORDER__) || (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
    while (i >= 4) {
        i -= 4;
        uint64_t raw64 = 0ULL;
        memcpy(&raw64, destination + 2 * i, sizeof(raw64));
        const uint64_t out_lo =
            ((raw64 & 0x0000FFFFULL) << 16) | ((raw64 & 0xFFFF0000ULL) << 32);
        const uint64_t hi32 = raw64 >> 32;
        const uint64_t out_hi =
            ((hi32 & 0x0000FFFFULL) << 16) | ((hi32 & 0xFFFF0000ULL) << 32);
        memcpy(destination + 4 * i, &out_lo, sizeof(out_lo));
        memcpy(destination + 4 * (i + 2), &out_hi, sizeof(out_hi));
    }
#endif

    while (i > 0) {
        --i;
        uint16_t bf16;
        memcpy(&bf16, destination + 2 * i, sizeof(bf16));
        uint32_t fp32 = (uint32_t)bf16 << 16;
        memcpy(destination + 4 * i, &fp32, sizeof(fp32));
    }
}

int dp_expand_bf16_inplace(void* destination, int64_t bf16_bytes) {
    if (!destination || bf16_bytes < 0 || (bf16_bytes & 1) != 0) {
        return -EINVAL;
    }
    expand_bf16_inplace((char*)destination, bf16_bytes);
    return 0;
}

static void* dp_bounce_read_worker(void* opaque) {
    dp_bounce_t* ring = (dp_bounce_t*)opaque;
    for (;;) {
        pthread_mutex_lock(&ring->mtx);
        while (ring->read_count == 0 && !ring->stopping) {
            pthread_cond_wait(&ring->cv_read, &ring->mtx);
        }
        if (ring->read_count == 0 && ring->stopping) {
            pthread_mutex_unlock(&ring->mtx);
            return NULL;
        }
        unsigned idx = ring->read_queue[ring->read_head++ % DP_BOUNCE_SLOTS];
        ring->read_count--;
        dp_bounce_slot_t slot = ring->slots[idx];
        int prior_err = ring->io_err ? ring->io_err : ring->copy_err;
        pthread_mutex_unlock(&ring->mtx);

        int rc = 0;
        uint64_t phys = 0;
        uint64_t nreads = 0;
        uint8_t* slot_buf = ring->buffers + (size_t)idx * DP_BOUNCE_SLOT_BYTES;

        if (prior_err == 0) {
            if (slot.per_row_pread) {
                for (int64_t r = 0; r < slot.rows; ++r) {
                    rc = pread_exact_unaligned(
                        slot.fd,
                        slot.file_size,
                        slot.read_off + r * (int64_t)slot.raw_src_stride,
                        (int64_t)slot.row_bytes,
                        slot_buf + (size_t)r * slot.row_bytes,
                        &phys
                    );
                    if (rc != 0) break;
                    nreads++;
                }
                if (rc == 0 && !slot.is_direct && slot.rows > 0) {
                    int64_t span =
                        (slot.rows - 1) * (int64_t)slot.raw_src_stride + (int64_t)slot.row_bytes;
                    drop_fadvise_range(slot.fd, slot.read_off, span);
                }
            } else if (slot.is_direct) {
                rc = pread_aligned_chunk_counted(
                    slot.fd, slot.file_size, slot.read_off, slot.read_len, slot_buf, &phys
                );
                nreads = (rc == 0) ? 1 : 0;
            } else {
                rc = pread_exact_unaligned(
                    slot.fd, slot.file_size, slot.read_off, slot.read_len, slot_buf, &phys
                );
                nreads = (rc == 0) ? 1 : 0;
                if (rc == 0) {
                    drop_fadvise_range(slot.fd, slot.read_off, slot.read_len);
                }
            }
        } else {
            rc = prior_err;
        }

        pthread_mutex_lock(&ring->mtx);
        ring->physical_bytes += phys;
        ring->reads += nreads;
        if (rc != 0) {
            if (ring->io_err == 0) ring->io_err = rc;
            ring->free_slots[ring->free_count++] = idx;
            ring->in_flight--;
            pthread_cond_broadcast(&ring->cv_avail);
            if (ring->in_flight == 0) {
                pthread_cond_signal(&ring->cv_drained);
            }
        } else {
            ring->ready_slots[ring->ready_tail++ % DP_BOUNCE_SLOTS] = idx;
            ring->ready_count++;
            pthread_cond_signal(&ring->cv_ready);
        }
        pthread_mutex_unlock(&ring->mtx);
    }
}

typedef struct {
    unsigned slot_idx;
    uint64_t payload;
    bool is_strided;
} dp_inflight_dma_t;

static int dp_copy_one_slot(
    dp_bounce_t* ring,
    unsigned idx,
    const dp_bounce_slot_t* slot,
    bool* out_queued_cuda
) {
    *out_queued_cuda = false;
    char* buffer = (char*)ring->buffers + (size_t)idx * DP_BOUNCE_SLOT_BYTES;
    char* source = buffer + slot->delta;
    size_t width = slot->row_bytes;
    size_t spitch = (slot->rows > 1) ? slot->src_pitch : width;

    if (slot->expand_bf16) {
        for (int64_t r = 0; r < slot->rows; ++r) {
            memmove(
                buffer + (size_t)r * width,
                source + (size_t)r * spitch,
                width
            );
        }
        expand_bf16_inplace(buffer, slot->rows * (int64_t)width);
        source = buffer;
        width *= 2;
        spitch = width;
    }

    size_t dpitch = (slot->rows > 1) ? slot->dst_pitch : width;
    if (slot->dst_is_cuda) {
        if (!ring->cuda_stream || !ring->cudart.fn_memcpy_2d_async ||
            !ring->cudart.fn_memcpy_async) {
            return -ENODEV;
        }
        int crc = 0;
        if (slot->rows == 1 || (spitch == width && dpitch == width)) {
            crc = ring->cudart.fn_memcpy_async(
                slot->dst,
                source,
                width * (size_t)slot->rows,
                DP_CUDA_MEMCPY_HOST_TO_DEVICE,
                ring->cuda_stream
            );
        } else {
            crc = ring->cudart.fn_memcpy_2d_async(
                slot->dst,
                dpitch,
                source,
                spitch,
                width,
                (size_t)slot->rows,
                DP_CUDA_MEMCPY_HOST_TO_DEVICE,
                ring->cuda_stream
            );
        }
        if (crc != 0) {
            return -EIO;
        }
        *out_queued_cuda = true;
        return 0;
    }

    if (slot->rows == 1 || (spitch == width && dpitch == width)) {
        memcpy(slot->dst, source, width * (size_t)slot->rows);
    } else {
        for (int64_t r = 0; r < slot->rows; ++r) {
            memcpy(
                slot->dst + (size_t)r * dpitch,
                source + (size_t)r * spitch,
                width
            );
        }
    }
    return 0;
}

static void* dp_bounce_copy_worker(void* opaque) {
    dp_bounce_t* ring = (dp_bounce_t*)opaque;
    if (ring->device >= 0 && ring->cudart.fn_set_device) {
        (void)ring->cudart.fn_set_device(ring->device);
    }

    if (ring->has_slot_events) {
        dp_inflight_dma_t dma_q[DP_DMA_PIPELINE_WINDOW];
        unsigned dma_head = 0U;
        unsigned dma_count = 0U;

        pthread_mutex_lock(&ring->mtx);
        for (;;) {
            /* Retire oldest per-slot CUDA event when the 4-slot DMA window is full,
             * when draining the tail (`ready_count == 0`), or on error. */
            if (dma_count >= DP_DMA_PIPELINE_WINDOW ||
                (dma_count > 0U && (ring->ready_count == 0U || ring->copy_err != 0))) {
                dp_inflight_dma_t oldest = dma_q[dma_head];
                dma_head = (dma_head + 1U) % DP_DMA_PIPELINE_WINDOW;
                dma_count--;
                pthread_mutex_unlock(&ring->mtx);

                int sync_rc = ring->cudart.fn_event_sync(ring->slot_events[oldest.slot_idx]);

                pthread_mutex_lock(&ring->mtx);
                ring->event_syncs++;
                if (sync_rc != 0 && ring->copy_err == 0) {
                    ring->copy_err = -EIO;
                } else if (sync_rc == 0) {
                    ring->bounced_bytes += oldest.payload;
                    if (oldest.is_strided) ring->strided_bytes += oldest.payload;
                }
                ring->free_slots[ring->free_count++] = oldest.slot_idx;
                ring->in_flight--;
                pthread_cond_broadcast(&ring->cv_avail);
                if (ring->in_flight == 0U) {
                    pthread_cond_signal(&ring->cv_drained);
                }
                continue;
            }

            while (ring->ready_count == 0U && !ring->stopping) {
                pthread_cond_wait(&ring->cv_ready, &ring->mtx);
            }
            if (ring->ready_count == 0U && ring->stopping) {
                break;
            }

            unsigned idx = ring->ready_slots[ring->ready_head++ % DP_BOUNCE_SLOTS];
            ring->ready_count--;
            dp_bounce_slot_t slot = ring->slots[idx];
            int prior_err = ring->copy_err;
            pthread_mutex_unlock(&ring->mtx);

            if (prior_err != 0) {
                pthread_mutex_lock(&ring->mtx);
                ring->free_slots[ring->free_count++] = idx;
                ring->in_flight--;
                pthread_cond_broadcast(&ring->cv_avail);
                if (ring->in_flight == 0U) {
                    pthread_cond_signal(&ring->cv_drained);
                }
                continue;
            }

            bool queued_cuda = false;
            int crc = dp_copy_one_slot(ring, idx, &slot, &queued_cuda);
            if (crc == 0 && queued_cuda) {
                if (ring->cudart.fn_event_record(ring->slot_events[idx], ring->cuda_stream) != 0) {
                    crc = -EIO;
                    if (ring->cudart.fn_stream_sync) {
                        (void)ring->cudart.fn_stream_sync(ring->cuda_stream);
                    }
                }
            }

            uint64_t payload = (uint64_t)slot.rows * (uint64_t)slot.row_bytes;
            pthread_mutex_lock(&ring->mtx);
            if (crc != 0) {
                if (ring->copy_err == 0) ring->copy_err = crc;
                ring->free_slots[ring->free_count++] = idx;
                ring->in_flight--;
                pthread_cond_broadcast(&ring->cv_avail);
                if (ring->in_flight == 0U) {
                    pthread_cond_signal(&ring->cv_drained);
                }
            } else if (queued_cuda) {
                unsigned tail_pos = (dma_head + dma_count) % DP_DMA_PIPELINE_WINDOW;
                dma_q[tail_pos].slot_idx = idx;
                dma_q[tail_pos].payload = payload;
                dma_q[tail_pos].is_strided = (slot.rows > 1);
                dma_count++;
            } else {
                ring->bounced_bytes += payload;
                if (slot.rows > 1) ring->strided_bytes += payload;
                ring->free_slots[ring->free_count++] = idx;
                ring->in_flight--;
                pthread_cond_broadcast(&ring->cv_avail);
                if (ring->in_flight == 0U) {
                    pthread_cond_signal(&ring->cv_drained);
                }
            }
        }
        pthread_mutex_unlock(&ring->mtx);
        return NULL;
    }

    /* Fallback path when `cudaEvent*` symbols are absent (e.g. CPU mode or minimal mock CUDART): */
    pthread_mutex_lock(&ring->mtx);
    for (;;) {
        while (ring->ready_count == 0 && !ring->stopping) {
            pthread_cond_wait(&ring->cv_ready, &ring->mtx);
        }
        if (ring->ready_count == 0 && ring->stopping) {
            break;
        }

        unsigned batch_indices[DP_BOUNCE_SLOTS];
        dp_bounce_slot_t batch_slots[DP_BOUNCE_SLOTS];
        unsigned batch_count = 0;
        while (ring->ready_count > 0 && batch_count < DP_BOUNCE_SLOTS) {
            unsigned idx = ring->ready_slots[ring->ready_head++ % DP_BOUNCE_SLOTS];
            ring->ready_count--;
            batch_indices[batch_count] = idx;
            batch_slots[batch_count] = ring->slots[idx];
            batch_count++;
        }
        int local_err = ring->copy_err;
        pthread_mutex_unlock(&ring->mtx);

        uint64_t bounced = 0;
        uint64_t strided = 0;
        bool used_cuda_stream = false;

        for (unsigned b = 0; b < batch_count; ++b) {
            if (local_err != 0) break;
            bool queued_cuda = false;
            int crc = dp_copy_one_slot(ring, batch_indices[b], &batch_slots[b], &queued_cuda);
            if (crc != 0) {
                local_err = crc;
                break;
            }
            if (queued_cuda) {
                used_cuda_stream = true;
            }
            uint64_t payload =
                (uint64_t)batch_slots[b].rows * (uint64_t)batch_slots[b].row_bytes;
            bounced += payload;
            if (batch_slots[b].rows > 1) strided += payload;
        }

        if (used_cuda_stream && ring->cudart.fn_stream_sync) {
            if (ring->cudart.fn_stream_sync(ring->cuda_stream) != 0 && local_err == 0) {
                local_err = -EIO;
            }
        }

        pthread_mutex_lock(&ring->mtx);
        if (used_cuda_stream && ring->cudart.fn_stream_sync) {
            ring->stream_syncs++;
        }
        if (local_err != 0 && ring->copy_err == 0) {
            ring->copy_err = local_err;
        }
        ring->bounced_bytes += bounced;
        ring->strided_bytes += strided;
        for (unsigned b = 0; b < batch_count; ++b) {
            ring->free_slots[ring->free_count++] = batch_indices[b];
        }
        ring->in_flight -= batch_count;
        pthread_cond_broadcast(&ring->cv_avail);
        if (ring->in_flight == 0) {
            pthread_cond_signal(&ring->cv_drained);
        }
    }
    pthread_mutex_unlock(&ring->mtx);
    return NULL;
}

void dp_bounce_destroy(void* ring_ptr) {
    if (!ring_ptr) return;
    dp_bounce_t* ring = (dp_bounce_t*)ring_ptr;

    pthread_mutex_lock(&ring->mtx);
    ring->stopping = true;
    pthread_cond_broadcast(&ring->cv_read);
    pthread_cond_broadcast(&ring->cv_ready);
    pthread_mutex_unlock(&ring->mtx);

    for (int t = 0; t < ring->readers_started; ++t) {
        pthread_join(ring->readers[t], NULL);
    }
    if (ring->copier_started) {
        pthread_join(ring->copier, NULL);
    }

#ifdef DP_HAVE_LINUX_IO_URING
    if (ring->uring.ring_fd >= 0) {
        dp_uring_teardown(&ring->uring);
    }
#endif

    int prev_dev = -1;
    if (ring->device >= 0 && ring->cudart.fn_get_device && ring->cudart.fn_set_device) {
        (void)ring->cudart.fn_get_device(&prev_dev);
        (void)ring->cudart.fn_set_device(ring->device);
    }
    if (ring->cuda_stream) {
        if (ring->cudart.fn_stream_sync) (void)ring->cudart.fn_stream_sync(ring->cuda_stream);
    }
    if (ring->cudart.fn_event_destroy) {
        for (unsigned i = 0; i < DP_BOUNCE_SLOTS; ++i) {
            if (ring->slot_events[i]) {
                (void)ring->cudart.fn_event_destroy(ring->slot_events[i]);
                ring->slot_events[i] = NULL;
            }
        }
    }
    ring->has_slot_events = false;
    if (ring->cuda_stream) {
        if (ring->cudart.fn_stream_destroy) (void)ring->cudart.fn_stream_destroy(ring->cuda_stream);
        ring->cuda_stream = NULL;
    }
    /* Always cudaHostUnregister BEFORE munlock (spark-ds41f 29250b971). */
    const size_t buf_map_bytes =
        ring->buffers_map_bytes ? ring->buffers_map_bytes : DP_BOUNCE_RING_BYTES;
    if (ring->cuda_registered && ring->cudart.fn_unregister) {
        (void)ring->cudart.fn_unregister(ring->buffers);
        ring->cuda_registered = false;
    }
    if (ring->mem_locked && ring->buffers) {
        (void)munlock(ring->buffers, buf_map_bytes);
        ring->mem_locked = false;
    }
    if (prev_dev >= 0 && ring->cudart.fn_set_device) {
        (void)ring->cudart.fn_set_device(prev_dev);
    }
    if (ring->buffers) {
        munmap(ring->buffers, buf_map_bytes);
        ring->buffers = NULL;
        ring->buffers_map_bytes = 0;
    }
    if (ring->hdr_scratch) {
        munmap(ring->hdr_scratch, DP_HDR_SCRATCH_BYTES);
    }
    dp_unload_cudart(&ring->cudart);

    pthread_cond_destroy(&ring->cv_drained);
    pthread_cond_destroy(&ring->cv_avail);
    pthread_cond_destroy(&ring->cv_ready);
    pthread_cond_destroy(&ring->cv_read);
    pthread_mutex_destroy(&ring->mtx);
    pthread_mutex_destroy(&ring->exec_mtx);
    free(ring);
}

void* dp_bounce_create(int device, int io_threads, int prefer_uring) {
    if (io_threads < 1) io_threads = 1;
    if (io_threads > DP_MAX_THREADS) io_threads = DP_MAX_THREADS;

    dp_bounce_t* ring = (dp_bounce_t*)calloc(1, sizeof(*ring));
    if (!ring) return NULL;

    ring->device = device;
    ring->num_threads = io_threads;
    ring->depth = (unsigned)io_threads;
#ifdef DP_HAVE_LINUX_IO_URING
    ring->uring.ring_fd = -1;
#endif

    pthread_mutex_init(&ring->exec_mtx, NULL);
    pthread_mutex_init(&ring->mtx, NULL);
    pthread_cond_init(&ring->cv_read, NULL);
    pthread_cond_init(&ring->cv_ready, NULL);
    pthread_cond_init(&ring->cv_avail, NULL);
    pthread_cond_init(&ring->cv_drained, NULL);

    const int enable_thp = dp_direct_io_thp_enabled();
    ring->thp_enabled = (enable_thp != 0);
    ring->buffers = (uint8_t*)alloc_anon_slab_thp(
        DP_BOUNCE_RING_BYTES, &ring->buffers_map_bytes, enable_thp
    );
    ring->hdr_scratch = (uint8_t*)alloc_anon_slab(DP_HDR_SCRATCH_BYTES);
    if (!ring->buffers || !ring->hdr_scratch) {
        dp_bounce_destroy(ring);
        return NULL;
    }
    memset(ring->buffers, 0, ring->buffers_map_bytes);

    /* Lock host bounce ring in physical RAM BEFORE cudaHostRegister (29250b971). */
    if (mlock(ring->buffers, ring->buffers_map_bytes) == 0) {
        ring->mem_locked = true;
    } else if (device >= 0) {
        dp_warn_mlock_once(ring->buffers_map_bytes, errno);
    }

    if (device >= 0) {
        dp_load_cudart(&ring->cudart);
        if (ring->cudart.fn_set_device &&
            ring->cudart.fn_set_device(device) == 0) {
            if (ring->mem_locked && ring->cudart.fn_register &&
                ring->cudart.fn_unregister) {
                if (ring->cudart.fn_unregister != NULL &&
                    ring->cudart.fn_register(ring->buffers, ring->buffers_map_bytes, 0u) == 0) {
                    ring->cuda_registered = true;
                } else {
                    (void)munlock(ring->buffers, ring->buffers_map_bytes);
                    ring->mem_locked = false;
                }
            }
            if (ring->cudart.fn_stream_create) {
                void* st = NULL;
                if (ring->cudart.fn_stream_create(&st, DP_CUDA_STREAM_NON_BLOCKING) == 0) {
                    ring->cuda_stream = st;
                }
            }
            if (ring->cuda_stream &&
                ring->cudart.fn_event_create &&
                ring->cudart.fn_event_destroy &&
                ring->cudart.fn_event_record &&
                ring->cudart.fn_event_sync) {
                bool events_ok = true;
                for (unsigned i = 0; i < DP_BOUNCE_SLOTS; ++i) {
                    void* ev = NULL;
                    if (ring->cudart.fn_event_create(&ev, DP_CUDA_EVENT_DISABLE_TIMING) != 0 ||
                        ev == NULL) {
                        events_ok = false;
                        break;
                    }
                    ring->slot_events[i] = ev;
                }
                if (events_ok) {
                    ring->has_slot_events = true;
                } else {
                    for (unsigned i = 0; i < DP_BOUNCE_SLOTS; ++i) {
                        if (ring->slot_events[i]) {
                            (void)ring->cudart.fn_event_destroy(ring->slot_events[i]);
                            ring->slot_events[i] = NULL;
                        }
                    }
                }
            }
        }
    }

    for (unsigned i = 0; i < DP_BOUNCE_SLOTS; ++i) {
        ring->free_slots[ring->free_count++] = i;
    }

#ifdef DP_HAVE_LINUX_IO_URING
    if (prefer_uring) {
        ring->using_io_uring = dp_uring_init(&ring->uring, ring->buffers);
    }
#else
    (void)prefer_uring;
#endif

    if (pthread_create(&ring->copier, NULL, dp_bounce_copy_worker, ring) != 0) {
        dp_bounce_destroy(ring);
        return NULL;
    }
    ring->copier_started = true;

    for (int t = 0; t < io_threads; ++t) {
        if (pthread_create(&ring->readers[t], NULL, dp_bounce_read_worker, ring) != 0) {
            dp_bounce_destroy(ring);
            return NULL;
        }
        ring->readers_started++;
    }
    return ring;
}

int dp_bounce_read_header(
    void* ring_ptr,
    int fd,
    int is_direct,
    int64_t file_size,
    int64_t offset,
    int64_t length,
    void* dst
) {
    if (!ring_ptr || fd < 0 || offset < 0 || length < 0 || offset + length > file_size) {
        return -EINVAL;
    }
    if (length == 0) return 0;
    dp_bounce_t* ring = (dp_bounce_t*)ring_ptr;
    uint8_t* out = (uint8_t*)dst;

    pthread_mutex_lock(&ring->exec_mtx);
    int rc = 0;
    while (length > 0) {
        if (is_direct) {
            int64_t aligned_off = offset & ~((int64_t)DP_IO_ALIGN - 1);
            int64_t delta = offset - aligned_off;
            int64_t max_payload = (int64_t)DP_HDR_SCRATCH_BYTES - delta;
            int64_t take = (length < max_payload) ? length : max_payload;
            int64_t aligned_len = (int64_t)round_up_sz((size_t)(delta + take), DP_IO_ALIGN);
            uint64_t phys = 0;
            rc = pread_aligned_chunk_counted(
                fd, file_size, aligned_off, aligned_len, ring->hdr_scratch, &phys
            );
            ring->header_physical_bytes += phys;
            if (rc != 0) break;
            memcpy(out, ring->hdr_scratch + delta, (size_t)take);
            out += take;
            offset += take;
            length -= take;
        } else {
            uint64_t phys = 0;
            rc = pread_exact_unaligned(fd, file_size, offset, length, out, &phys);
            ring->header_physical_bytes += phys;
            if (rc == 0) {
                drop_fadvise_range(fd, offset, length);
            }
            break;
        }
    }
    pthread_mutex_unlock(&ring->exec_mtx);
    return rc;
}

static uintptr_t dp_job_end(const dp_read_job_t* job) {
    uint64_t width = (uint64_t)job->row_bytes * (1ULL + (uint64_t)job->expand_bf16);
    uint64_t span = width + (uint64_t)(job->rows - 1) * (uint64_t)job->dst_stride;
    return (uintptr_t)job->destination + (uintptr_t)span;
}

static int dp_job_dst_order(const void* a, const void* b) {
    const dp_read_job_t* ja = (const dp_read_job_t*)a;
    const dp_read_job_t* jb = (const dp_read_job_t*)b;
    uintptr_t x = (uintptr_t)ja->destination;
    uintptr_t y = (uintptr_t)jb->destination;
    if (x != y) return (x > y) - (x < y);
    uintptr_t ex = dp_job_end(ja);
    uintptr_t ey = dp_job_end(jb);
    return (ex > ey) - (ex < ey);
}

static bool dp_jobs_overlap(const dp_read_job_t* a, const dp_read_job_t* b) {
    uintptr_t start_a = (uintptr_t)a->destination;
    uintptr_t start_b = (uintptr_t)b->destination;
    uintptr_t end_a = dp_job_end(a);
    if (end_a <= start_b) return false;
    uint64_t width_a = (uint64_t)a->row_bytes * (1ULL + (uint64_t)a->expand_bf16);
    uint64_t stride_a = (uint64_t)a->dst_stride;
    if (a->rows == 1 || stride_a <= width_a) return true;
    uint64_t width_b = (uint64_t)b->row_bytes * (1ULL + (uint64_t)b->expand_bf16);
    uint64_t stride_b = (uint64_t)b->dst_stride;
    if (b->rows == 1 || stride_b == stride_a) {
        uint64_t rem = (uint64_t)(start_b - start_a) % stride_a;
        return rem < width_a || rem + width_b > stride_a;
    }
    for (int64_t row = 0; row < b->rows; ++row) {
        uintptr_t pos = start_b + (uintptr_t)((uint64_t)row * stride_b);
        if (pos >= end_a) break;
        uint64_t rem = (uint64_t)(pos - start_a) % stride_a;
        if (rem < width_a || rem + width_b > stride_a) return true;
    }
    return false;
}

static int dp_job_src_order(const void* a, const void* b) {
    const dp_read_job_t* x = (const dp_read_job_t*)a;
    const dp_read_job_t* y = (const dp_read_job_t*)b;
    if (x->fd != y->fd) return (x->fd > y->fd) - (x->fd < y->fd);
    return (x->offset > y->offset) - (x->offset < y->offset);
}

static void dp_prepare_next_slot_slice(
    const dp_read_job_t* job,
    bool allow_per_row_pread,
    int64_t* io_row,
    int64_t* io_within,
    dp_bounce_slot_t* slot
) {
    const int64_t row = *io_row;
    const int64_t within = *io_within;
    const int64_t cur_off = job->offset + row * job->src_stride + within;
    const int64_t rem_in_row = job->row_bytes - within;
    const uint64_t dst_scale = 1ULL + (uint64_t)job->expand_bf16;

    memset(slot, 0, sizeof(*slot));
    slot->fd = job->fd;
    slot->is_direct = job->is_direct;
    slot->dst_is_cuda = job->dst_is_cuda;
    slot->expand_bf16 = job->expand_bf16;
    slot->file_size = job->file_size;
    slot->dst = job->destination + (size_t)(row * job->dst_stride) +
                (size_t)within * (size_t)dst_scale;
    slot->dst_pitch = (size_t)job->dst_stride;

    if (job->is_direct) {
        int64_t aligned = cur_off & ~((int64_t)DP_IO_ALIGN - 1);
        size_t delta = (size_t)(cur_off - aligned);
        int64_t max_bytes = (int64_t)DP_BOUNCE_SLOT_BYTES - (int64_t)delta;
        if (job->expand_bf16) {
            int64_t half_cap = (int64_t)(DP_BOUNCE_SLOT_BYTES / 2);
            if (max_bytes > half_cap) max_bytes = half_cap;
            max_bytes &= ~(int64_t)1;
        }
        int64_t take_bytes = (rem_in_row < max_bytes) ? rem_in_row : max_bytes;
        /* When splitting an oversize row across slots, land on a 4096 boundary
         * so all subsequent slots start at delta == 0 with zero sector re-read. */
        if (take_bytes < rem_in_row && ((size_t)delta + (size_t)take_bytes) > DP_IO_ALIGN) {
            size_t aligned_end = ((size_t)delta + (size_t)take_bytes) & ~(size_t)(DP_IO_ALIGN - 1);
            if (aligned_end > delta) {
                int64_t candidate = (int64_t)(aligned_end - delta);
                if (!job->expand_bf16 || (candidate & 1) == 0) {
                    take_bytes = candidate;
                }
            }
        }

        int64_t take_rows = 1;
        if (within == 0 && take_bytes == job->row_bytes && job->rows - row > 1 &&
            job->src_stride >= job->row_bytes &&
            (job->src_stride - job->row_bytes) < (int64_t)DP_IO_ALIGN) {
            int64_t fit = 1 + ((int64_t)DP_BOUNCE_SLOT_BYTES - (int64_t)delta - job->row_bytes) /
                                  job->src_stride;
            if (fit > job->rows - row) fit = job->rows - row;
            if (job->expand_bf16) {
                int64_t exp_fit = (int64_t)(DP_BOUNCE_SLOT_BYTES / 2) / job->row_bytes;
                if (fit > exp_fit) fit = exp_fit;
            }
            if (fit >= 1) take_rows = fit;
        }

        size_t required = delta +
                          (size_t)(take_rows - 1) * (size_t)job->src_stride +
                          (size_t)take_bytes;
        size_t aligned_len = round_up_sz(required, DP_IO_ALIGN);

        slot->read_off = aligned;
        slot->read_len = (int64_t)aligned_len;
        slot->delta = delta;
        slot->required = required;
        slot->row_bytes = (size_t)take_bytes;
        slot->rows = take_rows;
        slot->src_pitch = (size_t)job->src_stride;
        slot->per_row_pread = false;

        if (within + take_bytes == job->row_bytes) {
            *io_row = row + take_rows;
            *io_within = 0;
        } else {
            *io_within = within + take_bytes;
        }
        return;
    }

    /* Non-O_DIRECT (macOS F_NOCACHE or buffered + POSIX_FADV_DONTNEED):
     * No 4096 alignment restriction; pack exact row slices without reading
     * non-owned TP columns whenever gap >= 256 bytes! */
    int64_t slot_limit = job->expand_bf16
                             ? (int64_t)((DP_BOUNCE_SLOT_BYTES / 2) & ~(size_t)1)
                             : (int64_t)DP_BOUNCE_SLOT_BYTES;
    int64_t take_bytes = (rem_in_row < slot_limit) ? rem_in_row : slot_limit;
    if (within > 0 || take_bytes < rem_in_row || job->rows - row == 1) {
        slot->read_off = cur_off;
        slot->read_len = take_bytes;
        slot->delta = 0;
        slot->required = (size_t)take_bytes;
        slot->row_bytes = (size_t)take_bytes;
        slot->rows = 1;
        slot->src_pitch = (size_t)take_bytes;
        slot->per_row_pread = false;
        if (within + take_bytes == job->row_bytes) {
            *io_row = row + 1;
            *io_within = 0;
        } else {
            *io_within = within + take_bytes;
        }
        return;
    }

    int64_t gap = job->src_stride - job->row_bytes;
    if (allow_per_row_pread && gap >= 64) {
        int64_t max_rows = slot_limit / job->row_bytes;
        if (max_rows < 1) max_rows = 1;
        if (max_rows > job->rows - row) max_rows = job->rows - row;
        if (max_rows > 128) max_rows = 128;
        slot->read_off = cur_off;
        slot->read_len = max_rows * job->row_bytes;
        slot->delta = 0;
        slot->required = (size_t)(max_rows * job->row_bytes);
        slot->row_bytes = (size_t)job->row_bytes;
        slot->rows = max_rows;
        slot->src_pitch = (size_t)job->row_bytes;
        slot->raw_src_stride = (size_t)job->src_stride;
        slot->per_row_pread = true;
        *io_row = row + max_rows;
        *io_within = 0;
    } else if (!allow_per_row_pread && gap >= 512) {
        /* Single-SQE io_uring mode on non-O_DIRECT fd (e.g. /dev/shm tmpfs):
         * emit one asynchronous SQE per row without reading non-owned columns. */
        slot->read_off = cur_off;
        slot->read_len = job->row_bytes;
        slot->delta = 0;
        slot->required = (size_t)job->row_bytes;
        slot->row_bytes = (size_t)job->row_bytes;
        slot->rows = 1;
        slot->src_pitch = (size_t)job->row_bytes;
        slot->per_row_pread = false;
        *io_row = row + 1;
        *io_within = 0;
    } else {
        int64_t fit = 1 + (slot_limit - job->row_bytes) / job->src_stride;
        if (fit < 1) fit = 1;
        if (fit > job->rows - row) fit = job->rows - row;
        int64_t span = (fit - 1) * job->src_stride + job->row_bytes;
        slot->read_off = cur_off;
        slot->read_len = span;
        slot->delta = 0;
        slot->required = (size_t)span;
        slot->row_bytes = (size_t)job->row_bytes;
        slot->rows = fit;
        slot->src_pitch = (size_t)job->src_stride;
        slot->per_row_pread = false;
        *io_row = row + fit;
        *io_within = 0;
    }
}

#ifdef DP_HAVE_LINUX_IO_URING
static int dp_execute_jobs_uring(dp_bounce_t* ring, const dp_read_job_t* jobs, size_t count) {
    dp_uring_t* u = &ring->uring;
    size_t next = 0;
    int64_t row = 0;
    int64_t within = 0;
    unsigned outstanding = 0;
    int err = 0;

    while ((err == 0 && next < count) || outstanding > 0) {
        unsigned pending = 0;
        unsigned pending_indices[DP_BOUNCE_SLOTS];
        while (err == 0 && next < count && (outstanding + pending) < ring->depth) {
            pthread_mutex_lock(&ring->mtx);
            if (ring->copy_err != 0) {
                err = ring->copy_err;
                pthread_mutex_unlock(&ring->mtx);
                break;
            }
            if (ring->free_count == 0) {
                pthread_mutex_unlock(&ring->mtx);
                break;
            }
            unsigned sq_head = __atomic_load_n(u->sq_head, __ATOMIC_ACQUIRE);
            if ((u->sq_local_tail - sq_head) >= (*u->sq_ring_mask + 1U)) {
                pthread_mutex_unlock(&ring->mtx);
                break;
            }
            unsigned idx = ring->free_slots[--ring->free_count];
            ring->in_flight++;
            if (ring->in_flight > ring->max_inflight) {
                ring->max_inflight = ring->in_flight;
            }
            pthread_mutex_unlock(&ring->mtx);

            dp_bounce_slot_t* slot = &ring->slots[idx];
            dp_prepare_next_slot_slice(&jobs[next], false, &row, &within, slot);
            if (row >= jobs[next].rows) {
                next++;
                row = 0;
                within = 0;
            }

            int64_t max_valid = slot->file_size - slot->read_off;
            if (max_valid < (int64_t)slot->required) {
                pthread_mutex_lock(&ring->mtx);
                ring->free_slots[ring->free_count++] = idx;
                ring->in_flight--;
                pthread_mutex_unlock(&ring->mtx);
                err = -EINVAL;
                break;
            }

            unsigned sq_idx = u->sq_local_tail & (*u->sq_ring_mask);
            struct io_uring_sqe* sqe = &u->sqes[sq_idx];
            memset(sqe, 0, sizeof(*sqe));
            uint8_t* slot_buf = ring->buffers + (size_t)idx * DP_BOUNCE_SLOT_BYTES;
            if (u->buffers_registered) {
                sqe->opcode = IORING_OP_READ_FIXED;
                sqe->buf_index = (uint16_t)idx;
            } else {
                sqe->opcode = IORING_OP_READ;
            }
            sqe->fd = slot->fd;
            sqe->off = (uint64_t)slot->read_off;
            sqe->addr = (uint64_t)(uintptr_t)slot_buf;
            sqe->len = (uint32_t)slot->read_len;
            sqe->user_data = (uint64_t)idx;
            u->sq_array[sq_idx] = sq_idx;
            u->sq_local_tail++;
            pending_indices[pending] = idx;
            pending++;
        }

        if (pending > 0) {
            __atomic_store_n(u->sq_tail, u->sq_local_tail, __ATOMIC_RELEASE);
            unsigned left = pending;
            while (left > 0 && err == 0) {
                ring->io_uring_submits++;
                int sub = dp_sys_io_uring_enter(u->ring_fd, left, 0, 0);
                if (sub < 0) {
                    if (errno == EINTR) continue;
                    err = -(errno ? errno : EIO);
                    ring->uring_poisoned = true;
                    break;
                }
                if (sub == 0) {
                    err = -EIO;
                    ring->uring_poisoned = true;
                    break;
                }
                outstanding += (unsigned)sub;
                left -= (unsigned)sub;
            }
            if (left > 0) {
                /* Tear down ring before returning unsubmitted slot indices. */
                dp_uring_teardown(u);
                ring->using_io_uring = false;
                pthread_mutex_lock(&ring->mtx);
                for (unsigned u_idx = pending - left; u_idx < pending; ++u_idx) {
                    ring->free_slots[ring->free_count++] = pending_indices[u_idx];
                }
                ring->in_flight -= left;
                pthread_mutex_unlock(&ring->mtx);
            }
        }

        if (outstanding > 0) {
            unsigned cq_head = __atomic_load_n(u->cq_head, __ATOMIC_ACQUIRE);
            unsigned cq_tail = __atomic_load_n(u->cq_tail, __ATOMIC_ACQUIRE);
            if (cq_head == cq_tail) {
                int wrc = dp_sys_io_uring_enter(u->ring_fd, 0, 1, IORING_ENTER_GETEVENTS);
                if (wrc < 0 && errno != EINTR && errno != EAGAIN) {
                    if (err == 0) err = -(errno ? errno : EIO);
                    ring->uring_poisoned = true;
                    break;
                }
                cq_tail = __atomic_load_n(u->cq_tail, __ATOMIC_ACQUIRE);
            }

            while (cq_head != cq_tail) {
                struct io_uring_cqe cqe = u->cqes[cq_head & (*u->cq_ring_mask)];
                cq_head++;
                __atomic_store_n(u->cq_head, cq_head, __ATOMIC_RELEASE);
                outstanding--;

                unsigned idx = (unsigned)cqe.user_data;
                int32_t res = cqe.res;
                dp_bounce_slot_t* slot = &ring->slots[idx];
                ring->reads++;
                if (res > 0) ring->physical_bytes += (uint64_t)res;

                int slot_rc = 0;
                if (res < 0) {
                    slot_rc = (int)res;
                } else if ((size_t)res < slot->required) {
                    /* Finish any short buffered read tail via pread. */
                    uint8_t* slot_buf = ring->buffers + (size_t)idx * DP_BOUNCE_SLOT_BYTES;
                    uint64_t extra = 0;
                    if (slot->is_direct) {
                        if (((uint64_t)res & (DP_IO_ALIGN - 1ULL)) != 0ULL) {
                            slot_rc = -EIO;
                        } else {
                            slot_rc = pread_aligned_chunk_counted(
                                slot->fd,
                                slot->file_size,
                                slot->read_off + res,
                                slot->read_len - res,
                                slot_buf + res,
                                &extra
                            );
                            ring->physical_bytes += extra;
                        }
                    } else {
                        slot_rc = pread_exact_unaligned(
                            slot->fd,
                            slot->file_size,
                            slot->read_off + res,
                            (int64_t)slot->required - res,
                            slot_buf + res,
                            &extra
                        );
                        ring->physical_bytes += extra;
                    }
                }
                if (slot_rc == 0 && !slot->is_direct) {
                    drop_fadvise_range(slot->fd, slot->read_off, slot->read_len);
                }

                pthread_mutex_lock(&ring->mtx);
                if (slot_rc != 0 || err != 0) {
                    if (err == 0) err = slot_rc;
                    ring->free_slots[ring->free_count++] = idx;
                    ring->in_flight--;
                    pthread_cond_broadcast(&ring->cv_avail);
                    if (ring->in_flight == 0) pthread_cond_signal(&ring->cv_drained);
                } else {
                    ring->ready_slots[ring->ready_tail++ % DP_BOUNCE_SLOTS] = idx;
                    ring->ready_count++;
                    pthread_cond_signal(&ring->cv_ready);
                }
                pthread_mutex_unlock(&ring->mtx);
            }
        } else if (err == 0 && next < count) {
            pthread_mutex_lock(&ring->mtx);
            while (ring->free_count == 0 && ring->copy_err == 0) {
                pthread_cond_wait(&ring->cv_avail, &ring->mtx);
            }
            if (ring->copy_err != 0) err = ring->copy_err;
            pthread_mutex_unlock(&ring->mtx);
        }
    }

    pthread_mutex_lock(&ring->mtx);
    while (ring->in_flight > 0) {
        pthread_cond_wait(&ring->cv_drained, &ring->mtx);
    }
    if (err == 0 && ring->copy_err != 0) err = ring->copy_err;
    ring->io_err = 0;
    ring->copy_err = 0;
    pthread_mutex_unlock(&ring->mtx);

    if (ring->uring_poisoned && u->ring_fd >= 0) {
        dp_uring_teardown(u);
        ring->using_io_uring = false;
    }
    return err;
}
#endif /* DP_HAVE_LINUX_IO_URING */

static int dp_execute_jobs_pthreads(dp_bounce_t* ring, const dp_read_job_t* jobs, size_t count) {
    size_t next = 0;
    int64_t row = 0;
    int64_t within = 0;
    int err = 0;

    while (err == 0 && next < count) {
        pthread_mutex_lock(&ring->mtx);
        while (ring->free_count == 0 && ring->io_err == 0 && ring->copy_err == 0) {
            pthread_cond_wait(&ring->cv_avail, &ring->mtx);
        }
        if (ring->io_err != 0 || ring->copy_err != 0) {
            err = ring->io_err ? ring->io_err : ring->copy_err;
            pthread_mutex_unlock(&ring->mtx);
            break;
        }
        unsigned idx = ring->free_slots[--ring->free_count];
        dp_prepare_next_slot_slice(&jobs[next], true, &row, &within, &ring->slots[idx]);
        if (row >= jobs[next].rows) {
            next++;
            row = 0;
            within = 0;
        }
        ring->read_queue[ring->read_tail++ % DP_BOUNCE_SLOTS] = idx;
        ring->read_count++;
        ring->in_flight++;
        if (ring->in_flight > ring->max_inflight) {
            ring->max_inflight = ring->in_flight;
        }
        pthread_cond_signal(&ring->cv_read);
        pthread_mutex_unlock(&ring->mtx);
    }

    pthread_mutex_lock(&ring->mtx);
    while (ring->in_flight > 0) {
        pthread_cond_wait(&ring->cv_drained, &ring->mtx);
    }
    if (err == 0) {
        err = ring->io_err ? ring->io_err : ring->copy_err;
    }
    ring->io_err = 0;
    ring->copy_err = 0;
    pthread_mutex_unlock(&ring->mtx);
    return err;
}

int dp_bounce_execute(
    void* ring_ptr,
    const uint64_t* raw_records,
    size_t num_descriptors,
    uint64_t caller_cuda_stream
) {
    if (!ring_ptr) return -EINVAL;
    if (num_descriptors == 0) return 0;
    if (!raw_records) return -EINVAL;

    dp_bounce_t* ring = (dp_bounce_t*)ring_ptr;
    dp_read_job_t* jobs = NULL;
    size_t count = 0;
    size_t capacity = 0;
    bool any_cuda_dst = false;
    bool any_per_row_pread = false;

    for (size_t i = 0; i < num_descriptors; ++i) {
        const uint64_t* rec = raw_records + i * 8;
        uint64_t flags = rec[0];
        int fd = (int)(int32_t)(flags & 0xFFFFFFFFULL);
        bool is_direct = ((flags >> 32) & 1ULL) != 0;
        bool dst_is_cuda = ((flags >> 33) & 1ULL) != 0;
        uint64_t transform = (flags >> 40) & 0xFFULL;
        bool expand_bf16 = (transform == DP_TRANSFORM_BF16_TO_F32);

        uint64_t file_size = rec[1];
        uint64_t offset = rec[2];
        uint64_t row_bytes = rec[3];
        uint64_t dst_ptr = rec[4];
        uint64_t rows = rec[5];
        uint64_t src_stride = rec[6];
        uint64_t dst_stride = rec[7];

        if (fd < 0 || transform > DP_TRANSFORM_BF16_TO_F32 ||
            file_size > (uint64_t)INT64_MAX || offset > (uint64_t)INT64_MAX ||
            row_bytes == 0 || row_bytes > (uint64_t)INT64_MAX - offset ||
            (expand_bf16 && ((row_bytes & 1ULL) != 0 || row_bytes > (uint64_t)INT64_MAX / 2)) ||
            rows == 0 || rows > (uint64_t)INT64_MAX || dst_ptr == 0 ||
            src_stride > (uint64_t)INT64_MAX || dst_stride > (uint64_t)INT64_MAX) {
            free(jobs);
            return -EINVAL;
        }
        uint64_t dst_row_bytes = row_bytes * (1ULL + (uint64_t)expand_bf16);
        if (rows > 1 && (src_stride < row_bytes || dst_stride < dst_row_bytes)) {
            free(jobs);
            return -EINVAL;
        }
        uint64_t src_span = (rows - 1) * src_stride + row_bytes;
        if (offset + src_span > file_size) {
            free(jobs);
            return -EINVAL;
        }
        if (dst_is_cuda) any_cuda_dst = true;
        if (!is_direct && rows > 1 && (src_stride - row_bytes) >= 64) {
            any_per_row_pread = true;
        }

        uint8_t* destination = (uint8_t*)(uintptr_t)dst_ptr;
        while (rows > 0 && row_bytes > 0) {
            if (count == capacity) {
                size_t next_cap = capacity ? capacity * 2 : 1024;
                dp_read_job_t* grown = (dp_read_job_t*)realloc(jobs, next_cap * sizeof(*jobs));
                if (!grown) {
                    free(jobs);
                    return -ENOMEM;
                }
                jobs = grown;
                capacity = next_cap;
            }
            int64_t chunk = (row_bytes > DP_BATCH_CHUNK_BYTES)
                                ? (int64_t)DP_BATCH_CHUNK_BYTES
                                : (int64_t)row_bytes;
            uint64_t chunk_rows = 1;
            if (row_bytes <= DP_BATCH_CHUNK_BYTES && rows > 1) {
                uint64_t max_stride = (src_stride > dst_stride) ? src_stride : dst_stride;
                chunk_rows = max_stride ? (DP_BATCH_CHUNK_BYTES / max_stride) : 1;
                if (chunk_rows == 0) chunk_rows = 1;
                if (chunk_rows > rows) chunk_rows = rows;
            }
            jobs[count++] = (dp_read_job_t){
                .fd = fd,
                .is_direct = is_direct,
                .dst_is_cuda = dst_is_cuda,
                .expand_bf16 = expand_bf16,
                .file_size = (int64_t)file_size,
                .offset = (int64_t)offset,
                .row_bytes = chunk,
                .destination = destination,
                .rows = (int64_t)chunk_rows,
                .src_stride = (int64_t)src_stride,
                .dst_stride = (int64_t)dst_stride,
            };
            if ((uint64_t)chunk < row_bytes) {
                if (rows != 1) {
                    free(jobs);
                    return -EINVAL;
                }
                offset += (uint64_t)chunk;
                row_bytes -= (uint64_t)chunk;
                destination += (size_t)chunk * (1U + (size_t)expand_bf16);
            } else {
                rows -= chunk_rows;
                if (rows > 0) {
                    offset += chunk_rows * src_stride;
                    destination += (size_t)(chunk_rows * dst_stride);
                }
            }
        }
    }

    if (count == 0) {
        free(jobs);
        return 0;
    }

    /* Check destination non-overlap before reordering by file offset (_batch.c). */
    qsort(jobs, count, sizeof(*jobs), dp_job_dst_order);
    size_t active_start = 0;
    uintptr_t max_end = dp_job_end(&jobs[0]);
    for (size_t i = 1; i < count; ++i) {
        uintptr_t start_i = (uintptr_t)jobs[i].destination;
        uintptr_t end_i = dp_job_end(&jobs[i]);
        if (start_i >= max_end) {
            active_start = i;
            max_end = end_i;
            continue;
        }
        while (active_start < i && dp_job_end(&jobs[active_start]) <= start_i) {
            active_start++;
        }
        for (size_t k = active_start; k < i; ++k) {
            if (dp_jobs_overlap(&jobs[k], &jobs[i])) {
                free(jobs);
                return -EEXIST;
            }
        }
        if (end_i > max_end) max_end = end_i;
    }

    /* Sort monotonically by (fd, file_offset) for sequential NVMe sweeps. */
    qsort(jobs, count, sizeof(*jobs), dp_job_src_order);

    pthread_mutex_lock(&ring->exec_mtx);
    int rc = 0;
    if (any_cuda_dst) {
        if (ring->device < 0 || !ring->cuda_stream || !ring->cudart.fn_set_device ||
            !ring->cudart.fn_stream_sync) {
            pthread_mutex_unlock(&ring->exec_mtx);
            free(jobs);
            return -ENODEV;
        }
        if (ring->cudart.fn_set_device(ring->device) != 0 ||
            ring->cudart.fn_stream_sync((void*)(uintptr_t)caller_cuda_stream) != 0) {
            pthread_mutex_unlock(&ring->exec_mtx);
            free(jobs);
            return -EIO;
        }
    }

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);

#ifdef DP_HAVE_LINUX_IO_URING
    if (ring->using_io_uring && !ring->uring_poisoned && !any_per_row_pread) {
        rc = dp_execute_jobs_uring(ring, jobs, count);
    } else {
        rc = dp_execute_jobs_pthreads(ring, jobs, count);
    }
#else
    (void)any_per_row_pread;
    rc = dp_execute_jobs_pthreads(ring, jobs, count);
#endif

    clock_gettime(CLOCK_MONOTONIC, &t1);
    ring->execution_seconds +=
        (double)(t1.tv_sec - t0.tv_sec) + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-9;
    ring->batches += 1;
    ring->descriptors += num_descriptors;
    pthread_mutex_unlock(&ring->exec_mtx);

    free(jobs);
    return rc;
}

int dp_bounce_get_stats(void* ring_ptr, dp_bounce_stats_t* out_stats) {
    if (!ring_ptr || !out_stats) return -EINVAL;
    dp_bounce_t* ring = (dp_bounce_t*)ring_ptr;
    pthread_mutex_lock(&ring->exec_mtx);
    pthread_mutex_lock(&ring->mtx);
    out_stats->physical_bytes = ring->physical_bytes;
    out_stats->header_physical_bytes = ring->header_physical_bytes;
    out_stats->bounced_bytes = ring->bounced_bytes;
    out_stats->strided_bytes = ring->strided_bytes;
    out_stats->reads = ring->reads;
    out_stats->io_uring_submits = ring->io_uring_submits;
    out_stats->batches = ring->batches;
    out_stats->descriptors = ring->descriptors;
    out_stats->ring_bytes = DP_BOUNCE_RING_BYTES;
    out_stats->max_inflight = ring->max_inflight;
    out_stats->using_io_uring = ring->using_io_uring ? 1U : 0U;
    out_stats->mem_locked = ring->mem_locked ? 1U : 0U;
    out_stats->cuda_registered = ring->cuda_registered ? 1U : 0U;
    out_stats->execution_seconds = ring->execution_seconds;
    pthread_mutex_unlock(&ring->mtx);
    pthread_mutex_unlock(&ring->exec_mtx);
    return 0;
}

int dp_bounce_has_slot_events(void* ring_ptr) {
    if (!ring_ptr) return 0;
    return ((dp_bounce_t*)ring_ptr)->has_slot_events ? 1 : 0;
}

uint64_t dp_bounce_get_event_syncs(void* ring_ptr) {
    if (!ring_ptr) return 0ULL;
    dp_bounce_t* ring = (dp_bounce_t*)ring_ptr;
    pthread_mutex_lock(&ring->mtx);
    uint64_t v = ring->event_syncs;
    pthread_mutex_unlock(&ring->mtx);
    return v;
}

uint64_t dp_bounce_get_stream_syncs(void* ring_ptr) {
    if (!ring_ptr) return 0ULL;
    dp_bounce_t* ring = (dp_bounce_t*)ring_ptr;
    pthread_mutex_lock(&ring->mtx);
    uint64_t v = ring->stream_syncs;
    pthread_mutex_unlock(&ring->mtx);
    return v;
}

void* dp_bounce_buffers_ptr(void* ring_ptr) {
    if (!ring_ptr) return NULL;
    return ((dp_bounce_t*)ring_ptr)->buffers;
}

size_t dp_bounce_buffers_map_bytes(void* ring_ptr) {
    if (!ring_ptr) return 0;
    return ((dp_bounce_t*)ring_ptr)->buffers_map_bytes;
}

int dp_bounce_thp_enabled(void* ring_ptr) {
    if (!ring_ptr) return 0;
    return ((dp_bounce_t*)ring_ptr)->thp_enabled ? 1 : 0;
}

void* dp_test_alloc_anon_slab_thp(size_t bytes, size_t* out_map_bytes, int enable_thp) {
    return alloc_anon_slab_thp(bytes, out_map_bytes, enable_thp);
}
