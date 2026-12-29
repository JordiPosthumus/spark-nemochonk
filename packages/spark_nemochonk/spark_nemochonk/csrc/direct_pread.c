/* SPDX-License-Identifier: Apache-2.0
 * Multi-threaded zero-page-cache O_DIRECT / pread double-buffered slab reader
 * for safetensors checkpoints on unified-memory NVIDIA DGX Spark (GB10) and POSIX.
 *
 * Features:
 * - Zero Linux VFS page-cache residency via aligned O_DIRECT pread (with automatic
 *   per-filesystem POSIX_FADV_DONTNEED fallback on tmpfs/overlayfs and F_NOCACHE
 *   on macOS).
 * - Persistent pthread worker pool reading 4 MiB atomic sub-chunks across two
 *   64 KiB-aligned anonymous mmap slabs (double-buffered NVMe prefetch overlapped
 *   with Python/CUDA weight copy & TP permutation).
 * - Optional dynamic cudaHostRegister pinning via dlopen("libcudart.so") so H2D
 *   copies use pinned DMA without retaining blocks in PyTorch CachingHostAllocator.
 *   Mandatory `mlock()` BEFORE `cudaHostRegister()` and `munlock()` AFTER
 *   `cudaHostUnregister()` prevents Linux 64 KiB-page anonymous VMA page-ageing
 *   from triggering the GB10 R580 (`580.196.07`) `uvm_ats_faults.c:564` skipped
 *   GPU TLB invalidation hazard (Credit: Christopher Owen,
 *   `fix/2026-12-29-lock-bounce-rings` @ `29250b971`). If `mlock()` fails due to
 *   `RLIMIT_MEMLOCK` outside `--cap-add=IPC_LOCK --ulimit=memlock=-1:-1`, emits a
 *   warning and skips `cudaHostRegister` on that unlocked VMA.
 * - Immediate munmap cleanup on pool teardown -> 0 bytes retained in host heap.
 *
 * Build (Linux):
 *   cc -O3 -std=c11 -shared -fPIC -pthread -D_GNU_SOURCE \
 *     direct_pread.c -ldl -o /opt/spark-nemochonk/libdirect_pread.so
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define DP_IO_ALIGN 4096ULL
#define DP_PAGE_ALIGN 65536ULL
#define DP_HDR_SCRATCH_BYTES (256ULL << 10)
#define DP_CHUNK_BYTES (4ULL << 20)
#define DP_MAX_THREADS 16

typedef int (*cuda_host_register_fn)(void*, size_t, unsigned int);
typedef int (*cuda_host_unregister_fn)(void*);

typedef struct {
    int num_threads;
    size_t slot_cap;
    uint8_t* slots[2];
    bool slots_locked[2];
    bool slots_pinned[2];
    uint8_t* hdr_scratch;

    void* cudart_handle;
    cuda_host_register_fn fn_register;
    cuda_host_unregister_fn fn_unregister;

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

static size_t round_up_sz(size_t v, size_t a) {
    return ((v + a - 1) / a) * a;
}

static void* alloc_anon_slab(size_t bytes) {
    void* p = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    return (p == MAP_FAILED) ? NULL : p;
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

static void drop_fadvise_range(int fd, int64_t offset, int64_t len) {
#if defined(__linux__) && defined(POSIX_FADV_DONTNEED)
    (void)posix_fadvise(fd, (off_t)offset, (off_t)len, POSIX_FADV_DONTNEED);
#else
    (void)fd;
    (void)offset;
    (void)len;
#endif
}

static int pread_aligned_chunk(
    int fd,
    int64_t file_size,
    int64_t chunk_off,
    int64_t chunk_len,
    uint8_t* dst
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
    }
    return 0;
}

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
        const char* override_lib = getenv("SPARK_NEMOCHONK_CUDART_LIB");
        if (override_lib && override_lib[0] != '\0') {
            pool->cudart_handle = dlopen(override_lib, RTLD_LAZY | RTLD_LOCAL);
        }
#ifdef __linux__
        const char* libs[] = {"libcudart.so.13", "libcudart.so.12", "libcudart.so", NULL};
        for (int i = 0; libs[i] != NULL && pool->cudart_handle == NULL; ++i) {
            pool->cudart_handle = dlopen(libs[i], RTLD_LAZY | RTLD_LOCAL);
        }
#endif
        if (pool->cudart_handle) {
            pool->fn_register = (cuda_host_register_fn)dlsym(pool->cudart_handle, "cudaHostRegister");
            pool->fn_unregister = (cuda_host_unregister_fn)dlsym(pool->cudart_handle, "cudaHostUnregister");
            if (pool->fn_register && pool->fn_unregister) {
                for (int s = 0; s < 2; ++s) {
                    /* Lock pages into RAM BEFORE cudaHostRegister so Linux page ageing
                     * never triggers GB10 R580 64K-page uvm_ats_faults.c:564 stale GPU TLBs. */
                    if (mlock(pool->slots[s], pool->slot_cap) == 0) {
                        pool->slots_locked[s] = true;
                        if (pool->fn_register(pool->slots[s], pool->slot_cap, 0u) == 0) {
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
                if (pool->slots_pinned[s] && pool->fn_unregister) {
                    (void)pool->fn_unregister(pool->slots[s]);
                    pool->slots_pinned[s] = false;
                }
                if (pool->slots_locked[s] && pool->slots[s]) {
                    (void)munlock(pool->slots[s], pool->slot_cap);
                    pool->slots_locked[s] = false;
                }
                munmap(pool->slots[s], pool->slot_cap);
            }
            munmap(pool->hdr_scratch, DP_HDR_SCRATCH_BYTES);
            if (pool->cudart_handle) dlclose(pool->cudart_handle);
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
        if (pool->slots_pinned[s] && pool->fn_unregister) {
            (void)pool->fn_unregister(pool->slots[s]);
            pool->slots_pinned[s] = false;
        }
        if (pool->slots_locked[s] && pool->slots[s]) {
            (void)munlock(pool->slots[s], pool->slot_cap);
            pool->slots_locked[s] = false;
        }
        if (pool->slots[s]) {
            munmap(pool->slots[s], pool->slot_cap);
            pool->slots[s] = NULL;
        }
    }
    if (pool->hdr_scratch) {
        munmap(pool->hdr_scratch, DP_HDR_SCRATCH_BYTES);
    }
    if (pool->cudart_handle) {
        dlclose(pool->cudart_handle);
    }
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
