# SPDX-License-Identifier: Apache-2.0
"""Parallel zero-page-cache `O_DIRECT` / `pread` safetensors loader and UMA host-heap reclaimer.

On NVIDIA DGX Spark (GB10), CPU page cache, `glibc` `ptmalloc` arenas, PyTorch
`c10::alloc_cpu` (`mimalloc`) segments, and GPU allocations share one 128 GB
LPDDR5X unified pool.

This module provides:
1. **Multi-threaded double-buffered `O_DIRECT` / `pread` safetensors loader**
   (`csrc/direct_pread.c` -> `/opt/spark-nemochonk/libdirect_pread.so`, with
   on-demand `cc` build and pure-Python `os.pread` fallback):
   - Reads `4 MiB` aligned chunks across `VLLM_NEMOCHONK_IO_THREADS` (default `8`)
     persistent C worker threads into two `512 MiB` `64 KiB`-aligned anonymous
     `mmap` slabs (`0 KiB` Linux VFS page-cache residency, `0 KiB` retained host heap).
   - Header-level pre-I/O tensor filtering (`DefaultModelLoader.load_weights`
     `ContextVar`) so Target load skips `mtp_*` tensors before NVMe I/O and
     MTP Drafter load skips non-`mtp_*` shards completely (eliminating `234.7 GiB`
     of duplicate NVMe reads across Target + MTP startup).
2. **`trim_host_heap()` (`libc10.so` `mi_collect(True)` + `libc.so.6` `malloc_trim(0)`):**
   - Cached (`@functools.cache`) ELF `.symtab` lookup for PyTorch's statically
     linked `mimalloc` collector plus `glibc` arena trim (`~15 µs` per call).
   - Installed across `Worker` (post-load, post-profile, post-warmup, post-ViT
     multimodal forward) and Rank-0 `APIServer` (`AsyncLLM.generate` multimodal
     submission/close + raw 3-arg ASGI `HostHeapTrimMiddleware`).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
import concurrent.futures
import contextlib
import contextvars
import ctypes
import functools
import gc
import json
import logging
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import threading
import time
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

logger = logging.getLogger(__name__)

_FADV_DONTNEED = getattr(os, "POSIX_FADV_DONTNEED", 4)
_DROP_STRIDE_BYTES = 4 * (1024**3)
_IO_ALIGN = 4096
_DEFAULT_SLOT_BYTES = 512 * (1024**2)
_MAX_COALESCE_GAP_BYTES = 1 * (1024**2)

_ACTIVE_TENSOR_FILTER: contextvars.ContextVar[Callable[[str], bool] | None] = (
    contextvars.ContextVar("spark_nemochonk_tensor_filter", default=None)
)

# Cache parsed safetensors headers by `(abspath, mtime_ns, size)` so MTP's second pass is <1 ms.
_HEADER_CACHE: dict[
    tuple[str, int, int],
    tuple[int, list[tuple[str, str, tuple[int, ...], int, int]]],
] = {}
_HEADER_CACHE_LOCK = threading.Lock()


# ---------------------------------------------------------------------------
# UMA Host Heap Reclaim (`libc10` mimalloc `mi_collect` + `glibc` `malloc_trim`)
# ---------------------------------------------------------------------------


@functools.cache
def _get_malloc_trim() -> Callable[[int], int] | None:
    if sys.platform != "linux":
        return None
    with contextlib.suppress(Exception):
        libc = ctypes.CDLL("libc.so.6")
        fn = libc.malloc_trim
        fn.argtypes = [ctypes.c_size_t]
        fn.restype = ctypes.c_int
        return fn
    return None


def _resolve_elf64_local_sym_offsets(
    elf_path: Path, wanted: set[bytes]
) -> dict[bytes, int]:
    """Locate static symbol virtual addresses in a 64-bit little-endian ELF `.symtab`."""
    found: dict[bytes, int] = {}
    data = elf_path.read_bytes()
    if len(data) < 64 or data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        return found
    e_shoff, _, _, _, e_shentsize, e_shnum, _ = struct.unpack_from(
        "<QHHHHHH", data, 40
    )
    if e_shoff == 0 or e_shnum == 0:
        return found
    sections = [
        struct.unpack_from("<IIQQQQIIQQ", data, e_shoff + i * e_shentsize)
        for i in range(e_shnum)
    ]
    for sh in sections:
        sh_type, _, _, _, sh_offset, sh_size, sh_link, _, _, sh_entsize = sh
        if sh_type != 2 or sh_entsize < 24 or sh_link >= len(sections):  # SHT_SYMTAB = 2
            continue
        str_off = sections[sh_link][4]
        str_size = sections[sh_link][5]
        strtab = memoryview(data)[str_off : str_off + str_size]
        for pos in range(sh_offset, sh_offset + sh_size, sh_entsize):
            st_name, _, _, _, st_value, _ = struct.unpack_from("<IBBHQQ", data, pos)
            if st_value == 0 or st_name >= str_size:
                continue
            end = data.find(b"\x00", str_off + st_name, str_off + str_size)
            if end < 0:
                continue
            name = bytes(strtab[st_name : end - str_off])
            if name in wanted:
                found[name] = int(st_value)
                if len(found) == len(wanted):
                    return found
    return found


@functools.cache
def _get_c10_mi_collect() -> Callable[[bool], None] | None:
    """Resolve `mi_collect(bool force)` inside `libc10.so` (exported or static `.symtab`)."""
    if sys.platform != "linux":
        return None
    with contextlib.suppress(Exception):
        import torch

        libc10_path = Path(torch.__file__).resolve().parent / "lib" / "libc10.so"
        if not libc10_path.is_file():
            return None
        lib = ctypes.CDLL(str(libc10_path))
        fn = getattr(lib, "mi_collect", None)
        if fn is not None:
            fn.argtypes = [ctypes.c_bool]
            fn.restype = None
            return fn

        anchor = getattr(lib, "_ZN3c108free_cpuEPv", None)
        if anchor is None:
            return None
        syms = _resolve_elf64_local_sym_offsets(
            libc10_path, {b"_ZN3c108free_cpuEPv", b"mi_collect"}
        )
        if b"_ZN3c108free_cpuEPv" in syms and b"mi_collect" in syms:
            anchor_addr = ctypes.cast(anchor, ctypes.c_void_p).value
            if anchor_addr:
                mi_addr = (
                    anchor_addr
                    - syms[b"_ZN3c108free_cpuEPv"]
                    + syms[b"mi_collect"]
                )
                proto = ctypes.CFUNCTYPE(None, ctypes.c_bool)
                return proto(mi_addr)
    return None


def _current_rss_bytes() -> int:
    if sys.platform == "linux":
        with contextlib.suppress(OSError, ValueError):
            parts = Path("/proc/self/statm").read_text(encoding="utf-8").split()
            if len(parts) >= 2:
                return int(parts[1]) * os.sysconf("SC_PAGE_SIZE")
    return 0


def trim_host_heap(*, collect_gc_gen: int | None = None) -> bool:
    """Return freed `c10::alloc_cpu` (`mimalloc`) and `glibc` `ptmalloc` pages to the OS."""
    if collect_gc_gen is not None:
        if collect_gc_gen <= 0:
            gc.collect(0)
        else:
            gc.collect()
    did_any = False
    mi_collect = _get_c10_mi_collect()
    if mi_collect is not None:
        with contextlib.suppress(Exception):
            mi_collect(True)
            did_any = True
    malloc_trim = _get_malloc_trim()
    if malloc_trim is not None:
        with contextlib.suppress(Exception):
            malloc_trim(0)
            did_any = True
    return did_any


_TRIM_LOCK = threading.Lock()
_LAST_TRIM_NS = 0


def maybe_trim_host_heap(
    *,
    min_interval_s: float = 0.5,
    baseline_rss_bytes: int | None = None,
    min_rss_delta_bytes: int = 64 << 20,
    force: bool = False,
) -> bool:
    """Debounced host-heap trim for steady-state `APIServer` and `Worker` hooks."""
    global _LAST_TRIM_NS
    if not force and baseline_rss_bytes is not None and min_rss_delta_bytes > 0:
        cur = _current_rss_bytes()
        if cur > 0 and (cur - baseline_rss_bytes) < min_rss_delta_bytes:
            return False
    now_ns = time.monotonic_ns()
    min_ns = int(min_interval_s * 1e9)
    with _TRIM_LOCK:
        if not force and (now_ns - _LAST_TRIM_NS) < min_ns:
            return False
        _LAST_TRIM_NS = now_ns
    return trim_host_heap(collect_gc_gen=0)


# ---------------------------------------------------------------------------
# Native `libdirect_pread.so` Loader (with On-Demand `cc` Build & Python Fallback)
# ---------------------------------------------------------------------------

_DP_LIB: ctypes.CDLL | None = None
_DP_LIB_ATTEMPTED = False


def _configure_dp_lib(lib: ctypes.CDLL) -> ctypes.CDLL | None:
    try:
        lib.dp_abi_version.argtypes = []
        lib.dp_abi_version.restype = ctypes.c_int
        if lib.dp_abi_version() != 1:
            return None

        vp = ctypes.c_void_p
        ci = ctypes.c_int
        csz = ctypes.c_size_t
        ci64 = ctypes.c_int64

        lib.dp_pool_create.argtypes = [ci, csz, ci]
        lib.dp_pool_create.restype = vp

        lib.dp_pool_destroy.argtypes = [vp]
        lib.dp_pool_destroy.restype = None

        lib.dp_slot_ptr.argtypes = [vp, ci]
        lib.dp_slot_ptr.restype = vp

        lib.dp_slot_capacity.argtypes = [vp]
        lib.dp_slot_capacity.restype = csz

        lib.dp_alloc_oversize.argtypes = [csz]
        lib.dp_alloc_oversize.restype = vp

        lib.dp_free_oversize.argtypes = [vp, csz]
        lib.dp_free_oversize.restype = None

        lib.dp_open_shard.argtypes = [
            ctypes.c_char_p,
            ci,
            ctypes.POINTER(ci),
            ctypes.POINTER(ci64),
        ]
        lib.dp_open_shard.restype = ci

        lib.dp_close_shard.argtypes = [ci, ci]
        lib.dp_close_shard.restype = None

        lib.dp_read_exact_range.argtypes = [vp, ci, ci, ci64, ci64, ci64, vp]
        lib.dp_read_exact_range.restype = ci

        lib.dp_submit_window.argtypes = [vp, ci, ci, ci, ci64, ci64, ci64, vp]
        lib.dp_submit_window.restype = ci

        lib.dp_wait_window.argtypes = [vp]
        lib.dp_wait_window.restype = ci
        return lib
    except AttributeError:
        return None


def load_direct_pread_lib() -> ctypes.CDLL | None:
    """Load prebuilt `/opt/spark-nemochonk/libdirect_pread.so` or compile `csrc/direct_pread.c`."""
    global _DP_LIB, _DP_LIB_ATTEMPTED
    if _DP_LIB_ATTEMPTED:
        return _DP_LIB
    _DP_LIB_ATTEMPTED = True

    env_path = os.environ.get(
        "VLLM_NEMOCHONK_DIRECT_PREAD_LIB", "/opt/spark-nemochonk/libdirect_pread.so"
    )
    if os.path.isfile(env_path):
        with contextlib.suppress(OSError):
            _DP_LIB = _configure_dp_lib(ctypes.CDLL(env_path))
            if _DP_LIB is not None:
                return _DP_LIB

    c_src = Path(__file__).resolve().parent / "csrc" / "direct_pread.c"
    if c_src.is_file():
        out_so = Path(tempfile.gettempdir()) / f"libdirect_pread_{os.getuid()}_v1.so"
        if not out_so.is_file() or out_so.stat().st_mtime < c_src.stat().st_mtime:
            cmd = [
                "cc",
                "-O3",
                "-std=c11",
                "-shared",
                "-fPIC",
                "-pthread",
                str(c_src),
                "-o",
                str(out_so),
            ]
            if sys.platform == "linux":
                cmd.insert(-2, "-ldl")
            with contextlib.suppress(Exception):
                subprocess.run(cmd, check=True, capture_output=True, timeout=15)
        if out_so.is_file():
            with contextlib.suppress(OSError):
                _DP_LIB = _configure_dp_lib(ctypes.CDLL(str(out_so)))
    return _DP_LIB


def _safetensors_dtype_map() -> dict[str, Any]:
    import torch

    mapping: dict[str, Any] = {
        "BF16": torch.bfloat16,
        "F16": torch.float16,
        "F32": torch.float32,
        "F64": torch.float64,
        "I8": torch.int8,
        "U8": torch.uint8,
        "I16": torch.int16,
        "I32": torch.int32,
        "I64": torch.int64,
        "BOOL": torch.bool,
    }
    if hasattr(torch, "uint16"):
        mapping["U16"] = torch.uint16
    if hasattr(torch, "uint32"):
        mapping["U32"] = torch.uint32
    if hasattr(torch, "uint64"):
        mapping["U64"] = torch.uint64
    if hasattr(torch, "float8_e4m3fn"):
        mapping["F8_E4M3"] = torch.float8_e4m3fn
    if hasattr(torch, "float8_e5m2"):
        mapping["F8_E5M2"] = torch.float8_e5m2
    return mapping


def _parse_header_bytes(
    header_bytes: bytes, file_size: int
) -> tuple[int, list[tuple[str, str, tuple[int, ...], int, int]]]:
    meta = json.loads(header_bytes.decode("utf-8"))
    data_base = 8 + len(header_bytes)
    entries: list[tuple[str, str, tuple[int, ...], int, int]] = []
    for name, info in meta.items():
        if name == "__metadata__":
            continue
        dtype_str = str(info["dtype"])
        shape = tuple(int(d) for d in info["shape"])
        rel_start, rel_end = int(info["data_offsets"][0]), int(info["data_offsets"][1])
        abs_start = data_base + rel_start
        abs_end = data_base + rel_end
        if abs_start < data_base or abs_end > file_size or abs_end < abs_start:
            raise ValueError(f"Corrupt safetensors offsets for {name!r} in shard")
        entries.append((name, dtype_str, shape, abs_start, abs_end))
    entries.sort(key=lambda e: e[3])
    return data_base, entries


def _build_coalesced_windows(
    entries: list[tuple[str, str, tuple[int, ...], int, int]],
    *,
    slot_cap: int,
    max_gap: int = _MAX_COALESCE_GAP_BYTES,
) -> list[tuple[int, int, list[tuple[str, str, tuple[int, ...], int, int]]]]:
    """Group sorted tensor entries into `4096`-aligned windows fitting inside `slot_cap`."""
    windows: list[tuple[int, int, list[tuple[str, str, tuple[int, ...], int, int]]]] = []
    cur_list: list[tuple[str, str, tuple[int, ...], int, int]] = []
    cur_al_start = 0
    cur_raw_end = 0

    for entry in entries:
        _, _, _, s, e = entry
        al_s = s & ~(_IO_ALIGN - 1)
        al_e = ((e + _IO_ALIGN - 1) // _IO_ALIGN) * _IO_ALIGN
        if not cur_list:
            cur_list = [entry]
            cur_al_start = al_s
            cur_raw_end = e
            continue
        cand_al_end = al_e
        gap = s - cur_raw_end
        if (
            gap <= max_gap
            and (cand_al_end - cur_al_start) <= slot_cap
            and (( ((cur_raw_end + _IO_ALIGN - 1) // _IO_ALIGN) * _IO_ALIGN ) - cur_al_start) <= slot_cap
        ):
            cur_list.append(entry)
            cur_raw_end = max(cur_raw_end, e)
        else:
            fin_al_end = ((cur_raw_end + _IO_ALIGN - 1) // _IO_ALIGN) * _IO_ALIGN
            windows.append((cur_al_start, fin_al_end - cur_al_start, cur_list))
            cur_list = [entry]
            cur_al_start = al_s
            cur_raw_end = e

    if cur_list:
        fin_al_end = ((cur_raw_end + _IO_ALIGN - 1) // _IO_ALIGN) * _IO_ALIGN
        windows.append((cur_al_start, fin_al_end - cur_al_start, cur_list))
    return windows


def _numel(shape: tuple[int, ...]) -> int:
    prod = 1
    for d in shape:
        prod *= d
    return prod


def drop_file_page_cache(path: str) -> bool:
    """Advise the kernel to drop clean page-cache pages for `path`."""
    if not hasattr(os, "posix_fadvise"):
        return False
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, _FADV_DONTNEED)
        finally:
            os.close(fd)
        return True
    except OSError:
        return False


def direct_safetensors_weights_iterator(
    hf_weights_files: Iterable[str],
    *,
    tensor_filter: Callable[[str], bool] | None = None,
    io_threads: int | None = None,
    slot_bytes: int = _DEFAULT_SLOT_BYTES,
    prefer_direct: bool = True,
    fallback_iterator_factory: Callable[[list[str]], Iterator[tuple[str, Any]]] | None = None,
) -> Iterator[tuple[str, torch.Tensor]]:
    """Multi-threaded double-buffered `O_DIRECT` / `pread` safetensors iterator."""
    import torch

    files = list(hf_weights_files)
    if not files:
        return

    active_filter = tensor_filter if tensor_filter is not None else _ACTIVE_TENSOR_FILTER.get()
    threads = int(
        io_threads
        if io_threads is not None
        else os.environ.get("VLLM_NEMOCHONK_IO_THREADS", "8")
    )
    threads = max(1, min(threads, 16))
    dtype_map = _safetensors_dtype_map()
    lib = load_direct_pread_lib()

    if lib is None:
        # Pure-Python multi-threaded os.pread + POSIX_FADV_DONTNEED fallback.
        yield from _python_pread_safetensors_iterator(
            files,
            active_filter=active_filter,
            threads=threads,
            dtype_map=dtype_map,
            fallback_iterator_factory=fallback_iterator_factory,
        )
        return

    try_pin = int(
        torch.cuda.is_available()
        and torch.cuda.is_initialized()
        and os.environ.get("VLLM_NEMOCHONK_PIN_DIRECT_SLAB", "1") == "1"
    )
    pool = lib.dp_pool_create(threads, slot_bytes, try_pin)
    if not pool:
        if fallback_iterator_factory is not None:
            yield from page_cache_safe_safetensors_iterator(files, fallback_iterator_factory)
        return

    t0 = time.perf_counter()
    bytes_yielded = 0
    tensors_yielded = 0
    shards_opened = 0
    direct_shards = 0

    try:
        slot_cap = int(lib.dp_slot_capacity(pool))
        slot_views = []
        for s_idx in (0, 1):
            ptr = lib.dp_slot_ptr(pool, s_idx)
            arr = (ctypes.c_uint8 * slot_cap).from_address(ptr)
            slot_views.append(memoryview(arr))

        for shard_path in files:
            st = os.stat(shard_path)
            cache_key = (os.path.abspath(shard_path), int(st.st_mtime_ns), int(st.st_size))

            is_direct_c = ctypes.c_int(0)
            fsize_c = ctypes.c_int64(0)
            fd = -1

            with _HEADER_CACHE_LOCK:
                cached_hdr = _HEADER_CACHE.get(cache_key)

            if cached_hdr is None:
                fd = lib.dp_open_shard(
                    shard_path.encode("utf-8"),
                    1 if prefer_direct else 0,
                    ctypes.byref(is_direct_c),
                    ctypes.byref(fsize_c),
                )
                if fd < 0:
                    raise OSError(-fd, f"dp_open_shard failed on {shard_path}")
                shards_opened += 1
                if is_direct_c.value:
                    direct_shards += 1

                len_buf = (ctypes.c_uint8 * 8)()
                rc = lib.dp_read_exact_range(
                    pool, fd, is_direct_c.value, fsize_c.value, 0, 8, ctypes.byref(len_buf)
                )
                if rc != 0:
                    lib.dp_close_shard(fd, is_direct_c.value)
                    raise OSError(-rc, f"Failed reading header length from {shard_path}")
                (hdr_len,) = struct.unpack("<Q", bytes(len_buf))
                hdr_buf = (ctypes.c_uint8 * hdr_len)()
                rc = lib.dp_read_exact_range(
                    pool,
                    fd,
                    is_direct_c.value,
                    fsize_c.value,
                    8,
                    hdr_len,
                    ctypes.byref(hdr_buf),
                )
                if rc != 0:
                    lib.dp_close_shard(fd, is_direct_c.value)
                    raise OSError(-rc, f"Failed reading header JSON from {shard_path}")
                cached_hdr = _parse_header_bytes(bytes(hdr_buf), int(fsize_c.value))
                with _HEADER_CACHE_LOCK:
                    _HEADER_CACHE[cache_key] = cached_hdr

            _, all_entries = cached_hdr
            selected = (
                [e for e in all_entries if active_filter(e[0])]
                if active_filter is not None
                else all_entries
            )
            if not selected:
                if fd >= 0:
                    lib.dp_close_shard(fd, is_direct_c.value)
                continue

            # If any exotic dtype is missing from our direct map, fall back cleanly for this shard.
            if any(e[1] not in dtype_map for e in selected):
                if fd >= 0:
                    lib.dp_close_shard(fd, is_direct_c.value)
                    fd = -1
                if fallback_iterator_factory is not None:
                    for name, t in page_cache_safe_safetensors_iterator(
                        [shard_path], fallback_iterator_factory
                    ):
                        if active_filter is None or active_filter(name):
                            yield name, t
                    continue

            if fd < 0:
                fd = lib.dp_open_shard(
                    shard_path.encode("utf-8"),
                    1 if prefer_direct else 0,
                    ctypes.byref(is_direct_c),
                    ctypes.byref(fsize_c),
                )
                if fd < 0:
                    raise OSError(-fd, f"dp_open_shard failed on {shard_path}")
                shards_opened += 1
                if is_direct_c.value:
                    direct_shards += 1

            try:
                windows = _build_coalesced_windows(selected, slot_cap=slot_cap)
                # Separate normal (`<= slot_cap`) vs oversize (`> slot_cap`) windows while preserving order.
                idx = 0
                n_win = len(windows)
                prefetched_idx: int | None = None
                prefetched_slot = 0

                while idx < n_win:
                    al_off, al_len, win_entries = windows[idx]
                    if al_len > slot_cap:
                        if prefetched_idx is not None:
                            rc = lib.dp_wait_window(pool)
                            if rc != 0:
                                raise OSError(-rc, f"dp_wait_window failed on {shard_path}")
                            prefetched_idx = None
                        over_ptr = lib.dp_alloc_oversize(al_len)
                        if not over_ptr:
                            raise MemoryError(f"dp_alloc_oversize({al_len}) failed")
                        try:
                            rc = lib.dp_submit_window(
                                pool, 0, fd, is_direct_c.value, fsize_c.value, al_off, al_len, over_ptr
                            )
                            if rc == 0:
                                rc = lib.dp_wait_window(pool)
                            if rc != 0:
                                raise OSError(-rc, f"Oversize pread failed on {shard_path}")
                            over_arr = (ctypes.c_uint8 * al_len).from_address(over_ptr)
                            over_mv = memoryview(over_arr)
                            for name, dt_str, shape, s, e in win_entries:
                                td = dtype_map[dt_str]
                                cnt = _numel(shape)
                                t = (
                                    torch.empty(shape, dtype=td)
                                    if cnt == 0
                                    else torch.frombuffer(
                                        over_mv, dtype=td, count=cnt, offset=s - al_off
                                    ).view(shape)
                                )
                                bytes_yielded += e - s
                                tensors_yielded += 1
                                yield name, t
                            del over_mv, over_arr
                        finally:
                            lib.dp_free_oversize(over_ptr, al_len)
                        idx += 1
                        continue

                    # Normal double-buffered window (`al_len <= slot_cap`).
                    if prefetched_idx == idx:
                        cur_slot = prefetched_slot
                        rc = lib.dp_wait_window(pool)
                        if rc != 0:
                            raise OSError(-rc, f"dp_wait_window failed on {shard_path}")
                        prefetched_idx = None
                    else:
                        cur_slot = 0
                        rc = lib.dp_submit_window(
                            pool, cur_slot, fd, is_direct_c.value, fsize_c.value, al_off, al_len, None
                        )
                        if rc == 0:
                            rc = lib.dp_wait_window(pool)
                        if rc != 0:
                            raise OSError(-rc, f"dp_submit_window failed on {shard_path}")

                    # Prefetch `idx + 1` into `cur_slot ^ 1` in background C threads while Python yields `cur_slot`!
                    if (idx + 1) < n_win and windows[idx + 1][1] <= slot_cap:
                        next_slot = cur_slot ^ 1
                        n_off, n_len, _ = windows[idx + 1]
                        rc = lib.dp_submit_window(
                            pool, next_slot, fd, is_direct_c.value, fsize_c.value, n_off, n_len, None
                        )
                        if rc == 0:
                            prefetched_idx = idx + 1
                            prefetched_slot = next_slot

                    mv = slot_views[cur_slot]
                    for name, dt_str, shape, s, e in win_entries:
                        td = dtype_map[dt_str]
                        cnt = _numel(shape)
                        t = (
                            torch.empty(shape, dtype=td)
                            if cnt == 0
                            else torch.frombuffer(
                                mv, dtype=td, count=cnt, offset=s - al_off
                            ).view(shape)
                        )
                        bytes_yielded += e - s
                        tensors_yielded += 1
                        yield name, t
                    idx += 1
            finally:
                with contextlib.suppress(Exception):
                    lib.dp_wait_window(pool)
                lib.dp_close_shard(fd, is_direct_c.value)
    finally:
        slot_views.clear()
        lib.dp_pool_destroy(pool)

    elapsed = max(1e-6, time.perf_counter() - t0)
    gib = bytes_yielded / (1024**3)
    if tensors_yielded > 0:
        logger.info(
            "Spark NemoChonk direct-pread loader: loaded %d tensors (%.2f GiB) across %d shards "
            "(O_DIRECT=%d/%d, threads=%d) in %.2fs (%.2f GiB/s).",
            tensors_yielded,
            gib,
            shards_opened,
            direct_shards,
            shards_opened,
            threads,
            elapsed,
            gib / elapsed,
        )


def _python_pread_safetensors_iterator(
    files: list[str],
    *,
    active_filter: Callable[[str], bool] | None,
    threads: int,
    dtype_map: dict[str, Any],
    fallback_iterator_factory: Any,
) -> Iterator[tuple[str, torch.Tensor]]:
    """Pure-Python multi-threaded `os.pread` fallback when no C compiler is available."""
    import torch

    if not hasattr(os, "pread"):
        if fallback_iterator_factory is not None:
            yield from fallback_iterator_factory(files)
        return

    chunk_sz = 4 << 20
    with concurrent.futures.ThreadPoolExecutor(max_workers=threads) as ex:
        for shard_path in files:
            fd = os.open(shard_path, os.O_RDONLY)
            try:
                st = os.fstat(fd)
                (hdr_len,) = struct.unpack("<Q", os.pread(fd, 8, 0))
                hdr_bytes = os.pread(fd, hdr_len, 8)
                _, entries = _parse_header_bytes(hdr_bytes, int(st.st_size))
                selected = (
                    [e for e in entries if active_filter(e[0])]
                    if active_filter is not None
                    else entries
                )
                if not selected:
                    continue
                windows = _build_coalesced_windows(selected, slot_cap=_DEFAULT_SLOT_BYTES)
                for al_off, al_len, win_entries in windows:
                    read_len = min(al_len, int(st.st_size) - al_off)
                    buf = bytearray(read_len)
                    mv = memoryview(buf)

                    def _read_part(off_rel: int, ln: int) -> None:
                        mv[off_rel : off_rel + ln] = os.pread(fd, ln, al_off + off_rel)

                    futs = [
                        ex.submit(_read_part, r, min(chunk_sz, read_len - r))
                        for r in range(0, read_len, chunk_sz)
                    ]
                    for f in futs:
                        f.result()
                    if hasattr(os, "posix_fadvise"):
                        with contextlib.suppress(OSError):
                            os.posix_fadvise(fd, al_off, read_len, _FADV_DONTNEED)
                    for name, dt_str, shape, s, _ in win_entries:
                        td = dtype_map[dt_str]
                        cnt = _numel(shape)
                        t = (
                            torch.empty(shape, dtype=td)
                            if cnt == 0
                            else torch.frombuffer(
                                mv, dtype=td, count=cnt, offset=s - al_off
                            ).view(shape)
                        )
                        yield name, t
                    del mv, buf
            finally:
                if hasattr(os, "posix_fadvise"):
                    with contextlib.suppress(OSError):
                        os.posix_fadvise(fd, 0, 0, _FADV_DONTNEED)
                os.close(fd)


def page_cache_safe_safetensors_iterator(
    hf_weights_files: Iterable[str],
    inner_iterator_factory: Any,
) -> Iterator[tuple[str, torch.Tensor]]:
    """Yield `(name, tensor)` via parallel `O_DIRECT`/`pread` (or legacy `fadvise` when disabled)."""
    files = list(hf_weights_files)
    if os.environ.get("VLLM_NEMOCHONK_DIRECT_LOADER", "1") == "1":
        yield from direct_safetensors_weights_iterator(
            files,
            fallback_iterator_factory=inner_iterator_factory,
        )
        return

    enabled = os.environ.get("VLLM_NEMOCHONK_FADVISE_DONTNEED", "1") == "1"
    if not enabled or not hasattr(os, "posix_fadvise"):
        yield from inner_iterator_factory(files)
        return

    dropped = 0
    for shard_path in files:
        bytes_seen = 0
        for name, tensor in inner_iterator_factory([shard_path]):
            materialized = (
                tensor.clone() if tensor.device.type == "cpu" else tensor
            )
            bytes_seen += int(materialized.numel() * materialized.element_size())
            yield name, materialized
            if bytes_seen >= _DROP_STRIDE_BYTES:
                drop_file_page_cache(shard_path)
                bytes_seen = 0
        if drop_file_page_cache(shard_path):
            dropped += 1

    if dropped:
        logger.info(
            "Spark NemoChonk direct-fadvise loader: evicted page cache across %d safetensors shards.",
            dropped,
        )


def _tensor_filter_for_model(model: Any) -> Callable[[str], bool] | None:
    """Build a pre-I/O tensor name filter so Target skips `mtp_*` and MTP skips non-`mtp_*`."""
    used_fn = getattr(model, "is_checkpoint_tensor_used", None)
    if callable(used_fn):
        return used_fn
    cls_name = type(model).__name__
    if cls_name in ("MistralLarge5ForConditionalGeneration", "MistralLarge5ForCausalLM"):
        return lambda name: (
            not name.startswith("mtp_") and "image_tokens_fake_quantizer" not in name
        )
    return None


_HOOK_INSTALLED = False


def install_fadvise_safetensors_hook() -> bool:
    """Install parallel `O_DIRECT`/`pread` safetensors loader + pre-I/O MTP filter + post-load heap trim."""
    global _HOOK_INSTALLED
    if _HOOK_INSTALLED:
        return True
    if (
        os.environ.get("VLLM_NEMOCHONK_DIRECT_LOADER", "1") != "1"
        and os.environ.get("VLLM_NEMOCHONK_FADVISE_DONTNEED", "1") != "1"
    ):
        return False
    try:
        from vllm.model_executor.model_loader import weight_utils
    except ImportError:
        return False

    orig_iter = getattr(weight_utils, "safetensors_weights_iterator", None)
    if orig_iter is None or getattr(orig_iter, "_spark_nemochonk_fadvise", False):
        return False

    def wrapped_safetensors_weights_iterator(
        hf_weights_files: list[str],
        use_tqdm_on_load: bool = True,
        *args: Any,
        **kwargs: Any,
    ) -> Iterator[tuple[str, torch.Tensor]]:
        return page_cache_safe_safetensors_iterator(
            hf_weights_files,
            lambda subset: orig_iter(subset, use_tqdm_on_load, *args, **kwargs),
        )

    wrapped_safetensors_weights_iterator._spark_nemochonk_fadvise = True  # type: ignore[attr-defined]
    weight_utils.safetensors_weights_iterator = wrapped_safetensors_weights_iterator

    with contextlib.suppress(ImportError):
        from vllm.model_executor.model_loader import default_loader

        if getattr(default_loader, "safetensors_weights_iterator", None) is orig_iter:
            default_loader.safetensors_weights_iterator = (
                wrapped_safetensors_weights_iterator
            )

        loader_cls = getattr(default_loader, "DefaultModelLoader", None)
        orig_load_weights = (
            getattr(loader_cls, "load_weights", None) if loader_cls is not None else None
        )
        if orig_load_weights is not None and not getattr(
            orig_load_weights, "_spark_nemochonk_filter_hook", False
        ):

            def wrapped_load_weights(self: Any, model: Any, model_config: Any) -> Any:
                filt = _tensor_filter_for_model(model)
                tok = _ACTIVE_TENSOR_FILTER.set(filt)
                try:
                    return orig_load_weights(self, model, model_config)
                finally:
                    _ACTIVE_TENSOR_FILTER.reset(tok)
                    with contextlib.suppress(Exception):
                        import torch

                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    trim_host_heap(collect_gc_gen=2)

            wrapped_load_weights._spark_nemochonk_filter_hook = True  # type: ignore[attr-defined]
            loader_cls.load_weights = wrapped_load_weights

    _HOOK_INSTALLED = True
    return True


_KV_PROFILE_HOOK_INSTALLED = False


def install_kv_profile_empty_cache_hook() -> bool:
    """Flush parallel BF12 compiles before `profile_run` and reclaim CUDA + host heap after."""
    global _KV_PROFILE_HOOK_INSTALLED
    if _KV_PROFILE_HOOK_INSTALLED:
        return True
    try:
        import torch
        from vllm.v1.worker import gpu_worker as gw
    except ImportError:
        return False

    worker_cls = getattr(gw, "Worker", None)
    orig = (
        getattr(worker_cls, "determine_available_memory", None)
        if worker_cls is not None
        else None
    )
    if orig is None or getattr(orig, "_spark_nemochonk_kv_empty_cache", False):
        return False

    def wrapped_determine_available_memory(
        self: Any, *args: Any, **kwargs: Any
    ) -> Any:
        with contextlib.suppress(Exception):
            from .bf12_lossless import flush_pending_bf12_compiles

            if flush_pending_bf12_compiles() > 0:
                trim_host_heap(collect_gc_gen=2)

        res = orig(self, *args, **kwargs)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        trim_host_heap()
        logger.info(
            "Spark NemoChonk post-profile UMA cleanup: released temporary CUDA segments and trimmed host heap."
        )
        return res

    wrapped_determine_available_memory._spark_nemochonk_kv_empty_cache = True  # type: ignore[attr-defined]
    worker_cls.determine_available_memory = wrapped_determine_available_memory
    _KV_PROFILE_HOOK_INSTALLED = True
    return True


_MM_WORKER_TRIM_HOOK_INSTALLED = False


def install_mm_encoder_heap_trim_hook() -> bool:
    """Trim `libc10` `mimalloc` + `glibc` heap in `Worker` after multimodal ViT execution."""
    global _MM_WORKER_TRIM_HOOK_INSTALLED
    if _MM_WORKER_TRIM_HOOK_INSTALLED:
        return True
    try:
        from vllm.v1.worker.gpu import model_runner as mr
    except ImportError:
        return False

    runner_cls = getattr(mr, "GPUModelRunner", None)
    for method_name in ("_execute_mm_encoder", "execute_mm_encoder"):
        orig = getattr(runner_cls, method_name, None) if runner_cls is not None else None
        if orig is not None and not getattr(orig, "_spark_nemochonk_mm_trim", False):

            def _make_wrapper(fn: Any) -> Any:
                def wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
                    rss_before = _current_rss_bytes()
                    try:
                        return fn(self, *args, **kwargs)
                    finally:
                        maybe_trim_host_heap(
                            min_interval_s=1.0,
                            baseline_rss_bytes=rss_before,
                            min_rss_delta_bytes=32 << 20,
                        )

                wrapped._spark_nemochonk_mm_trim = True  # type: ignore[attr-defined]
                return wrapped

            setattr(runner_cls, method_name, _make_wrapper(orig))
            _MM_WORKER_TRIM_HOOK_INSTALLED = True
            return True
    return False


class HostHeapTrimMiddleware:
    """Zero-buffering 3-arg ASGI middleware trimming Rank-0 `APIServer` arenas after large requests."""

    def __init__(self, app: Any, *, min_rx_bytes: int = 128 * 1024) -> None:
        self.app = app
        self.min_rx_bytes = int(min_rx_bytes)

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        rx_bytes = 0
        rss_before = _current_rss_bytes()

        async def counted_receive() -> dict[str, Any]:
            nonlocal rx_bytes
            msg = await receive()
            if msg.get("type") == "http.request":
                body = msg.get("body")
                if body:
                    rx_bytes += len(body)
            return msg

        try:
            await self.app(scope, counted_receive, send)
        finally:
            if rx_bytes >= self.min_rx_bytes:
                maybe_trim_host_heap(min_interval_s=0.5, force=True)
            else:
                maybe_trim_host_heap(
                    min_interval_s=1.0,
                    baseline_rss_bytes=rss_before,
                    min_rss_delta_bytes=64 << 20,
                )


_APISERVER_HOOKS_INSTALLED = False


def install_apiserver_heap_trim_hooks() -> bool:
    """Install Rank-0 `APIServer` ASGI + `AsyncLLM.generate` host-heap reclamation hooks."""
    global _APISERVER_HOOKS_INSTALLED
    if _APISERVER_HOOKS_INSTALLED:
        return True

    installed_any = False

    # 1. Hook `AsyncLLM.generate` so multimodal PIL/NumPy/c10 buffers trim right after ZMQ submission!
    with contextlib.suppress(ImportError):
        from vllm.v1.engine import async_llm as allm

        cls = getattr(allm, "AsyncLLM", None)
        orig_gen = getattr(cls, "generate", None) if cls is not None else None
        if orig_gen is not None and not getattr(orig_gen, "_spark_nemochonk_trim", False):

            async def wrapped_generate(
                self: Any, prompt: Any, *args: Any, **kwargs: Any
            ):
                has_mm = isinstance(prompt, dict) and bool(prompt.get("multi_modal_data"))
                rss_before = _current_rss_bytes()
                trimmed_after_submit = False
                try:
                    async for output in orig_gen(self, prompt, *args, **kwargs):
                        if not trimmed_after_submit:
                            trimmed_after_submit = True
                            if has_mm:
                                maybe_trim_host_heap(min_interval_s=0.25, force=True)
                            else:
                                maybe_trim_host_heap(
                                    min_interval_s=0.5,
                                    baseline_rss_bytes=rss_before,
                                    min_rss_delta_bytes=64 << 20,
                                )
                        yield output
                finally:
                    if has_mm:
                        maybe_trim_host_heap(min_interval_s=0.5, force=True)
                    else:
                        maybe_trim_host_heap(
                            min_interval_s=1.0,
                            baseline_rss_bytes=rss_before,
                            min_rss_delta_bytes=64 << 20,
                        )

            wrapped_generate._spark_nemochonk_trim = True  # type: ignore[attr-defined]
            cls.generate = wrapped_generate
            installed_any = True

    # 2. Hook FastAPI / Starlette app middleware registration in vLLM entrypoints.
    for mod_name, fn_name in (
        ("vllm.entrypoints.serve.middleware.register", "init_entrypoints_middleware"),
        ("vllm.entrypoints.launchers.app", "build_app"),
        ("vllm.entrypoints.openai.api_server", "build_app"),
    ):
        with contextlib.suppress(ImportError):
            mod = __import__(mod_name, fromlist=[fn_name])
            orig_fn = getattr(mod, fn_name, None)
            if orig_fn is None or getattr(orig_fn, "_spark_nemochonk_asgi_trim", False):
                continue

            if fn_name == "init_entrypoints_middleware":

                def _wrap_init_mw(fn: Any) -> Any:
                    def wrapped(app: Any, *args: Any, **kwargs: Any) -> Any:
                        res = fn(app, *args, **kwargs)
                        if not getattr(app, "_spark_nemochonk_trim_mw", False):
                            app.add_middleware(HostHeapTrimMiddleware)
                            app._spark_nemochonk_trim_mw = True
                        return res

                    wrapped._spark_nemochonk_asgi_trim = True  # type: ignore[attr-defined]
                    return wrapped

                setattr(mod, fn_name, _wrap_init_mw(orig_fn))
            else:

                def _wrap_build_app(fn: Any) -> Any:
                    def wrapped(*args: Any, **kwargs: Any) -> Any:
                        app = fn(*args, **kwargs)
                        if hasattr(app, "add_middleware") and not getattr(
                            app, "_spark_nemochonk_trim_mw", False
                        ):
                            app.add_middleware(HostHeapTrimMiddleware)
                            app._spark_nemochonk_trim_mw = True
                        return app

                    wrapped._spark_nemochonk_asgi_trim = True  # type: ignore[attr-defined]
                    return wrapped

                setattr(mod, fn_name, _wrap_build_app(orig_fn))
            installed_any = True

    _APISERVER_HOOKS_INSTALLED = installed_any
    return installed_any


__all__ = [
    "HostHeapTrimMiddleware",
    "direct_safetensors_weights_iterator",
    "drop_file_page_cache",
    "install_apiserver_heap_trim_hooks",
    "install_fadvise_safetensors_hook",
    "install_kv_profile_empty_cache_hook",
    "install_mm_encoder_heap_trim_hook",
    "load_direct_pread_lib",
    "maybe_trim_host_heap",
    "page_cache_safe_safetensors_iterator",
    "trim_host_heap",
]
