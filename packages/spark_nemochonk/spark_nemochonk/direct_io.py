# SPDX-License-Identifier: Apache-2.0
"""TP-shard-only `O_DIRECT` + `io_uring` / multi-thread registered `mlock` bounce-ring
safetensors loader, pinned-KV `profile_run` bypass, and UMA host-heap reclaimer.

Attribution & Lineage:
- Modeled on Christopher Owen's `--load-format direct` architecture in
  `christopherowen/spark-ds41f` (`packages/spark_ds41/spark_ds41/direct_io/`
  `direct_loader.py`, `_checkpoint.py`, `_batch.c`, `_bounce.c`, `weight_transfer.py`
  @ `408d19a23`, Apache-2.0), plus Christopher Owen's commits:
  - `29250b971`: lock host bounce rings with `mlock()` before `cudaHostRegister()`
    and `munlock()` after `cudaHostUnregister()`;
  - `7deaa6a65`: skip redundant throwaway `model_runner.profile_run()` when
    `kv_cache_memory_bytes` is pinned and no `@support_torch_compile` Inductor
    submodule requires profiling compilation (`CompilationMode.NONE`).

On NVIDIA DGX Spark (GB10), CPU page cache, `glibc` `ptmalloc` arenas, PyTorch
`c10::alloc_cpu` (`mimalloc`) segments, and GPU allocations share one 128 GB
LPDDR5X unified pool.

This module provides:
1. **TP-Shard-Only `O_DIRECT` + `io_uring` / Registered `mlock` Bounce-Ring Loader**
   (`DirectShardSession` + `csrc/direct_pread.c` -> `/opt/spark-nemochonk/libdirect_pread.so`):
   - Parses `.safetensors` JSON headers via `O_DIRECT` without reading payload bytes.
   - Yields lightweight `device="meta"` checkpoint views that route through
     `pad_and_permute_nemochonk_weight()` / `pad_and_permute_nemochonk_vision_weight()`
     (`tp_padding.py` / `placement.py`) with **zero full-tensor CPU allocations or
     `torch.cat`/`.chunk()` copies**, and records only the exact `(file_offset, byte_len)`
     sub-ranges belonging to `tp_rank` (`~80.5 GiB`/rank on `TP=3` instead of `240.52 GiB`/rank).
   - Streams those sub-ranges directly into pre-allocated CUDA (or CPU) parameter shards
     through a `16 x 1 MiB` (`16 MiB`) `mlock`ed + `cudaHostRegister`ed bounce ring
     (`io_uring` fixed buffers on Linux NVMe, multi-threaded `pread` fallback elsewhere)
     with `0x7F` (`UE8M0` `1.0`) scale padding on light uneven-TP shards and lossless
     automatic full-tensor fallback for any custom/unexpected tensor transformation.
2. **Pinned-KV `profile_run()` Bypass (`VLLM_NEMOCHONK_SKIP_PINNED_KV_PROFILE="1"`):**
   - Skips the redundant dummy ViT + `max_num_batched_tokens` `profile_run()` when
     `cache_config.kv_cache_memory_bytes` is pinned and `CompilationMode.NONE` (or no
     active compiled submodule exists), while preserving `reclaim_uma_memory()`.
3. **`reclaim_uma_memory()` & `trim_host_heap()` (`mi_collect(True)` + `malloc_trim(0)`):**
   - Reclaims temporary CUDA segments and host `mimalloc`/`ptmalloc` arenas across
     `Worker` and Rank-0 `APIServer`.
"""

from __future__ import annotations

from array import array
from collections.abc import Callable, Iterable, Iterator, Sequence
import concurrent.futures
import contextlib
import contextvars
import ctypes
from dataclasses import dataclass
import functools
import gc
import hashlib
from itertools import product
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

_TRANSFORM_RAW = 0
_TRANSFORM_BF16_TO_F32 = 1
_FLUSH_DESCRIPTOR_THRESHOLD = 16384
_FLUSH_PAYLOAD_BYTES_THRESHOLD = 2 * (1024**3)

_ACTIVE_TENSOR_FILTER: contextvars.ContextVar[Callable[[str], bool] | None] = (
    contextvars.ContextVar("spark_nemochonk_tensor_filter", default=None)
)
_ACTIVE_SHARD_SESSION: contextvars.ContextVar[DirectShardSession | None] = (
    contextvars.ContextVar("spark_nemochonk_direct_shard_session", default=None)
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


def reclaim_uma_memory(device: Any = None, *, synchronize: bool = True) -> bool:
    """Full UMA reclamation (`gc.collect` + CUDA `empty_cache` + `mi_collect` + `malloc_trim`)."""
    gc.collect()
    with contextlib.suppress(Exception):
        import torch

        if torch.cuda.is_available():
            if synchronize:
                if device is not None:
                    torch.cuda.synchronize(device)
                else:
                    torch.cuda.synchronize()
            torch.cuda.empty_cache()
    return trim_host_heap()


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


class _DpBounceStatsC(ctypes.Structure):
    _fields_ = [
        ("physical_bytes", ctypes.c_uint64),
        ("header_physical_bytes", ctypes.c_uint64),
        ("bounced_bytes", ctypes.c_uint64),
        ("strided_bytes", ctypes.c_uint64),
        ("reads", ctypes.c_uint64),
        ("io_uring_submits", ctypes.c_uint64),
        ("batches", ctypes.c_uint64),
        ("descriptors", ctypes.c_uint64),
        ("ring_bytes", ctypes.c_uint64),
        ("max_inflight", ctypes.c_uint32),
        ("using_io_uring", ctypes.c_uint32),
        ("mem_locked", ctypes.c_uint32),
        ("cuda_registered", ctypes.c_uint32),
        ("execution_seconds", ctypes.c_double),
    ]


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
        cu64 = ctypes.c_uint64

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

        if hasattr(lib, "dp_bounce_abi_version"):
            lib.dp_bounce_abi_version.argtypes = []
            lib.dp_bounce_abi_version.restype = ci
            lib.dp_bounce_create.argtypes = [ci, ci, ci]
            lib.dp_bounce_create.restype = vp
            lib.dp_bounce_destroy.argtypes = [vp]
            lib.dp_bounce_destroy.restype = None
            lib.dp_bounce_read_header.argtypes = [vp, ci, ci, ci64, ci64, ci64, vp]
            lib.dp_bounce_read_header.restype = ci
            lib.dp_bounce_execute.argtypes = [
                vp,
                ctypes.POINTER(cu64),
                csz,
                cu64,
            ]
            lib.dp_bounce_execute.restype = ci
            lib.dp_bounce_get_stats.argtypes = [vp, ctypes.POINTER(_DpBounceStatsC)]
            lib.dp_bounce_get_stats.restype = ci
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
            cand = _configure_dp_lib(ctypes.CDLL(env_path))
            if cand is not None and hasattr(cand, "dp_bounce_create"):
                _DP_LIB = cand
                return _DP_LIB

    c_src = Path(__file__).resolve().parent / "csrc" / "direct_pread.c"
    if c_src.is_file():
        digest = hashlib.sha256(c_src.read_bytes()).hexdigest()[:16]
        out_so = Path(tempfile.gettempdir()) / f"libdirect_pread_{os.getuid()}_{digest}.so"
        if not out_so.is_file():
            tmp_so = out_so.with_suffix(f".{os.getpid()}.tmp.so")
            cmd = [
                "cc",
                "-O3",
                "-std=c11",
                "-shared",
                "-fPIC",
                "-pthread",
                str(c_src),
                "-o",
                str(tmp_so),
            ]
            if sys.platform == "linux":
                cmd.insert(-2, "-ldl")
            with contextlib.suppress(Exception):
                subprocess.run(cmd, check=True, capture_output=True, timeout=20)
                if tmp_so.is_file():
                    os.replace(tmp_so, out_so)
            with contextlib.suppress(OSError):
                tmp_so.unlink(missing_ok=True)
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
    if hasattr(torch, "float8_e8m0fnu"):
        mapping["F8_E8M0"] = torch.float8_e8m0fnu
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


def _contiguous_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    if not shape:
        return ()
    strides = [1] * len(shape)
    acc = 1
    for i in range(len(shape) - 1, -1, -1):
        strides[i] = acc
        acc *= max(1, int(shape[i]))
    return tuple(strides)


def _numel(shape: tuple[int, ...]) -> int:
    prod = 1
    for d in shape:
        prod *= d
    return prod


# ---------------------------------------------------------------------------
# Candidate-5 TP-Shard-Only Direct Bounce-Ring Session & Virtual Meta Routing
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RawCheckpointSource:
    """Immutable descriptor of an unpadded tensor inside a `.safetensors` shard."""

    name: str
    shard_path: str
    fd: int
    is_direct: int
    file_size: int
    offset: int
    nbytes: int
    shape: tuple[int, ...]
    dtype: Any


@dataclass(frozen=True)
class VirtualSectionSpec:
    """One logical section along `dim` of a padded/water-fill-permuted checkpoint tensor."""

    orig_size: int
    padded_size: int
    tp_size: int
    perm: tuple[int, ...] | None
    fill_value: int | float = 0
    sharded: bool = True
    virtual_shard_size: int | None = None

    @property
    def effective_virtual_size(self) -> int:
        if (
            self.virtual_shard_size is not None
            and self.sharded
            and self.tp_size > 1
        ):
            return int(self.virtual_shard_size) * int(self.tp_size)
        return int(self.padded_size)


@dataclass(frozen=True)
class VirtualPaddedCheckpointSource:
    """Zero-copy virtual padded & water-fill-permuted checkpoint tensor view."""

    base: RawCheckpointSource
    dim: int
    padded_shape: tuple[int, ...]
    padded_strides: tuple[int, ...]
    sections: tuple[VirtualSectionSpec, ...]


def get_active_direct_shard_session() -> DirectShardSession | None:
    return _ACTIVE_SHARD_SESSION.get()


def try_register_padded_meta_tensor(
    tensor: Any,
    *,
    dim: int,
    orig_size: int,
    padded_size: int,
    tp_size: int,
    perm: tuple[int, ...] | None,
    fill_value: int | float = 0,
    virtual_shard_size: int | None = None,
) -> Any | None:
    """Register a single-section virtual pad+permute on `tensor` without CPU allocation."""
    session = _ACTIVE_SHARD_SESSION.get()
    if session is None:
        return None
    return session.register_virtual_padded(
        tensor,
        dim=dim,
        sections=(
            VirtualSectionSpec(
                orig_size=orig_size,
                padded_size=padded_size,
                tp_size=tp_size,
                perm=perm,
                fill_value=fill_value,
                sharded=True,
                virtual_shard_size=virtual_shard_size,
            ),
        ),
    )


def try_register_multisection_meta_tensor(
    tensor: Any,
    *,
    dim: int,
    sections: Sequence[VirtualSectionSpec],
) -> Any | None:
    """Register a multi-section virtual pad+permute (e.g. fused `wqkv_gate` / `qkv_proj`)."""
    session = _ACTIVE_SHARD_SESSION.get()
    if session is None:
        return None
    return session.register_virtual_padded(
        tensor,
        dim=dim,
        sections=tuple(sections),
    )


def _encode_fd_flags(
    fd: int,
    *,
    is_direct: int,
    dst_is_cuda: bool,
    transform: int,
) -> int:
    return (
        (int(fd) & 0xFFFFFFFF)
        | ((1 if is_direct else 0) << 32)
        | ((1 if dst_is_cuda else 0) << 33)
        | ((int(transform) & 0xFF) << 40)
    )


def _raw_view_records(
    base: RawCheckpointSource,
    src_view: torch.Tensor,
    dst: torch.Tensor,
    *,
    expand_bf16: bool,
) -> list[tuple[int, int, int, int, int, int, int, int]] | None:
    """Build 8-word C bounce-ring descriptors copying `src_view` of `base` into `dst`."""
    elem_sz = int(base.dtype.itemsize)
    if (
        src_view._version != 0
        or int(src_view.element_size()) != elem_sz
        or src_view.is_neg()
        or src_view.is_conj()
        or dst.is_neg()
        or dst.is_conj()
        or tuple(src_view.shape) != tuple(dst.shape)
        or any(s < 0 for s in (*src_view.stride(), *dst.stride()))
    ):
        return None

    numel = int(src_view.numel())
    if numel == 0:
        return []

    byte_off = int(src_view.storage_offset()) * elem_sz
    extent = (
        1
        + sum(
            (int(sz) - 1) * int(st)
            for sz, st in zip(src_view.shape, src_view.stride())
        )
    ) * elem_sz
    if byte_off < 0 or byte_off + extent > base.nbytes:
        return None

    elements = 1
    axis = src_view.ndim - 1
    while axis >= 0:
        sz = int(src_view.shape[axis])
        if sz != 1 and (
            int(src_view.stride(axis)) != elements or int(dst.stride(axis)) != elements
        ):
            break
        elements *= sz
        axis -= 1

    rows = int(src_view.shape[axis]) if axis >= 0 else 1
    src_stride = int(src_view.stride(axis)) * elem_sz if axis >= 0 else 0
    dst_elem_sz = int(dst.element_size())
    dst_stride = int(dst.stride(axis)) * dst_elem_sz if axis >= 0 else 0
    row_bytes = elements * elem_sz
    if rows > 1 and (
        src_stride < row_bytes
        or dst_stride < row_bytes * (2 if expand_bf16 else 1)
    ):
        return None

    flags = _encode_fd_flags(
        base.fd,
        is_direct=base.is_direct,
        dst_is_cuda=(dst.device.type == "cuda"),
        transform=_TRANSFORM_BF16_TO_F32 if expand_bf16 else _TRANSFORM_RAW,
    )
    outer = tuple(int(s) for s in src_view.shape[:axis]) if axis >= 0 else ()
    src_strides = tuple(int(s) for s in src_view.stride())
    dst_strides = tuple(int(s) for s in dst.stride())
    base_dst_ptr = int(dst.data_ptr())

    out: list[tuple[int, int, int, int, int, int, int, int]] = []
    for idx_tuple in product(*(range(s) for s in outer)):
        s_delta = sum(i * s for i, s in zip(idx_tuple, src_strides)) * elem_sz
        d_delta = sum(i * s for i, s in zip(idx_tuple, dst_strides)) * dst_elem_sz
        out.append(
            (
                flags,
                base.file_size,
                base.offset + byte_off + s_delta,
                row_bytes,
                base_dst_ptr + d_delta,
                rows,
                src_stride,
                dst_stride,
            )
        )
    return out


class DirectShardSession:
    """Scoped TP-shard-only `O_DIRECT` + `io_uring`/bounce-ring weight loading session."""

    def __init__(
        self,
        *,
        device: Any = None,
        io_threads: int | None = None,
        prefer_direct: bool = True,
        prefer_uring: bool | None = None,
        tensor_filter: Callable[[str], bool] | None = None,
    ) -> None:
        import torch

        if device is None:
            self.device = torch.device("cuda", torch.cuda.current_device()) if (
                torch.cuda.is_available() and torch.cuda.is_initialized()
            ) else torch.device("cpu")
        else:
            self.device = torch.device(device)

        self.cuda_device_index = (
            int(
                torch.cuda.current_device()
                if self.device.index is None
                else self.device.index
            )
            if self.device.type == "cuda"
            else -1
        )
        raw_threads = (
            io_threads
            if io_threads is not None
            else int(os.environ.get("VLLM_NEMOCHONK_IO_THREADS", "8"))
        )
        self.io_threads = max(1, min(int(raw_threads), 16))
        self.prefer_direct = bool(prefer_direct)
        self.prefer_uring = (
            (os.environ.get("VLLM_NEMOCHONK_DISABLE_IO_URING", "0") != "1")
            if prefer_uring is None
            else bool(prefer_uring)
        )
        self.tensor_filter = tensor_filter

        self._lib = load_direct_pread_lib()
        self._ring: int | None = None
        if self._lib is not None and hasattr(self._lib, "dp_bounce_create"):
            ptr = self._lib.dp_bounce_create(
                self.cuda_device_index,
                self.io_threads,
                1 if self.prefer_uring else 0,
            )
            self._ring = int(ptr) if ptr else None

        self._sources: dict[
            int, tuple[Any, RawCheckpointSource | VirtualPaddedCheckpointSource]
        ] = {}
        self._open_fds: dict[int, tuple[int, str, int]] = {}  # fd -> (is_direct, path, file_size)
        self._fds_pending_close: list[int] = []
        self._records = array("Q")
        self._queued_payload_bytes = 0
        self._retained_destinations: list[torch.Tensor] = []
        self._dirty_storage_cdatas: set[int] = set()

        self._ctx_token: contextvars.Token[DirectShardSession | None] | None = None
        self._dispatch_mode: Any = None
        self._in_internal_op = False
        self._t0 = 0.0

        # Telemetry counters:
        self.total_checkpoint_bytes = 0
        self.payload_bytes = 0
        self.padded_fill_bytes = 0
        self.fallback_bytes = 0
        self.fallback_tensors = 0
        self.loaded_tensors = 0
        self.shards_opened = 0
        self.direct_shards = 0
        self._py_physical_bytes = 0
        self._py_header_bytes = 0
        self._py_reads = 0

    def __enter__(self) -> DirectShardSession:
        self._t0 = time.perf_counter()
        self._ctx_token = _ACTIVE_SHARD_SESSION.set(self)
        self._dispatch_mode = _build_direct_copy_dispatch_mode(self)
        self._dispatch_mode.__enter__()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        try:
            if exc_type is None:
                self.flush()
        finally:
            if self._dispatch_mode is not None:
                with contextlib.suppress(Exception):
                    self._dispatch_mode.__exit__(exc_type, exc, tb)
                self._dispatch_mode = None
            if self._ctx_token is not None:
                _ACTIVE_SHARD_SESSION.reset(self._ctx_token)
                self._ctx_token = None
            self.close()

    def close(self) -> None:
        self._records = array("Q")
        self._queued_payload_bytes = 0
        self._retained_destinations.clear()
        self._dirty_storage_cdatas.clear()
        self._sources.clear()
        self._fds_pending_close.clear()

        for fd, (is_direct, _, _) in list(self._open_fds.items()):
            self._close_fd_now(fd, is_direct)
        self._open_fds.clear()

        if self._ring is not None and self._lib is not None:
            self._lib.dp_bounce_destroy(self._ring)
            self._ring = None

    def _open_shard(self, shard_path: str) -> tuple[int, int, int]:
        if self._lib is not None:
            is_direct_c = ctypes.c_int(0)
            fsize_c = ctypes.c_int64(0)
            fd = int(
                self._lib.dp_open_shard(
                    shard_path.encode("utf-8"),
                    1 if self.prefer_direct else 0,
                    ctypes.byref(is_direct_c),
                    ctypes.byref(fsize_c),
                )
            )
            if fd < 0:
                raise OSError(-fd, f"dp_open_shard failed on {shard_path}")
            is_direct = int(is_direct_c.value)
            fsize = int(fsize_c.value)
        else:
            fd = os.open(shard_path, os.O_RDONLY)
            is_direct = 0
            fsize = int(os.fstat(fd).st_size)
        self._open_fds[fd] = (is_direct, shard_path, fsize)
        self.shards_opened += 1
        if is_direct:
            self.direct_shards += 1
        return fd, is_direct, fsize

    def _close_fd_now(self, fd: int, is_direct: int) -> None:
        if self._lib is not None:
            self._lib.dp_close_shard(fd, is_direct)
        else:
            if not is_direct and hasattr(os, "posix_fadvise"):
                with contextlib.suppress(OSError):
                    os.posix_fadvise(fd, 0, 0, _FADV_DONTNEED)
            with contextlib.suppress(OSError):
                os.close(fd)

    def _read_exact_bytes(
        self,
        fd: int,
        is_direct: int,
        file_size: int,
        offset: int,
        length: int,
        *,
        is_header: bool = False,
    ) -> bytes:
        if length == 0:
            return b""
        if self._ring is not None and self._lib is not None:
            buf = (ctypes.c_uint8 * length)()
            rc = int(
                self._lib.dp_bounce_read_header(
                    self._ring, fd, is_direct, file_size, offset, length, ctypes.byref(buf)
                )
            )
            if rc != 0:
                raise OSError(-rc, f"dp_bounce_read_header failed at offset={offset} len={length}")
            return bytes(buf)
        data = os.pread(fd, length, offset)
        if len(data) != length:
            raise OSError(f"Short pread at offset={offset}: got {len(data)}/{length}")
        if is_header:
            self._py_header_bytes += length
        else:
            self._py_physical_bytes += length
            self._py_reads += 1
        if not is_direct and hasattr(os, "posix_fadvise"):
            with contextlib.suppress(OSError):
                os.posix_fadvise(fd, offset, length, _FADV_DONTNEED)
        return data

    def register_virtual_padded(
        self,
        tensor: torch.Tensor,
        *,
        dim: int,
        sections: tuple[VirtualSectionSpec, ...],
    ) -> torch.Tensor | None:
        import torch

        if tensor.device.type != "meta":
            return None
        entry = self._sources.get(int(tensor.untyped_storage()._cdata))
        if entry is None:
            return None
        _, src = entry
        if not isinstance(src, RawCheckpointSource):
            return None
        ndim = len(src.shape)
        norm_dim = dim if dim >= 0 else ndim + dim
        if norm_dim < 0 or norm_dim >= ndim:
            return None
        if (
            int(tensor.storage_offset()) != 0
            or tuple(int(d) for d in tensor.shape) != src.shape
            or not tensor.is_contiguous()
        ):
            return None
        total_orig = sum(int(s.orig_size) for s in sections)
        if total_orig != src.shape[norm_dim]:
            return None
        total_padded = sum(s.effective_virtual_size for s in sections)
        padded_shape = tuple(
            total_padded if ax == norm_dim else src.shape[ax]
            for ax in range(ndim)
        )
        prev_internal = self._in_internal_op
        self._in_internal_op = True
        try:
            padded_meta = torch.empty(padded_shape, dtype=tensor.dtype, device="meta")
            storage = padded_meta.untyped_storage()
            self._sources[int(storage._cdata)] = (
                storage,
                VirtualPaddedCheckpointSource(
                    base=src,
                    dim=norm_dim,
                    padded_shape=padded_shape,
                    padded_strides=_contiguous_strides(padded_shape),
                    sections=sections,
                ),
            )
            return padded_meta
        finally:
            self._in_internal_op = prev_internal

    def _fill_pad_slice(
        self,
        dst_slice: torch.Tensor,
        src_dtype: Any,
        fill_value: int | float,
    ) -> None:
        import torch

        nbytes = int(dst_slice.numel() * dst_slice.element_size())
        if nbytes == 0:
            return
        self.padded_fill_bytes += nbytes
        prev_internal = self._in_internal_op
        self._in_internal_op = True
        try:
            if src_dtype == torch.uint8 and int(dst_slice.element_size()) == 1:
                dst_slice.view(torch.uint8).fill_(int(fill_value))
            elif fill_value == 0:
                dst_slice.zero_()
            else:
                dst_slice.fill_(fill_value)
        finally:
            self._in_internal_op = prev_internal

    def _enqueue_raw_view(
        self,
        dst: torch.Tensor,
        base: RawCheckpointSource,
        src_view: torch.Tensor,
    ) -> bool:
        import torch

        numel = int(src_view.numel())
        if numel == 0:
            return True

        expand_bf16 = (
            base.dtype == torch.bfloat16 and dst.dtype == torch.float32
        )
        same_layout_bytes = (
            dst.dtype == base.dtype
            or (
                int(base.dtype.itemsize) == 1
                and int(dst.element_size()) == 1
                and base.dtype in (torch.uint8, torch.int8)
            )
        )
        if not (same_layout_bytes or expand_bf16):
            return False
        if dst.device.type == "cuda" and self.cuda_device_index >= 0:
            dst_idx = (
                torch.cuda.current_device()
                if dst.device.index is None
                else int(dst.device.index)
            )
            if dst_idx != self.cuda_device_index:
                return False

        recs = _raw_view_records(base, src_view, dst, expand_bf16=expand_bf16)
        if recs is None:
            return False
        for rec in recs:
            self._records.extend(rec)
        nbytes = numel * int(base.dtype.itemsize)
        self._queued_payload_bytes += nbytes
        self.payload_bytes += nbytes
        self._retained_destinations.append(dst)
        self._dirty_storage_cdatas.add(int(dst.untyped_storage()._cdata))

        if (
            len(self._records) // 8 >= _FLUSH_DESCRIPTOR_THRESHOLD
            or self._queued_payload_bytes >= _FLUSH_PAYLOAD_BYTES_THRESHOLD
        ):
            self.flush()
        return True

    def _route_virtual_padded_copy(
        self,
        dst: torch.Tensor,
        src_view: torch.Tensor,
        vsrc: VirtualPaddedCheckpointSource,
    ) -> bool:
        import torch

        base = vsrc.base
        elem_sz = int(base.dtype.itemsize)
        dim = vsrc.dim
        if (
            src_view._version != 0
            or int(src_view.element_size()) != elem_sz
            or src_view.is_neg()
            or src_view.is_conj()
            or dst.is_neg()
            or dst.is_conj()
            or dst.ndim != src_view.ndim
            or any(s < 0 for s in (*src_view.stride(), *dst.stride()))
            or src_view.ndim != len(vsrc.padded_shape)
            or any(
                int(src_view.shape[ax]) != int(dst.shape[ax])
                for ax in range(src_view.ndim)
                if ax != dim
            )
        ):
            return False

        src_dim_len = int(src_view.shape[dim])
        dst_dim_len = int(dst.shape[dim])
        pretrim_dst_mismatch = dst_dim_len != src_dim_len
        if pretrim_dst_mismatch and not (0 < dst_dim_len < src_dim_len):
            return False

        if int(src_view.numel()) == 0 or int(dst.numel()) == 0:
            return not pretrim_dst_mismatch

        for ax in range(len(vsrc.padded_shape)):
            if int(src_view.shape[ax]) > 1 and int(src_view.stride(ax)) != vsrc.padded_strides[ax]:
                return False

        rem = int(src_view.storage_offset())
        starts: list[int] = []
        for p_len, c_stride in zip(vsrc.padded_shape, vsrc.padded_strides):
            if p_len <= 1:
                starts.append(0)
            else:
                starts.append(rem // c_stride)
                rem = rem % c_stride
        if rem != 0:
            return False

        lengths = [int(d) for d in src_view.shape]
        for ax, (st, ln, p_len) in enumerate(zip(starts, lengths, vsrc.padded_shape)):
            if st < 0 or st + ln > p_len:
                return False

        # Pre-validate dtype compatibility before mutating any padding slices on `dst`.
        expand_bf16 = base.dtype == torch.bfloat16 and dst.dtype == torch.float32
        same_layout_bytes = (
            dst.dtype == base.dtype
            or (
                elem_sz == 1
                and int(dst.element_size()) == 1
                and base.dtype in (torch.uint8, torch.int8)
            )
        )
        if not (same_layout_bytes or expand_bf16):
            return False

        prev_internal = self._in_internal_op
        self._in_internal_op = True
        try:
            base_view = torch.empty(base.shape, dtype=base.dtype, device="meta")
            for ax in range(len(base.shape)):
                if ax != vsrc.dim and (starts[ax] != 0 or lengths[ax] != base.shape[ax]):
                    base_view = base_view.narrow(ax, starts[ax], lengths[ax])
        finally:
            self._in_internal_op = prev_internal

        p_start = starts[dim]
        p_end = p_start + lengths[dim]

        # When `dst` is a pre-trimmed uneven-TP light shard (`dst.shape[dim] == real_per_rank`,
        # e.g. 2048 vs 2560 on TP=3, 1024 vs 1536 on TP=5, 768 vs 1280 on TP=6) while `src_view`
        # still spans a full padded virtual shard (`orig_hi > sec.orig_size`), route the exact
        # `real_per_rank` disk slice directly into `dst` with 0 pad-fill writes and 0 fallbacks.
        if pretrim_dst_mismatch:
            if len(vsrc.sections) != 1:
                return False
            sec0 = vsrc.sections[0]
            if not sec0.sharded or sec0.tp_size <= 1:
                return False
            orig_shard_w0 = sec0.padded_size // sec0.tp_size
            virt_shard_w0 = (
                int(sec0.virtual_shard_size)
                if sec0.virtual_shard_size is not None
                else orig_shard_w0
            )
            if p_start % virt_shard_w0 != 0 or (p_end - p_start) != virt_shard_w0:
                return False
            r0 = p_start // virt_shard_w0
            perm0 = sec0.perm if sec0.perm is not None else tuple(range(sec0.tp_size))
            if not (0 <= r0 < len(perm0)):
                return False
            orig_lo0 = perm0[r0] * orig_shard_w0
            orig_hi0 = orig_lo0 + virt_shard_w0
            real_per_rank = max(0, sec0.orig_size - orig_lo0)
            if orig_hi0 <= sec0.orig_size or dst_dim_len != real_per_rank:
                return False
            prev_internal = self._in_internal_op
            self._in_internal_op = True
            try:
                s_sub0 = base_view.narrow(dim, orig_lo0, real_per_rank)
            finally:
                self._in_internal_op = prev_internal
            return self._enqueue_raw_view(dst, base, s_sub0)

        sec_pad_cursor = 0
        sec_orig_cursor = 0

        for sec in vsrc.sections:
            sec_p0 = sec_pad_cursor
            sec_p1 = sec_p0 + sec.effective_virtual_size
            sec_o0 = sec_orig_cursor
            sec_pad_cursor = sec_p1
            sec_orig_cursor += sec.orig_size

            ov_lo = max(p_start, sec_p0)
            ov_hi = min(p_end, sec_p1)
            if ov_lo >= ov_hi:
                continue

            s_lo = ov_lo - sec_p0
            s_hi = ov_hi - sec_p0

            if not sec.sharded or sec.tp_size <= 1:
                dst_base_d = ov_lo - p_start
                if s_lo < sec.orig_size:
                    v_lo = s_lo
                    v_hi = min(s_hi, sec.orig_size)
                    v_w = v_hi - v_lo
                    prev_internal = self._in_internal_op
                    self._in_internal_op = True
                    try:
                        d_sub = dst.narrow(dim, dst_base_d, v_w)
                        s_sub = base_view.narrow(dim, sec_o0 + v_lo, v_w)
                    finally:
                        self._in_internal_op = prev_internal
                    if not self._enqueue_raw_view(d_sub, base, s_sub):
                        return False
                if s_hi > sec.orig_size:
                    pad_d = dst_base_d + max(0, sec.orig_size - s_lo)
                    pad_w = s_hi - max(s_lo, sec.orig_size)
                    prev_internal = self._in_internal_op
                    self._in_internal_op = True
                    try:
                        d_pad = dst.narrow(dim, pad_d, pad_w)
                    finally:
                        self._in_internal_op = prev_internal
                    self._fill_pad_slice(d_pad, base.dtype, sec.fill_value)
                continue

            orig_shard_w = sec.padded_size // sec.tp_size
            shard_w = (
                int(sec.virtual_shard_size)
                if sec.virtual_shard_size is not None
                else orig_shard_w
            )
            perm = sec.perm if sec.perm is not None else tuple(range(sec.tp_size))
            r_first = s_lo // shard_w
            r_last = (s_hi - 1) // shard_w
            for r in range(r_first, r_last + 1):
                b_lo = max(s_lo, r * shard_w)
                b_hi = min(s_hi, (r + 1) * shard_w)
                rel_lo = b_lo - r * shard_w
                rel_hi = b_hi - r * shard_w
                dst_base_d = (sec_p0 + b_lo) - p_start

                logical_shard = perm[r]
                orig_lo = logical_shard * orig_shard_w + rel_lo
                orig_hi = logical_shard * orig_shard_w + rel_hi

                if orig_lo < sec.orig_size:
                    v_lo = orig_lo
                    v_hi = min(orig_hi, sec.orig_size)
                    v_w = v_hi - v_lo
                    prev_internal = self._in_internal_op
                    self._in_internal_op = True
                    try:
                        d_sub = dst.narrow(dim, dst_base_d, v_w)
                        s_sub = base_view.narrow(dim, sec_o0 + v_lo, v_w)
                    finally:
                        self._in_internal_op = prev_internal
                    if not self._enqueue_raw_view(d_sub, base, s_sub):
                        return False
                if orig_hi > sec.orig_size:
                    pad_d = dst_base_d + max(0, sec.orig_size - orig_lo)
                    pad_w = orig_hi - max(orig_lo, sec.orig_size)
                    prev_internal = self._in_internal_op
                    self._in_internal_op = True
                    try:
                        d_pad = dst.narrow(dim, pad_d, pad_w)
                    finally:
                        self._in_internal_op = prev_internal
                    self._fill_pad_slice(d_pad, base.dtype, sec.fill_value)
        return True

    def materialize_meta_tensor(self, meta_view: torch.Tensor) -> torch.Tensor:
        """Lossless full-tensor `O_DIRECT` CPU materialization fallback for custom ops/shapes."""
        import torch

        entry = self._sources.get(int(meta_view.untyped_storage()._cdata))
        if entry is None:
            raise RuntimeError(
                f"Cannot materialize unregistered meta tensor of shape {tuple(meta_view.shape)}"
            )
        _, src = entry
        base = src.base if isinstance(src, VirtualPaddedCheckpointSource) else src
        raw_bytes = self._read_exact_bytes(
            base.fd, base.is_direct, base.file_size, base.offset, base.nbytes
        )
        self.fallback_bytes += base.nbytes
        self.fallback_tensors += 1

        prev_internal = self._in_internal_op
        self._in_internal_op = True
        try:
            cnt = _numel(base.shape)
            if cnt == 0:
                cpu_full = torch.empty(base.shape, dtype=base.dtype, device="cpu")
            else:
                buf = bytearray(raw_bytes)
                cpu_full = (
                    torch.frombuffer(memoryview(buf), dtype=base.dtype, count=cnt)
                    .view(base.shape)
                    .clone()
                )
            if isinstance(src, VirtualPaddedCheckpointSource):
                dim = src.dim
                parts_orig = [s.orig_size for s in src.sections]
                splits = torch.split(cpu_full, parts_orig, dim=dim)
                rebuilt: list[torch.Tensor] = []
                for sub_t, sec in zip(splits, src.sections):
                    cur = sub_t
                    if sec.orig_size < sec.padded_size:
                        pad_shape = list(cur.shape)
                        pad_shape[dim] = sec.padded_size - sec.orig_size
                        if sec.fill_value == 0:
                            pad_t = torch.zeros(pad_shape, dtype=cur.dtype)
                        else:
                            pad_t = torch.full(pad_shape, sec.fill_value, dtype=cur.dtype)
                        cur = torch.cat((cur, pad_t), dim=dim)
                    if sec.sharded and sec.tp_size > 1:
                        chunks = cur.chunk(sec.tp_size, dim=dim)
                        perm = sec.perm if sec.perm is not None else tuple(range(sec.tp_size))
                        if sec.virtual_shard_size is not None:
                            v_w = int(sec.virtual_shard_size)
                            cur = torch.cat(
                                [chunks[perm[r]].narrow(dim, 0, v_w) for r in range(sec.tp_size)],
                                dim=dim,
                            )
                        elif perm != tuple(range(sec.tp_size)):
                            cur = torch.cat([chunks[perm[r]] for r in range(sec.tp_size)], dim=dim)
                    rebuilt.append(cur)
                cpu_full = (
                    rebuilt[0].contiguous()
                    if len(rebuilt) == 1
                    else torch.cat(rebuilt, dim=dim).contiguous()
                )

            if meta_view.dtype != cpu_full.dtype and int(meta_view.element_size()) == int(
                cpu_full.element_size()
            ):
                cpu_full = cpu_full.view(meta_view.dtype)
            return torch.as_strided(
                cpu_full,
                tuple(int(d) for d in meta_view.shape),
                tuple(int(s) for s in meta_view.stride()),
                int(meta_view.storage_offset()),
            )
        finally:
            self._in_internal_op = prev_internal

    def handle_copy(self, dst: torch.Tensor, src: torch.Tensor) -> torch.Tensor | None:
        """Intercept `dst.copy_(src)` when `src` is a session-managed `meta` tensor."""
        import torch

        if src.device.type != "meta":
            if int(src.untyped_storage()._cdata) in self._dirty_storage_cdatas:
                self.flush()
            return None

        entry = self._sources.get(int(src.untyped_storage()._cdata))
        if entry is None:
            return None
        _, source_desc = entry

        ok = False
        if isinstance(source_desc, RawCheckpointSource):
            ok = self._enqueue_raw_view(dst, source_desc, src)
        elif isinstance(source_desc, VirtualPaddedCheckpointSource):
            ok = self._route_virtual_padded_copy(dst, src, source_desc)

        if not ok:
            # Clean lossless fallback: materialize on CPU and run PyTorch's native copy_.
            self.flush()
            cpu_src = self.materialize_meta_tensor(src)
            prev_internal = self._in_internal_op
            self._in_internal_op = True
            try:
                dst.copy_(cpu_src)
            finally:
                self._in_internal_op = prev_internal
        self.loaded_tensors += 1
        with contextlib.suppress(Exception):
            torch.autograd.graph.increment_version(dst)
        return dst

    def _execute_records_slice(self, rec_slice: array[int], caller_stream: int) -> None:
        num_desc = len(rec_slice) // 8
        if num_desc == 0:
            return
        if self._ring is not None and self._lib is not None:
            buf_info = rec_slice.buffer_info()
            ptr = ctypes.cast(buf_info[0], ctypes.POINTER(ctypes.c_uint64))
            rc = int(
                self._lib.dp_bounce_execute(
                    self._ring, ptr, num_desc, ctypes.c_uint64(caller_stream)
                )
            )
            if rc == -17 and num_desc > 1:  # -EEXIST: overlapping destination -> preserve arrival order
                mid = (num_desc // 2) * 8
                self._execute_records_slice(rec_slice[:mid], caller_stream)
                self._execute_records_slice(rec_slice[mid:], caller_stream)
                return
            if rc != 0:
                raise OSError(-rc, f"dp_bounce_execute failed with errno {-rc}")
            return

        # Pure-Python multi-threaded os.pread fallback when no C compiler is present.
        self._execute_records_python_fallback(rec_slice)

    def _execute_records_python_fallback(self, rec_slice: array[int]) -> None:
        import torch

        num_desc = len(rec_slice) // 8
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.io_threads) as ex:
            for i in range(num_desc):
                base_idx = i * 8
                flags = rec_slice[base_idx]
                fd = int(flags & 0xFFFFFFFF)
                is_direct = int((flags >> 32) & 1)
                dst_is_cuda = bool((flags >> 33) & 1)
                transform = int((flags >> 40) & 0xFF)
                offset = int(rec_slice[base_idx + 2])
                row_bytes = int(rec_slice[base_idx + 3])
                dst_ptr = int(rec_slice[base_idx + 4])
                rows = int(rec_slice[base_idx + 5])
                src_stride = int(rec_slice[base_idx + 6])
                dst_stride = int(rec_slice[base_idx + 7])

                def _read_row(r: int) -> bytes:
                    return os.pread(fd, row_bytes, offset + r * src_stride)

                row_blobs = list(ex.map(_read_row, range(rows)))
                self._py_physical_bytes += rows * row_bytes
                self._py_reads += rows
                if not is_direct and hasattr(os, "posix_fadvise"):
                    span = (rows - 1) * src_stride + row_bytes
                    with contextlib.suppress(OSError):
                        os.posix_fadvise(fd, offset, span, _FADV_DONTNEED)

                raw_joined = bytearray(b"".join(row_blobs))
                if transform == _TRANSFORM_BF16_TO_F32:
                    src_t = (
                        torch.frombuffer(
                            memoryview(raw_joined),
                            dtype=torch.bfloat16,
                            count=(rows * row_bytes) // 2,
                        )
                        .to(torch.float32)
                        .view(rows, row_bytes // 2)
                    )
                    out_row_bytes = row_bytes * 2
                else:
                    src_t = torch.frombuffer(
                        memoryview(raw_joined),
                        dtype=torch.uint8,
                        count=rows * row_bytes,
                    ).view(rows, row_bytes)
                    out_row_bytes = row_bytes

                if not dst_is_cuda:
                    src_bytes = src_t.contiguous().view(torch.uint8).numpy().tobytes()
                    if rows == 1 or dst_stride == out_row_bytes:
                        ctypes.memmove(dst_ptr, src_bytes, rows * out_row_bytes)
                    else:
                        for r in range(rows):
                            ctypes.memmove(
                                dst_ptr + r * dst_stride,
                                src_bytes[r * out_row_bytes : (r + 1) * out_row_bytes],
                                out_row_bytes,
                            )
                else:
                    # Find matching retained CUDA tensor storage and copy via PyTorch.
                    prev_internal = self._in_internal_op
                    self._in_internal_op = True
                    try:
                        for kept in reversed(self._retained_destinations):
                            if kept.is_cuda and int(kept.data_ptr()) == dst_ptr:
                                kept.view(torch.uint8).reshape(rows, out_row_bytes).copy_(
                                    src_t.contiguous().view(torch.uint8).reshape(rows, out_row_bytes)
                                )
                                break
                    finally:
                        self._in_internal_op = prev_internal

    def flush(self) -> None:
        """Execute all queued shard sub-range reads and close completed file descriptors."""
        import torch

        if self._records:
            caller_stream = 0
            if self.device.type == "cuda" and torch.cuda.is_available() and torch.cuda.is_initialized():
                caller_stream = int(torch.cuda.current_stream(self.device).cuda_stream)
            records_to_run = self._records
            self._records = array("Q")
            self._queued_payload_bytes = 0
            try:
                self._execute_records_slice(records_to_run, caller_stream)
            finally:
                self._retained_destinations.clear()
                self._dirty_storage_cdatas.clear()
        else:
            self._retained_destinations.clear()
            self._dirty_storage_cdatas.clear()

        while self._fds_pending_close:
            fd = self._fds_pending_close.pop()
            meta = self._open_fds.pop(fd, None)
            if meta is not None:
                self._close_fd_now(fd, meta[0])

    def iter_meta_weights(
        self,
        hf_weights_files: Iterable[str],
        *,
        tensor_filter: Callable[[str], bool] | None = None,
        fallback_iterator_factory: Callable[[list[str]], Iterator[tuple[str, Any]]] | None = None,
    ) -> Iterator[tuple[str, torch.Tensor]]:
        """Parse `.safetensors` headers via `O_DIRECT` and yield lightweight `meta` tensors."""
        import torch

        files = list(hf_weights_files)
        if not files:
            return
        active_filter = (
            tensor_filter
            if tensor_filter is not None
            else (
                self.tensor_filter
                if self.tensor_filter is not None
                else _ACTIVE_TENSOR_FILTER.get()
            )
        )
        dtype_map = _safetensors_dtype_map()

        for shard_path in files:
            st = os.stat(shard_path)
            cache_key = (os.path.abspath(shard_path), int(st.st_mtime_ns), int(st.st_size))

            fd = -1
            is_direct = 0
            fsize = int(st.st_size)

            with _HEADER_CACHE_LOCK:
                cached_hdr = _HEADER_CACHE.get(cache_key)

            if cached_hdr is None:
                fd, is_direct, fsize = self._open_shard(shard_path)
                len_bytes = self._read_exact_bytes(
                    fd, is_direct, fsize, 0, 8, is_header=True
                )
                (hdr_len,) = struct.unpack("<Q", len_bytes)
                if hdr_len > (100 << 20) or hdr_len > fsize - 8:
                    raise ValueError(f"Invalid safetensors header length {hdr_len} in {shard_path}")
                hdr_bytes = self._read_exact_bytes(
                    fd, is_direct, fsize, 8, hdr_len, is_header=True
                )
                cached_hdr = _parse_header_bytes(hdr_bytes, fsize)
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
                    meta = self._open_fds.pop(fd, None)
                    if meta is not None:
                        self._close_fd_now(fd, meta[0])
                continue

            if any(e[1] not in dtype_map for e in selected):
                self.flush()
                if fd >= 0:
                    meta = self._open_fds.pop(fd, None)
                    if meta is not None:
                        self._close_fd_now(fd, meta[0])
                if fallback_iterator_factory is not None:
                    for name, t in fallback_iterator_factory([shard_path]):
                        if active_filter is None or active_filter(name):
                            yield name, t
                    continue
                raise RuntimeError(
                    f"Unsupported safetensors dtype in {shard_path} and no "
                    "fallback iterator factory is available"
                )

            if fd < 0:
                fd, is_direct, fsize = self._open_shard(shard_path)

            shard_sources: list[int] = []
            try:
                for name, dt_str, shape, s_off, e_off in selected:
                    td = dtype_map[dt_str]
                    nbytes = e_off - s_off
                    self.total_checkpoint_bytes += nbytes
                    cnt = _numel(shape)

                    # Materialize 0-element or 1-element scalar tensors directly on CPU
                    # so callers calling `.item()` never hit a meta scalar.
                    if cnt <= 1:
                        prev_internal = self._in_internal_op
                        self._in_internal_op = True
                        try:
                            if nbytes == 0:
                                scalar_t = torch.empty(shape, dtype=td, device="cpu")
                            else:
                                raw = bytearray(
                                    self._read_exact_bytes(
                                        fd, is_direct, fsize, s_off, nbytes
                                    )
                                )
                                scalar_t = (
                                    torch.frombuffer(memoryview(raw), dtype=td, count=cnt)
                                    .view(shape)
                                    .clone()
                                )
                            self.payload_bytes += nbytes
                        finally:
                            self._in_internal_op = prev_internal
                        yield name, scalar_t
                        continue

                    prev_internal = self._in_internal_op
                    self._in_internal_op = True
                    try:
                        meta_t = torch.empty(shape, dtype=td, device="meta")
                        storage = meta_t.untyped_storage()
                        cdata = int(storage._cdata)
                        self._sources[cdata] = (
                            storage,
                            RawCheckpointSource(
                                name=name,
                                shard_path=shard_path,
                                fd=fd,
                                is_direct=is_direct,
                                file_size=fsize,
                                offset=s_off,
                                nbytes=nbytes,
                                shape=shape,
                                dtype=td,
                            ),
                        )
                        shard_sources.append(cdata)
                    finally:
                        self._in_internal_op = prev_internal
                    yield name, meta_t

                # Flush this shard's queued descriptors immediately so NVMe DMA streams
                # shard-by-shard and at most 1-2 file descriptors stay open simultaneously.
                self._fds_pending_close.append(fd)
                fd = -1
                self.flush()
                for cdata in shard_sources:
                    self._sources.pop(cdata, None)
            finally:
                if fd >= 0:
                    self._fds_pending_close.append(fd)

    def stats(self, *, flush: bool = True) -> dict[str, Any]:
        if flush:
            self.flush()
        c_stats = _DpBounceStatsC()
        have_c = False
        if self._ring is not None and self._lib is not None:
            have_c = self._lib.dp_bounce_get_stats(self._ring, ctypes.byref(c_stats)) == 0

        phys = int(c_stats.physical_bytes) if have_c else self._py_physical_bytes
        hdr_phys = int(c_stats.header_physical_bytes) if have_c else self._py_header_bytes
        elapsed = max(1e-6, time.perf_counter() - self._t0) if self._t0 > 0 else 0.0
        backend = (
            "io_uring"
            if (have_c and c_stats.using_io_uring)
            else ("c_pread_ring" if have_c else "python_pread")
        )
        return {
            "io_backend": backend,
            "total_checkpoint_bytes": self.total_checkpoint_bytes,
            "payload_bytes": self.payload_bytes,
            "physical_bytes_read": phys + self.fallback_bytes,
            "header_physical_bytes": hdr_phys,
            "padded_fill_bytes": self.padded_fill_bytes,
            "fallback_bytes": self.fallback_bytes,
            "fallback_tensors": self.fallback_tensors,
            "loaded_tensors": self.loaded_tensors,
            "bounced_bytes": int(c_stats.bounced_bytes) if have_c else self.payload_bytes,
            "strided_bytes": int(c_stats.strided_bytes) if have_c else 0,
            "reads": int(c_stats.reads) if have_c else self._py_reads,
            "io_uring_submits": int(c_stats.io_uring_submits) if have_c else 0,
            "batches": int(c_stats.batches) if have_c else 0,
            "descriptors": int(c_stats.descriptors) if have_c else 0,
            "ring_bytes": int(c_stats.ring_bytes) if have_c else 0,
            "max_inflight": int(c_stats.max_inflight) if have_c else 0,
            "mem_locked": bool(c_stats.mem_locked) if have_c else False,
            "cuda_registered": bool(c_stats.cuda_registered) if have_c else False,
            "shards_opened": self.shards_opened,
            "direct_shards": self.direct_shards,
            "io_threads": self.io_threads,
            "elapsed_seconds": elapsed,
            "execution_seconds": float(c_stats.execution_seconds) if have_c else elapsed,
        }


def _build_direct_copy_dispatch_mode(session: DirectShardSession) -> Any:
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode

    aten = torch.ops.aten
    view_ops = {
        getattr(aten, name, None)
        for name in (
            "alias",
            "as_strided",
            "chunk",
            "detach",
            "expand",
            "narrow",
            "permute",
            "reshape",
            "select",
            "slice",
            "split",
            "split_with_sizes",
            "squeeze",
            "t",
            "transpose",
            "unbind",
            "unsqueeze",
            "view",
            "_unsafe_view",
        )
    }
    view_ops.discard(None)

    def _iter_tensors(obj: Any) -> Iterator[torch.Tensor]:
        if isinstance(obj, torch.Tensor):
            yield obj
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                yield from _iter_tensors(item)
        elif isinstance(obj, dict):
            for item in obj.values():
                yield from _iter_tensors(item)

    def _replace_session_metas(obj: Any) -> Any:
        if isinstance(obj, torch.Tensor):
            if (
                obj.device.type == "meta"
                and int(obj.untyped_storage()._cdata) in session._sources
            ):
                return session.materialize_meta_tensor(obj)
            return obj
        if isinstance(obj, tuple):
            return tuple(_replace_session_metas(x) for x in obj)
        if isinstance(obj, list):
            return [_replace_session_metas(x) for x in obj]
        if isinstance(obj, dict):
            return {k: _replace_session_metas(v) for k, v in obj.items()}
        return obj

    class _DirectShardCopyMode(TorchDispatchMode):
        def __torch_dispatch__(
            self,
            func: Any,
            types: Any,
            args: tuple[Any, ...] = (),
            kwargs: dict[str, Any] | None = None,
        ) -> Any:
            kw = kwargs or {}
            if session._in_internal_op:
                return func(*args, **kw)

            overload_packet = getattr(func, "overloadpacket", None)
            if overload_packet in view_ops:
                return func(*args, **kw)

            if func is aten.copy_.default and len(args) >= 2:
                dst, src = args[0], args[1]
                if isinstance(dst, torch.Tensor) and isinstance(src, torch.Tensor):
                    handled = session.handle_copy(dst, src)
                    if handled is not None:
                        return handled

            if overload_packet in (
                getattr(aten, "fill_", None),
                getattr(aten, "zero_", None),
            ):
                return func(*args, **kw)

            has_session_meta = False
            has_dirty_dst = False
            for t in _iter_tensors((args, kw)):
                cdata = int(t.untyped_storage()._cdata)
                if t.device.type == "meta" and cdata in session._sources:
                    has_session_meta = True
                elif cdata in session._dirty_storage_cdatas:
                    has_dirty_dst = True

            if has_dirty_dst:
                session.flush()
            if has_session_meta:
                args = _replace_session_metas(args)
                kw = _replace_session_metas(kw)
            return func(*args, **kw)

    return _DirectShardCopyMode()


# ---------------------------------------------------------------------------
# Legacy Coalesced Full-Tensor `O_DIRECT` Iterator (Standalone Backwards-Compat)
# ---------------------------------------------------------------------------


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
            and ((((cur_raw_end + _IO_ALIGN - 1) // _IO_ALIGN) * _IO_ALIGN) - cur_al_start)
            <= slot_cap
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
    """Yield `(name, tensor)` — meta-routed TP-shard-only when `DirectShardSession` is active."""
    import torch

    files = list(hf_weights_files)
    if not files:
        return

    active_session = _ACTIVE_SHARD_SESSION.get()
    if active_session is not None:
        yield from active_session.iter_meta_weights(
            files,
            tensor_filter=tensor_filter,
            fallback_iterator_factory=fallback_iterator_factory,
        )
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
        if fallback_iterator_factory is None:
            raise RuntimeError(
                "direct safetensors pool creation failed and no fallback iterator "
                "factory is available"
            )
        yield from _legacy_safetensors_weights_iterator(
            files,
            fallback_iterator_factory,
            active_filter=active_filter,
        )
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
                if hdr_len > (100 << 20) or hdr_len > fsize_c.value - 8:
                    lib.dp_close_shard(fd, is_direct_c.value)
                    raise ValueError(
                        f"Invalid safetensors header length {hdr_len} in {shard_path}"
                    )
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
                try:
                    cached_hdr = _parse_header_bytes(bytes(hdr_buf), int(fsize_c.value))
                except Exception:
                    lib.dp_close_shard(fd, is_direct_c.value)
                    raise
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

            if any(e[1] not in dtype_map for e in selected):
                if fd >= 0:
                    lib.dp_close_shard(fd, is_direct_c.value)
                    fd = -1
                if fallback_iterator_factory is None:
                    raise RuntimeError(
                        f"Unsupported safetensors dtype in {shard_path} and no "
                        "fallback iterator factory is available"
                    )
                for name, t in _legacy_safetensors_weights_iterator(
                    [shard_path],
                    fallback_iterator_factory,
                    active_filter=active_filter,
                ):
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
            yield from _legacy_safetensors_weights_iterator(
                files,
                fallback_iterator_factory,
                active_filter=active_filter,
            )
        else:
            raise RuntimeError(
                "os.pread is unavailable and no fallback iterator factory is provided"
            )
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


def _legacy_safetensors_weights_iterator(
    hf_weights_files: Iterable[str],
    inner_iterator_factory: Any,
    *,
    active_filter: Callable[[str], bool] | None = None,
) -> Iterator[tuple[str, torch.Tensor]]:
    """Terminal legacy iterator: never re-enters the direct-loader dispatcher."""
    files = list(hf_weights_files)
    enabled = os.environ.get("VLLM_NEMOCHONK_FADVISE_DONTNEED", "1") == "1"
    if not enabled or not hasattr(os, "posix_fadvise"):
        for name, tensor in inner_iterator_factory(files):
            if active_filter is None or active_filter(name):
                yield name, tensor
        return

    dropped = 0
    for shard_path in files:
        bytes_seen = 0
        for name, tensor in inner_iterator_factory([shard_path]):
            if active_filter is not None and not active_filter(name):
                continue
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
    yield from _legacy_safetensors_weights_iterator(
        files,
        inner_iterator_factory,
        active_filter=_ACTIVE_TENSOR_FILTER.get(),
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


def _infer_model_target_device(model: Any) -> Any:
    import torch

    params = getattr(model, "parameters", None)
    if callable(params):
        for p in params():
            if isinstance(p, torch.Tensor) and p.device.type != "meta":
                return p.device
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


_HOOK_INSTALLED = False


def is_direct_shard_load_enabled() -> bool:
    """Return True when the TP-shard-only `DirectShardSession` bounce-ring loader is enabled."""
    return (
        os.environ.get("VLLM_NEMOCHONK_DIRECT_LOADER", "1") == "1"
        and os.environ.get("VLLM_NEMOCHONK_DIRECT_SHARD_LOAD", "1") == "1"
        and os.environ.get("VLLM_NEMOCHONK_SHARD_DIRECT_LOADER", "1") == "1"
    )


def install_fadvise_safetensors_hook() -> bool:
    """Install TP-shard-only `O_DIRECT` + `io_uring`/bounce-ring loader + pre-I/O MTP filter + UMA trim."""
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
                use_shard_direct = is_direct_shard_load_enabled()
                try:
                    if not use_shard_direct:
                        return orig_load_weights(self, model, model_config)

                    target_dev = _infer_model_target_device(model)
                    extra_cfg = getattr(
                        getattr(self, "load_config", None),
                        "model_loader_extra_config",
                        None,
                    )
                    io_threads = (
                        int(extra_cfg["io_threads"])
                        if isinstance(extra_cfg, dict) and "io_threads" in extra_cfg
                        else None
                    )
                    with DirectShardSession(
                        device=target_dev,
                        io_threads=io_threads,
                        tensor_filter=filt,
                    ) as session:
                        res = orig_load_weights(self, model, model_config)
                        st = session.stats(flush=True)
                    if st["loaded_tensors"] > 0:
                        gib_payload = st["payload_bytes"] / (1024**3)
                        gib_phys = st["physical_bytes_read"] / (1024**3)
                        gib_total = st["total_checkpoint_bytes"] / (1024**3)
                        elapsed = max(1e-6, float(st["elapsed_seconds"]))
                        logger.info(
                            "Spark NemoChonk TP-shard-only direct loader (%s): loaded %d tensors "
                            "(%.2f GiB rank shard / %.2f GiB checkpoint, %.2f GiB physical disk read, "
                            "O_DIRECT=%d/%d, mlock=%s, cuda_registered=%s, fallbacks=%d) in %.2fs (%.2f GiB/s).",
                            st["io_backend"],
                            st["loaded_tensors"],
                            gib_payload,
                            gib_total,
                            gib_phys,
                            st["direct_shards"],
                            st["shards_opened"],
                            st["mem_locked"],
                            st["cuda_registered"],
                            st["fallback_tensors"],
                            elapsed,
                            gib_payload / elapsed,
                        )
                    return res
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


def _should_skip_pinned_kv_profile(worker: Any) -> tuple[bool, int, str]:
    """Return `(should_skip, kv_bytes, reason)` following `christopherowen/spark-ds41f` `7deaa6a65`.

    Default is `"0"` on GB10 UMA so `profile_run()` warms up `GdpPrefillQuery(max_tokens=16384)`
    and `2048`-token prefill workspaces *before* allocating the pinned KV pool, followed by
    `reclaim_uma_memory()` before `initialize_from_config()`.
    """
    if os.environ.get("VLLM_NEMOCHONK_SKIP_PINNED_KV_PROFILE", "1") != "1":
        return False, 0, "disabled"
    cache_cfg = getattr(worker, "cache_config", None)
    kv_bytes = getattr(cache_cfg, "kv_cache_memory_bytes", None) if cache_cfg is not None else None
    if not kv_bytes or int(kv_bytes) <= 0:
        return False, 0, "unpinned"

    vllm_cfg = getattr(worker, "vllm_config", None)
    comp_cfg = getattr(vllm_cfg, "compilation_config", None) if vllm_cfg is not None else None
    runner = getattr(worker, "model_runner", None)
    if comp_cfg is None or runner is None:
        return False, int(kv_bytes), "missing_vllm_config"

    comp_mode = getattr(comp_cfg, "mode", None)
    is_mode_none = False
    with contextlib.suppress(ImportError):
        from vllm.config.compilation import CompilationMode

        if comp_mode == CompilationMode.NONE:
            is_mode_none = True
    if not is_mode_none and (
        getattr(comp_mode, "name", None) == "NONE" or comp_mode == 0
    ):
        is_mode_none = True

    models_to_check: list[Any] = []
    get_m = getattr(runner, "get_model", None)
    if callable(get_m):
        with contextlib.suppress(Exception):
            m = get_m()
            if m is not None:
                models_to_check.append(m)
    elif getattr(runner, "model", None) is not None:
        models_to_check.append(runner.model)

    get_dm = getattr(runner, "get_draft_model", None)
    if callable(get_dm):
        with contextlib.suppress(Exception):
            dm = get_dm()
            if dm is not None:
                models_to_check.append(dm)

    has_compiled_submodule = any(
        hasattr(mod, "do_not_compile") and not mod.do_not_compile
        for root_m in models_to_check
        if hasattr(root_m, "modules")
        for mod in root_m.modules()
    )

    if is_mode_none:
        return True, int(kv_bytes), "CompilationMode.NONE"
    if models_to_check and not has_compiled_submodule:
        return True, int(kv_bytes), "no_compiled_submodules"
    return False, int(kv_bytes), "compiled_submodules_present"


_KV_PROFILE_HOOK_INSTALLED = False


def install_kv_profile_empty_cache_hook() -> bool:
    """Flush parallel BF12 compiles, skip pinned-KV `profile_run` when `CompilationMode.NONE`, and reclaim UMA."""
    global _KV_PROFILE_HOOK_INSTALLED
    if _KV_PROFILE_HOOK_INSTALLED:
        return True
    try:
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

        skip_profile, kv_bytes, skip_reason = _should_skip_pinned_kv_profile(self)
        if skip_profile:
            runner = getattr(self, "model_runner", None)
            reserve_scratch = getattr(runner, "_reserve_profile_scratch", None)
            if callable(reserve_scratch):
                reserve_scratch()
            reserve_dbo = getattr(self, "_reserve_dbo_workspaces", None)
            if callable(reserve_dbo):
                reserve_dbo()

            reserve_mm = getattr(gw, "reserve_mm_ipc_gpu_memory", None)
            model_cfg = getattr(self, "model_config", None)
            if callable(reserve_mm) and model_cfg is not None:
                parallel_cfg = getattr(self, "parallel_config", None)
                res = reserve_mm(
                    kv_bytes,
                    getattr(model_cfg, "multimodal_config", None),
                    getattr(parallel_cfg, "_api_process_count", 1),
                )
            else:
                res = kv_bytes

            reclaim_uma_memory(getattr(self, "device", None), synchronize=True)
            logger.info(
                "Spark NemoChonk pinned-KV fast boot: skipped redundant dummy profile_run() "
                "(kv_cache_memory_bytes=%.3f GiB, reason=%s) and reclaimed UMA heap.",
                kv_bytes / (1024**3),
                skip_reason,
            )
            return res

        res = orig(self, *args, **kwargs)
        reclaim_uma_memory(getattr(self, "device", None), synchronize=True)
        logger.info(
            "Spark NemoChonk post-profile UMA cleanup: released temporary CUDA segments and trimmed host heap."
        )
        return res

    wrapped_determine_available_memory._spark_nemochonk_kv_empty_cache = True  # type: ignore[attr-defined]
    worker_cls.determine_available_memory = wrapped_determine_available_memory
    _KV_PROFILE_HOOK_INSTALLED = True
    return True


_WARMUP_EMPTY_CACHE_HOOK_INSTALLED = False


def install_warmup_empty_cache_hook() -> bool:
    """Reclaim transient `b12x_warmup` / `kernel_warmup` and `compile_or_warm_up_model` UMA slabs immediately."""
    global _WARMUP_EMPTY_CACHE_HOOK_INSTALLED
    if _WARMUP_EMPTY_CACHE_HOOK_INSTALLED:
        return True

    installed = False
    for mod_name, cls_name, fn_name in (
        ("vllm.v1.worker.gpu_worker", "Worker", "compile_or_warm_up_model"),
        ("vllm.v1.worker.gpu.kernel_warmup", None, "kernel_warmup"),
        ("vllm.v1.worker.gpu.warmup", None, "kernel_warmup"),
        ("vllm.model_executor.layers.fused_moe.b12x_warmup", None, "warmup_b12x_moe_kernels"),
    ):
        with contextlib.suppress(ImportError):
            mod = __import__(mod_name, fromlist=[cls_name or fn_name])
            holder = getattr(mod, cls_name, None) if cls_name else mod
            orig = getattr(holder, fn_name, None) if holder is not None else None
            if orig is None or getattr(orig, "_spark_nemochonk_warmup_reclaim", False):
                continue

            def _make_warmup_wrapper(fn: Any, label: str) -> Any:
                def wrapped(*args: Any, **kwargs: Any) -> Any:
                    try:
                        return fn(*args, **kwargs)
                    finally:
                        dev = getattr(args[0], "device", None) if args else None
                        reclaim_uma_memory(dev, synchronize=True)
                        logger.debug("Spark NemoChonk post-%s UMA cleanup complete.", label)

                wrapped._spark_nemochonk_warmup_reclaim = True  # type: ignore[attr-defined]
                return wrapped

            setattr(holder, fn_name, _make_warmup_wrapper(orig, f"{mod_name}.{fn_name}"))
            installed = True

    if installed:
        _WARMUP_EMPTY_CACHE_HOOK_INSTALLED = True
    return installed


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
    "DirectShardSession",
    "HostHeapTrimMiddleware",
    "RawCheckpointSource",
    "VirtualPaddedCheckpointSource",
    "VirtualSectionSpec",
    "direct_safetensors_weights_iterator",
    "drop_file_page_cache",
    "get_active_direct_shard_session",
    "install_apiserver_heap_trim_hooks",
    "install_fadvise_safetensors_hook",
    "install_kv_profile_empty_cache_hook",
    "install_mm_encoder_heap_trim_hook",
    "install_warmup_empty_cache_hook",
    "is_direct_shard_load_enabled",
    "load_direct_pread_lib",
    "maybe_trim_host_heap",
    "page_cache_safe_safetensors_iterator",
    "reclaim_uma_memory",
    "trim_host_heap",
    "try_register_multisection_meta_tensor",
    "try_register_padded_meta_tensor",
]
