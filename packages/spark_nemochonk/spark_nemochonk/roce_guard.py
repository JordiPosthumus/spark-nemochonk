# SPDX-License-Identifier: Apache-2.0
"""SparkNet v0.9.4+ RoCE proxy busy-lease controller, fail-stop attribution, 2 MiB THP + GPU-L2 LockedHostMemory hooks, and multi-core JIT warmup.

In `dgx-spark-networking` (`sparknet`) `v0.9.4+`, `SPARKNET_ROCE_HOST_WAKE=1` parks
`sparknet-proxy` on an untimed `FUTEX_WAIT_PRIVATE` after `SPARKNET_ROCE_IDLE_SPIN_MS`
(`0.0` idle CPU wakeups/s). While eager Python collectives call `roce_wake_all()`,
replaying a captured CUDA graph (`CUDAGraph.replay()`) bypasses Python `all_reduce()`
and writes doorbells directly from the GPU.

Following Christopher Owen's `_RoceBusyLeaseController` and `LockedHostMemory`
designs (`spark-ds41f` / `dgx-spark-networking`), this module:
1. Holds `roce_host_busy_enter()` (`"spin"`) or `roce_host_poll_busy_enter()`
   (`"poll"` on multi-second eager prefill chunks when `SPARKNET_ROCE_PREFILL_POLL_BUSY=1`)
   continuously across back-to-back `Worker.execute_model` + `Worker.sample_tokens`
   steps without per-step `cudaLaunchHostFunc` interrupts, releasing the lease
   only after host activity has been quiet for `200 ms` *and* `stream.query()`
   confirms queued GPU work has drained.
2. Re-raises any GPU collective timeout / `trap;` launch failure with the exact
   peer rank and HCA diagnostic from `SparknetOneShotAllReduce.failure()`.
3. Upgrades `sparknet.oneshot.host_memory.LockedHostMemory` with `2 MiB`-aligned
   (`CONT_PTE` `order-5` / PMD) `MADV_HUGEPAGE`-before-`memset`-before-`mlock`
   THP slabs (`SPARKNET_ROCE_THP=1`) and migrates `RoceOneshotAllReduce._region`
   from uncached `cudaHostAlloc` (`pin_memory=True`) to GPU-L2-cached
   `LockedHostMemory` (`VLLM_NEMOCHONK_ROCE_ONESHOT_LOCKED_L2=1`) via runtime
   hooks with zero `patches/sparknet/*` mutation.
4. Parallelizes cold-boot `sparknet` TileLang collective compilation and
   `b12x` `bf12_csr_gemv` CuTe-DSL compilation across offline worker processes
   (`CUDA_VISIBLE_DEVICES=""`, zero resident compiler heap in the serving worker).
"""

from __future__ import annotations

from collections.abc import Callable
import concurrent.futures
import contextlib
import ctypes
import logging
import mmap
import multiprocessing as mp
import os
from pathlib import Path
import resource
import sys
import threading
import time
from typing import Any

try:
    import torch
except ImportError:  # pragma: no cover - controller hosts without PyTorch
    torch = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

_ROCE_IDLE_HOLD_NS: int = 200_000_000  # 200 ms post-step hold before stream-drained release
_ROCE_WATCH_POLL_S: float = 0.05
_ROCE_BUSY_CACHE: tuple[Callable[[], Any], Callable[[], Any], Callable[[], Any], Callable[[], Any]] | None = None


def _host_mem_available_gib() -> float | None:
    meminfo = Path("/proc/meminfo")
    if not meminfo.is_file():
        return None
    try:
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    return int(parts[1]) / (1024**2)
    except OSError:
        return None
    return None


def _maybe_enable_sparknet_host_wake(oneshot_mod: Any, lib: Any) -> None:
    """Enable event-driven proxy futex parking via `roce_set_host_wake(1)` when `SPARKNET_ROCE_HOST_WAKE` is on."""
    raw = os.environ.get("SPARKNET_ROCE_HOST_WAKE", "1").strip().lower()
    if raw in ("0", "false", "off", "no", ""):
        return
    set_fn = getattr(oneshot_mod, "set_host_wake", None) if oneshot_mod is not None else None
    if callable(set_fn):
        with contextlib.suppress(Exception):
            set_fn(True)
            return
    c_set = getattr(lib, "roce_set_host_wake", None) if lib is not None else None
    if callable(c_set):
        with contextlib.suppress(Exception):
            c_set(1)


def _resolve_roce_busy_api() -> tuple[Callable[[], Any], Callable[[], Any], Callable[[], Any], Callable[[], Any]] | None:
    """Resolve `(spin_enter, spin_exit, poll_enter, poll_exit)` from loaded `sparknet.oneshot`."""
    global _ROCE_BUSY_CACHE
    if _ROCE_BUSY_CACHE is not None:
        return _ROCE_BUSY_CACHE

    oneshot = sys.modules.get("sparknet.oneshot")
    proxy_mod = sys.modules.get("sparknet.oneshot._proxy")
    lib = getattr(proxy_mod, "_LIB", None) if proxy_mod is not None else None

    if oneshot is not None:
        spin_enter = getattr(oneshot, "host_busy_enter", None)
        spin_exit = getattr(oneshot, "host_busy_exit", None)
        if callable(spin_enter) and callable(spin_exit):
            # Only cache once `_LIB` is loaded so `set_host_wake(True)` is applied to the live C proxy.
            if lib is not None:
                _maybe_enable_sparknet_host_wake(oneshot, lib)
            poll_enter = getattr(oneshot, "host_poll_busy_enter", None)
            poll_exit = getattr(oneshot, "host_poll_busy_exit", None)
            if not (callable(poll_enter) and callable(poll_exit)):
                poll_enter, poll_exit = spin_enter, spin_exit
            if lib is not None:
                _ROCE_BUSY_CACHE = (spin_enter, spin_exit, poll_enter, poll_exit)
            return (spin_enter, spin_exit, poll_enter, poll_exit)

    if lib is None:
        return None
    _maybe_enable_sparknet_host_wake(oneshot, lib)
    spin_enter = getattr(lib, "roce_host_busy_enter", None)
    spin_exit = getattr(lib, "roce_host_busy_exit", None)
    if spin_enter is None or spin_exit is None:
        return None
    poll_enter = getattr(lib, "roce_host_poll_busy_enter", None)
    poll_exit = getattr(lib, "roce_host_poll_busy_exit", None)
    if poll_enter is None or poll_exit is None:
        poll_enter, poll_exit = spin_enter, spin_exit
    _ROCE_BUSY_CACHE = (spin_enter, spin_exit, poll_enter, poll_exit)
    return _ROCE_BUSY_CACHE


class RoceBusyLeaseController:
    """Coalesce RoCE proxy busy state across back-to-back GPU steps and park on idle."""

    def __init__(
        self,
        *,
        idle_hold_ns: int = _ROCE_IDLE_HOLD_NS,
        watch_poll_s: float = _ROCE_WATCH_POLL_S,
    ) -> None:
        self._idle_hold_ns = int(idle_hold_ns)
        self._watch_poll_s = float(watch_poll_s)
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._held_mode: str = "none"
        self._held_exit: Callable[[], Any] | None = None
        self._in_flight: int = 0
        self._last_activity_ns: int = 0
        self._tracked_stream: Any = None
        self._watcher_started: bool = False

    def _ensure_watcher(self) -> None:
        if self._watcher_started:
            return
        self._watcher_started = True
        t = threading.Thread(
            target=self._watch_loop,
            name="nemochonk-roce-lease-watcher",
            daemon=True,
        )
        t.start()

    def _watch_loop(self) -> None:
        while True:
            self._wake.wait()
            time.sleep(self._watch_poll_s)
            exit_to_call: Callable[[], Any] | None = None
            with self._lock:
                if self._held_mode == "none":
                    self._wake.clear()
                    continue
                if self._in_flight > 0:
                    continue
                if (time.monotonic_ns() - self._last_activity_ns) < self._idle_hold_ns:
                    continue
                stream = self._tracked_stream
                if stream is not None:
                    try:
                        if not stream.query():
                            self._last_activity_ns = time.monotonic_ns()
                            continue
                    except Exception:  # noqa: BLE001
                        pass
                exit_to_call = self._held_exit
                self._held_mode = "none"
                self._held_exit = None
                self._tracked_stream = None
                self._wake.clear()
            if exit_to_call is not None:
                with contextlib.suppress(Exception):
                    exit_to_call()

    def enter(
        self,
        busy_mode: str = "spin",
        *,
        api: tuple[Callable[[], Any], Callable[[], Any], Callable[[], Any], Callable[[], Any]] | None = None,
        stream_override: Any = None,
    ) -> tuple[Callable[[], Any], bool] | None:
        if busy_mode == "none":
            return None
        resolved = api if api is not None else _resolve_roce_busy_api()
        if resolved is None:
            return None
        spin_enter, spin_exit, poll_enter, poll_exit = resolved
        target_enter = poll_enter if busy_mode == "poll" else spin_enter
        target_exit = poll_exit if busy_mode == "poll" else spin_exit

        cur_stream = stream_override
        if cur_stream is None and torch is not None:
            try:
                if torch.cuda.is_initialized() and not torch.cuda.is_current_stream_capturing():
                    cur_stream = torch.cuda.current_stream()
            except Exception:  # noqa: BLE001
                cur_stream = None

        if cur_stream is None:
            # Stream-capturing or non-CUDA unit test: scoped per-call lease.
            self.flush()
            target_enter()
            return (target_exit, False)

        prev_exit: Callable[[], Any] | None = None
        need_enter = False
        with self._lock:
            self._in_flight += 1
            self._last_activity_ns = time.monotonic_ns()
            self._tracked_stream = cur_stream
            if self._held_mode != busy_mode:
                prev_exit = self._held_exit
                self._held_mode = busy_mode
                self._held_exit = target_exit
                need_enter = True
                self._ensure_watcher()
                self._wake.set()
        if need_enter:
            # Enter new mode before dropping previous mode so g_host_busy never hits 0 mid-handoff.
            target_enter()
            if prev_exit is not None:
                with contextlib.suppress(Exception):
                    prev_exit()
        return (target_exit, True)

    def exit(self, lease_token: tuple[Callable[[], Any], bool] | None) -> None:
        if lease_token is None:
            return
        exit_fn, coalesced = lease_token
        if not coalesced:
            with contextlib.suppress(Exception):
                exit_fn()
            return
        with self._lock:
            if self._in_flight > 0:
                self._in_flight -= 1
            self._last_activity_ns = time.monotonic_ns()
            if self._held_mode != "none":
                self._wake.set()

    def flush(self, *, sync_stream: bool = False) -> None:
        exit_to_call: Callable[[], Any] | None = None
        stream = None
        with self._lock:
            if self._held_mode != "none":
                exit_to_call = self._held_exit
                stream = self._tracked_stream
                self._held_mode = "none"
                self._held_exit = None
                self._tracked_stream = None
                self._in_flight = 0
                self._wake.clear()
        if sync_stream and stream is not None:
            with contextlib.suppress(Exception):
                stream.synchronize()
        if exit_to_call is not None:
            with contextlib.suppress(Exception):
                exit_to_call()


ROCE_LEASE = RoceBusyLeaseController()


def _query_tp_roce_failure() -> str | None:
    """Inspect active TP communicator for a fail-stop SparkNet RoCE timeout report."""
    with contextlib.suppress(Exception):
        from vllm.distributed import get_tp_group

        tp_group = get_tp_group()
        dev_comm = getattr(tp_group, "device_communicator", None)
        roce_comm = getattr(dev_comm, "roce_ar_comm", None)
        if roce_comm is not None:
            fail_fn = getattr(roce_comm, "failure", None)
            if callable(fail_fn):
                return fail_fn()
    return None


def _select_step_busy_mode(worker: Any, scheduler_output: Any) -> str:
    """Choose `'poll'` for large eager prefill chunks when enabled, else `'spin'`."""
    if os.environ.get("SPARKNET_ROCE_PREFILL_POLL_BUSY", "1") != "1":
        return "spin"
    if scheduler_output is None:
        return "spin"
    total_tokens = int(getattr(scheduler_output, "total_num_scheduled_tokens", 0) or 0)
    max_cg = 48
    with contextlib.suppress(Exception):
        comp_cfg = getattr(getattr(worker, "vllm_config", None), "compilation_config", None)
        cg_sizes = getattr(comp_cfg, "cudagraph_capture_sizes", None)
        if cg_sizes:
            max_cg = max(int(s) for s in cg_sizes)
    if total_tokens > max_cg:
        return "poll"
    return "spin"


_WORKER_ROCE_HOOK_INSTALLED = False

_THP_ALIGN_BYTES: int = 2 << 20  # 2 MiB (CONT_PTE order-5 on 64K kernel / PMD on 4K kernel)
_LINUX_MADV_HUGEPAGE: int = 14
_CUDA_HOST_REGISTER_MAPPED: int = 2
_POSIX_LIBC: ctypes.CDLL | None = None
_ROCE_REGION_TLS = threading.local()
_TORCH_ZEROS_PATCH_LOCK = threading.Lock()
_TORCH_ZEROS_PATCH_DEPTH: int = 0
_SAVED_TORCH_ZEROS: list[tuple[Any, Any]] = []


def _env_flag(name: str, *, default: bool = True) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in ("0", "false", "off", "no")


def sparknet_roce_thp_enabled() -> bool:
    """Return True when Linux `2 MiB` `MADV_HUGEPAGE` THP backing is active for `LockedHostMemory`."""
    return sys.platform == "linux" and _env_flag("SPARKNET_ROCE_THP", default=True)


def roce_oneshot_locked_l2_enabled() -> bool:
    """Return True when `RoceOneshotAllReduce._region` should use GPU-L2-cached `LockedHostMemory`."""
    return _env_flag("VLLM_NEMOCHONK_ROCE_ONESHOT_LOCKED_L2", default=True)


def _configure_libc_cdll(libc: Any) -> Any:
    """Bind 64-bit `c_void_p`/`c_size_t` signatures on real `CDLL` functions without touching Python mocks."""
    fn_mmap = getattr(libc, "mmap", None)
    if fn_mmap is not None and hasattr(fn_mmap, "argtypes"):
        fn_mmap.restype = ctypes.c_void_p
        fn_mmap.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_long,
        ]
    fn_munmap = getattr(libc, "munmap", None)
    if fn_munmap is not None and hasattr(fn_munmap, "argtypes"):
        fn_munmap.restype = ctypes.c_int
        fn_munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    fn_madvise = getattr(libc, "madvise", None)
    if fn_madvise is not None and hasattr(fn_madvise, "argtypes"):
        fn_madvise.restype = ctypes.c_int
        fn_madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    fn_mlock = getattr(libc, "mlock", None)
    if fn_mlock is not None and hasattr(fn_mlock, "argtypes"):
        fn_mlock.restype = ctypes.c_int
        fn_mlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    fn_munlock = getattr(libc, "munlock", None)
    if fn_munlock is not None and hasattr(fn_munlock, "argtypes"):
        fn_munlock.restype = ctypes.c_int
        fn_munlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    return libc


def _load_posix_libc() -> ctypes.CDLL:
    global _POSIX_LIBC
    if _POSIX_LIBC is None:
        _POSIX_LIBC = _configure_libc_cdll(ctypes.CDLL(None, use_errno=True))
    return _POSIX_LIBC


def _format_memlock_error(nbytes: int, purpose: str, reason: str) -> RuntimeError:
    soft, _ = resource.getrlimit(resource.RLIMIT_MEMLOCK)
    limit = "none" if soft == resource.RLIM_INFINITY else f"{soft} bytes"
    return RuntimeError(
        f"cannot lock {nbytes} bytes of host memory for {purpose}: {reason} (limit on "
        f"locked memory: {limit}). Kernels read this memory, and unlocked it can give "
        "them wrong data. A container needs --ulimit=memlock=-1:-1"
    )


def _normalize_zeros_size(args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[int, ...] | None:
    if "size" in kwargs:
        raw_sz = kwargs["size"]
        if isinstance(raw_sz, int):
            return (int(raw_sz),)
        if isinstance(raw_sz, (tuple, list)) or (torch is not None and isinstance(raw_sz, torch.Size)):
            try:
                return tuple(int(x) for x in raw_sz)
            except (TypeError, ValueError):
                return None
        return None
    if len(args) == 1 and (
        isinstance(args[0], (tuple, list))
        or (torch is not None and isinstance(args[0], torch.Size))
    ):
        try:
            return tuple(int(x) for x in args[0])
        except (TypeError, ValueError):
            return None
    try:
        return tuple(int(x) for x in args)
    except (TypeError, ValueError):
        return None


def _dispatch_scoped_roce_zeros(
    orig_zeros: Callable[..., Any],
    *args: Any,
    **kwargs: Any,
) -> Any:
    stack: list[tuple[Any, Any]] | None = getattr(_ROCE_REGION_TLS, "stack", None)
    if stack and torch is not None:
        target_self, default_hm_mod = stack[-1]
        if getattr(target_self, "_nemochonk_region_locked", None) is None:
            layout = getattr(target_self, "_layout", None)
            total_bytes = getattr(layout, "total_bytes", None)
            if (
                total_bytes is not None
                and _normalize_zeros_size(args, kwargs) == (int(total_bytes),)
                and kwargs.get("dtype") == torch.uint8
                and kwargs.get("pin_memory") is True
                and kwargs.get("out") is None
                and kwargs.get("device") in (None, "cpu", torch.device("cpu"))
            ):
                hm_mod = sys.modules.get("sparknet.oneshot.host_memory") or default_hm_mod
                if hm_mod is not None and hasattr(hm_mod, "LockedHostMemory"):
                    req_bytes = int(total_bytes)
                    locked = hm_mod.LockedHostMemory(req_bytes, "RoceOneshotAllReduce region")
                    target_self._nemochonk_region_locked = locked
                    region_tensor = getattr(locked, "tensor", None)
                    if region_tensor is None:
                        raw_buf = (ctypes.c_uint8 * max(req_bytes, 1)).from_address(
                            int(locked.address)
                        )
                        region_tensor = torch.frombuffer(raw_buf, dtype=torch.uint8)[:req_bytes]
                    return region_tensor
    return orig_zeros(*args, **kwargs)


@contextlib.contextmanager
def _scoped_roce_region_zeros_intercept(target_self: Any, hm_mod: Any, rt_mod: Any):
    """Intercept only `RoceOneshotAllReduce.__init__`'s pinned `uint8` `_region` `torch.zeros` call."""
    global _TORCH_ZEROS_PATCH_DEPTH
    stack: list[tuple[Any, Any]] | None = getattr(_ROCE_REGION_TLS, "stack", None)
    if stack is None:
        stack = []
        _ROCE_REGION_TLS.stack = stack

    targets: list[Any] = []
    if torch is not None:
        targets.append(torch)
    rt_torch = getattr(rt_mod, "torch", None) if rt_mod is not None else None
    if rt_torch is not None and all(rt_torch is not t for t in targets) and hasattr(rt_torch, "zeros"):
        targets.append(rt_torch)

    with _TORCH_ZEROS_PATCH_LOCK:
        if _TORCH_ZEROS_PATCH_DEPTH == 0:
            _SAVED_TORCH_ZEROS.clear()
            for mod in targets:
                orig_fn = mod.zeros
                _SAVED_TORCH_ZEROS.append((mod, orig_fn))

                def _make_wrapper(fn: Callable[..., Any]) -> Callable[..., Any]:
                    def _wrapped_zeros(*z_args: Any, **z_kwargs: Any) -> Any:
                        return _dispatch_scoped_roce_zeros(fn, *z_args, **z_kwargs)

                    return _wrapped_zeros

                mod.zeros = _make_wrapper(orig_fn)
        _TORCH_ZEROS_PATCH_DEPTH += 1

    stack.append((target_self, hm_mod))
    try:
        yield
    finally:
        stack.pop()
        with _TORCH_ZEROS_PATCH_LOCK:
            _TORCH_ZEROS_PATCH_DEPTH -= 1
            if _TORCH_ZEROS_PATCH_DEPTH == 0:
                for mod, orig_fn in _SAVED_TORCH_ZEROS:
                    mod.zeros = orig_fn
                _SAVED_TORCH_ZEROS.clear()


def _install_locked_host_memory_thp_hook(hm_mod: Any) -> bool:
    """Hook `LockedHostMemory` in place with `2 MiB`-aligned `MADV_HUGEPAGE` THP allocation & teardown."""
    locked_cls = getattr(hm_mod, "LockedHostMemory", None)
    if locked_cls is None:
        return False
    if getattr(locked_cls, "_spark_nemochonk_thp_hook", False):
        return True

    orig_init = locked_cls.__init__
    orig_close = locked_cls.close

    def wrapped_locked_init(
        self: Any,
        nbytes: int,
        purpose: str,
        *,
        mapping: mmap.mmap | None = None,
    ) -> None:
        req_nbytes = int(nbytes)
        if req_nbytes < 0:
            raise ValueError(f"LockedHostMemory nbytes must be non-negative, got {nbytes}")

        self.nbytes = req_nbytes
        self.address = 0
        self.device_address = 0
        self.device_ptr = 0
        self.tensor = None
        self._full_tensor = None
        self._anchor = None
        self._own = mapping is None
        self._map = mapping
        self._closed = False
        self._mapped_bytes = 0
        self._thp_managed = False
        self._thp_base = 0
        self._thp_locked = False
        self._thp_registered = False
        self._thp_hm_mod = hm_mod

        if mapping is not None or not sparknet_roce_thp_enabled():
            orig_init(self, req_nbytes, purpose, mapping=mapping)
            self._closed = False
            self.device_ptr = int(getattr(self, "device_address", 0))
            self._mapped_bytes = int(self.nbytes)
            if torch is not None and int(getattr(self, "address", 0)) != 0:
                raw_buf = (ctypes.c_uint8 * max(req_nbytes, 1)).from_address(int(self.address))
                full_t = torch.frombuffer(raw_buf, dtype=torch.uint8)
                self._full_tensor = full_t
                self.tensor = full_t[:req_nbytes]
            return

        hm_libc_loader = getattr(hm_mod, "_load_libc", None)
        hm_libc = _configure_libc_cdll(hm_libc_loader()) if callable(hm_libc_loader) else _load_posix_libc()
        fn_mmap = getattr(hm_libc, "mmap", None) or _load_posix_libc().mmap
        fn_munmap = getattr(hm_libc, "munmap", None) or _load_posix_libc().munmap
        fn_madvise = getattr(hm_libc, "madvise", None) or _load_posix_libc().madvise
        fn_mlock = getattr(hm_libc, "mlock", None) or _load_posix_libc().mlock

        alloc_bytes = (
            (max(req_nbytes, 1) + _THP_ALIGN_BYTES - 1) // _THP_ALIGN_BYTES
        ) * _THP_ALIGN_BYTES
        over_bytes = alloc_bytes + _THP_ALIGN_BYTES
        prot = mmap.PROT_READ | mmap.PROT_WRITE
        flags = mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS

        raw = fn_mmap(None, over_bytes, prot, flags, -1, 0)
        map_failed = ctypes.c_void_p(-1).value
        if raw is None:
            raw_addr = 0
        elif isinstance(raw, ctypes.c_void_p):
            raw_addr = int(raw.value or 0)
        else:
            raw_addr = int(raw)
        if raw_addr <= 0 or raw_addr == map_failed:
            err_no = ctypes.get_errno()
            raise OSError(
                err_no,
                f"mmap({over_bytes} bytes) for {purpose} failed: {os.strerror(err_no)}",
            )

        aligned_addr = (raw_addr + _THP_ALIGN_BYTES - 1) & ~(_THP_ALIGN_BYTES - 1)
        head_trim = aligned_addr - raw_addr
        tail_trim = (raw_addr + over_bytes) - (aligned_addr + alloc_bytes)
        if head_trim > 0:
            if fn_munmap(raw_addr, head_trim) != 0:
                err_no = ctypes.get_errno()
                fn_munmap(aligned_addr, over_bytes - head_trim)
                raise OSError(
                    err_no,
                    f"munmap head trim ({head_trim} bytes) for {purpose} failed: {os.strerror(err_no)}",
                )
        if tail_trim > 0:
            if fn_munmap(aligned_addr + alloc_bytes, tail_trim) != 0:
                err_no = ctypes.get_errno()
                fn_munmap(aligned_addr, alloc_bytes)
                raise OSError(
                    err_no,
                    f"munmap tail trim ({tail_trim} bytes) for {purpose} failed: {os.strerror(err_no)}",
                )

        self._thp_managed = True
        self._thp_base = aligned_addr
        self._mapped_bytes = alloc_bytes

        try:
            # Strictly BEFORE first memory touch (`memset`) and strictly BEFORE `mlock`:
            fn_madvise(aligned_addr, alloc_bytes, _LINUX_MADV_HUGEPAGE)
            ctypes.memset(aligned_addr, 0, alloc_bytes)

            is_locked_fn = getattr(hm_mod, "is_locked", None)
            if fn_mlock(aligned_addr, alloc_bytes) == 0:
                self._thp_locked = True
                if callable(is_locked_fn) and not is_locked_fn(aligned_addr, alloc_bytes):
                    raise _format_memlock_error(
                        alloc_bytes, purpose, "the kernel does not list the range as locked"
                    )
            else:
                raise _format_memlock_error(
                    alloc_bytes, purpose, os.strerror(ctypes.get_errno())
                )

            cudart = hm_mod._load_cudart()
            err = cudart.cudaHostRegister(aligned_addr, alloc_bytes, _CUDA_HOST_REGISTER_MAPPED)
            if err != 0:
                raise RuntimeError(
                    f"cudaHostRegister of {alloc_bytes} bytes for {purpose} failed: {err}"
                )
            self._thp_registered = True
            self.address = aligned_addr

            device = ctypes.c_uint64(0)
            err = cudart.cudaHostGetDevicePointer(ctypes.byref(device), aligned_addr, 0)
            if err != 0:
                raise RuntimeError(f"cudaHostGetDevicePointer for {purpose} failed: {err}")
            dev_addr = int(device.value)
            if dev_addr != aligned_addr:
                raise RuntimeError(
                    f"LockedHostMemory for {purpose} requires unified virtual addressing "
                    f"(device_ptr {dev_addr:#x} != host_ptr {aligned_addr:#x})"
                )
            self.device_address = dev_addr
            self.device_ptr = dev_addr
            self.nbytes = req_nbytes

            if torch is not None:
                raw_buf = (ctypes.c_uint8 * alloc_bytes).from_address(aligned_addr)
                full_t = torch.frombuffer(raw_buf, dtype=torch.uint8)
                self._anchor = raw_buf
                self._full_tensor = full_t
                self.tensor = full_t[:req_nbytes]
            else:
                self._anchor = (ctypes.c_char * alloc_bytes).from_address(aligned_addr)
        except BaseException:
            self.close()
            raise

    def wrapped_locked_close(self: Any) -> None:
        if getattr(self, "_closed", False):
            return
        self._closed = True
        self.tensor = None
        self._full_tensor = None
        self._anchor = None

        if getattr(self, "_thp_managed", False):
            mod = getattr(self, "_thp_hm_mod", hm_mod)
            addr = int(getattr(self, "_thp_base", 0))
            mapped = int(getattr(self, "_mapped_bytes", 0))
            if getattr(self, "_thp_registered", False) and addr:
                self._thp_registered = False
                mod._load_cudart().cudaHostUnregister(addr)
            self.address = 0
            self.device_address = 0
            self.device_ptr = 0

            hm_libc_loader = getattr(mod, "_load_libc", None)
            hm_libc = (
                _configure_libc_cdll(hm_libc_loader())
                if callable(hm_libc_loader)
                else _load_posix_libc()
            )
            fn_munlock = getattr(hm_libc, "munlock", None) or _load_posix_libc().munlock
            fn_munmap = getattr(hm_libc, "munmap", None) or _load_posix_libc().munmap

            if getattr(self, "_thp_locked", False) and addr and mapped > 0:
                self._thp_locked = False
                fn_munlock(addr, mapped)
            if addr and mapped > 0:
                self._thp_base = 0
                self._mapped_bytes = 0
                fn_munmap(addr, mapped)
            self._thp_managed = False
            return

        self.device_ptr = 0
        self._mapped_bytes = 0
        orig_close(self)

    locked_cls.__init__ = wrapped_locked_init
    locked_cls.close = wrapped_locked_close
    locked_cls._spark_nemochonk_thp_hook = True
    return True


def _install_roce_oneshot_locked_l2_hook(rt_mod: Any, hm_mod: Any) -> bool:
    """Hook `RoceOneshotAllReduce` in place so `_region` uses GPU-L2-cached `LockedHostMemory`."""
    roce_cls = getattr(rt_mod, "RoceOneshotAllReduce", None)
    if roce_cls is None:
        return False
    if getattr(roce_cls, "_spark_nemochonk_locked_l2_hook", False):
        return True

    orig_init = roce_cls.__init__
    orig_close = roce_cls.close

    def wrapped_roce_init(self: Any, *args: Any, **kwargs: Any) -> None:
        self._nemochonk_region_locked = None
        if not roce_oneshot_locked_l2_enabled() or torch is None:
            orig_init(self, *args, **kwargs)
            return

        try:
            with _scoped_roce_region_zeros_intercept(self, hm_mod, rt_mod):
                orig_init(self, *args, **kwargs)
        except BaseException:
            with contextlib.suppress(Exception):
                self.close()
            locked = getattr(self, "_nemochonk_region_locked", None)
            if locked is not None:
                self._nemochonk_region_locked = None
                with contextlib.suppress(Exception):
                    locked.close()
            raise

    def wrapped_roce_close(self: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            # Run original `close()` FIRST so `torch.cuda.synchronize` and
            # `self._proxy.close()` (`ibv_dereg_mr`) complete BEFORE
            # `LockedHostMemory.close()` (`cudaHostUnregister` -> `munlock` -> `munmap`).
            return orig_close(self, *args, **kwargs)
        finally:
            lock_obj = getattr(self, "_lock", None)
            ctx = lock_obj if lock_obj is not None else contextlib.nullcontext()
            with ctx:
                locked = getattr(self, "_nemochonk_region_locked", None)
                self._nemochonk_region_locked = None
                if locked is not None:
                    self._region = None
                    self._ctrl_words = None
                    self._error_word = None
                    self._ctrl_np = None
            if locked is not None:
                locked.close()

    roce_cls.__init__ = wrapped_roce_init
    roce_cls.close = wrapped_roce_close
    roce_cls._spark_nemochonk_locked_l2_hook = True
    return True


def install_roce_locked_thp_hooks() -> bool:
    """Idempotently install `LockedHostMemory` 2 MiB THP and `RoceOneshotAllReduce` GPU-L2 hooks."""
    hm_mod = sys.modules.get("sparknet.oneshot.host_memory")
    if hm_mod is None:
        with contextlib.suppress(ImportError):
            import sparknet.oneshot.host_memory as hm_mod  # type: ignore[no-redef]

    rt_mod = sys.modules.get("sparknet.oneshot.runtime")
    if rt_mod is None:
        with contextlib.suppress(ImportError):
            import sparknet.oneshot.runtime as rt_mod  # type: ignore[no-redef]

    hooked_hm = _install_locked_host_memory_thp_hook(hm_mod) if hm_mod is not None else False
    hooked_rt = _install_roce_oneshot_locked_l2_hook(rt_mod, hm_mod) if rt_mod is not None else False
    return hooked_hm or hooked_rt


def install_roce_worker_busy_hook() -> bool:
    """Wrap `Worker.execute_model` and `Worker.sample_tokens` with RoCE busy leases & fail-stop."""
    global _WORKER_ROCE_HOOK_INSTALLED
    install_roce_locked_thp_hooks()
    if _WORKER_ROCE_HOOK_INSTALLED:
        return True
    try:
        from vllm.v1.worker import gpu_worker as gw
    except ImportError:
        return False

    worker_cls = getattr(gw, "Worker", None)
    orig_exec = getattr(worker_cls, "execute_model", None) if worker_cls is not None else None
    if orig_exec is None or getattr(orig_exec, "_spark_nemochonk_roce_hook", False):
        return False

    orig_init_device = getattr(worker_cls, "init_device", None)
    if orig_init_device is not None and not getattr(orig_init_device, "_spark_nemochonk_roce_hook", False):

        def wrapped_init_device(self: Any, *args: Any, **kwargs: Any) -> Any:
            install_roce_locked_thp_hooks()
            return orig_init_device(self, *args, **kwargs)

        wrapped_init_device._spark_nemochonk_roce_hook = True  # type: ignore[attr-defined]
        worker_cls.init_device = wrapped_init_device

    def wrapped_execute_model(self: Any, scheduler_output: Any = None, *args: Any, **kwargs: Any) -> Any:
        mode = _select_step_busy_mode(self, scheduler_output)
        self._nemochonk_roce_mode = mode
        token = ROCE_LEASE.enter(mode)
        try:
            return orig_exec(self, scheduler_output, *args, **kwargs)
        except Exception as exc:
            report = _query_tp_roce_failure()
            if report:
                logger.error("SparkNet RoCE collective fail-stop root cause: %s", report)
                raise RuntimeError(report) from exc
            raise
        finally:
            ROCE_LEASE.exit(token)

    wrapped_execute_model._spark_nemochonk_roce_hook = True  # type: ignore[attr-defined]
    worker_cls.execute_model = wrapped_execute_model

    orig_sample = getattr(worker_cls, "sample_tokens", None)
    if orig_sample is not None and not getattr(orig_sample, "_spark_nemochonk_roce_hook", False):

        def wrapped_sample_tokens(self: Any, *args: Any, **kwargs: Any) -> Any:
            mode = getattr(self, "_nemochonk_roce_mode", "spin")
            token = ROCE_LEASE.enter(mode)
            try:
                return orig_sample(self, *args, **kwargs)
            except Exception as exc:
                report = _query_tp_roce_failure()
                if report:
                    logger.error("SparkNet RoCE collective fail-stop root cause: %s", report)
                    raise RuntimeError(report) from exc
                raise
            finally:
                ROCE_LEASE.exit(token)

        wrapped_sample_tokens._spark_nemochonk_roce_hook = True  # type: ignore[attr-defined]
        worker_cls.sample_tokens = wrapped_sample_tokens

    orig_det_mem = getattr(worker_cls, "determine_available_memory", None)
    if orig_det_mem is not None and not getattr(orig_det_mem, "_spark_nemochonk_roce_hook", False):

        def wrapped_determine_available_memory(self: Any, *args: Any, **kwargs: Any) -> Any:
            token = ROCE_LEASE.enter("spin")
            try:
                return orig_det_mem(self, *args, **kwargs)
            except Exception as exc:
                report = _query_tp_roce_failure()
                if report:
                    logger.error("SparkNet RoCE collective fail-stop root cause: %s", report)
                    raise RuntimeError(report) from exc
                raise
            finally:
                ROCE_LEASE.exit(token)

        wrapped_determine_available_memory._spark_nemochonk_roce_hook = True  # type: ignore[attr-defined]
        worker_cls.determine_available_memory = wrapped_determine_available_memory

    orig_warmup = getattr(worker_cls, "compile_or_warm_up_model", None)
    if orig_warmup is not None and not getattr(orig_warmup, "_spark_nemochonk_roce_hook", False):

        def wrapped_compile_or_warm_up_model(self: Any, *args: Any, **kwargs: Any) -> Any:
            token = ROCE_LEASE.enter("spin")
            try:
                return orig_warmup(self, *args, **kwargs)
            except Exception as exc:
                report = _query_tp_roce_failure()
                if report:
                    logger.error("SparkNet RoCE collective fail-stop root cause: %s", report)
                    raise RuntimeError(report) from exc
                raise
            finally:
                ROCE_LEASE.exit(token)
                ROCE_LEASE.flush(sync_stream=True)
                oneshot = sys.modules.get("sparknet.oneshot")
                freeze_fn = getattr(oneshot, "freeze_kernel_resolution", None) if oneshot is not None else None
                if callable(freeze_fn):
                    with contextlib.suppress(Exception):
                        freeze_fn("vLLM warm-up is complete")

        wrapped_compile_or_warm_up_model._spark_nemochonk_roce_hook = True  # type: ignore[attr-defined]
        worker_cls.compile_or_warm_up_model = wrapped_compile_or_warm_up_model

    _WORKER_ROCE_HOOK_INSTALLED = True
    return True


def recommended_compile_workers(*, max_workers: int = 10) -> int:
    """Compute a safe parallel compiler worker count bounded by CPU cores and `MemAvailable`."""
    override = os.environ.get("VLLM_NEMOCHONK_COMPILE_WORKERS")
    if override and override.isdigit():
        return max(1, min(int(override), 16))
    try:
        cpus = len(os.sched_getaffinity(0))
    except AttributeError:
        cpus = os.cpu_count() or 4
    # Reserve 2 cores for supervisor / sparknet-proxy.
    cpu_cap = max(1, min(max_workers, cpus - 2))
    avail_gib = _host_mem_available_gib()
    if avail_gib is not None:
        # Leave >=6 GiB free above startup memguard; ~1.5 GiB peak RSS per offline CuTe worker.
        mem_cap = max(1, int((avail_gib - 6.0) // 1.5))
        return max(1, min(cpu_cap, mem_cap))
    return cpu_cap


@contextlib.contextmanager
def _allow_child_spawn_in_vllm_worker():
    """Temporarily clear `daemon=True` on vLLM `WorkerProc` so `CompilePool` can spawn offline workers."""
    proc = mp.current_process()
    was_daemon = bool(getattr(proc, "daemon", False))
    saved_affinity = None
    if hasattr(os, "sched_getaffinity"):
        with contextlib.suppress(OSError):
            saved_affinity = os.sched_getaffinity(0)
            # Widen to full container cpuset (if narrowed to 1 worker core) excluding core 19 (RoCE proxy).
            all_cpus = set(range(os.cpu_count() or 1))
            if len(saved_affinity) <= 2 and len(all_cpus) > 4:
                widened = {c for c in all_cpus if c != 19}
                with contextlib.suppress(OSError):
                    os.sched_setaffinity(0, widened)
    if was_daemon:
        proc.daemon = False
    try:
        yield
    finally:
        if was_daemon:
            proc.daemon = True
        if saved_affinity is not None and hasattr(os, "sched_setaffinity"):
            with contextlib.suppress(OSError):
                os.sched_setaffinity(0, saved_affinity)


def compile_bf12_specs_parallel(
    specs: list[tuple[int, int, int, Any, Any, Any]],
) -> int:
    """Compile deduplicated `(n, k, m_cap, out_dtype, exp_lut, device)` BF12 GEMV kernels in parallel.

    Uses `b12x._lib.compile_pool.CompilePool` (`CUDA_VISIBLE_DEVICES=""` offline
    workers that exit after compilation, leaving 0 MiB of MLIR/LLVM heap in the
    serving worker) when available, falling back cleanly to inline `compile_bf12_csr_gemv`.
    """
    if not specs:
        return 0
    try:
        from b12x.gemm import bf12_csr_gemv as bf12
    except ImportError:
        return 0
    compile_fn = getattr(bf12, "compile_bf12_csr_gemv", None)
    if not callable(compile_fn):
        return 0

    t0 = time.perf_counter()
    # Deduplicate by `(n, k, m_cap, out_dtype, exp_lut_bytes)`.
    unique: dict[tuple[int, int, int, str, bytes], tuple[int, int, int, Any, Any, Any]] = {}
    for n, k, m_cap, out_dtype, exp_lut, device in specs:
        lut_bytes = (
            bytes(exp_lut.detach().cpu().numpy().tobytes())
            if hasattr(exp_lut, "detach")
            else bytes(exp_lut)
        )
        key = (int(n), int(k), int(m_cap), str(out_dtype), lut_bytes)
        if key not in unique:
            unique[key] = (int(n), int(k), int(m_cap), out_dtype, exp_lut, device)

    deduped = list(unique.values())
    workers = recommended_compile_workers()
    used_pool = False

    if workers > 1 and os.environ.get("VLLM_NEMOCHONK_BF12_PARALLEL_COMPILE", "1") == "1":
        try:
            from b12x.gemm.bf12_csr_gemv._kernel import normalize_output_dtype
            from b12x.gemm.bf12_csr_gemv._tuning import BF12CSRGemvQuery
            from b12x.preparation.session import PreparationSession

            # Group plans by target CUDA device.
            by_device: dict[Any, list[Any]] = {}
            for idx, (n, k, m_cap, out_dtype, exp_lut, device) in enumerate(deduped):
                dtype_name, _ = normalize_output_dtype(out_dtype)
                q = BF12CSRGemvQuery(
                    max_rows=max(1, int(m_cap)),
                    in_features=int(k),
                    out_features=int(n),
                    output_dtype=dtype_name,
                    exp_lut=exp_lut,
                )
                p = bf12.plan(q)
                by_device.setdefault(device, []).append(p.request(name=f"bf12_{idx}"))

            with _allow_child_spawn_in_vllm_worker():
                for dev, requests in by_device.items():
                    with PreparationSession(
                        device=dev,
                        autotune=False,
                        compile_workers=workers,
                    ) as session:
                        session.prepare(tuple(requests))
                used_pool = True
        except Exception as exc:  # noqa: BLE001
            logger.debug("BF12 PreparationSession pool unavailable (%s); hydrating inline.", exc)

    # Hydrate in-process launcher table from warm disk cache (or compile inline if fallback).
    for n, k, m_cap, out_dtype, exp_lut, device in deduped:
        bf12.compile_bf12_csr_gemv(
            n,
            k,
            m_cap,
            out_dtype,
            exp_lut=exp_lut,
            device=device,
        )

    elapsed = time.perf_counter() - t0
    logger.info(
        "Spark NemoChonk BF12+CSR kernel warmup: prepared %d unique specializations "
        "(from %d requests, pool=%s, workers=%d) in %.2fs.",
        len(deduped),
        len(specs),
        used_pool,
        workers,
        elapsed,
    )
    return len(deduped)


install_roce_busy_lease_hooks = install_roce_worker_busy_hook


__all__ = [
    "ROCE_LEASE",
    "RoceBusyLeaseController",
    "compile_bf12_specs_parallel",
    "install_roce_busy_lease_hooks",
    "install_roce_locked_thp_hooks",
    "install_roce_worker_busy_hook",
    "recommended_compile_workers",
    "roce_oneshot_locked_l2_enabled",
    "sparknet_roce_thp_enabled",
]
