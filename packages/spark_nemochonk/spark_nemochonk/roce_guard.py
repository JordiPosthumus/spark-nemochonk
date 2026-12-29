# SPDX-License-Identifier: Apache-2.0
"""SparkNet v0.9.4+ RoCE proxy busy-lease controller, fail-stop attribution, and multi-core JIT warmup.

In `dgx-spark-networking` (`sparknet`) `v0.9.4+`, `SPARKNET_ROCE_HOST_WAKE=1` parks
`sparknet-proxy` on an untimed `FUTEX_WAIT_PRIVATE` after `SPARKNET_ROCE_IDLE_SPIN_MS`
(`0.0` idle CPU wakeups/s). While eager Python collectives call `roce_wake_all()`,
replaying a captured CUDA graph (`CUDAGraph.replay()`) bypasses Python `all_reduce()`
and writes doorbells directly from the GPU.

Following Christopher Owen's `_RoceBusyLeaseController` design (`spark-ds41f`),
this module:
1. Holds `roce_host_busy_enter()` (`"spin"`) or `roce_host_poll_busy_enter()`
   (`"poll"` on multi-second eager prefill chunks when `SPARKNET_ROCE_PREFILL_POLL_BUSY=1`)
   continuously across back-to-back `Worker.execute_model` + `Worker.sample_tokens`
   steps without per-step `cudaLaunchHostFunc` interrupts, releasing the lease
   only after host activity has been quiet for `200 ms` *and* `stream.query()`
   confirms queued GPU work has drained.
2. Re-raises any GPU collective timeout / `trap;` launch failure with the exact
   peer rank and HCA diagnostic from `SparknetOneShotAllReduce.failure()`.
3. Parallelizes cold-boot `sparknet` TileLang collective compilation and
   `b12x` `bf12_csr_gemv` CuTe-DSL compilation across offline worker processes
   (`CUDA_VISIBLE_DEVICES=""`, zero resident compiler heap in the serving worker).
"""

from __future__ import annotations

from collections.abc import Callable
import concurrent.futures
import contextlib
import logging
import multiprocessing as mp
import os
from pathlib import Path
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


def install_roce_worker_busy_hook() -> bool:
    """Wrap `Worker.execute_model` and `Worker.sample_tokens` with RoCE busy leases & fail-stop."""
    global _WORKER_ROCE_HOOK_INSTALLED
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


__all__ = [
    "ROCE_LEASE",
    "RoceBusyLeaseController",
    "compile_bf12_specs_parallel",
    "install_roce_worker_busy_hook",
    "recommended_compile_workers",
]
