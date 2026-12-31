# SPDX-License-Identifier: Apache-2.0
"""Passive, observation-only memory pressure telemetry for GB10 rings.

This is a **companion** to `scripts/memguard.sh`, never a replacement or a
dependency of it.  The hard-stop guard remains a self-contained shell loop that
reads `/proc/meminfo` directly and never waits for this observer, the gateway,
metrics HTTP, process enumeration, a second observation or disk I/O.

The observer:
- reads `/proc/meminfo`, `/proc/pressure/memory`, `/proc/vmstat`, cgroup v2
  memory files and optional `/metrics` counters;
- adapts sampling from 1 s to 250 ms below 5 GiB available;
- raises a *shadow* admission warning below 4 GiB (observation only; it never
  admits, drains or kills anything);
- applies a 512 MiB hysteresis + 10 s dwell before de-escalating;
- keeps at least 120 s of rolling history;
- reports its own probe cost so overhead can be measured during qualification.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import time
from typing import Any

from .prometheus import parse_prometheus_text

MIB = 1024 * 1024


@dataclass(frozen=True)
class PressureConfig:
    normal_interval_s: float = 1.0
    elevated_interval_s: float = 0.25
    elevated_below_gib: float = 5.0
    shadow_admission_below_gib: float = 4.0
    warn_below_gib: float = 3.0
    kill_below_gib: float = 2.0
    recovery_hysteresis_gib: float = 0.5
    recovery_dwell_s: float = 10.0
    history_s: float = 120.0

    @property
    def elevated_below_kib(self) -> int:
        return int(self.elevated_below_gib * MIB)

    @property
    def shadow_admission_below_kib(self) -> int:
        return int(self.shadow_admission_below_gib * MIB)

    @property
    def warn_below_kib(self) -> int:
        return int(self.warn_below_gib * MIB)

    @property
    def kill_below_kib(self) -> int:
        return int(self.kill_below_gib * MIB)

    @property
    def recovery_hysteresis_kib(self) -> int:
        return int(self.recovery_hysteresis_gib * MIB)


PSI_FIELDS = ("avg10", "avg60", "avg300", "total")
VMSTAT_WANTED = (
    "allocstall",
    "allocstall_direct",
    "allocstall_kswapd",
    "allocstall_movable",
    "pgscan_direct",
    "pgscan_kswapd",
    "pgscan_direct_throttle",
    "pgsteal_direct",
    "pgsteal_kswapd",
    "pgmajfault",
    "pgfault",
    "pswpin",
    "pswpout",
    "nr_free_pages",
    "nr_zone_inactive_anon",
    "nr_zone_active_anon",
    "nr_zone_inactive_file",
    "nr_zone_active_file",
    "workingset_refault_anon",
    "workingset_refault_file",
    "workingset_activate_anon",
    "workingset_activate_file",
)


def _int_from_text(text: str) -> int | None:
    try:
        return int(text.strip().split()[0])
    except (ValueError, IndexError):
        return None


def parse_meminfo(text: str) -> dict[str, int]:
    """Parse every `Key: N kB` line into a dict of KiB integers."""
    out: dict[str, int] = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, rest = line.split(":", 1)
        parts = rest.split()
        if not parts:
            continue
        try:
            value = int(parts[0])
        except ValueError:
            continue
        out[key.strip()] = value
    return out


def parse_psi(text: str) -> dict[str, dict[str, float]]:
    """Parse `/proc/pressure/memory` (or cgroup `memory.pressure`)."""
    out: dict[str, dict[str, float]] = {}
    for line in text.splitlines():
        parts = line.split()
        if not parts or parts[0] not in ("some", "full"):
            continue
        row: dict[str, float] = {}
        for token in parts[1:]:
            if "=" not in token:
                continue
            key, value = token.split("=", 1)
            try:
                row[key] = float(value)
            except ValueError:
                continue
        if row:
            out[parts[0]] = row
    return out


def parse_vmstat(text: str, *, wanted: tuple[str, ...] = VMSTAT_WANTED) -> dict[str, int]:
    """Parse selected `/proc/vmstat` counters."""
    out: dict[str, int] = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) != 2 or parts[0] not in wanted:
            continue
        try:
            out[parts[0]] = int(parts[1])
        except ValueError:
            continue
    return out


def parse_key_value_ints(text: str) -> dict[str, int]:
    """Parse cgroup `memory.stat` / `memory.events` flat key-value files."""
    out: dict[str, int] = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) != 2:
            continue
        try:
            out[parts[0]] = int(parts[1])
        except ValueError:
            continue
    return out


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def read_cgroup_sample(cgroup_dir: Path) -> dict[str, Any]:
    """Read cgroup v2 memory telemetry; missing files are reported explicitly."""
    out: dict[str, Any] = {"dir": str(cgroup_dir)}
    required = {
        "memory.current",
        "memory.stat",
        "memory.events",
        "memory.pressure",
    }
    missing: list[str] = []
    missing_optional: list[str] = []
    for name, key, parser in (
        ("memory.current", "memory_current", _int_from_text),
        ("memory.max", "memory_max", _int_from_text),
        ("memory.high", "memory_high", _int_from_text),
        ("memory.swap.current", "swap_current", _int_from_text),
        ("memory.swap.max", "swap_max", _int_from_text),
    ):
        text = _read_text(cgroup_dir / name)
        if text is None:
            (missing if name in required else missing_optional).append(name)
            continue
        value = parser(text)
        if value is not None:
            out[key] = value
    for name, key in (
        ("memory.stat", "memory_stat"),
        ("memory.events", "memory_events"),
        ("memory.swap.events", "swap_events"),
    ):
        text = _read_text(cgroup_dir / name)
        if text is None:
            (missing if name in required else missing_optional).append(name)
            continue
        out[key] = parse_key_value_ints(text)
    text = _read_text(cgroup_dir / "memory.pressure")
    if text is None:
        missing.append("memory.pressure")
    else:
        out["memory_pressure"] = parse_psi(text)
    if missing:
        out["missing"] = missing
    if missing_optional:
        out["missing_optional"] = missing_optional
    return out


def extract_runtime_metrics(text: str) -> dict[str, Any]:
    """Extract aggregate inference/runtime telemetry from Prometheus text.

    Only aggregate counters and gauges are retained; prompt and response
    contents are never sent to the observer.
    """
    parsed = parse_prometheus_text(text)
    gauges = (
        "vllm:kv_cache_usage_perc",
        "vllm:num_requests_running",
        "vllm:num_requests_waiting",
        "vllm:num_requests_waiting_by_reason",
        "vllm:engine_sleep_state",
        "vllm:admission_rejections_total",
        "process_resident_memory_bytes",
        "process_cpu_seconds_total",
    )
    counters = (
        "vllm:num_preemptions_total",
        "vllm:prefix_cache_hits_total",
        "vllm:prefix_cache_queries_total",
        "vllm:external_prefix_cache_hits_total",
        "vllm:external_prefix_cache_queries_total",
        "vllm:prompt_tokens_total",
        "vllm:prompt_tokens_cached_total",
        "vllm:generation_tokens_total",
        "vllm:mm_cache_hits_total",
        "vllm:mm_cache_queries_total",
        "vllm:spec_decode_num_accepted_tokens_total",
        "vllm:spec_decode_num_draft_tokens_total",
        "vllm:spec_decode_num_verified_tokens_total",
        "vllm:spec_decode_num_drafts_total",
        "vllm:spec_decode_num_accepted_tokens_per_pos_total",
        "vllm:spec_decode_num_draft_tokens_per_pos_total",
        "vllm:spec_decode_num_verified_tokens_per_pos_total",
        "vllm:request_prefill_kv_computed_tokens_sum",
        "vllm:request_prefill_kv_computed_tokens_count",
        "vllm:time_to_first_token_seconds_sum",
        "vllm:time_to_first_token_seconds_count",
        "vllm:request_prefill_time_seconds_sum",
        "vllm:request_prefill_time_seconds_count",
        "vllm:request_decode_time_seconds_sum",
        "vllm:request_decode_time_seconds_count",
        "vllm:e2e_request_latency_seconds_sum",
        "vllm:e2e_request_latency_seconds_count",
    )
    out: dict[str, Any] = {}
    by_name: dict[str, list[Any]] = {}
    for sample in parsed.samples:
        by_name.setdefault(sample.name, []).append(sample)
    for name in gauges:
        samples = by_name.get(name, [])
        if not samples:
            continue
        if name == "vllm:num_requests_waiting_by_reason":
            out["num_requests_waiting_by_reason"] = {
                ",".join(f"{k}={v}" for k, v in sorted(s.labels.items())): s.value
                for s in samples
            }
        elif name == "vllm:engine_sleep_state":
            out["engine_sleep_state"] = {str(s.value): (s.labels or {}) for s in samples}
        else:
            out[name.split(":", 1)[-1]] = sum(s.value for s in samples)
    for name in counters:
        samples = by_name.get(name, [])
        if samples:
            out[name.split(":", 1)[-1]] = sum(s.value for s in samples)
    for name in (
        "vllm:spec_decode_num_accepted_tokens_per_pos_total",
        "vllm:spec_decode_num_draft_tokens_per_pos_total",
        "vllm:spec_decode_num_verified_tokens_per_pos_total",
    ):
        samples = by_name.get(name, [])
        if samples:
            out[name.split(":", 1)[-1] + "_by_position"] = {
                ",".join(f"{k}={v}" for k, v in sorted(s.labels.items())): s.value
                for s in samples
            }
    if parsed.errors:
        out["_parse_errors"] = parsed.errors[:5]
    return out


@dataclass
class PressureSample:
    t_mono_ns: int
    utc: str
    rank: int | None = None
    node: str | None = None
    meminfo: dict[str, int] = field(default_factory=dict)
    psi_memory: dict[str, dict[str, float]] = field(default_factory=dict)
    vmstat: dict[str, int] = field(default_factory=dict)
    cgroup: dict[str, Any] = field(default_factory=dict)
    runtime: dict[str, Any] = field(default_factory=dict)
    gateway: dict[str, Any] = field(default_factory=dict)
    probe_duration_ms: float | None = None
    process_cpu_ms_delta: float | None = None
    rss_kib: int | None = None
    errors: list[str] = field(default_factory=list)

    @property
    def mem_available_kib(self) -> int | None:
        value = self.meminfo.get("MemAvailable")
        return int(value) if isinstance(value, (int, float)) else None


def read_host_sample(
    *,
    proc_root: str | os.PathLike[str] = "/proc",
    cgroup_dir: str | os.PathLike[str] | None = None,
    metrics_text: str | None = None,
    gateway: dict[str, Any] | None = None,
    rank: int | None = None,
    node: str | None = None,
) -> PressureSample:
    """Read one passive host telemetry sample."""
    proc = Path(proc_root)
    errors: list[str] = []
    t0 = time.monotonic_ns()
    cpu0 = time.process_time_ns()
    meminfo_text = _read_text(proc / "meminfo")
    meminfo = parse_meminfo(meminfo_text) if meminfo_text else {}
    if meminfo_text is None:
        errors.append("meminfo_unreadable")
    psi_text = _read_text(proc / "pressure" / "memory")
    psi = parse_psi(psi_text) if psi_text else {}
    if psi_text is None:
        errors.append("psi_memory_unreadable")
    vm_text = _read_text(proc / "vmstat")
    vmstat = parse_vmstat(vm_text) if vm_text else {}
    if vm_text is None:
        errors.append("vmstat_unreadable")

    if cgroup_dir is None:
        for candidate in (
            Path("/sys/fs/cgroup"),
            proc.parent / "sys" / "fs" / "cgroup",
        ):
            if (candidate / "memory.current").is_file() or (
                candidate / "memory.stat"
            ).is_file():
                cgroup_dir = candidate
                break
    cgroup: dict[str, Any] = {}
    if cgroup_dir is not None:
        cgroup = read_cgroup_sample(Path(cgroup_dir))
        if cgroup.get("missing"):
            errors.append(f"cgroup_missing:{','.join(cgroup['missing'])}")

    runtime: dict[str, Any] = {}
    if metrics_text:
        runtime = extract_runtime_metrics(metrics_text)
        if runtime.get("_parse_errors"):
            errors.append("metrics_parse_errors")
    rss_kib = None
    statm = _read_text(proc / "self" / "statm")
    if statm:
        parts = statm.split()
        if len(parts) >= 2:
            try:
                rss_kib = int(parts[1]) * (os.sysconf("SC_PAGE_SIZE") // 1024)
            except (ValueError, OSError):
                rss_kib = None
    t1 = time.monotonic_ns()
    cpu1 = time.process_time_ns()
    return PressureSample(
        t_mono_ns=t1,
        utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        rank=rank,
        node=node,
        meminfo=meminfo,
        psi_memory=psi,
        vmstat=vmstat,
        cgroup=cgroup,
        runtime=runtime,
        gateway=gateway or {},
        probe_duration_ms=(t1 - t0) / 1e6,
        process_cpu_ms_delta=(cpu1 - cpu0) / 1e6,
        rss_kib=rss_kib,
        errors=errors,
    )


def _counter_delta(
    prev: dict[str, Any], curr: dict[str, Any], keys: tuple[str, ...]
) -> tuple[dict[str, float], list[str]]:
    deltas: dict[str, float] = {}
    resets: list[str] = []
    for key in keys:
        old = prev.get(key)
        new = curr.get(key)
        if not isinstance(old, (int, float)) or not isinstance(new, (int, float)):
            continue
        if new < old:
            resets.append(key)
            continue
        deltas[key] = float(new - old)
    return deltas, resets


@dataclass
class ObserverState:
    elevated: bool = False
    elevated_above_since_s: float | None = None
    shadow_warning: bool = False
    shadow_above_since_s: float | None = None
    last_interval_s: float | None = None
    last_record: dict[str, Any] | None = None


class PressureObserver:
    """Observation-only adaptive pressure controller with hysteresis and history."""

    def __init__(self, config: PressureConfig | None = None) -> None:
        self.config = config or PressureConfig()
        self.state = ObserverState()
        self.history: deque[dict[str, Any]] = deque()
        self._last_sample: PressureSample | None = None
        self._last_psi: dict[str, dict[str, float]] | None = None
        self._last_vmstat: dict[str, int] | None = None
        self._last_runtime: dict[str, Any] | None = None
        self.summary = {
            "samples": 0,
            "normal_interval_samples": 0,
            "elevated_interval_samples": 0,
            "shadow_admission_samples": 0,
            "guard_warning_samples": 0,
            "guard_kill_samples": 0,
            "min_available_kib": None,
            "max_decline_mib_per_s": 0.0,
            "max_psi_some_delta": 0.0,
            "max_psi_full_delta": 0.0,
        }

    def sampling_interval_s(self) -> float:
        return (
            self.config.elevated_interval_s
            if self.state.elevated
            else self.config.normal_interval_s
        )

    def observe(self, sample: PressureSample) -> dict[str, Any]:
        cfg = self.config
        now_s = sample.t_mono_ns / 1e9
        prev = self._last_sample
        elapsed = (
            max(0.0, (sample.t_mono_ns - prev.t_mono_ns) / 1e9) if prev is not None else 0.0
        )
        avail = sample.mem_available_kib
        records: dict[str, Any] = {
            "t_mono_s": round(now_s, 6),
            "utc": sample.utc,
            "rank": sample.rank,
            "node": sample.node,
            "mode": "observe_only",
            "admission_action": "none",
            "interval_s": round(elapsed, 4),
            "mem_available_kib": avail,
            "mem_available_gib": round(avail / MIB, 4) if avail is not None else None,
            "probe_duration_ms": round(sample.probe_duration_ms, 3)
            if sample.probe_duration_ms is not None
            else None,
            "process_cpu_ms_delta": round(sample.process_cpu_ms_delta, 3)
            if sample.process_cpu_ms_delta is not None
            else None,
            "rss_kib": sample.rss_kib,
            "errors": list(sample.errors),
        }

        # Hysteresis/dwell state transitions.  Missing readings do not
        # de-escalate or escalate; they are recorded as errors.
        events: list[str] = []
        if avail is not None:
            cfg = self.config
            if not self.state.elevated:
                if avail < cfg.elevated_below_kib:
                    self.state.elevated = True
                    self.state.elevated_above_since_s = None
                    events.append("elevated_enter")
            else:
                if avail >= cfg.elevated_below_kib + cfg.recovery_hysteresis_kib:
                    if self.state.elevated_above_since_s is None:
                        self.state.elevated_above_since_s = now_s
                    elif now_s - self.state.elevated_above_since_s >= cfg.recovery_dwell_s:
                        self.state.elevated = False
                        self.state.elevated_above_since_s = None
                        events.append("elevated_recover")
                else:
                    self.state.elevated_above_since_s = None

            if not self.state.shadow_warning:
                if avail < cfg.shadow_admission_below_kib:
                    self.state.shadow_warning = True
                    self.state.shadow_above_since_s = None
                    events.append("shadow_admission_warning_enter")
            else:
                if avail >= cfg.shadow_admission_below_kib + cfg.recovery_hysteresis_kib:
                    if self.state.shadow_above_since_s is None:
                        self.state.shadow_above_since_s = now_s
                    elif now_s - self.state.shadow_above_since_s >= cfg.recovery_dwell_s:
                        self.state.shadow_warning = False
                        self.state.shadow_above_since_s = None
                        events.append("shadow_admission_warning_recover")
                else:
                    self.state.shadow_above_since_s = None

        guard_warning = avail is not None and avail < cfg.warn_below_kib
        guard_kill_below = avail is not None and avail < cfg.kill_below_kib
        records.update(
            {
                "elevated": bool(self.state.elevated),
                "shadow_admission_warning": bool(self.state.shadow_warning),
                "guard_warning_below": bool(guard_warning),
                "guard_kill_below": bool(guard_kill_below),
                "suggested_next_interval_s": self.sampling_interval_s(),
                "events": events,
            }
        )

        # Declining available memory (average over the actual interval).
        if prev is not None and avail is not None and prev.mem_available_kib is not None and elapsed > 0:
            decline_kib = prev.mem_available_kib - avail
            decline_mib_s = decline_kib / 1024.0 / elapsed
            records["mem_available_delta_kib"] = int(-decline_kib)
            records["mem_decline_mib_per_s"] = round(decline_mib_s, 3)
            if decline_mib_s > float(self.summary["max_decline_mib_per_s"]):
                self.summary["max_decline_mib_per_s"] = round(decline_mib_s, 3)
        else:
            records["mem_available_delta_kib"] = None
            records["mem_decline_mib_per_s"] = None

        # PSI cumulative totals over the actual interval (not the 10 s averages).
        psi_delta: dict[str, Any] = {}
        if self._last_psi is not None and elapsed > 0:
            for kind in ("some", "full"):
                old = self._last_psi.get(kind, {}).get("total")
                new = sample.psi_memory.get(kind, {}).get("total")
                if isinstance(old, (int, float)) and isinstance(new, (int, float)) and new >= old:
                    d = float(new - old)
                    psi_delta[kind] = {
                        "total_us_delta": d,
                        "fraction_of_interval": round(d / (elapsed * 1e6), 6),
                        "avg10": sample.psi_memory.get(kind, {}).get("avg10"),
                        "avg60": sample.psi_memory.get(kind, {}).get("avg60"),
                        "avg300": sample.psi_memory.get(kind, {}).get("avg300"),
                    }
                    if kind in ("some", "full"):
                        key = f"max_psi_{kind}_delta"
                        if d > float(self.summary[key]):
                            self.summary[key] = round(d, 3)
        records["psi_memory_delta"] = psi_delta

        vmstat_delta: dict[str, float] = {}
        if self._last_vmstat is not None:
            vmstat_delta, vm_resets = _counter_delta(self._last_vmstat, sample.vmstat, VMSTAT_WANTED)
            if vm_resets:
                records["vmstat_counter_resets"] = vm_resets
        records["vmstat_delta"] = vmstat_delta
        records["vmstat"] = dict(sample.vmstat)

        runtime_delta: dict[str, float] = {}
        runtime_rates: dict[str, float] = {}
        if self._last_runtime is not None and elapsed > 0:
            counter_keys = tuple(
                k
                for k, v in sample.runtime.items()
                if isinstance(v, (int, float))
                and k
                in (
                    "num_preemptions_total",
                    "prefix_cache_hits_total",
                    "prefix_cache_queries_total",
                    "external_prefix_cache_hits_total",
                    "external_prefix_cache_queries_total",
                    "prompt_tokens_total",
                    "prompt_tokens_cached_total",
                    "generation_tokens_total",
                    "mm_cache_hits_total",
                    "mm_cache_queries_total",
                    "spec_decode_num_accepted_tokens_total",
                    "spec_decode_num_draft_tokens_total",
                    "spec_decode_num_verified_tokens_total",
                    "spec_decode_num_drafts_total",
                    "request_prefill_kv_computed_tokens_sum",
                    "request_prefill_kv_computed_tokens_count",
                    "time_to_first_token_seconds_sum",
                    "time_to_first_token_seconds_count",
                    "request_prefill_time_seconds_sum",
                    "request_prefill_time_seconds_count",
                    "request_decode_time_seconds_sum",
                    "request_decode_time_seconds_count",
                    "e2e_request_latency_seconds_sum",
                    "e2e_request_latency_seconds_count",
                )
            )
            runtime_delta, _ = _counter_delta(self._last_runtime, sample.runtime, counter_keys)
            for key, value in runtime_delta.items():
                runtime_rates[key] = round(value / elapsed, 4)
            queries = runtime_delta.get("prefix_cache_queries_total", 0.0)
            hits = runtime_delta.get("prefix_cache_hits_total", 0.0)
            if queries > 0:
                records["prefix_cache_hit_rate_delta"] = round(hits / queries, 6)
            drafts = runtime_delta.get("spec_decode_num_drafts_total", 0.0)
            accepted = runtime_delta.get("spec_decode_num_accepted_tokens_total", 0.0)
            if drafts > 0:
                records["draft_acceptance_tokens_per_draft_delta"] = round(accepted / drafts, 4)
        records["runtime_delta"] = runtime_delta
        records["runtime_rates_per_s"] = runtime_rates
        records["runtime"] = dict(sample.runtime)
        records["gateway"] = dict(sample.gateway)

        # Keep the full expanded host fields for offline analysis.
        records["meminfo"] = dict(sample.meminfo)
        records["cgroup"] = dict(sample.cgroup)

        if avail is not None:
            cur_min = self.summary["min_available_kib"]
            if cur_min is None or avail < int(cur_min):
                self.summary["min_available_kib"] = int(avail)
        self.summary["samples"] = int(self.summary["samples"]) + 1
        if self.state.elevated:
            self.summary["elevated_interval_samples"] = (
                int(self.summary["elevated_interval_samples"]) + 1
            )
        else:
            self.summary["normal_interval_samples"] = (
                int(self.summary["normal_interval_samples"]) + 1
            )
        if self.state.shadow_warning:
            self.summary["shadow_admission_samples"] = (
                int(self.summary["shadow_admission_samples"]) + 1
            )
        if guard_warning:
            self.summary["guard_warning_samples"] = (
                int(self.summary["guard_warning_samples"]) + 1
            )
        if guard_kill_below:
            self.summary["guard_kill_samples"] = int(self.summary["guard_kill_samples"]) + 1

        self.history.append(records)
        cutoff = now_s - self.config.history_s
        while self.history and float(self.history[0]["t_mono_s"]) < cutoff:
            self.history.popleft()

        self._last_sample = sample
        self._last_psi = dict(sample.psi_memory)
        self._last_vmstat = dict(sample.vmstat)
        self._last_runtime = dict(sample.runtime)
        self.state.last_interval_s = elapsed
        self.state.last_record = records
        return records

    def finish_summary(self) -> dict[str, Any]:
        out = dict(self.summary)
        out["history_samples"] = len(self.history)
        out["history_span_s"] = (
            round(
                float(self.history[-1]["t_mono_s"]) - float(self.history[0]["t_mono_s"]), 3
            )
            if len(self.history) >= 2
            else 0.0
        )
        out["memory_mode"] = "observe_only"
        out["note"] = (
            "Shadow admission warning is observation-only. The 2 GiB hard stop "
            "remains scripts/memguard.sh; this observer never signals it."
        )
        return out


__all__ = [
    "MIB",
    "ObserverState",
    "PressureConfig",
    "PressureObserver",
    "PressureSample",
    "PSI_FIELDS",
    "VMSTAT_WANTED",
    "extract_runtime_metrics",
    "parse_key_value_ints",
    "parse_meminfo",
    "parse_psi",
    "parse_vmstat",
    "read_cgroup_sample",
    "read_host_sample",
]
