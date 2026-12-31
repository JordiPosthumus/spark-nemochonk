# SPDX-License-Identifier: Apache-2.0
"""Independent two-snapshot drain proof and benchmark-window gateway monitor.

The benchmark preflight must not infer a drained ring from a single substring
scan.  A complete observation independently establishes:

- the selected ring's gateway admission is disabled (`gateway_drained` with
  zero gateway load/queue);
- every relevant node's socket inspection succeeded and found zero external
  clients on port 8000;
- the exact `vllm:num_requests_running` and `vllm:num_requests_waiting`
  families are present, and every sample in both families is finite and
  exactly zero;
- the runtime/container identity is unchanged between two complete snapshots
  taken at least 1.5 s apart.

Two clean snapshots still cannot prevent a race after the second observation,
so `GatewayDrainMonitor` polls the gateway during the benchmark window and
records/aborts on any admission re-enable or ring replacement.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any, Callable

try:
    from spark_nemochonk.prometheus import parse_prometheus_text
except ImportError:  # direct `bin/spark` invocation without the package on PYTHONPATH
    _PKG = Path(__file__).resolve().parents[1] / "packages" / "spark_nemochonk"
    if str(_PKG) not in sys.path:
        sys.path.insert(0, str(_PKG))
    from spark_nemochonk.prometheus import parse_prometheus_text


MIN_DRAIN_INTERVAL_S = 1.5
RUNNING_FAMILY = "vllm:num_requests_running"
WAITING_FAMILY = "vllm:num_requests_waiting"


@dataclass(frozen=True)
class NodeSocketProbe:
    name: str
    socket_probe_ok: bool
    external_clients: int
    container_id: str = ""
    image_id: str = ""
    error: str = ""


@dataclass(frozen=True)
class GatewayDrainState:
    ok: bool
    ring_id: str
    gateway_drained: bool
    drained: bool
    load: float | None
    queued: float | None
    healthy: bool | None
    runtime_identity: str
    problems: tuple[str, ...] = ()
    raw: dict[str, Any] = field(default_factory=dict, compare=False, repr=False)


@dataclass(frozen=True)
class DrainSnapshot:
    monotonic_ns: int
    gateway_drained: bool
    socket_probe_ok: bool
    external_clients: int
    running: tuple[float, ...]
    waiting: tuple[float, ...]
    runtime_identity: str
    problems: tuple[str, ...] = ()
    metrics_url: str = ""
    node_probes: tuple[NodeSocketProbe, ...] = ()
    gateway_problems: tuple[str, ...] = ()
    metric_problems: tuple[str, ...] = ()
    ring_id: str = ""

    @property
    def complete(self) -> bool:
        return not self.problems and self.gateway_drained and self.socket_probe_ok and self.external_clients == 0

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["complete"] = self.complete
        return out


@dataclass(frozen=True)
class DrainProofResult:
    ok: bool
    problems: tuple[str, ...]
    snapshots: tuple[DrainSnapshot, ...]
    interval_s: float | None = None
    min_interval_s: float = MIN_DRAIN_INTERVAL_S
    runtime_identity: str = ""
    ring_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "problems": list(self.problems),
            "interval_s": self.interval_s,
            "min_interval_s": self.min_interval_s,
            "runtime_identity": self.runtime_identity,
            "ring_id": self.ring_id,
            "snapshots": [s.to_dict() for s in self.snapshots],
        }


def _json_fingerprint(payload: dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def resolve_gateway_ring_id(
    status: dict[str, Any],
    *,
    ring_id: str | None = None,
    model_name: str | None = None,
) -> tuple[str | None, str | None]:
    """Resolve the selected ring, or return `(None, error)`."""
    workers = status.get("workers")
    if not isinstance(workers, list):
        return None, "gateway status did not contain a workers list"
    if ring_id:
        matches = [w for w in workers if isinstance(w, dict) and w.get("id") == ring_id]
        if not matches:
            return None, f"gateway status has no worker matching ring id {ring_id!r}"
        return ring_id, None
    if model_name:
        matches = [
            w
            for w in workers
            if isinstance(w, dict)
            and (
                w.get("served_model") == model_name
                or w.get("model_pool") == model_name
                or model_name in (w.get("model_aliases") or {})
                or model_name in (w.get("model_aliases") or {}).values()
            )
        ]
        if len(matches) == 1:
            return str(matches[0].get("id")), None
        if len(matches) > 1:
            return None, f"gateway has multiple workers matching model {model_name!r}; pass ring id"
    return None, "gateway ring id was not provided and could not be resolved uniquely"


def parse_gateway_drain_state(
    status: dict[str, Any], *, ring_id: str, node_probes: tuple[NodeSocketProbe, ...] = ()
) -> GatewayDrainState:
    """Require gateway admission disabled for the selected ring."""
    problems: list[str] = []
    workers = status.get("workers")
    if not isinstance(workers, list):
        return GatewayDrainState(
            ok=False,
            ring_id=ring_id,
            gateway_drained=False,
            drained=False,
            load=None,
            queued=None,
            healthy=None,
            runtime_identity="",
            problems=("gateway status did not contain a workers list",),
        )
    matches = [w for w in workers if isinstance(w, dict) and w.get("id") == ring_id]
    if len(matches) != 1:
        problems.append(f"gateway status has {len(matches)} worker(s) matching ring id {ring_id!r}")
        return GatewayDrainState(
            ok=False,
            ring_id=ring_id,
            gateway_drained=False,
            drained=False,
            load=None,
            queued=None,
            healthy=None,
            runtime_identity="",
            problems=tuple(problems),
        )
    ring = matches[0]
    if ring.get("archived") is True:
        problems.append(f"gateway ring {ring_id!r} is archived")
    present = ring.get("present")
    if present is not True:
        problems.append(f"gateway ring {ring_id!r} is not present (present={present!r})")
    drained_field = ring.get("drained")
    gateway_drained_field = ring.get("gateway_drained")
    if gateway_drained_field is not True:
        problems.append(
            f"gateway ring {ring_id!r} gateway_drained={gateway_drained_field!r} (must be true)"
        )
    if drained_field is not True:
        problems.append(
            f"gateway ring {ring_id!r} drained={drained_field!r} (must be true)"
        )
    load = ring.get("load")
    queued = ring.get("queued")
    for name, value in (("load", load), ("queued", queued)):
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(float(value)):
            problems.append(f"gateway ring {ring_id!r} {name}={value!r} is not finite")
        elif float(value) != 0.0:
            problems.append(f"gateway ring {ring_id!r} {name}={value} (must be 0)")
    healthy = ring.get("is_healthy")
    if healthy is False:
        problems.append(f"gateway ring {ring_id!r} is reported unhealthy")
    identity_payload = {
        "ring": {
            key: ring.get(key)
            for key in (
                "id",
                "url",
                "ssh",
                "remote_port",
                "served_model",
                "persona_id",
                "model_pool",
            )
        },
        "nodes": [
            {
                "name": p.name,
                "container_id": p.container_id,
                "image_id": p.image_id,
            }
            for p in sorted(node_probes, key=lambda p: p.name)
        ],
    }
    identity = _json_fingerprint(identity_payload)
    return GatewayDrainState(
        ok=not problems,
        ring_id=ring_id,
        gateway_drained=gateway_drained_field is True,
        drained=drained_field is True,
        load=float(load) if isinstance(load, (int, float)) and not isinstance(load, bool) else None,
        queued=float(queued) if isinstance(queued, (int, float)) and not isinstance(queued, bool) else None,
        healthy=healthy if isinstance(healthy, bool) else None,
        runtime_identity=identity,
        problems=tuple(problems),
        raw=ring,
    )


def parse_request_families(
    text: str, *, metrics_url: str = ""
) -> tuple[tuple[float, ...], tuple[float, ...], tuple[str, ...]]:
    """Parse and strictly validate exact running/waiting families."""
    parsed = parse_prometheus_text(text)
    problems: list[str] = []
    for err in parsed.errors:
        problems.append(
            f"{metrics_url or 'metrics'} malformed line {err['line']}: {err['error']}"
        )
    running_samples = parsed.series(RUNNING_FAMILY)
    waiting_samples = parsed.series(WAITING_FAMILY)
    values: dict[str, list[float]] = {}
    for family, samples in ((RUNNING_FAMILY, running_samples), (WAITING_FAMILY, waiting_samples)):
        if not samples:
            problems.append(f"{metrics_url or 'metrics'} did not expose {family}")
        vals: list[float] = []
        for sample in samples:
            value = float(sample.value)
            if not math.isfinite(value):
                problems.append(f"{family} sample is not finite: {sample.value!r}")
            elif value < 0:
                problems.append(f"{family} sample is negative: {value}")
            elif value != 0.0:
                problems.append(
                    f"engine is not drained ({family}{sample.labels}={value}); drain external traffic before benchmarking"
                )
            vals.append(value)
        values[family] = vals
    return tuple(values[RUNNING_FAMILY]), tuple(values[WAITING_FAMILY]), tuple(problems)


def take_drain_snapshot(
    *,
    probe_metrics: Callable[[], str],
    probe_gateway: Callable[[], dict[str, Any]],
    probe_nodes: Callable[[], list[NodeSocketProbe] | tuple[NodeSocketProbe, ...]],
    ring_id: str,
    metrics_url: str = "",
    clock_ns: Callable[[], int] = time.monotonic_ns,
) -> DrainSnapshot:
    """Take one complete independent drain observation.

    Any failed probe makes the snapshot incomplete; callers must not treat a
    partially observed snapshot as drained.
    """
    problems: list[str] = []
    gateway_problems: list[str] = []
    metric_problems: list[str] = []
    node_probes: tuple[NodeSocketProbe, ...] = ()
    running: tuple[float, ...] = ()
    waiting: tuple[float, ...] = ()
    gateway_drained = False
    socket_ok = False
    external_clients = 0
    identity = ""

    try:
        node_list = tuple(probe_nodes())
    except Exception as exc:  # noqa: BLE001
        node_list = ()
        problems.append(f"socket probe failed: {exc}")
    if node_list:
        node_probes = node_list
        for probe in node_probes:
            if not probe.socket_probe_ok:
                problems.append(
                    f"{probe.name}: socket inspection failed"
                    + (f" ({probe.error})" if probe.error else "")
                )
            if probe.external_clients < 0:
                problems.append(f"{probe.name}: negative external client count {probe.external_clients}")
            external_clients += max(0, int(probe.external_clients))
            if probe.external_clients > 0:
                problems.append(
                    f"{probe.name}: port 8000 has {probe.external_clients} established external TCP connection(s)"
                )
        socket_ok = bool(node_probes) and all(p.socket_probe_ok for p in node_probes) and external_clients == 0
    else:
        problems.append("no socket probes were returned")
        socket_ok = False

    try:
        status = probe_gateway()
    except Exception as exc:  # noqa: BLE001
        status = None
        gateway_problems.append(f"gateway status probe failed: {exc}")
    if status is None:
        if not gateway_problems:
            gateway_problems.append("gateway status probe returned no data")
    else:
        state = parse_gateway_drain_state(status, ring_id=ring_id, node_probes=node_probes)
        gateway_drained = state.ok
        gateway_problems.extend(state.problems)
        identity = state.runtime_identity
    problems.extend(gateway_problems)

    try:
        metrics_text = probe_metrics()
    except Exception as exc:  # noqa: BLE001
        metrics_text = ""
        metric_problems.append(f"metrics probe failed: {exc}")
    if metrics_text:
        running, waiting, metric_problems2 = parse_request_families(metrics_text, metrics_url=metrics_url)
        metric_problems.extend(metric_problems2)
    else:
        if not metric_problems:
            metric_problems.append("metrics endpoint returned no data")
    problems.extend(metric_problems)

    fallback_identity = ""
    if not identity:
        raw_nodes = [
            {"name": p.name, "container_id": p.container_id, "image_id": p.image_id}
            for p in sorted(node_probes, key=lambda p: p.name)
        ]
        fallback_identity = _json_fingerprint({"ring_id": ring_id, "nodes": raw_nodes}) if raw_nodes else ""

    return DrainSnapshot(
        monotonic_ns=int(clock_ns()),
        gateway_drained=bool(gateway_drained),
        socket_probe_ok=bool(socket_ok),
        external_clients=int(external_clients),
        running=tuple(running),
        waiting=tuple(waiting),
        runtime_identity=identity or fallback_identity,
        problems=tuple(problems),
        metrics_url=metrics_url,
        node_probes=node_probes,
        gateway_problems=tuple(gateway_problems),
        metric_problems=tuple(metric_problems),
        ring_id=ring_id,
    )


def verify_two_snapshot_drain(
    snapshot_fn: Callable[[], DrainSnapshot],
    *,
    min_interval_s: float = MIN_DRAIN_INTERVAL_S,
    clock_ns: Callable[[], int] = time.monotonic_ns,
    sleep_fn: Callable[[float], None] = time.sleep,
    max_wait_s: float = 15.0,
) -> DrainProofResult:
    """Require two complete snapshots at least `min_interval_s` apart."""
    first = snapshot_fn()
    if not first.complete:
        return DrainProofResult(
            ok=False,
            problems=tuple(f"first snapshot incomplete: {p}" for p in first.problems)
            or ("first snapshot incomplete",),
            snapshots=(first,),
            min_interval_s=min_interval_s,
            ring_id=first.ring_id,
        )
    shutdown_wait_s = 0.0
    while True:
        elapsed_s = (clock_ns() - first.monotonic_ns) / 1e9
        if elapsed_s >= min_interval_s:
            break
        if shutdown_wait_s >= max_wait_s:
            return DrainProofResult(
                ok=False,
                problems=(
                    f"timed out waiting {min_interval_s}s between complete drain observations",
                ),
                snapshots=(first,),
                min_interval_s=min_interval_s,
                ring_id=first.ring_id,
            )
        remaining = min_interval_s - elapsed_s
        sleep_fn(min(remaining, 0.25))
        shutdown_wait_s += min(remaining, 0.25)
    second = snapshot_fn()
    interval_s = (second.monotonic_ns - first.monotonic_ns) / 1e9
    problems: list[str] = []
    if not second.complete:
        problems.extend(f"second snapshot incomplete: {p}" for p in second.problems)
    if interval_s < min_interval_s:
        problems.append(
            f"drain observations were only {interval_s:.3f}s apart (need >= {min_interval_s:.3f}s)"
        )
    if first.runtime_identity != second.runtime_identity:
        problems.append(
            "runtime identity changed between drain snapshots "
            f"({first.runtime_identity[:12]} -> {second.runtime_identity[:12]}); "
            "container replacement or ring reconfiguration detected"
        )
    return DrainProofResult(
        ok=not problems,
        problems=tuple(problems),
        snapshots=(first, second),
        interval_s=interval_s,
        min_interval_s=min_interval_s,
        runtime_identity=first.runtime_identity,
        ring_id=first.ring_id,
    )


def probe_gateway_status_command(
    command: list[str] | str,
    *,
    timeout_s: float = 10.0,
    ring_id: str | None = None,
    model_name: str | None = None,
) -> dict[str, Any]:
    """Run the configured gateway status command and parse its JSON output."""
    argv = command if isinstance(command, list) else subprocess.list2cmdline([command])
    cmd = command if isinstance(command, list) else ["bash", "-lc", command]
    del argv
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"gateway status command failed: {exc}") from exc
    if proc.returncode != 0:
        raise RuntimeError(
            f"gateway status command exited {proc.returncode}: {proc.stderr.strip()[:300]}"
        )
    try:
        status = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"gateway status output was not JSON: {exc}") from exc
    if not isinstance(status, dict):
        raise RuntimeError("gateway status JSON was not an object")
    resolved, err = resolve_gateway_ring_id(status, ring_id=ring_id, model_name=model_name)
    if err:
        raise RuntimeError(err)
    status["_resolved_ring_id"] = resolved
    return status


class GatewayDrainMonitor:
    """Background gateway drain monitor for the benchmark window."""

    def __init__(
        self,
        probe: Callable[[], dict[str, Any]],
        *,
        ring_id: str,
        interval_s: float = 2.0,
        clock_ns: Callable[[], int] = time.monotonic_ns,
    ) -> None:
        self._probe = probe
        self.ring_id = ring_id
        self.interval_s = max(0.05, float(interval_s))
        self._clock_ns = clock_ns
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self.samples: list[dict[str, Any]] = []
        self.violations: list[dict[str, Any]] = []
        self._last_state: GatewayDrainState | None = None
        self._max_samples = 20000

    def _sample(self) -> GatewayDrainState | None:
        t_ns = int(self._clock_ns())
        try:
            raw = self._probe()
            state = parse_gateway_drain_state(raw, ring_id=self.ring_id)
        except Exception as exc:  # noqa: BLE001
            state = GatewayDrainState(
                ok=False,
                ring_id=self.ring_id,
                gateway_drained=False,
                drained=False,
                load=None,
                queued=None,
                healthy=None,
                runtime_identity="",
                problems=(f"gateway status probe failed: {exc}",),
            )
        record = {
            "t_mono_ns": t_ns,
            "ok": state.ok,
            "gateway_drained": state.gateway_drained,
            "drained": state.drained,
            "load": state.load,
            "queued": state.queued,
            "healthy": state.healthy,
            "runtime_identity": state.runtime_identity,
            "problems": list(state.problems),
        }
        with self._lock:
            self._last_state = state
            self.samples.append(record)
            if len(self.samples) > self._max_samples:
                self.samples = self.samples[-self._max_samples :]
            if not state.ok:
                self.violations.append(record)
        return state

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop.clear()

        def run() -> None:
            while not self._stop.is_set():
                self._sample()
                self._stop.wait(self.interval_s)

        self._thread = threading.Thread(target=run, name="gateway-drain-monitor", daemon=True)
        self._thread.start()

    def check_now(self) -> GatewayDrainState | None:
        return self._sample()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None

    def summary(self) -> dict[str, Any]:
        with self._lock:
            return {
                "ok": not self.violations,
                "ring_id": self.ring_id,
                "samples": len(self.samples),
                "violations": list(self.violations[:50]),
                "violation_count": len(self.violations),
                "first_sample_ns": self.samples[0]["t_mono_ns"] if self.samples else None,
                "last_sample_ns": self.samples[-1]["t_mono_ns"] if self.samples else None,
            }


__all__ = [
    "DrainProofResult",
    "DrainSnapshot",
    "GatewayDrainMonitor",
    "GatewayDrainState",
    "MIN_DRAIN_INTERVAL_S",
    "NodeSocketProbe",
    "RUNNING_FAMILY",
    "WAITING_FAMILY",
    "parse_gateway_drain_state",
    "parse_request_families",
    "probe_gateway_status_command",
    "resolve_gateway_ring_id",
    "take_drain_snapshot",
    "verify_two_snapshot_drain",
]
