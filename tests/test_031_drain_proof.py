# SPDX-License-Identifier: Apache-2.0
"""Offline tests for two-snapshot benchmark drain proof and gateway monitoring."""

from __future__ import annotations

import json
import os
import subprocess
import time
from types import SimpleNamespace
from typing import Any

import pytest

from spark_nemochonk_cli import bench as bench_mod
from spark_nemochonk_cli import drain_proof as dp


def _status(
    *,
    ring_id: str = "ds41f-ring",
    gateway_drained: bool = True,
    drained: bool = True,
    load: float = 0.0,
    queued: float = 0.0,
    present: bool = True,
    healthy: bool = True,
    url: str = "http://127.0.0.1:18091",
    served_model: str = "NemoChonkFlash",
    extra_workers: list[dict] | None = None,
) -> dict:
    workers = [
        {
            "id": ring_id,
            "present": present,
            "url": url,
            "ssh": "Spark6-lan",
            "remote_port": 8000,
            "served_model": served_model,
            "model_pool": "nemochonk-flash",
            "persona_id": "nemochonk-tp3",
            "is_healthy": healthy,
            "drained": drained,
            "gateway_drained": gateway_drained,
            "load": load,
            "queued": queued,
            "archived": False,
        }
    ]
    if extra_workers:
        workers.extend(extra_workers)
    return {"workers": workers}


def _probes(*, ok: bool = True, ext: int = 0, cid: str = "cid-0", image: str = "img-0") -> list[dp.NodeSocketProbe]:
    return [
        dp.NodeSocketProbe("Spark6-lan", ok, ext, cid + "-0", image),
        dp.NodeSocketProbe("Spark4", ok, ext, cid + "-1", image),
        dp.NodeSocketProbe("Spark5", ok, ext, cid + "-2", image),
    ]


def _metrics(
    *,
    running: str = 'vllm:num_requests_running{engine="0"} 0',
    waiting: str = 'vllm:num_requests_waiting{engine="0"} 0',
    extra: str = "",
) -> str:
    return "\n".join(
        [
            "# HELP vllm:num_requests_running running",
            running,
            waiting,
            extra,
        ]
    )


def _snapshot(
    t: int,
    *,
    complete: bool = True,
    identity: str = "identity-0",
    problems: tuple[str, ...] = (),
) -> dp.DrainSnapshot:
    return dp.DrainSnapshot(
        monotonic_ns=t,
        gateway_drained=complete,
        socket_probe_ok=complete,
        external_clients=0 if complete else 1,
        running=(0.0,) if complete else (1.0,),
        waiting=(0.0,) if complete else (0.0,),
        runtime_identity=identity,
        problems=problems if complete else (problems or ("not drained",)),
        ring_id="ds41f-ring",
    )


def test_resolve_gateway_ring_id_by_explicit_or_unique_model() -> None:
    status = _status(
        extra_workers=[
            {
                "id": "ds41f-ring2",
                "served_model": "deepseek-v4.1-flash-ultra",
                "model_pool": "deepseek-v4.1-flash",
                "model_aliases": {"PoolModel": "deepseek-v4.1-flash-ultra"},
            }
        ]
    )
    assert dp.resolve_gateway_ring_id(status, ring_id="ds41f-ring") == ("ds41f-ring", None)
    assert dp.resolve_gateway_ring_id(status, model_name="NemoChonkFlash") == ("ds41f-ring", None)
    assert dp.resolve_gateway_ring_id(status, model_name="PoolModel") == ("ds41f-ring2", None)
    ring, err = dp.resolve_gateway_ring_id(status, ring_id="missing")
    assert ring is None and "no worker matching" in str(err)
    ring, err = dp.resolve_gateway_ring_id(status, model_name="ambiguous-model")
    assert ring is None and "could not be resolved" in str(err)


def test_gateway_drain_state_requires_admission_disabled_and_zero_load() -> None:
    st = dp.parse_gateway_drain_state(_status(), ring_id="ds41f-ring", node_probes=tuple(_probes()))
    assert st.ok is True
    assert st.gateway_drained is True and st.drained is True
    assert st.load == 0.0 and st.queued == 0.0
    assert st.healthy is True
    assert len(st.runtime_identity) == 64

    bad = dp.parse_gateway_drain_state(
        _status(gateway_drained=False), ring_id="ds41f-ring", node_probes=tuple(_probes())
    )
    assert bad.ok is False and any("gateway_drained" in p for p in bad.problems)
    bad = dp.parse_gateway_drain_state(_status(drained=False), ring_id="ds41f-ring")
    assert bad.ok is False and any("drained=False" in p for p in bad.problems)
    bad = dp.parse_gateway_drain_state(_status(load=1.0), ring_id="ds41f-ring")
    assert bad.ok is False and any("load=1.0" in p for p in bad.problems)
    bad = dp.parse_gateway_drain_state(_status(queued=2.0), ring_id="ds41f-ring")
    assert bad.ok is False and any("queued=2.0" in p for p in bad.problems)
    bad = dp.parse_gateway_drain_state(_status(present=False), ring_id="ds41f-ring")
    assert bad.ok is False and any("not present" in p for p in bad.problems)
    bad = dp.parse_gateway_drain_state({}, ring_id="ds41f-ring")
    assert bad.ok is False and "workers list" in bad.problems[0]
    bad = dp.parse_gateway_drain_state(_status(), ring_id="other")
    assert bad.ok is False and "0 worker(s)" in bad.problems[0]

    # Container replacement between snapshots changes the runtime identity.
    ident_a = dp.parse_gateway_drain_state(
        _status(), ring_id="ds41f-ring", node_probes=tuple(_probes(cid="cid-a"))
    ).runtime_identity
    ident_b = dp.parse_gateway_drain_state(
        _status(), ring_id="ds41f-ring", node_probes=tuple(_probes(cid="cid-b"))
    ).runtime_identity
    assert ident_a != ident_b


def test_request_family_parser_is_exact_strict_and_handles_labels() -> None:
    text = _metrics(
        running='vllm:num_requests_running{engine="0",model="NemoChonk"} 0 1700000000000',
        waiting='vllm:num_requests_waiting{engine="0"} 0.0',
        extra="vllm:num_requests_running_total 99\n",
    )
    running, waiting, problems = dp.parse_request_families(text)
    assert running == (0.0,)
    assert waiting == (0.0,)
    assert problems == ()

    # Similar names must not satisfy a missing exact family.
    _, _, problems = dp.parse_request_families(
        "vllm:num_requests_running_total 0\nvllm:num_requests_waiting_by_reason 0\n"
    )
    assert any("did not expose vllm:num_requests_running" in p for p in problems)
    assert any("did not expose vllm:num_requests_waiting" in p for p in problems)

    for bad_value in ("NaN", "+Inf", "-Inf", "-1", "1"):
        _, _, problems = dp.parse_request_families(
            _metrics(running=f'vllm:num_requests_running{{engine="0"}} {bad_value}')
        )
        assert problems, bad_value

    # Malformed line is never silently accepted.
    _, _, problems = dp.parse_request_families(_metrics() + "\nnot a metric line\n")
    assert any("malformed line" in p for p in problems)

    # Multiple label combinations: every sample must be zero; one nonzero fails.
    _, _, problems = dp.parse_request_families(
        _metrics(
            running='vllm:num_requests_running{engine="0"} 0\nvllm:num_requests_running{engine="1"} 2',
        )
    )
    assert any("engine" in p and "2.0" in p for p in problems), problems


def test_take_drain_snapshot_requires_every_component() -> None:
    kwargs = dict(
        ring_id="ds41f-ring",
        probe_metrics=lambda: _metrics(),
        probe_gateway=lambda: _status(),
        probe_nodes=lambda: _probes(),
        clock_ns=lambda: 123456,
    )
    snap = dp.take_drain_snapshot(**kwargs)
    assert snap.complete and not snap.problems
    assert snap.gateway_drained and snap.socket_probe_ok and snap.external_clients == 0
    assert snap.running == (0.0,) and snap.waiting == (0.0,)
    assert snap.runtime_identity and snap.ring_id == "ds41f-ring"

    bad_cases = {
        "gateway": dict(probe_gateway=lambda: _status(gateway_drained=False)),
        "socket": dict(probe_nodes=lambda: _probes(ok=False)),
        "clients": dict(probe_nodes=lambda: _probes(ext=1)),
        "metrics_positive": dict(probe_metrics=lambda: _metrics(running="vllm:num_requests_running 1")),
        "metrics_missing": dict(probe_metrics=lambda: "vllm:num_requests_running 0\n"),
        "metrics_error": dict(probe_metrics=lambda: (_ for _ in ()).throw(RuntimeError("down"))),
        "gateway_error": dict(probe_gateway=lambda: (_ for _ in ()).throw(RuntimeError("cmd failed"))),
        "nodes_error": dict(probe_nodes=lambda: (_ for _ in ()).throw(RuntimeError("ssh failed"))),
    }
    for name, override in bad_cases.items():
        case = dict(kwargs)
        case.update(override)
        snap = dp.take_drain_snapshot(**case)
        assert snap.complete is False, name
        assert snap.problems, name


def test_verify_two_snapshot_requires_interval_identity_and_completeness() -> None:
    clock = [1000]
    sleeps: list[float] = []

    def sleep_fn(seconds: float) -> None:
        sleeps.append(seconds)
        clock[0] += int(seconds * 1e9)

    calls = {"n": 0}

    def snap_fn() -> dp.DrainSnapshot:
        calls["n"] += 1
        return _snapshot(clock[0])

    res = dp.verify_two_snapshot_drain(snap_fn, clock_ns=lambda: clock[0], sleep_fn=sleep_fn)
    assert res.ok is True
    assert len(res.snapshots) == 2
    assert res.interval_s == pytest.approx(1.5)
    assert sleeps and sum(sleeps) == pytest.approx(1.5)
    assert calls["n"] == 2

    # Runtime identity change (container replacement) fails.
    clock[0] = 1000
    calls["n"] = 0

    def changed() -> dp.DrainSnapshot:
        calls["n"] += 1
        return _snapshot(clock[0], identity="identity-0" if calls["n"] == 1 else "identity-1")

    res = dp.verify_two_snapshot_drain(changed, clock_ns=lambda: clock[0], sleep_fn=sleep_fn)
    assert res.ok is False
    assert any("runtime identity changed" in p for p in res.problems)

    # First snapshot incomplete: no second observation is attempted.
    clock[0] = 1000
    calls["n"] = 0

    def bad_first() -> dp.DrainSnapshot:
        calls["n"] += 1
        return _snapshot(clock[0], complete=False)

    res = dp.verify_two_snapshot_drain(bad_first, clock_ns=lambda: clock[0], sleep_fn=sleep_fn)
    assert res.ok is False and calls["n"] == 1

    # Client arrival between snapshots: second complete snapshot reports running>0.
    clock[0] = 1000
    calls["n"] = 0

    def client_arrives() -> dp.DrainSnapshot:
        calls["n"] += 1
        if calls["n"] == 1:
            return _snapshot(clock[0])
        return _snapshot(clock[0], complete=False, problems=("engine is not drained",))

    res = dp.verify_two_snapshot_drain(client_arrives, clock_ns=lambda: clock[0], sleep_fn=sleep_fn)
    assert res.ok is False
    assert any("second snapshot incomplete" in p for p in res.problems)


def test_gateway_monitor_detects_violation_and_records_samples() -> None:
    states = iter(
        [
            _status(),
            _status(),
            _status(gateway_drained=False),
            _status(),
        ]
    )

    def probe() -> dict:
        try:
            return next(states)
        except StopIteration:
            return _status(gateway_drained=False)

    monitor = dp.GatewayDrainMonitor(probe, ring_id="ds41f-ring", interval_s=0.01)
    monitor.start()
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and not monitor.violations:
        time.sleep(0.01)
    monitor.stop()
    summary = monitor.summary()
    assert summary["ok"] is False
    assert summary["violation_count"] >= 1
    assert summary["samples"] >= 2
    assert summary["violations"][0]["gateway_drained"] is False

    ok_monitor = dp.GatewayDrainMonitor(lambda: _status(), ring_id="ds41f-ring", interval_s=0.01)
    ok_monitor.start()
    time.sleep(0.05)
    ok_monitor.stop()
    assert ok_monitor.summary()["ok"] is True
    assert ok_monitor.summary()["samples"] >= 1


def test_probe_gateway_command_parses_json_and_reports_errors(tmp_path) -> None:
    status = _status()
    cmd = ["python3", "-c", f"import json; print(json.dumps({status!r}))"]
    parsed = dp.probe_gateway_status_command(cmd, ring_id="ds41f-ring")
    assert parsed["_resolved_ring_id"] == "ds41f-ring"

    with pytest.raises(RuntimeError, match="not JSON"):
        dp.probe_gateway_status_command(["python3", "-c", "print('not json')"])
    with pytest.raises(RuntimeError, match="exited 3"):
        dp.probe_gateway_status_command(["python3", "-c", "raise SystemExit(3)"])
    with pytest.raises(RuntimeError, match="no worker matching"):
        dp.probe_gateway_status_command(cmd, ring_id="missing")


def test_bench_socket_identity_probe_parses_all_nodes_and_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    nodes = {
        "nodes": [
            {"name": "Spark6-lan", "rank": 0, "head": True},
            {"name": "Spark4", "rank": 1, "head": False},
            {"name": "Spark5", "rank": 2, "head": False},
        ]
    }
    scripts: list[str] = []

    def fake_remote_shell(_nodes: dict, node: dict, script: str) -> subprocess.CompletedProcess[str]:
        scripts.append(script)
        if node["name"] == "Spark4":
            return subprocess.CompletedProcess(
                ["ssh"], 0, "CONTAINER_ID=cid1\nIMAGE_ID=img1\nSOCKET_RC=0\nEXT_CLIENTS=0\n", ""
            )
        if node["name"] == "Spark6-lan":
            return subprocess.CompletedProcess(
                ["ssh"],
                0,
                "CONTAINER_ID=cid0\nIMAGE_ID=img0\nSOCKET_RC=0\nEXT_CLIENTS=2\n",
                "",
            )
        return subprocess.CompletedProcess(
            ["ssh"],
            0,
            "CONTAINER_ID=cid2\nIMAGE_ID=img2\nSOCKET_RC=127\nEXT_CLIENTS=0\nSOCKET_ERROR=ss-not-found\n",
            "",
        )

    monkeypatch.setattr(bench_mod, "remote_shell", fake_remote_shell)
    probes = bench_mod._probe_nodes_socket_identity(nodes, "spark-nemochonk")
    assert [p.name for p in probes] == ["Spark6-lan", "Spark4", "Spark5"]
    by_name = {p.name: p for p in probes}
    assert by_name["Spark6-lan"].socket_probe_ok is True
    assert by_name["Spark6-lan"].external_clients == 2
    assert by_name["Spark4"].container_id == "cid1" and by_name["Spark4"].image_id == "img1"
    assert by_name["Spark5"].socket_probe_ok is False
    assert "ss-not-found" in by_name["Spark5"].error
    assert all("ss -Htn" in s for s in scripts)
    for s in scripts:
        assert "CONTAINER_ID=" in s
        assert "SOCKET_RC=" in s

    # SSH failure makes that node's socket probe incomplete.
    monkeypatch.setattr(
        bench_mod,
        "remote_shell",
        lambda *a, **k: subprocess.CompletedProcess(["ssh"], 255, "", "connection refused"),
    )
    probes = bench_mod._probe_nodes_socket_identity(nodes, "spark-nemochonk")
    assert all(not p.socket_probe_ok for p in probes)
    assert all("SSH probe failed" in p.error for p in probes)

    # A node reporting an ss rc>0 is a failed inspection, not zero clients.
    monkeypatch.setattr(
        bench_mod,
        "remote_shell",
        lambda *a, **k: subprocess.CompletedProcess(
            ["ssh"],
            0,
            "CONTAINER_ID=cid\nIMAGE_ID=img\nSOCKET_RC=1\nEXT_CLIENTS=0\nSOCKET_ERROR=ss-exit-1\n",
            "",
        ),
    )
    probes = bench_mod._probe_nodes_socket_identity(nodes, "spark-nemochonk")
    assert all(not p.socket_probe_ok for p in probes)
    assert all(p.error == "ss-exit-1" for p in probes)


def test_bench_preflight_refuses_without_gateway_configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    cluster = {
        "container": {"name": "spark-nemochonk", "expected_labels": {}},
    }
    nodes = {"nodes": [{"name": "Spark6-lan", "rank": 0, "head": True}]}
    upstreams = {}
    monkeypatch.setattr(bench_mod, "offline_problems", lambda *a, **k: ([], []))
    monkeypatch.setattr(
        bench_mod,
        "remote_shell",
        lambda *a, **k: subprocess.CompletedProcess(
            ["ssh"],
            0,
            "MAXTEMP_MC=40000\nMEMAVAIL_KB=7340032\nGDM3=masked\nDM_LINK=absent\n"
            "RUNNING=true\nIMG_ID=img\nLABELS={}\nGPU=2177, 120\n"
            "KERNEL_CLOCK=1|rtc0\nCONTAINER_ID=cid\nSOCKET_RC=0\nEXT_CLIENTS=0\n",
            "",
        ),
    )
    monkeypatch.delenv("SPARK_GATEWAY_STATUS_CMD", raising=False)
    monkeypatch.delenv("VLLM_NEMOCHONK_GATEWAY_STATUS_CMD", raising=False)
    problems, _snaps, proof = bench_mod._check_live_preflight(
        cluster, nodes, upstreams, "http://127.0.0.1:8000", model_name="NemoChonkFlash"
    )
    assert proof.ok is False
    assert any("gateway drain proof requires" in p for p in problems)
    assert any("gateway drain proof requires" in p for p in proof.problems)

def test_bench_socket_script_handles_ss_layout_and_loopback_gateway(
    tmp_path: Any,
) -> None:
    """The real shell/awk snippet must parse `ss -Htn` (State Recv-Q Send-Q Local Peer)."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    docker = bindir / "docker"
    docker.write_text(
        "#!/usr/bin/env bash\n"
        'case "$*" in *Image*) echo "sha256:image" ;; *) echo "cid" ;; esac\n',
        encoding="utf-8",
    )
    docker.chmod(0o755)
    ss = bindir / "ss"
    ss.write_text(
        "#!/usr/bin/env bash\n"
        'printf "%s" "${FAKE_SS_OUTPUT:-}"\n'
        'exit "${FAKE_SS_RC:-0}"\n',
        encoding="utf-8",
    )
    ss.chmod(0o755)
    script = bench_mod._socket_identity_script("spark-nemochonk")

    def run(output: str, rc: int = 0) -> dict[str, str]:
        env = dict(os.environ)
        env.update(
            {
                "PATH": f"{bindir}:{env.get('PATH', '')}",
                "FAKE_SS_OUTPUT": output,
                "FAKE_SS_RC": str(rc),
            }
        )
        res = subprocess.run(
            ["bash", "-c", script], env=env, capture_output=True, text=True, check=False
        )
        assert res.returncode == 0, res.stderr
        kv: dict[str, str] = {}
        for line in res.stdout.splitlines():
            if "=" in line:
                k, _, v = line.partition("=")
                kv[k] = v
        return kv

    # StarGate's own gateway/health connections are loopback and must not count.
    kv = run("ESTAB 0 0 127.0.0.1:8000 127.0.0.1:51250\n")
    assert kv["SOCKET_RC"] == "0" and kv["EXT_CLIENTS"] == "0"

    # External IPv4/IPv6 peers and a listener line: only established external
    # peers count.  A local client using the LAN address counts conservatively.
    kv = run(
        "ESTAB 0 0 127.0.0.1:8000 192.168.1.50:5555\n"
        "ESTAB 0 0 192.168.100.215:8000 10.0.0.9:4444\n"
        "ESTAB 0 0 127.0.0.1:8000 [::1]:5555\n"
        "ESTAB 0 0 127.0.0.1:8000 [2001:db8::1]:5555\n"
        "LISTEN 0 4096 0.0.0.0:8000 0.0.0.0:*\n"
    )
    assert kv["EXT_CLIENTS"] == "3", kv

    # ss failure is surfaced, never treated as zero clients.
    kv = run("", rc=1)
    assert kv["SOCKET_RC"] == "1" and kv["EXT_CLIENTS"] == "0"
    assert kv["SOCKET_ERROR"] == "ss-exit-1"
    assert kv["CONTAINER_ID"] == "cid" and kv["IMAGE_ID"] == "sha256:image"
