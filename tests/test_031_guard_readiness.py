# SPDX-License-Identifier: Apache-2.0
"""Offline tests for startup guard/API readiness and transactional cluster start."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from typing import Any

import pytest

from spark_nemochonk_cli import cluster as cluster_mod
from spark_nemochonk_cli import guard_readiness as gr

ROOT = Path(__file__).resolve().parents[1]
GIB = 1024 * 1024


def _status_doc(**overrides: Any) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "schema": 1,
        "container": "spark-nemochonk",
        "phase": "steady",
        "mode": "steady",
        "threshold_kib": 2 * GIB,
        "warn_kib": 3 * GIB,
        "interval": "2",
        "guard_pid": 4242,
        "container_pid": 5151,
        "container_starttime": 987654,
        "image_id": "sha256:image",
        "last_sample_avail_kib": 5 * GIB,
        "sampled_at_epoch": 1_700_000_000,
        "verified_running": True,
    }
    doc.update(overrides)
    return doc


def _verify(doc: dict[str, Any], **overrides: Any) -> list[str]:
    kwargs: dict[str, Any] = {
        "cname": "spark-nemochonk",
        "phase": "steady",
        "expected_threshold_kib": 2 * GIB,
        "expected_warn_kib": 3 * GIB,
        "expected_interval": "2",
        "guard_main_pid": 4242,
        "container_id": "cid",
        "container_image": "sha256:image",
        "container_pid": 5151,
        "now_epoch": 1_700_000_005.0,
    }
    kwargs.update(overrides)
    problems, _ = gr.verify_guard_status(doc, **kwargs)
    return problems


def test_parse_and_verify_guard_status_contract() -> None:
    doc = _status_doc()
    assert gr.parse_guard_status(json.dumps(doc)) == (doc, [])
    _, problems = gr.parse_guard_status("{not json")
    assert problems and "not valid JSON" in problems[0]
    _, problems = gr.parse_guard_status("[]")
    assert problems == ["guard status JSON is not an object"]
    _, problems = gr.parse_guard_status("{}")
    assert any("missing key 'schema'" in p for p in problems)
    assert _verify(doc) == []

    cases = [
        ({"schema": 2}, "schema"),
        ({"container": "other"}, "container"),
        ({"phase": "startup"}, "phase"),
        ({"mode": "startup"}, "mode"),
        ({"threshold_kib": 1 * GIB}, "threshold_kib"),
        ({"warn_kib": 4 * GIB}, "warn_kib"),
        ({"interval": "1"}, "interval"),
        ({"guard_pid": 1}, "guard_pid"),
        ({"container_pid": 1}, "container_pid"),
        ({"image_id": "sha256:other"}, "image_id"),
        ({"verified_running": False}, "verified_running"),
        ({"last_sample_avail_kib": 0}, "last_sample_avail_kib"),
        ({"last_sample_avail_kib": float("nan")}, "not finite"),
        ({"sampled_at_epoch": 1_700_000_000 - 120}, "not fresh"),
    ]
    for overrides, needle in cases:
        problems = _verify(_status_doc(**overrides))
        assert any(needle in p for p in problems), (overrides, problems)


def test_verify_guard_status_pid_and_age_edges() -> None:
    problems = _verify(_status_doc(), guard_main_pid=None)
    assert any("MainPID is invalid" in p for p in problems)
    problems = _verify(_status_doc(), container_pid=None)
    assert any("container_pid=5151" in p for p in problems)
    problems = _verify(_status_doc(container_pid=0), container_pid=None)
    assert not problems
    problems = _verify(_status_doc(), now_epoch=1_700_000_000 - 4.0)
    assert not problems  # small clock skew is tolerated
    problems = _verify(_status_doc(sampled_at_epoch="bad"), now_epoch=1_700_000_000.0)
    assert any("sampled_at_epoch" in p for p in problems)


def _probe_output(doc: dict[str, Any], **overrides: str) -> str:
    kv = {
        "CONTAINER_NAME": "spark-nemochonk",
        "CONTAINER_RUNNING": "true",
        "CONTAINER_ID": "cid",
        "CONTAINER_IMAGE": "sha256:image",
        "CONTAINER_PID": "5151",
        "GUARD_UNIT": "active",
        "GUARD_MAINPID": "4242",
        "GUARD_CMDLINE": "bash /repo/scripts/memguard.sh ",
        "STATUS_FILE_EXISTS": "1",
    }
    kv.update(overrides)
    lines = [f"{k}={v}" for k, v in kv.items()]
    lines += ["STATUS_BEGIN", json.dumps(doc), "STATUS_END"]
    return "\n".join(lines) + "\n"


def test_verify_guard_readiness_rank_against_probe() -> None:
    doc = _status_doc()
    node = {"name": "n0", "rank": 0, "management_ip": "127.0.0.1"}
    seen: list[str] = []

    class _Res:
        returncode = 0

        def __init__(self, stdout: str) -> None:
            self.stdout = stdout
            self.stderr = ""

    def fake_remote(_nodes: dict, _node: dict, script: str) -> _Res:
        seen.append(script)
        return _Res(_probe_output(doc))

    import spark_nemochonk_cli.guard_readiness as gr_mod

    orig = gr_mod.remote_shell
    gr_mod.remote_shell = fake_remote
    try:
        snap = gr.verify_guard_readiness_rank(
            {"nodes": [node]},
            node,
            cname="spark-nemochonk",
            phase="steady",
            expected_threshold_kib=2 * GIB,
            expected_warn_kib=3 * GIB,
            expected_interval="2",
            status_file="/var/tmp/spark-guard/spark-nemochonk-steady.json",
            now_epoch=1_700_000_005.0,
        )
        assert snap.ok and snap.problems == ()
        assert snap.guard_main_pid == 4242 and snap.container_pid == 5151
        assert "memguard.sh" in snap.guard_cmdline

        def check(overrides: dict[str, str], needle: str, **kwargs: Any) -> None:
            gr_mod.remote_shell = lambda *_: _Res(_probe_output(doc, **overrides))
            bad = gr.verify_guard_readiness_rank(
                {"nodes": [node]},
                node,
                cname="spark-nemochonk",
                phase="steady",
                expected_threshold_kib=kwargs.get("threshold", 2 * GIB),
                expected_warn_kib=3 * GIB,
                expected_interval="2",
                status_file="/var/tmp/spark-guard/spark-nemochonk-steady.json",
                now_epoch=1_700_000_005.0,
            )
            assert not bad.ok and any(needle in p for p in bad.problems), bad.problems

        check({"GUARD_UNIT": "inactive"}, "not active")
        check({"GUARD_MAINPID": "999", "GUARD_CMDLINE": "python other.py"}, "memguard.sh")
        check({"CONTAINER_RUNNING": "false"}, "not running")
        check({"STATUS_FILE_EXISTS": "0"}, "missing")

        # Probe rc != 0 reports a failed SSH guard probe.
        gr_mod.remote_shell = lambda *_: SimpleNamespace(returncode=255, stdout="", stderr="ssh down")
        failed = gr.verify_guard_readiness_rank(
            {"nodes": [node]},
            node,
            cname="spark-nemochonk",
            phase="steady",
            expected_threshold_kib=2 * GIB,
            expected_warn_kib=3 * GIB,
            expected_interval="2",
            status_file="/x.json",
            now_epoch=1_700_000_005.0,
        )
        assert not failed.ok and any("SSH guard probe failed" in p for p in failed.problems)
    finally:
        gr_mod.remote_shell = orig


class _ApiHandler(BaseHTTPRequestHandler):
    mode: str = "ok"
    seen_models: list[str] = []

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send(self, code: int, body: str) -> None:
        data = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/health":
            if self.mode == "health500":
                self._send(500, "down")
            else:
                self._send(200, "OK")
        elif self.path == "/v1/models":
            if self.mode == "wrongmodel":
                self._send(200, json.dumps({"data": [{"id": "OtherModel"}]}))
            else:
                self._send(200, json.dumps({"data": [{"id": "NemoChonkFlash"}]}))
        else:
            self._send(404, "not found")

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length) or b"{}")
        _ApiHandler.seen_models.append(str(body.get("model")))
        if self.mode == "completion500":
            self._send(500, json.dumps({"error": "nope"}))
            return
        content = "OK" if self.mode == "ok" else None
        reasoning = "thinking" if self.mode in {"reasoning_only", "reasoning_only_ok"} else None
        usage = {"completion_tokens": 1 if self.mode != "zero_tokens" else 0}
        message: dict[str, Any] = {"role": "assistant", "content": content}
        if reasoning:
            message["reasoning_content"] = reasoning
        model = "OtherModel" if self.mode == "wrongresponse" else "NemoChonkFlash"
        self._send(
            200,
            json.dumps(
                {
                    "model": model,
                    "choices": [{"message": message, "finish_reason": "stop"}],
                    "usage": usage,
                }
            ),
        )


@pytest.fixture()
def api_server():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _ApiHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()
    thread.join(timeout=5)


def test_api_readiness_requires_health_model_and_positive_completion(api_server: str) -> None:
    _ApiHandler.mode = "ok"
    res = gr.verify_api_readiness(api_server, "NemoChonkFlash", timeout_s=5.0)
    assert res.ok, res.problems
    assert res.health_http == 200 and res.models_http == 200 and res.completion_http == 200
    assert res.completion_tokens == 1
    assert res.visible_content_nonempty and not res.reasoning_only
    assert res.model_ids == ("NemoChonkFlash",)

    _ApiHandler.mode = "reasoning_only"
    res = gr.verify_api_readiness(api_server, "NemoChonkFlash", timeout_s=5.0)
    assert res.ok and res.reasoning_only and not res.visible_content_nonempty

    _ApiHandler.mode = "completion500"
    res = gr.verify_api_readiness(api_server, "NemoChonkFlash", timeout_s=5.0)
    assert not res.ok and any("tiny completion returned HTTP 500" in p for p in res.problems)

    _ApiHandler.mode = "zero_tokens"
    res = gr.verify_api_readiness(api_server, "NemoChonkFlash", timeout_s=5.0)
    assert not res.ok and any("completion_tokens" in p for p in res.problems)

    _ApiHandler.mode = "wrongmodel"
    res = gr.verify_api_readiness(api_server, "NemoChonkFlash", timeout_s=5.0)
    assert not res.ok and any("does not advertise" in p for p in res.problems)

    _ApiHandler.mode = "wrongresponse"
    res = gr.verify_api_readiness(api_server, "NemoChonkFlash", timeout_s=5.0)
    assert not res.ok and any("response model" in p for p in res.problems)

    _ApiHandler.mode = "health500"
    res = gr.verify_api_readiness(api_server, "NemoChonkFlash", timeout_s=5.0)
    assert not res.ok and any("/health returned HTTP 500" in p for p in res.problems)


def test_memguard_shell_writes_status_json(tmp_path: Path) -> None:
    """Run the real shell guard against a fake docker/PID fixture."""
    proc = tmp_path / "proc" / "5151"
    proc.mkdir(parents=True)
    # field 22 (index 19 after comm) is starttime.
    fields = ["S"] + ["1"] * 18 + ["987654"]
    (proc / "stat").write_text("5151 (python3) " + " ".join(fields) + "\n", encoding="utf-8")
    meminfo = tmp_path / "meminfo"
    meminfo.write_text(
        f"MemTotal: {120 * GIB} kB\nMemAvailable: {5 * GIB} kB\n", encoding="utf-8"
    )
    bindir = tmp_path / "bin"
    bindir.mkdir()
    docker = bindir / "docker"
    docker.write_text(
        "#!/usr/bin/env bash\n"
        'if [[ "$*" == *"State.Running"* ]]; then echo "true 5151"; exit 0; fi\n'
        'if [[ "$*" == *"State.Pid"* ]]; then echo "5151"; exit 0; fi\n'
        'if [[ "$*" == *"Image"* ]]; then echo "sha256:image"; exit 0; fi\n'
        'echo "true"; exit 0\n',
        encoding="utf-8",
    )
    docker.chmod(0o755)
    status = tmp_path / "guard" / "steady.json"
    env = dict(os.environ)
    env.update(
        {
            "PATH": f"{bindir}:{env.get('PATH', '')}",
            "CONTAINER_NAME": "spark-test",
            "THRESHOLD_GIB": "2",
            "INTERVAL": "0.1",
            "WAIT_FOR_CONTAINER_SECONDS": "0",
            "MEMGUARD_WARN_GIB": "3",
            "MEMGUARD_PHASE": "steady",
            "MEMGUARD_PROC_DIR": str(tmp_path / "proc"),
            "MEMGUARD_MEMINFO_FILE": str(meminfo),
            "MEMGUARD_EVIDENCE_DIR": str(tmp_path / "evidence"),
            "MEMGUARD_STATUS_FILE": str(status),
            "READY_FILE": str(tmp_path / "ready"),
        }
    )
    proc_handle = subprocess.Popen(
        ["bash", str(ROOT / "scripts" / "memguard.sh")],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        for _ in range(100):
            if status.exists() and (tmp_path / "ready").exists():
                break
            time.sleep(0.05)
        else:
            out, err = proc_handle.communicate(timeout=2)
            pytest.fail(f"memguard did not write status/ready: rc={proc_handle.returncode} {out} {err}")
    finally:
        proc_handle.terminate()
        try:
            proc_handle.communicate(timeout=3)
        except subprocess.TimeoutExpired:
            proc_handle.kill()
            proc_handle.communicate(timeout=3)
    doc = json.loads(status.read_text(encoding="utf-8"))
    assert doc["container"] == "spark-test"
    assert doc["phase"] == "steady" and doc["mode"] == "steady"
    assert doc["threshold_kib"] == 2 * GIB
    assert doc["warn_kib"] == 3 * GIB
    assert doc["guard_pid"] == proc_handle.pid
    assert doc["container_pid"] == 5151
    assert doc["verified_running"] is True
    assert doc["image_id"] == "sha256:image"
    assert doc["last_sample_avail_kib"] == 5 * GIB
    assert abs(doc["sampled_at_epoch"] - time.time()) < 10


def _fixture():
    nodes = {
        "nodes": [
            {"name": "n0", "rank": 0, "head": True, "management_ip": "10.0.0.1", "control_ip": "10.0.0.1"},
            {"name": "n1", "rank": 1, "head": False, "management_ip": "10.0.0.2"},
            {"name": "n2", "rank": 2, "head": False, "management_ip": "10.0.0.3"},
        ]
    }
    cluster = {
        "shape": "tp3-triangle",
        "host": {
            "memguard_gib": 2,
            "memguard_warn_gib": 3,
            "memguard_interval_seconds": 2,
            "startup_memguard_gib": 4,
            "startup_memguard_interval_seconds": 0.25,
            "startup_memguard_wait_seconds": 10,
        },
        "container": {"name": "spark-nemochonk"},
        "deployment": {"ready_timeout_seconds": 10},
    }
    return cluster, nodes, {}


def _patch_common(monkeypatch: pytest.MonkeyPatch, clock: Any | None = None) -> dict[str, Any]:
    cluster, nodes, upstreams = _fixture()
    state: dict[str, Any] = {"scripts": [], "unwound": None, "api_calls": 0}
    monkeypatch.setattr(cluster_mod, "configuration", lambda _args: (cluster, nodes, upstreams))
    monkeypatch.setattr(cluster_mod, "offline_problems", lambda *_: ([], []))
    monkeypatch.setattr(cluster_mod, "repository_path", lambda _c: str(ROOT))
    monkeypatch.setattr(cluster_mod, "host_path", lambda _c, p: p.replace("{checkout}", str(ROOT)))
    monkeypatch.setattr(
        cluster_mod,
        "rendered_docker_command",
        lambda _c, node: ["docker", "run", "--name", "spark-nemochonk", node["name"]],
    )
    monkeypatch.setattr(cluster_mod, "served_model_names", lambda _c: ["NemoChonkFlash"])
    if clock is not None:
        monkeypatch.setattr(cluster_mod.time, "monotonic", clock.monotonic)
        monkeypatch.setattr(cluster_mod.time, "sleep", clock.sleep)

    orig_unwind = cluster_mod._unwind_started_attempt

    def fake_unwind(nodes_, started_nodes, *, cname, repo_dir):
        state["unwound"] = [n["name"] for n in started_nodes]
        return []

    monkeypatch.setattr(cluster_mod, "_unwind_started_attempt", fake_unwind)
    return state


class _Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def monotonic(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.t += seconds


class _Remote:
    def __init__(self, script: str) -> None:
        self.script = script
        self.returncode = 0
        self.stdout = "running:0\n"
        self.stderr = ""


def _install_remote(
    monkeypatch: pytest.MonkeyPatch,
    state: dict[str, Any],
    *,
    fail_start_node: str | None = None,
) -> None:
    def fake_remote(_nodes, node, script):
        state["scripts"].append((node["name"], script))
        if "docker run" in script and fail_start_node == node["name"]:
            res = _Remote(script)
            res.returncode = 1
            res.stderr = "docker run failed intentionally"
            return res
        return _Remote(script)

    monkeypatch.setattr(cluster_mod, "remote_shell", fake_remote)


def _args() -> argparse.Namespace:
    return argparse.Namespace(
        cluster_config=None,
        shape="tp3-triangle",
        nodes_config=None,
        apply=True,
        replace=False,
        verbose=False,
    )


def _snapshot(name: str, ok: bool = True, problems: tuple[str, ...] = ()) -> Any:
    return SimpleNamespace(
        name=name,
        ok=ok,
        problems=problems,
        to_dict=lambda: {"name": name, "ok": ok, "problems": list(problems)},
    )


def test_cluster_start_success_arms_startup_and_steady_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _patch_common(monkeypatch)
    _install_remote(monkeypatch, state)
    api_calls: list[tuple] = []

    def fake_api(base_url, model, **kwargs):
        api_calls.append((base_url, model, kwargs))
        return SimpleNamespace(ok=True, problems=())

    def fake_guard(nodes_, node, **kwargs):
        assert kwargs["phase"] == "steady"
        assert kwargs["expected_threshold_kib"] == 2 * GIB
        assert kwargs["expected_warn_kib"] == 3 * GIB
        assert kwargs["expected_interval"] == "2"
        assert kwargs["status_file"].endswith("/spark-nemochonk-steady.json")
        return _snapshot(node["name"], True)

    monkeypatch.setattr(cluster_mod, "verify_api_readiness", fake_api)
    monkeypatch.setattr(cluster_mod, "verify_guard_readiness_rank", fake_guard)
    with contextlib.redirect_stdout(io.StringIO()):
        assert cluster_mod.command_cluster_start(_args()) == 0
    node_order = [n for n, _ in state["scripts"] if "docker run" in _]
    assert node_order == ["n2", "n1", "n0"]
    for name, script in state["scripts"]:
        if "docker run" in script:
            assert "cleanup_rank" in script and "trap cleanup_rank EXIT" in script
            # Spark nodes run this in a login bash whose ~/.bash_logout invokes
            # `clear_console -q` (exit 1).  Calling `exit "$rc"` from an EXIT
            # trap under `set -e` makes bash 5.2 emit `pop_var_context` and
            # leaves the started container/guard behind; let the trap return
            # and preserve the pre-trap status instead.
            assert 'exit "$rc"' not in script
            assert "pop_var_context" in script
            assert "MEMGUARD_STATUS_FILE=/var/tmp/spark-guard/spark-nemochonk-startup.json" in script
            assert "startup 4 0.25 10 running" in script
        elif "steady 2 2 0 running 3" in script:
            assert "MEMGUARD_STATUS_FILE=/var/tmp/spark-guard/spark-nemochonk-steady.json" in script
    steady = [n for n, s in state["scripts"] if "steady 2 2 0 running 3" in s]
    assert steady == ["n0", "n1", "n2"]
    assert state["unwound"] is None
    # One readiness call before steady guard, one after all guards verified.
    assert len(api_calls) == 2
    assert all(call[1] == "NemoChonkFlash" for call in api_calls)


def test_cluster_start_unwinds_only_started_nodes_on_partial_launch_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _patch_common(monkeypatch)
    _install_remote(monkeypatch, state, fail_start_node="n1")
    monkeypatch.setattr(
        cluster_mod,
        "verify_api_readiness",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("API must not be probed")),
    )
    with contextlib.redirect_stdout(io.StringIO()):
        with pytest.raises(SystemExit) as excinfo:
            cluster_mod.command_cluster_start(_args())
    assert "failed to start rank 1" in str(excinfo.value)
    assert state["unwound"] == ["n2"]


def test_cluster_start_fails_cleanly_on_unhealthy_api(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = _Clock()
    state = _patch_common(monkeypatch, clock)
    _install_remote(monkeypatch, state)
    monkeypatch.setattr(
        cluster_mod,
        "verify_api_readiness",
        lambda *a, **k: SimpleNamespace(ok=False, problems=("tiny completion produced no content",)),
    )
    monkeypatch.setattr(
        cluster_mod,
        "verify_guard_readiness_rank",
        lambda *a, **k: pytest.fail("guard verification must not run when API is unhealthy"),
    )
    with contextlib.redirect_stdout(io.StringIO()):
        with pytest.raises(SystemExit) as excinfo:
            cluster_mod.command_cluster_start(_args())
    assert "timed out waiting for verified API readiness" in str(excinfo.value)
    assert "tiny completion produced no content" in str(excinfo.value)
    assert state["unwound"] == ["n2", "n1", "n0"]


def test_cluster_start_unwinds_when_guard_verification_never_passes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = _Clock()
    state = _patch_common(monkeypatch, clock)
    _install_remote(monkeypatch, state)
    monkeypatch.setattr(
        cluster_mod,
        "verify_api_readiness",
        lambda *a, **k: SimpleNamespace(ok=True, problems=()),
    )
    monkeypatch.setattr(
        cluster_mod,
        "verify_guard_readiness_rank",
        lambda nodes_, node, **kwargs: _snapshot(
            node["name"], False, ("guard status file is missing",)
        ),
    )
    with contextlib.redirect_stdout(io.StringIO()):
        with pytest.raises(SystemExit) as excinfo:
            cluster_mod.command_cluster_start(_args())
    assert "startup readiness verification failed" in str(excinfo.value)
    assert "guard status file is missing" in str(excinfo.value)
    assert state["unwound"] == ["n2", "n1", "n0"]


def test_cluster_start_unwinds_if_steady_guard_arm_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _patch_common(monkeypatch, _Clock())
    _install_remote(monkeypatch, state)

    def fake_remote(_nodes, node, script):
        state["scripts"].append((node["name"], script))
        res = _Remote(script)
        if "steady 2 2 0 running 3" in script and node["name"] == "n1":
            res.returncode = 1
            res.stderr = "systemd-run unavailable"
        return res

    monkeypatch.setattr(cluster_mod, "remote_shell", fake_remote)
    monkeypatch.setattr(
        cluster_mod,
        "verify_api_readiness",
        lambda *a, **k: SimpleNamespace(ok=True, problems=()),
    )
    monkeypatch.setattr(
        cluster_mod,
        "verify_guard_readiness_rank",
        lambda *a, **k: pytest.fail("guard verification must not run when arming fails"),
    )
    with contextlib.redirect_stdout(io.StringIO()):
        with pytest.raises(SystemExit) as excinfo:
            cluster_mod.command_cluster_start(_args())
    assert "steady memguard arm failed" in str(excinfo.value)
    assert "systemd-run unavailable" in str(excinfo.value)
    assert state["unwound"] == ["n2", "n1", "n0"]


def test_unwind_started_attempt_stops_guard_logs_and_removes_only_started(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[tuple[str, str]] = []

    def fake_remote(_nodes, node, script):
        seen.append((node["name"], script))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(cluster_mod, "remote_shell", fake_remote)
    nodes = _fixture()[1]
    failures = cluster_mod._unwind_started_attempt(
        nodes,
        [nodes["nodes"][2], nodes["nodes"][1]],
        cname="spark-nemochonk",
        repo_dir=str(ROOT),
    )
    assert failures == []
    assert [n for n, _ in seen] == ["n2", "n1"]  # head was never started
    for name, script in seen:
        assert "systemctl stop spark-nemochonk-memguard.service" in script
        assert "pkill -f \"[m]emguard[.]sh\"" in script
        assert "docker logs --timestamps spark-nemochonk" in script
        assert "startup-failure.log" in script
        assert "docker rm -f spark-nemochonk" in script
        assert "workers.sh" not in script and "resume" not in script
