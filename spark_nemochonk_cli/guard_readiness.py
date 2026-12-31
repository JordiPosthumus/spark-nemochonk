# SPDX-License-Identifier: Apache-2.0
"""Guard and API readiness contract for `bin/spark cluster start`.

The readiness contract is deliberately independent of the benchmark preflight:
it proves that every rank has an active memory guard attached to the expected
container/image with the configured thresholds and a fresh first protected
sample, and that the inference API is healthy, serves the expected model, and
completes a tiny request with positive completion token usage (reasoning-only
completions are accepted when visible content is empty).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
import shlex
import time
import urllib.error
import urllib.request
from typing import Any

from .config import remote_shell


@dataclass(frozen=True)
class GuardReadinessSnapshot:
    name: str
    ok: bool
    problems: tuple[str, ...]
    unit_active: str
    guard_main_pid: int | None
    guard_cmdline: str
    container_id: str
    container_image: str
    container_running: str
    container_pid: int | None
    status: dict[str, Any]
    raw_stdout: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_guard_status(text: str) -> tuple[dict[str, Any], list[str]]:
    problems: list[str] = []
    try:
        doc = json.loads(text)
    except json.JSONDecodeError as exc:
        return {}, [f"guard status file is not valid JSON: {exc}"]
    if not isinstance(doc, dict):
        return {}, ["guard status JSON is not an object"]
    for key in (
        "schema",
        "container",
        "phase",
        "mode",
        "threshold_kib",
        "warn_kib",
        "interval",
        "guard_pid",
        "container_pid",
        "image_id",
        "last_sample_avail_kib",
        "sampled_at_epoch",
    ):
        if key not in doc:
            problems.append(f"guard status missing key {key!r}")
    return doc, problems


def verify_guard_status(
    doc: dict[str, Any],
    *,
    cname: str,
    phase: str,
    expected_threshold_kib: int,
    expected_warn_kib: int,
    expected_interval: str,
    guard_main_pid: int | None,
    container_id: str,
    container_image: str,
    container_pid: int | None,
    now_epoch: float,
    max_age_s: float = 60.0,
) -> tuple[list[str], dict[str, Any]]:
    """Validate the guard's own status record against the expected contract."""
    problems: list[str] = []
    evidence: dict[str, Any] = {}
    if not doc:
        return ["guard status record is empty"], evidence
    if doc.get("schema") != 1:
        problems.append(f"guard status schema={doc.get('schema')!r} (expected 1)")
    if doc.get("container") != cname:
        problems.append(
            f"guard container={doc.get('container')!r} does not match expected {cname!r}"
        )
    if doc.get("phase") != phase:
        problems.append(f"guard phase={doc.get('phase')!r} does not match expected {phase!r}")
    if doc.get("mode") != phase:
        problems.append(f"guard mode={doc.get('mode')!r} does not match expected {phase!r}")
    try:
        if int(doc.get("threshold_kib")) != int(expected_threshold_kib):
            problems.append(
                f"guard threshold_kib={doc.get('threshold_kib')!r} != expected {expected_threshold_kib}"
            )
    except (TypeError, ValueError):
        problems.append(f"guard threshold_kib={doc.get('threshold_kib')!r} is not an integer")
    try:
        if int(doc.get("warn_kib")) != int(expected_warn_kib):
            problems.append(
                f"guard warn_kib={doc.get('warn_kib')!r} != expected {expected_warn_kib}"
            )
    except (TypeError, ValueError):
        problems.append(f"guard warn_kib={doc.get('warn_kib')!r} is not an integer")
    if str(doc.get("interval")) != str(expected_interval):
        problems.append(
            f"guard interval={doc.get('interval')!r} != expected {expected_interval!r}"
        )
    try:
        status_guard_pid = int(doc.get("guard_pid"))
    except (TypeError, ValueError):
        status_guard_pid = -1
        problems.append(f"guard status guard_pid={doc.get('guard_pid')!r} is invalid")
    if guard_main_pid is None or guard_main_pid <= 0:
        problems.append(f"active guard unit MainPID is invalid: {guard_main_pid!r}")
    elif status_guard_pid != guard_main_pid:
        problems.append(
            f"guard status guard_pid={status_guard_pid} does not match active unit MainPID={guard_main_pid}"
        )
    if guard_main_pid is not None and guard_main_pid > 0:
        proc_cmdline = f"/proc/{guard_main_pid}/cmdline"
        evidence["guard_proc_cmdline_hint"] = proc_cmdline
    try:
        status_container_pid = int(doc.get("container_pid") or 0)
    except (TypeError, ValueError):
        status_container_pid = -1
        problems.append(f"guard container_pid={doc.get('container_pid')!r} is not an integer")
    if status_container_pid != int(container_pid or 0):
        problems.append(
            f"guard container_pid={doc.get('container_pid')!r} does not match docker container pid={container_pid!r}"
        )
    if not container_id:
        problems.append("docker container id is empty")
    if not container_image:
        problems.append("docker container image is empty")
    if doc.get("image_id") != container_image:
        problems.append(
            f"guard image_id={doc.get('image_id')!r} does not match running container image={container_image!r}"
        )
    if doc.get("verified_running") is not True and doc.get("verified_running") != "true":
        problems.append(
            f"guard first protected sample reported verified_running={doc.get('verified_running')!r}"
        )
    avail = doc.get("last_sample_avail_kib")
    if not isinstance(avail, (int, float)) or isinstance(avail, bool) or not math.isfinite(float(avail)):
        problems.append(f"guard last_sample_avail_kib={avail!r} is not finite")
    elif float(avail) <= 0:
        problems.append(f"guard last_sample_avail_kib={avail!r} is not positive")
    try:
        sampled_at = float(doc.get("sampled_at_epoch"))
    except (TypeError, ValueError):
        sampled_at = float("nan")
        problems.append(f"guard sampled_at_epoch={doc.get('sampled_at_epoch')!r} is invalid")
    age_s = now_epoch - sampled_at if math.isfinite(sampled_at) else float("inf")
    evidence["status_age_s"] = round(age_s, 3) if math.isfinite(age_s) else None
    if not math.isfinite(age_s) or age_s < -5.0 or age_s > max_age_s:
        problems.append(
            f"guard observation is not fresh (sampled_at_epoch={doc.get('sampled_at_epoch')!r}, age={age_s:.1f}s)"
        )
    return problems, evidence


def _guard_probe_script(cname: str, unit: str, status_file: str) -> str:
    unit_q = shlex.quote(unit)
    cname_q = shlex.quote(cname)
    status_q = shlex.quote(status_file)
    return f"""
set -u
echo "CONTAINER_NAME={cname}"
echo "CONTAINER_RUNNING=$(docker inspect -f '{{{{.State.Running}}}}' {cname_q} 2>/dev/null || true)"
echo "CONTAINER_ID=$(docker inspect -f '{{{{.Id}}}}' {cname_q} 2>/dev/null || true)"
echo "CONTAINER_IMAGE=$(docker inspect -f '{{{{.Image}}}}' {cname_q} 2>/dev/null || true)"
echo "CONTAINER_PID=$(docker inspect -f '{{{{.State.Pid}}}}' {cname_q} 2>/dev/null || true)"
echo "GUARD_UNIT=$(systemctl is-active {unit_q} 2>/dev/null || true)"
mpid=$(systemctl show -p MainPID --value {unit_q} 2>/dev/null || true)
echo "GUARD_MAINPID=${{mpid:-0}}"
if [ -r "/proc/${{mpid:-0}}/cmdline" ]; then
  echo "GUARD_CMDLINE=$(tr '\\0' ' ' < \"/proc/${{mpid:-0}}/cmdline\" 2>/dev/null || true)"
else
  echo "GUARD_CMDLINE="
fi
echo "STATUS_BEGIN"
cat {status_q} 2>/dev/null || true
echo ""
echo "STATUS_END"
echo "STATUS_FILE_EXISTS=$([ -f {status_q} ] && echo 1 || echo 0)"
"""


def verify_guard_readiness_rank(
    nodes: dict,
    node: dict,
    *,
    cname: str,
    phase: str,
    expected_threshold_kib: int,
    expected_warn_kib: int,
    expected_interval: str,
    status_file: str,
    now_epoch: float | None = None,
    max_age_s: float = 60.0,
) -> GuardReadinessSnapshot:
    unit = f"{cname}-memguard.service"
    res = remote_shell(nodes, node, _guard_probe_script(cname, unit, status_file))
    if res.returncode != 0:
        return GuardReadinessSnapshot(
            name=node["name"],
            ok=False,
            problems=(f"SSH guard probe failed (rc={res.returncode})",),
            unit_active="",
            guard_main_pid=None,
            guard_cmdline="",
            container_id="",
            container_image="",
            container_running="",
            container_pid=None,
            status={},
            raw_stdout=res.stdout,
        )
    kv: dict[str, str] = {}
    status_text_lines: list[str] = []
    in_status = False
    for line in res.stdout.splitlines():
        if line == "STATUS_BEGIN":
            in_status = True
            continue
        if line == "STATUS_END":
            in_status = False
            continue
        if in_status:
            status_text_lines.append(line)
        elif "=" in line:
            k, _, v = line.partition("=")
            kv[k.strip()] = v.strip()
    now = time.time() if now_epoch is None else now_epoch
    doc, problems = parse_guard_status("\n".join(status_text_lines))
    problems = list(problems)
    unit_active = kv.get("GUARD_UNIT", "")
    if unit_active != "active":
        problems.append(f"guard unit {unit} is not active (state={unit_active!r})")
    try:
        guard_main_pid = int(kv.get("GUARD_MAINPID", "0"))
    except ValueError:
        guard_main_pid = None
        problems.append(f"invalid guard MainPID {kv.get('GUARD_MAINPID')!r}")
    cmdline = kv.get("GUARD_CMDLINE", "")
    if "memguard.sh" not in cmdline:
        problems.append(
            f"active guard MainPID does not appear to run memguard.sh (cmdline={cmdline[:160]!r})"
        )
    container_running = kv.get("CONTAINER_RUNNING", "")
    if container_running != "true":
        problems.append(f"container {cname!r} is not running (state={container_running!r})")
    container_id = kv.get("CONTAINER_ID", "")
    container_image = kv.get("CONTAINER_IMAGE", "")
    try:
        container_pid = int(kv.get("CONTAINER_PID", "0") or 0)
    except ValueError:
        container_pid = None
        problems.append(f"invalid container pid {kv.get('CONTAINER_PID')!r}")
    if kv.get("STATUS_FILE_EXISTS") != "1":
        problems.append(f"guard status file {status_file} is missing")
    sub_problems, evidence = verify_guard_status(
        doc,
        cname=cname,
        phase=phase,
        expected_threshold_kib=expected_threshold_kib,
        expected_warn_kib=expected_warn_kib,
        expected_interval=expected_interval,
        guard_main_pid=guard_main_pid,
        container_id=container_id,
        container_image=container_image,
        container_pid=container_pid,
        now_epoch=now,
        max_age_s=max_age_s,
    )
    problems.extend(sub_problems)
    status = dict(doc)
    status.update(evidence)
    return GuardReadinessSnapshot(
        name=node["name"],
        ok=not problems,
        problems=tuple(problems),
        unit_active=unit_active,
        guard_main_pid=guard_main_pid,
        guard_cmdline=cmdline,
        container_id=container_id,
        container_image=container_image,
        container_running=container_running,
        container_pid=container_pid,
        status=status,
        raw_stdout=res.stdout,
    )


@dataclass(frozen=True)
class ApiReadiness:
    ok: bool
    problems: tuple[str, ...]
    health_http: int | None
    models_http: int | None
    completion_http: int | None
    model_ids: tuple[str, ...]
    completion_tokens: int | None
    reasoning_tokens: int | None
    visible_content_nonempty: bool
    reasoning_only: bool
    response_model: str
    latency_s: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def verify_api_readiness(
    base_url: str,
    model_name: str,
    *,
    accepted_models: tuple[str, ...] | list[str] | None = None,
    timeout_s: float = 30.0,
    prompt: str = "Reply with the single word OK.",
    max_tokens: int = 16,
) -> ApiReadiness:
    """Check /health, /v1/models identity, and one tiny positive-token completion."""
    base = base_url.rstrip("/")
    problems: list[str] = []
    health_http = None
    models_http = None
    completion_http = None
    model_ids: tuple[str, ...] = ()
    completion_tokens = None
    reasoning_tokens = None
    visible_nonempty = False
    reasoning_only = False
    response_model = ""
    latency_s = None

    try:
        with urllib.request.urlopen(base + "/health", timeout=min(10.0, timeout_s)) as resp:
            health_http = int(resp.status)
            body = resp.read().decode("utf-8", "replace").strip()
        if health_http != 200:
            problems.append(f"/health returned HTTP {health_http}")
        elif body and body.upper() not in ("OK",):
            # Accept an empty or OK body; surface unexpected bodies without
            # treating a JSON status object as fatal if it is HTTP 200.
            if not body.startswith("{"):
                problems.append(f"/health returned unexpected body {body[:80]!r}")
    except urllib.error.HTTPError as exc:
        health_http = int(exc.code)
        problems.append(f"/health returned HTTP {exc.code}")
    except Exception as exc:  # noqa: BLE001
        problems.append(f"/health failed: {exc}")

    try:
        with urllib.request.urlopen(base + "/v1/models", timeout=min(10.0, timeout_s)) as resp:
            models_http = int(resp.status)
            models_doc = json.loads(resp.read().decode("utf-8", "replace"))
        ids = tuple(
            str(item.get("id"))
            for item in (models_doc.get("data") or [])
            if isinstance(item, dict) and item.get("id") is not None
        )
        model_ids = ids
        expected = set(accepted_models or []) | {model_name}
        if models_http != 200:
            problems.append(f"/v1/models returned HTTP {models_http}")
        elif not (expected & set(ids)):
            problems.append(
                f"/v1/models does not advertise expected model {model_name!r}; got {list(ids)}"
            )
    except urllib.error.HTTPError as exc:
        models_http = int(exc.code)
        problems.append(f"/v1/models returned HTTP {exc.code}")
    except Exception as exc:  # noqa: BLE001
        problems.append(f"/v1/models failed: {exc}")

    body = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": int(max_tokens),
        "temperature": 0.0,
        "stream": False,
        "reasoning_effort": "low",
    }
    req = urllib.request.Request(
        base + "/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            completion_http = int(resp.status)
            raw = resp.read().decode("utf-8", "replace")
        latency_s = time.monotonic() - t0
        doc = json.loads(raw)
        if completion_http != 200:
            problems.append(f"tiny completion returned HTTP {completion_http}")
        choices = doc.get("choices")
        if not isinstance(choices, list) or not choices:
            problems.append("tiny completion returned no choices")
            choices = []
        if choices:
            message = choices[0].get("message") or {}
            content = message.get("content")
            reasoning_content = message.get("reasoning_content") or message.get("reasoning")
            visible_nonempty = bool(content and str(content).strip())
            reasoning_only = (not visible_nonempty) and bool(
                reasoning_content and str(reasoning_content).strip()
            )
            if not visible_nonempty and not reasoning_only:
                problems.append(
                    "tiny completion produced no visible or reasoning content"
                )
        usage = doc.get("usage") or {}
        ct = usage.get("completion_tokens")
        if isinstance(ct, (int, float)) and not isinstance(ct, bool):
            completion_tokens = int(ct)
        else:
            completion_tokens = None
        rt = usage.get("reasoning_tokens")
        if isinstance(rt, (int, float)) and not isinstance(rt, bool):
            reasoning_tokens = int(rt)
        if completion_tokens is None or completion_tokens <= 0:
            problems.append(
                f"tiny completion usage.completion_tokens={completion_tokens!r} is not positive"
            )
        response_model = str(doc.get("model") or "")
        if response_model and not (
            response_model == model_name or response_model in set(accepted_models or []) or model_name in set(accepted_models or [])
        ):
            problems.append(
                f"tiny completion response model {response_model!r} does not match {model_name!r}"
            )
    except urllib.error.HTTPError as exc:
        latency_s = time.monotonic() - t0
        completion_http = int(exc.code)
        problems.append(f"tiny completion returned HTTP {exc.code}")
    except Exception as exc:  # noqa: BLE001
        latency_s = time.monotonic() - t0
        problems.append(f"tiny completion failed: {exc}")

    return ApiReadiness(
        ok=not problems,
        problems=tuple(problems),
        health_http=health_http,
        models_http=models_http,
        completion_http=completion_http,
        model_ids=model_ids,
        completion_tokens=completion_tokens,
        reasoning_tokens=reasoning_tokens,
        visible_content_nonempty=visible_nonempty,
        reasoning_only=reasoning_only,
        response_model=response_model,
        latency_s=round(latency_s, 3) if latency_s is not None else None,
    )


__all__ = [
    "ApiReadiness",
    "GuardReadinessSnapshot",
    "parse_guard_status",
    "verify_api_readiness",
    "verify_guard_readiness_rank",
    "verify_guard_status",
]
