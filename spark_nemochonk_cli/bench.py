# SPDX-License-Identifier: Apache-2.0
"""Qualification benchmark and accuracy-gate runner (`bin/spark bench`)."""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import shlex
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

from .config import (
    ROOT,
    configuration,
    remote_shell,
    rendered_docker_command,
    served_model_names,
    sha256_file,
    source_labels,
)
from .doctor import (
    clock_latch_problems,
    hardware_clock_write_warnings,
    offline_problems,
)
from .drain_proof import (
    DrainProofResult,
    GatewayDrainMonitor,
    NodeSocketProbe,
    probe_gateway_status_command,
    take_drain_snapshot,
    verify_two_snapshot_drain,
)

MAX_BENCH_THERMAL_C = 55.0
BASE_SAMPLE_SEED = 20261228


def _socket_identity_script(cname: str) -> str:
    return rf"""
set -u
echo "CONTAINER_ID=$(docker inspect -f '{{{{.Id}}}}' {shlex.quote(cname)} 2>/dev/null || true)"
echo "IMAGE_ID=$(docker inspect -f '{{{{.Image}}}}' {shlex.quote(cname)} 2>/dev/null || true)"
if command -v ss >/dev/null 2>&1; then
  SOCK_RC=0
  conns=$(ss -Htn '( sport = :8000 )' 2>/dev/null) || SOCK_RC=$?
  if [ "$SOCK_RC" = "0" ]; then
    # `ss -Htn` prints: State Recv-Q Send-Q Local Peer.  Count established
    # connections whose peer is not loopback; in particular, StarGate's own
    # drain/health connections from 127.0.0.1 must not count as clients.
    ext=$(printf '%s\n' "$conns" | awk '$1 == "ESTAB" && NF >= 5 && $5 !~ /^127\./ && $5 !~ /^\[::1\]/ && $5 !~ /^\[?::ffff:127\./ {{c++}} END {{print c+0}}')
    echo "EXT_CLIENTS=${{ext:-0}}"
  else
    echo "EXT_CLIENTS=0"
    echo "SOCKET_ERROR=ss-exit-$SOCK_RC"
  fi
  echo "SOCKET_RC=$SOCK_RC"
else
  echo "SOCKET_RC=127"
  echo "EXT_CLIENTS=0"
  echo "SOCKET_ERROR=ss-not-found"
fi
"""


def _probe_nodes_socket_identity(
    nodes: dict, cname: str
) -> list[NodeSocketProbe]:
    """Fresh socket inspection + container identity for every relevant node."""
    ordered = sorted(nodes["nodes"], key=lambda n: int(n["rank"]))

    def one(node: dict) -> NodeSocketProbe:
        res = remote_shell(nodes, node, _socket_identity_script(cname))
        if res.returncode != 0:
            return NodeSocketProbe(
                name=node["name"],
                socket_probe_ok=False,
                external_clients=0,
                error=f"SSH probe failed (rc={res.returncode})",
            )
        kv: dict[str, str] = {}
        for line in res.stdout.splitlines():
            if "=" in line:
                k, _, v = line.partition("=")
                kv[k.strip()] = v.strip()
        try:
            socket_rc = int(kv.get("SOCKET_RC", "1"))
        except ValueError:
            socket_rc = 1
        try:
            ext = int(kv.get("EXT_CLIENTS", "0"))
        except ValueError:
            ext = -1
        err = kv.get("SOCKET_ERROR", "")
        socket_ok = socket_rc == 0 and ext >= 0 and not err
        if socket_rc != 0 and not err:
            err = f"ss rc={socket_rc}"
        if ext < 0 and not err:
            err = "invalid EXT_CLIENTS"
        return NodeSocketProbe(
            name=node["name"],
            socket_probe_ok=socket_ok,
            external_clients=ext,
            container_id=kv.get("CONTAINER_ID", ""),
            image_id=kv.get("IMAGE_ID", ""),
            error=err,
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(ordered))) as pool:
        return list(pool.map(one, ordered))


def _check_live_preflight(
    cluster: dict,
    nodes: dict,
    upstreams: dict,
    base_url: str,
    *,
    gateway_status_cmd: str | None = None,
    gateway_ring_id: str | None = None,
    model_name: str | None = None,
) -> tuple[list[str], dict[str, dict], DrainProofResult]:
    problems: list[str] = []
    node_snapshots: dict[str, dict] = {}

    off_errors, _ = offline_problems(cluster, nodes, upstreams)
    problems.extend(off_errors)

    cname = cluster["container"]["name"]
    expected_labels = cluster.get("container", {}).get("expected_labels", {})

    def probe_node(node: dict) -> tuple[str, list[str], dict]:
        errs: list[str] = []
        script = f"""
set -u
echo "MAXTEMP_MC=$(cat /sys/class/thermal/thermal_zone*/temp 2>/dev/null | sort -nr | head -1)"
echo "MEMAVAIL_KB=$(awk '/MemAvailable/{{print $2}}' /proc/meminfo)"
echo "GDM3=$(systemctl is-enabled gdm3 2>/dev/null || echo absent)"
echo "DM_LINK=$([ -e /etc/systemd/system/display-manager.service ] && echo present || echo absent)"
echo "RUNNING=$(docker inspect -f '{{{{.State.Running}}}}' {shlex.quote(cname)} 2>/dev/null || echo false)"
echo "IMG_ID=$(docker inspect -f '{{{{.Image}}}}' {shlex.quote(cname)} 2>/dev/null || true)"
echo "LABELS=$(docker inspect -f '{{{{json .Config.Labels}}}}' {shlex.quote(cname)} 2>/dev/null || echo '{{}}')"
echo "GPU=$(nvidia-smi --query-gpu=clocks.sm,power.draw --format=csv,noheader,nounits 2>/dev/null | head -1)"
unsync_bit=$(python3 -c 'import ctypes; b = ctypes.create_string_buffer(256); print("" if ctypes.CDLL(None).adjtimex(b) < 0 else (int.from_bytes(b.raw[40:44], "little") >> 6) & 1)' 2>/dev/null || true)
rtc_devs=$(for r in /sys/class/rtc/rtc*; do [ -e "$r/name" ] && awk '{{print $1}}' "$r/name"; done | paste -sd, -)
echo "KERNEL_CLOCK=${{unsync_bit}}|${{rtc_devs}}"
{_socket_identity_script(cname)}
"""
        res = remote_shell(nodes, node, script)
        if res.returncode != 0:
            return node["name"], [f"{node['name']}: SSH preflight probe failed"], {}

        kv: dict[str, str] = {}
        for line in res.stdout.splitlines():
            if "=" in line:
                k, _, v = line.partition("=")
                kv[k.strip()] = v.strip()

        raw_temp = kv.get("MAXTEMP_MC", "")
        if not raw_temp.isdigit():
            errs.append(f"{node['name']}: could not read thermal zones")
            temp_c = 0.0
        else:
            temp_c = int(raw_temp) / 1000.0
            if temp_c >= MAX_BENCH_THERMAL_C:
                errs.append(
                    f"{node['name']}: hottest thermal zone is {temp_c:.1f} C "
                    f"(qualification preflight requires < {MAX_BENCH_THERMAL_C:.0f} C)"
                )

        gdm_state = kv.get("GDM3", "absent")
        if (
            gdm_state not in ("masked", "masked-runtime", "absent", "not-found")
            or kv.get("DM_LINK") == "present"
        ):
            errs.append(
                f"{node['name']}: display manager must be inactive and masked "
                f"(gdm3={gdm_state!r}, display-manager.service={kv.get('DM_LINK')!r})"
            )

        if kv.get("RUNNING") != "true":
            errs.append(f"{node['name']}: container {cname!r} is not running")
        else:
            clock_facts = {
                "gpu": kv.get("GPU", ""),
                "kernel_clock": kv.get("KERNEL_CLOCK", ""),
            }
            latch_errs, latch_warns = clock_latch_problems(
                node["name"], clock_facts, True
            )
            errs.extend(latch_errs)
            for w in latch_warns + hardware_clock_write_warnings(
                node["name"], clock_facts
            ):
                print(f"preflight warning: {w}", file=sys.stderr)
            try:
                labels = json.loads(kv.get("LABELS") or "{}") or {}
            except json.JSONDecodeError:
                labels = {}
            for label_key, expected_val in expected_labels.items():
                actual_val = labels.get(label_key) or source_labels.get(
                    labels, label_key.removeprefix(source_labels.PREFIX)
                )
                if actual_val != expected_val:
                    errs.append(
                        f"{node['name']}: running container label {label_key}={actual_val!r} "
                        f"does not match expected {expected_val!r}"
                    )

        sock_rc = kv.get("SOCKET_RC", "")
        try:
            sock_rc_i = int(sock_rc)
            ext_i = int(kv.get("EXT_CLIENTS", "0"))
        except ValueError:
            sock_rc_i = 1
            ext_i = -1
        if sock_rc_i != 0:
            errs.append(
                f"{node['name']}: socket inspection failed "
                f"({kv.get('SOCKET_ERROR') or f'ss rc={sock_rc_i}'})"
            )
        elif ext_i > 0:
            errs.append(
                f"{node['name']}: port 8000 has {ext_i} established external TCP connection(s); "
                "drain the ring at the gateway before benchmarking"
            )

        mem_gib = round(int(kv.get("MEMAVAIL_KB", "0") or 0) / (1024**2), 2)
        gpu_clock_raw, _, gpu_power_raw = kv.get("GPU", "").partition(",")
        snap = {
            "rank": node["rank"],
            "temp_c": round(temp_c, 1),
            "mem_available_gib": mem_gib,
            "gdm3": gdm_state,
            "gpu_clock_mhz": float(gpu_clock_raw) if gpu_clock_raw.strip().replace(".", "", 1).isdigit() else None,
            "gpu_power_w": float(gpu_power_raw) if gpu_power_raw.strip().replace(".", "", 1).isdigit() else None,
            "kernel_clock": kv.get("KERNEL_CLOCK", ""),
            "image_id": kv.get("IMG_ID", ""),
            "container_id": kv.get("CONTAINER_ID", ""),
            "socket_probe_ok": sock_rc_i == 0,
            "external_clients": ext_i,
        }
        return node["name"], errs, snap

    ordered = sorted(nodes["nodes"], key=lambda n: int(n["rank"]))
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=max(1, len(ordered))
    ) as pool:
        for name, n_errs, snap in pool.map(probe_node, ordered):
            problems.extend(n_errs)
            if snap:
                node_snapshots[name] = snap

    # Two independent complete observations (gateway admission disabled,
    # socket inspection on every node, exact zero request families, unchanged
    # runtime identity) at least 1.5s apart.
    metrics_url = f"{base_url.rstrip('/')}/metrics"
    gateway_cmd = gateway_status_cmd or os.environ.get(
        "SPARK_GATEWAY_STATUS_CMD"
    ) or os.environ.get("VLLM_NEMOCHONK_GATEWAY_STATUS_CMD")
    gateway_id = gateway_ring_id or os.environ.get("SPARK_GATEWAY_RING_ID")
    drain_proof: DrainProofResult
    if not gateway_cmd:
        msg = (
            "gateway drain proof requires --gateway-status-cmd or "
            "SPARK_GATEWAY_STATUS_CMD; refusing to benchmark with unverified admission"
        )
        problems.append(msg)
        drain_proof = DrainProofResult(
            ok=False, problems=(msg,), snapshots=(), ring_id=gateway_id or ""
        )
    else:
        try:
            status0 = probe_gateway_status_command(
                gateway_cmd, ring_id=gateway_id, model_name=model_name
            )
            resolved_ring = str(status0.get("_resolved_ring_id") or gateway_id or "")
            if not resolved_ring:
                raise RuntimeError("could not resolve gateway ring id")
        except Exception as exc:  # noqa: BLE001
            msg = f"gateway status probe failed: {exc}"
            problems.append(msg)
            drain_proof = DrainProofResult(
                ok=False, problems=(msg,), snapshots=(), ring_id=gateway_id or ""
            )
        else:
            def snapshot_fn():
                def probe_metrics() -> str:
                    try:
                        with urllib.request.urlopen(metrics_url, timeout=5.0) as resp:
                            return resp.read().decode("utf-8", errors="replace")
                    except Exception as exc:  # noqa: BLE001
                        raise RuntimeError(f"could not fetch {metrics_url}: {exc}") from exc

                def probe_gateway() -> dict:
                    return probe_gateway_status_command(
                        gateway_cmd, ring_id=resolved_ring
                    )

                def probe_nodes():
                    return _probe_nodes_socket_identity(nodes, cname)

                return take_drain_snapshot(
                    probe_metrics=probe_metrics,
                    probe_gateway=probe_gateway,
                    probe_nodes=probe_nodes,
                    ring_id=resolved_ring,
                    metrics_url=metrics_url,
                )

            drain_proof = verify_two_snapshot_drain(snapshot_fn)
            problems.extend(drain_proof.problems)

    return problems, node_snapshots, drain_proof


def _run_case(
    base_url: str,
    model_name: str,
    case: dict,
    temperature: float,
    top_p: float,
    min_p: float = 0.0,
    reasoning_effort: str = "high",
) -> dict:
    prompt_tokens = int(case["prompt_tokens"])
    max_tokens = int(case["max_tokens"])
    concurrency = int(case.get("concurrency", 1))
    base_seed = int(case.get("seed", BASE_SAMPLE_SEED))
    seed_phrase = f"Case {case['id']} technical systems verification passage. "
    prompt_text = (seed_phrase * ((prompt_tokens * 4) // len(seed_phrase) + 1))[
        : prompt_tokens * 4
    ]
    prompt_sha256 = hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()

    def one_req(slot: int) -> dict:
        req_seed = base_seed + slot
        body: dict[str, object] = {
            "model": model_name,
            "messages": [
                {
                    "role": "user",
                    "content": f"[stream-{slot}] {prompt_text}\nSummarize key architectural invariants in detail.",
                }
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "min_p": min_p,
            "reasoning_effort": reasoning_effort,
            "seed": req_seed,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        req = urllib.request.Request(
            f"{base_url.rstrip('/')}/v1/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        t_first: float | None = None
        t_last: float | None = None
        usage: dict = {}
        content_chars = 0
        reasoning_chars = 0
        with urllib.request.urlopen(req, timeout=900.0) as resp:
            for raw_line in resp:
                if not raw_line.startswith(b"data: ") or b"[DONE]" in raw_line:
                    continue
                chunk = json.loads(raw_line[6:])
                if chunk.get("usage"):
                    usage = chunk["usage"]
                choices = chunk.get("choices") or ()
                if choices:
                    delta = choices[0].get("delta") or {}
                    c_piece = delta.get("content") or ""
                    r_piece = (
                        delta.get("reasoning_content")
                        or delta.get("reasoning")
                        or ""
                    )
                    if c_piece or r_piece:
                        now = time.perf_counter()
                        if t_first is None:
                            t_first = now
                        t_last = now
                        content_chars += len(c_piece)
                        reasoning_chars += len(r_piece)
        t_end = time.perf_counter()
        ttft_s = (t_first - t0) if t_first is not None else (t_end - t0)
        decode_s = (
            (t_last - t_first)
            if (t_first is not None and t_last is not None and t_last > t_first)
            else 0.0
        )
        details = usage.get("completion_tokens_details") or {}
        comp_toks = int(usage.get("completion_tokens", 0))
        reas_toks = int(details.get("reasoning_tokens", 0) or 0)
        return {
            "elapsed_s": t_end - t0,
            "ttft_ms": ttft_s * 1000.0,
            "decode_s": decode_s,
            "prompt_tokens": int(usage.get("prompt_tokens", 0)),
            "completion_tokens": comp_toks,
            "reasoning_tokens": reas_toks,
            "content_chars": content_chars,
            "reasoning_chars": reasoning_chars,
        }

    t_start = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        results = list(pool.map(one_req, range(concurrency)))
    wall_s = time.perf_counter() - t_start

    total_prompt = sum(r["prompt_tokens"] for r in results)
    total_completion = sum(r["completion_tokens"] for r in results)
    total_reasoning = sum(r["reasoning_tokens"] for r in results)
    ttfts = sorted(r["ttft_ms"] for r in results)
    p95_idx = min(len(ttfts) - 1, max(0, int(round(0.95 * (len(ttfts) - 1)))))
    stream_decode_tps = [
        (r["completion_tokens"] - 1) / r["decode_s"]
        for r in results
        if r["decode_s"] > 0 and r["completion_tokens"] > 1
    ]
    return {
        "id": case["id"],
        "concurrency": concurrency,
        "temperature": temperature,
        "top_p": top_p,
        "min_p": min_p,
        "reasoning_effort": reasoning_effort,
        "base_seed": base_seed,
        "target_prompt_tokens": prompt_tokens,
        "max_tokens": max_tokens,
        "prompt_sha256": prompt_sha256,
        "wall_seconds": round(wall_s, 3),
        "ttft_ms_median": round(statistics.median(ttfts), 2) if ttfts else 0.0,
        "ttft_ms_p95": round(ttfts[p95_idx], 2) if ttfts else 0.0,
        "prompt_tokens": total_prompt,
        "completion_tokens": total_completion,
        "reasoning_tokens": total_reasoning,
        "content_chars": sum(r["content_chars"] for r in results),
        "reasoning_chars": sum(r["reasoning_chars"] for r in results),
        "output_tok_per_s": round(total_completion / wall_s, 2) if wall_s > 0 else 0.0,
        "per_stream_wall_tok_per_s": round(
            (total_completion / concurrency) / wall_s, 2
        )
        if wall_s > 0
        else 0.0,
        "per_stream_decode_tok_per_s_median": round(
            statistics.median(stream_decode_tps), 2
        )
        if stream_decode_tps
        else 0.0,
    }


def _load_suite_cases(
    suite_rel: str,
) -> tuple[list[tuple[dict, float, float, float, str]], list[str]]:
    suite = json.loads((ROOT / suite_rel).read_text(encoding="utf-8"))
    cases: list[tuple[dict, float, float, float, str]] = []
    gates: list[str] = list(suite.get("gates", ()))
    for inc in suite.get("includes", ()):
        sub_cases, sub_gates = _load_suite_cases(inc)
        cases.extend(sub_cases)
        gates.extend(sub_gates)
    temp = float(suite.get("temperature", 0.0))
    top_p = float(suite.get("top_p", 1.0))
    min_p = float(suite.get("min_p", 0.0))
    effort = str(suite.get("reasoning_effort", "high"))
    for c in suite.get("cases", ()):
        cases.append((c, temp, top_p, min_p, effort))
    return cases, gates


def _run_gate_script(
    gate_script: str, base_url: str, model_name: str, out_dir: Path, stamp: str
) -> dict:
    gate_path = ROOT / gate_script
    if not gate_path.is_file():
        raise SystemExit(
            f"accuracy gate script missing: {gate_script} (refusing silent skip)"
        )
    print(f"[gate] running {gate_script}")
    clean_base = base_url.rstrip("/")
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False) as kf:
        kf.write("EMPTY\n")
        key_file = kf.name
    try:
        if gate_path.name == "needle.py":
            cmd = [
                sys.executable,
                str(gate_path),
                clean_base,
                key_file,
                "32768",
                model_name,
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.stdout.strip():
                print(proc.stdout.strip())
            if proc.returncode != 0:
                raise SystemExit(
                    f"accuracy gate {gate_script} failed: {proc.stderr.strip()}"
                )
            summary = json.loads(proc.stdout.strip().splitlines()[-1])
            if int(summary.get("found", 0)) < 5:
                raise SystemExit(
                    f"needle gate missed archives: {summary}"
                )
            return {"gate": gate_script, "returncode": 0, "summary": summary}

        if gate_path.name == "toolcalls.py":
            out_jsonl = out_dir / f"{stamp}-toolcalls.jsonl"
            cmd = [
                sys.executable,
                str(gate_path),
                clean_base,
                key_file,
                str(out_jsonl),
                "--model",
                model_name,
            ]
            proc = subprocess.run(cmd, check=False)
            if proc.returncode != 0:
                raise SystemExit(f"accuracy gate {gate_script} failed")
            return {
                "gate": gate_script,
                "returncode": 0,
                "artifact": str(out_jsonl),
            }

        cmd = [sys.executable, str(gate_path), f"{clean_base}/v1"]
        proc = subprocess.run(cmd, check=False)
        if proc.returncode != 0:
            raise SystemExit(f"accuracy gate {gate_script} failed")
        return {"gate": gate_script, "returncode": proc.returncode}
    finally:
        Path(key_file).unlink(missing_ok=True)


def command_bench(args: argparse.Namespace) -> int:
    cluster, nodes, upstreams = configuration(args)
    head = next((n for n in nodes["nodes"] if n.get("head")), nodes["nodes"][0])
    head_ip = head.get("control_ip") or head["management_ip"]
    base_url = args.url or f"http://{head_ip}:8000"
    models = served_model_names(cluster)
    model_name = args.model or (models[0] if models else "NemoChonkFlash")

    suite_rel = (
        args.suite
        if args.suite.endswith(".json")
        else f"config/suites/{args.suite}.json"
    )
    suite_path = ROOT / suite_rel
    if not suite_path.is_file():
        raise SystemExit(f"benchmark suite not found: {suite_rel}")

    gateway_cmd = getattr(args, "gateway_status_cmd", None) or os.environ.get(
        "SPARK_GATEWAY_STATUS_CMD"
    ) or os.environ.get("VLLM_NEMOCHONK_GATEWAY_STATUS_CMD")
    gateway_id = getattr(args, "gateway_ring_id", None) or os.environ.get(
        "SPARK_GATEWAY_RING_ID"
    )
    problems, node_snapshots, drain_proof = _check_live_preflight(
        cluster,
        nodes,
        upstreams,
        base_url,
        gateway_status_cmd=gateway_cmd,
        gateway_ring_id=gateway_id,
        model_name=model_name,
    )
    if problems:
        for p in problems:
            print(f"preflight refusal: {p}", file=sys.stderr)
        return 1

    cases, gates = _load_suite_cases(suite_rel)
    suite_hash = sha256_file(suite_path)
    label = args.label or f"{cluster.get('shape', 'custom')}-{Path(suite_rel).stem}"
    print(
        f"running suite {suite_rel} (sha256={suite_hash[:12]}, label={label}) "
        f"against {base_url} (model={model_name}, shape={cluster.get('shape')})"
    )

    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H%M%SZ")
    out_dir = Path(args.output).resolve() if args.output else (ROOT / "manifests" / "benchmarks")
    out_dir.mkdir(parents=True, exist_ok=True)

    monitor: GatewayDrainMonitor | None = None
    if drain_proof.ok and drain_proof.ring_id and gateway_cmd:
        poll_cmd = gateway_cmd
        ring_for_monitor = drain_proof.ring_id

        def _poll_gateway() -> dict:
            return probe_gateway_status_command(poll_cmd, ring_id=ring_for_monitor)

        monitor = GatewayDrainMonitor(
            _poll_gateway, ring_id=ring_for_monitor, interval_s=2.0
        )
        monitor.start()

    gate_results: list[dict] = []
    case_results: list[dict] = []
    aborted_reason: str | None = None
    try:
        if args.run_gates:
            for gate_script in dict.fromkeys(gates):
                if monitor is not None and not monitor.summary()["ok"]:
                    aborted_reason = "gateway drain violated during accuracy gates"
                    break
                gate_results.append(
                    _run_gate_script(gate_script, base_url, model_name, out_dir, stamp)
                )

        for case, temp, top_p, min_p, effort in cases:
            if monitor is not None and not monitor.summary()["ok"]:
                aborted_reason = "gateway drain violated before benchmark case"
                break
            res = _run_case(base_url, model_name, case, temp, top_p, min_p, effort)
            print(
                f"  {res['id']}: c={res['concurrency']} temp={temp} "
                f"ttft={res['ttft_ms_median']}ms out={res['completion_tokens']} tok "
                f"(reas={res['reasoning_tokens']}) in {res['wall_seconds']}s -> "
                f"{res['output_tok_per_s']} tok/s agg "
                f"({res['per_stream_decode_tok_per_s_median']} tok/s/stream decode)"
            )
            case_results.append(res)
            if monitor is not None:
                state = monitor.check_now()
                if state is not None and not state.ok:
                    aborted_reason = (
                        "gateway drain violated during benchmark case: "
                        + "; ".join(state.problems)
                    )
                    break
    finally:
        if monitor is not None:
            monitor.stop()

    git_head = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    out_path = (
        out_dir
        / f"{stamp}-{label.replace('/', '_')}-{Path(suite_rel).stem}.json"
    )
    manifest = {
        "captured_at_utc": stamp,
        "label": label,
        "git_head": git_head,
        "shape": cluster.get("shape"),
        "image": cluster["container"]["image"],
        "expected_labels": cluster.get("container", {}).get("expected_labels", {}),
        "rendered_head_command": shlex.join(rendered_docker_command(cluster, head)),
        "model": model_name,
        "suite": suite_rel,
        "suite_sha256": suite_hash,
        "node_preflight": node_snapshots,
        "drain_proof": drain_proof.to_dict(),
        "gateway_drain_monitor": monitor.summary() if monitor is not None else None,
        "aborted_reason": aborted_reason,
        "gates": gate_results,
        "results": case_results,
    }
    out_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    shown = (
        out_path.relative_to(ROOT)
        if out_path.is_relative_to(ROOT)
        else out_path
    )
    print(f"wrote benchmark manifest: {shown}")
    if aborted_reason:
        print(f"benchmark aborted: {aborted_reason}", file=sys.stderr)
        return 1
    return 0
