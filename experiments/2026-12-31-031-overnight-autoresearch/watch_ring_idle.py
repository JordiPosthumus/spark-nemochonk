#!/usr/bin/env python3
"""Read-only ring observer: exit 0 after 10 continuous idle minutes.

Uses only HTTP GET /health and /metrics. Does not mutate the ring.
"""
from __future__ import annotations

import csv
import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

BASE = "http://192.168.100.215:8000"
INTERVAL = 15.0
IDLE_REQUIRED = 600.0
MAX_AGE = 2 * 60 * 60.0
OUT = Path("/tmp/ring_gateway_idle_watch.csv")
GATEWAY_CLI = "/Users/jordiposthumus/DSG/workers.sh"

METRICS = {
    "running": r'^vllm:num_requests_running\{[^}]*\}\s+([0-9.eE+-]+)',
    "waiting": r'^vllm:num_requests_waiting\{[^}]*\}\s+([0-9.eE+-]+)',
    "kv": r'^vllm:kv_cache_usage_perc\{[^}]*\}\s+([0-9.eE+-]+)',
    "prompt": r'^vllm:prompt_tokens_total\{[^}]*\}\s+([0-9.eE+-]+)',
    "generation": r'^vllm:generation_tokens_total\{[^}]*\}\s+([0-9.eE+-]+)',
    "success": r'^vllm:request_success_total\{[^}]*\}\s+([0-9.eE+-]+)',
}


def iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def get(url: str, timeout: float = 5.0) -> tuple[int, str]:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return int(resp.status), resp.read().decode("utf-8", "replace")


def sample() -> dict:
    health_status, health_body = get(BASE + "/health", 5.0)
    _metrics_status, body = get(BASE + "/metrics", 8.0)
    out: dict[str, object] = {
        "health": (
            "OK"
            if health_status == 200 and health_body.strip() in ("", "OK")
            else f"HTTP{health_status}:{health_body.strip()[:60]}"
        )
    }
    for key, pat in METRICS.items():
        m = re.search(pat, body, re.M)
        if m is None:
            raise RuntimeError(f"metric missing: {key}")
        out[key] = float(m.group(1))
    proc = subprocess.run(
        [GATEWAY_CLI, "jobs"],
        capture_output=True,
        text=True,
        timeout=8,
        check=True,
    )
    gateway = json.loads(proc.stdout)
    jobs = gateway.get("jobs", [])
    # `workers.sh jobs` lists every production ring.  The authorization gate is
    # Ring 1 only: filter out other rings (for example the long-running Ring 2
    # `deepseek-v4.1-flash` cron jobs) so they cannot block our window.
    ring1_jobs = [
        j
        for j in jobs
        if j.get("machine") == "ds41f-ring"
        or j.get("ring_id") == "ds41f-ring"
        or j.get("worker_id") == "ds41f-ring"
        or j.get("model_pool") == "nemochonk-flash"
    ]
    out["gateway_jobs"] = len(ring1_jobs)
    out["gateway_running"] = sum(1 for j in ring1_jobs if j.get("state") == "running")
    return out


def main() -> int:
    started = time.time()
    last_activity = started
    prev = None
    last_state = None
    last_report = 0.0
    with OUT.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "ts", "iso", "running", "waiting", "kv", "prompt", "generation",
            "success", "health", "gateway_jobs", "gateway_running",
            "idle_seconds", "state",
        ])
        while True:
            now = time.time()
            state = "error"
            err = ""
            try:
                s = sample()
                counters_changed = prev is not None and any(
                    s[k] != prev[k] for k in ("prompt", "generation", "success")
                )
                active = (
                    s["running"] > 0
                    or s["waiting"] > 0
                    or counters_changed
                    or s["gateway_jobs"] > 0
                )
                if active or s["health"] != "OK":
                    last_activity = now
                idle = max(0.0, now - last_activity)
                state = "idle" if idle > 0 else "active"
                if s["health"] != "OK":
                    state = "unhealthy"
                row = [
                    f"{now:.3f}", iso(now), int(s["running"]), int(s["waiting"]),
                    s["kv"], s["prompt"], s["generation"], s["success"],
                    s["health"], int(s["gateway_jobs"]), int(s["gateway_running"]),
                    f"{idle:.0f}", state,
                ]
                prev = s
            except Exception as exc:  # network/server errors count as non-idle
                last_activity = now
                state = "error"
                err = f"{type(exc).__name__}: {exc}"
                row = [
                    f"{now:.3f}", iso(now), "", "", "", "", "", "", "",
                    "", "", "0", state,
                ]
            w.writerow(row)
            f.flush()
            if state != last_state or now - last_report >= 120.0 or state == "error":
                if state in ("idle", "active"):
                    s = prev if prev is not None else {}
                    line = (
                        f"{iso(now)} state={state} idle={row[11]}s "
                        f"running={row[2]} waiting={row[3]} kv={row[4]} "
                        f"prompt={row[5]} gen={row[6]} success={row[7]} "
                        f"gateway_jobs={row[9]} gateway_running={row[10]}"
                    )
                else:
                    line = f"{iso(now)} state={state} {err}"
                print(line, flush=True)
                last_state = state
                last_report = now
            if state == "idle" and float(row[11]) >= IDLE_REQUIRED:
                print(f"{iso(now)} IDLE_FOR_{int(IDLE_REQUIRED)}S; ready for probe", flush=True)
                return 0
            if now - started >= MAX_AGE:
                print(f"{iso(now)} WATCH_TIMEOUT; never observed sustained idle", flush=True)
                return 2
            time.sleep(INTERVAL)


if __name__ == "__main__":
    sys.exit(main())
