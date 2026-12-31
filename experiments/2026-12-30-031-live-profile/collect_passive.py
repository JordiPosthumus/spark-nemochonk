#!/usr/bin/env python3
"""Passive, read-only Ring 1 telemetry capture. Does not send inference requests,
attach profilers, drain, or modify the serving process."""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spark_nemochonk_cli.config import remote_shell  # noqa: E402

HOST_SCRIPT = (
    "nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,"
    "memory.used,memory.total,power.draw,power.limit,temperature.gpu,"
    "clocks.sm,clocks.mem --format=csv,noheader,nounits 2>&1; "
    "echo LOADAVG $(cat /proc/loadavg); "
    "echo MEMINFO_FIELDS MemAvailable; "
    "echo MEMINFO_BEGIN; cat /proc/meminfo; echo MEMINFO_END; "
    "echo PSI_MEMORY_BEGIN; cat /proc/pressure/memory 2>&1 || true; "
    "echo PSI_MEMORY_END; "
    "echo VMSTAT_BEGIN; grep -E '^(allocstall|allocstall_direct|"
    "allocstall_kswapd|allocstall_movable|pgscan_direct|pgscan_kswapd|"
    "pgscan_direct_throttle|pgsteal_direct|pgsteal_kswapd|pgmajfault|pgfault|"
    "pswpin|pswpout|workingset_refault_anon|workingset_refault_file|"
    "workingset_activate_anon|workingset_activate_file) ' /proc/vmstat "
    "2>&1 || true; echo VMSTAT_END; "
    "echo CGROUP_BEGIN; "
    "cpid=$(docker inspect --format '{{.State.Pid}}' spark-nemochonk 2>/dev/null "
    "|| true); cg=$(awk -F: '$1==\"0\"{print $3}' /proc/${cpid}/cgroup "
    "2>/dev/null || true); echo CGROUP_PATH ${cg}; "
    "for f in memory.current memory.max memory.high memory.stat memory.events "
    "memory.pressure memory.swap.current memory.swap.max; do "
    "echo CGROUP_FILE ${f}; cat /sys/fs/cgroup${cg}/${f} 2>&1 || true; done; "
    "echo CGROUP_END"
)


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def fetch(url: str, timeout: float = 5.0) -> tuple[int, str, float]:
    t0 = time.monotonic()
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        data = resp.read().decode("utf-8", "replace")
        return resp.status, data, time.monotonic() - t0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration", type=float, default=180.0)
    ap.add_argument("--interval", type=float, default=5.0)
    ap.add_argument("--ssh-interval", type=float, default=10.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out = Path(args.out)
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    nodes = json.loads((ROOT / "config" / "nodes.json").read_text(encoding="utf-8"))
    head = next((n for n in nodes["nodes"] if n.get("head")), None)
    if head is None:
        head = sorted(nodes["nodes"], key=lambda n: int(n["rank"]))[0]
    ip = head.get("control_ip") or head["management_ip"]
    base = f"http://{ip}:8000"
    ordered = sorted(nodes["nodes"], key=lambda n: int(n["rank"]))

    started = time.monotonic()
    next_ssh = started
    sample = 0
    manifest = {
        "started_utc": utc_stamp(),
        "duration_s": args.duration,
        "metric_interval_s": args.interval,
        "ssh_interval_s": args.ssh_interval,
        "base_url": base,
        "read_only": True,
        "notes": "Passive GET /health, GET /metrics, and read-only nvidia-smi + /proc/meminfo via SSH only. No inference requests.",
        "samples": [],
    }
    # Record the guard lines in force for this capture so later analysis can
    # count warning/kill crossings without guessing from a newer config.
    try:
        cluster_cfg = json.loads((ROOT / "config" / "cluster.json").read_text(encoding="utf-8"))
        host_cfg = cluster_cfg.get("host", {})
        manifest["memguard"] = {
            "kill_gib": float(host_cfg.get("memguard_gib", 2)),
            "warn_gib": float(host_cfg.get("memguard_warn_gib", 3)),
            "source": "config/cluster.json",
        }
    except Exception:  # noqa: BLE001
        manifest["memguard"] = None
    with (raw / "metrics.jsonl").open("a", encoding="utf-8") as metrics_fh, (
        raw / "host.jsonl"
    ).open("a", encoding="utf-8") as host_fh:
        while True:
            now = time.monotonic()
            elapsed = now - started
            if elapsed > args.duration:
                break
            sample += 1
            ts = utc_stamp()
            entry = {"t_mono": round(elapsed, 3), "utc": ts, "sample": sample}
            try:
                status, data, dt = fetch(base + "/metrics")
                (raw / f"metrics_{sample:04d}.prom").write_text(data, encoding="utf-8")
                entry.update({"status": status, "bytes": len(data), "latency_s": round(dt, 4)})
            except Exception as exc:  # noqa: BLE001
                data = ""
                entry.update({"error": repr(exc)})
            metrics_fh.write(json.dumps(entry) + "\n")
            metrics_fh.flush()

            if now >= next_ssh:
                next_ssh = now + args.ssh_interval
                for node in ordered:
                    try:
                        res = remote_shell(nodes, node, HOST_SCRIPT)
                        host_entry = {
                            "t_mono": round(time.monotonic() - started, 3),
                            "utc": utc_stamp(),
                            "rank": node.get("rank"),
                            "node": node.get("name"),
                            "rc": res.returncode,
                            "stdout": res.stdout.strip(),
                            "stderr": res.stderr.strip()[:500],
                        }
                    except Exception as exc:  # noqa: BLE001
                        host_entry = {
                            "t_mono": round(time.monotonic() - started, 3),
                            "utc": utc_stamp(),
                            "rank": node.get("rank"),
                            "node": node.get("name"),
                            "error": repr(exc),
                        }
                    host_fh.write(json.dumps(host_entry) + "\n")
                    host_fh.flush()
            time.sleep(max(0.0, min(args.interval, args.duration - (time.monotonic() - started))))

    manifest["finished_utc"] = utc_stamp()
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(out), "samples": sample, "finished_utc": manifest["finished_utc"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
