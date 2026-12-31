#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run the passive, observation-only pressure observer on a ring rank.

Example (on the head node, for one rank):

    PYTHONPATH=packages/spark_nemochonk python3 tools/mem_pressure_observer.py \
        --rank 0 --node Spark6-lan --duration 1800 \
        --out /var/tmp/ring1-pressure-rank0.jsonl \
        --summary-out /var/tmp/ring1-pressure-rank0-summary.json

The observer only reads `/proc`, cgroup v2 memory files and (optionally) a
GET to the local `/metrics` endpoint.  It never sends inference requests, never
admits/drains/kills anything, and is not a dependency of `scripts/memguard.sh`.
"""

from __future__ import annotations

import argparse
from collections import deque
import json
import math
import os
from pathlib import Path
import signal
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spark_nemochonk.pressure_observer import (  # noqa: E402
    PressureConfig,
    PressureObserver,
    read_host_sample,
)


_STOP = False


def _handle_stop(signum: int, frame: object) -> None:
    del signum, frame
    global _STOP
    _STOP = True


def _fetch_metrics(url: str, timeout: float) -> tuple[str | None, str | None]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return resp.read().decode("utf-8", "replace"), None
    except Exception as exc:  # noqa: BLE001
        return None, repr(exc)


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(math.ceil(q * len(ordered))) - 1))
    return round(ordered[idx], 3)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--duration", type=float, default=1800.0)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--summary-out", type=Path, default=None)
    ap.add_argument("--rank", type=int, default=None)
    ap.add_argument("--node", default=None)
    ap.add_argument("--proc-root", default="/proc")
    ap.add_argument("--cgroup-dir", default=None)
    ap.add_argument("--metrics-url", default=None)
    ap.add_argument("--metrics-timeout", type=float, default=1.0)
    ap.add_argument("--metrics-interval", type=float, default=1.0)
    ap.add_argument("--normal-interval", type=float, default=1.0)
    ap.add_argument("--elevated-interval", type=float, default=0.25)
    ap.add_argument("--elevated-below-gib", type=float, default=5.0)
    ap.add_argument("--shadow-admission-below-gib", type=float, default=4.0)
    ap.add_argument("--warn-below-gib", type=float, default=3.0)
    ap.add_argument("--kill-below-gib", type=float, default=2.0)
    ap.add_argument("--recovery-hysteresis-gib", type=float, default=0.5)
    ap.add_argument("--recovery-dwell-s", type=float, default=10.0)
    ap.add_argument("--history-s", type=float, default=120.0)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    if args.kill_below_gib < 0 or args.warn_below_gib <= args.kill_below_gib:
        ap.error("warn threshold must exceed kill threshold")
    if args.elevated_below_gib <= args.shadow_admission_below_gib:
        ap.error("elevated threshold must exceed shadow-admission threshold")

    cfg = PressureConfig(
        normal_interval_s=args.normal_interval,
        elevated_interval_s=args.elevated_interval,
        elevated_below_gib=args.elevated_below_gib,
        shadow_admission_below_gib=args.shadow_admission_below_gib,
        warn_below_gib=args.warn_below_gib,
        kill_below_gib=args.kill_below_gib,
        recovery_hysteresis_gib=args.recovery_hysteresis_gib,
        recovery_dwell_s=args.recovery_dwell_s,
        history_s=args.history_s,
    )
    observer = PressureObserver(cfg)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGINT, _handle_stop)
    signal.signal(signal.SIGTERM, _handle_stop)

    started_ns = time.monotonic_ns()
    deadline_ns = started_ns + int(args.duration * 1e9)
    next_metrics_ns = started_ns
    overhead_ms: deque[float] = deque(maxlen=5000)
    samples = 0
    last_progress_ns = started_ns
    metrics_count = 0
    metrics_errors = 0

    with args.out.open("w", encoding="utf-8") as fh:
        while not _STOP and time.monotonic_ns() < deadline_ns:
            loop_start_ns = time.monotonic_ns()
            metrics_text = None
            metric_err = None
            if args.metrics_url and loop_start_ns >= next_metrics_ns:
                metrics_text, metric_err = _fetch_metrics(
                    args.metrics_url, args.metrics_timeout
                )
                next_metrics_ns = loop_start_ns + int(
                    max(0.05, args.metrics_interval) * 1e9
                )
                if metric_err is None:
                    metrics_count += 1
                else:
                    metrics_errors += 1
            sample = read_host_sample(
                proc_root=args.proc_root,
                cgroup_dir=args.cgroup_dir,
                metrics_text=metrics_text,
                rank=args.rank,
                node=args.node,
            )
            if metric_err is not None:
                sample.errors.append(f"metrics_fetch_error:{metric_err[:160]}")
            record = observer.observe(sample)
            loop_end_ns = time.monotonic_ns()
            total_overhead = (loop_end_ns - loop_start_ns) / 1e6
            overhead_ms.append(total_overhead)
            record["observer_loop_ms"] = round(total_overhead, 3)
            record["metrics_fetched"] = metrics_text is not None
            fh.write(json.dumps(record, sort_keys=True) + "\n")
            samples += 1
            if not args.quiet and loop_end_ns - last_progress_ns >= 60e9:
                last_progress_ns = loop_end_ns
                avail = record.get("mem_available_gib")
                print(
                    json.dumps(
                        {
                            "utc": record.get("utc"),
                            "rank": args.rank,
                            "samples": samples,
                            "mem_available_gib": avail,
                            "elevated": record.get("elevated"),
                            "shadow_warning": record.get("shadow_admission_warning"),
                            "interval_s": record.get("suggested_next_interval_s"),
                        }
                    ),
                    file=sys.stderr,
                    flush=True,
                )
            interval = observer.sampling_interval_s()
            sleep_ns = int(interval * 1e9) - (time.monotonic_ns() - loop_start_ns)
            if sleep_ns > 0:
                time.sleep(sleep_ns / 1e9)

    summary = observer.finish_summary()
    summary["duration_requested_s"] = args.duration
    summary["duration_actual_s"] = round((time.monotonic_ns() - started_ns) / 1e9, 3)
    summary["observer_overhead_ms"] = {
        "n": len(overhead_ms),
        "mean": round(sum(overhead_ms) / len(overhead_ms), 3) if overhead_ms else None,
        "p50": _percentile(list(overhead_ms), 0.50),
        "p95": _percentile(list(overhead_ms), 0.95),
        "max": round(max(overhead_ms), 3) if overhead_ms else None,
    }
    summary["metrics_fetches"] = metrics_count
    summary["metrics_fetch_errors"] = metrics_errors
    summary["rank"] = args.rank
    summary["node"] = args.node
    summary["out"] = str(args.out)
    if args.summary_out is not None:
        args.summary_out.parent.mkdir(parents=True, exist_ok=True)
        args.summary_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
