#!/usr/bin/env python3
"""Summarize a PyTorch/vLLM Chrome trace (`.pt.trace.json[.gz]`) by GPU kernel.

This is a companion to a future free-window `--profiler-config.profiler=torch`
capture. It reports kernel self-time (not dependency/critical-path proof) and
GPU busy-gap coverage. Profiler overhead applies; use traces for attribution,
not for headline throughput.
"""

from __future__ import annotations

import argparse
import gzip
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path


def load_trace(path: Path) -> dict:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            return json.load(fh)
    return json.loads(path.read_text(encoding="utf-8"))


def union_busy(intervals: list[tuple[float, float]]) -> tuple[float, float]:
    """Return (busy_us, span_us) for half-open [start, end) intervals."""
    if not intervals:
        return 0.0, 0.0
    intervals = sorted((a, b) for a, b in intervals if b > a)
    merged: list[list[float]] = []
    for a, b in intervals:
        if not merged or a > merged[-1][1]:
            merged.append([a, b])
        else:
            merged[-1][1] = max(merged[-1][1], b)
    busy = sum(b - a for a, b in merged)
    span = merged[-1][1] - merged[0][0]
    return busy, span


def summarize(path: Path, top_n: int = 25) -> dict:
    data = load_trace(path)
    events = data.get("traceEvents", data if isinstance(data, list) else [])
    kernels: dict[str, dict[str, object]] = {}
    intervals: list[tuple[float, float]] = []
    cat_totals: dict[str, dict[str, float]] = defaultdict(lambda: {"count": 0.0, "dur_us": 0.0})
    for event in events:
        if event.get("ph") != "X":
            continue
        cat = str(event.get("cat") or "unknown")
        dur = event.get("dur")
        if not isinstance(dur, (int, float)) or dur <= 0:
            continue
        cat_totals[cat]["count"] += 1
        cat_totals[cat]["dur_us"] += float(dur)
        if cat != "kernel":
            continue
        ts = float(event.get("ts", 0.0))
        intervals.append((ts, ts + float(dur)))
        name = str(event.get("name") or "<unnamed>")
        rec = kernels.setdefault(name, {"count": 0, "dur_us": 0.0, "durs": []})
        rec["count"] += 1
        rec["dur_us"] += float(dur)
        rec["durs"].append(float(dur))
    top = []
    for name, rec in kernels.items():
        durs = rec.pop("durs")
        top.append(
            {
                "name": name,
                "count": rec["count"],
                "total_ms": rec["dur_us"] / 1000.0,
                "mean_us": statistics.mean(durs),
                "median_us": statistics.median(durs),
                "max_us": max(durs),
            }
        )
    top.sort(key=lambda x: -x["total_ms"])
    busy_us, span_us = union_busy(intervals)
    total_kernel_ms = sum(x["total_ms"] for x in top)
    out = {
        "trace": str(path),
        "events": len(events),
        "kernels": {"unique": len(kernels), "instances": sum(x["count"] for x in top)},
        "kernel_span_ms": span_us / 1000.0,
        "kernel_busy_ms": busy_us / 1000.0,
        "kernel_gap_ms": max(0.0, (span_us - busy_us) / 1000.0) if span_us else 0.0,
        "kernel_total_ms": total_kernel_ms,
        "top_kernels": top[:top_n],
        "categories": {k: {"count": int(v["count"]), "total_ms": v["dur_us"] / 1000.0} for k, v in sorted(cat_totals.items(), key=lambda kv: -kv[1]["dur_us"])},
        "notes": [
            "Kernel busy/gap is the union of recorded kernel intervals, not a dependency or critical-path proof.",
            "Profiler adds overhead; use this trace for relative attribution, not headline tok/s.",
        ],
    }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("trace", type=Path)
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()
    summary = summarize(args.trace, top_n=args.top)
    text = json.dumps(summary, indent=2)
    if args.json_out:
        args.json_out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
