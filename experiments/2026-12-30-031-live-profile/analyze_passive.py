#!/usr/bin/env python3
"""Summarize passive Ring 1 metrics + NVML capture without touching the ring."""

from __future__ import annotations

import argparse
import gzip
import json
import math
import re
from pathlib import Path
from statistics import mean


LINE_RE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{(.*)\})?\s+([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?|NaN|[+-]?Inf)$")


def parse_prom(text: str) -> dict[str, dict[str, object]]:
    out: dict[str, dict[str, object]] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        m = LINE_RE.match(line)
        if not m:
            continue
        name, labels, val_s = m.groups()
        try:
            val = float(val_s)
        except ValueError:
            continue
        key = name
        if labels:
            key = name + "{" + labels + "}"
        out[key] = {"name": name, "labels": labels or "", "value": val}
    return out


def scalar(snap: dict[str, dict[str, object]], name: str, labels_substr: str = "") -> float | None:
    vals = []
    for k, v in snap.items():
        if v["name"] == name and labels_substr in str(v["labels"]):
            vals.append(float(v["value"]))
    if not vals:
        return None
    return sum(vals)


def histogram(snap: dict[str, dict[str, object]], name: str) -> dict[str, object] | None:
    buckets: list[tuple[float, float]] = []
    for k, v in snap.items():
        if v["name"] != name + "_bucket":
            continue
        lm = re.search(r'le="([^"]+)"', str(v["labels"]))
        if not lm:
            continue
        le_s = lm.group(1)
        le = math.inf if le_s in ("+Inf", "Inf", "inf") else float(le_s)
        buckets.append((le, float(v["value"])))
    total = scalar(snap, name + "_count")
    if total is None or not buckets:
        return None
    buckets.sort()
    return {"buckets": buckets, "count": total, "sum": scalar(snap, name + "_sum")}


def hist_quantile(h: dict[str, object] | None, q: float) -> float | None:
    if not h:
        return None
    buckets = h["buckets"]  # type: ignore[assignment]
    total = float(h["count"])  # type: ignore[arg-type]
    if total <= 0:
        return None
    target = q * total
    prev_le = 0.0
    prev_count = 0.0
    for le, count in buckets:  # type: ignore[union-attr]
        if count >= target:
            if math.isinf(le):
                return prev_le
            if count == prev_count:
                return float(le)
            frac = (target - prev_count) / (count - prev_count)
            return prev_le + (float(le) - prev_le) * frac
        prev_le = float(le)
        prev_count = count
    return None


def hist_mean(h: dict[str, object] | None) -> float | None:
    if not h or not h.get("count"):
        return None
    return float(h["sum"]) / float(h["count"])  # type: ignore[arg-type]


def diff_hist(h0: dict[str, object] | None, h1: dict[str, object] | None) -> dict[str, object] | None:
    if not h0 or not h1:
        return None
    b0 = dict(h0["buckets"])  # type: ignore[arg-type]
    buckets = [(le, float(c) - float(b0.get(le, 0.0))) for le, c in h1["buckets"]]  # type: ignore[union-attr]
    return {
        "buckets": buckets,
        "count": float(h1["count"]) - float(h0["count"]),  # type: ignore[arg-type]
        "sum": float(h1["sum"]) - float(h0["sum"]),  # type: ignore[arg-type]
    }


def summarize_hist(h: dict[str, object] | None) -> dict[str, object] | None:
    if not h:
        return None
    return {
        "count": h["count"],
        "mean_s": hist_mean(h),
        "p50_s": hist_quantile(h, 0.50),
        "p90_s": hist_quantile(h, 0.90),
        "p99_s": hist_quantile(h, 0.99),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("capture", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    raw = args.capture / "raw"
    rows = [json.loads(x) for x in (raw / "metrics.jsonl").read_text().splitlines() if x.strip()]
    snaps = []
    for row in rows:
        p = raw / f"metrics_{int(row['sample']):04d}.prom"
        pgz = raw / f"metrics_{int(row['sample']):04d}.prom.gz"
        if p.exists():
            text = p.read_text(encoding="utf-8", errors="replace")
        elif pgz.exists():
            with gzip.open(pgz, "rt", encoding="utf-8", errors="replace") as fh:
                text = fh.read()
        else:
            continue
        snaps.append((row, parse_prom(text)))
    if not snaps:
        raise SystemExit("no metric snapshots")
    first_row, first = snaps[0]
    last_row, last = snaps[-1]
    dt = max(1e-9, float(last_row["t_mono"]) - float(first_row["t_mono"]))

    hist_names = {
        "e2e_request_latency_seconds": "vllm:e2e_request_latency_seconds",
        "ttft_seconds": "vllm:time_to_first_token_seconds",
        "inter_token_latency_seconds": "vllm:inter_token_latency_seconds",
        "prefill_time_seconds": "vllm:request_prefill_time_seconds",
        "decode_time_seconds": "vllm:request_decode_time_seconds",
        "queue_time_seconds": "vllm:request_queue_time_seconds",
        "request_prompt_tokens": "vllm:request_prompt_tokens",
        "request_generation_tokens": "vllm:request_generation_tokens",
        "time_per_output_token_seconds": "vllm:request_time_per_output_token_seconds",
    }

    counter_names = [
        "vllm:spec_decode_num_drafts_total",
        "vllm:spec_decode_num_draft_tokens_total",
        "vllm:spec_decode_num_accepted_tokens_total",
        "vllm:spec_decode_num_verified_tokens_total",
        "vllm:generation_tokens_total",
        "vllm:prompt_tokens_total",
        "vllm:prompt_tokens_cached_total",
        "vllm:prompt_tokens_by_source_total",
        "vllm:prefix_cache_queries_total",
        "vllm:prefix_cache_hits_total",
        "vllm:num_preemptions_total",
        "vllm:http_requests_total",
        "vllm:request_success_total",
        "vllm:estimated_flops_per_gpu_total",
        "vllm:estimated_read_bytes_per_gpu_total",
        "vllm:estimated_write_bytes_per_gpu_total",
    ]
    scalars = [
        "vllm:num_requests_running",
        "vllm:num_requests_waiting",
        "vllm:kv_cache_usage_perc",
        "process_cpu_seconds_total",
        "process_resident_memory_bytes",
        "vllm:engine_sleep_state",
    ]
    counter_deltas = {}
    for name in counter_names:
        a = scalar(first, name)
        b = scalar(last, name)
        if a is not None and b is not None:
            counter_deltas[name] = {"first": a, "last": b, "delta": b - a}
    gauge_stats = {}
    for name in scalars:
        vals = [scalar(s, name) for _, s in snaps]
        vals = [v for v in vals if v is not None]
        if vals:
            gauge_stats[name] = {"min": min(vals), "max": max(vals), "mean": mean(vals), "last": vals[-1]}

    hist_cumulative = {}
    hist_interval = {}
    for label, name in hist_names.items():
        h0 = histogram(first, name)
        h1 = histogram(last, name)
        hist_cumulative[label] = summarize_hist(h1)
        hist_interval[label] = summarize_hist(diff_hist(h0, h1))

    drafts = counter_deltas.get("vllm:spec_decode_num_drafts_total", {}).get("delta", 0.0)
    draft_tokens = counter_deltas.get("vllm:spec_decode_num_draft_tokens_total", {}).get("delta", 0.0)
    accepted = counter_deltas.get("vllm:spec_decode_num_accepted_tokens_total", {}).get("delta", 0.0)
    gen = counter_deltas.get("vllm:generation_tokens_total", {}).get("delta", 0.0)
    prompt = counter_deltas.get("vllm:prompt_tokens_total", {}).get("delta", 0.0)
    spec_interval = {
        "window_s": dt,
        "drafts": drafts,
        "draft_tokens": draft_tokens,
        "accepted_tokens": accepted,
        "generation_tokens": gen,
        "prompt_tokens": prompt,
        "mean_acceptance_length": (1.0 + accepted / drafts) if drafts else None,
        "avg_draft_acceptance_rate": (accepted / draft_tokens) if draft_tokens else None,
        "accepted_throughput_tok_s": accepted / dt,
        "drafted_throughput_tok_s": draft_tokens / dt,
        "generation_throughput_tok_s": gen / dt,
        "prompt_throughput_tok_s": prompt / dt,
    }

    # Per-position live session rates from cumulative totals at the end.
    per_pos = {}
    for pos in range(3):
        a = scalar(last, "vllm:spec_decode_num_accepted_tokens_per_pos_total", f'position="{pos}"')
        d = scalar(last, "vllm:spec_decode_num_draft_tokens_per_pos_total", f'position="{pos}"')
        per_pos[str(pos)] = {
            "accepted": a,
            "drafted": d,
            "acceptance_rate": (a / d) if (a is not None and d) else None,
        }

    # Cumulative session acceptance from process start.
    session_drafts = scalar(last, "vllm:spec_decode_num_drafts_total") or 0.0
    session_draft_tokens = scalar(last, "vllm:spec_decode_num_draft_tokens_total") or 0.0
    session_accepted = scalar(last, "vllm:spec_decode_num_accepted_tokens_total") or 0.0
    session_gen = scalar(last, "vllm:generation_tokens_total") or 0.0
    session_prompt = scalar(last, "vllm:prompt_tokens_total") or 0.0
    session = {
        "drafts": session_drafts,
        "draft_tokens": session_draft_tokens,
        "accepted_tokens": session_accepted,
        "generation_tokens": session_gen,
        "prompt_tokens": session_prompt,
        "mean_acceptance_length": (1.0 + session_accepted / session_drafts) if session_drafts else None,
        "avg_draft_acceptance_rate": (session_accepted / session_draft_tokens) if session_draft_tokens else None,
        "accepted_tokens_per_generated_token": (session_accepted / session_gen) if session_gen else None,
    }

    host_rows = []
    hp = raw / "host.jsonl"
    if hp.exists():
        for line in hp.read_text().splitlines():
            if line.strip():
                host_rows.append(json.loads(line))
    host_summary: dict[str, object] = {}
    for node in sorted({str(r.get("node")) for r in host_rows if r.get("stdout")}):
        nr = [r for r in host_rows if str(r.get("node")) == node and r.get("stdout")]
        gpus = []
        loadavgs = []
        for r in nr:
            for ln in str(r["stdout"]).splitlines():
                if ln.startswith("LOADAVG "):
                    try:
                        loadavgs.append(float(ln.split()[1]))
                    except Exception:
                        pass
                elif "," in ln and ln[:4].isdigit():
                    parts = [p.strip() for p in ln.split(",")]
                    if len(parts) >= 9:
                        try:
                            gpus.append(
                                {
                                    "util_gpu": float(parts[1]) if parts[1] not in ("N/A", "[N/A]") else None,
                                    "util_mem": float(parts[2]) if parts[2] not in ("N/A", "[N/A]") else None,
                                    "power_w": float(parts[5]) if parts[5] not in ("N/A", "[N/A]") else None,
                                    "temp_c": float(parts[7]) if parts[7] not in ("N/A", "[N/A]") else None,
                                    "sm_mhz": float(parts[8]) if parts[8] not in ("N/A", "[N/A]") else None,
                                }
                            )
                        except Exception:
                            pass
        def col(key: str) -> list[float]:
            return [g[key] for g in gpus if g.get(key) is not None]
        host_summary[str(node)] = {
            "samples": len(nr),
            "gpu_util_mean": mean(col("util_gpu")) if col("util_gpu") else None,
            "gpu_util_min": min(col("util_gpu")) if col("util_gpu") else None,
            "gpu_util_max": max(col("util_gpu")) if col("util_gpu") else None,
            "power_mean": mean(col("power_w")) if col("power_w") else None,
            "temp_max": max(col("temp_c")) if col("temp_c") else None,
            "sm_mhz_mean": mean(col("sm_mhz")) if col("sm_mhz") else None,
            "loadavg_max": max(loadavgs) if loadavgs else None,
        }

    summary = {
        "capture": str(args.capture),
        "window_utc": [first_row.get("utc"), last_row.get("utc")],
        "window_s": dt,
        "snapshots": len(snaps),
        "metric_fetch_latency_s": {
            "mean": mean([r["latency_s"] for r in rows if "latency_s" in r]),
            "max": max([r["latency_s"] for r in rows if "latency_s" in r]),
        },
        "spec_interval": spec_interval,
        "spec_session": session,
        "spec_per_position_session": per_pos,
        "scalars": gauge_stats,
        "counter_deltas": counter_deltas,
        "histograms_cumulative": hist_cumulative,
        "histograms_interval": hist_interval,
        "host": host_summary,
        "notes": [
            "Passive capture only: no inference requests, no profiler attach, no drain.",
            "Cumulative histograms cover the process lifetime; interval histograms diff buckets between first and last sample.",
            "Live user traffic is uncontrolled, so intervals are observational rather than an experiment arm.",
        ],
    }
    out = args.out or (args.capture / "profile_summary.json")
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
