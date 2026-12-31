#!/usr/bin/env python3
"""Parse vLLM engine + SpecDecoding rolling log lines into a live-workload profile."""

from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import Counter
from pathlib import Path

ENG_RE = re.compile(
    r"INFO (\d\d-\d\d \d\d:\d\d:\d\d).*?Avg prompt throughput: ([\d.]+) tokens/s, "
    r"Avg generation throughput: ([\d.]+) tokens/s, Running: (\d+) reqs, Waiting: (\d+) reqs, "
    r"Finished: (\d+) reqs, GPU KV cache usage: ([\d.]+)%, Prefix cache hit rate: ([\d.]+)%"
)
SPEC_RE = re.compile(
    r"INFO (\d\d-\d\d \d\d:\d\d:\d\d).*?Mean acceptance length: ([\d.]+), "
    r"Accepted throughput: ([\d.]+) tokens/s, Drafted throughput: ([\d.]+) tokens/s, "
    r"Accepted: (\d+) tokens, Drafted: (\d+) tokens, Verified: (\d+) tokens, "
    r"Per-position acceptance rate: ([\d.]+), ([\d.]+), ([\d.]+), Avg Draft acceptance rate: ([\d.]+)%"
)


def q(vals: list[float], p: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, round(p * (len(s) - 1))))
    return s[idx]


def stats(vals: list[float]) -> dict[str, float | None]:
    if not vals:
        return {}
    return {
        "n": len(vals),
        "min": min(vals),
        "p10": q(vals, 0.10),
        "p25": q(vals, 0.25),
        "median": statistics.median(vals),
        "mean": statistics.mean(vals),
        "p75": q(vals, 0.75),
        "p90": q(vals, 0.90),
        "p99": q(vals, 0.99),
        "max": max(vals),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("log", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    eng = []
    spec = []
    for line in args.log.read_text(encoding="utf-8", errors="replace").splitlines():
        m = ENG_RE.search(line)
        if m:
            ts, ptps, gtps, running, waiting, finished, kv, cache = m.groups()
            eng.append(
                {
                    "ts": ts,
                    "prompt_tps": float(ptps),
                    "gen_tps": float(gtps),
                    "running": int(running),
                    "waiting": int(waiting),
                    "finished": int(finished),
                    "kv_pct": float(kv),
                    "cache_pct": float(cache),
                }
            )
            continue
        m = SPEC_RE.search(line)
        if m:
            ts, mean_acc, acc_tps, draft_tps, accepted, drafted, verified, p0, p1, p2, rate = m.groups()
            spec.append(
                {
                    "ts": ts,
                    "mean_acceptance": float(mean_acc),
                    "accepted_tps": float(acc_tps),
                    "drafted_tps": float(draft_tps),
                    "accepted": int(accepted),
                    "drafted": int(drafted),
                    "verified": int(verified),
                    "pos0": float(p0),
                    "pos1": float(p1),
                    "pos2": float(p2),
                    "draft_acceptance_pct": float(rate),
                }
            )
    spec_active = [s for s in spec if s["drafted"] > 0]
    # Each spec line gives accepted draft tokens and mean acceptance length
    # (1 + accepted / draft_steps). Recover the number of draft steps so the
    # per-line 10 s samples can be pooled without over-weighting high-step
    # batches.
    for s in spec_active:
        denom = s["mean_acceptance"] - 1.0
        if denom > 1e-9 and s["accepted"] > 0:
            s["steps_est"] = s["accepted"] / denom
        else:
            # Fallback: all lines in this deployment draft 2-3 tokens per step;
            # use 3 for a conservative step-count estimate when accepted == 0.
            s["steps_est"] = s["drafted"] / 3.0
    eng_active = [e for e in eng if e["running"] > 0 or e["gen_tps"] > 0 or e["prompt_tps"] > 0]
    eng_running = [e for e in eng if e["running"] > 0]
    totals = {
        "engine_lines": len(eng),
        "spec_lines": len(spec),
        "spec_lines_with_drafts": len(spec_active),
        "engine_lines_running": len(eng_running),
        "finished_requests_sum": sum(e["finished"] for e in eng),
        "accepted_tokens_sum": sum(s["accepted"] for s in spec_active),
        "drafted_tokens_sum": sum(s["drafted"] for s in spec_active),
        "accepted_tps_weighted": (
            sum(s["accepted"] for s in spec_active) / (10.0 * len(spec_active)) if spec_active else None
        ),
        "drafted_tps_weighted": (
            sum(s["drafted"] for s in spec_active) / (10.0 * len(spec_active)) if spec_active else None
        ),
        "draft_steps_est_sum": sum(s["steps_est"] for s in spec_active),
        "mean_acceptance_weighted": (
            1.0 + sum(s["accepted"] for s in spec_active) / sum(s["steps_est"] for s in spec_active)
            if spec_active and sum(s["steps_est"] for s in spec_active)
            else None
        ),
        "draft_acceptance_rate_weighted": (
            sum(s["accepted"] for s in spec_active) / sum(s["drafted"] for s in spec_active)
            if spec_active
            else None
        ),
    }
    # Per-position weighted acceptance across all sampled draft tokens.
    per_pos = {}
    total_steps = sum(s["steps_est"] for s in spec_active)
    for i in range(3):
        key = f"pos{i}"
        acc_est = sum(s[key] * s["steps_est"] for s in spec_active)
        per_pos[str(i)] = {"approx_accepted": acc_est, "acceptance_rate": (acc_est / total_steps) if total_steps else None}

    # Phase buckets by per-10s mean acceptance length.
    phase_edges = [(0.0, 2.25), (2.25, 2.75), (2.75, 3.25), (3.25, 99.0)]
    phases = {}
    for lo, hi in phase_edges:
        bucket = [s for s in spec_active if lo <= s["mean_acceptance"] < hi]
        if not bucket:
            continue
        phases[f"{lo:g}-{hi:g}"] = {
            "samples_10s": len(bucket),
            "accepted_tps_mean": statistics.mean(s["accepted_tps"] for s in bucket),
            "drafted_tps_mean": statistics.mean(s["drafted_tps"] for s in bucket),
            "mean_acceptance_mean": statistics.mean(s["mean_acceptance"] for s in bucket),
            "draft_acceptance_pct_mean": statistics.mean(s["draft_acceptance_pct"] for s in bucket),
        }

    # Bucket generation throughput and acceptance by 10s samples to show user-visible variance.
    gen_buckets = [0, 10, 20, 30, 40, 50, 1e9]
    gen_hist = Counter()
    for s in spec_active:
        for lo, hi in zip(gen_buckets, gen_buckets[1:]):
            if lo <= s["accepted_tps"] < hi:
                gen_hist[f"{lo:g}-{hi:g}"] += 1
                break

    out = {
        "log": str(args.log),
        "first_ts": (eng[0]["ts"] if eng else None),
        "last_ts": (eng[-1]["ts"] if eng else None),
        "totals": totals,
        "poll_interval_note": "vLLM prints these metrics approximately every 10 s; gaps are idle/no-metric periods and are not imputed.",
        "engine": {
            "running_reqs": stats([e["running"] for e in eng]),
            "waiting_reqs": stats([e["waiting"] for e in eng]),
            "gen_tps_running": stats([e["gen_tps"] for e in eng_running]),
            "prompt_tps_active": stats([e["prompt_tps"] for e in eng if e["prompt_tps"] > 0]),
            "kv_pct_running": stats([e["kv_pct"] for e in eng_running]),
            "prefix_cache_pct": stats([e["cache_pct"] for e in eng]),
        },
        "spec": {
            "mean_acceptance": stats([s["mean_acceptance"] for s in spec_active]),
            "draft_acceptance_pct": stats([s["draft_acceptance_pct"] for s in spec_active]),
            "accepted_tps": stats([s["accepted_tps"] for s in spec_active]),
            "drafted_tps": stats([s["drafted_tps"] for s in spec_active]),
            "pos0_rate": stats([s["pos0"] for s in spec_active]),
            "pos1_rate": stats([s["pos1"] for s in spec_active]),
            "pos2_rate": stats([s["pos2"] for s in spec_active]),
            "per_position_weighted": per_pos,
            "phase_buckets": phases,
            "accepted_tps_hist_10s_samples": dict(gen_hist),
        },
        "notes": [
            "Observed live Ring 1 traffic only; user workload is uncontrolled and may change minute to minute.",
            "Each SpecDecoding line is a ~10 s aggregate; weighted totals pool draft tokens across lines.",
            "These logs contain no prompt content and no client identifiers.",
        ],
    }
    text = json.dumps(out, indent=2)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
