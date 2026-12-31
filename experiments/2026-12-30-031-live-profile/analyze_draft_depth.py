#!/usr/bin/env python3
"""Estimate the K=3 vs K=2 MTP draft-depth break-even from passive Ring 1 logs.

The logs report per-position acceptance rates for the production K=3 c1
configuration.  For a batch that runs K drafts, the expected tokens produced
per verification step is `1 + sum(p_i)`, so dropping the third draft changes
expected accepted tokens from `1 + p0 + p1 + p2` to `1 + p0 + p1`.

Writing `T3` and `T2` for the wall time of one K=3 / K=2 step, K=2 improves
accepted throughput iff `T2 / T3 < (1 + p0 + p1 + p2) / (1 + p0 + p1)`.
This script reports that ratio across the rolling live log and the implied
throughput gain at hypothetical step-time ratios.  The step-time ratio is NOT
measured here; it must come from a drained hardware A/B arm.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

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
    return s[min(len(s) - 1, max(0, round(p * (len(s) - 1))))]


def stats(vals: list[float]) -> dict[str, float | None]:
    if not vals:
        return {}
    return {
        "n": len(vals),
        "p10": q(vals, 0.10),
        "p25": q(vals, 0.25),
        "median": statistics.median(vals),
        "mean": statistics.mean(vals),
        "p75": q(vals, 0.75),
        "p90": q(vals, 0.90),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("log", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    samples: list[dict[str, float]] = []
    for line in args.log.read_text(encoding="utf-8", errors="replace").splitlines():
        m = SPEC_RE.search(line)
        if not m:
            continue
        ts, mean_s, atps_s, dtps_s, acc_s, draft_s, ver_s, p0_s, p1_s, p2_s, rate_s = m.groups()
        mean = float(mean_s)
        acc = int(acc_s)
        drafted = int(draft_s)
        atps = float(atps_s)
        p0, p1, p2 = float(p0_s), float(p1_s), float(p2_s)
        if drafted <= 0 or acc <= 0 or mean <= 1.0 or atps <= 0:
            continue
        steps = acc / (mean - 1.0)
        if steps <= 0:
            continue
        k = drafted / steps
        if abs(k - 3.0) > 0.25:
            # Only K=3 samples establish the observed c1 baseline.
            continue
        k3 = 1.0 + p0 + p1 + p2
        k2 = 1.0 + p0 + p1
        if k2 <= 0:
            continue
        samples.append(
            {
                "ts": ts,
                "mean_acceptance": mean,
                "accepted_tps": float(atps_s),
                "drafted_tps": float(dtps_s),
                "accepted_tokens": acc,
                "pos0": p0,
                "pos1": p1,
                "pos2": p2,
                "steps_est": steps,
                # accepted_tps is accepted tokens / logging interval, so this
                # avoids assuming the interval is exactly 10.000 s.
                "step_s_est": (acc / steps) / atps,
                "k3_tokens_per_step": k3,
                "k2_tokens_per_step": k2,
                "k2_breakeven_t_ratio": k3 / k2,
            }
        )

    if not samples:
        raise SystemExit("no active K=3 SpecDecoding samples found")

    ratios = [s["k2_breakeven_t_ratio"] for s in samples]
    step_s = [s["step_s_est"] for s in samples]
    low = [s for s in samples if s["mean_acceptance"] < 2.25]
    high = [s for s in samples if s["mean_acceptance"] >= 2.25]

    thresholds: list[dict[str, float]] = []
    for t_ratio in (0.80, 0.85, 0.88, 0.90, 0.92, 0.94, 0.96, 0.98, 1.0):
        winners = [s for s in samples if s["k2_breakeven_t_ratio"] > t_ratio]
        # Throughput gain of K2 over K3 if T2/T3 == t_ratio:
        #   ((k2 / k3) / t_ratio) - 1, evaluated per sample and averaged.
        gains = [
            (s["k2_tokens_per_step"] / s["k3_tokens_per_step"]) / t_ratio - 1.0
            for s in samples
        ]
        thresholds.append(
            {
                "assumed_T2_over_T3": t_ratio,
                "samples_where_K2_wins": len(winners),
                "fraction_where_K2_wins": len(winners) / len(samples),
                "mean_throughput_gain_vs_K3": statistics.mean(gains),
                "median_throughput_gain_vs_K3": statistics.median(gains),
            }
        )

    out = {
        "source_log": str(args.log),
        "scope": "passive Ring 1 0.1.2 K=3 samples; uncontrolled live traffic",
        "method": {
            "tokens_per_K3_step": "1 + p0 + p1 + p2",
            "tokens_per_K2_step": "1 + p0 + p1",
            "K2_wins_condition": "T2/T3 < (1+p0+p1+p2)/(1+p0+p1)",
            "step_time_estimate": "10 s / (accepted / (mean_acceptance - 1))",
            "caveat": "T2/T3 is not measured by passive logs; use a drained hardware A/B arm.",
        },
        "samples": len(samples),
        "mean_acceptance_weighted": (
            1.0
            + sum(s["accepted_tokens"] for s in samples) / sum(s["steps_est"] for s in samples)
        ),
        "step_s_est": stats(step_s),
        "k2_breakeven_t_ratio": stats(ratios),
        "low_acceptance_lt_2_25": {
            "samples": len(low),
            "median_breakeven_t_ratio": statistics.median(
                s["k2_breakeven_t_ratio"] for s in low
            )
            if low
            else None,
        },
        "high_acceptance_ge_2_25": {
            "samples": len(high),
            "median_breakeven_t_ratio": statistics.median(
                s["k2_breakeven_t_ratio"] for s in high
            )
            if high
            else None,
        },
        "assumed_step_time_ratios": thresholds,
        "notes": [
            "K3/K2 expected accepted tokens use the log's per-position acceptance rates.",
            "Per-position acceptance is treated as accepted drafts at that position divided by draft steps.",
            "The actual K2 step time and acceptance are not observed here; acceptance may also change with depth.",
            "This analysis supports a ring A/B arm, not a speed claim.",
        ],
    }

    text = json.dumps(out, indent=2)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
