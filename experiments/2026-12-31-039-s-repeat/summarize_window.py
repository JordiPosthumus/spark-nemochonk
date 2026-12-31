#!/usr/bin/env python3
"""Render a compact A0/R3/arm table from 035 manifests (screen or qualification)."""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

RAW = Path(__file__).resolve().parent / "raw"
CASE_ORDER = ["decode_short", "prefill_8k", "ctx_32k", "ctx_128k",
              "sampled_c1", "sampled_c4", "sampled_c8", "sampled_c16",
              "c1_ctx32k", "c1_ctx128k", "c2_ctx8k", "c3_ctx8k", "c4_ctx8k",
              "c5_ctx8k", "c4_decode_short", "c5_decode_short"]


def load_arm(label_prefix: str) -> dict | None:
    for path in sorted(glob.glob(str(RAW / "manifests" / "*.json"))):
        try:
            data = json.load(open(path))
        except Exception:
            continue
        label = str(data.get("label", ""))
        if label.startswith(label_prefix) and data.get("results") and not data.get("aborted_reason"):
            # latest matching run
            return data
    return None


def main() -> int:
    wanted = sys.argv[1:] or ["A0-ref-035", "R3-035"]
    arms = {}
    for prefix in wanted:
        data = load_arm(prefix)
        if data:
            arms[prefix] = {r["id"]: r for r in data["results"]}
    if not arms:
        print("no complete manifests found")
        return 1
    ref = arms.get(wanted[0], next(iter(arms.values())))
    cases = [c for c in CASE_ORDER if any(c in d for d in arms.values())]
    print("| Case | " + " | ".join(wanted) + " | best vs " + wanted[0] + " |")
    print("|---|" + "---:|" * len(wanted) + "---|")
    for case in cases:
        vals = []
        for prefix in wanted:
            r = arms.get(prefix, {}).get(case)
            vals.append(f"{r['output_tok_per_s']:.2f}" if r else "—")
        base = arms.get(wanted[0], {}).get(case, {}).get("output_tok_per_s")
        best = None
        for prefix in wanted[1:]:
            r = arms.get(prefix, {}).get(case)
            if r and base:
                pct = (r["output_tok_per_s"] / base - 1) * 100
                if best is None or pct > best[1]:
                    best = (prefix, pct)
        delta = f"{best[0]} {best[1]:+.2f}%" if best else "—"
        print("| " + case + " | " + " | ".join(vals) + " | " + delta + " |")
    print()
    print("TTFT ms median:")
    print("| Case | " + " | ".join(wanted) + " |")
    print("|---|" + "---:|" * len(wanted))
    for case in cases:
        vals = []
        for prefix in wanted:
            r = arms.get(prefix, {}).get(case)
            vals.append(f"{r['ttft_ms_median']:.0f}" if r and r.get("ttft_ms_median") is not None else "—")
        print("| " + case + " | " + " | ".join(vals) + " |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
