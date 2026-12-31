#!/usr/bin/env python3
"""Summarize canonical bin/spark bench manifests for the overnight arms."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("manifests", nargs="+", type=Path)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    rows = []
    for p in args.manifests:
        d = json.loads(p.read_text())
        for r in d.get("results", []):
            rows.append(
                {
                    "label": d.get("label", p.stem),
                    "case": r["id"],
                    "c": r.get("concurrency"),
                    "wall_s": r.get("wall_seconds"),
                    "ttft_ms": r.get("ttft_ms_median"),
                    "agg_tps": r.get("output_tok_per_s"),
                    "stream_tps": r.get("per_stream_decode_tok_per_s_median"),
                    "prompt_tokens": r.get("prompt_tokens"),
                    "completion_tokens": r.get("completion_tokens"),
                    "gates": len(d.get("gates", [])),
                }
            )
    if args.json:
        print(json.dumps(rows, indent=2))
        return 0
    hdr = f"{'label':34} {'case':16} {'c':>2} {'wall_s':>8} {'ttft_ms':>10} {'agg_tps':>9} {'stream_tps':>10} {'prompt':>7} {'compl':>6}"
    print(hdr)
    print("-" * len(hdr))
    for row in rows:
        print(
            f"{row['label'][:34]:34} {row['case']:16} {row['c']:2} "
            f"{row['wall_s'] or 0:8.2f} {row['ttft_ms'] or 0:10.1f} "
            f"{row['agg_tps'] or 0:9.2f} {row['stream_tps'] or 0:10.2f} "
            f"{row['prompt_tokens'] or 0:7} {row['completion_tokens'] or 0:6}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
