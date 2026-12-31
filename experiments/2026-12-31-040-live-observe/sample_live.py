#!/usr/bin/env python3
"""Read-only sampling of live Ring 1 vLLM metrics while the owner uses it."""
from __future__ import annotations

import datetime as dt
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

URL = "http://192.168.100.215:8000/metrics"
OUT = Path(__file__).resolve().parent / "raw"


def fetch() -> dict:
    text = urllib.request.urlopen(URL, timeout=15).read().decode()
    values: dict[str, list[tuple[str, float]]] = {}
    for line in text.splitlines():
        if not line.startswith("vllm:") or line.startswith("#"):
            continue
        metric = line.split("{")[0].split(" ")[0].removeprefix("vllm:")
        try:
            value = float(line.rsplit(" ", 1)[1])
        except (ValueError, IndexError):
            continue
        values.setdefault(metric, []).append((line, value))
    return values


def total(snap: dict, name: str) -> float:
    return sum(v for line, v in snap.get(name, []) if not line.endswith("_created"))


def one(snap: dict, name: str) -> float | None:
    vals = snap.get(name)
    return vals[0][1] if vals else None


def delta(a: dict, b: dict, name: str) -> float:
    return total(b, name) - total(a, name)


def hist_quantile(buckets: list[tuple[str, float]], q: float) -> float | None:
    if not buckets:
        return None
    prev = 0.0
    total_count = buckets[-1][1]
    target = total_count * q
    for le, cum in buckets:
        if cum >= target:
            if le == "+Inf":
                return None
            return float(le)
    return None


def main() -> int:
    intervals = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    period = float(sys.argv[2]) if len(sys.argv) > 2 else 10.0
    snaps = []
    stamps = []
    for i in range(intervals + 1):
        try:
            snaps.append(fetch())
            stamps.append(dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))
        except Exception as exc:  # noqa: BLE001
            print(f"sample {i} failed: {exc}", file=sys.stderr)
            snaps.append(None)
            stamps.append(dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))
        if i < intervals:
            time.sleep(period)

    rows = []
    totals = {k: 0.0 for k in (
        "prompt_tokens_total", "generation_tokens_total", "prompt_tokens_cached_total",
        "request_success_total", "spec_decode_num_drafts_total",
        "spec_decode_num_draft_tokens_total", "spec_decode_num_accepted_tokens_total",
        "spec_decode_num_accepted_tokens_per_pos_total",
    )}
    for i in range(intervals):
        a, b = snaps[i], snaps[i + 1]
        if a is None or b is None:
            continue
        row = {"t": stamps[i + 1], "interval_s": period}
        for name in totals:
            d = delta(a, b, name)
            row[name] = round(d, 2)
            totals[name] += d
        row["running"] = one(b, "num_requests_running")
        row["waiting"] = one(b, "num_requests_waiting")
        row["kv_cache_perc"] = one(b, "kv_cache_usage_perc")
        rows.append(row)
        active = row["generation_tokens_total"] > 0 or row["prompt_tokens_total"] > 0
        if active:
            print(
                f"{row['t']} prompt+{row['prompt_tokens_total']:.0f} "
                f"gen+{row['generation_tokens_total']:.0f} "
                f"success+{row['request_success_total']:.0f} "
                f"run={row['running']} wait={row['waiting']} kv={row['kv_cache_perc']:.2f}",
                flush=True,
            )

    last = next((s for s in reversed(snaps) if s is not None), None)
    summary = {"rows": rows, "totals": totals}
    if last is not None:
        summary["accept_rate"] = totals["spec_decode_num_accepted_tokens_total"] / max(
            totals["spec_decode_num_draft_tokens_total"], 1
        )
        summary["accepted_per_draft"] = totals["spec_decode_num_accepted_tokens_total"] / max(
            totals["spec_decode_num_drafts_total"], 1
        )
        summary["cache_hit_fraction"] = totals["prompt_tokens_cached_total"] / max(
            totals["prompt_tokens_total"], 1
        )
        summary["generation_tokens"] = totals["generation_tokens_total"]
        # Lifetime per-position acceptance
        per_pos = {}
        for line, val in last.get("spec_decode_num_accepted_tokens_per_pos_total", []):
            pos = re.search(r'position="(\d+)"', line)
            if pos:
                per_pos[int(pos.group(1))] = val
        drafts = total(last, "spec_decode_num_drafts_total")
        summary["lifetime_per_position_acceptance"] = {
            str(k): round(v / max(drafts, 1), 3) for k, v in sorted(per_pos.items())
        }
        hist = {}
        for name in ("request_prompt_tokens", "request_generation_tokens",
                     "time_to_first_token_seconds", "inter_token_latency_seconds",
                     "e2e_request_latency_seconds", "request_time_per_output_token_seconds"):
            buckets = []
            for line, val in last.get(name + "_bucket", []):
                m = re.search(r'le="([^"]+)"', line)
                if m:
                    buckets.append((m.group(1), val))
            hist[name] = {
                "count": one(last, name + "_count"),
                "sum": one(last, name + "_sum"),
                "p50": hist_quantile(buckets, 0.50),
                "p90": hist_quantile(buckets, 0.90),
                "p99": hist_quantile(buckets, 0.99),
                "buckets": buckets,
            }
        summary["histograms"] = hist
    OUT.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    (OUT / f"live_metrics_{stamp}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("totals", json.dumps({k: round(v, 1) for k, v in totals.items()}))
    if "accept_rate" in summary:
        print(
            f"accept_rate={summary['accept_rate']:.3f} "
            f"accepted_per_draft={summary['accepted_per_draft']:.3f} "
            f"cache_hit={summary['cache_hit_fraction']:.3f}"
        )
        print("lifetime_per_position_acceptance", summary["lifetime_per_position_acceptance"])
        for name, h in summary["histograms"].items():
            print(f"{name}: count={h['count']} p50={h['p50']} p90={h['p90']} p99={h['p99']} sum={h['sum']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
