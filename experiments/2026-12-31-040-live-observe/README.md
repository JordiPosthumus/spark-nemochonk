# 040 — Passive live-workload observation on Ring 1

Read-only scrape of the serving `0.1.2` vLLM `/metrics` endpoint while the owner's
work was running on Ring 1. No requests were sent, no ring draining, no container
or config changes. This is observational only and is not a benchmark.

See [`REPORT.md`](REPORT.md) and `raw/live_metrics_*.json`.
