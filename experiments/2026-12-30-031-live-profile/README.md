# 0.1.2 live Ring 1 passive profile (2026-12-30)

**Scope:** passive observation of the production `spark-nemochonk 0.1.2` Ring 1 while the user was actively using it. No inference requests were sent, no profiler was attached, no drain/restart/config change was performed, and no prompt or client content was recorded.

## 1. Why this capture

Synthetic suite numbers are not the live workload. This capture establishes what a real user session looks like before the next optimization round: concurrency, context length, prefix-cache reuse, MTP acceptance, latency distribution, and host clock/thermal state. It also gives a live baseline against which candidate `bb8c70f` can be compared once a free ring window is available.

- Ring 1 model: `NemoChonkFlash`, image `spark-nemochonk:0.1.2` (running ~4 h at capture).
- Capture 1 (`capture-1819`): 2026-12-30 22:21:40–22:24:35 UTC, 175 s, 34 snapshots.
- Capture 2 (`capture-1826`): 2026-12-30 22:26:09–22:27:38 UTC, 90 s, 76 snapshots.
- Rolling log window: 2026-12-30 17:58:24–22:28:55 UTC (container lifetime available in logs).
- Raw artifacts and scripts are in this directory; `capture-*/profile_summary.json` and `rolling_log_summary.json` contain the machine-readable summaries.

## 2. Headline findings

### Real usage is long-context, mostly single-stream

| Observed workload (rolling logs) | Value |
|---|---:|
| Completed requests in rolling window | 132 |
| Engine metric samples (`~10 s`) | 504 |
| Spec-decode metric samples (`~10 s`) | 462 |
| Running requests, median / p90 / p99 / max | 1 / 1 / 8 / 16 |
| Waiting requests, median / p99 / max | 0 / 0 / 8 |
| Prompt tokens/request, median / mean / p90 / p99 | 640k / 484k / 928k / 993k |
| Generation tokens/request, median / mean / p90 / p99 | 717 / 998 / 2,738 / 9,300 |
| KV cache usage while running, median / p90 / max | 67.2% / 78.1% / 79.4% |
| Prefix-cache hit rate, median / p90 | 97.5% / 98.4% |

Across the 504 engine samples, concurrency was: `running=1` 83.7%, idle 14.1%, `running=2` 0.2%, `running=4–5` 0.4%, `running>5` 1.6%. In the 175 s capture, prompt-token delta was 832,987 of which 832,832 were cached (99.98%), while one request was active almost the entire window (`num_requests_running` mean 0.97). This is a long-context interactive/agent-style workload currently dominated by `c=1`, with occasional bursts; admission to StarGate is expected to add real `c=2–5` traffic, so the target range is **c1 first, then c2–c5** and not `c=16`.

### End-to-end live latency and throughput (cumulative since process start, n=128 requests in capture 2)

| Metric | Mean | p50 | p90 | p99 |
|---|---:|---:|---:|---:|
| TTFT | 11.36 s | 4.77 s | 16.7 s | 74.2 s |
| Prefill time | 9.55 s | 2.39 s | 13.5 s | 103.2 s |
| Decode time | 37.8 s | 27.2 s | 79.4 s | 228.8 s |
| End-to-end request latency | 49.2 s | 35.0 s | 94.5 s | 412.8 s |
| Queue time | 0.83 s | 0.18 s | 3.0 s | 12.9 s |
| Inter-step interval (spec decode) | 92.2 ms | 88.9 ms | 114.5 ms | 195.3 ms |

`vllm:inter_token_latency_seconds` is emitted per speculative-decode engine iteration (its count matches draft steps), not per generated token. With mean acceptance ~2.4, that is roughly 36–38 ms per generated token in this session.

### MTP acceptance is healthy but highly phase-dependent

Rolling logs (462 ten-second samples, weighted by estimated draft steps):

| Metric | Value |
|---|---:|
| Mean acceptance length (weighted) | 2.47 |
| Draft acceptance rate (weighted) | 49.5% |
| Per-position acceptance, position 0 / 1 / 2 | 70.5% / 47.2% / 31.1% |
| Per-sample mean acceptance p10 / median / p90 | 1.84 / 2.28 / 3.52 |
| Accepted throughput, median / mean / p90 | 13.6 / 15.5 / 28.5 tok/s |
| Generation throughput while running, median / p90 / max | 24.9 / 41.3 / 211.7 tok/s |

Acceptance divides into distinct real-workload phases:

| Per-10 s mean acceptance | 10 s samples | Mean accepted tok/s | Mean draft rate |
|---|---:|---:|---:|
| < 2.25 | 225 (48.7%) | 11.38 | 33.0% |
| 2.25–2.75 | 81 (17.5%) | 15.60 | 49.5% |
| 2.75–3.25 | 60 (13.0%) | 19.55 | 66.4% |
| > 3.25 | 96 (20.8%) | 22.53 | 83.4% |

Almost half of the active 10-second samples run in a low-acceptance regime (<2.25) with only ~11.4 accepted tok/s, while the top fifth run at ~22.5 accepted tok/s. This variance is a property of the real request mix; optimizing only one synthetic case would miss half of the observed active time. It also shows why acceptance telemetry is a first-class performance metric here.

### Adaptive MTP depth: passive K=3 vs K=2 break-even

Ring 1's `0.1.2` baseline runs `K=3` (`num_speculative_tokens_per_batch_size=[[1,2,3],[3,64,2]]`) and disables the candidate's earned-depth policy. The rolling log gives a direct first-order check of whether shorter `K=2` steps can pay for their lower token yield. For the `K=3` per-position acceptance rates `p0, p1, p2`, expected accepted tokens per step are `1+p0+p1+p2`; if the third draft is omitted they are `1+p0+p1`. Writing `T3` and `T2` for the wall time of a `K=3`/`K=2` step, `K=2` improves accepted throughput iff:

```text
T2 / T3 < (1 + p0 + p1 + p2) / (1 + p0 + p1)
```

[`analyze_draft_depth.py`](analyze_draft_depth.py) applies this to every active `K=3` sample in the rolling log (457 samples; `K=2` samples rejected by the `drafted/steps` check). The machine-readable result is [`earned_depth_analysis.json`](earned_depth_analysis.json).

| Passive quantity | Value |
|---|---:|
| `K=3` samples | 457 |
| Weighted mean acceptance length | 2.475 |
| Median estimated step interval | 83.2 ms |
| Break-even `T2/T3`, p10 / p25 / median / p75 / p90 | 1.050 / 1.069 / **1.103** / 1.195 / 1.244 |
| Low-acceptance phase (<2.25), median break-even (223 samples) | 1.068 |
| High-acceptance phase (>=2.25), median break-even (234 samples) | 1.195 |

Thus a `K=2` step only has to be roughly 5–10% cheaper than `K=3` at the median sample to break even; in the low-acceptance half the median threshold is ~6.8%, while the high-acceptance half needs ~19.5%. At an assumed `T2/T3=0.85`, all 457 samples would favor `K=2` on accepted tokens per step, with a median +6.7% (`mean +4.5%`). At `T2/T3=0.90` the median is only +0.8% and the mean is −1.3%, so the outcome is sensitive to the real step-time ratio. The default earned-depth policy targets exactly the useful split: it keeps `K=3` only after two consecutive full-block acceptances for up to two concurrent requests, and drops to `K=2` otherwise.

**This is not a measured speedup.** The passive logs do not measure `T2`, `K=2` acceptance, or the policy's state distribution. They establish that a drained A/B arm is worth running; only that arm can measure `T2/T3` and end-to-end accepted throughput. Shortening the draft block changes only the proposal length, not target verification math or `0-ULP` rejection sampling, but it still requires the normal qualitative/correctness gates. The runbook below specifies the arm and the `G_mega` capture-plan checks.

**Comparison with candidate `e7261bf`:** the disqualified candidate showed mean acceptance 1.00–1.06 during the full suite and 0–1.9% average draft rate, with decode_short collapsing to 9.51 tok/s. Live `0.1.2` is at weighted mean acceptance 2.47 and median accepted throughput 13.6 tok/s on real traffic. That gap is consistent with the captured-MTP correctness bugs fixed in `bb8c70f`; the live baseline is the recovery target.

### Host state

In both captures, all three ranks reported ~96% GPU utilization in almost every sample (mean ~90%, with one 0% sample at a request boundary), SM clocks 2,171–2,190 MHz, temperatures 50–55 °C, and host load averages ~2 on workers and ~4.8 on the head. No thermal or clock throttling is visible. GPU power telemetry read ~22–26 W (the GB10 `power.limit`/`memory.used` fields are `[N/A]` in `nvidia-smi`, so power is not a reliable bottleneck indicator here). The GPU is busy during the active request; the question the trace must answer is *which kernels and gaps make up the ~85 ms step and the long TTFT*.

### Round-4 passive memory headroom

The original passive collector recorded GPU and host load but not the `/proc/meminfo`
fields behind the rank-0 guard kill. Round 4 adds a read-only `MemTotal`, `MemFree`,
`MemAvailable`, `Buffers`, `Cached`, `Shmem`, `SReclaimable`, `SUnreclaim`,
`AnonPages` and `Mapped` sample over the existing SSH command. The manifest records
the configured `kill_gib`/`warn_gib` thresholds (best effort; legacy captures remain
parseable). `analyze_passive.py` reports per-node `memory` minima, per-sample
`available_gib_by_sample`, and the minimum headroom above the configured kill and
warning lines.

A single **read-only, 12-second** sample at 00:23:43 UTC (while one request was
active; not a trend) observed:

| Rank | MemAvailable | MemFree | Cached | Shmem | Min headroom over 2 GiB kill |
|---|---:|---:|---:|---:|---:|
| head (Spark6-lan) | 4.680 GiB | 3.207 GiB | 3.147 GiB | 1.277 GiB | 2.680 GiB |
| Spark4 | 7.300 GiB | 3.520 GiB | 3.990 GiB | 0.793 GiB | 5.300 GiB |
| Spark5 | 7.363 GiB | 2.800 GiB | 5.665 GiB | 0.901 GiB | 5.363 GiB |

No rank was near the 3 GiB warning or 2 GiB kill line in that sample. This does not
explain the incident's two-second drawdown: the collector still lacks the brief's
high-frequency PSI/cgroup/pinned-memory history, process breakdown and gateway
correlation, and no guard behavior was changed. The instrumented capture and its
four offline tests are tracked with the round-4 loader and decode changes in
[`ROUND4_SAFETY_AND_AUDIT_NOTES.md`](ROUND4_SAFETY_AND_AUDIT_NOTES.md).

## 3. What passive telemetry can and cannot tell us

**Can show:** real request mix, concurrency, context length, prefix-cache dependence, TTFT/decode/e2e latency distributions, MTP acceptance and its variance, throughput phases, and whether clocks/temperature are healthy.

**Cannot show:** target-forward vs draft-prefill vs each MTP step vs verify vs lm_head/sampling time, per-kernel attribution, CPU launch gaps, communication time, or kernel occupancy/stall/bandwidth limits. Those require `torch.profiler`/CUPTI or Nsight Systems and, for counters, Nsight Compute. The passive numbers are therefore the baseline and prioritization input, not a kernel profile.

## 4. Concrete next steps

1. **Profile the real phases in a free window.** Use the exact procedure in [PROFILE_RUNBOOK.md](PROFILE_RUNBOOK.md). Start with `torch.profiler` via vLLM’s native `/start_profile` / `/stop_profile` controls (`--profiler-config.profiler=torch`), fixed `delay_iterations`/`max_iterations`, and the same controlled prompt for `0.1.2` and `bb8c70f`. The first traces should cover:
   - a long-context single-stream decode window (including one low-acceptance prompt class and one high-acceptance prompt class, without recording user content);
   - a cold 64k/128k prefill for TTFT attribution.
   - a `c4` and `c5` long-context decode window to check whether the c1 findings scale to the future admitted traffic.
2. **Rank kernels and gaps from the trace** with `analyze_torch_trace.py`; then use `ncu` only on top kernels via a standalone harness. Host `nsys` 2025.3.2 and `ncu` 2025.3.1 are present on the head node; container/permission/SM121 behavior still needs verification in the free window.
3. **Then pick the optimization target from evidence.** Expected candidates, to be confirmed rather than assumed:
   - if target decode kernels dominate: DSA sparse attention / MoE / lm_head path;
   - if draft MTP steps dominate: MTP depth and draft-kernel cost, especially in the <2.25 acceptance phase;
   - if gaps dominate: graph coverage/CPU launch overhead or prefill graph dispatch;
   - if TTFT is dominated by cold prefill: chunked-prefill/indexer/prefill kernels.
4. **Validate `bb8c70f` first.** The MTP acceptance recovery is still the highest-value ring experiment; the live baseline says success should show weighted acceptance moving back toward ~2.4 and accepted throughput toward the 13–28 tok/s range, with decode speed recovering from the −65–70% deficit. Do not tune further kernels against the broken `e7261bf` arm.
5. **Use the new c1–c5 diagnostic suite** in [`config/suites/c1to5-longctx.json`](../../config/suites/c1to5-longctx.json) when a ring window allows a concurrency sweep. It adds c2/c3/c5 and long-context cases that `tp3-triangle` does not cover; qualification remains on `tp3-triangle`.

## 5. Limits

- Traffic is uncontrolled; the user’s prompts and arrival pattern can change minute to minute. The 10 s log buckets are observational, not an experiment arm.
- Deltas across idle gaps are not imputed; `finish` counts and log line presence depend on vLLM’s periodic logging.
- Histogram quantiles are interpolated from Prometheus buckets; the inter-step latency is not per-generated-token latency.
- `nvidia-smi` utilization is a coarse, ~1 s sampled counter; it cannot resolve sub-millisecond launch gaps.
- No claims are made about kernel causes until a trace is captured.

## 6. Files

- `collect_passive.py` — read-only GET `/health`, GET `/metrics`, and `nvidia-smi`/`/proc/loadavg` sampler; no inference or profiler attach.
- `analyze_passive.py` — Prometheus + host telemetry summary, including passive per-rank memory headroom.
- `analyze_logs.py` — rolling vLLM engine/SpecDecoding log summary.
- `analyze_draft_depth.py` / `earned_depth_analysis.json` — passive `K=3` vs `K=2` break-even analysis; no measured `T2/T3`.
- `make_profile_config.py` — generates an ignored `config/cluster-profile.local.json` with `--profiler-config` for a future drained window; canonical config untouched.
- `analyze_torch_trace.py` — torch/Chrome trace kernel-time and GPU busy/gap summarizer; tested on a prior PyTorch trace.
- `capture-1819/`, `capture-1826/` — manifests, summaries, metrics/host JSONL, filtered logs.
- Per-sample Prometheus snapshots are stored compressed as `capture-*/raw/metrics_*.prom.gz`; `analyze_passive.py` reads them directly.
- `rolling_log_summary.json` — rolling 4.5 h summary.
- `PROFILE_RUNBOOK.md` — exact free-window procedure and guardrails.
- `ROUND4_SAFETY_AND_AUDIT_NOTES.md` — round-4 memory visibility, loader fallback fix, decode host cleanups and the prefill/regression audits.
- `FEEDBACK_TO_BRIEF_AUTHOR.md` — proposed response to the author of the external review brief, with confirmed points, corrections and open questions.

*No ring changes, restarts, drains, inference requests, or profiler attachments were performed for this report.*
