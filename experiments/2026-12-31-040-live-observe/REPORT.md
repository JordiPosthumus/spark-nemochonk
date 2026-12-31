# 040 — What the live Ring 1 workload actually looks like

**Status: passive observation, not a benchmark. Ring 1 was not drained or
modified. `0.1.2` remained the serving recipe.** Data: read-only `GET /metrics`
on `192.168.100.215:8000`, 90 s sample around `2026-12-31T16:39:33Z`–`16:40:54Z`
(`raw/live_metrics_20261231T164054Z.json`), plus three 15 s spot samples around
`16:29:32Z`–`16:30:02Z` while the owner's agent was actively generating. No
prompt or completion text was read.

## Observations

### Context length and cache behaviour

- In the 90 s sample the engine had **1 request running, 0 waiting**, KV-cache
  usage **~76%**, and **no preemptions**.
- The request sample caught a **803,361-token prompt**, of which **801,152
  tokens (99.7%) were local prefix-cache hits** — only ~2,209 prompt tokens were
  computed locally.
- Lifetime request histograms at that moment (`request_prompt_tokens`, 12
  requests, sum 9,449,986): **all 12 prompts were in the (500k, 1M] bucket**,
  mean **787k tokens**. The generation-token histogram was 12 requests / 13,712
  generated tokens (median bucket 2,000; one request 2k–5k).
- Earlier spot samples also showed high cache reuse (~75–80% of prompt tokens)
  and a ~73% KV-cache occupancy while a long request was running.

**Implication:** the production workload is **c1, ~0.8–1M-token context,
prefix-cache-heavy, with long generations**. The canonical suite's 128k
`ctx_128k` case is a lower bound on the real context length, not the ceiling.
Any candidate must be validated at least to 128k and ideally at ~1M; the
Sparse-MQA/GDP/MoE-router decode paths matter most for this traffic.

### Generation and latency

- In the active part of the sample, generation advanced **2,123 tokens in ~80 s
  (~26.5 tok/s aggregate, one stream)**, consistent with a ~1M-context c1
  stream using 0.1.2's MTP.
- Request TTFT lifetime histogram: count 13, p50 bucket 5 s, p90 bucket 40 s,
  one much larger historical outlier. E2E latency: count 12, p50 bucket 50 s,
  p90 bucket 120 s. Inter-token latency histogram: count 6,369, p50/p90/p99
  buckets 0.1 s.
- One long request completed during the window (`request_success_total` +1);
  a new long request started immediately afterward, with 803k prompt tokens.

**Implication:** for the real workload, **decode latency at ~1M context** and
**cached-prefix TTFT** dominate the user-visible experience. Speeding up
prefill kernels helps the 0.3% cache-miss portion; speeding up decode at long
context helps every token. The E3 isolation result (Sparse MQA off) is directly
relevant to that decode path.

### Draft acceptance

- 90 s sample: **1,263 accepted of 2,577 draft tokens = 49.0% acceptance**;
  **1.470 accepted tokens per draft** (1,263 accepted / 859 drafts).
- Earlier spot samples: 45.1%–47.3% acceptance; lifetime per-position acceptance
  at the end of the sample: **position 0 65.9%, position 1 40.7%, position 2
  24.2%**.
- Compare canonical benchmarks: 034 E3 canonical acceptance 2.351 mean / 53.6%
  draft acceptance; 0.1.2 A0 ~2.347 / 48.1%. The live rate (1.47 accepted per
  draft) is lower than benchmark MTP depth, and position 2 is accepted only
  ~24% of the time.

**Implication:** static `K=2` (draft depth 2) is a plausible future lever for
this exact workload: position 2 is low-yield, and shortening the verify step
could help if the per-step cost drops enough. Record this as a follow-up after
E3/S qualification; it needs a same-boot A0/B1 test with acceptance telemetry.

## Caveats

- These are live aggregates over a small number of requests; they are not a
  controlled benchmark and must not be used as a speed claim.
- Prefix cache means prompt token counts are dominated by cached tokens; cold
  prefill costs are not visible here.
- The 90 s sample included idle gaps between requests; per-request numbers above
  use the histograms and counter deltas, not wall-clock averages over gaps.
- Ring 1 was returned to the owner and no configuration was changed.
