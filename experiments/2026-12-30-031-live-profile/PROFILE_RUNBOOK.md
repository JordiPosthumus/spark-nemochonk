# Free-window profiling runbook — 0.1.2 vs candidate `9ee932a` (+ round-4 safety fixes)

**Do not run this while Ring 1 is serving a user.** It requires stopping/draining the ring, which is a separate, explicitly approved window. Passive capture (`collect_passive.py`) is safe during live use; everything below that restarts or profiles is not.

## 0. Decide what the trace must answer

From the passive baseline ([README.md](README.md)), the first trace should separate (target range: **c1 primary, c2–c5 admitted concurrency**; c16 is not a priority):

1. **Decode step budget:** target forward vs draft prefill vs each MTP step vs verification vs lm_head/sampling vs communication vs CPU launch gaps, for `c=1` long-context decode.
2. **TTFT budget:** cold-prompt prefill kernels (indexer, attention, MoE, GDP, logits) on a 32k/64k/128k prompt.
3. **Acceptance-phase effect:** same engine path in a low-acceptance (<2.25) vs high-acceptance (>3.25) generation phase, if reproducible with non-user prompts.
4. **Candidate vs reference:** same request shapes and same session settings on `0.1.2` (`fe74a61`) and the repaired candidate (MTP root-cause fixes through `bb8c70f`, pruned captures in `af1c719`, metadata dedup in `9690926`, capture-miss diagnostics in `9ee932a`, plus round-4 host/loader changes).

Use only synthetic/controlled prompts for traces. Do not capture or commit user prompt content.

## 1. Passive capture (allowed now; no restart)

```bash
cd /Users/jordiposthumus/SparkSetup/nemochonk-lanes/wave12-031-consolidated
/Users/jordiposthumus/SparkSetup/.m3-test-venv/bin/python \
  experiments/2026-12-30-031-live-profile/collect_passive.py \
  --duration 180 --interval 5 --ssh-interval 10 \
  --out experiments/2026-12-30-031-live-profile/capture-<stamp>
python3 experiments/2026-12-30-031-live-profile/analyze_passive.py \
  experiments/2026-12-30-031-live-profile/capture-<stamp>
```

This only does GET `/health`, GET `/metrics`, and read-only `nvidia-smi`/`/proc/loadavg`/`/proc/meminfo` via SSH. It sends no inference requests. The analyzer reports per-rank `MemAvailable` minima and headroom above the configured warning/kill lines when the capture includes `/proc/meminfo`.

## 2. Prepare the profiled server (offline; before draining)

1. Build/load the candidate image from the current repaired commit on all ranks (confirm image IDs; the TMA mbarrier fence in `bb8c70f` changes CUDA source). For the reference arm, keep `0.1.2` (`fe74a61`). Do not build on a node while its ring is serving.
2. Generate an ignored profile config from the arm's canonical config. The canonical `config/cluster.json` stays untouched:

```bash
cd /Users/jordiposthumus/SparkSetup/nemochonk-lanes/wave12-031-consolidated
python3 experiments/2026-12-30-031-live-profile/make_profile_config.py \
  --base config/cluster.json \
  --out config/cluster-profile.local.json \
  --profile-dir /cache/profiles/031-9690926
/Users/jordiposthumus/SparkSetup/.m3-test-venv/bin/python \
  bin/spark --cluster-config config/cluster-profile.local.json doctor
```

For the `0.1.2` arm, run the helper from the reference checkout (or with `--base` pointing at its config) and use a distinct directory, e.g. `/cache/profiles/012-ref`. `make_profile_config.py` appends:

```json
{"profiler":"torch","torch_profiler_dir":"/cache/profiles/031-9690926","torch_profiler_with_stack":false,"torch_profiler_record_shapes":true,"torch_profiler_dump_cuda_time_total":true,"ignore_frontend":true}
```

Pinned vLLM exposes the native controls at `POST /start_profile` and `POST /stop_profile`; see the pinned [`profiling.md`](https://github.com/vllm-project/vllm/blob/124544149d2b97548cbac09ded95dbe51da9255f/docs/contributing/profiling.md).

3. Confirm the host-side cache path for `/cache` (currently `/home/jordi/projects/spark-nemochonk/cache`) on each node and create the profile directory there. The helper does not modify or start anything.

## 3. Free-window guardrails

Before any restart:

- Explicit operator approval for Ring 1.
- Drain proof twice: zero running/waiting requests, zero external TCP clients on `:8000`, no user traffic; follow the recipe's canonical procedure.
- Confirm temperatures < 55 °C and P0 clocks >= 1,400 MHz (observed live 2,171–2,190 MHz).
- Record image IDs, flags, `config` hash, and preflight state in the experiment directory.
- Keep the `0.1.2` restore path ready; restore and readmit Ring 1 in a `finally:` path after the window.
- Do not profile and headline-benchmark in the same run: profiling adds overhead.

Start the profiled arm only on the drained ring:

```bash
# only after approval + drain proof
bin/spark --cluster-config config/cluster-profile.local.json cluster start --replace --apply
# wait for READY / warmup
```

Use a separate `--profile-prefix` and session bounds for each capture. `/start_profile` returns 409 if a previous session was not stopped. `max_iterations` limits worker collection; always call `/stop_profile`, and allow time for trace flush.

Example torch-profiler session (run from the head host):

```bash
BASE=http://<head>:8000
# warm-up request first (not profiled), then ensure idle
curl -sS -X POST "$BASE/start_profile" \
  -H 'Content-Type: application/json' \
  -d '{"profile_prefix":"cand-c1-decode","delay_iterations":1,"max_iterations":24}'
# send ONE controlled request (e.g. cached long prompt + max_tokens=64, ignore_eos)
curl -sS -X POST "$BASE/stop_profile"
```

Suggested session set (each prefix distinct):

| Prefix | Request shape | Purpose |
|---|---|---|
| `*-c1-decode` | cache a ~32k/128k synthetic prompt first; then short decode (e.g. 32–64 tokens, `ignore_eos`) | per-step target/draft/verify breakdown |
| `*-c1-prefill` | fresh unique-prefix 32k/64k/128k prompt, short output | TTFT prefill breakdown |
| `*-c4-decode` / `*-c5-decode` | 4/5 synthetic concurrent requests, long context, short output | scale the c1 findings to future admitted traffic and check graph coverage |
| `*-moe-short` | small synthetic prompt | if TMA MoE is enabled for its validation arm, capture warmup/first-step behavior separately |

Keep traces bounded (24 iterations; small prompts) — vLLM warns traces can be large and stop/flush can take minutes.

For the companion throughput sweep, `config/suites/c1to5-longctx.json` covers c1/c2/c3/c4/c5 with long-context and short-decode cases. It is a diagnostic suite; `tp3-triangle` remains the qualification/freeze suite. Run the profile sessions and the unprofiled suite in separate passes.

**Candidate capture-plan diagnostics (new in `af1c719`/`9690926`).** At startup, confirm the `[cert2_lmhead] G_mega capture plan: ...` census reports 18/20 FULL prefill shapes and 22 total `G_mega` graphs for the Ring 1 shape with `EARNED_DRAFT_DEPTH=0` (20/20 and 26 graphs when earned depth is enabled). During the run, check that the log contains no `[cert2_lmhead] G_mega miss` warning. A miss is logged once per `(q_prev, b_pad, target_k, greedy)` and means a runtime shape fell back to the slower one-step path because the planner pruned it; it is a performance defect to investigate, not a correctness failure. Greedy `b_pad>4` intentionally has no captured graph.

## 4. Collect and summarize traces

On each node, traces are written under the host path backing `/cache/profiles/<arm>/`:

```text
<cache>/profiles/<arm>/<rank-qualified>.pt.trace.json.gz
<cache>/profiles/<arm>/<rank-qualified>.profiler_out.txt
```

Copy the `*.pt.trace.json.gz` and summary files for all three ranks into a new `experiments/.../traces/<arm>/` directory. Then run:

```bash
python3 experiments/2026-12-30-031-live-profile/analyze_torch_trace.py \
  experiments/.../traces/<arm>/<rank>.pt.trace.json.gz --top 25
```

The analyzer reports kernel self-time, top kernels, and union-of-kernel-intervals busy/gap time. It is not a dependency/critical-path proof and profiled throughput is not a benchmark result. Compare the same session prefixes and request shapes across `0.1.2` and the repaired candidate.

## 5. Nsight Systems / Nsight Compute (only if torch trace is insufficient)

The head host has `/usr/local/cuda/bin/nsys` (2025.3.2) and `/usr/local/cuda/bin/ncu` (2025.3.1). `nsys status --environment` reports CPU `perf_event_open` unavailable (`kernel.perf_event_paranoid=4`); GPU trace support and container permissions still need an approved test.

- **Nsight Systems** gives a low-overhead CUDA/NVTX timeline and launch-gap view. vLLM's pinned docs show launching the server under `nsys profile --trace-fork-before-exec=true --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end repeat` with `--profiler-config.profiler=cuda`. For the container, this needs a controlled launch wrapper/clone and likely `--cap-add=SYS_PTRACE`; do not attach to the live user process.
- **Nsight Compute** is for per-kernel counters, not whole serving. Use the top kernels identified by the torch trace and a standalone microbenchmark/launcher with the same `.so` and shapes on a drained node. Start with `--set full` on one kernel instance to confirm SM121 support, then targeted metrics:
  - `sm__throughput.avg.pct_of_peak_sustained_elapsed`
  - `gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed`
  - `dram__throughput.avg.pct_of_peak_sustained_elapsed`
  - `lts__throughput.avg.pct_of_peak_sustained_elapsed`
  - `sm__warps_active.avg.pct_of_peak_sustained_active`
  - `launch__registers_per_thread`, `launch__shared_mem_per_block`
  - warp-stall metrics for the dominant stall reason (e.g. long scoreboard, barrier, math pipe throttle).

Run `ncu` with `--target-processes all --kernel-name <regex>` and a bounded `--launch-count`; validation of the metric names for the installed NCU version is part of the first run.

## 6. Decision tree after the trace

| Trace observation | Next optimization to investigate |
|---|---|
| Target decode graph accounts for most of the ~85 ms step | target attention/DSA, MoE, lm_head; inspect top kernel counters |
| MTP draft steps + verify dominate | draft depth, draft kernel TMA/indexer cost, graph coverage; acceptance trade-off |
| Large GPU gaps / CPU launch gaps | CUDA graph capture coverage, eager fallback paths, Python/scheduler overhead |
| Cold prefill dominates TTFT | chunked-prefill, DSA indexer, prefill graph dispatch, prefix-cache behavior |
| Low-acceptance phases dominate wall time | draft quality/MTP policy (e.g. adaptive depth) — do not assume kernel changes fix acceptance |
| Candidate is slower than `0.1.2` in the same trace shape | bisect candidate defaults / shared-MTP hooks before further tuning |

Before any further kernel optimization, preserve the trace-derived evidence and keep the canonical Candidate Process record (including unfavorable runs).

## 7. Earned-depth MTP A/B arm (exploratory, not yet measured)

Passive logs suggest `K=2` can win on accepted tokens per step when its step is ~7–19% cheaper than `K=3` ([README.md](README.md#adaptive-mtp-depth-passive-k3-vs-k2-break-even)). This is only a hypothesis until measured on hardware. Run it in the same explicitly approved free window as the other arms; do not change the production config.

1. **Prepare ignored arm configs.** Start from the candidate canonical config and change only the earned-depth defaults in `env`. Never edit the tracked `config/cluster.json` for the arm:
   - `A0`: `VLLM_NEMOCHONK_EARNED_DRAFT_DEPTH=0` (existing candidate behavior; startup census 18/20, 22 graphs).
   - `B1`: `VLLM_NEMOCHONK_EARNED_DRAFT_DEPTH=1`, with `EARNED_DRAFT_SHORT=2`, `EARNED_DRAFT_LONG=3`, `EARNED_DRAFT_STREAK=2`, `EARNED_DRAFT_MAX_REQS=2` (startup census 20/20, 26 graphs).
   - Keep `VLLM_NEMOCHONK_SM121_TMA_MOE_TC=0`; this arm does not re-enable the unresolved TMA MoE path.
2. **Run a pre-flight doctor** on each ignored config, confirm image IDs match the candidate, and record the config diff/hash. Use the canonical `bin/spark bench --suite` (never a bespoke harness) with drain proof taken twice before each arm. Use `config/suites/c1to5-longctx.json` for the diagnostic c1–c5 long-context/short-decode sweep and `tp3-triangle` for any qualification claim. Keep profiling sessions and unprofiled benchmark runs separate.
3. **Design.** Prefer the same-session 3-boot `A0 -> B1 -> A0` order on a drained ring, cooling `<55 °C` before each arm. Record every arm, including a losing or flat result. Because `B1` changes draft depth, report both accepted throughput and per-step latency; raw tok/s alone confounds acceptance with step cost. `tp3-triangle` cannot by itself isolate c1 long-context decode, so pair it with the c1 cases in `c1to5-longctx.json` and/or a controlled synthetic c1 prompt as in section 3.
4. **Acceptance telemetry.** For each arm, collect per-position acceptance and mean acceptance from the engine log. A healthy `B1` run should show `K=2` on low-streak steps and `K=3` after the configured streak, with accepted throughput improvement only where `T2/T3` is below the sample's break-even. If `B1` is flat or slower, record it and keep `EARNED_DRAFT_DEPTH=0`.
5. **Capture coverage and correctness.** Check the startup census and absence of `G_mega miss` warnings as above. Confirm zero-ULP target sampling and lossless gates are unchanged by the existing test suite and the normal candidate qualification gates (`bin/spark doctor`, tests, `bin/spark bench` manifests). Do not freeze or promote on a single exploratory arm.

## 8. Guardrails

- Never attach `ncu`/`nsys` to the live Ring 1 process.
- Never use a profiled run as a headline tok/s claim.
- Do not enable `SM121_TMA_MOE_TC=1` in the production config; validate the `bb8c70f` TMA MoE mbarrier fence in a separate drained arm first.
- Restore `0.1.2` and readmit Ring 1 in `finally:` after every window.
- Do not commit user prompts, client identifiers, or raw production request logs; only aggregate metrics and non-content logs are kept here.
