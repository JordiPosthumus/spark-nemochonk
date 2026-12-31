# 2026-12-31 — Lossless TP=3 Recipe Research: What Can Beat `0.1.2`?

**Task:** `task-2` (`recipe-scout`). Read-only investigation of repos, git history and public upstreams.
No ring, GPU, build, restart, config or repo action was taken. The only write is this report.

**Evidence tags used below**

- `[M]` measured locally on TP=3 hardware, with a source line reference.
- `[I]` code/config inference — plausible but **not yet measured**.
- `[E]` external/public claim from other hardware (mostly TP4/TP8, SM100/SM120/Hopper or a lossy recipe); direction only.

---

## 0. Executive summary

### Key finding: the project already proved a lossless recipe beats `0.1.2`, then buried it under unmeasured defaults

The archived `0.2.0` A-B-A receipts (`git show 9ea69d5:experiments/2026-12-29-020-wave1-roce-pdl-tc-cert2-trim-iouring-aba/README.md`, not checked out at HEAD) are the only same-session hardware evidence in the repo where a lossless candidate beat production `0.1.2`:

| Case | `0.1.2-ref` | `0.2.0` mean (`B1/B2`) | Delta | Verdict |
|---|---:|---:|---:|---|
| `sampled_c16` | 147.60 | 155.30 (154.22 / 156.37) | **+5.21%** | better (all-time high) |
| `sampled_c8` | 111.81 | 114.23 (113.95 / 114.51) | **+2.16%** | better (all-time high) |
| `prefill_8k` | 19.51 | 20.29 (20.39 / 20.18) | **+3.97%** | better |
| `sampled_c4` | 80.17 | 80.63 | +0.58% | no-proven-change |
| `sampled_c1` | 32.84 | 31.32 | −4.63% | no-proven-change (spread 7.54%) |
| `ctx_128k` | 3.22 | 3.20 | −0.62% | no-proven-change |
| `ctx_32k` | 10.33 | 10.09 | −2.27% | worse |
| `decode_short` | 31.50 | 31.09 | −1.30% | worse |

(`[M]` 0.2.0 README lines 32–34; §3 root causes.)

Two crucial nuances that change the action plan:

1. **`prefill_8k` +3.97% was not a prefill-kernel win.** Its TTFT was 4,782 → 4,754 ms (−0.59%), and `ctx_32k`/`ctx_128k` TTFTs were also flat (−0.59% / −0.29%). The gain was stream-decode throughput (+6.00% `prefill_8k`, +6.69% c16 stream decode). **No tested version has beaten `0.1.2` on long-context TTFT or c1 long-context decode.** `0.2.0`'s c1 losses were experimentally traced to two toggles (`EARNED_DRAFT_DEPTH=1` starving `pos_2` to 0.49% at c1; `L2_PREFETCH_WO_MB=8` contending with KV reads → ctx_32k −8.48% stream decode), both reverted in `59a75e1` / 0.2.3. What that reverted stack would have scored at c1 was never cleanly measured.
2. **`CERT2_MAX_M=64` is NOT the recorded 18–20% regression in the current code.** That audit note refers to the 0.1.1 **v1** CERT2 + `.item()` path, fixed in 0.1.2 with `CERT2_MAX_M=4` and v2 persistent int4 GEMV. `0.2.0` re-enabled `CERT2_MAX_M=64` with the **unified TC screen for M=5..64**, and that exact configuration produced the +5.21% c16 / +2.16% c8 wins. All 0.3.x configs still use 64; R3 (13D off) keeps the TC screen. **Setting `CERT2_MAX_M=4` today would disable the only measured winning feature and route c4–c16 back to single-pass b12x GEMV.** Do not make it candidate #1; only use it as a diagnostic after the real regressions are isolated.

**Consequence:** the practical path to >`0.1.2` is to (a) recover the `0.2.0` stack from the unisolated post-0.2.0 defaults and (b) fix long-context prefill separately. Inventing a new kernel is not the first move, and there is still no kernel trace to justify one.

### Top 3 actionable candidates

| Rank | Candidate | Expected impact | Confidence | Why lossless |
|---|---|---|---|---|
| **1** | **Restore `ZERO_SKIP_SHARED_W2_MIN_M=32`** (config only; current `2`) | c1 `M=4`, c4 `M=12`, c8 `M=24`: recover part of the −5.9% / −2.5% / −6.0% R3 deficit vs A1; indicative +1–4% c1/c4 and +2–6% c8 if causal; c16/prefill unaffected (`M=48 ≥ 32`) | Medium | Both the v3 `fc2_shared` and v2 non-shared paths are 0-ULP batch-invariant; only dispatch changes. `0.1.2` and `0.2.0` both used 32. |
| **2** | **Turn off post-0.2.0 custom decode kernels, starting with AoT BF12**: `BF12_AOT_GEMV=0`, `BF12_TC_GEMM=0`; if c8/c16 do not recover, extend with `SM121_GDP=0`, `SM121_SPARSE_MQA=0`, `SM121_MOE_ROUTER=0`, `CERT2_FUSED_PIPELINE=0`, `CERT2_SPARSE_RESET=0` | Broadest lever: `0.2.0` won c8/c16/prefill with plain b12x BF12; I0/R3 are still 3–7% behind A1, and R3 is −7.1% c8 / −5.9% c16 below `0.2.0`; indicative recover up to +2–7% c8/c16 and +1–3% elsewhere | Medium | Every flag reverts to the upstream/b12x reference path (`bf12_lossless.py:1857-1898`, `sm121_gdp.py:1169`, `sm121_dsa.py:438-455`, `moe_router.py:945-960`); all custom paths were themselves 0-ULP claims, so target exactness is preserved either way. |
| **3** | **Long-context c1 track: profile `0.1.2` first, then same-boot A/B `SP_RESIDUAL_PREFILL=0` (+`SP_MOE_OVERLAP=0`, `SP_DIRECT_RS=0` if needed) and `ZERO_SKIP_TC_FC2=0`; only then test `max_num_batched_tokens=4096` / compact-GDP port** | ctx_32k/ctx_128k TTFT currently 18.0/74.6 s vs A1 17.5/71.8 s; SP prefill adds ~5 full-size collectives/MoE layer and runs eager, and `ZERO_SKIP_TC_FC2` replaced the `0.1.2` `zs_tile`+b12x large-M MoE path; indicative recover 0–5% TTFT, priority on ctx cases | Low–Medium | Fallbacks to upstream prefill / `zs_tile`+b12x; both are the reference paths. Chunk-size experiments need the normal 0-ULP gates because M-dependent kernel choice can change. |

**Ceiling view:** recovering the 0.2.0 stack looks realistic and could put c8/c16 **above** `0.1.2` again (+2–5%) and c1/c4 back near parity. **Beating `0.1.2` on long-context c1/prefill is not supported by any existing local measurement** — 0.2.0 only matched TTFT — and will need the trace plus a real prefill/overlap change (SP fix, chunk/GDP, or upstream indexer/decode work). Config alone is unlikely to deliver a long-context win.

---

## 1. Baseline and measurement context

Canonical comparison (same suite `config/suites/tp3-triangle.json`, TP=3 switchless triangle):

| Case | `0.1.2` A1 `[M]` | `0.3.1` mean `[M]` | `0.3.2` R3 all-off `[M]` | R3 vs A1 | `0.2.0` A-B-A `[M]` | `0.2.0` vs its `0.1.2` |
|---|---:|---:|---:|---:|---:|---:|
| decode_short | 31.98 | 31.33 | 30.66 | −4.1% | 31.09 | −1.30% (earned-depth) |
| prefill_8k | 20.71 | 19.55 | 19.10 | −7.8% | 20.29 | **+3.97%** |
| ctx_32k | 10.03 | 9.76 | 9.58 | −4.5% | 10.09 | −2.27% (WO prefetch) |
| ctx_128k | 3.22 | 3.10 | 3.11 | −3.4% | 3.20 | −0.62% |
| sampled_c1 | 31.68 | 30.51 | 29.81 | −5.9% | 31.32 | −4.63% (earned-depth) |
| sampled_c4 | 79.25 | 77.66 | 77.30 | −2.5% | 80.63 | +0.58% |
| sampled_c8 | 112.82 | 106.88 | 106.08 | −6.0% | 114.23 | **+2.16%** |
| sampled_c16 | 148.17 | 144.35 | 146.10 | −1.4% | 155.30 | **+5.21%** |

- A1/0.3.1/R3: `experiments/2026-12-31-032-wave13-qualification/RESULTS.md:45-67,108-158`. R3 (all five Wave-13 flags off, `ZERO_SKIP_ROWS=48`) is effectively the repaired `0.3.1` baseline (`RESULTS.md:133-151`).
- `0.2.0` was measured in a different drained window (2026-12-29) than A1/R3 (2026-12-31), so cross-session gaps of ~1–2% are noise; same-session deltas in the 0.2.0 README are the trustworthy ones. Its boot spread was 0.49–1.38% except c1.
- R3 TTFT: `prefill_8k` 19.10 total / ~4.9 s TTFT; ctx_32k 18.0 s; ctx_128k ~74.6 s (R1/R2 `RESULTS.md:119-120`) vs A1 17.52 / 71.81 s (`RESULTS.md:54-62`).
- Production `0.1.2` config: `CERT2_MAX_M=4`, `ZERO_SKIP_ROWS=48`, `ZERO_SKIP_SHARED_W2_MIN_M=32`, `max_num_seqs=16`, 9.26 GiB KV, 64 capture. `0.2.0`'s env keys are `0.1.2`'s plus `CERT2_MAX_M=64`, `EARNED_DRAFT_DEPTH=1`, `L2_PREFETCH_WO_MB=8` and explicit earned-depth keys; its code also added the PDL-fused RoCE WideResidual and unified TC CERT2 `M=5..64` (README §1). Current 0.3.2 config: `CERT2_MAX_M=64`, `ZERO_SKIP_ROWS=16`, `SHARED_W2_MIN_M=2`, `max_num_seqs=24`, 12 GiB KV, 96 capture, 54 genuinely new env keys vs 0.2.0.

> **State note for the next operator.** The lane worktree at HEAD `4f3cfab` still has the **rejected 0.3.2 candidate** in `config/cluster.json`: `ZERO_SKIP_ROWS=16` (`config/cluster.json:201`), `CERT2_LOCAL_ARGMAX=1` (`:136`), `SM121_TMA_CERT2=1` (`:188`), `AOT_LOCAL_WIDERESIDUAL=1` (`:119`), `FUSED_TRUNK_PROLOGUE=1` (`:159`). The repaired settings (`ROWS=48`, 13D off; 13A neutral) exist only as overrides in `RESULTS.md:133-151`. The lead's message that "currently `ZERO_SKIP_ROWS=48`" is true of the serving/repaired configuration, **not of checked-in HEAD**; every arm below must explicitly override 13B/13D (and keep `SM121_TMA_MOE_TC=0` unless testing arm C6) or it will reintroduce the −16% c8/c16 regression.

---

## 2. Why 0.3.x regressed: feature timeline and the unmeasured-default gap

`0.2.0` had 82 env keys. Current has 136; 54 keys are genuinely post-0.2.0 (`git show c3bca75:config/cluster.json` diff). The features arrived without a per-feature canonical A/B:

| Version | Commit | Added after 0.2.0 (relevant) | Isolated A/B on record? |
|---|---|---|---|
| 0.2.0 | `c3bca75` | Baseline for this analysis: PDL-fused RoCE WideResidual, TC CERT2 `M=5..64`, `CERT2_MAX_M=64`; b12x BF12 trunk | Yes — A-B-A, c8/c16 wins |
| 0.2.1 | `b44eb35` | SM121 DSA indexer + fixed-(64,2) Sparse-MQA, BF12 fast unpack, **ZeroSkip v3: `SHARED_W2_MIN_M` 32→2**, `ZERO_SKIP_TC_FC2` machinery, trim MoE, 12 GiB KV | No; indexer later found slower |
| 0.2.2 | `88303ab` | AoT BF12 TC-GEMM `M=17..128`, zero-copy shared MTP CERT2, deep-prompt pacing | No |
| 0.2.3 | `c40aecf` | AoT BF12 GEMV `M=1..16` | No |
| 0.2.4/0.2.6/0.2.7 | `18446d6`, `2f70f3b`, `2188c67` | -150 launches/step work, `ZERO_SKIP_TC_FC2=1`, CERT2 sparse reset, BM=2/3 CERT2, in-place draft metadata, AoT BF12 lm_head | No |
| 0.2.8 | `9bc4111` | 18 MiB L2 pinning, SP residual prefill | Later isolated: L2 pinning −18% decode; **SP prefill never isolated** |
| 0.3.1 | `4e99615` | 8+1 TMA BF12 TC, TMA DSA indexer, DirectMesh SP RS/MoE overlap (`SP_DIRECT_RS`, `SP_MOE_OVERLAP`), AoT SM121 MoE router | Partial: TMA indexer/score slower; router/shared paths never cleanly isolated |
| 0.3.2 | `8a6bd8f` | Wave-13 13A/13B/13D, `ROWS=16`, 13D TMA CERT2/local argmax | Yes (032): 13B −16% c8/c16, 13D −3..−7% c4–c16, 13A neutral |

The repaired I0/R3 baseline already trails 0.1.2 at c1/c4/c8 by ~3–7% (`031 RESULTS.md:155-195`), so the regression is inside the **0.2.1–0.3.1** stack, not Wave 13. `0.2.0` is the existence proof that this stack's predecessors were faster at batch; the bisect targets are the post-0.2.0 defaults, not new mathematics.

---

## 3. Ranked candidates (5–10)

| # | Candidate & exact delta (on repaired R3 base: ROWS=48, 13A/13D off) | Mechanism | Evidence | Expected metric / impact | Risk, safety & losslessness | Minimal validation / falsifier |
|---|---|---|---|---|---|---|
| **1** | `VLLM_NEMOCHONK_ZERO_SKIP_SHARED_W2_MIN_M="32"` (from 2) | Routes MoE decode batches `M=2..31` (c1 `M=4`, c4 `M=12`, c8 `M=24`) from v3 `zs_fc1_act`+`zs_fc2_preact` (`fc2_shared` uint2) back to v2 `zs_fc1`+`zs_fc2`/`zs_run` | `zero_skip.py:478-560`; `csrc/zero_skip.cu:11-23` says MIN_M was lowered 32→2 in v3 (`b44eb35`); 0.1.2 and 0.2.0 configs both 32; `0.2.0` c8 +2.16% with 32; R3 c4/c8 −2.5/−6.0% vs A1; never A/B | c1/c4/c8 recover; ~+1–4% c1/c4, +2–6% c8 if causal; c16/prefill unchanged | Low. Both paths 0-ULP; 0.2.0/0.1.2-proven value | One-flag canonical arm; falsified if c1/c4/c8 do not move (then shared-W2 is not the drag) |
| **2** | `BF12_AOT_GEMV="0"` + `BF12_TC_GEMM="0"` (from 1); if not enough, also `SM121_GDP="0"`, `SM121_SPARSE_MQA="0"`, `SM121_MOE_ROUTER="0"`, `CERT2_FUSED_PIPELINE="0"`, `CERT2_SPARSE_RESET="0"` | Removes post-0.2.0 AoT BF12 dispatch (`M=1..16` GEMV, `M=17..128` TC-GEMM) → b12x BF12+CSR fallback; then removes other custom decode kernels absent in 0.2.0 → upstream Triton/unfused | `bf12_lossless.py:1857-1898` fallback; `bf12_lossless.py:1472,1567,1730`; 0.2.0 won with b12x BF12; I0/R3 3–7% behind A1; R3 −7.1% c8/−5.9% c16 vs 0.2.0; fallbacks: `sm121_gdp.py:1169`, `sm121_dsa.py:438-455`, `moe_router.py:945-960` | Broad, c1–c16; indicative up to +2–7% c8/c16 and +1–3% c1/c4; also tests c1 decode | Low. Reference fallbacks; target exactness preserved | Group arm then bisect; falsifier: no c8/c16/c1 recovery → culprit is code without env switches (ZeroSkip v3/CERT2 internals) |
| **3** | `VLLM_NEMOCHONK_SP_RESIDUAL_PREFILL="0"` (and `SP_MOE_OVERLAP="0"`, `SP_DIRECT_RS="0"` if needed) | Removes SP residual-prefill path for `M≥512` that adds ~5 full-size gather/scatter collectives per MoE layer, runs eager, and disables reduce-update fusion; attention/routed/shared GEMMs still full `M` on every rank | `ROUND4_SAFETY_AND_AUDIT_NOTES.md:92-108` (both audits ranked it first); `sp_prefill.py:100-125,625`; 0.1.2 lacks it; R1/R2 TTFT ctx_32k 18.03 s / ctx_128k 74.6 s vs A1 17.52/71.81 s; never isolated | Improve TTFT on `prefill_8k`/ctx_32k/ctx_128k (0–5%); little c1 decode | Low–medium. Fallback to stock vLLM; verify an SP dispatch log confirms the path was actually active | Same-boot A/B; canonical + c1to5-longctx; falsifier: TTFT unchanged → trace next (indexer gather, GDP, all-gather) |
| **4** | `VLLM_NEMOCHONK_ZERO_SKIP_TC_FC2="0"` | For MoE `M>48`, routes to `zs_tile` + original b12x instead of AoT TC `zs_moe_tc`; removes the large-M dispatch replacement flagged by audit (0.1.2 used `zs_tile`+b12x) | `ROUND4_SAFETY_AND_AUDIT_NOTES.md:110-130`; `zero_skip.py:615-775`; flag introduced 0.2.6 (`2f70f3b`); R3 ROWS=48 means decode c≤16 (`M≤48`) is unaffected | Prefill-only (`M=2048` chunks): `prefill_8k`/ctx TTFT 0–5%, sign unknown | Medium: fallback needs tile arena (34.56 GiB/chunk logical retile; 0.2.0 ran it) and memory headroom; check nvidia-smi/UMA. 0-ULP reference path | Prefill cases + memory; falsifier: no TTFT change or OOM → revert |
| **5** | `BF12_AOT_GEMV="0"` + `BF12_TC_GEMM="0"` — separate single-lever test if #2 bundle is too coarse | As #2, isolates AoT BF12 from the SM121 custom-kernel group | Same as #2 | c1–c16; c8/c16 largest | Low | Same as #2; falsifier no gain |
| **6** | `SM121_TMA_MOE_TC="1"` + `ZERO_SKIP_ROWS="16"` (and `ZERO_SKIP_TC_BM="16"` if the M=2048 hang persists); gate TMA to `M≤48` in code if needed | Routes c8 `M=24` and c16 `M=48` to TMA TC `fc1/fc2_tc_tma_kernel` with BM=16; 13B was designed for the `M=17..48` TC crossover; R4 proved the loss with TMA off (−16.5% c8/−15.8% c16) | `032 RESULTS.md:135-151`; `zero_skip.py:1-25`; `csrc/zero_skip.cu:3065-3070,3187-3196,5025-5050`; env `SM121_TMA_MOE_TC` (`zero_skip.py:67-76`); fence `bb8c70f` at `zero_skip.cu:605` | c8/c16 only: if the 13B crossover works, could add +? to the recovered baseline; unknown upside, possibly above 0.2.0 | **High**: M=2048/BM=64 hang unresolved; fence is PTX-model-principle, not hardware-validated. 0-ULP expected | Build + offline compile; drained ring; **needle 32k first** (`M=2048`) with watchdog; revert immediately on hang; falsifier hang/slow. Keep `0` in production until proven |
| **7** | Static `K=2` vs `K=3` draft-depth arm: set `"drafts": 2`, which renders uniform `K=2` (`scripts/recipe.py:393-398`; c1/c2 drop 3→2, c3+ already 2); and only then a redesigned earned-depth policy with `STREAK=1`/acceptance-EMA instead of the failed `STREAK=2` | Shortens MTP from 3 to 2 at c1–2; expected accepted tokens drop from ~2.39 to ~2.18, but step may be 7–19% cheaper; passive break-even median `T2/T3` ≈1.10 (low-acceptance half ~1.068, high half ~1.195) | `031-live-profile/README.md:70-91`; `PROFILE_RUNBOOK.md:150-160`; 0.2.0 failed with `STREAK=2` (`0.2.0 README:46-48`); external: MTP=4 at c1 hurt 123.7→99.0, 4th acceptance 6.8% (`ericlewis GB10 guide`), 2 drafts beat 3 on getrefined's stack | c1/c2 decode and c1 long-context decode: indicative ±3–6%; measure `T2/T3` directly | Low. Proposal-length only; target verification/rejection math unchanged, lossless | Same-boot A0/B1; pair canonical with `c1to5-longctx`; record per-position acceptance and accepted tok/s; falsifier `T2/T3` above break-even or accepted tok/s down |
| **8** | `VLLM_ML5_MTP_DRAFT_LMHEAD_MAX_M="16"` (or 64; current 4, with bits=3) | Patch 0014 uses the 3-bit Humming draft lm-head only when `flat.shape[0] ≤ max_m`; at c≥2 draft batch exceeds 4 and falls back to NVFP4 4-bit `kernel.apply_weights`. Raising the cap makes c4–c16 draft use the same 3-bit Head as c1 | `patches/vllm/0014-mtp-local-argmax-and-draft-bits.patch:16,82-84`; config `VLLM_ML5_MTP_DRAFT_LMHEAD_BITS=3`, `..._MAX_M=4`; local SHARED_CERT2 off path uses standalone draft head | c4/c8/c16 draft stage only: 0–2%, sign unknown; could change draft quality/acceptance (measure) | Low. Draft-only; target verification exact; lossless distribution | Config-only canonical arm; record acceptance mean and per-position; falsifier no gain or acceptance drop |
| **9** | `max_num_batched_tokens="4096"` (or 8192) | Doubles solo prefill chunk budget (current 2048; pacing keeps solo prefills at full budget); fewer chunks/barriers for long prompts | `config/cluster.json` sizing (2048); `scheduler_pacing.py:60-80,737`; 4f52f15 sized to 2048 for fragmentation/memory; external getrefined: 16K chunks neutral/+2% at 120K, **24K slower and OOM** | `prefill_8k`/ctx TTFT 0–5%, could regress/OOM | Medium: UMA/KV pressure (12 GiB KV, 2 GiB guard); chunk size changes M kernels → verify 0-ULP gates | Prefill-focused arm + memory checks; falsifier flat/worse/OOM |
| **10** | Port compact 3-update GDP prefill (`ericlewis` patch 0031 style) and/or `max_num_batched_tokens` tuning, after trace shows GDP prefill share | Cuts GDP prefill kernel work (dynamic `NUM_HEADS`, compact `_pack_kernel`/`_read_kernel`); external 1.08–1.23× at `M=4096–8192` TP8 (`H=5`), 1.30–1.33× TP2 (`H=20`) | External only: `ericlewis/spark-nemochonk` patch 0031 / GB10 guide; not in pinned vLLM `5443de9e`; local 0.1.2 has fused GDP prep but not compact prefill | Long-context TTFT if GDP is a large prefill share; 0–8% | Medium–high: numerics-sensitive (needs 0-ULP/accuracy gate); effort medium | Profile first; then scoped prefill cases; falsifier GDP share small or numerics fail |

**Longer-horizon (not first experiments)**

- **C11 — Upstream latency-specialized decode port** (vLLM `#77274`, open): Flash TP4 engine step 31–42% shorter for 1–16 requests, on ~1000 small kernels/step; gated to SM100/Flash TP4 on upstream and not enabled for TP3/SM121. Biggest known decode ceiling-breaker, but a large port/adaptation. `#77607` (green-context side-stream routed-MoE overlap + graph node priorities) reports Flash TP4 ITL +5.1–10.0%, long-context +3.6–19.7%, bit-exact; our SP/RoCE overlap is coarser. `#75713` (`compute_logits_local` for batch-sharded sampling) may cut c4–c16 vocab-sampling traffic; medium effort. `#78318` (SM12x indexer padding reduction) −4.7% 261K TTFT on DGX Spark, but only on the DeepGEMM contiguous FP8 scoring path; our `SM121_INDEXER=0` stock path may not hit it. `#76033` indexer norm fusion is ~+1% decode on B200.
- **C12 — Re-enable SM121 custom indexer only with a new exact, fast score kernel** (or a fixed occupancy/Triton design). Current score kernel is quadratic slow: L0 ctx_128k TTFT 145 s vs I0 74.9 s; disabling it recovers; TMA off alone does not. Not competitive without a new mechanism. `[M]` `031 RESULTS.md:262-323`, `analysis/indexer_regression_rootcause.md`.

---

## 4. First experiments (assumes an idle/drained Ring 1 window)

### Step 0 (do this first): capture the missing trace

No torch/nsys kernel profile has ever been captured. Passive telemetry says real traffic is c1-dominated, long-context (prompt median 640k, prefix hit 97.5%, running=1 in 84% of samples) and cannot attribute time to target forward vs draft vs verify vs lm_head vs communication vs launch gaps (`031-live-profile/README.md:126-130`). The prepared runbook and diagnostic suite exist:

- `experiments/2026-12-30-031-live-profile/PROFILE_RUNBOOK.md` (free-window guardrails §3; profiler setup; §7 earned-depth arm).
- `config/suites/c1to5-longctx.json` (diagnostic c1..c5 long-context, natural sampling; not a qualification suite).
- Profile **0.1.2** and the **R3 all-off 0.3.2** image on the same shapes: a c1 long-context decode step (32K/128K), a cold 32K/128K prefill, and c4/c8/c16 decode steps. Extract:
  1. Target-forward vs MTP draft/verify vs CERT2 lm_head/sampling time per step;
  2. Collective/RoCE time and any GPU idle gaps (launch gaps);
  3. Prefill kernel share: DSA indexer, GDP, MoE (`zs_moe_tc` vs b12x), attention, all-gathers;
  4. Whether c8/c16 step-time growth vs 0.1.2 is in a custom kernel, a communication wait, or CPU launch overhead (graph coverage).

Use the trace to confirm or redirect candidates #3/#4/#9/#10; do not start a kernel rewrite before it.

### Core config arms (all on one 0.3.2 image; base = repaired R3)

Every arm keeps the production safety invariants: `SM121_TMA_MOE_TC=0`, 2 GiB guard, canonical suite, same image, same boot window, same-session `0.1.2` reference. Run canonical `tp3-triangle`; add `c1to5-longctx` for arms touching c1/prefill.

| Arm | Overrides vs repaired R3 | Question | Pass signal / falsifier |
|---|---|---|---|
| **A0-ref** | `0.1.2` image, same window | Same-session anchor | Needed for every delta |
| **R3** | ROWS=48, 13A/13D off | Repaired 0.3.2 baseline | Should match 0.3.1 mean ±1–2% |
| **E1** | `ZERO_SKIP_SHARED_W2_MIN_M=32` | Is v3 `fc2_shared` MIN_M=2 the c1/c4/c8 drag? | c1/c4/c8 improve; falsifier no change |
| **E2** | `BF12_AOT_GEMV=0`, `BF12_TC_GEMM=0` | Is AoT BF12 slower than b12x BF12? | c8/c16 (and ideally c1/c4) improve; falsifier no change |
| **E3** | `SM121_GDP=0`, `SM121_SPARSE_MQA=0`, `SM121_MOE_ROUTER=0`, `CERT2_FUSED_PIPELINE=0`, `CERT2_SPARSE_RESET=0` | Are post-0.2.0 custom decode kernels the drag? | c1–c16 improve; falsifier no change |
| **E4** | `SP_RESIDUAL_PREFILL=0` (plus `SP_MOE_OVERLAP=0`, `SP_DIRECT_RS=0` if partial) | Is SP prefill the TTFT gap? | ctx_32k/ctx_128k/prefill_8k TTFT improve; falsifier flat |
| **E5** | `ZERO_SKIP_TC_FC2=0` | Is TC large-M MoE slower than 0.1.2's `zs_tile`+b12x? | Prefill cases improve; falsifier flat/OOM |
| **E6** | `VLLM_ML5_MTP_DRAFT_LMHEAD_MAX_M=16` (then 64 if 16 helps) | Is c4–c16 draft head falling back to NVFP4 slower? | c4/c8/c16 improve with healthy acceptance; falsifier flat |
| **E7** | `ZERO_SKIP_ROWS=16`, `SM121_TMA_MOE_TC=1` (separate, after build/fence verification) | Does 13B TMA crossover win c8/c16? | c8/c16 above recovered baseline; falsifier hang/slow → revert |
| **E8** | `drafts=2` (uniform K=2; c1/c2 only change) | Does a shorter MTP step pay for the lost third draft at c1? | Accepted tok/s and step time; falsifier `T2/T3` above break-even or slower |
| **E9** | `max_num_batched_tokens=4096` | Do larger solo prefill chunks help long-context TTFT? | ctx/prefill TTFT improve without OOM; falsifier flat/worse/OOM |

Sequence: run E1, E2, E3, E4, E5 in one window after A0/R3; combine winners into a candidate and A-B-A it with two cold boots. E7 is a separate risk window. E6 is cheap and can ride along. If E1+E2+E3 recover 0.2.0-level (c8 ≈ +2% vs 0.1.2, c16 ≈ +5%), bisect E2/E3 to keep only neutral-or-better features; don't ship a blanket disable of features that actually help.

**Diagnostic order for the expected outcome:**

- If **E1/E2/E3** recover c8/c16 → the regression was feature dispatch, not kernel math; bank the winning subset and then focus on long-context prefill (#3/#4).
- If **E2/E3 are flat** while E1 helps → remaining drag is in code without an env switch (ZeroSkip v3, CERT2 internal paths, SP). Use the trace plus a source bisect/rebuild between `c3bca75` (0.2.0) and the current image; a targeted `git bisect` rebuild (idle window) is the fallback.
- If **E4/E5 are flat** on TTFT → long-context gap is not SP/TC-MoE; trace points to indexer gather/GDP/all-gather, enabling the compact-GDP port or upstream indexer work with evidence.

### Adaptive draft depth (after or alongside the trace)

1. Run a clean static `K=2` vs `K=3` A/B (`c1to5-longctx` + canonical c1/c2 cases) and measure `T2/T3` and per-position acceptance. This settles the passive break-even table (`README.md:70-91`).
2. Only if `K=2` wins in the low-acceptance phase, redesign earned depth: 0.2.0's `STREAK=2` was pathological with an uncalibrated self-rolling MTP block (pos_2 0.49% at c1; `0.2.0 README:46-48`); try `STREAK=1`, or an acceptance-EMA threshold tuned on the measured break-even, and re-validate graph census (20/20, 26 graphs) per runbook §7.
3. Do not use `MTP=4` at c1: external evidence says 4th-token acceptance 6.8% and 123.7→99.0 tok/s (directional only).

---

## 5. Already tried / no-go without a new mechanism

- **13B (`ZERO_SKIP_ROWS=16`) with `SM121_TMA_MOE_TC=0`** — −16.5% c8, −15.8% c16 vs R3 all-off (R3→R4; canonical −19.5..−20.6% c8, −15.9..−17.0% c16). Keep 48 while TMA MoE is unsafe. `[M]` `032 RESULTS.md:135-151,186-193`.
- **13D (`CERT2_LOCAL_ARGMAX=1`, `SM121_TMA_CERT2=1`) at ROWS=48** — −7.4% c4, −3.9% c8, −2.9% c16, neutral c1/ctx. 0-ULP but slower at batch; keep off (or gate TMA screen to `M≤4`). R5 and R7 agree.
- **13A (`AOT_LOCAL_WIDERESIDUAL`, `FUSED_TRUNK_PROLOGUE`)** — neutral within noise (R6); optional. Do not count it as a win.
- **L2 persistence 18 MiB + `L2_PIN_STREAMS=1`** — dominant 0.3.1 regression: −18% decode, −50% prefill TTFT; blocked on reservation. Keep `0/0`. `[M]` `031 RESULTS.md:94-109`; `analysis/L2_pinning_rootcause.md`.
- **`L2_PREFETCH_WO_MB=8`** — ctx_32k stream decode −8.48% (0.2.0); keep 0. `[M]` `0.2.0 README:48`.
- **`EARNED_DRAFT_DEPTH=1` with `STREAK=2`** — c1 pos_2 acceptance collapsed to 0.49%, 95% of c1 steps K=2, decode_short −1.30%, sampled_c1 spread; reverted. Retest only with a fixed policy (above). `[M]` `0.2.0 README:46-48`.
- **`MTP_SHARED_CERT2=1`** — 0.3.1 pre-fix collapsed acceptance to ~0%; fixed gate in 0.3.1 restored 2.47/52.4%, but shared-on was still slower on 7/8 canonical cases (2.8–6.9%) vs shared-off same image. Keep 0. `[M]` `031 RESULTS.md` shared-fix section; `analysis/mtp_shared_acceptance_rootcause.md`.
- **SM121 custom indexer** — quadratic prefill regression: L0 ctx_128k TTFT 145 s vs I0 74.9 s; disabling score kernel recovers; TMA off alone does not. Keep `SM121_INDEXER=0`; prologue harmless. `[M]` `031 RESULTS.md:262-323`; `analysis/indexer_regression_rootcause.md`.
- **`SM121_TMA_MOE_TC=1` before fence fix** — hung at 32k needle (`M=2048`); `bb8c70f` fence (`zero_skip.cu:605`) is untested on hardware. Not a no-go, but blocked on C6 risk window. `[M]` `031-mtp-rootcause-fixes/README.md:100-112`.
- **`CERT2_MAX_M=64` on old v1 (0.1.1)** — 18–20% c4–c16 regression, fixed by `MAX_M=4` + v2. **Not** evidence against the 0.2.0 unified TC screen (`MAX_M=64`). `[M]` `011`/`012` READMEs; `0.2.0 README:17,32-34`.
- **Fused MoE gate top-k (`FUSED_MOE_GATE_TOPK=1`)** — opt-in, 1-ULP at router boundary (not 0-ULP); excluded from lossless candidates unless proven exact.
- **BF12 `w2` zero-skip (`BF12_W2_ZEROSKIP=0`)** — never A/B; M≤16 only; possible small decode win but unmeasured; low priority.
- **MTP=4 at c1** — external: 4th acceptance 6.8%, throughput 123.7→99.0; don't.
- **24K prefill chunks** — external getrefined: slower and OOM; 16K chunks neutral/+2% at 120K; caution for C9.
- **Lost update to CUDA graphs** — candidate captured *more* graphs than 0.1.2 (26–40 vs 22); graphs are not disabled. Do not spend time there without trace evidence. `[I]` `ROUND4`/`032 RESULTS.md`.
- **All lossy recipes are out of scope**: MXFP8 trunk/linear attention, 6/4/3-bit GPTQ/int3 quantized MoE, lossy quantized copies, getrefined's "codes" recipe (accuracy loss 0.55%/0.26–0.30%), ericlewis int3/NVFP4 champion. Their *mechanisms* (chunking, draft depth, MTP timing, prompt-direct reads) are informative; their weights are not adoptable under the lossless constraint.

---

## 6. External / upstream evidence (directional only)

Fetched 2026-12-31; external claims are vendor-reported, mostly different hardware and often lossy. Treat as pointers for what to test, not as local measurements.

### vLLM (pinned base `5443de9e…`)

- **[#77274](https://github.com/vllm-project/vllm/pull/77274)** *(open, created 2026-12-23, updated 2026-12-30)* — "Latency-specialized decode for NemoChonk on Blackwell, on by default". Motivation: with speculative decode, 1–16 requests run about **a thousand small kernels per step**, dominated by launch overhead; routed experts and GDP/attention run sequentially though independent. Engine step **14–26% shorter on Nano (1 GPU), 31–42% shorter on Flash (TP4)** for 1–16 requests; >16 unchanged. On by default only for Nano single-GPU and Flash TP4; requires SM100, MTP 3, FP8 KV, CUDA graphs, no LoRA/sleep/KV transfer. **Not enabled for TP3/SM121**; largest known decode lever, high porting effort. Our config/step pattern (launch-bound) matches the diagnosis.
- **[#77607](https://github.com/vllm-project/vllm/pull/77607)** *(open, created 2026-12-24, updated 2026-12-30)* — "Side-stream overlap for shortcut routed MoE with CUDA green contexts and graph node priorities". Bit-exact logprob parity (max_abs_diff 0 over 6/6 prompts, 4×GB300 Flash TP4 MTP k=3); ITL +5.1–10.0% at every batch, long-context +3.6–19.7% throughput; requires merged #76066 base. Directionally supports finer MoE/attention overlap than our coarse SP_MOE_OVERLAP.
- **[#78318](https://github.com/vllm-project/vllm/pull/78318)** *(open, created 2026-12-27, updated 2026-12-31)* — "Reduce FP8 indexer padding for long prefill on SM12x". Four real indexer heads padded to 32 on the fused FP8 path; SM12x DeepGEMM accepts 16; use 16 columns when chunk max KV ≥32768. Independent report: RTX PRO 6000 SM120 warm 261K TTFT 20.43→18.55 s (−9.2%); **DGX Spark SM121 105.35→100.43 s (−4.7%)**; 6/6 retrieval. Only applies to the DeepGEMM contiguous-scoring path; verify which indexer path our stock `SM121_INDEXER=0` uses before porting. Related merged bugfix [#78788](https://github.com/vllm-project/vllm/pull/78788) (2026-12-31) "Pad indexer heads when DeepGEMM scoring is active".
- **[#76033](https://github.com/vllm-project/vllm/pull/76033)** *(open, created 2026-12-20)* — fuse indexer `q_input_norm` LayerNorm + MXFP8 quant; B200 e2e C1 +1.01%, C8 +0.75%, C16 +0.94%, C32 +0.68%, C64 +0.65%; gated on `not VLLM_BATCH_INVARIANT`. Small; check our batch-invariant flag compatibility.
- **[#77292](https://github.com/vllm-project/vllm/pull/77292)** *(merged 2026-12-29 18:25Z)* — draft metadata / DCP graph semantics; our 0.3.1 `bb8c70f`/in-place draft-meta work already backports the relevant semantics locally. No additional expected gain from the merge itself.
- **[#75713](https://github.com/vllm-project/vllm/pull/75713)** *(open, created 2026-12-18)* — `MistralLarge5.compute_logits_local` for batch-sharded sampling; c8 vocab-sampling traffic ~8× lower per reporter; may help c≥4 if full-vocab logits/SMQ gather is a factor. Medium effort; profile first.
- **#79001** (fused CuTe all-reduce + wide residual on Hopper, open 2026-12-30; Flash TP4 exact-batch −1.3..−2.8%, online C=1 +4.35%) — analogous to our existing fused RoCE WideResidual; no new local action.
- **[#79034](https://github.com/vllm-project/vllm/pull/79034)** Mamba conv_state transfer, **[#73790](https://github.com/vllm-project/vllm/pull/73790)** hybrid prefix-cache dependencies, and other long-context PRs are lower priority than the above.

### Public recipes (not directly adoptable: different hardware and mostly lossy)

- **[getrefined/nemochonk-flash-4x-dgx-spark](https://github.com/getrefined/nemochonk-flash-4x-dgx-spark)** (README fetched; latest s22 2026-12-31). Their stack is **lossy** (GPTQ codes, 4–6 bit trunk, MXFP8; accuracy loss ~0.55% reading / 0.26–0.30% writing), 4-node TP4 over a switch — not a drop-in. Transferable results: "2 draft tokens instead of 3" (1 user 25.0→32.1 tok/s on s10, not lossy); 3/4 draft tokens were slower (59–66) than 2 (65–67) on s10; **24K prefill chunks slower and OOM**, 16K chunks neutral/+2% at 120K; prompt-parallel sharing and prompt-direct expert reads (s21/s22) give prefill gains; "drafts copied from the conversation" (s13) gives up to +3–10% e2e on agentic code loops (target-verified, but tied to their lossy stack and repeated-context workloads). Accuracy-first constraint excludes their weights.
- **[ericlewis/spark-nemochonk](https://github.com/ericlewis/spark-nemochonk)** and [GB10 optimization guide](https://github.com/ericlewis/spark-nemochonk/blob/main/docs/GB10_OPTIMIZATION_GUIDE.md) (8× Sparks TP8, online 3-bit MoE/NVFP4 — lossy). Transferable design results: dynamic MTP depth `[[1,1,3],[2,4,4],[5,32,3]]` (MTP=4 at c1 hurt 123.7→99.0; 4th acceptance 6.8%); `bounded_radix_topk`; decode-only side-stream MoE overlap gated `M≤32`; compact GDP prefill 1.08–1.23× at M=4096–8192 TP8 / 1.30–1.33× TP2; Sparse-MQA Triton tile `BLOCK_N=32, num_stages=1` regressed cold prefill −8–23% (kept off); A725 RoCE polling TTFT 228→199.2 s; CPU topology pinning (A725 cores 0–4,10–14; X925 5–9,15–19). Confirms our pin/schedule directions but not directly our TP=3 numbers.
- **b12x** ([repo](https://github.com/local-inference-lab/b12x)) — main activity ends 2026-10-06; no post-pin SM121 NemoChonk fix found. Our vendored `84fa0d61` matches the revision ericlewis found best. No new lever there.
- **christopherowen/spark-ds41f** — candidate-90 (2026-12-25) adds scheduler-picked draft depth, trained-block budget, etc.; design lineage for our `draft_depth.py` and scheduler pacing, but not a lossless TP3 flash recipe. No newer public lossless NemoChonk recipe found.
- **mistral/Mistral5-NemoChonk-Preview** — only the initial 2026-12-17 commit; no new official kernels/PRs there.

**Bottom line on upstream:** the only public result showing large decode wins on this model (31–42% step reduction) is `#77274`, which is not enabled for TP3/SM121; the close-to-home long-context win (`#78318`, −4.7% TTFT on DGX Spark) targets a DeepGEMM indexer path we should verify. Nothing upstream fixes our TMA-MoE hang, shared-CERT2 behavior, or the 0.2.1–0.3.1 regressions. The immediate gains remain local recovery + bisect.

---

## 7. Ceiling assessment and what to do next

- **What is proven:** a lossless TP3 recipe (`0.2.0` + reverted toggles) can beat `0.1.2` by ~+2% c8 and ~+5% c16 and is effectively at parity on c4/c1 *decode* when earned depth is off; `prefill_8k` gain came from decode throughput, not TTFT. `[M]` 0.2.0 receipts.
- **What is missing:** any measured win at long-context c1/prefill (ctx_32k/ctx_128k). Every tested version, including 0.2.0, is flat-to-worse on TTFT. The 0.3.x regression at c1/c4/c8 is real, reproducible and ~3–7%; recovering it is the lowest-risk way to approach or exceed 0.1.2 on the full suite.
- **How tight is the ceiling?** Tight for long-context c1 from config-only changes. Broad decode headroom exists only if (a) the recovered 0.2.0 stack plus fixed 13B TMA-MoE gets c8/c16 above 0.1.2, or (b) a decode-overhead port like #77274 is adapted to SM121. Kernel-launch/serialization is the stated dominant cost (thousands of small kernels/step); our graph coverage is already good, so launch-count reductions/fusions (and better overlap) are where the remaining large wins live.
- **Recommended order:** (1) profile 0.1.2 and R3 with the existing runbook in the next drained window; (2) run E1–E5 config bisect with same-session A0/R3 references; (3) combine winners and A-B-A; (4) if c8/c16 still trail 0.2.0, source-bisect the image between `c3bca75` and current; (5) only after trace, implement long-context-specific change (SP/TC-MoE fix → chunk → compact GDP → upstream indexer); (6) TMA-MoE decode crossover in a separate high-risk window once fenced build is validated; (7) adaptive depth/static K=2 and draft-head MAX_M as low-risk parallel arms.

No recommendation requires touching Ring 1 now; all actions assume an explicitly approved, drained free window and the canonical Candidate Process (same-image A/B, cold boots, A-B-A, temperatures <55 °C, clocks ≥1400 MHz, 0-ULP gates, needles, drain proofs, full unfavorable receipts).

---

## 8. Source index (local)

- `experiments/2026-12-31-032-wave13-qualification/RESULTS.md` — A1 reference, 0.3.1 mean, R1–R7 tables, verdict, recommendation.
- `experiments/2026-12-31-031-overnight-autoresearch/RESULTS.md` — shared-CERT2, L2 pinning, indexer, I0/L0, canonical tables; `analysis/*.md`.
- `experiments/2026-12-30-031-live-profile/` — `README.md` (passive c1/long-context, K=2 break-even, limits), `PROFILE_RUNBOOK.md`, `ROUND4_SAFETY_AND_AUDIT_NOTES.md`.
- `experiments/2026-12-30-031-mtp-rootcause-fixes/README.md` — TMA fence, fixed MTP semantics, ring-ready plan.
- `git show 9ea69d5:experiments/2026-12-29-020-wave1-roce-pdl-tc-cert2-trim-iouring-aba/README.md` — 0.2.0 A-B-A (archived, not in HEAD); receipts alongside it.
- `experiments/2026-12-29-011-cert2-vit-odirect-aba/README.md`, `.../012-sm121-kernels-l2-prefetch-aba/README.md` — 0.1.1 CERT2 regression origin and 0.1.2 fixes.
- `config/cluster.json` — current config (see state note); `config/suites/tp3-triangle.json`, `c1to5-longctx.json`.
- Code: `packages/spark_nemochonk/spark_nemochonk/{zero_skip,bf12_lossless,cert2_lmhead,sm121_dsa,sm121_gdp,moe_router,sp_prefill,scheduler_pacing,draft_depth,l2_prefetch,fused_roce_wideresidual}.py`, `csrc/zero_skip.cu`, `patches/vllm/0014-mtp-local-argmax-and-draft-bits.patch`, `upstreams.lock.json`.
- History: `c3bca75` (0.2.0), `b48939a`/`candidate-1` (0.1.2), `59a75e1` (earned-depth/WO revert), `b44eb35` (Wave-2, shared-W2 32→2), `2f70f3b` (TC-FC2), `9bc4111` (L2 pin + SP prefill), `4e99615` (0.3.1), `8a6bd8f`/`4f3cfab` (0.3.2), `9ea69d5` (0.2.0 receipts archive), `bb8c70f` (TMA fence + MTP fixes).
