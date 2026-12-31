# 0.3.1 candidate (`e7261bf`) — indexer hardware-stall fix, TMA MoE gate, qualification boot 1 (2026-12-30)

**Verdict: DISQUALIFIED as a speed candidate. Do not freeze or deploy 0.3.1.**
`0.1.2` (`fe74a61`) was restored and StarGate Ring 1 (`ds41f-ring`) was resumed at **2026-12-30T18:02:58Z**; ring was healthy with `drained=false`, `gateway_drained=false`, `operator_paused=false`, `assigned_sessions=1`, and `GET /health` = 200.

This experiment banked the one qualifying boot of candidate `e7261bf` (branch `feat/0.3.1-consolidated`), after fixing a real GB10/SM121 hardware kernel stall in the DSA indexer. The fix removed the warmup/boot hang and passed the 32k needle gate, but the candidate ran **64–71% slower than same-session `0.1.2` on every suite case**, so it is not promotable. The zero-skip TMA MoE specialization remains gated off; its root cause is unresolved.

---

## 1. What ran, and when (UTC, 2026-12-30)

Candidate worktree: `nemochonk-lanes/wave12-031-consolidated`, branch `feat/0.3.1-consolidated`, head **`e7261bf837e9ee726ac7fba6a4a797a58d43aac0`** (pushed to origin).
Reference worktree: `nemochonk-lanes/ref-012`, head **`fe74a6141dfe36f7ce5ba33e2228ea19e77d9a18`** (`0.1.2`).

| UTC | Event | Receipt |
|---|---|---|
| 10:21–11:22 | 0.3.1 image builds and first boot attempts; failures fixed in `e32e1bd`, `75cb48a`, `026eee8`, `7feb5cd`, `f1e3ccf` (custom-op schema/ModuleDict decoder inspection) | `raw/build_*031*.log`, `raw/cluster_start_031_boot1*.log`, `raw/031_fix2_hang_*.log` |
| 11:52–12:12 | Boot with indexer disabled: boot, warmup, then 32k needle (`M=2048`) hangs in zero-skip TMA MoE; no manifest | `raw/031_boot1_indexeroff_needlehang_head.log`, `raw/bench_031_indexeroff_boot1_needlehang.log`, `raw/031_zero_skip_needlehang_gdb_note.txt` |
| 12:15–12:33 | Workaround boot 1: indexer off + `SM121_TMA_MOE_TC=0`; needle 5/5; full suite banked (also unfavorable) | `raw/manifest_031_indexeroff_nozs_boot1.json`, `raw/bench_031_noindexer_nozs_boot1.log` |
| 12:36–12:38 | Diagnostic boot: indexer on, TMA MoE off; 32k needle 5/5, decode 9.6 tok/s, prefill 631 tok/s | `raw/cluster_start_031_zs_tc_notma.log`, `raw/needle_031_zs_tc_notma.log` |
| 13:09–13:24 | Hardware root cause isolated to `redux.sync.max.u32`; shuffle-max fix committed `e7261bf`; image rebuilt on Spark6-lan; indexer `.so` copied into derived worker images | `raw/idx_repro.py`, `raw/build_image_031_fix3_remote.log`, `raw/build_prepare_031_fix3.log`, `raw/image_load_031_fix3_spark*.log` |
| 13:35–13:38 | Candidate boot 1 with all indexer features on and only `VLLM_NEMOCHONK_SM121_TMA_MOE_TC=0`; READY in ~2 min; drain proof; 32k needle 5/5 | `raw/cluster_start_031_fix3_indexer_on.log`, `raw/drain_proof_031_fix3_pre_needle.txt`, `raw/needle_031_fix3_indexer_on.log`, `raw/031_fix3_indexer_on_head.log` |
| 13:40–13:54 | Drain proof, full `tp3-triangle` suite, label `031-indexerfix-tmamoeoff-boot1`; exit 0 | `raw/drain_proof_031_fix3_pre_bench.txt`, `raw/bench_031_fix3.log`, `raw/manifest_031_indexerfix_tmamoeoff_boot1.json` |
| 13:55–13:58 | Candidate stopped; `0.1.2` restored from `ref-012`; READY 17:58:09Z | `raw/cluster_start_012_restore_1755.log` |
| 13:58–14:02 | Drain proof and same-session `0.1.2` reference suite, label `012-ref-restore-1756`; exit 0 | `raw/drain_proof_012_ref_pre_bench.txt`, `raw/bench_012_ref_restore.log`, `raw/manifest_012_ref_restore_1758.json` |
| 14:02:58 | StarGate Ring 1 resumed (candidate no longer running; `0.1.2` serving) | `ring1_resume_receipt_1802.txt`, `raw/ring1_resume_receipt_1802.txt` |

Present approximate check time: 18:04Z. Ring 1 was handed back before the requested deadline.

---

## 2. Hardware root cause found and fixed: indexer `redux.sync.max.u32` stall

**Symptom.** With indexer features enabled, 0.3.1 boots stalled during warmup at ~96% GPU utilization, low power, no Xid. Python faulthandler pointed at the indexer launch, but async CUDA queue semantics made that ambiguous.

**Standalone hardware reproducer (`raw/idx_repro.py`).** Calling the indexer launch path directly on Spark6-lan reproduced the stall for `m=1` and for warmup geometry `m=120, h_q=32, topk=2048, tma=1`, with or without TMA. Skipping top-k still stalled. Staged early-return probes (`NEMO_DEBUG_STAGE`) returned normally through stages 1–4 and stage 50, but hung at stage 5: the block immediately after the per-row warp-finalization loop, at the `__syncthreads()` following the `BlockMax-32` emission. `compute-sanitizer --tool synccheck` timed out without a report.

**Isolation.** The hang depended on the hardware `redux.sync.max.u32` instruction in `sm121_warp_redux_max_u32` (`packages/spark_nemochonk/spark_nemochonk/csrc/sm121_dsa_indexer.cu`). The old host-side fallback was a 5-step `__shfl_xor_sync` maximum tree. Disabling the `redux.sync` branch made the standalone launch complete; restoring it reproduced the hang.

**Fix (`e7261bf`).** `sm121_warp_redux_max_u32` now always uses the warp-converged 5-step XOR-butterfly `__shfl_xor_sync` max. `max(uint32)` is associative/commutative/idempotent, so the result is bit-exact for the ordered-uint32 score encoding used by the indexer. The helper's call sites are warp-uniform. Static test `tests/test_cand6_sm121_dsa_and_indexer.py` was updated to assert the shuffle helper and document the hardware stall; `tests/test_lane_12b_dsa_indexer_tma.py` remains green.

**Hardware validation.** After the fix, the full v4 launch passed for `m=1`, `m=120 h_q=32 topk=2048 TMA`, and the TP-sharded `m=40` warmup shape. The rebuilt candidate booted with `SM121_INDEXER`, `SM121_INDEXER_PROLOGUE`, `SM121_INDEXER_TP_SHARD`, and `SM121_TMA_INDEXER` all enabled. The 32k needle passed 5/5 (`found=5, missed=[]`).

**Limit of the claim.** This is a reproducible SM121/GB10 hardware stall in this kernel's `redux.sync.max.u32` use; the exact microarchitectural cause was not established. Other `redux.sync` uses (e.g. MoE router) were not shown to stall. The fix is validated on hardware for the indexer shapes tested and on host simulation; it is not a full-suite lossless qualification.

---

## 3. Unresolved blocker: zero-skip TMA MoE

The zero-skip TMA MoE specialization (`VLLM_NEMOCHONK_ZERO_SKIP_TC_FC2=1` with SM121 TMA MoE TC on) still stalls at `M=2048` (32k needle warmup). The audit found byte-counts and barrier phases consistent; suspects include missing `fence.mbarrier_init.release.cluster` and fc1 stage-reuse async-proxy ordering, but no deterministic root cause was proven. For this experiment the candidate config disables only SM121 TMA MoE TC:

```
VLLM_NEMOCHONK_SM121_TMA_MOE_TC=0
```

with FC2 zero-skip TC left on. The non-TMA TC path passes the 32k needle 5/5. This is a **workaround, not a fix**; the TMA MoE path must not be enabled for deployment until root-caused and qualified. The source is unchanged from 0.3.0 in `zero_skip.cu`; the audit report suggests a minimal guard on TMA selection (`BM == 16`, not the `BM == 64` used at `M > 256`) as a candidate mitigation to evaluate, not a confirmed fix.

---

## 4. Results — candidate vs same-session `0.1.2` and vs documented `0.1.2` boots

Conditions: `tp3-triangle`, `spark-nemochonk` 3-node ring, suite `tp3-triangle.json` sha256 `f383b92ecc56…`. Preflight: no external TCP connections; node GPU temperatures <55 °C. Candidate label `031-indexerfix-tmamoeoff-boot1`; reference label `012-ref-restore-1756`; same suite and same-session hardware. Both manifests have `gates: []`; separate standalone 32k needle 5/5 on candidate.

**Drain proof before each suite** (two consecutive samples, `/tmp` logs in `raw/`): `drained=true`, `gateway_drained=true`, `queued=0`, `load=0`, `is_healthy=true` for both candidate and reference. All runs, including failed earlier attempts, are preserved under `raw/`.

| Case | `c` | Candidate agg tok/s | Same-session `0.1.2` agg tok/s | Δ vs same-session ref | Candidate TTFT ms | Ref TTFT ms | Δ TTFT | `0.1.2` B1 / B2 agg tok/s | Δ vs B1 / B2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| decode_short | 1 | 9.51 | 31.29 | **−69.6%** | 804.3 | 744.3 | +8.1% | 33.29 / 33.07 | −71.4% / −71.2% |
| prefill_8k | 1 | 6.98 | 20.64 | **−66.2%** | 9,970.1 | 4,847.6 | +105.7% | 22.17 / 20.43 | −68.5% / −65.8% |
| ctx_32k | 1 | 3.75 | 10.42 | **−64.0%** | 41,401.5 | 17,490.1 | +136.7% | 10.07 / 10.37 | −62.8% / −63.8% |
| ctx_128k | 1 | 1.03 | 3.25 | **−68.3%** | 220,911.0 | 71,842.1 | +207.5% | 3.24 / 3.23 | −68.2% / −68.1% |
| sampled_c1 | 1 | 9.39 | 32.47 | **−71.1%** | 1,300.5 | 862.7 | +50.7% | 34.18 / 32.75 | −72.5% / −71.3% |
| sampled_c4 | 4 | 26.38 | 78.45 | **−66.4%** | 7,062.8 | 3,537.9 | +99.6% | 81.55 / 79.97 | −67.7% / −67.0% |
| sampled_c8 | 8 | 35.78 | 112.27 | **−68.1%** | 11,080.5 | 5,425.1 | +104.2% | 111.52 / 112.02 | −67.9% / −68.1% |
| sampled_c16 | 16 | 45.31 | 148.77 | **−69.5%** | 19,144.4 | 8,452.7 | +126.5% | 149.30 / 147.68 | −69.7% / −69.3% |

Per-stream decode medians (`tok/s`): candidate 9.64 / 9.54 / 9.50 / 9.35 / 9.63 / 7.28 / 5.00 / 3.22; same-session `0.1.2` 32.72 / 33.78 / 36.00 / 36.96 / 34.29 / 23.17 / 17.42 / 11.20 (order as table). Candidate wall times: 53.8 / 36.7 / 68.2 / 248.2 / 53.8 / 77.6 / 114.5 / 180.8 s. Reference wall times: 16.4 / 12.4 / 24.6 / 78.7 / 15.8 / 26.1 / 36.5 / 55.1 s.

**Interpretation.** The regression is broad and roughly uniform (64–71%) across single-stream decode, prefill-heavy, long-context, and 4/8/16-concurrent sampled cases; TTFT worsens 8–208%. This is not a single geometry or single noisy case. Same-session reference matches the documented `0.1.2` baseline (31.29 vs 33.29/33.07 agg single-stream) within normal boot spread, so the slow candidate numbers cannot be attributed to ambient ring state. No speedup from 0.3.1 can be banked from this arm. Early `0.3.1` results (indexer off, zero-skip TC off) were similarly ~26–45 tok/s aggregate on sampled cases and are not a rescue. Candidate aggregate at `c=16` (45.31) is still below reference single-stream decode, so batching does not recover the gap.

**Why disconnect?** The root cause of this broad regression was not isolated before the deadline. Observed candidate/reference runtime differences: candidate uses 12 GiB KV reservation vs 8.62 GiB, `max_num_seqs=24` vs 16, `max_cudagraph_capture_size=96` vs 64, and 0.3.1 enables additional SM121/overlap/prefetch defaults; MTP config is the same (`num_spec_tokens=3`, per-batch `[[1,2,3],[3,64,2]]`, autoregressive speculator captured on both). `SM121_TMA_MOE_TC=0` leaves the candidate on the non-TMA TC path. Uniform ~3× decode slowdown suggests a global path regression (e.g. a disabled/failed fast path or an enabled-by-default 0.3.1 feature), not the indexer fix; this is a hypothesis for the next window, not a finding.

**Other banked arm (`031-noindexer-nozs-boot1`, 16:19Z).** With indexer off and zero-skip TC off, full suite was also much slower: decode_short 9.34, prefill_8k 6.64, ctx_32k 3.61, ctx_128k 1.24 (TTFT 179.3 s), sampled c1 9.31, c4 25.96, c8 34.81, c16 44.34 agg tok/s; 32k needle 5/5 at 9.6 decode. Receipt: `raw/manifest_031_indexeroff_nozs_boot1.json`. This confirms the slowdown predates the indexer fix.

---

## 5. Boot and conditions

Candidate (`031-indexerfix-tmamoeoff-boot1`, image tag `spark-nemochonk:0.3.1`, branch head `e7261bf`):
- Node image IDs from manifest preflight: Spark6-lan `sha256:c2839c9a657c2379c07dbec8644eb87c14a59e1eb4d7dc2501115501082c679c`; Spark4 `sha256:f02296708c263dbadaec65c407ec453015824702e1fe40f402006cee543c480b`; Spark5 `sha256:8c86b42f813b24d794800a19d4f5bea7675ff277307ec7a902f900548692a307`.
- Preflight: temps 43.8 / 42.8 / 41.9 °C; `MemAvailable` 7.88 / 9.13 / 9.22 GiB; SM clocks 2177 / 2177 / 2190 MHz; power 8.34 / 9.52 / 7.33 W.
- Startup (`raw/031_fix3_indexer_on_head.log`): weights 55.68 s then 1.29 s; model loading 82.84 GiB in 89.79 s; initial free memory 112.28 GiB; KV 12 GiB reservation → 1,477,287 tokens; packed lm_head outliers 101,242, cert2; graphs 7 s; worker startup 125.0 s.
- Reference (`012-ref-restore-1756`, image tag `spark-nemochonk:0.1.2`):
  - Node image IDs: Spark6-lan and Spark4 `sha256:877bee454aa277b718b7a64621cb2e71cbea4156cb3c5d28cd057b09a599aad0`; Spark5 `sha256:5985dc7c0759315f189581e22bd82f4f13713b575bee224070112030ddeeb261`.
  - Preflight: temps 43.8 / 42.5 / 42.8 °C; `MemAvailable` 6.36 / 7.73 / 7.71 GiB; clocks 2177 / 2177 / 2190 MHz; power 8.31 / 9.48 / 7.35 W.
  - Startup (`raw/012_ref_head_restore.log`): weights 48.90 s then 1.33 s; model loading 88.8 GiB in 71.85 s; initial free memory 112.43 GiB; KV 8.62 GiB reservation → 1,061,735 tokens; packed lm_head outliers 101,242, cert2; graphs 5 s; worker startup 104.4 s.
- `bin/spark bench --suite tp3-triangle` was the only reportable benchmark harness used; both runs exit 0 and wrote complete manifests. No benchmark was run on an undrained ring.

---

## 6. Image build and provenance caveat

- The fixed image was built on Spark6-lan from `e7261bf`; local Docker Desktop was unavailable. Build log: `raw/build_image_031_fix3_remote.log`, image tag `spark-nemochonk:0.3.1`, head ID `sha256:c2839c9a…`.
- Full image transfer to workers was attempted and was too slow (>5 min for ~3 GB, stalled); it was cancelled. Spark4's local rebuild was cancelled; Spark5 lacked prepared contexts.
- Worker images (`f0229670…`, `8c86b42f…`) are **derived images**: `FROM spark-nemochonk:0.3.1` plus the new `/opt/spark-nemochonk/libsm121_dsa_indexer.so` extracted from the head-built image (sha256 `830daf1f…`). All other layers are the prior 0.3.1 image layers, which match the head build base. `bin/spark bench` preflight validates image labels, not digests; the actual per-node image IDs above were recorded in the manifest. This is not a full registry/`cluster sync` OCI distribution and should be treated as a local derived-image qualification run.
- No code or config was changed during either the candidate or reference benchmark. The worktree was clean at `e7261bf` except untracked experiment receipts; config is the canonical 0.3.1 `config/cluster.json` plus only `VLLM_NEMOCHONK_SM121_TMA_MOE_TC=0`.

---

## 7. What is and is not established

**Established**
- The indexer warmup/boot hang was a real hardware stall at `redux.sync.max.u32`; the shuffle-max helper fixed it bit-exactly on hardware (standalone shapes and full candidate boot).
- With the fix and TMA MoE off, 0.3.1 boots, passes the 32k needle 5/5, and completes the full `tp3-triangle` suite.
- 0.3.1 `e7261bf` in this configuration is 64–71% slower than `0.1.2` across all suite cases; it is not a speed candidate.
- `0.1.2` was restored, verified READY, benchmarked same-session, and Ring 1 was resumed to StarGate at 18:02:58Z.

**Not established / limitations**
- Only **one** candidate boot and one same-session reference boot were taken; this is not a 2-boot A-B-A qualification and no promotion is claimed.
- Candidate manifest has `gates: []`; only a standalone 32k needle gate (5/5) was run. Full `toolcalls` gate, full lossless/0-ULP qualification, and a freeze manifest were not run on this candidate.
- TMA MoE zero-skip root cause is unresolved; `SM121_TMA_MOE_TC=0` is a workaround. Do not enable TMA MoE TC for deployment.
- The root cause of the broad 0.3.1 slowdown is not isolated.
- `test_cand6_sm121_dsa_and_indexer.py` (4 tests) and `test_lane_12b_dsa_indexer_tma.py` (17 tests) pass after the fix; the full 866-test suite was green on `f1e3ccf` before the final commit and was not re-run on `e7261bf` (host-only tests; no GPU available on the M3 host).
- No per-token MTP acceptance telemetry was captured; MTP config and speculator capture matched on both arms.
- Pre/post-bench full thermal time series was not captured; preflight temperatures, clocks, and power are recorded above. Bench runs were contention-free with no user traffic (ring drained before each suite and preflight confirmed no external TCP connections).
- No formal freeze/deployment was performed. 0.3.2 worktree was not touched and does not contain the indexer shuffle fix or TMA-fence hardening.

---

## 8. Next steps (next ring window)

1. **Isolate the ~3× regression before any new speed claim**: same-session A/B over 0.3.1 feature defaults (`SM121_SP_MOE_OVERLAP`, L2 prefetch, GDP/wide-residual, router, TMA MoE off vs on) or bisect commits between `0.1.2` and `0.3.1`, starting with decode_short only. Use drain proof + `bin/spark bench --suite` per arm.
2. **Root-cause and fix zero-skip TMA MoE** (mbarrier init fence / fc1 stage-reuse ordering / BM64 TMA fanout); only then turn TMA MoE TC back on.
3. Once speed is recovered: 2-boot A-B-A against `0.1.2`, full gates (`toolcalls`, 128k needle, lossless/0-ULP), freeze manifest, then deployment review. Keep Ring 1 on `0.1.2` until then.
4. Carry the indexer hardware finding (`redux.sync.max.u32` stall on GB10/SM121) into 0.3.2 and any other SM121 redux consumers; consider auditing the MoE router's redux use separately.

---

## 9. Receipts index (this directory)

- `README.md` — this report.
- `summary.json` — machine-readable arm results, deltas, conditions, limitations, and restore state.
- `ring1_resume_receipt_1802.txt` — StarGate resume proof and health check.
- `ring1_post_check_1805.txt` — post-resume health recheck (18:05:58Z; all three containers running `0.1.2`).
- `raw/` — complete logs and manifests for every candidate attempt, including failed boots, hangs, build logs, reproducer, drain proofs, needle results, same-session reference manifest/log, and restore logs. Key files listed in the timeline above.
- Worktree commit: `e7261bf` on `feat/0.3.1-consolidated` (pushed to `origin`).
- Reference commit: `fe74a61` (`0.1.2`, `ref-012` worktree).

*No promotion, freeze, or deployment was performed.*
