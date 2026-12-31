# Indexer long-context prefill regression — root-cause analysis (031, 2026-12-31)

Read-only investigation of branch `fix/031-mtp-graph-roots-20261230` at HEAD `9cd811e` (arm receipts ran at `fbf0216`; image `spark-nemochonk:0.3.1`, revision `9130ee5`). No source or config was changed; this report is the only artifact.

## TL;DR

- **The added cost is quadratic in prompt length, and the only quadratic work in the stack is the DSA indexer score/topk kernel** (per prefill chunk it scores `~2048` query rows against up to `N` keys). Measured `L0 - I0` TTFT delta: `0.41 s @ 6467 tok`, `4.66 s @ 24761 tok`, `70.60 s @ 97121 tok`; `delta / N²` is `9.7 / 7.6 / 7.5 ns·tok⁻²`, and `delta / (chunk × N)` is constant at `~1.5e-5 s/tok` (chunks are fixed at `max_num_batched_tokens=2048`). Prologue, TP-shard `all_gather`, and launch overhead are constant per chunk and therefore **cannot** be the primary cause.
- **Most likely culprit among the four flags: `VLLM_NEMOCHONK_SM121_TMA_INDEXER`** — it selects the new 160-thread `L2::evict_first` TMA score kernel (`sm121_indexer_score_kpool_tma_kernel`) instead of the 128-thread `cp.async` SIMT kernel. It is the only one of the four that changes *how the O(N²) score kernel runs* and its cache policy, and it is new in Wave 12B (`d599bbe`) with 0-ULP/functional tests but no prefill performance evidence. The main alternative is that **the custom scalar-FP32 0-ULP score kernel as a whole** (`SM121_INDEXER`, SIMT included) is slower than 0.1.2's Triton indexer at long prefill.
- The current evidence **cannot distinguish TMA from the whole custom score kernel**, because I0 disabled all four flags together. The decisive missing arm is **`SM121_TMA_INDEXER=0` alone** on the L0 base.
- Do **not** "fix" this with `SM121_INDEXER_PROLOGUE=0` or `SM121_INDEXER_TP_SHARD=0`: both are predicted to make long prefill *worse* (gating cascade below). Keep `SM121_TMA=1` (it also gates Sparse-MQA/BF12 TMA); use the indexer-specific switch.
- **Recommended repair:** run `TMA=0` arm; if it recovers most of the 70 s, adopt a **prefill-only TMA gate** (keep TMA for decode) via a 3-line change in `sm121_dsa.py:901-904`; fastest interim default is `config/cluster.json:185` → `"0"`. If `TMA=0` leaves a material residual, set `config/cluster.json:178` (`SM121_INDEXER=0`), which preserves the AOT prologue/q_quant path and matches I0's score path, and treat score-kernel speedup as follow-up.

---

## 1. What each flag controls (facts from source)

All four are read from `os.environ` in `packages/spark_nemochonk/spark_nemochonk/sm121_dsa.py` (defaults `"1"`; `_env_flag`, lines 87-133). `0/false/off/no/""` disables. The reference 0.1.2 tree has no `sm121_dsa.py` at all, i.e. 0.1.2 runs the stock Triton `sparse_attn_indexer` path.

| Flag | Exact gate | What it changes | When it is active in this workload | Fallback / interaction |
|---|---|---|---|---|
| `SM121_INDEXER` | `is_sm121_indexer_enabled()` (`sm121_dsa.py:92-93`) | Master switch for the AoT score+topk kernel: `try_sm121_dsa_indexer_from_metadata` returns `False` at `:738-739`; op/class hooks check it at `:1527` and `:2217`. It does **not** gate the ML5 prologue wrapper or `q_quant_scale_clear`. | Always, for decode and prefill, when custom kernel preconditions pass. | Falls back to stock Triton `sparse_attn_indexer`; AOT prologue/q_quant remain on if `PROLOGUE=1`. |
| `SM121_INDEXER_TP_SHARD` | `is_sm121_indexer_tp_shard_enabled()` (`:96-97`); min tokens `:100-109` (default 96) | Pure-prefill query-row sharding: each rank runs `q_input_norm`/`q_quant`/score+topk on `[rank_s:rank_e)` rows (`~683/rank` at M=2048), then `all_gather(local_topk, dim=0)` and copy (`:1025-1129`, wrapper `:1943-2044`). Also gates `_resolve_ml5_indexer_tp_prefill_plan` (`:1750-1900`). | Only `num_decode_tokens==0`, `num_prefill_tokens>=96`, `tp_size>1`, group has `all_gather`, chunks contiguous, not stream-capture, and `q_tp_shard_offset` matches the rank slice (`:1034-1059`). In this run: 1 request per chunk, M=2048, TP=3 → expected active. | If any condition fails → unsharded full-M custom score on every rank (3× score work at TP=3). |
| `SM121_INDEXER_PROLOGUE` | `is_sm121_indexer_prologue_enabled()` (`:112-113`) | Gates `try_sm121_indexer_q_quant_scale_clear` (`:1191`, M≤65535, also `-1`-fills `topk_indices_buffer`), fused `try_sm121_indexer_prologue` (`:1298`, only M≤64), and **the entire ML5 forward wrapper** (`:1924-1925`). | `q_quant_scale_clear` at every decode/prefill launch; fused prologue only M≤64 (decode). At prefill M=2048 the fused kernel rejects (`:1347`) and the fallback runs separate `q_input_norm` + `wk_weights_proj` + `k_norm_cache_write`. | **Cascade:** `PROLOGUE=0` makes `wrapped_ml5_indexer_forward` return `orig_forward` *before* `tp_plan` (`:1950-1956`), so it disables TP-shard too, and the stock forward then calls the custom score op unsharded. |
| `SM121_TMA_INDEXER` | `is_sm121_tma_indexer_enabled()` = `TMA_INDEXER` **and** `VLLM_NEMOCHONK_SM121_TMA` (`:124-127`) | Selects the 160-thread (`4+1` warp) TMA kernel `sm121_indexer_score_kpool_tma_kernel<R>` (`csrc/sm121_dsa_indexer.cu:808-1280`) instead of the 128-thread `cp.async.cg` SIMT `sm121_indexer_score_kpool_kernel<R>` (`:401-800`). `enable_tma_int` chosen at `:900-904`; host `use_tma` at `csrc:5813-5822`. | Compiled with `-arch=sm_121a` (`docker/Dockerfile:99-100`; asserts `sdsa_has_sm121_tma()==1` at `:331-334`) and k-cache/page stride 16 B aligned, page_size%32==0 (`csrc:5813-5816`). In L0 all conditions hold → TMA kernel is the intended dispatcher. | If unaligned/compiled without TMA → instantiates SIMT kernel. `TMA_INDEXER=0` alone keeps custom score + TP-shard + prologue, only switching to SIMT. |

Notes that matter for interpretation:

- Python passes `row_group=4` for prefill (`sm121_dsa.py:1116,1154`); decode chooses `1/3/4/0` (`_choose_decode_row_group`, `:626-633`). Both kernels compute the same rows with the same fixed `c8=0..7` FMA order (`csrc:609,725` vs `:1119,1200`); only data movement/cache policy differs.
- `_get_indexer_scratch` caps per-device scratch at 128 MiB (`:361-379`; `MAX_SCRATCH_MB`, `:151-153`). At N≈97k, per-row scratch ≈ `400,752 B`, so the C++ tile loop (`csrc:5790-5805`) splits the 683 sharded rows into 3 tiles of 324 rows (`row_blocks=81` → only 81 CTAs vs 144 slots). This affects **both** SIMT and TMA; it does not change the `N²` fit but is a parallel efficiency issue.
- `PROLOGUE` and `TP_SHARD` work per chunk is O(M) or O(1): prologue ops are ~M rows; `all_gather` is 5.59 MB/rank per DSA layer per chunk (`683×2048×4 B`), 12 layers, regardless of context length. They cannot produce a per-chunk cost that grows with N.
- On this branch, the custom score stack is the *only* thing between `prefill` and 0.1.2 that is O(Q×N). Other 0.3.1 paths (SP prefill, L2 persistence, MTP) were isolated separately in this experiment.

## 2. Bench/log evidence (facts)

Arms: `012-ref-0318` (same-session 0.1.2), `L0-fresh-control-0500` (all four indexer flags on, clean fresh boot), `I0-...-0450` and `I0-...-boot2-0453` (all four flags off, clean fresh boots). Manifests under `raw/manifests/`; results in `RESULTS.md:147-224`.

| Case | prompt N | ref TTFT | L0 TTFT | I0 b1 TTFT | I0 b2 TTFT | L0 prompt tok/s* | I0 prompt tok/s* | ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| prefill_8k | 6,467 | 4.84 s | 5.27 s | 4.87 s | 4.76 s | 1,226 | 1,329 | 0.92 |
| ctx_32k | 24,761 | 17.63 s | 22.88 s | 18.22 s | 18.23 s | 1,082 | 1,359 | 0.80 |
| ctx_128k | 97,121 | 72.33 s | 145.48 s | 74.88 s | 74.90 s | 668 | 1,297 | 0.51 |

\* `prompt_tokens / TTFT` from the manifests; includes queue/overhead, so it is directional. It shows the same depth pattern as the indexer work.

Scaling of the `L0 − I0` delta (boot1; boot2 within 0.1 s):

| Case | N | ΔTTFT | chunks = ceil(N/2048) | Δ/ N² | Δ/ chunk | Δ/(chunk·N) |
|---|---:|---:|---:|---:|---:|---:|
| prefill_8k | 6,467 | 0.41 s | 4 | 9.7 ns | 0.10 s | 1.58e-5 s/tok |
| ctx_32k | 24,761 | 4.66 s | 13 | 7.6 ns | 0.36 s | 1.45e-5 s/tok |
| ctx_128k | 97,121 | 70.60 s | 48 | 7.5 ns | 1.47 s | 1.51e-5 s/tok |

`Δ/(chunk·N)` is constant within ~5%: each fixed-size prefill chunk pays a cost linear in the context length it scans, i.e. the score kernel's `queries × keys` work. A per-chunk constant (all_gather, fused/first-launch overhead, prologue) or an O(N) total mechanism does not fit. Decode is unaffected: `decode_short` output 29.43 vs 29.37 tok/s, `sampled_c1` 31.03 vs 30.94, per-stream decode speed equal except `ctx_128k` where L0 was *faster* (33.17 vs 28.74 tok/s). At 8k the quadratic term is small relative to fixed prefill work, hence only +0.4 s.

Log checks:

- **No indexer fallback warnings** in `head_L0-fresh-control-0500_after.log` or either I0 log (no `[sm121_dsa] ... falling back`, no non-zero launch rc). So the custom path launched successfully; the regression is a slow path, not a failed launch/fallback.
- **No explicit indexer dispatch log exists.** The engine logs do not print `use_tma`, `row_group`, TP-shard engagement, TMA bytes/microsteps, or topk path. Activation in L0 is inferred from code + image assert + absence of fallback, not from a dispatch counter. This is a observability gap to fix (see §4).
- The `Unknown vLLM environment variable detected: VLLM_NEMOCHONK_SM121_*` warnings appear for all four flags in **both** L0 and I0 (vLLM's generic env registry does not know package-local env vars; `spark_nemochonk` reads `os.environ` directly). They are not evidence that a flag was ignored. 0.1.2 emits no such warnings because its config does not set them.
- JIT warnings are identical across L0 and I0 (`BuildPrefillChunkMetadataKernel`, `store_cache_checkpoints_kernel`; later `fused_recurrent_gdp_decode_kernel`, `_causal_conv1d_fwd_kernel`), so they are not causal. The indexer is AOT (`.so`), so no Triton JIT for it.
- `scripts/probe_sm121_wave12.py` (TMA-vs-SIMT 0-ULP parity + `cuobjdump` zero-spill audit) exists in the image but **no probe output was recorded in this experiment**; zero-spill/occupancy state of the TMA kernel is unverified for this build.
- Directional prior evidence (confounded, MTP/L2 broken in both): on `e7261bf` (`2026-12-30-031-indexer-redux-tmamoe-boot1`), `indexer-on` was 220.9 s at ctx_128k vs 179.3 s `indexer-off` (all four off), while 8k was 9.97 s on vs 11.81 s off. That pattern (custom indexer helps short prefill, hurts 128k) also points at the O(N²) score path rather than a uniform overhead.

## 3. Mechanism and elimination, flag by flag

**Why depth scaling is the signature of the score kernel.** For a chunk of M=2048 tokens, each row scores keys up to its causal position; cost is `∝ M × N_chunk` and across the prompt `∝ Σ_chunks N_chunk ≈ N²/2`. Both custom score kernels do scalar FP32 FMAs even though both use `row_group=4` to reuse each K superblock across 4 rows (reuse reduces loads, not FMA count). With TP-shard the work is split 3 ways, so the 70 s at 128k implies ≈`4.5 TFLOP/s` per GPU (~17% of GB10 FP32 peak) if TP-shard is active; ~`13 TFLOP/s` (~50% peak) if it silently did not engage. Either way the *shape* is the score kernel.

**TMA kernel (primary hypothesis).** Several depth-amplified mechanisms are present only in this variant:
1. **`L2::evict_first` on reused K pages.** TMA loads use `cp_async_bulk_g2s_evict_first` (`csrc:1027,1034`; helper `csrc/sm121_tma_common.cuh:219-237`). In prefill every `row_group` CTA in the chunk re-reads the same indexer K pages, across 12 DSA layers. The K cache per layer is ~0.85 MB at 8k, ~3.3 MB at 32k, ~12.8 MB at 128k; 12 layers total ~10 / ~39 / ~154 MB against a **24 MiB L2** (recorded in `experiments/2026-12-30-031-live-profile/FEEDBACK_TO_BRIEF_AUTHOR.md:64-68`). Evict-first is the correct policy for streaming sparse-MQA decode but is anti-directional for prefill reuse; it first becomes harmful once the working set exceeds L2 (between 8k and 32k), matching the threshold in the data. Note: logical K traffic at 128k is ~0.65 TB (sharded) → only ~2.4 s at 273 GB/s HBM, so cache misses alone do not explain 70 s; they are an aggravating factor (and evict-first K streams also displace the repeatedly re-read Q tiles). The bulk of the cost must be per-superblock latency/throughput, below.
2. **Per-superblock TMA/mbarrier overhead and shallow pipeline.** Per 32-key superblock the producer warp issues 32 × 128 B `cp.async.bulk` copies (one per lane) + one 128 B scale copy, then mbarrier/fence/`__syncwarp`/arrive; math warps wait on `mbar_full`, fence, 128-thread sync, and arrive on `mbar_empty` (`csrc:998-1280`). Only 2 buffers, and both TMA and math are 3 CTAs/SM. The number of such handshakes per CTA is the number of superblocks scanned, which is linear in N per chunk and quadratic over the prompt — exactly the observed scaling. This is a plausible large stall source (33 small 128 B TMA transactions is a poor granularity; a contiguous 4 KB transfer would be far fewer descriptors).
3. **Possible register spill / occupancy cliff under `__launch_bounds__(160,3)`.** The TMA multi-row math path holds `kf[16]`, `dot0[R]`, `dot1[R]`, `pair_acc[R]` (R=4) under a stricter register cap than the 128-thread SIMT kernel. No spill/occupancy data was captured for this build; `probe_sm121_wave12.py` would answer it offline via `cuobjdump`. If the TMA kernel spills local memory, the penalty is proportional to FMA count → N².
4. **Scratch-cap tiling under-occupancy** (`max_tile_m=324`, 81 CTAs at 97k) affects both variants; it cannot distinguish TMA/SIMT but contributes to the absolute cost and should be addressed after the flag question is settled.

**Custom SIMT score kernel (alternative).** If `TMA=0` still leaves most of the 70 s, then the scalar-FP32 0-ULP SIMT kernel itself is slower than 0.1.2's Triton indexer at long prefill (e.g. Triton can use tensor-core/`tl.dot` math while the 0-ULP contract forces a fixed sequential FMA order here). The 0-ULP constraint explains a real gap; what is unproven is how much of the 70 s is that inherent gap vs TMA-specific overhead.

**TP-shard all-gather — ruled out as primary.** Per DSA layer per chunk, each rank gathers 5.59 MB (`683×2048×4 B`; audit in `ROUND4_SAFETY_AND_AUDIT_NOTES.md:131-140`). 12 layers × 48 chunks = ~3.2 GB total at 128k, and its per-chunk size does not grow with N. It also *removes* 2/3 of score work per rank. Even a slow 10 GB/s backend would cost ~0.3 s total, and the measured per-chunk delta grows 0.10→0.36→1.47 s. Causal load imbalance across ranks is largest at short context and shrinks with depth. Not the cause; and `TP_SHARD=0` alone would put full-M score work back on every rank (worse).

**Prologue — ruled out as primary.** Fused prologue only applies at M≤64 (`:1347`); at prefill M=2048 it falls back to separate norm/projection/k-cache ops. `q_quant_scale_clear` is O(M) including its `-1`-fill of `M×topk` (`csrc:3397-3520`) — per-chunk constant. No dependence on N; measured per-chunk delta is not constant. Also, `PROLOGUE=0` alone disables the wrapper (and TP-shard) before score, so it should be *worse* at long context.

## 4. Recommended fix / default change

**Step 0 (decisive, smallest numeric risk): run one clean single-flag arm `SM121_TMA_INDEXER=0` only** on the L0 base. It keeps the custom AoT 0-ULP score math, prologue, and TP-shard; only data movement changes. Both kernels are bit-identical by design (fixed `c8=0..7` order) and that parity is already asserted (`tests/test_lane_12b_dsa_indexer_tma.py:1069-1155`; hardware probe `scripts/probe_sm121_wave12.py:413-452`). If it recovers the gap (expected ctx_128k TTFT ~75-85 s vs 145 s), adopt the prefill-only gate; if it leaves >~10-15 s residual at 128k, the custom SIMT score kernel is also slower than Triton → adopt `SM121_INDEXER=0`.

**Recommended default (preserves decode TMA and the 0-ULP AoT score path): auto-gate TMA to decode only.**

`packages/spark_nemochonk/spark_nemochonk/sm121_dsa.py:900-904` (`num_prefill_tokens` is already read at `:794-796`):

```python
     if enable_tma is None:
-        enable_tma_int = 1 if (is_sm121_tma_indexer_enabled() and has_tma_hw) else 0
+        # Prefill reuses each indexer K superblock across every row-group CTA in the
+        # chunk; the TMA L2::evict_first path regressed long-prefill TTFT (0.3.1).
+        # Keep hardware TMA for decode/MTP verify; use 128-thread cp.async for prefill.
+        enable_tma_int = 1 if (
+            is_sm121_tma_indexer_enabled()
+            and has_tma_hw
+            and num_prefill_tokens == 0
+        ) else 0
     else:
         enable_tma_int = 1 if (enable_tma and has_tma_hw) else 0
```

(Fallback if a C++-only gate is preferred: `csrc/sm121_dsa_indexer.cu:5822`, add `&& (total_m <= 96)` to `use_tma`; requires image rebuild. Python gate is smaller and needs no `.so` rebuild.)

**Fastest interim default (config only):** `config/cluster.json:185`

```diff
-    "VLLM_NEMOCHONK_SM121_TMA_INDEXER": "1",
+    "VLLM_NEMOCHONK_SM121_TMA_INDEXER": "0",
```

Keep `VLLM_NEMOCHONK_SM121_TMA: "1"` (`:183`), `SM121_INDEXER: "1"` (`:178`), `SM121_INDEXER_PROLOGUE: "1"` (`:179`), `SM121_INDEXER_TP_SHARD: "1"` (`:180`). Do **not** use `SM121_TMA=0` as the lever — it also disables Sparse-MQA and BF12 TMA. Generated arm configs derive from `config/cluster.json` via `make_arm_configs.py`; the canonical file was not edited in this investigation.

**If the TMA arm leaves a residual:** disable the custom score kernel only (`config/cluster.json:178` → `"0"`, leaving `PROLOGUE=1` and `TP_SHARD=1`; TP-shard auto-disables because `tp_plan` requires `INDEXER=1`, while AOT prologue/q_quant stay on). That path is expected to match I0 at long context and is the pre-0.3.x/0.1.2 Triton indexer path. Keep this as the fallback, not the first choice, because the 0-ULP batch-invariant score kernel is a new contract frontier.

**If TMA is to be kept at prefill (follow-up, requires rebuild + benchmark):** replace the indexer TMA loads at `csrc/sm121_dsa_indexer.cu:1027` and `:1034` with cache-all `spark_nemochonk_tma::cp_async_bulk_g2s` (exists at `csrc/sm121_tma_common.cuh:187`), or add a cache-policy parameter and keep `evict_first` only for decode. This is numerically neutral (data-movement only). A second follow-up is a single contiguous TMA copy per 32-key superblock and/or moving the K tile layout to reduce the 32 per-lane 128 B transactions.

**Add dispatch observability (recommended regardless):** log once per `(prefill/decode, M, enable_tma, can_tp_shard, row_group)` the actual selected path, or periodically log `lib.sm121_indexer_last_used_tma()` / `last_tma_microsteps()` / `last_tma_bytes()`. The absence of this is why L0 activation is inferred rather than measured. The counters already exist (`csrc:5695-5712`; consumed in tests at `tests/test_lane_12b_dsa_indexer_tma.py:751-759, 861-879`).

Tests that will need updating with the Python gate: `tests/test_lane_12b_dsa_indexer_tma.py` asserts `last_used_tma() == 1` for M=2048 prefill (around `:1673` and `:1729`); change those to assert `0` (SIMT) for prefill and add a decode (`num_prefill_tokens==0`) assertion of `1`. The TMA-vs-SIMT 0-ULP test (`:1069-1155`) and probe still exercise TMA via explicit `enable_tma=1`/decode.

## 5. Single-flag isolation arms (what confirms it)

All arms on the L0 base: `MTP_SHARED_CERT2=0`, `L2_PERSIST_LIMIT_MB=0`, `L2_PIN_STREAMS=0`, clean cold boot, canonical `tp3-triangle`, drain/restore discipline unchanged. Use `make_arm_configs.py` (add entries next to `sharedoff_l2pinoff_indexeroff`, lines ~89-97) then `run_one_arm.sh <config> <label> config/suites/tp3-triangle.json`.

| Arm | Overrides vs L0 | What it proves | Expected ctx_32k / ctx_128k TTFT |
|---|---|---|---|
| `T0` | `SM121_TMA_INDEXER=0` only | Isolates TMA vs SIMT score path; numerics bit-exact. **Run this first.** | ~18-19 s / **~75-85 s** if TMA dominant; ~140 s if not |
| `I1` | `SM121_INDEXER=0` only (`PROLOGUE=1`, `TP_SHARD=1`, `TMA=1`) | Removes whole custom score kernel while keeping AOT prologue/q_quant; expected ≈ I0; bounds the prologue contribution. | ~18 s / ~75 s |
| `I0` (have) | `INDEXER=0, PROLOGUE=0, TP_SHARD=0, TMA=0` | Reference repair point. | 18.22 / 74.88 s |
| `T0+I0` (optional) | `TMA=0` + `INDEXER=0` | Sanity: should equal I0; if T0 recovers fully, this confirms residual is small. | ~18 / ~75 s |
| `P0` (diagnostic only) | `SM121_INDEXER_PROLOGUE=0` only | Intended to bound prologue cost; actually disables wrapper+TP-shard → full-M custom score on every rank. **Do not ship.** | Expect **worse** than L0 (≈3× score cost; possibly 300 s+ at 128k) |
| `S0` (diagnostic only) | `SM121_INDEXER_TP_SHARD=0` only | Disables sharding but leaves TMA+full-M score on every rank. **Do not ship.** Confirms all-gather isn't the cause (it should get worse). | Expect **worse** than L0 (~3× TMA score work) |
| `T0+evict` (follow-up, rebuild) | TMA with cache-all policy, prefill gated or not | Tests whether `L2::evict_first` is the TMA penalty; if T0 already recovered, this is only needed to re-enable TMA. | ~ or better than T0 at 128k |

Interpretation rules:
- `T0` recovers (ctx_128k ≈75-85 s) → TMA is the culprit → ship prefill gate (and optionally fix cache policy to re-enable TMA later).
- `T0` does not recover but `I1` does → whole custom scalar-FP32 score kernel (SIMT included) is slower than Triton at long prefill → ship `INDEXER=0`, file kernel optimization.
- `T0` partially recovers (e.g. 100 s) → TMA part + residual SIMT-vs-Triton gap; quantify with `I1` and decide whether to keep custom score.
- `P0`/`S0` should be *worse* than L0; if either is better, the gating model in §1 is wrong and the flag actually affects a different path — stop and re-audit.

## 6. 0-ULP verification considerations

- **Switching TMA→SIMT (or prefill gating) is bit-exact by construction**: both kernels use the same strict sequential `c8=0..7` FP32 FMA order and the same tree sums; only loads/orchestration differ (`csrc:609,725` vs `:1119,1200`). Tests assert TMA vs SIMT bitwise-equal topk/scores/bmax at `ext=65536` with ties/NaNs/signed zeros (`tests/test_lane_12b_dsa_indexer_tma.py:1069-1155`), and the hardware probe asserts TMA==SIMT topk 0-ULP and the dispatch counter (`scripts/probe_sm121_wave12.py:413-452`).
- **Cache-policy change** (`evict_first`→cache-all) is data movement only; numerics unchanged.
- **`INDEXER=0` fallback is different**: it drops the AoT 0-ULP score/topk kernel and uses stock Triton `sparse_attn_indexer` (the 0.1.2 production path). It matches 0.1.2 behavior and I0's acceptance (2.39/2.40 vs ref 2.39), but if the qualification contract requires the SM121 0-ULP batch-invariant indexer, this fallback is a contract regression even if benchmark outputs look fine. Prefer the TMA gate; keep `INDEXER=0` as the emergency repair only after an explicit owner decision. Note: `RESULTS.md:257-258` records that no needle or fresh 0-ULP gate was run on the L0/I0 arms, so neither is fully qualified yet.
- **Verification set for whichever change is chosen:** offline `pytest tests/test_lane_12b_dsa_indexer_tma.py tests/test_025_wave6_gemv_indexer_gdp_zeroskip.py tests/test_cand6_sm121_dsa_and_indexer.py tests/test_031_wave12_consolidated.py`; `scripts/probe_sm121_wave12.py` (0-ULP parity + `cuobjdump` zero-spill audit); on Ring 1: 32k needle 5/5, 128k needle, MTP acceptance, 2 clean cold boots (`A-B-A` against 0.1.2 if defaults are to change), keeping `SM121_TMA_MOE_TC=0`.

## 7. Proven vs hypothesis (summary)

**Proven from this experiment/source:**
- The L0−I0 TTFT delta scales as `N²` (`~7.5e-9 s/tok²` at 32k/128k) and per-chunk cost is linear in N (`~1.5e-5 s/tok`); prompt throughput at 128k drops from 1297 to 668 tok/s; decode and sampled cases are essentially unchanged.
- Only the score/topk path has that scaling. TP-shard all-gather, prologue, and fixed per-chunk costs cannot explain it.
- In L0 the intended dispatch is custom score kernel with TMA, TP-shard, and AOT prologue/q_quant; image is compiled `-arch=sm_121a` with `sdsa_has_sm121_tma()==1` asserted; no indexer fallback warnings in logs.
- `PROLOGUE=0` or `TP_SHARD=0` alone would remove the wrapper/TP-shard and are not safe "single-flag" fixes; they are predicted regressions.
- 0.1.2 has no `sm121_dsa.py` and uses the Triton indexer.

**Hypotheses not yet proven:**
- TMA kernel (evict-first + per-superblock TMA/mbarrier overhead and/or spill/occupancy) accounts for most of the ~70 s at 128k. Requires the `TMA=0` arm; no TMA dispatch/timing telemetry or spill audit was captured.
- Residual contribution of the scalar-FP32 0-ULP SIMT kernel vs 0.1.2 Triton. Requires `TMA=0` vs `INDEXER=0` arms.
- Exact ring gain from a prefill gate vs config-only `TMA=0` (decode TMA retention) and whether a cache-policy fix recovers TMA performance. Requires rebuild + bench.
