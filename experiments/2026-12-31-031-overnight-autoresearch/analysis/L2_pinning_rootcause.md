# L2 persistence/pinning root cause — 031 overnight (`tp3-triangle`, Ring 1)

**Scope:** read-only investigation of `wave12-031-consolidated` at HEAD `9cd811e`
(`fix/031-mtp-graph-roots-20261230`). No source was edited or committed; this file is
the only artifact.

**Bottom line:** the 20–35% gap between M0 and L0 is caused by the **18 MiB
persisting-L2 set-aside and the stream-pinning path that configures it**, both new
relative to the 0.1.2 reference. The 18 MiB set-aside is 75% of GB10's 24 MiB L2 and
is installed only when `VLLM_NEMOCHONK_L2_PIN_STREAMS=1`
(`fused_roce_wideresidual.py:387–404`, `:1589–1593`). The marked persistent window
itself is tiny (`P_streams`: 1.031 MiB at M=16, 3.094 MiB at M=48), while the
0.1.2-era weight prefetcher needs roughly 15 MiB of normal L2 for its FFN burst.
Prefill_8k TTFT almost doubled even though no pinned consumer runs for M > 48,
which points at the device-level reservation as the dominant cost.

**Recommended fix:** disable `L2_PERSIST_LIMIT_MB` and `L2_PIN_STREAMS` by default
(two-line config change below), keep `L2_PREFETCH=1`, and run the single-flag arms
in §6 to attribute the two effects before deciding whether any capped form of
pinning is worth keeping. This reproduces the L0 arm that already recovered
29.24 / 19.89 / 71.59 tok/s and leaves the 0-ULP contract, the 2 GiB guard, and
TMA MoE (`VLLM_NEMOCHONK_SM121_TMA_MOE_TC=0`) untouched.

---

## 1. What the switches are and what changed vs 0.1.2

### 1.1 Implementation map

| Control | Where | Default / effect |
|---|---|---|
| `VLLM_NEMOCHONK_L2_PIN_STREAMS` | `packages/spark_nemochonk/spark_nemochonk/fused_roce_wideresidual.py:69–71` | Code default `"1"`. Enables the whole feature: warmup configures the persisting-L2 limit, allocates `_PINNED_STREAMS_ARENA`, and routes `update is not None` WideResidual calls in place. |
| `VLLM_NEMOCHONK_L2_PERSIST_LIMIT_MB` | `fused_roce_wideresidual.py:95–100` | Code default `"18"`. Passed to `frwr_configure_persisting_l2`, which calls `cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, min(prop.persistingL2CacheMaxSize, target))` (`csrc/fused_roce_wideresidual.cu:2562–2586`). |
| `VLLM_NEMOCHONK_L2_PIN_STREAMS_MAX_M` | `fused_roce_wideresidual.py:91–92` | Default `48`. Only M ≤ 48 streams are pinned; M > 48 returns `None` from `_can_pin_streams_tensor` (`:478–481`). |
| `VLLM_NEMOCHONK_L2_PREFETCH` (+ `CTAS`, `MAX_TOKENS`, budgets) | `packages/spark_nemochonk/spark_nemochonk/l2_prefetch.py:41–75`, `:402–423` | Default on for SM≥12 when unset. Pre-existing 0.1.2 feature; `CTAS=4`, `MAX_TOKENS=16`, `WO_MB=0` in the 0.3.1 config. |

Key code paths:

- **Budget setup:** `L2_PERSIST_LIMIT_MB` is only consulted inside
  `ensure_persisting_l2_configured`; that function returns `False` immediately when
  `L2_PIN_STREAMS` is off (`fused_roce_wideresidual.py:389–393`), and all three call
  sites are gated on pin being enabled (`:519`, `:541`, `:1589–1593`). **Therefore
  `L2_PERSIST_LIMIT_MB` is not an independent toggle when `L2_PIN_STREAMS=0`.**
- **Arena and marking:** `_PINNED_STREAMS_ARENA` is `fp32[48, 16896]` = 3,244,032 B
  = 3.094 MiB (`:424–453`). At M=16 it is 1.031 MiB, at M=1 it is 66 KiB.
- **Copy + pin:** `prepare_pinned_streams_for_read_only` copies `streams` into
  `P_streams[:M]` with a launch-attached access-policy window
  (`:513–529`; APW at `csrc/fused_roce_wideresidual.cu:2633–2648`).
- **In-place consumers:** 92 consumer launches run with
  `in_streams == new_streams == P_streams` and attach the same APW
  (`:1790–1810`; `csrc/fused_roce_wideresidual.cu:2930–2944` and `:3226–3240`).
  `hitRatio=1.0`, `hitProp=cudaAccessPropertyPersisting`,
  `missProp=cudaAccessPropertyStreaming`.
- **Reset:** `reset_persisting_l2_stream_policy` (`:407–421`) clears the *stream*
  attribute and calls `cudaCtxResetPersistingL2Cache()` in C
  (`csrc/fused_roce_wideresidual.cu:2593–2610`). `L2Prefetcher.maybe_reset_for_prefill`
  then calls `cu.cuCtxResetPersistingL2Cache()` a **second** time
  (`l2_prefetch.py:283–302`). The reset threshold is
  `max(l2_prefetch_max_tokens, l2_pin_streams_max_tokens)` = 48 when pin is on,
  16 when off (`l2_prefetch.py:55–65`).

Note: `VLLM_NEMOCHONK_L2_PIN_STREAMS` means pinning the **3 FP32 WideResidual
residual streams** (`P_streams`), not pinning CUDA streams. The name “stream-pinning”
in the running results is shorthand for this tensor.

### 1.2 Lineage: 0.1.2 → 0.3.1

- **0.1.2** (`candidate-1` tag) `config/cluster.json` has only
  `VLLM_NEMOCHONK_L2_PREFETCH: "1"` (line 128 of that blob). No
  `L2_PERSIST_LIMIT_MB`, `L2_PIN_STREAMS`, or `L2_PIN_STREAMS_MAX_M` exist; the
  `fused_roce_wideresidual.py` file is absent from that tree. The 0.1.2 prefetcher
  was 1-CTA/fixed and `L2_PREFETCH_MAX_TOKENS` defaulted to 64.
- **Wave 9 / 0.2.8** introduced all three flags plus the 18 MiB limit and in-place
  pinning in commit `9bc4111` (`feat(wave9): ... 18MiB L2-pinned WideResidual ...`).
  `git show 9bc4111 -- config/cluster.json` adds exactly lines 159–161
  (`18`, `1`, `48`). The same commit added the APW / arena / reset code to the C++
  ABI v2 library. The only documented verification in-tree is 0-ULP correctness
  (`scripts/probe_sm121_wave9.py:1875–1939`, `tests/test_028_...`); I found **no
  recorded throughput A/B** for pinning before the overnight run.
- **0.3.1** (`config/cluster.json:159–165`) carries `18 / 1 / 48` unchanged and
  sets the newer prefetch tuning (`CTAS=4`, `MAX_TOKENS=16`, `WO_MB=0`). So relative
  to 0.1.2, the new L2 machinery in 0.3.1 is the **persisting-L2 reservation and
  pinning path**, plus a changed prefetch tuning. M0 vs L0 holds the prefetch
  tuning constant, so prefetch cannot explain the M0→L0 recovery.

**Guard mismatch (secondary):** the canonical config sets
`VLLM_HUMMING_BATCH_INVARIANT=1`; `_can_pin_streams_tensor` checks only
`envs.VLLM_BATCH_INVARIANT` (`fused_roce_wideresidual.py:484–488`), which the
`0009-humming-batch-invariant-env.patch` does not set. Pinning is therefore active
in M0 despite batch-invariant mode. (Tests show the pinned path is 0-ULP, so this is
a performance/guard-consistency issue, not a correctness finding.)

---

## 2. Mechanism: why an L2 reservation/pin can cost 20–35%

### 2.1 Proven facts from code

1. GB10 L2 is 24 MiB (`csrc/fused_roce_wideresidual.cu:4`, `l2_prefetch.py:2`).
   The requested persisting set-aside is 18 MiB = **75% of L2**, clamped only to
   `prop.persistingL2CacheMaxSize` (`csrc/fused_roce_wideresidual.cu:2580–2585`).
   NVIDIA's own guide uses `min(0.75 * l2CacheSize, persistingL2CacheMaxSize)` as the
   maximum example; this code takes that maximum at startup.
2. CUDA documents that persisting accesses have prioritized use of the set-aside,
   “whereas normal or streaming accesses to global memory can only utilize this
   portion of L2 when it is unused by persisting accesses”; after
   `cudaCtxResetPersistingL2Cache()`, subsequent data “can now benefit from full L2
   in normal mode” (CUDA Programming Guide §4.15.1/§4.15.4,
   <https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/l2-cache-control.html>).
3. The APW-marked persistent footprint is only `P_streams[:M]`: ≤ 3.094 MiB at
   M=48, 1.031 MiB at M=16. The 18 MiB set-aside is sized roughly for the *weight
   prefetch* (`15.26 MiB` FFN + `1.03 MiB` streams) per the header comment
   (`fused_roce_wideresidual.py:5–20`). The weight prefetcher uses PTX
   `createpolicy.fractional.L2::evict_last` + `cp.async.bulk.prefetch.L2`
   (`csrc/l2_prefetch.cu:36–46`, `:85`, `:105`), not an access-policy window; its
   FFN/NEXT budgets are 16 MB / 14 MB decimal (15.26 / 13.35 MiB,
   `l2_prefetch.py:68–75`, `:421–423`), with WO disabled by config.
4. **Prefill runs with the pin path inactive.** In `prefill_8k` the prompt is 6467
   tokens, chunked at 2048 (`max_num_batched_tokens=2048`); all chunks are M > 48
   (683-token shards under sequence parallel are still > 48), so
   `_can_pin_streams_tensor` rejects them and `L2Prefetcher.issue` rejects M > 16
   (`l2_prefetch.py:304–311`). The only persistent-state feature left during those
   forward passes is the 18 MiB `cudaLimitPersistingL2CacheSize` installed at
   warmup (plus one prefill reset).

### 2.2 Ranked hypotheses

- **H1 — dominant: the 18 MiB set-aside starves normal L2, especially the
  prefetched FFN sweep.** With 75% of L2 reserved, the normal/streaming working set
  (KV cache, attention/shared-expert weights, activations, gammas, the unconsumed
  tail of prefetched weights) has at most ~6 MiB guaranteed capacity and fewer
  effective ways, while the prefetch's `L2::evict_last` lines compete for the same
  pool. This is consistent with the observed slow prefill (where no pin kernel
  runs on the main trunk; see the small-M MTP-draft caveat in §7) and with the
  fact that disabling the limit restores prefill. Whether PTX
  `evict_last` prefetch lines count against the APW set-aside or only the APW lines
  do, the reservation removes a large fraction of L2 from normal traffic compared
  with 0.1.2, which reserved none.
- **H2 — secondary / decode-only: the pin path itself adds overhead.** Per step M0
  runs one extra Block-0 copy kernel into `P_streams` (67 KiB at M=1), marks up to
  1.03–3.09 MiB as sticky persisting, and attaches an APW to 92 consumer kernel
  launches (the baseline consumer is out-of-place with no APW). Sticky persisting
  lines are documented to survive long after use and are only cleared on the
  prefill reset. This adds launch-attribute/copy cost and a small L2 footprint; it
  cannot explain prefill, but may contribute to the ~17% decode slowdown.
- **H3 — secondary: double context-wide reset and reset-threshold change.** 0.3.1
  calls `cudaCtxResetPersistingL2Cache` inside the C reset and again from Python
  (`l2_prefetch.py:290–301`), whereas 0.1.2 called it once. The reset threshold
  also rises from 16 to 48 when pinning is on. This is a one-time transition cost
  per decode→prefill change and is too small to explain a 4.8 s TTFT delta, but it
  is a real regression and an easy cleanup.
- **H4 — unlikely: cache-set conflicts from the APW address window alone, or CUDA
  stream-ordering races.** The APW is launch-scoped, and the stream-level reset in
  the C helper does not clear launch attributes; the context reset is what actually
  demotes the lines. No log evidence of stream races or CUDA errors was found.
  Thermal/clock effects are ruled out (identical preflight clocks, §3).

---

## 3. Hardware evidence from the overnight raw data

### 3.1 M0 vs L0 are a clean two-flag comparison

- Rendered env diff between the two manifests shows **only**:
  `VLLM_NEMOCHONK_L2_PERSIST_LIMIT_MB 18 → 0` and
  `VLLM_NEMOCHONK_L2_PIN_STREAMS 1 → 0`. The generated arm configs
  (`config/arm-sharedoff.local.json` vs `config/arm-sharedoff_l2pinoff.local.json`)
  differ only in those two lines.
- Same runtime image (`spark-nemochonk:0.3.1`, built from revision `9130ee5`), same
  suite sha (`a7a10f7…` screen), same `MTP_SHARED_CERT2=0`, same `L2_PREFETCH=1/4/16/0`.
  (Harness HEAD moved from `9130ee5` to `fbf0216` between the M0 receipt and the
  later arms; that commit only fixed the login-shell cluster-start trap, not
  serving runtime code.)
- Preflight GPU clocks: M0 2184 / 2177 / 2190 MHz; L0 2177 / 2177 / 2190 MHz.
  Preflight `MemAvailable` 5.93–8.27 GiB; no thermal or memory-guard event. So the
  difference is not clock, thermal, acceptance, or image.

Manifests:
`raw/manifests/2026-12-31T040038Z-M0-sharedoff-0400-screen-suite.json`,
`raw/manifests/2026-12-31T043305Z-L0-sharedoff-l2pinoff-0431-screen-suite.json`.
Receipts: `raw/receipt_M0-sharedoff-0400.txt`,
`raw/receipt_L0-sharedoff-l2pinoff-0431.txt`.

### 3.2 Measured effect (screen suite; sampled rows are T=0 here, reference rows T=1)

| Case | M0 (pin+reservation) | L0 (both off) | M0→L0 | 0.1.2 ref |
|---|---:|---:|---:|---:|
| decode_short | 24.76 tok/s | **29.24** | +18.1% | 31.46 |
| prefill_8k | 13.26 tok/s | **19.89** | +50.0% | 20.39 |
| sampled_c1 | 27.05 tok/s | **32.38** | +19.7% | 32.85 (T=1) |
| sampled_c4 | 55.16 tok/s | **71.59** | +29.8% | 80.89 (T=1) |
| decode_short TTFT | 785.3 ms | **481.7 ms** | −38.7% | 483 ms-ish |
| prefill_8k TTFT | 9913.7 ms | **5133.3 ms** | −48.2% | 4840 ms (canonical) |
| sampled_c1 TTFT | 1283.8 ms | **698.0 ms** | −45.6% | — |
| sampled_c4 TTFT | 7876.5 ms | **4558.9 ms** | −42.1% | — |
| per-stream decode speed, decode_short | 25.69 | **30.01** | +16.8% | — |
| MTP mean acceptance / rate | 2.44 / 50.6% | **2.51 / 51.2%** | ~flat | 2.39 / 51.7% |

Source: `RESULTS.md:54–57` and the two manifests; raw acceptance
`raw/acceptance_M0-sharedoff-0400.json` / `acceptance_L0-sharedoff-l2pinoff-0431.json`
(weighted 2.396 vs 2.419, both ~48.0% rate) confirm acceptance is not the confound.
L0’s recovery was reproduced on the fresh control boot
(`raw/manifests/2026-12-31T050134Z-L0-fresh-control-0500-tp3-triangle.json`;
`RESULTS.md:201–232`).

### 3.3 What the startup/runtime logs do and do not show

- `raw/head_M0-sharedoff-0400.log` and `raw/head_L0-sharedoff-l2pinoff-0431.log`:
  **0 `ERROR` lines** in both; 97 “Unknown vLLM environment variable” warnings in
  both (all the `VLLM_NEMOCHONK_*` knobs are reported by vLLM’s env validator; this
  is cosmetic and identical across arms).
- The pins’ runtime trace is **not captured**: neither log contains the one-time
  `Initialized fused SM121 ... l2_pin_streams=%s@%dtok/%gMiB` line
  (`fused_roce_wideresidual.py:1595–1612`) or the `[l2_prefetch] Installed ...`
  line (`l2_prefetch.py:566–575`). `spark_nemochonk` logger output is not present at
  the captured level. The only “persistent” line in both heads is
  `[indexer_topk.py:542] Sparse indexer decode top-k backend: persistent` — unrelated.
  Consequently **no launch-count, reservation-size, or APW-count metric exists in
  the raw logs**. Counts in §1/§2 are code-derived, not measured.
- The absence of logs means we cannot prove from logs alone that 18 MiB was
  accepted rather than clamped. The performance pattern does imply an active
  setting: prefill TTFT is ~2× slower in M0 even though no pinned consumer or
  prefetch is active at M > 48, and the only differing action on that path is the
  startup `cudaDeviceSetLimit`. A small runtime log/gauge of the actual
  `cudaDeviceGetLimit` value and pin stats would close this observability gap.

### 3.4 Residual gap after L2 is off — other confounds

L0 does not reach 0.1.2 on every case (decode_short −7%, c4 screen not directly
comparable). The candidate also differs from the 0.1.2 reference in ways unrelated
to L2 (from the same manifests/head logs):

- Runtime sizing: `kv_cache_memory_bytes` 12.00 GiB vs 9.26 GB, `max_num_seqs`
  24 vs 16, `max_cudagraph_capture_size`/capture set 96 vs 64
  (`config/cluster.json:288–290`; reference config and `head_012-ref-0318.log`).
- Candidate target has 391 BF12 linears vs 228 in 0.1.2 (`RESULTS.md:143`).
- The canonical I0 arm (L2 off + SM121 indexer paths off) is a repair still ~3–7%
  behind reference on most cases (`RESULTS.md:155–196`), and the indexer path has a
  separate long-context prefill regression (`RESULTS.md:201–232`).
- The L0 screen ran `sampled_c4` at T=0 whereas the reference row is T=1, so c4
  should be compared on canonical I0/L0 runs, not the screen row.

Thus “persisting L2 is the dominant cause of the 20–35% gap” is well supported;
“L2 accounts for the entire remaining gap” is not.

---

## 4. Recommended fix (smallest, safest)

### 4.1 Primary patch — config default off (2 lines)

```diff
--- a/config/cluster.json
+++ b/config/cluster.json
@@ -156,8 +156,8 @@
-    "VLLM_NEMOCHONK_L2_PERSIST_LIMIT_MB": "18",
-    "VLLM_NEMOCHONK_L2_PIN_STREAMS": "1",
+    "VLLM_NEMOCHONK_L2_PERSIST_LIMIT_MB": "0",
+    "VLLM_NEMOCHONK_L2_PIN_STREAMS": "0",
     "VLLM_NEMOCHONK_L2_PIN_STREAMS_MAX_M": "48",
     "VLLM_NEMOCHONK_L2_PREFETCH": "1",
```

Why this is the right first change:

- It is literally the L0 configuration that already recovered +18%/+50%/+30% on
  the first cold boot and was chosen by the experiment as the functional base.
- `L2_PIN_STREAMS=0` makes `ensure_persisting_l2_configured` a no-op
  (`fused_roce_wideresidual.py:389–393`), so the 18 MiB limit is **not** applied
  even though `L2_PERSIST_LIMIT_MB` is also set to 0 as defense in depth.
- Keeping `L2_PREFETCH=1` preserves the 0.1.2 feature; the earlier claim that
  disabling prefetch is required was never tested and is not supported by L0
  (prefetch stayed on in L0).
- No kernel math changes: the unpinned path is the original out-of-place RoCE +
  WideResidual consumer; 0-ULP verification, the 2 GiB guard, and TMA MoE off are
  untouched.
- Two config-assertion tests must be updated with the config change:
  `tests/test_028_wave9_doorbell_l2pin_sp_vit.py:513–515` (expected `18 / 1 / 48`
  → `0 / 0 / 48`) and `tests/test_cli_and_recipe.py:97–99` (same). Pin-path tests
  still exercise opt-in behavior via code defaults (see §4.2 if those also change).

Optional defense-in-depth: also set
`VLLM_NEMOCHONK_L2_PIN_STREAMS_MAX_M` to `"0"`, so a later accidental
`L2_PIN_STREAMS=1` cannot allocate/pin any streams or re-enable the 18 MiB limit
on its own (the limit would still need `L2_PERSIST_LIMIT_MB>0`). `MAX_M=0` is also
the basis of isolation arm A3 below.

### 4.2 Optional code-default hardening (larger test churn)

If the project wants fail-safe defaults independent of the recipe:

```diff
--- a/packages/spark_nemochonk/spark_nemochonk/fused_roce_wideresidual.py
+++ b/packages/spark_nemochonk/spark_nemochonk/fused_roce_wideresidual.py
@@ -67,13 +67,13 @@
 def is_l2_pin_streams_enabled() -> bool:
-    raw = os.environ.get("VLLM_NEMOCHONK_L2_PIN_STREAMS", "1")
+    raw = os.environ.get("VLLM_NEMOCHONK_L2_PIN_STREAMS", "0")
@@
 def l2_persist_limit_mb() -> float:
-    return max(0.0, float(os.environ.get("VLLM_NEMOCHONK_L2_PERSIST_LIMIT_MB", "18")))
+    return max(0.0, float(os.environ.get("VLLM_NEMOCHONK_L2_PERSIST_LIMIT_MB", "0")))
```

This requires the config-test updates above plus explicit env in tests that assume
the old code defaults: `tests/test_028_wave9_doorbell_l2pin_sp_vit.py:284–287`
(explicitly set `VLLM_NEMOCHONK_L2_PIN_STREAMS=1` and `L2_PERSIST_LIMIT_MB=18` for
that test, then toggle 0 at `:388–390`), and
`tests/test_031_wave12_consolidated.py:240,290` (conditional pin branches need to
check `is_l2_pin_streams_enabled()` or set the env). The pin code stays as opt-in
coverage.

### 4.3 Optional follow-up cleanup — remove the duplicate context reset

This is independent of the default and worth fixing if prefetch stays enabled,
because the double reset now happens even with pinning off (the C reset path still
runs whenever `persist_dirty` is set by `L2_PREFETCH`, then Python resets again):

```diff
--- a/packages/spark_nemochonk/spark_nemochonk/l2_prefetch.py
+++ b/packages/spark_nemochonk/spark_nemochonk/l2_prefetch.py
@@ -290,14 +290,15 @@
-        try:
-            from .fused_roce_wideresidual import reset_persisting_l2_stream_policy
-
-            reset_persisting_l2_stream_policy(self.device)
-        except Exception:  # noqa: BLE001
-            pass
-        try:
-            from cuda.bindings import driver as cu
-
-            cu.cuCtxResetPersistingL2Cache()
-        except Exception:  # noqa: BLE001
-            pass
+        reset_ok = False
+        try:
+            from .fused_roce_wideresidual import reset_persisting_l2_stream_policy
+
+            reset_ok = reset_persisting_l2_stream_policy(self.device)
+        except Exception:  # noqa: BLE001
+            pass
+        if not reset_ok:
+            try:
+                from cuda.bindings import driver as cu
+
+                cu.cuCtxResetPersistingL2Cache()
+            except Exception:  # noqa: BLE001
+                pass
```

(Alternatively remove the `cudaCtxResetPersistingL2Cache` call from
`frwr_reset_stream_access_policy` and keep the Python driver call as the single
reset. The stream-attribute reset in C is also redundant for launch-scoped APWs,
but harmless.)

### 4.4 If the feature is to be retained instead of disabled

Only consider a capped form after the isolation arms show pinning is net-positive:

- `L2_PERSIST_LIMIT_MB=4` with `L2_PIN_STREAMS=1` and `MAX_M=48`: 4 MiB covers the
  3.094 MiB arena, leaving 20 MiB normal L2 instead of 6 MiB. This is the smallest
  “cap the limit” experiment; it must beat the L0 configuration on the canonical
  suite across two clean boots to justify carrying the code.
- Pinning a smaller arena (`MAX_M=16`, 1.031 MiB) with a 2 MiB limit is a lower-footprint
  variant.
- There is no “pin only weights” variant in this code: the weight path is PTX
  `L2::evict_last`, not the persisting APW. The only APW-marked object is
  `P_streams`.

---

## 5. Recommended isolation arms and decision rules

Add these to `make_arm_configs.py` (existing arms `sharedoff_l2pinoff` at `:73–77`
and `sharedoff_l2off` at `:78–83` already cover L0 and L0+prefetch-off):

| Arm | Overrides on M0 (`MTP_SHARED_CERT2=0`) | What it isolates | Interpretation |
|---|---|---|---|
| **A1** | `L2_PERSIST_LIMIT_MB=0` only (pin stays 1) | Pinned kernels/APW **without** the 18 MiB carveout | ≈L0 ⇒ 18 MiB reservation is the cost. ≈M0 ⇒ pin path/APW or its 3 MiB sticky lines dominate. |
| **A2** | `L2_PIN_STREAMS=0` only (limit stays 18) | Sanity check of the gating | Should equal L0 because the limit is gated on pin (`:389–393`); a mismatch would reveal a hidden persist-limit path. |
| **A3** | `L2_PIN_STREAMS_MAX_M=0` (pin on, limit 18) | Reservation **without** any pin kernel/APW: warmup `ensure` still runs (`:1589–1592`), M>0>MAX_M rejects pin (`:478–481`) | ≈M0 ⇒ reservation alone suffices; ≈L0 ⇒ the pin launch path contributes materially. |
| **A4** | `L2_PREFETCH=0` (pin on, limit 18) | Prefetch interaction with the bad state | Separates prefetch's contribution from pinning. |
| **A5** | existing `sharedoff_l2off` (L0 + `L2_PREFETCH=0`) | Prefetch benefit once pinning is off | If A5 ≈ L0, prefetch is neutral; if A5 < L0, keep prefetch. |
| **A6** (only if retaining) | `L2_PERSIST_LIMIT_MB=4`, pin on | Capped carveout covering 3.094 MiB arena | Candidate for a kept feature, must beat L0. |

**Fastest confirming arm:** A1, because A2 is expected to reproduce L0 by
inspection and A1 directly separates “18 MiB reservation” from “pinned
in-place/APW path.” Running A1 and A3 together gives the full attribution: A3
reservation-only, A1 pin-only-without-reservation.

**Protocol/acceptance for any arm:**

- Use `bin/spark bench` on the canonical `tp3-triangle` suite (not the screen
  suite), two clean cold boots per arm (`cand-boot1 → ref → cand-boot2` where
  practical), `< 55 °C`, clocks `≥ 1400 MHz`, 2 GiB guard verified. Report
  `decode_short`, `prefill_8k`, `sampled_c4`, `sampled_c16`, MTP acceptance, and
  TTFTs. Keep all losing arms recorded (AGENTS/Candidate Process).
- Success criterion for the default-off fix: match or beat L0 on canonical
  `decode_short`/`prefill_8k` and acceptance, with no regression in c4/c16 and no
  0-ULP or 2 GiB-guard failure. L0 already gives decode_short 29.43 fresh-control
  vs M0 24.76; the fix is expected to be a clear win, not a marginal one.

---

## 6. Tests and 0-ULP evidence required

**Offline, before touching Ring 1:**

1. `pytest tests/ -q` — full suite (the last recorded run was 940 passing,
   `raw/full_pytest_overnight_final.log`, per `RESULTS.md` end-of-window note).
   Minimum targeted set:
   - `tests/test_028_wave9_doorbell_l2pin_sp_vit.py` — Track 9C 92-sublayer FP32
     `P_streams` 0-ULP, M=49 bypass, toggle cleanly disables pin, config defaults.
   - `tests/test_031_wave12_consolidated.py` — fused RoCE doorbell + WideResidual
     0-ULP with/without pin.
   - `tests/test_lane_fused_doorbell_mtp.py`,
     `tests/test_lane_12c_sp_direct_rs_overlap.py` — pin symbol/ABI presence and
     lane regression.
   - `tests/test_cli_and_recipe.py` — rendered env defaults/config.
2. `bin/spark doctor` and `git diff --check`.
3. `scripts/probe_sm121_wave9.py` live Track 9C (`:1875–1939`) only if keeping
   pinning opt-in; it explicitly asserts `ensure_persisting_l2_configured` and
   in-place 0-ULP on SM121. With the default off this validates the dormant code,
   not the shipping path.

**0-ULP contract:** the default-off change selects the pre-existing out-of-place
RoCE+WideResidual consumer (no APW, no `P_streams`), so no arithmetic changes. The
pinned path’s 0-ULP tests remain valid for opt-in. Before any promotion, run the
project’s normal fresh 0-ULP/no-needle gate; the overnight run did not attempt one
(`RESULTS.md` end-of-window note), so do not claim qualification from this report.

**2 GiB guard / TMA MoE:** the config patch does not touch
`VLLM_NEMOCHONK_SM121_TMA_MOE_TC=0`, memory limits, or guard scripts. Verify the
standard startup/steady guard checks as usual during the next boot.

---

## 7. Open questions / what would falsify this diagnosis

- **Falsifier for H1:** if A1 (`PERSIST_LIMIT_MB=0`, pin still on) recovers to L0
  speed, the 18 MiB reservation is confirmed as the dominant cost and pinning is
  cheap; if A1 stays slow while A3 (`MAX_M=0`, 18 MiB limit only) stays slow, both
  the reservation and pin path contribute. Either outcome supports default-off
  until a capped arm wins.
- **No runtime metric currently proves the applied limit** (`cudaDeviceGetLimit`)
  or counts APW launches per step; adding a one-time INFO log/metric in warmup and
  per-step config would make the next run self-evident. The raw logs only contain
  the cosmetic “Unknown vLLM environment variable” warnings.
- **Exact prefetch interaction** (`L2::evict_last` vs APW set-aside accounting) is
  not observable from these logs. A4/A5 plus a capped A6 arm would establish whether
  the prefetch should keep the full 24 MiB, whether it is neutral, or whether a
  small carveout is safe.
- **Residual 3–7% gap vs 0.1.2** is outside this diagnosis and overlaps candidate
  config differences (12 GiB KV, 24 seqs, 96 capture graphs) and the separate SM121
  indexer regression; do not attribute it to L2 without another isolation pass.
- **Small-M MTP draft calls during prefill** could still enter the pin path even
  though the main 2048/683-token trunk does not. The raw logs do not expose that
  call graph; if A3 (reservation-only) is slow, check for a prefill-time small-M
  pin call before declaring the reservation the sole cause.

---

### Evidence index

- Implementation: `packages/spark_nemochonk/spark_nemochonk/fused_roce_wideresidual.py`
  (`:69–100`, `:387–421`, `:464–562`, `:1581–1612`, `:1790–1810`),
  `packages/spark_nemochonk/spark_nemochonk/csrc/fused_roce_wideresidual.cu`
  (`:2562–2610`, `:2633–2648`, `:2930–2944`, `:3226–3240`),
  `packages/spark_nemochonk/spark_nemochonk/l2_prefetch.py` (`:51–75`, `:283–328`,
  `:566–599`), `packages/spark_nemochonk/spark_nemochonk/csrc/l2_prefetch.cu`
  (`:36–46`, `:85`, `:105`), `config/cluster.json:159–165`.
- Lineage: `git show 9bc4111 -- config/cluster.json`;
  `git show candidate-1:config/cluster.json` (only `L2_PREFETCH` at line 128);
  `git show candidate-1:packages/spark_nemochonk/spark_nemochonk/l2_prefetch.py`
  (1 CTA, max-tokens default 64, single Python reset).
- Hardware data: `experiments/2026-12-31-031-overnight-autoresearch/RESULTS.md`
  (`:54–57`, `:94–110`, `:155–232`); manifests and receipts named in §3;
  `raw/head_M0-sharedoff-0400.log`, `raw/head_L0-sharedoff-l2pinoff-0431.log`,
  `raw/acceptance_M0-sharedoff-0400.json`,
  `raw/acceptance_L0-sharedoff-l2pinoff-0431.json`.
- CUDA semantics: CUDA Programming Guide §4.15 “L2 Cache Control”
  (<https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/l2-cache-control.html>).
