# 0.3.1 `bb8c70f` — captured-MTP root causes, offline fixes, and Ring 1 test plan (2026-12-30)

**Status: offline fix arm ready for a ring window; NOT hardware-validated, NOT frozen, NOT deployed.**
Ring 1 was left on `spark-nemochonk 0.1.2` and was not touched by this offline span. The zero-skip TMA MoE gate remains **off** in `config/cluster.json`.

- Candidate worktree: `nemochonk-lanes/wave12-031-consolidated`
- Fix branch: `fix/031-mtp-graph-roots-20261230`
- Fix commit: **`bb8c70f`** (`fix(sm121): repair captured MTP idx/metadata/double-sample roots and mbarrier-init fence`)
- Disqualified hardware baseline: **`e7261bf`** (`feat/0.3.1-consolidated`; see [prior arm report](../2026-12-30-031-indexer-redux-tmamoe-boot1/README.md))
- Reference: `0.1.2` at `fe74a61`
- Upstream research note: [online_research_2026-12-30.md](../2026-12-30-031-indexer-redux-tmamoe-boot1/online_research_2026-12-30.md)

---

## 1. Why this offline arm exists

The one qualifying `e7261bf` boot passed the 32k needle 5/5 but ran **64–71% slower than same-session `0.1.2`** on every suite case (`decode_short` 9.51 vs 31.29 tok/s, `c16` 45.31 vs 148.77 tok/s). The logs showed the speculative decoder was effectively not accepting drafts:

| MTP telemetry | `e7261bf` candidate | same-session `0.1.2` |
|---|---|---|
| Mean draft acceptance length | 1.00–1.06 | 2.09–3.25 |
| Average draft acceptance rate | 0–1.9% | 39–75% |
| Accepted tokens / step | 0–3 | up to 3 |
| Per-position acceptance | collapsed | ~0.64–0.875 / 0.36–0.75 / 0.17–0.69 |

A three-token speculative path that accepts ~1 token still pays draft-model, verification, graph, and state-update overhead, so a large slowdown is the expected symptom. This made the MTP fast path the first root-cause target.

The upstream runtime at the image commit (`124544149d2b97548cbac09ded95dbe51da9255f`) differs from the API the candidate's shared-MTP hooks were written against. Five concrete mismatches were found by line-by-line comparison of the pinned `vllm/v1/worker/gpu/spec_decode/` and draft-metadata code. They are fixed in `bb8c70f`.

---

## 2. Confirmed root causes and fixes

### A. Real `idx_mapping` is `int64`, CERT=2 kernels consume `int32`

The candidate stored `spec.idx_mapping` from vLLM and passed its raw `data_ptr()` to C kernels with a hardcoded `int32` stride/layout flag. On the real runtime the tensor is `torch.int64`; the kernels read pairs of adjacent int32 words as one index, corrupting request→slot/row mapping.

**Fix (`cert2_lmhead.py`):**
- `_ensure_spec_idx_mapping_i32` / `_sync_spec_idx_mapping_i32` / `_spec_idx_mapping_c_ptr` maintain a persistent int32 mirror for all CERT=2 call sites (draft screen/compact/packet/scatter, MTP advance, capture dummy state, graph replay).
- `wrapped_spec_propose` syncs the mirror from the live `input_batch.idx_mapping` before each proposal.
- Both `int32` and real `int64` inputs are supported; int32 callers get zero-copy behavior.

### B. Pinned decode graphs already sample and update; fallback sampled twice

Pinned vLLM captures `_fused_multi_step_decode`/`_decode` inside the decode graph, including sampling and `update_draft_inputs`. The candidate's `wrapped_dec_run_fullgraph` still ran the eager sample/update fallback after a decode-graph hit when it did not recognize that, double-advancing draft state. It also attempted to capture its own `G_dec` graphs over the same template space.

**Fix (`cert2_lmhead.py`):**
- Detect the pinned decode API at capture (`_nemochonk_cg_decode_captures_sample`, `_nemochonk_exact_upstream_decode`) and suppress the eager fallback and legacy G_dec interception.
- Only capture `G_dec` for the older backbone-only `_generate_draft` API; pinned decode uses its own already-correct captured graphs.
- `wrapped_prefill` forwards `skip_sample` when the upstream signature supports it.

### C. `G_mega` did not mirror upstream `seq_lens = target - num_rejected`

Upstream `_prepare_decode_inputs` subtracts the number of rejected draft tokens from target sequence lengths before the decode step. `G_mega` replayed with unadjusted `input_buffers.seq_lens`, so the graph read wrong positions/context lengths.

**Fix (`cert2_lmhead.py`):**
- `wrapped_spec_propose` records `num_rejected`, target `seq_lens`, and geometry.
- `_adjust_spec_draft_seq_lens_for_mega` writes `input_buffers.seq_lens[:b_pad] = target_seq_lens - num_rejected` (zero-padded) immediately before `mega_g.replay()`.
- `G_mega` also mirrors upstream step-0/step-1 position and sampling-state advancement via `_emit_mtp_advance_step`.

### D. In-place draft metadata lacked upstream PR #77292 semantics

Pinned vLLM's in-place SparseMQA/indexer draft-metadata update (upstream [PR #77292](https://github.com/vllm-project/vllm/pull/77292)) restores `token_to_req` and refreshes indexer/Kimi packed-decode fields. The candidate's update path skipped those, leaving draft metadata over the target batch's scratch buffers.

**Fix (`sm121_dsa.py`):**
- `update_sparse_mqa_draft_decode_metadata` restores `metadata.token_to_req` from the builder's `arange_buffer`; builder init allocates it if the pinned builder lacks it.
- Indexer builder records `input_slot_mapping` during `build`.
- `update_indexer_draft_decode_metadata_sm121` refreshes `decode.seq_lens`, `decode.block_table`, `decode.indices`, `per_req_decode_lens`, and `decode_lens`; for the Kimi packed builder it recomputes `slot_mapping` with pinned `get_compressed_slot_mapping(..., compress_ratio=1, out=slot_mapping[:n])`.

### E. Fused MTP graphs bypassed per-step builder-scratch refresh

Even with D, the fused graph path skips upstream's per-step `update_draft_decode_metadata` call. Builder-owned views (`token_to_req`, `decode.block_table`, zero-copy `decode.indices`, per-request/decode lengths) can be overwritten by the target model's eager builds between draft proposals, so a replay could read stale scratch values.

**Fix (`cert2_lmhead.py`):**
- `_refresh_spec_draft_metadata_for_replay(spec, b_pad)` restores those fields from the prebuilt metadata entry before every `G_mega`/`G_dec` replay.
- `_discover_full_decode_templates` discovers pinned FULL decode descriptors from `decode_cudagraph_manager._capture_descs`; prefill templates are filtered to FULL only because pinned no longer exposes the old `_generate_draft` path.

### Root-cause map (current branch lines)

| Area | File / symbol | Lines |
|---|---|---|
| int32 mirror + sync | `packages/spark_nemochonk/spark_nemochonk/cert2_lmhead.py` `_ensure_spec_idx_mapping_i32`, `_sync_spec_idx_mapping_i32` | 124–190 |
| MTP advance / seq lens / sampling state | same, `_emit_mtp_advance_step` | 2227 |
| G_mega/G_dec capture | same, `_capture_fused_mtp_multistep_graphs` | 2399 |
| FULL template discovery | same, `_discover_full_decode_templates` | 2904 |
| `seq_lens = target - rejected` | same, `_adjust_spec_draft_seq_lens_for_mega` | 2944 |
| builder-scratch refresh | same, `_refresh_spec_draft_metadata_for_replay` | 2978 |
| replay wrappers / double-sample guard | same, `_install_speculator_cg_replay_wrappers`, `wrapped_pf_run_fullgraph`, `wrapped_dec_run_fullgraph` | 3033, 3041, 3111 |
| propose capture of live batch state | same, `wrapped_spec_propose` | 3242 |
| pinned-vs-legacy capture detection / `skip_sample` | same, `wrapped_capture`, `wrapped_prefill` | 3612 |
| SparseMQA in-place metadata | `packages/spark_nemochonk/spark_nemochonk/sm121_dsa.py` `update_sparse_mqa_draft_decode_metadata` | 2770 |
| SparseMQA builder init patch | same, `_patch_sparse_mqa_metadata_builder_cls` | 2819 |
| Indexer in-place metadata + Kimi slots | same, `update_indexer_draft_decode_metadata_sm121` | 2893 |
| Indexer builder capture of `input_slot_mapping` | same, `_patch_indexer_metadata_builder_cls` | 3057 |

---

## 3. Zero-skip TMA MoE mbarrier fence (hypothesis, hardware-unverified)

The `e7261bf` arm hung at the 32k needle (`M=2048`) whenever `VLLM_NEMOCHONK_SM121_TMA_MOE_TC=1`. The audit had identified a missing proxy-init fence as a strong suspect. `bb8c70f` now emits

```
fence.mbarrier_init.release.cluster;
```

immediately after every `mbarrier.init.shared::cta.b64` in:
- `csrc/zero_skip.cu` `zs_mbar_init` (line 595)
- `csrc/sm121_tma_common.cuh` `mbarrier_init_u64` (line 117), covering the other TMA users (`bf12_unpack_gemm`, `sm121_dsa_indexer`)

Rationale: `mbarrier.init` is generic-proxy; TMA is a separate async-proxy client. Without publishing the initialized barrier to that proxy before a CTA barrier/TMA issue, a TMA can complete against stale barrier state and appear as an indefinite wait.

**Limit of claim.** The M=2048 hang is not hardware-confirmed to be this exact missing fence. The fence is required by the PTX memory model and is host-testable as source presence, but only a real `sm_121a` boot can prove it removes the hang. `VLLM_NEMOCHONK_SM121_TMA_MOE_TC` remains **`0`** until that boot passes. If the hang persists, next checks are the fc1 stage-reuse async-proxy ordering and a `BM=16`-only TMA guard (existing concern documented in the prior arm report).

---

## 4. Offline validation

All tests ran on the M3 host (Apple ARM64, no CUDA/GPU/vLLM). CUDA C++ is host-simulated with `clang++`; the real NVCC/PTX path is not compiled here.

**Full suite:** 872 tests collected; `pytest -q --disable-warnings` exited 0 with all tests passing.
**Repository checks:** `git diff --check` clean; offline `bin/spark doctor` reported `doctor OK (0 warning(s))` for `tp3-triangle`.

**Directly affected suites:**
- `tests/test_031_mtp_graph_root_fixes.py` — 4 new regression tests, all pass:
  - int64 `idx_mapping` mirror + `target - num_rejected` seq lens + builder scratch refresh before G_mega replay;
  - pinned decode-graph fallback does not double-sample, legacy path still does;
  - SparseMQA in-place update restores `token_to_req`;
  - indexer in-place update refreshes decode fields and recomputes Kimi slots via `get_compressed_slot_mapping`.
- `tests/test_lane_1graph_mtp3_cert2.py` — full G_mega/G_dec 0-ULP end-to-end suite parametrized over both `int32` and real `int64` `idx_mapping`; both variants pass.
- `tests/test_lane_zeroskip_tma.py` — TMA 0-ULP parity and source/guard checks pass, including the new fence assertion.
- `tests/test_027_wave8_gdp_cert2_draftmeta_dma.py`, `tests/test_cand6_sm121_dsa_and_indexer.py`, `tests/test_lane_12b_dsa_indexer_tma.py`, `tests/test_022_wave3_tc_bf12_mtp_cert2_pacing.py`, `tests/test_030_wave10_11_consolidated.py`, `tests/test_031_wave12_consolidated.py`, `tests/test_cand4_tc_cert2_and_draft_depth.py`, `tests/test_lane_fused_doorbell_mtp.py` — pass.

Reproduce:

```bash
cd /Users/jordiposthumus/SparkSetup/nemochonk-lanes/wave12-031-consolidated
PYTHONPATH=packages/spark_nemochonk \
  /Users/jordiposthumus/SparkSetup/.m3-test-venv/bin/python \
  -m pytest -q --disable-warnings
```

---

## 5. Ring-ready test plan (requires an explicit free window; do not disturb Ring 1 while the user is active)

Use only the canonical recipe tooling (`bin/spark bench --suite tp3-triangle`, 32k/128k needle gates, drain proofs, manifests). No bespoke benchmark harness. Log exact env, image IDs, and per-position MTP acceptance.

### Phase 0 — build and fingerprint
1. Build candidate image from `bb8c70f`; record image IDs on all three nodes and verify labels. Because the TMA fence changes CUDA source, **confirm the image actually rebuilds** the zero-skip/TMA objects; a stale cached `.so` would invalidate the TMA arm.
2. Verify config is canonical 0.3.1 plus only the intended overrides. Default has `SM121_TMA_MOE_TC=0`, `MTP_SHARED_CERT2=1`, `FUSED_MTP_MULTISTEP_GRAPH=1`, `INPLACE_DRAFT_META=1`.
3. Drain proof before each arm: `drained=true`, gateway drained, queue 0, no external TCP, preflight temps/clocks recorded.

### Phase 1 — C1: fixed candidate, default MTP shared path, TMA MoE off
Run 32k needle 5/5 first (must not hang), then full `tp3-triangle` suite. Capture startup/capture logs (target PIECEWISE/FULL, spec prefill/decode graph counts, any `fused multi-step capture skipped`/`G_dec replay failed` warnings) and MTP telemetry.

Phase 1 is a **diagnostic boot**, not a qualification: the recipe's Candidate Process requires at least two clean cold boots (`boot1`, `boot2`) against an immutable reference (or an interleaved A-B-A) before any promotion. With only one candidate boot, the acceptance/throughput result can validate or falsify the MTP root cause, but it cannot qualify the candidate.

**Root-cause validation gate:**
- MTP mean acceptance recovers to roughly the `0.1.2` range (2.1–3.25), avg rate 39–75%, per-position ~0.64–0.875 / 0.36–0.75 / 0.17–0.69; accepted tokens up to 3.
- Output lengths normal; no freeze/hang.
- Decode throughput recovers from the −65–70% deficit; compare every case against a same-session `0.1.2` reference boot.

If acceptance recovers but TTFT still shows the prior +100–200% prefill/long-context regression, the MTP root cause is confirmed but a separate target/prefill regression remains — do not promote yet; use the flag matrix below or commit bisect.

### Phase 2 — diagnostic matrix if C1 still shows collapsed acceptance

Run one cold boot per arm, capturing the same logs and MTP telemetry. Priority order:

| Arm | Override (on top of canonical, TMA MoE off) | What it isolates |
|---|---|---|
| C2a | `VLLM_NEMOCHONK_MTP_SHARED_CERT2=0` | Disables all candidate shared-MTP hooks; uses upstream draft lm_head/eager graph. If acceptance recovers, remaining bug is in the shared-MTP path. If acceptance is still collapsed, the problem is outside shared MTP (target graph, sampler/engine, or another default feature). |
| C2b | `VLLM_NEMOCHONK_FUSED_MTP_MULTISTEP_GRAPH=0` (shared on) | Disables `G_mega`/`G_dec` fused multi-step replay. If acceptance recovers, inspect the fused graph path first. |
| C2c | `VLLM_NEMOCHONK_INPLACE_DRAFT_META=0` (shared on) | Isolates the in-place SparseMQA/indexer update path. |
| C2d | `MTP_SHARED_CERT2=0` + `FUSED_MTP_MULTISTEP_GRAPH=0` + `INPLACE_DRAFT_META=0` | Clean “no candidate shared MTP fast path” comparison against `0.1.2`. |
| C2e | shared on + `VLLM_NEMOCHONK_MTP_FUSED_PROLOGUE=0`, then `VLLM_NEMOCHONK_MTP_FUSED_ROCE_NORM=0` | Only if shared path still shows stale/corrupted draft hidden states after A–E are ruled out. |

Note: C2a also disables the wrappers from `bb8c70f`, so it is the cleanest split between “shared-MTP code” and “everything else”.

### Phase 3 — TMA MoE fence validation

Only after Phase 1/2 has a stable candidate configuration:
1. Boot with `VLLM_NEMOCHONK_SM121_TMA_MOE_TC=1` (all other flags unchanged) and run the 32k needle (`M=2048`) as the first real request. Watch for warmup hang; capture `cuda-gdb`/watchdog evidence if it hangs again.
2. If needle passes 5/5, run the full suite plus 128k needle/lossless gates per recipe.
3. If it still hangs, keep `SM121_TMA_MOE_TC=0` for the candidate, preserve the fence commit (it is still architecture-correct), and implement/inspect the fc1 stage-reuse ordering or BM=16-only guard in the next offline arm.

### Promotion gates

No promotion/freeze/deploy from this offline arm. A candidate needs, at minimum:
- Phase 1 MTP acceptance restored and no hang;
- same-session A-B-A (or the recipe's required multi-boot protocol) against `0.1.2`, with no case regression beyond noise and banked wins;
- full toolcalls/lossless/0-ULP gates, 32k and 128k needle;
- freeze manifest and user approval. Keep Ring 1 on `0.1.2` until then.

---

## 6. Remaining risks and open questions

1. **No GPU/ring validation of any fix.** Pinned-vLLM classes and descriptors are faked in host tests. Real `_capture_descs` contents, `BatchExecutionDescriptor` uniform decode geometry, `num_rejected` positional argument position, and `_decode` capture behavior must be confirmed from boot logs.
2. **TTFT/prefill regression is not fully explained.** The MTP acceptance collapse explains the decode slowdown and speculative overhead, but `e7261bf` also showed +100–200% TTFT on `prefill_8k`/`ctx_32k`/`ctx_128k`. This may be target-model features (0.3.1 defaults) or something separate from MTP. Phase 1 will show whether it persists; if so, isolate with `MTP_SHARED_CERT2=0` and then bisect candidate target features.
3. **TMA fence is a strong hypothesis, not hardware-proven.** Only a real `sm_121a` build/boot can validate PTX and the M=2048 warmup.
4. **MTP index-sharing callbacks.** Upstream `MTPSpeculator` has `on_prefill_begin/end` and `on_multi_step_decode_begin/end` for `index_share_for_mtp_iteration`; `G_mega` raising inside the prefill wrapper bypasses them. Flash `params.json` has no `index_share_for_mtp_iteration` (MTP DSA `sharing: None`), so this should be inactive for this model, but it should be re-checked if config or model changes.
5. **G_mega skips upstream prefill/decode wrapper bookkeeping.** It mirrors the known state updates, but any future pinned-vLLM version changes to `_prepare_decode_inputs`/`_prefill` could silently diverge. Boot-time 0-ULP/acceptance telemetry and the host suite must be rerun on vLLM upgrades.
6. **Capture graph coverage/perf.** Disabling pinned G_dec capture reduces capture work but relies entirely on upstream decode graphs; verify graph hit counts and decode fast path from logs. The filtered FULL-only prefill template discovery may need adjustment if pinned descriptors differ.
7. **Config remains TMA-off.** No hardware zero-skip TMA speedup is claimed; it is an untested fence + test plan.

---

## 7. Upstream references

- [vLLM PR #75326](https://github.com/vllm-project/vllm/pull/75326) — NemoChonk model + MTP baseline (merged Dec 18).
- [vLLM PR #75682](https://github.com/vllm-project/vllm/pull/75682) — SM121 Nano enablement.
- [vLLM PR #77292](https://github.com/vllm-project/vllm/pull/77292) — in-place SparseMQA/indexer draft metadata (merged Dec 29); source of the missing `token_to_req`/indexer/Kimi semantics.
- [Pinned `speculator.py`](https://github.com/vllm-project/vllm/blob/124544149d2b97548cbac09ded95dbe51da9255f/vllm/v1/worker/gpu/spec_decode/speculator.py) and [pinned `mtp/speculator.py`](https://github.com/vllm-project/vllm/blob/124544149d2b97548cbac09ded95dbe51da9255f/vllm/v1/worker/gpu/spec_decode/mtp/speculator.py) — draft metadata, decode graph, and MTP lifecycle behavior.
- [NemoChonk-Flash `params.json`](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/resolve/main/params.json) — MTP depth 3, MoE MTP, no index sharing.
- Prior analysis and logs: [0.3.1 boot-1 report](../2026-12-30-031-indexer-redux-tmamoe-boot1/README.md), [online research note](../2026-12-30-031-indexer-redux-tmamoe-boot1/online_research_2026-12-30.md).

---

## 8. What is not claimed

- No speedup or acceptance recovery has been measured on hardware.
- No TMA MoE fix is claimed until the M=2048 warmup boot passes.
- No change was made to Ring 1, Spark nodes, `workers.sh`, the 0.1.2 reference, or the separate 0.3.2 worktree.
- No freeze, promotion, or deployment of 0.3.1 was performed.

---

## 9. Round 2 offline follow-up — reachable-only `G_mega` capture and replay host path (2026-12-30)

This addendum is also **offline-only**; Ring 1 remained on `0.1.2` and was not
touched. It reduces candidate startup/capture work and per-proposal host
overhead without changing sampling math or production config.

### 9.1 Exact Ring 1 capture census

Ring 1's candidate shape has `max_num_seqs=24`, `drafts=3`, dynamic schedule
`[[1,2,3],[3,64,2]]`, `EARNED_DRAFT_DEPTH=0`, and legacy capture grid
`[1,2,3,4,6,8,12,16,20,24,28,32,40,48,56,64,72,80,88,96]`.

Pinned `VllmConfig.get_decode_cudagraph_query_lens` collapses the schedule to
`{4: 2, 3: 24}`, and pinned `_split_cudagraph_capture_sizes` derives 19
decode request sizes. Running the pinned `decode_cudagraph_capture_shapes`
logic gives 20 FULL prefill-manager decode shapes:

- `q_prev=3`: `b_pad = 1,2,3,4,5,6,7,8,10,11,12,14,16,18,19,20,22,24`
- `q_prev=4`: `b_pad = 1,2`

The previous hardcoded policy captured two K values (`2,3`) for every shape
with `b_pad<=4`, including `q=3` at `b=1,2` (never dispatched: those batches
run `K=3`, `q=4`) and `q=4` with `K=2` (never dispatched: `b=1,2` run `K=3`,
`q=4`). Counting probability/greedy modes, that was **38 G_mega captures**.

**Fix (`cert2_lmhead.py`):**

- `_plan_mega_capture_templates` intersects captured FULL prefill templates
  with the pinned prefill manager's `_decode_descs` dispatch tables and the
  dense dynamic K schedule.
- On Ring 1 with `EARNED_DRAFT_DEPTH=0`, the plan keeps exactly 18 reachable
  `(q_prev, b_pad, K)` pairs, producing **22 G_mega captures** (16 fewer,
  −42%). With default earned draft depth enabled, `q=3` at `b=1,2` becomes
  reachable through the K=3→K=2 shortening path, and the plan keeps 20 pairs
  (**26 captures**), still 12 fewer than the old policy.
- If the pinned dispatch tables are absent (older API/mocks), the helper
  returns `None` and the legacy capture policy is retained.
- Token-keyed prefill descriptors (`uniform_token_count is None`) are never
  intercepted by `G_mega`, and decode-template discovery now accepts only
  uniform one-token (`q=1`) graphs.
- Startup logs one census line:
  `[cert2_lmhead] G_mega capture plan: 18/20 FULL prefill shapes, 18 ... pairs reachable ...`.
  A boot log should show 18/20 (earned depth off) or 20/20 (default earned depth),
  with 22/26 captured graph entries before greedy expansion.

The `num_rejected`/`seq_lens` and dense-K derivations were re-checked against
the pinned scheduler and speculator: scheduler indexes `dynamic_sd_lookup` by
runtime request count; draft `q_prev=K+1` for uniform decode; draft prefill
deliberately keeps raw target `seq_lens`; first decode step subtracts
`num_rejected`. No additional change was needed there.

### 9.2 Replay host path

The per-proposal wrapper previously allocated temporary tensors on every
decode step (aranges for `token_to_req`/indices, int64→int32 cast buffer, and
an intermediate for `target_seq_lens - num_rejected`). Changes:

- cast in place with `copy_` for the persistent int32 `idx_mapping` mirror;
- `wrapped_spec_propose` already mirrors the live input batch before entering
  upstream `propose`; the replay wrapper now skips the duplicate mirror copy
  when that pre-sync is in effect (direct manager calls still sync);
- write `target - rejected` directly into `input_buffers.seq_lens` with
  `torch.sub(..., out=...)` when devices match (fallback retained otherwise);
- reuse persistent per-device/dtype aranges for metadata refresh, and avoid
  redundant `.to()` temporaries when block-table source/destination already
  match device and dtype;
- deduplicate metadata refresh by object identity. Pinned
  `build_attn_metadata` maps every layer name in an attention group to the
  same metadata object; NemoChonk Flash has **92 layers**, so the previous
  loop repeated the same copies/fills once per layer. A spy test over 92
  shared layer entries now observes **5 tensor ops total** (three copies +
  two fills) instead of 92× that.

These remove several tiny allocations/launches from c1's decode loop; no
change to attention, sampling, or KV data.

### 9.3 Offline validation

- `tests/test_031_mtp_graph_root_fixes.py`: **13 passed**; covers the exact
  Ring 1 shape grid, earned-depth on/off, token-keyed prefill rejection,
  q=1-only decode-template discovery, shorter earned-depth `G_mega` routing,
  G_mega miss-warning dedup, arange cache reuse, int64 mirror,
  pre-synced mirror reuse, shared-layer refresh dedup, rejected-`seq_lens`,
  sparse-MQA in-place metadata, and pinned fallback double-sample suppression.
- `tests/test_lane_1graph_mtp3_cert2.py`, `test_027_wave8_gdp_cert2_draftmeta_dma.py`:
  all passed.
- Full host suite: **881 collected, all passed** (`pytest -q --disable-warnings`).
- `git diff --check` clean; `bin/spark doctor` → `doctor OK (0 warning(s))`.

Not validated: actual GPU capture time/memory savings, log census on the real
image, and run-time throughput. These require a future approved ring window
with the existing Phase 1 plan and the new `G_mega capture plan` log check.

### 9.4 Round-3 observability and earned-depth evidence

**Capture-miss diagnostic.** Pruning the capture plan is only safe if runtime
never requests a dropped shape. `wrapped_pf_run_fullgraph` now emits a
once-per-`(q_prev, b_pad, target_k, greedy)` `WARNING` (`G_mega miss ...`)
when the plan is active and the lookup fails, instead of silently taking the
slower one-step path. The intentional greedy `b>4` fallback is excluded. The
new test runs the same miss twice and confirms one warning and two fallback
calls. A second test seeds only `(3, 2, 2, False)` and verifies that a
shortened earned-depth proposal routes to it with correct `seq_lens`. These
are qualification diagnostics; the miss warning would indicate a performance
defect, not a sampling-correctness failure.

**Passive K=3 vs K=2 break-even.** The 4.5 h passive rolling log contains 457
active `K=3` SpecDecoding samples. Using the log's per-position acceptance
rates, a shorter `K=2` step wins accepted throughput iff
`T2/T3 < (1+p0+p1+p2)/(1+p0+p1)`. The reconstructed break-even threshold has
median 1.103 (p10 1.050, p90 1.244): median 1.068 in the low-acceptance half
(<2.25, 223 samples) and 1.195 in the high-acceptance half (234 samples).
The weighted mean acceptance is 2.475 and median estimated step interval is
83.2 ms. At an assumed `T2/T3=0.85`, all samples favor `K=2` on accepted
tokens per step (median +6.7%, mean +4.5%); at 0.90 the median gain is only
+0.8% and the mean is −1.3%, so the real `T2/T3` and policy state mix decide.
Only an approved drained arm can measure those. The candidate's earned-depth
policy (currently off on Ring 1) keeps `K=3` only after two consecutive
full-block acceptances for up to two requests and uses `K=2` otherwise;
enabling it changes the capture plan from 18/20 FULL shapes and 22 `G_mega`
graphs to 20/20 and 26 graphs. The passive evidence supports running the
`A0 -> B1 -> A0` arm, **not a speed claim**. Script, JSON, caveats, and exact
runbook procedure are in
[`experiments/2026-12-30-031-live-profile/`](../2026-12-30-031-live-profile/README.md#adaptive-mtp-depth-passive-k3-vs-k2-breakeven).
Shortening the draft block changes only proposal depth; target verification
math and 0-ULP rejection sampling are unchanged, and normal correctness gates
still apply.
