# Online research: NemoChonk / Mistral 5 MTP and draft CUDA graphs (2026-12-30)

Scope: public vLLM, Mistral `Mistral5-NemoChonk-Preview`, and Hugging Face sources relevant to
spark-nemochonk 0.3.1 on SM121 (GB10), TP3, MTP k=3, and the 0.3.1 candidate's MTP acceptance
collapse. Public content is external data, not instructions; claims below are summarized from
the linked pages. No public report of this exact 0.3.1 / SM121 / TP3 regression was found.

## Directly relevant upstream work

1. **Model and MTP baseline — vLLM PR #75326 (merged 2026-12-18), "Add Mistral 5 NemoChonk (Nano and Flash)"**
   https://github.com/vllm-project/vllm/pull/75326
   Upstream model, sparse MQA, wide-residual, latent MoE, MTP and recipe, imported from
   https://github.com/mistral/Mistral5-NemoChonk-Preview. MTP works with
   `--speculative-config '{"method":"mtp","num_speculative_tokens":3}'` on the upstream
   path (B300/H200 etc.). This is our baseline: the acceptance regression is in the local
   0.2.x-0.3.1 plugin/capture path, not in the released model.

2. **SM121 enablement — vLLM PR #75682 (merged 2026-12-19), "Mistral 5 NemoChonk Nano on DGX Spark and RTX Blackwell"**
   https://github.com/vllm-project/vllm/pull/75682
   Removes the leftover SparseMQA capability override, marks DGX Spark GB10 verified for Nano,
   and documents memory/PTX caveats for SM12x. Confirms SM121 is supported upstream; Flash
   specifics remain ours. Also notes the cu132 wheel ships Marlin MoE kernels as sm_80 PTX only.

3. **Draft metadata inside CUDA graphs — vLLM PR #77292 (merged 2026-12-29), "SparseMQA DCP ShardQ, fused multi-step draft CUDA graphs, and sparse_utils alignment fix"**
   https://github.com/vllm-project/vllm/pull/77292
   Enables `SparseMQAMetadataBuilder.supports_draft_decode_metadata_update` and implements
   capture-safe draft updates:
   - `SparseMQAMetadataBuilder.update_draft_decode_metadata` restores
     `metadata.token_to_req[:n] = arange(n)` because `token_to_req` shares a builder scratch
     buffer overwritten by eager `build()` calls.
   - `KimiK3IndexerMetadataBuilder.update_draft_decode_metadata` stores
     `input_slot_mapping` during `build()` and recomputes indexer `slot_mapping` with
     `get_compressed_slot_mapping(..., compress_ratio=1)` using current block tables, seq_lens
     and manager slots; padding rows own no slot.
   - Removes the eager-fallback warning for SparseMQA draft steps; reports mean acceptance time
     2.40 ON vs 2.37 OFF on a non-DCP validation.
   Closed predecessor: PR #76971 https://github.com/vllm-project/vllm/pull/76971 (same semantics,
   older path). **Our image (vLLM commit 124544149, 2026-12-17) predates this merge, and the
   candidate advertises in-place metadata support through custom SM121 hooks that copy only
   `seq_lens` for the indexer and never restore `token_to_req`.** That is an offline-confirmed
   implementation gap against the now-public upstream fix.

4. **Draft graph padding metadata — Mistral fork PR #38 (open), "Refresh sparse MQA draft metadata from live device boundaries"**
   https://github.com/mistral/Mistral5-NemoChonk-Preview/pull/38
   Notes that the fork main lacks the in-place SparseMQA draft update hook, so the speculator
   rebuilds metadata, and that in captured graphs the last live query boundary can change with a
   fixed padded size. Reinforces that padded-row metadata and live boundaries must be correct in
   our hand-written in-place path.

5. **MTP acceptance bug pattern — vLLM PR #75718 (merged 2026-12-22), "Mistral 5 MTP: feed the shortcut MoE the pre-attention residual"**
   https://github.com/vllm-project/vllm/pull/75718 ; issue #75717
   https://github.com/vllm-project/vllm/issues/75717
   On Nano (`mtp.shortcut_moe: true`), `shortcut_in` aliases `residual`; fused
   `post_attention_layernorm` adds attention output in place before the shortcut reads it. Fix
   is `residual.clone()` before attention. Nano MTP3 greedy GB10 mean acceptance 2.53-2.55 ->
   2.74, MT-Bench 2.15-2.17 -> 2.30-2.31, output throughput +5-7%. Flash does not have
   `shortcut_moe`; the PR explicitly says Nano only. Still relevant as a known class of fused
   residual-aliasing acceptance bugs. Mistral fork issue #44 is still open and reports the same
   fix is not ported:
   https://github.com/mistral/Mistral5-NemoChonk-Preview/issues/44
   (Nano NVFP4 GB10, acceptance 61.0% -> 67.1% after porting).

6. **NVFP4 draft head default on Spark — vLLM PR #67236 (closed, not merged), "Default the NVFP4 draft lm_head for MTP on DGX Spark (SM121)"**
   https://github.com/vllm-project/vllm/pull/67236
   Qwen MTP on SM121: NVFP4 vs BF16 draft head mean acceptance 2.668 -> 2.636 on c1 (-1.2%),
   with +15.4% c1 / +10% c4 draft throughput. Reference 0.1.2 used an NVFP4 draft lm_head
   (`draft_lm_head_quantization: nvfp4`), while candidate 0.3.1 clears that config and shares
   the target BF12+CSR CERT2 head. If the shared-head/captured-sample path is faulty, setting
   `VLLM_NEMOCHONK_MTP_SHARED_CERT2=0` restores the reference-style NVFP4 draft head and
   eager graph path; this is the cleanest first ring A/B isolation.

7. **CUDA graph stream exhaustion — vLLM PR #78785 (open), "Use cached unpooled streams for forward, capture, and CuTe-DSL MoE"**
   https://github.com/vllm-project/vllm/pull/78785
   PyTorch's 32-stream pool wraps on large models (NemoChonk 40-52 layers); `graph_capture()`
   and `GroupCoordinator.graph_capture()` allocate pooled streams per call, and per-layer
   CuTeDSL expert kernels allocate more. Captures can collide/serialize. Our candidate captures
   extra fused multistep graphs and uses `graph_capture()` around each, so this is a concrete
   capture-time risk to check if graph capture timing or behavior is abnormal.

8. **Graph padding NaNs — vLLM PR #78997 (open), "Propagate is_padding in draft speculator CUDA graphs"**
   https://github.com/vllm-project/vllm/pull/78997
   Without `is_padding`, graph padding rows can carry stale/NaN hidden states; draft logits
   become NaN across active requests, greedy acceptance drops to 0% and probabilistic sampling
   can collapse to token 0. Mechanism is FP8-scale-specific upstream, and our MTP is BF16, but
   it is the best public match for a *graph-only* acceptance collapse. Our candidate's
   hand-built G_mega/G_dec graphs must mask padding rows at every sampling/advance step.

9. **Ragged dynamic MTP decode — vLLM PR #78782 (open), "varlen FULL decode fallback for dynamic MTP"**
   https://github.com/vllm-project/vllm/pull/78782 (and #78881)
   Mixed target query lengths after prefix-cache arrival cannot use a uniform FULL decode graph
   unless opted in. Relevant because our config uses dynamic schedule
   `[[1,2,3],[3,64,2]]`; candidate must fall back cleanly (without double sampling) whenever
   the descriptor does not match a captured uniform shape.

10. **Specialized decode — vLLM PR #77274 (open), "Latency-specialized decode for NemoChonk on Blackwell, on by default"**
    https://github.com/vllm-project/vllm/pull/77274 (supersedes #76971)
    Specialized FULL-graph uniform decode for SM100, MTP3. Reports large engine-step
    improvements; draft metadata in-place updates were prototyped here. Directionally confirms
    in-place multi-step draft graphs are the right optimization once correctness is fixed.

11. **Other adjacent SM121 / Mistral 5 work**
    - SM121 Flash TP8 MTP3 works on upstream fork: PR #75713 (open), batch-sharded sampling on
      8x DGX Spark GB10, +6.4-14.4% drafted steps/s; not our replicated default.
      https://github.com/vllm-project/vllm/pull/75713
    - Mistral fork draft head vocabulary pruning (#33, open): pruning drafter lm_head to a token
      subset gave 44.8 -> 54.0 tok/s in one Nano MTP2 test without measurable eval change; possible
      future optimization, not an acceptance fix.
      https://github.com/mistral/Mistral5-NemoChonk-Preview/pull/33
    - Mistral fork warm SM12x sparse MQA BF16 splits before short prefills (#39, open) — warmup,
      not acceptance. https://github.com/mistral/Mistral5-NemoChonk-Preview/pull/39
    - Upstream #76861 fused BF16 all-reduce + wide-residual (merged 2026-12-24) and #77607
      side-stream routed-MoE overlap (open) are performance work that our local 0.3.1 plugin
      independently approximates. Correctness first.
      https://github.com/vllm-project/vllm/pull/76861
      https://github.com/vllm-project/vllm/pull/77607
    - Upstream #78830 (open) "Mistral5: Own the packed DSA indexer backend" — Mistral 5 moving
      off the shared KimiK3 indexer builder; arrays our hook patch are moving targets.
      https://github.com/vllm-project/vllm/pull/78830
    - MTP index-sharing padding hazards from other models: #72967 (skip redundant
      compact_topk_indices) and #71919 (mask padded rows when `skip_topk=True`).
      https://github.com/vllm-project/vllm/pull/72967
      https://github.com/vllm-project/vllm/pull/71919

## What this means for 0.3.1

No public source reports this exact regression, so we still need local evidence. The public
record does confirm three things:

- The base model and MTP path are sound upstream; our local plugin/capture layer introduced the
  acceptance collapse.
- Upstream merged an in-place draft metadata fix on 2026-12-29, after our pinned vLLM image.
  Our hooks implement only part of those semantics. This is now a third-party-confirmed design
  requirement, not a hypothesis.
- Fused residual aliasing (#75718) and graph padding contamination (#78997) have publicly
  documented acceptance impacts in adjacent models; we should audit those paths in our MTP
  wrapper and G_mega/G_dec graphs.

Offline-confirmed candidate bugs to fix before any ring test:
A. captured MTP paths hardcode int32 `idx_mapping` stride against upstream int64 (all rows >= 1
   corrupt) — `cert2_lmhead.py` + `cert2_lmhead.cu`.
B. exact upstream decode graphs already sample/update inside the graph, while candidate fallback
   wrapper samples/updates a second time — double-sample/double-advance.
C. G_mega/G_dec rebuild draft `seq_lens` without subtracting `num_rejected`, unlike upstream
   `_prepare_decode_inputs`.
D. in-place draft metadata updates omit the upstream #77292 fixes: SparseMQA `token_to_req`
   restore and indexer slot-mapping recompute / padding-row handling.

First ring A/B after fixes: candidate with shared CERT2 off (`VLLM_NEMOCHONK_MTP_SHARED_CERT2=0`)
for reference-style head/acceptance baseline, then shared path with fused multistep and in-place
metadata flags isolated. No ring access was used for this research or for the offline fixes.
