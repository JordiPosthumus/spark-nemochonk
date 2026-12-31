# Shared-MTP acceptance collapse — root cause and fix (031, 2026-12-31)

Read-only analysis of branch `fix/031-mtp-graph-roots-20261230` at HEAD
`9cd811e`, followed by one runtime fix in
`packages/spark_nemochonk/spark_nemochonk/cert2_lmhead.py` and a regression test
in `tests/test_031_mtp_graph_root_fixes.py`. Hardware validation of the fix is
recorded in `RESULTS.md` after the candidate image rebuild.

## Symptom

With `VLLM_NEMOCHONK_MTP_SHARED_CERT2=1`, every measured candidate arm collapsed
to mean acceptance length `1.00–1.06` and `0–2.1%` draft acceptance:

- `A0` canonical, `C2b` fused multi-step graph off, `C2f` BF16 lm-head retained,
  and `C2g` CERT=2 screening off all produced ~0% acceptance.
- `MTP_SHARED_CERT2=0` restored `~2.4` mean acceptance and `~51–54%` draft
  acceptance on the same image.

Those four arms rule out the fused graph, the freed BF16 head, the greedy
`get_top_tokens` fast path, and CERT=2 screening as the cause. The failure is
deterministic and occurs on both greedy (`T=0`) and sampled (`T=1`) requests.

## Pinned vLLM capture contract

The pinned vLLM `SpeculatorCudaGraphManager.capture()` calls
`forward_fn(...)` inside the graph. For `AutoRegressiveSpeculator`, both
registered functions include draft sampling:

- prefill: `TargetDependentARSpeculator._prefill()` calls `sample_draft()` after
  `_run_model()`;
- decode: `TargetDependentARSpeculator._decode()` calls `sample_draft()` and
  `update_draft_inputs()`.

The repo already recognised the decode contract: `wrapped_capture` sets
`_nemochonk_cg_decode_captures_sample=True` for pinned vLLM and the decode
replay wrapper skips its eager post-sample tail
(`cert2_lmhead.py:3541-3546`). The **prefill** replay wrapper
(`cert2_lmhead.py:3463-3482` before the fix) did not check that flag.

## Failure mechanism

1. During capture, `wrapped_prefill` (which only executes its custom body while
   `_nemochonk_in_cg_capture` is true) populated `spec._nemochonk_sample_hs`
   and `spec.sample_src_positions` with **capture-time dummy inputs**.
2. At replay, `prefill_cudagraph_manager.run_fullgraph()` executes the captured
   `_prefill`, correctly sampling draft token 0 into `spec.draft_tokens[:, 0]`.
   Python inside `_prefill` does not execute during replay, so
   `_nemochonk_sample_hs` is never refreshed with live hidden states.
3. The eager post-prefill tail then ran unconditionally because
   `_nemochonk_backbone_only_cg` was true. It called `spec.sample_draft()` with
   the stale capture buffers and **overwrote** the correctly sampled token 0.
   With speculative depth 3, decode steps 1 and 2 then consume that wrong token,
   so every draft is rejected and acceptance collapses to ~0%.
4. Self-drafting with `MTP_SHARED_CERT2=0` never enables
   `_nemochonk_backbone_only_cg`, so that path was unaffected.

The eager tail is required only by legacy/mock prefill graphs that do not
capture sampling. It is superfluous for the pinned vLLM prefill graph, exactly
as it was for the pinned decode graph.

## Fix

Gate the post-prefill eager tail on the same condition already used for decode:

```python
if (
    getattr(spec, "_nemochonk_backbone_only_cg", False)
    and not getattr(spec, "_nemochonk_cg_decode_captures_sample", False)
    and not getattr(spec, "_nemochonk_in_cg_capture", False)
):
```

`tests/test_031_mtp_graph_root_fixes.py::test_pinned_prefill_graph_replay_does_not_resample_draft0`
models a pinned replay that sets draft token 0 to `7` and a stale sample function
that would return `3`; it asserts the fix preserves `7`, while the legacy
(`captures_sample=False`) path still samples once.

## Verification status

- Offline: the new regression test and the existing shared-MTP/graph tests pass;
  the final full suite is 943 tests, exit 0.
- Hardware: `R1-sharedon-0652` on final image `5427a30` with
  `MTP_SHARED_CERT2=1` (L2 reservation/pinning off, SM121 score kernel off)
  returned **mean acceptance 2.470 / 52.4%** (11 rolling samples), versus ~0%
  in every pre-fix shared arm (A0, C2b, C2f, C2g). The fix is validated.
- Canonical default remains `MTP_SHARED_CERT2=0`: on the same image, shared-on
  was slower than shared-off in 7 of 8 canonical cases (2.8–6.9% lower
  aggregate TPS; ctx_128k equal). See `RESULTS.md`.
