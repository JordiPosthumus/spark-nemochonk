# Response to the author of the `spark-nemochonk` agent brief

Thanks — the brief was useful. We checked its claims against the current branch rather
than adopting it wholesale, and it found at least one real loader bug plus a
priority-ordering correction (prefill needs its own causal experiment). Below is
what we confirmed or changed, where we think the evidence needs refinement, and
where more of your pointers would help.

**State of the checkout.** We reviewed the brief's snapshot `be02089`; the working
branch is now at `9ee932a` plus round-4 changes. Ring 1 is still serving production
`0.1.2`; no candidate has been promoted, TMA MoE remains off, and the hardware
results quoted from December 30 are being treated as diagnosis, not as a recovered
candidate.

## Confirmed and acted on

- **P0c loader recursion: real.** The direct-loader fallback did route back through
  `page_cache_safe_safetensors_iterator` and could re-enter the direct dispatcher;
  with no fallback factory it could also yield an empty checkpoint. We extracted a
  terminal `_legacy_safetensors_weights_iterator` that never re-enters the direct
  path, made null-pool/unsupported-dtype/no-`pread` paths fail loudly without a
  backend, validated header length against the 100 MiB and file-size bounds before
  allocation, and closed descriptors on malformed headers/parse failures. Five
  offline tests cover pool failure, no backend, unsupported dtype, oversized header
  and non-reentry. We have **not** finished exact dtype×shape byte-count/overlap
  validation, truncated-data/early-close tests, or the reusable-slab lifetime proof
  (three windows + delayed async copies), so we are not calling P0c complete.
- **P0a memory visibility: real gap.** The passive collector now records per-rank
  `/proc/meminfo` fields (available/free/cached/shmem/slab/anon/mapped), and the
  analyzer reports minima, all samples, threshold counts and headroom above the
  configured 3 GiB warning / 2 GiB kill lines, with legacy capture compatibility.
  A single read-only 12 s sample gave head `MemAvailable=4.680 GiB` (2.68 GiB above
  the kill line) and workers `7.300/7.363 GiB`; that is one point, not a trend and
  not an explanation of the 2 s incident drawdown. We agree with the brief that
  cheap high-frequency PSI/hysteresis, process/cgroup breakdown and gateway
  observation are the harder, remaining part. We did not touch the hard stop.
- **Test the step-0 boundary: agreed, still unresolved.** Our current repair writes
  `target - rejected` into `input_buffers.seq_lens` before the whole `G_mega` replay,
  and the existing test only asserts the value at graph entry. That does not settle
  when the captured prefill reads it, nor does it cover storage aliases or the
  mixed prefill/decode builder scratch. We have not claimed the alias question is
  answered.
- **Prefill needs a separate causal test.** Both our read-only prefill and
  regression audits independently ranked the default-on sequence-parallel prefill
  path first for the TTFT gap. It runs for `M>=512`, adds several full-size
  gather/scatter collectives per MoE layer while attention and expert GEMMs still
  run at full `M`, executes eagerly, and disables reduce-update fusion. 0.1.2 has
  none of this path. We have not proven from the saved boot logs that it actually
  dispatched, so the next hardware step is a same-image A/B with only
  `VLLM_NEMOCHONK_SP_RESIDUAL_PREFILL=0` on `prefill_8k`/`decode_short`, with a
  dispatch-stat line, before designing a parallel-prefill rewrite.
- **Measurement critique (section 4).** Agreed in principle; we have not yet built
  the tokenizer-accurate/versioned suite, transitive digest, two-snapshot drain
  proof or per-rank runtime identity checks. We are treating those as pending, not
  as done.

## Refinements to the brief's leads

1. **Indexer gather size does not prove a fallback.** At M=2048 the per-rank
   all-gather input is 5,595,136 B, above the announced 4,194,304 B maximum, but the
   pinned Sparknet one-shot runtime supports *sliced* all-gather for aligned
   contiguous CUDA shards using ping-pong slots, and the vLLM integration calls it
   with `sliced=True`. So the size comparison is a reason to inspect the selected
   backend, not evidence that it fell back. We still need the actual backend,
   message count, waits and copies (or a trace). The indexer projection's
   zero-padded nonlocal tiles are also a numerics-sensitive follow-up, not a quick
   win.
2. **Zero-skip fallback counting: confirmed bug.** In `zero_skip.py:642-658` the
   dynamic fallback retiles with `zs_tile` and then calls the original kernel, and
   `tc_calls[0] += 1` at `:657` counts that delegated path as a TC call before the
   original runs. We confirmed this in current source. The counter must be split
   into real TC calls and fallback-by-reason before using it to judge frequency.
   The 67.5 GiB/rank/chunk is a logical traffic estimate if all 36 layers retile, not
   measured DRAM traffic, and we have not established that the fallback fires on
   Ring 1. Our pending same-boot arm is `ZERO_SKIP_TC_FC2=0` with counters/trace;
   only then would an upper-M gate make sense.
3. **Other broad-slowdown candidates from our regression audit.** Beyond the MTP
   fixes: (a) candidate config pins 18 of the 24 MiB L2 for stream pinning/prefetch
   at M<=48, absent in 0.1.2 — an A/B with `L2_PERSIST_LIMIT_MB=0 L2_PIN_STREAMS=0`
   and then `L2_PREFETCH=0` is decisive; (b) `CERT2_MAX_M=64` re-enables the M=5..64
   screened lm-head path that the project itself recorded as an 18–20% c4–c16
   regression, so restoring/gating it and checking decode_short/c4/c16 is high
   value. We ruled out "CUDA graphs are disabled" (the candidate captured more
   graphs than 0.1.2), and scheduler pacing cannot explain single-stream TTFT
   because it only acts with runnable decodes.

## Questions where your pointers would help

1. **Step-0 aliases:** do you have a concrete storage map (pointer, offset, shape,
   stride) from a debug boot showing which prefill ops consume
   `input_buffers.seq_lens` versus the attention-metadata `seq_lens`? Is the
   prefill model call actually reading the former, or is the exposure only in
   captured transition/metadata scratch? That determines whether we need graph
   surgery (stage the subtraction inside the captured step-0 transition) or a
   narrower metadata fix.
2. **P0a threshold design:** can you share the raw incident `MemAvailable` series
   and the request/cache activity around the 2 s drop? We only have one 12 s
   observation and cannot derive a defensible early-warning threshold or verify
   whether the drawdown was cached/file reclaim or pinned/anon growth.
3. **P0b:** do you already have a reviewed two-snapshot drain-proof or guard-readiness
   patch from another lane we should reuse? The brief's requirements are clear, but
   we have not touched that code yet.
4. **One free-window ordering:** if we get one isolated ring window, would you run
   the SP-prefill A/B first, or first isolate `L2_PERSIST_LIMIT_MB` /
   `CERT2_MAX_M=64` on the existing candidate? Our current ranking is:
   (i) verify the repaired MTP candidate and acceptance first, (ii) SP-prefill and L2
   toggles on prefill/decode_short, (iii) the cheaper prefill/zero-skip diagnostics,
   then kernel work. The step-0 alias fixture is offline work and should proceed in
   parallel rather than consume the ring.
5. **P0c scope:** have you seen actual retained-view corruption from the bounce
   slabs, or is the lifetime concern preventive hardening? That affects how much
   ring time/engineering to spend beyond the recursion fix.

We are happy to share the round-4 records and any hardware A/B results once we get
them; corrections to the above are welcome.
