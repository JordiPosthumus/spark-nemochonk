# Round-4 safety changes and prefill/regression audits (2026-12-31)

This note records the offline work at HEAD `9ee932a` plus the round-4 changes. Ring 1
was left running its production `0.1.2` image; the only ring contact was read-only
`/health`, `/metrics` and `/proc/meminfo` observation. No inference request, restart,
config change, profile or drain was performed by these changes.

## 1. What changed

### 1.1 Passive memory headroom (P0a visibility only)

`collect_passive.py` now samples the Linux memory fields behind the guard in the
same read-only SSH command used for GPU telemetry, and records the configured
`kill_gib`/`warn_gib` thresholds in the manifest (best effort). `analyze_passive.py`
parses those fields and reports, per node, sample count, `MemAvailable` min/median/
mean/first/last, `MemFree` minimum, `Cached`/`Shmem` maxima, `SReclaimable` minimum,
all available samples, counts below the kill/warn lines, and minimum headroom above
each line. Captures without `/proc/meminfo` produce `memory: null` and remain
compatible.

The one-shot 12 s read-only capture at 00:23:43 UTC and its exact values are in
[`README.md`](README.md#round-4-passive-memory-headroom). It is a single active
sample, not a trend, and does not explain the incident's two-second drawdown.

Still open from the brief: 250 ms pressure sampling, PSI/anon/file/unreclaimable
slab/pinned-memory history, process/cgroup breakdown, gateway observation-mode
admission, and a memory-only 0.1.2 derivative. The 2 GiB guard and 3 GiB warning were
not changed. `tests/test_031_passive_memory_profile.py` (4 tests) covers the
read-only field set, parsing, mock end-to-end thresholds and legacy compatibility.

### 1.2 Direct loader terminal fallback (P0c, partial)

The brief's recursion finding was confirmed in `direct_io.py`:

- a direct-pool failure called `page_cache_safe_safetensors_iterator`, which with
  `VLLM_NEMOCHONK_DIRECT_LOADER=1` re-entered `direct_safetensors_weights_iterator`;
- an unsupported selected dtype did the same per shard;
- if no fallback factory existed, both paths silently returned no tensors.

Changes:

- extracted `_legacy_safetensors_weights_iterator()` — the original inner factory
  plus optional `fadvise` — as a terminal iterator that never re-enters the direct
  dispatcher;
- pool creation failure, selected-path unsupported dtype and missing `os.pread` use
  the terminal legacy iterator once per affected shard before yielding that shard,
  preserving the active target/MTP tensor filter (the pool-failure and missing-
  `pread` branches previously bypassed it);
- when no fallback factory exists these paths raise `RuntimeError` instead of
  returning an empty checkpoint;
- in the direct C path, the 8-byte header length is checked against the 100 MiB cap
  **and** the file size before allocating the header; descriptors are closed on
  malformed headers and parse failures.

`tests/test_031_loader_fallback.py` (5 tests) exercises forced null pool, no-backend
error, unsupported dtype with fd cleanup, oversized header with no allocation and
fd cleanup, and non-reentry of the terminal legacy iterator. The C branches are
driven with fake ctypes operations, not a real C library or ring-1 checkpoint.

**Not yet complete:** exact dtype×shape byte-count and non-overlapping-range
validation, truncated-data and early-generator-close tests, and the lifetime proof
for tensors retained from reusable/freed native slabs (three windows and delayed
async copies). Do not describe the loader as fully hardened against the brief's
whole P0c checklist.

### 1.3 Decode host micro-cleanups

Two low-risk changes from the decode audit:

- `_refresh_spec_draft_metadata_for_replay` caches the deduplicated metadata-object
  tuple per `(b_pad, id(attn_meta))` instead of rescanning the 92 layer aliases on
  every proposal. Tensor order and values are unchanged.
- `draft_depth.py`'s EOS hook returns to the original `propose` before parsing
  arguments, querying CUDA capture state or extracting EOS ids when EOS draft stop
  is disabled or fused multi-step graphs are active. It clears stale EOS state.

The focused MTP/graph/consolidation suites passed (34 tests at the time, including
the new cache and EOS cases). After the final loader/cache edits, the full offline
host suite collected **891 tests and passed** (`pytest -q --disable-warnings`,
exit 0), `git diff --check` was clean and offline `bin/spark doctor` reported
`doctor OK (0 warning(s))`. These are microsecond-scale host cleanups, not a throughput claim. The decode audit
found no material safe c1 speedup remaining in that path. The repeated `min_p`
copy and broader pruning were not changed: greedy `b<=4` is genuinely used, and
the copy's practical cost was not demonstrated by a trace.

## 2. Independent audits of the prefill and broad slowdown

Two read-only audits reviewed `9ee932a`. Their findings are hypotheses until
hardware A/B runs; all share the same production `0.1.2` reference and must keep
`SM121_TMA_MOE_TC=0`.

### 2.1 Sequence-parallel prefill is the leading prefill-gap candidate

Both audits independently ranked the default-on SP residual-prefill path first.
`sp_prefill.py` dispatches `forward_sp_prefill` for every target forward with
`M >= 512` (`SP_RESIDUAL_MIN_TOKENS=512`, `SP_RESIDUAL_PREFILL=1`,
`SP_MOE_OVERLAP=1` in `config/cluster.json`). 0.1.2 has no `sp_prefill.py` or these
keys. Per MoE layer it adds roughly five full-size gather/scatter collectives, and
attention, routed-expert and shared-expert GEMMs still execute at full `M` on every
rank. The path runs eager and disables reduce-update fusion. This is prefill-only,
so it does not explain the MTP decode collapse.

The audit did **not** prove SP dispatch from the saved boot logs. The decisive
experiment is a same-image A/B with only `VLLM_NEMOCHONK_SP_RESIDUAL_PREFILL=0`
(and then `SP_MOE_OVERLAP=0` if needed) on `prefill_8k` and `decode_short`, with a
one-line SP stats log confirming actual dispatch/fallback. A lower-impact follow-up
is to reuse gather/scatter output buffers and hoist direct-comm resolution out of
the per-layer loop; that is unmeasured and sub-1% of TTFT at best.

### 2.2 Zero-skip TC large-M dispatch and fallback accounting

`ZERO_SKIP_TC_FC2=1` sends each MoE layer with `M > 48` through `zs_moe_tc` in this
branch; 0.1.2 uses `zs_tile` plus the original b12x plan in that range. That path
has never been isolated on the ring: the candidate run with both indexer and
zero-skip off changed two variables.

The pinned b12x source shows `_launch_dynamic` delegating to the module-level
`_launch_dynamic_flat`, so the plugin interception point is plausible, but this is
not proof of ring dispatch. The fallback in `zero_skip.py:642-658` retiles a full
W2 with `zs_tile` and then delegates to the original kernel. **Confirmed defect:**
`tc_calls[0] += 1` at `:657` counts that delegated fallback as a TC call (and does
so before `original()` runs), so the counter cannot distinguish TC execution from
fallback; it must be split into actual TC calls and fallback-by-reason counters
before this measurement is trusted.

The brief's 67.5 GiB/rank/chunk figure is a logical read+write traffic estimate if
all 36 layers retile, not measured DRAM traffic. Whether the fallback fires on Ring 1
is unproven. A same-boot `ZERO_SKIP_TC_FC2=0` arm, with fallback counters and a
trace, is required; an upper-M gate should only be designed after that.

### 2.3 Indexer gather and projection

For M=2048 the local indexer rows are 683/rank and `all_gather` input is 5,595,136 B,
above the 4,194,304 B announced all-gather maximum. However, pinning the source
shows the Sparknet one-shot runtime supports *sliced* all-gather for aligned
contiguous CUDA shards using ping-pong slots, and the vLLM integration now calls
with `sliced=True`. Size alone therefore does not prove fallback to another backend.
The selected backend, message count, waits and copies remain unmeasured; record them
in a trace before changing the path. Avoiding the projection's zero-padded nonlocal
tiles is a numerics-sensitive follow-up, not a round-4 change.

### 2.4 Broad-slowdown hypotheses beyond decode

- **L2 persistence:** candidate config pins 18 of GB10's 24 MiB L2 and enables
  stream pinning/prefetch for M<=48; 0.1.2 had none of these keys. This could slow
  every geometry and was present in both arms. A same-boot A/B with
  `L2_PERSIST_LIMIT_MB=0 L2_PIN_STREAMS=0` and then `L2_PREFETCH=0` is decisive,
  plus an INFO log of the applied persistence limit.
- **`CERT2_MAX_M=64`:** this re-enables the screened lm-head path for M=5..64 that
  the project already recorded as an 18–20% c4–c16 regression vs a single b12x
  GEMV. Restore/gate the threshold and isolate it on decode_short and sampled
  c4/c16. This complements the decode fixes and could explain part of the
  non-c1 candidate deficit.
- Ruled out/lower confidence: CUDA graphs are not disabled (candidate captured more
  graphs than 0.1.2); scheduler pacing only acts when decodes are runnable, so it
  cannot explain single-stream TTFT; BF12 pack count and sparse-MQA remain
  unmeasured.

## 3. Evidence status

| Item | Status |
|---|---|
| 0.1.2 remains serving Ring 1 | yes, unchanged during round 4 |
| Passive memory visibility | implemented and tested; single 12 s sample only |
| Loader terminal fallback + header guard | implemented and tested; lifetime/byte validation open |
| Decode metadata cache + EOS fast path | implemented and focused-tested; microsecond scale |
| SP prefill cause of TTFT gap | hypothesis; needs isolated ring A/B |
| Zero-skip TC fallback count | confirmed misleading; actual fallback rate unknown |
| Sparknet sliced gather path | eligible in source; selected backend unknown |
| End-to-end speedup / 0-ULP hardware proof | not established in round 4 |

The proposed response to the brief's author, including open questions and corrections,
is [`FEEDBACK_TO_BRIEF_AUTHOR.md`](FEEDBACK_TO_BRIEF_AUTHOR.md).
