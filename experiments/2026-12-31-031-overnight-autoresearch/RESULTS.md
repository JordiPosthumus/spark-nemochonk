# Overnight Ring 1 research — running results (2026-12-31)

This file records the hardware arms as they run. The immutable reference and
qualification suite definitions are untouched; raw logs, manifests, config
hashes, image IDs and acceptance summaries stay under `raw/`.

## Window and environment

- Ring 1 (`ds41f-ring`, `spark-nemochonk:0.1.2`) was continuously idle for
  611 s; the watcher exited 0 at 03:18:02Z. Ring 1 was drained at 03:18:17Z
  (gateway `drained=true`, `gateway_drained=true`, load=queued=0, external TCP
  clients 0 on all nodes).
- Same-session `0.1.2` reference prelude ran at 03:18:31–03:23:57Z on
  `config/arm-012ref.local.json` (copied from `ref-012/config/cluster.json`) with
  `tp3-triangle` sha256 `f383b92ecc56…`. Manifest:
  `raw/manifests/2026-12-31T031834Z-012-ref-0318-tp3-triangle.json`.
- Candidate image `spark-nemochonk:0.3.1` was built from git `9130ee5`
  (`raw/build_candidate_0318_console.log`). Spark6-lan/Spark4 image ID
  `sha256:ad710163ab55c11fdc430c60e14cc4a14e818406190a852ef6389a2f3c5245cd`;
  Spark5 (Docker 29.6.2 containerd store) ID
  `sha256:91bdcb49e8a49ac9b56bf8b075363e904ff7a60078b22d8d5e62d81932b64318`.
  Both have the same created timestamp, revision label `9130ee5…`, version
  `0.3.1` and package tree labels; the per-node ID mapping difference also
  existed for `0.1.2`.
- Ring 1 stayed drained throughout the arms. `VLLM_NEMOCHONK_SM121_TMA_MOE_TC=0`,
  the 2 GiB hard stop / 3 GiB warning, and production `config/cluster.json` were
  unchanged. No promotion was performed.

## Harness fix found while opening the window

The first A0 boot attempt failed after the container had started, with
`Spark5: failed to start rank 2: environment: line 1: pop_var_context: head of
shell_variables not a function context`, leaving Spark5 running and the other
ranks untouched. Root cause: `spark_nemochonk_cli.cluster` runs rank-start
scripts in login bash; Spark nodes' `~/.bash_logout` runs `clear_console -q`,
which exits 1. Calling `exit "$rc"` from the EXIT trap under `set -e` invokes
that logout path; bash 5.2 aborts with `pop_var_context` and never runs the
trap's cleanup. The trap now returns without calling `exit`, preserving the
pre-trap status. Verified with a direct Spark5 reproduction and simulated
success/failure paths; fix is commit `fbf0216`.

## Screening arms

The screen suite is `screen-suite.json` sha256 `a7a10f7bfc8b…` (four diagnostic
cases, all temperature 0.0; it is not the qualification suite). Reference
values in the table are the canonical `tp3-triangle` cases; `sampled_c1/c4`
reference numbers use temperature 1.0, whereas the screen runs them at 0.0, so
compare those rows with that caveat.

| Arm | Config overrides vs canonical | decode_short | prefill_8k | sampled_c1 | sampled_c4 | MTP mean acc. length | MTP acceptance rate |
|---|---|---:|---:|---:|---:|---:|---:|
| `012-ref-0318` (0.1.2, canonical) | reference | 31.46 | 20.39 | 32.85 (T=1) | 80.89 (T=1) | 2.39 | 51.7% |
| `A0-screen-031` (0.3.1) | none | 9.88 | 7.20 | 9.77 | 27.82 | 1.05 | 1.5% |
| `M0-sharedoff-0400` | `MTP_SHARED_CERT2=0` | 24.76 | 13.26 | 27.05 | 55.16 | 2.44 | 50.6% |
| `C2b-fusedoff-0405` | `FUSED_MTP_MULTISTEP_GRAPH=0` | 9.87 | 7.19 | 9.76 | 27.85 | ~1.0 | ~0% |
| `C2f-freebf16keep-0425` | `FREE_BF16_LM_HEAD=0` | 9.88 | 7.21 | 9.77 | 27.87 | ~1.0 | ~0% |
| `L0-sharedoff-l2pinoff-0431` | `MTP_SHARED_CERT2=0`, `L2_PERSIST_LIMIT_MB=0`, `L2_PIN_STREAMS=0` | 29.24 | 19.89 | 32.38 | 71.59 | 2.51 | 51.2% |

All figures are aggregate output tok/s from `bin/spark bench`. Full manifests:
`raw/manifests/*-screen-suite.json` and the reference manifest above. Receipts
with config/suite hashes, git head, image IDs and pre-boot state are
`raw/receipt_<label>.txt`; startup/bench/head logs are alongside.

### Acceptance detail

- Reference `0.1.2`: mean acceptance length 2.39, per-position rates
  0.712 / 0.476 / 0.397 (weighted; `raw/acceptance_012-ref-0318.json`).
- A0 (`MTP_SHARED_CERT2=1`, canonical): mean 1.05, per-position rates
  0.006 / 0.006 / 0.006 (`raw/acceptance_A0-screen-031.json`). The rolling
  engine logs show per-position acceptance collapsing to 0.000 and mean
  acceptance length 1.00 for every case, including the startup/rolling samples
  after the tiny readiness inference (which itself reported only 8.3%).
- M0 (`MTP_SHARED_CERT2=0`): mean 2.44, per-position rates
  0.673 / 0.445 / 0.339 (`raw/acceptance_M0-sharedoff-0400.json`). Acceptance
  is restored to the reference range and throughput roughly recovers 1.5–2×
  over A0.
- C2b (`MTP_SHARED_CERT2=1`, `FUSED_MTP_MULTISTEP_GRAPH=0`): still ~0%
  acceptance and A0-identical throughput on the all-greedy screen. A canonical
  `tp3-triangle` run on the same container (label `C2b-fusedoff-0410`) confirmed
  that temperature-1.0 sampled cases also fail: all 16 canonical cases were 0%
  (`decode_short` 9.88, `prefill_8k` 9.73, `ctx_32k` 3.82, `ctx_128k` 1.04,
  `sampled_c1` 9.76, `sampled_c4` 28.78, `sampled_c8` 36.51, `sampled_c16`
  46.16 tok/s; acceptance mean 1.033, weighted per-position 0.009/0.009/0.036;
  `raw/acceptance_C2b-fusedoff-0405.json`).
- C2f (`FREE_BF16_LM_HEAD=0`, shared MTP on) stayed at ~0% and A0-identical
  timings, ruling out the freed BF16 lm-head duplicate as the cause.

**Diagnosis so far:** the acceptance collapse is inside the
`MTP_SHARED_CERT2=1` fast path and is not caused by `G_mega`/`G_dec` fused
graph replay (disabling it changes nothing). Disabling the whole shared path
(`MTP_SHARED_CERT2=0`) restores acceptance. The next target-side performance
arms are therefore run on the functional `sharedoff` base.

### Target-side performance gap — persisting L2 is the dominant cause

M0 (shared off, L2 pinning/reservation still at canonical values) was below the
same-session reference: decode_short −21%, prefill_8k −35%, c4 −32%. Adding
`L2_PERSIST_LIMIT_MB=0` + `L2_PIN_STREAMS=0` (`L0-sharedoff-l2pinoff-0431`)
recovered nearly all of that on the first cold boot: decode_short 24.76 → 29.24,
prefill_8k 13.26 → 19.89, sampled_c1 27.05 → 32.38, sampled_c4 55.16 → 71.59
tok/s, with acceptance mean 2.51 (per-position 0.687/0.443/0.304) and no extra
safety issues. This isolates the candidate's new persisting-L2 reservation and
stream-pinning (`VLLM_NEMOCHONK_L2_PERSIST_LIMIT_MB=18`,
`VLLM_NEMOCHONK_L2_PIN_STREAMS=1`, new in 0.3.1) as the dominant cause of the
remaining target-side slowdown on this shape.

The first configuration tested with both fixes (`I0`) also disabled the custom
SM121 indexer paths and restored long-context behavior (see the canonical
section above). `CERT2_MAX_M=4`, `L2_PREFETCH=0` and single-flag L2 isolation
remain untested; combined arm configs are generated by `make_arm_configs.py` in
git-ignored `config/arm-sharedoff_*.local.json`.

## Canonical `tp3-triangle` comparison — L0 boot1

L0 (`MTP_SHARED_CERT2=0`, `L2_PERSIST_LIMIT_MB=0`, `L2_PIN_STREAMS=0`) was also
run on the canonical suite (`tp3-triangle`, sha `f383b92ecc56…`) on the same
container after the screen (`L0-sharedoff-l2pinoff-0436`; manifest
`raw/manifests/2026-12-31T043506Z-L0-sharedoff-l2pinoff-0436-tp3-triangle.json`).
Because the screen had already warmed the same container's prefix cache, the
canonical run had prefix-cache hits on `decode_short`, `prefill_8k` and
`sampled_c4`; reference prelude reported 0% hits throughout. Treat this as
boot1 diagnostic evidence; `I0` and a fresh `L0` boot2 are run without a prior
screen for clean comparison.

| Case | 0.1.2 reference (canonical) | L0 boot1 (canonical, after screen) | Change |
|---|---:|---:|---:|
| decode_short (T=0) | 31.46 | 29.42 | −6.5% |
| prefill_8k (T=0) | 20.39 | 29.88 (prefix-cached; uncached screen 19.89) | cache-inflated |
| ctx_32k (T=0) | 10.04 | 8.29 | −17.4% |
| ctx_128k (T=0) | 3.20 | 1.68 | −47.5% |
| sampled_c1 (T=1) | 32.85 | 30.93 | −5.8% |
| sampled_c4 (T=1) | 80.89 | 81.90 (partly cached) | +1.2% |
| sampled_c8 (T=1) | 112.69 | 105.52 | −6.4% |
| sampled_c16 (T=1) | 145.86 | 145.13 | −0.5% |

TTFTs (canonical): `decode_short` 483 ms vs 771 ms (cached); `prefill_8k` 0.39 s
vs 4.84 s (cached; uncached screen 5.13 s); `ctx_32k` 22.64 s vs 17.63 s;
`ctx_128k` 144.75 s vs 72.33 s; `sampled_c4` 2.08 s vs 3.61 s (partly cached);
`sampled_c16` 9.03 s vs 8.55 s. Decode stream speed was 30.2 vs 33.0 tok/s at
c1 (T=0) and 32.25 vs 34.84 at sampled c1, i.e. roughly 3–8% lower, while
long-context prefill TTFT grows from +28% at 32k to +100% at 128k. This points
to a separate context-scaling prefill regression in 0.3.1, not the MTP or
persisting-L2 paths. The candidate target also loads 391 BF12 linears vs 228 in
`0.1.2` (130 vs 293 BF16 linears), another candidate target difference not yet
isolated.

## Canonical `tp3-triangle` — I0 boot1 (clean fresh boot)

I0 adds `SM121_INDEXER=0`, `SM121_INDEXER_PROLOGUE=0`,
`SM121_INDEXER_TP_SHARD=0` and `SM121_TMA_INDEXER=0` to the L0 base. It was
booted fresh and ran the canonical suite immediately (no prior screen), so its
prefix-cache profile matches the reference prelude (0% hits during measured
cases): `raw/manifests/2026-12-31T044630Z-I0-sharedoff-l2pinoff-indexeroff-0450-tp3-triangle.json`.

| Case | 0.1.2 reference | I0 boot1 | Change |
|---|---:|---:|---:|
| decode_short (T=0) | 31.46 | 29.37 | −6.6% |
| prefill_8k (T=0) | 20.39 | 19.40 | −4.9% |
| ctx_32k (T=0) | 10.04 | 9.81 | −2.3% |
| ctx_128k (T=0) | 3.20 | 3.06 | −4.4% |
| sampled_c1 (T=1) | 32.85 | 30.94 | −5.8% |
| sampled_c4 (T=1) | 80.89 | 76.66 | −5.2% |
| sampled_c8 (T=1) | 112.69 | 107.72 | −4.4% |
| sampled_c16 (T=1) | 145.86 | 147.91 | +1.4% |

TTFTs: `prefill_8k` 4.87 s vs 4.84 s; `ctx_32k` 18.22 s vs 17.63 s;
`ctx_128k` 74.88 s vs 72.33 s. The long-context prefill regression seen with
the indexer enabled (L0: 22.6 s / 144.8 s) is gone. MTP acceptance is also
restored: mean 2.39, avg rate 53.9%, weighted per-position 0.726/0.479/0.384
(reference: 2.39 / 51.7% / 0.712/0.476/0.397). Preflight temps 42–47 °C,
clocks 2177/2177/2190 MHz. This is the first configuration that restores
reference-level behavior on every canonical case; it is still roughly 3–7%
behind reference on most single/normal-batch cases and slightly ahead on c16,
so it is a repair, not a banked speedup.

### I0 boot2 (clean repeat)

Second clean cold boot (`I0-sharedoff-l2pinoff-indexeroff-boot2-0453`; manifest
`raw/manifests/2026-12-31T045342Z-I0-sharedoff-l2pinoff-indexeroff-boot2-0453-tp3-triangle.json`)
pre-boot temperatures 49.8/46.8/46.8 °C, preflight 49.7/44.2/44.2 °C, clocks
2177/2177/2190 MHz. Results were consistent with boot1:

| Case | 0.1.2 reference | I0 boot1 | I0 boot2 |
|---|---:|---:|---:|
| decode_short | 31.46 | 29.37 | 29.38 |
| prefill_8k | 20.39 | 19.40 | 20.13 |
| ctx_32k | 10.04 | 9.81 | 9.49 |
| ctx_128k | 3.20 | 3.06 | 3.09 |
| sampled_c1 | 32.85 | 30.94 | 31.08 |
| sampled_c4 | 80.89 | 76.66 | 76.90 |
| sampled_c8 | 112.69 | 107.72 | 104.70 |
| sampled_c16 | 145.86 | 147.91 | 146.06 |

`ctx_32k`/`ctx_128k` TTFTs were 18.23/74.90 s vs reference 17.63/72.33 s.
Acceptance mean 2.40, rate 54.2%, weighted per-position 0.732/0.472/0.339.
The repair is repeatable across two clean cold boots.

### Clean on-indexer control (L0 fresh boot)

To remove the prior-screen confound, L0 was booted fresh and run directly on
the canonical suite (`L0-fresh-control-0500`; pre-boot temperatures
45.8/43.8/43.8 °C; manifest
`raw/manifests/2026-12-31T050134Z-L0-fresh-control-0500-tp3-triangle.json`).
It reproduced the long-context regression without any prior screen in the
container:

| Case | L0 (indexer on), fresh | I0 (indexer off), boot1 / boot2 |
|---|---:|---:|
| decode_short | 29.43 | 29.37 / 29.38 |
| prefill_8k | 18.58 (TTFT 5.27 s) | 19.40 / 20.13 (TTFT 4.87 / 4.76 s) |
| ctx_32k | 8.29 (TTFT 22.88 s) | 9.81 / 9.49 (TTFT 18.23 s) |
| ctx_128k | 1.67 (TTFT 145.48 s) | 3.06 / 3.09 (TTFT 74.88 / 74.90 s) |
| sampled_c1 | 31.03 | 30.94 / 31.08 |
| sampled_c4 | 74.65 | 76.66 / 76.90 |
| sampled_c8 | 107.82 | 107.72 / 104.70 |
| sampled_c16 | 145.98 | 147.91 / 146.06 |

The fresh on-indexer control therefore confirms that the custom SM121 indexer
path is responsible for the context-scaling prefill regression: disabling it
roughly halves `ctx_128k` TTFT and cuts `ctx_32k` TTFT by ~20%, while leaving
decode and normal batching unchanged or slightly improved.

### Telemetry and safety checks

- Node GPU clocks during bench preflight: 2177 MHz (Spark6-lan/Spark4), 2184–2190
  MHz (Spark5); no clock drop. Preflight temperatures 42–49 °C, power 7–10 W.
  Pre-boot thermal maxima stayed below 50 °C for every arm (all < 55 °C gate).
  Reference prelude was cooler (36–38 °C) because it was the first boot of the
  session; repeated candidate boots raised the pre-boot thermal zones to ~44–49
  °C. No thermal throttling was observed.
- `MemAvailable` at bench preflight was 5.9–8.9 GiB across nodes; all containers
  ran with the startup and steady 2 GiB guard verified. The 03:04Z head kill
  remains documented separately in `INCIDENT_2026-12-31_0304_head_guard_kill.md`.
- Hardware/JIT caveat: A0's first sweep logged Triton JIT compilation warnings
  for `store_cache_checkpoints_kernel`, `fused_recurrent_gdp_decode_kernel` and
  `_causal_conv1d_fwd_kernel`; later boots reuse the shared `/cache` Triton
  cache. Screen timings are diagnostic and cold-boot timing is not a
  qualification; use the canonical suite and repeated boots for any claim.
- The screen suite's all-temperature-0 definition means its "sampled" rows are
  greedy decode. Preserve the recorded suite/manifests; use the canonical
  `tp3-triangle` suite for sampled comparisons and qualification.

## End of window — production restored

`restore_reference.sh` stopped the candidate container on all three nodes,
started the `ref-012` `0.1.2` configuration, verified every rank, resumed the
StarGate ring and exited 0 at 05:10:36Z (`raw/restore_012_end_of_window.log`,
`restore_start=2026-12-31T05:08:02Z`, `cluster READY`, `restore_end=...`,
`exit=0`). Independent post-restore check: all three nodes run
`spark-nemochonk:0.1.2`, `/health` returns HTTP 200, `/v1/models` lists
`NemoChonkFlash`, and `workers.sh status` shows `ds41f-ring` healthy with
`drained=false` and `gateway_drained=false`; Ring 2 was never drained and
continued serving traffic (its Ring 2 `ring2` session was active during
restore). All eight candidate run consoles ended `exit=0`; the full offline
suite (940 tests) passed (`raw/full_pytest_overnight_final.log`).

No promotion, freeze, qualification checklist, needle or fresh 0-ULP gate was
attempted. The four repairs to keep (`MTP_SHARED_CERT2=0`, `L2_PERSIST_LIMIT_MB=0`,
`L2_PIN_STREAMS=0`, SM121 indexer flags off) remain an unqualified hardware
finding, not a new production default.

## Morning continuation — MTP shared-path isolation and single-flag root causes

After restoring production at 05:10:36Z, Ring 1 stayed idle until 05:21:08Z
(>10 minutes) and then a second drained window was opened for five targeted
arms. Production `0.1.2` was restored again after these arms
(`raw/restore_012_after_morning_arms.log`).

### C2g — shared MTP with CERT=2 head disabled

`C2g-lmheadoff-0521` kept `MTP_SHARED_CERT2=1` and set only
`LM_HEAD_CERT2=0` (canonical `tp3-triangle`; manifest
`raw/manifests/2026-12-31T052444Z-C2g-lmheadoff-0521-tp3-triangle.json`).
Live rolling logs during the measured cases showed mean acceptance 1.00–1.06
and 0–2.1% draft acceptance at both T=0 and T=1, and timings matched A0/C2b:
decode_short 9.83, prefill_8k 7.17, ctx_32k 3.83, ctx_128k 1.04, sampled_c1
9.68, c4 27.04, c8 36.78, c16 46.19 tok/s; TTFT 0.80/9.82/40.87/219.10 s.
This rules out the freed BF16 `lm_head` (C2f), fused graph (C2b), `get_top_tokens`
fast path only, and CERT=2 (`LM_HEAD_CERT2=0`) as the shared-path cause. The
defect is in the shared-MTP graph/capture/sample hooks themselves and remains
unfixed; `MTP_SHARED_CERT2=0` is the functional workaround.

### I1 — `SM121_TMA_INDEXER=0` alone

`I1-tmaidxoff-0541` on the L0 base (shared off, L2 persist/pin off; manifest
`raw/manifests/2026-12-31T054213Z-I1-tmaidxoff-0541-tp3-triangle.json`):
decode_short 29.41, prefill_8k 19.61, ctx_32k 8.43, ctx_128k 1.73, sampled_c1
31.04, c4 72.91, c8 106.37, c16 145.92 tok/s; TTFT 0.48/5.20/22.54/141.07 s;
acceptance mean 2.51 / 53.9%. TMA-off alone did **not** recover long context
(141.1 s vs L0 145.5 s), so the TMA kernel is not the primary cause.

### I2 — `SM121_INDEXER=0` alone (keep AOT prologue)

`I2-scoreoff-0549` set only `SM121_INDEXER=0` on the L0 base, keeping
`SM121_INDEXER_PROLOGUE=1` (manifest
`raw/manifests/2026-12-31T055056Z-I2-scoreoff-0549-tp3-triangle.json`):
decode_short 29.30, prefill_8k 20.66, ctx_32k 9.68, ctx_128k 3.12, sampled_c1
31.00, c4 77.44, c8 106.04, c16 144.06 tok/s; TTFT 0.48/4.84/18.23/74.97 s;
acceptance mean 2.49 / 57.3%. This matches I0 on long context, proving the
custom scalar-FP32 0-ULP **indexer score kernel as a whole** is responsible for
the depth-scaling prefill regression. The AOT prologue alone is harmless when
the score kernel falls back to the legacy Triton path.

### L2a/L2b — the 18 MiB persisting-L2 reservation alone is causal

Both arms ran the diagnostic screen suite on the functional `sharedoff` base:

| Arm | Change on sharedoff | `L2_PERSIST_LIMIT_MB` | `L2_PIN_STREAMS` | `L2_PIN_STREAMS_MAX_M` | decode_short | prefill_8k | sampled_c1 | sampled_c4 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `M0-sharedoff-0400` | none | 18 | 1 | 48 | 24.76 | 13.26 | 27.05 | 55.16 |
| `L2a-persist0-0557` | reserve off, pin on | 0 | 1 | 48 | 29.32 | 19.83 | 32.28 | 73.15 |
| `L2b-pinmax0-0601` | reserve on, pin consumers off | 18 | 1 | 0 | 24.89 | 13.39 | 27.05 | 54.70 |
| `L0-sharedoff-l2pinoff-0431` | both off | 0 | 0 | 48 | 29.24 | 19.89 | 32.38 | 71.59 |

L2a and L2b are complementary single-flag isolations: disabling the reservation
while leaving the pinning path enabled recovered L0-level throughput, while
keeping the 18 MiB reservation with all pin consumers disabled (MAX_M=0) stayed
at M0-level throughput. Acceptance was flat (M0 2.44, L2a 2.45, L2b 2.47;
L0 2.51); clocks were 2177/2177/2190 MHz; preflight temperatures 43–48 °C. The
`cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 18 MiB)` request (75% of
GB10's 24 MiB L2) is therefore the dominant L2 cost, not the per-launch pin
copies/windows. Both L2 flags off remain the clean repair.

### Process note

While starting C2g, `run_one_arm.sh` assumed Ring 1 was still drained from the
overnight window; after the 05:10 restore it was not. The candidate booted at
05:21:21Z with the gateway undrained, but the bench preflight correctly refused
to measure (exit 1) and Ring 1 never routed traffic (`load=0`; last request
finished 03:04:06Z). Ring 1 was drained at 05:24:36Z before the arm was
measured. `run_one_arm.sh` now explicitly drains `ds41f-ring` and aborts before
replacing the container unless both `drained` and `gateway_drained` are true.


## Final qualification window — rebuilt image, probe, shared-MTP validation, two boots, needles

After the 06:07:47Z restore, Ring 1 stayed idle until a third drained window
was opened at 06:17:57Z (last request 03:04:06Z; production had been healthy
since 06:07:47Z). Production was restored again at 07:22:37Z
(`raw/restore_012_after_qualification.log`, exit 0) and verified at 07:24:07Z:
`/health` 200, Ring 1 `drained=false`/healthy, all three ranks running
`spark-nemochonk:0.1.2`, Ring 2 untouched and still handling traffic.

### Final image and offline tests

Three image builds were used during this window while fixes were discovered:

| Build (UTC) | Commit | Image ID on Spark6-lan/Spark4 | Outcome |
|---|---|---|---|
| 06:18 | `795038e` | `sha256:1e4c9f30…` | prefill-resample fix; probe failed router spill gate |
| 06:28 | `879898c` | `sha256:2e0e670b…` | router unroll; probe reached ClampedReLU2/router exactness |
| 06:42 | `5427a30` | `sha256:5f03ef09…` | final image; probe passed; used for all final boots |

For the final image, Spark5's containerd image ID is
`sha256:d6b7c0db…` (same created time and `0.3.1` label); SHA-256 of the runtime
`cert2_lmhead.py`, `libsm121_moe_router.so`, and
`/workspace/probe_sm121_wave12.py` is identical on Spark6-lan, Spark4, and
Spark5. `raw/image_ids_candidate_20261231T064249Z.txt` records the build and
the previously observed Spark5 ID mapping difference.

The full offline suite on the final source passed: **943 tests, exit 0**
(`raw/full_pytest_final.log`). Earlier runs caught and fixed remaining stale
`SM121_INDEXER`/`MTP_SHARED_CERT2` assertions and the new tests were kept.

### Hardware probe and fixes

`scripts/probe_sm121_wave12.py` (in-image GB10 run while Ring 1 was drained
and stopped) exposed and validated three fixes:

1. **Router spills:** `sm121_bf16_gate_sigmoid_bias_topk_kernel<4/16>` had
   `STACK=16/64` from a runtime-indexed `lane_acc[MAX_M]`. Unrolling over
   compile-time `MAX_M` with an `m < num_tokens` predicate gives `REG:48
   STACK:0 LOCAL:0`.
2. **ClampedReLU2 reference:** at M=33 the probe's NumPy `tanh` differed by 1
   FP32 ULP from CUDA `tanhf` at a BF16 tie (`5.53125` -> exact square
   `28.3125067`, midpoint `28.3125`). A GPU diagnostic showed the fused kernel
   matches production Triton `_clamped_relu2` with **0 mismatches at M = 17,
   32, 33, 64, 128**; the probe now uses production Triton on CUDA (NumPy is
   kept for the CPU-only self-test).
3. **Router sigmoid exactness:** at M=65 score-space routing, CUDA `expf`
   (not correctly rounded) flipped 33/650 weights by 1 ULP against the IEEE
   reference. Using binary64 exp rounded to binary32 on device gives 0 id and
   0 weight mismatches at M=1/16/65 and still 0 spills.

Final in-image probe (2026-12-31T06:52:16Z, Spark6-lan GB10):

```
[probe_sm121_wave12] SM121a Wave-12 (0.3.1) probe PASSED in 5.49s on NVIDIA GB10:
8 CUDA .so libs 0 spills, ABIs {'bf12ug': 6, 'frwr': 4, 'cert2': 3, 'sgdp': 2,
'sdsa': 4, 'zskip': 3, 'sm121_router': 1}, TMA(bf12=1,sdsa=1,zskip=1),
12A/12B/12C/12D 0-ULP.
```

Evidence: `raw/probe_sm121_wave12_final_0652.log` and `.json`; full diagnosis in
`analysis/probe_and_router_exactness.md`.

### Shared-MTP fix hardware validation

`R1-sharedon-0652` set only `MTP_SHARED_CERT2=1` on the repaired defaults
(`L2_PERSIST_LIMIT_MB=0`, `L2_PIN_STREAMS=0`, `SM121_INDEXER=0`) and ran the
canonical suite (`raw/manifests/2026-12-31T065452Z-R1-sharedon-0652-tp3-triangle.json`).
Acceptance returned to **mean 2.470 / 52.4% draft acceptance** (11 rolling
samples), versus ~0% in every pre-fix shared arm (A0, C2b, C2f, C2g). The
prefill replay resample bug and fix are documented in
`analysis/mtp_shared_acceptance_rootcause.md`.

Shared-on was nevertheless slower than canonical shared-off on the same image
in 7 of 8 cases (2.8–6.9% lower aggregate TPS; ctx_128k equal), so
`MTP_SHARED_CERT2=0` remains the canonical default:

| Case | Canonical boot mean | `R1-sharedon-0652` | Shared-on vs canonical |
|---|---:|---:|---:|
| decode_short | 31.33 | 29.17 | -6.9% |
| prefill_8k | 19.56 | 18.31 | -6.4% |
| ctx_32k | 9.76 | 9.49 | -2.8% |
| ctx_128k | 3.10 | 3.10 | 0.0% |
| sampled_c1 | 30.51 | 28.91 | -5.2% |
| sampled_c4 | 77.66 | 73.26 | -5.7% |
| sampled_c8 | 106.89 | 105.95 | -0.9% |
| sampled_c16 | 144.35 | 141.64 | -1.9% |

### Canonical two-boot result

Two clean cold boots of the final image and canonical `config/cluster.json`
were run on the drained ring (`R1-canonical-0701`,
`R2-canonical-0710`; manifests `raw/manifests/2026-12-31T070258Z-…` and
`2026-12-31T071202Z-…`). Cases are in canonical suite order.

| Case | `0.1.2` ref agg tok/s | boot 1 agg tok/s | boot 2 agg tok/s | boot 2 vs ref | ref TTFT s | boot1/boot2 TTFT s |
|---|---:|---:|---:|---:|---:|---:|
| decode_short | 31.46 | 31.22 | 31.44 | -0.1% | 0.771 | 0.495 / 0.481 |
| prefill_8k | 20.39 | 19.88 | 19.23 | -5.7% | 4.842 | 4.899 / 4.877 |
| ctx_32k | 10.04 | 9.72 | 9.80 | -2.4% | 17.630 | 18.177 / 18.217 |
| ctx_128k | 3.20 | 3.10 | 3.10 | -3.1% | 72.332 | 75.186 / 74.989 |
| sampled_c1 | 32.85 | 30.53 | 30.48 | -7.2% | 0.915 | 0.704 / 0.706 |
| sampled_c4 | 80.89 | 78.76 | 76.55 | -5.4% | 3.615 | 3.551 / 3.581 |
| sampled_c8 | 112.69 | 107.06 | 106.71 | -5.3% | 5.579 | 5.480 / 5.479 |
| sampled_c16 | 145.86 | 144.36 | 144.34 | -1.0% | 8.550 | 9.164 / 9.102 |

- Boot spread: 0.01–3.4% across cases (worst `prefill_8k` 3.4% and
  `sampled_c4` 2.9%). Sample counts were 512/256/256/256/512/2048/4096/8192
  output tokens; temperature 0 for the first four and 1.0 for sampled cases.
- Draft acceptance: boot 1 mean **2.527** / 57.0% (n=13); boot 2 mean
  **2.489** / 57.0% (n=14); 3 draft tokens; prefill temperatures
  50.2/46.1/46.3 °C and 46.1/44.0/44.8 °C, clocks 2177/2177/2190 MHz
  (2184 on Spark6-lan boot 1), no external traffic, gateway drained throughout.
- Verdict: this is a **repair, not a speedup**. `decode_short` (-0.4% mean) and
  `sampled_c16` (-1.0%) are at/below the 1% threshold; the other six cases are
  2.4–7.1% lower than the same-session reference. Short-prompt TTFT improved
  substantially (0.48 s vs 0.77 s; 0.70 s vs 0.91 s). No promotion or freeze.

### Long-context needles

On canonical boot 2 (gateway drained, no external traffic):
`tools/needle.py` at 32k and 128k both found **5/5** archives:

| Target | Actual prompt tokens | First token s | Prefill tok/s | Decode tok/s | Found |
|---|---:|---:|---:|---:|---:|
| 32768 | 32790 | 26.4 | 1243 | 48.9 | 5/5 |
| 131072 | 131225 | 111.4 | 1178 | 44.0 | 5/5 |

Evidence: `raw/needle_R2-canonical-0710_32k.log` and `_128k.log`.

### Remaining

Not attempted: `tools/gate` perplexity/tool-call/coding gates, freeze, or
promotion. The canonical default stays the repaired configuration
(`MTP_SHARED_CERT2=0`, `L2_PERSIST_LIMIT_MB=0`, `L2_PIN_STREAMS=0`,
`SM121_INDEXER=0`); the shared-MTP hook fix is retained for when that path is
re-enabled, and production remains `0.1.2`.
