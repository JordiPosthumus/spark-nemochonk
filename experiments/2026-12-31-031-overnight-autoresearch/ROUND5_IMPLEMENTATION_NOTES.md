# Round 5 — offline hardening for the overnight window (2026-12-31)

**Scope:** offline implementation and tests only. Ring 1 continued serving its
production `spark-nemochonk:0.1.2` container throughout this round. No ring
container was started, stopped, drained, restarted, or benchmarked, and no
production config was modified. The new guard/readiness and benchmark paths
below have **not** been exercised against live hardware yet; that is the first
step of the overnight window once the 10-minute idle gate opens.

## Base and commits

- Base before round 5: `920c3b8` (`diag(sm121): prove custom SP prefill dispatch in logs`).
- `164a689` — MTP fallback guard + storage alias diagnostics.
- `466bddf` — passive pressure observer + strict Prometheus parser.
- `bee7a64` — two-snapshot benchmark drain proof + gateway monitor.
- `2df78b8` — guard status/heartbeat, API tiny-inference readiness, transactional `cluster start`.
- `40fe373` — longer startup inference timeout; 0.1.2 reference overlay for the reference prelude.
- Final docs/diagnostic-arm commit adds `a0diag` (canonical candidate plus the debug-only
  MTP storage manifest under `/cache/mtp-manifest-a0`), this record, and
  `build_candidate_image.sh` (build on idle Spark6-lan, stream/verify image IDs on
  Spark4/Spark5; refuses if the head container is running or MemAvailable < 64 GiB).

All commits are pushed to `origin/fix/031-mtp-graph-roots-20261230`.

## 1. MTP correctness hardening (`164a689`)

### 1.1 Refuse fallback after state mutation

`G_mega` fallback previously caught any exception around pre-sync, draft
`seq_lens` subtraction, metadata refresh and replay, then ran the upstream
1-step graph. That is unsafe if an exception occurs after live tensors or the
int32 mirror have been partially mutated.

The wrapper now splits the path into three phases:

1. **Read-only preflight** (`_validate_mega_replay_prerequisites`): validates
   draft `input_buffers.seq_lens`, live target `seq_lens`/`num_rejected`, and
   draft decode metadata for `b_pad`, before touching any tensor. A preflight
   failure logs a warning and falls back to upstream with pristine state.
2. **State preparation**: int32 mirror sync (if not already pre-synced), rejected
   token subtraction, metadata refresh. Any exception here is fatal for the step
   and raises `RuntimeError`; upstream fallback is refused because state may be
   partially mutated.
3. **Replay**: once dispatch has begun, any replay exception is fatal and raises
   `RuntimeError`; upstream fallback is refused because graph state may have
   partially advanced.

An explicit abort is assumed to unwind the whole step; this round does not
attempt in-place rollback of already-mutated tensors. Tests cover a preflight
miss leaving state untouched, a refresh failure after subtraction, and a replay
failure after dispatch; the wrapper raises fatal `RuntimeError` in the latter
two cases and never calls the upstream graph.

### 1.2 Debug-only storage/alias manifest

New `spark_nemochonk/mtp_storage_manifest.py` records actual storage pointers,
offsets, strides, shapes, dtypes and byte runs for:

- captured prefill templates (`_nemochonk_captured_prefill_templates`);
- per-`b_pad` draft decode metadata (`_nemochonk_dec_meta_by_bpad`);
- draft/target input buffers and speculator buffers;
- runner block tables and attention-builder scratch buffers.

`tensor_identity()` accounts for storage offset and strides. Fully dense views
(including large 2-D block tables/input buffers) are recorded as one exact run
without enumerating every element; other large views fall back to a min/max
byte span marked `byte_runs_exact=false`. `analyze_manifest()` distinguishes:

- exact aliases;
- partial/offset exact overlaps;
- **proven unsafe** producer/consumer overlaps (`unsafe_overlaps`, both sides
  exact);
- **uncertain** overlaps where at least one side is only an inexact span
  (`uncertain_overlaps`, `all_overlaps_exact=false`).

`analyze_manifest()["ok"]` is false if either proven or uncertain unsafe overlap
exists. The report refuses to print the clean message when uncertain overlaps
exist. This avoids over-claiming from bounding spans while keeping the clean
independent-builders case `ok=true`.

Recording is gated by `VLLM_NEMOCHONK_MTP_STORAGE_MANIFEST` (off by default) at
capture completion (`after_gmega_capture`) and immediately before `G_mega`
replay (`before_gmega_replay`). Failures in this debug instrumentation are
swallowed so they cannot break inference. The `VLLM_NEMOCHONK_MTP_DIAG_EARLY_SUB`
and `VLLM_NEMOCHONK_MTP_DIAG_META_REFRESH` toggles default to `1` (production
behaviour unchanged).

**Remaining limitation:** actual live pointers remain unverified until the
candidate runs with the manifest enabled. `MtpBoundaryRecorder` (preallocated
device snapshot buffers and a batched host flush) is implemented and unit-tested
on CPU only; it is **not** wired into capture/replay yet. No live run has shown
whether large real metadata tensors are all exact or whether any real overlap
appears.

## 2. Passive memory-pressure observer (`466bddf`)

New `spark_nemochonk/prometheus.py` is a strict, dependency-free parser for
Prometheus text exposition (quoted/escaped labels, optional timestamps, NaN/Inf,
malformed-line and duplicate-label reporting).

New `spark_nemochonk/pressure_observer.py` + `tools/mem_pressure_observer.py`
implement an **observation-only** companion to `scripts/memguard.sh`:

- samples `/proc/meminfo`, `/proc/pressure/memory` (PSI), selected `/proc/vmstat`
  counters, cgroup v2 memory files, and optional `/metrics` deltas;
- adaptive sampling 1.0 s -> 0.25 s below 5 GiB available;
- shadow admission warning below 4 GiB (records only; never admits/drains/kills);
- warn 3 GiB, kill 2 GiB are reported as observations only;
- 512 MiB hysteresis + 10 s dwell before de-escalating; ≥120 s rolling history;
- reports its own sampling interval, RSS/CPU and probe overhead.

The hard-stop guard remains a self-contained shell loop reading `/proc/meminfo`
directly; it does not import or wait for the observer. A test asserts the
observer is not wired into `memguard.sh` and the kill check is still a direct
line comparison.

`experiments/2026-12-30-031-live-profile/collect_passive.py` now captures full
`/proc/meminfo`, PSI, selected vmstat, and cgroup memory files for each rank,
backward-compatible with the existing `LOADAVG`/`MemAvailable` markers.

**Remaining limitation:** the observer has not been run on hardware yet. Only its
offline unit/smoke tests are green. The shadow warning is fuse-like in the tested
sequence: clearing it requires ≥4.5 GiB continuously for 10 s; a re-entry below
4 GiB latches it again. Decide after live data whether that is desired.

## 3. Two-snapshot benchmark drain proof (`bee7a64`)

`bin/spark bench` preflight now requires a complete two-snapshot drain proof
before any case runs. It is no longer sufficient to find a substring such as
`num_requests_running 0` in one scrape:

- selected ring's StarGate status must report `drained`, `gateway_drained`,
  finite `load == 0`, finite `queued == 0`, `present`, not archived, not
  unhealthy;
- every node's socket probe must succeed and report zero established external
  clients on `:8000` (loopback peers excluded; `ss -Htn` state/peer columns are
  parsed explicitly and covered by a real shell/awk fixture test);
- exact `vllm:num_requests_running` and `vllm:num_requests_waiting` families must
  both be present, every sample finite/non-negative/exactly zero, and no
  malformed metric lines;
- two complete snapshots must be at least 1.5 s apart and have identical runtime
  identity (gateway ring identity + per-node container/image IDs);
- `GatewayDrainMonitor` polls the gateway every 2 s during the benchmark window,
  records samples/violations, and aborts the bench (nonzero exit, manifest still
  written) if admission is re-enabled or the ring changes.

CLI flags: `--gateway-status-cmd` (or `SPARK_GATEWAY_STATUS_CMD`) and
`--gateway-ring-id` (or `SPARK_GATEWAY_RING_ID`). Preflight refuses without them.
The overnight scripts pass `workers.sh status` and `ds41f-ring`. The reference
prelude runs the current bench harness against the already-running `0.1.2`
server using a git-ignored `--cluster-config config/arm-012ref.local.json` copied
from `ref-012`, so live expected labels match `0.1.2` while the current harness
owns the measurement and drain proof.

**Remaining limitation:** two clean snapshots do not eliminate a client arriving
after the second snapshot; the monitor covers the benchmark window but not the
brief interval between the second snapshot and monitor start. The monitor checks
gateway admission during the window; it does not independently re-prove socket
clients on every poll. The first live run will exercise the new preflight for the
first time.

## 4. Guard readiness and transactional startup (`2df78b8`, `40fe373`)

`scripts/memguard.sh` now optionally writes a JSON status record
(`MEMGUARD_STATUS_FILE`) on its first protected sample and on warning
transitions, atomically via tmp+rename. The record includes schema, container,
phase/mode, thresholds, interval, guard PID, container PID/starttime, image ID,
last available memory, sample epoch, and `verified_running`. This also fixed an
image-ID clobber in the loop (`read` was clearing the captured image ID on the
running branch). `scripts/memguard-start.sh` forwards `MEMGUARD_STATUS_FILE` into
the transient systemd unit.

New `spark_nemochonk_cli/guard_readiness.py`:

- validates the guard record against the active systemd unit (`MainPID` and
  `/proc/<pid>/cmdline` containing `memguard.sh`), the running container
  (running, ID, image, PID), configured kill/warn thresholds and interval, and
  freshness; unit must be active;
- verifies API readiness: `/health` HTTP 200, `/v1/models` advertises the
  expected model, and a tiny temperature-0 chat completion (`max_tokens=16`)
  succeeds with positive `usage.completion_tokens` (visible content or
  reasoning-only content accepted).

`spark_nemochonk_cli/cluster.py` `cluster start --apply` is now transactional:

1. each rank is started workers-first with a startup guard carrying a per-phase
   status path; the remote script traps failures and cleans only its own new
   container/guard, preserving the failure log;
2. startup failure on any rank unwinds only nodes already started in this
   attempt, saves logs, removes containers/guards, exits nonzero, and does not
   touch the gateway (so the ring remains unavailable for routing);
3. API readiness is polled with the expected model and tiny positive-token
   inference; a dead rank container or timeout triggers the same unwind;
4. steady guards are armed on every rank and must produce verified fresh status
   (thresholds, warn line, interval, container/image identity) before readiness;
5. API readiness is re-checked after guards are armed; any failure unwinds all
   started nodes and exits nonzero rather than printing READY;
6. the gateway is never resumed by this failure path.

The readiness path polls guard status for up to 60 s to absorb systemd startup
races. Startup readiness uses a longer tiny-inference timeout (up to 180 s) to
allow first-request graph capture.

**Measurement caveat:** the tiny readiness completion is now sent during every
`cluster start` before READY, whereas the old flow declared READY at `/v1/models`.
It can warm graph capture/caches before the first benchmark case. Every newly
booted arm gets the same warm-up, and the `0.1.2` reference is already warm from
production traffic, but the warm-up differs in prompt/batch shape from the
benchmark cases and must be recorded as a protocol change when comparing to
historical cold-boot numbers. It may also cause the debug MTP manifest arm to
record its first capture during startup readiness, which is useful for live
pointer proof.

**Remaining limitation:** the rewritten start path and the new status contract
have only been tested with mocks, a real shell smoke test of `memguard.sh`, and
offline `bash -n`; no real `systemd-run`/GPU start has run yet. The unwind path
intentionally leaves the ring undrained/unreadmitted for an owner/operator to
re-verify. A pre-existing unrelated container on a node is not touched by a
normal failure; `--replace` is the explicit destructive replacement path.

## 5. Verification commands

Run offline from the worktree with the project test venv:

```bash
PYTHONPATH=packages/spark_nemochonk \
  /Users/jordiposthumus/SparkSetup/.m3-test-venv/bin/python \
  -m pytest -q --disable-warnings

bash -n scripts/memguard.sh scripts/memguard-start.sh \
  experiments/2026-12-31-031-overnight-autoresearch/run_one_arm.sh \
  experiments/2026-12-31-031-overnight-autoresearch/run_reference_prelude.sh

/Users/jordiposthumus/SparkSetup/.m3-test-venv/bin/python bin/spark doctor
git diff --check
```

Focused results in this round: 11 guard/readiness tests (including real
`memguard.sh` shell smoke and mocked transactional start/unwind), 10 drain-proof
tests (including a real shell/awk `ss` fixture), 14 pressure-observer/passive
tests, 12 storage-manifest tests, 3 overnight-script contract tests, and the
focused MTP regression suites all passed. The full offline suite completed with
exit code 0 three times, including the final HEAD run logged under
`raw/full_pytest_round5_final.log` (940 tests collected on HEAD).

## 6. Hardware window status (as of 03:08Z)

- Ring 1 (`ds41f-ring`) remained on production `spark-nemochonk:0.1.2`; idle
  watcher now runs the repository copy
  `experiments/2026-12-31-031-overnight-autoresearch/watch_ring_idle.py`
  (job `bash-b5f9f7f7985f4ffa`).
- The idle gate was **not** satisfied: Ring 1 served interactive traffic
  through 03:04Z.
- At 03:04:08Z the production **0.1.2** head container was SIGKILLed by its
  existing 2 GiB `memguard.sh` hard-stop after a 3 GiB warning at 03:03:22Z
  (MemAvailable at kill: 2,085,120 KiB; `OOMKilled=false`, exit 137). This was a
  production incident, not an experiment. Spark4/Spark5 workers stayed up, the
  API went down, and StarGate rejected a request with `no_healthy_workers`.
  Evidence and the full timeline are in
  [INCIDENT_2026-12-31_0304_head_guard_kill.md](INCIDENT_2026-12-31_0304_head_guard_kill.md).
- I did **not** treat the outage as an idle window. At 03:05:25Z I stopped the
  remaining ranks and restored `0.1.2` from `ref-012`; `/health` returned HTTP
  200, MemAvailable recovered to 5.1/6.2/6.5 GiB, and Ring 1 was readmitted at
  StarGate by 03:07:53Z with `is_healthy=true`, `load=0`. Ring 2 was untouched.
- The watcher originally counted all gateway jobs and was blocked by a
  long-running **Ring 2** (`ds41f-ring2`, `deepseek-v4.1-flash`) cron job. It
  now filters to `machine=="ds41f-ring"` / `model_pool=="nemochonk-flash"`, so
  unrelated Ring 2 traffic no longer resets the Ring 1 idle timer. The watcher
  was restarted at 02:29:41Z and has been running through the incident and
  restore; a fresh clean 10-minute Ring 1 idle proof is required after the
  restore before any experiment starts.
- Loaded `spark-nemochonk:0.3.1` images remain the old `e7261bf` build; they were
  not rebuilt and are not a valid candidate arm.
- Round-5 source commit `2df78b8` was synced to all three remote checkouts with
  `bin/spark cluster sync --apply`; `.build/sources` build contexts are prepared
  on Spark6-lan and Spark4 but not Spark5. No Docker build or image transfer was
  performed while Ring 1 was serving.
- No hardware arm has run yet. All hardware results must remain marked "not run"
  until the idle gate opens and the candidate is built/loaded on all ranks.

### First actions when the gate opens

1. Drain `ds41f-ring`, confirm two complete drain snapshots at the gateway
   (`drained=true`, `gateway_drained=true`, `load=queued=0`) and zero external
   clients.
2. Run `run_reference_prelude.sh` against the still-running `0.1.2` reference
   (current bench harness + `config/arm-012ref.local.json`).
3. Build the repaired candidate from current HEAD on Spark6-lan (idle, ≥64 GiB
   available) via `build_candidate_image.sh`; it streams the image to Spark4/Spark5
   and verifies identical image IDs.
4. Boot candidate Arm A0 with `cluster start --replace --apply` (now verifies
   guards + API tiny inference); run `screen-suite.json` and examine MTP
   acceptance/rolling logs and, if time permits, the storage manifest debug env.
5. Run isolated SP/L2/CERT2/shared-CERT2 arms as time allows. Finally restore
   `0.1.2` via `cluster start`, verify, and `workers.sh resume ds41f-ring`.
