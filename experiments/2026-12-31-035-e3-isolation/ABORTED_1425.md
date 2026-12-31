# Aborted window — 2026-12-31T14:23Z (owner access restored)

**Status:** window aborted during A0 at `2026-12-31T14:25:37Z`; Ring 1
restored to service on `0.1.2` without a restart; no candidate arm booted.

## What happened

1. Ring 1 had been idle since `2026-12-31T13:11:59Z` and was healthy on
   `0.1.2` after the 034 restore. At `14:22:58Z` the isolation window opened on
   the 10-minute idle rule, drained Ring 1 cleanly (two proofs at 14:23:06Z and
   14:23:11Z, external TCP `:8000` = 0), and started the A0 `0.1.2` reference
   bench at `14:23:12Z`.
2. At ~`14:25:00Z` the owner tried to use Ring 1. Because the ring was drained,
   StarGate returned HTTP 503 `no_healthy_workers` for requests
   `3733b38c-c7bf-4126-bfe2-5ab28245fc4e` and
   `17d42571-4986-48c8-8833-81119df04c4d` (metadata only; no prompt content).
3. The owner asked whether the ring was up. At `14:25:37Z` the window was
   cancelled. Cleanup verified the still-running production `0.1.2` container
   and called `workers resume ds41f-ring` without restart.
4. Post-abort state: Ring 1 `{drained:false, gateway_drained:false,
   is_healthy:true, load:0, served_model:NemoChonkFlash}`, `/health` 200; the
   bench self-aborted when it detected `gateway_drained=false` and
   `drained=false` after readmission. Ring 2 was untouched.

## Disposition of the partial A0 run

The partial A0 manifest and bench log are preserved under `raw/aborted/` and
must **not** be used as benchmark evidence: the benchmark aborted with
`gateway drain violated during benchmark case` after readmission. Only
`decode_short`, `prefill_8k`, `ctx_32k`, `ctx_128k`, and `sampled_c1` completed
before readmission; the full suite was not run. The raw receipt and drain proof
are retained in `raw/`.

`config_audit.txt` and `offline_pytest.log` are offline preparation artifacts
for the isolation window; they do not depend on the aborted ring run.

## Lesson for the next window

- Do not take Ring 1 merely because it has been idle for a long period if the
  owner has indicated they may use it. Wait for an explicit owner handoff
  (`ALLOW_EXPLICIT_HANDOFF=1`) or a fresh confirmation that the ring is ours.
- If the owner needs the ring mid-window, abort immediately and restore/verify
  `0.1.2` before doing anything else; `run_window.sh`'s cleanup path is designed
  to do this (candidate started → verified restart; A0-only → verify running
  `0.1.2` and resume without restart).

The E3 result from the completed 034 window is unaffected by this abort.
