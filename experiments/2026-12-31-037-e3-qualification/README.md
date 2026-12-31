# 037 — E3 winner qualification (canonical A-B-A, 0-ULP probes, needles)

Purpose: qualify the minimal E3 winner from
[035](../2026-12-31-035-e3-isolation/RESULTS.md) on the immutable canonical
`config/suites/tp3-triangle.json` suite, with a same-window interleaved A-B-A:
reference `0.1.2` A0 → candidate cold boot 1 → reference `0.1.2` A1 → candidate
cold boot 2 → restore `0.1.2`.

## Protocol

- Ring 1 (`ds41f-ring`) only, drained and proven twice per arm; Ring 2 untouched.
- Candidate config is supplied by `CANDIDATE_CONFIG` (git-ignored
  `config/arm-037-*.local.json`) and is generated from `config/arm-035-r3.local.json`
  with only the winning E3 subset turned off; no checked-in config is modified.
- Each candidate boot runs, on the drained ring:
  - canonical `tp3-triangle` with `--run-gates` (130 tool-call cases + 32k needle);
  - in-image Wave-12+13 0-ULP probe (`probe_sm121_wave12.py`, 8 CUDA libs, 0 spills);
  - 128k needle (`tools/needle.py`, expecting 5/5 archives);
  - boot 1 also runs the diagnostic `c1to5-longctx` sweep (c1–c5, canonical priority).
- Cooling gate is < 53 °C before every candidate boot; P0 clocks and post-run
  temps are recorded; MTP acceptance is in the startup/bench logs.
- Reference runs use the untouched `ref-012` production configuration.
- The window restores `spark-nemochonk:0.1.2` from `ref-012`, verifies all three
  rank image digests and the `0.1.2` label, resumes Ring 1, and verifies
  `drained=false` / `healthy=true` in `finally`/EXIT cleanup.
- No promotion or freeze without owner approval.

## Run

```bash
cd /Users/jordiposthumus/SparkSetup/nemochonk-lanes/wave13-032-consolidated
CANDIDATE_CONFIG=config/arm-037-candidate.local.json \
  experiments/2026-12-31-037-e3-qualification/run_qualification.sh
```

Use `ALLOW_EXPLICIT_HANDOFF=1` only when the owner has explicitly handed the
ring back; otherwise the script requires 10 continuous idle minutes.

## Evidence

Raw receipts, manifests, bench logs, probe JSON, needle logs, restore logs, and
acceptance analysis live under `raw/` (committed after the window).
