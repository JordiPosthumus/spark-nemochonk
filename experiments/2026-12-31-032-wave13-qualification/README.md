# 032 Wave-13 candidate qualification (2026-12-31)

## Candidate

- Worktree: `nemochonk-lanes/wave13-032-consolidated`
- Branch: `feat/0.3.2-consolidated`
- Image: `spark-nemochonk:0.3.2`
- Scope: Wave 13 Lanes 13A (`frwr ABI v5`, 704-thread in-place local WideResidual
  + 2-kernel PDL trunk prologue), 13B (`zskip` P1 feature v5, single-CTA
  zero-atomic fc2 + 12 KiB BF16 fc1 SMEM, M=17..48 TMA TC crossover gated off
  by the TMA-MoE safety invariant), and 13D (`cert2 ABI v4`, 16B `wmeta4` GEMV,
  8+1 1D TMA screen, zero-sync 96B greedy local argmax), on top of the repaired
  0.3.1 Ring 1 defaults (`MTP_SHARED_CERT2=0`, `L2_PERSIST_LIMIT_MB=0`,
  `L2_PIN_STREAMS=0`, `SM121_INDEXER=0`, `SM121_TMA_MOE_TC=0`).

## Protocol

- Offline gates on M3 first: full `pytest`, `bin/spark doctor`,
  `bin/spark build check`, `git diff --check`.
- Ring 1 is used only after the gateway has been idle for 10 continuous minutes
  and `ds41f-ring` is drained; Ring 2 (`ds41f-ring2`) is left untouched.
- Build on Spark6-lan only while the Ring 1 container is stopped.
- In-image hardware probe (`probe_sm121_wave12.py`, now with Wave 13A/13B/13D
  device 0-ULP frontiers) must pass before a candidate boot.
- Canonical benchmark: `config/suites/tp3-triangle.json` via `bin/spark bench`;
  at least two clean cold boots against the `0.1.2` reference, with thermal,
  clock, memory, drain-proof, and MTP-acceptance telemetry.
- Restore `spark-nemochonk:0.1.2` from `ref-012` and resume Ring 1 in a
  `finally` path, then verify `/health`, gateway status, and all rank images.
- No promotion or freeze without 0-ULP evidence and owner decision.

## Status

In progress (source integration and offline verification). Results and raw
evidence will be recorded here and in `RESULTS.md`.
