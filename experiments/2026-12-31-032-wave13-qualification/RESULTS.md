# Wave 13 (`0.3.2`) qualification results — 2026-12-31

## Verdict

**Reject the `0.3.2` candidate for Ring 1; no promotion was attempted.** The
candidate is functionally sound (in-image Wave 12+13 0-ULP probe and 32k/128k
needles all pass), but its canonical high-concurrency throughput regresses
reproducibly against both production `0.1.2` and the repaired `0.3.1` baseline.
Two config-level causes were isolated by single-group arms:

1. **13B (`ZERO_SKIP_ROWS=16`) — primary regression.** With
   `SM121_TMA_MOE_TC=0` (required safety invariant), lowering the zero-skip
   row limit from `48` to `16` removes the SIMT zero-skip path for M=17..48
   without enabling the TMA-MoE crossover. `sampled_c8`/`sampled_c16` drop
   **−16.5% / −15.8%** versus the same image with all Wave 13 flags off
   (R3→R4). Restoring `ZERO_SKIP_ROWS=48` recovers the loss (R5/R6).
2. **13D (`CERT2_LOCAL_ARGMAX=1`, `SM121_TMA_CERT2=1`) — secondary regression.**
   At fixed `ZERO_SKIP_ROWS=48`, 13D alone costs **−7.4% c4, −3.9% c8,
   −2.9% c16** and is neutral at c1/context cases (R3→R7). R5 (13A+13D) matches
   R7, so the two flags act as one group in this result.
3. **13A (`AOT_LOCAL_WIDERESIDUAL=1`, `FUSED_TRUNK_PROLOGUE=1`) — neutral.**
   R6 (13A only) is within noise of all-off R3 on every case.

The best repaired configuration (R6: 13A only, `ZERO_SKIP_ROWS=48`) merely
matches the `0.3.1` baseline (c8 106.06 vs 106.88, c16 146.27 vs 144.35; c1
slightly lower) and therefore does not justify promotion either. Production was
restored to `spark-nemochonk:0.1.2` and Ring 1 resumed; Ring 2 was never
touched.

## Window and protocol

- Ring 1 (`ds41f-ring`) had been idle since its last request at
  `2026-12-31T03:04:06Z`. The gateway was drained with two consecutive proofs
  (`drained=true`, `gateway_drained=true`, `queued=0`, `load=0`,
  `external_tcp_8000=0`) starting `07:46:46Z`, and remained drained for every
  experimental boot.
- Ring 2 (`ds41f-ring2`, `deepseek-v4.1-flash-ultra`) stayed active and
  untouched throughout.
- All timings use `bin/spark bench` and the immutable canonical suite
  `config/suites/tp3-triangle.json` (`sha256=f383b92ecc56…`). MTP off/on
  settings, TMA-MoE-off invariant, 2 GiB guard and canonical defaults were
  unchanged except for the explicitly labelled attribution overrides.
- Image builds ran on Spark6-lan only while Ring 1's container was stopped.

## Same-session reference A1 (`012-ref-wave13-a1`)

`spark-nemochonk:0.1.2` (`sha256:877bee454aa2…`), healthy before the window and
benchmarked on the drained ring at `07:46:51Z–07:51:44Z`. Manifest:
`raw/manifests/2026-12-31T074654Z-012-ref-wave13-a1-tp3-triangle.json`.
Preflight: 38.7 / 37.7 / 37.7 °C; clocks 2177 / 2177 / 2190 MHz. MTP: mean
acceptance 2.397, draft acceptance 53.0% (n=11).

| Case | agg tok/s | TTFT ms |
|---|---:|---:|
| decode_short | 31.98 | 744.3 |
| prefill_8k | 20.71 | 4713.9 |
| ctx_32k | 10.03 | 17521.1 |
| ctx_128k | 3.22 | 71805.7 |
| sampled_c1 | 31.68 | 865.8 |
| sampled_c4 | 79.25 | 3508.3 |
| sampled_c8 | 112.82 | 5518.9 |
| sampled_c16 | 148.17 | 8447.3 |

The two clean `0.3.1` canonical boots (`R1-canonical-0701`,
`R2-canonical-0710`) averaged
**31.33 / 19.55 / 9.76 / 3.10 / 30.51 / 77.66 / 106.88 / 144.35 tok/s** and are
used as the candidate's baseline below.

## Builds and probe findings

| Build (UTC) | Commit | Image (Spark6-lan/Spark4) | Outcome |
|---|---|---|---|
| 07:52 | `3a8239b` | `sha256:98e12088…` | Probe failed zero-spill gate: `cert2_screen_gemv_v2_kernel<4,48>` `REG:64 STACK:8` (`raw/probe_sm121_wave12_032.log`). Restored `0.1.2` at `08:04:56Z`. |
| 08:05 | `c7377fa` | `sha256:c68022ab…` | Spill fixed (`__launch_bounds__`: `<4,48>` → `REG:80 STACK:0`, all cert2 kernels 0 spills). Probe then stopped on Wave-12B because it forced the repaired default `SM121_INDEXER=0`; probe-local enablement fixed in `552cce0` (`raw/probe_sm121_wave12_032b.log`). |
| 08:17 | `88555af` | `sha256:87873137…` | **Final image** used for all boots; embedded probe passed in-image at `08:26:08Z` (`raw/probe_sm121_wave12_032_final.log/.json`). |

Final image `spark-nemochonk:0.3.2`, created `2026-12-31T04:17:44-04:00`,
label `0.3.2`: Spark6-lan/Spark4 `sha256:878731378f1cf02a0e24e7d6510c4c289cec729c5cd4133c90a5f2b8a9dfa06c`;
Spark5 `sha256:508ef00dcb19a71c1212b26a10dad3d9ec0ae599d824ebb887e0b3763b49d35b`
(containerd store ID mapping differs as on `0.1.2`/`0.3.1`; created time, label
and SHA-256 of `cert2_lmhead.py`, `libcert2_lmhead.so`,
`libfused_roce_wideresidual.so`, `libzskip.so` and the probe script match across
all three ranks).

Embedded probe result: PASSED in 14.26 s on GB10 — 8 CUDA `.so` libs, 0 spills,
ABIs `bf12ug=6, frwr=5, cert2=4, sgdp=2, sdsa=4, zskip=3, zskip_p1_feature=5,
sm121_router=1`, TMA `bf12=1, sdsa=1, zskip=1`, and 12A/12B/12C/12D +
13A/13B/13D 0-ULP (13A local WideResidual M=1/24/683 + PDL trunk prologue
M=1/4/24; 13B P1 M=1/4/12/16 N=768 P=3; 13D `wmeta4` pack, TMA screen dispatch
M=1/16/64, greedy local-argmax equal to exact FP32-dot argmax at M=1/16/64).

Offline gates: clean full `pytest` exit 0 at commit `3a8239b`
(`raw/full_pytest_final.log`, 1042 tests; pre-fix run
`raw/full_pytest_merge_pre_fix.log` only failed two stale-version docstrings);
after the cert2 launch-bound fix, `tests/test_032_wave13_consolidated.py` and
`tests/test_lane_13d_cert2_tma_wmeta4_local_argmax.py` passed, as did the probe
self-test; `bin/spark doctor` OK, `bin/spark build check` OK,
`git diff --check` clean.

## Candidate boots — canonical `config/cluster.json`

Both boots are clean replacements of the drained ring using the final image;
no prior screen or bench warmed the container. `R1` and `R2` reproduce each
other, and both preflight thermals (45–48 / 43 / 43–44 °C) were in the same
range as the `0.3.1` boots (46–50 / 44–46 / 45–46 °C), so temperature does not
explain the gap.

| Case | `0.1.2` A1 | `0.3.1` mean | `0.3.2` R1 | `0.3.2` R2 | R2 vs `0.3.1` | R2 vs A1 |
|---|---:|---:|---:|---:|---:|---:|
| decode_short | 31.98 | 31.33 | 30.77 | 30.74 | −1.9% | −3.9% |
| prefill_8k | 20.71 | 19.55 | 18.31 | 20.31 | +3.9% | −1.9% |
| ctx_32k | 10.03 | 9.76 | 9.44 | 9.75 | −0.1% | −2.8% |
| ctx_128k | 3.22 | 3.10 | 3.07 | 3.10 | 0.0% | −3.7% |
| sampled_c1 | 31.68 | 30.51 | 29.58 | 29.82 | −2.2% | −5.9% |
| sampled_c4 | 79.25 | 77.66 | 73.87 | 72.37 | −6.8% | −8.7% |
| sampled_c8 | 112.82 | 106.88 | 84.85 | 86.02 | **−19.5%** | **−23.8%** |
| sampled_c16 | 148.17 | 144.35 | 119.84 | 121.47 | **−15.9%** | **−18.0%** |

TTFT (ms) R1/R2: 483/476, 5191/4764, 18033/18023, 75029/74353, 703/704,
3530/3496, 5536/5491, 9041/8976. MTP acceptance R1 2.385 (49.6%, n=11), R2 2.478
(53.7%, n=13) versus A1 2.397 (53.0%) and `0.3.1` 2.527/57.0% and 2.489/57.0%
— acceptance is within sampling noise, so the loss is step time at high
concurrency, not draft quality.

## Attribution arms

All arms use the same `0.3.2` image and canonical `tp3-triangle` suite; each is
a fresh boot with Ring 1 drained. Overrides are relative to `config/cluster.json`
(`sha256=958baf41b9394bb1`). Full per-arm receipts with config/suite hashes and
preflight telemetry are in `raw/receipt_<label>.txt`, manifests in
`raw/manifests/`, acceptance in `raw/acceptance_<label>.json`.

| Arm | Label | Overrides vs canonical | decode | prefill_8k | ctx_32k | ctx_128k | c1 | c4 | c8 | c16 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| R3 | `R3-wave13-alloff-0846` | all five Wave-13 changes off (`AOT_LOCAL_WIDERESIDUAL=0`, `FUSED_TRUNK_PROLOGUE=0`, `CERT2_LOCAL_ARGMAX=0`, `SM121_TMA_CERT2=0`, `ZERO_SKIP_ROWS=48`) | 30.66 | 19.10 | 9.58 | 3.11 | 29.81 | 77.30 | 106.08 | 146.10 |
| R4 | `R4-wave13-13bonly-0854` | `ZERO_SKIP_ROWS=16` only | 30.62 | 18.97 | 9.64 | 3.11 | 29.78 | 77.21 | **88.55** | **122.99** |
| R5 | `R5-wave13-13ad-rows48-0902` | 13A+13D on, `ZERO_SKIP_ROWS=48` | 30.57 | 19.59 | 9.55 | 3.09 | 29.79 | **73.00** | **102.16** | **140.88** |
| R6 | `R6-wave13-13aonly-0910` | 13A only, `ZERO_SKIP_ROWS=48` | 30.60 | 19.65 | 9.65 | 3.08 | 29.73 | 76.67 | 106.06 | 146.27 |
| R7 | `R7-wave13-13donly-0918` | 13D only, `ZERO_SKIP_ROWS=48` | 30.59 | 19.59 | 9.72 | 3.12 | 29.76 | **71.59** | **101.91** | **141.93** |

Key deltas versus all-off R3:

- R4 (13B on): c8 **−16.5%**, c16 **−15.8%**; all other cases within ±0.7%.
  This is reproducible from the canonical boots (R1/R2 c8 −19.5%..−20.6%,
  c16 −15.9%..−17.0%) and confirms `ZERO_SKIP_ROWS=16` as the dominant cause.
  In `zero_skip.py`, rows ≤ limit use the SIMT shared-row `w1` + zero-atomic
  `w2` path, while the M=17..48 Tensor-Core crossover is only active when
  `SM121_TMA_MOE_TC` is enabled; with TMA MoE held at `0`, rows 17..48 fall
  back to the slower dense path.
- R5 (13A+13D on): c4 **−5.6%**, c8 **−3.7%**, c16 **−3.6%**; context/c1 neutral.
- R6 (13A on): within −0.8%..+2.9% of R3 on all cases — neutral (cleaner
  prefill_8k/ctx_32k/c16, slightly lower c1).
- R7 (13D on): c4 **−7.4%**, c8 **−3.9%**, c16 **−2.9%**; c1/context neutral.
  R5 and R7 agree, isolating 13D as the secondary cause.

MTP acceptance across arms: R3 2.418/52.2%, R4 2.448/53.9%, R5 2.466/53.5%,
R6 2.398/51.3%, R7 2.511/54.2% (all n=11–13) — no acceptance collapse in any
arm; the differences are per-step latency at batch.

## Long-context needles

Run on the candidate image (R7 arm still serving, `SM121_TMA_MOE_TC=0`):

- 32k: prompt 32790 tokens, 5/5 phrases found, TTFT 26.2 s, prefill 1254 tok/s,
  decode 49.0 tok/s (`raw/needle_R7-wave13-13donly-0918_32768.log`).
- 128k: prompt 131225 tokens, 5/5 phrases found, TTFT 110.9 s, prefill 1183
  tok/s, decode 43.5 tok/s (`raw/needle_R7-wave13-13donly-0918_131072.log`).

Functional long-context behavior is intact; the rejection is performance-only.

## Production restoration

`raw/restore_012_after_qualification.log` records the finally-path restore
(`restore_start=2026-12-31T09:28:58Z`, `restore_end=2026-12-31T09:31:32Z`,
exit 0): candidate container stopped on all ranks, `spark-nemochonk:0.1.2`
started from `ref-012`, Ring 1 resumed (`drained=false`,
`gateway_drained=false`, healthy, `served_model=NemoChonkFlash`, `load=0`),
`/health` 200. Final rank check (`raw/final_health_check.txt`, `09:32:43Z`):
Spark6-lan/Spark4 container image `sha256:877bee454aa2…`, Spark5
`sha256:5985dc7c0759…` (the production 0.1.2 ID), all labels `version=0.1.2`,
`gdm3=masked`, clocks 2177/2177/2190 MHz, temperatures 40/39/39 °C. Ring 2
remained `deepseek-v4.1-flash-ultra`, healthy and untouched.

## Recommendation for the next Wave 13 iteration

1. Keep `ZERO_SKIP_ROWS=48` while `SM121_TMA_MOE_TC=0`; lowering it to 16 is
   only viable once the TMA-MoE crossover is safe and enabled.
2. Default 13D (`CERT2_LOCAL_ARGMAX`/`SM121_TMA_CERT2`) off for Ring 1, or
   reduce its c4/c8/c16 cost before re-qualifying; its 0-ULP probe is solid but
   end-to-end batched decode regresses.
3. 13A may be retained as a neutral change, but re-run at least two cold
   canonical boots on a new image before any keep decision; no promotion or
   freeze was attempted here.
