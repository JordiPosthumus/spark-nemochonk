# 035 — E3 isolation screen: `SM121_SPARSE_MQA=0` is the dominant lever

**Status: completed isolation screen, not a qualification. No candidate
promoted or frozen. Production restored to `0.1.2` and Ring 1 resumed healthy.**

Window: `2026-12-31T14:48:15Z`–`2026-12-31T15:28:25Z` on Ring 1
(`ds41f-ring`), opened under the owner's explicit reclaim authorization after
their game finished and the ring was idle. Ring 2 (`ds41f-ring2`) stayed live
and untouched. Suite: immutable `config/suites/sampled.json`
(`sha256=07a090439e1fa877c2ceea0196a62db1a261c1bc1d0e3937fc95ecfb404d0187`,
c1/c4/c8/c16 at temperature 1.0), chosen to keep the window short (~40 min).
A0 was the already-running production `spark-nemochonk:0.1.2`; R3 and every
arm were fresh cold boots of `spark-nemochonk:0.3.2` at production sizing
(`max_num_seqs=16`, 9.26 GiB KV), `ZERO_SKIP_ROWS=48`, Wave-13 13A/13B/13D off,
`SM121_TMA_MOE_TC=0`. Every arm config differs from R3 by exactly one flag
(`raw/config_audit.txt`). TMA-MoE stayed off; the 2 GiB guard was not relaxed.

Drain proofs were 2/2 with `external_tcp_8000=0` before every boot; pre-boot
thermals were <55 °C, clocks 2177/2184/2190 MHz, and every boot verified all
three ranks on the expected image digest/label. Full ring restore was verified
on all three ranks at 15:28:25Z (`drained=false`, `is_healthy=true`, `load=0`).

## Results (sampled suite; higher is better)

| Arm | One-flag change vs R3 | c1 | c4 | c8 | c16 |
|---|---|---:|---:|---:|---:|
| A0 | running `0.1.2` | 34.25 | **79.52** | **112.78** | 147.39 |
| R3 | none (repaired 0.3.2) | 29.69 | 74.39 | 105.78 | 145.46 |
| F | `CERT2_FUSED_PIPELINE=0` | 29.70 | 75.31 | 107.02 | 144.03 |
| X | `CERT2_SPARSE_RESET=0` | 29.76 | 73.73 | 106.12 | 145.73 |
| **S** | **`SM121_SPARSE_MQA=0`** | **33.80** | 77.40 | 111.28 | 152.47 |
| R | `SM121_MOE_ROUTER=0` | 31.32 | 74.56 | 104.28 | 145.14 |
| G | `SM121_GDP=0` | 30.80 | 75.37 | 107.79 | 148.66 |
| **E3B** | all five off (confirmation boot) | 31.27 | 78.74 | 111.42 | **159.14** |

Deltas vs R3 (tok/s aggregate):

| Arm | c1 | c4 | c8 | c16 |
|---|---:|---:|---:|---:|
| F | +0.03% | +1.24% | +1.17% | −0.98% |
| X | +0.24% | −0.89% | +0.32% | +0.19% |
| **S** | **+13.84%** | **+4.05%** | **+5.20%** | **+4.82%** |
| R | +5.49% | +0.23% | −1.42% | −0.22% |
| G | +3.74% | +1.32% | +1.90% | +2.20% |
| **E3B** | +5.32% | **+5.85%** | **+5.33%** | **+9.40%** |

Deltas vs same-window A0 (`0.1.2`):

| Arm | c1 | c4 | c8 | c16 |
|---|---:|---:|---:|---:|
| R3 | −13.31% | −6.45% | −6.21% | −1.31% |
| **S** | **−1.31%** | −2.67% | −1.33% | **+3.45%** |
| **E3B** | −8.70% | **−0.98%** | **−1.21%** | **+7.97%** |

TTFT medians (ms):

| Arm | c1 | c4 | c8 | c16 |
|---|---:|---:|---:|---:|
| A0 | 862 | 3521 | 5516 | 8448 |
| R3 | 711 | 3445 | 5538 | 8880 |
| F | 723 | 3559 | 5542 | 8989 |
| X | 711 | 3541 | 5513 | 9062 |
| S | 705 | 3343 | 5352 | 8877 |
| R | 714 | 3504 | 5509 | 9012 |
| G | 724 | 3600 | 5587 | 9114 |
| E3B | 701 | 3438 | 5412 | 8834 |

## What the isolation says

1. **`SM121_SPARSE_MQA=0` is the main driver.** Alone it recovers c1 from
   29.69 to 33.80 (+13.84%), c4 +4.05%, c8 +5.20%, c16 +4.82%, and lands
   within 1.3% of A0 at c1/c8 with c16 +3.45% above A0. The custom sparse-MQA
   path (`sm121_dsa.py`, AoT sparse MQA) is therefore the principal drag of
   repaired 0.3.2 at c1–c16 on this suite.
2. **`SM121_GDP=0` is a smaller independent lever** (+1.3–2.2% c4/c8/c16,
   +3.7% c1) and **`SM121_MOE_ROUTER=0` mainly helps c1** (+5.49%, c4/c8/c16
   neutral). `CERT2_FUSED_PIPELINE=0` gives only ~+1.2% c4/c8 and slightly
   hurts c16; `CERT2_SPARSE_RESET=0` is neutral. Those two are not the c16
   driver.
3. **The five-flag bundle E3B is strongest at c4/c8/c16** (78.74 / 111.42 /
   159.14, c16 +9.40% vs R3, +7.97% vs A0) but its sampled c1 (31.27) is
   below S alone (33.80). The combination of all five, or run-to-run c1
   variance, costs c1 relative to S. A minimal subset is therefore worth
   testing before choosing the candidate: **SR** (`SPARSE_MQA=0` +
   `MOE_ROUTER=0`) and **SRG** (`+GDP=0`), plus `SRGF` (E3 minus sparse reset)
   to check whether F helps or hurts within the bundle and **E3E2** (E3 + AoT
   BF12 off) for an additional c8/c16 lever.
4. **A0 c1 was unusually high in this window.** A0 logged 34.25 c1 vs 31.54
   in the 034 window, while R3 c1 was stable (29.69 vs 29.77). That inflates
   the apparent A0−S c1 gap here; the same-window A-B-A qualification in 037
   is required to decide whether S/SR/SRG beats `0.1.2` at c1.
5. **034 vs 035 consistency.** 034's E3 on canonical `tp3-triangle`
   (sampled cases only) was c1 31.10 / c4 77.11 / c8 114.52 / c16 155.85;
   E3B here is 31.27 / 78.74 / 111.42 / 159.14. c1/c4/c16 are consistent
   within a few percent; c8 is ~2.7% lower and warrants the qualification
   boots. E3 was not a one-off.

## Safety and restoration

- No weights, sampling math, or target verification were changed; all five
  switches select reference/fallback paths.
- Ring 1 was drained for every arm, proven twice per boot with zero external
  `:8000` TCP clients; Ring 2 was never touched.
- `0.1.2` was restored from `ref-012`; all three ranks verified exact image
  digests and `version=0.1.2`, `/health` 200, gateway resumed
  `drained=false/gateway_drained=false/is_healthy=true` at 15:28:25Z.
- No promotion/freeze; `0.1.2` remains the serving recipe.

## Next

- 038 combo screen: `SR`, `SRG`, `SRGF`, `E3E2` on the same sampled suite
  (configs generated and doctor-validated, staged).
- 037 canonical A-B-A qualification of the winner: `tp3-triangle` with
  `--run-gates`, 0-ULP probe, 32k/128k needles, `c1to5-longctx`, two candidate
  boots interleaved with `0.1.2` reference, restore/verify in finally.

Raw evidence: receipts, drain proofs, startup/head logs, bench logs, manifests,
and restore log under `raw/`.
