# 038 — E3 minimal-subset combo screen (complete)

**Status: completed screen, not a qualification. No promotion/freeze.
Production restored to `0.1.2` and Ring 1 resumed healthy at 15:58:03Z.**

Window: `2026-12-31T15:34:01Z`–`15:58:03Z` on Ring 1 (`ds41f-ring`), owner
handoff authorization active. Same immutable `sampled` suite
(`sha256=07a090439e1fa877c2ceea0196a62db1a261c1bc1d0e3937fc95ecfb404d0187`),
repaired R3 baseline (`ZERO_SKIP_ROWS=48`, Wave-13 13A/13B/13D off,
`SM121_TMA_MOE_TC=0`, production sizing 16 seqs / 9.26 GiB KV), fresh cold boots.
Every arm was drained 2/2 with zero external `:8000` clients; pre-boot thermals
<55 °C; all ranks verified on the expected image digest/label.

## Results (sampled suite; higher is better)

| Arm | Flags off (vs repaired R3) | c1 | c4 | c8 | c16 |
|---|---|---:|---:|---:|---:|
| A0 | running `0.1.2` | **31.59** | **80.27** | 109.63 | 146.54 |
| SR | S + R | 31.40 | 75.67 | 110.01 | 153.17 |
| SRG | S + R + G | 31.38 | 78.16 | 112.57 | **158.81** |
| SRGF | S + R + G + F | 31.40 | 77.70 | **114.93** | 158.47 |
| E3E2 | E3 + AoT BF12 off | 31.39 | 79.00 | 112.56 | 157.94 |

`S = SM121_SPARSE_MQA=0`, `R = SM121_MOE_ROUTER=0`, `G = SM121_GDP=0`,
`F = CERT2_FUSED_PIPELINE=0`, `E2 = BF12_AOT_GEMV=0 + BF12_TC_GEMM=0`.

Deltas vs same-window A0 `0.1.2`:

| Arm | c1 | c4 | c8 | c16 |
|---|---:|---:|---:|---:|
| SR | −0.60% | −5.73% | +0.35% | +4.53% |
| SRG | −0.66% | −2.63% | +2.68% | **+8.37%** |
| SRGF | −0.60% | −3.20% | **+4.83%** | +8.14% |
| E3E2 | −0.63% | −1.58% | +2.67% | +7.78% |

TTFT medians (ms):

| Arm | c1 | c4 | c8 | c16 |
|---|---:|---:|---:|---:|
| A0 | 869 | 3539 | 5429 | 8502 |
| SR | 708 | 3585 | 5338 | 8872 |
| SRG | 697 | 3382 | 5302 | 8766 |
| SRGF | 711 | 3456 | 5303 | 8737 |
| E3E2 | 697 | 3438 | 5325 | 8822 |

## Findings

1. **A0 c1 was normal this window (31.59, matching 034's 31.54),** confirming
   that the 035 A0 c1 value of 34.25 was an outlier. Every 038 arm lands at
   c1 ≈31.4, i.e. within ~0.6% of A0.
2. **`SM121_GDP=0` (G) is the main source of the c4/c8/c16 improvement inside
   the bundle.** SR → SRG: c4 +3.3%, c8 +2.3%, c16 +3.7% at flat c1.
   SRG beats `0.1.2` on c8 (+2.7%) and c16 (+8.4%) with c4 −2.6%, c1 −0.7%.
3. **`CERT2_FUSED_PIPELINE=0` (F) helps c8 when added to SRG** (112.57 →
   114.93, +2.1%) with c4/c16 roughly flat. SRGF gives the best c8 of any
   measured recipe (114.93, +4.8% vs A0) and c16 +8.1%.
4. **AoT BF12 off (E2) adds nothing on top of E3:** E3E2 ≈ E3B from 035
   (c8 112.56 vs 111.42, c16 157.94 vs 159.14, c4 79.00 vs 78.74). The E3E2
   arm has the best c4 among the combos (−1.6% vs A0).
5. **R is still present in every 038 arm; the 035 S-alone c1 signal (33.80)
   remains unresolved.** S alone must be repeated without R, and S+G tested,
   before choosing between the c1-oriented S/SG candidate and the
   c8/c16-oriented SRG/SRGF/E3E2 family. 039 is staged for exactly that.

## Restoration

`0.1.2` restored from `ref-012`; all three ranks verified exact image digests
and `version=0.1.2`; `/health` 200; gateway resumed
`drained=false/gateway_drained=false/is_healthy=true` at 15:58:03Z.
Ring 2 remained live and untouched throughout.

Raw evidence: `raw/manifests/`, receipts, drain actions/proofs, bench logs,
startup logs, restore log.
