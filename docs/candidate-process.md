# Candidate Process (`spark-nemochonk`)

`spark-nemochonk` follows an evidence-driven **Candidate Process** modeled directly on **Christopher Owen's** [`christopherowen/spark-ds41f`](https://github.com/christopherowen/spark-ds41f) candidate workflow (`docs/release-benchmark.md`, `experiments/`, and `manifests/frozen/`).

The goal is simple: iterate rapidly on SM121 CUDA kernels, `sparknet` RoCE overlap, and unified-memory layout **without ever compromising target-model losslessness (`0-ULP`), contaminating measurements, discarding negative results, or starving interactive traffic on the cluster**.

---

## Lifecycle Overview

| Stage | Where It Runs | Ring Downtime | Exit Criterion |
|---|---|---:|---|
| **1. Offline `0-ULP` & Recipe Proof** | Workstation (macOS / Linux) | **`0 min`** | `pytest tests/`, `bin/spark doctor`, and `git diff --check` pass (`0-ULP` bitwise proof against reference math, including batch invariance `M=1` vs `M>1`). |
| **2. Pinned Build & Pre-Stage** | Idle builder Spark (`>= 64 GiB` `MemAvailable`) | **`0 min`** *(or `< 3.5 min` inside a drained window)* | `bin/spark build check` + `bin/spark build image --apply` passes all ABI checks (`sparknet`, `zero_skip`, `cert2_lmhead`, `l2_prefetch`, `direct_pread`), and identical OCI layers are loaded on all participating ranks. |
| **3. Gate & 2-Boot / `A-B-A` Screen** | Drained target ring (`tp3-triangle`) | **`~20–30 min`** | Cold-start (`< 53 °C`), `P0 >= 1,400 MHz` unlatched GB10 clocks, `tools/gate/toolcalls.py` + `tools/needle.py` pass, and two clean cold boots (`boot1`, `boot2`) are compared against the immutable reference (or interleaved `cand-boot1 -> ref -> cand-boot2` `A-B-A`). |
| **4. Experiment Receipt Ledger** | `experiments/YYYY-MM-DD-<short-name>/` | **`0 min`** | `README.md` + `receipts/*.json` committed with exact SHAs, `suite_sha256`, startup load/UMA floors, MTP draft acceptance, and **every run including unfavorable cells** + root-cause attribution. |
| **5. Freeze (`candidate-<N>`) or Rework** | `manifests/frozen/candidate-<N>.json` | **`0 min`** *(+ optional 60-min agentic eval)* | Passing merged bases freeze into immutable `manifests/frozen/candidate-<N>.json`. Any regressed cell triggers targeted rework before promotion to a formal release (`manifests/baselines/`). |

---

## Core Rules of the Candidate Process

### 1. One Causal Variable (or Explicit Interaction Bundle with Attribution)
- Prefer testing one causal lever at a time on a clean branch from the current frozen candidate or release.
- When multiple orthogonal kernels ship together in a candidate build, declare every component and its target metric (`c=1` decode, `c=4..16` aggregate throughput, `32k/128k` TTFT, boot time, or `MemAvailable` floor) in `experiments/YYYY-MM-DD-<short-name>/README.md` **before** measuring, and isolate any unexpected regression via per-lever runtime env toggles (`VLLM_NEMOCHONK_*`).

### 2. Keep Every Run — Especially Unfavorable Ones
- Never delete, overwrite, or omit an unfavorable run. Negative results prevent future rounds from re-testing dead ends and expose subtle hardware bottlenecks.
- *Worked example:* [`experiments/2026-12-29-011-cert2-vit-odirect-aba`](../experiments/2026-12-29-011-cert2-vit-odirect-aba/README.md) proved a **`5.52x` faster cold weight load** (`396.2s -> 71.7s`), **`+2.37 GiB/rank` free UMA**, and **`+6.19%` `sampled_c1` decode** (`0.50%` boot spread), while *also* catching an **`-18%..-20%` `sampled_c4..c16` regression** caused by `VLLM_NEMOCHONK_CERT2_MAX_M=64` running `4..12` INT8 strips + `.item()` host sync instead of 1 `b12x` Tensor-Core `bf12_csr_gemv` pass. Keeping and diagnosing that receipt directly produced `0.1.2`'s `128-bit int4` `4x __dp4a` `CERT=2` v2 kernel + `CERT2_MAX_M=4` Tensor-Core handoff.

### 3. Immutable Suites & Two-Boot Candidate Confidence Intervals
- Suite files under [`config/suites/`](../config/suites/) are immutable: changing a prompt, seed, token count, or concurrency creates a **new** suite file (`suite_sha256` must match across all compared manifests).
- Recorded release benchmark manifests under [`manifests/benchmarks/`](../manifests/benchmarks/) are immutable ("a released build's numbers never change").
- Every candidate is measured across **two separate cold container boots (`boot1`, `boot2`)** after cooling all ranks `< 53–55 °C` and confirming unlatched `P0` clocks (`~2,170–2,190 MHz`). A cell verdict is:
  - **`better`** if `delta_pct > max(boot_spread_pct, 1.0%)` (or `ttft_delta_pct < -max(boot_spread_pct, 1.0%)`),
  - **`worse`** if `delta_pct < -max(boot_spread_pct, 1.0%)`,
  - **`no-proven-change`** if `|delta_pct| <= max(boot_spread_pct, 1.0%)`.

### 4. Frozen Candidates (`manifests/frozen/candidate-<N>.json`) vs Formal Releases
- **Frozen Candidate (`candidate-<N>`):** Once a candidate passes `tools/gate` + `tools/needle.py` and shows no unexplained regressions across its 2-boot / `A-B-A` screen, its exact git commit, upstream lock trees, OCI image digests, startup memory floors, and signed over/under table vs the current release are recorded in an immutable [`manifests/frozen/candidate-<N>.json`](../manifests/frozen/README.md). It becomes the base for the next candidate round.
- **Formal Release (`0.x.y`):** Only when the repository owner promotes a frozen candidate (including full release qualification and long-horizon agentic evaluation) do we add a new immutable `manifests/baselines/` + `manifests/benchmarks/` release anchor and update headline speed claims in `README.md`.
