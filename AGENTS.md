# Agent Guide (`spark-nemochonk`)

Read `README.md`, `NOTICE`, `docs/fundamentals.md`, `docs/memory-profiles.md`,
`docs/methodology.md`, `docs/candidate-process.md`, and `config/cluster.json`
before modifying runtime or build state.

## Core Invariants

1. **Lossless native-weight target contract (`0-ULP`):** Never enable lossy dense
   trunk re-quantization (`MXFP8` trunk, `6-bit` or `GPTQ` integer decode copies)
   in `config/cluster.json` or `packages/spark_nemochonk`. Every optimization in
   the promoted recipe must preserve exact target-model weights (bit-exact
   `BF12+CSR` verified on load, `0-ULP` outward-rounded `CERT=2` INT8 vocabulary
   survivor screening, exact zero-activation clamped-`relu2` column skipping in
   FP32 with `VLLM_HUMMING_BATCH_INVARIANT=1`, exact `TP=3` uneven-shard
   zero-padding + UE8M0 `0x7F` unit-scale padding, and exact deterministic
   water-filling shard permutations) while keeping multimodal vision enabled
   (`--limit-mm-per-prompt "{}"`).
2. **Explicit cluster authorization & StarGate window discipline:** Never start,
   stop, drain, or restart a serving DGX Spark ring without operator approval.
   Always keep other production rings untouched, drain the target ring cleanly
   before stopping or benchmarking (`0` running/waiting requests and `0` external
   TCP clients on `:8000`, proven twice), verify `gdm3` is `masked`,
   `STA_UNSYNC=1` is active, and all active decode GPU clocks run `>= 1,400 MHz`
   (`P0 ~2,170–2,190 MHz`), and always restore & readmit the ring in `finally:`.
3. **Single multi-shape recipe & sources of truth:**
   - `config/cluster.json` defines shared settings once and resolves per-shape
     fabric, NCCL/sparknet settings, and KV sizing for `tp3-triangle`,
     `tp3-triangle-4k`, `tp3-switched`, `tp4-ring`, and `tp4..8-switched`. Site
     node maps (`config/nodes*.json`, `config/site.json`) are git-ignored.
   - `upstreams.lock.json` and `patches/*/series` own external revisions and
     ordered local patch stacks. Never edit exported `.work/` trees directly.
   - `config/suites/` is immutable per suite name: a changed suite is a new suite.
   - `manifests/baselines/`, `manifests/benchmarks/`, and
     `manifests/frozen/candidate-<N>.json` are immutable evidence once recorded.
4. **Candidate Process (`docs/candidate-process.md`):**
   - Model every optimization round on Christopher Owen's `spark-ds41f` Candidate
     Process:
     1. Prove `0-ULP` mathematical equivalence and offline unit tests (`pytest tests/`,
        `bin/spark doctor`, `git diff --check`) locally before touching a Spark ring.
     2. Record every experiment under `experiments/YYYY-MM-DD-<short-name>/` with
        base commit, intended causal variable(s), exact commands, `suite_sha256`,
        memory/thermal/clock telemetry, MTP draft acceptance, and **all runs
        including unfavorable ones** (never discard a losing run).
     3. Measure candidates on **at least two clean cold boots (`boot1`, `boot2`)**
        against an immutable reference manifest (or an interleaved 3-boot
        `cand-boot1 -> ref -> cand-boot2` `A-B-A` in one session), cooling `< 55 °C`
        before each arm.
     4. Freeze verified merged pre-release milestones in immutable
        `manifests/frozen/candidate-<N>.json`; update headline `README.md` release
        numbers and `manifests/baselines/` only on formal owner-approved releases.
5. **Extensive upstream credit & courtesy toward `christopherowen/spark-ds41f`:**
   - Keep prominent, upfront, technically specific attribution to
     [`christopherowen/spark-ds41f`](https://github.com/christopherowen/spark-ds41f),
     [`christopherowen/dgx-spark-networking`](https://github.com/christopherowen/dgx-spark-networking),
     [`christopherowen/Sonar`](https://github.com/christopherowen/Sonar),
     [`christopherowen/dgx-spark-memory-saver`](https://github.com/christopherowen/dgx-spark-memory-saver),
     [`getrefined/nemochonk-flash-4x-dgx-spark`](https://github.com/getrefined/nemochonk-flash-4x-dgx-spark),
     [`local-inference-lab/b12x`](https://github.com/local-inference-lab/b12x), and
     all upstream contributors in `README.md` and `NOTICE`.
   - Respect Christopher Owen's three upstream courtesy requests:
     1. Never publish benchmark numbers measured on *unreleased*
        `christopherowen/spark-ds41f` work.
     2. Whenever a change or bugfix discovered here applies upstream (`spark-ds41f`,
        `dgx-spark-networking`, or `vllm`), notify the user and offer to prepare a
        clean single-change PR or issue (never open one without user approval).
     3. Never commit secrets, tokens, private keys, or site-specific credentials.
