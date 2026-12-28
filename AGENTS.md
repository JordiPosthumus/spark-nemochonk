# Agent Guide (`spark-nemochonk`)

Read `README.md`, `NOTICE`, `docs/fundamentals.md`, `docs/memory-profiles.md`,
`docs/methodology.md`, and `config/cluster.json` before modifying runtime or build
state.

## Core Invariants

1. **Lossless native-weight target contract:** Never enable lossy dense trunk
   re-quantization (`MXFP8` trunk, `6-bit` or `GPTQ` integer decode copies) in
   `config/cluster.json` or `packages/spark_nemochonk`. Every optimization in the
   promoted recipe must preserve exact target-model weights (bit-exact BF12+CSR
   verified on load, exact zero-activation `relu2` column skipping in FP32, exact
   TP3 uneven-shard zero-padding + UE8M0 `0x7F` unit-scale padding, and exact
   deterministic water-filling shard permutations).
2. **Explicit cluster authorization:** Never start, stop, drain, or restart a
   serving DGX Spark ring without explicit operator approval. Always keep at least
   one production ring healthy and verify `systemctl is-enabled gdm3` is `masked`
   on every participating Spark before benchmarking.
3. **Single multi-shape recipe:** `config/cluster.json` defines shared settings
   once and resolves per-shape fabric, NCCL/sparknet settings, and KV sizing for
   `tp3-triangle`, `tp3-triangle-4k`, `tp3-switched`, `tp4-ring`, and
   `tp4..8-switched`. Site node maps (`config/nodes*.json`, `config/site.json`)
   are git-ignored and site-local.
4. **Upstream credit & clean provenance:** Credit [`christopherowen/spark-ds41f`](https://github.com/christopherowen/spark-ds41f),
   [`christopherowen/dgx-spark-networking`](https://github.com/christopherowen/dgx-spark-networking),
   [`getrefined/nemochonk-flash-4x-dgx-spark`](https://github.com/getrefined/nemochonk-flash-4x-dgx-spark),
   and all upstream contributors accurately in `NOTICE` and `README.md`. Never
   commit secrets, tokens, private keys, or site-specific credentials.
