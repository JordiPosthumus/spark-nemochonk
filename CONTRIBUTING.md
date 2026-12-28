# Contributing

`spark-nemochonk` follows the measurement and change discipline established by
Christopher Owen in [`christopherowen/spark-ds41f`](https://github.com/christopherowen/spark-ds41f):

1. **Native weights, lossless target arithmetic.** Mistral's published checkpoint
   (`mistralai/NemoChonk-Flash-422B-A24B-Preview`) loads directly with zero lossy
   re-quantization of target-model parameters. Target dense weights stay exact
   BF16 (or bit-exact lossless BF12+CSR verified bitwise on load), routed experts
   stay native MXFP4 (with exact zero-product column skipping on clamped `relu2`),
   and DSA KV/indexer caches use Mistral's native `params.json` formats
   (`fp8_kv_cache: true`, `fp8_indexer: true`). Only the MTP speculative *proposer*
   head may use lower-bit weights because every drafted token is verified by the
   exact target model.
2. **One variable per experiment.** Record the base commit, exact rendered launch
   command, suite identity, both favourable and unfavourable runs, and memory
   headroom across interleaved A-B-A boots.
3. **Never measure on a serving ring.** Drain the test cluster at the gateway and
   verify zero external connections before benchmarking.
4. **Upstream improvements.** Model-agnostic fabric, loader, or tooling improvements
   that benefit [`christopherowen/spark-ds41f`](https://github.com/christopherowen/spark-ds41f)
   or [`christopherowen/dgx-spark-networking`](https://github.com/christopherowen/dgx-spark-networking)
   should be contributed upstream as clean single-purpose PRs.
5. **Preserve attribution and licenses.** Every patch in `patches/*/` must state its
   upstream base, rationale, quality impact, and tests. Keep `NOTICE` up to date.
