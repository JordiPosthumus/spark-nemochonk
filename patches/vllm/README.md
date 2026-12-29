# Ordered vLLM Patch Series (`patches/vllm/series`)

Every patch in this directory applies cleanly (`patch -p1 --fuzz=0 --no-backup-if-mismatch`) onto the pinned ARM64 CUDA 13.5 base image recorded in [`upstreams.lock.json`](../../upstreams.lock.json):

- **Base image:** `docker.io/vllm/vllm-openai:cu135-nightly-5443de9e975463966b139b7d0432f074b3f0cfc2`
- **Digest:** `sha256:1e677792c92d1d34b53a2c26da904c039db035924cb5e36e41a158128c0f2c46`

## Strict Losslessness Policy

Target-model precision is **100% lossless** across all 20 patches:

- **Zero lossy dense trunk re-quantization:** No MXFP8 trunk projection quantization (`0010`/`0106` from lossy 4-node forks are intentionally excluded) and no integer/6-bit decode shadow copies.
- **Native weights preserved:** All BF16 dense projections (`qkvz`, `ba`, `o_proj`, DSA projections, dense MLP, latent MoE projections, norms, embeddings, `lm_head`, and 30-layer Pixtral ViT) execute in exact native BF16 (packed in-place via bit-exact lossless `BF12+CSR`, verified bitwise on load when `VLLM_NEMOCHONK_BF12_VERIFY=1`, with 1-layer GPU scratch unpack + cuBLAS `F.linear` for `M > 128` prefills).
- **Exact MXFP4 routed experts:** Native MXFP4 routed experts execute with exact BF16 clamped-`relu2` activation (`bf2(c*c, 0.f)`) and exact zero-activation column skipping.
- **Speculative MTP-2 drafter:** Only the speculative MTP draft `lm_head` uses quantized draft-only logits; every drafted token is verified in parallel against the exact lossless target model (`block` rejection sampling).

## Patch Inventory

| # | Patch | Upstream / Provenance | Purpose |
|---|---|---|---|
| `0001` | `0001-vllm-pr75326-nemochonk.patch` | vLLM PR #75326 (`mistralai`) | Upstream NemoChonk (`MistralLarge5ForConditionalGeneration`) model architecture: 40 Gated Delta Product (GDP) linear-attention layers, 12 Sparse MQA + Lightning Indexer layers, 4 dense MLPs, 36 Latent MoE (`512` routed MXFP4 experts top-`10` + shared expert), 30-layer Pixtral ViT, and 1-layer MTP drafter. |
| `0002` | `0002-sm12x-sparse-mqa.patch` | Adapted from `getrefined/nemochonk-flash-4x-dgx-spark` | Enables the Triton Sparse MQA kernel on SM12x (`GB10` SM121 / `RTX PRO 6000` SM120) where Hopper WGMMA (`sm90a`) and datacenter Blackwell `tcgen05` (`sm100a`) are unavailable. |
| `0003` | `0003-no-nvlink-path-on-sm12x.patch` | Adapted from `getrefined/nemochonk-flash-4x-dgx-spark` | Guards FlashInfer's NVLink two-shot all-reduce fusion on SM12x PCIe/RoCE fabrics while preserving RoCE custom all-reduce eligibility. |
| `0004` | `0004-mistral-effort-aliases.patch` | Adapted from `getrefined/nemochonk-flash-4x-dgx-spark` | Maps OpenAI `reasoning_effort` values (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`) cleanly to Mistral Tekken v15 `[THINK]` system control tokens. |
| `0005` | `0005-vllm-pr63161-parser-drop-info-once.patch` | vLLM PR #63161 | Downgrades repetitive per-request parser drop log spam to once-only debug/info messages. |
| `0006` | `0006-vllm-pr75378-quantized-draft-head.patch` | vLLM PR #75378 | Enables `draft_lm_head_quantization` (`nvfp4`) on the speculative MTP draft head only; target verification remains exact BF16 (`BF12+CSR`). |
| `0007` | `0007-b12x-experts-clamped-relu2.patch` | Adapted from `getrefined/nemochonk-flash-4x-dgx-spark` + `local-inference-lab/b12x` | Wires `B12xExperts` for NemoChonk's non-gated MXFP4 routed experts with clamped `relu2` (`clamp(x, max=7.0)^2`) on SM121. |
| `0008` | `0008-ll-bf16-gemm-on-sm12x.patch` | Adapted from `getrefined/nemochonk-flash-4x-dgx-spark` | Enables FlashInfer low-latency BF16 GEMM dispatch on SM12x (`capability == 12`). |
| `0009` | `0009-humming-batch-invariant-env.patch` | Adapted from `getrefined/nemochonk-flash-4x-dgx-spark` | Exposes `VLLM_HUMMING_BATCH_INVARIANT` for deterministic batch-invariant MoE reductions. |
| `0010` | `0010-gdp-fused-decode-and-b12x-prefill.patch` | Adapted from `getrefined/nemochonk-flash-4x-dgx-spark` + `b12x`, rebased cleanly onto pure BF16 `0001` | Fuses the 5 decode launches per GDP layer (`conv1d` + `split_qkvz` + `g/beta` + 2-pass recurrent update + gated RMSNorm) and enables `b12x` `gdp_prefill` (`WY` chunk-64) with in-pass prefix-cache recurrent state checkpointing. |
| `0011` | `0011-sharded-latent-up-and-shared-expert-overlap.patch` | Adapted from `getrefined/nemochonk-flash-4x-dgx-spark`, generalized for `TP=3` (`1536 ÷ 3 = 512`) and `TP=4` (`1536 ÷ 4 = 384`) | Shards `latent_up_proj` across TP ranks (replacing the full `5632`-dim `latent_down` all-reduce with a `3.67x` smaller `1536`-dim latent all-reduce) and overlaps `shared_experts` + `gate` on a dedicated CUDA side stream beside `latent_down`. |
| `0012` | `0012-b12x-mxfp8-a16-scale-fix.patch` | `local-inference-lab/b12x` | Fixes UE8M0 scale stride indexing in `b12x` a16 kernels for non-square tile geometries. |
| `0013` | `0013-bf12-lm-head.patch` | Adapted from `getrefined/nemochonk-flash-4x-dgx-spark` + `b12x` + `spark_nemochonk.cert2_lmhead` | Bit-exact lossless `BF12+CSR` + `0-ULP` outward-rounded 128-col INT8 `CERT=2` screened target `lm_head` (`262272 × 5632` padded / `87424 × 5632` per rank on `TP=3`), freeing the duplicate `0.92 GiB/rank` BF16 `lm_head.weight` after MTP draft-head setup and replacing `4.2–50.4 MiB` full-vocab `all_gather`s with `<256 KiB` survivor packets over SparkNet one-shot RDMA. |
| `0014` | `0014-mtp-local-argmax-and-draft-bits.patch` | Adapted from `getrefined/nemochonk-flash-4x-dgx-spark` | Replaces full-vocabulary (`262,144 / TP` logits/rank) MTP draft `all_gather` on greedy decode with a 2-element `(max_logit, local_argmax)` gather across TP ranks, and supports 2-bit/4-bit draft-only `lm_head` modes (`VLLM_ML5_MTP_DRAFT_LMHEAD_BITS=2`). |
| `0015` | `0015-grammar-masks-without-rollback.patch` | Adapted from `getrefined/nemochonk-flash-4x-dgx-spark` | Workaround for `llguidance` (`guidance-ai/llguidance#389`) token-mask cache corruption across speculative rollback by probing draft acceptability on `grammar.fork()` clones before advancing parser state. |
| `0016` | `0016-skip-plain-chat-grammar.patch` | Adapted from `getrefined/nemochonk-flash-4x-dgx-spark` | Skips XGrammar bitmask allocation on plain chat requests without structured-output schemas or forced tool constraints (`VLLM_ML5_SKIP_PLAIN_CHAT_GRAMMAR=1`). |
| `0017` | `0017-sparse-mqa-triton-warmup.patch` | Adapted from `getrefined/nemochonk-flash-4x-dgx-spark` | Pre-warms Triton Sparse MQA decode/prefill specializations at engine startup (`VLLM_ML5_SPARSE_MQA_WARMUP=1`) to eliminate first-request JIT stalls. |
| `0018` | `0018-sparknet-and-b12x-oneshot-roce-collectives.patch` | Christopher Owen (`spark-ds41f` / `dgx-spark-networking` `v0.9.4+` + 5 patches) + `b12x.comm.roce` fallback | Integrates `sparknet v0.9.4+` one-shot RDMA RoCE collectives (`all_reduce`, `all_gather`, `reduce_scatter`, fail-stop `failure()`, and `VLLM_SHARE_PYNCCL_COMMS=1` shared PyNCCL communicators) into vLLM's CUDA communicator & CUDA-graph capture lifecycle. |
| `0019` | `0019-nemochonk-uneven-tp-bf12-trunk-and-fadvise.patch` | `spark-nemochonk` (`packages/spark_nemochonk`) | Hooks `spark_nemochonk.tp_padding` (uneven-TP head/MoE/MLP/MTP + lossless 30-layer Pixtral ViT `16->18` head weight-sharding, water-filling shard permutations, and padded `_shard_eagle_inputs`), `spark_nemochonk.bf12_lossless` (in-place bit-exact lossless `BF12+CSR` trunk packing + parallel offline compilation), `spark_nemochonk.zero_skip` (`TP=1..8` `zero_skip.cu`), and `spark_nemochonk.direct_io` (multi-threaded `O_DIRECT`/`pread` loader + `trim_host_heap()`). |
| `0020` | `0020-adaptive-mtp3-uniform-decode-dispatch.patch` | `spark-nemochonk` | Recognizes all dynamic speculative-decoding uniform decode query lengths (`MTP=3` `query_len=4` for `1..4` streams and `MTP=2` `query_len=3` for `5+` streams) in `GPUModelRunner.execute_model` CUDA-graph dispatch. |
