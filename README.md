# `spark-nemochonk` — Lossless Mistral 5 Flash on 3x/4x DGX Spark (`TP=3` Switchless Triangle & `TP=4` Ring)

**100% lossless, native-weight deployment of Mistral 5 Flash (`mistralai/NemoChonk-Flash-422B-A24B-Preview`) on three NVIDIA DGX Sparks cabled in a switchless ConnectX-7 triangle (`tp3-triangle`, default) or four Sparks in a switchless ring (`tp4-ring`).**

> ### Architectural Attribution & Credit — Built on Christopher Owen's DGX Spark Stack
>
> `spark-nemochonk` is directly inspired by and built upon **Christopher Owen's** pioneering DGX Spark systems architecture across **[`christopherowen/spark-ds41f`](https://github.com/christopherowen/spark-ds41f)**, **[`christopherowen/dgx-spark-networking`](https://github.com/christopherowen/dgx-spark-networking)** (`sparknet`), **[`christopherowen/Sonar`](https://github.com/christopherowen/Sonar)**, and **[`christopherowen/dgx-spark-memory-saver`](https://github.com/christopherowen/dgx-spark-memory-saver)**. Almost every foundational mechanism that makes a 422B native-weight model fit and run fast on a 3-node switchless GB10 triangle originates in Christopher Owen's work and is adapted here to Mistral 5 Flash's hybrid GDP + Sparse-MQA + Latent-MoE + Pixtral architecture:
>
> - **Single-Recipe Multi-Shape Deployment & Candidate Process (`spark-ds41f`, `Sonar`):** Unified `config/cluster.json` shape resolution (`tp3-triangle`, `tp3-triangle-4k`, `tp3-switched`, `tp4-ring`, `tp4..8-switched`), `bin/spark` CLI contract, pinned `upstreams.lock.json` + ordered `patches/*/series`, OCI source-tree provenance labels, immutable `config/suites/` & `manifests/benchmarks/` + `manifests/frozen/candidate-<N>.json` qualification workflow, thermal (`< 55 °C`) & twice-proven drain pre-flight gates, and `experiments/YYYY-MM-DD-*/` records keeping every run (unfavorable results included).
> - **Switchless 3-Node Triangle & 4-Node Ring RDMA Fabric (`dgx-spark-networking` / `sparknet v0.9.4+`):** One-shot RoCEv2 RDMA `all_reduce`, `all_gather`, and `reduce_scatter` collectives (`oneshot-direct` 1-hop dual-CX7 triangle, `oneshot-ring4`, `oneshot-switched`), L2-cached `mmap + LockedHostMemory mlock + cudaHostRegister` UMA exchange slab (`patches/sparknet/0001..0013`), event-driven futex C proxy with `RoceBusyLeaseController` idle/spin coordination, direct RDMA staging (`SparknetDirectHandle`) fused with SM121 PDL coherent `ld.global` `WideResidual + Dual RMSNorm`, and bidirectional switchless-ring NCCL patches.
> - **Hardware-Aligned Uneven-`TP=3` Padding, Pre-Trimmed & Load-Time `trim_padded_moe`, & Deterministic Water-Filling Placement (`spark-ds41f`):** Bit-exact zero-padded head/channel alignment across non-divisible `TP=3..8` dimensions paired with deterministic per-layer water-filling shard rotation (`placement.py`), construction-time pre-trimmed MoE allocation (`pretrim_moe.py`, `2048` vs `2560` on rotated `TP=3` light ranks saving `4.88–5.32 GiB/rank` with `0` pad-fill writes -> `12.00 GiB` KV pool & `24` concurrent streams, plus full `1M` context on `4 KiB` kernels), and idempotent load-time `trim_padded_moe` — extended here across all `92` Mistral 5 Flash trunk sublayers, `1L` MTP, and weight-sharded `30L` Pixtral ViT (`--mm-encoder-tp-mode weights`).
> - **Bit-Exact `BF12+CSR` + AoT Fast Unpack + Fused `Clamped-ReLU^2` `BF12ColSkipWeight`, `0-ULP` Outward-Rounded `CERT=2` Vocabulary Screening (`M = 1..64` + Coupled Gumbel-Max), & Earned MTP Draft Depth (`spark-ds41f`):** Lossless 12-bit dense + exact CSR outlier weight packing across `228` BF16 trunk projections (including AoT SM121 `libbf12_unpack_gemm.so` zero-alloc prefill unpack and fused `Clamped-ReLU^2` per-column zero-skipping `BF12ColSkipWeight` across all `41` `w2` projections) and `ParallelLMHead`, `0-ULP` IEEE-754 outward-rounded 128-column group INT8 `CERT=2` survivor screening across `M = 1..64` (`128-bit int4` SIMT for `M <= 4` and SM121 `m16n8k32` `s8` Tensor-Core MMA for `5 <= M <= 64`, plus Philox4x32-10 Coupled Gumbel-Max and GPU `cert2_packet_argmax`, reclaiming the duplicate `0.92 GiB/rank` untied BF16 `lm_head`), `256`-row chunked `prompt_logprobs`, and scheduler-picked earned MTP draft depth (`DraftDepth`: `short = 2 -> most = 3` after `2` consecutive full-block acceptances + EOS early draft stop).
> - **AoT SM121 `KPool` Multi-Row + `BlockMax-32` Lightning Indexer, `0-ULP` Fixed-`(64, 2)` Segment-Tree Sparse MQA, & 40-Layer AoT SM121 GDP (`spark-ds41f`, `getrefined`, `b12x`, vLLM / Mistral AI):** Request-aligned multi-row `KPool` decode/prefill scoring (`row_group = 3 / 4` sharing one paged key-block read across MTP verify query rows, `2026-11-21-decode-indexer-multirow-kpool`), pigeonhole-exact two-stage `BlockMax-32` top-`2048` pruning via SM121 `redux.sync.max.u32` (`2026-11-21-indexer-blockmax-pruning` @ `408d19a23`), fixed `(BLOCK_I = 64, SEG_CHUNKS = 2)` 128-key segment-tree Sparse MQA (`tilelang/sparse_mla.py` @ `408d19a23`, `one-attention-kernel` @ `5a37dc20f` / `9cc6b88bb`) folded deterministically across split-`I` `decode` (`M < 8`) and 1-CTA `extend` (`M >= 8`) for strict `0-ULP` batch invariance (`TP=3` 11 Q heads, `TP=4` 8 Q heads), and AoT SM121 40-layer GDP single-read `w_decay_beta` + causal `conv1d` prep and `16`-warp recurrent Householder update + fused in-register `RMSNormGated` (`libsm121_gdp.so`).
> - **UMA Memory Reclamation, `O_DIRECT + io_uring` TP-Shard-Only Bounce Loader, SM121 4-CTA Bulk L2 Prefetch, & GB10 Clock-Latch Guards (`spark-ds41f`, `dgx-spark-memory-saver`):** Registered `16 x 1 MiB` `mlock`-before-`cudaHostRegister` `io_uring` / `O_DIRECT` TP-shard-only safetensors streaming (`DirectShardSession`, reading only `1/TP` from NVMe with `0` Linux page-cache footprint), pinned-KV `profile_run` bypass & `nr_hugepages = 0` guard, `libc10` `mi_collect` + `glibc` `malloc_trim(0)` host heap reclamation, 64 KiB page-table leaf packing + `memguard`, SM121 4-CTA strided `cp.async.bulk.prefetch.L2` (`L2::evict_last`, `200 ns` `%globaltimer` pacing + `cuCtxResetPersistingL2Cache()`), and GB10 Embedded Controller RTC write immunization (`scripts/configure-time-sync`, `STA_UNSYNC=1`, `1,400 MHz` clock-latch refusal).
>
> **Mistral 5 Flash & SM121 Kernel Lineage:** We equally credit **[Alaistair Jerrom-Smith / The Refinery (`getrefined/nemochonk-flash-4x-dgx-spark`)](https://github.com/getrefined/nemochonk-flash-4x-dgx-spark)** (SM121 compatibility & lossless 4-Spark patches: sharded `1536`-dim latent MoE up-projection, shared-expert stream overlap, `b12x` GDP `WY` chunk-64 prefill + in-pass prefix checkpointing, MTP local argmax + quantized draft head, clamped-`relu2` zero-skipping generalized here to `TP=3` `N=2560` with dynamic `n_valid` skip, and the `tools/gate` accuracy suite), **[Luke Alonso & `local-inference-lab/b12x`](https://github.com/local-inference-lab/b12x)** (`B12xExperts` MXFP4 MoE, `gdp_prefill`, and lossless `bf12_csr_gemv` Tensor-Core kernels), **[`willyb23`](https://github.com/willyb23/NemoChonk-Flash-422B-four-DGX-Spark-vLLM)**, **[`ericlewis`](https://github.com/ericlewis/spark-nemochonk)**, **Stanislav Bardyuk** ([`NVIDIA/nccl#2393`](https://github.com/NVIDIA/nccl/pull/2393)), **[Basalt](https://github.com/basalt-rs)**, and the **vLLM & Mistral AI** teams (PRs `#75326`, `#75378`). See [`NOTICE`](NOTICE) for full copyright and Apache-2.0 attribution details.

---

## Highlights

- **Zero target-model weight re-quantization (`0-ULP` lossless target contract):** All BF16 trunk projections (`228` linears packed in place via bit-exact lossless `BF12+CSR` and verified bitwise at startup), norms, embeddings, target `lm_head` (lossless `BF12+CSR` across all `M >= 1` + `0-ULP` outward-rounded `CERT=2` INT8 survivor screening for `M <= 4` under `min_p` / greedy decoding, freeing the duplicate `0.92 GiB/rank` untied BF16 `lm_head.weight`), and 30-layer Pixtral ViT (losslessly weight-sharded `16 -> 18` heads across `TP=3`) execute at **exact native checkpoint precision**, and all `512` routed MoE experts execute in their **native MXFP4 + UE8M0** checkpoint precision with exact BF16 clamped-`relu2` zero-skipping.
- **Full `1,048,576`-token context on 3x DGX Spark (`384 GB` total unified RAM):** Fits `240.52 GiB` of native weights 100% resident in LPDDR5x with an **`8.625 GiB/rank` native FP8 hybrid KV + recurrent state pool** (`~1.06M` vLLM-allocated tokens = `>1.01x` full 1M context; `8.0 GiB` / `524,288` context on a stock `4 KiB` kernel), plus `~2.4 GiB/rank` extra unified-memory headroom (`3 GiB` `memguard` floor) from `TP=3` Pixtral ViT weight-sharding, `O_DIRECT` zero-page-cache loading, and duplicate `lm_head` reclamation.
- **Zero-switch `sparknet` RDMA RoCE collectives + SM121 Bulk L2 Prefetch:** Runs ~96 small collectives per decode step over [`dgx-spark-networking`](https://github.com/christopherowen/dgx-spark-networking) (`sparknet` `v0.9.4+` + `patches/sparknet/0001..0005`) `oneshot-direct` RDMA over dual ConnectX-7 cables per peer (`1` hop between every rank in the triangle), overlapping RoCE wire latency with SM121 `cp.async.bulk.prefetch.L2` (`L2::evict_last`) paced trunk weight prefetching.

---

## How Lossless `TP=3` Works on NemoChonk-Flash

Mistral 5 Flash (`dim = 5632`, `92` sublayers: `40` Gated DeltaProduct + `12` Sparse MQA + `36` Latent MoE + `4` dense MLPs + `30L` Pixtral ViT + `1L` MTP) uses head counts and FFN widths designed for `TP=4` / `TP=8`. Running it cleanly and at full speed on a **3-node switchless triangle (`TP=3`)** requires six coordinated mechanisms in [`packages/spark_nemochonk`](packages/spark_nemochonk) and [`patches/vllm`](patches/vllm/README.md):

| Mechanism | What It Solves on `TP=3` (`tp3-triangle`) | Target Precision Impact |
|---|---|---|
| **1. Hardware-Aligned Uneven-TP Padding** | Pads GDP heads `40 -> 42` (`14`/rank, `896 = 7*128`), Sparse MQA Q heads `32 -> 33` (`11`/rank, `2816 = 22*128`, hooked early in `ModelConfig.verify_with_parallel_config` so `SpeculativeConfig` validates `MistralLarge5MTP`), Tekken vocab / `ParallelLMHead` `262,144 -> 262,272` (`87,424`/rank via `lcm(64, 3) = 192`), Routed/Shared MoE `7168 -> 7680` (`2560 = 10*256`/rank, `UE8M0` pad `0x7F`), Dense MLP `22528 -> 22656` (`7552 = 59*128`/rank), MTP `eagle_linear` `11264 -> 11520` (`3840`/rank), and 30-layer Pixtral ViT heads `16 -> 18` (`6` heads × `128` `head_dim` = `768`/rank, `intermediate_size = 6144 -> 2048`/rank exact under `--mm-encoder-tp-mode weights`, saving `~2.0 GiB/rank`). | **Bit-exact** (dummy channels multiply zero weights) |
| **2. Water-Filling Shard Placement** | Rotates the lighter padded shard across physical ranks `0, 1, 2` over all 92 trunk sublayers + MTP + 30 Pixtral ViT blocks (with a `20 MiB` Rank-0 head offset), balancing memory & compute without adding collectives. | **Bit-exact** (`all_reduce` addition is commutative) |
| **3. Lossless `BF12+CSR` Trunk, Paced SM121 L2 Prefetch, & `0-ULP` `CERT=2` Screened `lm_head`** | Packs all `228` eligible BF16 trunk projections in place into 12-bit dense tiles + exact CSR outliers (verified bitwise at load, reclaiming `~2.1 GiB/rank`), prefetches `FFN` & `NEXT` `packed_dense` tiles into GB10's 24 MiB L2 via `cp.async.bulk.prefetch.L2` (`L2::evict_last`) during RoCE `all_reduce` windows, and runs a `128-bit int4` (`4x __dp4a`) `0-ULP` outward-rounded `CERT=2` screen (`csrc/cert2_lmhead.cu`) for `M <= 4` (`min_p` / greedy) while handing `M > 4` batches directly to `b12x` Tensor-Core `bf12_csr_gemv`. | **100% Bit-Exact BF16 / 0-ULP FP32** (verified across 3.84M reference logits) |
| **4. Multi-TP Clamped-`relu2` Zero-Skipping** | Custom SM121 CUDA kernel (`csrc/zero_skip.cu` v2, templated across `N ∈ {7168, 3584, 2560, 1792, 1536, 1280, 1024}`) retains `b12x` `micro` dispatch up to `48` rows on wide `TP=3` shards (`N = 2560`), auto-detects per-(layer, rank) `n_valid` (`2048` on rotated light ranks vs `2560` on heavy ranks) to skip `442.4 KB`/expert of zero-padded `w1`/`w2` reads, and skips ~77% zero real columns in `w2` (`0-ULP` batch-invariant). | **Exact (`0-ULP`)** (proven across 147,456 BF16 outputs) |
| **5. Sharded Latent Up-Proj, `sparknet v0.9.4+` RoCE & Adaptive `3-Bit` `MTP-3`/`MTP-2`** | `expert_latent_dim = 1536` divides evenly by `3` (`512`/rank) and `4` (`384`/rank), shrinking the pre-MoE all-reduce `3.67x` (`5632 -> 1536`), launching `routed_output`'s 1-CTA RoCE `all_reduce` before `160`-CTA `shared_experts` saturates all 48 SMs, and drafting **`3` speculative tokens (`1..2` streams) / `2` tokens (`3+` streams)** with a `3-bit` draft head verified by exact target rejection sampling. | **Exact** (target rejection sampler verifies every draft) |
| **6. Zero-Page-Cache `O_DIRECT` Loader, Heap Trimming, & GB10 Clock-Latch Guard** | Multi-threaded double-buffered `O_DIRECT` / `pread` safetensors loader (`csrc/direct_pread.c`, `5.5x` faster `~72–83 s` cold load with zero page cache), `libc10` `mi_collect` + `glibc` `malloc_trim(0)` hooks, and `STA_UNSYNC=1` + `< 1,400 MHz` GB10 EC RTC clock-latch pre-flight guards. | **Exact** |

> **Why no MXFP8 trunk or 6-bit integer decode copies?** In `getrefined`'s 4-node ablation table, dense MXFP8 trunk quantization (`0010`/`0106`) and 6-bit integer decode copies (`0119`) trade perplexity and coding pass rate for bandwidth. `spark-nemochonk` omits all lossy trunk approximations and achieves its `TP=3` memory fit and decode bandwidth reduction strictly through **bit-exact `BF12+CSR`**, **clamped-`relu2` zero-skipping**, **native MTP speculative verification**, **SM121 bulk L2 prefetching**, and **1-hop `sparknet` switchless triangle collectives**.

---

## Supported Cluster Shapes (`config/cluster.json`)

| Shape | Nodes | Fabric Transport | Max Context | Hybrid KV Pool / Rank | Notes |
|---|---:|---|---:|---:|---|
| **`tp3-triangle`** *(default)* | 3 | `oneshot-direct` | `1,048,576` | `12.00 GiB` (`~1.48M` tok) | Switchless dual-CX7 triangle, 24 seqs, 64 KiB kernel + Memory Saver |
| **`tp3-triangle-4k`** | 3 | `oneshot-direct` | `1,048,576` | `10.50 GiB` (`~1.28M` tok) | Switchless triangle on stock 4 KiB Ubuntu/NVIDIA kernel (full 1M ctx) |
| **`tp3-switched`** | 3 | `oneshot-switched` | `1,048,576` | `12.00 GiB` (`~1.48M` tok) | 3 nodes cabled via RoCEv2 switch, 24 seqs |
| **`tp4-ring`** | 4 | `oneshot-ring4` | `1,048,576` | `22.0 GiB` (`~2.67M` tok) | 4-node switchless ConnectX-7 neighbour ring |
| **`tp4-switched` .. `tp8-switched`** | 4–8 | `oneshot-switched` | `1,048,576` | `22.0–42.0 GiB` | Switched RoCEv2 deployments (`TP=4..8`) |

---

## Quickstart (`tp3-triangle`)

```bash
# 1. Immunize every Spark against the GB10 EC RTC GPU clock latch (once per host, no reboot needed):
sudo ./scripts/configure-time-sync

# 2. Configure your 3-node triangle node map (git-ignored):
cp config/nodes.example.json config/nodes.json
$EDITOR config/nodes.json
bin/spark site shape tp3-triangle --apply

# 3. Validate offline recipe + live SSH, kernel, STA_UNSYNC=1, GPU clocks, RDMA GIDs, and checkpoint files:
bin/spark doctor --live

# 4. (If needed) Download mistralai/NemoChonk-Flash-422B-A24B-Preview on all nodes:
bin/spark doctor --download

# 5. Prepare pinned sources & build the OCI image on an idle Spark (>=64 GiB free):
bin/spark build prepare
bin/spark build check
bin/spark build image --apply

# 6. Distribute checkout + OCI image across the triangle and launch workers -> head:
bin/spark cluster sync --apply
bin/spark cluster start --apply

# 7. Verify health and run the accuracy + throughput gate on the drained cluster:
bin/spark status
bin/spark bench --suite tp3-triangle --run-gates
```

## Documentation & Qualification Ledger

- [`docs/fundamentals.md`](docs/fundamentals.md) — Architecture of NemoChonk-Flash and the six lossless `TP=3` pillars
- [`docs/memory-profiles.md`](docs/memory-profiles.md) — Exact unified-memory budget & 1M-context native FP8 KV math
- [`docs/setup.md`](docs/setup.md) — Host preparation, node maps, model snapshot layout, and image build
- [`docs/switchless-topology.md`](docs/switchless-topology.md) — `tp3-triangle` (`oneshot-direct`) and `tp4-ring` (`oneshot-ring4`) cabling
- [`docs/methodology.md`](docs/methodology.md) — Thermal/drain/clock-latch pre-flight gate, A-B-A benchmarking, and `tools/gate` verification
- [`docs/candidate-process.md`](docs/candidate-process.md) — Candidate development cycle (modeled on Christopher Owen's `spark-ds41f` Candidate Process): offline `0-ULP` proof, 2-boot / `A-B-A` screens, `experiments/` receipts, and `manifests/frozen/candidate-<N>.json` freezes
- [`experiments/`](experiments/2026-12-29-011-cert2-vit-odirect-aba/README.md) & [`manifests/frozen/`](manifests/frozen/README.md) — Public `A-B-A` benchmark receipts (including unfavorable findings & root-cause fixes) and immutable frozen candidate manifests
- [`docs/testing.md`](docs/testing.md) — Running the offline `TP=3` geometry, mathematical equivalence, and CLI test suite
- [`patches/vllm/README.md`](patches/vllm/README.md) — Complete inventory and provenance of all 21 lossless vLLM patches (plus [`patches/sparknet/README.md`](patches/sparknet/README.md) covering all 13 SparkNet patches)
- [`docker/README.md`](docker/README.md) — Multi-stage BuildKit build structure and OCI provenance labels

## License

Licensed under the [Apache License, Version 2.0](LICENSE). Model weights remain subject to Mistral AI's license terms for `mistralai/NemoChonk-Flash-422B-A24B-Preview`.
