# `spark-nemochonk` — Lossless Mistral 5 Flash on 3x/4x DGX Spark (`TP=3` Switchless Triangle & `TP=4` Ring)

**100% lossless, native-weight deployment of Mistral 5 Flash (`mistralai/NemoChonk-Flash-422B-A24B-Preview`) on three NVIDIA DGX Sparks cabled in a switchless ConnectX-7 triangle (`tp3-triangle`, default) or four Sparks in a switchless ring (`tp4-ring`).**

- **Zero target-model weight re-quantization:** All BF16 trunk projections (`228` linears packed in place via bit-exact lossless `BF12+CSR` and verified bitwise at startup), norms, embeddings, target `lm_head` (lossless `BF12+CSR` across all `M >= 1` + `0-ULP` outward-rounded `CERT=2` INT8 survivor screening under `min_p` / greedy decoding, freeing the duplicate `0.92 GiB/rank` untied BF16 `lm_head.weight`), and 30-layer Pixtral ViT (losslessly weight-sharded `16 -> 18` heads across `TP=3`) execute at **exact native checkpoint precision**, and all `512` routed MoE experts execute in their **native MXFP4 + UE8M0** checkpoint precision with exact BF16 clamped-`relu2` zero-skipping.
- **Full `1,048,576`-token context on 3x DGX Spark (`384 GB` total unified RAM):** Fits `240.52 GiB` of native weights 100% resident in LPDDR5x with an **`8.625 GiB/rank` native FP8 hybrid KV + recurrent state pool** (`~1.06M` vLLM-allocated tokens = `>1.01x` full 1M context; `8.0 GiB` / `524,288` context on a stock `4 KiB` kernel), plus `~2.5 GiB/rank` extra unified-memory headroom in `0.1.1` (`3 GiB` `memguard` floor) from `TP=3` Pixtral ViT weight-sharding and duplicate `lm_head` reclamation.
- **Zero-switch `sparknet` RDMA RoCE collectives:** Built on Christopher Owen's [`dgx-spark-networking`](https://github.com/christopherowen/dgx-spark-networking) (`sparknet` `v0.9.4+` + `patches/sparknet/0001..0005`) `oneshot-direct` RDMA all-reduce/all-gather/reduce-scatter over dual ConnectX-7 cables per peer (`1` hop between every rank in the triangle) with `RoceBusyLeaseController` idle-proxy coordination and shared PyNCCL communicators (`VLLM_SHARE_PYNCCL_COMMS=1`).

---

## Credits & Architectural Lineage

This repository is modeled directly on **Christopher Owen's** DGX Spark deployment and fabric engineering architecture, combined with SM121 NemoChonk kernel work from **The Refinery** and the open-source GB10 community:

- **[Christopher Owen](https://github.com/christopherowen)**
  - [`christopherowen/spark-ds41f`](https://github.com/christopherowen/spark-ds41f) — Unified multi-shape recipe contract (`tp3-triangle`, `tp3-triangle-4k`, `tp4-ring`, switched), `bin/spark` CLI workflow, uneven-TP hardware-aligned padding & deterministic per-layer water-filling shard placement, bit-exact lossless `BF12+CSR` serving methodology, `memguard` unified-memory protection, and bidirectional switchless-ring NCCL patches.
  - [`christopherowen/dgx-spark-networking`](https://github.com/christopherowen/dgx-spark-networking) (`sparknet`) — Switchless one-shot RoCEv2 RDMA collectives (`oneshot-direct`, `oneshot-ring4`, `oneshot-switched`), event-driven futex C proxy, and dynamic subnet GID discovery.
  - [`christopherowen/Sonar`](https://github.com/christopherowen/Sonar) & [`christopherowen/dgx-spark-memory-saver`](https://github.com/christopherowen/dgx-spark-memory-saver) — Deterministic benchmark client & 64 KiB page-table leaf-packing UVM module.
- **[Alaistair Jerrom-Smith / The Refinery (`getrefined/nemochonk-flash-4x-dgx-spark`)](https://github.com/getrefined/nemochonk-flash-4x-dgx-spark)** — SM121 compatibility & lossless optimization patches (sharded `1536`-dim latent MoE up-projection, shared-expert stream overlap, `BF12+CSR` `lm_head`, `b12x` GDP `WY` chunk-64 prefill + in-pass prefix checkpointing, MTP local argmax + quantized draft head, clamped-`relu2` zero-skipping generalized here to `TP=3` `N=2560`, and the `tools/gate` accuracy suite).
- **[`local-inference-lab/b12x`](https://github.com/local-inference-lab/b12x)** (Luke Alonso & contributors) — SM120/SM121 CuTe-DSL `B12xExperts` MXFP4 MoE, `gdp_prefill`, and lossless `bf12_csr_gemv` kernels.
- **[`willyb23`](https://github.com/willyb23/NemoChonk-Flash-422B-four-DGX-Spark-vLLM)**, **[`ericlewis`](https://github.com/ericlewis/spark-nemochonk)**, **Stanislav Bardyuk** ([`NVIDIA/nccl#2393`](https://github.com/NVIDIA/nccl/pull/2393)), **[Basalt](https://github.com/basalt-rs)**, and the **vLLM & Mistral AI** teams (PRs `#75326`, `#75378`).

See [`NOTICE`](NOTICE) for complete copyright and license attributions (`Apache-2.0`).

---

## How Lossless `TP=3` Works on NemoChonk-Flash

Mistral 5 Flash (`dim = 5632`, `92` sublayers: `40` Gated DeltaProduct + `12` Sparse MQA + `36` Latent MoE + `4` dense MLPs + `30L` Pixtral ViT + `1L` MTP) uses head counts and FFN widths designed for `TP=4` / `TP=8`. Running it cleanly and at full speed on a **3-node switchless triangle (`TP=3`)** requires six coordinated mechanisms in [`packages/spark_nemochonk`](packages/spark_nemochonk) and [`patches/vllm`](patches/vllm/README.md):

| Mechanism | What It Solves on `TP=3` (`tp3-triangle`) | Target Precision Impact |
|---|---|---|
| **1. Hardware-Aligned Uneven-TP Padding** | Pads GDP heads `40 -> 42` (`14`/rank, `896 = 7*128`), Sparse MQA Q heads `32 -> 33` (`11`/rank, `2816 = 22*128`, hooked early in `ModelConfig.verify_with_parallel_config` so `SpeculativeConfig` validates `MistralLarge5MTP`), Tekken vocab / `ParallelLMHead` `262,144 -> 262,272` (`87,424`/rank via `lcm(64, 3) = 192`), Routed/Shared MoE `7168 -> 7680` (`2560 = 10*256`/rank, `UE8M0` pad `0x7F`), Dense MLP `22528 -> 22656` (`7552 = 59*128`/rank), MTP `eagle_linear` `11264 -> 11520` (`3840`/rank), and 30-layer Pixtral ViT heads `16 -> 18` (`6` heads × `128` `head_dim` = `768`/rank, `intermediate_size = 6144 -> 2048`/rank exact under `--mm-encoder-tp-mode weights`, saving `~2.0 GiB/rank`). | **Bit-exact** (dummy channels multiply zero weights) |
| **2. Water-Filling Shard Placement** | Rotates the lighter padded shard across physical ranks `0, 1, 2` over all 92 trunk sublayers + MTP + 30 Pixtral ViT blocks (with a `20 MiB` Rank-0 head offset), balancing memory & compute without adding collectives. | **Bit-exact** (`all_reduce` addition is commutative) |
| **3. Lossless `BF12+CSR` Trunk + `0-ULP` `CERT=2` Screened `lm_head`** | Packs all `228` eligible BF16 trunk projections in place into 12-bit dense tiles + exact CSR outliers (verified bitwise at load, reclaiming `~2.1 GiB/rank`), packs target `lm_head` into `BF12+CSR` across all `M >= 1` (freeing the duplicate `0.92 GiB/rank` BF16 `lm_head.weight` after MTP init), and runs a `0-ULP` outward-rounded 128-col group INT8 `CERT=2` screen (`csrc/cert2_lmhead.cu`) under `min_p` / greedy decoding so only mathematically certified surviving rows evaluate exact `BF12+CSR` and cross a `<256 KiB` SparkNet one-shot RDMA `all_gather`. | **100% Bit-Exact BF16 / 0-ULP FP32** (verified across 3.84M reference logits) |
| **4. Multi-TP Clamped-`relu2` Zero-Skipping** | Custom SM121 CUDA kernel (`csrc/zero_skip.cu`, templated across `N ∈ {7168, 3584, 2560, 1792, 1536, 1280, 1024}`) retains `b12x` `micro` dispatch up to `48` rows (`16 seqs * (1 + 2 drafts)`) on wide `TP=3` shards (`N = 2560 >= 2048`), shares `w1` reads across rows hitting the same expert, and skips ~77% zero real columns + **100% of the 512 `TP=3` padded columns** in `w2`. | **Exact** (BF16 `bf2(c*c, 0.f)` matches reference arithmetic) |
| **5. Sharded Latent Up-Proj, `sparknet v0.9.4+` RoCE & Adaptive `MTP-3`/`MTP-2`** | `expert_latent_dim = 1536` divides evenly by `3` (`512`/rank) and `4` (`384`/rank), shrinking the pre-MoE all-reduce `3.67x` (`5632 -> 1536`), overlapping `shared_experts` on a side stream, running ~96 small collectives/step over `sparknet` `oneshot-direct`, and drafting **`3` speculative tokens (`1..4` streams) / `2` tokens (`5+` streams)** via `0020`. | **Exact** (target rejection sampler verifies every draft) |
| **6. Zero-Page-Cache `O_DIRECT` Loader + Host Heap Trimming** | Multi-threaded double-buffered `O_DIRECT` / `pread` safetensors loader (`csrc/direct_pread.c`) with pre-I/O MTP header filtering (eliminating `234.7 GiB` of duplicate NVMe reads) and `libc10` `mi_collect` + `glibc` `malloc_trim(0)` hooks across `Worker` & `APIServer`. | **Exact** |

> **Why no MXFP8 trunk or 6-bit integer decode copies?** In `getrefined`'s 4-node ablation table, dense MXFP8 trunk quantization (`0010`/`0106`) and 6-bit integer decode copies (`0119`) trade perplexity and coding pass rate for bandwidth. `spark-nemochonk` omits all lossy trunk approximations and achieves its `TP=3` memory fit and decode bandwidth reduction strictly through **bit-exact `BF12+CSR`**, **clamped-`relu2` zero-skipping**, **native MTP-2 speculative verification**, and **1-hop `sparknet` switchless triangle collectives**.

---

## Supported Cluster Shapes (`config/cluster.json`)

| Shape | Nodes | Fabric Transport | Max Context | Hybrid KV Pool / Rank | Notes |
|---|---:|---|---:|---:|---|
| **`tp3-triangle`** *(default)* | 3 | `oneshot-direct` | `1,048,576` | `8.625 GiB` (`~1.06M` tok) | Switchless dual-CX7 triangle, 64 KiB kernel + Memory Saver |
| **`tp3-triangle-4k`** | 3 | `oneshot-direct` | `524,288` | `8.0 GiB` (`~987K` tok) | Switchless triangle on stock 4 KiB Ubuntu/NVIDIA kernel |
| **`tp3-switched`** | 3 | `oneshot-switched` | `1,048,576` | `8.625 GiB` (`~1.06M` tok) | 3 nodes cabled via RoCEv2 switch |
| **`tp4-ring`** | 4 | `oneshot-ring4` | `1,048,576` | `22.0 GiB` (`~2.67M` tok) | 4-node switchless ConnectX-7 neighbour ring |
| **`tp4-switched` .. `tp8-switched`** | 4–8 | `oneshot-switched` | `1,048,576` | `22.0–42.0 GiB` | Switched RoCEv2 deployments (`TP=4..8`) |

---

## Quickstart (`tp3-triangle`)

```bash
# 1. Configure your 3-node triangle node map (git-ignored):
cp config/nodes.example.json config/nodes.json
$EDITOR config/nodes.json
bin/spark site shape tp3-triangle --apply

# 2. Validate offline recipe + live SSH, kernel, RDMA GIDs, and checkpoint files:
bin/spark doctor --live

# 3. (If needed) Download mistralai/NemoChonk-Flash-422B-A24B-Preview on all nodes:
bin/spark doctor --download

# 4. Prepare pinned sources & build spark-nemochonk:0.1.1 on an idle Spark (>=64 GiB free):
bin/spark build prepare
bin/spark build check
bin/spark build image --apply

# 5. Distribute checkout + OCI image across the triangle and launch workers -> head:
bin/spark cluster sync --apply
bin/spark cluster start --apply

# 6. Verify health and run the accuracy + throughput gate on the drained cluster:
bin/spark status
bin/spark bench --suite tp3-triangle --run-gates
```

## Documentation

- [`docs/fundamentals.md`](docs/fundamentals.md) — Architecture of NemoChonk-Flash and the six lossless `TP=3` pillars
- [`docs/memory-profiles.md`](docs/memory-profiles.md) — Exact unified-memory budget & 1M-context native FP8 KV math
- [`docs/setup.md`](docs/setup.md) — Host preparation, node maps, model snapshot layout, and image build
- [`docs/switchless-topology.md`](docs/switchless-topology.md) — `tp3-triangle` (`oneshot-direct`) and `tp4-ring` (`oneshot-ring4`) cabling
- [`docs/methodology.md`](docs/methodology.md) — Thermal/drain pre-flight gate, A-B-A benchmarking, and `tools/gate` verification
- [`docs/testing.md`](docs/testing.md) — Running the offline `TP=3` geometry, mathematical equivalence, and CLI test suite
- [`patches/vllm/README.md`](patches/vllm/README.md) — Complete inventory and provenance of all 20 lossless vLLM patches (plus [`patches/sparknet/README.md`](patches/sparknet/README.md))
- [`docker/README.md`](docker/README.md) — Multi-stage BuildKit build structure and OCI provenance labels

## License

Licensed under the [Apache License, Version 2.0](LICENSE). Model weights remain subject to Mistral AI's license terms for `mistralai/NemoChonk-Flash-422B-A24B-Preview`.
