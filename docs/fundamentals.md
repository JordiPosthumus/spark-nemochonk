# Fundamentals: Lossless `TP=3` NemoChonk-Flash on DGX Spark

**Mistral 5 Flash** (`mistralai/NemoChonk-Flash-422B-A24B-Preview`, revision `5941d164b2d55751022d52304750b9878eafac29`) is a 422B-total / 24B-active multimodal hybrid MoE checkpoint (`240.52 GiB` across 77,432 tensors) combining:

- **92 sublayers** (`52` decoder blocks) defined by `hybrid_layer_pattern`:
  - **40 Gated DeltaProduct (`GDP`)** linear-attention mixers (`n_qk_heads = n_v_heads = 40`, `qk_head_dim = 128`, `v_head_dim = 64`, `num_householder = 3`, `O(1)` recurrent state)
  - **12 Sparse MQA + DSA Lightning Indexer** mixers (`n_heads = 32`, `n_kv_heads = 1`, `head_dim = 256`, `topk = 2048`, native `fp8_kv_cache = true` / `fp8_indexer = true`)
  - **36 Latent Shortcut MoE** blocks (`dim = 5632` -> `expert_latent_dim = 1536` -> `512` MXFP4 routed experts, `top_k = 10`, `expert_hidden_dim = 7168`, clamped `relu2`, plus `1` BF16 shared expert)
  - **4 Dense Clamped-ReLU2 MLPs** (`hidden_dim = 22528`)
- **30-layer Pixtral Vision Encoder** (`hidden_size = 2048`, `16` heads, `patch_merge`)
- **1-layer Native MTP Drafter** (`depth = 3`, `1` Sparse MQA mixer + `1` Latent MoE block, `eagle_linear` input `2 * 5632 = 11264`)
- **262,144-token Tekken v15 Vocabulary** (`unemb_logits_in_fp32 = true`)

## Why `TP=3` (`tp3-triangle`) Is the Sweet Spot on DGX Spark

1. **Zero-Switch Full-Mesh Clique:** Every DGX Spark carries two dual-port ConnectX-7 NICs (four 100 GbE ports; ~200 Gbps aggregate PCIe egress per node). Three Sparks wire directly into a **switchless triangle** where every node has a dual-cable direct link to *both* peers (`1` hop to every rank, zero multi-hop relay).
2. **100% Resident Native Weights:** At `240.52 GiB` total checkpoint size, `TP=2` (`256 GB` across two Sparks) cannot hold the full model + OS + KV cache in RAM without NVMe expert offloading, whereas `TP=3` (`384 GB` across three Sparks) holds **100% of the model weights resident in unified LPDDR5x** (`~82–84 GiB/rank` after in-place lossless `BF12+CSR` packing) with `14.0 GiB/rank` for the native FP8 1M-context hybrid KV pool.

## The Six Lossless Pillars

### 1. Hardware-Aligned Uneven-TP Padding (`spark_nemochonk.tp_padding`)

NemoChonk's head counts, vocab padding, and FFN widths were authored for power-of-two TP (`TP=4` / `TP=8`). Naive divisibility fails on `TP=3` (including inside `SpeculativeConfig`'s early `MistralLarge5MTP` validation and `VocabParallelEmbedding`'s default `64`-row padding), and naive minimal padding breaks SM121 Tensor-Core kernel alignments (`K % 128 == 0` for `bf12_csr_gemv` and `N_local % 256 == 0` for `B12xExperts` / `zero_skip.cu`). `spark_nemochonk` hooks `ModelConfig.verify_with_parallel_config` and `VocabParallelEmbedding.__init__` via `vllm.general_plugins` and pads every uneven dimension to hardware-aligned multiples of `TP`:

| Component | Native Width | `TP=3` Padded | Per-Rank Shard | Alignment Guarantee |
|---|---:|---:|---:|---|
| GDP `qk`/`v` heads | `40` | `42` | `14` heads | `o_proj` input `14 * 64 = 896 = 7 * 128` (`BF12+CSR` eligible) |
| Sparse MQA Q heads (target + MTP) | `32` | `33` | `11` Q heads | `o_proj` input `11 * 256 = 2816 = 22 * 128` (`1` KV head & `8` indexer heads replicated; padded early in `ModelConfig.verify_with_parallel_config`) |
| Tekken v15 Vocab / `ParallelLMHead` | `262,144` | `262,272` | `87,424` rows | `padding_size = lcm(64, 3) = 192`; `87,424 % 16 == 0` (`BF12+CSR` eligible) |
| Routed + Shared MoE `w1`/`w2` | `7,168` | `7,680` | `2,560` cols | `2560 = 10 * 256` (`b12x` 256-row tiles + `zero_skip.cu` skips all 512 padded zero columns) |
| Dense MLP `w1`/`w2` | `22,528` | `22,656` | `7,552` cols | `7552 = 59 * 128` (`BF12+CSR` eligible) |
| MTP `eagle_linear` input | `11,264` | `11,520` | `3,840` cols | `3840 = 30 * 128`; `shard_padded_eagle_inputs` zero-pads trailing columns |
| Latent MoE bottleneck | `1,536` | `1,536` (exact!) | `512` cols | `1536 / 3 = 512 = 4 * 128` natively without padding |
| Pixtral 30L ViT (`16` heads) | `16` | `18` | `6` heads (`weights`) | `6 * 128 = 768`/rank (`intermediate_size = 6144 -> 2048`/rank exact; `VLLM_NEMOCHONK_VIT_TP_WEIGHTS=0` falls back to `"data"`) |

MXFP4 `UE8M0` block scales for padded expert rows/columns are filled with `0x7F` (`127` = $2^{127-127} = 1.0$), never `0` or `255`, preserving `0 < scale < 255` invariants while paired zero FP4 nibbles evaluate to exact `0.0`.

### 2. Deterministic Water-Filling Shard Placement (`spark_nemochonk.placement`)

Adapted from Christopher Owen's `spark-ds41f` uneven-TP water-filling design: because every padded sublayer reduces across TP via summation (`all_reduce`), rotating which physical rank holds the lighter padded shard (`12` real GDP heads, `10` real DSA Q heads, `2,048` real MoE columns, `7,424` real MLP columns) across the 92 sublayers + MTP drafter is mathematically identical to monotonic sharding, adds **zero extra collectives**, offsets Rank 0's `APIServer`/`EngineCore` CPU & memory overhead, and equalizes memory bandwidth across all three Sparks.

### 3. Bit-Exact Lossless `BF12+CSR` Trunk & `0-ULP` `CERT=2` Screened `lm_head` (`bf12_lossless`, `cert2_lmhead`, `0013`)

While routed experts are 4-bit MXFP4 (`83%` of disk), the BF16 dense trunk and `262,272 x 5,632` (`87,424 x 5,632`/rank on `TP=3`) `lm_head` account for **~79% of single-stream decode memory bandwidth** — and in `0.1.0`, every decode step also all-gathered `[M, 87424]` of 32-bit `float32` logits (`4.20–50.36 MiB`, overflowing SparkNet's `4 MiB` one-shot RDMA cap above `M = 4`). Instead of lossy MXFP8 trunk quantization or 6-bit integer shadow copies:

- All `228` eligible BF16 trunk projections (`N >= 256`, `K >= 512`, `N % 16 == 0`, `K % 128 == 0`) are packed **in place** into 12-bit dense tiles (`1` sign+mantissa byte + `4`-bit exponent LUT) plus an exact CSR outlier list, then verified **bitwise** (`torch.equal` on `int16` bit patterns) at load time (`VLLM_NEMOCHONK_BF12_VERIFY=1`) before freeing the 16-bit tensor (`~2.1 GiB/rank` reclaimed).
- Target `lm_head` packs into `BF12+CSR` (`bf12_csr_gemv` tiles across all `M >= 1` natively) and frees the duplicate `0.92 GiB/rank` untied BF16 `lm_head.weight` once `MistralLarge5MTP` finishes initializing.
- Under standard `min_p > 0` or greedy (`temperature == 0`) decoding without logits processors/logprobs, `csrc/cert2_lmhead.cu` runs an **outward-rounded 128-col group INT8 `CERT=2` screen** (16-bit-mantissa `trunc16_ru` scales + IEEE-754 `__fmul_ru`/`__fadd_ru` + Higham $\gamma_K$ slack), evaluates exact FP32 `BF12+CSR` dot products *only* on mathematically certified surviving vocabulary rows (`<1%` of `262,144` under NemoChonk's native `min_p = 0.005`), and gathers a compact `<256 KiB` survivor packet over SparkNet one-shot RoCE (`0-ULP` bit-identical post-`min_p` distribution; automatic dense `BF12+CSR` fallback whenever `min_p == 0`, logprobs, penalties, or structured grammars are active).
- Large prefill chunks (`M > 128`) unpack one trunk projection at a time into a single shared GPU scratch buffer and execute cuBLAS Tensor-Core `F.linear`, preserving full BF16 prefill throughput.

### 4. Multi-TP Exact Clamped-`relu2` Zero-Skipping (`zero_skip.cu`)

NemoChonk's routed experts use non-gated clamped squared ReLU ($\operatorname{clamp}(\max(x, 0), 7.0)^2$), producing **~77% exact zeros** on real columns — and **100% exact zeros** on the 512 uneven-TP padded columns on `TP=3`. Our `csrc/zero_skip.cu` generalizes `zero_skip` across `N ∈ {7168, 3584, 2560, 1792, 1536, 1280, 1024}` (with static-shared-memory-safe `K` splits on `SM121` and exact BF16 `bf2(c*c, 0.f)` rounding), overrides `b12x`'s `_sm121_clamped_relu2_default_config` wide-shard (`N >= 2048`) cutover so `micro` dispatch stays active up to `48` rows (`16 seqs * (1 + 2 drafts)`, plus `m = 0` empty-step handling), shares `w1` reads across tokens/drafts that hit the same expert, and skips zero-activated `w2` columns completely.

### 5. `sparknet v0.9.4+` One-Shot Switchless RoCE Collectives & Adaptive `MTP-3`/`MTP-2` (`0018`, `0020`, `roce_guard`)

NemoChonk executes ~96 small collectives per forward pass (`5,632` BF16 elements = `11 KiB`, or `1,536` BF16 elements = `3 KiB` after `0011` latent-up sharding, plus `<256 KiB` `CERT=2` `lm_head` survivor `all_gather`). Christopher Owen's `sparknet` (`dgx-spark-networking` `v0.9.4+` + `patches/sparknet/0001..0005`) `oneshot-direct` RDMA transport executes `all_reduce`, `all_gather`, and `reduce_scatter` directly across the two dual-port ConnectX-7 peer links on `tp3-triangle` inside captured CUDA graphs, coordinated by `RoceBusyLeaseController` + `freeze_kernel_resolution` and shared PyNCCL fallback communicators (`VLLM_SHARE_PYNCCL_COMMS=1`). On top of that, `0020` enables adaptive speculative drafting: **`3` MTP tokens (`query_len = 4`) for `1..4` active streams** and **`2` MTP tokens (`query_len = 3`) for `5+` streams**.

### 6. Parallel `O_DIRECT` Safetensors Loader & Host Heap Trimming (`csrc/direct_pread.c`, `direct_io`)

On GB10's unified memory, buffered reads of `240.52 GiB` of `.safetensors` files pin tens of GiB in the Linux page cache — and stock vLLM's two-pass target + MTP loader previously scanned all `240.52 GiB` twice (`481 GiB` total). `csrc/direct_pread.c` + `spark_nemochonk.direct_io` read coalesced `4 MiB`-aligned windows via multi-threaded double-buffered `O_DIRECT` (`pread` + `POSIX_FADV_DONTNEED` fallback on tmpfs/unaligned files), pre-filter `.safetensors` JSON headers before I/O so `MistralLarge5MTP` skips `234.7 GiB` of target-only shards entirely, and invoke `libc10` `mi_collect(true)` + `glibc` `malloc_trim(0)` across both `Worker` and `APIServer` processes to prevent host arena creep during long multimodal sessions.
