# Testing `spark-nemochonk`

## Offline Unit & Geometry Suite (`pytest`)

The offline test suite runs without GPUs, Docker daemons, or model weights (`numpy`, C compiler for `csrc/direct_pread.c`, and Python stdlib):

```bash
# Populate git-ignored example site node maps if none exist locally:
./scripts/example_site.py

# Run repository validation and pytest suite:
bin/spark doctor
bin/spark build check
pytest
```

What the offline suite verifies:

1. **Exact `TP=3` (`tp3-triangle`) & `TP=1..8` Padding Geometry (`test_tp3_padding_and_placement.py`):**
   - `40 -> 42` GDP heads (`14` heads/rank, `14 * 64 = 896 = 7 * 128`)
   - `32 -> 33` Sparse MQA Q heads (`11` heads/rank, `11 * 256 = 2816 = 22 * 128`), including early `ModelConfig.verify_with_parallel_config` padding for `MistralLarge5MTP`
   - `262144 -> 262272` Tekken v15 `VocabParallelEmbedding` / `ParallelLMHead` padding (`87424` rows/rank via `lcm(64, 3) = 192`, preserving both keyword and positional `super().__init__` calls)
   - `7168 -> 7680` Routed + Shared MoE intermediate (`2560 = 10 * 256` cols/rank)
   - `22528 -> 22656` Dense MLP intermediate (`7552 = 59 * 128` cols/rank)
   - `11264 -> 11520` MTP `eagle_linear` input (`3840 = 30 * 128` cols/rank)
   - Pixtral 30L ViT (`16 -> 18` padded heads, `6` heads × `128` `head_dim` = `768`/rank, `intermediate_size = 6144 -> 2048`/rank) weight-sharding (`mm_encoder_tp_mode = "weights"`) on `TP=3`, plus `VLLM_NEMOCHONK_VIT_TP_WEIGHTS=0` fallback to `"data"`
   - Exact mathematical equivalence ($\sum_{r=0}^{2} W_{\text{out}, r} f(W_{\text{in}, r} x) = W_{\text{out}} f(W_{\text{in}} x)$) across synthetic GDP, DSA, clamped-`relu2` MoE, dense MLP, Pixtral 30L ViT, and MTP `_shard_eagle_inputs` tensors, both with and without water-filling rank permutation!
   - `UE8M0` scale padding (`0x7F` = `127`) strictly satisfies `0 < scale < 255`.
   - Water-filling shard placement across all 92 trunk sublayers + MTP + 30 Pixtral ViT layers balances Rank 0 below uniform monotonic assignment.

2. **`0.1.1` `CERT=2` Outward-Rounded `lm_head`, ViT Weight-Sharding, `O_DIRECT` C Loader & RoCE Lease Guard (`test_011_cert2_vit_roce_direct.py`):**
   - **10,000-vector (`3,840,000`-logit) `CERT=2` outward-rounding & `0-ULP` proof:** Verifies `trunc16_ru` 16-bit-mantissa exact `float32` product theorem (`ULP == 0`), proves `LB <= exact_logit <= UB` across `3,840,000` logits and three FP32 accumulation orders (`warp32`, `BLAS`, `k=16 MMA`) with zero false pruning, and asserts bit-identical `uint32` `0-ULP` post-`min_p` and greedy argmax equivalence across `TP=3`.
   - **`BF12+CSR` survivor bit-exact codec:** Verifies `csrc/cert2_lmhead.cu`'s `(hi_byte << 8) | lo_byte` + sorted CSR binary-search survivor evaluation decodes all `65,536` finite + signed-zero BF16 bit patterns identically.
   - **Compiled `csrc/direct_pread.c` multi-threaded safetensors loader:** Compiles `direct_pread.c` with `-Wall -Wextra -Werror` and verifies bit-identical multi-threaded double-buffered loading (including oversize `>64 MiB` `mmap` slab tensors) and pre-I/O `MistralLarge5MTP` header filtering (`0` target-only tensors read).
   - **`RoceBusyLeaseController`:** Verifies reference-counted busy-lease coalescing, `idle_linger_s` batch handoff without mid-step drops, and CUDA-stream drain before `set_busy(False)`.

2. **`BF12+CSR` Eligibility & Page-Cache Eviction (`test_bf12_and_direct_io.py`):**
   - Confirms every `TP=3` and `TP=4` per-rank dense trunk projection satisfies `is_eligible_bf12_shape` (`N >= 256`, `K >= 512`, `N % 16 == 0`, `K % 128 == 0`), while routers and vision projections are excluded.
   - Verifies `direct_io` `POSIX_FADV_DONTNEED` hook idempotency and safety on temporary files.

3. **Recipe, Topology, and CLI (`test_cli_and_recipe.py`):**
   - Resolves every shape in `config/cluster.json` (`tp3-triangle`, `tp3-triangle-4k`, `tp3-switched`, `tp4-ring`, `tp4-switched`, `tp5-switched`..`tp8-switched`) with zero `topology.problems` or `capture_problems`.
   - Verifies `bin/spark doctor`, `bin/spark render dgx1` / `dgx2` (`--headless`), `bin/spark site shape`, and `bin/spark build check`.
