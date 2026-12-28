# Testing `spark-nemochonk`

## Offline Unit & Geometry Suite (`pytest`)

The offline test suite runs without GPUs, Docker daemons, or model weights (`torch` CPU + stdlib only):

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
   - Pixtral 30L ViT (`16` heads) automatic switch to `mm_encoder_tp_mode = "data"` on `TP=3`
   - Exact mathematical equivalence ($\sum_{r=0}^{2} W_{\text{out}, r} f(W_{\text{in}, r} x) = W_{\text{out}} f(W_{\text{in}} x)$) across synthetic PyTorch GDP, DSA, clamped-`relu2` MoE, dense MLP, and MTP `_shard_eagle_inputs` tensors, both with and without water-filling rank permutation!
   - `UE8M0` scale padding (`0x7F` = `127`) strictly satisfies `0 < scale < 255`.
   - Water-filling shard placement across all 92 sublayers + MTP balances Rank 0 below uniform monotonic assignment.

2. **`BF12+CSR` Eligibility & Page-Cache Eviction (`test_bf12_and_direct_io.py`):**
   - Confirms every `TP=3` and `TP=4` per-rank dense trunk projection satisfies `is_eligible_bf12_shape` (`N >= 256`, `K >= 512`, `N % 16 == 0`, `K % 128 == 0`), while routers and vision projections are excluded.
   - Verifies `direct_io` `POSIX_FADV_DONTNEED` hook idempotency and safety on temporary files.

3. **Recipe, Topology, and CLI (`test_cli_and_recipe.py`):**
   - Resolves every shape in `config/cluster.json` (`tp3-triangle`, `tp3-triangle-4k`, `tp3-switched`, `tp4-ring`, `tp4-switched`, `tp5-switched`..`tp8-switched`) with zero `topology.problems` or `capture_problems`.
   - Verifies `bin/spark doctor`, `bin/spark render dgx1` / `dgx2` (`--headless`), `bin/spark site shape`, and `bin/spark build check`.
