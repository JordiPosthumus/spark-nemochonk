# Memory Profiles & 1M Context Capacity

Every DGX Spark provides `128 GB` (`119.2 GiB`) of unified LPDDR5x memory shared between Linux, the CPU runtime, CUDA allocations, model weights, and KV/recurrent caches. With `gdm3` masked (`sudo systemctl mask gdm3`), a clean worker starts with `~113.9 GiB` `MemAvailable`.

## Checkpoint Breakdown (`240.52 GiB` Total)

| Tensor Group | Precision | Total Checkpoint Size | `TP=3` Sharding Mode | `TP=3` Raw / Rank | `TP=3` After In-Place `BF12+CSR` |
|---|---|---:|---|---:|---:|
| 36x Routed MoE (`512` experts) | MXFP4 + UE8M0 | `195.4 GiB` | Sharded (`7168 -> 7680`, `2560`/rank) | `~69.8 GiB` | `~69.8 GiB` |
| 1x MTP Routed MoE (`512` experts) | MXFP4 + UE8M0 | `5.4 GiB` | Sharded (`7168 -> 7680`, `2560`/rank) | `~1.9 GiB` | `~1.9 GiB` |
| 40x GDP + 12x DSA + 4x MLP + 36x Shared/Latent Trunk | BF16 | `25.7 GiB` | Sharded (padded to `128`-aligned) | `~8.8 GiB` | `~6.7 GiB` (`-24%` lossless) |
| Token Embeddings + Target `lm_head` (`262272 x 5632` padded) | BF16 (+ `BF12+CSR` decode table) | `5.5 GiB` | Vocab/Column Sharded (`87424`/rank, `TP=3`) | `~1.83 GiB` | `~2.52 GiB` (`+0.69 GiB` `0013` decode table) |
| MTP Dense Layers + Quantized Draft `lm_head` | BF16 + NVFP4/2b | `0.7 GiB` | Sharded (`TP=3`) | `~0.4 GiB` | `~0.3 GiB` |
| 30-Layer Pixtral Vision Encoder (`16` heads) | BF16 | `3.2 GiB` | Replicated (`mm_encoder_tp_mode="data"`) | `~3.2 GiB` | `~3.2 GiB` |
| **Total Resident Weights** | **100% Target Lossless** | **`240.52 GiB`** | | **`~85.9 GiB`** | **`~84.4 GiB`** |

## Per-Shape Unified Memory Budget

On live `tp3-triangle` GB10 hardware (`gdm3` masked, `112.76 GiB` head / `113.4–113.8 GiB` worker `Initial free memory`), vLLM reports `Model loading took 90.84 GiB` (including `b12x` repacked MXFP4 + blockscale buffers across all 37 MoE blocks and `228` in-place `BF12+CSR` trunk projections), plus `~0.69 GiB` for the `87,424 x 5,632` `BF12+CSR` target `lm_head` decode table and `~3.1 GiB` for `zero_skip.cu` column-scale + prompt-tile buffers (`~94.6 GiB` total model + kernel structures).

| Shape | Nodes | Kernel Page Size | Measured Model + Kernel Structures / Rank | Hybrid KV + GDP State Pool | Runtime + CUDA Graphs + Free Headroom | Native FP8 Token Capacity (vLLM V1) |
|---|---:|---|---:|---:|---:|---:|
| **`tp3-triangle`** *(default)* | 3 | `64 KiB` (+ Memory Saver) | `~94.6 GiB` (`90.73 GiB` vLLM load) | **`8.625 GiB`** | `~9–10 GiB` (`~4.6–5.7 GiB` free headroom, `2 GiB` memguard) | **`~1.06M` tokens (`>1.01x` 1M ctx)** |
| **`tp3-triangle-4k`** | 3 | `4 KiB` (stock Ubuntu kernel) | `~94.6 GiB` | **`8.0 GiB`** | `~10–11 GiB` (`~4.5 GiB` free headroom) | **`~987K` tokens (`1.88x` 512K ctx)** |
| **`tp3-switched`** | 3 | `64 KiB` (+ Memory Saver) | `~94.6 GiB` | **`8.625 GiB`** | `~9–10 GiB` | **`~1.06M` tokens (`>1.01x` 1M ctx)** |
| **`tp4-ring`** / **`tp4-switched`** | 4 | `64 KiB` or `4 KiB` | `~68.5 GiB` | **`22.0 GiB`** | `~12 GiB` (`>15 GiB` free headroom) | **`~2.67M` tokens (`2.55x` 1M ctx)** |

## Why 1M Context Takes Only `~8.2 GiB` on NemoChonk-Flash

Unlike dense-attention models (or 40-layer MLA models), **40 of NemoChonk's 52 decoder blocks are Gated DeltaProduct (`GDP`) linear-attention layers** whose recurrent state is fixed $O(1)$ per active sequence (`~19.76 MiB/slot/rank` across all 40 GDP layers on `TP=3`, independent of sequence length).

Only the **12 Sparse MQA blocks** (+ 1 MTP Sparse MQA block) allocate per-token KV cache, and Mistral trained NemoChonk natively with `"fp8_kv_cache": true` and `"fp8_indexer": true` (`kv_cache_dtype="fp8_ds_mla"`):

- `528` bytes/token/layer for Sparse MQA (`256` FP8 K + `256` FP8 V + `4` FP32 power-of-two scales)
- `132` bytes/token/layer for the DSA Lightning Indexer (`128` FP8 keys + `1` FP32 scale)

Inspect exact capacity for any TP size and KV pool budget with:

```bash
./scripts/kv_capacity.py --tp 3 --kv-gib 8.625
```
