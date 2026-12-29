# Experiment `2026-12-29` — `0.1.1` (`86d55dd`) Interleaved 3-Boot `A-B-A` vs `0.1.0` (`e9c2502`)

First full cold-start, drained 3-boot interleaved `A-B-A` qualification on `tp3-triangle` (`gx10-4417` Rank 0 head, `gx10-7000` Rank 1, `gx10-6a4e` Rank 2; dual ConnectX-7 switchless triangle, 64 KiB kernel + Memory Saver, `STA_UNSYNC=1` verified on all 3 nodes).

- **Reference (`A`, `0.1.0`):** commit `e9c2502df340aaa0648e73ed19ff50a81c215715` (`spark-nemochonk:0.1.0`), immutable anchor recorded at [`manifests/benchmarks/2026-12-29-0.1.0-tp3-triangle.json`](../../manifests/benchmarks/2026-12-29-0.1.0-tp3-triangle.json).
- **Candidate (`B1` & `B2`, `0.1.1`):** commit `86d55dd00a81d179597aa550d977ffa3cddf1599` (`spark-nemochonk:0.1.1`).
- **Suite:** `config/suites/tp3-triangle.json` (`suite_sha256 = f383b92ecc56e9d3115a58d1342e07f60d6cd7984c0e25c23e6cab1cac66028a`, verified identical across all 3 arms).
- **Raw Receipts:** [`receipts/0.1.1-boot1-manifest.json`](receipts/0.1.1-boot1-manifest.json), [`receipts/0.1.0-ref-manifest.json`](receipts/0.1.0-ref-manifest.json), [`receipts/0.1.1-boot2-manifest.json`](receipts/0.1.1-boot2-manifest.json), and [`receipts/aba_011_vs_010_summary.json`](receipts/aba_011_vs_010_summary.json).

---

## 1. Intended Variables Tested in `0.1.1` (`e9c2502 -> 86d55dd`)

1. **`sparknet` `v0.6.0` -> `v0.9.4+` (`6838c9b7` + `patches/sparknet/0001..0005`):** L2-cached UMA ping-pong slab, isolated DirectMesh CPU affinity (`SPARKNET_ROCE_PROXY_CPU=fast`), `RoceBusyLeaseController` spin lease during startup/graph capture, and `SPARKNET_ROCE_TIMEOUT_MS=60000`.
2. **Multi-threaded double-buffered `O_DIRECT` safetensors loader (`csrc/direct_pread.c`) + host heap trimming (`mi_collect` + `malloc_trim(0)`):** Eliminates `234.7 GiB` of duplicate MTP NVMe reads and keeps zero Linux page-cache footprint.
3. **`TP=3` 30-layer Pixtral ViT weight-sharding (`--mm-encoder-tp-mode weights`, `16 -> 18` padded heads):** Reclaims `~2.0 GiB/rank` of replicated ViT weights.
4. **`0-ULP` outward-rounded `CERT=2` INT8 vocabulary screening (`csrc/cert2_lmhead.cu` v1) + `BF12+CSR` across all `M >= 1` (`VLLM_NEMOCHONK_FREE_BF16_LM_HEAD=1`, `VLLM_NEMOCHONK_CERT2_MAX_M=64`):** Reclaims the duplicate `0.92 GiB/rank` untied BF16 `lm_head.weight`.
5. **Adaptive `MTP-3` (`[[1, 4, 3], [5, 64, 2]]`)** with `2-bit` draft head (`VLLM_ML5_MTP_DRAFT_LMHEAD_BITS=2`).

---

## 2. Exact Commands & Pre-Flight Conditions

Every arm ran inside a single drained StarGate window (`drained == True` proven twice, `0` external TCP clients on `:8000`, `completed == 183` unchanged before and after every arm):

```bash
# Between every arm (B1 -> A -> B2):
./bin/spark cluster stop --remove --apply
# Cool all 3 Sparks < 53.0 C, detach exact commit on gx10-4417 / gx10-7000 / gx10-6a4e:
./bin/spark cluster start --replace --apply
# Verify active decode P0 clocks >= 1,400 MHz across all 3 ranks, cool < 54.0 C, then run:
./bin/spark bench --suite tp3-triangle --run-gates --label <arm-label>
```

| Arm | Commit | Pre-Boot Max Temp (`R0/R1/R2`) | Active Decode `P0` Clocks (`R0/R1/R2`) | Weight Load (`s`) | Boot Wall (`s`) | Pre-Bench `MemAvailable` (`R0/R1/R2` GiB) |
|---|---|---|---:|---:|---:|---:|
| **`0.1.1-boot1` (`B1`)** | `86d55dd` | `< 53.0 °C` (`45.3 / 43.5 / 43.8 °C` preflight) | `2,177 / 2,177 / 2,190 MHz` (`P0`) | **`71.68 s`** | **`139.1 s`** | **`6.59 / 7.38 / 7.85 GiB`** |
| **`0.1.0-ref` (`A`)** | `e9c2502` | `49.0 / 47.4 / 47.9 °C` | `2,184 / 2,171 / 2,190 MHz` (`P0`, `20.9–23.5 W`) | `396.22 s` | `460.7 s` | `4.22 / 5.40 / 5.71 GiB` |
| **`0.1.1-boot2` (`B2`)** | `86d55dd` | `52.8 / 49.0 / 49.8 °C` | `2,184 / 2,171 / 2,190 MHz` (`P0`, `22.4–25.1 W`) | **`71.82 s`** | **`138.3 s`** | **`6.48 / 7.34 / 7.81 GiB`** |

- **Cold weight load speedup:** `396.22 s -> 71.75 s` mean (**`5.52x` faster**, `0.19%` boot spread).
- **Unified-memory headroom gain:** Rank-0 `MemAvailable` `4.22 GiB -> 6.59 GiB` (**`+2.37 GiB/rank`**; live interactive session separately verified to `~525,000` context tokens / `49.5%` KV occupancy with `0` `memguard` triggers, curing `0.1.0`'s `389k`-context OOM).
- **Accuracy gates (`0.1.1-boot1`):** `tools/gate/toolcalls.py` **`128 / 130` (`98.5%`, `0` malformed)**; `32k` `tools/needle.py` **`5 / 5` found (`0` missed)** at `48.5 decode tok/s`.

---

## 3. Full Paired `tp3-triangle` Suite Results (All Cells Kept)

| Case | `c` | `0.1.0` Agg `tok/s` | `0.1.1` `B1 / B2` (`mean`) Agg `tok/s` | Agg Delta | Boot Spread | `0.1.0 -> 0.1.1` Stream Decode `tok/s` | `0.1.0 -> 0.1.1` TTFT (`ms`) | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `sampled_c1` (`T=1, min_p=0.005`) | 1 | `30.22` | `32.09 / 31.94` (`32.02`) | **`+5.94%`** | `0.47%` | `31.76 -> 33.73` (**`+6.19%`**, `0.50%` spread) | `852.6 -> 841.4` (`-1.31%`) | **`better`** |
| `ctx_128k` (`131k` prompt) | 1 | `3.13` | `3.21 / 3.22` (`3.21`) | **`+2.72%`** | `0.31%` | `29.26 -> 31.72` (**`+8.41%`**) | `72,988 -> 71,562` (**`-1.95%`**) | **`better`** |
| `ctx_32k` (`32k` prompt) | 1 | `9.91` | `10.05 / 9.97` (`10.01`) | **`+1.01%`** | `0.80%` | `31.99 -> 31.59` (`-1.23%`) | `17,860 -> 17,497` (**`-2.03%`**) | **`better`** |
| `prefill_8k` | 1 | `19.56` | `19.45 / 20.62` (`20.04`) | `+2.43%` | `5.84%` | `30.71 -> 31.66` (`+3.09%`) | `4,784 -> 4,718` (`-1.38%`) | `no-proven-change` |
| `decode_short` (`T=0` greedy) | 1 | `31.08` | `30.24 / 29.40` (`29.82`) | **`-4.05%`** | `2.82%` | `32.47 -> 31.16` (**`-4.03%`**) | `736.4 -> 773.8` (`+5.07%`) | **`worse`** *(reworked in `0.1.2`)* |
| `sampled_c4` | 4 | `80.04` | `65.42 / 65.19` (`65.31`) | **`-18.41%`** | `0.35%` | `23.59 -> 19.14` (`-18.86%`) | `3,511 -> 3,502` (`-0.23%`) | **`worse`** *(reworked in `0.1.2`)* |
| `sampled_c8` | 8 | `112.62` | `92.71 / 93.21` (`92.96`) | **`-17.46%`** | `0.54%` | `17.03 -> 13.73` (`-19.38%`) | `5,496 -> 5,523` (`+0.49%`) | **`worse`** *(reworked in `0.1.2`)* |
| `sampled_c16` | 16 | `149.23` | `119.56 / 118.92` (`119.24`) | **`-20.10%`** | `0.54%` | `11.33 -> 8.80` (`-22.33%`) | `8,810 -> 8,548` (`-2.97%`) | **`worse`** *(reworked in `0.1.2`)* |

### Speculative Decode Telemetry (`Prometheus /metrics` Delta Across Suite)
- **`0.1.0-ref` (`MTP-2`, `2-bit` draft head):** `2.1957` mean tokens/verify step (`59.79%` overall draft acceptance; `pos_0 = 71.63%`, `pos_1 = 47.95%`).
- **`0.1.1-boot2` (`MTP-3` for `batch <= 4` / `MTP-2` for `batch >= 5`, `2-bit` draft head):** `2.3968` mean tokens/verify step (`64.36%` overall draft acceptance; `pos_0 = 77.00%`, `pos_1 = 56.61%`, `pos_2 = 6.07%` aggregate across mixed `MTP-3`/`MTP-2` steps).

---

## 4. Root-Cause Diagnosis of Unfavorable Cells & Rework Decision (`-> 0.1.2`)

Per the Candidate Process drop/rework rule, **`0.1.1` is NOT frozen or promoted as-is** because `decode_short` (`-4.05%`) and `sampled_c4..c16` (`-17.5%..-20.1%`) regressed. Exact root causes identified from the receipts and kernel disassembly:

1. **`sampled_c4..c16` (`-17.5%..-20.1%`): `VLLM_NEMOCHONK_CERT2_MAX_M=64` strip loop + `.item()` host sync vs Tensor-Core `bf12_csr_gemv`:**
   - At `c = 4..16` with `MTP-2/3`, verify batch size is `M = 12..48`. `cert2_lmhead.cu` v1 tiled `BM = 4` without weight reuse across strips, reading `492 MiB` of INT8 weights `3..12` times (`1.48–5.90 GiB` DRAM reads!) plus a host-blocking `n_survivors.item()` sync and `MTP-3`'s 4th verify row at `c = 4` (`M = 16`).
   - By contrast, `b12x` Tensor-Core `bf12_csr_gemv` (`m16n8k16` MMA) reads the `738 MiB` `BF12` weights **once** across all `M = 8..48` rows simultaneously.
   - **Fix in `0.1.2`:** Rewrote `csrc/cert2_lmhead.cu` v2 with `128-bit int4` (`4x __dp4a`, `-56.9x` smem traffic, `-98.2%` atomics), lowered `VLLM_NEMOCHONK_CERT2_MAX_M="4"` (`c=1` `M=1..4` uses fast `CERT=2` v2; `M > 4` / `c >= 2` hands off directly to single-pass `b12x` Tensor-Core `bf12_csr_gemv`), and tightened adaptive MTP to `[[1, 2, 3], [3, 64, 2]]`.
2. **`decode_short` (`-4.05%`): `2-bit` MTP draft head quantization noise + `CERT=2` v1 scalar `BM=1` latency:**
   - Under `T=0` greedy verification, the `2-bit` quantized draft head proposes noisy `pos_1`/`pos_2` tokens while `CERT=2` v1 added `~1.8 ms` scalar screening overhead per step.
   - **Fix in `0.1.2`:** Upgraded `VLLM_ML5_MTP_DRAFT_LMHEAD_BITS` from `"2"` to `"3"` (`+0.13 GiB/rank`, well inside our `+2.37 GiB/rank` headroom), vectorized `CERT=2` v2 (`128-bit int4` + `4x __dp4a` + `__byte_perm` BF12 LUT), upgraded `zero_skip.cu` v2 (`n_valid` skip on rotated `2048`-col shards + `TR_PAIR=512` `uint2` loads), and added SM121 `cp.async.bulk.prefetch.L2` (`L2::evict_last`) trunk weight prefetching during RoCE `all_reduce` windows.
