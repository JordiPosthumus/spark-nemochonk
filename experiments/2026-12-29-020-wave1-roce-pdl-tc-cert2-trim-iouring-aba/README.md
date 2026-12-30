# Experiment `2026-12-29` — `0.2.0` (`c3bca75`, Wave-1 Consolidated) Interleaved 3-Boot `A-B-A` vs `0.1.2` (`fe74a61`, `candidate-1`) & `0.1.0` (`e9c2502`)

Third cold-start, drained 3-boot interleaved `A-B-A` qualification on `tp3-triangle` (`gx10-4417` Rank 0 head, `gx10-7000` Rank 1, `gx10-6a4e` Rank 2; switchless dual ConnectX-7 triangle, 64 KiB kernel + Memory Saver, `STA_UNSYNC=1` verified across all 3 ranks), evaluating Consolidated Wave 1 (`0.2.0` @ `c3bca75306b5d39361e67bb9e93039d55f8673fc`).

- **Candidate (`B1` & `B2`, `0.2.0`):** commit `c3bca75306b5d39361e67bb9e93039d55f8673fc` (`spark-nemochonk:0.2.0`).
- **Same-Session Reference (`A`, `0.1.2` / `candidate-1`):** commit `fe74a61` (`spark-nemochonk:0.1.2`, frozen in [`manifests/frozen/candidate-1.json`](../../manifests/frozen/candidate-1.json)).
- **Suite:** `config/suites/tp3-triangle.json` (`suite_sha256 = f383b92ecc56e9d3115a58d1342e07f60d6cd7984c0e25c23e6cab1cac66028a`, verified identical across all 3 arms).
- **Raw Receipts:** [`receipts/probe_020_sm121.json`](receipts/probe_020_sm121.json), [`receipts/0.2.0-boot1-manifest.json`](receipts/0.2.0-boot1-manifest.json), [`receipts/0.1.2-ref-aba020-manifest.json`](receipts/0.1.2-ref-aba020-manifest.json), [`receipts/0.2.0-boot2-manifest.json`](receipts/0.2.0-boot2-manifest.json), and [`receipts/aba_020_summary.json`](receipts/aba_020_summary.json).

---

## 1. Variables Tested & Upstream Attribution

Adapted onto native lossless `mistralai/NemoChonk-Flash-422B-A24B-Preview` with upfront attribution to **Christopher Owen** ([`christopherowen/spark-ds41f`](https://github.com/christopherowen/spark-ds41f) & [`christopherowen/dgx-spark-networking`](https://github.com/christopherowen/dgx-spark-networking)):

1. **92-Exit SM121 PDL Coherent `ld.global` Fused RoCE `all_reduce` + `WideResidual` + Dual `RMSNorm`** (`csrc/fused_roce_wideresidual.cu`, credit: `spark-ds41f` `e62f4e427`, `e69e1893d`; **`19.65 µs`** @ `M=1` in `probe_020_sm121.json`, `0` register spills, `0-ULP` across 100 CUDAGraph replays).
2. **Unified `M = 1..64` `CERT=2` (`1..4` SIMT `__dp4a` + `5..64` Tensor-Core `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` with `<16, 64>` `100%` SMEM carveout = 3 CTAs/SM) + Philox4x32-10 Coupled Gumbel-Max + Packet `argmax`** (`csrc/cert2_lmhead.cu`, credit: `spark-ds41f` `408d19a23`, `32151eb3c`, `03e2d903d`, `aec4f0959`; **`2.49 ms`** @ `M=1`, **`1.0` mean survivor** across `M=1..64`).
3. **Load-Time `trim_padded_moe()` (`N = 2560 → 2048` on light shards, `-11.94%` `zero_skip` latency) + SparkNet `0006..0013` `LockedHostMemory` `mlock` + `256`-Row Chunked `prompt_logprobs`** (credit: `spark-ds41f` `408d19a23`, `8a04d7281`, `sparknet` `0006..0016`).
4. **TP-Shard-Only `O_DIRECT + io_uring` `mlock` Bounce-Ring Loader (`DirectShardSession`) + Post-Warmup UMA Reclamation** (`csrc/direct_pread.c`, `direct_io.py`, credit: `spark-ds41f` `29250b971`, `98b8f24ce`, `8f0bbfe85`; **`53.6–68.3 s`** 3-node model load, **`133.1 s`** wall boot, `6.89–8.35 GiB` `MemAvailable`).
5. **Experimental Toggles Tested in `0.2.0` (Isolated by Telemetry Below):**
   - `VLLM_NEMOCHONK_EARNED_DRAFT_DEPTH=1` (`short=2 -> long=3`, `streak=2`),
   - `VLLM_NEMOCHONK_L2_PREFETCH_WO_MB=8` (alongside `FFN=16 MB`, `NEXT=14 MB`, `MAX_TOKENS=16`).

---

## 2. Full Paired `tp3-triangle` Results (`0.2.0` 2-Boot Mean vs Same-Session `0.1.2-ref` & vs `0.1.0`)

All 3 arms ran inside a single drained StarGate window (`drained == True` proven twice, `0` external `:8000` TCP connections, `completed == 363` invariant across all 3 arms; `toolcalls.py` `returncode=0` and `needle.py` `5/5` on both `0.2.0` cold boots):

| Case | `c` | `0.1.2-ref` Agg `tok/s` | `0.2.0` `B1 / B2` (`mean`) Agg `tok/s` | Delta vs `0.1.2` | Delta vs `0.1.0` | Boot Spread | `0.1.2 -> 0.2.0` Stream Decode `tok/s` | `0.1.2 -> 0.2.0` TTFT (`ms`) | Verdict vs `0.1.2` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`sampled_c16`** | **16** | `147.60` | **`154.22 / 156.37` (`155.30`)** | **`+5.21%`** | **`+2.55%`** | `1.38%` | `11.06 -> 11.80` (**`+6.69%`**) | `8,410 -> 8,395` (`-0.17%`) | **`better`** *(new record)* |
| **`sampled_c8`** | **8** | `111.81` | **`113.95 / 114.51` (`114.23`)** | **`+2.16%`** | **`+2.20%`** | **`0.49%`** | `16.79 -> 17.23` (**`+2.59%`**) | `5,460 -> 5,478` (`+0.32%`) | **`better`** *(new record)* |
| **`prefill_8k`** | **1** | `19.51` | **`20.39 / 20.18` (`20.29`)** | **`+3.97%`** | **`+1.58%`** | `1.04%` | `30.59 -> 32.42` (**`+6.00%`**) | `4,782 -> 4,754` (`-0.59%`) | **`better`** |
| `sampled_c4` | 4 | `80.17` | `80.33 / 80.94` (`80.63`) | `+0.58%` | **`+3.40%`** | `0.76%` | `23.73 -> 23.50` (`-0.97%`) | `3,480 -> 3,444` (**`-1.06%`**) | `no-proven-change` |
| `sampled_c1` | 1 | `32.84` | `30.14 / 32.50` (`31.32`) | `-4.63%` | `+4.37%` | `7.54%` | `34.82 -> 33.02` (`-5.18%`) | `915.6 -> 869.4` (**`-5.04%`**) | `no-proven-change` *(spread)* |
| `ctx_128k` | 1 | `3.22` | `3.21 / 3.19` (`3.20`) | `-0.62%` | **`+1.91%`** | `0.63%` | `33.65 -> 31.02` (`-7.83%`) | `71,948 -> 71,740` (`-0.29%`) | `no-proven-change` |
| `decode_short` (`T=0`) | 1 | `31.50` | `31.07 / 31.11` (`31.09`) | `-1.30%` | **`+1.77%`** | **`0.13%`** | `32.98 -> 32.54` (`-1.33%`) | `757.2 -> 760.6` (`+0.45%`) | `worse` *(`-1.30%`, see §3)* |
| `ctx_32k` | 1 | `10.33` | `10.12 / 10.07` (`10.09`) | `-2.27%` | **`+1.36%`** | `0.50%` | `35.25 -> 32.26` (`-8.48%`) | `17,553 -> 17,450` (`-0.59%`) | `worse` *(`-2.27%`, see §3)* |

---

## 3. Root-Cause Telemetry & Action Taken for `0.2.3` (`candidate-2`)

1. **Multi-Stream Ceiling Broken (`c=8..16`):** Tensor-Core INT8 `CERT=2` (`M=5..64`) + Coupled Gumbel-Max + `VLLM_NEMOCHONK_L2_PREFETCH_MAX_TOKENS=16` + PDL fused RoCE `WideResidual` completely eliminated the `0.1.2` `c=16` regression and set all-time `tp3-triangle` highs at `c=16` (**`156.37 tok/s`**, `+6.69%` stream decode) and `c=8` (**`114.51 tok/s`**, `+2.59%` stream decode).
2. **Exact Cause #1 of `-1.30%` `decode_short` (`c=1`): `VLLM_NEMOCHONK_EARNED_DRAFT_DEPTH=1` Starved `pos_2` Down to `0.49%`!**
   - Prometheus speculative telemetry (`aba_020_summary.json`) showed `0.2.0` offered only **`2.0167` drafts/step** (`pos_0 = 77.20%`, `pos_1 = 56.39%`, **`pos_2 = 0.49%`**!), whereas `0.1.2`'s static `[[1, 2, 3], [3, 64, 2]]` schedule always rolled `3` MTP steps at `c=1..2`. Because NemoChonk has a single uncalibrated self-rolling MTP block (`0.772 * 0.564 = 43.5%` 2-token streak probability, resetting on every rejection), `streak=2` disabled the 3rd draft token `95%` of the time at `c=1`, hiding `~8–10%` per-step kernel speedup behind `-0.20` fewer accepted tokens/step!
3. **Exact Cause #2 of `-8.48%` `ctx_32k` Decode: `VLLM_NEMOCHONK_L2_PREFETCH_WO_MB=8` Contended with Attention KV/State Reads!**
   - Unlike `FFN` (`16 MB`) and `NEXT` (`14 MB`) — which run inside idle `~42 µs` RoCE `all_reduce` network windows when LPDDR5x bandwidth is free — `WO` (`8 MB`) fires immediately after `wqkv_gate` / `qkv_proj` while `MistralGDPAttention` and `32k..128k` `LightningIndexer` / `SparseMQA` saturate LPDDR5x and need the `24 MiB` L2 cache for KV tiles.
4. **Disposition:** Per Candidate Process discipline, `0.1.2` (`fe74a61`, `candidate-1`) was automatically restored when `decode_short` measured `-1.30%`, full receipts are preserved here, and both env toggles (`VLLM_NEMOCHONK_EARNED_DRAFT_DEPTH="0"` + `VLLM_NEMOCHONK_L2_PREFETCH_WO_MB="0"`) are applied directly in Consolidated `0.2.3` (`59a75e1`) alongside the `40`-layer `wqkv_gate` `BF12+CSR` packing fix and SM121 `BF12` GEMV/TC-GEMM/GDP/DSA engine.
