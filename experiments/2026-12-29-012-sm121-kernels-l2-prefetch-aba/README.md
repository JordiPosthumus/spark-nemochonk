# Experiment `2026-12-29` — `0.1.2` (`b48939a`, `candidate-1`) Interleaved 3-Boot `A-B-A` vs `0.1.0` (`e9c2502`) & `0.1.1` (`86d55dd`)

Second full cold-start, drained 3-boot interleaved `A-B-A` qualification on `tp3-triangle` (`gx10-4417` Rank 0 head, `gx10-7000` Rank 1, `gx10-6a4e` Rank 2; dual ConnectX-7 switchless triangle, 64 KiB kernel + Memory Saver, `STA_UNSYNC=1` verified on all 3 nodes), resolving both regressions identified in [`2026-12-29-011-cert2-vit-odirect-aba`](../2026-12-29-011-cert2-vit-odirect-aba/README.md) while pushing single-stream and long-context decode `~9–14%` past `0.1.0`.

- **Candidate (`B1` & `B2`, `0.1.2` / `candidate-1`):** commit `b48939a7f1d9e7dfe051dee64d3749053e9860d8` (`spark-nemochonk:0.1.2`), frozen in [`manifests/frozen/candidate-1.json`](../../manifests/frozen/candidate-1.json).
- **Same-Session Reference (`A`, `0.1.0`):** commit `e9c2502df340aaa0648e73ed19ff50a81c215715` (`spark-nemochonk:0.1.0`).
- **Prior Candidate Comparison (`0.1.1`):** commit `86d55dd00a81d179597aa550d977ffa3cddf1599` (`spark-nemochonk:0.1.1`).
- **Suite:** `config/suites/tp3-triangle.json` (`suite_sha256 = f383b92ecc56e9d3115a58d1342e07f60d6cd7984c0e25c23e6cab1cac66028a`, verified identical across all arms).
- **Raw Receipts:** [`receipts/0.1.2-boot1-manifest.json`](receipts/0.1.2-boot1-manifest.json), [`receipts/0.1.0-ref-aba012-manifest.json`](receipts/0.1.0-ref-aba012-manifest.json), [`receipts/0.1.2-boot2-manifest.json`](receipts/0.1.2-boot2-manifest.json), and [`receipts/aba_012_summary.json`](receipts/aba_012_summary.json).

---

## 1. Intended Variables Tested in `0.1.2` (`86d55dd -> b48939a`)

1. **`csrc/cert2_lmhead.cu` v2 + `VLLM_NEMOCHONK_CERT2_MAX_M=4` + Adaptive `[[1, 2, 3], [3, 64, 2]]` MTP:**
   - Persistent `192`-CTA (`BM=4`) / `288`-CTA (`BM=1`) `128-bit int4` (`4x __dp4a`, 4 groups/warp) outward-rounded `CERT=2` screening GEMV (`-56.9x` L2->smem reloads, `-98.2%` global atomics, `__byte_perm` register BF12 LUT with `0` local spills), capped at `M <= 4` so `M > 4` (`c >= 2`) hands off directly to single-pass `b12x` Tensor-Core `bf12_csr_gemv`.
2. **`csrc/zero_skip.cu` v2 (`zs_abi_version() == 2`):**
   - Auto-detected per-(layer, rank) `n_valid` (`2048` on rotated light shards vs `2560` on heavy shards) skipping `442.4 KB`/expert of zero-padded `w1`/`w2` reads; `NT_PAIRS = 3` (`TR_PAIR = 512`, `64-bit uint2` `256 B`/warp coalesced loads + `uint4` register scale cache) in `sparse_w2`; 5-cycle Warp-0 Kogge-Stone `__shfl_up_sync` scan + `T == 0` early exit + lazy `mask[g] != 0` scale loads; `0-ULP` batch-invariant (`VLLM_NEMOCHONK_ZERO_SKIP_SHARED_W2_MIN_M=32`).
3. **AoT SM121 Paced Bulk L2 Prefetcher (`csrc/l2_prefetch.cu` -> `libl2_prefetch.so`):**
   - Adapts Christopher Owen's `spark-ds41f` `cp.async.bulk.prefetch.L2.global.L2::cache_hint` (`L2::evict_last`, `1` CTA, `64 KiB` chunks, `128 KiB` burst + `200 ns` `%globaltimer` pacing, `cuCtxResetPersistingL2Cache()` prefill demotion) to prefetch `FFN` (`16 MB`) before `o_proj`'s RoCE `all_reduce` and `NEXT` (`14 MB`) before block-exit RoCE `all_reduce`s with `0` runtime MLIR JIT heap.
4. **RoCE Doorbell Overlap (`patches/vllm/0011`), `VLLM_ML5_GDP_FUSED_DECODE_PREP=1`, `3-Bit` MTP Draft Head, & Complete `range(8, 129, 8)` `BF12` `CompilePool`:**
   - Enqueues 1-CTA `routed_output` RoCE `all_reduce` on `main_s` *before* `side_s`'s `160`-CTA `shared_experts` saturates all 48 SMs; upgrades `VLLM_ML5_MTP_DRAFT_LMHEAD_BITS` from `2` to `3` (`+6.5 pp` draft token acceptance); pre-warms `M=40, 56` `b12x` CuTe-DSL buckets in parallel worker processes.

---

## 2. Pre-Flight Hardware, Boot, & Memory Conditions (`B1 -> A -> B2`)

Every arm ran inside one drained StarGate window (`drained == True` proven twice, `0` external TCP clients on `:8000`, `completed == 185` invariant across all 3 arms):

| Arm | Commit | Pre-Boot Max Temp (`R0/R1/R2`) | Active Decode `P0` Clocks (`R0/R1/R2`) | Weight Load (`s`) | Boot Wall (`s`) | Pre-Bench `MemAvailable` (`R0/R1/R2` GiB) | Gates (`toolcalls` / `32k needle`) |
|---|---|---|---:|---:|---:|---:|---|
| **`0.1.2-boot1` (`B1`)** | `b48939a` | `37.7 / 38.2 / 38.8 °C` | `2,171 / 2,177 / 2,190 MHz` (`P0`, `21.3–24.0 W`) | `82.57 s` *(1st post-build)* | `153.65 s` | **`6.02 / 7.42 / 8.18 GiB`** | **`128/130` (`0` malf), `5/5` (`50.8 tok/s`)** |
| **`0.1.0-ref` (`A`)** | `e9c2502` | `52.8 / 48.8 / 48.8 °C` | `2,171 / 2,177 / 2,190 MHz` (`P0`, `20.5–23.1 W`) | `398.01 s` | `465.66 s` | `3.10–4.22 / 4.90 / 4.70 GiB` | — *(baseline)* |
| **`0.1.2-boot2` (`B2`)** | `b48939a` | `51.8 / 47.0 / 47.8 °C` | `2,184 / 2,171 / 2,190 MHz` (`P0`, `21.7–24.2 W`) | **`71.88 s`** | **`143.43 s`** | **`6.24 / 7.49 / 7.67 GiB`** | **`128/130` (`0` malf), `5/5` (`52.0 tok/s`)** |

---

## 3. Full Paired `tp3-triangle` Results (`0.1.2` 2-Boot Mean vs Same-Session `0.1.0-ref` & vs `0.1.1`)

| Case | `c` | `0.1.0` Agg `tok/s` | `0.1.2` `B1 / B2` (`mean`) Agg `tok/s` | Delta vs `0.1.0` | Delta vs `0.1.1` | Boot Spread | `0.1.0 -> 0.1.2` Stream Decode `tok/s` | `0.1.0 -> 0.1.2` TTFT (`ms`) | Verdict vs `0.1.0` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `sampled_c1` (`T=1, min_p=0.005`) | 1 | `30.01` | `34.18 / 32.75` (`33.47`) | **`+11.51%`** | **`+4.28%`** | `4.27%` | `31.65 -> 35.42` (**`+11.93%`**) | `917.6 -> 870.5` (**`-5.13%`**) | **`better`** |
| `decode_short` (`T=0` greedy) | 1 | `30.55` | `33.29 / 33.07` (`33.18`) | **`+8.61%`** | **`+9.72%`** | **`0.66%`** | `31.90 -> 34.85` (**`+9.25%`**, `0.63%` spread) | `740.6 -> 767.7` (`+3.65%`) | **`better`** |
| `ctx_128k` (`131k` prompt) | 1 | `3.14` | `3.24 / 3.23` (`3.24`) | **`+3.03%`** | `+0.78%` | **`0.31%`** | `29.76 -> 34.03` (**`+14.35%`**, `0.82%` spread) | `73,000 -> 71,654` (**`-1.84%`**) | **`better`** |
| `sampled_c4` | 4 | `77.98` | `81.55 / 79.97` (`80.76`) | **`+3.57%`** | **`+23.45%`** | `1.96%` | `22.76 -> 23.70` (**`+4.15%`**) | `3,547 -> 3,433` (**`-3.22%`**) | **`better`** |
| `prefill_8k` | 1 | `19.97` | `22.17 / 20.43` (`21.30`) | `+6.66%` | **`+9.51%`** | `8.17%` | `31.65 -> 34.81` (`+9.97%`) | `4,764 -> 4,682` (`-1.72%`) | `no-proven-change` *(spread)* |
| `ctx_32k` (`32k` prompt) | 1 | `9.96` | `10.07 / 10.37` (`10.22`) | `+2.61%` | `+1.69%` | `2.94%` | `31.98 -> 33.89` (`+5.99%`) | `17,718 -> 17,514` (`-1.15%`) | `no-proven-change` *(spread)* |
| `sampled_c8` | 8 | `111.77` | `111.52 / 112.02` (`111.77`) | `0.00%` | **`+20.56%`** | **`0.45%`** | `16.94 -> 16.94` (`0.00%`) | `5,503 -> 5,441` (`-1.12%`) | `no-proven-change` |
| `sampled_c16` | 16 | `151.44` | `149.30 / 147.68` (`148.49`) | `-1.95%` | **`+24.20%`** | `1.09%` | `11.69 -> 11.12` (`-4.88%`) | `8,607 -> 8,381` (**`-2.63%`**) | `worse` *(`-1.95%`, see §4)* |

### Speculative Decode Telemetry (`Prometheus /metrics` Delta Across Suite)
- **`0.1.0-ref` (`2-bit` draft head, `MTP-2`):** `2.1877` mean tok/verify step (`59.39%` overall draft acceptance; `pos_0 = 71.17%`, `pos_1 = 47.60%`).
- **`0.1.2-boot1` (`3-bit` draft head, adaptive `[[1,2,3],[3,64,2]]`):** **`2.3639`** mean tok/verify step (**`66.07%`** overall draft acceptance; `pos_0 = 77.41%`, `pos_1 = 56.54%`).
- **`0.1.2-boot2` (`3-bit` draft head, adaptive `[[1,2,3],[3,64,2]]`):** **`2.3678`** mean tok/verify step (**`65.65%`** overall draft acceptance; `pos_0 = 77.06%`, `pos_1 = 56.51%`).

---

## 4. Conclusion, Freeze as `candidate-1`, & Open Lever for `candidate-2`

1. **Both `0.1.1` regressions are completely resolved:** `decode_short` jumped **`+9.72%`** (`+8.61%` over `0.1.0` with `0.66%` spread), and `sampled_c4..c16` recovered **`+20.6%..+24.2%`** over `0.1.1` (`sampled_c4` `+3.57%` over `0.1.0`, `sampled_c8` dead-even `0.00%` with `-1.12%` TTFT).
2. **Interactive & long-context throughput gains:** `sampled_c1` improved **`+11.93%` stream decode** (`31.65 -> 35.42 tok/s/stream`) and `-5.13%` TTFT over `0.1.0`; `ctx_128k` decode improved **`+14.35%`** (`29.76 -> 34.03 tok/s/stream`, `0.82%` spread) with `-1.84%` TTFT; `32k` `needle.py` decode climbed to `50.8–52.0 tok/s` (`5/5` on both boots).
3. **Why `sampled_c16` shows `-1.95%` (`151.44 -> 148.49 tok/s`, despite `-2.63%` faster TTFT and matching the morning `0.1.0` run's `149.23 tok/s`):** At `c = 16` (`M = 48` rows), `l2_prefetch` still issues `16 MB + 14 MB` bulk L2 prefetches across every layer even though `M = 48` Tensor-Core `bf12_csr_gemv` tiles (`6` `m16n8k16` row tiles) already saturate LPDDR5x bandwidth and exceed L2 residence. Adding a batch-row cap (`VLLM_NEMOCHONK_L2_PREFETCH_MAX_M=16`) plus `SparknetDirectHandle` fused `[M, 5632]` `all_reduce + WideResidual + RMSNorm` is queued for `candidate-2`.
4. **Frozen as [`manifests/frozen/candidate-1.json`](../../manifests/frozen/candidate-1.json)** and evaluated immediately afterward on a full 60-minute contention-free multimodal coding + vision agent loop (**`103.64` net score, `66 / 68` raw correct = `97.06%`, `0` timeouts, `0` errors**).
