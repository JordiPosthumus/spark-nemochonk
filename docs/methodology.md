# Qualification & Measurement Methodology

Every speed, memory, or quality claim on DGX Spark hardware must follow a strict qualification gate modeled on Christopher Owen's `spark-ds41f` and `Sonar` methodology (see [`docs/candidate-process.md`](candidate-process.md) for the end-to-end Candidate Process):

## 1. Pre-Flight Gate (`bin/spark bench` & `bin/spark doctor --live`)

`bin/spark bench` enforces four mandatory pre-flight checks before issuing the first request:

1. **Repository, Display Manager, & OCI Provenance Integrity:** `bin/spark bench` runs `offline_problems` validation, verifies on every node that `gdm3` is `masked` (no hidden DRM/scanout unified-RAM allocations) and that the running container's OCI source labels match `expected_labels`.
2. **GB10 Embedded Controller Clock-Latch Guard (`STA_UNSYNC=1` & `>= 1,400 MHz`):** `doctor --live` and `bench` verify `adjtimex` reports `STA_UNSYNC` (`sudo ./scripts/configure-time-sync` disables periodic kernel `CONFIG_RTC_SYSTOHC` `rtc-efi` writes that can collide with GB10 EC thermal/fan traffic) and refuse any rank whose GPU clock is latched below `1,400 MHz` under active load (`P0` decode boost is `~2,170–2,190 MHz`).
3. **Thermal Cold-Start (`< 55 °C`):** Every node in the shape must report its hottest thermal zone below `55.0 °C` (`< 53.0 °C` for pre-boot `A-B-A` arms) before benchmarking begins so board heat soak from an earlier run never distorts comparisons.
4. **Drained Engine (`0` External Traffic, Proven Twice):** `/metrics` (`vllm:num_requests_running` and `vllm:num_requests_waiting`) is polled twice across a `1.5s+` window and must read `0`, and `ss` on the head node confirms zero established non-loopback external TCP clients on `:8000`. There is no flag to bypass pre-flight refusal.

## 2. Accuracy & Losslessness Verification (`tools/gate` & `tools/needle.py`)

Because `spark-nemochonk` enforces **zero target-model weight re-quantization (`0-ULP`)**:

- **Offline `0-ULP` Kernel & Geometry Equivalence (`pytest tests/`):** Every custom SM121 CUDA kernel (`csrc/cert2_lmhead.cu`, `csrc/zero_skip.cu`, `csrc/l2_prefetch.cu`) and uneven-`TP=3` padding / water-filling permutation is verified bit-for-bit (`0-ULP`) against FP32/BF16 reference math before building an OCI image.
- **Load-time Bitwise Verification (`VLLM_NEMOCHONK_BF12_VERIFY=1`):** Every `BF12+CSR`-packed BF16 trunk tensor (`228` projections) and `ParallelLMHead` shard is unpacked on load and compared bitwise (`torch.equal` on `int16`) against the original checkpoint BF16 tensor; startup aborts on a 1-bit mismatch.
- **`tools/gate/` (`capture.py`, `compare.py`, `decode.py`, `toolcalls.py`, `coding.py`):** Evaluates teacher-forced and greedy decode log-probability perplexity bootstrap confidence intervals, 130 structured tool-calling cases, and 120 sandboxed coding problems against the live endpoint (`python3 tools/gate/selftest.py` verifies all gates offline).
- **`tools/needle.py`:** Verifies 5-depth long-context Sparse MQA + Lightning Indexer retrieval up to `1,048,576` tokens.

## 3. Two-Boot Candidate Confidence Intervals & Interleaved `A-B-A`

- **Immutable Reference Runs:** Once a baseline release is recorded on an immutable suite (`suite_sha256` verified) under `manifests/benchmarks/`, its numbers are never rewritten.
- **Two Candidate Cold Boots (`boot1`, `boot2`):** Every candidate is measured across two full container cold boots so boot-to-boot spread is explicitly bounded; a metric counts as `better` or `worse` only when the signed delta exceeds `max(boot_spread_pct, 1.0%)`.
- **Same-Session Interleaved `A-B-A` (`cand-boot1 -> ref -> cand-boot2`):** When qualifying a new kernel stack or resolving a delta near the noise floor, interleave the reference build between the two candidate cold boots in a single drained window (cooling `< 53 °C` before every boot) to eliminate ambient or session-to-session drift.
