# Qualification & Measurement Methodology

Every speed, memory, or quality claim on DGX Spark hardware must follow a strict qualification gate modeled on Christopher Owen's `spark-ds41f` methodology:

## 1. Pre-Flight Gate (`bin/spark bench`)

`bin/spark bench` enforces three mandatory pre-flight checks before issuing the first request:

1. **Repository, Display Manager, & OCI Provenance Integrity:** `bin/spark bench` runs `offline_problems` validation, verifies on every node that `gdm3` is `masked` (no hidden DRM/scanout unified-RAM allocations) and that the running container's OCI source labels match `expected_labels`.
2. **Thermal Cold-Start (`< 55 °C`):** Every node in the shape must report its hottest thermal zone below `55.0 °C` before benchmarking begins so board heat soak from an earlier run never distorts A/B comparisons.
3. **Drained Engine (`0` External Traffic, Proven Twice):** `/metrics` (`vllm:num_requests_running` and `vllm:num_requests_waiting`) is polled twice across a `1.5s` window and must read `0`, and `ss` on the head node confirms zero established non-loopback external TCP clients on `:8000`. There is no flag to bypass pre-flight refusal.

## 2. Accuracy & Losslessness Verification (`tools/gate` & `tools/needle.py`)

Because `spark-nemochonk` enforces **zero target-model weight re-quantization**:

- **Load-time Bitwise Verification (`VLLM_NEMOCHONK_BF12_VERIFY=1`):** Every `BF12+CSR`-packed BF16 trunk tensor (`228` projections) is unpacked on load and compared bitwise (`torch.equal` on `int16`) against the original checkpoint BF16 tensor; startup aborts on a 1-bit mismatch.
- **`tools/gate/` (`capture.py`, `compare.py`, `decode.py`, `toolcalls.py`, `coding.py`):** Evaluates teacher-forced and greedy decode log-probability perplexity bootstrap confidence intervals, 130 structured tool-calling cases, and 120 sandboxed coding problems against the live endpoint (`python3 tools/gate/selftest.py` verifies all gates offline).
- **`tools/needle.py`:** Verifies 5-depth long-context Sparse MQA + Lightning Indexer retrieval up to `1,048,576` tokens.

## 3. A-B-A Interleaved Comparisons

When evaluating a kernel or collective change (`A` = baseline, `B` = candidate), run interleaved `A -> B -> A` passes after cooling below `55 °C` between container restarts so any thermal or clock drift is visible in the two `A` anchors.
