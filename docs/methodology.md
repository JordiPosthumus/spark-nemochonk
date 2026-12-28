# Qualification & Measurement Methodology

Every speed, memory, or quality claim on DGX Spark hardware must follow a strict qualification gate modeled on Christopher Owen's `spark-ds41f` methodology:

## 1. Pre-Flight Gate (`bin/spark bench`)

`bin/spark bench` enforces three mandatory pre-flight checks before issuing the first request:

1. **Repository & Topology Integrity:** `bin/spark doctor` validates `config/cluster.json`, `upstreams.lock.json`, `SHA256SUMS`, and `sparknet.topology` RDMA subnet mappings.
2. **Thermal Cold-Start (`< 55 °C`):** Every node in the shape must report its hottest thermal zone below `55.0 °C` before benchmarking begins so board heat soak from an earlier run never distorts A/B comparisons.
3. **Drained Engine (`0` External Traffic):** `/metrics` (`vllm:num_requests_running` and `vllm:num_requests_waiting`) is polled twice across a `1.5s` window and must read `0`. Never benchmark a cluster carrying background proxy traffic.

## 2. Accuracy & Losslessness Verification (`tools/gate`)

Because `spark-nemochonk` enforces **zero target-model weight re-quantization**:

- **Load-time Bitwise Verification (`VLLM_NEMOCHONK_BF12_VERIFY=1`):** Every `BF12+CSR`-packed BF16 trunk and `lm_head` tensor is unpacked on load and compared bitwise (`torch.equal` on `int16`) against the original checkpoint BF16 tensor; startup aborts on a 1-bit mismatch.
- **`tools/gate/check.py`:** Evaluates log-probability perplexity bootstrap confidence intervals, 130 structured tool-calling cases, and 120 coding problems against the live `/v1` endpoint.
- **`tools/needle.py`:** Verifies long-context Sparse MQA + Lightning Indexer retrieval up to `1,048,576` tokens.

## 3. A-B-A Interleaved Comparisons

When evaluating a kernel or collective change (`A` = baseline, `B` = candidate), run interleaved `A -> B -> A` passes after cooling below `55 °C` between container restarts so any thermal or clock drift is visible in the two `A` anchors.
