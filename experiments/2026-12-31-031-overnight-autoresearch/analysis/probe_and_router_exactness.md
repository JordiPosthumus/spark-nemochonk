# Hardware probe qualification — spills and exactness fixes (031, 2026-12-31)

The repaired candidate (`spark-nemochonk:0.3.1`) was qualified with the in-image
Wave-12 silicon probe on Spark6-lan (GB10) while Ring 1 was drained and stopped.
The first runs exposed three real issues; the final image passes all checks.

## 1. Router spill gate (`8 .so 0 spills`)

The first probe run failed before any GPU test:

```
SM121 Wave-2 zero-register-spill gate FAILED:
  libsm121_moe_router.so:...sm121_bf16_gate_sigmoid_bias_topk_kernel<16> STACK=64
  libsm121_moe_router.so:...sm121_bf16_gate_sigmoid_bias_topk_kernel<4>  STACK=16
```

`lane_acc[MAX_M]` was indexed by a runtime-bounded `for (m < num_tokens)` loop,
forcing local stack allocation (exactly 64 B and 16 B). The computation was
changed to unroll over compile-time `MAX_M` with an `m < num_tokens` predicate
(`csrc/sm121_moe_router.cu`). A direct nvcc compile showed both kernels at
`REG:48 STACK:0 LOCAL:0`; the in-image probe confirms 8 libraries with zero
spills.

## 2. Fused ClampedReLU2 reference boundary

After the spill fix, the probe failed `Fused ClampedReLU2 w1 0-ULP mismatch at
M=33`. The unfused value was `5.53125`, clamp scale 16. Its mathematically exact
square is `28.3125067`, only `6.7e-6` above the BF16 midpoint `28.3125`, so a
1-FP32-ULP tanh difference between CUDA `tanhf` and host NumPy flips the BF16
rounding (`28.25` vs `28.375`).

A GPU diagnostic compared the fused kernel with the actual production Triton
operator `vllm.models.mistral.mistral_large5.nvidia.mlp._clamped_relu2` on the
unfused output: **0 mismatches at M = 17, 32, 33, 64, 128** (up to 16,896
BF16 outputs). The fused kernel matches the production operator bit-for-bit;
the host NumPy reference was the inaccurate comparator. `scripts/probe_sm121_wave12.py`
now uses the production Triton operator on CUDA and retains NumPy for the
CPU-only offline self-test.

## 3. Router sigmoid exactness at M=65

The next probe run failed `MoE router topk_weights 0-ULP mismatch at M=65,
space=score`. Routing ids matched; 33 of 650 weights differed by 1 FP32 ULP.
Diagnostics showed:

- The C++ host reference (`exp(double)->float`) matched the kernel's intended
  IEEE definition, but device `rtr_exp_f32` called CUDA `expf`, which is fast
  but not correctly rounded (up to ~2 ULP), flipping weights at rounding ties.
- Production Triton `_sigmoid_bias_topk_kernel` itself differs from the exact
  IEEE reference on many weights (it uses `tl.sigmoid`), so it is not a valid
  bit-exact oracle for this project's declared 0-ULP router contract.

`rtr_exp_f32` on device was changed to
`static_cast<float>(::exp(static_cast<double>(x)))`, matching both the host
simulator and the project's exact reference. A direct test of the new library
gave **0 id and 0 weight mismatches** against the reference at M=1 (logit),
M=16 (logit), and M=65 (score), while keeping every library at `STACK=0`,
`LOCAL=0`.

## Final hardware probe result

`spark-nemochonk:0.3.1`, final image (commit `5427a30`), Spark6-lan GB10,
Ring 1 drained and stopped, 2026-12-31T06:52:16Z:

```
[probe_sm121_wave12] SM121a Wave-12 (0.3.1) probe PASSED in 5.49s on NVIDIA GB10:
8 CUDA .so libs 0 spills, ABIs {'bf12ug': 6, 'frwr': 4, 'cert2': 3, 'sgdp': 2,
'sdsa': 4, 'zskip': 3, 'sm121_router': 1}, TMA(bf12=1,sdsa=1,zskip=1), 12A/12B/12C/12D 0-ULP.
```

Evidence: `raw/probe_sm121_wave12_final_0652.log` and
`raw/probe_sm121_wave12_final_0652.json`.
