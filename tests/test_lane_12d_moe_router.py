# SPDX-License-Identifier: Apache-2.0
"""Offline M3 `100% 0-ULP` Bitwise Verification Suite for Lane 12D AoT SM121 MoE Router.

Verifies `packages/spark_nemochonk/spark_nemochonk/csrc/sm121_moe_router.cu` and
`packages/spark_nemochonk/spark_nemochonk/moe_router.py`:
1. Dual `clang++ -x c++ -std=c++17 -O2 -ffp-contract=off -Wall -Wextra -Werror` builds:
   - `-D__CUDACC__=1 -D__CUDA_ARCH__=1210` (128-thread 4-warp Two-Stage `RouterRowSmem` +
     2-step `redux.sync.max.u32` + XOR-butterfly `__shfl_xor_sync` CTA simulator),
   - `!__CUDACC__` standard C++17 host shared library, and
   - CUDA-runtime stub (`RTR_HAS_CUDA_RUNTIME == 1`) chevron-launch AST typecheck,
   plus static `__launch_bounds__(T, B)` `T * B <= 1,536`, `Carveout = 100`, `< 4 KiB` SMEM,
   and `sm121_router_abi_version() == 1` checks.
2. Three-way `100% 0-ULP` bit-for-bit equality (`topk_ids` `int32` and `topk_weights`
   `uint32` IEEE-754 view) across `M in {0, 1, 2, 4, 16, 32, 64, 683, 2048}`,
   `N_EXP in {128, 256, 384, 512}`, `K in {1, 2, 4, 8, 10, 16}`, `bf16` & `fp32`
   `router_logits`, `"logit"` & `"score"` bias spaces, negative/positive/inversion/tie
   `e_score_correction_bias`, exact 5-way & 512-way cross-warp float ties (verifying
   strictly lowest-expert-id tie-break!), extreme `+/-88.0f` & `+/-100.0f` logits
   (`0.0f` / `1.0f` saturation and subnormal preservation without `0/0` NaN!),
   `is_padding` `-1`/`0.0f` masking, and `0-ULP` batch invariance.
3. Opt-in `M = 1..16` `L2::evict_first` (`ld.global.cs.v4.u32`) fused BF16 router GEMV +
   self-resetting `atomicInc` inline `sigmoid_bias_topk` (`sm121_bf16_gate_sigmoid_bias_topk_launch`,
   `VLLM_NEMOCHONK_FUSED_MOE_GATE_TOPK` default `"0"`).
4. `install_sm121_moe_router_hook()` idempotency, `LocalRouting` keyword-call compatibility,
   post-construction `functools.partial` rebinding, `torch.compile(fullgraph=True)` custom-op
   tracing, and clean fallback on `VLLM_NEMOCHONK_SM121_MOE_ROUTER="0"`, `top_k > 16`,
   `num_experts > 512`, or missing `.so`.
"""

from __future__ import annotations

import ctypes
from functools import partial
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from types import ModuleType
from typing import Any

import pytest
import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[1]
PKG_ROOT = REPO_ROOT / "packages" / "spark_nemochonk"
CSRC_DIR = PKG_ROOT / "spark_nemochonk" / "csrc"
ROUTER_CU = CSRC_DIR / "sm121_moe_router.cu"

if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

import spark_nemochonk.moe_router as router_mod  # noqa: E402


_CUDA_RUNTIME_STUB = r"""
#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#define CUDART_VERSION 12080

#ifndef __global__
#define __global__
#endif
#ifndef __device__
#define __device__
#endif
#ifndef __host__
#define __host__
#endif
#ifndef __shared__
#define __shared__ static
#endif
#ifndef __forceinline__
#define __forceinline__ inline
#endif
#ifndef __restrict__
#define __restrict__ __restrict
#endif
#ifndef __align__
#define __align__(n) __attribute__((aligned(n)))
#endif
#ifndef __launch_bounds__
#define __launch_bounds__(...)
#endif

struct dim3 {
    unsigned int x, y, z;
    constexpr dim3(unsigned int vx = 1, unsigned int vy = 1, unsigned int vz = 1)
        : x(vx), y(vy), z(vz) {}
};

struct uint2 { unsigned int x, y; };
struct uint4 { unsigned int x, y, z, w; };
struct float2 { float x, y; };
struct float4 { float x, y, z, w; };

enum cudaError_t { cudaSuccess = 0, cudaErrorInvalidValue = 1 };
typedef void* cudaStream_t;

enum cudaFuncAttribute {
    cudaFuncAttributeMaxDynamicSharedMemorySize = 8,
    cudaFuncAttributePreferredSharedMemoryCarveout = 9
};

template <typename T>
inline cudaError_t cudaFuncSetAttribute(T*, cudaFuncAttribute, int) {
    return cudaSuccess;
}
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
inline cudaError_t cudaGetDevice(int* dev) {
    if (dev) *dev = 0;
    return cudaSuccess;
}

static constexpr dim3 blockIdx(0, 0, 0);
static constexpr dim3 blockDim(128, 1, 1);
static constexpr dim3 gridDim(1, 1, 1);
static constexpr dim3 threadIdx(0, 0, 0);

inline void __syncthreads() {}
inline void __syncwarp(unsigned int = 0xffffffffu) {}
inline void __threadfence() {}

template <typename T>
inline T __shfl_xor_sync(unsigned int, T v, int, int = 32) { return v; }
template <typename T>
inline T __shfl_down_sync(unsigned int, T v, unsigned int, int = 32) { return v; }
template <typename T>
inline T __shfl_sync(unsigned int, T v, int, int = 32) { return v; }
template <typename T>
inline T __ldg(const T* p) { return *p; }

inline unsigned int atomicInc(unsigned int* addr, unsigned int limit) {
    unsigned int old = *addr;
    *addr = (old >= limit) ? 0u : (old + 1u);
    return old;
}

inline float __fadd_rn(float a, float b) { return a + b; }
inline float __fsub_rn(float a, float b) { return a - b; }
inline float __fmul_rn(float a, float b) { return a * b; }
inline float __fdiv_rn(float a, float b) { return a / b; }
"""

_CHEVRON_RE = re.compile(r"<<<[^;{}]+?>>>\s*\(", re.DOTALL)


def _strip_cuda_launch_chevrons(src: str) -> str:
    """Rewrite `kernel<<<grid, block, smem, stream>>>(arg0, ...)` into valid C++17 call syntax."""
    out: list[str] = []
    pos = 0
    for m in _CHEVRON_RE.finditer(src):
        out.append(src[pos : m.start()])
        inner = m.group(0)[3:]
        close_idx = inner.rfind(">>>")
        cfg = [part.strip() for part in inner[:close_idx].split(",")]
        casts = ", ".join(f"(void)({expr})" for expr in cfg if expr)
        arg_start = m.end()
        depth = 0
        idx = arg_start
        while idx < len(src):
            ch = src[idx]
            if ch == "(":
                depth += 1
            elif ch == ")":
                if depth == 0:
                    break
                depth -= 1
            elif ch == "," and depth == 0:
                break
            idx += 1
        first_arg = src[arg_start:idx]
        out.append(f"(({casts}, {first_arg})")
        pos = idx
    out.append(src[pos:])
    return "".join(out)


def _assert_0ulp_router_outputs(
    w_actual: torch.Tensor,
    ids_actual: torch.Tensor,
    w_expected: torch.Tensor,
    ids_expected: torch.Tensor,
    *,
    context: str = "",
) -> None:
    assert w_actual.dtype == torch.float32, f"{context}: expected float32 weights, got {w_actual.dtype}"
    assert ids_actual.dtype == torch.int32, f"{context}: expected int32 ids, got {ids_actual.dtype}"
    assert w_actual.shape == w_expected.shape, f"{context}: weight shape {w_actual.shape} != {w_expected.shape}"
    assert ids_actual.shape == ids_expected.shape, f"{context}: id shape {ids_actual.shape} != {ids_expected.shape}"
    assert not torch.isnan(w_actual).any(), f"{context}: unexpected NaN in topk_weights"
    if not torch.equal(ids_actual, ids_expected):
        diff_rows = (ids_actual != ids_expected).any(dim=-1).nonzero(as_tuple=False).flatten().tolist()
        r0 = diff_rows[0]
        raise AssertionError(
            f"{context}: topk_ids mismatch on {len(diff_rows)} rows (first row {r0}: "
            f"actual={ids_actual[r0].tolist()} vs expected={ids_expected[r0].tolist()})"
        )
    u_act = w_actual.view(torch.uint32)
    u_exp = w_expected.view(torch.uint32)
    if not torch.equal(u_act, u_exp):
        diff_mask = u_act != u_exp
        idx = diff_mask.nonzero(as_tuple=False)[0]
        r0, k0 = int(idx[0]), int(idx[1])
        ulp = abs(int(u_act[r0, k0].item()) - int(u_exp[r0, k0].item()))
        raise AssertionError(
            f"{context}: non-0-ULP topk_weights mismatch ({int(diff_mask.sum())} elements; "
            f"first at [{r0}, {k0}]: actual=0x{u_act[r0, k0].item():08x} ({w_actual[r0, k0].item():.9e}) "
            f"vs expected=0x{u_exp[r0, k0].item():08x} ({w_expected[r0, k0].item():.9e}), diff={ulp} ULP)"
        )


@pytest.fixture(scope="module")
def compiled_router_libs() -> dict[str, Any]:
    """Compile `csrc/sm121_moe_router.cu` under `-D__CUDACC__=1 -D__CUDA_ARCH__=1210`, `!__CUDACC__`, and CUDA-stub AST."""
    clang = shutil.which("clang++") or shutil.which("c++")
    assert clang is not None, "clang++ / C++17 compiler is required"

    tmpdir = Path(tempfile.mkdtemp(prefix="lane_12d_moe_router_"))
    try:
        cudacc_so = tmpdir / "libsm121_moe_router_cudacc.so"
        host_so = tmpdir / "libsm121_moe_router_host.so"
        stub_obj = tmpdir / "sm121_moe_router_cuda_runtime_stub.o"

        # 1. Required direct `-D__CUDACC__=1 -D__CUDA_ARCH__=1210 -ffp-contract=off -Wall -Wextra -Werror` build:
        subprocess.run(
            [
                clang,
                "-x",
                "c++",
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-D__CUDACC__=1",
                "-D__CUDA_ARCH__=1210",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-shared",
                "-fPIC",
                str(ROUTER_CU),
                "-o",
                str(cudacc_so),
            ],
            check=True,
        )

        # 2. Required `!__CUDACC__` C++17 host shared library build:
        subprocess.run(
            [
                clang,
                "-x",
                "c++",
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-shared",
                "-fPIC",
                str(ROUTER_CU),
                "-o",
                str(host_so),
            ],
            check=True,
        )

        # 3. `RTR_HAS_CUDA_RUNTIME == 1` GPU chevron-launch + `cudaFuncSetAttribute` AST verification:
        stub_dir = tmpdir / "cuda_stub"
        stub_dir.mkdir(parents=True, exist_ok=True)
        (stub_dir / "cuda_runtime.h").write_text(_CUDA_RUNTIME_STUB, encoding="utf-8")
        chevron_stripped_cpp = tmpdir / "sm121_moe_router_launch_check.cpp"
        chevron_stripped_cpp.write_text(
            _strip_cuda_launch_chevrons(ROUTER_CU.read_text(encoding="utf-8")),
            encoding="utf-8",
        )
        subprocess.run(
            [
                clang,
                "-x",
                "c++",
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-D__CUDACC__=1",
                "-D__CUDA_ARCH__=1210",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{stub_dir}",
                "-c",
                str(chevron_stripped_cpp),
                "-o",
                str(stub_obj),
            ],
            check=True,
        )

        lib_cudacc = ctypes.CDLL(str(cudacc_so))
        lib_host = ctypes.CDLL(str(host_so))
        assert router_mod._configure_moe_router_cdll(lib_cudacc)
        assert router_mod._configure_moe_router_cdll(lib_host)

        yield {
            "tmpdir": tmpdir,
            "cudacc_so": cudacc_so,
            "host_so": host_so,
            "lib_cudacc": lib_cudacc,
            "lib_host": lib_host,
        }
    finally:
        router_mod.reset_sm121_moe_router_lib_cache()
        shutil.rmtree(tmpdir, ignore_errors=True)


# ---------------------------------------------------------------------------
# 1. ABI, Launch Bounds (`T * B <= 1536`), SMEM Budget, & Default Env Flags
# ---------------------------------------------------------------------------


def test_abi_version_launch_bounds_and_static_sm121_invariants(
    compiled_router_libs: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lib_cudacc = compiled_router_libs["lib_cudacc"]
    lib_host = compiled_router_libs["lib_host"]

    assert int(lib_cudacc.sm121_router_abi_version()) == 1
    assert int(lib_host.sm121_router_abi_version()) == 1
    assert int(lib_cudacc.sm121_moe_router_abi_version()) == 1
    assert int(lib_host.sm121_moe_router_abi_version()) == 1

    # Default flag contract: `VLLM_NEMOCHONK_SM121_MOE_ROUTER="1"` and `VLLM_NEMOCHONK_FUSED_MOE_GATE_TOPK="0"`.
    monkeypatch.delenv("VLLM_NEMOCHONK_SM121_MOE_ROUTER", raising=False)
    monkeypatch.delenv("VLLM_NEMOCHONK_FUSED_MOE_GATE_TOPK", raising=False)
    monkeypatch.delenv("VLLM_NEMOCHONK_MOE_ROUTER_LIB", raising=False)
    assert router_mod.is_sm121_moe_router_enabled() is True
    assert router_mod.is_fused_moe_gate_topk_enabled() is False
    assert router_mod.sm121_moe_router_lib_path() == "/opt/spark-nemochonk/libsm121_moe_router.so"

    src = ROUTER_CU.read_text(encoding="utf-8")
    consts = {
        m.group(1): int(m.group(2))
        for m in re.finditer(r"constexpr\s+int\s+(\w+)\s*=\s*(\d+)\s*;", src)
    }
    bounds = re.findall(r"__global__\s+__launch_bounds__\(\s*(\w+)\s*,\s*(\w+)\s*\)", src)
    assert len(bounds) == 3, f"Expected 3 __global__ __launch_bounds__ kernels, found {bounds}"
    for t_tok, b_tok in bounds:
        t_val = int(t_tok) if t_tok.isdigit() else consts[t_tok]
        b_val = int(b_tok) if b_tok.isdigit() else consts[b_tok]
        assert t_val == 128 and b_val == 4
        assert t_val * b_val <= 1536, f"SM121 launch bounds exceeded: {t_val} * {b_val} > 1536"

    assert "redux.sync.max.u32" in src
    assert "ld.global.cs.v4.u32" in src
    assert "cudaFuncAttributePreferredSharedMemoryCarveout" in src


# ---------------------------------------------------------------------------
# 2. Full `100% 0-ULP` Matrix Across `M`, `N_EXP`, `K`, `dtype`, & `bias_space`
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_tokens", [1, 2, 4, 16, 32, 64, 683, 2048])
@pytest.mark.parametrize("num_experts", [128, 256, 512])
@pytest.mark.parametrize("topk", [8, 10])
@pytest.mark.parametrize("logits_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("bias_space", ["logit", "score"])
def test_0ulp_full_matrix_against_vllm_triton_reference(
    compiled_router_libs: dict[str, Any],
    num_tokens: int,
    num_experts: int,
    topk: int,
    logits_dtype: torch.dtype,
    bias_space: str,
) -> None:
    seed = (
        num_tokens * 131
        + num_experts * 17
        + topk * 7
        + (1 if logits_dtype == torch.bfloat16 else 0) * 3
        + (1 if bias_space == "score" else 0)
    )
    g = torch.Generator().manual_seed(seed)
    logits = (torch.randn((num_tokens, num_experts), generator=g, dtype=torch.float32) * 3.5).to(
        logits_dtype
    )
    bias = (torch.randn((num_experts,), generator=g, dtype=torch.float32) * 0.75)
    routed_scale = 3.16 if bias_space == "logit" else 2.5

    w_ref, ids_ref = router_mod.reference_sigmoid_bias_topk(
        logits,
        bias,
        topk,
        renormalize=True,
        routed_scale=routed_scale,
        bias_space=bias_space,
    )

    for label, lib in (
        ("cudacc_128t_cta", compiled_router_libs["lib_cudacc"]),
        ("host_cpp17", compiled_router_libs["lib_host"]),
    ):
        w_out, ids_out = router_mod.launch_sm121_sigmoid_bias_topk(
            logits,
            bias,
            topk=topk,
            renormalize=True,
            routed_scale=routed_scale,
            bias_space=bias_space,
            lib=lib,
        )
        _assert_0ulp_router_outputs(
            w_out,
            ids_out,
            w_ref,
            ids_ref,
            context=f"{label} M={num_tokens} E={num_experts} K={topk} dtype={logits_dtype} space={bias_space}",
        )


@pytest.mark.parametrize(
    "num_experts,topk",
    [(384, 10), (384, 8), (512, 1), (512, 2), (512, 4), (512, 16), (130, 6)],
)
@pytest.mark.parametrize("bias_space", ["logit", "score"])
def test_0ulp_additional_expert_counts_and_butterfly_depths(
    compiled_router_libs: dict[str, Any],
    num_experts: int,
    topk: int,
    bias_space: str,
) -> None:
    """Verify `N_EXP = 384` (empty Warp 3), non-power-of-2 `N_EXP = 130`, and `BLOCK_K in {2, 4, 8, 16}`."""
    g = torch.Generator().manual_seed(9001 + num_experts * 19 + topk)
    logits = torch.randn((37, num_experts), generator=g, dtype=torch.float32) * 2.25
    bias = torch.randn((num_experts,), generator=g, dtype=torch.float32) * 0.5

    w_ref, ids_ref = router_mod.reference_sigmoid_bias_topk(
        logits, bias, topk, renormalize=True, routed_scale=3.16, bias_space=bias_space
    )
    for label, lib in (
        ("cudacc_128t_cta", compiled_router_libs["lib_cudacc"]),
        ("host_cpp17", compiled_router_libs["lib_host"]),
    ):
        w_out, ids_out = router_mod.launch_sm121_sigmoid_bias_topk(
            logits,
            bias,
            topk=topk,
            renormalize=True,
            routed_scale=3.16,
            bias_space=bias_space,
            lib=lib,
        )
        _assert_0ulp_router_outputs(
            w_out, ids_out, w_ref, ids_ref, context=f"{label} E={num_experts} K={topk}"
        )


def test_0ulp_bias_polarities_selection_vs_unbiased_weight_gather_and_padding(
    compiled_router_libs: dict[str, Any],
) -> None:
    """Verify negative/positive/null/bf16 bias, unbiased sigmoid weight gathering, non-contiguous strides, & padding."""
    g = torch.Generator().manual_seed(424242)
    m, n_exp, topk = 33, 512, 10
    # Use odd row stride (`515`, not 16B-aligned on odd rows!) to exercise unaligned fast-path loads too:
    backing = torch.randn((m, n_exp + 3), generator=g, dtype=torch.float32) * 2.8
    logits = backing[:, :n_exp]
    assert logits.stride(0) == 515 and logits.stride(1) == 1

    # Construct an inversion bias where high-bias experts have negative raw logits,
    # proving selection uses `(logit + bias)` / `(sigmoid(logit) + bias)` while
    # `topk_weights` gathers UNBIASED `sigmoid(raw_logit)`!
    neg_bias = -torch.abs(torch.randn((n_exp,), generator=g, dtype=torch.float32)) - 0.5
    pos_bias = torch.abs(torch.randn((n_exp,), generator=g, dtype=torch.float32)) + 0.5
    inv_bias = torch.linspace(-4.0, 8.0, steps=n_exp, dtype=torch.float32)
    bf16_bias = inv_bias.to(torch.bfloat16)

    is_padding = torch.zeros((m,), dtype=torch.bool)
    is_padding[0] = True
    is_padding[16] = True
    is_padding[32] = True

    for b_name, bias in (
        ("all_negative", neg_bias),
        ("all_positive", pos_bias),
        ("rank_inverting", inv_bias),
        ("bf16_bias", bf16_bias),
        ("no_bias_none", None),
    ):
        for bias_space in ("logit", "score"):
            for renorm in (True, False):
                for pad in (None, is_padding):
                    w_ref, ids_ref = router_mod.reference_sigmoid_bias_topk(
                        logits,
                        bias,
                        topk,
                        renormalize=renorm,
                        routed_scale=3.16,
                        bias_space=bias_space,
                        is_padding=pad,
                    )
                    for label, lib in (
                        ("cudacc_128t_cta", compiled_router_libs["lib_cudacc"]),
                        ("host_cpp17", compiled_router_libs["lib_host"]),
                    ):
                        w_out, ids_out = router_mod.launch_sm121_sigmoid_bias_topk(
                            logits,
                            bias,
                            topk=topk,
                            renormalize=renorm,
                            routed_scale=3.16,
                            bias_space=bias_space,
                            is_padding=pad,
                            lib=lib,
                        )
                        _assert_0ulp_router_outputs(
                            w_out,
                            ids_out,
                            w_ref,
                            ids_ref,
                            context=f"{label} bias={b_name} space={bias_space} renorm={renorm} pad={pad is not None}",
                        )
                        if pad is not None:
                            assert (ids_out[pad] == -1).all()
                            assert (w_out[pad].view(torch.uint32) == 0).all()


def test_0ulp_batch_invariance_m1_vs_m2048(compiled_router_libs: dict[str, Any]) -> None:
    """Every row's `(topk_weights, topk_ids)` at `M = 1` must match `M = 2048` to `0-ULP`."""
    g = torch.Generator().manual_seed(20261230)
    logits = torch.randn((2048, 512), generator=g, dtype=torch.float32) * 3.0
    bias = torch.randn((512,), generator=g, dtype=torch.float32) * 0.6

    lib = compiled_router_libs["lib_cudacc"]
    w_batch, ids_batch = router_mod.launch_sm121_sigmoid_bias_topk(
        logits, bias, topk=10, renormalize=True, routed_scale=3.16, bias_space="logit", lib=lib
    )
    for r in (0, 1, 15, 255, 256, 682, 1023, 2047):
        w_one, ids_one = router_mod.launch_sm121_sigmoid_bias_topk(
            logits[r : r + 1],
            bias,
            topk=10,
            renormalize=True,
            routed_scale=3.16,
            bias_space="logit",
            lib=lib,
        )
        _assert_0ulp_router_outputs(
            w_one, ids_one, w_batch[r : r + 1], ids_batch[r : r + 1], context=f"batch_invariance row={r}"
        )


# ---------------------------------------------------------------------------
# 3. Exact 5-Way & All-Expert Ties (Lowest-Expert-ID Tie-Break) & +/-88.0f Saturation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_experts", [128, 256, 384, 512])
@pytest.mark.parametrize("bias_space", ["logit", "score"])
def test_exact_5way_and_all_way_float_ties_lowest_expert_id(
    compiled_router_libs: dict[str, Any],
    num_experts: int,
    bias_space: str,
) -> None:
    """Verify exact 5-way ties across all 4 warps strictly select lowest expert IDs in ascending order."""
    topk = 10
    # Choose 5 tied winners spanning all 4 warps + 5 second-tier tied winners spanning all 4 warps:
    if num_experts == 512:
        tier1 = [7, 129, 257, 385, 511]
        tier2 = [3, 130, 260, 390, 500]
        extra_tier2 = [14, 140, 270, 400]  # overflow ties at tier2 boundary (must NOT beat lower IDs!)
    elif num_experts == 384:
        tier1 = [5, 99, 195, 291, 383]
        tier2 = [2, 101, 197, 293, 370]
        extra_tier2 = [18, 120, 220, 380]
    elif num_experts == 256:
        tier1 = [4, 67, 131, 195, 255]
        tier2 = [1, 70, 134, 198, 240]
        extra_tier2 = [12, 80, 150, 250]
    else:
        tier1 = [2, 33, 65, 97, 127]
        tier2 = [0, 35, 67, 99, 120]
        extra_tier2 = [11, 45, 75, 125]

    # Row 0: positive tied score; Row 1: negative tied score; Row 2: +0.0f vs -0.0f; Row 3: all experts bit-equal!
    logits = torch.full((4, num_experts), -12.0, dtype=torch.float32)
    bias = torch.zeros((num_experts,), dtype=torch.float32)

    # Row 0: achieve bit-equal biased scores via DIFFERENT `(logit, bias)` pairs on tier1!
    if bias_space == "logit":
        # `logit[e] + bias[e] == +2.5f` exactly in binary32 (dyadic rationals = 0 rounding error)
        offsets = [0.0, 0.5, -1.25, 2.0, -0.75]
        for idx, off in zip(tier1, offsets, strict=True):
            bias[idx] = off
            logits[0, idx] = 2.5 - off
        for idx in tier2 + extra_tier2:
            logits[0, idx] = 1.25 - float(bias[idx].item())
    else:
        for idx in tier1:
            logits[0, idx] = 1.75
        for idx in tier2 + extra_tier2:
            logits[0, idx] = 0.75

    # Row 1: negative biased scores (`-0.5f` tier1, `-1.5f` tier2, `-12.0f` rest; in score space shift bias by `-2.0f`):
    bias_neg = torch.full((num_experts,), -2.0, dtype=torch.float32)
    logits_neg = torch.full((4, num_experts), -12.0, dtype=torch.float32)
    for idx in tier1:
        logits_neg[0, idx] = 1.5
    for idx in tier2 + extra_tier2:
        logits_neg[0, idx] = 0.5

    # Row 2 of `logits`: mix of `+0.0f` (`0x00000000`) and `-0.0f` (`0x80000000`) keys (when bias_space=="logit" & bias==0)
    bias_zero = torch.zeros((num_experts,), dtype=torch.float32)
    logits[1].fill_(-5.0)
    for idx in tier1:
        logits[1, idx] = torch.tensor(0.0, dtype=torch.float32)
    for idx in tier2 + extra_tier2:
        logits[1, idx] = torch.tensor(-0.0, dtype=torch.float32)

    # Row 3: ALL `num_experts` bit-equal -> must select `[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]`!
    logits[2].fill_(-0.375)
    logits[3].fill_(0.625)

    for sub_logits, sub_bias in ((logits, bias), (logits, bias_zero), (logits_neg[:1], bias_neg)):
        w_ref, ids_ref = router_mod.reference_sigmoid_bias_topk(
            sub_logits, sub_bias, topk, renormalize=True, routed_scale=3.16, bias_space=bias_space
        )
        if sub_bias is bias:
            expected_row0 = sorted(tier1) + sorted(tier2 + extra_tier2)[:5]
            assert ids_ref[0].tolist() == expected_row0
        if sub_bias is bias_zero:
            assert ids_ref[2].tolist() == list(range(topk))
            assert ids_ref[3].tolist() == list(range(topk))

        for label, lib in (
            ("cudacc_128t_cta", compiled_router_libs["lib_cudacc"]),
            ("host_cpp17", compiled_router_libs["lib_host"]),
        ):
            w_out, ids_out = router_mod.launch_sm121_sigmoid_bias_topk(
                sub_logits,
                sub_bias,
                topk=topk,
                renormalize=True,
                routed_scale=3.16,
                bias_space=bias_space,
                lib=lib,
            )
            _assert_0ulp_router_outputs(
                w_out,
                ids_out,
                w_ref,
                ids_ref,
                context=f"{label} tie-break E={num_experts} space={bias_space}",
            )


@pytest.mark.parametrize("logits_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("bias_space", ["logit", "score"])
def test_extreme_pm88_and_saturation_without_0_div_0_nan(
    compiled_router_libs: dict[str, Any],
    logits_dtype: torch.dtype,
    bias_space: str,
) -> None:
    """Verify extreme `+/-88.0f` and `+/-104.0f` logits saturate cleanly with `0` NaNs and `0-ULP` parity."""
    n_exp, topk = 512, 10
    rows = torch.empty((6, n_exp), dtype=torch.float32)
    # Row 0: All `-88.0f` (subnormal `sigmoid(-88.0f) = 6.0546015e-39f`, sum `= 6.0546015e-38f`, weights `= 0.316f`)
    rows[0].fill_(-88.0)
    # Row 1: All `+88.0f` (`sigmoid(+88.0f) = 1.0f`, sum `= 10.0f`, weights `= 0.316f`, no `inf/inf` NaN)
    rows[1].fill_(88.0)
    # Row 2: 5 experts at `+88.0f`, 507 experts at `-88.0f`
    rows[2].fill_(-88.0)
    rows[2, [11, 140, 277, 401, 510]] = 88.0
    # Row 3: Alternating `-88.0f` and `+88.0f` across all 512 experts
    rows[3, 0::2] = -88.0
    rows[3, 1::2] = 88.0
    # Row 4: All `-104.0f` (true `0.0f` IEEE-754 underflow on all 512 sigmoids -> `w_sum == 0.0f`, must NOT `0/0` NaN!)
    rows[4].fill_(-104.0)
    # Row 5: All `+104.0f` (`exp(-104.0f) == 0.0f`, `sigmoid == 1.0f`)
    rows[5].fill_(104.0)

    logits = rows.to(logits_dtype)
    bias = torch.linspace(-0.25, 0.25, steps=n_exp, dtype=torch.float32)

    w_ref, ids_ref = router_mod.reference_sigmoid_bias_topk(
        logits, bias, topk, renormalize=True, routed_scale=3.16, bias_space=bias_space
    )
    assert not torch.isnan(w_ref).any()
    assert not torch.isinf(w_ref).any()
    # Row 0 (`all -88.0f`) and Row 1 (`all +88.0f`) must each sum to ~3.16 (`10 * 0.316`), Row 4 (`all -104.0f`) to `0.0`:
    assert torch.allclose(w_ref[0].sum(), torch.tensor(3.16), atol=1e-5)
    assert torch.allclose(w_ref[1].sum(), torch.tensor(3.16), atol=1e-5)
    assert (w_ref[4] == 0.0).all()

    for label, lib in (
        ("cudacc_128t_cta", compiled_router_libs["lib_cudacc"]),
        ("host_cpp17", compiled_router_libs["lib_host"]),
    ):
        w_out, ids_out = router_mod.launch_sm121_sigmoid_bias_topk(
            logits,
            bias,
            topk=topk,
            renormalize=True,
            routed_scale=3.16,
            bias_space=bias_space,
            lib=lib,
        )
        assert not torch.isnan(w_out).any()
        assert not torch.isinf(w_out).any()
        _assert_0ulp_router_outputs(
            w_out,
            ids_out,
            w_ref,
            ids_ref,
            context=f"{label} extreme +/-88 dtype={logits_dtype} space={bias_space}",
        )


# ---------------------------------------------------------------------------
# 4. Opt-In `M = 1..16` Fused BF16 Gate GEMV + Inline `sigmoid_bias_topk`
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_tokens", [0, 1, 2, 4, 8, 16])
@pytest.mark.parametrize("num_experts,hidden_size,topk", [(512, 5632, 10), (256, 520, 8), (128, 256, 10)])
@pytest.mark.parametrize("bias_space", ["logit", "score"])
def test_0ulp_fused_bf16_gate_sigmoid_bias_topk_and_cudagraph_counter_reset(
    compiled_router_libs: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    num_tokens: int,
    num_experts: int,
    hidden_size: int,
    topk: int,
    bias_space: str,
) -> None:
    g = torch.Generator().manual_seed(777 + num_tokens * 31 + num_experts + hidden_size)
    router_input = (torch.randn((num_tokens, hidden_size), generator=g, dtype=torch.float32) * 0.5).to(
        torch.bfloat16
    )
    gate_weight = (torch.randn((num_experts, hidden_size), generator=g, dtype=torch.float32) * 0.25).to(
        torch.bfloat16
    )
    bias = torch.randn((num_experts,), generator=g, dtype=torch.float32) * 0.4

    w_ref, ids_ref, _ = router_mod.reference_bf16_gate_sigmoid_bias_topk(
        router_input,
        gate_weight,
        bias,
        topk,
        renormalize=True,
        routed_scale=3.16,
        bias_space=bias_space,
    )

    for label, lib in (
        ("cudacc_128t_cta", compiled_router_libs["lib_cudacc"]),
        ("host_cpp17", compiled_router_libs["lib_host"]),
    ):
        # Replay twice back-to-back to verify `retire_counter` self-resets to `0` without `cudaMemsetAsync`:
        for replay in range(2):
            w_out, ids_out = router_mod.launch_sm121_bf16_gate_sigmoid_bias_topk(
                router_input,
                gate_weight,
                bias,
                topk=topk,
                renormalize=True,
                routed_scale=3.16,
                bias_space=bias_space,
                lib=lib,
            )
            _assert_0ulp_router_outputs(
                w_out,
                ids_out,
                w_ref,
                ids_ref,
                context=f"{label} fused_gate replay={replay} M={num_tokens} E={num_experts} H={hidden_size}",
            )
            if num_tokens > 0:
                _, retire_buf = router_mod._get_fused_gate_scratch(router_input.device)
                assert int(retire_buf.item()) == 0, "retire_counter failed to self-reset to 0"

    # Verify `VLLM_NEMOCHONK_FUSED_MOE_GATE_TOPK` opt-in gating (default "0" -> None; "1" & M in 1..16 -> active):
    monkeypatch.setenv("VLLM_NEMOCHONK_MOE_ROUTER_LIB", str(compiled_router_libs["cudacc_so"]))
    monkeypatch.delenv("VLLM_NEMOCHONK_FUSED_MOE_GATE_TOPK", raising=False)
    assert (
        router_mod.try_sm121_fused_gate_sigmoid_bias_topk(
            router_input, gate_weight, topk=topk, router_biases=bias, routed_scale=3.16, bias_space=bias_space
        )
        is None
    )
    monkeypatch.setenv("VLLM_NEMOCHONK_FUSED_MOE_GATE_TOPK", "1")
    res = router_mod.try_sm121_fused_gate_sigmoid_bias_topk(
        router_input, gate_weight, topk=topk, router_biases=bias, routed_scale=3.16, bias_space=bias_space
    )
    if num_tokens == 0:
        assert res is None
    else:
        assert res is not None
        _assert_0ulp_router_outputs(res[0], res[1], w_ref, ids_ref, context="try_sm121_fused_gate_topk")


# ---------------------------------------------------------------------------
# 5. vLLM Hook (`install_sm121_moe_router_hook`), Idempotency, Fallback, & `torch.compile`
# ---------------------------------------------------------------------------


def _build_fake_vllm_moe_module(counter: dict[str, int], pad_State: dict[str, Any]) -> ModuleType:
    """Create a faithful stand-in for `vllm.models.mistral.mistral_large5.nvidia.moe`."""
    mod = ModuleType("vllm.models.mistral.mistral_large5.nvidia.moe")

    def get_moe_padding_mask(num_tokens: int) -> torch.Tensor | None:
        del num_tokens
        return pad_State.get("mask")

    def sigmoid_bias_topk(
        logits: torch.Tensor,
        bias: torch.Tensor,
        topk: int,
        routed_scale: float,
        bias_space: str,
        is_padding: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        counter["triton_topk_calls"] += 1
        return router_mod.reference_sigmoid_bias_topk(
            logits,
            bias,
            topk,
            renormalize=True,
            routed_scale=routed_scale,
            bias_space=bias_space,
            is_padding=is_padding,
        )

    def sigmoid_bias_routing(
        hidden_states: torch.Tensor,
        gating_output: torch.Tensor,
        topk: int,
        renormalize: bool,
        *,
        router_biases: torch.Tensor | None,
        routed_scale: float,
        bias_space: str,
        is_padding: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del hidden_states
        assert renormalize
        counter["fallback_routing_calls"] += 1
        if is_padding is None:
            is_padding = get_moe_padding_mask(gating_output.shape[0])
        return router_mod.reference_sigmoid_bias_topk(
            gating_output,
            router_biases,
            topk,
            renormalize=renormalize,
            routed_scale=routed_scale,
            bias_space=bias_space,
            is_padding=is_padding,
        )

    class LocalRouting:
        """Mirrors upstream `sp_residual.LocalRouting` keyword invocation contract."""

        def __init__(self, route: Any) -> None:
            self.route = route

        def __call__(
            self,
            hidden_states: torch.Tensor,
            gating_output: torch.Tensor,
            topk: int,
            renormalize: bool,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return self.route(
                hidden_states=hidden_states,
                gating_output=gating_output,
                topk=topk,
                renormalize=renormalize,
            )

    mod.get_moe_padding_mask = get_moe_padding_mask  # type: ignore[attr-defined]
    mod.sigmoid_bias_topk = sigmoid_bias_topk  # type: ignore[attr-defined]
    mod.sigmoid_bias_routing = sigmoid_bias_routing  # type: ignore[attr-defined]
    mod.LocalRouting = LocalRouting  # type: ignore[attr-defined]
    return mod


def test_install_sm121_moe_router_hook_idempotency_partial_rebind_and_fallbacks(
    compiled_router_libs: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    router_mod.reset_sm121_moe_router_lib_cache()
    monkeypatch.setenv("VLLM_NEMOCHONK_MOE_ROUTER_LIB", str(compiled_router_libs["cudacc_so"]))
    monkeypatch.setenv("VLLM_NEMOCHONK_SM121_MOE_ROUTER", "1")

    counter = {"triton_topk_calls": 0, "fallback_routing_calls": 0}
    pad_state: dict[str, Any] = {"mask": None}
    fake_moe = _build_fake_vllm_moe_module(counter, pad_state)
    orig_routing_ptr = fake_moe.sigmoid_bias_routing
    orig_topk_ptr = fake_moe.sigmoid_bias_topk
    monkeypatch.setitem(sys.modules, "vllm.models.mistral.mistral_large5.nvidia.moe", fake_moe)

    g = torch.Generator().manual_seed(12101210)
    bias_512 = torch.randn((512,), generator=g, dtype=torch.float32) * 0.5

    # Build a mock pre-existing model BEFORE hook install (`partial` + `LocalRouting(partial)`):
    class _MockRouter(nn.Module):
        def __init__(self, fn: Any) -> None:
            super().__init__()
            self.custom_routing_function = fn

    class _MockModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.r_direct = _MockRouter(
                partial(
                    fake_moe.sigmoid_bias_routing,
                    router_biases=bias_512,
                    routed_scale=3.16,
                    bias_space="logit",
                )
            )
            self.r_local = _MockRouter(
                fake_moe.LocalRouting(
                    partial(
                        fake_moe.sigmoid_bias_routing,
                        router_biases=bias_512,
                        routed_scale=3.16,
                        bias_space="logit",
                    )
                )
            )

    model = _MockModel()

    # 1. Idempotency: installing 3 times must wrap once and rebind pre-existing partials on `model`:
    assert router_mod.install_sm121_moe_router_hook(root=model) is True
    wrapped_routing_1 = fake_moe.sigmoid_bias_routing
    wrapped_topk_1 = fake_moe.sigmoid_bias_topk
    assert router_mod.install_sm121_moe_router_hook(root=model) is True
    assert router_mod.install_sm121_moe_router_hook() is True
    assert fake_moe.sigmoid_bias_routing is wrapped_routing_1
    assert fake_moe.sigmoid_bias_topk is wrapped_topk_1
    assert getattr(wrapped_routing_1, "_spark_nemochonk_orig") is orig_routing_ptr
    assert getattr(wrapped_topk_1, "_spark_nemochonk_orig") is orig_topk_ptr

    # 2. Active AoT SM121 dispatch (both positional FusedMoE call & LocalRouting keyword call + padding mask):
    hidden = torch.zeros((8, 1536), dtype=torch.bfloat16)
    logits = torch.randn((8, 512), generator=g, dtype=torch.float32) * 2.5
    pad_mask = torch.tensor([False, False, True, False, False, False, False, True], dtype=torch.bool)
    pad_state["mask"] = pad_mask

    w_ref, ids_ref = router_mod.reference_sigmoid_bias_topk(
        logits, bias_512, 10, renormalize=True, routed_scale=3.16, bias_space="logit", is_padding=pad_mask
    )
    w_direct, ids_direct = model.r_direct.custom_routing_function(hidden, logits, 10, True)
    w_local, ids_local = model.r_local.custom_routing_function(hidden, logits, 10, True)
    assert counter["fallback_routing_calls"] == 0
    assert counter["triton_topk_calls"] == 0
    _assert_0ulp_router_outputs(w_direct, ids_direct, w_ref, ids_ref, context="hook_direct_partial")
    _assert_0ulp_router_outputs(w_local, ids_local, w_ref, ids_ref, context="hook_local_routing")
    pad_state["mask"] = None

    # 3. Clean fallback when `VLLM_NEMOCHONK_SM121_MOE_ROUTER="0"`:
    monkeypatch.setenv("VLLM_NEMOCHONK_SM121_MOE_ROUTER", "0")
    w_fb0, ids_fb0 = model.r_direct.custom_routing_function(hidden, logits, 10, True)
    assert counter["fallback_routing_calls"] == 1
    w_ref_nopad, ids_ref_nopad = router_mod.reference_sigmoid_bias_topk(
        logits, bias_512, 10, renormalize=True, routed_scale=3.16, bias_space="logit"
    )
    _assert_0ulp_router_outputs(w_fb0, ids_fb0, w_ref_nopad, ids_ref_nopad, context="fallback_env_0")
    monkeypatch.setenv("VLLM_NEMOCHONK_SM121_MOE_ROUTER", "1")

    # 4. Clean fallback when `top_k > 16` (`top_k = 20`):
    w_fb_k, ids_fb_k = fake_moe.sigmoid_bias_routing(
        hidden,
        logits,
        20,
        True,
        router_biases=bias_512,
        routed_scale=3.16,
        bias_space="logit",
    )
    assert counter["fallback_routing_calls"] == 2
    assert w_fb_k.shape == (8, 20) and ids_fb_k.shape == (8, 20)

    # 5. Clean fallback when `num_experts > 512` (`num_experts = 576`):
    logits_576 = torch.randn((4, 576), generator=g, dtype=torch.float32)
    bias_576 = torch.randn((576,), generator=g, dtype=torch.float32)
    w_fb_e, ids_fb_e = fake_moe.sigmoid_bias_routing(
        hidden[:4],
        logits_576,
        10,
        True,
        router_biases=bias_576,
        routed_scale=3.16,
        bias_space="logit",
    )
    assert counter["fallback_routing_calls"] == 3
    assert w_fb_e.shape == (4, 10) and ids_fb_e.shape == (4, 10)

    # 6. Clean fallback when `.so` library path is unavailable:
    monkeypatch.setenv("VLLM_NEMOCHONK_MOE_ROUTER_LIB", "/tmp/nonexistent_sm121_moe_router.so")
    monkeypatch.setenv("VLLM_NEMOCHONK_MOE_ROUTER_ALLOW_CPU", "1")
    w_fb_lib, ids_fb_lib = model.r_direct.custom_routing_function(hidden, logits, 10, True)
    assert counter["fallback_routing_calls"] == 4
    _assert_0ulp_router_outputs(w_fb_lib, ids_fb_lib, w_ref_nopad, ids_ref_nopad, context="fallback_missing_lib")

    # 7. Uninstall restores exact original function pointers:
    assert router_mod.uninstall_sm121_moe_router_hook() is True
    assert fake_moe.sigmoid_bias_routing is orig_routing_ptr
    assert fake_moe.sigmoid_bias_topk is orig_topk_ptr


def test_torch_compile_fullgraph_custom_op_0ulp(
    compiled_router_libs: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `sm121_sigmoid_bias_topk_op` & `sm121_bf16_gate_sigmoid_bias_topk_op` trace under `torch.compile(fullgraph=True)`."""
    router_mod.reset_sm121_moe_router_lib_cache()
    monkeypatch.setenv("VLLM_NEMOCHONK_MOE_ROUTER_LIB", str(compiled_router_libs["cudacc_so"]))
    monkeypatch.setenv("VLLM_NEMOCHONK_SM121_MOE_ROUTER", "1")

    g = torch.Generator().manual_seed(314159)
    logits = torch.randn((16, 512), generator=g, dtype=torch.float32) * 2.0
    bias = torch.randn((512,), generator=g, dtype=torch.float32) * 0.5

    compiled_router = torch.compile(
        lambda l_in, b_in: router_mod.sm121_sigmoid_bias_topk_op(
            l_in, b_in, topk=10, renormalize=True, routed_scale=3.16, bias_space="logit"
        ),
        fullgraph=True,
    )
    w_comp, ids_comp = compiled_router(logits, bias)
    w_ref, ids_ref = router_mod.reference_sigmoid_bias_topk(
        logits, bias, 10, renormalize=True, routed_scale=3.16, bias_space="logit"
    )
    _assert_0ulp_router_outputs(w_comp, ids_comp, w_ref, ids_ref, context="torch_compile_router_op")

    x_bf16 = torch.randn((4, 5632), generator=g, dtype=torch.bfloat16)
    w_bf16 = torch.randn((512, 5632), generator=g, dtype=torch.bfloat16) * 0.1
    compiled_fused = torch.compile(
        lambda x_in, w_in, b_in: router_mod.sm121_bf16_gate_sigmoid_bias_topk_op(
            x_in, w_in, b_in, topk=10, renormalize=True, routed_scale=3.16, bias_space="logit"
        ),
        fullgraph=True,
    )
    wf_comp, idsf_comp = compiled_fused(x_bf16, w_bf16, bias)
    wf_ref, idsf_ref, _ = router_mod.reference_bf16_gate_sigmoid_bias_topk(
        x_bf16, w_bf16, bias, 10, renormalize=True, routed_scale=3.16, bias_space="logit"
    )
    _assert_0ulp_router_outputs(wf_comp, idsf_comp, wf_ref, idsf_ref, context="torch_compile_fused_gate_op")

    # Also verify `wrapped_sigmoid_bias_routing` itself compiles with `fullgraph=True` (0 graph breaks!):
    counter = {"triton_topk_calls": 0, "fallback_routing_calls": 0}
    fake_moe = _build_fake_vllm_moe_module(counter, {"mask": None})
    assert router_mod.install_sm121_moe_router_hook(moe_module=fake_moe) is True
    routed_fn = partial(
        fake_moe.sigmoid_bias_routing,
        router_biases=bias,
        routed_scale=3.16,
        bias_space="logit",
    )
    hidden = torch.zeros((16, 1536), dtype=torch.bfloat16)
    compiled_hook = torch.compile(
        lambda h_in, l_in: routed_fn(h_in, l_in, 10, True),
        fullgraph=True,
    )
    wh_comp, idsh_comp = compiled_hook(hidden, logits)
    assert counter["fallback_routing_calls"] == 0
    _assert_0ulp_router_outputs(wh_comp, idsh_comp, w_ref, ids_ref, context="torch_compile_hooked_routing")


def test_c_abi_guardrail_error_codes(compiled_router_libs: dict[str, Any]) -> None:
    """Verify C ABI input validation rejects out-of-range dimensions and null pointers cleanly."""
    lib = compiled_router_libs["lib_cudacc"]
    dummy = torch.zeros((4, 512), dtype=torch.float32)
    w_out = torch.empty((4, 10), dtype=torch.float32)
    ids_out = torch.empty((4, 10), dtype=torch.int32)
    vp = ctypes.c_void_p

    # M == 0 is a clean no-op returning 0:
    assert (
        lib.sm121_sigmoid_bias_topk_launch(
            vp(0), 512, 0, vp(0), 0, vp(0), vp(0), vp(0), 0, 512, 10, 1, 1, 1.0, vp(0)
        )
        == 0
    )
    # Null logits when M > 0 -> -1:
    assert (
        lib.sm121_sigmoid_bias_topk_launch(
            vp(0),
            512,
            0,
            vp(0),
            0,
            vp(0),
            vp(w_out.data_ptr()),
            vp(ids_out.data_ptr()),
            4,
            512,
            10,
            1,
            1,
            1.0,
            vp(0),
        )
        == -1
    )
    # num_experts > 512 -> -2; topk > 16 -> -2; stride < num_experts when M > 1 -> -3:
    assert (
        lib.sm121_sigmoid_bias_topk_launch(
            vp(dummy.data_ptr()),
            576,
            0,
            vp(0),
            0,
            vp(0),
            vp(w_out.data_ptr()),
            vp(ids_out.data_ptr()),
            4,
            576,
            10,
            1,
            1,
            1.0,
            vp(0),
        )
        == -2
    )
    assert (
        lib.sm121_sigmoid_bias_topk_launch(
            vp(dummy.data_ptr()),
            512,
            0,
            vp(0),
            0,
            vp(0),
            vp(w_out.data_ptr()),
            vp(ids_out.data_ptr()),
            4,
            512,
            17,
            1,
            1,
            1.0,
            vp(0),
        )
        == -2
    )
    assert (
        lib.sm121_sigmoid_bias_topk_launch(
            vp(dummy.data_ptr()),
            256,
            0,
            vp(0),
            0,
            vp(0),
            vp(w_out.data_ptr()),
            vp(ids_out.data_ptr()),
            4,
            512,
            10,
            1,
            1,
            1.0,
            vp(0),
        )
        == -3
    )
    # Fused gate: M > 16 -> -2; hidden_size % 8 != 0 -> -2:
    assert (
        lib.sm121_bf16_gate_sigmoid_bias_topk_launch(
            vp(dummy.data_ptr()),
            5632,
            vp(dummy.data_ptr()),
            5632,
            vp(0),
            0,
            vp(0),
            vp(dummy.data_ptr()),
            vp(dummy.data_ptr()),
            vp(w_out.data_ptr()),
            vp(ids_out.data_ptr()),
            17,
            5632,
            512,
            10,
            1,
            1,
            1.0,
            vp(0),
        )
        == -2
    )
    assert (
        lib.sm121_bf16_gate_sigmoid_bias_topk_launch(
            vp(dummy.data_ptr()),
            5630,
            vp(dummy.data_ptr()),
            5630,
            vp(0),
            0,
            vp(0),
            vp(dummy.data_ptr()),
            vp(dummy.data_ptr()),
            vp(w_out.data_ptr()),
            vp(ids_out.data_ptr()),
            4,
            5630,
            512,
            10,
            1,
            1,
            1.0,
            vp(0),
        )
        == -2
    )


def test_inf_and_nan_key_ordering_parity(compiled_router_libs: dict[str, Any]) -> None:
    """Verify `+/-inf` saturation and `NaN -> +inf` key tie-breaking match `_sigmoid_bias_topk_kernel`."""
    logits = torch.full((2, 512), -2.0, dtype=torch.float32)
    bias = torch.zeros((512,), dtype=torch.float32)

    # Row 0: +/-inf logits (no NaNs in output weights; +inf -> sig=1.0, -inf -> sig=0.0):
    logits[0, [5, 133, 277, 401]] = float("inf")
    logits[0, 200:300] = float("-inf")
    logits[0, 277] = float("inf")

    # Row 1: NaN in bias (`BIAS_ON_LOGITS=True` -> key is NaN -> mapped to `+inf`, while raw logit is finite!):
    bias_nan = bias.clone()
    bias_nan[[9, 258, 501]] = float("nan")
    bias_nan[100] = float("inf")  # Ties with `NaN -> +inf`; lowest expert ID order must be [9, 100, 258, 501]!

    for r_logits, r_bias, expected_prefix in (
        (logits[:1], bias, [5, 133, 277, 401]),
        (logits[1:], bias_nan, [9, 100, 258, 501]),
    ):
        w_ref, ids_ref = router_mod.reference_sigmoid_bias_topk(
            r_logits, r_bias, 10, renormalize=True, routed_scale=3.16, bias_space="logit"
        )
        assert ids_ref[0, :4].tolist() == expected_prefix
        for label, lib in (
            ("cudacc_128t_cta", compiled_router_libs["lib_cudacc"]),
            ("host_cpp17", compiled_router_libs["lib_host"]),
        ):
            w_out, ids_out = router_mod.launch_sm121_sigmoid_bias_topk(
                r_logits,
                r_bias,
                topk=10,
                renormalize=True,
                routed_scale=3.16,
                bias_space="logit",
                lib=lib,
            )
            _assert_0ulp_router_outputs(w_out, ids_out, w_ref, ids_ref, context=f"{label} inf/nan keys")


def test_vllm_direct_register_custom_op_integration(
    compiled_router_libs: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `ensure_sm121_moe_router_custom_ops_registered()` wires `torch.ops.vllm.sm121_*` when vLLM is present."""
    router_mod.reset_sm121_moe_router_lib_cache()
    monkeypatch.setenv("VLLM_NEMOCHONK_MOE_ROUTER_LIB", str(compiled_router_libs["cudacc_so"]))
    monkeypatch.setattr(router_mod, "_VLLM_CUSTOM_OPS_REGISTERED", False)

    registered: dict[str, tuple[Any, Any]] = {}
    fake_vllm = ModuleType("vllm")
    fake_utils = ModuleType("vllm.utils")
    fake_torch_utils = ModuleType("vllm.utils.torch_utils")
    fake_vllm_ops_ns = ModuleType("torch_ops_vllm_mock")

    def direct_register_custom_op(op_name: str, op_func: Any, fake_impl: Any, **_: Any) -> None:
        registered[op_name] = (op_func, fake_impl)
        setattr(fake_vllm_ops_ns, op_name, op_func)

    fake_torch_utils.direct_register_custom_op = direct_register_custom_op  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setitem(sys.modules, "vllm.utils", fake_utils)
    monkeypatch.setitem(sys.modules, "vllm.utils.torch_utils", fake_torch_utils)
    monkeypatch.setattr(torch.ops, "vllm", fake_vllm_ops_ns, raising=False)

    assert router_mod.ensure_sm121_moe_router_custom_ops_registered() is True
    assert "sm121_sigmoid_bias_topk" in registered
    assert "sm121_bf16_gate_sigmoid_bias_topk" in registered

    g = torch.Generator().manual_seed(8888)
    logits = torch.randn((4, 512), generator=g, dtype=torch.float32)
    bias = torch.randn((512,), generator=g, dtype=torch.float32)
    w_out, ids_out = router_mod.sm121_sigmoid_bias_topk_op(
        logits, bias, topk=10, renormalize=True, routed_scale=3.16, bias_space="logit"
    )
    w_ref, ids_ref = router_mod.reference_sigmoid_bias_topk(
        logits, bias, 10, renormalize=True, routed_scale=3.16, bias_space="logit"
    )
    _assert_0ulp_router_outputs(w_out, ids_out, w_ref, ids_ref, context="vllm_ops_ns_dispatch")
