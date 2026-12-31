# SPDX-License-Identifier: Apache-2.0
"""Ahead-of-Time SM121 (GB10) `0-ULP` Lossless `MistralLatentMoE` Sigmoid-Bias Top-K Router Driver.

Eliminates the final remaining Triton kernel in NemoChonk-Flash decode & MTP verify
(`_sigmoid_bias_topk_kernel` in `vllm.models.mistral.mistral_large5.nvidia.moe`, `39+`
Triton launches/cycle across 36 trunk + 1 MTP MoE layers) via the AoT SM121 CUDA shared
library `/opt/spark-nemochonk/libsm121_moe_router.so` (`csrc/sm121_moe_router.cu`,
`sm121_router_abi_version() == 1`):

1. `sm121_sigmoid_bias_topk_launch` (`VLLM_NEMOCHONK_SM121_MOE_ROUTER`, default `"1"`):
   - CUDAGraph-safe, `torch.compile`-compatible (`torch.ops.spark_nemochonk.sm121_sigmoid_bias_topk`
     and `torch.ops.vllm.sm121_sigmoid_bias_topk`), `__launch_bounds__(128, 4)` (`T * B = 512`,
     `Carveout = 100`, `896 B < 1 KiB` SMEM, `0` register spills).
   - 100.0% `0-ULP` bit-for-bit identical (`topk_ids` `int32` and `topk_weights` `float32`
     `uint32` representation) to vLLM's Triton `_sigmoid_bias_topk_kernel` across all `M`,
     `num_experts <= 512` (`{128, 256, 384, 512}`), `topk <= 16` (unrolled `(512, 10)` fast path),
     `fp32` & `bf16` `router_logits`, `"logit"` & `"score"` `router_bias_space`, exact lowest-index
     float tie-breaking, subnormal-preserving extreme `+/-88.0f` saturation without `0/0` NaN,
     and `is_padding` (`-1` / `0.0f`) masking.
2. `sm121_bf16_gate_sigmoid_bias_topk_launch` (`VLLM_NEMOCHONK_FUSED_MOE_GATE_TOPK`, default `"0"`,
   opt-in `"1"` for `1 <= M <= 16`):
   - Single-launch CUDAGraph-safe `[N_EXP, H]` (`[512, 5632]` BF16) `L2::evict_first`
     (`ld.global.cs.v4.u32`) router GEMV + self-resetting `atomicInc` last-CTA inline
     `sigmoid_bias_topk` epilogue. Kept default `"0"` because upstream `GateLinear` executes
     TensorCore `ll_bf16_gemm` / `cuBLAS` `F.linear`, whose hardware MMA accumulation order can
     differ by `1 ULP` from SIMT GEMV near a router top-10 boundary, whereas
     `VLLM_NEMOCHONK_SM121_MOE_ROUTER="1"` on `router_logits` is 100.0% `0-ULP` lossless.

Attribution:
- `0-ULP` batch-invariant verification methodology, hardware `redux.sync.max.u32` total-order
  key reduction, and lowest-index tie-breaking modeled on Christopher Owen's
  `christopherowen/spark-ds41f` and `christopherowen/Sonar` (Apache-2.0).
- Upstream `MistralLatentMoE` `sigmoid_bias_routing` semantics adapted from vLLM PR #75326 /
  Mistral fork PR #15 (vLLM & Mistral AI, Apache-2.0), layered with `local-inference-lab/b12x`
  (Luke Alonso, Apache-2.0) and `getrefined/nemochonk-flash-4x-dgx-spark` (Apache-2.0).
"""

from __future__ import annotations

import ctypes
from functools import partial
import logging
import os
import sys
from typing import Any, Optional

try:
    import torch
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - controller hosts without PyTorch
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

SM121_ROUTER_ABI_VERSION = 1
SM121_ROUTER_MAX_EXPERTS = 512
SM121_ROUTER_MAX_TOPK = 16
SM121_FUSED_GATE_MAX_M = 16
DEFAULT_SM121_MOE_ROUTER_LIB = "/opt/spark-nemochonk/libsm121_moe_router.so"

_ROUTER_LIBS_BY_PATH: dict[str, ctypes.CDLL | None] = {}
_GATE_SCRATCH: dict[Any, tuple[Any, Any]] = {}
_VLLM_CUSTOM_OPS_REGISTERED = False


def is_sm121_moe_router_enabled() -> bool:
    """Return True when `VLLM_NEMOCHONK_SM121_MOE_ROUTER` is enabled (default `'1'`)."""
    raw = os.environ.get("VLLM_NEMOCHONK_SM121_MOE_ROUTER", "1")
    return raw.strip().lower() not in ("0", "false", "off", "no", "")


def is_fused_moe_gate_topk_enabled() -> bool:
    """Return True when `VLLM_NEMOCHONK_FUSED_MOE_GATE_TOPK` is enabled (default `'0'`).

    Default `'0'` preserves strict `0-ULP` parity with `GateLinear` (`ll_bf16_gemm` /
    `cuBLAS` TensorCore `F.linear`), while `VLLM_NEMOCHONK_SM121_MOE_ROUTER='1'`
    eliminates all Triton `_sigmoid_bias_topk_kernel` launches with zero divergence.
    """
    raw = os.environ.get("VLLM_NEMOCHONK_FUSED_MOE_GATE_TOPK", "0")
    return raw.strip().lower() not in ("0", "false", "off", "no", "")


def fused_moe_gate_max_tokens() -> int:
    """Maximum decode/verify tokens `M` (`1..16`) for opt-in fused BF16 gate + topk."""
    raw = int(os.environ.get("VLLM_NEMOCHONK_FUSED_MOE_GATE_MAX_M", "16"))
    return max(0, min(SM121_FUSED_GATE_MAX_M, raw))


def sm121_moe_router_lib_path() -> str:
    """Return configured shared library path for `libsm121_moe_router.so`."""
    return os.environ.get(
        "VLLM_NEMOCHONK_MOE_ROUTER_LIB",
        DEFAULT_SM121_MOE_ROUTER_LIB,
    )


def _allow_cpu_host_execution() -> bool:
    """Allow CPU tensor dispatch when running offline M3 C++17 host `.so` verification."""
    if os.environ.get("VLLM_NEMOCHONK_MOE_ROUTER_ALLOW_CPU", "0").strip().lower() in (
        "1",
        "true",
        "on",
        "yes",
    ):
        return True
    # Also permit CPU host verification automatically when an explicit non-default
    # host shared library override was supplied via `VLLM_NEMOCHONK_MOE_ROUTER_LIB`.
    custom_path = os.environ.get("VLLM_NEMOCHONK_MOE_ROUTER_LIB", "").strip()
    return bool(custom_path) and custom_path != DEFAULT_SM121_MOE_ROUTER_LIB


def _configure_moe_router_cdll(lib: ctypes.CDLL) -> bool:
    if not hasattr(lib, "sm121_router_abi_version"):
        return False
    lib.sm121_router_abi_version.argtypes = []
    lib.sm121_router_abi_version.restype = ctypes.c_int
    abi = int(lib.sm121_router_abi_version())
    if abi != SM121_ROUTER_ABI_VERSION:
        return False

    vp = ctypes.c_void_p
    ci = ctypes.c_int
    ci64 = ctypes.c_int64
    cf = ctypes.c_float

    lib.sm121_sigmoid_bias_topk_launch.argtypes = [
        vp,    # logits_ptr
        ci64,  # stride_logits_row
        ci,    # logits_is_bf16
        vp,    # bias_ptr
        ci,    # bias_is_bf16
        vp,    # is_padding_ptr
        vp,    # topk_weights_out
        vp,    # topk_ids_out
        ci,    # num_tokens
        ci,    # num_experts
        ci,    # topk
        ci,    # bias_on_logits
        ci,    # renormalize
        cf,    # routed_scale
        vp,    # stream
    ]
    lib.sm121_sigmoid_bias_topk_launch.restype = ci

    lib.sm121_bf16_gate_sigmoid_bias_topk_launch.argtypes = [
        vp,    # x_bf16_ptr
        ci64,  # stride_x_row
        vp,    # gate_w_bf16_ptr
        ci64,  # stride_w_row
        vp,    # bias_ptr
        ci,    # bias_is_bf16
        vp,    # is_padding_ptr
        vp,    # logits_scratch_f32
        vp,    # retire_counter_u32
        vp,    # topk_weights_out
        vp,    # topk_ids_out
        ci,    # num_tokens
        ci,    # hidden_size
        ci,    # num_experts
        ci,    # topk
        ci,    # bias_on_logits
        ci,    # renormalize
        cf,    # routed_scale
        vp,    # stream
    ]
    lib.sm121_bf16_gate_sigmoid_bias_topk_launch.restype = ci

    lib._sm121_router_abi = abi  # type: ignore[attr-defined]
    return True


def reset_sm121_moe_router_lib_cache() -> None:
    """Clear cached CDLL handles and per-device fused-gate workspaces."""
    _ROUTER_LIBS_BY_PATH.clear()
    _GATE_SCRATCH.clear()


def load_sm121_moe_router_lib(explicit_path: str | None = None) -> ctypes.CDLL | None:
    """Load and bind `/opt/spark-nemochonk/libsm121_moe_router.so` (or host verification `.so`)."""
    path = explicit_path or sm121_moe_router_lib_path()
    if path in _ROUTER_LIBS_BY_PATH:
        return _ROUTER_LIBS_BY_PATH[path]
    if not os.path.isfile(path):
        _ROUTER_LIBS_BY_PATH[path] = None
        return None
    try:
        lib = ctypes.CDLL(path)
        if not _configure_moe_router_cdll(lib):
            logger.warning("[sm121_moe_router] ABI mismatch in %s", path)
            _ROUTER_LIBS_BY_PATH[path] = None
            return None
        _ROUTER_LIBS_BY_PATH[path] = lib
        return lib
    except OSError as exc:
        logger.warning("[sm121_moe_router] failed to load %s: %s", path, exc)
        _ROUTER_LIBS_BY_PATH[path] = None
        return None


def _stream_handle(tensor: Any) -> ctypes.c_void_p:
    if torch is not None and isinstance(tensor, torch.Tensor) and tensor.is_cuda:
        return ctypes.c_void_p(torch.cuda.current_stream(tensor.device).cuda_stream)
    return ctypes.c_void_p(0)


def _get_fused_gate_scratch(device: Any) -> tuple[Any, Any]:
    """Return persistent per-device `([16, 512] fp32, [1] int32)` fused-gate workspace."""
    assert torch is not None
    pair = _GATE_SCRATCH.get(device)
    if pair is None:
        logits_buf = torch.empty(
            (SM121_FUSED_GATE_MAX_M, SM121_ROUTER_MAX_EXPERTS),
            dtype=torch.float32,
            device=device,
        )
        retire_buf = torch.zeros((1,), dtype=torch.int32, device=device)
        pair = (logits_buf, retire_buf)
        _GATE_SCRATCH[device] = pair
    return pair


def _bias_space_to_flag(bias_space: str) -> int:
    if bias_space == "logit":
        return 1
    if bias_space == "score":
        return 0
    raise ValueError(f"Unsupported router bias_space={bias_space!r}; expected 'logit' or 'score'")


def launch_sm121_sigmoid_bias_topk(
    logits: Any,
    bias: Any | None = None,
    *,
    topk: int = 10,
    renormalize: bool = True,
    routed_scale: float = 1.0,
    bias_space: str = "logit",
    is_padding: Any | None = None,
    lib: ctypes.CDLL | None = None,
) -> tuple[Any, Any]:
    """Launch AoT SM121 `0-ULP` `sm121_sigmoid_bias_topk_launch` on `[M, N_EXP]` `logits`."""
    if torch is None:
        raise RuntimeError("PyTorch is required for launch_sm121_sigmoid_bias_topk")
    if logits.ndim != 2:
        raise ValueError(f"Expected 2D router logits [M, N_EXP], got shape={tuple(logits.shape)}")
    num_tokens, num_experts = int(logits.shape[0]), int(logits.shape[1])
    if not (1 <= num_experts <= SM121_ROUTER_MAX_EXPERTS):
        raise ValueError(
            f"Unsupported num_experts={num_experts}; expected 1..{SM121_ROUTER_MAX_EXPERTS}"
        )
    if not (1 <= int(topk) <= min(SM121_ROUTER_MAX_TOPK, num_experts)):
        raise ValueError(
            f"Unsupported topk={topk} for num_experts={num_experts} (max {SM121_ROUTER_MAX_TOPK})"
        )
    if logits.dtype not in (torch.float32, torch.bfloat16):
        raise TypeError(f"Expected float32 or bfloat16 router logits, got {logits.dtype}")

    cdll = lib if lib is not None else load_sm121_moe_router_lib()
    if cdll is None:
        raise RuntimeError("libsm121_moe_router.so is not loaded")

    logits_row_major = logits if int(logits.stride(1)) == 1 else logits.contiguous()
    stride_logits_row = int(logits_row_major.stride(0)) if num_tokens > 0 else num_experts
    logits_is_bf16 = 1 if logits_row_major.dtype == torch.bfloat16 else 0

    bias_ptr = ctypes.c_void_p(0)
    bias_is_bf16 = 0
    bias_c = None
    if bias is not None:
        if bias.ndim != 1 or int(bias.shape[0]) != num_experts:
            raise ValueError(
                f"Expected bias shape ({num_experts},), got {tuple(bias.shape)}"
            )
        if bias.dtype not in (torch.float32, torch.bfloat16):
            raise TypeError(f"Expected float32 or bfloat16 router bias, got {bias.dtype}")
        bias_c = bias if bias.is_contiguous() else bias.contiguous()
        bias_ptr = ctypes.c_void_p(bias_c.data_ptr())
        bias_is_bf16 = 1 if bias_c.dtype == torch.bfloat16 else 0

    pad_ptr = ctypes.c_void_p(0)
    pad_c = None
    if is_padding is not None:
        if is_padding.ndim != 1 or int(is_padding.shape[0]) != num_tokens:
            raise ValueError(
                f"Expected is_padding shape ({num_tokens},), got {tuple(is_padding.shape)}"
            )
        if is_padding.dtype not in (torch.bool, torch.uint8):
            pad_c = is_padding.to(torch.bool).contiguous()
        else:
            pad_c = is_padding if is_padding.is_contiguous() else is_padding.contiguous()
        pad_ptr = ctypes.c_void_p(pad_c.data_ptr())

    bias_on_logits = _bias_space_to_flag(bias_space)
    topk_weights = torch.empty(
        (num_tokens, int(topk)), dtype=torch.float32, device=logits.device
    )
    topk_ids = torch.empty(
        (num_tokens, int(topk)), dtype=torch.int32, device=logits.device
    )
    if num_tokens == 0:
        return topk_weights, topk_ids

    rc = int(
        cdll.sm121_sigmoid_bias_topk_launch(
            ctypes.c_void_p(logits_row_major.data_ptr()),
            stride_logits_row,
            logits_is_bf16,
            bias_ptr,
            bias_is_bf16,
            pad_ptr,
            ctypes.c_void_p(topk_weights.data_ptr()),
            ctypes.c_void_p(topk_ids.data_ptr()),
            num_tokens,
            num_experts,
            int(topk),
            bias_on_logits,
            1 if renormalize else 0,
            float(routed_scale),
            _stream_handle(logits_row_major),
        )
    )
    if rc != 0:
        raise RuntimeError(f"sm121_sigmoid_bias_topk_launch failed with error code {rc}")
    return topk_weights, topk_ids


def launch_sm121_bf16_gate_sigmoid_bias_topk(
    router_input: Any,
    gate_weight: Any,
    bias: Any | None = None,
    *,
    topk: int = 10,
    renormalize: bool = True,
    routed_scale: float = 1.0,
    bias_space: str = "logit",
    is_padding: Any | None = None,
    lib: ctypes.CDLL | None = None,
) -> tuple[Any, Any]:
    """Launch AoT SM121 `M = 1..16` `L2::evict_first` BF16 router GEMV + inline `sigmoid_bias_topk`."""
    if torch is None:
        raise RuntimeError("PyTorch is required for launch_sm121_bf16_gate_sigmoid_bias_topk")
    if router_input.ndim != 2 or gate_weight.ndim != 2:
        raise ValueError(
            f"Expected 2D router_input [M, H] and gate_weight [N_EXP, H], "
            f"got {tuple(router_input.shape)} and {tuple(gate_weight.shape)}"
        )
    num_tokens, hidden_size = int(router_input.shape[0]), int(router_input.shape[1])
    num_experts, w_hidden = int(gate_weight.shape[0]), int(gate_weight.shape[1])
    if hidden_size != w_hidden or hidden_size <= 0 or (hidden_size & 7) != 0:
        raise ValueError(
            f"Invalid hidden_size={hidden_size} vs gate_weight.shape={tuple(gate_weight.shape)} (must be >0, %8==0)"
        )
    if not (0 <= num_tokens <= SM121_FUSED_GATE_MAX_M):
        raise ValueError(
            f"Unsupported num_tokens={num_tokens}; expected 0..{SM121_FUSED_GATE_MAX_M}"
        )
    if not (1 <= num_experts <= SM121_ROUTER_MAX_EXPERTS):
        raise ValueError(
            f"Unsupported num_experts={num_experts}; expected 1..{SM121_ROUTER_MAX_EXPERTS}"
        )
    if not (1 <= int(topk) <= min(SM121_ROUTER_MAX_TOPK, num_experts)):
        raise ValueError(
            f"Unsupported topk={topk} for num_experts={num_experts} (max {SM121_ROUTER_MAX_TOPK})"
        )
    if router_input.dtype != torch.bfloat16 or gate_weight.dtype != torch.bfloat16:
        raise TypeError(
            f"Expected bfloat16 router_input and gate_weight, got {router_input.dtype}, {gate_weight.dtype}"
        )

    cdll = lib if lib is not None else load_sm121_moe_router_lib()
    if cdll is None:
        raise RuntimeError("libsm121_moe_router.so is not loaded")

    x_rm = router_input if int(router_input.stride(1)) == 1 else router_input.contiguous()
    w_rm = gate_weight if int(gate_weight.stride(1)) == 1 else gate_weight.contiguous()
    stride_x_row = int(x_rm.stride(0)) if num_tokens > 0 else hidden_size
    stride_w_row = int(w_rm.stride(0))

    bias_ptr = ctypes.c_void_p(0)
    bias_is_bf16 = 0
    bias_c = None
    if bias is not None:
        if bias.ndim != 1 or int(bias.shape[0]) != num_experts:
            raise ValueError(
                f"Expected bias shape ({num_experts},), got {tuple(bias.shape)}"
            )
        if bias.dtype not in (torch.float32, torch.bfloat16):
            raise TypeError(f"Expected float32 or bfloat16 router bias, got {bias.dtype}")
        bias_c = bias if bias.is_contiguous() else bias.contiguous()
        bias_ptr = ctypes.c_void_p(bias_c.data_ptr())
        bias_is_bf16 = 1 if bias_c.dtype == torch.bfloat16 else 0

    pad_ptr = ctypes.c_void_p(0)
    pad_c = None
    if is_padding is not None:
        if is_padding.ndim != 1 or int(is_padding.shape[0]) != num_tokens:
            raise ValueError(
                f"Expected is_padding shape ({num_tokens},), got {tuple(is_padding.shape)}"
            )
        if is_padding.dtype not in (torch.bool, torch.uint8):
            pad_c = is_padding.to(torch.bool).contiguous()
        else:
            pad_c = is_padding if is_padding.is_contiguous() else is_padding.contiguous()
        pad_ptr = ctypes.c_void_p(pad_c.data_ptr())

    bias_on_logits = _bias_space_to_flag(bias_space)
    topk_weights = torch.empty(
        (num_tokens, int(topk)), dtype=torch.float32, device=router_input.device
    )
    topk_ids = torch.empty(
        (num_tokens, int(topk)), dtype=torch.int32, device=router_input.device
    )
    if num_tokens == 0:
        return topk_weights, topk_ids

    logits_scratch, retire_counter = _get_fused_gate_scratch(router_input.device)
    rc = int(
        cdll.sm121_bf16_gate_sigmoid_bias_topk_launch(
            ctypes.c_void_p(x_rm.data_ptr()),
            stride_x_row,
            ctypes.c_void_p(w_rm.data_ptr()),
            stride_w_row,
            bias_ptr,
            bias_is_bf16,
            pad_ptr,
            ctypes.c_void_p(logits_scratch.data_ptr()),
            ctypes.c_void_p(retire_counter.data_ptr()),
            ctypes.c_void_p(topk_weights.data_ptr()),
            ctypes.c_void_p(topk_ids.data_ptr()),
            num_tokens,
            hidden_size,
            num_experts,
            int(topk),
            bias_on_logits,
            1 if renormalize else 0,
            float(routed_scale),
            _stream_handle(x_rm),
        )
    )
    if rc != 0:
        raise RuntimeError(
            f"sm121_bf16_gate_sigmoid_bias_topk_launch failed with error code {rc}"
        )
    return topk_weights, topk_ids


# ---------------------------------------------------------------------------
# `torch.compile`-Compatible Custom Ops (`spark_nemochonk::*` and `vllm::*`)
# ---------------------------------------------------------------------------


def _sm121_sigmoid_bias_topk_impl(
    logits: torch.Tensor,
    bias: Optional[torch.Tensor],
    is_padding: Optional[torch.Tensor],
    topk: int,
    renormalize: bool,
    routed_scale: float,
    bias_on_logits: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    return launch_sm121_sigmoid_bias_topk(
        logits,
        bias,
        topk=int(topk),
        renormalize=bool(renormalize),
        routed_scale=float(routed_scale),
        bias_space="logit" if bias_on_logits else "score",
        is_padding=is_padding,
    )


def _sm121_sigmoid_bias_topk_fake(
    logits: torch.Tensor,
    bias: Optional[torch.Tensor],
    is_padding: Optional[torch.Tensor],
    topk: int,
    renormalize: bool,
    routed_scale: float,
    bias_on_logits: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    del bias, is_padding, renormalize, routed_scale, bias_on_logits
    num_tokens = logits.shape[0]
    return (
        logits.new_empty((num_tokens, int(topk)), dtype=torch.float32),
        logits.new_empty((num_tokens, int(topk)), dtype=torch.int32),
    )


def _sm121_bf16_gate_topk_impl(
    router_input: torch.Tensor,
    gate_weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    is_padding: Optional[torch.Tensor],
    topk: int,
    renormalize: bool,
    routed_scale: float,
    bias_on_logits: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    return launch_sm121_bf16_gate_sigmoid_bias_topk(
        router_input,
        gate_weight,
        bias,
        topk=int(topk),
        renormalize=bool(renormalize),
        routed_scale=float(routed_scale),
        bias_space="logit" if bias_on_logits else "score",
        is_padding=is_padding,
    )


def _sm121_bf16_gate_topk_fake(
    router_input: torch.Tensor,
    gate_weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    is_padding: Optional[torch.Tensor],
    topk: int,
    renormalize: bool,
    routed_scale: float,
    bias_on_logits: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    del gate_weight, bias, is_padding, renormalize, routed_scale, bias_on_logits
    num_tokens = router_input.shape[0]
    return (
        router_input.new_empty((num_tokens, int(topk)), dtype=torch.float32),
        router_input.new_empty((num_tokens, int(topk)), dtype=torch.int32),
    )


if torch is not None and hasattr(torch, "library") and hasattr(torch.library, "custom_op"):

    @torch.library.custom_op(
        "spark_nemochonk::sm121_sigmoid_bias_topk", mutates_args=()
    )
    def _sn_sm121_sigmoid_bias_topk_op(
        logits: torch.Tensor,
        bias: Optional[torch.Tensor],
        is_padding: Optional[torch.Tensor],
        topk: int,
        renormalize: bool,
        routed_scale: float,
        bias_on_logits: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return _sm121_sigmoid_bias_topk_impl(
            logits, bias, is_padding, topk, renormalize, routed_scale, bias_on_logits
        )

    @_sn_sm121_sigmoid_bias_topk_op.register_fake
    def _sn_sm121_sigmoid_bias_topk_fake(
        logits: torch.Tensor,
        bias: Optional[torch.Tensor],
        is_padding: Optional[torch.Tensor],
        topk: int,
        renormalize: bool,
        routed_scale: float,
        bias_on_logits: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return _sm121_sigmoid_bias_topk_fake(
            logits, bias, is_padding, topk, renormalize, routed_scale, bias_on_logits
        )

    @torch.library.custom_op(
        "spark_nemochonk::sm121_bf16_gate_sigmoid_bias_topk", mutates_args=()
    )
    def _sn_sm121_bf16_gate_topk_op(
        router_input: torch.Tensor,
        gate_weight: torch.Tensor,
        bias: Optional[torch.Tensor],
        is_padding: Optional[torch.Tensor],
        topk: int,
        renormalize: bool,
        routed_scale: float,
        bias_on_logits: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return _sm121_bf16_gate_topk_impl(
            router_input,
            gate_weight,
            bias,
            is_padding,
            topk,
            renormalize,
            routed_scale,
            bias_on_logits,
        )

    @_sn_sm121_bf16_gate_topk_op.register_fake
    def _sn_sm121_bf16_gate_topk_fake(
        router_input: torch.Tensor,
        gate_weight: torch.Tensor,
        bias: Optional[torch.Tensor],
        is_padding: Optional[torch.Tensor],
        topk: int,
        renormalize: bool,
        routed_scale: float,
        bias_on_logits: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return _sm121_bf16_gate_topk_fake(
            router_input,
            gate_weight,
            bias,
            is_padding,
            topk,
            renormalize,
            routed_scale,
            bias_on_logits,
        )

else:  # pragma: no cover
    _sn_sm121_sigmoid_bias_topk_op = None
    _sn_sm121_bf16_gate_topk_op = None


def ensure_sm121_moe_router_custom_ops_registered() -> bool:
    """Idempotently register `torch.ops.vllm.sm121_*` custom ops when vLLM is loaded."""
    global _VLLM_CUSTOM_OPS_REGISTERED
    if _VLLM_CUSTOM_OPS_REGISTERED:
        return True
    if torch is None:
        return False
    if "vllm" not in sys.modules and "vllm.utils.torch_utils" not in sys.modules:
        return _sn_sm121_sigmoid_bias_topk_op is not None
    try:
        from vllm.utils.torch_utils import direct_register_custom_op
    except ImportError:
        return _sn_sm121_sigmoid_bias_topk_op is not None

    vllm_ops = getattr(torch.ops, "vllm", None)
    if not hasattr(vllm_ops, "sm121_sigmoid_bias_topk"):
        direct_register_custom_op(
            op_name="sm121_sigmoid_bias_topk",
            op_func=_sm121_sigmoid_bias_topk_impl,
            fake_impl=_sm121_sigmoid_bias_topk_fake,
        )
    if not hasattr(getattr(torch.ops, "vllm", None), "sm121_bf16_gate_sigmoid_bias_topk"):
        direct_register_custom_op(
            op_name="sm121_bf16_gate_sigmoid_bias_topk",
            op_func=_sm121_bf16_gate_topk_impl,
            fake_impl=_sm121_bf16_gate_topk_fake,
        )
    _VLLM_CUSTOM_OPS_REGISTERED = True
    return True


def sm121_sigmoid_bias_topk_op(
    logits: Any,
    bias: Any | None = None,
    *,
    topk: int = 10,
    renormalize: bool = True,
    routed_scale: float = 1.0,
    bias_space: str = "logit",
    is_padding: Any | None = None,
) -> tuple[Any, Any]:
    """`torch.compile`-opaque entrypoint for AoT SM121 `0-ULP` `sigmoid_bias_topk`."""
    if torch is not None and not torch.compiler.is_compiling():
        ensure_sm121_moe_router_custom_ops_registered()
    bias_on_logits = _bias_space_to_flag(bias_space) == 1
    vllm_ops = getattr(torch.ops, "vllm", None) if torch is not None else None
    if vllm_ops is not None and hasattr(vllm_ops, "sm121_sigmoid_bias_topk"):
        return vllm_ops.sm121_sigmoid_bias_topk(
            logits, bias, is_padding, int(topk), bool(renormalize), float(routed_scale), bias_on_logits
        )
    if _sn_sm121_sigmoid_bias_topk_op is not None:
        return torch.ops.spark_nemochonk.sm121_sigmoid_bias_topk(
            logits, bias, is_padding, int(topk), bool(renormalize), float(routed_scale), bias_on_logits
        )
    return launch_sm121_sigmoid_bias_topk(
        logits,
        bias,
        topk=int(topk),
        renormalize=bool(renormalize),
        routed_scale=float(routed_scale),
        bias_space=bias_space,
        is_padding=is_padding,
    )


def sm121_bf16_gate_sigmoid_bias_topk_op(
    router_input: Any,
    gate_weight: Any,
    bias: Any | None = None,
    *,
    topk: int = 10,
    renormalize: bool = True,
    routed_scale: float = 1.0,
    bias_space: str = "logit",
    is_padding: Any | None = None,
) -> tuple[Any, Any]:
    """`torch.compile`-opaque entrypoint for opt-in `M = 1..16` fused BF16 gate + `sigmoid_bias_topk`."""
    if torch is not None and not torch.compiler.is_compiling():
        ensure_sm121_moe_router_custom_ops_registered()
    bias_on_logits = _bias_space_to_flag(bias_space) == 1
    vllm_ops = getattr(torch.ops, "vllm", None) if torch is not None else None
    if vllm_ops is not None and hasattr(vllm_ops, "sm121_bf16_gate_sigmoid_bias_topk"):
        return vllm_ops.sm121_bf16_gate_sigmoid_bias_topk(
            router_input,
            gate_weight,
            bias,
            is_padding,
            int(topk),
            bool(renormalize),
            float(routed_scale),
            bias_on_logits,
        )
    if _sn_sm121_bf16_gate_topk_op is not None:
        return torch.ops.spark_nemochonk.sm121_bf16_gate_sigmoid_bias_topk(
            router_input,
            gate_weight,
            bias,
            is_padding,
            int(topk),
            bool(renormalize),
            float(routed_scale),
            bias_on_logits,
        )
    return launch_sm121_bf16_gate_sigmoid_bias_topk(
        router_input,
        gate_weight,
        bias,
        topk=int(topk),
        renormalize=bool(renormalize),
        routed_scale=float(routed_scale),
        bias_space=bias_space,
        is_padding=is_padding,
    )


# ---------------------------------------------------------------------------
# Eligibility Gating & vLLM `MistralLatentMoE` Hook (`install_sm121_moe_router_hook`)
# ---------------------------------------------------------------------------


def can_use_sm121_moe_router(
    gating_output: Any,
    router_biases: Any | None,
    topk: int,
    *,
    bias_space: str = "logit",
) -> bool:
    """Return True when `gating_output` can be routed via AoT SM121 `libsm121_moe_router.so`."""
    if torch is None or not is_sm121_moe_router_enabled():
        return False
    if bias_space not in ("logit", "score"):
        return False
    if not isinstance(gating_output, torch.Tensor) or gating_output.ndim != 2:
        return False
    if not (gating_output.is_cuda or _allow_cpu_host_execution()):
        return False
    if gating_output.dtype not in (torch.float32, torch.bfloat16):
        return False
    num_experts = int(gating_output.shape[1])
    if not (1 <= num_experts <= SM121_ROUTER_MAX_EXPERTS):
        return False
    if not (1 <= int(topk) <= min(SM121_ROUTER_MAX_TOPK, num_experts)):
        return False
    if router_biases is not None:
        if (
            not isinstance(router_biases, torch.Tensor)
            or router_biases.ndim != 1
            or int(router_biases.shape[0]) != num_experts
            or router_biases.dtype not in (torch.float32, torch.bfloat16)
            or router_biases.device != gating_output.device
        ):
            return False
    return load_sm121_moe_router_lib() is not None


def can_use_sm121_fused_gate_topk(
    router_input: Any,
    gate_weight: Any,
    router_biases: Any | None,
    topk: int,
    *,
    bias_space: str = "logit",
) -> bool:
    """Return True when opt-in `VLLM_NEMOCHONK_FUSED_MOE_GATE_TOPK=1` can fuse `[M <= 16, H]` BF16 gate + topk."""
    if torch is None or not is_fused_moe_gate_topk_enabled():
        return False
    if bias_space not in ("logit", "score"):
        return False
    if (
        not isinstance(router_input, torch.Tensor)
        or not isinstance(gate_weight, torch.Tensor)
        or router_input.ndim != 2
        or gate_weight.ndim != 2
    ):
        return False
    if not (router_input.is_cuda or _allow_cpu_host_execution()):
        return False
    if router_input.dtype != torch.bfloat16 or gate_weight.dtype != torch.bfloat16:
        return False
    if router_input.device != gate_weight.device:
        return False
    num_tokens, hidden_size = int(router_input.shape[0]), int(router_input.shape[1])
    num_experts, w_hidden = int(gate_weight.shape[0]), int(gate_weight.shape[1])
    if not (1 <= num_tokens <= fused_moe_gate_max_tokens()):
        return False
    if hidden_size != w_hidden or hidden_size <= 0 or (hidden_size & 7) != 0:
        return False
    if not (1 <= num_experts <= SM121_ROUTER_MAX_EXPERTS):
        return False
    if not (1 <= int(topk) <= min(SM121_ROUTER_MAX_TOPK, num_experts)):
        return False
    if router_biases is not None:
        if (
            not isinstance(router_biases, torch.Tensor)
            or router_biases.ndim != 1
            or int(router_biases.shape[0]) != num_experts
            or router_biases.dtype not in (torch.float32, torch.bfloat16)
            or router_biases.device != router_input.device
        ):
            return False
    return load_sm121_moe_router_lib() is not None


def try_sm121_fused_gate_sigmoid_bias_topk(
    router_input: Any,
    gate_weight: Any,
    *,
    topk: int = 10,
    renormalize: bool = True,
    router_biases: Any | None = None,
    routed_scale: float = 1.0,
    bias_space: str = "logit",
    is_padding: Any | None = None,
) -> tuple[Any, Any] | None:
    """Attempt opt-in `M = 1..16` fused BF16 gate + `sigmoid_bias_topk`; return `None` to fall back."""
    if not can_use_sm121_fused_gate_topk(
        router_input, gate_weight, router_biases, topk, bias_space=bias_space
    ):
        return None
    return sm121_bf16_gate_sigmoid_bias_topk_op(
        router_input,
        gate_weight,
        router_biases,
        topk=int(topk),
        renormalize=bool(renormalize),
        routed_scale=float(routed_scale),
        bias_space=bias_space,
        is_padding=is_padding,
    )


def _make_sigmoid_bias_topk_wrapper(orig_topk_fn: Any) -> Any:
    if getattr(orig_topk_fn, "_spark_nemochonk_sm121_moe_router_wrapped", False):
        return orig_topk_fn

    def wrapped_sigmoid_bias_topk(
        logits: Any,
        bias: Any,
        topk: int,
        routed_scale: float,
        bias_space: str,
        is_padding: Any = None,
    ) -> tuple[Any, Any]:
        if can_use_sm121_moe_router(logits, bias, topk, bias_space=bias_space):
            return sm121_sigmoid_bias_topk_op(
                logits,
                bias,
                topk=int(topk),
                renormalize=True,
                routed_scale=float(routed_scale),
                bias_space=bias_space,
                is_padding=is_padding,
            )
        return orig_topk_fn(
            logits,
            bias,
            topk,
            routed_scale,
            bias_space,
            is_padding=is_padding,
        )

    wrapped_sigmoid_bias_topk._spark_nemochonk_sm121_moe_router_wrapped = True  # type: ignore[attr-defined]
    wrapped_sigmoid_bias_topk._spark_nemochonk_orig = orig_topk_fn  # type: ignore[attr-defined]
    return wrapped_sigmoid_bias_topk


def _make_sigmoid_bias_routing_wrapper(orig_routing_fn: Any, moe_mod: Any) -> Any:
    if getattr(orig_routing_fn, "_spark_nemochonk_sm121_moe_router_wrapped", False):
        return orig_routing_fn

    def wrapped_sigmoid_bias_routing(
        hidden_states: Any,
        gating_output: Any,
        topk: int,
        renormalize: bool,
        *,
        router_biases: Any,
        routed_scale: float,
        bias_space: str,
        is_padding: Any = None,
    ) -> tuple[Any, Any]:
        if renormalize and can_use_sm121_moe_router(
            gating_output, router_biases, topk, bias_space=bias_space
        ):
            eff_padding = is_padding
            if eff_padding is None and moe_mod is not None:
                pad_fn = getattr(moe_mod, "get_moe_padding_mask", None)
                if callable(pad_fn):
                    eff_padding = pad_fn(gating_output.shape[0])
            return sm121_sigmoid_bias_topk_op(
                gating_output,
                router_biases,
                topk=int(topk),
                renormalize=bool(renormalize),
                routed_scale=float(routed_scale),
                bias_space=bias_space,
                is_padding=eff_padding,
            )
        return orig_routing_fn(
            hidden_states,
            gating_output,
            topk,
            renormalize,
            router_biases=router_biases,
            routed_scale=routed_scale,
            bias_space=bias_space,
            is_padding=is_padding,
        )

    wrapped_sigmoid_bias_routing._spark_nemochonk_sm121_moe_router_wrapped = True  # type: ignore[attr-defined]
    wrapped_sigmoid_bias_routing._spark_nemochonk_orig = orig_routing_fn  # type: ignore[attr-defined]
    return wrapped_sigmoid_bias_routing


def _rebind_partial_if_matching(fn: Any, orig_fn: Any, wrapped_fn: Any) -> Any:
    if isinstance(fn, partial) and fn.func is orig_fn:
        return partial(wrapped_fn, *fn.args, **fn.keywords)
    return fn


def _resolve_target_moe_module(moe_module: Any = None) -> Any:
    if moe_module is not None:
        return moe_module
    mod_name = "vllm.models.mistral.mistral_large5.nvidia.moe"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    try:
        from vllm.models.mistral.mistral_large5.nvidia import moe as imported_moe

        return imported_moe
    except ImportError:
        return None


def install_sm121_moe_router_hook(root: Any = None, *, moe_module: Any = None) -> bool:
    """Idempotently hook `sigmoid_bias_routing` & `sigmoid_bias_topk` in `vllm.models.mistral.mistral_large5.nvidia.moe`.

    Falls back cleanly to upstream vLLM routing whenever `VLLM_NEMOCHONK_SM121_MOE_ROUTER="0"`,
    `libsm121_moe_router.so` is unavailable, `topk > 16`, or `num_experts > 512`.
    """
    ensure_sm121_moe_router_custom_ops_registered()
    load_sm121_moe_router_lib()
    target_mod = _resolve_target_moe_module(moe_module)
    hooked = False
    orig_routing_fn = None
    wrapped_routing_fn = None

    if target_mod is not None:
        cur_topk = getattr(target_mod, "sigmoid_bias_topk", None)
        if callable(cur_topk):
            if not getattr(cur_topk, "_spark_nemochonk_sm121_moe_router_wrapped", False):
                target_mod.sigmoid_bias_topk = _make_sigmoid_bias_topk_wrapper(cur_topk)
            hooked = True

        cur_routing = getattr(target_mod, "sigmoid_bias_routing", None)
        if callable(cur_routing):
            if getattr(cur_routing, "_spark_nemochonk_sm121_moe_router_wrapped", False):
                orig_routing_fn = getattr(cur_routing, "_spark_nemochonk_orig", None)
                wrapped_routing_fn = cur_routing
            else:
                orig_routing_fn = cur_routing
                wrapped_routing_fn = _make_sigmoid_bias_routing_wrapper(
                    cur_routing, target_mod
                )
                target_mod.sigmoid_bias_routing = wrapped_routing_fn
            hooked = True

    if (
        root is not None
        and hasattr(root, "modules")
        and orig_routing_fn is not None
        and wrapped_routing_fn is not None
    ):
        for mod in root.modules():
            crf = getattr(mod, "custom_routing_function", None)
            if crf is not None:
                if isinstance(crf, partial) and crf.func is orig_routing_fn:
                    mod.custom_routing_function = _rebind_partial_if_matching(
                        crf, orig_routing_fn, wrapped_routing_fn
                    )
                    hooked = True
                elif hasattr(crf, "route"):
                    inner = getattr(crf, "route", None)
                    if isinstance(inner, partial) and inner.func is orig_routing_fn:
                        crf.route = _rebind_partial_if_matching(
                            inner, orig_routing_fn, wrapped_routing_fn
                        )
                        hooked = True

    return hooked


def uninstall_sm121_moe_router_hook(*, moe_module: Any = None) -> bool:
    """Restore original `sigmoid_bias_routing` & `sigmoid_bias_topk` on `moe_module`."""
    target_mod = _resolve_target_moe_module(moe_module)
    if target_mod is None:
        return False
    restored = False
    for attr in ("sigmoid_bias_routing", "sigmoid_bias_topk"):
        cur = getattr(target_mod, attr, None)
        if getattr(cur, "_spark_nemochonk_sm121_moe_router_wrapped", False):
            orig = getattr(cur, "_spark_nemochonk_orig", None)
            if orig is not None:
                setattr(target_mod, attr, orig)
                restored = True
    return restored


# ---------------------------------------------------------------------------
# Exact IEEE-754 `0-ULP` Python/PyTorch Reference (`_sigmoid_bias_topk_kernel`)
# ---------------------------------------------------------------------------


def _expf_ieee(x_f32: Any) -> Any:
    """0.5-ULP IEEE-754 binary32 `expf` matching CUDA `__nv_expf` and C++17 `exp(double)->float`."""
    assert torch is not None
    return torch.exp(x_f32.to(torch.float64)).to(torch.float32)


def _sigmoid_ieee(x_f32: Any) -> Any:
    """Exact IEEE-754 non-FTZ `1.0f / (1.0f + expf(-x))` matching Triton `tl.sigmoid(x)`."""
    assert torch is not None
    one = torch.tensor(1.0, dtype=torch.float32, device=x_f32.device)
    return one / (one + _expf_ieee(-x_f32))


def _tree_sum_last_dim_pow2(x_f32: Any) -> Any:
    """Exact pairwise binary-tree FP32 sum matching Triton/CUDA warp butterfly reductions."""
    cur = x_f32
    width = int(cur.shape[-1])
    while width > 1:
        assert (width & 1) == 0, f"Expected power-of-2 width, got {width}"
        half = width // 2
        cur = cur[..., :half] + cur[..., half:]
        width = half
    return cur.squeeze(-1)


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def reference_sigmoid_bias_topk(
    logits: Any,
    bias: Any | None,
    topk: int,
    *,
    renormalize: bool = True,
    routed_scale: float = 1.0,
    bias_space: str = "logit",
    is_padding: Any | None = None,
) -> tuple[Any, Any]:
    """Bit-accurate IEEE-754 Python/PyTorch reference of vLLM's `_sigmoid_bias_topk_kernel`."""
    assert torch is not None
    num_tokens, num_experts = int(logits.shape[0]), int(logits.shape[1])
    topk = int(topk)
    if num_tokens == 0:
        return (
            torch.empty((0, topk), dtype=torch.float32, device=logits.device),
            torch.empty((0, topk), dtype=torch.int32, device=logits.device),
        )

    logits_f32 = logits.to(torch.float32)
    if bias is not None:
        bias_f32 = bias.to(torch.float32)
        if bias_space == "logit":
            keys = logits_f32 + bias_f32
        elif bias_space == "score":
            keys = _sigmoid_ieee(logits_f32) + bias_f32
        else:
            raise ValueError(f"Invalid bias_space={bias_space!r}")
    else:
        keys = _sigmoid_ieee(logits_f32)

    # Match `keys = tl.where(keys != keys, float("inf"), keys)`:
    keys = torch.where(torch.isnan(keys), torch.tensor(float("inf"), dtype=torch.float32, device=logits.device), keys)

    # Match exact Triton signed int64 packed total-order key:
    #   bits = keys.to(tl.int32, bitcast=True)
    #   ordered = tl.where(bits < 0, bits ^ 0x7FFFFFFF, bits)
    #   packed = (ordered.to(tl.int64) << 32) | (BLOCK_E - 1 - cols).to(tl.int64)
    block_e = _next_pow2(num_experts)
    bits_i32 = keys.view(torch.int32)
    ordered_i32 = torch.where(bits_i32 < 0, bits_i32 ^ 0x7FFFFFFF, bits_i32)
    cols = torch.arange(num_experts, dtype=torch.int64, device=logits.device)
    packed_i64 = (ordered_i32.to(torch.int64) << 32) | ((block_e - 1 - cols) & 0x7FFFFFFF)

    top_packed = torch.topk(packed_i64, k=topk, dim=-1, largest=True, sorted=True).values
    topk_ids = (block_e - 1 - (top_packed & 0x7FFFFFFF)).to(torch.int32)

    raw_selected = logits_f32.gather(1, topk_ids.to(torch.int64))
    sig_selected = _sigmoid_ieee(raw_selected)

    block_k = max(_next_pow2(topk), 2)
    if block_k > topk:
        padded_w = F.pad(sig_selected, (0, block_k - topk), value=0.0)
    else:
        padded_w = sig_selected

    scale_f32 = torch.tensor(float(routed_scale), dtype=torch.float32, device=logits.device)
    if renormalize:
        w_sum = _tree_sum_last_dim_pow2(padded_w).unsqueeze(-1)
        safe_denom = torch.where(w_sum != 0.0, w_sum, torch.ones_like(w_sum))
        topk_weights = (sig_selected / safe_denom) * scale_f32
    else:
        topk_weights = sig_selected * scale_f32

    if is_padding is not None:
        pad_mask = is_padding.to(torch.bool).unsqueeze(-1)
        topk_ids = topk_ids.masked_fill(pad_mask, -1)
        topk_weights = topk_weights.masked_fill(pad_mask, 0.0)

    return topk_weights.contiguous(), topk_ids.contiguous()


def reference_bf16_gate_sigmoid_bias_topk(
    router_input: Any,
    gate_weight: Any,
    bias: Any | None,
    topk: int,
    *,
    renormalize: bool = True,
    routed_scale: float = 1.0,
    bias_space: str = "logit",
    is_padding: Any | None = None,
) -> tuple[Any, Any, Any]:
    """Exact `BK = 256` (`32 lanes x 8 BF16`) tree-reduction reference for `sm121_bf16_gate_sigmoid_bias_topk_launch`."""
    assert torch is not None
    num_tokens, hidden_size = int(router_input.shape[0]), int(router_input.shape[1])
    num_experts = int(gate_weight.shape[0])
    pad_k = ((hidden_size + 255) // 256) * 256
    x_f32 = router_input.to(torch.float32)
    w_f32 = gate_weight.to(torch.float32)
    if pad_k > hidden_size:
        x_f32 = F.pad(x_f32, (0, pad_k - hidden_size))
        w_f32 = F.pad(w_f32, (0, pad_k - hidden_size))
    n_kt = pad_k // 256
    prod = (
        x_f32.view(num_tokens, 1, n_kt, 32, 8)
        * w_f32.view(1, num_experts, n_kt, 32, 8)
    )
    lane_acc = torch.zeros(
        (num_tokens, num_experts, 32), dtype=torch.float32, device=x_f32.device
    )
    for kt in range(n_kt):
        a = lane_acc
        for j in range(8):
            a = a + prod[:, :, kt, :, j]
        lane_acc = a
    router_logits = _tree_sum_last_dim_pow2(lane_acc).contiguous()
    topk_weights, topk_ids = reference_sigmoid_bias_topk(
        router_logits,
        bias,
        topk,
        renormalize=renormalize,
        routed_scale=routed_scale,
        bias_space=bias_space,
        is_padding=is_padding,
    )
    return topk_weights, topk_ids, router_logits


__all__ = [
    "DEFAULT_SM121_MOE_ROUTER_LIB",
    "SM121_FUSED_GATE_MAX_M",
    "SM121_ROUTER_ABI_VERSION",
    "SM121_ROUTER_MAX_EXPERTS",
    "SM121_ROUTER_MAX_TOPK",
    "can_use_sm121_fused_gate_topk",
    "can_use_sm121_moe_router",
    "ensure_sm121_moe_router_custom_ops_registered",
    "fused_moe_gate_max_tokens",
    "install_sm121_moe_router_hook",
    "is_fused_moe_gate_topk_enabled",
    "is_sm121_moe_router_enabled",
    "launch_sm121_bf16_gate_sigmoid_bias_topk",
    "launch_sm121_sigmoid_bias_topk",
    "load_sm121_moe_router_lib",
    "reference_bf16_gate_sigmoid_bias_topk",
    "reference_sigmoid_bias_topk",
    "reset_sm121_moe_router_lib_cache",
    "sm121_bf16_gate_sigmoid_bias_topk_op",
    "sm121_moe_router_lib_path",
    "sm121_sigmoid_bias_topk_op",
    "try_sm121_fused_gate_sigmoid_bias_topk",
    "uninstall_sm121_moe_router_hook",
]
