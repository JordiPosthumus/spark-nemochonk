# SPDX-License-Identifier: Apache-2.0
"""Ahead-of-Time SM121 (GB10) 40-Layer Gated DeltaProduct (GDP) Decode & Spec-Verify Driver.

Replaces the 3-to-4-launch Triton/CuTe decode sequence across NemoChonk-Flash's 40
Gated DeltaProduct layers (`ll_bf16_gemm` + `causal_conv1d_update` or `gdn_decode_prep`,
1-warp `fused_recurrent_gdp_decode_kernel`, and FLA `_LAYER_NORM_FWD_KERNEL` `o_norm`)
with two AoT SM121 CUDA kernels in `/opt/spark-nemochonk/libsm121_gdp.so` (`csrc/sm121_gdp.cu`):

1. `sm121_gdp_prep_kernel` (`Kernel A`, `M = 1..128`):
   - Unifies `W = 1` non-speculative target decode, `W = 2..4` MTP speculative verify,
     and mixed ragged `(W=1, W=3, W=4)` batches (`Earned DraftDepth`).
   - Stages `[BM <= 64, BK = 256]` BF16 `hidden_states` tiles in shared memory so
     `w_decay_beta` (`[H_local * 4, 5632]` BF16) is read ONCE across `M = 1..64` rows
     with deterministic K-reduction order (`0-ULP` batch-invariant), skipping
     `head >= n_valid_heads` on water-filled `TP=3` light layers.
   - Simultaneously updates `conv_state` (`kv_cache[0]`) and computes width-4 causal
     `conv1d + silu` `mixed_qkv` in place, zeroing dummy channels cleanly.
2. `sm121_gdp_recurrent_gated_norm_kernel` (`Kernel B`, `grid = (num_seqs, H_local)`,
   `block = 512` = `16` warps = `64 V-rows x 8 K-lanes`):
   - Holds the full `[64, 128]` FP32 head state in registers (`16` regs/thread),
     immediately writes `0` BF16 and exits on `head >= n_valid_heads` (eliminating
     `448 KiB/seq` dummy FP32 state DRAM traffic on `TP=3` light layers), loads &
     L2-normalizes `q` and `k_{0..U-1}` once in `8.25 KiB` shared memory, runs the
     3 sequential Householder updates via deterministic 3-step sub-warp shuffles
     (`__shfl_xor_sync(..., 4 / 2 / 1)`), snapshots each token's `ssm_state` slot
     (`kv_cache[1]`), and applies fused in-register `RMSNormGated` (`group_size = 64`),
     writing contiguous `[M, H_local * 64]` BF16 `normed_out` directly for `o_proj`.

Attribution:
- Uneven-TP water-filling (`14` padded / `12` valid GDP heads on `TP=3` light layers)
  and `0-ULP` batch-invariant Candidate Process modeled on Christopher Owen's
  `christopherowen/spark-ds41f` and `christopherowen/Sonar` (Apache-2.0).
- Mistral Large 5 / NemoChonk GDP math & state-slot semantics adapted from vLLM
  PR #75326 / Mistral fork PR #15 (vLLM & Mistral AI, Apache-2.0),
  `getrefined/nemochonk-flash-4x-dgx-spark` (Alaistair Jerrom-Smith, Apache-2.0),
  and `local-inference-lab/b12x` (Luke Alonso, Apache-2.0).
"""

from __future__ import annotations

import contextlib
import ctypes
import logging
import math
import os
import re
from typing import Any

try:
    import torch
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - controller hosts without PyTorch
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

from .placement import (
    compute_nemochonk_shard_plan,
    is_balanced_placement_enabled,
    logical_shard_extents,
)
from .tp_padding import compute_tp_geometry

# Resolved to vLLM's opaque `LayerName` type when the GDP hook installs; the
# fallback keeps this module importable on controller hosts without vLLM.
LayerNameType: Any = Any

logger = logging.getLogger(__name__)

_LAYER_IDX_RE = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")

_GDP_LIBS_BY_PATH: dict[str, ctypes.CDLL | None] = {}
_PREP_SCRATCH: dict[tuple[Any, int], Any] = {}
_CUSTOM_OP_REGISTERED = False
_HOOK_INSTALLED = False


def is_sm121_gdp_enabled() -> bool:
    """Return True when `VLLM_NEMOCHONK_SM121_GDP` is enabled (default `'1'`)."""
    raw = os.environ.get("VLLM_NEMOCHONK_SM121_GDP", "1")
    return raw.strip().lower() not in ("0", "false", "off", "no", "")


def is_sm121_gdp_inline_conv_enabled() -> bool:
    """Return True when `VLLM_NEMOCHONK_SM121_GDP_INLINE_CONV` is enabled (default `'1'`)."""
    raw = os.environ.get("VLLM_NEMOCHONK_SM121_GDP_INLINE_CONV", "1")
    return raw.strip().lower() not in ("0", "false", "off", "no", "")


def sm121_gdp_max_tokens() -> int:
    """Maximum total decode/verify tokens `M` dispatched to `libsm121_gdp.so` (default `128`)."""
    return int(os.environ.get("VLLM_NEMOCHONK_SM121_GDP_MAX_M", "128"))


def sm121_gdp_lib_path() -> str:
    return os.environ.get(
        "VLLM_NEMOCHONK_SM121_GDP_LIB",
        "/opt/spark-nemochonk/libsm121_gdp.so",
    )


def _allow_cpu_host_execution() -> bool:
    """Allow CPU tensor dispatch when running M3 offline C++17 host `.so` verification."""
    return os.environ.get("VLLM_NEMOCHONK_SM121_GDP_ALLOW_CPU", "0") == "1"


def _configure_gdp_cdll(lib: ctypes.CDLL) -> bool:
    lib.sm121_gdp_abi_version.argtypes = []
    lib.sm121_gdp_abi_version.restype = ctypes.c_int
    base_abi = int(lib.sm121_gdp_abi_version())
    if base_abi not in (1, 2):
        return False
    abi = base_abi
    if hasattr(lib, "sgdp_abi_version"):
        lib.sgdp_abi_version.argtypes = []
        lib.sgdp_abi_version.restype = ctypes.c_int
        sgdp_abi = int(lib.sgdp_abi_version())
        if sgdp_abi not in (1, 2):
            return False
        abi = max(abi, sgdp_abi)

    vp = ctypes.c_void_p
    ci = ctypes.c_int
    ci64 = ctypes.c_int64
    cf = ctypes.c_float

    prep_v1_args = [
        vp, ci64,
        vp, ci64, ci64, ci64,
        vp, vp, ci64,
        vp, vp,
        vp, ci64,
        vp, ci64,
        vp, ci64,
        ci, ci, ci, ci, ci, ci, ci, ci, ci, ci,
        vp,
    ]
    lib.sm121_gdp_prep_launch.argtypes = prep_v1_args
    lib.sm121_gdp_prep_launch.restype = ci

    rec_v1_args = [
        vp, ci64, ci64,
        vp, ci64, ci64, ci64,
        vp, ci64, ci64, ci64,
        vp, ci64,
        vp, ci64, ci64,
        vp, ci64, ci64, ci64,
        ci,
        vp, ci,
        vp, ci,
        vp, ci,
        vp, ci64, ci64, ci64,
        vp, ci64, ci64,
        vp, vp,
        vp, ci64,
        ci, ci, ci, ci, ci, ci, ci, ci, ci,
        cf, ci, cf, ci, cf, ci,
        vp,
    ]
    lib.sm121_gdp_recurrent_gated_norm_launch.argtypes = rec_v1_args
    lib.sm121_gdp_recurrent_gated_norm_launch.restype = ci

    if abi >= 2:
        lib.sm121_gdp_prep_v2_launch.argtypes = prep_v1_args[:-1] + [ci, vp]
        lib.sm121_gdp_prep_v2_launch.restype = ci

        lib.sm121_gdp_recurrent_gated_norm_v2_launch.argtypes = (
            rec_v1_args[:-1]
            + [
                ci,                 # inline_conv
                vp, ci64,           # mixed_qkv, stride_qkv_tok
                vp, ci64, ci64, ci64,  # conv_state, s_slot, s_dim, s_tok
                vp, vp, ci64,       # conv_weight, conv_slots, stride_conv_slots
                vp,                 # stream
            ]
        )
        lib.sm121_gdp_recurrent_gated_norm_v2_launch.restype = ci

    lib._sm121_gdp_abi = abi  # type: ignore[attr-defined]
    return True


def load_sm121_gdp_lib(explicit_path: str | None = None) -> ctypes.CDLL | None:
    """Load and bind `/opt/spark-nemochonk/libsm121_gdp.so` (or host C++17 test `.so`)."""
    path = explicit_path or sm121_gdp_lib_path()
    if path in _GDP_LIBS_BY_PATH:
        return _GDP_LIBS_BY_PATH[path]
    if not os.path.isfile(path):
        _GDP_LIBS_BY_PATH[path] = None
        return None
    try:
        lib = ctypes.CDLL(path)
        if not _configure_gdp_cdll(lib):
            logger.warning("[sm121_gdp] ABI mismatch in %s", path)
            _GDP_LIBS_BY_PATH[path] = None
            return None
        _GDP_LIBS_BY_PATH[path] = lib
        return lib
    except OSError as exc:
        logger.warning("[sm121_gdp] failed to load %s: %s", path, exc)
        _GDP_LIBS_BY_PATH[path] = None
        return None


def resolve_layer_gdp_valid_heads(
    config: Any,
    prefix: str,
    tp_size: int,
    tp_rank: int,
    *,
    balanced: bool | None = None,
) -> int:
    """Return active (unpadded) local GDP value/key head count for `(prefix, tp_size, tp_rank)`.

    On `TP=3` (`40 -> 42` padded heads = `14` heads/rank), returns `14` on the two
    heavy ranks and `12` on the rotated water-filled light rank.
    """
    eff_tp = max(1, int(tp_size))
    geom = compute_tp_geometry(config, eff_tp)
    local_heads = geom.padded_gdp_heads // eff_tp
    if eff_tp <= 1 or geom.orig_gdp_heads == geom.padded_gdp_heads:
        return local_heads
    if not (0 <= tp_rank < eff_tp):
        raise ValueError(f"Invalid tp_rank={tp_rank} for tp_size={eff_tp}")

    gdp_ext = logical_shard_extents(
        geom.orig_gdp_heads, geom.padded_gdp_heads, eff_tp
    )
    use_balance = (
        is_balanced_placement_enabled() if balanced is None else bool(balanced)
    )
    m = _LAYER_IDX_RE.search(prefix or "")
    if use_balance and m is not None and geom.hybrid_layer_pattern:
        block_idx = int(m.group(1))
        plan = compute_nemochonk_shard_plan(
            eff_tp,
            geom.hybrid_layer_pattern,
            orig_gdp_heads=geom.orig_gdp_heads,
            padded_gdp_heads=geom.padded_gdp_heads,
            orig_dsa_heads=geom.orig_dsa_heads,
            padded_dsa_heads=geom.padded_dsa_heads,
            orig_moe_inter=geom.orig_moe_inter,
            padded_moe_inter=geom.padded_moe_inter,
            orig_mlp_inter=geom.orig_mlp_inter,
            padded_mlp_inter=geom.padded_mlp_inter,
            has_mtp=True,
        )
        perm = plan["gdp"].get(block_idx)
        logical_idx = perm[tp_rank] if perm is not None else tp_rank
    else:
        logical_idx = tp_rank
    return int(gdp_ext[logical_idx])


def _get_prep_scratch(device: Any, min_tokens: int, num_rows: int) -> Any:
    """Return persistent per-device `[max_m, max_rows]` FP32 `decay_beta` workspace."""
    assert torch is not None
    cap_m = max(min_tokens, sm121_gdp_max_tokens(), 64)
    cap_r = max(num_rows, 64)
    key = (device, 0)
    buf = _PREP_SCRATCH.get(key)
    if buf is None or buf.shape[0] < cap_m or buf.shape[1] < cap_r:
        if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            return torch.empty((min_tokens, num_rows), dtype=torch.float32, device=device)
        buf = torch.empty((cap_m, cap_r), dtype=torch.float32, device=device)
        _PREP_SCRATCH[key] = buf
    return buf[:min_tokens, :num_rows]


def _stream_handle(tensor: Any) -> ctypes.c_void_p:
    if torch is not None and isinstance(tensor, torch.Tensor) and tensor.is_cuda:
        return ctypes.c_void_p(torch.cuda.current_stream(tensor.device).cuda_stream)
    return ctypes.c_void_p(0)


def launch_sm121_gdp_prep(
    *,
    mixed_qkv: Any,
    conv_state: Any,
    conv_weight: Any,
    conv_slots: Any,
    hidden_states: Any,
    decay_beta_weight: Any,
    local_v_heads: int,
    n_valid_heads: int,
    num_householder: int,
    head_k_dim: int = 128,
    head_v_dim: int = 64,
    null_block_id: int = 0,
    query_start_loc: Any | None = None,
    num_accepted_tokens: Any | None = None,
    decay_beta_out: Any | None = None,
    conv_in_recurrent: bool = False,
    lib: ctypes.CDLL | None = None,
) -> tuple[Any, Any]:
    """Launch `sm121_gdp_prep_kernel` (in-place conv1d+silu + single-read `w_decay_beta`).

    Returns `(decay, beta_logits)` FP32 zero-copy views of shapes `[M, H_local]` and
    `[M, H_local, num_householder]`.
    """
    assert torch is not None
    clib = lib or load_sm121_gdp_lib()
    if clib is None:
        raise RuntimeError("libsm121_gdp.so is not loaded")

    num_tokens, conv_dim_local = int(mixed_qkv.shape[0]), int(mixed_qkv.shape[1])
    num_seqs = int(conv_slots.shape[0])
    hidden_size = int(hidden_states.shape[1])
    num_rows = int(local_v_heads) * (1 + int(num_householder))

    if (
        mixed_qkv.dtype != torch.bfloat16
        or mixed_qkv.stride(1) != 1
        or conv_state.dtype != torch.bfloat16
        or conv_state.ndim != 3
        or int(conv_state.shape[1]) != conv_dim_local
        or conv_weight.dtype != torch.bfloat16
        or not conv_weight.is_contiguous()
        or tuple(conv_weight.shape) != (conv_dim_local, 4)
        or hidden_states.dtype != torch.bfloat16
        or hidden_states.stride(1) != 1
        or int(hidden_states.shape[0]) < num_tokens
        or decay_beta_weight.dtype != torch.bfloat16
        or decay_beta_weight.stride(1) != 1
        or tuple(decay_beta_weight.shape) != (num_rows, hidden_size)
    ):
        raise ValueError("Unsupported tensor dtype/shape/stride for sm121_gdp_prep_launch")

    if conv_slots.dtype != torch.int32:
        conv_slots = conv_slots.to(torch.int32)
    if query_start_loc is not None:
        if query_start_loc.dtype != torch.int32 or not query_start_loc.is_contiguous():
            query_start_loc = query_start_loc.to(torch.int32).contiguous()
    if num_accepted_tokens is not None:
        if num_accepted_tokens.dtype != torch.int32 or not num_accepted_tokens.is_contiguous():
            num_accepted_tokens = num_accepted_tokens.to(torch.int32).contiguous()

    if decay_beta_out is None:
        decay_beta_out = _get_prep_scratch(hidden_states.device, num_tokens, num_rows)
    else:
        assert (
            decay_beta_out.dtype == torch.float32
            and decay_beta_out.stride(1) == 1
            and int(decay_beta_out.shape[0]) >= num_tokens
            and int(decay_beta_out.shape[1]) >= num_rows
        )

    if int(getattr(clib, "_sm121_gdp_abi", 1)) >= 2 and hasattr(
        clib, "sm121_gdp_prep_v2_launch"
    ):
        rc = clib.sm121_gdp_prep_v2_launch(
            ctypes.c_void_p(mixed_qkv.data_ptr()),
            ctypes.c_int64(int(mixed_qkv.stride(0))),
            ctypes.c_void_p(conv_state.data_ptr()),
            ctypes.c_int64(int(conv_state.stride(0))),
            ctypes.c_int64(int(conv_state.stride(1))),
            ctypes.c_int64(int(conv_state.stride(2))),
            ctypes.c_void_p(conv_weight.data_ptr()),
            ctypes.c_void_p(conv_slots.data_ptr()),
            ctypes.c_int64(int(conv_slots.stride(0))),
            ctypes.c_void_p(query_start_loc.data_ptr()) if query_start_loc is not None else ctypes.c_void_p(0),
            ctypes.c_void_p(num_accepted_tokens.data_ptr()) if num_accepted_tokens is not None else ctypes.c_void_p(0),
            ctypes.c_void_p(hidden_states.data_ptr()),
            ctypes.c_int64(int(hidden_states.stride(0))),
            ctypes.c_void_p(decay_beta_weight.data_ptr()),
            ctypes.c_int64(int(decay_beta_weight.stride(0))),
            ctypes.c_void_p(decay_beta_out.data_ptr()),
            ctypes.c_int64(int(decay_beta_out.stride(0))),
            num_tokens,
            num_seqs,
            hidden_size,
            conv_dim_local,
            int(local_v_heads),
            int(n_valid_heads),
            int(num_householder),
            int(head_k_dim),
            int(head_v_dim),
            int(null_block_id),
            1 if conv_in_recurrent else 0,
            _stream_handle(hidden_states),
        )
    elif conv_in_recurrent:
        raise RuntimeError("libsm121_gdp.so ABI v2 required for conv_in_recurrent")
    else:
        rc = clib.sm121_gdp_prep_launch(
            ctypes.c_void_p(mixed_qkv.data_ptr()),
            ctypes.c_int64(int(mixed_qkv.stride(0))),
            ctypes.c_void_p(conv_state.data_ptr()),
            ctypes.c_int64(int(conv_state.stride(0))),
            ctypes.c_int64(int(conv_state.stride(1))),
            ctypes.c_int64(int(conv_state.stride(2))),
            ctypes.c_void_p(conv_weight.data_ptr()),
            ctypes.c_void_p(conv_slots.data_ptr()),
            ctypes.c_int64(int(conv_slots.stride(0))),
            ctypes.c_void_p(query_start_loc.data_ptr()) if query_start_loc is not None else ctypes.c_void_p(0),
            ctypes.c_void_p(num_accepted_tokens.data_ptr()) if num_accepted_tokens is not None else ctypes.c_void_p(0),
            ctypes.c_void_p(hidden_states.data_ptr()),
            ctypes.c_int64(int(hidden_states.stride(0))),
            ctypes.c_void_p(decay_beta_weight.data_ptr()),
            ctypes.c_int64(int(decay_beta_weight.stride(0))),
            ctypes.c_void_p(decay_beta_out.data_ptr()),
            ctypes.c_int64(int(decay_beta_out.stride(0))),
            num_tokens,
            num_seqs,
            hidden_size,
            conv_dim_local,
            int(local_v_heads),
            int(n_valid_heads),
            int(num_householder),
            int(head_k_dim),
            int(head_v_dim),
            int(null_block_id),
            _stream_handle(hidden_states),
        )
    if rc != 0:
        raise RuntimeError(f"sm121_gdp_prep_launch failed with error {rc}")

    live = decay_beta_out[:num_tokens, :num_rows]
    decay = live[:, :local_v_heads]
    beta_logits = live[:, local_v_heads:].unflatten(-1, (local_v_heads, num_householder))
    return decay, beta_logits


def launch_sm121_gdp_recurrent_gated_norm(
    *,
    q: Any,
    k: Any,
    v: Any,
    gate: Any,
    decay: Any,
    beta_logits: Any,
    a_log: Any,
    dt_bias: Any,
    norm_weight: Any,
    ssm_state: Any,
    state_indices: Any,
    query_start_loc: Any | None = None,
    num_accepted_tokens: Any | None = None,
    normed_out: Any | None = None,
    n_valid_heads: int | None = None,
    null_block_id: int = 0,
    scale: float | None = None,
    decay_lower_bound: float | None = -20.0,
    use_qk_l2norm_in_kernel: bool = True,
    rms_norm_eps: float = 1e-5,
    norm_before_gate: bool = False,
    inline_conv: bool = False,
    mixed_qkv: Any | None = None,
    conv_state: Any | None = None,
    conv_weight: Any | None = None,
    conv_slots: Any | None = None,
    lib: ctypes.CDLL | None = None,
) -> Any:
    """Launch `sm121_gdp_recurrent_gated_norm_kernel` (16-warp full-head recurrent + `RMSNormGated`)."""
    assert torch is not None
    clib = lib or load_sm121_gdp_lib()
    if clib is None:
        raise RuntimeError("libsm121_gdp.so is not loaded")

    total_tokens, local_heads, head_k_dim = (int(x) for x in q.shape)
    num_householder = int(k.shape[2])
    head_v_dim = int(v.shape[3])
    eff_valid_heads = local_heads if n_valid_heads is None else int(n_valid_heads)

    if normed_out is None:
        normed_out = torch.empty(
            (total_tokens, local_heads * head_v_dim),
            dtype=torch.bfloat16,
            device=q.device,
        )
    else:
        assert (
            normed_out.dtype == torch.bfloat16
            and normed_out.stride(-1) == 1
            and int(normed_out.shape[0]) >= total_tokens
            and int(normed_out.shape[1]) == local_heads * head_v_dim
        )

    if total_tokens == 0:
        return normed_out

    if state_indices.dtype != torch.int32:
        state_indices = state_indices.to(torch.int32)
    if state_indices.ndim == 1:
        num_seqs = int(state_indices.shape[0])
        stride_si_seq, stride_si_tok = int(state_indices.stride(0)), 1
    else:
        num_seqs = int(state_indices.shape[0])
        stride_si_seq, stride_si_tok = int(state_indices.stride(0)), int(state_indices.stride(1))

    if query_start_loc is None:
        if num_seqs <= 0 or (total_tokens % num_seqs) != 0:
            raise ValueError(f"total_tokens={total_tokens} not divisible by num_seqs={num_seqs}")
        t_max = total_tokens // num_seqs
    else:
        if query_start_loc.dtype != torch.int32 or not query_start_loc.is_contiguous():
            query_start_loc = query_start_loc.to(torch.int32).contiguous()
        t_max = total_tokens

    if num_accepted_tokens is not None:
        if num_accepted_tokens.dtype != torch.int32 or not num_accepted_tokens.is_contiguous():
            num_accepted_tokens = num_accepted_tokens.to(torch.int32).contiguous()

    if not a_log.is_contiguous():
        a_log = a_log.contiguous()
    if not dt_bias.is_contiguous():
        dt_bias = dt_bias.contiguous()
    if not norm_weight.is_contiguous():
        norm_weight = norm_weight.contiguous()

    if decay.dtype != beta_logits.dtype or decay.dtype not in (torch.float32, torch.bfloat16):
        decay = decay.float()
        beta_logits = beta_logits.float()

    eff_scale = (1.0 / math.sqrt(head_k_dim)) if scale is None else float(scale)
    has_lb = 1 if decay_lower_bound is not None else 0
    lb_val = float(decay_lower_bound) if decay_lower_bound is not None else 0.0

    if inline_conv:
        if int(getattr(clib, "_sm121_gdp_abi", 1)) < 2 or not hasattr(
            clib, "sm121_gdp_recurrent_gated_norm_v2_launch"
        ):
            raise RuntimeError("libsm121_gdp.so ABI v2 required for inline_conv")
        if (
            mixed_qkv is None
            or conv_state is None
            or conv_weight is None
            or conv_slots is None
        ):
            raise ValueError("inline_conv=True requires mixed_qkv, conv_state, conv_weight, conv_slots")
        conv_dim_local = local_heads * (head_k_dim + num_householder * (head_k_dim + head_v_dim))
        if (
            mixed_qkv.dtype != torch.bfloat16
            or mixed_qkv.stride(1) != 1
            or int(mixed_qkv.shape[0]) < total_tokens
            or int(mixed_qkv.shape[1]) != conv_dim_local
            or conv_state.dtype != torch.bfloat16
            or conv_state.ndim != 3
            or int(conv_state.shape[1]) != conv_dim_local
            or conv_weight.dtype != torch.bfloat16
            or not conv_weight.is_contiguous()
            or tuple(conv_weight.shape) != (conv_dim_local, 4)
        ):
            raise ValueError("Unsupported conv tensor dtype/shape/stride for inline_conv")
        if conv_slots.dtype != torch.int32:
            conv_slots = conv_slots.to(torch.int32)
        rc = clib.sm121_gdp_recurrent_gated_norm_v2_launch(
            ctypes.c_void_p(q.data_ptr()),
            ctypes.c_int64(int(q.stride(0))),
            ctypes.c_int64(int(q.stride(1))),
            ctypes.c_void_p(k.data_ptr()),
            ctypes.c_int64(int(k.stride(0))),
            ctypes.c_int64(int(k.stride(1))),
            ctypes.c_int64(int(k.stride(2))),
            ctypes.c_void_p(v.data_ptr()),
            ctypes.c_int64(int(v.stride(0))),
            ctypes.c_int64(int(v.stride(1))),
            ctypes.c_int64(int(v.stride(2))),
            ctypes.c_void_p(gate.data_ptr()),
            ctypes.c_int64(int(gate.stride(0))),
            ctypes.c_void_p(decay.data_ptr()),
            ctypes.c_int64(int(decay.stride(0))),
            ctypes.c_int64(int(decay.stride(1))),
            ctypes.c_void_p(beta_logits.data_ptr()),
            ctypes.c_int64(int(beta_logits.stride(0))),
            ctypes.c_int64(int(beta_logits.stride(1))),
            ctypes.c_int64(int(beta_logits.stride(2))),
            1 if decay.dtype == torch.bfloat16 else 0,
            ctypes.c_void_p(a_log.data_ptr()),
            1 if a_log.dtype == torch.bfloat16 else 0,
            ctypes.c_void_p(dt_bias.data_ptr()),
            1 if dt_bias.dtype == torch.bfloat16 else 0,
            ctypes.c_void_p(norm_weight.data_ptr()),
            1 if norm_weight.dtype == torch.bfloat16 else 0,
            ctypes.c_void_p(ssm_state.data_ptr()),
            ctypes.c_int64(int(ssm_state.stride(0))),
            ctypes.c_int64(int(ssm_state.stride(1))),
            ctypes.c_int64(int(ssm_state.stride(2))),
            ctypes.c_void_p(state_indices.data_ptr()),
            ctypes.c_int64(stride_si_seq),
            ctypes.c_int64(stride_si_tok),
            ctypes.c_void_p(query_start_loc.data_ptr()) if query_start_loc is not None else ctypes.c_void_p(0),
            ctypes.c_void_p(num_accepted_tokens.data_ptr()) if num_accepted_tokens is not None else ctypes.c_void_p(0),
            ctypes.c_void_p(normed_out.data_ptr()),
            ctypes.c_int64(int(normed_out.stride(0))),
            num_seqs,
            total_tokens,
            int(t_max),
            local_heads,
            eff_valid_heads,
            num_householder,
            head_k_dim,
            head_v_dim,
            int(null_block_id),
            ctypes.c_float(eff_scale),
            has_lb,
            ctypes.c_float(lb_val),
            1 if use_qk_l2norm_in_kernel else 0,
            ctypes.c_float(float(rms_norm_eps)),
            1 if norm_before_gate else 0,
            1,
            ctypes.c_void_p(mixed_qkv.data_ptr()),
            ctypes.c_int64(int(mixed_qkv.stride(0))),
            ctypes.c_void_p(conv_state.data_ptr()),
            ctypes.c_int64(int(conv_state.stride(0))),
            ctypes.c_int64(int(conv_state.stride(1))),
            ctypes.c_int64(int(conv_state.stride(2))),
            ctypes.c_void_p(conv_weight.data_ptr()),
            ctypes.c_void_p(conv_slots.data_ptr()),
            ctypes.c_int64(int(conv_slots.stride(0))),
            _stream_handle(q),
        )
    else:
        rc = clib.sm121_gdp_recurrent_gated_norm_launch(
            ctypes.c_void_p(q.data_ptr()),
            ctypes.c_int64(int(q.stride(0))),
            ctypes.c_int64(int(q.stride(1))),
            ctypes.c_void_p(k.data_ptr()),
            ctypes.c_int64(int(k.stride(0))),
            ctypes.c_int64(int(k.stride(1))),
            ctypes.c_int64(int(k.stride(2))),
            ctypes.c_void_p(v.data_ptr()),
            ctypes.c_int64(int(v.stride(0))),
            ctypes.c_int64(int(v.stride(1))),
            ctypes.c_int64(int(v.stride(2))),
            ctypes.c_void_p(gate.data_ptr()),
            ctypes.c_int64(int(gate.stride(0))),
            ctypes.c_void_p(decay.data_ptr()),
            ctypes.c_int64(int(decay.stride(0))),
            ctypes.c_int64(int(decay.stride(1))),
            ctypes.c_void_p(beta_logits.data_ptr()),
            ctypes.c_int64(int(beta_logits.stride(0))),
            ctypes.c_int64(int(beta_logits.stride(1))),
            ctypes.c_int64(int(beta_logits.stride(2))),
            1 if decay.dtype == torch.bfloat16 else 0,
            ctypes.c_void_p(a_log.data_ptr()),
            1 if a_log.dtype == torch.bfloat16 else 0,
            ctypes.c_void_p(dt_bias.data_ptr()),
            1 if dt_bias.dtype == torch.bfloat16 else 0,
            ctypes.c_void_p(norm_weight.data_ptr()),
            1 if norm_weight.dtype == torch.bfloat16 else 0,
            ctypes.c_void_p(ssm_state.data_ptr()),
            ctypes.c_int64(int(ssm_state.stride(0))),
            ctypes.c_int64(int(ssm_state.stride(1))),
            ctypes.c_int64(int(ssm_state.stride(2))),
            ctypes.c_void_p(state_indices.data_ptr()),
            ctypes.c_int64(stride_si_seq),
            ctypes.c_int64(stride_si_tok),
            ctypes.c_void_p(query_start_loc.data_ptr()) if query_start_loc is not None else ctypes.c_void_p(0),
            ctypes.c_void_p(num_accepted_tokens.data_ptr()) if num_accepted_tokens is not None else ctypes.c_void_p(0),
            ctypes.c_void_p(normed_out.data_ptr()),
            ctypes.c_int64(int(normed_out.stride(0))),
            num_seqs,
            total_tokens,
            int(t_max),
            local_heads,
            eff_valid_heads,
            num_householder,
            head_k_dim,
            head_v_dim,
            int(null_block_id),
            ctypes.c_float(eff_scale),
            has_lb,
            ctypes.c_float(lb_val),
            1 if use_qk_l2norm_in_kernel else 0,
            ctypes.c_float(float(rms_norm_eps)),
            1 if norm_before_gate else 0,
            _stream_handle(q),
        )
    if rc != 0:
        raise RuntimeError(f"sm121_gdp_recurrent_gated_norm_launch failed with error {rc}")
    return normed_out


def _resolve_validated_layer_valid_heads(layer: Any) -> int:
    cached = getattr(layer, "_sm121_gdp_n_valid_heads", None)
    if cached is not None:
        return int(cached)

    local_heads = int(layer.local_v_heads)
    tp_size = int(getattr(layer, "tp_size", 1) or 1)
    tp_rank = 0
    if tp_size > 1:
        with contextlib.suppress(Exception):
            from vllm.distributed import get_tensor_model_parallel_rank

            tp_rank = int(get_tensor_model_parallel_rank())

    planned = resolve_layer_gdp_valid_heads(
        getattr(layer, "config", None),
        str(getattr(layer, "prefix", "") or ""),
        tp_size,
        tp_rank,
    )
    planned = max(0, min(local_heads, int(planned)))
    if planned < local_heads and torch is not None:
        o_norm = getattr(layer, "o_norm", None)
        nw = getattr(o_norm, "weight", None)
        if isinstance(nw, torch.Tensor) and not (nw.is_cuda and torch.cuda.is_current_stream_capturing()):
            tail = nw.detach()[planned * int(layer.head_v_dim) :]
            if tail.numel() > 0 and bool((tail != 0).any().item()):
                planned = local_heads
    if not (torch is not None and torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()):
        layer._sm121_gdp_n_valid_heads = planned
    return planned


def maybe_attach_gdp_bf12_tail_prep(layer: Any) -> bool:
    """Track 10C-1: Lazily attach `w_decay_beta` (`[56, 5632]`) onto `wqkv_gate` once BF12-packed."""
    if torch is None or layer is None:
        return False
    wqkv_mod = getattr(layer, "wqkv_gate", None)
    packed = getattr(wqkv_mod, "_bf12_csr_weight", None)
    if wqkv_mod is None or packed is None:
        return False

    from .bf12_lossless import (
        attach_bf12_tail_bf16_projection,
        is_sm121_gdp_fused_prep_enabled,
    )

    if not is_sm121_gdp_fused_prep_enabled():
        return False
    existing = getattr(wqkv_mod, "_bf12_tail_bf16_spec", None)
    if existing is not None:
        return True

    with contextlib.suppress(Exception):
        from vllm.lora.layers import BaseLayerWithLoRA

        if isinstance(getattr(layer, "w_decay_beta", None), BaseLayerWithLoRA):
            return False

    w_db = getattr(getattr(layer, "w_decay_beta", None), "weight", None)
    if not isinstance(w_db, torch.Tensor) or w_db.dtype != torch.bfloat16 or w_db.ndim != 2:
        return False
    if w_db.is_cuda and torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return False

    local_v_heads = int(getattr(layer, "local_v_heads", 0) or 0)
    num_hh = int(getattr(layer, "num_householder", 0) or 0)
    expected_rows = local_v_heads * (1 + num_hh)
    in_k = int(getattr(packed, "in_features", w_db.shape[1]))
    if local_v_heads <= 0 or not (1 <= num_hh <= 4):
        return False
    if tuple(int(d) for d in w_db.shape) != (expected_rows, in_k):
        return False

    n_valid = _resolve_validated_layer_valid_heads(layer)
    return attach_bf12_tail_bf16_projection(
        wqkv_mod,
        w_db,
        n_valid,
        num_householder=num_hh,
        max_m=16,
    )


def can_use_sm121_gdp_decode(
    layer: Any,
    metadata: Any | None = None,
    *,
    device_is_cuda: bool | None = None,
) -> bool:
    """Return True when `layer` and `metadata` are eligible for fused SM121 GDP decode/verify."""
    if not is_sm121_gdp_enabled() or torch is None:
        return False
    if load_sm121_gdp_lib() is None:
        return False

    with contextlib.suppress(Exception):
        from vllm.config import CUDAGraphMode
        from vllm.forward_context import get_forward_context

        fwd_ctx = get_forward_context()
        if fwd_ctx.cudagraph_runtime_mode == CUDAGraphMode.PIECEWISE:
            return False
        if fwd_ctx.attn_metadata is None:
            return False

    if metadata is None and hasattr(layer, "_metadata"):
        with contextlib.suppress(Exception):
            metadata = layer._metadata()

    if metadata is None or int(getattr(metadata, "num_prefills", 0) or 0) > 0:
        return False

    num_dec = int(getattr(metadata, "num_decodes", 0) or 0)
    num_spec = int(getattr(metadata, "num_spec_decodes", 0) or 0)
    if (num_dec > 0) == (num_spec > 0):
        return False

    num_tokens = int(
        getattr(metadata, "num_spec_decode_tokens", 0)
        if num_spec > 0
        else getattr(metadata, "num_actual_tokens", num_dec)
    )
    actual_tokens = int(getattr(metadata, "num_actual_tokens", num_tokens) or num_tokens)
    max_tok = max(num_tokens, actual_tokens)
    if max_tok <= 0 or max_tok > sm121_gdp_max_tokens():
        return False

    if (
        int(getattr(layer, "conv_kernel_size", 0)) != 4
        or int(getattr(layer, "head_k_dim", 0)) != 128
        or int(getattr(layer, "head_v_dim", 0)) != 64
        or int(getattr(layer, "local_k_heads", -1)) != int(getattr(layer, "local_v_heads", -2))
        or not (1 <= int(getattr(layer, "num_householder", 0)) <= 4)
    ):
        return False

    with contextlib.suppress(Exception):
        from vllm.lora.layers import BaseLayerWithLoRA

        if isinstance(layer.w_decay_beta, BaseLayerWithLoRA):
            return False

    w_db = getattr(getattr(layer, "w_decay_beta", None), "weight", None)
    if not isinstance(w_db, torch.Tensor) or w_db.dtype != torch.bfloat16:
        return False

    is_cuda = bool(w_db.is_cuda) if device_is_cuda is None else bool(device_is_cuda)
    if not is_cuda and not _allow_cpu_host_execution():
        return False

    kv_cache = getattr(layer, "kv_cache", None)
    if (
        kv_cache is None
        or len(kv_cache) < 2
        or kv_cache[0].dtype != torch.bfloat16
        or kv_cache[1].dtype != torch.float32
    ):
        return False

    o_norm = getattr(layer, "o_norm", None)
    if (
        o_norm is None
        or getattr(o_norm, "bias", None) is not None
        or int(getattr(o_norm, "group_size", 0) or 0) != 64
        or str(getattr(o_norm, "activation", "silu")) not in ("silu", "swish")
    ):
        return False
    return True


def try_sm121_gdp_decode_and_norm(
    layer: Any,
    mixed_qkv: Any,
    gate: Any,
    hidden_states: Any,
    normed_out: Any,
    metadata: Any | None = None,
) -> bool:
    """Execute fused SM121 GDP prep + 16-warp recurrent + `RMSNormGated` into `normed_out`.

    Returns True when executed, or False so caller falls back to stock Triton + `o_norm`.
    """
    if torch is None:
        return False
    if metadata is None:
        metadata = layer._metadata()
    if not can_use_sm121_gdp_decode(
        layer, metadata, device_is_cuda=bool(hidden_states.is_cuda)
    ):
        return False

    null_block_id = 0
    with contextlib.suppress(Exception):
        from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

        null_block_id = int(NULL_BLOCK_ID)

    num_actual = int(metadata.num_actual_tokens)
    if int(metadata.num_spec_decodes) > 0:
        state_indices = metadata.spec_state_indices_tensor
        query_start_loc = metadata.spec_query_start_loc
        num_accepted = metadata.num_accepted_tokens
        if state_indices is None or query_start_loc is None or num_accepted is None:
            return False
        num_seqs = int(
            min(
                int(state_indices.shape[0]),
                int(query_start_loc.shape[0]) - 1,
                int(num_accepted.shape[0]),
            )
        )
        # In non-FULL-graph eager steps, trim trailing uninitialized buffer rows.
        if num_seqs > int(metadata.num_spec_decodes) and num_actual == int(
            metadata.num_spec_decode_tokens
        ):
            num_seqs = int(metadata.num_spec_decodes)
        state_indices = state_indices[:num_seqs]
        conv_slots = state_indices[:, 0]
        query_start_loc = query_start_loc[: num_seqs + 1]
        num_accepted = num_accepted[:num_seqs]
        num_tokens = max(int(metadata.num_spec_decode_tokens), num_actual)
    else:
        slots = metadata.non_spec_state_indices_tensor
        query_start_loc = metadata.non_spec_query_start_loc
        if slots is None or query_start_loc is None:
            return False
        num_seqs = int(min(int(slots.shape[0]), int(query_start_loc.shape[0]) - 1))
        if num_seqs > int(metadata.num_decodes) and num_actual == int(
            metadata.num_decode_tokens
        ):
            num_seqs = int(metadata.num_decodes)
        conv_slots = slots[:num_seqs]
        state_indices = conv_slots[:, None]
        query_start_loc = query_start_loc[: num_seqs + 1]
        num_accepted = None
        num_tokens = max(int(metadata.num_decode_tokens), num_actual)

    num_tokens = min(num_tokens, int(mixed_qkv.shape[0]), int(normed_out.shape[0]))
    conv_state, conv_weight = layer._conv_state_and_weight()
    ssm_state = layer.kv_cache[1]
    n_valid = _resolve_validated_layer_valid_heads(layer)

    qkv_live = mixed_qkv[:num_tokens]
    gate_live = gate[:num_tokens]
    out_live = normed_out[:num_tokens]

    clib = load_sm121_gdp_lib()
    if clib is None:
        return False

    num_hh = int(layer.num_householder)
    can_inline_conv = (
        is_sm121_gdp_inline_conv_enabled()
        and int(getattr(clib, "_sm121_gdp_abi", 1)) >= 2
        and num_hh <= 3
    )
    if can_inline_conv:
        if int(metadata.num_spec_decodes) == 0:
            max_seqlen_ok = True
        else:
            max_q_meta = getattr(metadata, "max_query_len", None)
            if max_q_meta is not None:
                max_seqlen_ok = int(max_q_meta) <= 4
            elif state_indices.ndim >= 2 and int(state_indices.shape[1]) <= 4:
                max_seqlen_ok = True
            elif not query_start_loc.is_cuda and int(query_start_loc.numel()) >= 2:
                max_seqlen_ok = bool(
                    int((query_start_loc[1:] - query_start_loc[:-1]).max().item()) <= 4
                )
            else:
                max_seqlen_ok = False
        can_inline_conv = max_seqlen_ok

    from .bf12_lossless import (
        get_bf12_tail_bf16_output,
        is_sm121_gdp_fused_prep_enabled,
    )

    maybe_attach_gdp_bf12_tail_prep(layer)
    wqkv_mod = getattr(layer, "wqkv_gate", None)
    local_v_heads = int(layer.local_v_heads)
    num_db_rows = local_v_heads * (1 + num_hh)
    fused_tail: Any = None
    if (
        can_inline_conv
        and bool(getattr(layer, "_nemochonk_wqkv_same_input", True))
        and wqkv_mod is not None
        and getattr(wqkv_mod, "_bf12_csr_weight", None) is not None
        and is_sm121_gdp_fused_prep_enabled()
        and 1 <= num_tokens <= 16
    ):
        fused_tail = get_bf12_tail_bf16_output(wqkv_mod, m=num_tokens)
        if fused_tail is None:
            h_rows = int(hidden_states.reshape(-1, hidden_states.shape[-1]).shape[0])
            if num_tokens < h_rows <= 16:
                tail_all = get_bf12_tail_bf16_output(wqkv_mod, m=h_rows)
                if tail_all is not None:
                    fused_tail = tail_all[:num_tokens]
        if fused_tail is not None and int(fused_tail.shape[1]) < num_db_rows:
            fused_tail = None

    tail_spec = getattr(wqkv_mod, "_bf12_tail_bf16_spec", None) if wqkv_mod is not None else None
    if tail_spec is not None:
        tail_spec.last_m = 0

    if fused_tail is not None:
        # Track 10C-1 + 10C-2: `w_decay_beta` already computed by `wqkv_gate` trailing CTAs
        # and `conv1d + silu` executes inline inside `sm121_gdp_recurrent_gated_norm_v2_launch`
        # -> 0 `sm121_gdp_prep` kernel launches across all 40 GDP layers!
        live_db = fused_tail[:num_tokens, :num_db_rows]
        decay = live_db[:, :local_v_heads]
        beta_logits = live_db[:, local_v_heads:].unflatten(-1, (local_v_heads, num_hh))
    else:
        decay, beta_logits = launch_sm121_gdp_prep(
            mixed_qkv=qkv_live,
            conv_state=conv_state,
            conv_weight=conv_weight,
            conv_slots=conv_slots,
            hidden_states=hidden_states,
            decay_beta_weight=layer.w_decay_beta.weight,
            local_v_heads=local_v_heads,
            n_valid_heads=n_valid,
            num_householder=num_hh,
            head_k_dim=int(layer.head_k_dim),
            head_v_dim=int(layer.head_v_dim),
            null_block_id=null_block_id,
            query_start_loc=query_start_loc,
            num_accepted_tokens=num_accepted,
            conv_in_recurrent=can_inline_conv,
            lib=clib,
        )

    q, k, v = layer._split_qkv(qkv_live)
    launch_sm121_gdp_recurrent_gated_norm(
        q=q,
        k=k,
        v=v,
        gate=gate_live,
        decay=decay,
        beta_logits=beta_logits,
        a_log=layer.A_log,
        dt_bias=layer.dt_bias,
        norm_weight=layer.o_norm.weight,
        ssm_state=ssm_state,
        state_indices=state_indices,
        query_start_loc=query_start_loc,
        num_accepted_tokens=num_accepted,
        normed_out=out_live,
        n_valid_heads=n_valid,
        null_block_id=null_block_id,
        scale=1.0 / math.sqrt(int(layer.head_k_dim)),
        decay_lower_bound=layer.decay_lower_bound,
        use_qk_l2norm_in_kernel=True,
        rms_norm_eps=float(layer.o_norm.eps),
        norm_before_gate=bool(layer.o_norm.norm_before_gate),
        inline_conv=can_inline_conv,
        mixed_qkv=qkv_live if can_inline_conv else None,
        conv_state=conv_state if can_inline_conv else None,
        conv_weight=conv_weight if can_inline_conv else None,
        conv_slots=conv_slots if can_inline_conv else None,
        lib=clib,
    )

    if num_tokens < int(normed_out.shape[0]):
        normed_out[num_tokens:].zero_()
    return True


def _attach_gdp_bf12_tail_under_root(root: Any) -> int:
    if root is None or not hasattr(root, "modules"):
        return 0
    attached = 0
    for mod in root.modules():
        if (
            hasattr(mod, "wqkv_gate")
            and hasattr(mod, "w_decay_beta")
            and hasattr(mod, "o_norm")
        ):
            if maybe_attach_gdp_bf12_tail_prep(mod):
                attached += 1
    return attached


def install_sm121_gdp_hook(root: Any = None) -> bool:
    """Monkey-patch `MistralGDPAttention` (aliased as `MistralLarge5GatedDeltaProduct`) for AoT SM121 GDP."""
    global LayerNameType, _CUSTOM_OP_REGISTERED, _HOOK_INSTALLED
    if root is not None:
        _attach_gdp_bf12_tail_under_root(root)
    if _HOOK_INSTALLED:
        return True
    try:
        from vllm.compilation.breakable_cudagraph import eager_break_during_capture
        from vllm.forward_context import get_forward_context
        from vllm.models.mistral.mistral_large5.nvidia import gdp as gdp_mod
        from vllm.models.mistral.mistral_large5.nvidia.sp_residual import (
            call_row_parallel,
        )
        from vllm.utils.torch_utils import (
            LayerNameType as _VllmLayerNameType,
            _encode_layer_name,
            _resolve_layer_name,
            direct_register_custom_op,
        )
    except ImportError:
        return False
    LayerNameType = _VllmLayerNameType

    cls = getattr(
        gdp_mod,
        "MistralGDPAttention",
        getattr(gdp_mod, "MistralLarge5GatedDeltaProduct", None),
    )
    if cls is None:
        return False
    if not hasattr(gdp_mod, "MistralLarge5GatedDeltaProduct"):
        gdp_mod.MistralLarge5GatedDeltaProduct = cls  # type: ignore[attr-defined]

    if getattr(cls, "_spark_nemochonk_sm121_gdp_hooked", False):
        _HOOK_INSTALLED = True
        return True

    if not _CUSTOM_OP_REGISTERED:

        @eager_break_during_capture
        def mistral_large5_gdp_attention_and_norm(
            mixed_qkv: torch.Tensor,
            gate: torch.Tensor,
            decay: torch.Tensor,
            beta: torch.Tensor,
            hidden_states: torch.Tensor,
            output: torch.Tensor,
            layer_name: LayerNameType,
        ) -> None:
            layer = get_forward_context().no_compile_layers[
                _resolve_layer_name(layer_name)
            ]
            if try_sm121_gdp_decode_and_norm(
                layer, mixed_qkv, gate, hidden_states, output
            ):
                return
            layer._forward_core(mixed_qkv, decay, beta, hidden_states, output)
            normed = layer.o_norm(output, gate)
            if normed.data_ptr() != output.data_ptr():
                output.copy_(normed)

        # `eager_break_during_capture` returns a wrapper whose `__globals__`
        # belong to vLLM, so PyTorch's lazy annotation resolution cannot see
        # this module's `LayerNameType`. Register a plainly-defined typed
        # shim in this module and delegate to the decorated kernel.
        def _gdp_attention_and_norm_vllm_op(
            mixed_qkv: torch.Tensor,
            gate: torch.Tensor,
            decay: torch.Tensor,
            beta: torch.Tensor,
            hidden_states: torch.Tensor,
            output: torch.Tensor,
            layer_name: LayerNameType,
        ) -> None:
            mistral_large5_gdp_attention_and_norm(
                mixed_qkv,
                gate,
                decay,
                beta,
                hidden_states,
                output,
                layer_name,
            )

        direct_register_custom_op(
            op_name="mistral_large5_gdp_attention_and_norm",
            op_func=_gdp_attention_and_norm_vllm_op,
            mutates_args=["output"],
        )
        _CUSTOM_OP_REGISTERED = True

    orig_decay_beta = cls._decay_beta
    orig_forward = cls.forward

    def wrapped_decay_beta(self: Any, hidden_states: Any) -> Any:
        if can_use_sm121_gdp_decode(
            self, device_is_cuda=bool(hidden_states.is_cuda)
        ):
            return hidden_states.new_empty(
                hidden_states.shape[0],
                self.local_v_heads * (1 + self.num_householder),
            )
        return orig_decay_beta(self, hidden_states)

    def wrapped_forward(
        self: Any,
        positions: Any,
        hidden_states: Any,
        qkv_gate_input: Any,
    ) -> Any:
        if not is_sm121_gdp_enabled():
            return orig_forward(self, positions, hidden_states, qkv_gate_input)
        del positions
        maybe_attach_gdp_bf12_tail_prep(self)
        self._nemochonk_wqkv_same_input = bool(
            isinstance(qkv_gate_input, torch.Tensor)
            and isinstance(hidden_states, torch.Tensor)
            and qkv_gate_input.dtype == torch.bfloat16
            and int(qkv_gate_input.data_ptr()) == int(hidden_states.data_ptr())
        )
        qkv_gate, _ = self.wqkv_gate(qkv_gate_input)
        mixed_qkv, gate = qkv_gate.split(
            [
                (self.q_dim + self.k_dim + self.v_dim) // self.tp_size,
                self.output_dim // self.tp_size,
            ],
            dim=-1,
        )
        layer_name = _encode_layer_name(self.prefix)
        is_compiling = bool(
            hasattr(torch, "compiler") and torch.compiler.is_compiling()
        )
        if is_compiling:
            decay_beta = torch.ops.vllm.mistral_large5_gdp_decay_beta(
                hidden_states,
                layer_name=layer_name,
                num_outputs=self.local_v_heads * (1 + self.num_householder),
            )
        else:
            decay_beta = self._decay_beta(hidden_states)

        decay, beta = decay_beta.split(
            [self.local_v_heads, self.local_v_heads * self.num_householder], dim=-1
        )
        output = hidden_states.new_empty(
            hidden_states.shape[0], self.output_dim // self.tp_size
        )
        if is_compiling or hasattr(
            torch.ops.vllm, "mistral_large5_gdp_attention_and_norm"
        ):
            torch.ops.vllm.mistral_large5_gdp_attention_and_norm(
                mixed_qkv,
                gate,
                decay,
                beta,
                hidden_states,
                output,
                layer_name=layer_name,
            )
        else:  # pragma: no cover
            if not try_sm121_gdp_decode_and_norm(
                self, mixed_qkv, gate, hidden_states, output
            ):
                self._forward_core(mixed_qkv, decay, beta, hidden_states, output)
                output.copy_(self.o_norm(output, gate))
        out, _ = call_row_parallel(self.o_proj, output)
        return out

    cls._decay_beta = wrapped_decay_beta
    cls.forward = wrapped_forward
    cls._spark_nemochonk_sm121_gdp_hooked = True
    logger.info(
        "Installed Spark NemoChonk AoT SM121 40-layer GDP fused decode/spec-verify + RMSNormGated hook."
    )
    return True


# ---------------------------------------------------------------------------
# Crystal-Clear PyTorch FP32/BF16 Reference Implementation (`gdp.py` + `gdp_decode_triton.py` + `RMSNormGated`)
# ---------------------------------------------------------------------------


def _expf_ieee(x_f32: Any) -> Any:
    """0.5-ULP IEEE-754 binary32 `expf` matching C++17 `std::exp(float)` (avoids CPU Sleef 1-ULP `u10` polynomial)."""
    return torch.exp(x_f32.to(torch.float64)).to(torch.float32)


def _logf_ieee(x_f32: Any) -> Any:
    """0.5-ULP IEEE-754 binary32 `logf` matching C++17 `std::log(float)`."""
    return torch.log(x_f32.to(torch.float64)).to(torch.float32)


def _tree_sum_last_dim_pow2(x_f32: Any) -> Any:
    """Exact pairwise binary-tree FP32 sum matching warp butterfly reductions over power-of-2 dims."""
    cur = x_f32
    width = int(cur.shape[-1])
    while width > 1:
        assert (width & 1) == 0, f"Expected power-of-2 width, got {width}"
        half = width // 2
        cur = cur[..., :half] + cur[..., half:]
        width = half
    return cur.squeeze(-1)


def reference_gdp_prep(
    *,
    mixed_qkv: Any,
    conv_state: Any,
    conv_weight: Any,
    conv_slots: Any,
    hidden_states: Any,
    decay_beta_weight: Any,
    local_v_heads: int,
    num_householder: int,
    null_block_id: int = 0,
    query_start_loc: Any | None = None,
    num_accepted_tokens: Any | None = None,
) -> tuple[Any, Any]:
    """Exact PyTorch FP32/BF16 reference for `gdp_decode_prep` / `causal_conv1d_update` + `w_decay_beta`."""
    assert torch is not None
    num_tokens, dim = int(mixed_qkv.shape[0]), int(mixed_qkv.shape[1])
    num_seqs = int(conv_slots.shape[0])
    hidden_size = int(hidden_states.shape[1])
    num_rows = int(local_v_heads) * (1 + int(num_householder))

    # 1. Exact deterministic BK=256 (32-lane x 8-elem) FP32 projection `hidden_states[:M] @ decay_beta_weight.T`:
    pad_k = ((hidden_size + 255) // 256) * 256
    x_f32 = hidden_states[:num_tokens].to(torch.float32)
    w_f32 = decay_beta_weight.to(torch.float32)
    if pad_k > hidden_size:
        x_f32 = F.pad(x_f32, (0, pad_k - hidden_size))
        w_f32 = F.pad(w_f32, (0, pad_k - hidden_size))
    n_kt = pad_k // 256
    # Shape: [M, R, n_kt, 32, 8] -> sequential sum over j=0..7, sequential sum over kt=0..n_kt-1, butterfly over 32 lanes:
    prod = (
        x_f32.view(num_tokens, 1, n_kt, 32, 8)
        * w_f32.view(1, num_rows, n_kt, 32, 8)
    )
    lane_acc = torch.zeros((num_tokens, num_rows, 32), dtype=torch.float32, device=x_f32.device)
    for kt in range(n_kt):
        a = lane_acc
        for j in range(8):
            a = a + prod[:, :, kt, :, j]
        lane_acc = a
    proj = _tree_sum_last_dim_pow2(lane_acc)  # [M, num_rows]

    # 2. Width-4 causal conv1d + silu + sliding-window conv_state update in place:
    w_conv = conv_weight.to(torch.float32)  # [dim, 4]
    for seq in range(num_seqs):
        slot = int(conv_slots[seq].item())
        if query_start_loc is not None:
            q_start = int(query_start_loc[seq].item())
            seqlen = int(query_start_loc[seq + 1].item()) - q_start
        else:
            q_start = seq
            seqlen = 1
        offset = (int(num_accepted_tokens[seq].item()) - 1) if num_accepted_tokens is not None else 0
        if seqlen <= 0 or offset < 0 or slot < 0 or slot == int(null_block_id):
            continue

        s0_bf16 = conv_state[slot, :, offset + 0].clone()
        s1_bf16 = conv_state[slot, :, offset + 1].clone()
        s2_bf16 = conv_state[slot, :, offset + 2].clone()
        conv_state[slot, :, 0] = s1_bf16
        conv_state[slot, :, 1] = s2_bf16

        s0 = s0_bf16.to(torch.float32)
        s1 = s1_bf16.to(torch.float32)
        s2 = s2_bf16.to(torch.float32)
        for t in range(seqlen):
            xv_bf16 = mixed_qkv[q_start + t].clone()
            conv_state[slot, :, 2 + t] = xv_bf16
            xv = xv_bf16.to(torch.float32)
            acc = torch.zeros_like(xv)
            acc = acc + s0 * w_conv[:, 0]
            acc = acc + s1 * w_conv[:, 1]
            acc = acc + s2 * w_conv[:, 2]
            acc = acc + xv * w_conv[:, 3]
            out_f = acc / (1.0 + _expf_ieee(-acc))
            mixed_qkv[q_start + t] = out_f.to(torch.bfloat16)
            s0, s1, s2 = s1, s2, xv

    decay = proj[:, :local_v_heads].contiguous()
    beta_logits = proj[:, local_v_heads:].reshape(
        num_tokens, local_v_heads, num_householder
    ).contiguous()
    return decay, beta_logits


def reference_gdp_recurrent_and_rmsnorm_gated(
    *,
    q: Any,
    k: Any,
    v: Any,
    gate: Any,
    decay: Any,
    beta_logits: Any,
    a_log: Any,
    dt_bias: Any,
    norm_weight: Any,
    ssm_state: Any,
    state_indices: Any,
    query_start_loc: Any | None = None,
    num_accepted_tokens: Any | None = None,
    null_block_id: int = 0,
    scale: float | None = None,
    decay_lower_bound: float | None = -20.0,
    use_qk_l2norm_in_kernel: bool = True,
    rms_norm_eps: float = 1e-5,
    norm_before_gate: bool = False,
) -> Any:
    """Exact PyTorch FP32/BF16 reference for `fused_recurrent_gdp_decode` + `RMSNormGated` (`o_norm`)."""
    assert torch is not None
    total_tokens, local_heads, head_k_dim = (int(x) for x in q.shape)
    num_householder = int(k.shape[2])
    head_v_dim = int(v.shape[3])
    eff_scale = (1.0 / math.sqrt(head_k_dim)) if scale is None else float(scale)

    si = state_indices[:, None] if state_indices.ndim == 1 else state_indices
    num_seqs = int(si.shape[0])
    t_max = (total_tokens // num_seqs) if (query_start_loc is None and num_seqs > 0) else total_tokens

    raw_out = torch.zeros(
        (total_tokens, local_heads, head_v_dim), dtype=torch.bfloat16, device=q.device
    )
    invalid_token_mask = torch.ones((total_tokens,), dtype=torch.bool, device=q.device)

    a_exp_all = _expf_ieee(a_log.to(torch.float32))
    dt_b_all = dt_bias.to(torch.float32)

    def _l2norm_128(vec_bf16: Any) -> Any:
        vf = vec_bf16.to(torch.float32)
        if not use_qk_l2norm_in_kernel:
            return vf
        # 32 lanes x 4 elements ((x0^2+x1^2)+(x2^2+x3^2)), then 32-lane butterfly tree sum:
        v4 = vf.view(-1, 32, 4)
        sq = v4 * v4
        lane_s = (sq[..., 0] + sq[..., 1]) + (sq[..., 2] + sq[..., 3])
        tot_sq = _tree_sum_last_dim_pow2(lane_s)
        denom = torch.sqrt(tot_sq + 1e-6).unsqueeze(-1)
        return vf / denom

    def _dot_k128(state_64_128: Any, vec_128: Any) -> Any:
        # 8 key_lanes x 16 sequential elements, then 8-lane butterfly tree sum:
        prod = state_64_128.view(head_v_dim, 8, 16) * vec_128.view(1, 8, 16)
        kl_acc = prod[:, :, 0]
        for i in range(1, 16):
            kl_acc = kl_acc + prod[:, :, i]
        return _tree_sum_last_dim_pow2(kl_acc)

    for seq in range(num_seqs):
        if query_start_loc is not None:
            bos = int(query_start_loc[seq].item())
            eos = int(query_start_loc[seq + 1].item())
        else:
            bos = seq * t_max
            eos = bos + t_max
        seq_len = eos - bos
        if seq_len <= 0:
            continue

        i_read = (int(num_accepted_tokens[seq].item()) - 1) if num_accepted_tokens is not None else 0
        init_slot = int(si[seq, i_read].item()) if i_read >= 0 else -1
        if i_read < 0 or init_slot < 0 or init_slot == int(null_block_id):
            continue

        invalid_token_mask[bos:eos] = False
        for head in range(local_heads):
            h_mat = ssm_state[init_slot, head].to(torch.float32).clone()  # [64, 128]
            a_exp = a_exp_all[head]
            dt_b = dt_b_all[head]

            for pos in range(seq_len):
                tok = bos + pos
                x_dec = decay[tok, head].to(torch.float32) + dt_b
                sp = torch.where(
                    x_dec <= 20.0,
                    _logf_ieee(1.0 + _expf_ieee(x_dec)),
                    x_dec,
                )
                log_dec = -a_exp * sp
                if decay_lower_bound is not None:
                    log_dec = torch.clamp_min(log_dec, float(decay_lower_bound))
                h_mat = h_mat * _expf_ieee(log_dec)

                for u in range(num_householder):
                    ku = _l2norm_128(k[tok, head, u]).squeeze(0)  # [128]
                    bv = v[tok, head, u].to(torch.float32)        # [64]
                    bb = 1.0 / (1.0 + _expf_ieee(-beta_logits[tok, head, u].to(torch.float32)))
                    delta = (bv - _dot_k128(h_mat, ku)) * bb
                    h_mat = h_mat + delta[:, None] * ku[None, :]

                dst_slot = int(si[seq, pos].item())
                if dst_slot >= 0 and dst_slot != int(null_block_id):
                    ssm_state[dst_slot, head].copy_(h_mat)

                qv = _l2norm_128(q[tok, head]).squeeze(0) * float(eff_scale)
                out_v = _dot_k128(h_mat, qv)
                raw_out[tok, head] = out_v.to(torch.bfloat16)

    # Exact `RMSNormGated` (`group_size = 64 == head_v_dim`, `activation = "silu"`):
    x_f32 = raw_out.to(torch.float32)  # [M, H_local, 64]
    z_f32 = gate[:total_tokens].reshape(total_tokens, local_heads, head_v_dim).to(torch.float32)
    w_f32 = norm_weight.reshape(1, local_heads, head_v_dim).to(torch.float32)
    silu_z = z_f32 * (1.0 / (1.0 + _expf_ieee(-z_f32)))

    x_for_var = x_f32 if norm_before_gate else (x_f32 * silu_z)
    # 64-element tree sum: (sq[..., :32] + sq[..., 32:]), then 32-lane butterfly:
    sq64 = x_for_var * x_for_var
    pair32 = sq64[..., :32] + sq64[..., 32:]
    sum64 = _tree_sum_last_dim_pow2(pair32).unsqueeze(-1)
    var = sum64 * (1.0 / float(head_v_dim))
    rstd = 1.0 / torch.sqrt(var + float(rms_norm_eps))
    y = (x_for_var * rstd) * w_f32
    if norm_before_gate:
        y = y * silu_z

    normed = y.reshape(total_tokens, local_heads * head_v_dim).to(torch.bfloat16)
    if bool(invalid_token_mask.any().item()):
        normed[invalid_token_mask] = 0
    return normed


__all__ = [
    "can_use_sm121_gdp_decode",
    "install_sm121_gdp_hook",
    "is_sm121_gdp_enabled",
    "is_sm121_gdp_inline_conv_enabled",
    "launch_sm121_gdp_prep",
    "launch_sm121_gdp_recurrent_gated_norm",
    "load_sm121_gdp_lib",
    "maybe_attach_gdp_bf12_tail_prep",
    "reference_gdp_prep",
    "reference_gdp_recurrent_and_rmsnorm_gated",
    "resolve_layer_gdp_valid_heads",
    "sm121_gdp_lib_path",
    "sm121_gdp_max_tokens",
    "try_sm121_gdp_decode_and_norm",
]
