# SPDX-License-Identifier: Apache-2.0
"""Sequence-Parallel `WideResidual` + `MistralLatentMoE` Gate/Down Prefill (`M >= 512`, Wave-9 Track 9A).

For prompt prefill chunks (`num_tokens >= VLLM_NEMOCHONK_SP_RESIDUAL_MIN_TOKENS`, default
`512`) when `tp_size > 1`, `pp_size == 1`, `fuse_wide_ar == True`, and outside CUDA-graph
capture:
- Dispatches directly from un-decorated `MistralLarge5ForCausalLM.forward` /
  `MistralLarge5ForConditionalGeneration.forward` to eager `forward_sp_prefill`
  (`0` `@support_torch_compile` guard breaks!).
- Uniform padding `M_pad = ceil(M / tp_size) * tp_size` (`M_shard = M_pad // tp_size`,
  e.g. `2048 -> 2049 = 3 * 683` on `TP=3`):
  * Slices `[:M]` immediately after every `sp_all_gather` BEFORE `self_attn` (GDP
    recurrent state / Sparse-MQA KV cache) and `mlp` so dummy row `2048` never enters
    mixer state or KV cache.
  * Zero-pads `[M : M_pad]` before every `sp_reduce_scatter` and zeroes tail dummy rows
    `[valid_local : M_shard]` on `shortcut_local` before `local_router_logits`
    (`M_shard < 512` padded to `512` for split-K=1 `0-ULP` router GEMM), `SPLocalRouting`
    (`int32[M_shard, 20]` gather), and `routed_expert_down_proj` (`bf16[M_shard, 1536]`
    gather).
- Supports `VLLM_NEMOCHONK_SP_RS_MODE` (default `"sparknet_0ulp"`, fallback `"nccl"`):
  * `"sparknet_0ulp"` slices per-rank scatter tiles into a static `[tile_rows, D]` buffer
    (`tile_rows = 183 = 3 * 61` on `TP=3`, `184 = 4 * 46` on `TP=4` for `D = 5632`) so
    TileLang compiles at most 1 static shape per width `D` and executes strict `0-ULP`
    rank-ordered FP32 accumulation `((f32(r0) + f32(r1)) + f32(r2))` -> single BF16 RNE
    round matching `SparknetOneShotAllReduce`.

Attribution:
- Sequence-parallel residual & `sparknet` one-shot `0-ULP` `reduce_scatter` lineage:
  Christopher Owen (`christopherowen/dgx-spark-networking` & `christopherowen/spark-ds41f`,
  Apache-2.0) and vLLM / Mistral AI (`sp_residual.py`, Apache-2.0).
"""

from __future__ import annotations

from collections.abc import Callable
import contextlib
import logging
import os
from typing import Any

try:
    import torch
    import torch.nn.functional as F
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

ROUTER_MIN_ROWS = 512
_DEFAULT_MAX_COLLECTIVE_BYTES = 2097152  # 2 MiB SparkNet one-shot slot cap

# Cached static `[tile_rows, width]` buffers keyed by (dev_type, dev_idx, tp_rank, dtype, tile_rows, width)
_SP_RS_STATIC_TILE_BUFFERS: dict[tuple[str, int, int, Any, int, int], Any] = {}
# Cached `[m_pad, width]` NCCL pad buffers keyed by (dev_type, dev_idx, tp_rank, dtype, width)
_SP_NCCL_PAD_BUFFERS: dict[tuple[str, int, int, Any, int], Any] = {}
_SP_RS_PREWARMED: set[tuple[str, int, int, int]] = set()
# Cached `(s_roce, ev_fork, ev_done)` high-priority (`priority=-1`) MoE side streams per device
_SP_ROCE_SIDE_STREAMS: dict[tuple[str, int], tuple[Any, Any, Any]] = {}
_SP_PREFILL_STATS: dict[str, int] = {
    "direct_rs_launches": 0,
    "tilelang_rs_fallbacks": 0,
    "nccl_rs_fallbacks": 0,
    "direct_column_alltoall_launches": 0,
    "moe_s_roce_overlap_layers": 0,
    "moe_presliced_up_proj_layers": 0,
    "aot_inplace_wide_reads": 0,
    "aot_inplace_wide_write_reads": 0,
}
_SP_PREFILL_ACTIVATION_LOGGED = False


def _log_sp_prefill_activation_once(
    num_tokens: int,
    *,
    m_pad: int,
    m_shard: int,
    tp_size: int,
    tp_rank: int,
    rs_mode: str | None = None,
) -> None:
    """Emit one INFO line per rank so saved boot/bench logs prove actual SP dispatch."""
    global _SP_PREFILL_ACTIVATION_LOGGED
    if _SP_PREFILL_ACTIVATION_LOGGED:
        return
    _SP_PREFILL_ACTIVATION_LOGGED = True
    logger.info(
        "Spark NemoChonk custom SP prefill active: num_tokens=%d m_pad=%d "
        "m_shard=%d tp_size=%d tp_rank=%d rs_mode=%s min_tokens=%d",
        num_tokens,
        m_pad,
        m_shard,
        tp_size,
        tp_rank,
        rs_mode or os.environ.get("VLLM_NEMOCHONK_SP_RS_MODE", "sparknet_0ulp"),
        sp_residual_min_tokens(),
    )


def is_sp_residual_prefill_enabled() -> bool:
    raw = os.environ.get("VLLM_NEMOCHONK_SP_RESIDUAL_PREFILL", "1")
    return raw.strip().lower() not in ("0", "false", "off", "no", "")


def sp_residual_min_tokens() -> int:
    return max(1, int(os.environ.get("VLLM_NEMOCHONK_SP_RESIDUAL_MIN_TOKENS", "512")))


def sp_rs_mode() -> str:
    mode = os.environ.get("VLLM_NEMOCHONK_SP_RS_MODE", "sparknet_0ulp").strip().lower()
    return mode if mode in ("sparknet_0ulp", "nccl") else "sparknet_0ulp"


def is_sp_direct_rs_enabled() -> bool:
    raw = os.environ.get("VLLM_NEMOCHONK_SP_DIRECT_RS", "1")
    return raw.strip().lower() not in ("0", "false", "off", "no", "")


def is_sp_rs_double_slot_enabled() -> bool:
    raw = os.environ.get("VLLM_NEMOCHONK_SP_RS_DOUBLE_SLOT", "1")
    return raw.strip().lower() not in ("0", "false", "off", "no", "")


def is_sp_moe_overlap_enabled() -> bool:
    raw = os.environ.get("VLLM_NEMOCHONK_SP_MOE_OVERLAP", "1")
    return raw.strip().lower() not in ("0", "false", "off", "no", "")


def clear_sp_prefill_caches() -> None:
    """Clear static tile & pad buffers, side streams, and stats (used by tests)."""
    _SP_RS_STATIC_TILE_BUFFERS.clear()
    _SP_NCCL_PAD_BUFFERS.clear()
    _SP_RS_PREWARMED.clear()
    _SP_ROCE_SIDE_STREAMS.clear()
    for k in _SP_PREFILL_STATS:
        _SP_PREFILL_STATS[k] = 0


def get_sp_prefill_stats() -> dict[str, int]:
    return dict(_SP_PREFILL_STATS)


def compute_sp_padding_geometry(
    num_tokens: int, tp_size: int, tp_rank: int
) -> tuple[int, int, int, int, int]:
    """Return `(m_pad, m_shard, row_start, row_end, valid_local)` for `(num_tokens, tp_size, tp_rank)`."""
    if num_tokens <= 0:
        raise ValueError(f"num_tokens must be > 0, got {num_tokens}")
    if tp_size <= 0 or not (0 <= tp_rank < tp_size):
        raise ValueError(f"invalid tp_rank={tp_rank} for tp_size={tp_size}")
    m_pad = ((num_tokens + tp_size - 1) // tp_size) * tp_size
    m_shard = m_pad // tp_size
    row_start = min(num_tokens, tp_rank * m_shard)
    row_end = min(num_tokens, (tp_rank + 1) * m_shard)
    valid_local = max(0, row_end - row_start)
    return (m_pad, m_shard, row_start, row_end, valid_local)


def compute_sp_rs_tile_rows(
    width: int,
    tp_size: int,
    *,
    max_bytes: int = _DEFAULT_MAX_COLLECTIVE_BYTES,
    elem_bytes: int = 2,
) -> int:
    """Return static `tile_rows` (`183 = 3 * 61` on `TP=3`, `184 = 4 * 46` on `TP=4` for `width=5632`)."""
    if width <= 0 or tp_size <= 1 or elem_bytes <= 0:
        raise ValueError(f"invalid tile geometry width={width}, tp_size={tp_size}")
    row_bytes = width * elem_bytes
    raw_max_rows = max_bytes // row_bytes
    # Align `width == 5632` BF16 ceiling with `VLLM_NEMOCHONK_FUSED_ROCE_MAX_TOKENS` (184)
    # when `max_bytes >= 2 MiB`, yielding `183 = 3 * 61` on TP=3 and `184 = 4 * 46` on TP=4:
    if row_bytes == 5632 * 2 and max_bytes >= _DEFAULT_MAX_COLLECTIVE_BYTES:
        raw_max_rows = min(raw_max_rows, 184)
    tile_rows = (raw_max_rows // tp_size) * tp_size
    if tile_rows < tp_size:
        raise ValueError(
            f"max_bytes={max_bytes} too small for 1 row/rank at width={width}, tp_size={tp_size}"
        )
    return tile_rows


def _dev_key(device: Any) -> tuple[str, int]:
    if torch is None:
        return ("cpu", 0)
    dev = torch.device(device) if not isinstance(device, torch.device) else device
    if dev.type == "cuda":
        idx = int(dev.index) if dev.index is not None else int(torch.cuda.current_device())
        return ("cuda", idx)
    return (str(dev.type), int(dev.index or 0))


def _get_static_rs_tile_buffer(
    device: Any, dtype: Any, tile_rows: int, width: int, *, tp_rank: int = 0
) -> Any:
    dkey = _dev_key(device)
    bkey = (dkey[0], dkey[1], int(tp_rank), dtype, int(tile_rows), int(width))
    buf = _SP_RS_STATIC_TILE_BUFFERS.get(bkey)
    if buf is None:
        buf = torch.zeros((tile_rows, width), dtype=dtype, device=device)
        _SP_RS_STATIC_TILE_BUFFERS[bkey] = buf
    return buf


def _resolve_tp_group() -> Any | None:
    with contextlib.suppress(Exception):
        from vllm.distributed import get_tp_group
        from vllm.distributed.parallel_state import model_parallel_is_initialized

        if model_parallel_is_initialized():
            return get_tp_group()
    return None


def _resolve_roce_comm(tp_group: Any) -> Any | None:
    if tp_group is None:
        return None
    roce_direct = getattr(tp_group, "roce_ar_comm", None)
    if roce_direct is not None:
        return roce_direct
    dev_comm = getattr(tp_group, "device_communicator", None)
    return getattr(dev_comm, "roce_ar_comm", None)


def _is_direct_handle_capable_comm(
    cand: Any,
    *,
    tp_size: int | None = None,
    tp_rank: int | None = None,
) -> bool:
    if cand is None:
        return False
    if not (
        callable(getattr(cand, "direct_handle", None))
        and callable(getattr(cand, "prepare_direct_op", None))
        and callable(getattr(cand, "finish_direct_op", None))
    ):
        return False
    handle = cand.direct_handle()
    if handle is None:
        return False
    if tp_size is not None and int(getattr(handle, "world", -1)) != int(tp_size):
        return False
    if tp_rank is not None and int(getattr(handle, "rank", -1)) != int(tp_rank):
        return False
    return True


def _resolve_direct_sparknet_comm(
    tp_group: Any,
    roce_comm: Any = None,
    *,
    tp_size: int | None = None,
    tp_rank: int | None = None,
) -> Any | None:
    """Return DirectHandle-capable `SparknetOneShotAllReduce` for `(tp_size, tp_rank)` if active."""
    r_comm = roce_comm if roce_comm is not None else _resolve_roce_comm(tp_group)
    for cand in (
        r_comm,
        getattr(r_comm, "_sparknet_comm", None) if r_comm is not None else None,
        getattr(tp_group, "_sparknet_comm", None) if tp_group is not None else None,
    ):
        if _is_direct_handle_capable_comm(cand, tp_size=tp_size, tp_rank=tp_rank):
            return cand
    with contextlib.suppress(Exception):
        from .fused_roce_wideresidual import _resolve_tp_sparknet_comm

        global_cand = _resolve_tp_sparknet_comm()
        if _is_direct_handle_capable_comm(global_cand, tp_size=tp_size, tp_rank=tp_rank):
            return global_cand
    return None


def can_use_sp_direct_rs(
    *,
    tp_group: Any = None,
    roce_comm: Any = None,
    tp_size: int | None = None,
    tp_rank: int | None = None,
) -> bool:
    """Return True when ABI v4 `sparknet_direct_reduce_scatter_0ulp_launch` is ready."""
    if not is_sp_direct_rs_enabled() or torch is None:
        return False
    from .fused_roce_wideresidual import frwr_loaded_abi

    if frwr_loaded_abi() < 4:
        return False
    return (
        _resolve_direct_sparknet_comm(
            tp_group, roce_comm, tp_size=tp_size, tp_rank=tp_rank
        )
        is not None
    )


def _get_sp_roce_side_stream_state(device: Any) -> tuple[Any, Any, Any]:
    dkey = _dev_key(device)
    state = _SP_ROCE_SIDE_STREAMS.get(dkey)
    if state is None:
        s_roce = torch.cuda.Stream(device=device, priority=-1)
        ev_fork = torch.cuda.Event(enable_timing=False)
        ev_done = torch.cuda.Event(enable_timing=False)
        state = (s_roce, ev_fork, ev_done)
        _SP_ROCE_SIDE_STREAMS[dkey] = state
    return state


def _resolve_max_collective_bytes(roce_comm: Any) -> int:
    cap = _DEFAULT_MAX_COLLECTIVE_BYTES
    sparknet_comm = getattr(roce_comm, "_sparknet_comm", roce_comm)
    max_fn = getattr(sparknet_comm, "_max_collective_bytes", None)
    if callable(max_fn):
        with contextlib.suppress(Exception):
            c_val = int(max_fn())
            if c_val > 0:
                cap = min(cap, c_val)
    return cap


def maybe_prewarm_sp_rs_tiles(
    device: Any,
    *,
    tp_group: Any = None,
    widths: tuple[int, ...] = (5632, 1536),
) -> int:
    """Pre-warm static `[tile_rows, width]` `sparknet` `reduce_scatter` TileLang shape(s) once."""
    if torch is None or sp_rs_mode() != "sparknet_0ulp":
        return 0
    if getattr(device, "type", None) == "cuda" and torch.cuda.is_current_stream_capturing():
        return 0
    grp = tp_group if tp_group is not None else _resolve_tp_group()
    if grp is None:
        return 0
    tp_size = int(getattr(grp, "world_size", 1) or 1)
    if tp_size <= 1:
        return 0
    roce_comm = _resolve_roce_comm(grp)
    if roce_comm is None or not callable(getattr(roce_comm, "should_reduce_scatter", None)):
        return 0
    cap_bytes = _resolve_max_collective_bytes(roce_comm)
    dkey = _dev_key(device)
    warmed = 0
    for w in widths:
        tile_rows = compute_sp_rs_tile_rows(w, tp_size, max_bytes=cap_bytes, elem_bytes=2)
        pkey = (dkey[0], dkey[1], tile_rows, int(w))
        if pkey in _SP_RS_PREWARMED:
            continue
        buf = _get_static_rs_tile_buffer(
            device,
            torch.bfloat16,
            tile_rows,
            int(w),
            tp_rank=int(getattr(grp, "rank_in_group", getattr(grp, "rank", 0))),
        )
        buf.zero_()
        if bool(roce_comm.should_reduce_scatter(buf, 0)):
            _ = roce_comm.reduce_scatter(buf, 0)
            _SP_RS_PREWARMED.add(pkey)
            warmed += 1
    return warmed


def sp_all_gather_sliced(
    local_x: Any,
    *,
    num_tokens: int,
    tp_group: Any,
) -> Any:
    """All-gather `[M_shard, D] -> [M_pad, D]` along dim 0 and IMMEDIATELY slice `[:num_tokens]`."""
    contig = local_x if local_x.is_contiguous() else local_x.contiguous()
    ag_fn = getattr(tp_group, "all_gather", None)
    if callable(ag_fn):
        full = ag_fn(contig, dim=0)
    else:
        from vllm.distributed import tensor_model_parallel_all_gather

        full = tensor_model_parallel_all_gather(contig, 0)
    return full[:num_tokens]


def sp_reduce_scatter_padded(
    full_x: Any,
    *,
    num_tokens: int,
    tp_size: int,
    tp_rank: int,
    tp_group: Any,
    roce_comm: Any = None,
    mode: str | None = None,
) -> Any:
    """Zero-pad `[num_tokens : M_pad]` and reduce-scatter `[M_pad, D] -> [M_shard, D]` (`sparknet_0ulp` or `nccl`)."""
    if full_x.ndim != 2 or int(full_x.shape[0]) != num_tokens:
        full_2d = full_x.reshape(num_tokens, -1)
    else:
        full_2d = full_x
    if not full_2d.is_contiguous():
        full_2d = full_2d.contiguous()

    width = int(full_2d.shape[1])
    m_pad, m_shard, _, _, _ = compute_sp_padding_geometry(num_tokens, tp_size, tp_rank)
    eff_mode = sp_rs_mode() if mode is None else mode
    r_comm = roce_comm if roce_comm is not None else _resolve_roce_comm(tp_group)

    if (
        eff_mode == "sparknet_0ulp"
        and is_sp_direct_rs_enabled()
        and full_2d.dtype == torch.bfloat16
        and (width & 7) == 0
    ):
        direct_comm = _resolve_direct_sparknet_comm(
            tp_group, r_comm, tp_size=tp_size, tp_rank=tp_rank
        )
        if direct_comm is not None:
            from .fused_roce_wideresidual import (
                frwr_loaded_abi,
                launch_sparknet_direct_reduce_scatter_0ulp,
            )

            if frwr_loaded_abi() >= 4:
                d_handle = direct_comm.direct_handle()
                cap_bytes = min(
                    int(getattr(d_handle, "slot_bytes", _DEFAULT_MAX_COLLECTIVE_BYTES)),
                    _DEFAULT_MAX_COLLECTIVE_BYTES,
                )
                tile_shard = (
                    compute_sp_rs_tile_rows(
                        width, tp_size, max_bytes=cap_bytes, elem_bytes=2
                    )
                    // tp_size
                )
                direct_out = launch_sparknet_direct_reduce_scatter_0ulp(
                    full_2d,
                    num_tokens=num_tokens,
                    tp_size=tp_size,
                    tp_rank=tp_rank,
                    comm=direct_comm,
                    tile_shard=tile_shard,
                    double_slot=is_sp_rs_double_slot_enabled(),
                    allow_cpu_for_sim=not full_2d.is_cuda,
                )
                if direct_out is not None:
                    _SP_PREFILL_STATS["direct_rs_launches"] += 1
                    return direct_out

    if (
        eff_mode == "sparknet_0ulp"
        and r_comm is not None
        and callable(getattr(r_comm, "should_reduce_scatter", None))
        and callable(getattr(r_comm, "reduce_scatter", None))
    ):
        cap_bytes = _resolve_max_collective_bytes(r_comm)
        elem_bytes = int(full_2d.element_size())
        tile_rows = compute_sp_rs_tile_rows(
            width, tp_size, max_bytes=cap_bytes, elem_bytes=elem_bytes
        )
        tile_shard = tile_rows // tp_size
        tile_buf = _get_static_rs_tile_buffer(
            full_2d.device, full_2d.dtype, tile_rows, width, tp_rank=tp_rank
        )
        if bool(r_comm.should_reduce_scatter(tile_buf, 0)):
            tile_3d = tile_buf.view(tp_size, tile_shard, width)
            out_local = torch.empty(
                (m_shard, width), dtype=full_2d.dtype, device=full_2d.device
            )
            row_stride = int(full_2d.stride(0))
            base_off = int(full_2d.storage_offset())
            for offset in range(0, m_shard, tile_shard):
                chunk = min(tile_shard, m_shard - offset)
                last_global_end = (tp_size - 1) * m_shard + offset + chunk
                if chunk == tile_shard and last_global_end <= num_tokens:
                    # Single vectorized strided copy across all `tp_size` rank shards:
                    strided_view = torch.as_strided(
                        full_2d,
                        size=(tp_size, tile_shard, width),
                        stride=(m_shard * row_stride, row_stride, 1),
                        storage_offset=base_off + offset * row_stride,
                    )
                    tile_3d.copy_(strided_view)
                else:
                    tile_3d.zero_()
                    for dest_r in range(tp_size):
                        g0 = dest_r * m_shard + offset
                        g1 = g0 + chunk
                        valid_n = max(0, min(num_tokens, g1) - g0)
                        if valid_n > 0:
                            tile_3d[dest_r, :valid_n].copy_(full_2d[g0 : g0 + valid_n])
                tile_out = r_comm.reduce_scatter(tile_buf, 0)
                out_local[offset : offset + chunk].copy_(tile_out[:chunk])
            _SP_PREFILL_STATS["tilelang_rs_fallbacks"] += 1
            return out_local

    # Fallback `"nccl"` (`tp_group.reduce_scatter` on contiguous zero-padded `[m_pad, width]`):
    _SP_PREFILL_STATS["nccl_rs_fallbacks"] += 1
    if m_pad == num_tokens:
        padded = full_2d
    else:
        dkey = _dev_key(full_2d.device)
        pkey = (dkey[0], dkey[1], int(tp_rank), full_2d.dtype, width)
        pbuf = _SP_NCCL_PAD_BUFFERS.get(pkey)
        if pbuf is None or int(pbuf.shape[0]) < m_pad:
            pbuf = torch.zeros(
                (max(m_pad, 2056), width), dtype=full_2d.dtype, device=full_2d.device
            )
            _SP_NCCL_PAD_BUFFERS[pkey] = pbuf
        padded = pbuf[:m_pad]
        padded[:num_tokens].copy_(full_2d)
        padded[num_tokens:m_pad].zero_()

    rs_fn = getattr(tp_group, "reduce_scatter", None)
    if callable(rs_fn):
        return rs_fn(padded, dim=0)
    dev_comm = getattr(tp_group, "device_communicator", None)
    if dev_comm is not None and callable(getattr(dev_comm, "reduce_scatter", None)):
        return dev_comm.reduce_scatter(padded, dim=0)
    raise RuntimeError("No reduce_scatter implementation available on tp_group")


class SPLocalRouting:
    """SP-aware MoE custom-routing wrapper gathering packed `int32[M_shard, 2 * topk]` (`0.11 MB` at `M=2048`)."""

    def __init__(
        self,
        route_fn: Callable[..., tuple[Any, Any]],
        gather_override: Callable[[Any, int], Any] | None = None,
    ) -> None:
        self.route = route_fn
        self._gather_override = gather_override

    def __call__(
        self,
        hidden_states: Any,
        gating_output: Any,
        topk: int,
        renormalize: bool,
        **kwargs: Any,
    ) -> tuple[Any, Any]:
        num_tokens = int(hidden_states.shape[0])
        local_rows = int(gating_output.shape[0])
        if local_rows == num_tokens:
            return self.route(
                hidden_states=hidden_states,
                gating_output=gating_output,
                topk=topk,
                renormalize=renormalize,
                **kwargs,
            )
        weights, ids = self.route(
            hidden_states=hidden_states[:local_rows],
            gating_output=gating_output,
            topk=topk,
            renormalize=renormalize,
            **kwargs,
        )
        packed = torch.cat(
            [weights.float().view(torch.int32), ids.to(torch.int32)], dim=1
        ).contiguous()
        if self._gather_override is not None:
            gathered = self._gather_override(packed, num_tokens)
        else:
            tp_grp = _resolve_tp_group()
            if tp_grp is None:
                raise RuntimeError("TP group required for SPLocalRouting gather")
            gathered = sp_all_gather_sliced(
                packed, num_tokens=num_tokens, tp_group=tp_grp
            )
        out_weights = gathered[:, :topk].contiguous().view(torch.float32)
        out_ids = gathered[:, topk : 2 * topk].contiguous()
        return out_weights, out_ids


def ensure_local_moe_router(
    moe_mod: Any,
    *,
    gather_override: Callable[[Any, int], Any] | None = None,
) -> bool:
    """Idempotently wrap `moe_mod.experts.router.custom_routing_function` in `SPLocalRouting` if non-monolithic."""
    experts = getattr(moe_mod, "experts", None)
    if experts is None or bool(getattr(experts, "is_monolithic", False)):
        return False
    router = getattr(experts, "router", None)
    fn = getattr(router, "custom_routing_function", None) if router is not None else None
    if fn is None:
        return False
    if isinstance(fn, SPLocalRouting):
        if gather_override is not None:
            fn._gather_override = gather_override
        return True
    if fn.__class__.__name__ == "LocalRouting" and gather_override is None:
        return True
    inner = getattr(fn, "route", fn)
    router.custom_routing_function = SPLocalRouting(inner, gather_override=gather_override)
    return True


def local_router_logits_0ulp(gate: Any, router_input: Any) -> Any:
    """Compute local `[M_shard, E]` FP32 router logits, padding `M_shard < 512` to `512` so cuBLAS uses split-K=1 (`0-ULP`)."""
    rows = int(router_input.shape[0])
    x = router_input
    if rows < ROUTER_MIN_ROWS:
        x = F.pad(x, (0, 0, 0, ROUTER_MIN_ROWS - rows))
    out = gate(x)
    logits = out[0] if isinstance(out, tuple) else out
    return logits[:rows]


def _model_has_fuse_wide_ar(model: Any) -> bool:
    if bool(getattr(model, "fuse_wide_ar", False)):
        return True
    layers = getattr(model, "layers", None)
    start = int(getattr(model, "start_layer", 0))
    end = int(getattr(model, "end_layer", len(layers) if layers is not None else 0))
    if layers is not None and end > start:
        return bool(getattr(layers[start], "fuse_wide_ar", False))
    return False


def should_use_sp_residual_prefill(
    model: Any,
    num_tokens: int,
    *,
    intermediate_tensors: Any = None,
    tp_group: Any = None,
) -> bool:
    """Return True when a forward step of `num_tokens` should run `forward_sp_prefill`."""
    if not is_sp_residual_prefill_enabled() or torch is None:
        return False
    if num_tokens < sp_residual_min_tokens() or intermediate_tensors is not None:
        return False
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return False
    if not _model_has_fuse_wide_ar(model):
        return False

    # Allow `@support_torch_compile` models to complete their initial startup compile/profile
    # pass once before bypassing `MistralLarge5Model.__call__` on subsequent `M >= 512` prefills:
    if (
        hasattr(model, "do_not_compile")
        and not bool(getattr(model, "do_not_compile", False))
        and not bool(getattr(model, "_nemochonk_normal_fwd_warmed", False))
    ):
        return False

    with contextlib.suppress(Exception):
        import vllm.envs as envs

        if bool(getattr(envs, "VLLM_BATCH_INVARIANT", False)):
            return False

    with contextlib.suppress(Exception):
        from vllm.distributed import get_pp_group
        from vllm.distributed.parallel_state import (
            get_dcp_world_size_and_rank,
            model_parallel_is_initialized,
        )

        if model_parallel_is_initialized():
            if int(get_pp_group().world_size) != 1:
                return False
            if int(get_dcp_world_size_and_rank()[0]) != 1:
                return False

    grp = tp_group if tp_group is not None else _resolve_tp_group()
    if grp is None:
        return False
    tp_size = int(getattr(grp, "world_size", 1) or 1)
    return 1 < tp_size <= 8


@contextlib.contextmanager
def _sp_sublayer_no_allreduce_ctx(model: Any):
    """Ensure no sublayer `RowParallelLinear` or `MoERunner` performs an internal `all_reduce` during SP scatter."""
    toggled_linears: list[Any] = []
    toggled_moe_cfgs: list[Any] = []
    start = int(getattr(model, "start_layer", 0))
    end = int(getattr(model, "end_layer", len(model.layers)))
    for idx in range(start, end):
        layer = model.layers[idx]
        attn = getattr(layer, "self_attn", None)
        o_proj = getattr(attn, "o_proj", None) if attn is not None else None
        if o_proj is not None and bool(getattr(o_proj, "reduce_results", False)):
            o_proj.reduce_results = False
            toggled_linears.append(o_proj)
        mlp = getattr(layer, "mlp", None)
        if mlp is not None:
            se = getattr(mlp, "shared_experts", None)
            w2 = getattr(se, "w2", None) if se is not None else getattr(mlp, "w2", None)
            if w2 is not None and bool(getattr(w2, "reduce_results", False)):
                w2.reduce_results = False
                toggled_linears.append(w2)
            exps = getattr(mlp, "experts", None)
            moe_cfg = getattr(exps, "moe_config", None) if exps is not None else None
            if moe_cfg is not None and not bool(getattr(moe_cfg, "skip_final_all_reduce", True)):
                moe_cfg.skip_final_all_reduce = True
                toggled_moe_cfgs.append(moe_cfg)
    try:
        yield
    finally:
        for lin in toggled_linears:
            lin.reduce_results = True
        for mcfg in toggled_moe_cfgs:
            mcfg.skip_final_all_reduce = False


def sp_wide_reads(
    streams: Any,
    reads: tuple[Any, ...],
    *,
    model: Any = None,
    allow_cpu_for_sim: bool = False,
) -> tuple[Any, tuple[Any, ...]]:
    """Block-0 / final `wide_reads` for SP prefill (`ABI v5` AoT `frwr_local_wideresidual_h5632` when eligible)."""
    custom_wr = getattr(model, "_sp_wide_reads_fn", None) if model is not None else None
    if callable(custom_wr):
        return custom_wr(streams, reads)

    from .fused_roce_wideresidual import (
        is_aot_local_wideresidual_enabled,
        try_local_wideresidual_h5632,
    )

    if is_aot_local_wideresidual_enabled() and torch is not None and isinstance(streams, torch.Tensor):
        aot_res = try_local_wideresidual_h5632(
            streams,
            reads,
            inplace=True,
            allow_cpu_for_sim=allow_cpu_for_sim or not streams.is_cuda,
        )
        if aot_res is not None:
            _SP_PREFILL_STATS["aot_inplace_wide_reads"] += 1
            return (streams, aot_res[1])

    from vllm.models.mistral.mistral_large5.nvidia.wide_residual import wide_reads

    return wide_reads(streams, reads)


def sp_wide_write_reads(
    connection: Any,
    streams: Any,
    update: Any,
    extra_update: Any,
    reads: tuple[Any, ...],
    *,
    model: Any = None,
    reduce_update: bool = False,
    allow_cpu_for_sim: bool = False,
) -> tuple[Any, tuple[Any, ...]]:
    """In-place `[M_shard, 3*H]` FP32 `WideResidual` write+read (`ABI v5` AoT `frwr_local_wideresidual_h5632`)."""
    custom_wr = getattr(model, "_sp_wide_reads_fn", None) if model is not None else None
    if not reduce_update and not callable(custom_wr):
        from .fused_roce_wideresidual import (
            is_aot_local_wideresidual_enabled,
            try_local_wideresidual_h5632,
        )

        if is_aot_local_wideresidual_enabled() and torch is not None and isinstance(streams, torch.Tensor):
            aot_res = try_local_wideresidual_h5632(
                streams,
                reads,
                connection=connection,
                update=update,
                extra_update=extra_update,
                inplace=True,
                allow_cpu_for_sim=allow_cpu_for_sim or not streams.is_cuda,
            )
            if aot_res is not None:
                _SP_PREFILL_STATS["aot_inplace_wide_write_reads"] += 1
                return aot_res

    return connection.write_and_read(
        streams,
        update,
        extra_update,
        reads,
        reduce_update=reduce_update,
    )


def _wide_reads_for_model(
    model: Any,
    streams: Any,
    reads: tuple[Any, ...],
) -> tuple[Any, tuple[Any, ...]]:
    return sp_wide_reads(streams, reads, model=model)


def _strip_wide_read_linear(reads: tuple[Any, ...]) -> tuple[Any, ...]:
    """Strip pre-quantized `linear` target so `WideRead` stores normed BF16 `[M_shard, H]` rows."""
    if not reads:
        return reads
    cls = type(reads[0])
    try:
        return tuple(cls(r.readout, r.norm) for r in reads)
    except TypeError:
        from types import SimpleNamespace

        return tuple(
            SimpleNamespace(readout=r.readout, norm=r.norm, linear=None, store_normed=True)
            for r in reads
        )


def _unpack_linear_out(res: Any) -> Any:
    return res[0] if isinstance(res, tuple) else res


def _up_proj_accepts_presliced_shard(up_proj: Any, col_shard: int) -> bool:
    """Return True when `routed_expert_up_proj` is a `RowParallelLinear` module accepting a `[M, col_shard]` shard."""
    if up_proj is None or col_shard <= 0 or not hasattr(up_proj, "input_is_parallel"):
        return False
    bf12_shape = getattr(up_proj, "_bf12_orig_shape", None)
    if isinstance(bf12_shape, tuple) and len(bf12_shape) == 2:
        return int(bf12_shape[1]) == int(col_shard)
    part_in = getattr(up_proj, "input_size_per_partition", None)
    if part_in is not None:
        return int(part_in) == int(col_shard)
    w = getattr(up_proj, "weight", None)
    if torch is not None and isinstance(w, torch.Tensor) and w.ndim == 2 and w.numel() > 0:
        return int(w.shape[1]) == int(col_shard)
    return bool(getattr(up_proj, "input_is_parallel", False)) or hasattr(
        up_proj, "quant_method"
    )


def _apply_routed_expert_up_proj(
    up_proj: Any,
    x: Any,
    *,
    presliced: bool,
    tp_rank: int,
    col_shard: int,
) -> Any:
    """Execute `routed_expert_up_proj` cleanly across `input_is_parallel=True` and `False` (`0-ULP`)."""
    if presliced:
        if bool(getattr(up_proj, "input_is_parallel", False)):
            return _unpack_linear_out(up_proj(x))
        prev_iip = up_proj.input_is_parallel
        up_proj.input_is_parallel = True
        try:
            return _unpack_linear_out(up_proj(x))
        finally:
            up_proj.input_is_parallel = prev_iip

    if col_shard > 0 and bool(getattr(up_proj, "input_is_parallel", False)):
        x_slice = x[:, tp_rank * col_shard : (tp_rank + 1) * col_shard].contiguous()
        return _unpack_linear_out(up_proj(x_slice))
    return _unpack_linear_out(up_proj(x))


def _execute_sp_moe_overlap(
    mlp: Any,
    *,
    ffn_input: Any,
    shortcut_local: Any,
    use_local_moe: bool,
    num_tokens: int,
    tp_size: int,
    tp_rank: int,
    tp_group: Any,
    roce_comm: Any,
    rs_mode: str | None,
    sp_gather: Callable[[Any], Any],
    sp_scatter: Callable[[Any], Any],
) -> tuple[None, Any]:
    """Overlap `scatter -> routed_expert_norm -> column_alltoall / gather` on `S_roce` (`priority=-1`) with `shared_experts` on `S_main`."""
    if use_local_moe:
        router_logits = local_router_logits_0ulp(mlp.gate, shortcut_local)
        routed_in = _unpack_linear_out(mlp.routed_expert_down_proj(shortcut_local))
        routed_in = sp_gather(routed_in)
    else:
        shortcut_full = sp_gather(shortcut_local)
        router_logits = _unpack_linear_out(mlp.gate(shortcut_full))
        routed_in = _unpack_linear_out(mlp.routed_expert_down_proj(shortcut_full))

    routed_partial = mlp.experts(routed_in, router_logits)
    latent_dim = int(routed_partial.shape[-1])
    col_shard = (latent_dim // tp_size) if (latent_dim % tp_size == 0) else 0
    up_proj = mlp.routed_expert_up_proj
    eff_rs_mode = sp_rs_mode() if rs_mode is None else rs_mode
    direct_comm = (
        _resolve_direct_sparknet_comm(
            tp_group, roce_comm, tp_size=tp_size, tp_rank=tp_rank
        )
        if (eff_rs_mode == "sparknet_0ulp" and is_sp_direct_rs_enabled())
        else None
    )
    want_col_a2a = (
        direct_comm is not None
        and col_shard > 0
        and (col_shard & 7) == 0
        and _up_proj_accepts_presliced_shard(up_proj, col_shard)
    )

    def _run_routed_collectives_and_norm() -> tuple[Any, bool]:
        r_local = sp_scatter(routed_partial)
        r_norm = mlp.routed_expert_norm(r_local)
        if want_col_a2a:
            from .fused_roce_wideresidual import (
                launch_sparknet_direct_column_alltoall_0ulp,
            )

            r_contig = r_norm if r_norm.is_contiguous() else r_norm.contiguous()
            r_sliced = launch_sparknet_direct_column_alltoall_0ulp(
                r_contig,
                num_tokens=num_tokens,
                tp_size=tp_size,
                tp_rank=tp_rank,
                comm=direct_comm,
                allow_cpu_for_sim=not r_contig.is_cuda,
            )
            if r_sliced is not None:
                _SP_PREFILL_STATS["direct_column_alltoall_launches"] += 1
                return (r_sliced, True)
        return (sp_gather(r_norm), False)

    use_cuda_side_stream = (
        isinstance(routed_partial, torch.Tensor)
        and routed_partial.is_cuda
        and torch.cuda.is_available()
        and not torch.cuda.is_current_stream_capturing()
    )
    if use_cuda_side_stream:
        s_roce, ev_fork, ev_done = _get_sp_roce_side_stream_state(routed_partial.device)
        s_main = torch.cuda.current_stream(routed_partial.device)
        ev_fork.record(s_main)
        s_roce.wait_event(ev_fork)
        routed_partial.record_stream(s_roce)
        with torch.cuda.stream(s_roce):
            routed_for_up, presliced = _run_routed_collectives_and_norm()
        ev_done.record(s_roce)
        shared_out = mlp.shared_experts(ffn_input)
        s_main.wait_event(ev_done)
        if isinstance(routed_for_up, torch.Tensor) and routed_for_up.is_cuda:
            routed_for_up.record_stream(s_main)
    else:
        routed_for_up, presliced = _run_routed_collectives_and_norm()
        shared_out = mlp.shared_experts(ffn_input)

    _SP_PREFILL_STATS["moe_s_roce_overlap_layers"] += 1
    if presliced:
        _SP_PREFILL_STATS["moe_presliced_up_proj_layers"] += 1
    routed_up = _apply_routed_expert_up_proj(
        up_proj,
        routed_for_up,
        presliced=presliced,
        tp_rank=tp_rank,
        col_shard=col_shard,
    )
    combined = shared_out + routed_up
    return (None, combined)


def forward_sp_prefill(
    model: Any,
    input_ids: Any,
    positions: Any,
    intermediate_tensors: Any = None,
    inputs_embeds: Any = None,
    *,
    tp_group: Any = None,
    rs_mode: str | None = None,
) -> Any:
    """Execute 52-block Sequence-Parallel `WideResidual` + `MistralLatentMoE` Gate/Down prefill (`0-ULP`)."""
    del intermediate_tensors
    grp = tp_group if tp_group is not None else _resolve_tp_group()
    if grp is None:
        raise RuntimeError("TP group must be initialized for forward_sp_prefill")
    tp_size = int(grp.world_size)
    tp_rank = int(getattr(grp, "rank_in_group", getattr(grp, "rank", 0)))
    roce_comm = _resolve_roce_comm(grp)

    # Support both 1D `[M]` text positions and 2D `[3, M]` Pixtral M-RoPE positions:
    num_tokens = int(positions.shape[-1])
    _m_pad, m_shard, row_start, row_end, valid_local = compute_sp_padding_geometry(
        num_tokens, tp_size, tp_rank
    )
    _log_sp_prefill_activation_once(
        num_tokens,
        m_pad=_m_pad,
        m_shard=m_shard,
        tp_size=tp_size,
        tp_rank=tp_rank,
        rs_mode=rs_mode,
    )

    if inputs_embeds is not None:
        hidden_states = inputs_embeds
    else:
        if input_ids is None:
            raise ValueError("forward_sp_prefill requires either input_ids or inputs_embeds")
        hidden_states = model.embed_input_ids(input_ids)

    orig_prefix = hidden_states.shape[:-1]
    is_2d = hidden_states.ndim == 2
    hidden_size = int(hidden_states.shape[-1])
    flat_h = hidden_states if is_2d else hidden_states.reshape(num_tokens, hidden_size)
    dev = flat_h.device

    # Reset any persisting decode L2 cache window before streaming prefill weights:
    if getattr(dev, "type", None) == "cuda" and torch.cuda.is_available():
        with contextlib.suppress(Exception):
            from .l2_prefetch import L2Prefetcher

            L2Prefetcher.get(dev).maybe_reset_for_prefill(num_tokens)
        if not can_use_sp_direct_rs(
            tp_group=grp, roce_comm=roce_comm, tp_size=tp_size, tp_rank=tp_rank
        ):
            maybe_prewarm_sp_rs_tiles(dev, tp_group=grp)

    # Shard hidden_states to `[m_shard, hidden_size]` BEFORE `.float().repeat(1, 3)`
    # (saves 92.3 MiB peak allocation at M=2048 and keeps dummy tail rows exact 0.0):
    num_streams = int(getattr(model, "num_residual_streams", 3))
    residual_in_fp32 = bool(getattr(model, "residual_in_fp32", True))
    stream_dtype = torch.float32 if residual_in_fp32 else flat_h.dtype
    local_h = torch.zeros((m_shard, hidden_size), dtype=stream_dtype, device=dev)
    if valid_local > 0:
        local_h[:valid_local].copy_(flat_h[row_start:row_end].to(stream_dtype))
    residual_streams = local_h.repeat(1, num_streams)
    del local_h

    def sp_gather(local_x: Any) -> Any:
        return sp_all_gather_sliced(local_x, num_tokens=num_tokens, tp_group=grp)

    def sp_gather_n(local_x: Any, n_rows: int) -> Any:
        return sp_all_gather_sliced(local_x, num_tokens=n_rows, tp_group=grp)

    def sp_scatter(full_x: Any) -> Any:
        return sp_reduce_scatter_padded(
            full_x,
            num_tokens=num_tokens,
            tp_size=tp_size,
            tp_rank=tp_rank,
            tp_group=grp,
            roce_comm=roce_comm,
            mode=rs_mode,
        )

    start_layer = int(getattr(model, "start_layer", 0))
    end_layer = int(getattr(model, "end_layer", len(model.layers)))

    try:
        with _sp_sublayer_no_allreduce_ctx(model):
            block_input: tuple[Any, ...] | None = None
            for idx in range(start_layer, end_layer):
                layer = model.layers[idx]
                if block_input is None:
                    _, block_input = _wide_reads_for_model(
                        model,
                        residual_streams,
                        _strip_wide_read_linear(layer.input_reads()),
                    )

                normed_mixer_local = block_input[0][0]
                assert normed_mixer_local is not None
                # Slice `[:M]` immediately inside `sp_gather` so dummy row NEVER enters GDP or Sparse-MQA!
                gathered_mixer = sp_gather(normed_mixer_local)

                is_lin_attn = bool(
                    getattr(getattr(layer, "spec", None), "is_linear_attention", False)
                    or hasattr(layer.self_attn, "wqkv_gate")
                )
                if is_lin_attn:
                    mixer_partial = layer.self_attn(
                        positions, gathered_mixer, qkv_gate_input=gathered_mixer
                    )
                else:
                    mixer_partial = layer.self_attn(
                        gathered_mixer, normed_hidden_states=gathered_mixer
                    )

                update_local = sp_scatter(mixer_partial)
                connection = layer.attention_wide_residual
                extra_update_local = None

                if layer.mlp is not None:
                    ffn_read = _strip_wide_read_linear(
                        (
                            type(layer.input_reads()[0])(
                                layer.ffn_wide_residual, layer.post_attention_layernorm
                            ),
                        )
                    )
                    residual_streams, (ffn_result,) = sp_wide_write_reads(
                        connection,
                        residual_streams,
                        update_local,
                        None,
                        ffn_read,
                        model=model,
                        reduce_update=False,
                    )
                    normed_ffn_local = ffn_result[0]
                    assert normed_ffn_local is not None
                    ffn_input = sp_gather(normed_ffn_local)
                    connection = layer.ffn_wide_residual

                    is_moe = bool(
                        getattr(getattr(layer, "spec", None), "is_moe", False)
                        or hasattr(layer.mlp, "routed_expert_down_proj")
                    )
                    if is_moe:
                        shortcut_local = block_input[1][0]
                        assert shortcut_local is not None
                        if valid_local < m_shard:
                            if not shortcut_local.is_contiguous():
                                shortcut_local = shortcut_local.clone()
                            shortcut_local[valid_local:].zero_()

                        use_local_moe = ensure_local_moe_router(
                            layer.mlp, gather_override=sp_gather_n
                        )
                        can_overlap_moe = (
                            is_sp_moe_overlap_enabled()
                            and bool(getattr(layer.mlp, "up_sharded", False))
                            and all(
                                hasattr(layer.mlp, attr)
                                for attr in (
                                    "gate",
                                    "routed_expert_down_proj",
                                    "experts",
                                    "routed_expert_norm",
                                    "routed_expert_up_proj",
                                    "shared_experts",
                                )
                            )
                            and not bool(
                                getattr(
                                    getattr(layer.mlp.shared_experts, "w2", None),
                                    "reduce_results",
                                    False,
                                )
                            )
                        )
                        if can_overlap_moe:
                            routed_out, shared_out = _execute_sp_moe_overlap(
                                layer.mlp,
                                ffn_input=ffn_input,
                                shortcut_local=shortcut_local,
                                use_local_moe=use_local_moe,
                                num_tokens=num_tokens,
                                tp_size=tp_size,
                                tp_rank=tp_rank,
                                tp_group=grp,
                                roce_comm=roce_comm,
                                rs_mode=rs_mode,
                                sp_gather=sp_gather,
                                sp_scatter=sp_scatter,
                            )
                        elif use_local_moe:
                            routed_out, shared_out = layer.mlp(
                                ffn_input,
                                shortcut_local,
                                shortcut_local,
                                scatter=sp_scatter,
                                gather_routed=sp_gather,
                            )
                        else:
                            shortcut_full = sp_gather(shortcut_local)
                            routed_out, shared_out = layer.mlp(
                                ffn_input,
                                shortcut_full,
                                shortcut_full,
                                scatter=sp_scatter,
                                gather_routed=None,
                            )
                        shared_local = sp_scatter(shared_out)
                        if routed_out is None:
                            update_local, extra_update_local = shared_local, None
                        else:
                            update_local, extra_update_local = routed_out, shared_local
                    else:
                        mlp_partial = layer.mlp(ffn_input)
                        update_local = sp_scatter(mlp_partial)

                if layer.next_wide_reads is None:
                    if extra_update_local is not None:
                        update_local = update_local + extra_update_local
                    if (
                        (idx + 1) == end_layer
                        and getattr(model, "_sp_wide_reads_fn", None) is None
                        and hasattr(model, "wide_residual_readout")
                        and hasattr(model, "norm")
                    ):
                        fin_reads = _strip_wide_read_linear(
                            (
                                type(layer.input_reads()[0])(
                                    model.wide_residual_readout, model.norm
                                ),
                            )
                        )
                        residual_streams, block_input = sp_wide_write_reads(
                            connection,
                            residual_streams,
                            update_local,
                            None,
                            fin_reads,
                            model=model,
                            reduce_update=False,
                        )
                    else:
                        residual_streams, _ = sp_wide_write_reads(
                            connection,
                            residual_streams,
                            update_local,
                            None,
                            (),
                            model=model,
                            reduce_update=False,
                        )
                        block_input = None
                else:
                    residual_streams, block_input = sp_wide_write_reads(
                        connection,
                        residual_streams,
                        update_local,
                        extra_update_local,
                        _strip_wide_read_linear(layer.next_wide_reads()),
                        model=model,
                        reduce_update=False,
                    )

            if block_input is not None and block_input[0][0] is not None:
                local_final = block_input[0][0]
            else:
                local_final = model.wide_residual_readout.read_normed(
                    residual_streams, model.norm
                )
            final_hidden = sp_gather(local_final)
            return final_hidden if is_2d else final_hidden.reshape(*orig_prefix, hidden_size)
    finally:
        if getattr(dev, "type", None) == "cuda" and torch.cuda.is_available():
            with contextlib.suppress(Exception):
                from .l2_prefetch import join_all_l2_prefetch

                join_all_l2_prefetch()


__all__ = [
    "ROUTER_MIN_ROWS",
    "SPLocalRouting",
    "can_use_sp_direct_rs",
    "clear_sp_prefill_caches",
    "compute_sp_padding_geometry",
    "compute_sp_rs_tile_rows",
    "ensure_local_moe_router",
    "forward_sp_prefill",
    "get_sp_prefill_stats",
    "is_sp_direct_rs_enabled",
    "is_sp_moe_overlap_enabled",
    "is_sp_residual_prefill_enabled",
    "is_sp_rs_double_slot_enabled",
    "local_router_logits_0ulp",
    "maybe_prewarm_sp_rs_tiles",
    "should_use_sp_residual_prefill",
    "sp_all_gather_sliced",
    "sp_reduce_scatter_padded",
    "sp_residual_min_tokens",
    "sp_rs_mode",
    "sp_wide_reads",
    "sp_wide_write_reads",
]
