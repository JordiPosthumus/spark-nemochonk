# SPDX-License-Identifier: Apache-2.0
"""Load-time uneven-TP `trim_padded_moe` for NemoChonk-Flash (`+4.88 GiB/rank` & `-20%` light-shard compute on `TP=3`).

Adapted from Christopher Owen's load-time uneven-TP MoE trimming design in
`christopherowen/spark-ds41f` (commit `408d19a23`, `packages/spark_ds41/spark_ds41/model/moe.py`
`DeepseekV4MoE.trim_padded_moe` and `packages/spark_ds41/spark_ds41/tilelang/moe_experts.py`,
Apache-2.0) for Mistral 5 Flash (`mistralai/NemoChonk-Flash-422B-A24B-Preview`).

On `TP=3`, `moe_intermediate_size` pads `7,168 -> 7,680 = 3 * 2,560` so every rank's
initial shard divides evenly during checkpoint streaming, and deterministic per-layer
water-filling (`placement.py`) rotates the lighter logical shard (`real_intermediate = 2,048`,
with `512` trailing zero-padded columns) across the 3 physical ranks:
- `12` of the `36` trunk MoE layers on every physical rank (`0, 1, 2`), plus
- `1` MTP MoE layer on physical rank `0`.

Because `2,048 = 8 * 256 = 16 * 128` (and similarly `1,024 = 4 * 256` on `TP=5` and
`768 = 3 * 256` on `TP=6..7`) is already an exact multiple of `b12x`'s `256`-column
MXFP4 tiles, `csrc/zero_skip.cu`'s `256`-column tiles, and `BF12+CSR`'s `128`-column
chunks, this module slices off the trailing zero-padded intermediate rows/columns at
load time (`VLLM_NEMOCHONK_TRIM_PADDED_MOE=1`, default `"1"`) across BOTH:
1. **`shared_experts`** (`ClampedReLU2FeedForward` `w1` `[2560, 5632] -> [2048, 5632]`
   and `w2` `[5632, 2560] -> [5632, 2048]`, or gated `gate_up_proj` + `down_proj`,
   supporting both pre-`BF12+CSR` and post-`BF12+CSR` packing), and
2. **`routed_experts` (`B12xExperts`)** (`w13_weight` `[512, 2560, 768] -> [512, 2048, 768]`,
   `w13_weight_scale` `[512, 2560, 48] -> [512, 2048, 48]`,
   `w2_weight` `[512, 1536, 1280] -> [512, 1536, 1024]`, and
   `w2_weight_scale` `[512, 1536, 80] -> [512, 1536, 64]`, supporting both pre-prepare
   and post-`repack_w4a8_weights` states),

allocating compact contiguous tensor storages one tensor at a time, updating
`output_size_per_partition`, `input_size_per_partition`, and `intermediate_size_per_partition`,
and immediately reclaiming unified LPDDR5X RAM via `torch.cuda.empty_cache()` +
`trim_host_heap()` (`mi_collect(True)` + `malloc_trim(0)`).
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
import gc
import logging
import os
import re
from typing import TYPE_CHECKING, Any

try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover - controller hosts without PyTorch
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]

if TYPE_CHECKING:
    import torch

from .placement import (
    compute_nemochonk_shard_plan,
    is_balanced_placement_enabled,
    logical_shard_extents,
)

logger = logging.getLogger(__name__)

_BLOCK_IDX_RE = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")


def is_trim_padded_moe_enabled() -> bool:
    raw = os.environ.get("VLLM_NEMOCHONK_TRIM_PADDED_MOE", "1").strip().lower()
    return raw not in ("0", "false", "off", "no", "")


@dataclass(frozen=True)
class TrimMoEReport:
    tp_size: int
    tp_rank: int
    total_moe_layers: int
    trimmed_moe_layers: int
    routed_bytes_freed: int
    shared_bytes_freed: int
    trimmed_blocks: tuple[tuple[int, int, int], ...]  # (block_idx, padded_n, real_n)

    @property
    def total_bytes_freed(self) -> int:
        return self.routed_bytes_freed + self.shared_bytes_freed


def resolve_moe_rank_extent(
    text_config: Any,
    block_idx: int,
    tp_size: int,
    tp_rank: int,
    *,
    balanced: bool | None = None,
) -> tuple[int, int, int]:
    """Return `(padded_per_rank, real_per_rank, logical_shard)` for `(block_idx, tp_rank)`."""
    if tp_size <= 0:
        raise ValueError(f"tp_size must be positive, got {tp_size}")
    if not (0 <= tp_rank < tp_size):
        raise ValueError(f"tp_rank={tp_rank} out of range for tp_size={tp_size}")

    from .tp_padding import compute_tp_geometry

    geom = compute_tp_geometry(text_config, tp_size)
    if tp_size == 1 or geom.padded_moe_inter == geom.orig_moe_inter:
        per = geom.padded_moe_inter // tp_size
        return (per, per, tp_rank)

    use_balance = (
        is_balanced_placement_enabled() if balanced is None else bool(balanced)
    )
    logical_shard = tp_rank
    if use_balance and geom.hybrid_layer_pattern:
        plan = compute_nemochonk_shard_plan(
            tp_size,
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
        perm = plan["moe"].get(int(block_idx))
        if perm is not None:
            logical_shard = int(perm[tp_rank])

    padded_per_rank = geom.padded_moe_inter // tp_size
    extents = logical_shard_extents(
        geom.orig_moe_inter, geom.padded_moe_inter, tp_size
    )
    real_per_rank = int(extents[logical_shard])
    return (padded_per_rank, real_per_rank, logical_shard)


def _compact_clone(
    view: torch.Tensor, *, orig_dtype: torch.dtype | None = None
) -> torch.Tensor:
    """Copy `view` into a fresh minimal-byte contiguous storage (never aliasing parent storage)."""
    target_dtype = orig_dtype if orig_dtype is not None else view.dtype
    src = view.detach()
    if src.element_size() == 1 and src.dtype != torch.uint8:
        src_u8 = src.view(torch.uint8)
        out_u8 = torch.empty(
            src_u8.shape,
            dtype=torch.uint8,
            device=src_u8.device,
            memory_format=torch.contiguous_format,
        )
        out_u8.copy_(src_u8)
        return out_u8.view(target_dtype)
    out = torch.empty(
        src.shape,
        dtype=src.dtype,
        device=src.device,
        memory_format=torch.contiguous_format,
    )
    out.copy_(src)
    return out.view(target_dtype) if out.dtype != target_dtype else out


def _set_module_param(mod: Any, name: str, tensor: torch.Tensor) -> None:
    """Replace parameter `name` on `mod`, preserving vLLM parameter attributes if present."""
    try:
        from vllm.model_executor.utils import replace_parameter

        old_param = getattr(mod, name, None)
        if isinstance(old_param, nn.Parameter):
            replace_parameter(mod, name, tensor)
            return
    except Exception:  # noqa: BLE001
        pass
    if isinstance(mod, nn.Module):
        setattr(mod, name, nn.Parameter(tensor, requires_grad=False))
    else:
        setattr(mod, name, tensor)


def _packed_bf12_nbytes(packed: Any) -> int:
    total = 0
    for attr in ("packed_dense", "sm_u8", "exp4_u8", "csr_row_ptr", "csr_col_val"):
        t = getattr(packed, attr, None)
        if isinstance(t, torch.Tensor):
            total += int(t.numel() * t.element_size())
    return total


def _unpack_bf12_weight(packed: Any) -> torch.Tensor:
    from .bf12_lossless import BF12ColSkipWeight, unpack_bf12_any_weight

    if isinstance(packed, BF12ColSkipWeight):
        return unpack_bf12_any_weight(packed)
    from b12x.gemm import bf12_csr_gemv as bf12

    return bf12.unpack_bf12_csr_weight(packed)


def _current_packed_bf12(proj: Any) -> Any | None:
    colskip = getattr(proj, "_bf12_colskip_weight", None)
    if colskip is not None:
        return colskip
    return getattr(proj, "_bf12_csr_weight", None)


def _packed_bf12_shape(proj: Any, packed: Any) -> tuple[int, int] | None:
    sh = getattr(packed, "shape", None)
    if isinstance(sh, tuple) and len(sh) == 2:
        return (int(sh[0]), int(sh[1]))
    out_f = getattr(packed, "out_features", None)
    in_f = getattr(packed, "in_features", None)
    if isinstance(out_f, int) and isinstance(in_f, int):
        return (out_f, in_f)
    orig = getattr(proj, "_bf12_orig_shape", None)
    if isinstance(orig, tuple) and len(orig) == 2:
        return (int(orig[0]), int(orig[1]))
    return None


def _extract_and_clear_packed_bf12(proj: Any) -> Any | None:
    colskip = getattr(proj, "_bf12_colskip_weight", None)
    if colskip is not None:
        proj._bf12_colskip_weight = None
        proj._bf12_colskip_w2_id = None
        return colskip
    packed = getattr(proj, "_bf12_csr_weight", None)
    if packed is not None:
        proj._bf12_csr_weight = None
        return packed
    return None


def _trim_linear_rows(
    proj: Any,
    *,
    padded_rows: int,
    real_rows: int,
    gated: bool,
    layer_name: str,
) -> int:
    """Trim output dimension (dim=0) of an unquantized BF16 or BF12+CSR linear projection."""
    from .bf12_lossless import pack_linear_layer_bf12_inplace

    expected_rows = 2 * padded_rows if gated else padded_rows
    peek = _current_packed_bf12(proj)
    if peek is not None:
        psh = _packed_bf12_shape(proj, peek)
        if psh is not None and psh[0] != expected_rows:
            return 0

    packed = _extract_and_clear_packed_bf12(proj)
    was_packed = packed is not None
    if was_packed:
        old_bytes = _packed_bf12_nbytes(packed)
        w_full = _unpack_bf12_weight(packed)
    else:
        w_param = getattr(proj, "weight", None)
        if not isinstance(w_param, torch.Tensor) or w_param.numel() == 0:
            return 0
        w_full = w_param.data
        old_bytes = int(w_full.untyped_storage().nbytes()) or int(
            w_full.numel() * w_full.element_size()
        )

    if w_full.ndim != 2 or int(w_full.shape[0]) != expected_rows:
        if was_packed:
            _set_module_param(proj, "weight", w_full)
            pack_linear_layer_bf12_inplace(proj, layer_name=layer_name)
        return 0

    if gated:
        cat_view = torch.cat(
            (w_full[:real_rows, :], w_full[padded_rows : padded_rows + real_rows, :]),
            dim=0,
        )
        w_trim = _compact_clone(cat_view)
        del cat_view
        new_rows = 2 * real_rows
    else:
        w_trim = _compact_clone(w_full[:real_rows, :])
        new_rows = real_rows

    del w_full
    _set_module_param(proj, "weight", w_trim)
    if hasattr(proj, "output_size_per_partition"):
        proj.output_size_per_partition = new_rows
    if hasattr(proj, "output_partition_sizes"):
        proj.output_partition_sizes = [real_rows, real_rows] if gated else [real_rows]
    if gated and hasattr(proj, "logical_widths"):
        proj.logical_widths = [real_rows, real_rows]

    if was_packed:
        del w_trim
        if pack_linear_layer_bf12_inplace(proj, layer_name=layer_name):
            new_bytes = _packed_bf12_nbytes(_current_packed_bf12(proj))
        else:
            w_now = proj.weight
            new_bytes = int(w_now.numel() * w_now.element_size())
    else:
        new_bytes = int(w_trim.numel() * w_trim.element_size())
        del w_trim

    return max(0, old_bytes - new_bytes)


def _trim_linear_cols(
    proj: Any,
    *,
    padded_cols: int,
    real_cols: int,
    layer_name: str,
) -> int:
    """Trim input dimension (dim=1) of an unquantized BF16, BF12+CSR, or BF12ColSkipWeight linear projection."""
    from .bf12_lossless import pack_linear_layer_bf12_inplace

    peek = _current_packed_bf12(proj)
    if peek is not None:
        psh = _packed_bf12_shape(proj, peek)
        if psh is not None and psh[1] != padded_cols:
            return 0

    packed = _extract_and_clear_packed_bf12(proj)
    was_packed = packed is not None
    if was_packed:
        old_bytes = _packed_bf12_nbytes(packed)
        w_full = _unpack_bf12_weight(packed)
    else:
        w_param = getattr(proj, "weight", None)
        if not isinstance(w_param, torch.Tensor) or w_param.numel() == 0:
            return 0
        w_full = w_param.data
        old_bytes = int(w_full.untyped_storage().nbytes()) or int(
            w_full.numel() * w_full.element_size()
        )

    if w_full.ndim != 2 or int(w_full.shape[1]) != padded_cols:
        if was_packed:
            _set_module_param(proj, "weight", w_full)
            pack_linear_layer_bf12_inplace(proj, layer_name=layer_name)
        return 0

    w_trim = _compact_clone(w_full[:, :real_cols])
    del w_full
    _set_module_param(proj, "weight", w_trim)
    if hasattr(proj, "input_size_per_partition"):
        proj.input_size_per_partition = real_cols

    if was_packed:
        del w_trim
        if pack_linear_layer_bf12_inplace(proj, layer_name=layer_name):
            new_bytes = _packed_bf12_nbytes(_current_packed_bf12(proj))
        else:
            w_now = proj.weight
            new_bytes = int(w_now.numel() * w_now.element_size())
    else:
        new_bytes = int(w_trim.numel() * w_trim.element_size())
        del w_trim

    return max(0, old_bytes - new_bytes)


def _trim_shared_experts(
    shared: Any,
    *,
    padded_per_rank: int,
    real_per_rank: int,
    num_shared_experts: int = 1,
    prefix: str = "",
) -> int:
    if shared is None or num_shared_experts <= 0:
        return 0
    padded_shared = padded_per_rank * num_shared_experts
    real_shared = real_per_rank * num_shared_experts
    freed = 0

    # 1. Non-gated Mistral 5 Flash `ClampedReLU2FeedForward` (`w1` + `w2`):
    if hasattr(shared, "w1") and hasattr(shared, "w2"):
        freed += _trim_linear_rows(
            shared.w1,
            padded_rows=padded_shared,
            real_rows=real_shared,
            gated=False,
            layer_name=f"{prefix}.shared_experts.w1",
        )
        freed += _trim_linear_cols(
            shared.w2,
            padded_cols=padded_shared,
            real_cols=real_shared,
            layer_name=f"{prefix}.shared_experts.w2",
        )
        return freed

    # 2. Gated `gate_up_proj` + `down_proj`:
    if hasattr(shared, "gate_up_proj") and hasattr(shared, "down_proj"):
        freed += _trim_linear_rows(
            shared.gate_up_proj,
            padded_rows=padded_shared,
            real_rows=real_shared,
            gated=True,
            layer_name=f"{prefix}.shared_experts.gate_up_proj",
        )
        freed += _trim_linear_cols(
            shared.down_proj,
            padded_cols=padded_shared,
            real_cols=real_shared,
            layer_name=f"{prefix}.shared_experts.down_proj",
        )
    return freed


def _unpack_w4a8_rp_to_logical(
    b_rp: torch.Tensor,
    sfb: torch.Tensor,
    *,
    num_experts: int,
    n_rows: int,
    k_cols: int,
    weight_pack: str = "standard",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Invert `b12x` `repack_w4a8_weights` (`[E, n_tiles, k_tiles, 4, 8, 32, 4]`) to logical `[E, N, K/2]` + `[E, N, K/32]` uint8."""
    n_tiles = n_rows // 256
    k_tiles = k_cols // 128
    words = (
        b_rp.view(torch.int32)
        .reshape(num_experts, n_tiles, k_tiles, 4, 8, 8, 4, 4)
    )
    if weight_pack == "canonical_presplit":
        from b12x.moe._shared.kernels.w4a8.weights import (
            invert_w4a8_canonical_lane_u32,
            invert_w4a8_nibble_split_u32,
        )

        words = invert_w4a8_nibble_split_u32(words)
        words = invert_w4a8_canonical_lane_u32(words)
    # Forward permute was (0, 1, 5, 6, 2, 4, 7, 3) on [E, n_tiles, 8, 4, 8, k_tiles, 4, 4].
    # Inverse permute is (0, 1, 4, 7, 5, 2, 3, 6):
    b_orig = (
        words.permute(0, 1, 4, 7, 5, 2, 3, 6)
        .contiguous()
        .view(torch.uint8)
        .reshape(num_experts, n_rows, k_cols // 2)
    )
    sf_orig = (
        sfb.view(torch.uint8)
        .reshape(num_experts, n_tiles, k_tiles, 32, 8, 4)
        .permute(0, 1, 3, 4, 2, 5)
        .contiguous()
        .reshape(num_experts, n_rows, k_cols // 32)
    )
    return b_orig, sf_orig


def _update_moe_partition_metadata(
    experts_outer: Any,
    routed_mod: Any,
    *,
    padded_per_rank: int,
    real_per_rank: int,
) -> None:
    """Propagate trimmed `intermediate_size_per_partition` across `FusedMoE`, `FusedMoEConfig`, and `B12xExperts`."""
    seen: set[int] = set()
    queue: list[Any] = [experts_outer, routed_mod]
    while queue:
        obj = queue.pop(0)
        if obj is None or id(obj) in seen:
            continue
        seen.add(id(obj))
        for attr in (
            "intermediate_size",
            "intermediate_size_per_partition",
            "intermediate_size_per_partition_unpadded",
        ):
            cur = getattr(obj, attr, None)
            if isinstance(cur, int) and cur == padded_per_rank:
                with contextlib.suppress(AttributeError, TypeError):
                    setattr(obj, attr, real_per_rank)
        for child_attr in (
            "moe_config",
            "moe",
            "quant_method",
            "moe_kernel",
            "fused_experts",
            "experts",
            "kernel",
        ):
            child = getattr(obj, child_attr, None)
            if child is not None and id(child) not in seen:
                queue.append(child)


def _find_b12x_experts_provider(routed_mod: Any) -> Any | None:
    provider = getattr(routed_mod, "b12x_preparation_provider", None)
    if provider is not None and hasattr(provider, "process_weights_after_loading"):
        return provider
    qm = getattr(routed_mod, "quant_method", None)
    for cand in (
        qm,
        getattr(qm, "moe_kernel", None),
        getattr(getattr(qm, "moe_kernel", None), "fused_experts", None),
        getattr(qm, "experts", None),
        getattr(qm, "kernel", None),
    ):
        if cand is not None and cand.__class__.__name__ == "B12xExperts":
            return cand
    return None


def _verify_ue8m0_scales(scale_tensor: torch.Tensor, name: str) -> None:
    u8 = scale_tensor.detach().view(torch.uint8)
    if u8.numel() == 0:
        return
    lo = int(u8.min().item())
    hi = int(u8.max().item())
    if lo <= 0 or hi >= 255:
        raise RuntimeError(
            f"trim_padded_moe: {name} contains invalid UE8M0 scale byte outside [1, 254] (min={lo}, max={hi})"
        )


def _trim_routed_experts(
    experts_outer: Any,
    *,
    padded_per_rank: int,
    real_per_rank: int,
) -> int:
    """Trim MXFP4 `w13_weight` / `w2_weight` + `UE8M0` block scales on `RoutedExperts` / `B12xExperts`."""
    if experts_outer is None:
        return 0
    routed_mod = getattr(experts_outer, "routed_experts", None) or experts_outer

    w13 = getattr(routed_mod, "w13_weight", None)
    s13 = getattr(routed_mod, "w13_weight_scale", None)
    w2 = getattr(routed_mod, "w2_weight", None)
    s2 = getattr(routed_mod, "w2_weight_scale", None)

    # Case A: Post-`B12xExperts.process_weights_after_loading` (source parameters released into `_b12x_prepared_experts`).
    prepared = getattr(routed_mod, "_b12x_prepared_experts", None)
    if (
        prepared is not None
        and isinstance(w13, torch.Tensor)
        and w13.numel() == 0
    ):
        impl = getattr(prepared, "_impl", prepared)
        rep = getattr(impl, "representation", None)
        val = getattr(rep, "value", None)
        b12x_exp = _find_b12x_experts_provider(routed_mod)
        if (
            val is None
            or b12x_exp is None
            or getattr(val, "w13_rp", None) is None
            or int(getattr(val, "intermediate_size", 0)) != padded_per_rank
        ):
            return 0
        num_e = int(val.num_experts)
        k_hid = int(val.hidden_size)
        wpack = str(getattr(val, "weight_pack", "standard"))
        w13_rp_full = val.w13_rp
        w13_sfb_full = val.w13_sfb
        w2_rp_full = val.w2_rp
        w2_sfb_full = val.w2_sfb
        old_bytes = sum(
            int(t.untyped_storage().nbytes()) or int(t.numel() * t.element_size())
            for t in (w13_rp_full, w13_sfb_full, w2_rp_full, w2_sfb_full)
        )

        # Slice along N-tiles (256-row tiles for FC1, 128-col K-tiles for FC2) before unpacking!
        is_gated = int(w13_rp_full.numel() * 4 * 2) == (
            num_e * 2 * padded_per_rank * k_hid
        )
        n_tiles_pad = padded_per_rank // 256
        n_tiles_real = real_per_rank // 256
        k1_tiles = k_hid // 128
        w1_rp_3d = w13_rp_full.view(torch.int32).reshape(
            num_e, (2 * n_tiles_pad) if is_gated else n_tiles_pad, k1_tiles, 4, 8, 32, 4
        )
        s1_sfb_3d = w13_sfb_full.view(torch.int32).reshape(
            num_e, (2 * n_tiles_pad) if is_gated else n_tiles_pad, k1_tiles, 32, 8
        )
        if is_gated:
            w1_rp_sl = torch.cat(
                (
                    w1_rp_3d[:, :n_tiles_real],
                    w1_rp_3d[:, n_tiles_pad : n_tiles_pad + n_tiles_real],
                ),
                dim=1,
            ).contiguous()
            s1_sfb_sl = torch.cat(
                (
                    s1_sfb_3d[:, :n_tiles_real],
                    s1_sfb_3d[:, n_tiles_pad : n_tiles_pad + n_tiles_real],
                ),
                dim=1,
            ).contiguous()
            w1_rows_real = 2 * real_per_rank
        else:
            w1_rp_sl = w1_rp_3d[:, :n_tiles_real].contiguous()
            s1_sfb_sl = s1_sfb_3d[:, :n_tiles_real].contiguous()
            w1_rows_real = real_per_rank

        w1_log, s1_log = _unpack_w4a8_rp_to_logical(
            w1_rp_sl,
            s1_sfb_sl,
            num_experts=num_e,
            n_rows=w1_rows_real,
            k_cols=k_hid,
            weight_pack=wpack,
        )
        del w1_rp_sl, s1_sfb_sl, w1_rp_3d, s1_sfb_3d

        n2_tiles = k_hid // 256
        k2_tiles_pad = padded_per_rank // 128
        k2_tiles_real = real_per_rank // 128
        w2_rp_sl = (
            w2_rp_full.view(torch.int32)
            .reshape(num_e, n2_tiles, k2_tiles_pad, 4, 8, 32, 4)[:, :, :k2_tiles_real]
            .contiguous()
        )
        s2_sfb_sl = (
            w2_sfb_full.view(torch.int32)
            .reshape(num_e, n2_tiles, k2_tiles_pad, 32, 8)[:, :, :k2_tiles_real]
            .contiguous()
        )
        w2_log, s2_log = _unpack_w4a8_rp_to_logical(
            w2_rp_sl,
            s2_sfb_sl,
            num_experts=num_e,
            n_rows=k_hid,
            k_cols=real_per_rank,
            weight_pack=wpack,
        )
        del w2_rp_sl, s2_sfb_sl, w13_rp_full, w13_sfb_full, w2_rp_full, w2_sfb_full, val, rep, impl, prepared

        routed_mod._b12x_prepared_experts = None
        b12x_exp._prepared_experts = None
        b12x_exp._plan = None
        b12x_exp._plan_key = None
        s1_dt = s13.dtype if isinstance(s13, torch.Tensor) else torch.uint8
        s2_dt = s2.dtype if isinstance(s2, torch.Tensor) else torch.uint8
        _set_module_param(routed_mod, "w13_weight", w1_log)
        _set_module_param(routed_mod, "w13_weight_scale", s1_log.view(s1_dt))
        _set_module_param(routed_mod, "w2_weight", w2_log)
        _set_module_param(routed_mod, "w2_weight_scale", s2_log.view(s2_dt))
        _update_moe_partition_metadata(
            experts_outer,
            routed_mod,
            padded_per_rank=padded_per_rank,
            real_per_rank=real_per_rank,
        )
        b12x_exp.process_weights_after_loading(routed_mod)
        new_prep = getattr(routed_mod, "_b12x_prepared_experts", None) or getattr(
            b12x_exp, "_prepared_experts", None
        )
        new_bytes = sum(
            int(t.numel() * t.element_size())
            for t in (
                new_prep.w1_fp4,
                new_prep.w1_blockscale,
                new_prep.w2_fp4,
                new_prep.w2_blockscale,
            )
        )
        return max(0, old_bytes - new_bytes)

    # Case B: Standard pre-`process_weights_after_loading` logical MXFP4 parameters.
    if not (
        isinstance(w13, torch.Tensor)
        and isinstance(s13, torch.Tensor)
        and isinstance(w2, torch.Tensor)
        and isinstance(s2, torch.Tensor)
    ):
        return 0
    if w13.ndim != 3 or s13.ndim != 3 or w2.ndim != 3 or s2.ndim != 3:
        return 0
    if int(w2.shape[2]) * 2 != padded_per_rank or int(s2.shape[2]) * 32 != padded_per_rank:
        return 0

    w1_rows = int(w13.shape[1])
    if w1_rows == padded_per_rank:
        is_gated = False
    elif w1_rows == 2 * padded_per_rank:
        is_gated = True
    else:
        return 0

    freed = 0

    # 1. Trim `w13_weight` one tensor at a time to bound transient memory:
    old_w13_bytes = int(w13.untyped_storage().nbytes()) or int(
        w13.numel() * w13.element_size()
    )
    if is_gated:
        cat_w13 = torch.cat(
            (
                w13.data[:, :real_per_rank, :],
                w13.data[:, padded_per_rank : padded_per_rank + real_per_rank, :],
            ),
            dim=1,
        )
        w13_trim = _compact_clone(cat_w13, orig_dtype=w13.dtype)
        del cat_w13
    else:
        w13_trim = _compact_clone(w13.data[:, :real_per_rank, :], orig_dtype=w13.dtype)
    assert w13_trim.is_contiguous() and w13_trim.storage_offset() == 0
    new_w13_bytes = int(w13_trim.numel() * w13_trim.element_size())
    del w13
    _set_module_param(routed_mod, "w13_weight", w13_trim)
    del w13_trim
    freed += max(0, old_w13_bytes - new_w13_bytes)

    # 2. Trim `w13_weight_scale`:
    old_s13_bytes = int(s13.untyped_storage().nbytes()) or int(
        s13.numel() * s13.element_size()
    )
    s13_u8 = s13.data.view(torch.uint8)
    if is_gated:
        cat_s13 = torch.cat(
            (
                s13_u8[:, :real_per_rank, :],
                s13_u8[:, padded_per_rank : padded_per_rank + real_per_rank, :],
            ),
            dim=1,
        )
        s13_trim = _compact_clone(cat_s13, orig_dtype=s13.dtype)
        del cat_s13
    else:
        s13_trim = _compact_clone(s13_u8[:, :real_per_rank, :], orig_dtype=s13.dtype)
    del s13_u8
    _verify_ue8m0_scales(s13_trim, "w13_weight_scale")
    assert s13_trim.is_contiguous() and s13_trim.storage_offset() == 0
    new_s13_bytes = int(s13_trim.numel() * s13_trim.element_size())
    del s13
    _set_module_param(routed_mod, "w13_weight_scale", s13_trim)
    del s13_trim
    freed += max(0, old_s13_bytes - new_s13_bytes)

    # 3. Trim `w2_weight` (`[E, K, padded_per_rank // 2] -> [E, K, real_per_rank // 2]`):
    old_w2_bytes = int(w2.untyped_storage().nbytes()) or int(
        w2.numel() * w2.element_size()
    )
    w2_trim = _compact_clone(w2.data[:, :, : real_per_rank // 2], orig_dtype=w2.dtype)
    assert w2_trim.is_contiguous() and w2_trim.storage_offset() == 0
    new_w2_bytes = int(w2_trim.numel() * w2_trim.element_size())
    del w2
    _set_module_param(routed_mod, "w2_weight", w2_trim)
    del w2_trim
    freed += max(0, old_w2_bytes - new_w2_bytes)

    # 4. Trim `w2_weight_scale` (`[E, K, padded_per_rank // 32] -> [E, K, real_per_rank // 32]`):
    old_s2_bytes = int(s2.untyped_storage().nbytes()) or int(
        s2.numel() * s2.element_size()
    )
    s2_u8 = s2.data.view(torch.uint8)
    s2_trim = _compact_clone(s2_u8[:, :, : real_per_rank // 32], orig_dtype=s2.dtype)
    del s2_u8
    _verify_ue8m0_scales(s2_trim, "w2_weight_scale")
    assert s2_trim.is_contiguous() and s2_trim.storage_offset() == 0
    new_s2_bytes = int(s2_trim.numel() * s2_trim.element_size())
    del s2
    _set_module_param(routed_mod, "w2_weight_scale", s2_trim)
    del s2_trim
    freed += max(0, old_s2_bytes - new_s2_bytes)

    # 5. Refresh quant_config scale pointers & intermediate_size_per_partition metadata:
    b12x_exp = _find_b12x_experts_provider(routed_mod)
    for holder in (routed_mod, getattr(routed_mod, "quant_method", None), b12x_exp):
        qcfg = getattr(holder, "quant_config", None) if holder is not None else None
        if qcfg is not None:
            w1_qc = getattr(qcfg, "_w1", None)
            w2_qc = getattr(qcfg, "_w2", None)
            if w1_qc is not None and hasattr(w1_qc, "scale"):
                w1_qc.scale = routed_mod.w13_weight_scale
            if w2_qc is not None and hasattr(w2_qc, "scale"):
                w2_qc.scale = routed_mod.w2_weight_scale

    _update_moe_partition_metadata(
        experts_outer,
        routed_mod,
        padded_per_rank=padded_per_rank,
        real_per_rank=real_per_rank,
    )
    return freed


def trim_padded_moe_layer(
    mlp: Any,
    *,
    padded_per_rank: int,
    real_per_rank: int,
    logical_shard: int = 0,
    num_shared_experts: int = 1,
    prefix: str = "",
) -> tuple[int, int]:
    """Trim one MoE block (`shared_experts` + `experts`) in place. Returns `(routed_freed, shared_freed)`."""
    if torch is None or mlp is None:
        return (0, 0)
    if getattr(mlp, "_nemochonk_trimmed_padded_moe", False):
        return (0, 0)

    mlp.padded_intermediate_per_rank = int(padded_per_rank)
    mlp.real_intermediate_per_rank = int(real_per_rank)
    mlp.moe_logical_shard = int(logical_shard)

    if not (
        0 < real_per_rank < padded_per_rank
        and real_per_rank % 256 == 0
        and padded_per_rank % 256 == 0
    ):
        return (0, 0)

    routed_freed = _trim_routed_experts(
        getattr(mlp, "experts", None),
        padded_per_rank=padded_per_rank,
        real_per_rank=real_per_rank,
    )
    shared_freed = _trim_shared_experts(
        getattr(mlp, "shared_experts", None),
        padded_per_rank=padded_per_rank,
        real_per_rank=real_per_rank,
        num_shared_experts=num_shared_experts,
        prefix=prefix,
    )
    if routed_freed > 0 or shared_freed > 0:
        mlp._nemochonk_trimmed_padded_moe = True
    return (routed_freed, shared_freed)


def _extract_text_config(model: Any, model_config: Any = None) -> Any | None:
    for candidate in (
        getattr(model_config, "hf_text_config", None) if model_config is not None else None,
        getattr(getattr(model_config, "hf_config", None), "text_config", None)
        if model_config is not None
        else None,
        getattr(model_config, "hf_config", None) if model_config is not None else None,
        getattr(getattr(model, "config", None), "text_config", None),
        getattr(getattr(getattr(model, "language_model", None), "config", None), "text_config", None),
        getattr(getattr(model, "language_model", None), "config", None),
        getattr(model, "config", None),
        getattr(getattr(model, "model", None), "config", None),
    ):
        if candidate is not None and (
            hasattr(candidate, "moe_intermediate_size")
            or hasattr(candidate, "original_moe_intermediate_size")
        ):
            return candidate
    return None


def _resolve_tp_size_and_rank(text_config: Any, tp_size: int | None, tp_rank: int | None) -> tuple[int, int]:
    resolved_tp = tp_size
    resolved_rank = tp_rank
    if resolved_tp is None:
        cfg_tp = getattr(text_config, "nemochonk_tp_size", None)
        if cfg_tp is not None and int(cfg_tp) > 0:
            resolved_tp = int(cfg_tp)
    if resolved_tp is None or resolved_rank is None:
        with contextlib.suppress(Exception):
            from vllm.distributed import (
                get_tensor_model_parallel_rank,
                get_tensor_model_parallel_world_size,
            )

            if resolved_tp is None:
                resolved_tp = int(get_tensor_model_parallel_world_size())
            if resolved_rank is None:
                resolved_rank = int(get_tensor_model_parallel_rank())
    return (int(resolved_tp or 1), int(resolved_rank or 0))


def _iter_moe_blocks(root: Any) -> list[tuple[int, str, Any]]:
    """Discover `(block_idx, prefix, mlp)` MoE blocks across Target and MTP models."""
    found: list[tuple[int, str, Any]] = []
    seen_ids: set[int] = set()

    # Check structured `layers` containers first (`MistralLarge5Model`, `MistralLarge5MTPModel`, or `language_model.model`):
    containers: list[tuple[str, Any]] = []
    for base_prefix, holder in (
        ("model", getattr(root, "model", None)),
        ("language_model.model", getattr(getattr(root, "language_model", None), "model", None)),
        ("", root),
    ):
        layers_obj = getattr(holder, "layers", None) if holder is not None else None
        if layers_obj is not None:
            containers.append((base_prefix, layers_obj))

    for base_prefix, layers_obj in containers:
        if nn is not None and isinstance(layers_obj, nn.ModuleDict):
            items = [
                (int(k), f"{base_prefix}.layers.{k}".lstrip("."), layers_obj[k])
                for k in sorted(layers_obj.keys(), key=lambda x: int(x) if str(x).isdigit() else str(x))
                if str(k).isdigit()
            ]
        elif hasattr(layers_obj, "__len__") and hasattr(layers_obj, "__getitem__"):
            items = [
                (idx, f"{base_prefix}.layers.{idx}".lstrip("."), layers_obj[idx])
                for idx in range(len(layers_obj))
            ]
        else:
            items = []

        for block_idx, l_prefix, dec_layer in items:
            mlp = getattr(dec_layer, "mlp", None)
            if (
                mlp is not None
                and id(mlp) not in seen_ids
                and (hasattr(mlp, "experts") or hasattr(mlp, "shared_experts"))
            ):
                seen_ids.add(id(mlp))
                found.append((block_idx, f"{l_prefix}.mlp", mlp))

    if found:
        return found

    # Fallback: scan `named_modules()` for `layers.<idx>.mlp`.
    if hasattr(root, "named_modules"):
        for name, mod in root.named_modules():
            if id(mod) in seen_ids:
                continue
            if hasattr(mod, "experts") and hasattr(mod, "shared_experts"):
                m = _BLOCK_IDX_RE.search(name)
                if m is not None:
                    seen_ids.add(id(mod))
                    found.append((int(m.group(1)), name, mod))
    return found


def trim_padded_moe_model(
    model: Any,
    *,
    text_config: Any = None,
    model_config: Any = None,
    tp_size: int | None = None,
    tp_rank: int | None = None,
    balanced: bool | None = None,
    reclaim_memory: bool = True,
) -> TrimMoEReport | None:
    """Trim all zero-padded uneven-TP MoE layers (`shared_experts` + `routed_experts`) under `model`."""
    if not is_trim_padded_moe_enabled() or torch is None or model is None:
        return None

    # If `trim_padded_moe_model` is invoked at the tail of `model.load_weights(...)`
    # while an outer `DirectShardSession` (`DefaultModelLoader.load_weights`) still holds
    # queued shard-read descriptors, flush them synchronously first so destination
    # buffers contain materialized weights and `_retained_destinations` releases
    # pre-trim storages for immediate compaction.
    from .direct_io import get_active_direct_shard_session

    active_session = get_active_direct_shard_session()
    if active_session is not None:
        active_session.flush()

    cfg = text_config if text_config is not None else _extract_text_config(model, model_config)
    if cfg is None:
        return None

    resolved_tp, resolved_rank = _resolve_tp_size_and_rank(cfg, tp_size, tp_rank)
    if resolved_tp <= 1:
        return TrimMoEReport(
            tp_size=resolved_tp,
            tp_rank=resolved_rank,
            total_moe_layers=0,
            trimmed_moe_layers=0,
            routed_bytes_freed=0,
            shared_bytes_freed=0,
            trimmed_blocks=(),
        )

    num_shared = int(
        getattr(cfg, "n_shared_experts", getattr(cfg, "num_shared_experts", 1)) or 1
    )
    blocks = _iter_moe_blocks(model)
    routed_freed_total = 0
    shared_freed_total = 0
    trimmed_blocks: list[tuple[int, int, int]] = []

    for block_idx, prefix, mlp in blocks:
        padded_n, real_n, logical_shard = resolve_moe_rank_extent(
            cfg,
            block_idx,
            resolved_tp,
            resolved_rank,
            balanced=balanced,
        )
        r_freed, s_freed = trim_padded_moe_layer(
            mlp,
            padded_per_rank=padded_n,
            real_per_rank=real_n,
            logical_shard=logical_shard,
            num_shared_experts=num_shared,
            prefix=prefix,
        )
        if r_freed > 0 or s_freed > 0:
            routed_freed_total += r_freed
            shared_freed_total += s_freed
            trimmed_blocks.append((block_idx, padded_n, real_n))

    report = TrimMoEReport(
        tp_size=resolved_tp,
        tp_rank=resolved_rank,
        total_moe_layers=len(blocks),
        trimmed_moe_layers=len(trimmed_blocks),
        routed_bytes_freed=routed_freed_total,
        shared_bytes_freed=shared_freed_total,
        trimmed_blocks=tuple(trimmed_blocks),
    )

    if report.trimmed_moe_layers > 0:
        if reclaim_memory:
            from .direct_io import trim_host_heap

            gc.collect()
            if torch.cuda.is_available():
                with contextlib.suppress(Exception):
                    torch.cuda.empty_cache()
            trim_host_heap(collect_gc_gen=2)
        first_pad, first_real = trimmed_blocks[0][1], trimmed_blocks[0][2]
        logger.info(
            "Spark NemoChonk TP%d rank %d trim_padded_moe: trimmed %d/%d MoE layers "
            "(%d -> %d intermediate cols), freeing %.2f GiB unified RAM "
            "(routed=%.2f GiB, shared=%.2f GiB).",
            resolved_tp,
            resolved_rank,
            report.trimmed_moe_layers,
            report.total_moe_layers,
            first_pad,
            first_real,
            report.total_bytes_freed / (1024**3),
            report.routed_bytes_freed / (1024**3),
            report.shared_bytes_freed / (1024**3),
        )
    return report


_TRIM_MOE_HOOK_INSTALLED = False


def install_trim_padded_moe_hook() -> bool:
    """Hook `process_weights_after_loading` so uneven-TP MoE layers trim right before BF12+CSR & B12x packing."""
    global _TRIM_MOE_HOOK_INSTALLED
    if _TRIM_MOE_HOOK_INSTALLED:
        return True

    installed = False
    for mod_name in (
        "vllm.model_executor.model_loader.utils",
        "vllm.model_executor.model_loader.base_loader",
        "vllm.model_executor.model_loader.default_loader",
    ):
        with contextlib.suppress(ImportError):
            mod = __import__(mod_name, fromlist=["process_weights_after_loading"])
            orig_fn = getattr(mod, "process_weights_after_loading", None)
            if orig_fn is None or getattr(
                orig_fn, "_spark_nemochonk_trim_moe_hook", False
            ):
                continue

            def _make_wrapper(fn: Any) -> Any:
                def wrapped_process_weights_after_loading(
                    model: Any, model_config: Any = None, *args: Any, **kwargs: Any
                ) -> Any:
                    trim_padded_moe_model(model, model_config=model_config)
                    return fn(model, model_config, *args, **kwargs)

                wrapped_process_weights_after_loading._spark_nemochonk_trim_moe_hook = True  # type: ignore[attr-defined]
                return wrapped_process_weights_after_loading

            setattr(mod, "process_weights_after_loading", _make_wrapper(orig_fn))
            installed = True

    if installed:
        _TRIM_MOE_HOOK_INSTALLED = True
    return installed


__all__ = [
    "TrimMoEReport",
    "install_trim_padded_moe_hook",
    "is_trim_padded_moe_enabled",
    "resolve_moe_rank_extent",
    "trim_padded_moe_layer",
    "trim_padded_moe_model",
]
