# SPDX-License-Identifier: Apache-2.0
"""Construction-time pre-trimmed MoE allocation for uneven-TP NemoChonk-Flash (`TP=3, 5, 6`).

On uneven tensor-parallel shapes where `moe_intermediate_size = 7,168` is not
divisible by `tp_size` (specifically `TP=3` switchless triangles, `TP=5`, and `TP=6`),
global `config.moe_intermediate_size` pads to `round_up(7168, tp_size * 256)` (`7,680`
on `TP=3`, giving logical shards `(2560, 2560, 2048)` rotated across ranks by
Christopher Owen's deterministic per-layer water-filling permutation in `placement.py`).

Without construction-time pre-trimming, every rank allocates `[512, 2560, ...]`
for all 36 trunk MoE layers + 1 MTP MoE layer (`37` layers total), wasting `512`
permanently zero-padded intermediate columns (`408.00 MiB` routed MXFP4 + `11.00 MiB`
BF16 shared expert = `419.00 MiB/layer`) on whichever physical rank receives each
layer's `2048`-column light shard:
- `12` light layers on Ranks 1 & 2 = `5,028.00 MiB` (`4.910 GiB` peak, `4.878 GiB` post-BF12)
- `13` light layers on Rank 0 (`12` trunk + `1` MTP) = `5,447.00 MiB` (`5.319 GiB` peak, `5.284 GiB` post-BF12).

When `VLLM_NEMOCHONK_PRETRIM_MOE="1"` (default `"1"`), `resolve_layer_moe_intermediate_size`
returns `real_per_rank * tp_size` (`6,144` -> `2,048`/rank on `TP=3`; `5,120` -> `1,024`/rank
on `TP=5`; `4,608` -> `768`/rank on `TP=6`) on the light rank for each MoE block, so:
1. PyTorch constructs `FusedMoE` (`routed_experts`) and `ClampedReLU2FeedForward`
   (`shared_experts`) directly at `real_per_rank` from byte zero (never allocating
   the extra `4.88–5.32 GiB/rank`!),
2. `tp_padding.py`'s streaming weight loader slices `[:real_per_rank]` directly from
   the raw checkpoint shard with `0` pad-fill writes (`0` zero-pad or UE8M0 `0x7F`
   allocations),
3. Every pre-trimmed shard (`2048 = 8 * 256`, `1024 = 4 * 256`, `768 = 3 * 256`)
   remains an exact multiple of `256` for `B12xExperts`, `zero_skip.cu`, and `BF12+CSR`,
   preserving `100%` `0-ULP` mathematical identity across `all_reduce`.

Attribution:
- Uneven-TP water-filling shard placement & GB10 UMA memory engineering modeled on
  Christopher Owen's `christopherowen/spark-ds41f` (Apache-2.0).
"""

from __future__ import annotations

from contextlib import contextmanager
import contextlib
import inspect
import logging
import os
import re
from typing import Any

from .placement import (
    compute_nemochonk_shard_plan,
    is_balanced_placement_enabled,
    logical_shard_extents,
)

logger = logging.getLogger(__name__)

_MTP_LAYER_RE = re.compile(r"(?:^|\.)mtp(?:\.model)?\.layers\.(\d+)(?:\.|$)")
_GENERIC_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")

_PRETRIM_HOOK_INSTALLED = False


def is_pretrim_moe_enabled() -> bool:
    """Return True when `VLLM_NEMOCHONK_PRETRIM_MOE` is enabled (default `'1'`)."""
    raw = os.environ.get("VLLM_NEMOCHONK_PRETRIM_MOE", "1")
    return raw.strip().lower() not in ("0", "false", "off", "no", "")


def count_pattern_blocks(hybrid_layer_pattern: str) -> int:
    """Count decoder blocks in `hybrid_layer_pattern` matching `placement.py`."""
    blocks: list[tuple[str, str | None]] = []
    for ch in hybrid_layer_pattern:
        if ch in ("M", "*"):
            blocks.append((ch, None))
        elif ch in ("E", "-"):
            if not blocks or blocks[-1][1] is not None:
                blocks.append(("", ch))
            else:
                blocks[-1] = (blocks[-1][0], ch)
    return len(blocks)


def resolve_trunk_hybrid_pattern(config: Any) -> str:
    """Return the full 92-sublayer trunk `hybrid_layer_pattern` even on `MistralLarge5MTP` draft configs."""
    for attr in (
        "trunk_hybrid_layer_pattern",
        "original_hybrid_layer_pattern",
        "hybrid_layer_pattern",
    ):
        val = getattr(config, attr, None)
        if isinstance(val, str) and len(val) > 2:
            return val
    for attr in (
        "original_hybrid_layer_pattern",
        "hybrid_layer_pattern",
    ):
        val = getattr(config, attr, None)
        if isinstance(val, str) and val:
            return val
    return ""


def resolve_moe_block_index(config: Any, prefix: str) -> int | None:
    """Resolve `prefix` (`'model.layers.{i}.mlp'` or `'mtp.layers.0.mlp'`) to shard-plan `block_idx`."""
    if not prefix:
        return None
    pattern = resolve_trunk_hybrid_pattern(config)
    num_trunk_blocks = count_pattern_blocks(pattern) if pattern else 52

    m_mtp = _MTP_LAYER_RE.search(prefix)
    if m_mtp is not None:
        idx = int(m_mtp.group(1))
        return (num_trunk_blocks + idx) if idx < num_trunk_blocks else idx

    m_gen = _GENERIC_LAYER_RE.search(prefix)
    if m_gen is None:
        return None
    idx = int(m_gen.group(1))
    if (
        getattr(config, "model_type", None) == "mistral_large5_mtp"
        and num_trunk_blocks > 1
        and idx < num_trunk_blocks
    ):
        return num_trunk_blocks + idx
    return idx


def resolve_layer_moe_shard_info(
    config: Any,
    prefix: str,
    tp_size: int,
    tp_rank: int,
    *,
    balanced: bool | None = None,
    pretrim: bool | None = None,
) -> tuple[int, int, int, int]:
    """Return `(logical_idx, real_per_rank, padded_per_rank, resolved_per_rank)` for `(prefix, tp_size, tp_rank)`."""
    from .tp_padding import compute_tp_geometry

    eff_tp = max(1, int(tp_size))
    geom = compute_tp_geometry(config, eff_tp)
    padded_per_rank = geom.padded_moe_inter // eff_tp
    if eff_tp <= 1 or geom.orig_moe_inter == geom.padded_moe_inter:
        return (0, padded_per_rank, padded_per_rank, padded_per_rank)
    if not (0 <= tp_rank < eff_tp):
        raise ValueError(f"Invalid tp_rank={tp_rank} for tp_size={eff_tp}")

    moe_ext = logical_shard_extents(
        geom.orig_moe_inter, geom.padded_moe_inter, eff_tp
    )
    use_balance = (
        is_balanced_placement_enabled() if balanced is None else bool(balanced)
    )
    pattern = resolve_trunk_hybrid_pattern(config) or geom.hybrid_layer_pattern
    block_idx = resolve_moe_block_index(config, prefix)

    if use_balance and pattern and block_idx is not None:
        plan = compute_nemochonk_shard_plan(
            eff_tp,
            pattern,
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
        perm = plan["moe"].get(block_idx)
        logical_idx = perm[tp_rank] if perm is not None else tp_rank
    else:
        logical_idx = tp_rank

    real_per_rank = int(moe_ext[logical_idx])
    use_pretrim = is_pretrim_moe_enabled() if pretrim is None else bool(pretrim)
    # Only pre-trim strictly positive 256-aligned light shards (e.g., 2048 on TP=3,
    # 1024 on TP=5, 768 on TP=6; keeps 1024 on TP=8's 0-real-row 8th rank).
    if (
        use_pretrim
        and 0 < real_per_rank < padded_per_rank
        and (real_per_rank % 256) == 0
    ):
        resolved_per_rank = real_per_rank
    else:
        resolved_per_rank = padded_per_rank
    return (logical_idx, real_per_rank, padded_per_rank, resolved_per_rank)


def resolve_layer_moe_intermediate_size(
    config: Any,
    prefix: str,
    tp_size: int,
    tp_rank: int,
    *,
    balanced: bool | None = None,
    pretrim: bool | None = None,
) -> int:
    """Return global `intermediate_size` (`resolved_per_rank * tp_size`) for `MistralLatentMoE.__init__`."""
    eff_tp = max(1, int(tp_size))
    if eff_tp <= 1:
        return int(getattr(config, "moe_intermediate_size", 7168))
    _, _, _, resolved_per_rank = resolve_layer_moe_shard_info(
        config,
        prefix,
        eff_tp,
        tp_rank,
        balanced=balanced,
        pretrim=pretrim,
    )
    return int(resolved_per_rank * eff_tp)


@contextmanager
def _scoped_config_moe_intermediate_size(config: Any, override_size: int):
    prev = getattr(config, "moe_intermediate_size", None)
    if prev is None or int(prev) == int(override_size):
        yield
        return
    config.moe_intermediate_size = int(override_size)
    try:
        yield
    finally:
        config.moe_intermediate_size = prev


def install_pretrim_moe_hook() -> bool:
    """Monkey-patch `MistralLatentMoE.__init__` so light shards allocate `real_per_rank` from byte zero."""
    global _PRETRIM_HOOK_INSTALLED
    if _PRETRIM_HOOK_INSTALLED:
        return True
    try:
        from vllm.distributed import (
            get_tensor_model_parallel_rank,
            get_tensor_model_parallel_world_size,
        )
        from vllm.models.mistral.mistral_large5.nvidia import moe as moe_mod
    except ImportError:
        return False

    cls = getattr(moe_mod, "MistralLatentMoE", None)
    if cls is None:
        return False
    if getattr(cls, "_has_native_pretrim_moe", False):
        _PRETRIM_HOOK_INSTALLED = True
        return True
    orig_init = getattr(cls, "__init__", None)
    if orig_init is None or getattr(orig_init, "_spark_nemochonk_pretrim_hook", False):
        _PRETRIM_HOOK_INSTALLED = True
        return True

    sig = inspect.signature(orig_init)

    def wrapped_moe_init(self: Any, *args: Any, **kwargs: Any) -> None:
        bound = sig.bind(self, *args, **kwargs)
        bound.apply_defaults()
        cfg = bound.arguments.get("config")
        prefix = str(bound.arguments.get("prefix", "") or "")
        tp_size = 1
        tp_rank = 0
        with contextlib.suppress(Exception):
            tp_size = int(get_tensor_model_parallel_world_size())
            if tp_size > 1:
                tp_rank = int(get_tensor_model_parallel_rank())
        if cfg is not None and tp_size > 1 and is_pretrim_moe_enabled():
            layer_inter = resolve_layer_moe_intermediate_size(
                cfg, prefix, tp_size, tp_rank
            )
            with _scoped_config_moe_intermediate_size(cfg, layer_inter):
                orig_init(*bound.args, **bound.kwargs)
        else:
            orig_init(*bound.args, **bound.kwargs)

    wrapped_moe_init._spark_nemochonk_pretrim_hook = True  # type: ignore[attr-defined]
    cls.__init__ = wrapped_moe_init
    _PRETRIM_HOOK_INSTALLED = True
    return True


__all__ = [
    "count_pattern_blocks",
    "install_pretrim_moe_hook",
    "is_pretrim_moe_enabled",
    "resolve_layer_moe_intermediate_size",
    "resolve_layer_moe_shard_info",
    "resolve_moe_block_index",
    "resolve_trunk_hybrid_pattern",
]
