# SPDX-License-Identifier: Apache-2.0
"""Deterministic per-layer water-filling shard placement for uneven TP shapes.

Adapted from Christopher Owen's uneven-TP water-filling design in
``christopherowen/spark-ds41f`` (Apache-2.0) for Mistral 5 Flash / NemoChonk's
92-sublayer hybrid architecture (40 Gated DeltaProduct linear-attention mixers,
12 DSA Sparse MQA mixers, 36 Latent Shortcut MoE blocks, and 4 dense MLPs).

On uneven tensor-parallel shapes such as ``TP=3`` (switchless triangle):
- GDP heads pad ``40 -> 42`` (logical shards ``(14, 14, 12)`` real heads);
- Sparse MQA query heads pad ``32 -> 33`` (logical shards ``(11, 11, 10)``);
- Routed + Shared MoE intermediate widths pad ``7168 -> 7680``
  (logical shards ``(2560, 2560, 2048)`` real columns, every shard an exact
  multiple of 256 so ``b12x`` tiles and ``zero_skip.cu`` skip the 512 padded
  zero columns at zero runtime cost);
- Plain dense MLPs pad ``22528 -> 22656`` (logical shards ``(7552, 7552, 7424)``).

Because every sublayer reduces across TP via summation (``all_reduce``), rotating
which physical rank receives the lighter padded logical shard on each layer adds
zero collectives, preserves exact mathematical equivalence, prevents stacking
every full shard onto Rank 0 (which hosts ``APIServer`` and ``EngineCore``), and
equalizes thermal and memory load across the triangle.
"""

from __future__ import annotations

import functools
import os


def is_balanced_placement_enabled() -> bool:
    return os.environ.get("VLLM_NEMOCHONK_BALANCED_TP", "1") != "0"


def round_up(value: int, multiple: int) -> int:
    if multiple <= 0:
        raise ValueError(f"multiple must be positive, got {multiple}")
    return ((int(value) + multiple - 1) // multiple) * multiple


def logical_shard_extents(
    orig_size: int, padded_size: int, tp_size: int
) -> tuple[int, ...]:
    """Return the active (unpadded) element count in each logical shard ``0..tp_size-1``."""
    if tp_size <= 0:
        raise ValueError(f"tp_size must be positive, got {tp_size}")
    if padded_size < orig_size or padded_size % tp_size != 0:
        raise ValueError(
            f"Invalid padded_size={padded_size} for orig_size={orig_size}, tp_size={tp_size}"
        )
    per_rank = padded_size // tp_size
    return tuple(
        max(0, min(orig_size - s * per_rank, per_rank)) for s in range(tp_size)
    )


def _assign_layer(
    tp_size: int,
    shard_costs: tuple[float, ...],
    total_load: list[float],
    sub_load: list[float],
) -> tuple[int, ...]:
    """Return ``phys_to_logical`` tuple of length ``tp_size`` for one sublayer."""
    if tp_size <= 1 or len(set(shard_costs)) <= 1:
        return tuple(range(tp_size))

    by_cost: dict[float, list[int]] = {}
    for logical_shard, cost in enumerate(shard_costs):
        by_cost.setdefault(cost, []).append(logical_shard)

    remaining_ranks = list(range(tp_size))
    phys_to_logical = [0] * tp_size
    for cost in sorted(by_cost.keys(), reverse=True):
        logical_shards = by_cost[cost]
        k = len(logical_shards)
        chosen = sorted(
            remaining_ranks,
            key=lambda r: (total_load[r] + 0.5 * sub_load[r], sub_load[r], -r),
        )[:k]
        chosen.sort()
        for phys_rank, logical_shard in zip(chosen, logical_shards):
            phys_to_logical[phys_rank] = logical_shard
            total_load[phys_rank] += cost
            sub_load[phys_rank] += cost
            remaining_ranks.remove(phys_rank)
    return tuple(phys_to_logical)


@functools.lru_cache(maxsize=64)
def compute_nemochonk_shard_plan(
    tp_size: int,
    hybrid_layer_pattern: str,
    orig_gdp_heads: int = 40,
    padded_gdp_heads: int | None = None,
    orig_dsa_heads: int = 32,
    padded_dsa_heads: int | None = None,
    orig_moe_inter: int = 7168,
    padded_moe_inter: int | None = None,
    orig_mlp_inter: int = 22528,
    padded_mlp_inter: int | None = None,
    has_mtp: bool = True,
    orig_vit_heads: int = 16,
    padded_vit_heads: int | None = None,
    orig_vit_inter: int = 6144,
    padded_vit_inter: int | None = None,
    num_vit_layers: int = 30,
) -> dict[str, dict[int, tuple[int, ...]]]:
    """Compute per-block ``phys_to_logical`` permutations across all trunk + MTP blocks.

    Blocks follow ``vllm.models.mistral.common.layer_pattern.blocks_of_sublayers``:
    each mixer (``M`` or ``*``) starts a new decoder block ``0..num_blocks-1``, and an
    immediately following ``E`` or ``-`` attaches as that block's FFN/MoE.
    MTP (when present) occupies ``block_idx = num_blocks`` (1 DSA mixer + 1 MoE).
    """
    identity = tuple(range(max(1, tp_size)))

    # Parse hybrid_layer_pattern into (mixer_char, ffn_char | None) decoder blocks.
    blocks: list[tuple[str, str | None]] = []
    for ch in hybrid_layer_pattern:
        if ch in ("M", "*"):
            blocks.append((ch, None))
        elif ch in ("E", "-"):
            if not blocks or blocks[-1][1] is not None:
                blocks.append(("", ch))
            else:
                blocks[-1] = (blocks[-1][0], ch)
        else:
            raise ValueError(f"Unsupported hybrid_layer_pattern symbol {ch!r}")

    eff_tp = max(1, tp_size)
    eff_gdp_heads = (
        (
            orig_gdp_heads
            if orig_gdp_heads % eff_tp == 0
            else round_up(orig_gdp_heads, eff_tp * 2)
        )
        if padded_gdp_heads is None
        else max(orig_gdp_heads, padded_gdp_heads)
    )
    eff_dsa_heads = (
        (
            orig_dsa_heads
            if orig_dsa_heads % eff_tp == 0
            else round_up(orig_dsa_heads, eff_tp)
        )
        if padded_dsa_heads is None
        else max(orig_dsa_heads, padded_dsa_heads)
    )
    eff_moe_inter = (
        (
            orig_moe_inter
            if (orig_moe_inter % eff_tp == 0 and (orig_moe_inter // eff_tp) % 256 == 0)
            else round_up(orig_moe_inter, eff_tp * 256)
        )
        if padded_moe_inter is None
        else max(orig_moe_inter, padded_moe_inter)
    )
    eff_mlp_inter = (
        (
            orig_mlp_inter
            if (orig_mlp_inter % eff_tp == 0 and (orig_mlp_inter // eff_tp) % 128 == 0)
            else round_up(orig_mlp_inter, eff_tp * 128)
        )
        if padded_mlp_inter is None
        else max(orig_mlp_inter, padded_mlp_inter)
    )
    eff_vit_heads = (
        round_up(orig_vit_heads, eff_tp)
        if padded_vit_heads is None
        else max(orig_vit_heads, padded_vit_heads)
    )
    eff_vit_inter = (
        round_up(orig_vit_inter, eff_tp)
        if padded_vit_inter is None
        else max(orig_vit_inter, padded_vit_inter)
    )

    gdp_ext = logical_shard_extents(orig_gdp_heads, eff_gdp_heads, eff_tp)
    dsa_ext = logical_shard_extents(orig_dsa_heads, eff_dsa_heads, eff_tp)
    moe_ext = logical_shard_extents(orig_moe_inter, eff_moe_inter, eff_tp)
    mlp_ext = logical_shard_extents(orig_mlp_inter, eff_mlp_inter, eff_tp)
    vit_attn_ext = logical_shard_extents(orig_vit_heads, eff_vit_heads, eff_tp)
    vit_mlp_ext = logical_shard_extents(orig_vit_inter, eff_vit_inter, eff_tp)

    # Approximate active decode + weight load in MiB per unit so Rank 0's initial
    # APIServer / EngineCore offset (20 MiB) naturally routes lighter shards to Rank 0.
    total_load = [20.0 if r == 0 else 0.0 for r in range(max(1, tp_size))]
    gdp_load = [4.0 if r == 0 else 0.0 for r in range(max(1, tp_size))]
    dsa_load = [2.0 if r == 0 else 0.0 for r in range(max(1, tp_size))]
    moe_load = [12.0 if r == 0 else 0.0 for r in range(max(1, tp_size))]
    mlp_load = [2.0 if r == 0 else 0.0 for r in range(max(1, tp_size))]
    vit_attn_load = [2.0 if r == 0 else 0.0 for r in range(max(1, tp_size))]
    vit_mlp_load = [2.0 if r == 0 else 0.0 for r in range(max(1, tp_size))]

    gdp_costs = tuple(h * 8.8 for h in gdp_ext)
    dsa_costs = tuple(h * 5.5 for h in dsa_ext)
    moe_costs = tuple(c * 0.085 for c in moe_ext)
    mlp_costs = tuple(c * 0.021 for c in mlp_ext)
    vit_attn_costs = tuple(h * 2.0 for h in vit_attn_ext)
    vit_mlp_costs = tuple(c * 0.012 for c in vit_mlp_ext)

    plan: dict[str, dict[int, tuple[int, ...]]] = {
        "gdp": {},
        "dsa": {},
        "moe": {},
        "mlp": {},
        "vit_attn": {},
        "vit_mlp": {},
    }

    for block_idx, (mixer_ch, ffn_ch) in enumerate(blocks):
        if mixer_ch == "M":
            plan["gdp"][block_idx] = (
                _assign_layer(tp_size, gdp_costs, total_load, gdp_load)
                if tp_size > 1
                else identity
            )
        elif mixer_ch == "*":
            plan["dsa"][block_idx] = (
                _assign_layer(tp_size, dsa_costs, total_load, dsa_load)
                if tp_size > 1
                else identity
            )
        if ffn_ch == "E":
            plan["moe"][block_idx] = (
                _assign_layer(tp_size, moe_costs, total_load, moe_load)
                if tp_size > 1
                else identity
            )
        elif ffn_ch == "-":
            plan["mlp"][block_idx] = (
                _assign_layer(tp_size, mlp_costs, total_load, mlp_load)
                if tp_size > 1
                else identity
            )

    if has_mtp:
        mtp_idx = len(blocks)
        plan["dsa"][mtp_idx] = (
            _assign_layer(tp_size, dsa_costs, total_load, dsa_load)
            if tp_size > 1
            else identity
        )
        plan["moe"][mtp_idx] = (
            _assign_layer(tp_size, moe_costs, total_load, moe_load)
            if tp_size > 1
            else identity
        )

    for vit_idx in range(max(0, int(num_vit_layers))):
        plan["vit_attn"][vit_idx] = (
            _assign_layer(tp_size, vit_attn_costs, total_load, vit_attn_load)
            if tp_size > 1
            else identity
        )
        plan["vit_mlp"][vit_idx] = (
            _assign_layer(tp_size, vit_mlp_costs, total_load, vit_mlp_load)
            if tp_size > 1
            else identity
        )

    return plan


__all__ = [
    "compute_nemochonk_shard_plan",
    "is_balanced_placement_enabled",
    "logical_shard_extents",
    "round_up",
]
