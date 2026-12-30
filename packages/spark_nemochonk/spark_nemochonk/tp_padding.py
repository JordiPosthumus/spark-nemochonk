# SPDX-License-Identifier: Apache-2.0
"""Lossless uneven-TP (TP=3..8) configuration & tensor padding for NemoChonk-Flash.

Attribution & Lineage:
- Uneven-TP deterministic water-filling shard placement and zero-copy TP-shard-only
  `DirectShardSession` meta-tensor routing modeled on Christopher Owen's design in
  `christopherowen/spark-ds41f` (`direct_io/_checkpoint.py` @ `408d19a23`, Apache-2.0).

Mistral 5 Flash (`mistralai/NemoChonk-Flash-422B-A24B-Preview`) has native head
and FFN dimensions designed for power-of-two TP (TP=4 / TP=8):
- `linear_num_key_heads = linear_num_value_heads = 40` (GDP mixers, `head_v_dim = 64`)
- `num_attention_heads = 32` (Sparse MQA mixers, `head_dim = 256`, `num_key_value_heads = 1`)
- `moe_intermediate_size = 7,168` (512 MXFP4 routed experts + 1 BF16 shared expert)
- `intermediate_size = 22,528` (4 plain dense clamped-ReLU2 MLPs)
- `eagle_linear` input width `2 * hidden_size = 11,264` (MTP drafter)
- `vision_config.num_attention_heads = 16` (30-layer Pixtral ViT)

On non-divisible TP topologies — specifically a 3-node switchless DGX Spark
triangle (`TP=3`) — this module:
1. Pads the runtime config dimensions to hardware-aligned multiples of `tp_size`:
   - GDP heads: `round_up(40, tp_size * 2)` -> `42` on `TP=3` (`14` heads/rank, so
     `o_proj` input `14 * 64 = 896` is an exact multiple of `128` for BF12+CSR);
   - Sparse MQA Q heads: `round_up(32, tp_size)` -> `33` on `TP=3` (`11` Q heads/rank,
     `11 * 256 = 2816 = 22 * 128`);
   - MoE & shared-expert intermediate: `round_up(7168, tp_size * 256)` -> `7,680` on
     `TP=3` (`2,560 = 10 * 256` per rank, matching `b12x` 256-row `w1` tiles and
     `zero_skip.cu`);
   - Dense MLP intermediate: `round_up(22528, tp_size * 128)` -> `22,656` on `TP=3`
     (`7,552 = 59 * 128` per rank);
   - MTP `eagle_linear` input: `round_up(2 * hidden_size, tp_size * 128)` -> `11,520`
     on `TP=3` (`3,840 = 30 * 128` per rank);
   - Pixtral ViT: weight-shards `16 -> 18` heads on `TP=3` (or switches to `"data"`
     mode when `VLLM_NEMOCHONK_VIT_TP_WEIGHTS=0`).
2. Routes checkpoint tensors during weight loading (filling MXFP4 UE8M0 scale
   padding bytes with `0x7F` = `2^0 = 1.0`, never `0` or `255`) and reorders their
   `tp_size` shards according to Christopher Owen's deterministic per-layer
   water-filling permutation (`placement.py`). When `DirectShardSession` is active,
   `_pad_and_permute_dim` and `_pad_and_permute_sections` operate purely on virtual
   `meta` descriptors (`0` full-tensor CPU allocations/copies, reading only `1/tp_size`
   from NVMe straight into CUDA shards), with lossless fallback on any custom shape.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
import inspect
import logging
import math
import os
import re
from typing import Any

try:
    import torch
except ImportError:  # pragma: no cover - controller hosts without PyTorch
    torch = None  # type: ignore[assignment]

from .direct_io import (
    VirtualSectionSpec,
    try_register_multisection_meta_tensor,
    try_register_padded_meta_tensor,
)
from .placement import (
    compute_nemochonk_shard_plan,
    is_balanced_placement_enabled,
    round_up,
)

logger = logging.getLogger(__name__)

# UE8M0 exponent 127 represents 2^(127 - 127) = 1.0 (exact unit scale, valid in [1, 254]).
UE8M0_UNIT_SCALE = 127

_LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.(.+)$")
_EXPERT_RE = re.compile(r"^mlp\.experts\.\d+\.(w1|w2)\.(weight|weight_scale)$")
_STACKED_EXPERT_RE = re.compile(
    r"^mlp\.experts\.(w13_weight|w13_weight_scale|w1\.weight|w1\.weight_scale|"
    r"w2_weight|w2_weight_scale|w2\.weight|w2\.weight_scale)$"
)
_VIT_LAYER_RE = re.compile(
    r"^(?:vision_encoder|vision_tower)\.transformer\.layers\.(\d+)\.(attention|feed_forward)\.(\w+)\.weight$"
)


def is_vit_tp_weights_enabled() -> bool:
    return os.environ.get("VLLM_NEMOCHONK_VIT_TP_WEIGHTS", "1") == "1"


def compute_vit_tp_geometry(vision_cfg: Any, tp_size: int) -> tuple[int, int, int, int, int, int]:
    """Return `(orig_heads, padded_heads, head_dim, orig_inter, padded_inter, num_layers)`."""
    hidden_size = int(getattr(vision_cfg, "hidden_size", 2048) or 2048)
    orig_heads = int(
        getattr(
            vision_cfg,
            "original_num_attention_heads",
            getattr(vision_cfg, "num_attention_heads", 16),
        )
        or 16
    )
    head_dim = int(
        getattr(vision_cfg, "original_head_dim", None)
        or getattr(vision_cfg, "head_dim", None)
        or (hidden_size // orig_heads)
    )
    orig_inter = int(
        getattr(
            vision_cfg,
            "original_intermediate_size",
            getattr(vision_cfg, "intermediate_size", 6144),
        )
        or 6144
    )
    num_layers = int(getattr(vision_cfg, "num_hidden_layers", 30) or 30)
    if tp_size <= 1:
        return (orig_heads, orig_heads, head_dim, orig_inter, orig_inter, num_layers)
    heads_per_tile = max(1, 64 // math.gcd(head_dim, 64))
    padded_heads = (
        orig_heads
        if orig_heads % tp_size == 0
        else round_up(orig_heads, tp_size * heads_per_tile)
    )
    padded_inter = (
        orig_inter
        if (orig_inter % tp_size == 0 and (orig_inter // tp_size) % 128 == 0)
        else round_up(orig_inter, tp_size * 128)
    )
    return (orig_heads, padded_heads, head_dim, orig_inter, padded_inter, num_layers)


def apply_tp_padding_to_vision_config(vision_cfg: Any, tp_size: int) -> bool:
    """Mutate `vision_cfg` in place for lossless uneven-TP ViT weight-sharding."""
    if vision_cfg is None or tp_size <= 1:
        return False
    orig_h, pad_h, h_dim, orig_i, pad_i, _ = compute_vit_tp_geometry(vision_cfg, tp_size)
    vision_cfg.nemochonk_tp_size = tp_size
    vision_cfg.original_num_attention_heads = orig_h
    vision_cfg.original_head_dim = h_dim
    vision_cfg.original_intermediate_size = orig_i
    vision_cfg.head_dim = h_dim
    vision_cfg.num_attention_heads = pad_h
    vision_cfg.intermediate_size = pad_i
    return (pad_h != orig_h) or (pad_i != orig_i)


@dataclass(frozen=True)
class NemoChonkTPGeometry:
    tp_size: int
    hidden_size: int
    hybrid_layer_pattern: str
    orig_gdp_heads: int
    padded_gdp_heads: int
    gdp_k_dim: int
    gdp_v_dim: int
    gdp_householder: int
    orig_dsa_heads: int
    padded_dsa_heads: int
    dsa_head_dim: int
    dsa_kv_heads: int
    orig_moe_inter: int
    padded_moe_inter: int
    orig_mlp_inter: int
    padded_mlp_inter: int
    orig_eagle_input: int
    padded_eagle_input: int

    @property
    def needs_padding(self) -> bool:
        return (
            self.padded_gdp_heads != self.orig_gdp_heads
            or self.padded_dsa_heads != self.orig_dsa_heads
            or self.padded_moe_inter != self.orig_moe_inter
            or self.padded_mlp_inter != self.orig_mlp_inter
            or self.padded_eagle_input != self.orig_eagle_input
        )


def compute_tp_geometry(text_config: Any, tp_size: int) -> NemoChonkTPGeometry:
    """Derive original and TP-aligned dimensions from a MistralLarge5 text config."""
    hidden_size = int(getattr(text_config, "hidden_size", 5632))
    pattern = str(
        getattr(
            text_config,
            "trunk_hybrid_layer_pattern",
            getattr(
                text_config,
                "original_hybrid_layer_pattern",
                getattr(text_config, "hybrid_layer_pattern", ""),
            ),
        )
    )

    orig_gdp = int(
        getattr(
            text_config,
            "original_linear_num_key_heads",
            getattr(text_config, "linear_num_key_heads", 40),
        )
    )
    gdp_k_dim = int(getattr(text_config, "linear_key_head_dim", 128))
    gdp_v_dim = int(getattr(text_config, "linear_value_head_dim", 64))
    gdp_hh = int(getattr(text_config, "linear_num_householder", 3))

    orig_dsa = int(
        getattr(
            text_config,
            "original_num_attention_heads",
            getattr(text_config, "num_attention_heads", 32),
        )
    )
    dsa_head_dim = int(getattr(text_config, "head_dim", 256))
    dsa_kv_heads = int(getattr(text_config, "num_key_value_heads", 1) or 1)

    orig_moe = int(
        getattr(
            text_config,
            "original_moe_intermediate_size",
            getattr(text_config, "moe_intermediate_size", 7168),
        )
    )
    orig_mlp = int(
        getattr(
            text_config,
            "original_intermediate_size",
            getattr(text_config, "intermediate_size", 22528),
        )
    )
    orig_eagle = int(
        getattr(
            text_config,
            "original_eagle_input_size",
            2 * hidden_size,
        )
    )

    if tp_size <= 1:
        return NemoChonkTPGeometry(
            tp_size=1,
            hidden_size=hidden_size,
            hybrid_layer_pattern=pattern,
            orig_gdp_heads=orig_gdp,
            padded_gdp_heads=orig_gdp,
            gdp_k_dim=gdp_k_dim,
            gdp_v_dim=gdp_v_dim,
            gdp_householder=gdp_hh,
            orig_dsa_heads=orig_dsa,
            padded_dsa_heads=orig_dsa,
            dsa_head_dim=dsa_head_dim,
            dsa_kv_heads=dsa_kv_heads,
            orig_moe_inter=orig_moe,
            padded_moe_inter=orig_moe,
            orig_mlp_inter=orig_mlp,
            padded_mlp_inter=orig_mlp,
            orig_eagle_input=orig_eagle,
            padded_eagle_input=orig_eagle,
        )

    # Keep GDP local_v_heads * 64 divisible by 128 whenever padding is required.
    padded_gdp = (
        orig_gdp
        if orig_gdp % tp_size == 0
        else round_up(orig_gdp, tp_size * 2)
    )
    padded_dsa = (
        orig_dsa
        if orig_dsa % tp_size == 0
        else round_up(orig_dsa, tp_size)
    )
    # B12xExperts + zero_skip.cu require per-rank MoE intermediate % 256 == 0.
    padded_moe = (
        orig_moe
        if (orig_moe % tp_size == 0 and (orig_moe // tp_size) % 256 == 0)
        else round_up(orig_moe, tp_size * 256)
    )
    padded_mlp = (
        orig_mlp
        if (orig_mlp % tp_size == 0 and (orig_mlp // tp_size) % 128 == 0)
        else round_up(orig_mlp, tp_size * 128)
    )
    padded_eagle = (
        orig_eagle
        if (orig_eagle % tp_size == 0 and (orig_eagle // tp_size) % 128 == 0)
        else round_up(orig_eagle, tp_size * 128)
    )

    return NemoChonkTPGeometry(
        tp_size=tp_size,
        hidden_size=hidden_size,
        hybrid_layer_pattern=pattern,
        orig_gdp_heads=orig_gdp,
        padded_gdp_heads=padded_gdp,
        gdp_k_dim=gdp_k_dim,
        gdp_v_dim=gdp_v_dim,
        gdp_householder=gdp_hh,
        orig_dsa_heads=orig_dsa,
        padded_dsa_heads=padded_dsa,
        dsa_head_dim=dsa_head_dim,
        dsa_kv_heads=dsa_kv_heads,
        orig_moe_inter=orig_moe,
        padded_moe_inter=padded_moe,
        orig_mlp_inter=orig_mlp,
        padded_mlp_inter=padded_mlp,
        orig_eagle_input=orig_eagle,
        padded_eagle_input=padded_eagle,
    )


def apply_tp_padding_to_text_config(
    text_config: Any, tp_size: int, *, preserve_pattern: str | None = None
) -> NemoChonkTPGeometry:
    """Mutate ``text_config`` in place with TP-padded dimensions, recording originals."""
    if preserve_pattern and len(preserve_pattern) > 2:
        text_config.trunk_hybrid_layer_pattern = preserve_pattern
    if preserve_pattern and not getattr(text_config, "hybrid_layer_pattern", None):
        text_config.original_hybrid_layer_pattern = preserve_pattern
    elif getattr(text_config, "hybrid_layer_pattern", None):
        text_config.original_hybrid_layer_pattern = text_config.hybrid_layer_pattern

    geom = compute_tp_geometry(text_config, tp_size)
    text_config.nemochonk_tp_size = tp_size
    text_config.original_linear_num_key_heads = geom.orig_gdp_heads
    text_config.original_linear_num_value_heads = geom.orig_gdp_heads
    text_config.original_num_attention_heads = geom.orig_dsa_heads
    text_config.original_moe_intermediate_size = geom.orig_moe_inter
    text_config.original_intermediate_size = geom.orig_mlp_inter
    text_config.original_eagle_input_size = geom.orig_eagle_input
    text_config.eagle_input_size = geom.padded_eagle_input

    if not geom.needs_padding:
        return geom

    if hasattr(text_config, "linear_num_key_heads"):
        text_config.linear_num_key_heads = geom.padded_gdp_heads
    if hasattr(text_config, "linear_num_value_heads"):
        text_config.linear_num_value_heads = geom.padded_gdp_heads
    text_config.num_attention_heads = geom.padded_dsa_heads
    text_config.moe_intermediate_size = geom.padded_moe_inter
    text_config.intermediate_size = geom.padded_mlp_inter
    return geom


def apply_tp_padding_to_model_config(
    model_config: Any, tp_size: int, *, preserve_pattern: str | None = None
) -> NemoChonkTPGeometry | None:
    """Apply uneven-TP padding directly to a vLLM ``ModelConfig`` (target or MTP draft)."""
    if model_config is None or tp_size <= 1:
        return None
    hf_cfg = getattr(model_config, "hf_config", None)
    text_config = getattr(
        model_config,
        "hf_text_config",
        getattr(hf_cfg, "text_config", hf_cfg) if hf_cfg is not None else None,
    )
    if text_config is None or getattr(text_config, "model_type", None) not in (
        "mistral_large5",
        "mistral_large5_mtp",
    ):
        return None

    pattern = str(
        preserve_pattern
        or getattr(text_config, "hybrid_layer_pattern", "")
        or ""
    )
    geom = apply_tp_padding_to_text_config(
        text_config, tp_size, preserve_pattern=pattern
    )
    hf_text = getattr(hf_cfg, "text_config", None) if hf_cfg is not None else None
    if hf_text is not None and hf_text is not text_config:
        apply_tp_padding_to_text_config(hf_text, tp_size, preserve_pattern=pattern)

    if hasattr(model_config, "get_model_arch_config"):
        model_config.model_arch_config = model_config.get_model_arch_config()

    vision_cfg = getattr(hf_cfg, "vision_config", None) if hf_cfg is not None else None
    mm_cfg = getattr(model_config, "multimodal_config", None)
    if vision_cfg is not None and mm_cfg is not None:
        tp_mode = getattr(mm_cfg, "mm_encoder_tp_mode", "weights")
        if tp_mode == "weights" and is_vit_tp_weights_enabled():
            if apply_tp_padding_to_vision_config(vision_cfg, tp_size):
                orig_h, pad_h, h_dim, orig_i, pad_i, _ = compute_vit_tp_geometry(
                    vision_cfg, tp_size
                )
                logger.info(
                    "Spark NemoChonk TP%d: lossless Pixtral ViT weight-sharding active "
                    "(mm_encoder_tp_mode='weights', heads %d->%d [%d/rank, head_dim=%d], "
                    "MLP %d->%d [%d/rank], saving ~2.0 GiB/rank).",
                    tp_size,
                    orig_h,
                    pad_h,
                    pad_h // tp_size,
                    h_dim,
                    orig_i,
                    pad_i,
                    pad_i // tp_size,
                )
        else:
            vit_heads = int(getattr(vision_cfg, "num_attention_heads", 16) or 16)
            if vit_heads % tp_size != 0 and tp_mode == "weights":
                mm_cfg.mm_encoder_tp_mode = "data"
                logger.info(
                    "Spark NemoChonk TP%d: switched Pixtral ViT (%d heads) to "
                    "mm_encoder_tp_mode='data' (VLLM_NEMOCHONK_VIT_TP_WEIGHTS=0).",
                    tp_size,
                    vit_heads,
                )
    return geom


_MODEL_CONFIG_HOOK_INSTALLED = False


def install_tp_padding_model_config_hook() -> bool:
    """Hook ``ModelConfig.verify_with_parallel_config`` so target & MTP draft pad before head-divisibility checks."""
    global _MODEL_CONFIG_HOOK_INSTALLED
    if _MODEL_CONFIG_HOOK_INSTALLED:
        return True
    try:
        from vllm.config.model import ModelConfig
    except ImportError:
        return False

    orig_verify = getattr(ModelConfig, "verify_with_parallel_config", None)
    if orig_verify is None or getattr(orig_verify, "_spark_nemochonk_tp_hook", False):
        return False

    def wrapped_verify_with_parallel_config(self: Any, parallel_config: Any) -> Any:
        tp_size = int(getattr(parallel_config, "tensor_parallel_size", 1) or 1)
        apply_tp_padding_to_model_config(self, tp_size)
        return orig_verify(self, parallel_config)

    wrapped_verify_with_parallel_config._spark_nemochonk_tp_hook = True  # type: ignore[attr-defined]
    ModelConfig.verify_with_parallel_config = wrapped_verify_with_parallel_config  # type: ignore[method-assign]
    _MODEL_CONFIG_HOOK_INSTALLED = True
    return True


_VOCAB_PARALLEL_HOOK_INSTALLED = False


def install_vocab_parallel_tp_padding_hook() -> bool:
    """Align ``VocabParallelEmbedding.padding_size`` to ``lcm(padding_size, tp_size)`` on uneven TP."""
    global _VOCAB_PARALLEL_HOOK_INSTALLED
    if _VOCAB_PARALLEL_HOOK_INSTALLED:
        return True
    try:
        from vllm.distributed import get_tensor_model_parallel_world_size
        from vllm.model_executor.layers import vocab_parallel_embedding as vpe
    except ImportError:
        return False

    orig_init = getattr(vpe.VocabParallelEmbedding, "__init__", None)
    if orig_init is None or getattr(orig_init, "_spark_nemochonk_vpe_hook", False):
        return False

    default_pad = getattr(vpe, "DEFAULT_VOCAB_PADDING_SIZE", 64)
    sig = inspect.signature(orig_init)

    def wrapped_vpe_init(self: Any, *args: Any, **kwargs: Any) -> None:
        bound = sig.bind(self, *args, **kwargs)
        bound.apply_defaults()
        disable_tp = bool(bound.arguments.get("disable_tp", False))
        parallel_group = bound.arguments.get("parallel_group", None)
        if disable_tp:
            tp_size = 1
        elif parallel_group is not None:
            tp_size = int(parallel_group.world_size)
        else:
            tp_size = int(get_tensor_model_parallel_world_size())
        raw_pad = bound.arguments.get("padding_size")
        if raw_pad is None:
            raw_pad = default_pad
        bound.arguments["padding_size"] = math.lcm(int(raw_pad), max(1, tp_size))
        orig_init(*bound.args, **bound.kwargs)

    wrapped_vpe_init._spark_nemochonk_vpe_hook = True  # type: ignore[attr-defined]
    vpe.VocabParallelEmbedding.__init__ = wrapped_vpe_init  # type: ignore[method-assign]
    _VOCAB_PARALLEL_HOOK_INSTALLED = True
    return True


def apply_tp_padding_to_vllm_config(vllm_config: Any) -> NemoChonkTPGeometry | None:
    """Apply uneven-TP padding across target model, multimodal ViT, and MTP drafter."""
    model_config = getattr(vllm_config, "model_config", None)
    parallel_config = getattr(vllm_config, "parallel_config", None)
    if model_config is None or parallel_config is None:
        return None

    tp_size = int(getattr(parallel_config, "tensor_parallel_size", 1) or 1)
    text_config = getattr(
        model_config,
        "hf_text_config",
        getattr(model_config.hf_config, "text_config", model_config.hf_config),
    )
    if getattr(text_config, "model_type", None) not in (
        "mistral_large5",
        "mistral_large5_mtp",
    ):
        return None

    pattern = str(getattr(text_config, "hybrid_layer_pattern", "") or "")
    geom = apply_tp_padding_to_model_config(
        model_config, tp_size, preserve_pattern=pattern
    )
    if geom is None:
        geom = apply_tp_padding_to_text_config(
            text_config, tp_size, preserve_pattern=pattern
        )

    from .cert2_lmhead import is_mtp_shared_cert2_enabled

    spec_cfg = getattr(vllm_config, "speculative_config", None)
    if (
        spec_cfg is not None
        and is_mtp_shared_cert2_enabled()
        and getattr(spec_cfg, "draft_lm_head_quantization", None) is not None
    ):
        logger.info(
            "Spark NemoChonk MTP: VLLM_NEMOCHONK_MTP_SHARED_CERT2=1 clearing "
            "draft_lm_head_quantization (%r -> None) for zero-copy BF12+CSR + CERT=2 sharing.",
            spec_cfg.draft_lm_head_quantization,
        )
        spec_cfg.draft_lm_head_quantization = None
    draft_mc = getattr(spec_cfg, "draft_model_config", None) if spec_cfg is not None else None
    if draft_mc is not None:
        draft_tp = int(
            getattr(spec_cfg, "draft_tensor_parallel_size", None) or tp_size
        )
        apply_tp_padding_to_model_config(
            draft_mc, draft_tp, preserve_pattern=pattern
        )

    if geom.needs_padding:
        logger.warning(
            "Spark NemoChonk lossless uneven-TP%d geometry active: "
            "GDP heads %d->%d (%d/rank), DSA Q heads %d->%d (%d/rank), "
            "MoE width %d->%d (%d/rank), MLP width %d->%d (%d/rank), "
            "MTP eagle_linear %d->%d (%d/rank).",
            tp_size,
            geom.orig_gdp_heads,
            geom.padded_gdp_heads,
            geom.padded_gdp_heads // tp_size,
            geom.orig_dsa_heads,
            geom.padded_dsa_heads,
            geom.padded_dsa_heads // tp_size,
            geom.orig_moe_inter,
            geom.padded_moe_inter,
            geom.padded_moe_inter // tp_size,
            geom.orig_mlp_inter,
            geom.padded_mlp_inter,
            geom.padded_mlp_inter // tp_size,
            geom.orig_eagle_input,
            geom.padded_eagle_input,
            geom.padded_eagle_input // tp_size,
        )
    return geom


def _pad_and_permute_dim(
    tensor: Any,
    dim: int,
    orig_size: int,
    padded_size: int,
    tp_size: int,
    perm: tuple[int, ...] | None,
    *,
    fill_value: int | float = 0,
) -> Any:
    """Pad ``tensor`` along ``dim`` from ``orig_size`` to ``padded_size`` and permute ``tp_size`` chunks."""
    if dim >= len(tensor.shape) or -dim > len(tensor.shape):
        return tensor
    actual = int(tensor.shape[dim])
    if actual == padded_size and (
        perm is None or tp_size <= 1 or perm == tuple(range(tp_size))
    ):
        return tensor
    if actual not in (orig_size, padded_size):
        # Clean lossless passthrough on unexpected/custom tensor shapes.
        logger.debug(
            "Skipping uneven-TP pad/permute on custom shape %s (dim=%d: actual=%d, expected=%d/%d).",
            tuple(tensor.shape),
            dim,
            actual,
            orig_size,
            padded_size,
        )
        return tensor

    # Zero-copy virtual meta-tensor fast path when `DirectShardSession` is active:
    if (
        torch is not None
        and isinstance(tensor, torch.Tensor)
        and tensor.device.type == "meta"
    ):
        virtual = try_register_padded_meta_tensor(
            tensor,
            dim=dim,
            orig_size=actual,
            padded_size=padded_size,
            tp_size=tp_size,
            perm=perm,
            fill_value=fill_value,
        )
        if virtual is not None:
            return virtual

    if torch is None or not isinstance(tensor, torch.Tensor):
        import numpy as np

        arr = np.asarray(tensor)
        if actual < padded_size:
            pad_shape = list(arr.shape)
            pad_shape[dim] = padded_size - actual
            pad_arr = np.full(pad_shape, fill_value, dtype=arr.dtype)
            arr = np.concatenate((arr, pad_arr), axis=dim)
        if perm is not None and tp_size > 1 and perm != tuple(range(tp_size)):
            chunks = np.split(arr, tp_size, axis=dim)
            arr = np.concatenate([chunks[perm[r]] for r in range(tp_size)], axis=dim)
        return np.ascontiguousarray(arr)

    out = tensor
    if actual < padded_size:
        pad_shape = list(tensor.shape)
        pad_shape[dim] = padded_size - actual
        if fill_value == 0:
            pad = torch.zeros(pad_shape, dtype=tensor.dtype, device=tensor.device)
        else:
            pad = torch.full(
                pad_shape, fill_value, dtype=tensor.dtype, device=tensor.device
            )
        out = torch.cat((tensor, pad), dim=dim)

    if perm is not None and tp_size > 1 and perm != tuple(range(tp_size)):
        chunks = out.chunk(tp_size, dim=dim)
        out = torch.cat([chunks[perm[r]] for r in range(tp_size)], dim=dim)

    return out.contiguous()


def _pad_and_permute_sections(
    tensor: Any,
    dim: int,
    sections: Sequence[VirtualSectionSpec],
) -> Any:
    """Pad & water-fill permute an already-fused multi-section projection along ``dim``."""
    if dim >= len(tensor.shape) or -dim > len(tensor.shape):
        return tensor
    actual = int(tensor.shape[dim])
    total_orig = sum(int(s.orig_size) for s in sections)
    total_padded = sum(int(s.padded_size) for s in sections)
    if actual == total_padded and all(
        (not s.sharded or s.tp_size <= 1 or s.perm is None or s.perm == tuple(range(s.tp_size)))
        for s in sections
    ):
        return tensor
    if actual not in (total_orig, total_padded):
        logger.debug(
            "Skipping multi-section pad/permute on custom shape %s (dim=%d: actual=%d, expected=%d/%d).",
            tuple(tensor.shape),
            dim,
            actual,
            total_orig,
            total_padded,
        )
        return tensor

    eff_sections = (
        tuple(sections)
        if actual == total_orig
        else tuple(
            VirtualSectionSpec(
                orig_size=s.padded_size,
                padded_size=s.padded_size,
                tp_size=s.tp_size,
                perm=s.perm,
                fill_value=s.fill_value,
                sharded=s.sharded,
            )
            for s in sections
        )
    )

    if (
        torch is not None
        and isinstance(tensor, torch.Tensor)
        and tensor.device.type == "meta"
    ):
        virtual = try_register_multisection_meta_tensor(
            tensor,
            dim=dim,
            sections=eff_sections,
        )
        if virtual is not None:
            return virtual

    if torch is None or not isinstance(tensor, torch.Tensor):
        import numpy as np

        arr = np.asarray(tensor)
        split_pts = []
        acc = 0
        for s in eff_sections[:-1]:
            acc += s.orig_size
            split_pts.append(acc)
        parts = np.split(arr, split_pts, axis=dim)
        out_parts = [
            _pad_and_permute_dim(
                part,
                dim=dim,
                orig_size=s.orig_size,
                padded_size=s.padded_size,
                tp_size=s.tp_size if s.sharded else 1,
                perm=s.perm if s.sharded else None,
                fill_value=s.fill_value,
            )
            for part, s in zip(parts, eff_sections)
        ]
        return np.ascontiguousarray(np.concatenate(out_parts, axis=dim))

    parts_t = torch.split(tensor, [s.orig_size for s in eff_sections], dim=dim)
    out_parts_t = [
        _pad_and_permute_dim(
            part,
            dim=dim,
            orig_size=s.orig_size,
            padded_size=s.padded_size,
            tp_size=s.tp_size if s.sharded else 1,
            perm=s.perm if s.sharded else None,
            fill_value=s.fill_value,
        )
        for part, s in zip(parts_t, eff_sections)
    ]
    return torch.cat(out_parts_t, dim=dim).contiguous()


def _inspect_root_moe_dest(
    root: Any, block_idx: int, is_shared_expert: bool
) -> tuple[int | None, int | None]:
    """Inspect constructed MoE module on ``root`` for ``(dest_per_rank, tp_rank)``."""
    if root is None:
        return (None, None)
    model = getattr(root, "model", root)
    layers = getattr(model, "layers", None)
    if layers is None:
        return (None, None)
    layer_mod = None
    if hasattr(layers, "keys"):
        key = str(block_idx)
        if hasattr(layers, "get"):
            layer_mod = layers.get(key)
        elif key in layers:
            # `torch.nn.ModuleDict` is keyed like a mapping but has no `.get()`.
            layer_mod = layers[key]
    elif hasattr(layers, "__len__") and 0 <= block_idx < len(layers):
        layer_mod = layers[block_idx]
    mlp = getattr(layer_mod, "mlp", None) if layer_mod is not None else None
    if mlp is None:
        return (None, None)

    if is_shared_expert:
        se = getattr(mlp, "shared_experts", None)
        se_w1 = getattr(se, "w1", None)
        if se_w1 is not None:
            w = getattr(se_w1, "weight", None)
            dest = int(w.shape[0]) if (w is not None and getattr(w, "ndim", 0) == 2 and int(w.shape[0]) > 0) else None
            if dest is None:
                orig_sh = getattr(se_w1, "_bf12_orig_shape", None)
                dest = int(orig_sh[0]) if orig_sh else None
            rank = getattr(se_w1, "tp_rank", None)
            return (dest, int(rank) if rank is not None else None)
        se_gu = getattr(se, "gate_up_proj", None)
        if se_gu is not None:
            w = getattr(se_gu, "weight", None)
            dest = (int(w.shape[0]) // 2) if (w is not None and getattr(w, "ndim", 0) == 2 and int(w.shape[0]) > 0) else None
            if dest is None:
                orig_sh = getattr(se_gu, "_bf12_orig_shape", None)
                dest = (int(orig_sh[0]) // 2) if orig_sh else None
            rank = getattr(se_gu, "tp_rank", None)
            return (dest, int(rank) if rank is not None else None)
        return (None, None)

    exps = getattr(mlp, "experts", None)
    if exps is None:
        return (None, None)
    moe_cfg = getattr(exps, "moe_config", None)
    dest = getattr(exps, "intermediate_size_per_partition", None)
    if dest is None and moe_cfg is not None:
        dest = getattr(moe_cfg, "intermediate_size_per_partition", None)
    if dest is None:
        routed = getattr(exps, "routed_experts", None) or exps
        w13 = getattr(routed, "w13_weight", None)
        if w13 is not None and getattr(w13, "ndim", 0) == 3 and int(w13.shape[1]) > 0:
            w13_shards = int(getattr(routed, "w13_num_shards", getattr(exps, "w13_num_shards", 1)) or 1)
            dest = int(w13.shape[1]) // max(1, w13_shards)
    rank = getattr(moe_cfg, "tp_rank", getattr(exps, "tp_rank", None))
    return (
        int(dest) if dest is not None else None,
        int(rank) if rank is not None else None,
    )


def _slice_or_pad_moe_for_rank(
    tensor: Any,
    *,
    dim: int,
    orig_units: int,
    padded_units: int,
    dest_per_rank_units: int,
    tp_size: int,
    tp_rank: int,
    perm: tuple[int, ...] | None,
    fill_value: int | float,
    return_local_shard: bool,
    stats: dict[str, int] | None,
) -> Any:
    """Slice ``[:dest_per_rank_units]`` for ``tp_rank`` without allocating/filling padding when pre-trimmed."""
    actual = int(tensor.shape[dim])
    if actual not in (orig_units, padded_units):
        raise ValueError(
            f"Unexpected MoE tensor shape {tuple(tensor.shape)} on dim {dim}: "
            f"expected {orig_units} (or {padded_units})"
        )

    padded_per_rank_units = padded_units // tp_size
    logical_idx = perm[tp_rank] if (perm is not None and len(perm) == tp_size) else tp_rank
    src_start = logical_idx * padded_per_rank_units
    avail_units = max(0, min(actual - src_start, padded_per_rank_units))
    is_torch = torch is not None and isinstance(tensor, torch.Tensor)
    is_meta = is_torch and tensor.device.type == "meta"

    if is_meta:
        v_shard = dest_per_rank_units if dest_per_rank_units <= avail_units else None
        virtual = try_register_padded_meta_tensor(
            tensor,
            dim=dim,
            orig_size=actual,
            padded_size=padded_units,
            tp_size=tp_size,
            perm=perm,
            fill_value=fill_value,
            virtual_shard_size=v_shard,
        )
        if virtual is not None:
            if stats is not None:
                if dest_per_rank_units <= avail_units:
                    stats["pretrim_slices"] = stats.get("pretrim_slices", 0) + 1
                else:
                    stats["pad_fill_writes"] = stats.get("pad_fill_writes", 0) + 1
            if return_local_shard:
                eff_w = dest_per_rank_units if v_shard is not None else padded_per_rank_units
                return virtual.narrow(dim, tp_rank * eff_w, dest_per_rank_units)
            return virtual

    if dest_per_rank_units <= avail_units:
        if stats is not None:
            stats["pretrim_slices"] = stats.get("pretrim_slices", 0) + 1
        if is_torch:
            local_shard = tensor.narrow(dim, src_start, dest_per_rank_units)
            if return_local_shard:
                return local_shard
            total_dest = tp_size * dest_per_rank_units
            win_start = src_start - tp_rank * dest_per_rank_units
            if win_start >= 0 and (win_start + total_dest) <= actual:
                return tensor.narrow(dim, win_start, total_dest)
            out_shape = list(tensor.shape)
            out_shape[dim] = total_dest
            out = torch.empty(out_shape, dtype=tensor.dtype, device=tensor.device)
            out.narrow(dim, tp_rank * dest_per_rank_units, dest_per_rank_units).copy_(
                local_shard
            )
            return out

        import numpy as np

        arr = np.asarray(tensor)
        slc = [slice(None)] * arr.ndim
        slc[dim] = slice(src_start, src_start + dest_per_rank_units)
        local_arr = arr[tuple(slc)]
        if return_local_shard:
            return local_arr
        total_dest = tp_size * dest_per_rank_units
        win_start = src_start - tp_rank * dest_per_rank_units
        if win_start >= 0 and (win_start + total_dest) <= actual:
            w_slc = [slice(None)] * arr.ndim
            w_slc[dim] = slice(win_start, win_start + total_dest)
            return arr[tuple(w_slc)]
        out_shape = list(arr.shape)
        out_shape[dim] = total_dest
        out_arr = np.empty(out_shape, dtype=arr.dtype)
        d_slc = [slice(None)] * arr.ndim
        d_slc[dim] = slice(
            tp_rank * dest_per_rank_units, (tp_rank + 1) * dest_per_rank_units
        )
        out_arr[tuple(d_slc)] = local_arr
        return out_arr

    # Non-pretrimmed padded destination (`dest_per_rank_units > avail_units`):
    pad_len = dest_per_rank_units - avail_units
    if stats is not None:
        stats["pad_fill_writes"] = stats.get("pad_fill_writes", 0) + 1
    if is_torch:
        parts: list[Any] = []
        if avail_units > 0:
            parts.append(tensor.narrow(dim, src_start, avail_units))
        pad_shape = list(tensor.shape)
        pad_shape[dim] = pad_len
        if fill_value == 0:
            parts.append(torch.zeros(pad_shape, dtype=tensor.dtype, device=tensor.device))
        else:
            parts.append(
                torch.full(pad_shape, fill_value, dtype=tensor.dtype, device=tensor.device)
            )
        local_padded = parts[0] if len(parts) == 1 else torch.cat(parts, dim=dim)
        if return_local_shard:
            return local_padded
        out_shape = list(tensor.shape)
        out_shape[dim] = tp_size * dest_per_rank_units
        out = torch.empty(out_shape, dtype=tensor.dtype, device=tensor.device)
        out.narrow(dim, tp_rank * dest_per_rank_units, dest_per_rank_units).copy_(
            local_padded
        )
        return out

    import numpy as np

    arr = np.asarray(tensor)
    np_parts = []
    if avail_units > 0:
        slc = [slice(None)] * arr.ndim
        slc[dim] = slice(src_start, src_start + avail_units)
        np_parts.append(arr[tuple(slc)])
    pad_shape = list(arr.shape)
    pad_shape[dim] = pad_len
    np_parts.append(np.full(pad_shape, fill_value, dtype=arr.dtype))
    local_np = np_parts[0] if len(np_parts) == 1 else np.concatenate(np_parts, axis=dim)
    if return_local_shard:
        return local_np
    out_shape = list(arr.shape)
    out_shape[dim] = tp_size * dest_per_rank_units
    out_np = np.empty(out_shape, dtype=arr.dtype)
    d_slc = [slice(None)] * arr.ndim
    d_slc[dim] = slice(
        tp_rank * dest_per_rank_units, (tp_rank + 1) * dest_per_rank_units
    )
    out_np[tuple(d_slc)] = local_np
    return out_np


def pad_and_permute_nemochonk_weight(
    mapped_name: str,
    tensor: Any,
    text_config: Any,
    tp_size: int | None = None,
    *,
    balanced: bool | None = None,
    tp_rank: int | None = None,
    root: Any | None = None,
    dest_per_rank: int | None = None,
    return_local_shard: bool = False,
    stats: dict[str, int] | None = None,
) -> Any:
    """Pad & water-fill permute a mapped ``MistralLarge5`` or ``MistralLarge5MTP`` tensor."""
    resolved_tp = int(
        tp_size
        if tp_size is not None
        else (getattr(text_config, "nemochonk_tp_size", 1) or 1)
    )
    if resolved_tp <= 1:
        return tensor

    geom = compute_tp_geometry(text_config, resolved_tp)
    if not geom.needs_padding:
        return tensor

    use_balance = (
        is_balanced_placement_enabled() if balanced is None else bool(balanced)
    )
    plan = (
        compute_nemochonk_shard_plan(
            resolved_tp,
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
        if (use_balance and geom.hybrid_layer_pattern)
        else None
    )

    # 1. MTP eagle_linear [hidden_size, 2 * hidden_size] -> pad dim=1, monotonic rank order.
    if mapped_name == "model.eagle_linear.weight":
        return _pad_and_permute_dim(
            tensor,
            dim=1,
            orig_size=geom.orig_eagle_input,
            padded_size=geom.padded_eagle_input,
            tp_size=resolved_tp,
            perm=None,
        )

    m = _LAYER_RE.match(mapped_name)
    if m is None:
        return tensor
    block_idx = int(m.group(1))
    rest = m.group(2)

    gdp_perm = plan["gdp"].get(block_idx) if plan is not None else None
    dsa_perm = plan["dsa"].get(block_idx) if plan is not None else None
    moe_perm = plan["moe"].get(block_idx) if plan is not None else None
    mlp_perm = plan["mlp"].get(block_idx) if plan is not None else None

    # 2. Sequence mixers: GDP vs DSA Sparse MQA (both separate and fused projections).
    if rest.startswith("self_attn."):
        sub = rest.removeprefix("self_attn.")

        # Already-fused GDP multi-section projections:
        if sub == "wqkv_gate.weight":
            factors = (
                geom.gdp_k_dim,
                geom.gdp_householder * geom.gdp_k_dim,
                geom.gdp_householder * geom.gdp_v_dim,
                geom.gdp_v_dim,
            )
            return _pad_and_permute_sections(
                tensor,
                dim=0,
                sections=[
                    VirtualSectionSpec(
                        orig_size=geom.orig_gdp_heads * f,
                        padded_size=geom.padded_gdp_heads * f,
                        tp_size=resolved_tp,
                        perm=gdp_perm,
                    )
                    for f in factors
                ],
            )
        if sub == "w_decay_beta.weight":
            factors_db = (1, geom.gdp_householder)
            return _pad_and_permute_sections(
                tensor,
                dim=0,
                sections=[
                    VirtualSectionSpec(
                        orig_size=geom.orig_gdp_heads * f,
                        padded_size=geom.padded_gdp_heads * f,
                        tp_size=resolved_tp,
                        perm=gdp_perm,
                    )
                    for f in factors_db
                ],
            )
        if sub == "conv1d.weight":
            factors_conv = (
                geom.gdp_k_dim,
                geom.gdp_householder * geom.gdp_k_dim,
                geom.gdp_householder * geom.gdp_v_dim,
            )
            return _pad_and_permute_sections(
                tensor,
                dim=0,
                sections=[
                    VirtualSectionSpec(
                        orig_size=geom.orig_gdp_heads * f,
                        padded_size=geom.padded_gdp_heads * f,
                        tp_size=resolved_tp,
                        perm=gdp_perm,
                    )
                    for f in factors_conv
                ],
            )
        if sub == "qkv_proj.weight":
            kv_dim = geom.dsa_kv_heads * geom.dsa_head_dim
            kv_sharded = (geom.dsa_kv_heads >= resolved_tp) and (
                geom.dsa_kv_heads % resolved_tp == 0
            )
            return _pad_and_permute_sections(
                tensor,
                dim=0,
                sections=[
                    VirtualSectionSpec(
                        orig_size=geom.orig_dsa_heads * geom.dsa_head_dim,
                        padded_size=geom.padded_dsa_heads * geom.dsa_head_dim,
                        tp_size=resolved_tp,
                        perm=dsa_perm,
                        sharded=True,
                    ),
                    VirtualSectionSpec(
                        orig_size=kv_dim,
                        padded_size=kv_dim,
                        tp_size=resolved_tp if kv_sharded else 1,
                        perm=None,
                        sharded=kv_sharded,
                    ),
                    VirtualSectionSpec(
                        orig_size=kv_dim,
                        padded_size=kv_dim,
                        tp_size=resolved_tp if kv_sharded else 1,
                        perm=None,
                        sharded=kv_sharded,
                    ),
                ],
            )

        gdp_dim0_factors: dict[str, int] = {
            "wk.weight": geom.gdp_householder * geom.gdp_k_dim,
            "wv.weight": geom.gdp_householder * geom.gdp_v_dim,
            "wo_gate.weight": geom.gdp_v_dim,
            "w_decay.weight": 1,
            "w_beta.weight": geom.gdp_householder,
            "q_conv1d.weight": geom.gdp_k_dim,
            "k_conv1d.weight": geom.gdp_householder * geom.gdp_k_dim,
            "v_conv1d.weight": geom.gdp_householder * geom.gdp_v_dim,
            "A_log": 1,
            "dt_bias": 1,
            "o_norm.weight": geom.gdp_v_dim,
        }
        if sub in gdp_dim0_factors and not (
            sub in ("wk.weight", "wv.weight")
            and int(tensor.shape[0]) == geom.dsa_kv_heads * geom.dsa_head_dim
        ):
            factor = gdp_dim0_factors[sub]
            return _pad_and_permute_dim(
                tensor,
                dim=0,
                orig_size=geom.orig_gdp_heads * factor,
                padded_size=geom.padded_gdp_heads * factor,
                tp_size=resolved_tp,
                perm=gdp_perm,
            )

        if sub == "wq.weight":
            gdp_q = geom.orig_gdp_heads * geom.gdp_k_dim
            dsa_q = geom.orig_dsa_heads * geom.dsa_head_dim
            if int(tensor.shape[0]) in (gdp_q, geom.padded_gdp_heads * geom.gdp_k_dim):
                return _pad_and_permute_dim(
                    tensor,
                    dim=0,
                    orig_size=gdp_q,
                    padded_size=geom.padded_gdp_heads * geom.gdp_k_dim,
                    tp_size=resolved_tp,
                    perm=gdp_perm,
                )
            if int(tensor.shape[0]) in (dsa_q, geom.padded_dsa_heads * geom.dsa_head_dim):
                return _pad_and_permute_dim(
                    tensor,
                    dim=0,
                    orig_size=dsa_q,
                    padded_size=geom.padded_dsa_heads * geom.dsa_head_dim,
                    tp_size=resolved_tp,
                    perm=dsa_perm,
                )

        if sub == "o_proj.weight" and len(tensor.shape) >= 2:
            gdp_o = geom.orig_gdp_heads * geom.gdp_v_dim
            dsa_o = geom.orig_dsa_heads * geom.dsa_head_dim
            if int(tensor.shape[1]) in (gdp_o, geom.padded_gdp_heads * geom.gdp_v_dim):
                return _pad_and_permute_dim(
                    tensor,
                    dim=1,
                    orig_size=gdp_o,
                    padded_size=geom.padded_gdp_heads * geom.gdp_v_dim,
                    tp_size=resolved_tp,
                    perm=gdp_perm,
                )
            if int(tensor.shape[1]) in (dsa_o, geom.padded_dsa_heads * geom.dsa_head_dim):
                return _pad_and_permute_dim(
                    tensor,
                    dim=1,
                    orig_size=dsa_o,
                    padded_size=geom.padded_dsa_heads * geom.dsa_head_dim,
                    tp_size=resolved_tp,
                    perm=dsa_perm,
                )
        return tensor

    # 3. Shared experts & routed MXFP4 experts (both 2D per-expert and 3D [E, N, K] stacked).
    is_shared_w1 = rest == "mlp.shared_experts.w1.weight"
    is_shared_gu = rest == "mlp.shared_experts.gate_up_proj.weight"
    is_shared_w2 = rest in ("mlp.shared_experts.w2.weight", "mlp.shared_experts.down_proj.weight")
    exp_m = None if (is_shared_w1 or is_shared_gu or is_shared_w2) else _EXPERT_RE.match(rest)
    stacked_m = (
        None
        if (is_shared_w1 or is_shared_gu or is_shared_w2 or exp_m is not None or len(tensor.shape) != 3)
        else _STACKED_EXPERT_RE.match(rest)
    )
    if is_shared_w1 or is_shared_gu or is_shared_w2 or exp_m is not None or stacked_m is not None:
        is_shared = is_shared_w1 or is_shared_gu or is_shared_w2
        eff_dest, root_rank = _inspect_root_moe_dest(root, block_idx, is_shared)
        if dest_per_rank is not None:
            eff_dest = int(dest_per_rank)
        eff_rank = int(tp_rank) if tp_rank is not None else root_rank
        if eff_rank is None and (root is not None or dest_per_rank is not None):
            try:
                from vllm.distributed import get_tensor_model_parallel_rank

                eff_rank = int(get_tensor_model_parallel_rank())
            except Exception:  # noqa: BLE001
                eff_rank = None
        if eff_rank is not None and eff_dest is None:
            from .pretrim_moe import resolve_layer_moe_shard_info

            _, _, _, eff_dest = resolve_layer_moe_shard_info(
                text_config,
                f"model.layers.{block_idx}.mlp",
                resolved_tp,
                eff_rank,
                balanced=balanced,
            )

        if is_shared_gu:
            padded_per_rank = geom.padded_moe_inter // resolved_tp
            logical_idx = (
                moe_perm[eff_rank]
                if (eff_rank is not None and moe_perm is not None and len(moe_perm) == resolved_tp)
                else (eff_rank if eff_rank is not None else 0)
            )
            avail = max(0, min(geom.orig_moe_inter - logical_idx * padded_per_rank, padded_per_rank))
            v_shard = (
                eff_dest
                if (eff_rank is not None and eff_dest is not None and eff_dest <= avail)
                else None
            )
            if stats is not None:
                if v_shard is not None:
                    stats["pretrim_slices"] = stats.get("pretrim_slices", 0) + 1
                elif int(tensor.shape[0]) < 2 * geom.padded_moe_inter:
                    stats["pad_fill_writes"] = stats.get("pad_fill_writes", 0) + 1
            if v_shard is not None and not (
                torch is not None and isinstance(tensor, torch.Tensor) and tensor.device.type == "meta"
            ):
                half = int(tensor.shape[0]) // 2
                s0 = _slice_or_pad_moe_for_rank(
                    tensor.narrow(0, 0, half) if (torch is not None and isinstance(tensor, torch.Tensor)) else tensor[:half],
                    dim=0,
                    orig_units=geom.orig_moe_inter,
                    padded_units=geom.padded_moe_inter,
                    dest_per_rank_units=eff_dest,
                    tp_size=resolved_tp,
                    tp_rank=eff_rank,
                    perm=moe_perm,
                    fill_value=0,
                    return_local_shard=return_local_shard,
                    stats=None,
                )
                s1 = _slice_or_pad_moe_for_rank(
                    tensor.narrow(0, half, half) if (torch is not None and isinstance(tensor, torch.Tensor)) else tensor[half:],
                    dim=0,
                    orig_units=geom.orig_moe_inter,
                    padded_units=geom.padded_moe_inter,
                    dest_per_rank_units=eff_dest,
                    tp_size=resolved_tp,
                    tp_rank=eff_rank,
                    perm=moe_perm,
                    fill_value=0,
                    return_local_shard=return_local_shard,
                    stats=None,
                )
                if torch is not None and isinstance(tensor, torch.Tensor):
                    return torch.cat((s0, s1), dim=0)
                import numpy as np

                return np.concatenate((s0, s1), axis=0)
            return _pad_and_permute_sections(
                tensor,
                dim=0,
                sections=[
                    VirtualSectionSpec(
                        orig_size=geom.orig_moe_inter,
                        padded_size=geom.padded_moe_inter,
                        tp_size=resolved_tp,
                        perm=moe_perm,
                        virtual_shard_size=v_shard,
                    )
                    for _ in range(2)
                ],
            )

        if is_shared_w1:
            moe_dim, divisor, fill_val = 0, 1, 0
        elif is_shared_w2:
            moe_dim, divisor, fill_val = 1, 1, 0
        elif exp_m is not None:
            which, kind = exp_m.groups()
            if which == "w1" and kind == "weight":
                moe_dim, divisor, fill_val = 0, 1, 0
            elif which == "w1" and kind == "weight_scale":
                moe_dim, divisor, fill_val = 0, 1, UE8M0_UNIT_SCALE
            elif which == "w2" and kind == "weight":
                moe_dim, divisor, fill_val = 1, 2, 0
            else:
                moe_dim, divisor, fill_val = 1, 32, UE8M0_UNIT_SCALE
        else:
            assert stacked_m is not None
            leaf = stacked_m.group(1)
            if leaf in ("w13_weight", "w1.weight"):
                moe_dim, divisor, fill_val = 1, 1, 0
            elif leaf in ("w13_weight_scale", "w1.weight_scale"):
                moe_dim, divisor, fill_val = 1, 1, UE8M0_UNIT_SCALE
            elif leaf in ("w2_weight", "w2.weight"):
                moe_dim, divisor, fill_val = 2, 2, 0
            else:
                moe_dim, divisor, fill_val = 2, 32, UE8M0_UNIT_SCALE

        if eff_rank is not None and eff_dest is not None:
            return _slice_or_pad_moe_for_rank(
                tensor,
                dim=moe_dim,
                orig_units=geom.orig_moe_inter // divisor,
                padded_units=geom.padded_moe_inter // divisor,
                dest_per_rank_units=eff_dest // divisor,
                tp_size=resolved_tp,
                tp_rank=eff_rank,
                perm=moe_perm,
                fill_value=fill_val,
                return_local_shard=return_local_shard,
                stats=stats,
            )

        if stats is not None and int(tensor.shape[moe_dim]) < (geom.padded_moe_inter // divisor):
            stats["pad_fill_writes"] = stats.get("pad_fill_writes", 0) + 1
        return _pad_and_permute_dim(
            tensor,
            dim=moe_dim,
            orig_size=geom.orig_moe_inter // divisor,
            padded_size=geom.padded_moe_inter // divisor,
            tp_size=resolved_tp,
            perm=moe_perm,
            fill_value=fill_val,
        )

    # 4. Plain dense clamped-ReLU2 MLPs (`mlp.w1.weight`, `mlp.w2.weight`, `mlp.gate_up_proj.weight`).
    if rest == "mlp.w1.weight":
        return _pad_and_permute_dim(
            tensor,
            dim=0,
            orig_size=geom.orig_mlp_inter,
            padded_size=geom.padded_mlp_inter,
            tp_size=resolved_tp,
            perm=mlp_perm,
        )
    if rest == "mlp.gate_up_proj.weight":
        return _pad_and_permute_sections(
            tensor,
            dim=0,
            sections=[
                VirtualSectionSpec(
                    orig_size=geom.orig_mlp_inter,
                    padded_size=geom.padded_mlp_inter,
                    tp_size=resolved_tp,
                    perm=mlp_perm,
                )
                for _ in range(2)
            ],
        )
    if rest in ("mlp.w2.weight", "mlp.down_proj.weight"):
        return _pad_and_permute_dim(
            tensor,
            dim=1,
            orig_size=geom.orig_mlp_inter,
            padded_size=geom.padded_mlp_inter,
            tp_size=resolved_tp,
            perm=mlp_perm,
        )

    return tensor


_EAGLE_SHARD_BUFFERS: dict[tuple[Any, int, Any, int, int], Any] = {}
_REGISTERED_MTP_MODELS: dict[int, Any] = {}
_MTP_PROLOGUE_VLLM_OP_REGISTERED = False


def is_mtp_fused_prologue_enabled() -> bool:
    raw = os.environ.get("VLLM_NEMOCHONK_MTP_FUSED_PROLOGUE", "1")
    return raw.strip().lower() not in ("0", "false", "off", "no", "")


def clear_eagle_shard_buffers() -> None:
    """Release cached static zero-initialized EAGLE shard buffers."""
    _EAGLE_SHARD_BUFFERS.clear()


def _get_or_alloc_eagle_shard_out_2d(
    dev: Any,
    dtype: Any,
    m: int,
    shard_size: int,
    tp_rank: int,
) -> Any:
    is_cuda = getattr(dev, "type", None) == "cuda"
    capturing = bool(is_cuda and torch.cuda.is_current_stream_capturing())
    stream_id = int(torch.cuda.current_stream(dev).cuda_stream) if is_cuda else 0
    key = (dev, stream_id, dtype, int(shard_size), int(tp_rank))
    buf = _EAGLE_SHARD_BUFFERS.get(key)
    if buf is None and capturing and is_cuda:
        default_sid = int(torch.cuda.default_stream(dev).cuda_stream)
        buf = _EAGLE_SHARD_BUFFERS.get(
            (dev, default_sid, dtype, int(shard_size), int(tp_rank))
        )

    if buf is None or int(buf.shape[0]) < m:
        if capturing:
            buf = torch.zeros((m, shard_size), dtype=dtype, device=dev)
        else:
            prev_cap = int(buf.shape[0]) if buf is not None else 0
            cap = max(m, 64, prev_cap * 2)
            buf = torch.zeros((cap, shard_size), dtype=dtype, device=dev)
            _EAGLE_SHARD_BUFFERS[key] = buf
    return buf[:m]


def _extract_vocab_parallel_bounds(embed_tokens: Any, num_rows: int) -> tuple[int, int, int, int, int]:
    shard_idx = getattr(embed_tokens, "shard_indices", None)
    if shard_idx is not None:
        org_start = int(getattr(shard_idx, "org_vocab_start_index", 0))
        org_end = int(getattr(shard_idx, "org_vocab_end_index", org_start + num_rows))
        num_org_pad = int(getattr(shard_idx, "num_org_vocab_padding", 0))
        add_start = int(getattr(shard_idx, "added_vocab_start_index", org_end))
        add_end = int(getattr(shard_idx, "added_vocab_end_index", add_start))
        return (org_start, org_end, num_org_pad, add_start, add_end)
    v_start = int(getattr(embed_tokens, "vocab_start_index", 0))
    v_end = int(getattr(embed_tokens, "vocab_end_index", v_start + num_rows))
    return (v_start, v_end, 0, v_end, v_end)


def try_fused_mtp_prologue(
    input_ids: Any,
    positions: Any,
    hidden_states: Any,
    *,
    embed_tokens: Any,
    norm_e: Any = None,
    norm_h: Any = None,
    tp_rank: int,
    tp_size: int,
    padded_total_size: int | None = None,
    mask_bos_pos0: bool = True,
    comm_override: Any = None,
    allow_cpu_for_sim: bool = False,
) -> Any | None:
    """Track 10B-1 (`ABI v3`): 2-kernel PDL MTP prologue (`VocabParallelEmbedding` + BOS mask + RoCE + `norm_e`/`norm_h` + EAGLE shard)."""
    if not is_mtp_fused_prologue_enabled() or torch is None:
        return None
    if not isinstance(input_ids, torch.Tensor) or not isinstance(hidden_states, torch.Tensor):
        return None
    if hidden_states.dtype != torch.bfloat16:
        return None
    if input_ids.dtype not in (torch.int32, torch.int64):
        return None

    from .fused_roce_wideresidual import (
        _COMM_OVERRIDE_FOR_TESTS,
        _pdl_flag_for_device,
        _resolve_tp_sparknet_comm,
        _stream_ptr,
        frwr_loaded_abi,
        fused_roce_max_tokens,
        load_fused_roce_wr_lib,
    )

    if allow_cpu_for_sim or _COMM_OVERRIDE_FOR_TESTS is not None or comm_override is not None:
        allow_cpu_for_sim = True
    if not (hidden_states.is_cuda or allow_cpu_for_sim):
        return None

    orig_prefix = hidden_states.shape[:-1]
    is_2d = hidden_states.ndim == 2
    hidden_size = int(hidden_states.shape[-1])
    if hidden_size != 5632:
        return None
    flat_h = hidden_states if is_2d else hidden_states.reshape(-1, hidden_size)
    flat_ids = input_ids.reshape(-1)
    m = int(flat_h.shape[0])
    if int(flat_ids.numel()) != m:
        return None
    if m == 0:
        raw_total0 = 2 * hidden_size
        tot0 = (
            int(padded_total_size)
            if padded_total_size is not None
            else (
                raw_total0
                if (raw_total0 % tp_size == 0 and (raw_total0 // tp_size) % 128 == 0)
                else round_up(raw_total0, tp_size * 128)
            )
        )
        sh0 = tot0 // tp_size
        return torch.empty((*orig_prefix, sh0), dtype=torch.bfloat16, device=hidden_states.device)
    if m < 0 or m > fused_roce_max_tokens():
        return None
    if not flat_h.is_contiguous():
        flat_h = flat_h.contiguous()
    if not flat_ids.is_contiguous():
        flat_ids = flat_ids.contiguous()

    flat_pos: Any = None
    pos_is_i64 = 0
    if positions is not None and mask_bos_pos0:
        if not isinstance(positions, torch.Tensor) or positions.dtype not in (torch.int32, torch.int64):
            return None
        flat_pos = positions.reshape(-1)
        if int(flat_pos.numel()) != m:
            return None
        if not flat_pos.is_contiguous():
            flat_pos = flat_pos.contiguous()
        pos_is_i64 = 1 if flat_pos.dtype == torch.int64 else 0

    embed_w = getattr(embed_tokens, "weight", embed_tokens)
    if (
        not isinstance(embed_w, torch.Tensor)
        or embed_w.dtype != torch.bfloat16
        or embed_w.ndim != 2
        or int(embed_w.shape[1]) != 5632
        or not embed_w.is_contiguous()
    ):
        return None
    embed_rows = int(embed_w.shape[0])
    org_start, org_end, num_org_pad, add_start, add_end = _extract_vocab_parallel_bounds(
        embed_tokens, embed_rows
    )

    enorm_w: Any = None
    eps_e = 1e-5
    if norm_e is not None:
        enorm_w = getattr(norm_e, "weight", norm_e)
        if (
            not isinstance(enorm_w, torch.Tensor)
            or enorm_w.dtype != torch.bfloat16
            or tuple(enorm_w.shape) != (5632,)
            or not enorm_w.is_contiguous()
        ):
            return None
        eps_e = float(getattr(norm_e, "variance_epsilon", getattr(norm_e, "eps", 1e-5)))

    hnorm_w: Any = None
    eps_h = 1e-5
    if norm_h is not None:
        hnorm_w = getattr(norm_h, "weight", norm_h)
        if (
            not isinstance(hnorm_w, torch.Tensor)
            or hnorm_w.dtype != torch.bfloat16
            or tuple(hnorm_w.shape) != (5632,)
            or not hnorm_w.is_contiguous()
        ):
            return None
        eps_h = float(getattr(norm_h, "variance_epsilon", getattr(norm_h, "eps", 1e-5)))

    raw_total = 2 * hidden_size
    total_size = (
        int(padded_total_size)
        if padded_total_size is not None
        else (
            raw_total
            if (raw_total % tp_size == 0 and (raw_total // tp_size) % 128 == 0)
            else round_up(raw_total, tp_size * 128)
        )
    )
    if total_size % tp_size != 0 or not (0 <= int(tp_rank) < int(tp_size)):
        return None
    shard_size = total_size // tp_size
    if (shard_size & 7) != 0:
        return None

    lib = load_fused_roce_wr_lib()
    if lib is None or frwr_loaded_abi() < 3:
        return None
    comm = comm_override if comm_override is not None else _resolve_tp_sparknet_comm()
    if comm is None:
        return None
    handle = comm.prepare_direct_op(m * 5632 * 2)
    if handle is None:
        return None

    import ctypes as _ctypes

    eagle_out_2d = _get_or_alloc_eagle_shard_out_2d(
        flat_h.device, torch.bfloat16, m, shard_size, int(tp_rank)
    )
    ids_is_i64 = 1 if flat_ids.dtype == torch.int64 else 0
    pos_ptr = _ctypes.c_void_p(flat_pos.data_ptr()) if flat_pos is not None else _ctypes.c_void_p(0)
    mask_flag = 1 if (mask_bos_pos0 and flat_pos is not None) else 0
    enable_pdl = _pdl_flag_for_device(flat_h.device)
    st = _ctypes.c_void_p(_stream_ptr(flat_h.device))

    rc_prod = int(
        lib.mtp_vocab_embed_doorbell_producer_launch(
            _ctypes.c_void_p(handle.counters.data_ptr()),
            _ctypes.c_uint64(int(handle.region_base)),
            _ctypes.c_int64(int(handle.send_off)),
            _ctypes.c_int64(int(handle.ctrl_off)),
            _ctypes.c_int64(int(handle.slot_bytes)),
            int(handle.stage_idx),
            int(handle.rung_idx),
            int(handle.single_lane_max_bytes),
            _ctypes.c_void_p(flat_ids.data_ptr()),
            ids_is_i64,
            pos_ptr,
            pos_is_i64,
            mask_flag,
            _ctypes.c_void_p(embed_w.data_ptr()),
            _ctypes.c_int64(embed_rows),
            _ctypes.c_int64(org_start),
            _ctypes.c_int64(org_end),
            _ctypes.c_int64(num_org_pad),
            _ctypes.c_int64(add_start),
            _ctypes.c_int64(add_end),
            m,
            5632,
            enable_pdl,
            st,
        )
    )
    if rc_prod != 0:
        comm.finish_direct_op()
        raise RuntimeError(f"mtp_vocab_embed_doorbell_producer_launch failed with code {rc_prod}")

    rc_cons = int(
        lib.mtp_roce_enorm_hnorm_eagle_shard_consumer_launch(
            _ctypes.c_void_p(handle.counters.data_ptr()),
            _ctypes.c_uint64(int(handle.region_base)),
            _ctypes.c_int64(int(handle.recv_off)),
            _ctypes.c_int64(int(handle.flag_off)),
            _ctypes.c_int64(int(handle.send_off)),
            _ctypes.c_int64(int(handle.ctrl_off)),
            _ctypes.c_int64(int(handle.slot_bytes)),
            int(handle.tail_idx),
            int(handle.rung_idx),
            int(handle.arrival_idx),
            int(handle.poller_idx),
            int(handle.rank),
            int(handle.world),
            int(handle.single_lane_max_bytes),
            1 if bool(handle.ring4) else 0,
            int(handle.lanes),
            int(handle.neighbor_lanes),
            int(handle.slots),
            int(handle.flag_stride),
            pos_ptr,
            pos_is_i64,
            mask_flag,
            _ctypes.c_void_p(flat_h.data_ptr()),
            _ctypes.c_void_p(enorm_w.data_ptr()) if enorm_w is not None else _ctypes.c_void_p(0),
            _ctypes.c_float(float(eps_e)),
            _ctypes.c_void_p(hnorm_w.data_ptr()) if hnorm_w is not None else _ctypes.c_void_p(0),
            _ctypes.c_float(float(eps_h)),
            _ctypes.c_void_p(eagle_out_2d.data_ptr()),
            m,
            int(tp_rank),
            int(shard_size),
            enable_pdl,
            st,
        )
    )
    comm.finish_direct_op()
    if rc_cons != 0:
        raise RuntimeError(
            f"mtp_roce_enorm_hnorm_eagle_shard_consumer_launch failed with code {rc_cons}"
        )
    return eagle_out_2d if is_2d else eagle_out_2d.reshape(*orig_prefix, shard_size)


def _shard_padded_eagle_inputs_2d_torch(
    flat_e: Any,
    flat_h: Any,
    tp_rank: int,
    shard_size: int,
    raw_total: int,
) -> Any:
    hidden_size = int(flat_e.shape[1])
    m = int(flat_e.shape[0])
    if m == 0:
        return torch.empty(
            (0, shard_size), dtype=flat_e.dtype, device=flat_e.device
        )

    dev = flat_e.device
    is_cuda = dev.type == "cuda"
    capturing = bool(is_cuda and torch.cuda.is_current_stream_capturing())
    stream_id = int(torch.cuda.current_stream(dev).cuda_stream) if is_cuda else 0
    key = (dev, stream_id, flat_e.dtype, int(shard_size), int(tp_rank))
    buf = _EAGLE_SHARD_BUFFERS.get(key)
    if buf is None and capturing and is_cuda:
        default_sid = int(torch.cuda.default_stream(dev).cuda_stream)
        buf = _EAGLE_SHARD_BUFFERS.get(
            (dev, default_sid, flat_e.dtype, int(shard_size), int(tp_rank))
        )

    if buf is None or int(buf.shape[0]) < m:
        if capturing:
            # Never store a CUDA-graph-private pool pointer into the global cache.
            buf = torch.zeros((m, shard_size), dtype=flat_e.dtype, device=dev)
        else:
            prev_cap = int(buf.shape[0]) if buf is not None else 0
            cap = max(m, 64, prev_cap * 2)
            buf = torch.zeros((cap, shard_size), dtype=flat_e.dtype, device=dev)
            _EAGLE_SHARD_BUFFERS[key] = buf

    out = buf[:m]
    start = int(tp_rank) * int(shard_size)
    end = start + int(shard_size)
    cursor = 0
    if start < hidden_size:
        e_end = min(end, hidden_size)
        w1 = e_end - start
        if w1 > 0:
            out[:, :w1].copy_(flat_e[:, start:e_end])
            cursor = w1
    if end > hidden_size and start < raw_total:
        h_start = max(0, start - hidden_size)
        h_end = min(raw_total - hidden_size, end - hidden_size)
        w2 = h_end - h_start
        if w2 > 0:
            out[:, cursor : cursor + w2].copy_(flat_h[:, h_start:h_end])
    # Any trailing uneven-TP padding columns `[cursor + w2 : shard_size]` remain exact `0`
    # permanently from `torch.zeros` initialization (`0` per-step allocs/memsets/cats).
    return out


if torch is not None and hasattr(torch, "library") and hasattr(torch.library, "custom_op"):

    @torch.library.custom_op(
        "spark_nemochonk::shard_padded_eagle_inputs", mutates_args=()
    )
    def _shard_padded_eagle_inputs_op(
        flat_e: torch.Tensor,
        flat_h: torch.Tensor,
        tp_rank: int,
        shard_size: int,
        raw_total: int,
    ) -> torch.Tensor:
        return _shard_padded_eagle_inputs_2d_torch(
            flat_e, flat_h, tp_rank, shard_size, raw_total
        )

    @_shard_padded_eagle_inputs_op.register_fake
    def _shard_padded_eagle_inputs_fake(
        flat_e: torch.Tensor,
        flat_h: torch.Tensor,
        tp_rank: int,
        shard_size: int,
        raw_total: int,
    ) -> torch.Tensor:
        del flat_h, tp_rank, raw_total
        return flat_e.new_empty((flat_e.shape[0], shard_size))

else:
    _shard_padded_eagle_inputs_op = None


def register_mtp_prologue_model(mtp_model: Any) -> int:
    import weakref as _weakref

    mid = id(mtp_model)
    try:
        _REGISTERED_MTP_MODELS[mid] = _weakref.ref(mtp_model)
    except TypeError:
        _REGISTERED_MTP_MODELS[mid] = lambda _m=mtp_model: _m
    return mid


def _apply_registered_mtp_prologue_impl(
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    model_id: int,
    shard_size: int,
    mask_bos_pos0: int,
) -> torch.Tensor:
    del shard_size
    ref = _REGISTERED_MTP_MODELS.get(int(model_id))
    mod = ref() if ref is not None else None
    if mod is None:
        raise RuntimeError(f"unregistered MTP model id {model_id}")
    eagle_lin = getattr(mod, "eagle_linear", None)
    tp_rank = int(getattr(eagle_lin, "tp_rank", 0))
    tp_size = int(getattr(eagle_lin, "tp_size", 1))
    padded_total = getattr(eagle_lin, "input_size", None)
    norm_e = getattr(mod, "norm_e", getattr(mod, "enorm", None))
    norm_h = getattr(mod, "norm_h", getattr(mod, "hnorm", None))

    fused = try_fused_mtp_prologue(
        input_ids,
        positions,
        hidden_states,
        embed_tokens=mod.embed_tokens,
        norm_e=norm_e,
        norm_h=norm_h,
        tp_rank=tp_rank,
        tp_size=tp_size,
        padded_total_size=padded_total,
        mask_bos_pos0=bool(mask_bos_pos0),
    )
    if fused is not None:
        return fused

    embeds = mod.embed_tokens(input_ids)
    if mask_bos_pos0 and positions is not None:
        bos_mask = (positions.reshape(-1) == 0).unsqueeze(-1)
        embeds = torch.where(bos_mask, torch.zeros_like(embeds), embeds)
    if norm_e is not None:
        embeds = norm_e(embeds)
    h_in = norm_h(hidden_states) if norm_h is not None else hidden_states
    return shard_padded_eagle_inputs(
        embeds, h_in, tp_rank, tp_size, padded_total_size=padded_total
    )


def _apply_registered_mtp_prologue_fake(
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    model_id: int,
    shard_size: int,
    mask_bos_pos0: int,
) -> torch.Tensor:
    del input_ids, positions, model_id, mask_bos_pos0
    return hidden_states.new_empty((*hidden_states.shape[:-1], int(shard_size)))


if torch is not None and hasattr(torch, "library") and hasattr(torch.library, "custom_op"):

    @torch.library.custom_op(
        "spark_nemochonk::nemochonk_mtp_fused_prologue", mutates_args=()
    )
    def _nemochonk_mtp_fused_prologue_op(
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        model_id: int,
        shard_size: int,
        mask_bos_pos0: int,
    ) -> torch.Tensor:
        return _apply_registered_mtp_prologue_impl(
            input_ids, positions, hidden_states, model_id, shard_size, mask_bos_pos0
        )

    @_nemochonk_mtp_fused_prologue_op.register_fake
    def _nemochonk_mtp_fused_prologue_fake(
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        model_id: int,
        shard_size: int,
        mask_bos_pos0: int,
    ) -> torch.Tensor:
        return _apply_registered_mtp_prologue_fake(
            input_ids, positions, hidden_states, model_id, shard_size, mask_bos_pos0
        )

else:
    _nemochonk_mtp_fused_prologue_op = None


def ensure_mtp_prologue_custom_op_registered() -> bool:
    global _MTP_PROLOGUE_VLLM_OP_REGISTERED
    if _MTP_PROLOGUE_VLLM_OP_REGISTERED:
        return True
    if torch is None:
        return False
    try:
        from vllm.utils.torch_utils import direct_register_custom_op
    except ImportError:
        return _nemochonk_mtp_fused_prologue_op is not None

    if not hasattr(getattr(torch.ops, "vllm", None), "nemochonk_mtp_fused_prologue"):
        direct_register_custom_op(
            op_name="nemochonk_mtp_fused_prologue",
            op_func=_apply_registered_mtp_prologue_impl,
            fake_impl=_apply_registered_mtp_prologue_fake,
        )
    _MTP_PROLOGUE_VLLM_OP_REGISTERED = True
    return True


def mtp_fused_prologue_op(
    mtp_model: Any,
    input_ids: Any,
    positions: Any,
    hidden_states: Any,
    *,
    mask_bos_pos0: bool = False,
) -> Any:
    """Opaque custom-op entrypoint for `MistralLarge5MTPModel` prologue (`[M_d, shard_size]` output)."""
    ensure_mtp_prologue_custom_op_registered()
    mid = getattr(mtp_model, "_nemochonk_mtp_prologue_id", None)
    if mid is None:
        mid = register_mtp_prologue_model(mtp_model)
        mtp_model._nemochonk_mtp_prologue_id = mid
    eagle_lin = mtp_model.eagle_linear
    tp_size = int(getattr(eagle_lin, "tp_size", 1))
    total_size = int(getattr(eagle_lin, "input_size", 2 * int(hidden_states.shape[-1])))
    shard_size = total_size // max(1, tp_size)
    pos_t = positions if positions is not None else input_ids
    mask_flag = 1 if (mask_bos_pos0 and positions is not None) else 0
    vllm_ns = getattr(torch.ops, "vllm", None) if torch is not None else None
    if vllm_ns is not None and hasattr(vllm_ns, "nemochonk_mtp_fused_prologue"):
        return vllm_ns.nemochonk_mtp_fused_prologue(
            input_ids, pos_t, hidden_states, int(mid), int(shard_size), mask_flag
        )
    if _nemochonk_mtp_fused_prologue_op is not None:
        return torch.ops.spark_nemochonk.nemochonk_mtp_fused_prologue(
            input_ids, pos_t, hidden_states, int(mid), int(shard_size), mask_flag
        )
    return _apply_registered_mtp_prologue_impl(
        input_ids, pos_t, hidden_states, int(mid), int(shard_size), mask_flag
    )


def _apply_eagle_linear_on_shard(eagle_linear: Any, proj_in: Any) -> Any:
    """Execute the `RowParallelLinear` body of `MistralLarge5MTPInputProjection` on an already-sharded `[M, shard_size]` input."""
    for base_cls in eagle_linear.__class__.__mro__[1:]:
        base_fwd = base_cls.__dict__.get("forward")
        if callable(base_fwd) and base_cls.__name__ == "RowParallelLinear":
            out_val = base_fwd(eagle_linear, proj_in)
            return out_val[0] if isinstance(out_val, tuple) else out_val
    qm = getattr(eagle_linear, "quant_method", None)
    if qm is not None and hasattr(qm, "apply"):
        bias = (
            getattr(eagle_linear, "bias", None)
            if not getattr(eagle_linear, "skip_bias_add", False)
            else None
        )
        out = qm.apply(eagle_linear, proj_in, bias=bias)
        if bool(getattr(eagle_linear, "reduce_results", False)) and int(getattr(eagle_linear, "tp_size", 1) or 1) > 1:
            from vllm.distributed import tensor_model_parallel_all_reduce

            out = tensor_model_parallel_all_reduce(out)
        return out
    out_val = eagle_linear(proj_in)
    return out_val[0] if isinstance(out_val, tuple) else out_val


def _make_mtp_model_forward_wrapper(orig_forward: Any) -> Any:
    """Wrap `MistralLarge5MTPModel.forward` for Track 10B-1 PDL MTP prologue + Track 10A-2 fused RoCE+Add+RMSNorm(5632)."""
    if getattr(orig_forward, "_spark_nemochonk_mtp_prologue_wrapped", False):
        return orig_forward

    import functools as _functools

    from .fused_roce_wideresidual import (
        configure_mtp_model_roce_norm_exits,
        mtp_roce_rmsnorm_op,
    )

    @_functools.wraps(orig_forward)
    def wrapped_mtp_model_forward(
        self: Any,
        input_ids: Any,
        positions: Any,
        hidden_states: Any,
        inputs_embeds: Any = None,
    ) -> Any:
        if torch is None:
            return orig_forward(self, input_ids, positions, hidden_states, inputs_embeds)
        if not bool(getattr(self, "_nemochonk_mtp_roce_exits_configured", False)):
            configure_mtp_model_roce_norm_exits(self)

        eagle_lin = self.eagle_linear
        if inputs_embeds is None and bool(getattr(eagle_lin, "input_is_parallel", False)):
            proj_in = mtp_fused_prologue_op(
                self,
                input_ids,
                positions,
                hidden_states,
                mask_bos_pos0=bool(getattr(self, "_nemochonk_mask_bos_pos0", False)),
            )
            x = _apply_eagle_linear_on_shard(eagle_lin, proj_in)
        else:
            if inputs_embeds is None:
                inputs_embeds = self.embed_input_ids(input_ids)
            if getattr(self, "norm_e", None) is not None:
                inputs_embeds = self.norm_e(inputs_embeds)
                if getattr(self, "norm_h", None) is not None:
                    hidden_states = self.norm_h(hidden_states)
            x = eagle_lin(inputs_embeds, hidden_states)

        num_layers = int(getattr(self.config, "num_hidden_layers", len(self.layers)))
        layer_offset = int(getattr(self, "layer_offset", 0))
        eagle_deferred = bool(getattr(eagle_lin, "_nemochonk_deferred_mtp_ar", False))
        eagle_tp = int(getattr(eagle_lin, "_nemochonk_deferred_mtp_tp_size", getattr(eagle_lin, "tp_size", 1)) or 1)

        if num_layers <= 0:
            if eagle_deferred:
                out_x, _ = mtp_roce_rmsnorm_op(
                    x, self.norm, residual=None, store_residual=False, tp_size=eagle_tp
                )
                return out_x
            return self.norm(x)

        first_layer = self.layers[str(layer_offset)]
        if eagle_deferred:
            normed_attn, residual = mtp_roce_rmsnorm_op(
                x,
                first_layer.input_layernorm,
                residual=None,
                store_residual=True,
                tp_size=eagle_tp,
            )
        else:
            residual = x
            normed_attn = first_layer.input_layernorm(x)

        for i in range(num_layers):
            layer = self.layers[str(layer_offset + i)]
            has_shortcut = bool(getattr(layer, "has_shortcut", False))
            shortcut_in = residual if has_shortcut else None

            attn_out = layer.self_attn(normed_attn)
            o_proj = getattr(layer.self_attn, "o_proj", None)
            if bool(getattr(o_proj, "_nemochonk_deferred_mtp_ar", False)):
                o_tp = int(getattr(o_proj, "_nemochonk_deferred_mtp_tp_size", getattr(o_proj, "tp_size", 1)) or 1)
                normed_ffn, residual = mtp_roce_rmsnorm_op(
                    attn_out,
                    layer.post_attention_layernorm,
                    residual=residual,
                    store_residual=True,
                    tp_size=o_tp,
                )
            else:
                normed_ffn, residual = layer.post_attention_layernorm(attn_out, residual)

            mlp = layer.mlp
            if hasattr(mlp, "routed_expert_up_proj"):
                if has_shortcut and getattr(mlp, "shortcut_norm", None) is not None:
                    routed_in = mlp.shortcut_norm(shortcut_in)
                else:
                    routed_in = normed_ffn
                routed_out, shared_out = mlp(normed_ffn, routed_in, routed_in)
                ffn_out = shared_out if routed_out is None else (routed_out + shared_out)
            else:
                ffn_out = mlp(normed_ffn)

            is_last = (i + 1) >= num_layers
            target_norm = (
                self.norm
                if is_last
                else self.layers[str(layer_offset + i + 1)].input_layernorm
            )
            if bool(getattr(mlp, "_nemochonk_deferred_mtp_ar", False)):
                mlp_tp = int(getattr(mlp, "_nemochonk_deferred_mtp_tp_size", 1) or 1)
                next_normed, next_res = mtp_roce_rmsnorm_op(
                    ffn_out,
                    target_norm,
                    residual=residual,
                    store_residual=not is_last,
                    tp_size=mlp_tp,
                )
            else:
                out_pair = target_norm(ffn_out, residual)
                if isinstance(out_pair, tuple):
                    next_normed, next_res = out_pair
                else:
                    next_res = ffn_out + residual
                    next_normed = target_norm(next_res)
            if is_last:
                return next_normed
            normed_attn, residual = next_normed, next_res

        return normed_attn

    wrapped_mtp_model_forward._spark_nemochonk_mtp_prologue_wrapped = True  # type: ignore[attr-defined]
    wrapped_mtp_model_forward._spark_nemochonk_orig = orig_forward  # type: ignore[attr-defined]
    return wrapped_mtp_model_forward


def _patch_mtp_model_cls(mtp_cls: Any) -> bool:
    if mtp_cls is None or not isinstance(mtp_cls, type):
        return False
    hooked = False
    orig_fwd = getattr(mtp_cls, "forward", None)
    if callable(orig_fwd) and not getattr(orig_fwd, "_spark_nemochonk_mtp_prologue_wrapped", False):
        mtp_cls.forward = _make_mtp_model_forward_wrapper(orig_fwd)
        hooked = True
    orig_init = getattr(mtp_cls, "__init__", None)
    if callable(orig_init) and not getattr(orig_init, "_spark_nemochonk_mtp_prologue_init_wrapped", False):
        from .fused_roce_wideresidual import configure_mtp_model_roce_norm_exits

        def wrapped_mtp_init(self: Any, *args: Any, **kwargs: Any) -> None:
            orig_init(self, *args, **kwargs)
            configure_mtp_model_roce_norm_exits(self)

        wrapped_mtp_init._spark_nemochonk_mtp_prologue_init_wrapped = True  # type: ignore[attr-defined]
        mtp_cls.__init__ = wrapped_mtp_init
        hooked = True
    return hooked or bool(getattr(getattr(mtp_cls, "forward", None), "_spark_nemochonk_mtp_prologue_wrapped", False))


def install_mtp_fused_prologue_hook(root: Any = None) -> bool:
    """Idempotently install Track 10B-1 PDL MTP prologue & Track 10A-2 MTP RoCE+Add+RMSNorm hooks onto `MistralLarge5MTPModel`."""
    from .fused_roce_wideresidual import (
        _extract_mtp_model_candidate,
        configure_mtp_model_roce_norm_exits,
        ensure_mtp_roce_norm_custom_ops_registered,
    )

    ensure_mtp_prologue_custom_op_registered()
    ensure_mtp_roce_norm_custom_ops_registered()
    hooked_any = False

    try:
        from vllm.models.mistral.mistral_large5.nvidia import mtp as mtp_mod

        if _patch_mtp_model_cls(getattr(mtp_mod, "MistralLarge5MTPModel", None)):
            hooked_any = True
    except ImportError:
        pass

    cand = _extract_mtp_model_candidate(root)
    if cand is not None:
        if _patch_mtp_model_cls(cand.__class__):
            hooked_any = True
        configure_mtp_model_roce_norm_exits(cand)
        if hasattr(cand, "compiled_callable"):
            cand.compiled_callable = cand.forward
        hooked_any = True

    return hooked_any


def shard_padded_eagle_inputs(
    inputs_embeds: Any,
    hidden_states: Any,
    tp_rank: int,
    tp_size: int,
    padded_total_size: int | None = None,
) -> Any:
    """Slice ``[inputs_embeds, hidden_states]`` for ``tp_rank`` into a contiguous cached static shard."""
    hidden_size = int(inputs_embeds.shape[-1])
    raw_total = 2 * hidden_size
    total_size = (
        int(padded_total_size)
        if padded_total_size is not None
        else (
            raw_total
            if (raw_total % tp_size == 0 and (raw_total // tp_size) % 128 == 0)
            else round_up(raw_total, tp_size * 128)
        )
    )
    if total_size % tp_size != 0:
        raise ValueError(f"total_size={total_size} not divisible by tp_size={tp_size}")
    if not (0 <= int(tp_rank) < int(tp_size)):
        raise ValueError(f"tp_rank={tp_rank} out of range for tp_size={tp_size}")
    shard_size = total_size // tp_size

    is_torch = (
        torch is not None
        and isinstance(inputs_embeds, torch.Tensor)
        and isinstance(hidden_states, torch.Tensor)
    )
    if is_torch:
        if inputs_embeds.shape != hidden_states.shape:
            raise ValueError(
                f"inputs_embeds shape {tuple(inputs_embeds.shape)} != "
                f"hidden_states shape {tuple(hidden_states.shape)}"
            )
        if hidden_states.dtype != inputs_embeds.dtype:
            hidden_states = hidden_states.to(dtype=inputs_embeds.dtype)
        orig_prefix = inputs_embeds.shape[:-1]
        is_2d = inputs_embeds.ndim == 2
        flat_e = inputs_embeds if is_2d else inputs_embeds.reshape(-1, hidden_size)
        flat_h = hidden_states if is_2d else hidden_states.reshape(-1, hidden_size)
        if _shard_padded_eagle_inputs_op is not None:
            out_2d = _shard_padded_eagle_inputs_op(
                flat_e, flat_h, int(tp_rank), int(shard_size), int(raw_total)
            )
        else:
            out_2d = _shard_padded_eagle_inputs_2d_torch(
                flat_e, flat_h, int(tp_rank), int(shard_size), int(raw_total)
            )
        return out_2d if is_2d else out_2d.reshape(*orig_prefix, shard_size)

    start = tp_rank * shard_size
    end = start + shard_size
    parts: list[Any] = []
    if start < hidden_size:
        e_end = min(end, hidden_size)
        parts.append(inputs_embeds[..., start:e_end])
    if end > hidden_size and start < raw_total:
        h_start = max(0, start - hidden_size)
        h_end = min(raw_total - hidden_size, end - hidden_size)
        if h_end > h_start:
            parts.append(hidden_states[..., h_start:h_end])
    if end > raw_total:
        pad_width = end - max(start, raw_total)
        pad_shape = (*inputs_embeds.shape[:-1], pad_width)
        import numpy as np

        parts.append(np.zeros(pad_shape, dtype=inputs_embeds.dtype))
    if len(parts) == 1:
        import numpy as np

        return np.ascontiguousarray(parts[0])
    import numpy as np

    return np.concatenate(parts, axis=-1)


def pad_and_permute_nemochonk_vision_weight(
    name: str,
    tensor: Any,
    vision_config: Any,
    tp_size: int | None = None,
    *,
    balanced: bool | None = None,
    hybrid_layer_pattern: str = "",
) -> Any:
    """Pad & water-fill permute a Pixtral 30-layer ViT tensor for uneven TP weight-sharding."""
    if vision_config is None:
        return tensor
    resolved_tp = int(
        tp_size
        if tp_size is not None
        else (getattr(vision_config, "nemochonk_tp_size", 1) or 1)
    )
    if resolved_tp <= 1:
        return tensor

    orig_h, pad_h, h_dim, orig_i, pad_i, n_layers = compute_vit_tp_geometry(
        vision_config, resolved_tp
    )
    if pad_h == orig_h and pad_i == orig_i:
        return tensor

    m = _VIT_LAYER_RE.match(name)
    if m is None:
        return tensor
    layer_idx = int(m.group(1))
    block_kind = m.group(2)
    proj_name = m.group(3)

    use_balance = (
        is_balanced_placement_enabled() if balanced is None else bool(balanced)
    )
    plan = (
        compute_nemochonk_shard_plan(
            resolved_tp,
            hybrid_layer_pattern,
            orig_vit_heads=orig_h,
            padded_vit_heads=pad_h,
            orig_vit_inter=orig_i,
            padded_vit_inter=pad_i,
            num_vit_layers=max(n_layers, layer_idx + 1),
        )
        if use_balance
        else None
    )

    if block_kind == "attention" and pad_h != orig_h:
        perm = plan["vit_attn"].get(layer_idx) if plan is not None else None
        if proj_name == "qkv_proj":
            return _pad_and_permute_sections(
                tensor,
                dim=0,
                sections=[
                    VirtualSectionSpec(
                        orig_size=orig_h * h_dim,
                        padded_size=pad_h * h_dim,
                        tp_size=resolved_tp,
                        perm=perm,
                    )
                    for _ in range(3)
                ],
            )
        if proj_name in ("wq", "wk", "wv", "q_proj", "k_proj", "v_proj"):
            return _pad_and_permute_dim(
                tensor,
                dim=0,
                orig_size=orig_h * h_dim,
                padded_size=pad_h * h_dim,
                tp_size=resolved_tp,
                perm=perm,
            )
        if proj_name in ("wo", "o_proj"):
            return _pad_and_permute_dim(
                tensor,
                dim=1,
                orig_size=orig_h * h_dim,
                padded_size=pad_h * h_dim,
                tp_size=resolved_tp,
                perm=perm,
            )
        return tensor

    if block_kind == "feed_forward" and pad_i != orig_i:
        perm = plan["vit_mlp"].get(layer_idx) if plan is not None else None
        if proj_name == "gate_up_proj":
            return _pad_and_permute_sections(
                tensor,
                dim=0,
                sections=[
                    VirtualSectionSpec(
                        orig_size=orig_i,
                        padded_size=pad_i,
                        tp_size=resolved_tp,
                        perm=perm,
                    )
                    for _ in range(2)
                ],
            )
        if proj_name in ("w1", "w3", "gate_proj", "up_proj"):
            return _pad_and_permute_dim(
                tensor,
                dim=0,
                orig_size=orig_i,
                padded_size=pad_i,
                tp_size=resolved_tp,
                perm=perm,
            )
        if proj_name in ("w2", "down_proj"):
            return _pad_and_permute_dim(
                tensor,
                dim=1,
                orig_size=orig_i,
                padded_size=pad_i,
                tp_size=resolved_tp,
                perm=perm,
            )
    return tensor


def pad_and_permute_nemochonk_vision_weights(
    weights: Iterable[tuple[str, Any]],
    vision_config: Any,
    tp_size: int | None = None,
    *,
    balanced: bool | None = None,
    hybrid_layer_pattern: str = "",
) -> Iterator[tuple[str, Any]]:
    """Streaming generator applying lossless uneven-TP padding across Pixtral ViT weights."""
    for name, tensor in weights:
        if vision_config is not None and name.startswith(("vision_encoder.", "vision_tower.")):
            tensor = pad_and_permute_nemochonk_vision_weight(
                name,
                tensor,
                vision_config,
                tp_size=tp_size,
                balanced=balanced,
                hybrid_layer_pattern=hybrid_layer_pattern,
            )
        yield name, tensor


from .pretrim_moe import (
    install_pretrim_moe_hook,
    is_pretrim_moe_enabled,
    resolve_layer_moe_intermediate_size,
    resolve_layer_moe_shard_info,
)
from .trim_moe import (
    TrimMoEReport,
    install_trim_padded_moe_hook,
    is_trim_padded_moe_enabled,
    resolve_moe_rank_extent,
    trim_padded_moe_layer,
    trim_padded_moe_model,
)

__all__ = [
    "NemoChonkTPGeometry",
    "TrimMoEReport",
    "UE8M0_UNIT_SCALE",
    "apply_tp_padding_to_model_config",
    "apply_tp_padding_to_text_config",
    "apply_tp_padding_to_vision_config",
    "apply_tp_padding_to_vllm_config",
    "clear_eagle_shard_buffers",
    "compute_tp_geometry",
    "compute_vit_tp_geometry",
    "ensure_mtp_prologue_custom_op_registered",
    "install_mtp_fused_prologue_hook",
    "install_pretrim_moe_hook",
    "install_tp_padding_model_config_hook",
    "install_trim_padded_moe_hook",
    "install_vocab_parallel_tp_padding_hook",
    "is_mtp_fused_prologue_enabled",
    "is_pretrim_moe_enabled",
    "is_trim_padded_moe_enabled",
    "is_vit_tp_weights_enabled",
    "mtp_fused_prologue_op",
    "pad_and_permute_nemochonk_vision_weight",
    "pad_and_permute_nemochonk_vision_weights",
    "pad_and_permute_nemochonk_weight",
    "register_mtp_prologue_model",
    "resolve_layer_moe_intermediate_size",
    "resolve_layer_moe_shard_info",
    "resolve_moe_rank_extent",
    "shard_padded_eagle_inputs",
    "trim_padded_moe_layer",
    "trim_padded_moe_model",
    "try_fused_mtp_prologue",
]
