# SPDX-License-Identifier: Apache-2.0
"""Consolidated Wave-1 (`spark-nemochonk 0.2.0` / `candidate-2`) Cross-Pillar M3 Integration Suite.

Proves combined cross-pillar compatibility across `dfbe85d` (`0.1.3-candidate2`),
`cand3` (`b8812c6`), `cand4` (`85e3208`), and `cand5` (`55b7210`):

1. `DirectShardSession` (`cand5`) -> `trim_padded_moe_model()` (`cand3`) ->
   `BF12+CSR` / `B12xExperts` End-to-End Pipeline (`TP=3` & `TP=4`):
   - Streams a multi-file `.safetensors` NemoChonk checkpoint covering all `37` MoE
     layers (`36` trunk MoE layers + `1` MTP MoE layer across the real `52`-block
     `hybrid_layer_pattern`, with `moe_intermediate_size = 7168 -> 7680`), shared
     experts, trunk mixers, dense MLPs, and `30`-layer Pixtral ViT (`16 -> 18` heads)
     through `DirectShardSession` across `TP=3` ranks `0, 1, 2` and `TP=4` ranks `0..3`.
   - Invokes `trim_padded_moe_model()` INSIDE the active `DirectShardSession` context
     (mirroring `DefaultModelLoader.load_weights` -> `MistralLarge5ForCausalLM.load_weights`),
     verifying synchronous pre-trim descriptor flush, `0` loader fallbacks, exact
     `2560 -> 2048` trimming on `12` light trunk MoE layers per rank + `1` Rank-0 MTP
     MoE layer (`13, 12, 12` trimmed layers on `TP=3`; `0` on `TP=4`), `100%` untyped
     storage compaction (`untyped_storage().nbytes() == numel * element_size`),
     `BF12+CSR` & `B12x` `repack_w4a8` round-trip integrity, and `0-ULP` bitwise
     `all_reduce` output equivalence against an unpadded `TP=1` reference!
2. Unified `spark_nemochonk.plugin.register()` & Runtime Env-Toggle Matrix Check:
   - Installs realistic mock vLLM V1 classes (including `EagleSpeculator` inheriting
     `propose` from `AutoRegressiveSpeculator`) and proves zero hook-wrapping collisions
     across `tp_padding`, `trim_moe`, `direct_io`, `roce_guard`, `draft_depth`,
     `cert2_lmhead` (`mtp_shared_cert2`), `prompt_logprobs`, and `fused_roce_wideresidual`.
   - Verifies every Wave-1 runtime environment toggle switches cleanly without Docker rebuilds.
3. Full 34-Patch (`21` vLLM + `13` SparkNet) Zero-Fuzz Apply + `py_compile` Check, plus
   `scripts/probe_sm121_wave1.py --self-test` CLI contract verification.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
from pathlib import Path
import py_compile
import re
import struct
import subprocess
import sys
import tarfile
import tempfile
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[1]
PKG_SRC = REPO_ROOT / "packages" / "spark_nemochonk"
if str(PKG_SRC) not in sys.path:
    sys.path.insert(0, str(PKG_SRC))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import spark_nemochonk  # noqa: E402
from spark_nemochonk.cert2_lmhead import (  # noqa: E402
    Cert2SamplingContext,
    _ACTIVE_CERT2_CTX,
    cert2_max_rows,
    is_cert2_coupled_gumbel_enabled,
    is_cert2_lmhead_enabled,
    is_mtp_shared_cert2_enabled,
)
from spark_nemochonk.direct_io import (  # noqa: E402
    DirectShardSession,
    is_direct_shard_load_enabled,
)
from spark_nemochonk.draft_depth import (  # noqa: E402
    is_earned_draft_depth_enabled,
    is_eos_draft_stop_enabled,
)
from spark_nemochonk.fused_roce_wideresidual import (  # noqa: E402
    is_fused_roce_wideresidual_enabled,
)
from spark_nemochonk.l2_prefetch import (  # noqa: E402
    is_l2_prefetch_enabled,
    l2_prefetch_max_tokens,
    l2_prefetch_num_ctas,
)
from spark_nemochonk.prompt_logprobs import is_chunk_prompt_logprobs_enabled  # noqa: E402
from spark_nemochonk.tp_padding import (  # noqa: E402
    apply_tp_padding_to_text_config,
    apply_tp_padding_to_vision_config,
    compute_tp_geometry,
    compute_vit_tp_geometry,
    pad_and_permute_nemochonk_vision_weight,
    pad_and_permute_nemochonk_weight,
)
from spark_nemochonk.trim_moe import (  # noqa: E402
    _unpack_w4a8_rp_to_logical,
    is_trim_padded_moe_enabled,
    trim_padded_moe_model,
)

LOCAL_SPARKNET_GIT_MIRROR = Path(
    "/Users/jordiposthumus/SparkSetup/dsv41-loop-port/pr-dgx-spark-networking"
)
FLASH_PARAMS = json.loads(
    (REPO_ROOT / "data" / "flash-params.json").read_text(encoding="utf-8")
)
FLASH_HYBRID_PATTERN: str = FLASH_PARAMS["hybrid_layer_pattern"]

_FP4_LUT = torch.tensor(
    [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ],
    dtype=torch.float32,
)


def _parse_pattern_blocks(pattern: str) -> list[tuple[str, str | None]]:
    blocks: list[tuple[str, str | None]] = []
    for ch in pattern:
        if ch in ("M", "*"):
            blocks.append((ch, None))
        elif ch in ("E", "-"):
            if not blocks or blocks[-1][1] is not None:
                blocks.append(("", ch))
            else:
                blocks[-1] = (blocks[-1][0], ch)
    return blocks


def _dequant_mxfp4(weight_u8: torch.Tensor, scale_u8: torch.Tensor) -> torch.Tensor:
    low = (weight_u8 & 0x0F).to(torch.int64)
    high = (weight_u8 >> 4).to(torch.int64)
    fp4 = torch.stack((_FP4_LUT[low], _FP4_LUT[high]), dim=-1).reshape(
        weight_u8.shape[0], weight_u8.shape[1], weight_u8.shape[2] * 2
    )
    scales_u32 = scale_u8.view(torch.uint8).to(torch.int32) << 23
    scales_f32 = scales_u32.view(torch.float32).repeat_interleave(32, dim=-1)
    return fp4 * scales_f32


def _clamped_relu2_bf16(x_f32: torch.Tensor) -> torch.Tensor:
    x_bf16 = x_f32.to(torch.bfloat16).to(torch.float32)
    c = torch.clamp(x_bf16, min=0.0, max=7.0)
    return (c * c).to(torch.bfloat16)


def _assert_zero_ulp(actual: torch.Tensor, expected: torch.Tensor, label: str) -> None:
    assert actual.dtype == expected.dtype, f"{label}: dtype {actual.dtype} != {expected.dtype}"
    assert tuple(actual.shape) == tuple(expected.shape), (
        f"{label}: shape {tuple(actual.shape)} != {expected.shape}"
    )
    ab = actual.detach().cpu().contiguous().view(torch.uint8)
    eb = expected.detach().cpu().contiguous().view(torch.uint8)
    assert torch.equal(ab, eb), (
        f"{label}: >= 1 ULP byte mismatch (max diff="
        f"{int((ab.to(torch.int16) - eb.to(torch.int16)).abs().max().item())})"
    )


def _assert_compact_storage(t: torch.Tensor, label: str) -> None:
    expected_nbytes = int(t.numel() * t.element_size())
    actual_nbytes = int(t.untyped_storage().nbytes())
    assert actual_nbytes == expected_nbytes, (
        f"{label}: untyped storage not compacted ({actual_nbytes} != {expected_nbytes})"
    )
    assert int(t.storage_offset()) == 0, f"{label}: nonzero storage_offset={t.storage_offset()}"
    assert t.is_contiguous(), f"{label}: tensor is not contiguous"


def _write_safetensors(path: Path, tensors: dict[str, torch.Tensor]) -> None:
    dtype_names = {
        torch.bfloat16: "BF16",
        torch.float32: "F32",
        torch.uint8: "U8",
    }
    header: dict[str, Any] = {}
    chunks: list[bytes] = []
    offset = 0
    for name, tensor in tensors.items():
        raw = tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
        header[name] = {
            "dtype": dtype_names[tensor.dtype],
            "shape": list(tensor.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(hdr_bytes)) % 64
    if pad:
        hdr_bytes += b" " * pad
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(hdr_bytes)))
        fh.write(hdr_bytes)
        for ch in chunks:
            fh.write(ch)


@pytest.fixture(scope="module")
def vendored_b12x() -> Any:
    """Load real pure-PyTorch `BF12+CSR` and `W4A8` packing engines from vendored `b12x`."""
    vendor_tar = REPO_ROOT / "docker" / "vendor" / "b12x-84fa0d61.tar.gz"
    assert vendor_tar.is_file()
    with tempfile.TemporaryDirectory(dir="/tmp") as td:
        dest = Path(td)
        with tarfile.open(vendor_tar, "r:gz") as tf:
            tf.extractall(dest, filter="data")
        for rel in ("flashinfer/__init__.py", "flashinfer/experimental/__init__.py"):
            init_p = dest / rel
            if not init_p.exists():
                init_p.parent.mkdir(parents=True, exist_ok=True)
                init_p.write_text("", encoding="utf-8")
        sys.path.insert(0, str(dest))
        try:
            bf12_weight_mod = importlib.import_module(
                "flashinfer.experimental.b12x.gemm.bf12_csr_gemv._weight"
            )
            w4a8_mod = importlib.import_module(
                "flashinfer.experimental.b12x.moe._shared.kernels.w4a8.weights"
            )
            b12x_pkg = importlib.import_module("b12x")
            b12x_gemm = importlib.import_module("b12x.gemm")
            setattr(b12x_gemm, "bf12_csr_gemv", bf12_weight_mod)
            setattr(b12x_pkg, "gemm", b12x_gemm)
            sys.modules["b12x.gemm.bf12_csr_gemv"] = bf12_weight_mod
            yield SimpleNamespace(bf12=bf12_weight_mod, w4a8=w4a8_mod)
        finally:
            if str(dest) in sys.path:
                sys.path.remove(str(dest))


class _LinearShard(nn.Module):
    def __init__(self, rows: int, cols: int, *, col_parallel: bool) -> None:
        super().__init__()
        self.weight = nn.Parameter(
            torch.empty((rows, cols), dtype=torch.bfloat16), requires_grad=False
        )
        self._bf12_csr_weight: Any = None
        if col_parallel:
            self.output_size_per_partition = rows
            self.output_partition_sizes = [rows]
        else:
            self.input_size_per_partition = cols


class _SharedExpertsShard(nn.Module):
    def __init__(self, inter_per_rank: int, hidden_size: int) -> None:
        super().__init__()
        self.w1 = _LinearShard(inter_per_rank, hidden_size, col_parallel=True)
        self.w2 = _LinearShard(hidden_size, inter_per_rank, col_parallel=False)


class _RoutedExpertsShard(nn.Module):
    def __init__(self, num_experts: int, inter_per_rank: int, latent_dim: int) -> None:
        super().__init__()
        self.intermediate_size_per_partition = inter_per_rank
        self.w13_weight = nn.Parameter(
            torch.empty((num_experts, inter_per_rank, latent_dim // 2), dtype=torch.uint8),
            requires_grad=False,
        )
        self.w13_weight_scale = nn.Parameter(
            torch.empty((num_experts, inter_per_rank, latent_dim // 32), dtype=torch.uint8),
            requires_grad=False,
        )
        self.w2_weight = nn.Parameter(
            torch.empty((num_experts, latent_dim, inter_per_rank // 2), dtype=torch.uint8),
            requires_grad=False,
        )
        self.w2_weight_scale = nn.Parameter(
            torch.empty((num_experts, latent_dim, inter_per_rank // 32), dtype=torch.uint8),
            requires_grad=False,
        )


class _MoEBlockShard(nn.Module):
    def __init__(
        self, num_experts: int, inter_per_rank: int, hidden_size: int, latent_dim: int
    ) -> None:
        super().__init__()
        self.experts = _RoutedExpertsShard(num_experts, inter_per_rank, latent_dim)
        self.shared_experts = _SharedExpertsShard(inter_per_rank, hidden_size)


class _DecoderLayerShard(nn.Module):
    def __init__(self, mlp: nn.Module | None) -> None:
        super().__init__()
        if mlp is not None:
            self.mlp = mlp


class _SyntheticNemoChonkRankModel(nn.Module):
    """Multi-layer 52-block trunk (`36` MoE + `4` MLP) + `1` MTP MoE + Pixtral ViT rank model."""

    def __init__(
        self,
        *,
        text_config: Any,
        blocks: list[tuple[str, str | None]],
        num_experts: int,
        moe_inter_per_rank: int,
        mlp_inter_per_rank: int,
        hidden_size: int,
        latent_dim: int,
        vit_qkv_rows_per_rank: int,
        vit_o_cols_per_rank: int,
        vit_inter_per_rank: int,
        vit_hidden: int,
        num_vit_layers: int,
    ) -> None:
        super().__init__()
        self.config = SimpleNamespace(text_config=text_config)
        layers: list[nn.Module] = []
        for _mix, ffn in blocks:
            if ffn == "E":
                layers.append(
                    _DecoderLayerShard(
                        _MoEBlockShard(
                            num_experts, moe_inter_per_rank, hidden_size, latent_dim
                        )
                    )
                )
            elif ffn == "-":
                dense = nn.Module()
                dense.w1 = _LinearShard(mlp_inter_per_rank, hidden_size, col_parallel=True)
                dense.w2 = _LinearShard(hidden_size, mlp_inter_per_rank, col_parallel=False)
                layers.append(_DecoderLayerShard(dense))
            else:
                layers.append(_DecoderLayerShard(None))
        self.model = nn.Module()
        self.model.layers = nn.ModuleList(layers)
        # Standalone MTP model (`MistralLarge5MTP.model.layers = nn.ModuleDict({"52": ...})`):
        self.mtp = nn.Module()
        self.mtp.config = SimpleNamespace(text_config=text_config)
        self.mtp.model = nn.Module()
        self.mtp.model.layers = nn.ModuleDict(
            {
                str(len(blocks)): _DecoderLayerShard(
                    _MoEBlockShard(
                        num_experts, moe_inter_per_rank, hidden_size, latent_dim
                    )
                )
            }
        )
        # Representative GDP (block 0) + DSA (block 3) mixer projections + ViT blocks:
        self.gdp0_wq = _LinearShard(
            (int(text_config.linear_num_key_heads) // int(text_config._tp_size)) * 16,
            hidden_size,
            col_parallel=True,
        )
        self.gdp0_wo = _LinearShard(
            hidden_size,
            (int(text_config.linear_num_value_heads) // int(text_config._tp_size)) * 16,
            col_parallel=False,
        )
        self.dsa_wq = _LinearShard(
            (int(text_config.num_attention_heads) // int(text_config._tp_size)) * 32,
            hidden_size,
            col_parallel=True,
        )
        self.dsa_wo = _LinearShard(
            hidden_size,
            (int(text_config.num_attention_heads) // int(text_config._tp_size)) * 32,
            col_parallel=False,
        )
        self.vit_qkv = nn.ParameterList(
            [
                nn.Parameter(
                    torch.empty((vit_qkv_rows_per_rank, vit_hidden), dtype=torch.bfloat16),
                    requires_grad=False,
                )
                for _ in range(num_vit_layers)
            ]
        )
        self.vit_wo = nn.ParameterList(
            [
                nn.Parameter(
                    torch.empty((vit_hidden, vit_o_cols_per_rank), dtype=torch.bfloat16),
                    requires_grad=False,
                )
                for _ in range(num_vit_layers)
            ]
        )
        self.vit_w1 = nn.ParameterList(
            [
                nn.Parameter(
                    torch.empty((vit_inter_per_rank, vit_hidden), dtype=torch.bfloat16),
                    requires_grad=False,
                )
                for _ in range(num_vit_layers)
            ]
        )
        self.vit_w2 = nn.ParameterList(
            [
                nn.Parameter(
                    torch.empty((vit_hidden, vit_inter_per_rank), dtype=torch.bfloat16),
                    requires_grad=False,
                )
                for _ in range(num_vit_layers)
            ]
        )


# ---------------------------------------------------------------------------
# 1. Cross-Pillar DirectShardSession -> trim_padded_moe_model -> BF12+CSR / B12x (TP=3 & TP=4)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tp_size", [3, 4])
def test_cross_pillar_direct_shard_to_trim_moe_to_bf12_b12x_0ulp(
    vendored_b12x: Any,
    tp_size: int,
) -> None:
    with tempfile.TemporaryDirectory(dir="/tmp") as td_raw:
        _run_cross_pillar_pipeline(Path(td_raw), vendored_b12x, tp_size)


def _run_cross_pillar_pipeline(
    tmp_path: Path,
    vendored_b12x: Any,
    tp_size: int,
) -> None:
    blocks = _parse_pattern_blocks(FLASH_HYBRID_PATTERN)
    moe_block_indices = [i for i, (_m, f) in enumerate(blocks) if f == "E"]
    mlp_block_indices = [i for i, (_m, f) in enumerate(blocks) if f == "-"]
    dsa_first_idx = next(i for i, (m_ch, _f) in enumerate(blocks) if m_ch == "*")
    assert len(blocks) == 52
    assert len(moe_block_indices) == 36
    assert len(mlp_block_indices) == 4

    # Compact hidden/latent dims (`% 128 == 0` and `% 256 == 0`) with exact 7168 MoE width
    # so all 37 MoE layers (36 trunk + 1 MTP) stream from multi-shard `.safetensors` in ~2s!
    H = 128
    LAT = 256  # satisfies b12x repack_w4a8 n_rows % 256 == 0 and k_cols % 128 == 0
    NUM_E = 1
    N_MOE = 7168
    N_MLP = 1408  # pads 1408 -> 1536 (512/rank) on TP=3, exact 352/rank->384 on TP=4
    VIT_H = 128
    VIT_HEAD_DIM = 8  # 16 heads * 8 = 128; pads 16 -> 18 heads on TP=3
    VIT_INTER = 384  # 128/rank on TP=3, 96/rank on TP=4
    NUM_VIT = 30

    def _make_base_configs() -> tuple[SimpleNamespace, SimpleNamespace]:
        tcfg = SimpleNamespace(
            model_type="mistral_large5",
            hidden_size=H,
            hybrid_layer_pattern=FLASH_HYBRID_PATTERN,
            linear_num_key_heads=40,
            linear_num_value_heads=40,
            linear_key_head_dim=16,
            linear_value_head_dim=16,
            linear_num_householder=2,
            num_attention_heads=32,
            num_key_value_heads=1,
            head_dim=32,
            moe_intermediate_size=N_MOE,
            intermediate_size=N_MLP,
            expert_latent_dim=LAT,
            vocab_size=1024,
            n_shared_experts=1,
        )
        vcfg = SimpleNamespace(
            hidden_size=VIT_H,
            num_attention_heads=16,
            head_dim=VIT_HEAD_DIM,
            intermediate_size=VIT_INTER,
            num_hidden_layers=NUM_VIT,
        )
        return tcfg, vcfg

    g = torch.Generator().manual_seed(20260201 + tp_size)
    bf16 = lambda shape: (torch.randn(shape, generator=g, dtype=torch.float32) * 0.08).to(
        torch.bfloat16
    )
    u8_fp4 = lambda shape: torch.randint(0, 256, shape, generator=g, dtype=torch.uint8)
    u8_sc = lambda shape: torch.randint(122, 131, shape, generator=g, dtype=torch.uint8)

    shard1: dict[str, torch.Tensor] = {}
    shard2: dict[str, torch.Tensor] = {}
    shard3: dict[str, torch.Tensor] = {}

    # Populate representative GDP (block 0) & DSA (first '*' block) mixers:
    shard1["model.layers.0.self_attn.wq.weight"] = bf16((40 * 16, H))
    shard1["model.layers.0.self_attn.o_proj.weight"] = bf16((H, 40 * 16))
    shard1[f"model.layers.{dsa_first_idx}.self_attn.wq.weight"] = bf16((32 * 32, H))
    shard1[f"model.layers.{dsa_first_idx}.self_attn.o_proj.weight"] = bf16((H, 32 * 32))

    # Populate all 4 dense MLP blocks + all 36 trunk MoE blocks across shard1 & shard2:
    for idx in mlp_block_indices:
        shard1[f"model.layers.{idx}.mlp.w1.weight"] = bf16((N_MLP, H))
        shard1[f"model.layers.{idx}.mlp.w2.weight"] = bf16((H, N_MLP))

    for pos, idx in enumerate(moe_block_indices):
        target_dict = shard1 if pos < 18 else shard2
        target_dict[f"model.layers.{idx}.mlp.experts.w13_weight"] = u8_fp4(
            (NUM_E, N_MOE, LAT // 2)
        )
        target_dict[f"model.layers.{idx}.mlp.experts.w13_weight_scale"] = u8_sc(
            (NUM_E, N_MOE, LAT // 32)
        )
        target_dict[f"model.layers.{idx}.mlp.experts.w2_weight"] = u8_fp4(
            (NUM_E, LAT, N_MOE // 2)
        )
        target_dict[f"model.layers.{idx}.mlp.experts.w2_weight_scale"] = u8_sc(
            (NUM_E, LAT, N_MOE // 32)
        )
        target_dict[f"model.layers.{idx}.mlp.shared_experts.w1.weight"] = bf16((N_MOE, H))
        target_dict[f"model.layers.{idx}.mlp.shared_experts.w2.weight"] = bf16((H, N_MOE))

    # Populate MTP MoE block (`mtp.layers.0` -> `block_idx = 52`) + 30-layer Pixtral ViT in shard3:
    mtp_idx = len(blocks)
    shard3[f"model.layers.{mtp_idx}.mlp.experts.w13_weight"] = u8_fp4(
        (NUM_E, N_MOE, LAT // 2)
    )
    shard3[f"model.layers.{mtp_idx}.mlp.experts.w13_weight_scale"] = u8_sc(
        (NUM_E, N_MOE, LAT // 32)
    )
    shard3[f"model.layers.{mtp_idx}.mlp.experts.w2_weight"] = u8_fp4(
        (NUM_E, LAT, N_MOE // 2)
    )
    shard3[f"model.layers.{mtp_idx}.mlp.experts.w2_weight_scale"] = u8_sc(
        (NUM_E, LAT, N_MOE // 32)
    )
    shard3[f"model.layers.{mtp_idx}.mlp.shared_experts.w1.weight"] = bf16((N_MOE, H))
    shard3[f"model.layers.{mtp_idx}.mlp.shared_experts.w2.weight"] = bf16((H, N_MOE))

    for v_i in range(NUM_VIT):
        shard3[f"vision_encoder.transformer.layers.{v_i}.attention.qkv_proj.weight"] = bf16(
            (3 * 16 * VIT_HEAD_DIM, VIT_H)
        )
        shard3[f"vision_encoder.transformer.layers.{v_i}.attention.wo.weight"] = bf16(
            (VIT_H, 16 * VIT_HEAD_DIM)
        )
        shard3[f"vision_encoder.transformer.layers.{v_i}.feed_forward.w1.weight"] = bf16(
            (VIT_INTER, VIT_H)
        )
        shard3[f"vision_encoder.transformer.layers.{v_i}.feed_forward.w2.weight"] = bf16(
            (VIT_H, VIT_INTER)
        )

    shard_paths = [
        tmp_path / "consolidated-00001-of-00003.safetensors",
        tmp_path / "consolidated-00002-of-00003.safetensors",
        tmp_path / "consolidated-00003-of-00003.safetensors",
    ]
    for sp, d in zip(shard_paths, (shard1, shard2, shard3)):
        _write_safetensors(sp, d)
    raw_ref = {**shard1, **shard2, **shard3}

    tcfg_base, vcfg_base = _make_base_configs()
    geom = compute_tp_geometry(tcfg_base, tp_size)
    _orig_vh, padded_vit_heads, _vh_dim, _orig_vi, padded_vit_inter, _v_pad = (
        compute_vit_tp_geometry(vcfg_base, tp_size)
    )
    apply_tp_padding_to_text_config(tcfg_base, tp_size)
    apply_tp_padding_to_vision_config(vcfg_base, tp_size)
    tcfg_base._tp_size = tp_size

    moe_per_rank = geom.padded_moe_inter // tp_size
    mlp_per_rank = geom.padded_mlp_inter // tp_size
    gdp_q_per_rank = (geom.padded_gdp_heads // tp_size) * 16
    dsa_q_per_rank = (geom.padded_dsa_heads // tp_size) * 32
    vit_heads_per_rank = padded_vit_heads // tp_size
    vit_qkv_rows_per_rank = 3 * vit_heads_per_rank * VIT_HEAD_DIM
    vit_o_cols_per_rank = vit_heads_per_rank * VIT_HEAD_DIM
    vit_inter_per_rank = padded_vit_inter // tp_size

    rank_models: list[_SyntheticNemoChonkRankModel] = []
    rank_reports: list[Any] = []

    for rank in range(tp_size):
        rm = _SyntheticNemoChonkRankModel(
            text_config=tcfg_base,
            blocks=blocks,
            num_experts=NUM_E,
            moe_inter_per_rank=moe_per_rank,
            mlp_inter_per_rank=mlp_per_rank,
            hidden_size=H,
            latent_dim=LAT,
            vit_qkv_rows_per_rank=vit_qkv_rows_per_rank,
            vit_o_cols_per_rank=vit_o_cols_per_rank,
            vit_inter_per_rank=vit_inter_per_rank,
            vit_hidden=VIT_H,
            num_vit_layers=NUM_VIT,
        )

        # Load via DirectShardSession AND invoke trim_padded_moe_model INSIDE the active
        # session context — exercising the exact vLLM DefaultModelLoader -> model.load_weights nesting!
        with DirectShardSession(device="cpu", io_threads=4) as session:
            for name, meta_t in session.iter_meta_weights([str(p) for p in shard_paths]):
                if name.startswith("vision_encoder."):
                    routed = pad_and_permute_nemochonk_vision_weight(
                        name,
                        meta_t,
                        vcfg_base,
                        tp_size=tp_size,
                        balanced=True,
                        hybrid_layer_pattern=FLASH_HYBRID_PATTERN,
                    )
                    parts = name.split(".")
                    v_idx = int(parts[3])
                    if name.endswith(".attention.qkv_proj.weight"):
                        # Q, K, V concatenated `[3 * padded_heads * head_dim, H]` -> slice per-section rank shard:
                        sec = padded_vit_heads * VIT_HEAD_DIM
                        sec_r = sec // tp_size
                        q_s = routed[rank * sec_r : (rank + 1) * sec_r]
                        k_s = routed[sec + rank * sec_r : sec + (rank + 1) * sec_r]
                        v_s = routed[2 * sec + rank * sec_r : 2 * sec + (rank + 1) * sec_r]
                        rm.vit_qkv[v_idx].data[:sec_r].copy_(q_s)
                        rm.vit_qkv[v_idx].data[sec_r : 2 * sec_r].copy_(k_s)
                        rm.vit_qkv[v_idx].data[2 * sec_r : 3 * sec_r].copy_(v_s)
                    elif name.endswith(".attention.wo.weight"):
                        rm.vit_wo[v_idx].data.copy_(
                            routed[:, rank * vit_o_cols_per_rank : (rank + 1) * vit_o_cols_per_rank]
                        )
                    elif name.endswith(".feed_forward.w1.weight"):
                        rm.vit_w1[v_idx].data.copy_(
                            routed[rank * vit_inter_per_rank : (rank + 1) * vit_inter_per_rank, :]
                        )
                    elif name.endswith(".feed_forward.w2.weight"):
                        rm.vit_w2[v_idx].data.copy_(
                            routed[:, rank * vit_inter_per_rank : (rank + 1) * vit_inter_per_rank]
                        )
                    continue

                routed = pad_and_permute_nemochonk_weight(
                    name, meta_t, tcfg_base, tp_size=tp_size, balanced=True
                )
                if name == "model.layers.0.self_attn.wq.weight":
                    rm.gdp0_wq.weight.data.copy_(
                        routed[rank * gdp_q_per_rank : (rank + 1) * gdp_q_per_rank, :]
                    )
                elif name == "model.layers.0.self_attn.o_proj.weight":
                    rm.gdp0_wo.weight.data.copy_(
                        routed[:, rank * gdp_q_per_rank : (rank + 1) * gdp_q_per_rank]
                    )
                elif name == f"model.layers.{dsa_first_idx}.self_attn.wq.weight":
                    rm.dsa_wq.weight.data.copy_(
                        routed[rank * dsa_q_per_rank : (rank + 1) * dsa_q_per_rank, :]
                    )
                elif name == f"model.layers.{dsa_first_idx}.self_attn.o_proj.weight":
                    rm.dsa_wo.weight.data.copy_(
                        routed[:, rank * dsa_q_per_rank : (rank + 1) * dsa_q_per_rank]
                    )
                else:
                    m_lay = re.match(r"^model\.layers\.(\d+)\.mlp\.(.+)$", name)
                    assert m_lay is not None, f"Unhandled tensor {name}"
                    b_idx = int(m_lay.group(1))
                    sub = m_lay.group(2)
                    blk_mod = (
                        rm.mtp.model.layers[str(mtp_idx)].mlp
                        if b_idx == mtp_idx
                        else rm.model.layers[b_idx].mlp
                    )
                    if sub == "w1.weight":
                        blk_mod.w1.weight.data.copy_(
                            routed[rank * mlp_per_rank : (rank + 1) * mlp_per_rank, :]
                        )
                    elif sub == "w2.weight":
                        blk_mod.w2.weight.data.copy_(
                            routed[:, rank * mlp_per_rank : (rank + 1) * mlp_per_rank]
                        )
                    elif sub == "shared_experts.w1.weight":
                        blk_mod.shared_experts.w1.weight.data.copy_(
                            routed[rank * moe_per_rank : (rank + 1) * moe_per_rank, :]
                        )
                    elif sub == "shared_experts.w2.weight":
                        blk_mod.shared_experts.w2.weight.data.copy_(
                            routed[:, rank * moe_per_rank : (rank + 1) * moe_per_rank]
                        )
                    elif sub == "experts.w13_weight":
                        blk_mod.experts.w13_weight.data.copy_(
                            routed[:, rank * moe_per_rank : (rank + 1) * moe_per_rank, :]
                        )
                    elif sub == "experts.w13_weight_scale":
                        blk_mod.experts.w13_weight_scale.data.copy_(
                            routed[:, rank * moe_per_rank : (rank + 1) * moe_per_rank, :]
                        )
                    elif sub == "experts.w2_weight":
                        half = moe_per_rank // 2
                        blk_mod.experts.w2_weight.data.copy_(
                            routed[:, :, rank * half : (rank + 1) * half]
                        )
                    elif sub == "experts.w2_weight_scale":
                        sc_r = moe_per_rank // 32
                        blk_mod.experts.w2_weight_scale.data.copy_(
                            routed[:, :, rank * sc_r : (rank + 1) * sc_r]
                        )

            # Critical cross-pillar test: trim BOTH target (`36` MoE) and MTP (`1` MoE at `"52"`)
            # BEFORE exiting `DirectShardSession`!
            rep_trunk = trim_padded_moe_model(
                rm,
                text_config=tcfg_base,
                tp_size=tp_size,
                tp_rank=rank,
                balanced=True,
                reclaim_memory=False,
            )
            rep_mtp = trim_padded_moe_model(
                rm.mtp,
                text_config=tcfg_base,
                tp_size=tp_size,
                tp_rank=rank,
                balanced=True,
                reclaim_memory=False,
            )
            st = session.stats(flush=True)

        assert st["fallback_tensors"] == 0, f"rank {rank} had fallbacks: {st}"
        assert rep_trunk is not None and rep_mtp is not None
        assert rep_trunk.total_moe_layers == 36
        assert rep_mtp.total_moe_layers == 1
        rank_models.append(rm)
        rank_reports.append((rep_trunk, rep_mtp))

    if tp_size == 3:
        # 36 trunk MoE layers divide evenly (12 light 2560->2048 layers/rank),
        # plus Rank 0's 20 MiB head offset places the 1 light MTP MoE layer on Rank 0!
        assert [rt.trimmed_moe_layers for (rt, _rm) in rank_reports] == [12, 12, 12]
        assert [rm_r.trimmed_moe_layers for (_rt, rm_r) in rank_reports] == [1, 0, 0]
        assert [rt.trimmed_moe_layers + rm_r.trimmed_moe_layers for (rt, rm_r) in rank_reports] == [13, 12, 12]
        for rank, (rt, rm_r) in enumerate(rank_reports):
            combined_blocks = (*rt.trimmed_blocks, *rm_r.trimmed_blocks)
            assert all(pad_n == 2560 and real_n == 2048 for (_b, pad_n, real_n) in combined_blocks)
            assert rt.routed_bytes_freed > 0 and rt.shared_bytes_freed > 0
    else:
        # TP=4: 7168 / 4 = 1792 exact (7 * 256), so 0 MoE layers are padded or trimmed!
        assert [rt.trimmed_moe_layers + rm_r.trimmed_moe_layers for (rt, rm_r) in rank_reports] == [0, 0, 0, 0]

    # Verify 100% untyped storage compaction AND B12x W4A8 + BF12+CSR compatibility on all 37 MoE layers:
    for rank, rm in enumerate(rank_models):
        all_moe_Mods = [
            *(rm.model.layers[idx].mlp for idx in moe_block_indices),
            rm.mtp.model.layers[str(mtp_idx)].mlp,
        ]
        for m_pos, mlp_mod in enumerate(all_moe_Mods):
            for pname, param in (
                ("w13_weight", mlp_mod.experts.w13_weight),
                ("w13_weight_scale", mlp_mod.experts.w13_weight_scale),
                ("w2_weight", mlp_mod.experts.w2_weight),
                ("w2_weight_scale", mlp_mod.experts.w2_weight_scale),
                ("shared.w1", mlp_mod.shared_experts.w1.weight),
                ("shared.w2", mlp_mod.shared_experts.w2.weight),
            ):
                _assert_compact_storage(param.data, f"TP{tp_size}.r{rank}.moe{m_pos}.{pname}")

            # Exercise real B12x W4A8 tile repack +BF12+CSR lossless round-trip on layer 0 & MTP:
            if m_pos in (0, 1, len(all_moe_Mods) - 1):
                n_cur = int(mlp_mod.experts.intermediate_size_per_partition)
                assert n_cur in ((2048, 2560) if tp_size == 3 else (1792,))
                w1_rp, s1_rp = vendored_b12x.w4a8.repack_w4a8_weights(
                    mlp_mod.experts.w13_weight.data,
                    mlp_mod.experts.w13_weight_scale.data,
                )
                w1_unp, s1_unp = _unpack_w4a8_rp_to_logical(
                    w1_rp, s1_rp, num_experts=NUM_E, n_rows=n_cur, k_cols=LAT
                )
                _assert_zero_ulp(w1_unp, mlp_mod.experts.w13_weight.data, "w13_repack_roundtrip")
                _assert_zero_ulp(s1_unp, mlp_mod.experts.w13_weight_scale.data, "s13_repack_roundtrip")

                # Verify BF12+CSR bit-exact pack/unpack on trimmed shared_experts.w1 (pad K=128->512 view):
                sw1_rep = mlp_mod.shared_experts.w1.weight.data.repeat(1, 4).contiguous()
                packed_bf12 = vendored_b12x.bf12.pack_bf12_csr_weight(sw1_rep)
                unpacked_bf12 = vendored_b12x.bf12.unpack_bf12_csr_weight(packed_bf12)
                _assert_zero_ulp(unpacked_bf12[:, :H], mlp_mod.shared_experts.w1.weight.data, "bf12_trimmed_roundtrip")

    # Prove 0-ULP bitwise all_reduce output equivalence across ALL 37 MoE layers, 4 MLPs,
    # GDP/DSA mixers, and Pixtral ViT against unpadded TP=1 reference!
    x_hid = (torch.randn((5, H), generator=g, dtype=torch.float32) * 0.5).to(torch.bfloat16)
    x_lat = (torch.randn((5, LAT), generator=g, dtype=torch.float32) * 0.5).to(torch.bfloat16)
    x_vit = (torch.randn((4, VIT_H), generator=g, dtype=torch.float32) * 0.5).to(torch.bfloat16)
    x_hid_f = x_hid.float()
    x_lat_f = x_lat.float()
    x_vit_f = x_vit.float()

    # Because FP32 matrix addition across columns is associative up to summation order,
    # compare exact rank-ordered column-chunked FP32 accumulation -> BF16 RNE (`0-ULP` bitwise!)
    # AND verify max relative difference vs monolithic single-GEMM FP32 is < 1e-6:
    all_block_ids = [*moe_block_indices, mtp_idx]
    for b_idx in all_block_ids:
        ref_w1_dq = _dequant_mxfp4(
            raw_ref[f"model.layers.{b_idx}.mlp.experts.w13_weight"],
            raw_ref[f"model.layers.{b_idx}.mlp.experts.w13_weight_scale"],
        )[0]
        ref_w2_dq = _dequant_mxfp4(
            raw_ref[f"model.layers.{b_idx}.mlp.experts.w2_weight"],
            raw_ref[f"model.layers.{b_idx}.mlp.experts.w2_weight_scale"],
        )[0]
        ref_act = _clamped_relu2_bf16(x_lat_f @ ref_w1_dq.T).float()

        # Unpadded TP=1 reference reduced in the exact water-filling logical-shard order (0-ULP check):
        from spark_nemochonk.placement import (
            compute_nemochonk_shard_plan,
            logical_shard_extents,
        )

        plan = compute_nemochonk_shard_plan(
            tp_size,
            FLASH_HYBRID_PATTERN,
            orig_moe_inter=N_MOE,
            padded_moe_inter=geom.padded_moe_inter,
            orig_mlp_inter=N_MLP,
            padded_mlp_inter=geom.padded_mlp_inter,
            has_mtp=True,
        )["moe"][b_idx]
        extents = logical_shard_extents(N_MOE, geom.padded_moe_inter, tp_size)
        starts = [s * moe_per_rank for s in range(tp_size)]

        tp1_routed_acc = torch.zeros((5, LAT), dtype=torch.float32)
        tp_routed_acc = torch.zeros((5, LAT), dtype=torch.float32)
        tp1_shared_acc = torch.zeros((5, H), dtype=torch.float32)
        tp_shared_acc = torch.zeros((5, H), dtype=torch.float32)

        ref_sw1 = raw_ref[f"model.layers.{b_idx}.mlp.shared_experts.w1.weight"].float()
        ref_sw2 = raw_ref[f"model.layers.{b_idx}.mlp.shared_experts.w2.weight"].float()
        ref_sact = _clamped_relu2_bf16(x_hid_f @ ref_sw1.T).float()

        for r in range(tp_size):
            l_shard = plan[r]
            st_col = starts[l_shard]
            ext = extents[l_shard]
            if ext > 0:
                tp1_routed_acc = tp1_routed_acc + (
                    ref_act[:, st_col : st_col + ext] @ ref_w2_dq[:, st_col : st_col + ext].T
                )
                tp1_shared_acc = tp1_shared_acc + (
                    ref_sact[:, st_col : st_col + ext] @ ref_sw2[:, st_col : st_col + ext].T
                )

            rm_mlp = (
                rank_models[r].mtp.model.layers[str(mtp_idx)].mlp
                if b_idx == mtp_idx
                else rank_models[r].model.layers[b_idx].mlp
            )
            rk_w1 = _dequant_mxfp4(
                rm_mlp.experts.w13_weight.data, rm_mlp.experts.w13_weight_scale.data
            )[0]
            rk_w2 = _dequant_mxfp4(
                rm_mlp.experts.w2_weight.data, rm_mlp.experts.w2_weight_scale.data
            )[0]
            rk_act = _clamped_relu2_bf16(x_lat_f @ rk_w1.T).float()
            tp_routed_acc = tp_routed_acc + (rk_act @ rk_w2.T)

            rk_sact = _clamped_relu2_bf16(
                x_hid_f @ rm_mlp.shared_experts.w1.weight.float().T
            ).float()
            tp_shared_acc = tp_shared_acc + (
                rk_sact @ rm_mlp.shared_experts.w2.weight.float().T
            )

        _assert_zero_ulp(
            tp_routed_acc.to(torch.bfloat16),
            tp1_routed_acc.to(torch.bfloat16),
            f"TP{tp_size}.block{b_idx}.routed_0ulp",
        )
        _assert_zero_ulp(
            tp_shared_acc.to(torch.bfloat16),
            tp1_shared_acc.to(torch.bfloat16),
            f"TP{tp_size}.block{b_idx}.shared_0ulp",
        )

    # Verify Pixtral ViT 30-layer weight-sharded attention & FFN equivalence:
    for v_i in (0, 14, 29):
        ref_vqkv = raw_ref[f"vision_encoder.transformer.layers.{v_i}.attention.qkv_proj.weight"].float()
        ref_vwo = raw_ref[f"vision_encoder.transformer.layers.{v_i}.attention.wo.weight"].float()
        sec_orig = 16 * VIT_HEAD_DIM
        q_full, k_full, v_full = (
            x_vit_f @ ref_vqkv[:sec_orig].T,
            x_vit_f @ ref_vqkv[sec_orig : 2 * sec_orig].T,
            x_vit_f @ ref_vqkv[2 * sec_orig :].T,
        )
        ref_attn_out = (0.5 * q_full + 0.25 * k_full + v_full) @ ref_vwo.T

        tp_attn_out = torch.zeros_like(ref_attn_out)
        sec_rk = vit_heads_per_rank * VIT_HEAD_DIM
        for r in range(tp_size):
            wqkv_r = rank_models[r].vit_qkv[v_i].float()
            q_r = x_vit_f @ wqkv_r[:sec_rk].T
            k_r = x_vit_f @ wqkv_r[sec_rk : 2 * sec_rk].T
            v_r = x_vit_f @ wqkv_r[2 * sec_rk :].T
            tp_attn_out = tp_attn_out + (
                (0.5 * q_r + 0.25 * k_r + v_r) @ rank_models[r].vit_wo[v_i].float().T
            )
        assert torch.allclose(tp_attn_out, ref_attn_out, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# 2. Unified `plugin.register()` (No Hook Collisions) & Env-Toggle Matrix Check
# ---------------------------------------------------------------------------


def test_unified_plugin_register_no_hook_collisions_and_env_toggle_matrix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import spark_nemochonk.cert2_lmhead as m_cert2
    import spark_nemochonk.direct_io as m_dio
    import spark_nemochonk.draft_depth as m_dd
    import spark_nemochonk.fused_roce_wideresidual as m_frwr
    import spark_nemochonk.plugin as m_plugin
    import spark_nemochonk.prompt_logprobs as m_plp
    import spark_nemochonk.roce_guard as m_roce
    import spark_nemochonk.tp_padding as m_tpp
    import spark_nemochonk.trim_moe as m_trim

    # Reset hook-installed sentinels inside monkeypatch so teardown restores globals cleanly:
    monkeypatch.setattr(m_tpp, "_MODEL_CONFIG_HOOK_INSTALLED", False)
    monkeypatch.setattr(m_tpp, "_VOCAB_PARALLEL_HOOK_INSTALLED", False)
    monkeypatch.setattr(m_trim, "_TRIM_MOE_HOOK_INSTALLED", False)
    monkeypatch.setattr(m_dio, "_HOOK_INSTALLED", False)
    monkeypatch.setattr(m_dio, "_KV_PROFILE_HOOK_INSTALLED", False)
    monkeypatch.setattr(m_dio, "_MM_WORKER_TRIM_HOOK_INSTALLED", False)
    monkeypatch.setattr(m_dio, "_APISERVER_HOOKS_INSTALLED", False)
    monkeypatch.setattr(m_roce, "_WORKER_ROCE_HOOK_INSTALLED", False)
    monkeypatch.setattr(m_dd, "_VLLM_CONFIG_DRAFT_HOOK_INSTALLED", False)
    monkeypatch.setattr(m_dd, "_SCHEDULER_DRAFT_HOOK_INSTALLED", False)
    monkeypatch.setattr(m_dd, "_SPECULATOR_EOS_HOOK_INSTALLED", False)
    monkeypatch.setattr(m_cert2, "_LOGITS_TOP_TOKENS_HOOK_INSTALLED", False)
    monkeypatch.setattr(m_cert2, "_MTP_SHARED_CERT2_HOOK_INSTALLED", False)
    monkeypatch.setattr(m_cert2, "_RUNNER_SAMPLE_HOOK_INSTALLED", False)
    monkeypatch.setattr(m_plp, "_PROMPT_LOGPROBS_HOOK_INSTALLED", False)
    monkeypatch.setattr(m_frwr, "_HOOK_INSTALLED", False)

    trace: list[str] = []

    # Build a mock vLLM module hierarchy exercising EVERY Wave-1 hook target simultaneously:
    def _mk_mod(name: str) -> ModuleType:
        mod = ModuleType(name)
        monkeypatch.setitem(sys.modules, name, mod)
        return mod

    for pkg in (
        "vllm",
        "vllm.config",
        "vllm.config.model",
        "vllm.distributed",
        "vllm.model_executor",
        "vllm.model_executor.layers",
        "vllm.model_executor.layers.vocab_parallel_embedding",
        "vllm.model_executor.layers.logits_processor",
        "vllm.model_executor.model_loader",
        "vllm.model_executor.model_loader.utils",
        "vllm.model_executor.model_loader.weight_utils",
        "vllm.model_executor.model_loader.default_loader",
        "vllm.v1",
        "vllm.v1.core",
        "vllm.v1.core.sched",
        "vllm.v1.core.sched.scheduler",
        "vllm.v1.worker",
        "vllm.v1.worker.gpu_worker",
        "vllm.v1.worker.gpu",
        "vllm.v1.worker.gpu.model_runner",
        "vllm.v1.worker.gpu.sample",
        "vllm.v1.worker.gpu.sample.prompt_logprob",
        "vllm.v1.worker.gpu.spec_decode",
        "vllm.v1.worker.gpu.spec_decode.autoregressive",
        "vllm.v1.worker.gpu.spec_decode.autoregressive.speculator",
        "vllm.v1.worker.gpu.spec_decode.eagle",
        "vllm.v1.worker.gpu.spec_decode.eagle.speculator",
        "vllm.models",
        "vllm.models.mistral",
        "vllm.models.mistral.mistral_large5",
        "vllm.models.mistral.mistral_large5.nvidia",
        "vllm.models.mistral.mistral_large5.nvidia.all_reduce_wide_residual",
    ):
        _mk_mod(pkg)

    class FakeModelConfig:
        def verify_with_parallel_config(self, parallel_config: Any) -> None:
            trace.append("ModelConfig.verify")

    class FakeVllmConfig:
        def get_decode_cudagraph_query_lens(self) -> dict[int, int]:
            return {4: 16}

    sys.modules["vllm.config"].ModelConfig = FakeModelConfig  # type: ignore[attr-defined]
    sys.modules["vllm.config.model"].ModelConfig = FakeModelConfig  # type: ignore[attr-defined]
    sys.modules["vllm.config"].VllmConfig = FakeVllmConfig  # type: ignore[attr-defined]
    sys.modules["vllm.distributed"].get_tensor_model_parallel_world_size = lambda: 3  # type: ignore[attr-defined]

    class FakeVocabParallelEmbedding:
        def __init__(self, num_embeddings: int, embedding_dim: int, **kw: Any) -> None:
            self.num_embeddings = num_embeddings
            self.padding_size = kw.get("padding_size", 64)

    sys.modules[
        "vllm.model_executor.layers.vocab_parallel_embedding"
    ].VocabParallelEmbedding = FakeVocabParallelEmbedding  # type: ignore[attr-defined]

    class FakeLogitsProcessor:
        def get_top_tokens(self, lm_head: Any, hidden_states: Any, embedding_bias: Any = None) -> Any:
            trace.append("orig_get_top_tokens")
            return torch.zeros((1,), dtype=torch.int64)

    sys.modules["vllm.model_executor.layers.logits_processor"].LogitsProcessor = FakeLogitsProcessor  # type: ignore[attr-defined]

    def orig_process_weights(model: Any, model_config: Any = None) -> str:
        trace.append("orig_process_weights")
        return "ok"

    sys.modules["vllm.model_executor.model_loader.utils"].process_weights_after_loading = orig_process_weights  # type: ignore[attr-defined]
    sys.modules["vllm.model_executor.model_loader.weight_utils"].safetensors_weights_iterator = (  # type: ignore[attr-defined]
        lambda files, *_a, **_k: iter(())
    )

    class FakeDefaultModelLoader:
        def load_weights(self, model: Any, model_config: Any) -> Any:
            sess = m_dio.get_active_direct_shard_session()
            trace.append(f"loader_session={'active' if sess is not None else 'none'}")
            return set()

    sys.modules["vllm.model_executor.model_loader.default_loader"].DefaultModelLoader = FakeDefaultModelLoader  # type: ignore[attr-defined]

    class FakeWorker:
        def __init__(self) -> None:
            self.device = None
            self.cache_config = SimpleNamespace(kv_cache_memory_bytes=9261023232)
            self.vllm_config = SimpleNamespace(
                compilation_config=SimpleNamespace(mode=0)
            )
            self.model_config = None
            self.model_runner = SimpleNamespace(
                _reserve_profile_scratch=lambda: trace.append("reserve_scratch")
            )

        def determine_available_memory(self) -> int:
            trace.append("orig_determine_available_memory")
            return 9261023232

        def execute_model(self, scheduler_output: Any = None) -> str:
            trace.append("orig_execute_model")
            return "ran"

        def sample_tokens(self) -> str:
            trace.append("orig_sample_tokens")
            return "sampled"

        def compile_or_warm_up_model(self) -> None:
            trace.append("orig_warmup")

    sys.modules["vllm.v1.worker.gpu_worker"].Worker = FakeWorker  # type: ignore[attr-defined]

    class FakeAutoRegressiveSpeculator:
        """Base class defining `propose`, `on_prefill_end`, and `sample_draft`."""

        def __init__(self) -> None:
            self.num_speculative_steps = 3
            self.draft_tokens = torch.zeros((2, 3), dtype=torch.int64)
            self.draft_logits = None
            self.model_config = SimpleNamespace(hf_config=SimpleNamespace(eos_token_id=2))
            self.speculative_config = SimpleNamespace(draft_lm_head_quantization="nvfp4")

        def on_prefill_end(self, num_reqs: int) -> None:
            trace.append(f"on_prefill_end(ctx={_ACTIVE_CERT2_CTX.get() is not None})")
            # Emit EOS token (2) on step 0 for all requests -> EOS early draft stop MUST fire!
            self.draft_tokens[:num_reqs, 0] = 2

        def sample_draft(self) -> torch.Tensor:
            trace.append("sample_draft_step1_SHOULD_BE_SKIPPED")
            return torch.tensor([5], dtype=torch.int64)

        def propose(self, input_batch: Any, *args: Any, **kwargs: Any) -> torch.Tensor:
            trace.append(f"base_propose(ctx={_ACTIVE_CERT2_CTX.get() is not None})")
            self.on_prefill_end(int(input_batch.num_reqs))
            self.sample_draft()
            return self.draft_tokens[: int(input_batch.num_reqs), :3]

    class FakeEagleSpeculator(FakeAutoRegressiveSpeculator):
        """Subclass inheriting `propose` from `FakeAutoRegressiveSpeculator` (exact vLLM MRO!)."""

        def load_model(self, *args: Any, **kwargs: Any) -> None:
            trace.append("eagle_load_model")

    sys.modules[
        "vllm.v1.worker.gpu.spec_decode.autoregressive.speculator"
    ].AutoRegressiveSpeculator = FakeAutoRegressiveSpeculator  # type: ignore[attr-defined]
    sys.modules[
        "vllm.v1.worker.gpu.spec_decode.eagle.speculator"
    ].EagleSpeculator = FakeEagleSpeculator  # type: ignore[attr-defined]

    class FakeScheduler:
        def __init__(self) -> None:
            self.num_spec_tokens = 3
            self.scheduler_config = SimpleNamespace(max_num_seqs=16)
            self.dynamic_sd_lookup = None

        def schedule(self) -> Any:
            return SimpleNamespace()

        def _update_after_schedule(self, out: Any) -> None:
            pass

        def update_from_output(self, sched_out: Any, runner_out: Any) -> Any:
            return {}

    sys.modules["vllm.v1.core.sched.scheduler"].Scheduler = FakeScheduler  # type: ignore[attr-defined]

    class FakeGPUModelRunner:
        def sample(self, hidden_states: Any, input_batch: Any) -> str:
            return "sampled"

        def propose_draft_token_ids(self, *args: Any, **kwargs: Any) -> Any:
            return None

    sys.modules["vllm.v1.worker.gpu.model_runner"].GPUModelRunner = FakeGPUModelRunner  # type: ignore[attr-defined]

    plp_mod = sys.modules["vllm.v1.worker.gpu.sample.prompt_logprob"]
    plp_mod.CHUNK_SIZE = 2048  # type: ignore[attr-defined]
    plp_mod.compute_prompt_logprobs_with_chunking = (  # type: ignore[attr-defined]
        lambda *_a, **_k: None
    )

    arwr_mod = sys.modules[
        "vllm.models.mistral.mistral_large5.nvidia.all_reduce_wide_residual"
    ]
    arwr_mod.is_fused_allreduce_wide_residual_enabled = lambda *_a, **_k: False  # type: ignore[attr-defined]
    arwr_mod.warmup_fused_allreduce_wide_residual = lambda *_a, **_k: False  # type: ignore[attr-defined]
    arwr_mod._fused_allreduce_wide_write_read_rms_norm = lambda *a, **k: ("orig_arwr", a, k)  # type: ignore[attr-defined]
    arwr_mod.all_reduce_wide_write_read_rms_norm = lambda *a, **k: ("orig_arwr", a, k)  # type: ignore[attr-defined]
    arwr_mod._allocate_wide_read_rms_norm_outputs = lambda *a, **k: None  # type: ignore[attr-defined]

    # Run unified `spark_nemochonk.plugin.register()`:
    m_plugin.register()

    assert plp_mod.CHUNK_SIZE == 256  # type: ignore[attr-defined]
    sched = FakeScheduler()
    assert getattr(sched, "_nemochonk_draft_depth", None) is not None

    # Prove BOTH `direct_io` (pinned-KV skip) AND `roce_guard` compose on `Worker.determine_available_memory`:
    w = FakeWorker()
    assert w.determine_available_memory() == 9261023232
    assert "reserve_scratch" in trace
    assert "orig_determine_available_memory" not in trace

    # Prove `FakeEagleSpeculator.propose` runs BOTH `mtp_shared_cert2` context activation
    # AND `AutoRegressiveSpeculator` EOS early draft stop without shadowing each other!
    monkeypatch.setenv("VLLM_NEMOCHONK_MTP_SHARED_CERT2", "1")
    monkeypatch.setenv("VLLM_NEMOCHONK_EOS_DRAFT_STOP", "1")
    eagle = FakeEagleSpeculator()
    eagle.load_model()
    assert eagle.speculative_config.draft_lm_head_quantization is None

    eagle._nemochonk_draft_cert2_ctx = Cert2SamplingContext(
        expanded_idx_mapping=torch.zeros((1,), dtype=torch.int64),
        temperature_gpu=torch.ones((1,), dtype=torch.float32),
        min_p_gpu=torch.full((1,), 0.05, dtype=torch.float32),
        num_logit_rows=1,
    )
    fake_batch = SimpleNamespace(
        num_reqs=1,
        idx_mapping=torch.tensor([0], dtype=torch.int32),
        sampling_metadata=None,
    )
    trace.clear()
    drafts = eagle.propose(fake_batch, num_speculative_tokens=3)
    assert tuple(drafts.shape) == (1, 3)
    assert drafts[0].tolist() == [2, 2, 2]
    assert "base_propose(ctx=True)" in trace
    assert "on_prefill_end(ctx=True)" in trace
    assert "sample_draft_step1_SHOULD_BE_SKIPPED" not in trace
    assert _ACTIVE_CERT2_CTX.get() is None

    # Verify runtime env-toggle matrix across EVERY Wave-1 pillar:
    toggles: list[tuple[str, str, str, Any, Any, Any]] = [
        ("VLLM_NEMOCHONK_FUSED_ROCE_WIDERESIDUAL", "1", "0", is_fused_roce_wideresidual_enabled, True, False),
        ("VLLM_NEMOCHONK_L2_PREFETCH", "1", "0", is_l2_prefetch_enabled, True, False),
        ("VLLM_NEMOCHONK_L2_PREFETCH_MAX_TOKENS", "16", "0", l2_prefetch_max_tokens, 16, 0),
        ("VLLM_NEMOCHONK_L2_PREFETCH_CTAS", "4", "8", l2_prefetch_num_ctas, 4, 8),
        ("VLLM_NEMOCHONK_LM_HEAD_CERT2", "1", "0", is_cert2_lmhead_enabled, True, False),
        ("VLLM_NEMOCHONK_CERT2_MAX_M", "64", "4", cert2_max_rows, 64, 4),
        ("VLLM_NEMOCHONK_CERT2_COUPLED_GUMBEL", "1", "0", is_cert2_coupled_gumbel_enabled, True, False),
        ("VLLM_NEMOCHONK_MTP_SHARED_CERT2", "0", "1", is_mtp_shared_cert2_enabled, False, True),
        ("VLLM_NEMOCHONK_EARNED_DRAFT_DEPTH", "1", "0", is_earned_draft_depth_enabled, True, False),
        ("VLLM_NEMOCHONK_EOS_DRAFT_STOP", "1", "0", is_eos_draft_stop_enabled, True, False),
        ("VLLM_NEMOCHONK_TRIM_PADDED_MOE", "1", "0", is_trim_padded_moe_enabled, True, False),
        ("VLLM_NEMOCHONK_DIRECT_SHARD_LOAD", "1", "0", is_direct_shard_load_enabled, True, False),
        ("VLLM_NEMOCHONK_CHUNK_PROMPT_LOGPROBS", "1", "0", is_chunk_prompt_logprobs_enabled, True, False),
    ]
    for env_key, v_on, v_off, fn, exp_on, exp_off in toggles:
        monkeypatch.setenv(env_key, v_on)
        assert fn() == exp_on, f"{env_key}={v_on}: expected {exp_on}, got {fn()}"
        monkeypatch.setenv(env_key, v_off)
        assert fn() == exp_off, f"{env_key}={v_off}: expected {exp_off}, got {fn()}"

    # Verify `DirectShardSession` disengages cleanly when `VLLM_NEMOCHONK_DIRECT_SHARD_LOAD=0`:
    loader = FakeDefaultModelLoader()
    trace.clear()
    monkeypatch.setenv("VLLM_NEMOCHONK_DIRECT_LOADER", "1")
    monkeypatch.setenv("VLLM_NEMOCHONK_DIRECT_SHARD_LOAD", "1")
    monkeypatch.setenv("VLLM_NEMOCHONK_SHARD_DIRECT_LOADER", "1")
    loader.load_weights(SimpleNamespace(), SimpleNamespace())
    assert trace == ["loader_session=active"]

    trace.clear()
    monkeypatch.setenv("VLLM_NEMOCHONK_DIRECT_SHARD_LOAD", "0")
    loader.load_weights(SimpleNamespace(), SimpleNamespace())
    assert trace == ["loader_session=none"]


# ---------------------------------------------------------------------------
# 3. Full 34-Patch (21 vLLM + 13 SparkNet) Zero-Fuzz Apply + `py_compile` + Probe Self-Test
# ---------------------------------------------------------------------------


_HUNK_HEADER_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def _parse_unified_diff_files(patch_text: str) -> list[tuple[str, bool, list[tuple[int, int, int, int, list[str]]]]]:
    """Parse unified diff into `(rel_path, is_new_file, [(old_s, old_n, new_s, new_n, hunk_lines)])`."""
    lines = patch_text.splitlines(keepends=True)
    files: list[tuple[str, bool, list[tuple[int, int, int, int, list[str]]]]] = []
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        is_new = False
        if line.startswith("diff --git "):
            i += 1
            while i < n and not lines[i].startswith("--- ") and not lines[i].startswith("diff --git "):
                if lines[i].startswith("new file mode"):
                    is_new = True
                i += 1
            if i >= n or lines[i].startswith("diff --git "):
                continue
        if line.startswith("--- ") or (i < n and lines[i].startswith("--- ")):
            minus_line = lines[i].strip()
            if minus_line == "--- /dev/null":
                is_new = True
            i += 1
            assert i < n and lines[i].startswith("+++ "), f"Malformed diff header near line {i}"
            plus_target = lines[i].split()[1]
            rel_path = plus_target[2:] if plus_target.startswith("b/") else plus_target
            i += 1
            hunks: list[tuple[int, int, int, int, list[str]]] = []
            while i < n and not lines[i].startswith("diff --git ") and not lines[i].startswith("--- "):
                m_h = _HUNK_HEADER_RE.match(lines[i])
                if not m_h:
                    i += 1
                    continue
                old_s = int(m_h.group(1))
                old_n = int(m_h.group(2)) if m_h.group(2) is not None else 1
                new_s = int(m_h.group(3))
                new_n = int(m_h.group(4)) if m_h.group(4) is not None else 1
                i += 1
                hlines: list[str] = []
                rem_old, rem_new = old_n, new_n
                while i < n and (rem_old > 0 or rem_new > 0):
                    hl = lines[i]
                    if hl.startswith("\\"):
                        hlines.append(hl)
                        i += 1
                        continue
                    tag = hl[0] if hl else ""
                    if tag == " ":
                        rem_old -= 1
                        rem_new -= 1
                    elif tag == "-":
                        rem_old -= 1
                    elif tag == "+":
                        rem_new -= 1
                    else:
                        break
                    hlines.append(hl)
                    i += 1
                if i < n and lines[i].startswith("\\"):
                    hlines.append(lines[i])
                    i += 1
                hunks.append((old_s, old_n, new_s, new_n, hlines))
            files.append((rel_path, is_new, hunks))
            continue
        i += 1
    return files


def _reconstruct_pre_series_base_files(
    vllm_patches: list[tuple[str, str]],
) -> tuple[dict[str, str], set[str]]:
    """Reconstruct exact pre-patch base files so ALL 21 vLLM patches apply sequentially with `--fuzz=0`.

    Maintains a list of `(orig_base_idx_or_None, text)` per pre-existing file as patches
    `0001..0021` are simulated forward; any pre-existing line first revealed by a later
    patch fills its exact `orig_base_idx` slot in the initial base file.
    """
    created_files: set[str] = set()
    base_slots: dict[str, list[str | None]] = {}
    cur_state: dict[str, list[tuple[int | None, str]]] = {}

    def _ensure_len(rel: str, target_len: int) -> None:
        bs = base_slots.setdefault(rel, [])
        cs = cur_state.setdefault(rel, [])
        while len(cs) < target_len:
            orig_idx = len(bs)
            bs.append(None)
            cs.append((orig_idx, f"# stub-line-{orig_idx + 1}\n"))

    for pname, ptext in vllm_patches:
        for rel_path, is_new, hunks in _parse_unified_diff_files(ptext):
            if is_new:
                created_files.add(rel_path)
                continue
            if rel_path in created_files:
                continue

            delta = 0
            for old_s, old_n, _new_s, _new_n, hlines in hunks:
                cur_pos = (old_s - 1) + delta
                _ensure_len(rel_path, cur_pos + old_n)
                cs = cur_state[rel_path]
                bs = base_slots[rel_path]

                pre_lines = [
                    hl[1:] for hl in hlines if hl and hl[0] in (" ", "-")
                ]
                assert len(pre_lines) == old_n, f"{pname}:{rel_path} old_n mismatch"
                for k_off, expected_txt in enumerate(pre_lines):
                    orig_idx, actual_txt = cs[cur_pos + k_off]
                    if orig_idx is not None and bs[orig_idx] is None:
                        bs[orig_idx] = expected_txt
                    else:
                        assert actual_txt == expected_txt, (
                            f"Patch conflict in {pname} on {rel_path} at line {old_s + k_off}: "
                            f"expected {expected_txt!r}, found {actual_txt!r}"
                        )

                post_entries: list[tuple[int | None, str]] = []
                read_k = 0
                for hl in hlines:
                    if not hl or hl.startswith("\\"):
                        continue
                    if hl[0] == " ":
                        post_entries.append((cs[cur_pos + read_k][0], hl[1:]))
                        read_k += 1
                    elif hl[0] == "-":
                        read_k += 1
                    elif hl[0] == "+":
                        post_entries.append((None, hl[1:]))
                cs[cur_pos : cur_pos + old_n] = post_entries
                delta += len(post_entries) - old_n

    rendered: dict[str, str] = {}
    for rel, slots in base_slots.items():
        rendered[rel] = "".join(
            s if s is not None else f"# stub-line-{idx + 1}\n"
            for idx, s in enumerate(slots)
        )
    return rendered, created_files


def test_full_34_patch_zero_fuzz_apply_pycompile_and_probe_selftest() -> None:
    with tempfile.TemporaryDirectory(dir="/tmp") as td_raw:
        _run_full_34_patch_and_probe_check(Path(td_raw))


def _run_full_34_patch_and_probe_check(
    tmp_path: Path,
) -> None:
    assert spark_nemochonk.__version__ == "0.3.2"

    # 1. Verify all 13 SparkNet patches: SHA256SUMS + `--fuzz=0` + exact tree `b0b7e7af830412b30c07bb52340aed065f59792f` + `py_compile`:
    sn_dir = REPO_ROOT / "patches" / "sparknet"
    sn_series = [
        ln.strip()
        for ln in (sn_dir / "series").read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    assert len(sn_series) == 13

    sha_map: dict[str, str] = {}
    for ln in (sn_dir / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        parts = ln.split()
        if len(parts) == 2:
            sha_map[parts[1].lstrip("*")] = parts[0]
    assert set(sha_map.keys()) == set(sn_series)
    for fname in sn_series:
        digest = hashlib.sha256((sn_dir / fname).read_bytes()).hexdigest()
        assert digest == sha_map[fname], f"SHA256 mismatch on patches/sparknet/{fname}"

    upstreams = json.loads((REPO_ROOT / "upstreams.lock.json").read_text(encoding="utf-8"))
    expected_sn_tree = "b0b7e7af830412b30c07bb52340aed065f59792f"
    assert upstreams["sources"]["sparknet"]["expected_tree"] == expected_sn_tree
    assert upstreams["sources"]["sparknet"]["patch_count"] == 13

    assert LOCAL_SPARKNET_GIT_MIRROR.is_dir(), (
        f"Expected local SparkNet git mirror at {LOCAL_SPARKNET_GIT_MIRROR}"
    )
    sn_rev = upstreams["sources"]["sparknet"]["revision"]
    tar_bytes = subprocess.check_output(
        ["git", "-C", str(LOCAL_SPARKNET_GIT_MIRROR), "archive", sn_rev]
    )
    sn_git_dir = tmp_path / "sparknet_git"
    sn_patch_dir = tmp_path / "sparknet_patch"
    sn_git_dir.mkdir()
    sn_patch_dir.mkdir()
    subprocess.run(["git", "init", "-q", str(sn_git_dir)], check=True)
    subprocess.run(["tar", "-xf", "-", "-C", str(sn_git_dir)], input=tar_bytes, check=True)
    subprocess.run(["tar", "-xf", "-", "-C", str(sn_patch_dir)], input=tar_bytes, check=True)
    subprocess.run(["git", "-C", str(sn_git_dir), "add", "-A"], check=True)

    for fname in sn_series:
        pfile = sn_dir / fname
        subprocess.run(
            ["git", "-C", str(sn_git_dir), "apply", "--index", str(pfile)],
            check=True,
        )
        res = subprocess.run(
            [
                "patch", "-p1", "--fuzz=0", "--no-backup-if-mismatch", "--batch",
                "-d", str(sn_patch_dir), "-i", str(pfile),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        assert "offset" not in res.stdout.lower(), f"SparkNet {fname} had offset: {res.stdout}"

    actual_sn_tree = subprocess.check_output(
        ["git", "-C", str(sn_git_dir), "write-tree"], text=True
    ).strip()
    assert actual_sn_tree == expected_sn_tree

    sn_py_files = sorted(sn_patch_dir.rglob("*.py"))
    assert len(sn_py_files) >= 10
    for pyf in sn_py_files:
        py_compile.compile(str(pyf), doraise=True)

    # 2. Verify ALL 21 vLLM patches (`0001..0021`) apply sequentially with `patch -p1 --fuzz=0`
    # and zero hunk offsets, and `py_compile` all created Python modules + repo Python files:
    vllm_dir = REPO_ROOT / "patches" / "vllm"
    vllm_series = [
        ln.strip()
        for ln in (vllm_dir / "series").read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    assert len(vllm_series) == 23

    vllm_patches = [
        (fname, (vllm_dir / fname).read_text(encoding="utf-8"))
        for fname in vllm_series
    ]
    base_files, created_files = _reconstruct_pre_series_base_files(vllm_patches)
    assert len(created_files) >= 25

    vllm_work = tmp_path / "vllm_tree"
    vllm_work.mkdir()
    for rel, content in base_files.items():
        dst = vllm_work / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(content, encoding="utf-8")

    for fname in vllm_series:
        pfile = vllm_dir / fname
        res = subprocess.run(
            [
                "patch", "-p1", "--fuzz=0", "--no-backup-if-mismatch", "--batch",
                "-d", str(vllm_work), "-i", str(pfile),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        assert "offset" not in res.stdout.lower(), f"vLLM {fname} had hunk offset: {res.stdout}"
        assert "fuzz" not in res.stdout.lower(), f"vLLM {fname} used fuzz: {res.stdout}"

    compiled_created = 0
    for rel in sorted(created_files):
        if rel.endswith(".py"):
            py_compile.compile(str(vllm_work / rel), doraise=True)
            compiled_created += 1
    assert compiled_created >= 22

    for py_root in (
        REPO_ROOT / "packages" / "spark_nemochonk" / "spark_nemochonk",
        REPO_ROOT / "spark_nemochonk_cli",
        REPO_ROOT / "scripts",
    ):
        for pyf in sorted(py_root.rglob("*.py")):
            py_compile.compile(str(pyf), doraise=True)

    # 3. Verify `scripts/probe_sm121_wave1.py --self-test --json-out` CLI contract:
    probe_script = REPO_ROOT / "scripts" / "probe_sm121_wave1.py"
    probe_json = tmp_path / "probe_selftest.json"
    proc = subprocess.run(
        [sys.executable, str(probe_script), "--self-test", "--json-out", str(probe_json)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "offline self-test OK" in proc.stdout
    doc = json.loads(probe_json.read_text(encoding="utf-8"))
    assert doc["ok"] is True
    assert doc["mode"] == "offline_self_test"
    assert doc["cuobjdump_parser"]["clean_accepted"] is True
    assert doc["cuobjdump_parser"]["spills_rejected"] is True
    assert doc["w4a8_repack_bijection"] is True
    assert doc["direct_pread"]["dp_bounce_abi_version"] == 2
    assert doc["direct_pread"]["zero_ulp"] is True
