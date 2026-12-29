# SPDX-License-Identifier: Apache-2.0
"""Offline bit-exact (`0-ULP`) verification suite for Candidate-5:
1. TP-Shard-Only `O_DIRECT` + `io_uring` / multi-thread registered `mlock` bounce-ring loader
   (`spark_nemochonk.direct_io.DirectShardSession` + `csrc/direct_pread.c` + `tp_padding.py`),
   modeled on Christopher Owen's `christopherowen/spark-ds41f` `direct_io` (`408d19a23`, `29250b971`).
2. Pinned-KV dummy `profile_run()` bypass (`VLLM_NEMOCHONK_SKIP_PINNED_KV_PROFILE="1"`),
   modeled on Christopher Owen's `7deaa6a65`.
3. Pre-start Hugetlb `nr_hugepages = 0` / `HugePages_Total == 0` guard (`e8097166a`) and
   repo-wide AST guard against `safe_open(..., device="cuda")` / uncloned mapped-safetensors
   GPU copies (`9363b8a81`).
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import io
import json
import math
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from typing import Any
from unittest import mock

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
PKG_SRC = ROOT / "packages" / "spark_nemochonk"
if str(PKG_SRC) not in sys.path:
    sys.path.insert(0, str(PKG_SRC))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from spark_nemochonk.direct_io import (  # noqa: E402
    DirectShardSession,
    direct_safetensors_weights_iterator,
    install_kv_profile_empty_cache_hook,
    load_direct_pread_lib,
)
from spark_nemochonk.tp_padding import (  # noqa: E402
    UE8M0_UNIT_SCALE,
    apply_tp_padding_to_text_config,
    apply_tp_padding_to_vision_config,
    compute_tp_geometry,
    compute_vit_tp_geometry,
    pad_and_permute_nemochonk_vision_weight,
    pad_and_permute_nemochonk_weight,
)
from spark_nemochonk_cli import cluster as spark_cluster  # noqa: E402
from spark_nemochonk_cli.doctor import hugepage_reservation_problems  # noqa: E402


def _write_safetensors_file(path: Path, tensors: dict[str, torch.Tensor]) -> None:
    """Serialize CPU tensors into standard `.safetensors` format."""
    dt_names: dict[torch.dtype, str] = {
        torch.bfloat16: "BF16",
        torch.float16: "F16",
        torch.float32: "F32",
        torch.uint8: "U8",
        torch.int8: "I8",
        torch.int32: "I32",
    }
    if hasattr(torch, "float8_e8m0fnu"):
        dt_names[torch.float8_e8m0fnu] = "F8_E8M0"

    header: dict[str, object] = {}
    blobs: list[bytes] = []
    offset = 0
    for name, t in tensors.items():
        c = t.detach().cpu().contiguous()
        raw = bytes(c.view(torch.uint8).numpy().tobytes())
        header[name] = {
            "dtype": dt_names[c.dtype],
            "shape": list(c.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        blobs.append(raw)
        offset += len(raw)

    hdr_json = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_json) % 8)) % 8
    hdr_padded = hdr_json + (b" " * pad)
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_padded)))
        f.write(hdr_padded)
        for b in blobs:
            f.write(b)


def _raw_bytes(t: torch.Tensor) -> torch.Tensor:
    return t.detach().cpu().contiguous().view(torch.uint8)


def _assert_zero_ulp_equal(actual: torch.Tensor, expected: torch.Tensor, label: str) -> None:
    assert actual.dtype == expected.dtype, f"{label}: dtype {actual.dtype} != {expected.dtype}"
    assert tuple(actual.shape) == tuple(expected.shape), (
        f"{label}: shape {tuple(actual.shape)} != {tuple(expected.shape)}"
    )
    a_bytes = _raw_bytes(actual)
    e_bytes = _raw_bytes(expected)
    assert torch.equal(a_bytes, e_bytes), (
        f"{label}: >=1 ULP byte mismatch! max byte diff="
        f"{int((a_bytes.to(torch.int16) - e_bytes.to(torch.int16)).abs().max().item())}"
    )


# ---------------------------------------------------------------------------
# 1. C11 Bounce-Ring ABI & `mlock`-before-`cudaHostRegister` Contract (`29250b971`)
# ---------------------------------------------------------------------------


def test_csrc_bounce_ring_abi_and_mlock_before_cuda_host_register() -> None:
    lib = load_direct_pread_lib()
    assert lib is not None, "Expected csrc/direct_pread.c to compile and load via ctypes"
    assert lib.dp_abi_version() == 1
    assert lib.dp_bounce_abi_version() == 2

    raw_c = (PKG_SRC / "spark_nemochonk" / "csrc" / "direct_pread.c").read_text(
        encoding="utf-8"
    )
    # Strip C comments so regexes inspect executable C statements only:
    c_source = re.sub(r"/\*.*?\*/", "", raw_c, flags=re.S)
    reg_positions = [m.start() for m in re.finditer(r"fn_register\s*\(", c_source)]
    unreg_positions = [m.start() for m in re.finditer(r"fn_unregister\s*\(", c_source)]
    mlock_positions = [m.start() for m in re.finditer(r"\bmlock\s*\(", c_source)]
    munlock_positions = [m.start() for m in re.finditer(r"\bmunlock\s*\(", c_source)]

    assert len(reg_positions) >= 2
    assert len(mlock_positions) >= 2
    assert len(unreg_positions) >= 2
    assert len(munlock_positions) >= 2

    # Every cudaHostRegister call must appear immediately after an mlock check in the same block,
    # and every munlock must appear after cudaHostUnregister (`spark-ds41f` 29250b971).
    for reg_pos in reg_positions:
        window = c_source[max(0, reg_pos - 400) : reg_pos]
        assert "mlock(" in window or "mem_locked" in window, (
            "cudaHostRegister called without prior mlock guard!"
        )
    for munlock_pos in munlock_positions:
        window = c_source[max(0, munlock_pos - 350) : munlock_pos]
        assert "fn_unregister" in window, (
            "munlock called without prior cudaHostUnregister!"
        )

    with DirectShardSession(device="cpu", io_threads=4) as session:
        st = session.stats()
        assert st["ring_bytes"] == 16 * 1024 * 1024
        assert st["io_backend"] in ("io_uring", "c_pread_ring")


# ---------------------------------------------------------------------------
# 2. Comprehensive Multi-File `.safetensors` 0-ULP Proof Across TP=3, TP=4, TP=5
# ---------------------------------------------------------------------------


def _synthetic_configs() -> tuple[SimpleNamespace, SimpleNamespace]:
    """Build NemoChonk-faithful text + Pixtral vision configs covering all water-filling rotations.

    Uses exact NemoChonk head counts (`gdp=40`, `dsa=32`, `kv=1`, `vit=16`), exact MoE & MLP
    intermediate widths (`7168` and `22528`), and exact `262,144` Tekken vocabulary size!
    """
    # Hybrid pattern with 4 GDP ('M'), 3 DSA ('*'), 3 MoE ('E'), 2 Dense MLP ('-'), plus MTP:
    # Block 0: ('M', '-') -> GDP 0 + MLP 0
    # Block 1: ('M', 'E') -> GDP 1 + MoE 1
    # Block 2: ('*', 'E') -> DSA 2 + MoE 2
    # Block 3: ('M', 'E') -> GDP 3 + MoE 3
    # Block 4: ('*', '-') -> DSA 4 + MLP 4
    # Block 5: ('*', 'E') -> DSA 5 + MoE 5
    # Block 6: ('M', None) -> GDP 6
    # Block 7 (MTP): DSA 7 + MoE 7
    pattern = "M-ME*EME*-*EM"
    text_cfg = SimpleNamespace(
        model_type="mistral_large5",
        hidden_size=384,
        hybrid_layer_pattern=pattern,
        linear_num_key_heads=40,
        linear_num_value_heads=40,
        linear_key_head_dim=32,
        linear_value_head_dim=16,
        linear_num_householder=3,
        num_attention_heads=32,
        num_key_value_heads=1,
        head_dim=64,
        moe_intermediate_size=7168,
        intermediate_size=22528,
        expert_latent_dim=384,
        vocab_size=262144,
        index_n_heads=8,
        index_head_dim=128,
    )
    vision_cfg = SimpleNamespace(
        hidden_size=512,
        num_attention_heads=16,
        head_dim=32,
        intermediate_size=6144,
        num_hidden_layers=5,
    )
    return text_cfg, vision_cfg


def _build_synthetic_nemochonk_shards(tmpdir: Path) -> list[Path]:
    """Write 4 `.safetensors` shards covering EVERY NemoChonk tensor category."""
    g = torch.Generator().manual_seed(20261229)

    def bf16(shape: tuple[int, ...]) -> torch.Tensor:
        return (torch.randn(shape, generator=g, dtype=torch.float32) * 0.1).to(torch.bfloat16)

    def f32(shape: tuple[int, ...]) -> torch.Tensor:
        return torch.randn(shape, generator=g, dtype=torch.float32) * 0.05

    def u8_fp4(shape: tuple[int, ...]) -> torch.Tensor:
        return torch.randint(0, 256, shape, generator=g, dtype=torch.uint8)

    def u8_scale(shape: tuple[int, ...]) -> torch.Tensor:
        # Valid UE8M0 exponents strictly inside [118, 134] (distinct from 0 and 255; includes non-127):
        return torch.randint(118, 135, shape, generator=g, dtype=torch.uint8)

    H = 384
    LAT = 384  # divisible by 3 (128/rank) and 4 (96/rank), not divisible by 5 (replicated on TP=5)
    K_PACK = LAT // 2  # 192
    K_SCALE = LAT // 32  # 12
    N_MOE = 7168
    N_MLP = 22528
    E_STACKED = 8

    # Shard 1: Exact 262,144-row Tekken vocab embeddings/lm_head, global norms, GDP blocks 0 & 1
    # (testing BOTH separate Mistral projections AND fused multi-section `wqkv_gate`/`w_decay_beta`/`conv1d`!).
    s1_tensors: dict[str, torch.Tensor] = {
        "tok_embeddings.weight": bf16((262144, 64)),
        "output.weight": bf16((262144, 64)),
        "norm.weight": bf16((H,)),
        "wide_residual_readout.read_logit": bf16((3,)),
        # Block 0: GDP (separate wq/wk/wv/wo_gate/w_decay/w_beta/conv1d) + Dense MLP 0 (separate w1/w2):
        "model.layers.0.input_layernorm.weight": bf16((H,)),
        "model.layers.0.attention_wide_residual.read_logit": bf16((3,)),
        "model.layers.0.self_attn.wq.weight": bf16((40 * 32, H)),
        "model.layers.0.self_attn.wk.weight": bf16((40 * 3 * 32, H)),
        "model.layers.0.self_attn.wv.weight": bf16((40 * 3 * 16, H)),
        "model.layers.0.self_attn.wo_gate.weight": bf16((40 * 16, H)),
        "model.layers.0.self_attn.w_decay.weight": bf16((40, H)),
        "model.layers.0.self_attn.w_beta.weight": bf16((40 * 3, H)),
        "model.layers.0.self_attn.q_conv1d.weight": bf16((40 * 32, 4)),
        "model.layers.0.self_attn.k_conv1d.weight": bf16((40 * 3 * 32, 4)),
        "model.layers.0.self_attn.v_conv1d.weight": bf16((40 * 3 * 16, 4)),
        "model.layers.0.self_attn.A_log": bf16((40,)),  # BF16 on disk -> FP32 param!
        "model.layers.0.self_attn.dt_bias": bf16((40,)),  # BF16 on disk -> FP32 param!
        "model.layers.0.self_attn.o_norm.weight": bf16((40 * 16,)),
        "model.layers.0.self_attn.o_proj.weight": bf16((H, 40 * 16)),
        "model.layers.0.mlp.w1.weight": bf16((N_MLP, H)),
        "model.layers.0.mlp.w2.weight": bf16((H, N_MLP)),
        # Block 1: GDP (already-fused multi-section `wqkv_gate`, `w_decay_beta`, `conv1d`!) + 2D per-expert MoE:
        "model.layers.1.self_attn.wqkv_gate.weight": bf16((40 * (32 + 96 + 48 + 16), H)),
        "model.layers.1.self_attn.w_decay_beta.weight": bf16((40 * (1 + 3), H)),
        "model.layers.1.self_attn.conv1d.weight": bf16((40 * (32 + 96 + 48), 4)),
        "model.layers.1.self_attn.A_log": bf16((40,)),
        "model.layers.1.self_attn.dt_bias": bf16((40,)),
        "model.layers.1.self_attn.o_norm.weight": bf16((40 * 16,)),
        "model.layers.1.self_attn.o_proj.weight": bf16((H, 40 * 16)),
        "model.layers.1.mlp.gate.weight": bf16((64, H)),
        "model.layers.1.mlp.router_biases": f32((64,)),
        "model.layers.1.mlp.routed_expert_down_proj.weight": bf16((LAT, H)),
        "model.layers.1.mlp.routed_expert_norm.weight": bf16((LAT,)),
        "model.layers.1.mlp.routed_expert_up_proj.weight": bf16((H, LAT)),
        "model.layers.1.mlp.shared_experts.w1.weight": bf16((N_MOE, H)),
        "model.layers.1.mlp.shared_experts.w2.weight": bf16((H, N_MOE)),
    }
    for e_id in range(2):
        s1_tensors[f"model.layers.1.mlp.experts.{e_id}.w1.weight"] = u8_fp4((N_MOE, K_PACK))
        s1_tensors[f"model.layers.1.mlp.experts.{e_id}.w1.weight_scale"] = u8_scale((N_MOE, K_SCALE))
        s1_tensors[f"model.layers.1.mlp.experts.{e_id}.w2.weight"] = u8_fp4((LAT, N_MOE // 2))
        s1_tensors[f"model.layers.1.mlp.experts.{e_id}.w2.weight_scale"] = u8_scale((LAT, N_MOE // 32))

    # Shard 2: DSA blocks 2, 4, 5 (both separate wq/wk/wv and fused `qkv_proj`), GDP block 3,
    # 3D `[E, N, K]` stacked `B12xExperts` MXFP4 weights & UE8M0 scales across blocks 2, 3, 5
    # (guaranteeing light-shard rotation across ranks 0, 1, 2!), and fused MLP `gate_up_proj`:
    s2_tensors: dict[str, torch.Tensor] = {
        # Block 2: DSA (separate wq/wk/wv + indexer) + 3D stacked MXFP4 experts (uint8 scales):
        "model.layers.2.self_attn.wq.weight": bf16((32 * 64, H)),
        "model.layers.2.self_attn.wk.weight": bf16((64, H)),
        "model.layers.2.self_attn.wv.weight": bf16((64, H)),
        "model.layers.2.self_attn.o_proj.weight": bf16((H, 32 * 64)),
        "model.layers.2.self_attn.indexer.q_input_norm.weight": bf16((H,)),  # BF16 -> FP32 LayerNorm!
        "model.layers.2.self_attn.indexer.q_input_norm.bias": bf16((H,)),
        "model.layers.2.self_attn.indexer.wq_b.weight": bf16((8 * 128, H)),
        "model.layers.2.self_attn.indexer.wk.weight": bf16((128, H)),
        "model.layers.2.self_attn.indexer.weights_proj.weight": bf16((8, H)),
        "model.layers.2.self_attn.indexer.k_norm.weight": bf16((128,)),
        "model.layers.2.self_attn.indexer.k_norm.bias": bf16((128,)),
        "model.layers.2.mlp.experts.w13_weight": u8_fp4((E_STACKED, N_MOE, K_PACK)),
        "model.layers.2.mlp.experts.w13_weight_scale": u8_scale((E_STACKED, N_MOE, K_SCALE)),
        "model.layers.2.mlp.experts.w2_weight": u8_fp4((E_STACKED, LAT, N_MOE // 2)),
        "model.layers.2.mlp.experts.w2_weight_scale": u8_scale((E_STACKED, LAT, N_MOE // 32)),
        # Block 3: GDP + 3D stacked MXFP4 experts (loaded into float8_e8m0fnu scale params when available!):
        "model.layers.3.self_attn.wqkv_gate.weight": bf16((40 * (32 + 96 + 48 + 16), H)),
        "model.layers.3.self_attn.o_proj.weight": bf16((H, 40 * 16)),
        "model.layers.3.mlp.shared_experts.gate_up_proj.weight": bf16((2 * N_MOE, H)),
        "model.layers.3.mlp.shared_experts.w2.weight": bf16((H, N_MOE)),
        "model.layers.3.mlp.experts.w13_weight": u8_fp4((E_STACKED, N_MOE, K_PACK)),
        "model.layers.3.mlp.experts.w13_weight_scale": u8_scale((E_STACKED, N_MOE, K_SCALE)),
        "model.layers.3.mlp.experts.w2_weight": u8_fp4((E_STACKED, LAT, N_MOE // 2)),
        "model.layers.3.mlp.experts.w2_weight_scale": u8_scale((E_STACKED, LAT, N_MOE // 32)),
        # Block 4: DSA (already-fused multi-section `qkv_proj`!) + Dense MLP (fused `gate_up_proj`):
        "model.layers.4.self_attn.qkv_proj.weight": bf16((32 * 64 + 64 + 64, H)),
        "model.layers.4.self_attn.o_proj.weight": bf16((H, 32 * 64)),
        "model.layers.4.mlp.gate_up_proj.weight": bf16((2 * N_MLP, H)),
        "model.layers.4.mlp.w2.weight": bf16((H, N_MLP)),
        # Block 5: DSA (fused `qkv_proj`) + 3D stacked MXFP4 experts (3rd MoE rotation!):
        "model.layers.5.self_attn.qkv_proj.weight": bf16((32 * 64 + 64 + 64, H)),
        "model.layers.5.self_attn.o_proj.weight": bf16((H, 32 * 64)),
        "model.layers.5.mlp.experts.w13_weight": u8_fp4((E_STACKED, N_MOE, K_PACK)),
        "model.layers.5.mlp.experts.w13_weight_scale": u8_scale((E_STACKED, N_MOE, K_SCALE)),
        "model.layers.5.mlp.experts.w2_weight": u8_fp4((E_STACKED, LAT, N_MOE // 2)),
        "model.layers.5.mlp.experts.w2_weight_scale": u8_scale((E_STACKED, LAT, N_MOE // 32)),
    }

    # Shard 3: Pixtral ViT weight-sharded layers 0..4 (16->18 on TP=3, 16->16 on TP=4, 16->20 on TP=5
    # where logical shard 4 has 0 active heads and 100% zero padding!), both separate and fused:
    VH = 512
    VI = 6144
    s3_tensors: dict[str, torch.Tensor] = {
        "vision_encoder.patch_conv.weight": bf16((VH, 3, 14, 14)),
        "vision_encoder.ln_pre.weight": bf16((VH,)),
        "patch_merger.merging_layer.weight": bf16((VH, VH * 4)),
        "vision_language_adapter.w_in.weight": bf16((H, VH)),
        "vision_language_adapter.w_out.weight": bf16((H, H)),
        "mm_embeddings.image_tokens_fake_quantizer.scale": f32((1,)),
    }
    for v_idx in range(5):
        pfx = f"vision_encoder.transformer.layers.{v_idx}"
        s3_tensors[f"{pfx}.attention_norm.weight"] = bf16((VH,))
        s3_tensors[f"{pfx}.ffn_norm.weight"] = bf16((VH,))
        if v_idx % 2 == 0:
            s3_tensors[f"{pfx}.attention.wq.weight"] = bf16((VH, VH))
            s3_tensors[f"{pfx}.attention.wk.weight"] = bf16((VH, VH))
            s3_tensors[f"{pfx}.attention.wv.weight"] = bf16((VH, VH))
            s3_tensors[f"{pfx}.feed_forward.w1.weight"] = bf16((VI, VH))
            s3_tensors[f"{pfx}.feed_forward.w3.weight"] = bf16((VI, VH))
        else:
            s3_tensors[f"{pfx}.attention.qkv_proj.weight"] = bf16((3 * VH, VH))
            s3_tensors[f"{pfx}.feed_forward.gate_up_proj.weight"] = bf16((2 * VI, VH))
        s3_tensors[f"{pfx}.attention.wo.weight"] = bf16((VH, VH))
        s3_tensors[f"{pfx}.feed_forward.w2.weight"] = bf16((VH, VI))

    # Shard 4: MTP Drafter-only shard (`mtp_*` tensors, block_idx = 7):
    s4_tensors: dict[str, torch.Tensor] = {
        "mtp_norm.weight": bf16((H,)),
        "mtp_norm_e.weight": bf16((H,)),
        "mtp_norm_h.weight": bf16((H,)),
        "mtp_linear.weight": bf16((H, 2 * H)),
        "mtp_layers.0.attention.qkv_proj.weight": bf16((32 * 64 + 64 + 64, H)),
        "mtp_layers.0.attention.o_proj.weight": bf16((H, 32 * 64)),
        "mtp_layers.0.mlp.experts.w13_weight": u8_fp4((E_STACKED, N_MOE, K_PACK)),
        "mtp_layers.0.mlp.experts.w13_weight_scale": u8_scale((E_STACKED, N_MOE, K_SCALE)),
        "mtp_layers.0.mlp.experts.w2_weight": u8_fp4((E_STACKED, LAT, N_MOE // 2)),
        "mtp_layers.0.mlp.experts.w2_weight_scale": u8_scale((E_STACKED, LAT, N_MOE // 32)),
    }

    paths = [
        tmpdir / f"consolidated-0000{i}-of-00004.safetensors" for i in range(1, 5)
    ]
    for path, d in zip(paths, (s1_tensors, s2_tensors, s3_tensors, s4_tensors)):
        _write_safetensors_file(path, d)
    return paths


def _simulate_vllm_model_load(
    weights_iter: Any,
    *,
    text_cfg: Any,
    vision_cfg: Any,
    tp_size: int,
    tp_rank: int,
    is_mtp: bool,
) -> dict[str, torch.Tensor]:
    """Route `(name, tensor)` through exact vLLM `weight_loader` slicing semantics for `(tp_size, tp_rank)`."""
    geom = compute_tp_geometry(text_cfg, tp_size)
    _, pad_vh, v_hdim, _, pad_vi, _ = compute_vit_tp_geometry(vision_cfg, tp_size)
    vocab_pad_mult = math.lcm(64, tp_size)
    padded_vocab = ((int(text_cfg.vocab_size) + vocab_pad_mult - 1) // vocab_pad_mult) * vocab_pad_mult
    vocab_shard = padded_vocab // tp_size
    e8m0_dtype = getattr(torch, "float8_e8m0fnu", torch.uint8)

    params: dict[str, torch.Tensor] = {}

    def _alloc(key: str, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        if key not in params:
            t = torch.empty(shape, dtype=dtype)
            t.view(torch.uint8).fill_(0xA5)  # Poison pre-load memory to catch unwritten padding!
            params[key] = t
        return params[key]

    for raw_name, tensor in weights_iter:
        if is_mtp:
            if not raw_name.startswith("mtp_"):
                continue
            if raw_name == "mtp_linear.weight":
                mapped_name = "model.eagle_linear.weight"
            elif raw_name.startswith("mtp_layers.0."):
                mapped_name = "model.layers.7." + raw_name.removeprefix("mtp_layers.0.")
            else:
                mapped_name = "model." + raw_name.removeprefix("mtp_")
        else:
            if raw_name.startswith("mtp_") or "image_tokens_fake_quantizer" in raw_name:
                continue
            mapped_name = raw_name

        # 1. Vision tower tensors:
        if mapped_name.startswith("vision_encoder."):
            tensor = pad_and_permute_nemochonk_vision_weight(
                mapped_name,
                tensor,
                vision_cfg,
                tp_size=tp_size,
                hybrid_layer_pattern=geom.hybrid_layer_pattern,
            )
            if ".attention." in mapped_name or ".feed_forward." in mapped_name:
                parts = mapped_name.split(".")
                l_idx = parts[3]
                kind = parts[4]
                proj = parts[5]
                pfx = f"vision_encoder.transformer.layers.{l_idx}.{kind}"
                if kind == "attention" and proj in ("wq", "wk", "wv"):
                    sec_idx = {"wq": 0, "wk": 1, "wv": 2}[proj]
                    sec_shard = (pad_vh * v_hdim) // tp_size
                    dst = _alloc(f"{pfx}.qkv_proj.weight", (3 * sec_shard, vision_cfg.hidden_size), torch.bfloat16)
                    src_slice = tensor.narrow(0, tp_rank * sec_shard, sec_shard)
                    dst.narrow(0, sec_idx * sec_shard, sec_shard).copy_(src_slice)
                elif kind == "attention" and proj == "qkv_proj":
                    sec_full = pad_vh * v_hdim
                    sec_shard = sec_full // tp_size
                    dst = _alloc(f"{pfx}.qkv_proj.weight", (3 * sec_shard, vision_cfg.hidden_size), torch.bfloat16)
                    for s_i in range(3):
                        sec_t = tensor.narrow(0, s_i * sec_full + tp_rank * sec_shard, sec_shard)
                        dst.narrow(0, s_i * sec_shard, sec_shard).copy_(sec_t)
                elif kind == "attention" and proj == "wo":
                    in_shard = (pad_vh * v_hdim) // tp_size
                    dst = _alloc(f"{pfx}.wo.weight", (vision_cfg.hidden_size, in_shard), torch.bfloat16)
                    dst.copy_(tensor.narrow(1, tp_rank * in_shard, in_shard))
                elif kind == "feed_forward" and proj in ("w1", "w3"):
                    sec_idx = 0 if proj == "w1" else 1
                    sec_shard = pad_vi // tp_size
                    dst = _alloc(f"{pfx}.gate_up_proj.weight", (2 * sec_shard, vision_cfg.hidden_size), torch.bfloat16)
                    dst.narrow(0, sec_idx * sec_shard, sec_shard).copy_(
                        tensor.narrow(0, tp_rank * sec_shard, sec_shard)
                    )
                elif kind == "feed_forward" and proj == "gate_up_proj":
                    sec_shard = pad_vi // tp_size
                    dst = _alloc(f"{pfx}.gate_up_proj.weight", (2 * sec_shard, vision_cfg.hidden_size), torch.bfloat16)
                    for s_i in range(2):
                        sec_t = tensor.narrow(0, s_i * pad_vi + tp_rank * sec_shard, sec_shard)
                        dst.narrow(0, s_i * sec_shard, sec_shard).copy_(sec_t)
                elif kind == "feed_forward" and proj == "w2":
                    in_shard = pad_vi // tp_size
                    dst = _alloc(f"{pfx}.w2.weight", (vision_cfg.hidden_size, in_shard), torch.bfloat16)
                    dst.copy_(tensor.narrow(1, tp_rank * in_shard, in_shard))
                continue

            # Replicated vision conv / ln_pre:
            dst = _alloc(mapped_name, tuple(int(d) for d in tensor.shape), tensor.dtype)
            dst.copy_(tensor)
            continue

        # 2. VocabParallelEmbedding / ParallelLMHead (`262,144 -> padded_vocab`):
        if mapped_name in ("tok_embeddings.weight", "output.weight"):
            dst = _alloc(mapped_name, (vocab_shard, int(tensor.shape[1])), torch.bfloat16)
            start = tp_rank * vocab_shard
            valid = max(0, min(int(tensor.shape[0]) - start, vocab_shard))
            if valid > 0:
                dst.narrow(0, 0, valid).copy_(tensor.narrow(0, start, valid))
            if valid < vocab_shard:
                dst.narrow(0, valid, vocab_shard - valid).fill_(0)
            continue

        # 3. Language trunk & MTP tensors (`pad_and_permute_nemochonk_weight`):
        tensor = pad_and_permute_nemochonk_weight(
            mapped_name, tensor, text_cfg, tp_size=tp_size
        )

        if mapped_name == "model.eagle_linear.weight":
            shard_in = geom.padded_eagle_input // tp_size
            dst = _alloc(mapped_name, (geom.hidden_size, shard_in), torch.bfloat16)
            dst.copy_(tensor.narrow(1, tp_rank * shard_in, shard_in))
            continue

        # Separate GDP stacked into MergedColumnParallelLinear (`wqkv_gate`, `w_decay_beta`, `conv1d`):
        if ".self_attn." in mapped_name:
            l_pfx, _, sub = mapped_name.partition(".self_attn.")
            q_f = geom.padded_gdp_heads * geom.gdp_k_dim
            k_f = geom.padded_gdp_heads * geom.gdp_householder * geom.gdp_k_dim
            v_f = geom.padded_gdp_heads * geom.gdp_householder * geom.gdp_v_dim
            g_f = geom.padded_gdp_heads * geom.gdp_v_dim
            dsa_q_f = geom.padded_dsa_heads * geom.dsa_head_dim
            dsa_kv_f = geom.dsa_kv_heads * geom.dsa_head_dim

            if sub in ("wq.weight", "wk.weight", "wv.weight", "wo_gate.weight"):
                # Distinguish GDP vs DSA:
                is_dsa = (
                    (sub == "wq.weight" and int(tensor.shape[0]) == dsa_q_f)
                    or (sub in ("wk.weight", "wv.weight") and int(tensor.shape[0]) == dsa_kv_f)
                )
                if not is_dsa:
                    secs = [q_f, k_f, v_f, g_f]
                    idx = ["wq.weight", "wk.weight", "wv.weight", "wo_gate.weight"].index(sub)
                    tot_shard = sum(s // tp_size for s in secs)
                    dst = _alloc(f"{l_pfx}.self_attn.wqkv_gate.weight", (tot_shard, geom.hidden_size), torch.bfloat16)
                    off = sum(s // tp_size for s in secs[:idx])
                    sz = secs[idx] // tp_size
                    dst.narrow(0, off, sz).copy_(tensor.narrow(0, tp_rank * sz, sz))
                    continue
                else:
                    q_sh = dsa_q_f // tp_size
                    dst = _alloc(f"{l_pfx}.self_attn.qkv_proj.weight", (q_sh + 2 * dsa_kv_f, geom.hidden_size), torch.bfloat16)
                    if sub == "wq.weight":
                        dst.narrow(0, 0, q_sh).copy_(tensor.narrow(0, tp_rank * q_sh, q_sh))
                    elif sub == "wk.weight":
                        dst.narrow(0, q_sh, dsa_kv_f).copy_(tensor)
                    else:
                        dst.narrow(0, q_sh + dsa_kv_f, dsa_kv_f).copy_(tensor)
                    continue

            if sub == "wqkv_gate.weight":
                secs = [q_f, k_f, v_f, g_f]
                dst = _alloc(mapped_name, (sum(secs) // tp_size, geom.hidden_size), torch.bfloat16)
                src_cur = 0
                dst_cur = 0
                for s_full in secs:
                    s_sh = s_full // tp_size
                    dst.narrow(0, dst_cur, s_sh).copy_(tensor.narrow(0, src_cur + tp_rank * s_sh, s_sh))
                    src_cur += s_full
                    dst_cur += s_sh
                continue

            if sub in ("w_decay.weight", "w_beta.weight"):
                secs = [geom.padded_gdp_heads, geom.padded_gdp_heads * geom.gdp_householder]
                idx = 0 if sub == "w_decay.weight" else 1
                dst = _alloc(f"{l_pfx}.self_attn.w_decay_beta.weight", (sum(secs) // tp_size, geom.hidden_size), torch.bfloat16)
                off = sum(s // tp_size for s in secs[:idx])
                sz = secs[idx] // tp_size
                dst.narrow(0, off, sz).copy_(tensor.narrow(0, tp_rank * sz, sz))
                continue

            if sub == "w_decay_beta.weight":
                secs = [geom.padded_gdp_heads, geom.padded_gdp_heads * geom.gdp_householder]
                dst = _alloc(mapped_name, (sum(secs) // tp_size, geom.hidden_size), torch.bfloat16)
                src_cur, dst_cur = 0, 0
                for s_full in secs:
                    s_sh = s_full // tp_size
                    dst.narrow(0, dst_cur, s_sh).copy_(tensor.narrow(0, src_cur + tp_rank * s_sh, s_sh))
                    src_cur += s_full
                    dst_cur += s_sh
                continue

            if sub in ("q_conv1d.weight", "k_conv1d.weight", "v_conv1d.weight"):
                secs = [q_f, k_f, v_f]
                idx = ["q_conv1d.weight", "k_conv1d.weight", "v_conv1d.weight"].index(sub)
                dst = _alloc(f"{l_pfx}.self_attn.conv1d.weight", (sum(secs) // tp_size, 4), torch.bfloat16)
                off = sum(s // tp_size for s in secs[:idx])
                sz = secs[idx] // tp_size
                dst.narrow(0, off, sz).copy_(tensor.narrow(0, tp_rank * sz, sz))
                continue

            if sub == "conv1d.weight":
                secs = [q_f, k_f, v_f]
                dst = _alloc(mapped_name, (sum(secs) // tp_size, 4), torch.bfloat16)
                src_cur, dst_cur = 0, 0
                for s_full in secs:
                    s_sh = s_full // tp_size
                    dst.narrow(0, dst_cur, s_sh).copy_(tensor.narrow(0, src_cur + tp_rank * s_sh, s_sh))
                    src_cur += s_full
                    dst_cur += s_sh
                continue

            if sub == "qkv_proj.weight":
                q_sh = dsa_q_f // tp_size
                dst = _alloc(mapped_name, (q_sh + 2 * dsa_kv_f, geom.hidden_size), torch.bfloat16)
                dst.narrow(0, 0, q_sh).copy_(tensor.narrow(0, tp_rank * q_sh, q_sh))
                dst.narrow(0, q_sh, dsa_kv_f).copy_(tensor.narrow(0, dsa_q_f, dsa_kv_f))
                dst.narrow(0, q_sh + dsa_kv_f, dsa_kv_f).copy_(
                    tensor.narrow(0, dsa_q_f + dsa_kv_f, dsa_kv_f)
                )
                continue

            if sub in ("A_log", "dt_bias"):
                # BF16 on disk -> sharded FP32 destination parameter (`MistralGDPAttention`)!
                sz = geom.padded_gdp_heads // tp_size
                dst = _alloc(mapped_name, (sz,), torch.float32)
                dst.copy_(tensor.narrow(0, tp_rank * sz, sz))
                continue

            if sub == "o_norm.weight":
                sz = g_f // tp_size
                dst = _alloc(mapped_name, (sz,), torch.bfloat16)
                dst.copy_(tensor.narrow(0, tp_rank * sz, sz))
                continue

            if sub == "o_proj.weight":
                sz = int(tensor.shape[1]) // tp_size
                dst = _alloc(mapped_name, (geom.hidden_size, sz), torch.bfloat16)
                dst.copy_(tensor.narrow(1, tp_rank * sz, sz))
                continue

            if sub.startswith("indexer.") and ("q_input_norm." in sub or "k_norm." in sub):
                # BF16 on disk -> replicated FP32 LayerNorm parameter!
                dst = _alloc(mapped_name, tuple(int(d) for d in tensor.shape), torch.float32)
                dst.copy_(tensor)
                continue

        # 4. MLP, Shared Experts, Sharded Latent Up-Proj (`0011`), and 2D / 3D Routed Experts:
        if mapped_name.endswith(".mlp.routed_expert_up_proj.weight"):
            lat = int(tensor.shape[1])
            if tp_size > 1 and lat % tp_size == 0:
                sz = lat // tp_size
                dst = _alloc(mapped_name, (geom.hidden_size, sz), torch.bfloat16)
                dst.copy_(tensor.narrow(1, tp_rank * sz, sz))
            else:
                dst = _alloc(mapped_name, (geom.hidden_size, lat), torch.bfloat16)
                dst.copy_(tensor)
            continue

        if mapped_name.endswith((".mlp.w1.weight", ".mlp.shared_experts.w1.weight")):
            sz = int(tensor.shape[0]) // tp_size
            dst = _alloc(mapped_name, (sz, geom.hidden_size), torch.bfloat16)
            dst.copy_(tensor.narrow(0, tp_rank * sz, sz))
            continue

        if mapped_name.endswith((".mlp.gate_up_proj.weight", ".mlp.shared_experts.gate_up_proj.weight")):
            half = int(tensor.shape[0]) // 2
            sz = half // tp_size
            dst = _alloc(mapped_name, (2 * sz, geom.hidden_size), torch.bfloat16)
            for s_i in range(2):
                dst.narrow(0, s_i * sz, sz).copy_(tensor.narrow(0, s_i * half + tp_rank * sz, sz))
            continue

        if mapped_name.endswith((".mlp.w2.weight", ".mlp.shared_experts.w2.weight")):
            sz = int(tensor.shape[1]) // tp_size
            dst = _alloc(mapped_name, (geom.hidden_size, sz), torch.bfloat16)
            dst.copy_(tensor.narrow(1, tp_rank * sz, sz))
            continue

        exp_2d = re.match(r"^(model\.layers\.\d+\.mlp\.experts)\.(\d+)\.(w1|w2)\.(weight|weight_scale)$", mapped_name)
        if exp_2d is not None:
            e_pfx, e_str, which, kind = exp_2d.groups()
            e_idx = int(e_str)
            if which == "w1":
                sz = int(tensor.shape[0]) // tp_size
                k_col = int(tensor.shape[1])
                p_name = f"{e_pfx}.w13_{kind}"
                dst = _alloc(p_name, (2, sz, k_col), torch.uint8)
                dst[e_idx].copy_(tensor.narrow(0, tp_rank * sz, sz))
            else:
                sz = int(tensor.shape[1]) // tp_size
                lat_rows = int(tensor.shape[0])
                p_name = f"{e_pfx}.w2_{kind}"
                dst = _alloc(p_name, (2, lat_rows, sz), torch.uint8)
                dst[e_idx].copy_(tensor.narrow(1, tp_rank * sz, sz))
            continue

        exp_3d = re.match(
            r"^(model\.layers\.\d+)\.mlp\.experts\.(w13_weight|w13_weight_scale|w2_weight|w2_weight_scale)$",
            mapped_name,
        )
        if exp_3d is not None:
            blk_pfx, leaf = exp_3d.groups()
            # Exercise BOTH `torch.uint8` AND `torch.float8_e8m0fnu` destination dtypes on scales!
            use_e8m0 = leaf.endswith("_scale") and blk_pfx.endswith(".3")
            dst_dt = e8m0_dtype if use_e8m0 else torch.uint8
            view_t = tensor.view(dst_dt) if dst_dt != tensor.dtype else tensor
            if leaf.startswith("w13_"):
                sz = int(view_t.shape[1]) // tp_size
                dst = _alloc(mapped_name, (int(view_t.shape[0]), sz, int(view_t.shape[2])), dst_dt)
                dst.copy_(view_t.narrow(1, tp_rank * sz, sz))
            else:
                sz = int(view_t.shape[2]) // tp_size
                dst = _alloc(mapped_name, (int(view_t.shape[0]), int(view_t.shape[1]), sz), dst_dt)
                dst.copy_(view_t.narrow(2, tp_rank * sz, sz))
            continue

        # 5. Replicated norms, gates, router_biases, wide_residual logits, adapters:
        dst = _alloc(mapped_name, tuple(int(d) for d in tensor.shape), tensor.dtype)
        dst.copy_(tensor)

    return params


@pytest.mark.parametrize("tp_size", [3, 4, 5])
def test_cand5_shard_only_direct_loader_zero_ulp_and_disk_io_reduction(
    tmp_path: Path, tp_size: int
) -> None:
    shard_paths = [str(p) for p in _build_synthetic_nemochonk_shards(tmp_path)]

    target_filter = lambda n: (
        not n.startswith("mtp_") and "image_tokens_fake_quantizer" not in n
    )
    mtp_filter = lambda n: n.startswith("mtp_")

    total_zero_ulp_params = 0
    saw_light_scale_0x7f = False
    saw_tp5_zero_head_vit_shard = False
    rank_phys_reads: list[int] = []
    tot_ckpt_bytes = 0

    for tp_rank in range(tp_size):
        # Fresh configs per run (`apply_tp_padding` mutates in place just like vLLM):
        ref_text_cfg, ref_vision_cfg = _synthetic_configs()
        apply_tp_padding_to_text_config(ref_text_cfg, tp_size)
        apply_tp_padding_to_vision_config(ref_vision_cfg, tp_size)

        cand_text_cfg, cand_vision_cfg = _synthetic_configs()
        apply_tp_padding_to_text_config(cand_text_cfg, tp_size)
        apply_tp_padding_to_vision_config(cand_vision_cfg, tp_size)

        # Reference full-tensor load (`DirectShardSession` NOT active):
        ref_target = _simulate_vllm_model_load(
            direct_safetensors_weights_iterator(shard_paths, tensor_filter=target_filter),
            text_cfg=ref_text_cfg,
            vision_cfg=ref_vision_cfg,
            tp_size=tp_size,
            tp_rank=tp_rank,
            is_mtp=False,
        )
        ref_mtp = _simulate_vllm_model_load(
            direct_safetensors_weights_iterator(shard_paths, tensor_filter=mtp_filter),
            text_cfg=ref_text_cfg,
            vision_cfg=ref_vision_cfg,
            tp_size=tp_size,
            tp_rank=tp_rank,
            is_mtp=True,
        )

        # Candidate-5 TP-shard-only sub-range load (`DirectShardSession` active):
        with DirectShardSession(
            device="cpu", io_threads=4, tensor_filter=target_filter
        ) as sess_target:
            cand_target = _simulate_vllm_model_load(
                direct_safetensors_weights_iterator(shard_paths),
                text_cfg=cand_text_cfg,
                vision_cfg=cand_vision_cfg,
                tp_size=tp_size,
                tp_rank=tp_rank,
                is_mtp=False,
            )
            st_target = sess_target.stats()

        with DirectShardSession(
            device="cpu", io_threads=4, tensor_filter=mtp_filter
        ) as sess_mtp:
            cand_mtp = _simulate_vllm_model_load(
                direct_safetensors_weights_iterator(shard_paths),
                text_cfg=cand_text_cfg,
                vision_cfg=cand_vision_cfg,
                tp_size=tp_size,
                tp_rank=tp_rank,
                is_mtp=True,
            )
            st_mtp = sess_mtp.stats()

        # 1. Zero fallback assertions: 100% of NemoChonk tensor categories routed shard-only!
        assert st_target["fallback_tensors"] == 0, f"TP={tp_size} rank={tp_rank} target had fallbacks: {st_target}"
        assert st_target["fallback_bytes"] == 0
        assert st_mtp["fallback_tensors"] == 0, f"TP={tp_size} rank={tp_rank} mtp had fallbacks: {st_mtp}"
        assert st_mtp["fallback_bytes"] == 0

        # Pre-I/O shard skipping: Target opens only shards 1..3 (3 shards), MTP opens only shard 4 (1 shard)!
        assert st_target["shards_opened"] <= 3
        assert st_mtp["shards_opened"] <= 1

        # 2. 100% Byte-for-Byte (`0-ULP`) Identity on EVERY parameter in Target + ViT + MTP:
        assert set(cand_target.keys()) == set(ref_target.keys())
        assert set(cand_mtp.keys()) == set(ref_mtp.keys())

        for p_name, ref_p in ref_target.items():
            _assert_zero_ulp_equal(
                cand_target[p_name], ref_p, f"TP={tp_size} rank={tp_rank} target:{p_name}"
            )
            total_zero_ulp_params += 1
            if p_name.endswith("_weight_scale") and tp_size in (3, 5):
                raw_u8 = _raw_bytes(cand_target[p_name])
                assert int(raw_u8.min().item()) > 0
                assert int(raw_u8.max().item()) < 255
                # Check light-shard trailing 0x7F UE8M0 padding!
                if p_name.endswith("w13_weight_scale"):
                    tail = raw_u8[:, -256:, :]
                    if torch.all(tail == UE8M0_UNIT_SCALE):
                        saw_light_scale_0x7f = True
            if tp_size == 5 and p_name.endswith("vision_encoder.transformer.layers.4.attention.wo.weight"):
                if torch.all(cand_target[p_name] == 0):
                    saw_tp5_zero_head_vit_shard = True

        for p_name, ref_p in ref_mtp.items():
            _assert_zero_ulp_equal(
                cand_mtp[p_name], ref_p, f"TP={tp_size} rank={tp_rank} mtp:{p_name}"
            )
            total_zero_ulp_params += 1

        # 3. Verify total physical bytes read from disk per rank drops by ~3x on TP=3 (~4x on TP=4, ~5x on TP=5)!
        tot_ckpt = st_target["total_checkpoint_bytes"] + st_mtp["total_checkpoint_bytes"]
        phys_read = st_target["physical_bytes_read"] + st_mtp["physical_bytes_read"]
        pay_bytes = st_target["payload_bytes"] + st_mtp["payload_bytes"]
        tot_ckpt_bytes = tot_ckpt
        rank_phys_reads.append(phys_read)
        # Physical bytes read must equal exact rank payload bytes (+4 shard JSON headers < 32 KiB):
        assert pay_bytes <= phys_read <= pay_bytes + 32768, (
            f"TP={tp_size} rank={tp_rank}: phys_read={phys_read} vs pay_bytes={pay_bytes}"
        )
        reduction = tot_ckpt / max(1, phys_read)
        if tp_size == 3:
            # Heavy uneven-TP ranks hold 2560/7168 (~1/2.80) + replicated norms/adapters (~2%):
            assert 2.75 <= reduction <= 3.35, (
                f"Expected ~3x disk read reduction on TP=3 rank {tp_rank}, got {reduction:.2f}x "
                f"({phys_read} / {tot_ckpt})"
            )
        elif tp_size == 4:
            assert 3.75 <= reduction <= 4.15, (
                f"Expected ~4x disk read reduction on TP=4 rank {tp_rank}, got {reduction:.2f}x "
                f"({phys_read} / {tot_ckpt})"
            )
        elif tp_size == 5:
            assert 4.45 <= reduction <= 5.55, (
                f"Expected ~5x disk read reduction on TP=5 rank {tp_rank}, got {reduction:.2f}x "
                f"({phys_read} / {tot_ckpt})"
            )

    cluster_reduction = (tp_size * tot_ckpt_bytes) / max(1, sum(rank_phys_reads))
    if tp_size == 3:
        assert 2.85 <= cluster_reduction <= 3.05, f"TP=3 cluster_reduction={cluster_reduction:.3f}x"
    elif tp_size == 4:
        assert 3.75 <= cluster_reduction <= 4.05, f"TP=4 cluster_reduction={cluster_reduction:.3f}x"
    elif tp_size == 5:
        assert 4.60 <= cluster_reduction <= 5.05, f"TP=5 cluster_reduction={cluster_reduction:.3f}x"

    assert total_zero_ulp_params >= tp_size * 70
    if tp_size in (3, 5):
        assert saw_light_scale_0x7f, "Expected to verify 0x7F UE8M0 padding on light MoE rank"
    if tp_size == 5:
        assert saw_tp5_zero_head_vit_shard, "Expected TP=5 Pixtral ViT logical shard 4 zero-head pad"


# ---------------------------------------------------------------------------
# 3. Unexpected Custom Shapes, Arithmetic Transforms, & Dirty-Destination Flush
# ---------------------------------------------------------------------------


def test_unexpected_shapes_custom_transforms_and_overlapping_writes_fallback_losslessly(
    tmp_path: Path,
) -> None:
    shard = tmp_path / "custom.safetensors"
    g = torch.Generator().manual_seed(99)
    t_custom = (torch.randn(137, 64, generator=g) * 0.2).to(torch.bfloat16)
    t_arith = (torch.randn(32, 64, generator=g) * 0.2).to(torch.bfloat16)
    t_over1 = torch.arange(64, dtype=torch.int32).reshape(8, 8)
    t_over2 = (torch.arange(64, dtype=torch.int32) + 1000).reshape(8, 8)
    _write_safetensors_file(
        shard,
        {
            "model.layers.0.mlp.w1.weight": t_custom,  # 137 != 22528 (custom shape!)
            "custom.scaled_proj.weight": t_arith,
            "custom.double_write.a": t_over1,
            "custom.double_write.b": t_over2,
        },
    )

    text_cfg, _ = _synthetic_configs()
    apply_tp_padding_to_text_config(text_cfg, 3)

    dst_custom = torch.empty_like(t_custom)
    dst_arith = torch.empty((32, 64), dtype=torch.float32)
    dst_composed = torch.empty_like(t_custom)
    dst_overlap = torch.empty_like(t_over1)

    with DirectShardSession(device="cpu", io_threads=2) as session:
        for name, meta_t in direct_safetensors_weights_iterator([str(shard)]):
            if name == "model.layers.0.mlp.w1.weight":
                # Unexpected shape passes cleanly through `pad_and_permute_nemochonk_weight`:
                routed = pad_and_permute_nemochonk_weight(name, meta_t, text_cfg, 3)
                dst_custom.copy_(routed)
                # Composed loader style: copy queued async read into `dst_composed`, then
                # immediately apply an in-place arithmetic op that reads `dst_composed`!
                dst_composed.copy_(routed)
                dst_composed.mul_(2.0)
            elif name == "custom.scaled_proj.weight":
                # Non-view op on meta tensor triggers automatic CPU materialization fallback!
                transformed = meta_t.to(torch.float32) * 3.5 + 1.0
                dst_arith.copy_(transformed)
            elif name == "custom.double_write.a":
                dst_overlap.copy_(meta_t)
            elif name == "custom.double_write.b":
                # Intentionally overwrite the exact same destination before flush (`-EEXIST` split)!
                dst_overlap.copy_(meta_t)
        st = session.stats()

    assert st["fallback_tensors"] == 1  # Only `custom.scaled_proj.weight` required CPU materialization!
    _assert_zero_ulp_equal(dst_custom, t_custom, "custom_shape_passthrough")
    _assert_zero_ulp_equal(dst_composed, (t_custom * 2.0).to(torch.bfloat16), "dirty_dst_auto_flush")
    _assert_zero_ulp_equal(dst_arith, t_arith.to(torch.float32) * 3.5 + 1.0, "meta_op_fallback")
    _assert_zero_ulp_equal(dst_overlap, t_over2, "overlapping_arrival_order")


# ---------------------------------------------------------------------------
# 4. Target 2: Skip Pinned-KV `profile_run()` (`7deaa6a65`)
# ---------------------------------------------------------------------------


def test_skip_pinned_kv_profile_run_hook_modes(monkeypatch: pytest.MonkeyPatch) -> None:
    import types
    import spark_nemochonk.direct_io as dio

    events: list[str] = []

    class FakeCompilationMode:
        NONE = 0
        VLLM_COMPILE = 3

    class FakeWorker:
        def __init__(
            self,
            kv_bytes: int | None,
            comp_mode: int,
            has_compiled_mod: bool,
        ) -> None:
            self.device = None
            self.cache_config = SimpleNamespace(kv_cache_memory_bytes=kv_bytes)
            self.vllm_config = SimpleNamespace(
                compilation_config=SimpleNamespace(mode=comp_mode)
            )
            self.model_config = SimpleNamespace(multimodal_config="mm_cfg")
            self.parallel_config = SimpleNamespace(_api_process_count=1)
            mod = SimpleNamespace(do_not_compile=not has_compiled_mod)
            fake_model = SimpleNamespace(modules=lambda: [mod])
            self.model_runner = SimpleNamespace(
                get_model=lambda: fake_model,
                get_draft_model=lambda: None,
                _reserve_profile_scratch=lambda: events.append("reserve_scratch"),
            )

        def _reserve_dbo_workspaces(self) -> None:
            events.append("reserve_dbo")

        def determine_available_memory(self) -> int:
            events.append("orig_profile_run")
            return 9261023232

    fake_comp = types.ModuleType("vllm.config.compilation")
    fake_comp.CompilationMode = FakeCompilationMode  # type: ignore[attr-defined]
    fake_cfg_pkg = types.ModuleType("vllm.config")
    fake_cfg_pkg.compilation = fake_comp  # type: ignore[attr-defined]
    fake_gw = types.ModuleType("vllm.v1.worker.gpu_worker")
    fake_gw.Worker = FakeWorker  # type: ignore[attr-defined]
    fake_gw.reserve_mm_ipc_gpu_memory = (  # type: ignore[attr-defined]
        lambda kv_b, mm, api_cnt: (events.append(f"reserve_mm:{api_cnt}"), kv_b - 1024)[1]
    )
    fake_worker_pkg = types.ModuleType("vllm.v1.worker")
    fake_worker_pkg.gpu_worker = fake_gw  # type: ignore[attr-defined]
    fake_v1 = types.ModuleType("vllm.v1")
    fake_v1.worker = fake_worker_pkg  # type: ignore[attr-defined]
    fake_vllm = types.ModuleType("vllm")
    fake_vllm.config = fake_cfg_pkg  # type: ignore[attr-defined]
    fake_vllm.v1 = fake_v1  # type: ignore[attr-defined]

    monkeypatch.setattr(dio, "_KV_PROFILE_HOOK_INSTALLED", False)
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setitem(sys.modules, "vllm.config", fake_cfg_pkg)
    monkeypatch.setitem(sys.modules, "vllm.config.compilation", fake_comp)
    monkeypatch.setitem(sys.modules, "vllm.v1", fake_v1)
    monkeypatch.setitem(sys.modules, "vllm.v1.worker", fake_worker_pkg)
    monkeypatch.setitem(sys.modules, "vllm.v1.worker.gpu_worker", fake_gw)

    assert install_kv_profile_empty_cache_hook() is True

    # Case 1: Pinned KV + CompilationMode.NONE -> skips `orig_profile_run`!
    monkeypatch.setenv("VLLM_NEMOCHONK_SKIP_PINNED_KV_PROFILE", "1")
    events.clear()
    out1 = FakeWorker(9261023232, FakeCompilationMode.NONE, has_compiled_mod=True).determine_available_memory()
    assert out1 == 9261023232 - 1024
    assert "orig_profile_run" not in events
    assert events == ["reserve_scratch", "reserve_dbo", "reserve_mm:1"]

    # Case 2: Pinned KV + VLLM_COMPILE + active compiled submodule -> MUST run `orig_profile_run`!
    events.clear()
    out2 = FakeWorker(
        9261023232, FakeCompilationMode.VLLM_COMPILE, has_compiled_mod=True
    ).determine_available_memory()
    assert out2 == 9261023232
    assert events == ["orig_profile_run"]

    # Case 3: Pinned KV + VLLM_COMPILE + NO compiled submodules (`do_not_compile=True`) -> skips!
    events.clear()
    out3 = FakeWorker(
        9261023232, FakeCompilationMode.VLLM_COMPILE, has_compiled_mod=False
    ).determine_available_memory()
    assert out3 == 9261023232 - 1024
    assert "orig_profile_run" not in events

    # Case 4: Unpinned KV (`None`) -> runs `orig_profile_run`!
    events.clear()
    FakeWorker(None, FakeCompilationMode.NONE, has_compiled_mod=False).determine_available_memory()
    assert events == ["orig_profile_run"]


# ---------------------------------------------------------------------------
# 5. Target 3: `nr_hugepages = 0` Guard (`e8097166a`) & Mapped-File GPU Audit (`9363b8a81`)
# ---------------------------------------------------------------------------


def test_hugepage_reservation_doctor_and_cluster_start_guard() -> None:
    # 1. `doctor.py:hugepage_reservation_problems`:
    assert hugepage_reservation_problems(
        "spark1",
        {"hugepages_total": "0", "nr_hugepages_pools": "", "order_free_mem_worker": "none"},
    ) == ([], [])

    errs_held, warns_held = hugepage_reservation_problems(
        "spark1",
        {"hugepages_total": "210", "nr_hugepages_pools": "2048kB=210,", "order_free_mem_worker": "none"},
    )
    assert len(errs_held) == 1 and "HugePages_Total=210" in errs_held[0]
    assert warns_held == []

    errs_worker, _ = hugepage_reservation_problems(
        "spark2",
        {"hugepages_total": "0", "nr_hugepages_pools": "", "order_free_mem_worker": "active"},
    )
    assert len(errs_worker) == 1 and "--spark-order-free-memory" in errs_worker[0]

    # 2. `cluster.py:command_cluster_start` refuses to proceed when huge pages remain held:
    assert "HugePages_Total" in spark_cluster.PRE_START_HUGEPAGES_GUARD_SNIPPET
    assert "refusing start" in spark_cluster.PRE_START_HUGEPAGES_GUARD_SNIPPET

    seen_scripts: list[tuple[str, str]] = []

    def fake_remote_shell(_nodes: dict, node: dict, script: str) -> subprocess.CompletedProcess[str]:
        seen_scripts.append((node["name"], script))
        # Simulate first worker failing pre-start hugepage release (`HugePages_Total=210` still held):
        return subprocess.CompletedProcess(
            ["ssh", node["name"]],
            1,
            stdout="",
            stderr=f"ERROR: {node['name']}: HugePages_Total=210 still held; refusing start while unified memory is trapped in huge pages\n",
        )

    args = argparse.Namespace(
        cluster_config=None,
        shape="tp3-triangle",
        nodes_config=None,
        apply=True,
        replace=False,
        verbose=False,
    )
    with (
        mock.patch.object(spark_cluster, "remote_shell", side_effect=fake_remote_shell),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        with pytest.raises(SystemExit) as exc_info:
            spark_cluster.command_cluster_start(args)

    assert "HugePages_Total=210 still held" in str(exc_info.value)
    assert len(seen_scripts) == 1  # Aborted on first held node before starting head or peers!
    _, first_script = seen_scripts[0]
    assert first_script.index("HugePages_Total") < first_script.index("docker run")


def _call_name(node: ast.Call) -> str | None:
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return None


def _contains_mmap_read(node: ast.AST, mmap_vars: set[str]) -> bool:
    if isinstance(node, ast.Call):
        name = _call_name(node)
        if name in {"get_tensor", "get_slice"}:
            return True
        if isinstance(node.func, ast.Attribute) and name in {
            "contiguous",
            "view",
            "reshape",
            "narrow",
            "to",
            "float",
            "half",
            "bfloat16",
            "int",
            "long",
        }:
            return _contains_mmap_read(node.func.value, mmap_vars)
    if isinstance(node, ast.Subscript):
        return _contains_mmap_read(node.value, mmap_vars)
    if isinstance(node, ast.Name):
        return node.id in mmap_vars
    return False


def _scan_mapped_safetensors_gpu_copies(source: str, label: str = "<snippet>") -> list[str]:
    """AST guard ported from `christopherowen/spark-ds41f` `9363b8a81`."""
    try:
        tree = ast.parse(source, filename=label)
    except SyntaxError:
        return []

    violations: list[str] = []
    mmap_vars: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and _contains_mmap_read(node.value, mmap_vars):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    mmap_vars.add(target.id)

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = _call_name(node)
        if name == "safe_open":
            device_arg = node.args[2] if len(node.args) >= 3 else None
            for kw in node.keywords:
                if kw.arg == "device":
                    device_arg = kw.value
            if device_arg is not None and not (
                isinstance(device_arg, ast.Constant) and device_arg.value == "cpu"
            ):
                violations.append(
                    f"{label}:{node.lineno}: safe_open device must be 'cpu', got {ast.unparse(device_arg)}"
                )
        elif (
            isinstance(node.func, ast.Attribute)
            and name in {"to", "cuda"}
            and _contains_mmap_read(node.func.value, mmap_vars)
        ):
            moves_device = name == "cuda"
            if name == "to":
                for kw in node.keywords:
                    if kw.arg == "device":
                        moves_device = True
                for arg in node.args:
                    txt = ast.unparse(arg)
                    if not (txt.startswith("torch.") or txt in {"dtype", "out_dtype"}):
                        moves_device = True
            if moves_device:
                violations.append(
                    f"{label}:{node.lineno}: copies mapped safetensors view to device without .clone() first"
                )
    return violations


def test_repository_has_no_mapped_safetensors_gpu_copy_hazards() -> None:
    # Verify detector catches hazardous patterns (`9363b8a81`):
    assert _scan_mapped_safetensors_gpu_copies(
        'with safe_open("a.safetensors", "pt", device="cuda") as f:\n    w = f.get_tensor("w")\n'
    )
    assert _scan_mapped_safetensors_gpu_copies(
        'with safe_open("a.safetensors", "pt", device="cpu") as f:\n'
        '    s = f.get_slice("w")\n'
        '    w = s[:128].contiguous().to("cuda")\n'
    )
    assert (
        _scan_mapped_safetensors_gpu_copies(
            'with safe_open("a.safetensors", "pt", device="cpu") as f:\n'
            '    s = f.get_slice("w")\n'
            '    w = s[:128].clone().to("cuda")\n'
        )
        == []
    )

    skip_parts = {".git", ".build", "__pycache__", ".venv"}
    violations: list[str] = []
    for path in sorted(ROOT.rglob("*.py")):
        rel = path.relative_to(ROOT)
        if any(part in skip_parts for part in rel.parts):
            continue
        if rel.as_posix() == "tests/test_cand5_shard_only_direct_loader.py":
            continue
        src = path.read_text(encoding="utf-8", errors="ignore")
        if "safe_open" not in src:
            continue
        violations.extend(_scan_mapped_safetensors_gpu_copies(src, rel.as_posix()))
    assert violations == [], "\n".join(violations)
