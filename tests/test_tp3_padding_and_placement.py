# SPDX-License-Identifier: Apache-2.0
"""Offline geometry, water-filling, and mathematical equivalence tests for `TP=3` NemoChonk-Flash."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
PKG_SRC = ROOT / "packages" / "spark_nemochonk"
if str(PKG_SRC) not in sys.path:
    sys.path.insert(0, str(PKG_SRC))

from spark_nemochonk.bf12_lossless import is_eligible_bf12_shape  # noqa: E402
from spark_nemochonk.placement import (  # noqa: E402
    compute_nemochonk_shard_plan,
    logical_shard_extents,
)
from spark_nemochonk.tp_padding import (  # noqa: E402
    UE8M0_UNIT_SCALE,
    apply_tp_padding_to_vllm_config,
    compute_tp_geometry,
    install_vocab_parallel_tp_padding_hook,
    pad_and_permute_nemochonk_weight,
    shard_padded_eagle_inputs,
)
from spark_nemochonk.zero_skip import SUPPORTED_INTERMEDIATE_SHARDS  # noqa: E402


def _flash_text_config() -> SimpleNamespace:
    params = json.loads((ROOT / "data" / "flash-params.json").read_text(encoding="utf-8"))
    return SimpleNamespace(
        model_type="mistral_large5",
        hidden_size=params["dim"],
        hybrid_layer_pattern=params["hybrid_layer_pattern"],
        linear_num_key_heads=params["gdp"]["n_qk_heads"],
        linear_num_value_heads=params["gdp"]["n_v_heads"],
        linear_key_head_dim=params["gdp"]["qk_head_dim"],
        linear_value_head_dim=params["gdp"]["v_head_dim"],
        linear_num_householder=params["gdp"]["num_householder"],
        num_attention_heads=params["n_heads"],
        num_key_value_heads=params["n_kv_heads"],
        head_dim=params["head_dim"],
        moe_intermediate_size=params["moe"]["expert_hidden_dim"],
        intermediate_size=params["hidden_dim"],
        expert_latent_dim=params["moe"]["expert_latent_dim"],
        vocab_size=params["vocab_size"],
    )


def _clamped_relu2(x: np.ndarray, limit: float = 7.0) -> np.ndarray:
    c = np.clip(np.maximum(x, 0.0), 0.0, limit)
    return c * c


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


# Exact E2M1 FP4 LUT matching zero_skip.cu (`dec1`).
_FP4_LUT = np.array(
    [
        0.0,
        0.5,
        1.0,
        1.5,
        2.0,
        3.0,
        4.0,
        6.0,
        -0.0,
        -0.5,
        -1.0,
        -1.5,
        -2.0,
        -3.0,
        -4.0,
        -6.0,
    ],
    dtype=np.float64,
)


def _dequant_mxfp4(packed_u8: np.ndarray, scale_u8: np.ndarray) -> np.ndarray:
    """Dequantize `[rows, cols_fp4 // 2]` uint8 + `[rows, cols_fp4 // 32]` UE8M0 scales to float64."""
    low = (packed_u8 & 0x0F).astype(np.int64)
    high = ((packed_u8 >> 4) & 0x0F).astype(np.int64)
    vals = np.stack((_FP4_LUT[low], _FP4_LUT[high]), axis=-1).reshape(
        packed_u8.shape[0], packed_u8.shape[1] * 2
    )
    exps = scale_u8.astype(np.float64) - 127.0
    scales = np.repeat(np.power(2.0, exps), 32, axis=-1)
    return vals * scales


def test_tp3_geometry_and_hardware_alignments() -> None:
    cfg = _flash_text_config()
    assert len(cfg.hybrid_layer_pattern) == 92
    assert cfg.hidden_size == 5632

    g3 = compute_tp_geometry(cfg, tp_size=3)
    assert g3.needs_padding is True
    assert (g3.orig_gdp_heads, g3.padded_gdp_heads) == (40, 42)
    assert (g3.orig_dsa_heads, g3.padded_dsa_heads) == (32, 33)
    assert (g3.orig_moe_inter, g3.padded_moe_inter) == (7168, 7680)
    assert (g3.orig_mlp_inter, g3.padded_mlp_inter) == (22528, 22656)
    assert (g3.orig_eagle_input, g3.padded_eagle_input) == (11264, 11520)

    # Every TP=3 per-rank reduction dimension must align with BF12+CSR (K % 128 == 0)
    # and B12xExperts / zero_skip.cu (MoE shard % 256 == 0).
    gdp_o_in = (g3.padded_gdp_heads // 3) * g3.gdp_v_dim  # 14 * 64 = 896
    dsa_o_in = (g3.padded_dsa_heads // 3) * g3.dsa_head_dim  # 11 * 256 = 2816
    moe_shard = g3.padded_moe_inter // 3  # 2560
    mlp_shard = g3.padded_mlp_inter // 3  # 7552
    eagle_shard = g3.padded_eagle_input // 3  # 3840
    latent_shard = cfg.expert_latent_dim // 3  # 512

    assert gdp_o_in == 896 and is_eligible_bf12_shape(5632, gdp_o_in)
    assert dsa_o_in == 2816 and is_eligible_bf12_shape(5632, dsa_o_in)
    assert moe_shard == 2560 and moe_shard % 256 == 0
    assert moe_shard in SUPPORTED_INTERMEDIATE_SHARDS
    assert mlp_shard == 7552 and is_eligible_bf12_shape(5632, mlp_shard)
    assert eagle_shard == 3840 and is_eligible_bf12_shape(5632, eagle_shard)
    assert cfg.expert_latent_dim % 3 == 0 and is_eligible_bf12_shape(5632, latent_shard)

    # Native TP=4 requires zero padding across all sublayers.
    g4 = compute_tp_geometry(_flash_text_config(), tp_size=4)
    assert g4.needs_padding is False
    assert (g4.padded_moe_inter // 4) in SUPPORTED_INTERMEDIATE_SHARDS  # 1792


def test_vllm_config_hook_shards_pixtral_vit_weights_on_tp3_and_supports_data_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    text_cfg = _flash_text_config()
    draft_text_cfg = SimpleNamespace(
        model_type="mistral_large5_mtp",
        hidden_size=5632,
        hybrid_layer_pattern="*E",
        num_attention_heads=32,
        head_dim=256,
        moe_intermediate_size=7168,
        intermediate_size=22528,
    )
    mm_cfg = SimpleNamespace(mm_encoder_tp_mode="weights")
    vision_cfg = SimpleNamespace(
        hidden_size=2048,
        num_attention_heads=16,
        intermediate_size=6144,
        num_hidden_layers=30,
    )
    vllm_cfg = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=text_cfg,
            hf_config=SimpleNamespace(text_config=text_cfg, vision_config=vision_cfg),
            multimodal_config=mm_cfg,
        ),
        parallel_config=SimpleNamespace(tensor_parallel_size=3),
        speculative_config=SimpleNamespace(
            draft_tensor_parallel_size=None,
            draft_model_config=SimpleNamespace(
                hf_text_config=draft_text_cfg,
                hf_config=SimpleNamespace(text_config=draft_text_cfg),
            ),
        ),
    )
    monkeypatch.setenv("VLLM_NEMOCHONK_VIT_TP_WEIGHTS", "1")
    geom = apply_tp_padding_to_vllm_config(vllm_cfg)
    assert geom is not None and geom.padded_moe_inter == 7680
    assert mm_cfg.mm_encoder_tp_mode == "weights"
    assert vision_cfg.num_attention_heads == 18
    assert vision_cfg.head_dim == 128
    assert vision_cfg.intermediate_size == 6144
    assert text_cfg.linear_num_key_heads == 42
    assert text_cfg.num_attention_heads == 33
    assert text_cfg.moe_intermediate_size == 7680
    assert draft_text_cfg.num_attention_heads == 33
    assert draft_text_cfg.moe_intermediate_size == 7680
    assert draft_text_cfg.eagle_input_size == 11520

    # Fallback when VLLM_NEMOCHONK_VIT_TP_WEIGHTS=0 restores mm_encoder_tp_mode='data'.
    monkeypatch.setenv("VLLM_NEMOCHONK_VIT_TP_WEIGHTS", "0")
    vision_cfg_fb = SimpleNamespace(num_attention_heads=16)
    mm_cfg_fb = SimpleNamespace(mm_encoder_tp_mode="weights")
    vllm_cfg.model_config.hf_config.vision_config = vision_cfg_fb
    vllm_cfg.model_config.multimodal_config = mm_cfg_fb
    apply_tp_padding_to_vllm_config(vllm_cfg)
    assert mm_cfg_fb.mm_encoder_tp_mode == "data"


def test_water_filling_shard_plan_bijection_and_rank0_relief() -> None:
    cfg = _flash_text_config()
    plan = compute_nemochonk_shard_plan(3, cfg.hybrid_layer_pattern)
    assert len(plan["gdp"]) == 40
    assert len(plan["dsa"]) == 13  # 12 target + 1 MTP
    assert len(plan["moe"]) == 37  # 36 target + 1 MTP
    assert len(plan["mlp"]) == 4
    assert len(plan["vit_attn"]) == 30
    assert len(plan["vit_mlp"]) == 30

    for family, table in plan.items():
        for block_idx, perm in table.items():
            assert sorted(perm) == [0, 1, 2], f"{family}[{block_idx}] not a permutation: {perm}"

    moe_ext = logical_shard_extents(7168, 7680, 3)
    assert moe_ext == (2560, 2560, 2048)
    rank_active_moe_cols = [
        sum(moe_ext[perm[r]] for perm in plan["moe"].values()) for r in range(3)
    ]
    assert sum(rank_active_moe_cols) == 37 * 7168
    assert rank_active_moe_cols[0] <= rank_active_moe_cols[1]
    assert rank_active_moe_cols[0] <= rank_active_moe_cols[2]
    assert max(rank_active_moe_cols) - min(rank_active_moe_cols) <= 512


@pytest.mark.parametrize("balanced", [False, True])
def test_exact_tp3_equivalence_dense_mlp_and_shared_experts(balanced: bool) -> None:
    rng = np.random.default_rng(42)
    cfg = _flash_text_config()
    cfg.nemochonk_tp_size = 3
    x = rng.standard_normal((5, 5632)) * 0.1

    # 1. Shared expert (block 3, width 7168 -> 7680).
    w1 = rng.standard_normal((7168, 5632)) * 0.05
    w2 = rng.standard_normal((5632, 7168)) * 0.05
    ref_shared = _clamped_relu2(x @ w1.T) @ w2.T

    w1_pad = pad_and_permute_nemochonk_weight(
        "model.layers.3.mlp.shared_experts.w1.weight", w1, cfg, 3, balanced=balanced
    )
    w2_pad = pad_and_permute_nemochonk_weight(
        "model.layers.3.mlp.shared_experts.w2.weight", w2, cfg, 3, balanced=balanced
    )
    assert w1_pad.shape == (7680, 5632)
    assert w2_pad.shape == (5632, 7680)

    w1_shards = np.split(w1_pad, 3, axis=0)
    w2_shards = np.split(w2_pad, 3, axis=1)
    tp_shared = sum(
        _clamped_relu2(x @ w1_shards[r].T) @ w2_shards[r].T for r in range(3)
    )
    np.testing.assert_allclose(tp_shared, ref_shared, atol=1e-11, rtol=1e-11)

    # 2. Dense MLP (block 0, width 22528 -> 22656).
    mw1 = rng.standard_normal((22528, 5632)) * 0.03
    mw2 = rng.standard_normal((5632, 22528)) * 0.03
    ref_mlp = _clamped_relu2(x @ mw1.T) @ mw2.T

    mw1_pad = pad_and_permute_nemochonk_weight(
        "model.layers.0.mlp.w1.weight", mw1, cfg, 3, balanced=balanced
    )
    mw2_pad = pad_and_permute_nemochonk_weight(
        "model.layers.0.mlp.w2.weight", mw2, cfg, 3, balanced=balanced
    )
    assert mw1_pad.shape == (22656, 5632)
    assert mw2_pad.shape == (5632, 22656)
    mw1_s = np.split(mw1_pad, 3, axis=0)
    mw2_s = np.split(mw2_pad, 3, axis=1)
    tp_mlp = sum(_clamped_relu2(x @ mw1_s[r].T) @ mw2_s[r].T for r in range(3))
    np.testing.assert_allclose(tp_mlp, ref_mlp, atol=1e-11, rtol=1e-11)


def test_exact_tp3_equivalence_mxfp4_routed_expert_and_ue8m0_scales() -> None:
    rng = np.random.default_rng(7)
    cfg = _flash_text_config()
    cfg.nemochonk_tp_size = 3

    w1_q = rng.integers(0, 256, size=(7168, 768), dtype=np.uint8)
    w1_s = rng.integers(120, 132, size=(7168, 48), dtype=np.uint8)
    w2_q = rng.integers(0, 256, size=(1536, 3584), dtype=np.uint8)
    w2_s = rng.integers(120, 132, size=(1536, 224), dtype=np.uint8)

    x_lat = rng.standard_normal((4, 1536)) * 0.05
    w1_ref = _dequant_mxfp4(w1_q, w1_s)
    w2_ref = _dequant_mxfp4(w2_q, w2_s)
    ref_out = _clamped_relu2(x_lat @ w1_ref.T) @ w2_ref.T

    w1_q_p = pad_and_permute_nemochonk_weight(
        "model.layers.3.mlp.experts.11.w1.weight", w1_q, cfg, 3, balanced=True
    )
    w1_s_p = pad_and_permute_nemochonk_weight(
        "model.layers.3.mlp.experts.11.w1.weight_scale", w1_s, cfg, 3, balanced=True
    )
    w2_q_p = pad_and_permute_nemochonk_weight(
        "model.layers.3.mlp.experts.11.w2.weight", w2_q, cfg, 3, balanced=True
    )
    w2_s_p = pad_and_permute_nemochonk_weight(
        "model.layers.3.mlp.experts.11.w2.weight_scale", w2_s, cfg, 3, balanced=True
    )

    assert w1_q_p.shape == (7680, 768)
    assert w1_s_p.shape == (7680, 48)
    assert w2_q_p.shape == (1536, 3840)
    assert w2_s_p.shape == (1536, 240)

    # Critical zero_skip.cu invariant: every UE8M0 scale byte strictly satisfies 0 < scale < 255.
    assert int(w1_s_p.min()) > 0 and int(w1_s_p.max()) < 255
    assert int(w2_s_p.min()) > 0 and int(w2_s_p.max()) < 255
    assert UE8M0_UNIT_SCALE == 127

    w1_q_c, w1_s_c = np.split(w1_q_p, 3, axis=0), np.split(w1_s_p, 3, axis=0)
    w2_q_c, w2_s_c = np.split(w2_q_p, 3, axis=1), np.split(w2_s_p, 3, axis=1)

    tp_out = np.zeros_like(ref_out)
    for r in range(3):
        w1_r = _dequant_mxfp4(w1_q_c[r], w1_s_c[r])
        w2_r = _dequant_mxfp4(w2_q_c[r], w2_s_c[r])
        tp_out = tp_out + (_clamped_relu2(x_lat @ w1_r.T) @ w2_r.T)

    np.testing.assert_allclose(tp_out, ref_out, atol=1e-10, rtol=1e-10)


def test_exact_tp3_equivalence_gdp_dsa_and_eagle_linear() -> None:
    rng = np.random.default_rng(99)
    cfg = _flash_text_config()
    cfg.nemochonk_tp_size = 3
    x = rng.standard_normal((3, 5632)) * 0.1

    # 1. Sparse MQA (block 3 mixer is `*`: 32 Q heads -> 33 Q heads; wk/wv [256, 5632] stay unpadded!).
    dsa_wq = rng.standard_normal((8192, 5632)) * 0.05
    dsa_wk = rng.standard_normal((256, 5632)) * 0.05
    dsa_wv = rng.standard_normal((256, 5632)) * 0.05
    dsa_wo = rng.standard_normal((5632, 8192)) * 0.05

    wk_after = pad_and_permute_nemochonk_weight(
        "model.layers.3.self_attn.wk.weight", dsa_wk, cfg, 3, balanced=True
    )
    wv_after = pad_and_permute_nemochonk_weight(
        "model.layers.3.self_attn.wv.weight", dsa_wv, cfg, 3, balanced=True
    )
    assert np.array_equal(wk_after, dsa_wk)
    assert np.array_equal(wv_after, dsa_wv)

    wq_p = pad_and_permute_nemochonk_weight(
        "model.layers.3.self_attn.wq.weight", dsa_wq, cfg, 3, balanced=True
    )
    wo_p = pad_and_permute_nemochonk_weight(
        "model.layers.3.self_attn.o_proj.weight", dsa_wo, cfg, 3, balanced=True
    )
    assert wq_p.shape == (8448, 5632)
    assert wo_p.shape == (5632, 8448)

    k_vec = x @ dsa_wk.T
    v_vec = x @ dsa_wv.T
    q_ref = (x @ dsa_wq.T).reshape(3, 32, 256)
    head_out_ref = (
        (q_ref * k_vec[:, None, :]).sum(axis=-1, keepdims=True) * v_vec[:, None, :]
    ).reshape(3, 8192)
    ref_dsa = head_out_ref @ dsa_wo.T

    wq_s, wo_s = np.split(wq_p, 3, axis=0), np.split(wo_p, 3, axis=1)
    tp_dsa = np.zeros_like(ref_dsa)
    for r in range(3):
        q_r = (x @ wq_s[r].T).reshape(3, 11, 256)
        h_r = (
            (q_r * k_vec[:, None, :]).sum(axis=-1, keepdims=True) * v_vec[:, None, :]
        ).reshape(3, 11 * 256)
        tp_dsa = tp_dsa + (h_r @ wo_s[r].T)
    np.testing.assert_allclose(tp_dsa, ref_dsa, atol=1e-11, rtol=1e-11)

    # 2. GDP mixer (block 1 mixer is `M`: 40 heads -> 42 heads).
    gdp_wq = rng.standard_normal((40 * 128, 5632)) * 0.04
    gdp_wk = rng.standard_normal((40 * 384, 5632)) * 0.04
    gdp_wv = rng.standard_normal((40 * 192, 5632)) * 0.04
    gdp_wg = rng.standard_normal((40 * 64, 5632)) * 0.04
    gdp_wo = rng.standard_normal((5632, 40 * 64)) * 0.04

    gwq_p = pad_and_permute_nemochonk_weight("model.layers.1.self_attn.wq.weight", gdp_wq, cfg, 3, balanced=True)
    gwk_p = pad_and_permute_nemochonk_weight("model.layers.1.self_attn.wk.weight", gdp_wk, cfg, 3, balanced=True)
    gwv_p = pad_and_permute_nemochonk_weight("model.layers.1.self_attn.wv.weight", gdp_wv, cfg, 3, balanced=True)
    gwg_p = pad_and_permute_nemochonk_weight("model.layers.1.self_attn.wo_gate.weight", gdp_wg, cfg, 3, balanced=True)
    gwo_p = pad_and_permute_nemochonk_weight("model.layers.1.self_attn.o_proj.weight", gdp_wo, cfg, 3, balanced=True)

    assert gwq_p.shape == (42 * 128, 5632)
    assert gwk_p.shape == (42 * 384, 5632)
    assert gwv_p.shape == (42 * 192, 5632)
    assert gwg_p.shape == (42 * 64, 5632)
    assert gwo_p.shape == (5632, 42 * 64)

    def gdp_step(q_t: np.ndarray, k_t: np.ndarray, v_t: np.ndarray, g_t: np.ndarray, n_h: int) -> np.ndarray:
        qv = (x @ q_t.T).reshape(3, n_h, 128)
        kv = (x @ k_t.T).reshape(3, n_h, 3, 128)[:, :, 0, :]
        vv = (x @ v_t.T).reshape(3, n_h, 3, 64)[:, :, 0, :]
        gv = _silu((x @ g_t.T).reshape(3, n_h, 64))
        score = (qv * kv).sum(axis=-1, keepdims=True)
        return (score * vv * gv).reshape(3, n_h * 64)

    ref_gdp = gdp_step(gdp_wq, gdp_wk, gdp_wv, gdp_wg, 40) @ gdp_wo.T
    tp_gdp = sum(
        gdp_step(
            np.split(gwq_p, 3, axis=0)[r],
            np.split(gwk_p, 3, axis=0)[r],
            np.split(gwv_p, 3, axis=0)[r],
            np.split(gwg_p, 3, axis=0)[r],
            14,
        )
        @ np.split(gwo_p, 3, axis=1)[r].T
        for r in range(3)
    )
    np.testing.assert_allclose(tp_gdp, ref_gdp, atol=1e-11, rtol=1e-11)

    # 3. MTP eagle_linear [5632, 11264] -> [5632, 11520] + shard_padded_eagle_inputs.
    embeds = rng.standard_normal((4, 5632))
    hidden = rng.standard_normal((4, 5632))
    w_eagle = rng.standard_normal((5632, 11264)) * 0.05
    ref_eagle = np.concatenate((embeds, hidden), axis=-1) @ w_eagle.T

    w_eagle_p = pad_and_permute_nemochonk_weight(
        "model.eagle_linear.weight", w_eagle, cfg, 3, balanced=True
    )
    assert w_eagle_p.shape == (5632, 11520)
    w_eagle_s = np.split(w_eagle_p, 3, axis=1)
    tp_eagle = sum(
        shard_padded_eagle_inputs(embeds, hidden, r, 3, padded_total_size=11520) @ w_eagle_s[r].T
        for r in range(3)
    )
    np.testing.assert_allclose(tp_eagle, ref_eagle, atol=1e-11, rtol=1e-11)


def test_vocab_parallel_tp_padding_hook_handles_positional_and_keyword_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import types
    import spark_nemochonk.tp_padding as tpp

    recorded: list[tuple[int, int, Any, Any, int, Any, str, bool, Any]] = []

    class DummyVPE:
        def __init__(
            self,
            num_embeddings: int,
            embedding_dim: int,
            params_dtype: Any = None,
            org_num_embeddings: Any = None,
            padding_size: int = 64,
            quant_config: Any = None,
            prefix: str = "",
            *,
            disable_tp: bool = False,
            parallel_group: Any = None,
        ) -> None:
            recorded.append(
                (
                    num_embeddings,
                    embedding_dim,
                    params_dtype,
                    org_num_embeddings,
                    padding_size,
                    quant_config,
                    prefix,
                    disable_tp,
                    parallel_group,
                )
            )

    fake_dist = types.ModuleType("vllm.distributed")
    fake_dist.get_tensor_model_parallel_world_size = lambda: 3  # type: ignore[attr-defined]
    fake_vpe = types.ModuleType("vllm.model_executor.layers.vocab_parallel_embedding")
    fake_vpe.DEFAULT_VOCAB_PADDING_SIZE = 64  # type: ignore[attr-defined]
    fake_vpe.VocabParallelEmbedding = DummyVPE  # type: ignore[attr-defined]
    fake_layers = types.ModuleType("vllm.model_executor.layers")
    fake_layers.vocab_parallel_embedding = fake_vpe  # type: ignore[attr-defined]
    fake_me = types.ModuleType("vllm.model_executor")
    fake_me.layers = fake_layers  # type: ignore[attr-defined]
    fake_vllm = types.ModuleType("vllm")
    fake_vllm.distributed = fake_dist  # type: ignore[attr-defined]
    fake_vllm.model_executor = fake_me  # type: ignore[attr-defined]

    monkeypatch.setattr(tpp, "_VOCAB_PARALLEL_HOOK_INSTALLED", False)
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setitem(sys.modules, "vllm.distributed", fake_dist)
    monkeypatch.setitem(sys.modules, "vllm.model_executor", fake_me)
    monkeypatch.setitem(sys.modules, "vllm.model_executor.layers", fake_layers)
    monkeypatch.setitem(
        sys.modules, "vllm.model_executor.layers.vocab_parallel_embedding", fake_vpe
    )

    assert install_vocab_parallel_tp_padding_hook() is True

    # Keyword call (VocabParallelEmbedding style)
    DummyVPE(262144, 5632, org_num_embeddings=262144, prefix="model.embed_tokens")
    # All-positional call (ParallelLMHead.super().__init__ style)
    DummyVPE(262144, 5632, "bf16", 262144, 64, None, "lm_head", disable_tp=False)
    # disable_tp=True keeps padding_size=64
    DummyVPE(262144, 5632, "bf16", 262144, 64, None, "untied", disable_tp=True)

    assert recorded[0][4] == 192  # lcm(64, 3)
    assert recorded[1][4] == 192 and recorded[1][2] == "bf16" and recorded[1][6] == "lm_head"
    assert recorded[2][4] == 64 and recorded[2][7] is True

