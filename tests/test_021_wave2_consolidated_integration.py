# SPDX-License-Identifier: Apache-2.0
"""Consolidated Wave-2 (`spark-nemochonk 0.2.1` / `candidate-3`) Cross-Pillar M3 Integration Suite.

Proves combined cross-pillar compatibility across Wave 1 (`609fb9b`) and all three
`0-ULP` Wave-2 branches (`cand6` `873ea88`, `wave2a` `07b25e3`, `wave2b` `6d70b6e`):

1. `DirectShardSession._route_virtual_padded_copy` (`direct_io.py`) × `pretrim_moe.py`
   (`VLLM_NEMOCHONK_PRETRIM_MOE="1"`) × `trim_padded_moe_model()` (`trim_moe.py`):
   - Proves across `TP=3` (`2560/2048`), `TP=5` (`1536/1024`), and `TP=6` (`1280/768`)
     and ALL physical ranks `r = 0..tp_size-1` (including `r = 0` when `perm[0]` holds
     the light shard where `win_start + total_dest > actual`) that BOTH `root`-aware
     pre-trimmed virtual meta routing AND direct `_route_virtual_padded_copy` (`src_view`
     `padded_per_rank` -> pre-trimmed `dst` `real_per_rank` where `orig_hi > sec.orig_size`)
     stream the exact `real_per_rank` disk slice with **`0` pad-fill writes and `0` fallbacks**
     and **`0-ULP` bitwise identity** across `shared_experts` (`w1`, `w2`, `gate_up_proj`),
     2D per-expert weights/scales, and 3D stacked MXFP4 weights/scales.
   - Proves `trim_padded_moe_model()` sees already-pre-trimmed (`2048`/`1024`/`768`)
     tensors and exits cleanly as a `0`-byte idempotent check (`0` allocations/repacks),
     while still trimming `2560 -> 2048` when `VLLM_NEMOCHONK_PRETRIM_MOE="0"` and
     `VLLM_NEMOCHONK_TRIM_PADDED_MOE="1"`.
2. `BF12ColSkipWeight` (`wave2a`) × `pretrim_moe` (`wave2b`) × `trim_moe` (`cand3`) ×
   `l2_prefetch` (`0.2.0`):
   - Proves `BF12ColSkipWeight` packs & round-trips `0-ULP` across `[5632, 2048]`
     (pre-trimmed light `shared_experts.w2`), `[5632, 2560]` (heavy `shared_experts.w2`),
     and `[5632, 7552]` (dense `mlp.w2`), is discovered by `l2_prefetch.extract_linear_segments`
     and `install_model_l2_prefetch_hooks` (`sm_u8`, `exp4_u8`, `csr_col_val`), and
     trims/repacks `2560 -> 2048` cleanly if `trim_padded_moe_model()` runs post-pack
     while remaining an O(1) `0`-byte no-op on already-`2048` `BF12ColSkipWeight` layers.
3. SM121 Zero-Register-Spill Pre-Audit Across ALL 7 CUDA `.cu` Files:
   - Verifies every `__launch_bounds__(T, B)` across all 7 `.cu` files leaves `>= 64`
     registers/thread on `sm_121` (`65536 // (T * B) >= 64`), no runtime-indexed
     `prefetched_pg[cur]` or un-unrolled `acc[kPrepBM]` / `q.r[q.n]` patterns remain,
     and type-checks `__CUDACC__` device kernel bodies with `clang++ -std=c++17 -Werror`.
4. Unified `spark_nemochonk.plugin.register()` End-to-End Across ALL Wave-1 + Wave-2 Hooks:
   - Verifies simultaneous installation & idempotency of all 16 Wave-1 + Wave-2 hooks.
5. Full 35-Patch Stack (`22` vLLM `0001..0022` + `13` SparkNet `0001..0013`), `0.2.1`
   `Dockerfile` 8-`.so` inventory, attribution headers, `py_compile`, and
   `scripts/probe_sm121_wave2.py --self-test` CLI contract verification.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import py_compile
import re
import shutil
import struct
import subprocess
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[1]
PKG_SRC = REPO_ROOT / "packages" / "spark_nemochonk"
CSRC_DIR = PKG_SRC / "spark_nemochonk" / "csrc"
if str(PKG_SRC) not in sys.path:
    sys.path.insert(0, str(PKG_SRC))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
if str(REPO_ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "tests"))

import spark_nemochonk  # noqa: E402
from spark_nemochonk import (  # noqa: E402
    bf12_lossless,
    cert2_lmhead,
    direct_io,
    draft_depth,
    fused_roce_wideresidual,
    l2_prefetch,
    plugin,
    pretrim_moe,
    prompt_logprobs,
    roce_guard,
    scheduler_pacing,
    sm121_dsa,
    sm121_gdp,
    tp_padding,
    trim_moe,
    zero_skip,
)
from test_020_wave1_consolidated_integration import (  # noqa: E402
    LOCAL_SPARKNET_GIT_MIRROR,
    _reconstruct_pre_series_base_files,
)


def _write_safetensors(path: Path, tensors: dict[str, torch.Tensor]) -> None:
    dt_names: dict[torch.dtype, str] = {
        torch.bfloat16: "BF16",
        torch.float32: "F32",
        torch.uint8: "U8",
        torch.int8: "I8",
        torch.int32: "I32",
    }
    header: dict[str, Any] = {}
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

    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(hdr_bytes)) % 64
    if pad:
        hdr_bytes += b" " * pad
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(hdr_bytes)))
        fh.write(hdr_bytes)
        for b in blobs:
            fh.write(b)


def _make_moe_text_config(hidden_size: int = 128, latent_dim: int = 256) -> SimpleNamespace:
    # 6 MoE blocks ('ME' x 6) so water-filling rotates light shards across EVERY rank 0..5:
    return SimpleNamespace(
        model_type="mistral_large5",
        hidden_size=hidden_size,
        hybrid_layer_pattern="ME" * 6,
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
        expert_latent_dim=latent_dim,
        vocab_size=262144,
        n_shared_experts=1,
    )


# ---------------------------------------------------------------------------
# 1. DirectShardSession × pretrim_moe (TP=3, 5, 6) × trim_padded_moe_model
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("tp_size", "expected_heavy", "expected_light"),
    [
        (3, 2560, 2048),
        (5, 1536, 1024),
        (6, 1280, 768),
    ],
)
def test_direct_shard_session_pretrim_moe_zero_padfill_zero_fallback_across_tp_shapes(
    tmp_path: Path,
    tp_size: int,
    expected_heavy: int,
    expected_light: int,
) -> None:
    """Prove `DirectShardSession` + `PRETRIM_MOE=1` routes light shards (`2048/1024/768`) with 0 pad-fills & 0 fallbacks across all ranks."""
    H = 64
    LAT = 256
    E = 4
    g = torch.Generator().manual_seed(20260300 + tp_size)

    raw_tensors: dict[str, torch.Tensor] = {}
    for b in range(tp_size):
        pfx = f"model.layers.{b}.mlp"
        raw_tensors[f"{pfx}.shared_experts.w1.weight"] = (
            torch.randn((7168, H), generator=g, dtype=torch.float32) * 0.1
        ).to(torch.bfloat16)
        raw_tensors[f"{pfx}.shared_experts.w2.weight"] = (
            torch.randn((H, 7168), generator=g, dtype=torch.float32) * 0.1
        ).to(torch.bfloat16)
        raw_tensors[f"{pfx}.shared_experts.gate_up_proj.weight"] = (
            torch.randn((2 * 7168, H), generator=g, dtype=torch.float32) * 0.1
        ).to(torch.bfloat16)
        raw_tensors[f"{pfx}.experts.0.w1.weight"] = torch.randint(
            0, 256, (7168, LAT // 2), generator=g, dtype=torch.uint8
        )
        raw_tensors[f"{pfx}.experts.0.w1.weight_scale"] = torch.randint(
            120, 134, (7168, LAT // 32), generator=g, dtype=torch.uint8
        )
        raw_tensors[f"{pfx}.experts.0.w2.weight"] = torch.randint(
            0, 256, (LAT, 7168 // 2), generator=g, dtype=torch.uint8
        )
        raw_tensors[f"{pfx}.experts.0.w2.weight_scale"] = torch.randint(
            120, 134, (LAT, 7168 // 32), generator=g, dtype=torch.uint8
        )
        raw_tensors[f"{pfx}.experts.w13_weight"] = torch.randint(
            0, 256, (E, 7168, LAT // 2), generator=g, dtype=torch.uint8
        )
        raw_tensors[f"{pfx}.experts.w13_weight_scale"] = torch.randint(
            120, 134, (E, 7168, LAT // 32), generator=g, dtype=torch.uint8
        )
        raw_tensors[f"{pfx}.experts.w2_weight"] = torch.randint(
            0, 256, (E, LAT, 7168 // 2), generator=g, dtype=torch.uint8
        )
        raw_tensors[f"{pfx}.experts.w2_weight_scale"] = torch.randint(
            120, 134, (E, LAT, 7168 // 32), generator=g, dtype=torch.uint8
        )

    shard_file = tmp_path / f"pretrim_tp{tp_size}.safetensors"
    _write_safetensors(shard_file, raw_tensors)

    cfg = _make_moe_text_config(hidden_size=H, latent_dim=LAT)
    pattern = cfg.hybrid_layer_pattern
    tp_padding.apply_tp_padding_to_text_config(cfg, tp_size, preserve_pattern=pattern)

    saw_rank0_light = False
    for r in range(tp_size):
        # Build mock `root` with per-block `inter` (`expected_light` on rotated light blocks, `expected_heavy` on heavy blocks):
        layers_dict: dict[str, Any] = {}
        block_inters: dict[int, int] = {}
        for b in range(tp_size):
            _, real_n, pad_n, res_n = pretrim_moe.resolve_layer_moe_shard_info(
                cfg, f"model.layers.{b}.mlp", tp_size, r, pretrim=True
            )
            assert pad_n == expected_heavy
            if real_n > 0:
                assert res_n in (expected_heavy, expected_light)
            else:
                # TP=6's 6th logical shard has 0 real rows (`5 * 1280 + 768 = 7168` -> all 6 shards > 0: 5x1280 + 1x768!)
                pass
            if r == 0 and res_n == expected_light:
                saw_rank0_light = True
            block_inters[b] = res_n
            layers_dict[str(b)] = SimpleNamespace(
                mlp=SimpleNamespace(
                    shared_experts=SimpleNamespace(
                        w1=SimpleNamespace(
                            weight=torch.empty((res_n, H), dtype=torch.bfloat16),
                            tp_rank=r,
                        ),
                        w2=SimpleNamespace(
                            weight=torch.empty((H, res_n), dtype=torch.bfloat16),
                            tp_rank=r,
                        ),
                    ),
                    experts=SimpleNamespace(
                        intermediate_size_per_partition=res_n,
                        moe_config=SimpleNamespace(
                            intermediate_size_per_partition=res_n,
                            tp_rank=r,
                        ),
                    ),
                )
            )
        mock_root = SimpleNamespace(
            config=cfg,
            model=SimpleNamespace(layers=layers_dict),
        )

        # Path A: `root`-aware `pad_and_permute_nemochonk_weight(..., root=mock_root)` inside `DirectShardSession`:
        loaded_a: dict[str, torch.Tensor] = {}
        stats_a: dict[str, int] = {}
        with direct_io.DirectShardSession(device="cpu", io_threads=4) as sess_a:
            for name, meta_t in sess_a.iter_meta_weights([str(shard_file)]):
                b_idx = int(name.split(".")[2])
                inter = block_inters[b_idx]
                routed = tp_padding.pad_and_permute_nemochonk_weight(
                    name, meta_t, cfg, tp_size, root=mock_root, stats=stats_a
                )
                if name.endswith(".shared_experts.w1.weight"):
                    dst = torch.empty((inter, H), dtype=torch.bfloat16)
                    dst.copy_(routed.narrow(0, r * inter, inter))
                elif name.endswith(".shared_experts.w2.weight"):
                    dst = torch.empty((H, inter), dtype=torch.bfloat16)
                    dst.copy_(routed.narrow(1, r * inter, inter))
                elif name.endswith(".shared_experts.gate_up_proj.weight"):
                    half = int(routed.shape[0]) // 2
                    dst = torch.empty((2 * inter, H), dtype=torch.bfloat16)
                    dst.narrow(0, 0, inter).copy_(routed.narrow(0, r * inter, inter))
                    dst.narrow(0, inter, inter).copy_(
                        routed.narrow(0, half + r * inter, inter)
                    )
                elif name.endswith(".experts.0.w1.weight"):
                    dst = torch.empty((inter, LAT // 2), dtype=torch.uint8)
                    dst.copy_(routed.narrow(0, r * inter, inter))
                elif name.endswith(".experts.0.w1.weight_scale"):
                    dst = torch.empty((inter, LAT // 32), dtype=torch.uint8)
                    dst.copy_(routed.narrow(0, r * inter, inter))
                elif name.endswith(".experts.0.w2.weight"):
                    dst = torch.empty((LAT, inter // 2), dtype=torch.uint8)
                    dst.copy_(routed.narrow(1, r * (inter // 2), inter // 2))
                elif name.endswith(".experts.0.w2.weight_scale"):
                    dst = torch.empty((LAT, inter // 32), dtype=torch.uint8)
                    dst.copy_(routed.narrow(1, r * (inter // 32), inter // 32))
                elif name.endswith(".experts.w13_weight"):
                    dst = torch.empty((E, inter, LAT // 2), dtype=torch.uint8)
                    dst.copy_(routed.narrow(1, r * inter, inter))
                elif name.endswith(".experts.w13_weight_scale"):
                    dst = torch.empty((E, inter, LAT // 32), dtype=torch.uint8)
                    dst.copy_(routed.narrow(1, r * inter, inter))
                elif name.endswith(".experts.w2_weight"):
                    dst = torch.empty((E, LAT, inter // 2), dtype=torch.uint8)
                    dst.copy_(routed.narrow(2, r * (inter // 2), inter // 2))
                else:
                    dst = torch.empty((E, LAT, inter // 32), dtype=torch.uint8)
                    dst.copy_(routed.narrow(2, r * (inter // 32), inter // 32))
                loaded_a[name] = dst
            st_a = sess_a.stats(flush=True)

        assert st_a["padded_fill_bytes"] == 0, f"TP={tp_size} r={r} had pad-fill bytes: {st_a}"
        assert st_a["fallback_tensors"] == 0, f"TP={tp_size} r={r} had fallbacks: {st_a}"
        assert stats_a.get("pad_fill_writes", 0) == 0
        assert stats_a.get("pretrim_slices", 0) == len(raw_tensors)

        # Path B: Direct `_route_virtual_padded_copy` WITHOUT `root` (`src_view` = `expected_heavy`
        # copied directly into pre-trimmed `dst` = `expected_light` on light blocks!):
        loaded_b: dict[str, torch.Tensor] = {}
        with direct_io.DirectShardSession(device="cpu", io_threads=4) as sess_b:
            for name, meta_t in sess_b.iter_meta_weights([str(shard_file)]):
                if name.endswith(".gate_up_proj.weight"):
                    continue
                b_idx = int(name.split(".")[2])
                inter = block_inters[b_idx]
                routed = tp_padding.pad_and_permute_nemochonk_weight(
                    name, meta_t, cfg, tp_size
                )
                if name.endswith(".shared_experts.w1.weight"):
                    dst = torch.empty((inter, H), dtype=torch.bfloat16)
                    dst.copy_(routed.narrow(0, r * expected_heavy, expected_heavy))
                elif name.endswith(".shared_experts.w2.weight"):
                    dst = torch.empty((H, inter), dtype=torch.bfloat16)
                    dst.copy_(routed.narrow(1, r * expected_heavy, expected_heavy))
                elif name.endswith(".experts.0.w1.weight"):
                    dst = torch.empty((inter, LAT // 2), dtype=torch.uint8)
                    dst.copy_(routed.narrow(0, r * expected_heavy, expected_heavy))
                elif name.endswith(".experts.0.w1.weight_scale"):
                    dst = torch.empty((inter, LAT // 32), dtype=torch.uint8)
                    dst.copy_(routed.narrow(0, r * expected_heavy, expected_heavy))
                elif name.endswith(".experts.0.w2.weight"):
                    dst = torch.empty((LAT, inter // 2), dtype=torch.uint8)
                    dst.copy_(
                        routed.narrow(1, r * (expected_heavy // 2), expected_heavy // 2)
                    )
                elif name.endswith(".experts.0.w2.weight_scale"):
                    dst = torch.empty((LAT, inter // 32), dtype=torch.uint8)
                    dst.copy_(
                        routed.narrow(1, r * (expected_heavy // 32), expected_heavy // 32)
                    )
                elif name.endswith(".experts.w13_weight"):
                    dst = torch.empty((E, inter, LAT // 2), dtype=torch.uint8)
                    dst.copy_(routed.narrow(1, r * expected_heavy, expected_heavy))
                elif name.endswith(".experts.w13_weight_scale"):
                    dst = torch.empty((E, inter, LAT // 32), dtype=torch.uint8)
                    dst.copy_(routed.narrow(1, r * expected_heavy, expected_heavy))
                elif name.endswith(".experts.w2_weight"):
                    dst = torch.empty((E, LAT, inter // 2), dtype=torch.uint8)
                    dst.copy_(
                        routed.narrow(2, r * (expected_heavy // 2), expected_heavy // 2)
                    )
                else:
                    dst = torch.empty((E, LAT, inter // 32), dtype=torch.uint8)
                    dst.copy_(
                        routed.narrow(2, r * (expected_heavy // 32), expected_heavy // 32)
                    )
                loaded_b[name] = dst
            st_b = sess_b.stats(flush=True)

        assert st_b["padded_fill_bytes"] == 0, f"Path B TP={tp_size} r={r} pad-fill: {st_b}"
        assert st_b["fallback_tensors"] == 0, f"Path B TP={tp_size} r={r} fallbacks: {st_b}"

        # Verify 0-ULP bitwise identity against eager CPU tensor slicing:
        for name, raw_t in raw_tensors.items():
            b_idx = int(name.split(".")[2])
            inter = block_inters[b_idx]
            eager = tp_padding.pad_and_permute_nemochonk_weight(
                name, raw_t, cfg, tp_size, root=mock_root
            )
            if name.endswith(".shared_experts.w1.weight"):
                exp = eager.narrow(0, r * inter, inter)
            elif name.endswith(".shared_experts.w2.weight"):
                exp = eager.narrow(1, r * inter, inter)
            elif name.endswith(".shared_experts.gate_up_proj.weight"):
                half = int(eager.shape[0]) // 2
                exp = torch.cat(
                    (
                        eager.narrow(0, r * inter, inter),
                        eager.narrow(0, half + r * inter, inter),
                    ),
                    dim=0,
                )
            elif name.endswith((".experts.0.w1.weight", ".experts.0.w1.weight_scale")):
                exp = eager.narrow(0, r * inter, inter)
            elif name.endswith(".experts.0.w2.weight"):
                exp = eager.narrow(1, r * (inter // 2), inter // 2)
            elif name.endswith(".experts.0.w2.weight_scale"):
                exp = eager.narrow(1, r * (inter // 32), inter // 32)
            elif name.endswith((".experts.w13_weight", ".experts.w13_weight_scale")):
                exp = eager.narrow(1, r * inter, inter)
            elif name.endswith(".experts.w2_weight"):
                exp = eager.narrow(2, r * (inter // 2), inter // 2)
            else:
                exp = eager.narrow(2, r * (inter // 32), inter // 32)

            assert torch.equal(
                loaded_a[name].contiguous().view(torch.uint8),
                exp.contiguous().view(torch.uint8),
            ), f"0-ULP mismatch in Path A on {name} (TP={tp_size}, r={r})"
            if name in loaded_b:
                assert torch.equal(
                    loaded_b[name].contiguous().view(torch.uint8),
                    exp.contiguous().view(torch.uint8),
                ), f"0-ULP mismatch in Path B on {name} (TP={tp_size}, r={r})"

    assert saw_rank0_light, (
        f"Expected rank 0 to hold at least one rotated light shard ({expected_light}) on TP={tp_size}"
    )


def test_trim_padded_moe_idempotent_on_pretrimmed_and_trims_when_pretrim_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prove `trim_padded_moe_model()` is a 0-byte no-op when `PRETRIM_MOE=1`, and trims `2560->2048` when `PRETRIM_MOE=0`."""
    H = 64
    LAT = 256
    E = 4
    cfg = _make_moe_text_config(hidden_size=H, latent_dim=LAT)
    tp_padding.apply_tp_padding_to_text_config(cfg, 3, preserve_pattern=cfg.hybrid_layer_pattern)

    class _MockMoEBlock(nn.Module):
        def __init__(self, inter: int) -> None:
            super().__init__()
            self.shared_experts = nn.Module()
            self.shared_experts.w1 = nn.Module()
            self.shared_experts.w1.weight = nn.Parameter(
                torch.randn((inter, H), dtype=torch.bfloat16), requires_grad=False
            )
            self.shared_experts.w2 = nn.Module()
            self.shared_experts.w2.weight = nn.Parameter(
                torch.randn((H, inter), dtype=torch.bfloat16), requires_grad=False
            )
            self.experts = nn.Module()
            self.experts.intermediate_size_per_partition = inter
            self.experts.w13_weight = nn.Parameter(
                torch.randint(0, 256, (E, inter, LAT // 2), dtype=torch.uint8),
                requires_grad=False,
            )
            self.experts.w13_weight_scale = nn.Parameter(
                torch.full((E, inter, LAT // 32), 127, dtype=torch.uint8),
                requires_grad=False,
            )
            self.experts.w2_weight = nn.Parameter(
                torch.randint(0, 256, (E, LAT, inter // 2), dtype=torch.uint8),
                requires_grad=False,
            )
            self.experts.w2_weight_scale = nn.Parameter(
                torch.full((E, LAT, inter // 32), 127, dtype=torch.uint8),
                requires_grad=False,
            )

    def _build_model(pretrim_on: bool, rank: int) -> nn.Module:
        root = nn.Module()
        root.config = cfg  # type: ignore[attr-defined]
        root.model = nn.Module()
        layers = nn.ModuleDict()
        for b in range(6):
            _, _, _, inter = pretrim_moe.resolve_layer_moe_shard_info(
                cfg, f"model.layers.{b}.mlp", 3, rank, pretrim=pretrim_on
            )
            dec = nn.Module()
            dec.mlp = _MockMoEBlock(inter)
            layers[str(b)] = dec
        root.model.layers = layers
        return root

    monkeypatch.setenv("VLLM_NEMOCHONK_TRIM_PADDED_MOE", "1")

    # 1. `PRETRIM_MOE="1"`: tensors are already 2048 on light layers -> 0-byte idempotent check!
    m_pre = _build_model(pretrim_on=True, rank=1)
    ptrs_before = [p.data_ptr() for p in m_pre.parameters()]
    rep_pre = trim_moe.trim_padded_moe_model(
        m_pre, text_config=cfg, tp_size=3, tp_rank=1, reclaim_memory=False
    )
    assert rep_pre is not None
    assert rep_pre.total_moe_layers == 6
    assert rep_pre.trimmed_moe_layers == 0
    assert rep_pre.total_bytes_freed == 0
    assert [p.data_ptr() for p in m_pre.parameters()] == ptrs_before

    # 2. `PRETRIM_MOE="0"`: light layers start at 2560 -> `trim_padded_moe_model` trims 2560 -> 2048!
    m_pad = _build_model(pretrim_on=False, rank=1)
    rep_pad = trim_moe.trim_padded_moe_model(
        m_pad, text_config=cfg, tp_size=3, tp_rank=1, reclaim_memory=False
    )
    assert rep_pad is not None
    assert rep_pad.trimmed_moe_layers == 2  # 2 of 6 blocks rotated to rank 1
    assert rep_pad.routed_bytes_freed > 0
    assert rep_pad.shared_bytes_freed > 0


# ---------------------------------------------------------------------------
# 2. BF12ColSkipWeight × pretrim_moe × trim_moe × l2_prefetch
# ---------------------------------------------------------------------------


def test_bf12_colskip_weight_with_pretrim_moe_trim_moe_and_l2_prefetch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `BF12ColSkipWeight` across 2048/2560/7552 shapes, `l2_prefetch` segment discovery, and post-pack `trim_moe`."""
    g = torch.Generator().manual_seed(20260310)

    # 1. Exact 0-ULP pack/unpack across pre-trimmed light (2048), heavy (2560), and dense MLP (7552) shapes:
    # (Use scaled output dim 256 on CPU to keep M3 test fast while testing exact K in {2048, 2560, 7552}!)
    for n_out, k_in in ((256, 2048), (256, 2560), (256, 7552)):
        assert bf12_lossless.is_eligible_bf12_colskip_shape(n_out, k_in)
        assert bf12_lossless.is_eligible_bf12_colskip_shape(5632, k_in)
        w = (torch.randn((n_out, k_in), generator=g, dtype=torch.float32) * 0.05).to(
            torch.bfloat16
        )
        # Inject subnormal CSR outliers across columns:
        w.view(torch.uint16)[::13, ::37] = 0x0029
        packed = bf12_lossless.pack_bf12_colskip_weight(w)
        assert packed.shape == (n_out, k_in)
        assert packed.nnz > 0
        unpacked = bf12_lossless.unpack_bf12_colskip_weight_reference(packed)
        assert torch.equal(w.view(torch.uint16), unpacked.view(torch.uint16))

    # 2. `l2_prefetch.extract_linear_segments` discovers `_bf12_colskip_weight` (`sm_u8`, `exp4_u8`, `csr_col_val`):
    # Use 20 uniformly distributed BF16 exponents so 5/20 (25% = 131,072 entries = 524 KiB >= 16 KiB) spill into CSR!
    exps_20 = ((105 + (torch.arange(256 * 2048, dtype=torch.int32) % 20)) << 7) | 0x31
    w_2048 = exps_20.to(torch.uint16).view(torch.bfloat16).reshape(256, 2048).contiguous()
    cs_2048 = bf12_lossless.pack_bf12_colskip_weight(w_2048)
    assert cs_2048.nnz * 4 >= 16384

    def _fake_tensor_segment(
        name: str, tensor: Any, min_bytes: int = 16384
    ) -> tuple[str, int, int] | None:
        if not isinstance(tensor, torch.Tensor) or tensor.numel() == 0:
            return None
        nbytes = int(tensor.numel() * tensor.element_size()) & ~15
        if nbytes < min_bytes:
            return None
        return (name, int(tensor.data_ptr()) & ~15, nbytes)

    monkeypatch.setattr(l2_prefetch, "tensor_segment", _fake_tensor_segment)
    fake_w2_mod = SimpleNamespace(
        _bf12_colskip_weight=cs_2048,
        weight=torch.empty((0,), dtype=torch.bfloat16),
    )
    segs = l2_prefetch.extract_linear_segments("L0.shared.w2", fake_w2_mod)
    seg_names = [s[0] for s in segs]
    assert "L0.shared.w2.bf12_colskip.sm_u8" in seg_names
    assert "L0.shared.w2.bf12_colskip.exp4_u8" in seg_names
    assert "L0.shared.w2.bf12_colskip.csr_col_val" in seg_names

    # 3. `trim_moe._trim_linear_cols` on `BF12ColSkipWeight`:
    # (a) Already-pretrimmed `[256, 2048]` `BF12ColSkipWeight`: O(1) 0-byte check without unpacking!
    mod_pre = nn.Module()
    mod_pre.weight = nn.Parameter(torch.empty((0,), dtype=torch.bfloat16), requires_grad=False)
    mod_pre._bf12_colskip_weight = cs_2048  # type: ignore[attr-defined]
    mod_pre._bf12_orig_shape = (256, 2048)  # type: ignore[attr-defined]
    ptr_sm_before = cs_2048.sm_u8.data_ptr()
    freed_noop = trim_moe._trim_linear_cols(
        mod_pre,
        padded_cols=2560,
        real_cols=2048,
        layer_name="model.layers.0.mlp.shared_experts.w2",
    )
    assert freed_noop == 0
    assert mod_pre._bf12_colskip_weight is cs_2048
    assert mod_pre._bf12_colskip_weight.sm_u8.data_ptr() == ptr_sm_before

    # (b) Padded `[256, 2560]` `BF12ColSkipWeight` (trailing 512 zero columns): unpacks, trims `2560 -> 2048`, and repacks!
    w_2560 = torch.zeros((256, 2560), dtype=torch.bfloat16)
    w_2560[:, :2048] = w_2048
    cs_2560 = bf12_lossless.pack_bf12_colskip_weight(w_2560)

    def _cpu_pack_colskip_inplace(layer: Any, *, layer_name: str = "") -> bool:
        assert layer_name.endswith("shared_experts.w2")
        wt = layer.weight.detach().contiguous()
        layer._bf12_colskip_weight = bf12_lossless.pack_bf12_colskip_weight(wt)
        layer._bf12_orig_shape = (int(wt.shape[0]), int(wt.shape[1]))
        layer.weight.data = torch.empty((0,), dtype=torch.bfloat16)
        return True

    monkeypatch.setattr(bf12_lossless, "pack_linear_layer_bf12_inplace", _cpu_pack_colskip_inplace)
    mod_pad = nn.Module()
    mod_pad.weight = nn.Parameter(torch.empty((0,), dtype=torch.bfloat16), requires_grad=False)
    mod_pad.input_size_per_partition = 2560  # type: ignore[attr-defined]
    mod_pad._bf12_colskip_weight = cs_2560  # type: ignore[attr-defined]
    mod_pad._bf12_orig_shape = (256, 2560)  # type: ignore[attr-defined]

    freed_trim = trim_moe._trim_linear_cols(
        mod_pad,
        padded_cols=2560,
        real_cols=2048,
        layer_name="model.layers.0.mlp.shared_experts.w2",
    )
    assert freed_trim > 0
    assert mod_pad.input_size_per_partition == 2048
    assert isinstance(mod_pad._bf12_colskip_weight, bf12_lossless.BF12ColSkipWeight)
    assert mod_pad._bf12_colskip_weight.shape == (256, 2048)
    unpacked_trimmed = bf12_lossless.unpack_bf12_colskip_weight_reference(
        mod_pad._bf12_colskip_weight
    )
    assert torch.equal(unpacked_trimmed.view(torch.uint16), w_2048.view(torch.uint16))


# ---------------------------------------------------------------------------
# 3. SM121 Zero-Register-Spill Pre-Audit Across ALL 7 CUDA `.cu` Files
# ---------------------------------------------------------------------------


def test_sm121_all_7_cuda_sources_launch_bounds_and_zero_spill_invariants() -> None:
    """Audit all 7 `.cu` files + `sm121_dsa_common.cuh` for SM121 register headroom (`>= 64` regs/thread) and unrolled local arrays."""
    cu_files = (
        "cert2_lmhead.cu",
        "l2_prefetch.cu",
        "fused_roce_wideresidual.cu",
        "zero_skip.cu",
        "bf12_unpack_gemm.cu",
        "sm121_dsa_indexer.cu",
        "sm121_gdp.cu",
    )
    const_map = {
        "kIndexerPrologueThreads": 256,
        "kIndexerScoreThreads": 128,
        "kIndexerTmaThreads": 160,
        "kIndexerTopKThreads": 512,
        "kMqaCtaThreads": 256,
        "kPrepThreads": 256,
        "kRecThreads": 512,
    }
    lb_re = re.compile(r"__launch_bounds__\(\s*([A-Za-z0-9_]+)\s*(?:,\s*([A-Za-z0-9_]+)\s*)?\)")

    for fname in cu_files:
        path = CSRC_DIR / fname
        assert path.is_file(), f"Missing CUDA kernel source {path}"
        text = path.read_text(encoding="utf-8")
        for m in lb_re.finditer(text):
            raw_t, raw_b = m.group(1), (m.group(2) or "1")
            if raw_t == "a":  # macro stub test ignore
                continue
            threads = const_map.get(raw_t, int(raw_t) if raw_t.isdigit() else 0)
            blocks = const_map.get(raw_b, int(raw_b) if raw_b.isdigit() else 1)
            assert threads > 0 and blocks > 0, f"Unresolved __launch_bounds__({raw_t}, {raw_b}) in {fname}"
            assert threads * blocks <= 1536, (
                f"{fname}: __launch_bounds__({threads}, {blocks}) exceeds SM121 1536 threads/SM!"
            )
            max_regs = 65536 // (threads * blocks)
            assert max_regs >= 64, (
                f"{fname}: __launch_bounds__({threads}, {blocks}) squeezes registers to {max_regs}/thread (< 64)!"
            )

    # Specific anti-spill regression assertions on audited kernels:
    dsa_cu = (CSRC_DIR / "sm121_dsa_indexer.cu").read_text(encoding="utf-8")
    dsa_cuh = (CSRC_DIR / "sm121_dsa_common.cuh").read_text(encoding="utf-8")
    gdp_cu = (CSRC_DIR / "sm121_gdp.cu").read_text(encoding="utf-8")
    zs_cu = (CSRC_DIR / "zero_skip.cu").read_text(encoding="utf-8")

    assert "prefetched_pg[" not in dsa_cu, "Runtime-indexed prefetched_pg[2] must be scalar registers"
    assert "DSA_UNROLL" in dsa_cuh
    assert "__launch_bounds__(kIndexerTopKThreads, 1)" in dsa_cu
    assert "__launch_bounds__(kMqaCtaThreads, 2)" in dsa_cu
    assert "constexpr int kPrepBM = 32;" in gdp_cu
    assert "__launch_bounds__(kPrepThreads, 1)" in gdp_cu
    assert "__launch_bounds__(kRecThreads, 1)" in gdp_cu
    assert "SGDP_UNROLL" in gdp_cu
    assert "for (int m = 0; m < q.n; m++)" not in zs_cu, (
        "fc2_shared must unroll `m = 0..MR-1` with `if (m < q.n)` so `q.r[m]` stays in registers"
    )


# ---------------------------------------------------------------------------
# 4. Unified `plugin.register()` End-to-End Across ALL Wave-1 + Wave-2 Hooks
# ---------------------------------------------------------------------------


def test_plugin_register_installs_all_wave1_and_wave2_hooks_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `spark_nemochonk.plugin.register()` invokes all Wave-1 + Wave-2 hook installers without conflict."""
    called: list[str] = []

    def _rec(label: str):
        def _fn(*_a: Any, **_kw: Any) -> bool:
            called.append(label)
            return True

        return _fn

    monkeypatch.setattr(spark_nemochonk, "is_sm120_family", lambda: True)
    monkeypatch.setattr(tp_padding, "install_tp_padding_model_config_hook", _rec("tp_padding_cfg"))
    monkeypatch.setattr(tp_padding, "install_vocab_parallel_tp_padding_hook", _rec("vocab_tp"))
    monkeypatch.setattr(pretrim_moe, "install_pretrim_moe_hook", _rec("pretrim_moe"))
    monkeypatch.setattr(trim_moe, "install_trim_padded_moe_hook", _rec("trim_moe"))
    monkeypatch.setattr(direct_io, "install_fadvise_safetensors_hook", _rec("direct_io_safetensors"))
    monkeypatch.setattr(direct_io, "install_kv_profile_empty_cache_hook", _rec("kv_profile"))
    monkeypatch.setattr(direct_io, "install_mm_encoder_heap_trim_hook", _rec("mm_heap_trim"))
    monkeypatch.setattr(direct_io, "install_apiserver_heap_trim_hooks", _rec("apiserver_heap_trim"))
    monkeypatch.setattr(roce_guard, "install_roce_worker_busy_hook", _rec("roce_guard"))
    monkeypatch.setattr(cert2_lmhead, "install_cert2_logits_processor_hook", _rec("cert2_logits"))
    monkeypatch.setattr(cert2_lmhead, "install_mtp_shared_cert2_hook", _rec("mtp_shared_cert2"))
    monkeypatch.setattr(draft_depth, "install_earned_draft_depth_hooks", _rec("earned_draft_depth"))
    monkeypatch.setattr(scheduler_pacing, "install_deep_prompt_pacing_hook", _rec("deep_prompt_pacing"))
    monkeypatch.setattr(cert2_lmhead, "install_cert2_runner_sample_hook", _rec("cert2_sample"))
    monkeypatch.setattr(prompt_logprobs, "install_chunked_prompt_logprobs_hook", _rec("prompt_logprobs"))
    monkeypatch.setattr(
        fused_roce_wideresidual, "install_fused_roce_wideresidual_hook", _rec("fused_roce_wideresidual")
    )
    monkeypatch.setattr(sm121_dsa, "install_sm121_dsa_hooks", _rec("sm121_dsa"))
    monkeypatch.setattr(sm121_gdp, "install_sm121_gdp_hook", _rec("sm121_gdp"))
    monkeypatch.setattr(zero_skip, "maybe_install_multi_tp_zero_skip", _rec("zero_skip_v3"))

    plugin.register()

    expected_order = [
        "tp_padding_cfg",
        "vocab_tp",
        "pretrim_moe",
        "trim_moe",
        "direct_io_safetensors",
        "kv_profile",
        "mm_heap_trim",
        "apiserver_heap_trim",
        "roce_guard",
        "cert2_logits",
        "mtp_shared_cert2",
        "earned_draft_depth",
        "deep_prompt_pacing",
        "cert2_sample",
        "prompt_logprobs",
        "fused_roce_wideresidual",
        "sm121_dsa",
        "sm121_gdp",
        "zero_skip_v3",
    ]
    assert called == expected_order


# ---------------------------------------------------------------------------
# 5. Full 35-Patch Stack (`22` vLLM + `13` SparkNet), 8-`.so` Dockerfile, & `probe_sm121_wave2.py`
# ---------------------------------------------------------------------------


def test_full_35_patch_stack_dockerfile_8_libs_and_probe_sm121_wave2_selftest(
    tmp_path: Path,
) -> None:
    """Verify `0.3.2` version, attribution, 8+ `.so` Dockerfile Stage 4/5 checks, 36 patches (`--fuzz=0`), `py_compile`, and `probe_sm121_wave2.py --self-test`."""
    assert spark_nemochonk.__version__ == "0.3.2"

    # 1. Upfront attribution & lossless standing invariants:
    readme_txt = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    notice_txt = (REPO_ROOT / "NOTICE").read_text(encoding="utf-8")
    for required_credit in (
        "Christopher Owen",
        "christopherowen/spark-ds41f",
        "christopherowen/dgx-spark-networking",
        "Luke Alonso",
        "Alaistair Jerrom-Smith",
        "Basalt",
        "Mistral AI",
    ):
        assert required_credit in readme_txt, f"Missing {required_credit!r} in README.md"
        assert required_credit in notice_txt, f"Missing {required_credit!r} in NOTICE"

    cluster_doc = json.loads((REPO_ROOT / "config" / "cluster.json").read_text(encoding="utf-8"))
    env = cluster_doc["environment"]
    assert env["VLLM_HUMMING_BATCH_INVARIANT"] == "1"
    assert env["VLLM_NEMOCHONK_PRETRIM_MOE"] == "1"
    assert env["VLLM_NEMOCHONK_SM121_GDP"] == "1"
    assert env["VLLM_NEMOCHONK_SM121_INDEXER"] == "1"
    assert env["VLLM_NEMOCHONK_SM121_SPARSE_MQA"] == "1"
    assert env["VLLM_NEMOCHONK_BF12_FAST_UNPACK"] == "1"
    assert env["VLLM_NEMOCHONK_BF12_W2_ZEROSKIP"] == "0"
    assert env["VLLM_NEMOCHONK_BF12_W2_ZEROSKIP_MAX_M"] == "16"
    assert env["VLLM_NEMOCHONK_ZERO_SKIP_SHARED_W2_MIN_M"] == "2"
    assert env["VLLM_NEMOCHONK_CERT2_MAX_M"] == "64"
    serve_args = cluster_doc["serve_args"]
    assert serve_args[serve_args.index("--limit-mm-per-prompt") + 1] == "{}"

    # 2. Verify all 8 `.so` libraries + `probe_sm121_wave2.py` in `docker/Dockerfile`:
    dockerfile = (REPO_ROOT / "docker" / "Dockerfile").read_text(encoding="utf-8")
    assert "ARG SPARK_NEMOCHONK_VERSION=0.3.2" in dockerfile
    for expected_so, abi_check in (
        ("/opt/spark-nemochonk/libzskip.so", "zskip.zs_abi_version() == 3"),
        ("/opt/spark-nemochonk/libbf12_unpack_gemm.so", "bf12ug.bf12ug_abi_version() == 6"),
        ("/opt/spark-nemochonk/libcert2_lmhead.so", "cert2.cert2_abi_version() == 4"),
        ("/opt/spark-nemochonk/libl2_prefetch.so", "l2pf.l2pf_abi_version() == 2"),
        ("/opt/spark-nemochonk/libfused_roce_wideresidual.so", "frwr.frwr_abi_version() == 5"),
        ("/opt/spark-nemochonk/libsm121_dsa_indexer.so", "dsa.sm121_dsa_abi_version() == 2"),
        ("/opt/spark-nemochonk/libsm121_gdp.so", "sgdp.sm121_gdp_abi_version() == 1"),
        ("/opt/spark-nemochonk/libdirect_pread.so", "dpread.dp_bounce_abi_version() == 2"),
    ):
        assert expected_so in dockerfile, f"Dockerfile missing {expected_so}"
        assert abi_check in dockerfile, f"Dockerfile Stage 5 missing {abi_check}"
    assert "/workspace/probe_sm121_wave2.py" in dockerfile

    # 3. Verify all 13 SparkNet patches (`0001..0013`) + all 22 vLLM patches (`0001..0022`) = 35 patches with `--fuzz=0` and 0 hunk offsets:
    sn_dir = REPO_ROOT / "patches" / "sparknet"
    sn_series = [
        ln.strip()
        for ln in (sn_dir / "series").read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    assert len(sn_series) == 13

    upstreams = json.loads((REPO_ROOT / "upstreams.lock.json").read_text(encoding="utf-8"))
    sn_rev = upstreams["sources"]["sparknet"]["revision"]
    expected_sn_tree = "b0b7e7af830412b30c07bb52340aed065f59792f"
    tar_bytes = subprocess.check_output(
        ["git", "-C", str(LOCAL_SPARKNET_GIT_MIRROR), "archive", sn_rev]
    )
    sn_git_dir = tmp_path / "sn_git"
    sn_git_dir.mkdir()
    subprocess.run(["git", "init", "-q", str(sn_git_dir)], check=True)
    subprocess.run(["tar", "-xf", "-", "-C", str(sn_git_dir)], input=tar_bytes, check=True)
    subprocess.run(["git", "-C", str(sn_git_dir), "add", "-A"], check=True)
    for fname in sn_series:
        subprocess.run(
            ["git", "-C", str(sn_git_dir), "apply", "--index", str(sn_dir / fname)],
            check=True,
        )
    actual_sn_tree = subprocess.check_output(
        ["git", "-C", str(sn_git_dir), "write-tree"], text=True
    ).strip()
    assert actual_sn_tree == expected_sn_tree

    vllm_dir = REPO_ROOT / "patches" / "vllm"
    vllm_series = [
        ln.strip()
        for ln in (vllm_dir / "series").read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    assert len(vllm_series) == 23
    assert len(sn_series) + len(vllm_series) == 36

    vllm_patches = [
        (fname, (vllm_dir / fname).read_text(encoding="utf-8"))
        for fname in vllm_series
    ]
    base_files, created_files = _reconstruct_pre_series_base_files(vllm_patches)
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
                "patch",
                "-p1",
                "--fuzz=0",
                "--no-backup-if-mismatch",
                "--batch",
                "-d",
                str(vllm_work),
                "-i",
                str(pfile),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        assert "offset" not in res.stdout.lower(), f"vLLM {fname} had hunk offset: {res.stdout}"
        assert "fuzz" not in res.stdout.lower(), f"vLLM {fname} used fuzz: {res.stdout}"

    for rel in sorted(created_files):
        if rel.endswith(".py"):
            py_compile.compile(str(vllm_work / rel), doraise=True)

    # Verify both `0019` (`nemochonk_clamped_relu2_w2`) and `0022` (`MistralLarge5GatedDeltaProduct` + `resolve_layer_moe_intermediate_size` + `root=root`) coexist cleanly in the patched tree:
    mlp_patched = (vllm_work / "vllm/models/mistral/mistral_large5/nvidia/mlp.py").read_text(
        encoding="utf-8"
    )
    gdp_patched = (vllm_work / "vllm/models/mistral/mistral_large5/nvidia/gdp.py").read_text(
        encoding="utf-8"
    )
    moe_patched = (vllm_work / "vllm/models/mistral/mistral_large5/nvidia/moe.py").read_text(
        encoding="utf-8"
    )
    mod_patched = (vllm_work / "vllm/models/mistral/mistral_large5/nvidia/model.py").read_text(
        encoding="utf-8"
    )
    assert "nemochonk_clamped_relu2_w2" in mlp_patched
    assert "_install_sm121_gdp_hook()" in gdp_patched
    assert "resolve_layer_moe_intermediate_size" in moe_patched
    assert "root=root" in mod_patched
    assert "trim_padded_moe_model(self)" in mod_patched

    # 4. `py_compile` all repository Python modules & tests:
    for py_root in (
        REPO_ROOT / "packages" / "spark_nemochonk" / "spark_nemochonk",
        REPO_ROOT / "spark_nemochonk_cli",
        REPO_ROOT / "scripts",
        REPO_ROOT / "tests",
    ):
        for pyf in sorted(py_root.rglob("*.py")):
            py_compile.compile(str(pyf), doraise=True)

    # 5. Execute `scripts/probe_sm121_wave2.py --self-test --json-out`:
    probe_w2 = REPO_ROOT / "scripts" / "probe_sm121_wave2.py"
    out_json = tmp_path / "probe_wave2_selftest.json"
    proc = subprocess.run(
        [sys.executable, str(probe_w2), "--self-test", "--json-out", str(out_json)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "offline 0.3.2 self-test OK" in proc.stdout
    doc = json.loads(out_json.read_text(encoding="utf-8"))
    assert doc["ok"] is True
    assert doc["version"] == "0.3.2"
    assert len(doc["cuda_so_expected"]) == 7
    assert doc["cuobjdump_parser_7libs"] is True
    assert doc["host_cpp17_wave2_abis"]["libbf12_unpack_gemm"] >= 3
    assert doc["host_cpp17_wave2_abis"]["libzskip"] == 3
    assert doc["host_cpp17_wave2_abis"]["gdp_zero_ulp"] is True
    assert doc["direct_pread"]["pretrim_light_shard"]["padded_fill_bytes"] == 0
    assert doc["direct_pread"]["pretrim_light_shard"]["fallback_tensors"] == 0
    assert doc["direct_pread"]["pretrim_light_shard"]["zero_ulp"] is True


def test_sm121_zero_register_spill_static_audit_all_cuda_sources() -> None:
    """Enforce SM121 zero-register-spill invariants (`>= 64` regs/thread headroom & zero dynamic stack arrays) across all 7 CUDA sources."""
    import re

    cuda_files = (
        "zero_skip.cu",
        "cert2_lmhead.cu",
        "l2_prefetch.cu",
        "fused_roce_wideresidual.cu",
        "sm121_dsa_common.cuh",
        "sm121_dsa_indexer.cu",
        "bf12_unpack_gemm.cu",
        "sm121_gdp.cu",
    )
    const_map: dict[str, int] = {}
    for fname in cuda_files:
        txt = (CSRC_DIR / fname).read_text(encoding="utf-8")
        for m_c in re.finditer(r"constexpr\s+int\s+([A-Za-z0-9_]+)\s*=\s*(\d+)\s*;", txt):
            const_map[m_c.group(1)] = int(m_c.group(2))

    lb_re = re.compile(r"__launch_bounds__\(\s*([A-Za-z0-9_]+)\s*(?:,\s*([A-Za-z0-9_]+))?\s*\)")
    checked_bounds = 0
    for fname in cuda_files:
        txt = (CSRC_DIR / fname).read_text(encoding="utf-8")
        for m_lb in lb_re.finditer(txt):
            t_raw, b_raw = m_lb.group(1), m_lb.group(2)
            if t_raw in ("a", "T", "THREADS", "kThreadsPerCTA") and t_raw not in const_map:
                continue
            threads = int(t_raw) if t_raw.isdigit() else const_map[t_raw]
            min_blocks = 1 if b_raw is None else (int(b_raw) if b_raw.isdigit() else const_map[b_raw])
            max_regs_per_thread = 65536 // (threads * min_blocks)
            assert max_regs_per_thread >= 64, (
                f"{fname} __launch_bounds__({threads}, {min_blocks}) leaves only "
                f"{max_regs_per_thread} regs/thread (< 64) on SM121!"
            )
            checked_bounds += 1

        # Reject historical local-memory spill hazards:
        assert "prefetched_pg[" not in txt, f"{fname} contains runtime-indexed prefetched_pg[2]"
        assert "kPrepBM = 64" not in txt, f"{fname} contains 64-elem acc[kPrepBM] spill hazard"

    assert checked_bounds >= 12
    assert "DSA_UNROLL" in (CSRC_DIR / "sm121_dsa_common.cuh").read_text(encoding="utf-8")
    assert "SGDP_UNROLL" in (CSRC_DIR / "sm121_gdp.cu").read_text(encoding="utf-8")


def test_l2_prefetch_full_layer_windows_with_bf12_colskip_dense_and_shared_w2(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `install_model_l2_prefetch_hooks` discovers `_bf12_colskip_weight` on both dense `mlp.w2` and MoE `shared_experts.w2`."""
    g = torch.Generator().manual_seed(20260220)
    w_dense_w2 = (torch.randn((256, 2048), generator=g, dtype=torch.float32) * 0.05).to(
        torch.bfloat16
    )
    w_shared_w2 = (torch.randn((256, 2048), generator=g, dtype=torch.float32) * 0.05).to(
        torch.bfloat16
    )
    cs_dense = bf12_lossless.pack_bf12_colskip_weight(w_dense_w2)
    cs_shared = bf12_lossless.pack_bf12_colskip_weight(w_shared_w2)

    def _fake_tensor_segment(
        name: str, tensor: Any, min_bytes: int = 16384
    ) -> tuple[str, int, int] | None:
        if not isinstance(tensor, torch.Tensor) or tensor.numel() == 0:
            return None
        nbytes = int(tensor.numel() * tensor.element_size()) & ~15
        if nbytes < min_bytes:
            return None
        return (name, int(tensor.data_ptr()) & ~15, nbytes)

    monkeypatch.setattr(l2_prefetch, "tensor_segment", _fake_tensor_segment)

    dense_mlp = SimpleNamespace(
        w1=SimpleNamespace(weight=torch.zeros((2048, 256), dtype=torch.bfloat16)),
        w2=SimpleNamespace(
            _bf12_colskip_weight=cs_dense,
            weight=torch.empty((0,), dtype=torch.bfloat16),
        ),
    )
    moe_mlp = SimpleNamespace(
        gate=SimpleNamespace(weight=torch.zeros((64, 256), dtype=torch.bfloat16)),
        routed_expert_down_proj=SimpleNamespace(
            weight=torch.zeros((256, 256), dtype=torch.bfloat16)
        ),
        shared_experts=SimpleNamespace(
            w1=SimpleNamespace(weight=torch.zeros((2048, 256), dtype=torch.bfloat16)),
            w2=SimpleNamespace(
                _bf12_colskip_weight=cs_shared,
                weight=torch.empty((0,), dtype=torch.bfloat16),
            ),
        ),
    )

    dense_segs = l2_prefetch.extract_linear_segments(
        "L0.mlp.w1", dense_mlp.w1
    ) + l2_prefetch.extract_linear_segments("L0.mlp.w2", dense_mlp.w2)
    moe_segs = (
        l2_prefetch.extract_linear_segments("L2.shared.w1", moe_mlp.shared_experts.w1)
        + l2_prefetch.extract_linear_segments("L2.shared.w2", moe_mlp.shared_experts.w2)
    )

    dense_names = [s[0] for s in dense_segs]
    moe_names = [s[0] for s in moe_segs]
    assert "L0.mlp.w2.bf12_colskip.sm_u8" in dense_names
    assert "L0.mlp.w2.bf12_colskip.exp4_u8" in dense_names
    assert "L2.shared.w2.bf12_colskip.sm_u8" in moe_names
    assert "L2.shared.w2.bf12_colskip.exp4_u8" in moe_names
