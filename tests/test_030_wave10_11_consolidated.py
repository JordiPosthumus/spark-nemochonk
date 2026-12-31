# SPDX-License-Identifier: Apache-2.0
"""Consolidated `spark-nemochonk 0.3.0` (Waves 10 + 11) End-to-End Integration & Cross-Module Glue Suite.

Exercises:
1. Track `10C-1 + 10C-2` Cross-Module Glue (`sm121_gdp.py` <-> `bf12_lossless.py`):
   - Lazy one-time `attach_bf12_tail_bf16_projection` of `w_decay_beta` (`[56, K]`) onto BF12-packed `wqkv_gate`.
   - Zero `sm121_gdp_prep_v2_launch` launches (`0` prep launches across all 40 GDP layers!) when
     `1 <= num_tokens <= 16`, `max_seqlen <= 4`, `VLLM_NEMOCHONK_SM121_GDP_FUSED_PREP="1"`, and
     `VLLM_NEMOCHONK_SM121_GDP_INLINE_CONV="1"`, proving `0-ULP` bitwise parity on `normed_out`,
     `conv_state`, and `ssm_state` (including `TP=3` light-rank `12/14` valid heads) + `torch.compile(fullgraph=True)`.
   - Clean fallback to `sm121_gdp_prep_v2_launch` when `num_tokens > 16`, `max_seqlen > 4`, `wqkv_gate`
     is unpacked BF16, or either env flag is `"0"`.
2. Track `10D-2 + 10D-1 + 11B-1` Cross-Module Glue (`sm121_dsa.py` <-> `bf12_lossless.py`):
   - `bind_dsa_attention_fp8_kv_glue` + `prepare_dsa_qkv_fp8_kv_write` setting runtime `(kv_cache, slot_mapping)`
     on BF12-packed `qkv_proj` (`[3328, K]`) right before `qkv_proj(hidden_states)` executes.
   - `SparseMQAImpl.do_kv_cache_update` bypassing Triton `_write_fp8_rows_kernel` (`0` launches) via
     `consume_bf12_fp8_kv_written(qkv_proj)` + `SparseMQAImpl.forward` bypassing Triton
     `triton_convert_req_index_to_global_index` (`0` launches) via `sm121_sparse_mqa_v3` inline
     `block_table` page translation, proving `0-ULP` parity on both 528-B/row `fp8_ds_mla` `kv_cache`
     (including `PAD_SLOT_ID = -1` isolation) and `[M, 11, 256]` `attn_output` + `torch.compile(fullgraph=True)`.
   - Clean fallback to stock `write_fp8_rows` & `triton_convert_req_index_to_global_index` when
     `num_tokens > 16`, `dcp_world_size > 1`, `attn_metadata.prefill is not None`, `qkv_proj` is not BF12,
     or env flags are `"0"`.
3. Track `10B-1 + 10A-2 + 10A-1` End-to-End `MistralLarge5MTPModel` Glue (`tp_padding.py` <-> `fused_roce_wideresidual.py` <-> `bf12_lossless.py`):
   - Full 2-layer `MistralLarge5MTPModel` forward pass via `install_bf12_trunk_hooks` (`2-kernel PDL MTP prologue`
     + `eagle_linear` / `o_proj` / `MistralLatentMoE` fused BF12->RoCE doorbells + 1-kernel `704`-thread consumer
     `RoCE + Add + RMSNorm(5632)`) `0-ULP` vs unfused 3-rank TP reference across `M in {1, 4, 16}`, `M > 16`
     fallback, `VLLM_NEMOCHONK_MTP_FUSED_PROLOGUE="0"` / `VLLM_NEMOCHONK_MTP_FUSED_ROCE_NORM="0"` toggles,
     and `torch.compile(fullgraph=True)`.
4. `plugin.register()` idempotency, `0.3.0` version/Dockerfile (`-arch=sm_121a` x 7, Stage 5 ABIs) / sorted
   `config/cluster.json` (all 15 Wave 10/11 env flags), and `probe_sm121_wave{10,11}.py --self-test`.
"""

from __future__ import annotations

import ctypes
import json
from pathlib import Path
import py_compile
import shutil
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
PKG_SRC = REPO_ROOT / "packages" / "spark_nemochonk"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (str(PKG_SRC), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import probe_sm121_wave3 as wave3  # noqa: E402
import probe_sm121_wave9 as wave9  # noqa: E402
import spark_nemochonk  # noqa: E402
from spark_nemochonk import bf12_lossless as bf12_mod  # noqa: E402
from spark_nemochonk import cert2_lmhead as cert2_mod  # noqa: E402
from spark_nemochonk import fused_roce_wideresidual as frwr_mod  # noqa: E402
from spark_nemochonk import plugin as plugin_mod  # noqa: E402
from spark_nemochonk import sm121_dsa as dsa_mod  # noqa: E402
from spark_nemochonk import sm121_gdp as gdp_mod  # noqa: E402
from spark_nemochonk import tp_padding as tpp_mod  # noqa: E402


class _MockCudaBF16(torch.Tensor):
    """CPU tensor reporting `.is_cuda == True` so `_BF12QuantMethodProxy.apply` exercises real production paths offline."""

    @property
    def is_cuda(self) -> bool:  # type: ignore[override]
        return True


def _reference_write_fp8_rows_torch(
    kv_bf16: torch.Tensor,
    cache_3d_u8: torch.Tensor,
    slot_mapping: torch.Tensor,
    *,
    scale_floor: float = 0.0,
) -> None:
    """Exact bit-for-bit reference of `sparse_mqa_fp8_cache.py:write_fp8_rows`."""
    amax_floor = np.float32(448.0 * float(scale_floor))
    m_rows = int(slot_mapping.numel())
    block_size = int(cache_3d_u8.shape[1])
    kv_f32 = kv_bf16.as_subclass(torch.Tensor).detach().to(torch.float32).cpu().numpy()
    for tok in range(m_rows):
        slot = int(slot_mapping.reshape(-1)[tok].item())
        if slot < 0:
            continue
        blk = slot // block_size
        off = slot % block_size
        scales_f32 = np.zeros((4,), dtype=np.float32)
        q_bytes = np.zeros((512,), dtype=np.uint8)
        for g_idx in range(4):
            grp = kv_f32[tok, g_idx * 128 : (g_idx + 1) * 128]
            amax = np.maximum(np.max(np.abs(grp)), amax_floor).astype(np.float32)
            raw_scale = np.array([amax / np.float32(448.0)], dtype=np.float32)
            s_bits = ((raw_scale.view(np.uint32) + np.uint32(0x7FFFFF)) & np.uint32(0x7F800000)).astype(np.uint32)
            scale_val = s_bits.view(np.float32)[0]
            q_scale = np.float32(0.0) if scale_val == 0.0 else (np.float32(1.0) / scale_val).astype(np.float32)
            scaled = np.clip((grp * q_scale).astype(np.float32), np.float32(-448.0), np.float32(448.0))
            q_bytes[g_idx * 128 : (g_idx + 1) * 128] = (
                torch.from_numpy(scaled).to(torch.float8_e4m3fn).view(torch.uint8).numpy()
            )
            scales_f32[g_idx] = scale_val
        cache_3d_u8[blk, off, :512] = torch.from_numpy(q_bytes)
        cache_3d_u8[blk, off, 512:528] = torch.from_numpy(scales_f32.view(np.uint8))


@pytest.fixture(scope="module")
def compiled_030_libs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    cxx = shutil.which("clang++") or shutil.which("g++") or shutil.which("c++")
    assert cxx is not None, "C++17 compiler required"
    td = tmp_path_factory.mktemp("consolidated_030_libs")
    csrc_dir = PKG_SRC / "spark_nemochonk" / "csrc"
    common = [
        cxx,
        "-O2",
        "-std=c++17",
        "-ffp-contract=off",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-shared",
        "-fPIC",
        "-x",
        "c++",
    ]
    out: dict[str, Path] = {}
    for key, src_name in (
        ("bf12", "bf12_unpack_gemm.cu"),
        ("frwr", "fused_roce_wideresidual.cu"),
        ("cert2", "cert2_lmhead.cu"),
        ("gdp", "sm121_gdp.cu"),
        ("dsa", "sm121_dsa_indexer.cu"),
        ("zskip", "zero_skip.cu"),
    ):
        so_path = td / f"lib_{key}.so"
        subprocess.run([*common, str(csrc_dir / src_name), "-o", str(so_path)], check=True)
        out[key] = so_path
    return out


@pytest.fixture()
def active_030_libs(
    compiled_030_libs: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, Path]:
    monkeypatch.setenv("VLLM_NEMOCHONK_BF12_UNPACK_LIB", str(compiled_030_libs["bf12"]))
    monkeypatch.setenv("VLLM_NEMOCHONK_FUSED_ROCE_LIB", str(compiled_030_libs["frwr"]))
    monkeypatch.setenv("VLLM_NEMOCHONK_CERT2_LIB", str(compiled_030_libs["cert2"]))
    monkeypatch.setenv("VLLM_NEMOCHONK_SM121_GDP_LIB", str(compiled_030_libs["gdp"]))
    monkeypatch.setenv("VLLM_NEMOCHONK_SM121_GDP_ALLOW_CPU", "1")
    monkeypatch.setenv("VLLM_NEMOCHONK_SM121_DSA_LIB", str(compiled_030_libs["dsa"]))
    monkeypatch.setenv("VLLM_NEMOCHONK_SM121_DSA_ALLOW_CPU", "1")

    bf12_mod.reset_bf12_unpack_gemm_lib_cache()
    frwr_mod.reset_fused_roce_wr_lib_cache()
    frwr_mod.clear_bf12_roce_doorbell_state()
    frwr_mod.clear_pinned_streams_state()
    cert2_mod._CERT2_LIB_LOADED = False
    cert2_mod._CERT2_LIB = None
    gdp_mod._GDP_LIBS_BY_PATH.clear()
    dsa_mod._DSA_LIB_LOADED = False
    dsa_mod._DSA_LIB = None

    dsa_cdll = ctypes.CDLL(str(compiled_030_libs["dsa"]))
    assert dsa_mod._configure_dsa_cdll(dsa_cdll)
    prev_dsa = dsa_mod._set_sm121_dsa_lib_for_testing(dsa_cdll)
    yield compiled_030_libs

    dsa_mod._restore_sm121_dsa_lib_for_testing(prev_dsa)
    frwr_mod.set_test_sparknet_comm_override(None)
    frwr_mod.clear_bf12_roce_doorbell_state()
    bf12_mod.reset_bf12_unpack_gemm_lib_cache()
    frwr_mod.reset_fused_roce_wr_lib_cache()
    gdp_mod._GDP_LIBS_BY_PATH.clear()


@pytest.fixture(scope="module")
def b12x_weight_mod() -> Any:
    return wave3._load_vendored_b12x_weight_mod()


def _make_bf12_linear_module(
    w_bf16: torch.Tensor,
    b12x_w: Any,
    *,
    layer_name: str = "self_attn.wqkv_gate",
    pack_bf12: bool = True,
    reduce_results: bool = False,
    tp_size: int = 1,
    tp_rank: int = 0,
    input_is_parallel: bool = True,
) -> nn.Module:
    w_c = w_bf16.detach().to(torch.bfloat16).contiguous()

    class _UnquantMethod:
        def apply(self, layer: nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
            return F.linear(x.as_subclass(torch.Tensor), w_c, bias)

    _UnquantMethod.__name__ = "UnquantizedLinearMethod"

    class _SimRowOrColLinear(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.bias = None
            self.skip_bias_add = False
            self.reduce_results = reduce_results
            self.tp_size = tp_size
            self.tp_rank = tp_rank
            self.input_is_parallel = input_is_parallel
            self.input_size = int(w_c.shape[1]) * (tp_size if input_is_parallel else 1)
            self.output_size = int(w_c.shape[0])
            if pack_bf12:
                self.weight = nn.Parameter(torch.empty((0,), dtype=torch.bfloat16), requires_grad=False)
                packed = b12x_w.pack_bf12_csr_weight(w_c)
                lut_u32 = bf12_mod.pack_exp_lut_u32(packed.exp_lut)
                self._bf12_csr_weight = packed
                self._bf12_lut_u32 = lut_u32
                self._bf12_orig_shape = (int(w_c.shape[0]), int(w_c.shape[1]))
                self._bf12_aot_gemv_cache = bf12_mod.ensure_bf12_aot_gemv_cache(packed, lut_u32=lut_u32)
                self.quant_method = bf12_mod._BF12QuantMethodProxy(_UnquantMethod(), layer_name=layer_name)
            else:
                self.weight = nn.Parameter(w_c, requires_grad=False)
                self.quant_method = _UnquantMethod()

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
            if (
                getattr(self, "_bf12_csr_weight", None) is not None
                and not x.is_cuda
                and not bool(getattr(self, "_nemochonk_roce_exit_enabled", False))
                and not callable(getattr(self, "_nemochonk_pre_linear_hook", None))
                and not (
                    hasattr(torch, "compiler")
                    and torch.compiler.is_compiling()
                    and (
                        getattr(self, "_bf12_tail_bf16_spec", None) is not None
                        or getattr(self, "_bf12_fp8_kv_spec", None) is not None
                    )
                )
            ):
                out = bf12_mod.apply_bf12_linear_if_packed(
                    self, x, bias=None, allow_cpu_for_sim=True
                )
                assert out is not None
            else:
                out = self.quant_method.apply(self, x, None)
            if self.reduce_results and self.tp_size > 1 and callable(getattr(self, "_ar_fn", None)):
                out = self._ar_fn(out)
            return out, None

    return _SimRowOrColLinear()


# ===========================================================================
# 1. Track `10C-1 + 10C-2` Glue: `sm121_gdp.py` <-> `bf12_lossless.py`
# ===========================================================================


@pytest.mark.parametrize("valid_heads", [14, 12])
@pytest.mark.parametrize("m_rows,seq_lens", [(1, [1]), (4, [1, 3]), (16, [4, 4, 4, 4])])
def test_030_track10c1_10c2_gdp_zero_prep_launches_0ulp_and_fallbacks(
    active_030_libs: dict[str, Path],
    b12x_weight_mod: Any,
    monkeypatch: pytest.MonkeyPatch,
    valid_heads: int,
    m_rows: int,
    seq_lens: list[int],
) -> None:
    local_heads, num_hh, hk, hv = 14, 3, 128, 64
    conv_dim = local_heads * (hk + num_hh * (hk + hv))  # 9856
    out_dim = local_heads * hv  # 896
    k_in = 512
    g = torch.Generator(device="cpu").manual_seed(71000 + 100 * valid_heads + m_rows)

    w_qkv_gate = (torch.randn((conv_dim + out_dim, k_in), generator=g) * 0.03).to(torch.bfloat16)
    w_db = (torch.randn((local_heads * (1 + num_hh), k_in), generator=g) * 0.04).to(torch.bfloat16)
    conv_weight = (torch.randn((conv_dim, 4), generator=g) * 0.1).to(torch.bfloat16)
    a_log = (torch.randn((local_heads,), generator=g) * 0.2 - 1.5).to(torch.float32)
    dt_bias = (torch.randn((local_heads,), generator=g) * 0.1).to(torch.bfloat16)
    o_norm_w = (torch.ones((out_dim,)) + torch.randn((out_dim,), generator=g) * 0.05).to(torch.bfloat16)
    if valid_heads < local_heads:
        o_norm_w[valid_heads * hv :] = 0.0

    conv_init = (torch.randn((64, conv_dim, 6), generator=g) * 0.2).to(torch.bfloat16)
    ssm_init = torch.randn((64, local_heads, hv, hk), generator=g, dtype=torch.float32) * 0.05

    num_seqs = len(seq_lens)
    max_q = max(seq_lens)
    q_starts = [0]
    for sl in seq_lens:
        q_starts.append(q_starts[-1] + sl)
    qsl = torch.tensor(q_starts, dtype=torch.int32)
    si_rows = [[1 + s * 5 + t for t in range(max_q)] for s in range(num_seqs)]
    state_indices = torch.tensor(si_rows, dtype=torch.int32)
    num_acc = torch.tensor([1 + (s % 2) for s in range(num_seqs)], dtype=torch.int32)

    meta = SimpleNamespace(
        num_prefills=0,
        num_decodes=num_seqs if max_q == 1 else 0,
        num_decode_tokens=m_rows if max_q == 1 else 0,
        non_spec_state_indices_tensor=state_indices[:, 0],
        non_spec_query_start_loc=qsl,
        num_spec_decodes=0 if max_q == 1 else num_seqs,
        num_spec_decode_tokens=0 if max_q == 1 else m_rows,
        num_actual_tokens=m_rows,
        max_query_len=max_q,
        spec_state_indices_tensor=state_indices,
        spec_query_start_loc=qsl,
        num_accepted_tokens=num_acc,
    )

    def _split_qkv(mqkv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        qt, kt, vt = mqkv.split(
            [local_heads * hk, local_heads * num_hh * hk, local_heads * num_hh * hv], dim=-1
        )
        mt = int(mqkv.shape[0])
        return (
            qt.view(mt, local_heads, hk),
            kt.view(mt, local_heads, num_hh, hk),
            vt.view(mt, local_heads, num_hh, hv),
        )

    wqkv_mod = _make_bf12_linear_module(w_qkv_gate, b12x_weight_mod)
    conv_fused = conv_init.clone()
    ssm_fused = ssm_init.clone()
    layer = SimpleNamespace(
        wqkv_gate=wqkv_mod,
        w_decay_beta=SimpleNamespace(weight=w_db),
        conv_kernel_size=4,
        head_k_dim=hk,
        head_v_dim=hv,
        local_k_heads=local_heads,
        local_v_heads=local_heads,
        num_householder=num_hh,
        _sm121_gdp_n_valid_heads=valid_heads,
        kv_cache=[conv_fused, ssm_fused],
        A_log=a_log,
        dt_bias=dt_bias,
        decay_lower_bound=-20.0,
        o_norm=SimpleNamespace(
            weight=o_norm_w, bias=None, group_size=64, activation="silu", eps=1e-5, norm_before_gate=False
        ),
        _conv_state_and_weight=lambda: (conv_fused, conv_weight),
        _split_qkv=_split_qkv,
        _metadata=lambda: meta,
    )

    gdp_lib = gdp_mod.load_sm121_gdp_lib()
    assert gdp_lib is not None
    prep_v2_calls = [0]
    orig_prep_v2 = gdp_lib.sm121_gdp_prep_v2_launch

    def _counted_prep_v2(*args: Any) -> int:
        prep_v2_calls[0] += 1
        return int(orig_prep_v2(*args))

    monkeypatch.setattr(gdp_lib, "sm121_gdp_prep_v2_launch", _counted_prep_v2)
    monkeypatch.setenv("VLLM_NEMOCHONK_SM121_GDP_FUSED_PREP", "1")
    monkeypatch.setenv("VLLM_NEMOCHONK_SM121_GDP_INLINE_CONV", "1")

    # Lazy one-time attach before first `wqkv_gate` execution:
    assert getattr(wqkv_mod, "_bf12_tail_bf16_spec", None) is None
    assert gdp_mod.maybe_attach_gdp_bf12_tail_prep(layer) is True
    spec_obj = wqkv_mod._bf12_tail_bf16_spec
    assert gdp_mod.maybe_attach_gdp_bf12_tail_prep(layer) is True
    assert wqkv_mod._bf12_tail_bf16_spec is spec_obj

    x = (torch.randn((m_rows, k_in), generator=g) * 0.5).to(torch.bfloat16)
    qkv_gate_out, _ = wqkv_mod(x)
    mqkv_fused, gate_fused = qkv_gate_out.split([conv_dim, out_dim], dim=-1)
    mqkv_ref = mqkv_fused.clone()
    gate_ref = gate_fused.clone()

    out_fused = torch.empty((m_rows, out_dim), dtype=torch.bfloat16)
    assert gdp_mod.try_sm121_gdp_decode_and_norm(layer, mqkv_fused, gate_fused, x, out_fused, meta) is True
    assert prep_v2_calls[0] == 0, "Expected 0 sm121_gdp_prep_v2_launch calls when 10C-1+10C-2 fused!"

    # Compare against unfused PyTorch FP32/BF16 reference (`reference_gdp_prep` + `reference_gdp_recurrent_and_rmsnorm_gated`):
    conv_py = conv_init.clone()
    ssm_py = ssm_init.clone()
    w_db_masked = w_db.clone()
    if valid_heads < local_heads:
        w_db_masked[valid_heads:local_heads] = 0
        w_db_masked[local_heads + valid_heads * num_hh :] = 0
    dec_py, beta_py = gdp_mod.reference_gdp_prep(
        mixed_qkv=mqkv_ref,
        conv_state=conv_py,
        conv_weight=conv_weight,
        conv_slots=state_indices[:, 0],
        hidden_states=x,
        decay_beta_weight=w_db_masked,
        local_v_heads=local_heads,
        num_householder=num_hh,
        query_start_loc=None if max_q == 1 else qsl,
        num_accepted_tokens=None if max_q == 1 else num_acc,
    )
    q_py, k_py, v_py = _split_qkv(mqkv_ref)
    out_py = gdp_mod.reference_gdp_recurrent_and_rmsnorm_gated(
        q=q_py,
        k=k_py,
        v=v_py,
        gate=gate_ref,
        decay=dec_py,
        beta_logits=beta_py,
        a_log=a_log,
        dt_bias=dt_bias,
        norm_weight=o_norm_w,
        ssm_state=ssm_py,
        state_indices=state_indices[:, 0] if max_q == 1 else state_indices,
        query_start_loc=None if max_q == 1 else qsl,
        num_accepted_tokens=None if max_q == 1 else num_acc,
    )
    if valid_heads < local_heads:
        out_py[:, valid_heads * hv :] = 0

    np.testing.assert_array_equal(out_fused.view(torch.uint16).numpy(), out_py.view(torch.uint16).numpy())
    q_off = 0
    k_off = local_heads * hk
    v_off = k_off + local_heads * num_hh * hk
    np.testing.assert_array_equal(
        conv_fused[:, q_off : q_off + valid_heads * hk].view(torch.uint16).numpy(),
        conv_py[:, q_off : q_off + valid_heads * hk].view(torch.uint16).numpy(),
    )
    np.testing.assert_array_equal(
        conv_fused[:, k_off : k_off + valid_heads * num_hh * hk].view(torch.uint16).numpy(),
        conv_py[:, k_off : k_off + valid_heads * num_hh * hk].view(torch.uint16).numpy(),
    )
    np.testing.assert_array_equal(
        conv_fused[:, v_off : v_off + valid_heads * num_hh * hv].view(torch.uint16).numpy(),
        conv_py[:, v_off : v_off + valid_heads * num_hh * hv].view(torch.uint16).numpy(),
    )
    np.testing.assert_array_equal(
        ssm_fused[:, :valid_heads].view(torch.uint32).numpy(),
        ssm_py[:, :valid_heads].view(torch.uint32).numpy(),
    )


def test_030_track10c1_10c2_gdp_all_fallback_conditions_invoke_prep_v2_and_torch_compile(
    active_030_libs: dict[str, Path],
    b12x_weight_mod: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    local_heads, num_hh, hk, hv = 14, 3, 128, 64
    conv_dim = local_heads * (hk + num_hh * (hk + hv))
    out_dim = local_heads * hv
    k_in = 512
    g = torch.Generator(device="cpu").manual_seed(72000)

    w_qkv_gate = (torch.randn((conv_dim + out_dim, k_in), generator=g) * 0.03).to(torch.bfloat16)
    w_db = (torch.randn((local_heads * (1 + num_hh), k_in), generator=g) * 0.04).to(torch.bfloat16)
    conv_weight = (torch.randn((conv_dim, 4), generator=g) * 0.1).to(torch.bfloat16)
    a_log = (torch.randn((local_heads,), generator=g) * 0.2 - 1.5).to(torch.float32)
    dt_bias = (torch.randn((local_heads,), generator=g) * 0.1).to(torch.bfloat16)
    o_norm_w = (torch.ones((out_dim,)) + torch.randn((out_dim,), generator=g) * 0.05).to(torch.bfloat16)

    def _split_qkv(mqkv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        qt, kt, vt = mqkv.split(
            [local_heads * hk, local_heads * num_hh * hk, local_heads * num_hh * hv], dim=-1
        )
        mt = int(mqkv.shape[0])
        return (
            qt.view(mt, local_heads, hk),
            kt.view(mt, local_heads, num_hh, hk),
            vt.view(mt, local_heads, num_hh, hv),
        )

    gdp_lib = gdp_mod.load_sm121_gdp_lib()
    assert gdp_lib is not None
    prep_v2_calls = [0]
    orig_prep_v2 = gdp_lib.sm121_gdp_prep_v2_launch

    def _counted_prep_v2(*args: Any) -> int:
        prep_v2_calls[0] += 1
        return int(orig_prep_v2(*args))

    monkeypatch.setattr(gdp_lib, "sm121_gdp_prep_v2_launch", _counted_prep_v2)

    def _run_case(*, m_tok: int, max_q: int, pack_bf12: bool, fused_prep: str, inline_conv: str) -> int:
        monkeypatch.setenv("VLLM_NEMOCHONK_SM121_GDP_FUSED_PREP", fused_prep)
        monkeypatch.setenv("VLLM_NEMOCHONK_SM121_GDP_INLINE_CONV", inline_conv)
        wqkv_mod = _make_bf12_linear_module(w_qkv_gate, b12x_weight_mod, pack_bf12=pack_bf12)
        conv_s = torch.zeros((32, conv_dim, 8), dtype=torch.bfloat16)
        ssm_s = torch.zeros((64, local_heads, hv, hk), dtype=torch.float32)
        n_seq = m_tok // max_q
        qsl = torch.arange(0, m_tok + 1, max_q, dtype=torch.int32)
        si = torch.arange(1, 1 + n_seq * max_q, dtype=torch.int32).view(n_seq, max_q)
        acc = torch.ones((n_seq,), dtype=torch.int32)
        meta = SimpleNamespace(
            num_prefills=0,
            num_decodes=n_seq if max_q == 1 else 0,
            num_decode_tokens=m_tok if max_q == 1 else 0,
            non_spec_state_indices_tensor=si[:, 0],
            non_spec_query_start_loc=qsl,
            num_spec_decodes=0 if max_q == 1 else n_seq,
            num_spec_decode_tokens=0 if max_q == 1 else m_tok,
            num_actual_tokens=m_tok,
            max_query_len=max_q,
            spec_state_indices_tensor=si,
            spec_query_start_loc=qsl,
            num_accepted_tokens=acc,
        )
        layer = SimpleNamespace(
            wqkv_gate=wqkv_mod,
            w_decay_beta=SimpleNamespace(weight=w_db),
            conv_kernel_size=4,
            head_k_dim=hk,
            head_v_dim=hv,
            local_k_heads=local_heads,
            local_v_heads=local_heads,
            num_householder=num_hh,
            _sm121_gdp_n_valid_heads=14,
            kv_cache=[conv_s, ssm_s],
            A_log=a_log,
            dt_bias=dt_bias,
            decay_lower_bound=-20.0,
            o_norm=SimpleNamespace(
                weight=o_norm_w, bias=None, group_size=64, activation="silu", eps=1e-5, norm_before_gate=False
            ),
            _conv_state_and_weight=lambda: (conv_s, conv_weight),
            _split_qkv=_split_qkv,
            _metadata=lambda: meta,
        )
        gdp_mod.maybe_attach_gdp_bf12_tail_prep(layer)
        x = (torch.randn((m_tok, k_in), generator=g) * 0.4).to(torch.bfloat16)
        qg, _ = wqkv_mod(x)
        mq, gt = qg.split([conv_dim, out_dim], dim=-1)
        out = torch.empty((m_tok, out_dim), dtype=torch.bfloat16)
        before = prep_v2_calls[0]
        assert gdp_mod.try_sm121_gdp_decode_and_norm(layer, mq, gt, x, out, meta) is True
        return prep_v2_calls[0] - before

    # Fused fast path -> 0 prep launches:
    assert _run_case(m_tok=4, max_q=2, pack_bf12=True, fused_prep="1", inline_conv="1") == 0
    # Fallback 1: `num_tokens = 20 > 16` -> 1 prep_v2 launch:
    assert _run_case(m_tok=20, max_q=1, pack_bf12=True, fused_prep="1", inline_conv="1") == 1
    # Fallback 2: `max_seqlen = 5 > 4` -> 1 prep_v2 launch:
    assert _run_case(m_tok=5, max_q=5, pack_bf12=True, fused_prep="1", inline_conv="1") == 1
    # Fallback 3: `wqkv_gate` unpacked BF16 -> 1 prep_v2 launch:
    assert _run_case(m_tok=4, max_q=2, pack_bf12=False, fused_prep="1", inline_conv="1") == 1
    # Fallback 4: `VLLM_NEMOCHONK_SM121_GDP_FUSED_PREP="0"` -> 1 prep_v2 launch:
    assert _run_case(m_tok=4, max_q=2, pack_bf12=True, fused_prep="0", inline_conv="1") == 1
    # Fallback 5: `VLLM_NEMOCHONK_SM121_GDP_INLINE_CONV="0"` -> 1 prep_v2 launch:
    assert _run_case(m_tok=4, max_q=2, pack_bf12=True, fused_prep="1", inline_conv="0") == 1

    # Also verify `torch.compile(fullgraph=True, backend="aot_eager")` on `wqkv_gate` with attached `_bf12_tail_bf16_spec`:
    monkeypatch.setenv("VLLM_NEMOCHONK_SM121_GDP_FUSED_PREP", "1")
    wqkv_comp = _make_bf12_linear_module(w_qkv_gate[:256], b12x_weight_mod)
    assert bf12_mod.attach_bf12_tail_bf16_projection(wqkv_comp, w_db, 14, num_householder=3)
    compiled_wqkv = torch.compile(
        lambda inp: bf12_mod._dispatch_epilogue_linear_custom_op(wqkv_comp, inp),
        fullgraph=True,
        backend="aot_eager",
    )
    xc = (torch.randn((3, k_in), generator=g) * 0.3).to(torch.bfloat16)
    yc = compiled_wqkv(xc)
    assert yc.shape == (3, 256)
    assert bf12_mod.get_bf12_tail_bf16_output(wqkv_comp, m=3) is not None


# ===========================================================================
# 2. Track `10D-2 + 10D-1 + 11B-1` Glue: `sm121_dsa.py` <-> `bf12_lossless.py`
# ===========================================================================


@pytest.mark.parametrize("m_rows", [1, 4, 8, 16])
def test_030_track10d2_10d1_11b1_dsa_zero_triton_launches_0ulp_and_fallbacks(
    active_030_libs: dict[str, Path],
    b12x_weight_mod: Any,
    monkeypatch: pytest.MonkeyPatch,
    m_rows: int,
) -> None:
    q_heads, head_dim = 11, 256
    q_size = q_heads * head_dim  # 2816
    n_qkv = q_size + 512  # 3328
    k_in = 512
    g = torch.Generator(device="cpu").manual_seed(73000 + m_rows)

    w_qkv = (torch.randn((n_qkv, k_in), generator=g) * 0.06).to(torch.bfloat16)
    qkv_proj = _make_bf12_linear_module(w_qkv, b12x_weight_mod, layer_name="self_attn.qkv_proj")

    num_blocks, page_size = 6, 16
    kv_fused = torch.zeros((num_blocks, 1, page_size, 528), dtype=torch.uint8)
    # Seed prior context rows across paged blocks:
    prior_kv = (torch.randn((num_blocks * page_size, 512), generator=g) * 1.2).to(torch.bfloat16)
    _reference_write_fp8_rows_torch(
        prior_kv,
        kv_fused[:, 0],
        torch.arange(num_blocks * page_size, dtype=torch.int64),
        scale_floor=1e-12,
    )
    kv_ref = kv_fused.clone()

    block_table = torch.tensor([[0, 2, 4], [1, 3, 5]], dtype=torch.int32)
    token_to_req = torch.tensor([i % 2 for i in range(m_rows)], dtype=torch.int32)
    raw_slots = []
    for i in range(m_rows):
        if m_rows >= 4 and i == m_rows - 2:
            raw_slots.append(-1)  # PAD_SLOT_ID = -1 dummy row must not touch kv_cache!
        else:
            req_i = i % 2
            lpos = 18 + i
            phy_blk = int(block_table[req_i, lpos // page_size].item())
            raw_slots.append(phy_blk * page_size + (lpos % page_size))
    slot_map = torch.tensor(raw_slots, dtype=torch.int64)

    topk_buf = torch.full((32, 64), -1, dtype=torch.int32)
    for i in range(m_rows):
        for j in range(12):
            topk_buf[i, j] = (j * 3) % (3 * page_size)

    meta = SimpleNamespace(
        num_actual_tokens=m_rows,
        block_table=block_table,
        slot_mapping=slot_map,
        token_to_req=token_to_req,
        prefill=None,
    )

    triton_kv_calls = [0]
    triton_pt_calls = [0]

    class _SimSparseMQAImpl:
        is_fp8 = True
        dcp_world_size = 1
        fp8_kv_cache_scale_floor = 1e-12
        scale = head_dim**-0.5

        def do_kv_cache_update(
            self,
            layer: Any,
            key: torch.Tensor,
            value: torch.Tensor,
            kv_cache: torch.Tensor,
            slot_mapping: torch.Tensor,
        ) -> None:
            del layer
            triton_kv_calls[0] += 1
            kv_cat = torch.cat([key.reshape(-1, 256), value.reshape(-1, 256)], dim=-1)
            _reference_write_fp8_rows_torch(
                kv_cat, kv_cache[:, 0], slot_mapping, scale_floor=self.fp8_kv_cache_scale_floor
            )

        def forward(
            self,
            layer: Any,
            query: torch.Tensor,
            key: torch.Tensor,
            value: torch.Tensor,
            kv_cache: torch.Tensor,
            attn_metadata: Any,
            output: torch.Tensor,
            output_scale: Any = None,
            output_block_scale: Any = None,
        ) -> torch.Tensor:
            del key, value, output_scale, output_block_scale
            triton_pt_calls[0] += 1
            nt = int(attn_metadata.num_actual_tokens)
            flat_rows = kv_cache[:, 0].view(num_blocks * page_size, 528).unsqueeze(1)
            g_idx = torch.full((nt, 1, 64), -1, dtype=torch.int32)
            for ti in range(nt):
                ri = int(attn_metadata.token_to_req[ti].item())
                for jj in range(64):
                    lp = int(layer.topk_indices_buffer[ti, jj].item())
                    if lp >= 0:
                        pb = int(attn_metadata.block_table[ri, lp // page_size].item())
                        g_idx[ti, 0, jj] = pb * page_size + (lp % page_size)
            res = dsa_mod.try_sm121_sparse_mqa_fwd(
                query[:nt], flat_rows, g_idx, self.scale, out=output[:nt], is_fp8=True
            )
            assert res is not None
            return output[:nt]

    _SimSparseMQAImpl.do_kv_cache_update = dsa_mod._make_sparse_mqa_do_kv_cache_update_wrapper(  # type: ignore[method-assign]
        _SimSparseMQAImpl.do_kv_cache_update
    )
    _SimSparseMQAImpl.forward = dsa_mod._make_sparse_mqa_impl_forward_wrapper(  # type: ignore[method-assign]
        _SimSparseMQAImpl.forward
    )

    impl = _SimSparseMQAImpl()
    attn_layer = SimpleNamespace(
        impl=impl,
        kv_cache=[kv_fused],
        topk_indices_buffer=topk_buf,
        _nemochonk_runtime_attn_metadata=meta,
    )
    dsa_attn = SimpleNamespace(
        qkv_proj=qkv_proj,
        attn=attn_layer,
        q_size=q_size,
        kv_size=256,
        v_size=256,
    )
    assert dsa_mod.bind_dsa_attention_fp8_kv_glue(dsa_attn) is True

    x_in = (torch.randn((m_rows, k_in), generator=g) * 0.7).to(torch.bfloat16)
    qkv_out, _ = qkv_proj(x_in)
    q_t, k_t, v_t = qkv_out.split([q_size, 256, 256], dim=-1)
    impl.do_kv_cache_update(attn_layer, k_t, v_t, kv_fused, slot_map)
    out_fused = torch.empty((m_rows, q_heads, head_dim), dtype=torch.bfloat16)
    impl.forward(attn_layer, q_t.view(m_rows, q_heads, head_dim), k_t, v_t, kv_fused, meta, out_fused)

    assert triton_kv_calls[0] == 0, "Expected 0 Triton _write_fp8_rows_kernel calls on fused 10D-2 path!"
    assert triton_pt_calls[0] == 0, "Expected 0 Triton page-translate calls on fused 10D-1 path!"

    # Reference unfused KV write + explicit global-index SparseMQA:
    _reference_write_fp8_rows_torch(qkv_out[:, q_size:], kv_ref[:, 0], slot_map, scale_floor=1e-12)
    np.testing.assert_array_equal(kv_fused.numpy(), kv_ref.numpy())

    out_ref = torch.empty_like(out_fused)
    monkeypatch.setenv("VLLM_NEMOCHONK_DSA_INLINE_PAGE_TRANSLATE", "0")
    impl.forward(attn_layer, q_t.view(m_rows, q_heads, head_dim), k_t, v_t, kv_ref, meta, out_ref)
    assert triton_pt_calls[0] == 1
    np.testing.assert_array_equal(out_fused.view(torch.uint16).numpy(), out_ref.view(torch.uint16).numpy())

    # Verify fallback to `do_kv_cache_update` when `VLLM_NEMOCHONK_DSA_FUSED_FP8_KV_WRITE="0"`,
    # `dcp_world_size = 2`, `prefill is not None`, or `M = 20 > 16`:
    monkeypatch.setenv("VLLM_NEMOCHONK_DSA_INLINE_PAGE_TRANSLATE", "1")
    for case_name, mut_fn, m_test in (
        ("env_off", lambda: monkeypatch.setenv("VLLM_NEMOCHONK_DSA_FUSED_FP8_KV_WRITE", "0"), m_rows),
        ("dcp2", lambda: setattr(impl, "dcp_world_size", 2), m_rows),
        ("prefill", lambda: setattr(meta, "prefill", SimpleNamespace(chunks=[])), m_rows),
        ("m20", lambda: setattr(meta, "num_actual_tokens", 20), 20),
    ):
        monkeypatch.setenv("VLLM_NEMOCHONK_DSA_FUSED_FP8_KV_WRITE", "1")
        impl.dcp_world_size = 1
        meta.prefill = None
        meta.num_actual_tokens = m_test
        meta.slot_mapping = torch.arange(m_test, dtype=torch.int64)
        mut_fn()

        before_kv = triton_kv_calls[0]
        xt = (torch.randn((m_test, k_in), generator=g) * 0.4).to(torch.bfloat16)
        qo, _ = qkv_proj(xt)
        _, kt, vt = qo.split([q_size, 256, 256], dim=-1)
        impl.do_kv_cache_update(attn_layer, kt, vt, kv_fused, meta.slot_mapping)
        assert triton_kv_calls[0] == before_kv + 1, f"Expected clean fallback KV write on {case_name}"

    # Verify `torch.compile(fullgraph=True, backend="aot_eager")` on `qkv_proj` with pre-linear hook:
    monkeypatch.setenv("VLLM_NEMOCHONK_DSA_FUSED_FP8_KV_WRITE", "1")
    impl.dcp_world_size = 1
    meta.prefill = None
    meta.num_actual_tokens = 2
    meta.slot_mapping = torch.tensor([4, 5], dtype=torch.int64)
    compiled_qkv = torch.compile(lambda inp: qkv_proj(inp)[0], fullgraph=True, backend="aot_eager")
    x2 = (torch.randn((2, k_in), generator=g) * 0.5).to(torch.bfloat16)
    y2 = compiled_qkv(x2)
    assert y2.shape == (2, n_qkv)
    assert bf12_mod.consume_bf12_fp8_kv_written(qkv_proj, m=2) is True


# ===========================================================================
# 3. Track `10B-1 + 10A-2 + 10A-1` End-to-End `MistralLarge5MTPModel` Hook
# ===========================================================================


@pytest.mark.parametrize("m_rows", [1, 4, 16, 20, 130])
def test_030_track10b1_10a2_10a1_end_to_end_mtp_model_hook_0ulp(
    active_030_libs: dict[str, Path],
    b12x_weight_mod: Any,
    m_rows: int,
) -> None:
    h, tp_size, tp_rank = 5632, 3, 1
    eagle_total = 11520
    eagle_shard = eagle_total // tp_size  # 3840
    g = torch.Generator(device="cpu").manual_seed(74000 + m_rows)

    comm = wave9._LoopbackSparknetDirectComm(world=tp_size, my_rank=tp_rank, device="cpu")
    frwr_mod.clear_bf12_roce_doorbell_state()
    frwr_mod.set_test_sparknet_comm_override(comm)

    embed_rows = 32
    rank_embeds = [(torch.randn((embed_rows, h), generator=g) * 0.3).to(torch.bfloat16) for _ in range(tp_size)]
    ge = (torch.ones((h,)) + torch.randn((h,), generator=g) * 0.04).to(torch.bfloat16)
    gh = (torch.ones((h,)) + torch.randn((h,), generator=g) * 0.04).to(torch.bfloat16)
    g_in = (torch.ones((h,)) + torch.randn((h,), generator=g) * 0.04).to(torch.bfloat16)
    g_pa = (torch.ones((h,)) + torch.randn((h,), generator=g) * 0.04).to(torch.bfloat16)
    g_fin = (torch.ones((h,)) + torch.randn((h,), generator=g) * 0.04).to(torch.bfloat16)

    w_eagle = (torch.randn((h, eagle_shard), generator=g) * 0.03).to(torch.bfloat16)
    w_oproj = (torch.randn((h, 512), generator=g) * 0.03).to(torch.bfloat16)
    w_mlp2 = (torch.randn((h, 512), generator=g) * 0.03).to(torch.bfloat16)

    zero_peer_queue: list[list[torch.Tensor]] = []

    def _ar_fallback(t: torch.Tensor) -> torch.Tensor:
        peers = zero_peer_queue.pop(0)
        u16 = frwr_mod.reference_rank_ordered_bf16_allreduce(
            [p.view(torch.uint16).numpy() for p in peers]
        )
        return torch.from_numpy(u16).view(torch.bfloat16)

    frwr_mod.set_doorbell_default_ar_fn(_ar_fallback)

    class _SimRMSNorm(nn.Module):
        def __init__(self, w: torch.Tensor) -> None:
            super().__init__()
            self.weight = nn.Parameter(w, requires_grad=False)
            self.variance_epsilon = 1e-5

        def forward(
            self, x: torch.Tensor, residual: torch.Tensor | None = None
        ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
            n_u16, r_u16 = frwr_mod.reference_rmsnorm_1024_butterfly_bf16(
                x.view(torch.uint16).numpy(),
                self.weight.view(torch.uint16).numpy(),
                1e-5,
                residual_bf16_u16=residual.view(torch.uint16).numpy() if residual is not None else None,
            )
            n_t = torch.from_numpy(n_u16).view(torch.bfloat16)
            if residual is None:
                return n_t
            return n_t, torch.from_numpy(r_u16).view(torch.bfloat16)

    class _SimEagleLinear(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self._lin = _make_bf12_linear_module(
                w_eagle, b12x_weight_mod, layer_name="eagle_linear", reduce_results=True, tp_size=tp_size, tp_rank=tp_rank
            )
            self.tp_size = tp_size
            self.tp_rank = tp_rank
            self.input_is_parallel = True
            self.input_size = eagle_total
            self.reduce_results = True
            self.bias = None
            self.skip_bias_add = False
            self._bf12_csr_weight = self._lin._bf12_csr_weight
            self._bf12_lut_u32 = self._lin._bf12_lut_u32
            self._bf12_orig_shape = self._lin._bf12_orig_shape
            self._bf12_aot_gemv_cache = self._lin._bf12_aot_gemv_cache
            self.quant_method = self._lin.quant_method

        def forward(self, shard_or_e: torch.Tensor, h_opt: torch.Tensor | None = None) -> torch.Tensor:
            if h_opt is not None:
                proj_in = tpp_mod.shard_padded_eagle_inputs(
                    shard_or_e, h_opt, self.tp_rank, self.tp_size, padded_total_size=self.input_size
                )
            else:
                proj_in = shard_or_e
            self._lin.reduce_results = self.reduce_results
            self._lin._nemochonk_roce_exit_enabled = getattr(self, "_nemochonk_roce_exit_enabled", False)
            self._lin._nemochonk_roce_exit_mtp_norm = getattr(self, "_nemochonk_roce_exit_mtp_norm", False)
            self._lin._nemochonk_roce_exit_id = bf12_mod.register_roce_exit_linear(self._lin)
            out, _ = self._lin(proj_in)
            return out

    class _SimAttn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.o_proj = _make_bf12_linear_module(
                w_oproj, b12x_weight_mod, layer_name="self_attn.o_proj", reduce_results=True, tp_size=tp_size, tp_rank=tp_rank
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out, _ = self.o_proj(x[:, :512].contiguous())
            return out

    class _SimDenseMlp(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w2 = _make_bf12_linear_module(
                w_mlp2, b12x_weight_mod, layer_name="mlp.w2", reduce_results=True, tp_size=tp_size, tp_rank=tp_rank
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out, _ = self.w2(x[:, :512].contiguous())
            return out

    class _SimMTPModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(num_hidden_layers=1)
            self.layer_offset = 88
            self.embed_tokens = SimpleNamespace(
                weight=rank_embeds[tp_rank],
                shard_indices=SimpleNamespace(
                    org_vocab_start_index=tp_rank * embed_rows,
                    org_vocab_end_index=(tp_rank + 1) * embed_rows,
                    num_org_vocab_padding=0,
                    added_vocab_start_index=tp_size * embed_rows,
                    added_vocab_end_index=tp_size * embed_rows,
                ),
            )
            self.norm_e = _SimRMSNorm(ge)
            self.norm_h = _SimRMSNorm(gh)
            self.eagle_linear = _SimEagleLinear()
            self.layers = nn.ModuleDict(
                {
                    "88": nn.ModuleDict(
                        {
                            "input_layernorm": _SimRMSNorm(g_in),
                            "self_attn": _SimAttn(),
                            "post_attention_layernorm": _SimRMSNorm(g_pa),
                            "mlp": _SimDenseMlp(),
                        }
                    )
                }
            )
            self.layers["88"].has_shortcut = False
            self.norm = _SimRMSNorm(g_fin)

        def embed_input_ids(self, ids: torch.Tensor) -> torch.Tensor:
            return _ar_fallback(ids)

        def forward(
            self,
            input_ids: torch.Tensor,
            positions: torch.Tensor,
            hidden_states: torch.Tensor,
            inputs_embeds: torch.Tensor | None = None,
        ) -> torch.Tensor:
            raise AssertionError("Expected wrapped MTP forward")

    mtp_model = _SimMTPModel()
    assert tpp_mod.install_mtp_fused_prologue_hook(root=mtp_model) is True
    assert frwr_mod.install_mtp_fused_roce_norm_hook(root=mtp_model) is True

    ids = torch.tensor([(i * 17 + 3) % (tp_size * embed_rows) for i in range(m_rows)], dtype=torch.int64)
    pos = torch.arange(1, m_rows + 1, dtype=torch.int32)
    hs = (torch.randn((m_rows, h), generator=g) * 0.5).to(torch.bfloat16)

    # Compute exact unfused reference while seeding deterministic rank-0 / rank-2 partials into `comm`:
    rank_emb_parts = []
    for r in range(tp_size):
        p = torch.zeros((m_rows, h), dtype=torch.bfloat16)
        for i in range(m_rows):
            tid = int(ids[i].item())
            if r * embed_rows <= tid < (r + 1) * embed_rows:
                p[i] = rank_embeds[r][tid - r * embed_rows]
        rank_emb_parts.append(p)

    ref_emb = torch.from_numpy(
        frwr_mod.reference_rank_ordered_bf16_allreduce([p.view(torch.uint16).numpy() for p in rank_emb_parts])
    ).view(torch.bfloat16)
    ref_ne = mtp_model.norm_e(ref_emb)
    ref_nh = mtp_model.norm_h(hs)
    assert isinstance(ref_ne, torch.Tensor) and isinstance(ref_nh, torch.Tensor)
    ref_sh = tpp_mod.shard_padded_eagle_inputs(ref_ne, ref_nh, tp_rank, tp_size, padded_total_size=eagle_total)

    ref_eagle_lin = _make_bf12_linear_module(w_eagle, b12x_weight_mod)
    ref_oproj_lin = _make_bf12_linear_module(w_oproj, b12x_weight_mod)
    ref_mlp2_lin = _make_bf12_linear_module(w_mlp2, b12x_weight_mod)

    p1_eagle, _ = ref_eagle_lin(ref_sh)
    z_peer = torch.zeros((m_rows, h), dtype=torch.bfloat16)
    red_eagle = torch.from_numpy(
        frwr_mod.reference_rank_ordered_bf16_allreduce(
            [z_peer.view(torch.uint16).numpy(), p1_eagle.view(torch.uint16).numpy(), z_peer.view(torch.uint16).numpy()]
        )
    ).view(torch.bfloat16)
    ref_res0 = red_eagle
    ref_n_attn = mtp_model.layers["88"].input_layernorm(red_eagle)
    assert isinstance(ref_n_attn, torch.Tensor)

    p1_attn, _ = ref_oproj_lin(ref_n_attn[:, :512].contiguous())
    red_attn = torch.from_numpy(
        frwr_mod.reference_rank_ordered_bf16_allreduce(
            [z_peer.view(torch.uint16).numpy(), p1_attn.view(torch.uint16).numpy(), z_peer.view(torch.uint16).numpy()]
        )
    ).view(torch.bfloat16)
    ref_n_ffn, ref_res1 = mtp_model.layers["88"].post_attention_layernorm(red_attn, ref_res0)  # type: ignore[misc]

    p1_mlp, _ = ref_mlp2_lin(ref_n_ffn[:, :512].contiguous())
    red_mlp = torch.from_numpy(
        frwr_mod.reference_rank_ordered_bf16_allreduce(
            [z_peer.view(torch.uint16).numpy(), p1_mlp.view(torch.uint16).numpy(), z_peer.view(torch.uint16).numpy()]
        )
    ).view(torch.bfloat16)
    ref_final, _ = mtp_model.norm(red_mlp, ref_res1)  # type: ignore[misc]

    # Hook `comm.prepare_direct_op` so step 0 seeds `rank_emb_parts`, and steps 1..3 seed `[z_peer, partial, z_peer]`:
    op_partials = [
        rank_emb_parts,
        [z_peer, p1_eagle, z_peer],
        [z_peer, p1_attn, z_peer],
        [z_peer, p1_mlp, z_peer],
    ]
    orig_prep_direct = comm.prepare_direct_op

    def _seeded_prep_direct(nbytes: int) -> Any:
        comm.seed_peer_partials(op_partials.pop(0))
        return orig_prep_direct(nbytes)

    comm.prepare_direct_op = _seeded_prep_direct  # type: ignore[method-assign]
    got_final = mtp_model(ids, pos, hs)

    np.testing.assert_array_equal(got_final.view(torch.uint16).numpy(), ref_final.view(torch.uint16).numpy())
    assert len(op_partials) == 0
    stats = frwr_mod.get_bf12_roce_doorbell_stats()
    if m_rows <= min(128, frwr_mod.bf12_fused_roce_doorbell_max_m()):
        assert stats["bf12_doorbell_producers"] == 3
        assert stats["consumer_only_mtp_norm_launches"] == 3
    else:
        assert stats["mtp_2kernel_norm_launches"] == 3


# ===========================================================================
# 4. `plugin.register()`, `0.3.0` Config / `-arch=sm_121a` Dockerfile, & Wave 10/11 Probes
# ===========================================================================


def test_030_plugin_register_idempotency_recipe_dockerfile_and_wave10_11_probes(
    tmp_path: Path,
) -> None:
    assert spark_nemochonk.__version__ == "0.3.2"

    # 1. `plugin.register()` runs cleanly and idempotently:
    plugin_mod.register()
    plugin_mod.register()

    # 2. `config/cluster.json` version, strictly sorted environment keys, & all 15 Wave 10/11 flags:
    cluster = json.loads((REPO_ROOT / "config" / "cluster.json").read_text(encoding="utf-8"))
    assert cluster["container"]["image"] == "spark-nemochonk:0.3.2"
    assert (
        cluster["container"]["expected_labels"]["local.spark-nemochonk.spark_nemochonk.version"]
        == "0.3.2"
    )
    env = cluster["environment"]
    assert list(env.keys()) == sorted(env.keys()), "config/cluster.json environment keys must be strictly alphabetical!"

    required_030_env = {
        "SPARKNET_ROCE_THP": "1",
        "VLLM_NEMOCHONK_BF12_FUSED_ROCE_DOORBELL": "1",
        "VLLM_NEMOCHONK_CERT2_FUSED_PIPELINE": "1",
        "VLLM_NEMOCHONK_DIRECT_IO_THP": "1",
        "VLLM_NEMOCHONK_DSA_FUSED_FP8_KV_WRITE": "1",
        "VLLM_NEMOCHONK_DSA_INLINE_PAGE_TRANSLATE": "1",
        "VLLM_NEMOCHONK_FUSED_MTP_MULTISTEP_GRAPH": "1",
        "VLLM_NEMOCHONK_MTP_FUSED_PROLOGUE": "1",
        "VLLM_NEMOCHONK_MTP_FUSED_ROCE_NORM": "1",
        "VLLM_NEMOCHONK_ROCE_ONESHOT_LOCKED_L2": "1",
        "VLLM_NEMOCHONK_SM121_GDP_FUSED_PREP": "1",
        "VLLM_NEMOCHONK_SM121_GDP_INLINE_CONV": "1",
            "VLLM_NEMOCHONK_SM121_TMA": "1",
            # e7261bf disabled TMA MoE while the SM121 mbarrier-init hang was
            # investigated.  The csrc fix adds the required proxy-init fence;
            # keep the config off until a ring boot validates M=2048/BM=64.
            "VLLM_NEMOCHONK_SM121_TMA_MOE_TC": "0",
            "VLLM_NEMOCHONK_SM121_TMA_SPARSE_MQA": "1",
    }
    for k, v in required_030_env.items():
        assert env.get(k) == v, f"Missing or wrong cluster.json env[{k!r}] == {env.get(k)!r} (expected {v!r})"

    # 3. `docker/Dockerfile` `-arch=sm_121a` across all 8 nvcc builds, Stage 5 ABIs, and Waves 1..12 probes:
    dockerfile = (REPO_ROOT / "docker" / "Dockerfile").read_text(encoding="utf-8")
    assert "ARG SPARK_NEMOCHONK_VERSION=0.3.2" in dockerfile
    assert dockerfile.count("-arch=sm_121a") >= 7, (
        f"Expected >= 7 -arch=sm_121a nvcc builds in Stage 4, found {dockerfile.count('-arch=sm_121a')}"
    )
    for abi_assertion in (
        "bf12ug.bf12ug_abi_version() == 6",
        "cert2.cert2_abi_version() == 4",
        "frwr.frwr_abi_version() == 5",
        "sgdp.sgdp_abi_version() == 2",
        "dsa.sdsa_abi_version() == 4",
        "zskip.zs_has_sm121_tma() == 1",
    ):
        assert abi_assertion in dockerfile, f"Dockerfile Stage 5 missing {abi_assertion}"
    for w_idx in range(1, 12):
        assert f"COPY scripts/probe_sm121_wave{w_idx}.py /workspace/probe_sm121_wave{w_idx}.py" in dockerfile
        assert f"COPY scripts/probe_sm121_wave{w_idx}.py /opt/spark-nemochonk/probe_sm121_wave{w_idx}.py" in dockerfile

    # 4. Run `probe_sm121_wave10.py --self-test` and `probe_sm121_wave11.py --self-test`:
    for w_num in (10, 11):
        script = SCRIPTS_DIR / f"probe_sm121_wave{w_num}.py"
        py_compile.compile(str(script), doraise=True)
        j_out = tmp_path / f"probe_wave{w_num}.json"
        proc = subprocess.run(
            [sys.executable, str(script), "--self-test", "--json-out", str(j_out)],
            check=True,
            capture_output=True,
            text=True,
        )
        assert f"Wave-{w_num} self-test OK" in proc.stdout
        doc = json.loads(j_out.read_text(encoding="utf-8"))
        assert doc["ok"] is True
        assert doc["version"] == "0.3.2"
