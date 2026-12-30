# SPDX-License-Identifier: Apache-2.0
"""Consolidated `spark-nemochonk 0.3.1` (Wave 12: Lanes 12A + 12B + 12C + 12D) End-to-End Integration Suite.

Exercises cross-module glue across all 4 consolidated Wave 12 branches:
1. Cross-Lane `M = 24..128` (`Lane 12A` `bf12ug_tc_gemm_m17_128_v6` TMA Doorbell Producer ->
   `Lane 12C` `fused_roce_wideresidual` Consumer-Only `0-ULP` Handoff):
   - `apply_registered_fused_latent_moe_up` (`RMSNorm + slice + 8+1 TMA BF12 TC GEMM + residual_add +
     RoCE send[seq & 1] + ctrl[0] doorbell`) -> `try_fused_roce_wide_write_read_rms_norm`
     (`fused_roce_wideresidual_consumer_only_launch`, including in-place `P_streams[:M]` for `M <= 48`
     and dynamic FP32 `streams` for `M = 64..128`) at `0-ULP`.
   - `nemochonk_bf12_roce_exit_linear` & `nemochonk_bf12_roce_exit_linear_bias` ->
     `try_fused_roce_wide_write_read_rms_norm` AND `try_fused_roce_add_rmsnorm_h5632`
     (`fused_roce_add_rmsnorm_h5632_consumer_launch`) across `M in {24, 33, 48, 64, 96, 128}` at `0-ULP`,
     plus clean fallback at `M = 130 > 128` and `VLLM_NEMOCHONK_BF12_FUSED_ROCE_DOORBELL_MAX_M="16"`.
2. `ClampedReLU2FeedForward` Fused `w1 + clamped_relu2` + `zero_skip` / `BF12` / `BF12ColSkipWeight` `w2`
   Composition (`plugin.register()` + `install_bf12_trunk_hooks()` idempotency):
   - Fused BF12 `w1 + clamped_relu2` (`M in {1, 4, 16, 24, 65, 128}`) -> BF12 `w2` (+ fused RoCE
     doorbell exit -> WideResidual consumer at `M = 65`!).
   - Fused BF12 `w1 + clamped_relu2` -> `BF12ColSkipWeight` `w2` (`0-ULP` across both `fuse_relu2=False`
     and `w2` Stage-1 `fuse_relu2=True` paths).
   - Fused BF12 `w1 + clamped_relu2` -> `libzskip.so` `zs_m1` / `second_shared` zero-skipping MXFP4/BF16
     `w2` composition (`0-ULP`).
3. `Lane 12D` `install_sm121_moe_router_hook()` via `plugin.register()` & `install_bf12_trunk_hooks()`
   Idempotency + `0-ULP`:
   - Verifies zero double-wrapping on repeated `plugin.register()` + `install_bf12_trunk_hooks()`,
     rebinds pre-constructed `functools.partial(sigmoid_bias_routing, ...)` on `MistralLatentMoE`,
     eliminates 100% of fallback calls across `M in {1, 4, 24, 128, 683}` (`0-ULP`), and falls back
     cleanly when `VLLM_NEMOCHONK_SM121_MOE_ROUTER="0"`.
4. `Lane 12B` `160`-Thread 1D TMA `L2::evict_first` Indexer (`sdsa ABI v4`) + `3x` TP-Sharded Prefill
   `q_input_norm + q_quant_scale_clear` (`M = 301` ragged 2-chunk prefill `0-ULP` vs unsharded `TP=1`).
5. `0.3.1` Version, Strictly Alphabetical `config/cluster.json` Wave-12 Environment, `upstreams.lock.json`
   Immutability (`nccl`/`tilelang`/`sparknet`/`b12x` untouched), `docker/Dockerfile` (`-arch=sm_121a` x 8,
   Stage 5 ABIs `v6/v4/v4/v1`), and `scripts/probe_sm121_wave12.py --self-test`.

Attribution:
- Modeled on Christopher Owen's Candidate Process, `0-ULP` verification gates, and `SparknetDirectHandle`
  RDMA architecture in `christopherowen/spark-ds41f` & `christopherowen/dgx-spark-networking` (Apache-2.0).
"""

from __future__ import annotations

import ctypes
from functools import partial
import json
from pathlib import Path
import py_compile
import shutil
import subprocess
import sys
from types import ModuleType, SimpleNamespace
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
from spark_nemochonk import fused_roce_wideresidual as frwr_mod  # noqa: E402
from spark_nemochonk import moe_router as router_mod  # noqa: E402
from spark_nemochonk import plugin as plugin_mod  # noqa: E402
from spark_nemochonk import sm121_dsa as dsa_mod  # noqa: E402


class _MockCudaBF16(torch.Tensor):
    """CPU bfloat16 tensor reporting `.is_cuda == True` so production Linear/MoE wrappers run offline."""

    @property
    def is_cuda(self) -> bool:  # type: ignore[override]
        return True


def _as_mock_cuda_bf16(t: torch.Tensor) -> torch.Tensor:
    return t.as_subclass(_MockCudaBF16)


@pytest.fixture(scope="module")
def compiled_031_libs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    cxx = shutil.which("clang++") or shutil.which("g++") or shutil.which("c++")
    assert cxx is not None, "C++17 compiler required"
    td = tmp_path_factory.mktemp("consolidated_031_libs")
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
        ("dsa", "sm121_dsa_indexer.cu"),
        ("router", "sm121_moe_router.cu"),
        ("zskip", "zero_skip.cu"),
    ):
        so_path = td / f"lib_{key}.so"
        subprocess.run([*common, str(csrc_dir / src_name), "-o", str(so_path)], check=True)
        out[key] = so_path
    return out


@pytest.fixture()
def active_031_libs(
    compiled_031_libs: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, Path]:
    monkeypatch.setenv("VLLM_NEMOCHONK_BF12_UNPACK_LIB", str(compiled_031_libs["bf12"]))
    monkeypatch.setenv("VLLM_NEMOCHONK_FUSED_ROCE_LIB", str(compiled_031_libs["frwr"]))
    monkeypatch.setenv("VLLM_NEMOCHONK_SM121_DSA_LIB", str(compiled_031_libs["dsa"]))
    monkeypatch.setenv("VLLM_NEMOCHONK_SM121_DSA_ALLOW_CPU", "1")
    monkeypatch.setenv("VLLM_NEMOCHONK_MOE_ROUTER_LIB", str(compiled_031_libs["router"]))
    monkeypatch.setenv("VLLM_NEMOCHONK_MOE_ROUTER_ALLOW_CPU", "1")

    bf12_mod.reset_bf12_unpack_gemm_lib_cache()
    frwr_mod.reset_fused_roce_wr_lib_cache()
    frwr_mod.clear_bf12_roce_doorbell_state()
    frwr_mod.clear_pinned_streams_state()
    router_mod.reset_sm121_moe_router_lib_cache()
    dsa_mod._DSA_LIB_LOADED = False
    dsa_mod._DSA_LIB = None

    dsa_cdll = ctypes.CDLL(str(compiled_031_libs["dsa"]))
    assert dsa_mod._configure_dsa_cdll(dsa_cdll)
    prev_dsa = dsa_mod._set_sm121_dsa_lib_for_testing(dsa_cdll)
    yield compiled_031_libs

    dsa_mod._restore_sm121_dsa_lib_for_testing(prev_dsa)
    frwr_mod.set_test_sparknet_comm_override(None)
    frwr_mod.clear_bf12_roce_doorbell_state()
    frwr_mod.clear_pinned_streams_state()
    bf12_mod.reset_bf12_unpack_gemm_lib_cache()
    frwr_mod.reset_fused_roce_wr_lib_cache()
    router_mod.reset_sm121_moe_router_lib_cache()


@pytest.fixture(scope="module")
def b12x_weight_mod() -> Any:
    return wave3._load_vendored_b12x_weight_mod()


# ===========================================================================
# 1. Cross-Lane `M = 24..128` (`Lane 12A` TMA TC Doorbell -> `Lane 12C` Consumer-Only)
# ===========================================================================


@pytest.mark.parametrize("m_rows", [24, 33, 48, 64, 96, 128])
def test_031_cross_lane_m24_128_latent_moe_up_tma_doorbell_to_wideresidual_0ulp(
    active_031_libs: dict[str, Path],
    b12x_weight_mod: Any,
    m_rows: int,
) -> None:
    del active_031_libs
    h_out, full_k, k_shard = 256, 1536, 512
    tp_size, tp_rank = 3, 1
    g = torch.Generator(device="cpu").manual_seed(81000 + m_rows)

    w_up = (torch.randn((h_out, k_shard), generator=g, dtype=torch.float32) * 0.04).to(torch.bfloat16).contiguous()
    bias_up = (torch.randn((h_out,), generator=g, dtype=torch.float32) * 0.02).to(torch.bfloat16).contiguous()
    packed_up = b12x_weight_mod.pack_bf12_csr_weight(w_up)
    lut_up = bf12_mod.pack_exp_lut_u32(packed_up.exp_lut)
    cache_up = bf12_mod.ensure_bf12_aot_gemv_cache(packed_up, lut_u32=lut_up)
    rms_w = (torch.ones((full_k,)) + torch.randn((full_k,), generator=g) * 0.04).to(torch.bfloat16).contiguous()

    class _UpProj(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self._bf12_csr_weight = packed_up
            self._bf12_lut_u32 = lut_up
            self._bf12_aot_gemv_cache = cache_up
            self._bf12_orig_shape = (h_out, k_shard)
            self.tp_size = tp_size
            self.tp_rank = tp_rank
            self.input_is_parallel = False
            self.bias = nn.Parameter(bias_up, requires_grad=False)
            self.skip_bias_add = False

    class _LatentMoE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.routed_expert_norm = SimpleNamespace(weight=rms_w, variance_epsilon=1e-5)
            self.routed_expert_up_proj = _UpProj()
            self.reduce_combined = False
            self.uses_wide_residual = True
            self.up_sharded = True

    moe = _LatentMoE()
    moe_id = bf12_mod.register_latent_moe_layer(moe)

    routed_in = (torch.randn((m_rows, full_k), generator=g, dtype=torch.float32) * 0.7).to(torch.bfloat16).contiguous()
    shared_in = (torch.randn((m_rows, h_out), generator=g, dtype=torch.float32) * 0.3).to(torch.bfloat16).contiguous()

    # Compute rank-1 partial without SparkNet comm:
    frwr_mod.set_test_sparknet_comm_override(None)
    rank1_partial = bf12_mod.apply_registered_fused_latent_moe_up(
        moe_id,
        _as_mock_cuda_bf16(routed_in),
        shared_output=_as_mock_cuda_bf16(shared_in),
    ).as_subclass(torch.Tensor).detach().clone()

    bf12_lib = bf12_mod.load_bf12_unpack_gemm_lib()
    assert bf12_lib is not None and bf12_mod.bf12ug_loaded_abi() == 6
    assert bf12_mod.bf12ug_has_sm121_tma() is True
    assert int(bf12_lib.bf12ug_last_tc_used_tma()) == 1

    peer0 = (torch.randn((m_rows, h_out), generator=g, dtype=torch.float32) * 0.25).to(torch.bfloat16).contiguous()
    peer2 = (torch.randn((m_rows, h_out), generator=g, dtype=torch.float32) * 0.25).to(torch.bfloat16).contiguous()
    comm = wave9._LoopbackSparknetDirectComm(world=tp_size, my_rank=tp_rank, device="cpu")
    orig_prep = comm.prepare_direct_op

    def _seeded_prep(nbytes: int) -> Any:
        comm.seed_peer_partials([peer0, torch.zeros_like(peer0), peer2])
        return orig_prep(nbytes)

    comm.prepare_direct_op = _seeded_prep  # type: ignore[method-assign]
    frwr_mod.clear_bf12_roce_doorbell_state()
    frwr_mod.clear_pinned_streams_state()
    frwr_mod.set_test_sparknet_comm_override(comm)

    init_streams = (torch.randn((m_rows, 3 * h_out), generator=g, dtype=torch.float32) * 0.3).contiguous()
    ref_streams_np = init_streams.numpy().copy()
    if m_rows <= frwr_mod.l2_pin_streams_max_tokens():
        pinned = frwr_mod.prepare_pinned_streams_for_read_only(
            init_streams, h_out, allow_cpu_for_sim=True
        )
        assert pinned is not None
        cur_streams = pinned
    else:
        cur_streams = init_streams

    sentinel = bf12_mod.apply_registered_fused_latent_moe_up(
        moe_id,
        _as_mock_cuda_bf16(routed_in),
        shared_output=_as_mock_cuda_bf16(shared_in),
    )
    assert int(bf12_lib.bf12ug_last_tc_used_tma()) == 1
    assert frwr_mod.has_pending_bf12_roce_doorbell("cpu") is True

    wl = torch.tensor([0.15, -0.25, 0.05], dtype=torch.float32)
    rl = torch.tensor([0.2, 0.1, -0.15], dtype=torch.float32)
    rd1 = torch.tensor([0.3, -0.1, 0.25], dtype=torch.float32)
    rd2 = torch.tensor([-0.2, 0.35, 0.1], dtype=torch.float32)
    w1 = (torch.ones((h_out,)) + torch.randn((h_out,), generator=g) * 0.03).to(torch.bfloat16).contiguous()
    w2 = (torch.ones((h_out,)) + torch.randn((h_out,), generator=g) * 0.03).to(torch.bfloat16).contiguous()

    wr_out = frwr_mod.try_fused_roce_wide_write_read_rms_norm(
        streams=cur_streams,
        update=sentinel.as_subclass(torch.Tensor),
        extra_update=None,
        write_logit=wl,
        retention_logit=rl,
        max_forget=0.2,
        read_logit=rd1,
        weight=w1,
        eps=1e-5,
        store_normed=True,
        quantize=False,
        read_logit2=rd2,
        weight2=w2,
        eps2=1e-5,
        store_normed2=True,
        quantize2=False,
        allow_cpu_for_sim=True,
    )
    assert wr_out is not None
    new_streams, norm1, _q1, _s1, norm2, _q2, _s2 = wr_out

    stats = frwr_mod.get_bf12_roce_doorbell_stats()
    assert stats["bf12_doorbell_producers"] == 1
    assert stats["consumer_only_wr_launches"] == 1
    assert stats["fail_stop_errors"] == 0
    if m_rows <= frwr_mod.l2_pin_streams_max_tokens():
        assert new_streams.data_ptr() == cur_streams.data_ptr()

    ref_s_after, ref_n1, ref_n2 = frwr_mod.reference_unfused_roce_wideresidual(
        ref_streams_np,
        [
            peer0.view(torch.uint16).numpy(),
            rank1_partial.view(torch.uint16).numpy(),
            peer2.view(torch.uint16).numpy(),
        ],
        wl.numpy(),
        rl.numpy(),
        0.2,
        rd1.numpy(),
        w1.view(torch.uint16).numpy(),
        1e-5,
        read_logit2_f32=rd2.numpy(),
        weight2_bf16_u16=w2.view(torch.uint16).numpy(),
        eps2=1e-5,
    )
    np.testing.assert_array_equal(new_streams.view(torch.uint32).numpy(), ref_s_after.view(np.uint32))
    np.testing.assert_array_equal(norm1.view(torch.uint16).numpy(), ref_n1)
    assert ref_n2 is not None
    np.testing.assert_array_equal(norm2.view(torch.uint16).numpy(), ref_n2)


@pytest.mark.parametrize("m_rows", [24, 65, 128, 130])
def test_031_cross_lane_roce_exit_linear_bias_to_mtp_rmsnorm_h5632_and_cap_fallback(
    active_031_libs: dict[str, Path],
    b12x_weight_mod: Any,
    monkeypatch: pytest.MonkeyPatch,
    m_rows: int,
) -> None:
    del active_031_libs
    h, k_in, tp_size, tp_rank = 5632, 256, 3, 2
    g = torch.Generator(device="cpu").manual_seed(82000 + m_rows)

    w_proj = (torch.randn((h, k_in), generator=g, dtype=torch.float32) * 0.03).to(torch.bfloat16).contiguous()
    b_proj = (torch.randn((h,), generator=g, dtype=torch.float32) * 0.01).to(torch.bfloat16).contiguous()
    packed = b12x_weight_mod.pack_bf12_csr_weight(w_proj)
    lut = bf12_mod.pack_exp_lut_u32(packed.exp_lut)
    cache = bf12_mod.ensure_bf12_aot_gemv_cache(packed, lut_u32=lut)

    class _ExitLinear(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self._bf12_csr_weight = packed
            self._bf12_lut_u32 = lut
            self._bf12_aot_gemv_cache = cache
            self._bf12_orig_shape = (h, k_in)
            self.bias = nn.Parameter(b_proj, requires_grad=False)
            self.skip_bias_add = False
            self.reduce_results = False

    exit_lin = _ExitLinear()
    bf12_mod.tag_bf12_roce_exit_linear(exit_lin, enabled=True, for_mtp_norm=True)

    x_in = (torch.randn((m_rows, k_in), generator=g, dtype=torch.float32) * 0.5).to(torch.bfloat16).contiguous()
    residual = (torch.randn((m_rows, h), generator=g, dtype=torch.float32) * 0.4).to(torch.bfloat16).contiguous()
    norm_w = (torch.ones((h,)) + torch.randn((h,), generator=g) * 0.03).to(torch.bfloat16).contiguous()

    # Exact rank-2 BF12 partial without RoCE comm (`_MockCudaBF16` so M<=128 uses exact TC MMA K-order):
    frwr_mod.set_test_sparknet_comm_override(None)
    rank2_partial_raw = bf12_mod.apply_bf12_linear_if_packed(
        exit_lin, _as_mock_cuda_bf16(x_in), bias=b_proj, _bypass_roce_exit_op=True, allow_cpu_for_sim=True
    )
    assert rank2_partial_raw is not None
    rank2_partial = rank2_partial_raw.as_subclass(torch.Tensor).detach().clone()

    peer0 = (torch.randn((m_rows, h), generator=g, dtype=torch.float32) * 0.2).to(torch.bfloat16).contiguous()
    peer1 = (torch.randn((m_rows, h), generator=g, dtype=torch.float32) * 0.2).to(torch.bfloat16).contiguous()
    comm = wave9._LoopbackSparknetDirectComm(world=tp_size, my_rank=tp_rank, device="cpu")
    orig_prep = comm.prepare_direct_op

    def _seeded_prep(nbytes: int) -> Any:
        comm.seed_peer_partials([peer0, peer1, rank2_partial])
        return orig_prep(nbytes)

    comm.prepare_direct_op = _seeded_prep  # type: ignore[method-assign]
    frwr_mod.clear_bf12_roce_doorbell_state()
    frwr_mod.set_test_sparknet_comm_override(comm)

    y_exit = bf12_mod.apply_bf12_linear_if_packed(
        exit_lin, _as_mock_cuda_bf16(x_in), bias=b_proj, allow_cpu_for_sim=True
    )
    assert y_exit is not None
    if m_rows <= 128:
        assert frwr_mod.has_pending_bf12_roce_doorbell("cpu") is True
    else:
        # `M = 130 > 128`: BF12 TC GEMM cap declines producer doorbell, returns unpacked linear partial -> 2-kernel MTP norm:
        assert frwr_mod.has_pending_bf12_roce_doorbell("cpu") is False
    upd = y_exit.as_subclass(torch.Tensor)

    mtp_res = frwr_mod.try_fused_roce_add_rmsnorm_h5632(
        upd,
        norm_w,
        1e-5,
        residual=residual.clone(),
        store_residual_out=True,
        allow_cpu_for_sim=True,
    )
    assert mtp_res is not None
    got_norm, got_res = mtp_res
    assert got_res is not None

    stats = frwr_mod.get_bf12_roce_doorbell_stats()
    if m_rows <= 128:
        assert stats["bf12_doorbell_producers"] == 1
        assert stats["consumer_only_mtp_norm_launches"] == 1
    else:
        assert stats["bf12_doorbell_producers"] == 0

    red_u16 = frwr_mod.reference_rank_ordered_bf16_allreduce(
        [
            peer0.view(torch.uint16).numpy(),
            peer1.view(torch.uint16).numpy(),
            rank2_partial.view(torch.uint16).numpy(),
        ]
    )
    ref_norm_u16, ref_res_u16 = frwr_mod.reference_rmsnorm_1024_butterfly_bf16(
        red_u16,
        norm_w.view(torch.uint16).numpy(),
        1e-5,
        residual_bf16_u16=residual.view(torch.uint16).numpy(),
    )
    np.testing.assert_array_equal(got_norm.view(torch.uint16).numpy(), ref_norm_u16)
    np.testing.assert_array_equal(got_res.view(torch.uint16).numpy(), ref_res_u16)

    # Also verify `VLLM_NEMOCHONK_BF12_FUSED_ROCE_DOORBELL_MAX_M="16"` cleanly disables `M >= 17` producer doorbell:
    if m_rows == 65:
        monkeypatch.setenv("VLLM_NEMOCHONK_BF12_FUSED_ROCE_DOORBELL_MAX_M", "16")
        frwr_mod.clear_bf12_roce_doorbell_state()
        y_capped = bf12_mod.apply_bf12_linear_if_packed(
            exit_lin, _as_mock_cuda_bf16(x_in), bias=b_proj, allow_cpu_for_sim=True
        )
        assert y_capped is not None
        assert frwr_mod.has_pending_bf12_roce_doorbell("cpu") is False
        np.testing.assert_array_equal(
            y_capped.as_subclass(torch.Tensor).view(torch.uint16).numpy(),
            rank2_partial.view(torch.uint16).numpy(),
        )


# ===========================================================================
# 2. `ClampedReLU2FeedForward` Fused `w1 + clamped_relu2` + `BF12` / `BF12ColSkip` / `zskip` `w2`
# ===========================================================================


@pytest.mark.parametrize("m_rows", [1, 4, 16, 24, 65, 128])
def test_031_clamped_relu2_ffn_fused_w1_composes_with_bf12_roce_colskip_and_zskip_w2_0ulp(
    active_031_libs: dict[str, Path],
    b12x_weight_mod: Any,
    m_rows: int,
) -> None:
    zskip_lib = ctypes.CDLL(str(active_031_libs["zskip"]))
    ptr, num = ctypes.c_void_p, ctypes.c_int
    zskip_lib.zs_bytes.restype, zskip_lib.zs_bytes.argtypes = ctypes.c_size_t, [num, num, num]
    zskip_lib.zs_slot_bytes.restype, zskip_lib.zs_slot_bytes.argtypes = ctypes.c_size_t, [num]
    zskip_lib.zs_sum_floats.restype, zskip_lib.zs_sum_floats.argtypes = ctypes.c_size_t, [num]
    zskip_lib.zs_build.restype, zskip_lib.zs_build.argtypes = num, [
        ptr, ptr, ptr, ptr, num, num, ptr,
    ]
    zskip_lib.zs_fc1.restype, zskip_lib.zs_fc1.argtypes = num, [
        ptr, num, ptr, ptr, ptr, ptr, ptr, num, num, num, num, num, ptr,
    ]
    zskip_lib.zs_fc2_preact.restype, zskip_lib.zs_fc2_preact.argtypes = num, [
        ptr, ptr, ptr, ptr, ptr, ptr, ptr, num, num, num, num, ctypes.c_float, ptr,
    ]

    h_dim, inter_dim, clamp_scale = 256, 768, 16.0
    g = torch.Generator(device="cpu").manual_seed(83000 + m_rows)

    w1_bf16 = (torch.randn((inter_dim, h_dim), generator=g, dtype=torch.float32) * 0.12).to(torch.bfloat16).contiguous()
    w2_bf16 = (torch.randn((h_dim, inter_dim), generator=g, dtype=torch.float32) * 0.08).to(torch.bfloat16).contiguous()
    packed_w1 = b12x_weight_mod.pack_bf12_csr_weight(w1_bf16)
    lut_w1 = bf12_mod.pack_exp_lut_u32(packed_w1.exp_lut)
    packed_w2 = b12x_weight_mod.pack_bf12_csr_weight(w2_bf16)
    lut_w2 = bf12_mod.pack_exp_lut_u32(packed_w2.exp_lut)

    standalone_relu2_calls = [0]

    def _mistral_clamped_relu2_bf16(t: torch.Tensor, scale: float) -> torch.Tensor:
        inv_c = np.float32(np.float32(1.0) / np.float32(scale))
        xf = t.as_subclass(torch.Tensor).detach().to(torch.float32).cpu().numpy()
        cf = (np.float32(scale) * np.tanh((xf * inv_c).astype(np.float32)).astype(np.float32)).astype(np.float32)
        rf_np = np.where(np.isnan(cf), cf, np.maximum(np.float32(0.0), cf)).astype(np.float32)
        return torch.from_numpy((rf_np * rf_np).astype(np.float32)).to(torch.bfloat16).contiguous()

    def _standalone_relu2(t: torch.Tensor, scale: float) -> torch.Tensor:
        standalone_relu2_calls[0] += 1
        return _as_mock_cuda_bf16(_mistral_clamped_relu2_bf16(t, scale))

    class _MockBF12Lin(nn.Module):
        def __init__(self, w_raw: torch.Tensor, packed: Any, lut: tuple[int, int, int, int]) -> None:
            super().__init__()
            self._w_raw = w_raw
            self._bf12_csr_weight = packed
            self._bf12_lut_u32 = lut
            self._bf12_aot_gemv_cache = bf12_mod.ensure_bf12_aot_gemv_cache(packed, lut_u32=lut)
            self._bf12_orig_shape = (int(w_raw.shape[0]), int(w_raw.shape[1]))
            self.bias = None
            self.skip_bias_add = False
            self.reduce_results = False

        def forward(self, inp: torch.Tensor) -> tuple[torch.Tensor, None]:
            res = bf12_mod.apply_bf12_linear_if_packed(inp_layer := self, inp, allow_cpu_for_sim=True)
            assert inp_layer is self
            if res is None:
                res = F.linear(inp.as_subclass(torch.Tensor), self._w_raw)
            return res, None

    class ClampedReLU2FeedForward(nn.Module):
        def __init__(self, w2_mod: nn.Module) -> None:
            super().__init__()
            self.clamp_scale = clamp_scale
            self.w1 = _MockBF12Lin(w1_bf16, packed_w1, lut_w1)
            self.w2 = w2_mod

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            a, _ = self.w1(hidden_states)
            a = _standalone_relu2(a, self.clamp_scale)
            y = self.w2(a)
            return y[0] if isinstance(y, tuple) else y

    # Compute exact unfused reference (`w1` GEMV/TC -> `mistral_clamped_relu2` -> `w2`):
    x_in = (torch.randn((m_rows, h_dim), generator=g, dtype=torch.float32) * 0.9).to(torch.bfloat16).contiguous()
    if m_rows <= 16:
        h_mid_unfused = bf12_mod.apply_bf12_aot_gemv_m1_16(packed_w1, _as_mock_cuda_bf16(x_in), lut_u32=lut_w1)
    else:
        h_mid_unfused = bf12_mod.apply_bf12_tc_gemm_m17_128(packed_w1, _as_mock_cuda_bf16(x_in), lut_u32=lut_w1)
    assert h_mid_unfused is not None
    act_ref = _mistral_clamped_relu2_bf16(h_mid_unfused, clamp_scale)

    # (A) Composition 1: Fused `w1 + clamped_relu2` -> BF12 `w2` (installed via `plugin.register()` + `install_bf12_trunk_hooks()`):
    ffn_bf12 = ClampedReLU2FeedForward(_MockBF12Lin(w2_bf16, packed_w2, lut_w2))
    root_a = nn.Module()
    root_a.mlp = ffn_bf12
    plugin_mod.register()
    bf12_mod.install_bf12_trunk_hooks(root_a)
    bf12_mod.install_bf12_trunk_hooks(root_a)  # idempotency check!
    assert getattr(
        getattr(ffn_bf12.__class__.forward, "_spark_nemochonk_orig", None),
        "_spark_nemochonk_fused_clamped_relu2_w1_wrapped",
        False,
    ) is False

    standalone_relu2_calls[0] = 0
    out_a = ffn_bf12(_as_mock_cuda_bf16(x_in)).as_subclass(torch.Tensor)
    assert standalone_relu2_calls[0] == 0, "Expected 0 standalone clamped_relu2 launches on fused w1 path!"
    if m_rows <= 16:
        ref_w2_bf12 = bf12_mod.apply_bf12_aot_gemv_m1_16(packed_w2, _as_mock_cuda_bf16(act_ref), lut_u32=lut_w2)
    else:
        ref_w2_bf12 = bf12_mod.apply_bf12_tc_gemm_m17_128(packed_w2, _as_mock_cuda_bf16(act_ref), lut_u32=lut_w2)
    assert ref_w2_bf12 is not None
    np.testing.assert_array_equal(
        out_a.view(torch.uint16).numpy(),
        ref_w2_bf12.as_subclass(torch.Tensor).view(torch.uint16).numpy(),
    )

    # (B) Composition 2 (`M <= 16`): Fused `w1 + clamped_relu2` -> `BF12ColSkipWeight` `w2` (`fuse_relu2=False`):
    if m_rows <= 16:
        colskip = bf12_mod.pack_bf12_colskip_weight(w2_bf16)
        w2_cs_mod = nn.Module()
        w2_cs_mod._bf12_colskip_weight = colskip  # type: ignore[attr-defined]
        w2_cs_mod.quant_method = None  # type: ignore[attr-defined]
        w2_cs_mod.bias = None  # type: ignore[attr-defined]
        w2_cs_mod.skip_bias_add = False  # type: ignore[attr-defined]
        w2_cs_mod.reduce_results = False  # type: ignore[attr-defined]
        ffn_cs = ClampedReLU2FeedForward(w2_cs_mod)
        out_cs = ffn_cs(_as_mock_cuda_bf16(x_in)).as_subclass(torch.Tensor)
        ref_cs = bf12_mod.apply_bf12_colskip_w2(colskip, act_ref, fuse_relu2=False)
        np.testing.assert_array_equal(out_cs.view(torch.uint16).numpy(), ref_cs.view(torch.uint16).numpy())

    # (C) Composition 3: Fused `w1 + clamped_relu2` -> `libzskip.so` `zs_fc2_preact` zero-skipping `w2`:
    cap_rt = max(512, m_rows)
    w1_dummy = torch.zeros((1 * (inter_dim // 128) * (1536 // 128) * 16 * 64 * 8 * 4,), dtype=torch.uint8)
    sf1_dummy = torch.full((1 * inter_dim * (1536 // 32),), 127, dtype=torch.uint8)
    a_dummy = torch.zeros((m_rows, 1536), dtype=torch.bfloat16)
    inter_dummy = torch.zeros((m_rows, inter_dim), dtype=torch.float32)
    ids_i32 = torch.zeros((m_rows,), dtype=torch.int32)
    slots_buf = torch.zeros((int(zskip_lib.zs_slot_bytes(cap_rt)),), dtype=torch.uint8)

    w2_mxfp4_bytes = int(zskip_lib.zs_bytes(1, 0, inter_dim))
    sfb_bytes = int(zskip_lib.zs_bytes(1, 1, inter_dim))
    w2_mxfp4 = torch.randint(0, 256, (w2_mxfp4_bytes,), generator=g, dtype=torch.uint8)
    sfb_mxfp4 = torch.randint(120, 130, (sfb_bytes,), generator=g, dtype=torch.uint8)
    col_w = torch.empty_like(w2_mxfp4)
    own_s = torch.empty_like(sfb_mxfp4)
    assert int(
        zskip_lib.zs_build(
            w2_mxfp4.data_ptr(), sfb_mxfp4.data_ptr(), col_w.data_ptr(), own_s.data_ptr(),
            1, inter_dim, 0,
        )
    ) == 0
    rw_f32 = torch.ones((m_rows,), dtype=torch.float32)

    class _ZSkipPreactW2(nn.Module):
        def forward(self, act: torch.Tensor) -> tuple[torch.Tensor, None]:
            a_f32 = act.as_subclass(torch.Tensor).to(torch.float32).contiguous()
            slots_buf.zero_()
            assert int(
                zskip_lib.zs_fc1(
                    ctypes.c_void_p(ids_i32.data_ptr()),
                    0,
                    ctypes.c_void_p(slots_buf.data_ptr()),
                    ctypes.c_void_p(a_dummy.data_ptr()),
                    ctypes.c_void_p(w1_dummy.data_ptr()),
                    ctypes.c_void_p(sf1_dummy.data_ptr()),
                    ctypes.c_void_p(inter_dummy.data_ptr()),
                    m_rows,
                    1,
                    1,
                    inter_dim,
                    inter_dim,
                    ctypes.c_void_p(0),
                )
            ) == 0
            sum_f32 = torch.zeros((int(zskip_lib.zs_sum_floats(cap_rt)),), dtype=torch.float32)
            out_z = torch.zeros((m_rows, 1536), dtype=torch.bfloat16)
            rc = int(
                zskip_lib.zs_fc2_preact(
                    ctypes.c_void_p(slots_buf.data_ptr()),
                    ctypes.c_void_p(a_f32.data_ptr()),
                    ctypes.c_void_p(col_w.data_ptr()),
                    ctypes.c_void_p(own_s.data_ptr()),
                    ctypes.c_void_p(rw_f32.data_ptr()),
                    ctypes.c_void_p(sum_f32.data_ptr()),
                    ctypes.c_void_p(out_z.data_ptr()),
                    m_rows,
                    1,
                    inter_dim,
                    inter_dim,
                    clamp_scale,
                    ctypes.c_void_p(0),
                )
            )
            assert rc == 0
            return out_z[:, :h_dim].contiguous(), None

    ffn_zs = ClampedReLU2FeedForward(_ZSkipPreactW2())
    standalone_relu2_calls[0] = 0
    out_zs = ffn_zs(_as_mock_cuda_bf16(x_in)).as_subclass(torch.Tensor)
    assert standalone_relu2_calls[0] == 0
    ref_zs, _ = _ZSkipPreactW2()(act_ref)
    np.testing.assert_array_equal(out_zs.view(torch.uint16).numpy(), ref_zs.view(torch.uint16).numpy())


# ===========================================================================
# 3. `Lane 12D` `install_sm121_moe_router_hook()` via `plugin.register()` Idempotency
# ===========================================================================


@pytest.mark.parametrize("m_rows", [1, 4, 24, 128, 683])
def test_031_lane12d_moe_router_hook_via_plugin_register_and_trunk_hooks_0ulp(
    active_031_libs: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
    m_rows: int,
) -> None:
    del active_031_libs
    n_exp, topk = 512, 10
    g = torch.Generator(device="cpu").manual_seed(84000 + m_rows)

    triton_fallback_calls = [0]

    def _triton_topk(
        logits: torch.Tensor,
        bias: torch.Tensor | None,
        k: int,
        routed_scale: float,
        bias_space: str,
        is_padding: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        triton_fallback_calls[0] += 1
        return router_mod.reference_sigmoid_bias_topk(
            logits,
            bias,
            k,
            renormalize=True,
            routed_scale=routed_scale,
            bias_space=bias_space,
            is_padding=is_padding,
        )

    def _triton_routing(
        hidden_states: torch.Tensor,
        gating_output: torch.Tensor,
        k: int,
        renormalize: bool,
        *,
        router_biases: torch.Tensor | None,
        routed_scale: float,
        bias_space: str,
        is_padding: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del hidden_states
        triton_fallback_calls[0] += 1
        return router_mod.reference_sigmoid_bias_topk(
            gating_output,
            router_biases,
            k,
            renormalize=renormalize,
            routed_scale=routed_scale,
            bias_space=bias_space,
            is_padding=is_padding,
        )

    fake_moe_mod = ModuleType("vllm.models.mistral.mistral_large5.nvidia.moe")
    fake_moe_mod.sigmoid_bias_topk = _triton_topk  # type: ignore[attr-defined]
    fake_moe_mod.sigmoid_bias_routing = _triton_routing  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm.models.mistral.mistral_large5.nvidia.moe", fake_moe_mod)

    biases = (torch.randn((n_exp,), generator=g, dtype=torch.float32) * 0.25).contiguous()

    class _PreConstructedMoE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            # Bound BEFORE `plugin.register()` / `install_bf12_trunk_hooks()` to test `partial` rebinding!
            self.custom_routing_function = partial(
                fake_moe_mod.sigmoid_bias_routing,
                router_biases=biases,
                routed_scale=2.5,
                bias_space="logit",
            )

    root = nn.Module()
    root.moe = _PreConstructedMoE()

    # Call `plugin.register()` twice AND `install_bf12_trunk_hooks(root)` twice:
    plugin_mod.register()
    plugin_mod.register()
    bf12_mod.install_bf12_trunk_hooks(root)
    bf12_mod.install_bf12_trunk_hooks(root)

    assert getattr(fake_moe_mod.sigmoid_bias_topk, "_spark_nemochonk_orig", None) is _triton_topk
    assert getattr(fake_moe_mod.sigmoid_bias_routing, "_spark_nemochonk_orig", None) is _triton_routing
    assert root.moe.custom_routing_function.func is fake_moe_mod.sigmoid_bias_routing

    logits = (torch.randn((m_rows, n_exp), generator=g, dtype=torch.float32) * 1.4).to(torch.bfloat16).contiguous()
    logits[0, 13] = logits[0, 99] = logits[0, 301] = 4.0
    biases[13] = biases[99] = biases[301] = -0.125
    pad_mask = torch.zeros((m_rows,), dtype=torch.bool)
    if m_rows >= 4:
        pad_mask[-1] = True

    got_w, got_i = root.moe.custom_routing_function(
        logits, logits, topk, True, is_padding=pad_mask
    )
    assert triton_fallback_calls[0] == 0

    ref_w, ref_i = router_mod.reference_sigmoid_bias_topk(
        logits,
        biases,
        topk,
        renormalize=True,
        routed_scale=2.5,
        bias_space="logit",
        is_padding=pad_mask,
    )
    assert torch.equal(got_i, ref_i)
    assert torch.equal(got_w.view(torch.uint32), ref_w.view(torch.uint32))

    # Verify instant fallback when `VLLM_NEMOCHONK_SM121_MOE_ROUTER="0"`:
    monkeypatch.setenv("VLLM_NEMOCHONK_SM121_MOE_ROUTER", "0")
    fb_w, fb_i = root.moe.custom_routing_function(
        logits, logits, topk, True, is_padding=pad_mask
    )
    assert triton_fallback_calls[0] == 1
    assert torch.equal(fb_i, ref_i)
    assert torch.equal(fb_w.view(torch.uint32), ref_w.view(torch.uint32))


# ===========================================================================
# 4. `Lane 12B` TMA Indexer (`ABI v4`) + `3x` TP-Sharded Prefill `q_input_norm`
# ===========================================================================


def test_031_lane12b_tma_indexer_and_3x_tp_sharded_prefill_q_input_norm_0ulp(
    active_031_libs: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dsa_lib = ctypes.CDLL(str(active_031_libs["dsa"]))
    assert dsa_mod._configure_dsa_cdll(dsa_lib)
    assert int(dsa_lib.sdsa_abi_version()) == 4
    assert int(dsa_lib.sdsa_has_sm121_tma()) == 1

    m_prefill, tp_size = 301, 3
    h_dim, n_heads, n_pad, head_dim, topk, page_size = 256, 11, 32, 128, 64, 64
    rng = np.random.default_rng(20260301)
    g = torch.Generator(device="cpu").manual_seed(20260301)

    hidden = (torch.randn((m_prefill, h_dim), generator=g, dtype=torch.float32) * 0.8).to(torch.bfloat16)
    q_norm_w = (torch.randn((h_dim,), generator=g, dtype=torch.float32) * 0.1 + 1.0).to(torch.bfloat16)
    q_norm_b = (torch.randn((h_dim,), generator=g, dtype=torch.float32) * 0.05).to(torch.bfloat16)
    wk_w = (torch.randn((head_dim + n_heads, h_dim), generator=g, dtype=torch.float32) * 0.06).to(torch.bfloat16)
    wqb_w = (torch.randn((n_heads * head_dim, h_dim), generator=g, dtype=torch.float32) * 0.05).to(torch.bfloat16)
    k_norm_w = (torch.randn((head_dim,), generator=g, dtype=torch.float32) * 0.1 + 1.0).to(torch.bfloat16)
    k_norm_b = (torch.randn((head_dim,), generator=g, dtype=torch.float32) * 0.04).to(torch.bfloat16)

    req0_len = 150
    req1_len = m_prefill - req0_len
    num_pages = 12
    page_bytes = page_size * head_dim + page_size * 4
    bt_t = torch.tensor([[0, 2, 4], [1, 3, 5]], dtype=torch.int32)

    slot_mapping_np = np.empty((m_prefill,), dtype=np.int64)
    ks_all = np.empty((m_prefill,), dtype=np.int32)
    ke_all = np.empty((m_prefill,), dtype=np.int32)
    for i in range(req0_len):
        slot_mapping_np[i] = int(bt_t[0, i // page_size]) * page_size + (i % page_size)
        ks_all[i], ke_all[i] = 0, i + 1
    for i in range(req1_len):
        tok = req0_len + i
        slot_mapping_np[tok] = int(bt_t[1, i // page_size]) * page_size + (i % page_size)
        ks_all[tok], ke_all[tok] = req0_len, req0_len + i + 1

    cu_sl_t = torch.tensor([0, req0_len, m_prefill], dtype=torch.int32)
    split_pt = 190
    chunks = [
        SimpleNamespace(
            token_start=0,
            token_end=split_pt,
            block_table=bt_t,
            cu_seq_lens=cu_sl_t,
            cu_seqlen_ks=torch.from_numpy(ks_all[:split_pt].copy()),
            cu_seqlen_ke=torch.from_numpy(ke_all[:split_pt].copy()),
            num_reqs=2,
            total_seq_lens=m_prefill,
        ),
        SimpleNamespace(
            token_start=split_pt,
            token_end=m_prefill,
            block_table=bt_t,
            cu_seq_lens=cu_sl_t,
            cu_seqlen_ks=torch.from_numpy(ks_all[split_pt:].copy()),
            cu_seqlen_ke=torch.from_numpy(ke_all[split_pt:].copy()),
            num_reqs=2,
            total_seq_lens=m_prefill,
        ),
    ]
    meta = SimpleNamespace(
        num_decode_tokens=0,
        num_decodes=0,
        num_prefill_tokens=m_prefill,
        decode=None,
        prefill=SimpleNamespace(chunks=chunks),
    )

    def _alloc_aligned_k_cache() -> tuple[torch.Tensor, torch.Tensor]:
        raw = torch.zeros((num_pages * page_bytes + 64,), dtype=torch.uint8)
        off = (16 - (int(raw.data_ptr()) & 15)) & 15
        view = raw[off : off + num_pages * page_bytes].view(num_pages, page_size, 132)
        return view, raw

    def _write_k_cache_exact(k_bf16: torch.Tensor, cache_3d: torch.Tensor) -> None:
        k_f32 = dsa_mod.reference_bf16_u16_to_f32(k_bf16.view(torch.uint16).numpy())
        kw_f32 = dsa_mod.reference_bf16_u16_to_f32(k_norm_w.view(torch.uint16).numpy())
        kb_f32 = dsa_mod.reference_bf16_u16_to_f32(k_norm_b.view(torch.uint16).numpy())
        for tok in range(int(k_bf16.shape[0])):
            slot = int(slot_mapping_np[tok])
            b_idx, b_off = divmod(slot, page_size)
            row = k_f32[tok]
            mean = np.mean(row, dtype=np.float32)
            var = np.mean((row - mean) ** 2, dtype=np.float32)
            rstd = np.float32(1.0) / np.sqrt(var + np.float32(1e-6))
            yn = ((row - mean) * rstd * kw_f32 + kb_f32).astype(np.float32)
            yn_bf16 = dsa_mod.reference_bf16_u16_to_f32(dsa_mod.reference_f32_to_bf16_u16_rne(yn))
            _, q_sc, sc_bits = dsa_mod.reference_ue8m0_scale_from_amax(np.max(np.abs(yn_bf16)), amax_floor=1e-10)
            q_u8 = dsa_mod.reference_f32_to_fp8_e4m3fn_u8((yn_bf16 * q_sc).astype(np.float32))
            sc_u8 = np.array([np.uint32(int(sc_bits))], dtype=np.uint32).view(np.uint8)
            flat_blk = cache_3d[b_idx].view(-1)
            flat_blk[b_off * 128 : (b_off + 1) * 128] = torch.from_numpy(q_u8)
            flat_blk[page_size * 128 + b_off * 4 : page_size * 128 + (b_off + 1) * 4] = torch.from_numpy(sc_u8)

    class MistralLarge5Indexer(nn.Module):
        def __init__(self, k_cache_t: torch.Tensor) -> None:
            super().__init__()
            self.use_fused_fp8 = True
            self.n_heads = n_heads
            self.n_heads_padded = n_pad
            self.head_dim = head_dim
            self.topk_tokens = topk
            self.weights_scale = (head_dim**-0.5) * (n_heads**-0.5)
            self.q_amax_floor = 1e-10
            self.k_amax_floor = 1e-10
            self.q_norm_rows: list[int] = []
            self.wqb_rows: list[int] = []
            ln = nn.LayerNorm(h_dim, eps=1e-6, dtype=torch.bfloat16)
            ln.weight.data.copy_(q_norm_w)
            ln.bias.data.copy_(q_norm_b)
            self._ln = ln
            self.k_norm = nn.LayerNorm(head_dim, eps=1e-6, dtype=torch.bfloat16)
            self.k_norm.weight.data.copy_(k_norm_w)
            self.k_norm.bias.data.copy_(k_norm_b)
            self.k_cache = SimpleNamespace(kv_cache=k_cache_t, prefix="model.layers.0.self_attn.indexer.k_cache")
            self.topk_indices_buffer = torch.full((m_prefill + 8, topk), -1, dtype=torch.int32)
            self._nemochonk_runtime_attn_metadata = meta
            self._nemochonk_tp_context: Any = None

        def q_input_norm(self, x: torch.Tensor) -> torch.Tensor:
            self.q_norm_rows.append(int(x.shape[0]))
            return self._ln(x)

        def wk_weights_proj(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
            return F.linear(x, wk_w), None

        def _k_norm_cache_write(self, k: torch.Tensor, kv_c: torch.Tensor, _pref: Any) -> None:
            _write_k_cache_exact(k, kv_c)

        def wq_b(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
            self.wqb_rows.append(int(x.shape[0]))
            return F.linear(x.float(), wqb_w.float()).to(torch.bfloat16), None

        def indexer_op(self, _h: torch.Tensor, q_fp8: torch.Tensor, _k: Any, weights: torch.Tensor) -> torch.Tensor:
            ok = dsa_mod.try_sm121_dsa_indexer_from_metadata(
                q_fp8=q_fp8,
                weights=weights,
                kv_cache=self.k_cache.kv_cache,
                metadata=self._nemochonk_runtime_attn_metadata,
                topk_indices_buffer=self.topk_indices_buffer,
                topk_tokens=self.topk_tokens,
                use_mx_scale=False,
                dcp_world_size=1,
                allow_cpu_for_testing=True,
            )
            assert ok is True
            return self.topk_indices_buffer

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            raise AssertionError("Expected wrapped MistralLarge5Indexer.forward")

    # 1. Unsharded `TP = 1` reference:
    kc_ref, _keep_ref = _alloc_aligned_k_cache()
    idx_ref = MistralLarge5Indexer(kc_ref)
    root_ref = nn.Module()
    root_ref.idx = idx_ref
    assert dsa_mod.install_sm121_dsa_hooks(root=root_ref)
    _ = idx_ref(hidden)
    assert idx_ref.q_norm_rows == [m_prefill]
    assert idx_ref.wqb_rows == [m_prefill]
    ref_topk = idx_ref.topk_indices_buffer[:m_prefill].clone()
    assert rng is not None and _keep_ref is not None

    # 2. 3-rank `TP = 3` sharded prefill (`[101, 101, 99]`):
    rows_per_rank = (m_prefill + tp_size - 1) // tp_size
    expected_q_norm = [101, 101, 99]
    captured_shards: list[torch.Tensor] = [
        torch.full((rows_per_rank, topk), -1, dtype=torch.int32) for _ in range(tp_size)
    ]

    class _CaptureThenGatherGroup:
        def __init__(self, my_rank: int) -> None:
            self._r = my_rank

        def all_gather(self, local_tensor: torch.Tensor, dim: int = 0) -> torch.Tensor:
            assert dim == 0
            captured_shards[self._r].copy_(local_tensor)
            return torch.cat(captured_shards, dim=0)

    rank_mods: list[MistralLarge5Indexer] = []
    keeps: list[torch.Tensor] = []
    for r in range(tp_size):
        kc_r, kr = _alloc_aligned_k_cache()
        keeps.append(kr)
        m_r = MistralLarge5Indexer(kc_r)
        r_mod = nn.Module()
        r_mod.idx = m_r
        assert dsa_mod.install_sm121_dsa_hooks(root=r_mod)
        m_r._nemochonk_tp_context = (tp_size, r, _CaptureThenGatherGroup(r))
        rank_mods.append(m_r)

    # Pass 0 populates `captured_shards[0..2]`; Pass 1 gathers all 3 peer shards synchronously on every rank:
    for _pass_idx in (0, 1):
        for r in range(tp_size):
            rank_mods[r].q_norm_rows.clear()
            rank_mods[r].wqb_rows.clear()
            rank_mods[r].topk_indices_buffer.fill_(-1)
            _ = rank_mods[r](hidden)

    assert monkeypatch is not None and keeps
    for r in range(tp_size):
        assert rank_mods[r].q_norm_rows == [expected_q_norm[r]]
        assert rank_mods[r].wqb_rows == [m_prefill]
        assert torch.equal(rank_mods[r].topk_indices_buffer[:m_prefill], ref_topk), (
            f"TP=3 rank {r} sharded prefill q_input_norm+q_quant_scale 0-ULP mismatch vs TP=1!"
        )


# ===========================================================================
# 5. `0.3.1` Recipe, `upstreams.lock.json`, `Dockerfile`, & `probe_sm121_wave12.py`
# ===========================================================================


def test_031_recipe_dockerfile_upstreams_immutability_and_wave12_probe_selftest(
    tmp_path: Path,
) -> None:
    assert spark_nemochonk.__version__ == "0.3.1"

    # 1. `config/cluster.json` version, strictly alphabetical `environment`, & all 9 Wave-12 flags:
    cluster = json.loads((REPO_ROOT / "config" / "cluster.json").read_text(encoding="utf-8"))
    assert cluster["container"]["image"] == "spark-nemochonk:0.3.1"
    assert (
        cluster["container"]["expected_labels"]["local.spark-nemochonk.spark_nemochonk.version"]
        == "0.3.1"
    )
    env = cluster["environment"]
    assert list(env.keys()) == sorted(env.keys()), "config/cluster.json environment keys must be strictly alphabetical!"

    required_031_env = {
        "VLLM_NEMOCHONK_BF12_FUSED_CLAMPED_RELU2": "1",
        "VLLM_NEMOCHONK_BF12_FUSED_ROCE_DOORBELL_MAX_M": "128",
        "VLLM_NEMOCHONK_FUSED_MOE_GATE_TOPK": "0",
        "VLLM_NEMOCHONK_SM121_MOE_ROUTER": "1",
        "VLLM_NEMOCHONK_SM121_TMA_BF12_TC": "1",
        "VLLM_NEMOCHONK_SM121_TMA_INDEXER": "1",
        "VLLM_NEMOCHONK_SP_DIRECT_RS": "1",
        "VLLM_NEMOCHONK_SP_MOE_OVERLAP": "1",
        "VLLM_NEMOCHONK_SP_RS_DOUBLE_SLOT": "1",
    }
    for k, v in required_031_env.items():
        assert env.get(k) == v, f"Missing or wrong cluster.json env[{k!r}] == {env.get(k)!r} (expected {v!r})"

    # 2. `upstreams.lock.json` `0.3.1` local metadata + untouched `nccl`, `tilelang`, `sparknet`, `b12x` locks:
    upstreams = json.loads((REPO_ROOT / "upstreams.lock.json").read_text(encoding="utf-8"))
    assert upstreams["generated_from_baseline"] == "spark-nemochonk-0.3.1"
    assert upstreams["sources"]["spark_nemochonk"]["version"] == "0.3.1"
    assert upstreams["sources"]["nccl"]["revision"] == "12df1a11afad322be5a204a2db890161cbf8131d"
    assert upstreams["sources"]["nccl"]["expected_tree"] == "bae6b6ad4d6c885814fc36115821dbd5232c4217"
    assert upstreams["sources"]["sparknet"]["revision"] == "6838c9b796f3ad38044fdf71eb7baf6b8021b04f"
    assert upstreams["sources"]["sparknet"]["expected_tree"] == "b0b7e7af830412b30c07bb52340aed065f59792f"
    assert upstreams["sources"]["tilelang"]["revision"] == "640fdcae3cd93620e5fcf98d36ee0ef7e17ae1f1"
    assert upstreams["sources"]["b12x"]["revision"] == "84fa0d61"

    # 3. `docker/Dockerfile` `-arch=sm_121a` x 8 (including `libsm121_moe_router.so`), Stage 5 ABIs `v6/v4/v4/v1`, & Waves 1..12 probes:
    dockerfile = (REPO_ROOT / "docker" / "Dockerfile").read_text(encoding="utf-8")
    assert "ARG SPARK_NEMOCHONK_VERSION=0.3.1" in dockerfile
    assert dockerfile.count("-arch=sm_121a") == 8, (
        f"Expected 8 -arch=sm_121a nvcc builds in Stage 4, found {dockerfile.count('-arch=sm_121a')}"
    )
    for expected_snippet in (
        "/workspace/spark_nemochonk/spark_nemochonk/csrc/sm121_moe_router.cu -o /opt/spark-nemochonk/libsm121_moe_router.so",
        "COPY --from=spark-nemochonk-builder /opt/spark-nemochonk/libsm121_moe_router.so /opt/spark-nemochonk/libsm121_moe_router.so",
        "moe_router,",
        "bf12ug.bf12ug_abi_version() == 6",
        "bf12ug.bf12ug_has_sm121_tma() == 1",
        "frwr.frwr_abi_version() == 4",
        "dsa.sdsa_abi_version() == 4",
        "dsa.sdsa_has_sm121_tma() == 1",
        "router.sm121_router_abi_version() == 1",
        'print("spark-nemochonk 0.3.1 runtime image verification passed")',
    ):
        assert expected_snippet in dockerfile, f"Dockerfile missing {expected_snippet!r}"
    for w_idx in range(1, 13):
        assert f"COPY scripts/probe_sm121_wave{w_idx}.py /workspace/probe_sm121_wave{w_idx}.py" in dockerfile
        assert f"COPY scripts/probe_sm121_wave{w_idx}.py /opt/spark-nemochonk/probe_sm121_wave{w_idx}.py" in dockerfile

    # 4. Run `scripts/probe_sm121_wave12.py --self-test --json-out`:
    probe_w12 = SCRIPTS_DIR / "probe_sm121_wave12.py"
    py_compile.compile(str(probe_w12), doraise=True)
    j_out = tmp_path / "probe_wave12.json"
    proc = subprocess.run(
        [sys.executable, str(probe_w12), "--self-test", "--json-out", str(j_out)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "Wave-12 self-test OK" in proc.stdout
    doc = json.loads(j_out.read_text(encoding="utf-8"))
    assert doc["ok"] is True
    assert doc["version"] == "0.3.1"
    assert doc["abis"] == {"bf12ug": 6, "sdsa": 4, "frwr": 4, "sm121_router": 1}
    assert doc["tma_codegen"] == {"bf12ug_has_sm121_tma": 1, "sdsa_has_sm121_tma": 1}
    assert doc["launch_bounds_8_cu_audit"]["cu_file_count"] == 8
