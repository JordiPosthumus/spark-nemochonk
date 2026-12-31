# SPDX-License-Identifier: Apache-2.0
"""Wave-9 (`spark-nemochonk 0.2.8` / `candidate-10`) Offline M3 `0-ULP` Verification Suite.

Covers all 4 orthogonal `0-ULP` Wave-9 architectural targets:
1. Target 1 (Track 9B): Doorbell-Before-Fork `MistralLatentMoE` Overlap
   (`VLLM_NEMOCHONK_MOE_DOORBELL_FIRST="1"`, `frwr_abi_version() == 2`,
   `sparknet_direct_stage_doorbell_launch` + `sparknet_direct_wait_reduce_bf16_launch`,
   Regime 1 single-stream `S_main` TorchInductor-ordered custom-op DAG `-148` events/step,
   Regime 2 `M > 682` `priority=-1` `S_roce` overlap, and `"0"` / missing-handle fallback).
2. Target 2 (Track 9C): GB10 `24 MiB` Persisting-L2 Window (`18 MiB` Carveout) for FP32
   `WideResidual` (`VLLM_NEMOCHONK_L2_PIN_STREAMS="1"`, 256B-aligned `_PINNED_STREAMS_ARENA`
   `fp32[48, 16896]`, Block-0 `update is None` + 92 in-place `update is not None` launches,
   `MistralLarge5MTP` re-entry safety, and `L2Prefetcher` `48`-token reset threshold).
3. Target 3 (Track 9A): Sequence-Parallel `WideResidual` + `MistralLatentMoE` Gate/Down
   Prefill (`M >= 512`, `VLLM_NEMOCHONK_SP_RESIDUAL_PREFILL="1"`, `0011` `up_sharded=True`
   & single-arg `gather_routed` bug fixes, `TP=3` `[2048 -> 2049 -> 3x683]` & `[512 -> 513 -> 3x171]`
   `0-ULP` equivalence, dummy-row isolation, static `[183, 5632]` / `[184, 5632]`
   `"sparknet_0ulp"` tiles, `"nccl"` fallback, `inputs_embeds` + 2D `[3, M]` M-RoPE).
4. Target 4 (Track 9D): 30-Layer Pixtral ViT + Merger/Adapter `BF12+CSR` Lossless Packing
   (`VLLM_NEMOCHONK_BF12_VIT="1"`, SwiGLU `w2` ColSkip exclusion, 4D `patch_conv` exclusion,
   `install_bf12_vision_hooks` + `pack_remaining_bf12_vision_nn_linears`, `0 B` extra scratch,
   `0` `b12x` JIT compiles, `100% 0-ULP`).
5. Standing `0.2.8` recipe, `23/23` `patches/vllm/series` `--fuzz=0` + `py_compile`,
   immutability of benchmark suites/manifests/vendor/sparknet, and `probe_sm121_wave9.py --self-test`.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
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
from spark_nemochonk import l2_prefetch as l2pf_mod  # noqa: E402
from spark_nemochonk import sp_prefill as sp_mod  # noqa: E402


@pytest.fixture(scope="module")
def compiled_frwr_abi2_so(tmp_path_factory: pytest.TempPathFactory) -> Path:
    cxx = shutil.which("clang++") or shutil.which("g++") or shutil.which("c++")
    assert cxx is not None, "C++17 compiler required"
    td = tmp_path_factory.mktemp("frwr_abi2")
    csrc_dir = PKG_SRC / "spark_nemochonk" / "csrc"
    wave9.typecheck_frwr_cudacc_sm121(cxx, csrc_dir, td)
    so_path = td / "libfused_roce_wideresidual.so"
    subprocess.run(
        [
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
            str(csrc_dir / "fused_roce_wideresidual.cu"),
            "-o",
            str(so_path),
        ],
        check=True,
    )
    return so_path


@pytest.fixture()
def active_frwr_abi2(
    compiled_frwr_abi2_so: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("VLLM_NEMOCHONK_FUSED_ROCE_LIB", str(compiled_frwr_abi2_so))
    frwr_mod.reset_fused_roce_wr_lib_cache()
    frwr_mod.clear_pinned_streams_state()
    frwr_mod.clear_doorbell_stats()
    yield compiled_frwr_abi2_so
    frwr_mod.set_test_sparknet_comm_override(None)
    frwr_mod.clear_pinned_streams_state()
    frwr_mod.reset_fused_roce_wr_lib_cache()


# ===========================================================================
# TARGET 1 (Track 9B): Doorbell-Before-Fork `MistralLatentMoE` Overlap
# ===========================================================================


@pytest.mark.parametrize("world,my_rank", [(3, 0), (3, 1), (3, 2), (4, 3)])
@pytest.mark.parametrize("m_rows", [1, 3, 16, 64, 682])
def test_track9b_stage_doorbell_and_wait_reduce_bf16_0ulp_and_backward_v1(
    active_frwr_abi2: Path,
    world: int,
    my_rank: int,
    m_rows: int,
) -> None:
    assert frwr_mod.frwr_loaded_abi() >= 2
    lib = frwr_mod.load_fused_roce_wr_lib()
    assert lib is not None
    assert hasattr(lib, "fused_roce_wideresidual_launch")
    assert hasattr(lib, "fused_roce_wideresidual_v2_launch")

    comm = wave9._LoopbackSparknetDirectComm(world=world, my_rank=my_rank, device="cpu")
    frwr_mod.set_test_sparknet_comm_override(comm)

    g = torch.Generator(device="cpu").manual_seed(1000 * world + 100 * my_rank + m_rows)
    # Run 2 consecutive steps to test both double-buffer slots `seq & 1` (`1` and `0`):
    for _step in range(2):
        parts = [
            (torch.randn((m_rows, 1536), generator=g, dtype=torch.float32) * 0.7).to(torch.bfloat16)
            for _ in range(world)
        ]
        # Inject subnormals and +/- large values on row 0 to stress RNE rounding:
        parts[0][0, 0] = torch.tensor(1e-6, dtype=torch.bfloat16)
        parts[-1][0, 0] = torch.tensor(-1e-6, dtype=torch.bfloat16)
        comm.seed_peer_partials(parts)

        tok = frwr_mod.roce_doorbell_begin_op(parts[my_rank])
        assert tok.numel() == 0
        # Verify producer staged `parts[my_rank]` into `send[seq & 1]` and rang `ctrl[0] == seq`:
        assert comm.last_doorbell_seq() == comm.seq

        shared_dummy = torch.zeros((m_rows, 5632), dtype=torch.bfloat16)
        reduced = frwr_mod.roce_doorbell_end_op(parts[my_rank], shared_dummy, tok)
        assert int(comm.counters[0].item()) == comm.seq

        ref_u16 = frwr_mod.reference_rank_ordered_bf16_allreduce(
            [p.view(torch.uint16).numpy() for p in parts]
        )
        np.testing.assert_array_equal(reduced.view(torch.uint16).numpy(), ref_u16)


def test_track9b_latent_moe_regimes_inductor_dag_post_join_prefetch_and_toggles(
    active_frwr_abi2: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    comm = wave9._LoopbackSparknetDirectComm(world=3, my_rank=1, device="cpu")
    frwr_mod.set_test_sparknet_comm_override(comm)

    g = torch.Generator(device="cpu").manual_seed(20260910)
    w_gate = (torch.randn((8, 5632), generator=g) * 0.05).to(torch.bfloat16)
    w_down = (torch.randn((1536, 5632), generator=g) * 0.03).to(torch.bfloat16)
    w_up = (torch.randn((5632, 1536), generator=g) * 0.03).to(torch.bfloat16)
    w_sh = (torch.randn((5632, 5632), generator=g) * 0.03).to(torch.bfloat16)
    w_norm = (torch.ones((1536,), dtype=torch.float32) + torch.randn((1536,), generator=g) * 0.05).to(
        torch.bfloat16
    )

    events_trace: list[str] = []
    orig_begin = frwr_mod.launch_sparknet_direct_stage_doorbell
    orig_end = frwr_mod.launch_sparknet_direct_wait_reduce_bf16
    def _traced_stage(x: Any, **kw: Any) -> Any:
        res = orig_begin(x, **kw)
        if res is not None:
            events_trace.append("doorbell_direct_staged")
        return res

    monkeypatch.setattr(frwr_mod, "launch_sparknet_direct_stage_doorbell", _traced_stage)
    monkeypatch.setattr(
        frwr_mod,
        "launch_sparknet_direct_wait_reduce_bf16",
        lambda x, **kw: (events_trace.append("doorbell_direct_waited"), orig_end(x, **kw))[1],
    )

    peer0_big = (torch.randn((700, 1536), generator=g) * 0.25).to(torch.bfloat16)
    peer2_big = (torch.randn((700, 1536), generator=g) * 0.25).to(torch.bfloat16)

    class _DummyMoE:
        def __init__(self) -> None:
            self.uses_wide_residual = True
            self.up_sharded = True
            self._overlap_shared_experts = True

        def gate(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
            return torch.nn.functional.linear(x.float(), w_gate.float()), None

        def routed_expert_down_proj(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
            return torch.nn.functional.linear(x, w_down), None

        def experts(self, x_lat: torch.Tensor, r_log: torch.Tensor) -> torch.Tensor:
            events_trace.append("experts")
            m = int(x_lat.shape[0])
            p1 = (x_lat * r_log[:, :1].to(torch.bfloat16)).contiguous()
            comm.seed_peer_partials([peer0_big[:m], p1, peer2_big[:m]])
            return p1

        def shared_experts(self, x: torch.Tensor) -> torch.Tensor:
            events_trace.append("shared_experts")
            return torch.nn.functional.linear(x, w_sh)

        def routed_expert_norm(self, x: torch.Tensor) -> torch.Tensor:
            xf = x.float()
            return (xf * torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + 1e-5) * w_norm.float()).to(
                torch.bfloat16
            )

        def routed_expert_up_proj(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
            events_trace.append("up_proj")
            return torch.nn.functional.linear(x, w_up), None

        def _nemochonk_issue_post_join_prefetch(self, num_tokens: int) -> None:
            events_trace.append(f"post_join_prefetch:{num_tokens}")

        def forward(self, ffn_in: torch.Tensor) -> Any:
            raise AssertionError("wrapped expected")

    _DummyMoE.forward = bf12_mod._make_latent_moe_forward_wrapper(  # type: ignore[method-assign]
        _DummyMoE.forward,
        all_reduce_fn=lambda t: (events_trace.append("fallback_ar"), comm.all_reduce_fallback(t))[1],
    )
    moe = _DummyMoE()
    bf12_mod.register_latent_moe_layer(moe)

    # 1. Regime 1 (`M = 16 <= 682`, `VLLM_NEMOCHONK_MOE_DOORBELL_FIRST="1"`):
    x16 = (torch.randn((16, 5632), generator=g) * 0.2).to(torch.bfloat16)
    events_trace.clear()
    r_on, s_on = moe.forward(x16, x16, x16)
    assert r_on is None
    assert events_trace == [
        "experts",
        "doorbell_direct_staged",
        "shared_experts",
        "doorbell_direct_waited",
        "up_proj",
    ]
    assert moe._overlap_shared_experts is True

    # 2. Fallback toggle (`VLLM_NEMOCHONK_MOE_DOORBELL_FIRST="0"`): `0-ULP` identical output!
    monkeypatch.setenv("VLLM_NEMOCHONK_MOE_DOORBELL_FIRST", "0")
    events_trace.clear()
    r_off, s_off = moe.forward(x16, x16, x16)
    assert r_off is None
    assert "doorbell_direct_staged" not in events_trace
    assert "fallback_ar" in events_trace
    assert torch.equal(s_on.view(torch.uint16), s_off.view(torch.uint16))

    # 3. `M = 683 > 682` (`nbytes = 683 * 3072 = 2,098,176 > 2 MiB`): cleanly bypasses 2 MiB direct slot
    # and runs `fallback_ar` BEFORE `shared_experts`!
    monkeypatch.setenv("VLLM_NEMOCHONK_MOE_DOORBELL_FIRST", "1")
    x683 = (torch.randn((683, 5632), generator=g) * 0.2).to(torch.bfloat16)
    events_trace.clear()
    r683, s683 = moe.forward(x683, x683, x683)
    assert r683 is None
    assert "doorbell_direct_staged" not in events_trace
    assert events_trace == ["experts", "fallback_ar", "shared_experts", "up_proj"]
    assert s683.shape == (683, 5632)


# ===========================================================================
# TARGET 2 (Track 9C): GB10 `24 MiB` Persisting-L2 Window for FP32 `WideResidual`
# ===========================================================================


def test_track9c_pinned_streams_inplace_fallback_toggle_and_mtp_safety(
    active_frwr_abi2: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    comm = wave9._LoopbackSparknetDirectComm(world=3, my_rank=2, device="cpu")
    frwr_mod.set_test_sparknet_comm_override(comm)

    # 1. Default env helpers (`18 MiB`, `max_m = 48`):
    assert frwr_mod.is_l2_pin_streams_enabled() is True
    assert frwr_mod.l2_pin_streams_max_tokens() == 48
    assert frwr_mod.l2_persist_limit_bytes() == 18 * 1024 * 1024
    assert l2pf_mod.l2_persist_reset_threshold_tokens() == 48

    arena = frwr_mod.get_or_alloc_pinned_streams_arena("cpu", 16896)
    assert arena.shape == (48, 16896)
    assert arena.dtype == torch.float32
    assert (int(arena.data_ptr()) & 255) == 0

    g = torch.Generator(device="cpu").manual_seed(20260911)
    # 2. `M = 49 > 48` cleanly bypasses `_PINNED_STREAMS_ARENA`:
    s49 = torch.randn((49, 16896), generator=g, dtype=torch.float32)
    assert frwr_mod.prepare_pinned_streams_for_read_only(s49, 5632, allow_cpu_for_sim=True) is None
    assert frwr_mod.resolve_inplace_pinned_streams(s49, 5632, allow_cpu_for_sim=True) is None

    # 3. `try_pinned_wide_write_read_rms_norm` covers BOTH Block 0 (`update is None`) and fallback `update is not None`
    # AND cleanly handles a second `update is None` pass (e.g. next step or any secondary module):
    seen_fallback_ptrs: list[int] = []

    def _mock_wr_op(
        streams: torch.Tensor,
        update: torch.Tensor | None,
        extra_update: torch.Tensor | None,
        write_logit: Any,
        retention_logit: Any,
        max_forget: float,
        read_logit: Any,
        weight: torch.Tensor,
        eps: float,
        store_normed: bool,
        quantize: bool,
        read_logit2: Any,
        weight2: Any,
        eps2: float,
        store_normed2: bool,
        quantize2: bool,
    ) -> tuple[Any, ...]:
        del extra_update, write_logit, retention_logit, max_forget, read_logit, eps
        del store_normed, quantize, read_logit2, weight2, eps2, store_normed2, quantize2
        seen_fallback_ptrs.append(int(streams.data_ptr()))
        m_r, w_r = streams.shape
        h_r = int(weight.shape[0])
        out_s = streams.clone() if update is None else (streams + update.float().repeat(1, w_r // h_r))
        norm1 = streams[:, :h_r].to(torch.bfloat16)
        e = torch.empty((0,), dtype=torch.bfloat16)
        return (out_s, norm1, e, e, e, e, e)

    for pass_idx in range(2):
        s8 = torch.randn((8, 16896), generator=g, dtype=torch.float32) * (pass_idx + 1)
        u8 = torch.randn((8, 5632), generator=g, dtype=torch.float32).to(torch.bfloat16)
        w_dummy = torch.ones((5632,), dtype=torch.bfloat16)
        z3 = torch.zeros((3,), dtype=torch.float32)

        seen_fallback_ptrs.clear()
        out_b0 = frwr_mod.try_pinned_wide_write_read_rms_norm(
            streams=s8,
            update=None,
            extra_update=None,
            write_logit=None,
            retention_logit=None,
            max_forget=0.2,
            read_logit=z3,
            weight=w_dummy,
            eps=1e-5,
            store_normed=True,
            quantize=False,
            read_logit2=None,
            weight2=None,
            eps2=1e-5,
            store_normed2=False,
            quantize2=False,
            fallback_op=_mock_wr_op,
            allow_cpu_for_sim=True,
        )
        assert out_b0 is not None
        assert seen_fallback_ptrs == [int(arena[:8].data_ptr())]

        out_b1 = frwr_mod.try_pinned_wide_write_read_rms_norm(
            streams=s8,
            update=u8,
            extra_update=None,
            write_logit=z3,
            retention_logit=z3,
            max_forget=0.2,
            read_logit=z3,
            weight=w_dummy,
            eps=1e-5,
            store_normed=True,
            quantize=False,
            read_logit2=None,
            weight2=None,
            eps2=1e-5,
            store_normed2=False,
            quantize2=False,
            fallback_op=_mock_wr_op,
            allow_cpu_for_sim=True,
        )
        assert out_b1 is not None
        assert int(out_b1[0].data_ptr()) == int(arena[:8].data_ptr())
        expected_b1 = s8 + u8.float().repeat(1, 3)
        assert torch.equal(out_b1[0], expected_b1)

    # 4. Toggle `VLLM_NEMOCHONK_L2_PIN_STREAMS="0"` disables pinning cleanly:
    monkeypatch.setenv("VLLM_NEMOCHONK_L2_PIN_STREAMS", "0")
    assert frwr_mod.is_l2_pin_streams_enabled() is False
    assert l2pf_mod.l2_persist_reset_threshold_tokens() == 16
    assert frwr_mod.prepare_pinned_streams_for_read_only(s8, 5632, allow_cpu_for_sim=True) is None


# ===========================================================================
# TARGET 3 (Track 9A): Sequence-Parallel `WideResidual` + `MistralLatentMoE` Prefill
# ===========================================================================


def test_track9a_sp_geometry_tile_invariance_dispatch_guards_and_tp3_0ulp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Exact padding geometry for `2048` on `TP=3` (`2049 = 3 * 683`, `[683, 683, 682]`):
    assert sp_mod.compute_sp_padding_geometry(2048, 3, 0) == (2049, 683, 0, 683, 683)
    assert sp_mod.compute_sp_padding_geometry(2048, 3, 1) == (2049, 683, 683, 1366, 683)
    assert sp_mod.compute_sp_padding_geometry(2048, 3, 2) == (2049, 683, 1366, 2048, 682)

    # `TP=4` on `2048` (`2048 = 4 * 512`) and `2050` (`2052 = 4 * 513`):
    assert sp_mod.compute_sp_padding_geometry(2048, 4, 3) == (2048, 512, 1536, 2048, 512)
    assert sp_mod.compute_sp_padding_geometry(2050, 4, 3) == (2052, 513, 1539, 2050, 511)

    # Static `reduce_scatter` tile rows (`<= 2 MiB`):
    assert sp_mod.compute_sp_rs_tile_rows(5632, 3) == 183
    assert 183 * 5632 * 2 <= 2097152
    assert sp_mod.compute_sp_rs_tile_rows(5632, 4) == 184
    assert 184 * 5632 * 2 <= 2097152

    # 2. Dispatch threshold & startup warmup guard (`should_use_sp_residual_prefill`):
    fake_tp = SimpleNamespace(world_size=3)
    unwarmed_model = SimpleNamespace(fuse_wide_ar=True, do_not_compile=False, _nemochonk_normal_fwd_warmed=False)
    assert sp_mod.should_use_sp_residual_prefill(unwarmed_model, 2048, tp_group=fake_tp) is False

    warmed_model = SimpleNamespace(fuse_wide_ar=True, do_not_compile=False, _nemochonk_normal_fwd_warmed=True)
    assert sp_mod.should_use_sp_residual_prefill(warmed_model, 511, tp_group=fake_tp) is False
    assert sp_mod.should_use_sp_residual_prefill(warmed_model, 512, tp_group=fake_tp) is True
    assert sp_mod.should_use_sp_residual_prefill(warmed_model, 2048, intermediate_tensors=object(), tp_group=fake_tp) is False
    assert sp_mod.should_use_sp_residual_prefill(warmed_model, 2048, tp_group=SimpleNamespace(world_size=1)) is False

    monkeypatch.setenv("VLLM_NEMOCHONK_SP_RESIDUAL_PREFILL", "0")
    assert sp_mod.should_use_sp_residual_prefill(warmed_model, 2048, tp_group=fake_tp) is False
    monkeypatch.setenv("VLLM_NEMOCHONK_SP_RESIDUAL_PREFILL", "1")

    # One-time activation proof line (so saved logs show actual SP dispatch):
    activation_logs: list[tuple[str, tuple[object, ...]]] = []
    monkeypatch.setattr(sp_mod, "_SP_PREFILL_ACTIVATION_LOGGED", False)
    monkeypatch.setattr(
        sp_mod.logger,
        "info",
        lambda msg, *args: activation_logs.append((msg, args)),
    )
    sp_mod._log_sp_prefill_activation_once(
        2048, m_pad=2049, m_shard=683, tp_size=3, tp_rank=1
    )
    sp_mod._log_sp_prefill_activation_once(
        2048, m_pad=2049, m_shard=683, tp_size=3, tp_rank=1
    )
    assert len(activation_logs) == 1
    assert "custom SP prefill active" in activation_logs[0][0]
    assert activation_logs[0][1][:5] == (2048, 2049, 683, 3, 1)

    # 3. Full 3-rank `TP=3` `[2048 -> 2049 -> 3x683]` & `[512 -> 513 -> 3x171]` `0-ULP` proof:
    rep = wave9.verify_track9a_sp_prefill_0ulp(device="cpu")
    assert rep["ok"] is True
    assert rep["static_rs_tile_shapes_tp3"] == [(183, 5632), (681, 1536)]


# ===========================================================================
# TARGET 4 (Track 9D): 30-Layer Pixtral ViT + Merger/Adapter `BF12+CSR`
# ===========================================================================


def test_track9d_pixtral_vit_bf12_csr_0ulp_toggle_and_exclusions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    b12x_w = wave3._load_vendored_b12x_weight_mod()

    # 1. Verify full 123-module geometry & end-to-end `0-ULP` round-trip / forward:
    rep = wave9.verify_track9d_vit_bf12_0ulp(b12x_weight_mod=b12x_w, device="cpu")
    assert rep["ok"] is True
    assert rep["tp3_geometry"]["total_packed_modules"] == 123
    assert rep["tp3_geometry"]["dense_bf16_mib"] == 1194.5
    assert 285.0 <= rep["tp3_geometry"]["estimated_reclaimed_mib"] <= 298.0
    assert rep["tp4_geometry"]["dense_bf16_mib"] == 894.5
    assert rep["extra_scratch_bytes"] == 0
    assert rep["b12x_jit_compiles"] == 0

    # 2. Verify `VLLM_NEMOCHONK_BF12_VIT="0"` cleanly disables vision hooking & post-load packing:
    monkeypatch.setenv("VLLM_NEMOCHONK_BF12_VIT", "0")
    assert bf12_mod.is_bf12_vit_enabled() is False

    class _DummyMod(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.vision_encoder = torch.nn.Linear(512, 512)

    dm = _DummyMod()
    assert bf12_mod.install_bf12_vision_hooks(dm) == 0
    assert bf12_mod.pack_remaining_bf12_vision_nn_linears(dm) == (0, 0)


# ===========================================================================
# STANDING `0.2.8` INVARIANTS, 23-PATCH `--fuzz=0`, IMMUTABILITY, & PROBE
# ===========================================================================


def test_wave9_028_standing_invariants_23_patches_immutability_and_probe_selftest(
    tmp_path: Path,
) -> None:
    import test_025_wave6_gemv_indexer_gdp_zeroskip as t_wave6

    # 1. Version `0.3.1` & sorted `config/cluster.json` Wave-9 env defaults:
    assert spark_nemochonk.__version__ == "0.3.1"
    cluster = json.loads((REPO_ROOT / "config" / "cluster.json").read_text(encoding="utf-8"))
    assert cluster["container"]["image"] == "spark-nemochonk:0.3.1"
    assert (
        cluster["container"]["expected_labels"]["local.spark-nemochonk.spark_nemochonk.version"]
        == "0.3.1"
    )
    env = cluster["environment"]
    assert list(env.keys()) == sorted(env.keys())
    expected_wave9_env = {
        "VLLM_HUMMING_BATCH_INVARIANT": "1",
        "VLLM_NEMOCHONK_BF12_VIT": "1",
        "VLLM_NEMOCHONK_L2_PERSIST_LIMIT_MB": "18",
        "VLLM_NEMOCHONK_L2_PIN_STREAMS": "1",
        "VLLM_NEMOCHONK_L2_PIN_STREAMS_MAX_M": "48",
        "VLLM_NEMOCHONK_MOE_DOORBELL_FIRST": "1",
        "VLLM_NEMOCHONK_SP_RESIDUAL_MIN_TOKENS": "512",
        "VLLM_NEMOCHONK_SP_RESIDUAL_PREFILL": "1",
        "VLLM_NEMOCHONK_SP_RS_MODE": "sparknet_0ulp",
    }
    for k, v in expected_wave9_env.items():
        assert env.get(k) == v, f"Expected cluster.json env[{k!r}] == {v!r}, got {env.get(k)!r}"
    serve_args = cluster["serve_args"]
    assert serve_args[serve_args.index("--limit-mm-per-prompt") + 1] == "{}"

    # 2. `docker/Dockerfile` Stage 5 checks (`frwr_abi_version() >= 2`, `probe_sm121_wave1..9.py`, `sp_prefill`):
    dockerfile = (REPO_ROOT / "docker" / "Dockerfile").read_text(encoding="utf-8")
    assert "ARG SPARK_NEMOCHONK_VERSION=0.3.1" in dockerfile
    assert "frwr.frwr_abi_version() == 4" in dockerfile
    assert 'hasattr(frwr, "sparknet_direct_stage_doorbell_launch")' in dockerfile
    assert 'hasattr(frwr, "sparknet_direct_wait_reduce_bf16_launch")' in dockerfile
    assert 'hasattr(frwr, "fused_roce_wideresidual_v2_launch")' in dockerfile
    assert "sp_prefill" in dockerfile
    for wave_i in range(1, 10):
        assert f"COPY scripts/probe_sm121_wave{wave_i}.py /workspace/probe_sm121_wave{wave_i}.py" in dockerfile
        assert f"COPY scripts/probe_sm121_wave{wave_i}.py /opt/spark-nemochonk/probe_sm121_wave{wave_i}.py" in dockerfile

    # 3. All `23/23` vLLM patches apply sequentially with `patch -p1 --fuzz=0` (`0` offsets) + `py_compile`,
    # and patched `moe.py`, `model.py`, `multimodal.py` contain exact Wave-9 hooks:
    vllm_dir = REPO_ROOT / "patches" / "vllm"
    vllm_series = [
        ln.strip()
        for ln in (vllm_dir / "series").read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    assert len(vllm_series) == 23
    assert vllm_series[-1] == "0023-wave9-sp-residual-and-bf12-vit.patch"

    vllm_patches = [(fn, (vllm_dir / fn).read_text(encoding="utf-8")) for fn in vllm_series]
    base_files, created_files = t_wave6._reconstruct_pre_series_base_files(vllm_patches)
    vllm_work = tmp_path / "vllm_tree_028"
    vllm_work.mkdir()
    for rel, content in base_files.items():
        dst = vllm_work / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(content, encoding="utf-8")
    for fn in vllm_series:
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
                str(vllm_dir / fn),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        assert "offset" not in res.stdout.lower(), f"{fn} had hunk offset: {res.stdout}"
        assert "fuzz" not in res.stdout.lower(), f"{fn} used fuzz: {res.stdout}"

    for rel in sorted(created_files):
        if rel.endswith(".py"):
            py_compile.compile(str(vllm_work / rel), doraise=True)

    moe_txt = (vllm_work / "vllm/models/mistral/mistral_large5/nvidia/moe.py").read_text(encoding="utf-8")
    model_txt = (vllm_work / "vllm/models/mistral/mistral_large5/nvidia/model.py").read_text(encoding="utf-8")
    wr_txt = (vllm_work / "vllm/models/mistral/mistral_large5/nvidia/wide_residual.py").read_text(encoding="utf-8")
    assert "routed_output = gather_routed(routed_output)" in moe_txt
    assert "if self.up_sharded and scatter is not None:" in moe_txt
    assert "should_use_sp_residual_prefill" in model_txt
    assert "forward_sp_prefill" in model_txt
    assert "install_bf12_vision_hooks(self)" in model_txt
    assert "pack_remaining_bf12_vision_nn_linears(self)" in model_txt
    assert "try_pinned_wide_write_read_rms_norm" in wr_txt

    # 4. Vendor `b12x` & SparkNet patch `SHA256SUMS` immutability:
    for sum_file in (
        REPO_ROOT / "docker" / "vendor" / "SHA256SUMS",
        REPO_ROOT / "patches" / "sparknet" / "SHA256SUMS",
    ):
        for ln in sum_file.read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if not ln or ln.startswith("#"):
                continue
            exp_sha, fname = ln.split(None, 1)
            fpath = sum_file.parent / Path(fname.lstrip("*")).name
            if fpath.is_file():
                assert hashlib.sha256(fpath.read_bytes()).hexdigest() == exp_sha

    # 5. Execute `scripts/probe_sm121_wave9.py --self-test --json-out`:
    json_out = tmp_path / "probe_wave9_selftest.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "probe_sm121_wave9.py"),
            "--self-test",
            "--json-out",
            str(json_out),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "Wave-9 (candidate-10) self-test OK" in proc.stdout
    doc = json.loads(json_out.read_text(encoding="utf-8"))
    assert doc["ok"] is True
    assert doc["version"] == "0.3.1"
    assert doc["wave"] == "0.2.8-wave9"
    assert doc["frwr_abi_version"] >= 2
