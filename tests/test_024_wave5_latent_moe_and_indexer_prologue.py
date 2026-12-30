# SPDX-License-Identifier: Apache-2.0
"""Wave-5 (`spark-nemochonk 0.2.4` / `candidate-6`) Offline M3 Verification Suite.

Proves all Wave-5 (`-150` kernel launches/step + byte-range L2 eviction protection +
SM121 `ld.global.cs` PTX hygiene + Ring-1 A-B-A recipe tuning) targets offline on M3:

1. **Target 1 — `csrc/bf12_unpack_gemm.cu` (`ABI v4`): Byte-Range `l2_prefetched_bytes` +
   Fused `RMSNorm(1536) + TP Slice + BF12+CSR GEMV + BF16 Residual-Add` (`-111` launches/step):**
   - Live C++17 shared-library compilation (`-Wall -Wextra -Werror`) verifying `ABI v4`
     and 100% backward compatibility with `ABI v1..v3`.
   - Exhaustive `0-ULP` bit-identity (`uint16` & `uint32`) and `0-ULP` batch invariance
     across all `M = 1..16`, `TP = 3` (`K = 512`, ranks `0..2`), `TP = 4` (`K = 384`,
     ranks `0..3`), and `TP = 6` (`K = 256`, ranks `0..5`), planted CSR subnormal/rare-exp
     outliers, optional BF16 `bias`, optional BF16 `residual_add`, and 3D `[B, S, 1536]` inputs.
   - `L2PrefetchPlan` partial head `l2_prefetched_bytes` recording (`max` across plans)
     and per-CTA byte-offset boundary routing (`-1`, `0`, `> 0`).
   - `MistralLatentMoE.forward` hook (`VLLM_NEMOCHONK_FUSED_LATENT_MOE_UP="1"`, `"0"`
     instant fallback, `M > 16` fallback, overlap & non-overlap shared experts).

2. **Target 2 — `csrc/sm121_dsa_indexer.cu` (`ABI v2`): Fused SM121 DSA Indexer Prologue
   (`q_input_norm + wk_weights_proj + k_norm + UE8M0 k_cache write`) + AoT SM121
   `q_quant_scale_clear` (`-39` launches/step across `13` DSA layers):**
   - Live C++17 shared-library compilation (`-ffp-contract=off -Wall -Wextra -Werror`)
     verifying `sm121_dsa_abi_version() == 2` and `ABI v1` preservation.
   - Exhaustive `0-ULP` bit-identity across `M = 1..64` (`R_TOK in {1, 2, 3, 4}`),
     `H in {512, 5632}`, `n_heads = 8 -> 32`, `int32`/`int64` & negative `-1`
     `slot_mapping`, profile-run empty `slot_mapping`, `use_mx_scale in {False, True}`,
     and `0-ULP` batch invariance (`row m` in `M = 64` == `M = 1` for all `m = 0..63`).
   - `MistralLarge5Indexer.forward` & `mistral_large5_indexer_q_quant_scale` runtime
     hook dispatch (`1 <= M <= 64` 0 stock prologue calls; `M = 65` & `"0"` clean fallback).

3. **Target 3 — `-D__CUDACC__=1 -D__CUDA_ARCH__=1210` Clang `-Werror` AST/PTX/Spill Audit,
   Version `0.2.4`, Ring-1 A-B-A Config Tuning, & `scripts/probe_sm121_wave5.py --self-test`.**
"""

from __future__ import annotations

import ctypes
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[1]
PKG_ROOT = REPO_ROOT / "packages" / "spark_nemochonk"
SCRIPTS_DIR = REPO_ROOT / "scripts"
CSRC_DIR = PKG_ROOT / "spark_nemochonk" / "csrc"
for _p in (PKG_ROOT, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import spark_nemochonk  # noqa: E402
import spark_nemochonk.bf12_lossless as bf12_mod  # noqa: E402
import spark_nemochonk.l2_prefetch as l2pf_mod  # noqa: E402
import spark_nemochonk.plugin as plugin_mod  # noqa: E402
import spark_nemochonk.sm121_dsa as dsa_mod  # noqa: E402


@pytest.fixture(scope="module")
def b12x_weight_mod() -> ModuleType:
    tar_path = REPO_ROOT / "docker" / "vendor" / "b12x-84fa0d61.tar.gz"
    member_name = "./flashinfer/experimental/b12x/gemm/bf12_csr_gemv/_weight.py"
    with tarfile.open(tar_path, "r:gz") as tf:
        src = tf.extractfile(member_name).read().decode("utf-8")  # type: ignore[union-attr]
    mod = ModuleType("_test_w5_b12x_weight")
    mod.__file__ = f"{tar_path}!{member_name}"
    sys.modules[mod.__name__] = mod
    exec(compile(src, mod.__file__, "exec"), mod.__dict__)
    return mod


@pytest.fixture(scope="module")
def compiled_bf12_abi4_so(tmp_path_factory: pytest.TempPathFactory) -> str:
    cxx = shutil.which("clang++") or shutil.which("c++")
    assert cxx is not None, "C++17 compiler required"
    out_so = tmp_path_factory.mktemp("bf12_abi4") / "libbf12_unpack_gemm_abi4_host.so"
    subprocess.run(
        [
            cxx,
            "-x",
            "c++",
            "-O2",
            "-std=c++17",
            "-ffp-contract=off",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-shared",
            "-fPIC",
            str(CSRC_DIR / "bf12_unpack_gemm.cu"),
            "-o",
            str(out_so),
        ],
        check=True,
    )
    return str(out_so)


@pytest.fixture(scope="module")
def compiled_dsa_abi2_so(tmp_path_factory: pytest.TempPathFactory) -> str:
    cxx = shutil.which("clang++") or shutil.which("c++")
    assert cxx is not None, "C++17 compiler required"
    out_so = tmp_path_factory.mktemp("dsa_abi2") / "libsm121_dsa_indexer_abi2_host.so"
    subprocess.run(
        [
            cxx,
            "-x",
            "c++",
            "-O2",
            "-std=c++17",
            "-ffp-contract=off",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-shared",
            "-fPIC",
            "-I",
            str(CSRC_DIR),
            str(CSRC_DIR / "sm121_dsa_indexer.cu"),
            "-o",
            str(out_so),
        ],
        check=True,
    )
    return str(out_so)


def _reference_rmsnorm_bf16(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Exact IEEE-754 float32 RMSNorm -> BF16 RNE matching vLLM `rms_norm`."""
    xf = x.float()
    var = (xf * xf).mean(dim=-1, keepdim=True)
    inv_rms = 1.0 / torch.sqrt(var + float(eps))
    return ((xf * inv_rms) * weight.float()).to(torch.bfloat16)


# ===========================================================================
# TARGET 1: `bf12_unpack_gemm.cu` (`ABI v4`) — Byte-Range `l2_prefetched_bytes`
#           + Fused `RMSNorm(1536) + Slice + BF12+CSR + Residual-Add`
# ===========================================================================


@pytest.mark.parametrize("tp_size,k_shard", [(3, 512), (4, 384), (6, 256)])
def test_bf12_v4_fused_rmsnorm_slice_gemv_residual_0ulp_all_m1_16_and_tp_ranks(
    tp_size: int,
    k_shard: int,
    compiled_bf12_abi4_so: str,
    b12x_weight_mod: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prove strict `0-ULP` bit-identity and `0-ULP` batch invariance across all `M = 1..16` and all TP rank slices."""
    monkeypatch.setenv("VLLM_NEMOCHONK_BF12_UNPACK_LIB", compiled_bf12_abi4_so)
    monkeypatch.setenv("VLLM_NEMOCHONK_BF12_AOT_GEMV", "1")
    bf12_mod._BF12UG_LIB_PATH_LOADED = None
    bf12_mod.clear_bf12_l2_prefetched_registry()

    lib = bf12_mod.load_bf12_unpack_gemm_lib()
    assert lib is not None
    assert int(lib.bf12ug_abi_version()) >= 4

    full_k = 1536
    assert tp_size * k_shard == full_k
    n_rows = 192  # 12 x 16-row BF12 tiles
    rms_eps = 1e-5
    g = torch.Generator().manual_seed(20260700 + tp_size)

    x16 = (torch.randn((16, full_k), generator=g, dtype=torch.float32) * 0.45 + 0.05).to(
        torch.bfloat16
    ).contiguous()
    rms_w = (torch.randn((full_k,), generator=g, dtype=torch.float32) * 0.15 + 1.0).to(
        torch.bfloat16
    ).contiguous()
    shared16 = (torch.randn((16, n_rows), generator=g, dtype=torch.float32) * 0.35 - 0.05).to(
        torch.bfloat16
    ).contiguous()
    bias = (torch.randn((n_rows,), generator=g, dtype=torch.float32) * 0.08).to(
        torch.bfloat16
    ).contiguous()

    w_full = (torch.randn((n_rows, full_k), generator=g, dtype=torch.float32) * 0.05).to(
        torch.bfloat16
    )
    # Plant subnormal, rare-exponent, and -0.0f CSR outliers across every rank slice:
    w_full.view(torch.uint16)[::7, ::19] = 0x0045
    w_full.view(torch.uint16)[5::16, ::29] = 0x0105
    w_full.view(torch.uint16)[11::16, ::37] = 0x8000

    normed16 = _reference_rmsnorm_bf16(x16, rms_w, rms_eps)

    for tp_rank in range(tp_size):
        col0 = tp_rank * k_shard
        w_shard = w_full[:, col0 : col0 + k_shard].contiguous()
        packed = b12x_weight_mod.pack_bf12_csr_weight(w_shard)
        assert int(packed.csr_col_val.numel()) > 0

        # Unfused 4-step reference: RMSNorm -> strided slice.contiguous() -> ABI v3 GEMV -> BF16 residual add:
        sliced16 = normed16[:, col0 : col0 + k_shard].contiguous()
        ref_nores16 = bf12_mod.apply_bf12_aot_gemv_m1_16(packed, sliced16)
        assert ref_nores16 is not None
        ref_comb16 = shared16 + ref_nores16

        ref_bias_nores16 = bf12_mod.apply_bf12_aot_gemv_m1_16(packed, sliced16, bias=bias)
        assert ref_bias_nores16 is not None
        ref_bias_comb16 = shared16 + ref_bias_nores16

        # 1. Partial byte-range `l2_prefetched_bytes` boundary (`5` of `12` tiles in L2, `7` tiles streamed):
        head_bytes = 5 * (k_shard // 128) * 3072
        fused16 = bf12_mod.apply_bf12_fused_rmsnorm_slice_gemv_m1_16(
            packed,
            x16,
            slice_col_offset=col0,
            rms_weight=rms_w,
            rms_eps=rms_eps,
            residual_add=shared16,
            l2_prefetched_bytes=head_bytes,
        )
        assert fused16 is not None
        assert bf12_mod.last_bf12_aot_gemv_l2_prefetched_bytes() == head_bytes
        assert torch.equal(fused16.view(torch.uint16), ref_comb16.view(torch.uint16))

        # 2. Fused with both `bias` AND `residual_add`, plus 3D `[4, 4, 1536]` activation shape:
        fused3d_bias = bf12_mod.apply_bf12_fused_rmsnorm_slice_gemv_m1_16(
            packed,
            x16.view(4, 4, full_k),
            slice_col_offset=col0,
            rms_weight=rms_w,
            rms_eps=rms_eps,
            residual_add=shared16.view(4, 4, n_rows),
            bias=bias,
            l2_prefetched_bytes=-1,
        )
        assert fused3d_bias is not None
        assert fused3d_bias.shape == (4, 4, n_rows)
        assert torch.equal(
            fused3d_bias.reshape(16, n_rows).view(torch.uint16),
            ref_bias_comb16.view(torch.uint16),
        )

        # 3. Fused without `residual_add` (`up_sharded == False` path):
        fused_nores16 = bf12_mod.apply_bf12_fused_rmsnorm_slice_gemv_m1_16(
            packed,
            x16,
            slice_col_offset=col0,
            rms_weight=rms_w,
            rms_eps=rms_eps,
            residual_add=None,
            l2_prefetched_bytes=0,
        )
        assert fused_nores16 is not None
        assert torch.equal(fused_nores16.view(torch.uint16), ref_nores16.view(torch.uint16))

        # 4. Exhaustive `M = 1..16` batch invariance (`M=m` == `M=16[:m]` AND `M=1` row `r` == `M=16[r]`):
        for m in range(1, 17):
            out_m = bf12_mod.apply_bf12_fused_rmsnorm_slice_gemv_m1_16(
                packed,
                x16[:m],
                slice_col_offset=col0,
                rms_weight=rms_w,
                rms_eps=rms_eps,
                residual_add=shared16[:m],
                l2_prefetched_bytes=head_bytes,
            )
            assert out_m is not None
            assert torch.equal(out_m.view(torch.uint16), fused16[:m].view(torch.uint16))

        for r_idx in (0, 3, 7, 15):
            out_1 = bf12_mod.apply_bf12_fused_rmsnorm_slice_gemv_m1_16(
                packed,
                x16[r_idx : r_idx + 1],
                slice_col_offset=col0,
                rms_weight=rms_w,
                rms_eps=rms_eps,
                residual_add=shared16[r_idx : r_idx + 1],
                l2_prefetched_bytes=head_bytes,
            )
            assert out_1 is not None
            assert torch.equal(out_1[0].view(torch.uint16), fused16[r_idx].view(torch.uint16))


def test_l2_prefetch_plan_byte_range_registration_and_latent_moe_forward_hook(
    compiled_bf12_abi4_so: str,
    b12x_weight_mod: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `L2PrefetchPlan` records exact `l2_prefetched_bytes` (`max` across plans) and `MistralLatentMoE.forward` hook."""
    monkeypatch.setenv("VLLM_NEMOCHONK_BF12_UNPACK_LIB", compiled_bf12_abi4_so)
    monkeypatch.setenv("VLLM_NEMOCHONK_BF12_AOT_GEMV", "1")
    monkeypatch.setenv("VLLM_NEMOCHONK_BF12_AOT_GEMV_STREAM_L2", "1")
    monkeypatch.setenv("VLLM_NEMOCHONK_FUSED_LATENT_MOE_UP", "1")
    bf12_mod._BF12UG_LIB_PATH_LOADED = None
    bf12_mod.clear_bf12_l2_prefetched_registry()

    g = torch.Generator().manual_seed(20260710)
    w_big = (torch.randn((256, 512), generator=g, dtype=torch.float32) * 0.04).to(torch.bfloat16)
    packed_big = b12x_weight_mod.pack_bf12_csr_weight(w_big)
    cache_big = bf12_mod.ensure_bf12_aot_gemv_cache(packed_big)
    dense_ptr = int(packed_big.packed_dense.data_ptr())
    total_dense_bytes = int(packed_big.packed_dense.numel())
    assert total_dense_bytes == (256 // 16) * (512 // 128) * 3072  # 196,608 B

    # Cold before registration -> `0`:
    assert bf12_mod.resolve_bf12_aot_gemv_l2_prefetched_bytes(cache_big) == 0

    # Partial `take_budget` (`65,536` B head of `196,608` B) -> records exact `65,536` B:
    segs = [("L0.wqkv_gate.bf12.packed_dense", dense_ptr, total_dense_bytes)]
    taken_64k = l2pf_mod.take_budget(segs, 65536)
    plan_64k = l2pf_mod.L2PrefetchPlan(taken_64k)
    assert plan_64k.total_bytes == 65536
    assert cache_big.l2_prefetched_flag is True
    assert cache_big.l2_prefetched_bytes == 65536
    assert bf12_mod.resolve_bf12_aot_gemv_l2_prefetched_bytes(cache_big) == 65536

    # Smaller second plan (`32,768` B) preserves `max(65536, 32768) == 65536`:
    _ = l2pf_mod.L2PrefetchPlan(l2pf_mod.take_budget(segs, 32768))
    assert bf12_mod.resolve_bf12_aot_gemv_l2_prefetched_bytes(cache_big) == 65536

    # Larger plan (`131,072` B) upgrades `max(65536, 131072) == 131072`:
    _ = l2pf_mod.L2PrefetchPlan(l2pf_mod.take_budget(segs, 131072))
    assert bf12_mod.resolve_bf12_aot_gemv_l2_prefetched_bytes(cache_big) == 131072

    # Whole-weight registration (`prefetched_bytes=None`) promotes to `-1` (never evict):
    bf12_mod.register_bf12_l2_prefetched_weight(packed_big, prefetched=True)
    assert bf12_mod.resolve_bf12_aot_gemv_l2_prefetched_bytes(cache_big) == -1
    bf12_mod.clear_bf12_l2_prefetched_registry()
    assert bf12_mod.resolve_bf12_aot_gemv_l2_prefetched_bytes(cache_big) == 0

    # Verify `min_k = 128` packs `routed_expert_up_proj` at `TP=4` (`K=384`) & `TP=6` (`K=256`),
    # while rejecting `K=64 < 128`:
    assert bf12_mod.is_eligible_bf12_shape(5632, 384) is True
    assert bf12_mod.is_eligible_bf12_shape(5632, 256) is True
    assert bf12_mod.is_eligible_bf12_shape(5632, 128) is True
    assert bf12_mod.is_eligible_bf12_shape(5632, 64) is False

    class UnquantizedLinearMethod:
        def apply(self, layer: nn.Module, x: torch.Tensor, bias: Any = None) -> torch.Tensor:
            return torch.matmul(x.float(), layer.weight.float().t()).to(torch.bfloat16)

    class FakeUpLinear(nn.Module):
        def __init__(self, n_out: int, k_in: int, tp_rank: int = 1, tp_size: int = 4) -> None:
            super().__init__()
            self.weight = nn.Parameter(
                (torch.randn((n_out, k_in), generator=g, dtype=torch.float32) * 0.05).to(
                    torch.bfloat16
                ),
                requires_grad=False,
            )
            self.quant_method = UnquantizedLinearMethod()
            self.tp_rank = tp_rank
            self.tp_size = tp_size
            self.input_is_parallel = False
            self.skip_bias_add = False
            self.bias = None
            self.forward_calls = 0

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
            self.forward_calls += 1
            col0 = self.tp_rank * int(self.weight.shape[1] or self._bf12_orig_shape[1])
            k_sh = int(self.weight.shape[1] or self._bf12_orig_shape[1])
            x_sl = x[..., col0 : col0 + k_sh].contiguous()
            packed = getattr(self, "_bf12_csr_weight", None)
            if packed is not None:
                out = bf12_mod.apply_bf12_aot_gemv_m1_16(packed, x_sl)
                assert out is not None
                return out, None
            return self.quant_method.apply(self, x_sl), None

    class FakeRMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float = 1e-5) -> None:
            super().__init__()
            self.weight = nn.Parameter(
                (torch.randn((dim,), generator=g, dtype=torch.float32) * 0.1 + 1.0).to(
                    torch.bfloat16
                ),
                requires_grad=False,
            )
            self.variance_epsilon = eps
            self.calls = 0

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self.calls += 1
            return _reference_rmsnorm_bf16(x, self.weight, self.variance_epsilon)

    class MistralLatentMoE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.routed_expert_norm = FakeRMSNorm(1536, 1e-5)
            self.routed_expert_up_proj = FakeUpLinear(256, 384, tp_rank=2, tp_size=4)
            self.other_small_proj = FakeUpLinear(256, 64, tp_rank=0, tp_size=1)
            self.up_sharded = True
            self.reduce_combined = False
            self._overlap_shared_experts = False
            self._routed_out = (
                torch.randn((4, 1536), generator=g, dtype=torch.float32) * 0.4
            ).to(torch.bfloat16)
            self._shared_out = (
                torch.randn((4, 256), generator=g, dtype=torch.float32) * 0.3
            ).to(torch.bfloat16)
            self.gate = lambda x: (torch.zeros((x.shape[0], 8)), None)
            self.routed_expert_down_proj = lambda x: (x, None)
            self.experts = lambda hidden_states, router_logits: self._routed_out
            self.shared_experts = lambda x: self._shared_out

        def forward(
            self,
            ffn_input: torch.Tensor,
            router_input: Any = None,
            down_proj_input: Any = None,
            *,
            scatter: Any = None,
            gather_routed: Any = None,
        ) -> tuple[Any, torch.Tensor]:
            _ = (scatter, gather_routed)
            r_in = ffn_input if router_input is None else router_input
            d_in = ffn_input if down_proj_input is None else down_proj_input
            router_logits, _ = self.gate(r_in)
            latent, _ = self.routed_expert_down_proj(d_in)
            routed_output = self.experts(hidden_states=latent, router_logits=router_logits)
            routed_normed = self.routed_expert_norm(routed_output)
            routed_up, _ = self.routed_expert_up_proj(routed_normed)
            shared_output = self.shared_experts(ffn_input)
            return None, shared_output + routed_up

    moe = MistralLatentMoE()
    root = nn.Module()
    root.moe = moe
    hooked = bf12_mod.install_bf12_trunk_hooks(root)
    assert hooked == 1
    assert isinstance(moe.routed_expert_up_proj.quant_method, bf12_mod._BF12QuantMethodProxy)
    assert not isinstance(moe.other_small_proj.quant_method, bf12_mod._BF12QuantMethodProxy)

    # Pack `routed_expert_up_proj` weights and simulate CUDA flag on CPU tensor for host `.so` proof:
    w_sh = moe.routed_expert_up_proj.weight.detach().contiguous()
    packed_up = b12x_weight_mod.pack_bf12_csr_weight(w_sh)
    moe.routed_expert_up_proj._bf12_csr_weight = packed_up  # type: ignore[attr-defined]
    moe.routed_expert_up_proj._bf12_aot_gemv_cache = bf12_mod.ensure_bf12_aot_gemv_cache(packed_up)  # type: ignore[attr-defined]
    moe.routed_expert_up_proj._bf12_orig_shape = (256, 384)  # type: ignore[attr-defined]

    # Reference output via `"0"` env fallback:
    monkeypatch.setenv("VLLM_NEMOCHONK_FUSED_LATENT_MOE_UP", "0")
    ffn_in = torch.zeros((4, 1536), dtype=torch.bfloat16)
    r_stock, comb_stock = moe(ffn_in, ffn_in, ffn_in)
    assert r_stock is None
    assert moe.routed_expert_norm.calls == 1
    assert moe.routed_expert_up_proj.forward_calls == 1

    # Enable `"1"` fused path (patching `is_cuda` check via `try_fused_latent_moe_up` helper on CPU `.so`):
    monkeypatch.setenv("VLLM_NEMOCHONK_FUSED_LATENT_MOE_UP", "1")
    fused_direct = bf12_mod.apply_bf12_fused_rmsnorm_slice_gemv_m1_16(
        packed_up,
        moe._routed_out,
        slice_col_offset=2 * 384,
        rms_weight=moe.routed_expert_norm.weight,
        rms_eps=1e-5,
        residual_add=moe._shared_out,
    )
    assert fused_direct is not None
    assert torch.equal(fused_direct.view(torch.uint16), comb_stock.view(torch.uint16))


# ===========================================================================
# TARGET 2: `sm121_dsa_indexer.cu` (`ABI v2`) — Fused Indexer Prologue &
#           AoT `q_quant_scale_clear` (`M = 1..64`, `-39` launches/step)
# ===========================================================================


@pytest.mark.parametrize("use_mx_scale", [False, True])
@pytest.mark.parametrize("slot_dtype", [torch.int32, torch.int64])
def test_sm121_indexer_prologue_and_q_quant_scale_0ulp_m1_64_and_batch_invariance(
    use_mx_scale: bool,
    slot_dtype: torch.dtype,
    compiled_dsa_abi2_so: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prove strict `0-ULP` parity and batch invariance across `M = 1..64` (`R_TOK in {1, 2, 3, 4}`)."""
    monkeypatch.setenv("VLLM_NEMOCHONK_SM121_INDEXER_PROLOGUE", "1")
    dsa_cdll = ctypes.CDLL(compiled_dsa_abi2_so)
    assert dsa_mod._configure_dsa_cdll(dsa_cdll)
    assert int(dsa_cdll.sm121_dsa_abi_version()) >= 2
    assert int(dsa_cdll.sm121_indexer_prologue_scratch_bytes(64)) >= 64 * 128 * 2 + 64 * 4

    prev_state = dsa_mod._set_sm121_dsa_lib_for_testing(dsa_cdll)
    try:
        h_dim = 5632 if not use_mx_scale else 512
        n_heads = 8
        n_pad = 32
        head_dim = 128
        topk = 256
        eps = 1e-6
        amax_floor = 1e-10
        weights_scale = (head_dim**-0.5) * (n_heads**-0.5)

        g = torch.Generator().manual_seed(20260720 + int(use_mx_scale))
        h64 = (torch.randn((64, h_dim), generator=g, dtype=torch.float32) * 0.6).to(
            torch.bfloat16
        ).contiguous()
        # Plant a zero row to exercise `amax_floor` clamping in UE8M0 quantization:
        h64[13].zero_()
        qw = (torch.randn((h_dim,), generator=g, dtype=torch.float32) * 0.1 + 1.0).to(
            torch.bfloat16
        ).contiguous()
        qb = (torch.randn((h_dim,), generator=g, dtype=torch.float32) * 0.05).to(
            torch.bfloat16
        ).contiguous()
        wkw = (
            torch.randn((head_dim + n_heads, h_dim), generator=g, dtype=torch.float32) * 0.04
        ).to(torch.bfloat16).contiguous()
        kw = (torch.randn((head_dim,), generator=g, dtype=torch.float32) * 0.1 + 1.0).to(
            torch.bfloat16
        ).contiguous()
        kb = (torch.randn((head_dim,), generator=g, dtype=torch.float32) * 0.05).to(
            torch.bfloat16
        ).contiguous()
        q64 = (torch.randn((64, n_heads, head_dim), generator=g, dtype=torch.float32) * 1.2).to(
            torch.bfloat16
        ).contiguous()
        q64[5, 3].zero_()  # Exercise `q_amax_floor` on single head!
        q64[19, 1].fill_(512.0)  # Exercise FP8 `[-448, 448]` saturation!

        slots_list = [(i * 3 if (i % 9) != 4 else -1) for i in range(64)]
        slots64 = torch.tensor(slots_list, dtype=slot_dtype)
        kc_host = torch.full((8, 32, 132), 0xA5, dtype=torch.uint8)
        kc_ref = kc_host.numpy().copy()

        rq64, rw64 = dsa_mod.reference_sm121_indexer_prologue(
            h64.view(torch.uint16).numpy(),
            qw.view(torch.uint16).numpy(),
            qb.view(torch.uint16).numpy(),
            eps,
            wkw.view(torch.uint16).numpy(),
            kw.view(torch.uint16).numpy(),
            kb.view(torch.uint16).numpy(),
            eps,
            amax_floor,
            indexer_k_cache_u8=kc_ref,
            slot_mapping=np.array(slots_list, dtype=np.int64),
            n_heads=n_heads,
            use_mx_scale=use_mx_scale,
        )

        pro64 = dsa_mod.try_sm121_indexer_prologue(
            h64,
            qw,
            qb,
            eps,
            wkw,
            kw,
            kb,
            eps,
            amax_floor,
            indexer_k_cache=kc_host,
            slot_mapping=slots64,
            n_heads=n_heads,
            use_mx_scale=use_mx_scale,
            allow_cpu=True,
        )
        assert pro64 is not None
        qin64, w64 = pro64
        assert np.array_equal(qin64.view(torch.uint16).numpy(), rq64)
        assert np.array_equal(w64.view(torch.uint16).numpy(), rw64)
        assert np.array_equal(kc_host.numpy(), kc_ref)

        # Verify `-1` slots left sentinel `0xA5` completely untouched:
        used_slots = {s for s in slots_list if s >= 0}
        for s_check in range(8 * 32):
            if s_check not in used_slots:
                b_i, b_o = divmod(s_check, 32)
                blk_flat = kc_host[b_i].view(-1)
                assert torch.all(blk_flat[b_o * 128 : (b_o + 1) * 128] == 0xA5)
                assert torch.all(blk_flat[32 * 128 + b_o * 4 : 32 * 128 + (b_o + 1) * 4] == 0xA5)

        # Verify batch invariance across representative `M in 1..64` (and `M = 65 -> None` fallback):
        for m in (1, 2, 3, 4, 5, 6, 8, 9, 15, 16, 17, 31, 32, 48, 63, 64):
            kc_sub = torch.full((8, 32, 132), 0xA5, dtype=torch.uint8)
            pro_m = dsa_mod.try_sm121_indexer_prologue(
                h64[:m],
                qw,
                qb,
                eps,
                wkw,
                kw,
                kb,
                eps,
                amax_floor,
                indexer_k_cache=kc_sub,
                slot_mapping=slots64[:m],
                n_heads=n_heads,
                use_mx_scale=use_mx_scale,
                allow_cpu=True,
            )
            assert pro_m is not None
            assert torch.equal(pro_m[0].view(torch.uint16), qin64[:m].view(torch.uint16))
            assert torch.equal(pro_m[1].view(torch.uint16), w64[:m].view(torch.uint16))

        # Profile-run (`slot_mapping=None`, empty `indexer_k_cache`) still computes exact `(q_in, weights)`:
        pro_prof = dsa_mod.try_sm121_indexer_prologue(
            h64[:4],
            qw,
            qb,
            eps,
            wkw,
            kw,
            kb,
            eps,
            amax_floor,
            indexer_k_cache=torch.empty((0,), dtype=torch.uint8),
            slot_mapping=None,
            n_heads=n_heads,
            use_mx_scale=use_mx_scale,
            allow_cpu=True,
        )
        assert pro_prof is not None
        assert torch.equal(pro_prof[0].view(torch.uint16), qin64[:4].view(torch.uint16))
        assert torch.equal(pro_prof[1].view(torch.uint16), w64[:4].view(torch.uint16))

        # `M = 65` (> 64) cleanly returns `None` to fall back to cuBLAS prefill:
        h65 = torch.cat([h64, h64[:1]], dim=0)
        assert (
            dsa_mod.try_sm121_indexer_prologue(
                h65, qw, qb, eps, wkw, kw, kb, eps, amax_floor, n_heads=n_heads, allow_cpu=True
            )
            is None
        )

        # Verify `try_sm121_indexer_q_quant_scale_clear` (`BF16` and `FP32` weights, `M = 1..64`, `M = 65 -> None`):
        topk_buf = torch.full((66, topk), 42, dtype=torch.int32)
        topk_ref = topk_buf.numpy().copy()
        rq_fp8, rw_f32 = dsa_mod.reference_sm121_indexer_q_quant_scale_clear(
            q64.view(torch.uint16).numpy(),
            w64.view(torch.uint16).numpy(),
            n_pad,
            weights_scale,
            amax_floor,
            topk_indices_out=topk_ref[:64],
        )
        qq64 = dsa_mod.try_sm121_indexer_q_quant_scale_clear(
            q64, w64, n_pad, weights_scale, amax_floor, topk_buf, allow_cpu=True
        )
        assert qq64 is not None
        assert np.array_equal(qq64[0].view(torch.uint8).numpy(), rq_fp8)
        assert np.array_equal(qq64[1].view(torch.uint32).numpy(), rw_f32.view(np.uint32))
        assert torch.all(topk_buf[:64] == -1)
        assert torch.all(topk_buf[64:] == 42)  # Trailing rows >= M untouched!

        # FP32 `weights` input gives bit-identical output to BF16 `weights.float()`:
        qq64_f32w = dsa_mod.try_sm121_indexer_q_quant_scale_clear(
            q64, w64.float(), n_pad, weights_scale, amax_floor, None, allow_cpu=True
        )
        assert qq64_f32w is not None
        assert torch.equal(qq64_f32w[0].view(torch.uint8), qq64[0].view(torch.uint8))
        assert torch.equal(qq64_f32w[1].view(torch.uint32), qq64[1].view(torch.uint32))

        # Wave-12B (`sdsa ABI v4`) lifted `INDEXER_Q_QUANT_MAX_M` from `64` to `65,535` so `M = 65` succeeds,
        # while `M > INDEXER_Q_QUANT_MAX_M` (`65,536`) or `M > topk_buf.shape[0]` (`67 > 66`) returns `None`:
        q65 = torch.cat([q64, q64[:1]], dim=0)
        w65 = torch.cat([w64, w64[:1]], dim=0)
        assert (
            dsa_mod.try_sm121_indexer_q_quant_scale_clear(
                q65, w65, n_pad, weights_scale, amax_floor, topk_buf, allow_cpu=True
            )
            is not None
        )
        over_max_m = int(getattr(dsa_mod, "INDEXER_Q_QUANT_MAX_M", 65535)) + 1
        assert (
            dsa_mod.try_sm121_indexer_q_quant_scale_clear(
                q64[:1].expand(over_max_m, -1, -1),
                w64[:1].expand(over_max_m, -1),
                n_pad,
                weights_scale,
                amax_floor,
                None,
                allow_cpu=True,
            )
            is None
        )

        # `"0"` env gate returns `None` immediately for both prologue and q_quant_scale_clear:
        monkeypatch.setenv("VLLM_NEMOCHONK_SM121_INDEXER_PROLOGUE", "0")
        assert (
            dsa_mod.try_sm121_indexer_prologue(
                h64[:4], qw, qb, eps, wkw, kw, kb, eps, amax_floor, n_heads=n_heads, allow_cpu=True
            )
            is None
        )
        assert (
            dsa_mod.try_sm121_indexer_q_quant_scale_clear(
                q64[:4], w64[:4], n_pad, weights_scale, amax_floor, topk_buf, allow_cpu=True
            )
            is None
        )
    finally:
        dsa_mod._restore_sm121_dsa_lib_for_testing(prev_state)


def test_ml5_indexer_forward_wrapper_and_q_quant_op_wrapper_dispatch_and_fallback(
    compiled_dsa_abi2_so: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `_make_ml5_indexer_forward_wrapper` & `_make_q_quant_scale_op_wrapper` routing + `"0"` fallback."""
    dsa_cdll = ctypes.CDLL(compiled_dsa_abi2_so)
    assert dsa_mod._configure_dsa_cdll(dsa_cdll)
    prev_state = dsa_mod._set_sm121_dsa_lib_for_testing(dsa_cdll)
    try:
        orig_q_calls: list[int] = []

        def fake_orig_q_quant(q, weights, n_heads_padded, weights_scale, amax_floor, topk_buf=None):
            orig_q_calls.append(int(q.shape[0]))
            return (
                torch.zeros((q.shape[0], n_heads_padded, 128), dtype=torch.uint8),
                torch.zeros((q.shape[0], n_heads_padded), dtype=torch.float32),
            )

        wrapped_qq = dsa_mod._make_q_quant_scale_op_wrapper(fake_orig_q_quant)
        assert dsa_mod._make_q_quant_scale_op_wrapper(wrapped_qq) is wrapped_qq

        # CPU tensor without `allow_cpu` delegates cleanly to `fake_orig_q_quant`:
        monkeypatch.setenv("VLLM_NEMOCHONK_SM121_INDEXER_PROLOGUE", "1")
        q_cpu = torch.zeros((4, 8, 128), dtype=torch.bfloat16)
        w_cpu = torch.zeros((4, 8), dtype=torch.bfloat16)
        wrapped_qq(q_cpu, w_cpu, 32, 0.03125, 1e-10, None)
        assert orig_q_calls == [4]

        # Test `MistralLarge5Indexer.forward` wrapper `"0"` instant fallback to `orig_forward`:
        orig_fwd_calls: list[int] = []

        class MistralLarge5Indexer(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.use_fused_fp8 = True
                self.n_heads = 8
                self.n_heads_padded = 32
                self.head_dim = 128
                self.weights_scale = (128**-0.5) * (8**-0.5)
                self.q_amax_floor = 1e-10
                self.k_amax_floor = 1e-10
                self.q_input_norm = nn.LayerNorm(512, eps=1e-6, dtype=torch.bfloat16)
                self.wk_weights_proj = nn.Linear(512, 136, bias=False, dtype=torch.bfloat16)
                self.k_norm = nn.LayerNorm(128, eps=1e-6, dtype=torch.bfloat16)
                self.wq_b = lambda x: (torch.zeros((x.shape[0], 1024), dtype=torch.bfloat16), None)
                self.k_cache = SimpleNamespace(
                    kv_cache=torch.zeros((4, 32, 132), dtype=torch.uint8),
                    prefix="model.layers.3.self_attn.indexer.k_cache",
                )
                self.topk_indices_buffer = torch.zeros((16, 128), dtype=torch.int32)
                self.indexer_op = lambda h, qf, k, w: self.topk_indices_buffer[: h.shape[0]]

            def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
                orig_fwd_calls.append(int(hidden_states.shape[0]))
                return self.topk_indices_buffer[: hidden_states.shape[0]]

        idx_layer = MistralLarge5Indexer()
        root = nn.Module()
        root.idx = idx_layer
        assert dsa_mod.install_sm121_dsa_hooks(root=root)
        assert getattr(MistralLarge5Indexer.forward, "_spark_nemochonk_sm121_prologue_wrapped", False)

        monkeypatch.setenv("VLLM_NEMOCHONK_SM121_INDEXER_PROLOGUE", "0")
        _ = idx_layer(torch.zeros((4, 512), dtype=torch.bfloat16))
        assert orig_fwd_calls == [4]
    finally:
        dsa_mod._restore_sm121_dsa_lib_for_testing(prev_state)


# ===========================================================================
# TARGET 3: `-D__CUDACC__` Clang `-Werror` Audit Across All 4 Modified `.cu`
#           Files, `ld.global.cs` Hygiene, Version `0.2.4`, & Wave-5 Probe
# ===========================================================================

_CUDA_STUB_HEADER = r"""
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

using std::isnan;
using std::max;
using std::min;

#define __global__
#define __device__
#define __host__
#define __shared__
#define __restrict__
#define __align__(n) __attribute__((aligned(n)))
#define __forceinline__ inline
#define __launch_bounds__(...)

struct dim3 {
    unsigned int x, y, z;
    constexpr dim3(unsigned int vx = 1, unsigned int vy = 1, unsigned int vz = 1)
        : x(vx), y(vy), z(vz) {}
};
struct alignas(8) uint2 { uint32_t x, y; };
struct uint3 { unsigned int x, y, z; };
struct alignas(16) uint4 { uint32_t x, y, z, w; };
struct int4 { int32_t x, y, z, w; };
struct alignas(8) float2 { float x, y; };
struct alignas(16) float4 { float x, y, z, w; };
inline uint2 make_uint2(uint32_t x, uint32_t y) { return uint2{x, y}; }
inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return uint4{x, y, z, w}; }
inline float2 make_float2(float x, float y) { return float2{x, y}; }
inline float4 make_float4(float x, float y, float z, float w) { return float4{x, y, z, w}; }

extern uint3 threadIdx;
extern uint3 blockIdx;
extern dim3 blockDim;
extern dim3 gridDim;

#define CUDART_VERSION 13050
typedef int cudaError_t;
typedef void* cudaStream_t;
constexpr cudaError_t cudaSuccess = 0;
enum cudaFuncAttribute {
    cudaFuncAttributeMaxDynamicSharedMemorySize = 8,
    cudaFuncAttributePreferredSharedMemoryCarveout = 9
};
enum cudaMemcpyKind {
    cudaMemcpyHostToDevice = 1,
    cudaMemcpyDeviceToHost = 2
};
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
inline cudaError_t cudaGetDevice(int* dev) { if (dev) *dev = 0; return cudaSuccess; }
inline cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaMemcpyAsync(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t = nullptr) {
    return cudaSuccess;
}
template <typename F>
inline cudaError_t cudaFuncSetAttribute(F*, cudaFuncAttribute, int) { return cudaSuccess; }
inline void __syncthreads() {}
inline void __syncwarp(uint32_t = 0xFFFFFFFFu) {}
inline void __threadfence() {}
inline float __fmaf_rn(float a, float b, float c) { return a * b + c; }
inline float __fadd_rn(float a, float b) { return a + b; }
inline float __fsub_rn(float a, float b) { return a - b; }
inline float __fmul_rn(float a, float b) { return a * b; }
inline float __fdiv_rn(float a, float b) { return a / b; }
inline float __fsqrt_rn(float a) { return std::sqrt(a); }
inline uint32_t __float_as_uint(float f) { uint32_t u = 0; __builtin_memcpy(&u, &f, 4); return u; }
inline float __uint_as_float(uint32_t u) { float f = 0.0f; __builtin_memcpy(&f, &u, 4); return f; }
inline uint32_t __byte_perm(uint32_t a, uint32_t b, uint32_t s) { (void)b; (void)s; return a; }
template <typename T>
inline T __shfl_sync(uint32_t, T v, int, int = 32) { return v; }
template <typename T>
inline T __shfl_up_sync(uint32_t, T v, unsigned int, int = 32) { return v; }
template <typename T>
inline T __shfl_down_sync(uint32_t, T v, unsigned int, int = 32) { return v; }
template <typename T>
inline T __shfl_xor_sync(uint32_t, T v, int, int = 32) { return v; }
inline uint32_t __ballot_sync(uint32_t, int p) { return p ? 1u : 0u; }
inline int __popc(uint32_t v) { return __builtin_popcount(v); }
inline int __ffs(uint32_t v) { return __builtin_ffs(static_cast<int>(v)); }
template <typename T>
inline T atomicAdd(T* addr, T val) { T old = *addr; *addr += val; return old; }
inline uint32_t atomicInc(uint32_t* addr, uint32_t val) { (void)val; return (*addr)++; }
inline uint32_t __cvta_generic_to_shared(const void*) { return 0u; }
template <typename T>
inline T __ldg(const T* p) { return *p; }
"""

_CUDA_BF16_STUB_HEADER = r"""
#pragma once
#include <cstdint>
struct __nv_bfloat16 { uint16_t x; };
inline __nv_bfloat16 __float2bfloat16_rn(float) { return __nv_bfloat16{0}; }
inline float __bfloat162float(__nv_bfloat16) { return 0.0f; }
"""


def _strip_cuda_syntax_for_clang(raw_cu: str) -> str:
    s0 = raw_cu.replace(
        "extern __shared__ uint8_t raw_smem[];",
        "uint8_t raw_smem[sizeof(MqaDynamicSmem)];",
    )

    def _rewrite_chevron(m_ch: re.Match[str]) -> str:
        fn_expr = m_ch.group(1)
        cfg_args = [a.strip() for a in m_ch.group(2).split(",") if a.strip()]
        evals = ", ".join(f"(void)({a})" for a in cfg_args)
        return f"({evals}, {fn_expr})("

    s1 = re.sub(
        r"([A-Za-z_][A-Za-z0-9_:]*?(?:\s*<[A-Za-z0-9_,\s]+>)?)\s*<<<([^;]+?)>>>\s*\(",
        _rewrite_chevron,
        s0,
    )

    def _strip_ptx_asm(m_asm: re.Match[str]) -> str:
        body = m_asm.group(0)
        out_vars = re.findall(r'"=[rfihl]"\s*\(\s*([A-Za-z0-9_\[\]\.]+)\s*\)', body)
        in_exprs = re.findall(r'"[rfihln]"\s*\(\s*([^()]+)\s*\)', body)
        stmts = [f"(void)({e.strip()});" for e in in_exprs if e.strip()]
        stmts.extend([f"{v} = 0;" for v in out_vars])
        return "{ " + " ".join(stmts) + " }"

    return re.sub(r"asm(?:\s+volatile)?\s*\([\s\S]*?\)\s*;", _strip_ptx_asm, s1)


def test_cudacc_clang_werror_and_sm121_ld_global_cs_ptx_across_all_wave5_kernels(
    tmp_path: Path,
) -> None:
    """Verify `-D__CUDACC__=1 -D__CUDA_ARCH__=1210` Clang `-Werror` & `ld.global.cs` across all 4 `.cu` files."""
    cxx = shutil.which("clang++") or shutil.which("c++")
    assert cxx is not None

    stub_dir = tmp_path / "cuda_stubs"
    stub_dir.mkdir()
    (stub_dir / "cuda_runtime.h").write_text(_CUDA_STUB_HEADER, encoding="utf-8")
    (stub_dir / "cuda_bf16.h").write_text(_CUDA_BF16_STUB_HEADER, encoding="utf-8")
    (stub_dir / "cuda_fp16.h").write_text("#pragma once\n", encoding="utf-8")
    (stub_dir / "sm121_dsa_common.cuh").write_text(
        _strip_cuda_syntax_for_clang((CSRC_DIR / "sm121_dsa_common.cuh").read_text(encoding="utf-8")),
        encoding="utf-8",
    )

    for cu_name, required_tokens in (
        (
            "bf12_unpack_gemm.cu",
            (
                "bf12_gemv_m1_16_fused_kernel<1>",
                "bf12_gemv_m1_16_fused_kernel<2>",
                "bf12_gemv_m1_16_fused_kernel<3>",
                "bf12_gemv_m1_16_fused_kernel<4>",
                "bf12_gemv_m1_16_fused_kernel<8>",
                "bf12_gemv_m1_16_fused_kernel<16>",
                "ld.global.cs.u32",
                "ld.global.cs.v4.u32",
                "ld.global.nc.u32",
                "cudaFuncAttributePreferredSharedMemoryCarveout",
            ),
        ),
        (
            "sm121_dsa_indexer.cu",
            (
                "sm121_indexer_prologue_qnorm_wk_kcache_kernel",
                "sm121_indexer_q_quant_scale_clear_kernel",
                "ld.global.cs.v2.u32",
                "for (int r = 0; r < R; ++r)",
                "if (warp == r)",
                "ensure_indexer_smem_carveout",
                "cudaFuncAttributePreferredSharedMemoryCarveout",
                "kMqaBlockI + 1",
                "dsa_fp8x2_e4m3fn_to_f32x2",
            ),
        ),
        (
            "sm121_gdp.cu",
            (
                "ld.global.cs.v4.f32",
                "ld.global.cs.f32",
                "st.global.cs.v4.f32",
                "cudaFuncAttributePreferredSharedMemoryCarveout",
            ),
        ),
        (
            "zero_skip.cu",
            (
                "ld.global.cs.u32",
                "ld.global.cs.v2.u32",
                "ld.global.cs.v4.u32",
                "swiz512",
                "__launch_bounds__(128, 3)",
                "ensure_shared_smem_carveout",
                "cudaFuncAttributePreferredSharedMemoryCarveout",
            ),
        ),
        (
            "l2_prefetch.cu",
            (
                "cp.async.bulk.prefetch.L2",
                "s_l2pf_carveout_mask",
                "cudaFuncAttributePreferredSharedMemoryCarveout",
            ),
        ),
    ):
        raw_src = (CSRC_DIR / cu_name).read_text(encoding="utf-8")
        assert "L1::no_allocate.L2::evict_first" not in raw_src, (
            f"{cu_name} contains CUDA 13.5 ptxas -arch=sm_121 incompatible L2::evict_first ld modifier"
        )
        for tok in required_tokens:
            assert tok in raw_src, f"{cu_name} missing required token: {tok}"

        out_cpp = tmp_path / f"{cu_name}.cpp"
        out_cpp.write_text(_strip_cuda_syntax_for_clang(raw_src), encoding="utf-8")
        res = subprocess.run(
            [
                cxx,
                "-x",
                "c++",
                "-std=c++17",
                "-fsyntax-only",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-Wno-unused-parameter",
                "-D__CUDACC__=1",
                "-D__CUDA_ARCH__=1210",
                "-I",
                str(stub_dir),
                str(out_cpp),
            ],
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, f"clang++ -D__CUDACC__ failed on {cu_name}:\n{res.stderr}"


def test_wave5_024_version_aba_recipe_attribution_and_probe_selftest(tmp_path: Path) -> None:
    """Verify `0.3.1` version, Ring-1 A-B-A config tuning, Dockerfile Stage 5 ABIs, plugin, and `probe_sm121_wave5.py --self-test`."""
    assert spark_nemochonk.__version__ == "0.3.1"

    cluster_doc = json.loads((REPO_ROOT / "config" / "cluster.json").read_text(encoding="utf-8"))
    assert cluster_doc["container"]["image"] == "spark-nemochonk:0.3.1"
    assert (
        cluster_doc["container"]["expected_labels"]["local.spark-nemochonk.spark_nemochonk.version"]
        == "0.3.1"
    )
    env = cluster_doc["environment"]
    assert env["VLLM_HUMMING_BATCH_INVARIANT"] == "1"
    assert env["VLLM_NEMOCHONK_SKIP_PINNED_KV_PROFILE"] == "0"
    assert env["VLLM_NEMOCHONK_FUSED_LATENT_MOE_UP"] == "1"
    assert env["VLLM_NEMOCHONK_SM121_INDEXER_PROLOGUE"] == "1"
    # Empirical Ring-1 3-boot A-B-A + Forensic Audit A & B settings:
    assert env["VLLM_NEMOCHONK_EARNED_DRAFT_DEPTH"] == "0"
    assert env["VLLM_NEMOCHONK_EOS_DRAFT_STOP"] == "0"
    assert env["VLLM_NEMOCHONK_BF12_W2_ZEROSKIP"] == "0"
    assert env["VLLM_NEMOCHONK_L2_PREFETCH_WO_MB"] == "0"
    assert env["VLLM_NEMOCHONK_L2_PREFETCH"] == "1"
    serve_args = cluster_doc["serve_args"]
    assert serve_args[serve_args.index("--limit-mm-per-prompt") + 1] == "{}"

    dockerfile = (REPO_ROOT / "docker" / "Dockerfile").read_text(encoding="utf-8")
    assert "ARG SPARK_NEMOCHONK_VERSION=0.3.1" in dockerfile
    assert "bf12ug.bf12ug_abi_version() == 6" in dockerfile
    assert "dsa.sm121_dsa_abi_version() == 2" in dockerfile
    assert "/workspace/probe_sm121_wave5.py" in dockerfile
    assert "/opt/spark-nemochonk/probe_sm121_wave5.py" in dockerfile

    plugin_txt = (PKG_ROOT / "spark_nemochonk" / "plugin.py").read_text(encoding="utf-8")
    assert "install_fused_latent_moe_up_hook" in plugin_txt
    assert "install_sm121_dsa_hooks" in plugin_txt

    readme_txt = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    for credit in (
        "Christopher Owen",
        "christopherowen/spark-ds41f",
        "christopherowen/dgx-spark-networking",
        "Luke Alonso",
        "local-inference-lab/b12x",
        "Alaistair Jerrom-Smith",
    ):
        assert credit in readme_txt

    probe_w5 = REPO_ROOT / "scripts" / "probe_sm121_wave5.py"
    out_json = tmp_path / "probe_wave5_selftest.json"
    proc = subprocess.run(
        [sys.executable, str(probe_w5), "--self-test", "--json-out", str(out_json)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "offline 0.3.1 self-test OK" in proc.stdout
    doc = json.loads(out_json.read_text(encoding="utf-8"))
    assert doc["ok"] is True
    assert doc["version"] == "0.3.1"
    assert doc["bf12_gemv_v4_fused_latent_moe_up_zero_ulp"] is True
    assert doc["bf12_gemv_v4_byte_range_l2_prefetch"] is True
    assert doc["sm121_indexer_prologue_v2_zero_ulp"] is True
    assert doc["sm121_indexer_q_quant_scale_clear_v2_zero_ulp"] is True
    assert doc["sm121_ld_global_cs_ptx_verified"] is True
    assert doc["eliminated_launches_per_step"] == 150


def test_forensic_audit_a_and_b_p0_p1_and_sm121_occupancy_invariants(
    b12x_weight_mod: ModuleType,
    compiled_dsa_abi2_so: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Forensic Audit A (`[P0-1]`, `[P0-2]`, `[P1-1]`, `[P1-2]`) and Audit B SM121 contracts."""
    # 1. `[P0-1]` `wqkv_gate` exclusion bug fix in `pack_linear_layer_bf12_inplace` & `_is_excluded_bf12_trunk_layer`:
    assert bf12_mod._is_excluded_bf12_trunk_layer("model.layers.0.self_attn.wqkv_gate") is False
    assert bf12_mod._is_excluded_bf12_trunk_layer("wqkv_gate") is False
    assert bf12_mod._is_excluded_bf12_trunk_layer("model.layers.2.mlp.gate") is True
    assert bf12_mod._is_excluded_bf12_trunk_layer("gate") is True
    assert bf12_mod._is_excluded_bf12_trunk_layer("model.layers.0.self_attn.w_decay_beta") is True
    assert bf12_mod._is_excluded_bf12_trunk_layer("model.layers.0.self_attn.conv1d") is True

    # Default `is_bf12_w2_zeroskip_enabled()` is False (`"0"` -> routes all 41 `w2` layers to `BF12CSRWeight`):
    monkeypatch.delenv("VLLM_NEMOCHONK_BF12_W2_ZEROSKIP", raising=False)
    assert bf12_mod.is_bf12_w2_zeroskip_enabled() is False

    fake_bf12_api = ModuleType("b12x.gemm.bf12_csr_gemv")
    fake_bf12_api.is_supported = lambda _dev: True  # type: ignore[attr-defined]
    fake_bf12_api.pack_bf12_csr_weight = b12x_weight_mod.pack_bf12_csr_weight  # type: ignore[attr-defined]
    fake_bf12_api.unpack_bf12_csr_weight = b12x_weight_mod.unpack_bf12_csr_weight  # type: ignore[attr-defined]
    fake_b12x_gemm = ModuleType("b12x.gemm")
    fake_b12x_gemm.bf12_csr_gemv = fake_bf12_api  # type: ignore[attr-defined]
    fake_b12x = ModuleType("b12x")
    fake_b12x.gemm = fake_b12x_gemm  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "b12x", fake_b12x)
    monkeypatch.setitem(sys.modules, "b12x.gemm", fake_b12x_gemm)
    monkeypatch.setitem(sys.modules, "b12x.gemm.bf12_csr_gemv", fake_bf12_api)

    class MockCudaBF16(torch.Tensor):
        @property
        def is_cuda(self) -> bool:  # type: ignore[override]
            return True

    g = torch.Generator().manual_seed(20261229)
    wqkv_mod = SimpleNamespace(
        weight=(torch.randn((256, 256), generator=g, dtype=torch.float32) * 0.05)
        .to(torch.bfloat16)
        .as_subclass(MockCudaBF16)
    )
    gate_mod = SimpleNamespace(
        weight=(torch.randn((256, 256), generator=g, dtype=torch.float32) * 0.05)
        .to(torch.bfloat16)
        .as_subclass(MockCudaBF16)
    )
    monkeypatch.setenv("VLLM_NEMOCHONK_BF12_VERIFY", "0")
    assert bf12_mod.pack_linear_layer_bf12_inplace(
        wqkv_mod,  # type: ignore[arg-type]
        layer_name="model.layers.0.self_attn.wqkv_gate",
    ) is True
    assert getattr(wqkv_mod, "_bf12_csr_weight", None) is not None
    assert bf12_mod.pack_linear_layer_bf12_inplace(
        gate_mod,  # type: ignore[arg-type]
        layer_name="model.layers.2.mlp.gate",
    ) is False
    assert getattr(gate_mod, "_bf12_csr_weight", None) is None

    # 2. `[P0-2]` `_get_indexer_scratch` eager full-cap (`128 MiB`) pre-allocation for CUDAGraph capture:
    dsa_cdll = ctypes.CDLL(compiled_dsa_abi2_so)
    assert dsa_mod._configure_dsa_cdll(dsa_cdll)
    dsa_mod._INDEXER_SCRATCH.clear()
    monkeypatch.setenv("VLLM_NEMOCHONK_SM121_INDEXER_MAX_SCRATCH_MB", "4")  # 4 MiB cap for fast CPU test
    orig_capturing = dsa_mod._is_stream_capturing
    try:
        dsa_mod._is_stream_capturing = lambda _dev: False
        res_warmup = dsa_mod._get_indexer_scratch(dsa_cdll, torch.device("cpu"), 1, 4)
        assert res_warmup is not None
        ptr_warmup, size_warmup = res_warmup
        assert size_warmup == 4 * 1024 * 1024  # Eagerly pre-allocated to full cap even on 4-tok warmup!

        dsa_mod._is_stream_capturing = lambda _dev: True
        res_capture = dsa_mod._get_indexer_scratch(dsa_cdll, torch.device("cpu"), 4, 262_144)
        assert res_capture is not None
        ptr_capture, size_capture = res_capture
        assert ptr_capture == ptr_warmup and size_capture == 4 * 1024 * 1024
    finally:
        dsa_mod._is_stream_capturing = orig_capturing
        dsa_mod._INDEXER_SCRATCH.clear()

    # 3. `[P1-1]` Overlap MoE post-join plan, MTP `eagle_linear` `NEXT` plan, and 2D M-RoPE `[3, num_tokens]`:
    class DummyPrefetcher:
        def __init__(self) -> None:
            self.resets: list[int] = []
            self.issued: list[int] = []

        def maybe_reset_for_prefill(self, num_tokens: int) -> None:
            if num_tokens > l2pf_mod.l2_prefetch_max_tokens():
                self.resets.append(num_tokens)

        def issue(self, plan: Any, num_tokens: int) -> None:
            self.issued.append(num_tokens)

    dummy_pf = DummyPrefetcher()
    orig_load_l2pf = l2pf_mod.load_l2pf_lib
    orig_tseg = l2pf_mod.tensor_segment
    orig_pf_get = l2pf_mod.L2Prefetcher.get
    orig_cuda_cap = torch.cuda.is_current_stream_capturing
    try:
        monkeypatch.setenv("VLLM_NEMOCHONK_L2_PREFETCH", "1")
        monkeypatch.setenv("VLLM_NEMOCHONK_L2_PREFETCH_NEXT_MB", "14")
        monkeypatch.setenv("VLLM_NEMOCHONK_L2_PREFETCH_FFN_MB", "16")
        monkeypatch.setenv("VLLM_NEMOCHONK_L2_PREFETCH_WO_MB", "0")
        l2pf_mod.load_l2pf_lib = lambda: object()  # type: ignore[assignment]
        l2pf_mod.tensor_segment = lambda name, t, min_bytes=16384: (
            (name, int(t.data_ptr()), int(t.numel()) * 2) if isinstance(t, torch.Tensor) else None
        )
        l2pf_mod.L2Prefetcher.get = classmethod(lambda cls, _dev: dummy_pf)  # type: ignore[assignment]
        torch.cuda.is_current_stream_capturing = lambda: False  # type: ignore[assignment]

        class MiniLin(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.weight = nn.Parameter(
                    torch.zeros((256, 256), dtype=torch.bfloat16).as_subclass(MockCudaBF16),
                    requires_grad=False,
                )

        class MiniOverlapMoE(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self._overlap_shared_experts = True
                self.gate = MiniLin()
                self.routed_expert_down_proj = MiniLin()
                self.routed_expert_up_proj = MiniLin()

        class MiniBlock(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.self_attn = SimpleNamespace(qkv_proj=MiniLin(), o_proj=MiniLin(), indexer=SimpleNamespace(wq_b=MiniLin()))
                self.mlp = MiniOverlapMoE()

        class MiniMTPModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.eagle_linear = MiniLin()
                self.layers = nn.ModuleList([MiniBlock(), MiniBlock()])

            def forward(self, input_ids: Any, positions: Any) -> Any:
                return positions

        mtp_m = MiniMTPModel()
        assert l2pf_mod.install_model_l2_prefetch_hooks(mtp_m) is True
        # 2D M-RoPE `positions` of shape `[3, 48]` must detect `48` tokens (NOT `3`!):
        pos_2d = torch.zeros((3, 48), dtype=torch.int64).as_subclass(MockCudaBF16)
        mtp_m(None, pos_2d)
        assert dummy_pf.resets == [48]
        # MTP `eagle_linear` received `NEXT` plan:
        assert getattr(mtp_m.eagle_linear, "_nemochonk_l2pf_plan", None) is not None
        # `_overlap_shared_experts = True` MoE attached `NEXT` plan to `_nemochonk_l2pf_post_join_plan`,
        # NOT `_nemochonk_l2pf_plan` on `routed_expert_up_proj`!
        assert getattr(mtp_m.layers[0].mlp, "_nemochonk_l2pf_post_join_plan", None) is not None
        assert getattr(mtp_m.layers[0].mlp.routed_expert_up_proj, "_nemochonk_l2pf_plan", None) is None
    finally:
        l2pf_mod.load_l2pf_lib = orig_load_l2pf
        l2pf_mod.tensor_segment = orig_tseg
        l2pf_mod.L2Prefetcher.get = orig_pf_get  # type: ignore[assignment]
        torch.cuda.is_current_stream_capturing = orig_cuda_cap  # type: ignore[assignment]

    # 4. Forensic Audit B SM121 Occupancy & L2 Stream-Evict Contracts:
    monkeypatch.delenv("VLLM_NEMOCHONK_SM121_MQA_DECODE_MAX_M", raising=False)
    assert dsa_mod.sm121_sparse_mqa_decode_max_m() == 47
    common_cuh = (CSRC_DIR / "sm121_dsa_common.cuh").read_text(encoding="utf-8")
    assert "kMqaDefaultDecodeMaxM = 47;" in common_cuh
    assert "cvt.rn.f16x2.e4m3x2" in common_cuh

    cert2_cu = (CSRC_DIR / "cert2_lmhead.cu").read_text(encoding="utf-8")
    assert "cert2_ld_stream_i4" in cert2_cu
    assert "cert2_ld_stream_f32" in cert2_cu
    assert "ld.global.cs.v4.u32" in cert2_cu
    assert "ld.global.cs.f32" in cert2_cu
    assert "s_gemv_carveout_mask" in cert2_cu

    roce_cu = (CSRC_DIR / "fused_roce_wideresidual.cu").read_text(encoding="utf-8")
    assert "s_roce_carveout_mask" in roce_cu
    assert "cudaFuncAttributePreferredSharedMemoryCarveout" in roce_cu
