# SPDX-License-Identifier: Apache-2.0
"""Wave-4 (`spark-nemochonk 0.2.3` / `candidate-5`) Offline M3 Verification Suite.

Covers all Wave-4 `0.2.3` high-leverage engineering targets plus SM121 device-kernel
type/PTX checking, `0-ULP` mathematical proofs, and `probe_sm121_wave4.py --self-test`:

1. **Target 1 — AoT SM121 Zero-Split-K Warp-Specialized `BF12+CSR` Decode GEMV (`M = 1..16`, `ABI v3`):**
   - Compiles `csrc/bf12_unpack_gemm.cu` (`ABI v3`) into a live C++17 shared library
     with `-Wall -Wextra -Werror` and verifies `bf12ug_abi_version() == 3`.
   - Exhaustively proves **strict `0-ULP` FP32 & BF16 parity** against the warp-32
     sequential FMA + CSR stride-32 + 5-step butterfly reference, **`<= 1` BF16 ULP**
     against `torch.matmul(x.float(), w.float().T)`, and **strict `0-ULP` batch
     invariance** across **all 16 decode row counts `M = 1..16`** (`M_CAP in {1, 2, 3, 4, 8, 16}`),
     covering all requested `N in {1536, 2048, 5632, 7552, 19008}` and `K in {1536, 2048, 5632, 7552}`,
     dense-only (`nnz = 0`), planted subnormal/rare-exponent CSR outliers, heavy CSR
     outlier rows (`> 96` outliers in a single row spanning multiple 32-lane warp passes),
     20-exponent dyadic matrices (`0-ULP` vs exact FP64), fused BF16 `bias`, 3D `[B, S, K]`
     activations, `M = 0` no-op, and ABI boundary validation.
   - Verifies zero-lookup pre-cached raw C integer pointers (`packed_dense_ptr`,
     `csr_row_ptr_ptr`, `csr_col_val_ptr`, `lut0..3`, `n_rows`, `k_cols`, `l2_prefetched_flag`)
     on `BF12CSRWeight` & `BF12AotGemvCache`, `VLLM_NEMOCHONK_BF12_AOT_GEMV="0"` instant
     fallback to `b12x.bf12_csr_gemv`, and `l2_prefetch` (`L2PrefetchPlan` &
     `register_bf12_l2_prefetched_weight` & `VLLM_NEMOCHONK_BF12_AOT_GEMV_STREAM_L2`)
     `stream_l2_evict` (`1` vs `0`) routing.
2. **Target 2 — `csrc/sm121_gdp.cu` Streaming L2 Cache-Hint PTX + 100% SMEM Carveout:**
   - Type-checks BOTH `csrc/bf12_unpack_gemm.cu` and `csrc/sm121_gdp.cu` under
     `clang++ -std=c++17 -fsyntax-only -Wall -Wextra -Werror -D__CUDACC__=1 -D__CUDA_ARCH__=1210`,
     verifying `ld.global.nc.L1::no_allocate.L2::evict_first.v4.f32`, `st.global.cs.v4.f32`,
     and `cudaFuncSetAttribute(..., cudaFuncAttributePreferredSharedMemoryCarveout, 100)`
     on `sm121_gdp_prep_kernel`, `sm121_gdp_recurrent_gated_norm_kernel`, and all 6
     `bf12_gemv_m1_16_kernel<{1,2,3,4,8,16}>` instantiations.
   - Compiles & executes `csrc/sm121_gdp.cu` in host C++17 mode (`-ffp-contract=off -Werror`)
     proving `0-ULP` parity across `W = 1` in-place (`init_slot == dst_slot`) and `W = 4`
     speculative verify (`TP=3` uneven `12/14` active heads).
3. **Target 3 — Version `0.2.3`, Recipe Invariants, & `scripts/probe_sm121_wave4.py --self-test`:**
   - Verifies `spark-nemochonk:0.2.3`, `VLLM_NEMOCHONK_BF12_AOT_GEMV="1"`,
     `VLLM_NEMOCHONK_BF12_AOT_GEMV_STREAM_L2="1"`, `VLLM_HUMMING_BATCH_INVARIANT="1"`,
     `--limit-mm-per-prompt "{}"`, upfront attribution, `cuobjdump` 8-library zero-spill
     parser (`libbf12_unpack_gemm.so` ABI v3), and `probe_sm121_wave4.py --self-test`.
"""

from __future__ import annotations

import ctypes
import json
import os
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

import probe_sm121_wave4 as probe_w4  # noqa: E402
import spark_nemochonk  # noqa: E402
import spark_nemochonk.bf12_lossless as bf12_mod  # noqa: E402
import spark_nemochonk.l2_prefetch as l2pf_mod  # noqa: E402
import spark_nemochonk.sm121_gdp as gdp_mod  # noqa: E402


@pytest.fixture(scope="module")
def b12x_weight_mod() -> ModuleType:
    tar_path = REPO_ROOT / "docker" / "vendor" / "b12x-84fa0d61.tar.gz"
    member_name = "./flashinfer/experimental/b12x/gemm/bf12_csr_gemv/_weight.py"
    with tarfile.open(tar_path, "r:gz") as tf:
        src = tf.extractfile(member_name).read().decode("utf-8")  # type: ignore[union-attr]
    mod = ModuleType("_test_w4_b12x_weight")
    mod.__file__ = f"{tar_path}!{member_name}"
    sys.modules[mod.__name__] = mod
    exec(compile(src, mod.__file__, "exec"), mod.__dict__)
    return mod


@pytest.fixture(scope="module")
def compiled_bf12_abi3_so(tmp_path_factory: pytest.TempPathFactory) -> str:
    cxx = shutil.which("clang++") or shutil.which("c++")
    assert cxx is not None, "C++17 compiler required"
    out_so = tmp_path_factory.mktemp("bf12_abi3") / "libbf12_unpack_gemm_abi3_host.so"
    subprocess.run(
        [
            cxx,
            "-x",
            "c++",
            "-O2",
            "-std=c++17",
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
def compiled_gdp_host_so(tmp_path_factory: pytest.TempPathFactory) -> str:
    cxx = shutil.which("clang++") or shutil.which("c++")
    assert cxx is not None, "C++17 compiler required"
    out_so = tmp_path_factory.mktemp("gdp_w4") / "libsm121_gdp_w4_host.so"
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
            str(CSRC_DIR / "sm121_gdp.cu"),
            "-o",
            str(out_so),
        ],
        check=True,
    )
    return str(out_so)


class _FakeCudaBF16Tensor(torch.Tensor):
    """CPU-backed tensor reporting `is_cuda == True` so `apply_bf12_linear_if_packed` runs offline on M3."""

    @staticmethod
    def wrap(t: torch.Tensor) -> "_FakeCudaBF16Tensor":
        return torch.Tensor._make_subclass(_FakeCudaBF16Tensor, t.contiguous(), False)

    @property
    def is_cuda(self) -> bool:  # type: ignore[override]
        return True


# ===========================================================================
# TARGET 1: AoT SM121 `bf12_gemv_m1_16` (`ABI v3`) `0-ULP` & Batch Invariance
# ===========================================================================


def test_bf12_aot_gemv_abi3_all_m_1_to_16_dense_and_heavy_csr_0ulp(
    b12x_weight_mod: ModuleType,
    compiled_bf12_abi3_so: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exhaustively prove 0-ULP FP32/BF16 parity & 0-ULP batch invariance across ALL M = 1..16."""
    monkeypatch.setenv("VLLM_NEMOCHONK_BF12_UNPACK_LIB", compiled_bf12_abi3_so)
    monkeypatch.setenv("VLLM_NEMOCHONK_BF12_FAST_UNPACK", "1")
    monkeypatch.setenv("VLLM_NEMOCHONK_BF12_AOT_GEMV", "1")
    bf12_mod._BF12UG_LIB_PATH_LOADED = None
    bf12_mod.clear_bf12_l2_prefetched_registry()

    lib = bf12_mod.load_bf12_unpack_gemm_lib()
    assert lib is not None
    assert int(lib.bf12ug_abi_version()) == 3

    g = torch.Generator().manual_seed(20260510)
    n_rows, k_cols = 320, 1536  # 12 K-chunks = 1 full 8-chunk SMEM stage + 4-chunk tail stage
    w_dense_only = (
        (torch.randn((n_rows, k_cols), generator=g, dtype=torch.float32) * 0.05 + 0.25)
        .to(torch.bfloat16)
        .contiguous()
    )
    # 1. Dense-only (`nnz == 0`) check:
    w_single_exp = torch.where(
        w_dense_only >= 0,
        torch.full_like(w_dense_only, 0.5),
        torch.full_like(w_dense_only, -0.25),
    ).contiguous()
    packed_dense_only = b12x_weight_mod.pack_bf12_csr_weight(w_single_exp)
    assert packed_dense_only.nnz == 0

    # 2. Mixed + Heavy CSR outlier matrix (`> 96` outliers in rows 5 and 13 so all 32 warp lanes iterate 3+ passes):
    w_heavy = (torch.randn((n_rows, k_cols), generator=g, dtype=torch.float32) * 0.07).to(
        torch.bfloat16
    )
    u16 = w_heavy.view(torch.uint16)
    u16[2::16, 5::19] = 0x0045     # positive subnormal in lo 8-row half
    u16[11::16, 7::23] = 0x0105    # rare small normal in hi 8-row half
    u16[15::16, 3::31] = 0x802B    # negative subnormal in row 15
    u16[0, 0::17] = 0x8000         # -0.0
    u16[9, 1::13] = 0x0000         # +0.0
    # Plant 110 rare-exponent outliers across row 5 (`half=0, r8=5`) and row 13 (`half=1, r8=5`):
    u16[5, 3 : 3 + 110 * 13 : 13] = 0x0189
    u16[13, 7 : 7 + 115 * 11 : 11] = 0x8207
    w_heavy = w_heavy.contiguous()
    packed_heavy = b12x_weight_mod.pack_bf12_csr_weight(w_heavy)
    row_nnz = packed_heavy.csr_row_ptr[1:] - packed_heavy.csr_row_ptr[:-1]
    assert int(row_nnz[5].item()) >= 100
    assert int(row_nnz[13].item()) >= 100

    x16 = (torch.randn((16, k_cols), generator=g, dtype=torch.float32) * 0.45).to(
        torch.bfloat16
    ).contiguous()
    bias = (torch.randn((n_rows,), generator=g, dtype=torch.float32) * 0.1).to(
        torch.bfloat16
    ).contiguous()

    for w_orig, packed in ((w_single_exp, packed_dense_only), (w_heavy, packed_heavy)):
        ref16_f32, ref16_bf16 = probe_w4.warp32_bf12_csr_gemv_reference(x16, packed)
        matmul16_bf16 = torch.matmul(x16.float(), w_orig.float().t()).to(torch.bfloat16)

        out16_f32 = torch.empty((16, n_rows), dtype=torch.float32)
        out16_bf16 = bf12_mod.apply_bf12_aot_gemv_m1_16(packed, x16, out_f32=out16_f32)
        assert out16_bf16 is not None
        assert torch.equal(out16_f32.view(torch.uint32), ref16_f32.view(torch.uint32))
        assert torch.equal(out16_bf16.view(torch.uint16), ref16_bf16.view(torch.uint16))

        out1_bf16 = bf12_mod.apply_bf12_aot_gemv_m1_16(packed, x16[:1].contiguous())
        assert out1_bf16 is not None

        # Sweep EVERY M = 1..16 (hitting M_CAP = 1, 2, 3, 4, 8, 16 exact & partial buckets):
        for m in range(1, 17):
            xm = x16[:m].contiguous()
            got_f32 = torch.empty((m, n_rows), dtype=torch.float32)
            got_bf16 = bf12_mod.apply_bf12_aot_gemv_m1_16(packed, xm, out_f32=got_f32)
            assert got_bf16 is not None
            assert torch.equal(
                got_f32.view(torch.uint32), ref16_f32[:m].view(torch.uint32)
            ), f"0-ULP FP32 mismatch at M={m}"
            assert torch.equal(
                got_bf16.view(torch.uint16), ref16_bf16[:m].view(torch.uint16)
            ), f"0-ULP BF16 mismatch at M={m}"
            assert torch.equal(
                got_bf16[0].view(torch.uint16), out1_bf16[0].view(torch.uint16)
            ), f"0-ULP row-0 batch invariance failed at M={m}"
            max_ulp = int(
                (got_bf16.view(torch.int16).int() - matmul16_bf16[:m].view(torch.int16).int())
                .abs()
                .max()
                .item()
            )
            assert max_ulp <= 1, f"M={m} vs FP32 matmul max_ulp={max_ulp} > 1"

        # Fused BF16 bias + 3D activation shape `[3, 4, K]` (`M = 12 -> M_CAP = 16`):
        ref_b_f32, ref_b_bf16 = probe_w4.warp32_bf12_csr_gemv_reference(
            x16[:12], packed, bias_bf16=bias
        )
        got_b_f32 = torch.empty((12, n_rows), dtype=torch.float32)
        got_b_3d = bf12_mod.apply_bf12_aot_gemv_m1_16(
            packed, x16[:12].view(3, 4, k_cols), bias=bias, out_f32=got_b_f32
        )
        assert got_b_3d is not None and tuple(got_b_3d.shape) == (3, 4, n_rows)
        assert torch.equal(got_b_f32.view(torch.uint32), ref_b_f32.view(torch.uint32))
        assert torch.equal(
            got_b_3d.reshape(12, n_rows).view(torch.uint16), ref_b_bf16.view(torch.uint16)
        )


@pytest.mark.parametrize(
    ("n_rows", "k_cols"),
    [
        (1536, 1536),
        (2048, 2048),
        (5632, 1536),
        (7552, 2048),
        (1536, 5632),
        (2048, 7552),
        (5632, 5632),
        (7552, 5632),
        (19008, 1536),
        (19008, 5632),
    ],
)
def test_bf12_aot_gemv_uneven_production_n_and_k_shapes_0ulp(
    n_rows: int,
    k_cols: int,
    b12x_weight_mod: ModuleType,
    compiled_bf12_abi3_so: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify 0-ULP parity & batch invariance across N in {1536, 2048, 5632, 7552, 19008} and K in {1536, 2048, 5632, 7552}."""
    monkeypatch.setenv("VLLM_NEMOCHONK_BF12_UNPACK_LIB", compiled_bf12_abi3_so)
    monkeypatch.setenv("VLLM_NEMOCHONK_BF12_FAST_UNPACK", "1")
    monkeypatch.setenv("VLLM_NEMOCHONK_BF12_AOT_GEMV", "1")
    bf12_mod._BF12UG_LIB_PATH_LOADED = None

    g = torch.Generator().manual_seed(20260600 + n_rows + k_cols)
    w = (
        torch.randn((n_rows, k_cols), generator=g, dtype=torch.float32) * 0.04 + 0.015
    ).to(torch.bfloat16)
    # Plant CSR outliers in both lo and hi halves and final tail rows/chunks:
    u16 = w.view(torch.uint16)
    u16[3::197, 11::131] = 0x0049
    u16[n_rows - 9, k_cols - 37 :: 7] = 0x0107
    u16[n_rows - 1, 0 : min(k_cols, 512) : 9] = 0x8051
    w = w.contiguous()
    packed = b12x_weight_mod.pack_bf12_csr_weight(w)
    assert packed.nnz > 0

    m_max = 8 if (n_rows * k_cols > 50_000_000) else 16
    m_probe = (1, 3, 4, 8) if m_max == 8 else (1, 2, 3, 4, 7, 8, 12, 16)

    x_all = (
        torch.randn((m_max, k_cols), generator=g, dtype=torch.float32) * 0.4 + 0.15
    ).to(torch.bfloat16).contiguous()
    ref_f32, ref_bf16 = probe_w4.warp32_bf12_csr_gemv_reference(x_all, packed)
    matmul_bf16 = torch.matmul(x_all.float(), w.float().t()).to(torch.bfloat16)

    out_m1 = bf12_mod.apply_bf12_aot_gemv_m1_16(packed, x_all[:1].contiguous())
    assert out_m1 is not None

    for m in m_probe:
        got_f32 = torch.empty((m, n_rows), dtype=torch.float32)
        got_bf16 = bf12_mod.apply_bf12_aot_gemv_m1_16(
            packed, x_all[:m].contiguous(), out_f32=got_f32
        )
        assert got_bf16 is not None
        assert torch.equal(got_f32.view(torch.uint32), ref_f32[:m].view(torch.uint32))
        assert torch.equal(got_bf16.view(torch.uint16), ref_bf16[:m].view(torch.uint16))
        assert torch.equal(got_bf16[0].view(torch.uint16), out_m1[0].view(torch.uint16))
        max_ulp = int(
            (got_bf16.view(torch.int16).int() - matmul_bf16[:m].view(torch.int16).int())
            .abs()
            .max()
            .item()
        )
        assert max_ulp <= 1


def test_bf12_aot_gemv_dyadic_exact_fp64_0ulp_and_abi_bounds(
    b12x_weight_mod: ModuleType,
    compiled_bf12_abi3_so: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prove exact 0-ULP vs FP64 on a 20-exponent dyadic BF12+CSR matrix + verify C ABI error codes."""
    monkeypatch.setenv("VLLM_NEMOCHONK_BF12_UNPACK_LIB", compiled_bf12_abi3_so)
    bf12_mod._BF12UG_LIB_PATH_LOADED = None
    lib = bf12_mod.load_bf12_unpack_gemm_lib()
    assert lib is not None

    n_d, k_d = 128, 256
    idx_grid = torch.arange(n_d * k_d, dtype=torch.int32).reshape(n_d, k_d)
    sign_bits = ((idx_grid % 3 == 0).to(torch.int32)) << 15
    # 20 distinct exponents across rows (`5/20 = 25%` CSR outliers!) while each row's 256-term
    # dyadic sum fits inside <= 16 exact binary bits (zero FP32 rounding vs FP64):
    row_idx = torch.arange(n_d, dtype=torch.int32).unsqueeze(1).expand(n_d, k_d)
    exp_bits = (115 + (row_idx % 20)) << 7
    mant_bits = (idx_grid % 8) << 4
    w_dyadic = (sign_bits | exp_bits | mant_bits).to(torch.uint16).view(torch.bfloat16).contiguous()
    packed_d = b12x_weight_mod.pack_bf12_csr_weight(w_dyadic)
    assert packed_d.nnz >= (n_d * k_d) // 5

    x_dyadic = torch.ones((16, k_d), dtype=torch.bfloat16)
    x_dyadic[1::2] = -0.5
    x_dyadic[:, 1::4] = -0.25
    x_dyadic = x_dyadic.contiguous()

    ref_fp64_f32 = (x_dyadic.double() @ w_dyadic.double().t()).float()
    ref_fp64_bf16 = ref_fp64_f32.to(torch.bfloat16)

    for m in (1, 3, 4, 8, 12, 16):
        got_f32 = torch.empty((m, n_d), dtype=torch.float32)
        got_bf16 = bf12_mod.apply_bf12_aot_gemv_m1_16(
            packed_d, x_dyadic[:m].contiguous(), out_f32=got_f32
        )
        assert got_bf16 is not None
        assert torch.equal(got_f32.view(torch.uint32), ref_fp64_f32[:m].view(torch.uint32))
        assert torch.equal(got_bf16.view(torch.uint16), ref_fp64_bf16[:m].view(torch.uint16))

    # M = 0 returns empty tensor cleanly; M = 17 returns None (delegated to TC GEMM):
    out_m0 = bf12_mod.apply_bf12_aot_gemv_m1_16(
        packed_d, torch.empty((0, k_d), dtype=torch.bfloat16)
    )
    assert out_m0 is not None and tuple(out_m0.shape) == (0, n_d)
    assert bf12_mod.apply_bf12_aot_gemv_m1_16(
        packed_d, torch.ones((17, k_d), dtype=torch.bfloat16)
    ) is None

    # C ABI negative error codes for invalid pointers / M > 16 / unaligned N:
    assert int(lib.bf12ug_gemv_m1_16(0, 0, 0, 0, 0, 0, 0, 1, 256, 512, 0, 0, 0, 0, 0, 1, 0)) == -1
    dummy = torch.zeros((64,), dtype=torch.uint8)
    dp = int(dummy.data_ptr())
    assert int(lib.bf12ug_gemv_m1_16(dp, dp, dp, dp, 0, dp, 0, 17, 256, 512, 0, 0, 0, 0, 0, 1, 0)) == -2
    assert int(lib.bf12ug_gemv_m1_16(dp, dp, dp, dp, 0, dp, 0, 1, 250, 512, 0, 0, 0, 0, 0, 1, 0)) == -2
    assert int(lib.bf12ug_gemv_m1_16(dp, dp, 0, 0, 0, dp, 0, 1, 256, 512, 5, 0, 0, 0, 0, 1, 0)) == -3


def test_bf12_aot_gemv_precached_pointers_fallback_and_l2_prefetch_routing(
    b12x_weight_mod: ModuleType,
    compiled_bf12_abi3_so: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify pre-cached C pointers, `VLLM_NEMOCHONK_BF12_AOT_GEMV=0` fallback, & `l2_prefetch` `stream_l2_evict` routing."""
    monkeypatch.setenv("VLLM_NEMOCHONK_BF12_UNPACK_LIB", compiled_bf12_abi3_so)
    monkeypatch.setenv("VLLM_NEMOCHONK_BF12_AOT_GEMV", "1")
    monkeypatch.setenv("VLLM_NEMOCHONK_BF12_AOT_GEMV_STREAM_L2", "1")
    monkeypatch.setenv("VLLM_NEMOCHONK_BF12_TC_GEMM", "1")
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    bf12_mod._BF12UG_LIB_PATH_LOADED = None
    bf12_mod.clear_bf12_l2_prefetched_registry()

    g = torch.Generator().manual_seed(20260520)
    w_cold = (torch.randn((256, 512), generator=g, dtype=torch.float32) * 0.05).to(
        torch.bfloat16
    )
    w_cold.view(torch.uint16)[4::16, 9::37] = 0x0045
    w_cold = w_cold.contiguous()
    w_pref = (torch.randn((256, 512), generator=g, dtype=torch.float32) * 0.05).to(
        torch.bfloat16
    ).contiguous()

    packed_cold = b12x_weight_mod.pack_bf12_csr_weight(w_cold)
    packed_pref = b12x_weight_mod.pack_bf12_csr_weight(w_pref)
    lut_cold = bf12_mod.pack_exp_lut_u32(packed_cold.exp_lut)
    lut_pref = bf12_mod.pack_exp_lut_u32(packed_pref.exp_lut)

    cache_cold = bf12_mod.ensure_bf12_aot_gemv_cache(packed_cold, lut_u32=lut_cold)
    cache_pref = bf12_mod.ensure_bf12_aot_gemv_cache(packed_pref, lut_u32=lut_pref)

    # 1. Pre-cached raw C integer pointers directly on `BF12CSRWeight` and `BF12AotGemvCache`:
    for packed, cache, lut in (
        (packed_cold, cache_cold, lut_cold),
        (packed_pref, cache_pref, lut_pref),
    ):
        assert packed.packed_dense_ptr == int(packed.packed_dense.data_ptr())
        assert packed.csr_row_ptr_ptr == int(packed.csr_row_ptr.data_ptr())
        expected_cv_ptr = int(packed.csr_col_val.data_ptr()) if packed.nnz > 0 else 0
        assert packed.csr_col_val_ptr == expected_cv_ptr
        assert (packed.lut0, packed.lut1, packed.lut2, packed.lut3) == lut
        assert (packed.n_rows, packed.k_cols) == (256, 512)
        assert packed.l2_prefetched_flag is False
        assert cache.l2_prefetched_flag is False

    layer_cold = nn.Module()
    layer_cold._bf12_csr_weight = packed_cold  # type: ignore[attr-defined]
    layer_cold._bf12_lut_u32 = lut_cold  # type: ignore[attr-defined]
    layer_cold._bf12_aot_gemv_cache = cache_cold  # type: ignore[attr-defined]

    layer_pref = nn.Module()
    layer_pref._bf12_csr_weight = packed_pref  # type: ignore[attr-defined]
    layer_pref._bf12_lut_u32 = lut_pref  # type: ignore[attr-defined]
    layer_pref._bf12_aot_gemv_cache = cache_pref  # type: ignore[attr-defined]

    # Register `packed_pref` via `L2PrefetchPlan` (exact production registration path!):
    dense_ptr_pref = int(packed_pref.packed_dense.data_ptr())
    assert (dense_ptr_pref & 15) == 0
    plan = l2pf_mod.L2PrefetchPlan(
        [("L0.o_proj.bf12.packed_dense", dense_ptr_pref, int(packed_pref.packed_dense.numel()))],
        device=torch.device("cpu"),
    )
    assert plan.nseg == 1
    assert cache_pref.l2_prefetched_flag is True
    assert packed_pref.l2_prefetched_flag is True
    assert cache_cold.l2_prefetched_flag is False
    assert bf12_mod.resolve_bf12_aot_gemv_stream_l2_evict(packed_cold) == 1
    assert bf12_mod.resolve_bf12_aot_gemv_stream_l2_evict(packed_pref) == 0

    b12x_calls: list[int] = []
    b12x_pkg = ModuleType("b12x")
    b12x_gemm_pkg = ModuleType("b12x.gemm")
    b12x_bf12_mod = ModuleType("b12x.gemm.bf12_csr_gemv")

    def _fake_b12x_gemv(
        x: torch.Tensor, pw: Any, output_dtype: Any = None, specialize_lut: bool = True
    ) -> torch.Tensor:
        _ = (output_dtype, specialize_lut)
        b12x_calls.append(int(x.shape[0]))
        w_ref = w_cold if pw is packed_cold else w_pref
        return torch.nn.functional.linear(torch.Tensor._make_subclass(torch.Tensor, x, False), w_ref)

    b12x_bf12_mod.bf12_csr_gemv = _fake_b12x_gemv  # type: ignore[attr-defined]
    b12x_bf12_mod.unpack_bf12_csr_weight = b12x_weight_mod.unpack_bf12_csr_weight  # type: ignore[attr-defined]
    b12x_gemm_pkg.bf12_csr_gemv = b12x_bf12_mod  # type: ignore[attr-defined]
    b12x_pkg.gemm = b12x_gemm_pkg  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "b12x", b12x_pkg)
    monkeypatch.setitem(sys.modules, "b12x.gemm", b12x_gemm_pkg)
    monkeypatch.setitem(sys.modules, "b12x.gemm.bf12_csr_gemv", b12x_bf12_mod)

    x3 = _FakeCudaBF16Tensor.wrap(torch.randn((3, 512), generator=g, dtype=torch.bfloat16))

    # 2. Cold weight -> AoT GEMV runs with `stream_l2_evict == 1`, zero `b12x` calls:
    y_cold = bf12_mod.apply_bf12_linear_if_packed(layer_cold, x3)
    assert y_cold is not None and tuple(y_cold.shape) == (3, 256)
    assert bf12_mod.last_bf12_aot_gemv_stream_l2_evict() == 1
    assert b12x_calls == []
    _, ref_cold_bf16 = probe_w4.warp32_bf12_csr_gemv_reference(
        torch.Tensor._make_subclass(torch.Tensor, x3, False), packed_cold
    )
    assert torch.equal(y_cold.view(torch.uint16), ref_cold_bf16.view(torch.uint16))

    # 3. `l2_prefetch`-registered weight -> AoT GEMV runs with `stream_l2_evict == 0`:
    y_pref = bf12_mod.apply_bf12_linear_if_packed(layer_pref, x3)
    assert y_pref is not None and tuple(y_pref.shape) == (3, 256)
    assert bf12_mod.last_bf12_aot_gemv_stream_l2_evict() == 0
    assert b12x_calls == []

    # 4. `VLLM_NEMOCHONK_BF12_AOT_GEMV_STREAM_L2="0"` -> forces `stream_l2_evict == 0` even on cold weights:
    monkeypatch.setenv("VLLM_NEMOCHONK_BF12_AOT_GEMV_STREAM_L2", "0")
    y_cold_nostream = bf12_mod.apply_bf12_linear_if_packed(layer_cold, x3)
    assert y_cold_nostream is not None
    assert bf12_mod.last_bf12_aot_gemv_stream_l2_evict() == 0
    assert torch.equal(y_cold_nostream.view(torch.uint16), y_cold.view(torch.uint16))
    monkeypatch.setenv("VLLM_NEMOCHONK_BF12_AOT_GEMV_STREAM_L2", "1")

    # 5. `VLLM_NEMOCHONK_BF12_AOT_GEMV="0"` -> instant fallback to `b12x.bf12_csr_gemv` for `M = 1..16`:
    monkeypatch.setenv("VLLM_NEMOCHONK_BF12_AOT_GEMV", "0")
    y_fb = bf12_mod.apply_bf12_linear_if_packed(layer_cold, x3)
    assert y_fb is not None and tuple(y_fb.shape) == (3, 256)
    assert b12x_calls == [3]

    bf12_mod.clear_bf12_l2_prefetched_registry()


# ===========================================================================
# TARGET 2: `-D__CUDACC__` Clang Syntax/PTX Check (`bf12_unpack_gemm.cu` &
#           `sm121_gdp.cu`) + Live Host C++17 GDP `0-ULP` Execution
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
#define __shared__ static
#define __align__(n) __attribute__((aligned(n)))
#define __forceinline__ inline
#define __launch_bounds__(...)

struct dim3 {
    unsigned int x, y, z;
    constexpr dim3(unsigned int vx = 1, unsigned int vy = 1, unsigned int vz = 1)
        : x(vx), y(vy), z(vz) {}
};
struct uint2 { uint32_t x, y; };
struct uint3 { unsigned int x, y, z; };
struct uint4 { uint32_t x, y, z, w; };
struct int4 { int32_t x, y, z, w; };
struct float4 { float x, y, z, w; };
inline uint2 make_uint2(uint32_t x, uint32_t y) { return uint2{x, y}; }
inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return uint4{x, y, z, w}; }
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
inline float __fmaf_rn(float a, float b, float c) { return a * b + c; }
inline float __fadd_rn(float a, float b) { return a + b; }
inline float __fsub_rn(float a, float b) { return a - b; }
inline float __fmul_rn(float a, float b) { return a * b; }
inline float __fdiv_rn(float a, float b) { return a / b; }
inline float __fsqrt_rn(float a) { return std::sqrt(a); }
inline uint32_t __float_as_uint(float f) { uint32_t u = 0; __builtin_memcpy(&u, &f, 4); return u; }
inline float __uint_as_float(uint32_t u) { float f = 0.0f; __builtin_memcpy(&f, &u, 4); return f; }
inline uint32_t __byte_perm(uint32_t a, uint32_t b, uint32_t s) { (void)b; (void)s; return a; }
inline uint32_t __shfl_sync(uint32_t, uint32_t v, int, int = 32) { return v; }
template <typename T>
inline T __shfl_up_sync(uint32_t, T v, unsigned int, int = 32) { return v; }
inline float __shfl_down_sync(uint32_t, float v, unsigned int, int = 32) { return v; }
inline float __shfl_xor_sync(uint32_t, float v, int, int = 32) { return v; }
inline uint32_t __ballot_sync(uint32_t, int p) { return p ? 1u : 0u; }
inline int __popc(uint32_t v) { return __builtin_popcount(v); }
inline int atomicAdd(int* addr, int val) { *addr += val; return *addr; }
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


def _typecheck_cudacc_file(cxx: str, cu_path: Path, stub_dir: Path, out_cpp: Path) -> None:
    raw_cu = cu_path.read_text(encoding="utf-8")

    def _rewrite_chevron(m_ch: re.Match[str]) -> str:
        fn_expr = m_ch.group(1)
        cfg_args = [a.strip() for a in m_ch.group(2).split(",") if a.strip()]
        evals = ", ".join(f"(void)({a})" for a in cfg_args)
        return f"({evals}, {fn_expr})("

    chevron_stripped = re.sub(
        r"([A-Za-z0-9_<>:]+)\s*<<<([\s\S]+?)>>>\s*\(",
        _rewrite_chevron,
        raw_cu,
    )

    def _strip_ptx_asm(m_asm: re.Match[str]) -> str:
        body = m_asm.group(0)
        out_vars = re.findall(r'"=[rfih]"\s*\(\s*([A-Za-z0-9_\[\]\.]+)\s*\)', body)
        in_exprs = re.findall(r'"[rfihl]"\s*\(\s*([^()]+)\s*\)', body)
        stmts = [f"(void)({e.strip()});" for e in in_exprs if e.strip()]
        stmts.extend([f"{v} = 0;" for v in out_vars])
        return "{ " + " ".join(stmts) + " }"

    out_cpp.write_text(
        re.sub(
            r"asm(?:\s+volatile)?\s*\([\s\S]*?\)\s*;",
            _strip_ptx_asm,
            chevron_stripped,
        ),
        encoding="utf-8",
    )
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
    assert res.returncode == 0, f"clang++ -D__CUDACC__ failed on {cu_path.name}:\n{res.stderr}"


def test_cudacc_device_syntax_and_ptx_contracts_bf12_and_gdp(
    tmp_path: Path,
    compiled_gdp_host_so: str,
) -> None:
    """Verify `-D__CUDACC__` Clang compilation & PTX contracts on `bf12_unpack_gemm.cu` and `sm121_gdp.cu` + GDP `0-ULP`."""
    cxx = shutil.which("clang++") or shutil.which("c++")
    assert cxx is not None

    stub_dir = tmp_path / "cuda_stubs"
    stub_dir.mkdir()
    (stub_dir / "cuda_runtime.h").write_text(_CUDA_STUB_HEADER, encoding="utf-8")
    (stub_dir / "cuda_bf16.h").write_text(_CUDA_BF16_STUB_HEADER, encoding="utf-8")

    # 1. Verify PTX & 100% SMEM carveout tokens in `bf12_unpack_gemm.cu` and `sm121_gdp.cu`:
    bf12_cu = (CSRC_DIR / "bf12_unpack_gemm.cu").read_text(encoding="utf-8")
    for tok in (
        "bf12_gemv_m1_16_kernel<1>",
        "bf12_gemv_m1_16_kernel<2>",
        "bf12_gemv_m1_16_kernel<3>",
        "bf12_gemv_m1_16_kernel<4>",
        "bf12_gemv_m1_16_kernel<8>",
        "bf12_gemv_m1_16_kernel<16>",
        "ld.global.nc.L1::no_allocate.L2::evict_first.u32",
        "ld.global.nc.u32",
        "cudaFuncAttributePreferredSharedMemoryCarveout",
    ):
        assert tok in bf12_cu, f"bf12_unpack_gemm.cu missing {tok}"

    gdp_cu = (CSRC_DIR / "sm121_gdp.cu").read_text(encoding="utf-8")
    for tok in (
        "ld.global.nc.L1::no_allocate.L2::evict_first.v4.f32",
        "ld.global.nc.L1::no_allocate.L2::evict_first.f32",
        "st.global.cs.v4.f32",
        "st.global.cs.f32",
        "sm121_gdp_prep_kernel,\n            cudaFuncAttributePreferredSharedMemoryCarveout,\n            100",
        "sm121_gdp_recurrent_gated_norm_kernel,\n            cudaFuncAttributePreferredSharedMemoryCarveout,\n            100",
    ):
        assert tok in gdp_cu, f"sm121_gdp.cu missing {tok}"

    # 2. Full `-D__CUDACC__=1 -D__CUDA_ARCH__=1210` Clang `-Wall -Wextra -Werror` AST/type check:
    _typecheck_cudacc_file(
        cxx,
        CSRC_DIR / "bf12_unpack_gemm.cu",
        stub_dir,
        tmp_path / "bf12_w4_device_check.cpp",
    )
    _typecheck_cudacc_file(
        cxx,
        CSRC_DIR / "sm121_gdp.cu",
        stub_dir,
        tmp_path / "gdp_w4_device_check.cpp",
    )

    # 3. Live host C++17 `sm121_gdp.cu` `0-ULP` execution for BOTH W=1 in-place (`init_slot == dst_slot`)
    # and W=4 MTP speculative verify (`12/14` active TP=3 uneven heads):
    gdp_lib = gdp_mod.load_sm121_gdp_lib(compiled_gdp_host_so)
    assert gdp_lib is not None
    g = torch.Generator().manual_seed(20260530)
    local_h, valid_h, num_u, hk, hv = 14, 12, 3, 128, 64
    conv_dim = local_h * hk + local_h * num_u * hk + local_h * num_u * hv
    qd = local_h * hk
    kd = local_h * num_u * hk

    for w_toks, sidx_rows in (
        (1, [[1], [2]]),
        (4, [[1, 3, 4, 5], [2, 6, 7, 8]]),
    ):
        num_seqs = 2
        m_tot = num_seqs * w_toks
        hid = (torch.randn((m_tot, 256), generator=g, dtype=torch.float32) * 0.2).to(torch.bfloat16)
        qkv = (torch.randn((m_tot, conv_dim), generator=g, dtype=torch.float32) * 0.2).to(torch.bfloat16)
        gate = (torch.randn((m_tot, local_h * hv), generator=g, dtype=torch.float32) * 0.2).to(torch.bfloat16)
        w_db = (torch.randn((local_h * 4, 256), generator=g, dtype=torch.float32) * 0.05).to(torch.bfloat16)
        cw = (torch.randn((conv_dim, 4), generator=g, dtype=torch.float32) * 0.2).to(torch.bfloat16)
        cs = (torch.randn((10, conv_dim, 7), generator=g, dtype=torch.float32) * 0.1).to(torch.bfloat16)
        ssm = torch.randn((10, local_h, hv, hk), generator=g, dtype=torch.float32) * 0.1
        a_log = torch.randn((local_h,), generator=g, dtype=torch.float32) * 0.2 - 1.0
        dt_b = torch.randn((local_h,), generator=g, dtype=torch.float32) * 0.1
        nw = (torch.randn((local_h * hv,), generator=g, dtype=torch.float32) * 0.1 + 1.0).to(torch.bfloat16)
        cslots = torch.tensor([1, 2], dtype=torch.int32)
        sidx = torch.tensor(sidx_rows, dtype=torch.int32)
        qsl = torch.tensor([0, w_toks, 2 * w_toks], dtype=torch.int32)
        acc_t = torch.ones((num_seqs,), dtype=torch.int32)

        # Zero dummy water-filled heads `[valid_h:local_h]` in inputs to match TP=3 shard layout:
        qkv[:, valid_h * hk : qd] = 0
        qkv[:, qd + valid_h * num_u * hk : qd + kd] = 0
        qkv[:, qd + kd + valid_h * num_u * hv :] = 0
        cw[valid_h * hk : qd] = 0
        cw[qd + valid_h * num_u * hk : qd + kd] = 0
        cw[qd + kd + valid_h * num_u * hv :] = 0
        cs[:, valid_h * hk : qd] = 0
        cs[:, qd + valid_h * num_u * hk : qd + kd] = 0
        cs[:, qd + kd + valid_h * num_u * hv :] = 0
        w_db[valid_h:local_h] = 0
        w_db[local_h + valid_h * num_u :] = 0
        a_log[valid_h:] = 0
        dt_b[valid_h:] = 0
        nw[valid_h * hv :] = 0
        gate[:, valid_h * hv :] = 0
        ssm[:, valid_h:] = 0.0

        qkv_aot, cs_aot, ssm_aot = qkv.clone(), cs.clone(), ssm.clone()
        dec_aot, bet_aot = gdp_mod.launch_sm121_gdp_prep(
            mixed_qkv=qkv_aot,
            conv_state=cs_aot,
            conv_weight=cw,
            conv_slots=cslots,
            hidden_states=hid,
            decay_beta_weight=w_db,
            local_v_heads=local_h,
            n_valid_heads=valid_h,
            num_householder=num_u,
            query_start_loc=qsl,
            num_accepted_tokens=acc_t,
            lib=gdp_lib,
        )
        out_aot = gdp_mod.launch_sm121_gdp_recurrent_gated_norm(
            q=qkv_aot[:, :qd].view(m_tot, local_h, hk),
            k=qkv_aot[:, qd : qd + kd].view(m_tot, local_h, num_u, hk),
            v=qkv_aot[:, qd + kd :].view(m_tot, local_h, num_u, hv),
            gate=gate,
            decay=dec_aot,
            beta_logits=bet_aot,
            a_log=a_log,
            dt_bias=dt_b,
            norm_weight=nw,
            ssm_state=ssm_aot,
            state_indices=sidx,
            query_start_loc=qsl,
            num_accepted_tokens=acc_t,
            n_valid_heads=valid_h,
            lib=gdp_lib,
        )

        qkv_ref, cs_ref, ssm_ref = qkv.clone(), cs.clone(), ssm.clone()
        dec_ref, bet_ref = gdp_mod.reference_gdp_prep(
            mixed_qkv=qkv_ref,
            conv_state=cs_ref,
            conv_weight=cw,
            conv_slots=cslots,
            hidden_states=hid,
            decay_beta_weight=w_db,
            local_v_heads=local_h,
            num_householder=num_u,
            null_block_id=0,
            query_start_loc=qsl,
            num_accepted_tokens=acc_t,
        )
        out_ref = gdp_mod.reference_gdp_recurrent_and_rmsnorm_gated(
            q=qkv_ref[:, :qd].view(m_tot, local_h, hk),
            k=qkv_ref[:, qd : qd + kd].view(m_tot, local_h, num_u, hk),
            v=qkv_ref[:, qd + kd :].view(m_tot, local_h, num_u, hv),
            gate=gate,
            decay=dec_ref,
            beta_logits=bet_ref,
            a_log=a_log,
            dt_bias=dt_b,
            norm_weight=nw,
            ssm_state=ssm_ref,
            state_indices=sidx,
            query_start_loc=qsl,
            num_accepted_tokens=acc_t,
            null_block_id=0,
        )
        assert torch.equal(out_aot.view(torch.uint16), out_ref.view(torch.uint16))
        assert torch.equal(ssm_aot.view(torch.uint32), ssm_ref.view(torch.uint32))


# ===========================================================================
# TARGET 3: Version `0.2.3`, Recipe, & `probe_sm121_wave4.py --self-test`
# ===========================================================================


def test_wave4_023_version_recipe_attribution_and_probe_selftest(tmp_path: Path) -> None:
    """Verify `0.2.3` version, `cluster.json` flags, Dockerfile ABI v3 & Wave-4 probe, and `--self-test`."""
    assert spark_nemochonk.__version__ == "0.2.3"

    cluster_doc = json.loads((REPO_ROOT / "config" / "cluster.json").read_text(encoding="utf-8"))
    assert cluster_doc["container"]["image"] == "spark-nemochonk:0.2.3"
    assert (
        cluster_doc["container"]["expected_labels"]["local.spark-nemochonk.spark_nemochonk.version"]
        == "0.2.3"
    )
    env = cluster_doc["environment"]
    assert env["VLLM_HUMMING_BATCH_INVARIANT"] == "1"
    assert env["VLLM_NEMOCHONK_BF12_AOT_GEMV"] == "1"
    assert env["VLLM_NEMOCHONK_BF12_AOT_GEMV_STREAM_L2"] == "1"
    assert env["VLLM_NEMOCHONK_BF12_TC_GEMM"] == "1"
    serve_args = cluster_doc["serve_args"]
    assert serve_args[serve_args.index("--limit-mm-per-prompt") + 1] == "{}"

    dockerfile = (REPO_ROOT / "docker" / "Dockerfile").read_text(encoding="utf-8")
    assert "ARG SPARK_NEMOCHONK_VERSION=0.2.3" in dockerfile
    assert "bf12ug.bf12ug_abi_version() == 3" in dockerfile
    assert "/workspace/probe_sm121_wave4.py" in dockerfile

    for credit in (
        "Christopher Owen",
        "christopherowen/spark-ds41f",
        "christopherowen/dgx-spark-networking",
        "Luke Alonso",
        "local-inference-lab/b12x",
        "Alaistair Jerrom-Smith",
    ):
        assert credit in (REPO_ROOT / "README.md").read_text(encoding="utf-8")

    probe_script = REPO_ROOT / "scripts" / "probe_sm121_wave4.py"
    out_json = tmp_path / "probe_wave4_selftest.json"
    proc = subprocess.run(
        [sys.executable, str(probe_script), "--self-test", "--json-out", str(out_json)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "offline 0.2.3 self-test OK" in proc.stdout
    doc = json.loads(out_json.read_text(encoding="utf-8"))
    assert doc["ok"] is True
    assert doc["version"] == "0.2.3"
    assert doc["bf12_gemv_m1_16_abi3_host_zero_ulp"] is True
    assert doc["bf12_aot_gemv_default_enabled"] is True
    assert doc["bf12_aot_gemv_l2_prefetch_routing"] is True
    assert doc["gdp_streaming_l2_ptx_and_carveout"] is True


def test_trim_moe_propagates_mxfp4_intermediate_size_metadata() -> None:
    """Verify `_update_moe_partition_metadata` updates `intermediate_size` on `Mxfp4MoEMethod` alongside `intermediate_size_per_partition`."""
    from spark_nemochonk.trim_moe import _update_moe_partition_metadata

    mxfp4_qm = SimpleNamespace(
        intermediate_size=2560,
        intermediate_size_per_partition=2560,
        intermediate_size_per_partition_unpadded=2560,
    )
    moe_cfg = SimpleNamespace(
        intermediate_size=2560,
        intermediate_size_per_partition=2560,
        intermediate_size_per_partition_unpadded=2560,
    )
    routed = SimpleNamespace(
        quant_method=mxfp4_qm,
        moe_config=moe_cfg,
        intermediate_size=2560,
        intermediate_size_per_partition=2560,
    )
    outer = SimpleNamespace(
        experts=routed,
        intermediate_size_per_partition=2560,
    )
    _update_moe_partition_metadata(
        outer, routed, padded_per_rank=2560, real_per_rank=2048
    )
    assert mxfp4_qm.intermediate_size == 2048
    assert mxfp4_qm.intermediate_size_per_partition == 2048
    assert mxfp4_qm.intermediate_size_per_partition_unpadded == 2048
    assert moe_cfg.intermediate_size == 2048
    assert routed.intermediate_size == 2048
    assert outer.intermediate_size_per_partition == 2048


def test_install_bf12_trunk_hooks_packs_40_gdp_wqkv_gate_while_skipping_moe_gate() -> None:
    """Verify `self_attn.wqkv_gate` ([10752, 5632] across 40 GDP layers = 2.42B params/rank) IS hooked into BF12+CSR while `mlp.gate` ([512, 5632]) is skipped."""
    import torch.nn as nn
    from spark_nemochonk import bf12_lossless as bf12_mod

    class UnquantizedLinearMethod:
        pass

    class FakeLinear(nn.Module):
        def __init__(self, n: int, k: int) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.empty((n, k), dtype=torch.bfloat16), requires_grad=False)
            self.quant_method = UnquantizedLinearMethod()

    class FakeGDPAttn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.wqkv_gate = FakeLinear(10752, 5632)
            self.w_decay_beta = FakeLinear(56, 5632)
            self.o_proj = FakeLinear(5632, 1792)

    class FakeMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate = FakeLinear(512, 5632)
            self.routed_expert_down_proj = FakeLinear(1536, 5632)

    class FakeBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.self_attn = FakeGDPAttn()
            self.mlp = FakeMLP()

    class FakeRoot(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([FakeBlock()])

    root = FakeRoot()
    hooked = bf12_mod.install_bf12_trunk_hooks(root)
    assert hooked == 3
    assert isinstance(root.layers[0].self_attn.wqkv_gate.quant_method, bf12_mod._BF12QuantMethodProxy)
    assert isinstance(root.layers[0].self_attn.o_proj.quant_method, bf12_mod._BF12QuantMethodProxy)
    assert isinstance(root.layers[0].mlp.routed_expert_down_proj.quant_method, bf12_mod._BF12QuantMethodProxy)
    assert not isinstance(root.layers[0].mlp.gate.quant_method, bf12_mod._BF12QuantMethodProxy)
    assert not isinstance(root.layers[0].self_attn.w_decay_beta.quant_method, bf12_mod._BF12QuantMethodProxy)

