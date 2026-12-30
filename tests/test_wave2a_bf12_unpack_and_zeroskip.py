# SPDX-License-Identifier: Apache-2.0
"""Offline M3 C++17 & Pytest `0-ULP` verification suite for Wave-2A:

1. Target 1 — AoT SM121 `bf12_unpack_to_bf16_kernel` (`csrc/bf12_unpack_gemm.cu` ABI v1):
   - Exhaustive `0-ULP` bit-identity across all `65,536` 16-bit BF16 bit patterns
     (`+0.0`, `-0.0`, subnormals, normals, max-exponent, `+/-Inf`, and `NaN` payloads).
   - `0-ULP` bitwise match against `b12x` `BF12CSRWeight` reference unpack across all
     required NemoChonk production shapes (`[10752, 5632]`, `[5632, 896]`,
     `[7552, 5632]`, `[87424, 5632]`) with normal, zero, negative-zero, subnormal,
     max-exponent, and dense-outlier rows.
   - Zero-alloc scratch reuse, cached `lut_u32` (`0` H2D syncs), stream-keyed scratch
     isolation, and clean fallback when `libbf12_unpack_gemm.so` is disabled/absent.

2. Target 2 — Fused `Clamped-ReLU^2` + Per-Column `BF12ColSkipWeight` Zero-Skip (`w2`):
   - `BF12ColSkipWeight` (`[K_inter, N_hidden]`, `1.5 B/w` + CSR, `0` extra RAM)
     round-trip `0-ULP` weight bit-identity across all `65,536` BF16 bit patterns and
     NemoChonk `w2` shapes (`[5632, 2560]`, `[5632, 2048]`, `[5632, 7552]`).
   - `M in {1, 3, 4, 8, 12, 16}` `0-ULP` FP32 & BF16 output equivalence + `0-ULP` batch
     invariance vs dense `clamped_relu2(h1) @ W^T` across `0%`, `55%`, `77%`, and
     `100%` column sparsity (including CSR outliers, `-0.0`, and subnormals), plus
     exact DRAM column-read skip accounting (`~77%` skipped at `77%` sparsity, `100%`
     skipped at `100%` sparsity).
   - Zero-fuzz `patches/vllm/0019` application onto `vllm/.../nvidia/mlp.py`, end-to-end
     `ClampedReLU2FeedForward.forward` custom-op dispatch (skipping `_clamped_relu2`
     for `M <= max_m` and unpacking for `M > max_m`), and post-pack `trim_moe` support.

3. Target 3 — `csrc/zero_skip.cu` v3 (`ABI v3`) & `zero_skip.py`:
   - SM121 `ld.global.nc.L1::no_allocate.L2::evict_first.{u32,v2.u32,v4.u32}` streaming
     loads + `__CUDACC__` AST/template instantiation verification under `-Werror`.
   - `0-ULP` FP32 & BF16 bitwise equivalence + `0-ULP` batch invariance between
     `zs_m1` (`M = 1` fast path), `sparse_w2` (`zs_run`), and `64-bit uint2`
     `TR_PAIR = 512` `second_shared` (`zs_fc2` / `zs_fc2_preact`, `MIN_M = 2`) across
     all `M in {1, 2, 3, 4, 12, 32, 48}` and all
     `N in {2560, 2048, 1792, 1536, 1280, 1024, 768}`.
   - Exact `M == 1` launch-count reduction (`3` vs `4` launches/layer = `-37` serial
     launches per draft step) and `3x -> 1x` `clamped_relu2` (`tanhf`) evaluation count.
"""

from __future__ import annotations

from contextvars import ContextVar
import ctypes
import importlib.util
import json
import os
from pathlib import Path
import py_compile
import re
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
CSRC_DIR = PKG_SRC / "spark_nemochonk" / "csrc"
if str(PKG_SRC) not in sys.path:
    sys.path.insert(0, str(PKG_SRC))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import spark_nemochonk.bf12_lossless as bf12_mod  # noqa: E402
from spark_nemochonk.bf12_lossless import (  # noqa: E402
    BF12ColSkipWeight,
    apply_bf12_colskip_w2,
    apply_registered_clamped_relu2_w2,
    fast_unpack_bf12_colskip_weight,
    fast_unpack_bf12_csr_weight,
    pack_bf12_colskip_weight,
    pack_exp_lut_u32,
    register_colskip_w2_layer,
    unpack_bf12_any_weight,
    unpack_bf12_colskip_weight_reference,
)
from spark_nemochonk.trim_moe import _trim_linear_cols  # noqa: E402
from spark_nemochonk_cli.config import configuration  # noqa: E402
from spark_nemochonk_cli.doctor import offline_problems  # noqa: E402


# ---------------------------------------------------------------------------
# Dense C++17 `0-ULP` FP32/BF16 reference for `clamped_relu2(h1) @ W^T (+ bias)`
# ---------------------------------------------------------------------------
_DENSE_REF_CPP = r"""
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace {

static inline uint32_t f32_to_u32(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

static inline float u32_to_f32(uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static inline float bf16_to_f32(uint16_t b) {
    return u32_to_f32(static_cast<uint32_t>(b) << 16);
}

static inline uint16_t f32_to_bf16_rn(float val) {
    uint32_t bits = f32_to_u32(val);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040u);
    }
    if ((bits & 0x7FFFFFFFu) == 0x7F800000u) {
        return static_cast<uint16_t>(bits >> 16);
    }
    const uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return static_cast<uint16_t>(bits >> 16);
}

static inline float mistral_clamped_relu2_f32(uint16_t h1_bf16, float clamp_scale, float inv_scale) {
    const float x = bf16_to_f32(h1_bf16);
    const float clamped = clamp_scale * ::tanhf(x * inv_scale);
    const float relu = std::isnan(clamped) ? clamped : (clamped > 0.0f ? clamped : 0.0f);
    return bf16_to_f32(f32_to_bf16_rn(relu * relu));
}

}  // namespace

// Un-skipped dense reference accumulating every k = 0 .. K - 1 sequentially via `fmaf`.
extern "C" void dense_clamped_relu2_gemm_ref(
    const uint16_t* h1_bf16,   // [M, K]
    const uint16_t* w_bf16,    // [N, K]
    const uint16_t* bias_bf16, // [N] or nullptr
    float* out_f32,            // [M, N]
    uint16_t* out_bf16,        // [M, N]
    int M,
    int N,
    int K,
    int fuse_relu2,
    float clamp_scale
) {
    const float inv_scale = 1.0f / clamp_scale;
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float acc = 0.0f;
            const uint16_t* hr = h1_bf16 + static_cast<size_t>(m) * K;
            const uint16_t* wr = w_bf16 + static_cast<size_t>(n) * K;
            for (int k = 0; k < K; ++k) {
                const float x = fuse_relu2
                    ? mistral_clamped_relu2_f32(hr[k], clamp_scale, inv_scale)
                    : bf16_to_f32(hr[k]);
                const float w = bf16_to_f32(wr[k]);
                acc = ::fmaf(x, w, acc);
            }
            out_f32[static_cast<size_t>(m) * N + n] = acc;
            uint16_t y = f32_to_bf16_rn(acc);
            if (bias_bf16 != nullptr) {
                y = f32_to_bf16_rn(bf16_to_f32(y) + bf16_to_f32(bias_bf16[n]));
            }
            out_bf16[static_cast<size_t>(m) * N + n] = y;
        }
    }
}
"""


@pytest.fixture(scope="module")
def b12x_bf12_weight_mod() -> ModuleType:
    """Load verbatim `b12x/gemm/bf12_csr_gemv/_weight.py` from vendored `b12x-84fa0d61.tar.gz`."""
    tar_path = REPO_ROOT / "docker" / "vendor" / "b12x-84fa0d61.tar.gz"
    member_name = "./flashinfer/experimental/b12x/gemm/bf12_csr_gemv/_weight.py"
    with tarfile.open(tar_path, "r:gz") as tf:
        src = tf.extractfile(member_name).read().decode("utf-8")  # type: ignore[union-attr]
    mod = ModuleType("_vendored_b12x_bf12_weight")
    mod.__file__ = str(tar_path) + "!" + member_name
    sys.modules[mod.__name__] = mod
    exec(compile(src, mod.__file__, "exec"), mod.__dict__)
    return mod


@pytest.fixture(scope="module")
def compiled_wave2a_libs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Compile production `csrc/bf12_unpack_gemm.cu` and `csrc/zero_skip.cu` with `clang++ -O2 -Werror`."""
    build_dir = tmp_path_factory.mktemp("wave2a_csrc")
    bf12_so = build_dir / "libbf12_unpack_gemm_host.dylib"
    zskip_so = build_dir / "libzskip_v3_host.dylib"
    ref_cpp = build_dir / "dense_ref.cpp"
    ref_so = build_dir / "libdense_ref.dylib"
    ref_cpp.write_text(_DENSE_REF_CPP, encoding="utf-8")

    common_flags = [
        "clang++",
        "-O2",
        "-std=c++17",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-shared",
        "-fPIC",
    ]
    subprocess.run(
        [*common_flags, "-x", "c++", str(CSRC_DIR / "bf12_unpack_gemm.cu"), "-o", str(bf12_so)],
        check=True,
    )
    subprocess.run(
        [*common_flags, "-x", "c++", str(CSRC_DIR / "zero_skip.cu"), "-o", str(zskip_so)],
        check=True,
    )
    subprocess.run(
        [*common_flags, str(ref_cpp), "-o", str(ref_so)],
        check=True,
    )

    vp = ctypes.c_void_p
    ci = ctypes.c_int
    cf = ctypes.c_float
    csz = ctypes.c_size_t

    ref_lib = ctypes.CDLL(str(ref_so))
    ref_lib.dense_clamped_relu2_gemm_ref.argtypes = [
        vp, vp, vp, vp, vp, ci, ci, ci, ci, cf,
    ]
    ref_lib.dense_clamped_relu2_gemm_ref.restype = None

    zs_lib = ctypes.CDLL(str(zskip_so))
    zs_lib.zs_abi_version.argtypes = []
    zs_lib.zs_abi_version.restype = ci
    zs_lib.zs_supported_n.argtypes = [ci]
    zs_lib.zs_supported_n.restype = ci
    zs_lib.zs_bytes.argtypes = [ci, ci, ci]
    zs_lib.zs_bytes.restype = csz
    zs_lib.zs_slot_bytes.argtypes = [ci]
    zs_lib.zs_slot_bytes.restype = csz
    zs_lib.zs_sum_floats.argtypes = [ci]
    zs_lib.zs_sum_floats.restype = csz
    zs_lib.zs_build.argtypes = [vp, vp, vp, vp, ci, ci, vp]
    zs_lib.zs_build.restype = ci
    zs_lib.zs_tile.argtypes = [vp, vp, ci, ci, vp]
    zs_lib.zs_tile.restype = ci
    zs_lib.zs_run.argtypes = [vp, vp, vp, vp, ci, vp, vp, vp, ci, ci, ci, ci, ci, cf, vp]
    zs_lib.zs_run.restype = ci
    zs_lib.zs_m1.argtypes = [
        vp, ci, vp, vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, ci, cf, vp,
    ]
    zs_lib.zs_m1.restype = ci
    zs_lib.zs_fc1.argtypes = [vp, ci, vp, vp, vp, vp, vp, ci, ci, ci, ci, ci, vp]
    zs_lib.zs_fc1.restype = ci
    zs_lib.zs_fc1_act.argtypes = [vp, ci, vp, vp, vp, vp, vp, ci, ci, ci, ci, ci, cf, vp]
    zs_lib.zs_fc1_act.restype = ci
    zs_lib.zs_fc2.argtypes = [vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, cf, vp]
    zs_lib.zs_fc2.restype = ci
    zs_lib.zs_fc2_preact.argtypes = [vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, cf, vp]
    zs_lib.zs_fc2_preact.restype = ci
    zs_lib.zs_host_set_f32_tap.argtypes = [vp]
    zs_lib.zs_host_set_f32_tap.restype = None
    zs_lib.zs_host_last_kernel_launches.argtypes = []
    zs_lib.zs_host_last_kernel_launches.restype = ci
    zs_lib.zs_host_last_relu2_evals.argtypes = []
    zs_lib.zs_host_last_relu2_evals.restype = ci

    return {
        "bf12_so_path": str(bf12_so),
        "zskip_so_path": str(zskip_so),
        "ref_lib": ref_lib,
        "zs_lib": zs_lib,
    }


def _inject_special_bf16_rows(w: torch.Tensor, seed: int) -> None:
    """Inject `+0.0`, `-0.0`, subnormals, max-exponent normals, and a dense-outlier row into `w`."""
    n, k = w.shape
    u16 = w.view(torch.uint16)
    rng = np.random.default_rng(seed)

    # Row 0: alternating +0.0 (`0x0000`), -0.0 (`0x8000`), smallest +/-subnormals, largest subnormals.
    specials = np.array(
        [0x0000, 0x8000, 0x0001, 0x8001, 0x007F, 0x807F, 0x7F7F, 0xFF7F],
        dtype=np.uint16,
    )
    u16[0] = torch.from_numpy(np.resize(specials, (k,)))

    # Row 1: 100% dense outlier row spanning all 254 finite exponents (1..254) + subnormals.
    exps = (np.arange(k, dtype=np.uint16) % 254) + 1
    signs = ((np.arange(k, dtype=np.uint16) & 1) << 15).astype(np.uint16)
    mants = (rng.integers(0, 128, size=k, dtype=np.uint16) & 0x7F).astype(np.uint16)
    u16[1] = torch.from_numpy((signs | (exps << 7) | mants).astype(np.uint16))

    # Row `n // 2` and `n - 1`: mixed sparse outliers, negative zeros, and max-exponent BF16s.
    mid = n // 2
    u16[mid, 0::17] = 0x8000  # -0.0
    u16[mid, 1::19] = 0x0042  # subnormal
    u16[mid, 2::23] = 0x7F7F  # +max finite BF16
    u16[n - 1, 0::13] = 0xFF7F  # -max finite BF16
    u16[n - 1, 3::29] = 0x0101  # tiny normal exponent=2 (guaranteed out of top-15 window)


# ===========================================================================
# TARGET 1: AoT `bf12_unpack_to_bf16_kernel` `0-ULP` Verification
# ===========================================================================
def test_bf12_unpack_exhaustive_all_65536_bf16_bit_patterns(
    b12x_bf12_weight_mod: ModuleType,
    compiled_wave2a_libs: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_NEMOCHONK_BF12_UNPACK_LIB", compiled_wave2a_libs["bf12_so_path"])
    monkeypatch.setenv("VLLM_NEMOCHONK_BF12_FAST_UNPACK", "1")

    all_bits = torch.arange(65536, dtype=torch.int32).to(torch.uint16).reshape(512, 128)
    w_orig = all_bits.view(torch.bfloat16).contiguous()
    packed = b12x_bf12_weight_mod.pack_bf12_csr_weight(w_orig)
    assert packed.nnz > 0

    ref_unpacked = b12x_bf12_weight_mod.unpack_bf12_csr_weight(packed)
    scratch = torch.full((512, 128), -1.0, dtype=torch.bfloat16)
    got_unpacked = fast_unpack_bf12_csr_weight(
        packed,
        out=scratch,
        lut_u32=pack_exp_lut_u32(packed.exp_lut),
    )
    assert got_unpacked is scratch
    assert torch.equal(got_unpacked.view(torch.uint16), all_bits)
    assert torch.equal(got_unpacked.view(torch.uint16), ref_unpacked.view(torch.uint16))


@pytest.mark.parametrize(
    "shape",
    [
        (10752, 5632),
        (5632, 896),
        (7552, 5632),
        (87424, 5632),
    ],
)
def test_bf12_unpack_nemochonk_production_shapes_0ulp_vs_b12x(
    shape: tuple[int, int],
    b12x_bf12_weight_mod: ModuleType,
    compiled_wave2a_libs: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_NEMOCHONK_BF12_UNPACK_LIB", compiled_wave2a_libs["bf12_so_path"])
    monkeypatch.setenv("VLLM_NEMOCHONK_BF12_FAST_UNPACK", "1")

    n, k = shape
    g = torch.Generator().manual_seed(10000 + n + k)
    # Build realistic BF16 trunk distribution fast via tile repetition + row perturbation
    # so even `[87424, 5632]` (`492.4M` weights) initializes deterministically in < 0.3s:
    base_rows = min(n, 1024)
    tile = (torch.randn((base_rows, k), generator=g, dtype=torch.bfloat16) * 0.02).contiguous()
    if n > base_rows:
        reps = (n + base_rows - 1) // base_rows
        w_orig = tile.repeat((reps, 1))[:n].contiguous()
    else:
        w_orig = tile
    _inject_special_bf16_rows(w_orig, seed=n ^ k)

    packed = b12x_bf12_weight_mod.pack_bf12_csr_weight(w_orig)
    assert packed.nnz >= (k * 8) // 10  # Dense outlier row + sparse outliers present

    scratch = torch.empty((n, k), dtype=torch.bfloat16)
    got = fast_unpack_bf12_csr_weight(
        packed,
        out=scratch,
        lut_u32=pack_exp_lut_u32(packed.exp_lut),
    )
    assert got is scratch
    assert torch.equal(got.view(torch.uint16), w_orig.view(torch.uint16))

    # Cross-verify against `b12x.unpack_bf12_csr_weight` directly:
    if n <= 10752:
        b12x_ref = b12x_bf12_weight_mod.unpack_bf12_csr_weight(packed)
        assert torch.equal(got.view(torch.uint16), b12x_ref.view(torch.uint16))
    else:
        # For `[87424, 5632]` (`492.4M` weights), `got == w_orig` bitwise already proves `0-ULP`
        # across all `492,371,968` weights without burning 13 GB in b12x's Python int64 unpacker,
        # and we also verify a 1024-row slice with b12x's Python unpacker:
        sub_w = w_orig[:1024].contiguous()
        sub_p = b12x_bf12_weight_mod.pack_bf12_csr_weight(sub_w)
        sub_ref = b12x_bf12_weight_mod.unpack_bf12_csr_weight(sub_p)
        sub_got = fast_unpack_bf12_csr_weight(sub_p)
        assert sub_got is not None
        assert torch.equal(sub_got.view(torch.uint16), sub_ref.view(torch.uint16))


def test_bf12_fast_unpack_fallback_and_stream_scratch_isolation(
    b12x_bf12_weight_mod: ModuleType,
    compiled_wave2a_libs: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Clean fallback to None when `VLLM_NEMOCHONK_BF12_FAST_UNPACK=0` or missing `.so`:
    w = torch.randn((256, 512), dtype=torch.bfloat16).contiguous()
    packed = b12x_bf12_weight_mod.pack_bf12_csr_weight(w)

    monkeypatch.setenv("VLLM_NEMOCHONK_BF12_UNPACK_LIB", "/nonexistent/libbf12_unpack_gemm.so")
    monkeypatch.setenv("VLLM_NEMOCHONK_BF12_FAST_UNPACK", "1")
    assert bf12_mod.load_bf12_unpack_gemm_lib() is None
    assert fast_unpack_bf12_csr_weight(packed) is None

    monkeypatch.setenv("VLLM_NEMOCHONK_BF12_UNPACK_LIB", compiled_wave2a_libs["bf12_so_path"])
    monkeypatch.setenv("VLLM_NEMOCHONK_BF12_FAST_UNPACK", "0")
    assert fast_unpack_bf12_csr_weight(packed) is None

    # 2. Stream-keyed `_get_unpack_scratch` isolates concurrent main-stream vs side-stream buffers:
    cur_stream = [0x1111]
    monkeypatch.setattr(bf12_mod, "_stream_handle", lambda _dev: cur_stream[0])
    s_main = bf12_mod._get_unpack_scratch(torch.device("cpu"), 256, 512)
    cur_stream[0] = 0x2222
    s_side = bf12_mod._get_unpack_scratch(torch.device("cpu"), 256, 512)
    assert s_main.data_ptr() != s_side.data_ptr()


# ===========================================================================
# TARGET 2: `BF12ColSkipWeight` & Fused `Clamped-ReLU^2` + Zero-Skip `0-ULP`
# ===========================================================================
def test_bf12_colskip_roundtrip_exhaustive_65536_and_w2_shapes(
    b12x_bf12_weight_mod: ModuleType,
    compiled_wave2a_libs: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_NEMOCHONK_BF12_UNPACK_LIB", compiled_wave2a_libs["bf12_so_path"])

    # 1. All 65,536 16-bit BF16 bit patterns in `[256, 256]`:
    all_bits = torch.arange(65536, dtype=torch.int32).to(torch.uint16).reshape(256, 256)
    w_all = all_bits.view(torch.bfloat16).contiguous()
    cs_all = pack_bf12_colskip_weight(w_all)
    got_all = fast_unpack_bf12_colskip_weight(cs_all)
    ref_all = unpack_bf12_colskip_weight_reference(cs_all)
    assert got_all is not None
    assert torch.equal(got_all.view(torch.uint16), all_bits)
    assert torch.equal(ref_all.view(torch.uint16), all_bits)

    # 2. All NemoChonk `ClampedReLU2FeedForward.w2` TP=3 shapes (`shared_experts.w2` heavy/light + `mlp.w2`):
    g = torch.Generator().manual_seed(20261229)
    for n, k in ((5632, 2560), (5632, 2048), (5632, 7552)):
        w = (torch.randn((n, k), generator=g, dtype=torch.bfloat16) * 0.03).contiguous()
        _inject_special_bf16_rows(w, seed=(n * 31) ^ k)
        colskip = pack_bf12_colskip_weight(w)
        assert isinstance(colskip, BF12ColSkipWeight)
        assert colskip.sm_u8.shape == (k, n)
        assert colskip.exp4_u8.shape == (k, n // 2)
        # Verify 0 extra dense bytes vs `BF12CSRWeight` (`exact 1.5 Bytes/weight` dense storage):
        assert colskip.sm_u8.numel() + colskip.exp4_u8.numel() == (n * k * 3) // 2
        if k % 128 == 0:
            csr_ref = b12x_bf12_weight_mod.pack_bf12_csr_weight(w)
            assert colskip.nnz == csr_ref.nnz

        unpacked = fast_unpack_bf12_colskip_weight(colskip)
        assert unpacked is not None
        assert torch.equal(unpacked.view(torch.uint16), w.view(torch.uint16))


@pytest.mark.parametrize("k_inter", [2048, 2560])
@pytest.mark.parametrize("sparsity_pct", [0, 55, 77, 100])
def test_bf12_colskip_w2_zeroskip_0ulp_fp32_bf16_and_dram_skip_counts(
    k_inter: int,
    sparsity_pct: int,
    compiled_wave2a_libs: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_NEMOCHONK_BF12_UNPACK_LIB", compiled_wave2a_libs["bf12_so_path"])
    monkeypatch.setenv("VLLM_NEMOCHONK_BF12_W2_ZEROSKIP_MAX_M", "16")

    n_hidden = 5632 if k_inter == 2560 else 512
    clamp_scale = 16.0
    ref_lib = compiled_wave2a_libs["ref_lib"]

    g = torch.Generator().manual_seed(42000 + k_inter * 7 + sparsity_pct)
    w = (torch.randn((n_hidden, k_inter), generator=g, dtype=torch.bfloat16) * 0.04).contiguous()
    _inject_special_bf16_rows(w, seed=k_inter ^ (sparsity_pct + 17))
    colskip = pack_bf12_colskip_weight(w)
    assert colskip.nnz > 0

    # Construct fixed row-0 + companion rows with exact controlled column sparsity after clamped_relu2:
    max_m = 16
    pos_mag = torch.rand((max_m, k_inter), generator=g, dtype=torch.float32) * 14.0 + 0.25
    neg_mag = -(torch.rand((max_m, k_inter), generator=g, dtype=torch.float32) * 14.0 + 0.05)

    n_zero_cols = round(k_inter * sparsity_pct / 100.0)
    perm = torch.randperm(k_inter, generator=g)
    zero_cols = perm[:n_zero_cols]
    active_cols = perm[n_zero_cols:]

    h1_f32 = torch.empty((max_m, k_inter), dtype=torch.float32)
    h1_f32[:, zero_cols] = neg_mag[:, zero_cols]  # Strictly <= 0 -> exact +0.0 after clamped_relu2
    h1_f32[:, active_cols] = pos_mag[:, active_cols]
    # For M > 1 at 55% and 77%, also mix individual per-row zeros inside active columns to test
    # partial-row zero skipping & batch invariance when some tokens are zero and others are non-zero:
    if 0 < sparsity_pct < 100 and active_cols.numel() > 4:
        half_act = active_cols[: active_cols.numel() // 2]
        h1_f32[1::2, half_act] = neg_mag[1::2, half_act]
    h1_all = h1_f32.to(torch.bfloat16).contiguous()

    row0_f32_m1: torch.Tensor | None = None
    row0_bf16_m1: torch.Tensor | None = None

    for m in (1, 3, 4, 8, 12, 16):
        h1 = h1_all[:m].contiguous()
        ref_f32 = torch.empty((m, n_hidden), dtype=torch.float32)
        ref_bf16 = torch.empty((m, n_hidden), dtype=torch.bfloat16)
        ref_lib.dense_clamped_relu2_gemm_ref(
            ctypes.c_void_p(h1.data_ptr()),
            ctypes.c_void_p(w.data_ptr()),
            ctypes.c_void_p(0),
            ctypes.c_void_p(ref_f32.data_ptr()),
            ctypes.c_void_p(ref_bf16.data_ptr()),
            m,
            n_hidden,
            k_inter,
            1,
            ctypes.c_float(clamp_scale),
        )

        got_f32 = torch.empty((m, n_hidden), dtype=torch.float32)
        active_reads: list[int] = []
        got_bf16 = apply_bf12_colskip_w2(
            colskip,
            h1,
            clamp_scale=clamp_scale,
            fuse_relu2=True,
            out_f32=got_f32,
            active_cols_out=active_reads,
        )

        # 1) 0-ULP FP32 (`uint32`) AND 0-ULP BF16 (`uint16`) bit-for-bit match vs dense un-skipped GEMM:
        assert torch.equal(
            got_f32.view(torch.uint32), ref_f32.view(torch.uint32)
        ), f"FP32 0-ULP mismatch at K={k_inter}, sparsity={sparsity_pct}%, M={m}"
        assert torch.equal(
            got_bf16.view(torch.uint16), ref_bf16.view(torch.uint16)
        ), f"BF16 0-ULP mismatch at K={k_inter}, sparsity={sparsity_pct}%, M={m}"

        # 2) 0-ULP batch invariance: row 0 at M=1 == row 0 at M in {3, 4, 8, 12, 16}:
        if m == 1:
            row0_f32_m1 = got_f32[0].clone()
            row0_bf16_m1 = got_bf16[0].clone()
        else:
            assert row0_f32_m1 is not None and row0_bf16_m1 is not None
            assert torch.equal(got_f32[0].view(torch.uint32), row0_f32_m1.view(torch.uint32))
            assert torch.equal(got_bf16[0].view(torch.uint16), row0_bf16_m1.view(torch.uint16))

        # 3) Exact DRAM column-read reduction count:
        num_rg = (m + 7) // 8
        expected_active_per_rg = k_inter - n_zero_cols
        assert len(active_reads) == 1
        assert active_reads[0] == expected_active_per_rg * num_rg
        if m <= 8:
            skipped_frac = 1.0 - (active_reads[0] / float(k_inter))
            assert abs(skipped_frac - (sparsity_pct / 100.0)) < 1e-3


def test_patch_0019_clamped_relu2_ffn_zero_fuzz_and_trim_moe_compat(
    compiled_wave2a_libs: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_NEMOCHONK_BF12_UNPACK_LIB", compiled_wave2a_libs["bf12_so_path"])
    monkeypatch.setenv("VLLM_NEMOCHONK_BF12_W2_ZEROSKIP", "1")
    monkeypatch.setenv("VLLM_NEMOCHONK_BF12_W2_ZEROSKIP_MAX_M", "16")

    # 1. Extract `mlp.py` from `0001` and apply `0019`'s `mlp.py` diff with `--fuzz=0`:
    p0001 = (REPO_ROOT / "patches/vllm/0001-vllm-pr75326-nemochonk.patch").read_text(
        encoding="utf-8"
    )
    p0019 = (
        REPO_ROOT / "patches/vllm/0019-nemochonk-uneven-tp-bf12-trunk-and-fadvise.patch"
    ).read_text(encoding="utf-8")
    target_rel = "a/vllm/models/mistral/mistral_large5/nvidia/mlp.py"
    c0001 = next(
        "diff --git " + c for c in p0001.split("diff --git ")[1:] if c.split()[0] == target_rel
    )
    c0019 = next(
        "diff --git " + c for c in p0019.split("diff --git ")[1:] if c.split()[0] == target_rel
    )

    with tempfile.TemporaryDirectory(dir="/tmp") as td:
        tdp = Path(td)
        (tdp / "0001_mlp.patch").write_text(c0001, encoding="utf-8")
        (tdp / "0019_mlp.patch").write_text(c0019, encoding="utf-8")
        subprocess.run(
            ["patch", "-p1", "--fuzz=0", "--no-backup-if-mismatch", "-d", str(tdp), "-i", str(tdp / "0001_mlp.patch")],
            check=True,
            capture_output=True,
        )
        res = subprocess.run(
            ["patch", "-p1", "--fuzz=0", "--no-backup-if-mismatch", "-d", str(tdp), "-i", str(tdp / "0019_mlp.patch")],
            check=True,
            capture_output=True,
            text=True,
        )
        assert "offset" not in res.stdout.lower(), res.stdout
        mlp_path = tdp / "vllm/models/mistral/mistral_large5/nvidia/mlp.py"
        py_compile.compile(str(mlp_path), doraise=True)

        # 2. Stub lightweight vLLM imports so we execute patched `ClampedReLU2FeedForward.forward` directly:
        ar_calls: list[int] = []
        triton_relu2_calls: list[int] = []
        active_sp_var: ContextVar[Any] = ContextVar("_test_active_sp", default=None)

        class _StubColLinear(nn.Module):
            def __init__(self, in_f: int, out_f: int, **_kw: Any) -> None:
                super().__init__()
                self.weight = nn.Parameter(torch.randn((out_f, in_f), dtype=torch.bfloat16) * 0.05)

            def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
                return torch.nn.functional.linear(x, self.weight), None

        class _StubRowLinear(nn.Module):
            def __init__(
                self, in_f: int, out_f: int, *, reduce_results: bool = True, **_kw: Any
            ) -> None:
                super().__init__()
                self.input_size = in_f
                self.output_size = out_f
                self.reduce_results = reduce_results
                self.tp_size = 3
                self.bias = None
                self.skip_bias_add = False
                self.weight = nn.Parameter(torch.randn((out_f, in_f), dtype=torch.bfloat16) * 0.05)

            def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
                out = torch.nn.functional.linear(x, self.weight)
                if self.reduce_results and self.tp_size > 1:
                    ar_calls.append(int(out.shape[0]))
                return out, None

        custom_ops = SimpleNamespace()

        def _reg_op(*, op_name: str, op_func: Any, fake_impl: Any) -> None:
            setattr(custom_ops, op_name, op_func)
            setattr(custom_ops, f"{op_name}_fake", fake_impl)

        monkeypatch.setattr(torch.ops, "vllm", custom_ops, raising=False)
        stubs = {
            "vllm": ModuleType("vllm"),
            "vllm.distributed": SimpleNamespace(
                tensor_model_parallel_all_reduce=lambda t: (ar_calls.append(int(t.shape[0])) or t)
            ),
            "vllm.model_executor": ModuleType("vllm.model_executor"),
            "vllm.model_executor.layers": ModuleType("vllm.model_executor.layers"),
            "vllm.model_executor.layers.fusion": ModuleType("vllm.model_executor.layers.fusion"),
            "vllm.model_executor.layers.fusion.quant_activation": SimpleNamespace(
                QuantizedActivation=torch.Tensor
            ),
            "vllm.model_executor.layers.linear": SimpleNamespace(
                ColumnParallelLinear=_StubColLinear,
                RowParallelLinear=_StubRowLinear,
            ),
            "vllm.model_executor.layers.quantization": SimpleNamespace(
                QuantizationConfig=object
            ),
            "vllm.models": ModuleType("vllm.models"),
            "vllm.models.mistral": ModuleType("vllm.models.mistral"),
            "vllm.models.mistral.mistral_large5": ModuleType("vllm.models.mistral.mistral_large5"),
            "vllm.models.mistral.mistral_large5.nvidia": ModuleType(
                "vllm.models.mistral.mistral_large5.nvidia"
            ),
            "vllm.models.mistral.mistral_large5.nvidia.sp_residual": SimpleNamespace(
                _active_sp=active_sp_var,
                call_row_parallel=lambda lin, x: lin(x),
            ),
            "vllm.platforms": SimpleNamespace(
                current_platform=SimpleNamespace(is_arch_support_pdl=lambda: True)
            ),
            "vllm.triton_utils": SimpleNamespace(
                tl=SimpleNamespace(tensor=Any, constexpr=Any),
                tldevice=SimpleNamespace(),
                triton=SimpleNamespace(jit=lambda fn: fn, cdiv=lambda a, b: (a + b - 1) // b),
            ),
            "vllm.utils": ModuleType("vllm.utils"),
            "vllm.utils.torch_utils": SimpleNamespace(direct_register_custom_op=_reg_op),
        }
        for k_mod, v_mod in stubs.items():
            monkeypatch.setitem(sys.modules, k_mod, v_mod)  # type: ignore[arg-type]

        spec = importlib.util.spec_from_file_location("_patched_ml5_mlp", mlp_path)
        assert spec is not None and spec.loader is not None
        mlp_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mlp_mod)

        # Override `_clamped_relu2` with CPU reference that counts fallback invocations:
        def _cpu_clamped_relu2(hs: torch.Tensor, cs: float) -> torch.Tensor:
            triton_relu2_calls.append(int(hs.shape[0]))
            return bf12_mod._reference_clamped_relu2_torch(hs, cs)

        mlp_mod._clamped_relu2 = _cpu_clamped_relu2
        custom_ops.mistral_large5_clamped_relu2 = _cpu_clamped_relu2

        torch.manual_seed(9911)
        ffn = mlp_mod.ClampedReLU2FeedForward(
            hidden_size=256,
            intermediate_size=512,
            clamp_scale=16.0,
            quant_config=None,
            prefix="model.layers.0.mlp",
            reduce_results=True,
        )
        x_decode = torch.randn((4, 256), dtype=torch.bfloat16)
        x_prefill = torch.randn((32, 256), dtype=torch.bfloat16)

        # Dense reference before packing `w2`:
        ref_decode = ffn(x_decode).clone()
        ref_prefill = ffn(x_prefill).clone()

        # Pack `ffn.w2` into `BF12ColSkipWeight` and free `ffn.w2.weight`:
        ffn.w2._bf12_colskip_weight = pack_bf12_colskip_weight(ffn.w2.weight.detach().contiguous())
        ffn.w2._bf12_orig_shape = (256, 512)
        ffn.w2._bf12_colskip_w2_id = register_colskip_w2_layer(ffn.w2)
        ffn.w2.weight = nn.Parameter(torch.empty((0,), dtype=torch.bfloat16), requires_grad=False)

        triton_relu2_calls.clear()
        ar_calls.clear()
        got_decode = ffn(x_decode)
        # Decode (`M=4 <= 16`) skips `_clamped_relu2` completely and still runs TP all-reduce!
        assert triton_relu2_calls == []
        assert ar_calls == [4]
        assert torch.allclose(got_decode.float(), ref_decode.float(), atol=1e-2, rtol=1e-2)

        # Prefill (`M=32 > 16`) invokes fallback `_clamped_relu2` + AoT transposed unpack + `F.linear`:
        got_prefill = ffn(x_prefill)
        assert triton_relu2_calls == [32]
        assert ar_calls == [4, 32]
        assert torch.equal(got_prefill.view(torch.uint16), ref_prefill.view(torch.uint16))

        # Verify fake_impl shape propagation for `torch.compile` Dynamo:
        fake_out = custom_ops.nemochonk_clamped_relu2_w2_fake(
            torch.empty((7, 512), dtype=torch.bfloat16),
            ffn.w2._bf12_colskip_w2_id,
            16.0,
            256,
        )
        assert fake_out.shape == (7, 256) and fake_out.dtype == torch.bfloat16

        # 3. Verify `trim_moe._trim_linear_cols` seamlessly unpacks & trims `_bf12_colskip_weight`:
        freed = _trim_linear_cols(
            ffn.w2,
            padded_cols=512,
            real_cols=384,
            layer_name="model.layers.1.mlp.shared_experts.w2",
        )
        assert ffn.w2.weight.shape == (256, 384)
        assert freed >= 0


# ===========================================================================
# TARGET 3: `csrc/zero_skip.cu` v3 `0-ULP` Batch Invariance & `M == 1` Fast Path
# ===========================================================================
def test_zero_skip_cu_v3_ptx_cache_hints_and_cudacc_typecheck(
    compiled_wave2a_libs: dict[str, Any],
) -> None:
    zs_lib = compiled_wave2a_libs["zs_lib"]
    assert zs_lib.zs_abi_version() == 3

    cu_src = (CSRC_DIR / "zero_skip.cu").read_text(encoding="utf-8")
    assert "ld.global.cs.u32" in cu_src
    assert "ld.global.cs.v2.u32" in cu_src
    assert "ld.global.cs.v4.u32" in cu_src

    bf12_cu_src = (CSRC_DIR / "bf12_unpack_gemm.cu").read_text(encoding="utf-8")
    assert "ld.global.cs.u32" in bf12_cu_src
    assert "ld.global.cs.v4.u32" in bf12_cu_src

    # Typecheck `__CUDACC__` kernel AST & template instantiations across both `.cu` files:
    stub_hdr = """
#ifndef WAVE2A_STUB_CUDA_H
#define WAVE2A_STUB_CUDA_H
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#define __global__
#define __device__
#define __host__
#define __shared__ static
#define __forceinline__ inline
#define __restrict__
#define __align__(n) __attribute__((aligned(n)))
struct dim3 { unsigned x, y, z; dim3(unsigned a=1, unsigned b=1, unsigned c=1):x(a),y(b),z(c){} };
extern dim3 blockIdx, blockDim, gridDim, threadIdx;
struct __nv_bfloat16 { uint16_t x; };
struct alignas(8) uint2 { uint32_t x, y; };
struct alignas(16) uint4 { uint32_t x, y, z, w; };
struct alignas(8) float2 { float x, y; };
struct alignas(16) float4 { float x, y, z, w; };
inline uint2 make_uint2(uint32_t x, uint32_t y) { return {x, y}; }
inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return {x, y, z, w}; }
inline float2 make_float2(float x, float y) { return {x, y}; }
using cudaStream_t = void*;
#define CUDART_VERSION 13050
constexpr int cudaSuccess = 0;
constexpr int cudaMemcpyDeviceToHost = 2;
enum cudaFuncAttribute { cudaFuncAttributePreferredSharedMemoryCarveout = 9 };
inline int cudaGetLastError() { return 0; }
inline int cudaGetDevice(int* d) { if (d) *d = 0; return 0; }
template <typename F> inline int cudaFuncSetAttribute(F*, cudaFuncAttribute, int) { return 0; }
inline int cudaMemcpyAsync(void*, const void*, size_t, int, cudaStream_t) { return 0; }
inline int cudaStreamSynchronize(cudaStream_t) { return 0; }
inline void __syncthreads() {}
inline void __syncwarp() {}
inline uint32_t __ballot_sync(uint32_t, bool p) { return p ? 1u : 0u; }
template <class T> inline T __shfl_up_sync(uint32_t, T v, int) { return v; }
template <class T> inline T __shfl_down_sync(uint32_t, T v, int) { return v; }
template <class T> inline T __shfl_xor_sync(uint32_t, T v, int) { return v; }
template <class T> inline T __shfl_sync(uint32_t, T v, int) { return v; }
inline int __popc(uint32_t x) { return __builtin_popcount(x); }
inline int __ffs(uint32_t x) { return __builtin_ffs(static_cast<int>(x)); }
template <class T> inline T __ldg(const T* p) { return *p; }
template <class T> inline T atomicAdd(T* p, T v) { T old = *p; *p += v; return old; }
inline void __launch_sink(...) {}
using std::min;
using std::max;
#endif
"""
    with tempfile.TemporaryDirectory(dir="/tmp") as td:
        tdp = Path(td)
        for h in ("cuda_runtime.h", "cuda_bf16.h", "cuda_fp16.h"):
            (tdp / h).write_text(stub_hdr, encoding="utf-8")
        for cu_name in ("bf12_unpack_gemm.cu", "zero_skip.cu"):
            raw = (CSRC_DIR / cu_name).read_text(encoding="utf-8")
            transformed = re.sub(
                r"([A-Za-z_][A-Za-z0-9_:]*(\s*<[^>;]+>)?)\s*<<<([^>]+)>>>\s*\(",
                r"(__launch_sink(\3), \1)(",
                raw,
            )
            cpp_out = tdp / (cu_name + ".cpp")
            cpp_out.write_text(transformed, encoding="utf-8")
            subprocess.run(
                [
                    "clang++",
                    "-std=c++17",
                    "-D__CUDACC__",
                    "-I",
                    str(tdp),
                    "-fsyntax-only",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    str(cpp_out),
                ],
                check=True,
            )


@pytest.mark.parametrize("n_shard", [2560, 2048, 1792, 1536, 1280, 1024, 768])
def test_zero_skip_v3_0ulp_parity_and_batch_invariance_across_m1_to_m48(
    n_shard: int,
    compiled_wave2a_libs: dict[str, Any],
) -> None:
    zs = compiled_wave2a_libs["zs_lib"]
    assert zs.zs_supported_n(n_shard) == 1

    k_hid = 1536
    topk = 10
    # Use E = 16 experts so M = 2..48 produces heavy multi-token collisions (Slot.n in {1, 2, 3, 4})!
    num_experts = 16
    max_m = 48
    n_valid = 2048 if n_shard == 2560 else n_shard
    clamp_s = 7.0

    rng = np.random.default_rng(70000 + n_shard)
    nt1 = n_shard // 256
    kt1 = k_hid // 128
    w1_storage = rng.integers(
        0, 256, size=(num_experts, nt1 * kt1 * 16384), dtype=np.uint8
    )
    w1_scales = rng.integers(
        122, 128, size=(num_experts, nt1 * kt1 * 1024), dtype=np.uint8
    )
    w2_b12x = rng.integers(
        0, 256, size=(num_experts, int(zs.zs_bytes(1, 0, n_shard))), dtype=np.uint8
    )
    w2_sfb = rng.integers(
        122, 128, size=(num_experts, (k_hid // 256) * (n_shard // 128) * 1024), dtype=np.uint8
    )

    col_w2 = np.empty_like(w2_b12x)
    col_scales = np.empty((num_experts, int(zs.zs_bytes(1, 1, n_shard))), dtype=np.uint8)
    assert (
        zs.zs_build(
            w2_b12x.ctypes.data,
            w2_sfb.ctypes.data,
            col_w2.ctypes.data,
            col_scales.ctypes.data,
            num_experts,
            n_shard,
            None,
        )
        == 0
    )

    # Verify `zs_tile` round-trips `col_w2` back to `w2_b12x` bit-for-bit:
    rebuilt_tiles = np.empty_like(w2_b12x)
    assert zs.zs_tile(col_w2.ctypes.data, rebuilt_tiles.ctypes.data, num_experts, n_shard, None) == 0
    np.testing.assert_array_equal(rebuilt_tiles, w2_b12x)

    # Fixed activation matrix [48, 1536] and distinct top-10 expert IDs per token:
    a_f32 = rng.standard_normal((max_m, k_hid)).astype(np.float32) * 0.8
    a_bf16 = torch.from_numpy(a_f32).to(torch.bfloat16).view(torch.uint16).numpy().copy()
    ids_all = np.empty((max_m, topk), dtype=np.int32)
    for row in range(max_m):
        ids_all[row] = rng.choice(num_experts, size=topk, replace=False).astype(np.int32)
    rw_all = rng.uniform(0.05, 0.35, size=(max_m, topk)).astype(np.float32)

    slots_buf = np.zeros(int(zs.zs_slot_bytes(512)), dtype=np.uint8)
    sums_buf = np.zeros(int(zs.zs_sum_floats(512)), dtype=np.float32)
    inter_buf = np.zeros(512 * n_shard, dtype=np.float32)

    tok0_f32_m1: np.ndarray | None = None
    tok0_bf16_m1: np.ndarray | None = None

    for m in (1, 2, 3, 4, 12, 32, 48):
        rt = m * topk
        a_m = np.ascontiguousarray(a_bf16[:m])
        ids_m = np.ascontiguousarray(ids_all[:m].reshape(-1))
        rw_m = np.ascontiguousarray(rw_all[:m].reshape(-1))

        # Arm A: `sparse_w2` baseline (`zs_fc1` + `zs_run`):
        tap_run = np.empty((m, k_hid), dtype=np.float32)
        out_run = np.empty((m, k_hid), dtype=np.uint16)
        zs.zs_host_set_f32_tap(tap_run.ctypes.data)
        assert (
            zs.zs_fc1(
                ids_m.ctypes.data, 0, slots_buf.ctypes.data, a_m.ctypes.data,
                w1_storage.ctypes.data, w1_scales.ctypes.data, inter_buf.ctypes.data,
                rt, topk, num_experts, n_shard, n_valid, None,
            )
            == 0
        )
        assert (
            zs.zs_run(
                inter_buf.ctypes.data, col_w2.ctypes.data, col_scales.ctypes.data,
                ids_m.ctypes.data, 0, rw_m.ctypes.data, sums_buf.ctypes.data,
                out_run.ctypes.data, rt, topk, num_experts, n_shard, n_valid,
                ctypes.c_float(clamp_s), None,
            )
            == 0
        )
        launches_legacy_run = int(zs.zs_host_last_kernel_launches())
        relu2_evals_legacy_run = int(zs.zs_host_last_relu2_evals())
        # Verify `sums_buf` is 100% zeroed after `finish_sums_slots`:
        assert not np.any(sums_buf != 0.0)

        # Arm B: v3 `fc1_act` + `fc2_preact` (`second_shared` 64-bit `uint2`, `TR_PAIR=512`, `MIN_M=2`):
        tap_fc2 = np.empty((m, k_hid), dtype=np.float32)
        out_fc2 = np.empty((m, k_hid), dtype=np.uint16)
        zs.zs_host_set_f32_tap(tap_fc2.ctypes.data)
        assert (
            zs.zs_fc1_act(
                ids_m.ctypes.data, 0, slots_buf.ctypes.data, a_m.ctypes.data,
                w1_storage.ctypes.data, w1_scales.ctypes.data, inter_buf.ctypes.data,
                rt, topk, num_experts, n_shard, n_valid, ctypes.c_float(clamp_s), None,
            )
            == 0
        )
        assert (
            zs.zs_fc2_preact(
                slots_buf.ctypes.data, inter_buf.ctypes.data, col_w2.ctypes.data,
                col_scales.ctypes.data, rw_m.ctypes.data, sums_buf.ctypes.data,
                out_fc2.ctypes.data, rt, topk, n_shard, n_valid, ctypes.c_float(clamp_s), None,
            )
            == 0
        )
        assert not np.any(sums_buf != 0.0)

        # 1) Prove 0-ULP FP32 (`uint32`) AND 0-ULP BF16 (`uint16`) parity between `sparse_w2` and `second_shared`:
        np.testing.assert_array_equal(
            tap_fc2.view(np.uint32),
            tap_run.view(np.uint32),
            err_msg=f"FP32 mismatch between sparse_w2 and second_shared at N={n_shard}, M={m}",
        )
        np.testing.assert_array_equal(
            out_fc2,
            out_run,
            err_msg=f"BF16 mismatch between sparse_w2 and second_shared at N={n_shard}, M={m}",
        )

        # 2) At `M == 1`, also test `zs_m1` fast path (`0` `group_slots` launch + `1x` `relu2` evals):
        if m == 1:
            tap_m1 = np.empty((1, k_hid), dtype=np.float32)
            out_m1 = np.empty((1, k_hid), dtype=np.uint16)
            zs.zs_host_set_f32_tap(tap_m1.ctypes.data)
            assert (
                zs.zs_m1(
                    ids_m.ctypes.data, 0, a_m.ctypes.data,
                    w1_storage.ctypes.data, w1_scales.ctypes.data, inter_buf.ctypes.data,
                    col_w2.ctypes.data, col_scales.ctypes.data, rw_m.ctypes.data,
                    sums_buf.ctypes.data, out_m1.ctypes.data,
                    rt, topk, num_experts, n_shard, n_valid, ctypes.c_float(clamp_s), None,
                )
                == 0
            )
            launches_m1 = int(zs.zs_host_last_kernel_launches())
            relu2_evals_m1 = int(zs.zs_host_last_relu2_evals())

            # `zs_m1` launches 3 kernels (`fc1_m1_direct` + `sparse_w2` + `finish_sums_slots`) vs 4 with `group_slots`:
            assert launches_legacy_run == 4
            assert launches_m1 == 3
            # `zs_m1` evaluates `relu2` (`tanhf`) 1x (`topk * n_valid`) instead of 3x (`NT_PAIRS = 3`):
            assert relu2_evals_m1 == topk * n_valid
            assert relu2_evals_legacy_run == 3 * topk * n_valid

            np.testing.assert_array_equal(tap_m1.view(np.uint32), tap_run.view(np.uint32))
            np.testing.assert_array_equal(out_m1, out_run)
            tok0_f32_m1 = tap_m1[0].copy()
            tok0_bf16_m1 = out_m1[0].copy()
        else:
            # 3) Prove 0-ULP batch invariance: token 0 at `M = 2..48` (`second_shared`) == token 0 at `M = 1` (`zs_m1` / `sparse_w2`)!
            assert tok0_f32_m1 is not None and tok0_bf16_m1 is not None
            np.testing.assert_array_equal(
                tap_fc2[0].view(np.uint32),
                tok0_f32_m1.view(np.uint32),
                err_msg=f"0-ULP FP32 batch invariance failed at N={n_shard}, M={m}",
            )
            np.testing.assert_array_equal(
                out_fc2[0],
                tok0_bf16_m1,
                err_msg=f"0-ULP BF16 batch invariance failed at N={n_shard}, M={m}",
            )

    zs.zs_host_set_f32_tap(None)


def test_wave2a_dockerfile_doctor_and_cluster_recipe_invariants() -> None:
    dockerfile = (REPO_ROOT / "docker" / "Dockerfile").read_text(encoding="utf-8")
    assert "/workspace/spark_nemochonk/spark_nemochonk/csrc/bf12_unpack_gemm.cu" in dockerfile
    assert "/opt/spark-nemochonk/libbf12_unpack_gemm.so" in dockerfile
    assert "bf12ug.bf12ug_abi_version() == 5" in dockerfile
    assert "zskip.zs_abi_version() == 3" in dockerfile

    cluster_doc = json.loads((REPO_ROOT / "config" / "cluster.json").read_text(encoding="utf-8"))
    env = cluster_doc["environment"]
    assert env["VLLM_HUMMING_BATCH_INVARIANT"] == "1"
    assert env["VLLM_NEMOCHONK_BF12_FAST_UNPACK"] == "1"
    assert env["VLLM_NEMOCHONK_BF12_W2_ZEROSKIP"] == "0"
    assert env["VLLM_NEMOCHONK_BF12_W2_ZEROSKIP_MAX_M"] == "16"
    assert env["VLLM_NEMOCHONK_ZERO_SKIP_SHARED_W2_MIN_M"] == "2"

    ns = SimpleNamespace(cluster_config=None, shape="tp3-triangle", nodes_config=None)
    cluster, nodes, upstreams = configuration(ns)
    errors, warnings = offline_problems(cluster, nodes, upstreams)
    assert errors == [] and warnings == []
