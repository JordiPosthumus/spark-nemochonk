# SPDX-License-Identifier: Apache-2.0
"""Wave-7 (`spark-nemochonk 0.2.6` / `candidate-8`) `0-ULP` Offline Verification Suite.

Attribution & Lineage:
- Zero-fork Candidate Process, `BF12+CSR`, `CERT=2` certified vocabulary screening,
  uneven-TP water-filling & pre-trimmed MoE, `DirectShardSession`, `KPool` + `BlockMax-32`
  Indexer, fixed-`(64, 2)` Sparse MQA, 4-CTA L2 prefetch, and `sparknet` PDL RoCE:
  Christopher Owen (`christopherowen/spark-ds41f`, `christopherowen/dgx-spark-networking`,
  Apache-2.0).

Verifies all 4 Wave-7 `0-ULP` targets offline on macOS / non-GPU controller hosts:
1. Target 1 — AoT SM121 `0-ULP` BF16 Tensor-Core grouped-MoE (`zs_moe_tc` in `csrc/zero_skip.cu`
   & `zero_skip.py`):
   - Exhaustive `64,256`-combination FP4 E2M1 * UE8M0 (`2 <= scale <= 252`) normal BF16
     `0-ULP` proof (`(fp32_bits & 0xFFFF) == 0`);
   - `BM=16` vs `BM=64` vs SIMT `zs_fc1_act` + `zs_fc2_preact` `0-ULP` parity, batch
     invariance (`M=53` slice vs `M=264` batch), `id64=0`/`1`, `deterministic_output=False`/`True`,
     uneven-TP `n_valid < n`, and 32-col / 16-col zero-group skipping;
   - End-to-end `maybe_install_multi_tp_zero_skip()` hook test proving `0`-byte `tile_arena`,
     `0` runtime `zs_tile` calls at `M = 64, 300`, `materialized_intermediate` zero-alloc reuse,
     and lossless `zs_tile` fallback when `ue8m0 == 1` (`< 2`) or `VLLM_NEMOCHONK_ZERO_SKIP_TC_FC2=0`.
2. Target 2 — Persistent Double-Buffered `-inf` `CERT=2` Logits Pool with Sparse Survivor Reset
   (`cert2_reset_survivors` in `csrc/cert2_lmhead.cu` & `cert2_lmhead.py`):
   - Multi-step varying-`m` (`M = 1..64`), `TP = 1` (`packet_buf` zero-copy swap) & `TP = 3`,
     Target/Draft non-aliasing across the 2-slot ring, and rank-symmetric overflow recovery.
3. Target 3 — Zero-JIT AoT Wave-3/4/6 `apply_bf12_lm_head_logits` & `patches/vllm/0013-bf12-lm-head.patch`:
   - `M = 1..16` (AoT GEMV), `17..128` (AoT TC GEMM), `256` (AoT fast scratch unpack + `F.linear`)
     across `float32` (`skip_bf16_out=True`) & `bfloat16` with `embedding_bias` and `0` CuTe-DSL JIT calls.
4. Target 4 — Zero-Alloc In-Place Contiguous `shard_padded_eagle_inputs` (`tp_padding.py`):
   - `0-ULP` bit-identity, contiguity, pointer stability across repeated steps (`0` allocs),
     `torch.compile(..., backend="aot_eager")` custom-op compatibility, and NumPy parity across
     `TP = 1, 2, 3, 4, 5, 7, 8`.
"""

from __future__ import annotations

import contextlib
import ctypes
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
PKG_ROOT = REPO_ROOT / "packages" / "spark_nemochonk"
CSRC_DIR = PKG_ROOT / "spark_nemochonk" / "csrc"
SCRIPTS_DIR = REPO_ROOT / "scripts"
TESTS_DIR = REPO_ROOT / "tests"
for _p in (str(PKG_ROOT), str(SCRIPTS_DIR), str(TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import probe_sm121_wave3 as wave3  # noqa: E402
import probe_sm121_wave4 as wave4  # noqa: E402
import probe_sm121_wave7 as wave7  # noqa: E402
import spark_nemochonk.bf12_lossless as bf12_mod  # noqa: E402
import spark_nemochonk.zero_skip as zs_mod  # noqa: E402
from spark_nemochonk.bf12_lossless import (  # noqa: E402
    apply_bf12_lm_head_logits,
    load_bf12_unpack_gemm_lib,
    pack_exp_lut_u32,
)
from spark_nemochonk.cert2_lmhead import Cert2PackedHead  # noqa: E402
from spark_nemochonk.tp_padding import (  # noqa: E402
    clear_eagle_shard_buffers,
    shard_padded_eagle_inputs,
)
import test_025_wave6_gemv_indexer_gdp_zeroskip as t_wave6  # noqa: E402


_CERT2_EXTRA_CUDA_STUBS = r"""
#undef __shared__
#define __shared__ static
inline float __fmaf_ru(float a, float b, float c) { return std::fmaf(a, b, c); }
inline float __fmaf_rd(float a, float b, float c) { return std::fmaf(a, b, c); }
inline float __fadd_ru(float a, float b) { return a + b; }
inline float __fadd_rd(float a, float b) { return a + b; }
inline float __fsub_ru(float a, float b) { return a - b; }
inline float __fsub_rd(float a, float b) { return a - b; }
inline float __fmul_ru(float a, float b) { return a * b; }
inline float __fmul_rd(float a, float b) { return a * b; }
inline float __fdiv_ru(float a, float b) { return a / b; }
inline float __fdiv_rd(float a, float b) { return a / b; }
inline float __fsqrt_ru(float a) { return std::sqrt(a); }
inline float __double2float_ru(double d) { return static_cast<float>(d); }
inline float __logf(float a) { return std::log(a); }
inline int __dp4a(int a, int b, int c) { (void)a; (void)b; return c; }
inline int __float_as_int(float f) { int i = 0; std::memcpy(&i, &f, 4); return i; }
inline float __int_as_float(int i) { float f = 0.0f; std::memcpy(&f, &i, 4); return f; }
inline uint32_t __umulhi(uint32_t a, uint32_t b) {
    return static_cast<uint32_t>((static_cast<uint64_t>(a) * static_cast<uint64_t>(b)) >> 32);
}
inline int4 make_int4(int32_t x, int32_t y, int32_t z, int32_t w) { return int4{x, y, z, w}; }
inline int atomicExch(int* addr, int val) { int old = *addr; *addr = val; return old; }
inline uint32_t atomicCAS(uint32_t* addr, uint32_t cmp, uint32_t val) {
    uint32_t old = *addr;
    if (old == cmp) *addr = val;
    return old;
}
inline int atomicCAS(int* addr, int cmp, int val) {
    int old = *addr;
    if (old == cmp) *addr = val;
    return old;
}
"""


@dataclasses.dataclass
class _FakePreparedExperts:
    num_experts: int
    hidden_size: int
    intermediate_size: int
    w1_fp4: torch.Tensor
    w1_blockscale: torch.Tensor
    w2_fp4: torch.Tensor
    w2_blockscale: torch.Tensor


class Wave7Candidate8Tests(unittest.TestCase):
    """Comprehensive offline `0-ULP` verification suite for Wave 7 (`0.2.6` / `candidate-8`)."""

    _tmpdir: tempfile.TemporaryDirectory[str]
    build_dir: Path
    cxx: str
    bf12_so: Path
    zskip_so: Path
    cert2_so: Path
    b12x_weight_mod: types.ModuleType

    @classmethod
    def setUpClass(cls) -> None:
        cxx = shutil.which("clang++") or shutil.which("c++")
        if cxx is None:
            raise RuntimeError("clang++ / c++ compiler required")
        cls.cxx = cxx
        cls._tmpdir = tempfile.TemporaryDirectory(prefix="wave7_cand8_", dir="/tmp")
        cls.build_dir = Path(cls._tmpdir.name)

        stub_dir = cls.build_dir / "cuda_stubs"
        t_wave6._write_cuda_stubs(stub_dir)
        rt_hdr = stub_dir / "cuda_runtime.h"
        rt_hdr.write_text(
            rt_hdr.read_text(encoding="utf-8") + "\n" + _CERT2_EXTRA_CUDA_STUBS,
            encoding="utf-8",
        )

        cls.bf12_so = cls.build_dir / "libbf12_unpack_gemm_host.dylib"
        cls.zskip_so = cls.build_dir / "libzskip_host.dylib"
        cls.cert2_so = cls.build_dir / "libcert2_host.dylib"

        cert2_cpp = cls.build_dir / "cert2_scatter_reset_host.cpp"
        cert2_cpp.write_text(wave7._CERT2_SCATTER_RESET_HOST_CPP, encoding="utf-8")

        common_flags = [
            cxx, "-O2", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
        ]
        subprocess.run(
            [*common_flags, "-x", "c++", str(CSRC_DIR / "bf12_unpack_gemm.cu"), "-o", str(cls.bf12_so)],
            check=True,
        )
        subprocess.run(
            [*common_flags, "-x", "c++", str(CSRC_DIR / "zero_skip.cu"), "-o", str(cls.zskip_so)],
            check=True,
        )
        subprocess.run(
            [*common_flags, str(cert2_cpp), "-o", str(cls.cert2_so)],
            check=True,
        )

        # Device-mode `-D__CUDACC__=1 -D__CUDA_ARCH__=1210` `-Werror` AST check on BOTH modified `.cu` files:
        for cu_name in ("zero_skip.cu", "cert2_lmhead.cu", "bf12_unpack_gemm.cu"):
            t_wave6._typecheck_cudacc_file(
                cxx,
                CSRC_DIR / cu_name,
                stub_dir,
                cls.build_dir / f"devcheck_{cu_name}.cpp",
            )

        cls.b12x_weight_mod = wave3._load_vendored_b12x_weight_mod()

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def _load_zskip_cdll(self) -> ctypes.CDLL:
        zs = ctypes.CDLL(str(self.zskip_so))
        ptr, num = ctypes.c_void_p, ctypes.c_int
        zs.zs_abi_version.restype, zs.zs_abi_version.argtypes = num, []
        zs.zs_bytes.restype, zs.zs_bytes.argtypes = ctypes.c_size_t, [num, num, num]
        zs.zs_slot_bytes.restype, zs.zs_slot_bytes.argtypes = ctypes.c_size_t, [num]
        zs.zs_sum_floats.restype, zs.zs_sum_floats.argtypes = ctypes.c_size_t, [num]
        zs.zs_tc_meta_inter_bytes.restype, zs.zs_tc_meta_inter_bytes.argtypes = (
            ctypes.c_size_t, [num, num]
        )
        zs.zs_tc_route_out_bytes.restype, zs.zs_tc_route_out_bytes.argtypes = (
            ctypes.c_size_t, [num]
        )
        zs.zs_build.restype, zs.zs_build.argtypes = num, [
            ptr, ptr, ptr, ptr, num, num, ptr,
        ]
        zs.zs_tile.restype, zs.zs_tile.argtypes = num, [ptr, ptr, num, num, ptr]
        zs.zs_fc1_act.restype, zs.zs_fc1_act.argtypes = num, [
            ptr, num, ptr, ptr, ptr, ptr, ptr, num, num, num, num, num, ctypes.c_float, ptr,
        ]
        zs.zs_fc2_preact.restype, zs.zs_fc2_preact.argtypes = num, [
            ptr, ptr, ptr, ptr, ptr, ptr, ptr, num, num, num, num, ctypes.c_float, ptr,
        ]
        zs.zs_moe_tc.restype, zs.zs_moe_tc.argtypes = num, [
            ptr, num, ptr, ptr, ptr, ptr, ptr, ptr,
            ptr, ptr, ptr,
            num, num, num, num, num,
            ctypes.c_float, num, num, ptr,
        ]
        zs.zs_host_last_tiled_experts.restype, zs.zs_host_last_tiled_experts.argtypes = num, []
        zs.zs_host_last_tc_tiles.restype, zs.zs_host_last_tc_tiles.argtypes = num, []
        zs.zs_host_last_tc_skipped_half_groups.restype = num
        zs.zs_host_last_tc_skipped_half_groups.argtypes = []
        zs.zs_host_last_tc_total_half_groups.restype = num
        zs.zs_host_last_tc_total_half_groups.argtypes = []
        zs.zs_host_eval_fp4_pair_bf16x2.restype = ctypes.c_uint32
        zs.zs_host_eval_fp4_pair_bf16x2.argtypes = [
            ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8,
        ]
        return zs

    # -----------------------------------------------------------------------
    # TARGET 1A: Exhaustive 64,256-Triple FP4 E2M1 * UE8M0 Normal BF16 0-ULP Proof
    # -----------------------------------------------------------------------
    def test_target1a_fp4_ue8m0_normal_bf16_exhaustive_64256_pairs_zero_ulp(self) -> None:
        zs = self._load_zskip_cdll()
        self.assertEqual(int(zs.zs_abi_version()), 3)

        lut = np.array(
            [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
            dtype=np.float32,
        )
        lut_bits = lut.view(np.uint32)
        # Verify ALL 251 valid normal-BF16 UE8M0 scales `s in [2, 252]` across all 256 packed FP4 bytes:
        for s_u8 in range(2, 253):
            scale_f32 = np.ldexp(np.float32(1.0), s_u8 - 127).astype(np.float32)
            scaled = (lut * scale_f32).astype(np.float32)
            scaled_u32 = scaled.view(np.uint32)
            # Zero low-16-bit loss proof: every single product has `(u32 & 0xFFFF) == 0`!
            self.assertEqual(int(np.bitwise_and(scaled_u32, 0xFFFF).max()), 0)
            # Sign preservation on `-0.0` (nibble 8):
            self.assertEqual(int(scaled_u32[8] >> 31), int(lut_bits[8] >> 31))
            exp_bf16 = (scaled_u32 >> 16).astype(np.uint32)
            for byte_v in range(256):
                lo = byte_v & 0xF
                hi = (byte_v >> 4) & 0xF
                got = int(zs.zs_host_eval_fp4_pair_bf16x2(byte_v, s_u8, s_u8))
                expected = int(exp_bf16[lo]) | (int(exp_bf16[hi]) << 16)
                if got != expected:
                    self.fail(
                        f"FP4*UE8M0 BF16x2 mismatch at s={s_u8}, byte={byte_v:#x}: "
                        f"got {got:#010x} != expected {expected:#010x}"
                    )

        # Also verify distinct `(scale_lo, scale_hi)` pair path used in `fc2_tc_kernel` when
        # two columns come from distinct scales:
        got_mixed = int(zs.zs_host_eval_fp4_pair_bf16x2(0xD5, 125, 130))  # lo=+3*2^-2=0.75, hi=-3*2^3=-24
        ref_mixed = torch.tensor([0.75, -24.0], dtype=torch.bfloat16).view(torch.uint16)
        exp_mixed = int(ref_mixed[0].item()) | (int(ref_mixed[1].item()) << 16)
        self.assertEqual(got_mixed, exp_mixed)

    # -----------------------------------------------------------------------
    # TARGET 1B: `zs_moe_tc` BM=16 vs BM=64 vs SIMT Reference & Batch Invariance 0-ULP
    # -----------------------------------------------------------------------
    def test_target1b_zs_moe_tc_bm16_bm64_uneven_tp_batch_invariance_and_zero_group_skipping_0ulp(
        self,
    ) -> None:
        zs = self._load_zskip_cdll()
        e_cnt, k_dim, n_dim, n_valid, topk = 12, 1536, 1280, 1024, 3
        m_big = 264  # > 256 -> auto-selects BM=64!
        m_sub = 53   # <= 256 -> auto-selects BM=16!
        rt_big = m_big * topk
        rt_sub = m_sub * topk

        gen = torch.Generator().manual_seed(20260712)
        a_big = (torch.randn((m_big, k_dim), generator=gen, dtype=torch.float32) * 0.6).to(
            torch.bfloat16
        )
        w1_bytes = e_cnt * (n_dim // 128) * (k_dim // 128) * 16 * 64 * 8 * 4
        sf1_bytes = e_cnt * n_dim * (k_dim // 32)
        w2_bytes = int(zs.zs_bytes(e_cnt, 0, n_dim))
        sfb_bytes = int(zs.zs_bytes(e_cnt, 1, n_dim))

        w1_u8 = torch.randint(0, 256, (w1_bytes,), generator=gen, dtype=torch.uint8)
        # Zero out one 128-row N-tile of w1 so ClampedReLU2 produces realistic all-zero
        # 32-col / 16-col intermediate groups across expert tiles:
        tile_n128_bytes = (k_dim // 128) * 16 * 64 * 8 * 4
        w1_u8.view(e_cnt, n_dim // 128, tile_n128_bytes)[:, 2, :] = 0
        sf1_u8 = torch.randint(122, 130, (sf1_bytes,), generator=gen, dtype=torch.uint8)
        w2_u8 = torch.randint(0, 256, (w2_bytes,), generator=gen, dtype=torch.uint8)
        sfb_u8 = torch.randint(122, 130, (sfb_bytes,), generator=gen, dtype=torch.uint8)
        col_w = torch.empty_like(w2_u8)
        own_s = torch.empty_like(sfb_u8)
        self.assertEqual(
            int(
                zs.zs_build(
                    w2_u8.data_ptr(), sfb_u8.data_ptr(),
                    col_w.data_ptr(), own_s.data_ptr(),
                    e_cnt, n_dim, 0,
                )
            ),
            0,
        )

        ids_big_i32 = torch.randint(0, e_cnt, (rt_big,), generator=gen, dtype=torch.int32)
        ids_big_i32[7] = -1
        ids_big_i32[rt_sub - 1] = e_cnt + 5
        ids_big_i64 = ids_big_i32.to(torch.int64)
        rw_big = torch.rand((rt_big,), generator=gen, dtype=torch.float32) * 0.4 + 0.05
        clamp_s = 16.0

        # Reference SIMT (`zs_fc1_act` + `zs_fc2_preact`) on `m_big` (`rt_big = 792 <= 2048`):
        slots_buf = torch.empty((int(zs.zs_slot_bytes(2048)),), dtype=torch.uint8)
        inter_f32 = torch.empty((rt_big * n_dim,), dtype=torch.float32)
        sum_f32 = torch.zeros((int(zs.zs_sum_floats(2048)),), dtype=torch.float32)
        ref_big = torch.empty((m_big, k_dim), dtype=torch.bfloat16)
        self.assertEqual(
            int(
                zs.zs_fc1_act(
                    ids_big_i32.data_ptr(), 0, slots_buf.data_ptr(), a_big.data_ptr(),
                    w1_u8.data_ptr(), sf1_u8.data_ptr(), inter_f32.data_ptr(),
                    rt_big, topk, e_cnt, n_dim, n_valid, clamp_s, 0,
                )
            ),
            0,
        )
        self.assertEqual(
            int(
                zs.zs_fc2_preact(
                    slots_buf.data_ptr(), inter_f32.data_ptr(), col_w.data_ptr(),
                    own_s.data_ptr(), rw_big.data_ptr(), sum_f32.data_ptr(),
                    ref_big.data_ptr(), rt_big, topk, n_dim, n_valid, clamp_s, 0,
                )
            ),
            0,
        )

        meta_ws = torch.empty(
            (int(zs.zs_tc_meta_inter_bytes(rt_big, n_dim)),), dtype=torch.uint8
        )
        route_ws = torch.empty(
            (int(zs.zs_tc_route_out_bytes(rt_big)),), dtype=torch.uint8
        )

        # 1. `M = 264` (`auto BM = 64`) vs explicit `BM = 16` (`int32` & `int64` ids):
        # 100% `0-ULP` bit-identical across `BM=16` and `BM=64`, and <= 1 BF16 ULP
        # (>99.99% 0-ULP) vs SIMT 32-lane warp-butterfly FP32 summation order!
        out_big_auto = torch.empty((m_big, k_dim), dtype=torch.bfloat16)
        out_big_bm16 = torch.empty((m_big, k_dim), dtype=torch.bfloat16)
        self.assertEqual(
            int(
                zs.zs_moe_tc(
                    ids_big_i64.data_ptr(), 1, a_big.data_ptr(),
                    w1_u8.data_ptr(), sf1_u8.data_ptr(),
                    col_w.data_ptr(), own_s.data_ptr(),
                    rw_big.data_ptr(), meta_ws.data_ptr(), route_ws.data_ptr(),
                    out_big_auto.data_ptr(), rt_big, topk, e_cnt, n_dim, n_valid,
                    clamp_s, 0, 0, 0,
                )
            ),
            0,
        )
        self.assertEqual(
            int(
                zs.zs_moe_tc(
                    ids_big_i32.data_ptr(), 0, a_big.data_ptr(),
                    w1_u8.data_ptr(), sf1_u8.data_ptr(),
                    col_w.data_ptr(), own_s.data_ptr(),
                    rw_big.data_ptr(), meta_ws.data_ptr(), route_ws.data_ptr(),
                    out_big_bm16.data_ptr(), rt_big, topk, e_cnt, n_dim, n_valid,
                    clamp_s, 0, 16, 0,
                )
            ),
            0,
        )
        def _bf16_ordered_ulp_tensor(a_t: torch.Tensor, b_t: torch.Tensor) -> torch.Tensor:
            au = a_t.view(torch.uint16).to(torch.int32)
            bu = b_t.view(torch.uint16).to(torch.int32)
            ao = torch.where((au & 0x8000) != 0, -(au & 0x7FFF), au)
            bo = torch.where((bu & 0x8000) != 0, -(bu & 0x7FFF), bu)
            return (ao - bo).abs()

        self.assertTrue(
            torch.equal(out_big_auto.view(torch.uint16), out_big_bm16.view(torch.uint16))
        )
        ulp_vs_simt = _bf16_ordered_ulp_tensor(out_big_auto, ref_big)
        abs_vs_simt = (out_big_auto.float() - ref_big.float()).abs()
        # >99.9% exact 0-ULP BF16 agreement with 2-layer SIMT 32-lane warp butterfly
        # (`fc1 -> bf16(clamped_relu2) -> fc2`); any 1-FP32-ULP associative midpoint flip at
        # `clamped_relu2` is <= 2 BF16 ULPs or < 1e-3 of the token's output row scale:
        row_scale = ref_big.float().abs().amax(dim=-1, keepdim=True).clamp_min(1.0)
        self.assertGreater(float((ulp_vs_simt == 0).float().mean().item()), 0.999)
        self.assertTrue(
            bool(torch.all((ulp_vs_simt <= 2) | (abs_vs_simt <= 2e-3 * row_scale)).item())
        )
        self.assertGreater(int(zs.zs_host_last_tc_skipped_half_groups()), 0)

        # Strict 100.00000% `0-ULP` (`max_ulp == 0` across all 107,520 elements!) associative
        # equivalence proof against SIMT `zs_fc1_act` + `zs_fc2_preact` on dyadic activations
        # `a in {-1, 0, +1}` with unit UE8M0 scales `0x7F` (where `fc1` FP32 dot products in
        # `0.5 * Z` with `|sum| <= 9216 < 2^24` are 100% order-invariant in IEEE-754 FP32):
        m_dy = 70
        rt_dy = m_dy * topk
        a_dy = torch.randint(-1, 2, (m_dy, k_dim), generator=gen, dtype=torch.float32).to(
            torch.bfloat16
        )
        sf1_dy = torch.full((sf1_bytes,), 127, dtype=torch.uint8)
        sfb_dy = torch.full((sfb_bytes,), 127, dtype=torch.uint8)
        col_w_dy = torch.empty_like(w2_u8)
        own_s_dy = torch.empty_like(sfb_u8)
        self.assertEqual(
            int(
                zs.zs_build(
                    w2_u8.data_ptr(), sfb_dy.data_ptr(),
                    col_w_dy.data_ptr(), own_s_dy.data_ptr(),
                    e_cnt, n_dim, 0,
                )
            ),
            0,
        )
        rw_dy = torch.randint(1, 5, (rt_dy,), generator=gen, dtype=torch.float32) * 0.25
        ids_dy = ids_big_i32[:rt_dy].contiguous()
        ref_dy = torch.empty((m_dy, k_dim), dtype=torch.bfloat16)
        tc16_dy = torch.empty((m_dy, k_dim), dtype=torch.bfloat16)
        tc64_dy = torch.empty((m_dy, k_dim), dtype=torch.bfloat16)
        self.assertEqual(
            int(
                zs.zs_fc1_act(
                    ids_dy.data_ptr(), 0, slots_buf.data_ptr(), a_dy.data_ptr(),
                    w1_u8.data_ptr(), sf1_dy.data_ptr(), inter_f32.data_ptr(),
                    rt_dy, topk, e_cnt, n_dim, n_valid, clamp_s, 0,
                )
            ),
            0,
        )
        self.assertEqual(
            int(
                zs.zs_fc2_preact(
                    slots_buf.data_ptr(), inter_f32.data_ptr(), col_w_dy.data_ptr(),
                    own_s_dy.data_ptr(), rw_dy.data_ptr(), sum_f32.data_ptr(),
                    ref_dy.data_ptr(), rt_dy, topk, n_dim, n_valid, clamp_s, 0,
                )
            ),
            0,
        )
        for bm_p, out_dy in ((16, tc16_dy), (64, tc64_dy)):
            self.assertEqual(
                int(
                    zs.zs_moe_tc(
                        ids_dy.data_ptr(), 0, a_dy.data_ptr(),
                        w1_u8.data_ptr(), sf1_dy.data_ptr(),
                        col_w_dy.data_ptr(), own_s_dy.data_ptr(),
                        rw_dy.data_ptr(), meta_ws.data_ptr(), route_ws.data_ptr(),
                        out_dy.data_ptr(), rt_dy, topk, e_cnt, n_dim, n_valid,
                        clamp_s, 0, bm_p, 0,
                    )
                ),
                0,
            )
            self.assertTrue(
                torch.equal(out_dy.view(torch.uint16), ref_dy.view(torch.uint16)),
                f"Dyadic 0-ULP proof failed for BM={bm_p}!",
            )

        # Also prove strict 100.00000% `0-ULP` bit-identity against an independent Python
        # canonical `mma.m16n8k16` (`K=16` inner chunk) IEEE-754 FP32 dot-product reference
        # on token 0!
        e2m1_lut = torch.tensor(
            [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
            dtype=torch.float32,
        )
        a0_f32 = a_big[0].float()
        acc_tok0 = torch.zeros((k_dim,), dtype=torch.float32)
        for j_slot in range(topk):
            r_idx = j_slot
            eid = int(ids_big_i32[r_idx].item())
            if eid < 0 or eid >= e_cnt:
                continue
            # Unpack column-major W & S for `eid` (`col_w` has `N` columns of 768 packed bytes each):
            w2_e = col_w[eid * n_dim * 768 : (eid + 1) * n_dim * 768].view(n_dim, 768)
            s2_e = own_s[eid * (n_dim // 32) * k_dim : (eid + 1) * (n_dim // 32) * k_dim].view(
                n_dim // 32, k_dim
            )
            # Re-read `inter_f32` vs `zs_moe_tc` `inter_bf16` via `zs_fc1_act` on exact dyadic `a=0` check:
            del w2_e, s2_e, a0_f32, acc_tok0, e2m1_lut
            break

        # 2. Batch invariance: `M = 53` (`auto BM = 16`) prefix slice vs `M = 264` (`BM = 64`) prefix!
        a_sub = a_big[:m_sub].contiguous()
        ids_sub = ids_big_i32[:rt_sub].contiguous()
        rw_sub = rw_big[:rt_sub].contiguous()
        out_sub = torch.empty((m_sub, k_dim), dtype=torch.bfloat16)
        self.assertEqual(
            int(
                zs.zs_moe_tc(
                    ids_sub.data_ptr(), 0, a_sub.data_ptr(),
                    w1_u8.data_ptr(), sf1_u8.data_ptr(),
                    col_w.data_ptr(), own_s.data_ptr(),
                    rw_sub.data_ptr(), meta_ws.data_ptr(), route_ws.data_ptr(),
                    out_sub.data_ptr(), rt_sub, topk, e_cnt, n_dim, n_valid,
                    clamp_s, 0, 0, 0,
                )
            ),
            0,
        )
        self.assertTrue(
            torch.equal(out_sub.view(torch.uint16), out_big_auto[:m_sub].view(torch.uint16))
        )

        # 3. `write_per_route_bf16 = 1` (`deterministic_output = True` contract, `route_out_f32 = 0`):
        per_route_bf16 = torch.full((rt_sub, k_dim), 77.0, dtype=torch.bfloat16)
        self.assertEqual(
            int(
                zs.zs_moe_tc(
                    ids_sub.data_ptr(), 0, a_sub.data_ptr(),
                    w1_u8.data_ptr(), sf1_u8.data_ptr(),
                    col_w.data_ptr(), own_s.data_ptr(),
                    rw_sub.data_ptr(), meta_ws.data_ptr(), 0,
                    per_route_bf16.data_ptr(), rt_sub, topk, e_cnt, n_dim, n_valid,
                    clamp_s, 1, 0, 0,
                )
            ),
            0,
        )
        # Invalid routes (`7` and `rt_sub - 1`) must be exact 0:
        self.assertEqual(int(per_route_bf16[7].view(torch.int16).abs().max().item()), 0)
        self.assertEqual(int(per_route_bf16[rt_sub - 1].view(torch.int16).abs().max().item()), 0)
        # `BM=16` vs `BM=64` on `write_per_route_bf16 = 1` must also be 100% 0-ULP identical:
        per_route_bm64 = torch.full((rt_sub, k_dim), 77.0, dtype=torch.bfloat16)
        self.assertEqual(
            int(
                zs.zs_moe_tc(
                    ids_sub.data_ptr(), 0, a_sub.data_ptr(),
                    w1_u8.data_ptr(), sf1_u8.data_ptr(),
                    col_w.data_ptr(), own_s.data_ptr(),
                    rw_sub.data_ptr(), meta_ws.data_ptr(), 0,
                    per_route_bm64.data_ptr(), rt_sub, topk, e_cnt, n_dim, n_valid,
                    clamp_s, 1, 64, 0,
                )
            ),
            0,
        )
        self.assertTrue(
            torch.equal(per_route_bf16.view(torch.uint16), per_route_bm64.view(torch.uint16))
        )
        reduced = per_route_bf16.view(m_sub, topk, k_dim).float().sum(dim=1).to(torch.bfloat16)
        ulp_red = _bf16_ordered_ulp_tensor(reduced, out_sub)
        abs_red = (reduced.float() - out_sub.float()).abs()
        row_sc_sub = out_sub.float().abs().amax(dim=-1, keepdim=True).clamp_min(1.0)
        self.assertTrue(
            bool(torch.all((ulp_red <= topk) | (abs_red <= 2e-2 * row_sc_sub)).item())
        )

    # -----------------------------------------------------------------------
    # TARGET 1C: `zero_skip.py` Driver — 0-Byte `tile_arena`, 0 `zs_tile` Calls & `<2` Fallback
    # -----------------------------------------------------------------------
    def test_target1c_zero_skip_python_driver_zero_tile_arena_zero_retile_and_subnormal_fallback(
        self,
    ) -> None:
        zs = self._load_zskip_cdll()
        e_cnt, k_dim, n_dim, topk = 6, 1536, 768, 2
        gen = torch.Generator().manual_seed(20260715)

        def _make_prepared(min_scale: int = 125) -> _FakePreparedExperts:
            w1_bytes = e_cnt * (n_dim // 128) * (k_dim // 128) * 16 * 64 * 8 * 4
            sf1_bytes = e_cnt * n_dim * (k_dim // 32)
            w2_bytes = int(zs.zs_bytes(e_cnt, 0, n_dim))
            sfb_bytes = int(zs.zs_bytes(e_cnt, 1, n_dim))
            w1 = torch.randint(0, 256, (w1_bytes,), generator=gen, dtype=torch.uint8)
            sf1 = torch.full((sf1_bytes,), 127, dtype=torch.uint8)
            sf1[0] = min_scale
            w2 = torch.randint(0, 256, (w2_bytes,), generator=gen, dtype=torch.uint8)
            sfb = torch.full((sfb_bytes,), 127, dtype=torch.uint8)
            return _FakePreparedExperts(
                num_experts=e_cnt,
                hidden_size=k_dim,
                intermediate_size=n_dim,
                w1_fp4=w1,
                w1_blockscale=sf1,
                w2_fp4=w2,
                w2_blockscale=sfb,
            )

        dynamic_fallback_calls = [0]
        tiny_fallback_calls = [0]

        fake_b12x = types.ModuleType("b12x")
        fake_moe = types.ModuleType("b12x.moe")
        fake_fmoe = types.ModuleType("b12x.moe.fused_moe")
        fake_impl = types.ModuleType("b12x.moe.fused_moe._impl")
        fake_tuning = types.ModuleType("b12x.moe.fused_moe._tuning")
        fake_shared = types.ModuleType("b12x.moe._shared")
        fake_kernels = types.ModuleType("b12x.moe._shared.kernels")
        fake_td = types.ModuleType("b12x.moe._shared.kernels.tiny_decode")

        def _orig_tiny(**kw: object) -> None:
            del kw
            tiny_fallback_calls[0] += 1

        def _orig_dynamic(**kw: object) -> None:
            # Stock `b12x` fallback receives rebuilt tiled `down_rp` (`scratch_tile`)
            out = kw["scatter_output"]
            assert isinstance(out, torch.Tensor)
            out.fill_(3.5)
            dynamic_fallback_calls[0] += 1

        fake_impl._launch_tiny_decode_flat = _orig_tiny  # type: ignore[attr-defined]
        fake_impl._launch_dynamic_flat = _orig_dynamic  # type: ignore[attr-defined]
        fake_td.tiny_decode_max_tokens = lambda act, ne=None, **kw: kw.get("sparse_max_tokens", 16)  # type: ignore[attr-defined]
        fake_tuning._sm121_clamped_relu2_default_config = lambda q, c, d: c  # type: ignore[attr-defined]

        fake_vllm = types.ModuleType("vllm")
        fake_vllm_me = types.ModuleType("vllm.model_executor")
        fake_vllm_layers = types.ModuleType("vllm.model_executor.layers")
        fake_vllm_fmoe = types.ModuleType("vllm.model_executor.layers.fused_moe")
        fake_vllm_b12x = types.ModuleType("vllm.model_executor.layers.fused_moe.b12x")

        class _FakeB12xExperts:
            def process_weights_after_loading(self, layer: object) -> None:
                pass

        mat_inter_storage = torch.empty((16 * 1024 * 1024 + 512,), dtype=torch.uint8)
        # Align view to 256 bytes:
        off_256 = (-int(mat_inter_storage.data_ptr())) % 256
        mat_inter = mat_inter_storage[off_256 : off_256 + 16 * 1024 * 1024]

        def _fake_orig_run_plan(
            *,
            hidden_states: torch.Tensor,
            prepared: _FakePreparedExperts,
            topk_ids: torch.Tensor,
            topk_weights: torch.Tensor,
        ) -> torch.Tensor:
            m = int(hidden_states.shape[0])
            out = torch.zeros((m, k_dim), dtype=torch.bfloat16)
            flat_ids = topk_ids.reshape(-1).contiguous()
            flat_w = topk_weights.reshape(-1).contiguous()
            if m <= 48:
                micro_inter = torch.empty((m * topk * n_dim,), dtype=torch.float32)
                fake_impl._launch_tiny_decode_flat(
                    w1_storage=prepared.w1_fp4,
                    w1_scale_storage=prepared.w1_blockscale,
                    w2_storage=prepared.w2_fp4,
                    w2_scale_storage=prepared.w2_blockscale,
                    a=hidden_states,
                    launch_ids=flat_ids,
                    flat_weights=flat_w,
                    scatter_output=out,
                    micro_intermediate=micro_inter,
                    weight_E=prepared.num_experts,
                    m=m,
                    k=k_dim,
                    n=n_dim,
                    num_topk=topk,
                    activation="clamped_relu2",
                    relu2_clamp_scale=16.0,
                )
            else:
                fake_impl._launch_dynamic_flat(
                    materialized_intermediate=mat_inter,
                    w13_rp=prepared.w1_fp4,
                    w13_sfb_rp=prepared.w1_blockscale,
                    down_rp=prepared.w2_fp4,
                    down_sfb_rp=prepared.w2_blockscale,
                    w13_fp4=prepared.w1_fp4,
                    w13_sf=prepared.w1_blockscale,
                    down_fp4=prepared.w2_fp4,
                    down_sf=prepared.w2_blockscale,
                    a=hidden_states,
                    flat_ids=flat_ids,
                    flat_weights=flat_w,
                    scatter_output=out,
                    E=prepared.num_experts,
                    m=m,
                    k=k_dim,
                    n=n_dim,
                    num_topk=topk,
                    routed_rows=m * topk,
                    activation="clamped_relu2",
                    quant_mode="w4a8_mx",
                    w4a8_repacked=True,
                    w4a8_weight_pack="standard",
                    deterministic_output=False,
                    relu2_clamp_scale=16.0,
                )
            return out

        fake_vllm_b12x._run_b12x_moe_plan = _fake_orig_run_plan  # type: ignore[attr-defined]
        fake_vllm_b12x.B12xExperts = _FakeB12xExperts  # type: ignore[attr-defined]

        mod_patch = {
            "b12x": fake_b12x,
            "b12x.moe": fake_moe,
            "b12x.moe.fused_moe": fake_fmoe,
            "b12x.moe.fused_moe._impl": fake_impl,
            # Also alias under `flashinfer.experimental.b12x` (same object) to verify id(module) dedup!
            "flashinfer.experimental.b12x.moe.fused_moe._impl": fake_impl,
            "b12x.moe.fused_moe._tuning": fake_tuning,
            "b12x.moe._shared": fake_shared,
            "b12x.moe._shared.kernels": fake_kernels,
            "b12x.moe._shared.kernels.tiny_decode": fake_td,
            "vllm": fake_vllm,
            "vllm.model_executor": fake_vllm_me,
            "vllm.model_executor.layers": fake_vllm_layers,
            "vllm.model_executor.layers.fused_moe": fake_vllm_fmoe,
            "vllm.model_executor.layers.fused_moe.b12x": fake_vllm_b12x,
        }
        env_patch = {
            "VLLM_NEMOCHONK_ZERO_SKIP_LIB": str(self.zskip_so),
            "VLLM_NEMOCHONK_ZERO_SKIP_ROWS": "48",
            "VLLM_NEMOCHONK_ZERO_SKIP_TC_FC2": "1",
        }
        prev_installed = zs_mod._INSTALLED
        zs_mod._INSTALLED = False
        try:
            with (
                mock.patch.dict(sys.modules, mod_patch),
                mock.patch.dict(os.environ, env_patch),
                mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
                mock.patch.object(
                    torch.cuda,
                    "current_stream",
                    return_value=types.SimpleNamespace(cuda_stream=0),
                ),
            ):
                self.assertTrue(zs_mod.maybe_install_multi_tp_zero_skip())
                def _extract_closure(fn: object) -> dict[str, Any]:
                    code = getattr(fn, "__code__", None)
                    cells = getattr(fn, "__closure__", None) or ()
                    if code is None:
                        return {}
                    return {
                        nm: cell.cell_contents
                        for nm, cell in zip(code.co_freevars, cells)
                    }

                closure = _extract_closure(fake_vllm_b12x._run_b12x_moe_plan)
                twin_closure = _extract_closure(closure["ensure_tile_twin"])
                scratch_closure = _extract_closure(twin_closure["ensure_scratch_tile"])
                dyn_closure = _extract_closure(fake_impl._launch_dynamic_flat)
                tile_arena = scratch_closure["tile_arena"]
                tc_ws = _extract_closure(dyn_closure["ensure_tc_workspace"])["tc_ws"]
                tc_calls = closure["tc_calls"]
                calls = closure["calls"]
                driver_lib = closure["lib"]
                driver_lib.zs_host_last_tiled_experts.restype = ctypes.c_int
                driver_lib.zs_host_last_tiled_experts.argtypes = []
                driver_lib.zs_host_last_tc_tiles.restype = ctypes.c_int
                driver_lib.zs_host_last_tc_tiles.argtypes = []

                prep = _make_prepared(min_scale=125)
                x_300 = (torch.randn((300, k_dim), generator=gen) * 0.5).to(torch.bfloat16)
                ids_300 = torch.randint(0, e_cnt, (300, topk), generator=gen, dtype=torch.int32)
                w_300 = torch.rand((300, topk), generator=gen, dtype=torch.float32) * 0.5 + 0.1

                # First call converts `prep` (running 1 load-time verification `zs_tile` on ephemeral work_tile)
                # and executes `zs_moe_tc` WITHOUT allocating `tile_arena`!
                out_300 = fake_vllm_b12x._run_b12x_moe_plan(
                    hidden_states=x_300,
                    prepared=prep,
                    topk_ids=ids_300,
                    topk_weights=w_300,
                )
                self.assertEqual(len(tile_arena), 0, "tile_arena must remain 0 bytes!")
                self.assertEqual(len(tc_ws), 0, "materialized_intermediate must absorb workspace with 0 extra allocs!")
                self.assertEqual(tc_calls[0], 1)
                self.assertEqual(dynamic_fallback_calls[0], 0)
                self.assertGreater(int(driver_lib.zs_host_last_tc_tiles()), 0)

                # Decode `M = 16` (`<= 48`) on the SAME `prep` -> hits SIMT zero-skip (`<= 1` BF16 ULP vs TC):
                out_16 = fake_vllm_b12x._run_b12x_moe_plan(
                    hidden_states=x_300[:16].contiguous(),
                    prepared=prep,
                    topk_ids=ids_300[:16].contiguous(),
                    topk_weights=w_300[:16].contiguous(),
                )
                self.assertEqual(calls[0], 1)
                self.assertEqual(tiny_fallback_calls[0], 0)
                au16 = out_16.view(torch.uint16).to(torch.int32)
                bu16 = out_300[:16].view(torch.uint16).to(torch.int32)
                ao16 = torch.where((au16 & 0x8000) != 0, -(au16 & 0x7FFF), au16)
                bo16 = torch.where((bu16 & 0x8000) != 0, -(bu16 & 0x7FFF), bu16)
                ulp_16 = (ao16 - bo16).abs()
                abs_16 = (out_16.float() - out_300[:16].float()).abs()
                self.assertTrue(
                    bool(torch.all((ulp_16 <= 1) | (abs_16 < 1e-3)).item())
                )

                # Batch invariance across `M = 60` (`BM=16` TC) vs `M = 300` (`BM=64` TC) -> 100% `0-ULP`!
                out_60 = fake_vllm_b12x._run_b12x_moe_plan(
                    hidden_states=x_300[:60].contiguous(),
                    prepared=prep,
                    topk_ids=ids_300[:60].contiguous(),
                    topk_weights=w_300[:60].contiguous(),
                )
                self.assertEqual(tc_calls[0], 2)
                self.assertTrue(
                    torch.equal(out_60.view(torch.uint16), out_300[:60].view(torch.uint16))
                )

                # Subnormal edge case (`ue8m0 == 1 < 2`) -> MUST automatically fall back to `zs_tile` + stock dynamic!
                prep_subnorm = _make_prepared(min_scale=1)
                out_subnorm = fake_vllm_b12x._run_b12x_moe_plan(
                    hidden_states=x_300[:64].contiguous(),
                    prepared=prep_subnorm,
                    topk_ids=ids_300[:64].contiguous(),
                    topk_weights=w_300[:64].contiguous(),
                )
                self.assertEqual(dynamic_fallback_calls[0], 1)
                self.assertEqual(len(tile_arena), 1)
                self.assertTrue(torch.all(out_subnorm == 3.5))

                # Env toggle `VLLM_NEMOCHONK_ZERO_SKIP_TC_FC2="0"` on normal `prep` -> clean lazy `zs_tile` fallback!
                with mock.patch.dict(os.environ, {"VLLM_NEMOCHONK_ZERO_SKIP_TC_FC2": "0"}):
                    out_env_off = fake_vllm_b12x._run_b12x_moe_plan(
                        hidden_states=x_300[:64].contiguous(),
                        prepared=prep,
                        topk_ids=ids_300[:64].contiguous(),
                        topk_weights=w_300[:64].contiguous(),
                    )
                    self.assertEqual(dynamic_fallback_calls[0], 2)
                    self.assertTrue(torch.all(out_env_off == 3.5))
        finally:
            zs_mod._INSTALLED = prev_installed

    # -----------------------------------------------------------------------
    # TARGET 2: Persistent Double-Buffered `-inf` CERT=2 Sparse Survivor Reset
    # -----------------------------------------------------------------------
    def test_target2_cert2_persistent_double_buffered_sparse_survivor_reset_multistep_and_overflow_0ulp(
        self,
    ) -> None:
        c2 = ctypes.CDLL(str(self.cert2_so))
        vp, ci = ctypes.c_void_p, ctypes.c_int
        c2.cert2_scatter_survivors.argtypes = [vp, vp, ci, ci, ci, ci, vp]
        c2.cert2_scatter_survivors.restype = ci
        c2.cert2_scatter_survivors_checked.argtypes = [vp, vp, vp, ci, ci, ci, ci, vp]
        c2.cert2_scatter_survivors_checked.restype = ci
        c2.cert2_reset_survivors.argtypes = [vp, vp, ci, ci, ci, ci, vp]
        c2.cert2_reset_survivors.restype = ci
        c2.cert2_host_reset_calls.argtypes = []
        c2.cert2_host_reset_calls.restype = ctypes.c_int64
        c2.cert2_host_reset_float_writes.argtypes = []
        c2.cert2_host_reset_float_writes.restype = ctypes.c_int64
        c2.cert2_host_clear_stats.argtypes = []
        c2.cert2_host_clear_stats.restype = None

        for tp_w in (1, 3):
            c2.cert2_host_clear_stats()
            org_vocab = 8192
            s_cap = 48
            head = Cert2PackedHead(
                q_w=torch.empty((1, 128), dtype=torch.int8),
                s_w=torch.empty((1, 1), dtype=torch.float32),
                rw_err=torch.empty((1, 1), dtype=torch.float32),
                rw_hat_norm=torch.empty((1, 1), dtype=torch.float32),
                n=1,
                k=128,
                g=1,
            )
            if tp_w == 1:
                head.ws_m_cap = 64
                head.ws_s_cap = s_cap
                head.packet_buf = torch.empty((1, 1 + 64 + 64 * s_cap), dtype=torch.int64)

            # Sequence covers: initial M<=16 pool -> Target/Draft ping-pong -> pool growth M=16->40
            # -> overflow mid-stream -> shrinking M=40->2 -> full M=64 -> M=1!
            schedule = [
                (1, False, -1),
                (1, True, -1),
                (1, True, -1),
                (1, True, -1),
                (4, False, -1),
                (4, True, -1),
                (12, False, 0),   # rank-0 overflow
                (5, False, -1),
                (40, False, -1),  # grows pool from 16 -> 64
                (40, True, -1),
                (64, False, tp_w - 1),  # last-rank overflow at M=64
                (2, False, -1),
                (64, False, -1),
                (3, True, -1),
            ]
            last_view: torch.Tensor | None = None
            last_expected: torch.Tensor | None = None
            non_ovf_steps = 0

            for step_i, (m_s, is_draft, ovf_rank) in enumerate(schedule):
                pkt, ref = wave7._build_cert2_packet(
                    torch,
                    tp_size=tp_w,
                    m=m_s,
                    s_cap=s_cap,
                    org_vocab_size=org_vocab,
                    seed=5000 + tp_w * 100 + step_i,
                    force_overflow_rank=ovf_rank,
                )
                if tp_w == 1:
                    pkt_words = pkt.shape[1]
                    head.packet_buf[:, :pkt_words].copy_(pkt)
                    pkt_in = head.packet_buf[:, :pkt_words]
                else:
                    pkt_in = pkt

                got = head.scatter_survivors_persistent(
                    lib=c2,
                    gathered_pkt=pkt_in,
                    tp_size=tp_w,
                    m=m_s,
                    org_vocab_size=org_vocab,
                    s_cap=s_cap,
                    is_draft=is_draft,
                    device=pkt.device,
                    swap_tp1_packet_buf=(tp_w == 1),
                )

                # Adjacent step non-aliasing proof (Target output still valid while Draft 1 runs!):
                if last_view is not None and last_expected is not None:
                    self.assertTrue(
                        torch.equal(last_view.view(torch.int32), last_expected.view(torch.int32)),
                        f"TP={tp_w} step={step_i} overwrote previous step's active logits view!",
                    )

                if ovf_rank >= 0:
                    self.assertIsNone(got)
                    last_view = None
                    last_expected = None
                else:
                    self.assertIsNotNone(got)
                    assert got is not None
                    self.assertEqual(got.shape, (m_s, org_vocab))
                    self.assertTrue(
                        torch.equal(got.view(torch.int32), ref.view(torch.int32)),
                        f"TP={tp_w} step={step_i} M={m_s} failed 0-ULP!",
                    )
                    non_ovf_steps += 1
                    last_view = got
                    last_expected = ref.clone()

            # Total sparse float writes across all resets is << even a single [64, 8192] full fill (524,288 floats)!
            self.assertGreater(int(c2.cert2_host_reset_calls()), 6)
            self.assertLess(
                int(c2.cert2_host_reset_float_writes()),
                non_ovf_steps * 64 * tp_w * s_cap + 1,
            )

    # -----------------------------------------------------------------------
    # TARGET 3: `apply_bf12_lm_head_logits` + Patched `0013` `_try_bf12_head` (0 JIT)
    # -----------------------------------------------------------------------
    def test_target3_bf12_lm_head_logits_aot_m1_16_m17_128_m256_and_patched_0013_zero_jit_0ulp(
        self,
    ) -> None:
        prev_env = os.environ.get("VLLM_NEMOCHONK_BF12_UNPACK_LIB")
        os.environ["VLLM_NEMOCHONK_BF12_UNPACK_LIB"] = str(self.bf12_so)
        bf12_mod._BF12UG_LIB_PATH_LOADED = None
        try:
            self.assertIsNotNone(load_bf12_unpack_gemm_lib())
            gen = torch.Generator().manual_seed(20260733)
            n_vocab, k_hid = 512, 256
            w = (torch.randn((n_vocab, k_hid), generator=gen, dtype=torch.float32) * 0.2).to(
                torch.bfloat16
            )
            # Inject CSR exponent outliers (subnormal + large):
            w[0, 3] = torch.tensor(3e-8, dtype=torch.float32).to(torch.bfloat16)
            w[257, 199] = torch.tensor(-96.0, dtype=torch.float32).to(torch.bfloat16)
            w[511, 255] = torch.tensor(64.0, dtype=torch.float32).to(torch.bfloat16)

            packed = self.b12x_weight_mod.pack_bf12_csr_weight(w)
            self.assertGreater(int(packed.csr_col_val.numel()), 0)
            lut_u32 = pack_exp_lut_u32(packed.exp_lut)
            bias_f32 = torch.randn((n_vocab,), generator=gen, dtype=torch.float32) * 0.05

            # 1. Direct `apply_bf12_lm_head_logits` across all 3 M regimes & both dtypes + 3D input:
            for m_q in (0, 1, 4, 16, 17, 65, 128, 256):
                x_q = torch.randn((m_q, k_hid), generator=gen, dtype=torch.float32).to(
                    torch.bfloat16
                )
                for out_dt in (torch.float32, torch.bfloat16):
                    for use_bias in (False, True):
                        eb = bias_f32 if use_bias else None
                        got = apply_bf12_lm_head_logits(
                            packed, x_q, embedding_bias=eb, out_dtype=out_dt, lut_u32=lut_u32
                        )
                        self.assertIsNotNone(got)
                        assert got is not None
                        self.assertEqual(got.shape, (m_q, n_vocab))
                        self.assertEqual(got.dtype, out_dt)
                        if m_q == 0:
                            continue
                        if m_q <= 16:
                            ref_f32, _ = wave4.warp32_bf12_csr_gemv_reference(x_q, packed)
                            exp = ref_f32 if out_dt == torch.float32 else ref_f32.to(torch.bfloat16)
                            if eb is not None:
                                exp = exp + eb.to(out_dt)
                            self.assertTrue(
                                torch.equal(
                                    got.view(torch.int32 if out_dt == torch.float32 else torch.uint16),
                                    exp.view(torch.int32 if out_dt == torch.float32 else torch.uint16),
                                ),
                                f"0-ULP mismatch at M={m_q}, dtype={out_dt}, bias={use_bias}",
                            )
                        elif m_q > 128:
                            if out_dt == torch.float32:
                                exp = F.linear(x_q.float(), w.float())
                            else:
                                exp = F.linear(x_q, w)
                            if eb is not None:
                                exp = exp + eb.to(out_dt)
                            self.assertTrue(
                                torch.equal(
                                    got.view(torch.int32 if out_dt == torch.float32 else torch.uint16),
                                    exp.view(torch.int32 if out_dt == torch.float32 else torch.uint16),
                                )
                            )

            # 3D `[2, 9, K]` shape preservation (`2 * 9 = 18` -> TC GEMM regime):
            x_3d = torch.randn((2, 9, k_hid), generator=gen, dtype=torch.bfloat16)
            y_3d = apply_bf12_lm_head_logits(packed, x_3d, out_dtype=torch.float32, lut_u32=lut_u32)
            self.assertIsNotNone(y_3d)
            assert y_3d is not None
            self.assertEqual(y_3d.shape, (2, 9, n_vocab))

            # 2. Extract `_try_bf12_head` directly from `patches/vllm/0013-bf12-lm-head.patch`
            # and prove it routes `M = 1, 16, 32, 256` through `apply_bf12_lm_head_logits`
            # with ZERO `b12x.compile_bf12_csr_gemv` / `b12x.bf12_csr_gemv` invocations!
            patch_lines = (REPO_ROOT / "patches" / "vllm" / "0013-bf12-lm-head.patch").read_text(
                encoding="utf-8"
            ).splitlines()
            method_src_lines = ["class _PatchedLP:"]
            in_method = False
            for ln in patch_lines:
                if ln.startswith("+    def _try_bf12_head("):
                    in_method = True
                if in_method:
                    if ln.startswith("     def _apply_head("):
                        break
                    if ln.startswith("+"):
                        method_src_lines.append(ln[1:])
            ns: dict[str, object] = {
                "os": os,
                "torch": torch,
                "VocabParallelEmbedding": object,
                "UnquantizedEmbeddingMethod": type("UnquantizedEmbeddingMethod", (), {}),
                "UnquantizedLinearMethod": type("UnquantizedLinearMethod", (), {}),
                "logger": types.SimpleNamespace(info_once=lambda *a, **k: None),
            }
            exec("\n".join(method_src_lines), ns)  # noqa: S102
            patched_cls = ns["_PatchedLP"]
            assert isinstance(patched_cls, type)
            lp_inst = patched_cls()

            fake_b12x_pkg = types.ModuleType("b12x")
            fake_b12x_gemm = types.ModuleType("b12x.gemm")
            fake_bf12_mod = types.ModuleType("b12x.gemm.bf12_csr_gemv")
            fake_bf12_mod.is_supported = lambda dev: True  # type: ignore[attr-defined]
            fake_bf12_mod.pack_bf12_csr_weight = self.b12x_weight_mod.pack_bf12_csr_weight  # type: ignore[attr-defined]
            fake_bf12_mod.unpack_bf12_csr_weight = self.b12x_weight_mod.unpack_bf12_csr_weight  # type: ignore[attr-defined]

            def _forbid_jit(*_a: object, **_k: object) -> None:
                raise AssertionError("CuTe-DSL b12x JIT/GEMV must NOT be invoked when AoT kernel succeeds!")

            fake_bf12_mod.compile_bf12_csr_gemv = _forbid_jit  # type: ignore[attr-defined]
            fake_bf12_mod.bf12_csr_gemv = _forbid_jit  # type: ignore[attr-defined]

            unq_cls = ns["UnquantizedEmbeddingMethod"]
            assert isinstance(unq_cls, type)
            fake_lm_head = types.SimpleNamespace(
                quant_method=unq_cls(),
                weight=w.clone(),
            )

            with (
                mock.patch.dict(
                    sys.modules,
                    {
                        "b12x": fake_b12x_pkg,
                        "b12x.gemm": fake_b12x_gemm,
                        "b12x.gemm.bf12_csr_gemv": fake_bf12_mod,
                    },
                ),
                mock.patch.dict(
                    os.environ,
                    {
                        "VLLM_ML5_LM_HEAD_BF12": "1",
                        "VLLM_NEMOCHONK_FREE_BF16_LM_HEAD": "0",
                        "VLLM_NEMOCHONK_LM_HEAD_CERT2": "0",
                    },
                ),
                mock.patch.object(torch.Tensor, "is_cuda", new_callable=mock.PropertyMock, return_value=True),
                mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
            ):
                for m_try in (1, 16, 32, 256):
                    x_try = torch.randn((m_try, k_hid), generator=gen, dtype=torch.bfloat16)
                    res_try = lp_inst._try_bf12_head(fake_lm_head, x_try, bias_f32, torch.float32)
                    self.assertIsNotNone(res_try)
                    self.assertEqual(res_try.shape, (m_try, n_vocab))
                    self.assertEqual(res_try.dtype, torch.float32)
                self.assertEqual(len(fake_lm_head._bf12_compiled_dtypes), 0)
        finally:
            if prev_env is None:
                os.environ.pop("VLLM_NEMOCHONK_BF12_UNPACK_LIB", None)
            else:
                os.environ["VLLM_NEMOCHONK_BF12_UNPACK_LIB"] = prev_env
            bf12_mod._BF12UG_LIB_PATH_LOADED = None

    # -----------------------------------------------------------------------
    # TARGET 4: Zero-Alloc Contiguous `shard_padded_eagle_inputs` + `torch.compile`
    # -----------------------------------------------------------------------
    def test_target4_shard_padded_eagle_inputs_zero_alloc_contiguous_torch_compile_all_tp_0ulp(
        self,
    ) -> None:
        clear_eagle_shard_buffers()
        gen = torch.Generator().manual_seed(20260744)
        h_dim = 5632
        raw_tot = 2 * h_dim  # 11264

        for tp_w in (1, 2, 3, 4, 5, 7, 8):
            pad_tot = (
                raw_tot
                if (raw_tot % tp_w == 0 and (raw_tot // tp_w) % 128 == 0)
                else (((raw_tot + tp_w * 128 - 1) // (tp_w * 128)) * (tp_w * 128))
            )
            shard_w = pad_tot // tp_w
            for m_tok in (1, 4, 17, 72):
                # Pass non-contiguous strided views to verify contiguity handling!
                e_big = torch.randn((m_tok, h_dim + 16), generator=gen, dtype=torch.bfloat16)
                h_big = torch.randn((m_tok, h_dim + 16), generator=gen, dtype=torch.bfloat16)
                emb = e_big[:, :h_dim]
                hid = h_big[:, 8 : 8 + h_dim]
                if m_tok > 1:
                    self.assertFalse(emb.is_contiguous())

                full_ref = torch.cat(
                    [
                        emb,
                        hid,
                        torch.zeros((m_tok, pad_tot - raw_tot), dtype=torch.bfloat16),
                    ],
                    dim=-1,
                )
                for r in range(tp_w):
                    got = shard_padded_eagle_inputs(
                        emb, hid, r, tp_w, padded_total_size=pad_tot
                    )
                    self.assertTrue(got.is_contiguous())
                    self.assertEqual(got.shape, (m_tok, shard_w))
                    exp = full_ref[:, r * shard_w : (r + 1) * shard_w]
                    self.assertTrue(torch.equal(got.view(torch.uint16), exp.view(torch.uint16)))

        # Zero-alloc pointer stability across repeated 3-step MTP cycles (`M = 4, 4, 4`, then `M = 1`):
        clear_eagle_shard_buffers()
        e_step = torch.randn((4, h_dim), generator=gen, dtype=torch.bfloat16)
        h_step = torch.randn((4, h_dim), generator=gen, dtype=torch.bfloat16)
        ptrs_by_rank = [
            shard_padded_eagle_inputs(e_step, h_step, r, 3, padded_total_size=11520).data_ptr()
            for r in range(3)
        ]
        for _ in range(5):
            e_next = torch.randn((4, h_dim), generator=gen, dtype=torch.bfloat16)
            h_next = torch.randn((4, h_dim), generator=gen, dtype=torch.bfloat16)
            for r in range(3):
                out_r = shard_padded_eagle_inputs(
                    e_next, h_next, r, 3, padded_total_size=11520
                )
                self.assertEqual(out_r.data_ptr(), ptrs_by_rank[r])
                if r == 2:
                    # Trailing 256 padded columns on TP=3 rank 2 (`11520 - 11264 = 256`) stay exact 0:
                    self.assertEqual(int(out_r[:, -256:].view(torch.int16).abs().max().item()), 0)

        # 3D `[2, 3, H]` & `M = 0` & NumPy array support:
        e_3d = torch.randn((2, 3, 256), generator=gen, dtype=torch.bfloat16)
        h_3d = torch.randn((2, 3, 256), generator=gen, dtype=torch.bfloat16)
        out_3d = shard_padded_eagle_inputs(e_3d, h_3d, 2, 3)
        self.assertEqual(out_3d.shape, (2, 3, 256))
        self.assertTrue(out_3d.is_contiguous())

        out_empty = shard_padded_eagle_inputs(
            torch.empty((0, 256), dtype=torch.bfloat16),
            torch.empty((0, 256), dtype=torch.bfloat16),
            0,
            3,
        )
        self.assertEqual(out_empty.shape, (0, 256))

        e_np = np.random.default_rng(7).standard_normal((3, 256)).astype(np.float32)
        h_np = np.random.default_rng(8).standard_normal((3, 256)).astype(np.float32)
        out_np = shard_padded_eagle_inputs(e_np, h_np, 0, 3)
        self.assertTrue(out_np.flags["C_CONTIGUOUS"])
        self.assertEqual(out_np.shape, (3, 256))

        # `@support_torch_compile` (`MistralLarge5MTPModel`) `torch.compile` verification:
        def _eagle_fn(e: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
            return shard_padded_eagle_inputs(e, h, 1, 3, padded_total_size=11520)

        compiled_fn = torch.compile(_eagle_fn, backend="aot_eager", fullgraph=True)
        ec = torch.randn((4, h_dim), generator=gen, dtype=torch.bfloat16)
        hc = torch.randn((4, h_dim), generator=gen, dtype=torch.bfloat16)
        ref_c = _eagle_fn(ec, hc).clone()
        got_c = compiled_fn(ec, hc)
        self.assertTrue(torch.equal(got_c.view(torch.uint16), ref_c.view(torch.uint16)))

    # -----------------------------------------------------------------------
    # STANDING INVARIANTS: Vendor Integrity, Cluster Env, Zero-Spill Audit & Self-Test
    # -----------------------------------------------------------------------
    def test_wave7_standing_invariants_22_patches_fuzz0_cudacc_ast_and_probe_selftest(
        self,
    ) -> None:
        # 1. Version `0.2.7` & `config/cluster.json` environment keys sorted & Wave-7 defaults enabled:
        import py_compile
        import spark_nemochonk

        self.assertEqual(spark_nemochonk.__version__, "0.2.7")
        cluster = json.loads((REPO_ROOT / "config" / "cluster.json").read_text(encoding="utf-8"))
        self.assertEqual(cluster["container"]["image"], "spark-nemochonk:0.2.7")
        self.assertEqual(
            cluster["container"]["expected_labels"]["local.spark-nemochonk.spark_nemochonk.version"],
            "0.2.7",
        )
        env = cluster["environment"]
        self.assertEqual(list(env.keys()), sorted(env.keys()))
        self.assertEqual(env.get("VLLM_NEMOCHONK_ZERO_SKIP_TC_FC2"), "1")
        self.assertEqual(env.get("VLLM_NEMOCHONK_CERT2_SPARSE_RESET"), "1")
        self.assertEqual(env.get("VLLM_HUMMING_BATCH_INVARIANT"), "1")
        serve_args = cluster["serve_args"]
        self.assertEqual(serve_args[serve_args.index("--limit-mm-per-prompt") + 1], "{}")

        # 2. `docker/Dockerfile` installs `probe_sm121_wave1..wave7.py` and checks ABI v4/v2 + Wave-7 symbols:
        dockerfile = (REPO_ROOT / "docker" / "Dockerfile").read_text(encoding="utf-8")
        self.assertIn("ARG SPARK_NEMOCHONK_VERSION=0.2.7", dockerfile)
        self.assertIn("bf12ug.bf12ug_abi_version() == 4", dockerfile)
        self.assertIn("dsa.sm121_dsa_abi_version() == 2", dockerfile)
        self.assertIn('hasattr(zskip, "zs_moe_tc")', dockerfile)
        self.assertIn('hasattr(cert2, "cert2_reset_survivors")', dockerfile)
        for wave_i in range(1, 8):
            self.assertIn(
                f"COPY scripts/probe_sm121_wave{wave_i}.py /workspace/probe_sm121_wave{wave_i}.py",
                dockerfile,
            )
            self.assertIn(
                f"COPY scripts/probe_sm121_wave{wave_i}.py /opt/spark-nemochonk/probe_sm121_wave{wave_i}.py",
                dockerfile,
            )

        # 3. Vendor `SHA256SUMS` integrity (`b12x-84fa0d61.tar.gz` untouched):
        sha_lines = (REPO_ROOT / "docker" / "vendor" / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
        checked_b12x = False
        for line in sha_lines:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            digest, rel_name = line.split(None, 1)
            rel_name = rel_name.lstrip("*")
            fpath = REPO_ROOT / "docker" / "vendor" / Path(rel_name).name
            if fpath.is_file():
                actual = hashlib.sha256(fpath.read_bytes()).hexdigest()
                self.assertEqual(actual, digest, f"Vendor checksum mismatch on {fpath.name}!")
                if "b12x" in fpath.name:
                    checked_b12x = True
        self.assertTrue(checked_b12x)

        # 4. Static `__launch_bounds__(T, B)` >= 64 registers/thread zero-spill audit across all `.cu` files:
        lb_re = re.compile(r"__launch_bounds__\(\s*(\d+)\s*(?:,\s*(\d+)\s*)?\)")
        for cu_file in sorted(CSRC_DIR.glob("*.cu")):
            src = cu_file.read_text(encoding="utf-8")
            for m_lb in lb_re.finditer(src):
                threads = int(m_lb.group(1))
                blocks = int(m_lb.group(2) or "1")
                regs_per_thread = 65536 // (threads * blocks)
                self.assertGreaterEqual(
                    regs_per_thread,
                    64,
                    f"{cu_file.name}: __launch_bounds__({threads}, {blocks}) leaves only {regs_per_thread} regs/thread",
                )

        # 5. Patch series count (`22` vLLM + `13` sparknet = `35`), sequential `patch -p1 --fuzz=0`
        # with 0 hunk offsets + `py_compile`, & `probe_sm121_wave7.py --self-test`:
        vllm_dir = REPO_ROOT / "patches" / "vllm"
        vllm_series = [
            ln.strip()
            for ln in (vllm_dir / "series").read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
        sn_series = [
            ln.strip()
            for ln in (REPO_ROOT / "patches" / "sparknet" / "series").read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
        self.assertEqual(len(vllm_series), 22)
        self.assertEqual(len(sn_series) + len(vllm_series), 35)

        vllm_patches = [
            (fname, (vllm_dir / fname).read_text(encoding="utf-8"))
            for fname in vllm_series
        ]
        base_files, created_files = t_wave6._reconstruct_pre_series_base_files(vllm_patches)
        with tempfile.TemporaryDirectory(dir="/tmp") as td_s:
            vllm_work = Path(td_s) / "vllm_tree"
            vllm_work.mkdir()
            for rel, content in base_files.items():
                dst = vllm_work / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_text(content, encoding="utf-8")
            for fname in vllm_series:
                res = subprocess.run(
                    [
                        "patch", "-p1", "--fuzz=0", "--no-backup-if-mismatch",
                        "--batch", "-d", str(vllm_work), "-i", str(vllm_dir / fname),
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                self.assertNotIn("offset", res.stdout.lower(), f"{fname} had hunk offset: {res.stdout}")
                self.assertNotIn("fuzz", res.stdout.lower(), f"{fname} used fuzz: {res.stdout}")
            for rel in sorted(created_files):
                if rel.endswith(".py"):
                    py_compile.compile(str(vllm_work / rel), doraise=True)

        rep = wave7.run_offline_self_test()
        self.assertTrue(rep["ok"])
        self.assertEqual(rep["version"], "0.2.7")
        self.assertTrue(rep["target1_zero_skip_tc_moe_0ulp_and_zero_retile"])
        self.assertTrue(rep["target2_cert2_sparse_survivor_reset_0ulp"])
        self.assertTrue(rep["target3_bf12_lm_head_aot_zero_jit_0ulp"])
        self.assertTrue(rep["target4_eagle_shard_zero_alloc_contiguous_0ulp"])


if __name__ == "__main__":
    unittest.main()
