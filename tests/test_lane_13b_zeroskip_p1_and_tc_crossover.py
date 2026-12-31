# SPDX-License-Identifier: Apache-2.0
"""Wave 13 — Lane 13B (`zskip` Feature v5 / ABI v3) `0-ULP` Verification Suite.

Proves strict bit-for-bit `0-ULP` correctness and architectural invariants for:
  1. Single-CTA Partition Loop (`P_GRID = 1`, `grid = rt * NT_PAIRS`) + zero-atomic
     register accumulators (`tot[4]` in `sparse_w2`, `tot[M][4]` in `fc2_shared`)
     across `part = 0 .. P - 1` (`-66.7%..-93.75%` `fc2` CTAs & `sums_buf` DRAM traffic,
     single-level `finish_sums_slots`, `zs_sum_floats(max_rt) = cap * K` `-93.75%` RAM).
  2. `12 KiB` `uint4 sx_bf16[MR][192]` BF16x8 SMEM in `fc1_shared` (`3 KiB` in
     `fc1_m1_direct`, `-50%` SMEM & `-50%` `ld.shared` bytes) with register BF16->FP32
     unpacking + `cudaFuncAttributePreferredSharedMemoryCarveout = 100` on all 4 SIMT
     kernels (`fc1_m1_direct`, `fc1_shared`, `sparse_w2`, `fc2_shared`).
  3. Default `VLLM_NEMOCHONK_ZERO_SKIP_ROWS = 16` (`M = 1..16` -> SIMT `P_GRID=1`,
     `M = 17..48` e.g. `sampled_c8` `M=24` & `sampled_c16` `M=48` -> `zs_moe_tc` `BM=16`
     2-stage `L2::evict_first` 1D TMA Tensor-Core) + exact pigeonhole `max_tiles =
     (rt <= E) ? rt : (E + (rt - E) / BM)` across `rt in {1, 10, 170, 240, 480, 512, 513, 20480}`.
  4. Backward-compatible `zs_abi_version() == 3` + `zs_p1_feature_version() == 5`.
"""

from __future__ import annotations

import contextlib
import ctypes
import dataclasses
import io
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

REPO_ROOT = Path(__file__).resolve().parents[1]
PKG_ROOT = REPO_ROOT / "packages" / "spark_nemochonk"
CSRC_DIR = PKG_ROOT / "spark_nemochonk" / "csrc"
SCRIPTS_DIR = REPO_ROOT / "scripts"
TESTS_DIR = REPO_ROOT / "tests"
for _p in (str(REPO_ROOT), str(PKG_ROOT), str(SCRIPTS_DIR), str(TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import example_site  # noqa: E402
import probe_sm121_wave9 as wave9  # noqa: E402
import spark_nemochonk.zero_skip as zs_mod  # noqa: E402
from spark_nemochonk_cli.config import (  # noqa: E402
    configuration as cluster_configuration,
    expected_environment,
)
import test_025_wave6_gemv_indexer_gdp_zeroskip as t_wave6  # noqa: E402
import test_lane_zeroskip_tma as t_zs_tma  # noqa: E402


ALL_9_SUPPORTED_N: tuple[tuple[int, int], ...] = (
    (7168, 16),
    (3584, 8),
    (2560, 5),
    (2048, 4),
    (1792, 4),
    (1536, 6),
    (1280, 5),
    (1024, 4),
    (768, 3),
)

_E2M1_LUT_F32 = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)


def _clamped_relu2_f32_ref(x_f32: np.ndarray, clamp_s: float) -> np.ndarray:
    """Exact IEEE-754 binary32 Mistral/Humming `bf16(bf16(s * tanhf(x / s))^2)` -> FP32."""
    u16 = t_zs_tma._clamped_relu2_bf16_u16_ref(x_f32, clamp_s)
    return t_zs_tma._bf16_u16_to_f32(u16)


def _reference_simt_zeroskip_fp32_and_bf16(
    *,
    ids: np.ndarray,
    a_bf16_u16: np.ndarray,
    w1_u8: np.ndarray,
    sf1_u8: np.ndarray,
    col_w_u8: np.ndarray,
    own_s_u8: np.ndarray,
    rw_f32: np.ndarray,
    topk: int,
    num_experts: int,
    n_dim: int,
    p_parts: int,
    n_valid: int,
    clamp_s: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Independent pure-NumPy IEEE-754 `.rn` reference for `first_shared` + `P_GRID=1` `sparse_w2`/`fc2_shared`."""
    k_dim = 1536
    kt1 = k_dim // 128
    nt1 = n_dim // 256
    g_groups = n_dim // 32
    gp = g_groups // p_parts
    np_cols = gp * 32
    rt = int(ids.shape[0])
    m_tokens = rt // topk
    n_valid_clamped = min(n_dim, max(0, int(n_valid)))

    if n_valid_clamped == 0:
        return (
            np.zeros((m_tokens, k_dim), dtype=np.float32),
            np.zeros((m_tokens, k_dim), dtype=np.uint16),
        )

    nt1_valid = (n_valid_clamped + 255) // 256
    n_fc1_cols = min(n_dim, nt1_valid * 256)
    a_f32 = t_zs_tma._bf16_u16_to_f32(a_bf16_u16)  # [M, 1536]
    w1_u32 = w1_u8.view(np.uint32)
    sf1_u32 = sf1_u8.view(np.uint32)

    w1_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    w2_cache: dict[int, np.ndarray] = {}

    def _decode_w1(eid: int) -> tuple[np.ndarray, np.ndarray]:
        cached = w1_cache.get(eid)
        if cached is not None:
            return cached
        # w1: [nt1, kt1, 4(v), 8(n8c), 8(r8), 4(cg), 4(k)] uint32
        w1_e = w1_u32[eid * nt1 * kt1 * 4096 : (eid + 1) * nt1 * kt1 * 4096].reshape(
            nt1, kt1, 4, 8, 8, 4, 4
        )[:nt1_valid]
        # sf1: [nt1, kt1, 8(n8c), 4(v), 8(r8)] uint32 (4 k-bytes per u32)
        sf_e = sf1_u32[eid * nt1 * kt1 * 256 : (eid + 1) * nt1 * kt1 * 256].reshape(
            nt1, kt1, 8, 4, 8
        )[:nt1_valid]
        shifts_j = (np.arange(8, dtype=np.uint32) * np.uint32(4)).reshape(1, 1, 1, 1, 1, 1, 1, 8)
        nibs = ((w1_e[..., None] >> shifts_j) & np.uint32(0xF)).astype(np.uint8)
        # Permute nibs to [nt1_valid, 8(n8c), 4(v), 8(r8), kt1, 4(k), 4(cg), 8(j)] -> [n_fc1_cols, kt1, 4(k), 4(cg), 8(j)]
        unscaled = _E2M1_LUT_F32[nibs.transpose(0, 3, 6, 4, 1, 2, 5, 7)].reshape(
            n_fc1_cols, kt1, 4, 4, 8
        )
        shifts_k = (np.arange(4, dtype=np.uint32) * np.uint32(8)).reshape(1, 1, 1, 1, 1, 4)
        sc_u8 = ((sf_e[..., None] >> shifts_k) & np.uint32(0xFF)).astype(np.uint32)
        # Permute sc_u8 to [nt1_valid, 8(n8c), 4(v), 8(r8), kt1, 4(k)] -> [n_fc1_cols, kt1, 4(k)]
        scales = (sc_u8.transpose(0, 2, 3, 4, 1, 5) << np.uint32(23)).view(np.float32).reshape(
            n_fc1_cols, kt1, 4
        )
        w1_cache[eid] = (unscaled, scales)
        return unscaled, scales

    def _decode_w2(eid: int) -> tuple[np.ndarray, np.ndarray]:
        cached = w2_cache.get(eid)
        if cached is not None:
            return cached  # type: ignore[return-value]
        col_e = col_w_u8[eid * n_dim * 768 : (eid + 1) * n_dim * 768].reshape(n_dim, 768)
        own_e = own_s_u8[eid * g_groups * k_dim : (eid + 1) * g_groups * k_dim].reshape(
            g_groups, k_dim
        )
        nibs = np.empty((n_dim, k_dim), dtype=np.uint8)
        nibs[:, 0::2] = col_e & np.uint8(0x0F)
        nibs[:, 1::2] = (col_e >> np.uint8(4)) & np.uint8(0x0F)
        unscaled_w2 = _E2M1_LUT_F32[nibs]  # [N, 1536] (exact powers/half-powers, fma == mul+add)
        scales_w2 = (np.repeat(own_e, 32, axis=0).astype(np.uint32) << np.uint32(23)).view(
            np.float32
        )  # [N, 1536]
        pair = (unscaled_w2, scales_w2)
        w2_cache[eid] = pair  # type: ignore[assignment]
        return pair

    route_tot = np.zeros((rt, k_dim), dtype=np.float32)

    for r in range(rt):
        eid = int(ids[r])
        if eid < 0 or eid >= num_experts:
            continue
        tok = r // topk
        x_row = a_f32[tok].reshape(kt1, 4, 4, 8)  # [kt1, 4(k), 4(cg), 8(j)]
        w1_unscaled, w1_scales = _decode_w1(eid)

        # Exact `first_shared` 4-lane `cg` accumulator + butterfly `(cg0 + cg1) + (cg2 + cg3)`:
        cg_acc = np.zeros((n_fc1_cols, 4), dtype=np.float32)
        for kt_i in range(kt1):
            for k_i in range(4):
                # 8-element FMA dot product per `cg in 0..3`:
                b_slice = w1_unscaled[:, kt_i, k_i]  # [n_fc1_cols, 4(cg), 8]
                x_slice = x_row[kt_i, k_i]           # [4(cg), 8]
                dot = (b_slice[:, :, 0] * x_slice[None, :, 0]).astype(np.float32)
                for j_i in range(1, 8):
                    # Exact E2M1 * BF16 has <= 10 mantissa bits so fmaf_rn == mul_rn + add_rn:
                    dot = np.float32(dot + np.float32(b_slice[:, :, j_i] * x_slice[None, :, j_i]))
                sc_slice = w1_scales[:, kt_i, k_i : k_i + 1]  # [n_fc1_cols, 1]
                cg_acc = np.float32(cg_acc + np.float32(sc_slice * dot))

        y01 = np.float32(cg_acc[:, 0] + cg_acc[:, 1])
        y23 = np.float32(cg_acc[:, 2] + cg_acc[:, 3])
        fc1_y = np.float32(y01 + y23)
        act_full = np.zeros((n_dim,), dtype=np.float32)
        act_full[:n_fc1_cols] = _clamped_relu2_f32_ref(fc1_y, clamp_s)

        # Exact `P_GRID = 1` partition loop (`part = 0 .. P - 1`) with static-quarter warp order:
        w2_unscaled, w2_scales = _decode_w2(eid)
        r_weight = np.float32(rw_f32[r])
        tot_r = np.zeros((k_dim,), dtype=np.float32)

        for part in range(p_parts):
            c0 = part * np_cols
            gp_valid = min(gp, max(0, (n_valid_clamped - c0) >> 5))
            if gp_valid <= 0:
                break
            part_act = act_full[c0 : c0 + gp_valid * 32]
            if not np.any(part_act != np.float32(0.0)):
                continue

            red_w = np.zeros((4, k_dim), dtype=np.float32)
            for w in range(4):
                # Warp `w` visits non-zero columns in `[g * 32 + w * 8 + bit]` order:
                for g_i in range(gp_valid):
                    base_c = c0 + g_i * 32 + w * 8
                    for bit in range(8):
                        col = base_c + bit
                        xv = act_full[col]
                        if xv != np.float32(0.0):
                            xs = np.float32(xv * w2_scales[col])
                            red_w[w] = np.float32(
                                red_w[w] + np.float32(w2_unscaled[col] * xs)
                            )

            p_sum = np.zeros((k_dim,), dtype=np.float32)
            for w in range(4):
                p_sum = np.float32(p_sum + red_w[w])
            tot_r = np.float32(tot_r + np.float32(p_sum * r_weight))

        route_tot[r] = tot_r

    tok_sum = np.zeros((m_tokens, k_dim), dtype=np.float32)
    for j in range(topk):
        for tok in range(m_tokens):
            tok_sum[tok] = np.float32(tok_sum[tok] + route_tot[tok * topk + j])
    tok_bf16 = t_zs_tma._f32_to_bf16_u16_rn_satfinite(tok_sum)
    return tok_sum, tok_bf16


class Lane13BZeroSkipP1AndTcCrossoverTests(unittest.TestCase):
    """Wave 13 — Lane 13B `0-ULP` unit & integration test suite."""

    _tmpdir: tempfile.TemporaryDirectory[str]
    build_dir: Path
    cxx: str
    zskip_sm121_so: Path
    zskip_plain_so: Path

    @classmethod
    def setUpClass(cls) -> None:
        cxx = shutil.which("clang++") or shutil.which("c++")
        if cxx is None:
            raise RuntimeError("clang++ / c++ compiler required")
        cls.cxx = cxx
        cls._tmpdir = tempfile.TemporaryDirectory(prefix="lane_13b_zskip_p1_", dir="/tmp")
        cls.build_dir = Path(cls._tmpdir.name)

        cls.zskip_sm121_so = cls.build_dir / "libzskip_v5_sm121.dylib"
        cls.zskip_plain_so = cls.build_dir / "libzskip_v5_plain.dylib"

        # 1. `-D__CUDACC__=1 -D__CUDA_ARCH__=1210 -ffp-contract=off -Wall -Wextra -Werror` build:
        subprocess.run(
            [
                cxx,
                "-x",
                "c++",
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-D__CUDACC__=1",
                "-D__CUDA_ARCH__=1210",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-shared",
                "-fPIC",
                str(CSRC_DIR / "zero_skip.cu"),
                "-o",
                str(cls.zskip_sm121_so),
            ],
            check=True,
        )

        # 2. Plain C++17 host build (without `-D__CUDACC__=1`):
        subprocess.run(
            [
                cxx,
                "-x",
                "c++",
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-shared",
                "-fPIC",
                str(CSRC_DIR / "zero_skip.cu"),
                "-o",
                str(cls.zskip_plain_so),
            ],
            check=True,
        )

        # 3. Full CUDA-runtime (`ZS_HAS_CUDA_RUNTIME == 1`, `Ops` chevron launches) AST typecheck:
        stub_dir = cls.build_dir / "cuda_stubs"
        t_wave6._write_cuda_stubs(stub_dir)
        t_wave6._typecheck_cudacc_file(
            cxx,
            CSRC_DIR / "zero_skip.cu",
            stub_dir,
            cls.build_dir / "devcheck_zero_skip_v5.cpp",
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def _bind_cdll(self, so_path: Path | None = None) -> ctypes.CDLL:
        lib = ctypes.CDLL(str(so_path or self.zskip_sm121_so))
        ptr, num, cf, csz = ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_size_t
        lib.zs_abi_version.restype, lib.zs_abi_version.argtypes = num, []
        lib.zs_p1_feature_version.restype, lib.zs_p1_feature_version.argtypes = num, []
        lib.zs_has_sm121_tma.restype, lib.zs_has_sm121_tma.argtypes = num, []
        lib.zs_supported_n.restype, lib.zs_supported_n.argtypes = num, [num]
        lib.zs_tc_pigeonhole_tiles.restype, lib.zs_tc_pigeonhole_tiles.argtypes = num, [
            num,
            num,
            num,
        ]
        lib.zs_bytes.restype, lib.zs_bytes.argtypes = csz, [num, num, num]
        lib.zs_slot_bytes.restype, lib.zs_slot_bytes.argtypes = csz, [num]
        lib.zs_sum_floats.restype, lib.zs_sum_floats.argtypes = csz, [num]
        lib.zs_tc_meta_inter_bytes.restype, lib.zs_tc_meta_inter_bytes.argtypes = csz, [
            num,
            num,
        ]
        lib.zs_tc_route_out_bytes.restype, lib.zs_tc_route_out_bytes.argtypes = csz, [num]
        lib.zs_build.restype, lib.zs_build.argtypes = num, [
            ptr,
            ptr,
            ptr,
            ptr,
            num,
            num,
            ptr,
        ]
        lib.zs_m1.restype, lib.zs_m1.argtypes = num, [
            ptr,
            num,
            ptr,
            ptr,
            ptr,
            ptr,
            ptr,
            ptr,
            ptr,
            ptr,
            ptr,
            num,
            num,
            num,
            num,
            num,
            cf,
            ptr,
        ]
        lib.zs_fc1.restype, lib.zs_fc1.argtypes = num, [
            ptr,
            num,
            ptr,
            ptr,
            ptr,
            ptr,
            ptr,
            num,
            num,
            num,
            num,
            num,
            ptr,
        ]
        lib.zs_fc1_act.restype, lib.zs_fc1_act.argtypes = num, [
            ptr,
            num,
            ptr,
            ptr,
            ptr,
            ptr,
            ptr,
            num,
            num,
            num,
            num,
            num,
            cf,
            ptr,
        ]
        lib.zs_run.restype, lib.zs_run.argtypes = num, [
            ptr,
            ptr,
            ptr,
            ptr,
            num,
            ptr,
            ptr,
            ptr,
            num,
            num,
            num,
            num,
            num,
            cf,
            ptr,
        ]
        lib.zs_fc2.restype, lib.zs_fc2.argtypes = num, [
            ptr,
            ptr,
            ptr,
            ptr,
            ptr,
            ptr,
            ptr,
            num,
            num,
            num,
            num,
            cf,
            ptr,
        ]
        lib.zs_fc2_preact.restype, lib.zs_fc2_preact.argtypes = num, [
            ptr,
            ptr,
            ptr,
            ptr,
            ptr,
            ptr,
            ptr,
            num,
            num,
            num,
            num,
            cf,
            ptr,
        ]
        lib.zs_moe_tc.restype, lib.zs_moe_tc.argtypes = num, [
            ptr,
            num,
            ptr,
            ptr,
            ptr,
            ptr,
            ptr,
            ptr,
            ptr,
            ptr,
            ptr,
            num,
            num,
            num,
            num,
            num,
            cf,
            num,
            num,
            ptr,
        ]
        lib.zs_host_set_f32_tap.restype, lib.zs_host_set_f32_tap.argtypes = None, [ptr]
        for int_fn in (
            "zs_host_last_kernel_launches",
            "zs_host_last_relu2_evals",
            "zs_host_last_tc_tiles",
            "zs_host_last_tc_max_tiles",
            "zs_host_last_fc2_ctas",
            "zs_host_last_tc_used_tma",
        ):
            fn = getattr(lib, int_fn)
            fn.restype, fn.argtypes = num, []
        for i64_fn in (
            "zs_host_last_fc2_skipped_parts",
            "zs_host_last_fc2_total_parts",
            "zs_host_last_tma_g2s_calls",
            "zs_host_last_tma_align_errors",
            "zs_host_last_mbar_parity_errors",
        ):
            fn = getattr(lib, i64_fn)
            fn.restype, fn.argtypes = ctypes.c_int64, []
        lib.zs_host_fc1_shared_smem_bytes.restype = csz
        lib.zs_host_fc1_shared_smem_bytes.argtypes = []
        lib.zs_host_fc1_m1_smem_bytes.restype = csz
        lib.zs_host_fc1_m1_smem_bytes.argtypes = []
        lib.zs_host_fc2_shared_smem_bytes.restype = csz
        lib.zs_host_fc2_shared_smem_bytes.argtypes = [num]
        return lib

    @staticmethod
    def _aligned_u8(nbytes: int, align: int = 256) -> torch.Tensor:
        raw = torch.zeros((nbytes + align + 32,), dtype=torch.uint8)
        mis = int(raw.data_ptr()) % align
        base = (align - mis) % align
        return raw[base : base + nbytes]

    # -----------------------------------------------------------------------
    # 1. Backward-Compatible ABI v3 + Feature v5, `12 KiB` BF16 SMEM,
    #    `Carveout = 100` on All 4 SIMT Kernels, & `P_GRID = 1` Zero-Atomic AST
    # -----------------------------------------------------------------------
    def test_01_abi_feature_v5_smem_budgets_carveout100_and_zero_atomic_p1_ast(self) -> None:
        for so_path in (self.zskip_sm121_so, self.zskip_plain_so):
            lib = self._bind_cdll(so_path)
            # Backward compatibility with probe_sm121_wave{1..12}.py:
            self.assertEqual(int(lib.zs_abi_version()), 3)
            self.assertEqual(int(lib.zs_p1_feature_version()), 5)
            self.assertEqual(int(lib.zs_has_sm121_tma()), 1)

            # `zs_sum_floats(max_rt)` back to `cap * K` (-93.75% scratch RAM & L2 footprint vs `cap * 16 * K`):
            self.assertEqual(int(lib.zs_sum_floats(512)), 512 * 1536)
            self.assertEqual(int(lib.zs_sum_floats(2048)), 2048 * 1536)
            self.assertEqual(int(lib.zs_sum_floats(0)), 2048 * 1536)

            # `12 KiB` BF16x8 SMEM in `fc1_shared` (-50% vs 24 KiB), `3 KiB` in `fc1_m1_direct`,
            # and `32 KiB` (`0` extra SMEM bytes!) in `fc2_shared` across all 9 `N` widths:
            self.assertEqual(int(lib.zs_host_fc1_shared_smem_bytes()), 12 * 1024)
            self.assertEqual(int(lib.zs_host_fc1_m1_smem_bytes()), 3 * 1024)
            for n_dim, _ in ALL_9_SUPPORTED_N:
                self.assertEqual(int(lib.zs_supported_n(n_dim)), 1)
                self.assertEqual(int(lib.zs_host_fc2_shared_smem_bytes(n_dim)), 32 * 1024)

        # Verify every `__launch_bounds__` across `csrc/*.cu` leaves `>= 64` regs/thread:
        checked_lb = wave9.audit_all_csrc_launch_bounds_64regs(CSRC_DIR)
        self.assertGreaterEqual(checked_lb, 15)

        cu_src = (CSRC_DIR / "zero_skip.cu").read_text(encoding="utf-8")

        # Verify `P_GRID = 1` single-CTA grid (`rt * NT_PAIRS`, never `rt * NT_PAIRS * P`)
        # and zero `atomicAdd`s anywhere in `sparse_w2`, `second_shared`, `fc2_shared`, or `finish_sums_slots`:
        self.assertNotIn("rt * NT_PAIRS * P", cu_src)
        self.assertIn("fc2_shared<N, 4, 8, P, PREACT><<<rt * NT_PAIRS, 128, 0, st>>>", cu_src)
        self.assertIn("const int B = rt * NT_PAIRS;", cu_src)

        m_finish = re.search(r"void finish_sums_slots\([\s\S]*?\n\}\n", cu_src)
        self.assertIsNotNone(m_finish)
        assert m_finish is not None
        self.assertNotIn("atomicAdd", m_finish.group(0))

        m_sparse = re.search(r"void sparse_w2\([\s\S]*?\n\}\n", cu_src)
        self.assertIsNotNone(m_sparse)
        assert m_sparse is not None
        sparse_body = m_sparse.group(0)
        self.assertNotIn("atomicAdd", sparse_body)
        self.assertIn("for (int part = 0; part < P; ++part)", sparse_body)
        self.assertIn("if (__ballot_sync(~0u, g_mask != 0u) == 0u) continue;", sparse_body)
        self.assertIn("if (part > 0)", sparse_body)

        m_fc2 = re.search(
            r"void second_shared\([\s\S]*?void fc2_shared\([\s\S]*?\n\}\n",
            cu_src,
        )
        self.assertIsNotNone(m_fc2)
        assert m_fc2 is not None
        fc2_body = m_fc2.group(0)
        self.assertNotIn("atomicAdd", fc2_body)
        self.assertIn("for (int part = 0; part < P; ++part)", fc2_body)
        self.assertIn("if (__ballot_sync(~0u, g_mask != 0u) == 0u) continue;", fc2_body)
        self.assertIn("if (part > 0)", fc2_body)

        # Verify `uint4 sx_bf16` in `fc1_shared` & `fc1_m1_direct` and `Carveout = 100` on all 4 SIMT kernels:
        self.assertIn("uint4 sx_bf16[MR][(K / P) / 8];", cu_src)
        self.assertIn("uint4 sx_bf16[1][(K / P) / 8];", cu_src)

        m_carveout = re.search(r"static void ensure_shared_smem_carveout\(\)\s*\{[\s\S]*?\n    \}", cu_src)
        self.assertIsNotNone(m_carveout)
        assert m_carveout is not None
        carveout_body = m_carveout.group(0)
        for simt_kern in (
            "fc1_m1_direct<N, int32_t, 1, 2, true>",
            "fc1_m1_direct<N, int64_t, 1, 2, true>",
            "fc1_shared<N, 1, 2, false>",
            "fc1_shared<N, 1, 2, true>",
            "sparse_w2<N, int32_t, 4, 8, P, false>",
            "sparse_w2<N, int32_t, 4, 8, P, true>",
            "sparse_w2<N, int64_t, 4, 8, P, false>",
            "sparse_w2<N, int64_t, 4, 8, P, true>",
            "fc2_shared<N, 4, 8, P, false>",
            "fc2_shared<N, 4, 8, P, true>",
        ):
            self.assertIn(simt_kern, carveout_body)

    # -----------------------------------------------------------------------
    # 2. `0-ULP` FP32 & BF16 Parity Across ALL 9 Supported `N` Widths (`7168..768`)
    #    vs Independent IEEE-754 `.rn` Reference
    # -----------------------------------------------------------------------
    def test_02_zero_ulp_across_all_9_n_widths_7168_to_768_and_all_simt_entrypoints(self) -> None:
        lib = self._bind_cdll()
        k_dim = 1536
        e_cnt = 6
        topk = 4
        clamp_s = 12.0

        for idx, (n_dim, p_parts) in enumerate(ALL_9_SUPPORTED_N):
            rng = np.random.default_rng(20261300 + idx * 131)
            nt1 = n_dim // 256
            kt1 = k_dim // 128

            w1_u8 = rng.integers(0, 256, size=(e_cnt * nt1 * kt1 * 16384,), dtype=np.uint8)
            # Zero out selected 32-col groups so `P_GRID=1` skips whole partitions (`g_mask == 0`)
            # as well as sparse columns inside active partitions (`NP <= 512` == 2 `nt` tiles):
            w1_shaped = w1_u8.reshape(e_cnt, nt1, kt1, 4, 8, 32 * 16)
            n_zero_nt = 2 if (n_dim // p_parts) > 256 else 1
            w1_shaped[:, :n_zero_nt, :, :, :, :] = 0

            sf1_u8 = rng.integers(123, 130, size=(e_cnt * nt1 * kt1 * 1024,), dtype=np.uint8)
            w2_raw = rng.integers(0, 256, size=(int(lib.zs_bytes(e_cnt, 0, n_dim)),), dtype=np.uint8)
            sfb_raw = rng.integers(123, 130, size=(int(lib.zs_bytes(e_cnt, 1, n_dim)),), dtype=np.uint8)
            col_w = np.empty_like(w2_raw)
            own_s = np.empty_like(sfb_raw)
            self.assertEqual(
                int(
                    lib.zs_build(
                        w2_raw.ctypes.data,
                        sfb_raw.ctypes.data,
                        col_w.ctypes.data,
                        own_s.ctypes.data,
                        e_cnt,
                        n_dim,
                        0,
                    )
                ),
                0,
            )

            m_tokens = 3
            rt = m_tokens * topk
            a_f32 = (rng.standard_normal((m_tokens, k_dim)) * 0.65).astype(np.float32)
            a_bf16 = t_zs_tma._f32_to_bf16_u16_rn_satfinite(a_f32)
            # Use heavy collisions across `e_cnt = 6` experts so `fc2_shared` hits `Slot.n in {1, 2, 3}`:
            ids_i32 = rng.integers(0, e_cnt, size=(rt,), dtype=np.int32)
            rw_f32 = rng.uniform(0.05, 0.40, size=(rt,)).astype(np.float32)

            ref_f32, ref_bf16 = _reference_simt_zeroskip_fp32_and_bf16(
                ids=ids_i32,
                a_bf16_u16=a_bf16,
                w1_u8=w1_u8,
                sf1_u8=sf1_u8,
                col_w_u8=col_w,
                own_s_u8=own_s,
                rw_f32=rw_f32,
                topk=topk,
                num_experts=e_cnt,
                n_dim=n_dim,
                p_parts=p_parts,
                n_valid=n_dim,
                clamp_s=clamp_s,
            )

            slots_buf = np.zeros(int(lib.zs_slot_bytes(rt)), dtype=np.uint8)
            sums_buf = np.zeros(int(lib.zs_sum_floats(rt)), dtype=np.float32)
            self.assertEqual(sums_buf.size, rt * k_dim)
            inter_raw = np.empty(rt * n_dim, dtype=np.float32)
            inter_act = np.empty(rt * n_dim, dtype=np.float32)

            # Path A: `zs_fc1` + `zs_run` (`sparse_w2<PREACT=false>`)
            tap_run = np.empty((m_tokens, k_dim), dtype=np.float32)
            out_run = np.empty((m_tokens, k_dim), dtype=np.uint16)
            lib.zs_host_set_f32_tap(tap_run.ctypes.data)
            self.assertEqual(
                int(
                    lib.zs_fc1(
                        ids_i32.ctypes.data,
                        0,
                        slots_buf.ctypes.data,
                        a_bf16.ctypes.data,
                        w1_u8.ctypes.data,
                        sf1_u8.ctypes.data,
                        inter_raw.ctypes.data,
                        rt,
                        topk,
                        e_cnt,
                        n_dim,
                        n_dim,
                        0,
                    )
                ),
                0,
            )
            self.assertEqual(
                int(
                    lib.zs_run(
                        inter_raw.ctypes.data,
                        col_w.ctypes.data,
                        own_s.ctypes.data,
                        ids_i32.ctypes.data,
                        0,
                        rw_f32.ctypes.data,
                        sums_buf.ctypes.data,
                        out_run.ctypes.data,
                        rt,
                        topk,
                        e_cnt,
                        n_dim,
                        n_dim,
                        clamp_s,
                        0,
                    )
                ),
                0,
            )
            self.assertEqual(int(lib.zs_host_last_fc2_ctas()), rt * 3)
            self.assertGreater(int(lib.zs_host_last_fc2_skipped_parts()), 0)
            self.assertTrue(np.all(sums_buf.view(np.uint32) == 0))

            # Path B: `zs_fc1` + `zs_fc2` (`fc2_shared<PREACT=false>`)
            tap_fc2 = np.empty((m_tokens, k_dim), dtype=np.float32)
            out_fc2 = np.empty((m_tokens, k_dim), dtype=np.uint16)
            lib.zs_host_set_f32_tap(tap_fc2.ctypes.data)
            self.assertEqual(
                int(
                    lib.zs_fc2(
                        slots_buf.ctypes.data,
                        inter_raw.ctypes.data,
                        col_w.ctypes.data,
                        own_s.ctypes.data,
                        rw_f32.ctypes.data,
                        sums_buf.ctypes.data,
                        out_fc2.ctypes.data,
                        rt,
                        topk,
                        n_dim,
                        n_dim,
                        clamp_s,
                        0,
                    )
                ),
                0,
            )
            self.assertEqual(int(lib.zs_host_last_fc2_ctas()), rt * 3)
            self.assertTrue(np.all(sums_buf.view(np.uint32) == 0))

            # Path C: `zs_fc1_act` + `zs_fc2_preact` (`fc1_shared<true>` + `fc2_shared<true>`)
            tap_pre = np.empty((m_tokens, k_dim), dtype=np.float32)
            out_pre = np.empty((m_tokens, k_dim), dtype=np.uint16)
            lib.zs_host_set_f32_tap(tap_pre.ctypes.data)
            self.assertEqual(
                int(
                    lib.zs_fc1_act(
                        ids_i32.ctypes.data,
                        0,
                        slots_buf.ctypes.data,
                        a_bf16.ctypes.data,
                        w1_u8.ctypes.data,
                        sf1_u8.ctypes.data,
                        inter_act.ctypes.data,
                        rt,
                        topk,
                        e_cnt,
                        n_dim,
                        n_dim,
                        clamp_s,
                        0,
                    )
                ),
                0,
            )
            self.assertEqual(
                int(
                    lib.zs_fc2_preact(
                        slots_buf.ctypes.data,
                        inter_act.ctypes.data,
                        col_w.ctypes.data,
                        own_s.ctypes.data,
                        rw_f32.ctypes.data,
                        sums_buf.ctypes.data,
                        out_pre.ctypes.data,
                        rt,
                        topk,
                        n_dim,
                        n_dim,
                        clamp_s,
                        0,
                    )
                ),
                0,
            )
            self.assertEqual(int(lib.zs_host_last_fc2_ctas()), rt * 3)
            self.assertTrue(np.all(sums_buf.view(np.uint32) == 0))

            # Path D: Per-token `M = 1` `zs_m1` (`fc1_m1_direct` + `sparse_w2<PREACT=true>`)
            tap_m1_all = np.empty((m_tokens, k_dim), dtype=np.float32)
            out_m1_all = np.empty((m_tokens, k_dim), dtype=np.uint16)
            inter_m1 = np.empty(topk * n_dim, dtype=np.float32)
            for tok in range(m_tokens):
                ids_1 = np.ascontiguousarray(ids_i32[tok * topk : (tok + 1) * topk])
                rw_1 = np.ascontiguousarray(rw_f32[tok * topk : (tok + 1) * topk])
                a_1 = np.ascontiguousarray(a_bf16[tok : tok + 1])
                lib.zs_host_set_f32_tap(tap_m1_all[tok : tok + 1].ctypes.data)
                self.assertEqual(
                    int(
                        lib.zs_m1(
                            ids_1.ctypes.data,
                            0,
                            a_1.ctypes.data,
                            w1_u8.ctypes.data,
                            sf1_u8.ctypes.data,
                            inter_m1.ctypes.data,
                            col_w.ctypes.data,
                            own_s.ctypes.data,
                            rw_1.ctypes.data,
                            sums_buf.ctypes.data,
                            out_m1_all[tok : tok + 1].ctypes.data,
                            topk,
                            topk,
                            e_cnt,
                            n_dim,
                            n_dim,
                            clamp_s,
                            0,
                        )
                    ),
                    0,
                )
                self.assertEqual(int(lib.zs_host_last_fc2_ctas()), topk * 3)
            lib.zs_host_set_f32_tap(0)

            for arm_name, tap_arm, out_arm in (
                ("zs_run", tap_run, out_run),
                ("zs_fc2", tap_fc2, out_fc2),
                ("zs_fc2_preact", tap_pre, out_pre),
                ("zs_m1", tap_m1_all, out_m1_all),
            ):
                np.testing.assert_array_equal(
                    tap_arm.view(np.uint32),
                    ref_f32.view(np.uint32),
                    err_msg=f"0-ULP FP32 mismatch on {arm_name} at N={n_dim} (P={p_parts})",
                )
                np.testing.assert_array_equal(
                    out_arm,
                    ref_bf16,
                    err_msg=f"0-ULP BF16 mismatch on {arm_name} at N={n_dim} (P={p_parts})",
                )

    # -----------------------------------------------------------------------
    # 3. `M = 1` vs `M in {2, 3, 4, 12, 16}` Batch Invariance Under All-Zero
    #    Partitions (`g_mask == 0`), Trimmed Shards (`n_valid < N`), & Invalid IDs
    # -----------------------------------------------------------------------
    def test_03_batch_invariance_m1_vs_m2_3_4_12_16_zero_parts_trimmed_and_invalid_ids(
        self,
    ) -> None:
        lib = self._bind_cdll()
        k_dim = 1536
        topk = 10
        e_cnt = 12  # guarantees heavy multi-row slot sharing `Slot.n in {1, 2, 3, 4}` across M=2..16!
        m_max = 16
        clamp_s = 16.0

        shard_cases = [
            # (n_dim, p_parts, n_valid)
            (7168, 16, 7168),  # TP=1 full 16-partition MoE
            (2560, 5, 2048),   # TP=3 uneven water-filled trimmed light shard (`part=4` gp_valid == 0!)
            (1792, 4, 1344),   # Trimmed shard where `part=2` is partially valid (`gp_valid = 14 -> 14`, `part=3` `gp_valid = 0`)
            (768, 3, 512),     # TP=8 trimmed shard
        ]

        for c_idx, (n_dim, p_parts, n_valid) in enumerate(shard_cases):
            rng = np.random.default_rng(20261400 + c_idx * 211)
            nt1 = n_dim // 256
            kt1 = k_dim // 128
            gp = (n_dim // 32) // p_parts

            w1_u8 = rng.integers(0, 256, size=(e_cnt * nt1 * kt1 * 16384,), dtype=np.uint8)
            # Zero out entire partitions of `w1` (e.g. `part = 0` and `part = 2`) for half the experts,
            # and zero out ALL partitions of expert `e = 0` (`100%` `g_mask == 0` across all `P` parts!):
            w1_layout = w1_u8.reshape(e_cnt, nt1, kt1, 4, 8, 8, 4, 16)
            w1_layout[0] = 0  # expert 0: 100% zero across all P partitions!
            for part_zero in range(0, p_parts, 2):
                g_start = part_zero * gp
                g_end = min(n_dim // 32, (part_zero + 1) * gp)
                for g_i in range(g_start, g_end):
                    nt_i = g_i // 8
                    n8c_i = g_i % 8
                    w1_layout[1::2, nt_i, :, :, n8c_i, :, :, :] = 0

            sf1_u8 = rng.integers(122, 130, size=(e_cnt * nt1 * kt1 * 1024,), dtype=np.uint8)
            w2_raw = rng.integers(0, 256, size=(int(lib.zs_bytes(e_cnt, 0, n_dim)),), dtype=np.uint8)
            sfb_raw = rng.integers(122, 130, size=(int(lib.zs_bytes(e_cnt, 1, n_dim)),), dtype=np.uint8)
            col_w = np.empty_like(w2_raw)
            own_s = np.empty_like(sfb_raw)
            self.assertEqual(
                int(
                    lib.zs_build(
                        w2_raw.ctypes.data,
                        sfb_raw.ctypes.data,
                        col_w.ctypes.data,
                        own_s.ctypes.data,
                        e_cnt,
                        n_dim,
                        0,
                    )
                ),
                0,
            )

            a_f32 = (rng.standard_normal((m_max, k_dim)) * 0.55).astype(np.float32)
            a_bf16 = t_zs_tma._f32_to_bf16_u16_rn_satfinite(a_f32)
            ids_all = np.empty((m_max, topk), dtype=np.int32)
            for row in range(m_max):
                ids_all[row] = rng.choice(e_cnt, size=topk, replace=False).astype(np.int32)
                # Ensure expert 0 (all-zero across all P partitions) is exercised frequently:
                ids_all[row, row % topk] = 0
            # Inject negative and out-of-range expert IDs across multiple rows:
            ids_all[0, 3] = -1
            ids_all[1, 7] = e_cnt + 19
            ids_all[2, :] = -5  # token 2 has ALL invalid expert IDs -> exact +0.0f!
            ids_all[11, 0] = -99
            ids_all[15, 9] = e_cnt
            rw_all = rng.uniform(0.05, 0.30, size=(m_max, topk)).astype(np.float32)

            slots_buf = np.zeros(int(lib.zs_slot_bytes(m_max * topk)), dtype=np.uint8)
            sums_buf = np.zeros(int(lib.zs_sum_floats(m_max * topk)), dtype=np.float32)
            inter_m1 = np.empty(topk * n_dim, dtype=np.float32)

            # Ground-truth single-token `M = 1` (`zs_m1`, testing both int32 and int64 IDs):
            m1_f32 = np.empty((m_max, k_dim), dtype=np.float32)
            m1_bf16 = np.empty((m_max, k_dim), dtype=np.uint16)
            for row in range(m_max):
                use_i64 = (row & 1) == 1
                ids_1 = (
                    np.ascontiguousarray(ids_all[row].astype(np.int64))
                    if use_i64
                    else np.ascontiguousarray(ids_all[row])
                )
                rw_1 = np.ascontiguousarray(rw_all[row])
                a_1 = np.ascontiguousarray(a_bf16[row : row + 1])
                lib.zs_host_set_f32_tap(m1_f32[row : row + 1].ctypes.data)
                self.assertEqual(
                    int(
                        lib.zs_m1(
                            ids_1.ctypes.data,
                            1 if use_i64 else 0,
                            a_1.ctypes.data,
                            w1_u8.ctypes.data,
                            sf1_u8.ctypes.data,
                            inter_m1.ctypes.data,
                            col_w.ctypes.data,
                            own_s.ctypes.data,
                            rw_1.ctypes.data,
                            sums_buf.ctypes.data,
                            m1_bf16[row : row + 1].ctypes.data,
                            topk,
                            topk,
                            e_cnt,
                            n_dim,
                            n_valid,
                            clamp_s,
                            0,
                        )
                    ),
                    0,
                )
            self.assertTrue(np.all(m1_f32[2].view(np.uint32) == 0))
            self.assertTrue(np.all(m1_bf16[2] == 0))

            # Compare `M in {2, 3, 4, 12, 16}` (`fc1_shared + fc2_shared`) vs `M = 1` (`zs_m1`):
            for m_batch in (2, 3, 4, 12, 16):
                rt = m_batch * topk
                use_i64 = m_batch in (3, 12)
                ids_m = (
                    np.ascontiguousarray(ids_all[:m_batch].reshape(-1).astype(np.int64))
                    if use_i64
                    else np.ascontiguousarray(ids_all[:m_batch].reshape(-1))
                )
                rw_m = np.ascontiguousarray(rw_all[:m_batch].reshape(-1))
                a_m = np.ascontiguousarray(a_bf16[:m_batch])
                inter_m = np.empty(rt * n_dim, dtype=np.float32)
                tap_m = np.empty((m_batch, k_dim), dtype=np.float32)
                out_m = np.empty((m_batch, k_dim), dtype=np.uint16)

                lib.zs_host_set_f32_tap(tap_m.ctypes.data)
                self.assertEqual(
                    int(
                        lib.zs_fc1_act(
                            ids_m.ctypes.data,
                            1 if use_i64 else 0,
                            slots_buf.ctypes.data,
                            a_m.ctypes.data,
                            w1_u8.ctypes.data,
                            sf1_u8.ctypes.data,
                            inter_m.ctypes.data,
                            rt,
                            topk,
                            e_cnt,
                            n_dim,
                            n_valid,
                            clamp_s,
                            0,
                        )
                    ),
                    0,
                )
                self.assertEqual(
                    int(
                        lib.zs_fc2_preact(
                            slots_buf.ctypes.data,
                            inter_m.ctypes.data,
                            col_w.ctypes.data,
                            own_s.ctypes.data,
                            rw_m.ctypes.data,
                            sums_buf.ctypes.data,
                            out_m.ctypes.data,
                            rt,
                            topk,
                            n_dim,
                            n_valid,
                            clamp_s,
                            0,
                        )
                    ),
                    0,
                )
                self.assertEqual(int(lib.zs_host_last_fc2_ctas()), rt * 3)
                self.assertGreater(int(lib.zs_host_last_fc2_skipped_parts()), 0)
                self.assertTrue(np.all(sums_buf.view(np.uint32) == 0))

                np.testing.assert_array_equal(
                    tap_m.view(np.uint32),
                    m1_f32[:m_batch].view(np.uint32),
                    err_msg=f"0-ULP FP32 batch invariance drift at N={n_dim}, n_valid={n_valid}, M={m_batch}",
                )
                np.testing.assert_array_equal(
                    out_m,
                    m1_bf16[:m_batch],
                    err_msg=f"0-ULP BF16 batch invariance drift at N={n_dim}, n_valid={n_valid}, M={m_batch}",
                )

            lib.zs_host_set_f32_tap(0)

    # -----------------------------------------------------------------------
    # 4. Exact Pigeonhole `max_tiles` Bound Across `rt in {1, 10, 170, 240,
    #    480, 512, 513, 20480}` + Adversarial Worst-Case Supremum Execution
    # -----------------------------------------------------------------------
    def test_04_exact_pigeonhole_max_tiles_edge_cases_and_worst_case_execution(self) -> None:
        lib = self._bind_cdll()

        # Exact pigeonhole formula at `E = 512`: `(rt <= E) ? rt : (E + (rt - E) // BM)`
        expected_e512_bm16 = {
            1: 1,
            10: 10,
            170: 170,    # M=17, topk=10: -67.5% vs legacy 523
            240: 240,    # M=24, topk=10: -54.5% vs legacy 527
            480: 480,    # M=48, topk=10: vs legacy 542
            512: 512,    # rt == E boundary
            513: 512,    # rt == E + 1 -> 512 + 1 // 16 == 512!
            527: 512,    # rt == E + 15 -> still 512!
            528: 513,    # rt == E + 16 -> 511 experts x 1 + 1 expert x 17 -> 513 tiles!
            20480: 1760, # M=2048, topk=10: 512 + (20480 - 512) // 16 == 1760 (vs legacy 1792)
        }
        for rt, exp_tiles in expected_e512_bm16.items():
            got = int(lib.zs_tc_pigeonhole_tiles(rt, 512, 16))
            self.assertEqual(got, exp_tiles, f"BM=16 E=512 rt={rt}: got {got} != {exp_tiles}")

        expected_e512_bm64 = {
            1: 1,
            10: 10,
            170: 170,
            240: 240,
            480: 480,
            512: 512,
            513: 512,
            575: 512,
            576: 513,    # 511 experts x 1 + 1 expert x 65 -> 513 tiles!
            20480: 824,  # 512 + (20480 - 512) // 64 == 824 (vs legacy 832)
        }
        for rt, exp_tiles in expected_e512_bm64.items():
            got = int(lib.zs_tc_pigeonhole_tiles(rt, 512, 64))
            self.assertEqual(got, exp_tiles, f"BM=64 E=512 rt={rt}: got {got} != {exp_tiles}")

        # Verify `-67.5%` (`rt = 170`) and `-54.5%` (`rt = 240`) CTA savings vs `(rt + 15)//16 + 512`:
        legacy_170 = (170 + 15) // 16 + 512  # 523
        legacy_240 = (240 + 15) // 16 + 512  # 527
        self.assertAlmostEqual((legacy_170 - 170) / legacy_170, 0.675, places=3)
        self.assertAlmostEqual((legacy_240 - 240) / legacy_240, 0.545, places=3)

        # Constructive adversarial worst-case execution on `zs_moe_tc`:
        # Place 1 route on each of `min(rt, E)` experts and all remaining `max(0, rt - E)` routes
        # on expert 0 so `total_tiles` hits 100% of the theoretical pigeonhole supremum!
        k_dim, n_dim, e_cnt, topk = 1536, 768, 16, 2
        clamp_s = 16.0
        gen = torch.Generator().manual_seed(20261500)
        w1 = self._aligned_u8(e_cnt * (n_dim // 256) * (k_dim // 128) * 16384)
        w1.copy_(torch.randint(0, 256, (int(w1.numel()),), generator=gen, dtype=torch.uint8))
        sf1 = self._aligned_u8(e_cnt * (n_dim // 256) * (k_dim // 128) * 1024)
        sf1.copy_(torch.randint(123, 130, (int(sf1.numel()),), generator=gen, dtype=torch.uint8))
        w2_raw = torch.randint(0, 256, (int(lib.zs_bytes(e_cnt, 0, n_dim)),), generator=gen, dtype=torch.uint8)
        sfb_raw = torch.randint(123, 130, (int(lib.zs_bytes(e_cnt, 1, n_dim)),), generator=gen, dtype=torch.uint8)
        col_w = self._aligned_u8(int(w2_raw.numel()))
        own_s = self._aligned_u8(int(sfb_raw.numel()))
        self.assertEqual(
            int(lib.zs_build(w2_raw.data_ptr(), sfb_raw.data_ptr(), col_w.data_ptr(), own_s.data_ptr(), e_cnt, n_dim, 0)),
            0,
        )

        # Test `m_tokens` values spanning `rt < E`, `rt == E`, `rt == E + 2`, `rt == E + 16` (`BM=16` jump!):
        for m_tokens in (1, 5, 8, 9, 16, 25):
            rt = m_tokens * topk
            # Worst-case pigeonhole route assignment:
            ids_list = [i if i < e_cnt else 0 for i in range(rt)]
            ids_t = torch.tensor(ids_list, dtype=torch.int32)
            rw_t = torch.rand((rt,), generator=gen, dtype=torch.float32) * 0.3 + 0.05
            a_buf = self._aligned_u8(m_tokens * k_dim * 2)
            a_t = a_buf.view(torch.bfloat16).reshape(m_tokens, k_dim)
            a_t.copy_((torch.randn((m_tokens, k_dim), generator=gen) * 0.5).to(torch.bfloat16))

            meta_ws = self._aligned_u8(int(lib.zs_tc_meta_inter_bytes(rt, n_dim)))
            route_ws = self._aligned_u8(int(lib.zs_tc_route_out_bytes(rt)))
            out_tc = torch.empty((m_tokens, k_dim), dtype=torch.bfloat16)
            tap_tc = torch.empty((m_tokens, k_dim), dtype=torch.float32)

            lib.zs_host_set_f32_tap(tap_tc.data_ptr())
            self.assertEqual(
                int(
                    lib.zs_moe_tc(
                        ids_t.data_ptr(),
                        0,
                        a_t.data_ptr(),
                        w1.data_ptr(),
                        sf1.data_ptr(),
                        col_w.data_ptr(),
                        own_s.data_ptr(),
                        rw_t.data_ptr(),
                        meta_ws.data_ptr(),
                        route_ws.data_ptr(),
                        out_tc.data_ptr(),
                        rt,
                        topk,
                        e_cnt,
                        n_dim,
                        n_dim,
                        clamp_s,
                        0,
                        16,
                        0,
                    )
                ),
                0,
            )
            lib.zs_host_set_f32_tap(0)

            actual_tiles = int(lib.zs_host_last_tc_tiles())
            bound_tiles = int(lib.zs_host_last_tc_max_tiles())
            self.assertEqual(bound_tiles, int(lib.zs_tc_pigeonhole_tiles(rt, e_cnt, 16)))
            self.assertEqual(
                actual_tiles,
                bound_tiles,
                f"Worst-case pigeonhole supremum not tight at rt={rt}, E={e_cnt}: actual={actual_tiles}, bound={bound_tiles}",
            )

            ref_f32, ref_bf16 = t_zs_tma._reference_moe_tc_fp32_and_bf16(
                ids=ids_t.numpy(),
                a_bf16_u16=a_t.view(torch.uint16).numpy(),
                w1_u8=w1.numpy(),
                sf1_u8=sf1.numpy(),
                col_w_u8=col_w.numpy(),
                own_s_u8=own_s.numpy(),
                rw_f32=rw_t.numpy(),
                topk=topk,
                num_experts=e_cnt,
                n_dim=n_dim,
                n_valid=n_dim,
                clamp_s=clamp_s,
                write_per_route_bf16=False,
            )
            np.testing.assert_array_equal(tap_tc.numpy().view(np.uint32), ref_f32.view(np.uint32))
            np.testing.assert_array_equal(out_tc.view(torch.uint16).numpy(), ref_bf16)

    # -----------------------------------------------------------------------
    # 5. Default `VLLM_NEMOCHONK_ZERO_SKIP_ROWS=16` Driver Dispatch Crossover
    #    (`M = 1, 12, 16` -> SIMT `P_GRID=1`; `M = 17, 24, 48` -> `zs_moe_tc` TMA)
    # -----------------------------------------------------------------------
    def test_05_default_zero_skip_rows_16_driver_crossover_m1_12_16_simt_vs_m17_24_48_tma_tc(
        self,
    ) -> None:
        lib = self._bind_cdll()

        # 0. Resolve the real cluster recipe (`tp3-triangle`) exactly as `bin/spark` does and
        #    prove the candidate's `config/cluster.json` pins the SIMT threshold to 16, not 48
        #    (48 would route M=17..48 to SIMT and silently disable the TMA TC crossover).
        with contextlib.redirect_stdout(io.StringIO()):
            assert example_site.main() == 0
        cluster_args = type(
            "ClusterArgs",
            (),
            {"cluster_config": None, "shape": "tp3-triangle", "nodes_config": None},
        )()
        cluster, nodes, _ = cluster_configuration(cluster_args)
        cluster_env = expected_environment(cluster, nodes["nodes"][0])
        self.assertEqual(cluster_env.get("VLLM_NEMOCHONK_ZERO_SKIP_ROWS"), "16")
        self.assertEqual(cluster_env.get("VLLM_NEMOCHONK_ZERO_SKIP_TC_FC2"), "1")
        # Canonical Ring 1 keeps the unresolved TMA MoE path gated off. The
        # M=17..48 TMA TC crossover below is therefore exercised only under an
        # explicit diagnostic override, never as a shipped default.
        self.assertEqual(cluster_env.get("VLLM_NEMOCHONK_SM121_TMA_MOE_TC"), "0")
        self.assertEqual(cluster_env.get("VLLM_NEMOCHONK_SM121_TMA"), "1")

        # 1. Verify default `zero_skip_max_rows() == 16` when env vars are unset, plus overrides:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("VLLM_NEMOCHONK_ZERO_SKIP_ROWS", None)
            os.environ.pop("VLLM_ML5_ZERO_SKIP_ROWS", None)
            self.assertEqual(zs_mod.zero_skip_max_rows(), 16)
            with mock.patch.dict(os.environ, {"VLLM_ML5_ZERO_SKIP_ROWS": "24"}):
                self.assertEqual(zs_mod.zero_skip_max_rows(), 24)
            with mock.patch.dict(
                os.environ,
                {"VLLM_ML5_ZERO_SKIP_ROWS": "24", "VLLM_NEMOCHONK_ZERO_SKIP_ROWS": "32"},
            ):
                self.assertEqual(zs_mod.zero_skip_max_rows(), 32)

        # 2. End-to-end `maybe_install_multi_tp_zero_skip()` dispatch with DEFAULT threshold (`16`):
        k_dim, n_dim, p_parts, e_cnt, topk, m_max = 1536, 2048, 4, 8, 4, 48
        clamp_s = 16.0
        gen = torch.Generator().manual_seed(20261600)

        a_buf = self._aligned_u8(m_max * k_dim * 2)
        a_all = a_buf.view(torch.bfloat16).reshape(m_max, k_dim)
        a_all.copy_((torch.randn((m_max, k_dim), generator=gen) * 0.55).to(torch.bfloat16))

        w1_u8 = self._aligned_u8(e_cnt * (n_dim // 256) * (k_dim // 128) * 16384)
        w1_u8.copy_(torch.randint(0, 256, (int(w1_u8.numel()),), generator=gen, dtype=torch.uint8))
        sf1_u8 = self._aligned_u8(e_cnt * (n_dim // 256) * (k_dim // 128) * 1024)
        sf1_u8.copy_(torch.randint(123, 130, (int(sf1_u8.numel()),), generator=gen, dtype=torch.uint8))
        w2_init = self._aligned_u8(int(lib.zs_bytes(e_cnt, 0, n_dim)))
        w2_init.copy_(torch.randint(0, 256, (int(w2_init.numel()),), generator=gen, dtype=torch.uint8))
        sfb_init = self._aligned_u8(int(lib.zs_bytes(e_cnt, 1, n_dim)))
        sfb_init.copy_(torch.randint(123, 130, (int(sfb_init.numel()),), generator=gen, dtype=torch.uint8))

        ids_all = torch.randint(0, e_cnt, (m_max, topk), generator=gen, dtype=torch.int32).contiguous()
        rw_all = (torch.rand((m_max, topk), generator=gen, dtype=torch.float32) * 0.35 + 0.05).contiguous()

        @dataclasses.dataclass
        class _Prepared:
            num_experts: int
            hidden_size: int
            intermediate_size: int
            w1_fp4: torch.Tensor
            w1_blockscale: torch.Tensor
            w2_fp4: torch.Tensor
            w2_blockscale: torch.Tensor

        prep = _Prepared(
            num_experts=e_cnt,
            hidden_size=k_dim,
            intermediate_size=n_dim,
            w1_fp4=w1_u8,
            w1_blockscale=sf1_u8,
            w2_fp4=w2_init,
            w2_blockscale=sfb_init,
        )

        fake_b12x = types.ModuleType("b12x")
        fake_moe = types.ModuleType("b12x.moe")
        fake_fmoe = types.ModuleType("b12x.moe.fused_moe")
        fake_impl = types.ModuleType("b12x.moe.fused_moe._impl")
        fake_tuning = types.ModuleType("b12x.moe.fused_moe._tuning")
        fake_shared = types.ModuleType("b12x.moe._shared")
        fake_kernels = types.ModuleType("b12x.moe._shared.kernels")
        fake_td = types.ModuleType("b12x.moe._shared.kernels.tiny_decode")

        fallback_calls = [0]

        def _orig_tiny(**_kw: object) -> None:
            fallback_calls[0] += 1

        def _orig_dyn(**_kw: object) -> None:
            fallback_calls[0] += 1

        fake_impl._launch_tiny_decode_flat = _orig_tiny  # type: ignore[attr-defined]
        fake_impl._launch_dynamic_flat = _orig_dyn  # type: ignore[attr-defined]
        fake_impl._MICRO_MAX_TOKENS = 1  # type: ignore[attr-defined]
        fake_td.tiny_decode_max_tokens = lambda activation, num_experts=None, **kw: int(  # type: ignore[attr-defined]
            kw.get("sparse_max_tokens", 1)
        )
        fake_tuning._sm121_clamped_relu2_default_config = (  # type: ignore[attr-defined]
            lambda query, config, device: config
        )

        fake_vllm = types.ModuleType("vllm")
        fake_me = types.ModuleType("vllm.model_executor")
        fake_layers = types.ModuleType("vllm.model_executor.layers")
        fake_vllm_fmoe = types.ModuleType("vllm.model_executor.layers.fused_moe")
        fake_vllm_b12x = types.ModuleType("vllm.model_executor.layers.fused_moe.b12x")

        class _FakeB12xExperts:
            def process_weights_after_loading(self, layer: object) -> None:
                del layer

        micro_inter = torch.empty((16 * topk * n_dim,), dtype=torch.float32)
        dispatch_log: list[tuple[int, str]] = []

        def _fake_run_plan(
            *, hidden_states: torch.Tensor, prepared: _Prepared, **kw: object
        ) -> torch.Tensor:
            m_cur = int(hidden_states.shape[0])
            out_buf = self._aligned_u8(m_cur * k_dim * 2)
            out_t = out_buf.view(torch.bfloat16).reshape(m_cur, k_dim)
            t_ids = kw["topk_ids"]
            t_rw = kw["topk_weights"]
            assert isinstance(t_ids, torch.Tensor) and isinstance(t_rw, torch.Tensor)
            max_micro = int(fake_td.tiny_decode_max_tokens("clamped_relu2", prepared.num_experts))  # type: ignore[attr-defined]
            if m_cur <= max_micro:
                dispatch_log.append((m_cur, "micro_simt"))
                fake_impl._launch_tiny_decode_flat(  # type: ignore[attr-defined]
                    a=hidden_states,
                    launch_ids=t_ids.reshape(-1),
                    flat_weights=t_rw.reshape(-1),
                    scatter_output=out_t,
                    micro_intermediate=micro_inter,
                    w1_storage=prepared.w1_fp4,
                    w1_scale_storage=prepared.w1_blockscale,
                    w2_storage=prepared.w2_fp4,
                    m=m_cur,
                    k=k_dim,
                    n=prepared.intermediate_size,
                    num_topk=topk,
                    weight_E=prepared.num_experts,
                    activation="clamped_relu2",
                    weight_pack="standard",
                    relu2_clamp_scale=clamp_s,
                )
            else:
                dispatch_log.append((m_cur, "dynamic_tc"))
                fake_impl._launch_dynamic_flat(  # type: ignore[attr-defined]
                    a=hidden_states,
                    flat_ids=t_ids.reshape(-1),
                    flat_weights=t_rw.reshape(-1),
                    scatter_output=out_t,
                    w13_rp=prepared.w1_fp4,
                    w13_sfb_rp=prepared.w1_blockscale,
                    down_rp=prepared.w2_fp4,
                    w4a8_repacked=True,
                    m=m_cur,
                    k=k_dim,
                    n=prepared.intermediate_size,
                    num_topk=topk,
                    E=prepared.num_experts,
                    routed_rows=m_cur * topk,
                    activation="clamped_relu2",
                    quant_mode="w4a8_mx",
                    w4a8_weight_pack="standard",
                    relu2_clamp_scale=clamp_s,
                )
            return out_t

        fake_vllm_b12x.B12xExperts = _FakeB12xExperts  # type: ignore[attr-defined]
        fake_vllm_b12x._run_b12x_moe_plan = _fake_run_plan  # type: ignore[attr-defined]
        fake_vllm_fmoe.b12x = fake_vllm_b12x  # type: ignore[attr-defined]

        fake_mods = {
            "b12x": fake_b12x,
            "b12x.moe": fake_moe,
            "b12x.moe.fused_moe": fake_fmoe,
            "b12x.moe.fused_moe._impl": fake_impl,
            "b12x.moe.fused_moe._tuning": fake_tuning,
            "b12x.moe._shared": fake_shared,
            "b12x.moe._shared.kernels": fake_kernels,
            "b12x.moe._shared.kernels.tiny_decode": fake_td,
            "vllm": fake_vllm,
            "vllm.model_executor": fake_me,
            "vllm.model_executor.layers": fake_layers,
            "vllm.model_executor.layers.fused_moe": fake_vllm_fmoe,
            "vllm.model_executor.layers.fused_moe.b12x": fake_vllm_b12x,
        }

        class _DummyStream:
            cuda_stream = 0

        prev_installed = zs_mod._INSTALLED
        try:
            zs_mod._INSTALLED = False
            with contextlib.ExitStack() as stack:
                stack.enter_context(mock.patch.dict(sys.modules, fake_mods))
                dispatch_env = dict(cluster_env)
                # Diagnostic-only override: canonical config keeps TMA MoE off;
                # this suite still validates the 13B TMA TC crossover geometry.
                dispatch_env["VLLM_NEMOCHONK_SM121_TMA_MOE_TC"] = "1"
                dispatch_env["VLLM_NEMOCHONK_ZERO_SKIP_LIB"] = str(self.zskip_sm121_so)
                # Drive dispatch from the REAL cluster-loaded environment (including its
                # `VLLM_NEMOCHONK_ZERO_SKIP_ROWS=16`), not from a test-local override.
                stack.enter_context(
                    mock.patch.dict(
                        os.environ,
                        dispatch_env,
                        clear=False,
                    )
                )
                os.environ.pop("VLLM_ML5_ZERO_SKIP_ROWS", None)
                self.assertEqual(zs_mod.zero_skip_max_rows(), 16)
                stack.enter_context(
                    mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=False)
                )
                stack.enter_context(
                    mock.patch.object(torch.cuda, "current_stream", return_value=_DummyStream())
                )

                self.assertTrue(zs_mod.maybe_install_multi_tp_zero_skip())
                self.assertEqual(int(fake_impl._MICRO_MAX_TOKENS), 16)  # type: ignore[attr-defined]

                # SIMT path for M = 1, 12 (`sampled_c4`), 16:
                out_m1 = fake_vllm_b12x._run_b12x_moe_plan(  # type: ignore[attr-defined]
                    hidden_states=a_all[:1].contiguous(),
                    prepared=prep,
                    topk_ids=ids_all[:1].contiguous(),
                    topk_weights=rw_all[:1].contiguous(),
                )
                self.assertEqual(dispatch_log[-1], (1, "micro_simt"))
                self.assertEqual(int(lib.zs_host_last_fc2_ctas()), 1 * topk * 3)

                for m_simt in (12, 16):
                    out_simt = fake_vllm_b12x._run_b12x_moe_plan(  # type: ignore[attr-defined]
                        hidden_states=a_all[:m_simt].contiguous(),
                        prepared=prep,
                        topk_ids=ids_all[:m_simt].contiguous(),
                        topk_weights=rw_all[:m_simt].contiguous(),
                    )
                    self.assertEqual(dispatch_log[-1], (m_simt, "micro_simt"))
                    self.assertEqual(int(lib.zs_host_last_fc2_ctas()), m_simt * topk * 3)
                    # Batch invariance vs M = 1:
                    self.assertTrue(
                        torch.equal(out_simt[0].view(torch.uint16), out_m1[0].view(torch.uint16))
                    )

                # TMA Tensor-Core crossover path for M = 17, 24 (`sampled_c8`), 48 (`sampled_c16`):
                tc_outs: dict[int, torch.Tensor] = {}
                for m_tc in (17, 24, 48):
                    out_tc = fake_vllm_b12x._run_b12x_moe_plan(  # type: ignore[attr-defined]
                        hidden_states=a_all[:m_tc].contiguous(),
                        prepared=prep,
                        topk_ids=ids_all[:m_tc].contiguous(),
                        topk_weights=rw_all[:m_tc].contiguous(),
                    )
                    self.assertEqual(dispatch_log[-1], (m_tc, "dynamic_tc"))
                    self.assertEqual(int(lib.zs_host_last_tc_used_tma()), 1)
                    self.assertGreater(int(lib.zs_host_last_tma_g2s_calls()), 0)
                    self.assertEqual(int(lib.zs_host_last_tma_align_errors()), 0)
                    self.assertEqual(int(lib.zs_host_last_mbar_parity_errors()), 0)
                    self.assertEqual(
                        int(lib.zs_host_last_tc_max_tiles()),
                        int(lib.zs_tc_pigeonhole_tiles(m_tc * topk, e_cnt, 16)),
                    )
                    tc_outs[m_tc] = out_tc

                # Strict 0-ULP batch invariance across M = 17, M = 24, M = 48 on `zs_moe_tc`:
                self.assertTrue(
                    torch.equal(tc_outs[17].view(torch.uint16), tc_outs[24][:17].view(torch.uint16))
                )
                self.assertTrue(
                    torch.equal(tc_outs[24].view(torch.uint16), tc_outs[48][:24].view(torch.uint16))
                )
                self.assertEqual(fallback_calls[0], 0)
                del p_parts
        finally:
            zs_mod._INSTALLED = prev_installed


if __name__ == "__main__":
    unittest.main()
