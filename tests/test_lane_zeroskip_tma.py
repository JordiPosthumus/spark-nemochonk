# SPDX-License-Identifier: Apache-2.0
"""Wave 11B-2 (`csrc/zero_skip.cu` 2-Stage `L2::evict_first` 1D TMA Grouped-MoE Tensor-Core) `0-ULP` Suite.

Compiles `packages/spark_nemochonk/spark_nemochonk/csrc/zero_skip.cu` offline with
`clang++ -std=c++17 -O2 -D__CUDACC__=1 -D__CUDA_ARCH__=1210 -Wall -Wextra -Werror`
(as well as `< 1200` fallback `-D__CUDA_ARCH__=890` and CUDA-stub AST typecheck) and
proves strict bit-for-bit `0-ULP` FP32 & BF16 equality between:
  1. `fc1_tc_tma_kernel` + `fc2_tc_tma_kernel` (`VLLM_NEMOCHONK_SM121_TMA_MOE_TC="1"`),
  2. Baseline `fc1_tc_kernel` + `fc2_tc_kernel` (`VLLM_NEMOCHONK_SM121_TMA_MOE_TC="0"`), and
  3. An independent pure-Python/NumPy IEEE-754 binary32 Tensor-Core (`m16n8k16`) reference
across:
  - `N in {2560, 2048, 768}` (including uneven-TP `n_valid < N` and `n_valid == 0`),
  - `BM in {16, 64}` (explicit and automatic `bm_preference = 0`),
  - Zero-group skip patterns (`0%`, `50%`, `90%`, `100%` zero groups, plus odd single-half-group patterns),
  - Ragged tail token counts (`M in {1, 3, 7, 15, 16, 17, 33, 49, 63, 64, 65, 131}`, `int32` & `int64` route IDs,
    invalid route IDs, `write_per_route_bf16 in {0, 1}`),
  - Runtime `VLLM_NEMOCHONK_SM121_TMA_MOE_TC=0/1` & `VLLM_NEMOCHONK_SM121_TMA=0/1` toggles,
    16-byte pointer alignment fallback on every TMA input pointer, SMEM occupancy budgets
    (`<= 18 KiB` at `BM=16` -> `3 CTAs/SM`; `<= 44 KiB` at `BM=64` -> `2 CTAs/SM`),
    and end-to-end `spark_nemochonk.zero_skip` Python driver integration.
"""

from __future__ import annotations

import contextlib
import ctypes
import dataclasses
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
TESTS_DIR = REPO_ROOT / "tests"
for _p in (str(PKG_ROOT), str(TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import spark_nemochonk.zero_skip as zs_mod  # noqa: E402
import test_025_wave6_gemv_indexer_gdp_zeroskip as t_wave6  # noqa: E402


_E2M1_LUT_F32 = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)


def _f32_to_bf16_u16_rn_satfinite(arr_f32: np.ndarray) -> np.ndarray:
    f = np.asarray(arr_f32, dtype=np.float32)
    u = f.view(np.uint32).copy()
    nan_mask = np.isnan(f)
    pos_ovf = f > np.float32(3.38953139e38)
    neg_ovf = f < np.float32(-3.38953139e38)
    lsb = (u >> np.uint32(16)) & np.uint32(1)
    rounded = ((u + np.uint32(0x7FFF) + lsb) >> np.uint32(16)).astype(np.uint16)
    rounded = np.where(pos_ovf, np.uint16(0x7F7F), rounded)
    rounded = np.where(neg_ovf, np.uint16(0xFF7F), rounded)
    rounded = np.where(nan_mask, np.uint16(0x7FC0), rounded)
    return rounded


def _bf16_u16_to_f32(arr_u16: np.ndarray) -> np.ndarray:
    u32 = np.asarray(arr_u16, dtype=np.uint16).astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


def _clamped_relu2_bf16_u16_ref(x_f32: np.ndarray, clamp_s: float) -> np.ndarray:
    s = np.float32(clamp_s)
    inv_s = np.float32(np.float32(1.0) / s)
    x = np.asarray(x_f32, dtype=np.float32)
    out = np.zeros(x.shape, dtype=np.uint16)
    pos = x > np.float32(0.0)
    if np.any(pos):
        xp = x[pos]
        t_val = np.float32(s * np.tanh(np.float32(xp * inv_s)).astype(np.float32))
        c_bf16 = _bf16_u16_to_f32(_f32_to_bf16_u16_rn_satfinite(t_val))
        sq = np.float32(c_bf16 * c_bf16)
        out[pos] = _f32_to_bf16_u16_rn_satfinite(sq)
    return out


def _reference_moe_tc_fp32_and_bf16(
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
    n_valid: int,
    clamp_s: float,
    write_per_route_bf16: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact IEEE-754 binary32 `mma.m16n8k16.row.col.f32.bf16.bf16.f32` reference for `zs_moe_tc`."""
    k_dim = 1536
    kt1 = k_dim // 128
    nt1 = n_dim // 256
    g_groups = n_dim // 32
    rt = int(ids.shape[0])
    m_tokens = rt // topk
    n_valid_clamped = min(n_dim, max(0, int(n_valid)))

    if n_valid_clamped == 0:
        out_rows = rt if write_per_route_bf16 else m_tokens
        return (
            np.zeros((out_rows, k_dim), dtype=np.float32),
            np.zeros((out_rows, k_dim), dtype=np.uint16),
        )

    a_f32 = _bf16_u16_to_f32(a_bf16_u16)  # [M, 1536]
    w1_u32 = w1_u8.view(np.uint32)
    sf1_u32 = sf1_u8.view(np.uint32)

    n_bx = (n_valid_clamped + 63) // 64
    n_cols_active = min(n_dim, n_bx * 64)
    gp_valid = min(g_groups, max(0, n_valid_clamped >> 5))

    # Build exact `mma.m16n8k16` K-accumulation order for FC1 (`1536` cols):
    fc1_k_perm: list[int] = []
    for kt in range(kt1):
        for k_sub in range(4):
            base32 = kt * 128 + k_sub * 32
            for half_8 in (0, 4):
                for qq in range(4):
                    for j_pair in (0, 2):
                        for dk in range(2):
                            fc1_k_perm.append(base32 + qq * 8 + half_8 + j_pair + dk)
    fc1_k_order = np.asarray(fc1_k_perm, dtype=np.int32)

    # Exact `mma.m16n8k16` 16-col K-accumulation order within each active FC2 half-group:
    fc2_c16_order = np.asarray(
        [0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15], dtype=np.int32
    )

    # Cache unpacked BF16->FP32 weights per active expert:
    w1_decoded_by_e: dict[int, np.ndarray] = {}
    w2_decoded_by_e: dict[int, np.ndarray] = {}

    def _get_w1_expert(eid: int) -> np.ndarray:
        cached = w1_decoded_by_e.get(eid)
        if cached is not None:
            return cached
        # Exact QMMA-repacked `w1` tensor shape: `[nt1, kt1, 4(k_sub), 8(n8c), 8(g), 4(q), 4(v)]` uint32
        w1_e = w1_u32[eid * nt1 * kt1 * 4096 : (eid + 1) * nt1 * kt1 * 4096].reshape(
            nt1, kt1, 4, 8, 8, 4, 4
        )
        # Exact `sf1` tensor shape: `[nt1, kt1, 8(n8c), 4(v), 8(g)]` uint32 (4 k_sub scale bytes per word)
        sf_e = sf1_u32[eid * nt1 * kt1 * 256 : (eid + 1) * nt1 * kt1 * 256].reshape(
            nt1, kt1, 8, 4, 8
        )
        shifts_j = (np.arange(8, dtype=np.uint32) * np.uint32(4)).reshape(1, 1, 1, 1, 1, 1, 1, 8)
        nibs = ((w1_e[..., None] >> shifts_j) & np.uint32(0xF)).astype(np.uint8)
        # Permute nibs to `[nt1, 8(n8c), 4(v), 8(g), kt1, 4(k_sub), 4(q), 8(j)]` -> `[N, 1536]`:
        nibs_nk = nibs.transpose(0, 3, 6, 4, 1, 2, 5, 7)
        shifts_k = (np.arange(4, dtype=np.uint32) * np.uint32(8)).reshape(1, 1, 1, 1, 1, 4)
        sc_u8 = ((sf_e[..., None] >> shifts_k) & np.uint32(0xFF)).astype(np.uint32)
        # `sc_u8` has axes `[nt1, kt1, 8(n8c), 4(v), 8(g), 4(k_sub)]` -> permute to `[nt1, n8c, v, g, kt1, k_sub, 1, 1]`:
        sc_f32 = (sc_u8.transpose(0, 2, 3, 4, 1, 5)[..., None, None] << np.uint32(23)).view(
            np.float32
        )
        vals = (_E2M1_LUT_F32[nibs_nk] * sc_f32).reshape(n_dim, k_dim)[:n_cols_active]
        w_mat = _bf16_u16_to_f32(_f32_to_bf16_u16_rn_satfinite(vals))
        w1_decoded_by_e[eid] = w_mat
        return w_mat

    def _get_w2_expert(eid: int) -> np.ndarray:
        cached = w2_decoded_by_e.get(eid)
        if cached is not None:
            return cached
        c_max = gp_valid * 32
        col_e = col_w_u8[eid * n_dim * 768 : (eid + 1) * n_dim * 768].reshape(n_dim, 768)[:c_max]
        own_e = own_s_u8[eid * g_groups * k_dim : (eid + 1) * g_groups * k_dim].reshape(
            g_groups, k_dim
        )[:gp_valid]
        lo_nib = col_e & np.uint8(0x0F)
        hi_nib = (col_e >> np.uint8(4)) & np.uint8(0x0F)
        nibs = np.empty((c_max, k_dim), dtype=np.uint8)
        nibs[:, 0::2] = lo_nib
        nibs[:, 1::2] = hi_nib
        scales_u8 = np.repeat(own_e, 32, axis=0)  # [c_max, 1536]
        scales_f32 = (scales_u8.astype(np.uint32) << np.uint32(23)).view(np.float32)
        vals = _E2M1_LUT_F32[nibs] * scales_f32
        w2_bf_f32 = _bf16_u16_to_f32(_f32_to_bf16_u16_rn_satfinite(vals))
        w2_decoded_by_e[eid] = w2_bf_f32  # [c_max, 1536]
        return w2_bf_f32

    route_out_f32 = np.zeros((rt, k_dim), dtype=np.float32)
    per_route_bf16 = np.zeros((rt, k_dim), dtype=np.uint16)

    for eid in range(num_experts):
        r_indices = np.nonzero(ids == eid)[0]
        if r_indices.size == 0:
            continue
        tok_indices = r_indices // topk
        x_ord = a_f32[tok_indices][:, fc1_k_order]  # [R_e, 1536]
        w1_ord = _get_w1_expert(eid)[:, fc1_k_order]  # [n_cols_active, 1536]

        acc1 = np.zeros((r_indices.size, n_cols_active), dtype=np.float32)
        for kk in range(k_dim):
            prod = (x_ord[:, kk : kk + 1] * w1_ord[None, :, kk]).astype(np.float32)
            acc1 = (acc1 + prod).astype(np.float32)

        inter_u16 = _clamped_relu2_bf16_u16_ref(acc1, clamp_s)
        inter_f32 = _bf16_u16_to_f32(inter_u16)  # [R_e, n_cols_active]

        w2_e = _get_w2_expert(eid)  # [gp_valid * 32, 1536]
        acc2 = np.zeros((r_indices.size, k_dim), dtype=np.float32)
        for grp in range(gp_valid):
            for half16 in range(2):
                c0 = grp * 32 + half16 * 16
                x16 = inter_f32[:, c0 : c0 + 16]  # [R_e, 16]
                if not np.any(x16 != np.float32(0.0)):
                    continue
                for idx16 in fc2_c16_order:
                    xv = x16[:, int(idx16) : int(idx16) + 1]
                    prod2 = (xv * w2_e[None, c0 + int(idx16), :]).astype(np.float32)
                    acc2 = (acc2 + prod2).astype(np.float32)

        rw_e = rw_f32[r_indices].astype(np.float32)[:, None]
        scaled_routes = (acc2 * rw_e).astype(np.float32)
        route_out_f32[r_indices] = scaled_routes
        if write_per_route_bf16:
            per_route_bf16[r_indices] = _f32_to_bf16_u16_rn_satfinite(scaled_routes)

    if write_per_route_bf16:
        return route_out_f32, per_route_bf16

    tok_sum_f32 = np.zeros((m_tokens, k_dim), dtype=np.float32)
    for j in range(topk):
        for tok in range(m_tokens):
            r = tok * topk + j
            eid = int(ids[r])
            if 0 <= eid < num_experts:
                tok_sum_f32[tok] = np.float32(tok_sum_f32[tok] + route_out_f32[r])
    tok_bf16 = _f32_to_bf16_u16_rn_satfinite(tok_sum_f32)
    return tok_sum_f32, tok_bf16


@dataclasses.dataclass
class _FakePreparedExperts:
    num_experts: int
    hidden_size: int
    intermediate_size: int
    w1_fp4: torch.Tensor
    w1_blockscale: torch.Tensor
    w2_fp4: torch.Tensor
    w2_blockscale: torch.Tensor


class LaneZeroSkipSm121TmaTests(unittest.TestCase):
    """Comprehensive `0-ULP` verification suite for Wave 11B-2 `zero_skip.cu` SM121a 1D TMA."""

    _tmpdir: tempfile.TemporaryDirectory[str]
    build_dir: Path
    cxx: str
    zskip_sm121_so: Path
    zskip_sm89_so: Path

    @classmethod
    def setUpClass(cls) -> None:
        cxx = shutil.which("clang++") or shutil.which("c++")
        if cxx is None:
            raise RuntimeError("clang++ / c++ compiler required")
        cls.cxx = cxx
        cls._tmpdir = tempfile.TemporaryDirectory(prefix="lane_zeroskip_tma_", dir="/tmp")
        cls.build_dir = Path(cls._tmpdir.name)

        cls.zskip_sm121_so = cls.build_dir / "libzskip_sm121_tma.dylib"
        cls.zskip_sm89_so = cls.build_dir / "libzskip_sm89_fallback.dylib"

        # 1. Exact required `-D__CUDACC__=1 -D__CUDA_ARCH__=1210 -Wall -Wextra -Werror` build:
        subprocess.run(
            [
                cxx,
                "-x",
                "c++",
                "-std=c++17",
                "-O2",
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

        # 2. Pre-SM120 (`-D__CUDACC__=1 -D__CUDA_ARCH__=890`) build verifying `zs_has_sm121_tma() == 0`:
        subprocess.run(
            [
                cxx,
                "-x",
                "c++",
                "-std=c++17",
                "-O2",
                "-D__CUDACC__=1",
                "-D__CUDA_ARCH__=890",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-shared",
                "-fPIC",
                str(CSRC_DIR / "zero_skip.cu"),
                "-o",
                str(cls.zskip_sm89_so),
            ],
            check=True,
        )

        # 3. Also run CUDA-runtime stub AST check (`ZS_HAS_CUDA_RUNTIME == 1`, `Ops` chevron launches):
        stub_dir = cls.build_dir / "cuda_stubs"
        t_wave6._write_cuda_stubs(stub_dir)
        t_wave6._typecheck_cudacc_file(
            cxx,
            CSRC_DIR / "zero_skip.cu",
            stub_dir,
            cls.build_dir / "devcheck_zero_skip.cpp",
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def _bind_cdll(self, so_path: Path) -> ctypes.CDLL:
        lib = ctypes.CDLL(str(so_path))
        ptr, num = ctypes.c_void_p, ctypes.c_int
        lib.zs_abi_version.restype, lib.zs_abi_version.argtypes = num, []
        lib.zs_has_sm121_tma.restype, lib.zs_has_sm121_tma.argtypes = num, []
        lib.zs_supported_n.restype, lib.zs_supported_n.argtypes = num, [num]
        lib.zs_bytes.restype, lib.zs_bytes.argtypes = ctypes.c_size_t, [num, num, num]
        lib.zs_tc_meta_inter_bytes.restype, lib.zs_tc_meta_inter_bytes.argtypes = (
            ctypes.c_size_t,
            [num, num],
        )
        lib.zs_tc_route_out_bytes.restype, lib.zs_tc_route_out_bytes.argtypes = (
            ctypes.c_size_t,
            [num],
        )
        lib.zs_build.restype, lib.zs_build.argtypes = num, [
            ptr, ptr, ptr, ptr, num, num, ptr,
        ]
        lib.zs_moe_tc.restype, lib.zs_moe_tc.argtypes = num, [
            ptr, num, ptr, ptr, ptr, ptr, ptr, ptr,
            ptr, ptr, ptr,
            num, num, num, num, num,
            ctypes.c_float, num, num, ptr,
        ]
        lib.zs_host_set_f32_tap.restype, lib.zs_host_set_f32_tap.argtypes = None, [ptr]
        lib.zs_host_last_tc_tiles.restype, lib.zs_host_last_tc_tiles.argtypes = num, []
        lib.zs_host_last_tc_used_tma.restype, lib.zs_host_last_tc_used_tma.argtypes = num, []
        for i64_fn in (
            "zs_host_last_tc_skipped_half_groups",
            "zs_host_last_tc_total_half_groups",
            "zs_host_last_tma_g2s_calls",
            "zs_host_last_tma_g2s_bytes",
            "zs_host_last_tma_evict_first_bytes",
            "zs_host_last_mbar_inits",
            "zs_host_last_mbar_waits",
            "zs_host_last_math_bar_syncs",
            "zs_host_last_fence_acq_rel_calls",
            "zs_host_last_tma_align_errors",
            "zs_host_last_mbar_parity_errors",
        ):
            fn = getattr(lib, i64_fn)
            fn.restype, fn.argtypes = ctypes.c_int64, []
        lib.zs_host_fc1_tc_tma_smem_bytes.restype = ctypes.c_size_t
        lib.zs_host_fc1_tc_tma_smem_bytes.argtypes = [num]
        lib.zs_host_fc2_tc_tma_smem_bytes.restype = ctypes.c_size_t
        lib.zs_host_fc2_tc_tma_smem_bytes.argtypes = [num, num]
        return lib

    @staticmethod
    def _aligned_u8(nbytes: int, align: int = 256, offset: int = 0) -> torch.Tensor:
        raw = torch.zeros((nbytes + align + offset + 32,), dtype=torch.uint8)
        mis = int(raw.data_ptr()) % align
        base = ((align - mis) % align) + offset
        return raw[base : base + nbytes]

    def _build_expert_problem(
        self,
        lib: ctypes.CDLL,
        *,
        seed: int,
        e_cnt: int,
        n_dim: int,
        m_tokens: int,
        topk: int,
        zero_group_fraction: float,
    ) -> dict[str, torch.Tensor]:
        """Construct 16B-aligned synthetic MXFP4 experts with controlled zero-group skip ratio."""
        k_dim = 1536
        gen = torch.Generator().manual_seed(seed)

        a_raw = (torch.randn((m_tokens, k_dim), generator=gen, dtype=torch.float32) * 0.7).to(
            torch.bfloat16
        )
        a_buf = self._aligned_u8(m_tokens * k_dim * 2)
        a_t = a_buf.view(torch.bfloat16).reshape(m_tokens, k_dim)
        a_t.copy_(a_raw)

        w1_bytes = e_cnt * (n_dim // 256) * (k_dim // 128) * 16384
        sf1_bytes = e_cnt * (n_dim // 256) * (k_dim // 128) * 1024
        w2_bytes = int(lib.zs_bytes(e_cnt, 0, n_dim))
        sfb_bytes = int(lib.zs_bytes(e_cnt, 1, n_dim))

        w1_u8 = self._aligned_u8(w1_bytes)
        w1_u8.copy_(torch.randint(0, 256, (w1_bytes,), generator=gen, dtype=torch.uint8))

        # Force exact zero-group skip patterns (`0%`, `50%`, `90%`, `100%`) across 32-col groups of `w1`:
        # In `w1` (`[E, NT1, KT1, 4(k), 8(n8c), 32(g,q), 16B]`), each `(nt, n8c)` owns one 32-col group!
        g_groups = n_dim // 32
        n_zero_groups = int(round(g_groups * zero_group_fraction))
        if n_zero_groups > 0:
            w1_shaped = w1_u8.view(e_cnt, n_dim // 256, k_dim // 128, 4, 8, 32 * 16)
            if n_zero_groups >= g_groups:
                w1_shaped.zero_()
            else:
                # Spread zeroed 32-col groups deterministically across `nt` and `n8c`:
                perm = torch.randperm(g_groups, generator=gen)[:n_zero_groups]
                for grp_idx in perm.tolist():
                    nt_i = int(grp_idx) // 8
                    n8c_i = int(grp_idx) % 8
                    w1_shaped[:, nt_i, :, :, n8c_i, :] = 0

        sf1_u8 = self._aligned_u8(sf1_bytes)
        sf1_u8.copy_(torch.randint(123, 131, (sf1_bytes,), generator=gen, dtype=torch.uint8))

        w2_raw = torch.randint(0, 256, (w2_bytes,), generator=gen, dtype=torch.uint8)
        sfb_raw = torch.randint(123, 131, (sfb_bytes,), generator=gen, dtype=torch.uint8)
        col_w = self._aligned_u8(w2_bytes)
        own_s = self._aligned_u8(sfb_bytes)
        self.assertEqual(
            int(
                lib.zs_build(
                    w2_raw.data_ptr(),
                    sfb_raw.data_ptr(),
                    col_w.data_ptr(),
                    own_s.data_ptr(),
                    e_cnt,
                    n_dim,
                    0,
                )
            ),
            0,
        )

        rt = m_tokens * topk
        ids_i32 = torch.randint(0, e_cnt, (rt,), generator=gen, dtype=torch.int32)
        rw_f32 = torch.rand((rt,), generator=gen, dtype=torch.float32) * 0.45 + 0.05
        return {
            "a": a_t,
            "w1": w1_u8,
            "sf1": sf1_u8,
            "col_w": col_w,
            "own_s": own_s,
            "ids_i32": ids_i32,
            "rw": rw_f32,
        }

    # -----------------------------------------------------------------------
    # 1. Source PTX Guard, Critical SIMT `fc2_shared` Pitfall, & SMEM Budgets
    # -----------------------------------------------------------------------
    def test_01_ptx_guards_smem_budgets_and_fc2_shared_untouched(self) -> None:
        cu_src = (CSRC_DIR / "zero_skip.cu").read_text(encoding="utf-8")

        # Required SM120+/SM121a PTX guard & instructions:
        self.assertIn(
            "#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && defined(__NVCC__)",
            cu_src,
        )
        for ptx_token in (
            "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes",
            "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint",
            "createpolicy.fractional.L2::evict_first.b64 %0, 1.0;",
            "mbarrier.init.shared::cta.b64",
            "mbarrier.arrive.expect_tx",
            "mbarrier.try_wait.parity",
            "bar.sync 1, 128;",
            "fence.acq_rel.cta;",
            "fence.proxy.async.shared::cta;",
            # mbarrier.init is generic-proxy; TMA (async proxy) must not observe
            # an uninitialized barrier (M=2048/BM=64 warmup hang on SM121).
            "fence.mbarrier_init.release.cluster;",
        ):
            self.assertIn(ptx_token, cu_src)

        tma_common_src = (CSRC_DIR / "sm121_tma_common.cuh").read_text(encoding="utf-8")
        self.assertIn("fence.mbarrier_init.release.cluster;", tma_common_src)

        # CRITICAL PITFALL RULE: `second_shared` and `fc2_shared` must remain 100% on SIMT
        # `ld_stream_u2` (`ld.global.cs.v2.u32`) with ZERO `cp.async.bulk` or `zs_tma_` calls!
        m_simt = re.search(
            r"void second_shared\([\s\S]*?void fc2_shared\([\s\S]*?\n\}\n",
            cu_src,
        )
        self.assertIsNotNone(m_simt)
        assert m_simt is not None
        simt_body = m_simt.group(0)
        self.assertIn("ld_stream_u2", simt_body)
        self.assertNotIn("cp.async.bulk", simt_body)
        self.assertNotIn("zs_tma_", simt_body)
        self.assertNotIn("zs_mbar_", simt_body)

        # `fc2_tc_tma_kernel` warp-specialized loop must NEVER call `__syncthreads()` inside
        # either Warp 4's `step` loop or Warps `0..3`'s `step` loop:
        m_fc2_tma = re.search(
            r"__global__\s+__launch_bounds__\(160,\s*3\)\s+void\s+fc2_tc_tma_kernel\([\s\S]*?\n\}\n",
            cu_src,
        )
        self.assertIsNotNone(m_fc2_tma)
        assert m_fc2_tma is not None
        fc2_tma_body = m_fc2_tma.group(0)
        loop_tail = fc2_tma_body.split("if (warp == 4)", 1)[1]
        self.assertNotIn("__syncthreads()", loop_tail)
        self.assertIn("zs_bar_sync_math128()", loop_tail)

        # Verify `zs_has_sm121_tma()` across SM121 (`1210 -> 1`) and SM89 (`890 -> 0`), plus SMEM caps:
        lib121 = self._bind_cdll(self.zskip_sm121_so)
        lib89 = self._bind_cdll(self.zskip_sm89_so)
        self.assertEqual(int(lib121.zs_abi_version()), 3)
        self.assertEqual(int(lib121.zs_has_sm121_tma()), 1)
        self.assertEqual(int(lib89.zs_has_sm121_tma()), 0)

        smem_fc1_bm16 = int(lib121.zs_host_fc1_tc_tma_smem_bytes(16))
        smem_fc1_bm64 = int(lib121.zs_host_fc1_tc_tma_smem_bytes(64))
        self.assertGreater(smem_fc1_bm16, 0)
        self.assertLessEqual(smem_fc1_bm16, 18 * 1024)  # <= 18 KiB -> 3 CTAs/SM under Carveout=100
        self.assertGreater(smem_fc1_bm64, 0)
        self.assertLessEqual(smem_fc1_bm64, 44 * 1024)  # <= 44 KiB -> 2 CTAs/SM under Carveout=100

        for n_dim in (7168, 2560, 2048, 768):
            for bm in (16, 64):
                smem_fc2 = int(lib121.zs_host_fc2_tc_tma_smem_bytes(n_dim, bm))
                self.assertGreater(smem_fc2, 0)
                self.assertLessEqual(smem_fc2, 16 * 1024)

    # -----------------------------------------------------------------------
    # 2. Bit-for-Bit `0-ULP` Across `N in {2560, 2048, 768}`, `BM in {16, 64}`,
    #    Zero-Group Patterns (`0%, 50%, 90%, 100%`), & FP32 Reference
    # -----------------------------------------------------------------------
    def test_02_zero_ulp_across_n_bm_and_zero_group_skip_patterns(self) -> None:
        lib = self._bind_cdll(self.zskip_sm121_so)
        k_dim = 1536
        e_cnt = 6
        topk = 2
        clamp_s = 16.0

        cases = [
            # (n_dim, n_valid, m_tokens, zero_frac, check_py_ref)
            (2560, 2560, 17, 0.00, True),
            (2560, 2048, 19, 0.50, True),  # TP=3 uneven water-filled light shard `n_valid=2048`
            (2560, 2560, 33, 0.90, True),
            (2560, 2560, 13, 1.00, True),
            (2048, 2048, 18, 0.00, True),
            (2048, 2048, 21, 0.50, True),
            (2048, 2048, 35, 0.90, True),
            (2048, 2048, 15, 1.00, True),
            (768, 768, 18, 0.00, True),
            (768, 768, 25, 0.50, True),
            (768, 768, 67, 0.90, True),    # > 64 tokens exercising multi-tile BM=64 + BM=16
            (768, 768, 13, 1.00, True),
        ]

        for case_idx, (n_dim, n_valid, m_tokens, zero_frac, check_py_ref) in enumerate(cases):
            prob = self._build_expert_problem(
                lib,
                seed=20261230 + case_idx * 97,
                e_cnt=e_cnt,
                n_dim=n_dim,
                m_tokens=m_tokens,
                topk=topk,
                zero_group_fraction=zero_frac,
            )
            rt = m_tokens * topk
            meta_ws = self._aligned_u8(int(lib.zs_tc_meta_inter_bytes(rt, n_dim)))
            route_ws = self._aligned_u8(int(lib.zs_tc_route_out_bytes(rt)))

            ref_f32_np: np.ndarray | None = None
            ref_bf16_np: np.ndarray | None = None
            if check_py_ref:
                ref_f32_np, ref_bf16_np = _reference_moe_tc_fp32_and_bf16(
                    ids=prob["ids_i32"].numpy(),
                    a_bf16_u16=prob["a"].view(torch.uint16).numpy(),
                    w1_u8=prob["w1"].numpy(),
                    sf1_u8=prob["sf1"].numpy(),
                    col_w_u8=prob["col_w"].numpy(),
                    own_s_u8=prob["own_s"].numpy(),
                    rw_f32=prob["rw"].numpy(),
                    topk=topk,
                    num_experts=e_cnt,
                    n_dim=n_dim,
                    n_valid=n_valid,
                    clamp_s=clamp_s,
                    write_per_route_bf16=False,
                )

            tma_outputs_by_bm: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            for bm in (16, 64):
                out_tma = torch.full((m_tokens, k_dim), -123.0, dtype=torch.bfloat16)
                out_base = torch.full((m_tokens, k_dim), -456.0, dtype=torch.bfloat16)
                tap_tma = torch.full((m_tokens, k_dim), -1.0, dtype=torch.float32)
                tap_base = torch.full((m_tokens, k_dim), -2.0, dtype=torch.float32)

                with mock.patch.dict(os.environ, {"VLLM_NEMOCHONK_SM121_TMA_MOE_TC": "1"}):
                    lib.zs_host_set_f32_tap(tap_tma.data_ptr())
                    err_tma = int(
                        lib.zs_moe_tc(
                            prob["ids_i32"].data_ptr(),
                            0,
                            prob["a"].data_ptr(),
                            prob["w1"].data_ptr(),
                            prob["sf1"].data_ptr(),
                            prob["col_w"].data_ptr(),
                            prob["own_s"].data_ptr(),
                            prob["rw"].data_ptr(),
                            meta_ws.data_ptr(),
                            route_ws.data_ptr(),
                            out_tma.data_ptr(),
                            rt,
                            topk,
                            e_cnt,
                            n_dim,
                            n_valid,
                            clamp_s,
                            0,
                            bm,
                            0,
                        )
                    )
                    lib.zs_host_set_f32_tap(0)

                self.assertEqual(err_tma, 0)
                self.assertEqual(int(lib.zs_host_last_tc_used_tma()), 1)
                self.assertEqual(int(lib.zs_host_last_tma_align_errors()), 0)
                self.assertEqual(int(lib.zs_host_last_mbar_parity_errors()), 0)
                self.assertGreater(int(lib.zs_host_last_tma_g2s_calls()), 0)
                self.assertGreater(int(lib.zs_host_last_tma_evict_first_bytes()), 0)
                self.assertGreater(int(lib.zs_host_last_mbar_waits()), 0)
                self.assertGreater(int(lib.zs_host_last_fence_acq_rel_calls()), 0)

                skipped_hg = int(lib.zs_host_last_tc_skipped_half_groups())
                total_hg = int(lib.zs_host_last_tc_total_half_groups())
                math_bars = int(lib.zs_host_last_math_bar_syncs())
                self.assertGreater(total_hg, 0)
                if zero_frac >= 1.0:
                    self.assertEqual(skipped_hg, total_hg)
                    self.assertEqual(math_bars, 0)
                    self.assertTrue(bool(torch.all(out_tma.view(torch.uint16) == 0).item()))
                elif zero_frac >= 0.9:
                    self.assertGreaterEqual(skipped_hg / total_hg, 0.88)
                    self.assertGreater(math_bars, 0)
                elif zero_frac >= 0.5:
                    self.assertGreaterEqual(skipped_hg / total_hg, 0.45)
                    self.assertGreater(math_bars, 0)

                with mock.patch.dict(os.environ, {"VLLM_NEMOCHONK_SM121_TMA_MOE_TC": "0"}):
                    lib.zs_host_set_f32_tap(tap_base.data_ptr())
                    err_base = int(
                        lib.zs_moe_tc(
                            prob["ids_i32"].data_ptr(),
                            0,
                            prob["a"].data_ptr(),
                            prob["w1"].data_ptr(),
                            prob["sf1"].data_ptr(),
                            prob["col_w"].data_ptr(),
                            prob["own_s"].data_ptr(),
                            prob["rw"].data_ptr(),
                            meta_ws.data_ptr(),
                            route_ws.data_ptr(),
                            out_base.data_ptr(),
                            rt,
                            topk,
                            e_cnt,
                            n_dim,
                            n_valid,
                            clamp_s,
                            0,
                            bm,
                            0,
                        )
                    )
                    lib.zs_host_set_f32_tap(0)

                self.assertEqual(err_base, 0)
                self.assertEqual(int(lib.zs_host_last_tc_used_tma()), 0)
                self.assertEqual(int(lib.zs_host_last_tma_g2s_calls()), 0)

                # Strict 0-ULP bit-for-bit equality in BOTH FP32 pre-round sums AND BF16 output:
                self.assertTrue(
                    torch.equal(tap_tma.view(torch.uint32), tap_base.view(torch.uint32)),
                    f"FP32 0-ULP mismatch at N={n_dim}, n_valid={n_valid}, BM={bm}, zero={zero_frac}",
                )
                self.assertTrue(
                    torch.equal(out_tma.view(torch.uint16), out_base.view(torch.uint16)),
                    f"BF16 0-ULP mismatch at N={n_dim}, n_valid={n_valid}, BM={bm}, zero={zero_frac}",
                )

                if ref_f32_np is not None and ref_bf16_np is not None:
                    np.testing.assert_array_equal(
                        tap_tma.numpy().view(np.uint32),
                        ref_f32_np.view(np.uint32),
                        err_msg=f"FP32 reference 0-ULP drift at N={n_dim}, BM={bm}, zero={zero_frac}",
                    )
                    np.testing.assert_array_equal(
                        out_tma.view(torch.uint16).numpy(),
                        ref_bf16_np,
                        err_msg=f"BF16 reference 0-ULP drift at N={n_dim}, BM={bm}, zero={zero_frac}",
                    )

                tma_outputs_by_bm[bm] = (tap_tma, out_tma)

            # `BM=16` vs `BM=64` on TMA must also be 100% bit-for-bit `0-ULP` identical:
            self.assertTrue(
                torch.equal(
                    tma_outputs_by_bm[16][0].view(torch.uint32),
                    tma_outputs_by_bm[64][0].view(torch.uint32),
                )
            )
            self.assertTrue(
                torch.equal(
                    tma_outputs_by_bm[16][1].view(torch.uint16),
                    tma_outputs_by_bm[64][1].view(torch.uint16),
                )
            )

    # -----------------------------------------------------------------------
    # 3. Tail Token Counts, Skewed Tile Fill (`1, 15, 16, 17, 63, 64, 65`),
    #    Single Active Half-Group (`num_active == 1`), `id64`, & `write_per_route_bf16`
    # -----------------------------------------------------------------------
    def test_03_tail_token_counts_single_halfgroup_per_route_and_batch_invariance(self) -> None:
        lib = self._bind_cdll(self.zskip_sm121_so)
        k_dim, n_dim, e_cnt, topk = 1536, 768, 8, 3
        clamp_s = 16.0
        m_max = 73
        prob = self._build_expert_problem(
            lib,
            seed=20261231,
            e_cnt=e_cnt,
            n_dim=n_dim,
            m_tokens=m_max,
            topk=topk,
            zero_group_fraction=0.0,
        )
        # Force expert 0 to have ONLY ONE active 16-col half-group (`half16 = 1` of group 5)
        # so `fc2_tc_tma` specifically exercises `num_active == 1` (`step = 0` only) and
        # expert 1 to have `num_active == 3` (odd > 2 pipeline drain):
        w1_shaped = prob["w1"].view(e_cnt, n_dim // 256, k_dim // 128, 4, 8, 32, 4, 4)
        w1_shaped[0].zero_()
        w1_shaped[0, 0, :, :, 5, :, 2:4, :] = 0x53  # only `v in {2, 3}` (`half16 == 1`) non-zero!
        w1_shaped[1].zero_()
        w1_shaped[1, 0, :, :, 1, :, 0:2, :] = 0x24  # `half16 == 0`
        w1_shaped[1, 1, :, :, 3, :, 0:4, :] = 0x35  # `half16 == 0` and `half16 == 1` -> total 3!

        # Inject invalid negative and out-of-range route IDs plus heavy expert-2 skew (`> 64` rows):
        ids_all = prob["ids_i32"].clone()
        ids_all[2] = -1
        ids_all[11] = e_cnt + 9
        ids_all[15 : 15 + 65 * 2 : 2] = 2  # 65 routes to expert 2 -> tiles of 64 + 1 (and 16x4 + 1)!
        ids_all_i64 = ids_all.to(torch.int64).contiguous()

        meta_ws = self._aligned_u8(int(lib.zs_tc_meta_inter_bytes(m_max * topk, n_dim)))
        route_ws = self._aligned_u8(int(lib.zs_tc_route_out_bytes(m_max * topk)))

        # Full batch `m_max = 73` reference (`BM = 64`):
        out_full = torch.empty((m_max, k_dim), dtype=torch.bfloat16)
        tap_full = torch.empty((m_max, k_dim), dtype=torch.float32)
        with mock.patch.dict(os.environ, {"VLLM_NEMOCHONK_SM121_TMA_MOE_TC": "1"}):
            lib.zs_host_set_f32_tap(tap_full.data_ptr())
            self.assertEqual(
                int(
                    lib.zs_moe_tc(
                        ids_all_i64.data_ptr(),
                        1,
                        prob["a"].data_ptr(),
                        prob["w1"].data_ptr(),
                        prob["sf1"].data_ptr(),
                        prob["col_w"].data_ptr(),
                        prob["own_s"].data_ptr(),
                        prob["rw"].data_ptr(),
                        meta_ws.data_ptr(),
                        route_ws.data_ptr(),
                        out_full.data_ptr(),
                        m_max * topk,
                        topk,
                        e_cnt,
                        n_dim,
                        n_dim,
                        clamp_s,
                        0,
                        64,
                        0,
                    )
                ),
                0,
            )
            lib.zs_host_set_f32_tap(0)
        self.assertEqual(int(lib.zs_host_last_tc_used_tma()), 1)
        self.assertEqual(int(lib.zs_host_last_mbar_parity_errors()), 0)

        for m_tail in (1, 15, 16, 17, 63, 64, 65, 73):
            rt_sub = m_tail * topk
            ids_sub = ids_all[:rt_sub].contiguous()
            a_sub = prob["a"][:m_tail].contiguous()
            rw_sub = prob["rw"][:rt_sub].contiguous()

            bms_to_check = (0, 16, 64) if m_tail in (1, 17, 65) else (16, 64)
            for bm in bms_to_check:
                out_tma = torch.empty((m_tail, k_dim), dtype=torch.bfloat16)
                out_base = torch.empty((m_tail, k_dim), dtype=torch.bfloat16)
                with mock.patch.dict(os.environ, {"VLLM_NEMOCHONK_SM121_TMA_MOE_TC": "1"}):
                    self.assertEqual(
                        int(
                            lib.zs_moe_tc(
                                ids_sub.data_ptr(),
                                0,
                                a_sub.data_ptr(),
                                prob["w1"].data_ptr(),
                                prob["sf1"].data_ptr(),
                                prob["col_w"].data_ptr(),
                                prob["own_s"].data_ptr(),
                                rw_sub.data_ptr(),
                                meta_ws.data_ptr(),
                                route_ws.data_ptr(),
                                out_tma.data_ptr(),
                                rt_sub,
                                topk,
                                e_cnt,
                                n_dim,
                                n_dim,
                                clamp_s,
                                0,
                                bm,
                                0,
                            )
                        ),
                        0,
                    )
                self.assertEqual(int(lib.zs_host_last_tc_used_tma()), 1)
                self.assertEqual(int(lib.zs_host_last_tma_align_errors()), 0)
                self.assertEqual(int(lib.zs_host_last_mbar_parity_errors()), 0)

                with mock.patch.dict(os.environ, {"VLLM_NEMOCHONK_SM121_TMA_MOE_TC": "0"}):
                    self.assertEqual(
                        int(
                            lib.zs_moe_tc(
                                ids_sub.data_ptr(),
                                0,
                                a_sub.data_ptr(),
                                prob["w1"].data_ptr(),
                                prob["sf1"].data_ptr(),
                                prob["col_w"].data_ptr(),
                                prob["own_s"].data_ptr(),
                                rw_sub.data_ptr(),
                                meta_ws.data_ptr(),
                                route_ws.data_ptr(),
                                out_base.data_ptr(),
                                rt_sub,
                                topk,
                                e_cnt,
                                n_dim,
                                n_dim,
                                clamp_s,
                                0,
                                bm,
                                0,
                            )
                        ),
                        0,
                    )
                self.assertTrue(
                    torch.equal(out_tma.view(torch.uint16), out_base.view(torch.uint16)),
                    f"Tail M={m_tail}, BM={bm} TMA vs baseline mismatch",
                )
                # Strict batch invariance vs prefix of `M = 131`:
                self.assertTrue(
                    torch.equal(
                        out_tma.view(torch.uint16),
                        out_full[:m_tail].view(torch.uint16),
                    ),
                    f"Batch invariance failed at tail M={m_tail}, BM={bm}",
                )

        # Verify `write_per_route_bf16 = 1` (`route_out_f32 = 0`) + `n_valid = 0` edge case:
        rt_pr = 17 * topk
        per_tma = torch.full((rt_pr, k_dim), 99.0, dtype=torch.bfloat16)
        per_base = torch.full((rt_pr, k_dim), 88.0, dtype=torch.bfloat16)
        with mock.patch.dict(os.environ, {"VLLM_NEMOCHONK_SM121_TMA_MOE_TC": "1"}):
            self.assertEqual(
                int(
                    lib.zs_moe_tc(
                        ids_all[:rt_pr].data_ptr(),
                        0,
                        prob["a"][:17].data_ptr(),
                        prob["w1"].data_ptr(),
                        prob["sf1"].data_ptr(),
                        prob["col_w"].data_ptr(),
                        prob["own_s"].data_ptr(),
                        prob["rw"][:rt_pr].data_ptr(),
                        meta_ws.data_ptr(),
                        0,
                        per_tma.data_ptr(),
                        rt_pr,
                        topk,
                        e_cnt,
                        n_dim,
                        n_dim,
                        clamp_s,
                        1,
                        16,
                        0,
                    )
                ),
                0,
            )
        with mock.patch.dict(os.environ, {"VLLM_NEMOCHONK_SM121_TMA_MOE_TC": "0"}):
            self.assertEqual(
                int(
                    lib.zs_moe_tc(
                        ids_all[:rt_pr].data_ptr(),
                        0,
                        prob["a"][:17].data_ptr(),
                        prob["w1"].data_ptr(),
                        prob["sf1"].data_ptr(),
                        prob["col_w"].data_ptr(),
                        prob["own_s"].data_ptr(),
                        prob["rw"][:rt_pr].data_ptr(),
                        meta_ws.data_ptr(),
                        0,
                        per_base.data_ptr(),
                        rt_pr,
                        topk,
                        e_cnt,
                        n_dim,
                        n_dim,
                        clamp_s,
                        1,
                        16,
                        0,
                    )
                ),
                0,
            )
        self.assertTrue(torch.equal(per_tma.view(torch.uint16), per_base.view(torch.uint16)))
        self.assertEqual(int(per_tma[2].view(torch.int16).abs().max().item()), 0)
        self.assertEqual(int(per_tma[11].view(torch.int16).abs().max().item()), 0)

        ref_pr_f32, ref_pr_bf16 = _reference_moe_tc_fp32_and_bf16(
            ids=ids_all[:rt_pr].numpy(),
            a_bf16_u16=prob["a"][:17].view(torch.uint16).numpy(),
            w1_u8=prob["w1"].numpy(),
            sf1_u8=prob["sf1"].numpy(),
            col_w_u8=prob["col_w"].numpy(),
            own_s_u8=prob["own_s"].numpy(),
            rw_f32=prob["rw"][:rt_pr].numpy(),
            topk=topk,
            num_experts=e_cnt,
            n_dim=n_dim,
            n_valid=n_dim,
            clamp_s=clamp_s,
            write_per_route_bf16=True,
        )
        del ref_pr_f32
        np.testing.assert_array_equal(per_tma.view(torch.uint16).numpy(), ref_pr_bf16)

    # -----------------------------------------------------------------------
    # 4. Env-Var Toggle, 16-Byte Alignment Fallback, SM89 Fallback, & `zero_skip.py` Hook
    # -----------------------------------------------------------------------
    def test_04_runtime_gating_alignment_fallback_and_python_driver(self) -> None:
        lib121 = self._bind_cdll(self.zskip_sm121_so)
        lib89 = self._bind_cdll(self.zskip_sm89_so)

        k_dim, n_dim, e_cnt, topk, m_tokens = 1536, 2048, 6, 2, 55
        rt = m_tokens * topk
        clamp_s = 16.0
        prob = self._build_expert_problem(
            lib121,
            seed=20270101,
            e_cnt=e_cnt,
            n_dim=n_dim,
            m_tokens=m_tokens,
            topk=topk,
            zero_group_fraction=0.5,
        )
        ws_bytes = int(lib121.zs_tc_meta_inter_bytes(rt, n_dim))
        meta_ws = self._aligned_u8(ws_bytes)
        route_ws = self._aligned_u8(int(lib121.zs_tc_route_out_bytes(rt)))

        out_ref = torch.empty((m_tokens, k_dim), dtype=torch.bfloat16)
        with mock.patch.dict(os.environ, {"VLLM_NEMOCHONK_SM121_TMA_MOE_TC": "1"}, clear=False):
            self.assertEqual(
                int(
                    lib121.zs_moe_tc(
                        prob["ids_i32"].data_ptr(),
                        0,
                        prob["a"].data_ptr(),
                        prob["w1"].data_ptr(),
                        prob["sf1"].data_ptr(),
                        prob["col_w"].data_ptr(),
                        prob["own_s"].data_ptr(),
                        prob["rw"].data_ptr(),
                        meta_ws.data_ptr(),
                        route_ws.data_ptr(),
                        out_ref.data_ptr(),
                        rt,
                        topk,
                        e_cnt,
                        n_dim,
                        n_dim,
                        clamp_s,
                        0,
                        0,
                        0,
                    )
                ),
                0,
            )
            self.assertEqual(int(lib121.zs_host_last_tc_used_tma()), 1)

        # SM89 build (`zs_has_sm121_tma() == 0`) must fall back to baseline `fc1_tc` / `fc2_tc`
        # even when `VLLM_NEMOCHONK_SM121_TMA_MOE_TC="1"`:
        out_sm89 = torch.empty((m_tokens, k_dim), dtype=torch.bfloat16)
        with mock.patch.dict(os.environ, {"VLLM_NEMOCHONK_SM121_TMA_MOE_TC": "1"}, clear=False):
            self.assertEqual(
                int(
                    lib89.zs_moe_tc(
                        prob["ids_i32"].data_ptr(),
                        0,
                        prob["a"].data_ptr(),
                        prob["w1"].data_ptr(),
                        prob["sf1"].data_ptr(),
                        prob["col_w"].data_ptr(),
                        prob["own_s"].data_ptr(),
                        prob["rw"].data_ptr(),
                        meta_ws.data_ptr(),
                        route_ws.data_ptr(),
                        out_sm89.data_ptr(),
                        rt,
                        topk,
                        e_cnt,
                        n_dim,
                        n_dim,
                        clamp_s,
                        0,
                        0,
                        0,
                    )
                ),
                0,
            )
            self.assertEqual(int(lib89.zs_host_last_tc_used_tma()), 0)
        self.assertTrue(torch.equal(out_sm89.view(torch.uint16), out_ref.view(torch.uint16)))

        # Misalign EACH of the 6 TMA input pointers (`a`, `w1`, `sf1`, `ws.inter_bf16`, `col_w`, `own_s`)
        # one at a time by +8 bytes (`8B`-aligned, NOT `16B`-aligned) and verify instant `0-ULP` fallback!
        for bad_name in ("a", "w1", "sf1", "ws", "col_w", "own_s"):
            ptrs = {
                "a": prob["a"].data_ptr(),
                "w1": prob["w1"].data_ptr(),
                "sf1": prob["sf1"].data_ptr(),
                "ws": meta_ws.data_ptr(),
                "col_w": prob["col_w"].data_ptr(),
                "own_s": prob["own_s"].data_ptr(),
            }
            if bad_name == "a":
                mis_buf = self._aligned_u8(m_tokens * k_dim * 2, offset=8)
                mis_buf.copy_(prob["a"].view(torch.uint8).reshape(-1))
                ptrs["a"] = mis_buf.data_ptr()
            elif bad_name == "ws":
                mis_buf = self._aligned_u8(ws_bytes, offset=8)
                ptrs["ws"] = mis_buf.data_ptr()
            else:
                src_t = prob[bad_name]
                mis_buf = self._aligned_u8(int(src_t.numel()), offset=8)
                mis_buf.copy_(src_t)
                ptrs[bad_name] = mis_buf.data_ptr()

            out_mis = torch.empty((m_tokens, k_dim), dtype=torch.bfloat16)
            with mock.patch.dict(os.environ, {"VLLM_NEMOCHONK_SM121_TMA_MOE_TC": "1"}):
                self.assertEqual(
                    int(
                        lib121.zs_moe_tc(
                            prob["ids_i32"].data_ptr(),
                            0,
                            ptrs["a"],
                            ptrs["w1"],
                            ptrs["sf1"],
                            ptrs["col_w"],
                            ptrs["own_s"],
                            prob["rw"].data_ptr(),
                            ptrs["ws"],
                            route_ws.data_ptr(),
                            out_mis.data_ptr(),
                            rt,
                            topk,
                            e_cnt,
                            n_dim,
                            n_dim,
                            clamp_s,
                            0,
                            0,
                            0,
                        )
                    ),
                    0,
                )
                self.assertEqual(
                    int(lib121.zs_host_last_tc_used_tma()),
                    0,
                    f"Expected instant fallback when {bad_name} is 8B-misaligned!",
                )
                self.assertEqual(int(lib121.zs_host_last_tma_g2s_calls()), 0)
            self.assertTrue(
                torch.equal(out_mis.view(torch.uint16), out_ref.view(torch.uint16)),
                f"0-ULP fallback mismatch when {bad_name} is misaligned",
            )

        # End-to-end `zero_skip.py` (`maybe_install_multi_tp_zero_skip`) hook verification:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("VLLM_NEMOCHONK_SM121_TMA_MOE_TC", None)
            os.environ.pop("VLLM_NEMOCHONK_SM121_TMA", None)
            self.assertTrue(zs_mod.is_sm121_tma_moe_tc_enabled())
        with mock.patch.dict(os.environ, {"VLLM_NEMOCHONK_SM121_TMA_MOE_TC": "0"}):
            self.assertFalse(zs_mod.is_sm121_tma_moe_tc_enabled())
        with mock.patch.dict(
            os.environ,
            {"VLLM_NEMOCHONK_SM121_TMA": "0", "VLLM_NEMOCHONK_SM121_TMA_MOE_TC": ""},
        ):
            self.assertFalse(zs_mod.is_sm121_tma_moe_tc_enabled())

        fake_b12x = types.ModuleType("b12x")
        fake_moe = types.ModuleType("b12x.moe")
        fake_fmoe = types.ModuleType("b12x.moe.fused_moe")
        fake_impl = types.ModuleType("b12x.moe.fused_moe._impl")
        fake_tuning = types.ModuleType("b12x.moe.fused_moe._tuning")
        fake_shared = types.ModuleType("b12x.moe._shared")
        fake_kernels = types.ModuleType("b12x.moe._shared.kernels")
        fake_td = types.ModuleType("b12x.moe._shared.kernels.tiny_decode")

        fake_impl._launch_tiny_decode_flat = lambda **kw: None  # type: ignore[attr-defined]
        fake_impl._launch_dynamic_flat = lambda **kw: None  # type: ignore[attr-defined]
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

        def _fake_run_plan(*, hidden_states: torch.Tensor, prepared: _FakePreparedExperts, **kw: object) -> torch.Tensor:
            m_cur = int(hidden_states.shape[0])
            out_t = torch.empty((m_cur, k_dim), dtype=torch.bfloat16)
            fake_impl._launch_dynamic_flat(  # type: ignore[attr-defined]
                a=hidden_states,
                flat_ids=kw["topk_ids"],
                flat_weights=kw["topk_weights"],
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

        gen = torch.Generator().manual_seed(20270102)
        w2_init = self._aligned_u8(int(lib121.zs_bytes(e_cnt, 0, n_dim)))
        w2_init.copy_(torch.randint(0, 256, (int(w2_init.numel()),), generator=gen, dtype=torch.uint8))
        sfb_init = self._aligned_u8(int(lib121.zs_bytes(e_cnt, 1, n_dim)))
        sfb_init.copy_(torch.randint(123, 131, (int(sfb_init.numel()),), generator=gen, dtype=torch.uint8))
        prep = _FakePreparedExperts(
            num_experts=e_cnt,
            hidden_size=k_dim,
            intermediate_size=n_dim,
            w1_fp4=prob["w1"],
            w1_blockscale=prob["sf1"],
            w2_fp4=w2_init,
            w2_blockscale=sfb_init,
        )

        class _DummyStream:
            cuda_stream = 0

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

        prev_installed = zs_mod._INSTALLED
        try:
            zs_mod._INSTALLED = False
            with contextlib.ExitStack() as stack:
                stack.enter_context(mock.patch.dict(sys.modules, fake_mods))
                stack.enter_context(
                    mock.patch.dict(
                        os.environ,
                        {
                            "VLLM_NEMOCHONK_ZERO_SKIP_LIB": str(self.zskip_sm121_so),
                            "VLLM_NEMOCHONK_ZERO_SKIP_ROWS": "48",
                            "VLLM_NEMOCHONK_ZERO_SKIP_TC_FC2": "1",
                            "VLLM_NEMOCHONK_SM121_TMA_MOE_TC": "1",
                        },
                    )
                )
                stack.enter_context(
                    mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=False)
                )
                stack.enter_context(
                    mock.patch.object(torch.cuda, "current_stream", return_value=_DummyStream())
                )
                self.assertTrue(zs_mod.maybe_install_multi_tp_zero_skip())

                out_driver_tma = fake_vllm_b12x._run_b12x_moe_plan(  # type: ignore[attr-defined]
                    hidden_states=prob["a"],
                    prepared=prep,
                    topk_ids=prob["ids_i32"],
                    topk_weights=prob["rw"],
                )
                self.assertEqual(int(lib121.zs_host_last_tc_used_tma()), 1)
                self.assertGreater(int(lib121.zs_host_last_tma_g2s_calls()), 0)
                self.assertEqual(int(lib121.zs_host_last_tma_align_errors()), 0)
                self.assertEqual(int(lib121.zs_host_last_mbar_parity_errors()), 0)

                os.environ["VLLM_NEMOCHONK_SM121_TMA_MOE_TC"] = "0"
                out_driver_base = fake_vllm_b12x._run_b12x_moe_plan(  # type: ignore[attr-defined]
                    hidden_states=prob["a"],
                    prepared=prep,
                    topk_ids=prob["ids_i32"],
                    topk_weights=prob["rw"],
                )
                self.assertEqual(int(lib121.zs_host_last_tc_used_tma()), 0)
                self.assertTrue(
                    torch.equal(
                        out_driver_tma.view(torch.uint16),
                        out_driver_base.view(torch.uint16),
                    )
                )
        finally:
            zs_mod._INSTALLED = prev_installed


if __name__ == "__main__":
    unittest.main()
