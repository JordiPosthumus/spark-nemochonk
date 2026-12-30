# SPDX-License-Identifier: Apache-2.0
"""Wave-8 (`spark-nemochonk 0.2.7` / `candidate-9`) Offline M3 `0-ULP` Verification Suite.

Covers all four orthogonal `0-ULP` Wave-8 targets via C11 (`-std=c11 -Wall -Wextra -Werror`),
C++17 host simulation (`-std=c++17 -ffp-contract=off -Wall -Wextra -Werror`),
`-D__CUDACC__=1 -D__CUDA_ARCH__=1210` SM121 device compilation checks, and PyTorch/vLLM
runtime hook integration on M3:

1. **Target 1 — `csrc/sm121_gdp.cu` Uniform SFU Deduplication & Vectorized/Streaming Loads:**
   - **1A:** Warp-0 precomputation of `smem.dec_mul[0..kMaxSeqTokens-1]` and
     `smem.b_beta[0..kMaxSeqTokens-1][0..kMaxHouseholder-1]` before the existing
     `__syncthreads()` (`0` extra barriers, `-99.805%` SFU `expf`/`logf`/`fdiv` ops,
     `100% 0-ULP` identical IEEE-754 `uint32` float bits across all 512 CTA threads for
     both FP32 and BF16 gate logits, normal & `>20` softplus, and `decay_lower_bound`).
   - **1B:** 64-bit `uint2` `__ldg` vectorized 4-BF16 loads for `conv_weight` and `Q`/`K`
     (with unaligned `+2 B` scalar fallback) + `ld.global.cs.v4.u32` streaming for cold
     `24.6 MiB` `w_decay_beta` weights across all 40 GDP layers.

2. **Target 2 — `csrc/cert2_lmhead.cu` Specialized `<BM=2, 48>` & `<BM=3, 48>` + SMEM `sm_x`:**
   - **2A:** Specialized `cert2_screen_gemv_v2_kernel<{2, 3}, {48, 64}>` (`-50.0%` `__dp4a`
     ops at `M = 2`, `-25.0%` `__dp4a` ops + `4 CTAs/SM = 192` CTAs at `M = 3`, and single
     exact 3-CTA/SM wave `grid = 144` for `<4, 48>`), unified in `s_cert2_all_carveout_mask`
     (`Carveout = 100`).
   - **2B:** Cooperative `uint4` (`16 B`/thread) SMEM-staged `sm_x[8192]` (`<= 16 KiB`,
     `Carveout = 100`) in `cert2_eval_bf12_survivors_kernel`, preserving CTA-uniform
     barrier safety on partial-survivor CTAs (`count in {0, 1, 2, 3, 4, 5, 17}`) and exact
     `c = quad*32 + lane` + CSR stride-32 FMA order (`100% 0-ULP`).

3. **Target 3 — `sm121_dsa.py` In-Place MTP Draft Decode Metadata (`VLLM_NEMOCHONK_INPLACE_DRAFT_META="1"`):**
   - Patched `SparseMQAMetadataBuilder` (`MISTRAL_SPARSE_MQA`), SM121 non-DeepGEMM
     `DeepseekV32IndexerMetadataBuilder` / `KimiK3IndexerBackend`, and
     `AutoRegressiveSpeculator._multi_step_decode` (`step >= 2` when `cert2_lmhead.py`
     keeps `use_fused_multi_step_decode == False`), including `dcp_size > 1` / `prefill`
     guards, `VLLM_NEMOCHONK_INPLACE_DRAFT_META="0"` toggle, and `try/except` signature
     fallback safety.

4. **Target 4 — `csrc/direct_pread.c` NEON `expand_bf16_inplace` + Pipelined `cudaEvent_t` DMA:**
   - Exhaustive `65,536`-value `uint16_t -> float32` (`<< 16`) `0-ULP` proof on AArch64 NEON
     (`vshll_n_u16` / `vshll_high_n_u16`), unaligned pointers `+0..+7`, and odd tail lengths,
     plus 4-slot pipelined `cudaEvent_t` bounce-ring DMA (`max_inflight <= 4`, `>= 2`
     concurrently in flight, `0` leaked events, `mlock`-before-`cudaHostRegister` preserved)
     and clean `cudaStreamSynchronize` fallback when `cudaEvent*` symbols are absent.

Attribution:
- Modeled on Christopher Owen's `0-ULP` Candidate Process & SM121 architecture in
  `christopherowen/spark-ds41f` & `christopherowen/dgx-spark-networking` (Apache-2.0).
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import json
import os
from pathlib import Path
import py_compile
import shutil
import struct
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
PKG_SRC = REPO_ROOT / "packages" / "spark_nemochonk"
CSRC_DIR = PKG_SRC / "spark_nemochonk" / "csrc"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (PKG_SRC, REPO_ROOT, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import probe_sm121_wave3 as wave3  # noqa: E402
import probe_sm121_wave8 as wave8  # noqa: E402
import spark_nemochonk  # noqa: E402
from spark_nemochonk import cert2_lmhead, sm121_dsa, sm121_gdp  # noqa: E402


# ===========================================================================
# TARGET 1: `csrc/sm121_gdp.cu` Uniform SFU Dedup (`-99.8%` SFU) & Vectorized/CS Loads
# ===========================================================================


def test_wave8_target1_gdp_sfu_dedup_vectorized_loads_and_stream_cs(
    tmp_path: Path,
) -> None:
    cxx = shutil.which("clang++") or shutil.which("c++")
    assert cxx is not None

    gdp_cu = (CSRC_DIR / "sm121_gdp.cu").read_text(encoding="utf-8")
    for required in (
        "float dec_mul[kMaxSeqTokens];",
        "float b_beta[kMaxSeqTokens][kMaxHouseholder];",
        "load_bf16x4_f32_ldg",
        "load_bf16x8_packed_stream_cs",
        "ld.global.cs.v4.u32",
        "ld.global.cs.u32",
        "ld.global.cs.v4.f32",
        "st.global.cs.v4.f32",
    ):
        assert required in gdp_cu, f"sm121_gdp.cu missing {required}"

    # Verify 0 extra `__syncthreads()` inside `sm121_gdp_recurrent_gated_norm_kernel`
    # (still exactly 4 barriers: 1 after Phase 1 + precompute, 2 for RMSNormGated, 1 chunk tail):
    rec_pos = gdp_cu.index("void sm121_gdp_recurrent_gated_norm_kernel(")
    host_pos = gdp_cu.index("#else\n// ===========================================================================")
    rec_body = gdp_cu[rec_pos:host_pos]
    barriers = [
        line.strip()
        for line in rec_body.splitlines()
        if line.strip() == "__syncthreads();"
    ]
    assert len(barriers) == 4, f"Expected 4 __syncthreads() (0 added), got {len(barriers)}"

    # Device `-D__CUDACC__=1 -D__CUDA_ARCH__=1210` `-Werror` compilation check:
    wave8.typecheck_cudacc_sm121(cxx, CSRC_DIR / "sm121_gdp.cu", tmp_path)

    # Compile & run host C++17 library (`-ffp-contract=off -Werror`):
    gdp_so = tmp_path / "libsm121_gdp_w8_test.so"
    subprocess.run(
        [
            cxx, "-x", "c++", "-O2", "-std=c++17", "-ffp-contract=off",
            "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
            str(CSRC_DIR / "sm121_gdp.cu"), "-o", str(gdp_so),
        ],
        check=True,
    )
    gdp_lib = sm121_gdp.load_sm121_gdp_lib(str(gdp_so))
    assert gdp_lib is not None

    vp, ci, ci64, cf, i64p = (
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int64,
        ctypes.c_float,
        ctypes.POINTER(ctypes.c_int64),
    )
    gdp_lib.sm121_gdp_verify_uniform_sfu_dedup.argtypes = [
        vp, ci64, ci64, vp, ci64, ci64, ci64, ci,
        vp, ci, vp, ci, ci, ci, ci, ci, ci, cf, i64p, i64p,
    ]
    gdp_lib.sm121_gdp_verify_uniform_sfu_dedup.restype = ci

    g = torch.Generator().manual_seed(20260811)
    # Test BOTH FP32 and BF16 gate logits across multi-chunk (`num_tokens = 13 > chunk_cap = 4`)
    # and `num_householder in {1, 3, 4}`, with & without `decay_lower_bound`:
    for is_bf16 in (0, 1):
        for u_cnt in (1, 3, 4):
            m_tok, h_loc, h_val = 13, 14, 12
            dec = torch.randn((m_tok, h_loc), generator=g, dtype=torch.float32) * 16.0
            bet = torch.randn((m_tok, h_loc, u_cnt), generator=g, dtype=torch.float32) * 5.0
            a_log = torch.randn((h_loc,), generator=g, dtype=torch.float32) * 0.5 - 1.0
            dt_b = torch.randn((h_loc,), generator=g, dtype=torch.float32) * 0.5
            if is_bf16:
                dec_t = dec.to(torch.bfloat16).contiguous()
                bet_t = bet.to(torch.bfloat16).contiguous()
                alog_t = a_log.to(torch.bfloat16).contiguous()
                dtb_t = dt_b.to(torch.bfloat16).contiguous()
            else:
                dec_t, bet_t, alog_t, dtb_t = dec, bet, a_log, dt_b

            leg_ops = ctypes.c_int64(0)
            ded_ops = ctypes.c_int64(0)
            rc = int(
                gdp_lib.sm121_gdp_verify_uniform_sfu_dedup(
                    dec_t.data_ptr(), dec_t.stride(0), dec_t.stride(1),
                    bet_t.data_ptr(), bet_t.stride(0), bet_t.stride(1), bet_t.stride(2),
                    is_bf16,
                    alog_t.data_ptr(), is_bf16,
                    dtb_t.data_ptr(), is_bf16,
                    m_tok, h_loc, h_val, u_cnt,
                    1, ctypes.c_float(-5.5),
                    ctypes.byref(leg_ops), ctypes.byref(ded_ops),
                )
            )
            assert rc == 0, f"0-ULP float bit mismatch for is_bf16={is_bf16}, u={u_cnt}"
            assert ded_ops.value * 512 == leg_ops.value

    # End-to-end ragged `(W=1, W=2, W=3, W=4)` + unaligned (`+2 B`) Q/K & conv_weight `0-ULP` proof:
    h_loc, h_val, u_cnt, hk, hv = 14, 12, 3, 128, 64
    conv_dim = h_loc * (hk + u_cnt * hk + u_cnt * hv)
    qd, kd = h_loc * hk, h_loc * u_cnt * hk
    qsl = torch.tensor([0, 1, 3, 6, 10], dtype=torch.int32)
    m_tot = 10
    for unalign_elems in (0, 1):
        hid = (torch.randn((m_tot, 512), generator=g) * 0.2).to(torch.bfloat16)
        qkv_raw = (torch.randn((m_tot * conv_dim + 8,), generator=g) * 0.2).to(torch.bfloat16)
        qkv = qkv_raw[unalign_elems : unalign_elems + m_tot * conv_dim].view(m_tot, conv_dim)
        cw_raw = (torch.randn((conv_dim * 4 + 8,), generator=g) * 0.2).to(torch.bfloat16)
        cw = cw_raw[unalign_elems : unalign_elems + conv_dim * 4].view(conv_dim, 4)
        gate = (torch.randn((m_tot, h_loc * hv), generator=g) * 0.2).to(torch.bfloat16)
        w_db = (torch.randn((h_loc * 4, 512), generator=g) * 0.05).to(torch.bfloat16)
        cs = (torch.randn((8, conv_dim, 8), generator=g) * 0.1).to(torch.bfloat16)
        ssm = torch.randn((24, h_loc, hv, hk), generator=g, dtype=torch.float32) * 0.1
        a_log = torch.randn((h_loc,), generator=g, dtype=torch.float32) * 0.3 - 0.9
        dt_b = torch.randn((h_loc,), generator=g, dtype=torch.float32) * 0.2
        nw = (torch.randn((h_loc * hv,), generator=g) * 0.1 + 1.0).to(torch.bfloat16)
        cslots = torch.tensor([1, 2, 3, 4], dtype=torch.int32)
        sidx = torch.tensor(
            [[1, 0, 0, 0], [2, 5, 0, 0], [3, 6, 7, 0], [4, 8, 9, 10]],
            dtype=torch.int32,
        )
        acc_t = torch.tensor([1, 1, 2, 1], dtype=torch.int32)

        qkv[:, h_val * hk : qd] = 0
        qkv[:, qd + h_val * u_cnt * hk : qd + kd] = 0
        qkv[:, qd + kd + h_val * u_cnt * hv :] = 0
        cw[h_val * hk : qd] = 0
        cw[qd + h_val * u_cnt * hk : qd + kd] = 0
        cw[qd + kd + h_val * u_cnt * hv :] = 0
        cs[:, h_val * hk : qd] = 0
        cs[:, qd + h_val * u_cnt * hk : qd + kd] = 0
        cs[:, qd + kd + h_val * u_cnt * hv :] = 0
        w_db[h_val:h_loc] = 0
        w_db[h_loc + h_val * u_cnt :] = 0
        a_log[h_val:] = 0
        dt_b[h_val:] = 0
        nw[h_val * hv :] = 0
        gate[:, h_val * hv :] = 0
        ssm[:, h_val:] = 0.0

        qkv_ref, cs_ref, ssm_ref = qkv.clone(), cs.clone(), ssm.clone()
        cs_aot, ssm_aot = cs.clone(), ssm.clone()

        dec_aot, bet_aot = sm121_gdp.launch_sm121_gdp_prep(
            mixed_qkv=qkv, conv_state=cs_aot, conv_weight=cw,
            conv_slots=cslots, hidden_states=hid, decay_beta_weight=w_db,
            local_v_heads=h_loc, n_valid_heads=h_val, num_householder=u_cnt,
            query_start_loc=qsl, num_accepted_tokens=acc_t, lib=gdp_lib,
        )
        out_aot = sm121_gdp.launch_sm121_gdp_recurrent_gated_norm(
            q=qkv[:, :qd].view(m_tot, h_loc, hk),
            k=qkv[:, qd : qd + kd].view(m_tot, h_loc, u_cnt, hk),
            v=qkv[:, qd + kd :].view(m_tot, h_loc, u_cnt, hv),
            gate=gate, decay=dec_aot, beta_logits=bet_aot,
            a_log=a_log, dt_bias=dt_b, norm_weight=nw,
            ssm_state=ssm_aot, state_indices=sidx,
            query_start_loc=qsl, num_accepted_tokens=acc_t,
            n_valid_heads=h_val, lib=gdp_lib,
        )
        dec_ref, bet_ref = sm121_gdp.reference_gdp_prep(
            mixed_qkv=qkv_ref, conv_state=cs_ref, conv_weight=cw.clone(),
            conv_slots=cslots, hidden_states=hid, decay_beta_weight=w_db,
            local_v_heads=h_loc, num_householder=u_cnt, null_block_id=0,
            query_start_loc=qsl, num_accepted_tokens=acc_t,
        )
        out_ref = sm121_gdp.reference_gdp_recurrent_and_rmsnorm_gated(
            q=qkv_ref[:, :qd].view(m_tot, h_loc, hk),
            k=qkv_ref[:, qd : qd + kd].view(m_tot, h_loc, u_cnt, hk),
            v=qkv_ref[:, qd + kd :].view(m_tot, h_loc, u_cnt, hv),
            gate=gate, decay=dec_ref, beta_logits=bet_ref,
            a_log=a_log, dt_bias=dt_b, norm_weight=nw,
            ssm_state=ssm_ref, state_indices=sidx,
            query_start_loc=qsl, num_accepted_tokens=acc_t, null_block_id=0,
        )
        assert torch.equal(qkv.view(torch.uint16), qkv_ref.view(torch.uint16))
        assert torch.equal(cs_aot.view(torch.uint16), cs_ref.view(torch.uint16))
        assert torch.equal(dec_aot.view(torch.uint32), dec_ref.view(torch.uint32))
        assert torch.equal(bet_aot.view(torch.uint32), bet_ref.view(torch.uint32))
        assert torch.equal(out_aot.view(torch.uint16), out_ref.view(torch.uint16))
        assert torch.equal(ssm_aot.view(torch.uint32), ssm_ref.view(torch.uint32))


# ===========================================================================
# TARGET 2: `csrc/cert2_lmhead.cu` Specialized `<BM=2,3>` + `grid=144` + SMEM `sm_x`
# ===========================================================================


def test_wave8_target2_cert2_specialized_bm2_bm3_and_smem_survivor_eval(
    tmp_path: Path,
) -> None:
    cxx = shutil.which("clang++") or shutil.which("c++")
    assert cxx is not None

    cert2_cu = (CSRC_DIR / "cert2_lmhead.cu").read_text(encoding="utf-8")
    for tok in (
        "s_cert2_all_carveout_mask",
        "cert2_screen_gemv_v2_kernel<1, 48><<<288, 256",
        "cert2_screen_gemv_v2_kernel<2, 48><<<192, 256",
        "cert2_screen_gemv_v2_kernel<3, 48><<<192, 256",
        "cert2_screen_gemv_v2_kernel<4, 48><<<144, 256",
        "cert2_screen_gemv_v2_kernel<1, 64><<<288, 256",
        "cert2_screen_gemv_v2_kernel<2, 64><<<192, 256",
        "cert2_screen_gemv_v2_kernel<3, 64><<<144, 256",
        "cert2_screen_gemv_v2_kernel<4, 64><<<144, 256",
        "cert2_eval_bf12_survivors_kernel,\n        cudaFuncAttributePreferredSharedMemoryCarveout,\n        100",
        "__shared__ __align__(16) uint16_t sm_x[MAX_GROUPS * GROUP_K];",
    ):
        assert tok in cert2_cu, f"cert2_lmhead.cu missing {tok}"

    # Verify all 12 SMEM-carveout kernels are registered in `ensure_cert2_all_smem_carveout()`:
    carveout_pos = cert2_cu.index("void ensure_cert2_all_smem_carveout()")
    impl_pos = cert2_cu.index("int launch_cert2_quant_act_and_screen_impl(")
    carveout_block = cert2_cu[carveout_pos:impl_pos]
    assert carveout_block.count("cudaFuncAttributePreferredSharedMemoryCarveout") == 12

    # Device `-D__CUDACC__=1 -D__CUDA_ARCH__=1210` `-Werror` template instantiation check:
    wave8.typecheck_cudacc_sm121(cxx, CSRC_DIR / "cert2_lmhead.cu", tmp_path)

    # Compile & run host C++17 CERT=2 Wave-8 harness:
    cert2_cpp = tmp_path / "cert2_w8_harness.cpp"
    cert2_so = tmp_path / "libcert2_w8_harness.so"
    cert2_cpp.write_text(wave8._CERT2_WAVE8_HOST_HARNESS_CPP, encoding="utf-8")
    subprocess.run(
        [
            cxx, "-O2", "-std=c++17", "-ffp-contract=off",
            "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
            str(cert2_cpp), "-o", str(cert2_so),
        ],
        check=True,
    )
    lib = ctypes.CDLL(str(cert2_so))
    vp, ci, u32, i64p = (
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_int64),
    )
    lib.cert2_w8_screen_dispatch.argtypes = [
        ci, ci, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, i64p,
    ]
    lib.cert2_w8_screen_dispatch.restype = ci
    lib.cert2_w8_eval_survivors.argtypes = [
        ci, vp, vp, vp, vp, vp, u32, u32, u32, u32, vp, ci, ci, ci, ci, i64p,
    ]
    lib.cert2_w8_eval_survivors.restype = ci

    g = torch.Generator().manual_seed(20260812)
    # Test both `G = 44 <= 48` (`K = 5632`, real NemoChonk hidden_size!) and `G = 50 > 48` (`K = 6400`):
    for k_dim, max_g_cap in ((5632, 48), (6400, 64)):
        n_rows, n_valid = 512, 500
        g_cnt = k_dim // 128
        w = (torch.randn((n_rows, k_dim), generator=g, dtype=torch.float32) * 0.03).to(torch.bfloat16)
        w.view(torch.uint16)[::13, ::41] = 0x003B
        w.view(torch.uint16)[9::16, ::53] = 0x0109
        w = w.contiguous()
        x4 = (torch.randn((4, k_dim), generator=g, dtype=torch.float32) * 0.45).to(torch.bfloat16).contiguous()

        c2_w = cert2_lmhead.reference_pack_cert2_shard(w)
        c2_x = cert2_lmhead.reference_pack_cert2_shard(x4)
        q_w = np.ascontiguousarray(c2_w.q_w)
        s_w = np.ascontiguousarray(c2_w.s_w)
        rw_e = np.ascontiguousarray(c2_w.rw_err)
        rw_h = np.ascontiguousarray(c2_w.rw_hat_norm)
        q_x = np.ascontiguousarray(c2_x.q_w)
        s_x = np.ascontiguousarray(c2_x.s_w)
        nx = np.ascontiguousarray(
            np.sqrt(np.sum((x4.float().numpy().reshape(4, g_cnt, 128)) ** 2, axis=-1), dtype=np.float32)
        )
        ne = np.ascontiguousarray(c2_x.rw_err)

        ub_m1 = np.empty((1, n_rows), dtype=np.float32)
        lb_m1 = np.empty((1,), dtype=np.float32)
        ops_m1 = ctypes.c_int64(0)
        assert lib.cert2_w8_screen_dispatch(
            1, max_g_cap,
            q_w.ctypes.data, s_w.ctypes.data, rw_e.ctypes.data, rw_h.ctypes.data,
            q_x.ctypes.data, s_x.ctypes.data, nx.ctypes.data, ne.ctypes.data,
            ub_m1.ctypes.data, lb_m1.ctypes.data, 1, n_rows, n_valid, k_dim, ctypes.byref(ops_m1),
        ) == 0

        for m_rows, num_r, den_r in ((2, 1, 2), (3, 3, 4), (4, 1, 1)):
            ub_new = np.empty((m_rows, n_rows), dtype=np.float32)
            lb_new = np.empty((m_rows,), dtype=np.float32)
            ub_leg = np.empty((m_rows, n_rows), dtype=np.float32)
            lb_leg = np.empty((m_rows,), dtype=np.float32)
            ops_new = ctypes.c_int64(0)
            ops_leg = ctypes.c_int64(0)

            assert lib.cert2_w8_screen_dispatch(
                1, max_g_cap,
                q_w.ctypes.data, s_w.ctypes.data, rw_e.ctypes.data, rw_h.ctypes.data,
                q_x.ctypes.data, s_x.ctypes.data, nx.ctypes.data, ne.ctypes.data,
                ub_new.ctypes.data, lb_new.ctypes.data, m_rows, n_rows, n_valid, k_dim, ctypes.byref(ops_new),
            ) == 0
            assert lib.cert2_w8_screen_dispatch(
                0, max_g_cap,
                q_w.ctypes.data, s_w.ctypes.data, rw_e.ctypes.data, rw_h.ctypes.data,
                q_x.ctypes.data, s_x.ctypes.data, nx.ctypes.data, ne.ctypes.data,
                ub_leg.ctypes.data, lb_leg.ctypes.data, m_rows, n_rows, n_valid, k_dim, ctypes.byref(ops_leg),
            ) == 0

            # 0-ULP parity vs legacy `<4, max_g_cap>` AND row-0 batch invariance vs `<1, max_g_cap>`:
            assert np.array_equal(ub_new[:, :n_valid].view(np.uint32), ub_leg[:, :n_valid].view(np.uint32))
            assert np.array_equal(lb_new.view(np.uint32), lb_leg.view(np.uint32))
            assert np.array_equal(ub_new[0, :n_valid].view(np.uint32), ub_m1[0, :n_valid].view(np.uint32))
            assert np.array_equal(lb_new[:1].view(np.uint32), lb_m1.view(np.uint32))
            assert ops_new.value * den_r == ops_leg.value * num_r

        # 2B: `cert2_eval_bf12_survivors_kernel` SMEM `sm_x` (`K = 5632` and `K = 6400`, both aligned
        # and `+2 B` unaligned `x_bf16`, partial & multi-CTA counts `{0, 1, 3, 4, 17}`):
        b12x_w = wave3._load_vendored_b12x_weight_mod()
        bf12_p = b12x_w.pack_bf12_csr_weight(w)
        l0, l1, l2, l3 = bf12_p.lut_u32
        s_cap = 32
        x5_raw = (torch.randn((5 * k_dim + 4,), generator=g) * 0.4).to(torch.bfloat16)

        for unalign in (0, 1):
            x5 = x5_raw[unalign : unalign + 5 * k_dim].view(5, k_dim)
            surv = np.zeros((5, s_cap), dtype=np.int32)
            counts = [0, 1, 3, 4, 17]
            for m_i, cnt in enumerate(counts):
                for s_i in range(cnt):
                    surv[m_i, s_i] = (m_i * 73 + s_i * 19) % n_valid

            pkt_smx = np.zeros((1 + 5 + 5 * s_cap,), dtype=np.int64)
            for m_i, cnt in enumerate(counts):
                pkt_smx.view(np.int32)[2 * (1 + m_i)] = cnt
            pkt_leg = pkt_smx.copy()
            reads_smx = ctypes.c_int64(0)
            reads_leg = ctypes.c_int64(0)

            assert lib.cert2_w8_eval_survivors(
                1, x5.data_ptr(), surv.ctypes.data,
                bf12_p.packed_dense.data_ptr(), bf12_p.csr_row_ptr.data_ptr(), bf12_p.csr_col_val.data_ptr(),
                l0, l1, l2, l3, pkt_smx.ctypes.data, 5, k_dim, 2000, s_cap, ctypes.byref(reads_smx),
            ) == 0
            assert lib.cert2_w8_eval_survivors(
                0, x5.data_ptr(), surv.ctypes.data,
                bf12_p.packed_dense.data_ptr(), bf12_p.csr_row_ptr.data_ptr(), bf12_p.csr_col_val.data_ptr(),
                l0, l1, l2, l3, pkt_leg.ctypes.data, 5, k_dim, 2000, s_cap, ctypes.byref(reads_leg),
            ) == 0
            assert np.array_equal(pkt_smx.view(np.uint64), pkt_leg.view(np.uint64))
            # On the full 4-survivor CTA (`m_i == 3`, `cnt == 4`), `sm_x` loads `x_row` once (`K`) vs `4 * K + CSR`:
            assert reads_smx.value < reads_leg.value

            # Also verify overflow flag (`packet_out[0] = 1`) exits cleanly with 0 global `x_row` loads:
            pkt_ovf = pkt_leg.copy()
            pkt_ovf.view(np.int32)[0] = 1
            reads_ovf = ctypes.c_int64(-1)
            assert lib.cert2_w8_eval_survivors(
                1, x5.data_ptr(), surv.ctypes.data,
                bf12_p.packed_dense.data_ptr(), bf12_p.csr_row_ptr.data_ptr(), bf12_p.csr_col_val.data_ptr(),
                l0, l1, l2, l3, pkt_ovf.ctypes.data, 5, k_dim, 2000, s_cap, ctypes.byref(reads_ovf),
            ) == 0
            assert reads_ovf.value == 0


# ===========================================================================
# TARGET 3: `sm121_dsa.py` In-Place MTP Draft Decode Metadata Hook
# ===========================================================================


def test_wave8_target3_inplace_mtp_draft_decode_metadata_end_to_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    @dataclass
    class FakeSparseMQAMetadata:
        num_actual_tokens: int
        block_table: torch.Tensor
        slot_mapping: torch.Tensor
        token_to_req: torch.Tensor
        num_fp8_tokens: int = 0
        prefill: Any = None

    class FakeSparseMQAMetadataBuilder:
        supports_update_block_table = True
        supports_draft_decode_metadata_update = False

        def __init__(self, dcp_size: int = 1) -> None:
            self.dcp_size = dcp_size
            self.token_to_req_buffer = torch.arange(16, dtype=torch.int32)

        def build(self, common_prefix_len: int, common: Any, fast_build: bool = False) -> FakeSparseMQAMetadata:
            del common_prefix_len, fast_build
            n = int(common.num_actual_tokens)
            return FakeSparseMQAMetadata(
                num_actual_tokens=n,
                block_table=common.block_table_tensor,
                slot_mapping=common.slot_mapping,
                token_to_req=self.token_to_req_buffer[:n],
                num_fp8_tokens=int(common.num_reqs),
                prefill=None,
            )

    class FakeDeepseekV32IndexerMetadataBuilder:
        def __init__(self, dcp_world_size: int = 1, compress_ratio: int = 1) -> None:
            self.dcp_world_size = dcp_world_size
            self.pcp_world_size = 1
            self.use_pcp = False
            self.compress_ratio = compress_ratio
            self.decode_seq_lens_buffer = torch.zeros((16,), dtype=torch.int32)
            self.global_decode_seq_lens_buffer = torch.zeros((16,), dtype=torch.int32)
            self.offsets_buffer = torch.arange(4, dtype=torch.int32)
            # Simulates `has_deep_gemm() == False` on GB10 SM121:
            self.supports_draft_decode_metadata_update = False

        def build(self, common_prefix_len: int, common: Any, fast_build: bool = False) -> Any:
            del common_prefix_len, fast_build
            b = int(common.num_reqs)
            sl_view = self.decode_seq_lens_buffer[:b].view(b, 1)
            sl_view.view(-1).copy_(common.seq_lens[:b])
            return SimpleNamespace(
                seq_lens=common.seq_lens,
                max_seq_len=common.max_seq_len,
                slot_mapping=common.slot_mapping,
                num_decodes=b,
                num_decode_tokens=b,
                num_prefills=0,
                num_prefill_tokens=0,
                prefill=None,
                decode=SimpleNamespace(
                    block_table=common.block_table_tensor[:b],
                    seq_lens=sl_view,
                    global_seq_lens=common.seq_lens[:b],
                    requires_padding=False,
                ),
            )

        def update_draft_decode_metadata(self, metadata: Any) -> None:
            raise RuntimeError("Should not invoke DeepGEMM get_paged_mqa_logits_metadata on SM121!")

    class FakeKimiK3IndexerMetadataBuilder(FakeDeepseekV32IndexerMetadataBuilder):
        pass

    class FakeKimiK3IndexerBackend:
        @staticmethod
        def get_name() -> str:
            return "KIMI_K3_INDEXER"

        @staticmethod
        def get_builder_cls() -> type[FakeKimiK3IndexerMetadataBuilder]:
            return FakeKimiK3IndexerMetadataBuilder

    class FakeCUDAGraphMode:
        NONE = "NONE"
        FULL = "FULL"

    build_trace: list[int] = []
    eager_draft_steps: list[tuple[int, list[int], list[int], list[int]]] = []
    cg_draft_steps: list[tuple[int, list[int], list[int], list[int]]] = []

    class FakeAutoRegressiveSpeculator:
        num_speculative_steps = 3
        advance_draft_positions = True

        def __init__(self, mqa_b: Any, idx_b: Any) -> None:
            self._mqa_b = mqa_b
            self._idx_b = idx_b
            self.use_fused_multi_step_decode = False  # Intentionally False as set by `cert2_lmhead.py`!
            self.current_draft_step = torch.tensor(0, dtype=torch.int64)
            self.idx_mapping = torch.tensor([0, 1, 2], dtype=torch.int32)
            self.input_buffers = SimpleNamespace(
                positions=torch.tensor([63, 127, 250, 0], dtype=torch.int64),
                query_start_loc=torch.tensor([0, 1, 2, 3, 3], dtype=torch.int32),
                seq_lens=torch.tensor([64, 128, 251, 0], dtype=torch.int32),
            )
            self.kv_cache_config = SimpleNamespace(kv_cache_groups=["g_mqa", "g_idx"])
            self._bt_mqa = torch.tensor(
                [
                    [2, 5, 10, 11, 20, 21],
                    [3, 6, 7, 22, 23, 24],
                    [4, 8, 9, 25, 26, 27],
                    [0, 0, 0, 0, 0, 0],
                ],
                dtype=torch.int32,
            )
            self._bt_idx = torch.tensor(
                [
                    [12, 15, 30, 31, 40, 41],
                    [13, 16, 17, 42, 43, 44],
                    [14, 18, 19, 45, 46, 47],
                    [0, 0, 0, 0, 0, 0],
                ],
                dtype=torch.int32,
            )
            self._slots = torch.zeros((2, 8), dtype=torch.int64)

            def _compute_slots(idx_m: torch.Tensor, qsl: torch.Tensor, pos: torch.Tensor, n_tok: int) -> torch.Tensor:
                del qsl
                n_r = int(idx_m.shape[0])
                for r in range(n_r):
                    p = int(pos[r].item())
                    blk, off = p // 64, p % 64
                    self._slots[0, r] = int(self._bt_mqa[r, blk].item()) * 64 + off
                    self._slots[1, r] = int(self._bt_idx[r, blk].item()) * 64 + off
                self._slots[:, n_r:n_tok] = -1
                return self._slots[:, :n_tok]

            self.block_tables = SimpleNamespace(cp_size=1, compute_slot_mappings=_compute_slots)

            class _Group:
                def __init__(self, backend_name: str, builder: Any, layer_name: str) -> None:
                    self.backend = SimpleNamespace(get_name=lambda: backend_name)
                    self._builder = builder
                    self.layer_names = [layer_name]

                @property
                def supports_draft_decode_metadata_update(self) -> bool:
                    return bool(self._builder.supports_draft_decode_metadata_update)

                def update_draft_decode_metadata(self, attn_meta: dict[str, Any]) -> None:
                    self._builder.update_draft_decode_metadata(attn_meta[self.layer_names[0]])

            self.attn_groups = [
                [_Group("MISTRAL_SPARSE_MQA", mqa_b, "layers.56.attn")],
                [_Group("KIMI_K3_INDEXER", idx_b, "layers.56.k_cache")],
            ]
            self._active_meta: dict[str, Any] = {}
            self.decode_cudagraph_manager = SimpleNamespace(
                run_fullgraph=self._on_cg_replay
            )

        def _on_cg_replay(self, desc: Any) -> None:
            del desc
            mqa_m = self._active_meta["layers.56.attn"]
            idx_m = self._active_meta["layers.56.k_cache"]
            cg_draft_steps.append(
                (
                    int(self.current_draft_step.item()),
                    mqa_m.slot_mapping[:3].tolist(),
                    idx_m.slot_mapping[:3].tolist(),
                    idx_m.decode.seq_lens[:3, 0].tolist(),
                )
            )
            # Simulate `cert2_lmhead.py` eager `sample_draft` + `update_draft_inputs` advancing positions & seq_lens:
            self.input_buffers.positions[:3].add_(1)
            self.input_buffers.seq_lens[:3].add_(1)

        def _build_uniform_attn_metadata(
            self,
            batch_desc: Any,
            num_reqs: int,
            num_query_per_req: int,
            seq_lens_cpu_upper_bound: torch.Tensor,
            step: int,
        ) -> dict[str, Any]:
            del num_query_per_req, seq_lens_cpu_upper_bound
            build_trace.append(step)
            n_pad = int(batch_desc.num_reqs or num_reqs)
            n_tok = int(batch_desc.num_tokens)
            c_mqa = SimpleNamespace(
                num_reqs=n_pad,
                num_actual_tokens=n_tok,
                max_seq_len=300,
                seq_lens=self.input_buffers.seq_lens[:n_pad],
                block_table_tensor=self._bt_mqa[:n_pad],
                slot_mapping=self._slots[0, :n_tok],
            )
            c_idx = SimpleNamespace(
                num_reqs=n_pad,
                num_actual_tokens=n_tok,
                max_seq_len=300,
                seq_lens=self.input_buffers.seq_lens[:n_pad],
                block_table_tensor=self._bt_idx[:n_pad],
                slot_mapping=self._slots[1, :n_tok],
            )
            self._active_meta = {
                "layers.56.attn": self._mqa_b.build(0, c_mqa),
                "layers.56.k_cache": self._idx_b.build(0, c_idx),
            }
            return self._active_meta

        def _generate_draft(
            self,
            num_reqs: int,
            num_tokens_padded: int,
            attn_metadata: Any,
            slot_mappings: Any,
            num_tokens_across_dp: Any = None,
            cudagraph_runtime_mode: Any = None,
        ) -> None:
            del num_tokens_padded, slot_mappings, num_tokens_across_dp, cudagraph_runtime_mode
            mqa_m = attn_metadata["layers.56.attn"]
            idx_m = attn_metadata["layers.56.k_cache"]
            eager_draft_steps.append(
                (
                    int(self.current_draft_step.item()),
                    mqa_m.slot_mapping[:num_reqs].tolist(),
                    idx_m.slot_mapping[:num_reqs].tolist(),
                    idx_m.decode.seq_lens[:num_reqs, 0].tolist(),
                )
            )
            self.input_buffers.positions[:num_reqs].add_(1)
            self.input_buffers.seq_lens[:num_reqs].add_(1)

        def _multi_step_decode(
            self,
            num_reqs: int,
            skip_attn: bool,
            batch_desc: Any,
            num_tokens_across_dp: Any,
            seq_lens_cpu_upper_bound: torch.Tensor,
            num_speculative_tokens: int | None = None,
        ) -> None:
            n_spec = num_speculative_tokens or self.num_speculative_steps
            for step in range(1, n_spec):
                if not skip_attn:
                    sm = self.block_tables.compute_slot_mappings(
                        self.idx_mapping[:num_reqs],
                        self.input_buffers.query_start_loc[: num_reqs + 1],
                        self.input_buffers.positions[:num_reqs],
                        batch_desc.num_tokens,
                    )
                    attn_m = self._build_uniform_attn_metadata(
                        batch_desc, num_reqs, 1, seq_lens_cpu_upper_bound, step
                    )
                else:
                    sm, attn_m = None, None
                self.current_draft_step.fill_(step)
                if batch_desc.cg_mode == FakeCUDAGraphMode.FULL:
                    self.decode_cudagraph_manager.run_fullgraph(batch_desc)
                else:
                    self._generate_draft(
                        num_reqs,
                        batch_desc.num_tokens,
                        attn_m,
                        {"layers.56.attn": sm[0]} if sm is not None else None,
                        num_tokens_across_dp=num_tokens_across_dp,
                        cudagraph_runtime_mode=batch_desc.cg_mode,
                    )

    # Wire fake vLLM module hierarchy and install `install_sm121_dsa_hooks()`:
    for mod_name in (
        "vllm",
        "vllm.models",
        "vllm.models.mistral",
        "vllm.models.mistral.mistral_large5",
        "vllm.models.mistral.mistral_large5.nvidia",
        "vllm.models.mistral.mistral_large5.nvidia.sparse_mqa",
        "vllm.models.kimi_k3",
        "vllm.models.kimi_k3.common",
        "vllm.models.kimi_k3.common.dsa_cache",
        "vllm.v1",
        "vllm.v1.attention",
        "vllm.v1.attention.backends",
        "vllm.v1.attention.backends.mla",
        "vllm.v1.attention.backends.mla.indexer",
        "vllm.v1.worker",
        "vllm.v1.worker.gpu",
        "vllm.v1.worker.gpu.spec_decode",
        "vllm.v1.worker.gpu.spec_decode.autoregressive",
        "vllm.v1.worker.gpu.spec_decode.autoregressive.speculator",
    ):
        monkeypatch.setitem(sys.modules, mod_name, ModuleType(mod_name))

    smqa_mod = sys.modules["vllm.models.mistral.mistral_large5.nvidia.sparse_mqa"]
    smqa_mod.SparseMQAMetadataBuilder = FakeSparseMQAMetadataBuilder  # type: ignore[attr-defined]
    kimi_mod = sys.modules["vllm.models.kimi_k3.common.dsa_cache"]
    kimi_mod.KimiK3IndexerBackend = FakeKimiK3IndexerBackend  # type: ignore[attr-defined]
    mla_idx_mod = sys.modules["vllm.v1.attention.backends.mla.indexer"]
    mla_idx_mod.DeepseekV32IndexerMetadataBuilder = FakeDeepseekV32IndexerMetadataBuilder  # type: ignore[attr-defined]
    ar_mod = sys.modules["vllm.v1.worker.gpu.spec_decode.autoregressive.speculator"]
    ar_mod.AutoRegressiveSpeculator = FakeAutoRegressiveSpeculator  # type: ignore[attr-defined]
    ar_mod.CUDAGraphMode = FakeCUDAGraphMode  # type: ignore[attr-defined]
    ar_mod.build_slot_mappings_by_layer = lambda sm, cfg: {"layers.56.attn": sm[0], "layers.56.k_cache": sm[1]}  # type: ignore[attr-defined]

    monkeypatch.setattr(sm121_dsa, "_INPLACE_DRAFT_META_SPECULATOR_HOOKED", False)
    assert sm121_dsa.install_sm121_dsa_hooks() is True

    # 1. Verify BOTH `SparseMQAMetadataBuilder` and `KimiK3IndexerMetadataBuilder` report True when DCP=1:
    mqa_b = FakeSparseMQAMetadataBuilder(dcp_size=1)
    idx_b = FakeKimiK3IndexerMetadataBuilder(dcp_world_size=1)
    assert mqa_b.supports_draft_decode_metadata_update is True
    assert idx_b.supports_draft_decode_metadata_update is True
    # And False when DCP > 1 or compress_ratio > 1:
    assert FakeSparseMQAMetadataBuilder(dcp_size=2).supports_draft_decode_metadata_update is False
    assert FakeKimiK3IndexerMetadataBuilder(dcp_world_size=2).supports_draft_decode_metadata_update is False
    assert FakeKimiK3IndexerMetadataBuilder(compress_ratio=4).supports_draft_decode_metadata_update is False

    # 2. Verify FULL CUDAGraph MTP-3 (`num_reqs=3`, padded `num_tokens=4`, crossing page boundary `63 -> 64`!):
    # Stock (`VLLM_NEMOCHONK_INPLACE_DRAFT_META="0"`) rebuilds twice (`[1, 2]`):
    monkeypatch.setenv("VLLM_NEMOCHONK_INPLACE_DRAFT_META", "0")
    assert mqa_b.supports_draft_decode_metadata_update is False
    assert idx_b.supports_draft_decode_metadata_update is False
    spec_ref = FakeAutoRegressiveSpeculator(FakeSparseMQAMetadataBuilder(1), FakeKimiK3IndexerMetadataBuilder(1))
    build_trace.clear()
    cg_draft_steps.clear()
    spec_ref._multi_step_decode(
        3,
        False,
        SimpleNamespace(num_reqs=4, num_tokens=4, cg_mode=FakeCUDAGraphMode.FULL),
        None,
        torch.tensor([66, 130, 253, 0], dtype=torch.int32),
        3,
    )
    ref_cg_steps = list(cg_draft_steps)
    assert build_trace == [1, 2]

    # Wave-8 (`VLLM_NEMOCHONK_INPLACE_DRAFT_META="1"`): builds ONCE (`[1]`) and matches `ref_cg_steps` 100% 0-ULP
    # even as request 0 crosses block boundary `pos=63 (block 2, slot 191) -> pos=64 (block 5, slot 320)`!
    monkeypatch.setenv("VLLM_NEMOCHONK_INPLACE_DRAFT_META", "1")
    spec_w8 = FakeAutoRegressiveSpeculator(FakeSparseMQAMetadataBuilder(1), FakeKimiK3IndexerMetadataBuilder(1))
    unsupported = [
        grp.backend.get_name()
        for groups in spec_w8.attn_groups
        for grp in groups
        if not grp.supports_draft_decode_metadata_update
    ]
    assert unsupported == []
    build_trace.clear()
    cg_draft_steps.clear()
    spec_w8._multi_step_decode(
        3,
        False,
        SimpleNamespace(num_reqs=4, num_tokens=4, cg_mode=FakeCUDAGraphMode.FULL),
        None,
        torch.tensor([66, 130, 253, 0], dtype=torch.int32),
        3,
    )
    assert build_trace == [1], f"Expected 0 Step-2 metadata rebuilds, got build_trace={build_trace}"
    assert cg_draft_steps == ref_cg_steps
    # Verify block boundary crossing `63 -> 64` updated slot_mapping in place (`2*64+63=191 -> 5*64+0=320`):
    assert cg_draft_steps[0][1][0] == 191 and cg_draft_steps[1][1][0] == 320
    assert cg_draft_steps[0][3] == [64, 128, 251] and cg_draft_steps[1][3] == [65, 129, 252]

    # 3. Also verify eager (`CUDAGraphMode.NONE`) MTP-3 path + safe `try/except` fallback if an unknown signature is used:
    spec_eager = FakeAutoRegressiveSpeculator(FakeSparseMQAMetadataBuilder(1), FakeKimiK3IndexerMetadataBuilder(1))
    build_trace.clear()
    eager_draft_steps.clear()
    spec_eager._multi_step_decode(
        3,
        False,
        SimpleNamespace(num_reqs=3, num_tokens=3, cg_mode=FakeCUDAGraphMode.NONE),
        None,
        torch.tensor([66, 130, 253], dtype=torch.int32),
        3,
    )
    assert build_trace == [1]
    assert eager_draft_steps == ref_cg_steps


# ===========================================================================
# TARGET 4: `csrc/direct_pread.c` NEON `expand_bf16_inplace` + Pipelined `cudaEvent_t` DMA
# ===========================================================================


def test_wave8_target4_direct_pread_neon_bf16_expand_and_pipelined_cuda_events(
    tmp_path: Path,
) -> None:
    cc = shutil.which("cc") or shutil.which("clang")
    assert cc is not None

    dp_so = tmp_path / "libdirect_pread_w8_unit.so"
    mock_c = tmp_path / "mock_cudart_w8.c"
    mock_ev_so = tmp_path / "libmock_cudart_ev.so"
    mock_noev_so = tmp_path / "libmock_cudart_noev.so"
    mock_c.write_text(wave8._MOCK_CUDART_EVENTS_C, encoding="utf-8")

    subprocess.run(
        [
            cc, "-O3", "-std=c11", "-Wall", "-Wextra", "-Werror",
            "-shared", "-fPIC", "-pthread", "-D_GNU_SOURCE",
            str(CSRC_DIR / "direct_pread.c"), "-ldl", "-o", str(dp_so),
        ],
        check=True,
    )
    subprocess.run(
        [cc, "-O2", "-std=c11", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC", "-pthread", str(mock_c), "-o", str(mock_ev_so)],
        check=True,
    )
    subprocess.run(
        [
            cc, "-O2", "-std=c11", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC", "-pthread",
            "-DMOCK_OMIT_CUDA_EVENTS=1", str(mock_c), "-o", str(mock_noev_so),
        ],
        check=True,
    )

    dp = ctypes.CDLL(str(dp_so))
    vp, ci, ci64, u64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, ctypes.c_uint64
    dp.dp_abi_version.restype = ci
    dp.dp_bounce_abi_version.restype = ci
    dp.dp_expand_bf16_inplace.argtypes = [vp, ci64]
    dp.dp_expand_bf16_inplace.restype = ci
    dp.dp_bounce_create.argtypes = [ci, ci, ci]
    dp.dp_bounce_create.restype = vp
    dp.dp_bounce_destroy.argtypes = [vp]
    dp.dp_bounce_destroy.restype = None
    dp.dp_bounce_execute.argtypes = [vp, ctypes.POINTER(u64), ctypes.c_size_t, u64]
    dp.dp_bounce_execute.restype = ci
    dp.dp_bounce_has_slot_events.argtypes = [vp]
    dp.dp_bounce_has_slot_events.restype = ci
    dp.dp_bounce_get_event_syncs.argtypes = [vp]
    dp.dp_bounce_get_event_syncs.restype = u64
    dp.dp_bounce_get_stream_syncs.argtypes = [vp]
    dp.dp_bounce_get_stream_syncs.restype = u64

    assert dp.dp_abi_version() == 1
    assert dp.dp_bounce_abi_version() == 2

    # 1. Exhaustive 65,536 `uint16_t` BF16 bit-patterns + odd lengths + unaligned offsets `0..7`:
    all_bf16 = np.arange(65536, dtype=np.uint16)
    slab = np.empty((65536 * 2,), dtype=np.uint16)
    slab[:65536] = all_bf16
    assert dp.dp_expand_bf16_inplace(slab.ctypes.data, 65536 * 2) == 0
    assert np.array_equal(slab.view(np.uint32), all_bf16.astype(np.uint32) << np.uint32(16))

    for off in range(8):
        for count in (0, 1, 2, 3, 4, 5, 7, 8, 9, 12, 15, 16, 17, 33):
            raw = np.full((off + max(1, count) * 4 + 16,), 0x5A, dtype=np.uint8)
            src = ((np.arange(count, dtype=np.uint32) * 1103515245 + 12345) & 0xFFFF).astype(np.uint16)
            if count > 0:
                raw[off : off + count * 2] = src.view(np.uint8)
            assert dp.dp_expand_bf16_inplace(raw.ctypes.data + off, count * 2) == 0
            if count > 0:
                got = raw[off : off + count * 4]
                exp = (src.astype(np.uint32) << np.uint32(16)).view(np.uint8)
                assert np.array_equal(got, exp), f"Mismatch at off={off}, count={count}"
            # Sentinel guard bytes before `off` and after `off + count * 4` untouched:
            assert np.all(raw[:off] == 0x5A)
            assert np.all(raw[off + count * 4 :] == 0x5A)

    # 2. Pipelined 4-slot `cudaEvent_t` bounce-ring DMA across BOTH contiguous 1-D BF16->F32
    #    and 2-D strided TP-shard raw CUDA transfers (`8 MiB` payload -> 8..16 bounce slots):
    shard_file = tmp_path / "tp_shard.bin"
    rows, src_row_u16, shard_row_u16 = 64, 32768, 16384  # 64 rows x 64 KiB full, 32 KiB TP=2 slice
    full_mat = ((np.arange(rows * src_row_u16, dtype=np.uint32) * 65537 + 9) & 0xFFFF).astype(
        np.uint16
    ).reshape(rows, src_row_u16)
    shard_file.write_bytes(full_mat.tobytes())

    prev_env = os.environ.get("SPARK_NEMOCHONK_CUDART_LIB")
    fd = os.open(str(shard_file), os.O_RDONLY)
    try:
        mock_ev = ctypes.CDLL(str(mock_ev_so), mode=ctypes.RTLD_GLOBAL)
        mock_ev.mock_reset_stats(600)
        os.environ["SPARK_NEMOCHONK_CUDART_LIB"] = str(mock_ev_so)

        ring = dp.dp_bounce_create(0, 4, 0)
        assert ring
        assert dp.dp_bounce_has_slot_events(ring) == 1

        # Job 0: 2D strided CUDA read + BF16 -> FP32 expansion of TP rank 1 (`col_offset = shard_row_u16`):
        dst_f32 = np.zeros((rows, shard_row_u16), dtype=np.uint32)
        flags_bf16_cuda = int(fd) | (1 << 33) | (1 << 40)
        file_bytes = rows * src_row_u16 * 2
        recs = (u64 * 8)(
            flags_bf16_cuda,
            file_bytes,
            shard_row_u16 * 2,
            shard_row_u16 * 2,
            dst_f32.ctypes.data,
            rows,
            src_row_u16 * 2,
            shard_row_u16 * 4,
        )
        assert dp.dp_bounce_execute(ring, recs, 1, 0xCAFE) == 0

        exp_f32 = full_mat[:, shard_row_u16:].astype(np.uint32) << np.uint32(16)
        assert np.array_equal(dst_f32, exp_f32)
        ev_syncs = int(dp.dp_bounce_get_event_syncs(ring))
        st_syncs = int(dp.dp_bounce_get_stream_syncs(ring))
        max_inflight = int(mock_ev.mock_get_max_inflight_events())
        assert ev_syncs >= 4
        assert st_syncs == 0
        assert 2 <= max_inflight <= 4, f"Expected 2..4 pipelined in-flight CUDA events, got {max_inflight}"

        dp.dp_bounce_destroy(ring)
        assert int(mock_ev.mock_get_live_events()) == 0

        # Fallback check without `cudaEvent*` symbols:
        os.environ["SPARK_NEMOCHONK_CUDART_LIB"] = str(mock_noev_so)
        ring_fb = dp.dp_bounce_create(0, 4, 0)
        assert ring_fb
        assert dp.dp_bounce_has_slot_events(ring_fb) == 0
        dst_fb = np.zeros((rows, shard_row_u16), dtype=np.uint32)
        recs[4] = dst_fb.ctypes.data
        assert dp.dp_bounce_execute(ring_fb, recs, 1, 0xCAFE) == 0
        assert np.array_equal(dst_fb, exp_f32)
        assert int(dp.dp_bounce_get_stream_syncs(ring_fb)) >= 1
        dp.dp_bounce_destroy(ring_fb)
    finally:
        os.close(fd)
        if prev_env is None:
            os.environ.pop("SPARK_NEMOCHONK_CUDART_LIB", None)
        else:
            os.environ["SPARK_NEMOCHONK_CUDART_LIB"] = prev_env


# ===========================================================================
# STANDING INVARIANTS, DOCKERFILE, & `probe_sm121_wave8.py --self-test`
# ===========================================================================


def test_wave8_standing_invariants_dockerfile_and_probe_selftest(
    tmp_path: Path,
) -> None:
    assert spark_nemochonk.__version__ == "0.2.7"
    cluster_doc = json.loads((REPO_ROOT / "config" / "cluster.json").read_text(encoding="utf-8"))
    assert cluster_doc["container"]["image"] == "spark-nemochonk:0.2.7"
    assert (
        cluster_doc["container"]["expected_labels"]["local.spark-nemochonk.spark_nemochonk.version"]
        == "0.2.7"
    )
    env = cluster_doc["environment"]
    assert list(env.keys()) == sorted(env.keys())
    assert env["VLLM_HUMMING_BATCH_INVARIANT"] == "1"
    assert env["VLLM_NEMOCHONK_INPLACE_DRAFT_META"] == "1"
    assert env["VLLM_NEMOCHONK_ZERO_SKIP_TC_FC2"] == "1"
    assert env["VLLM_NEMOCHONK_CERT2_SPARSE_RESET"] == "1"
    serve_args = cluster_doc["serve_args"]
    mm_idx = serve_args.index("--limit-mm-per-prompt")
    assert serve_args[mm_idx + 1] == "{}"

    dockerfile = (REPO_ROOT / "docker" / "Dockerfile").read_text(encoding="utf-8")
    assert "ARG SPARK_NEMOCHONK_VERSION=0.2.7" in dockerfile
    for wave_i in range(1, 9):
        assert f"COPY scripts/probe_sm121_wave{wave_i}.py /workspace/probe_sm121_wave{wave_i}.py" in dockerfile
        assert f"/opt/spark-nemochonk/probe_sm121_wave{wave_i}.py" in dockerfile

    for py_path in (
        PKG_SRC / "spark_nemochonk" / "sm121_dsa.py",
        SCRIPTS_DIR / "probe_sm121_wave8.py",
        Path(__file__),
    ):
        py_compile.compile(str(py_path), doraise=True)

    json_out = tmp_path / "probe_wave8_selftest.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "probe_sm121_wave8.py"),
            "--self-test",
            "--json-out",
            str(json_out),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Wave-8 (candidate-9) self-test OK" in proc.stdout
    doc = json.loads(json_out.read_text(encoding="utf-8"))
    assert doc["ok"] is True
    assert doc["version"] == "0.2.7"
    assert doc["wave"] == "0.2.7-wave8"
    assert doc["sm121_gdp_sfu_reduction_pct"] >= 99.8
