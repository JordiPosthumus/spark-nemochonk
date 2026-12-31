# SPDX-License-Identifier: Apache-2.0
"""Offline `0-ULP` verification suite for Wave 11A + Track 10B-2 (`lane-1graph-mtp3-cert2`).

Verifies:
1. SM121 device compilation (`clang++ -std=c++17 -O2 -D__CUDACC__=1 -D__CUDA_ARCH__=1210
   -Wall -Wextra -Werror`) with zero warnings, `__launch_bounds__` `>= 64` regs/thread
   headroom, and pure-C++17 `-ffp-contract=off` host shared-library compilation of
   `csrc/cert2_lmhead.cu` (`cert2_abi_version() == 4`).
2. Track 10B-2 (`VLLM_NEMOCHONK_CERT2_FUSED_PIPELINE="1"`):
   - `cert2_prologue_quant_act_kernel` / `cert2_screen_gemv_inline_quant_v3_kernel`
     inline `packet_out[0..M] = 0` clear (eliminating `cert2_init_packet_header_kernel`)
     and `M <= 4` inline group quantization + last-CTA `local_lb_max` reduction,
   - Inline `tp_size = 3` `lb_star = max_r gathered_lb[r, m]` reduction inside
     `cert2_select_survivors_kernel` (eliminating PyTorch `.max(dim=0).values`),
   - Fused per-row `cert2_reset_and_scatter_survivors_kernel` across uneven `M`
     transitions (`M=4 -> M=2 -> M=8`) and target overflow recovery leaving `100% -inf`.
3. Frontier 11A C++ kernels (`csrc/cert2_lmhead.cu`):
   - Direct `int32` `idx_mapping` (`idx_mapping_is_i32 = 1`) with dummy-slot (`req_idx == -1`)
     non-poisoning on `is_draft = 1` vs checked overflow on `is_draft = 0`,
   - `s_cap` draft overflow clamping + self-cleaning `scatter -> reset` leaving `100% -inf`
     (plus `0`-survivor `0.0f` fallback & reset),
   - `cert2_packet_argmax_v3` emitting `0` on dummy `req_idx == -1` slots and `0-ULP`
     lowest-`gid` tie-broken argmax on active slots,
   - `mtp_advance_step_kernel<true/false>` multi-group `block_table` physical slot
     resolution (including circular groups, `indexer_decode_seq_lens`, in-place
     post-prefill `positions` race-freedom at `q_prev=4, B_pad=4`, and `max_model_len`
     boundary `PAD_SLOT_ID = -1` clamping without overwriting `max_model_len - 1`).
4. Frontier 11A End-to-End Python Mock-Speculator 3-Step `G_mega` & Ragged-Tail `G_dec`
   Capture & Multi-Replay (`VLLM_NEMOCHONK_FUSED_MTP_MULTISTEP_GRAPH="1"`):
   - `B_actual < B_pad`, mixed `T = 0.0` + `T = 1.0, min_p = 0.05`, dynamic `K = 2` vs
     `K = 3` switching, `greedy_fast = True` vs `False`, ragged-prefill `G_dec` fallback,
     non-`CERT=2` batch graceful fallback, and `draft_depth.py` `_EarlyEosDraftStop`
     zero-host-sync bypass.
"""

from __future__ import annotations

import ctypes
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import types
from types import SimpleNamespace
from typing import Any
import unittest

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
PKG_ROOT = REPO_ROOT / "packages" / "spark_nemochonk"
CSRC_DIR = PKG_ROOT / "spark_nemochonk" / "csrc"
TESTS_DIR = REPO_ROOT / "tests"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (str(PKG_ROOT), str(TESTS_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import probe_sm121_wave3 as wave3  # noqa: E402
from spark_nemochonk.bf12_lossless import pack_exp_lut_u32  # noqa: E402
import spark_nemochonk.cert2_lmhead as cert2_mod  # noqa: E402
from spark_nemochonk.cert2_lmhead import (  # noqa: E402
    Cert2PackedHead,
    Cert2SamplingContext,
    reference_exact_fp32_dots,
    reference_pack_cert2_shard,
    reference_pack_gathered_packets,
    reference_philox_gumbel_noise,
    reference_philox_randint64,
    set_cert2_lib_for_testing,
    try_cert2_get_top_tokens,
    try_cert2_screened_get_logits,
)
import spark_nemochonk.draft_depth as dd_mod  # noqa: E402
import spark_nemochonk.sm121_dsa as dsa_mod  # noqa: E402
import test_025_wave6_gemv_indexer_gdp_zeroskip as t_wave6  # noqa: E402
import test_026_wave7_tc_moe_cert2_lmhead_eagle as t_wave7  # noqa: E402


_DRAFT_NOISE_SALT = 1 << 30


def _reference_draft_gumbel_sample(
    logits: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    temperature: torch.Tensor,
    seed: torch.Tensor,
    pos: torch.Tensor,
    apply_temperature: bool,
    is_drafting: bool,
    logits_cache: torch.Tensor | None = None,
    logits_cache_col: torch.Tensor | None = None,
    use_fp64: bool = False,
) -> torch.Tensor:
    """Bit-accurate CPU model of `vllm.v1.worker.gpu.sample.gumbel.gumbel_sample`."""
    del use_fp64
    num_tokens, vocab_size = logits.shape
    col = int(logits_cache_col.item()) if logits_cache_col is not None else 0
    out = torch.zeros((num_tokens,), dtype=torch.int64, device=logits.device)
    all_cols = np.arange(vocab_size, dtype=np.int32)

    for tok_i in range(num_tokens):
        req_idx = int(expanded_idx_mapping[tok_i].item())
        is_valid = req_idx >= 0
        row_logits = logits[tok_i]
        if logits_cache is not None and is_valid:
            logits_cache[req_idx, col].copy_(row_logits)

        t_val = float(temperature[req_idx].item()) if is_valid else 0.0
        row_np = row_logits.detach().cpu().numpy().astype(np.float32, copy=True)
        if t_val != 0.0 and apply_temperature:
            row_np = (row_np / np.float32(t_val)).astype(np.float32)
        if t_val != 0.0:
            req_seed = int(seed[req_idx].item()) if is_valid else 0
            if logits_cache is not None:
                req_seed = req_seed ^ (col << 32)
            draw_pos = int(pos[tok_i].item()) + (_DRAFT_NOISE_SALT if is_drafting else 0)
            wseed = reference_philox_randint64(req_seed, draw_pos)
            noise = reference_philox_gumbel_noise(wseed, all_cols)
            scores = (row_np + noise).astype(np.float32)
            out[tok_i] = int(np.argmax(scores))
        else:
            out[tok_i] = int(np.argmax(row_np))
    return out


_B12X_WEIGHT_MOD: Any = None


def _get_b12x_weight_mod() -> Any:
    global _B12X_WEIGHT_MOD
    if _B12X_WEIGHT_MOD is None:
        _B12X_WEIGHT_MOD = wave3._load_vendored_b12x_weight_mod()
    return _B12X_WEIGHT_MOD


def _pack_host_cert2_and_bf12_head(
    lib: ctypes.CDLL,
    w_bf16: torch.Tensor,
    *,
    vocab_start: int = 0,
    tp_size: int = 1,
    all_gather_fn: Any = None,
) -> tuple[SimpleNamespace, Cert2PackedHead, SimpleNamespace]:
    """Pack `[N, K]` BF16 weight shard using compiled `libcert2_lmhead` + `b12x.pack_bf12_csr_weight`."""
    n, k = int(w_bf16.shape[0]), int(w_bf16.shape[1])
    g = k // 128
    w_c = w_bf16.detach().contiguous()
    q_w = torch.empty((n, k), dtype=torch.int8)
    s_w = torch.empty((n, g), dtype=torch.float32)
    rw_err = torch.empty((n, g), dtype=torch.float32)
    rw_hat = torch.empty((n, g), dtype=torch.float32)

    rc = lib.cert2_pack_weights(
        ctypes.c_void_p(w_c.data_ptr()),
        n,
        k,
        ctypes.c_void_p(q_w.data_ptr()),
        ctypes.c_void_p(s_w.data_ptr()),
        ctypes.c_void_p(rw_err.data_ptr()),
        ctypes.c_void_p(rw_hat.data_ptr()),
        ctypes.c_void_p(0),
    )
    assert rc == 0

    cert2_head = Cert2PackedHead(
        q_w=q_w,
        s_w=s_w,
        rw_err=rw_err,
        rw_hat_norm=rw_hat,
        n=n,
        k=k,
        g=g,
    )
    bf12_raw = _get_b12x_weight_mod().pack_bf12_csr_weight(w_c)
    lut_u32 = pack_exp_lut_u32(bf12_raw.exp_lut)
    bf12_ns = SimpleNamespace(
        packed_dense=bf12_raw.packed_dense.contiguous(),
        csr_row_ptr=bf12_raw.csr_row_ptr.contiguous(),
        csr_col_val=bf12_raw.csr_col_val.contiguous(),
        exp_lut=bf12_raw.exp_lut,
        lut_u32=lut_u32,
        n=n,
        k=k,
    )
    lm_head = SimpleNamespace(
        _bf12_csr_weight=bf12_ns,
        _cert2_packed_head=cert2_head,
        _cert2_allow_cpu_host_lib=True,
        _cert2_all_gather_fn=all_gather_fn,
        tp_size=tp_size,
        shard_indices=SimpleNamespace(
            org_vocab_start_index=vocab_start,
            num_org_vocab_padding=0,
        ),
    )
    return lm_head, cert2_head, bf12_ns


def _assert_0ulp_f32(a: torch.Tensor, b: torch.Tensor, msg: str = "") -> None:
    a_c = a.detach().contiguous()
    b_c = b.detach().contiguous()
    assert a_c.shape == b_c.shape, f"{msg} shape mismatch {a_c.shape} != {b_c.shape}"
    assert a_c.dtype == torch.float32 and b_c.dtype == torch.float32
    if not torch.equal(a_c.view(torch.uint32), b_c.view(torch.uint32)):
        diff_idx = torch.nonzero(a_c.view(torch.uint32) != b_c.view(torch.uint32))[0]
        idx_t = tuple(int(x) for x in diff_idx.tolist())
        ua = int(a_c.view(torch.uint32)[idx_t].item())
        ub = int(b_c.view(torch.uint32)[idx_t].item())
        raise AssertionError(
            f"{msg} 0-ULP mismatch at {idx_t}: 0x{ua:08x} ({float(a_c[idx_t]):.8g}) "
            f"!= 0x{ub:08x} ({float(b_c[idx_t]):.8g})"
        )


class Lane1GraphMtp3Cert2Tests(unittest.TestCase):
    """Comprehensive `0-ULP` unit & integration suite for Track 10B-2 + Frontier 11A."""

    _tmpdir: tempfile.TemporaryDirectory[str]
    build_dir: Path
    cxx: str
    cert2_so: Path
    lib: ctypes.CDLL
    _prev_lib: ctypes.CDLL | None

    @classmethod
    def setUpClass(cls) -> None:
        cxx = shutil.which("clang++") or shutil.which("c++")
        if cxx is None:
            raise RuntimeError("clang++ / c++ compiler required")
        cls.cxx = cxx
        cls._tmpdir = tempfile.TemporaryDirectory(prefix="lane_1graph_mtp3_cert2_", dir="/tmp")
        cls.build_dir = Path(cls._tmpdir.name)

        # 1. SM121 device-mode `-D__CUDACC__=1 -D__CUDA_ARCH__=1210 -Wall -Wextra -Werror` check:
        stub_dir = cls.build_dir / "cuda_stubs"
        t_wave6._write_cuda_stubs(stub_dir)
        rt_hdr = stub_dir / "cuda_runtime.h"
        rt_hdr.write_text(
            rt_hdr.read_text(encoding="utf-8") + "\n" + t_wave7._CERT2_EXTRA_CUDA_STUBS,
            encoding="utf-8",
        )
        t_wave6._typecheck_cudacc_file(
            cls.cxx,
            CSRC_DIR / "cert2_lmhead.cu",
            stub_dir,
            cls.build_dir / "devcheck_cert2_lmhead.cpp",
        )

        # 2. Pure-C++17 (`-ffp-contract=off`) host shared-library build of `csrc/cert2_lmhead.cu`:
        cls.cert2_so = cls.build_dir / "libcert2_lmhead_host.dylib"
        subprocess.run(
            [
                cls.cxx,
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-shared",
                "-fPIC",
                "-x",
                "c++",
                str(CSRC_DIR / "cert2_lmhead.cu"),
                "-o",
                str(cls.cert2_so),
            ],
            check=True,
        )
        cls.lib = ctypes.CDLL(str(cls.cert2_so))
        cls._prev_lib = set_cert2_lib_for_testing(cls.lib)

    @classmethod
    def tearDownClass(cls) -> None:
        set_cert2_lib_for_testing(cls._prev_lib)
        cls._tmpdir.cleanup()

    def test_01_abi_v3_and_sm121_launch_bounds_headroom(self) -> None:
        self.assertEqual(self.lib.cert2_abi_version(), 4)
        for sym in (
            "cert2_pack_weights",
            "cert2_quant_act_and_screen",
            "cert2_quant_act_and_screen_ex",
            "cert2_quant_act_and_screen_v3",
            "cert2_compact_and_eval_bf12",
            "cert2_compact_and_eval_bf12_ex",
            "cert2_compact_and_eval_bf12_v3",
            "cert2_scatter_survivors",
            "cert2_scatter_survivors_v3",
            "cert2_scatter_survivors_checked",
            "cert2_reset_survivors",
            "cert2_reset_and_scatter_survivors",
            "cert2_packet_argmax",
            "cert2_packet_argmax_v3",
            "cert2_extract_step0_sample_inputs",
            "cert2_mtp_advance_step",
        ):
            self.assertTrue(hasattr(self.lib, sym), f"Missing C symbol {sym}")

        cu_src = (CSRC_DIR / "cert2_lmhead.cu").read_text(encoding="utf-8")
        simple_lb = re.findall(
            r"__launch_bounds__\(\s*(\d+)\s*,\s*(\d+)\s*\)",
            cu_src,
        )
        self.assertGreaterEqual(len(simple_lb), 7)
        for t_str, b_str in simple_lb:
            threads, blocks = int(t_str), int(b_str)
            regs_per_thread = 65536 // (threads * blocks)
            self.assertGreaterEqual(
                regs_per_thread,
                64,
                f"__launch_bounds__({threads}, {blocks}) leaves only {regs_per_thread} regs/thread",
            )

    def test_02_track_10b2_header_clear_inline_tp3_lb_and_fused_reset_scatter(self) -> None:
        g = torch.Generator().manual_seed(20261230)
        tp_size = 3
        n_shard = 256
        org_vocab = tp_size * n_shard
        k_dim = 256
        s_cap = 96

        # Build 3 TP shards including rare exponent outliers so BF12 CSR path is exercised:
        w_full = (torch.randn((org_vocab, k_dim), generator=g, dtype=torch.float32) * 0.35).to(
            torch.bfloat16
        )
        for r_out in range(0, org_vocab, 19):
            w_full[r_out, (r_out * 7) % k_dim] = torch.tensor(1e-7, dtype=torch.bfloat16)
            w_full[r_out, (r_out * 11 + 3) % k_dim] = torch.tensor(-32.0, dtype=torch.bfloat16)

        shards = []
        for rank in range(tp_size):
            v0 = rank * n_shard
            shards.append(
                _pack_host_cert2_and_bf12_head(
                    self.lib,
                    w_full[v0 : v0 + n_shard],
                    vocab_start=v0,
                    tp_size=tp_size,
                )
            )

        # 2A + 2B: Verify Stage A inline `packet_out[0..M] = 0` clear + `M <= 4` inline quantize +
        # Stage C inline `tp_size = 3` `lb_star` max reduction match ABI v2 to `0-ULP` across M=1..17:
        for m in (1, 2, 3, 4, 8, 17):
            x_bf16 = (torch.randn((m, k_dim), generator=g, dtype=torch.float32) * 0.7).to(
                torch.bfloat16
            )
            idx_i32 = torch.arange(m, dtype=torch.int32)
            idx_i64 = idx_i32.to(torch.int64)
            temps = torch.tensor(
                [0.0 if (i % 3 == 0) else (0.8 if (i % 3 == 1) else 0.95) for i in range(m)],
                dtype=torch.float32,
            )
            min_ps = torch.tensor(
                [0.0 if (i % 3 == 0) else (0.04 if (i % 3 == 1) else 0.0) for i in range(m)],
                dtype=torch.float32,
            )
            seeds = torch.arange(700, 700 + m, dtype=torch.int64)
            pos_i64 = torch.arange(50, 50 + m, dtype=torch.int64)

            v2_lbs = []
            v3_lbs = []
            v2_ubs = []
            v3_ubs = []
            v3_pkts = []

            for rank in range(tp_size):
                lm_h, c2_w, _ = shards[rank]
                c2_w.ensure_workspace(m, s_cap, torch.device("cpu"))

                # ABI v2 baseline:
                ub_v2 = torch.empty((m, n_shard), dtype=torch.float32)
                lb_v2 = torch.empty((m,), dtype=torch.float32)
                rm_v2 = torch.zeros((m,), dtype=torch.int32)
                rt_v2 = torch.zeros((m,), dtype=torch.float32)
                rs_v2 = torch.zeros((m,), dtype=torch.int32)
                rc_v2 = self.lib.cert2_quant_act_and_screen_ex(
                    ctypes.c_void_p(x_bf16.data_ptr()),
                    ctypes.c_void_p(c2_w.q_w.data_ptr()),
                    ctypes.c_void_p(c2_w.s_w.data_ptr()),
                    ctypes.c_void_p(c2_w.rw_err.data_ptr()),
                    ctypes.c_void_p(c2_w.rw_hat_norm.data_ptr()),
                    ctypes.c_void_p(c2_w.q_x.data_ptr()),
                    ctypes.c_void_p(c2_w.s_x.data_ptr()),
                    ctypes.c_void_p(c2_w.norm_x.data_ptr()),
                    ctypes.c_void_p(c2_w.norm_err_x.data_ptr()),
                    ctypes.c_void_p(ub_v2.data_ptr()),
                    ctypes.c_void_p(lb_v2.data_ptr()),
                    ctypes.c_void_p(idx_i64.data_ptr()),
                    ctypes.c_void_p(temps.data_ptr()),
                    ctypes.c_void_p(min_ps.data_ptr()),
                    ctypes.c_void_p(seeds.data_ptr()),
                    ctypes.c_void_p(pos_i64.data_ptr()),
                    ctypes.c_void_p(rm_v2.data_ptr()),
                    ctypes.c_void_p(rt_v2.data_ptr()),
                    ctypes.c_void_p(rs_v2.data_ptr()),
                    m,
                    n_shard,
                    n_shard,
                    k_dim,
                    lm_h.shard_indices.org_vocab_start_index,
                    m,
                    ctypes.c_void_p(0),
                )
                self.assertEqual(rc_v2, 0)

                # ABI v3 with pre-poisoned packet header & `int32` `idx_mapping`:
                pkt_words = 1 + m + m * s_cap
                pkt_v3 = torch.full((1, pkt_words), 0x7F7F7F7F7F7F7F7F, dtype=torch.int64)
                ub_v3 = torch.empty((m, n_shard), dtype=torch.float32)
                lb_v3 = torch.empty((m,), dtype=torch.float32)
                rm_v3 = torch.zeros((m,), dtype=torch.int32)
                rt_v3 = torch.zeros((m,), dtype=torch.float32)
                rs_v3 = torch.zeros((m,), dtype=torch.int32)
                rc_v3 = self.lib.cert2_quant_act_and_screen_v3(
                    ctypes.c_void_p(x_bf16.data_ptr()),
                    ctypes.c_void_p(c2_w.q_w.data_ptr()),
                    ctypes.c_void_p(c2_w.s_w.data_ptr()),
                    ctypes.c_void_p(c2_w.rw_err.data_ptr()),
                    ctypes.c_void_p(c2_w.rw_hat_norm.data_ptr()),
                    ctypes.c_void_p(c2_w.q_x.data_ptr()),
                    ctypes.c_void_p(c2_w.s_x.data_ptr()),
                    ctypes.c_void_p(c2_w.norm_x.data_ptr()),
                    ctypes.c_void_p(c2_w.norm_err_x.data_ptr()),
                    ctypes.c_void_p(ub_v3.data_ptr()),
                    ctypes.c_void_p(lb_v3.data_ptr()),
                    ctypes.c_void_p(c2_w.cta_lb_buf.data_ptr()),
                    ctypes.c_void_p(c2_w.cta_arrival_cnt.data_ptr()),
                    ctypes.c_void_p(pkt_v3.data_ptr()),
                    ctypes.c_void_p(idx_i32.data_ptr()),
                    1,  # idx_mapping_is_i32
                    ctypes.c_void_p(temps.data_ptr()),
                    ctypes.c_void_p(min_ps.data_ptr()),
                    ctypes.c_void_p(seeds.data_ptr()),
                    ctypes.c_void_p(pos_i64.data_ptr()),
                    0,
                    ctypes.c_void_p(rm_v3.data_ptr()),
                    ctypes.c_void_p(rt_v3.data_ptr()),
                    ctypes.c_void_p(rs_v3.data_ptr()),
                    m,
                    n_shard,
                    n_shard,
                    k_dim,
                    lm_h.shard_indices.org_vocab_start_index,
                    m,
                    0,
                    1,  # use_inline_gemv_quant
                    ctypes.c_void_p(0),
                )
                self.assertEqual(rc_v3, 0)
                self.assertEqual(int(c2_w.cta_arrival_cnt[0].item()), 0)
                self.assertTrue(torch.all(pkt_v3[0, : 1 + m] == 0))
                _assert_0ulp_f32(ub_v3, ub_v2, f"M={m} rank={rank} ub")
                _assert_0ulp_f32(lb_v3, lb_v2, f"M={m} rank={rank} lb")
                self.assertTrue(torch.equal(rm_v3, rm_v2))

                v2_lbs.append(lb_v2)
                v3_lbs.append(lb_v3)
                v2_ubs.append((ub_v2, rm_v2))
                v3_ubs.append((ub_v3, rm_v3))
                v3_pkts.append(pkt_v3)

            gathered_lb_tp3 = torch.stack(v3_lbs, dim=0).contiguous()  # [3, M]
            reduced_lb_v2 = torch.stack(v2_lbs, dim=0).max(dim=0).values.contiguous()

            for rank in range(tp_size):
                lm_h, c2_w, bf12_ns = shards[rank]
                lut0, lut1, lut2, lut3 = bf12_ns.lut_u32
                pkt_words = 1 + m + m * s_cap
                pkt_v2 = torch.full((1, pkt_words), -1, dtype=torch.int64)
                ub_v2, rm_v2 = v2_ubs[rank]
                ub_v3, rm_v3 = v3_ubs[rank]
                pkt_v3 = v3_pkts[rank]

                rc_c2 = self.lib.cert2_compact_and_eval_bf12_ex(
                    ctypes.c_void_p(x_bf16.data_ptr()),
                    ctypes.c_void_p(ub_v2.data_ptr()),
                    ctypes.c_void_p(reduced_lb_v2.data_ptr()),
                    ctypes.c_void_p(idx_i64.data_ptr()),
                    ctypes.c_void_p(temps.data_ptr()),
                    ctypes.c_void_p(min_ps.data_ptr()),
                    ctypes.c_void_p(rm_v2.data_ptr()),
                    ctypes.c_void_p(c2_w.survivor_rows.data_ptr()),
                    ctypes.c_void_p(bf12_ns.packed_dense.data_ptr()),
                    ctypes.c_void_p(bf12_ns.csr_row_ptr.data_ptr()),
                    ctypes.c_void_p(bf12_ns.csr_col_val.data_ptr()),
                    lut0,
                    lut1,
                    lut2,
                    lut3,
                    ctypes.c_void_p(pkt_v2.data_ptr()),
                    m,
                    n_shard,
                    n_shard,
                    k_dim,
                    lm_h.shard_indices.org_vocab_start_index,
                    s_cap,
                    m,
                    ctypes.c_void_p(0),
                )
                self.assertEqual(rc_c2, 0)

                surv_v3 = torch.empty_like(c2_w.survivor_rows)
                rc_c3 = self.lib.cert2_compact_and_eval_bf12_v3(
                    ctypes.c_void_p(x_bf16.data_ptr()),
                    ctypes.c_void_p(ub_v3.data_ptr()),
                    ctypes.c_void_p(gathered_lb_tp3.data_ptr()),
                    tp_size,  # inline tp_size=3 lb_star reduction!
                    ctypes.c_void_p(idx_i32.data_ptr()),
                    1,  # idx_mapping_is_i32
                    ctypes.c_void_p(temps.data_ptr()),
                    ctypes.c_void_p(min_ps.data_ptr()),
                    ctypes.c_void_p(rm_v3.data_ptr()),
                    ctypes.c_void_p(surv_v3.data_ptr()),
                    ctypes.c_void_p(bf12_ns.packed_dense.data_ptr()),
                    ctypes.c_void_p(bf12_ns.csr_row_ptr.data_ptr()),
                    ctypes.c_void_p(bf12_ns.csr_col_val.data_ptr()),
                    lut0,
                    lut1,
                    lut2,
                    lut3,
                    ctypes.c_void_p(pkt_v3.data_ptr()),
                    m,
                    n_shard,
                    n_shard,
                    k_dim,
                    lm_h.shard_indices.org_vocab_start_index,
                    s_cap,
                    m,
                    0,
                    1,  # skip_packet_init=1 (relying on Stage A clear!)
                    ctypes.c_void_p(0),
                )
                self.assertEqual(rc_c3, 0)
                self.assertTrue(torch.equal(pkt_v3[0, : 1 + m], pkt_v2[0, : 1 + m]))
                u32_v3 = pkt_v3.numpy().view(np.uint32)
                for row_i in range(m):
                    cnt = int(u32_v3[0, 2 * (1 + row_i)])
                    if cnt > 0:
                        base_w = 1 + m + row_i * s_cap
                        self.assertTrue(
                            torch.equal(
                                pkt_v3[0, base_w : base_w + cnt],
                                pkt_v2[0, base_w : base_w + cnt],
                            )
                        )

        # 2C: Fused `cert2_reset_and_scatter_survivors_kernel` across uneven M transitions
        # `M=4 -> M=2 -> M=8 -> M=4 -> M=2 -> M=8` (exercising BOTH slots across shrinking & growing M)
        # + target overflow recovery leaving 100% `-inf`:
        _, head0, _ = shards[0]
        rng = np.random.default_rng(1029)
        m_sequence = [4, 2, 8, 4, 2, 8, 3, 1]
        for step_idx, m_cur in enumerate(m_sequence):
            rank_entries = []
            ref_logits = torch.full((m_cur, org_vocab), -float("inf"), dtype=torch.float32)
            for r in range(tp_size):
                rows = []
                v0 = r * n_shard
                for row_m in range(m_cur):
                    cnt = int(rng.integers(3, 19))
                    cols = rng.choice(n_shard, size=cnt, replace=False)
                    vals = rng.standard_normal(size=cnt).astype(np.float32)
                    entries = []
                    for c_loc, val in zip(cols, vals):
                        gid = v0 + int(c_loc)
                        entries.append((gid, float(val)))
                        ref_logits[row_m, gid] = float(val)
                    rows.append(entries)
                rank_entries.append(rows)

            pkt_np = reference_pack_gathered_packets(rank_entries, s_cap=s_cap)
            pkt_t = torch.from_numpy(pkt_np)

            got = head0.scatter_survivors_persistent(
                lib=self.lib,
                gathered_pkt=pkt_t,
                tp_size=tp_size,
                m=m_cur,
                org_vocab_size=org_vocab,
                s_cap=s_cap,
                is_draft=False,
                device=torch.device("cpu"),
            )
            self.assertIsNotNone(got)
            assert got is not None
            _assert_0ulp_f32(got, ref_logits, f"Uneven M transition step={step_idx} M={m_cur}")

            # Verify trailing rows `m_cur .. pool_cap - 1` of the active slot are 100% `-inf`:
            used_slot = 1 - head0.logits_slot_cursor
            trailing = head0.logits_slots[used_slot][m_cur:]
            self.assertTrue(
                torch.all(torch.isneginf(trailing)),
                f"Stale finite logits leaked in trailing rows at step {step_idx} (M={m_cur})!",
            )

        # Inject a target overflow packet onto a dirty slot and prove Phase 1 cleaned it to 100% `-inf`:
        ovf_slot = head0.logits_slot_cursor
        self.assertTrue(head0.logits_slot_dirty[ovf_slot])
        ovf_pkt_np = reference_pack_gathered_packets(
            [[[(0, 1.0)] for _ in range(4)] for _ in range(tp_size)],
            s_cap=s_cap,
            rank_overflows=[False, True, False],
        )
        ovf_res = head0.scatter_survivors_persistent(
            lib=self.lib,
            gathered_pkt=torch.from_numpy(ovf_pkt_np),
            tp_size=tp_size,
            m=4,
            org_vocab_size=org_vocab,
            s_cap=s_cap,
            is_draft=False,
            device=torch.device("cpu"),
        )
        self.assertIsNone(ovf_res)
        self.assertFalse(head0.logits_slot_dirty[ovf_slot])
        self.assertTrue(torch.all(torch.isneginf(head0.logits_slots[ovf_slot])))

    def test_03_frontier_11a_dummy_slots_draft_overflow_clamp_and_argmax(self) -> None:
        g = torch.Generator().manual_seed(11001)
        n_vocab = 256
        k_dim = 256
        w_bf16 = (torch.randn((n_vocab, k_dim), generator=g, dtype=torch.float32) * 0.4).to(
            torch.bfloat16
        )
        lm_h, c2_w, bf12_ns = _pack_host_cert2_and_bf12_head(self.lib, w_bf16)
        lut0, lut1, lut2, lut3 = bf12_ns.lut_u32

        # 3A: Dummy CUDAGraph rows (`idx_mapping_i32 = [1, 0, -1, -1]`) MUST NOT poison `packet_out[0]`
        # when `is_draft = 1`, while matching unpadded `M = 2` to `0-ULP`!
        b_actual, b_pad = 2, 4
        s_cap = 64
        c2_w.ensure_workspace(b_pad, s_cap, torch.device("cpu"))
        x_pad = (torch.randn((b_pad, k_dim), generator=g, dtype=torch.float32) * 0.9).to(
            torch.bfloat16
        )
        # Put large non-zero garbage in dummy rows 2 & 3:
        x_pad[2:].fill_(12.5)
        idx_pad_i32 = torch.tensor([1, 0, -1, -1], dtype=torch.int32)
        idx_unpad_i32 = idx_pad_i32[:b_actual].contiguous()
        temps = torch.tensor([0.8, 0.0, 1.0, 1.0], dtype=torch.float32)
        min_ps = torch.tensor([0.05, 0.0, 0.01, 0.01], dtype=torch.float32)

        def _run_screen_and_eval(x_in: torch.Tensor, idx_in: torch.Tensor, is_draft: int) -> torch.Tensor:
            m_in = int(x_in.shape[0])
            pkt = torch.full((1, 1 + m_in + m_in * s_cap), -1, dtype=torch.int64)
            ub = torch.empty((m_in, n_vocab), dtype=torch.float32)
            lb = torch.empty((m_in,), dtype=torch.float32)
            rm = torch.zeros((m_in,), dtype=torch.int32)
            rt = torch.zeros((m_in,), dtype=torch.float32)
            rs = torch.zeros((m_in,), dtype=torch.int32)
            surv = torch.empty((m_in * s_cap,), dtype=torch.int32)
            rc1 = self.lib.cert2_quant_act_and_screen_v3(
                ctypes.c_void_p(x_in.data_ptr()),
                ctypes.c_void_p(c2_w.q_w.data_ptr()),
                ctypes.c_void_p(c2_w.s_w.data_ptr()),
                ctypes.c_void_p(c2_w.rw_err.data_ptr()),
                ctypes.c_void_p(c2_w.rw_hat_norm.data_ptr()),
                ctypes.c_void_p(c2_w.q_x.data_ptr()),
                ctypes.c_void_p(c2_w.s_x.data_ptr()),
                ctypes.c_void_p(c2_w.norm_x.data_ptr()),
                ctypes.c_void_p(c2_w.norm_err_x.data_ptr()),
                ctypes.c_void_p(ub.data_ptr()),
                ctypes.c_void_p(lb.data_ptr()),
                ctypes.c_void_p(c2_w.cta_lb_buf.data_ptr()),
                ctypes.c_void_p(c2_w.cta_arrival_cnt.data_ptr()),
                ctypes.c_void_p(pkt.data_ptr()),
                ctypes.c_void_p(idx_in.data_ptr()),
                1,
                ctypes.c_void_p(temps.data_ptr()),
                ctypes.c_void_p(min_ps.data_ptr()),
                ctypes.c_void_p(0),
                ctypes.c_void_p(0),
                0,
                ctypes.c_void_p(rm.data_ptr()),
                ctypes.c_void_p(rt.data_ptr()),
                ctypes.c_void_p(rs.data_ptr()),
                m_in,
                n_vocab,
                n_vocab,
                k_dim,
                0,
                4,
                is_draft,
                1,
                ctypes.c_void_p(0),
            )
            self.assertEqual(rc1, 0)
            rc2 = self.lib.cert2_compact_and_eval_bf12_v3(
                ctypes.c_void_p(x_in.data_ptr()),
                ctypes.c_void_p(ub.data_ptr()),
                ctypes.c_void_p(lb.data_ptr()),
                1,
                ctypes.c_void_p(idx_in.data_ptr()),
                1,
                ctypes.c_void_p(temps.data_ptr()),
                ctypes.c_void_p(min_ps.data_ptr()),
                ctypes.c_void_p(rm.data_ptr()),
                ctypes.c_void_p(surv.data_ptr()),
                ctypes.c_void_p(bf12_ns.packed_dense.data_ptr()),
                ctypes.c_void_p(bf12_ns.csr_row_ptr.data_ptr()),
                ctypes.c_void_p(bf12_ns.csr_col_val.data_ptr()),
                lut0,
                lut1,
                lut2,
                lut3,
                ctypes.c_void_p(pkt.data_ptr()),
                m_in,
                n_vocab,
                n_vocab,
                k_dim,
                0,
                s_cap,
                4,
                is_draft,
                1,
                ctypes.c_void_p(0),
            )
            self.assertEqual(rc2, 0)
            return pkt

        pkt_draft_pad = _run_screen_and_eval(x_pad, idx_pad_i32, is_draft=1)
        pkt_unpad = _run_screen_and_eval(x_pad[:b_actual].contiguous(), idx_unpad_i32, is_draft=1)
        u32_pad = pkt_draft_pad.numpy().view(np.uint32)
        u32_unpad = pkt_unpad.numpy().view(np.uint32)
        self.assertEqual(int(u32_pad[0, 0]), 0, "Dummy slot poisoned packet_out[0] in draft mode!")
        self.assertEqual(int(u32_pad[0, 2 * (1 + 2)]), 0, "Dummy row 2 count must be 0")
        self.assertEqual(int(u32_pad[0, 2 * (1 + 3)]), 0, "Dummy row 3 count must be 0")
        for r_i in range(b_actual):
            cnt_p = int(u32_pad[0, 2 * (1 + r_i)])
            cnt_u = int(u32_unpad[0, 2 * (1 + r_i)])
            self.assertEqual(cnt_p, cnt_u)
            self.assertGreater(cnt_p, 0)
            self.assertTrue(
                torch.equal(
                    pkt_draft_pad[0, 1 + b_pad + r_i * s_cap : 1 + b_pad + r_i * s_cap + cnt_p],
                    pkt_unpad[0, 1 + b_actual + r_i * s_cap : 1 + b_actual + r_i * s_cap + cnt_u],
                )
            )

        # Target verification (`is_draft = 0`) MUST still flag `req_idx < 0` as overflow:
        pkt_target_bad = _run_screen_and_eval(x_pad, idx_pad_i32, is_draft=0)
        self.assertEqual(int(pkt_target_bad.numpy().view(np.uint32)[0, 0]), 1)

        # 3B: Draft `s_cap` overflow clamp (`s_cap = 6`, high temperature/low min_p -> >6 survivors)
        # + self-cleaning `scatter -> reset` + 0-survivor `0.0f` fallback:
        tiny_scap = 6
        temps_wide = torch.tensor([5.0, 5.0, 1.0, 1.0], dtype=torch.float32)
        min_ps_wide = torch.tensor([1e-4, 1e-4, 0.1, 0.1], dtype=torch.float32)
        pkt_ovf = torch.zeros((1, 1 + b_pad + b_pad * tiny_scap), dtype=torch.int64)
        ub_w = torch.empty((b_pad, n_vocab), dtype=torch.float32)
        lb_w = torch.empty((b_pad,), dtype=torch.float32)
        rm_w = torch.zeros((b_pad,), dtype=torch.int32)
        rt_w = torch.zeros((b_pad,), dtype=torch.float32)
        rs_w = torch.zeros((b_pad,), dtype=torch.int32)
        surv_w = torch.full((b_pad * tiny_scap,), -1, dtype=torch.int32)
        self.assertEqual(
            self.lib.cert2_quant_act_and_screen_v3(
                ctypes.c_void_p(x_pad.data_ptr()),
                ctypes.c_void_p(c2_w.q_w.data_ptr()),
                ctypes.c_void_p(c2_w.s_w.data_ptr()),
                ctypes.c_void_p(c2_w.rw_err.data_ptr()),
                ctypes.c_void_p(c2_w.rw_hat_norm.data_ptr()),
                ctypes.c_void_p(c2_w.q_x.data_ptr()),
                ctypes.c_void_p(c2_w.s_x.data_ptr()),
                ctypes.c_void_p(c2_w.norm_x.data_ptr()),
                ctypes.c_void_p(c2_w.norm_err_x.data_ptr()),
                ctypes.c_void_p(ub_w.data_ptr()),
                ctypes.c_void_p(lb_w.data_ptr()),
                ctypes.c_void_p(c2_w.cta_lb_buf.data_ptr()),
                ctypes.c_void_p(c2_w.cta_arrival_cnt.data_ptr()),
                ctypes.c_void_p(pkt_ovf.data_ptr()),
                ctypes.c_void_p(idx_pad_i32.data_ptr()),
                1,
                ctypes.c_void_p(temps_wide.data_ptr()),
                ctypes.c_void_p(min_ps_wide.data_ptr()),
                ctypes.c_void_p(0),
                ctypes.c_void_p(0),
                0,
                ctypes.c_void_p(rm_w.data_ptr()),
                ctypes.c_void_p(rt_w.data_ptr()),
                ctypes.c_void_p(rs_w.data_ptr()),
                b_pad,
                n_vocab,
                n_vocab,
                k_dim,
                0,
                4,
                1,
                1,
                ctypes.c_void_p(0),
            ),
            0,
        )
        self.assertEqual(
            self.lib.cert2_compact_and_eval_bf12_v3(
                ctypes.c_void_p(x_pad.data_ptr()),
                ctypes.c_void_p(ub_w.data_ptr()),
                ctypes.c_void_p(lb_w.data_ptr()),
                1,
                ctypes.c_void_p(idx_pad_i32.data_ptr()),
                1,
                ctypes.c_void_p(temps_wide.data_ptr()),
                ctypes.c_void_p(min_ps_wide.data_ptr()),
                ctypes.c_void_p(rm_w.data_ptr()),
                ctypes.c_void_p(surv_w.data_ptr()),
                ctypes.c_void_p(bf12_ns.packed_dense.data_ptr()),
                ctypes.c_void_p(bf12_ns.csr_row_ptr.data_ptr()),
                ctypes.c_void_p(bf12_ns.csr_col_val.data_ptr()),
                lut0,
                lut1,
                lut2,
                lut3,
                ctypes.c_void_p(pkt_ovf.data_ptr()),
                b_pad,
                n_vocab,
                n_vocab,
                k_dim,
                0,
                tiny_scap,
                4,
                1,
                1,
                ctypes.c_void_p(0),
            ),
            0,
        )
        u32_ovf = pkt_ovf.numpy().view(np.uint32)
        self.assertEqual(int(u32_ovf[0, 0]), 1)
        self.assertGreater(int(u32_ovf[0, 2]), tiny_scap)

        # Force row 1 (`req_idx = 0 >= 0`) to have 0 survivors to verify `0.0f` col-0 fallback & clean reset:
        u32_ovf[0, 4] = np.uint32(0)

        scratch = torch.full((b_pad, n_vocab), -float("inf"), dtype=torch.float32)
        self.assertEqual(
            self.lib.cert2_scatter_survivors_v3(
                ctypes.c_void_p(pkt_ovf.data_ptr()),
                ctypes.c_void_p(scratch.data_ptr()),
                ctypes.c_void_p(idx_pad_i32.data_ptr()),
                1,
                1,
                b_pad,
                n_vocab,
                tiny_scap,
                1,
                ctypes.c_void_p(0),
            ),
            0,
        )
        # Row 0 scattered exactly `tiny_scap` real BF12 logits (`0-ULP` exact!):
        ref_dots_r0 = reference_exact_fp32_dots(
            x_pad[0].to(torch.float32).numpy(),
            w_bf16.to(torch.float32).numpy(),
        )
        self.assertEqual(int(torch.isfinite(scratch[0]).sum().item()), tiny_scap)
        for sl_i in range(tiny_scap):
            gid = int(surv_w[sl_i].item())
            self.assertEqual(
                int(np.float32(scratch[0, gid].item()).view(np.uint32)),
                int(np.float32(ref_dots_r0[gid]).view(np.uint32)),
            )
        # Row 1 (0 survivors, valid req) got `0.0f` at token 0 so softmax is never NaN:
        self.assertEqual(float(scratch[1, 0].item()), 0.0)
        self.assertEqual(int(torch.isfinite(scratch[1]).sum().item()), 1)
        # Dummy rows 2 & 3 remained 100% `-inf`:
        self.assertTrue(torch.all(torch.isneginf(scratch[2:])))

        # Self-cleaning `cert2_reset_survivors` restores `scratch` to 100% `-inf` (including col 0!):
        self.assertEqual(
            self.lib.cert2_reset_survivors(
                ctypes.c_void_p(pkt_ovf.data_ptr()),
                ctypes.c_void_p(scratch.data_ptr()),
                1,
                b_pad,
                n_vocab,
                tiny_scap,
                ctypes.c_void_p(0),
            ),
            0,
        )
        self.assertTrue(torch.all(torch.isneginf(scratch)))

        # 3C: `cert2_packet_argmax_v3` tie-breaking + dummy-slot `0` emission:
        tie_pkt = reference_pack_gathered_packets(
            [
                [[(40, 3.5), (12, 7.25)], [], [(5, 9.0)], [(99, 1.0)]],
                [[(108, 7.25)], [], [(110, 12.0)], [(120, 4.0)]],
            ],
            s_cap=8,
            rank_overflows=[True, False],  # Even under packet overflow flag, draft argmax clamps & succeeds!
        )
        tie_pkt_t = torch.from_numpy(tie_pkt)
        argmax_out = torch.full((4,), -99, dtype=torch.int64)
        max_val_out = torch.full((4,), -99.0, dtype=torch.float32)
        ovf_out = torch.full((1,), 99, dtype=torch.int32)
        self.assertEqual(
            self.lib.cert2_packet_argmax_v3(
                ctypes.c_void_p(tie_pkt_t.data_ptr()),
                ctypes.c_void_p(idx_pad_i32.data_ptr()),
                1,
                ctypes.c_void_p(argmax_out.data_ptr()),
                ctypes.c_void_p(max_val_out.data_ptr()),
                ctypes.c_void_p(ovf_out.data_ptr()),
                2,
                4,
                256,
                8,
                1,  # is_draft
                ctypes.c_void_p(0),
            ),
            0,
        )
        # Row 0: tie 7.25 between gid 12 and gid 108 -> lowest gid 12 wins!
        # Row 1: 0 survivors on valid req -> emits 0 (safe embedding ID)!
        # Rows 2 & 3: dummy `req_idx == -1` -> emits 0 (NEVER -1)!
        self.assertEqual(argmax_out.tolist(), [12, 0, 0, 0])
        self.assertEqual(float(max_val_out[0].item()), 7.25)
        self.assertEqual(int(ovf_out[0].item()), 0)

    def test_04_mtp_advance_step_multigroup_slots_inplace_and_max_model_len_clamp(self) -> None:
        b_pad = 4
        q_prev = 4
        h_dim = 64  # multiple of 8 BF16 elements (128-bit uint4 aligned)
        max_model_len = 256
        idx_width = 4

        # `B_actual = 3 < B_pad = 4`; req slot 2 (`req_idx = 2`) is right at `max_model_len - 1 = 255`!
        idx_mapping = torch.tensor([1, 0, 2, -1], dtype=torch.int32)
        last_token_indices = torch.tensor([3, 7, 11, 15], dtype=torch.int64)
        sampled_step0 = torch.tensor([101, 202, 303, 999], dtype=torch.int64)

        # In-place `positions` buffer of length `B_pad * q_prev = 16`:
        # Notice `last_token_indices[0] == 3` overlaps `positions[3]` written by row `m = 3`!
        positions = torch.zeros((b_pad * q_prev,), dtype=torch.int64)
        positions[3] = 63    # row 0 (req 1): 63 -> 64 (crosses block 0 -> block 1!)
        positions[7] = 130   # row 1 (req 0): 130 -> 131 (block 2, offset 3)
        positions[11] = 255  # row 2 (req 2): 255 == max_model_len - 1 -> next_pos=256 OOB -> clamp pos=255, slot=-1!
        positions[15] = 88   # dummy row 3 (`req_idx = -1`)

        sample_src_pos = torch.zeros((b_pad,), dtype=torch.int64)
        seq_lens = torch.tensor([64, 131, 256, 77], dtype=torch.int32)
        idx_dec_sl = torch.full((b_pad, idx_width), -1, dtype=torch.int32)
        query_start_loc = torch.tensor([0, 4, 8, 12, 16], dtype=torch.int32)
        cur_step_gpu = torch.tensor([0], dtype=torch.int64)
        draft_tokens = torch.full((b_pad, 3), -7, dtype=torch.int64)
        next_input_ids = torch.full((b_pad * q_prev,), -1, dtype=torch.int32)

        src_hs = torch.arange(
            1, 1 + (b_pad * q_prev) * h_dim, dtype=torch.int32
        ).to(torch.bfloat16).view(b_pad * q_prev, h_dim).contiguous()
        next_hs = torch.full((b_pad, h_dim), -1.0, dtype=torch.bfloat16)

        # 2 KV groups: Group 0 = standard paged SparseMQA (`circular=0`), Group 1 = circular group (`circular=1`)
        bt_g0 = torch.tensor(
            [
                [10, 11, 12, 13, 14],  # req 0
                [20, 21, 22, 23, 24],  # req 1
                [30, 31, 32, 33, 34],  # req 2
            ],
            dtype=torch.int32,
        )
        bt_g1 = torch.tensor(
            [
                [50, 51, 52, 53, 54],  # req 0
                [60, 61, 62, 63, 64],  # req 1
                [70, 71, 72, 73, 74],  # req 2
            ],
            dtype=torch.int32,
        )
        bt_ptrs = torch.tensor([bt_g0.data_ptr(), bt_g1.data_ptr()], dtype=torch.int64)
        bt_strides = torch.tensor([bt_g0.stride(0), bt_g1.stride(0)], dtype=torch.int64)
        num_blocks = torch.tensor([[5, 5, 5, 5], [5, 5, 5, 5]], dtype=torch.int32)
        kbs = torch.tensor([64, 64], dtype=torch.int32)
        sm_enabled = torch.tensor([1, 1], dtype=torch.uint8)
        sm_circular = torch.tensor([0, 1], dtype=torch.uint8)
        decode_slots = torch.full((2, b_pad), -99, dtype=torch.int64)

        # Step 0 -> 1 (`IS_POST_PREFILL = 1`) with in-place `positions` (`src_positions = nullptr`):
        rc0 = self.lib.cert2_mtp_advance_step(
            1,
            ctypes.c_void_p(sampled_step0.data_ptr()),
            ctypes.c_void_p(idx_mapping.data_ptr()),
            ctypes.c_void_p(last_token_indices.data_ptr()),
            ctypes.c_void_p(src_hs.data_ptr()),
            0,  # src_hs_is_compact=0 -> gather from last_token_indices
            ctypes.c_void_p(0),  # src_positions=nullptr -> in-place snapshot test!
            ctypes.c_void_p(draft_tokens.data_ptr()),
            int(draft_tokens.stride(0)),
            0,
            0,  # step_s = 0
            1,  # write_next_step = 1
            ctypes.c_void_p(next_input_ids.data_ptr()),
            ctypes.c_void_p(next_hs.data_ptr()),
            ctypes.c_void_p(positions.data_ptr()),
            ctypes.c_void_p(sample_src_pos.data_ptr()),
            ctypes.c_void_p(seq_lens.data_ptr()),
            ctypes.c_void_p(idx_dec_sl.data_ptr()),
            idx_width,
            ctypes.c_void_p(query_start_loc.data_ptr()),
            ctypes.c_void_p(cur_step_gpu.data_ptr()),
            ctypes.c_void_p(bt_ptrs.data_ptr()),
            ctypes.c_void_p(bt_strides.data_ptr()),
            ctypes.c_void_p(num_blocks.data_ptr()),
            int(num_blocks.stride(0)),
            ctypes.c_void_p(kbs.data_ptr()),
            ctypes.c_void_p(sm_enabled.data_ptr()),
            ctypes.c_void_p(sm_circular.data_ptr()),
            ctypes.c_void_p(decode_slots.data_ptr()),
            int(decode_slots.stride(0)),
            b_pad,
            h_dim,
            max_model_len,
            2,
            1,
            ctypes.c_void_p(0),
        )
        self.assertEqual(rc0, 0)

        self.assertEqual(draft_tokens[:, 0].tolist(), [101, 202, 303, -7])
        self.assertEqual(int(cur_step_gpu[0].item()), 1)
        self.assertEqual(query_start_loc.tolist(), [0, 1, 2, 3, 4])
        self.assertEqual(next_input_ids[:b_pad].tolist(), [101, 202, 303, 0])
        self.assertTrue(torch.equal(next_hs[0], src_hs[3]))
        self.assertTrue(torch.equal(next_hs[1], src_hs[7]))
        self.assertTrue(torch.equal(next_hs[2], src_hs[11]))
        self.assertTrue(torch.all(next_hs[3] == 0))

        # Positions & boundary clamp check:
        # m=0: 63 -> 64; m=1: 130 -> 131; m=2: 255 -> clamped 255 (next_pos=256 OOB!); m=3 (dummy): 0
        self.assertEqual(positions[:b_pad].tolist(), [64, 131, 255, 0])
        self.assertEqual(sample_src_pos.tolist(), [65, 132, 257, 0])
        self.assertEqual(seq_lens.tolist(), [65, 132, 256, 0])
        self.assertEqual(
            idx_dec_sl.tolist(),
            [
                [62, 63, 64, 65],
                [129, 130, 131, 132],
                [253, 254, 255, 256],
                [0, 0, 0, 0],
            ],
        )

        # Multi-group physical KV slots:
        # m=0 (`req_idx=1, pos=64 -> blk=1, off=0`): g0 = bt_g0[1,1]*64+0 = 21*64 = 1344; g1 (circular -> blk=0) = bt_g1[1,0]*64+0 = 60*64 = 3840
        # m=1 (`req_idx=0, pos=131 -> blk=2, off=3`): g0 = bt_g0[0,2]*64+3 = 12*64+3 = 771; g1 (circular -> blk=0) = bt_g1[0,0]*64+3 = 50*64+3 = 3203
        # m=2 (`req_idx=2, next_pos=256 == max_model_len`): MUST emit PAD_SLOT_ID = -1 (NOT overwrite slot of pos 255!)
        # m=3 (`req_idx=-1` dummy): -1
        self.assertEqual(decode_slots[0].tolist(), [21 * 64 + 0, 12 * 64 + 3, -1, -1])
        self.assertEqual(decode_slots[1].tolist(), [60 * 64 + 0, 50 * 64 + 3, -1, -1])

        # Step 1 -> 2 (`IS_POST_PREFILL = 0`, `write_next_step = 1`) + Step 2 final (`write_next_step = 0`):
        sampled_step1 = torch.tensor([111, 222, 333, 888], dtype=torch.int64)
        hs_step1 = (src_hs[:b_pad] * 2).to(torch.bfloat16).contiguous()
        rc1 = self.lib.cert2_mtp_advance_step(
            0,
            ctypes.c_void_p(sampled_step1.data_ptr()),
            ctypes.c_void_p(idx_mapping.data_ptr()),
            ctypes.c_void_p(last_token_indices.data_ptr()),
            ctypes.c_void_p(hs_step1.data_ptr()),
            1,
            ctypes.c_void_p(0),
            ctypes.c_void_p(draft_tokens.data_ptr()),
            int(draft_tokens.stride(0)),
            0,
            1,  # step_s = 1
            1,  # write_next_step = 1
            ctypes.c_void_p(next_input_ids.data_ptr()),
            ctypes.c_void_p(next_hs.data_ptr()),
            ctypes.c_void_p(positions.data_ptr()),
            ctypes.c_void_p(sample_src_pos.data_ptr()),
            ctypes.c_void_p(seq_lens.data_ptr()),
            ctypes.c_void_p(idx_dec_sl.data_ptr()),
            idx_width,
            ctypes.c_void_p(query_start_loc.data_ptr()),
            ctypes.c_void_p(cur_step_gpu.data_ptr()),
            ctypes.c_void_p(bt_ptrs.data_ptr()),
            ctypes.c_void_p(bt_strides.data_ptr()),
            ctypes.c_void_p(num_blocks.data_ptr()),
            int(num_blocks.stride(0)),
            ctypes.c_void_p(kbs.data_ptr()),
            ctypes.c_void_p(sm_enabled.data_ptr()),
            ctypes.c_void_p(sm_circular.data_ptr()),
            ctypes.c_void_p(decode_slots.data_ptr()),
            int(decode_slots.stride(0)),
            b_pad,
            h_dim,
            max_model_len,
            2,
            1,
            ctypes.c_void_p(0),
        )
        self.assertEqual(rc1, 0)
        self.assertEqual(draft_tokens[:, 1].tolist(), [111, 222, 333, -7])
        self.assertEqual(int(cur_step_gpu[0].item()), 2)
        self.assertEqual(positions[:b_pad].tolist(), [65, 132, 255, 0])
        self.assertEqual(decode_slots[0].tolist(), [21 * 64 + 1, 12 * 64 + 4, -1, -1])

        sampled_step2 = torch.tensor([112, 223, 334, 777], dtype=torch.int64)
        rc2 = self.lib.cert2_mtp_advance_step(
            0,
            ctypes.c_void_p(sampled_step2.data_ptr()),
            ctypes.c_void_p(idx_mapping.data_ptr()),
            ctypes.c_void_p(last_token_indices.data_ptr()),
            ctypes.c_void_p(0),
            1,
            ctypes.c_void_p(0),
            ctypes.c_void_p(draft_tokens.data_ptr()),
            int(draft_tokens.stride(0)),
            0,
            2,  # step_s = 2
            0,  # write_next_step = 0 (final step K-1!)
            ctypes.c_void_p(next_input_ids.data_ptr()),
            ctypes.c_void_p(next_hs.data_ptr()),
            ctypes.c_void_p(positions.data_ptr()),
            ctypes.c_void_p(sample_src_pos.data_ptr()),
            ctypes.c_void_p(seq_lens.data_ptr()),
            ctypes.c_void_p(idx_dec_sl.data_ptr()),
            idx_width,
            ctypes.c_void_p(query_start_loc.data_ptr()),
            ctypes.c_void_p(cur_step_gpu.data_ptr()),
            ctypes.c_void_p(bt_ptrs.data_ptr()),
            ctypes.c_void_p(bt_strides.data_ptr()),
            ctypes.c_void_p(num_blocks.data_ptr()),
            int(num_blocks.stride(0)),
            ctypes.c_void_p(kbs.data_ptr()),
            ctypes.c_void_p(sm_enabled.data_ptr()),
            ctypes.c_void_p(sm_circular.data_ptr()),
            ctypes.c_void_p(decode_slots.data_ptr()),
            int(decode_slots.stride(0)),
            b_pad,
            h_dim,
            max_model_len,
            2,
            1,
            ctypes.c_void_p(0),
        )
        self.assertEqual(rc2, 0)
        self.assertEqual(
            draft_tokens.tolist(),
            [
                [101, 111, 112],
                [202, 222, 223],
                [303, 333, 334],
                [-7, -7, -7],
            ],
        )


@pytest.mark.parametrize(
    "idx_dtype", [torch.int32, torch.int64], ids=["idx32", "idx64"]
)
def test_05_end_to_end_3step_gmega_and_gdec_capture_and_multireplay(
    monkeypatch: pytest.MonkeyPatch,
    idx_dtype: torch.dtype,
) -> None:
    """End-to-end 3-step `G_mega` & ragged-tail `G_dec` capture + multi-replay `0-ULP` proof."""
    monkeypatch.setenv("VLLM_NEMOCHONK_LM_HEAD_CERT2", "1")
    monkeypatch.setenv("VLLM_NEMOCHONK_MTP_SHARED_CERT2", "1")
    monkeypatch.setenv("VLLM_NEMOCHONK_CERT2_FUSED_PIPELINE", "1")
    monkeypatch.setenv("VLLM_NEMOCHONK_FUSED_MTP_MULTISTEP_GRAPH", "1")
    monkeypatch.setenv("VLLM_NEMOCHONK_EOS_DRAFT_STOP", "1")
    monkeypatch.setenv("VLLM_NEMOCHONK_EARNED_DRAFT_DEPTH", "1")

    # Ensure compiled host ABI v3 library is active:
    cxx = shutil.which("clang++") or shutil.which("c++")
    assert cxx is not None
    with tempfile.TemporaryDirectory(prefix="gmega_e2e_", dir="/tmp") as td:
        so_path = Path(td) / "libcert2_lmhead_e2e.dylib"
        subprocess.run(
            [
                cxx,
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-shared",
                "-fPIC",
                "-x",
                "c++",
                str(CSRC_DIR / "cert2_lmhead.cu"),
                "-o",
                str(so_path),
            ],
            check=True,
        )
        lib = ctypes.CDLL(str(so_path))
        prev_lib = set_cert2_lib_for_testing(lib)
        try:
            _run_end_to_end_gmega_suite(monkeypatch, lib, idx_dtype=idx_dtype)
        finally:
            set_cert2_lib_for_testing(prev_lib)


def _run_end_to_end_gmega_suite(
    monkeypatch: pytest.MonkeyPatch,
    lib: ctypes.CDLL,
    *,
    idx_dtype: torch.dtype = torch.int32,
) -> None:
    g = torch.Generator().manual_seed(20261231)
    max_num_reqs = 4
    max_k = 3
    vocab_size = 256
    h_dim = 128  # GROUP_K = 128, 128-bit aligned
    max_model_len = 512
    eos_token_id = 2

    w_bf16 = (torch.randn((vocab_size, h_dim), generator=g, dtype=torch.float32) * 0.45).to(
        torch.bfloat16
    )
    # Make token `eos_token_id = 2` prominent on certain states so EOS bypass is exercised too:
    w_bf16[eos_token_id] *= 1.35

    lm_head, _, _ = _pack_host_cert2_and_bf12_head(lib, w_bf16)
    logits_proc = SimpleNamespace(
        org_vocab_size=vocab_size,
        soft_cap=None,
        scale=1.0,
        head_dtype=torch.float32,
        use_all_gather=True,
    )

    # Deterministic stateful MTP layer projections whose output depends on:
    # `input_ids`, feedback `hidden_states`, `positions`, `seq_lens`, `slot_mapping`, & `indexer.decode.seq_lens`!
    embed_table = (torch.randn((vocab_size + 4, h_dim), generator=g, dtype=torch.float32) * 0.5).to(
        torch.bfloat16
    )
    proj_w = (torch.randn((h_dim, h_dim), generator=g, dtype=torch.float32) / np.sqrt(h_dim)).to(
        torch.bfloat16
    )

    eager_events: list[str] = []

    class FakeDraftModel:
        def __init__(self) -> None:
            self.lm_head = lm_head
            self.logits_processor = logits_proc

        def compute_logits(self, hs: torch.Tensor) -> torch.Tensor:
            eager_events.append(f"compute_logits(m={int(hs.shape[0])})")
            out = try_cert2_screened_get_logits(
                self.logits_processor, self.lm_head, hs, None, False
            )
            if out is not None:
                return out
            x_f32 = hs.to(torch.float32).numpy()
            w_f32 = w_bf16.to(torch.float32).numpy()
            return torch.from_numpy(np.atleast_2d(reference_exact_fp32_dots(x_f32, w_f32)))

        def get_top_tokens(self, hs: torch.Tensor) -> torch.Tensor:
            eager_events.append(f"get_top_tokens(m={int(hs.shape[0])})")
            top = try_cert2_get_top_tokens(self.logits_processor, self.lm_head, hs, None)
            if top is not None:
                return top
            return self.compute_logits(hs).argmax(dim=-1)

    class FakeStageGraphManager:
        def __init__(self, stage: str) -> None:
            self.stage = stage
            self.pool = "FAKE_GLOBAL_POOL"
            self.captured: dict[tuple[int, int], Any] = {}

        def capture_desc(self, num_tokens: int, num_reqs: int, fn: Any) -> None:
            # Warmup + capture pass (just like real SpeculatorCudaGraphManager):
            fn()
            fn()
            self.captured[(num_tokens, num_reqs)] = fn

        def run_fullgraph(self, desc: Any) -> None:
            eager_events.append(
                f"stage_cg_{self.stage}(tok={int(desc.num_tokens)},req={int(desc.num_reqs)})"
            )
            sp = getattr(self, "spec", None)
            prev_cg = getattr(sp, "_nemochonk_in_cg_capture", False) if sp is not None else False
            if sp is not None:
                sp._nemochonk_in_cg_capture = True
            try:
                self.captured[(int(desc.num_tokens), int(desc.num_reqs))]()
            finally:
                if sp is not None:
                    sp._nemochonk_in_cg_capture = prev_cg

    def _update_draft_inputs_eager(
        sampled_toks: torch.Tensor,
        draft_step: Any,
        fb_hs: torch.Tensor,
        draft_tokens: torch.Tensor,
        hidden_states: torch.Tensor,
        input_buffers: Any,
        sample_src_positions: torch.Tensor,
        num_reqs: int,
        max_len: int,
        num_spec_steps: int,
        advance_draft_positions: bool = True,
    ) -> None:
        step_i = int(draft_step.item()) if isinstance(draft_step, torch.Tensor) else int(draft_step)
        draft_tokens[:num_reqs, step_i] = sampled_toks[:num_reqs].to(draft_tokens.dtype)
        if step_i + 1 >= num_spec_steps:
            return
        hidden_states[:num_reqs].copy_(fb_hs[:num_reqs])
        input_buffers.input_ids[:num_reqs].copy_(sampled_toks[:num_reqs].to(torch.int32))
        if advance_draft_positions:
            next_p = input_buffers.positions[:num_reqs] + 1
            in_b = next_p < max_len
            input_buffers.positions[:num_reqs].copy_(
                torch.where(in_b, next_p, torch.full_like(next_p, max_len - 1))
            )
            sample_src_positions[:num_reqs].copy_(next_p + 1)
            input_buffers.seq_lens[:num_reqs].copy_(
                (input_buffers.seq_lens[:num_reqs] + 1).clamp(max=max_len)
            )

    class FakeDraftModelSpeculator:
        def __init__(self) -> None:
            self.device = torch.device("cpu")
            self.dtype = torch.bfloat16
            self.max_num_reqs = max_num_reqs
            self.max_num_tokens = max_num_reqs * 4
            self.max_model_len = max_model_len
            self.num_speculative_steps = max_k
            self.hidden_size = h_dim
            self.vocab_size = vocab_size
            self.advance_draft_positions = True
            self.use_fp64_gumbel = False
            self.pcp_manager = None
            self.acceptance_estimator = None
            self.draft_watermarker = None
            self.vllm_config = SimpleNamespace(
                model_config=SimpleNamespace(
                    hf_config=SimpleNamespace(eos_token_id=eos_token_id)
                ),
                speculative_config=SimpleNamespace(
                    num_speculative_tokens=max_k,
                    draft_lm_head_quantization=None,
                ),
            )
            self.speculative_config = self.vllm_config.speculative_config
            self.model = FakeDraftModel()
            self._nemochonk_gumbel_sample_fn = _reference_draft_gumbel_sample

            self.input_buffers = SimpleNamespace(
                input_ids=torch.zeros((self.max_num_tokens,), dtype=torch.int32),
                positions=torch.zeros((self.max_num_tokens,), dtype=torch.int64),
                seq_lens=torch.zeros((max_num_reqs,), dtype=torch.int32),
                query_start_loc=torch.zeros((max_num_reqs + 1,), dtype=torch.int32),
            )
            self.hidden_states = torch.zeros((self.max_num_tokens, h_dim), dtype=torch.bfloat16)
            self.idx_mapping = torch.full((max_num_reqs,), -1, dtype=idx_dtype)
            self.last_token_indices = torch.zeros((max_num_reqs,), dtype=torch.int64)
            self.sample_src_positions = torch.zeros((max_num_reqs,), dtype=torch.int64)
            self.temperature = torch.zeros((max_num_reqs,), dtype=torch.float32)
            self.seeds = torch.zeros((max_num_reqs,), dtype=torch.int64)
            self.draft_tokens = torch.zeros((max_num_reqs, max_k), dtype=torch.int64)
            self.draft_logits = torch.full(
                (max_num_reqs, max_k, vocab_size), -float("inf"), dtype=torch.float32
            )
            self.current_draft_step = torch.zeros((1,), dtype=torch.int64)

            self._bt_mqa = torch.tensor(
                [
                    [2, 3, 4, 5, 6, 7, 8, 9],
                    [10, 11, 12, 13, 14, 15, 16, 17],
                    [18, 19, 20, 21, 22, 23, 24, 25],
                    [26, 27, 28, 29, 30, 31, 32, 33],
                ],
                dtype=torch.int32,
            )
            self._bt_idx = torch.tensor(
                [
                    [42, 43, 44, 45, 46, 47, 48, 49],
                    [50, 51, 52, 53, 54, 55, 56, 57],
                    [58, 59, 60, 61, 62, 63, 64, 65],
                    [66, 67, 68, 69, 70, 71, 72, 73],
                ],
                dtype=torch.int32,
            )
            self._raw_slots = torch.full((2, self.max_num_tokens), -1, dtype=torch.int64)

            def _compute_slots(
                idx_m: torch.Tensor,
                qsl: torch.Tensor,
                pos: torch.Tensor,
                n_tok: int,
            ) -> torch.Tensor:
                del qsl
                self._raw_slots[:, :n_tok].fill_(-1)
                n_r = int(idx_m.shape[0])
                for r in range(n_r):
                    req = int(idx_m[r].item())
                    if req >= 0:
                        p = int(pos[r].item())
                        if 0 <= p < max_model_len:
                            blk, off = p // 64, p % 64
                            self._raw_slots[0, r] = int(self._bt_mqa[req, blk].item()) * 64 + off
                            self._raw_slots[1, r] = int(self._bt_idx[req, blk].item()) * 64 + off
                return self._raw_slots[:, :n_tok]

            self.block_tables = SimpleNamespace(
                cp_size=1,
                input_block_tables=[self._bt_mqa, self._bt_idx],
                num_blocks=torch.full((2, max_num_reqs), 8, dtype=torch.int32),
                kernel_block_sizes=[64, 64],
                slot_mapping_enabled=[True, True],
                slot_mapping_circular=[False, False],
                slot_mappings=self._raw_slots,
                compute_slot_mappings=_compute_slots,
            )
            self.kv_cache_config = None
            self._idx_dec_seq_lens_buf = torch.zeros((max_num_reqs, 2), dtype=torch.int32)

            spec_ref = self

            class _FakeGroup:
                supports_draft_decode_metadata_update = True

                def update_draft_decode_metadata(self, attn_meta: dict[str, Any]) -> None:
                    idx_m = attn_meta["layers.56.k_cache"]
                    n_d = int(idx_m.num_decodes)
                    sl = idx_m.seq_lens[:n_d]
                    offs = torch.arange(2, dtype=torch.int32)
                    idx_m.decode.seq_lens.copy_((sl.unsqueeze(1) + offs - 1).clamp(min=0))

            self.attn_groups = [[_FakeGroup()], [_FakeGroup()]]
            self._out_bufs: dict[int, torch.Tensor] = {
                n_t: torch.zeros((n_t, h_dim), dtype=torch.bfloat16)
                for n_t in (4, 8, 11, 12, 16)
            }
            _ = spec_ref

        def load_model(self, target_model: Any) -> None:
            _ = target_model

        def reset_attn(self) -> None:
            self.prefill_cudagraph_manager = None
            self.decode_cudagraph_manager = None

        def sample_draft(
            self,
            hidden_states: torch.Tensor,
            sample_src_positions: torch.Tensor,
            idx_mapping: torch.Tensor,
            temperature: torch.Tensor,
            seeds: torch.Tensor,
            draft_step: Any,
            draft_logits: torch.Tensor | None,
        ) -> torch.Tensor:
            logits = self.model.compute_logits(hidden_states)
            col_t = (
                draft_step
                if isinstance(draft_step, torch.Tensor)
                else torch.tensor(int(draft_step), dtype=torch.int32)
            )
            return _reference_draft_gumbel_sample(
                logits,
                idx_mapping,
                temperature,
                seeds,
                sample_src_positions,
                apply_temperature=True,
                is_drafting=True,
                logits_cache=draft_logits,
                logits_cache_col=col_t,
                use_fp64=False,
            )

    class FakeAutoRegressiveSpeculator(FakeDraftModelSpeculator):
        def __init__(self) -> None:
            super().__init__()
            self.prefill_cudagraph_manager = FakeStageGraphManager("prefill")
            self.decode_cudagraph_manager = FakeStageGraphManager("decode")
            self.prefill_cudagraph_manager.spec = self
            self.decode_cudagraph_manager.spec = self
            self.use_fused_multi_step_decode = True

        def _configure_fused_multi_step_decode(self) -> None:
            self.use_fused_multi_step_decode = True

        def _prepare_eplb_forward(self, num_reqs: int) -> None:
            _ = num_reqs

        def _build_uniform_attn_metadata(
            self,
            batch_desc: Any,
            num_reqs: int,
            num_query_per_req: int,
            seq_lens_cpu_upper_bound: torch.Tensor,
            step: int,
        ) -> dict[str, Any]:
            del seq_lens_cpu_upper_bound, step
            n_pad = int(batch_desc.num_reqs or num_reqs)
            n_tok = int(batch_desc.num_tokens)
            slots = self.block_tables.slot_mappings[:, :n_tok]
            dec_sl = self._idx_dec_seq_lens_buf[:n_pad]
            offs = torch.arange(2, dtype=torch.int32)
            dec_sl.copy_(
                (self.input_buffers.seq_lens[:n_pad].unsqueeze(1) + offs - 1).clamp(min=0)
            )
            return {
                "layers.56.attn": SimpleNamespace(
                    num_reqs=n_pad,
                    num_tokens=n_tok,
                    max_query_len=num_query_per_req,
                    seq_lens=self.input_buffers.seq_lens[:n_pad],
                    slot_mapping=slots[0],
                ),
                "layers.56.k_cache": SimpleNamespace(
                    num_decodes=n_pad,
                    num_decode_tokens=n_tok,
                    seq_lens=self.input_buffers.seq_lens[:n_pad],
                    slot_mapping=slots[1],
                    decode=SimpleNamespace(seq_lens=dec_sl),
                ),
            }

        def _run_model(
            self,
            num_tokens: int,
            attn_metadata: Any = None,
            slot_mappings: Any = None,
            num_tokens_across_dp: Any = None,
            cudagraph_runtime_mode: Any = None,
            mm_inputs: Any = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            del slot_mappings, num_tokens_across_dp, cudagraph_runtime_mode, mm_inputs
            out_buf = self._out_bufs[num_tokens]

            def _forward_op(
                n_t: int = num_tokens,
                am: Any = attn_metadata,
                ob: torch.Tensor = out_buf,
            ) -> None:
                ids = self.input_buffers.input_ids[:n_t].clamp(min=0, max=vocab_size + 3)
                pos = self.input_buffers.positions[:n_t].to(torch.float32).unsqueeze(1)
                hs_in = self.hidden_states[:n_t].to(torch.float32)
                emb = embed_table[ids].to(torch.float32)
                base = (emb + 0.65 * hs_in) @ proj_w.to(torch.float32).T
                pos_mod = torch.sin(pos * 0.13 + torch.arange(h_dim, dtype=torch.float32) * 0.07) * 0.25

                # Incorporate attention metadata tensors (`slot_mapping`, `seq_lens`, `indexer.decode.seq_lens`)
                # for decode steps (`n_t == max_num_reqs` and `max_query_len == 1`) so ANY stale/wrong
                # slot or seq_len advancement immediately diverges from the step-by-step reference!
                meta_mod = torch.zeros_like(base)
                if isinstance(am, dict) and "layers.56.attn" in am and "layers.56.k_cache" in am:
                    mqa_m = am["layers.56.attn"]
                    idx_m = am["layers.56.k_cache"]
                    if int(getattr(mqa_m, "max_query_len", 0)) == 1 and int(mqa_m.slot_mapping.shape[0]) == n_t:
                        dim_idx = torch.arange(h_dim, dtype=torch.float32)
                        b0 = torch.cos(dim_idx * 0.31) * 0.00015
                        b1 = torch.sin(dim_idx * 0.47) * 0.00011
                        b2 = torch.cos(dim_idx * 0.73 + 0.5) * 0.0012
                        b3 = torch.sin(dim_idx * 0.59 + 0.2) * 0.0008
                        s0 = mqa_m.slot_mapping.to(torch.float32).unsqueeze(1) * b0
                        s1 = idx_m.slot_mapping.to(torch.float32).unsqueeze(1) * b1
                        sl = mqa_m.seq_lens.to(torch.float32).unsqueeze(1) * b2
                        isl = idx_m.decode.seq_lens.to(torch.float32).sum(dim=1, keepdim=True) * b3
                        valid_mask = (self.idx_mapping[:n_t] >= 0).to(torch.float32).unsqueeze(1)
                        meta_mod = (s0 + s1 + sl + isl) * valid_mask

                ob.copy_((base + pos_mod + meta_mod).to(torch.bfloat16))

            _forward_op()
            rec = cert2_mod._ACTIVE_HOST_GRAPH_RECORDER.get()
            if rec is not None:
                rec.add_op(_forward_op)
            return out_buf, out_buf

        def _prefill(
            self,
            num_reqs: int,
            num_tokens: int,
            attn_metadata: Any,
            slot_mappings: Any,
            num_tokens_across_dp: Any = None,
            cudagraph_runtime_mode: Any = None,
            mm_inputs: Any = None,
        ) -> None:
            last_hs, hs = self._run_model(
                num_tokens,
                attn_metadata,
                slot_mappings,
                num_tokens_across_dp=num_tokens_across_dp,
                cudagraph_runtime_mode=cudagraph_runtime_mode,
                mm_inputs=mm_inputs,
            )
            lti = self.last_token_indices[:num_reqs]
            pos = self.input_buffers.positions[lti].clone()
            self.sample_src_positions[:num_reqs].copy_(pos + 1)
            sample_hs = last_hs[lti]
            d0 = self.sample_draft(
                sample_hs,
                self.sample_src_positions[:num_reqs],
                self.idx_mapping[:num_reqs],
                self.temperature,
                self.seeds,
                torch.tensor(0, dtype=torch.int32),
                self.draft_logits,
            )
            self.draft_tokens[:num_reqs, 0] = d0
            self.hidden_states[:num_reqs].copy_(hs[lti])
            self.input_buffers.positions[:num_reqs].copy_(pos)

        def on_prefill_end(self, num_reqs: int) -> None:
            eager_events.append(f"on_prefill_end(n={num_reqs})")
            # Advance step 0 -> 1 on eager/1-step path:
            d0 = self.draft_tokens[:num_reqs, 0]
            self.input_buffers.input_ids[:num_reqs].copy_(d0.to(torch.int32))
            next_p = self.input_buffers.positions[:num_reqs] + 1
            in_b = next_p < self.max_model_len
            self.input_buffers.positions[:num_reqs].copy_(
                torch.where(in_b, next_p, torch.full_like(next_p, self.max_model_len - 1))
            )
            self.sample_src_positions[:num_reqs].copy_(next_p + 1)
            self.input_buffers.seq_lens[:num_reqs].copy_(
                (self.input_buffers.seq_lens[:num_reqs] + 1).clamp(max=self.max_model_len)
            )
            self.input_buffers.query_start_loc[: num_reqs + 1].copy_(
                torch.arange(num_reqs + 1, dtype=torch.int32)
            )

        def _generate_draft(
            self,
            num_reqs: int,
            num_tokens_padded: int,
            attn_metadata: Any,
            slot_mappings: Any,
            num_tokens_across_dp: Any = None,
            cudagraph_runtime_mode: Any = None,
        ) -> None:
            last_hs, hs = self._run_model(
                num_tokens_padded,
                attn_metadata,
                slot_mappings,
                num_tokens_across_dp,
                cudagraph_runtime_mode,
            )
            dtoks = self.sample_draft(
                last_hs[:num_reqs],
                self.sample_src_positions[:num_reqs],
                self.idx_mapping[:num_reqs],
                self.temperature,
                self.seeds,
                self.current_draft_step,
                self.draft_logits,
            )
            _update_draft_inputs_eager(
                dtoks,
                self.current_draft_step,
                hs[:num_reqs],
                self.draft_tokens,
                self.hidden_states,
                self.input_buffers,
                self.sample_src_positions,
                num_reqs,
                self.max_model_len,
                self.num_speculative_steps,
                advance_draft_positions=self.advance_draft_positions,
            )

        def _multi_step_decode(
            self,
            num_reqs: int,
            skip_attn: bool,
            batch_desc: Any,
            num_tokens_across_dp: Any = None,
            seq_lens_cpu_upper_bound: Any = None,
            num_speculative_tokens: int | None = None,
        ) -> None:
            del skip_attn
            eager_events.append(f"eager_multi_step_decode(n={num_reqs})")
            n_spec = int(num_speculative_tokens or self.num_speculative_steps)
            for step in range(1, n_spec):
                self.current_draft_step.fill_(step)
                slots = self.block_tables.compute_slot_mappings(
                    self.idx_mapping[:num_reqs],
                    self.input_buffers.query_start_loc[: num_reqs + 1],
                    self.input_buffers.positions[:num_reqs],
                    int(batch_desc.num_tokens),
                )
                am = self._build_uniform_attn_metadata(
                    batch_desc=batch_desc,
                    num_reqs=num_reqs,
                    num_query_per_req=1,
                    seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
                    step=step,
                )
                self._generate_draft(
                    num_reqs,
                    int(batch_desc.num_tokens),
                    am,
                    slots,
                    num_tokens_across_dp=num_tokens_across_dp,
                    cudagraph_runtime_mode=batch_desc.cg_mode,
                )

        def capture(self) -> None:
            cg_full = SimpleNamespace(name="FULL")
            for q_prev in (1, 3, 4):
                n_tok = max_num_reqs * q_prev
                am0 = {"stage": "prefill", "q_prev": q_prev}
                self.prefill_cudagraph_manager.capture_desc(
                    n_tok,
                    max_num_reqs,
                    lambda nt=n_tok, m0=am0: self._prefill(
                        max_num_reqs, nt, m0, None, cudagraph_runtime_mode=cg_full
                    ),
                )
            b_desc_dec = SimpleNamespace(cg_mode=cg_full, num_tokens=max_num_reqs, num_reqs=max_num_reqs)
            am_dec = self._build_uniform_attn_metadata(
                b_desc_dec, max_num_reqs, 1, torch.full((max_num_reqs,), max_model_len, dtype=torch.int32), 1
            )
            self.decode_cudagraph_manager.capture_desc(
                max_num_reqs,
                max_num_reqs,
                lambda md=am_dec: self._generate_draft(
                    max_num_reqs, max_num_reqs, md, None, cudagraph_runtime_mode=cg_full
                ),
            )

        def propose(
            self,
            input_batch: Any,
            *,
            num_tokens_step0: int,
            uniform_decode: bool,
            num_speculative_tokens: int,
            last_sampled: torch.Tensor | None = None,
            num_rejected: torch.Tensor | None = None,
        ) -> torch.Tensor:
            _ = last_sampled, num_rejected
            self.current_draft_step.zero_()
            n_r = int(input_batch.num_reqs)
            b_pad = max_num_reqs
            cg_full = SimpleNamespace(name="FULL")
            if uniform_decode:
                pf_desc = SimpleNamespace(
                    cg_mode=cg_full,
                    num_tokens=num_tokens_step0,
                    num_reqs=b_pad,
                )
                self.prefill_cudagraph_manager.run_fullgraph(pf_desc)
            else:
                self._prefill(n_r, num_tokens_step0, {"stage": "ragged"}, None)

            self.on_prefill_end(n_r)
            if num_speculative_tokens >= 2:
                # Mirror `AutoRegressiveSpeculator`: Temporarily adapt `num_speculative_steps` for update_fn
                old_steps = self.num_speculative_steps
                self.num_speculative_steps = num_speculative_tokens
                try:
                    dec_desc = SimpleNamespace(
                        cg_mode=cg_full,
                        num_tokens=b_pad,
                        num_reqs=b_pad,
                    )
                    self._multi_step_decode(
                        n_r,
                        False,
                        dec_desc,
                        seq_lens_cpu_upper_bound=torch.full((b_pad,), max_model_len, dtype=torch.int32),
                        num_speculative_tokens=num_speculative_tokens,
                    )
                finally:
                    self.num_speculative_steps = old_steps
            return self.draft_tokens[:n_r, :num_speculative_tokens].clone()

    class FakeMTPSpeculator(FakeAutoRegressiveSpeculator):
        pass

    # Install fake vllm speculator modules and run real Nemochonk hook installers:
    vllm_pkg = types.ModuleType("vllm")
    v1_pkg = types.ModuleType("vllm.v1")
    w_pkg = types.ModuleType("vllm.v1.worker")
    gpu_pkg = types.ModuleType("vllm.v1.worker.gpu")
    sd_pkg = types.ModuleType("vllm.v1.worker.gpu.spec_decode")
    spec_mod = types.ModuleType("vllm.v1.worker.gpu.spec_decode.speculator")
    ar_pkg = types.ModuleType("vllm.v1.worker.gpu.spec_decode.autoregressive")
    ar_spec_mod = types.ModuleType("vllm.v1.worker.gpu.spec_decode.autoregressive.speculator")
    mtp_pkg = types.ModuleType("vllm.v1.worker.gpu.spec_decode.mtp")
    mtp_spec_mod = types.ModuleType("vllm.v1.worker.gpu.spec_decode.mtp.speculator")
    eagle_pkg = types.ModuleType("vllm.v1.worker.gpu.spec_decode.eagle")
    eagle_spec_mod = types.ModuleType("vllm.v1.worker.gpu.spec_decode.eagle.speculator")

    spec_mod.DraftModelSpeculator = FakeDraftModelSpeculator  # type: ignore[attr-defined]
    ar_spec_mod.AutoRegressiveSpeculator = FakeAutoRegressiveSpeculator  # type: ignore[attr-defined]
    ar_spec_mod.update_draft_inputs = _update_draft_inputs_eager  # type: ignore[attr-defined]
    mtp_spec_mod.MTPSpeculator = FakeMTPSpeculator  # type: ignore[attr-defined]
    eagle_spec_mod.EagleSpeculator = FakeMTPSpeculator  # type: ignore[attr-defined]

    for m_name, m_obj in (
        ("vllm", vllm_pkg),
        ("vllm.v1", v1_pkg),
        ("vllm.v1.worker", w_pkg),
        ("vllm.v1.worker.gpu", gpu_pkg),
        ("vllm.v1.worker.gpu.spec_decode", sd_pkg),
        ("vllm.v1.worker.gpu.spec_decode.speculator", spec_mod),
        ("vllm.v1.worker.gpu.spec_decode.autoregressive", ar_pkg),
        ("vllm.v1.worker.gpu.spec_decode.autoregressive.speculator", ar_spec_mod),
        ("vllm.v1.worker.gpu.spec_decode.mtp", mtp_pkg),
        ("vllm.v1.worker.gpu.spec_decode.mtp.speculator", mtp_spec_mod),
        ("vllm.v1.worker.gpu.spec_decode.eagle", eagle_pkg),
        ("vllm.v1.worker.gpu.spec_decode.eagle.speculator", eagle_spec_mod),
    ):
        monkeypatch.setitem(sys.modules, m_name, m_obj)

    monkeypatch.setattr(cert2_mod, "_MTP_SHARED_CERT2_HOOK_INSTALLED", False)
    monkeypatch.setattr(dd_mod, "_SPECULATOR_EOS_HOOK_INSTALLED", False)
    monkeypatch.setattr(dsa_mod, "_INPLACE_DRAFT_META_SPECULATOR_HOOKED", False)

    assert cert2_mod.install_mtp_shared_cert2_hook() is True
    assert dd_mod.install_eos_draft_stop_hook() is True
    dsa_mod.install_inplace_draft_metadata_hooks()

    spec_fused = FakeMTPSpeculator()
    spec_fused.capture()

    assert spec_fused._nemochonk_fused_multistep_active is True
    assert (4, 4, 3, False) in spec_fused._nemochonk_mega_graphs
    assert (4, 4, 3, True) in spec_fused._nemochonk_mega_graphs
    assert (3, 4, 2, True) in spec_fused._nemochonk_mega_graphs
    assert (4, 3, False) in spec_fused._nemochonk_dec_graphs

    # Build a second speculator with `VLLM_NEMOCHONK_FUSED_MTP_MULTISTEP_GRAPH="0"` as our exact
    # step-by-step eager reference oracle!
    spec_ref = FakeMTPSpeculator()
    with monkeypatch.context() as mp_ref:
        mp_ref.setenv("VLLM_NEMOCHONK_FUSED_MTP_MULTISTEP_GRAPH", "0")
        mp_ref.setenv("VLLM_NEMOCHONK_EOS_DRAFT_STOP", "0")
        spec_ref.capture()
    assert not spec_ref._nemochonk_mega_graphs

    def _seed_batch_state(
        sp: FakeMTPSpeculator,
        *,
        idx_map: list[int],
        q_prev: int,
        num_tok_0: int,
        lti_list: list[int],
        base_positions: list[int],
        seq_lens_0: list[int],
        temps: list[float],
        min_ps: list[float],
        seeds: list[int],
        step_salt: int,
    ) -> SimpleNamespace:
        n_r = len(idx_map)
        sp.idx_mapping.fill_(-1)
        sp.idx_mapping[:n_r] = torch.tensor(idx_map, dtype=idx_dtype)
        sp.last_token_indices.zero_()
        sp.last_token_indices[:n_r] = torch.tensor(lti_list, dtype=torch.int64)
        sp.temperature.copy_(torch.tensor(temps, dtype=torch.float32))
        sp.seeds.copy_(torch.tensor(seeds, dtype=torch.int64))

        gen_in = torch.Generator().manual_seed(9000 + step_salt)
        sp.input_buffers.input_ids.zero_()
        sp.input_buffers.input_ids[:num_tok_0] = torch.randint(
            0, vocab_size, (num_tok_0,), generator=gen_in, dtype=torch.int32
        )
        sp.hidden_states.zero_()
        sp.hidden_states[:num_tok_0] = (
            torch.randn((num_tok_0, h_dim), generator=gen_in, dtype=torch.float32) * 0.6
        ).to(torch.bfloat16)

        sp.input_buffers.positions.zero_()
        for r_i, lti_val in enumerate(lti_list):
            p_end = base_positions[r_i]
            for back in range(min(q_prev, lti_val + 1)):
                sp.input_buffers.positions[lti_val - back] = max(0, p_end - back)

        sp.input_buffers.seq_lens.zero_()
        sp.input_buffers.seq_lens[:n_r] = torch.tensor(seq_lens_0, dtype=torch.int32)
        sp.draft_tokens.fill_(-99)
        sp.draft_logits.fill_(-float("inf"))

        active_t = [temps[r] for r in idx_map]
        active_mp = [min_ps[r] for r in idx_map]
        all_greedy = all(t == 0.0 for t in active_t)
        sp._nemochonk_draft_cert2_ctx = Cert2SamplingContext(
            expanded_idx_mapping=sp.idx_mapping[:n_r].clone(),
            temperature_gpu=sp.temperature,
            min_p_gpu=torch.tensor(min_ps, dtype=torch.float32),
            num_logit_rows=n_r,
            is_draft=True,
        )
        sp._nemochonk_draft_all_greedy_pending = all_greedy
        batch_seq_lens = torch.zeros(max_num_reqs, dtype=torch.int32)
        batch_seq_lens[:n_r] = torch.tensor(seq_lens_0, dtype=torch.int32)
        return SimpleNamespace(
            num_reqs=n_r,
            idx_mapping=sp.idx_mapping[:n_r].clone(),
            seq_lens=batch_seq_lens,
            num_rejected=torch.zeros(max_num_reqs, dtype=torch.int32),
            sampling_metadata=None,
        )

    # -----------------------------------------------------------------------
    # Case 1: 3-Step `G_mega` Replay 1 (`B_actual = 2 < B_pad = 4`, `q_prev = 4`, `K = 3`,
    # mixed `T = 0.0` + `T = 1.0, min_p = 0.05`, AND `last_sampled` containing `eos_token_id`
    # to prove `draft_depth.py` `_EarlyEosDraftStop` host-sync is bypassed cleanly!)
    # -----------------------------------------------------------------------
    common_kw_1 = dict(
        idx_map=[2, 0],
        q_prev=4,
        num_tok_0=16,
        lti_list=[3, 7],
        base_positions=[62, 130],
        seq_lens_0=[63, 131],
        temps=[1.0, 0.5, 0.0, 0.5],     # req 2 -> T=0.0 (greedy), req 0 -> T=1.0
        min_ps=[0.05, 0.05, 0.0, 0.05],  # req 0 -> min_p=0.05
        seeds=[12345, 22222, 33333, 44444],
        step_salt=1,
    )
    b1_fused = _seed_batch_state(spec_fused, **common_kw_1)
    b1_ref = _seed_batch_state(spec_ref, **common_kw_1)

    eager_events.clear()
    last_sampled_eos = torch.full((max_num_reqs,), eos_token_id, dtype=torch.int64)
    out1_fused = spec_fused.propose(
        b1_fused,
        num_rejected=b1_fused.num_rejected,
        num_tokens_step0=16,
        uniform_decode=True,
        num_speculative_tokens=3,
        last_sampled=last_sampled_eos,
    )
    fused_events_1 = list(eager_events)
    assert fused_events_1 == [], (
        f"G_mega replay must execute ZERO eager stage/sample/decode calls, got {fused_events_1}"
    )
    assert spec_fused._nemochonk_mega_graphs[(4, 4, 3, False)].replay_count == 1
    assert torch.all(torch.isneginf(spec_fused._nemochonk_draft_logits_scratch))

    with monkeypatch.context() as mp_ref:
        mp_ref.setenv("VLLM_NEMOCHONK_FUSED_MTP_MULTISTEP_GRAPH", "0")
        mp_ref.setenv("VLLM_NEMOCHONK_EOS_DRAFT_STOP", "0")
        out1_ref = spec_ref.propose(
            b1_ref,
            num_rejected=b1_ref.num_rejected,
            num_tokens_step0=16,
            uniform_decode=True,
            num_speculative_tokens=3,
            last_sampled=last_sampled_eos,
        )

    assert torch.equal(out1_fused, out1_ref), f"{out1_fused.tolist()} != {out1_ref.tolist()}"
    for req_id in (2, 0):
        _assert_0ulp_f32(
            spec_fused.draft_logits[req_id, :3],
            spec_ref.draft_logits[req_id, :3],
            f"Case 1 G_mega draft_logits req={req_id}",
        )
    # Dummy padded requests (1, 3) were NEVER written in `draft_logits`:
    for unused_req in (1, 3):
        assert torch.all(torch.isneginf(spec_fused.draft_logits[unused_req]))

    # -----------------------------------------------------------------------
    # Case 2: Dynamic `K = 3 -> K = 2` Switching + `all_greedy` (`greedy_fast = True`)
    # (`B_actual = 3 < B_pad = 4`, `q_prev = 3`, `K = 2`)
    # -----------------------------------------------------------------------
    common_kw_2 = dict(
        idx_map=[1, 3, 0],
        q_prev=3,
        num_tok_0=12,
        lti_list=[2, 5, 8],
        base_positions=[18, 95, 200],
        seq_lens_0=[19, 96, 201],
        temps=[0.0, 0.0, 0.0, 0.0],
        min_ps=[0.0, 0.0, 0.0, 0.0],
        seeds=[1, 2, 3, 4],
        step_salt=2,
    )
    b2_fused = _seed_batch_state(spec_fused, **common_kw_2)
    b2_ref = _seed_batch_state(spec_ref, **common_kw_2)

    eager_events.clear()
    out2_fused = spec_fused.propose(
        b2_fused,
        num_rejected=b2_fused.num_rejected,
        num_tokens_step0=12,
        uniform_decode=True,
        num_speculative_tokens=2,
    )
    assert eager_events == []
    assert spec_fused._nemochonk_mega_graphs[(3, 4, 2, True)].replay_count == 1
    assert out2_fused.shape == (3, 2)

    with monkeypatch.context() as mp_ref:
        mp_ref.setenv("VLLM_NEMOCHONK_FUSED_MTP_MULTISTEP_GRAPH", "0")
        mp_ref.setenv("VLLM_NEMOCHONK_EOS_DRAFT_STOP", "0")
        out2_ref = spec_ref.propose(
            b2_ref,
            num_rejected=b2_ref.num_rejected,
            num_tokens_step0=12,
            uniform_decode=True,
            num_speculative_tokens=2,
        )
    assert torch.equal(out2_fused, out2_ref)

    # -----------------------------------------------------------------------
    # Case 3: Multi-Replay Proof on the ALREADY-CAPTURED `(4, 4, 3, False)` `G_mega`
    # with DIFFERENT `B_actual = 3`, DIFFERENT `min_p = 0.12`, DIFFERENT `seeds` & `positions`!
    # Proves zero frozen/stale capture-time pointers!
    # -----------------------------------------------------------------------
    common_kw_3 = dict(
        idx_map=[3, 1, 2],
        q_prev=4,
        num_tok_0=16,
        lti_list=[3, 7, 11],
        base_positions=[10, 127, 300],
        seq_lens_0=[11, 128, 301],
        temps=[0.0, 0.9, 0.0, 1.1],
        min_ps=[0.0, 0.12, 0.0, 0.08],
        seeds=[99991, 88882, 77773, 66664],
        step_salt=3,
    )
    b3_fused = _seed_batch_state(spec_fused, **common_kw_3)
    b3_ref = _seed_batch_state(spec_ref, **common_kw_3)

    eager_events.clear()
    out3_fused = spec_fused.propose(
        b3_fused,
        num_rejected=b3_fused.num_rejected,
        num_tokens_step0=16,
        uniform_decode=True,
        num_speculative_tokens=3,
    )
    assert eager_events == []
    assert spec_fused._nemochonk_mega_graphs[(4, 4, 3, False)].replay_count == 2
    assert torch.all(torch.isneginf(spec_fused._nemochonk_draft_logits_scratch))

    with monkeypatch.context() as mp_ref:
        mp_ref.setenv("VLLM_NEMOCHONK_FUSED_MTP_MULTISTEP_GRAPH", "0")
        mp_ref.setenv("VLLM_NEMOCHONK_EOS_DRAFT_STOP", "0")
        out3_ref = spec_ref.propose(
            b3_ref,
            num_rejected=b3_ref.num_rejected,
            num_tokens_step0=16,
            uniform_decode=True,
            num_speculative_tokens=3,
        )
    assert torch.equal(out3_fused, out3_ref)
    for req_id in (3, 1, 2):
        _assert_0ulp_f32(
            spec_fused.draft_logits[req_id, :3],
            spec_ref.draft_logits[req_id, :3],
            f"Case 3 multi-replay G_mega draft_logits req={req_id}",
        )

    # -----------------------------------------------------------------------
    # Case 4: Ragged-Prefill Tail `G_dec[(4, 3, False)]` Fallback
    # (`uniform_decode = False`, `num_tokens_step0 = 11`: step 0 runs eager `_prefill`,
    # steps 1..2 execute as ONE single `G_dec` replay!)
    # -----------------------------------------------------------------------
    common_kw_4 = dict(
        idx_map=[0, 2, 1],
        q_prev=3,
        num_tok_0=11,
        lti_list=[2, 6, 10],
        base_positions=[40, 140, 240],
        seq_lens_0=[41, 141, 241],
        temps=[0.85, 0.0, 0.75, 0.0],
        min_ps=[0.06, 0.0, 0.04, 0.0],
        seeds=[5151, 6262, 7373, 8484],
        step_salt=4,
    )
    b4_fused = _seed_batch_state(spec_fused, **common_kw_4)
    b4_ref = _seed_batch_state(spec_ref, **common_kw_4)

    eager_events.clear()
    out4_fused = spec_fused.propose(
        b4_fused,
        num_rejected=b4_fused.num_rejected,
        num_tokens_step0=11,
        uniform_decode=False,
        num_speculative_tokens=3,
    )
    # Step 0 ran eager `compute_logits(m=3)` + `on_prefill_end(n=3)`, and steps 1..2 ran `G_dec`
    # (`eager_multi_step_decode` was NOT called!):
    assert "eager_multi_step_decode(n=3)" not in eager_events
    assert spec_fused._nemochonk_dec_graphs[(4, 3, False)].replay_count == 1
    assert torch.all(torch.isneginf(spec_fused._nemochonk_draft_logits_scratch))

    with monkeypatch.context() as mp_ref:
        mp_ref.setenv("VLLM_NEMOCHONK_FUSED_MTP_MULTISTEP_GRAPH", "0")
        mp_ref.setenv("VLLM_NEMOCHONK_EOS_DRAFT_STOP", "0")
        out4_ref = spec_ref.propose(
            b4_ref,
            num_rejected=b4_ref.num_rejected,
            num_tokens_step0=11,
            uniform_decode=False,
            num_speculative_tokens=3,
        )
    assert torch.equal(out4_fused, out4_ref)
    for req_id in (0, 2, 1):
        _assert_0ulp_f32(
            spec_fused.draft_logits[req_id, :3],
            spec_ref.draft_logits[req_id, :3],
            f"Case 4 ragged-prefill G_dec draft_logits req={req_id}",
        )

    # -----------------------------------------------------------------------
    # Case 5: Non-`CERT=2` Batch (`_nemochonk_draft_cert2_ctx = None`, e.g. `logit_bias` / grammar)
    # Falls back cleanly to 1-step graph + eager dense path without touching `G_mega` / `G_dec`!
    # -----------------------------------------------------------------------
    b5 = _seed_batch_state(spec_fused, **common_kw_1)
    spec_fused._nemochonk_draft_cert2_ctx = None
    spec_fused._nemochonk_draft_all_greedy_pending = False
    prev_mega_cnt = spec_fused._nemochonk_mega_graphs[(4, 4, 3, False)].replay_count
    out5 = spec_fused.propose(
        b5,
        num_rejected=b5.num_rejected,
        num_tokens_step0=16,
        uniform_decode=True,
        num_speculative_tokens=3,
    )
    assert out5.shape == (2, 3)
    assert spec_fused._nemochonk_mega_graphs[(4, 4, 3, False)].replay_count == prev_mega_cnt

    # -----------------------------------------------------------------------
    # Case 6: `TP = 3` (`tp_size = 3`) Sharded `all_gather` `G_mega` & `G_dec` `0-ULP` Proof
    # Simulates Rank 1 (`vocab_start = 128`, `n_shard = 128`, `org_vocab = 384`) executing
    # full 3-rank `CERT=2` `all_gather(local_lb)` + inline `lb_tp_size = 3` reduction +
    # `all_gather(local_pkt)` inside captured `G_mega` across 3 steps!
    # -----------------------------------------------------------------------
    tp3 = 3
    n_sh3 = 128
    org_v3 = tp3 * n_sh3
    w_tp3 = (torch.randn((org_v3, h_dim), generator=g, dtype=torch.float32) * 0.4).to(
        torch.bfloat16
    )
    peer_shards = [
        _pack_host_cert2_and_bf12_head(
            lib, w_tp3[r * n_sh3 : (r + 1) * n_sh3], vocab_start=r * n_sh3, tp_size=tp3
        )
        for r in range(tp3)
    ]

    # Stateful peer simulator so Rank 1's `all_gather_fn` gathers real Rank 0, 1, 2
    # `local_lb` and `local_pkt` computed by `lib.cert2_*_v3` on peer shards!
    peer_state: dict[str, Any] = {"last_hs": None, "b_pad": 0, "s_cap": 0}

    def _tp3_all_gather(local_t: torch.Tensor, dim: int = 0) -> torch.Tensor:
        assert dim == 0
        hs_cur = peer_state["last_hs"]
        bp = int(peer_state["b_pad"])
        sc = int(peer_state["s_cap"])
        assert isinstance(hs_cur, torch.Tensor)
        if local_t.dtype == torch.float32:
            # Stage B `local_lb` all_gather `[1, bp] -> [3, bp]`:
            lbs = []
            for r_i in range(tp3):
                if r_i == 1:
                    lbs.append(local_t[0])
                else:
                    lm_p, c2_p, _ = peer_shards[r_i]
                    c2_p.ensure_workspace(bp, sc, torch.device("cpu"))
                    lb_p = torch.empty((bp,), dtype=torch.float32)
                    pkt_p = torch.empty((1, 1 + bp + bp * sc), dtype=torch.int64)
                    ub_p = torch.empty((bp, n_sh3), dtype=torch.float32)
                    rc_p = lib.cert2_quant_act_and_screen_v3(
                        ctypes.c_void_p(hs_cur.data_ptr()),
                        ctypes.c_void_p(c2_p.q_w.data_ptr()),
                        ctypes.c_void_p(c2_p.s_w.data_ptr()),
                        ctypes.c_void_p(c2_p.rw_err.data_ptr()),
                        ctypes.c_void_p(c2_p.rw_hat_norm.data_ptr()),
                        ctypes.c_void_p(c2_p.q_x.data_ptr()),
                        ctypes.c_void_p(c2_p.s_x.data_ptr()),
                        ctypes.c_void_p(c2_p.norm_x.data_ptr()),
                        ctypes.c_void_p(c2_p.norm_err_x.data_ptr()),
                        ctypes.c_void_p(ub_p.data_ptr()),
                        ctypes.c_void_p(lb_p.data_ptr()),
                        ctypes.c_void_p(c2_p.cta_lb_buf.data_ptr()),
                        ctypes.c_void_p(c2_p.cta_arrival_cnt.data_ptr()),
                        ctypes.c_void_p(pkt_p.data_ptr()),
                        ctypes.c_void_p(peer_state["idx_ptr"]),
                        1,
                        ctypes.c_void_p(0),
                        ctypes.c_void_p(0),
                        ctypes.c_void_p(0),
                        ctypes.c_void_p(0),
                        0,
                        ctypes.c_void_p(c2_p.row_mode_buf.data_ptr()),
                        ctypes.c_void_p(c2_p.row_temp_buf.data_ptr()),
                        ctypes.c_void_p(c2_p.row_word_seed_buf.data_ptr()),
                        bp,
                        n_sh3,
                        n_sh3,
                        h_dim,
                        lm_p.shard_indices.org_vocab_start_index,
                        max_num_reqs,
                        1,
                        1,
                        ctypes.c_void_p(0),
                    )
                    assert rc_p == 0
                    peer_state[f"ub_{r_i}"] = ub_p
                    peer_state[f"pkt_{r_i}"] = pkt_p
                    lbs.append(lb_p)
            gathered = torch.stack(lbs, dim=0)
            peer_state["gathered_lb"] = gathered
            return gathered

        # Stage D `local_pkt` all_gather `[1, pkt_words] -> [3, pkt_words]`:
        glb = peer_state["gathered_lb"]
        pkts = []
        for r_i in range(tp3):
            if r_i == 1:
                pkts.append(local_t[0])
            else:
                lm_p, c2_p, bf12_p = peer_shards[r_i]
                lut0, lut1, lut2, lut3 = bf12_p.lut_u32
                pkt_p = peer_state[f"pkt_{r_i}"]
                ub_p = peer_state[f"ub_{r_i}"]
                rc_cp = lib.cert2_compact_and_eval_bf12_v3(
                    ctypes.c_void_p(hs_cur.data_ptr()),
                    ctypes.c_void_p(ub_p.data_ptr()),
                    ctypes.c_void_p(glb.data_ptr()),
                    tp3,
                    ctypes.c_void_p(peer_state["idx_ptr"]),
                    1,
                    ctypes.c_void_p(peer_state["temp_ptr"]),
                    ctypes.c_void_p(peer_state["minp_ptr"]),
                    ctypes.c_void_p(c2_p.row_mode_buf.data_ptr()),
                    ctypes.c_void_p(c2_p.survivor_rows.data_ptr()),
                    ctypes.c_void_p(bf12_p.packed_dense.data_ptr()),
                    ctypes.c_void_p(bf12_p.csr_row_ptr.data_ptr()),
                    ctypes.c_void_p(bf12_p.csr_col_val.data_ptr()),
                    lut0,
                    lut1,
                    lut2,
                    lut3,
                    ctypes.c_void_p(pkt_p.data_ptr()),
                    bp,
                    n_sh3,
                    n_sh3,
                    h_dim,
                    lm_p.shard_indices.org_vocab_start_index,
                    sc,
                    max_num_reqs,
                    1,
                    1,
                    ctypes.c_void_p(0),
                )
                assert rc_cp == 0
                pkts.append(pkt_p[0])
        return torch.stack(pkts, dim=0)

    # Verify full-vocab unsharded speculator vs Rank-1 TP=3 sharded speculator match 0-ULP!
    lm_full_tp3, _, _ = _pack_host_cert2_and_bf12_head(lib, w_tp3)
    lm_rank1_tp3 = peer_shards[1][0]
    lm_rank1_tp3._cert2_all_gather_fn = _tp3_all_gather

    spec_tp1_oracle = FakeMTPSpeculator()
    spec_tp1_oracle.vocab_size = org_v3
    spec_tp1_oracle.model.lm_head = lm_full_tp3
    spec_tp1_oracle.model.logits_processor = SimpleNamespace(
        org_vocab_size=org_v3, soft_cap=None, scale=1.0, head_dtype=torch.float32, use_all_gather=True
    )
    spec_tp1_oracle.draft_logits = torch.full((max_num_reqs, max_k, org_v3), -float("inf"), dtype=torch.float32)
    spec_tp1_oracle.capture()

    spec_tp3_r1 = FakeMTPSpeculator()
    spec_tp3_r1.vocab_size = org_v3
    spec_tp3_r1.model.lm_head = lm_rank1_tp3
    spec_tp3_r1.model.logits_processor = SimpleNamespace(
        org_vocab_size=org_v3, soft_cap=None, scale=1.0, head_dtype=torch.float32, use_all_gather=True
    )
    spec_tp3_r1.draft_logits = torch.full((max_num_reqs, max_k, org_v3), -float("inf"), dtype=torch.float32)

    orig_run_r1 = spec_tp3_r1._run_model

    def _run_model_r1(num_tokens: int, *a: Any, **kw: Any) -> tuple[torch.Tensor, torch.Tensor]:
        out_hs, fb_hs = orig_run_r1(num_tokens, *a, **kw)

        def _sync_peer_hs(
            nt: int = num_tokens,
            ob: torch.Tensor = out_hs,
        ) -> None:
            minp_buf = getattr(spec_tp3_r1, "_nemochonk_min_p", None)
            if minp_buf is None:
                return
            peer_state["b_pad"] = max_num_reqs
            peer_state["s_cap"] = cert2_mod.cert2_effective_survivor_cap(max_num_reqs, tp3)
            peer_state["idx_ptr"] = cert2_mod._ensure_spec_idx_mapping_i32(
                spec_tp3_r1, rows=max_num_reqs
            ).data_ptr()
            peer_state["temp_ptr"] = spec_tp3_r1.temperature.data_ptr()
            peer_state["minp_ptr"] = minp_buf.data_ptr()
            peer_state["last_hs"] = (
                spec_tp3_r1._nemochonk_sample_hs[:max_num_reqs]
                if nt > max_num_reqs
                else ob[:max_num_reqs]
            )

        _sync_peer_hs()
        rec = cert2_mod._ACTIVE_HOST_GRAPH_RECORDER.get()
        if rec is not None:
            rec.add_op(_sync_peer_hs)
        return out_hs, fb_hs

    spec_tp3_r1._run_model = _run_model_r1  # type: ignore[method-assign]
    spec_tp3_r1.capture()

    b_tp1 = _seed_batch_state(spec_tp1_oracle, **common_kw_1)
    b_tp3 = _seed_batch_state(spec_tp3_r1, **common_kw_1)
    out_tp1 = spec_tp1_oracle.propose(
        b_tp1, num_rejected=b_tp1.num_rejected, num_tokens_step0=16, uniform_decode=True, num_speculative_tokens=3
    )
    out_tp3 = spec_tp3_r1.propose(
        b_tp3, num_rejected=b_tp3.num_rejected, num_tokens_step0=16, uniform_decode=True, num_speculative_tokens=3
    )
    assert torch.equal(out_tp3, out_tp1)
    for req_id in (2, 0):
        _assert_0ulp_f32(
            spec_tp3_r1.draft_logits[req_id, :3],
            spec_tp1_oracle.draft_logits[req_id, :3],
            f"Case 6 TP=3 vs TP=1 G_mega draft_logits req={req_id}",
        )


if __name__ == "__main__":
    unittest.main()
