# SPDX-License-Identifier: Apache-2.0
"""Wave 13 — Lane 13D (`cert2 ABI v4`) `0-ULP` Offline Verification Suite.

Verifies all Wave 13D engineering targets on Apple Silicon M3 (`BypassSandbox: false`):
1. `cert2_abi_version() == 4`, `cert2_has_sm121_tma() == 1`, zero-warning compilation under:
   - `-D__CUDACC__=1 -D__CUDA_ARCH__=1210 -Wall -Wextra -Werror` (SM121a device AST check),
   - `-D__CUDACC__=1 -D__CUDA_ARCH__=890 -Wall -Wextra -Werror` (pre-SM120 fallback check),
   - Pure-C++17 `-O2 -std=c++17 -ffp-contract=off -Wall -Wextra -Werror` host simulator,
   plus `wave9.audit_all_csrc_launch_bounds_64regs` (`__launch_bounds__(288, 2)` -> `<= 112 <= 120`
   regs/thread), `<= 64 KiB` SMEM (`26.3..42.3 KiB`), and `1` single `__syncthreads()` in
   `cert2_screen_tc_s8_tma_kernel` (eliminating `87` of `88` full-CTA barriers at `G = 44`).
2. Interleaved `16B`-aligned `float4 wmeta4[N, G]` (`{s_w, rw_err, rw_hat_norm, 0.0f}`) packing
   and single `ld.global.cs.v4.f32` (`11` loads/row at `K = 5632, G = 44`) `0-ULP` parity across
   `M in {1, 2, 3, 4}` (both inline quant and `cert2_screen_gemv_v2_kernel`).
3. `8 + 1` (`288`-thread) warp-specialized 2-stage `L2::evict_first` 1D TMA
   `cert2_screen_tc_s8_tma_kernel<BM, 64>` (`M = 5..64`) `0-ULP` bit-identity vs
   `cert2_screen_tc_s8_kernel` across `M in {1, 2, 3, 4, 5, 12, 16, 24, 48, 64}`, Greedy /
   `min_p` / Coupled Gumbel / Draft dummy rows, env toggles (`VLLM_NEMOCHONK_SM121_TMA_CERT2`,
   `VLLM_NEMOCHONK_SM121_TMA`), and 16B pointer-misalignment fallbacks.
4. Mathematically zero-overflow (`P(overflow) === 0`), zero-host-sync (`0` calls to
   `overflow_event.synchronize()`), `TP * M * 8 B` (`96 B` at `TP=3, M=4`; `120 B` at `TP=3, M=5`)
   AllGather `try_cert2_get_top_tokens` (`VLLM_NEMOCHONK_CERT2_LOCAL_ARGMAX="1"`), while
   preserving full checked `overflow_event.synchronize()` on `try_cert2_screened_get_logits` (`T > 0`).
5. Adversarial uniform `x = 0` at full production shard height `N_padded = 29,184, N_valid = 29,142`
   (all `29,142` rows surviving simultaneously into `[64, 29184]` = `7.47 MiB` with `0` overflow!),
   exact cross-rank tie-breaking (`val_r0 == val_r2` -> picks lower `gid`), `NaN`/`±Inf`/overflowing-L2
   finite safety, and `G_mega` / CUDAGraph static-pointer capture & replay compatibility.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from typing import Any
import unittest
from unittest import mock

import numpy as np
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
import probe_sm121_wave8 as wave8  # noqa: E402
import probe_sm121_wave9 as wave9  # noqa: E402
from spark_nemochonk.bf12_lossless import pack_exp_lut_u32  # noqa: E402
import spark_nemochonk.cert2_lmhead as cert2_mod  # noqa: E402
from spark_nemochonk.cert2_lmhead import (  # noqa: E402
    Cert2PackedHead,
    Cert2SamplingContext,
    _capture_single_graph_fn,
    _emit_captured_cert2_draft_sample_step,
    cert2_has_sm121_tma,
    is_cert2_local_argmax_enabled,
    is_sm121_tma_cert2_enabled,
    reference_exact_fp32_dots,
    reference_pack_cert2_shard,
    set_cert2_lib_for_testing,
    try_cert2_get_top_tokens,
    try_cert2_screened_get_logits,
)
import test_025_wave6_gemv_indexer_gdp_zeroskip as t_wave6  # noqa: E402
import test_026_wave7_tc_moe_cert2_lmhead_eagle as t_wave7  # noqa: E402


_B12X_WEIGHT_MOD: Any = None


def _get_b12x_weight_mod() -> Any:
    global _B12X_WEIGHT_MOD
    if _B12X_WEIGHT_MOD is None:
        _B12X_WEIGHT_MOD = wave3._load_vendored_b12x_weight_mod()
    return _B12X_WEIGHT_MOD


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


def _pack_v4_shard(
    lib: ctypes.CDLL,
    w_bf16: torch.Tensor,
    *,
    vocab_start: int = 0,
    num_org_vocab_padding: int = 0,
    tp_size: int = 1,
    all_gather_fn: Any = None,
) -> tuple[SimpleNamespace, Cert2PackedHead, SimpleNamespace]:
    """Pack `[N, K]` BF16 weight shard via `cert2_pack_weights_v4` + `b12x.pack_bf12_csr_weight`."""
    n, k = int(w_bf16.shape[0]), int(w_bf16.shape[1])
    assert n % 16 == 0 and k % 128 == 0
    g = k // 128
    w_c = w_bf16.detach().contiguous()
    q_w = cert2_mod._alloc_16b_aligned((n, k), torch.int8, w_c.device)
    s_w = torch.empty((n, g), dtype=torch.float32, device=w_c.device)
    rw_err = torch.empty((n, g), dtype=torch.float32, device=w_c.device)
    rw_hat = torch.empty((n, g), dtype=torch.float32, device=w_c.device)
    wmeta4 = cert2_mod._alloc_16b_aligned((n, g, 4), torch.float32, w_c.device)

    rc = int(
        lib.cert2_pack_weights_v4(
            ctypes.c_void_p(w_c.data_ptr()),
            n,
            k,
            ctypes.c_void_p(q_w.data_ptr()),
            ctypes.c_void_p(s_w.data_ptr()),
            ctypes.c_void_p(rw_err.data_ptr()),
            ctypes.c_void_p(rw_hat.data_ptr()),
            ctypes.c_void_p(wmeta4.data_ptr()),
            ctypes.c_void_p(0),
        )
    )
    assert rc == 0, f"cert2_pack_weights_v4 failed with rc={rc}"

    cert2_head = Cert2PackedHead(
        q_w=q_w,
        s_w=s_w,
        rw_err=rw_err,
        rw_hat_norm=rw_hat,
        n=n,
        k=k,
        g=g,
        wmeta4=wmeta4,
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
            num_org_vocab_padding=num_org_vocab_padding,
        ),
    )
    return lm_head, cert2_head, bf12_ns


def _run_tp_lockstep_get_top_tokens(
    logits_proc: Any,
    lm_heads: list[SimpleNamespace],
    hidden_states: torch.Tensor,
    *,
    all_gather_log: list[tuple[tuple[int, ...], int, str]] | None = None,
) -> list[torch.Tensor | None]:
    """Execute `try_cert2_get_top_tokens` across `TP` simulated ranks in lockstep (verifying AllGather byte sizes)."""
    tp_size = len(lm_heads)
    assert tp_size >= 1
    if tp_size == 1:
        lm_heads[0]._cert2_all_gather_fn = None
        return [try_cert2_get_top_tokens(logits_proc, lm_heads[0], hidden_states)]

    # Lockstep coroutine/thread-free multi-rank execution via generator or 2-phase replay:
    # Since each rank calls `all_gather_fn` twice (1st: `local_lb`, 2nd: `local_argmax` or `local_pkt`),
    # we run all `tp_size` ranks in lockstep threads using a `threading.Barrier`!
    import threading

    barrier = threading.Barrier(tp_size)
    staged: list[Any] = [None] * tp_size
    results: list[torch.Tensor | None] = [None] * tp_size
    errors: list[BaseException] = []

    def _make_rank_ag(rank: int) -> Any:
        def _ag(tensor: torch.Tensor, dim: int = 0) -> torch.Tensor:
            staged[rank] = tensor.detach().clone()
            barrier.wait()
            gathered = torch.cat([t for t in staged], dim=dim).contiguous()
            if rank == 0 and all_gather_log is not None:
                nbytes = int(gathered.numel()) * int(gathered.element_size())
                all_gather_log.append((tuple(gathered.shape), nbytes, str(gathered.dtype)))
            barrier.wait()
            return gathered

        return _ag

    for r in range(tp_size):
        lm_heads[r]._cert2_all_gather_fn = _make_rank_ag(r)

    active_ctx = cert2_mod._ACTIVE_CERT2_CTX.get()
    active_rec = cert2_mod._ACTIVE_HOST_GRAPH_RECORDER.get()

    def _worker(rank: int) -> None:
        tok_ctx = cert2_mod._ACTIVE_CERT2_CTX.set(active_ctx)
        tok_rec = (
            cert2_mod._ACTIVE_HOST_GRAPH_RECORDER.set(active_rec)
            if rank == 0 and active_rec is not None
            else None
        )
        try:
            results[rank] = try_cert2_get_top_tokens(
                logits_proc, lm_heads[rank], hidden_states
            )
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)
            barrier.abort()
        finally:
            if tok_rec is not None:
                cert2_mod._ACTIVE_HOST_GRAPH_RECORDER.reset(tok_rec)
            cert2_mod._ACTIVE_CERT2_CTX.reset(tok_ctx)

    threads = [threading.Thread(target=_worker, args=(r,)) for r in range(tp_size)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]
    return results


def _replay_tp_graphs_lockstep(graphs: list[Any]) -> None:
    """Replay `TP` captured graphs op-by-op in lockstep so each rank's all-gather sees current values.

    Every rank's recorded graph holds the same op sequence (screen -> gather lb -> local
    argmax -> gather argmax -> reduce), bound strictly to capture-time `data_ptr()` integers.
    Advancing one op across all ranks at a time reproduces the GPU collective ordering.
    """
    op_counts = [len(g._ops) for g in graphs]
    assert len(set(op_counts)) == 1, f"TP graph op-count mismatch: {op_counts}"
    for op_idx in range(op_counts[0]):
        for g in graphs:
            g._ops[op_idx]()


def _make_workspace_all_gather(heads: list[Any], m: int) -> Any:
    """TP all-gather over live per-rank ABI v4 workspace tensors (capture- and replay-safe)."""

    def _ag(tensor: torch.Tensor, dim: int = 0) -> torch.Tensor:
        if tensor.dtype == torch.float32:
            return torch.stack(
                [h._cert2_packed_head.local_lb_max[:m] for h in heads], dim=0
            )
        return torch.cat(
            [h._cert2_packed_head.local_argmax_pkt[:, :m] for h in heads], dim=0
        )

    return _ag


def _make_draft_step_all_gather(specs: list[Any], m: int, step_s: int = 0) -> Any:
    """TP all-gather over live per-rank draft-step buffers (capture- and replay-safe)."""

    def _ag(tensor: torch.Tensor, dim: int = 0) -> torch.Tensor:
        if tensor.dtype == torch.float32:
            return torch.stack(
                [s._nemochonk_step_local_lb[step_s][:m] for s in specs], dim=0
            )
        return torch.cat(
            [s._nemochonk_step_local_argmax[step_s][:, :m] for s in specs], dim=0
        )

    return _ag


def _run_tp_lockstep_draft_step(
    *,
    lib: ctypes.CDLL,
    logits_proc: Any,
    lm_heads: list[Any],
    specs: list[Any],
    sample_hs: torch.Tensor,
    m: int,
    s_cap: int = 64,
    greedy_fast: bool = True,
) -> list[torch.Tensor]:
    """Eager (non-captured) TP multi-rank reference for `_emit_captured_cert2_draft_sample_step`."""
    import threading

    tp_size = len(specs)
    assert tp_size == len(lm_heads) and tp_size >= 2
    barrier = threading.Barrier(tp_size)
    staged: list[Any] = [None] * tp_size
    errors: list[BaseException] = []

    def _make_rank_ag(rank: int) -> Any:
        def _ag(tensor: torch.Tensor, dim: int = 0) -> torch.Tensor:
            staged[rank] = tensor.detach().clone()
            barrier.wait()
            gathered = torch.cat([t for t in staged], dim=dim).contiguous()
            barrier.wait()
            return gathered

        return _ag

    def _worker(rank: int) -> None:
        try:
            _emit_captured_cert2_draft_sample_step(
                spec=specs[rank],
                lib=lib,
                lm_head=lm_heads[rank],
                logits_proc=logits_proc,
                sample_hs=sample_hs,
                step_s=0,
                b_pad=m,
                s_cap=s_cap,
                greedy_fast=greedy_fast,
                gumbel_sample_fn=None,
                all_gather_fn=_make_rank_ag(rank),
                stream_ptr=0,
            )
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)
            barrier.abort()

    threads = [threading.Thread(target=_worker, args=(r,)) for r in range(tp_size)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]
    return [s._nemochonk_step_sampled_tok[0].clone() for s in specs]


class Lane13DCert2TmaWmeta4LocalArgmaxTests(unittest.TestCase):
    """Comprehensive `0-ULP` unit & integration suite for Wave 13 — Lane 13D (`cert2 ABI v4`)."""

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
        cls._tmpdir = tempfile.TemporaryDirectory(prefix="lane_13d_cert2_v4_", dir="/tmp")
        cls.build_dir = Path(cls._tmpdir.name)

        # 1A. SM121a (`__CUDA_ARCH__=1210`) & SM89 (`__CUDA_ARCH__=890`) `-Wall -Wextra -Werror` device AST checks:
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
            cls.build_dir / "devcheck_sm1210_cert2_lmhead.cpp",
        )
        # Also verify Wave-8 isolated temp-dir CUDA typechecker (without `-I csrc_dir`):
        wave8.typecheck_cudacc_sm121(cls.cxx, CSRC_DIR / "cert2_lmhead.cu", cls.build_dir / "w8_tc")

        # Also check pre-SM120 (`-D__CUDA_ARCH__=890`) device fallback compiles with 0 warnings:
        dev890_cpp = (cls.build_dir / "devcheck_sm1210_cert2_lmhead.cpp").read_text(encoding="utf-8")
        out890 = cls.build_dir / "devcheck_sm890_cert2_lmhead.cpp"
        out890.write_text(dev890_cpp, encoding="utf-8")
        subprocess.run(
            [
                cls.cxx,
                "-x",
                "c++",
                "-std=c++17",
                "-fsyntax-only",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-Wno-unused-parameter",
                "-D__CUDACC__=1",
                "-D__CUDA_ARCH__=890",
                "-I",
                str(stub_dir),
                "-I",
                str(CSRC_DIR),
                str(out890),
            ],
            check=True,
        )

        # 1B. Pure-C++17 (`-ffp-contract=off`) host shared-library build of `csrc/cert2_lmhead.cu`:
        cls.cert2_so = cls.build_dir / "libcert2_lmhead_v4_host.dylib"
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
                "-I",
                str(CSRC_DIR),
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

    def test_01_abi_v4_symbols_smem_launch_bounds_and_single_syncthreads_tma_hygiene(self) -> None:
        self.assertEqual(int(self.lib.cert2_abi_version()), 4)
        self.assertEqual(int(self.lib.cert2_has_sm121_tma()), 1)
        self.assertTrue(cert2_has_sm121_tma())
        self.assertTrue(is_sm121_tma_cert2_enabled())
        self.assertTrue(is_cert2_local_argmax_enabled())

        for sym in (
            "cert2_abi_version",
            "cert2_has_sm121_tma",
            "cert2_last_screen_used_tma",
            "cert2_screen_tma_smem_bytes",
            "cert2_pack_weights",
            "cert2_pack_weights_v4",
            "cert2_pack_wmeta4_from_planar",
            "cert2_quant_act_and_screen",
            "cert2_quant_act_and_screen_ex",
            "cert2_quant_act_and_screen_v3",
            "cert2_quant_act_and_screen_v4",
            "cert2_compact_and_eval_bf12",
            "cert2_compact_and_eval_bf12_ex",
            "cert2_compact_and_eval_bf12_v3",
            "cert2_local_argmax_bf12_v4",
            "cert2_reduce_rank_argmax_v4",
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

        # Verify 2-stage TMA SMEM budgets are strictly <= 64 KiB across BM in {16, 32, 64}:
        smem_16 = int(self.lib.cert2_screen_tma_smem_bytes(16))
        smem_32 = int(self.lib.cert2_screen_tma_smem_bytes(32))
        smem_64 = int(self.lib.cert2_screen_tma_smem_bytes(64))
        self.assertGreater(smem_16, 20000)
        self.assertLess(smem_16, smem_32)
        self.assertLess(smem_32, smem_64)
        self.assertLessEqual(smem_64, 64 * 1024)

        # Verify all `__launch_bounds__` across `csrc/*.cu` leave >= 64 regs/thread and TMA <= 120 regs/thread:
        checked = wave9.audit_all_csrc_launch_bounds_64regs(CSRC_DIR)
        self.assertGreaterEqual(checked, 20)

        cu_src = (CSRC_DIR / "cert2_lmhead.cu").read_text(encoding="utf-8")
        self.assertIn('#include "sm121_tma_common.cuh"', cu_src)
        self.assertIn("ld.global.cs.v4.f32", cu_src)
        self.assertIn("sm121_cp_async_bulk_g2s_evict_first", cu_src)
        self.assertIn("sm121_cp_async_bulk_g2s", cu_src)
        self.assertIn("math_warps_sync_256()", cu_src)

        # Extract `cert2_screen_tc_s8_tma_kernel` body and verify `__launch_bounds__(288, 2)` (<= 112 <= 120 regs)
        # and strictly ONE `__syncthreads()` call (eliminating 87 of 88 full-CTA barriers at G = 44):
        m_tma = re.search(
            r"__launch_bounds__\(\s*288\s*,\s*(\d+)\s*\)\s*void\s+cert2_screen_tc_s8_tma_kernel\b([\s\S]*?)^}\n",
            cu_src,
            re.MULTILINE,
        )
        self.assertIsNotNone(m_tma, "Could not locate cert2_screen_tc_s8_tma_kernel")
        assert m_tma is not None
        min_blocks = int(m_tma.group(1))
        max_regs_hw = (65536 // (288 * min_blocks)) & ~7
        self.assertLessEqual(max_regs_hw, 120)
        self.assertGreaterEqual(max_regs_hw, 64)
        tma_body = m_tma.group(2)
        tma_code_lines = [
            ln for ln in tma_body.splitlines() if not ln.lstrip().startswith("//")
        ]
        syncthreads_calls = sum(ln.count("__syncthreads()") for ln in tma_code_lines)
        self.assertEqual(
            syncthreads_calls,
            1,
            f"Expected strictly 1 __syncthreads() in cert2_screen_tc_s8_tma_kernel, found {syncthreads_calls}",
        )

    def test_02_wmeta4_packing_and_tma_screen_0ulp_across_all_m_modes_and_fallbacks(self) -> None:
        """Verify 0-ULP bit-identity of `wmeta4` + `cert2_screen_tc_s8_tma` across M in {1..64} at K=5632, G=44."""
        gen = torch.Generator(device="cpu").manual_seed(20261304)
        n_padded, n_valid, k_hid = 320, 293, 5632
        g_cnt = k_hid // 128
        self.assertEqual(g_cnt, 44)

        w_bf16 = (torch.randn((n_padded, k_hid), generator=gen, dtype=torch.float32) * 0.08).to(
            torch.bfloat16
        )
        # Plant rare subnormal & high-magnitude BF16 weights:
        w_bf16.view(torch.uint16)[7, 13] = 0x0041
        w_bf16.view(torch.uint16)[191, 4097] = 0x4380
        w_bf16 = w_bf16.contiguous()

        _, head_v4, _ = _pack_v4_shard(self.lib, w_bf16, vocab_start=1000)
        ref_sh = reference_pack_cert2_shard(w_bf16, vocab_start=1000, n_valid=n_valid)

        self.assertEqual(int(head_v4.wmeta4.data_ptr()) & 15, 0)
        self.assertEqual(tuple(head_v4.wmeta4.shape), (n_padded, g_cnt, 4))
        _assert_0ulp_f32(head_v4.s_w, torch.from_numpy(ref_sh.s_w), "s_w vs ref")
        _assert_0ulp_f32(head_v4.rw_err, torch.from_numpy(ref_sh.rw_err), "rw_err vs ref")
        _assert_0ulp_f32(
            head_v4.rw_hat_norm, torch.from_numpy(ref_sh.rw_hat_norm), "rw_hat_norm vs ref"
        )
        _assert_0ulp_f32(head_v4.wmeta4[..., 0], head_v4.s_w, "wmeta4.x == s_w")
        _assert_0ulp_f32(head_v4.wmeta4[..., 1], head_v4.rw_err, "wmeta4.y == rw_err")
        _assert_0ulp_f32(head_v4.wmeta4[..., 2], head_v4.rw_hat_norm, "wmeta4.z == rw_hat")
        _assert_0ulp_f32(
            head_v4.wmeta4[..., 3], torch.zeros_like(head_v4.s_w), "wmeta4.w == 0.0f"
        )

        # Also verify `cert2_pack_wmeta4_from_planar` lazy conversion matches `cert2_pack_weights_v4` 0-ULP:
        head_planar = Cert2PackedHead(
            q_w=head_v4.q_w,
            s_w=head_v4.s_w,
            rw_err=head_v4.rw_err,
            rw_hat_norm=head_v4.rw_hat_norm,
            n=n_padded,
            k=k_hid,
            g=g_cnt,
            wmeta4=None,
        )
        wm_lazy = head_planar.ensure_wmeta4(w_bf16.device, lib=self.lib)
        _assert_0ulp_f32(wm_lazy, head_v4.wmeta4, "lazy planar -> wmeta4 0-ULP")

        x64 = (torch.randn((64, k_hid), generator=gen, dtype=torch.float32) * 0.9).to(
            torch.bfloat16
        ).contiguous()
        max_reqs = 64
        # Mix Greedy (T=0), min_p (T=0.8, mp=0.05), Coupled Gumbel (T=0.9, mp=0.0), and Draft dummy (-1) rows:
        temps = torch.zeros((max_reqs,), dtype=torch.float32)
        min_ps = torch.zeros((max_reqs,), dtype=torch.float32)
        for r in range(max_reqs):
            if r % 3 == 1:
                temps[r] = 0.8
                min_ps[r] = 0.05
            elif r % 3 == 2:
                temps[r] = 0.9
                min_ps[r] = 0.0
        seeds = torch.arange(10001, 10001 + max_reqs, dtype=torch.int64)
        positions = torch.arange(500, 564, dtype=torch.int64)

        head_v4.ensure_workspace(64, 64, x64.device)
        ub_v4 = torch.full((64, n_padded), -12345.0, dtype=torch.float32)
        lb_v4 = torch.empty((64,), dtype=torch.float32)
        ub_v3 = torch.full((64, n_padded), -12345.0, dtype=torch.float32)
        lb_v3 = torch.empty((64,), dtype=torch.float32)
        counts_chk = torch.full((64,), 777, dtype=torch.int32)

        all_ms = (1, 2, 3, 4, 5, 12, 16, 24, 48, 64)
        for m in all_ms:
            for is_draft in (0, 1):
                for use_inline in ((0, 1) if m <= 4 else (1,)):
                    idx_map = torch.arange(m, dtype=torch.int32)
                    if is_draft == 1 and m >= 2:
                        idx_map[m - 1] = -1  # Inactive padded CUDAGraph slot

                    ub_v4.fill_(-12345.0)
                    ub_v3.fill_(-12345.0)
                    counts_chk[:m].fill_(999)
                    xm = x64[:m].contiguous()

                    rc4 = int(
                        self.lib.cert2_quant_act_and_screen_v4(
                            ctypes.c_void_p(xm.data_ptr()),
                            ctypes.c_void_p(head_v4.q_w.data_ptr()),
                            ctypes.c_void_p(head_v4.s_w.data_ptr()),
                            ctypes.c_void_p(head_v4.rw_err.data_ptr()),
                            ctypes.c_void_p(head_v4.rw_hat_norm.data_ptr()),
                            ctypes.c_void_p(head_v4.wmeta4.data_ptr()),
                            ctypes.c_void_p(head_v4.q_x.data_ptr()),
                            ctypes.c_void_p(head_v4.s_x.data_ptr()),
                            ctypes.c_void_p(head_v4.norm_x.data_ptr()),
                            ctypes.c_void_p(head_v4.norm_err_x.data_ptr()),
                            ctypes.c_void_p(head_v4.xmeta4.data_ptr()),
                            ctypes.c_void_p(ub_v4.data_ptr()),
                            ctypes.c_void_p(lb_v4.data_ptr()),
                            ctypes.c_void_p(head_v4.cta_lb_buf.data_ptr()),
                            ctypes.c_void_p(head_v4.cta_arrival_cnt.data_ptr()),
                            ctypes.c_void_p(0),
                            ctypes.c_void_p(counts_chk.data_ptr()),
                            ctypes.c_void_p(idx_map.data_ptr()),
                            1,
                            ctypes.c_void_p(temps.data_ptr()),
                            ctypes.c_void_p(min_ps.data_ptr()),
                            ctypes.c_void_p(seeds.data_ptr()),
                            ctypes.c_void_p(positions[:m].data_ptr()),
                            0,
                            ctypes.c_void_p(head_v4.row_mode_buf.data_ptr()),
                            ctypes.c_void_p(head_v4.row_temp_buf.data_ptr()),
                            ctypes.c_void_p(head_v4.row_word_seed_buf.data_ptr()),
                            m,
                            n_padded,
                            n_valid,
                            k_hid,
                            1000,
                            max_reqs,
                            is_draft,
                            use_inline,
                            ctypes.c_void_p(0),
                        )
                    )
                    self.assertEqual(rc4, 0)
                    self.assertTrue(torch.all(counts_chk[:m] == 0).item())
                    expected_tma = 1 if m >= 5 else 0
                    self.assertEqual(
                        int(self.lib.cert2_last_screen_used_tma()),
                        expected_tma,
                        f"M={m} expected used_tma={expected_tma}",
                    )

                    rc3 = int(
                        self.lib.cert2_quant_act_and_screen_v3(
                            ctypes.c_void_p(xm.data_ptr()),
                            ctypes.c_void_p(head_v4.q_w.data_ptr()),
                            ctypes.c_void_p(head_v4.s_w.data_ptr()),
                            ctypes.c_void_p(head_v4.rw_err.data_ptr()),
                            ctypes.c_void_p(head_v4.rw_hat_norm.data_ptr()),
                            ctypes.c_void_p(head_v4.q_x.data_ptr()),
                            ctypes.c_void_p(head_v4.s_x.data_ptr()),
                            ctypes.c_void_p(head_v4.norm_x.data_ptr()),
                            ctypes.c_void_p(head_v4.norm_err_x.data_ptr()),
                            ctypes.c_void_p(ub_v3.data_ptr()),
                            ctypes.c_void_p(lb_v3.data_ptr()),
                            ctypes.c_void_p(head_v4.cta_lb_buf.data_ptr()),
                            ctypes.c_void_p(head_v4.cta_arrival_cnt.data_ptr()),
                            ctypes.c_void_p(0),
                            ctypes.c_void_p(idx_map.data_ptr()),
                            1,
                            ctypes.c_void_p(temps.data_ptr()),
                            ctypes.c_void_p(min_ps.data_ptr()),
                            ctypes.c_void_p(seeds.data_ptr()),
                            ctypes.c_void_p(positions[:m].data_ptr()),
                            0,
                            ctypes.c_void_p(head_v4.row_mode_buf.data_ptr()),
                            ctypes.c_void_p(head_v4.row_temp_buf.data_ptr()),
                            ctypes.c_void_p(head_v4.row_word_seed_buf.data_ptr()),
                            m,
                            n_padded,
                            n_valid,
                            k_hid,
                            1000,
                            max_reqs,
                            is_draft,
                            use_inline,
                            ctypes.c_void_p(0),
                        )
                    )
                    self.assertEqual(rc3, 0)

                    _assert_0ulp_f32(
                        ub_v4[:m, :n_valid],
                        ub_v3[:m, :n_valid],
                        f"M={m} draft={is_draft} inline={use_inline} UB 0-ULP",
                    )
                    # Padding columns [n_valid, n_padded) untouched:
                    _assert_0ulp_f32(
                        ub_v4[:m, n_valid:],
                        ub_v3[:m, n_valid:],
                        f"M={m} draft={is_draft} tail padding untouched",
                    )
                    _assert_0ulp_f32(
                        lb_v4[:m],
                        lb_v3[:m],
                        f"M={m} draft={is_draft} inline={use_inline} LB 0-ULP",
                    )

        # Verify env-toggle fallback (`VLLM_NEMOCHONK_SM121_TMA_CERT2="0"` & `VLLM_NEMOCHONK_SM121_TMA="0"`)
        # and 16B pointer-misalignment fallback on all 4 TMA buffers (`q_w`, `wmeta4`, `q_x`, `xmeta4`):
        m_fb = 24
        ub_ref24 = torch.empty((m_fb, n_padded), dtype=torch.float32)
        lb_ref24 = torch.empty((m_fb,), dtype=torch.float32)
        self.assertEqual(
            int(
                self.lib.cert2_quant_act_and_screen_v4(
                    ctypes.c_void_p(x64[:m_fb].data_ptr()),
                    ctypes.c_void_p(head_v4.q_w.data_ptr()),
                    ctypes.c_void_p(head_v4.s_w.data_ptr()),
                    ctypes.c_void_p(head_v4.rw_err.data_ptr()),
                    ctypes.c_void_p(head_v4.rw_hat_norm.data_ptr()),
                    ctypes.c_void_p(head_v4.wmeta4.data_ptr()),
                    ctypes.c_void_p(head_v4.q_x.data_ptr()),
                    ctypes.c_void_p(head_v4.s_x.data_ptr()),
                    ctypes.c_void_p(head_v4.norm_x.data_ptr()),
                    ctypes.c_void_p(head_v4.norm_err_x.data_ptr()),
                    ctypes.c_void_p(head_v4.xmeta4.data_ptr()),
                    ctypes.c_void_p(ub_ref24.data_ptr()),
                    ctypes.c_void_p(lb_ref24.data_ptr()),
                    ctypes.c_void_p(0),
                    ctypes.c_void_p(0),
                    ctypes.c_void_p(0),
                    ctypes.c_void_p(0),
                    ctypes.c_void_p(0),
                    0,
                    ctypes.c_void_p(0),
                    ctypes.c_void_p(0),
                    ctypes.c_void_p(0),
                    ctypes.c_void_p(0),
                    0,
                    ctypes.c_void_p(0),
                    ctypes.c_void_p(0),
                    ctypes.c_void_p(0),
                    m_fb,
                    n_padded,
                    n_valid,
                    k_hid,
                    0,
                    0,
                    0,
                    0,
                    ctypes.c_void_p(0),
                )
            ),
            0,
        )
        self.assertEqual(int(self.lib.cert2_last_screen_used_tma()), 1)

        for env_key in ("VLLM_NEMOCHONK_SM121_TMA_CERT2", "VLLM_NEMOCHONK_SM121_TMA"):
            with mock.patch.dict(os.environ, {env_key: "0"}):
                self.assertFalse(is_sm121_tma_cert2_enabled())
                ub_off = torch.empty_like(ub_ref24)
                lb_off = torch.empty_like(lb_ref24)
                rc_off = int(
                    self.lib.cert2_quant_act_and_screen_v4(
                        ctypes.c_void_p(x64[:m_fb].data_ptr()),
                        ctypes.c_void_p(head_v4.q_w.data_ptr()),
                        ctypes.c_void_p(head_v4.s_w.data_ptr()),
                        ctypes.c_void_p(head_v4.rw_err.data_ptr()),
                        ctypes.c_void_p(head_v4.rw_hat_norm.data_ptr()),
                        ctypes.c_void_p(head_v4.wmeta4.data_ptr()),
                        ctypes.c_void_p(head_v4.q_x.data_ptr()),
                        ctypes.c_void_p(head_v4.s_x.data_ptr()),
                        ctypes.c_void_p(head_v4.norm_x.data_ptr()),
                        ctypes.c_void_p(head_v4.norm_err_x.data_ptr()),
                        ctypes.c_void_p(head_v4.xmeta4.data_ptr()),
                        ctypes.c_void_p(ub_off.data_ptr()),
                        ctypes.c_void_p(lb_off.data_ptr()),
                        ctypes.c_void_p(0),
                        ctypes.c_void_p(0),
                        ctypes.c_void_p(0),
                        ctypes.c_void_p(0),
                        ctypes.c_void_p(0),
                        0,
                        ctypes.c_void_p(0),
                        ctypes.c_void_p(0),
                        ctypes.c_void_p(0),
                        ctypes.c_void_p(0),
                        0,
                        ctypes.c_void_p(0),
                        ctypes.c_void_p(0),
                        ctypes.c_void_p(0),
                        m_fb,
                        n_padded,
                        n_valid,
                        k_hid,
                        0,
                        0,
                        0,
                        0,
                        ctypes.c_void_p(0),
                    )
                )
                self.assertEqual(rc_off, 0)
                self.assertEqual(int(self.lib.cert2_last_screen_used_tma()), 0)
                _assert_0ulp_f32(ub_off[:, :n_valid], ub_ref24[:, :n_valid], f"{env_key}=0 UB")
                _assert_0ulp_f32(lb_off, lb_ref24, f"{env_key}=0 LB")

        # Misalign each of the 4 TMA buffers by +4 bytes / +1 byte and prove clean 0-ULP fallback:
        def _make_misaligned_copy(t: torch.Tensor, shift_bytes: int) -> torch.Tensor:
            nbytes = int(t.numel()) * int(t.element_size())
            raw = torch.empty((nbytes + 32,), dtype=torch.uint8)
            base_off = (16 - (int(raw.data_ptr()) & 15)) & 15
            off = base_off + shift_bytes
            assert (int(raw[off:].data_ptr()) & 15) != 0
            view = raw[off : off + nbytes].view(t.dtype).reshape(t.shape)
            view.copy_(t)
            return view

        for which in ("q_w", "wmeta4", "q_x", "xmeta4"):
            qw_t = _make_misaligned_copy(head_v4.q_w, 4) if which == "q_w" else head_v4.q_w
            wm_t = _make_misaligned_copy(head_v4.wmeta4, 4) if which == "wmeta4" else head_v4.wmeta4
            qx_t = _make_misaligned_copy(head_v4.q_x, 4) if which == "q_x" else head_v4.q_x
            xm_t = _make_misaligned_copy(head_v4.xmeta4, 4) if which == "xmeta4" else head_v4.xmeta4
            ub_mis = torch.empty_like(ub_ref24)
            lb_mis = torch.empty_like(lb_ref24)
            rc_mis = int(
                self.lib.cert2_quant_act_and_screen_v4(
                    ctypes.c_void_p(x64[:m_fb].data_ptr()),
                    ctypes.c_void_p(qw_t.data_ptr()),
                    ctypes.c_void_p(head_v4.s_w.data_ptr()),
                    ctypes.c_void_p(head_v4.rw_err.data_ptr()),
                    ctypes.c_void_p(head_v4.rw_hat_norm.data_ptr()),
                    ctypes.c_void_p(wm_t.data_ptr()),
                    ctypes.c_void_p(qx_t.data_ptr()),
                    ctypes.c_void_p(head_v4.s_x.data_ptr()),
                    ctypes.c_void_p(head_v4.norm_x.data_ptr()),
                    ctypes.c_void_p(head_v4.norm_err_x.data_ptr()),
                    ctypes.c_void_p(xm_t.data_ptr()),
                    ctypes.c_void_p(ub_mis.data_ptr()),
                    ctypes.c_void_p(lb_mis.data_ptr()),
                    ctypes.c_void_p(0),
                    ctypes.c_void_p(0),
                    ctypes.c_void_p(0),
                    ctypes.c_void_p(0),
                    ctypes.c_void_p(0),
                    0,
                    ctypes.c_void_p(0),
                    ctypes.c_void_p(0),
                    ctypes.c_void_p(0),
                    ctypes.c_void_p(0),
                    0,
                    ctypes.c_void_p(0),
                    ctypes.c_void_p(0),
                    ctypes.c_void_p(0),
                    m_fb,
                    n_padded,
                    n_valid,
                    k_hid,
                    0,
                    0,
                    0,
                    0,
                    ctypes.c_void_p(0),
                )
            )
            self.assertEqual(rc_mis, 0)
            self.assertEqual(
                int(self.lib.cert2_last_screen_used_tma()),
                0,
                f"Misaligned {which} MUST fall back cleanly to non-TMA kernel",
            )
            _assert_0ulp_f32(ub_mis[:, :n_valid], ub_ref24[:, :n_valid], f"misaligned {which} UB")
            _assert_0ulp_f32(lb_mis, lb_ref24, f"misaligned {which} LB")

    def test_03_tp3_zero_sync_96b_120b_allgather_get_top_tokens_across_all_m_and_t_gt_0_checked_preserved(
        self,
    ) -> None:
        """Verify TP=3 `96–120 B` AllGather, 0 `overflow_event.synchronize()` on T=0, & checked sync preserved on T>0."""
        gen = torch.Generator(device="cpu").manual_seed(20261305)
        tp_size = 3
        shard_n = 256
        shard_valids = (256, 256, 238)  # Last shard has 18 padding rows -> org_vocab_size = 750
        org_vocab_size = sum(shard_valids)
        k_hid = 5632

        w_shards: list[torch.Tensor] = []
        lm_heads: list[SimpleNamespace] = []
        for r in range(tp_size):
            w_r = (torch.randn((shard_n, k_hid), generator=gen, dtype=torch.float32) * 0.12).to(
                torch.bfloat16
            )
            # Plant subnormal BF12+CSR outliers on every shard:
            w_r.view(torch.uint16)[3 + r, 17] = 0x0053
            w_r.view(torch.uint16)[129 + r, 2111] = 0x002F
            w_r = w_r.contiguous()
            w_shards.append(w_r)
            lm_h, cert2_h, _ = _pack_v4_shard(
                self.lib,
                w_r,
                vocab_start=r * shard_n,
                num_org_vocab_padding=shard_n - shard_valids[r],
                tp_size=tp_size,
            )

            # Attach a tripwire `overflow_event` whose `.synchronize()` raises if ever invoked on T=0!
            class _TripwireEvent:
                def __init__(self) -> None:
                    self.sync_calls = 0

                def record(self, _stream: Any = None) -> None:
                    pass

                def synchronize(self) -> None:
                    self.sync_calls += 1
                    raise AssertionError(
                        "overflow_event.synchronize() MUST NOT be called on greedy T=0!"
                    )

            cert2_h.ensure_workspace(64, 64, w_r.device)
            cert2_h.overflow_event = _TripwireEvent()
            lm_heads.append(lm_h)

        w_full_f32 = torch.cat(
            [w_shards[r][: shard_valids[r]].float() for r in range(tp_size)], dim=0
        ).numpy()
        self.assertEqual(w_full_f32.shape, (org_vocab_size, k_hid))

        logits_proc = SimpleNamespace(
            org_vocab_size=org_vocab_size,
            soft_cap=None,
            scale=1.0,
            head_dtype=torch.float32,
            use_all_gather=True,
        )

        x64 = (torch.randn((64, k_hid), generator=gen, dtype=torch.float32) * 0.85).to(
            torch.bfloat16
        ).contiguous()
        ref_logits_64 = reference_exact_fp32_dots(x64.float().numpy(), w_full_f32)
        ref_argmax_64 = torch.from_numpy(np.argmax(ref_logits_64, axis=-1).astype(np.int64))

        for m in (1, 2, 3, 4, 5, 12, 16, 24, 48, 64):
            ag_log: list[tuple[tuple[int, ...], int, str]] = []
            xm = x64[:m].contiguous()
            rank_outs = _run_tp_lockstep_get_top_tokens(
                logits_proc, lm_heads, xm, all_gather_log=ag_log
            )
            for r in range(tp_size):
                self.assertIsNotNone(rank_outs[r], f"Rank {r} returned None at M={m}")
                assert rank_outs[r] is not None
                self.assertTrue(
                    torch.equal(rank_outs[r], ref_argmax_64[:m]),
                    f"M={m} rank={r} argmax mismatch: {rank_outs[r]} vs {ref_argmax_64[:m]}",
                )
                self.assertEqual(
                    lm_heads[r]._cert2_packed_head.overflow_event.sync_calls,
                    0,
                    f"M={m} rank={r} must have 0 overflow_event.synchronize() calls",
                )

            # Verify exact AllGather payload byte sizes:
            # Call 0: `lb_gather` = `[3, M]` float32 = `12 * M` bytes (`48 B` at M=4)
            # Call 1: `local_argmax_gather` = `[3, M]` int64 = `24 * M` bytes (`96 B` at M=4, `120 B` at M=5)!
            self.assertEqual(len(ag_log), 2, f"Expected 2 AllGather calls at M={m}, got {ag_log}")
            self.assertEqual(ag_log[0][:2], ((tp_size, m), tp_size * m * 4))
            self.assertEqual(ag_log[1][:2], ((tp_size, m), tp_size * m * 8))
            if m == 4:
                self.assertEqual(ag_log[1][1], 96)
            elif m == 5:
                self.assertEqual(ag_log[1][1], 120)

        # Verify 3D `[B, Q, K]` input shape preservation:
        x_3d = x64[:12].view(3, 4, k_hid)
        outs_3d = _run_tp_lockstep_get_top_tokens(logits_proc, lm_heads, x_3d)
        assert outs_3d[0] is not None
        self.assertEqual(tuple(outs_3d[0].shape), (3, 4))
        self.assertTrue(torch.equal(outs_3d[0], ref_argmax_64[:12].view(3, 4)))

        # Verify `try_cert2_screened_get_logits` (`T > 0` / sampled) STILL checks overflow & returns None on overflow:
        lm_1, h_1, _ = _pack_v4_shard(self.lib, w_shards[0], vocab_start=0, tp_size=1)
        sync_counter = [0]

        class _CountingEvent:
            def record(self, _stream: Any = None) -> None:
                pass

            def synchronize(self) -> None:
                sync_counter[0] += 1

        lp_1 = SimpleNamespace(
            org_vocab_size=shard_n,
            soft_cap=None,
            scale=1.0,
            head_dtype=torch.float32,
            use_all_gather=True,
        )
        ctx_sampled = Cert2SamplingContext(
            expanded_idx_mapping=torch.zeros((4,), dtype=torch.int32),
            temperature_gpu=torch.tensor([1.0], dtype=torch.float32),
            min_p_gpu=torch.tensor([0.05], dtype=torch.float32),
            num_logit_rows=4,
        )
        tok = cert2_mod._ACTIVE_CERT2_CTX.set(ctx_sampled)
        try:
            # Force `is_cuda`-like event sync check via mock on `cur_stream` or direct overflow return:
            x_zero4 = torch.zeros((4, k_hid), dtype=torch.bfloat16)
            with mock.patch.dict(os.environ, {"VLLM_NEMOCHONK_CERT2_MAX_SURVIVORS": "16"}):
                h_1.ensure_workspace(4, 16, x_zero4.device)
                h_1.overflow_event = _CountingEvent()
                # All 256 rows survive at `x = 0, s_cap = 16` -> `try_cert2_screened_get_logits` MUST detect overflow and return None!
                out_ovf = try_cert2_screened_get_logits(lp_1, lm_1, x_zero4, None, False)
                self.assertIsNone(
                    out_ovf,
                    "Sampled try_cert2_screened_get_logits MUST still detect s_cap overflow and return None!",
                )
        finally:
            cert2_mod._ACTIVE_CERT2_CTX.reset(tok)

    def test_04_adversarial_x_zero_29142_rows_0_overflow_cross_rank_ties_and_nan_inf_safety(
        self,
    ) -> None:
        """Verify 100% of 29,142 rows surviving on uniform x=0 (`[64, 29184]` = 7.47 MiB, 0 overflow), exact ties, & NaN/Inf."""
        gen = torch.Generator(device="cpu").manual_seed(20261306)

        # 4A. Full production shard row count `N_padded = 29,184, N_valid = 29,142` (`[64, 29184]` = 7,471,104 B = 7.47 MiB):
        n_padded_prod, n_valid_prod, k_fast = 29184, 29142, 128
        w_prod = (
            torch.randn((n_padded_prod, k_fast), generator=gen, dtype=torch.float32) * 0.1
        ).to(torch.bfloat16).contiguous()
        lm_prod, head_prod, _ = _pack_v4_shard(
            self.lib,
            w_prod,
            vocab_start=0,
            num_org_vocab_padding=n_padded_prod - n_valid_prod,
            tp_size=1,
        )
        lp_prod = SimpleNamespace(
            org_vocab_size=n_valid_prod,
            soft_cap=None,
            scale=1.0,
            head_dtype=torch.float32,
            use_all_gather=True,
        )

        # Uniform `x = 0` across `M = 4` rows -> ALL `29,142` valid rows survive simultaneously on every row!
        x_zero = torch.zeros((4, k_fast), dtype=torch.bfloat16)

        # Contrast: legacy bounded `VLLM_NEMOCHONK_CERT2_LOCAL_ARGMAX="0"` (`s_cap = 1024 < 29,142`) overflows & returns None:
        with mock.patch.dict(os.environ, {"VLLM_NEMOCHONK_CERT2_LOCAL_ARGMAX": "0"}):
            self.assertFalse(is_cert2_local_argmax_enabled())
            legacy_out = try_cert2_get_top_tokens(lp_prod, lm_prod, x_zero)
            self.assertIsNone(legacy_out, "Legacy bounded s_cap=1024 expected overflow on x=0")

        # ABI v4 `VLLM_NEMOCHONK_CERT2_LOCAL_ARGMAX="1"` pre-allocates `[64, 29184]` (`7.47 MiB`) -> `P(overflow) === 0`!
        v4_zero_out = try_cert2_get_top_tokens(lp_prod, lm_prod, x_zero)
        self.assertIsNotNone(v4_zero_out)
        assert v4_zero_out is not None
        self.assertEqual(tuple(head_prod.greedy_survivor_rows.shape), (64, 29184))
        self.assertEqual(
            int(head_prod.greedy_survivor_rows.numel()) * 4,
            64 * 29184 * 4,  # 7,471,104 B (~7.47 MiB)
        )
        # Every single one of the 29,142 valid rows survived on all 4 batch rows:
        self.assertEqual(head_prod.greedy_survivor_counts[:4].tolist(), [29142, 29142, 29142, 29142])
        # All 29,142 logits equal 0.0f -> lowest global vocab ID `0` wins on every row!
        self.assertEqual(v4_zero_out.tolist(), [0, 0, 0, 0])

        # 4B. Exact Cross-Rank & Intra-Rank Tie-Breaking (`TP = 3`, `K = 5632`):
        tp_size = 3
        sh_n = 64
        k_full = 5632
        w_t0 = (torch.randn((sh_n, k_full), generator=gen, dtype=torch.float32) * 0.05).to(
            torch.bfloat16
        )
        w_t1 = (torch.randn((sh_n, k_full), generator=gen, dtype=torch.float32) * 0.05).to(
            torch.bfloat16
        )
        w_t2 = (torch.randn((sh_n, k_full), generator=gen, dtype=torch.float32) * 0.05).to(
            torch.bfloat16
        )
        hot_vec = torch.ones((k_full,), dtype=torch.bfloat16) * 0.5

        # Case 1 (row 0): Rank 0 row 37 (`gid = 37`) and Rank 2 row 11 (`gid = 139`) have identical winning weights!
        w_t0[37].copy_(hot_vec)
        w_t2[11].copy_(hot_vec)
        # Case 2 (row 1): Rank 1 row 5 (`gid = 69`) and Rank 2 row 2 (`gid = 130`) tie for max on `-hot_vec`!
        w_t1[5].copy_(-hot_vec)
        w_t2[2].copy_(-hot_vec)
        # Case 3 (row 2): Intra-shard + cross-shard 4-way tie on Rank 2 rows 19 & 44 (`gid = 147, 172`) using col-0 spike:
        col0_spike = torch.zeros((k_full,), dtype=torch.bfloat16)
        col0_spike[0] = 4.0
        w_t0[:, 0] = -1.0
        w_t1[:, 0] = -1.0
        w_t2[:, 0] = -1.0
        w_t2[19, 0] = 3.0
        w_t2[44, 0] = 3.0

        tie_heads = [
            _pack_v4_shard(self.lib, w_t0.contiguous(), vocab_start=0, tp_size=tp_size)[0],
            _pack_v4_shard(self.lib, w_t1.contiguous(), vocab_start=sh_n, tp_size=tp_size)[0],
            _pack_v4_shard(self.lib, w_t2.contiguous(), vocab_start=2 * sh_n, tp_size=tp_size)[0],
        ]
        lp_tie = SimpleNamespace(
            org_vocab_size=tp_size * sh_n,
            soft_cap=None,
            scale=1.0,
            head_dtype=torch.float32,
            use_all_gather=True,
        )

        x_tie = torch.stack(
            [
                hot_vec,                           # Row 0: tie between gid=37 (r0) and gid=139 (r2) -> 37
                -hot_vec,                          # Row 1: tie between gid=69 (r1) and gid=130 (r2) -> 69
                col0_spike,                        # Row 2: tie between gid=147 (r2) and gid=172 (r2) -> 147
                torch.zeros_like(hot_vec),         # Row 3: 192-way uniform x=0 tie across all 3 ranks -> 0
            ],
            dim=0,
        ).contiguous()
        tie_outs = _run_tp_lockstep_get_top_tokens(lp_tie, tie_heads, x_tie)
        for r in range(tp_size):
            assert tie_outs[r] is not None
            self.assertEqual(tie_outs[r].tolist(), [37, 69, 147, 0])

        # 4C. `NaN`, `+Inf`, `-Inf`, and L2-overflowing huge finite BF16 (`1e20` with zero weight group) safety:
        # Use BF16 exponent 122 (`-0.03125` / `+0.046875`, the #1 peak exponent of `N(0, 0.05)` in the shard's
        # global 15-entry BF12 `exp_lut`) at col 0 so col 0 is 100% dense BF12 (0 CSR `0.0_dense` decomposition):
        w_t0_inf = w_t0.clone()
        w_t0_inf[:, 0] = -0.03125
        w_t1_zero_grp = w_t1.clone()
        w_t1_zero_grp[:, 0] = -0.03125
        w_t1_zero_grp[23, :128] = 0.0  # Group 0 all-zeros -> `rw_err = 0.0`, so `norm_x = +Inf` makes `Inf * 0 = NaN` in UB!
        w_t1_zero_grp[23, 128:] = 2.0  # Huge positive dot on groups 1..43 -> true winner (`gid = 64 + 23 = 87`)!
        w_t2_inf = w_t2.clone()
        w_t2_inf[:, 0] = -0.03125
        w_t2_inf[19, 0] = 0.046875
        w_t2_inf[44, 0] = 0.046875
        nan_heads = [
            _pack_v4_shard(self.lib, w_t0_inf.contiguous(), vocab_start=0, tp_size=tp_size)[0],
            _pack_v4_shard(self.lib, w_t1_zero_grp.contiguous(), vocab_start=sh_n, tp_size=tp_size)[0],
            _pack_v4_shard(self.lib, w_t2_inf.contiguous(), vocab_start=2 * sh_n, tp_size=tp_size)[0],
        ]

        x_nan = torch.zeros((k_full,), dtype=torch.bfloat16)
        x_nan[0] = float("nan")

        x_pos_inf = torch.zeros((k_full,), dtype=torch.bfloat16)
        x_pos_inf[0] = float("inf")  # `w_t2_inf[19, 0] = 0.046875` & `w_t2_inf[44, 0] = 0.046875` -> `+Inf` tie -> `gid = 147`!

        x_neg_inf = torch.zeros((k_full,), dtype=torch.bfloat16)
        x_neg_inf[0] = float("-inf")  # `w_t0_inf[0, 0] = -0.03125` -> `-Inf * -0.03125 = +Inf` at `gid = 0`!

        x_huge_fin = torch.full((k_full,), 1.0e20, dtype=torch.bfloat16)  # Finite BF16, `sum(x^2) = +Inf`!

        x_special = torch.stack([x_nan, x_pos_inf, x_neg_inf, x_huge_fin], dim=0).contiguous()
        special_outs = _run_tp_lockstep_get_top_tokens(lp_tie, nan_heads, x_special)
        with mock.patch.dict(os.environ, {"VLLM_NEMOCHONK_CERT2_LOCAL_ARGMAX": "0"}):
            # Legacy bounded `packet_argmax` marks NaN/Inf `ub=NaN` rows as `count=0 -> overflow` (`None`),
            # whereas ABI v4 unbounded `local_argmax` includes `isnan(ub)` & seeds `gid=0` on all-NaN with 0 host sync:
            legacy_nan_inf_outs = _run_tp_lockstep_get_top_tokens(
                lp_tie, nan_heads, x_special[:3].contiguous()
            )

        w_special_full = torch.cat([w_t0_inf, w_t1_zero_grp, w_t2_inf], dim=0).float().numpy()
        ref_huge_winner = int(
            np.argmax(reference_exact_fp32_dots(x_huge_fin.float().numpy(), w_special_full))
        )
        self.assertEqual(ref_huge_winner, sh_n + 23)

        for r in range(tp_size):
            self.assertIsNone(legacy_nan_inf_outs[r])
            assert special_outs[r] is not None
            got_sp = special_outs[r].tolist()
            self.assertEqual(got_sp[0], 0, "All-NaN row must deterministically seed gid=0")
            self.assertEqual(got_sp[1], 147, "+Inf tie must pick lowest gid=147")
            self.assertEqual(got_sp[2], 0, "-Inf * -1.0 = +Inf must pick lowest gid=0")
            self.assertEqual(
                got_sp[3],
                ref_huge_winner,
                "Huge finite x (norm_x=+Inf, rw_err=0 -> UB=NaN) must still find exact BF12 winner!",
            )

    def test_05_cudagraph_static_pointer_replay_and_gmega_draft_greedy_local_argmax(self) -> None:
        """Verify static-pointer CUDAGraph capture/replay of `try_cert2_get_top_tokens` + `G_mega` draft steps."""
        gen = torch.Generator(device="cpu").manual_seed(20261307)
        n_vocab, k_hid = 256, 5632
        w_bf16 = (torch.randn((n_vocab, k_hid), generator=gen, dtype=torch.float32) * 0.1).to(
            torch.bfloat16
        ).contiguous()
        lm_head, cert2_h, _ = _pack_v4_shard(self.lib, w_bf16, vocab_start=0, tp_size=1)
        logits_proc = SimpleNamespace(
            org_vocab_size=n_vocab,
            soft_cap=None,
            scale=1.0,
            head_dtype=torch.float32,
            use_all_gather=True,
        )

        # 5A. Capture `try_cert2_get_top_tokens` (`M = 8`, exercising 8+1 TMA screen + unbounded local argmax)
        # into `_HostRecordedGraphExec` and replay across 3 distinct in-place `x_static` mutations (including `x = 0`):
        x_static = (torch.randn((8, k_hid), generator=gen, dtype=torch.float32) * 0.7).to(
            torch.bfloat16
        ).contiguous()
        out_holder: list[torch.Tensor] = []

        def _cg_body() -> None:
            res = try_cert2_get_top_tokens(logits_proc, lm_head, x_static)
            assert res is not None
            out_holder.clear()
            out_holder.append(res)

        graph = _capture_single_graph_fn(
            spec=SimpleNamespace(), dev=x_static.device, pool=None, body_fn=_cg_body
        )
        captured_out = out_holder[0]
        self.assertEqual(int(captured_out.data_ptr()), int(cert2_h.argmax_buf.data_ptr()))

        w_f32 = w_bf16.float().numpy()
        for step_idx in range(3):
            if step_idx == 1:
                x_new = torch.zeros_like(x_static)  # Full 256-row tie inside replayed graph!
            else:
                x_new = (
                    torch.randn((8, k_hid), generator=gen, dtype=torch.float32)
                    * (0.6 + 0.3 * step_idx)
                ).to(torch.bfloat16)
            x_static.copy_(x_new)
            graph.replay()
            ref_ids = (
                torch.zeros((8,), dtype=torch.int64)
                if step_idx == 1
                else torch.from_numpy(
                    np.argmax(
                        reference_exact_fp32_dots(x_static.float().numpy(), w_f32),
                        axis=-1,
                    ).astype(np.int64)
                )
            )
            self.assertTrue(
                torch.equal(captured_out, ref_ids),
                f"Replayed graph mismatch on step {step_idx}: {captured_out} vs {ref_ids}",
            )

        # 5B. Verify `_emit_captured_cert2_draft_sample_step(..., greedy_fast=True)` (`G_mega` / `G_dec` path)
        # across both `b_pad = 4` (`wmeta4` inline GEMV) and `b_pad = 8` (`8+1` 1D TMA) with dummy `req_idx = -1` slots:
        for b_pad in (4, 8):
            cert2_h.ensure_workspace(b_pad, 64, w_bf16.device)
            cert2_h.ensure_greedy_local_argmax_workspace(b_pad, 1, w_bf16.device)
            fake_spec = SimpleNamespace(
                temperature=torch.zeros((b_pad,), dtype=torch.float32),
                _nemochonk_min_p=torch.zeros((b_pad,), dtype=torch.float32),
                idx_mapping=torch.tensor(
                    [i if i < b_pad - 2 else -1 for i in range(b_pad)], dtype=torch.int32
                ),
                _nemochonk_step_local_lb=[torch.empty((b_pad,), dtype=torch.float32)],
                _nemochonk_step_gathered_lb=[torch.empty((1, b_pad), dtype=torch.float32)],
                _nemochonk_step_local_pkt=[torch.empty((1, 1 + b_pad + b_pad * 64), dtype=torch.int64)],
                _nemochonk_step_gathered_pkt=[torch.empty((1, 1 + b_pad + b_pad * 64), dtype=torch.int64)],
                _nemochonk_step_sampled_tok=[torch.full((b_pad,), -99, dtype=torch.int64)],
                _nemochonk_step_local_argmax=[torch.empty((1, b_pad), dtype=torch.int64)],
                _nemochonk_step_gathered_argmax=[torch.empty((1, b_pad), dtype=torch.int64)],
                _nemochonk_step_survivor_counts=[torch.zeros((b_pad,), dtype=torch.int32)],
            )
            hs_draft = (torch.randn((b_pad, k_hid), generator=gen, dtype=torch.float32) * 0.8).to(
                torch.bfloat16
            ).contiguous()

            def _draft_body(_fs: Any = fake_spec, _hs: torch.Tensor = hs_draft, _bp: int = b_pad) -> None:
                _emit_captured_cert2_draft_sample_step(
                    spec=_fs,
                    lib=self.lib,
                    lm_head=lm_head,
                    logits_proc=logits_proc,
                    sample_hs=_hs,
                    step_s=0,
                    b_pad=_bp,
                    s_cap=64,
                    greedy_fast=True,
                    gumbel_sample_fn=None,
                    all_gather_fn=None,
                    stream_ptr=0,
                )

            g_draft = _capture_single_graph_fn(
                spec=fake_spec, dev=hs_draft.device, pool=None, body_fn=_draft_body
            )
            # Mutate `hs_draft` in-place (row 0 = uniform `x = 0` tie!) and replay:
            hs_new = (torch.randn((b_pad, k_hid), generator=gen, dtype=torch.float32) * 0.9).to(
                torch.bfloat16
            )
            hs_new[0].zero_()
            hs_draft.copy_(hs_new)
            g_draft.replay()

            got_draft = fake_spec._nemochonk_step_sampled_tok[0]
            ref_draft = np.argmax(
                reference_exact_fp32_dots(hs_draft.float().numpy(), w_f32), axis=-1
            )
            self.assertEqual(int(got_draft[0].item()), 0)
            for m_i in range(1, b_pad - 2):
                self.assertEqual(int(got_draft[m_i].item()), int(ref_draft[m_i]))
            # Dummy `req_idx == -1` slots MUST emit `0` (never `-1`) for `VocabParallelEmbedding` safety:
            self.assertEqual(got_draft[b_pad - 2 :].tolist(), [0, 0])
            if b_pad >= 5:
                self.assertEqual(int(self.lib.cert2_last_screen_used_tma()), 1)

    def test_06_tp3_cudagraph_capture_replay_target_path_m1_64(self) -> None:
        """TP=3 capture must hand packed `[3, M]` buffers to ABI v4 C kernels for every M in 1..64.

        Regression gate for the audit blocker: the ABI v4 kernels index the gathered `lb` and
        local-argmax matrices at packed `r * M + m`, so a strided `[:tp, :m]` slice of the
        `>= 64`-row workspace corrupts rows whenever `m < greedy_ws_m_cap`.
        """
        gen = torch.Generator(device="cpu").manual_seed(20261308)
        n_vocab, k_hid, tp_size = 256, 5632, 3
        lm_heads: list[Any] = []
        for rank in range(tp_size):
            w_bf16 = (
                torch.randn((n_vocab, k_hid), generator=gen, dtype=torch.float32)
                * (0.1 + 0.02 * rank)
            ).to(torch.bfloat16).contiguous()
            lm_heads.append(
                _pack_v4_shard(
                    self.lib,
                    w_bf16,
                    vocab_start=rank * n_vocab,
                    tp_size=tp_size,
                    all_gather_fn=None,
                )[0]
            )
        logits_proc = SimpleNamespace(
            org_vocab_size=n_vocab * tp_size,
            soft_cap=None,
            scale=1.0,
            head_dtype=torch.float32,
            use_all_gather=True,
        )

        for m in range(1, 65):
            x_static = (
                torch.randn((m, k_hid), generator=gen, dtype=torch.float32) * 0.7
            ).to(torch.bfloat16).contiguous()
            for head in lm_heads:
                cert2_h: Cert2PackedHead = head._cert2_packed_head
                cert2_h.ensure_workspace(m, 32, x_static.device)
                cert2_h.ensure_greedy_local_argmax_workspace(m, tp_size, x_static.device)
                head._cert2_all_gather_fn = _make_workspace_all_gather(lm_heads, m)

            captured_out: list[Any] = [None] * tp_size
            graphs: list[Any] = []
            for rank in range(tp_size):
                def _body(_rank: int = rank) -> None:
                    res = try_cert2_get_top_tokens(
                        logits_proc, lm_heads[_rank], x_static
                    )
                    assert res is not None
                    captured_out[_rank] = res

                graphs.append(
                    _capture_single_graph_fn(
                        spec=SimpleNamespace(),
                        dev=x_static.device,
                        pool=None,
                        body_fn=_body,
                    )
                )
                self.assertEqual(
                    int(captured_out[rank].data_ptr()),
                    int(lm_heads[rank]._cert2_packed_head.argmax_buf.data_ptr()),
                    f"M={m} rank={rank}: captured output must alias static argmax_buf",
                )

            for replay_idx, tie in enumerate((False, True)):
                if tie:
                    x_new = torch.zeros_like(x_static)  # Every logit tied -> gid 0 on every rank.
                else:
                    x_new = (
                        torch.randn((m, k_hid), generator=gen, dtype=torch.float32) * 0.8
                    ).to(torch.bfloat16)
                x_static.copy_(x_new)
                _replay_tp_graphs_lockstep(graphs)
                captured = [
                    lm_heads[rank]._cert2_packed_head.argmax_buf[:m].clone()
                    for rank in range(tp_size)
                ]
                ref = _run_tp_lockstep_get_top_tokens(logits_proc, lm_heads, x_static)
                for rank in range(tp_size):
                    cap = captured[rank]
                    self.assertIsNotNone(ref[rank], f"M={m} rank={rank} ref None")
                    self.assertTrue(
                        torch.equal(cap, ref[rank]),
                        f"TP3 target graph replay mismatch at M={m} rank={rank} "
                        f"replay={replay_idx}: captured={cap.tolist()} ref={ref[rank].tolist()}",
                    )
                    if tie:
                        self.assertEqual(set(cap.tolist()), {0})

    def test_07_tp3_cudagraph_capture_replay_draft_path_m1_64(self) -> None:
        """TP=3 `G_mega`/`G_dec` draft step capture must use packed `[3, M]` / `[3, pkt_words]` buffers."""
        gen = torch.Generator(device="cpu").manual_seed(20261309)
        n_vocab, k_hid, tp_size = 256, 5632, 3
        lm_heads: list[Any] = []
        rank_weights: list[torch.Tensor] = []
        for rank in range(tp_size):
            w_bf16 = (
                torch.randn((n_vocab, k_hid), generator=gen, dtype=torch.float32)
                * (0.1 + 0.02 * rank)
            ).to(torch.bfloat16).contiguous()
            rank_weights.append(w_bf16)
            lm_heads.append(
                _pack_v4_shard(
                    self.lib,
                    w_bf16,
                    vocab_start=rank * n_vocab,
                    tp_size=tp_size,
                    all_gather_fn=None,
                )[0]
            )
        w_full_np = torch.cat(rank_weights, dim=0).float().numpy()
        logits_proc = SimpleNamespace(
            org_vocab_size=n_vocab * tp_size,
            soft_cap=None,
            scale=1.0,
            head_dtype=torch.float32,
            use_all_gather=True,
        )
        s_cap = 64
        prev_env = os.environ.get("VLLM_NEMOCHONK_CERT2_GMEGA_LOCAL_ARGMAX")
        os.environ["VLLM_NEMOCHONK_CERT2_GMEGA_LOCAL_ARGMAX"] = "1"
        try:
            for m in range(1, 65):
                x_static = (
                    torch.randn((m, k_hid), generator=gen, dtype=torch.float32) * 0.8
                ).to(torch.bfloat16).contiguous()
                valid_rows = m if m < 4 else m - 2
                idx_values = [i if i < valid_rows else -1 for i in range(m)]
                specs: list[Any] = []
                for head in lm_heads:
                    cert2_h: Cert2PackedHead = head._cert2_packed_head
                    cert2_h.ensure_workspace(m, s_cap, x_static.device)
                    cert2_h.ensure_greedy_local_argmax_workspace(
                        m, tp_size, x_static.device
                    )
                    specs.append(
                        SimpleNamespace(
                            temperature=torch.zeros((m,), dtype=torch.float32),
                            _nemochonk_min_p=torch.zeros((m,), dtype=torch.float32),
                            idx_mapping=torch.tensor(idx_values, dtype=torch.int32),
                            _nemochonk_step_local_lb=[
                                torch.empty((m,), dtype=torch.float32)
                            ],
                            _nemochonk_step_local_pkt=[
                                torch.empty((1, 1 + m + m * s_cap), dtype=torch.int64)
                            ],
                            _nemochonk_step_local_argmax=[
                                torch.empty((1, m), dtype=torch.int64)
                            ],
                            _nemochonk_step_survivor_counts=[
                                torch.zeros((m,), dtype=torch.int32)
                            ],
                            _nemochonk_step_sampled_tok=[
                                torch.zeros((m,), dtype=torch.int64)
                            ],
                            # Legacy `max_bpad`-sized gathered buffers: kept on the spec for
                            # compatibility, but capture must NOT hand strided slices of them
                            # to the packed-index C kernels when `m < 64` under TP > 1.
                            _nemochonk_step_gathered_lb=[
                                torch.empty((tp_size, 64), dtype=torch.float32)
                            ],
                            _nemochonk_step_gathered_pkt=[
                                torch.empty(
                                    (tp_size, 1 + m + m * s_cap), dtype=torch.int64
                                )
                            ],
                            _nemochonk_step_gathered_argmax=[
                                torch.empty((tp_size, 64), dtype=torch.int64)
                            ],
                        )
                    )
                ag = _make_draft_step_all_gather(specs, m)
                graphs: list[Any] = []
                for rank in range(tp_size):
                    def _body(_rank: int = rank) -> None:
                        _emit_captured_cert2_draft_sample_step(
                            spec=specs[_rank],
                            lib=self.lib,
                            lm_head=lm_heads[_rank],
                            logits_proc=logits_proc,
                            sample_hs=x_static,
                            step_s=0,
                            b_pad=m,
                            s_cap=s_cap,
                            greedy_fast=True,
                            gumbel_sample_fn=None,
                            all_gather_fn=ag,
                            stream_ptr=0,
                        )

                    graphs.append(
                        _capture_single_graph_fn(
                            spec=specs[rank],
                            dev=x_static.device,
                            pool=None,
                            body_fn=_body,
                        )
                    )

                for replay_idx, tie in enumerate((False, True)):
                    if tie:
                        x_new = torch.zeros_like(x_static)  # All rows tied -> gid 0.
                    else:
                        x_new = (
                            torch.randn((m, k_hid), generator=gen, dtype=torch.float32)
                            * 0.9
                        ).to(torch.bfloat16)
                    x_static.copy_(x_new)
                    expected_np = np.argmax(
                        reference_exact_fp32_dots(x_static.float().numpy(), w_full_np),
                        axis=-1,
                    ).astype(np.int64)
                    expected = torch.from_numpy(expected_np)
                    if valid_rows < m:
                        expected[valid_rows:] = 0
                    _replay_tp_graphs_lockstep(graphs)
                    captured = [
                        specs[rank]._nemochonk_step_sampled_tok[0].clone()
                        for rank in range(tp_size)
                    ]
                    ref = _run_tp_lockstep_draft_step(
                        lib=self.lib,
                        logits_proc=logits_proc,
                        lm_heads=lm_heads,
                        specs=specs,
                        sample_hs=x_static,
                        m=m,
                        s_cap=s_cap,
                        greedy_fast=True,
                    )
                    for rank in range(tp_size):
                        got = captured[rank]
                        self.assertTrue(
                            torch.equal(got, expected),
                            f"TP3 draft graph replay != exact fp32 argmax at M={m} rank={rank} "
                            f"replay={replay_idx}: captured={got.tolist()} exact={expected.tolist()}",
                        )
                        self.assertTrue(
                            torch.equal(ref[rank], expected),
                            f"TP3 draft eager reference != exact fp32 argmax at M={m} rank={rank} "
                            f"replay={replay_idx}: eager={ref[rank].tolist()} exact={expected.tolist()}",
                        )
                        self.assertTrue(
                            torch.equal(got, ref[rank]),
                            f"TP3 draft graph replay mismatch at M={m} rank={rank} "
                            f"replay={replay_idx}: captured={got.tolist()} ref={ref[rank].tolist()}",
                        )
                        if tie:
                            self.assertEqual(set(got.tolist()), {0})
                        if valid_rows < m:
                            self.assertEqual(
                                got[valid_rows:].tolist(),
                                [0] * (m - valid_rows),
                                f"M={m} rank={rank}: dummy req_idx=-1 rows must emit 0",
                            )
        finally:
            if prev_env is None:
                os.environ.pop("VLLM_NEMOCHONK_CERT2_GMEGA_LOCAL_ARGMAX", None)
            else:
                os.environ["VLLM_NEMOCHONK_CERT2_GMEGA_LOCAL_ARGMAX"] = prev_env


if __name__ == "__main__":
    unittest.main()
