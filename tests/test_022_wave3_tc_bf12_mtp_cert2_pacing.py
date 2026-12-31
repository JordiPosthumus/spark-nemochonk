# SPDX-License-Identifier: Apache-2.0
"""Wave-3 (`spark-nemochonk 0.2.2` / `candidate-4`) Offline M3 Verification Suite.

Covers all three `0.2.2` high-leverage engineering targets plus SM121 device-kernel
static verification:

1. Target 1 — AoT SM121 `cp.async` SMEM-Staged `BF12+CSR` Tensor-Core GEMM for
   `M = 17..128` (`bf12_tc_gemm_m17_128_kernel` in `csrc/bf12_unpack_gemm.cu` ABI v2
   + `bf12_lossless.py` `VLLM_NEMOCHONK_BF12_TC_GEMM="1"`):
   - `clang++ -x c++ -O2 -std=c++17 -Wall -Wextra -Werror` compilation & `ABI == 2`.
   - `b12x` `BF12CSRWeight` `+0.0` (`0x0000`) outlier placeholder verification.
   - Bijective 0-bank-conflict `tc_swiz_u4(r, c)` proof across all 32 warp lanes for
     both `cp.async` 16B stores and `m16n8k16` `ld.shared.v4.u32` loads.
   - Exhaustive `M = 17..128` (`112` row counts + `M = 0` & `bias_bf16`) `0-ULP`
     `uint32` FP32 & `uint16` BF16 parity vs exact `m16n8k16` + CSR oracle, plus
     `0-ULP` batch invariance across `M = 17..128` and dyadic 20-exponent `0-ULP` vs
     IEEE-754 `float64`.
   - `apply_bf12_linear_if_packed` routing (`M <= 16` -> `b12x`, `17 <= M <= 128` ->
     `bf12_tc_gemm_m17_128`, `M > 128` -> `fast_unpack` + `F.linear`, and `"0"` toggle).

2. Target 2 — Zero-Copy Shared `BF12+CSR + CERT=2` MTP Draft Head
   (`VLLM_NEMOCHONK_MTP_SHARED_CERT2="1"` helper default; canonical config sets
   `"0"` after the 2026-12-31 Ring 1 arms found shared-path acceptance collapsed):
   - End-to-end trace of `DraftModelSpeculator` -> `AutoRegressiveSpeculator` ->
     `MTPSpeculator` (`method="mtp"`):
     * Zero-copy `draft_lm_head_quantization -> None` (`draft.lm_head is target.lm_head`),
     * `FULL` CUDA-graph split capture (`_run_model` captured in backbone graph, `0`
       `sample_draft`/`compute_logits` calls during capture, eager `sample_draft` on
       exact `M = actual_num_reqs` even under padded `desc.num_reqs` graph buckets),
     * Greedy (`T=0`) direct `model.get_top_tokens` -> `CERT=2` `cert2_packet_argmax`
       + `draft_depth.py` `EOS early draft stop` composition,
     * Probabilistic `min_p > 0` `_ACTIVE_CERT2_CTX` (`num_logit_rows == actual_num_reqs`),
     * Plain `T > 0, min_p == 0` `draft_ctx` suppression (zero `mp=0` overflow passes).

3. Target 3 — Backlog-Aware `262k..1M` Chunked Prefill Pacing (`scheduler_pacing.py`,
   `VLLM_NEMOCHONK_DEEP_PROMPT_PACING="1"`, adapted from Christopher Owen's
   `christopherowen/spark-ds41f` `e62f4e427`, `ae2d56229`, `827c15da7`, `408d19a23`):
   - Constant `16384 -> 4096 @ 262k -> 2048 @ 524k` chunk sizing beside decodes & full
     `16384` when `0` decodes.
   - `64`-deep waiting scan (`order_waiting_queue`), short-arrival 1-step yield via
     `next_decode_eligible_step`, `10.0s` anti-starvation cap, per-step prefix-cache
     memoization, `K = 2` pure-decode interleave (`throttle_prefills`), `1/2/4`
     backlog pause stride, and composition with `install_earned_draft_depth_scheduler_hook`.

4. SM121 `-D__CUDACC__` Device-Kernel `clang++ -Werror` Syntax/Type Audit &
   `scripts/probe_sm121_wave3.py --self-test`.
"""

from __future__ import annotations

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
PKG_SRC = REPO_ROOT / "packages" / "spark_nemochonk"
CSRC_DIR = PKG_SRC / "spark_nemochonk" / "csrc"
if str(PKG_SRC) not in sys.path:
    sys.path.insert(0, str(PKG_SRC))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import spark_nemochonk.bf12_lossless as bf12_mod  # noqa: E402
import spark_nemochonk.cert2_lmhead as cert2_mod  # noqa: E402
import spark_nemochonk.draft_depth as dd_mod  # noqa: E402
import spark_nemochonk.scheduler_pacing as pacing_mod  # noqa: E402
import spark_nemochonk.tp_padding as tp_mod  # noqa: E402


@pytest.fixture(scope="module")
def b12x_weight_mod() -> ModuleType:
    tar_path = REPO_ROOT / "docker" / "vendor" / "b12x-84fa0d61.tar.gz"
    member = "./flashinfer/experimental/b12x/gemm/bf12_csr_gemv/_weight.py"
    with tarfile.open(tar_path, "r:gz") as tf:
        src = tf.extractfile(member).read().decode("utf-8")  # type: ignore[union-attr]
    mod = ModuleType("_b12x_bf12_weight_w3_test")
    mod.__file__ = f"{tar_path}!{member}"
    sys.modules[mod.__name__] = mod
    exec(compile(src, mod.__file__, "exec"), mod.__dict__)
    return mod


@pytest.fixture(scope="module")
def compiled_bf12_abi2_so(tmp_path_factory: pytest.TempPathFactory) -> str:
    cxx = shutil.which("clang++") or shutil.which("c++")
    assert cxx is not None, "clang++ or c++ required on M3 host"
    out_dir = tmp_path_factory.mktemp("bf12_abi2")
    so_path = out_dir / "libbf12_unpack_gemm.so"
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
            str(so_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return str(so_path)


def _exact_m16n8k16_plus_csr_ref_f32(
    x_bf16: torch.Tensor,
    packed: Any,
    b12x_weight_mod: ModuleType,
    bias_bf16: torch.Tensor | None = None,
) -> np.ndarray:
    """Exact `warps_per_n = 1` PTX `m16n8k16` (`b12x` quad-strided K-tile) + FP32 CSR oracle."""
    m_rows, k_cols = x_bf16.shape
    n_rows = int(packed.out_features)
    dense_zero_csr = b12x_weight_mod.BF12CSRWeight(
        packed_dense=packed.packed_dense,
        csr_row_ptr=torch.zeros_like(packed.csr_row_ptr),
        csr_col_val=torch.empty((0,), dtype=torch.uint32),
        exp_lut=packed.exp_lut,
        out_features=n_rows,
        in_features=k_cols,
    )
    w_dense_bf16 = bf12_mod.fast_unpack_bf12_csr_weight(dense_zero_csr)
    assert w_dense_bf16 is not None

    x_np = x_bf16.float().numpy()
    wd_np = w_dense_bf16.float().numpy()
    acc = np.zeros((m_rows, n_rows), dtype=np.float32)

    for chunk in range(k_cols // 128):
        for j in range(4):
            for half_mma in (0, 4):
                for q in range(4):
                    for dk in range(4):
                        col = chunk * 128 + q * 32 + j * 8 + half_mma + dk
                        acc = (
                            acc
                            + np.float32(
                                x_np[:, col : col + 1] * wd_np[:, col][None, :]
                            )
                        ).astype(np.float32)

    rp = packed.csr_row_ptr.numpy()
    cv = packed.csr_col_val.numpy()
    for n_idx in range(n_rows):
        s_idx, e_idx = int(rp[n_idx]), int(rp[n_idx + 1])
        for p_idx in range(s_idx, e_idx):
            raw = int(cv[p_idx])
            col = raw & 0xFFFF
            w_val = np.uint32(raw & 0xFFFF0000).view(np.float32)
            acc[:, n_idx] = (
                acc[:, n_idx] + np.float32(w_val * x_np[:, col])
            ).astype(np.float32)

    if bias_bf16 is not None:
        b_np = bias_bf16.float().numpy()
        acc = (acc + b_np[None, :]).astype(np.float32)
    return acc


# ===========================================================================
# TARGET 1: AoT SM121 `bf12_tc_gemm_m17_128` (`ABI v2`) `0-ULP` & Dispatch
# ===========================================================================


def test_bf12_tc_gemm_m17_128_0ulp_fp32_bf16_all_m_17_to_128(
    b12x_weight_mod: ModuleType,
    compiled_bf12_abi2_so: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_NEMOCHONK_BF12_UNPACK_LIB", compiled_bf12_abi2_so)
    monkeypatch.setenv("VLLM_NEMOCHONK_BF12_FAST_UNPACK", "1")
    monkeypatch.setenv("VLLM_NEMOCHONK_BF12_TC_GEMM", "1")
    bf12_mod._BF12UG_LIB_PATH_LOADED = None

    lib = bf12_mod.load_bf12_unpack_gemm_lib()
    assert lib is not None
    assert int(lib.bf12ug_abi_version()) >= 2

    g = torch.Generator().manual_seed(20260401)
    n_rows, k_cols = 320, 640
    w_orig = (torch.randn((n_rows, k_cols), generator=g, dtype=torch.float32) * 0.07).to(
        torch.bfloat16
    )
    # Inject CSR outliers in BOTH lo (0..7) and hi (8..15) rows of 16-row warp tiles,
    # plus +0.0, -0.0, subnormals, and rare tiny exponents:
    u16 = w_orig.view(torch.uint16)
    u16[2::16, 5::19] = 0x0043   # subnormal in lo 8 rows
    u16[11::16, 7::23] = 0x0105  # rare normal exponent=2 in hi 8 rows
    u16[15::16, 3::31] = 0x8029  # negative subnormal in row 15
    u16[0, 0::17] = 0x8000       # -0.0
    u16[9, 1::13] = 0x0000       # +0.0
    w_orig = w_orig.contiguous()

    packed = b12x_weight_mod.pack_bf12_csr_weight(w_orig)
    assert packed.nnz > 100

    # Verify `b12x` packs exact `+0.0` (`0x0000`) into `packed_dense` at every CSR outlier cell:
    dense_zero_csr = b12x_weight_mod.BF12CSRWeight(
        packed_dense=packed.packed_dense,
        csr_row_ptr=torch.zeros_like(packed.csr_row_ptr),
        csr_col_val=torch.empty((0,), dtype=torch.uint32),
        exp_lut=packed.exp_lut,
        out_features=n_rows,
        in_features=k_cols,
    )
    w_dense_only = bf12_mod.fast_unpack_bf12_csr_weight(dense_zero_csr)
    assert w_dense_only is not None
    rp = packed.csr_row_ptr.numpy()
    cv = packed.csr_col_val.numpy()
    for r_i in range(n_rows):
        for p_i in range(int(rp[r_i]), int(rp[r_i + 1])):
            c_i = int(cv[p_i]) & 0xFFFF
            assert int(w_dense_only.view(torch.uint16)[r_i, c_i].item()) == 0x0000

    x128 = (torch.randn((128, k_cols), generator=g, dtype=torch.float32) * 0.45).to(
        torch.bfloat16
    ).contiguous()
    bias = (torch.randn((n_rows,), generator=g, dtype=torch.float32) * 0.05).to(
        torch.bfloat16
    ).contiguous()

    # M = 0 empty input fast-return:
    empty_out = bf12_mod.apply_bf12_tc_gemm_m17_128(packed, x128[:0])
    assert empty_out is not None and tuple(empty_out.shape) == (0, n_rows)

    ref128_f32 = _exact_m16n8k16_plus_csr_ref_f32(x128, packed, b12x_weight_mod)
    ref128_bf16 = torch.from_numpy(ref128_f32).to(torch.bfloat16)

    out128_f32 = torch.empty((128, n_rows), dtype=torch.float32)
    out128_bf16 = bf12_mod.apply_bf12_tc_gemm_m17_128(
        packed, x128, out_f32=out128_f32
    )
    assert out128_bf16 is not None
    np.testing.assert_array_equal(
        out128_f32.numpy().view(np.uint32), ref128_f32.view(np.uint32)
    )
    assert torch.equal(out128_bf16.view(torch.uint16), ref128_bf16.view(torch.uint16))

    # Exhaustively sweep ALL 112 token counts `M = 17..128` for 0-ULP FP32, 0-ULP BF16, & 0-ULP batch invariance:
    for m in range(17, 129):
        xm = x128[:m].contiguous()
        out_m_f32 = torch.empty((m, n_rows), dtype=torch.float32)
        out_m_bf16 = bf12_mod.apply_bf12_tc_gemm_m17_128(
            packed, xm, out_f32=out_m_f32
        )
        assert out_m_bf16 is not None
        np.testing.assert_array_equal(
            out_m_f32.numpy().view(np.uint32),
            ref128_f32[:m].view(np.uint32),
            err_msg=f"0-ULP FP32 batch-invariance mismatch at M={m}",
        )
        assert torch.equal(
            out_m_bf16.view(torch.uint16), ref128_bf16[:m].view(torch.uint16)
        ), f"0-ULP BF16 batch-invariance mismatch at M={m}"

    # Verify fused `bias_bf16` path at M = 48 and M = 96 (`out_bf16` matches `bf12_csr_gemv(x, w) + bias` at 0-ULP):
    for m_b in (48, 96):
        ref_b_f32 = _exact_m16n8k16_plus_csr_ref_f32(
            x128[:m_b], packed, b12x_weight_mod, bias_bf16=bias
        )
        ref_b_bf16 = ref128_bf16[:m_b] + bias
        got_b_f32 = torch.empty((m_b, n_rows), dtype=torch.float32)
        got_b_bf16 = bf12_mod.apply_bf12_tc_gemm_m17_128(
            packed, x128[:m_b].contiguous(), bias=bias, out_f32=got_b_f32
        )
        assert got_b_bf16 is not None
        np.testing.assert_array_equal(
            got_b_f32.numpy().view(np.uint32), ref_b_f32.view(np.uint32)
        )
        assert torch.equal(got_b_bf16.view(torch.uint16), ref_b_bf16.view(torch.uint16))


def test_bf12_tc_gemm_dyadic_20exp_csr_0ulp_vs_fp64_and_swizzle_bijection(
    b12x_weight_mod: ModuleType,
    compiled_bf12_abi2_so: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_NEMOCHONK_BF12_UNPACK_LIB", compiled_bf12_abi2_so)
    bf12_mod._BF12UG_LIB_PATH_LOADED = None

    # 1. Prove `tc_swiz_u4(r, c) = (c ^ (c >> 2)) ^ ((r & 1) << 2)` is a bijection on `0..15`
    # AND achieves 0 SMEM bank conflicts across 128B wavefronts:
    def tc_swiz_u4(r: int, c: int) -> int:
        return (c ^ (c >> 2)) ^ ((r & 1) << 2)

    for r in range(64):
        mapped = [tc_swiz_u4(r, c) for c in range(16)]
        assert sorted(mapped) == list(range(16)), f"Row {r} swizzle is not bijective"

    for warp_id in range(4):
        for pass_p in range(8):
            banks = set()
            for lane in range(8):
                tid = warp_id * 32 + lane
                row = pass_p * 8 + (tid >> 4)
                col = tid & 15
                sw = tc_swiz_u4(row, col)
                base_bank = ((row * 16 + sw) * 4) % 32
                for b_off in range(4):
                    banks.add((base_bank + b_off) % 32)
            assert len(banks) == 32

    # 2. Exact dyadic BF16 matrix with 20 distinct exponents (forcing 5/20 = 25% CSR spill) -> 0-ULP vs FP64:
    n_d, k_d = 128, 256
    idx_grid = torch.arange(n_d * k_d, dtype=torch.int32).reshape(n_d, k_d)
    exp_bits = (115 + (idx_grid % 20)) << 7
    mant_bits = ((idx_grid // 20) % 4) << 5
    sign_bits = ((idx_grid % 3 == 0).to(torch.int32)) << 15
    w_dyadic = (sign_bits | exp_bits | mant_bits).to(torch.uint16).view(torch.bfloat16).contiguous()
    packed_d = b12x_weight_mod.pack_bf12_csr_weight(w_dyadic)
    assert packed_d.nnz >= (n_d * k_d) // 5

    assert torch.equal(
        bf12_mod.fast_unpack_bf12_csr_weight(packed_d).view(torch.uint16),  # type: ignore[union-attr]
        w_dyadic.view(torch.uint16),
    )

    x_dyadic = torch.ones((48, k_d), dtype=torch.bfloat16)
    x_dyadic[1::2] = -0.5
    x_dyadic[:, 1::4] = 0.25
    x_dyadic = x_dyadic.contiguous()

    ref_fp64_f32 = (x_dyadic.double() @ w_dyadic.double().T).float()
    ref_fp64_bf16 = ref_fp64_f32.to(torch.bfloat16)

    got_f32 = torch.empty((48, n_d), dtype=torch.float32)
    got_bf16 = bf12_mod.apply_bf12_tc_gemm_m17_128(packed_d, x_dyadic, out_f32=got_f32)
    assert got_bf16 is not None
    assert torch.equal(got_f32.view(torch.uint32), ref_fp64_f32.view(torch.uint32))
    assert torch.equal(got_bf16.view(torch.uint16), ref_fp64_bf16.view(torch.uint16))


class _FakeCudaBF16Tensor(torch.Tensor):
    """CPU-backed tensor reporting `is_cuda == True` so `apply_bf12_linear_if_packed` runs offline on M3."""

    @staticmethod
    def wrap(t: torch.Tensor) -> "_FakeCudaBF16Tensor":
        return torch.Tensor._make_subclass(_FakeCudaBF16Tensor, t.contiguous(), False)

    @property
    def is_cuda(self) -> bool:  # type: ignore[override]
        return True


def test_bf12_lossless_dispatch_routing_m1_to_256(
    b12x_weight_mod: ModuleType,
    compiled_bf12_abi2_so: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_NEMOCHONK_BF12_UNPACK_LIB", compiled_bf12_abi2_so)
    monkeypatch.setenv("VLLM_NEMOCHONK_BF12_FAST_UNPACK", "1")
    monkeypatch.setenv("VLLM_NEMOCHONK_BF12_TC_GEMM", "1")
    monkeypatch.setenv("VLLM_NEMOCHONK_BF12_GEMV_MAX_M", "128")
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    bf12_mod._BF12UG_LIB_PATH_LOADED = None

    g = torch.Generator().manual_seed(20260402)
    w = (torch.randn((128, 256), generator=g, dtype=torch.float32) * 0.05).to(
        torch.bfloat16
    ).contiguous()
    packed = b12x_weight_mod.pack_bf12_csr_weight(w)

    layer = nn.Module()
    layer._bf12_csr_weight = packed  # type: ignore[attr-defined]
    layer._bf12_lut_u32 = bf12_mod.pack_exp_lut_u32(packed.exp_lut)  # type: ignore[attr-defined]

    calls: list[str] = []

    b12x_pkg = ModuleType("b12x")
    b12x_gemm_pkg = ModuleType("b12x.gemm")
    b12x_bf12_mod = ModuleType("b12x.gemm.bf12_csr_gemv")

    def _fake_bf12_csr_gemv(
        x: torch.Tensor, pw: Any, output_dtype: Any = None, specialize_lut: bool = True
    ) -> torch.Tensor:
        _ = (pw, output_dtype, specialize_lut)
        calls.append(f"b12x_gemv(m={x.shape[0]})")
        return torch.nn.functional.linear(torch.Tensor._make_subclass(torch.Tensor, x, False), w)

    b12x_bf12_mod.bf12_csr_gemv = _fake_bf12_csr_gemv  # type: ignore[attr-defined]
    b12x_bf12_mod.unpack_bf12_csr_weight = b12x_weight_mod.unpack_bf12_csr_weight  # type: ignore[attr-defined]
    b12x_gemm_pkg.bf12_csr_gemv = b12x_bf12_mod  # type: ignore[attr-defined]
    b12x_pkg.gemm = b12x_gemm_pkg  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "b12x", b12x_pkg)
    monkeypatch.setitem(sys.modules, "b12x.gemm", b12x_gemm_pkg)
    monkeypatch.setitem(sys.modules, "b12x.gemm.bf12_csr_gemv", b12x_bf12_mod)

    orig_tc = bf12_mod.apply_bf12_tc_gemm_m17_128

    def tracked_tc(pw: Any, x2d: torch.Tensor, **kw: Any) -> torch.Tensor | None:
        plain = torch.Tensor._make_subclass(torch.Tensor, x2d, False)
        res = orig_tc(pw, plain, **kw)
        if res is not None:
            calls.append(f"tc_gemm(m={x2d.shape[0]})")
        return res

    monkeypatch.setattr(bf12_mod, "apply_bf12_tc_gemm_m17_128", tracked_tc)

    # 1. M = 16 -> routes to AoT GEMV by default (`VLLM_NEMOCHONK_BF12_AOT_GEMV=1`) and to `b12x` when `"0"`:
    x16 = _FakeCudaBF16Tensor.wrap(torch.randn((16, 256), generator=g, dtype=torch.bfloat16))
    y16_aot = bf12_mod.apply_bf12_linear_if_packed(layer, x16)
    assert y16_aot is not None and tuple(y16_aot.shape) == (16, 128)
    assert calls == []
    monkeypatch.setenv("VLLM_NEMOCHONK_BF12_AOT_GEMV", "0")
    y16 = bf12_mod.apply_bf12_linear_if_packed(layer, x16)
    assert y16 is not None and tuple(y16.shape) == (16, 128)
    assert calls == ["b12x_gemv(m=16)"]
    monkeypatch.setenv("VLLM_NEMOCHONK_BF12_AOT_GEMV", "1")

    # 2. M = 17, 48 (3D `[6, 8, 256]`), 128 -> routes to AoT `bf12_tc_gemm_m17_128`:
    calls.clear()
    x17 = _FakeCudaBF16Tensor.wrap(torch.randn((17, 256), generator=g, dtype=torch.bfloat16))
    x48_3d = _FakeCudaBF16Tensor.wrap(torch.randn((6, 8, 256), generator=g, dtype=torch.bfloat16))
    x128 = _FakeCudaBF16Tensor.wrap(torch.randn((128, 256), generator=g, dtype=torch.bfloat16))
    y17 = bf12_mod.apply_bf12_linear_if_packed(layer, x17)
    y48 = bf12_mod.apply_bf12_linear_if_packed(layer, x48_3d)
    y128 = bf12_mod.apply_bf12_linear_if_packed(layer, x128)
    assert y17 is not None and tuple(y17.shape) == (17, 128)
    assert y48 is not None and tuple(y48.shape) == (6, 8, 128)
    assert y128 is not None and tuple(y128.shape) == (128, 128)
    assert calls == ["tc_gemm(m=17)", "tc_gemm(m=48)", "tc_gemm(m=128)"]

    # 3. `VLLM_NEMOCHONK_BF12_TC_GEMM=0` instant fallback -> routes `M=48` back to `b12x.bf12_csr_gemv`:
    calls.clear()
    monkeypatch.setenv("VLLM_NEMOCHONK_BF12_TC_GEMM", "0")
    y48_fb = bf12_mod.apply_bf12_linear_if_packed(layer, x48_3d)
    assert y48_fb is not None and tuple(y48_fb.shape) == (6, 8, 128)
    assert calls == ["b12x_gemv(m=48)"]

    # 4. `M = 192 > 128` -> routes to AoT `fast_unpack_bf12_csr_weight` + `F.linear` (cuBLAS):
    calls.clear()
    monkeypatch.setenv("VLLM_NEMOCHONK_BF12_TC_GEMM", "1")
    x192 = _FakeCudaBF16Tensor.wrap(torch.randn((192, 256), generator=g, dtype=torch.bfloat16))
    y192 = bf12_mod.apply_bf12_linear_if_packed(layer, x192)
    assert y192 is not None and tuple(y192.shape) == (192, 128)
    assert calls == []  # neither gemv nor tc_gemm called -> fast_unpack + F.linear!


# ===========================================================================
# TARGET 2: Zero-Copy Shared `BF12+CSR + CERT=2` MTP Draft Head
# ===========================================================================


def test_mtp_shared_cert2_default_on_zero_copy_and_ab_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("VLLM_NEMOCHONK_MTP_SHARED_CERT2", raising=False)
    assert cert2_mod.is_mtp_shared_cert2_enabled() is True

    cluster_doc = json.loads((REPO_ROOT / "config" / "cluster.json").read_text(encoding="utf-8"))
    assert cluster_doc["environment"]["VLLM_NEMOCHONK_MTP_SHARED_CERT2"] == "0"

    params = json.loads((REPO_ROOT / "data" / "flash-params.json").read_text(encoding="utf-8"))

    def _make_cfg() -> SimpleNamespace:
        tcfg = SimpleNamespace(
            model_type="mistral_large5",
            hidden_size=params["dim"],
            hybrid_layer_pattern=params["hybrid_layer_pattern"],
            linear_num_key_heads=params["gdp"]["n_qk_heads"],
            linear_num_value_heads=params["gdp"]["n_v_heads"],
            linear_key_head_dim=params["gdp"]["qk_head_dim"],
            linear_value_head_dim=params["gdp"]["v_head_dim"],
            linear_num_householder=params["gdp"]["num_householder"],
            num_attention_heads=params["n_heads"],
            num_key_value_heads=params["n_kv_heads"],
            head_dim=params["head_dim"],
            moe_intermediate_size=params["moe"]["expert_hidden_dim"],
            intermediate_size=params["hidden_dim"],
            expert_latent_dim=params["moe"]["expert_latent_dim"],
            vocab_size=params["vocab_size"],
        )
        return SimpleNamespace(
            model_config=SimpleNamespace(hf_text_config=tcfg, hf_config=SimpleNamespace(text_config=tcfg)),
            parallel_config=SimpleNamespace(tensor_parallel_size=3),
            speculative_config=SimpleNamespace(
                draft_tensor_parallel_size=None,
                draft_lm_head_quantization="nvfp4",
                draft_model_config=None,
            ),
        )

    cfg_default = _make_cfg()
    tp_mod.apply_tp_padding_to_vllm_config(cfg_default)
    assert cfg_default.speculative_config.draft_lm_head_quantization is None

    monkeypatch.setenv("VLLM_NEMOCHONK_MTP_SHARED_CERT2", "0")
    assert cert2_mod.is_mtp_shared_cert2_enabled() is False
    cfg_fb = _make_cfg()
    tp_mod.apply_tp_padding_to_vllm_config(cfg_fb)
    assert cfg_fb.speculative_config.draft_lm_head_quantization == "nvfp4"


def test_mtp_speculator_full_cudagraph_split_capture_greedy_minp_and_eos_stop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end trace of `MTPSpeculator(AutoRegressiveSpeculator(DraftModelSpeculator))` under FULL CUDA graphs."""
    monkeypatch.setenv("VLLM_NEMOCHONK_MTP_SHARED_CERT2", "1")
    monkeypatch.setenv("VLLM_NEMOCHONK_LM_HEAD_CERT2", "1")
    monkeypatch.setenv("VLLM_NEMOCHONK_EOS_DRAFT_STOP", "1")
    monkeypatch.setattr(cert2_mod, "_MTP_SHARED_CERT2_HOOK_INSTALLED", False)
    monkeypatch.setattr(dd_mod, "_SPECULATOR_EOS_HOOK_INSTALLED", False)

    trace: list[str] = []
    vocab_size = 1024
    hidden_size = 64
    eos_token_id = 2

    target_lm_head = SimpleNamespace(
        weight=torch.zeros((vocab_size, hidden_size), dtype=torch.bfloat16),
        _cert2_packed=True,
    )

    class FakeMistralLarge5MTP:
        def __init__(self, spec_cfg: Any, target_head: Any) -> None:
            if getattr(spec_cfg, "draft_lm_head_quantization", None) is None:
                self.lm_head = target_head
            else:
                self.lm_head = SimpleNamespace(quant="nvfp4")
            self.next_top_token = 7

        def get_top_tokens(self, hidden_states: torch.Tensor) -> torch.Tensor:
            ctx = cert2_mod._ACTIVE_CERT2_CTX.get()
            trace.append(
                f"get_top_tokens(m={hidden_states.shape[0]},ctx_rows={None if ctx is None else ctx.num_logit_rows})"
            )
            return torch.full(
                (hidden_states.shape[0],), int(self.next_top_token), dtype=torch.int64
            )

        def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
            ctx = cert2_mod._ACTIVE_CERT2_CTX.get()
            trace.append(
                f"compute_logits(m={hidden_states.shape[0]},ctx_rows={None if ctx is None else ctx.num_logit_rows})"
            )
            logits = torch.full(
                (hidden_states.shape[0], vocab_size), -1e9, dtype=torch.float32
            )
            logits[:, int(self.next_top_token)] = 12.0
            return logits

    class FakeStageGraphManager:
        def __init__(self, stage_name: str) -> None:
            self.stage_name = stage_name
            self.owner: Any = None
            self.captured_fn: Any = None

        def capture(self, owner: Any, fn: Any, padded_m: int) -> None:
            self.owner = owner
            trace.append(f"cg_capture_{self.stage_name}_begin")
            fn(padded_m)
            trace.append(f"cg_capture_{self.stage_name}_end")
            self.captured_fn = fn

        def run_fullgraph(self, desc: Any) -> Any:
            trace.append(f"cg_replay_{self.stage_name}(padded_m={desc.num_reqs})")
            # Simulate CUDAGraph.replay(): replays ONLY the GPU ops recorded during `capture()`!
            prev_flag = getattr(self.owner, "_nemochonk_in_cg_capture", False)
            self.owner._nemochonk_in_cg_capture = True
            try:
                return self.captured_fn(desc.num_reqs)
            finally:
                self.owner._nemochonk_in_cg_capture = prev_flag

    def _fake_update_draft_inputs(
        sampled_token_ids: torch.Tensor,
        draft_step: int,
        fb_hs: torch.Tensor,
        draft_tokens: torch.Tensor,
        hidden_states: torch.Tensor,
        input_buffers: Any,
        sample_src_positions: torch.Tensor,
        num_reqs: int,
        max_model_len: int,
        num_speculative_steps: int,
        *,
        advance_draft_positions: bool = True,
    ) -> None:
        _ = (
            fb_hs,
            hidden_states,
            input_buffers,
            sample_src_positions,
            max_model_len,
            num_speculative_steps,
            advance_draft_positions,
        )
        draft_tokens[:num_reqs, draft_step] = sampled_token_ids[:num_reqs].to(
            draft_tokens.dtype
        )
        trace.append(f"update_draft_inputs(step={draft_step},m={num_reqs})")

    class FakeDraftModelSpeculator:
        def __init__(self, spec_cfg: Any) -> None:
            self.speculative_config = spec_cfg
            self.vllm_config = SimpleNamespace(speculative_config=spec_cfg)
            self.num_speculative_steps = 3
            self.max_num_reqs = 8
            self.max_model_len = 4096
            self.hidden_size = hidden_size
            self.dtype = torch.bfloat16
            self.device = torch.device("cpu")
            self.vocab_size = vocab_size
            self.advance_draft_positions = True
            self.acceptance_estimator = None
            self.draft_watermarker = None
            self.pcp_manager = None
            self.temperature = torch.zeros((8,), dtype=torch.float32)
            self.min_p = torch.zeros((8,), dtype=torch.float32)
            self.seeds = torch.arange(100, 108, dtype=torch.int64)
            self.draft_tokens = torch.zeros((8, 3), dtype=torch.int32)
            self.draft_logits = torch.zeros((8, 3, vocab_size), dtype=torch.float32)
            self.idx_mapping = torch.arange(8, dtype=torch.int32)
            self.last_token_indices = torch.arange(8, dtype=torch.int64)
            self.input_buffers = SimpleNamespace(
                positions=torch.arange(10, 18, dtype=torch.int64)
            )
            self.sample_src_positions = torch.arange(11, 19, dtype=torch.int64)
            self.hidden_states = torch.zeros((8, hidden_size), dtype=torch.bfloat16)
            self.current_draft_step = 0
            self.model: Any = None

        def load_model(self, target_model: Any) -> None:
            self.model = FakeMistralLarge5MTP(
                self.speculative_config, target_model.lm_head
            )

        def sample_draft(
            self,
            hidden_states: torch.Tensor,
            sample_src_positions: Any = None,
            idx_mapping: Any = None,
            temperature: Any = None,
            seeds: Any = None,
            draft_step: int = 0,
            draft_logits: Any = None,
        ) -> torch.Tensor:
            _ = (sample_src_positions, idx_mapping, temperature, seeds)
            n_r = int(hidden_states.shape[0])
            logits = self.model.compute_logits(hidden_states)
            idx = logits.argmax(dim=-1)
            if draft_logits is not None:
                draft_logits[:n_r, draft_step] = logits
            return idx

    class FakeAutoRegressiveSpeculator(FakeDraftModelSpeculator):
        def __init__(self, spec_cfg: Any) -> None:
            super().__init__(spec_cfg)
            self.prefill_cudagraph_manager = FakeStageGraphManager("prefill")
            self.decode_cudagraph_manager = FakeStageGraphManager("draft")
            self.use_fused_multi_step_decode = True

        def _configure_fused_multi_step_decode(self) -> None:
            self.use_fused_multi_step_decode = True

        def _prepare_eplb_forward(self, num_reqs: int) -> None:
            _ = num_reqs

        def _run_model(
            self,
            num_tokens: int,
            attn_metadata: Any = None,
            slot_mappings: Any = None,
            num_tokens_across_dp: Any = None,
            cudagraph_runtime_mode: Any = None,
            mm_inputs: Any = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            _ = (
                attn_metadata,
                slot_mappings,
                num_tokens_across_dp,
                cudagraph_runtime_mode,
                mm_inputs,
            )
            trace.append(f"_run_model(m={num_tokens})")
            hs = torch.ones((num_tokens, hidden_size), dtype=torch.bfloat16)
            return hs, hs

        def on_prefill_end(self, num_reqs: int) -> None:
            trace.append(f"on_prefill_end(m={num_reqs})")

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
            last_hs, _ = self._run_model(
                num_tokens,
                attn_metadata,
                slot_mappings,
                num_tokens_across_dp=num_tokens_across_dp,
                cudagraph_runtime_mode=cudagraph_runtime_mode,
                mm_inputs=mm_inputs,
            )
            sample_hs = last_hs[self.last_token_indices[:num_reqs]]
            self.draft_tokens[:num_reqs, 0] = self.sample_draft(
                sample_hs,
                self.sample_src_positions[:num_reqs],
                self.idx_mapping[:num_reqs],
                self.temperature,
                self.seeds,
                0,
                self.draft_logits,
            ).to(torch.int32)

        def _generate_draft(
            self,
            num_reqs: int,
            num_tokens_padded: int,
            attn_metadata: Any,
            slot_mappings: Any,
            num_tokens_across_dp: Any = None,
            cudagraph_runtime_mode: Any = None,
        ) -> None:
            last_hs, _ = self._run_model(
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
            _fake_update_draft_inputs(
                dtoks,
                self.current_draft_step,
                last_hs[:num_reqs],
                self.draft_tokens,
                self.hidden_states,
                self.input_buffers,
                self.sample_src_positions,
                num_reqs,
                self.max_model_len,
                self.num_speculative_steps,
                advance_draft_positions=self.advance_draft_positions,
            )

        def capture(self) -> None:
            self.prefill_cudagraph_manager.capture(
                self, lambda m: self._prefill(m, m, None, None), padded_m=4
            )
            self.decode_cudagraph_manager.capture(
                self, lambda m: self._generate_draft(m, m, None, None), padded_m=4
            )

        def propose(
            self,
            input_batch: Any,
            attn_metadata: Any = None,
            slot_mappings: Any = None,
            num_tokens_across_dp: Any = None,
            num_speculative_tokens: int | None = None,
        ) -> torch.Tensor:
            _ = (attn_metadata, slot_mappings, num_tokens_across_dp)
            actual_m = int(input_batch.num_reqs)
            padded_m = 4  # FULL CUDAGraph bucket padded from 3 -> 4!
            n_spec = int(num_speculative_tokens or self.num_speculative_steps)
            self.current_draft_step = 0
            self.prefill_cudagraph_manager.run_fullgraph(
                SimpleNamespace(num_reqs=padded_m)
            )
            self.on_prefill_end(actual_m)
            for step in range(1, n_spec):
                self.current_draft_step = step
                self.decode_cudagraph_manager.run_fullgraph(
                    SimpleNamespace(num_reqs=padded_m)
                )
            return self.draft_tokens[:actual_m, :n_spec].clone()

    class FakeMTPSpeculator(FakeAutoRegressiveSpeculator):
        pass

    # Register fake vLLM `spec_decode` module tree matching real vLLM paths:
    vllm_pkg = sys.modules.setdefault("vllm", ModuleType("vllm"))
    v1_pkg = sys.modules.setdefault("vllm.v1", ModuleType("vllm.v1"))
    worker_pkg = sys.modules.setdefault("vllm.v1.worker", ModuleType("vllm.v1.worker"))
    gpu_pkg = sys.modules.setdefault("vllm.v1.worker.gpu", ModuleType("vllm.v1.worker.gpu"))
    sd_pkg = ModuleType("vllm.v1.worker.gpu.spec_decode")
    base_spec_mod = ModuleType("vllm.v1.worker.gpu.spec_decode.speculator")
    ar_pkg = ModuleType("vllm.v1.worker.gpu.spec_decode.autoregressive")
    ar_mod = ModuleType("vllm.v1.worker.gpu.spec_decode.autoregressive.speculator")
    eagle_pkg = ModuleType("vllm.v1.worker.gpu.spec_decode.eagle")
    eagle_mod = ModuleType("vllm.v1.worker.gpu.spec_decode.eagle.speculator")
    mtp_pkg = ModuleType("vllm.v1.worker.gpu.spec_decode.mtp")
    mtp_mod = ModuleType("vllm.v1.worker.gpu.spec_decode.mtp.speculator")

    base_spec_mod.DraftModelSpeculator = FakeDraftModelSpeculator  # type: ignore[attr-defined]
    ar_mod.AutoRegressiveSpeculator = FakeAutoRegressiveSpeculator  # type: ignore[attr-defined]
    ar_mod.update_draft_inputs = _fake_update_draft_inputs  # type: ignore[attr-defined]
    eagle_mod.EagleSpeculator = FakeAutoRegressiveSpeculator  # type: ignore[attr-defined]
    mtp_mod.MTPSpeculator = FakeMTPSpeculator  # type: ignore[attr-defined]
    sd_pkg.speculator = base_spec_mod  # type: ignore[attr-defined]
    ar_pkg.speculator = ar_mod  # type: ignore[attr-defined]
    eagle_pkg.speculator = eagle_mod  # type: ignore[attr-defined]
    mtp_pkg.speculator = mtp_mod  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "vllm.v1.worker.gpu.spec_decode", sd_pkg)
    monkeypatch.setitem(sys.modules, "vllm.v1.worker.gpu.spec_decode.speculator", base_spec_mod)
    monkeypatch.setitem(sys.modules, "vllm.v1.worker.gpu.spec_decode.autoregressive", ar_pkg)
    monkeypatch.setitem(
        sys.modules, "vllm.v1.worker.gpu.spec_decode.autoregressive.speculator", ar_mod
    )
    monkeypatch.setitem(sys.modules, "vllm.v1.worker.gpu.spec_decode.eagle", eagle_pkg)
    monkeypatch.setitem(sys.modules, "vllm.v1.worker.gpu.spec_decode.eagle.speculator", eagle_mod)
    monkeypatch.setitem(sys.modules, "vllm.v1.worker.gpu.spec_decode.mtp", mtp_pkg)
    monkeypatch.setitem(sys.modules, "vllm.v1.worker.gpu.spec_decode.mtp.speculator", mtp_mod)
    _ = (vllm_pkg, v1_pkg, worker_pkg, gpu_pkg)

    # Install hooks in exact `plugin.register()` order:
    assert cert2_mod.install_mtp_shared_cert2_hook() is True
    assert dd_mod.install_eos_draft_stop_hook() is True

    spec_cfg = SimpleNamespace(
        draft_lm_head_quantization="nvfp4",
        draft_model_config=SimpleNamespace(
            hf_config=SimpleNamespace(eos_token_id=eos_token_id),
            hf_text_config=SimpleNamespace(eos_token_id=eos_token_id),
        ),
    )
    mtp = FakeMTPSpeculator(spec_cfg)
    mtp._configure_fused_multi_step_decode()
    assert mtp.use_fused_multi_step_decode is False

    mtp.load_model(SimpleNamespace(lm_head=target_lm_head))
    assert spec_cfg.draft_lm_head_quantization is None
    assert mtp.model.lm_head is target_lm_head

    # 1. FULL CUDAGraph `capture()`: ONLY `_run_model` is captured (`0` `compute_logits` / `0` `get_top_tokens`!):
    trace.clear()
    mtp.capture()
    assert trace == [
        "cg_capture_prefill_begin",
        "_run_model(m=4)",
        "cg_capture_prefill_end",
        "cg_capture_draft_begin",
        "_run_model(m=4)",
        "cg_capture_draft_end",
    ]

    batch_m3 = SimpleNamespace(
        num_reqs=3,
        idx_mapping=torch.tensor([0, 1, 2], dtype=torch.int32),
        sampling_metadata=None,
    )

    def _prime_runner_draft_ctx(temps: list[float], min_ps: list[float]) -> None:
        """Simulate `install_cert2_runner_sample_hook` priming `_nemochonk_draft_cert2_ctx` before `propose()`."""
        n_r = len(temps)
        all_greedy = all(t <= 0.0 for t in temps)
        needs_gumbel = any(t > 0.0 and mp <= 0.0 for t, mp in zip(temps, min_ps))
        if needs_gumbel:
            mtp._nemochonk_draft_cert2_ctx = None
            mtp._nemochonk_draft_all_greedy_pending = False
        else:
            mtp._nemochonk_draft_cert2_ctx = SimpleNamespace(
                idx_mapping=batch_m3.idx_mapping,
                temp_gpu=torch.tensor(temps, dtype=torch.float32),
                min_p_gpu=torch.tensor(min_ps, dtype=torch.float32),
                seeds_gpu=None,
                pos_gpu=None,
                all_greedy=all_greedy,
                needs_coupled_gumbel=False,
                num_logit_rows=n_r,
            )
            mtp._nemochonk_draft_all_greedy_pending = all_greedy

    # 2. Greedy (`T=0`) non-EOS tokens under FULL CUDAGraph (`actual_m = 3`, `padded_m = 4`):
    # Every step calls `get_top_tokens(m=3)` directly (0 `compute_logits` calls!):
    _prime_runner_draft_ctx([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
    mtp.model.next_top_token = 42
    trace.clear()
    out_greedy = mtp.propose(batch_m3, num_speculative_tokens=3)
    assert out_greedy.tolist() == [[42, 42, 42], [42, 42, 42], [42, 42, 42]]
    assert [t for t in trace if t.startswith("compute_logits")] == []
    assert [t for t in trace if t.startswith("get_top_tokens")] == [
        "get_top_tokens(m=3,ctx_rows=3)",
        "get_top_tokens(m=3,ctx_rows=3)",
        "get_top_tokens(m=3,ctx_rows=3)",
    ]
    assert cert2_mod._ACTIVE_CERT2_CTX.get() is None

    # 3. Greedy (`T=0`) EOS token (`2`) on step 0 under FULL CUDAGraph (`actual_m = 2 <= earned_draft_max_reqs()`, `padded_m = 4`):
    # `EOS early draft stop` skips steps 1 & 2 (`cg_replay_draft` is 0 times called!):
    batch_m2 = SimpleNamespace(
        num_reqs=2,
        idx_mapping=torch.tensor([0, 1], dtype=torch.int32),
        sampling_metadata=None,
    )
    mtp._nemochonk_draft_cert2_ctx = SimpleNamespace(
        idx_mapping=batch_m2.idx_mapping,
        temp_gpu=torch.zeros((2,), dtype=torch.float32),
        min_p_gpu=torch.zeros((2,), dtype=torch.float32),
        seeds_gpu=None,
        pos_gpu=None,
        all_greedy=True,
        needs_coupled_gumbel=False,
        num_logit_rows=2,
    )
    mtp._nemochonk_draft_all_greedy_pending = True
    mtp.model.next_top_token = eos_token_id
    trace.clear()
    out_eos = mtp.propose(batch_m2, num_speculative_tokens=3)
    assert out_eos.tolist() == [[2, 2, 2], [2, 2, 2]]
    assert [t for t in trace if t.startswith("cg_replay_")] == [
        "cg_replay_prefill(padded_m=4)"
    ]
    assert [t for t in trace if t.startswith("get_top_tokens")] == [
        "get_top_tokens(m=2,ctx_rows=2)"
    ]
    assert cert2_mod._ACTIVE_CERT2_CTX.get() is None

    # 4. Probabilistic `T > 0, min_p > 0`: `_ACTIVE_CERT2_CTX` has `num_logit_rows == 3` (`actual_m`)!
    _prime_runner_draft_ctx([0.8, 0.8, 0.0], [0.05, 0.05, 0.0])
    mtp.model.next_top_token = 19
    trace.clear()
    out_minp = mtp.propose(batch_m3, num_speculative_tokens=3)
    assert out_minp.tolist() == [[19, 19, 19], [19, 19, 19], [19, 19, 19]]
    assert [t for t in trace if t.startswith("compute_logits")] == [
        "compute_logits(m=3,ctx_rows=3)",
        "compute_logits(m=3,ctx_rows=3)",
        "compute_logits(m=3,ctx_rows=3)",
    ]
    assert cert2_mod._ACTIVE_CERT2_CTX.get() is None

    # 5. Plain temperature `T > 0, min_p == 0`: `draft_ctx` suppressed (`ctx_rows=None`) so `mp=0` never overflows `s_cap`:
    _prime_runner_draft_ctx([1.0, 1.0, 1.0], [0.0, 0.0, 0.0])
    mtp.model.next_top_token = 31
    trace.clear()
    out_temp = mtp.propose(batch_m3, num_speculative_tokens=3)
    assert out_temp.tolist() == [[31, 31, 31], [31, 31, 31], [31, 31, 31]]
    assert [t for t in trace if t.startswith("compute_logits")] == [
        "compute_logits(m=3,ctx_rows=None)",
        "compute_logits(m=3,ctx_rows=None)",
        "compute_logits(m=3,ctx_rows=None)",
    ]
    assert cert2_mod._ACTIVE_CERT2_CTX.get() is None


# ===========================================================================
# TARGET 3: Backlog-Aware `262k..1M` Deep-Prompt Scheduler Pacing
# ===========================================================================


def test_deep_prompt_pacer_chunk_tiers_and_pause_stride() -> None:
    pacer = pacing_mod.DeepPromptPacer()

    # 0 active decodes -> full `16384` budget at every depth up to `1M`:
    for depth in (0, 65536, 262144, 623000, 1000000):
        assert pacer.deep_chunk_threshold(16384, depth, num_runnable_decodes=0) == 16384

    # Constant chunk tiers beside `1, 8, 23` active decode streams (`16384 -> 4096 @ 262k -> 2048 @ 524k`):
    for decodes in (1, 8, 23):
        assert pacer.deep_chunk_threshold(16384, 131072, decodes) == 16384
        assert pacer.deep_chunk_threshold(16384, 262144, decodes) == 4096
        assert pacer.deep_chunk_threshold(16384, 524288, decodes) == 2048
        assert pacer.deep_chunk_threshold(16384, 623000, decodes) == 2048
        assert pacer.deep_chunk_threshold(1000000, 1000000, decodes) == 2048

    # Grid-aligned chunk boundary sizing:
    assert pacer.aligned_prefill_chunk(16384, 263000, 50000, num_runnable_decodes=4) == (
        4096 - (263000 % 4096)
    )
    assert pacer.aligned_prefill_chunk(16384, 623000, 50000, num_runnable_decodes=4) == (
        2048 - (623000 % 2048)
    )

    # Backlog-aware pause stride (`1 -> 2 -> 4`) across `<= 2x`, `> 2x`, `> 4x` step budgets (`step_budget = 16384`):
    def _sched_with_backlog(toks: int) -> SimpleNamespace:
        return SimpleNamespace(
            max_num_scheduled_tokens=16384,
            scheduler_config=SimpleNamespace(max_num_batched_tokens=16384),
            current_step=1,
            waiting=[
                SimpleNamespace(
                    request_id="wait_0",
                    num_tokens=toks,
                    num_computed_tokens=0,
                    status=SimpleNamespace(name="WAITING"),
                )
            ],
        )

    assert pacer.prefill_pause_stride(_sched_with_backlog(32768), "active") == 1
    assert pacer.prefill_pause_stride(_sched_with_backlog(32769), "active") == 2
    assert pacer.prefill_pause_stride(_sched_with_backlog(65536), "active") == 2
    assert pacer.prefill_pause_stride(_sched_with_backlog(65537), "active") == 4

    boundaries = [16384 * i for i in range(1, 9)]
    assert pacing_mod.filter_pause_boundaries(boundaries, stride=1) == tuple(boundaries)
    assert pacing_mod.filter_pause_boundaries(boundaries, stride=2) == (
        32768,
        65536,
        98304,
        131072,
    )
    assert pacing_mod.filter_pause_boundaries(boundaries, stride=4) == (65536, 131072)


def test_scheduler_pacing_64deep_scan_yield_antistarvation_interleave_and_composition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_NEMOCHONK_DEEP_PROMPT_PACING", "1")
    monkeypatch.setenv("VLLM_NEMOCHONK_EARNED_DRAFT_DEPTH", "1")
    monkeypatch.setattr(dd_mod, "_SCHEDULER_DRAFT_HOOK_INSTALLED", False)
    monkeypatch.setattr(pacing_mod, "_SCHEDULER_PACING_HOOK_INSTALLED", False)

    now_clock = [1000.0]
    monkeypatch.setattr(pacing_mod.time, "monotonic", lambda: now_clock[0])

    def _make_req(
        req_id: str, total_toks: int, computed_toks: int = 0, arrival_t: float = 1000.0
    ) -> SimpleNamespace:
        return SimpleNamespace(
            request_id=req_id,
            num_tokens=total_toks,
            num_prompt_tokens=total_toks,
            num_computed_tokens=computed_toks,
            is_prefill_chunk=(computed_toks < total_toks),
            arrival_time=arrival_t,
            status=SimpleNamespace(
                name="WAITING" if computed_toks == 0 else "RUNNING"
            ),
            next_decode_eligible_step=0,
            spec_token_ids=[],
        )

    cache_calls: dict[str, int] = {}

    class FakeKVCacheManager:
        boundary_checkpoints = None

        def get_computed_blocks(self, req: Any) -> tuple[None, int]:
            cache_calls[req.request_id] = cache_calls.get(req.request_id, 0) + 1
            return (None, 0)

    class FakeScheduler:
        def __init__(self) -> None:
            self.max_num_scheduled_tokens = 16384
            self.max_num_running_reqs = 24
            self.num_spec_tokens = 3
            self.scheduler_config = SimpleNamespace(
                max_num_batched_tokens=16384,
                long_prefill_token_threshold=16384,
                max_num_seqs=24,
                async_scheduling=False,
            )
            self.kv_cache_manager = FakeKVCacheManager()
            self.requests: dict[str, Any] = {}
            self.running: list[Any] = []
            self.waiting: list[Any] = []
            self.current_step = 0
            self.observed_steps: list[tuple[int, bool, list[int]]] = []

        def add_waiting(self, req: Any) -> None:
            self.requests[req.request_id] = req
            self.waiting.append(req)

        def add_running(self, req: Any) -> None:
            self.requests[req.request_id] = req
            self.running.append(req)

        def _update_after_schedule(self, scheduler_output: Any) -> None:
            for rid, n_toks in scheduler_output.num_scheduled_tokens.items():
                r = self.requests[rid]
                r.num_computed_tokens += int(n_toks)
                r.is_prefill_chunk = r.num_computed_tokens < r.num_prompt_tokens
                r.status.name = "RUNNING"

        def update_from_output(
            self, scheduler_output: Any, model_runner_output: Any
        ) -> dict[str, Any]:
            _ = (scheduler_output, model_runner_output)
            return {}

        def schedule(self, throttle_prefills: bool = False) -> SimpleNamespace:
            self.current_step += 1
            thresh = int(self.scheduler_config.long_prefill_token_threshold)
            elig = [int(getattr(r, "next_decode_eligible_step", 0)) for r in self.running]
            self.observed_steps.append((thresh, bool(throttle_prefills), elig))

            scheduled_tokens: dict[str, int] = {}
            rem_budget = int(self.max_num_scheduled_tokens)

            for r in self.running:
                if int(getattr(r, "next_decode_eligible_step", 0)) > self.current_step:
                    continue
                if not r.is_prefill_chunk:
                    if rem_budget > 0:
                        scheduled_tokens[r.request_id] = 1
                        rem_budget -= 1
                elif not throttle_prefills and rem_budget > 0:
                    rem_prompt = r.num_prompt_tokens - r.num_computed_tokens
                    chunk_cap = min(rem_budget, thresh if thresh > 0 else rem_budget)
                    take = min(rem_prompt, chunk_cap)
                    if take > 0:
                        scheduled_tokens[r.request_id] = take
                        rem_budget -= take

            if (
                not throttle_prefills
                and rem_budget > 0
                and self.waiting
                and len(self.running) < self.max_num_running_reqs
            ):
                w0 = self.waiting.pop(0)
                rem_prompt = w0.num_prompt_tokens - w0.num_computed_tokens
                chunk_cap = min(rem_budget, thresh if thresh > 0 else rem_budget)
                take = min(rem_prompt, chunk_cap)
                if take > 0:
                    scheduled_tokens[w0.request_id] = take
                    rem_budget -= take
                    self.running.append(w0)

            out = SimpleNamespace(
                num_scheduled_tokens=scheduled_tokens,
                scheduled_spec_decode_tokens={},
            )
            self._update_after_schedule(out)
            return out

    # Install fake `vllm.v1.core.sched.scheduler.Scheduler` and compose BOTH hooks:
    vllm_pkg = sys.modules.setdefault("vllm", ModuleType("vllm"))
    v1_pkg = sys.modules.setdefault("vllm.v1", ModuleType("vllm.v1"))
    core_pkg = sys.modules.setdefault("vllm.v1.core", ModuleType("vllm.v1.core"))
    sched_pkg = sys.modules.setdefault("vllm.v1.core.sched", ModuleType("vllm.v1.core.sched"))
    sched_mod = ModuleType("vllm.v1.core.sched.scheduler")
    sched_mod.Scheduler = FakeScheduler  # type: ignore[attr-defined]
    sched_pkg.scheduler = sched_mod  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm.v1.core.sched.scheduler", sched_mod)
    _ = (vllm_pkg, v1_pkg, core_pkg, sched_pkg)

    assert dd_mod.install_earned_draft_depth_scheduler_hook() is True
    assert pacing_mod.install_deep_prompt_pacing_hook() is True

    # 1. `64`-deep scan + short-arrival 1-step yield + per-step prefix-cache memoization:
    sched = FakeScheduler()
    assert sched._nemochonk_pacer is not None  # type: ignore[attr-defined]
    assert sched._nemochonk_draft_depth is not None  # type: ignore[attr-defined]

    deep_run = _make_req("deep_running", total_toks=623000, computed_toks=300000)
    sched.add_running(deep_run)
    for i in range(35):
        sched.add_waiting(_make_req(f"deep_wait_{i}", total_toks=623000))
    short_req = _make_req("short_interactive", total_toks=1024)
    sched.add_waiting(short_req)  # at index 35 (`< 64` scan window!)

    out0 = sched.schedule()
    assert "short_interactive" in out0.num_scheduled_tokens
    assert out0.num_scheduled_tokens["short_interactive"] == 1024
    assert "deep_running" not in out0.num_scheduled_tokens
    # `next_decode_eligible_step` restored cleanly to 0 after `schedule()`:
    assert deep_run.next_decode_eligible_step == 0
    # Prefix-cache memoization: at most 1 lookup per scanned waiting request in the step!
    assert max(cache_calls.values()) == 1

    # 2. `10.0s` `prefill_yield_limit_s` anti-starvation cap:
    now_clock[0] += 11.0
    sched.waiting.insert(0, _make_req("short_after_cap", total_toks=512))
    sched.requests["short_after_cap"] = sched.waiting[0]
    out_cap = sched.schedule()
    assert "deep_running" in out_cap.num_scheduled_tokens
    assert deep_run.num_computed_tokens > 300000

    # 3. `K = 2` pure-decode interleave + constant `2048` chunk tier on `623k` beside 8 decode streams:
    sched2 = FakeScheduler()
    for i in range(8):
        sched2.add_running(_make_req(f"dec_{i}", total_toks=4096, computed_toks=4096))
    deep_pi = _make_req("pi_623k", total_toks=623000, computed_toks=530000)
    sched2.add_running(deep_pi)

    step_kinds: list[tuple[str, int, int]] = []
    for _ in range(9):
        o = sched2.schedule()
        now_clock[0] += 1.6  # > 1.0s `stall_threshold_s` after a 623k prefill chunk
        sched2.update_from_output(o, SimpleNamespace(req_ids=[], sampled_token_ids=[]))
        pi_toks = o.num_scheduled_tokens.get("pi_623k", 0)
        dec_count = sum(1 for k in o.num_scheduled_tokens if k.startswith("dec_"))
        thresh_seen, throttled_seen, _ = sched2.observed_steps[-1]
        assert dec_count == 8, "Active decode streams must NEVER be starved!"
        step_kinds.append(("throttle" if throttled_seen else "chunk", thresh_seen, pi_toks))

    # Deterministic cycle: 1 bounded `2048`-token prefill chunk + `K = 2` pure-decode interleave steps!
    assert [k[0] for k in step_kinds] == [
        "chunk",
        "throttle",
        "throttle",
        "chunk",
        "throttle",
        "throttle",
        "chunk",
        "throttle",
        "throttle",
    ]
    for kind, thresh_seen, pi_toks in step_kinds:
        assert thresh_seen == 2048
        if kind == "chunk":
            assert pi_toks == 2048
        else:
            assert pi_toks == 0


# ===========================================================================
# 4. SM121 `-D__CUDACC__` Device-Kernel `clang++ -Werror` Audit & Wave-3 Probe
# ===========================================================================


_CUDA_STUB_HEADER = r"""
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cmath>

using std::min;
using std::max;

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
inline uint2 make_uint2(uint32_t x, uint32_t y) { return uint2{x, y}; }
inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return uint4{x, y, z, w}; }

extern uint3 threadIdx;
extern uint3 blockIdx;
extern dim3 blockDim;
extern dim3 gridDim;

#define CUDART_VERSION 12080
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
inline float __fmul_rn(float a, float b) { return a * b; }
inline uint32_t __float_as_uint(float f) { uint32_t u = 0; __builtin_memcpy(&u, &f, 4); return u; }
inline float __uint_as_float(uint32_t u) { float f = 0.0f; __builtin_memcpy(&f, &u, 4); return f; }
inline uint32_t __byte_perm(uint32_t a, uint32_t b, uint32_t s) { (void)b; (void)s; return a; }
inline uint32_t __shfl_sync(uint32_t, uint32_t v, int, int = 32) { return v; }
template <typename T>
inline T __shfl_up_sync(uint32_t, T v, unsigned int, int = 32) { return v; }
inline float __shfl_down_sync(uint32_t, float v, unsigned int, int = 32) { return v; }
inline uint32_t __ballot_sync(uint32_t, int p) { return p ? 1u : 0u; }
inline int __popc(uint32_t v) { return __builtin_popcount(v); }
inline int atomicAdd(int* addr, int val) { *addr += val; return *addr; }
inline uint32_t __cvta_generic_to_shared(const void*) { return 0u; }
"""

_CUDA_BF16_STUB_HEADER = r"""
#pragma once
#include <cstdint>
struct __nv_bfloat16 { uint16_t x; };
inline __nv_bfloat16 __float2bfloat16_rn(float) { return __nv_bfloat16{0}; }
inline float __bfloat162float(__nv_bfloat16) { return 0.0f; }
"""


def test_bf12_unpack_gemm_abi2_cudacc_device_syntax_and_wave3_probe_selftest(
    tmp_path: Path,
) -> None:
    cxx = shutil.which("clang++") or shutil.which("c++")
    assert cxx is not None

    # 1. Type-check the ENTIRE `#if defined(__CUDACC__)` SM121 device body of `bf12_unpack_gemm.cu`
    # (including `bf12_tc_gemm_m17_128_kernel`) under `clang++ -std=c++17 -fsyntax-only -Wall -Wextra -Werror`:
    stub_dir = tmp_path / "cuda_stubs"
    stub_dir.mkdir()
    (stub_dir / "cuda_runtime.h").write_text(_CUDA_STUB_HEADER, encoding="utf-8")
    (stub_dir / "cuda_bf16.h").write_text(_CUDA_BF16_STUB_HEADER, encoding="utf-8")

    raw_cu = (CSRC_DIR / "bf12_unpack_gemm.cu").read_text(encoding="utf-8")
    assert "bf12_tc_gemm_m17_128_kernel" in raw_cu
    assert "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32" in raw_cu
    assert "cp.async.cg.shared.global" in raw_cu
    assert "cudaFuncAttributePreferredSharedMemoryCarveout" in raw_cu

    raw_cert2_cu = (CSRC_DIR / "cert2_lmhead.cu").read_text(encoding="utf-8")
    assert "cert2_screen_tc_s8_kernel<16, 64>" in raw_cert2_cu
    assert "cert2_screen_tc_s8_kernel<16, 128>" not in raw_cert2_cu
    assert "cudaFuncAttributePreferredSharedMemoryCarveout" in raw_cert2_cu

    def _rewrite_chevron(m_ch: re.Match[str]) -> str:
        fn_expr = m_ch.group(1)
        cfg_args = [a.strip() for a in m_ch.group(2).split(",") if a.strip()]
        evals = ", ".join(f"(void)({a})" for a in cfg_args)
        return f"({evals}, {fn_expr})("

    chevron_stripped = re.sub(
        r"([A-Za-z0-9_<>:]+)\s*<<<([^;]+?)>>>\s*\(",
        _rewrite_chevron,
        raw_cu,
    )

    def _strip_ptx_asm(m_asm: re.Match[str]) -> str:
        body = m_asm.group(0)
        out_vars = re.findall(r'"=[rfih]"\s*\(\s*([A-Za-z0-9_\[\]\.]+)\s*\)', body)
        in_exprs = re.findall(r'"[rfih]"\s*\(\s*([^()]+)\s*\)', body)
        stmts = [f"(void)({e.strip()});" for e in in_exprs if e.strip()]
        stmts.extend([f"{v} = 0;" for v in out_vars])
        return "{ " + " ".join(stmts) + " }"

    ast_cpp = tmp_path / "bf12_unpack_gemm_device_check.cpp"
    ast_cpp.write_text(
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
            str(ast_cpp),
        ],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"clang++ -D__CUDACC__ failed:\n{res.stderr}"

    # 2. Execute `scripts/probe_sm121_wave3.py --self-test --json-out`:
    probe_w3 = REPO_ROOT / "scripts" / "probe_sm121_wave3.py"
    out_json = tmp_path / "probe_wave3_selftest.json"
    proc = subprocess.run(
        [sys.executable, str(probe_w3), "--self-test", "--json-out", str(out_json)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "offline 0.3.1 self-test OK" in proc.stdout
    doc = json.loads(out_json.read_text(encoding="utf-8"))
    assert doc["ok"] is True
    assert doc["version"] == "0.3.1"
    assert doc["bf12_tc_gemm_m17_128_host_zero_ulp"] is True
    assert doc["mtp_shared_cert2_default_enabled"] is True
    assert doc["deep_prompt_pacing_default_enabled"] is True


@pytest.mark.parametrize("k_cols", [896, 5632])
def test_bf12_tc_gemm_production_nemochonk_k5632_k896_0ulp_m24_m64_m96(
    k_cols: int,
    b12x_weight_mod: ModuleType,
    compiled_bf12_abi2_so: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify exact 0-ULP FP32 & BF16 parity on production NemoChonk `K in {896, 5632}` (`K/128 in {7, 44}`)."""
    monkeypatch.setenv("VLLM_NEMOCHONK_BF12_UNPACK_LIB", compiled_bf12_abi2_so)
    monkeypatch.setenv("VLLM_NEMOCHONK_BF12_FAST_UNPACK", "1")
    monkeypatch.setenv("VLLM_NEMOCHONK_BF12_TC_GEMM", "1")
    bf12_mod._BF12UG_LIB_PATH_LOADED = None

    g = torch.Generator().manual_seed(20260450 + k_cols)
    n_rows = 128
    w = (torch.randn((n_rows, k_cols), generator=g, dtype=torch.float32) * 0.04).to(
        torch.bfloat16
    )
    w.view(torch.uint16)[3::16, 11::97] = 0x0049
    w.view(torch.uint16)[12::16, 19::113] = 0x0107
    w = w.contiguous()
    packed = b12x_weight_mod.pack_bf12_csr_weight(w)

    x96 = (torch.randn((96, k_cols), generator=g, dtype=torch.float32) * 0.4).to(
        torch.bfloat16
    ).contiguous()
    ref96_f32 = _exact_m16n8k16_plus_csr_ref_f32(x96, packed, b12x_weight_mod)
    ref96_bf16 = torch.from_numpy(ref96_f32).to(torch.bfloat16)

    for m in (24, 64, 96):
        out_f32 = torch.empty((m, n_rows), dtype=torch.float32)
        out_bf16 = bf12_mod.apply_bf12_tc_gemm_m17_128(
            packed, x96[:m].contiguous(), out_f32=out_f32
        )
        assert out_bf16 is not None
        np.testing.assert_array_equal(
            out_f32.numpy().view(np.uint32),
            ref96_f32[:m].view(np.uint32),
        )
        assert torch.equal(
            out_bf16.view(torch.uint16),
            ref96_bf16[:m].view(torch.uint16),
        )

