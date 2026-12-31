# SPDX-License-Identifier: Apache-2.0
"""Wave 12A (`lane-12a-bf12-tma-relu2`) `0-ULP` Offline Verification Suite.

Verifies all three Wave 12A engineering targets on M3 Ultra (`ABI v6`):
1. `8 + 1` Warp-Specialized (`288` Threads) `BN = 128` 2-Stage `L2::evict_first` 1D TMA
   `bf12_tc_gemm_m17_128_tma_kernel` (`Bf12TcTmaSmem` = `86,560 B <= 96 KiB`,
   `__launch_bounds__(288, 1)` -> `T * B = 288 <= 1536`, `bf12ug_has_sm121_tma()`,
   `VLLM_NEMOCHONK_SM121_TMA_BF12_TC` & `VLLM_NEMOCHONK_SM121_TMA`, and instant `0-ULP`
   fallback on unaligned `x_bf16 + 1`, non-multiple-of-8 `full_k`/`slice_col_offset`,
   pre-SM120 arch, or toggle `"0"`).
2. Extended Fused `RMSNorm(1536) + slice(512) + up_proj + residual_add` & non-divergent
   `128-bit` `v4.u32` coalesced `FUSE_ROCE_DOORBELL` (`gridDim.x * gridDim.y` modulo-resetting
   arrival counter) for `M = 17..128` (`bf12ug_tc_gemm_m17_128_v6`), wired through
   `apply_registered_fused_latent_moe_up` and `nemochonk_bf12_roce_exit_linear[_bias]`.
3. Fused `ClampedReLU2FeedForward.w1` + `mistral_clamped_relu2_f32` epilogue across
   `M = 1..128` (`bf12ug_gemv_m1_16_v6` + `bf12ug_tc_gemm_m17_128_v6`,
   `VLLM_NEMOCHONK_BF12_FUSED_CLAMPED_RELU2`), including exhaustive `65,536` BF16 bit-pattern
   verification and `install_fused_clamped_relu2_w1_hook()` for dense trunk FFNs and
   `shared_experts` (with clean fallback for `M > 128` and non-BF12 `w1`).
"""

from __future__ import annotations

import ctypes
from pathlib import Path
import re
import shutil
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
PKG_ROOT = REPO_ROOT / "packages" / "spark_nemochonk"
CSRC_DIR = PKG_ROOT / "spark_nemochonk" / "csrc"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (str(PKG_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import probe_sm121_wave3 as wave3  # noqa: E402
import probe_sm121_wave9 as wave9  # noqa: E402
from spark_nemochonk import bf12_lossless as bf12_mod  # noqa: E402
from spark_nemochonk import fused_roce_wideresidual as frwr_mod  # noqa: E402


class _MockCudaBF16(torch.Tensor):
    """CPU bfloat16 tensor reporting `.is_cuda == True` so production Linear/MoE wrappers run offline."""

    @property
    def is_cuda(self) -> bool:  # type: ignore[override]
        return True


def _as_mock_cuda_bf16(t: torch.Tensor) -> torch.Tensor:
    return t.as_subclass(_MockCudaBF16)


def _bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    u32 = np.asarray(u16, dtype=np.uint16).astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


def _f32_to_bf16_u16_rne(arr_f32: np.ndarray) -> np.ndarray:
    f = np.asarray(arr_f32, dtype=np.float32)
    bits = f.view(np.uint32).copy()
    abs_bits = bits & np.uint32(0x7FFFFFFF)
    is_nan = abs_bits > np.uint32(0x7F800000)
    is_inf = abs_bits == np.uint32(0x7F800000)
    lsb = (bits >> np.uint32(16)) & np.uint32(1)
    rounded = ((bits + np.uint32(0x7FFF) + lsb) >> np.uint32(16)).astype(np.uint16)
    nan_u16 = ((bits >> np.uint32(16)) | np.uint32(0x0040)).astype(np.uint16)
    inf_u16 = (bits >> np.uint32(16)).astype(np.uint16)
    out = np.where(is_inf, inf_u16, rounded)
    out = np.where(is_nan, nan_u16, out)
    return out


def _rmsnorm_32lane_butterfly_bf16(
    x_full_bf16: torch.Tensor,
    rms_weight_bf16: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Exact 32-lane butterfly FP32 `RMSNorm` matching `bf12_unpack_gemm.cu` to `0-ULP`."""
    x_u16 = x_full_bf16.as_subclass(torch.Tensor).detach().view(torch.uint16).cpu().numpy()
    w_u16 = rms_weight_bf16.as_subclass(torch.Tensor).detach().view(torch.uint16).cpu().numpy()
    x_f32 = _bf16_u16_to_f32(x_u16)
    w_f32 = _bf16_u16_to_f32(w_u16)
    m_rows, full_k = x_f32.shape
    out_u16 = np.empty_like(x_u16)

    for m in range(m_rows):
        lanes = np.zeros(32, dtype=np.float32)
        for c_base in range(0, full_k, 128):
            for lane in range(32):
                c0 = c_base + lane * 4
                s = lanes[lane]
                for d in range(4):
                    if c0 + d < full_k:
                        xf = np.float32(x_f32[m, c0 + d])
                        s = np.float32(s + np.float32(xf * xf))
                lanes[lane] = s
        off = 16
        while off >= 1:
            for lane in range(off):
                lanes[lane] = np.float32(lanes[lane] + lanes[lane + off])
            off >>= 1
        var = np.float32(lanes[0] / np.float32(full_k))
        inv_rms = np.float32(np.float32(1.0) / np.sqrt(np.float32(var + np.float32(eps))))
        scaled = np.float32(np.float32(x_f32[m] * inv_rms) * w_f32)
        out_u16[m] = _f32_to_bf16_u16_rne(scaled)

    return torch.from_numpy(out_u16).view(torch.bfloat16)


def _tc_bf12_csr_reference_fp32_bf16(
    x_slice_bf16: torch.Tensor,
    w_dense_no_outliers_bf16: torch.Tensor,
    csr_row_ptr: torch.Tensor,
    csr_col_val: torch.Tensor,
    *,
    bias_bf16: torch.Tensor | None = None,
    residual_add_bf16: torch.Tensor | None = None,
    relu2_clamp_scale: float = 0.0,
    ref_cdll: ctypes.CDLL | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Independent IEEE-754 binary32 `mma.m16n8k16.row.col.f32.bf16.bf16.f32` + CSR reference."""
    x_u16 = x_slice_bf16.as_subclass(torch.Tensor).detach().view(torch.uint16).cpu().numpy()
    w_u16 = w_dense_no_outliers_bf16.as_subclass(torch.Tensor).detach().view(torch.uint16).cpu().numpy()
    x_f32 = _bf16_u16_to_f32(x_u16)  # [M, K]
    w_f32 = _bf16_u16_to_f32(w_u16)  # [N, K]
    m_rows, k_cols = x_f32.shape
    n_rows = w_f32.shape[0]

    # Exact `mma.m16n8k16` K-order within each 128-col chunk (`j in 0..3`, `half16 in (0, 1)`, `qq in 0..3`, `kk_base in (2*qq, 2*qq+8)`, `dk in (0, 1)`):
    k_perm: list[int] = []
    for chunk in range(k_cols // 128):
        base128 = chunk * 128
        for j in range(4):
            for half16 in (0, 1):
                for qq in range(4):
                    col32 = base128 + (qq * 4 + j) * 8
                    # Within `b` (`uint4` = 8 BF16s):
                    # First MMA uses `(b.x, b.y)` = 4 BF16s (`0..3`) placed at `mat_b[2*q + 0..1]` (`b.x`) and `mat_b[2*q + 8..9]` (`b.y`).
                    # Wait: in `bf12_tc_substep_j`, lane `(g, q)` loads `b = s_x[r_m][quad*4 + j]`!
                    # So in `host_warp_mma_m16n8k16_bf16_f32`, `qq` selects `quad = qq`, whose `b.x` is `col32 + 0..1` and `b.y` is `col32 + 2..3` (`half16 == 0`),
                    # and second MMA uses `(b.z, b.w)` whose `b.z` is `col32 + 4..5` and `b.w` is `col32 + 6..7` (`half16 == 1`)!
                    for sub2 in (0, 2):
                        for dk in (0, 1):
                            k_perm.append(col32 + half16 * 4 + sub2 + dk)
    k_ord = np.asarray(k_perm, dtype=np.int32)

    x_ord = x_f32[:, k_ord]
    w_ord = w_f32[:, k_ord]
    acc = np.zeros((m_rows, n_rows), dtype=np.float32)
    for kk in range(k_cols):
        prod = np.float32(x_ord[:, kk : kk + 1] * w_ord[None, :, kk])
        acc = np.float32(acc + prod)

    rp = csr_row_ptr.detach().cpu().numpy()
    cv = csr_col_val.detach().cpu().numpy()
    nnz = int(cv.shape[0])
    if nnz > 0:
        for f_row in range(n_rows):
            s_idx = max(0, min(int(rp[f_row]), nnz))
            e_idx = max(s_idx, min(int(rp[f_row + 1]), nnz))
            for idx in range(s_idx, e_idx):
                entry = np.uint32(cv[idx])
                col = int(entry & np.uint32(0xFFFF))
                if col < k_cols:
                    val_f32 = (entry & np.uint32(0xFFFF0000)).view(np.float32)
                    acc[:, f_row] = np.float32(acc[:, f_row] + np.float32(val_f32 * x_f32[:, col]))

    y_u16 = _f32_to_bf16_u16_rne(acc)
    f_out = acc.copy()

    if bias_bf16 is not None:
        b_u16 = bias_bf16.as_subclass(torch.Tensor).detach().view(torch.uint16).cpu().numpy()
        b_f32 = _bf16_u16_to_f32(b_u16)[None, :]
        f_out = np.float32(acc + b_f32)
        y_u16 = _f32_to_bf16_u16_rne(np.float32(_bf16_u16_to_f32(y_u16) + b_f32))

    if residual_add_bf16 is not None:
        r_u16 = residual_add_bf16.as_subclass(torch.Tensor).detach().view(torch.uint16).cpu().numpy()
        r_f32 = _bf16_u16_to_f32(r_u16)
        f_out = np.float32(r_f32 + _bf16_u16_to_f32(y_u16))
        y_u16 = _f32_to_bf16_u16_rne(f_out)

    if relu2_clamp_scale > 0.0:
        assert ref_cdll is not None
        flat_u16 = np.ascontiguousarray(y_u16.reshape(-1))
        flat_f32 = np.empty(flat_u16.shape, dtype=np.float32)
        ref_cdll.eval_clamped_relu2_array(
            ctypes.c_void_p(flat_u16.ctypes.data),
            ctypes.c_void_p(flat_u16.ctypes.data),
            ctypes.c_void_p(flat_f32.ctypes.data),
            ctypes.c_size_t(flat_u16.size),
            ctypes.c_float(float(relu2_clamp_scale)),
        )
        y_u16 = flat_u16.reshape(m_rows, n_rows)
        f_out = flat_f32.reshape(m_rows, n_rows)

    return f_out, y_u16


def _pack_bf12_with_explicit_csr_mod4(
    b12x_mod: Any,
    n_rows: int,
    k_cols: int,
    seed: int,
) -> tuple[torch.Tensor, Any, tuple[int, int, int, int], torch.Tensor]:
    """Generate a `[N, K]` BF16 weight whose `BF12CSRWeight` exercises `csr_row_ptr[f] % 4 in {0, 1, 2, 3}`."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    w = (torch.randn((n_rows, k_cols), generator=g, dtype=torch.float32) * 0.25).to(torch.bfloat16)

    # Inject subnormal/rare-exponent BF16 outliers (1, 2, 3, 4 outliers across rows 0..7) so
    # cumulative `csr_row_ptr` hits all 4 remainders `{0, 1, 2, 3}` mod 4:
    rare_bits = torch.tensor([0x0041, 0x0093, 0x8027, 0x0115], dtype=torch.uint16)
    counts_per_row = [0, 1, 1, 1, 1, 3, 2, 1]  # prefix sums: 0, 0, 1, 2, 3, 4(0), 7(3), 9(1), 10(2)
    w_u16 = w.view(torch.uint16)
    for r, cnt in enumerate(counts_per_row):
        if r >= n_rows:
            break
        for c_i in range(cnt):
            col = (r * 37 + c_i * 53) % k_cols
            w_u16[r, col] = rare_bits[(r + c_i) % 4]

    w = w.contiguous()
    packed = b12x_mod.pack_bf12_csr_weight(w)
    lut_u32 = bf12_mod.pack_exp_lut_u32(packed.exp_lut)

    # Also build dense-without-outliers `[N, K]` BF16 matrix (`outlier -> +0.0`) for the MMA reference:
    w_dense_only = b12x_mod.unpack_bf12_csr_weight(packed).clone()
    rp = packed.csr_row_ptr.detach().cpu().numpy()
    cv = packed.csr_col_val.detach().cpu().numpy()
    w_do_u16 = w_dense_only.view(torch.uint16)
    for r in range(n_rows):
        for idx in range(int(rp[r]), int(rp[r + 1])):
            col = int(np.uint32(cv[idx]) & np.uint32(0xFFFF))
            w_do_u16[r, col] = 0

    mods_seen = {int(v) % 4 for v in rp.tolist()}
    assert mods_seen == {0, 1, 2, 3}, f"Expected all 4 csr_row_ptr%4 remainders, got {mods_seen}"
    return w, packed, lut_u32, w_dense_only


_REF_RELU2_CPP = r"""
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

static inline uint32_t f32_to_u32(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static inline float u32_to_f32(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
static inline float bf16_to_f32(uint16_t b) { return u32_to_f32(static_cast<uint32_t>(b) << 16); }
static inline uint16_t f32_to_bf16_rn(float val) {
    uint32_t bits = f32_to_u32(val);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((bits >> 16) | 0x0040u);
    if ((bits & 0x7FFFFFFFu) == 0x7F800000u) return static_cast<uint16_t>(bits >> 16);
    const uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return static_cast<uint16_t>(bits >> 16);
}

extern "C" void eval_clamped_relu2_array(
    const uint16_t* in_bf16,
    uint16_t* out_bf16,
    float* out_f32,
    size_t n,
    float clamp_scale
) {
    const float inv_scale = 1.0f / clamp_scale;
    for (size_t i = 0; i < n; ++i) {
        const float x = bf16_to_f32(in_bf16[i]);
        const float clamped = clamp_scale * ::tanhf(x * inv_scale);
        const float relu = std::isnan(clamped) ? clamped : (clamped > 0.0f ? clamped : 0.0f);
        const uint16_t sq = f32_to_bf16_rn(relu * relu);
        out_bf16[i] = sq;
        if (out_f32 != nullptr) {
            out_f32[i] = bf16_to_f32(sq);
        }
    }
}
"""


@pytest.fixture(scope="module")
def lane12a_env(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    cxx = shutil.which("clang++") or shutil.which("g++") or shutil.which("c++")
    assert cxx is not None, "C++17 compiler required"
    td = tmp_path_factory.mktemp("lane_12a_bf12_tma_relu2")
    bf12_cu = CSRC_DIR / "bf12_unpack_gemm.cu"

    base_flags = [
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
    ]

    host_so = td / "libbf12_host_v6.so"
    sm121_so = td / "libbf12_sm121a_v6.so"
    sm89_so = td / "libbf12_sm89_v6.so"
    frwr_so = td / "libfrwr_host.so"
    ref_so = td / "libref_relu2.so"

    # 1. `!__CUDACC__` C++17 host simulator (`mbarrier` phase-parity + 16B TMA checks):
    subprocess.run([*base_flags, str(bf12_cu), "-o", str(host_so)], check=True)

    # 2. `-D__CUDACC__=1 -D__CUDA_ARCH__=1210` SM121a build (`0` warnings/errors):
    subprocess.run(
        [*base_flags, "-D__CUDACC__=1", "-D__CUDA_ARCH__=1210", str(bf12_cu), "-o", str(sm121_so)],
        check=True,
    )

    # 3. `-D__CUDACC__=1 -D__CUDA_ARCH__=890` pre-SM120 fallback build (`bf12ug_has_sm121_tma() == 0`):
    subprocess.run(
        [*base_flags, "-D__CUDACC__=1", "-D__CUDA_ARCH__=890", str(bf12_cu), "-o", str(sm89_so)],
        check=True,
    )

    # 4. `fused_roce_wideresidual.cu` host simulator for end-to-end SparkNet doorbell -> consumer tests:
    subprocess.run(
        [*base_flags, str(CSRC_DIR / "fused_roce_wideresidual.cu"), "-o", str(frwr_so)],
        check=True,
    )

    # 5. Reference `::tanhf` `mistral_clamped_relu2_f32` helper library:
    ref_cpp = td / "ref_relu2.cpp"
    ref_cpp.write_text(_REF_RELU2_CPP, encoding="utf-8")
    subprocess.run([*base_flags, str(ref_cpp), "-o", str(ref_so)], check=True)

    b12x_mod = wave3._load_vendored_b12x_weight_mod()
    return {
        "cxx": cxx,
        "td": td,
        "host_so": host_so,
        "sm121_so": sm121_so,
        "sm89_so": sm89_so,
        "frwr_so": frwr_so,
        "ref_cdll": ctypes.CDLL(str(ref_so)),
        "b12x_mod": b12x_mod,
    }


@pytest.fixture()
def active_bf12_v6(
    lane12a_env: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> ctypes.CDLL:
    monkeypatch.setenv("VLLM_NEMOCHONK_BF12_UNPACK_LIB", str(lane12a_env["host_so"]))
    monkeypatch.setenv("VLLM_NEMOCHONK_FUSED_ROCE_LIB", str(lane12a_env["frwr_so"]))
    monkeypatch.setenv("VLLM_NEMOCHONK_SM121_TMA", "1")
    monkeypatch.setenv("VLLM_NEMOCHONK_SM121_TMA_BF12_TC", "1")
    monkeypatch.setenv("VLLM_NEMOCHONK_BF12_FUSED_CLAMPED_RELU2", "1")
    bf12_mod.reset_bf12_unpack_gemm_lib_cache()
    frwr_mod.reset_fused_roce_wr_lib_cache()
    lib = bf12_mod.load_bf12_unpack_gemm_lib()
    assert lib is not None
    lib.bf12ug_host_last_tc_tma_stats.argtypes = [
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
    ]
    lib.bf12ug_host_last_tc_tma_stats.restype = None
    yield lib
    bf12_mod.reset_bf12_unpack_gemm_lib_cache()
    frwr_mod.reset_fused_roce_wr_lib_cache()


def _get_tma_stats(lib: ctypes.CDLL) -> tuple[int, int, int, int, int]:
    c0 = ctypes.c_int64(0)
    c1 = ctypes.c_int64(0)
    c2 = ctypes.c_int64(0)
    c3 = ctypes.c_int64(0)
    c4 = ctypes.c_int64(0)
    lib.bf12ug_host_last_tc_tma_stats(
        ctypes.byref(c0),
        ctypes.byref(c1),
        ctypes.byref(c2),
        ctypes.byref(c3),
        ctypes.byref(c4),
    )
    return (int(c0.value), int(c1.value), int(c2.value), int(c3.value), int(c4.value))


# ===========================================================================
# 1. ABI v6, SM121a TMA Capability & Launch-Bounds / Single-`__syncthreads()` Audit
# ===========================================================================


def test_abi_v6_backward_symbols_cudacc_typecheck_and_smem_budget(
    lane12a_env: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Verify all `__launch_bounds__(T, B)` across `csrc/*.cu` satisfy `T * B <= 1536` (`>= 64` regs/thread):
    checked_lb = wave9.audit_all_csrc_launch_bounds_64regs(CSRC_DIR)
    assert checked_lb >= 45

    # 2. Verify CUDA-runtime stub AST typecheck under `-D__CUDACC__=1 -D__CUDA_ARCH__=1210`
    #    (both `cudaLaunchKernelEx` and `<<<...>>>` launch branches):
    cxx = lane12a_env["cxx"]
    td: Path = lane12a_env["td"]
    inc_dir = td / "cudacc_stub_inc"
    inc_dir.mkdir(parents=True, exist_ok=True)
    stub = wave9._CUDA_WAVE9_TYPECHECK_STUB_H + "\n" + r"""
enum cudaMemcpyKind { cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2 };
inline cudaError_t cudaMemcpyAsync(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
inline uint32_t __byte_perm(uint32_t a, uint32_t b, uint32_t s) { (void)s; return a ^ b; }
inline size_t __cvta_generic_to_shared(const void* p) { return reinterpret_cast<uintptr_t>(p); }
inline uint32_t __ballot_sync(uint32_t, int pred) { return pred ? 1u : 0u; }
inline int __popc(uint32_t x) { return __builtin_popcount(x); }
template <typename T> inline T __shfl_sync(uint32_t, T v, int, int = 32) { return v; }
template <typename T> inline T __shfl_up_sync(uint32_t, T v, unsigned int, int = 32) { return v; }
template <typename T> inline T __shfl_xor_sync(uint32_t, T v, int, int = 32) { return v; }
template <typename T> inline T __ldg(const T* p) { return *p; }
inline int max(int a, int b) { return a > b ? a : b; }
inline int min(int a, int b) { return a < b ? a : b; }
using std::fabsf;
using std::fmaxf;
using std::fminf;
"""
    (inc_dir / "cuda_runtime.h").write_text(stub, encoding="utf-8")
    (inc_dir / "cuda.h").write_text(stub, encoding="utf-8")
    (inc_dir / "cuda_bf16.h").write_text(wave9._CUDA_BF16_STUB_H, encoding="utf-8")

    raw_src = (CSRC_DIR / "bf12_unpack_gemm.cu").read_text(encoding="utf-8")
    sanitized = wave9._strip_ptx_asm_preserving_operands(raw_src)

    def _repl_chev(m: re.Match[str]) -> str:
        fn = m.group(1)
        voids = ", ".join(f"(void)({p.strip()})" for p in m.group(2).split(",") if p.strip())
        return f"({voids}, {fn})("

    sanitized = re.sub(
        r"([A-Za-z_][A-Za-z0-9_]*(?:<[^<>]*>)?)\s*<<<([^<>]*?)>>>\s*\(",
        _repl_chev,
        sanitized,
    )
    dev_cpp = td / "bf12_v6_cudacc_stub_check.cpp"
    dev_cpp.write_text(sanitized, encoding="utf-8")
    for extra in (["-DBF12UG_HAS_LAUNCH_EX=1"], []):
        subprocess.run(
            [
                cxx,
                "-fsyntax-only",
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-D__CUDACC__=1",
                "-D__CUDA_ARCH__=1210",
                *extra,
                "-I",
                str(inc_dir),
                "-I",
                str(CSRC_DIR),
                "-Wall",
                "-Wextra",
                "-Werror",
                str(dev_cpp),
            ],
            check=True,
        )

    # 3. Verify `bf12_tc_gemm_m17_128_tma_kernel` contains ONLY ONE `__syncthreads()` (at CTA init!):
    code_only = wave9._strip_cpp_comments(raw_src)
    m_start = code_only.index("void bf12_tc_gemm_m17_128_tma_kernel(")
    m_end = code_only.index("struct alignas(16) Bf12TcV6FallbackSmem", m_start)
    tma_kernel_body = code_only[m_start:m_end]
    assert tma_kernel_body.count("__syncthreads()") == 1, (
        f"Expected exactly 1 CTA-init __syncthreads() in bf12_tc_gemm_m17_128_tma_kernel, "
        f"found {tma_kernel_body.count('__syncthreads()')}"
    )
    assert "math_warps_sync_256()" in tma_kernel_body
    assert "cp_async_bulk_g2s_evict_first(" in tma_kernel_body
    assert "tma_fence_acq_rel_cta()" in tma_kernel_body
    assert "tma_fence_view_async_shared()" in tma_kernel_body

    # 4. Verify `bf12ug_abi_version() == 6`, `bf12ug_has_sm121_tma()`, `sizeof(Bf12TcTmaSmem) == 86560`,
    #    and 100% backward compatibility with all `v3`/`v4`/`v5`/`v6` C entrypoints:
    for so_key, exp_has_tma in (("host_so", True), ("sm121_so", True), ("sm89_so", False)):
        monkeypatch.setenv("VLLM_NEMOCHONK_BF12_UNPACK_LIB", str(lane12a_env[so_key]))
        bf12_mod.reset_bf12_unpack_gemm_lib_cache()
        lib = bf12_mod.load_bf12_unpack_gemm_lib()
        assert lib is not None
        assert bf12_mod.bf12ug_loaded_abi() == 6
        assert bf12_mod.bf12ug_has_sm121_tma() is exp_has_tma
        assert int(lib.bf12ug_tc_tma_smem_bytes()) == 86560
        for sym in (
            "bf12ug_abi_version",
            "bf12ug_has_sm121_tma",
            "bf12ug_last_tc_used_tma",
            "bf12ug_tc_tma_smem_bytes",
            "bf12ug_workspace_bytes",
            "bf12ug_unpack_csr_to_bf16",
            "bf12ug_unpack_colskip_to_bf16_nk",
            "bf12ug_colskip_gemv",
            "bf12ug_tc_gemm_m17_128",
            "bf12ug_tc_gemm_m17_128_v6",
            "bf12ug_gemv_m1_16",
            "bf12ug_gemv_m1_16_v4",
            "bf12ug_gemv_m1_16_v5",
            "bf12ug_gemv_m1_16_fused_v5",
            "bf12ug_gemv_m1_16_tail_bf16_v5",
            "bf12ug_gemv_m1_16_fp8_kv_v5",
            "bf12ug_gemv_m1_16_v6",
        ):
            assert hasattr(lib, sym), f"Missing C entrypoint {sym} in {so_key}"


# ===========================================================================
# 2. `8 + 1` Warp-Specialized 1D TMA `bf12_tc_gemm_m17_128_tma_kernel` `0-ULP`
# ===========================================================================


@pytest.mark.parametrize("n_rows", [144, 1024, 5632, 7552])
def test_tma_tc_gemm_0ulp_across_m_shapes_tail_n_and_csr_mod4(
    n_rows: int,
    lane12a_env: dict[str, Any],
    active_bf12_v6: ctypes.CDLL,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    b12x_mod = lane12a_env["b12x_mod"]
    k_cols = 256 if n_rows >= 5632 else 384  # >= 2..3 128-col K-chunks -> exercises 2-stage mbar reuse!
    _, packed, lut_u32, w_dense_only = _pack_bf12_with_explicit_csr_mod4(
        b12x_mod, n_rows, k_cols, seed=12000 + n_rows
    )
    g = torch.Generator(device="cpu").manual_seed(22000 + n_rows)
    bias = (torch.randn((n_rows,), generator=g, dtype=torch.float32) * 0.1).to(torch.bfloat16).contiguous()

    m_list = (
        [1, 4, 16, 17, 24, 32, 48, 63, 64, 65, 96, 128]
        if n_rows in (144, 1024)
        else [17, 32, 64, 65, 128]
    )
    x_max = (torch.randn((128, k_cols), generator=g, dtype=torch.float32) * 0.8).to(torch.bfloat16).contiguous()

    ref_f32_max, ref_u16_max = _tc_bf12_csr_reference_fp32_bf16(
        x_max,
        w_dense_only,
        packed.csr_row_ptr,
        packed.csr_col_val,
        bias_bf16=bias,
    )

    for m in m_list:
        xm = x_max[:m].contiguous()
        assert (xm.data_ptr() & 15) == 0
        assert (packed.packed_dense.data_ptr() & 15) == 0

        out_tma = torch.empty((m, n_rows), dtype=torch.bfloat16)
        out_f32_tma = torch.empty((m, n_rows), dtype=torch.float32)

        monkeypatch.setenv("VLLM_NEMOCHONK_SM121_TMA_BF12_TC", "1")
        got_tma = bf12_mod.apply_bf12_tc_gemm_m17_128(
            packed,
            xm,
            bias=bias,
            lut_u32=lut_u32,
            out=out_tma,
            out_f32=out_f32_tma,
        )
        assert got_tma is not None
        assert int(active_bf12_v6.bf12ug_last_tc_used_tma()) == 1
        g2s_calls, g2s_bytes, evict_bytes, mbar_waits, _ = _get_tma_stats(active_bf12_v6)
        assert g2s_calls > 0 and g2s_bytes > 0 and evict_bytes > 0 and mbar_waits > 0

        # Exact `0-ULP` match vs independent Tensor-Core MMA FP32 & BF16 reference (and batch-invariant vs M=128):
        np.testing.assert_array_equal(
            out_f32_tma.view(torch.uint32).numpy(),
            ref_f32_max[:m].view(np.uint32),
        )
        np.testing.assert_array_equal(
            out_tma.view(torch.uint16).numpy(),
            ref_u16_max[:m],
        )

        # Toggle fallback (`VLLM_NEMOCHONK_SM121_TMA_BF12_TC="0"`) -> `0-ULP` bitwise identical:
        out_fb = torch.empty((m, n_rows), dtype=torch.bfloat16)
        out_f32_fb = torch.empty((m, n_rows), dtype=torch.float32)
        monkeypatch.setenv("VLLM_NEMOCHONK_SM121_TMA_BF12_TC", "0")
        bf12_mod.apply_bf12_tc_gemm_m17_128(
            packed,
            xm,
            bias=bias,
            lut_u32=lut_u32,
            out=out_fb,
            out_f32=out_f32_fb,
        )
        assert int(active_bf12_v6.bf12ug_last_tc_used_tma()) == 0
        assert torch.equal(out_tma.view(torch.uint16), out_fb.view(torch.uint16))
        assert torch.equal(out_f32_tma.view(torch.uint32), out_f32_fb.view(torch.uint32))


def test_tma_alignment_precondition_fallbacks_and_l2_byte_range_policy(
    lane12a_env: dict[str, Any],
    active_bf12_v6: ctypes.CDLL,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    b12x_mod = lane12a_env["b12x_mod"]
    n_rows, k_cols, m = 144, 384, 33
    _, packed, lut_u32, w_dense_only = _pack_bf12_with_explicit_csr_mod4(
        b12x_mod, n_rows, k_cols, seed=31337
    )
    g = torch.Generator(device="cpu").manual_seed(31338)
    x_aligned = (torch.randn((m, k_cols), generator=g, dtype=torch.float32) * 0.7).to(torch.bfloat16).contiguous()

    # 1. Partial byte-range L2 prefetch (`l2_prefetched_bytes = 4 * 3 * 3072 = 36,864 B` -> first 4 of 9 N-tiles):
    kc_count = k_cols // 128  # 3
    head_bytes = 4 * kc_count * 3072
    out_ref = torch.empty((m, n_rows), dtype=torch.bfloat16)
    bf12_mod.apply_bf12_tc_gemm_m17_128(
        packed,
        x_aligned,
        lut_u32=lut_u32,
        out=out_ref,
        l2_prefetched_bytes=head_bytes,
    )
    assert int(active_bf12_v6.bf12ug_last_tc_used_tma()) == 1
    _, g2s_bytes, evict_bytes, _, _ = _get_tma_stats(active_bf12_v6)
    # 9 total N-tiles across 2 N-CTAs (`grid_n = ceil(144 / 128) = 2`) and 3 K-chunks:
    # 4 protected W-tiles + 5 evict_first W-tiles (`5 * 3 * 3072 = 46,080 B`),
    # plus `grid_n = 2` CTAs each loading `m * kc_count * 256 B` of `X`:
    grid_n = (n_rows + 127) // 128
    assert evict_bytes == 5 * kc_count * 3072
    assert g2s_bytes == 9 * kc_count * 3072 + grid_n * m * kc_count * 256

    # 2. Unaligned `x_bf16 + 1` (`+2 B` offset -> `(ptr & 15) == 2 != 0`) -> instant fallback, `0-ULP` identical:
    raw_buf = torch.empty((m * k_cols + 1,), dtype=torch.bfloat16)
    assert (raw_buf.data_ptr() & 15) == 0
    x_unaligned = raw_buf[1:].view(m, k_cols)
    x_unaligned.copy_(x_aligned)
    assert (x_unaligned.data_ptr() & 15) == 2

    out_unaligned = torch.empty((m, n_rows), dtype=torch.bfloat16)
    bf12_mod.apply_bf12_tc_gemm_m17_128(
        packed,
        x_unaligned,
        lut_u32=lut_u32,
        out=out_unaligned,
    )
    assert int(active_bf12_v6.bf12ug_last_tc_used_tma()) == 0
    assert torch.equal(out_ref.view(torch.uint16), out_unaligned.view(torch.uint16))

    # 3. Odd `full_k` (`(full_k & 7) != 0`) and odd `slice_col_offset` (`(slice_col_offset & 7) != 0`) fallbacks:
    x_odd_fullk = torch.zeros((m, k_cols + 4), dtype=torch.bfloat16)
    x_odd_fullk[:, 2 : 2 + k_cols].copy_(x_aligned)
    out_odd = bf12_mod.apply_bf12_fused_rmsnorm_slice_tc_m17_128(
        packed,
        x_odd_fullk,
        slice_col_offset=2,
        lut_u32=lut_u32,
    )
    assert out_odd is not None
    assert int(active_bf12_v6.bf12ug_last_tc_used_tma()) == 0
    assert torch.equal(out_ref.view(torch.uint16), out_odd.view(torch.uint16))

    # 4. Global `VLLM_NEMOCHONK_SM121_TMA="0"` fallback:
    monkeypatch.setenv("VLLM_NEMOCHONK_SM121_TMA", "0")
    out_g0 = bf12_mod.apply_bf12_tc_gemm_m17_128(packed, x_aligned, lut_u32=lut_u32)
    assert out_g0 is not None
    assert int(active_bf12_v6.bf12ug_last_tc_used_tma()) == 0
    assert torch.equal(out_ref.view(torch.uint16), out_g0.view(torch.uint16))

    _, ref_u16 = _tc_bf12_csr_reference_fp32_bf16(
        x_aligned, w_dense_only, packed.csr_row_ptr, packed.csr_col_val
    )
    np.testing.assert_array_equal(out_ref.view(torch.uint16).numpy(), ref_u16)


# ===========================================================================
# 3. Fused `RMSNorm(1536) + slice(512) + up_proj + residual_add` & RoCE Doorbell (`M = 1..128`)
# ===========================================================================


@pytest.mark.parametrize("n_rows", [144, 1024, 5632])
def test_fused_rmsnorm_slice_up_proj_residual_and_roce_doorbell_m1_to_128(
    n_rows: int,
    lane12a_env: dict[str, Any],
    active_bf12_v6: ctypes.CDLL,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    b12x_mod = lane12a_env["b12x_mod"]
    full_k, k_shard, tp_rank = 1536, 512, 1
    slice_off = tp_rank * k_shard  # 512
    _, packed, lut_u32, w_dense_only = _pack_bf12_with_explicit_csr_mod4(
        b12x_mod, n_rows, k_shard, seed=44000 + n_rows
    )
    cache = bf12_mod.ensure_bf12_aot_gemv_cache(packed, lut_u32=lut_u32)

    g = torch.Generator(device="cpu").manual_seed(45000 + n_rows)
    x_full_128 = (torch.randn((128, full_k), generator=g, dtype=torch.float32) * 0.9).to(torch.bfloat16).contiguous()
    rms_w = (0.75 + 0.5 * torch.rand((full_k,), generator=g, dtype=torch.float32)).to(torch.bfloat16).contiguous()
    res_128 = (torch.randn((128, n_rows), generator=g, dtype=torch.float32) * 0.4).to(torch.bfloat16).contiguous()
    bias = (torch.randn((n_rows,), generator=g, dtype=torch.float32) * 0.05).to(torch.bfloat16).contiguous()
    eps = 1e-5

    normed_128 = _rmsnorm_32lane_butterfly_bf16(x_full_128, rms_w, eps=eps)
    sliced_128 = normed_128[:, slice_off : slice_off + k_shard].contiguous()
    ref_f32_128, ref_u16_128 = _tc_bf12_csr_reference_fp32_bf16(
        sliced_128,
        w_dense_only,
        packed.csr_row_ptr,
        packed.csr_col_val,
        bias_bf16=bias,
        residual_add_bf16=res_128,
    )

    # SparkNet simulated mapped memory (`counters`, `send[0..1]`, `ctrl`):
    slot_bytes = ((128 * n_rows * 2 + 255) // 256) * 256
    region = np.zeros((2 * slot_bytes + 256,), dtype=np.uint8)
    counters = np.zeros((8,), dtype=np.int32)
    counters[0] = 41  # next seq = 42 (slot 0), then 43 (slot 1), etc.
    send_off = 0
    ctrl_off = 2 * slot_bytes
    stage_idx = 2
    rung_idx = 3
    single_lane_max = 65536

    m_cases = [17, 24, 32, 48, 63, 64, 65, 96, 128] if n_rows != 5632 else [17, 63, 64, 65, 128]
    for step_i, m in enumerate(m_cases):
        counters[0] = 100 + step_i
        expected_seq = int(counters[0]) + 1
        slot = expected_seq & 1
        also_write = step_i & 1
        out_dram = torch.full((m, n_rows), -1.0, dtype=torch.bfloat16).contiguous()
        out_f32 = torch.empty((m, n_rows), dtype=torch.float32)

        c_roce = bf12_mod.CBf12RoceDoorbellArgs(
            counters=ctypes.c_void_p(counters.ctypes.data),
            region_base=int(region.ctypes.data),
            send_off=send_off,
            ctrl_off=ctrl_off,
            slot_bytes=slot_bytes,
            stage_idx=stage_idx,
            rung_idx=rung_idx,
            single_lane_max_bytes=single_lane_max,
            also_write_out_bf16=also_write,
            enable_pdl=1,
            reserved0=0,
        )

        rc = int(
            active_bf12_v6.bf12ug_tc_gemm_m17_128_v6(
                ctypes.c_void_p(x_full_128[:m].data_ptr()),
                full_k,
                slice_off,
                ctypes.c_void_p(rms_w.data_ptr()),
                ctypes.c_float(eps),
                ctypes.c_void_p(cache.packed_dense_ptr),
                ctypes.c_void_p(cache.csr_row_ptr_ptr),
                ctypes.c_void_p(cache.csr_col_val_ptr),
                ctypes.c_void_p(bias.data_ptr()),
                ctypes.c_void_p(res_128[:m].data_ptr()),
                ctypes.c_void_p(out_dram.data_ptr() if also_write else 0),
                ctypes.c_void_p(out_f32.data_ptr()),
                m,
                n_rows,
                k_shard,
                cache.nnz,
                cache.lut0,
                cache.lut1,
                cache.lut2,
                cache.lut3,
                0,
                ctypes.c_float(0.0),
                ctypes.byref(c_roce),
                ctypes.c_void_p(0),
            )
        )
        assert rc == 0
        assert int(active_bf12_v6.bf12ug_last_tc_used_tma()) == 1

        # Verify `gridDim.x * gridDim.y` modulo-resetting arrival counter wrapped cleanly back to 0:
        exp_grid_x = (n_rows + 127) // 128
        exp_grid_y = (m + 63) // 64
        _, _, _, _, roce_ctas = _get_tma_stats(active_bf12_v6)
        assert roce_ctas == exp_grid_x * exp_grid_y
        assert int(counters[stage_idx]) == 0, f"stage counter failed to modulo-reset: {counters[stage_idx]}"
        assert int(counters[rung_idx]) == expected_seq

        ctrl_u32 = np.frombuffer(region[ctrl_off : ctrl_off + 32], dtype=np.uint32)
        nbytes = m * n_rows * 2
        exp_raw = nbytes | (0x40000000 if nbytes <= single_lane_max else 0)
        assert int(ctrl_u32[0]) == expected_seq
        assert int(ctrl_u32[1]) == exp_raw
        assert int(ctrl_u32[4 + slot]) == exp_raw

        slot_off = send_off + slot * slot_bytes
        send_u16 = np.frombuffer(
            region[slot_off : slot_off + nbytes], dtype=np.uint16
        ).reshape(m, n_rows)
        np.testing.assert_array_equal(send_u16, ref_u16_128[:m])
        np.testing.assert_array_equal(
            out_f32.view(torch.uint32).numpy(),
            ref_f32_128[:m].view(np.uint32),
        )
        if also_write:
            np.testing.assert_array_equal(out_dram.view(torch.uint16).numpy(), ref_u16_128[:m])

    # Also verify Python `apply_registered_fused_latent_moe_up` and `nemochonk_bf12_roce_exit_linear`
    # route `M = 17..128` seamlessly through `bf12ug_tc_gemm_m17_128_v6` BOTH without and with a doorbell handle:
    class _FakeNorm(nn.Module):
        def __init__(self, w: torch.Tensor) -> None:
            super().__init__()
            self.weight = nn.Parameter(w, requires_grad=False)
            self.variance_epsilon = eps

    class _FakeUpProj(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self._bf12_csr_weight = packed
            self._bf12_lut_u32 = lut_u32
            self._bf12_aot_gemv_cache = cache
            self._bf12_orig_shape = (n_rows, k_shard)
            self.tp_size = 3
            self.tp_rank = tp_rank
            self.input_is_parallel = False
            self.bias = nn.Parameter(bias, requires_grad=False)
            self.skip_bias_add = False

    class _FakeLatentMoE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.routed_expert_norm = _FakeNorm(rms_w)
            self.routed_expert_up_proj = _FakeUpProj()
            self.reduce_combined = False
            self.uses_wide_residual = True
            self.up_sharded = True

    moe = _FakeLatentMoE()
    moe_id = bf12_mod.register_latent_moe_layer(moe)

    # (a) Without SparkNet handle (`begin_bf12_fused_roce_doorbell_op` returns None in 0.3.0 for M > 16):
    #     Still fuses 1-launch `RMSNorm + slice + TMA TC GEMM + residual_add`!
    m_py = 65
    got_py = bf12_mod.apply_registered_fused_latent_moe_up(
        moe_id,
        _as_mock_cuda_bf16(x_full_128[:m_py]),
        shared_output=_as_mock_cuda_bf16(res_128[:m_py]),
    )
    assert int(active_bf12_v6.bf12ug_last_tc_used_tma()) == 1
    np.testing.assert_array_equal(
        got_py.as_subclass(torch.Tensor).view(torch.uint16).numpy(),
        ref_u16_128[:m_py],
    )

    # (b) With `begin_bf12_fused_roce_doorbell_op` returning a handle at `M = 65` (Lane 12C contract):
    committed: list[tuple[int, int]] = []
    sentinel_65 = torch.empty((m_py, n_rows), dtype=torch.bfloat16)
    counters[0] = 500
    fake_handle = SimpleNamespace(
        counters=torch.from_numpy(counters),
        region_base=int(region.ctypes.data),
        send_off=send_off,
        ctrl_off=ctrl_off,
        slot_bytes=slot_bytes,
        stage_idx=stage_idx,
        rung_idx=rung_idx,
        single_lane_max_bytes=single_lane_max,
    )
    fake_comm = SimpleNamespace(finish_direct_op=lambda: None)

    monkeypatch.setattr(
        frwr_mod,
        "begin_bf12_fused_roce_doorbell_op",
        lambda dev, *, m, hidden_size, for_mtp_norm=False, allow_cpu_for_sim=False: (
            fake_comm,
            fake_handle,
            sentinel_65,
            0,
            1,
        ),
    )
    monkeypatch.setattr(
        frwr_mod,
        "commit_bf12_fused_roce_doorbell_op",
        lambda dev, *, comm, handle, sentinel, stream_ptr, m, hidden_size: committed.append(
            (int(m), int(hidden_size))
        ),
    )

    got_roce_moe = bf12_mod.apply_registered_fused_latent_moe_up(
        moe_id,
        _as_mock_cuda_bf16(x_full_128[:m_py]),
        shared_output=_as_mock_cuda_bf16(res_128[:m_py]),
    )
    assert got_roce_moe.data_ptr() == sentinel_65.data_ptr()
    assert committed == [(m_py, n_rows)]
    assert int(counters[stage_idx]) == 0
    assert int(counters[rung_idx]) == 501
    send_moe_u16 = np.frombuffer(
        region[send_off + 1 * slot_bytes : send_off + 1 * slot_bytes + m_py * n_rows * 2],
        dtype=np.uint16,
    ).reshape(m_py, n_rows)
    np.testing.assert_array_equal(send_moe_u16, ref_u16_128[:m_py])

    # (c) `nemochonk_bf12_roce_exit_linear_bias` at `M = 65` via `tag_bf12_roce_exit_linear`:
    class _FakeExitLinear(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self._bf12_csr_weight = packed
            self._bf12_lut_u32 = lut_u32
            self._bf12_aot_gemv_cache = cache
            self._bf12_orig_shape = (n_rows, k_shard)

    exit_lin = _FakeExitLinear()
    bf12_mod.tag_bf12_roce_exit_linear(exit_lin, enabled=True)
    committed.clear()
    counters[0] = 501  # next seq = 502 -> slot 0
    got_exit = bf12_mod.apply_bf12_linear_if_packed(
        exit_lin,
        _as_mock_cuda_bf16(sliced_128[:m_py]),
        bias=bias,
    )
    assert got_exit is not None and got_exit.data_ptr() == sentinel_65.data_ptr()
    assert committed == [(m_py, n_rows)]
    assert int(counters[stage_idx]) == 0
    assert int(counters[rung_idx]) == 502
    _, ref_exit_u16 = _tc_bf12_csr_reference_fp32_bf16(
        sliced_128[:m_py],
        w_dense_only,
        packed.csr_row_ptr,
        packed.csr_col_val,
        bias_bf16=bias,
    )
    send_exit_u16 = np.frombuffer(
        region[send_off : send_off + m_py * n_rows * 2],
        dtype=np.uint16,
    ).reshape(m_py, n_rows)
    np.testing.assert_array_equal(send_exit_u16, ref_exit_u16)


# ===========================================================================
# 4. Exhaustive `65,536` BF16 `clamped_relu2` Bit Patterns & `ClampedReLU2FeedForward` Hook
# ===========================================================================


def test_exhaustive_65536_bf16_clamped_relu2_bit_patterns_v6_gemv_and_tma_tc(
    lane12a_env: dict[str, Any],
    active_bf12_v6: ctypes.CDLL,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prove `0-ULP` across ALL 65,536 BF16 bit patterns (`0x0000..0xFFFF`) on `gemv_v6` & `tc_gemm_v6`."""
    b12x_mod = lane12a_env["b12x_mod"]
    ref_cdll = lane12a_env["ref_cdll"]

    # Shape `[M, N]`: 64 x 1024 = 65,536 elements!
    # With `W = 0` (`[N=1024, K=128]` all `+0.0`, `nnz = 0`) and `x = 0` (`sum = 0.0f`),
    # `f32_to_bf16_rn(0.0f) == 0x0000`. Wait: `0.0f + (-0.0f)` in IEEE-754 RNE is `+0.0f`, while every
    # non-zero finite, +/-Inf, and NaN `b` satisfies `f32_to_bf16_rn(0.0f + bf16_to_f32(b)) == b`!
    # Even better: with `W[n, 0] = 1.0` (`[N=256, K=128]` where col 0 is `1.0` and cols `1..127` are `+0.0`)
    # and `x[m, 0] = pattern_bf16`, `1.0f * (-0.0f) + 0.0f = +0.0f`, and to hit `-0.0` (`0x8000`) directly as
    # `sum` we ALSO test `W_neg` (`W[n, :] = -0.0` / `-1.0 * (+0.0)` with `residual_add` or `x * (-1.0)`),
    # AND test all `65,536` bit patterns `[0..65535]` fed as `256` batches of `N = 256` bias / activation values!
    n_rows, k_cols = 1024, 128
    w_col0_one = torch.zeros((n_rows, k_cols), dtype=torch.bfloat16)
    w_col0_one[:, 0] = 1.0
    packed = b12x_mod.pack_bf12_csr_weight(w_col0_one.contiguous())
    lut_u32 = bf12_mod.pack_exp_lut_u32(packed.exp_lut)

    all_u16 = np.arange(65536, dtype=np.uint16)
    clamp_scale = 16.0
    ref_u16 = np.empty(65536, dtype=np.uint16)
    ref_f32 = np.empty(65536, dtype=np.float32)
    ref_cdll.eval_clamped_relu2_array(
        ctypes.c_void_p(all_u16.ctypes.data),
        ctypes.c_void_p(ref_u16.ctypes.data),
        ctypes.c_void_p(ref_f32.ctypes.data),
        ctypes.c_size_t(65536),
        ctypes.c_float(clamp_scale),
    )

    # Also verify all 65,282 non-NaN BF16 values match PyTorch `_reference_clamped_relu2_torch` bit-for-bit:
    torch_all = torch.from_numpy(all_u16.copy()).view(torch.bfloat16)
    torch_ref_u16 = (
        bf12_mod._reference_clamped_relu2_torch(torch_all, clamp_scale)
        .view(torch.uint16)
        .numpy()
    )
    non_nan_mask = (all_u16 & np.uint16(0x7FFF)) <= np.uint16(0x7F80)
    assert int(np.sum(non_nan_mask)) == 65282
    np.testing.assert_array_equal(ref_u16[non_nan_mask], torch_ref_u16[non_nan_mask])

    # 1. Feed all 65,536 BF16 bit patterns (`0x0000..0xFFFF`) without cross-column `0.0f * NaN`
    #    contamination: use `W = +0.0` (`[N=1024, K=128]`), `x = -0.0` (`0x8000`, so `acc = -0.0f` and
    #    `-0.0f + bf16_to_f32(b) == bf16_to_f32(b)` for EVERY BF16 `b`, including `-0.0` and `+0.0`!),
    #    sweeping `64` bias chunks of `N = 1024` = `65,536` patterns across:
    #    - `bf12ug_tc_gemm_m17_128_v6` (`M = 17`, TMA ON)
    #    - `bf12ug_tc_gemm_m17_128_v6` (`M = 17`, TMA OFF fallback)
    #    - `bf12ug_gemv_m1_16_v6` (`M = 1`)
    w_zero = torch.zeros((n_rows, k_cols), dtype=torch.bfloat16).contiguous()
    packed_zero = b12x_mod.pack_bf12_csr_weight(w_zero)
    lut_zero = bf12_mod.pack_exp_lut_u32(packed_zero.exp_lut)

    x_neg_zero_17 = torch.full((17, k_cols), 0x8000, dtype=torch.uint16).view(torch.bfloat16).contiguous()
    x_neg_zero_1 = torch.full((1, k_cols), 0x8000, dtype=torch.uint16).view(torch.bfloat16).contiguous()

    got_tma_all = np.empty((64, n_rows), dtype=np.uint16)
    got_fb_all = np.empty((64, n_rows), dtype=np.uint16)
    got_gemv_all = np.empty((64, n_rows), dtype=np.uint16)
    unfused_then_relu2_all = np.empty((64, n_rows), dtype=np.uint16)

    for blk in range(64):
        b_u16 = all_u16[blk * n_rows : (blk + 1) * n_rows].copy()
        b_bf16 = torch.from_numpy(b_u16).view(torch.bfloat16).contiguous()

        # Unfused baseline (`w1` with `relu2_clamp_scale=0` -> standalone `mistral_clamped_relu2_f32`):
        monkeypatch.setenv("VLLM_NEMOCHONK_SM121_TMA_BF12_TC", "1")
        y_unfused = torch.empty((17, n_rows), dtype=torch.bfloat16)
        bf12_mod.apply_bf12_tc_gemm_m17_128(
            packed_zero, x_neg_zero_17, bias=b_bf16, lut_u32=lut_zero, out=y_unfused
        )
        uf_in = np.ascontiguousarray(y_unfused[0].view(torch.uint16).numpy())
        uf_out = np.empty_like(uf_in)
        ref_cdll.eval_clamped_relu2_array(
            ctypes.c_void_p(uf_in.ctypes.data),
            ctypes.c_void_p(uf_out.ctypes.data),
            ctypes.c_void_p(0),
            ctypes.c_size_t(n_rows),
            ctypes.c_float(clamp_scale),
        )
        unfused_then_relu2_all[blk] = uf_out

        # Fused `bf12ug_tc_gemm_m17_128_v6` (TMA ON):
        y_tma = bf12_mod.apply_bf12_fused_clamped_relu2_w1(
            packed_zero, x_neg_zero_17, clamp_scale=clamp_scale, bias=b_bf16, lut_u32=lut_zero
        )
        assert y_tma is not None
        assert int(active_bf12_v6.bf12ug_last_tc_used_tma()) == 1
        assert torch.equal(y_tma[0].view(torch.uint16), y_tma[16].view(torch.uint16))
        got_tma_all[blk] = y_tma[0].view(torch.uint16).numpy()

        # Fused `bf12ug_tc_gemm_m17_128_v6` (TMA OFF):
        monkeypatch.setenv("VLLM_NEMOCHONK_SM121_TMA_BF12_TC", "0")
        y_fb = bf12_mod.apply_bf12_fused_clamped_relu2_w1(
            packed_zero, x_neg_zero_17, clamp_scale=clamp_scale, bias=b_bf16, lut_u32=lut_zero
        )
        assert y_fb is not None
        assert int(active_bf12_v6.bf12ug_last_tc_used_tma()) == 0
        got_fb_all[blk] = y_fb[0].view(torch.uint16).numpy()

        # Fused `bf12ug_gemv_m1_16_v6` (`M = 1`):
        y_gemv = bf12_mod.apply_bf12_fused_clamped_relu2_w1(
            packed_zero, x_neg_zero_1, clamp_scale=clamp_scale, bias=b_bf16, lut_u32=lut_zero
        )
        assert y_gemv is not None
        got_gemv_all[blk] = y_gemv[0].view(torch.uint16).numpy()

    # Exact `0-ULP` bitwise equality vs unfused `w1 -> clamped_relu2` across ALL 65,536 BF16 bit patterns:
    np.testing.assert_array_equal(got_tma_all.reshape(-1), unfused_then_relu2_all.reshape(-1))
    np.testing.assert_array_equal(got_fb_all.reshape(-1), unfused_then_relu2_all.reshape(-1))
    np.testing.assert_array_equal(got_gemv_all.reshape(-1), unfused_then_relu2_all.reshape(-1))

    # Exact `0-ULP` bitwise equality vs direct `ref_u16` & PyTorch across ALL 65,282 non-NaN patterns,
    # plus quieted-NaN bitwise match (`ref_u16 | 0x0040`) across all 254 NaN bit patterns:
    expected_all_65536 = np.where(non_nan_mask, ref_u16, ref_u16 | np.uint16(0x0040))
    np.testing.assert_array_equal(got_tma_all.reshape(-1), expected_all_65536)
    np.testing.assert_array_equal(got_fb_all.reshape(-1), expected_all_65536)
    np.testing.assert_array_equal(got_gemv_all.reshape(-1), expected_all_65536)

    # 2. Also verify the bias-free (`bias=None`) path across all 65,282 non-NaN BF16 bit patterns
    #    using `W = I_128` (zero NaNs in any row so `0.0f * x` never triggers `0.0f * NaN`):
    w_eye = torch.eye(128, dtype=torch.bfloat16).contiguous()
    packed_eye = b12x_mod.pack_bf12_csr_weight(w_eye)
    lut_eye = bf12_mod.pack_exp_lut_u32(packed_eye.exp_lut)
    safe_u16 = np.where(non_nan_mask, all_u16, np.uint16(0x0000))
    monkeypatch.setenv("VLLM_NEMOCHONK_SM121_TMA_BF12_TC", "1")
    got_nobias = np.empty((8, 64, 128), dtype=np.uint16)
    for blk in range(8):
        x_blk = (
            torch.from_numpy(safe_u16[blk * 8192 : (blk + 1) * 8192].reshape(64, 128).copy())
            .view(torch.bfloat16)
            .contiguous()
        )
        y_nb = bf12_mod.apply_bf12_fused_clamped_relu2_w1(
            packed_eye, x_blk, clamp_scale=clamp_scale, lut_u32=lut_eye
        )
        assert y_nb is not None
        assert int(active_bf12_v6.bf12ug_last_tc_used_tma()) == 1
        got_nobias[blk] = y_nb.view(torch.uint16).numpy()
    np.testing.assert_array_equal(got_nobias.reshape(-1)[non_nan_mask], ref_u16[non_nan_mask])
    assert packed is not None and lut_u32 is not None


def test_install_fused_clamped_relu2_w1_hook_dense_trunk_and_shared_experts_m1_to_160(
    lane12a_env: dict[str, Any],
    active_bf12_v6: ctypes.CDLL,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    b12x_mod = lane12a_env["b12x_mod"]
    ref_cdll = lane12a_env["ref_cdll"]

    standalone_relu2_calls: list[int] = []
    ar_calls: list[int] = []

    def _exact_standalone_relu2(x: torch.Tensor, scale: float) -> torch.Tensor:
        standalone_relu2_calls.append(int(x.reshape(-1, x.shape[-1]).shape[0]))
        u16_in = np.ascontiguousarray(
            x.as_subclass(torch.Tensor).detach().view(torch.uint16).cpu().numpy()
        )
        u16_out = np.empty_like(u16_in)
        ref_cdll.eval_clamped_relu2_array(
            ctypes.c_void_p(u16_in.ctypes.data),
            ctypes.c_void_p(u16_out.ctypes.data),
            ctypes.c_void_p(0),
            ctypes.c_size_t(u16_in.size),
            ctypes.c_float(float(scale)),
        )
        return torch.from_numpy(u16_out).view(torch.bfloat16)

    def _fake_ar(t: torch.Tensor) -> torch.Tensor:
        ar_calls.append(int(t.reshape(-1, t.shape[-1]).shape[0]))
        return t

    class _MockBF12Linear(nn.Module):
        def __init__(
            self,
            n_out: int,
            k_in: int,
            *,
            pack_bf12: bool = True,
            reduce_results: bool = False,
            with_bias: bool = False,
            seed: int = 1,
        ) -> None:
            super().__init__()
            self.output_size = n_out
            self.input_size = k_in
            self.reduce_results = reduce_results
            self.tp_size = 3
            self.skip_bias_add = False
            g = torch.Generator(device="cpu").manual_seed(seed)
            can_pack = pack_bf12 and (k_in % 128 == 0) and (n_out % 16 == 0)
            if can_pack:
                w, packed, lut_u32, w_do = _pack_bf12_with_explicit_csr_mod4(
                    b12x_mod, n_out, k_in, seed=seed
                )
            else:
                w = (
                    (torch.randn((n_out, k_in), generator=g, dtype=torch.float32) * 0.25)
                    .to(torch.bfloat16)
                    .contiguous()
                )
                packed, lut_u32, w_do = None, (0, 0, 0, 0), w
            self.w_full_ref = w
            self.w_dense_only_ref = w_do
            self.bias = (
                nn.Parameter(
                    (torch.randn((n_out,), generator=g, dtype=torch.float32) * 0.05)
                    .to(torch.bfloat16)
                    .contiguous(),
                    requires_grad=False,
                )
                if with_bias
                else None
            )
            if can_pack:
                self._bf12_csr_weight = packed
                self._bf12_lut_u32 = lut_u32
                self._bf12_aot_gemv_cache = bf12_mod.ensure_bf12_aot_gemv_cache(
                    packed, lut_u32=lut_u32
                )
                self._bf12_orig_shape = (n_out, k_in)
                self.weight = nn.Parameter(torch.empty((0,), dtype=torch.bfloat16), requires_grad=False)
            else:
                self.weight = nn.Parameter(w, requires_grad=False)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
            out = bf12_mod.apply_bf12_linear_if_packed(
                self, x, bias=self.bias, allow_cpu_for_sim=True
            )
            if out is None:
                w_ref = self.weight if self.weight.numel() > 0 else self.w_full_ref
                out = F.linear(x.as_subclass(torch.Tensor), w_ref, self.bias)
            if self.reduce_results and self.tp_size > 1:
                out = _fake_ar(out)
            return out, None

    class ClampedReLU2FeedForward(nn.Module):
        def __init__(
            self,
            hidden_size: int,
            inter_size: int,
            *,
            clamp_scale: float = 16.0,
            reduce_results: bool = True,
            pack_w1: bool = True,
            with_w1_bias: bool = False,
            seed: int = 100,
        ) -> None:
            super().__init__()
            self.clamp_scale = clamp_scale
            self.w1 = _MockBF12Linear(
                inter_size,
                hidden_size,
                pack_bf12=pack_w1,
                reduce_results=False,
                with_bias=with_w1_bias,
                seed=seed,
            )
            self.w2 = _MockBF12Linear(
                hidden_size,
                inter_size,
                pack_bf12=True,
                reduce_results=reduce_results,
                with_bias=False,
                seed=seed + 1,
            )

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            x, _ = self.w1(hidden_states)
            x = _exact_standalone_relu2(x, self.clamp_scale)
            x, _ = self.w2(x)
            return x

    class _ContainerModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            # Dense trunk FFN (`reduce_results=True`, tail `!valid_tile` `inter=144`)
            self.dense_mlp = ClampedReLU2FeedForward(
                256, 144, clamp_scale=16.0, reduce_results=True, pack_w1=True, with_w1_bias=True, seed=701
            )
            # MoE `shared_experts` (`reduce_results=False`, `inter=1024`)
            self.shared_experts = ClampedReLU2FeedForward(
                256, 1024, clamp_scale=16.0, reduce_results=False, pack_w1=True, with_w1_bias=False, seed=801
            )
            # Unpacked `w1` FFN (must fall back cleanly!)
            self.unpacked_mlp = ClampedReLU2FeedForward(
                256, 256, clamp_scale=16.0, reduce_results=True, pack_w1=False, seed=901
            )

    model = _ContainerModel()
    g = torch.Generator(device="cpu").manual_seed(20261230)
    x_160 = (torch.randn((160, 256), generator=g, dtype=torch.float32) * 0.7).to(torch.bfloat16).contiguous()

    # Capture unfused `0-ULP` baselines across all requested `M` BEFORE installing hook:
    all_m = [1, 4, 16, 17, 24, 32, 48, 63, 64, 65, 96, 128]
    ref_dense: dict[int, torch.Tensor] = {}
    ref_shared: dict[int, torch.Tensor] = {}
    for m in all_m:
        ref_dense[m] = model.dense_mlp(x_160[:m]).clone()
        ref_shared[m] = model.shared_experts(x_160[:m]).clone()

    # Install hook idempotently:
    assert bf12_mod.install_fused_clamped_relu2_w1_hook(root=model) is True
    assert bf12_mod.install_fused_clamped_relu2_w1_hook(root=model) is True

    # 1. `M = 1..128` on BF12-packed `w1`: `0` standalone `_clamped_relu2` calls and `0-ULP` bitwise parity!
    for m in all_m:
        standalone_relu2_calls.clear()
        ar_calls.clear()
        got_d = model.dense_mlp(x_160[:m])
        got_s = model.shared_experts(x_160[:m])
        assert standalone_relu2_calls == [], f"Unexpected standalone relu2 call at M={m}"
        assert ar_calls == [m], f"Dense FFN w2 TP all-reduce missing at M={m}"
        if m >= 17:
            assert int(active_bf12_v6.bf12ug_last_tc_used_tma()) == 1
        assert torch.equal(got_d.view(torch.uint16), ref_dense[m].view(torch.uint16)), f"Dense 0-ULP diff at M={m}"
        assert torch.equal(got_s.view(torch.uint16), ref_shared[m].view(torch.uint16)), f"Shared 0-ULP diff at M={m}"

    # 2. `M > 128` (`M = 160`): falls back cleanly to `orig_forward` (invoking standalone `_clamped_relu2` + AoT unpack `w1`):
    standalone_relu2_calls.clear()
    got_160 = model.shared_experts(x_160)
    assert standalone_relu2_calls == [160]
    assert got_160.shape == (160, 256)

    # 3. Non-BF12 `w1` (`model.unpacked_mlp`): falls back cleanly at `M = 8` and `M = 32`:
    standalone_relu2_calls.clear()
    _ = model.unpacked_mlp(x_160[:8])
    _ = model.unpacked_mlp(x_160[:32])
    assert standalone_relu2_calls == [8, 32]

    # 4. Env toggle `VLLM_NEMOCHONK_BF12_FUSED_CLAMPED_RELU2="0"`: falls back cleanly at `M = 4` and `M = 24`:
    monkeypatch.setenv("VLLM_NEMOCHONK_BF12_FUSED_CLAMPED_RELU2", "0")
    standalone_relu2_calls.clear()
    got_off_4 = model.dense_mlp(x_160[:4])
    got_off_24 = model.dense_mlp(x_160[:24])
    assert standalone_relu2_calls == [4, 24]
    assert torch.equal(got_off_4.view(torch.uint16), ref_dense[4].view(torch.uint16))
    assert torch.equal(got_off_24.view(torch.uint16), ref_dense[24].view(torch.uint16))

    # 5. Verify `torch.ops.spark_nemochonk.nemochonk_bf12_clamped_relu2_w1` FakeTensor shape propagation:
    monkeypatch.setenv("VLLM_NEMOCHONK_BF12_FUSED_CLAMPED_RELU2", "1")
    from torch._subclasses.fake_tensor import FakeTensorMode

    w1_id = int(model.shared_experts.w1._nemochonk_clamped_relu2_w1_id)
    with FakeTensorMode():
        fx_in = torch.empty((3, 9, 256), dtype=torch.bfloat16)
        fx_out = torch.ops.spark_nemochonk.nemochonk_bf12_clamped_relu2_w1(
            fx_in, w1_id, 16.0, 1024
        )
        assert fx_out.shape == (3, 9, 1024) and fx_out.dtype == torch.bfloat16
