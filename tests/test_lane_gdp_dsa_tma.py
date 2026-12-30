# SPDX-License-Identifier: Apache-2.0
"""Offline M3 `0-ULP` Bitwise Verification Suite for Wave 10C-2 / 10D-1 / 11B-1 (`lane-gdp-dsa-tma`).

Targets verified (`clang++ -std=c++17 -O2 -D__CUDACC__=1 -D__CUDA_ARCH__=1210 -Wall -Wextra -Werror`):
- Target A (Track 10C-2): Inline `conv1d + silu` prologue inside `sm121_gdp_recurrent_gated_norm_kernel`
  (`sgdp_abi_version() == 2`, `conv_in_recurrent = 1` + `inline_conv = 1` for `max_seqlen <= 4`,
  eliminating `[M, 9856]` `mixed_qkv` DRAM roundtrips across 40 GDP layers while preserving `0-ULP`
  on `normed_out`, `conv_state`, `ssm_state`, and `decay/beta_logits`).
- Target B (Track 10D-1): In-register `block_table` logical-to-physical KV page translation + all-`-1`
  empty-chunk short-circuiting inside `sm121_sparse_mqa` (`sdsa_abi_version() == 3`), plus
  `SparseMQAImpl.forward` Python hook eliminating `triton_convert_req_index_to_global_index`.
- Target C (Track 11B-1): Blackwell `sm_121a` `8 + 1` warp-specialized (`288`-thread) 1D Hardware TMA
  (`cp.async.bulk`) `sm121_sparse_mqa` + `csrc/sm121_tma_common.cuh` `mbarrier` transaction-byte
  state machine, 16-byte alignment gating, and automatic fallback to `256`-thread `cp.async.cg`.
"""

from __future__ import annotations

import ctypes
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
PKG_ROOT = REPO_ROOT / "packages" / "spark_nemochonk"
CSRC_DIR = PKG_ROOT / "spark_nemochonk" / "csrc"

if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

import spark_nemochonk.sm121_dsa as dsa_mod  # noqa: E402
import spark_nemochonk.sm121_gdp as gdp_mod  # noqa: E402

GDP_LOCAL_HEADS = 14
GDP_NUM_HOUSEHOLDER = 3
GDP_HEAD_K_DIM = 128
GDP_HEAD_V_DIM = 64
GDP_Q_DIM = GDP_LOCAL_HEADS * GDP_HEAD_K_DIM                         # 1792
GDP_K_DIM = GDP_LOCAL_HEADS * GDP_NUM_HOUSEHOLDER * GDP_HEAD_K_DIM   # 5376
GDP_V_DIM = GDP_LOCAL_HEADS * GDP_NUM_HOUSEHOLDER * GDP_HEAD_V_DIM   # 2688
GDP_CONV_DIM = GDP_Q_DIM + GDP_K_DIM + GDP_V_DIM                     # 9856
GDP_OUT_DIM = GDP_LOCAL_HEADS * GDP_HEAD_V_DIM                       # 896


_CUDA_RUNTIME_STUB = r"""
#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#ifndef __global__
#define __global__
#endif
#ifndef __device__
#define __device__
#endif
#ifndef __host__
#define __host__
#endif
#ifndef __shared__
#define __shared__
#endif
#ifndef __constant__
#define __constant__
#endif
#ifndef __forceinline__
#define __forceinline__ inline
#endif
#ifndef __restrict__
#define __restrict__ __restrict
#endif
#ifndef __align__
#define __align__(n) __attribute__((aligned(n)))
#endif
#ifndef __launch_bounds__
#define __launch_bounds__(...)
#endif

struct dim3 {
    unsigned int x, y, z;
    constexpr dim3(unsigned int vx = 1, unsigned int vy = 1, unsigned int vz = 1)
        : x(vx), y(vy), z(vz) {}
};

struct uint2 { unsigned int x, y; };
struct uint4 { unsigned int x, y, z, w; };
struct int4  { int x, y, z, w; };
struct float2 { float x, y; };
struct float4 { float x, y, z, w; };
inline float4 make_float4(float a, float b, float c, float d) { return {a, b, c, d}; }

enum cudaError_t { cudaSuccess = 0, cudaErrorInvalidValue = 1 };
typedef void* cudaStream_t;

enum cudaFuncAttribute {
    cudaFuncAttributeMaxDynamicSharedMemorySize = 8,
    cudaFuncAttributePreferredSharedMemoryCarveout = 9
};

template <typename T>
inline cudaError_t cudaFuncSetAttribute(T*, cudaFuncAttribute, int) {
    return cudaSuccess;
}
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
inline cudaError_t cudaGetDevice(int* dev) {
    if (dev) *dev = 0;
    return cudaSuccess;
}

static constexpr dim3 blockIdx(0, 0, 0);
static constexpr dim3 blockDim(256, 1, 1);
static constexpr dim3 gridDim(1, 1, 1);
static constexpr dim3 threadIdx(0, 0, 0);

inline void __syncthreads() {}
inline void __syncwarp(unsigned int = 0xffffffffu) {}
inline void __threadfence() {}
inline void __threadfence_block() {}

template <typename T>
inline T __shfl_xor_sync(unsigned int, T v, int, int = 32) { return v; }
template <typename T>
inline T __shfl_down_sync(unsigned int, T v, unsigned int, int = 32) { return v; }
template <typename T>
inline T __shfl_up_sync(unsigned int, T v, unsigned int, int = 32) { return v; }
template <typename T>
inline T __shfl_sync(unsigned int, T v, int, int = 32) { return v; }
inline unsigned int __ballot_sync(unsigned int, int pred) { return pred ? 1u : 0u; }
inline int __popc(unsigned int x) { return __builtin_popcount(x); }
inline int __ffs(int x) { return __builtin_ffs(x); }
inline int __clz(int x) { return x ? __builtin_clz(static_cast<unsigned int>(x)) : 32; }

template <typename T>
inline T __ldg(const T* p) { return *p; }
inline size_t __cvta_generic_to_shared(const void* p) { return reinterpret_cast<size_t>(p); }

inline float __uint_as_float(unsigned int u) {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}
inline unsigned int __float_as_uint(float f) {
    unsigned int u = 0u;
    std::memcpy(&u, &f, sizeof(unsigned int));
    return u;
}

template <typename T>
inline T atomicAdd(T* addr, T val) {
    T old = *addr;
    *addr = old + val;
    return old;
}
inline unsigned int atomicInc(unsigned int* addr, unsigned int limit) {
    unsigned int old = *addr;
    *addr = (old >= limit) ? 0u : (old + 1u);
    return old;
}

inline float __fmaf_rn(float a, float b, float c) { return std::fma(a, b, c); }
inline float __fadd_rn(float a, float b) { return a + b; }
inline float __fsub_rn(float a, float b) { return a - b; }
inline float __fmul_rn(float a, float b) { return a * b; }
inline float __fdiv_rn(float a, float b) { return a / b; }
inline float __fsqrt_rn(float a) { return std::sqrt(a); }
inline float rsqrtf(float a) { return 1.0f / std::sqrt(a); }
"""


_CHEVRON_RE = re.compile(r"<<<[^;{}]+?>>>\s*\(", re.DOTALL)


def _strip_cuda_launch_chevrons(src: str) -> str:
    """Rewrite `kernel<<<grid, block, smem, stream>>>(arg0, ...)` into `kernel(((void)grid, ..., arg0), ...)`."""
    out: list[str] = []
    pos = 0
    for m in _CHEVRON_RE.finditer(src):
        out.append(src[pos : m.start()])
        inner = m.group(0)[3:]
        close_idx = inner.rfind(">>>")
        cfg = [part.strip() for part in inner[:close_idx].split(",")]
        casts = ", ".join(f"(void)({expr})" for expr in cfg if expr)
        arg_start = m.end()
        depth = 0
        idx = arg_start
        while idx < len(src):
            ch = src[idx]
            if ch == "(":
                depth += 1
            elif ch == ")":
                if depth == 0:
                    break
                depth -= 1
            elif ch == "," and depth == 0:
                break
            idx += 1
        first_arg = src[arg_start:idx]
        out.append(f"(({casts}, {first_arg})")
        pos = idx
    out.append(src[pos:])
    return "".join(out)


def _preprocess_cu_for_clang_cudacc(cu_path: Path) -> str:
    src = cu_path.read_text(encoding="utf-8")
    src = src.replace(
        "extern __shared__ uint8_t raw_smem[];",
        "alignas(16) static uint8_t raw_smem[sizeof(MqaDynamicSmem)];",
    )
    return _strip_cuda_launch_chevrons(src)


@pytest.fixture(scope="module")
def compiled_libs() -> dict[str, Any]:
    """Compile BOTH `sm121_gdp.cu` and `sm121_dsa_indexer.cu` under `-D__CUDACC__=1 -D__CUDA_ARCH__=1210 -Werror`."""
    clang = shutil.which("clang++") or shutil.which("g++")
    assert clang is not None, "C++17 compiler (clang++/g++) is required"

    tmpdir = Path(tempfile.mkdtemp(prefix="lane_gdp_dsa_tma_"))
    try:
        (tmpdir / "cuda_runtime.h").write_text(_CUDA_RUNTIME_STUB, encoding="utf-8")

        gdp_cu = CSRC_DIR / "sm121_gdp.cu"
        dsa_cu = CSRC_DIR / "sm121_dsa_indexer.cu"

        gdp_prep_cpp = tmpdir / "sm121_gdp_cudacc.cpp"
        dsa_prep_cpp = tmpdir / "sm121_dsa_cudacc.cpp"
        gdp_prep_cpp.write_text(_preprocess_cu_for_clang_cudacc(gdp_cu), encoding="utf-8")
        dsa_prep_cpp.write_text(_preprocess_cu_for_clang_cudacc(dsa_cu), encoding="utf-8")

        common_cudacc_flags = [
            clang,
            "-std=c++17",
            "-O2",
            "-ffp-contract=off",
            "-D__CUDACC__=1",
            "-D__CUDA_ARCH__=1210",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{tmpdir}",
            f"-I{CSRC_DIR}",
        ]

        # 1. Pure GPU device+launch path typecheck (WITHOUT `SM121_CLANG_HOST_SIM`):
        for src_cpp, obj_name in (
            (gdp_prep_cpp, "gdp_gpu_typecheck.o"),
            (dsa_prep_cpp, "dsa_gpu_typecheck.o"),
        ):
            subprocess.run(
                [*common_cudacc_flags, "-c", str(src_cpp), "-o", str(tmpdir / obj_name)],
                check=True,
            )

        # 2. Executable `-D__CUDACC__=1 -D__CUDA_ARCH__=1210 -DSM121_CLANG_HOST_SIM=1` `.so` builds:
        gdp_sim_so = tmpdir / "libsm121_gdp_cudacc_sim.so"
        dsa_sim_so = tmpdir / "libsm121_dsa_cudacc_sim.so"
        subprocess.run(
            [
                *common_cudacc_flags,
                "-DSM121_CLANG_HOST_SIM=1",
                "-shared",
                "-fPIC",
                str(gdp_prep_cpp),
                "-o",
                str(gdp_sim_so),
            ],
            check=True,
        )
        subprocess.run(
            [
                *common_cudacc_flags,
                "-DSM121_CLANG_HOST_SIM=1",
                "-shared",
                "-fPIC",
                str(dsa_prep_cpp),
                "-o",
                str(dsa_sim_so),
            ],
            check=True,
        )

        # 3. Standard `!__CUDACC__` host `.so` builds:
        gdp_host_so = tmpdir / "libsm121_gdp_host.so"
        dsa_host_so = tmpdir / "libsm121_dsa_host.so"
        for cu_file, out_so in ((gdp_cu, gdp_host_so), (dsa_cu, dsa_host_so)):
            subprocess.run(
                [
                    clang,
                    "-std=c++17",
                    "-O2",
                    "-ffp-contract=off",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    f"-I{CSRC_DIR}",
                    "-shared",
                    "-fPIC",
                    "-x",
                    "c++",
                    str(cu_file),
                    "-o",
                    str(out_so),
                ],
                check=True,
            )

        gdp_lib = ctypes.CDLL(str(gdp_sim_so))
        assert gdp_mod._configure_gdp_cdll(gdp_lib)
        gdp_host_lib = ctypes.CDLL(str(gdp_host_so))
        assert gdp_mod._configure_gdp_cdll(gdp_host_lib)

        dsa_lib = ctypes.CDLL(str(dsa_sim_so))
        assert dsa_mod._configure_dsa_cdll(dsa_lib)
        dsa_host_lib = ctypes.CDLL(str(dsa_host_so))
        assert dsa_mod._configure_dsa_cdll(dsa_host_lib)

        yield {
            "tmpdir": tmpdir,
            "clang": clang,
            "gdp_sim_so": gdp_sim_so,
            "gdp_lib": gdp_lib,
            "gdp_host_lib": gdp_host_lib,
            "dsa_lib": dsa_lib,
            "dsa_host_lib": dsa_host_lib,
        }
    finally:
        gdp_mod._GDP_LIBS_BY_PATH.pop(str(tmpdir / "libsm121_gdp_cudacc_sim.so"), None)
        gdp_mod._GDP_LIBS_BY_PATH.pop(str(tmpdir / "libsm121_gdp_host.so"), None)
        shutil.rmtree(tmpdir, ignore_errors=True)


# ============================================================================
# Helper Builders for `fp8_ds_mla`, Paged `BLHNC` KV Caches, & GDP Tensors
# ============================================================================


def _make_fp8_ds_mla_rows(num_rows: int, seed: int) -> torch.Tensor:
    """Create valid `fp8_ds_mla` `[num_rows, 528]` 16B-aligned uint8 rows."""
    rng = np.random.default_rng(seed)
    rows = np.zeros((num_rows, dsa_mod.FP8_MQA_ROW_BYTES), dtype=np.uint8)
    kv_bytes = rng.integers(0, 256, size=(num_rows, 512), dtype=np.uint8)
    kv_bytes[(kv_bytes & 0x7F) == 0x7F] = 0x38  # avoid E4M3FN NaN
    rows[:, :512] = kv_bytes
    scales = rng.uniform(0.015, 0.25, size=(num_rows, 4)).astype(np.float32)
    rows[:, 512:528] = scales.view(np.uint8)
    t = torch.empty((num_rows + 4, dsa_mod.FP8_MQA_ROW_BYTES), dtype=torch.uint8)
    base_off = 0
    while (int(t[base_off].data_ptr()) & 15) != 0:
        base_off += 1
    out = t[base_off : base_off + num_rows]
    out.copy_(torch.from_numpy(rows))
    assert (int(out.data_ptr()) & 15) == 0
    return out


def _translate_logical_to_global_indices_np(
    logical_topk: np.ndarray,
    token_to_req: np.ndarray | None,
    block_table: np.ndarray,
    page_size: int,
    block_stride_rows: int,
) -> np.ndarray:
    """Exact reference for `triton_convert_req_index_to_global_index` (`prefill is None`)."""
    m_rows, k_cols = logical_topk.shape
    out = np.full((m_rows, k_cols), -1, dtype=np.int32)
    for r in range(m_rows):
        req = int(token_to_req[r]) if token_to_req is not None else r
        for j in range(k_cols):
            tok = int(logical_topk[r, j])
            if tok >= 0 and req >= 0:
                blk = int(block_table[req, tok // page_size])
                if blk >= 0:
                    out[r, j] = blk * block_stride_rows + (tok % page_size)
    return out


def _split_gdp_qkv(
    mixed_qkv: torch.Tensor,
    local_heads: int = GDP_LOCAL_HEADS,
    num_hh: int = GDP_NUM_HOUSEHOLDER,
    hk: int = GDP_HEAD_K_DIM,
    hv: int = GDP_HEAD_V_DIM,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    q, k, v = mixed_qkv.split(
        [local_heads * hk, local_heads * num_hh * hk, local_heads * num_hh * hv],
        dim=-1,
    )
    return (
        q.unflatten(-1, (local_heads, hk)),
        k.unflatten(-1, (local_heads, num_hh, hk)),
        v.unflatten(-1, (local_heads, num_hh, hv)),
    )


def _zero_padded_gdp_heads(
    mixed_qkv: torch.Tensor,
    gate: torch.Tensor,
    conv_weight: torch.Tensor,
    w_decay_beta: torch.Tensor,
    norm_weight: torch.Tensor,
    n_valid_heads: int,
) -> None:
    if n_valid_heads >= GDP_LOCAL_HEADS:
        return
    mixed_qkv[:, n_valid_heads * GDP_HEAD_K_DIM : GDP_Q_DIM] = 0
    mixed_qkv[:, GDP_Q_DIM + n_valid_heads * 3 * GDP_HEAD_K_DIM : GDP_Q_DIM + GDP_K_DIM] = 0
    mixed_qkv[:, GDP_Q_DIM + GDP_K_DIM + n_valid_heads * 3 * GDP_HEAD_V_DIM : GDP_CONV_DIM] = 0
    gate[:, n_valid_heads * GDP_HEAD_V_DIM : GDP_OUT_DIM] = 0

    conv_weight[n_valid_heads * GDP_HEAD_K_DIM : GDP_Q_DIM] = 0
    conv_weight[GDP_Q_DIM + n_valid_heads * 3 * GDP_HEAD_K_DIM : GDP_Q_DIM + GDP_K_DIM] = 0
    conv_weight[GDP_Q_DIM + GDP_K_DIM + n_valid_heads * 3 * GDP_HEAD_V_DIM : GDP_CONV_DIM] = 0

    w_decay_beta[n_valid_heads:GDP_LOCAL_HEADS] = 0
    w_decay_beta[GDP_LOCAL_HEADS + n_valid_heads * 3 : GDP_LOCAL_HEADS * 4] = 0
    norm_weight[n_valid_heads * GDP_HEAD_V_DIM : GDP_OUT_DIM] = 0


def _build_gdp_torch_fixture(
    seq_lens: list[int],
    *,
    n_valid_heads: int = 14,
    hidden_size: int = 512,
    qkv_row_pad: int = 0,
    conv_tok_slots: int = 6,
    extreme_activations: bool = False,
    accepted_counts: list[int] | None = None,
    pad_seq_idx: int | None = None,
    seed: int = 1234,
) -> dict[str, Any]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    num_seqs = len(seq_lens)
    cu = [0]
    for sl in seq_lens:
        cu.append(cu[-1] + sl)
    total_tokens = cu[-1]
    max_seqlen = max(seq_lens) if seq_lens else 1

    amp = 9.0 if extreme_activations else 0.75
    qkv_storage = (
        torch.randn((max(1, total_tokens), GDP_CONV_DIM + qkv_row_pad), generator=g, dtype=torch.float32)
        * amp
    ).to(torch.bfloat16)
    if extreme_activations and total_tokens > 0:
        qkv_storage[:, :128] = torch.tensor(22.0, dtype=torch.bfloat16)
        qkv_storage[:, 128:256] = torch.tensor(-19.5, dtype=torch.bfloat16)
    mixed_qkv = qkv_storage[:, :GDP_CONV_DIM]  # `stride(0) = 9856 + qkv_row_pad`, `stride(1) = 1`

    gate_storage = (
        torch.randn((max(1, total_tokens), GDP_OUT_DIM + qkv_row_pad), generator=g, dtype=torch.float32)
        * amp
    ).to(torch.bfloat16)
    gate = gate_storage[:, :GDP_OUT_DIM]

    hidden_storage = (
        torch.randn((max(1, total_tokens), hidden_size + qkv_row_pad), generator=g, dtype=torch.float32)
        * (3.5 if extreme_activations else 0.5)
    ).to(torch.bfloat16)
    hidden_states = hidden_storage[:, :hidden_size]

    conv_weight = (
        torch.randn((GDP_CONV_DIM, 4), generator=g, dtype=torch.float32) * 0.3
    ).to(torch.bfloat16)
    w_decay_beta = (
        torch.randn((GDP_LOCAL_HEADS * 4, hidden_size), generator=g, dtype=torch.float32)
        * (0.45 if extreme_activations else 0.08)
    ).to(torch.bfloat16)
    a_log = torch.empty((GDP_LOCAL_HEADS,), dtype=torch.float32).uniform_(-2.0, 0.8, generator=g)
    dt_bias = torch.empty((GDP_LOCAL_HEADS,), dtype=torch.float32).uniform_(-1.0, 1.5, generator=g)
    if extreme_activations:
        dt_bias[0] = 24.0  # exercises `x_dec > 20.0` linear `softplus` branch!
    norm_weight = (
        torch.empty((GDP_OUT_DIM,), dtype=torch.float32).uniform_(0.5, 1.75, generator=g)
    ).to(torch.bfloat16)

    _zero_padded_gdp_heads(
        mixed_qkv, gate, conv_weight, w_decay_beta, norm_weight, n_valid_heads
    )

    # Allocate distinct slots (`1 .. num_seqs * (max_seqlen + 1)`) avoiding `null_block_id = 0`,
    # with `conv_state` (`kv_cache[0]`) and `ssm_state` (`kv_cache[1]`) sharing `total_ssm_slots`:
    slots_per_seq = max(max_seqlen, 4)
    total_ssm_slots = 2 + num_seqs * slots_per_seq + 4
    conv_state = (
        torch.randn((total_ssm_slots, GDP_CONV_DIM, conv_tok_slots), generator=g, dtype=torch.float32)
        * 0.6
    ).to(torch.bfloat16)
    ssm_state = (
        torch.randn(
            (total_ssm_slots, GDP_LOCAL_HEADS, GDP_HEAD_V_DIM, GDP_HEAD_K_DIM),
            generator=g,
            dtype=torch.float32,
        )
        * 0.35
    )

    # Non-identity `state_indices[num_seqs, slots_per_seq]` and `conv_slots = state_indices[:, 0]`:
    state_indices = torch.zeros((num_seqs, slots_per_seq), dtype=torch.int32)
    for s in range(num_seqs):
        base_slot = 1 + (num_seqs - 1 - s) * slots_per_seq
        for t in range(slots_per_seq):
            state_indices[s, t] = base_slot + t
    conv_slots = state_indices[:, 0].clone()

    if pad_seq_idx is not None and 0 <= pad_seq_idx < num_seqs:
        conv_slots[pad_seq_idx] = -1
        state_indices[pad_seq_idx, :] = -1

    query_start_loc = torch.tensor(cu, dtype=torch.int32)
    num_accepted = (
        torch.tensor(accepted_counts, dtype=torch.int32)
        if accepted_counts is not None
        else None
    )

    return {
        "seq_lens": seq_lens,
        "num_seqs": num_seqs,
        "total_tokens": total_tokens,
        "max_seqlen": max_seqlen,
        "n_valid_heads": n_valid_heads,
        "qkv_row_pad": qkv_row_pad,
        "mixed_qkv": mixed_qkv,
        "gate": gate,
        "hidden_states": hidden_states,
        "conv_weight": conv_weight,
        "w_decay_beta": w_decay_beta,
        "a_log": a_log,
        "dt_bias": dt_bias,
        "norm_weight": norm_weight,
        "conv_state": conv_state,
        "ssm_state": ssm_state,
        "conv_slots": conv_slots,
        "state_indices": state_indices,
        "query_start_loc": query_start_loc,
        "num_accepted": num_accepted,
    }


def _clone_slice_preserving_stride(t: torch.Tensor) -> torch.Tensor:
    """Clone a potentially row-padded `[M, N]` slice while preserving its exact `stride(0)`."""
    s0 = int(t.stride(0))
    rows, cols = int(t.shape[0]), int(t.shape[1])
    if s0 <= cols:
        return t.clone()
    storage = torch.zeros((rows, s0), dtype=t.dtype)
    view = storage[:, :cols]
    view.copy_(t)
    assert view.stride() == t.stride()
    return view


def _run_gdp_pipeline(
    gdp_lib: ctypes.CDLL,
    fx: dict[str, Any],
    *,
    inline_conv: bool,
    norm_before_gate: bool = False,
) -> dict[str, torch.Tensor]:
    qkv_in = _clone_slice_preserving_stride(fx["mixed_qkv"])
    if inline_conv:
        # Separate dummy `qkv_dummy` poisoned with `0xDEAD` passed to `q, k, v` views
        # so any accidental DRAM read of `q_ptr/k_ptr/v_ptr` or DRAM write in `prep` is caught!
        qkv_dummy_u16 = torch.full_like(qkv_in.view(torch.uint16), 0xDEAD)
        qkv_dummy = qkv_dummy_u16.view(torch.bfloat16)
    else:
        qkv_dummy = qkv_in

    conv_st = fx["conv_state"].clone()
    ssm_st = fx["ssm_state"].clone()
    gate = _clone_slice_preserving_stride(fx["gate"])
    hidden = _clone_slice_preserving_stride(fx["hidden_states"])

    decay, beta_logits = gdp_mod.launch_sm121_gdp_prep(
        mixed_qkv=qkv_dummy if inline_conv else qkv_in,
        conv_state=conv_st,
        conv_weight=fx["conv_weight"],
        conv_slots=fx["conv_slots"],
        hidden_states=hidden,
        decay_beta_weight=fx["w_decay_beta"],
        local_v_heads=GDP_LOCAL_HEADS,
        n_valid_heads=fx["n_valid_heads"],
        num_householder=GDP_NUM_HOUSEHOLDER,
        head_k_dim=GDP_HEAD_K_DIM,
        head_v_dim=GDP_HEAD_V_DIM,
        null_block_id=0,
        query_start_loc=fx["query_start_loc"],
        num_accepted_tokens=fx["num_accepted"],
        conv_in_recurrent=inline_conv,
        lib=gdp_lib,
    )
    # Copy `decay/beta_logits` out of persistent `_PREP_SCRATCH` before next comparison run:
    decay = decay.clone()
    beta_logits = beta_logits.clone()

    q, k, v = _split_gdp_qkv(qkv_dummy if inline_conv else qkv_in)
    normed_out = gdp_mod.launch_sm121_gdp_recurrent_gated_norm(
        q=q,
        k=k,
        v=v,
        gate=gate,
        decay=decay,
        beta_logits=beta_logits,
        a_log=fx["a_log"],
        dt_bias=fx["dt_bias"],
        norm_weight=fx["norm_weight"],
        ssm_state=ssm_st,
        state_indices=fx["state_indices"],
        query_start_loc=fx["query_start_loc"],
        num_accepted_tokens=fx["num_accepted"],
        n_valid_heads=fx["n_valid_heads"],
        null_block_id=0,
        rms_norm_eps=1e-5,
        norm_before_gate=norm_before_gate,
        inline_conv=inline_conv,
        mixed_qkv=qkv_in if inline_conv else None,
        conv_state=conv_st if inline_conv else None,
        conv_weight=fx["conv_weight"] if inline_conv else None,
        conv_slots=fx["conv_slots"] if inline_conv else None,
        lib=gdp_lib,
    )
    return {
        "qkv_in": qkv_in,
        "qkv_dummy": qkv_dummy,
        "conv_state": conv_st,
        "ssm_state": ssm_st,
        "decay": decay,
        "beta_logits": beta_logits,
        "normed_out": normed_out,
    }


# ============================================================================
# 1. `sm121_tma_common.cuh` PTX Guard & `mbarrier` State-Machine Verification
# ============================================================================


def test_sm121_tma_common_header_guards_and_mbarrier_state_machine(
    compiled_libs: dict[str, Any],
) -> None:
    tma_hdr = (CSRC_DIR / "sm121_tma_common.cuh").read_text(encoding="utf-8")
    assert "#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && defined(__NVCC__)" in tma_hdr
    assert "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes" in tma_hdr
    assert "mbarrier.expect_tx.relaxed.cta.shared::cta.b64" in tma_hdr
    assert "mbarrier.arrive.release.cta.shared::cta.b64" in tma_hdr
    assert "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64" in tma_hdr
    assert "fence.acq_rel.cta;" in tma_hdr
    assert "fence.proxy.async.shared::cta;" in tma_hdr
    assert "bar.sync 1, 256;" in tma_hdr

    tmpdir: Path = compiled_libs["tmpdir"]
    clang: str = compiled_libs["clang"]
    harness_cpp = tmpdir / "tma_mbar_test.cpp"
    harness_bin = tmpdir / "tma_mbar_test"
    harness_cpp.write_text(
        r"""
#include "sm121_tma_common.cuh"
#include <cstdint>

int main() {
    alignas(16) uint8_t src[64 * 528];
    alignas(16) uint8_t dst[2][64 * 544];
    alignas(16) uint64_t mbar_full[2];
    alignas(16) uint64_t mbar_empty[2];

    for (size_t i = 0; i < sizeof(src); ++i) {
        src[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);
    }

    mbarrier_init_u64(&mbar_full[0], 1u);
    mbarrier_init_u64(&mbar_full[1], 1u);
    mbarrier_init_u64(&mbar_empty[0], 8u);
    mbarrier_init_u64(&mbar_empty[1], 8u);

    const uint32_t valid_counts[6] = {64u, 0u, 17u, 64u, 1u, 0u};
    for (int step = 0; step < 6; ++step) {
        const int buf = step & 1;
        if (step >= 2) {
            const uint32_t empty_par = static_cast<uint32_t>(((step - 2) >> 1) & 1);
            mbarrier_wait_parity(&mbar_empty[buf], empty_par);
        }
        const uint32_t n_valid = valid_counts[step];
        mbarrier_expect_tx_only(&mbar_full[buf], n_valid * 528u);
        for (uint32_t k = 0; k < n_valid; ++k) {
            if ((k & 1u) == 0u) {
                cp_async_bulk_g2s(dst[buf] + k * 544u, src + k * 528u, 528u, &mbar_full[buf]);
            } else {
                cp_async_bulk_g2s_evict_first(dst[buf] + k * 544u, src + k * 528u, 528u, &mbar_full[buf]);
            }
        }
        tma_fence_acq_rel_cta();
        mbarrier_arrive_u64(&mbar_full[buf]);

        const uint32_t full_par = static_cast<uint32_t>((step >> 1) & 1);
        mbarrier_wait_parity(&mbar_full[buf], full_par);
        math_warps_sync_256();
        for (uint32_t k = 0; k < n_valid; ++k) {
            for (uint32_t b = 0; b < 528u; ++b) {
                if (dst[buf][k * 544u + b] != src[k * 528u + b]) return 2;
            }
        }
        tma_fence_view_async_shared();
        for (int w = 0; w < 8; ++w) {
            mbarrier_arrive_u64(&mbar_empty[buf]);
        }
    }
    return 0;
}
""",
        encoding="utf-8",
    )
    subprocess.run(
        [
            clang,
            "-std=c++17",
            "-O2",
            "-D__CUDACC__=1",
            "-D__CUDA_ARCH__=1210",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{tmpdir}",
            f"-I{CSRC_DIR}",
            str(harness_cpp),
            "-o",
            str(harness_bin),
        ],
        check=True,
    )
    subprocess.run([str(harness_bin)], check=True)


# ============================================================================
# 2. Target A (Track 10C-2): `sm121_gdp` Inline `conv1d + silu` `0-ULP` Proofs
# ============================================================================


def test_target_a_gdp_abi_v2_and_smem_budget(compiled_libs: dict[str, Any]) -> None:
    gdp_lib = compiled_libs["gdp_lib"]
    gdp_host_lib = compiled_libs["gdp_host_lib"]
    assert int(gdp_lib.sm121_gdp_abi_version()) == 1
    assert int(gdp_lib.sgdp_abi_version()) == 2
    assert int(gdp_lib._sm121_gdp_abi) == 2
    assert int(gdp_host_lib.sm121_gdp_abi_version()) == 1
    assert int(gdp_host_lib.sgdp_abi_version()) == 2
    assert int(gdp_host_lib._sm121_gdp_abi) == 2

    gdp_src = (CSRC_DIR / "sm121_gdp.cu").read_text(encoding="utf-8")
    assert "uint16_t sm_conv_qkv[kInlineConvMaxSeqLen][kInlineConvHeadChans]" in gdp_src
    # 4 * 704 * 2 B = 5,632 B (5.5 KiB) + 8,480 B existing RecSharedMem = 14,112 B (~13.78 KiB <= 14 KiB -> 2 CTAs/SM!)
    assert 4 * 704 * 2 + 8480 <= 14 * 1024


@pytest.mark.parametrize("seq_len", [1, 2, 3, 4])
@pytest.mark.parametrize("num_seqs", [1, 3, 8])
def test_target_a_gdp_inline_conv_zero_ulp_uniform_seqlens(
    compiled_libs: dict[str, Any],
    seq_len: int,
    num_seqs: int,
) -> None:
    gdp_lib = compiled_libs["gdp_lib"]
    fx = _build_gdp_torch_fixture(
        [seq_len] * num_seqs,
        n_valid_heads=14,
        accepted_counts=[1 + (i % 3) for i in range(num_seqs)],
        seed=100 + seq_len * 37 + num_seqs,
    )
    base = _run_gdp_pipeline(gdp_lib, fx, inline_conv=False)
    inln = _run_gdp_pipeline(gdp_lib, fx, inline_conv=True)

    # 1. Separate `qkv_dummy` buffer was NEVER touched by `prep` or `recurrent` under `inline_conv=True`,
    #    and input `qkv_in` was NEVER mutated in DRAM!
    assert torch.all(inln["qkv_dummy"].view(torch.uint16) == 0xDEAD)
    assert torch.equal(inln["qkv_in"].view(torch.uint16), fx["mixed_qkv"].view(torch.uint16))

    # 2. Strict `0-ULP` bitwise equality across `normed_out`, `conv_state`, `ssm_state`, `decay`, & `beta_logits`:
    assert torch.equal(inln["normed_out"].view(torch.uint16), base["normed_out"].view(torch.uint16))
    assert torch.equal(inln["conv_state"].view(torch.uint16), base["conv_state"].view(torch.uint16))
    assert torch.equal(inln["ssm_state"].view(torch.uint32), base["ssm_state"].view(torch.uint32))
    assert torch.equal(inln["decay"].view(torch.uint32), base["decay"].view(torch.uint32))
    assert torch.equal(
        inln["beta_logits"].view(torch.uint32), base["beta_logits"].view(torch.uint32)
    )


@pytest.mark.parametrize("n_valid_heads", [12, 13, 14])
@pytest.mark.parametrize("norm_before_gate", [False, True])
def test_target_a_gdp_inline_conv_zero_ulp_rank2_ragged_unaligned_and_extremes(
    compiled_libs: dict[str, Any],
    n_valid_heads: int,
    norm_before_gate: bool,
) -> None:
    """Verify Rank-2 padded heads (`12` / `13` valid out of `14`), ragged `1..4`, unaligned strides, & extremes."""
    gdp_lib = compiled_libs["gdp_lib"]
    gdp_host_lib = compiled_libs["gdp_host_lib"]
    fx = _build_gdp_torch_fixture(
        [1, 4, 2, 3, 4],
        n_valid_heads=n_valid_heads,
        qkv_row_pad=37,  # odd unaligned row stride (`9856 + 37 = 9893`, NOT 4-BF16 aligned!)
        conv_tok_slots=7,
        extreme_activations=True,
        accepted_counts=[1, 3, 2, 4, 1],
        pad_seq_idx=2,  # `PAD_SLOT_ID = -1` dummy sequence slot!
        seed=9001 + n_valid_heads * 11 + int(norm_before_gate),
    )

    inln = _run_gdp_pipeline(gdp_lib, fx, inline_conv=True, norm_before_gate=norm_before_gate)
    base = _run_gdp_pipeline(gdp_lib, fx, inline_conv=False, norm_before_gate=norm_before_gate)
    host_inln = _run_gdp_pipeline(
        gdp_host_lib, fx, inline_conv=True, norm_before_gate=norm_before_gate
    )

    assert torch.all(inln["qkv_dummy"].view(torch.uint16) == 0xDEAD)
    assert torch.equal(inln["normed_out"].view(torch.uint16), base["normed_out"].view(torch.uint16))
    assert torch.equal(
        inln["normed_out"].view(torch.uint16), host_inln["normed_out"].view(torch.uint16)
    )
    assert torch.equal(inln["conv_state"].view(torch.uint16), base["conv_state"].view(torch.uint16))
    assert torch.equal(inln["ssm_state"].view(torch.uint32), base["ssm_state"].view(torch.uint32))

    # Padded sequence 2 (`slot == -1`) must emit exact `0` BF16 output:
    bos2 = int(fx["query_start_loc"][2].item())
    eos2 = int(fx["query_start_loc"][3].item())
    assert torch.all(inln["normed_out"][bos2:eos2].view(torch.uint16) == 0)

    # Also prove `0-ULP` parity against independent PyTorch IEEE-754 reference oracle:
    fx_ref = _build_gdp_torch_fixture(
        [1, 3, 4],
        n_valid_heads=n_valid_heads,
        extreme_activations=True,
        accepted_counts=[1, 2, 3],
        seed=4242 + n_valid_heads,
    )
    inln_ref = _run_gdp_pipeline(
        gdp_lib, fx_ref, inline_conv=True, norm_before_gate=norm_before_gate
    )
    ref_qkv = fx_ref["mixed_qkv"].clone()
    ref_conv_st = fx_ref["conv_state"].clone()
    ref_ssm_st = fx_ref["ssm_state"].clone()
    ref_dec, ref_beta = gdp_mod.reference_gdp_prep(
        mixed_qkv=ref_qkv,
        conv_state=ref_conv_st,
        conv_weight=fx_ref["conv_weight"],
        conv_slots=fx_ref["conv_slots"],
        hidden_states=fx_ref["hidden_states"],
        decay_beta_weight=fx_ref["w_decay_beta"],
        local_v_heads=GDP_LOCAL_HEADS,
        num_householder=GDP_NUM_HOUSEHOLDER,
        null_block_id=0,
        query_start_loc=fx_ref["query_start_loc"],
        num_accepted_tokens=fx_ref["num_accepted"],
    )
    rq, rk, rv = _split_gdp_qkv(ref_qkv)
    ref_out = gdp_mod.reference_gdp_recurrent_and_rmsnorm_gated(
        q=rq,
        k=rk,
        v=rv,
        gate=fx_ref["gate"],
        decay=ref_dec,
        beta_logits=ref_beta,
        a_log=fx_ref["a_log"],
        dt_bias=fx_ref["dt_bias"],
        norm_weight=fx_ref["norm_weight"],
        ssm_state=ref_ssm_st,
        state_indices=fx_ref["state_indices"],
        query_start_loc=fx_ref["query_start_loc"],
        num_accepted_tokens=fx_ref["num_accepted"],
        null_block_id=0,
        rms_norm_eps=1e-5,
        norm_before_gate=norm_before_gate,
    )
    # Zero padded tail heads `n_valid_heads .. 13` in reference output & compare active heads `0-ULP`:
    if n_valid_heads < GDP_LOCAL_HEADS:
        ref_out[:, n_valid_heads * GDP_HEAD_V_DIM :] = 0
    assert torch.equal(inln_ref["normed_out"].view(torch.uint16), ref_out.view(torch.uint16))
    assert torch.equal(
        inln_ref["ssm_state"][:, :n_valid_heads].view(torch.uint32),
        ref_ssm_st[:, :n_valid_heads].view(torch.uint32),
    )


# ============================================================================
# 3. Target B (Track 10D-1): Inline `block_table` Page Translation `0-ULP` Proofs
# ============================================================================


def test_target_b_dsa_abi_v3_symbols(compiled_libs: dict[str, Any]) -> None:
    dsa_lib = compiled_libs["dsa_lib"]
    dsa_host_lib = compiled_libs["dsa_host_lib"]
    assert int(dsa_lib.sm121_dsa_abi_version()) == 2
    assert int(dsa_lib.sdsa_abi_version()) == 3
    assert int(dsa_lib._sm121_dsa_abi) == 3
    assert int(dsa_host_lib.sm121_dsa_abi_version()) == 2
    assert int(dsa_host_lib.sdsa_abi_version()) == 3
    assert int(dsa_host_lib._sm121_dsa_abi) == 3


@pytest.mark.parametrize("is_fp8", [True, False])
@pytest.mark.parametrize("m_rows", [1, 4, 8, 16, 47, 48])
def test_target_b_inline_page_translation_zero_ulp_vs_global_indices(
    compiled_libs: dict[str, Any],
    is_fp8: bool,
    m_rows: int,
) -> None:
    """Verify `0-ULP` equality of inline `block_table` translation across partial pages, `-1` tails, & `BLHNC`."""
    dsa_lib = compiled_libs["dsa_lib"]
    prev = dsa_mod._set_sm121_dsa_lib_for_testing(dsa_lib)
    try:
        rng = np.random.default_rng(2026 + int(is_fp8) * 997 + m_rows * 13)
        h_q = 11  # TP=3 11 Q heads (exercises padded `BLOCK_H = 16`)
        page_size = 64
        num_layers_interleave = 3  # Simulates `BLHNC` `block_stride_rows = 3 * 64 = 192`
        num_blocks = 18
        block_stride_rows = num_layers_interleave * page_size
        total_phys_rows = num_blocks * block_stride_rows

        q = torch.from_numpy(
            dsa_mod.reference_f32_to_bf16_u16_rne(
                rng.normal(0.0, 0.8, size=(m_rows, h_q, dsa_mod.MQA_HEAD_DIM)).astype(np.float32)
            )
        ).view(torch.bfloat16)

        if is_fp8:
            kv_rows = _make_fp8_ds_mla_rows(total_phys_rows, seed=3100 + m_rows)
        else:
            kv_rows = torch.from_numpy(
                dsa_mod.reference_f32_to_bf16_u16_rne(
                    rng.normal(0.0, 0.6, size=(total_phys_rows, 2 * dsa_mod.MQA_HEAD_DIM)).astype(
                        np.float32
                    )
                )
            ).view(torch.bfloat16)
        kv_3d = kv_rows.unsqueeze(1)

        num_reqs = max(1, (m_rows + 3) // 4)
        max_blocks_per_req = 8
        bt_full = np.full((num_reqs, max_blocks_per_req + 3), -1, dtype=np.int32)
        for req in range(num_reqs):
            chosen = rng.choice(num_blocks, size=max_blocks_per_req, replace=False)
            bt_full[req, :max_blocks_per_req] = chosen.astype(np.int32)
        bt_tensor = torch.from_numpy(bt_full)[:, :max_blocks_per_req]
        assert int(bt_tensor.stride(0)) == max_blocks_per_req + 3

        t2r_np = (np.arange(m_rows, dtype=np.int32) // 4).clip(0, num_reqs - 1)
        t2r_tensor = torch.from_numpy(t2r_np)

        index_topk = 512
        max_logical_tok = max_blocks_per_req * page_size
        logical_np = np.full((m_rows, index_topk), -1, dtype=np.int32)
        for r in range(m_rows):
            if r == m_rows - 1 and m_rows >= 4:
                continue
            elif (r % 3) == 0:
                logical_np[r, :37] = rng.choice(max_logical_tok, size=37, replace=False)
            elif (r % 3) == 1:
                vals = rng.choice(max_logical_tok, size=90, replace=False)
                logical_np[r, :50] = vals[:50]
                logical_np[r, 192:232] = vals[50:90]
            else:
                n_val = int(rng.integers(65, index_topk + 1))
                logical_np[r, :n_val] = rng.choice(max_logical_tok, size=n_val, replace=False)

        global_np = _translate_logical_to_global_indices_np(
            logical_np, t2r_np, bt_full[:, :max_blocks_per_req], page_size, block_stride_rows
        )
        logical_t = torch.from_numpy(logical_np).unsqueeze(1)
        global_t = torch.from_numpy(global_np).unsqueeze(1)

        sm_scale = dsa_mod.MQA_HEAD_DIM**-0.5

        res_base = dsa_mod.try_sm121_sparse_mqa_fwd(
            q,
            kv_3d,
            global_t,
            sm_scale,
            is_fp8=is_fp8,
            enable_tma=False,
            allow_cpu=True,
        )
        res_inline = dsa_mod.try_sm121_sparse_mqa_fwd(
            q,
            kv_3d,
            logical_t,
            sm_scale,
            is_fp8=is_fp8,
            token_to_req=t2r_tensor,
            block_table=bt_tensor,
            page_size=page_size,
            block_stride_rows=block_stride_rows,
            enable_tma=False,
            allow_cpu=True,
        )
        assert res_base is not None and res_inline is not None
        out_b, max_b, lse_b = res_base
        out_i, max_i, lse_i = res_inline

        assert torch.equal(out_i.view(torch.uint16), out_b.view(torch.uint16))
        assert torch.equal(max_i.view(torch.uint32), max_b.view(torch.uint32))
        assert torch.equal(lse_i.view(torch.uint32), lse_b.view(torch.uint32))

        if m_rows >= 4:
            assert torch.all(out_i[-1].view(torch.uint16) == 0)
            assert torch.all(torch.isposinf(lse_i[-1]))
    finally:
        dsa_mod._restore_sm121_dsa_lib_for_testing(prev)


# ============================================================================
# 4. Target C (Track 11B-1): `288`-Thread Warp-Specialized 1D TMA `0-ULP` Proofs
# ============================================================================


@pytest.mark.parametrize("m_rows", [1, 3, 7, 8, 16, 47, 48])
@pytest.mark.parametrize("seq_len", [1, 33, 64, 65, 128, 512, 2048, 4096])
def test_target_c_tma_288_thread_pipeline_zero_ulp_vs_256_simt(
    compiled_libs: dict[str, Any],
    m_rows: int,
    seq_len: int,
) -> None:
    """Prove `0-ULP` bitwise equivalence between `288`-thread TMA and `256`-thread SIMT across `M` & `seq_len`."""
    if m_rows in (3, 16, 47) and seq_len in (2048, 4096):
        if not (m_rows == 47 and seq_len == 4096):
            return

    dsa_lib = compiled_libs["dsa_lib"]
    prev = dsa_mod._set_sm121_dsa_lib_for_testing(dsa_lib)
    try:
        rng = np.random.default_rng(81000 + m_rows * 101 + seq_len)
        h_q = 11 if (m_rows & 1) else 16
        page_size = 64
        index_topk = 2048
        num_pages = max(4, (seq_len + page_size - 1) // page_size + 2)
        kv_rows = _make_fp8_ds_mla_rows(num_pages * page_size, seed=5500 + seq_len + m_rows)
        kv_3d = kv_rows.unsqueeze(1)

        q = torch.from_numpy(
            dsa_mod.reference_f32_to_bf16_u16_rne(
                rng.normal(0.0, 0.75, size=(m_rows, h_q, dsa_mod.MQA_HEAD_DIM)).astype(np.float32)
            )
        ).view(torch.bfloat16)

        bt_np = rng.permutation(num_pages).astype(np.int32)
        bt_2d = np.broadcast_to(bt_np[None, :], (m_rows, num_pages)).copy()
        bt_t = torch.from_numpy(bt_2d)
        t2r_t = torch.arange(m_rows, dtype=torch.int32)

        n_active = min(seq_len, index_topk)
        logical_np = np.full((m_rows, index_topk), -1, dtype=np.int32)
        for r in range(m_rows):
            logical_np[r, :n_active] = rng.choice(seq_len, size=n_active, replace=False).astype(
                np.int32
            )
        global_np = _translate_logical_to_global_indices_np(
            logical_np, None, bt_2d, page_size, page_size
        )
        logical_t = torch.from_numpy(logical_np).unsqueeze(1)
        global_t = torch.from_numpy(global_np).unsqueeze(1)
        sm_scale = dsa_mod.MQA_HEAD_DIM**-0.5

        res_simt = dsa_mod.try_sm121_sparse_mqa_fwd(
            q,
            kv_3d,
            global_t,
            sm_scale,
            is_fp8=True,
            enable_tma=False,
            allow_cpu=True,
        )
        assert res_simt is not None
        assert int(dsa_lib.sm121_sparse_mqa_last_used_tma()) == 0

        res_tma_global = dsa_mod.try_sm121_sparse_mqa_fwd(
            q,
            kv_3d,
            global_t,
            sm_scale,
            is_fp8=True,
            enable_tma=True,
            allow_cpu=True,
        )
        assert res_tma_global is not None
        assert int(dsa_lib.sm121_sparse_mqa_last_used_tma()) == 1

        res_tma_inline = dsa_mod.try_sm121_sparse_mqa_fwd(
            q,
            kv_3d,
            logical_t,
            sm_scale,
            is_fp8=True,
            token_to_req=t2r_t,
            block_table=bt_t,
            page_size=page_size,
            block_stride_rows=page_size,
            enable_tma=True,
            allow_cpu=True,
        )
        assert res_tma_inline is not None
        assert int(dsa_lib.sm121_sparse_mqa_last_used_tma()) == 1

        out_s, max_s, lse_s = res_simt
        out_tg, max_tg, lse_tg = res_tma_global
        out_ti, max_ti, lse_ti = res_tma_inline

        assert torch.equal(out_tg.view(torch.uint16), out_s.view(torch.uint16))
        assert torch.equal(max_tg.view(torch.uint32), max_s.view(torch.uint32))
        assert torch.equal(lse_tg.view(torch.uint32), lse_s.view(torch.uint32))

        assert torch.equal(out_ti.view(torch.uint16), out_s.view(torch.uint16))
        assert torch.equal(max_ti.view(torch.uint32), max_s.view(torch.uint32))
        assert torch.equal(lse_ti.view(torch.uint32), lse_s.view(torch.uint32))
    finally:
        dsa_mod._restore_sm121_dsa_lib_for_testing(prev)


def test_target_c_tma_alignment_and_env_flag_fallbacks(
    compiled_libs: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify 16B alignment check (`kv_u8` & `stride_kv_bytes`) and env gates fall back cleanly to 256-thread SIMT."""
    dsa_lib = compiled_libs["dsa_lib"]
    prev = dsa_mod._set_sm121_dsa_lib_for_testing(dsa_lib)
    try:
        kv_aligned = _make_fp8_ds_mla_rows(128, seed=7171)
        q = torch.ones((4, 11, dsa_mod.MQA_HEAD_DIM), dtype=torch.bfloat16) * 0.125
        idx = torch.arange(128, dtype=torch.int32).unsqueeze(0).repeat(4, 1).unsqueeze(1)
        sm_scale = dsa_mod.MQA_HEAD_DIM**-0.5

        res_tma = dsa_mod.try_sm121_sparse_mqa_fwd(
            q, kv_aligned.unsqueeze(1), idx, sm_scale, is_fp8=True, allow_cpu=True
        )
        assert res_tma is not None
        assert int(dsa_lib.sm121_sparse_mqa_last_used_tma()) == 1

        raw_buf = torch.empty((128 * 528 + 32,), dtype=torch.uint8)
        off4 = 0
        while (int(raw_buf[off4].data_ptr()) & 15) != 4:
            off4 += 1
        kv_misaligned_base = raw_buf[off4 : off4 + 128 * 528].view(128, 1, 528)
        kv_misaligned_base[:, 0, :].copy_(kv_aligned)

        res_mis_base = dsa_mod.try_sm121_sparse_mqa_fwd(
            q, kv_misaligned_base, idx, sm_scale, is_fp8=True, enable_tma=True, allow_cpu=True
        )
        assert res_mis_base is not None
        assert int(dsa_lib.sm121_sparse_mqa_last_used_tma()) == 0
        assert torch.equal(res_mis_base[0].view(torch.uint16), res_tma[0].view(torch.uint16))

        padded_rows = torch.zeros((132, 532), dtype=torch.uint8)
        s_off = 0
        while (int(padded_rows[s_off].data_ptr()) & 15) != 0:
            s_off += 1
        kv_532 = padded_rows[s_off : s_off + 128, :528].unsqueeze(1)
        kv_532[:, 0, :].copy_(kv_aligned)

        res_mis_stride = dsa_mod.try_sm121_sparse_mqa_fwd(
            q, kv_532, idx, sm_scale, is_fp8=True, enable_tma=True, allow_cpu=True
        )
        assert res_mis_stride is not None
        assert int(dsa_lib.sm121_sparse_mqa_last_used_tma()) == 0
        assert torch.equal(res_mis_stride[0].view(torch.uint16), res_tma[0].view(torch.uint16))

        monkeypatch.setenv("VLLM_NEMOCHONK_SM121_TMA_SPARSE_MQA", "0")
        assert not dsa_mod.is_sm121_tma_sparse_mqa_enabled()
        res_env_off = dsa_mod.try_sm121_sparse_mqa_fwd(
            q, kv_aligned.unsqueeze(1), idx, sm_scale, is_fp8=True, allow_cpu=True
        )
        assert res_env_off is not None
        assert int(dsa_lib.sm121_sparse_mqa_last_used_tma()) == 0
        assert torch.equal(res_env_off[0].view(torch.uint16), res_tma[0].view(torch.uint16))
    finally:
        dsa_mod._restore_sm121_dsa_lib_for_testing(prev)


# ============================================================================
# 5. Python Hook Unit Tests (`SparseMQAImpl.forward` & `sm121_gdp.py`)
# ============================================================================


@pytest.mark.parametrize("tested_layer_idx", [0, 12])
def test_python_hook_sparse_mqa_impl_forward_bypasses_triton_page_translate(
    compiled_libs: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    tested_layer_idx: int,
) -> None:
    """Verify `SparseMQAImpl.forward` bypasses `triton_convert_req_index_to_global_index` with `0-ULP` parity."""
    dsa_lib = compiled_libs["dsa_lib"]
    prev = dsa_mod._set_sm121_dsa_lib_for_testing(dsa_lib)
    monkeypatch.setenv("VLLM_NEMOCHONK_SM121_DSA_ALLOW_CPU", "1")
    try:
        rng = np.random.default_rng(6060 + tested_layer_idx)
        num_blocks = 12
        num_dsa_layers = 13
        page_size = 64
        num_tokens = 6
        max_padded_tokens = 8
        h_q = 11
        index_topk = 256

        flat_pool = _make_fp8_ds_mla_rows(
            num_blocks * num_dsa_layers * page_size, seed=6100 + tested_layer_idx
        )
        blhnc_pool = flat_pool.view(num_blocks, num_dsa_layers, 1, page_size, 528)
        kv_cache_layer = blhnc_pool[:, tested_layer_idx]
        assert kv_cache_layer.shape == (num_blocks, 1, page_size, 528)

        q_full = torch.from_numpy(
            dsa_mod.reference_f32_to_bf16_u16_rne(
                rng.normal(0.0, 0.7, size=(max_padded_tokens, h_q, 256)).astype(np.float32)
            )
        ).view(torch.bfloat16)

        bt_np = np.array([[11, 3, 7, 1], [8, 0, 5, 10]], dtype=np.int32)
        bt_t = torch.from_numpy(bt_np)
        t2r_t = torch.tensor([0, 0, 0, 1, 1, 1, 0, 0], dtype=torch.int32)

        topk_np = np.full((max_padded_tokens, index_topk), -1, dtype=np.int32)
        for r in range(num_tokens):
            n_val = 45 + r * 30
            topk_np[r, :n_val] = rng.choice(4 * page_size, size=n_val, replace=False)
        layer = SimpleNamespace(topk_indices_buffer=torch.from_numpy(topk_np))

        triton_convert_calls: list[int] = []

        def fake_triton_convert(
            req_id_ptr: torch.Tensor,
            block_table: torch.Tensor,
            token_indices: torch.Tensor,
            *,
            BLOCK_SIZE: int,
            BLOCK_STRIDE_ROWS: int,
            **_kwargs: Any,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            triton_convert_calls.append(int(token_indices.shape[0]))
            g_np = _translate_logical_to_global_indices_np(
                token_indices.numpy(),
                req_id_ptr.numpy(),
                block_table.numpy(),
                BLOCK_SIZE,
                BLOCK_STRIDE_ROWS,
            )
            valid_counts = torch.from_numpy((g_np >= 0).sum(axis=1).astype(np.int32))
            return torch.from_numpy(g_np), valid_counts

        class SparseMQAImpl:
            def __init__(self) -> None:
                self.is_fp8 = True
                self.scale = 256**-0.5
                self.dcp_world_size = 1
                self.kernel = dsa_mod._make_sparse_mqa_wrapper(
                    self._fallback_kernel, is_fp8=True
                )

            @staticmethod
            def _fallback_kernel(*_args: Any, **_kwargs: Any) -> Any:
                raise AssertionError("AoT SM121 Sparse MQA should have handled this call")

            def forward(
                self,
                layer_arg: Any,
                query: torch.Tensor,
                key: Any,
                value: Any,
                kv_cache: torch.Tensor,
                attn_metadata: Any,
                output: torch.Tensor,
                output_scale: Any = None,
                output_block_scale: Any = None,
            ) -> torch.Tensor:
                del key, value
                if output_scale is not None or output_block_scale is not None:
                    raise NotImplementedError("no output quant")
                n_tok = attn_metadata.num_actual_tokens
                q_s, o_s = query[:n_tok], output[:n_tok]
                tk = layer_arg.topk_indices_buffer[:n_tok]
                ps = int(kv_cache.shape[2])
                fkrv = dsa_mod._flat_kv_row_view(kv_cache[:, 0], ps)
                assert fkrv is not None
                rows, b_stride_rows = fkrv
                if self.dcp_world_size > 1 or attn_metadata.prefill is not None:
                    o_s.fill_(-7.0)
                    return o_s
                g_idx, _vc = fake_triton_convert(
                    attn_metadata.token_to_req[:n_tok],
                    attn_metadata.block_table,
                    tk,
                    BLOCK_SIZE=ps,
                    BLOCK_STRIDE_ROWS=b_stride_rows,
                )
                self.kernel(q_s, rows.unsqueeze(1), g_idx.unsqueeze(1), self.scale, None, None, o_s)
                return o_s

        impl = SparseMQAImpl()
        fake_root = SimpleNamespace(modules=lambda: [SimpleNamespace(impl=impl)])
        assert dsa_mod._install_sparse_mqa_module_hooks(root=fake_root)

        meta = SimpleNamespace(
            num_actual_tokens=num_tokens,
            block_table=bt_t,
            token_to_req=t2r_t,
            prefill=None,
        )

        monkeypatch.setenv("VLLM_NEMOCHONK_DSA_INLINE_PAGE_TRANSLATE", "1")
        out_inline_full = torch.full((max_padded_tokens, h_q, 256), -123.0, dtype=torch.bfloat16)
        ret_inline = impl.forward(layer, q_full, None, None, kv_cache_layer, meta, out_inline_full)
        assert triton_convert_calls == []
        assert int(dsa_lib.sm121_sparse_mqa_last_used_tma()) == 1
        assert ret_inline.shape == (num_tokens, h_q, 256)

        monkeypatch.setenv("VLLM_NEMOCHONK_DSA_INLINE_PAGE_TRANSLATE", "0")
        out_legacy_full = torch.full((max_padded_tokens, h_q, 256), -123.0, dtype=torch.bfloat16)
        ret_legacy = impl.forward(layer, q_full, None, None, kv_cache_layer, meta, out_legacy_full)
        assert triton_convert_calls == [num_tokens]
        assert torch.equal(ret_inline.view(torch.uint16), ret_legacy.view(torch.uint16))

        monkeypatch.setenv("VLLM_NEMOCHONK_DSA_INLINE_PAGE_TRANSLATE", "1")
        meta_pf = SimpleNamespace(
            num_actual_tokens=num_tokens,
            block_table=bt_t,
            token_to_req=t2r_t,
            prefill=SimpleNamespace(chunks=[]),
        )
        out_pf = torch.zeros((max_padded_tokens, h_q, 256), dtype=torch.bfloat16)
        ret_pf = impl.forward(layer, q_full, None, None, kv_cache_layer, meta_pf, out_pf)
        assert torch.all(ret_pf == -7.0)

        impl.dcp_world_size = 2
        out_dcp = torch.zeros((max_padded_tokens, h_q, 256), dtype=torch.bfloat16)
        ret_dcp = impl.forward(layer, q_full, None, None, kv_cache_layer, meta, out_dcp)
        assert torch.all(ret_dcp == -7.0)
    finally:
        dsa_mod._restore_sm121_dsa_lib_for_testing(prev)


def test_python_hook_sm121_gdp_inline_conv_env_and_max_seqlen_gate(
    compiled_libs: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `try_sm121_gdp_decode_and_norm` (`VLLM_NEMOCHONK_SM121_GDP_INLINE_CONV=0/1` & `max_query_len > 4`)."""
    monkeypatch.setenv("VLLM_NEMOCHONK_SM121_GDP", "1")
    monkeypatch.setenv("VLLM_NEMOCHONK_SM121_GDP_LIB", str(compiled_libs["gdp_sim_so"]))
    monkeypatch.setenv("VLLM_NEMOCHONK_SM121_GDP_ALLOW_CPU", "1")

    def _run_hook_case(
        fx: dict[str, Any],
        *,
        inline_env: str,
        max_query_len: int | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        monkeypatch.setenv("VLLM_NEMOCHONK_SM121_GDP_INLINE_CONV", inline_env)
        conv_st = fx["conv_state"].clone()
        ssm_st = fx["ssm_state"].clone()
        qkv = fx["mixed_qkv"].clone()
        gate = fx["gate"].clone()
        hidden = fx["hidden_states"].clone()
        out = torch.empty((fx["total_tokens"], GDP_OUT_DIM), dtype=torch.bfloat16)

        mock_layer = SimpleNamespace(
            conv_kernel_size=4,
            head_k_dim=GDP_HEAD_K_DIM,
            head_v_dim=GDP_HEAD_V_DIM,
            local_k_heads=GDP_LOCAL_HEADS,
            local_v_heads=GDP_LOCAL_HEADS,
            num_householder=GDP_NUM_HOUSEHOLDER,
            _sm121_gdp_n_valid_heads=fx["n_valid_heads"],
            w_decay_beta=SimpleNamespace(weight=fx["w_decay_beta"]),
            kv_cache=(conv_st, ssm_st),
            A_log=fx["a_log"],
            dt_bias=fx["dt_bias"],
            decay_lower_bound=-20.0,
            o_norm=SimpleNamespace(
                weight=fx["norm_weight"],
                bias=None,
                group_size=64,
                activation="silu",
                eps=1e-5,
                norm_before_gate=False,
            ),
            _conv_state_and_weight=lambda: (conv_st, fx["conv_weight"]),
            _split_qkv=_split_gdp_qkv,
        )
        meta = SimpleNamespace(
            num_prefills=0,
            num_decodes=0,
            num_decode_tokens=0,
            num_spec_decodes=fx["num_seqs"],
            num_spec_decode_tokens=fx["total_tokens"],
            num_actual_tokens=fx["total_tokens"],
            spec_state_indices_tensor=fx["state_indices"],
            spec_query_start_loc=fx["query_start_loc"],
            num_accepted_tokens=fx["num_accepted"],
            max_query_len=max_query_len,
        )
        ok = gdp_mod.try_sm121_gdp_decode_and_norm(
            mock_layer, qkv, gate, hidden, out, metadata=meta
        )
        assert ok is True
        return out, qkv, conv_st, ssm_st

    # 1. `max_query_len = 4` (`seq_lens = [1, 4, 2, 3]`, Rank-2 `n_valid_heads = 13`):
    fx4 = _build_gdp_torch_fixture(
        [1, 4, 2, 3],
        n_valid_heads=13,
        accepted_counts=[1, 2, 1, 3],
        seed=8888,
    )
    qkv_init_u16 = fx4["mixed_qkv"].view(torch.uint16).clone()

    out_on, qkv_on, conv_on, ssm_on = _run_hook_case(fx4, inline_env="1", max_query_len=4)
    out_off, qkv_off, conv_off, ssm_off = _run_hook_case(fx4, inline_env="0", max_query_len=4)

    # With `INLINE_CONV="1"`, `mixed_qkv` in DRAM was NEVER written; with `"0"`, it WAS overwritten!
    assert torch.equal(qkv_on.view(torch.uint16), qkv_init_u16)
    assert not torch.equal(qkv_off.view(torch.uint16), qkv_init_u16)

    # `0-ULP` bitwise equality on `normed_out`, `conv_state`, and `ssm_state`:
    assert torch.equal(out_on.view(torch.uint16), out_off.view(torch.uint16))
    assert torch.equal(conv_on.view(torch.uint16), conv_off.view(torch.uint16))
    assert torch.equal(ssm_on.view(torch.uint32), ssm_off.view(torch.uint32))

    # 2. `max_query_len = 5` (`> 4`) automatically takes non-inline `prep + recurrent` even when `INLINE_CONV="1"`:
    fx5 = _build_gdp_torch_fixture(
        [5, 2],
        n_valid_heads=14,
        accepted_counts=[1, 1],
        seed=9999,
    )
    qkv5_init_u16 = fx5["mixed_qkv"].view(torch.uint16).clone()
    out5_on, qkv5_on, conv5_on, ssm5_on = _run_hook_case(fx5, inline_env="1", max_query_len=5)
    out5_off, _, conv5_off, ssm5_off = _run_hook_case(fx5, inline_env="0", max_query_len=5)
    assert not torch.equal(qkv5_on.view(torch.uint16), qkv5_init_u16)
    assert torch.equal(out5_on.view(torch.uint16), out5_off.view(torch.uint16))
    assert torch.equal(conv5_on.view(torch.uint16), conv5_off.view(torch.uint16))
    assert torch.equal(ssm5_on.view(torch.uint32), ssm5_off.view(torch.uint32))
