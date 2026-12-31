# SPDX-License-Identifier: Apache-2.0
"""Offline M3 C++17 & PyTorch `0-ULP` verification suite for Wave-2B (`sm121_gdp` + Pre-Trimmed 12 GiB KV).

Proves mathematical & bitwise `0-ULP` equivalence across:
1. AoT SM121 40-Layer Gated DeltaProduct (`csrc/sm121_gdp.cu` + `sm121_gdp.py`):
   - Compiles `csrc/sm121_gdp.cu` directly with `clang++ -x c++ -O2 -std=c++17
     -ffp-contract=off -Wall -Wextra -Werror` (and syntax/type-checks the `#ifdef __CUDACC__`
     `__global__` CUDA kernel bodies and `zero_skip.cu` `N=2048/768` cases under `-Werror`).
   - Verifies `sm121_gdp_prep_kernel` + `sm121_gdp_recurrent_gated_norm_kernel` against
     the PyTorch FP32/BF16 reference implementation of `gdp.py` + `gdp_decode_triton.py`
     + `RMSNormGated` (`norm_before_gate=False`, `group_size=64`, `eps=1e-5`):
     * `M = 1` non-speculative target decode (`W = 1`, `S in {1, 4, 16}`),
     * `W = 3` (`MTP = 2`, `S in {1, 4, 16}`),
     * `W = 4` (`MTP = 3`, `S in {1, 4, 16}`),
     * Mixed ragged `(W = 1, W = 3, W = 4)` batches (`Earned DraftDepth`),
     * Heavy (`14/14` valid heads) and rotated water-filled light (`12/14` valid +
       `2` zero-padded dummy heads) `TP=3` ranks (verifying zero dummy state DRAM writes),
     * `PAD_SLOT_ID = -1` and `NULL_BLOCK_ID = 0` dummy CUDA-graph padding slots and
       trailing CUDA-graph replay rows,
     * Both `dim_first=True` and `dim_first=False` strided `conv_state` + strided `qkv_gate`.
   - Proves strict **`0-ULP` batch invariance** (`0` mismatched bits in `[W, 896]` BF16
     `normed_out`, `[9856, 6]` BF16 `conv_state`, and `[14, 64, 128]` FP32 `ssm_state`
     snapshots across `S = 1` vs `S = 4` vs `S = 16`).
   - Verifies `install_sm121_gdp_hook()` runtime hook (`VLLM_NEMOCHONK_SM121_GDP="1"` vs `"0"`,
     `MistralLarge5GatedDeltaProduct` alias, and automatic prefill/`PIECEWISE` fallback).
2. Construction-Time Pre-Trimmed MoE Allocation + Streaming Weight Load (`pretrim_moe.py` + `tp_padding.py`):
   - Verifies `resolve_layer_moe_intermediate_size` across all `37` (`36` trunk + `1` MTP)
     MoE blocks on `TP=3` (`6144 -> 2048/rank` light vs `7680 -> 2560/rank` heavy) and
     `TP=5` (`5120 -> 1024/rank` light vs `7680 -> 1536/rank` heavy).
   - Proves peak allocated MoE parameter bytes drop by `>= 4.88 GiB/rank` (`4.910 GiB` peak /
     `4.878 GiB` post-BF12 on Ranks 1 & 2; `5.319 GiB` peak / `5.284 GiB` post-BF12 on Rank 0)
     with **`0` pad-fill writes** during streaming `load_weights()`.
   - Proves `0-ULP` bit-for-bit forward equivalence of pre-trimmed vs padded uneven-TP
     routed MXFP4 + shared BF16 experts across `TP=3` and `TP=5`.
3. Recipe & Patch Stack Validation:
   - `tp3-triangle` (`12.00 GiB` KV = `12884901888`, `max_num_seqs = 24`) and
     `tp3-triangle-4k` (`10.50 GiB` KV = `11274289152`, `max_model_len = 1048576`),
   - Zero-fuzz `patch -p1 --fuzz=0 --no-backup-if-mismatch` + `py_compile` across `0001..0022`.
"""

from __future__ import annotations

import ctypes
import json
import math
import os
from pathlib import Path
import py_compile
import shutil
import subprocess
import sys
import tempfile
import types
from types import SimpleNamespace
from typing import Any
import unittest

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
PKG_SRC = REPO_ROOT / "packages" / "spark_nemochonk"
if str(PKG_SRC) not in sys.path:
    sys.path.insert(0, str(PKG_SRC))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import recipe  # noqa: E402
from spark_nemochonk.placement import (  # noqa: E402
    compute_nemochonk_shard_plan,
    logical_shard_extents,
)
from spark_nemochonk.pretrim_moe import (  # noqa: E402
    is_pretrim_moe_enabled,
    resolve_layer_moe_intermediate_size,
    resolve_layer_moe_shard_info,
    resolve_moe_block_index,
)
from spark_nemochonk.sm121_gdp import (  # noqa: E402
    _GDP_LIBS_BY_PATH,
    install_sm121_gdp_hook,
    launch_sm121_gdp_prep,
    launch_sm121_gdp_recurrent_gated_norm,
    load_sm121_gdp_lib,
    reference_gdp_prep,
    reference_gdp_recurrent_and_rmsnorm_gated,
    resolve_layer_gdp_valid_heads,
    try_sm121_gdp_decode_and_norm,
)
from spark_nemochonk.tp_padding import (  # noqa: E402
    apply_tp_padding_to_vllm_config,
    compute_tp_geometry,
    pad_and_permute_nemochonk_weight,
)
from spark_nemochonk.zero_skip import SUPPORTED_INTERMEDIATE_SHARDS  # noqa: E402

PAD_SLOT_ID = -1
NULL_BLOCK_ID = 0

# Exact E2M1 MXFP4 lookup table matching `b12x` / `zero_skip.cu`.
_FP4_E2M1_TABLE = torch.tensor(
    [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ],
    dtype=torch.float32,
)


def _make_flash_configs(tp_size: int = 3) -> tuple[SimpleNamespace, SimpleNamespace, SimpleNamespace]:
    params = json.loads((REPO_ROOT / "data" / "flash-params.json").read_text(encoding="utf-8"))
    text_cfg = SimpleNamespace(
        model_type="mistral_large5",
        hidden_size=params["dim"],
        hybrid_layer_pattern=params["hybrid_layer_pattern"],
        linear_num_key_heads=params["gdp"]["n_qk_heads"],
        linear_num_value_heads=params["gdp"]["n_v_heads"],
        linear_key_head_dim=params["gdp"]["qk_head_dim"],
        linear_value_head_dim=params["gdp"]["v_head_dim"],
        linear_num_householder=params["gdp"]["num_householder"],
        linear_conv_kernel_dim=params["gdp"]["conv_kernel_size"],
        linear_decay_lower_bound=params["gdp"]["decay"]["lower_bound"],
        num_attention_heads=params["n_heads"],
        num_key_value_heads=params["n_kv_heads"],
        head_dim=params["head_dim"],
        moe_intermediate_size=params["moe"]["expert_hidden_dim"],
        intermediate_size=params["hidden_dim"],
        moe_latent_size=params["moe"]["expert_latent_dim"],
        n_routed_experts=params["moe"]["num_experts"],
        num_experts_per_tok=params["moe"]["num_experts_per_tok"],
        n_shared_experts=params["moe"]["num_shared_experts"],
        activation_tanh_clamp_scale=params["squared_relu_tanh_clamp_scale"],
        rms_norm_eps=params["norm_eps"],
        vocab_size=params["vocab_size"],
    )
    draft_cfg = SimpleNamespace(
        model_type="mistral_large5_mtp",
        hidden_size=params["dim"],
        hybrid_layer_pattern="*E",
        num_attention_heads=params["n_heads"],
        head_dim=params["head_dim"],
        moe_intermediate_size=params["moe"]["expert_hidden_dim"],
        intermediate_size=params["hidden_dim"],
        moe_latent_size=params["moe"]["expert_latent_dim"],
        n_routed_experts=params["moe"]["num_experts"],
        num_experts_per_tok=params["moe"]["num_experts_per_tok"],
        n_shared_experts=params["moe"]["num_shared_experts"],
        activation_tanh_clamp_scale=params["squared_relu_tanh_clamp_scale"],
        rms_norm_eps=params["norm_eps"],
        vocab_size=params["vocab_size"],
    )
    vllm_cfg = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=text_cfg,
            hf_config=SimpleNamespace(text_config=text_cfg, vision_config=None),
            multimodal_config=None,
        ),
        parallel_config=SimpleNamespace(tensor_parallel_size=tp_size),
        speculative_config=SimpleNamespace(
            draft_tensor_parallel_size=None,
            draft_model_config=SimpleNamespace(
                hf_text_config=draft_cfg,
                hf_config=SimpleNamespace(text_config=draft_cfg),
            ),
        ),
    )
    apply_tp_padding_to_vllm_config(vllm_cfg)
    return text_cfg, draft_cfg, vllm_cfg


def _dequant_mxfp4_f32(packed_u8: torch.Tensor, scale_u8: torch.Tensor) -> torch.Tensor:
    low = (packed_u8 & 0x0F).to(torch.long)
    high = ((packed_u8 >> 4) & 0x0F).to(torch.long)
    vals = torch.stack((_FP4_E2M1_TABLE[low], _FP4_E2M1_TABLE[high]), dim=-1).reshape(
        packed_u8.shape[0], packed_u8.shape[1] * 2
    )
    scales = torch.pow(2.0, scale_u8.to(torch.float32) - 127.0).repeat_interleave(32, dim=-1)
    return vals * scales


def _clamped_relu2_bf16_exact(x_bf16: torch.Tensor, clamp_scale: float = 16.0) -> torch.Tensor:
    xf = x_bf16.to(torch.float32)
    clamped = (float(clamp_scale) * torch.tanh(xf * (1.0 / float(clamp_scale)))).to(torch.bfloat16)
    pos = torch.clamp_min(clamped.to(torch.float32), 0.0)
    return (pos * pos).to(torch.bfloat16)


class TestWave2BSM121GDPAndPreTrim(unittest.TestCase):
    _TMP_DIR: tempfile.TemporaryDirectory[str] | None = None
    _HOST_SO_PATH: Path | None = None
    _LIB: ctypes.CDLL | None = None

    @classmethod
    def setUpClass(cls) -> None:
        compiler = shutil.which("clang++") or shutil.which("c++")
        assert compiler is not None, "clang++ or c++ compiler required on M3"
        cls._TMP_DIR = tempfile.TemporaryDirectory()
        tmp = Path(cls._TMP_DIR.name)
        cls._HOST_SO_PATH = tmp / "libsm121_gdp_host.so"
        cu_src = PKG_SRC / "spark_nemochonk" / "csrc" / "sm121_gdp.cu"

        # 1. Compile actual `csrc/sm121_gdp.cu` as strict C++17 host shared library:
        subprocess.run(
            [
                compiler,
                "-x",
                "c++",
                "-O2",
                "-std=c++17",
                "-ffp-contract=off",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-shared",
                "-fPIC",
                str(cu_src),
                "-o",
                str(cls._HOST_SO_PATH),
            ],
            check=True,
        )
        cls._LIB = load_sm121_gdp_lib(str(cls._HOST_SO_PATH))
        assert cls._LIB is not None

        # 2. Also syntax/type-check the `#ifdef __CUDACC__` CUDA `__global__` kernel bodies
        #    with `-Wall -Wextra -Werror` so zero CUDA-only typos can slip through offline:
        cu_text = cu_src.read_text(encoding="utf-8")
        abi_pos = cu_text.index('extern "C" int sm121_gdp_abi_version()')
        cuda_stub = r"""
#include <cstdint>
struct dim3 {
    unsigned int x, y, z;
    constexpr dim3(unsigned int a = 1, unsigned int b = 1, unsigned int c = 1) : x(a), y(b), z(c) {}
};
struct uint4 { uint32_t x, y, z, w; };
struct float4 { float x, y, z, w; };
inline float4 make_float4(float a, float b, float c, float d) { return {a, b, c, d}; }
extern dim3 blockIdx, threadIdx;
inline void __syncthreads() {}
inline float __shfl_xor_sync(uint32_t, float v, int) { return v; }
#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __shared__ static
#define __restrict__ __restrict
#define __align__(n) __attribute__((aligned(n)))
#define __launch_bounds__(a, b)
"""
        cuda_body = (
            cu_text[:abi_pos]
            .replace("#ifdef __CUDACC__\n#include <cuda_runtime.h>", "#if 0")
            .replace("#ifdef __CUDACC__", "#if 1")
            + "\nextern \"C\" void* _ref_cuda_kernels(int* max_hh) {\n"
            + "    *max_hh = kMaxHouseholder;\n"
            + "    return reinterpret_cast<void*>(&sm121_gdp_prep_kernel != nullptr && &sm121_gdp_recurrent_gated_norm_kernel != nullptr);\n"
            + "}\n"
        )
        cuda_check_cpp = tmp / "check_sm121_gdp_cuda_bodies.cpp"
        cuda_check_cpp.write_text(cuda_stub + "\n" + cuda_body, encoding="utf-8")
        subprocess.run(
            [
                compiler,
                "-O2",
                "-std=c++17",
                "-ffp-contract=off",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-fsyntax-only",
                str(cuda_check_cpp),
            ],
            check=True,
        )

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._HOST_SO_PATH is not None:
            _GDP_LIBS_BY_PATH.pop(str(cls._HOST_SO_PATH), None)
        if cls._TMP_DIR is not None:
            cls._TMP_DIR.cleanup()

    def _build_gdp_layer_weights(
        self,
        seed: int,
        local_heads: int = 14,
        n_valid_heads: int = 14,
        hidden_size: int = 5632,
        num_householder: int = 3,
        head_k_dim: int = 128,
        head_v_dim: int = 64,
    ) -> dict[str, torch.Tensor]:
        g = torch.Generator(device="cpu").manual_seed(seed)
        q_dim = local_heads * head_k_dim
        k_dim = local_heads * num_householder * head_k_dim
        v_dim = local_heads * num_householder * head_v_dim
        conv_dim = q_dim + k_dim + v_dim
        out_dim = local_heads * head_v_dim

        conv_weight = (torch.randn((conv_dim, 4), generator=g, dtype=torch.float32) * 0.25).to(
            torch.bfloat16
        )
        w_decay_beta = (
            torch.randn(
                (local_heads * (1 + num_householder), hidden_size),
                generator=g,
                dtype=torch.float32,
            )
            * 0.04
        ).to(torch.bfloat16)
        a_log = torch.empty((local_heads,), dtype=torch.float32).uniform_(-2.0, 1.5, generator=g)
        dt_bias = torch.empty((local_heads,), dtype=torch.float32).uniform_(-1.0, 1.0, generator=g)
        norm_weight = (
            torch.empty((out_dim,), dtype=torch.float32).uniform_(0.5, 1.5, generator=g)
        ).to(torch.bfloat16)

        if n_valid_heads < local_heads:
            # Zero-padded uneven-TP dummy heads (matching `tp_padding.py` `_pad_and_permute_dim`):
            conv_weight[n_valid_heads * head_k_dim : q_dim] = 0
            conv_weight[
                q_dim + n_valid_heads * num_householder * head_k_dim : q_dim + k_dim
            ] = 0
            conv_weight[
                q_dim + k_dim + n_valid_heads * num_householder * head_v_dim : conv_dim
            ] = 0
            w_decay_beta[n_valid_heads:local_heads] = 0
            w_decay_beta[
                local_heads + n_valid_heads * num_householder : local_heads * (1 + num_householder)
            ] = 0
            a_log[n_valid_heads:] = 0
            dt_bias[n_valid_heads:] = 0
            norm_weight[n_valid_heads * head_v_dim :] = 0

        return {
            "conv_weight": conv_weight,
            "w_decay_beta": w_decay_beta,
            "a_log": a_log,
            "dt_bias": dt_bias,
            "norm_weight": norm_weight,
        }

    def _zero_padded_qkv_gate_channels(
        self,
        qkv_gate: torch.Tensor,
        local_heads: int,
        n_valid_heads: int,
        num_householder: int = 3,
        head_k_dim: int = 128,
        head_v_dim: int = 64,
    ) -> None:
        if n_valid_heads >= local_heads:
            return
        q_dim = local_heads * head_k_dim
        k_dim = local_heads * num_householder * head_k_dim
        v_dim = local_heads * num_householder * head_v_dim
        conv_dim = q_dim + k_dim + v_dim
        qkv_gate[:, n_valid_heads * head_k_dim : q_dim] = 0
        qkv_gate[:, q_dim + n_valid_heads * num_householder * head_k_dim : q_dim + k_dim] = 0
        qkv_gate[:, q_dim + k_dim + n_valid_heads * num_householder * head_v_dim : conv_dim] = 0
        qkv_gate[:, conv_dim + n_valid_heads * head_v_dim :] = 0

    def _assert_cpp_matches_reference(
        self,
        *,
        qkv_gate: torch.Tensor,
        hidden_states: torch.Tensor,
        conv_state: torch.Tensor,
        ssm_state: torch.Tensor,
        weights: dict[str, torch.Tensor],
        state_indices: torch.Tensor,
        query_start_loc: torch.Tensor | None,
        num_accepted_tokens: torch.Tensor | None,
        local_heads: int,
        n_valid_heads: int,
        num_householder: int = 3,
        null_block_id: int = NULL_BLOCK_ID,
        norm_before_gate: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert self._LIB is not None
        head_k_dim, head_v_dim = 128, 64
        q_dim = local_heads * head_k_dim
        k_dim = local_heads * num_householder * head_k_dim
        v_dim = local_heads * num_householder * head_v_dim
        conv_dim = q_dim + k_dim + v_dim
        out_dim = local_heads * head_v_dim
        num_tokens = int(qkv_gate.shape[0])

        # Clone inputs for C++ kernel vs PyTorch reference:
        qkv_gate_cpp = qkv_gate.clone()
        qkv_gate_ref = qkv_gate.clone()

        # Preserve transposed stride layout if `conv_state` is non-dim-first!
        if conv_state.stride(1) == 1 and conv_state.stride(2) == conv_dim:
            cs_cpp = conv_state.transpose(-1, -2).clone().transpose(-1, -2)
            cs_ref = conv_state.transpose(-1, -2).clone().transpose(-1, -2)
        else:
            cs_cpp = conv_state.clone()
            cs_ref = conv_state.clone()

        ssm_cpp = ssm_state.clone()
        ssm_ref = ssm_state.clone()

        # Inject non-zero sentinel values into dummy heads [n_valid_heads : local_heads] on `ssm_cpp`
        # and `cs_cpp` to PROVE Kernel A and Kernel B skip dummy state DRAM reads/writes completely!
        if n_valid_heads < local_heads:
            ssm_cpp[:, n_valid_heads:, :, :] = 777.25
            cs_cpp[:, n_valid_heads * head_k_dim : q_dim, :] = torch.tensor(
                13.5, dtype=torch.bfloat16
            )
            # While reference keeps standard zero-initialized dummy head states:
            ssm_ref[:, n_valid_heads:, :, :] = 0.0
            cs_ref[:, n_valid_heads * head_k_dim : q_dim, :] = 0

        conv_slots = state_indices[:, 0] if state_indices.ndim == 2 else state_indices
        mixed_cpp, gate_cpp = qkv_gate_cpp[:, :conv_dim], qkv_gate_cpp[:, conv_dim:]
        mixed_ref, gate_ref = qkv_gate_ref[:, :conv_dim], qkv_gate_ref[:, conv_dim:]

        # Execute C++17 Kernel A + Kernel B:
        decay_cpp, beta_cpp = launch_sm121_gdp_prep(
            mixed_qkv=mixed_cpp,
            conv_state=cs_cpp,
            conv_weight=weights["conv_weight"],
            conv_slots=conv_slots,
            hidden_states=hidden_states,
            decay_beta_weight=weights["w_decay_beta"],
            local_v_heads=local_heads,
            n_valid_heads=n_valid_heads,
            num_householder=num_householder,
            head_k_dim=head_k_dim,
            head_v_dim=head_v_dim,
            null_block_id=null_block_id,
            query_start_loc=query_start_loc,
            num_accepted_tokens=num_accepted_tokens,
            lib=self._LIB,
        )
        q_cpp = mixed_cpp[:, :q_dim].view(num_tokens, local_heads, head_k_dim)
        k_cpp = mixed_cpp[:, q_dim : q_dim + k_dim].view(
            num_tokens, local_heads, num_householder, head_k_dim
        )
        v_cpp = mixed_cpp[:, q_dim + k_dim :].view(
            num_tokens, local_heads, num_householder, head_v_dim
        )
        normed_cpp = torch.full(
            (num_tokens, out_dim), float("nan"), dtype=torch.bfloat16
        )
        launch_sm121_gdp_recurrent_gated_norm(
            q=q_cpp,
            k=k_cpp,
            v=v_cpp,
            gate=gate_cpp,
            decay=decay_cpp,
            beta_logits=beta_cpp,
            a_log=weights["a_log"],
            dt_bias=weights["dt_bias"],
            norm_weight=weights["norm_weight"],
            ssm_state=ssm_cpp,
            state_indices=state_indices,
            query_start_loc=query_start_loc,
            num_accepted_tokens=num_accepted_tokens,
            normed_out=normed_cpp,
            n_valid_heads=n_valid_heads,
            null_block_id=null_block_id,
            scale=1.0 / math.sqrt(head_k_dim),
            decay_lower_bound=-20.0,
            use_qk_l2norm_in_kernel=True,
            rms_norm_eps=1e-5,
            norm_before_gate=norm_before_gate,
            lib=self._LIB,
        )

        # Execute PyTorch Reference:
        decay_ref, beta_ref = reference_gdp_prep(
            mixed_qkv=mixed_ref,
            conv_state=cs_ref,
            conv_weight=weights["conv_weight"],
            conv_slots=conv_slots,
            hidden_states=hidden_states,
            decay_beta_weight=weights["w_decay_beta"],
            local_v_heads=local_heads,
            num_householder=num_householder,
            null_block_id=null_block_id,
            query_start_loc=query_start_loc,
            num_accepted_tokens=num_accepted_tokens,
        )
        q_ref = mixed_ref[:, :q_dim].view(num_tokens, local_heads, head_k_dim)
        k_ref = mixed_ref[:, q_dim : q_dim + k_dim].view(
            num_tokens, local_heads, num_householder, head_k_dim
        )
        v_ref = mixed_ref[:, q_dim + k_dim :].view(
            num_tokens, local_heads, num_householder, head_v_dim
        )
        normed_ref = reference_gdp_recurrent_and_rmsnorm_gated(
            q=q_ref,
            k=k_ref,
            v=v_ref,
            gate=gate_ref,
            decay=decay_ref,
            beta_logits=beta_ref,
            a_log=weights["a_log"],
            dt_bias=weights["dt_bias"],
            norm_weight=weights["norm_weight"],
            ssm_state=ssm_ref,
            state_indices=state_indices,
            query_start_loc=query_start_loc,
            num_accepted_tokens=num_accepted_tokens,
            null_block_id=null_block_id,
            scale=1.0 / math.sqrt(head_k_dim),
            decay_lower_bound=-20.0,
            use_qk_l2norm_in_kernel=True,
            rms_norm_eps=1e-5,
            norm_before_gate=norm_before_gate,
        )

        # 1. Verify dummy heads were untouched in state buffers and zeroed in outputs:
        if n_valid_heads < local_heads:
            self.assertTrue(torch.all(ssm_cpp[:, n_valid_heads:, :, :] == 777.25).item())
            self.assertTrue(
                torch.all(
                    cs_cpp[:, n_valid_heads * head_k_dim : q_dim, :]
                    == torch.tensor(13.5, dtype=torch.bfloat16)
                ).item()
            )
            self.assertEqual(
                int((normed_cpp[:, n_valid_heads * head_v_dim :].view(torch.uint16) != 0).sum().item()),
                0,
            )

        # 2. Verify 0-ULP exact match on `decay` & `beta_logits` (pure FP32 multiply-add tree!):
        torch.testing.assert_close(decay_cpp, decay_ref, rtol=0.0, atol=0.0)
        torch.testing.assert_close(beta_cpp, beta_ref, rtol=0.0, atol=0.0)

        # 3. Verify `conv_state` (valid channels) & `mixed_qkv` BF16 match:
        valid_q_end = n_valid_heads * head_k_dim
        valid_k_end = q_dim + n_valid_heads * num_householder * head_k_dim
        valid_v_end = q_dim + k_dim + n_valid_heads * num_householder * head_v_dim
        for sl in (
            slice(0, valid_q_end),
            slice(q_dim, valid_k_end),
            slice(q_dim + k_dim, valid_v_end),
        ):
            self.assertTrue(
                torch.equal(
                    cs_cpp[:, sl, :].view(torch.uint16),
                    cs_ref[:, sl, :].view(torch.uint16),
                ),
                f"conv_state differed in slice {sl}",
            )
            # Check BF16 ULP distance on post-SiLU mixed_qkv (libm expf vs PyTorch Sleef exp):
            diff_qkv = (
                mixed_cpp[:, sl].view(torch.int16).to(torch.int32)
                - mixed_ref[:, sl].view(torch.int16).to(torch.int32)
            ).abs()
            self.assertLessEqual(int(diff_qkv.max().item()), 1)
            self.assertEqual(int((diff_qkv > 0).sum().item()), 0)

        # 4. Verify `normed_out` BF16 (`0-ULP` bitwise match!) and `ssm_state` FP32:
        self.assertFalse(torch.isnan(normed_cpp).any().item())
        out_ulp = (
            normed_cpp.view(torch.int16).to(torch.int32)
            - normed_ref.view(torch.int16).to(torch.int32)
        ).abs()
        self.assertEqual(
            int(out_ulp.max().item()),
            0,
            f"normed_out max BF16 ULP={int(out_ulp.max().item())} (nonzero count={int((out_ulp > 0).sum().item())})",
        )
        torch.testing.assert_close(
            ssm_cpp[:, :n_valid_heads, :, :],
            ssm_ref[:, :n_valid_heads, :, :],
            rtol=0.0,
            atol=0.0,
        )
        return normed_cpp, cs_cpp, ssm_cpp

    def test_sm121_gdp_non_spec_w1_heavy_and_light_tp3_ranks(self) -> None:
        """Verify `M = 1..16` non-speculative target decode (`W = 1`, `S in {1, 4, 16}`) on heavy (14/14) and light (12/14) TP=3 ranks."""
        local_heads = 14
        conv_dim = local_heads * (128 + 3 * 128 + 3 * 64)  # 9856
        out_dim = local_heads * 64  # 896
        num_slots = 24

        for n_valid in (14, 12):
            weights = self._build_gdp_layer_weights(seed=100 + n_valid, n_valid_heads=n_valid)
            for dim_first in (True, False):
                for s_batch in (1, 4, 16):
                    g = torch.Generator(device="cpu").manual_seed(1000 + n_valid * 37 + s_batch)
                    qkv_gate = (
                        torch.randn((s_batch, conv_dim + out_dim), generator=g) * 0.4
                    ).to(torch.bfloat16)
                    self._zero_padded_qkv_gate_channels(qkv_gate, local_heads, n_valid)
                    hidden = (torch.randn((s_batch, 5632), generator=g) * 0.3).to(torch.bfloat16)

                    # Full speculative conv_len = 3 + 3 = 6 even during W=1 non-spec decode!
                    if dim_first:
                        conv_state = (
                            torch.randn((num_slots, conv_dim, 6), generator=g) * 0.2
                        ).to(torch.bfloat16)
                    else:
                        conv_state = (
                            (torch.randn((num_slots, 6, conv_dim), generator=g) * 0.2)
                            .to(torch.bfloat16)
                            .transpose(-1, -2)
                        )
                    ssm_state = torch.randn(
                        (num_slots, local_heads, 64, 128), generator=g, dtype=torch.float32
                    ) * 0.15

                    slots = torch.arange(1, s_batch + 1, dtype=torch.int32)
                    qsl = torch.arange(0, s_batch + 1, dtype=torch.int32)

                    self._assert_cpp_matches_reference(
                        qkv_gate=qkv_gate,
                        hidden_states=hidden,
                        conv_state=conv_state,
                        ssm_state=ssm_state,
                        weights=weights,
                        state_indices=slots[:, None],
                        query_start_loc=qsl,
                        num_accepted_tokens=None,
                        local_heads=local_heads,
                        n_valid_heads=n_valid,
                    )

    def test_sm121_gdp_spec_verify_w3_w4_and_ragged_earned_draftdepth_with_pad_slots(self) -> None:
        """Verify `W = 3` (`MTP=2`), `W = 4` (`MTP=3`), mixed ragged `(W=1, W=3, W=4)`, and `PAD_SLOT_ID=-1` / `NULL_BLOCK_ID=0` dummy slots."""
        local_heads = 14
        conv_dim = 9856
        out_dim = 896
        num_slots = 96

        for n_valid in (14, 12):
            weights = self._build_gdp_layer_weights(seed=300 + n_valid, n_valid_heads=n_valid)

            # 1. Uniform W = 3 (MTP=2) and W = 4 (MTP=3) across S in {1, 4, 16}:
            for width in (3, 4):
                for s_batch in (1, 4, 16):
                    g = torch.Generator(device="cpu").manual_seed(
                        2000 + n_valid * 97 + width * 19 + s_batch
                    )
                    m_toks = s_batch * width
                    qkv_gate = (
                        torch.randn((m_toks, conv_dim + out_dim), generator=g) * 0.35
                    ).to(torch.bfloat16)
                    self._zero_padded_qkv_gate_channels(qkv_gate, local_heads, n_valid)
                    hidden = (torch.randn((m_toks, 5632), generator=g) * 0.25).to(torch.bfloat16)
                    conv_state = (
                        torch.randn((num_slots, conv_dim, 6), generator=g) * 0.2
                    ).to(torch.bfloat16)
                    ssm_state = torch.randn(
                        (num_slots, local_heads, 64, 128), generator=g, dtype=torch.float32
                    ) * 0.15

                    state_indices = torch.arange(
                        1, s_batch * 4 + 1, dtype=torch.int32
                    ).reshape(s_batch, 4)
                    qsl = torch.arange(0, (s_batch + 1) * width, width, dtype=torch.int32)
                    accepted = torch.tensor(
                        [((i % width) + 1) for i in range(s_batch)], dtype=torch.int32
                    )

                    self._assert_cpp_matches_reference(
                        qkv_gate=qkv_gate,
                        hidden_states=hidden,
                        conv_state=conv_state,
                        ssm_state=ssm_state,
                        weights=weights,
                        state_indices=state_indices,
                        query_start_loc=qsl,
                        num_accepted_tokens=accepted,
                        local_heads=local_heads,
                        n_valid_heads=n_valid,
                    )

            # 2. Mixed ragged (W=1, W=3, W=4) Earned DraftDepth + PAD_SLOT_ID=-1 + NULL_BLOCK_ID=0 + trailing graph padding:
            g = torch.Generator(device="cpu").manual_seed(5555 + n_valid)
            # 7 sequences in captured graph: lengths [4, 1, 3, 2, 4, 1, 0] + 1 PAD_SLOT_ID(-1) sequence of len 2 + 3 trailing graph-pad rows!
            lengths = [4, 1, 3, 2, 4, 2, 0]
            live_toks = sum(lengths)
            captured_toks = live_toks + 3  # 3 trailing unreferenced CUDA-graph padding rows!
            qsl = torch.tensor(
                [0, 4, 5, 8, 10, 14, 16, 16], dtype=torch.int32
            )
            state_indices = torch.tensor(
                [
                    [1, 2, 3, 4],
                    [5, 0, 0, 0],
                    [9, 10, 11, -1],
                    [13, 14, -1, -1],
                    [17, 18, 19, 20],
                    [PAD_SLOT_ID, PAD_SLOT_ID, PAD_SLOT_ID, PAD_SLOT_ID],  # dummy PAD_SLOT_ID=-1!
                    [NULL_BLOCK_ID, NULL_BLOCK_ID, NULL_BLOCK_ID, NULL_BLOCK_ID],  # dummy NULL_BLOCK_ID=0!
                ],
                dtype=torch.int32,
            )
            accepted = torch.tensor([3, 1, 2, 4, 1, 1, 1], dtype=torch.int32)
            # Note seq 3 has accepted=4 -> i_read=3 -> state_indices[3, 3] == -1 (PAD_SLOT_ID test!),
            # let's make seq 3 have valid init slot 15 at col 3 so seq 3 runs 2 live tokens while seq 5 tests PAD_SLOT_ID=-1!
            state_indices[3, 3] = 15

            qkv_gate = (
                torch.randn((captured_toks, conv_dim + out_dim), generator=g) * 0.35
            ).to(torch.bfloat16)
            self._zero_padded_qkv_gate_channels(qkv_gate, local_heads, n_valid)
            hidden = (torch.randn((captured_toks, 5632), generator=g) * 0.25).to(torch.bfloat16)
            conv_state = (torch.randn((32, conv_dim, 6), generator=g) * 0.2).to(torch.bfloat16)
            ssm_state = torch.randn((32, local_heads, 64, 128), generator=g, dtype=torch.float32) * 0.15

            cs_slot0_before = conv_state[0].clone()
            ssm_slot0_before = ssm_state[0].clone()

            normed_out, cs_after, ssm_after = self._assert_cpp_matches_reference(
                qkv_gate=qkv_gate,
                hidden_states=hidden,
                conv_state=conv_state,
                ssm_state=ssm_state,
                weights=weights,
                state_indices=state_indices,
                query_start_loc=qsl,
                num_accepted_tokens=accepted,
                local_heads=local_heads,
                n_valid_heads=n_valid,
            )
            # Slot 0 (NULL_BLOCK_ID) and trailing CUDA-graph replay rows [16:19] + PAD_SLOT_ID rows [14:16] are untouched / zeroed:
            self.assertTrue(
                torch.equal(
                    cs_after[0, : n_valid * 128].view(torch.uint16),
                    cs_slot0_before[: n_valid * 128].view(torch.uint16),
                )
            )
            self.assertTrue(
                torch.equal(
                    ssm_after[0, :n_valid].view(torch.uint32),
                    ssm_slot0_before[:n_valid].view(torch.uint32),
                )
            )
            self.assertEqual(int((normed_out[14:].view(torch.uint16) != 0).sum().item()), 0)

    def test_sm121_gdp_strict_zero_ulp_batch_invariance_s1_s4_s16(self) -> None:
        """Prove `0-ULP` (`0` mismatched bits!) batch invariance across `S = 1`, `S = 4`, and `S = 16` (`M = 1..64`)."""
        assert self._LIB is not None
        local_heads = 14
        conv_dim = 9856
        out_dim = 896
        num_slots = 96

        for n_valid in (14, 12):
            weights = self._build_gdp_layer_weights(seed=700 + n_valid, n_valid_heads=n_valid)
            for width in (1, 3, 4):
                g_probe = torch.Generator(device="cpu").manual_seed(8000 + n_valid * 13 + width)
                probe_qkv_gate = (
                    torch.randn((width, conv_dim + out_dim), generator=g_probe) * 0.4
                ).to(torch.bfloat16)
                self._zero_padded_qkv_gate_channels(probe_qkv_gate, local_heads, n_valid)
                probe_hidden = (torch.randn((width, 5632), generator=g_probe) * 0.3).to(
                    torch.bfloat16
                )
                probe_cs_init = (torch.randn((conv_dim, 6), generator=g_probe) * 0.25).to(
                    torch.bfloat16
                )
                probe_ssm_init = (
                    torch.randn((local_heads, 64, 128), generator=g_probe, dtype=torch.float32)
                    * 0.2
                )
                if n_valid < local_heads:
                    probe_ssm_init[n_valid:] = 0.0
                probe_accepted = min(2, width)

                snapshots: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
                for s_batch, target_seq in ((1, 0), (4, 2), (16, 11)):
                    g_bg = torch.Generator(device="cpu").manual_seed(
                        9000 + s_batch * 101 + target_seq
                    )
                    m_toks = s_batch * width
                    qkv_gate = (
                        torch.randn((m_toks, conv_dim + out_dim), generator=g_bg) * 0.9
                    ).to(torch.bfloat16)
                    self._zero_padded_qkv_gate_channels(qkv_gate, local_heads, n_valid)
                    hidden = (torch.randn((m_toks, 5632), generator=g_bg) * 0.9).to(
                        torch.bfloat16
                    )
                    conv_state = (
                        torch.randn((num_slots, conv_dim, 6), generator=g_bg) * 0.5
                    ).to(torch.bfloat16)
                    ssm_state = (
                        torch.randn(
                            (num_slots, local_heads, 64, 128),
                            generator=g_bg,
                            dtype=torch.float32,
                        )
                        * 0.5
                    )
                    if n_valid < local_heads:
                        ssm_state[:, n_valid:] = 0.0

                    # Embed identical probe sequence at `target_seq`:
                    t0 = target_seq * width
                    qkv_gate[t0 : t0 + width] = probe_qkv_gate
                    hidden[t0 : t0 + width] = probe_hidden

                    state_indices = torch.arange(
                        1, s_batch * 4 + 1, dtype=torch.int32
                    ).reshape(s_batch, 4)
                    my_slots = state_indices[target_seq, :width]
                    conv_slot = int(state_indices[target_seq, 0].item())
                    conv_state[conv_slot] = probe_cs_init

                    if width == 1:
                        ssm_state[int(my_slots[0].item())] = probe_ssm_init
                        qsl = torch.arange(0, s_batch + 1, dtype=torch.int32)
                        accepted_t = None
                        si_arg = state_indices[:, :1]
                    else:
                        init_slot = int(state_indices[target_seq, probe_accepted - 1].item())
                        ssm_state[init_slot] = probe_ssm_init
                        qsl = torch.arange(0, (s_batch + 1) * width, width, dtype=torch.int32)
                        accepted_t = torch.ones((s_batch,), dtype=torch.int32)
                        accepted_t[target_seq] = probe_accepted
                        si_arg = state_indices

                    mixed = qkv_gate[:, :conv_dim]
                    gate = qkv_gate[:, conv_dim:]
                    decay, beta = launch_sm121_gdp_prep(
                        mixed_qkv=mixed,
                        conv_state=conv_state,
                        conv_weight=weights["conv_weight"],
                        conv_slots=si_arg[:, 0],
                        hidden_states=hidden,
                        decay_beta_weight=weights["w_decay_beta"],
                        local_v_heads=local_heads,
                        n_valid_heads=n_valid,
                        num_householder=3,
                        query_start_loc=qsl,
                        num_accepted_tokens=accepted_t,
                        lib=self._LIB,
                    )
                    q = mixed[:, : local_heads * 128].view(m_toks, local_heads, 128)
                    k = mixed[
                        :, local_heads * 128 : local_heads * 128 + local_heads * 3 * 128
                    ].view(m_toks, local_heads, 3, 128)
                    v = mixed[:, local_heads * 128 + local_heads * 3 * 128 :].view(
                        m_toks, local_heads, 3, 64
                    )
                    normed_out = launch_sm121_gdp_recurrent_gated_norm(
                        q=q,
                        k=k,
                        v=v,
                        gate=gate,
                        decay=decay,
                        beta_logits=beta,
                        a_log=weights["a_log"],
                        dt_bias=weights["dt_bias"],
                        norm_weight=weights["norm_weight"],
                        ssm_state=ssm_state,
                        state_indices=si_arg,
                        query_start_loc=qsl,
                        num_accepted_tokens=accepted_t,
                        n_valid_heads=n_valid,
                        lib=self._LIB,
                    )

                    snapshots.append(
                        (
                            normed_out[t0 : t0 + width].clone(),
                            conv_state[conv_slot].clone(),
                            ssm_state[my_slots.to(torch.long)].clone(),
                        )
                    )

                ref_out, ref_cs, ref_ssm = snapshots[0]
                for idx, (got_out, got_cs, got_ssm) in enumerate(snapshots[1:], start=1):
                    # 0 mismatched bits in [W, 896] BF16 normed_out:
                    self.assertEqual(
                        int((got_out.view(torch.uint16) != ref_out.view(torch.uint16)).sum().item()),
                        0,
                        f"Batch-invariance violation in normed_out (n_valid={n_valid}, W={width}, case={idx})",
                    )
                    # 0 mismatched bits in [9856, 6] BF16 conv_state (valid channels; dummy channels untouched):
                    if n_valid == local_heads:
                        self.assertEqual(
                            int((got_cs.view(torch.uint16) != ref_cs.view(torch.uint16)).sum().item()),
                            0,
                        )
                    else:
                        self.assertEqual(
                            int(
                                (
                                    got_cs[: n_valid * 128].view(torch.uint16)
                                    != ref_cs[: n_valid * 128].view(torch.uint16)
                                ).sum().item()
                            ),
                            0,
                        )
                    # 0 mismatched bits in [W, 14, 64, 128] FP32 ssm_state snapshots:
                    self.assertEqual(
                        int((got_ssm.view(torch.uint32) != ref_ssm.view(torch.uint32)).sum().item()),
                        0,
                        f"Batch-invariance violation in FP32 ssm_state (n_valid={n_valid}, W={width}, case={idx})",
                    )

    def test_sm121_gdp_runtime_hook_env_gate_and_prefill_fallback(self) -> None:
        """Verify `sm121_gdp.py` runtime hook (`VLLM_NEMOCHONK_SM121_GDP='1'` vs `'0'`, `MistralLarge5GatedDeltaProduct` alias, and prefill fallback)."""
        assert self._HOST_SO_PATH is not None
        text_cfg, _, _ = _make_flash_configs(tp_size=3)
        # Verify water-filling valid head resolution on TP=3:
        plan = compute_nemochonk_shard_plan(3, text_cfg.original_hybrid_layer_pattern)
        for block_idx, perm in plan["gdp"].items():
            counts = [
                resolve_layer_gdp_valid_heads(
                    text_cfg, f"model.layers.{block_idx}.self_attn", 3, r
                )
                for r in range(3)
            ]
            self.assertEqual(sorted(counts), [12, 14, 14])
            self.assertEqual(sum(counts), 40)
            light_rank = perm.index(2)
            self.assertEqual(counts[light_rank], 12)

        # Verify `try_sm121_gdp_decode_and_norm` end-to-end on a mock `MistralGDPAttention` layer:
        weights = self._build_gdp_layer_weights(seed=4242, local_heads=14, n_valid_heads=12)
        g = torch.Generator(device="cpu").manual_seed(9191)
        conv_state = (torch.randn((16, 9856, 6), generator=g) * 0.2).to(torch.bfloat16)
        ssm_state = torch.randn((16, 14, 64, 128), generator=g, dtype=torch.float32) * 0.15
        ssm_state[:, 12:] = 0.0

        metadata_decode = SimpleNamespace(
            num_prefills=0,
            num_prefill_tokens=0,
            num_decodes=0,
            num_decode_tokens=0,
            num_spec_decodes=2,
            num_spec_decode_tokens=8,
            num_actual_tokens=8,
            spec_state_indices_tensor=torch.tensor(
                [[1, 2, 3, 4], [5, 6, 7, 8]], dtype=torch.int32
            ),
            spec_query_start_loc=torch.tensor([0, 4, 8], dtype=torch.int32),
            num_accepted_tokens=torch.tensor([2, 4], dtype=torch.int32),
            non_spec_state_indices_tensor=None,
            non_spec_query_start_loc=None,
        )

        class MockGDPLayer:
            def __init__(self) -> None:
                self.config = text_cfg
                self.prefix = f"model.layers.{next(b for b, p in plan['gdp'].items() if p[0] == 2)}.self_attn"
                self.tp_size = 3
                self.conv_kernel_size = 4
                self.head_k_dim = 128
                self.head_v_dim = 64
                self.local_k_heads = 14
                self.local_v_heads = 14
                self.num_householder = 3
                self.decay_lower_bound = -20.0
                self.w_decay_beta = SimpleNamespace(weight=weights["w_decay_beta"])
                self.conv1d = SimpleNamespace(weight=weights["conv_weight"])
                self.A_log = weights["a_log"]
                self.dt_bias = weights["dt_bias"]
                self.o_norm = SimpleNamespace(
                    weight=weights["norm_weight"],
                    bias=None,
                    group_size=64,
                    eps=1e-5,
                    norm_before_gate=False,
                    activation="silu",
                )
                self.kv_cache = (conv_state, ssm_state)
                self.active_meta = metadata_decode

            def _metadata(self) -> Any:
                return self.active_meta

            def _conv_state_and_weight(self) -> tuple[torch.Tensor, torch.Tensor]:
                return self.kv_cache[0], self.conv1d.weight

            def _split_qkv(
                self, mixed_qkv: torch.Tensor
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                m = mixed_qkv.shape[0]
                q, k, v = mixed_qkv.split([14 * 128, 14 * 3 * 128, 14 * 3 * 64], dim=-1)
                return q.view(m, 14, 128), k.view(m, 14, 3, 128), v.view(m, 14, 3, 64)

        mock_layer = MockGDPLayer()
        qkv_gate = (torch.randn((8, 9856 + 896), generator=g) * 0.3).to(torch.bfloat16)
        self._zero_padded_qkv_gate_channels(qkv_gate, 14, 12)
        hidden = (torch.randn((8, 5632), generator=g) * 0.3).to(torch.bfloat16)

        old_env = {
            k: os.environ.get(k)
            for k in (
                "VLLM_NEMOCHONK_SM121_GDP",
                "VLLM_NEMOCHONK_SM121_GDP_LIB",
                "VLLM_NEMOCHONK_SM121_GDP_ALLOW_CPU",
            )
        }
        try:
            os.environ["VLLM_NEMOCHONK_SM121_GDP_LIB"] = str(self._HOST_SO_PATH)
            os.environ["VLLM_NEMOCHONK_SM121_GDP_ALLOW_CPU"] = "1"

            # 1) Disabled via env -> returns False immediately without touching state:
            os.environ["VLLM_NEMOCHONK_SM121_GDP"] = "0"
            out_buf = torch.empty((8, 896), dtype=torch.bfloat16)
            self.assertFalse(
                try_sm121_gdp_decode_and_norm(
                    mock_layer, qkv_gate[:, :9856], qkv_gate[:, 9856:], hidden, out_buf
                )
            )

            # 2) Enabled, but prefill batch (`num_prefills > 0`) -> falls back automatically:
            os.environ["VLLM_NEMOCHONK_SM121_GDP"] = "1"
            prefill_meta = SimpleNamespace(**{**metadata_decode.__dict__, "num_prefills": 1})
            self.assertFalse(
                try_sm121_gdp_decode_and_norm(
                    mock_layer,
                    qkv_gate[:, :9856],
                    qkv_gate[:, 9856:],
                    hidden,
                    out_buf,
                    metadata=prefill_meta,
                )
            )

            # 3) Enabled on spec-verify decode -> executes AoT C++17 kernels cleanly:
            self.assertTrue(
                try_sm121_gdp_decode_and_norm(
                    mock_layer, qkv_gate[:, :9856], qkv_gate[:, 9856:], hidden, out_buf
                )
            )
            self.assertFalse(torch.isnan(out_buf).any().item())
            self.assertEqual(
                int((out_buf[:, 12 * 64 :].view(torch.uint16) != 0).sum().item()), 0
            )

            # 4) Exercise `install_sm121_gdp_hook()` monkey-patching `MistralGDPAttention`
            #    (+ aliasing `MistralLarge5GatedDeltaProduct`) and verifying decode dispatch vs fallback:
            saved_mods: dict[str, Any] = {}
            mock_mod_names = (
                "vllm",
                "vllm.config",
                "vllm.compilation",
                "vllm.compilation.breakable_cudagraph",
                "vllm.forward_context",
                "vllm.models",
                "vllm.models.mistral",
                "vllm.models.mistral.mistral_large5",
                "vllm.models.mistral.mistral_large5.nvidia",
                "vllm.models.mistral.mistral_large5.nvidia.gdp",
                "vllm.models.mistral.mistral_large5.nvidia.sp_residual",
                "vllm.utils",
                "vllm.utils.torch_utils",
            )
            for mname in mock_mod_names:
                saved_mods[mname] = sys.modules.get(mname)
            try:
                import spark_nemochonk.sm121_gdp as sgdp_mod

                old_hook_flags = (sgdp_mod._HOOK_INSTALLED, sgdp_mod._CUSTOM_OP_REGISTERED)
                sgdp_mod._HOOK_INSTALLED = False
                sgdp_mod._CUSTOM_OP_REGISTERED = False

                registered_ops: dict[str, Any] = {}
                active_ctx = SimpleNamespace(
                    no_compile_layers={},
                    attn_metadata={"mock": metadata_decode},
                    cudagraph_runtime_mode="NONE",
                )

                class FakeMistralGDPAttention(MockGDPLayer):
                    def __init__(self) -> None:
                        super().__init__()
                        self.q_dim = 42 * 128
                        self.k_dim = 42 * 3 * 128
                        self.v_dim = 42 * 3 * 64
                        self.output_dim = 42 * 64
                        self.decay_beta_calls = 0
                        self.fallback_core_calls = 0
                        self.wqkv_gate = lambda x: (qkv_gate.clone(), None)
                        self.o_proj = lambda y: (y, None)

                    def _decay_beta(self, hs: torch.Tensor) -> torch.Tensor:
                        self.decay_beta_calls += 1
                        return hs.float() @ self.w_decay_beta.weight.float().T

                    def _forward_core(
                        self,
                        mqkv: torch.Tensor,
                        dec: torch.Tensor,
                        bet: torch.Tensor,
                        hs: torch.Tensor,
                        out: torch.Tensor,
                    ) -> None:
                        del mqkv, dec, bet, hs
                        self.fallback_core_calls += 1
                        out.fill_(1.25)

                    def forward(
                        self,
                        positions: Any,
                        hs: torch.Tensor,
                        qkv_in: torch.Tensor,
                    ) -> torch.Tensor:
                        del positions, qkv_in
                        return torch.zeros((hs.shape[0], 896), dtype=torch.bfloat16)

                for mname in mock_mod_names:
                    sys.modules[mname] = types.ModuleType(mname)
                sys.modules["vllm.config"].CUDAGraphMode = SimpleNamespace(  # type: ignore[attr-defined]
                    PIECEWISE="PIECEWISE", NONE="NONE"
                )
                sys.modules["vllm.compilation.breakable_cudagraph"].eager_break_during_capture = (  # type: ignore[attr-defined]
                    lambda fn: fn
                )
                sys.modules["vllm.forward_context"].get_forward_context = (  # type: ignore[attr-defined]
                    lambda: active_ctx
                )
                sys.modules["vllm.models.mistral.mistral_large5.nvidia"].gdp = (  # type: ignore[attr-defined]
                    sys.modules["vllm.models.mistral.mistral_large5.nvidia.gdp"]
                )
                sys.modules["vllm.models.mistral.mistral_large5.nvidia"].sp_residual = (  # type: ignore[attr-defined]
                    sys.modules["vllm.models.mistral.mistral_large5.nvidia.sp_residual"]
                )
                sys.modules["vllm.models.mistral.mistral_large5.nvidia.gdp"].MistralGDPAttention = (  # type: ignore[attr-defined]
                    FakeMistralGDPAttention
                )
                sys.modules["vllm.models.mistral.mistral_large5.nvidia.sp_residual"].call_row_parallel = (  # type: ignore[attr-defined]
                    lambda proj, x: proj(x)
                )

                def _reg_op(op_name: str, op_func: Any, mutates_args: list[str] | None = None) -> None:
                    del mutates_args
                    registered_ops[op_name] = op_func
                    if not hasattr(torch.ops, "vllm"):
                        return

                sys.modules["vllm.utils.torch_utils"].LayerNameType = str  # type: ignore[attr-defined]
                sys.modules["vllm.utils.torch_utils"]._encode_layer_name = lambda s: s  # type: ignore[attr-defined]
                sys.modules["vllm.utils.torch_utils"]._resolve_layer_name = lambda s: s  # type: ignore[attr-defined]
                sys.modules["vllm.utils.torch_utils"].direct_register_custom_op = _reg_op  # type: ignore[attr-defined]

                self.assertTrue(install_sm121_gdp_hook())
                gdp_stub = sys.modules["vllm.models.mistral.mistral_large5.nvidia.gdp"]
                self.assertIs(
                    getattr(gdp_stub, "MistralLarge5GatedDeltaProduct", None),
                    FakeMistralGDPAttention,
                )
                self.assertIn("mistral_large5_gdp_attention_and_norm", registered_ops)

                hooked_inst = FakeMistralGDPAttention()
                active_ctx.no_compile_layers[hooked_inst.prefix] = hooked_inst

                # Decode step skips separate `_decay_beta` GEMV and runs AoT SM121 kernels!
                out_hooked = hooked_inst.forward(None, hidden, hidden)
                self.assertEqual(hooked_inst.decay_beta_calls, 0)
                self.assertEqual(hooked_inst.fallback_core_calls, 0)
                self.assertFalse(torch.isnan(out_hooked).any().item())
                self.assertEqual(
                    int((out_hooked[:, 12 * 64 :].view(torch.uint16) != 0).sum().item()),
                    0,
                )

                # PIECEWISE CUDA-graph mode also falls back automatically:
                active_ctx.cudagraph_runtime_mode = "PIECEWISE"
                hooked_inst.o_norm = lambda y, z: y + (z * 0)
                _ = hooked_inst.forward(None, hidden, hidden)
                self.assertEqual(hooked_inst.decay_beta_calls, 1)
                self.assertEqual(hooked_inst.fallback_core_calls, 1)

                # Prefill step falls back to `_decay_beta` + `_forward_core` + `o_norm`:
                active_ctx.cudagraph_runtime_mode = "NONE"
                hooked_inst.active_meta = prefill_meta
                _ = hooked_inst.forward(None, hidden, hidden)
                self.assertEqual(hooked_inst.decay_beta_calls, 2)
                self.assertEqual(hooked_inst.fallback_core_calls, 2)
            finally:
                sgdp_mod._HOOK_INSTALLED, sgdp_mod._CUSTOM_OP_REGISTERED = old_hook_flags
                for mname, orig_mod in saved_mods.items():
                    if orig_mod is None:
                        sys.modules.pop(mname, None)
                    else:
                        sys.modules[mname] = orig_mod
        finally:
            for k, val in old_env.items():
                if val is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = val

    def test_pretrim_moe_byte_savings_zero_pad_writes_and_zero_ulp_tp3_tp5(self) -> None:
        """Prove Pre-Trimmed MoE drops peak bytes by `>= 4.88 GiB/rank` (`5.28-5.32 GiB` Rank 0) with `0` pad-fill writes and `0-ULP` forward parity on `TP=3` & `TP=5`."""
        # Ensure `zero_skip` supports pre-trimmed shard widths 2048 (TP=3), 1024 (TP=5), 768 (TP=6):
        for n_shard in (2560, 2048, 1792, 1536, 1280, 1024, 768):
            self.assertIn(n_shard, SUPPORTED_INTERMEDIATE_SHARDS)

        text_cfg3, draft_cfg3, _ = _make_flash_configs(tp_size=3)
        plan3 = compute_nemochonk_shard_plan(3, text_cfg3.original_hybrid_layer_pattern)
        moe_blocks = sorted(plan3["moe"].keys())
        self.assertEqual(len(moe_blocks), 37)  # 36 trunk + 1 MTP (block_idx = 52)
        self.assertEqual(moe_blocks[-1], 52)
        self.assertEqual(resolve_moe_block_index(draft_cfg3, "mtp.layers.0.mlp"), 52)
        self.assertEqual(resolve_moe_block_index(draft_cfg3, "model.layers.52.mlp"), 52)

        def _moe_layer_param_bytes(per_rank_inter: int, bf12_shared_packed: bool = False) -> int:
            # 512 MXFP4 routed experts (H_latent = 1536):
            w1_fp4 = 512 * per_rank_inter * (1536 // 2)
            w1_scale = 512 * per_rank_inter * (1536 // 32)
            w2_fp4 = 512 * 1536 * (per_rank_inter // 2)
            w2_scale = 512 * 1536 * (per_rank_inter // 32)
            # 1 BF16 shared expert (H = 5632): 16-bit at load_weights() peak, ~12-bit after BF12+CSR:
            shared_bpe_num, shared_bpe_den = (3, 2) if bf12_shared_packed else (2, 1)
            shared_bytes = (2 * 5632 * per_rank_inter * shared_bpe_num) // shared_bpe_den
            return w1_fp4 + w1_scale + w2_fp4 + w2_scale + shared_bytes

        old_env = os.environ.get("VLLM_NEMOCHONK_PRETRIM_MOE")
        try:
            os.environ["VLLM_NEMOCHONK_PRETRIM_MOE"] = "0"
            self.assertFalse(is_pretrim_moe_enabled())
            padded_peak = [0, 0, 0]
            padded_steady = [0, 0, 0]
            for b in moe_blocks:
                cfg_b = draft_cfg3 if b == 52 else text_cfg3
                pref = "mtp.layers.0.mlp" if b == 52 else f"model.layers.{b}.mlp"
                for r in range(3):
                    inter_all = resolve_layer_moe_intermediate_size(cfg_b, pref, 3, r)
                    self.assertEqual(inter_all, 7680)
                    padded_peak[r] += _moe_layer_param_bytes(inter_all // 3, False)
                    padded_steady[r] += _moe_layer_param_bytes(inter_all // 3, True)

            os.environ["VLLM_NEMOCHONK_PRETRIM_MOE"] = "1"
            self.assertTrue(is_pretrim_moe_enabled())
            trimmed_peak = [0, 0, 0]
            trimmed_steady = [0, 0, 0]
            light_counts = [0, 0, 0]
            for b in moe_blocks:
                cfg_b = draft_cfg3 if b == 52 else text_cfg3
                pref = "mtp.layers.0.mlp" if b == 52 else f"model.layers.{b}.mlp"
                per_rank_b = []
                for r in range(3):
                    inter_all = resolve_layer_moe_intermediate_size(cfg_b, pref, 3, r)
                    per_r = inter_all // 3
                    per_rank_b.append(per_r)
                    if per_r == 2048:
                        light_counts[r] += 1
                    trimmed_peak[r] += _moe_layer_param_bytes(per_r, False)
                    trimmed_steady[r] += _moe_layer_param_bytes(per_r, True)
                self.assertEqual(sorted(per_rank_b), [2048, 2560, 2560])
                self.assertEqual(sum(per_rank_b), 7168)

            # Rank 0 holds 13 light MoE layers (12 trunk + 1 MTP); Ranks 1 & 2 hold 12 each:
            self.assertEqual(light_counts, [13, 12, 12])
            peak_saved_gib = [
                (padded_peak[r] - trimmed_peak[r]) / (1024**3) for r in range(3)
            ]
            steady_saved_gib = [
                (padded_steady[r] - trimmed_steady[r]) / (1024**3) for r in range(3)
            ]
            for r in range(3):
                self.assertGreaterEqual(peak_saved_gib[r], 4.88)
            self.assertGreaterEqual(peak_saved_gib[0], 5.28)
            self.assertGreaterEqual(steady_saved_gib[0], 5.28)

            # Verify streaming weight load + 0-ULP forward equivalence across TP=3 and TP=5
            # covering ALL distinct water-filling permutations across all 37 MoE blocks!
            for tp_size in (3, 5):
                t_cfg, d_cfg, _ = _make_flash_configs(tp_size=tp_size)
                geom_tp = compute_tp_geometry(t_cfg, tp_size)
                plan_tp = compute_nemochonk_shard_plan(
                    tp_size,
                    t_cfg.original_hybrid_layer_pattern,
                    orig_gdp_heads=geom_tp.orig_gdp_heads,
                    padded_gdp_heads=geom_tp.padded_gdp_heads,
                    orig_dsa_heads=geom_tp.orig_dsa_heads,
                    padded_dsa_heads=geom_tp.padded_dsa_heads,
                    orig_moe_inter=geom_tp.orig_moe_inter,
                    padded_moe_inter=geom_tp.padded_moe_inter,
                    orig_mlp_inter=geom_tp.orig_mlp_inter,
                    padded_mlp_inter=geom_tp.padded_mlp_inter,
                )
                # Verify all 37 layers resolve with 0 pad-fill writes:
                stats_all: dict[str, int] = {}
                dummy_w1_s = torch.full((7168, 48), 125, dtype=torch.uint8)
                for b in sorted(plan_tp["moe"].keys()):
                    cfg_b = d_cfg if b == 52 else t_cfg
                    pref = "mtp.layers.0.mlp" if b == 52 else f"model.layers.{b}.mlp"
                    shards_sum = 0
                    for r in range(tp_size):
                        _, real_r, pad_r, res_r = resolve_layer_moe_shard_info(
                            cfg_b, pref, tp_size, r
                        )
                        expected_r = (
                            (2048 if tp_size == 3 else 1024)
                            if real_r < pad_r
                            else (2560 if tp_size == 3 else 1536)
                        )
                        self.assertEqual(res_r, expected_r)
                        shards_sum += res_r
                        sliced = pad_and_permute_nemochonk_weight(
                            f"model.layers.{b}.mlp.experts.0.w1.weight_scale",
                            dummy_w1_s,
                            cfg_b,
                            tp_size,
                            tp_rank=r,
                            dest_per_rank=res_r,
                            stats=stats_all,
                        )
                        self.assertEqual(sliced.shape, (tp_size * res_r, 48))
                    self.assertEqual(shards_sum, 7168)

                self.assertEqual(stats_all.get("pad_fill_writes", 0), 0)
                self.assertEqual(stats_all.get("pretrim_slices", 0), 37 * tp_size)

                # Test end-to-end 0-ULP forward equivalence across representative blocks
                # exercising every rank holding the light shard (including MTP block 52!):
                tested_blocks: list[int] = [52]
                seen_perms: set[tuple[int, ...]] = set()
                for b, perm in plan_tp["moe"].items():
                    if perm not in seen_perms:
                        seen_perms.add(perm)
                        if b not in tested_blocks:
                            tested_blocks.append(b)

                g = torch.Generator(device="cpu").manual_seed(7770 + tp_size)
                x_ffn = (torch.randn((5, 5632), generator=g) * 0.25).to(torch.bfloat16)
                x_lat = (torch.randn((5, 1536), generator=g) * 0.25).to(torch.bfloat16)

                for b in tested_blocks:
                    cfg_b = d_cfg if b == 52 else t_cfg
                    # Raw unpadded [7168] checkpoint tensors (realistic ~0.03-0.06 scale weights):
                    se_w1 = (torch.randn((7168, 5632), generator=g) * 0.04).to(torch.bfloat16)
                    se_w2 = (torch.randn((5632, 7168), generator=g) * 0.04).to(torch.bfloat16)
                    ex_w1_q = torch.randint(0, 256, (7168, 768), generator=g, dtype=torch.uint8)
                    ex_w1_s = torch.randint(118, 123, (7168, 48), generator=g, dtype=torch.uint8)
                    ex_w2_q = torch.randint(0, 256, (1536, 3584), generator=g, dtype=torch.uint8)
                    ex_w2_s = torch.randint(118, 123, (1536, 224), generator=g, dtype=torch.uint8)

                    # Unpadded TP=1 exact FP32 reference:
                    ref_se = (
                        _clamped_relu2_bf16_exact(
                            (x_ffn.float() @ se_w1.float().T).to(torch.bfloat16)
                        ).float()
                        @ se_w2.float().T
                    )
                    w1_deq = _dequant_mxfp4_f32(ex_w1_q, ex_w1_s)
                    w2_deq = _dequant_mxfp4_f32(ex_w2_q, ex_w2_s)
                    ref_routed = (
                        _clamped_relu2_bf16_exact(
                            (x_lat.float() @ w1_deq.T).to(torch.bfloat16)
                        ).float()
                        @ w2_deq.T
                    )

                    rank_se_pretrim: list[torch.Tensor] = []
                    rank_se_padded: list[torch.Tensor] = []
                    rank_se_f32_trim: list[torch.Tensor] = []
                    rank_ex_pretrim: list[torch.Tensor] = []
                    rank_ex_padded: list[torch.Tensor] = []
                    rank_ex_f32_trim: list[torch.Tensor] = []
                    load_stats: dict[str, int] = {}

                    for r in range(tp_size):
                        inter_trim = (
                            resolve_layer_moe_intermediate_size(
                                cfg_b, f"model.layers.{b}.mlp", tp_size, r, pretrim=True
                            )
                            // tp_size
                        )
                        inter_pad = (
                            resolve_layer_moe_intermediate_size(
                                cfg_b, f"model.layers.{b}.mlp", tp_size, r, pretrim=False
                            )
                            // tp_size
                        )

                        # Build mock `root` matching `MistralLarge5ForCausalLM` / `MistralLarge5MTP` parameter shapes:
                        layer_obj = SimpleNamespace(
                            mlp=SimpleNamespace(
                                shared_experts=SimpleNamespace(
                                    w1=SimpleNamespace(
                                        weight=torch.empty((inter_trim, 5632), dtype=torch.bfloat16),
                                        tp_rank=r,
                                    ),
                                    w2=SimpleNamespace(
                                        weight=torch.empty((5632, inter_trim), dtype=torch.bfloat16),
                                        tp_rank=r,
                                    ),
                                ),
                                experts=SimpleNamespace(
                                    intermediate_size_per_partition=inter_trim,
                                    moe_config=SimpleNamespace(
                                        intermediate_size_per_partition=inter_trim,
                                        tp_rank=r,
                                    ),
                                ),
                            )
                        )
                        mock_root = SimpleNamespace(
                            config=cfg_b,
                            model=SimpleNamespace(layers={str(b): layer_obj}),
                        )

                        # Stream through `pad_and_permute_nemochonk_weight(..., root=mock_root)`
                        # and narrow with vLLM's exact `tp_rank * shard_size` loader rule:
                        sw1_loaded = pad_and_permute_nemochonk_weight(
                            f"model.layers.{b}.mlp.shared_experts.w1.weight",
                            se_w1,
                            cfg_b,
                            tp_size,
                            root=mock_root,
                            stats=load_stats,
                        ).narrow(0, r * inter_trim, inter_trim)
                        sw2_loaded = pad_and_permute_nemochonk_weight(
                            f"model.layers.{b}.mlp.shared_experts.w2.weight",
                            se_w2,
                            cfg_b,
                            tp_size,
                            root=mock_root,
                            stats=load_stats,
                        ).narrow(1, r * inter_trim, inter_trim)

                        ew1_q_l = pad_and_permute_nemochonk_weight(
                            f"model.layers.{b}.mlp.experts.7.w1.weight",
                            ex_w1_q,
                            cfg_b,
                            tp_size,
                            root=mock_root,
                            stats=load_stats,
                        ).narrow(0, r * inter_trim, inter_trim)
                        ew1_s_l = pad_and_permute_nemochonk_weight(
                            f"model.layers.{b}.mlp.experts.7.w1.weight_scale",
                            ex_w1_s,
                            cfg_b,
                            tp_size,
                            root=mock_root,
                            stats=load_stats,
                        ).narrow(0, r * inter_trim, inter_trim)
                        ew2_q_l = pad_and_permute_nemochonk_weight(
                            f"model.layers.{b}.mlp.experts.7.w2.weight",
                            ex_w2_q,
                            cfg_b,
                            tp_size,
                            root=mock_root,
                            stats=load_stats,
                        ).narrow(1, r * (inter_trim // 2), inter_trim // 2)
                        ew2_s_l = pad_and_permute_nemochonk_weight(
                            f"model.layers.{b}.mlp.experts.7.w2.weight_scale",
                            ex_w2_s,
                            cfg_b,
                            tp_size,
                            root=mock_root,
                            stats=load_stats,
                        ).narrow(1, r * (inter_trim // 32), inter_trim // 32)

                        # Compare against legacy padded (`inter_pad`) shard on the same rank:
                        sw1_pad = pad_and_permute_nemochonk_weight(
                            f"model.layers.{b}.mlp.shared_experts.w1.weight",
                            se_w1,
                            cfg_b,
                            tp_size,
                        ).narrow(0, r * inter_pad, inter_pad)
                        sw2_pad = pad_and_permute_nemochonk_weight(
                            f"model.layers.{b}.mlp.shared_experts.w2.weight",
                            se_w2,
                            cfg_b,
                            tp_size,
                        ).narrow(1, r * inter_pad, inter_pad)
                        ew1_q_p = pad_and_permute_nemochonk_weight(
                            f"model.layers.{b}.mlp.experts.7.w1.weight",
                            ex_w1_q,
                            cfg_b,
                            tp_size,
                        ).narrow(0, r * inter_pad, inter_pad)
                        ew1_s_p = pad_and_permute_nemochonk_weight(
                            f"model.layers.{b}.mlp.experts.7.w1.weight_scale",
                            ex_w1_s,
                            cfg_b,
                            tp_size,
                        ).narrow(0, r * inter_pad, inter_pad)
                        ew2_q_p = pad_and_permute_nemochonk_weight(
                            f"model.layers.{b}.mlp.experts.7.w2.weight",
                            ex_w2_q,
                            cfg_b,
                            tp_size,
                        ).narrow(1, r * (inter_pad // 2), inter_pad // 2)
                        ew2_s_p = pad_and_permute_nemochonk_weight(
                            f"model.layers.{b}.mlp.experts.7.w2.weight_scale",
                            ex_w2_s,
                            cfg_b,
                            tp_size,
                        ).narrow(1, r * (inter_pad // 32), inter_pad // 32)

                        se_f32_trim = (
                            _clamped_relu2_bf16_exact(
                                (x_ffn.float() @ sw1_loaded.float().T).to(torch.bfloat16)
                            ).float()
                            @ sw2_loaded.float().T
                        )
                        se_f32_pad = (
                            _clamped_relu2_bf16_exact(
                                (x_ffn.float() @ sw1_pad.float().T).to(torch.bfloat16)
                            ).float()
                            @ sw2_pad.float().T
                        )
                        se_out_trim = se_f32_trim.to(torch.bfloat16)
                        se_out_pad = se_f32_pad.to(torch.bfloat16)

                        # Bit-for-bit 0-ULP identity per rank between pre-trimmed and padded (both FP32 and BF16)!
                        self.assertTrue(
                            torch.equal(
                                se_f32_trim.view(torch.uint32),
                                se_f32_pad.view(torch.uint32),
                            ),
                            f"TP={tp_size} block={b} rank={r} shared_experts FP32 differed",
                        )
                        self.assertTrue(
                            torch.equal(
                                se_out_trim.view(torch.uint16),
                                se_out_pad.view(torch.uint16),
                            ),
                            f"TP={tp_size} block={b} rank={r} shared_experts BF16 differed",
                        )

                        ex_f32_trim = (
                            _clamped_relu2_bf16_exact(
                                (
                                    x_lat.float()
                                    @ _dequant_mxfp4_f32(ew1_q_l, ew1_s_l).T
                                ).to(torch.bfloat16)
                            ).float()
                            @ _dequant_mxfp4_f32(ew2_q_l, ew2_s_l).T
                        )
                        ex_f32_pad = (
                            _clamped_relu2_bf16_exact(
                                (
                                    x_lat.float()
                                    @ _dequant_mxfp4_f32(ew1_q_p, ew1_s_p).T
                                ).to(torch.bfloat16)
                            ).float()
                            @ _dequant_mxfp4_f32(ew2_q_p, ew2_s_p).T
                        )
                        ex_out_trim = ex_f32_trim.to(torch.bfloat16)
                        ex_out_pad = ex_f32_pad.to(torch.bfloat16)

                        self.assertTrue(
                            torch.equal(
                                ex_f32_trim.view(torch.uint32),
                                ex_f32_pad.view(torch.uint32),
                            ),
                            f"TP={tp_size} block={b} rank={r} routed_experts FP32 differed",
                        )
                        self.assertTrue(
                            torch.equal(
                                ex_out_trim.view(torch.uint16),
                                ex_out_pad.view(torch.uint16),
                            ),
                            f"TP={tp_size} block={b} rank={r} routed_experts BF16 differed",
                        )

                        rank_se_pretrim.append(se_out_trim)
                        rank_se_padded.append(se_out_pad)
                        rank_se_f32_trim.append(se_f32_trim)
                        rank_ex_pretrim.append(ex_out_trim)
                        rank_ex_padded.append(ex_out_pad)
                        rank_ex_f32_trim.append(ex_f32_trim)

                    self.assertEqual(load_stats.get("pad_fill_writes", 0), 0)

                    # Rank-ordered (`r = 0 .. tp_size - 1`) FP32 all_reduce -> BF16 RNE:
                    sum_se_trim = sum(t.float() for t in rank_se_pretrim).to(torch.bfloat16)
                    sum_se_pad = sum(t.float() for t in rank_se_padded).to(torch.bfloat16)
                    sum_ex_trim = sum(t.float() for t in rank_ex_pretrim).to(torch.bfloat16)
                    sum_ex_pad = sum(t.float() for t in rank_ex_padded).to(torch.bfloat16)

                    self.assertTrue(
                        torch.equal(sum_se_trim.view(torch.uint16), sum_se_pad.view(torch.uint16))
                    )
                    self.assertTrue(
                        torch.equal(sum_ex_trim.view(torch.uint16), sum_ex_pad.view(torch.uint16))
                    )
                    # Verify FP32 cross-rank sum matches unpadded TP=1 reference to 1e-4:
                    torch.testing.assert_close(
                        sum(rank_se_f32_trim), ref_se, rtol=1e-4, atol=1e-4
                    )
                    torch.testing.assert_close(
                        sum(rank_ex_f32_trim), ref_routed, rtol=1e-4, atol=1e-4
                    )
        finally:
            if old_env is None:
                os.environ.pop("VLLM_NEMOCHONK_PRETRIM_MOE", None)
            else:
                os.environ["VLLM_NEMOCHONK_PRETRIM_MOE"] = old_env

    def test_wave2b_recipe_kv12g_dockerfile_and_patch_stack_0022(self) -> None:
        """Verify `cluster.json` (`12.00 GiB` KV / `24` seqs on `tp3-triangle`, `10.50 GiB` / `1M` on `tp3-triangle-4k`), `Dockerfile`, and zero-fuzz `0001..0022` patch stack."""
        cluster_doc = json.loads(
            (REPO_ROOT / "config" / "cluster.json").read_text(encoding="utf-8")
        )
        tri = recipe.resolve(cluster_doc, "tp3-triangle")
        self.assertEqual(tri["sizing"]["kv_cache_memory_bytes"], 12884901888)
        self.assertEqual(tri["sizing"]["max_num_seqs"], 24)
        self.assertEqual(tri["sizing"]["max_model_len"], 1048576)
        self.assertEqual(tri["environment"]["VLLM_HUMMING_BATCH_INVARIANT"], "1")
        self.assertEqual(tri["environment"]["VLLM_NEMOCHONK_SM121_GDP"], "1")
        self.assertEqual(tri["environment"]["VLLM_NEMOCHONK_PRETRIM_MOE"], "1")

        tri_4k = recipe.resolve(cluster_doc, "tp3-triangle-4k")
        self.assertEqual(tri_4k["sizing"]["kv_cache_memory_bytes"], 11274289152)
        self.assertEqual(tri_4k["sizing"]["max_model_len"], 1048576)

        dockerfile = (REPO_ROOT / "docker" / "Dockerfile").read_text(encoding="utf-8")
        self.assertIn("sm121_gdp.cu", dockerfile)
        self.assertIn("/opt/spark-nemochonk/libsm121_gdp.so", dockerfile)
        self.assertIn("sgdp.sm121_gdp_abi_version() == 1", dockerfile)

        # Reconstruct ML5 vLLM modules across the full `0001..0022` series with `--fuzz=0`:
        wanted_rel = {
            "vllm/models/mistral/mistral_large5/nvidia/all_reduce_wide_residual.py",
            "vllm/models/mistral/mistral_large5/nvidia/gdp.py",
            "vllm/models/mistral/mistral_large5/nvidia/gdp_decode_prep.py",
            "vllm/models/mistral/mistral_large5/nvidia/gdp_decode_triton.py",
            "vllm/models/mistral/mistral_large5/nvidia/model.py",
            "vllm/models/mistral/mistral_large5/nvidia/moe.py",
            "vllm/models/mistral/mistral_large5/nvidia/mtp.py",
            "vllm/models/mistral/mistral_large5/nvidia/wide_residual.py",
        }

        def _extract_chunks(patch_text: str) -> str:
            lines = patch_text.splitlines(keepends=True)
            blocks: list[str] = []
            cur: list[str] = []
            cur_file: str | None = None
            for line in lines:
                if line.startswith("diff --git a/"):
                    if cur and cur_file in wanted_rel:
                        blocks.append("".join(cur))
                    cur_file = line.split()[2].removeprefix("a/")
                    cur = [line]
                elif line.startswith("--- a/") and (
                    not cur
                    or not cur[0].startswith(
                        "diff --git a/" + line.split()[1].removeprefix("a/")
                    )
                ):
                    if cur and cur_file in wanted_rel:
                        blocks.append("".join(cur))
                    cur_file = line.split()[1].removeprefix("a/").strip()
                    cur = [line]
                elif cur:
                    cur.append(line)
            if cur and cur_file in wanted_rel:
                blocks.append("".join(cur))
            return "".join(blocks)

        series_entries = [
            line.strip()
            for line in (REPO_ROOT / "patches/vllm/series")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        self.assertIn("0022-sm121-gdp-and-pretrim-moe.patch", series_entries)

        with tempfile.TemporaryDirectory() as ptmp_s:
            ptmp = Path(ptmp_s)
            for pname in series_entries:
                sub = _extract_chunks(
                    (REPO_ROOT / "patches/vllm" / pname).read_text(encoding="utf-8")
                )
                if not sub:
                    continue
                sp = ptmp / f"sub_{pname}"
                sp.write_text(sub, encoding="utf-8")
                subprocess.run(
                    [
                        "patch",
                        "-p1",
                        "--fuzz=0",
                        "--no-backup-if-mismatch",
                        "--batch",
                        "-d",
                        str(ptmp),
                        "-i",
                        str(sp),
                    ],
                    check=True,
                    capture_output=True,
                )

            for rel in sorted(wanted_rel):
                fp = ptmp / rel
                self.assertTrue(fp.is_file(), f"Missing reconstructed file {rel}")
                py_compile.compile(str(fp), doraise=True)

            gdp_src = (ptmp / "vllm/models/mistral/mistral_large5/nvidia/gdp.py").read_text(
                encoding="utf-8"
            )
            moe_src = (ptmp / "vllm/models/mistral/mistral_large5/nvidia/moe.py").read_text(
                encoding="utf-8"
            )
            mod_src = (ptmp / "vllm/models/mistral/mistral_large5/nvidia/model.py").read_text(
                encoding="utf-8"
            )
            self.assertIn("MistralLarge5GatedDeltaProduct = MistralGDPAttention", gdp_src)
            self.assertIn("_install_sm121_gdp_hook()", gdp_src)
            self.assertIn("resolve_layer_moe_intermediate_size", moe_src)
            self.assertIn("root=root", mod_src)


if __name__ == "__main__":
    unittest.main()
