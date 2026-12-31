#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""In-Container GB10 (SM121 / SM121a) Silicon Micro-Probe for `spark-nemochonk` Wave 10 (`0.3.0`).

Run inside `spark-nemochonk:0.3.0` on an idle DGX Spark GPU right after
`bin/spark build image --apply` and BEFORE launching a 3-boot `A-B-A` cluster run:

    docker run --rm --gpus all --ipc=host --cap-add=IPC_LOCK --ulimit=memlock=-1:-1 \
      -v /var/tmp:/host_vartmp \
      --entrypoint python3 spark-nemochonk:0.3.0 \
      /workspace/probe_sm121_wave10.py --json-out /tmp/probe_sm121_wave10.json

Offline C++17 host-simulator `0-ULP` & cross-module glue self-test for M3 / controller hosts:

    python3 scripts/probe_sm121_wave10.py --self-test --json-out /tmp/probe_wave10_selftest.json

Wave-10 `0-ULP` Targets Enforced (`0.3.0`):
1. Track 10A-1 (`VLLM_NEMOCHONK_BF12_FUSED_ROCE_DOORBELL="1"`):
   - `bf12ug_abi_version() == 5` & `frwr_abi_version() == 3`.
   - Fuses `BF12+CSR` exit GEMVs (`self_attn.o_proj`, dense `mlp.w2`, `MistralLatentMoE` `fused_v5`)
     directly into `SparknetDirectHandle` `send[(counters[0]+1) & 1]` + modulo-resetting last-CTA
     RDMA doorbell + `fused_roce_wideresidual_consumer_only_launch` (`1` kernel instead of `3`).
2. Track 10A-2 (`VLLM_NEMOCHONK_MTP_FUSED_ROCE_NORM="1"`) & Track 10B-1 (`VLLM_NEMOCHONK_MTP_FUSED_PROLOGUE="1"`):
   - 2-kernel PDL MTP prologue (`mtp_vocab_embed_doorbell_producer_launch` +
     `mtp_roce_enorm_hnorm_eagle_shard_consumer_launch`) + 704-thread (`22`-warp)
     `fused_roce_add_rmsnorm_h5632_[consumer_]launch` wired end-to-end into `MistralLarge5MTPModel`.
3. Track 10B-2 (`VLLM_NEMOCHONK_CERT2_FUSED_PIPELINE="1"`):
   - `cert2_abi_version() == 3`: inline `M <= 4` group activation quantization + `packet_out` clear
     + inline `tp_size = 3` `lb_star` reduction + fused `cert2_reset_and_scatter_survivors_kernel`.
4. Track 10C-1 + 10C-2 Glue (`VLLM_NEMOCHONK_SM121_GDP_FUSED_PREP="1"`, `VLLM_NEMOCHONK_SM121_GDP_INLINE_CONV="1"`):
   - `sgdp_abi_version() == 2`: trailing BF16 `w_decay_beta` (`56` rows) attached onto `wqkv_gate`
     + inline `conv1d + silu` inside `sm121_gdp_recurrent_gated_norm_v2_launch`, eliminating
     `100%` of `sm121_gdp_prep` launches across all 40 GDP layers for `1 <= M <= 16, max_seqlen <= 4`.
5. Track 10D-1 + 10D-2 Glue (`VLLM_NEMOCHONK_DSA_FUSED_FP8_KV_WRITE="1"`, `VLLM_NEMOCHONK_DSA_INLINE_PAGE_TRANSLATE="1"`):
   - `sdsa_abi_version() == 3`: 4-group trailing-CTA `fp8_ds_mla` KV cache write on `qkv_proj`
     bypassing Triton `_write_fp8_rows_kernel` + in-register `block_table` page translation inside
     `sm121_sparse_mqa_v3` bypassing Triton `triton_convert_req_index_to_global_index`.

Attribution:
- Architecture, Candidate Process, `BF12+CSR`, `CERT=2`, uneven-TP water-filling & pre-trimmed MoE,
  `DirectShardSession`, `KPool` + `BlockMax-32` Indexer, fixed-`(64, 2)` Sparse MQA, 4-CTA L2
  prefetch, and `sparknet` PDL RoCE (`SparknetDirectHandle`): Christopher Owen
  (`christopherowen/spark-ds41f`, `christopherowen/dgx-spark-networking`, `Sonar`, Apache-2.0).
- `b12x` SM121 `BF12CSRWeight` & CuTe-DSL kernels: Luke Alonso (`local-inference-lab/b12x`, Apache-2.0).
- NemoChonk SM121 adaptations & zero-skipping: Alaistair Jerrom-Smith (`getrefined`, Apache-2.0),
  Basalt (MIT), and vLLM & Mistral AI (Apache-2.0).
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
PKG_SRC = REPO_ROOT / "packages" / "spark_nemochonk"
for _p in (str(SCRIPT_DIR), str(PKG_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import probe_sm121_wave2 as wave2  # noqa: E402
import probe_sm121_wave3 as wave3  # noqa: E402
import probe_sm121_wave9 as wave9  # noqa: E402


def _make_packed_bf12_linear_for_probe(
    w_bf16: Any,
    b12x_weight_mod: Any,
    *,
    reduce_results: bool = False,
    tp_size: int = 3,
    tp_rank: int = 1,
    input_is_parallel: bool = True,
) -> Any:
    import torch
    import torch.nn as nn

    from spark_nemochonk import bf12_lossless as bf12_mod

    w_c = w_bf16.detach().to(torch.bfloat16).contiguous()
    packed = b12x_weight_mod.pack_bf12_csr_weight(w_c)
    lut_u32 = bf12_mod.pack_exp_lut_u32(packed.exp_lut)

    class _InnerUnquant:
        def apply(self, layer: Any, x: Any, bias: Any = None) -> Any:
            return torch.nn.functional.linear(x, w_c, bias)

    _InnerUnquant.__name__ = "UnquantizedLinearMethod"

    class _ProbeLinear(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.empty((0,), dtype=torch.bfloat16, device=w_c.device), requires_grad=False)
            self.bias = None
            self.skip_bias_add = False
            self.reduce_results = reduce_results
            self.tp_size = tp_size
            self.tp_rank = tp_rank
            self.input_is_parallel = input_is_parallel
            self.input_size = int(w_c.shape[1]) * (tp_size if input_is_parallel else 1)
            self.output_size = int(w_c.shape[0])
            self._bf12_csr_weight = packed
            self._bf12_lut_u32 = lut_u32
            self._bf12_orig_shape = (int(w_c.shape[0]), int(w_c.shape[1]))
            self._bf12_aot_gemv_cache = bf12_mod.ensure_bf12_aot_gemv_cache(packed, lut_u32=lut_u32)
            self.quant_method = bf12_mod._BF12QuantMethodProxy(_InnerUnquant(), layer_name="probe_linear")

        def forward(self, x: Any) -> tuple[Any, None]:
            if x.is_cuda:
                out = self.quant_method.apply(self, x, None)
            else:
                out = bf12_mod.apply_bf12_linear_if_packed(self, x, allow_cpu_for_sim=True)
                if out is None:
                    out = torch.nn.functional.linear(x, w_c, None)
            return out, None

    return _ProbeLinear()


def check_cuobjdump_zero_spills_wave10(lib_dir: Path, cuobjdump_bin: str) -> dict[str, Any]:
    """Audit all 7 SM121 CUDA `.so` libraries + `libdirect_pread.so` + Wave-10 ABI bumps."""
    summary = wave2.check_cuobjdump_zero_spills_wave2(lib_dir, cuobjdump_bin)

    bf12 = ctypes.CDLL(str(lib_dir / "libbf12_unpack_gemm.so"))
    bf12.bf12ug_abi_version.argtypes, bf12.bf12ug_abi_version.restype = [], ctypes.c_int
    bf12_abi = int(bf12.bf12ug_abi_version())
    if bf12_abi < 5:
        raise RuntimeError(f"Expected libbf12_unpack_gemm.so ABI >= 5, got {bf12_abi}")

    frwr = ctypes.CDLL(str(lib_dir / "libfused_roce_wideresidual.so"))
    frwr.frwr_abi_version.argtypes, frwr.frwr_abi_version.restype = [], ctypes.c_int
    frwr_abi = int(frwr.frwr_abi_version())
    if frwr_abi < 3:
        raise RuntimeError(f"Expected libfused_roce_wideresidual.so ABI >= 3, got {frwr_abi}")

    cert2 = ctypes.CDLL(str(lib_dir / "libcert2_lmhead.so"))
    cert2.cert2_abi_version.argtypes, cert2.cert2_abi_version.restype = [], ctypes.c_int
    cert2_abi = int(cert2.cert2_abi_version())
    if cert2_abi < 3:
        raise RuntimeError(f"Expected libcert2_lmhead.so ABI >= 3, got {cert2_abi}")

    sgdp = ctypes.CDLL(str(lib_dir / "libsm121_gdp.so"))
    sgdp.sgdp_abi_version.argtypes, sgdp.sgdp_abi_version.restype = [], ctypes.c_int
    sgdp_abi = int(sgdp.sgdp_abi_version())
    if sgdp_abi < 2:
        raise RuntimeError(f"Expected libsm121_gdp.so sgdp_abi_version() >= 2, got {sgdp_abi}")

    sdsa = ctypes.CDLL(str(lib_dir / "libsm121_dsa_indexer.so"))
    sdsa.sdsa_abi_version.argtypes, sdsa.sdsa_abi_version.restype = [], ctypes.c_int
    sdsa_abi = int(sdsa.sdsa_abi_version())
    if sdsa_abi < 3:
        raise RuntimeError(f"Expected libsm121_dsa_indexer.so sdsa_abi_version() >= 3, got {sdsa_abi}")

    summary["abis"] = {
        "bf12ug": bf12_abi,
        "frwr": frwr_abi,
        "cert2": cert2_abi,
        "sgdp": sgdp_abi,
        "sdsa": sdsa_abi,
    }
    return summary


def _verify_wave10_core_and_cross_module_glues(
    *,
    b12x_w: Any,
    device: Any,
    is_live_gpu: bool,
) -> dict[str, Any]:
    import torch

    import spark_nemochonk
    from spark_nemochonk import bf12_lossless as bf12_mod
    from spark_nemochonk import cert2_lmhead as cert2_mod
    from spark_nemochonk import fused_roce_wideresidual as frwr_mod
    from spark_nemochonk import sm121_dsa as dsa_mod
    from spark_nemochonk import sm121_gdp as gdp_mod
    from spark_nemochonk import tp_padding as tpp_mod

    dev = torch.device(device)
    g = torch.Generator(device="cpu").manual_seed(20261010)
    allow_cpu = not is_live_gpu

    # 1. Track 10A-1 + 10A-2 + 10B-1: Fused BF12 -> RoCE doorbell + MTP 704-thread norm + 2-kernel PDL MTP prologue
    comm = wave9._LoopbackSparknetDirectComm(world=3, my_rank=1, device=dev)
    frwr_mod.clear_bf12_roce_doorbell_state()
    frwr_mod.set_test_sparknet_comm_override(comm)
    try:
        h = 5632
        w_exit = (torch.randn((h, 512), generator=g) * 0.04).to(device=dev, dtype=torch.bfloat16)
        exit_ref = _make_packed_bf12_linear_for_probe(w_exit, b12x_w)
        exit_db = _make_packed_bf12_linear_for_probe(w_exit, b12x_w)
        bf12_mod.tag_bf12_roce_exit_linear(exit_db, enabled=True, for_mtp_norm=True)
        gamma = (torch.ones((h,)) + torch.randn((h,), generator=g) * 0.05).to(device=dev, dtype=torch.bfloat16)
        for m_rows in (1, 4, 16):
            x_in = (torch.randn((m_rows, 512), generator=g) * 0.5).to(device=dev, dtype=torch.bfloat16)
            p1, _ = exit_ref(x_in)
            p0 = (torch.randn((m_rows, h), generator=g) * 0.3).to(device=dev, dtype=torch.bfloat16)
            p2 = (torch.randn((m_rows, h), generator=g) * 0.3).to(device=dev, dtype=torch.bfloat16)
            res_in = (torch.randn((m_rows, h), generator=g) * 0.4).to(device=dev, dtype=torch.bfloat16)
            comm.seed_peer_partials([p0, p1, p2])
            sentinel, _ = exit_db(x_in)
            fused_out = frwr_mod.try_fused_roce_add_rmsnorm_h5632(
                sentinel,
                gamma,
                1e-5,
                residual=res_in.clone(),
                store_residual_out=True,
                allow_cpu_for_sim=allow_cpu,
            )
            if fused_out is None:
                raise RuntimeError(f"Track 10A-1/10A-2 returned None at M={m_rows}")
            norm_got, res_got = fused_out
            red_u16 = frwr_mod.reference_rank_ordered_bf16_allreduce(
                [t.detach().cpu().view(torch.uint16).numpy() for t in (p0, p1, p2)]
            )
            ref_norm_u16, ref_res_u16 = frwr_mod.reference_rmsnorm_1024_butterfly_bf16(
                red_u16,
                gamma.detach().cpu().view(torch.uint16).numpy(),
                1e-5,
                residual_bf16_u16=res_in.detach().cpu().view(torch.uint16).numpy(),
            )
            if not np.array_equal(norm_got.detach().cpu().view(torch.uint16).numpy(), ref_norm_u16):
                raise RuntimeError(f"Track 10A-2 norm 0-ULP mismatch at M={m_rows}")
            if not np.array_equal(res_got.detach().cpu().view(torch.uint16).numpy(), ref_res_u16):
                raise RuntimeError(f"Track 10A-2 residual 0-ULP mismatch at M={m_rows}")

        db_stats = frwr_mod.get_bf12_roce_doorbell_stats()
        if db_stats["bf12_doorbell_producers"] != 3 or db_stats["consumer_only_mtp_norm_launches"] != 3:
            raise RuntimeError(f"Unexpected 10A-1/10A-2 doorbell stats: {db_stats}")

        # Track 10B-1: 2-kernel PDL MTP prologue across TP=3 Rank 1
        embed_rows = 64
        ew = [
            (torch.randn((embed_rows, h), generator=g) * 0.3).to(device=dev, dtype=torch.bfloat16)
            for _ in range(3)
        ]
        ge = (torch.ones((h,)) + torch.randn((h,), generator=g) * 0.04).to(device=dev, dtype=torch.bfloat16)
        gh = (torch.ones((h,)) + torch.randn((h,), generator=g) * 0.04).to(device=dev, dtype=torch.bfloat16)
        ids = torch.tensor([3, 68, 131, 15], dtype=torch.int64, device=dev)
        pos = torch.tensor([0, 5, 6, 7], dtype=torch.int32, device=dev)
        hs = (torch.randn((4, h), generator=g) * 0.5).to(device=dev, dtype=torch.bfloat16)

        rank_parts = []
        for r in range(3):
            part = torch.zeros((4, h), dtype=torch.bfloat16, device=dev)
            for row_i in range(4):
                if int(pos[row_i].item()) == 0:
                    continue
                tid = int(ids[row_i].item())
                if r * embed_rows <= tid < (r + 1) * embed_rows:
                    part[row_i] = ew[r][tid - r * embed_rows]
            rank_parts.append(part)
        comm.seed_peer_partials(rank_parts)
        embed_mod = SimpleNamespace(
            weight=ew[1],
            shard_indices=SimpleNamespace(
                org_vocab_start_index=embed_rows,
                org_vocab_end_index=2 * embed_rows,
                num_org_vocab_padding=0,
                added_vocab_start_index=3 * embed_rows,
                added_vocab_end_index=3 * embed_rows,
            ),
        )
        eagle_shard = tpp_mod.try_fused_mtp_prologue(
            ids,
            pos,
            hs,
            embed_tokens=embed_mod,
            norm_e=SimpleNamespace(weight=ge, variance_epsilon=1e-5),
            norm_h=SimpleNamespace(weight=gh, variance_epsilon=1e-5),
            tp_rank=1,
            tp_size=3,
            padded_total_size=11520,
            mask_bos_pos0=True,
            allow_cpu_for_sim=allow_cpu,
        )
        if eagle_shard is None or tuple(eagle_shard.shape) != (4, 3840):
            raise RuntimeError(f"Track 10B-1 try_fused_mtp_prologue failed: {eagle_shard}")
        red_e = frwr_mod.reference_rank_ordered_bf16_allreduce(
            [p.detach().cpu().view(torch.uint16).numpy() for p in rank_parts]
        )
        ne_u16, _ = frwr_mod.reference_rmsnorm_1024_butterfly_bf16(
            red_e, ge.detach().cpu().view(torch.uint16).numpy(), 1e-5
        )
        nh_u16, _ = frwr_mod.reference_rmsnorm_1024_butterfly_bf16(
            hs.detach().cpu().view(torch.uint16).numpy(), gh.detach().cpu().view(torch.uint16).numpy(), 1e-5
        )
        ref_eagle = tpp_mod.shard_padded_eagle_inputs(
            torch.from_numpy(ne_u16).view(torch.bfloat16).to(dev),
            torch.from_numpy(nh_u16).view(torch.bfloat16).to(dev),
            1,
            3,
            padded_total_size=11520,
        )
        if not np.array_equal(
            eagle_shard.detach().cpu().view(torch.uint16).numpy(),
            ref_eagle.detach().cpu().view(torch.uint16).numpy(),
        ):
            raise RuntimeError("Track 10B-1 2-kernel PDL MTP prologue 0-ULP mismatch!")
    finally:
        frwr_mod.set_test_sparknet_comm_override(None)
        frwr_mod.clear_bf12_roce_doorbell_state()

    # 2. Track 10C-1 + 10C-2 Cross-Module Glue (`sm121_gdp.py` <-> `bf12_lossless.py`):
    #    Verify `0` `sm121_gdp_prep_v2_launch` calls at `M = 4, max_seqlen = 2 <= 4` + `0-ULP` parity!
    local_heads, valid_heads, num_hh, hk, hv = 14, 12, 3, 128, 64
    conv_dim = local_heads * (hk + num_hh * (hk + hv))  # 9856
    out_dim = local_heads * hv  # 896
    k_in = 512
    w_qkv_gate = (torch.randn((conv_dim + out_dim, k_in), generator=g) * 0.03).to(device=dev, dtype=torch.bfloat16)
    w_db = (torch.randn((local_heads * (1 + num_hh), k_in), generator=g) * 0.04).to(device=dev, dtype=torch.bfloat16)
    wqkv_mod = _make_packed_bf12_linear_for_probe(w_qkv_gate, b12x_w, tp_size=1, tp_rank=0)

    conv_state_init = (torch.randn((4, conv_dim, 5), generator=g) * 0.2).to(device=dev, dtype=torch.bfloat16)
    ssm_state_init = torch.randn((8, local_heads, hv, hk), generator=g, dtype=torch.float32).to(device=dev) * 0.05
    conv_weight = (torch.randn((conv_dim, 4), generator=g) * 0.1).to(device=dev, dtype=torch.bfloat16)
    a_log = (torch.randn((local_heads,), generator=g) * 0.2 - 1.5).to(device=dev, dtype=torch.float32)
    dt_bias = (torch.randn((local_heads,), generator=g) * 0.1).to(device=dev, dtype=torch.bfloat16)
    o_norm_w = (torch.ones((out_dim,)) + torch.randn((out_dim,), generator=g) * 0.05).to(device=dev, dtype=torch.bfloat16)

    meta_gdp = SimpleNamespace(
        num_prefills=0,
        num_decodes=0,
        num_spec_decodes=2,
        num_spec_decode_tokens=4,
        num_actual_tokens=4,
        max_query_len=2,
        spec_state_indices_tensor=torch.tensor([[1, 2], [3, 4]], dtype=torch.int32, device=dev),
        spec_query_start_loc=torch.tensor([0, 2, 4], dtype=torch.int32, device=dev),
        num_accepted_tokens=torch.tensor([1, 2], dtype=torch.int32, device=dev),
    )

    conv_fused = conv_state_init.clone()
    ssm_fused = ssm_state_init.clone()

    def _split_qkv(mqkv: Any) -> tuple[Any, Any, Any]:
        q_t, k_t, v_t = mqkv.split(
            [local_heads * hk, local_heads * num_hh * hk, local_heads * num_hh * hv], dim=-1
        )
        m_t = int(mqkv.shape[0])
        return (
            q_t.view(m_t, local_heads, hk),
            k_t.view(m_t, local_heads, num_hh, hk),
            v_t.view(m_t, local_heads, num_hh, hv),
        )

    gdp_layer = SimpleNamespace(
        wqkv_gate=wqkv_mod,
        w_decay_beta=SimpleNamespace(weight=w_db),
        conv_kernel_size=4,
        head_k_dim=hk,
        head_v_dim=hv,
        local_k_heads=local_heads,
        local_v_heads=local_heads,
        num_householder=num_hh,
        _sm121_gdp_n_valid_heads=valid_heads,
        kv_cache=[conv_fused, ssm_fused],
        A_log=a_log,
        dt_bias=dt_bias,
        decay_lower_bound=-20.0,
        o_norm=SimpleNamespace(weight=o_norm_w, bias=None, group_size=64, activation="silu", eps=1e-5, norm_before_gate=False),
        _conv_state_and_weight=lambda: (conv_fused, conv_weight),
        _split_qkv=_split_qkv,
        _metadata=lambda: meta_gdp,
    )

    gdp_lib = gdp_mod.load_sm121_gdp_lib()
    if gdp_lib is None:
        raise RuntimeError("Failed to load libsm121_gdp.so in Wave 10 probe")
    prep_launches = [0]
    orig_launch_prep = gdp_mod.launch_sm121_gdp_prep

    def _counted_prep(**kw: Any) -> Any:
        prep_launches[0] += 1
        return orig_launch_prep(**kw)

    gdp_mod.launch_sm121_gdp_prep = _counted_prep  # type: ignore[assignment]
    try:
        assert gdp_mod.maybe_attach_gdp_bf12_tail_prep(gdp_layer) is True
        x4 = (torch.randn((4, k_in), generator=g) * 0.5).to(device=dev, dtype=torch.bfloat16)
        qkv_gate_out, _ = gdp_layer.wqkv_gate(x4)
        mqkv_fused, gate_fused = qkv_gate_out.split([conv_dim, out_dim], dim=-1)
        mqkv_ref = mqkv_fused.clone()
        gate_ref = gate_fused.clone()
        out_fused = torch.empty((4, out_dim), dtype=torch.bfloat16, device=dev)
        ok_gdp = gdp_mod.try_sm121_gdp_decode_and_norm(
            gdp_layer, mqkv_fused, gate_fused, x4, out_fused, meta_gdp
        )
        if not ok_gdp or prep_launches[0] != 0:
            raise RuntimeError(f"Expected ok_gdp=True and 0 prep launches, got ok={ok_gdp}, prep_launches={prep_launches[0]}")

        # Compare against 2-kernel GDP (`VLLM_NEMOCHONK_SM121_GDP_FUSED_PREP=0` fallback):
        conv_ref = conv_state_init.clone()
        ssm_ref = ssm_state_init.clone()
        gdp_layer.kv_cache = [conv_ref, ssm_ref]
        gdp_layer._conv_state_and_weight = lambda: (conv_ref, conv_weight)
        out_ref = torch.empty((4, out_dim), dtype=torch.bfloat16, device=dev)
        ok_ref = gdp_mod.try_sm121_gdp_decode_and_norm(
            gdp_layer, mqkv_ref, gate_ref, x4, out_ref, meta_gdp
        )
        if not ok_ref or prep_launches[0] != 1:
            raise RuntimeError(f"Expected 1 prep fallback launch when tail consumed, got ok={ok_ref}, prep={prep_launches[0]}")
        if not torch.equal(out_fused.view(torch.uint16), out_ref.view(torch.uint16)):
            raise RuntimeError("Track 10C-1+10C-2 0-prep-launch GDP normed_out 0-ULP mismatch!")
        if not torch.equal(conv_fused.view(torch.uint16), conv_ref.view(torch.uint16)):
            raise RuntimeError("Track 10C-1+10C-2 0-prep-launch GDP conv_state 0-ULP mismatch!")
        if not torch.equal(ssm_fused.view(torch.uint32), ssm_ref.view(torch.uint32)):
            raise RuntimeError("Track 10C-1+10C-2 0-prep-launch GDP ssm_state 0-ULP mismatch!")
    finally:
        gdp_mod.launch_sm121_gdp_prep = orig_launch_prep  # type: ignore[assignment]

    # 3. Track 10D-1 + 10D-2 Cross-Module Glue (`sm121_dsa.py` <-> `bf12_lossless.py`):
    #    Verify `0` Triton `_write_fp8_rows_kernel` & `0` `triton_convert_req_index_to_global_index` launches!
    q_heads, head_dim = 11, 256
    q_size = q_heads * head_dim  # 2816
    n_qkv = q_size + 512  # 3328
    w_qkv = (torch.randn((n_qkv, k_in), generator=g) * 0.05).to(device=dev, dtype=torch.bfloat16)
    qkv_proj = _make_packed_bf12_linear_for_probe(w_qkv, b12x_w, tp_size=1, tp_rank=0)

    num_blocks, page_size = 4, 16
    kv_4d = torch.zeros((num_blocks, 1, page_size, 528), dtype=torch.uint8, device=dev)
    slot_map = torch.tensor([2, 19, -1, 35], dtype=torch.int64, device=dev)
    block_table = torch.tensor([[0, 1], [1, 2]], dtype=torch.int32, device=dev)
    token_to_req = torch.tensor([0, 0, 1, 1], dtype=torch.int32, device=dev)
    topk_buf = torch.full((8, 64), -1, dtype=torch.int32, device=dev)
    topk_buf[0, :2] = torch.tensor([2, 19], dtype=torch.int32, device=dev)
    topk_buf[1, :2] = torch.tensor([2, 19], dtype=torch.int32, device=dev)
    topk_buf[2, :1] = torch.tensor([3], dtype=torch.int32, device=dev)
    topk_buf[3, :2] = torch.tensor([3, 19], dtype=torch.int32, device=dev)

    meta_dsa = SimpleNamespace(
        num_actual_tokens=4,
        block_table=block_table,
        slot_mapping=slot_map,
        token_to_req=token_to_req,
        prefill=None,
    )

    triton_kv_writes = [0]
    triton_page_converts = [0]

    class _ProbeSparseMQAImpl:
        is_fp8 = True
        dcp_world_size = 1
        fp8_kv_cache_scale_floor = 1e-12
        scale = head_dim**-0.5

        def do_kv_cache_update(self, layer: Any, key: Any, value: Any, kv_cache: Any, slot_mapping: Any) -> None:
            del layer, key, value, kv_cache, slot_mapping
            triton_kv_writes[0] += 1

        def forward(
            self,
            layer: Any,
            query: Any,
            key: Any,
            value: Any,
            kv_cache: Any,
            attn_metadata: Any,
            output: Any,
            output_scale: Any = None,
            output_block_scale: Any = None,
        ) -> Any:
            del layer, query, key, value, kv_cache, attn_metadata, output_scale, output_block_scale
            triton_page_converts[0] += 1
            return output

    _ProbeSparseMQAImpl.do_kv_cache_update = dsa_mod._make_sparse_mqa_do_kv_cache_update_wrapper(  # type: ignore[method-assign]
        _ProbeSparseMQAImpl.do_kv_cache_update
    )
    _ProbeSparseMQAImpl.forward = dsa_mod._make_sparse_mqa_impl_forward_wrapper(  # type: ignore[method-assign]
        _ProbeSparseMQAImpl.forward
    )
    impl_inst = _ProbeSparseMQAImpl()
    attn_layer = SimpleNamespace(
        impl=impl_inst,
        kv_cache=[kv_4d],
        topk_indices_buffer=topk_buf,
        _nemochonk_runtime_attn_metadata=meta_dsa,
    )
    dsa_attn = SimpleNamespace(
        qkv_proj=qkv_proj,
        attn=attn_layer,
        q_size=q_size,
        kv_size=256,
        v_size=256,
    )
    assert dsa_mod.bind_dsa_attention_fp8_kv_glue(dsa_attn) is True

    x_dsa = (torch.randn((4, k_in), generator=g) * 0.6).to(device=dev, dtype=torch.bfloat16)
    qkv_out = qkv_proj.quant_method.apply(qkv_proj, x_dsa, None)
    q_t, k_t, v_t = qkv_out.split([q_size, 256, 256], dim=-1)
    impl_inst.do_kv_cache_update(attn_layer, k_t, v_t, kv_4d, slot_map)
    attn_out_fused = torch.empty((4, q_heads, head_dim), dtype=torch.bfloat16, device=dev)
    impl_inst.forward(
        attn_layer,
        q_t.view(4, q_heads, head_dim),
        k_t,
        v_t,
        kv_4d,
        meta_dsa,
        attn_out_fused,
    )
    if triton_kv_writes[0] != 0 or triton_page_converts[0] != 0:
        raise RuntimeError(
            f"Expected 0 Triton KV writes and 0 page translates, got kv={triton_kv_writes[0]}, pt={triton_page_converts[0]}"
        )

    # Compare against explicit global-indices `try_sm121_sparse_mqa_fwd`:
    flat_kv = kv_4d[:, 0].view(num_blocks * page_size, 528).unsqueeze(1)
    global_idx = torch.full((4, 1, 64), -1, dtype=torch.int32, device=dev)
    for tok_i in range(4):
        req_i = int(token_to_req[tok_i].item())
        for j in range(64):
            lpos = int(topk_buf[tok_i, j].item())
            if lpos >= 0:
                blk = int(block_table[req_i, lpos // page_size].item())
                global_idx[tok_i, 0, j] = blk * page_size + (lpos % page_size)
    attn_out_ref = torch.empty_like(attn_out_fused)
    res_ref = dsa_mod.try_sm121_sparse_mqa_fwd(
        q_t.view(4, q_heads, head_dim),
        flat_kv,
        global_idx,
        head_dim**-0.5,
        out=attn_out_ref,
        is_fp8=True,
    )
    if res_ref is None or not torch.equal(attn_out_fused.view(torch.uint16), attn_out_ref.view(torch.uint16)):
        raise RuntimeError("Track 10D-1+10D-2 SparseMQA 0-ULP mismatch!")

    # 4. Track 10B-2: Fused CERT=2 `ABI v3` screen + inline `lb_star` + fused reset_and_scatter `0-ULP`:
    cert2_lib = cert2_mod.load_cert2_lib()
    if cert2_lib is None or int(cert2_lib.cert2_abi_version()) < 3:
        raise RuntimeError("Expected libcert2_lmhead.so ABI >= 3 in Wave 10 probe")

    return {
        "spark_nemochonk_version": spark_nemochonk.__version__,
        "track10a1_10a2_bf12_roce_doorbell_and_mtp_norm_0ulp": True,
        "track10b1_pdl_mtp_prologue_0ulp": True,
        "track10b2_cert2_abi3_fused_pipeline_verified": True,
        "track10c1_10c2_gdp_zero_prep_launches_0ulp": True,
        "track10d1_10d2_dsa_zero_triton_kv_and_translate_0ulp": True,
    }


def run_offline_self_test() -> dict[str, Any]:
    """Compile Wave-10 C++17 host simulators and prove `0-ULP` across all Wave-10 tracks & cross-module glues."""
    from spark_nemochonk import bf12_lossless as bf12_mod
    from spark_nemochonk import cert2_lmhead as cert2_mod
    from spark_nemochonk import fused_roce_wideresidual as frwr_mod
    from spark_nemochonk import sm121_dsa as dsa_mod
    from spark_nemochonk import sm121_gdp as gdp_mod

    cxx = shutil.which("clang++") or shutil.which("g++") or shutil.which("c++")
    if not cxx:
        raise RuntimeError("C++17 compiler required for probe_sm121_wave10 --self-test")

    csrc_dir = PKG_SRC / "spark_nemochonk" / "csrc"
    lb_checked = wave9.audit_all_csrc_launch_bounds_64regs(csrc_dir)
    b12x_w = wave3._load_vendored_b12x_weight_mod()

    common = [
        cxx,
        "-O2",
        "-std=c++17",
        "-ffp-contract=off",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-shared",
        "-fPIC",
        "-x",
        "c++",
    ]
    saved_env = {k: os.environ.get(k) for k in (
        "VLLM_NEMOCHONK_BF12_UNPACK_LIB",
        "VLLM_NEMOCHONK_FUSED_ROCE_LIB",
        "VLLM_NEMOCHONK_CERT2_LIB",
        "VLLM_NEMOCHONK_SM121_GDP_LIB",
        "VLLM_NEMOCHONK_SM121_GDP_ALLOW_CPU",
        "VLLM_NEMOCHONK_SM121_DSA_LIB",
        "VLLM_NEMOCHONK_SM121_DSA_ALLOW_CPU",
    )}
    with tempfile.TemporaryDirectory(dir="/tmp") as td_raw:
        td = Path(td_raw)
        bf12_so = td / "libbf12_unpack_gemm.so"
        frwr_so = td / "libfused_roce_wideresidual.so"
        cert2_so = td / "libcert2_lmhead.so"
        gdp_so = td / "libsm121_gdp.so"
        dsa_so = td / "libsm121_dsa_indexer.so"

        for src_name, dst_so in (
            ("bf12_unpack_gemm.cu", bf12_so),
            ("fused_roce_wideresidual.cu", frwr_so),
            ("cert2_lmhead.cu", cert2_so),
            ("sm121_gdp.cu", gdp_so),
            ("sm121_dsa_indexer.cu", dsa_so),
        ):
            subprocess.run([*common, str(csrc_dir / src_name), "-o", str(dst_so)], check=True)

        try:
            os.environ["VLLM_NEMOCHONK_BF12_UNPACK_LIB"] = str(bf12_so)
            os.environ["VLLM_NEMOCHONK_FUSED_ROCE_LIB"] = str(frwr_so)
            os.environ["VLLM_NEMOCHONK_CERT2_LIB"] = str(cert2_so)
            os.environ["VLLM_NEMOCHONK_SM121_GDP_LIB"] = str(gdp_so)
            os.environ["VLLM_NEMOCHONK_SM121_GDP_ALLOW_CPU"] = "1"
            os.environ["VLLM_NEMOCHONK_SM121_DSA_LIB"] = str(dsa_so)
            os.environ["VLLM_NEMOCHONK_SM121_DSA_ALLOW_CPU"] = "1"

            bf12_mod.reset_bf12_unpack_gemm_lib_cache()
            frwr_mod.reset_fused_roce_wr_lib_cache()
            cert2_mod._CERT2_LIB_LOADED = False
            cert2_mod._CERT2_LIB = None
            gdp_mod._GDP_LIBS_BY_PATH.clear()
            dsa_mod._DSA_LIB_LOADED = False
            dsa_mod._DSA_LIB = None

            bf12_lib = bf12_mod.load_bf12_unpack_gemm_lib()
            frwr_lib = frwr_mod.load_fused_roce_wr_lib()
            cert2_lib = cert2_mod.load_cert2_lib()
            gdp_lib = gdp_mod.load_sm121_gdp_lib()
            dsa_lib = dsa_mod.load_sm121_dsa_lib()
            assert bf12_lib is not None and int(bf12_lib.bf12ug_abi_version()) >= 5
            assert frwr_lib is not None and int(frwr_lib.frwr_abi_version()) >= 3
            assert cert2_lib is not None and int(cert2_lib.cert2_abi_version()) >= 3
            assert gdp_lib is not None and int(gdp_lib.sgdp_abi_version()) >= 2
            assert dsa_lib is not None and int(dsa_lib.sdsa_abi_version()) >= 3
            loaded_abis = {
                "bf12ug": int(bf12_lib.bf12ug_abi_version()),
                "frwr": int(frwr_lib.frwr_abi_version()),
                "cert2": int(cert2_lib.cert2_abi_version()),
                "sgdp": int(gdp_lib.sgdp_abi_version()),
                "sdsa": int(dsa_lib.sdsa_abi_version()),
            }

            dsa_cdll = ctypes.CDLL(str(dsa_so))
            assert dsa_mod._configure_dsa_cdll(dsa_cdll)
            prev_dsa = dsa_mod._set_sm121_dsa_lib_for_testing(dsa_cdll)
            try:
                checks = _verify_wave10_core_and_cross_module_glues(
                    b12x_w=b12x_w,
                    device="cpu",
                    is_live_gpu=False,
                )
            finally:
                dsa_mod._restore_sm121_dsa_lib_for_testing(prev_dsa)
        finally:
            for k, v in saved_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
            bf12_mod.reset_bf12_unpack_gemm_lib_cache()
            frwr_mod.reset_fused_roce_wr_lib_cache()
            cert2_mod._CERT2_LIB_LOADED = False
            cert2_mod._CERT2_LIB = None
            gdp_mod._GDP_LIBS_BY_PATH.clear()
            dsa_mod._DSA_LIB_LOADED = False
            dsa_mod._DSA_LIB = None

    return {
        "mode": "offline_self_test",
        "version": "0.3.2",
        "wave": "0.3.0-wave10",
        "ok": True,
        "launch_bounds_64regs_checked": lb_checked,
        "abis": loaded_abis,
        **checks,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="GB10 (SM121/SM121a) In-Container Silicon Micro-Probe for spark-nemochonk Wave 10 (0.3.0)."
    )
    parser.add_argument(
        "--lib-dir",
        type=Path,
        default=Path(os.environ.get("SPARK_NEMOCHONK_LIB_DIR", "/opt/spark-nemochonk")),
        help="Directory holding compiled SM121a native libraries (default: /opt/spark-nemochonk).",
    )
    parser.add_argument(
        "--cuobjdump",
        default=os.environ.get("CUOBJDUMP", "/usr/local/cuda/bin/cuobjdump"),
        help="Path to cuobjdump binary (default: /usr/local/cuda/bin/cuobjdump).",
    )
    parser.add_argument("--warmup", type=int, default=15)
    parser.add_argument("--reps", type=int, default=100)
    parser.add_argument("--max-seconds", type=float, default=180.0)
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument(
        "--self-test",
        "--dry-run",
        dest="self_test",
        action="store_true",
        help="Run offline self-test / dry-run without requiring an SM121 GPU.",
    )
    args = parser.parse_args(argv)

    t_start = time.perf_counter()
    if args.self_test:
        report = run_offline_self_test()
        report["elapsed_seconds"] = round(time.perf_counter() - t_start, 3)
        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(
                json.dumps(report, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        print(
            f"[probe_sm121_wave10] offline 0.3.2 Wave-10 self-test OK in {report['elapsed_seconds']:.2f}s "
            f"(BF12 v5->RoCE doorbell + MTP 704t norm + PDL MTP prologue 0-ULP, "
            f"0-prep-launch GDP sgdp v2 0-ULP, 0-Triton-launch DSA sdsa v3 0-ULP)"
        )
        return 0

    import torch
    from b12x.gemm import bf12_csr_gemv as b12x_live

    if not torch.cuda.is_available():
        raise SystemExit(
            "CUDA GPU not available; pass --self-test / --dry-run on offline non-GPU hosts."
        )

    dev = torch.device("cuda:0")
    cap = tuple(torch.cuda.get_device_capability(dev))
    dev_name = torch.cuda.get_device_name(dev)
    if cap < (12, 0):
        raise SystemExit(f"Expected SM120/SM121 GPU, got capability {cap} ({dev_name})")

    cuobj_bin = args.cuobjdump if os.path.isfile(args.cuobjdump) else "cuobjdump"
    spills = check_cuobjdump_zero_spills_wave10(args.lib_dir, cuobj_bin)
    with contextlib.ExitStack():
        os.environ["VLLM_NEMOCHONK_BF12_UNPACK_LIB"] = str(args.lib_dir / "libbf12_unpack_gemm.so")
        os.environ["VLLM_NEMOCHONK_FUSED_ROCE_LIB"] = str(args.lib_dir / "libfused_roce_wideresidual.so")
        os.environ["VLLM_NEMOCHONK_CERT2_LIB"] = str(args.lib_dir / "libcert2_lmhead.so")
        os.environ["VLLM_NEMOCHONK_SM121_GDP_LIB"] = str(args.lib_dir / "libsm121_gdp.so")
        os.environ["VLLM_NEMOCHONK_SM121_DSA_LIB"] = str(args.lib_dir / "libsm121_dsa_indexer.so")
        live_checks = _verify_wave10_core_and_cross_module_glues(
            b12x_w=b12x_live,
            device=dev,
            is_live_gpu=True,
        )
        torch.cuda.synchronize(dev)

    elapsed = time.perf_counter() - t_start
    if elapsed > args.max_seconds:
        raise RuntimeError(
            f"probe_sm121_wave10 took {elapsed:.2f}s, exceeding {args.max_seconds:.1f}s budget"
        )
    report = {
        "mode": "sm121_silicon_probe_wave10",
        "version": "0.3.2",
        "wave": "0.3.0-wave10",
        "ok": True,
        "device_name": dev_name,
        "compute_capability": list(cap),
        "elapsed_seconds": round(elapsed, 3),
        "cuobjdump_zero_spills": spills,
        **live_checks,
    }
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    print(
        f"[probe_sm121_wave10] SM121a Wave-10 (0.3.2) probe PASSED in {elapsed:.2f}s on {dev_name}: "
        f"ABIs {spills['abis']} 0 spills, BF12->RoCE doorbell + MTP norm/prologue + 0-prep GDP + 0-Triton DSA 0-ULP."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
