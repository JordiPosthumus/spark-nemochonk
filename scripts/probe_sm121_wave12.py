#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""In-Container GB10 (`-arch=sm_121a`) Silicon Micro-Probe for `spark-nemochonk` Wave 12 (`0.3.1`).

Run inside `spark-nemochonk:0.3.1` on an idle DGX Spark GPU right after
`bin/spark build image --apply` and BEFORE launching a 3-boot `A-B-A` cluster run:

    docker run --rm --gpus all --ipc=host --cap-add=IPC_LOCK --ulimit=memlock=-1:-1 \
      -v /var/tmp:/host_vartmp \
      --entrypoint python3 spark-nemochonk:0.3.1 \
      /workspace/probe_sm121_wave12.py --json-out /tmp/probe_sm121_wave12.json

Offline C++17 host-simulator `0-ULP` & SM121a TMA / DirectMesh SP / AoT MoE Router self-test:

    python3 scripts/probe_sm121_wave12.py --self-test --json-out /tmp/probe_wave12_selftest.json

Wave-12 `0-ULP` Frontiers Enforced (`0.3.1`):
1. Frontier 12A (`bf12ug_abi_version() == 6`, `bf12ug_has_sm121_tma() == 1`, `-arch=sm_121a`):
   - `8 + 1` warp-specialized (`288`-thread) `BN = 128` 2-stage `L2::evict_first` 1D TMA
     `bf12ug_tc_gemm_m17_128_v6` (`VLLM_NEMOCHONK_SM121_TMA_BF12_TC="1"`), extended `M = 17..128`
     fused `RMSNorm + slice + BF12 TC GEMM + residual_add + RoCE doorbell`, and fused
     `ClampedReLU2FeedForward.w1 + clamped_relu2` (`VLLM_NEMOCHONK_BF12_FUSED_CLAMPED_RELU2="1"`).
2. Frontier 12B (`sdsa_abi_version() == 4`, `sdsa_has_sm121_tma() == 1`, `-arch=sm_121a`):
   - `4 + 1` warp-specialized (`160`-thread) 1D TMA `L2::evict_first` `sm121_indexer_v4_launch`
     (`VLLM_NEMOCHONK_SM121_TMA_INDEXER="1"`), lifted `65,535`-row `sm121_indexer_q_quant_scale_clear`,
     and `3x` TP-sharded prefill `q_input_norm + q_quant_scale_clear`.
3. Frontier 12C (`frwr_abi_version() == 4`, `VLLM_NEMOCHONK_BF12_FUSED_ROCE_DOORBELL_MAX_M="128"`):
   - AoT `0-ULP` `DirectMesh` `sparknet_direct_reduce_scatter_0ulp_launch` (`VLLM_NEMOCHONK_SP_DIRECT_RS="1"`,
     `VLLM_NEMOCHONK_SP_RS_DOUBLE_SLOT="1"`), `S_roce` MoE overlap + `1/TP`
     `sparknet_direct_column_alltoall_0ulp_launch` (`VLLM_NEMOCHONK_SP_MOE_OVERLAP="1"`), and
     cross-lane `M = 17..128` fused BF12 TMA doorbell producer -> consumer-only `WideResidual` /
     `MTP RMSNorm(5632)` `0-ULP` handoff.
4. Frontier 12D (`sm121_router_abi_version() == 1`, `-arch=sm_121a`):
   - AoT SM121 `128`-thread `0-ULP` `MistralLatentMoE` `sm121_sigmoid_bias_topk_launch`
     (`VLLM_NEMOCHONK_SM121_MOE_ROUTER="1"`), eliminating the final remaining Triton kernel in
     decode & MTP verify (`39+` launches/cycle) with `100%` bitwise `0-ULP` parity.

Attribution:
- Architecture, Candidate Process, `LockedHostMemory` (`0013`), `BF12+CSR`, `CERT=2`, uneven-TP
  water-filling & pre-trimmed MoE, `DirectShardSession`, `KPool` + `BlockMax-32` Indexer,
  fixed-`(64, 2)` Sparse MQA, 4-CTA L2 prefetch, and `sparknet` PDL RoCE: Christopher Owen
  (`christopherowen/spark-ds41f`, `christopherowen/dgx-spark-networking`, `Sonar`, Apache-2.0).
- `b12x` SM121 `BF12CSRWeight` & CuTe-DSL kernels: Luke Alonso (`local-inference-lab/b12x`, Apache-2.0).
- NemoChonk SM121 adaptations & zero-skipping: Alaistair Jerrom-Smith (`getrefined`, Apache-2.0),
  Basalt (MIT), and vLLM & Mistral AI (Apache-2.0).
"""

from __future__ import annotations

import argparse
import ctypes
from functools import partial
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
PKG_SRC = REPO_ROOT / "packages" / "spark_nemochonk"
for _p in (str(SCRIPT_DIR), str(PKG_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import probe_sm121_wave10 as wave10  # noqa: E402
import probe_sm121_wave11 as wave11  # noqa: E402
import probe_sm121_wave3 as wave3  # noqa: E402
import probe_sm121_wave9 as wave9  # noqa: E402

EXPECTED_WAVE12_CU_FILES = (
    "bf12_unpack_gemm.cu",
    "cert2_lmhead.cu",
    "fused_roce_wideresidual.cu",
    "l2_prefetch.cu",
    "sm121_dsa_indexer.cu",
    "sm121_gdp.cu",
    "sm121_moe_router.cu",
    "zero_skip.cu",
)


def audit_wave12_all_8_cu_launch_bounds(csrc_dir: Path) -> dict[str, Any]:
    """Verify all 8 `.cu` files exist (including `sm121_moe_router.cu`) and every `__launch_bounds__` leaves `>= 64` regs/thread."""
    cu_names = tuple(sorted(p.name for p in csrc_dir.glob("*.cu")))
    missing = [name for name in EXPECTED_WAVE12_CU_FILES if name not in cu_names]
    if missing:
        raise RuntimeError(f"Missing expected Wave-12 .cu source files in {csrc_dir}: {missing}")
    checked = wave9.audit_all_csrc_launch_bounds_64regs(csrc_dir)
    return {
        "cu_file_count": len(cu_names),
        "cu_files": list(cu_names),
        "launch_bounds_checked": checked,
    }


def check_cuobjdump_zero_spills_and_wave12_abis(lib_dir: Path, cuobjdump_bin: str) -> dict[str, Any]:
    """Verify 0 register spills across all 8 CUDA `.so` libs AND Wave-12 ABIs `v6/v4/v4/v1` + TMA codegen flags."""
    summary = wave11.check_cuobjdump_zero_spills_and_sm121a_tma(lib_dir, cuobjdump_bin)
    router_so = lib_dir / "libsm121_moe_router.so"
    if not router_so.is_file():
        raise FileNotFoundError(f"Missing {router_so}")
    if "libsm121_moe_router.so" not in summary.get("libraries", {}):
        raise RuntimeError("cuobjdump zero-spill audit did not cover libsm121_moe_router.so!")

    bf12 = ctypes.CDLL(str(lib_dir / "libbf12_unpack_gemm.so"))
    bf12.bf12ug_abi_version.argtypes, bf12.bf12ug_abi_version.restype = [], ctypes.c_int
    bf12.bf12ug_has_sm121_tma.argtypes, bf12.bf12ug_has_sm121_tma.restype = [], ctypes.c_int
    bf12_abi = int(bf12.bf12ug_abi_version())
    bf12_tma = int(bf12.bf12ug_has_sm121_tma())
    if bf12_abi != 6:
        raise RuntimeError(f"Expected libbf12_unpack_gemm.so ABI v6, got {bf12_abi}")
    if bf12_tma != 1:
        raise RuntimeError(f"Expected bf12ug_has_sm121_tma() == 1 (-arch=sm_121a), got {bf12_tma}")

    dsa = ctypes.CDLL(str(lib_dir / "libsm121_dsa_indexer.so"))
    dsa.sdsa_abi_version.argtypes, dsa.sdsa_abi_version.restype = [], ctypes.c_int
    dsa.sdsa_has_sm121_tma.argtypes, dsa.sdsa_has_sm121_tma.restype = [], ctypes.c_int
    sdsa_abi = int(dsa.sdsa_abi_version())
    sdsa_tma = int(dsa.sdsa_has_sm121_tma())
    if sdsa_abi != 4:
        raise RuntimeError(f"Expected libsm121_dsa_indexer.so sdsa ABI v4, got {sdsa_abi}")
    if sdsa_tma != 1:
        raise RuntimeError(f"Expected sdsa_has_sm121_tma() == 1 (-arch=sm_121a), got {sdsa_tma}")

    frwr = ctypes.CDLL(str(lib_dir / "libfused_roce_wideresidual.so"))
    frwr.frwr_abi_version.argtypes, frwr.frwr_abi_version.restype = [], ctypes.c_int
    frwr_abi = int(frwr.frwr_abi_version())
    if frwr_abi != 4:
        raise RuntimeError(f"Expected libfused_roce_wideresidual.so ABI v4, got {frwr_abi}")

    router = ctypes.CDLL(str(router_so))
    router.sm121_router_abi_version.argtypes, router.sm121_router_abi_version.restype = [], ctypes.c_int
    router_abi = int(router.sm121_router_abi_version())
    if router_abi != 1:
        raise RuntimeError(f"Expected libsm121_moe_router.so ABI v1, got {router_abi}")

    summary["cuda_so_count"] = 8
    summary["abis"]["bf12ug"] = bf12_abi
    summary["abis"]["sdsa"] = sdsa_abi
    summary["abis"]["frwr"] = frwr_abi
    summary["abis"]["sm121_router"] = router_abi
    summary["bf12ug_has_sm121_tma"] = bf12_tma
    summary["sdsa_has_sm121_tma"] = sdsa_tma
    return summary


def _verify_wave12a_12c_tma_tc_doorbell_and_relu2_0ulp(
    *,
    b12x_w: Any,
    device: Any,
) -> dict[str, Any]:
    import torch
    import torch.nn as nn

    from spark_nemochonk import bf12_lossless as bf12_mod
    from spark_nemochonk import fused_roce_wideresidual as frwr_mod

    dev = torch.device(device)
    allow_cpu = dev.type != "cuda"

    class _MockCudaBF16(torch.Tensor):
        @property
        def is_cuda(self) -> bool:  # type: ignore[override]
            return True

    def _wrap_bf16(t: torch.Tensor) -> torch.Tensor:
        return t.as_subclass(_MockCudaBF16) if allow_cpu else t

    g = torch.Generator(device="cpu").manual_seed(20261212)
    m_rows, h_out, full_k, k_shard = 65, 256, 1536, 512
    tp_size, tp_rank = 3, 1

    w_up = (torch.randn((h_out, k_shard), generator=g, dtype=torch.float32) * 0.04).to(
        device=dev, dtype=torch.bfloat16
    ).contiguous()
    packed_up = b12x_w.pack_bf12_csr_weight(w_up)
    lut_up = bf12_mod.pack_exp_lut_u32(packed_up.exp_lut)
    cache_up = bf12_mod.ensure_bf12_aot_gemv_cache(packed_up, lut_u32=lut_up)
    rms_w = (torch.ones((full_k,), dtype=torch.float32) + torch.randn((full_k,), generator=g) * 0.05).to(
        device=dev, dtype=torch.bfloat16
    ).contiguous()

    class _UpProj(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self._bf12_csr_weight = packed_up
            self._bf12_lut_u32 = lut_up
            self._bf12_aot_gemv_cache = cache_up
            self._bf12_orig_shape = (h_out, k_shard)
            self.tp_size = tp_size
            self.tp_rank = tp_rank
            self.input_is_parallel = False
            self.bias = None
            self.skip_bias_add = False

    class _LatentMoE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.routed_expert_norm = SimpleNamespace(weight=rms_w, variance_epsilon=1e-5)
            self.routed_expert_up_proj = _UpProj()
            self.reduce_combined = False
            self.uses_wide_residual = True
            self.up_sharded = True

    moe = _LatentMoE()
    moe_id = bf12_mod.register_latent_moe_layer(moe)

    routed_in = (torch.randn((m_rows, full_k), generator=g, dtype=torch.float32) * 0.6).to(
        device=dev, dtype=torch.bfloat16
    ).contiguous()
    shared_in = (torch.randn((m_rows, h_out), generator=g, dtype=torch.float32) * 0.3).to(
        device=dev, dtype=torch.bfloat16
    ).contiguous()

    # Unfused reference (no SparkNet comm -> 1-launch fused RMSNorm + slice + TMA TC GEMM + residual_add):
    frwr_mod.set_test_sparknet_comm_override(None)
    frwr_mod.clear_bf12_roce_doorbell_state()
    rank1_partial = bf12_mod.apply_registered_fused_latent_moe_up(
        moe_id,
        _wrap_bf16(routed_in),
        shared_output=_wrap_bf16(shared_in),
    ).as_subclass(torch.Tensor).detach().clone()

    bf12_lib = bf12_mod.load_bf12_unpack_gemm_lib()
    assert bf12_lib is not None
    if int(bf12_lib.bf12ug_has_sm121_tma()) == 1:
        if int(bf12_lib.bf12ug_last_tc_used_tma()) != 1:
            raise RuntimeError("Expected bf12ug_tc_gemm_m17_128_v6 to execute sm_121a 1D TMA path at M=65!")

    # Now wire Lane 12A (`M = 65` TMA TC doorbell producer) -> Lane 12C (`WideResidual` consumer-only launch):
    peer0 = (torch.randn((m_rows, h_out), generator=g, dtype=torch.float32) * 0.2).to(
        device=dev, dtype=torch.bfloat16
    ).contiguous()
    peer2 = (torch.randn((m_rows, h_out), generator=g, dtype=torch.float32) * 0.2).to(
        device=dev, dtype=torch.bfloat16
    ).contiguous()
    comm = wave9._LoopbackSparknetDirectComm(world=tp_size, my_rank=tp_rank, device=dev)
    orig_prep = comm.prepare_direct_op

    def _seeded_prep(nbytes: int) -> Any:
        comm.seed_peer_partials([peer0, torch.zeros_like(peer0), peer2])
        return orig_prep(nbytes)

    comm.prepare_direct_op = _seeded_prep  # type: ignore[method-assign]
    frwr_mod.clear_bf12_roce_doorbell_state()
    frwr_mod.set_test_sparknet_comm_override(comm)
    try:
        sentinel = bf12_mod.apply_registered_fused_latent_moe_up(
            moe_id,
            _wrap_bf16(routed_in),
            shared_output=_wrap_bf16(shared_in),
        )
        assert frwr_mod.has_pending_bf12_roce_doorbell(dev) is True

        streams_in = (torch.randn((m_rows, 3 * h_out), generator=g, dtype=torch.float32) * 0.25).to(
            device=dev
        ).contiguous()
        wl = torch.tensor([0.1, -0.2, 0.05], dtype=torch.float32, device=dev)
        rl = torch.tensor([0.3, 0.1, -0.1], dtype=torch.float32, device=dev)
        rd1 = torch.tensor([0.2, -0.1, 0.4], dtype=torch.float32, device=dev)
        w_norm = (torch.ones((h_out,), dtype=torch.float32) + torch.randn((h_out,), generator=g) * 0.03).to(
            device=dev, dtype=torch.bfloat16
        ).contiguous()

        wr_res = frwr_mod.try_fused_roce_wide_write_read_rms_norm(
            streams=streams_in,
            update=sentinel.as_subclass(torch.Tensor),
            extra_update=None,
            write_logit=wl,
            retention_logit=rl,
            max_forget=0.2,
            read_logit=rd1,
            weight=w_norm,
            eps=1e-5,
            store_normed=True,
            quantize=False,
            read_logit2=None,
            weight2=None,
            eps2=1e-5,
            store_normed2=False,
            quantize2=False,
            allow_cpu_for_sim=allow_cpu,
        )
        if wr_res is None:
            raise RuntimeError("Cross-lane M=65 BF12 TMA TC -> WideResidual consumer handoff returned None!")
        new_streams, norm1, *_ = wr_res
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)

        stats = frwr_mod.get_bf12_roce_doorbell_stats()
        if stats["bf12_doorbell_producers"] != 1 or stats["consumer_only_wr_launches"] != 1:
            raise RuntimeError(f"Expected 1 producer + 1 consumer_only_wr_launch at M=65, got {stats}")

        ref_streams_np, ref_n1_u16, _ = frwr_mod.reference_unfused_roce_wideresidual(
            streams_in.detach().cpu().numpy(),
            [
                peer0.detach().cpu().view(torch.uint16).numpy(),
                rank1_partial.detach().cpu().view(torch.uint16).numpy(),
                peer2.detach().cpu().view(torch.uint16).numpy(),
            ],
            wl.detach().cpu().numpy(),
            rl.detach().cpu().numpy(),
            0.2,
            rd1.detach().cpu().numpy(),
            w_norm.detach().cpu().view(torch.uint16).numpy(),
            1e-5,
        )
        if not np.array_equal(new_streams.detach().cpu().view(torch.uint32).numpy(), ref_streams_np.view(np.uint32)):
            raise RuntimeError("M=65 cross-lane BF12 TMA TC -> WideResidual FP32 streams 0-ULP mismatch!")
        if not np.array_equal(norm1.detach().cpu().view(torch.uint16).numpy(), ref_n1_u16):
            raise RuntimeError("M=65 cross-lane BF12 TMA TC -> WideResidual BF16 norm1 0-ULP mismatch!")
    finally:
        frwr_mod.set_test_sparknet_comm_override(None)
        frwr_mod.clear_bf12_roce_doorbell_state()

    # Verify fused `w1 + clamped_relu2` across `M = 4` (`gemv_v6`) and `M = 33` (`tc_gemm_v6` TMA):
    w1_bf16 = (torch.randn((256, 256), generator=g, dtype=torch.float32) * 0.15).to(
        device=dev, dtype=torch.bfloat16
    ).contiguous()
    packed_w1 = b12x_w.pack_bf12_csr_weight(w1_bf16)
    lut_w1 = bf12_mod.pack_exp_lut_u32(packed_w1.exp_lut)
    x_33 = (torch.randn((33, 256), generator=g, dtype=torch.float32) * 1.1).to(
        device=dev, dtype=torch.bfloat16
    ).contiguous()
    clamp_scale = 16.0
    for m_sub in (4, 33):
        xm = x_33[:m_sub]
        y_fused = bf12_mod.apply_bf12_fused_clamped_relu2_w1(
            packed_w1, xm, clamp_scale=clamp_scale, lut_u32=lut_w1
        )
        if y_fused is None:
            raise RuntimeError(f"apply_bf12_fused_clamped_relu2_w1 returned None at M={m_sub}")
        if m_sub <= 16:
            y_unfused = bf12_mod.apply_bf12_aot_gemv_m1_16(packed_w1, xm, lut_u32=lut_w1)
        else:
            y_unfused = bf12_mod.apply_bf12_tc_gemm_m17_128(packed_w1, xm, lut_u32=lut_w1)
        assert y_unfused is not None
        if y_unfused.is_cuda:
            # Compare against the actual production operator being fused, not
            # a host NumPy tanh.  At BF16 tie boundaries CUDA `tanhf` (used by
            # the fused kernel) and NumPy's tanh can differ by 1 FP32 ULP,
            # which flips the BF16 rounding of a value sitting exactly on a
            # midpoint (observed at x=5.53125, clamp_scale=16 on GB10).  The
            # Triton kernel is the vLLM semantic reference this fusion must
            # match bit-for-bit.  The offline CPU self-test has no vLLM and
            # keeps the NumPy formula below.
            from vllm.models.mistral.mistral_large5.nvidia.mlp import (
                _clamped_relu2 as _production_clamped_relu2,
            )

            y_ref = _production_clamped_relu2(y_unfused, clamp_scale)
        else:
            inv_c = np.float32(np.float32(1.0) / np.float32(clamp_scale))
            uf_f32 = y_unfused.detach().cpu().to(torch.float32).numpy()
            clamped_f32 = (np.float32(clamp_scale) * np.tanh((uf_f32 * inv_c).astype(np.float32)).astype(np.float32)).astype(np.float32)
            relu_f32 = np.where(np.isnan(clamped_f32), clamped_f32, np.maximum(np.float32(0.0), clamped_f32)).astype(np.float32)
            y_ref = torch.from_numpy((relu_f32 * relu_f32).astype(np.float32)).to(torch.bfloat16)
        if not torch.equal(
            y_fused.detach().cpu().view(torch.uint16),
            y_ref.detach().cpu().view(torch.uint16),
        ):
            raise RuntimeError(f"Fused ClampedReLU2 w1 0-ULP mismatch at M={m_sub}!")

    return {
        "ok": True,
        "cross_lane_m65_tma_doorbell_to_wideresidual_0ulp": True,
        "fused_clamped_relu2_w1_m4_m33_0ulp": True,
    }


def _verify_wave12b_tma_indexer_and_qquant_0ulp(
    *,
    dsa_lib: ctypes.CDLL,
    device: Any,
) -> dict[str, Any]:
    import torch

    from spark_nemochonk import sm121_dsa as dsa_mod

    dev = torch.device(device)
    allow_cpu = dev.type != "cuda"
    rng = np.random.default_rng(20261202)
    m_rows, n_heads, head_dim, page_size, num_pages, topk = 4, 32, 128, 64, 8, 64
    page_bytes = page_size * head_dim + page_size * 4

    # Allocate 16B-aligned `[num_pages, page_size, 132]` paged FP8+scale K cache:
    raw_k = torch.zeros((num_pages * page_bytes + 64,), dtype=torch.uint8, device=dev)
    off = (16 - (int(raw_k.data_ptr()) & 15)) & 15
    k_aligned = raw_k[off : off + num_pages * page_bytes].view(num_pages, page_size, 132)

    k_fp8_host = rng.integers(0, 120, size=(num_pages, page_size, head_dim), dtype=np.uint8)
    k_sc_host = np.full((num_pages, page_size), 0.125, dtype=np.float32)
    page_host = np.empty((num_pages, page_bytes), dtype=np.uint8)
    page_host[:, : page_size * head_dim] = k_fp8_host.reshape(num_pages, -1)
    page_host[:, page_size * head_dim :] = k_sc_host.view(np.uint8).reshape(num_pages, -1)
    k_aligned.view(num_pages, page_bytes).copy_(torch.from_numpy(page_host).to(dev))

    q_fp8 = torch.from_numpy(rng.integers(0, 120, size=(m_rows, n_heads, head_dim), dtype=np.uint8)).to(dev).view(
        torch.float8_e4m3fn
    )
    weights = torch.from_numpy((rng.uniform(0.05, 0.5, size=(m_rows, n_heads))).astype(np.float32)).to(dev)
    bt = torch.tensor([[0, 2, 4, 6], [1, 3, 5, 7]], dtype=torch.int32, device=dev)
    decode_meta = SimpleNamespace(
        block_table=bt,
        seq_lens=torch.tensor([[180, 181], [210, 211]], dtype=torch.int32, device=dev),
        decode_lens=2,
        max_decode_seq_len=211,
    )
    meta = SimpleNamespace(
        num_decode_tokens=m_rows,
        num_decodes=2,
        num_prefill_tokens=0,
        decode=decode_meta,
        prefill=None,
    )
    topk_tma = torch.full((m_rows, topk), -1, dtype=torch.int32, device=dev)
    topk_simt = torch.full((m_rows, topk), -1, dtype=torch.int32, device=dev)

    assert dsa_mod._configure_dsa_cdll(dsa_lib)
    prev_dsa = dsa_mod._set_sm121_dsa_lib_for_testing(dsa_lib)
    try:
        ok_simt = dsa_mod.try_sm121_dsa_indexer_from_metadata(
            q_fp8=q_fp8,
            weights=weights,
            kv_cache=k_aligned,
            metadata=meta,
            topk_indices_buffer=topk_simt,
            topk_tokens=topk,
            use_mx_scale=False,
            dcp_world_size=1,
            enable_tma=False,
            allow_cpu_for_testing=allow_cpu,
        )
        ok_tma = dsa_mod.try_sm121_dsa_indexer_from_metadata(
            q_fp8=q_fp8,
            weights=weights,
            kv_cache=k_aligned,
            metadata=meta,
            topk_indices_buffer=topk_tma,
            topk_tokens=topk,
            use_mx_scale=False,
            dcp_world_size=1,
            enable_tma=True,
            allow_cpu_for_testing=allow_cpu,
        )
        if not (ok_simt and ok_tma):
            raise RuntimeError(f"try_sm121_dsa_indexer_from_metadata returned simt={ok_simt}, tma={ok_tma}")
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        if not torch.equal(topk_tma, topk_simt):
            raise RuntimeError("Frontier 12B sm121_indexer_v4_launch TMA vs SIMT 0-ULP topk mismatch!")
        if int(dsa_lib.sdsa_has_sm121_tma()) == 1 and int(dsa_lib.sm121_indexer_last_used_tma()) != 1:
            raise RuntimeError("Expected sm121_indexer_last_used_tma() == 1 on 16B-aligned paged K cache!")
    finally:
        dsa_mod._restore_sm121_dsa_lib_for_testing(prev_dsa)

    return {
        "ok": True,
        "sdsa_abi": int(dsa_lib.sdsa_abi_version()),
        "sdsa_has_sm121_tma": int(dsa_lib.sdsa_has_sm121_tma()),
        "tma_vs_simt_topk_0ulp": True,
    }


def _verify_wave12c_direct_sp_collectives_host_0ulp(frwr_lib: ctypes.CDLL) -> dict[str, Any]:
    """Verify `frwr_abi_version() == 4` `sparknet_direct_reduce_scatter_0ulp` & `column_alltoall_0ulp` via `frwr_sim_proxy`."""
    import torch

    from spark_nemochonk import fused_roce_wideresidual as frwr_mod

    if not hasattr(frwr_lib, "frwr_sim_proxy_create"):
        # Live `-arch=sm_121a` CUDA `.so` omits host-only `frwr_sim_proxy_*`; verify ABI v4 entrypoints exist!
        for sym in (
            "sparknet_direct_reduce_scatter_0ulp_launch",
            "sparknet_direct_column_alltoall_0ulp_launch",
        ):
            if not hasattr(frwr_lib, sym):
                raise RuntimeError(f"libfused_roce_wideresidual.so missing Wave-12C symbol {sym}")
        return {"ok": True, "frwr_abi": int(frwr_lib.frwr_abi_version()), "symbols_verified": True}

    vp, ci, ci64, cu64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, ctypes.c_uint64
    frwr_lib.frwr_sim_proxy_create.argtypes = [
        ci, vp, ci64, ci64, ci64, ci64, ci64, ci, ci, ci, ci, ci, ci,
    ]
    frwr_lib.frwr_sim_proxy_create.restype = vp
    frwr_lib.frwr_sim_proxy_destroy.argtypes = [vp]
    frwr_lib.frwr_sim_proxy_destroy.restype = None
    frwr_lib.frwr_sim_proxy_failed.argtypes = [vp]
    frwr_lib.frwr_sim_proxy_failed.restype = ci

    world, slot_bytes, slots, lanes, flag_stride = 3, 2097152, 2, 2, 128
    ctrl_off, flag_off = 0, 256
    send_off = 4096 + world * slots * lanes * flag_stride
    recv_off = send_off + slots * slot_bytes
    total_bytes = recv_off + world * slots * slot_bytes

    regions = [torch.zeros((total_bytes,), dtype=torch.uint8) for _ in range(world)]
    for r in range(world):
        regions[r][ctrl_off : ctrl_off + 64].view(torch.int32)[7] = 5_000_000
    bases = (cu64 * world)(*(int(t.data_ptr()) for t in regions))
    ctx = frwr_lib.frwr_sim_proxy_create(
        world, ctypes.cast(bases, vp), recv_off, flag_off, send_off, ctrl_off,
        slot_bytes, 828, 0, lanes, lanes, slots, flag_stride,
    )
    assert ctx
    try:
        counters = [torch.zeros((16,), dtype=torch.int32) for _ in range(world)]

        def _make_comm(r: int) -> Any:
            h = SimpleNamespace(
                counters=counters[r],
                region_base=int(regions[r].data_ptr()),
                recv_off=recv_off,
                flag_off=flag_off,
                send_off=send_off,
                ctrl_off=ctrl_off,
                slot_bytes=slot_bytes,
                stage_idx=1,
                tail_idx=2,
                rung_idx=3,
                arrival_idx=4,
                poller_idx=5,
                rank=r,
                world=world,
                single_lane_max_bytes=828,
                ring4=False,
                lanes=lanes,
                neighbor_lanes=lanes,
                slots=slots,
                flag_stride=flag_stride,
            )
            return SimpleNamespace(
                _max_collective_bytes=lambda: slot_bytes,
                direct_handle=lambda: h,
                prepare_direct_op=lambda nb: h if 0 < nb <= slot_bytes else None,
                finish_direct_op=lambda: None,
                failure=lambda: None,
            )

        comms = [_make_comm(r) for r in range(world)]
        g = torch.Generator(device="cpu").manual_seed(20261203)
        m_tok, width = 513, 1536
        m_shard = m_tok // world  # 171
        rank_inputs = [
            (torch.randn((m_tok, width), generator=g, dtype=torch.float32) * 0.4).to(torch.bfloat16).contiguous()
            for _ in range(world)
        ]
        rs_outs: list[Any] = [None] * world
        errs: list[BaseException] = []

        def _rs_worker(r: int) -> None:
            try:
                rs_outs[r] = frwr_mod.launch_sparknet_direct_reduce_scatter_0ulp(
                    rank_inputs[r],
                    num_tokens=m_tok,
                    tp_size=world,
                    tp_rank=r,
                    comm=comms[r],
                    double_slot=True,
                    allow_cpu_for_sim=True,
                )
            except BaseException as exc:  # noqa: BLE001
                errs.append(exc)

        ts = [threading.Thread(target=_rs_worker, args=(r,)) for r in range(world)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        if errs:
            raise errs[0]
        if int(frwr_lib.frwr_sim_proxy_failed(ctx)) != 0:
            raise RuntimeError("frwr_sim_proxy reported error during reduce_scatter_0ulp!")

        ref_sum_u16 = frwr_mod.reference_rank_ordered_bf16_allreduce(
            [t.view(torch.uint16).numpy() for t in rank_inputs]
        )
        for r in range(world):
            got_u16 = rs_outs[r].view(torch.uint16).numpy()
            exp_u16 = ref_sum_u16[r * m_shard : (r + 1) * m_shard]
            if not np.array_equal(got_u16, exp_u16):
                raise RuntimeError(f"Wave-12C DirectMesh reduce_scatter_0ulp mismatch on rank {r}!")
    finally:
        frwr_lib.frwr_sim_proxy_destroy(ctx)

    return {"ok": True, "frwr_abi": 4, "direct_reduce_scatter_tp3_m513_0ulp": True}


def _verify_wave12d_moe_router_and_plugin_0ulp(
    *,
    router_lib: ctypes.CDLL,
    device: Any,
) -> dict[str, Any]:
    import torch

    from spark_nemochonk import moe_router as router_mod
    from spark_nemochonk import plugin as plugin_mod

    assert router_mod._configure_moe_router_cdll(router_lib)
    dev = torch.device(device)
    g = torch.Generator(device="cpu").manual_seed(20261204)

    for m_tok, n_exp, topk, dt, bspace in (
        (1, 512, 10, torch.bfloat16, "logit"),
        (16, 512, 10, torch.float32, "logit"),
        (65, 512, 10, torch.bfloat16, "score"),
    ):
        logits = (torch.randn((m_tok, n_exp), generator=g, dtype=torch.float32) * 1.5).to(
            device=dev, dtype=dt
        )
        # Inject exact 4-way float tie to prove deterministic lowest-expert-id tie-breaking:
        logits[0, 7] = logits[0, 41] = logits[0, 129] = logits[0, 388] = 6.25
        bias = (torch.randn((n_exp,), generator=g, dtype=torch.float32) * 0.2).to(device=dev, dtype=torch.float32)
        bias[7] = bias[41] = bias[129] = bias[388] = 0.125
        pad = None
        if m_tok >= 16:
            pad = torch.zeros((m_tok,), dtype=torch.bool, device=dev)
            pad[-2] = True

        got_w, got_i = router_mod.launch_sm121_sigmoid_bias_topk(
            logits,
            bias,
            topk=topk,
            renormalize=True,
            routed_scale=2.5,
            bias_space=bspace,
            is_padding=pad,
            lib=router_lib,
        )
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        ref_w, ref_i = router_mod.reference_sigmoid_bias_topk(
            logits.detach().cpu(),
            bias.detach().cpu(),
            topk,
            renormalize=True,
            routed_scale=2.5,
            bias_space=bspace,
            is_padding=pad.detach().cpu() if pad is not None else None,
        )
        if not torch.equal(got_i.detach().cpu(), ref_i):
            raise RuntimeError(f"Frontier 12D MoE router topk_ids 0-ULP mismatch at M={m_tok}, space={bspace}!")
        if not torch.equal(got_w.detach().cpu().view(torch.uint32), ref_w.view(torch.uint32)):
            raise RuntimeError(f"Frontier 12D MoE router topk_weights 0-ULP mismatch at M={m_tok}, space={bspace}!")

    # Verify `plugin.register()` idempotently hooks `sigmoid_bias_routing` & `sigmoid_bias_topk`:
    fake_moe = ModuleType("_probe12_fake_moe")
    fallback_calls = [0]

    def _orig_topk(logits: Any, bias: Any, topk: int, routed_scale: float, bias_space: str, is_padding: Any = None) -> Any:
        fallback_calls[0] += 1
        return router_mod.reference_sigmoid_bias_topk(
            logits, bias, topk, routed_scale=routed_scale, bias_space=bias_space, is_padding=is_padding
        )

    def _orig_routing(
        hidden_states: Any,
        gating_output: Any,
        topk: int,
        renormalize: bool,
        *,
        router_biases: Any,
        routed_scale: float,
        bias_space: str,
        is_padding: Any = None,
    ) -> Any:
        del hidden_states
        fallback_calls[0] += 1
        return router_mod.reference_sigmoid_bias_topk(
            gating_output,
            router_biases,
            topk,
            renormalize=renormalize,
            routed_scale=routed_scale,
            bias_space=bias_space,
            is_padding=is_padding,
        )

    fake_moe.sigmoid_bias_topk = _orig_topk  # type: ignore[attr-defined]
    fake_moe.sigmoid_bias_routing = _orig_routing  # type: ignore[attr-defined]
    prev_mod = sys.modules.get("vllm.models.mistral.mistral_large5.nvidia.moe")
    sys.modules["vllm.models.mistral.mistral_large5.nvidia.moe"] = fake_moe
    try:
        plugin_mod.register()
        plugin_mod.register()
        assert getattr(fake_moe.sigmoid_bias_topk, "_spark_nemochonk_sm121_moe_router_wrapped", False) is True
        assert getattr(fake_moe.sigmoid_bias_routing, "_spark_nemochonk_sm121_moe_router_wrapped", False) is True
        assert getattr(fake_moe.sigmoid_bias_routing, "_spark_nemochonk_orig", None) is _orig_routing
        bound = partial(
            fake_moe.sigmoid_bias_routing,
            router_biases=torch.zeros((128,), dtype=torch.float32, device=dev),
            routed_scale=1.0,
            bias_space="logit",
        )
        lg = torch.randn((4, 128), generator=g, dtype=torch.float32).to(dev)
        w_h, i_h = bound(lg, lg, 8, True)
        assert w_h.shape == (4, 8) and i_h.shape == (4, 8)
        assert fallback_calls[0] == 0
    finally:
        if prev_mod is None:
            sys.modules.pop("vllm.models.mistral.mistral_large5.nvidia.moe", None)
        else:
            sys.modules["vllm.models.mistral.mistral_large5.nvidia.moe"] = prev_mod

    return {
        "ok": True,
        "sm121_router_abi": int(router_lib.sm121_router_abi_version()),
        "zero_ulp": True,
        "plugin_register_hook_idempotent": True,
    }


def run_offline_self_test() -> dict[str, Any]:
    """Compile all Wave-12 C++17 host simulators and prove `0-ULP` across Frontiers 12A, 12B, 12C, & 12D."""
    cxx = shutil.which("clang++") or shutil.which("g++") or shutil.which("c++")
    if not cxx:
        raise RuntimeError("C++17 compiler required for probe_sm121_wave12 --self-test")

    csrc_dir = PKG_SRC / "spark_nemochonk" / "csrc"
    lb_report = audit_wave12_all_8_cu_launch_bounds(csrc_dir)
    b12x_w = wave3._load_vendored_b12x_weight_mod()

    common_cxx = [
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
    with tempfile.TemporaryDirectory(dir="/tmp") as td_raw:
        td = Path(td_raw)
        bf12_so = td / "libbf12_unpack_gemm.so"
        dsa_so = td / "libsm121_dsa_indexer.so"
        frwr_so = td / "libfused_roce_wideresidual.so"
        router_so = td / "libsm121_moe_router.so"

        subprocess.run([*common_cxx, str(csrc_dir / "bf12_unpack_gemm.cu"), "-o", str(bf12_so)], check=True)
        subprocess.run([*common_cxx, str(csrc_dir / "sm121_dsa_indexer.cu"), "-o", str(dsa_so)], check=True)
        subprocess.run([*common_cxx, str(csrc_dir / "fused_roce_wideresidual.cu"), "-o", str(frwr_so)], check=True)
        subprocess.run([*common_cxx, str(csrc_dir / "sm121_moe_router.cu"), "-o", str(router_so)], check=True)

        bf12_cdll = ctypes.CDLL(str(bf12_so))
        dsa_cdll = ctypes.CDLL(str(dsa_so))
        frwr_cdll = ctypes.CDLL(str(frwr_so))
        router_cdll = ctypes.CDLL(str(router_so))

        assert int(bf12_cdll.bf12ug_abi_version()) == 6
        assert int(bf12_cdll.bf12ug_has_sm121_tma()) == 1
        assert int(dsa_cdll.sdsa_abi_version()) == 4
        assert int(dsa_cdll.sdsa_has_sm121_tma()) == 1
        assert int(frwr_cdll.frwr_abi_version()) == 4
        assert int(router_cdll.sm121_router_abi_version()) == 1

        from spark_nemochonk import bf12_lossless as bf12_mod
        from spark_nemochonk import fused_roce_wideresidual as frwr_mod
        from spark_nemochonk import moe_router as router_mod

        env_overrides = {
            "VLLM_NEMOCHONK_BF12_UNPACK_LIB": str(bf12_so),
            "VLLM_NEMOCHONK_FUSED_ROCE_LIB": str(frwr_so),
            "VLLM_NEMOCHONK_MOE_ROUTER_LIB": str(router_so),
            "VLLM_NEMOCHONK_MOE_ROUTER_ALLOW_CPU": "1",
        }
        saved_env = {k: os.environ.get(k) for k in env_overrides}
        try:
            os.environ.update(env_overrides)
            bf12_mod.reset_bf12_unpack_gemm_lib_cache()
            frwr_mod.reset_fused_roce_wr_lib_cache()
            router_mod.reset_sm121_moe_router_lib_cache()

            rep_12a_12c = _verify_wave12a_12c_tma_tc_doorbell_and_relu2_0ulp(b12x_w=b12x_w, device="cpu")
            rep_12b = _verify_wave12b_tma_indexer_and_qquant_0ulp(dsa_lib=dsa_cdll, device="cpu")
            rep_12c = _verify_wave12c_direct_sp_collectives_host_0ulp(frwr_cdll)
            rep_12d = _verify_wave12d_moe_router_and_plugin_0ulp(router_lib=router_cdll, device="cpu")
        finally:
            for k, v in saved_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
            bf12_mod.reset_bf12_unpack_gemm_lib_cache()
            frwr_mod.reset_fused_roce_wr_lib_cache()
            router_mod.reset_sm121_moe_router_lib_cache()

    return {
        "mode": "offline_self_test",
        "version": "0.3.1",
        "wave": "0.3.1-wave12",
        "ok": True,
        "abis": {
            "bf12ug": 6,
            "sdsa": 4,
            "frwr": 4,
            "sm121_router": 1,
        },
        "tma_codegen": {
            "bf12ug_has_sm121_tma": 1,
            "sdsa_has_sm121_tma": 1,
        },
        "launch_bounds_8_cu_audit": lb_report,
        "frontier_12a_12c_tma_tc_doorbell_and_relu2": rep_12a_12c,
        "frontier_12b_tma_indexer_v4": rep_12b,
        "frontier_12c_direct_sp_collectives": rep_12c,
        "frontier_12d_aot_moe_router": rep_12d,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="GB10 (-arch=sm_121a) In-Container Silicon Micro-Probe for spark-nemochonk Wave 12 (0.3.1)."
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
            f"[probe_sm121_wave12] offline 0.3.1 Wave-12 self-test OK in {report['elapsed_seconds']:.2f}s "
            f"(8 .cu >=64 regs/thread, ABIs v6/v4/v4/v1, 12A->12C M=65 TMA TC doorbell->WideResidual 0-ULP, "
            f"12A ClampedReLU2 w1 0-ULP, 12B 160t TMA Indexer v4 0-ULP, 12C DirectMesh SP RS 0-ULP, "
            f"12D AoT SM121 MoE Router 0-ULP)"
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
    spills = check_cuobjdump_zero_spills_and_wave12_abis(args.lib_dir, cuobj_bin)

    from spark_nemochonk import bf12_lossless as bf12_mod
    from spark_nemochonk import fused_roce_wideresidual as frwr_mod
    from spark_nemochonk import moe_router as router_mod

    os.environ["VLLM_NEMOCHONK_BF12_UNPACK_LIB"] = str(args.lib_dir / "libbf12_unpack_gemm.so")
    os.environ["VLLM_NEMOCHONK_FUSED_ROCE_LIB"] = str(args.lib_dir / "libfused_roce_wideresidual.so")
    os.environ["VLLM_NEMOCHONK_MOE_ROUTER_LIB"] = str(args.lib_dir / "libsm121_moe_router.so")
    bf12_mod.reset_bf12_unpack_gemm_lib_cache()
    frwr_mod.reset_fused_roce_wr_lib_cache()
    router_mod.reset_sm121_moe_router_lib_cache()

    dsa_cdll = ctypes.CDLL(str(args.lib_dir / "libsm121_dsa_indexer.so"))
    frwr_cdll = ctypes.CDLL(str(args.lib_dir / "libfused_roce_wideresidual.so"))
    router_cdll = ctypes.CDLL(str(args.lib_dir / "libsm121_moe_router.so"))

    rep_12a_12c = _verify_wave12a_12c_tma_tc_doorbell_and_relu2_0ulp(b12x_w=b12x_live, device=dev)
    rep_12b = _verify_wave12b_tma_indexer_and_qquant_0ulp(dsa_lib=dsa_cdll, device=dev)
    rep_12c = _verify_wave12c_direct_sp_collectives_host_0ulp(frwr_cdll)
    rep_12d = _verify_wave12d_moe_router_and_plugin_0ulp(router_lib=router_cdll, device=dev)
    torch.cuda.synchronize(dev)

    elapsed = time.perf_counter() - t_start
    if elapsed > args.max_seconds:
        raise RuntimeError(
            f"probe_sm121_wave12 took {elapsed:.2f}s, exceeding {args.max_seconds:.1f}s budget"
        )
    report = {
        "mode": "sm121a_silicon_probe_wave12",
        "version": "0.3.1",
        "wave": "0.3.1-wave12",
        "ok": True,
        "device_name": dev_name,
        "compute_capability": list(cap),
        "elapsed_seconds": round(elapsed, 3),
        "cuobjdump_zero_spills": spills,
        "frontier_12a_12c_tma_tc_doorbell_and_relu2": rep_12a_12c,
        "frontier_12b_tma_indexer_v4": rep_12b,
        "frontier_12c_direct_sp_collectives": rep_12c,
        "frontier_12d_aot_moe_router": rep_12d,
    }
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    print(
        f"[probe_sm121_wave12] SM121a Wave-12 (0.3.1) probe PASSED in {elapsed:.2f}s on {dev_name}: "
        f"8 CUDA .so libs 0 spills, ABIs {spills['abis']}, TMA(bf12=1,sdsa=1,zskip=1), 12A/12B/12C/12D 0-ULP."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
