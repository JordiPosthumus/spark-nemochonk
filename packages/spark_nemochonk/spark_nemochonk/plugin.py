# SPDX-License-Identifier: Apache-2.0
"""vLLM general_plugins entry point for `spark_nemochonk`."""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def register() -> None:
    """Install Spark NemoChonk 0.3.2 Wave-1..13 uneven-TP (0-alloc EAGLE shard + 2-kernel PDL MTP prologue), pretrim_moe, trim_moe, BF12+CSR + Pixtral 30L ViT/Merger/Adapter BF12+CSR + AoT GEMV (M=1..16) + 8+1 sm_121a TMA BF12 TC GEMM (M=17..128, ABI v6) + M=1..128 fused BF12->RoCE doorbell + trailing BF16 w_decay_beta + trailing 4-group fp8_ds_mla KV write + fused RMSNorm/slice/residual_add LatentMoE up_proj + fused ClampedReLU2 w1 + Doorbell-First single-stream LatentMoE overlap + AoT fast unpack + 0-JIT AoT BF12 lm_head + BF12ColSkipWeight, AoT SM121 0-ULP MistralLatentMoE sigmoid-bias top-k router (ABI v1), CERT=2 (ABI v4 16B wmeta4 GEMV + 8+1 TMA screen + zero-sync packed `TP*M*8 B` greedy local argmax + fused quant/screen/select/reset_scatter + single-CUDAGraph multi-step MTP-2/3 G_mega/G_dec capture + zero-copy MTP shared CERT=2), Earned DraftDepth, deep-prompt scheduler pacing, chunked prompt_logprobs, Sequence-Parallel WideResidual + LatentMoE Gate/Down prefill (M >= 512, ABI v4 AoT 0-ULP DirectMesh SP reduce_scatter + MoE column-alltoall S_roce overlap), SM121 DSA/Indexer (ABI v4 160-thread 1D TMA L2::evict_first indexer + 3x TP-sharded prefill q_input_norm + inline block_table page translation + fused qkv_proj FP8 KV write + sm_121a 8+1 warp-specialized 1D TMA sparse MQA + in-place MTP draft decode metadata), SM121 GDP (ABI v2 0-prep-launch inline conv1d+silu recurrent + warp-0 -99.8% SFU dedup + uint2/ld.global.cs loads), fused RoCE WideResidual (frwr ABI v5 AoT 704-thread in-place local WideResidual + 2-kernel PDL trunk prologue + M<=128 consumer-only doorbell + MTP 704-thread fused RoCE+Add+RMSNorm + 18 MiB persisting-L2 P_streams arena), 2 MiB THP MADV_HUGEPAGE LockedHostMemory + RoceOneshotAllReduce._region GPU-L2 + io_uring/O_DIRECT THP bounce slab, L2-prefetch, and zero-skip v3 (ABI v3 P1 feature v5: single-CTA zero-atomic fc2 + 12 KiB BF16 fc1 SMEM + M=17..48 TMA TC crossover; sm_121a 2-stage L2::evict_first 1D TMA zs_moe_tc + zs_tile_active) hooks."""
    from . import is_sm120_family
    from .bf12_lossless import (
        install_fused_clamped_relu2_w1_hook,
        install_fused_latent_moe_up_hook,
    )
    from .cert2_lmhead import (
        install_cert2_logits_processor_hook,
        install_cert2_runner_sample_hook,
        install_mtp_shared_cert2_hook,
    )
    from .direct_io import (
        install_apiserver_heap_trim_hooks,
        install_fadvise_safetensors_hook,
        install_kv_profile_empty_cache_hook,
        install_mm_encoder_heap_trim_hook,
        install_warmup_empty_cache_hook,
    )
    from .draft_depth import install_earned_draft_depth_hooks
    from .fused_roce_wideresidual import (
        install_fused_roce_wideresidual_hook,
        install_mtp_fused_roce_norm_hook,
    )
    from .moe_router import install_sm121_moe_router_hook
    from .pretrim_moe import install_pretrim_moe_hook
    from .prompt_logprobs import install_chunked_prompt_logprobs_hook
    from .roce_guard import (
        install_roce_locked_thp_hooks,
        install_roce_worker_busy_hook,
    )
    from .scheduler_pacing import install_deep_prompt_pacing_hook
    from .sm121_dsa import install_sm121_dsa_hooks
    from .sm121_gdp import install_sm121_gdp_hook
    from .tp_padding import (
        install_mtp_fused_prologue_hook,
        install_tp_padding_model_config_hook,
        install_vocab_parallel_tp_padding_hook,
    )
    from .trim_moe import install_trim_padded_moe_hook

    install_tp_padding_model_config_hook()
    install_vocab_parallel_tp_padding_hook()
    install_mtp_fused_prologue_hook()
    install_pretrim_moe_hook()
    install_trim_padded_moe_hook()
    install_fadvise_safetensors_hook()
    install_kv_profile_empty_cache_hook()
    install_warmup_empty_cache_hook()
    install_mm_encoder_heap_trim_hook()
    install_apiserver_heap_trim_hooks()
    install_roce_locked_thp_hooks()
    install_roce_worker_busy_hook()
    install_cert2_logits_processor_hook()
    install_mtp_shared_cert2_hook()
    install_earned_draft_depth_hooks()
    install_deep_prompt_pacing_hook()
    install_cert2_runner_sample_hook()
    install_chunked_prompt_logprobs_hook()
    install_fused_roce_wideresidual_hook()
    install_mtp_fused_roce_norm_hook()
    install_fused_latent_moe_up_hook()
    install_fused_clamped_relu2_w1_hook()
    install_sm121_moe_router_hook()
    install_sm121_dsa_hooks()
    install_sm121_gdp_hook()
    if is_sm120_family():
        from .zero_skip import maybe_install_multi_tp_zero_skip

        maybe_install_multi_tp_zero_skip()
    logger.debug("Registered spark_nemochonk 0.3.2 plugin.")
