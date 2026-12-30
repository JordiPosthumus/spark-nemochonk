# SPDX-License-Identifier: Apache-2.0
"""vLLM general_plugins entry point for `spark_nemochonk`."""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def register() -> None:
    """Install Spark NemoChonk 0.2.8 Wave-1..9 uneven-TP (0-alloc contiguous EAGLE shard_padded_eagle_inputs custom_op), pretrim_moe, trim_moe, BF12+CSR + Pixtral 30L ViT/Merger/Adapter BF12+CSR + AoT GEMV (M=1..16, ABI v4 1.50 B/w 16-row single-CTA + byte-range l2_prefetched_bytes + fused RMSNorm/slice/residual_add LatentMoE up_proj) + Doorbell-First single-stream LatentMoE overlap (-148 event nodes/step) + AoT TC GEMM (M=17..128) + AoT fast unpack + 0-JIT AoT BF12 lm_head + BF12ColSkipWeight, CERT=2 (M=1..64, specialized BM=2/3 4-CTA/SM + 16 KiB SMEM sm_x survivor eval) + persistent 2-slot sparse survivor reset + zero-copy MTP shared CERT=2, Earned DraftDepth, deep-prompt scheduler pacing, chunked prompt_logprobs, Sequence-Parallel WideResidual + LatentMoE Gate/Down prefill (M >= 512, 0-ULP sparknet_0ulp static-tile reduce_scatter), SM121 DSA/Indexer (ABI v2 fused Indexer prologue + AoT q_quant_scale_clear + TP query-sharded prefill Indexer + HW FP8 E4M3FN + in-place MTP draft decode metadata), SM121 GDP (warp-0 -99.8% SFU dedup + uint2/ld.global.cs loads + L2 streaming state + 100% SMEM carveout + zero-copy/zero-sync prefill), fused RoCE WideResidual (ABI v2 + 18 MiB persisting-L2 P_streams in-place arena), L2-prefetch, io_uring/O_DIRECT shard loader (ARMv9 NEON vshll_n_u16 + 4-slot cudaEvent_t bounce DMA), and zero-skip v3 (MAX_SLOTS=2048 + 0-retile TC grouped-MoE zs_moe_tc + zs_tile_active) hooks."""
    from . import is_sm120_family
    from .bf12_lossless import install_fused_latent_moe_up_hook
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
    from .fused_roce_wideresidual import install_fused_roce_wideresidual_hook
    from .pretrim_moe import install_pretrim_moe_hook
    from .prompt_logprobs import install_chunked_prompt_logprobs_hook
    from .roce_guard import install_roce_worker_busy_hook
    from .scheduler_pacing import install_deep_prompt_pacing_hook
    from .sm121_dsa import install_sm121_dsa_hooks
    from .sm121_gdp import install_sm121_gdp_hook
    from .tp_padding import (
        install_tp_padding_model_config_hook,
        install_vocab_parallel_tp_padding_hook,
    )
    from .trim_moe import install_trim_padded_moe_hook

    install_tp_padding_model_config_hook()
    install_vocab_parallel_tp_padding_hook()
    install_pretrim_moe_hook()
    install_trim_padded_moe_hook()
    install_fadvise_safetensors_hook()
    install_kv_profile_empty_cache_hook()
    install_warmup_empty_cache_hook()
    install_mm_encoder_heap_trim_hook()
    install_apiserver_heap_trim_hooks()
    install_roce_worker_busy_hook()
    install_cert2_logits_processor_hook()
    install_mtp_shared_cert2_hook()
    install_earned_draft_depth_hooks()
    install_deep_prompt_pacing_hook()
    install_cert2_runner_sample_hook()
    install_chunked_prompt_logprobs_hook()
    install_fused_roce_wideresidual_hook()
    install_fused_latent_moe_up_hook()
    install_sm121_dsa_hooks()
    install_sm121_gdp_hook()
    if is_sm120_family():
        from .zero_skip import maybe_install_multi_tp_zero_skip

        maybe_install_multi_tp_zero_skip()
    logger.debug("Registered spark_nemochonk 0.2.8 plugin.")
