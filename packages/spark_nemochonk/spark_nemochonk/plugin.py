# SPDX-License-Identifier: Apache-2.0
"""vLLM general_plugins entry point for `spark_nemochonk`."""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def register() -> None:
    """Install Spark NemoChonk 0.2.0 Wave-1 uneven-TP, trim_moe, BF12+CSR, CERT=2 (M=1..64), Earned DraftDepth, chunked prompt_logprobs, fused RoCE WideResidual, L2-prefetch, io_uring/O_DIRECT shard loader, and zero-skip hooks."""
    from . import is_sm120_family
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
    from .prompt_logprobs import install_chunked_prompt_logprobs_hook
    from .roce_guard import install_roce_worker_busy_hook
    from .tp_padding import (
        install_tp_padding_model_config_hook,
        install_vocab_parallel_tp_padding_hook,
    )
    from .trim_moe import install_trim_padded_moe_hook

    install_tp_padding_model_config_hook()
    install_vocab_parallel_tp_padding_hook()
    install_trim_padded_moe_hook()
    install_fadvise_safetensors_hook()
    install_kv_profile_empty_cache_hook()
    install_warmup_empty_cache_hook()
    install_mm_encoder_heap_trim_hook()
    install_apiserver_heap_trim_hooks()
    install_roce_worker_busy_hook()
    install_earned_draft_depth_hooks()
    install_cert2_logits_processor_hook()
    install_mtp_shared_cert2_hook()
    install_cert2_runner_sample_hook()
    install_chunked_prompt_logprobs_hook()
    install_fused_roce_wideresidual_hook()
    if is_sm120_family():
        from .zero_skip import maybe_install_multi_tp_zero_skip

        maybe_install_multi_tp_zero_skip()
    logger.debug("Registered spark_nemochonk 0.2.0 plugin.")
