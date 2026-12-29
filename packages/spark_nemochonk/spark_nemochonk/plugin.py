# SPDX-License-Identifier: Apache-2.0
"""vLLM general_plugins entry point for `spark_nemochonk`."""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def register() -> None:
    """Install Spark NemoChonk 0.1.2 uneven-TP, BF12+CSR, CERT=2, L2-prefetch, O_DIRECT, RoCE, and zero-skip hooks."""
    from . import is_sm120_family
    from .cert2_lmhead import install_cert2_runner_sample_hook
    from .direct_io import (
        install_apiserver_heap_trim_hooks,
        install_fadvise_safetensors_hook,
        install_kv_profile_empty_cache_hook,
        install_mm_encoder_heap_trim_hook,
    )
    from .roce_guard import install_roce_worker_busy_hook
    from .tp_padding import (
        install_tp_padding_model_config_hook,
        install_vocab_parallel_tp_padding_hook,
    )

    install_tp_padding_model_config_hook()
    install_vocab_parallel_tp_padding_hook()
    install_fadvise_safetensors_hook()
    install_kv_profile_empty_cache_hook()
    install_mm_encoder_heap_trim_hook()
    install_apiserver_heap_trim_hooks()
    install_roce_worker_busy_hook()
    install_cert2_runner_sample_hook()
    if is_sm120_family():
        from .zero_skip import maybe_install_multi_tp_zero_skip

        maybe_install_multi_tp_zero_skip()
    logger.debug("Registered spark_nemochonk 0.1.2 plugin.")
