# SPDX-License-Identifier: Apache-2.0
"""vLLM general_plugins entry point for `spark_nemochonk`."""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def register() -> None:
    """Install Spark NemoChonk uneven-TP, BF12+CSR, fadvise, and multi-TP zero-skip hooks."""
    from . import is_sm120_family
    from .direct_io import (
        install_fadvise_safetensors_hook,
        install_kv_profile_empty_cache_hook,
    )
    from .tp_padding import (
        install_tp_padding_model_config_hook,
        install_vocab_parallel_tp_padding_hook,
    )

    install_tp_padding_model_config_hook()
    install_vocab_parallel_tp_padding_hook()
    install_fadvise_safetensors_hook()
    install_kv_profile_empty_cache_hook()
    if is_sm120_family():
        from .zero_skip import maybe_install_multi_tp_zero_skip

        maybe_install_multi_tp_zero_skip()
    logger.debug("Registered spark_nemochonk plugin.")
