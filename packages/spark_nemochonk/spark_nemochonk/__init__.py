# SPDX-License-Identifier: Apache-2.0
"""Spark GB10 (SM121) lossless runtime package for NemoChonk-Flash (Mistral Large 5)."""

from __future__ import annotations

from functools import cache

__version__ = "0.1.0"


@cache
def is_sm120_family() -> bool:
    """Return True on SM120-family GPUs (GB10 SM121, RTX PRO 6000 / 5090 SM120)."""
    try:
        from vllm.platforms import current_platform

        return bool(
            current_platform.is_cuda()
            and current_platform.is_device_capability_family(120)
        )
    except Exception:  # noqa: BLE001
        return False


__all__ = ["__version__", "is_sm120_family"]
