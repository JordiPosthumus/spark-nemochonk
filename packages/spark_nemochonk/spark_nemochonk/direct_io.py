# SPDX-License-Identifier: Apache-2.0
"""Page-cache-safe streaming safetensors wrapper for GB10 unified memory.

On NVIDIA DGX Spark (GB10), CPU page cache and GPU allocations share the same
128 GB LPDDR5X physical pool. Reading a 240.5 GiB checkpoint through `mmap`
without releasing read-once pages fills the Linux page cache and can trigger
host OOM without needing root `echo 1 > /proc/sys/vm/drop_caches`.

Issuing `POSIX_FADV_DONTNEED` on each safetensors shard file descriptor as soon
as its tensors have been consumed (and periodically every 4 GiB within large
shards) keeps page-cache residency bounded to a few GiB throughout startup
using unprivileged POSIX syscalls.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
import logging
import os
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

logger = logging.getLogger(__name__)

_FADV_DONTNEED = getattr(os, "POSIX_FADV_DONTNEED", 4)
_DROP_STRIDE_BYTES = 4 * (1024**3)


def drop_file_page_cache(path: str) -> bool:
    """Advise the kernel to drop clean page-cache pages for `path`."""
    if not hasattr(os, "posix_fadvise"):
        return False
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, _FADV_DONTNEED)
        finally:
            os.close(fd)
        return True
    except OSError:
        return False


def page_cache_safe_safetensors_iterator(
    hf_weights_files: Iterable[str],
    inner_iterator_factory: Any,
) -> Iterator[tuple[str, torch.Tensor]]:
    """Yield `(name, tensor)` one shard file at a time, dropping page cache after each shard."""
    files = list(hf_weights_files)
    enabled = os.environ.get("VLLM_NEMOCHONK_FADVISE_DONTNEED", "1") == "1"
    if not enabled or not hasattr(os, "posix_fadvise"):
        yield from inner_iterator_factory(files)
        return

    dropped = 0
    for shard_path in files:
        bytes_seen = 0
        for name, tensor in inner_iterator_factory([shard_path]):
            # Clone out of any live mmap view before dropping the backing pages.
            materialized = (
                tensor.clone() if tensor.device.type == "cpu" else tensor
            )
            bytes_seen += int(materialized.numel() * materialized.element_size())
            yield name, materialized
            if bytes_seen >= _DROP_STRIDE_BYTES:
                drop_file_page_cache(shard_path)
                bytes_seen = 0
        if drop_file_page_cache(shard_path):
            dropped += 1

    if dropped:
        logger.info(
            "Spark NemoChonk direct-fadvise loader: evicted page cache across %d safetensors shards.",
            dropped,
        )


_HOOK_INSTALLED = False


def install_fadvise_safetensors_hook() -> bool:
    """Wrap vLLM's `safetensors_weights_iterator` with `POSIX_FADV_DONTNEED` eviction."""
    global _HOOK_INSTALLED
    if _HOOK_INSTALLED:
        return True
    if os.environ.get("VLLM_NEMOCHONK_FADVISE_DONTNEED", "1") != "1":
        return False
    try:
        from vllm.model_executor.model_loader import weight_utils
    except ImportError:
        return False

    orig_iter = getattr(weight_utils, "safetensors_weights_iterator", None)
    if orig_iter is None or getattr(orig_iter, "_spark_nemochonk_fadvise", False):
        return False

    def wrapped_safetensors_weights_iterator(
        hf_weights_files: list[str],
        use_tqdm_on_load: bool = True,
        *args: Any,
        **kwargs: Any,
    ) -> Iterator[tuple[str, torch.Tensor]]:
        return page_cache_safe_safetensors_iterator(
            hf_weights_files,
            lambda subset: orig_iter(subset, use_tqdm_on_load, *args, **kwargs),
        )

    wrapped_safetensors_weights_iterator._spark_nemochonk_fadvise = True  # type: ignore[attr-defined]
    weight_utils.safetensors_weights_iterator = wrapped_safetensors_weights_iterator
    try:
        from vllm.model_executor.model_loader import default_loader

        if getattr(default_loader, "safetensors_weights_iterator", None) is orig_iter:
            default_loader.safetensors_weights_iterator = wrapped_safetensors_weights_iterator
    except ImportError:
        pass

    _HOOK_INSTALLED = True
    return True


__all__ = [
    "drop_file_page_cache",
    "install_fadvise_safetensors_hook",
    "page_cache_safe_safetensors_iterator",
]
