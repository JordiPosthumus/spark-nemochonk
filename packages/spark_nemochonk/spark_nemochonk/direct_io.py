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


_KV_PROFILE_HOOK_INSTALLED = False


def install_kv_profile_empty_cache_hook() -> bool:
    """Release temporary `profile_run` allocator segments when `kv_cache_memory_bytes` is set.

    Upstream `vllm.v1.worker.gpu_worker.Worker.determine_available_memory` wraps
    `profile_run()` in `_scoped_allocator_max_split(max_split_size_mb=21)` and
    `memory_profiling` (`gc.collect()` + `torch.cuda.empty_cache()`) on the
    `gpu_memory_utilization` path, but omits both on the `if kv_cache_memory_bytes:`
    early-return path — leaving ~13.6 GiB of temporary prefill/MoE segments pinned
    in PyTorch's default allocator pool when `initialize_from_config` allocates the
    separate `tag="kv_cache"` CuMem pool on 128 GB unified-memory GB10 nodes.
    """
    global _KV_PROFILE_HOOK_INSTALLED
    if _KV_PROFILE_HOOK_INSTALLED:
        return True
    try:
        from contextlib import nullcontext
        import gc
        import torch
        from vllm.v1.worker import gpu_worker as gw
    except ImportError:
        return False

    worker_cls = getattr(gw, "Worker", None)
    orig = getattr(worker_cls, "determine_available_memory", None) if worker_cls is not None else None
    if orig is None or getattr(orig, "_spark_nemochonk_kv_empty_cache", False):
        return False

    max_split_mb = int(getattr(gw, "_MAX_SPLIT_SIZE_MB", 21))

    def wrapped_determine_available_memory(self: Any, *args: Any, **kwargs: Any) -> Any:
        has_manual_kv = bool(
            getattr(getattr(self, "cache_config", None), "kv_cache_memory_bytes", None)
        )
        if not has_manual_kv:
            return orig(self, *args, **kwargs)
        split_fn = getattr(self, "_scoped_allocator_max_split", None)
        ctx = (
            split_fn(max_split_size_mb=max_split_mb)
            if callable(split_fn)
            else nullcontext()
        )
        with ctx:
            res = orig(self, *args, **kwargs)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        logger.info(
            "Spark NemoChonk kv_cache_memory_bytes profile cleanup: released temporary profile_run CUDA segments (max_split=%d MiB).",
            max_split_mb,
        )
        return res

    wrapped_determine_available_memory._spark_nemochonk_kv_empty_cache = True  # type: ignore[attr-defined]
    worker_cls.determine_available_memory = wrapped_determine_available_memory
    _KV_PROFILE_HOOK_INSTALLED = True
    return True


__all__ = [
    "drop_file_page_cache",
    "install_fadvise_safetensors_hook",
    "install_kv_profile_empty_cache_hook",
    "page_cache_safe_safetensors_iterator",
]
