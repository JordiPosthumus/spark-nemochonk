# SPDX-License-Identifier: Apache-2.0
"""`256`-row chunked `prompt_logprobs` workspace cap (`<= 256 MiB` FP32 for `262,144` vocab).

Adapted from Christopher Owen's `256`-row `prompt_logprobs` chunking design in
`christopherowen/spark-ds41f` (commit `8a04d7281`, `packages/spark_ds41/spark_ds41/sampling/prompt_logprob.py`,
Apache-2.0) for Mistral 5 Flash (`mistralai/NemoChonk-Flash-422B-A24B-Preview`).

Why this matters on `128 GiB` DGX Spark UMA (`memguard = 2 GiB`):
- NemoChonk-Flash has a `262,144`-token Tekken v15 vocabulary (`1.00 MiB` of FP32
  logits per prompt row — `2.03x` wider than DeepSeek-V4.1's `129,280` vocab).
- Stock vLLM sets `CHUNK_SIZE = 1024` (`1.00 GiB` FP32 per full chunk), so a
  sequence of variable-length `prompt_logprobs` requests below `1,024` tokens
  (e.g. `140, 310, 520, 780, 960` tokens) allocates a fresh `[rows, 262144]` FP32
  block for every rising prompt length and strands multiple `0.3–1.0 GiB` blocks
  inside `CUDACachingAllocator`.
- Evaluating `prompt_logprobs` in fixed `<= 256`-row chunks (`<= 256 MiB` FP32)
  reuses one `256 MiB` logits block for every prompt `>= 256` tokens while
  producing **100% `0-ULP` bit-identical** `(logprob_token_ids, logprobs, selected_token_ranks)`
  tensors because both `logits_fn` and row-wise top-k / logsumexp scoring are
  strictly row-independent.
"""

from __future__ import annotations

from collections.abc import Callable
import contextlib
import logging
import os
from typing import TYPE_CHECKING, Any

try:
    import torch
except ImportError:  # pragma: no cover - controller hosts without PyTorch
    torch = None  # type: ignore[assignment]

if TYPE_CHECKING:
    import torch

logger = logging.getLogger(__name__)

DEFAULT_PROMPT_LOGPROBS_CHUNK_SIZE = 256
DEFAULT_PROMPT_LOGPROBS_FLUSH_ROWS = 1024
_LOW_MEM_FLUSH_THRESHOLD_BYTES = 8 * (1024**3)


def is_chunk_prompt_logprobs_enabled() -> bool:
    raw = os.environ.get("VLLM_NEMOCHONK_CHUNK_PROMPT_LOGPROBS", "1").strip().lower()
    return raw not in ("0", "false", "off", "no", "")


def prompt_logprobs_chunk_size() -> int:
    raw = int(
        os.environ.get(
            "VLLM_NEMOCHONK_PROMPT_LOGPROBS_CHUNK_SIZE",
            str(DEFAULT_PROMPT_LOGPROBS_CHUNK_SIZE),
        )
    )
    if raw <= 0:
        raise ValueError(f"prompt_logprobs chunk size must be positive, got {raw}")
    return raw


def prompt_logprobs_flush_rows() -> int:
    return max(
        1,
        int(
            os.environ.get(
                "VLLM_NEMOCHONK_PROMPT_LOGPROBS_FLUSH_ROWS",
                str(DEFAULT_PROMPT_LOGPROBS_FLUSH_ROWS),
            )
        ),
    )


def _available_host_memory_bytes() -> int | None:
    meminfo = "/proc/meminfo"
    if os.path.isfile(meminfo):
        with contextlib.suppress(OSError, ValueError):
            with open(meminfo, encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("MemAvailable:"):
                        parts = line.split()
                        if len(parts) >= 2 and parts[1].isdigit():
                            return int(parts[1]) * 1024
    with contextlib.suppress(Exception):
        import psutil

        return int(psutil.virtual_memory().available)
    return None


def _maybe_flush_cuda_cache_under_low_memory(
    tensor: torch.Tensor, *, rows: int, flush_rows: int
) -> None:
    if rows < flush_rows or not tensor.is_cuda or not torch.cuda.is_available():
        return
    avail = _available_host_memory_bytes()
    if avail is not None and avail < _LOW_MEM_FLUSH_THRESHOLD_BYTES:
        torch.cuda.empty_cache()


def compute_prompt_logprobs_chunked_overlay(
    orig_compute: Callable[..., tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    prompt_token_ids: torch.Tensor,
    prompt_hidden_states: torch.Tensor,
    logits_fn: Callable[[torch.Tensor], torch.Tensor],
    num_prompt_logprobs: int,
    logprobs_mode: Any = "raw_logprobs",
    *,
    chunk_size: int | None = None,
    flush_rows: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate `orig_compute` in fixed `<= chunk_size` (`256`-row) slices (`0-ULP` identical)."""
    if not is_chunk_prompt_logprobs_enabled():
        return orig_compute(
            prompt_token_ids,
            prompt_hidden_states,
            logits_fn,
            num_prompt_logprobs,
            logprobs_mode,
        )

    eff_chunk = (
        int(chunk_size) if chunk_size is not None else prompt_logprobs_chunk_size()
    )
    if eff_chunk <= 0:
        raise ValueError(f"chunk_size must be positive, got {eff_chunk}")
    eff_flush = (
        int(flush_rows) if flush_rows is not None else prompt_logprobs_flush_rows()
    )

    rows = int(prompt_token_ids.shape[0])
    if rows <= eff_chunk:
        out = orig_compute(
            prompt_token_ids,
            prompt_hidden_states,
            logits_fn,
            num_prompt_logprobs,
            logprobs_mode,
        )
        _maybe_flush_cuda_cache_under_low_memory(
            prompt_token_ids, rows=rows, flush_rows=eff_flush
        )
        return out

    out_token_ids: torch.Tensor | None = None
    out_scores: torch.Tensor | None = None
    out_ranks: torch.Tensor | None = None

    for start in range(0, rows, eff_chunk):
        end = min(start + eff_chunk, rows)
        tok_c, score_c, rank_c = orig_compute(
            prompt_token_ids[start:end],
            prompt_hidden_states[start:end],
            logits_fn,
            num_prompt_logprobs,
            logprobs_mode,
        )
        if out_token_ids is None:
            width = int(score_c.shape[1])
            out_token_ids = torch.empty(
                (rows, width), dtype=tok_c.dtype, device=tok_c.device
            )
            out_scores = torch.empty(
                (rows, width), dtype=score_c.dtype, device=score_c.device
            )
            out_ranks = torch.empty(
                (rows,), dtype=rank_c.dtype, device=rank_c.device
            )
        assert out_scores is not None and out_ranks is not None
        out_token_ids[start:end].copy_(tok_c)
        out_scores[start:end].copy_(score_c)
        out_ranks[start:end].copy_(rank_c)
        del tok_c, score_c, rank_c

    assert (
        out_token_ids is not None
        and out_scores is not None
        and out_ranks is not None
    )
    _maybe_flush_cuda_cache_under_low_memory(
        prompt_token_ids, rows=rows, flush_rows=eff_flush
    )
    return out_token_ids, out_scores, out_ranks


def reference_compute_prompt_logprobs(
    prompt_token_ids: torch.Tensor,
    prompt_hidden_states: torch.Tensor,
    logits_fn: Callable[[torch.Tensor], torch.Tensor],
    num_prompt_logprobs: int,
    logprobs_mode: str = "raw_logprobs",
    *,
    chunk_size: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact PyTorch reference of vLLM's `compute_prompt_logprobs_with_chunking` (`0-ULP` baseline)."""
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    logits_mode = logprobs_mode in ("raw_logits", "processed_logits")
    prompt_ids_i64 = prompt_token_ids.to(torch.int64)
    rows = int(prompt_ids_i64.shape[0])

    tok_chunks: list[torch.Tensor] = []
    score_chunks: list[torch.Tensor] = []
    rank_chunks: list[torch.Tensor] = []

    for start in range(0, rows, chunk_size):
        end = min(start + chunk_size, rows)
        logits = logits_fn(prompt_hidden_states[start:end]).to(torch.float32)
        sampled = prompt_ids_i64[start:end]
        vocab_size = int(logits.shape[-1])
        req_k = vocab_size if num_prompt_logprobs == -1 else int(num_prompt_logprobs)

        sampled_logits = logits.gather(1, sampled.unsqueeze(1)).squeeze(1)
        # Strict count of vocabulary entries with logit > sampled_logit, + 1 (1-indexed rank):
        ranks = (logits > sampled_logits.unsqueeze(1)).sum(dim=1).to(torch.int64) + 1

        if logits_mode:
            row_scores_full = logits
            sampled_scores = sampled_logits.unsqueeze(1)
        else:
            log_z = torch.logsumexp(logits, dim=-1, keepdim=True)
            row_scores_full = logits - log_z
            sampled_scores = sampled_logits.unsqueeze(1) - log_z

        if req_k == 0:
            sel_ids = sampled.unsqueeze(1)
            sel_scores = sampled_scores
        elif req_k >= vocab_size:
            arange_ids = (
                torch.arange(vocab_size, dtype=torch.int64, device=logits.device)
                .unsqueeze(0)
                .expand(end - start, vocab_size)
            )
            sel_ids = torch.cat((sampled.unsqueeze(1), arange_ids), dim=1)
            sel_scores = torch.cat((sampled_scores, row_scores_full), dim=1)
        else:
            top_scores, top_ids = torch.topk(
                row_scores_full, k=req_k, dim=-1, largest=True, sorted=True
            )
            sel_ids = torch.cat((sampled.unsqueeze(1), top_ids.to(torch.int64)), dim=1)
            sel_scores = torch.cat((sampled_scores, top_scores), dim=1)

        tok_chunks.append(sel_ids)
        score_chunks.append(sel_scores)
        rank_chunks.append(ranks)
        del logits

    out_ids = torch.cat(tok_chunks, dim=0) if len(tok_chunks) > 1 else tok_chunks[0]
    out_scores = (
        torch.cat(score_chunks, dim=0) if len(score_chunks) > 1 else score_chunks[0]
    )
    out_ranks = (
        torch.cat(rank_chunks, dim=0) if len(rank_chunks) > 1 else rank_chunks[0]
    )
    return out_ids, out_scores, out_ranks


_PROMPT_LOGPROBS_HOOK_INSTALLED = False


def install_chunked_prompt_logprobs_hook() -> bool:
    """Install `256`-row chunked `prompt_logprobs` hook into `vllm.v1.worker.gpu.sample.prompt_logprob`."""
    global _PROMPT_LOGPROBS_HOOK_INSTALLED
    if _PROMPT_LOGPROBS_HOOK_INSTALLED:
        return True
    if not is_chunk_prompt_logprobs_enabled():
        return False
    try:
        from vllm.v1.worker.gpu.sample import prompt_logprob as plp_mod
    except ImportError:
        return False

    chunk_sz = prompt_logprobs_chunk_size()
    plp_mod.CHUNK_SIZE = chunk_sz

    orig_fn = getattr(plp_mod, "compute_prompt_logprobs_with_chunking", None)
    if orig_fn is None:
        return False
    if getattr(orig_fn, "_spark_nemochonk_chunked_plp", False):
        _PROMPT_LOGPROBS_HOOK_INSTALLED = True
        return True

    def wrapped_compute_prompt_logprobs_with_chunking(
        prompt_token_ids: torch.Tensor,
        prompt_hidden_states: torch.Tensor,
        logits_fn: Callable[[torch.Tensor], torch.Tensor],
        num_prompt_logprobs: int,
        logprobs_mode: Any = "raw_logprobs",
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cur_chunk = int(getattr(plp_mod, "CHUNK_SIZE", prompt_logprobs_chunk_size()))
        return compute_prompt_logprobs_chunked_overlay(
            orig_fn,
            prompt_token_ids,
            prompt_hidden_states,
            logits_fn,
            num_prompt_logprobs,
            logprobs_mode,
            chunk_size=cur_chunk,
        )

    wrapped_compute_prompt_logprobs_with_chunking._spark_nemochonk_chunked_plp = True  # type: ignore[attr-defined]
    wrapped_compute_prompt_logprobs_with_chunking._orig_fn = orig_fn  # type: ignore[attr-defined]
    plp_mod.compute_prompt_logprobs_with_chunking = (
        wrapped_compute_prompt_logprobs_with_chunking
    )
    _PROMPT_LOGPROBS_HOOK_INSTALLED = True
    logger.debug(
        "Installed spark_nemochonk %d-row chunked prompt_logprobs hook.", chunk_sz
    )
    return True


__all__ = [
    "DEFAULT_PROMPT_LOGPROBS_CHUNK_SIZE",
    "DEFAULT_PROMPT_LOGPROBS_FLUSH_ROWS",
    "compute_prompt_logprobs_chunked_overlay",
    "install_chunked_prompt_logprobs_hook",
    "is_chunk_prompt_logprobs_enabled",
    "prompt_logprobs_chunk_size",
    "prompt_logprobs_flush_rows",
    "reference_compute_prompt_logprobs",
]
