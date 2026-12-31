# SPDX-License-Identifier: Apache-2.0
"""Scheduler-Picked Earned MTP Draft Depth (`short = 2 -> most = 3`) & EOS Early Draft Stop.

Attribution & Lineage:
- Modeled directly on and adapted from **Christopher Owen's** scheduler-picked
  earned draft depth and stop-drafts-at-end architecture in
  `christopherowen/spark-ds41f`:
  * `packages/spark_ds41/spark_ds41/scheduler/draft_depth.py` (`408d19a23`,
    `8166a0688`, `5fa4f4fe6`, `77a49416f`)
  * `experiments/2026-12-25-draft-depth/README.md` (`408d19a23`)
  * `experiments/2026-12-24-candidate-90/vllm-r10/0060-Let-the-scheduler-pick-DSparks-draft-depth.patch`
  * `experiments/2026-12-27-stop-drafts-at-end/README.md` (`08090aa25`)

Design & `0-ULP` Target Invariance:
1. Single- and dual-stream (`<= VLLM_NEMOCHONK_EARNED_DRAFT_MAX_REQS`, default `2`)
   decoding begins at `VLLM_NEMOCHONK_EARNED_DRAFT_SHORT` (`2`), avoiding `+50%`
   sequential 1-layer MTP forward + RoCE passes on high-entropy thinking/prose.
2. Only after `VLLM_NEMOCHONK_EARNED_DRAFT_STREAK` (`2`) consecutive full-block
   acceptances (`accepted >= offered`) does a request earn
   `VLLM_NEMOCHONK_EARNED_DRAFT_LONG` (`3`), dropping back to `2` immediately on
   any partial rejection (`accepted < offered`) or whenever batch concurrency exceeds
   `VLLM_NEMOCHONK_EARNED_DRAFT_MAX_REQS` (`> 2` requests).
3. The choice is made deterministically in the vLLM V1 `Scheduler` before
   `_update_after_schedule` hands `num_spec_tokens_to_schedule` to `AsyncScheduler`
   and all TP worker ranks, so ranks never diverge and require zero inter-rank
   agreement collectives.
4. Within an MTP drafting step (`AutoRegressiveSpeculator` / `EagleSpeculator`),
   once every active request in the batch has emitted an active `eos_token_id`
   (`ignore_eos == False`), sequential MTP drafting stops immediately and fills
   any remaining speculative columns with a valid one-hot point-mass proposal
   `q(eos_token_id) = 1.0` (`draft_logits[..., eos] = 0.0`, `-inf` elsewhere),
   which is `0-ULP` target-distribution invariant under both `block` and `token`
   speculative rejection sampling.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
import contextlib
import logging
import os
from typing import Any

try:
    import torch
except ImportError:  # pragma: no cover - controller hosts without PyTorch
    torch = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)


def is_earned_draft_depth_enabled() -> bool:
    return os.environ.get("VLLM_NEMOCHONK_EARNED_DRAFT_DEPTH", "1") == "1"


def earned_draft_short() -> int:
    return int(os.environ.get("VLLM_NEMOCHONK_EARNED_DRAFT_SHORT", "2"))


def earned_draft_long() -> int:
    return int(os.environ.get("VLLM_NEMOCHONK_EARNED_DRAFT_LONG", "3"))


def earned_draft_streak() -> int:
    return int(os.environ.get("VLLM_NEMOCHONK_EARNED_DRAFT_STREAK", "2"))


def earned_draft_max_reqs() -> int:
    return int(os.environ.get("VLLM_NEMOCHONK_EARNED_DRAFT_MAX_REQS", "2"))


def is_eos_draft_stop_enabled() -> bool:
    default = "1" if is_earned_draft_depth_enabled() else "0"
    return os.environ.get("VLLM_NEMOCHONK_EOS_DRAFT_STOP", default) == "1"


def _is_fused_multistep_graph_active_on_spec(spec: Any) -> bool:
    """Return True when Frontier 11A fused multi-step MTP CUDAGraph execution is active on `spec`."""
    with contextlib.suppress(Exception):
        from spark_nemochonk.cert2_lmhead import is_fused_mtp_multistep_graph_enabled

        if not is_fused_mtp_multistep_graph_enabled():
            return False
        return bool(
            getattr(spec, "_nemochonk_in_fused_multistep_capture", False)
            or getattr(spec, "_nemochonk_fused_multistep_active", False)
            or getattr(spec, "_nemochonk_mega_graphs", None)
            or getattr(spec, "_nemochonk_dec_graphs", None)
        )
    return False


def short_block(most: int, short: int | None = None) -> int:
    """Drafts a request gets unless its text earns more, capped at `most`."""
    s_val = earned_draft_short() if short is None else int(short)
    return max(0, min(int(most), s_val))


def decode_rows(
    requests: int,
    most: int,
    *,
    short: int | None = None,
    max_long_requests: int | None = None,
) -> int:
    """Rows of the widest decode batch of `requests` requests."""
    reqs = max(0, int(requests))
    m_val = int(most)
    s_val = short_block(m_val, short)
    cap_reqs = (
        earned_draft_max_reqs()
        if max_long_requests is None
        else max(1, int(max_long_requests))
    )
    return max(
        reqs * (1 + s_val),
        min(reqs, cap_reqs) * (1 + m_val),
    )


class DraftDepth:
    """Per-request consecutive full-block acceptance tracker (`short = 2 -> most = 3`).

    Adapted from Christopher Owen's `spark_ds41.scheduler.draft_depth.DraftDepth`:
    - Starts every request at `self.short` (default `2`).
    - Increments a request's streak only on a full-block acceptance (`accepted >= required`,
      where `required = max(self.short, offered)` so a `2/3` partial rejection while at
      `MTP=3` immediately resets the streak and demotes `3 -> 2`).
    - Promotes a batch of `<= self.max_long_requests` requests to `self.most` (default `3`)
      when at least one scheduled request has reached `>= self.full_steps` consecutive
      full-block acceptances.
    """

    def __init__(
        self,
        most: int | None = None,
        *,
        short: int | None = None,
        full_steps: int | None = None,
        max_long_requests: int | None = None,
    ) -> None:
        self.most = int(earned_draft_long() if most is None else most)
        self.short = short_block(self.most, short)
        self.full_steps = max(
            1, int(earned_draft_streak() if full_steps is None else full_steps)
        )
        self.max_long_requests = max(
            1,
            int(
                earned_draft_max_reqs()
                if max_long_requests is None
                else max_long_requests
            ),
        )
        self._full: dict[str, int] = {}
        self._offered: dict[str, int] = {}

    def streak(self, request_id: str) -> int:
        """Current consecutive full-block acceptance count for `request_id`."""
        return self._full.get(request_id, 0)

    def observe(
        self,
        request_id: str,
        accepted: int,
        *,
        offered: int | None = None,
    ) -> None:
        """Record `accepted` drafts from a verified block of `offered` drafts."""
        expected = (
            self._offered.get(request_id, self.short)
            if offered is None
            else int(offered)
        )
        if expected <= 0:
            return
        required = max(self.short, min(expected, self.most))
        if int(accepted) >= required:
            self._full[request_id] = self._full.get(request_id, 0) + 1
        else:
            self._full.pop(request_id, None)

    def peek(self, request_ids: Iterable[str]) -> int:
        """Compute the draft depth `choose(request_ids)` would select without mutating `_offered`."""
        ids = list(request_ids)
        if not ids or self.short >= self.most:
            return self.short
        if len(ids) <= self.max_long_requests and any(
            self._full.get(rid, 0) >= self.full_steps for rid in ids
        ):
            return self.most
        return self.short

    def choose(self, request_ids: Iterable[str]) -> int:
        """Pick the step's uniform MTP draft depth for `request_ids` and record `_offered`."""
        ids = list(request_ids)
        depth = self.peek(ids)
        for rid in ids:
            self._offered[rid] = depth
        return depth

    def offered(self, request_id: str) -> int:
        """Drafts most recently proposed for `request_id`."""
        return self._offered.get(request_id, self.short)

    def shorten(self, request_id: str) -> None:
        """Clamp `request_id`'s pending offered depth down to `self.short`."""
        self._offered[request_id] = self.short

    def forget(self, request_id: str) -> None:
        """Drop all state for a finished or aborted request."""
        self._full.pop(request_id, None)
        self._offered.pop(request_id, None)


# ---------------------------------------------------------------------------
# EOS Early Draft Stop Helper (`0-ULP` Rejection-Sampling Invariant)
# ---------------------------------------------------------------------------


def normalize_eos_token_ids(raw_eos: Any) -> tuple[int, ...]:
    """Normalize an `int | Sequence[int] | set[int] | None` `eos_token_id` into unique non-negative ints."""
    if raw_eos is None:
        return ()
    if isinstance(raw_eos, (int, bool)):
        if isinstance(raw_eos, bool):
            return ()
        return (int(raw_eos),) if int(raw_eos) >= 0 else ()
    if isinstance(raw_eos, Iterable) and not isinstance(raw_eos, (str, bytes)):
        out: list[int] = []
        for item in raw_eos:
            if not isinstance(item, bool) and isinstance(item, int) and int(item) >= 0:
                val = int(item)
                if val not in out:
                    out.append(val)
        return tuple(out)
    return ()


def _matches_any_eos(tokens_1d: Any, eos_ids: tuple[int, ...]) -> Any:
    """Return a 1-D bool tensor marking which entries of `tokens_1d` are in `eos_ids`."""
    assert torch is not None
    mask = torch.zeros_like(tokens_1d, dtype=torch.bool)
    for eid in eos_ids:
        mask = mask | (tokens_1d == int(eid))
    return mask


def fill_skipped_eos_draft_columns(
    draft_tokens: Any,
    *,
    num_reqs: int,
    completed_steps: int,
    total_steps: int,
    fill_tokens_1d: Any,
    draft_logits: Any = None,
    idx_mapping: Any = None,
) -> None:
    """Populate skipped tail columns `[completed_steps .. total_steps - 1]` with `fill_tokens_1d`.

    When `draft_logits` is present (`probabilistic` MTP drafting), writes an exact
    one-hot point-mass distribution (`0.0` at `fill_tokens_1d`, `-inf` elsewhere) so
    both `block` and `token` speculative rejection sampling preserve the `0-ULP`
    target model distribution without `-1` embedding indices.
    """
    if completed_steps >= total_steps or num_reqs <= 0:
        return
    fill_col = fill_tokens_1d[:num_reqs].to(draft_tokens.dtype).unsqueeze(1)
    draft_tokens[:num_reqs, completed_steps:total_steps] = fill_col.expand(
        num_reqs, total_steps - completed_steps
    )
    if draft_logits is not None and torch is not None:
        rows = (
            idx_mapping[:num_reqs].to(torch.int64)
            if idx_mapping is not None
            else torch.arange(num_reqs, device=draft_logits.device, dtype=torch.int64)
        )
        scatter_idx = fill_tokens_1d[:num_reqs].to(torch.int64).view(num_reqs, 1)
        vocab_dim = int(draft_logits.shape[-1])
        valid = (scatter_idx >= 0) & (scatter_idx < vocab_dim)
        safe_idx = torch.where(valid, scatter_idx, torch.zeros_like(scatter_idx))
        zero_src = torch.zeros((num_reqs, 1), dtype=draft_logits.dtype, device=draft_logits.device)
        neg_inf = float("-inf")
        col_vals = torch.full(
            (num_reqs, vocab_dim),
            neg_inf,
            dtype=draft_logits.dtype,
            device=draft_logits.device,
        )
        col_vals.scatter_(
            -1,
            safe_idx,
            torch.where(valid, zero_src, torch.full_like(zero_src, neg_inf)),
        )
        for col in range(completed_steps, total_steps):
            draft_logits[rows, col] = col_vals


def run_sequential_draft_steps_with_eos_stop(
    step_fn: Any,
    *,
    num_reqs: int,
    num_speculative_tokens: int,
    eos_token_ids: Sequence[int] | int | None,
    draft_tokens: Any,
    last_sampled_tokens: Any = None,
    draft_logits: Any = None,
    idx_mapping: Any = None,
    ignore_eos_flags: Sequence[bool] | None = None,
    max_batch_reqs: int | None = None,
) -> tuple[Any, int]:
    """Execute sequential MTP draft steps `0 .. num_speculative_tokens - 1` with EOS early stop.

    `step_fn(step_idx)` computes and returns the 1-D `[num_reqs]` draft tokens for `step_idx`
    (and writes `draft_logits[..., step_idx, :]` if applicable). Step `0` always executes so
    the drafter's KV cache / recurrent state advances across newly accepted target tokens;
    remaining steps `s + 1 .. K - 1` are skipped as soon as every active request in the batch
    has emitted an active `eos_token_id`.

    Returns `(draft_tokens[:num_reqs, :num_speculative_tokens], steps_executed)`.
    """
    if torch is None or num_speculative_tokens <= 0 or num_reqs <= 0:
        return draft_tokens[:num_reqs, : max(0, num_speculative_tokens)], 0

    eos_ids = normalize_eos_token_ids(eos_token_ids)
    cap_reqs = earned_draft_max_reqs() if max_batch_reqs is None else int(max_batch_reqs)
    any_ignore = bool(ignore_eos_flags and any(bool(f) for f in ignore_eos_flags[:num_reqs]))
    can_stop_early = (
        is_eos_draft_stop_enabled()
        and bool(eos_ids)
        and not any_ignore
        and num_reqs <= cap_reqs
        and num_speculative_tokens >= 2
    )

    done_mask = None
    if can_stop_early and last_sampled_tokens is not None:
        ls = (
            last_sampled_tokens[idx_mapping[:num_reqs]]
            if idx_mapping is not None and int(last_sampled_tokens.shape[0]) > num_reqs
            else last_sampled_tokens[:num_reqs]
        )
        done_mask = _matches_any_eos(ls, eos_ids)

    steps_executed = 0
    for step_idx in range(num_speculative_tokens):
        sampled_step = step_fn(step_idx)
        steps_executed += 1
        draft_tokens[:num_reqs, step_idx] = sampled_step

        if can_stop_early and step_idx + 1 < num_speculative_tokens:
            hit = _matches_any_eos(sampled_step[:num_reqs], eos_ids)
            done_mask = hit if done_mask is None else (done_mask | hit)
            if bool(done_mask.all().item()):
                fill_tok = torch.where(
                    hit,
                    sampled_step[:num_reqs],
                    torch.full_like(sampled_step[:num_reqs], int(eos_ids[0])),
                )
                fill_skipped_eos_draft_columns(
                    draft_tokens,
                    num_reqs=num_reqs,
                    completed_steps=step_idx + 1,
                    total_steps=num_speculative_tokens,
                    fill_tokens_1d=fill_tok,
                    draft_logits=draft_logits,
                    idx_mapping=idx_mapping,
                )
                break

    return draft_tokens[:num_reqs, :num_speculative_tokens], steps_executed


class _EarlyEosDraftStop(Exception):
    """Internal control-flow signal short-circuiting remaining sequential MTP draft steps."""

    def __init__(self, completed_steps: int) -> None:
        super().__init__()
        self.completed_steps = int(completed_steps)


def _extract_speculator_eos_ids(speculator: Any) -> tuple[int, ...]:
    cached = getattr(speculator, "_nemochonk_eos_token_ids", None)
    if cached is not None:
        return cached
    for obj_path in (
        ("vllm_config", "model_config", "hf_text_config"),
        ("vllm_config", "model_config", "hf_config"),
        ("model_config", "hf_text_config"),
        ("model_config", "hf_config"),
        ("draft_model_config", "hf_text_config"),
        ("draft_model_config", "hf_config"),
        ("speculative_config", "target_model_config", "hf_text_config"),
        ("speculative_config", "draft_model_config", "hf_text_config"),
        ("model", "config"),
    ):
        cur = speculator
        for attr in obj_path:
            cur = getattr(cur, attr, None)
            if cur is None:
                break
        if cur is not None:
            eos_ids = normalize_eos_token_ids(getattr(cur, "eos_token_id", None))
            if eos_ids:
                speculator._nemochonk_eos_token_ids = eos_ids
                return eos_ids
    speculator._nemochonk_eos_token_ids = ()
    return ()


def _batch_has_ignore_eos(input_batch: Any) -> bool:
    for attr in ("ignore_eos", "ignore_eos_reqs"):
        val = getattr(input_batch, attr, None)
        if isinstance(val, (set, dict, list, tuple)) and len(val) > 0:
            if isinstance(val, (list, tuple)) and all(isinstance(x, bool) for x in val):
                if any(val):
                    return True
            else:
                req_ids = getattr(input_batch, "req_ids", None) or ()
                if any(r in val for r in req_ids):
                    return True
    return False


# ---------------------------------------------------------------------------
# vLLM V1 Config, Scheduler, and AutoRegressiveSpeculator Runtime Hooks
# ---------------------------------------------------------------------------

_VLLM_CONFIG_DRAFT_HOOK_INSTALLED = False
_SCHEDULER_DRAFT_HOOK_INSTALLED = False
_SPECULATOR_EOS_HOOK_INSTALLED = False


def install_vllm_config_draft_depth_hook() -> bool:
    """Ensure `VllmConfig.get_decode_cudagraph_query_lens` captures both `1+short` and `1+long`."""
    global _VLLM_CONFIG_DRAFT_HOOK_INSTALLED
    if _VLLM_CONFIG_DRAFT_HOOK_INSTALLED:
        return True
    try:
        from vllm.config import vllm as vllm_cfg_mod
    except ImportError:
        return False

    cfg_cls = getattr(vllm_cfg_mod, "VllmConfig", None)
    orig_fn = getattr(cfg_cls, "get_decode_cudagraph_query_lens", None) if cfg_cls is not None else None
    if orig_fn is None or getattr(orig_fn, "_spark_nemochonk_draft_depth_hook", False):
        return False

    def wrapped_get_decode_cudagraph_query_lens(
        self: Any, decode_query_len: int, *args: Any, **kwargs: Any
    ) -> dict[int, int]:
        res = dict(orig_fn(self, decode_query_len, *args, **kwargs))
        if not is_earned_draft_depth_enabled():
            return res
        spec_cfg = getattr(self, "speculative_config", None)
        sched_cfg = getattr(self, "scheduler_config", None)
        if spec_cfg is None or sched_cfg is None:
            return res
        num_spec = getattr(spec_cfg, "num_speculative_tokens", None)
        max_seqs = getattr(sched_cfg, "max_num_seqs", None)
        if not isinstance(num_spec, int) or not isinstance(max_seqs, int) or num_spec <= 0:
            return res
        most = min(num_spec, earned_draft_long())
        short = short_block(most)
        if 0 < short < most:
            q_short = 1 + short
            q_long = 1 + most
            res[q_short] = max(res.get(q_short, 0), max_seqs)
            res[q_long] = min(max_seqs, earned_draft_max_reqs())
        return res

    wrapped_get_decode_cudagraph_query_lens._spark_nemochonk_draft_depth_hook = True  # type: ignore[attr-defined]
    cfg_cls.get_decode_cudagraph_query_lens = wrapped_get_decode_cudagraph_query_lens
    _VLLM_CONFIG_DRAFT_HOOK_INSTALLED = True
    return True


def _observe_scheduler_draft_depth(
    scheduler: Any,
    scheduler_output: Any,
    model_runner_output: Any,
) -> None:
    depth: DraftDepth | None = getattr(scheduler, "_nemochonk_draft_depth", None)
    if depth is None:
        return
    scheduled = getattr(scheduler_output, "scheduled_spec_decode_tokens", None)
    sampled = getattr(model_runner_output, "sampled_token_ids", None)
    req_ids = getattr(model_runner_output, "req_ids", None)
    if not scheduled or not sampled or not req_ids:
        return
    requests_map = getattr(scheduler, "requests", None)
    num_sampled_per_step = int(getattr(scheduler, "num_sampled_tokens_per_step", 1))

    for req_id, generated in zip(req_ids, sampled):
        drafts = scheduled.get(req_id)
        if not drafts or not generated:
            continue
        if isinstance(requests_map, dict):
            req = requests_map.get(req_id)
            if req is None:
                continue
            is_fin = getattr(req, "is_finished", None)
            if callable(is_fin) and is_fin():
                continue
            if int(getattr(req, "num_stale_output_tokens", 0) or 0) > 0:
                continue
        offered = len(drafts)
        if 0 < offered <= depth.most:
            accepted = max(0, len(generated) - num_sampled_per_step)
            depth.observe(req_id, accepted, offered=offered)


def _trim_running_spec_tokens_before_schedule(scheduler: Any) -> None:
    depth: DraftDepth | None = getattr(scheduler, "_nemochonk_draft_depth", None)
    if depth is None:
        return
    running = getattr(scheduler, "running", None) or ()
    waiting = getattr(scheduler, "waiting", None) or ()
    active_slots = len(running) + len(waiting)
    running_ids = [getattr(r, "request_id", None) for r in running if getattr(r, "request_id", None) is not None]
    batch_exceeds_long = active_slots > depth.max_long_requests
    any_streaking = (not batch_exceeds_long) and any(
        depth.streak(rid) >= depth.full_steps for rid in running_ids
    )
    target_cap = depth.most if any_streaking else depth.short

    for req in running:
        rid = getattr(req, "request_id", None)
        spec_ids = getattr(req, "spec_token_ids", None)
        if rid is not None and isinstance(spec_ids, list) and len(spec_ids) > target_cap:
            depth.shorten(rid)
            del spec_ids[target_cap:]


def install_earned_draft_depth_scheduler_hook() -> bool:
    """Hook vLLM V1 `Scheduler` (`__init__`, `schedule`, `_update_after_schedule`, `update_from_output`, `finish_requests`)."""
    global _SCHEDULER_DRAFT_HOOK_INSTALLED
    if _SCHEDULER_DRAFT_HOOK_INSTALLED:
        return True
    try:
        from vllm.v1.core.sched import scheduler as sched_mod
    except ImportError:
        return False

    sched_cls = getattr(sched_mod, "Scheduler", None)
    if sched_cls is None:
        return False
    orig_init = getattr(sched_cls, "__init__", None)
    orig_schedule = getattr(sched_cls, "schedule", None)
    orig_after_sched = getattr(sched_cls, "_update_after_schedule", None)
    orig_update = getattr(sched_cls, "update_from_output", None)
    if (
        orig_init is None
        or orig_schedule is None
        or orig_after_sched is None
        or orig_update is None
        or getattr(orig_init, "_spark_nemochonk_draft_depth_hook", False)
    ):
        return False

    def wrapped_init(self: Any, *args: Any, **kwargs: Any) -> None:
        orig_init(self, *args, **kwargs)
        self._nemochonk_draft_depth = None
        if not is_earned_draft_depth_enabled():
            return
        num_spec = getattr(self, "num_spec_tokens", 0)
        if not isinstance(num_spec, int) or num_spec <= 0:
            return
        most = min(num_spec, earned_draft_long())
        short = short_block(most)
        if 0 < short < most:
            self._nemochonk_draft_depth = DraftDepth(most=most, short=short)
            # Ensure new 1-token decode admissions are not force-padded to `1 + most`
            # when `dynamic_sd_lookup` was left unset.
            if getattr(self, "dynamic_sd_lookup", None) is None:
                max_seqs = int(getattr(getattr(self, "scheduler_config", None), "max_num_seqs", 64) or 64)
                max_long = self._nemochonk_draft_depth.max_long_requests
                self.dynamic_sd_lookup = [
                    most,
                    *(most if b <= max_long else short for b in range(1, max_seqs + 1)),
                ]
            logger.info(
                "Enabled earned MTP draft depth in Scheduler (short=%d -> most=%d, streak=%d, max_reqs=%d).",
                self._nemochonk_draft_depth.short,
                self._nemochonk_draft_depth.most,
                self._nemochonk_draft_depth.full_steps,
                self._nemochonk_draft_depth.max_long_requests,
            )

    def wrapped_schedule(self: Any, *args: Any, **kwargs: Any) -> Any:
        if getattr(self, "_nemochonk_draft_depth", None) is not None:
            _trim_running_spec_tokens_before_schedule(self)
        return orig_schedule(self, *args, **kwargs)

    def wrapped_update_after_schedule(
        self: Any, scheduler_output: Any, *args: Any, **kwargs: Any
    ) -> Any:
        depth: DraftDepth | None = getattr(self, "_nemochonk_draft_depth", None)
        if depth is not None:
            num_sched = getattr(scheduler_output, "num_scheduled_tokens", None)
            if num_sched:
                chosen = depth.choose(num_sched.keys())
                dyn = getattr(self, "dynamic_sd_lookup", None)
                bs = len(num_sched)
                if isinstance(dyn, Sequence) and 0 < bs < len(dyn):
                    chosen = min(chosen, int(dyn[bs]))
                scheduler_output.num_spec_tokens_to_schedule = chosen
        return orig_after_sched(self, scheduler_output, *args, **kwargs)

    def wrapped_update_from_output(
        self: Any,
        scheduler_output: Any,
        model_runner_output: Any,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        _observe_scheduler_draft_depth(self, scheduler_output, model_runner_output)
        res = orig_update(self, scheduler_output, model_runner_output, *args, **kwargs)
        depth: DraftDepth | None = getattr(self, "_nemochonk_draft_depth", None)
        if depth is not None:
            requests_map = getattr(self, "requests", None)
            for rid in getattr(model_runner_output, "req_ids", None) or ():
                if isinstance(requests_map, dict):
                    req = requests_map.get(rid)
                    if req is None or (callable(getattr(req, "is_finished", None)) and req.is_finished()):
                        depth.forget(rid)
                    else:
                        spec_ids = getattr(req, "spec_token_ids", None)
                        cap = depth.offered(rid)
                        if isinstance(spec_ids, list) and len(spec_ids) > cap:
                            del spec_ids[cap:]
        return res

    wrapped_init._spark_nemochonk_draft_depth_hook = True  # type: ignore[attr-defined]
    wrapped_schedule._spark_nemochonk_draft_depth_hook = True  # type: ignore[attr-defined]
    wrapped_update_after_schedule._spark_nemochonk_draft_depth_hook = True  # type: ignore[attr-defined]
    wrapped_update_from_output._spark_nemochonk_draft_depth_hook = True  # type: ignore[attr-defined]

    sched_cls.__init__ = wrapped_init
    sched_cls.schedule = wrapped_schedule
    sched_cls._update_after_schedule = wrapped_update_after_schedule
    sched_cls.update_from_output = wrapped_update_from_output

    orig_free = getattr(sched_cls, "_free_request", None)
    if callable(orig_free) and not getattr(orig_free, "_spark_nemochonk_draft_depth_hook", False):

        def wrapped_free_request(self: Any, request: Any, *args: Any, **kwargs: Any) -> Any:
            depth: DraftDepth | None = getattr(self, "_nemochonk_draft_depth", None)
            rid = getattr(request, "request_id", None)
            if depth is not None and isinstance(rid, str):
                depth.forget(rid)
            return orig_free(self, request, *args, **kwargs)

        wrapped_free_request._spark_nemochonk_draft_depth_hook = True  # type: ignore[attr-defined]
        sched_cls._free_request = wrapped_free_request

    _SCHEDULER_DRAFT_HOOK_INSTALLED = True
    return True


def install_eos_draft_stop_hook() -> bool:
    """Hook `AutoRegressiveSpeculator` (`propose`, `on_prefill_end`, `sample_draft`) for EOS early draft stop."""
    global _SPECULATOR_EOS_HOOK_INSTALLED
    if _SPECULATOR_EOS_HOOK_INSTALLED:
        return True
    try:
        from vllm.v1.worker.gpu.spec_decode.autoregressive import speculator as ar_mod
    except ImportError:
        return False

    ar_cls = getattr(ar_mod, "AutoRegressiveSpeculator", None)
    if ar_cls is None:
        return False
    orig_propose = getattr(ar_cls, "propose", None)
    orig_on_prefill_end = getattr(ar_cls, "on_prefill_end", None)
    orig_sample_draft = getattr(ar_cls, "sample_draft", None)
    if (
        orig_propose is None
        or orig_on_prefill_end is None
        or orig_sample_draft is None
        or getattr(orig_propose, "_spark_nemochonk_eos_stop_hook", False)
    ):
        return False

    def wrapped_propose(self: Any, *args: Any, **kwargs: Any) -> Any:
        # Disabled EOS stop and fused multi-step graphs both make the predicate
        # below unconditionally inactive.  Leave before parsing arguments,
        # querying CUDA capture state, or extracting EOS ids on those hot paths.
        if not is_eos_draft_stop_enabled() or _is_fused_multistep_graph_active_on_spec(
            self
        ):
            self._nemochonk_eos_state = None
            return orig_propose(self, *args, **kwargs)

        input_batch = args[0] if args else kwargs.get("input_batch")
        num_reqs = int(getattr(input_batch, "num_reqs", 0) or 0)
        target_k = kwargs.get("num_speculative_tokens")
        if target_k is None and len(args) >= 11:
            target_k = args[10]
        if target_k is None:
            target_k = getattr(self, "num_speculative_steps", 0)
        target_k = int(target_k or 0)

        dummy_run = bool(kwargs.get("dummy_run", False))
        if len(args) >= 12:
            dummy_run = dummy_run or bool(args[11])

        last_sampled = kwargs.get("last_sampled")
        if last_sampled is None and len(args) >= 7:
            last_sampled = args[6]

        capturing = False
        if torch is not None and torch.cuda.is_available():
            with contextlib.suppress(Exception):
                capturing = bool(torch.cuda.is_current_stream_capturing())

        eos_ids = _extract_speculator_eos_ids(self)
        active = (
            is_eos_draft_stop_enabled()
            and not _is_fused_multistep_graph_active_on_spec(self)
            and not dummy_run
            and not capturing
            and bool(eos_ids)
            and 0 < num_reqs <= earned_draft_max_reqs()
            and target_k >= 2
            and not _batch_has_ignore_eos(input_batch)
        )
        if not active:
            self._nemochonk_eos_state = None
            return orig_propose(self, *args, **kwargs)

        idx_mapping = getattr(input_batch, "idx_mapping", None)
        done_mask = None
        if torch is not None and isinstance(last_sampled, torch.Tensor):
            ls = (
                last_sampled[idx_mapping[:num_reqs]]
                if idx_mapping is not None and int(last_sampled.shape[0]) > num_reqs
                else last_sampled[:num_reqs]
            )
            done_mask = _matches_any_eos(ls, eos_ids)

        self._nemochonk_eos_state = {
            "num_reqs": num_reqs,
            "target_k": target_k,
            "eos_ids": eos_ids,
            "idx_mapping": idx_mapping,
            "done_mask": done_mask,
            "step_calls": 0,
        }
        try:
            return orig_propose(self, *args, **kwargs)
        except _EarlyEosDraftStop:
            return self.draft_tokens[:num_reqs, :target_k]
        finally:
            self._nemochonk_eos_state = None

    def wrapped_on_prefill_end(self: Any, num_reqs: int, *args: Any, **kwargs: Any) -> Any:
        res = orig_on_prefill_end(self, num_reqs, *args, **kwargs)
        if _is_fused_multistep_graph_active_on_spec(self):
            return res
        state = getattr(self, "_nemochonk_eos_state", None)
        if state is not None:
            state["step_calls"] = 1
        if state is not None and torch is not None and int(state["target_k"]) >= 2:
            n_r = int(state["num_reqs"])
            eos_ids: tuple[int, ...] = state["eos_ids"]
            d0 = self.draft_tokens[:n_r, 0]
            hit = _matches_any_eos(d0, eos_ids)
            done_mask = hit if state["done_mask"] is None else (state["done_mask"] | hit)
            state["done_mask"] = done_mask
            if bool(done_mask.all().item()):
                fill_tok = torch.where(
                    hit,
                    d0,
                    torch.full_like(d0, int(eos_ids[0])),
                )
                fill_skipped_eos_draft_columns(
                    self.draft_tokens,
                    num_reqs=n_r,
                    completed_steps=1,
                    total_steps=int(state["target_k"]),
                    fill_tokens_1d=fill_tok,
                    draft_logits=getattr(self, "draft_logits", None),
                    idx_mapping=state["idx_mapping"],
                )
                raise _EarlyEosDraftStop(1)
        return res

    def wrapped_sample_draft(self: Any, *args: Any, **kwargs: Any) -> Any:
        sampled = orig_sample_draft(self, *args, **kwargs)
        if _is_fused_multistep_graph_active_on_spec(self):
            return sampled
        state = getattr(self, "_nemochonk_eos_state", None)
        if state is None or torch is None:
            return sampled
        step_idx = int(state["step_calls"])
        state["step_calls"] = step_idx + 1
        # Step 0 is checked inside `on_prefill_end` right after `draft_tokens[:, 0]` is stored;
        # steps `1 .. target_k - 2` short-circuit here before step `step_idx + 1` launches!
        target_k = int(state["target_k"])
        if 1 <= step_idx < target_k - 1:
            n_r = int(state["num_reqs"])
            eos_ids: tuple[int, ...] = state["eos_ids"]
            cur = sampled[:n_r]
            hit = _matches_any_eos(cur, eos_ids)
            done_mask = hit if state["done_mask"] is None else (state["done_mask"] | hit)
            state["done_mask"] = done_mask
            if bool(done_mask.all().item()):
                self.draft_tokens[:n_r, step_idx] = cur
                fill_tok = torch.where(
                    hit,
                    cur,
                    torch.full_like(cur, int(eos_ids[0])),
                )
                fill_skipped_eos_draft_columns(
                    self.draft_tokens,
                    num_reqs=n_r,
                    completed_steps=step_idx + 1,
                    total_steps=target_k,
                    fill_tokens_1d=fill_tok,
                    draft_logits=getattr(self, "draft_logits", None),
                    idx_mapping=state["idx_mapping"],
                )
                raise _EarlyEosDraftStop(step_idx + 1)
        return sampled

    wrapped_propose._spark_nemochonk_eos_stop_hook = True  # type: ignore[attr-defined]
    wrapped_on_prefill_end._spark_nemochonk_eos_stop_hook = True  # type: ignore[attr-defined]
    wrapped_sample_draft._spark_nemochonk_eos_stop_hook = True  # type: ignore[attr-defined]

    ar_cls.propose = wrapped_propose
    ar_cls.on_prefill_end = wrapped_on_prefill_end
    ar_cls.sample_draft = wrapped_sample_draft
    _SPECULATOR_EOS_HOOK_INSTALLED = True
    return True


def install_earned_draft_depth_hooks() -> tuple[bool, bool, bool]:
    """Install all earned MTP draft-depth and EOS early-stop hooks idempotently."""
    c_ok = install_vllm_config_draft_depth_hook()
    s_ok = install_earned_draft_depth_scheduler_hook()
    e_ok = install_eos_draft_stop_hook()
    return c_ok, s_ok, e_ok


__all__ = [
    "DraftDepth",
    "decode_rows",
    "earned_draft_long",
    "earned_draft_max_reqs",
    "earned_draft_short",
    "earned_draft_streak",
    "fill_skipped_eos_draft_columns",
    "install_earned_draft_depth_hooks",
    "install_earned_draft_depth_scheduler_hook",
    "install_eos_draft_stop_hook",
    "install_vllm_config_draft_depth_hook",
    "is_earned_draft_depth_enabled",
    "is_eos_draft_stop_enabled",
    "normalize_eos_token_ids",
    "run_sequential_draft_steps_with_eos_stop",
    "short_block",
]
