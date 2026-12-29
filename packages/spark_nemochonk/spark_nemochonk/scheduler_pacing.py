# SPDX-License-Identifier: Apache-2.0
"""Backlog-Aware Chunked Prefill & Deep-Prompt (`262k..1M`) Scheduler Pacing.

Attribution & Lineage:
- Directly modeled on and adapted from **Christopher Owen's** `SparkSchedulerMixin`
  in `christopherowen/spark-ds41f`:
  * `packages/spark_ds41/spark_ds41/scheduler/mixin.py` (`e62f4e427`, `ae2d56229`,
    `827c15da7`, `candidate-90` @ `408d19a23`)
  * `tests/test_deep_prompt_pacing.py` (`ae2d56229`, `e62f4e427`)

Design & `0-ULP` Lossless Invariance:
1. **`262k..1M` Context-Aware Constant Chunk Sizing (`_deep_chunk_threshold`):**
   - Solo prefills (`num_runnable_decodes == 0`) retain the full unthrottled step
     token budget (`2,048` on `TP=3`, `16,384` on `TP=4`, `24,576..32,768` on `TP=5..8`).
   - Beside active decode streams (`num_runnable_decodes > 0`), prompts deeper than
     `262,144` computed tokens (`_DEEP_CONTEXT_THRESHOLD_TOKENS`) step down to
     `4,096`-token constant chunks, and prompts deeper than `524,288` computed tokens
     (`_ULTRA_DEEP_CONTEXT_THRESHOLD_TOKENS`, e.g., `623k` Pi sessions & `1M` suites)
     step down to `2,048`-token constant chunks (`TP=3` stays at constant `2,048`
     chunks across all depths), eliminating quadratic `16k..32k` Lightning-Indexer
     prefill stalls.
2. **Backlog-Aware Pause & Interleave Stride (`_prefill_pause_stride`, `e62f4e427`):**
   - Scans up to `64` (`_WAITING_SCAN = 64`, up from `16`) waiting requests with
     per-step memoized prefix-cache hit lookups (`0` quadratic re-probing).
   - With `<= 2` step budgets (`_PREFILL_BACKLOG_BUDGETS = 2`) of uncached prompt
     tokens waiting behind an active prefill, keeps every pause/interleave (`stride = 1`);
     with `> 2` step budgets waiting, keeps every 2nd pause (`stride = 2`); with `> 4`
     step budgets waiting, keeps every 4th pause (`stride = 4`), draining deep prompt
     backlogs without starving active decode streams.
3. **Elapsed-Stall `K = 2` Pure-Decode Interleave & 64-Deep Shortest-Finish Admission:**
   - Reorders the first `64` unstarted FCFS waiting prompts stably by estimated solo
     finish time (`arrival_time + uncached_tokens / 15000.0`) so short interactive
     prompts jump ahead of `16..63` queued long prompts without unbounded starvation.
   - Interleaves `K = 2` pure-decode steps (`throttle_prefills = True`, enabling FULL
     CUDAGraph decode bursts) whenever accumulated prefill stall reaches
     `stall_threshold_s * pause_stride`, and yields an in-progress long prefill for
     1 step (`next_decode_eligible_step`) when a 1-chunk short prompt is waiting and
     a seat is open (bounded by `prefill_yield_limit_s = 10.0 s`).
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
import itertools
import logging
import os
import time
from typing import Any

logger = logging.getLogger(__name__)

DEEP_CONTEXT_THRESHOLD_TOKENS = 262_144
ULTRA_DEEP_CONTEXT_THRESHOLD_TOKENS = 524_288
DEEP_CONTEXT_CHUNK_GRID = 2_048
DEEP_CONTEXT_CHUNK_TIER = 4_096
ULTRA_DEEP_CONTEXT_CHUNK_TIER = 2_048
WAITING_SCAN_DEFAULT = 64
PREFILL_BACKLOG_BUDGETS_DEFAULT = 2
PREFILL_DECODE_INTERLEAVE_STEPS_DEFAULT = 2
PREFILL_DECODE_STALL_THRESHOLD_S_DEFAULT = 1.0
PREFILL_YIELD_LIMIT_S_DEFAULT = 10.0
SHORTEST_FIRST_TOKENS_PER_S = 15_000.0

# Empirical GB10 hybrid GDP + Sparse-MQA + Lightning-Indexer step-cost curve (seconds):
PREFILL_STEP_FIXED_S = 0.085
PREFILL_STEP_MARGINAL_S_PER_TOK = 1.85e-4
PREFILL_STEP_ATTN_S_PER_TOK2 = 1.95e-9
PREFILL_WALL_CLOCK_MIN_S = 0.05


def is_deep_prompt_pacing_enabled() -> bool:
    return os.environ.get("VLLM_NEMOCHONK_DEEP_PROMPT_PACING", "1") == "1"


def waiting_scan_depth() -> int:
    return max(1, int(os.environ.get("VLLM_NEMOCHONK_WAITING_SCAN", str(WAITING_SCAN_DEFAULT))))


def prefill_backlog_budgets() -> int:
    return max(
        1,
        int(
            os.environ.get(
                "VLLM_NEMOCHONK_PREFILL_BACKLOG_BUDGETS",
                str(PREFILL_BACKLOG_BUDGETS_DEFAULT),
            )
        ),
    )


def deep_context_threshold_tokens() -> int:
    return max(
        DEEP_CONTEXT_CHUNK_GRID,
        int(
            os.environ.get(
                "VLLM_NEMOCHONK_DEEP_CONTEXT_THRESHOLD",
                str(DEEP_CONTEXT_THRESHOLD_TOKENS),
            )
        ),
    )


def ultra_deep_context_threshold_tokens() -> int:
    return max(
        deep_context_threshold_tokens(),
        int(
            os.environ.get(
                "VLLM_NEMOCHONK_ULTRA_DEEP_CONTEXT_THRESHOLD",
                str(ULTRA_DEEP_CONTEXT_THRESHOLD_TOKENS),
            )
        ),
    )


def deep_context_chunk_tier() -> int:
    return max(
        256,
        int(os.environ.get("VLLM_NEMOCHONK_DEEP_CHUNK_TIER", str(DEEP_CONTEXT_CHUNK_TIER))),
    )


def ultra_deep_context_chunk_tier() -> int:
    return max(
        256,
        int(
            os.environ.get(
                "VLLM_NEMOCHONK_ULTRA_DEEP_CHUNK_TIER",
                str(ULTRA_DEEP_CONTEXT_CHUNK_TIER),
            )
        ),
    )


def prefill_stall_threshold_s() -> float:
    return max(
        0.05,
        float(
            os.environ.get(
                "VLLM_NEMOCHONK_PREFILL_STALL_THRESHOLD_S",
                str(PREFILL_DECODE_STALL_THRESHOLD_S_DEFAULT),
            )
        ),
    )


def prefill_decode_interleave_steps() -> int:
    return max(
        1,
        int(
            os.environ.get(
                "VLLM_NEMOCHONK_PREFILL_DECODE_INTERLEAVE_STEPS",
                str(PREFILL_DECODE_INTERLEAVE_STEPS_DEFAULT),
            )
        ),
    )


def prefill_yield_limit_s() -> float:
    return max(
        0.1,
        float(
            os.environ.get(
                "VLLM_NEMOCHONK_PREFILL_YIELD_LIMIT_S",
                str(PREFILL_YIELD_LIMIT_S_DEFAULT),
            )
        ),
    )


def filter_pause_boundaries(boundaries: Sequence[int], stride: int) -> tuple[int, ...]:
    """Select even-sized pause boundaries by backlog `stride` (`1`, `2`, or `4`).

    Exact port of Christopher Owen's `e62f4e427` pause-skipping rule: keeps every
    pause (`stride == 1`), every second (`stride == 2`), or every fourth
    (`stride == 4`), and never fewer than one pause when `boundaries` is non-empty.
    """
    clean = tuple(sorted({int(b) for b in boundaries if int(b) > 0}))
    if not clean or stride <= 1:
        return clean
    picked = clean[stride - 1 :: stride]
    if picked:
        return picked
    return clean[len(clean) // 2 :][:1]


def _request_needs_no_more_steps(req: Any) -> bool:
    placeholders = int(getattr(req, "num_output_placeholders", 0) or 0)
    max_toks = getattr(req, "max_tokens", None)
    prompt_toks = getattr(req, "num_prompt_tokens", None)
    computed = int(getattr(req, "num_computed_tokens", 0) or 0)
    if placeholders > 0 and isinstance(max_toks, int) and isinstance(prompt_toks, int):
        if computed + 2 - placeholders >= prompt_toks + max_toks:
            return True
    is_fin = getattr(req, "is_finished", None)
    return bool(callable(is_fin) and is_fin())


def _is_admissible_waiting_status(req: Any) -> bool:
    status = getattr(req, "status", None)
    if status is None:
        return True
    name = getattr(status, "name", None)
    if isinstance(name, str):
        return name in ("WAITING", "PREEMPTED")
    return str(status).endswith(("WAITING", "PREEMPTED"))


class DeepPromptPacer:
    """Per-scheduler backlog-aware `262k..1M` chunked-prefill & decode-interleave pacer."""

    def __init__(
        self,
        *,
        clock_fn: Any = None,
        scan_depth: int | None = None,
        backlog_budgets: int | None = None,
        deep_threshold: int | None = None,
        ultra_deep_threshold: int | None = None,
        deep_chunk_tier_tokens: int | None = None,
        ultra_deep_chunk_tier_tokens: int | None = None,
        stall_threshold_s: float | None = None,
        interleave_steps: int | None = None,
        yield_limit_s: float | None = None,
    ) -> None:
        self._clock = (lambda: time.monotonic()) if clock_fn is None else clock_fn
        self.waiting_scan = waiting_scan_depth() if scan_depth is None else max(1, int(scan_depth))
        self.backlog_budgets = (
            prefill_backlog_budgets()
            if backlog_budgets is None
            else max(1, int(backlog_budgets))
        )
        self.deep_threshold = (
            deep_context_threshold_tokens()
            if deep_threshold is None
            else max(DEEP_CONTEXT_CHUNK_GRID, int(deep_threshold))
        )
        self.ultra_deep_threshold = (
            ultra_deep_context_threshold_tokens()
            if ultra_deep_threshold is None
            else max(self.deep_threshold, int(ultra_deep_threshold))
        )
        self.deep_chunk_tier = (
            deep_context_chunk_tier()
            if deep_chunk_tier_tokens is None
            else max(256, int(deep_chunk_tier_tokens))
        )
        self.ultra_deep_chunk_tier = (
            ultra_deep_context_chunk_tier()
            if ultra_deep_chunk_tier_tokens is None
            else max(256, int(ultra_deep_chunk_tier_tokens))
        )
        self.stall_threshold_s = (
            prefill_stall_threshold_s()
            if stall_threshold_s is None
            else max(0.05, float(stall_threshold_s))
        )
        self.interleave_steps = (
            prefill_decode_interleave_steps()
            if interleave_steps is None
            else max(1, int(interleave_steps))
        )
        self.yield_limit_s = (
            prefill_yield_limit_s()
            if yield_limit_s is None
            else max(0.1, float(yield_limit_s))
        )

        self.yield_since: dict[str, float] = {}
        self.last_prefill_step_at: float | None = None
        self.last_prefill_step_est_s: float = 0.0
        self.last_prefill_output_id: int | None = None
        self.last_prefill_req_id: str | None = None
        self.stall_accum_s: float = 0.0
        self.decode_interleave_remaining: int = 0
        self._waiting_hits_memo: tuple[int | None, dict[str, int]] = (None, {})

    def _step_budget(self, scheduler: Any) -> int:
        sched_cfg = getattr(scheduler, "scheduler_config", None)
        max_sched = getattr(scheduler, "max_num_scheduled_tokens", None)
        if isinstance(max_sched, int) and max_sched > 0:
            return max_sched
        batched = int(getattr(sched_cfg, "max_num_batched_tokens", 2048) or 2048)
        return max(256, batched)

    def _base_long_prefill_threshold(self, scheduler: Any) -> int:
        sched_cfg = getattr(scheduler, "scheduler_config", None)
        configured = int(getattr(sched_cfg, "long_prefill_token_threshold", 0) or 0)
        if configured > 0:
            return configured
        return self._step_budget(scheduler)

    def waiting_computed_tokens(self, scheduler: Any, req: Any) -> int:
        """Return cached/computed prompt tokens for `req`, probed at most once per step."""
        computed = int(getattr(req, "num_computed_tokens", 0) or 0)
        if computed > 0:
            return computed
        manager = getattr(scheduler, "kv_cache_manager", None)
        if manager is None or getattr(manager, "boundary_checkpoints", None) is not None:
            return 0
        step = getattr(scheduler, "current_step", None)
        memo_step, memo = self._waiting_hits_memo
        if step is None or memo_step != step:
            memo = {}
            self._waiting_hits_memo = (step, memo)
        rid = getattr(req, "request_id", None)
        if isinstance(rid, str) and rid in memo:
            return memo[rid]
        hit = 0
        if hasattr(manager, "get_num_cached_tokens"):
            hit = int(manager.get_num_cached_tokens(req) or 0)
        elif hasattr(manager, "get_computed_blocks"):
            blocks_res = manager.get_computed_blocks(req)
            if isinstance(blocks_res, tuple) and len(blocks_res) >= 2:
                hit = int(blocks_res[1] or 0)
        if isinstance(rid, str):
            memo[rid] = hit
        return hit

    def iter_waiting_to_prefill(
        self, scheduler: Any, scan: int | None = None
    ) -> Iterator[Any]:
        """Yield up to `scan` (`64`) admissible waiting/preempted requests without stale outputs."""
        limit = self.waiting_scan if scan is None else max(1, int(scan))
        queues = itertools.chain(
            getattr(scheduler, "kv_holding_waiting", None) or (),
            getattr(scheduler, "skipped_waiting", None) or (),
            getattr(scheduler, "waiting", None) or (),
        )
        for req in itertools.islice(queues, limit):
            if not _is_admissible_waiting_status(req):
                continue
            if int(getattr(req, "num_stale_output_tokens", 0) or 0) > 0 and not bool(
                getattr(req, "drop_stale_output", False)
            ):
                continue
            yield req

    def prefill_pause_stride(
        self, scheduler: Any, active_request_id: str | None = None
    ) -> int:
        """Return `1`, `2`, or `4` by uncached prompt backlog waiting behind `active_request_id`."""
        limit = self.backlog_budgets * self._step_budget(scheduler)
        backlog = 0
        for other in self.iter_waiting_to_prefill(scheduler, scan=self.waiting_scan):
            if active_request_id is not None and getattr(other, "request_id", None) == active_request_id:
                continue
            num_toks = int(getattr(other, "num_tokens", 0) or 0)
            backlog += max(0, num_toks - self.waiting_computed_tokens(scheduler, other))
            if backlog > 2 * limit:
                return 4
        return 2 if backlog > limit else 1

    def deep_chunk_threshold(
        self,
        base_threshold: int,
        num_computed_tokens: int,
        num_runnable_decodes: int,
        *,
        prefill_segments_enabled: bool = False,
    ) -> int:
        """Context-aware prefill chunk cap (`base` -> `4096` @ `262k` -> `2048` @ `524k`)."""
        base = int(base_threshold)
        if (
            base <= DEEP_CONTEXT_CHUNK_GRID
            or num_runnable_decodes <= 0
            or prefill_segments_enabled
            or num_computed_tokens < self.deep_threshold
        ):
            return base
        if num_computed_tokens >= self.ultra_deep_threshold:
            return min(base, self.ultra_deep_chunk_tier)
        return min(base, self.deep_chunk_tier)

    def aligned_prefill_chunk(
        self,
        base_threshold: int,
        num_computed_tokens: int,
        num_new_tokens: int,
        num_runnable_decodes: int = 0,
        *,
        align_chunks: bool = True,
        prefill_segments_enabled: bool = False,
    ) -> int:
        """Chunk ending at the next multiple of `deep_chunk_threshold` (or prompt end)."""
        threshold = self.deep_chunk_threshold(
            base_threshold,
            num_computed_tokens,
            num_runnable_decodes,
            prefill_segments_enabled=prefill_segments_enabled,
        )
        if threshold <= 0:
            return int(num_new_tokens)
        if not align_chunks:
            return min(int(num_new_tokens), threshold)
        return min(int(num_new_tokens), threshold - (int(num_computed_tokens) % threshold))

    def prefill_finishes_in_chunk(
        self,
        scheduler: Any,
        num_computed_tokens: int,
        num_tokens: int,
        num_runnable_decodes: int = 0,
    ) -> bool:
        remaining = int(num_tokens) - int(num_computed_tokens)
        if remaining <= 0:
            return True
        base = self._base_long_prefill_threshold(scheduler)
        threshold = self.deep_chunk_threshold(
            base, num_computed_tokens, num_runnable_decodes
        )
        if threshold <= 0:
            return remaining <= self._step_budget(scheduler)
        return remaining <= min(threshold, self._step_budget(scheduler))

    def short_prefill_waiting(
        self,
        scheduler: Any,
        num_runnable_decodes: int = 0,
    ) -> bool:
        """Return True if any of the first `64` waiting requests finishes prefill in one chunk."""
        for req in self.iter_waiting_to_prefill(scheduler, scan=self.waiting_scan):
            num_toks = int(getattr(req, "num_tokens", 0) or 0)
            raw_comp = int(getattr(req, "num_computed_tokens", 0) or 0)
            if self.prefill_finishes_in_chunk(
                scheduler, raw_comp, num_toks, num_runnable_decodes
            ):
                return True
            cached_comp = self.waiting_computed_tokens(scheduler, req)
            if cached_comp > raw_comp and self.prefill_finishes_in_chunk(
                scheduler, cached_comp, num_toks, num_runnable_decodes
            ):
                return True
        return False

    def order_waiting_queue(self, scheduler: Any) -> bool:
        """Stably order the first `64` unstarted FCFS waiting prompts by solo finish time."""
        policy = getattr(scheduler, "policy", None)
        pol_val = getattr(policy, "value", policy)
        if pol_val not in (None, "fcfs", "FCFS"):
            return False
        if int(getattr(scheduler, "cache_aware_window", 0) or 0) > 0:
            return False
        waiting = getattr(scheduler, "waiting", None)
        if waiting is None or len(waiting) < 2:
            return False
        if not (
            (hasattr(waiting, "remove_requests") and hasattr(waiting, "prepend_request"))
            or isinstance(waiting, list)
        ):
            return False

        threshold = self._base_long_prefill_threshold(scheduler)
        head = list(itertools.islice(waiting, self.waiting_scan))

        def _is_unstarted_waiting(req: Any) -> bool:
            if int(getattr(req, "num_computed_tokens", 0) or 0) != 0:
                return False
            st = getattr(req, "status", None)
            if st is None:
                return True
            st_name = getattr(st, "name", None)
            if isinstance(st_name, str):
                return st_name == "WAITING"
            return str(st).endswith("WAITING")

        slots = [i for i, req in enumerate(head) if _is_unstarted_waiting(req)]
        if len(slots) < 2:
            return False

        def _finish_key(idx: int) -> float:
            req = head[idx]
            toks = int(getattr(req, "num_tokens", 0) or 0)
            if toks > threshold:
                toks = max(0, toks - self.waiting_computed_tokens(scheduler, req))
            arr = float(getattr(req, "arrival_time", 0.0) or 0.0)
            return arr + toks / SHORTEST_FIRST_TOKENS_PER_S

        ordered_slots = sorted(slots, key=_finish_key)
        if ordered_slots == slots:
            return False

        reordered = list(head)
        for dst_slot, src_slot in zip(slots, ordered_slots):
            reordered[dst_slot] = head[src_slot]

        if isinstance(waiting, list):
            waiting[: len(head)] = reordered
        else:
            waiting.remove_requests(head)
            for req in reversed(reordered):
                waiting.prepend_request(req)
        return True

    def estimate_prefill_step_s(
        self, chunk_tokens: int, computed_tokens_before: int
    ) -> float:
        if chunk_tokens <= 0:
            return 0.0
        q = float(chunk_tokens)
        avg_ctx = max(0.0, float(computed_tokens_before)) + 0.5 * q
        return (
            PREFILL_STEP_FIXED_S
            + PREFILL_STEP_MARGINAL_S_PER_TOK * q
            + PREFILL_STEP_ATTN_S_PER_TOK2 * q * avg_ctx
        )

    def _yield_expired(self, request_id: str, now: float) -> bool:
        since = self.yield_since.get(request_id)
        return since is not None and (now - since) >= self.yield_limit_s

    def begin_step(self, scheduler: Any) -> dict[str, Any]:
        """Prepare deep-prompt chunk cap, 64-deep waiting order, and decode interleave state."""
        running = getattr(scheduler, "running", None) or ()
        num_runnable_decodes = sum(
            1
            for r in running
            if not bool(getattr(r, "is_prefill_chunk", False))
            and not _request_needs_no_more_steps(r)
        )
        running_prefills = [
            r
            for r in running
            if bool(getattr(r, "is_prefill_chunk", False))
            and not _request_needs_no_more_steps(r)
        ]
        now = float(self._clock())

        if self.last_prefill_step_at is not None:
            wall_dt = max(0.0, now - self.last_prefill_step_at)
            async_sched = bool(
                getattr(
                    getattr(scheduler, "scheduler_config", None),
                    "async_scheduling",
                    False,
                )
            )
            in_flight = async_sched and self.last_prefill_output_id is not None
            step_stall_s = (
                wall_dt
                if (not in_flight and wall_dt >= PREFILL_WALL_CLOCK_MIN_S)
                else max(wall_dt, self.last_prefill_step_est_s)
            )
            self.stall_accum_s += step_stall_s
            active_id = self.last_prefill_req_id or (
                getattr(running_prefills[0], "request_id", None)
                if running_prefills
                else None
            )
            stride = self.prefill_pause_stride(scheduler, active_id)
            effective_stall_limit = self.stall_threshold_s * float(stride)
            self.last_prefill_step_at = None
            self.last_prefill_step_est_s = 0.0
            self.last_prefill_output_id = None
            if self.stall_accum_s >= effective_stall_limit:
                self.decode_interleave_remaining = self.interleave_steps
                self.stall_accum_s = 0.0

        inflight_set = getattr(scheduler, "_inflight_prefills", None) or ()
        has_inflight_prefill = bool(inflight_set) or bool(running_prefills)
        if num_runnable_decodes <= 0 or not has_inflight_prefill:
            self.decode_interleave_remaining = 0
            self.stall_accum_s = 0.0
            self.last_prefill_output_id = None

        interleave_decode_due = (
            num_runnable_decodes > 0
            and has_inflight_prefill
            and self.decode_interleave_remaining > 0
        )

        pause_state = getattr(scheduler, "_pause_state", None)
        unpaused = getattr(pause_state, "name", "UNPAUSED") == "UNPAUSED"
        streaming_wait = int(
            getattr(scheduler, "num_waiting_for_streaming_input", 0) or 0
        )
        max_running = int(getattr(scheduler, "max_num_running_reqs", 24) or 24)
        admission_open = unpaused and (len(running) + streaming_wait < max_running)

        if admission_open:
            self.order_waiting_queue(scheduler)

        has_waiting = bool(
            getattr(scheduler, "waiting", None)
            or getattr(scheduler, "skipped_waiting", None)
        )
        short_waiting = (
            admission_open
            and has_waiting
            and self.short_prefill_waiting(scheduler, num_runnable_decodes)
        )

        # Compute context-aware chunk threshold for this step:
        base_thresh = self._base_long_prefill_threshold(scheduler)
        deepest_computed = 0
        if running_prefills:
            deepest_computed = max(
                int(getattr(r, "num_computed_tokens", 0) or 0)
                for r in running_prefills
            )
        elif has_waiting:
            first_w = next(self.iter_waiting_to_prefill(scheduler, scan=1), None)
            if first_w is not None:
                deepest_computed = self.waiting_computed_tokens(scheduler, first_w)

        effective_thresh = self.deep_chunk_threshold(
            base_thresh, deepest_computed, num_runnable_decodes
        )

        # Determine which running multi-chunk prefills yield for this single step:
        yielding_reqs: list[Any] = []
        if interleave_decode_due:
            yielding_reqs = list(running_prefills)
        elif short_waiting and running_prefills:
            for r in running_prefills:
                rid = getattr(r, "request_id", "")
                rem_comp = int(getattr(r, "num_computed_tokens", 0) or 0)
                tot_toks = int(getattr(r, "num_tokens", 0) or 0)
                if not self.prefill_finishes_in_chunk(
                    scheduler, rem_comp, tot_toks, num_runnable_decodes
                ) and not self._yield_expired(rid, now):
                    self.yield_since.setdefault(rid, now)
                    yielding_reqs.append(r)

        return {
            "now": now,
            "num_runnable_decodes": num_runnable_decodes,
            "interleave_decode_due": interleave_decode_due,
            "short_waiting": short_waiting,
            "effective_long_prefill_threshold": effective_thresh,
            "yielding_running_prefills": yielding_reqs,
        }

    def after_schedule(self, scheduler: Any, scheduler_output: Any) -> None:
        """Observe scheduled prefill vs pure-decode step to advance stall/interleave counters."""
        num_sched = getattr(scheduler_output, "num_scheduled_tokens", None) or {}
        requests_map = getattr(scheduler, "requests", None) or {}
        scheduled_prefill_tokens = 0
        max_prefill_computed_before = 0
        has_continuing_prefill_chunk = False
        has_scheduled_decode = False
        continuing_req_id: str | None = None

        for req_id, num_toks in num_sched.items():
            req = requests_map.get(req_id) if isinstance(requests_map, dict) else None
            if req is None:
                continue
            self.yield_since.pop(req_id, None)
            toks = int(num_toks)
            comp_now = int(getattr(req, "num_computed_tokens", 0) or 0)
            prompt_toks = int(
                getattr(req, "num_prompt_tokens", getattr(req, "num_tokens", 0)) or 0
            )
            # Note: `_update_after_schedule` advances `req.num_computed_tokens += toks`!
            prev_computed = comp_now - toks
            if prev_computed >= prompt_toks:
                has_scheduled_decode = True
            else:
                scheduled_prefill_tokens += toks
                if prev_computed > max_prefill_computed_before:
                    max_prefill_computed_before = prev_computed
                if bool(getattr(req, "is_prefill_chunk", False)):
                    has_continuing_prefill_chunk = True
                    continuing_req_id = req_id

        running = getattr(scheduler, "running", None) or ()
        any_decode_waiting_in_running = any(
            not bool(getattr(r, "is_prefill_chunk", False))
            and not _request_needs_no_more_steps(r)
            for r in running
        )

        if has_continuing_prefill_chunk and (
            has_scheduled_decode or any_decode_waiting_in_running
        ):
            self.last_prefill_step_at = float(self._clock())
            self.last_prefill_step_est_s = self.estimate_prefill_step_s(
                scheduled_prefill_tokens, max_prefill_computed_before
            )
            self.last_prefill_output_id = id(scheduler_output)
            self.last_prefill_req_id = continuing_req_id
        elif has_scheduled_decode and not has_continuing_prefill_chunk:
            if self.decode_interleave_remaining > 0:
                self.decode_interleave_remaining -= 1

    def on_output(self, scheduler_output: Any) -> None:
        if (
            self.last_prefill_output_id is not None
            and self.last_prefill_output_id == id(scheduler_output)
        ):
            self.last_prefill_output_id = None

    def forget(self, request_id: str) -> None:
        self.yield_since.pop(request_id, None)
        if self.last_prefill_req_id == request_id:
            self.last_prefill_req_id = None


_SCHEDULER_PACING_HOOK_INSTALLED = False


def install_deep_prompt_pacing_hook() -> bool:
    """Hook vLLM V1 `Scheduler` for `262k..1M` deep-prompt chunk sizing & backlog-aware decode pacing."""
    global _SCHEDULER_PACING_HOOK_INSTALLED
    if _SCHEDULER_PACING_HOOK_INSTALLED:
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
        or getattr(orig_init, "_spark_nemochonk_pacing_hook", False)
    ):
        return False

    def wrapped_init(self: Any, *args: Any, **kwargs: Any) -> None:
        orig_init(self, *args, **kwargs)
        self._nemochonk_pacer = (
            DeepPromptPacer() if is_deep_prompt_pacing_enabled() else None
        )

    def wrapped_schedule(
        self: Any, throttle_prefills: bool = False, *args: Any, **kwargs: Any
    ) -> Any:
        pacer: DeepPromptPacer | None = getattr(self, "_nemochonk_pacer", None)
        if pacer is None or not is_deep_prompt_pacing_enabled():
            return orig_schedule(self, throttle_prefills, *args, **kwargs)

        plan = pacer.begin_step(self)
        sched_cfg = getattr(self, "scheduler_config", None)
        had_orig_thresh = hasattr(sched_cfg, "long_prefill_token_threshold")
        orig_thresh = getattr(sched_cfg, "long_prefill_token_threshold", 0)
        had_cap_bound = hasattr(self, "prefill_capacity_bound")
        orig_cap_bound = getattr(self, "prefill_capacity_bound", False)

        saved_eligible: list[tuple[Any, bool, int]] = []
        step_after_inc = int(getattr(self, "current_step", 0) or 0) + 1
        for req in plan["yielding_running_prefills"]:
            had_attr = hasattr(req, "next_decode_eligible_step")
            prev_val = int(getattr(req, "next_decode_eligible_step", 0) or 0)
            saved_eligible.append((req, had_attr, prev_val))
            req.next_decode_eligible_step = step_after_inc + 1

        eff_throttle = bool(throttle_prefills) or bool(plan["interleave_decode_due"])
        try:
            if sched_cfg is not None and int(plan["effective_long_prefill_threshold"]) > 0:
                sched_cfg.long_prefill_token_threshold = int(
                    plan["effective_long_prefill_threshold"]
                )
            if plan["interleave_decode_due"]:
                self.prefill_capacity_bound = False
            return orig_schedule(self, eff_throttle, *args, **kwargs)
        finally:
            if sched_cfg is not None:
                if had_orig_thresh:
                    sched_cfg.long_prefill_token_threshold = orig_thresh
                elif hasattr(sched_cfg, "long_prefill_token_threshold"):
                    delattr(sched_cfg, "long_prefill_token_threshold")
            if plan["interleave_decode_due"] and had_cap_bound:
                self.prefill_capacity_bound = orig_cap_bound
            for req, had_attr, prev_val in saved_eligible:
                if had_attr:
                    req.next_decode_eligible_step = prev_val
                elif hasattr(req, "next_decode_eligible_step"):
                    delattr(req, "next_decode_eligible_step")

    def wrapped_update_after_schedule(
        self: Any, scheduler_output: Any, *args: Any, **kwargs: Any
    ) -> Any:
        res = orig_after_sched(self, scheduler_output, *args, **kwargs)
        pacer: DeepPromptPacer | None = getattr(self, "_nemochonk_pacer", None)
        if pacer is not None and is_deep_prompt_pacing_enabled():
            pacer.after_schedule(self, scheduler_output)
        return res

    def wrapped_update_from_output(
        self: Any,
        scheduler_output: Any,
        model_runner_output: Any,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        pacer: DeepPromptPacer | None = getattr(self, "_nemochonk_pacer", None)
        if pacer is not None:
            pacer.on_output(scheduler_output)
        return orig_update(self, scheduler_output, model_runner_output, *args, **kwargs)

    wrapped_init._spark_nemochonk_pacing_hook = True  # type: ignore[attr-defined]
    wrapped_schedule._spark_nemochonk_pacing_hook = True  # type: ignore[attr-defined]
    wrapped_update_after_schedule._spark_nemochonk_pacing_hook = True  # type: ignore[attr-defined]
    wrapped_update_from_output._spark_nemochonk_pacing_hook = True  # type: ignore[attr-defined]

    sched_cls.__init__ = wrapped_init
    sched_cls.schedule = wrapped_schedule
    sched_cls._update_after_schedule = wrapped_update_after_schedule
    sched_cls.update_from_output = wrapped_update_from_output

    orig_free = getattr(sched_cls, "_free_request", None)
    if callable(orig_free) and not getattr(orig_free, "_spark_nemochonk_pacing_hook", False):

        def wrapped_free_request(self: Any, request: Any, *args: Any, **kwargs: Any) -> Any:
            pacer: DeepPromptPacer | None = getattr(self, "_nemochonk_pacer", None)
            rid = getattr(request, "request_id", None)
            if pacer is not None and isinstance(rid, str):
                pacer.forget(rid)
            return orig_free(self, request, *args, **kwargs)

        wrapped_free_request._spark_nemochonk_pacing_hook = True  # type: ignore[attr-defined]
        sched_cls._free_request = wrapped_free_request

    _SCHEDULER_PACING_HOOK_INSTALLED = True
    return True


__all__ = [
    "DEEP_CONTEXT_CHUNK_GRID",
    "DEEP_CONTEXT_CHUNK_TIER",
    "DEEP_CONTEXT_THRESHOLD_TOKENS",
    "DeepPromptPacer",
    "PREFILL_BACKLOG_BUDGETS_DEFAULT",
    "PREFILL_DECODE_INTERLEAVE_STEPS_DEFAULT",
    "PREFILL_DECODE_STALL_THRESHOLD_S_DEFAULT",
    "PREFILL_YIELD_LIMIT_S_DEFAULT",
    "ULTRA_DEEP_CONTEXT_CHUNK_TIER",
    "ULTRA_DEEP_CONTEXT_THRESHOLD_TOKENS",
    "WAITING_SCAN_DEFAULT",
    "deep_context_chunk_tier",
    "deep_context_threshold_tokens",
    "filter_pause_boundaries",
    "install_deep_prompt_pacing_hook",
    "is_deep_prompt_pacing_enabled",
    "prefill_backlog_budgets",
    "prefill_decode_interleave_steps",
    "prefill_stall_threshold_s",
    "prefill_yield_limit_s",
    "ultra_deep_context_chunk_tier",
    "ultra_deep_context_threshold_tokens",
    "waiting_scan_depth",
]
