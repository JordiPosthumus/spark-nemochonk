# SPDX-License-Identifier: Apache-2.0
"""0-ULP Exact `CERT=2` Outward-Rounded 128-Col Group INT8 Screened `lm_head` (`M = 1..64` + Coupled Gumbel-Max) + Free-BF16 Driver.

Attribution & Lineage:
- Modeled on and adapted from **Christopher Owen's** `M = 1..64` `CERT=2` certified
  two-pass vocabulary screening and Coupled Gumbel-Max Philox4x32-10 sampling in
  `christopherowen/spark-ds41f`:
  * `packages/spark_ds41/spark_ds41/tilelang/vocab.py` (`408d19a23`, `32151eb3c`,
    `03e2d903d`)
  * `packages/spark_ds41/spark_ds41/sampling/tilelang_sampling.py` (`408d19a23`)
  * `experiments/2026-12-22-sampled-head-screen-rows/README.md` (`aec4f0959`)

Implements:
1. Lazy post-drafter packing of untied `lm_head` into `BF12+CSR` (`0-ULP` lossless)
   plus `CERT=2` outward-rounded 128-column group INT8 screening tables (`M = 1..64`:
   persistent SIMT `128-bit int4` `4x __dp4a` for `M <= 4`, and AoT SM121 Tensor-Core
   `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` for `5 <= M <= 64`),
   followed by freeing the duplicate `0.92 GiB/rank` BF16 `lm_head.weight` tensor
   into a 2-D `(0, K)` placeholder parameter.
2. `GPUModelRunner.sample` eager sampling-context propagation (`ContextVar`) so
   `LogitsProcessor._get_logits` knows when every request in the step uses greedy
   (`temperature == 0`), `min_p > 0` (`temperature > 0, min_p > 0`), or non-speculative
   Philox4x32-10 Coupled Gumbel-Max (`temperature > 0, min_p == 0`) without
   logprobs, penalties, logit_bias, bad_words, or grammar masks.
3. Exact survivor-only `BF12+CSR` refinement and compact `(int32 id, float32 logit)`
   TP `all_gather` (sized dynamically inside SparkNet's one-shot RDMA budget across
   `M = 1..64` instead of `4.2–67.1 MiB` full-vocab `all_gather`), with rank-symmetric
   full-vocab `BF12+CSR` fallback whenever any rank exceeds `max_survivors`.
4. A bit-accurate IEEE-754 outward-rounded PyTorch/NumPy CPU reference engine
   (including Philox4x32-10 Coupled Gumbel-Max) for offline mathematical proof
   testing on macOS / non-CUDA hosts.
"""

from __future__ import annotations

from collections.abc import Sequence
import contextlib
import contextvars
import ctypes
from dataclasses import dataclass
import logging
import math
import os
from typing import Any

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover - controller hosts without PyTorch
    torch = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

GROUP_K = 128
MIN_SCALE_F32 = float(np.uint32(0x04800000).view(np.float32))  # exact 2^-118
SUBNORM_SLACK_F32 = float(np.uint32(0x00800000).view(np.float32))  # FLT_MIN = 2^-126


@dataclass(frozen=True)
class Cert2SamplingContext:
    """Active step sampling metadata captured eagerly in `GPUModelRunner.sample`."""

    expanded_idx_mapping: Any
    temperature_gpu: Any
    min_p_gpu: Any
    num_logit_rows: int
    seeds_gpu: Any = None
    pos_gpu: Any = None
    is_draft: bool = False


_ACTIVE_CERT2_CTX: contextvars.ContextVar[Cert2SamplingContext | None] = (
    contextvars.ContextVar("spark_nemochonk_cert2_ctx", default=None)
)
_IN_RUNNER_SAMPLE: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "spark_nemochonk_in_runner_sample", default=False
)


def is_cert2_lmhead_enabled() -> bool:
    return os.environ.get("VLLM_NEMOCHONK_LM_HEAD_CERT2", "1") == "1"


def is_mtp_shared_cert2_enabled() -> bool:
    return os.environ.get("VLLM_NEMOCHONK_MTP_SHARED_CERT2", "1") == "1"


def is_free_bf16_lmhead_enabled() -> bool:
    return os.environ.get("VLLM_NEMOCHONK_FREE_BF16_LM_HEAD", "1") == "1"


def cert2_max_rows() -> int:
    return int(os.environ.get("VLLM_NEMOCHONK_CERT2_MAX_M", "64"))


def cert2_survivor_cap() -> int:
    return int(os.environ.get("VLLM_NEMOCHONK_CERT2_MAX_SURVIVORS", "1024"))


def is_cert2_coupled_gumbel_enabled() -> bool:
    return os.environ.get("VLLM_NEMOCHONK_CERT2_COUPLED_GUMBEL", "1") == "1"


def is_cert2_sparse_reset_enabled() -> bool:
    return os.environ.get("VLLM_NEMOCHONK_CERT2_SPARSE_RESET", "1") == "1"


def cert2_allgather_max_bytes() -> int:
    return int(os.environ.get("SPARKNET_ROCE_ALLGATHER_MAX_BYTES", str(2 << 20)))


def cert2_effective_survivor_cap(m: int, tp_size: int = 1) -> int:
    """Effective per-row survivor cap fitting `[tp_size, 1 + m + m * s_cap]` int64 inside SparkNet RDMA."""
    raw_cap = max(1, cert2_survivor_cap())
    if tp_size <= 1 or m <= 0:
        return raw_cap
    budget_bytes = cert2_allgather_max_bytes()
    if budget_bytes <= 0:
        return raw_cap
    usable_bytes = max(1024, budget_bytes - 4096)
    max_words_per_rank = usable_bytes // (8 * tp_size)
    if max_words_per_rank <= 1 + m:
        return min(raw_cap, 32)
    rdma_cap = (max_words_per_rank - 1 - m) // m
    if rdma_cap >= raw_cap:
        return raw_cap
    aligned = max(32, (rdma_cap // 32) * 32)
    return min(raw_cap, aligned)


def cert2_lib_path() -> str:
    return os.environ.get(
        "VLLM_NEMOCHONK_CERT2_LIB", "/opt/spark-nemochonk/libcert2_lmhead.so"
    )


_CERT2_LIB: ctypes.CDLL | None = None
_CERT2_LIB_LOADED = False


def load_cert2_lib() -> ctypes.CDLL | None:
    """Load `/opt/spark-nemochonk/libcert2_lmhead.so` once if available."""
    global _CERT2_LIB, _CERT2_LIB_LOADED
    if _CERT2_LIB_LOADED:
        return _CERT2_LIB
    _CERT2_LIB_LOADED = True
    path = cert2_lib_path()
    if not os.path.exists(path):
        return None
    try:
        lib = ctypes.CDLL(path)
        lib.cert2_abi_version.argtypes = []
        lib.cert2_abi_version.restype = ctypes.c_int
        if lib.cert2_abi_version() != 2:
            logger.warning("Unexpected libcert2_lmhead ABI version in %s", path)
            return None

        vp = ctypes.c_void_p
        ci = ctypes.c_int
        cu32 = ctypes.c_uint32

        lib.cert2_pack_weights.argtypes = [vp, ci, ci, vp, vp, vp, vp, vp]
        lib.cert2_pack_weights.restype = ci

        lib.cert2_quant_act_and_screen.argtypes = [
            vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, vp
        ]
        lib.cert2_quant_act_and_screen.restype = ci

        lib.cert2_compact_and_eval_bf12.argtypes = [
            vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
            cu32, cu32, cu32, cu32, vp, ci, ci, ci, ci, ci, ci, ci, vp,
        ]
        lib.cert2_compact_and_eval_bf12.restype = ci

        lib.cert2_scatter_survivors.argtypes = [vp, vp, ci, ci, ci, ci, vp]
        lib.cert2_scatter_survivors.restype = ci

        lib.cert2_scatter_survivors_checked.argtypes = [vp, vp, vp, ci, ci, ci, ci, vp]
        lib.cert2_scatter_survivors_checked.restype = ci

        lib.cert2_packet_argmax.argtypes = [vp, vp, vp, vp, ci, ci, ci, ci, vp]
        lib.cert2_packet_argmax.restype = ci

        if hasattr(lib, "cert2_quant_act_and_screen_ex"):
            lib.cert2_quant_act_and_screen_ex.argtypes = [
                vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
                vp, vp, vp, vp, vp, vp, vp, vp,
                ci, ci, ci, ci, ci, ci, vp,
            ]
            lib.cert2_quant_act_and_screen_ex.restype = ci

        if hasattr(lib, "cert2_compact_and_eval_bf12_ex"):
            lib.cert2_compact_and_eval_bf12_ex.argtypes = [
                vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
                cu32, cu32, cu32, cu32, vp, ci, ci, ci, ci, ci, ci, ci, vp,
            ]
            lib.cert2_compact_and_eval_bf12_ex.restype = ci

        if hasattr(lib, "cert2_reset_survivors"):
            lib.cert2_reset_survivors.argtypes = [vp, vp, ci, ci, ci, ci, vp]
            lib.cert2_reset_survivors.restype = ci

        _CERT2_LIB = lib
        return lib
    except OSError as exc:
        logger.warning("Could not load %s: %s", path, exc)
        return None


@dataclass
class Cert2PackedHead:
    """Outward-rounded 128-col group INT8 screening table + reusable workspace."""

    q_w: Any  # int8 [N, K]
    s_w: Any  # float32 [N, G]
    rw_err: Any  # float32 [N, G]
    rw_hat_norm: Any  # float32 [N, G]
    n: int
    k: int
    g: int
    # Lazily grown device workspace for M <= cert2_max_rows():
    ws_m_cap: int = 0
    ws_s_cap: int = 0
    q_x: Any = None
    s_x: Any = None
    norm_x: Any = None
    norm_err_x: Any = None
    ub_buf: Any = None
    local_lb_max: Any = None
    row_mode_buf: Any = None
    row_temp_buf: Any = None
    row_word_seed_buf: Any = None
    survivor_rows: Any = None
    packet_buf: Any = None
    argmax_buf: Any = None
    max_logit_buf: Any = None
    overflow_gpu: Any = None
    overflow_cpu: Any = None
    overflow_event: Any = None
    greedy_idx_gpu: Any = None
    greedy_temp_gpu: Any = None
    greedy_minp_gpu: Any = None
    # Double-buffered persistent `[max_m, org_vocab_size]` FP32 `-inf` logits pool
    # (`-235 MB/step` DRAM RW at `c=16` via `cert2_reset_survivors` `<= 12 KiB` reset):
    logits_pool_m_cap: int = 0
    logits_pool_vocab_size: int = 0
    logits_slots: Any = None
    logits_slot_cursor: int = 0
    logits_slot_dirty: Any = None
    logits_slot_prev_pkt: Any = None
    logits_slot_prev_tp: Any = None
    logits_slot_prev_m: Any = None
    logits_slot_prev_scap: Any = None
    logits_slot_tp1_pkt: Any = None
    logits_slot_stream_id: Any = None
    logits_slot_event: Any = None

    def ensure_workspace(self, m: int, s_cap: int, device: Any) -> None:
        need_m = max(int(m), self.ws_m_cap)
        need_s = max(int(s_cap), self.ws_s_cap)
        pkt_words = 1 + m + m * s_cap
        if (
            self.q_x is not None
            and self.ws_m_cap >= m
            and self.ws_s_cap >= s_cap
            and self.row_mode_buf is not None
            and self.survivor_rows is not None
            and int(self.survivor_rows.shape[0]) >= m * s_cap
            and self.packet_buf is not None
            and int(self.packet_buf.numel()) >= pkt_words
            and self.argmax_buf is not None
            and self.overflow_gpu is not None
        ):
            return
        cap = max(need_m, 64 if need_m > 16 else 16)
        self.q_x = torch.empty((cap, self.k), dtype=torch.int8, device=device)
        self.s_x = torch.empty((cap, self.g), dtype=torch.float32, device=device)
        self.norm_x = torch.empty((cap, self.g), dtype=torch.float32, device=device)
        self.norm_err_x = torch.empty((cap, self.g), dtype=torch.float32, device=device)
        self.ub_buf = torch.empty((cap, self.n), dtype=torch.float32, device=device)
        self.local_lb_max = torch.empty((cap,), dtype=torch.float32, device=device)
        self.row_mode_buf = torch.zeros((cap,), dtype=torch.int32, device=device)
        self.row_temp_buf = torch.zeros((cap,), dtype=torch.float32, device=device)
        self.row_word_seed_buf = torch.zeros((cap,), dtype=torch.int32, device=device)
        self.survivor_rows = torch.empty(
            (cap * need_s,), dtype=torch.int32, device=device
        )
        self.packet_buf = torch.empty(
            (1, 1 + cap + cap * need_s), dtype=torch.int64, device=device
        )
        self.argmax_buf = torch.empty((cap,), dtype=torch.int64, device=device)
        self.max_logit_buf = torch.empty((cap,), dtype=torch.float32, device=device)
        self.overflow_gpu = torch.empty((1,), dtype=torch.int32, device=device)
        self.overflow_cpu = torch.empty((1,), dtype=torch.int32, pin_memory=True)
        self.overflow_event = torch.cuda.Event(enable_timing=False)
        self.greedy_idx_gpu = torch.zeros((cap,), dtype=torch.int64, device=device)
        self.greedy_temp_gpu = torch.zeros((1,), dtype=torch.float32, device=device)
        self.greedy_minp_gpu = torch.zeros((1,), dtype=torch.float32, device=device)
        self.ws_m_cap = cap
        self.ws_s_cap = need_s

    def ensure_persistent_logits_pool(
        self,
        m: int,
        org_vocab_size: int,
        s_cap: int,
        device: Any,
        *,
        need_tp1_pkt_swap: bool = False,
    ) -> None:
        need_cap = max(int(m), self.logits_pool_m_cap, 64 if int(m) > 16 else 16)
        if (
            self.logits_slots is None
            or self.logits_pool_m_cap < int(m)
            or self.logits_pool_vocab_size != int(org_vocab_size)
            or self.logits_slots[0].device != device
        ):
            self.logits_slots = [
                torch.full(
                    (need_cap, int(org_vocab_size)),
                    -float("inf"),
                    dtype=torch.float32,
                    device=device,
                ),
                torch.full(
                    (need_cap, int(org_vocab_size)),
                    -float("inf"),
                    dtype=torch.float32,
                    device=device,
                ),
            ]
            self.logits_pool_m_cap = need_cap
            self.logits_pool_vocab_size = int(org_vocab_size)
            self.logits_slot_cursor = 0
            self.logits_slot_dirty = [False, False]
            self.logits_slot_prev_pkt = [None, None]
            self.logits_slot_prev_tp = [0, 0]
            self.logits_slot_prev_m = [0, 0]
            self.logits_slot_prev_scap = [0, 0]
            self.logits_slot_stream_id = [None, None]
            self.logits_slot_event = [
                torch.cuda.Event(enable_timing=False)
                if getattr(device, "type", "") == "cuda"
                else None,
                torch.cuda.Event(enable_timing=False)
                if getattr(device, "type", "") == "cuda"
                else None,
            ]
        if need_tp1_pkt_swap:
            max_m = max(need_cap, self.ws_m_cap)
            max_s = max(int(s_cap), self.ws_s_cap)
            pkt_words = 1 + max_m + max_m * max_s
            if (
                self.logits_slot_tp1_pkt is None
                or self.logits_slot_tp1_pkt[0].device != device
                or int(self.logits_slot_tp1_pkt[0].numel()) < pkt_words
            ):
                self.logits_slot_tp1_pkt = [
                    torch.empty((1, pkt_words), dtype=torch.int64, device=device),
                    torch.empty((1, pkt_words), dtype=torch.int64, device=device),
                ]

    def scatter_survivors_persistent(
        self,
        *,
        lib: Any,
        gathered_pkt: Any,
        tp_size: int,
        m: int,
        org_vocab_size: int,
        s_cap: int,
        is_draft: bool,
        device: Any,
        stream_ptr: int = 0,
        swap_tp1_packet_buf: bool = False,
    ) -> Any | None:
        """Reset previous slot survivors (`<= 12 KiB`) and scatter current `gathered_pkt` (`0-ULP`)."""
        do_tp1_swap = bool(
            swap_tp1_packet_buf and int(tp_size) == 1 and self.packet_buf is not None
        )
        self.ensure_persistent_logits_pool(
            m,
            org_vocab_size,
            s_cap,
            device,
            need_tp1_pkt_swap=do_tp1_swap,
        )
        slot = int(self.logits_slot_cursor)
        self.logits_slot_cursor = 1 - slot
        slot_buf = self.logits_slots[slot]

        cur_stream = (
            torch.cuda.current_stream(device)
            if getattr(device, "type", "") == "cuda"
            else None
        )
        cur_stream_id = int(cur_stream.cuda_stream) if cur_stream is not None else 0
        st = ctypes.c_void_p(int(stream_ptr) if int(stream_ptr) != 0 else cur_stream_id)

        prev_stream_id = self.logits_slot_stream_id[slot]
        prev_ev = self.logits_slot_event[slot]
        if (
            cur_stream is not None
            and prev_ev is not None
            and prev_stream_id is not None
            and prev_stream_id != cur_stream_id
        ):
            cur_stream.wait_event(prev_ev)

        if self.logits_slot_dirty[slot]:
            prev_pkt = self.logits_slot_prev_pkt[slot]
            err = int(
                lib.cert2_reset_survivors(
                    ctypes.c_void_p(prev_pkt.data_ptr()),
                    ctypes.c_void_p(slot_buf.data_ptr()),
                    int(self.logits_slot_prev_tp[slot]),
                    int(self.logits_slot_prev_m[slot]),
                    int(org_vocab_size),
                    int(self.logits_slot_prev_scap[slot]),
                    st,
                )
            )
            if err != 0:
                raise RuntimeError(
                    f"cert2_reset_survivors failed with CUDA error {err}"
                )
            self.logits_slot_dirty[slot] = False
            self.logits_slot_prev_pkt[slot] = None

        gathered_c = gathered_pkt.contiguous()
        logits_view = slot_buf[: int(m)]

        if is_draft:
            err = int(
                lib.cert2_scatter_survivors(
                    ctypes.c_void_p(gathered_c.data_ptr()),
                    ctypes.c_void_p(logits_view.data_ptr()),
                    int(tp_size),
                    int(m),
                    int(org_vocab_size),
                    int(s_cap),
                    st,
                )
            )
            if err != 0:
                raise RuntimeError(
                    f"cert2_scatter_survivors failed with CUDA error {err}"
                )
        else:
            if self.overflow_gpu is None or self.overflow_gpu.device != device:
                self.overflow_gpu = torch.zeros((1,), dtype=torch.int32, device=device)
            err = int(
                lib.cert2_scatter_survivors_checked(
                    ctypes.c_void_p(gathered_c.data_ptr()),
                    ctypes.c_void_p(logits_view.data_ptr()),
                    ctypes.c_void_p(self.overflow_gpu.data_ptr()),
                    int(tp_size),
                    int(m),
                    int(org_vocab_size),
                    int(s_cap),
                    st,
                )
            )
            if err != 0:
                raise RuntimeError(
                    f"cert2_scatter_survivors_checked failed with CUDA error {err}"
                )
            if cur_stream is not None and self.overflow_event is not None:
                self.overflow_cpu.copy_(self.overflow_gpu, non_blocking=True)
                self.overflow_event.record(cur_stream)
                self.overflow_event.synchronize()
                ovf = int(self.overflow_cpu[0])
            else:
                ovf = int(self.overflow_gpu[0])
            if ovf != 0:
                # Every CTA exited before writing any float (`slot_buf` remains 100% `-inf`).
                return None

        if do_tp1_swap:
            kept_pkt = gathered_c
            spare = self.logits_slot_tp1_pkt[slot]
            self.logits_slot_tp1_pkt[slot] = self.packet_buf
            self.packet_buf = spare
        elif int(tp_size) == 1 and self.packet_buf is not None and (
            int(gathered_c.data_ptr()) == int(self.packet_buf.data_ptr())
        ):
            kept_pkt = gathered_c.clone()
        else:
            kept_pkt = gathered_c

        self.logits_slot_dirty[slot] = True
        self.logits_slot_prev_pkt[slot] = kept_pkt
        self.logits_slot_prev_tp[slot] = int(tp_size)
        self.logits_slot_prev_m[slot] = int(m)
        self.logits_slot_prev_scap[slot] = int(s_cap)
        if cur_stream is not None and prev_ev is not None:
            prev_ev.record(cur_stream)
            self.logits_slot_stream_id[slot] = cur_stream_id
        return logits_view


def pack_cert2_head_cuda(weight_bf16: Any) -> Cert2PackedHead | None:
    """Pack a contiguous CUDA `[N, K]` BF16 `lm_head` shard into a `Cert2PackedHead`."""
    if not is_cert2_lmhead_enabled():
        return None
    lib = load_cert2_lib()
    if lib is None or torch is None or not weight_bf16.is_cuda:
        return None
    n, k = int(weight_bf16.shape[0]), int(weight_bf16.shape[1])
    if k % GROUP_K != 0 or (k // GROUP_K) > 64:
        return None
    g = k // GROUP_K
    dev = weight_bf16.device
    w_c = weight_bf16.detach().contiguous()
    q_w = torch.empty((n, k), dtype=torch.int8, device=dev)
    s_w = torch.empty((n, g), dtype=torch.float32, device=dev)
    rw_err = torch.empty((n, g), dtype=torch.float32, device=dev)
    rw_hat_norm = torch.empty((n, g), dtype=torch.float32, device=dev)

    st = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
    err = lib.cert2_pack_weights(
        ctypes.c_void_p(w_c.data_ptr()),
        n,
        k,
        ctypes.c_void_p(q_w.data_ptr()),
        ctypes.c_void_p(s_w.data_ptr()),
        ctypes.c_void_p(rw_err.data_ptr()),
        ctypes.c_void_p(rw_hat_norm.data_ptr()),
        st,
    )
    if err != 0:
        logger.warning("cert2_pack_weights failed with CUDA error %d; disabling CERT=2.", err)
        return None
    return Cert2PackedHead(
        q_w=q_w,
        s_w=s_w,
        rw_err=rw_err,
        rw_hat_norm=rw_hat_norm,
        n=n,
        k=k,
        g=g,
    )


def maybe_free_untied_lm_head_weight(lm_head: Any, n: int, k: int) -> bool:
    """Free duplicate BF16 `lm_head.weight` (`0.92 GiB/rank`) when embeddings are untied."""
    if not is_free_bf16_lmhead_enabled() or torch is None:
        return False
    weight = getattr(lm_head, "weight", None)
    if not isinstance(weight, torch.Tensor) or weight.numel() == 0:
        return False
    with contextlib.suppress(Exception):
        from vllm.config import get_current_vllm_config_or_none

        vcfg = get_current_vllm_config_or_none()
        mcfg = getattr(vcfg, "model_config", None) if vcfg is not None else None
        tcfg = getattr(mcfg, "hf_text_config", None) if mcfg is not None else None
        if bool(getattr(tcfg, "tie_word_embeddings", False)):
            return False

    dev = weight.device
    lm_head._bf12_orig_shape = (int(n), int(k))
    empty_param = torch.nn.Parameter(
        torch.empty((0, int(k)), dtype=torch.bfloat16, device=dev),
        requires_grad=False,
    )
    lm_head.weight = empty_param
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return True


def valid_vocab_rows_on_shard(lm_head: Any, org_vocab_size: int, shard_n: int) -> int:
    """Compute the number of non-padding vocabulary rows on this TP shard."""
    shard_indices = getattr(lm_head, "shard_indices", None)
    if shard_indices is None:
        return min(int(org_vocab_size), int(shard_n))
    valid = int(shard_n) - int(getattr(shard_indices, "num_org_vocab_padding", 0))
    vocab_start = int(getattr(shard_indices, "org_vocab_start_index", 0))
    cutoff = int(org_vocab_size) - vocab_start
    return max(0, min(valid, cutoff))


def try_cert2_screened_get_logits(
    logits_processor: Any,
    lm_head: Any,
    hidden_states: Any,
    embedding_bias: Any,
    skip_gather: bool,
) -> Any | None:
    """Run 0-ULP `CERT=2` INT8 screen + survivor `BF12+CSR` + compact TP `all_gather`."""
    if skip_gather or embedding_bias is not None:
        return None
    ctx = _ACTIVE_CERT2_CTX.get()
    if ctx is None or not is_cert2_lmhead_enabled():
        return None
    if (
        getattr(logits_processor, "soft_cap", None) is not None
        or float(getattr(logits_processor, "scale", 1.0)) != 1.0
    ):
        return None
    out_dtype = (
        hidden_states.dtype
        if getattr(logits_processor, "head_dtype", None) is None
        else logits_processor.head_dtype
    )
    if out_dtype not in (torch.float32, torch.bfloat16):
        return None
    if hidden_states.dtype != torch.bfloat16 or not hidden_states.is_cuda:
        return None
    if torch.cuda.is_current_stream_capturing():
        return None

    flat = hidden_states.reshape(-1, hidden_states.shape[-1])
    m = int(flat.shape[0])
    if m <= 0 or m > cert2_max_rows() or m != ctx.num_logit_rows:
        return None

    bf12_w = getattr(lm_head, "_bf12_csr_weight", None)
    cert2_w: Cert2PackedHead | None = getattr(lm_head, "_cert2_packed_head", None)
    lib = load_cert2_lib()
    if bf12_w is None or cert2_w is None or lib is None:
        return None
    if not getattr(logits_processor, "use_all_gather", True) and int(getattr(lm_head, "tp_size", 1)) > 1:
        # Non-all_gather rank-0-only gather mode is unused on CUDA V1; fall back cleanly.
        return None

    from vllm.distributed import tensor_model_parallel_all_gather

    dev = flat.device
    flat_c = flat.contiguous()
    tp_size = int(getattr(lm_head, "tp_size", 1))
    s_cap = cert2_effective_survivor_cap(m, tp_size)
    cert2_w.ensure_workspace(m, s_cap, dev)

    org_vocab_size = int(logits_processor.org_vocab_size)
    shard_indices = getattr(lm_head, "shard_indices", None)
    vocab_start = int(getattr(shard_indices, "org_vocab_start_index", 0))
    n_valid = valid_vocab_rows_on_shard(lm_head, org_vocab_size, cert2_w.n)
    st = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)

    exp_idx = ctx.expanded_idx_mapping
    max_num_reqs = min(
        int(ctx.temperature_gpu.shape[0]),
        int(ctx.min_p_gpu.shape[0]),
    )
    if int(exp_idx.shape[0]) < m or max_num_reqs <= 0:
        return None
    exp_idx = exp_idx[:m]
    if exp_idx.dtype != torch.int64:
        exp_idx = exp_idx.to(torch.int64)
    exp_idx_c = exp_idx.contiguous()

    use_coupled_gumbel = (
        ctx.seeds_gpu is not None
        and ctx.pos_gpu is not None
        and hasattr(lib, "cert2_quant_act_and_screen_ex")
        and hasattr(lib, "cert2_compact_and_eval_bf12_ex")
    )
    pos_c = None
    if use_coupled_gumbel:
        max_num_reqs = min(max_num_reqs, int(ctx.seeds_gpu.shape[0]))
        if int(ctx.pos_gpu.shape[0]) < m or max_num_reqs <= 0:
            return None
        pos_c = (
            ctx.pos_gpu[:m].contiguous()
            if ctx.pos_gpu.dtype == torch.int64
            else ctx.pos_gpu[:m].to(torch.int64).contiguous()
        )

    # Stage A + B: quantize activations & compute outward-rounded (UB, local_LB_max).
    if use_coupled_gumbel and pos_c is not None:
        err = lib.cert2_quant_act_and_screen_ex(
            ctypes.c_void_p(flat_c.data_ptr()),
            ctypes.c_void_p(cert2_w.q_w.data_ptr()),
            ctypes.c_void_p(cert2_w.s_w.data_ptr()),
            ctypes.c_void_p(cert2_w.rw_err.data_ptr()),
            ctypes.c_void_p(cert2_w.rw_hat_norm.data_ptr()),
            ctypes.c_void_p(cert2_w.q_x.data_ptr()),
            ctypes.c_void_p(cert2_w.s_x.data_ptr()),
            ctypes.c_void_p(cert2_w.norm_x.data_ptr()),
            ctypes.c_void_p(cert2_w.norm_err_x.data_ptr()),
            ctypes.c_void_p(cert2_w.ub_buf.data_ptr()),
            ctypes.c_void_p(cert2_w.local_lb_max.data_ptr()),
            ctypes.c_void_p(exp_idx_c.data_ptr()),
            ctypes.c_void_p(ctx.temperature_gpu.data_ptr()),
            ctypes.c_void_p(ctx.min_p_gpu.data_ptr()),
            ctypes.c_void_p(ctx.seeds_gpu.data_ptr()),
            ctypes.c_void_p(pos_c.data_ptr()),
            ctypes.c_void_p(cert2_w.row_mode_buf.data_ptr()),
            ctypes.c_void_p(cert2_w.row_temp_buf.data_ptr()),
            ctypes.c_void_p(cert2_w.row_word_seed_buf.data_ptr()),
            m,
            cert2_w.n,
            n_valid,
            cert2_w.k,
            vocab_start,
            max_num_reqs,
            st,
        )
    else:
        err = lib.cert2_quant_act_and_screen(
            ctypes.c_void_p(flat_c.data_ptr()),
            ctypes.c_void_p(cert2_w.q_w.data_ptr()),
            ctypes.c_void_p(cert2_w.s_w.data_ptr()),
            ctypes.c_void_p(cert2_w.rw_err.data_ptr()),
            ctypes.c_void_p(cert2_w.rw_hat_norm.data_ptr()),
            ctypes.c_void_p(cert2_w.q_x.data_ptr()),
            ctypes.c_void_p(cert2_w.s_x.data_ptr()),
            ctypes.c_void_p(cert2_w.norm_x.data_ptr()),
            ctypes.c_void_p(cert2_w.norm_err_x.data_ptr()),
            ctypes.c_void_p(cert2_w.ub_buf.data_ptr()),
            ctypes.c_void_p(cert2_w.local_lb_max.data_ptr()),
            m,
            cert2_w.n,
            n_valid,
            cert2_w.k,
            st,
        )
    if err != 0:
        raise RuntimeError(f"cert2_quant_act_and_screen failed with CUDA error {err}")

    local_lb = cert2_w.local_lb_max[:m]
    if tp_size > 1:
        gathered_lb = tensor_model_parallel_all_gather(local_lb.unsqueeze(0), dim=0)
        global_lb_star = gathered_lb.max(dim=0).values
    else:
        global_lb_star = local_lb

    # Stage C: compact survivors & evaluate exact BF12+CSR FP32 dot products.
    pkt_words = 1 + m + m * s_cap
    local_pkt = cert2_w.packet_buf[:, :pkt_words]
    lut0, lut1, lut2, lut3 = bf12_w.lut_u32

    if use_coupled_gumbel and pos_c is not None:
        err = lib.cert2_compact_and_eval_bf12_ex(
            ctypes.c_void_p(flat_c.data_ptr()),
            ctypes.c_void_p(cert2_w.ub_buf.data_ptr()),
            ctypes.c_void_p(global_lb_star.data_ptr()),
            ctypes.c_void_p(exp_idx_c.data_ptr()),
            ctypes.c_void_p(ctx.temperature_gpu.data_ptr()),
            ctypes.c_void_p(ctx.min_p_gpu.data_ptr()),
            ctypes.c_void_p(cert2_w.row_mode_buf.data_ptr()),
            ctypes.c_void_p(cert2_w.survivor_rows.data_ptr()),
            ctypes.c_void_p(bf12_w.packed_dense.data_ptr()),
            ctypes.c_void_p(bf12_w.csr_row_ptr.data_ptr()),
            ctypes.c_void_p(bf12_w.csr_col_val.data_ptr()),
            lut0,
            lut1,
            lut2,
            lut3,
            ctypes.c_void_p(local_pkt.data_ptr()),
            m,
            cert2_w.n,
            n_valid,
            cert2_w.k,
            vocab_start,
            s_cap,
            max_num_reqs,
            st,
        )
    else:
        err = lib.cert2_compact_and_eval_bf12(
            ctypes.c_void_p(flat_c.data_ptr()),
            ctypes.c_void_p(cert2_w.ub_buf.data_ptr()),
            ctypes.c_void_p(global_lb_star.data_ptr()),
            ctypes.c_void_p(exp_idx_c.data_ptr()),
            ctypes.c_void_p(ctx.temperature_gpu.data_ptr()),
            ctypes.c_void_p(ctx.min_p_gpu.data_ptr()),
            ctypes.c_void_p(cert2_w.survivor_rows.data_ptr()),
            ctypes.c_void_p(bf12_w.packed_dense.data_ptr()),
            ctypes.c_void_p(bf12_w.csr_row_ptr.data_ptr()),
            ctypes.c_void_p(bf12_w.csr_col_val.data_ptr()),
            lut0,
            lut1,
            lut2,
            lut3,
            ctypes.c_void_p(local_pkt.data_ptr()),
            m,
            cert2_w.n,
            n_valid,
            cert2_w.k,
            vocab_start,
            s_cap,
            max_num_reqs,
            st,
        )
    if err != 0:
        raise RuntimeError(f"cert2_compact_and_eval_bf12 failed with CUDA error {err}")

    # Stage D: compact SparkNet one-shot RDMA all_gather (<256 KiB) + device-checked scatter.
    # Enqueue `-inf` fill + `cert2_scatter_survivors_checked` BEFORE reading the 4-byte
    # pinned overflow flag via event sync: eliminates `aten::ne` + `aten::any` kernels and
    # keeps the GPU saturated across scatter in the >99.9% zero-overflow case while
    # deterministically falling back (`return None` -> `bf12_csr_gemv`) if any rank overflowed.
    gathered_pkt = (
        tensor_model_parallel_all_gather(local_pkt, dim=0)
        if tp_size > 1
        else local_pkt
    )
    if is_cert2_sparse_reset_enabled() and hasattr(lib, "cert2_reset_survivors"):
        logits_out = cert2_w.scatter_survivors_persistent(
            lib=lib,
            gathered_pkt=gathered_pkt,
            tp_size=tp_size,
            m=m,
            org_vocab_size=org_vocab_size,
            s_cap=s_cap,
            is_draft=bool(ctx.is_draft),
            device=dev,
            stream_ptr=int(st.value or 0),
            swap_tp1_packet_buf=(tp_size == 1),
        )
        if logits_out is None:
            return None
    else:
        logits_out = torch.full(
            (m, org_vocab_size),
            -float("inf"),
            dtype=torch.float32,
            device=dev,
        )
        if ctx.is_draft:
            err = lib.cert2_scatter_survivors(
                ctypes.c_void_p(gathered_pkt.contiguous().data_ptr()),
                ctypes.c_void_p(logits_out.data_ptr()),
                tp_size,
                m,
                org_vocab_size,
                s_cap,
                st,
            )
            if err != 0:
                raise RuntimeError(
                    f"cert2_scatter_survivors failed with CUDA error {err}"
                )
        else:
            err = lib.cert2_scatter_survivors_checked(
                ctypes.c_void_p(gathered_pkt.contiguous().data_ptr()),
                ctypes.c_void_p(logits_out.data_ptr()),
                ctypes.c_void_p(cert2_w.overflow_gpu.data_ptr()),
                tp_size,
                m,
                org_vocab_size,
                s_cap,
                st,
            )
            if err != 0:
                raise RuntimeError(
                    f"cert2_scatter_survivors_checked failed with CUDA error {err}"
                )
            cur_stream = torch.cuda.current_stream(dev)
            cert2_w.overflow_cpu.copy_(cert2_w.overflow_gpu, non_blocking=True)
            cert2_w.overflow_event.record(cur_stream)
            cert2_w.overflow_event.synchronize()
            if int(cert2_w.overflow_cpu[0]) != 0:
                # Rank-symmetric overflow (> s_cap survivors on at least one shard): fall back cleanly.
                return None

    out = logits_out.reshape(*hidden_states.shape[:-1], org_vocab_size)
    return out.to(out_dtype) if out_dtype != torch.float32 else out


def try_cert2_get_top_tokens(
    logits_processor: Any,
    lm_head: Any,
    hidden_states: Any,
    embedding_bias: Any = None,
) -> Any | None:
    """Run 0-ULP `CERT=2` INT8 screen + survivor `BF12+CSR` + pure-GPU `cert2_packet_argmax`.

    Eliminates both the full-shard `87,424 x 5,632` `bf12_csr_gemv` AND the `4.2 MiB`
    `[M, 262144]` `-inf` scatter on `get_top_tokens` / greedy `T=0` steps, with 100%
    deterministic fallback to `LogitsProcessor.get_top_tokens` if any shard overflows.
    """
    if embedding_bias is not None or not is_cert2_lmhead_enabled():
        return None
    if _IN_RUNNER_SAMPLE.get() and _ACTIVE_CERT2_CTX.get() is None:
        return None
    if (
        getattr(logits_processor, "soft_cap", None) is not None
        or float(getattr(logits_processor, "scale", 1.0)) <= 0.0
    ):
        return None
    if torch is None or hidden_states.dtype != torch.bfloat16 or not hidden_states.is_cuda:
        return None
    if torch.cuda.is_current_stream_capturing():
        return None

    flat = hidden_states.reshape(-1, hidden_states.shape[-1])
    m = int(flat.shape[0])
    if m <= 0 or m > cert2_max_rows():
        return None

    bf12_w = getattr(lm_head, "_bf12_csr_weight", None)
    cert2_w: Cert2PackedHead | None = getattr(lm_head, "_cert2_packed_head", None)
    lib = load_cert2_lib()
    if bf12_w is None or cert2_w is None or lib is None:
        return None

    from vllm.distributed import tensor_model_parallel_all_gather

    dev = flat.device
    flat_c = flat.contiguous()
    tp_size = int(getattr(lm_head, "tp_size", 1))
    s_cap = cert2_effective_survivor_cap(m, tp_size)
    cert2_w.ensure_workspace(m, s_cap, dev)

    org_vocab_size = int(logits_processor.org_vocab_size)
    shard_indices = getattr(lm_head, "shard_indices", None)
    vocab_start = int(getattr(shard_indices, "org_vocab_start_index", 0))
    n_valid = valid_vocab_rows_on_shard(lm_head, org_vocab_size, cert2_w.n)
    cur_stream = torch.cuda.current_stream(dev)
    st = ctypes.c_void_p(cur_stream.cuda_stream)

    err = lib.cert2_quant_act_and_screen(
        ctypes.c_void_p(flat_c.data_ptr()),
        ctypes.c_void_p(cert2_w.q_w.data_ptr()),
        ctypes.c_void_p(cert2_w.s_w.data_ptr()),
        ctypes.c_void_p(cert2_w.rw_err.data_ptr()),
        ctypes.c_void_p(cert2_w.rw_hat_norm.data_ptr()),
        ctypes.c_void_p(cert2_w.q_x.data_ptr()),
        ctypes.c_void_p(cert2_w.s_x.data_ptr()),
        ctypes.c_void_p(cert2_w.norm_x.data_ptr()),
        ctypes.c_void_p(cert2_w.norm_err_x.data_ptr()),
        ctypes.c_void_p(cert2_w.ub_buf.data_ptr()),
        ctypes.c_void_p(cert2_w.local_lb_max.data_ptr()),
        m,
        cert2_w.n,
        n_valid,
        cert2_w.k,
        st,
    )
    if err != 0:
        raise RuntimeError(f"cert2_quant_act_and_screen failed with CUDA error {err}")

    local_lb = cert2_w.local_lb_max[:m]
    if tp_size > 1:
        gathered_lb = tensor_model_parallel_all_gather(local_lb.unsqueeze(0), dim=0)
        global_lb_star = gathered_lb.max(dim=0).values
    else:
        global_lb_star = local_lb

    pkt_words = 1 + m + m * s_cap
    local_pkt = cert2_w.packet_buf[:, :pkt_words]
    lut0, lut1, lut2, lut3 = bf12_w.lut_u32

    err = lib.cert2_compact_and_eval_bf12(
        ctypes.c_void_p(flat_c.data_ptr()),
        ctypes.c_void_p(cert2_w.ub_buf.data_ptr()),
        ctypes.c_void_p(global_lb_star.data_ptr()),
        ctypes.c_void_p(cert2_w.greedy_idx_gpu.data_ptr()),
        ctypes.c_void_p(cert2_w.greedy_temp_gpu.data_ptr()),
        ctypes.c_void_p(cert2_w.greedy_minp_gpu.data_ptr()),
        ctypes.c_void_p(cert2_w.survivor_rows.data_ptr()),
        ctypes.c_void_p(bf12_w.packed_dense.data_ptr()),
        ctypes.c_void_p(bf12_w.csr_row_ptr.data_ptr()),
        ctypes.c_void_p(bf12_w.csr_col_val.data_ptr()),
        lut0,
        lut1,
        lut2,
        lut3,
        ctypes.c_void_p(local_pkt.data_ptr()),
        m,
        cert2_w.n,
        n_valid,
        cert2_w.k,
        vocab_start,
        s_cap,
        1,
        st,
    )
    if err != 0:
        raise RuntimeError(f"cert2_compact_and_eval_bf12 failed with CUDA error {err}")

    gathered_pkt = (
        tensor_model_parallel_all_gather(local_pkt, dim=0)
        if tp_size > 1
        else local_pkt
    )
    err = lib.cert2_packet_argmax(
        ctypes.c_void_p(gathered_pkt.contiguous().data_ptr()),
        ctypes.c_void_p(cert2_w.argmax_buf.data_ptr()),
        ctypes.c_void_p(cert2_w.max_logit_buf.data_ptr()),
        ctypes.c_void_p(cert2_w.overflow_gpu.data_ptr()),
        tp_size,
        m,
        org_vocab_size,
        s_cap,
        st,
    )
    if err != 0:
        raise RuntimeError(f"cert2_packet_argmax failed with CUDA error {err}")

    active_ctx = _ACTIVE_CERT2_CTX.get()
    if active_ctx is None or not active_ctx.is_draft:
        cert2_w.overflow_cpu.copy_(cert2_w.overflow_gpu, non_blocking=True)
        cert2_w.overflow_event.record(cur_stream)
        cert2_w.overflow_event.synchronize()
        if int(cert2_w.overflow_cpu[0]) != 0:
            return None
    return cert2_w.argmax_buf[:m].clone().reshape(*hidden_states.shape[:-1])


def _is_batch_cert2_eligible(runner: Any, input_batch: Any, grammar_output: Any) -> bool:
    """Fast CPU-only eligibility predicate for 0-ULP `CERT=2` vocabulary screening."""
    if not is_cert2_lmhead_enabled():
        return False
    if grammar_output is not None:
        return False
    if getattr(runner, "batch_sharder", None) is not None:
        return False
    if getattr(runner, "masked_token_ids", None) is not None:
        return False
    if int(getattr(input_batch, "num_reqs", 0)) <= 0:
        return False
    sampler = getattr(runner, "sampler", None)
    if sampler is None or bool(getattr(sampler, "compute_nans", False)):
        return False
    if bool(getattr(sampler, "return_sampling_mask", False)):
        return False

    idx_np = input_batch.idx_mapping_np
    if sampler.get_logprobs_dims(idx_np) is not None:
        return False
    if getattr(sampler, "trace_replay_state", None) is not None:
        return False
    rej = getattr(runner, "rejection_sampler", None)
    if rej is not None and getattr(rej, "watermark_sampler", None) is not None:
        return False

    # Inspect vLLM V1's unified `sampler.logits_processors` pipeline (and legacy attributes if present).
    procs = getattr(sampler, "logits_processors", None)
    if procs is not None:
        for proc in procs:
            if hasattr(proc, "use_logit_bias"):
                if np.any(proc.use_logit_bias[idx_np]):
                    return False
            elif hasattr(proc, "use_penalty"):
                if np.any(proc.use_penalty[idx_np]):
                    return False
            elif hasattr(proc, "num_bad_words"):
                bw = proc.num_bad_words
                bw_arr = bw.np if hasattr(bw, "np") else bw
                if np.any(bw_arr[idx_np] > 0):
                    return False
            else:
                # Unknown custom logits processor: fail closed to full dense logits.
                return False
    else:
        lb_state = getattr(sampler, "logit_bias_state", None)
        if lb_state is not None and np.any(lb_state.use_logit_bias[idx_np]):
            return False
        pen_state = getattr(sampler, "penalties_state", None)
        if pen_state is not None and np.any(pen_state.use_penalty[idx_np]):
            return False
        bw_state = getattr(sampler, "bad_words_state", None)
        if bw_state is not None and np.any(bw_state.num_bad_words.np[idx_np] > 0):
            return False

    tb = getattr(sampler, "thinking_budget_state", None)
    if tb is not None and getattr(tb, "enabled", False) and np.any(tb.use_thinking_budget[idx_np]):
        return False

    states = sampler.sampling_states
    temps = states.temperature.np[idx_np]
    min_ps = states.min_p.np[idx_np]
    if bool(np.all((temps == 0.0) | ((temps > 0.0) & (min_ps > 0.0)))):
        return True

    # Non-speculative Coupled Gumbel-Max (`T > 0, min_p == 0`, no `top_k` / `top_p`, FP32 Gumbel):
    if not is_cert2_coupled_gumbel_enabled():
        return False
    if int(getattr(input_batch, "num_draft_tokens", 0)) != 0:
        return False
    if bool(getattr(sampler, "use_fp64_gumbel", False)):
        return False
    seeds_obj = getattr(states, "seeds", None)
    if seeds_obj is None or getattr(seeds_obj, "gpu", None) is None:
        return False
    if getattr(input_batch, "positions", None) is None or getattr(input_batch, "logits_indices", None) is None:
        return False
    top_k_obj = getattr(states, "top_k", None)
    if top_k_obj is not None and hasattr(top_k_obj, "np") and bool(np.any(top_k_obj.np[idx_np] > 0)):
        return False
    top_p_obj = getattr(states, "top_p", None)
    if top_p_obj is not None and hasattr(top_p_obj, "np") and bool(np.any(top_p_obj.np[idx_np] < 1.0)):
        return False
    return bool(np.all(temps >= 0.0))


_RUNNER_SAMPLE_HOOK_INSTALLED = False
_LOGITS_TOP_TOKENS_HOOK_INSTALLED = False
_MTP_SHARED_CERT2_HOOK_INSTALLED = False


def install_cert2_logits_processor_hook() -> bool:
    """Wrap `LogitsProcessor.get_top_tokens` to run GPU-only `cert2_packet_argmax`."""
    global _LOGITS_TOP_TOKENS_HOOK_INSTALLED
    if _LOGITS_TOP_TOKENS_HOOK_INSTALLED:
        return True
    try:
        from vllm.model_executor.layers import logits_processor as lp_mod
    except ImportError:
        return False

    lp_cls = getattr(lp_mod, "LogitsProcessor", None)
    orig_top = getattr(lp_cls, "get_top_tokens", None) if lp_cls is not None else None
    if orig_top is None or getattr(orig_top, "_spark_nemochonk_cert2_top_hook", False):
        return False

    def wrapped_get_top_tokens(
        self: Any,
        lm_head: Any,
        hidden_states: Any,
        embedding_bias: Any = None,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        if getattr(lm_head, "_cert2_packed_head", None) is not None and not args and not kwargs:
            top_ids = try_cert2_get_top_tokens(
                self, lm_head, hidden_states, embedding_bias=embedding_bias
            )
            if top_ids is not None:
                return top_ids
        return orig_top(self, lm_head, hidden_states, embedding_bias, *args, **kwargs)

    wrapped_get_top_tokens._spark_nemochonk_cert2_top_hook = True  # type: ignore[attr-defined]
    lp_cls.get_top_tokens = wrapped_get_top_tokens
    _LOGITS_TOP_TOKENS_HOOK_INSTALLED = True
    return True


def _install_speculator_cg_replay_wrappers(spec: Any, ar_mod: Any) -> None:
    """Attach eager post-replay `CERT=2` `sample_draft` hooks to `SpeculatorCudaGraphManager`."""
    pf_mgr = getattr(spec, "prefill_cudagraph_manager", None)
    if pf_mgr is not None and hasattr(pf_mgr, "run_fullgraph") and not getattr(
        pf_mgr.run_fullgraph, "_spark_nemochonk_shared_cert2_cg", False
    ):
        orig_pf_run = pf_mgr.run_fullgraph

        def wrapped_pf_run_fullgraph(desc: Any, *a: Any, **kw: Any) -> Any:
            out = orig_pf_run(desc, *a, **kw)
            if getattr(spec, "_nemochonk_backbone_only_cg", False) and not getattr(
                spec, "_nemochonk_in_cg_capture", False
            ):
                n_r = int(
                    getattr(spec, "_nemochonk_active_num_reqs", 0)
                    or getattr(desc, "num_reqs", 0)
                    or 0
                )
                if n_r > 0:
                    spec.draft_tokens[:n_r, 0] = spec.sample_draft(
                        spec._nemochonk_sample_hs[:n_r],
                        spec.sample_src_positions[:n_r],
                        spec.idx_mapping[:n_r],
                        spec.temperature,
                        spec.seeds,
                        spec.current_draft_step,
                        spec.draft_logits,
                    )
            return out

        wrapped_pf_run_fullgraph._spark_nemochonk_shared_cert2_cg = True  # type: ignore[attr-defined]
        pf_mgr.run_fullgraph = wrapped_pf_run_fullgraph

    dec_mgr = getattr(spec, "decode_cudagraph_manager", None)
    update_fn = getattr(ar_mod, "update_draft_inputs", None) if ar_mod is not None else None
    if dec_mgr is not None and hasattr(dec_mgr, "run_fullgraph") and not getattr(
        dec_mgr.run_fullgraph, "_spark_nemochonk_shared_cert2_cg", False
    ):
        orig_dec_run = dec_mgr.run_fullgraph

        def wrapped_dec_run_fullgraph(desc: Any, *a: Any, **kw: Any) -> Any:
            out = orig_dec_run(desc, *a, **kw)
            if getattr(spec, "_nemochonk_backbone_only_cg", False) and not getattr(
                spec, "_nemochonk_in_cg_capture", False
            ):
                n_r = int(
                    getattr(spec, "_nemochonk_active_num_reqs", 0)
                    or getattr(desc, "num_reqs", 0)
                    or 0
                )
                if n_r > 0:
                    fb_hs = (
                        spec._nemochonk_sample_hs[:n_r]
                        if getattr(spec, "_nemochonk_feedback_aliases_sample", True)
                        else spec._nemochonk_feedback_hs[:n_r]
                    )
                    dtoks = spec.sample_draft(
                        spec._nemochonk_sample_hs[:n_r],
                        spec.sample_src_positions[:n_r],
                        spec.idx_mapping[:n_r],
                        spec.temperature,
                        spec.seeds,
                        spec.current_draft_step,
                        spec.draft_logits,
                    )
                    if update_fn is not None:
                        update_fn(
                            dtoks,
                            spec.current_draft_step,
                            fb_hs,
                            spec.draft_tokens,
                            spec.hidden_states,
                            spec.input_buffers,
                            spec.sample_src_positions,
                            n_r,
                            spec.max_model_len,
                            spec.num_speculative_steps,
                            advance_draft_positions=spec.advance_draft_positions,
                        )
            return out

        wrapped_dec_run_fullgraph._spark_nemochonk_shared_cert2_cg = True  # type: ignore[attr-defined]
        dec_mgr.run_fullgraph = wrapped_dec_run_fullgraph


def _hook_speculator_load(spec_cls: Any) -> None:
    orig_load = getattr(spec_cls, "load_model", None)
    if orig_load is None or getattr(orig_load, "_spark_nemochonk_shared_cert2", False):
        return
    own_load = "load_model" in spec_cls.__dict__

    def _call_base_load(self: Any, *args: Any, **kwargs: Any) -> Any:
        if own_load:
            return orig_load(self, *args, **kwargs)
        return super(spec_cls, self).load_model(*args, **kwargs)

    def wrapped_load_model(self: Any, *args: Any, **kwargs: Any) -> Any:
        if is_mtp_shared_cert2_enabled():
            for scfg in (
                getattr(self, "speculative_config", None),
                getattr(getattr(self, "vllm_config", None), "speculative_config", None),
            ):
                if scfg is not None and getattr(scfg, "draft_lm_head_quantization", None) is not None:
                    logger.info(
                        "VLLM_NEMOCHONK_MTP_SHARED_CERT2=1: clearing draft_lm_head_quantization (%r -> None) "
                        "to share target BF12+CSR + CERT=2 lm_head zero-copy.",
                        scfg.draft_lm_head_quantization,
                    )
                    scfg.draft_lm_head_quantization = None
        res = _call_base_load(self, *args, **kwargs)
        if is_mtp_shared_cert2_enabled() and torch is not None and torch.cuda.is_available():
            with contextlib.suppress(Exception):
                torch.cuda.empty_cache()
        return res

    wrapped_load_model._spark_nemochonk_shared_cert2 = True  # type: ignore[attr-defined]
    spec_cls.load_model = wrapped_load_model


def _hook_speculator_propose(spec_cls: Any) -> None:
    orig_spec_propose = getattr(spec_cls, "propose", None)
    if orig_spec_propose is None or getattr(
        orig_spec_propose, "_spark_nemochonk_shared_cert2_propose", False
    ):
        return
    own_propose = "propose" in spec_cls.__dict__

    def _call_base_propose(self: Any, *args: Any, **kwargs: Any) -> Any:
        if own_propose:
            return orig_spec_propose(self, *args, **kwargs)
        return super(spec_cls, self).propose(*args, **kwargs)

    def wrapped_spec_propose(self: Any, *args: Any, **kwargs: Any) -> Any:
        input_batch = args[0] if args else kwargs.get("input_batch")
        self._nemochonk_active_num_reqs = int(getattr(input_batch, "num_reqs", 0) or 0)
        draft_ctx = getattr(self, "_nemochonk_draft_cert2_ctx", None)
        if draft_ctx is None and _ACTIVE_CERT2_CTX.get() is not None:
            return _call_base_propose(self, *args, **kwargs)
        all_greedy = bool(getattr(self, "_nemochonk_draft_all_greedy_pending", False))
        self._nemochonk_draft_cert2_ctx = None
        self._nemochonk_draft_all_greedy_pending = False
        dummy_run = bool(kwargs.get("dummy_run", False)) or bool(
            kwargs.get("is_profile", False)
        )
        if len(args) >= 13:
            dummy_run = dummy_run or bool(args[12])
        if len(args) >= 16:
            dummy_run = dummy_run or bool(args[15])
        if draft_ctx is None or dummy_run or not is_mtp_shared_cert2_enabled():
            self._nemochonk_draft_all_greedy = False
            return _call_base_propose(self, *args, **kwargs)
        self._nemochonk_draft_all_greedy = all_greedy
        if isinstance(draft_ctx, Cert2SamplingContext):
            if not draft_ctx.is_draft:
                draft_ctx = Cert2SamplingContext(
                    expanded_idx_mapping=draft_ctx.expanded_idx_mapping,
                    temperature_gpu=draft_ctx.temperature_gpu,
                    min_p_gpu=draft_ctx.min_p_gpu,
                    num_logit_rows=draft_ctx.num_logit_rows,
                    seeds_gpu=draft_ctx.seeds_gpu,
                    pos_gpu=draft_ctx.pos_gpu,
                    is_draft=True,
                )
        elif not getattr(draft_ctx, "is_draft", False):
            try:
                draft_ctx.is_draft = True
            except AttributeError:
                pass
        tok = _ACTIVE_CERT2_CTX.set(draft_ctx)
        try:
            return _call_base_propose(self, *args, **kwargs)
        finally:
            self._nemochonk_draft_all_greedy = False
            _ACTIVE_CERT2_CTX.reset(tok)

    wrapped_spec_propose._spark_nemochonk_shared_cert2_propose = True  # type: ignore[attr-defined]
    spec_cls.propose = wrapped_spec_propose


def _hook_speculator_load_and_propose(spec_cls: Any) -> None:
    _hook_speculator_load(spec_cls)
    _hook_speculator_propose(spec_cls)


def install_mtp_shared_cert2_hook() -> bool:
    """Allow `VLLM_NEMOCHONK_MTP_SHARED_CERT2=1` to share target `BF12+CSR + CERT=2` `lm_head` zero-copy.

    Hooks `DraftModelSpeculator` (`sample_draft` greedy `get_top_tokens` -> `cert2_packet_argmax`),
    `AutoRegressiveSpeculator` (covering both `MTPSpeculator` for `method='mtp'` and
    `EagleSpeculator` for `method='eagle'`, splitting `_run_model` FULL CUDA graphs from
    eager `CERT=2` `sample_draft`), and standalone `EagleSpeculator` / `MTPSpeculator` classes.
    """
    global _MTP_SHARED_CERT2_HOOK_INSTALLED
    if _MTP_SHARED_CERT2_HOOK_INSTALLED:
        return True

    draft_base_cls = None
    ar_mod = None
    ar_cls = None
    eagle_cls = None
    mtp_cls = None

    with contextlib.suppress(ImportError):
        from vllm.v1.worker.gpu.spec_decode import speculator as base_spec_mod

        draft_base_cls = getattr(base_spec_mod, "DraftModelSpeculator", None)

    with contextlib.suppress(ImportError):
        from vllm.v1.worker.gpu.spec_decode.autoregressive import speculator as _ar_mod

        ar_mod = _ar_mod
        ar_cls = getattr(_ar_mod, "AutoRegressiveSpeculator", None)

    with contextlib.suppress(ImportError):
        from vllm.v1.worker.gpu.spec_decode.eagle import speculator as eagle_spec

        eagle_cls = getattr(eagle_spec, "EagleSpeculator", None)

    with contextlib.suppress(ImportError):
        from vllm.v1.worker.gpu.spec_decode.mtp import speculator as mtp_spec

        mtp_cls = getattr(mtp_spec, "MTPSpeculator", None)

    if ar_cls is None and eagle_cls is None and mtp_cls is None and draft_base_cls is None:
        return False

    # 1. Greedy (`T=0`) fast path in `sample_draft`: dispatch directly to `model.get_top_tokens`
    # (`cert2_packet_argmax`), bypassing `[M, 262144]` `-inf` scatter & `draft_logits` write!
    sample_target_cls = draft_base_cls or ar_cls or eagle_cls or mtp_cls
    orig_sample_draft = (
        getattr(sample_target_cls, "sample_draft", None)
        if sample_target_cls is not None
        else None
    )
    if orig_sample_draft is not None and not getattr(
        orig_sample_draft, "_spark_nemochonk_shared_cert2_sample", False
    ):

        def wrapped_sample_draft(
            self: Any,
            hidden_states: Any,
            *args: Any,
            **kwargs: Any,
        ) -> Any:
            if (
                is_mtp_shared_cert2_enabled()
                and bool(getattr(self, "_nemochonk_draft_all_greedy", False))
                and getattr(self, "acceptance_estimator", None) is None
                and getattr(self, "draft_watermarker", None) is None
                and hasattr(getattr(self, "model", None), "get_top_tokens")
            ):
                return self.model.get_top_tokens(hidden_states)
            return orig_sample_draft(self, hidden_states, *args, **kwargs)

        wrapped_sample_draft._spark_nemochonk_shared_cert2_sample = True  # type: ignore[attr-defined]
        sample_target_cls.sample_draft = wrapped_sample_draft

    # 2. Backbone-only FULL CUDA-graph capture on `AutoRegressiveSpeculator` so `CERT=2`
    # (`~0.35 ms` `85 MiB` screen) and `EOS early draft stop` execute eagerly on every MTP step
    # instead of baking an unscreened 262,144-vocab `bf12_csr_gemv` + `4.2 MiB` `all_gather` into graphs:
    if ar_cls is not None:
        _hook_speculator_load_and_propose(ar_cls)

        orig_cfg_fused = getattr(ar_cls, "_configure_fused_multi_step_decode", None)
        if orig_cfg_fused is not None and not getattr(
            orig_cfg_fused, "_spark_nemochonk_shared_cert2_cg", False
        ):

            def wrapped_cfg_fused(self: Any, *args: Any, **kwargs: Any) -> Any:
                res = orig_cfg_fused(self, *args, **kwargs)
                if is_mtp_shared_cert2_enabled():
                    self.use_fused_multi_step_decode = False
                return res

            wrapped_cfg_fused._spark_nemochonk_shared_cert2_cg = True  # type: ignore[attr-defined]
            ar_cls._configure_fused_multi_step_decode = wrapped_cfg_fused

        orig_prefill = getattr(ar_cls, "_prefill", None)
        if orig_prefill is not None and not getattr(
            orig_prefill, "_spark_nemochonk_shared_cert2_cg", False
        ):

            def wrapped_prefill(
                self: Any,
                num_reqs: int,
                num_tokens: int,
                attn_metadata: Any,
                slot_mappings: Any,
                num_tokens_across_dp: Any = None,
                cudagraph_runtime_mode: Any = None,
                mm_inputs: Any = None,
            ) -> Any:
                if not getattr(self, "_nemochonk_in_cg_capture", False):
                    if cudagraph_runtime_mode is None:
                        return orig_prefill(
                            self,
                            num_reqs,
                            num_tokens,
                            attn_metadata,
                            slot_mappings,
                            num_tokens_across_dp=num_tokens_across_dp,
                            mm_inputs=mm_inputs,
                        )
                    return orig_prefill(
                        self,
                        num_reqs,
                        num_tokens,
                        attn_metadata,
                        slot_mappings,
                        num_tokens_across_dp=num_tokens_across_dp,
                        cudagraph_runtime_mode=cudagraph_runtime_mode,
                        mm_inputs=mm_inputs,
                    )

                last_token_indices = self.last_token_indices[:num_reqs]
                positions = self.input_buffers.positions[last_token_indices]
                sample_src_positions = positions + 1
                last_hidden_states, hidden_states = self._run_model(
                    num_tokens,
                    attn_metadata,
                    slot_mappings,
                    num_tokens_across_dp=num_tokens_across_dp,
                    cudagraph_runtime_mode=cudagraph_runtime_mode,
                    mm_inputs=mm_inputs,
                )
                if getattr(self, "pcp_manager", None) is not None:
                    last_hidden_states, hidden_states = (
                        self.pcp_manager.restore_draft_prefill(
                            last_hidden_states, hidden_states
                        )
                    )
                sample_hs = last_hidden_states[last_token_indices]
                self._nemochonk_sample_hs[:num_reqs].copy_(sample_hs)
                if last_hidden_states is hidden_states:
                    self.hidden_states[:num_reqs].copy_(sample_hs)
                else:
                    self.hidden_states[:num_reqs].copy_(
                        hidden_states[last_token_indices]
                    )
                self.input_buffers.positions[:num_reqs].copy_(positions)
                self.sample_src_positions[:num_reqs].copy_(sample_src_positions)
                return None

            wrapped_prefill._spark_nemochonk_shared_cert2_cg = True  # type: ignore[attr-defined]
            ar_cls._prefill = wrapped_prefill

        orig_gen_draft = getattr(ar_cls, "_generate_draft", None)
        if orig_gen_draft is not None and not getattr(
            orig_gen_draft, "_spark_nemochonk_shared_cert2_cg", False
        ):

            def wrapped_generate_draft(
                self: Any,
                num_reqs: int,
                num_tokens_padded: int,
                attn_metadata: Any,
                slot_mappings: Any,
                num_tokens_across_dp: Any = None,
                cudagraph_runtime_mode: Any = None,
            ) -> Any:
                if not getattr(self, "_nemochonk_in_cg_capture", False):
                    if cudagraph_runtime_mode is None:
                        return orig_gen_draft(
                            self,
                            num_reqs,
                            num_tokens_padded,
                            attn_metadata,
                            slot_mappings,
                            num_tokens_across_dp,
                        )
                    return orig_gen_draft(
                        self,
                        num_reqs,
                        num_tokens_padded,
                        attn_metadata,
                        slot_mappings,
                        num_tokens_across_dp,
                        cudagraph_runtime_mode,
                    )

                self._prepare_eplb_forward(num_reqs)
                last_hidden_states, hidden_states = self._run_model(
                    num_tokens_padded,
                    attn_metadata,
                    slot_mappings,
                    num_tokens_across_dp,
                    cudagraph_runtime_mode,
                )
                self._nemochonk_sample_hs[:num_reqs].copy_(
                    last_hidden_states[:num_reqs]
                )
                if last_hidden_states is hidden_states:
                    self._nemochonk_feedback_aliases_sample = True
                else:
                    self._nemochonk_feedback_aliases_sample = False
                    self._nemochonk_feedback_hs[:num_reqs].copy_(
                        hidden_states[:num_reqs]
                    )
                return None

            wrapped_generate_draft._spark_nemochonk_shared_cert2_cg = True  # type: ignore[attr-defined]
            ar_cls._generate_draft = wrapped_generate_draft

        orig_capture = getattr(ar_cls, "capture", None)
        if orig_capture is not None and not getattr(
            orig_capture, "_spark_nemochonk_shared_cert2_cg", False
        ):

            def wrapped_capture(self: Any, *args: Any, **kwargs: Any) -> Any:
                if not is_mtp_shared_cert2_enabled() or torch is None:
                    self._nemochonk_backbone_only_cg = False
                    return orig_capture(self, *args, **kwargs)
                max_r = int(getattr(self, "max_num_reqs", 0) or 0)
                h_sz = int(getattr(self, "hidden_size", 0) or 0)
                dev = getattr(self, "device", None)
                dt = getattr(self, "dtype", torch.bfloat16)
                if max_r <= 0 or h_sz <= 0 or dev is None:
                    self._nemochonk_backbone_only_cg = False
                    return orig_capture(self, *args, **kwargs)

                self._nemochonk_sample_hs = torch.zeros(
                    (max_r, h_sz), dtype=dt, device=dev
                )
                self._nemochonk_feedback_hs = torch.zeros(
                    (max_r, h_sz), dtype=dt, device=dev
                )
                self._nemochonk_feedback_aliases_sample = True
                self._nemochonk_backbone_only_cg = True
                self._nemochonk_in_cg_capture = True
                try:
                    res = orig_capture(self, *args, **kwargs)
                finally:
                    self._nemochonk_in_cg_capture = False
                _install_speculator_cg_replay_wrappers(self, ar_mod)
                return res

            wrapped_capture._spark_nemochonk_shared_cert2_cg = True  # type: ignore[attr-defined]
            ar_cls.capture = wrapped_capture

    # 3. Also hook `DraftModelSpeculator` (`load_model`) and `EagleSpeculator` / `MTPSpeculator`
    # whenever subclasses override `load_model` or `propose` (or are mocked as standalone classes):
    if draft_base_cls is not None:
        _hook_speculator_load(draft_base_cls)
    for sub_cls in (eagle_cls, mtp_cls):
        if sub_cls is None:
            continue
        _hook_speculator_load(sub_cls)
        if (
            ar_cls is None
            or not isinstance(sub_cls, type)
            or not isinstance(ar_cls, type)
            or not issubclass(sub_cls, ar_cls)
            or "propose" in sub_cls.__dict__
        ):
            _hook_speculator_propose(sub_cls)

    _MTP_SHARED_CERT2_HOOK_INSTALLED = True
    return True


def _try_greedy_top_tokens_sample(
    runner: Any,
    hidden_states: Any,
    input_batch: Any,
) -> tuple[Any, Any, Any] | None:
    """0-ULP greedy (`T=0`) fast path bypassing `[M, 262144]` `-inf` scatter and full-vocab Triton kernels."""
    logits_indices = getattr(input_batch, "logits_indices", None)
    if logits_indices is None:
        return None
    num_logit_rows = int(logits_indices.shape[0])
    if num_logit_rows <= 0 or num_logit_rows > cert2_max_rows():
        return None
    if (
        torch.cuda.is_available()
        and getattr(hidden_states, "is_cuda", False)
        and torch.cuda.is_current_stream_capturing()
    ):
        return None

    states = runner.sampler.sampling_states
    if not bool(np.all(states.temperature.np[input_batch.idx_mapping_np] == 0.0)):
        return None

    model = getattr(runner, "model", None)
    if model is None or not hasattr(model, "get_top_tokens"):
        return None

    rej = getattr(runner, "rejection_sampler", None)
    if rej is not None and getattr(rej, "synthetic_conditional_rates", None) is not None:
        return None

    req_states = getattr(runner.sampler, "req_states", None)
    prefill_len_obj = getattr(req_states, "prefill_len", None) if req_states is not None else None
    prefill_len_gpu = getattr(prefill_len_obj, "gpu", None)
    if prefill_len_gpu is None:
        return None
    if (
        getattr(input_batch, "seq_lens", None) is None
        or getattr(input_batch, "cu_num_logits", None) is None
        or getattr(input_batch, "idx_mapping", None) is None
    ):
        return None

    try:
        from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
        from vllm.v1.worker.gpu.sample.output import SamplerOutput
    except ImportError:
        return None

    num_reqs = int(input_batch.num_reqs)
    num_draft_tokens = int(getattr(input_batch, "num_draft_tokens", 0))
    if num_draft_tokens == 0 or rej is None:
        if num_logit_rows != num_reqs:
            return None
        sample_hidden_states = hidden_states[logits_indices]
        top_tokens = model.get_top_tokens(sample_hidden_states).to(torch.int64)
        sampled = top_tokens.view(num_reqs, 1)
        raw_num_sampled = input_batch.seq_lens.new_ones(num_reqs)
    else:
        cu_np_raw = getattr(input_batch, "cu_num_logits_np", None)
        input_ids = getattr(input_batch, "input_ids", None)
        if cu_np_raw is None or input_ids is None:
            return None
        cu_np = np.asarray(cu_np_raw, dtype=np.int64)
        if cu_np.shape != (num_reqs + 1,) or int(cu_np[0]) != 0 or int(cu_np[-1]) != num_logit_rows:
            return None
        num_spec_steps = int(rej.num_speculative_steps)
        counts = np.diff(cu_np)
        if np.any(counts < 1) or np.any(counts > num_spec_steps + 1):
            return None

        sample_hidden_states = hidden_states[logits_indices]
        top_i64 = model.get_top_tokens(sample_hidden_states).to(torch.int64)
        draft_sampled = input_ids[logits_indices].to(torch.int64)

        if bool(np.all(counts == counts[0])):
            cnt = int(counts[0])
            k_draft = cnt - 1
            t_mat = top_i64.view(num_reqs, cnt)
            if k_draft == 0:
                raw_num_sampled = input_batch.seq_lens.new_ones(num_reqs)
            else:
                d_mat = draft_sampled.view(num_reqs, cnt)[:, 1:]
                matches = (d_mat >= 0) & (t_mat[:, :k_draft] == d_mat)
                accepted_len = torch.cumprod(matches.to(torch.int32), dim=1).sum(
                    dim=1, dtype=torch.int32
                )
                raw_num_sampled = (accepted_len + 1).to(input_batch.seq_lens.dtype)
            if cnt == num_spec_steps + 1:
                sampled = t_mat.clone()
            else:
                sampled = top_i64.new_zeros((num_reqs, num_spec_steps + 1))
                sampled[:, :cnt] = t_mat
        else:
            sampled = top_i64.new_zeros((num_reqs, num_spec_steps + 1))
            raw_list: list[torch.Tensor] = []
            for r in range(num_reqs):
                lo, hi = int(cu_np[r]), int(cu_np[r + 1])
                cnt = hi - lo
                k_draft = cnt - 1
                t_row = top_i64[lo:hi]
                sampled[r, :cnt] = t_row
                if k_draft == 0:
                    raw_list.append(
                        torch.ones((), dtype=input_batch.seq_lens.dtype, device=top_i64.device)
                    )
                else:
                    d_row = draft_sampled[lo + 1 : hi]
                    matches = (d_row >= 0) & (t_row[:k_draft] == d_row)
                    acc = torch.cumprod(matches.to(torch.int32), dim=0).sum(
                        dim=0, dtype=torch.int32
                    )
                    raw_list.append((acc + 1).to(input_batch.seq_lens.dtype))
            raw_num_sampled = torch.stack(raw_list, dim=0)

    num_sampled, num_rejected = get_num_sampled_and_rejected(
        raw_num_sampled,
        input_batch.seq_lens,
        input_batch.cu_num_logits,
        input_batch.idx_mapping,
        prefill_len_gpu,
    )
    sampler_output = SamplerOutput(
        sampled_token_ids=sampled,
        logprobs_tensors=None,
        num_nans=None,
        num_sampled=num_sampled,
        num_rejected=num_rejected,
    )
    return sampler_output, num_sampled, num_rejected


def install_cert2_runner_sample_hook() -> bool:
    """Wrap `GPUModelRunner.sample` (and `EagleSpeculator.propose`) to expose sampling parameters to `LogitsProcessor`."""
    global _RUNNER_SAMPLE_HOOK_INSTALLED
    install_cert2_logits_processor_hook()
    install_mtp_shared_cert2_hook()
    if _RUNNER_SAMPLE_HOOK_INSTALLED:
        return True
    try:
        from vllm.v1.worker.gpu import model_runner as mr
    except ImportError:
        return False

    runner_cls = getattr(mr, "GPUModelRunner", None)
    orig_sample = getattr(runner_cls, "sample", None) if runner_cls is not None else None
    if orig_sample is None or getattr(orig_sample, "_spark_nemochonk_cert2_hook", False):
        return False

    def wrapped_sample(
        self: Any,
        hidden_states: Any,
        input_batch: Any,
        grammar_output: Any,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        in_tok = _IN_RUNNER_SAMPLE.set(True)
        spec = getattr(self, "speculator", None)
        try:
            if not _is_batch_cert2_eligible(self, input_batch, grammar_output):
                self._nemochonk_draft_cert2_ctx = None
                if spec is not None:
                    spec._nemochonk_draft_cert2_ctx = None
                    spec._nemochonk_draft_all_greedy_pending = False
                return orig_sample(self, hidden_states, input_batch, grammar_output, *args, **kwargs)

            num_logit_rows = int(input_batch.logits_indices.shape[0])
            states = self.sampler.sampling_states
            idx_np = input_batch.idx_mapping_np
            temps_np = states.temperature.np[idx_np]
            min_ps_np = states.min_p.np[idx_np]
            needs_coupled_gumbel = bool(np.any((temps_np > 0.0) & (min_ps_np <= 0.0)))
            draft_all_greedy = bool(np.all(temps_np == 0.0))
            seeds_gpu = None
            pos_gpu = None
            if needs_coupled_gumbel:
                seeds_obj = getattr(states, "seeds", None)
                seeds_gpu = getattr(seeds_obj, "gpu", None) if seeds_obj is not None else None
                positions = getattr(input_batch, "positions", None)
                if seeds_gpu is None or positions is None:
                    self._nemochonk_draft_cert2_ctx = None
                    if spec is not None:
                        spec._nemochonk_draft_cert2_ctx = None
                        spec._nemochonk_draft_all_greedy_pending = False
                    return orig_sample(
                        self, hidden_states, input_batch, grammar_output, *args, **kwargs
                    )
                pos_gpu = positions[input_batch.logits_indices]

            ctx = Cert2SamplingContext(
                expanded_idx_mapping=input_batch.expanded_idx_mapping,
                temperature_gpu=states.temperature.gpu,
                min_p_gpu=states.min_p.gpu,
                num_logit_rows=num_logit_rows,
                seeds_gpu=seeds_gpu,
                pos_gpu=pos_gpu,
            )
            if (
                is_mtp_shared_cert2_enabled()
                and not needs_coupled_gumbel
                and getattr(input_batch, "idx_mapping", None) is not None
            ):
                draft_ctx = Cert2SamplingContext(
                    expanded_idx_mapping=input_batch.idx_mapping,
                    temperature_gpu=states.temperature.gpu,
                    min_p_gpu=states.min_p.gpu,
                    num_logit_rows=int(input_batch.num_reqs),
                )
                self._nemochonk_draft_cert2_ctx = draft_ctx
                if spec is not None:
                    spec._nemochonk_draft_cert2_ctx = draft_ctx
                    spec._nemochonk_draft_all_greedy_pending = draft_all_greedy
            else:
                self._nemochonk_draft_cert2_ctx = None
                if spec is not None:
                    spec._nemochonk_draft_cert2_ctx = None
                    spec._nemochonk_draft_all_greedy_pending = False

            if not args and not kwargs:
                greedy_fast = _try_greedy_top_tokens_sample(self, hidden_states, input_batch)
                if greedy_fast is not None:
                    return greedy_fast

            token = _ACTIVE_CERT2_CTX.set(ctx)
            try:
                return orig_sample(self, hidden_states, input_batch, grammar_output, *args, **kwargs)
            finally:
                _ACTIVE_CERT2_CTX.reset(token)
        finally:
            _IN_RUNNER_SAMPLE.reset(in_tok)

    wrapped_sample._spark_nemochonk_cert2_hook = True  # type: ignore[attr-defined]
    runner_cls.sample = wrapped_sample

    for propose_attr in ("propose_draft_token_ids", "propose_draft"):
        orig_propose = getattr(runner_cls, propose_attr, None)
        if orig_propose is not None and not getattr(orig_propose, "_spark_nemochonk_cert2_hook", False):

            def _make_wrapped_propose(fn: Any) -> Any:
                def wrapped_propose(self: Any, *args: Any, **kwargs: Any) -> Any:
                    draft_ctx = getattr(self, "_nemochonk_draft_cert2_ctx", None)
                    self._nemochonk_draft_cert2_ctx = None
                    if draft_ctx is None or not is_mtp_shared_cert2_enabled():
                        return fn(self, *args, **kwargs)
                    tok = _ACTIVE_CERT2_CTX.set(draft_ctx)
                    try:
                        return fn(self, *args, **kwargs)
                    finally:
                        _ACTIVE_CERT2_CTX.reset(tok)

                wrapped_propose._spark_nemochonk_cert2_hook = True  # type: ignore[attr-defined]
                return wrapped_propose

            setattr(runner_cls, propose_attr, _make_wrapped_propose(orig_propose))

    _RUNNER_SAMPLE_HOOK_INSTALLED = True
    return True


# ---------------------------------------------------------------------------
# Bit-Accurate IEEE-754 Outward-Rounded Reference Engine (Offline Proof & CPU Tests)
# ---------------------------------------------------------------------------


def trunc16_ru_np(scales: np.ndarray) -> np.ndarray:
    """Vectorized IEEE-754 upward truncation to 16 significand bits (low 8 mantissa bits 0)."""
    s32 = np.asarray(scales, dtype=np.float32)
    u = s32.view(np.uint32).copy()
    pos = s32 > 0.0
    rem = (u & np.uint32(0xFF)) != 0
    mask = pos & rem
    u[mask] = (u[mask] + np.uint32(0xFF)) & np.uint32(0xFFFFFF00)
    min_bits = np.uint32(0x04800000)  # exact 2^-118
    u = np.where((~pos) | (u < min_bits), min_bits, u)
    return u.view(np.float32)


def _ulps_up_f32(arr: np.ndarray, ulps: int = 1) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float32)
    for _ in range(ulps):
        out = np.nextafter(out, np.float32(np.inf), dtype=np.float32)
    return out


def _ulps_down_f32(arr: np.ndarray, ulps: int = 1) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float32)
    for _ in range(ulps):
        out = np.nextafter(out, np.float32(-np.inf), dtype=np.float32)
    return out


def reference_exact_fp32_dots(x_f32: np.ndarray, w_f32: np.ndarray) -> np.ndarray:
    """Batch-invariant 32-lane warp FP32 dot product matching `cert2_eval_bf12_survivors_kernel`."""
    x2 = np.atleast_2d(np.asarray(x_f32, dtype=np.float32))
    w2 = np.atleast_2d(np.asarray(w_f32, dtype=np.float32))
    m, k = x2.shape
    n = w2.shape[0]
    assert k % GROUP_K == 0
    kc = k // GROUP_K

    # Mirror `cert2_eval_bf12_survivors_kernel`: each of 32 lanes accumulates 4 quads per 128-col chunk in FP32.
    xv = x2.reshape(m, kc, 4, 32)
    wv = w2.reshape(n, kc, 4, 32)
    lane_acc = np.zeros((m, n, 32), dtype=np.float32)
    for kc_idx in range(kc):
        for quad in range(4):
            lane_acc = (
                lane_acc
                + xv[:, None, kc_idx, quad, :] * wv[None, :, kc_idx, quad, :]
            ).astype(np.float32)

    # Exact 5-step warp butterfly (`__shfl_down_sync` with offsets 16, 8, 4, 2, 1):
    for off in (16, 8, 4, 2, 1):
        lane_acc = (lane_acc[:, :, :off] + lane_acc[:, :, off : 2 * off]).astype(
            np.float32
        )
    out = lane_acc[:, :, 0]
    return out[0] if x_f32.ndim == 1 else out


@dataclass(frozen=True)
class ReferenceCert2Shard:
    """Offline/CPU IEEE-754 reference shard mirroring `csrc/cert2_lmhead.cu`."""

    w_bf16: Any  # torch.bfloat16 [N, K]
    q_w: np.ndarray  # int8 [N, K]
    s_w: np.ndarray  # float32 [N, G]
    rw_err: np.ndarray  # float32 [N, G]
    rw_hat_norm: np.ndarray  # float32 [N, G]
    vocab_start: int
    n_valid: int


def reference_pack_cert2_shard(
    w_bf16: Any, *, vocab_start: int = 0, n_valid: int | None = None
) -> ReferenceCert2Shard:
    """Pack `[N, K]` BF16 weight shard into exact outward-rounded `CERT=2` tables on CPU."""
    w_f32 = w_bf16.to(torch.float32).cpu().numpy()
    n, k = w_f32.shape
    assert k % GROUP_K == 0
    g = k // GROUP_K
    wg = w_f32.reshape(n, g, GROUP_K)

    amax = np.max(np.abs(wg), axis=-1)
    q_div_f64 = amax.astype(np.float64) / 127.0
    raw_div_ru = q_div_f64.astype(np.float32)
    raw_div_ru = np.where(
        raw_div_ru.astype(np.float64) < q_div_f64,
        _ulps_up_f32(raw_div_ru, 1),
        raw_div_ru,
    )
    s_w = trunc16_ru_np(raw_div_ru)  # [N, G]

    qf = np.rint(wg / s_w[:, :, None])
    q_w_g = np.clip(qf, -127, 127).astype(np.int8)
    # 0-ULP exact in FP32!
    w_hat = (s_w[:, :, None].astype(np.float32) * q_w_g.astype(np.float32)).astype(
        np.float32
    )

    wd = wg.astype(np.float64)
    whd = w_hat.astype(np.float64)
    ed = wd - whd

    u_fp32 = 2.0**-23  # 1.1920928955078125e-7 (FLT_EPSILON, matching csrc/cert2_lmhead.cu)
    ku = float(k) * u_fp32
    gamma_k = ku / (1.0 - ku)

    err_f64 = np.sqrt(np.sum(ed * ed, axis=-1)) + gamma_k * np.sqrt(
        np.sum(wd * wd, axis=-1)
    )
    what_f64 = np.sqrt(np.sum(whd * whd, axis=-1))

    # Emulate `__double2float_ru`: convert to float32 and step 1 ULP toward +inf if rounded down.
    rw_err = err_f64.astype(np.float32)
    rw_err = np.where(rw_err.astype(np.float64) < err_f64, _ulps_up_f32(rw_err, 1), rw_err)

    rw_hat = what_f64.astype(np.float32)
    rw_hat = np.where(rw_hat.astype(np.float64) < what_f64, _ulps_up_f32(rw_hat, 1), rw_hat)

    return ReferenceCert2Shard(
        w_bf16=w_bf16,
        q_w=q_w_g.reshape(n, k),
        s_w=s_w,
        rw_err=rw_err,
        rw_hat_norm=rw_hat,
        vocab_start=int(vocab_start),
        n_valid=int(n if n_valid is None else n_valid),
    )


def reference_screen_and_gather_tp(
    x_bf16: Any,
    shards: Sequence[ReferenceCert2Shard],
    temps: Sequence[float],
    min_ps: Sequence[float],
    *,
    org_vocab_size: int,
    s_cap: int = 512,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Run multi-rank `CERT=2` outward-rounded screening on CPU; return `(logits, ub_all, lb_all, stats)`."""
    x_f32 = x_bf16.to(torch.float32).cpu().numpy()
    m, k = x_f32.shape
    g = k // GROUP_K
    xg = x_f32.reshape(m, g, GROUP_K)

    amax_x = np.max(np.abs(xg), axis=-1)
    s_x = trunc16_ru_np(_ulps_up_f32(amax_x / np.float32(127.0), 1))
    q_x_g = np.clip(np.rint(xg / s_x[:, :, None]), -127, 127).astype(np.int8)
    x_hat = (s_x[:, :, None] * q_x_g.astype(np.float32)).astype(np.float32)

    # Outward-rounded activation group L2 norms (matching `G` sequential `__fadd_ru` + `__fsqrt_ru`).
    xd = xg.astype(np.float64)
    xhd = x_hat.astype(np.float64)
    nx_f64 = np.sqrt(np.sum(xd * xd, axis=-1))
    ne_f64 = np.sqrt(np.sum((xd - xhd) ** 2, axis=-1))
    norm_x = _ulps_up_f32(nx_f64.astype(np.float32), 2)
    norm_err_x = _ulps_up_f32(ne_f64.astype(np.float32), 2)

    ub_shards: list[np.ndarray] = []
    lb_shards: list[np.ndarray] = []
    local_lb_maxes: list[np.ndarray] = []

    for sh in shards:
        n = sh.q_w.shape[0]
        # Exact int32 group dot products [M, G, N]:
        qx_i32 = q_x_g.astype(np.int32)  # [M, G, 128]
        qw_i32 = sh.q_w.reshape(n, g, GROUP_K).astype(np.int32)  # [N, G, 128]
        dots = np.einsum("mgc,ngc->mgn", qx_i32, qw_i32, dtype=np.int32)  # exact int32!
        dots_f32 = dots.astype(np.float32)  # 0-ULP exact (|dots| <= 2,064,512 < 2^24)

        sc_f64 = s_x[:, :, None].astype(np.float64) * sh.s_w.T[None, :, :].astype(np.float64)
        term_f64 = dots_f32.astype(np.float64) * sc_f64
        rad_f64 = (
            norm_x[:, :, None].astype(np.float64) * sh.rw_err.T[None, :, :].astype(np.float64)
            + norm_err_x[:, :, None].astype(np.float64) * sh.rw_hat_norm.T[None, :, :].astype(np.float64)
        )

        # Account for G=44 sequential directed-rounded FP32 additions (`<= G + 2` ULPs).
        ub_s = _ulps_up_f32(
            np.sum(term_f64 + rad_f64, axis=1).astype(np.float32), g + 3
        ) + np.float32(SUBNORM_SLACK_F32)
        lb_s = _ulps_down_f32(
            np.sum(term_f64 - rad_f64, axis=1).astype(np.float32), g + 3
        ) - np.float32(SUBNORM_SLACK_F32)

        if sh.n_valid < n:
            ub_s[:, sh.n_valid :] = -np.inf
            lb_s[:, sh.n_valid :] = -np.inf

        ub_shards.append(ub_s)
        lb_shards.append(lb_s)
        local_lb_maxes.append(np.max(lb_s, axis=-1))

    global_lb_star = np.max(np.stack(local_lb_maxes, axis=0), axis=0)  # [M]

    overflow = False
    packets: list[list[list[tuple[int, float]]]] = []
    total_survivors = 0

    for sh, ub_s in zip(shards, ub_shards):
        rank_pkts: list[list[tuple[int, float]]] = []
        w_exact = sh.w_bf16.to(torch.float32).cpu().numpy()
        for row_m in range(m):
            t_val = float(temps[row_m])
            mp_val = float(min_ps[row_m])
            lbs = float(global_lb_star[row_m])
            ub_row = ub_s[row_m, : sh.n_valid]

            if t_val <= 0.0:
                mask = ub_row >= np.float32(lbs)
            else:
                eps8 = np.float32(8.0 * (2.0**-24))
                tiny = np.float32(1.0e-37)
                q_lo = np.float32(lbs) / np.float32(t_val)
                q_lo = _ulps_down_f32(q_lo - (eps8 * np.abs(q_lo) + tiny), 2)
                lmp = np.float32(math.log(mp_val))
                lmp_lo = _ulps_down_f32(lmp - (eps8 * np.abs(lmp) + tiny), 2)
                cutoff_lo = _ulps_down_f32(q_lo + lmp_lo, 2)

                q_hi = ub_row / np.float32(t_val)
                q_hi = _ulps_up_f32(q_hi + (eps8 * np.abs(q_hi) + tiny), 2)
                mask = q_hi >= cutoff_lo

            idxs = np.flatnonzero(mask)
            total_survivors += int(idxs.size)
            if idxs.size > s_cap:
                overflow = True
                rank_pkts.append([])
            else:
                # Evaluate exact batch-invariant 32-lane warp FP32 dot product on surviving rows only.
                exact_vals = (
                    reference_exact_fp32_dots(x_f32[row_m], w_exact[idxs])
                    if idxs.size > 0
                    else np.empty((0,), dtype=np.float32)
                )
                rank_pkts.append(
                    [
                        (sh.vocab_start + int(i), float(np.float32(v)))
                        for i, v in zip(idxs, exact_vals)
                    ]
                )
        packets.append(rank_pkts)

    ub_full = np.concatenate(ub_shards, axis=-1)[:, :org_vocab_size]
    lb_full = np.concatenate(lb_shards, axis=-1)[:, :org_vocab_size]

    if overflow:
        # Rank-symmetric full-vocab fallback.
        full_parts = [
            reference_exact_fp32_dots(x_f32, sh.w_bf16.to(torch.float32).cpu().numpy())
            for sh in shards
        ]
        logits_out = np.concatenate(full_parts, axis=-1)[:, :org_vocab_size]
    else:
        logits_out = np.full((m, org_vocab_size), -np.inf, dtype=np.float32)
        for rank_pkts in packets:
            for row_m, entries in enumerate(rank_pkts):
                for gid, val in entries:
                    if gid < org_vocab_size:
                        logits_out[row_m, gid] = np.float32(val)

    return (
        logits_out,
        ub_full,
        lb_full,
        {
            "overflow": overflow,
            "total_survivors": total_survivors,
            "mean_survivors_per_row": total_survivors / max(1, m),
        },
    )


def reference_pack_gathered_packets(
    rank_entries: Sequence[Sequence[Sequence[tuple[int, float]]]],
    *,
    s_cap: int,
    rank_overflows: Sequence[bool] | None = None,
) -> np.ndarray:
    """Pack `[(gid, float32_logit), ...]` per `(rank, row_m)` into exact `[tp_size, 1 + M + M * s_cap]` int64 packets."""
    tp_size = len(rank_entries)
    assert tp_size > 0
    m = len(rank_entries[0])
    pkt_words = 1 + m + m * s_cap
    buf = np.zeros((tp_size, pkt_words), dtype=np.int64)
    u32_view = buf.view(np.uint32)  # [tp_size, 2 * pkt_words] little-endian

    for r, rows in enumerate(rank_entries):
        assert len(rows) == m
        ovf = bool(rank_overflows[r]) if rank_overflows is not None else False
        for row_m, entries in enumerate(rows):
            if len(entries) > s_cap:
                ovf = True
            cnt = min(len(entries), s_cap)
            u32_view[r, 2 * (1 + row_m)] = np.uint32(cnt)
            for slot in range(cnt):
                gid, val = entries[slot]
                val_u32 = np.float32(val).view(np.uint32)
                base_w = 1 + m + row_m * s_cap + slot
                u32_view[r, 2 * base_w] = np.uint32(gid)
                u32_view[r, 2 * base_w + 1] = val_u32
        if ovf:
            u32_view[r, 0] = np.uint32(1)
    return buf


def reference_cert2_packet_argmax(
    gathered_packets: np.ndarray,
    *,
    m: int,
    org_vocab_size: int,
    s_cap: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Reference CPU model of `cert2_packet_argmax_kernel` returning `(argmax_ids, max_logits, overflow)`."""
    pkts = np.ascontiguousarray(gathered_packets, dtype=np.int64)
    tp_size, pkt_words = pkts.shape
    assert pkt_words == 1 + m + m * s_cap
    u32_view = pkts.view(np.uint32)

    if np.any(u32_view[:, 0] != 0):
        return (
            np.full((m,), -1, dtype=np.int64),
            np.full((m,), -np.inf, dtype=np.float32),
            1,
        )

    argmax_out = np.full((m,), -1, dtype=np.int64)
    max_val_out = np.full((m,), -np.inf, dtype=np.float32)
    any_invalid = 0

    for row_m in range(m):
        best_gid = -1
        best_val = np.float32(-np.inf)
        bad_cnt = False
        for r in range(tp_size):
            cnt = int(np.int32(u32_view[r, 2 * (1 + row_m)]))
            if cnt < 0 or cnt > s_cap:
                bad_cnt = True
                break
            for slot in range(cnt):
                base_w = 1 + m + row_m * s_cap + slot
                gid = int(u32_view[r, 2 * base_w])
                val = u32_view[r, 2 * base_w + 1].view(np.float32)
                if 0 <= gid < org_vocab_size and not np.isnan(val):
                    if (
                        best_gid < 0
                        or (val > best_val)
                        or (val == best_val and gid < best_gid)
                    ):
                        best_val = val
                        best_gid = gid
        if bad_cnt or best_gid < 0:
            any_invalid = 1
        else:
            argmax_out[row_m] = best_gid
            max_val_out[row_m] = best_val

    return argmax_out, max_val_out, any_invalid


def reference_philox_randint64(seed: int, offset: int) -> np.uint32:
    """Bit-exact Triton 3.5/3.7 `tl.randint(int64_seed, int64_offset)` (10-round Philox4x32)."""
    key = int(seed) & 0xFFFFFFFFFFFFFFFF
    off = int(offset) & 0xFFFFFFFFFFFFFFFF
    c0 = np.uint32(off & 0xFFFFFFFF)
    c1 = np.uint32((off >> 32) & 0xFFFFFFFF)
    c2 = np.uint32(0)
    c3 = np.uint32(0)
    k0 = np.uint32(key & 0xFFFFFFFF)
    k1 = np.uint32((key >> 32) & 0xFFFFFFFF)
    m0 = np.uint64(0xCD9E8D57)
    m1 = np.uint64(0xD2511F53)
    w0 = np.uint32(0x9E3779B9)
    w1 = np.uint32(0xBB67AE85)
    for _ in range(10):
        a = np.uint64(c0)
        b = np.uint64(c2)
        p0 = m0 * b
        p1 = m1 * a
        c0 = np.uint32((p0 >> np.uint64(32)) ^ np.uint64(c1) ^ np.uint64(k0))
        c2 = np.uint32((p1 >> np.uint64(32)) ^ np.uint64(c3) ^ np.uint64(k1))
        c1 = np.uint32(p0 & np.uint64(0xFFFFFFFF))
        c3 = np.uint32(p1 & np.uint64(0xFFFFFFFF))
        k0 = np.uint32((np.uint64(k0) + np.uint64(w0)) & np.uint64(0xFFFFFFFF))
        k1 = np.uint32((np.uint64(k1) + np.uint64(w1)) & np.uint64(0xFFFFFFFF))
    return c0


def reference_philox_randint32_vec(word_seed: np.uint32, cols: np.ndarray) -> np.ndarray:
    """Vectorized Triton `tl.randint(uint32_word_seed, int32_cols)` (10-round Philox4x32)."""
    c0 = np.asarray(cols, dtype=np.uint32).copy()
    c1 = np.zeros_like(c0, dtype=np.uint32)
    c2 = np.zeros_like(c0, dtype=np.uint32)
    c3 = np.zeros_like(c0, dtype=np.uint32)
    k0 = np.uint64(np.uint32(word_seed))
    k1 = np.uint64(0)
    m0 = np.uint64(0xCD9E8D57)
    m1 = np.uint64(0xD2511F53)
    w0 = np.uint64(0x9E3779B9)
    w1 = np.uint64(0xBB67AE85)
    mask32 = np.uint64(0xFFFFFFFF)
    for _ in range(10):
        a = c0.astype(np.uint64)
        b = c2.astype(np.uint64)
        p0 = m0 * b
        p1 = m1 * a
        c0 = (((p0 >> np.uint64(32)) ^ c1.astype(np.uint64) ^ k0) & mask32).astype(
            np.uint32
        )
        c2 = (((p1 >> np.uint64(32)) ^ c3.astype(np.uint64) ^ k1) & mask32).astype(
            np.uint32
        )
        c1 = (p0 & mask32).astype(np.uint32)
        c3 = (p1 & mask32).astype(np.uint32)
        k0 = (k0 + w0) & mask32
        k1 = (k1 + w1) & mask32
    return c0


def reference_philox_gumbel_noise(
    word_seed: np.uint32, cols: np.ndarray
) -> np.ndarray:
    """Vectorized FP32 Gumbel noise `-log(-log1p(-u))` matching `gumbel.py`."""
    words = reference_philox_randint32_vec(word_seed, cols).view(np.int32)
    x = np.where(words < 0, -words - np.int32(1), words).astype(np.float32)
    scale = np.uint32(0x2FFFFFFF).view(np.float32)  # 4.6566127342e-10f
    u = np.maximum((x * scale).astype(np.float32), scale)
    return (-np.log(-np.log1p(-u.astype(np.float64)))).astype(np.float32)


def reference_coupled_gumbel_screen_and_gather_tp(
    x_bf16: Any,
    shards: Sequence[ReferenceCert2Shard],
    temps: Sequence[float],
    seeds: Sequence[int],
    positions: Sequence[int],
    *,
    org_vocab_size: int,
    s_cap: int = 512,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Run multi-rank Coupled Gumbel-Max (`T > 0, min_p == 0`) `CERT=2` screening on CPU.

    Returns `(logits_out, sampled_winners, stats)`.
    """
    _, ub_raw, lb_raw, _ = reference_screen_and_gather_tp(
        x_bf16,
        shards,
        [0.0] * len(temps),
        [0.0] * len(temps),
        org_vocab_size=org_vocab_size,
        s_cap=org_vocab_size,
    )
    x_f32 = x_bf16.to(torch.float32).cpu().numpy()
    m = x_f32.shape[0]
    eps16 = np.float32(16.0 * (2.0**-24))
    pad_floor = np.float32(1.0e-5)

    word_seeds = [
        reference_philox_randint64(int(seeds[r]), int(positions[r]))
        for r in range(m)
    ]

    local_lb_maxes: list[np.ndarray] = []
    shard_s_hi: list[np.ndarray] = []
    col_offset = 0
    for sh in shards:
        n_v = sh.n_valid
        s_hi_mat = np.full((m, n_v), -np.inf, dtype=np.float32)
        s_lo_max = np.full((m,), -np.inf, dtype=np.float32)
        gids = np.arange(sh.vocab_start, sh.vocab_start + n_v, dtype=np.int32)
        valid_gids = gids < org_vocab_size
        u_slice = ub_raw[:, col_offset : col_offset + n_v]
        l_slice = lb_raw[:, col_offset : col_offset + n_v]
        for row_m in range(m):
            t_val = np.float32(temps[row_m])
            if t_val <= 0.0:
                s_hi_mat[row_m, valid_gids] = u_slice[row_m, valid_gids]
                if np.any(valid_gids):
                    s_lo_max[row_m] = np.max(l_slice[row_m, valid_gids])
            else:
                g_noise = reference_philox_gumbel_noise(word_seeds[row_m], gids)
                q_hi = _ulps_up_f32(u_slice[row_m] / t_val, 2)
                pad_hi = eps16 * np.maximum(np.abs(u_slice[row_m]), np.abs(q_hi)) + pad_floor
                pad_g = eps16 * np.abs(g_noise) + pad_floor
                hi_row = _ulps_up_f32((q_hi + pad_hi) + g_noise + pad_g, 2)

                q_lo = _ulps_down_f32(l_slice[row_m] / t_val, 2)
                pad_lo = eps16 * np.maximum(np.abs(l_slice[row_m]), np.abs(q_lo)) + pad_floor
                lo_row = _ulps_down_f32((q_lo - pad_lo) + g_noise - pad_g, 2)

                s_hi_mat[row_m, valid_gids] = hi_row[valid_gids]
                if np.any(valid_gids):
                    s_lo_max[row_m] = np.max(lo_row[valid_gids])
        shard_s_hi.append(s_hi_mat)
        local_lb_maxes.append(s_lo_max)
        col_offset += n_v

    global_lb_star = np.max(np.stack(local_lb_maxes, axis=0), axis=0)

    overflow = False
    total_survivors = 0
    logits_out = np.full((m, org_vocab_size), -np.inf, dtype=np.float32)

    for sh, s_hi_mat in zip(shards, shard_s_hi):
        w_exact = sh.w_bf16.to(torch.float32).cpu().numpy()
        for row_m in range(m):
            idxs = np.flatnonzero(s_hi_mat[row_m] >= global_lb_star[row_m])
            total_survivors += int(idxs.size)
            if idxs.size > s_cap:
                overflow = True
            elif idxs.size > 0:
                exact_vals = reference_exact_fp32_dots(x_f32[row_m], w_exact[idxs])
                for i_loc, val in zip(idxs, exact_vals):
                    gid = sh.vocab_start + int(i_loc)
                    if gid < org_vocab_size:
                        logits_out[row_m, gid] = np.float32(val)

    if overflow:
        full_parts = [
            reference_exact_fp32_dots(x_f32, sh.w_bf16.to(torch.float32).cpu().numpy())
            for sh in shards
        ]
        logits_out = np.concatenate(full_parts, axis=-1)[:, :org_vocab_size]

    all_gids = np.arange(org_vocab_size, dtype=np.int32)
    winners = np.empty((m,), dtype=np.int64)
    for row_m in range(m):
        t_val = np.float32(temps[row_m])
        if t_val <= 0.0:
            winners[row_m] = int(np.argmax(logits_out[row_m]))
        else:
            g_noise = reference_philox_gumbel_noise(word_seeds[row_m], all_gids)
            scores = (logits_out[row_m] / t_val + g_noise).astype(np.float32)
            winners[row_m] = int(np.argmax(scores))

    return (
        logits_out,
        winners,
        {
            "overflow": overflow,
            "total_survivors": total_survivors,
            "mean_survivors_per_row": total_survivors / max(1, m),
        },
    )


__all__ = [
    "Cert2PackedHead",
    "Cert2SamplingContext",
    "GROUP_K",
    "ReferenceCert2Shard",
    "cert2_allgather_max_bytes",
    "cert2_effective_survivor_cap",
    "cert2_lib_path",
    "cert2_max_rows",
    "cert2_survivor_cap",
    "install_cert2_logits_processor_hook",
    "install_cert2_runner_sample_hook",
    "install_mtp_shared_cert2_hook",
    "is_cert2_coupled_gumbel_enabled",
    "is_cert2_lmhead_enabled",
    "is_free_bf16_lmhead_enabled",
    "is_mtp_shared_cert2_enabled",
    "load_cert2_lib",
    "maybe_free_untied_lm_head_weight",
    "pack_cert2_head_cuda",
    "reference_cert2_packet_argmax",
    "reference_coupled_gumbel_screen_and_gather_tp",
    "reference_exact_fp32_dots",
    "reference_pack_cert2_shard",
    "reference_pack_gathered_packets",
    "reference_philox_gumbel_noise",
    "reference_philox_randint32_vec",
    "reference_philox_randint64",
    "reference_screen_and_gather_tp",
    "trunc16_ru_np",
    "try_cert2_get_top_tokens",
    "try_cert2_screened_get_logits",
    "valid_vocab_rows_on_shard",
]
