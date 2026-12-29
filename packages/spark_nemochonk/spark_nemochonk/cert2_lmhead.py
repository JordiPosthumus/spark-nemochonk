# SPDX-License-Identifier: Apache-2.0
"""0-ULP Exact `CERT=2` Outward-Rounded 128-Col Group INT8 Screened `lm_head` + Free-BF16 Driver.

Implements:
1. Lazy post-drafter packing of untied `lm_head` into `BF12+CSR` (`0-ULP` lossless)
   plus optional `CERT=2` outward-rounded 128-column group INT8 screening tables,
   followed by freeing the duplicate `0.92 GiB/rank` BF16 `lm_head.weight` tensor
   into a 2-D `(0, K)` placeholder parameter.
2. `GPUModelRunner.sample` eager sampling-context propagation (`ContextVar`) so
   `LogitsProcessor._get_logits` knows when every request in the step uses greedy
   (`temperature == 0`) or `min_p > 0` (`temperature > 0, min_p > 0`) without
   logprobs, penalties, logit_bias, bad_words, or grammar masks.
3. Exact survivor-only `BF12+CSR` refinement and compact `(int32 id, float32 logit)`
   TP `all_gather` (`<256 KiB`, routed through SparkNet one-shot RDMA instead of
   `4.2–50.4 MiB` NCCL `all_gather`), with rank-symmetric full-vocab `BF12+CSR`
   fallback whenever any rank exceeds `VLLM_NEMOCHONK_CERT2_MAX_SURVIVORS` (`512`).
4. A bit-accurate IEEE-754 outward-rounded PyTorch/NumPy CPU reference engine for
   offline mathematical proof testing on macOS / non-CUDA hosts.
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


_ACTIVE_CERT2_CTX: contextvars.ContextVar[Cert2SamplingContext | None] = (
    contextvars.ContextVar("spark_nemochonk_cert2_ctx", default=None)
)


def is_cert2_lmhead_enabled() -> bool:
    return os.environ.get("VLLM_NEMOCHONK_LM_HEAD_CERT2", "1") == "1"


def is_free_bf16_lmhead_enabled() -> bool:
    return os.environ.get("VLLM_NEMOCHONK_FREE_BF16_LM_HEAD", "1") == "1"


def cert2_max_rows() -> int:
    return int(os.environ.get("VLLM_NEMOCHONK_CERT2_MAX_M", "4"))


def cert2_survivor_cap() -> int:
    return int(os.environ.get("VLLM_NEMOCHONK_CERT2_MAX_SURVIVORS", "1024"))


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
        if lib.cert2_abi_version() != 1:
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
    q_x: Any = None
    s_x: Any = None
    norm_x: Any = None
    norm_err_x: Any = None
    ub_buf: Any = None
    local_lb_max: Any = None
    survivor_rows: Any = None
    packet_buf: Any = None

    def ensure_workspace(self, m: int, s_cap: int, device: Any) -> None:
        need_m = max(int(m), self.ws_m_cap)
        pkt_words = 1 + m + m * s_cap
        if (
            self.q_x is not None
            and self.ws_m_cap >= m
            and self.survivor_rows is not None
            and int(self.survivor_rows.shape[0]) >= m * s_cap
            and self.packet_buf is not None
            and int(self.packet_buf.numel()) >= pkt_words
        ):
            return
        cap = max(need_m, 16)
        self.q_x = torch.empty((cap, self.k), dtype=torch.int8, device=device)
        self.s_x = torch.empty((cap, self.g), dtype=torch.float32, device=device)
        self.norm_x = torch.empty((cap, self.g), dtype=torch.float32, device=device)
        self.norm_err_x = torch.empty((cap, self.g), dtype=torch.float32, device=device)
        self.ub_buf = torch.empty((cap, self.n), dtype=torch.float32, device=device)
        self.local_lb_max = torch.empty((cap,), dtype=torch.float32, device=device)
        self.survivor_rows = torch.empty(
            (cap * s_cap,), dtype=torch.int32, device=device
        )
        self.packet_buf = torch.empty(
            (1, 1 + cap + cap * s_cap), dtype=torch.int64, device=device
        )
        self.ws_m_cap = cap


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
    if out_dtype != torch.float32:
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
    s_cap = cert2_survivor_cap()
    cert2_w.ensure_workspace(m, s_cap, dev)

    org_vocab_size = int(logits_processor.org_vocab_size)
    shard_indices = getattr(lm_head, "shard_indices", None)
    vocab_start = int(getattr(shard_indices, "org_vocab_start_index", 0))
    n_valid = valid_vocab_rows_on_shard(lm_head, org_vocab_size, cert2_w.n)
    tp_size = int(getattr(lm_head, "tp_size", 1))
    st = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)

    # Stage A + B: quantize activations & compute outward-rounded (UB, local_LB_max).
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
    exp_idx = ctx.expanded_idx_mapping
    max_num_reqs = min(
        int(ctx.temperature_gpu.shape[0]),
        int(ctx.min_p_gpu.shape[0]),
    )
    if int(exp_idx.shape[0]) < m or max_num_reqs <= 0:
        return None
    if exp_idx.dtype != torch.int64:
        exp_idx = exp_idx.to(torch.int64)
    exp_idx_c = exp_idx[:m].contiguous()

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

    # Stage D: compact SparkNet one-shot RDMA all_gather (<256 KiB) + scatter.
    gathered_pkt = (
        tensor_model_parallel_all_gather(local_pkt, dim=0)
        if tp_size > 1
        else local_pkt
    )
    if bool((gathered_pkt[:, 0] != 0).any().item()):
        # Rank-symmetric overflow (> s_cap survivors on at least one shard): fall back cleanly.
        return None

    logits_out = torch.full(
        (m, org_vocab_size),
        -float("inf"),
        dtype=torch.float32,
        device=dev,
    )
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
        raise RuntimeError(f"cert2_scatter_survivors failed with CUDA error {err}")
    return logits_out.reshape(*hidden_states.shape[:-1], org_vocab_size)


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
    return bool(np.all((temps == 0.0) | ((temps > 0.0) & (min_ps > 0.0))))


_RUNNER_SAMPLE_HOOK_INSTALLED = False


def install_cert2_runner_sample_hook() -> bool:
    """Wrap `GPUModelRunner.sample` to expose sampling parameters to `LogitsProcessor`."""
    global _RUNNER_SAMPLE_HOOK_INSTALLED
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
        if not _is_batch_cert2_eligible(self, input_batch, grammar_output):
            return orig_sample(self, hidden_states, input_batch, grammar_output, *args, **kwargs)

        num_logit_rows = int(input_batch.logits_indices.shape[0])
        states = self.sampler.sampling_states
        ctx = Cert2SamplingContext(
            expanded_idx_mapping=input_batch.expanded_idx_mapping,
            temperature_gpu=states.temperature.gpu,
            min_p_gpu=states.min_p.gpu,
            num_logit_rows=num_logit_rows,
        )
        token = _ACTIVE_CERT2_CTX.set(ctx)
        try:
            return orig_sample(self, hidden_states, input_batch, grammar_output, *args, **kwargs)
        finally:
            _ACTIVE_CERT2_CTX.reset(token)

    wrapped_sample._spark_nemochonk_cert2_hook = True  # type: ignore[attr-defined]
    runner_cls.sample = wrapped_sample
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
    raw_div_ru = _ulps_up_f32(amax / np.float32(127.0), 1)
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

    u_fp32 = 2.0**-24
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


__all__ = [
    "Cert2PackedHead",
    "Cert2SamplingContext",
    "GROUP_K",
    "ReferenceCert2Shard",
    "cert2_lib_path",
    "cert2_max_rows",
    "cert2_survivor_cap",
    "install_cert2_runner_sample_hook",
    "is_cert2_lmhead_enabled",
    "is_free_bf16_lmhead_enabled",
    "load_cert2_lib",
    "maybe_free_untied_lm_head_weight",
    "pack_cert2_head_cuda",
    "reference_exact_fp32_dots",
    "reference_pack_cert2_shard",
    "reference_screen_and_gather_tp",
    "trunc16_ru_np",
    "try_cert2_screened_get_logits",
    "valid_vocab_rows_on_shard",
]
