# SPDX-License-Identifier: Apache-2.0
"""Fused SM121 `SparknetDirectHandle` RoCEv2 `all_reduce` + 3-stream FP32 `WideResidual` + dual `RMSNorm`.

Integrates Christopher Owen's capture-invariant `SparknetDirectHandle`
(`dgx-spark-networking` v0.9.4+ patches `0001..0005`, Apache-2.0) directly into
Mistral 5 Flash / NemoChonk's 92 sublayer exits (`all_reduce_wide_residual.py`):
- Eliminates 92 separate RoCE `all_reduce` -> DRAM write -> `WideResidual` DRAM
  read round-trips per step (`0-ULP` rank-ordered `r = 0 .. world - 1` FP32 sum
  with single BF16 RNE rounding matching `SparknetOneShotAllReduce`).
- Overlaps cold `[M, 3 * 5632]` FP32 `residual_streams` DRAM loads with the
  `~18 us` ConnectX-7 200 GbE RDMA wire transfer via SM121 Programmatic
  Dependent Launch (`cudaLaunchAttributeProgrammaticStreamSerialization`).
- CUDA-graph capture invariant (`seq = counters[0] + 1` and `slot = seq & 1`
  computed on-device across replays, sharing the SparkNet epoch counter cleanly
  with non-fused collectives) and batch-invariant (`M = 1` vs `M > 1`).
"""

from __future__ import annotations

from collections.abc import Sequence
import contextlib
import ctypes
import logging
import os
from typing import Any

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover - controller hosts without PyTorch
    torch = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)


def is_fused_roce_wideresidual_enabled() -> bool:
    raw = os.environ.get("VLLM_NEMOCHONK_FUSED_ROCE_WIDERESIDUAL", "1")
    return raw.strip() not in ("0", "false", "off", "no", "")


def is_fused_roce_pdl_enabled() -> bool:
    raw = os.environ.get("VLLM_NEMOCHONK_FUSED_ROCE_PDL", "1")
    return raw.strip() not in ("0", "false", "off", "no", "")


def fused_roce_max_tokens() -> int:
    # 184 * 5632 * 2 = 2,072,576 B <= 2,097,152 B (SPARKNET_ROCE_ALLREDUCE_DISPATCH_MAX_BYTES).
    return int(os.environ.get("VLLM_NEMOCHONK_FUSED_ROCE_MAX_TOKENS", "184"))


def fused_roce_lib_path() -> str:
    return os.environ.get(
        "VLLM_NEMOCHONK_FUSED_ROCE_LIB",
        "/opt/spark-nemochonk/libfused_roce_wideresidual.so",
    )


_FRWR_LIB: ctypes.CDLL | None = None
_FRWR_LIB_LOADED = False


def load_fused_roce_wr_lib() -> ctypes.CDLL | None:
    """Load `/opt/spark-nemochonk/libfused_roce_wideresidual.so` once if present."""
    global _FRWR_LIB, _FRWR_LIB_LOADED
    if _FRWR_LIB_LOADED:
        return _FRWR_LIB
    _FRWR_LIB_LOADED = True
    path = fused_roce_lib_path()
    if not os.path.isfile(path):
        return None
    try:
        lib = ctypes.CDLL(path)
        lib.frwr_abi_version.argtypes = []
        lib.frwr_abi_version.restype = ctypes.c_int
        if lib.frwr_abi_version() != 1:
            logger.warning("[fused_roce_wideresidual] ABI mismatch in %s", path)
            return None

        vp = ctypes.c_void_p
        ci = ctypes.c_int
        ci64 = ctypes.c_int64
        cu64 = ctypes.c_uint64
        cf = ctypes.c_float

        lib.fused_roce_wideresidual_launch.argtypes = [
            vp, cu64, ci64, ci64, ci64, ci64, ci64,
            ci, ci, ci, ci, ci, ci, ci, ci, ci, ci, ci, ci, ci,
            vp, vp, vp, vp, vp, cf,
            vp, vp, cf, ci,
            vp, vp, cf, ci, ci,
            vp, vp, vp,
            ci, ci, ci, vp,
        ]
        lib.fused_roce_wideresidual_launch.restype = ci
        _FRWR_LIB = lib
        return lib
    except OSError as exc:
        logger.warning("[fused_roce_wideresidual] failed to load %s: %s", path, exc)
        return None


def _resolve_tp_sparknet_comm() -> Any | None:
    """Return active TP `SparknetOneShotAllReduce` instance if DirectHandle-capable."""
    with contextlib.suppress(Exception):
        from vllm.distributed import get_tp_group
        from vllm.distributed.parallel_state import model_parallel_is_initialized

        if not model_parallel_is_initialized():
            return None
        tp_group = get_tp_group()
        if tp_group.world_size <= 1 or tp_group.world_size > 8:
            return None
        dev_comm = getattr(tp_group, "device_communicator", None)
        roce_comm = getattr(dev_comm, "roce_ar_comm", None)
        sparknet_comm = getattr(roce_comm, "_sparknet_comm", None)
        if sparknet_comm is None:
            return None
        if (
            callable(getattr(sparknet_comm, "direct_handle", None))
            and callable(getattr(sparknet_comm, "prepare_direct_op", None))
            and callable(getattr(sparknet_comm, "finish_direct_op", None))
        ):
            return sparknet_comm
    return None


def is_fused_roce_wideresidual_active(
    hidden_size: int,
    *,
    tp_size: int | None = None,
    dcp_size: int = 1,
) -> bool:
    """Return True when SM121 SparkNet direct RDMA + WideResidual fusion is eligible."""
    if not is_fused_roce_wideresidual_enabled():
        return False
    if torch is None or not torch.cuda.is_available():
        return False
    if hidden_size <= 0 or hidden_size > 8192 or (hidden_size % 8) != 0:
        return False
    if tp_size is not None:
        if tp_size <= 1 or tp_size > 8:
            return False
        if dcp_size not in (1, tp_size):
            return False
    with contextlib.suppress(Exception):
        import vllm.envs as envs

        if bool(getattr(envs, "VLLM_BATCH_INVARIANT", False)):
            return False
    if load_fused_roce_wr_lib() is None:
        return False
    comm = _resolve_tp_sparknet_comm()
    if comm is None:
        return False
    return comm.direct_handle() is not None


def warmup_fused_roce_wideresidual(
    *,
    hidden_size: int,
    num_streams: int,
) -> bool:
    """Verify AoT `.so` + `SparknetDirectHandle` readiness before model layer construction."""
    if num_streams != 3 or not is_fused_roce_wideresidual_enabled():
        return False
    lib = load_fused_roce_wr_lib()
    comm = _resolve_tp_sparknet_comm()
    handle = comm.direct_handle() if comm is not None else None
    if lib is None or handle is None:
        return False
    logger.info(
        "Initialized fused SM121 SparkNet RoCE + 3-stream FP32 WideResidual + dual RMSNorm "
        "(world=%d, rank=%d, hidden=%d, streams=%d, ring4=%s, lanes=%d, pdl=%s, max_tokens=%d).",
        int(handle.world),
        int(handle.rank),
        int(hidden_size),
        int(num_streams),
        bool(handle.ring4),
        int(handle.lanes),
        is_fused_roce_pdl_enabled(),
        fused_roce_max_tokens(),
    )
    return True


def try_fused_roce_wide_write_read_rms_norm(
    *,
    streams: Any,
    update: Any,
    extra_update: Any,
    write_logit: Any,
    retention_logit: Any,
    max_forget: float,
    read_logit: Any,
    weight: Any,
    eps: float,
    store_normed: bool,
    quantize: bool,
    read_logit2: Any,
    weight2: Any,
    eps2: float,
    store_normed2: bool,
    quantize2: bool,
    alloc_outputs_fn: Any,
    comm_override: Any = None,
) -> Any | None:
    """Execute fused SparkNet RoCE all-reduce + FP32 3-stream WideResidual + dual RMSNorm, or return None to fall back."""
    if not is_fused_roce_wideresidual_enabled() or torch is None:
        return None
    if update is None or write_logit is None or retention_logit is None:
        return None
    read2 = read_logit2 is not None
    if quantize or (read2 and quantize2):
        return None

    num_tokens, width = int(streams.shape[0]), int(streams.shape[1])
    hidden_size = int(weight.shape[0])
    if (
        num_tokens <= 0
        or num_tokens > fused_roce_max_tokens()
        or hidden_size <= 0
        or hidden_size > 8192
        or (hidden_size % 8) != 0
        or width != 3 * hidden_size
    ):
        return None

    if (
        not streams.is_cuda
        or streams.dtype != torch.float32
        or not streams.is_contiguous()
        or update.dtype != torch.bfloat16
        or not update.is_contiguous()
        or tuple(update.shape) != (num_tokens, hidden_size)
        or weight.dtype != torch.bfloat16
        or not weight.is_contiguous()
        or write_logit.dtype != torch.float32
        or not write_logit.is_contiguous()
        or retention_logit.dtype != torch.float32
        or not retention_logit.is_contiguous()
        or read_logit.dtype != torch.float32
        or not read_logit.is_contiguous()
    ):
        return None

    if extra_update is not None and (
        extra_update.dtype != torch.bfloat16
        or not extra_update.is_contiguous()
        or tuple(extra_update.shape) != (num_tokens, hidden_size)
    ):
        return None

    if read2 and (
        weight2 is None
        or weight2.dtype != torch.bfloat16
        or not weight2.is_contiguous()
        or tuple(weight2.shape) != (hidden_size,)
        or read_logit2.dtype != torch.float32
        or not read_logit2.is_contiguous()
    ):
        return None

    lib = load_fused_roce_wr_lib()
    if lib is None:
        return None
    comm = comm_override if comm_override is not None else _resolve_tp_sparknet_comm()
    if comm is None:
        return None

    nbytes = num_tokens * hidden_size * 2
    handle = comm.prepare_direct_op(nbytes)
    if handle is None:
        return None

    outputs = alloc_outputs_fn(
        streams,
        update,
        extra_update,
        write_logit,
        retention_logit,
        max_forget,
        read_logit,
        weight,
        eps,
        store_normed,
        quantize,
        read_logit2,
        weight2,
        eps2,
        store_normed2,
        quantize2,
    )
    new_streams, out1, _q1, _s1, out2, _q2, _s2 = outputs

    enable_pdl = 1 if (is_fused_roce_pdl_enabled() and tuple(torch.cuda.get_device_capability(streams.device)) >= (9, 0)) else 0
    st = ctypes.c_void_p(torch.cuda.current_stream(streams.device).cuda_stream)

    err = lib.fused_roce_wideresidual_launch(
        ctypes.c_void_p(handle.counters.data_ptr()),
        ctypes.c_uint64(int(handle.region_base)),
        ctypes.c_int64(int(handle.recv_off)),
        ctypes.c_int64(int(handle.flag_off)),
        ctypes.c_int64(int(handle.send_off)),
        ctypes.c_int64(int(handle.ctrl_off)),
        ctypes.c_int64(int(handle.slot_bytes)),
        int(handle.stage_idx),
        int(handle.tail_idx),
        int(handle.rung_idx),
        int(handle.arrival_idx),
        int(handle.poller_idx),
        int(handle.rank),
        int(handle.world),
        int(handle.single_lane_max_bytes),
        1 if bool(handle.ring4) else 0,
        int(handle.lanes),
        int(handle.neighbor_lanes),
        int(handle.slots),
        int(handle.flag_stride),
        ctypes.c_void_p(streams.data_ptr()),
        ctypes.c_void_p(update.data_ptr()),
        ctypes.c_void_p(extra_update.data_ptr()) if extra_update is not None else ctypes.c_void_p(0),
        ctypes.c_void_p(write_logit.data_ptr()),
        ctypes.c_void_p(retention_logit.data_ptr()),
        ctypes.c_float(float(max_forget)),
        ctypes.c_void_p(read_logit.data_ptr()),
        ctypes.c_void_p(weight.data_ptr()),
        ctypes.c_float(float(eps)),
        1 if store_normed else 0,
        ctypes.c_void_p(read_logit2.data_ptr()) if read2 else ctypes.c_void_p(0),
        ctypes.c_void_p(weight2.data_ptr()) if (read2 and weight2 is not None) else ctypes.c_void_p(0),
        ctypes.c_float(float(eps2) if read2 else 0.0),
        1 if read2 else 0,
        1 if (read2 and store_normed2) else 0,
        ctypes.c_void_p(new_streams.data_ptr()),
        ctypes.c_void_p(out1.data_ptr()) if store_normed else ctypes.c_void_p(0),
        ctypes.c_void_p(out2.data_ptr()) if (read2 and store_normed2) else ctypes.c_void_p(0),
        num_tokens,
        hidden_size,
        enable_pdl,
        st,
    )
    comm.finish_direct_op()
    if err != 0:
        fail_msg = None
        fail_fn = getattr(comm, "failure", None)
        if callable(fail_fn):
            with contextlib.suppress(Exception):
                fail_msg = fail_fn()
        raise RuntimeError(
            fail_msg or f"fused_roce_wideresidual_launch failed with CUDA error {err}"
        )
    return outputs


_HOOK_INSTALLED = False


def install_fused_roce_wideresidual_hook() -> bool:
    """Overlay `all_reduce_wide_residual` functions if already imported."""
    global _HOOK_INSTALLED
    if _HOOK_INSTALLED:
        return True
    try:
        from vllm.models.mistral.mistral_large5.nvidia import (
            all_reduce_wide_residual as ar_wr,
        )
    except ImportError:
        return False

    orig_enabled = ar_wr.is_fused_allreduce_wide_residual_enabled
    orig_warmup = ar_wr.warmup_fused_allreduce_wide_residual
    orig_op = ar_wr._fused_allreduce_wide_write_read_rms_norm

    if getattr(orig_op, "_spark_nemochonk_roce_wr_hook", False):
        _HOOK_INSTALLED = True
        return True

    def wrapped_enabled(
        hidden_size: int, *, tp_size: int | None = None, dcp_size: int = 1
    ) -> bool:
        if is_fused_roce_wideresidual_active(
            hidden_size, tp_size=tp_size, dcp_size=dcp_size
        ):
            return True
        return orig_enabled(hidden_size, tp_size=tp_size, dcp_size=dcp_size)

    def wrapped_warmup(
        *, hidden_size: int, num_streams: int, has_mxfp8: bool = True
    ) -> bool:
        if warmup_fused_roce_wideresidual(
            hidden_size=hidden_size, num_streams=num_streams
        ):
            return True
        return orig_warmup(
            hidden_size=hidden_size, num_streams=num_streams, has_mxfp8=has_mxfp8
        )

    def wrapped_op(
        streams: Any,
        update: Any,
        extra_update: Any,
        write_logit: Any,
        retention_logit: Any,
        max_forget: float,
        read_logit: Any,
        weight: Any,
        eps: float,
        store_normed: bool,
        quantize: bool,
        read_logit2: Any,
        weight2: Any,
        eps2: float,
        store_normed2: bool,
        quantize2: bool,
    ) -> Any:
        out = try_fused_roce_wide_write_read_rms_norm(
            streams=streams,
            update=update,
            extra_update=extra_update,
            write_logit=write_logit,
            retention_logit=retention_logit,
            max_forget=max_forget,
            read_logit=read_logit,
            weight=weight,
            eps=eps,
            store_normed=store_normed,
            quantize=quantize,
            read_logit2=read_logit2,
            weight2=weight2,
            eps2=eps2,
            store_normed2=store_normed2,
            quantize2=quantize2,
            alloc_outputs_fn=ar_wr._fused_wide_write_read_rms_norm_fake,
        )
        if out is not None:
            return out
        return orig_op(
            streams,
            update,
            extra_update,
            write_logit,
            retention_logit,
            max_forget,
            read_logit,
            weight,
            eps,
            store_normed,
            quantize,
            read_logit2,
            weight2,
            eps2,
            store_normed2,
            quantize2,
        )

    wrapped_op._spark_nemochonk_roce_wr_hook = True  # type: ignore[attr-defined]
    ar_wr.is_fused_allreduce_wide_residual_enabled = wrapped_enabled
    ar_wr.warmup_fused_allreduce_wide_residual = wrapped_warmup
    ar_wr._fused_allreduce_wide_write_read_rms_norm = wrapped_op
    _HOOK_INSTALLED = True
    return True


# ---------------------------------------------------------------------------
# Offline Bit-Exact IEEE-754 `0-ULP` Reference Model (Unfused RoCE + WideResidual + Dual RMSNorm)
# ---------------------------------------------------------------------------


def _f32_to_bf16_u16_rne(arr_f32: np.ndarray) -> np.ndarray:
    """Exact IEEE-754 round-to-nearest-even binary32 -> bfloat16 uint16 bits."""
    u = np.ascontiguousarray(arr_f32, dtype=np.float32).view(np.uint32).copy()
    finite_or_inf = (u & np.uint32(0x7FFFFFFF)) <= np.uint32(0x7F800000)
    lsb = (u >> np.uint32(16)) & np.uint32(1)
    rounded = (u + np.uint32(0x7FFF) + lsb) >> np.uint32(16)
    nan_bits = (u >> np.uint32(16)) | np.uint32(0x0040)
    return np.where(finite_or_inf, rounded, nan_bits).astype(np.uint16)


def _bf16_u16_to_f32(arr_u16: np.ndarray) -> np.ndarray:
    u32 = np.asarray(arr_u16, dtype=np.uint32) << np.uint32(16)
    return u32.view(np.float32)


def _tree_sum_rmsnorm_x2(x_f32: np.ndarray) -> np.ndarray:
    """Exact CTA warp-butterfly sum-of-squares matching `fused_roce_wideresidual_*_consumer_kernel`."""
    m, h = x_f32.shape
    x2 = (x_f32.astype(np.float32) * x_f32.astype(np.float32)).astype(np.float32)
    if h == 5632:
        # 704 threads (22 warps x 32 lanes) x 8 contiguous elements per thread:
        packs = x2.reshape(m, 22, 32, 8)
        tsum = packs[:, :, :, 0].copy()
        for i in range(1, 8):
            tsum = (tsum + packs[:, :, :, i]).astype(np.float32)
        for off in (16, 8, 4, 2, 1):
            tsum[:, :, :off] = (tsum[:, :, :off] + tsum[:, :, off : 2 * off]).astype(np.float32)
        wsum = np.zeros((m, 32), dtype=np.float32)
        wsum[:, :22] = tsum[:, :, 0]
        for off in (16, 8, 4, 2, 1):
            wsum[:, :off] = (wsum[:, :off] + wsum[:, off : 2 * off]).astype(np.float32)
        return wsum[:, 0]

    # General 256-thread (8 warps x 32 lanes) multi-trip reduction:
    num_packs = h // 8
    packs = x2.reshape(m, num_packs, 8)
    tsum_flat = np.zeros((m, 256), dtype=np.float32)
    for p in range(num_packs):
        tid = p & 255
        ps = packs[:, p, 0].copy()
        for i in range(1, 8):
            ps = (ps + packs[:, p, i]).astype(np.float32)
        tsum_flat[:, tid] = (tsum_flat[:, tid] + ps).astype(np.float32)
    tsum = tsum_flat.reshape(m, 8, 32)
    for off in (16, 8, 4, 2, 1):
        tsum[:, :, :off] = (tsum[:, :, :off] + tsum[:, :, off : 2 * off]).astype(np.float32)
    wsum = tsum[:, :, 0].copy()
    for off in (4, 2, 1):
        wsum[:, :off] = (wsum[:, :off] + wsum[:, off : 2 * off]).astype(np.float32)
    return wsum[:, 0]


def reference_unfused_roce_wideresidual(
    streams_f32: np.ndarray,
    rank_updates_bf16_u16: Sequence[np.ndarray],
    write_logit_f32: np.ndarray,
    retention_logit_f32: np.ndarray,
    max_forget: float,
    read_logit1_f32: np.ndarray,
    weight1_bf16_u16: np.ndarray,
    eps1: float,
    *,
    extra_update_bf16_u16: np.ndarray | None = None,
    read_logit2_f32: np.ndarray | None = None,
    weight2_bf16_u16: np.ndarray | None = None,
    eps2: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Exact unfused reference:
    1) `SparknetOneShotAllReduce` rank-ordered (`r = 0 .. world - 1`) FP32 sum -> single BF16 RNE round.
    2) Optional `+ extra_update` in FP32.
    3) 3-stream FP32 `WideResidual` write (`fma(update, write, old * retention)`) & readout (`fma(factor, new, mix)`).
    4) BF16 round of `mix` + exact `RMSNorm` (`1.0 / sqrt(sum(x^2)/H + eps) * gamma`).
    """
    m, width = streams_f32.shape
    h = width // 3
    assert width == 3 * h and (h % 8) == 0

    # Step 1: Unfused SparknetOneShotAllReduce (strict rank order r = 0 .. world - 1):
    acc = _bf16_u16_to_f32(rank_updates_bf16_u16[0]).copy()
    for r in range(1, len(rank_updates_bf16_u16)):
        acc = (acc + _bf16_u16_to_f32(rank_updates_bf16_u16[r])).astype(np.float32)
    reduced_bf16_u16 = _f32_to_bf16_u16_rne(acc)
    upd = _bf16_u16_to_f32(reduced_bf16_u16)

    if extra_update_bf16_u16 is not None:
        upd = (upd + _bf16_u16_to_f32(extra_update_bf16_u16)).astype(np.float32)

    # Step 2: Static stream coefficients (double exp -> float32 round):
    wl = np.asarray(write_logit_f32, dtype=np.float32)
    rl = np.asarray(retention_logit_f32, dtype=np.float32)
    rd1 = np.asarray(read_logit1_f32, dtype=np.float32)

    sig_w = (1.0 / (1.0 + np.exp(-wl.astype(np.float64)))).astype(np.float32)
    write_f = (sig_w * np.float32(2.0)).astype(np.float32)

    sig_ret = (1.0 / (1.0 + np.exp(rl.astype(np.float64)))).astype(np.float32)
    ret_f = np.float32(1.0) + (sig_ret.astype(np.float64) * (-float(np.float32(max_forget)))).astype(np.float32)
    # Use exact binary32 FMA via Python math.fma per scalar coefficient:
    import math as _math

    ret_f = np.array(
        [_math.fma(float(sig_ret[s]), float(-np.float32(max_forget)), 1.0) for s in range(3)],
        dtype=np.float32,
    )
    read1_f = (1.0 / (1.0 + np.exp(-rd1.astype(np.float64)))).astype(np.float32)

    # Vectorized exact FMA over float32 arrays using float64 product + exact single rounding:
    # Note: for binary32 a, b, c, `a * b` in binary64 has <= 48 mantissa bits (exact!), and
    # Wait: binary64 addition followed by binary32 cast can double-round on rare halfway cases,
    # whereas `np` / `math.fma` is single-rounded IEEE-754 binary32 FMA! Let's ensure single-rounding:
    old_s = np.ascontiguousarray(streams_f32, dtype=np.float32).reshape(m, 3, h)
    new_s = np.empty_like(old_s)
    mix1 = np.zeros((m, h), dtype=np.float32)
    has_read2 = read_logit2_f32 is not None and weight2_bf16_u16 is not None
    read2_f = (
        (1.0 / (1.0 + np.exp(-np.asarray(read_logit2_f32, dtype=np.float64)))).astype(np.float32)
        if has_read2
        else None
    )
    mix2 = np.zeros((m, h), dtype=np.float32) if has_read2 else None

    for s in range(3):
        retained = (old_s[:, s, :] * ret_f[s]).astype(np.float32)
        # Exact binary32 FMA `fmaf(upd, write_f[s], retained)`:
        ns = np.fromiter(
            (_math.fma(float(u), float(write_f[s]), float(rt)) for u, rt in zip(upd.flat, retained.flat)),
            dtype=np.float32,
            count=m * h,
        ).reshape(m, h)
        new_s[:, s, :] = ns
        mix1 = np.fromiter(
            (_math.fma(float(read1_f[s]), float(x), float( acc_m )) for x, acc_m in zip(ns.flat, mix1.flat)),
            dtype=np.float32,
            count=m * h,
        ).reshape(m, h)
        if has_read2 and read2_f is not None and mix2 is not None:
            mix2 = np.fromiter(
                (_math.fma(float(read2_f[s]), float(x), float(acc_m)) for x, acc_m in zip(ns.flat, mix2.flat)),
                dtype=np.float32,
                count=m * h,
            ).reshape(m, h)

    # Step 3: Round mix to BF16 RNE and compute RMSNorm 1 (+ optional RMSNorm 2):
    x1_f32 = _bf16_u16_to_f32(_f32_to_bf16_u16_rne(mix1))
    sum1 = _tree_sum_rmsnorm_x2(x1_f32)
    var1 = (sum1 / np.float32(h)).astype(np.float32)
    inv1 = (np.float32(1.0) / np.sqrt((var1 + np.float32(eps1)).astype(np.float32))).astype(np.float32)
    g1_f32 = _bf16_u16_to_f32(weight1_bf16_u16)[None, :]
    norm1_u16 = _f32_to_bf16_u16_rne(((x1_f32 * inv1[:, None]).astype(np.float32) * g1_f32).astype(np.float32))

    norm2_u16: np.ndarray | None = None
    if has_read2 and mix2 is not None and weight2_bf16_u16 is not None:
        x2_f32 = _bf16_u16_to_f32(_f32_to_bf16_u16_rne(mix2))
        sum2 = _tree_sum_rmsnorm_x2(x2_f32)
        var2 = (sum2 / np.float32(h)).astype(np.float32)
        inv2 = (np.float32(1.0) / np.sqrt((var2 + np.float32(eps2)).astype(np.float32))).astype(np.float32)
        g2_f32 = _bf16_u16_to_f32(weight2_bf16_u16)[None, :]
        norm2_u16 = _f32_to_bf16_u16_rne(((x2_f32 * inv2[:, None]).astype(np.float32) * g2_f32).astype(np.float32))

    return new_s.reshape(m, 3 * h), norm1_u16, norm2_u16


__all__ = [
    "fused_roce_lib_path",
    "fused_roce_max_tokens",
    "install_fused_roce_wideresidual_hook",
    "is_fused_roce_pdl_enabled",
    "is_fused_roce_wideresidual_active",
    "is_fused_roce_wideresidual_enabled",
    "load_fused_roce_wr_lib",
    "reference_unfused_roce_wideresidual",
    "try_fused_roce_wide_write_read_rms_norm",
    "warmup_fused_roce_wideresidual",
]
