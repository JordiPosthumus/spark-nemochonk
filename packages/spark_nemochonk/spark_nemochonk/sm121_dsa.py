# SPDX-License-Identifier: Apache-2.0
"""AoT SM121 (GB10) DSA Lightning Indexer (`KPool` + `BlockMax-32`) & `0-ULP` Batch-Invariant Sparse MQA.

Adapted from Christopher Owen's released SM121 Sparse Attention & Lightning Indexer
kernels in `christopherowen/spark-ds41f` (Apache-2.0, Copyright 2026 Christopher Owen):
- Request-aligned multi-row `KPool` decode/prefill scorer (`row_group in {1, 3, 4}`,
  `experiments/2026-11-21-decode-indexer-multirow-kpool/README.md` @ `408d19a23`,
  `packages/spark_ds41/spark_ds41/tilelang/indexer.py` @ `408d19a23`): reads each paged
  indexer key block once across all MTP verify query rows of a sequence instead of 3-4x.
- Pigeonhole-exact `0-ULP` two-stage `BlockMax-32` top-`2048` pruning (`seq_len > 32768`,
  `experiments/2026-11-21-indexer-blockmax-pruning/README.md` @ `408d19a23`): emits
  per-32-token order-preserving superblock maxima via SM121 `redux.sync.max.u32`, selects
  the top-`2048` superblocks, and runs exact lowest-index tie-breaking radix selection
  only over surviving superblocks.
- Fixed-`(BLOCK_I = 64, SEG_CHUNKS = 2 -> 128 keys/segment)` segment-tree `0-ULP`
  batch-invariant Sparse MQA (`packages/spark_ds41/spark_ds41/tilelang/sparse_mla.py`
  @ `408d19a23` and `one-attention-kernel` @ `5a37dc20f` / `9cc6b88bb`): folds 128-key
  segments in deterministic order `0, 1, ..., num_segments - 1` across both multi-CTA
  split-`I` `decode` (`M < 8`) and single-CTA `extend` (`M >= 8`) with uniform
  `BLOCK_H = 16` head blocks (`TP=3` 11 Q heads, `TP=4` 8 Q heads).

Environment controls:
- `VLLM_NEMOCHONK_SM121_INDEXER` (default `"1"`): enable AoT SM121 Lightning Indexer.
- `VLLM_NEMOCHONK_SM121_SPARSE_MQA` (default `"1"`): enable AoT SM121 Sparse MQA.
- `VLLM_NEMOCHONK_SM121_DSA_LIB` (default `"/opt/spark-nemochonk/libsm121_dsa_indexer.so"`).
- `VLLM_NEMOCHONK_SM121_INDEXER_MAX_SCRATCH_MB` (default `"128"`): max per-device scratch MiB.
- `VLLM_NEMOCHONK_SM121_SPARSE_MQA_DECODE_MAX_M` (default `"7"`): max `M` for split-`I` decode.
"""

from __future__ import annotations

import contextlib
import ctypes
import inspect
import logging
import os
from typing import Any

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover - controller hosts without PyTorch
    torch = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

FP8_MQA_ROW_BYTES = 528
INDEXER_FP8_ROW_BYTES = 132
INDEXER_HEAD_DIM = 128
MQA_HEAD_DIM = 256
BLOCKMAX_THRESHOLD = 32768


def _env_flag(name: str, default: str = "1") -> bool:
    raw = os.environ.get(name, default)
    return raw.strip().lower() not in ("0", "false", "off", "no", "")


def is_sm121_indexer_enabled() -> bool:
    return _env_flag("VLLM_NEMOCHONK_SM121_INDEXER", "1")


def is_sm121_sparse_mqa_enabled() -> bool:
    return _env_flag("VLLM_NEMOCHONK_SM121_SPARSE_MQA", "1")


def sm121_dsa_lib_path() -> str:
    return os.environ.get(
        "VLLM_NEMOCHONK_SM121_DSA_LIB",
        "/opt/spark-nemochonk/libsm121_dsa_indexer.so",
    )


def sm121_indexer_max_scratch_bytes() -> int:
    mb = float(os.environ.get("VLLM_NEMOCHONK_SM121_INDEXER_MAX_SCRATCH_MB", "128"))
    return max(4 * 1024 * 1024, int(mb * 1024 * 1024))


def sm121_sparse_mqa_decode_max_m() -> int:
    return max(0, int(os.environ.get("VLLM_NEMOCHONK_SM121_SPARSE_MQA_DECODE_MAX_M", "7")))


_DSA_LIB: Any | None = None
_DSA_LIB_LOADED = False


def _configure_dsa_cdll(lib: ctypes.CDLL) -> bool:
    lib.sm121_dsa_abi_version.argtypes = []
    lib.sm121_dsa_abi_version.restype = ctypes.c_int
    if int(lib.sm121_dsa_abi_version()) != 1:
        return False

    vp = ctypes.c_void_p
    ci = ctypes.c_int
    ci64 = ctypes.c_int64
    csz = ctypes.c_size_t
    cf = ctypes.c_float

    lib.sm121_indexer_scratch_bytes.argtypes = [ci, ci]
    lib.sm121_indexer_scratch_bytes.restype = csz

    lib.sm121_indexer_launch.argtypes = [
        vp, ci64, ci64,          # q_fp8, q_stride_row, q_stride_head
        vp, ci64,                # weights, w_stride_row
        vp, ci, ci, ci64, ci,    # k_cache, num_pages, page_size, page_stride_bytes, use_mx_scale
        vp, ci, ci64, ci,        # block_table, bt_rows, bt_stride, table_width
        vp, vp, ci,              # seq_lens, row_to_batch, batch_group_div
        vp, ci, vp, vp,          # cu_seq_lens, num_reqs, cu_seqlen_ks, cu_seqlen_ke
        vp, ci64,                # topk_out, topk_stride
        vp, csz,                 # scratch, scratch_bytes
        ci, ci, ci, ci, ci, ci,  # total_m, h_q, topk, max_width, row_group, blockmax_threshold
        vp,                      # stream_ptr
    ]
    lib.sm121_indexer_launch.restype = ci

    lib.sm121_sparse_mqa_scratch_bytes.argtypes = [ci, ci, ci]
    lib.sm121_sparse_mqa_scratch_bytes.restype = csz

    lib.sm121_sparse_mqa_launch.argtypes = [
        vp, ci64, ci64,          # q_bf16, stride_q_token, stride_q_head
        vp, ci64, ci64,          # kv_data, stride_kv_bytes, s_kv
        vp, ci64,                # indices, stride_indices_token
        vp,                      # topk_length
        vp, ci64, ci64,          # out_bf16, stride_out_token, stride_out_head
        vp, vp, ci64, ci64,      # max_logits_out, lse_out, stride_lse_token, stride_lse_head
        vp, csz,                 # scratch, scratch_bytes
        ci, ci, ci, cf,          # s_q, h_q, index_topk, sm_scale
        ci, ci, ci, vp,          # is_fp8, schedule_mode, decode_max_m, stream_ptr
    ]
    lib.sm121_sparse_mqa_launch.restype = ci
    return True


def load_sm121_dsa_lib() -> Any | None:
    """Load `/opt/spark-nemochonk/libsm121_dsa_indexer.so` once if present."""
    global _DSA_LIB, _DSA_LIB_LOADED
    if _DSA_LIB_LOADED:
        return _DSA_LIB
    _DSA_LIB_LOADED = True
    path = sm121_dsa_lib_path()
    if not os.path.isfile(path):
        return None
    try:
        lib = ctypes.CDLL(path)
        if not _configure_dsa_cdll(lib):
            logger.warning("[sm121_dsa] ABI mismatch in %s", path)
            return None
        _DSA_LIB = lib
        return lib
    except OSError as exc:
        logger.warning("[sm121_dsa] failed to load %s: %s", path, exc)
        return None


def _set_sm121_dsa_lib_for_testing(lib: Any | None) -> Any | None:
    """Override the loaded library handle for offline M3 unit tests; returns previous state."""
    global _DSA_LIB, _DSA_LIB_LOADED
    prev = (_DSA_LIB, _DSA_LIB_LOADED)
    _DSA_LIB = lib
    _DSA_LIB_LOADED = True
    return prev


def _restore_sm121_dsa_lib_for_testing(prev: tuple[Any | None, bool]) -> None:
    global _DSA_LIB, _DSA_LIB_LOADED
    _DSA_LIB, _DSA_LIB_LOADED = prev


_INDEXER_SCRATCH: dict[Any, Any] = {}
_MQA_SCRATCH: dict[Any, Any] = {}


def _is_stream_capturing(device: Any) -> bool:
    if torch is None or not getattr(device, "type", "") == "cuda" or not torch.cuda.is_available():
        return False
    with contextlib.suppress(Exception):
        return bool(torch.cuda.is_current_stream_capturing())
    return False


def _current_cuda_stream_ptr(device: Any) -> int:
    if torch is None or getattr(device, "type", "") != "cuda" or not torch.cuda.is_available():
        return 0
    return int(torch.cuda.current_stream(device).cuda_stream)


def _get_indexer_scratch(lib: Any, device: Any, m_rows: int, max_width: int) -> tuple[int, int] | None:
    if torch is None:
        return None
    cap = sm121_indexer_max_scratch_bytes()
    one_row = int(lib.sm121_indexer_scratch_bytes(1, max(1, max_width)))
    full_req = int(lib.sm121_indexer_scratch_bytes(max(1, m_rows), max(1, max_width)))
    # Pre-size up to `cap` when `max_width >= 262144` outside capture so subsequent CUDA
    # graph captures never need to grow the buffer.
    target = max(one_row, min(cap, max(full_req, cap if max_width >= 262144 else full_req)))
    buf = _INDEXER_SCRATCH.get(device)
    if buf is None or int(buf.numel()) < target:
        if _is_stream_capturing(device):
            if buf is not None and int(buf.numel()) >= one_row:
                return int(buf.data_ptr()), int(buf.numel())
            return None
        buf = torch.empty((target,), dtype=torch.uint8, device=device)
        _INDEXER_SCRATCH[device] = buf
    return int(buf.data_ptr()), int(buf.numel())


def _get_mqa_scratch(lib: Any, device: Any, s_q: int, h_q: int, index_topk: int) -> tuple[int, int]:
    if torch is None:
        return 0, 0
    max_dec = max(8, sm121_sparse_mqa_decode_max_m(), s_q if s_q <= max(8, sm121_sparse_mqa_decode_max_m()) else 8)
    max_h = max(32, h_q)
    max_k = max(2048, index_topk)
    needed = int(lib.sm121_sparse_mqa_scratch_bytes(max_dec, max_h, max_k))
    buf = _MQA_SCRATCH.get(device)
    if buf is None or int(buf.numel()) < needed:
        if _is_stream_capturing(device):
            if buf is not None:
                return int(buf.data_ptr()), int(buf.numel())
            return 0, 0
        buf = torch.empty((needed,), dtype=torch.uint8, device=device)
        _MQA_SCRATCH[device] = buf
    return int(buf.data_ptr()), int(buf.numel())


# ---------------------------------------------------------------------------
# 1. SM121 `0-ULP` Batch-Invariant Sparse MQA Runtime Dispatch
# ---------------------------------------------------------------------------


def try_sm121_sparse_mqa_fwd(
    q: Any,
    kv: Any,
    indices: Any,
    sm_scale: float,
    attn_sink: Any = None,
    topk_length: Any = None,
    out: Any = None,
    *,
    is_fp8: bool,
    schedule_mode: int = 0,
) -> tuple[Any, Any, Any] | None:
    """Attempt AoT SM121 `0-ULP` Sparse MQA; return `None` to fall back cleanly to Triton."""
    if not is_sm121_sparse_mqa_enabled():
        return None
    if torch is None or attn_sink is not None:
        return None
    lib = load_sm121_dsa_lib()
    if lib is None:
        return None

    if not (isinstance(q, torch.Tensor) and isinstance(kv, torch.Tensor) and isinstance(indices, torch.Tensor)):
        return None
    if q.device.type != "cuda" or kv.device != q.device or indices.device != q.device:
        return None
    if q.ndim != 3 or kv.ndim != 3 or indices.ndim != 3:
        return None
    if q.dtype != torch.bfloat16 or indices.dtype != torch.int32:
        return None

    s_q, h_q, d = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    if d != MQA_HEAD_DIM or h_q < 1 or h_q > 128:
        return None
    if int(kv.shape[1]) != 1 or int(indices.shape[0]) != s_q or int(indices.shape[1]) != 1:
        return None
    if int(q.stride(-1)) != 1 or int(kv.stride(-1)) != 1 or int(indices.stride(-1)) != 1:
        return None

    if topk_length is not None:
        if not isinstance(topk_length, torch.Tensor) or topk_length.device != q.device:
            return None
        if topk_length.dtype != torch.int32 or topk_length.ndim != 1 or int(topk_length.shape[0]) != s_q:
            return None
        if int(topk_length.stride(-1)) != 1:
            return None

    if is_fp8:
        if kv.dtype != torch.uint8 or int(kv.shape[2]) != FP8_MQA_ROW_BYTES:
            return None
        if (int(kv.data_ptr()) % 4) != 0 or (int(kv.stride(0)) % 4) != 0:
            return None
        stride_kv_bytes = int(kv.stride(0))
    else:
        if kv.dtype != torch.bfloat16 or int(kv.shape[2]) != 2 * MQA_HEAD_DIM:
            return None
        stride_kv_bytes = int(kv.stride(0)) * 2

    if out is None:
        out_t = torch.empty((s_q, h_q, MQA_HEAD_DIM), dtype=torch.bfloat16, device=q.device)
    else:
        if not isinstance(out, torch.Tensor) or out.device != q.device or out.dtype != torch.bfloat16:
            return None
        if tuple(int(x) for x in out.shape) != (s_q, h_q, MQA_HEAD_DIM) or int(out.stride(-1)) != 1:
            return None
        out_t = out

    max_logits = torch.empty((s_q, h_q), dtype=torch.float32, device=q.device)
    lse = torch.empty((s_q, h_q), dtype=torch.float32, device=q.device)
    if s_q == 0:
        return out_t, max_logits, lse

    index_topk = int(indices.shape[2])
    decode_max_m = sm121_sparse_mqa_decode_max_m()
    need_decode_scratch = schedule_mode == 1 or (schedule_mode == 0 and s_q <= decode_max_m and index_topk > 128)
    scratch_ptr, scratch_bytes = (
        _get_mqa_scratch(lib, q.device, s_q, h_q, max(1, index_topk))
        if need_decode_scratch
        else (0, 0)
    )

    rc = int(
        lib.sm121_sparse_mqa_launch(
            ctypes.c_void_p(int(q.data_ptr())),
            int(q.stride(0)),
            int(q.stride(1)),
            ctypes.c_void_p(int(kv.data_ptr())),
            stride_kv_bytes,
            int(kv.shape[0]),
            ctypes.c_void_p(int(indices.data_ptr())),
            int(indices.stride(0)),
            ctypes.c_void_p(int(topk_length.data_ptr())) if topk_length is not None else ctypes.c_void_p(0),
            ctypes.c_void_p(int(out_t.data_ptr())),
            int(out_t.stride(0)),
            int(out_t.stride(1)),
            ctypes.c_void_p(int(max_logits.data_ptr())),
            ctypes.c_void_p(int(lse.data_ptr())),
            int(lse.stride(0)),
            int(lse.stride(1)),
            ctypes.c_void_p(scratch_ptr),
            scratch_bytes,
            s_q,
            h_q,
            index_topk,
            ctypes.c_float(float(sm_scale)),
            1 if is_fp8 else 0,
            int(schedule_mode),
            decode_max_m,
            ctypes.c_void_p(_current_cuda_stream_ptr(q.device)),
        )
    )
    if rc != 0:
        logger.warning("[sm121_dsa] sm121_sparse_mqa_launch returned %d; falling back to Triton.", rc)
        return None
    return out_t, max_logits, lse


# ---------------------------------------------------------------------------
# 2. SM121 Multi-Row `KPool` + `BlockMax-32` Lightning Indexer Runtime Dispatch
# ---------------------------------------------------------------------------


def _choose_decode_row_group(num_decodes: int, num_decode_tokens: int) -> int:
    if num_decode_tokens <= 1:
        return 1
    if num_decodes > 0 and num_decode_tokens == num_decodes * 4:
        return 4
    if num_decodes > 0 and num_decode_tokens == num_decodes * 3:
        return 3
    return 0  # auto (`4` when `ceil_div(M, 4) < ceil_div(M, 3)` or `M > 96`, else `3`)


def _detect_mx_scales() -> bool:
    with contextlib.suppress(Exception):
        from vllm.utils.deep_gemm import mqa_logits_use_mx_scales

        return bool(mqa_logits_use_mx_scales())
    return False


def _detect_dcp_world_size() -> int:
    with contextlib.suppress(Exception):
        from vllm.config import get_current_vllm_config_or_none

        cfg = get_current_vllm_config_or_none()
        if cfg is not None and getattr(cfg, "parallel_config", None) is not None:
            return int(getattr(cfg.parallel_config, "decode_context_parallel_size", 1) or 1)
    return 1


def try_sm121_dsa_indexer_from_metadata(
    *,
    q_fp8: Any,
    weights: Any,
    kv_cache: Any,
    metadata: Any,
    topk_indices_buffer: Any,
    topk_tokens: int,
    use_mx_scale: bool | None = None,
    dcp_world_size: int | None = None,
) -> bool:
    """Execute AoT SM121 Lightning Indexer across decode + prefill chunks; return False on fallback."""
    if not is_sm121_indexer_enabled() or torch is None or metadata is None:
        return False
    if (dcp_world_size if dcp_world_size is not None else _detect_dcp_world_size()) > 1:
        return False
    lib = load_sm121_dsa_lib()
    if lib is None:
        return False

    if not (
        isinstance(q_fp8, torch.Tensor)
        and isinstance(weights, torch.Tensor)
        and isinstance(kv_cache, torch.Tensor)
        and isinstance(topk_indices_buffer, torch.Tensor)
    ):
        return False
    if q_fp8.device.type != "cuda":
        return False
    dev = q_fp8.device
    if weights.device != dev or kv_cache.device != dev or topk_indices_buffer.device != dev:
        return False
    if q_fp8.ndim != 3 or weights.ndim != 2 or kv_cache.ndim != 3 or topk_indices_buffer.ndim != 2:
        return False

    fp8_dtypes = {torch.uint8}
    if hasattr(torch, "float8_e4m3fn"):
        fp8_dtypes.add(torch.float8_e4m3fn)
    if q_fp8.dtype not in fp8_dtypes or kv_cache.dtype not in fp8_dtypes:
        return False
    if weights.dtype != torch.float32 or topk_indices_buffer.dtype != torch.int32:
        return False

    num_tokens, h_q, head_dim = int(q_fp8.shape[0]), int(q_fp8.shape[1]), int(q_fp8.shape[2])
    if head_dim != INDEXER_HEAD_DIM or h_q <= 0 or (h_q % 8) != 0 or h_q > 64:
        return False
    if tuple(int(x) for x in weights.shape) != (num_tokens, h_q):
        return False
    if int(q_fp8.stride(-1)) != 1 or int(weights.stride(-1)) != 1 or int(topk_indices_buffer.stride(-1)) != 1:
        return False

    num_pages, page_size, row_bytes = int(kv_cache.shape[0]), int(kv_cache.shape[1]), int(kv_cache.shape[2])
    if row_bytes != INDEXER_FP8_ROW_BYTES or page_size <= 0 or (page_size % 32) != 0 or int(kv_cache.stride(-1)) != 1:
        return False
    if topk_tokens <= 0 or topk_tokens > 4096:
        return False
    if int(topk_indices_buffer.shape[0]) < num_tokens or int(topk_indices_buffer.shape[1]) < topk_tokens:
        return False
    if num_tokens == 0:
        return True

    num_decode_tokens = int(getattr(metadata, "num_decode_tokens", 0) or 0)
    num_decodes = int(getattr(metadata, "num_decodes", 0) or 0)
    num_prefill_tokens = int(getattr(metadata, "num_prefill_tokens", 0) or 0)
    dec_meta = getattr(metadata, "decode", None)
    pf_meta = getattr(metadata, "prefill", None)

    # Pre-validate decode AND all prefill chunks BEFORE mutating `topk_indices_buffer`:
    dec_plan: tuple[Any, Any, int, int, int] | None = None
    if num_decode_tokens > 0:
        if dec_meta is None or bool(getattr(dec_meta, "requires_padding", False)):
            return False
        bt = getattr(dec_meta, "block_table", None)
        sl = getattr(dec_meta, "seq_lens", None)
        if not (isinstance(bt, torch.Tensor) and isinstance(sl, torch.Tensor)):
            return False
        if bt.device != dev or sl.device != dev or bt.dtype != torch.int32 or sl.dtype != torch.int32:
            return False
        if bt.ndim != 2 or int(bt.stride(-1)) != 1:
            return False
        if sl.ndim == 1:
            if int(sl.shape[0]) < num_decode_tokens or int(sl.stride(-1)) != 1 or int(bt.shape[0]) < num_decode_tokens:
                return False
            sl_1d = sl
            batch_group_div = 1
        elif sl.ndim == 2:
            next_n = int(sl.shape[1])
            if (
                int(sl.shape[0]) != num_decodes
                or num_decodes * next_n != num_decode_tokens
                or not sl.is_contiguous()
                or int(bt.shape[0]) < num_decodes
            ):
                return False
            sl_1d = sl.reshape(-1)
            batch_group_div = next_n
        else:
            return False
        table_cap = int(bt.shape[1]) * page_size
        # During CUDA graph capture, use the full table capacity so replay works at any dynamic `seq_len`:
        meta_max_sl = int(getattr(metadata, "max_seq_len", 0) or 0)
        dec_max_w = table_cap if (_is_stream_capturing(dev) or meta_max_sl <= 0) else min(table_cap, meta_max_sl)
        dec_max_w = max(1, dec_max_w)
        if _get_indexer_scratch(lib, dev, num_decode_tokens, dec_max_w) is None:
            return False
        dec_rg = _choose_decode_row_group(num_decodes, num_decode_tokens)
        dec_plan = (bt, sl_1d, batch_group_div, dec_max_w, dec_rg)

    pf_plans: list[tuple[int, int, Any, Any, int, Any, Any, int]] = []
    if num_prefill_tokens > 0:
        if pf_meta is None:
            return False
        chunks = getattr(pf_meta, "chunks", None)
        if chunks is None:
            return False
        for chunk in chunks:
            t_start = int(getattr(chunk, "token_start", 0))
            t_end = int(getattr(chunk, "token_end", 0))
            m_chunk = t_end - t_start
            if m_chunk <= 0:
                continue
            if t_start < 0 or t_end > num_tokens:
                return False
            bt = getattr(chunk, "block_table", None)
            cu_sl = getattr(chunk, "cu_seq_lens", None)
            ks = getattr(chunk, "cu_seqlen_ks", None)
            ke = getattr(chunk, "cu_seqlen_ke", None)
            n_reqs = int(getattr(chunk, "num_reqs", 0) or 0)
            tot_sl = int(getattr(chunk, "total_seq_lens", 0) or 0)
            if not (
                isinstance(bt, torch.Tensor)
                and isinstance(cu_sl, torch.Tensor)
                and isinstance(ks, torch.Tensor)
                and isinstance(ke, torch.Tensor)
            ):
                return False
            for t in (bt, cu_sl, ks, ke):
                if t.device != dev or t.dtype != torch.int32 or int(t.stride(-1)) != 1:
                    return False
            if bt.ndim != 2 or cu_sl.ndim != 1 or ks.ndim != 1 or ke.ndim != 1:
                return False
            if n_reqs <= 0 or int(bt.shape[0]) < n_reqs or int(cu_sl.shape[0]) < (n_reqs + 1):
                return False
            if int(ks.shape[0]) < m_chunk or int(ke.shape[0]) < m_chunk:
                return False
            chunk_max_w = max(1, min(int(bt.shape[1]) * page_size, max(1, tot_sl)))
            if _get_indexer_scratch(lib, dev, m_chunk, chunk_max_w) is None:
                return False
            pf_plans.append((t_start, m_chunk, bt, cu_sl, n_reqs, ks, ke, chunk_max_w))

    mx_flag = 1 if (use_mx_scale if use_mx_scale is not None else _detect_mx_scales()) else 0
    stream_ptr = _current_cuda_stream_ptr(dev)
    page_stride_bytes = int(kv_cache.stride(0))

    if dec_plan is not None:
        bt, sl_1d, batch_group_div, dec_max_w, dec_rg = dec_plan
        scratch_info = _get_indexer_scratch(lib, dev, num_decode_tokens, dec_max_w)
        if scratch_info is None:
            return False
        s_ptr, s_bytes = scratch_info
        rc = int(
            lib.sm121_indexer_launch(
                ctypes.c_void_p(int(q_fp8.data_ptr())),
                int(q_fp8.stride(0)),
                int(q_fp8.stride(1)),
                ctypes.c_void_p(int(weights.data_ptr())),
                int(weights.stride(0)),
                ctypes.c_void_p(int(kv_cache.data_ptr())),
                num_pages,
                page_size,
                page_stride_bytes,
                mx_flag,
                ctypes.c_void_p(int(bt.data_ptr())),
                int(bt.shape[0]),
                int(bt.stride(0)),
                int(bt.shape[1]),
                ctypes.c_void_p(int(sl_1d.data_ptr())),
                ctypes.c_void_p(0),
                batch_group_div,
                ctypes.c_void_p(0),
                0,
                ctypes.c_void_p(0),
                ctypes.c_void_p(0),
                ctypes.c_void_p(int(topk_indices_buffer.data_ptr())),
                int(topk_indices_buffer.stride(0)),
                ctypes.c_void_p(s_ptr),
                s_bytes,
                num_decode_tokens,
                h_q,
                topk_tokens,
                dec_max_w,
                dec_rg,
                BLOCKMAX_THRESHOLD,
                ctypes.c_void_p(stream_ptr),
            )
        )
        if rc != 0:
            logger.warning("[sm121_dsa] decode sm121_indexer_launch returned %d; falling back.", rc)
            return False

    for t_start, m_chunk, bt, cu_sl, n_reqs, ks, ke, chunk_max_w in pf_plans:
        scratch_info = _get_indexer_scratch(lib, dev, m_chunk, chunk_max_w)
        if scratch_info is None:
            return False
        s_ptr, s_bytes = scratch_info
        q_slice = q_fp8[t_start : t_start + m_chunk]
        w_slice = weights[t_start : t_start + m_chunk]
        out_slice = topk_indices_buffer[t_start : t_start + m_chunk]
        rc = int(
            lib.sm121_indexer_launch(
                ctypes.c_void_p(int(q_slice.data_ptr())),
                int(q_slice.stride(0)),
                int(q_slice.stride(1)),
                ctypes.c_void_p(int(w_slice.data_ptr())),
                int(w_slice.stride(0)),
                ctypes.c_void_p(int(kv_cache.data_ptr())),
                num_pages,
                page_size,
                page_stride_bytes,
                mx_flag,
                ctypes.c_void_p(int(bt.data_ptr())),
                int(bt.shape[0]),
                int(bt.stride(0)),
                int(bt.shape[1]),
                ctypes.c_void_p(0),
                ctypes.c_void_p(0),
                1,
                ctypes.c_void_p(int(cu_sl.data_ptr())),
                n_reqs,
                ctypes.c_void_p(int(ks.data_ptr())),
                ctypes.c_void_p(int(ke.data_ptr())),
                ctypes.c_void_p(int(out_slice.data_ptr())),
                int(out_slice.stride(0)),
                ctypes.c_void_p(s_ptr),
                s_bytes,
                m_chunk,
                h_q,
                topk_tokens,
                chunk_max_w,
                4,
                BLOCKMAX_THRESHOLD,
                ctypes.c_void_p(stream_ptr),
            )
        )
        if rc != 0:
            logger.warning("[sm121_dsa] prefill sm121_indexer_launch returned %d; falling back.", rc)
            return False

    return True


# ---------------------------------------------------------------------------
# 3. Runtime Overlay Hook Installation (`plugin.py` + `bf12_lossless.py`)
# ---------------------------------------------------------------------------

_CUSTOM_OP_REGISTER_HOOKED = False
_SPARSE_MQA_TRITON_HOOKED = False
_SPARSE_ATTN_INDEXER_CLS_HOOKED = False


def _make_sparse_mqa_wrapper(orig_fn: Any, *, is_fp8: bool) -> Any:
    if getattr(orig_fn, "_spark_nemochonk_sm121_mqa_wrapped", False):
        return orig_fn

    def wrapped_sparse_mqa_fwd(
        q: Any,
        kv: Any,
        indices: Any,
        sm_scale: float,
        attn_sink: Any = None,
        topk_length: Any = None,
        out: Any = None,
        num_splits: int | None = None,
    ) -> Any:
        res = try_sm121_sparse_mqa_fwd(
            q,
            kv,
            indices,
            sm_scale,
            attn_sink=attn_sink,
            topk_length=topk_length,
            out=out,
            is_fp8=is_fp8,
        )
        if res is not None:
            return res
        return orig_fn(
            q,
            kv,
            indices,
            sm_scale,
            attn_sink=attn_sink,
            topk_length=topk_length,
            out=out,
            num_splits=num_splits,
        )

    wrapped_sparse_mqa_fwd._spark_nemochonk_sm121_mqa_wrapped = True  # type: ignore[attr-defined]
    wrapped_sparse_mqa_fwd._spark_nemochonk_orig = orig_fn  # type: ignore[attr-defined]
    return wrapped_sparse_mqa_fwd


def _resolve_layer_attn_metadata(k_cache_prefix: Any) -> tuple[Any | None, Any | None]:
    """Return `(attn_metadata_dict, layer_obj_or_None)` for an indexer custom-op call."""
    with contextlib.suppress(Exception):
        from vllm.forward_context import get_forward_context

        ctx = get_forward_context()
        attn_metadata = getattr(ctx, "attn_metadata", None)
        if not isinstance(attn_metadata, dict):
            return None, None

        layer_name: str | None = None
        if isinstance(k_cache_prefix, str):
            layer_name = k_cache_prefix
        else:
            from vllm.utils.torch_utils import _resolve_layer_name

            layer_name = _resolve_layer_name(k_cache_prefix)
        if not layer_name or layer_name not in attn_metadata:
            return None, None

        layer_obj = None
        with contextlib.suppress(Exception):
            from vllm.config import get_current_vllm_config_or_none

            cfg = get_current_vllm_config_or_none()
            if cfg is not None:
                layer_obj = cfg.compilation_config.static_forward_context.get(layer_name)
        return attn_metadata[layer_name], layer_obj
    return None, None


def _make_sparse_attn_indexer_op_wrapper(orig_op_fn: Any) -> Any:
    if getattr(orig_op_fn, "_spark_nemochonk_sm121_indexer_wrapped", False):
        return orig_op_fn

    sig = inspect.signature(orig_op_fn)

    def wrapped_sparse_attn_indexer(*args: Any, **kwargs: Any) -> Any:
        if is_sm121_indexer_enabled():
            with contextlib.suppress(Exception):
                bound = sig.bind_partial(*args, **kwargs)
                bound.apply_defaults()
                bargs = bound.arguments
                k_val = bargs.get("k")
                scale_fmt = bargs.get("scale_fmt", "ue8m0")
                quant_block_size = int(bargs.get("quant_block_size", 128) or 128)
                q_fp8 = bargs.get("q_fp8", bargs.get("q"))
                weights = bargs.get("weights")
                topk_buf = bargs.get("topk_indices_buffer")
                topk_tokens = int(bargs.get("topk_tokens", 0) or 0)
                k_cache_prefix = bargs.get("k_cache_prefix")
                kv_cache = bargs.get("kv_cache")

                if (
                    k_val is None
                    and quant_block_size == 128
                    and scale_fmt in ("ue8m0", None)
                    and q_fp8 is not None
                    and weights is not None
                    and topk_buf is not None
                    and k_cache_prefix is not None
                ):
                    meta, layer_obj = _resolve_layer_attn_metadata(k_cache_prefix)
                    if kv_cache is None and layer_obj is not None:
                        kv_cache = getattr(layer_obj, "kv_cache", None)
                    if meta is not None and kv_cache is not None:
                        if try_sm121_dsa_indexer_from_metadata(
                            q_fp8=q_fp8,
                            weights=weights,
                            kv_cache=kv_cache,
                            metadata=meta,
                            topk_indices_buffer=topk_buf,
                            topk_tokens=topk_tokens,
                        ):
                            return None
        return orig_op_fn(*args, **kwargs)

    wrapped_sparse_attn_indexer._spark_nemochonk_sm121_indexer_wrapped = True  # type: ignore[attr-defined]
    wrapped_sparse_attn_indexer._spark_nemochonk_orig = orig_op_fn  # type: ignore[attr-defined]
    return wrapped_sparse_attn_indexer


def _install_custom_op_registration_hook() -> bool:
    """Wrap `vllm.utils.torch_utils.direct_register_custom_op` before `sparse_attn_indexer` loads."""
    global _CUSTOM_OP_REGISTER_HOOKED
    if _CUSTOM_OP_REGISTER_HOOKED:
        return True
    try:
        from vllm.utils import torch_utils as tu
    except ImportError:
        return False

    orig_reg = getattr(tu, "direct_register_custom_op", None)
    if orig_reg is None or getattr(orig_reg, "_spark_nemochonk_sm121_reg_hook", False):
        return False

    def wrapped_direct_register_custom_op(
        op_name: str,
        op_func: Any,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        if op_name == "sparse_attn_indexer":
            op_func = _make_sparse_attn_indexer_op_wrapper(op_func)
        return orig_reg(op_name, op_func, *args, **kwargs)

    wrapped_direct_register_custom_op._spark_nemochonk_sm121_reg_hook = True  # type: ignore[attr-defined]
    tu.direct_register_custom_op = wrapped_direct_register_custom_op
    _CUSTOM_OP_REGISTER_HOOKED = True
    return True


def _install_post_import_sparse_attn_indexer_cls_hook() -> bool:
    """Fallback hook on `SparseAttnIndexer.forward_cuda` if imported before plugin registration."""
    global _SPARSE_ATTN_INDEXER_CLS_HOOKED
    if _SPARSE_ATTN_INDEXER_CLS_HOOKED:
        return True
    try:
        from vllm.model_executor.layers import sparse_attn_indexer as sai_mod
    except ImportError:
        return False

    sai_cls = getattr(sai_mod, "SparseAttnIndexer", None)
    if sai_cls is None:
        return False

    # Check if the module's custom op was already wrapped at registration time:
    mod_op = getattr(sai_mod, "sparse_attn_indexer", None)
    if getattr(mod_op, "_spark_nemochonk_sm121_indexer_wrapped", False):
        _SPARSE_ATTN_INDEXER_CLS_HOOKED = True
        return True

    target_method_name = "forward_cuda" if hasattr(sai_cls, "forward_cuda") else "forward_native"
    orig_fwd = getattr(sai_cls, target_method_name, None)
    if orig_fwd is None or getattr(orig_fwd, "_spark_nemochonk_sm121_cls_hook", False):
        return False

    def wrapped_forward_cuda(
        self: Any,
        hidden_states: Any,
        q_fp8: Any,
        k: Any,
        weights: Any,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        if (
            is_sm121_indexer_enabled()
            and k is None
            and not args
            and not kwargs
            and getattr(self, "quant_block_size", 128) == 128
            and getattr(self, "scale_fmt", "ue8m0") in ("ue8m0", None)
        ):
            k_cache_obj = getattr(self, "k_cache", None)
            prefix = getattr(k_cache_obj, "prefix", None)
            kv_cache = getattr(k_cache_obj, "kv_cache", None)
            topk_buf = getattr(self, "topk_indices_buffer", None)
            topk_tokens = int(getattr(self, "topk_tokens", 0) or 0)
            if prefix is not None and kv_cache is not None and topk_buf is not None:
                meta, _ = _resolve_layer_attn_metadata(prefix)
                if meta is not None and try_sm121_dsa_indexer_from_metadata(
                    q_fp8=q_fp8,
                    weights=weights,
                    kv_cache=kv_cache,
                    metadata=meta,
                    topk_indices_buffer=topk_buf,
                    topk_tokens=topk_tokens,
                ):
                    return topk_buf
        return orig_fwd(self, hidden_states, q_fp8, k, weights, *args, **kwargs)

    wrapped_forward_cuda._spark_nemochonk_sm121_cls_hook = True  # type: ignore[attr-defined]
    setattr(sai_cls, target_method_name, wrapped_forward_cuda)
    _SPARSE_ATTN_INDEXER_CLS_HOOKED = True
    return True


def _install_sparse_mqa_module_hooks(root: Any = None) -> bool:
    """Wrap `triton_sparse_mqa_fp8_fwd` & `triton_sparse_mqa_fwd` across ML5 modules and live instances."""
    global _SPARSE_MQA_TRITON_HOOKED
    hooked_any = False

    with contextlib.suppress(ImportError):
        from vllm.models.mistral.mistral_large5.nvidia import sparse_mqa_triton as smt

        smt.triton_sparse_mqa_fp8_fwd = _make_sparse_mqa_wrapper(
            smt.triton_sparse_mqa_fp8_fwd, is_fp8=True
        )
        smt.triton_sparse_mqa_fwd = _make_sparse_mqa_wrapper(
            smt.triton_sparse_mqa_fwd, is_fp8=False
        )
        _SPARSE_MQA_TRITON_HOOKED = True
        hooked_any = True

    with contextlib.suppress(ImportError):
        from vllm.models.mistral.mistral_large5.nvidia import sparse_mqa as smqa

        if hasattr(smqa, "triton_sparse_mqa_fp8_fwd"):
            smqa.triton_sparse_mqa_fp8_fwd = _make_sparse_mqa_wrapper(
                smqa.triton_sparse_mqa_fp8_fwd, is_fp8=True
            )
        if hasattr(smqa, "triton_sparse_mqa_fwd"):
            smqa.triton_sparse_mqa_fwd = _make_sparse_mqa_wrapper(
                smqa.triton_sparse_mqa_fwd, is_fp8=False
            )
        hooked_any = True

    # Upgrade any already-instantiated `SparseMQAImpl` backends under `root`:
    if root is not None and hasattr(root, "modules"):
        for mod in root.modules():
            impl = getattr(mod, "impl", None)
            if impl is None or impl.__class__.__name__ != "SparseMQAImpl":
                continue
            is_fp8 = bool(getattr(impl, "is_fp8", False))
            cur_k = getattr(impl, "kernel", None)
            if cur_k is not None and getattr(cur_k, "__name__", "") in (
                "triton_sparse_mqa_fp8_fwd",
                "triton_sparse_mqa_fwd",
            ):
                impl.kernel = _make_sparse_mqa_wrapper(cur_k, is_fp8=is_fp8)
                hooked_any = True
            cur_pk = getattr(impl, "prefill_kernel", None)
            if cur_pk is not None and getattr(cur_pk, "__name__", "") == "triton_sparse_mqa_fwd":
                impl.prefill_kernel = _make_sparse_mqa_wrapper(cur_pk, is_fp8=False)
                hooked_any = True

    return hooked_any or _SPARSE_MQA_TRITON_HOOKED


def install_sm121_dsa_hooks(root: Any = None) -> bool:
    """Idempotently install SM121 Lightning Indexer & `0-ULP` Sparse MQA hooks."""
    ok_reg = _install_custom_op_registration_hook()
    ok_cls = _install_post_import_sparse_attn_indexer_cls_hook()
    ok_mqa = _install_sparse_mqa_module_hooks(root=root)
    return bool(ok_reg or ok_cls or ok_mqa)


# ---------------------------------------------------------------------------
# 4. Pure-NumPy / IEEE-754 Reference Oracles for Offline M3 `0-ULP` Proofs
# ---------------------------------------------------------------------------


def reference_fp8_e4m3fn_lut_f32() -> np.ndarray:
    """Build exact 256-entry `uint8 -> float32` OCP `float8_e4m3fn` lookup table."""
    lut = np.zeros((256,), dtype=np.float32)
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0x0F
        mant = b & 0x07
        if exp == 15 and mant == 7:
            bits = ((b & 0x80) << 24) | 0x7FC00000
            lut[b] = np.array([bits], dtype=np.uint32).view(np.float32)[0]
        elif exp == 0:
            if mant == 0:
                bits = (b & 0x80) << 24
                lut[b] = np.array([bits], dtype=np.uint32).view(np.float32)[0]
            else:
                lut[b] = np.float32(sign * (mant / 512.0))
        else:
            bits = ((b & 0x80) << 24) | ((exp + 120) << 23) | (mant << 20)
            lut[b] = np.array([bits], dtype=np.uint32).view(np.float32)[0]
    return lut


def reference_f32_to_bf16_u16_rne(arr_f32: np.ndarray) -> np.ndarray:
    """Vectorized IEEE-754 round-to-nearest-even `float32 -> uint16` BF16 bits."""
    u = np.asarray(arr_f32, dtype=np.float32).view(np.uint32).copy()
    not_nan = (u & np.uint32(0x7FFFFFFF)) <= np.uint32(0x7F800000)
    lsb = (u >> np.uint32(16)) & np.uint32(1)
    rounded = ((u + np.uint32(0x7FFF) + lsb) >> np.uint32(16)).astype(np.uint16)
    nan_out = (((u >> np.uint32(16)) | np.uint32(0x0040)) & np.uint32(0xFFFF)).astype(np.uint16)
    return np.where(not_nan, rounded, nan_out)


def reference_bf16_u16_to_f32(arr_u16: np.ndarray) -> np.ndarray:
    """Exact `uint16` BF16 bits -> `float32`."""
    u32 = np.asarray(arr_u16, dtype=np.uint16).astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


__all__ = [
    "BLOCKMAX_THRESHOLD",
    "FP8_MQA_ROW_BYTES",
    "INDEXER_FP8_ROW_BYTES",
    "INDEXER_HEAD_DIM",
    "MQA_HEAD_DIM",
    "install_sm121_dsa_hooks",
    "is_sm121_indexer_enabled",
    "is_sm121_sparse_mqa_enabled",
    "load_sm121_dsa_lib",
    "reference_bf16_u16_to_f32",
    "reference_f32_to_bf16_u16_rne",
    "reference_fp8_e4m3fn_lut_f32",
    "sm121_dsa_lib_path",
    "sm121_indexer_max_scratch_bytes",
    "sm121_sparse_mqa_decode_max_m",
    "try_sm121_dsa_indexer_from_metadata",
    "try_sm121_sparse_mqa_fwd",
]
