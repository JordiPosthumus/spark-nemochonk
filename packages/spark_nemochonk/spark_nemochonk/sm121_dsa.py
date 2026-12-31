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
- `VLLM_NEMOCHONK_SM121_INDEXER_TP_SHARD` (default `"1"`): query-shard replicated
  `MistralLarge5Indexer` prefill (`num_decode_tokens == 0`, `num_prefill_tokens >= 96`,
  `tp_size > 1`) across TP ranks (`3.0x` faster `348k..1M` Indexer on `TP=3`) + `all_gather`.
- `VLLM_NEMOCHONK_SM121_INDEXER_PROLOGUE` (default `"1"`): enable AoT SM121 fused Indexer
  prologue (`q_input_norm + wk_weights_proj + k_norm + UE8M0 k_cache write`, `1 <= M <= 64`,
  `-26` launches/step) + AoT SM121 `q_quant_scale_clear` (`1 <= M <= 65535`, `-13` Triton
  dispatcher calls/step on decode & `-12` Triton launches per `M=2048` prefill chunk).
- `VLLM_NEMOCHONK_SM121_TMA_INDEXER` (default `"1"`, also respecting `VLLM_NEMOCHONK_SM121_TMA`):
  enable Blackwell `sm_121a` `4 + 1` warp-specialized (`160`-thread) 1D Hardware TMA
  `L2::evict_first` `sm121_indexer_score_kpool_tma_kernel<R>` (`ABI v4`) on 16B-aligned
  paged FP8 `indexer_k_cache`, with automatic fallback to `128`-thread SIMT `cp.async.cg`.
- `VLLM_NEMOCHONK_SM121_SPARSE_MQA` (default `"1"`): enable AoT SM121 Sparse MQA.
- `VLLM_NEMOCHONK_DSA_INLINE_PAGE_TRANSLATE` (default `"1"`): resolve logical request-relative
  `topk_indices` via `block_table` directly in registers inside `sm121_sparse_mqa` (`ABI v3`),
  bypassing stock Triton `triton_convert_req_index_to_global_index` (`-15` Triton launches and
  `-15` `global_indices[M, 2048]` DRAM roundtrips/cycle when `dcp_world_size == 1` & `prefill is None`).
- `VLLM_NEMOCHONK_SM121_TMA_SPARSE_MQA` (default `"1"`): enable Blackwell `sm_121a` `8 + 1`
  warp-specialized (`288`-thread) 1D Hardware TMA (`cp.async.bulk`) Sparse MQA on 16B-aligned
  `fp8_ds_mla` KV caches (`2,112 -> 64` G2S ops/chunk), with automatic fallback to `256`-thread
  `cp.async.cg`.
- `VLLM_NEMOCHONK_INPLACE_DRAFT_META` (default `"1"`): enable in-place MTP draft decode
  attention metadata updates on `SparseMQAMetadataBuilder` (`MISTRAL_SPARSE_MQA`),
  `DeepseekV32IndexerMetadataBuilder` / `KimiK3IndexerBackend` (SM121 non-DeepGEMM path),
  and `AutoRegressiveSpeculator._multi_step_decode` (`step >= 2` when
  `use_fused_multi_step_decode == False` under `VLLM_NEMOCHONK_MTP_SHARED_CERT2="1"`).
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
import weakref

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover - controller hosts without PyTorch
    torch = None  # type: ignore[assignment]

# Resolved to vLLM's opaque `LayerName` type when the custom op is registered;
# the fallback keeps this module importable on hosts without vLLM.
LayerNameType: Any = Any

logger = logging.getLogger(__name__)

FP8_MQA_ROW_BYTES = 528
INDEXER_FP8_ROW_BYTES = 132
INDEXER_HEAD_DIM = 128
INDEXER_PROLOGUE_MAX_M = 64
INDEXER_Q_QUANT_MAX_M = 65535
MQA_HEAD_DIM = 256
BLOCKMAX_THRESHOLD = 32768
INDEXER_TP_SHARD_MIN_TOKENS = 96


def _env_flag(name: str, default: str = "1") -> bool:
    raw = os.environ.get(name, default)
    return raw.strip().lower() not in ("0", "false", "off", "no", "")


def is_sm121_indexer_enabled() -> bool:
    return _env_flag("VLLM_NEMOCHONK_SM121_INDEXER", "1")


def is_sm121_indexer_tp_shard_enabled() -> bool:
    return _env_flag("VLLM_NEMOCHONK_SM121_INDEXER_TP_SHARD", "1")


def sm121_indexer_tp_shard_min_tokens() -> int:
    return max(
        1,
        int(
            os.environ.get(
                "VLLM_NEMOCHONK_SM121_INDEXER_TP_SHARD_MIN_TOKENS",
                str(INDEXER_TP_SHARD_MIN_TOKENS),
            )
        ),
    )


def is_sm121_indexer_prologue_enabled() -> bool:
    return _env_flag("VLLM_NEMOCHONK_SM121_INDEXER_PROLOGUE", "1")


def is_sm121_sparse_mqa_enabled() -> bool:
    return _env_flag("VLLM_NEMOCHONK_SM121_SPARSE_MQA", "1")


def is_dsa_inline_page_translate_enabled() -> bool:
    return _env_flag("VLLM_NEMOCHONK_DSA_INLINE_PAGE_TRANSLATE", "1")


def is_sm121_tma_indexer_enabled() -> bool:
    return _env_flag("VLLM_NEMOCHONK_SM121_TMA_INDEXER", "1") and _env_flag(
        "VLLM_NEMOCHONK_SM121_TMA", "1"
    )


def is_sm121_tma_sparse_mqa_enabled() -> bool:
    return _env_flag("VLLM_NEMOCHONK_SM121_TMA_SPARSE_MQA", "1") and _env_flag(
        "VLLM_NEMOCHONK_SM121_TMA", "1"
    )


def _allow_dsa_cpu_host_execution() -> bool:
    return _env_flag("VLLM_NEMOCHONK_SM121_DSA_ALLOW_CPU", "0")


def is_inplace_draft_meta_enabled() -> bool:
    return _env_flag("VLLM_NEMOCHONK_INPLACE_DRAFT_META", "1")


def sm121_dsa_lib_path() -> str:
    return os.environ.get(
        "VLLM_NEMOCHONK_SM121_DSA_LIB",
        "/opt/spark-nemochonk/libsm121_dsa_indexer.so",
    )


def sm121_indexer_max_scratch_bytes() -> int:
    mb = float(os.environ.get("VLLM_NEMOCHONK_SM121_INDEXER_MAX_SCRATCH_MB", "128"))
    return max(4 * 1024 * 1024, int(mb * 1024 * 1024))


def sm121_sparse_mqa_decode_max_m() -> int:
    raw = os.environ.get(
        "VLLM_NEMOCHONK_SM121_SPARSE_MQA_DECODE_MAX_M",
        os.environ.get("VLLM_NEMOCHONK_SM121_MQA_DECODE_MAX_M", "47"),
    )
    return max(0, int(raw))


_DSA_LIB: Any | None = None
_DSA_LIB_LOADED = False


def _configure_dsa_cdll(lib: ctypes.CDLL) -> bool:
    lib.sm121_dsa_abi_version.argtypes = []
    lib.sm121_dsa_abi_version.restype = ctypes.c_int
    base_abi = int(lib.sm121_dsa_abi_version())
    if base_abi not in (1, 2, 3):
        return False
    abi = base_abi
    if hasattr(lib, "sdsa_abi_version"):
        lib.sdsa_abi_version.argtypes = []
        lib.sdsa_abi_version.restype = ctypes.c_int
        sdsa_abi = int(lib.sdsa_abi_version())
        if sdsa_abi not in (1, 2, 3, 4):
            return False
        abi = max(abi, sdsa_abi)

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

    if abi >= 2:
        lib.sm121_indexer_prologue_scratch_bytes.argtypes = [ci]
        lib.sm121_indexer_prologue_scratch_bytes.restype = csz

        lib.sm121_indexer_prologue_launch.argtypes = [
            vp, ci64,                # hidden_states, stride_h_row
            vp, vp, cf,              # q_norm_w, q_norm_b, q_norm_eps
            vp,                      # wk_weight_bf16
            vp, vp, cf, cf,          # k_norm_w, k_norm_b, k_norm_eps, k_amax_floor
            vp, vp,                  # q_in_bf16_out, weights_bf16_out
            vp, ci, ci, ci64, ci,    # indexer_k_cache, cache_num_blocks, cache_block_size, cache_block_stride_bytes, use_mx_scale
            vp, ci, ci,              # slot_mapping, num_slot_tokens, slot_is_i64
            vp, csz,                 # scratch, scratch_bytes
            ci, ci, ci, vp,          # M, H, n_heads, stream_ptr
        ]
        lib.sm121_indexer_prologue_launch.restype = ci

        lib.sm121_indexer_q_quant_scale_clear_launch.argtypes = [
            vp, ci64, ci64,          # q_bf16, q_s0, q_s1
            vp, ci64, ci,            # weights_in, w_in_s0, weights_is_f32
            vp, ci64, ci64,          # q_fp8_out, q_fp8_s0, q_fp8_s1
            vp, ci64,                # weights_f32_out, w_out_s0
            vp, ci64, ci,            # topk_indices_out, topk_stride, topk_tokens
            cf, cf,                  # weights_scale, q_amax_floor
            ci, ci, ci, vp,          # M, n_heads, n_heads_padded, stream_ptr
        ]
        lib.sm121_indexer_q_quant_scale_clear_launch.restype = ci

    if abi >= 3:
        lib.sm121_sparse_mqa_v3_launch.argtypes = [
            vp, ci64, ci64,          # q_bf16, stride_q_token, stride_q_head
            vp, ci64, ci64,          # kv_data, stride_kv_bytes, s_kv
            vp, ci64,                # indices, stride_indices_token
            vp,                      # topk_length
            vp, vp, ci64, ci, ci64,  # token_to_req, block_table, bt_stride0, page_size, block_stride_rows
            vp, ci64, ci64,          # out_bf16, stride_out_token, stride_out_head
            vp, vp, ci64, ci64,      # max_logits_out, lse_out, stride_lse_token, stride_lse_head
            vp, csz,                 # scratch, scratch_bytes
            ci, ci, ci, cf,          # s_q, h_q, index_topk, sm_scale
            ci, ci, ci, ci, vp,      # is_fp8, schedule_mode, decode_max_m, enable_tma, stream_ptr
        ]
        lib.sm121_sparse_mqa_v3_launch.restype = ci

        if hasattr(lib, "sm121_sparse_mqa_last_used_tma"):
            lib.sm121_sparse_mqa_last_used_tma.argtypes = []
            lib.sm121_sparse_mqa_last_used_tma.restype = ci

    if abi >= 4:
        if hasattr(lib, "sdsa_has_sm121_tma"):
            lib.sdsa_has_sm121_tma.argtypes = []
            lib.sdsa_has_sm121_tma.restype = ci

        lib.sm121_indexer_v4_launch.argtypes = [
            vp, ci64, ci64,          # q_fp8, q_stride_row, q_stride_head
            vp, ci64,                # weights, w_stride_row
            vp, ci, ci, ci64, ci,    # k_cache, num_pages, page_size, page_stride_bytes, use_mx_scale
            vp, ci, ci64, ci,        # block_table, bt_rows, bt_stride, table_width
            vp, vp, ci,              # seq_lens, row_to_batch, batch_group_div
            vp, ci, vp, vp,          # cu_seq_lens, num_reqs, cu_seqlen_ks, cu_seqlen_ke
            vp, ci64,                # topk_out, topk_stride
            vp, csz,                 # scratch, scratch_bytes
            ci, ci, ci, ci, ci, ci,  # total_m, h_q, topk, max_width, row_group, blockmax_threshold
            ci, vp,                  # enable_tma, stream_ptr
        ]
        lib.sm121_indexer_v4_launch.restype = ci

        if hasattr(lib, "sm121_indexer_last_used_tma"):
            lib.sm121_indexer_last_used_tma.argtypes = []
            lib.sm121_indexer_last_used_tma.restype = ci
        if hasattr(lib, "sm121_indexer_last_tma_bytes"):
            lib.sm121_indexer_last_tma_bytes.argtypes = []
            lib.sm121_indexer_last_tma_bytes.restype = ci64
        if hasattr(lib, "sm121_indexer_last_tma_microsteps"):
            lib.sm121_indexer_last_tma_microsteps.argtypes = []
            lib.sm121_indexer_last_tma_microsteps.restype = ci64
        if hasattr(lib, "sm121_indexer_last_stream_cs_stores"):
            lib.sm121_indexer_last_stream_cs_stores.argtypes = []
            lib.sm121_indexer_last_stream_cs_stores.restype = ci64

    lib._sm121_dsa_abi = abi  # type: ignore[attr-defined]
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
_INDEXER_TP_LOCAL_BUF: dict[Any, Any] = {}
_INDEXER_TP_QIN_BUF: dict[Any, tuple[Any, int, int]] = {}
_MQA_SCRATCH: dict[Any, Any] = {}
_PROLOGUE_SCRATCH: dict[Any, Any] = {}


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
    # Always pre-allocate directly to `cap` (`128 MiB`) outside CUDA graph capture so
    # eager warmup (`meta_max_sl = 1..4`) never leaves `_INDEXER_SCRATCH` under-allocated
    # when subsequent `with torch.cuda.graph(...)` capture requests full `dec_max_w`!
    target = max(one_row, cap, min(cap, full_req))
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
    dec_floor = max(47, sm121_sparse_mqa_decode_max_m())
    max_dec = max(dec_floor, s_q if s_q <= dec_floor else 47)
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


def _get_prologue_scratch(lib: Any, device: Any, m_rows: int = INDEXER_PROLOGUE_MAX_M) -> tuple[int, int] | None:
    if torch is None:
        return None
    if getattr(device, "type", "") != "cuda":
        return 0, 0
    if not hasattr(lib, "sm121_indexer_prologue_scratch_bytes"):
        return None
    needed = int(lib.sm121_indexer_prologue_scratch_bytes(max(INDEXER_PROLOGUE_MAX_M, max(1, m_rows))))
    min_req = int(lib.sm121_indexer_prologue_scratch_bytes(max(1, m_rows)))
    buf = _PROLOGUE_SCRATCH.get(device)
    if buf is None or int(buf.numel()) < needed:
        if _is_stream_capturing(device):
            if buf is not None and int(buf.numel()) >= min_req:
                return int(buf.data_ptr()), int(buf.numel())
            return None
        # Zero-initialized so `arrival_cnt[bg]` starts at `0` and wraps `0..15 -> 0` every launch.
        buf = torch.zeros((needed,), dtype=torch.uint8, device=device)
        _PROLOGUE_SCRATCH[device] = buf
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
    token_to_req: Any = None,
    block_table: Any = None,
    page_size: int = 0,
    block_stride_rows: int = 0,
    enable_tma: bool | None = None,
    allow_cpu: bool = False,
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
    allow_cpu_exec = bool(allow_cpu or _allow_dsa_cpu_host_execution())
    if (
        q.device.type != "cuda" and not (allow_cpu_exec and q.device.type == "cpu")
    ) or kv.device != q.device or indices.device != q.device:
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

    abi = int(getattr(lib, "_sm121_dsa_abi", 1))
    bt_ptr = 0
    bt_stride0 = 0
    t2r_ptr = 0
    if block_table is not None:
        if abi < 3:
            return None
        if not isinstance(block_table, torch.Tensor) or block_table.device != q.device:
            return None
        if block_table.dtype != torch.int32 or block_table.ndim != 2 or int(block_table.stride(-1)) != 1:
            return None
        if int(page_size) <= 0 or int(block_stride_rows) <= 0 or int(block_table.stride(0)) <= 0:
            return None
        bt_ptr = int(block_table.data_ptr())
        bt_stride0 = int(block_table.stride(0))
        if token_to_req is not None:
            if not isinstance(token_to_req, torch.Tensor) or token_to_req.device != q.device:
                return None
            if (
                token_to_req.dtype != torch.int32
                or token_to_req.ndim != 1
                or int(token_to_req.shape[0]) < s_q
                or int(token_to_req.stride(-1)) != 1
            ):
                return None
            t2r_ptr = int(token_to_req.data_ptr())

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

    if abi >= 3:
        if enable_tma is None:
            enable_tma_int = 1 if is_sm121_tma_sparse_mqa_enabled() else 0
        else:
            enable_tma_int = 1 if enable_tma else 0
        rc = int(
            lib.sm121_sparse_mqa_v3_launch(
                ctypes.c_void_p(int(q.data_ptr())),
                int(q.stride(0)),
                int(q.stride(1)),
                ctypes.c_void_p(int(kv.data_ptr())),
                stride_kv_bytes,
                int(kv.shape[0]),
                ctypes.c_void_p(int(indices.data_ptr())),
                int(indices.stride(0)),
                ctypes.c_void_p(int(topk_length.data_ptr())) if topk_length is not None else ctypes.c_void_p(0),
                ctypes.c_void_p(t2r_ptr),
                ctypes.c_void_p(bt_ptr),
                bt_stride0,
                int(page_size) if block_table is not None else 0,
                int(block_stride_rows) if block_table is not None else 0,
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
                enable_tma_int,
                ctypes.c_void_p(_current_cuda_stream_ptr(q.device)),
            )
        )
    else:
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


def _detect_max_model_len() -> int:
    with contextlib.suppress(Exception):
        from vllm.config import get_current_vllm_config_or_none

        cfg = get_current_vllm_config_or_none()
        if cfg is not None and getattr(cfg, "model_config", None) is not None:
            return int(getattr(cfg.model_config, "max_model_len", 0) or 0)
    return 0


def _resolve_indexer_tp_context() -> tuple[int, int, Any | None]:
    """Resolve `(tp_size, tp_rank, tp_group)` from `vllm.distributed` when TP > 1."""
    with contextlib.suppress(Exception):
        from vllm.distributed import (
            get_tensor_model_parallel_rank,
            get_tensor_model_parallel_world_size,
            get_tp_group,
        )

        tp_size = int(get_tensor_model_parallel_world_size() or 1)
        if tp_size > 1:
            tp_rank = int(get_tensor_model_parallel_rank())
            tp_group = get_tp_group()
            if 0 <= tp_rank < tp_size and tp_group is not None:
                return tp_size, tp_rank, tp_group
    return 1, 0, None


def _get_indexer_tp_local_buf(device: Any, rows_per_rank: int, topk_tokens: int) -> Any:
    """Return a persistent contiguous `[rows_per_rank, topk_tokens]` `int32` shard buffer."""
    assert torch is not None
    buf = _INDEXER_TP_LOCAL_BUF.get(device)
    if (
        buf is None
        or buf.shape[0] < rows_per_rank
        or buf.shape[1] != topk_tokens
    ):
        cap_rows = max(rows_per_rank, 1024)
        buf = torch.empty((cap_rows, topk_tokens), dtype=torch.int32, device=device)
        _INDEXER_TP_LOCAL_BUF[device] = buf
    return buf[:rows_per_rank]


def _get_indexer_tp_qin_buf(
    device: Any,
    m_total: int,
    h_dim: int,
    tp_rank: int,
    rank_s: int,
    rank_e: int,
) -> Any:
    """Return a `[m_total, h_dim]` BF16 buffer zeroed outside `[rank_s:rank_e]` for batch-invariant `wq_b`."""
    assert torch is not None
    key = (device, int(h_dim), int(tp_rank))
    entry = _INDEXER_TP_QIN_BUF.get(key)
    if entry is None or int(entry[0].shape[0]) < m_total:
        cap_rows = max(m_total, 2048)
        buf = torch.zeros((cap_rows, h_dim), dtype=torch.bfloat16, device=device)
    else:
        buf, dirty_s, dirty_e = entry
        if dirty_e > dirty_s and (dirty_s != rank_s or dirty_e != rank_e):
            buf[dirty_s:dirty_e].zero_()
    _INDEXER_TP_QIN_BUF[key] = (buf, rank_s, rank_e)
    return buf[:m_total]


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
    tp_size: int | None = None,
    tp_rank: int | None = None,
    tp_group: Any | None = None,
    enable_tma: bool | None = None,
    q_tp_shard_offset: int | None = None,
    allow_cpu_for_testing: bool = False,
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
    allow_cpu_exec = bool(allow_cpu_for_testing or _allow_dsa_cpu_host_execution())
    if q_fp8.device.type != "cuda" and not (allow_cpu_exec and q_fp8.device.type == "cpu"):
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
    if (
        (num_tokens > 0 and (int(q_fp8.stride(-1)) != 1 or int(weights.stride(-1)) != 1))
        or int(topk_indices_buffer.stride(-1)) != 1
    ):
        return False

    num_pages, page_size, row_bytes = int(kv_cache.shape[0]), int(kv_cache.shape[1]), int(kv_cache.shape[2])
    if row_bytes != INDEXER_FP8_ROW_BYTES or page_size <= 0 or (page_size % 32) != 0 or int(kv_cache.stride(-1)) != 1:
        return False
    if topk_tokens <= 0 or topk_tokens > 4096:
        return False
    if int(topk_indices_buffer.shape[1]) < topk_tokens:
        return False
    if q_tp_shard_offset is None:
        if int(topk_indices_buffer.shape[0]) < num_tokens:
            return False
        if num_tokens == 0:
            return True

    num_decode_tokens = int(getattr(metadata, "num_decode_tokens", 0) or 0)
    num_decodes = int(getattr(metadata, "num_decodes", 0) or 0)
    num_prefill_tokens = int(getattr(metadata, "num_prefill_tokens", 0) or 0)
    dec_meta = getattr(metadata, "decode", None)
    pf_meta = getattr(metadata, "prefill", None)

    if q_tp_shard_offset is not None:
        if num_decode_tokens > 0 or num_prefill_tokens <= 0:
            return False
        if int(topk_indices_buffer.shape[0]) < num_prefill_tokens:
            return False
        pf_token_bound = num_prefill_tokens
    else:
        pf_token_bound = num_tokens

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
        # Cap `table_cap` by `max_model_len` (e.g. `1,048,576` = `4.125 MiB/row` so `24` rows
        # fit in one `128 MiB` tile during CUDA graph capture without sub-batch splitting!):
        meta_max_sl = int(getattr(metadata, "max_seq_len", 0) or 0)
        max_model_len = int(getattr(metadata, "max_model_len", 0) or 0) or _detect_max_model_len()
        eff_cap = min(table_cap, max_model_len) if max_model_len > 0 else table_cap
        dec_max_w = eff_cap if (_is_stream_capturing(dev) or meta_max_sl <= 0) else min(eff_cap, meta_max_sl)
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
            if t_start < 0 or t_end > pf_token_bound:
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
    abi = int(getattr(lib, "_sm121_dsa_abi", 1))
    has_v4 = abi >= 4 and hasattr(lib, "sm121_indexer_v4_launch")
    has_tma_hw = (not hasattr(lib, "sdsa_has_sm121_tma")) or (int(lib.sdsa_has_sm121_tma()) != 0)
    if enable_tma is None:
        enable_tma_int = 1 if (is_sm121_tma_indexer_enabled() and has_tma_hw) else 0
    else:
        enable_tma_int = 1 if (enable_tma and has_tma_hw) else 0

    def _launch_indexer_c(
        q_t: Any,
        w_t: Any,
        bt_t: Any,
        sl_ptr: int,
        bg_div: int,
        cu_sl_ptr: int,
        n_reqs_val: int,
        ks_ptr: int,
        ke_ptr: int,
        out_t: Any,
        s_ptr_val: int,
        s_bytes_val: int,
        m_val: int,
        max_w_val: int,
        rg_val: int,
    ) -> int:
        if has_v4:
            return int(
                lib.sm121_indexer_v4_launch(
                    ctypes.c_void_p(int(q_t.data_ptr())),
                    int(q_t.stride(0)),
                    int(q_t.stride(1)),
                    ctypes.c_void_p(int(w_t.data_ptr())),
                    int(w_t.stride(0)),
                    ctypes.c_void_p(int(kv_cache.data_ptr())),
                    num_pages,
                    page_size,
                    page_stride_bytes,
                    mx_flag,
                    ctypes.c_void_p(int(bt_t.data_ptr())),
                    int(bt_t.shape[0]),
                    int(bt_t.stride(0)),
                    int(bt_t.shape[1]),
                    ctypes.c_void_p(sl_ptr),
                    ctypes.c_void_p(0),
                    bg_div,
                    ctypes.c_void_p(cu_sl_ptr),
                    n_reqs_val,
                    ctypes.c_void_p(ks_ptr),
                    ctypes.c_void_p(ke_ptr),
                    ctypes.c_void_p(int(out_t.data_ptr())),
                    int(out_t.stride(0)),
                    ctypes.c_void_p(s_ptr_val),
                    s_bytes_val,
                    m_val,
                    h_q,
                    topk_tokens,
                    max_w_val,
                    rg_val,
                    BLOCKMAX_THRESHOLD,
                    enable_tma_int,
                    ctypes.c_void_p(stream_ptr),
                )
            )
        return int(
            lib.sm121_indexer_launch(
                ctypes.c_void_p(int(q_t.data_ptr())),
                int(q_t.stride(0)),
                int(q_t.stride(1)),
                ctypes.c_void_p(int(w_t.data_ptr())),
                int(w_t.stride(0)),
                ctypes.c_void_p(int(kv_cache.data_ptr())),
                num_pages,
                page_size,
                page_stride_bytes,
                mx_flag,
                ctypes.c_void_p(int(bt_t.data_ptr())),
                int(bt_t.shape[0]),
                int(bt_t.stride(0)),
                int(bt_t.shape[1]),
                ctypes.c_void_p(sl_ptr),
                ctypes.c_void_p(0),
                bg_div,
                ctypes.c_void_p(cu_sl_ptr),
                n_reqs_val,
                ctypes.c_void_p(ks_ptr),
                ctypes.c_void_p(ke_ptr),
                ctypes.c_void_p(int(out_t.data_ptr())),
                int(out_t.stride(0)),
                ctypes.c_void_p(s_ptr_val),
                s_bytes_val,
                m_val,
                h_q,
                topk_tokens,
                max_w_val,
                rg_val,
                BLOCKMAX_THRESHOLD,
                ctypes.c_void_p(stream_ptr),
            )
        )

    if dec_plan is not None:
        bt, sl_1d, batch_group_div, dec_max_w, dec_rg = dec_plan
        scratch_info = _get_indexer_scratch(lib, dev, num_decode_tokens, dec_max_w)
        if scratch_info is None:
            return False
        s_ptr, s_bytes = scratch_info
        rc = _launch_indexer_c(
            q_fp8,
            weights,
            bt,
            int(sl_1d.data_ptr()),
            batch_group_div,
            0,
            0,
            0,
            0,
            topk_indices_buffer,
            s_ptr,
            s_bytes,
            num_decode_tokens,
            dec_max_w,
            dec_rg,
        )
        if rc != 0:
            logger.warning("[sm121_dsa] decode sm121_indexer_launch returned %d; falling back.", rc)
            return False

    # TP Query-Sharded Replicated Prefill Indexer (`3.0x` faster `348k..1M` Indexer on TP=3!):
    # Supports both unsharded `[pf_total_tokens, h_q, 128]` `(q_fp8, weights)` and pre-sharded
    # `[rank_e - rank_s, h_q, 128]` `(q_fp8_local, weights_local)` produced when
    # `MistralLarge5Indexer.forward` TP-shards `q_input_norm` + `q_quant_scale_clear`.
    eff_tp_size, eff_tp_rank, eff_tp_group = (
        (int(tp_size), int(tp_rank or 0), tp_group)
        if tp_size is not None
        else _resolve_indexer_tp_context()
    )
    can_tp_shard = (
        is_sm121_indexer_tp_shard_enabled()
        and num_decode_tokens == 0
        and num_prefill_tokens >= sm121_indexer_tp_shard_min_tokens()
        and eff_tp_size > 1
        and 0 <= eff_tp_rank < eff_tp_size
        and eff_tp_group is not None
        and hasattr(eff_tp_group, "all_gather")
        and len(pf_plans) > 0
        and not _is_stream_capturing(dev)
    )
    pf_total_tokens = 0
    if can_tp_shard:
        # Verify chunks partition `[0, pf_total_tokens)` contiguously with 0 gaps:
        cursor = 0
        for t_start, m_chunk, *_rest in pf_plans:
            if t_start != cursor:
                can_tp_shard = False
                break
            cursor += m_chunk
        pf_total_tokens = cursor
        if pf_total_tokens <= 0 or pf_total_tokens < sm121_indexer_tp_shard_min_tokens():
            can_tp_shard = False

    if q_tp_shard_offset is not None and not can_tp_shard:
        return False

    if can_tp_shard:
        rows_per_rank = (pf_total_tokens + eff_tp_size - 1) // eff_tp_size
        rank_s = min(pf_total_tokens, eff_tp_rank * rows_per_rank)
        rank_e = min(pf_total_tokens, (eff_tp_rank + 1) * rows_per_rank)
        m_local = max(0, rank_e - rank_s)
        if q_tp_shard_offset is not None:
            if int(q_tp_shard_offset) != eff_tp_rank * rows_per_rank or num_tokens != m_local:
                return False
            q_is_local = True
        elif num_tokens == pf_total_tokens:
            q_is_local = False
        elif num_tokens == m_local:
            q_is_local = True
        else:
            return False

        local_topk = _get_indexer_tp_local_buf(dev, rows_per_rank, topk_tokens)

        for t_start, m_chunk, bt, cu_sl, n_reqs, ks, ke, chunk_max_w in pf_plans:
            t_end = t_start + m_chunk
            inter_s = max(t_start, rank_s)
            inter_e = min(t_end, rank_e)
            m_sub = inter_e - inter_s
            if m_sub <= 0:
                continue
            scratch_info = _get_indexer_scratch(lib, dev, m_sub, chunk_max_w)
            if scratch_info is None:
                return False
            s_ptr, s_bytes = scratch_info
            c_off = inter_s - t_start
            buf_off = inter_s - rank_s
            if q_is_local:
                q_slice = q_fp8[buf_off : buf_off + m_sub]
                w_slice = weights[buf_off : buf_off + m_sub]
            else:
                q_slice = q_fp8[inter_s:inter_e]
                w_slice = weights[inter_s:inter_e]
            ks_slice = ks[c_off : c_off + m_sub]
            ke_slice = ke[c_off : c_off + m_sub]
            out_slice = local_topk[buf_off : buf_off + m_sub]
            rc = _launch_indexer_c(
                q_slice,
                w_slice,
                bt,
                0,
                1,
                int(cu_sl.data_ptr()),
                n_reqs,
                int(ks_slice.data_ptr()),
                int(ke_slice.data_ptr()),
                out_slice,
                s_ptr,
                s_bytes,
                m_sub,
                chunk_max_w,
                4,
            )
            if rc != 0:
                logger.warning(
                    "[sm121_dsa] TP-sharded prefill sm121_indexer_launch returned %d; falling back.",
                    rc,
                )
                return False

        gathered = eff_tp_group.all_gather(local_topk, dim=0)
        topk_indices_buffer[:pf_total_tokens, :topk_tokens].copy_(
            gathered[:pf_total_tokens, :topk_tokens]
        )
        return True

    for t_start, m_chunk, bt, cu_sl, n_reqs, ks, ke, chunk_max_w in pf_plans:
        scratch_info = _get_indexer_scratch(lib, dev, m_chunk, chunk_max_w)
        if scratch_info is None:
            return False
        s_ptr, s_bytes = scratch_info
        q_slice = q_fp8[t_start : t_start + m_chunk]
        w_slice = weights[t_start : t_start + m_chunk]
        out_slice = topk_indices_buffer[t_start : t_start + m_chunk]
        rc = _launch_indexer_c(
            q_slice,
            w_slice,
            bt,
            0,
            1,
            int(cu_sl.data_ptr()),
            n_reqs,
            int(ks.data_ptr()),
            int(ke.data_ptr()),
            out_slice,
            s_ptr,
            s_bytes,
            m_chunk,
            chunk_max_w,
            4,
        )
        if rc != 0:
            logger.warning("[sm121_dsa] prefill sm121_indexer_launch returned %d; falling back.", rc)
            return False

    return True


# ---------------------------------------------------------------------------
# 2b. SM121 ABI v2 Fused DSA Indexer Prologue (`q_input_norm` + `wk_weights_proj`
#     + `k_norm` + UE8M0 `k_cache` Write) & AoT `q_quant_scale_clear` (`1 <= M <= 64`)
# ---------------------------------------------------------------------------


def _default_fp8_dtype() -> Any:
    with contextlib.suppress(Exception):
        from vllm.platforms import current_platform

        return current_platform.fp8_dtype()
    if torch is not None and hasattr(torch, "float8_e4m3fn"):
        return torch.float8_e4m3fn
    return torch.uint8 if torch is not None else None


def try_sm121_indexer_q_quant_scale_clear(
    q: Any,
    weights: Any,
    n_heads_padded: int,
    weights_scale: float,
    amax_floor: float,
    topk_indices_buffer: Any = None,
    *,
    fp8_dtype: Any = None,
    allow_cpu: bool = False,
) -> tuple[Any, Any] | None:
    """Attempt AoT SM121 `q_quant_scale_clear` (`1 <= M <= 65535`); return `None` to fall back cleanly."""
    if not is_sm121_indexer_prologue_enabled() or torch is None:
        return None
    lib = load_sm121_dsa_lib()
    if lib is None or not hasattr(lib, "sm121_indexer_q_quant_scale_clear_launch"):
        return None
    if not (isinstance(q, torch.Tensor) and isinstance(weights, torch.Tensor)):
        return None
    dev = q.device
    if weights.device != dev:
        return None
    allow_cpu_exec = bool(allow_cpu or _allow_dsa_cpu_host_execution())
    if dev.type != "cuda" and not (allow_cpu_exec and dev.type == "cpu"):
        return None
    if q.ndim != 3 or weights.ndim != 2:
        return None
    if q.dtype != torch.bfloat16 or weights.dtype not in (torch.bfloat16, torch.float32):
        return None
    if int(q.shape[0]) > 0 and (int(q.stride(-1)) != 1 or int(weights.stride(-1)) != 1):
        return None

    m_tok, n_heads, head_dim = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    if head_dim != INDEXER_HEAD_DIM:
        return None
    if tuple(int(x) for x in weights.shape) != (m_tok, n_heads):
        return None
    n_pad = int(n_heads_padded)
    if n_heads < 1 or n_pad < n_heads or n_pad > 64:
        return None

    out_dtype = fp8_dtype if fp8_dtype is not None else _default_fp8_dtype()
    if m_tok == 0:
        return (
            torch.empty((0, n_pad, INDEXER_HEAD_DIM), dtype=out_dtype, device=dev),
            torch.empty((0, n_pad), dtype=torch.float32, device=dev),
        )
    if m_tok < 1 or m_tok > INDEXER_Q_QUANT_MAX_M:
        return None

    topk_ptr = 0
    topk_stride = 0
    topk_tokens = 0
    if topk_indices_buffer is not None:
        if (
            not isinstance(topk_indices_buffer, torch.Tensor)
            or topk_indices_buffer.device != dev
            or topk_indices_buffer.dtype != torch.int32
            or topk_indices_buffer.ndim != 2
            or int(topk_indices_buffer.stride(-1)) != 1
            or int(topk_indices_buffer.shape[0]) < m_tok
        ):
            return None
        topk_ptr = int(topk_indices_buffer.data_ptr())
        topk_stride = int(topk_indices_buffer.stride(0))
        topk_tokens = int(topk_indices_buffer.shape[1])

    q_fp8 = torch.empty((m_tok, n_pad, INDEXER_HEAD_DIM), dtype=out_dtype, device=dev)
    weights_out = torch.empty((m_tok, n_pad), dtype=torch.float32, device=dev)
    weights_is_f32 = 1 if weights.dtype == torch.float32 else 0

    rc = int(
        lib.sm121_indexer_q_quant_scale_clear_launch(
            ctypes.c_void_p(int(q.data_ptr())),
            int(q.stride(0)),
            int(q.stride(1)),
            ctypes.c_void_p(int(weights.data_ptr())),
            int(weights.stride(0)),
            weights_is_f32,
            ctypes.c_void_p(int(q_fp8.data_ptr())),
            int(q_fp8.stride(0)),
            int(q_fp8.stride(1)),
            ctypes.c_void_p(int(weights_out.data_ptr())),
            int(weights_out.stride(0)),
            ctypes.c_void_p(topk_ptr),
            topk_stride,
            topk_tokens,
            ctypes.c_float(float(weights_scale)),
            ctypes.c_float(float(amax_floor)),
            m_tok,
            n_heads,
            n_pad,
            ctypes.c_void_p(_current_cuda_stream_ptr(dev)),
        )
    )
    if rc != 0:
        logger.warning("[sm121_dsa] sm121_indexer_q_quant_scale_clear_launch returned %d; falling back.", rc)
        return None
    return q_fp8, weights_out


def try_sm121_indexer_prologue(
    hidden_states: Any,
    q_norm_weight: Any,
    q_norm_bias: Any,
    q_norm_eps: float,
    wk_weight: Any,
    k_norm_weight: Any,
    k_norm_bias: Any,
    k_norm_eps: float,
    k_amax_floor: float,
    indexer_k_cache: Any = None,
    slot_mapping: Any = None,
    *,
    n_heads: int = 8,
    use_mx_scale: bool | None = None,
    allow_cpu: bool = False,
) -> tuple[Any, Any] | None:
    """Attempt 1-launch AoT SM121 DSA Indexer prologue (`1 <= M <= 64`); return `None` on fallback."""
    if not is_sm121_indexer_prologue_enabled() or torch is None:
        return None
    lib = load_sm121_dsa_lib()
    if lib is None or not hasattr(lib, "sm121_indexer_prologue_launch"):
        return None
    if not (
        isinstance(hidden_states, torch.Tensor)
        and isinstance(q_norm_weight, torch.Tensor)
        and isinstance(q_norm_bias, torch.Tensor)
        and isinstance(wk_weight, torch.Tensor)
        and isinstance(k_norm_weight, torch.Tensor)
        and isinstance(k_norm_bias, torch.Tensor)
    ):
        return None

    dev = hidden_states.device
    if dev.type != "cuda" and not (allow_cpu and dev.type == "cpu"):
        return None
    if hidden_states.dtype != torch.bfloat16 or hidden_states.ndim < 2:
        return None

    flat_h = hidden_states if hidden_states.ndim == 2 else hidden_states.reshape(-1, hidden_states.shape[-1])
    if int(flat_h.stride(-1)) != 1:
        flat_h = flat_h.contiguous()

    m_tok, h_dim = int(flat_h.shape[0]), int(flat_h.shape[1])
    if h_dim <= 0 or h_dim > 8192 or (h_dim % 128) != 0 or n_heads <= 0 or n_heads > 64:
        return None

    for param_t, expected_shape in (
        (q_norm_weight, (h_dim,)),
        (q_norm_bias, (h_dim,)),
        (wk_weight, (INDEXER_HEAD_DIM + n_heads, h_dim)),
        (k_norm_weight, (INDEXER_HEAD_DIM,)),
        (k_norm_bias, (INDEXER_HEAD_DIM,)),
    ):
        if (
            param_t.device != dev
            or param_t.dtype != torch.bfloat16
            or tuple(int(x) for x in param_t.shape) != expected_shape
            or not param_t.is_contiguous()
        ):
            return None

    if m_tok == 0:
        return (
            torch.empty_like(hidden_states),
            torch.empty((0, n_heads), dtype=torch.bfloat16, device=dev),
        )
    if m_tok < 1 or m_tok > INDEXER_PROLOGUE_MAX_M:
        return None

    slot_ptr = 0
    num_slot_tokens = 0
    slot_is_i64 = 0
    cache_ptr = 0
    cache_num_blocks = 0
    cache_block_size = 0
    cache_block_stride_bytes = 0

    if isinstance(slot_mapping, torch.Tensor) and int(slot_mapping.numel()) > 0:
        if (
            slot_mapping.device != dev
            or slot_mapping.ndim != 1
            or int(slot_mapping.stride(-1)) != 1
            or slot_mapping.dtype not in (torch.int32, torch.int64)
        ):
            return None
        fp8_dtypes = {torch.uint8}
        if hasattr(torch, "float8_e4m3fn"):
            fp8_dtypes.add(torch.float8_e4m3fn)
        if (
            not isinstance(indexer_k_cache, torch.Tensor)
            or indexer_k_cache.device != dev
            or indexer_k_cache.dtype not in fp8_dtypes
            or indexer_k_cache.ndim != 3
            or int(indexer_k_cache.shape[2]) != INDEXER_FP8_ROW_BYTES
            or int(indexer_k_cache.stride(-1)) != 1
            or int(indexer_k_cache.shape[0]) <= 0
            or int(indexer_k_cache.shape[1]) <= 0
        ):
            return None
        slot_ptr = int(slot_mapping.data_ptr())
        num_slot_tokens = int(slot_mapping.shape[0])
        slot_is_i64 = 1 if slot_mapping.dtype == torch.int64 else 0
        cache_ptr = int(indexer_k_cache.data_ptr())
        cache_num_blocks = int(indexer_k_cache.shape[0])
        cache_block_size = int(indexer_k_cache.shape[1])
        cache_block_stride_bytes = int(indexer_k_cache.stride(0)) * int(indexer_k_cache.element_size())

    scratch_info = _get_prologue_scratch(lib, dev, m_tok)
    if scratch_info is None:
        return None
    s_ptr, s_bytes = scratch_info

    q_in_flat = torch.empty((m_tok, h_dim), dtype=torch.bfloat16, device=dev)
    weights_out = torch.empty((m_tok, n_heads), dtype=torch.bfloat16, device=dev)
    mx_flag = 1 if (use_mx_scale if use_mx_scale is not None else _detect_mx_scales()) else 0

    rc = int(
        lib.sm121_indexer_prologue_launch(
            ctypes.c_void_p(int(flat_h.data_ptr())),
            int(flat_h.stride(0)),
            ctypes.c_void_p(int(q_norm_weight.data_ptr())),
            ctypes.c_void_p(int(q_norm_bias.data_ptr())),
            ctypes.c_float(float(q_norm_eps)),
            ctypes.c_void_p(int(wk_weight.data_ptr())),
            ctypes.c_void_p(int(k_norm_weight.data_ptr())),
            ctypes.c_void_p(int(k_norm_bias.data_ptr())),
            ctypes.c_float(float(k_norm_eps)),
            ctypes.c_float(float(k_amax_floor)),
            ctypes.c_void_p(int(q_in_flat.data_ptr())),
            ctypes.c_void_p(int(weights_out.data_ptr())),
            ctypes.c_void_p(cache_ptr),
            cache_num_blocks,
            cache_block_size,
            cache_block_stride_bytes,
            mx_flag,
            ctypes.c_void_p(slot_ptr),
            num_slot_tokens,
            slot_is_i64,
            ctypes.c_void_p(s_ptr),
            s_bytes,
            m_tok,
            h_dim,
            int(n_heads),
            ctypes.c_void_p(_current_cuda_stream_ptr(dev)),
        )
    )
    if rc != 0:
        logger.warning("[sm121_dsa] sm121_indexer_prologue_launch returned %d; falling back.", rc)
        return None
    q_in_out = q_in_flat if hidden_states.ndim == 2 else q_in_flat.reshape(*hidden_states.shape)
    return q_in_out, weights_out


# ---------------------------------------------------------------------------
# 3. Runtime Overlay Hook Installation (`plugin.py` + `bf12_lossless.py`)
# ---------------------------------------------------------------------------

_CUSTOM_OP_REGISTER_HOOKED = False
_SPARSE_MQA_TRITON_HOOKED = False
_SPARSE_ATTN_INDEXER_CLS_HOOKED = False
_ML5_INDEXER_CLS_HOOKED = False
_INPLACE_DRAFT_META_SPECULATOR_HOOKED = False
_PROLOGUE_CUSTOM_OP_REGISTERED = False
_REGISTERED_ML5_INDEXERS: dict[int, weakref.ReferenceType[Any]] = {}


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


def _make_q_quant_scale_op_wrapper(orig_op_fn: Any) -> Any:
    if getattr(orig_op_fn, "_spark_nemochonk_sm121_q_quant_wrapped", False):
        return orig_op_fn

    def wrapped_q_quant_scale(
        q: Any,
        weights: Any,
        n_heads_padded: int,
        weights_scale: float,
        amax_floor: float,
        topk_indices_buffer: Any = None,
    ) -> Any:
        res = try_sm121_indexer_q_quant_scale_clear(
            q,
            weights,
            n_heads_padded,
            weights_scale,
            amax_floor,
            topk_indices_buffer,
        )
        if res is not None:
            return res
        return orig_op_fn(
            q,
            weights,
            n_heads_padded,
            weights_scale,
            amax_floor,
            topk_indices_buffer,
        )

    wrapped_q_quant_scale._spark_nemochonk_sm121_q_quant_wrapped = True  # type: ignore[attr-defined]
    wrapped_q_quant_scale._spark_nemochonk_orig = orig_op_fn  # type: ignore[attr-defined]
    return wrapped_q_quant_scale


def register_ml5_indexer_layer(idx_mod: Any) -> int:
    idx_id = id(idx_mod)
    _REGISTERED_ML5_INDEXERS[idx_id] = weakref.ref(idx_mod)
    if torch is not None and is_sm121_indexer_prologue_enabled():
        with contextlib.suppress(Exception):
            w = getattr(getattr(idx_mod, "q_input_norm", None), "weight", None)
            if isinstance(w, torch.Tensor) and w.device.type == "cuda":
                lib = load_sm121_dsa_lib()
                if lib is not None:
                    _get_prologue_scratch(lib, w.device, INDEXER_PROLOGUE_MAX_M)
    return idx_id


def apply_registered_ml5_indexer_prologue(
    idx_id: int,
    hidden_states: Any,
    indexer_k_cache: Any,
    k_cache_prefix: Any,
) -> tuple[Any, Any]:
    ref = _REGISTERED_ML5_INDEXERS.get(int(idx_id))
    idx_mod = ref() if ref is not None else None
    if idx_mod is None:
        raise RuntimeError(f"MistralLarge5Indexer {idx_id} is no longer registered")

    if is_sm121_indexer_prologue_enabled():
        q_norm = getattr(idx_mod, "q_input_norm", None)
        wk_proj = getattr(idx_mod, "wk_weights_proj", None)
        k_norm = getattr(idx_mod, "k_norm", None)
        wk_w = getattr(wk_proj, "weight", None)
        if (
            q_norm is not None
            and k_norm is not None
            and isinstance(wk_w, torch.Tensor)
            and getattr(wk_proj, "_bf12_csr_weight", None) is None
        ):
            meta, _ = _resolve_layer_attn_metadata(k_cache_prefix)
            slot_mapping = getattr(meta, "slot_mapping", None) if meta is not None else None
            q_eps = float(getattr(q_norm, "eps", getattr(q_norm, "variance_epsilon", 1e-6)))
            k_eps = float(getattr(k_norm, "eps", getattr(k_norm, "variance_epsilon", 1e-6)))
            fused_res = try_sm121_indexer_prologue(
                hidden_states,
                getattr(q_norm, "weight", None),
                getattr(q_norm, "bias", None),
                q_eps,
                wk_w,
                getattr(k_norm, "weight", None),
                getattr(k_norm, "bias", None),
                k_eps,
                float(getattr(idx_mod, "k_amax_floor", 1e-10)),
                indexer_k_cache=indexer_k_cache,
                slot_mapping=slot_mapping,
                n_heads=int(getattr(idx_mod, "n_heads", 8)),
            )
            if fused_res is not None:
                return fused_res

    # Clean fallback for `M > 64` prefill chunks or `VLLM_NEMOCHONK_SM121_INDEXER_PROLOGUE="0"`:
    q_in = idx_mod.q_input_norm(hidden_states)
    kw, _ = idx_mod.wk_weights_proj(hidden_states)
    k, weights = kw.split([int(idx_mod.head_dim), int(idx_mod.n_heads)], dim=-1)
    if (
        torch is not None
        and hasattr(torch.ops, "vllm")
        and hasattr(torch.ops.vllm, "mistral_large5_indexer_k_norm_cache_write")
    ):
        torch.ops.vllm.mistral_large5_indexer_k_norm_cache_write(
            k,
            idx_mod.k_norm.weight,
            idx_mod.k_norm.bias,
            float(getattr(idx_mod.k_norm, "eps", getattr(idx_mod.k_norm, "variance_epsilon", 1e-6))),
            indexer_k_cache,
            k_cache_prefix,
            float(getattr(idx_mod, "k_amax_floor", 1e-10)),
        )
    elif callable(getattr(idx_mod, "_k_norm_cache_write", None)):
        idx_mod._k_norm_cache_write(k, indexer_k_cache, k_cache_prefix)
    return q_in, weights


def _ensure_prologue_custom_op_registered() -> bool:
    global LayerNameType, _PROLOGUE_CUSTOM_OP_REGISTERED
    if _PROLOGUE_CUSTOM_OP_REGISTERED:
        return True
    if torch is None:
        return False
    try:
        from vllm.utils.torch_utils import LayerNameType as _VllmLayerNameType
        from vllm.utils.torch_utils import direct_register_custom_op
    except ImportError:
        return False
    LayerNameType = _VllmLayerNameType

    if hasattr(torch.ops, "vllm") and hasattr(torch.ops.vllm, "nemochonk_sm121_indexer_prologue"):
        _PROLOGUE_CUSTOM_OP_REGISTERED = True
        return True

    def _prologue_op(
        hidden_states: torch.Tensor,
        indexer_k_cache: torch.Tensor,
        idx_id: int,
        n_heads: int,
        k_cache_prefix: LayerNameType,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del n_heads
        return apply_registered_ml5_indexer_prologue(
            idx_id,
            hidden_states,
            indexer_k_cache,
            k_cache_prefix,
        )

    def _prologue_op_fake(
        hidden_states: torch.Tensor,
        indexer_k_cache: torch.Tensor,
        idx_id: int,
        n_heads: int,
        k_cache_prefix: LayerNameType,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del indexer_k_cache, idx_id, k_cache_prefix
        m_rows = (
            hidden_states.shape[0]
            if hidden_states.ndim == 2
            else hidden_states.reshape(-1, hidden_states.shape[-1]).shape[0]
        )
        return (
            torch.empty_like(hidden_states),
            torch.empty((m_rows, n_heads), dtype=torch.bfloat16, device=hidden_states.device),
        )

    try:
        direct_register_custom_op(
            op_name="nemochonk_sm121_indexer_prologue",
            op_func=_prologue_op,
            mutates_args=["indexer_k_cache"],
            fake_impl=_prologue_op_fake,
        )
        _PROLOGUE_CUSTOM_OP_REGISTERED = True
        return True
    except Exception as exc:  # pragma: no cover
        logger.debug("[sm121_dsa] custom op registration skipped: %s", exc)
        return False


def _resolve_ml5_indexer_tp_prefill_plan(
    idx_mod: Any,
    hidden_states: Any,
    kv_cache: Any,
    encoded_prefix: Any,
    raw_prefix: Any,
) -> tuple[Any, int, int, Any, int, int, int, int] | None:
    """Validate whether `MistralLarge5Indexer.forward` can `3x` TP-shard `q_input_norm` + `q_quant_scale_clear`."""
    if (
        torch is None
        or not is_sm121_indexer_enabled()
        or not is_sm121_indexer_tp_shard_enabled()
        or not isinstance(hidden_states, torch.Tensor)
        or hidden_states.dtype != torch.bfloat16
        or hidden_states.ndim < 2
    ):
        return None

    dev = hidden_states.device
    if dev.type != "cuda" and not (_allow_dsa_cpu_host_execution() and dev.type == "cpu"):
        return None
    if _is_stream_capturing(dev) or _detect_dcp_world_size() > 1:
        return None

    lib = load_sm121_dsa_lib()
    if lib is None:
        return None

    fp8_dtypes = {torch.uint8}
    if hasattr(torch, "float8_e4m3fn"):
        fp8_dtypes.add(torch.float8_e4m3fn)
    if (
        not isinstance(kv_cache, torch.Tensor)
        or kv_cache.device != dev
        or kv_cache.dtype not in fp8_dtypes
        or kv_cache.ndim != 3
        or int(kv_cache.shape[2]) != INDEXER_FP8_ROW_BYTES
        or int(kv_cache.shape[1]) <= 0
        or (int(kv_cache.shape[1]) % 32) != 0
        or int(kv_cache.stride(-1)) != 1
    ):
        return None

    n_heads = int(getattr(idx_mod, "n_heads", 0) or 0)
    n_pad = int(getattr(idx_mod, "n_heads_padded", n_heads) or 0)
    head_dim = int(getattr(idx_mod, "head_dim", 0) or 0)
    if head_dim != INDEXER_HEAD_DIM or n_heads <= 0 or n_pad < n_heads or (n_pad % 8) != 0 or n_pad > 64:
        return None

    topk_buf = getattr(idx_mod, "topk_indices_buffer", None)
    if (
        not isinstance(topk_buf, torch.Tensor)
        or topk_buf.device != dev
        or topk_buf.dtype != torch.int32
        or topk_buf.ndim != 2
        or int(topk_buf.stride(-1)) != 1
    ):
        return None
    topk_tokens = int(getattr(idx_mod, "topk_tokens", int(topk_buf.shape[1])) or 0)
    if topk_tokens <= 0 or topk_tokens > 4096 or int(topk_buf.shape[1]) < topk_tokens:
        return None

    tp_ctx_override = getattr(idx_mod, "_nemochonk_tp_context", None)
    if (
        isinstance(tp_ctx_override, tuple)
        and len(tp_ctx_override) == 3
    ):
        eff_tp_size, eff_tp_rank, eff_tp_group = (
            int(tp_ctx_override[0]),
            int(tp_ctx_override[1]),
            tp_ctx_override[2],
        )
    else:
        eff_tp_size, eff_tp_rank, eff_tp_group = _resolve_indexer_tp_context()
    if (
        eff_tp_size <= 1
        or not (0 <= eff_tp_rank < eff_tp_size)
        or eff_tp_group is None
        or not hasattr(eff_tp_group, "all_gather")
    ):
        return None

    meta = getattr(idx_mod, "_nemochonk_runtime_attn_metadata", None)
    if meta is None:
        meta, _ = _resolve_layer_attn_metadata(encoded_prefix)
    if meta is None and raw_prefix and raw_prefix != encoded_prefix:
        meta, _ = _resolve_layer_attn_metadata(raw_prefix)
    if meta is None:
        return None

    num_decode_tokens = int(getattr(meta, "num_decode_tokens", 0) or 0)
    num_prefill_tokens = int(getattr(meta, "num_prefill_tokens", 0) or 0)
    if num_decode_tokens != 0 or num_prefill_tokens < sm121_indexer_tp_shard_min_tokens():
        return None

    flat_h = hidden_states if hidden_states.ndim == 2 else hidden_states.reshape(-1, hidden_states.shape[-1])
    m_total = int(flat_h.shape[0])
    if (
        m_total != num_prefill_tokens
        or m_total > INDEXER_Q_QUANT_MAX_M
        or int(topk_buf.shape[0]) < m_total
    ):
        return None

    pf_meta = getattr(meta, "prefill", None)
    chunks = getattr(pf_meta, "chunks", None) if pf_meta is not None else None
    if not chunks:
        return None
    page_size = int(kv_cache.shape[1])
    cursor = 0
    for chunk in chunks:
        t_start = int(getattr(chunk, "token_start", 0))
        t_end = int(getattr(chunk, "token_end", 0))
        m_chunk = t_end - t_start
        if m_chunk <= 0:
            continue
        if t_start != cursor or t_end > m_total:
            return None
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
            return None
        for t in (bt, cu_sl, ks, ke):
            if t.device != dev or t.dtype != torch.int32 or int(t.stride(-1)) != 1:
                return None
        if bt.ndim != 2 or cu_sl.ndim != 1 or ks.ndim != 1 or ke.ndim != 1:
            return None
        if n_reqs <= 0 or int(bt.shape[0]) < n_reqs or int(cu_sl.shape[0]) < (n_reqs + 1):
            return None
        if int(ks.shape[0]) < m_chunk or int(ke.shape[0]) < m_chunk:
            return None
        chunk_max_w = max(1, min(int(bt.shape[1]) * page_size, max(1, tot_sl)))
        if _get_indexer_scratch(lib, dev, m_chunk, chunk_max_w) is None:
            return None
        cursor += m_chunk
    if cursor != m_total:
        return None

    rows_per_rank = (m_total + eff_tp_size - 1) // eff_tp_size
    rank_s = min(m_total, eff_tp_rank * rows_per_rank)
    rank_e = min(m_total, (eff_tp_rank + 1) * rows_per_rank)
    return meta, eff_tp_size, eff_tp_rank, eff_tp_group, rows_per_rank, rank_s, rank_e, topk_tokens


def _make_ml5_indexer_forward_wrapper(orig_forward: Any, encode_layer_name_fn: Any = None) -> Any:
    if getattr(orig_forward, "_spark_nemochonk_sm121_prologue_wrapped", False):
        return orig_forward

    def _encode_prefix(prefix: Any) -> Any:
        if encode_layer_name_fn is not None:
            return encode_layer_name_fn(prefix)
        with contextlib.suppress(Exception):
            from vllm.utils.torch_utils import _encode_layer_name

            return _encode_layer_name(prefix)
        return prefix

    def wrapped_ml5_indexer_forward(self: Any, hidden_states: Any) -> Any:
        is_compiling = bool(
            torch is not None
            and hasattr(torch, "compiler")
            and torch.compiler.is_compiling()
        )
        if not getattr(self, "use_fused_fp8", False):
            return orig_forward(self, hidden_states)
        if not is_sm121_indexer_prologue_enabled() and not is_compiling:
            return orig_forward(self, hidden_states)

        idx_id = getattr(self, "_nemochonk_ml5_indexer_id", None)
        if idx_id is None or int(idx_id) not in _REGISTERED_ML5_INDEXERS:
            idx_id = register_ml5_indexer_layer(self)
            self._nemochonk_ml5_indexer_id = idx_id  # type: ignore[attr-defined]

        _ensure_prologue_custom_op_registered()
        has_prologue_op = bool(
            torch is not None
            and hasattr(torch.ops, "vllm")
            and hasattr(torch.ops.vllm, "nemochonk_sm121_indexer_prologue")
        )
        k_cache_obj = getattr(self, "k_cache", None)
        kv_cache = getattr(k_cache_obj, "kv_cache", None)
        raw_prefix = getattr(k_cache_obj, "prefix", "")
        encoded_prefix = _encode_prefix(raw_prefix)

        # Wave 12B `3x` TP-Sharded Prefill (`q_input_norm` + `q_quant_scale_clear` on `[rank_s:rank_e]`):
        # - Keeps `wk_weights_proj` + `k_norm_cache_write` full `[M]` so every rank's `indexer_k_cache`
        #   stays 100% populated.
        # - Runs `q_input_norm` ONLY on `hidden_states[rank_s:rank_e]` (`LayerNorm` is 100% per-row
        #   independent -> `0-ULP`!) and keeps `wq_b` batch-invariant on `[M, H]`.
        # - Passes `q_local` (`[rank_e - rank_s, 8, 128]`) + `weights[rank_s:rank_e]` directly to
        #   `sm121_indexer_q_quant_scale_clear` (`M <= 65535`, `-12` Triton launches/chunk).
        tp_plan = (
            _resolve_ml5_indexer_tp_prefill_plan(
                self, hidden_states, kv_cache, encoded_prefix, raw_prefix
            )
            if not is_compiling
            else None
        )
        if tp_plan is not None:
            meta, eff_tp_size, eff_tp_rank, eff_tp_group, rows_per_rank, rank_s, rank_e, topk_tokens = tp_plan
            flat_h = (
                hidden_states
                if hidden_states.ndim == 2
                else hidden_states.reshape(-1, hidden_states.shape[-1])
            )
            m_total, h_dim = int(flat_h.shape[0]), int(flat_h.shape[1])
            m_local = max(0, rank_e - rank_s)
            n_heads = int(self.n_heads)
            head_dim = int(self.head_dim)
            n_pad = int(self.n_heads_padded)

            kw, _ = self.wk_weights_proj(hidden_states)
            k, weights_full = kw.split([head_dim, n_heads], dim=-1)
            if (
                torch is not None
                and hasattr(torch.ops, "vllm")
                and hasattr(torch.ops.vllm, "mistral_large5_indexer_k_norm_cache_write")
            ):
                torch.ops.vllm.mistral_large5_indexer_k_norm_cache_write(
                    k,
                    self.k_norm.weight,
                    self.k_norm.bias,
                    float(getattr(self.k_norm, "eps", getattr(self.k_norm, "variance_epsilon", 1e-6))),
                    kv_cache,
                    encoded_prefix,
                    float(getattr(self, "k_amax_floor", 1e-10)),
                )
            elif callable(getattr(self, "_k_norm_cache_write", None)):
                self._k_norm_cache_write(k, kv_cache, encoded_prefix)

            if m_local > 0:
                q_in_local = self.q_input_norm(flat_h[rank_s:rank_e])
                q_in_buf = _get_indexer_tp_qin_buf(
                    flat_h.device, m_total, h_dim, eff_tp_rank, rank_s, rank_e
                )
                q_in_buf[rank_s:rank_e].copy_(q_in_local)
                wq_in = q_in_buf if hidden_states.ndim == 2 else q_in_buf.view_as(hidden_states)
                q_full, _ = self.wq_b(wq_in)
                q_local = q_full.view(m_total, n_heads, head_dim)[rank_s:rank_e]
            else:
                q_local = torch.empty((0, n_heads, head_dim), dtype=torch.bfloat16, device=flat_h.device)
            weights_local = weights_full.reshape(m_total, n_heads)[rank_s:rank_e]

            local_topk = _get_indexer_tp_local_buf(flat_h.device, rows_per_rank, topk_tokens)
            local_topk_clear = local_topk[:m_local] if m_local > 0 else None
            aot_qw = try_sm121_indexer_q_quant_scale_clear(
                q_local,
                weights_local,
                n_pad,
                float(self.weights_scale),
                float(self.q_amax_floor),
                local_topk_clear,
            )
            if aot_qw is not None:
                q_fp8_local, weights_f32_local = aot_qw
            elif (
                torch is not None
                and hasattr(torch.ops, "vllm")
                and hasattr(torch.ops.vllm, "mistral_large5_indexer_q_quant_scale")
            ):
                q_fp8_local, weights_f32_local = torch.ops.vllm.mistral_large5_indexer_q_quant_scale(
                    q_local,
                    weights_local,
                    n_pad,
                    float(self.weights_scale),
                    float(self.q_amax_floor),
                    local_topk_clear,
                )
            else:
                return orig_forward(self, hidden_states)

            topk_buf = self.topk_indices_buffer
            if try_sm121_dsa_indexer_from_metadata(
                q_fp8=q_fp8_local,
                weights=weights_f32_local,
                kv_cache=kv_cache,
                metadata=meta,
                topk_indices_buffer=topk_buf,
                topk_tokens=topk_tokens,
                tp_size=eff_tp_size,
                tp_rank=eff_tp_rank,
                tp_group=eff_tp_group,
                q_tp_shard_offset=eff_tp_rank * rows_per_rank,
            ):
                return topk_buf
            return orig_forward(self, hidden_states)

        if has_prologue_op and isinstance(kv_cache, torch.Tensor):
            q_in, weights = torch.ops.vllm.nemochonk_sm121_indexer_prologue(
                hidden_states,
                kv_cache,
                int(idx_id),
                int(self.n_heads),
                encoded_prefix,
            )
        else:
            q_in, weights = apply_registered_ml5_indexer_prologue(
                int(idx_id),
                hidden_states,
                kv_cache,
                encoded_prefix,
            )

        q, _ = self.wq_b(q_in)
        q = q.view(-1, int(self.n_heads), int(self.head_dim))

        if (
            torch is not None
            and hasattr(torch.ops, "vllm")
            and hasattr(torch.ops.vllm, "mistral_large5_indexer_q_quant_scale")
        ):
            if not is_compiling and not _CUSTOM_OP_REGISTER_HOOKED:
                aot_qw = try_sm121_indexer_q_quant_scale_clear(
                    q,
                    weights,
                    int(self.n_heads_padded),
                    float(self.weights_scale),
                    float(self.q_amax_floor),
                    getattr(self, "topk_indices_buffer", None),
                )
            else:
                aot_qw = None
            if aot_qw is not None:
                q_fp8, weights = aot_qw
            else:
                q_fp8, weights = torch.ops.vllm.mistral_large5_indexer_q_quant_scale(
                    q,
                    weights,
                    int(self.n_heads_padded),
                    float(self.weights_scale),
                    float(self.q_amax_floor),
                    getattr(self, "topk_indices_buffer", None),
                )
        else:
            aot_qw = try_sm121_indexer_q_quant_scale_clear(
                q,
                weights,
                int(self.n_heads_padded),
                float(self.weights_scale),
                float(self.q_amax_floor),
                getattr(self, "topk_indices_buffer", None),
            )
            if aot_qw is None:
                return orig_forward(self, hidden_states)
            q_fp8, weights = aot_qw

        return self.indexer_op(hidden_states, q_fp8, None, weights)

    wrapped_ml5_indexer_forward._spark_nemochonk_sm121_prologue_wrapped = True  # type: ignore[attr-defined]
    wrapped_ml5_indexer_forward._spark_nemochonk_orig = orig_forward  # type: ignore[attr-defined]
    return wrapped_ml5_indexer_forward


def _install_ml5_indexer_prologue_hooks(root: Any = None) -> bool:
    """Wrap `MistralLarge5Indexer.forward` for 1-launch AoT SM121 Indexer prologue + `q_quant_scale_clear`."""
    global _ML5_INDEXER_CLS_HOOKED
    _ensure_prologue_custom_op_registered()
    hooked_any = False

    with contextlib.suppress(ImportError):
        from vllm.models.mistral.mistral_large5.nvidia import indexer as ml5_idx_mod

        cls = getattr(ml5_idx_mod, "MistralLarge5Indexer", None)
        if cls is not None and hasattr(cls, "forward"):
            if not getattr(cls.forward, "_spark_nemochonk_sm121_prologue_wrapped", False):
                cls.forward = _make_ml5_indexer_forward_wrapper(
                    cls.forward,
                    encode_layer_name_fn=getattr(ml5_idx_mod, "_encode_layer_name", None),
                )
            _ML5_INDEXER_CLS_HOOKED = True
            hooked_any = True

    if root is not None and hasattr(root, "modules"):
        for mod in root.modules():
            if mod.__class__.__name__ == "MistralLarge5Indexer" or (
                hasattr(mod, "q_input_norm")
                and hasattr(mod, "wk_weights_proj")
                and hasattr(mod, "k_norm")
                and hasattr(mod, "indexer_op")
            ):
                register_ml5_indexer_layer(mod)
                cls_m = mod.__class__
                if hasattr(cls_m, "forward") and not getattr(
                    cls_m.forward, "_spark_nemochonk_sm121_prologue_wrapped", False
                ):
                    cls_m.forward = _make_ml5_indexer_forward_wrapper(cls_m.forward)
                hooked_any = True

    return hooked_any or _ML5_INDEXER_CLS_HOOKED


def _install_custom_op_registration_hook() -> bool:
    """Wrap `vllm.utils.torch_utils.direct_register_custom_op` before `sparse_attn_indexer` & `indexer` load."""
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
        elif op_name == "mistral_large5_indexer_q_quant_scale":
            op_func = _make_q_quant_scale_op_wrapper(op_func)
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


def _flat_kv_row_view(
    blocks: Any,
    page_size: int,
    ext_fn: Any = None,
) -> tuple[Any, int] | None:
    """Return `(flat_rows_2d, block_stride_rows)` matching `vllm...sparse_utils.flat_kv_row_view`."""
    if callable(ext_fn):
        return ext_fn(blocks, page_size)
    with contextlib.suppress(ImportError):
        from vllm.v1.attention.backends.mla.sparse_utils import (
            flat_kv_row_view as _vllm_flat_kv_row_view,
        )

        return _vllm_flat_kv_row_view(blocks, page_size)

    if torch is None or not isinstance(blocks, torch.Tensor) or blocks.ndim != 3:
        return None
    ps = int(page_size)
    if ps <= 0 or int(blocks.shape[1]) != ps or int(blocks.stride(2)) != 1:
        return None
    num_blocks = int(blocks.shape[0])
    row_width = int(blocks.shape[2])
    if row_width <= 0 or int(blocks.stride(1)) != row_width:
        return None
    b_stride0 = int(blocks.stride(0))
    if b_stride0 > 0 and (b_stride0 % row_width) == 0:
        block_stride_rows = b_stride0 // row_width
    elif num_blocks <= 1:
        block_stride_rows = ps
    else:
        return None
    if block_stride_rows < ps:
        return None
    if blocks.is_contiguous() and block_stride_rows == ps:
        return blocks.view(num_blocks * ps, row_width), block_stride_rows
    total_rows = ((num_blocks - 1) * block_stride_rows + ps) if num_blocks > 0 else 0
    return blocks.as_strided((total_rows, row_width), (row_width, 1)), block_stride_rows


def _make_sparse_mqa_impl_forward_wrapper(
    orig_forward: Any,
    flat_kv_row_view_fn: Any = None,
) -> Any:
    """Wrap `SparseMQAImpl.forward` to translate logical `topk_indices` via `block_table` in-kernel.

    Eliminates stock Triton `triton_convert_req_index_to_global_index` (`-15` Triton launches
    and `-15` `global_indices[M, 2048]` DRAM roundtrips/cycle across `13` target + `2` MTP
    DSA layers) when `VLLM_NEMOCHONK_DSA_INLINE_PAGE_TRANSLATE="1"`, `dcp_world_size == 1`,
    and `attn_metadata.prefill is None`.
    """
    if getattr(orig_forward, "_spark_nemochonk_sm121_impl_fwd_wrapped", False):
        return orig_forward

    def wrapped_sparse_mqa_impl_forward(
        self: Any,
        layer: Any,
        query: Any,
        key: Any,
        value: Any,
        kv_cache: Any,
        attn_metadata: Any,
        output: Any,
        output_scale: Any = None,
        output_block_scale: Any = None,
    ) -> Any:
        if (
            output_scale is None
            and output_block_scale is None
            and attn_metadata is not None
            and torch is not None
            and is_dsa_inline_page_translate_enabled()
            and is_sm121_sparse_mqa_enabled()
            and int(getattr(self, "dcp_world_size", 1) or 1) == 1
            and getattr(attn_metadata, "prefill", None) is None
        ):
            num_tokens = int(getattr(attn_metadata, "num_actual_tokens", -1))
            if num_tokens == 0 and isinstance(output, torch.Tensor):
                return output[:0]
            topk_buf = getattr(layer, "topk_indices_buffer", None)
            block_table = getattr(attn_metadata, "block_table", None)
            token_to_req = getattr(attn_metadata, "token_to_req", None)
            if (
                num_tokens > 0
                and isinstance(query, torch.Tensor)
                and isinstance(output, torch.Tensor)
                and isinstance(kv_cache, torch.Tensor)
                and kv_cache.ndim == 4
                and isinstance(topk_buf, torch.Tensor)
                and topk_buf.ndim == 2
                and int(topk_buf.shape[0]) >= num_tokens
                and isinstance(block_table, torch.Tensor)
                and isinstance(token_to_req, torch.Tensor)
                and int(token_to_req.shape[0]) >= num_tokens
            ):
                page_size = int(kv_cache.shape[2])
                fkrv = None
                with contextlib.suppress(Exception):
                    fkrv = _flat_kv_row_view(
                        kv_cache[:, 0], page_size, ext_fn=flat_kv_row_view_fn
                    )
                if fkrv is not None:
                    rows, block_stride_rows = fkrv
                    q_slice = query[:num_tokens]
                    out_slice = output[:num_tokens]
                    topk_slice = topk_buf[:num_tokens].unsqueeze(1)
                    res = try_sm121_sparse_mqa_fwd(
                        q_slice,
                        rows.unsqueeze(1),
                        topk_slice,
                        float(getattr(self, "scale", MQA_HEAD_DIM**-0.5)),
                        attn_sink=None,
                        topk_length=None,
                        out=out_slice,
                        is_fp8=bool(getattr(self, "is_fp8", False)),
                        token_to_req=token_to_req[:num_tokens],
                        block_table=block_table,
                        page_size=page_size,
                        block_stride_rows=int(block_stride_rows),
                    )
                    if res is not None:
                        return out_slice

        return orig_forward(
            self,
            layer,
            query,
            key,
            value,
            kv_cache,
            attn_metadata,
            output,
            output_scale=output_scale,
            output_block_scale=output_block_scale,
        )

    wrapped_sparse_mqa_impl_forward._spark_nemochonk_sm121_impl_fwd_wrapped = True  # type: ignore[attr-defined]
    wrapped_sparse_mqa_impl_forward._spark_nemochonk_orig = orig_forward  # type: ignore[attr-defined]
    return wrapped_sparse_mqa_impl_forward


def _resolve_dsa_layer_runtime_kv_and_metadata(
    attn_layer: Any,
    *,
    attn_metadata: Any = None,
    kv_cache: Any = None,
    slot_mapping: Any = None,
) -> tuple[Any | None, Any | None, Any | None]:
    """Resolve `(attn_metadata, kv_cache_tensor, slot_mapping_tensor)` for a DSA `Attention` layer."""
    meta = attn_metadata
    kv_t = kv_cache
    sm_t = slot_mapping
    ve = 0
    layer_name = getattr(attn_layer, "layer_name", getattr(attn_layer, "prefix", None))

    if meta is None or kv_t is None or sm_t is None:
        with contextlib.suppress(Exception):
            from vllm.forward_context import get_forward_context

            ctx = get_forward_context()
            ve = int(getattr(ctx, "virtual_engine", 0) or 0)
            ctx_meta = getattr(ctx, "attn_metadata", None)
            if meta is None and ctx_meta is not None:
                if isinstance(ctx_meta, dict):
                    meta = ctx_meta.get(layer_name) if layer_name else None
                else:
                    meta = ctx_meta
            ctx_sm = getattr(ctx, "slot_mapping", None)
            if sm_t is None and ctx_sm is not None:
                if isinstance(ctx_sm, dict):
                    if layer_name and layer_name in ctx_sm:
                        sm_t = ctx_sm[layer_name]
                elif torch is not None and isinstance(ctx_sm, torch.Tensor):
                    sm_t = ctx_sm

    if meta is None:
        meta = getattr(attn_layer, "_nemochonk_runtime_attn_metadata", None)
    if kv_t is None:
        raw_kvc = getattr(attn_layer, "kv_cache", None)
        if isinstance(raw_kvc, (list, tuple)) and len(raw_kvc) > ve:
            kv_t = raw_kvc[ve]
        elif torch is not None and isinstance(raw_kvc, torch.Tensor):
            kv_t = raw_kvc
    if sm_t is None and meta is not None:
        sm_t = getattr(meta, "slot_mapping", None)
    return meta, kv_t, sm_t


def prepare_dsa_qkv_fp8_kv_write(
    dsa_attn_mod: Any,
    hidden_states: Any,
    *,
    attn_metadata: Any = None,
    kv_cache: Any = None,
    slot_mapping: Any = None,
) -> bool:
    """Track 10D-2: Arm `(kv_cache, slot_mapping)` on `dsa_attn_mod.qkv_proj` right before `qkv_proj(hidden_states)`.

    Active when `VLLM_NEMOCHONK_DSA_FUSED_FP8_KV_WRITE="1"`, `1 <= num_tokens <= 16`,
    `dcp_world_size == 1`, `impl.is_fp8 == True`, and `attn_metadata.prefill is None`.
    Clears the runtime context on any ineligible step so `consume_bf12_fp8_kv_written`
    returns `False` and `SparseMQAImpl.do_kv_cache_update` falls back cleanly to `write_fp8_rows`.
    """
    if torch is None or dsa_attn_mod is None:
        return False
    qkv_proj = getattr(dsa_attn_mod, "qkv_proj", None)
    attn_layer = getattr(dsa_attn_mod, "attn", None)
    if qkv_proj is None or attn_layer is None:
        return False

    try:
        attn_layer._nemochonk_qkv_proj_ref = weakref.ref(qkv_proj)
    except TypeError:
        attn_layer._nemochonk_qkv_proj_ref = lambda _q=qkv_proj: _q

    from .bf12_lossless import (
        attach_bf12_fp8_kv_epilogue,
        is_dsa_fused_fp8_kv_write_enabled,
        set_bf12_fp8_kv_runtime_context,
    )

    spec = getattr(qkv_proj, "_bf12_fp8_kv_spec", None)
    if spec is not None:
        spec.kv_cache = None
        spec.slot_mapping = None
        spec.written_last_step = False
        spec.last_m = 0

    packed = getattr(qkv_proj, "_bf12_csr_weight", None)
    impl = getattr(attn_layer, "impl", None)
    if packed is None or impl is None or not bool(getattr(impl, "is_fp8", False)):
        return False
    if int(getattr(impl, "dcp_world_size", 1) or 1) != 1:
        return False
    if not is_dsa_fused_fp8_kv_write_enabled():
        return False
    if not isinstance(hidden_states, torch.Tensor) or hidden_states.dtype != torch.bfloat16:
        return False
    if int(getattr(dsa_attn_mod, "kv_size", MQA_HEAD_DIM) or MQA_HEAD_DIM) != MQA_HEAD_DIM:
        return False
    if int(getattr(dsa_attn_mod, "v_size", MQA_HEAD_DIM) or MQA_HEAD_DIM) != MQA_HEAD_DIM:
        return False

    m_in = int(
        hidden_states.shape[0]
        if hidden_states.ndim == 2
        else hidden_states.reshape(-1, hidden_states.shape[-1]).shape[0]
    )
    if m_in < 1 or m_in > 16:
        return False

    meta, kv_t, sm_t = _resolve_dsa_layer_runtime_kv_and_metadata(
        attn_layer,
        attn_metadata=attn_metadata,
        kv_cache=kv_cache,
        slot_mapping=slot_mapping,
    )
    if meta is None or getattr(meta, "prefill", None) is not None:
        return False
    num_tokens = int(getattr(meta, "num_actual_tokens", m_in))
    if num_tokens < 1 or num_tokens > 16 or num_tokens != m_in:
        return False
    if not isinstance(kv_t, torch.Tensor) or kv_t.numel() == 0:
        return False
    if not isinstance(sm_t, torch.Tensor) or int(sm_t.numel()) < m_in:
        return False

    kv_view = (
        kv_t[:, 0]
        if (kv_t.ndim == 4 and int(kv_t.shape[1]) == 1)
        else kv_t
    )
    if spec is None:
        if kv_view.is_cuda and torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return False
        q_size = int(getattr(dsa_attn_mod, "q_size", int(packed.out_features) - 2 * MQA_HEAD_DIM))
        scale_floor = float(getattr(impl, "fp8_kv_cache_scale_floor", 0.0) or 0.0)
        if not attach_bf12_fp8_kv_epilogue(
            qkv_proj,
            scale_floor=scale_floor,
            kv_row_offset=q_size,
            device=kv_view.device,
        ):
            return False

    set_bf12_fp8_kv_runtime_context(
        qkv_proj,
        kv_cache=kv_view,
        slot_mapping=sm_t.reshape(-1)[:m_in],
    )
    return True


def bind_dsa_attention_fp8_kv_glue(dsa_attn_mod: Any) -> bool:
    """Bind Track 10D-2 pre-`qkv_proj` runtime context hook & `attn -> qkv_proj` reference onto a DSA module."""
    if dsa_attn_mod is None:
        return False
    qkv_proj = getattr(dsa_attn_mod, "qkv_proj", None)
    attn_layer = getattr(dsa_attn_mod, "attn", None)
    if qkv_proj is None or attn_layer is None:
        return False

    try:
        dsa_ref = weakref.ref(dsa_attn_mod)
    except TypeError:
        dsa_ref = lambda _m=dsa_attn_mod: _m
    try:
        attn_layer._nemochonk_qkv_proj_ref = weakref.ref(qkv_proj)
    except TypeError:
        attn_layer._nemochonk_qkv_proj_ref = lambda _q=qkv_proj: _q

    if not callable(getattr(qkv_proj, "_nemochonk_pre_linear_hook", None)):
        from .bf12_lossless import (
            _ensure_epilogue_linear_custom_op_registered,
            register_epilogue_linear,
        )

        def _pre_qkv_hook(_linear: Any, x_in: Any, _dsa_ref: Any = dsa_ref) -> None:
            owner = _dsa_ref()
            if owner is not None:
                prepare_dsa_qkv_fp8_kv_write(owner, x_in)

        qkv_proj._nemochonk_pre_linear_hook = _pre_qkv_hook
        qkv_proj._nemochonk_epilogue_id = register_epilogue_linear(qkv_proj)
        _ensure_epilogue_linear_custom_op_registered()
    return True


def _make_sparse_mqa_do_kv_cache_update_wrapper(orig_do_kv_update: Any) -> Any:
    """Wrap `SparseMQAImpl.do_kv_cache_update` to bypass `_write_fp8_rows_kernel` when written by `qkv_proj` (`10D-2`)."""
    if getattr(orig_do_kv_update, "_spark_nemochonk_sm121_fp8_kv_wrapped", False):
        return orig_do_kv_update

    from .bf12_lossless import consume_bf12_fp8_kv_written

    def wrapped_do_kv_cache_update(
        self: Any,
        layer: Any,
        key: Any,
        value: Any,
        kv_cache: Any,
        slot_mapping: Any,
    ) -> Any:
        if bool(getattr(self, "is_fp8", False)) and layer is not None:
            qkv_ref = getattr(layer, "_nemochonk_qkv_proj_ref", None)
            qkv_proj = (
                qkv_ref()
                if callable(qkv_ref)
                else getattr(layer, "_nemochonk_qkv_proj", None)
            )
            if qkv_proj is not None:
                m_rows = (
                    int(key.reshape(-1, key.shape[-1]).shape[0])
                    if (torch is not None and isinstance(key, torch.Tensor) and key.ndim >= 2)
                    else None
                )
                if consume_bf12_fp8_kv_written(qkv_proj, m=m_rows):
                    return None
        return orig_do_kv_update(self, layer, key, value, kv_cache, slot_mapping)

    wrapped_do_kv_cache_update._spark_nemochonk_sm121_fp8_kv_wrapped = True  # type: ignore[attr-defined]
    wrapped_do_kv_cache_update._spark_nemochonk_orig = orig_do_kv_update  # type: ignore[attr-defined]
    return wrapped_do_kv_cache_update


def _patch_dsa_attention_cls(attn_cls: Any) -> bool:
    if attn_cls is None or not isinstance(attn_cls, type):
        return False
    orig_init = getattr(attn_cls, "__init__", None)
    if not callable(orig_init):
        return False
    if getattr(orig_init, "_spark_nemochonk_dsa_fp8_kv_init_wrapped", False):
        return True

    def wrapped_dsa_attn_init(self: Any, *args: Any, **kwargs: Any) -> None:
        orig_init(self, *args, **kwargs)
        bind_dsa_attention_fp8_kv_glue(self)

    wrapped_dsa_attn_init._spark_nemochonk_dsa_fp8_kv_init_wrapped = True  # type: ignore[attr-defined]
    attn_cls.__init__ = wrapped_dsa_attn_init
    return True


def _install_sparse_mqa_module_hooks(root: Any = None) -> bool:
    """Wrap `SparseMQAImpl.{forward,do_kv_cache_update}`, `MistralSparseMQAAttention`, & Triton sparse MQA fns."""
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
        smqa_impl_cls = getattr(smqa, "SparseMQAImpl", None)
        if smqa_impl_cls is not None:
            if callable(getattr(smqa_impl_cls, "forward", None)):
                smqa_impl_cls.forward = _make_sparse_mqa_impl_forward_wrapper(
                    smqa_impl_cls.forward,
                    flat_kv_row_view_fn=getattr(smqa, "flat_kv_row_view", None),
                )
            if callable(getattr(smqa_impl_cls, "do_kv_cache_update", None)):
                smqa_impl_cls.do_kv_cache_update = _make_sparse_mqa_do_kv_cache_update_wrapper(
                    smqa_impl_cls.do_kv_cache_update
                )
        _patch_dsa_attention_cls(getattr(smqa, "MistralSparseMQAAttention", None))
        hooked_any = True

    # Upgrade any already-instantiated `MistralSparseMQAAttention` & `SparseMQAImpl` backends under `root`:
    if root is not None and hasattr(root, "modules"):
        for mod in root.modules():
            if hasattr(mod, "qkv_proj") and hasattr(mod, "attn"):
                if bind_dsa_attention_fp8_kv_glue(mod):
                    hooked_any = True
                _patch_dsa_attention_cls(mod.__class__)
            impl = mod if mod.__class__.__name__ == "SparseMQAImpl" else getattr(mod, "impl", None)
            if impl is None or (
                impl.__class__.__name__ != "SparseMQAImpl"
                and not callable(getattr(impl, "do_kv_cache_update", None))
            ):
                continue
            impl_cls = impl.__class__
            if impl_cls.__name__ == "SparseMQAImpl" and callable(getattr(impl_cls, "forward", None)) and not getattr(
                impl_cls.forward, "_spark_nemochonk_sm121_impl_fwd_wrapped", False
            ):
                impl_cls.forward = _make_sparse_mqa_impl_forward_wrapper(impl_cls.forward)
                hooked_any = True
            if callable(getattr(impl_cls, "do_kv_cache_update", None)) and not getattr(
                impl_cls.do_kv_cache_update, "_spark_nemochonk_sm121_fp8_kv_wrapped", False
            ):
                impl_cls.do_kv_cache_update = _make_sparse_mqa_do_kv_cache_update_wrapper(
                    impl_cls.do_kv_cache_update
                )
                hooked_any = True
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


class _SparseMQADraftMetaSupportDescriptor:
    """Non-data descriptor advertising `supports_draft_decode_metadata_update` when `dcp_size == 1`."""

    def __get__(self, obj: Any, objtype: Any = None) -> bool:
        del objtype
        if not is_inplace_draft_meta_enabled():
            return False
        if obj is None:
            return True
        return int(getattr(obj, "dcp_size", 1) or 1) == 1


def _extract_optional_slot_mapping_and_seq_lens(
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[Any | None, Any | None]:
    """Extract optional `(slot_mapping, seq_lens)` if a vLLM fork passes extra args to `update_draft_decode_metadata`."""
    slot_mapping = kwargs.get("slot_mapping")
    seq_lens = kwargs.get("seq_lens")
    common = kwargs.get("common_attn_metadata")
    if common is not None:
        if slot_mapping is None:
            slot_mapping = getattr(common, "slot_mapping", None)
        if seq_lens is None:
            seq_lens = getattr(common, "seq_lens", None)
    for arg in args:
        if arg is None:
            continue
        if hasattr(arg, "slot_mapping") or hasattr(arg, "seq_lens"):
            if slot_mapping is None:
                slot_mapping = getattr(arg, "slot_mapping", None)
            if seq_lens is None:
                seq_lens = getattr(arg, "seq_lens", None)
        elif (
            slot_mapping is None
            and torch is not None
            and isinstance(arg, torch.Tensor)
            and arg.ndim == 1
            and arg.dtype == torch.int64
        ):
            slot_mapping = arg
    return slot_mapping, seq_lens


def _sync_slot_mapping_inplace(dst_slot_mapping: Any, src_slot_mapping: Any) -> None:
    if (
        torch is None
        or not isinstance(dst_slot_mapping, torch.Tensor)
        or not isinstance(src_slot_mapping, torch.Tensor)
    ):
        return
    n_tok = min(int(dst_slot_mapping.shape[0]), int(src_slot_mapping.shape[0]))
    if n_tok > 0 and int(dst_slot_mapping.data_ptr()) != int(src_slot_mapping.data_ptr()):
        dst_slot_mapping[:n_tok].copy_(src_slot_mapping[:n_tok])


def update_sparse_mqa_draft_decode_metadata(
    builder: Any,
    metadata: Any,
    *args: Any,
    **kwargs: Any,
) -> None:
    """In-place `SparseMQAMetadataBuilder.update_draft_decode_metadata` (`0` rebuilds, capture-safe).

    In uniform 1-token/req draft decode (`prefill is None`, `dcp_size == 1`):
    - `num_actual_tokens`, `num_fp8_tokens`, `block_table`, and `token_to_req` are invariant
      across draft decode steps `1 .. K-1` and reside in persistent GPU buffers.
    - `metadata.slot_mapping` is a persistent view into `BlockTables.slot_mappings[group_id, :M]`,
      which `BlockTables.compute_slot_mappings(...)` updates in place before this call (or is
      copied in place if an explicit `slot_mapping` tensor with a distinct address is supplied).
    """
    if not is_inplace_draft_meta_enabled() or int(getattr(builder, "dcp_size", 1) or 1) > 1:
        raise NotImplementedError("SparseMQA in-place draft decode metadata update is disabled")
    if metadata is None or int(getattr(metadata, "num_actual_tokens", 0) or 0) <= 0:
        return None
    if getattr(metadata, "prefill", None) is not None:
        raise NotImplementedError(
            "SparseMQAMetadata with active prefill workspace cannot be updated as draft decode"
        )
    opt_sm, _ = _extract_optional_slot_mapping_and_seq_lens(args, kwargs)
    if opt_sm is not None:
        _sync_slot_mapping_inplace(getattr(metadata, "slot_mapping", None), opt_sm)
    # Pinned upstream PR #77292: `token_to_req` views a builder scratch buffer that
    # eager `build()` calls overwrite.  Restore the uniform draft mapping
    # `[0, 1, ..., B-1]` in place inside every captured draft step.
    num_tokens = int(getattr(metadata, "num_actual_tokens", 0) or 0)
    token_to_req = getattr(metadata, "token_to_req", None)
    if torch is not None and isinstance(token_to_req, torch.Tensor) and num_tokens > 0:
        if int(token_to_req.numel()) < num_tokens:
            raise RuntimeError(
                f"SparseMQA token_to_req numel {int(token_to_req.numel())} < num_actual_tokens {num_tokens}"
            )
        arange = getattr(builder, "arange_buffer", None)
        if not isinstance(arange, torch.Tensor) or int(arange.numel()) < num_tokens:
            arange = torch.arange(
                num_tokens, dtype=torch.int32, device=token_to_req.device
            )
        token_to_req[:num_tokens].copy_(
            arange[:num_tokens].to(
                dtype=token_to_req.dtype, device=token_to_req.device
            )
        )
    return None


def _patch_sparse_mqa_metadata_builder_cls(builder_cls: Any) -> bool:
    if builder_cls is None or not isinstance(builder_cls, type):
        return False
    if getattr(builder_cls, "_spark_nemochonk_inplace_draft_meta_hooked", False):
        return True

    builder_cls.supports_draft_decode_metadata_update = _SparseMQADraftMetaSupportDescriptor()
    orig_init = getattr(builder_cls, "__init__", None)
    if callable(orig_init) and not getattr(orig_init, "_spark_nemochonk_inplace_draft_init", False):

        def wrapped_sparse_mqa_builder_init(self: Any, *args: Any, **kwargs: Any) -> None:
            orig_init(self, *args, **kwargs)
            # Clear any eager bool override so dynamic env gating via descriptor applies cleanly:
            self.__dict__.pop("supports_draft_decode_metadata_update", None)
            # Pinned builders only allocate `token_to_req_buffer`; mirror the
            # arange buffer added upstream in PR #77292 so the in-place update can
            # restore `token_to_req` without a per-step allocation.
            if torch is not None:
                token_buf = getattr(self, "token_to_req_buffer", None)
                arange = getattr(self, "arange_buffer", None)
                if isinstance(token_buf, torch.Tensor) and (
                    not isinstance(arange, torch.Tensor)
                    or int(arange.numel()) < int(token_buf.numel())
                ):
                    self.arange_buffer = torch.arange(
                        int(token_buf.numel()),
                        dtype=torch.int32,
                        device=token_buf.device,
                    )

        wrapped_sparse_mqa_builder_init._spark_nemochonk_inplace_draft_init = True  # type: ignore[attr-defined]
        builder_cls.__init__ = wrapped_sparse_mqa_builder_init

    def _sparse_mqa_update_method(self: Any, metadata: Any, *args: Any, **kwargs: Any) -> None:
        return update_sparse_mqa_draft_decode_metadata(self, metadata, *args, **kwargs)

    _sparse_mqa_update_method._spark_nemochonk_inplace_draft_update = True  # type: ignore[attr-defined]
    builder_cls.update_draft_decode_metadata = _sparse_mqa_update_method
    builder_cls._spark_nemochonk_inplace_draft_meta_hooked = True  # type: ignore[attr-defined]
    return True


def _has_deep_gemm_runtime() -> bool:
    with contextlib.suppress(Exception):
        from vllm.utils.deep_gemm import has_deep_gemm

        return bool(has_deep_gemm())
    return False


def _indexer_builder_supports_sm121_inplace(builder: Any) -> bool:
    if not is_inplace_draft_meta_enabled():
        return False
    if builder is None:
        return True
    if int(getattr(builder, "dcp_world_size", 1) or 1) != 1:
        return False
    if int(getattr(builder, "pcp_world_size", 1) or 1) != 1 or bool(
        getattr(builder, "use_pcp", False)
    ):
        return False
    if int(getattr(builder, "compress_ratio", 1) or 1) != 1:
        return False
    return True


class _IndexerDraftMetaSupportDescriptor:
    """Non-data descriptor advertising SM121 non-DeepGEMM indexer draft metadata updates."""

    def __get__(self, obj: Any, objtype: Any = None) -> bool:
        del objtype
        return _indexer_builder_supports_sm121_inplace(obj)


def update_indexer_draft_decode_metadata_sm121(
    builder: Any,
    metadata: Any,
    *args: Any,
    orig_update: Any = None,
    **kwargs: Any,
) -> Any:
    """Capture-safe SM121 in-place `DeepseekV32IndexerMetadata` / `KimiK3Indexer` draft refresh.

    Upstream `DeepseekV32IndexerMetadataBuilder` disables `supports_draft_decode_metadata_update`
    whenever `has_deep_gemm()` is False (which holds on SM121 GB10) because its
    `update_draft_decode_metadata` calls `get_paged_mqa_logits_metadata` unguarded.
    On SM121 (`dcp_world_size == 1`, `compress_ratio == 1`), `metadata.slot_mapping` aliases
    `BlockTables.slot_mappings` in place and only `metadata.decode.seq_lens` (`[B, 1]` or
    `[B, width]` persistent buffer view) needs to be refreshed from `metadata.seq_lens[:B]`.
    """
    if _has_deep_gemm_runtime() and callable(orig_update):
        return orig_update(builder, metadata, *args, **kwargs)
    if not _indexer_builder_supports_sm121_inplace(builder):
        if callable(orig_update):
            return orig_update(builder, metadata, *args, **kwargs)
        raise NotImplementedError("Indexer in-place draft decode metadata update is disabled")
    if metadata is None:
        return None

    opt_sm, opt_sl = _extract_optional_slot_mapping_and_seq_lens(args, kwargs)
    if opt_sm is not None:
        _sync_slot_mapping_inplace(getattr(metadata, "slot_mapping", None), opt_sm)

    num_decode_tokens = int(getattr(metadata, "num_decode_tokens", 0) or 0)
    if num_decode_tokens <= 0:
        return None
    decode = getattr(metadata, "decode", None)
    if decode is None or torch is None:
        return None

    dec_sl = getattr(decode, "seq_lens", None)
    num_decodes = int(getattr(metadata, "num_decodes", 0) or 0)
    if not isinstance(dec_sl, torch.Tensor) or num_decodes <= 0:
        return None

    if dec_sl.ndim == 1:
        if int(dec_sl.shape[0]) < num_decodes:
            raise RuntimeError(
                f"Indexer decode.seq_lens length {int(dec_sl.shape[0])} < num_decodes {num_decodes}"
            )
        seq_lens_2d = dec_sl[:num_decodes].view(num_decodes, 1)
    elif dec_sl.ndim == 2 and int(dec_sl.shape[0]) == num_decodes:
        seq_lens_2d = dec_sl
    else:
        raise RuntimeError(
            f"Unexpected indexer decode.seq_lens shape {tuple(dec_sl.shape)} for num_decodes={num_decodes}"
        )

    src_sl = opt_sl
    if src_sl is None:
        src_sl = getattr(decode, "global_seq_lens", None)
    if src_sl is None:
        src_sl = getattr(metadata, "seq_lens", None)
    if not isinstance(src_sl, torch.Tensor) or int(src_sl.shape[0]) < num_decodes:
        raise RuntimeError("Indexer metadata missing valid seq_lens tensor for in-place draft update")
    global_seq_lens = src_sl[:num_decodes]

    width = int(seq_lens_2d.shape[1])
    if width == 1:
        flat_dst = seq_lens_2d.view(-1)
        if int(flat_dst.data_ptr()) != int(global_seq_lens.data_ptr()):
            flat_dst.copy_(global_seq_lens)
    else:
        num_seq_lens = num_decodes * width
        global_buf = getattr(builder, "global_decode_seq_lens_buffer", None)
        offsets_buf = getattr(builder, "offsets_buffer", None)
        if (
            isinstance(global_buf, torch.Tensor)
            and int(global_buf.numel()) >= num_seq_lens
            and isinstance(offsets_buf, torch.Tensor)
            and int(offsets_buf.numel()) >= width
        ):
            expanded = global_buf[:num_seq_lens].view_as(seq_lens_2d)
            torch.add(global_seq_lens.unsqueeze(1), offsets_buf[:width], out=expanded)
            expanded.add_(1 - width).clamp_(min=0)
            seq_lens_2d.copy_(expanded)
        else:
            offs = torch.arange(width, device=seq_lens_2d.device, dtype=seq_lens_2d.dtype)
            expanded = (global_seq_lens.unsqueeze(1) + offs + (1 - width)).clamp_(min=0)
            seq_lens_2d.copy_(expanded)

    # Pinned upstream `update_draft_decode_metadata` also refreshes the per-step
    # decode block table / gather indices / decode lengths.  These fields may be
    # builder-owned copies rather than views of the runner buffers, so omitting
    # them leaves step >= 2 reading the step-1 rows.
    meta_bt = getattr(metadata, "block_table", None)
    dec_bt = getattr(decode, "block_table", None)
    if torch is not None and isinstance(meta_bt, torch.Tensor) and isinstance(dec_bt, torch.Tensor):
        if int(dec_bt.data_ptr()) != int(meta_bt.data_ptr()):
            rows_bt = min(
                num_decode_tokens, int(dec_bt.shape[0]), int(meta_bt.shape[0])
            )
            if rows_bt > 0:
                dec_bt[:rows_bt].copy_(
                    meta_bt[:rows_bt].to(device=dec_bt.device, dtype=dec_bt.dtype)
                )
    dec_indices = getattr(decode, "indices", None)
    if torch is not None and isinstance(dec_indices, torch.Tensor):
        arange = getattr(builder, "arange_buffer", None)
        if not isinstance(arange, torch.Tensor) or int(arange.numel()) < num_decode_tokens:
            arange = torch.arange(
                num_decode_tokens,
                dtype=dec_indices.dtype,
                device=dec_indices.device,
            )
        dec_indices[:num_decode_tokens].copy_(
            arange[:num_decode_tokens].to(
                device=dec_indices.device, dtype=dec_indices.dtype
            )
        )
    per_req_decode_lens = getattr(decode, "per_req_decode_lens", None)
    if torch is not None and isinstance(per_req_decode_lens, torch.Tensor):
        per_req_decode_lens.fill_(1)
    decode_lens = getattr(decode, "decode_lens", None)
    if torch is not None and isinstance(decode_lens, torch.Tensor):
        decode_lens.fill_(1)

    # Kimi-K3's packed indexer cache derives its write slots from the block table,
    # not from manager slots: pinned PR #77292 recomputes them from the runner's
    # refreshed `input_slot_mapping` on every draft step.
    is_kimi_packed = hasattr(builder, "slot_mapping_buffer")
    input_sm = getattr(builder, "input_slot_mapping", None)
    slot_out = getattr(metadata, "slot_mapping", None)
    meta_seq = getattr(metadata, "seq_lens", None)
    if (
        is_kimi_packed
        and torch is not None
        and isinstance(input_sm, torch.Tensor)
        and isinstance(slot_out, torch.Tensor)
        and isinstance(meta_bt, torch.Tensor)
        and isinstance(meta_seq, torch.Tensor)
    ):
        from vllm.v1.attention.backends.mla.compressor_utils import (
            get_compressed_slot_mapping,
        )

        arange = getattr(builder, "arange_buffer", None)
        if not isinstance(arange, torch.Tensor) or int(arange.numel()) < num_decode_tokens + 1:
            arange = torch.arange(
                num_decode_tokens + 1,
                dtype=torch.int32,
                device=meta_seq.device,
            )
        get_compressed_slot_mapping(
            num_decode_tokens,
            input_sm[:num_decode_tokens],
            arange[: num_decode_tokens + 1],
            meta_seq[:num_decode_tokens],
            meta_bt[:num_decode_tokens],
            builder.kv_cache_spec.block_size,
            compress_ratio=1,
            out=slot_out[:num_decode_tokens],
            dcp_world_size=int(getattr(builder, "dcp_world_size", 1) or 1),
            cp_interleave=int(getattr(builder, "cp_kv_cache_interleave_size", 1) or 1),
        )
    return None


def _patch_indexer_metadata_builder_cls(builder_cls: Any) -> bool:
    if builder_cls is None or not isinstance(builder_cls, type):
        return False
    if "_spark_nemochonk_inplace_indexer_meta_hooked" in builder_cls.__dict__:
        return True

    orig_init = builder_cls.__dict__.get("__init__", getattr(builder_cls, "__init__", None))
    orig_update = getattr(builder_cls, "update_draft_decode_metadata", None)
    if getattr(orig_update, "_spark_nemochonk_inplace_indexer_update", False):
        orig_update = getattr(orig_update, "_spark_nemochonk_orig", None)

    builder_cls.supports_draft_decode_metadata_update = _IndexerDraftMetaSupportDescriptor()

    orig_build = builder_cls.__dict__.get("build", None)
    if callable(orig_build) and not getattr(
        orig_build, "_spark_nemochonk_inplace_indexer_build", False
    ):

        def wrapped_indexer_builder_build(
            self: Any, *args: Any, **kwargs: Any
        ) -> Any:
            cam = kwargs.get("common_attn_metadata")
            if cam is None and len(args) >= 2:
                cam = args[1]
            input_sm = getattr(cam, "slot_mapping", None)
            res = orig_build(self, *args, **kwargs)
            if input_sm is not None:
                # The runner refreshes this buffer in place before each draft step.
                self.input_slot_mapping = input_sm
            return res

        wrapped_indexer_builder_build._spark_nemochonk_inplace_indexer_build = True  # type: ignore[attr-defined]
        builder_cls.build = wrapped_indexer_builder_build

    if callable(orig_init) and not getattr(orig_init, "_spark_nemochonk_inplace_indexer_init", False):

        def wrapped_indexer_builder_init(self: Any, *args: Any, **kwargs: Any) -> None:
            orig_init(self, *args, **kwargs)
            if not getattr(self, "supports_draft_decode_metadata_update", False):
                # Upstream `__init__` writes `False` into `self.__dict__` when `has_deep_gemm()` is False;
                # pop it so `_IndexerDraftMetaSupportDescriptor` governs SM121 dynamically!
                self.__dict__.pop("supports_draft_decode_metadata_update", None)
            elif not is_inplace_draft_meta_enabled():
                self.supports_draft_decode_metadata_update = False

        wrapped_indexer_builder_init._spark_nemochonk_inplace_indexer_init = True  # type: ignore[attr-defined]
        builder_cls.__init__ = wrapped_indexer_builder_init

    def _indexer_update_method(self: Any, metadata: Any, *args: Any, **kwargs: Any) -> Any:
        return update_indexer_draft_decode_metadata_sm121(
            self,
            metadata,
            *args,
            orig_update=orig_update,
            **kwargs,
        )

    _indexer_update_method._spark_nemochonk_inplace_indexer_update = True  # type: ignore[attr-defined]
    _indexer_update_method._spark_nemochonk_orig = orig_update  # type: ignore[attr-defined]
    builder_cls.update_draft_decode_metadata = _indexer_update_method
    builder_cls._spark_nemochonk_inplace_indexer_meta_hooked = True  # type: ignore[attr-defined]
    return True


def _set_draft_step_value(step_attr: Any, step_val: int) -> bool:
    """Update `self.current_draft_step` whether it is a GPU scalar tensor or Python int."""
    if torch is not None and isinstance(step_attr, torch.Tensor):
        step_attr.fill_(int(step_val))
        return True
    if hasattr(step_attr, "fill_") and callable(step_attr.fill_):
        step_attr.fill_(int(step_val))
        return True
    return False


def _make_inplace_multi_step_decode_wrapper(
    orig_multi_step_decode: Any,
    build_slot_mappings_fn: Any = None,
    cg_full_enum: Any = None,
) -> Any:
    """Wrap `AutoRegressiveSpeculator._multi_step_decode` to update draft metadata in place on `step >= 2`.

    In `spark-nemochonk`, `cert2_lmhead.py` intentionally sets `self.use_fused_multi_step_decode = False`
    so `CERT=2` (`sample_draft` -> `cert2_packet_argmax`) and `EOS early draft stop` execute eagerly
    between 1-step draft backbone FULL CUDA graphs (`decode_cudagraph_manager.run_fullgraph`), and
    `config/cluster.json` uses dynamic `num_speculative_tokens_per_batch_size` (`MTP-3` for `1..2` reqs).
    Stock `_multi_step_decode` unconditionally rebuilds `slot_mappings_by_layer` + `CommonAttentionMetadata`
    + `SparseMQAMetadata` + `IndexerMetadata` from scratch on `step >= 2`. When all draft `attn_groups`
    support `update_draft_decode_metadata` and `cp_size == 1`, this wrapper builds metadata once on
    `step == 1` and updates `slot_mappings` + `attn_group.update_draft_decode_metadata(attn_metadata)`
    in place for `step = 2 .. num_speculative_tokens - 1`, falling back cleanly on any mismatch.
    """
    if getattr(orig_multi_step_decode, "_spark_nemochonk_inplace_multi_step_wrapped", False):
        return orig_multi_step_decode

    try:
        sig = inspect.signature(orig_multi_step_decode)
    except (TypeError, ValueError):
        return orig_multi_step_decode

    def wrapped_multi_step_decode(self: Any, *args: Any, **kwargs: Any) -> Any:
        if not is_inplace_draft_meta_enabled():
            return orig_multi_step_decode(self, *args, **kwargs)

        try:
            bound = sig.bind(self, *args, **kwargs)
            bound.apply_defaults()
            bargs = bound.arguments
            num_reqs = int(bargs["num_reqs"])
            skip_attn = bool(bargs["skip_attn"])
            batch_desc = bargs["batch_desc"]
            num_tokens_across_dp = bargs["num_tokens_across_dp"]
            seq_lens_cpu_upper_bound = bargs["seq_lens_cpu_upper_bound"]
            n_spec_raw = bargs.get("num_speculative_tokens")
            n_spec = int(
                n_spec_raw
                if n_spec_raw is not None
                else getattr(self, "num_speculative_steps", 0)
            )
        except Exception:
            return orig_multi_step_decode(self, *args, **kwargs)

        # For `n_spec <= 2` (`MTP-1` / `MTP-2`), `range(1, n_spec)` has at most 1 iteration (`step = 1`),
        # or if `skip_attn` / constant positions / `cp_size > 1`, defer directly to `orig_multi_step_decode`:
        if (
            skip_attn
            or n_spec <= 2
            or not bool(getattr(self, "advance_draft_positions", True))
            or int(getattr(getattr(self, "block_tables", None), "cp_size", 1) or 1) != 1
        ):
            return orig_multi_step_decode(self, *args, **kwargs)

        attn_groups_2d = getattr(self, "attn_groups", None)
        if not attn_groups_2d:
            return orig_multi_step_decode(self, *args, **kwargs)
        flat_groups = [grp for groups in attn_groups_2d for grp in groups]
        if not flat_groups or not all(
            bool(getattr(grp, "supports_draft_decode_metadata_update", False))
            for grp in flat_groups
        ):
            return orig_multi_step_decode(self, *args, **kwargs)

        try:
            positions = self.input_buffers.positions[:num_reqs]
            query_start_loc = self.input_buffers.query_start_loc[: num_reqs + 1]
            idx_mapping = self.idx_mapping[:num_reqs]
            num_tokens_desc = int(batch_desc.num_tokens)
            cg_mode = getattr(batch_desc, "cg_mode", None)
            is_full_cg = (
                (cg_full_enum is not None and cg_mode == cg_full_enum)
                or getattr(cg_mode, "name", None) == "FULL"
            )

            # Resolve `build_slot_mappings_by_layer` lazily if needed for non-FULL eager execution:
            slot_map_builder = build_slot_mappings_fn
            if not is_full_cg and slot_map_builder is None:
                from vllm.v1.worker.gpu.attn_utils import (
                    build_slot_mappings_by_layer as _bsm,
                )

                slot_map_builder = _bsm

            # Step 1: standard initial 1-token/req uniform decode metadata build:
            slot_mappings = self.block_tables.compute_slot_mappings(
                idx_mapping,
                query_start_loc,
                positions,
                num_tokens_desc,
            )
            slot_mappings_by_layer = (
                None
                if is_full_cg
                else slot_map_builder(slot_mappings, self.kv_cache_config)
            )
            attn_metadata = self._build_uniform_attn_metadata(
                num_reqs=num_reqs,
                batch_desc=batch_desc,
                num_query_per_req=1,
                seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
                step=1,
            )
        except Exception as exc:
            logger.debug(
                "[sm121_dsa] _multi_step_decode step-1 setup differed (%s); falling back.",
                exc,
            )
            return orig_multi_step_decode(self, *args, **kwargs)

        for step in range(1, n_spec):
            if step >= 2:
                slot_mappings = self.block_tables.compute_slot_mappings(
                    idx_mapping,
                    query_start_loc,
                    positions,
                    num_tokens_desc,
                )
                updated_ok = attn_metadata is not None
                if updated_ok:
                    try:
                        for grp in flat_groups:
                            grp.update_draft_decode_metadata(attn_metadata)
                    except Exception as exc:
                        logger.debug(
                            "[sm121_dsa] in-place update_draft_decode_metadata failed on step %d (%s); rebuilding.",
                            step,
                            exc,
                        )
                        updated_ok = False
                if not updated_ok:
                    if not is_full_cg and slot_map_builder is not None:
                        slot_mappings_by_layer = slot_map_builder(
                            slot_mappings, self.kv_cache_config
                        )
                    attn_metadata = self._build_uniform_attn_metadata(
                        num_reqs=num_reqs,
                        batch_desc=batch_desc,
                        num_query_per_req=1,
                        seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
                        step=step,
                    )

            if not _set_draft_step_value(getattr(self, "current_draft_step", None), step):
                self.current_draft_step = step

            if is_full_cg:
                self.decode_cudagraph_manager.run_fullgraph(batch_desc)
            else:
                self._generate_draft(
                    num_reqs,
                    num_tokens_desc,
                    attn_metadata,
                    slot_mappings_by_layer,
                    num_tokens_across_dp=num_tokens_across_dp,
                    cudagraph_runtime_mode=cg_mode,
                )
        return None

    wrapped_multi_step_decode._spark_nemochonk_inplace_multi_step_wrapped = True  # type: ignore[attr-defined]
    wrapped_multi_step_decode._spark_nemochonk_orig = orig_multi_step_decode  # type: ignore[attr-defined]
    return wrapped_multi_step_decode


def install_inplace_draft_metadata_hooks(root: Any = None) -> bool:
    """Idempotently install in-place MTP draft decode metadata hooks across builders & speculator."""
    global _INPLACE_DRAFT_META_SPECULATOR_HOOKED
    hooked_any = False

    # 1. `SparseMQAMetadataBuilder` (`MISTRAL_SPARSE_MQA`):
    with contextlib.suppress(ImportError):
        from vllm.models.mistral.mistral_large5.nvidia import sparse_mqa as smqa_mod

        smqa_builder_cls = getattr(smqa_mod, "SparseMQAMetadataBuilder", None)
        if _patch_sparse_mqa_metadata_builder_cls(smqa_builder_cls):
            hooked_any = True

    # 2. `DeepseekV32IndexerMetadataBuilder` & `KimiK3IndexerBackend` builder:
    with contextlib.suppress(ImportError):
        from vllm.v1.attention.backends.mla import indexer as mla_idx_mod

        ds_builder_cls = getattr(mla_idx_mod, "DeepseekV32IndexerMetadataBuilder", None)
        if _patch_indexer_metadata_builder_cls(ds_builder_cls):
            hooked_any = True

    with contextlib.suppress(ImportError):
        from vllm.models.kimi_k3.common import dsa_cache as kimi_dsa_mod

        kimi_backend_cls = getattr(kimi_dsa_mod, "KimiK3IndexerBackend", None)
        if kimi_backend_cls is not None and hasattr(kimi_backend_cls, "get_builder_cls"):
            with contextlib.suppress(Exception):
                if _patch_indexer_metadata_builder_cls(kimi_backend_cls.get_builder_cls()):
                    hooked_any = True

    # Also discover any already-instantiated `Attention` / `MistralIndexerCache` backends under `root`:
    if root is not None and hasattr(root, "modules"):
        for mod in root.modules():
            get_backend = getattr(mod, "get_attn_backend", None)
            if not callable(get_backend):
                continue
            with contextlib.suppress(Exception):
                backend_cls = get_backend()
                if backend_cls is None or not hasattr(backend_cls, "get_builder_cls"):
                    continue
                b_cls = backend_cls.get_builder_cls()
                b_name = getattr(b_cls, "__name__", "")
                if "SparseMQAMetadataBuilder" in b_name:
                    if _patch_sparse_mqa_metadata_builder_cls(b_cls):
                        hooked_any = True
                elif "IndexerMetadataBuilder" in b_name:
                    if _patch_indexer_metadata_builder_cls(b_cls):
                        hooked_any = True

    # 3. `AutoRegressiveSpeculator._multi_step_decode` (`step >= 2` in-place metadata reuse):
    with contextlib.suppress(ImportError):
        from vllm.v1.worker.gpu.spec_decode.autoregressive import speculator as ar_mod

        ar_cls = getattr(ar_mod, "AutoRegressiveSpeculator", None)
        orig_msd = getattr(ar_cls, "_multi_step_decode", None) if ar_cls is not None else None
        if ar_cls is not None and callable(orig_msd):
            if not getattr(orig_msd, "_spark_nemochonk_inplace_multi_step_wrapped", False):
                cg_full = None
                with contextlib.suppress(Exception):
                    cg_mode_cls = getattr(ar_mod, "CUDAGraphMode", None)
                    if cg_mode_cls is None:
                        from vllm.config.compilation import CUDAGraphMode as cg_mode_cls

                    cg_full = getattr(cg_mode_cls, "FULL", None)
                ar_cls._multi_step_decode = _make_inplace_multi_step_decode_wrapper(
                    orig_msd,
                    build_slot_mappings_fn=getattr(ar_mod, "build_slot_mappings_by_layer", None),
                    cg_full_enum=cg_full,
                )
            _INPLACE_DRAFT_META_SPECULATOR_HOOKED = True
            hooked_any = True

    return hooked_any or _INPLACE_DRAFT_META_SPECULATOR_HOOKED


def install_sm121_dsa_hooks(root: Any = None) -> bool:
    """Idempotently install SM121 Lightning Indexer, Fused Indexer Prologue, In-Place Draft Metadata, & `0-ULP` Sparse MQA hooks."""
    ok_reg = _install_custom_op_registration_hook()
    ok_cls = _install_post_import_sparse_attn_indexer_cls_hook()
    ok_pro = _install_ml5_indexer_prologue_hooks(root=root)
    ok_mqa = _install_sparse_mqa_module_hooks(root=root)
    ok_idm = install_inplace_draft_metadata_hooks(root=root)
    return bool(ok_reg or ok_cls or ok_pro or ok_mqa or ok_idm)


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


def reference_ue8m0_scale_from_amax(amax: np.ndarray, amax_floor: float = 1e-10) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact `0-ULP` UE8M0 power-of-two scale matching `_ue8m0_scale_from_amax` in `indexer.py`."""
    amax_f = np.maximum(np.asarray(amax, dtype=np.float32), np.float32(amax_floor))
    raw_scale = (amax_f / np.float32(448.0)).astype(np.float32)
    raw_bits = raw_scale.view(np.uint32)
    scale_bits = ((raw_bits + np.uint32(0x007FFFFF)) & np.uint32(0x7F800000)).astype(np.uint32)
    scale_bits = np.maximum(scale_bits, np.uint32(0x00800000))
    scale = scale_bits.view(np.float32)
    quant_scale_bits = (np.uint32(0x7F000000) - scale_bits).astype(np.uint32)
    quant_scale = quant_scale_bits.view(np.float32)
    return scale, quant_scale, scale_bits


def reference_f32_to_fp8_e4m3fn_u8(arr_f32: np.ndarray) -> np.ndarray:
    """Exact IEEE-754 RNE saturating `[-448, 448]` `float32 -> float8_e4m3fn` (`uint8`) conversion."""
    clamped = np.clip(np.asarray(arr_f32, dtype=np.float32), np.float32(-448.0), np.float32(448.0))
    if torch is not None and hasattr(torch, "float8_e4m3fn"):
        return torch.from_numpy(clamped.copy()).to(torch.float8_e4m3fn).view(torch.uint8).numpy().copy()
    bits = clamped.view(np.uint32)
    out = np.zeros(bits.shape, dtype=np.uint8)
    flat_b = bits.reshape(-1)
    flat_o = out.reshape(-1)
    for idx, b_raw in enumerate(flat_b):
        b = int(b_raw)
        sign = (b >> 24) & 0x80
        ab = b & 0x7FFFFFFF
        if ab > 0x7F800000:
            flat_o[idx] = sign | 0x7F
            continue
        if ab >= 0x43E00000:
            flat_o[idx] = sign | 0x7E
            continue
        if ab < 0x3A800000:
            flat_o[idx] = sign
            continue
        if ab < 0x3C000000:
            exp32 = ab >> 23
            mant24 = (1 << 23) | (ab & 0x7FFFFF)
            shift = 143 - exp32
            shifted = mant24 >> shift
            rem = mant24 & ((1 << shift) - 1)
            half = 1 << (shift - 1)
            if rem > half or (rem == half and (shifted & 1)):
                shifted += 1
            flat_o[idx] = sign | (0x08 if shifted >= 8 else shifted)
            continue
        exp8 = (ab >> 23) - 120
        mant23 = ab & 0x7FFFFF
        m3 = mant23 >> 20
        rem = mant23 & 0xFFFFF
        if rem > 0x80000 or (rem == 0x80000 and (m3 & 1)):
            m3 += 1
            if m3 == 8:
                m3 = 0
                exp8 += 1
        if exp8 > 15 or (exp8 == 15 and m3 >= 7):
            flat_o[idx] = sign | 0x7E
        else:
            flat_o[idx] = sign | (exp8 << 3) | m3
    return out


def _warp_tree_sum32_f32(vals_32: np.ndarray) -> np.ndarray:
    """Exact 32-lane balanced binary summation tree (`off = 16, 8, 4, 2, 1`) in `float32`."""
    v = np.asarray(vals_32, dtype=np.float32).copy()
    for off in (16, 8, 4, 2, 1):
        v[..., :off] = (v[..., :off] + v[..., off : 2 * off]).astype(np.float32)
    return v[..., 0]


def reference_sm121_indexer_prologue(
    hidden_states_u16: np.ndarray,
    q_norm_w_u16: np.ndarray,
    q_norm_b_u16: np.ndarray,
    q_norm_eps: float,
    wk_weight_u16: np.ndarray,
    k_norm_w_u16: np.ndarray,
    k_norm_b_u16: np.ndarray,
    k_norm_eps: float,
    k_amax_floor: float,
    indexer_k_cache_u8: np.ndarray | None = None,
    slot_mapping: np.ndarray | None = None,
    *,
    n_heads: int = 8,
    use_mx_scale: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact `0-ULP` IEEE-754 float32 tree reference for `sm121_indexer_prologue_qnorm_wk_kcache_kernel`."""
    h_u16 = np.asarray(hidden_states_u16, dtype=np.uint16)
    m_tok, h_dim = h_u16.shape
    x_f32 = reference_bf16_u16_to_f32(h_u16)
    qw_f32 = reference_bf16_u16_to_f32(q_norm_w_u16)
    qb_f32 = reference_bf16_u16_to_f32(q_norm_b_u16)
    wk_f32 = reference_bf16_u16_to_f32(wk_weight_u16)
    kw_f32 = reference_bf16_u16_to_f32(k_norm_w_u16)
    kb_f32 = reference_bf16_u16_to_f32(k_norm_b_u16)

    q_in_out = np.empty((m_tok, h_dim), dtype=np.uint16)
    weights_out = np.empty((m_tok, n_heads), dtype=np.uint16)
    inv_h = np.float32(h_dim)

    # 1. Exact 256-thread (`8` warps x `32` lanes, stride `256 * 8 = 2048`) `q_input_norm`:
    for tok in range(m_tok):
        row = x_f32[tok]
        t_sums = np.zeros((256,), dtype=np.float32)
        for it in range(4):
            c0 = it * 2048
            if c0 < h_dim:
                cnt_t = min(256, (h_dim - c0) // 8)
                blk = row[c0 : c0 + cnt_t * 8].reshape(cnt_t, 8)
                for d in range(8):
                    t_sums[:cnt_t] = (t_sums[:cnt_t] + blk[:, d]).astype(np.float32)
        w_sums = _warp_tree_sum32_f32(t_sums.reshape(8, 32))
        tot_s = (
            ((w_sums[0] + w_sums[4]).astype(np.float32) + (w_sums[2] + w_sums[6]).astype(np.float32)).astype(np.float32)
            + ((w_sums[1] + w_sums[5]).astype(np.float32) + (w_sums[3] + w_sums[7]).astype(np.float32)).astype(np.float32)
        ).astype(np.float32)
        mean = (tot_s / inv_h).astype(np.float32)

        t_vars = np.zeros((256,), dtype=np.float32)
        for it in range(4):
            c0 = it * 2048
            if c0 < h_dim:
                cnt_t = min(256, (h_dim - c0) // 8)
                blk = row[c0 : c0 + cnt_t * 8].reshape(cnt_t, 8)
                for d in range(8):
                    df = (blk[:, d] - mean).astype(np.float32)
                    t_vars[:cnt_t] = (t_vars[:cnt_t] + (df * df).astype(np.float32)).astype(np.float32)
        w_vars = _warp_tree_sum32_f32(t_vars.reshape(8, 32))
        tot_v = (
            ((w_vars[0] + w_vars[4]).astype(np.float32) + (w_vars[2] + w_vars[6]).astype(np.float32)).astype(np.float32)
            + ((w_vars[1] + w_vars[5]).astype(np.float32) + (w_vars[3] + w_vars[7]).astype(np.float32)).astype(np.float32)
        ).astype(np.float32)
        var = (tot_v / inv_h).astype(np.float32)
        rstd = (np.float32(1.0) / np.sqrt((var + np.float32(q_norm_eps)).astype(np.float32)).astype(np.float32)).astype(np.float32)

        yn = (((row - mean).astype(np.float32) * rstd).astype(np.float32) * qw_f32).astype(np.float32)
        yn = (yn + qb_f32).astype(np.float32)
        q_in_out[tok] = reference_f32_to_bf16_u16_rne(yn)

        # 2. Exact 1-warp-per-row (`32` lanes x `4` elems per 128-col chunk) `wk_weights_proj`:
        total_out = INDEXER_HEAD_DIM + n_heads
        num_chunks = h_dim // 128
        row_chunks = row.reshape(num_chunks, 32, 4)
        w_chunks = wk_f32[:total_out].reshape(total_out, num_chunks, 32, 4)
        lane_acc = np.zeros((total_out, 32), dtype=np.float32)
        for kc in range(num_chunks):
            for d in range(4):
                prod = (w_chunks[:, kc, :, d].astype(np.float64) * row_chunks[kc, :, d].astype(np.float64)) + lane_acc.astype(np.float64)
                lane_acc = prod.astype(np.float32)
        out_u16 = reference_f32_to_bf16_u16_rne(_warp_tree_sum32_f32(lane_acc))
        k_u16 = out_u16[:INDEXER_HEAD_DIM]
        weights_out[tok] = out_u16[INDEXER_HEAD_DIM:]

        # 3. Exact 1-warp `k_norm` + BF16 round + UE8M0 FP8 `indexer_k_cache` scatter:
        if slot_mapping is not None and indexer_k_cache_u8 is not None and tok < len(slot_mapping):
            slot_idx = int(slot_mapping[tok])
            num_blocks, block_size, _ = indexer_k_cache_u8.shape
            if slot_idx >= 0 and block_size > 0:
                b_idx = slot_idx // block_size
                b_off = slot_idx % block_size
                if 0 <= b_idx < num_blocks:
                    kf = reference_bf16_u16_to_f32(k_u16)
                    kf_l = kf.reshape(32, 4)
                    ksum_l = ((kf_l[:, 0] + kf_l[:, 1]).astype(np.float32) + (kf_l[:, 2] + kf_l[:, 3]).astype(np.float32)).astype(np.float32)
                    k_mean = (_warp_tree_sum32_f32(ksum_l) / np.float32(128.0)).astype(np.float32)
                    kdf = (kf_l - k_mean).astype(np.float32)
                    kdf2 = (kdf * kdf).astype(np.float32)
                    kvar_l = ((kdf2[:, 0] + kdf2[:, 1]).astype(np.float32) + (kdf2[:, 2] + kdf2[:, 3]).astype(np.float32)).astype(np.float32)
                    k_var = (_warp_tree_sum32_f32(kvar_l) / np.float32(128.0)).astype(np.float32)
                    k_rstd = (np.float32(1.0) / np.sqrt((k_var + np.float32(k_norm_eps)).astype(np.float32)).astype(np.float32)).astype(np.float32)
                    k_yn = ((((kf - k_mean).astype(np.float32) * k_rstd).astype(np.float32) * kw_f32).astype(np.float32) + kb_f32).astype(np.float32)
                    k_yn_bf16 = reference_bf16_u16_to_f32(reference_f32_to_bf16_u16_rne(k_yn))
                    _, quant_sc, sc_bits = reference_ue8m0_scale_from_amax(
                        np.max(np.abs(k_yn_bf16)), amax_floor=k_amax_floor
                    )
                    q_u8 = reference_f32_to_fp8_e4m3fn_u8((k_yn_bf16 * quant_sc).astype(np.float32))
                    blk_flat = indexer_k_cache_u8[b_idx].reshape(-1)
                    blk_flat[b_off * 128 : (b_off + 1) * 128] = q_u8
                    if use_mx_scale:
                        exp_byte = (int(sc_bits) >> 23) & 0xFF
                        sc_word = np.uint32(exp_byte * 0x01010101)
                    else:
                        sc_word = np.uint32(int(sc_bits))
                    sc_off = block_size * 128 + b_off * 4
                    blk_flat[sc_off : sc_off + 4] = np.array([sc_word], dtype=np.uint32).view(np.uint8)

    return q_in_out, weights_out


def reference_sm121_indexer_q_quant_scale_clear(
    q_u16: np.ndarray,
    weights_in: np.ndarray,
    n_heads_padded: int,
    weights_scale: float,
    q_amax_floor: float,
    topk_indices_out: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact `0-ULP` reference for `sm121_indexer_q_quant_scale_clear_kernel`."""
    q_f32 = reference_bf16_u16_to_f32(np.asarray(q_u16, dtype=np.uint16))
    m_tok, n_heads, head_dim = q_f32.shape
    w_arr = np.asarray(weights_in)
    w_f32 = reference_bf16_u16_to_f32(w_arr) if w_arr.dtype == np.uint16 else w_arr.astype(np.float32)

    q_fp8_out = np.zeros((m_tok, n_heads_padded, head_dim), dtype=np.uint8)
    weights_out = np.zeros((m_tok, n_heads_padded), dtype=np.float32)

    if m_tok > 0 and n_heads > 0:
        amax = np.max(np.abs(q_f32), axis=-1)
        q_scale, quant_scale, _ = reference_ue8m0_scale_from_amax(amax, amax_floor=q_amax_floor)
        q_fp8_out[:, :n_heads, :] = reference_f32_to_fp8_e4m3fn_u8(
            (q_f32 * quant_scale[..., None]).astype(np.float32)
        )
        weights_out[:, :n_heads] = (
            (w_f32 * q_scale).astype(np.float32) * np.float32(weights_scale)
        ).astype(np.float32)

    if topk_indices_out is not None and m_tok > 0:
        topk_indices_out[:m_tok, :] = np.int32(-1)

    return q_fp8_out, weights_out


__all__ = [
    "BLOCKMAX_THRESHOLD",
    "FP8_MQA_ROW_BYTES",
    "INDEXER_FP8_ROW_BYTES",
    "INDEXER_HEAD_DIM",
    "INDEXER_PROLOGUE_MAX_M",
    "INDEXER_Q_QUANT_MAX_M",
    "INDEXER_TP_SHARD_MIN_TOKENS",
    "MQA_HEAD_DIM",
    "apply_registered_ml5_indexer_prologue",
    "bind_dsa_attention_fp8_kv_glue",
    "install_inplace_draft_metadata_hooks",
    "install_sm121_dsa_hooks",
    "is_dsa_inline_page_translate_enabled",
    "is_inplace_draft_meta_enabled",
    "is_sm121_indexer_enabled",
    "is_sm121_indexer_prologue_enabled",
    "is_sm121_indexer_tp_shard_enabled",
    "is_sm121_sparse_mqa_enabled",
    "is_sm121_tma_indexer_enabled",
    "is_sm121_tma_sparse_mqa_enabled",
    "load_sm121_dsa_lib",
    "prepare_dsa_qkv_fp8_kv_write",
    "reference_bf16_u16_to_f32",
    "reference_f32_to_bf16_u16_rne",
    "reference_f32_to_fp8_e4m3fn_u8",
    "reference_fp8_e4m3fn_lut_f32",
    "reference_sm121_indexer_prologue",
    "reference_sm121_indexer_q_quant_scale_clear",
    "reference_ue8m0_scale_from_amax",
    "register_ml5_indexer_layer",
    "sm121_dsa_lib_path",
    "sm121_indexer_max_scratch_bytes",
    "sm121_indexer_tp_shard_min_tokens",
    "sm121_sparse_mqa_decode_max_m",
    "try_sm121_dsa_indexer_from_metadata",
    "try_sm121_indexer_prologue",
    "try_sm121_indexer_q_quant_scale_clear",
    "try_sm121_sparse_mqa_fwd",
    "update_indexer_draft_decode_metadata_sm121",
    "update_sparse_mqa_draft_decode_metadata",
]
