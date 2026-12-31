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


def is_cert2_fused_pipeline_enabled() -> bool:
    return os.environ.get("VLLM_NEMOCHONK_CERT2_FUSED_PIPELINE", "1") == "1"


def _cert2_env_flag(name: str, default: bool = True) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in ("", "0", "false", "no", "off")


def is_sm121_tma_cert2_enabled() -> bool:
    return _cert2_env_flag("VLLM_NEMOCHONK_SM121_TMA", True) and _cert2_env_flag(
        "VLLM_NEMOCHONK_SM121_TMA_CERT2", True
    )


def is_cert2_local_argmax_enabled() -> bool:
    return _cert2_env_flag("VLLM_NEMOCHONK_CERT2_LOCAL_ARGMAX", True)


def _alloc_16b_aligned(shape: tuple[int, ...], dtype: Any, device: Any) -> Any:
    """Allocate a contiguous tensor whose `data_ptr()` is guaranteed 16-byte aligned for 1D TMA / `v4.f32`."""
    t = torch.empty(shape, dtype=dtype, device=device)
    if (int(t.data_ptr()) & 15) == 0:
        return t
    nbytes = int(t.numel()) * int(t.element_size())
    raw = torch.empty((nbytes + 16,), dtype=torch.uint8, device=device)
    off = (16 - (int(raw.data_ptr()) & 15)) & 15
    return raw[off : off + nbytes].view(dtype).reshape(shape)


def is_fused_mtp_multistep_graph_enabled() -> bool:
    return (
        is_mtp_shared_cert2_enabled()
        and os.environ.get("VLLM_NEMOCHONK_FUSED_MTP_MULTISTEP_GRAPH", "1") == "1"
    )


def is_mtp_diag_early_sub_enabled() -> bool:
    """Debug-only A/B toggles for the four-way MTP state diagnostic matrix.

    Defaults to ON so production behaviour is unchanged.  Set
    `VLLM_NEMOCHONK_MTP_DIAG_EARLY_SUB=0` to omit the rejected-token
    subtraction and `VLLM_NEMOCHONK_MTP_DIAG_META_REFRESH=0` to omit the
    metadata refresh; both are diagnostic knobs only.
    """
    return os.environ.get("VLLM_NEMOCHONK_MTP_DIAG_EARLY_SUB", "1") != "0"


def is_mtp_diag_meta_refresh_enabled() -> bool:
    return os.environ.get("VLLM_NEMOCHONK_MTP_DIAG_META_REFRESH", "1") != "0"


class _FusedMegaGraphDone(Exception):
    """Internal control-flow fast-exit after `G_mega` replays all `0..K-1` MTP draft steps."""


def _ensure_spec_idx_mapping_i32(spec: Any, *, rows: int | None = None) -> Any:
    """Return an int32 view/copy of `spec.idx_mapping` suitable for `CERT=2` C kernels.

    Pinned upstream `DraftModelSpeculator` allocates `idx_mapping` as int64.  The
    `cert2_*` screen/packet/advance kernels (and the two captured MTP helpers)
    consume int32 request-state indices.  Older offline mocks used int32, which
    hid this mismatch; on the real runner rows `m >= 1` therefore read the high
    zero half of the int64 element and mapped to req 0.  Keep a persistent
    int32 mirror so CUDA-graph capture sees a stable device pointer.
    """
    if torch is None:
        return None
    im = getattr(spec, "idx_mapping", None)
    if not isinstance(im, torch.Tensor):
        return None
    if im.dtype == torch.int32:
        return im
    need = max(int(rows or 0), int(im.shape[0]))
    buf = getattr(spec, "_nemochonk_idx_mapping_i32", None)
    if (
        not isinstance(buf, torch.Tensor)
        or buf.dtype != torch.int32
        or buf.device != im.device
        or int(buf.numel()) < need
    ):
        buf = torch.empty((need,), dtype=torch.int32, device=im.device)
        spec._nemochonk_idx_mapping_i32 = buf
    return buf


def _sync_spec_idx_mapping_i32(spec: Any, src: Any = None) -> Any:
    """Mirror request-state indices into the persistent int32 buffer.

    `src` defaults to `spec.idx_mapping`.  `propose` passes the target
    `input_batch.idx_mapping` before upstream `_copy_request_inputs` runs so the
    mirror is ready before any captured replay inside the base `propose`.
    """
    if torch is None:
        return None
    im = getattr(spec, "idx_mapping", None)
    buf = _ensure_spec_idx_mapping_i32(spec)
    if buf is None or buf is im:
        return buf
    src_t = src if src is not None else im
    if not isinstance(src_t, torch.Tensor):
        src_t = torch.as_tensor(src_t)
    src_flat = src_t.reshape(-1)
    n = min(int(buf.numel()), int(src_flat.numel()))
    if n > 0:
        # `copy_` casts int64 -> int32 in place, avoiding a per-step temporary.
        src_n = src_flat[:n]
        if src_n.device != buf.device:
            src_n = src_n.to(device=buf.device)
        buf[:n].copy_(src_n)
    if n < int(buf.numel()):
        buf[n:].fill_(-1)
    return buf


def _spec_idx_mapping_c_ptr(spec: Any) -> tuple[Any, int]:
    """Return `(void* idx_mapping, idx_mapping_is_i32)` for a `CERT=2` C kernel."""
    im = getattr(spec, "idx_mapping", None)
    if torch is not None and isinstance(im, torch.Tensor) and im.dtype != torch.int32:
        buf = _ensure_spec_idx_mapping_i32(spec)
        if buf is not None:
            return ctypes.c_void_p(buf.data_ptr()), 1
        return ctypes.c_void_p(im.data_ptr()), 0
    return ctypes.c_void_p(im.data_ptr()), 1


def _prime_spec_idx_mapping_i32(spec: Any) -> None:
    """Copy capture-time dummy `idx_mapping` values into the int32 mirror."""
    if torch is None:
        return
    im = getattr(spec, "idx_mapping", None)
    if not isinstance(im, torch.Tensor) or im.dtype == torch.int32:
        return
    buf = _ensure_spec_idx_mapping_i32(spec)
    if buf is not None:
        buf.copy_(im.to(dtype=torch.int32))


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


def _configure_cert2_cdll(lib: ctypes.CDLL) -> int:
    """Bind ABI v2, v3 (`abi >= 3`), and v4 (`abi >= 4`) `ctypes` signatures on `lib`; return ABI version or `0`."""
    lib.cert2_abi_version.argtypes = []
    lib.cert2_abi_version.restype = ctypes.c_int
    abi = int(lib.cert2_abi_version())
    if abi not in (2, 3, 4):
        return 0

    vp = ctypes.c_void_p
    ci = ctypes.c_int
    ci64 = ctypes.c_int64
    cu32 = ctypes.c_uint32
    csz = ctypes.c_size_t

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

    if abi >= 3:
        if hasattr(lib, "cert2_quant_act_and_screen_v3"):
            lib.cert2_quant_act_and_screen_v3.argtypes = [
                vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
                vp, vp, vp,
                vp, ci, vp, vp, vp, vp, ci,
                vp, vp, vp,
                ci, ci, ci, ci, ci, ci, ci, ci, vp,
            ]
            lib.cert2_quant_act_and_screen_v3.restype = ci

        if hasattr(lib, "cert2_compact_and_eval_bf12_v3"):
            lib.cert2_compact_and_eval_bf12_v3.argtypes = [
                vp, vp, vp, ci, vp, ci, vp, vp, vp, vp,
                vp, vp, vp, cu32, cu32, cu32, cu32, vp,
                ci, ci, ci, ci, ci, ci, ci, ci, ci, vp,
            ]
            lib.cert2_compact_and_eval_bf12_v3.restype = ci

        if hasattr(lib, "cert2_scatter_survivors_v3"):
            lib.cert2_scatter_survivors_v3.argtypes = [
                vp, vp, vp, ci, ci, ci, ci, ci, ci, vp,
            ]
            lib.cert2_scatter_survivors_v3.restype = ci

        if hasattr(lib, "cert2_reset_and_scatter_survivors"):
            lib.cert2_reset_and_scatter_survivors.argtypes = [
                vp, ci, ci, ci, vp, vp, vp, vp, ci, ci, ci, ci, ci, ci, vp,
            ]
            lib.cert2_reset_and_scatter_survivors.restype = ci

        if hasattr(lib, "cert2_packet_argmax_v3"):
            lib.cert2_packet_argmax_v3.argtypes = [
                vp, vp, ci, vp, vp, vp, ci, ci, ci, ci, ci, vp,
            ]
            lib.cert2_packet_argmax_v3.restype = ci

        if hasattr(lib, "cert2_extract_step0_sample_inputs"):
            lib.cert2_extract_step0_sample_inputs.argtypes = [
                vp, vp, vp, vp, vp, vp, vp, ci, ci, vp,
            ]
            lib.cert2_extract_step0_sample_inputs.restype = ci

        if hasattr(lib, "cert2_mtp_advance_step"):
            lib.cert2_mtp_advance_step.argtypes = [
                ci, vp, vp, vp, vp, ci, vp,
                vp, ci, ci, ci, ci,
                vp, vp, vp, vp, vp, vp, ci, vp, vp,
                vp, vp, vp, ci, vp, vp, vp, vp, ci64,
                ci, ci, ci, ci, ci, vp,
            ]
            lib.cert2_mtp_advance_step.restype = ci

    if abi >= 4:
        if hasattr(lib, "cert2_has_sm121_tma"):
            lib.cert2_has_sm121_tma.argtypes = []
            lib.cert2_has_sm121_tma.restype = ci

        if hasattr(lib, "cert2_last_screen_used_tma"):
            lib.cert2_last_screen_used_tma.argtypes = []
            lib.cert2_last_screen_used_tma.restype = ci

        if hasattr(lib, "cert2_screen_tma_smem_bytes"):
            lib.cert2_screen_tma_smem_bytes.argtypes = [ci]
            lib.cert2_screen_tma_smem_bytes.restype = csz

        if hasattr(lib, "cert2_pack_weights_v4"):
            lib.cert2_pack_weights_v4.argtypes = [
                vp, ci, ci, vp, vp, vp, vp, vp, vp,
            ]
            lib.cert2_pack_weights_v4.restype = ci

        if hasattr(lib, "cert2_pack_wmeta4_from_planar"):
            lib.cert2_pack_wmeta4_from_planar.argtypes = [
                vp, vp, vp, vp, ci, ci, vp,
            ]
            lib.cert2_pack_wmeta4_from_planar.restype = ci

        if hasattr(lib, "cert2_quant_act_and_screen_v4"):
            lib.cert2_quant_act_and_screen_v4.argtypes = [
                vp, vp, vp, vp, vp, vp,
                vp, vp, vp, vp, vp,
                vp, vp, vp, vp, vp, vp,
                vp, ci, vp, vp, vp, vp, ci,
                vp, vp, vp,
                ci, ci, ci, ci, ci, ci, ci, ci, vp,
            ]
            lib.cert2_quant_act_and_screen_v4.restype = ci

        if hasattr(lib, "cert2_local_argmax_bf12_v4"):
            lib.cert2_local_argmax_bf12_v4.argtypes = [
                vp, vp, vp, ci, vp, ci,
                vp, vp,
                vp, vp, vp,
                cu32, cu32, cu32, cu32,
                vp,
                ci, ci, ci, ci, ci, ci, ci, ci, vp,
            ]
            lib.cert2_local_argmax_bf12_v4.restype = ci

        if hasattr(lib, "cert2_reduce_rank_argmax_v4"):
            lib.cert2_reduce_rank_argmax_v4.argtypes = [
                vp, vp, ci, vp, vp, ci, ci, ci, ci, vp,
            ]
            lib.cert2_reduce_rank_argmax_v4.restype = ci

    return abi


def cert2_has_sm121_tma() -> bool:
    lib = load_cert2_lib()
    return bool(
        lib is not None
        and hasattr(lib, "cert2_has_sm121_tma")
        and int(lib.cert2_has_sm121_tma()) != 0
    )


def set_cert2_lib_for_testing(lib: ctypes.CDLL | None) -> ctypes.CDLL | None:
    """Override cached `libcert2_lmhead` handle (and configure ABI signatures) for offline tests."""
    global _CERT2_LIB, _CERT2_LIB_LOADED
    prev = _CERT2_LIB
    if lib is not None:
        abi = _configure_cert2_cdll(lib)
        if abi == 0:
            raise ValueError("Unsupported cert2_abi_version() in test library")
    _CERT2_LIB = lib
    _CERT2_LIB_LOADED = lib is not None
    return prev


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
        if _configure_cert2_cdll(lib) == 0:
            logger.warning("Unexpected libcert2_lmhead ABI version in %s", path)
            return None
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
    # ABI v4 16B-aligned interleaved `float4 wmeta4[N, G, 4]` (`{s_w, rw_err, rw_hat_norm, 0.0f}`):
    wmeta4: Any = None
    # Lazily grown device workspace for M <= cert2_max_rows():
    ws_m_cap: int = 0
    ws_s_cap: int = 0
    q_x: Any = None
    s_x: Any = None
    norm_x: Any = None
    norm_err_x: Any = None
    xmeta4: Any = None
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
    cta_lb_buf: Any = None
    cta_arrival_cnt: Any = None
    # ABI v4 unbounded-shard greedy (`T = 0`) local-argmax workspace (`[64, N_padded]`, `P(overflow) === 0`):
    greedy_ws_m_cap: int = 0
    greedy_ws_tp_cap: int = 0
    greedy_survivor_rows: Any = None
    greedy_survivor_counts: Any = None
    local_argmax_pkt: Any = None
    gathered_local_argmax_buf: Any = None
    gathered_lb_buf: Any = None
    # Tightly packed per-(tp_size, m) `[tp_size, m]` all-gather destinations for CUDA-graph
    # capture/replay (`ABI v4` C kernels index gathered rows at packed `r * M + m`):
    greedy_capture_bufs: Any = None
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

    def ensure_wmeta4(
        self,
        device: Any,
        *,
        lib: Any = None,
        stream_ptr: int = 0,
    ) -> Any:
        """Return 16B-aligned `[N, G, 4]` `float32` `wmeta4`, materializing lazily if constructed via legacy v2/v3."""
        if (
            self.wmeta4 is not None
            and self.wmeta4.device == device
            and tuple(self.wmeta4.shape) == (self.n, self.g, 4)
            and (int(self.wmeta4.data_ptr()) & 15) == 0
        ):
            return self.wmeta4
        wm = _alloc_16b_aligned((self.n, self.g, 4), torch.float32, device)
        if (
            lib is not None
            and hasattr(lib, "cert2_pack_wmeta4_from_planar")
            and self.s_w is not None
            and self.rw_err is not None
            and self.rw_hat_norm is not None
        ):
            err = int(
                lib.cert2_pack_wmeta4_from_planar(
                    ctypes.c_void_p(self.s_w.data_ptr()),
                    ctypes.c_void_p(self.rw_err.data_ptr()),
                    ctypes.c_void_p(self.rw_hat_norm.data_ptr()),
                    ctypes.c_void_p(wm.data_ptr()),
                    int(self.n),
                    int(self.g),
                    ctypes.c_void_p(stream_ptr),
                )
            )
            if err != 0:
                raise RuntimeError(
                    f"cert2_pack_wmeta4_from_planar failed with CUDA error {err}"
                )
        else:
            wm[..., 0].copy_(self.s_w)
            wm[..., 1].copy_(self.rw_err)
            wm[..., 2].copy_(self.rw_hat_norm)
            wm[..., 3].zero_()
        self.wmeta4 = wm
        return wm

    def ensure_greedy_local_argmax_workspace(
        self,
        m: int,
        tp_size: int,
        device: Any,
    ) -> None:
        """Pre-allocate `[64, N_padded]` unbounded survivor buffer (`7.47 MiB`, `P(overflow) === 0`) + `M * 8 B` packet."""
        need_m = max(int(m), self.greedy_ws_m_cap, cert2_max_rows(), 64)
        need_tp = max(int(tp_size), self.greedy_ws_tp_cap, 1)
        if (
            self.greedy_survivor_rows is not None
            and self.greedy_survivor_rows.device == device
            and self.greedy_ws_m_cap >= int(m)
            and int(self.greedy_survivor_rows.shape[1]) >= self.n
            and self.greedy_survivor_counts is not None
            and self.local_argmax_pkt is not None
            and self.gathered_local_argmax_buf is not None
            and self.gathered_lb_buf is not None
            and self.greedy_ws_tp_cap >= int(tp_size)
        ):
            return
        self.greedy_survivor_rows = torch.empty(
            (need_m, self.n), dtype=torch.int32, device=device
        )
        self.greedy_survivor_counts = torch.zeros(
            (need_m,), dtype=torch.int32, device=device
        )
        self.local_argmax_pkt = torch.empty(
            (1, need_m), dtype=torch.int64, device=device
        )
        self.gathered_local_argmax_buf = torch.empty(
            (need_tp, need_m), dtype=torch.int64, device=device
        )
        self.gathered_lb_buf = torch.empty(
            (need_tp, need_m), dtype=torch.float32, device=device
        )
        self.greedy_ws_m_cap = need_m
        self.greedy_ws_tp_cap = need_tp

    def ensure_greedy_capture_bufs(
        self,
        m: int,
        tp_size: int,
        device: Any,
    ) -> tuple[Any, Any]:
        """Return tightly packed `[tp_size, m]` `(lb, local_argmax)` gather destinations for capture.

        The `ABI v4` C entrypoints index gathered rows at packed `r * M + m` (see
        `cert2_local_argmax_bf12_v4` / `cert2_reduce_rank_argmax_v4`), so a strided slice of
        the larger `[tp_size, >=64]` greedy workspace would silently read the wrong rank's
        row whenever `m < greedy_ws_m_cap` under `TP > 1`. Per-shape buffers are cached on the
        head and stay alive for the lifetime of every graph that captured their pointers.
        """
        key = (int(tp_size), int(m))
        cache = self.greedy_capture_bufs
        if cache is None:
            cache = {}
            self.greedy_capture_bufs = cache
        pair = cache.get(key)
        if (
            pair is not None
            and pair[0].device == device
            and pair[1].device == device
            and tuple(pair[0].shape) == key
            and tuple(pair[1].shape) == key
        ):
            return pair
        lb_buf = torch.empty(key, dtype=torch.float32, device=device)
        am_buf = torch.empty(key, dtype=torch.int64, device=device)
        pair = (lb_buf, am_buf)
        cache[key] = pair
        return pair

    def ensure_workspace(self, m: int, s_cap: int, device: Any) -> None:
        need_m = max(int(m), self.ws_m_cap)
        need_s = max(int(s_cap), self.ws_s_cap)
        pkt_words = 1 + m + m * s_cap
        if (
            self.q_x is not None
            and self.xmeta4 is not None
            and self.q_x.device == device
            and self.ws_m_cap >= m
            and self.ws_s_cap >= s_cap
            and self.row_mode_buf is not None
            and self.survivor_rows is not None
            and int(self.survivor_rows.shape[0]) >= m * s_cap
            and self.packet_buf is not None
            and int(self.packet_buf.numel()) >= pkt_words
            and self.argmax_buf is not None
            and self.overflow_gpu is not None
            and self.cta_lb_buf is not None
            and self.cta_arrival_cnt is not None
        ):
            return
        cap = max(need_m, 64 if need_m > 16 else 16)
        is_cuda_dev = getattr(device, "type", "") == "cuda"
        self.q_x = _alloc_16b_aligned((cap, self.k), torch.int8, device)
        self.s_x = torch.empty((cap, self.g), dtype=torch.float32, device=device)
        self.norm_x = torch.empty((cap, self.g), dtype=torch.float32, device=device)
        self.norm_err_x = torch.empty((cap, self.g), dtype=torch.float32, device=device)
        self.xmeta4 = _alloc_16b_aligned((cap, self.g, 4), torch.float32, device)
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
        self.overflow_cpu = torch.empty(
            (1,), dtype=torch.int32, pin_memory=is_cuda_dev
        )
        self.overflow_event = (
            torch.cuda.Event(enable_timing=False) if is_cuda_dev else None
        )
        self.greedy_idx_gpu = torch.zeros((cap,), dtype=torch.int64, device=device)
        self.greedy_temp_gpu = torch.zeros((1,), dtype=torch.float32, device=device)
        self.greedy_minp_gpu = torch.zeros((1,), dtype=torch.float32, device=device)
        self.cta_lb_buf = torch.empty((288 * 4,), dtype=torch.float32, device=device)
        self.cta_arrival_cnt = torch.zeros((1,), dtype=torch.int32, device=device)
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
        idx_mapping: Any = None,
        idx_mapping_is_i32: int = 0,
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

        gathered_c = gathered_pkt.contiguous()
        logits_view = slot_buf[: int(m)]

        # Track 10B-2 fused single-launch reset + scatter (`-4` launches/cycle across uneven `M`):
        if is_cert2_fused_pipeline_enabled() and hasattr(
            lib, "cert2_reset_and_scatter_survivors"
        ):
            has_prev = bool(
                self.logits_slot_dirty[slot]
                and self.logits_slot_prev_pkt[slot] is not None
            )
            prev_pkt_obj = self.logits_slot_prev_pkt[slot] if has_prev else None
            prev_ptr = (
                ctypes.c_void_p(prev_pkt_obj.data_ptr())
                if prev_pkt_obj is not None
                else ctypes.c_void_p(0)
            )
            prev_tp = int(self.logits_slot_prev_tp[slot]) if has_prev else 0
            prev_m = int(self.logits_slot_prev_m[slot]) if has_prev else 0
            prev_scap = int(self.logits_slot_prev_scap[slot]) if has_prev else 0

            if not is_draft and (
                self.overflow_gpu is None or self.overflow_gpu.device != device
            ):
                self.overflow_gpu = torch.zeros((1,), dtype=torch.int32, device=device)
            ovf_ptr = (
                ctypes.c_void_p(0)
                if is_draft
                else ctypes.c_void_p(self.overflow_gpu.data_ptr())
            )
            idx_c = idx_mapping.contiguous() if idx_mapping is not None else None
            idx_ptr = (
                ctypes.c_void_p(idx_c.data_ptr())
                if idx_c is not None
                else ctypes.c_void_p(0)
            )

            err = int(
                lib.cert2_reset_and_scatter_survivors(
                    prev_ptr,
                    prev_tp,
                    prev_m,
                    prev_scap,
                    ctypes.c_void_p(gathered_c.data_ptr()),
                    ctypes.c_void_p(slot_buf.data_ptr()),
                    ovf_ptr,
                    idx_ptr,
                    int(idx_mapping_is_i32),
                    int(tp_size),
                    int(m),
                    int(org_vocab_size),
                    int(s_cap),
                    1 if is_draft else 0,
                    st,
                )
            )
            if err != 0:
                raise RuntimeError(
                    f"cert2_reset_and_scatter_survivors failed with CUDA error {err}"
                )
            self.logits_slot_dirty[slot] = False
            self.logits_slot_prev_pkt[slot] = None

            if not is_draft:
                if cur_stream is not None and self.overflow_event is not None:
                    self.overflow_cpu.copy_(self.overflow_gpu, non_blocking=True)
                    self.overflow_event.record(cur_stream)
                    self.overflow_event.synchronize()
                    ovf = int(self.overflow_cpu[0])
                else:
                    ovf = int(self.overflow_gpu[0])
                if ovf != 0:
                    # Phase 1 already cleaned `slot_buf` back to 100% `-inf` before returning.
                    return None
        else:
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
                    self.overflow_gpu = torch.zeros(
                        (1,), dtype=torch.int32, device=device
                    )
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
    q_w = _alloc_16b_aligned((n, k), torch.int8, dev)
    s_w = torch.empty((n, g), dtype=torch.float32, device=dev)
    rw_err = torch.empty((n, g), dtype=torch.float32, device=dev)
    rw_hat_norm = torch.empty((n, g), dtype=torch.float32, device=dev)
    wmeta4 = _alloc_16b_aligned((n, g, 4), torch.float32, dev)

    st_id = int(torch.cuda.current_stream(dev).cuda_stream)
    st = ctypes.c_void_p(st_id)
    if hasattr(lib, "cert2_pack_weights_v4"):
        err = lib.cert2_pack_weights_v4(
            ctypes.c_void_p(w_c.data_ptr()),
            n,
            k,
            ctypes.c_void_p(q_w.data_ptr()),
            ctypes.c_void_p(s_w.data_ptr()),
            ctypes.c_void_p(rw_err.data_ptr()),
            ctypes.c_void_p(rw_hat_norm.data_ptr()),
            ctypes.c_void_p(wmeta4.data_ptr()),
            st,
        )
    else:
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
        if err == 0:
            wmeta4[..., 0].copy_(s_w)
            wmeta4[..., 1].copy_(rw_err)
            wmeta4[..., 2].copy_(rw_hat_norm)
            wmeta4[..., 3].zero_()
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
        wmeta4=wmeta4,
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
    allow_cpu_host = bool(getattr(lm_head, "_cert2_allow_cpu_host_lib", False))
    if hidden_states.dtype != torch.bfloat16 or (
        not hidden_states.is_cuda and not allow_cpu_host
    ):
        return None
    if hidden_states.is_cuda and torch.cuda.is_current_stream_capturing():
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

    dev = flat.device
    flat_c = flat.contiguous()
    tp_size = int(getattr(lm_head, "tp_size", 1))
    all_gather_fn = getattr(lm_head, "_cert2_all_gather_fn", None)
    if tp_size > 1 and all_gather_fn is None:
        from vllm.distributed import tensor_model_parallel_all_gather as all_gather_fn
    s_cap = cert2_effective_survivor_cap(m, tp_size)
    cert2_w.ensure_workspace(m, s_cap, dev)

    org_vocab_size = int(logits_processor.org_vocab_size)
    shard_indices = getattr(lm_head, "shard_indices", None)
    vocab_start = int(getattr(shard_indices, "org_vocab_start_index", 0))
    n_valid = valid_vocab_rows_on_shard(lm_head, org_vocab_size, cert2_w.n)
    st = ctypes.c_void_p(
        torch.cuda.current_stream(dev).cuda_stream if hidden_states.is_cuda else 0
    )

    exp_idx = ctx.expanded_idx_mapping
    max_num_reqs = min(
        int(ctx.temperature_gpu.shape[0]),
        int(ctx.min_p_gpu.shape[0]),
    )
    if int(exp_idx.shape[0]) < m or max_num_reqs <= 0:
        return None
    exp_idx = exp_idx[:m]
    use_v3_fused = (
        is_cert2_fused_pipeline_enabled()
        and hasattr(lib, "cert2_quant_act_and_screen_v3")
        and hasattr(lib, "cert2_compact_and_eval_bf12_v3")
        and exp_idx.dtype in (torch.int32, torch.int64)
    )
    if not use_v3_fused and exp_idx.dtype != torch.int64:
        exp_idx = exp_idx.to(torch.int64)
    exp_idx_c = exp_idx.contiguous()
    idx_is_i32 = int(exp_idx_c.dtype == torch.int32)

    pkt_words = 1 + m + m * s_cap
    local_pkt = cert2_w.packet_buf[:, :pkt_words]
    lut0, lut1, lut2, lut3 = bf12_w.lut_u32

    if use_v3_fused:
        has_gumbel_inputs = (
            ctx.seeds_gpu is not None and ctx.pos_gpu is not None
        )
        pos_c = None
        pos_is_i32 = 0
        if has_gumbel_inputs:
            max_num_reqs = min(max_num_reqs, int(ctx.seeds_gpu.shape[0]))
            if int(ctx.pos_gpu.shape[0]) < m or max_num_reqs <= 0:
                return None
            if ctx.pos_gpu.dtype in (torch.int32, torch.int64):
                pos_c = ctx.pos_gpu[:m].contiguous()
            else:
                pos_c = ctx.pos_gpu[:m].to(torch.int64).contiguous()
            pos_is_i32 = int(pos_c.dtype == torch.int32)

        if hasattr(lib, "cert2_quant_act_and_screen_v4"):
            wmeta4 = cert2_w.ensure_wmeta4(
                dev, lib=lib, stream_ptr=int(st.value or 0)
            )
            err = lib.cert2_quant_act_and_screen_v4(
                ctypes.c_void_p(flat_c.data_ptr()),
                ctypes.c_void_p(cert2_w.q_w.data_ptr()),
                ctypes.c_void_p(cert2_w.s_w.data_ptr()),
                ctypes.c_void_p(cert2_w.rw_err.data_ptr()),
                ctypes.c_void_p(cert2_w.rw_hat_norm.data_ptr()),
                ctypes.c_void_p(wmeta4.data_ptr()),
                ctypes.c_void_p(cert2_w.q_x.data_ptr()),
                ctypes.c_void_p(cert2_w.s_x.data_ptr()),
                ctypes.c_void_p(cert2_w.norm_x.data_ptr()),
                ctypes.c_void_p(cert2_w.norm_err_x.data_ptr()),
                ctypes.c_void_p(cert2_w.xmeta4.data_ptr()),
                ctypes.c_void_p(cert2_w.ub_buf.data_ptr()),
                ctypes.c_void_p(cert2_w.local_lb_max.data_ptr()),
                ctypes.c_void_p(cert2_w.cta_lb_buf.data_ptr()),
                ctypes.c_void_p(cert2_w.cta_arrival_cnt.data_ptr()),
                ctypes.c_void_p(local_pkt.data_ptr()),
                ctypes.c_void_p(0),
                ctypes.c_void_p(exp_idx_c.data_ptr()),
                idx_is_i32,
                ctypes.c_void_p(ctx.temperature_gpu.data_ptr()),
                ctypes.c_void_p(ctx.min_p_gpu.data_ptr()),
                ctypes.c_void_p(ctx.seeds_gpu.data_ptr())
                if pos_c is not None
                else ctypes.c_void_p(0),
                ctypes.c_void_p(pos_c.data_ptr())
                if pos_c is not None
                else ctypes.c_void_p(0),
                pos_is_i32,
                ctypes.c_void_p(cert2_w.row_mode_buf.data_ptr()),
                ctypes.c_void_p(cert2_w.row_temp_buf.data_ptr()),
                ctypes.c_void_p(cert2_w.row_word_seed_buf.data_ptr()),
                m,
                cert2_w.n,
                n_valid,
                cert2_w.k,
                vocab_start,
                max_num_reqs,
                1 if ctx.is_draft else 0,
                1,
                st,
            )
            if err != 0:
                raise RuntimeError(
                    f"cert2_quant_act_and_screen_v4 failed with CUDA error {err}"
                )
        else:
            err = lib.cert2_quant_act_and_screen_v3(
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
                ctypes.c_void_p(cert2_w.cta_lb_buf.data_ptr()),
                ctypes.c_void_p(cert2_w.cta_arrival_cnt.data_ptr()),
                ctypes.c_void_p(local_pkt.data_ptr()),
                ctypes.c_void_p(exp_idx_c.data_ptr()),
                idx_is_i32,
                ctypes.c_void_p(ctx.temperature_gpu.data_ptr()),
                ctypes.c_void_p(ctx.min_p_gpu.data_ptr()),
                ctypes.c_void_p(ctx.seeds_gpu.data_ptr())
                if pos_c is not None
                else ctypes.c_void_p(0),
                ctypes.c_void_p(pos_c.data_ptr())
                if pos_c is not None
                else ctypes.c_void_p(0),
                pos_is_i32,
                ctypes.c_void_p(cert2_w.row_mode_buf.data_ptr()),
                ctypes.c_void_p(cert2_w.row_temp_buf.data_ptr()),
                ctypes.c_void_p(cert2_w.row_word_seed_buf.data_ptr()),
                m,
                cert2_w.n,
                n_valid,
                cert2_w.k,
                vocab_start,
                max_num_reqs,
                1 if ctx.is_draft else 0,
                1,
                st,
            )
            if err != 0:
                raise RuntimeError(
                    f"cert2_quant_act_and_screen_v3 failed with CUDA error {err}"
                )

        local_lb = cert2_w.local_lb_max[:m]
        if tp_size > 1:
            lb_in = all_gather_fn(local_lb.unsqueeze(0), dim=0).contiguous()
            lb_tp = tp_size
        else:
            lb_in = local_lb
            lb_tp = 1

        err = lib.cert2_compact_and_eval_bf12_v3(
            ctypes.c_void_p(flat_c.data_ptr()),
            ctypes.c_void_p(cert2_w.ub_buf.data_ptr()),
            ctypes.c_void_p(lb_in.data_ptr()),
            lb_tp,
            ctypes.c_void_p(exp_idx_c.data_ptr()),
            idx_is_i32,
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
            1 if ctx.is_draft else 0,
            1,
            st,
        )
        if err != 0:
            raise RuntimeError(
                f"cert2_compact_and_eval_bf12_v3 failed with CUDA error {err}"
            )
    else:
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
            raise RuntimeError(
                f"cert2_quant_act_and_screen failed with CUDA error {err}"
            )

        local_lb = cert2_w.local_lb_max[:m]
        if tp_size > 1:
            gathered_lb = all_gather_fn(local_lb.unsqueeze(0), dim=0)
            global_lb_star = gathered_lb.max(dim=0).values
        else:
            global_lb_star = local_lb

        # Stage C: compact survivors & evaluate exact BF12+CSR FP32 dot products.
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
            raise RuntimeError(
                f"cert2_compact_and_eval_bf12 failed with CUDA error {err}"
            )

    # Stage D: compact SparkNet one-shot RDMA all_gather (<256 KiB) + device-checked scatter.
    gathered_pkt = all_gather_fn(local_pkt, dim=0) if tp_size > 1 else local_pkt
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
            idx_mapping=exp_idx_c if ctx.is_draft else None,
            idx_mapping_is_i32=idx_is_i32,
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
            if hasattr(lib, "cert2_scatter_survivors_v3"):
                err = lib.cert2_scatter_survivors_v3(
                    ctypes.c_void_p(gathered_pkt.contiguous().data_ptr()),
                    ctypes.c_void_p(logits_out.data_ptr()),
                    ctypes.c_void_p(exp_idx_c.data_ptr()),
                    idx_is_i32,
                    tp_size,
                    m,
                    org_vocab_size,
                    s_cap,
                    1,
                    st,
                )
            else:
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
            if hidden_states.is_cuda and cert2_w.overflow_event is not None:
                cur_stream = torch.cuda.current_stream(dev)
                cert2_w.overflow_cpu.copy_(cert2_w.overflow_gpu, non_blocking=True)
                cert2_w.overflow_event.record(cur_stream)
                cert2_w.overflow_event.synchronize()
                ovf_flag = int(cert2_w.overflow_cpu[0])
            else:
                ovf_flag = int(cert2_w.overflow_gpu[0])
            if ovf_flag != 0:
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
    allow_cpu_host = bool(getattr(lm_head, "_cert2_allow_cpu_host_lib", False))
    if (
        torch is None
        or hidden_states.dtype != torch.bfloat16
        or (not hidden_states.is_cuda and not allow_cpu_host)
    ):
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

    use_v4_local_argmax = (
        is_cert2_local_argmax_enabled()
        and is_cert2_fused_pipeline_enabled()
        and hasattr(lib, "cert2_quant_act_and_screen_v4")
        and hasattr(lib, "cert2_local_argmax_bf12_v4")
        and hasattr(lib, "cert2_reduce_rank_argmax_v4")
    )
    is_capturing_cuda = bool(
        hidden_states.is_cuda and torch.cuda.is_current_stream_capturing()
    )
    if is_capturing_cuda and not use_v4_local_argmax:
        return None

    dev = flat.device
    flat_c = flat.contiguous()
    tp_size = int(getattr(lm_head, "tp_size", 1))
    all_gather_fn = getattr(lm_head, "_cert2_all_gather_fn", None)
    if tp_size > 1 and all_gather_fn is None:
        from vllm.distributed import tensor_model_parallel_all_gather as all_gather_fn

    org_vocab_size = int(logits_processor.org_vocab_size)
    shard_indices = getattr(lm_head, "shard_indices", None)
    vocab_start = int(getattr(shard_indices, "org_vocab_start_index", 0))
    n_valid = valid_vocab_rows_on_shard(lm_head, org_vocab_size, cert2_w.n)
    cur_stream = torch.cuda.current_stream(dev) if hidden_states.is_cuda else None
    st_id = int(cur_stream.cuda_stream) if cur_stream is not None else 0
    st = ctypes.c_void_p(st_id)

    active_ctx = _ACTIVE_CERT2_CTX.get()
    is_draft = bool(active_ctx is not None and active_ctx.is_draft)
    lut0, lut1, lut2, lut3 = bf12_w.lut_u32

    idx_c = None
    idx_is_i32 = 0
    if (
        is_draft
        and active_ctx is not None
        and getattr(active_ctx, "expanded_idx_mapping", None) is not None
        and int(active_ctx.expanded_idx_mapping.shape[0]) >= m
        and active_ctx.expanded_idx_mapping.dtype in (torch.int32, torch.int64)
    ):
        idx_c = active_ctx.expanded_idx_mapping[:m].contiguous()
        idx_is_i32 = int(idx_c.dtype == torch.int32)

    # ABI v4 Zero-Overflow, Zero-Host-Sync, `TP * M * 8 B` (`96 B` at `TP=3, M=4`) AllGather fast path:
    if use_v4_local_argmax:
        cert2_w.ensure_workspace(m, 32, dev)
        cert2_w.ensure_greedy_local_argmax_workspace(m, tp_size, dev)
        wmeta4 = cert2_w.ensure_wmeta4(dev, lib=lib, stream_ptr=st_id)
        rec = _ACTIVE_HOST_GRAPH_RECORDER.get()
        is_recording = is_capturing_cuda or (rec is not None)
        capture_lb_buf = None
        capture_am_buf = None
        if tp_size > 1 and is_recording:
            # Never hand packed-index C kernels a strided slice of the `>= 64`-row workspace:
            # use the tightly packed `[tp_size, m]` per-shape capture buffers.
            capture_lb_buf, capture_am_buf = cert2_w.ensure_greedy_capture_bufs(
                m, tp_size, dev
            )

        err = _record_or_run_c_call(
            lib.cert2_quant_act_and_screen_v4,
            ctypes.c_void_p(flat_c.data_ptr()),
            ctypes.c_void_p(cert2_w.q_w.data_ptr()),
            ctypes.c_void_p(cert2_w.s_w.data_ptr()),
            ctypes.c_void_p(cert2_w.rw_err.data_ptr()),
            ctypes.c_void_p(cert2_w.rw_hat_norm.data_ptr()),
            ctypes.c_void_p(wmeta4.data_ptr()),
            ctypes.c_void_p(cert2_w.q_x.data_ptr()),
            ctypes.c_void_p(cert2_w.s_x.data_ptr()),
            ctypes.c_void_p(cert2_w.norm_x.data_ptr()),
            ctypes.c_void_p(cert2_w.norm_err_x.data_ptr()),
            ctypes.c_void_p(cert2_w.xmeta4.data_ptr()),
            ctypes.c_void_p(cert2_w.ub_buf.data_ptr()),
            ctypes.c_void_p(cert2_w.local_lb_max.data_ptr()),
            ctypes.c_void_p(cert2_w.cta_lb_buf.data_ptr()),
            ctypes.c_void_p(cert2_w.cta_arrival_cnt.data_ptr()),
            ctypes.c_void_p(0),
            ctypes.c_void_p(cert2_w.greedy_survivor_counts.data_ptr()),
            ctypes.c_void_p(idx_c.data_ptr()) if idx_c is not None else ctypes.c_void_p(0),
            idx_is_i32,
            ctypes.c_void_p(0),
            ctypes.c_void_p(0),
            ctypes.c_void_p(0),
            ctypes.c_void_p(0),
            0,
            ctypes.c_void_p(cert2_w.row_mode_buf.data_ptr()),
            ctypes.c_void_p(cert2_w.row_temp_buf.data_ptr()),
            ctypes.c_void_p(cert2_w.row_word_seed_buf.data_ptr()),
            m,
            cert2_w.n,
            n_valid,
            cert2_w.k,
            vocab_start,
            1,
            1 if is_draft else 0,
            1,
            st,
        )
        if err != 0:
            raise RuntimeError(
                f"cert2_quant_act_and_screen_v4 failed with CUDA error {err}"
            )

        local_lb = cert2_w.local_lb_max[:m]
        if tp_size > 1:
            if is_recording:
                dst_lb = capture_lb_buf

                def _do_greedy_lb_gather(
                    s_lb: Any = local_lb,
                    d_lb: Any = dst_lb,
                    ag: Any = all_gather_fn,
                ) -> None:
                    d_lb.copy_(ag(s_lb.unsqueeze(0), dim=0))

                _do_greedy_lb_gather()
                if rec is not None:
                    rec.add_op(_do_greedy_lb_gather)
                lb_in = dst_lb
            else:
                lb_in = all_gather_fn(local_lb.unsqueeze(0), dim=0).contiguous()
            lb_tp = tp_size
        else:
            lb_in = local_lb
            lb_tp = 1

        local_am = cert2_w.local_argmax_pkt[:, :m]
        err = _record_or_run_c_call(
            lib.cert2_local_argmax_bf12_v4,
            ctypes.c_void_p(flat_c.data_ptr()),
            ctypes.c_void_p(cert2_w.ub_buf.data_ptr()),
            ctypes.c_void_p(lb_in.data_ptr()),
            lb_tp,
            ctypes.c_void_p(idx_c.data_ptr()) if idx_c is not None else ctypes.c_void_p(0),
            idx_is_i32,
            ctypes.c_void_p(cert2_w.greedy_survivor_rows.data_ptr()),
            ctypes.c_void_p(cert2_w.greedy_survivor_counts.data_ptr()),
            ctypes.c_void_p(bf12_w.packed_dense.data_ptr()),
            ctypes.c_void_p(bf12_w.csr_row_ptr.data_ptr()),
            ctypes.c_void_p(bf12_w.csr_col_val.data_ptr()),
            lut0,
            lut1,
            lut2,
            lut3,
            ctypes.c_void_p(local_am.data_ptr()),
            m,
            cert2_w.n,
            n_valid,
            cert2_w.k,
            vocab_start,
            cert2_w.n,
            1 if is_draft else 0,
            1,  # skip_count_init (zeroed in Stage A)
            st,
        )
        if err != 0:
            raise RuntimeError(
                f"cert2_local_argmax_bf12_v4 failed with CUDA error {err}"
            )

        if tp_size > 1:
            if is_recording:
                dst_am = capture_am_buf

                def _do_greedy_am_gather(
                    s_am: Any = local_am,
                    d_am: Any = dst_am,
                    ag: Any = all_gather_fn,
                ) -> None:
                    d_am.copy_(ag(s_am, dim=0))

                _do_greedy_am_gather()
                if rec is not None:
                    rec.add_op(_do_greedy_am_gather)
                gathered_am = dst_am
            else:
                gathered_am = all_gather_fn(local_am, dim=0).contiguous()
        else:
            gathered_am = local_am

        err = _record_or_run_c_call(
            lib.cert2_reduce_rank_argmax_v4,
            ctypes.c_void_p(gathered_am.data_ptr()),
            ctypes.c_void_p(idx_c.data_ptr()) if idx_c is not None else ctypes.c_void_p(0),
            idx_is_i32,
            ctypes.c_void_p(cert2_w.argmax_buf.data_ptr()),
            ctypes.c_void_p(cert2_w.max_logit_buf.data_ptr()),
            tp_size,
            m,
            org_vocab_size,
            1 if is_draft else 0,
            st,
        )
        if err != 0:
            raise RuntimeError(
                f"cert2_reduce_rank_argmax_v4 failed with CUDA error {err}"
            )

        out_ids = cert2_w.argmax_buf[:m]
        if not is_recording:
            out_ids = out_ids.clone()
        return out_ids.reshape(*hidden_states.shape[:-1])

    s_cap = cert2_effective_survivor_cap(m, tp_size)
    cert2_w.ensure_workspace(m, s_cap, dev)
    pkt_words = 1 + m + m * s_cap
    local_pkt = cert2_w.packet_buf[:, :pkt_words]

    use_v3_fused = (
        is_cert2_fused_pipeline_enabled()
        and hasattr(lib, "cert2_quant_act_and_screen_v3")
        and hasattr(lib, "cert2_compact_and_eval_bf12_v3")
    )

    if use_v3_fused:
        err = lib.cert2_quant_act_and_screen_v3(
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
            ctypes.c_void_p(cert2_w.cta_lb_buf.data_ptr()),
            ctypes.c_void_p(cert2_w.cta_arrival_cnt.data_ptr()),
            ctypes.c_void_p(local_pkt.data_ptr()),
            ctypes.c_void_p(idx_c.data_ptr()) if idx_c is not None else ctypes.c_void_p(0),
            idx_is_i32,
            ctypes.c_void_p(0),
            ctypes.c_void_p(0),
            ctypes.c_void_p(0),
            ctypes.c_void_p(0),
            0,
            ctypes.c_void_p(cert2_w.row_mode_buf.data_ptr()),
            ctypes.c_void_p(cert2_w.row_temp_buf.data_ptr()),
            ctypes.c_void_p(cert2_w.row_word_seed_buf.data_ptr()),
            m,
            cert2_w.n,
            n_valid,
            cert2_w.k,
            vocab_start,
            1,
            1 if is_draft else 0,
            1,
            st,
        )
        if err != 0:
            raise RuntimeError(
                f"cert2_quant_act_and_screen_v3 failed with CUDA error {err}"
            )

        local_lb = cert2_w.local_lb_max[:m]
        if tp_size > 1:
            lb_in = all_gather_fn(local_lb.unsqueeze(0), dim=0).contiguous()
            lb_tp = tp_size
        else:
            lb_in = local_lb
            lb_tp = 1

        err = lib.cert2_compact_and_eval_bf12_v3(
            ctypes.c_void_p(flat_c.data_ptr()),
            ctypes.c_void_p(cert2_w.ub_buf.data_ptr()),
            ctypes.c_void_p(lb_in.data_ptr()),
            lb_tp,
            ctypes.c_void_p(cert2_w.greedy_idx_gpu.data_ptr())
            if idx_c is None
            else ctypes.c_void_p(idx_c.data_ptr()),
            0 if idx_c is None else idx_is_i32,
            ctypes.c_void_p(cert2_w.greedy_temp_gpu.data_ptr())
            if idx_c is None
            else ctypes.c_void_p(active_ctx.temperature_gpu.data_ptr()),
            ctypes.c_void_p(cert2_w.greedy_minp_gpu.data_ptr())
            if idx_c is None
            else ctypes.c_void_p(active_ctx.min_p_gpu.data_ptr()),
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
            1
            if idx_c is None
            else int(active_ctx.temperature_gpu.shape[0]),
            1 if is_draft else 0,
            1,
            st,
        )
        if err != 0:
            raise RuntimeError(
                f"cert2_compact_and_eval_bf12_v3 failed with CUDA error {err}"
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
            raise RuntimeError(
                f"cert2_quant_act_and_screen failed with CUDA error {err}"
            )

        local_lb = cert2_w.local_lb_max[:m]
        if tp_size > 1:
            gathered_lb = all_gather_fn(local_lb.unsqueeze(0), dim=0)
            global_lb_star = gathered_lb.max(dim=0).values
        else:
            global_lb_star = local_lb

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
            raise RuntimeError(
                f"cert2_compact_and_eval_bf12 failed with CUDA error {err}"
            )

    gathered_pkt = all_gather_fn(local_pkt, dim=0) if tp_size > 1 else local_pkt
    if hasattr(lib, "cert2_packet_argmax_v3"):
        err = lib.cert2_packet_argmax_v3(
            ctypes.c_void_p(gathered_pkt.contiguous().data_ptr()),
            ctypes.c_void_p(idx_c.data_ptr()) if idx_c is not None else ctypes.c_void_p(0),
            idx_is_i32,
            ctypes.c_void_p(cert2_w.argmax_buf.data_ptr()),
            ctypes.c_void_p(cert2_w.max_logit_buf.data_ptr()),
            ctypes.c_void_p(cert2_w.overflow_gpu.data_ptr()),
            tp_size,
            m,
            org_vocab_size,
            s_cap,
            1 if is_draft else 0,
            st,
        )
    else:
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

    if not is_draft:
        if cur_stream is not None and cert2_w.overflow_event is not None:
            cert2_w.overflow_cpu.copy_(cert2_w.overflow_gpu, non_blocking=True)
            cert2_w.overflow_event.record(cur_stream)
            cert2_w.overflow_event.synchronize()
            ovf_val = int(cert2_w.overflow_cpu[0])
        else:
            ovf_val = int(cert2_w.overflow_gpu[0])
        if ovf_val != 0:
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


class _HostRecordedGraphExec:
    """Offline static-address graph replay recorder for CPU host-simulation testing.

    During `with graph.record():`, every captured step appends closures bound strictly
    to the capture-time `data_ptr()` integers and static buffer views. Calling
    `graph.replay()` replays ONLY those frozen operations in exact capture order with
    zero host re-binding, faithfully verifying static-pointer CUDAGraph invariants.
    """

    def __init__(self) -> None:
        self._ops: list[Any] = []
        self.replay_count: int = 0

    def add_op(self, fn: Any) -> None:
        self._ops.append(fn)

    def replay(self) -> None:
        self.replay_count += 1
        for op in self._ops:
            op()

    def reset(self) -> None:
        self._ops.clear()


_ACTIVE_HOST_GRAPH_RECORDER: contextvars.ContextVar[_HostRecordedGraphExec | None] = (
    contextvars.ContextVar("spark_nemochonk_host_graph_rec", default=None)
)


def _record_or_run_c_call(fn: Any, *c_args: Any) -> int:
    """Execute `fn(*c_args)` now; if `_HostRecordedGraphExec` is recording, also freeze the exact C args."""
    rec = _ACTIVE_HOST_GRAPH_RECORDER.get()
    frozen = tuple(c_args)
    rc = int(fn(*frozen))
    if rec is not None:
        def _re_exec(f: Any = fn, a: tuple[Any, ...] = frozen) -> None:
            err = int(f(*a))
            if err != 0:
                raise RuntimeError(f"Captured C kernel replay failed with error {err}")

        rec.add_op(_re_exec)
    return rc


def _resolve_spec_lm_head_and_logits_proc(spec: Any) -> tuple[Any, Any]:
    """Locate `(lm_head, logits_processor)` on `spec.model` carrying packed `BF12+CSR` + `CERT=2` weights."""
    model = getattr(spec, "model", None)
    if model is None:
        return None, None
    lm_head = getattr(model, "lm_head", None)
    if lm_head is None:
        sh = getattr(model, "shared_head", None)
        lm_head = getattr(sh, "head", None) if sh is not None else None
    logits_proc = getattr(model, "logits_processor", None)
    if lm_head is None or logits_proc is None:
        return None, None
    if (
        getattr(lm_head, "_bf12_csr_weight", None) is None
        or getattr(lm_head, "_cert2_packed_head", None) is None
    ):
        return None, None
    if (
        getattr(logits_proc, "soft_cap", None) is not None
        or float(getattr(logits_proc, "scale", 1.0)) != 1.0
    ):
        return None, None
    return lm_head, logits_proc


def _resolve_gumbel_sample_fn(spec: Any) -> Any:
    fn = getattr(spec, "_nemochonk_gumbel_sample_fn", None)
    if callable(fn):
        return fn
    with contextlib.suppress(ImportError):
        from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample

        return gumbel_sample
    return None


@dataclass
class _SpecKvGroupDescriptors:
    num_kv_groups: int
    block_table_ptrs: Any  # int64 [G]
    block_table_strides: Any  # int64 [G]
    num_blocks_gpu: Any  # int32 [G, max_r]
    num_blocks_stride0: int
    kernel_block_sizes: Any  # int32 [G]
    slot_mapping_enabled: Any  # uint8 [G]
    slot_mapping_circular: Any  # uint8 [G]


def _extract_spec_kv_group_descriptors(
    spec: Any,
    device: Any,
) -> _SpecKvGroupDescriptors | None:
    """Extract persistent multi-group KV block-table descriptors for `cert2_mtp_advance_step`."""
    bt_obj = getattr(spec, "block_tables", None)
    if bt_obj is None:
        return None
    if int(getattr(bt_obj, "cp_size", 1) or 1) != 1:
        return None

    attn_groups_2d = getattr(spec, "attn_groups", None)
    if not attn_groups_2d:
        return None
    flat_groups = [grp for groups in attn_groups_2d for grp in groups]
    if not flat_groups or not all(
        bool(getattr(grp, "supports_draft_decode_metadata_update", False))
        for grp in flat_groups
    ):
        return None

    bt_list = getattr(bt_obj, "input_block_tables", None)
    if not bt_list:
        return None
    bt_tensors = list(bt_list)
    num_groups = len(bt_tensors)
    max_r = int(getattr(spec, "max_num_reqs", 0) or 0)
    if num_groups <= 0 or max_r <= 0:
        return None
    for t in bt_tensors:
        if (
            not isinstance(t, torch.Tensor)
            or t.dtype != torch.int32
            or t.ndim != 2
            or int(t.stride(1)) != 1
            or int(t.shape[0]) < max_r
        ):
            return None

    ptrs = torch.tensor(
        [int(t.data_ptr()) for t in bt_tensors], dtype=torch.int64, device=device
    )
    strides = torch.tensor(
        [int(t.stride(0)) for t in bt_tensors], dtype=torch.int64, device=device
    )

    raw_nb = getattr(bt_obj, "num_blocks", None)
    if (
        isinstance(raw_nb, torch.Tensor)
        and raw_nb.dtype == torch.int32
        and raw_nb.ndim == 2
        and int(raw_nb.shape[0]) >= num_groups
        and int(raw_nb.shape[1]) >= max_r
        and int(raw_nb.stride(1)) == 1
        and raw_nb.device == device
    ):
        num_blocks_gpu = raw_nb
        nb_stride0 = int(raw_nb.stride(0))
    else:
        num_blocks_gpu = torch.empty(
            (num_groups, max_r), dtype=torch.int32, device=device
        )
        for g_idx, t in enumerate(bt_tensors):
            num_blocks_gpu[g_idx].fill_(int(t.shape[1]))
        nb_stride0 = int(num_blocks_gpu.stride(0))

    raw_kbs = getattr(bt_obj, "kernel_block_sizes", None)
    if isinstance(raw_kbs, torch.Tensor):
        kbs_list = [int(x) for x in raw_kbs.detach().cpu().tolist()[:num_groups]]
    elif isinstance(raw_kbs, (list, tuple)) and len(raw_kbs) >= num_groups:
        kbs_list = [int(x) for x in raw_kbs[:num_groups]]
    else:
        return None
    if any(k <= 0 for k in kbs_list):
        return None
    kbs_gpu = torch.tensor(kbs_list, dtype=torch.int32, device=device)

    raw_en = getattr(bt_obj, "slot_mapping_enabled", None)
    if isinstance(raw_en, torch.Tensor):
        en_list = [1 if bool(x) else 0 for x in raw_en.detach().cpu().tolist()[:num_groups]]
    elif isinstance(raw_en, (list, tuple)) and len(raw_en) >= num_groups:
        en_list = [1 if bool(x) else 0 for x in raw_en[:num_groups]]
    else:
        en_list = [1] * num_groups
    en_gpu = torch.tensor(en_list, dtype=torch.uint8, device=device)

    raw_circ = getattr(bt_obj, "slot_mapping_circular", None)
    if isinstance(raw_circ, torch.Tensor):
        circ_list = [
            1 if bool(x) else 0 for x in raw_circ.detach().cpu().tolist()[:num_groups]
        ]
    elif isinstance(raw_circ, (list, tuple)) and len(raw_circ) >= num_groups:
        circ_list = [1 if bool(x) else 0 for x in raw_circ[:num_groups]]
    else:
        circ_list = [0] * num_groups
    circ_gpu = torch.tensor(circ_list, dtype=torch.uint8, device=device)

    return _SpecKvGroupDescriptors(
        num_kv_groups=num_groups,
        block_table_ptrs=ptrs,
        block_table_strides=strides,
        num_blocks_gpu=num_blocks_gpu,
        num_blocks_stride0=nb_stride0,
        kernel_block_sizes=kbs_gpu,
        slot_mapping_enabled=en_gpu,
        slot_mapping_circular=circ_gpu,
    )


def _extract_indexer_decode_seq_lens(
    attn_metadata: Any,
    b_pad: int,
) -> tuple[Any | None, int, bool]:
    """Return `(indexer_decode_seq_lens_tensor, width, ok)` from decode `attn_metadata`."""
    if not isinstance(attn_metadata, dict):
        return None, 0, True
    found_tensor = None
    found_width = 0
    for meta in attn_metadata.values():
        decode = getattr(meta, "decode", None)
        if decode is None:
            continue
        dec_sl = getattr(decode, "seq_lens", None)
        if dec_sl is None:
            continue
        if (
            not isinstance(dec_sl, torch.Tensor)
            or dec_sl.dtype != torch.int32
            or not dec_sl.is_contiguous()
        ):
            return None, 0, False
        if dec_sl.ndim == 1:
            if int(dec_sl.shape[0]) < b_pad:
                return None, 0, False
            width = 1
        elif dec_sl.ndim == 2:
            if int(dec_sl.shape[0]) != b_pad or int(dec_sl.shape[1]) <= 0:
                return None, 0, False
            width = int(dec_sl.shape[1])
        else:
            return None, 0, False
        if found_tensor is None:
            found_tensor = dec_sl
            found_width = width
        elif (
            int(found_tensor.data_ptr()) != int(dec_sl.data_ptr())
            or found_width != width
        ):
            return None, 0, False
    return found_tensor, found_width, True


def _build_decode_step1_metadata_on_dedicated_slots(
    spec: Any,
    b_pad: int,
) -> tuple[Any, Any, Any | None, int] | None:
    """Build step-1 uniform decode `attn_metadata` & `slot_mappings_by_layer` bound to `_nemochonk_decode_slot_mappings`."""
    bt_obj = getattr(spec, "block_tables", None)
    dec_slots = getattr(spec, "_nemochonk_decode_slot_mappings", None)
    if bt_obj is None or dec_slots is None:
        return None

    cg_mode = None
    with contextlib.suppress(ImportError):
        from vllm.config.compilation import CUDAGraphMode

        cg_mode = CUDAGraphMode.FULL
    if cg_mode is None:
        cg_mode = type("_CGFull", (), {"name": "FULL"})()

    batch_desc = None
    with contextlib.suppress(ImportError):
        from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

        batch_desc = BatchExecutionDescriptor(
            cg_mode=cg_mode,
            num_tokens=b_pad,
            num_reqs=b_pad,
        )
    if batch_desc is None:
        batch_desc = type(
            "_BatchDesc",
            (),
            {"cg_mode": cg_mode, "num_tokens": b_pad, "num_reqs": b_pad},
        )()

    seq_ub = getattr(spec, "_draft_seq_lens_cpu_upper_bound", None)
    if not isinstance(seq_ub, torch.Tensor) or int(seq_ub.shape[0]) < b_pad:
        seq_ub = torch.full(
            (b_pad,),
            int(getattr(spec, "max_model_len", 4096)),
            dtype=torch.int32,
            device="cpu",
        )
    else:
        seq_ub = seq_ub[:b_pad].clone().fill_(
            int(getattr(spec, "max_model_len", 4096))
        )

    had_orig_slots = hasattr(bt_obj, "slot_mappings")
    orig_slots = getattr(bt_obj, "slot_mappings", None)
    bt_obj.slot_mappings = dec_slots
    try:
        attn_meta = spec._build_uniform_attn_metadata(
            batch_desc=batch_desc,
            num_reqs=b_pad,
            num_query_per_req=1,
            seq_lens_cpu_upper_bound=seq_ub,
            step=1,
        )
    finally:
        if had_orig_slots:
            bt_obj.slot_mappings = orig_slots
        else:
            with contextlib.suppress(AttributeError):
                delattr(bt_obj, "slot_mappings")

    if attn_meta is None:
        return None
    idx_sl, idx_w, idx_ok = _extract_indexer_decode_seq_lens(attn_meta, b_pad)
    if not idx_ok:
        return None

    slot_mappings_by_layer = None
    with contextlib.suppress(Exception):
        from vllm.v1.worker.gpu.attn_utils import build_slot_mappings_by_layer

        if getattr(spec, "kv_cache_config", None) is not None:
            slot_mappings_by_layer = build_slot_mappings_by_layer(
                dec_slots[:, :b_pad],
                spec.kv_cache_config,
            )
    if slot_mappings_by_layer is None:
        slot_mappings_by_layer = dec_slots[:, :b_pad]

    return attn_meta, slot_mappings_by_layer, idx_sl, idx_w


def _packed_step_gather_buf(
    spec: Any,
    *,
    name: str,
    b_pad: int,
    step_s: int,
    tp_size: int,
    cols: int,
    dtype: Any,
    device: Any,
) -> Any:
    """Return a tightly packed `[tp_size, cols]` all-gather destination kept alive on `spec`.

    The captured draft-step C entrypoints index gathered rows at packed
    `r * M + m` / `r * pkt_words`, so slicing a `max_bpad`-row buffer produces
    wrong strides whenever `b_pad < max_bpad` under `TP > 1`. Buffers are cached
    per `(name, step_s, b_pad)` for the lifetime of the captured graphs.
    """
    cache = getattr(spec, "_nemochonk_step_gathered_packed", None)
    if cache is None:
        cache = {}
        spec._nemochonk_step_gathered_packed = cache
    key = (str(name), int(step_s), int(b_pad))
    buf = cache.get(key)
    shape = (int(tp_size), int(cols))
    if (
        buf is None
        or buf.device != device
        or tuple(buf.shape) != shape
        or buf.dtype != dtype
    ):
        buf = torch.empty(shape, dtype=dtype, device=device)
        cache[key] = buf
    return buf


def _emit_captured_cert2_draft_sample_step(
    *,
    spec: Any,
    lib: Any,
    lm_head: Any,
    logits_proc: Any,
    sample_hs: Any,
    step_s: int,
    b_pad: int,
    s_cap: int,
    greedy_fast: bool,
    gumbel_sample_fn: Any,
    all_gather_fn: Any,
    stream_ptr: int,
) -> Any:
    """Emit capture-safe `CERT=2` draft screen + survivor BF12+CSR + self-cleaning sample/argmax for step `step_s`."""
    bf12_w = lm_head._bf12_csr_weight
    cert2_w: Cert2PackedHead = lm_head._cert2_packed_head
    tp_size = int(getattr(lm_head, "tp_size", 1) or 1)
    org_vocab_size = int(logits_proc.org_vocab_size)
    shard_indices = getattr(lm_head, "shard_indices", None)
    vocab_start = int(getattr(shard_indices, "org_vocab_start_index", 0))
    n_valid = valid_vocab_rows_on_shard(lm_head, org_vocab_size, cert2_w.n)
    max_num_reqs = min(
        int(spec.temperature.shape[0]),
        int(spec._nemochonk_min_p.shape[0]),
    )
    st = ctypes.c_void_p(stream_ptr)

    local_lb = spec._nemochonk_step_local_lb[step_s][:b_pad]
    pkt_words = 1 + b_pad + b_pad * s_cap
    local_pkt = spec._nemochonk_step_local_pkt[step_s][:, :pkt_words]
    sampled_out = spec._nemochonk_step_sampled_tok[step_s][:b_pad]
    lut0, lut1, lut2, lut3 = bf12_w.lut_u32
    idx_ptr, idx_is_i32 = _spec_idx_mapping_c_ptr(spec)

    use_inline = 1 if (b_pad <= 4 and is_cert2_fused_pipeline_enabled()) else 0
    has_v4_screen = hasattr(lib, "cert2_quant_act_and_screen_v4")
    use_v4_draft_local_argmax = (
        greedy_fast
        and is_cert2_local_argmax_enabled()
        and has_v4_screen
        and hasattr(lib, "cert2_local_argmax_bf12_v4")
        and hasattr(lib, "cert2_reduce_rank_argmax_v4")
        and getattr(spec, "_nemochonk_step_local_argmax", None) is not None
        and getattr(spec, "_nemochonk_step_survivor_counts", None) is not None
        and (
            tp_size <= 1
            or bool(getattr(sample_hs, "is_cuda", False))
            or os.environ.get("VLLM_NEMOCHONK_CERT2_GMEGA_LOCAL_ARGMAX", "").strip() == "1"
        )
    )

    if has_v4_screen:
        wmeta4 = cert2_w.ensure_wmeta4(
            sample_hs.device, lib=lib, stream_ptr=stream_ptr
        )
        step_counts = (
            spec._nemochonk_step_survivor_counts[step_s][:b_pad]
            if use_v4_draft_local_argmax
            else None
        )
        rc_a = _record_or_run_c_call(
            lib.cert2_quant_act_and_screen_v4,
            ctypes.c_void_p(sample_hs.data_ptr()),
            ctypes.c_void_p(cert2_w.q_w.data_ptr()),
            ctypes.c_void_p(cert2_w.s_w.data_ptr()),
            ctypes.c_void_p(cert2_w.rw_err.data_ptr()),
            ctypes.c_void_p(cert2_w.rw_hat_norm.data_ptr()),
            ctypes.c_void_p(wmeta4.data_ptr()),
            ctypes.c_void_p(cert2_w.q_x.data_ptr()),
            ctypes.c_void_p(cert2_w.s_x.data_ptr()),
            ctypes.c_void_p(cert2_w.norm_x.data_ptr()),
            ctypes.c_void_p(cert2_w.norm_err_x.data_ptr()),
            ctypes.c_void_p(cert2_w.xmeta4.data_ptr()),
            ctypes.c_void_p(cert2_w.ub_buf.data_ptr()),
            ctypes.c_void_p(local_lb.data_ptr()),
            ctypes.c_void_p(cert2_w.cta_lb_buf.data_ptr()),
            ctypes.c_void_p(cert2_w.cta_arrival_cnt.data_ptr()),
            ctypes.c_void_p(0)
            if use_v4_draft_local_argmax
            else ctypes.c_void_p(local_pkt.data_ptr()),
            ctypes.c_void_p(step_counts.data_ptr())
            if step_counts is not None
            else ctypes.c_void_p(0),
            ctypes.c_void_p(spec.idx_mapping.data_ptr()),
            1,  # spec.idx_mapping is int32
            ctypes.c_void_p(0),
            ctypes.c_void_p(0),
            ctypes.c_void_p(0),
            ctypes.c_void_p(0),
            0,
            ctypes.c_void_p(cert2_w.row_mode_buf.data_ptr()),
            ctypes.c_void_p(cert2_w.row_temp_buf.data_ptr()),
            ctypes.c_void_p(cert2_w.row_word_seed_buf.data_ptr()),
            b_pad,
            cert2_w.n,
            n_valid,
            cert2_w.k,
            vocab_start,
            max_num_reqs,
            1,  # is_draft
            use_inline,
            st,
        )
        if rc_a != 0:
            raise RuntimeError(f"Captured cert2_quant_act_and_screen_v4 failed ({rc_a})")
    else:
        rc_a = _record_or_run_c_call(
            lib.cert2_quant_act_and_screen_v3,
            ctypes.c_void_p(sample_hs.data_ptr()),
            ctypes.c_void_p(cert2_w.q_w.data_ptr()),
            ctypes.c_void_p(cert2_w.s_w.data_ptr()),
            ctypes.c_void_p(cert2_w.rw_err.data_ptr()),
            ctypes.c_void_p(cert2_w.rw_hat_norm.data_ptr()),
            ctypes.c_void_p(cert2_w.q_x.data_ptr()),
            ctypes.c_void_p(cert2_w.s_x.data_ptr()),
            ctypes.c_void_p(cert2_w.norm_x.data_ptr()),
            ctypes.c_void_p(cert2_w.norm_err_x.data_ptr()),
            ctypes.c_void_p(cert2_w.ub_buf.data_ptr()),
            ctypes.c_void_p(local_lb.data_ptr()),
            ctypes.c_void_p(cert2_w.cta_lb_buf.data_ptr()),
            ctypes.c_void_p(cert2_w.cta_arrival_cnt.data_ptr()),
            ctypes.c_void_p(local_pkt.data_ptr()),
            ctypes.c_void_p(spec.idx_mapping.data_ptr()),
            1,  # spec.idx_mapping is int32
            ctypes.c_void_p(0),
            ctypes.c_void_p(0),
            ctypes.c_void_p(0),
            ctypes.c_void_p(0),
            0,
            ctypes.c_void_p(cert2_w.row_mode_buf.data_ptr()),
            ctypes.c_void_p(cert2_w.row_temp_buf.data_ptr()),
            ctypes.c_void_p(cert2_w.row_word_seed_buf.data_ptr()),
            b_pad,
            cert2_w.n,
            n_valid,
            cert2_w.k,
            vocab_start,
            max_num_reqs,
            1,  # is_draft
            use_inline,
            st,
        )
        if rc_a != 0:
            raise RuntimeError(f"Captured cert2_quant_act_and_screen_v3 failed ({rc_a})")

    rec = _ACTIVE_HOST_GRAPH_RECORDER.get()
    if tp_size > 1:
        gathered_lb_buf = _packed_step_gather_buf(
            spec,
            name="lb",
            b_pad=b_pad,
            step_s=step_s,
            tp_size=tp_size,
            cols=b_pad,
            dtype=torch.float32,
            device=local_lb.device,
        )

        def _do_lb_gather(
            src_lb: Any = local_lb,
            dst_lb: Any = gathered_lb_buf,
            ag: Any = all_gather_fn,
        ) -> None:
            res_lb = ag(src_lb.unsqueeze(0), dim=0)
            dst_lb.copy_(res_lb)

        _do_lb_gather()
        if rec is not None:
            rec.add_op(_do_lb_gather)
        lb_in = gathered_lb_buf
        lb_tp = tp_size
    else:
        lb_in = local_lb
        lb_tp = 1

    if use_v4_draft_local_argmax:
        local_am = spec._nemochonk_step_local_argmax[step_s][:, :b_pad]
        step_counts_v4 = spec._nemochonk_step_survivor_counts[step_s][:b_pad]
        rc_la = _record_or_run_c_call(
            lib.cert2_local_argmax_bf12_v4,
            ctypes.c_void_p(sample_hs.data_ptr()),
            ctypes.c_void_p(cert2_w.ub_buf.data_ptr()),
            ctypes.c_void_p(lb_in.data_ptr()),
            lb_tp,
            ctypes.c_void_p(spec.idx_mapping.data_ptr()),
            1,  # int32
            ctypes.c_void_p(cert2_w.greedy_survivor_rows.data_ptr()),
            ctypes.c_void_p(step_counts_v4.data_ptr()),
            ctypes.c_void_p(bf12_w.packed_dense.data_ptr()),
            ctypes.c_void_p(bf12_w.csr_row_ptr.data_ptr()),
            ctypes.c_void_p(bf12_w.csr_col_val.data_ptr()),
            lut0,
            lut1,
            lut2,
            lut3,
            ctypes.c_void_p(local_am.data_ptr()),
            b_pad,
            cert2_w.n,
            n_valid,
            cert2_w.k,
            vocab_start,
            cert2_w.n,
            1,  # is_draft
            1,  # skip_count_init (zeroed in Stage A)
            st,
        )
        if rc_la != 0:
            raise RuntimeError(f"Captured cert2_local_argmax_bf12_v4 failed ({rc_la})")

        if tp_size > 1:
            gathered_am_buf = _packed_step_gather_buf(
                spec,
                name="argmax",
                b_pad=b_pad,
                step_s=step_s,
                tp_size=tp_size,
                cols=b_pad,
                dtype=torch.int64,
                device=local_am.device,
            )

            def _do_am_gather(
                src_am: Any = local_am,
                dst_am: Any = gathered_am_buf,
                ag: Any = all_gather_fn,
            ) -> None:
                dst_am.copy_(ag(src_am, dim=0))

            _do_am_gather()
            if rec is not None:
                rec.add_op(_do_am_gather)
            gathered_am = gathered_am_buf
        else:
            gathered_am = local_am

        rc_ra = _record_or_run_c_call(
            lib.cert2_reduce_rank_argmax_v4,
            ctypes.c_void_p(gathered_am.data_ptr()),
            ctypes.c_void_p(spec.idx_mapping.data_ptr()),
            1,  # int32
            ctypes.c_void_p(sampled_out.data_ptr()),
            ctypes.c_void_p(0),
            tp_size,
            b_pad,
            org_vocab_size,
            1,  # is_draft -> emits 0 on req_idx < 0
            st,
        )
        if rc_ra != 0:
            raise RuntimeError(f"Captured cert2_reduce_rank_argmax_v4 failed ({rc_ra})")
        return sampled_out

    rc_c = _record_or_run_c_call(
        lib.cert2_compact_and_eval_bf12_v3,
        ctypes.c_void_p(sample_hs.data_ptr()),
        ctypes.c_void_p(cert2_w.ub_buf.data_ptr()),
        ctypes.c_void_p(lb_in.data_ptr()),
        lb_tp,
        idx_ptr,
        idx_is_i32,
        ctypes.c_void_p(spec.temperature.data_ptr()),
        ctypes.c_void_p(spec._nemochonk_min_p.data_ptr()),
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
        b_pad,
        cert2_w.n,
        n_valid,
        cert2_w.k,
        vocab_start,
        s_cap,
        max_num_reqs,
        1,  # is_draft
        1,  # skip_packet_init (cleared in Stage A)
        st,
    )
    if rc_c != 0:
        raise RuntimeError(f"Captured cert2_compact_and_eval_bf12_v3 failed ({rc_c})")

    if tp_size > 1:
        gathered_pkt_buf = _packed_step_gather_buf(
            spec,
            name="pkt",
            b_pad=b_pad,
            step_s=step_s,
            tp_size=tp_size,
            cols=pkt_words,
            dtype=torch.int64,
            device=local_pkt.device,
        )

        def _do_pkt_gather(
            src_p: Any = local_pkt,
            dst_p: Any = gathered_pkt_buf,
            ag: Any = all_gather_fn,
        ) -> None:
            res_p = ag(src_p, dim=0)
            dst_p.copy_(res_p)

        _do_pkt_gather()
        if rec is not None:
            rec.add_op(_do_pkt_gather)
        gathered_pkt = gathered_pkt_buf
    else:
        gathered_pkt = local_pkt

    if greedy_fast:
        rc_d = _record_or_run_c_call(
            lib.cert2_packet_argmax_v3,
            ctypes.c_void_p(gathered_pkt.data_ptr()),
            idx_ptr,
            idx_is_i32,
            ctypes.c_void_p(sampled_out.data_ptr()),
            ctypes.c_void_p(0),
            ctypes.c_void_p(0),
            tp_size,
            b_pad,
            org_vocab_size,
            s_cap,
            1,  # is_draft -> emits 0 on req_idx < 0
            st,
        )
        if rc_d != 0:
            raise RuntimeError(f"Captured cert2_packet_argmax_v3 failed ({rc_d})")
        return sampled_out

    scratch = spec._nemochonk_draft_logits_scratch[:b_pad]
    rc_sc = _record_or_run_c_call(
        lib.cert2_scatter_survivors_v3,
        ctypes.c_void_p(gathered_pkt.data_ptr()),
        ctypes.c_void_p(scratch.data_ptr()),
        idx_ptr,
        idx_is_i32,
        tp_size,
        b_pad,
        org_vocab_size,
        s_cap,
        1,  # is_draft -> clamps s_cap & writes 0.0f at col 0 if 0 survivors
        st,
    )
    if rc_sc != 0:
        raise RuntimeError(f"Captured cert2_scatter_survivors_v3 failed ({rc_sc})")

    idx_view = spec.idx_mapping[:b_pad]
    temp_view = spec.temperature
    seeds_view = spec.seeds
    pos_view = spec.sample_src_positions[:b_pad]
    logits_cache = getattr(spec, "draft_logits", None)
    step_col = spec._nemochonk_step_cols[step_s]

    def _do_gumbel_sample(
        gs_fn: Any = gumbel_sample_fn,
        sc_v: Any = scratch,
        im_v: Any = idx_view,
        tm_v: Any = temp_view,
        sd_v: Any = seeds_view,
        ps_v: Any = pos_view,
        lc_v: Any = logits_cache,
        col_v: Any = step_col,
        out_v: Any = sampled_out,
    ) -> None:
        sampled = gs_fn(
            sc_v,
            im_v,
            tm_v,
            sd_v,
            ps_v,
            apply_temperature=True,
            is_drafting=True,
            logits_cache=lc_v,
            logits_cache_col=col_v,
            use_fp64=False,
        )
        out_v.copy_(sampled)

    _do_gumbel_sample()
    if rec is not None:
        rec.add_op(_do_gumbel_sample)

    rc_rs = _record_or_run_c_call(
        lib.cert2_reset_survivors,
        ctypes.c_void_p(gathered_pkt.data_ptr()),
        ctypes.c_void_p(scratch.data_ptr()),
        tp_size,
        b_pad,
        org_vocab_size,
        s_cap,
        st,
    )
    if rc_rs != 0:
        raise RuntimeError(f"Captured cert2_reset_survivors failed ({rc_rs})")
    return sampled_out


def _emit_mtp_advance_step(
    *,
    spec: Any,
    lib: Any,
    kv_desc: _SpecKvGroupDescriptors,
    is_post_prefill: bool,
    sampled_tokens: Any | None,
    src_hidden_states: Any | None,
    src_hs_is_compact: bool,
    src_positions: Any | None,
    step_s: int,
    write_next_step: bool,
    b_pad: int,
    indexer_decode_seq_lens: Any | None,
    indexer_width: int,
    stream_ptr: int,
    write_draft_tokens: bool = True,
    write_next_input_ids: bool = True,
    advance_positions_override: int | None = None,
    use_last_token_indices: bool = True,
) -> None:
    """Emit `cert2_mtp_advance_step` kernel launch on `stream_ptr`."""
    dt_tensor = spec.draft_tokens if write_draft_tokens else None
    dt_stride0 = int(spec.draft_tokens.stride(0)) if dt_tensor is not None else 0
    dt_is_i32 = int(spec.draft_tokens.dtype == torch.int32) if dt_tensor is not None else 0
    next_ids = (
        spec.input_buffers.input_ids
        if (write_next_step and write_next_input_ids)
        else None
    )
    qsl = getattr(spec.input_buffers, "query_start_loc", None)
    seq_lens = getattr(spec.input_buffers, "seq_lens", None)
    step_gpu = getattr(spec, "_nemochonk_current_draft_step_gpu", None)
    adv_pos = (
        int(advance_positions_override)
        if advance_positions_override is not None
        else (1 if bool(getattr(spec, "advance_draft_positions", True)) else 0)
    )
    dec_slots = spec._nemochonk_decode_slot_mappings
    idx_ptr, _idx_is_i32 = _spec_idx_mapping_c_ptr(spec)

    rc = _record_or_run_c_call(
        lib.cert2_mtp_advance_step,
        1 if is_post_prefill else 0,
        ctypes.c_void_p(sampled_tokens.data_ptr())
        if sampled_tokens is not None
        else ctypes.c_void_p(0),
        idx_ptr,
        ctypes.c_void_p(spec.last_token_indices.data_ptr())
        if (
            use_last_token_indices
            and getattr(spec, "last_token_indices", None) is not None
        )
        else ctypes.c_void_p(0),
        ctypes.c_void_p(src_hidden_states.data_ptr())
        if src_hidden_states is not None
        else ctypes.c_void_p(0),
        1 if src_hs_is_compact else 0,
        ctypes.c_void_p(src_positions.data_ptr())
        if src_positions is not None
        else ctypes.c_void_p(0),
        ctypes.c_void_p(dt_tensor.data_ptr())
        if dt_tensor is not None
        else ctypes.c_void_p(0),
        dt_stride0,
        dt_is_i32,
        int(step_s),
        1 if write_next_step else 0,
        ctypes.c_void_p(next_ids.data_ptr())
        if next_ids is not None
        else ctypes.c_void_p(0),
        ctypes.c_void_p(spec.hidden_states.data_ptr())
        if src_hidden_states is not None
        else ctypes.c_void_p(0),
        ctypes.c_void_p(spec.input_buffers.positions.data_ptr()),
        ctypes.c_void_p(spec.sample_src_positions.data_ptr()),
        ctypes.c_void_p(seq_lens.data_ptr())
        if seq_lens is not None
        else ctypes.c_void_p(0),
        ctypes.c_void_p(indexer_decode_seq_lens.data_ptr())
        if indexer_decode_seq_lens is not None
        else ctypes.c_void_p(0),
        int(indexer_width),
        ctypes.c_void_p(qsl.data_ptr()) if qsl is not None else ctypes.c_void_p(0),
        ctypes.c_void_p(step_gpu.data_ptr())
        if step_gpu is not None
        else ctypes.c_void_p(0),
        ctypes.c_void_p(kv_desc.block_table_ptrs.data_ptr()),
        ctypes.c_void_p(kv_desc.block_table_strides.data_ptr()),
        ctypes.c_void_p(kv_desc.num_blocks_gpu.data_ptr()),
        int(kv_desc.num_blocks_stride0),
        ctypes.c_void_p(kv_desc.kernel_block_sizes.data_ptr()),
        ctypes.c_void_p(kv_desc.slot_mapping_enabled.data_ptr()),
        ctypes.c_void_p(kv_desc.slot_mapping_circular.data_ptr()),
        ctypes.c_void_p(dec_slots.data_ptr()),
        int(dec_slots.stride(0)),
        int(b_pad),
        int(spec.hidden_size),
        int(spec.max_model_len),
        int(kv_desc.num_kv_groups),
        adv_pos,
        ctypes.c_void_p(stream_ptr),
    )
    if rc != 0:
        raise RuntimeError(f"cert2_mtp_advance_step failed with error {rc}")


def _capture_single_graph_fn(
    spec: Any,
    dev: Any,
    pool: Any,
    body_fn: Any,
) -> Any:
    """Warm up and capture `body_fn()` into a priority `CUDAGraph` (or `_HostRecordedGraphExec` on CPU)."""
    if getattr(dev, "type", "") != "cuda":
        # Warmup pass + recorded static-pointer graph pass on CPU host simulation:
        body_fn()
        host_g = _HostRecordedGraphExec()
        tok = _ACTIVE_HOST_GRAPH_RECORDER.set(host_g)
        try:
            body_fn()
        finally:
            _ACTIVE_HOST_GRAPH_RECORDER.reset(tok)
        return host_g

    new_cg_fn = None
    prio_fn = None
    graph_capture_cm = None
    with contextlib.suppress(ImportError):
        from vllm.distributed.parallel_state import graph_capture as _gc
        from vllm.v1.worker.gpu.cudagraph_utils import (
            _maybe_instantiate_priority_cudagraph as _prio,
            _new_cudagraph as _ncg,
        )

        graph_capture_cm = _gc
        new_cg_fn = _ncg
        prio_fn = _prio

    def _create_graph() -> Any:
        if callable(new_cg_fn):
            return new_cg_fn()
        try:
            return torch.cuda.CUDAGraph(keep_graph=True)
        except TypeError:
            return torch.cuda.CUDAGraph()

    if callable(graph_capture_cm):
        with graph_capture_cm(device=dev) as gc_ctx:
            cap_stream = getattr(gc_ctx, "stream", None) or torch.cuda.current_stream(dev)
            with torch.cuda.stream(cap_stream):
                body_fn()
            torch.cuda.synchronize(dev)
            g = _create_graph()
            with torch.cuda.graph(g, pool=pool, stream=cap_stream):
                body_fn()
        torch.cuda.synchronize(dev)
    else:
        cap_stream = torch.cuda.Stream(device=dev)
        with torch.cuda.stream(cap_stream):
            body_fn()
        cap_stream.synchronize()
        g = _create_graph()
        with torch.cuda.graph(g, pool=pool, stream=cap_stream):
            body_fn()
        cap_stream.synchronize()

    if callable(prio_fn):
        return prio_fn(g, dev)
    return g


def _collect_decode_capture_shapes(spec: Any) -> set[tuple[int, int]]:
    """Return `(q_prev, b_pad)` FULL uniform-decode shapes from the pinned prefill manager."""
    mgr = getattr(spec, "prefill_cudagraph_manager", None)
    tables = getattr(mgr, "_decode_descs", None)
    if not isinstance(tables, dict):
        return set()
    shapes: set[tuple[int, int]] = set()
    for key, table in tables.items():
        if isinstance(key, tuple) and key:
            q_key = key[0]
        else:
            q_key = key
        if not isinstance(table, (list, tuple)):
            continue
        for desc in table:
            q = getattr(desc, "uniform_token_count", None)
            if q is None:
                q = q_key
            b = getattr(desc, "num_reqs", None)
            if q is None or b is None:
                continue
            try:
                qi, bi = int(q), int(b)
            except (TypeError, ValueError):
                continue
            if qi >= 2 and bi > 0:
                shapes.add((qi, bi))
    return shapes


def _dense_dynamic_sd_schedule(spec: Any) -> list[int] | None:
    """Return the dense batch-size -> K table for dynamic speculative decoding."""
    explicit = getattr(spec, "_nemochonk_dense_sd_schedule", None)
    if isinstance(explicit, (list, tuple)) and explicit:
        return [int(x) for x in explicit]
    vcfg = getattr(spec, "vllm_config", None)
    scfg = getattr(vcfg, "speculative_config", None)
    raw = getattr(scfg, "num_speculative_tokens_per_batch_size", None)
    if not raw:
        return None
    max_r = int(getattr(spec, "max_num_reqs", 0) or 0)
    max_k = int(getattr(spec, "num_speculative_steps", 0) or 0)
    if max_r <= 0 or max_k <= 0:
        return None
    try:
        from vllm.v1.spec_decode.dynamic.utils import (
            build_dynamic_sd_schedule_lookup,
        )

        return [
            int(x)
            for x in build_dynamic_sd_schedule_lookup(raw, max_r, max_k)
        ]
    except Exception:
        return None


def _earned_draft_depth_capture_bounds(max_k: int) -> tuple[int, int] | None:
    """Return `(short, most)` when earned draft depth can lower runtime K."""
    try:
        from .draft_depth import (
            earned_draft_long,
            is_earned_draft_depth_enabled,
            short_block,
        )
    except Exception:
        return None
    if not is_earned_draft_depth_enabled():
        return None
    most = min(max_k, earned_draft_long())
    short = short_block(most)
    if not (0 < short < most):
        return None
    return short, most


def _plan_mega_capture_templates(
    spec: Any,
    full_pf_templates: dict[tuple[int, int], Any],
    max_k: int,
) -> dict[tuple[int, int], tuple[int, ...]] | None:
    """Plan only runtime-reachable `G_mega[(q_prev, b_pad, K)]` captures.

    Pinned `SpeculatorCudaGraphManager` captures uniform decode shapes for every
    query length in the dynamic schedule, even when a query length only applies
    to larger batch sizes.  For a uniform decode batch `q_prev == K + 1`, so
    each reachable shape needs exactly one `K`.  Token-keyed prefill graphs are
    PIECEWISE under `FULL_AND_PIECEWISE`; if a manager ever exposes them as FULL,
    they are excluded here because `G_mega` fuses uniform decode only.

    Returns `None` when the runtime predates the pinned dispatch tables so the
    caller keeps the legacy capture policy.
    """
    shapes = _collect_decode_capture_shapes(spec)
    if not shapes:
        return None
    dense = _dense_dynamic_sd_schedule(spec)
    earned_bounds = _earned_draft_depth_capture_bounds(max_k)
    mgr = getattr(spec, "prefill_cudagraph_manager", None)
    tables = getattr(mgr, "_decode_descs", None)
    plan: dict[tuple[int, int], tuple[int, ...]] = {}
    for key in full_pf_templates:
        q_prev, b_pad = key
        if key not in shapes:
            continue
        k_steps = q_prev - 1
        if k_steps < 2 or k_steps > max_k:
            continue
        if dense is not None and isinstance(tables, dict):
            reachable = False
            earned_reachable = False
            for table_key, table in tables.items():
                if isinstance(table_key, tuple) and table_key:
                    table_q = int(table_key[0])
                else:
                    try:
                        table_q = int(table_key)
                    except (TypeError, ValueError):
                        continue
                if table_q != q_prev:
                    continue
                if not isinstance(table, (list, tuple)):
                    continue
                upper = min(len(table) - 1, len(dense) - 1)
                for n in range(1, upper + 1):
                    desc = table[n]
                    if int(getattr(desc, "num_reqs", 0) or 0) != b_pad:
                        continue
                    dense_k = int(dense[n])
                    if dense_k == k_steps:
                        reachable = True
                        break
                    if (
                        earned_bounds is not None
                        and k_steps in earned_bounds
                        and dense_k >= k_steps
                    ):
                        # Earned draft depth may choose the shorter/longer
                        # depth for this batch before the dynamic cap.
                        earned_reachable = True
                if reachable:
                    break
            if not reachable and not earned_reachable:
                continue
        plan[key] = (k_steps,)
    return plan


def _capture_fused_mtp_multistep_graphs(spec: Any) -> bool:
    """Capture Frontier 11A `G_mega[(q_prev, B_pad, K, greedy_fast)]` and `G_dec[(B_pad, K, greedy_fast)]`."""
    spec._nemochonk_mega_graphs = {}
    spec._nemochonk_dec_graphs = {}
    spec._nemochonk_dec_meta_by_bpad = {}
    spec._nemochonk_fused_multistep_active = False

    if not is_fused_mtp_multistep_graph_enabled() or torch is None:
        return False
    max_k = int(getattr(spec, "num_speculative_steps", 0) or 0)
    max_r = int(getattr(spec, "max_num_reqs", 0) or 0)
    h_sz = int(getattr(spec, "hidden_size", 0) or 0)
    dev = getattr(spec, "device", None)
    if max_k < 2 or max_r <= 0 or h_sz <= 0 or dev is None:
        return False
    if (
        getattr(spec, "pcp_manager", None) is not None
        or getattr(spec, "acceptance_estimator", None) is not None
        or getattr(spec, "draft_watermarker", None) is not None
        or bool(getattr(spec, "use_fp64_gumbel", False))
    ):
        return False

    lib = load_cert2_lib()
    if (
        lib is None
        or not hasattr(lib, "cert2_quant_act_and_screen_v3")
        or not hasattr(lib, "cert2_mtp_advance_step")
    ):
        return False

    lm_head, logits_proc = _resolve_spec_lm_head_and_logits_proc(spec)
    if lm_head is None or logits_proc is None:
        return False
    allow_cpu = bool(getattr(lm_head, "_cert2_allow_cpu_host_lib", False))
    if getattr(dev, "type", "") != "cuda" and not allow_cpu:
        return False

    kv_desc = _extract_spec_kv_group_descriptors(spec, dev)
    if kv_desc is None:
        return False

    pf_templates: dict[tuple[int, int], tuple[Any, Any, Any, Any]] = getattr(
        spec, "_nemochonk_captured_prefill_templates", {}
    )
    dec_templates: dict[int, tuple[Any, Any]] = getattr(
        spec, "_nemochonk_captured_decode_templates", {}
    )
    # `G_mega` is only replayed from a FULL prefill descriptor; ignore PIECEWISE
    # prefill captures (and the old `_generate_draft` hook is gone in pinned vLLM).
    full_pf_templates = {
        key: value for key, value in pf_templates.items() if _prefill_template_is_full(value)
    }
    dec_templates = _discover_full_decode_templates(spec)
    if not pf_templates and not dec_templates:
        return False
    mega_plan = _plan_mega_capture_templates(spec, full_pf_templates, max_k)
    if mega_plan is None:
        mega_pf_templates = full_pf_templates
    else:
        mega_pf_templates = {
            key: full_pf_templates[key] for key in mega_plan if key in full_pf_templates
        }

    all_gather_fn = getattr(lm_head, "_cert2_all_gather_fn", None)
    if all_gather_fn is None:
        with contextlib.suppress(ImportError):
            from vllm.distributed import (
                tensor_model_parallel_all_gather as all_gather_fn,
            )
    tp_size = int(getattr(lm_head, "tp_size", 1) or 1)
    if tp_size > 1 and not callable(all_gather_fn):
        return False

    gumbel_sample_fn = _resolve_gumbel_sample_fn(spec)
    has_draft_logits = getattr(spec, "draft_logits", None) is not None
    if has_draft_logits and not callable(gumbel_sample_fn):
        # Greedy-only fallback if gumbel_sample is unavailable in a minimal test environment:
        can_capture_prob = False
    else:
        can_capture_prob = has_draft_logits or callable(gumbel_sample_fn)

    cert2_w: Cert2PackedHead = lm_head._cert2_packed_head
    org_vocab_size = int(logits_proc.org_vocab_size)
    capture_g_dec = not bool(
        getattr(spec, "_nemochonk_cg_decode_captures_sample", False)
    )
    all_bpads = sorted(
        {b for (_, b) in mega_pf_templates}
        | (set(dec_templates.keys()) if capture_g_dec else set())
    )
    if not all_bpads or max(all_bpads) > cert2_max_rows():
        return False
    if mega_plan is not None:
        pairs = sorted(
            (q, b, k)
            for (q, b), ks in mega_plan.items()
            for k in ks
            if (q, b) in full_pf_templates
        )
        logger.info(
            "[cert2_lmhead] G_mega capture plan: %d/%d FULL prefill shapes, "
            "%d (q_prev,b_pad,K) pairs reachable on this schedule: %s",
            len({(q, b) for q, b, _ in pairs}),
            len(full_pf_templates),
            len(pairs),
            pairs,
        )

    max_bpad = max(all_bpads)
    max_scap = max(cert2_effective_survivor_cap(b, tp_size) for b in all_bpads)
    cert2_w.ensure_workspace(max_bpad, max_scap, dev)
    cert2_w.ensure_wmeta4(dev, lib=lib)
    if hasattr(lib, "cert2_local_argmax_bf12_v4"):
        cert2_w.ensure_greedy_local_argmax_workspace(max_bpad, tp_size, dev)
    max_pkt_words = max(
        1 + b + b * cert2_effective_survivor_cap(b, tp_size) for b in all_bpads
    )

    spec._nemochonk_min_p = torch.zeros((max_r,), dtype=torch.float32, device=dev)
    spec._nemochonk_step_cols = [
        torch.tensor(s, dtype=torch.int32, device=dev) for s in range(max_k)
    ]
    cur_step_attr = getattr(spec, "current_draft_step", None)
    if (
        isinstance(cur_step_attr, torch.Tensor)
        and cur_step_attr.device == dev
        and cur_step_attr.dtype == torch.int64
        and cur_step_attr.numel() >= 1
    ):
        spec._nemochonk_current_draft_step_gpu = cur_step_attr.view(-1)[:1]
    else:
        spec._nemochonk_current_draft_step_gpu = torch.zeros(
            (1,), dtype=torch.int64, device=dev
        )
    spec._nemochonk_decode_slot_mappings = torch.full(
        (kv_desc.num_kv_groups, max_r), -1, dtype=torch.int64, device=dev
    )
    spec._nemochonk_saved_base_pos = torch.zeros(
        (max_r,), dtype=torch.int64, device=dev
    )
    # Persistent int32 mirror for the CERT=2 kernels: real vLLM `idx_mapping` is int64.
    _ensure_spec_idx_mapping_i32(spec, rows=max_r)
    if can_capture_prob:
        spec._nemochonk_draft_logits_scratch = torch.full(
            (max_bpad, org_vocab_size),
            -float("inf"),
            dtype=torch.float32,
            device=dev,
        )
    else:
        spec._nemochonk_draft_logits_scratch = None

    spec._nemochonk_step_local_lb = [
        torch.empty((max_bpad,), dtype=torch.float32, device=dev)
        for _ in range(max_k)
    ]
    spec._nemochonk_step_gathered_lb = [
        torch.empty((tp_size, max_bpad), dtype=torch.float32, device=dev)
        for _ in range(max_k)
    ]
    spec._nemochonk_step_local_pkt = [
        torch.empty((1, max_pkt_words), dtype=torch.int64, device=dev)
        for _ in range(max_k)
    ]
    spec._nemochonk_step_gathered_pkt = [
        torch.empty((tp_size, max_pkt_words), dtype=torch.int64, device=dev)
        for _ in range(max_k)
    ]
    spec._nemochonk_step_sampled_tok = [
        torch.zeros((max_bpad,), dtype=torch.int64, device=dev)
        for _ in range(max_k)
    ]
    spec._nemochonk_step_local_argmax = [
        torch.empty((1, max_bpad), dtype=torch.int64, device=dev)
        for _ in range(max_k)
    ]
    spec._nemochonk_step_gathered_argmax = [
        torch.empty((tp_size, max_bpad), dtype=torch.int64, device=dev)
        for _ in range(max_k)
    ]
    spec._nemochonk_step_survivor_counts = [
        torch.zeros((max_bpad,), dtype=torch.int32, device=dev)
        for _ in range(max_k)
    ]
    spec._nemochonk_kv_group_desc = kv_desc

    # Build step-1 decode metadata per `b_pad` bound to `_nemochonk_decode_slot_mappings`:
    for b_pad in all_bpads:
        built = _build_decode_step1_metadata_on_dedicated_slots(spec, b_pad)
        if built is None:
            return False
        spec._nemochonk_dec_meta_by_bpad[b_pad] = built

    pool = getattr(getattr(spec, "decode_cudagraph_manager", None), "pool", None)
    if pool is None and getattr(dev, "type", "") == "cuda":
        with contextlib.suppress(Exception):
            from vllm.platforms import current_platform

            pool = current_platform.get_global_graph_pool()

    def _k_values_for_bpad(b_pad: int) -> tuple[int, ...]:
        # Low-concurrency (`b_pad <= 4`) supports full dynamic `2 .. max_k` (`DraftDepth` `2 -> 3`);
        # high-concurrency (`b_pad > 4`) under `[[1, 2, 3], [3, 64, 2]]` runs `K = 2` (or `max_k` if `max_k == 2`).
        if b_pad <= 4:
            return tuple(range(2, max_k + 1))
        return (2,) if max_k >= 2 else ()

    def _greedy_modes_for_bpad(b_pad: int) -> tuple[bool, ...]:
        modes: list[bool] = []
        if can_capture_prob and has_draft_logits:
            modes.append(False)
            if b_pad <= 4:
                modes.append(True)
        else:
            modes.append(True)
        return tuple(modes)

    def _mega_k_values(q_prev: int, b_pad: int) -> tuple[int, ...]:
        if mega_plan is not None:
            return mega_plan.get((q_prev, b_pad), ())
        return _k_values_for_bpad(b_pad)

    def _prime_dummy_state(b_pad: int, q_prev: int) -> None:
        spec.idx_mapping.fill_(-1)
        spec.idx_mapping[:b_pad].zero_()
        _prime_spec_idx_mapping_i32(spec)
        if getattr(spec, "last_token_indices", None) is not None:
            spec.last_token_indices[:b_pad].copy_(
                torch.arange(1, b_pad + 1, dtype=torch.int64, device=dev) * q_prev - 1
            )
        spec.input_buffers.positions[: b_pad * q_prev].zero_()
        if getattr(spec.input_buffers, "seq_lens", None) is not None:
            spec.input_buffers.seq_lens[:b_pad].fill_(max(1, q_prev))
        if getattr(spec.input_buffers, "input_ids", None) is not None:
            spec.input_buffers.input_ids[: b_pad * q_prev].zero_()
        if getattr(spec.input_buffers, "query_start_loc", None) is not None:
            spec.input_buffers.query_start_loc[: b_pad + 1].copy_(
                torch.arange(
                    0,
                    (b_pad + 1) * q_prev,
                    q_prev,
                    dtype=torch.int32,
                    device=dev,
                )
            )
        spec.sample_src_positions[:b_pad].fill_(1)
        spec.temperature.fill_(1.0)
        spec._nemochonk_min_p.fill_(0.1)
        spec._nemochonk_decode_slot_mappings.fill_(-1)

    spec._nemochonk_in_fused_multistep_capture = True
    try:
        # 1. Capture `G_mega[(q_prev, b_pad, k_steps, greedy_fast)]`:
        for (q_prev, b_pad), (attn_meta_0, slots_0, dp_0, cg_mode_0) in sorted(
            mega_pf_templates.items()
        ):
            if b_pad not in spec._nemochonk_dec_meta_by_bpad:
                continue
            attn_meta_dec, slots_dec, idx_sl_dec, idx_w_dec = (
                spec._nemochonk_dec_meta_by_bpad[b_pad]
            )
            dp_dec, cg_mode_dec = dec_templates.get(b_pad, (None, cg_mode_0))
            s_cap = cert2_effective_survivor_cap(b_pad, tp_size)

            for k_steps in _mega_k_values(q_prev, b_pad):
                for greedy_fast in _greedy_modes_for_bpad(b_pad):
                    _prime_dummy_state(b_pad, q_prev)

                    def _mega_body(
                        _qp: int = q_prev,
                        _bp: int = b_pad,
                        _ks: int = k_steps,
                        _gf: bool = greedy_fast,
                        _sc: int = s_cap,
                        _am0: Any = attn_meta_0,
                        _sl0: Any = slots_0,
                        _dp0: Any = dp_0,
                        _cm0: Any = cg_mode_0,
                        _amd: Any = attn_meta_dec,
                        _sld: Any = slots_dec,
                        _dpd: Any = dp_dec,
                        _cmd: Any = cg_mode_dec,
                        _isl: Any = idx_sl_dec,
                        _iw: int = idx_w_dec,
                    ) -> None:
                        st_id = (
                            int(torch.cuda.current_stream(dev).cuda_stream)
                            if getattr(dev, "type", "") == "cuda"
                            else 0
                        )
                        n_tok0 = _bp * _qp
                        if _cm0 is None:
                            last_hs0, hs0 = spec._run_model(
                                n_tok0, _am0, _sl0, num_tokens_across_dp=_dp0
                            )
                        else:
                            last_hs0, hs0 = spec._run_model(
                                n_tok0,
                                _am0,
                                _sl0,
                                num_tokens_across_dp=_dp0,
                                cudagraph_runtime_mode=_cm0,
                            )
                        sample_hs0 = spec._nemochonk_sample_hs[:_bp]
                        idx_ptr_ex, _idx_i32_ex = _spec_idx_mapping_c_ptr(spec)
                        rc_ex = _record_or_run_c_call(
                            lib.cert2_extract_step0_sample_inputs,
                            ctypes.c_void_p(last_hs0.data_ptr()),
                            idx_ptr_ex,
                            ctypes.c_void_p(spec.last_token_indices.data_ptr()),
                            ctypes.c_void_p(spec.input_buffers.positions.data_ptr()),
                            ctypes.c_void_p(sample_hs0.data_ptr()),
                            ctypes.c_void_p(spec.sample_src_positions.data_ptr()),
                            ctypes.c_void_p(spec._nemochonk_saved_base_pos.data_ptr()),
                            _bp,
                            h_sz,
                            ctypes.c_void_p(st_id),
                        )
                        if rc_ex != 0:
                            raise RuntimeError(
                                f"cert2_extract_step0_sample_inputs failed ({rc_ex})"
                            )
                        tok0 = _emit_captured_cert2_draft_sample_step(
                            spec=spec,
                            lib=lib,
                            lm_head=lm_head,
                            logits_proc=logits_proc,
                            sample_hs=sample_hs0,
                            step_s=0,
                            b_pad=_bp,
                            s_cap=_sc,
                            greedy_fast=_gf,
                            gumbel_sample_fn=gumbel_sample_fn,
                            all_gather_fn=all_gather_fn,
                            stream_ptr=st_id,
                        )
                        same_hs0 = last_hs0 is hs0
                        _emit_mtp_advance_step(
                            spec=spec,
                            lib=lib,
                            kv_desc=kv_desc,
                            is_post_prefill=True,
                            sampled_tokens=tok0,
                            src_hidden_states=sample_hs0 if same_hs0 else hs0,
                            src_hs_is_compact=same_hs0,
                            src_positions=spec._nemochonk_saved_base_pos,
                            step_s=0,
                            write_next_step=(_ks > 1),
                            b_pad=_bp,
                            indexer_decode_seq_lens=_isl,
                            indexer_width=_iw,
                            stream_ptr=st_id,
                        )

                        for s_idx in range(1, _ks):
                            spec._prepare_eplb_forward(_bp)
                            if _cmd is None:
                                last_hs_s, hs_s = spec._run_model(
                                    _bp, _amd, _sld, _dpd
                                )
                            else:
                                last_hs_s, hs_s = spec._run_model(
                                    _bp, _amd, _sld, _dpd, _cmd
                                )
                            tok_s = _emit_captured_cert2_draft_sample_step(
                                spec=spec,
                                lib=lib,
                                lm_head=lm_head,
                                logits_proc=logits_proc,
                                sample_hs=last_hs_s[:_bp],
                                step_s=s_idx,
                                b_pad=_bp,
                                s_cap=_sc,
                                greedy_fast=_gf,
                                gumbel_sample_fn=gumbel_sample_fn,
                                all_gather_fn=all_gather_fn,
                                stream_ptr=st_id,
                            )
                            _emit_mtp_advance_step(
                                spec=spec,
                                lib=lib,
                                kv_desc=kv_desc,
                                is_post_prefill=False,
                                sampled_tokens=tok_s,
                                src_hidden_states=hs_s,
                                src_hs_is_compact=True,
                                src_positions=None,
                                step_s=s_idx,
                                write_next_step=((s_idx + 1) < _ks),
                                b_pad=_bp,
                                indexer_decode_seq_lens=_isl,
                                indexer_width=_iw,
                                stream_ptr=st_id,
                            )

                    spec._nemochonk_mega_graphs[(q_prev, b_pad, k_steps, greedy_fast)] = (
                        _capture_single_graph_fn(spec, dev, pool, _mega_body)
                    )

        # 2. Capture Ragged-Prefill Tail Graphs `G_dec[(b_pad, k_steps, greedy_fast)]`:
        # Pinned vLLM captures `_fused_multi_step_decode`/`_decode` (sample + update
        # included) in its decode graphs, so reusing those is already correct and
        # G_dec is only needed for the older backbone-only `_generate_draft` path.
        for b_pad, (dp_dec, cg_mode_dec) in sorted(
            dec_templates.items() if capture_g_dec else ()
        ):
            if b_pad not in spec._nemochonk_dec_meta_by_bpad:
                continue
            attn_meta_dec, slots_dec, idx_sl_dec, idx_w_dec = (
                spec._nemochonk_dec_meta_by_bpad[b_pad]
            )
            s_cap = cert2_effective_survivor_cap(b_pad, tp_size)

            for k_steps in _k_values_for_bpad(b_pad):
                for greedy_fast in _greedy_modes_for_bpad(b_pad):
                    _prime_dummy_state(b_pad, 1)

                    def _dec_body(
                        _bp: int = b_pad,
                        _ks: int = k_steps,
                        _gf: bool = greedy_fast,
                        _sc: int = s_cap,
                        _amd: Any = attn_meta_dec,
                        _sld: Any = slots_dec,
                        _dpd: Any = dp_dec,
                        _cmd: Any = cg_mode_dec,
                        _isl: Any = idx_sl_dec,
                        _iw: int = idx_w_dec,
                    ) -> None:
                        st_id = (
                            int(torch.cuda.current_stream(dev).cuda_stream)
                            if getattr(dev, "type", "") == "cuda"
                            else 0
                        )
                        for s_idx in range(1, _ks):
                            spec._prepare_eplb_forward(_bp)
                            if _cmd is None:
                                last_hs_s, hs_s = spec._run_model(
                                    _bp, _amd, _sld, _dpd
                                )
                            else:
                                last_hs_s, hs_s = spec._run_model(
                                    _bp, _amd, _sld, _dpd, _cmd
                                )
                            tok_s = _emit_captured_cert2_draft_sample_step(
                                spec=spec,
                                lib=lib,
                                lm_head=lm_head,
                                logits_proc=logits_proc,
                                sample_hs=last_hs_s[:_bp],
                                step_s=s_idx,
                                b_pad=_bp,
                                s_cap=_sc,
                                greedy_fast=_gf,
                                gumbel_sample_fn=gumbel_sample_fn,
                                all_gather_fn=all_gather_fn,
                                stream_ptr=st_id,
                            )
                            _emit_mtp_advance_step(
                                spec=spec,
                                lib=lib,
                                kv_desc=kv_desc,
                                is_post_prefill=False,
                                sampled_tokens=tok_s,
                                src_hidden_states=hs_s,
                                src_hs_is_compact=True,
                                src_positions=None,
                                step_s=s_idx,
                                write_next_step=((s_idx + 1) < _ks),
                                b_pad=_bp,
                                indexer_decode_seq_lens=_isl,
                                indexer_width=_iw,
                                stream_ptr=st_id,
                            )

                    spec._nemochonk_dec_graphs[(b_pad, k_steps, greedy_fast)] = (
                        _capture_single_graph_fn(spec, dev, pool, _dec_body)
                    )
    finally:
        spec._nemochonk_in_fused_multistep_capture = False
        spec.draft_tokens.zero_()
        spec.idx_mapping.fill_(-1)
        _prime_spec_idx_mapping_i32(spec)
        if getattr(spec, "last_token_indices", None) is not None:
            spec.last_token_indices.zero_()
        spec.temperature.zero_()
        spec._nemochonk_min_p.zero_()
        if spec._nemochonk_draft_logits_scratch is not None:
            spec._nemochonk_draft_logits_scratch.fill_(-float("inf"))
        if getattr(spec, "draft_logits", None) is not None:
            spec.draft_logits.zero_()

    spec._nemochonk_fused_multistep_active = bool(
        spec._nemochonk_mega_graphs or spec._nemochonk_dec_graphs
    )
    if spec._nemochonk_fused_multistep_active:
        try:
            from .mtp_storage_manifest import maybe_record_storage_manifest

            maybe_record_storage_manifest(spec, "after_gmega_capture")
        except Exception:
            # Debug-only instrumentation must never break graph capture.
            pass
    return spec._nemochonk_fused_multistep_active


def _lookup_mega_graph(
    spec: Any,
    q_prev: int,
    b_pad: int,
    target_k: int,
    all_greedy: bool,
) -> Any | None:
    mega_map = getattr(spec, "_nemochonk_mega_graphs", None)
    if not mega_map:
        return None
    if all_greedy:
        g = mega_map.get((q_prev, b_pad, target_k, True))
        if g is not None:
            return g
    return mega_map.get((q_prev, b_pad, target_k, False))


def _lookup_dec_graph(
    spec: Any,
    b_pad: int,
    target_k: int,
    all_greedy: bool,
) -> Any | None:
    dec_map = getattr(spec, "_nemochonk_dec_graphs", None)
    if not dec_map:
        return None
    if all_greedy:
        g = dec_map.get((b_pad, target_k, True))
        if g is not None:
            return g
    return dec_map.get((b_pad, target_k, False))


def _cg_mode_is_full(mode: Any) -> bool:
    if mode is None:
        return True
    if getattr(mode, "name", None) == "FULL":
        return True
    return "FULL" in str(mode)


def _prefill_template_is_full(template: Any) -> bool:
    try:
        return _cg_mode_is_full(template[3])
    except Exception:
        return True


def _discover_full_decode_templates(spec: Any) -> dict[int, tuple[Any, Any]]:
    """Record FULL decode `(b_pad -> (dp_tokens, cg_mode))` shapes from the real graph manager.

    Pinned vLLM removed the older `_generate_draft` capture hook, so the candidate's
    original `wrapped_generate_draft` never populated `_nemochonk_captured_decode_templates`.
    `CudaGraphManager._capture_descs` still exposes the captured descriptors after
    `capture()`; derive the exact FULL request-count set used by runtime dispatch.
    """
    templates = getattr(spec, "_nemochonk_captured_decode_templates", None)
    if not isinstance(templates, dict):
        templates = {}
        spec._nemochonk_captured_decode_templates = templates
    max_r = int(getattr(spec, "max_num_reqs", 0) or 0)
    mgr = getattr(spec, "decode_cudagraph_manager", None)
    descs_by_mode = getattr(mgr, "_capture_descs", None)
    if not isinstance(descs_by_mode, dict):
        return templates
    for mode, descs in descs_by_mode.items():
        if not _cg_mode_is_full(mode):
            continue
        for desc in descs or []:
            cg_mode = getattr(desc, "cg_mode", mode)
            if not _cg_mode_is_full(cg_mode):
                continue
            n_tok = int(getattr(desc, "num_tokens", 0) or 0)
            try:
                b_pad = int(desc.dummy_num_reqs(max_r))
            except Exception:
                b_pad = int(
                    getattr(desc, "num_reqs", 0)
                    or (min(n_tok, max_r) if max_r > 0 else n_tok)
                )
            # Uniform draft decode dispatches one query token per request, so
            # `num_tokens == padded request count`; skip any non-uniform shape.
            if b_pad <= 0 or b_pad > max_r or n_tok != b_pad:
                continue
            uniform_q = getattr(desc, "uniform_token_count", "absent")
            if uniform_q is not None and int(uniform_q) != 1:
                continue
            templates.setdefault(b_pad, (None, cg_mode))
    return templates


def _adjust_spec_draft_seq_lens_for_mega(spec: Any, b_pad: int) -> None:
    """Mirror upstream `_prepare_decode_inputs`: `seq_lens = target_seq_len - num_rejected`.

    `G_mega` starts from the draft-prefill state captured inside the prefill graph
    and then advances step 0 itself.  Pinned `prepare_prefill_inputs` copies raw
    target `seq_lens`, while upstream `_prepare_decode_inputs_kernel` subtracts the
    rejected draft tokens before the first decode step.  Without this correction the
    draft KV length is too long by cumulative rejections and later draft steps read
    rejected/stale KV positions (even on row 0).
    """
    if torch is None or b_pad <= 0:
        return
    buffers = getattr(spec, "input_buffers", None)
    seq_dst = getattr(buffers, "seq_lens", None)
    if not isinstance(seq_dst, torch.Tensor):
        return
    target_seq = getattr(spec, "_nemochonk_active_target_seq_lens", None)
    num_rejected = getattr(spec, "_nemochonk_active_num_rejected", None)
    if target_seq is None or num_rejected is None:
        return
    target_t = target_seq if isinstance(target_seq, torch.Tensor) else torch.as_tensor(target_seq)
    rejected_t = num_rejected if isinstance(num_rejected, torch.Tensor) else torch.as_tensor(num_rejected)
    target_flat = target_t.reshape(-1)
    rejected_flat = rejected_t.reshape(-1)
    n = min(b_pad, int(seq_dst.shape[0]), int(target_flat.shape[0]), int(rejected_flat.shape[0]))
    if n <= 0:
        return
    if target_flat.device == rejected_flat.device == seq_dst.device:
        # Write the subtraction directly into the persistent destination; no
        # per-step temporary allocation or second copy kernel.
        torch.sub(target_flat[:n], rejected_flat[:n], out=seq_dst[:n])
    else:
        seq_dst[:n].copy_(
            (target_flat[:n] - rejected_flat[:n]).to(
                dtype=seq_dst.dtype, device=seq_dst.device
            )
        )
    if n < min(b_pad, int(seq_dst.shape[0])):
        seq_dst[n:b_pad].zero_()


def _validate_mega_replay_prerequisites(spec: Any, b_pad: int) -> None:
    """Validate mutation inputs before touching live state.

    Raising here is safe for the ordinary upstream prefill fallback because no
    draft state has been modified yet.  Failures after this preflight pass are
    treated as fatal for the step: the validated tensors may already be partly
    updated, so silently re-running upstream would consume inconsistent state.
    """
    buffers = getattr(spec, "input_buffers", None)
    seq_dst = getattr(buffers, "seq_lens", None)
    if torch is None or not isinstance(seq_dst, torch.Tensor):
        raise ValueError("draft input_buffers.seq_lens is not a tensor")
    if int(seq_dst.shape[0]) < b_pad:
        raise ValueError("draft seq_lens has fewer rows than the padded batch")
    target = getattr(spec, "_nemochonk_active_target_seq_lens", None)
    rejected = getattr(spec, "_nemochonk_active_num_rejected", None)
    if not isinstance(target, torch.Tensor) or not isinstance(rejected, torch.Tensor):
        raise ValueError("live target seq_lens/num_rejected were not captured")
    if int(target.reshape(-1).shape[0]) < b_pad:
        raise ValueError("target seq_lens has fewer rows than the padded batch")
    if int(rejected.reshape(-1).shape[0]) < b_pad:
        raise ValueError("num_rejected has fewer rows than the padded batch")
    entry = getattr(spec, "_nemochonk_dec_meta_by_bpad", {}).get(b_pad)
    if not entry or not isinstance(entry[0], dict):
        raise ValueError("draft decode metadata is unavailable for this batch")


def _replay_arange_like(spec: Any, template: Any, rows: int) -> Any:
    """Persistent `0..rows-1` helper matching `template`'s device/dtype.

    The replay wrapper restores builder-owned metadata before every proposal.
    Allocating a fresh arange per field per step costs host time and allocator
    churn at c1, where a proposal is only a few milliseconds.
    """
    cache = getattr(spec, "_nemochonk_replay_aranges", None)
    if not isinstance(cache, dict):
        cache = {}
        spec._nemochonk_replay_aranges = cache
    key = (template.device, template.dtype)
    buf = cache.get(key)
    if buf is None or int(buf.numel()) < rows:
        size = max(rows, int(getattr(spec, "max_num_reqs", 0) or 0))
        buf = torch.arange(size, dtype=template.dtype, device=template.device)
        cache[key] = buf
    return buf[:rows]


def _refresh_spec_draft_metadata_for_replay(spec: Any, b_pad: int) -> None:
    """Refresh builder-owned draft metadata fields before replaying a prebuilt graph.

    `_nemochonk_dec_meta_by_bpad` builds draft metadata once per padded batch size.
    Several fields (`token_to_req`, `decode.block_table`, `zero-copy indices`) are
    views into builder scratch buffers shared by every eager build, including the
    target model's builds that run between draft proposals.  Upstream PR #77292
    refreshes these in `update_draft_decode_metadata` on every draft step; the
    fused graph bypasses that hook, so restore them here before each replay.
    """
    if torch is None or b_pad <= 0:
        return
    entry = getattr(spec, "_nemochonk_dec_meta_by_bpad", {}).get(b_pad)
    if not entry:
        return
    attn_meta = entry[0]
    if not isinstance(attn_meta, dict):
        return

    def _arange_like(tensor: Any, rows: int) -> Any:
        return _replay_arange_like(spec, tensor, rows)

    # `build_attn_metadata` maps every layer name in an attention group to the
    # same shared metadata object.  NemoChonk has 92 layers but only a few
    # attention groups; refreshing once per object avoids dozens of duplicate
    # copies/fills on every c1 decode step.  Cache the deduplicated tuple so the
    # hot path does not walk all 92 aliases on every proposal.
    refresh_cache = getattr(spec, "_nemochonk_refresh_meta_cache", None)
    if not isinstance(refresh_cache, dict):
        refresh_cache = {}
        spec._nemochonk_refresh_meta_cache = refresh_cache
    cache_key = (b_pad, id(attn_meta))
    cache_entry = refresh_cache.get(cache_key)
    unique_meta = (
        cache_entry[1]
        if cache_entry is not None and cache_entry[0] is attn_meta
        else None
    )
    if unique_meta is None:
        seen_metadata: set[int] = set()
        unique_meta = []
        for meta in attn_meta.values():
            meta_id = id(meta)
            if meta_id in seen_metadata:
                continue
            seen_metadata.add(meta_id)
            unique_meta.append(meta)
        # Retain the source dict with the tuple so its id cannot be recycled for
        # a different metadata map and hit a stale cache entry.
        unique_meta = tuple(unique_meta)
        refresh_cache[cache_key] = (attn_meta, unique_meta)
    for meta in unique_meta:
        ttr = getattr(meta, "token_to_req", None)
        if isinstance(ttr, torch.Tensor) and int(ttr.numel()) >= b_pad:
            ttr[:b_pad].copy_(_arange_like(ttr, b_pad))
        decode = getattr(meta, "decode", None)
        if decode is None:
            continue
        meta_bt = getattr(meta, "block_table", None)
        dec_bt = getattr(decode, "block_table", None)
        if isinstance(meta_bt, torch.Tensor) and isinstance(dec_bt, torch.Tensor):
            if int(meta_bt.data_ptr()) != int(dec_bt.data_ptr()):
                rows_bt = min(b_pad, int(meta_bt.shape[0]), int(dec_bt.shape[0]))
                if rows_bt > 0:
                    src_bt = meta_bt[:rows_bt]
                    if (
                        src_bt.device != dec_bt.device
                        or src_bt.dtype != dec_bt.dtype
                    ):
                        src_bt = src_bt.to(device=dec_bt.device, dtype=dec_bt.dtype)
                    dec_bt[:rows_bt].copy_(src_bt)
        indices = getattr(decode, "indices", None)
        if isinstance(indices, torch.Tensor) and int(indices.numel()) >= b_pad:
            indices[:b_pad].copy_(_arange_like(indices, b_pad))
        per_req = getattr(decode, "per_req_decode_lens", None)
        if isinstance(per_req, torch.Tensor):
            per_req.fill_(1)
        decode_lens = getattr(decode, "decode_lens", None)
        if isinstance(decode_lens, torch.Tensor):
            decode_lens.fill_(1)


def _install_speculator_cg_replay_wrappers(spec: Any, ar_mod: Any) -> None:
    """Attach Frontier 11A `G_mega` replay + eager fallback `CERT=2` `sample_draft` hooks to `SpeculatorCudaGraphManager`."""
    pf_mgr = getattr(spec, "prefill_cudagraph_manager", None)
    if pf_mgr is not None and hasattr(pf_mgr, "run_fullgraph") and not getattr(
        pf_mgr.run_fullgraph, "_spark_nemochonk_shared_cert2_cg", False
    ):
        orig_pf_run = pf_mgr.run_fullgraph

        def wrapped_pf_run_fullgraph(desc: Any, *a: Any, **kw: Any) -> Any:
            if (
                not a
                and not kw
                and not getattr(spec, "_nemochonk_in_cg_capture", False)
                and not getattr(spec, "_nemochonk_in_fused_multistep_capture", False)
                and bool(getattr(spec, "_nemochonk_active_cert2_eligible", False))
                and is_fused_mtp_multistep_graph_enabled()
            ):
                # Pinned token-keyed prefill descriptors leave `uniform_token_count`
                # unset.  Such batches can have `num_tokens % num_reqs == 0` by
                # coincidence while carrying unequal per-request queries, which the
                # uniform `G_mega` kernel cannot represent.
                if (
                    hasattr(desc, "uniform_token_count")
                    and getattr(desc, "uniform_token_count") is None
                ):
                    return orig_pf_run(desc, *a, **kw)
                b_pad = int(getattr(desc, "num_reqs", 0) or 0)
                n_tok = int(getattr(desc, "num_tokens", 0) or 0)
                target_k = int(getattr(spec, "_nemochonk_active_target_k", 0) or 0)
                if b_pad > 0 and n_tok > 0 and (n_tok % b_pad) == 0 and target_k >= 2:
                    q_prev = n_tok // b_pad
                    mega_g = _lookup_mega_graph(
                        spec,
                        q_prev,
                        b_pad,
                        target_k,
                        bool(getattr(spec, "_nemochonk_draft_all_greedy", False)),
                    )
                    if mega_g is not None:
                        preflight_ok = False
                        try:
                            if not callable(getattr(mega_g, "replay", None)):
                                raise ValueError("captured G_mega graph has no replay method")
                            # Read-only validation first: a preflight failure must
                            # leave every tensor (including the int32 mirror) pristine
                            # for the ordinary upstream fallback.
                            _validate_mega_replay_prerequisites(spec, b_pad)
                            preflight_ok = True
                        except Exception as exc:
                            logger.warning(
                                "[cert2_lmhead] G_mega[(%d,%d,%d)] preflight failed (%s); falling back to 1-step graph.",
                                q_prev,
                                b_pad,
                                target_k,
                                exc,
                            )
                        if preflight_ok:
                            try:
                                # `wrapped_spec_propose` pre-syncs the mirror from the
                                # live input batch; direct calls still need this sync.
                                # Treat it as part of state preparation: a failure here
                                # may leave the mirror partly written, so do not fall back.
                                if not getattr(
                                    spec, "_nemochonk_idx_mirror_presynced", False
                                ):
                                    _sync_spec_idx_mapping_i32(spec)
                                if is_mtp_diag_early_sub_enabled():
                                    _adjust_spec_draft_seq_lens_for_mega(spec, b_pad)
                                if is_mtp_diag_meta_refresh_enabled():
                                    _refresh_spec_draft_metadata_for_replay(spec, b_pad)
                                try:
                                    from .mtp_storage_manifest import (
                                        maybe_record_storage_manifest,
                                    )

                                    maybe_record_storage_manifest(
                                        spec, "before_gmega_replay", b_pad=b_pad
                                    )
                                except Exception:
                                    pass
                            except Exception as exc:
                                logger.error(
                                    "[cert2_lmhead] G_mega[(%d,%d,%d)] state preparation failed after mutation started (%s); aborting step without fallback.",
                                    q_prev,
                                    b_pad,
                                    target_k,
                                    exc,
                                )
                                raise RuntimeError(
                                    f"G_mega[({q_prev},{b_pad},{target_k})] state "
                                    "preparation failed after mutation began; refusing "
                                    "to run the upstream fallback with possibly mutated state"
                                ) from exc
                            try:
                                mega_g.replay()
                            except Exception as exc:
                                logger.error(
                                    "[cert2_lmhead] G_mega[(%d,%d,%d)] replay failed after dispatch began (%s); aborting step without fallback.",
                                    q_prev,
                                    b_pad,
                                    target_k,
                                    exc,
                                )
                                raise RuntimeError(
                                    f"G_mega[({q_prev},{b_pad},{target_k})] replay "
                                    "failed after dispatch began; graph state may be "
                                    "partially advanced, so the upstream fallback was not run"
                                ) from exc
                            raise _FusedMegaGraphDone
                    elif getattr(
                        spec, "_nemochonk_fused_multistep_active", False
                    ) and not (
                        bool(getattr(spec, "_nemochonk_draft_all_greedy", False))
                        and b_pad > 4
                    ):
                        # A pruned capture is only safe if runtime never asks for
                        # it.  Surface the first miss per key during ring
                        # qualification instead of silently taking the slower
                        # 1-step fallback.
                        miss_key = (
                            q_prev,
                            b_pad,
                            target_k,
                            bool(getattr(spec, "_nemochonk_draft_all_greedy", False)),
                        )
                        logged = getattr(spec, "_nemochonk_mega_miss_logged", None)
                        if not isinstance(logged, set):
                            logged = set()
                            spec._nemochonk_mega_miss_logged = logged
                        if miss_key not in logged:
                            logged.add(miss_key)
                            captured = sorted(
                                getattr(spec, "_nemochonk_mega_graphs", {}) or {}
                            )
                            logger.warning(
                                "[cert2_lmhead] G_mega miss for q_prev=%d b_pad=%d "
                                "K=%d greedy=%s; captured keys: %s",
                                q_prev,
                                b_pad,
                                target_k,
                                miss_key[3],
                                captured,
                            )

            out = orig_pf_run(desc, *a, **kw)
            # Pinned vLLM captures `_prefill` (including `sample_draft`) inside
            # the prefill graph, just as it captures `_decode` in decode graphs.
            # Replaying the graph executes that sampling; an eager tail here
            # would overwrite `draft_tokens[:, 0]` using `_nemochonk_sample_hs`,
            # which is only populated during capture and is stale at replay.
            # That stale re-sample was the shared-MTP acceptance collapse.
            if (
                getattr(spec, "_nemochonk_backbone_only_cg", False)
                and not getattr(
                    spec, "_nemochonk_cg_decode_captures_sample", False
                )
                and not getattr(spec, "_nemochonk_in_cg_capture", False)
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
            if (
                not a
                and not kw
                and not getattr(spec, "_nemochonk_in_cg_capture", False)
                and not getattr(spec, "_nemochonk_in_fused_multistep_capture", False)
                and bool(getattr(spec, "_nemochonk_active_cert2_eligible", False))
                and is_fused_mtp_multistep_graph_enabled()
                and _cg_mode_is_full(getattr(desc, "cg_mode", None))
                and not getattr(spec, "_nemochonk_cg_decode_captures_sample", False)
            ):
                b_pad = int(getattr(desc, "num_tokens", 0) or 0)
                target_k = int(getattr(spec, "_nemochonk_active_target_k", 0) or 0)
                if b_pad > 0 and target_k >= 2:
                    dec_g = _lookup_dec_graph(
                        spec,
                        b_pad,
                        target_k,
                        bool(getattr(spec, "_nemochonk_draft_all_greedy", False)),
                    )
                    if dec_g is not None:
                        try:
                            _sync_spec_idx_mapping_i32(spec)
                            _refresh_spec_draft_metadata_for_replay(spec, b_pad)
                            dec_g.replay()
                            return None
                        except Exception as exc:
                            logger.warning(
                                "[cert2_lmhead] G_dec[(%d,%d)] replay failed (%s); falling back to captured decode graph.",
                                b_pad,
                                target_k,
                                exc,
                            )
            out = orig_dec_run(desc, *a, **kw)
            # Exact pinned vLLM captures `_fused_multi_step_decode`/`_decode` inside
            # the decode graph; those already sample AND advance draft inputs.  The
            # old mock/API capture was backbone-only and requires the eager tail.
            # Post-sampling a full upstream graph double-samples/double-advances and
            # collapses MTP acceptance.
            if (
                getattr(spec, "_nemochonk_backbone_only_cg", False)
                and not getattr(spec, "_nemochonk_in_cg_capture", False)
                and not getattr(spec, "_nemochonk_cg_decode_captures_sample", False)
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
        num_reqs = int(getattr(input_batch, "num_reqs", 0) or 0)
        self._nemochonk_active_num_reqs = num_reqs
        num_rejected = args[6] if len(args) > 6 else kwargs.get("num_rejected")
        self._nemochonk_active_num_rejected = num_rejected
        self._nemochonk_active_target_seq_lens = getattr(input_batch, "seq_lens", None)

        raw_k = kwargs.get("num_speculative_tokens")
        if raw_k is None:
            # Exact pinned vLLM passes `num_speculative_tokens` as the 17th
            # positional parameter; older mocks used indices 11/12.
            for k_idx in (16, 17, 12, 11):
                if (
                    len(args) > k_idx
                    and isinstance(args[k_idx], int)
                    and not isinstance(args[k_idx], bool)
                ):
                    raw_k = args[k_idx]
                    break
        target_k = int(
            raw_k
            if raw_k is not None
            else (getattr(self, "num_speculative_steps", 0) or 0)
        )
        self._nemochonk_active_target_k = target_k
        self._nemochonk_active_cert2_eligible = False

        draft_ctx = getattr(self, "_nemochonk_draft_cert2_ctx", None)
        if draft_ctx is None and _ACTIVE_CERT2_CTX.get() is not None:
            return _call_base_propose(self, *args, **kwargs)
        all_greedy = bool(getattr(self, "_nemochonk_draft_all_greedy_pending", False))
        self._nemochonk_draft_cert2_ctx = None
        self._nemochonk_draft_all_greedy_pending = False
        dummy_run = bool(kwargs.get("dummy_run", False)) or bool(
            kwargs.get("is_profile", False)
        )
        for d_idx in (12, 13, 15, 16):
            if len(args) > d_idx and isinstance(args[d_idx], bool):
                dummy_run = dummy_run or args[d_idx]
        if draft_ctx is None or dummy_run or not is_mtp_shared_cert2_enabled():
            self._nemochonk_draft_all_greedy = False
            return _call_base_propose(self, *args, **kwargs)
        self._nemochonk_draft_all_greedy = all_greedy
        self._nemochonk_active_cert2_eligible = True
        min_p_src = getattr(draft_ctx, "min_p_gpu", None)
        min_p_dst = getattr(self, "_nemochonk_min_p", None)
        if (
            torch is not None
            and isinstance(min_p_src, torch.Tensor)
            and isinstance(min_p_dst, torch.Tensor)
        ):
            n_mp = min(int(min_p_dst.shape[0]), int(min_p_src.shape[0]))
            if n_mp > 0:
                min_p_dst[:n_mp].copy_(min_p_src[:n_mp])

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
        if bool(getattr(self, "_nemochonk_active_cert2_eligible", False)):
            _sync_spec_idx_mapping_i32(
                self, getattr(input_batch, "idx_mapping", None)
            )
            self._nemochonk_idx_mirror_presynced = True
        tok = _ACTIVE_CERT2_CTX.set(draft_ctx)
        try:
            return _call_base_propose(self, *args, **kwargs)
        except _FusedMegaGraphDone:
            return self.draft_tokens[:num_reqs, :target_k]
        finally:
            self._nemochonk_idx_mirror_presynced = False
            self._nemochonk_draft_all_greedy = False
            self._nemochonk_active_cert2_eligible = False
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

    # Ensure `sm121_dsa` in-place draft metadata builders & inner `_multi_step_decode`
    # hook are installed FIRST so our outer `G_dec` wrapper composes around them cleanly:
    with contextlib.suppress(Exception):
        from spark_nemochonk.sm121_dsa import install_inplace_draft_metadata_hooks

        install_inplace_draft_metadata_hooks()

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
            import inspect as _prefill_inspect

            try:
                _prefill_accepts_skip_sample = (
                    "skip_sample" in _prefill_inspect.signature(orig_prefill).parameters
                )
            except (TypeError, ValueError):
                _prefill_accepts_skip_sample = False

            def wrapped_prefill(
                self: Any,
                num_reqs: int,
                num_tokens: int,
                attn_metadata: Any,
                slot_mappings: Any,
                num_tokens_across_dp: Any = None,
                cudagraph_runtime_mode: Any = None,
                mm_inputs: Any = None,
                skip_sample: bool = False,
            ) -> Any:
                if not getattr(self, "_nemochonk_in_cg_capture", False):
                    extra_kw: dict[str, Any] = {}
                    if _prefill_accepts_skip_sample:
                        extra_kw["skip_sample"] = skip_sample
                    if cudagraph_runtime_mode is None:
                        return orig_prefill(
                            self,
                            num_reqs,
                            num_tokens,
                            attn_metadata,
                            slot_mappings,
                            num_tokens_across_dp=num_tokens_across_dp,
                            mm_inputs=mm_inputs,
                            **extra_kw,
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
                        **extra_kw,
                    )

                if (
                    num_reqs > 0
                    and num_tokens > 0
                    and (num_tokens % num_reqs) == 0
                    and mm_inputs is None
                    and hasattr(self, "_nemochonk_captured_prefill_templates")
                ):
                    q_prev = num_tokens // num_reqs
                    meta_copy = (
                        dict(attn_metadata)
                        if isinstance(attn_metadata, dict)
                        else attn_metadata
                    )
                    self._nemochonk_captured_prefill_templates[(q_prev, num_reqs)] = (
                        meta_copy,
                        slot_mappings,
                        num_tokens_across_dp,
                        cudagraph_runtime_mode,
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

                if (
                    num_tokens_padded > 0
                    and num_reqs == num_tokens_padded
                    and hasattr(self, "_nemochonk_captured_decode_templates")
                ):
                    self._nemochonk_captured_decode_templates[num_tokens_padded] = (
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
                # Pinned vLLM has no `_generate_draft`: its decode graphs capture
                # `_fused_multi_step_decode`/`_decode`, which already sample and
                # advance draft inputs inside the graph.  Older mocks use
                # `_generate_draft` and need the eager post-sample tail.
                _has_generate_draft = callable(getattr(ar_cls, "_generate_draft", None))
                _has_pinned_decode = callable(getattr(ar_cls, "_decode", None)) or callable(
                    getattr(ar_cls, "_fused_multi_step_decode", None)
                )
                _pinned_decode = bool(_has_pinned_decode and not _has_generate_draft)
                self._nemochonk_cg_decode_captures_sample = _pinned_decode
                self._nemochonk_exact_upstream_decode = _pinned_decode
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
                _ensure_spec_idx_mapping_i32(self, rows=max_r)
                self._nemochonk_captured_prefill_templates = {}
                self._nemochonk_captured_decode_templates = {}
                self._nemochonk_mega_graphs = {}
                self._nemochonk_dec_graphs = {}
                self._nemochonk_fused_multistep_active = False
                self._nemochonk_feedback_aliases_sample = True
                self._nemochonk_backbone_only_cg = True
                self._nemochonk_in_cg_capture = True
                try:
                    res = orig_capture(self, *args, **kwargs)
                finally:
                    self._nemochonk_in_cg_capture = False
                _install_speculator_cg_replay_wrappers(self, ar_mod)
                if is_fused_mtp_multistep_graph_enabled():
                    try:
                        _capture_fused_mtp_multistep_graphs(self)
                    except Exception as exc:
                        logger.warning(
                            "[cert2_lmhead] Frontier 11A fused multi-step MTP capture skipped (%s); "
                            "falling back to 1-step graph + eager CERT=2.",
                            exc,
                        )
                        self._nemochonk_mega_graphs = {}
                        self._nemochonk_dec_graphs = {}
                        self._nemochonk_fused_multistep_active = False
                return res

            wrapped_capture._spark_nemochonk_shared_cert2_cg = True  # type: ignore[attr-defined]
            ar_cls.capture = wrapped_capture

        orig_multi_step = getattr(ar_cls, "_multi_step_decode", None)
        if orig_multi_step is not None and not getattr(
            orig_multi_step, "_spark_nemochonk_fused_dec_graph_hook", False
        ):
            import inspect as _inspect

            sig_target = getattr(orig_multi_step, "_spark_nemochonk_orig", orig_multi_step)
            try:
                _ms_sig = _inspect.signature(sig_target)
            except (TypeError, ValueError):
                _ms_sig = None

            def wrapped_multi_step_decode(
                self: Any, *args: Any, **kwargs: Any
            ) -> Any:
                if (
                    _ms_sig is not None
                    and not getattr(self, "_nemochonk_in_cg_capture", False)
                    and not getattr(
                        self, "_nemochonk_in_fused_multistep_capture", False
                    )
                    and not getattr(self, "_nemochonk_exact_upstream_decode", False)
                    and bool(getattr(self, "_nemochonk_active_cert2_eligible", False))
                    and is_fused_mtp_multistep_graph_enabled()
                    and bool(getattr(self, "_nemochonk_dec_graphs", None))
                ):
                    try:
                        bound = _ms_sig.bind(self, *args, **kwargs)
                        bound.apply_defaults()
                        bargs = bound.arguments
                        n_reqs = int(bargs["num_reqs"])
                        skip_attn = bool(bargs["skip_attn"])
                        b_desc = bargs["batch_desc"]
                        n_spec_raw = bargs.get("num_speculative_tokens")
                        target_k = int(
                            n_spec_raw
                            if n_spec_raw is not None
                            else (
                                getattr(self, "_nemochonk_active_target_k", 0)
                                or getattr(self, "num_speculative_steps", 0)
                            )
                        )
                        cg_mode = getattr(b_desc, "cg_mode", None)
                        is_full = getattr(cg_mode, "name", None) == "FULL"
                        b_pad = int(getattr(b_desc, "num_tokens", 0) or 0)
                        dec_g = (
                            _lookup_dec_graph(
                                self,
                                b_pad,
                                target_k,
                                bool(getattr(self, "_nemochonk_draft_all_greedy", False)),
                            )
                            if (not skip_attn and is_full and b_pad >= n_reqs and target_k >= 2)
                            else None
                        )
                        if dec_g is not None:
                            lib = load_cert2_lib()
                            kv_desc = getattr(self, "_nemochonk_kv_group_desc", None)
                            meta_entry = getattr(
                                self, "_nemochonk_dec_meta_by_bpad", {}
                            ).get(b_pad)
                            if lib is not None and kv_desc is not None and meta_entry is not None:
                                _, _, idx_sl, idx_w = meta_entry
                                dev = self.device
                                st_id = (
                                    int(torch.cuda.current_stream(dev).cuda_stream)
                                    if getattr(dev, "type", "") == "cuda"
                                    else 0
                                )
                                if n_reqs < b_pad:
                                    self.idx_mapping[n_reqs:b_pad].fill_(-1)
                                    if getattr(self.input_buffers, "input_ids", None) is not None:
                                        self.input_buffers.input_ids[n_reqs:b_pad].zero_()
                                    self.hidden_states[n_reqs:b_pad].zero_()
                                _sync_spec_idx_mapping_i32(self)
                                _emit_mtp_advance_step(
                                    spec=self,
                                    lib=lib,
                                    kv_desc=kv_desc,
                                    is_post_prefill=True,
                                    sampled_tokens=None,
                                    src_hidden_states=None,
                                    src_hs_is_compact=True,
                                    src_positions=self.input_buffers.positions,
                                    step_s=0,
                                    write_next_step=True,
                                    b_pad=b_pad,
                                    indexer_decode_seq_lens=idx_sl,
                                    indexer_width=idx_w,
                                    stream_ptr=st_id,
                                    write_draft_tokens=False,
                                    write_next_input_ids=False,
                                    advance_positions_override=0,
                                    use_last_token_indices=False,
                                )
                                _refresh_spec_draft_metadata_for_replay(self, b_pad)
                                dec_g.replay()
                                return None
                    except Exception as exc:
                        logger.warning(
                            "[cert2_lmhead] G_dec replay failed (%s); falling back to per-step decode.",
                            exc,
                        )
                return orig_multi_step(self, *args, **kwargs)

            wrapped_multi_step_decode._spark_nemochonk_fused_dec_graph_hook = True  # type: ignore[attr-defined]
            wrapped_multi_step_decode._spark_nemochonk_inplace_multi_step_wrapped = True  # type: ignore[attr-defined]
            wrapped_multi_step_decode._spark_nemochonk_orig = sig_target  # type: ignore[attr-defined]
            ar_cls._multi_step_decode = wrapped_multi_step_decode

    reset_target_cls = draft_base_cls or ar_cls
    orig_reset_attn = (
        getattr(reset_target_cls, "reset_attn", None)
        if reset_target_cls is not None
        else None
    )
    if orig_reset_attn is not None and not getattr(
        orig_reset_attn, "_spark_nemochonk_shared_cert2_reset", False
    ):

        def wrapped_reset_attn(self: Any, *args: Any, **kwargs: Any) -> Any:
            for attr in (
                "_nemochonk_mega_graphs",
                "_nemochonk_dec_graphs",
                "_nemochonk_dec_meta_by_bpad",
                "_nemochonk_captured_prefill_templates",
                "_nemochonk_captured_decode_templates",
            ):
                if hasattr(self, attr):
                    setattr(self, attr, {})
            self._nemochonk_fused_multistep_active = False
            return orig_reset_attn(self, *args, **kwargs)

        wrapped_reset_attn._spark_nemochonk_shared_cert2_reset = True  # type: ignore[attr-defined]
        reset_target_cls.reset_attn = wrapped_reset_attn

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
                    min_p_dst = getattr(spec, "_nemochonk_min_p", None)
                    if (
                        torch is not None
                        and isinstance(min_p_dst, torch.Tensor)
                        and isinstance(states.min_p.gpu, torch.Tensor)
                    ):
                        n_mp = min(
                            int(min_p_dst.shape[0]),
                            int(states.min_p.gpu.shape[0]),
                        )
                        if n_mp > 0:
                            min_p_dst[:n_mp].copy_(states.min_p.gpu[:n_mp])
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
