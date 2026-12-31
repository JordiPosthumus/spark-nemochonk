# SPDX-License-Identifier: Apache-2.0
"""Fused SM121 `SparknetDirectHandle` RoCEv2 `all_reduce` + 3-stream FP32 `WideResidual` + dual `RMSNorm` (`ABI v5`).

Integrates Christopher Owen's capture-invariant `SparknetDirectHandle`
(`christopherowen/dgx-spark-networking` v0.9.4+ patches `0001..0005` &
`christopherowen/spark-ds41f`, Apache-2.0) and GB10 `24 MiB`
Persisting-L2 `WideResidual` windowing into Mistral 5 Flash / NemoChonk:
- Eliminates 92 separate RoCE `all_reduce` -> DRAM write -> `WideResidual` DRAM
  read round-trips per step (`0-ULP` rank-ordered `r = 0 .. world - 1` FP32 sum
  with single BF16 RNE rounding matching `SparknetOneShotAllReduce`).
- Wave-9 Track 9B (`VLLM_NEMOCHONK_MOE_DOORBELL_FIRST=1`): decouples `~1.5 us`
  `sparknet_direct_stage_doorbell_launch` from `sparknet_direct_wait_reduce_bf16_launch`
  so `MistralLatentMoE.shared_experts` runs on 48/48 SMs on a single stream `S_main`
  (`1 <= M <= 682`, `-148` CUDA event nodes/step), with high-priority `S_roce`
  (`priority=-1`) PyNCCL overlap for eager `M > 682`.
- Wave-9 Track 9C (`VLLM_NEMOCHONK_L2_PIN_STREAMS=1`): allocates a per-device
  256B-aligned static `_PINNED_STREAMS_ARENA` (`fp32[48, 16896]` = `3.094 MiB`),
  configures `cudaLimitPersistingL2CacheSize` (`18 MiB` default so `15.26 MiB`
  `FFN` `L2::evict_last` weight prefetch and `1.031 MiB` `P_streams[:16]` coexist),
  populates & pins `P_streams[:M]` on Block 0 (`update is None`), and runs all 92
  `update is not None` consumer launches in place (`streams_ptr == new_streams_ptr`).
- Wave-13 Lane 13A (`ABI v5`, `VLLM_NEMOCHONK_AOT_LOCAL_WIDERESIDUAL=1` &
  `VLLM_NEMOCHONK_FUSED_TRUNK_PROLOGUE=1`):
  * Kernel 5A (`frwr_local_wideresidual_h5632_launch`, `__launch_bounds__(704, 1)`):
    AoT `704`-thread local read-only (`HAS_UPDATE=false` + fused Block-0 `copy_and_pin`)
    and in-place (`new_streams_out == streams_in`) `WideResidual` across `M = 1..4096+`
    (reusing one `[M_shard, 3*5632]` FP32 buffer across all 52 SP-prefill layers:
    `-4.25 GiB/chunk`, `-93` Triton launches/chunk).
  * Kernel 5B (`trunk_roce_seed_wideresidual_h5632_launch`, `__launch_bounds__(704, 1)`):
    2-kernel PDL Target Trunk prologue pairing `mtp_vocab_embed_doorbell_producer_kernel`
    (`mask_bos_pos0=0`) with `trunk_roce_seed_wideresidual_h5632_consumer_kernel`
    (`7+` Block-0 entry launches -> `2` AoT launches, `0` Triton).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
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
    return raw.strip().lower() not in ("0", "false", "off", "no", "")


def is_fused_roce_pdl_enabled() -> bool:
    raw = os.environ.get("VLLM_NEMOCHONK_FUSED_ROCE_PDL", "1")
    return raw.strip().lower() not in ("0", "false", "off", "no", "")


def fused_roce_max_tokens() -> int:
    # 184 * 5632 * 2 = 2,072,576 B <= 2,097,152 B (SPARKNET_ROCE_ALLREDUCE_DISPATCH_MAX_BYTES).
    return int(os.environ.get("VLLM_NEMOCHONK_FUSED_ROCE_MAX_TOKENS", "184"))


def fused_roce_lib_path() -> str:
    return os.environ.get(
        "VLLM_NEMOCHONK_FUSED_ROCE_LIB",
        "/opt/spark-nemochonk/libfused_roce_wideresidual.so",
    )


def is_moe_doorbell_first_enabled() -> bool:
    raw = os.environ.get("VLLM_NEMOCHONK_MOE_DOORBELL_FIRST", "1")
    return raw.strip().lower() not in ("0", "false", "off", "no", "")


def is_l2_pin_streams_enabled() -> bool:
    raw = os.environ.get("VLLM_NEMOCHONK_L2_PIN_STREAMS", "1")
    return raw.strip().lower() not in ("0", "false", "off", "no", "")


def is_bf12_fused_roce_doorbell_enabled() -> bool:
    raw = os.environ.get("VLLM_NEMOCHONK_BF12_FUSED_ROCE_DOORBELL", "1")
    return raw.strip().lower() not in ("0", "false", "off", "no", "")


def bf12_fused_roce_doorbell_max_m() -> int:
    return max(
        0,
        int(os.environ.get("VLLM_NEMOCHONK_BF12_FUSED_ROCE_DOORBELL_MAX_M", "128")),
    )


def is_mtp_fused_roce_norm_enabled() -> bool:
    raw = os.environ.get("VLLM_NEMOCHONK_MTP_FUSED_ROCE_NORM", "1")
    return raw.strip().lower() not in ("0", "false", "off", "no", "")


def is_aot_local_wideresidual_enabled() -> bool:
    raw = os.environ.get("VLLM_NEMOCHONK_AOT_LOCAL_WIDERESIDUAL", "1")
    return raw.strip().lower() not in ("0", "false", "off", "no", "")


def is_fused_trunk_prologue_enabled() -> bool:
    raw = os.environ.get("VLLM_NEMOCHONK_FUSED_TRUNK_PROLOGUE", "1")
    return raw.strip().lower() not in ("0", "false", "off", "no", "")


def l2_pin_streams_max_tokens() -> int:
    return max(0, int(os.environ.get("VLLM_NEMOCHONK_L2_PIN_STREAMS_MAX_M", "48")))


def l2_persist_limit_mb() -> float:
    return max(0.0, float(os.environ.get("VLLM_NEMOCHONK_L2_PERSIST_LIMIT_MB", "18")))


def l2_persist_limit_bytes() -> int:
    return int(l2_persist_limit_mb() * 1024 * 1024)


_FRWR_LIB: ctypes.CDLL | None = None
_FRWR_LIB_PATH_LOADED: str | None = None
_FRWR_ABI_LOADED: int = 0


def reset_fused_roce_wr_lib_cache() -> None:
    """Clear cached `.so` handle (used by offline self-tests / custom library overrides)."""
    global _FRWR_LIB, _FRWR_LIB_PATH_LOADED, _FRWR_ABI_LOADED
    _FRWR_LIB = None
    _FRWR_LIB_PATH_LOADED = None
    _FRWR_ABI_LOADED = 0


def frwr_loaded_abi() -> int:
    """Return loaded `libfused_roce_wideresidual.so` ABI version (`1`..`5`), or `0` if unloaded."""
    load_fused_roce_wr_lib()
    return _FRWR_ABI_LOADED


def load_fused_roce_wr_lib() -> ctypes.CDLL | None:
    """Load `/opt/spark-nemochonk/libfused_roce_wideresidual.so` (`ABI v1`..`v5`) if present."""
    global _FRWR_LIB, _FRWR_LIB_PATH_LOADED, _FRWR_ABI_LOADED
    path = fused_roce_lib_path()
    if _FRWR_LIB_PATH_LOADED == path:
        return _FRWR_LIB
    _FRWR_LIB_PATH_LOADED = path
    _FRWR_LIB = None
    _FRWR_ABI_LOADED = 0
    if not path or not os.path.isfile(path):
        return None
    try:
        lib = ctypes.CDLL(path)
        lib.frwr_abi_version.argtypes = []
        lib.frwr_abi_version.restype = ctypes.c_int
        abi = int(lib.frwr_abi_version())
        if abi not in (1, 2, 3, 4, 5):
            logger.warning("[fused_roce_wideresidual] ABI mismatch in %s (got %d)", path, abi)
            return None

        vp = ctypes.c_void_p
        ci = ctypes.c_int
        ci64 = ctypes.c_int64
        cu64 = ctypes.c_uint64
        cf = ctypes.c_float
        csz = ctypes.c_size_t

        v1_args = [
            vp, cu64, ci64, ci64, ci64, ci64, ci64,
            ci, ci, ci, ci, ci, ci, ci, ci, ci, ci, ci, ci, ci,
            vp, vp, vp, vp, vp, cf,
            vp, vp, cf, ci,
            vp, vp, cf, ci, ci,
            vp, vp, vp,
            ci, ci, ci, vp,
        ]
        lib.fused_roce_wideresidual_launch.argtypes = v1_args
        lib.fused_roce_wideresidual_launch.restype = ci

        if abi >= 2:
            lib.fused_roce_wideresidual_v2_launch.argtypes = [*v1_args, ci64]
            lib.fused_roce_wideresidual_v2_launch.restype = ci

            lib.frwr_configure_persisting_l2.argtypes = [csz]
            lib.frwr_configure_persisting_l2.restype = ci

            lib.frwr_reset_stream_access_policy.argtypes = [vp]
            lib.frwr_reset_stream_access_policy.restype = ci

            lib.frwr_copy_and_pin_streams_f32_launch.argtypes = [vp, vp, ci64, ci64, vp]
            lib.frwr_copy_and_pin_streams_f32_launch.restype = ci

            if hasattr(lib, "frwr_host_last_pin_base_ptr"):
                lib.frwr_host_last_persisting_l2_bytes.argtypes = []
                lib.frwr_host_last_persisting_l2_bytes.restype = csz
                lib.frwr_host_reset_count.argtypes = []
                lib.frwr_host_reset_count.restype = ci64
                lib.frwr_host_last_pin_base_ptr.argtypes = []
                lib.frwr_host_last_pin_base_ptr.restype = cu64
                lib.frwr_host_last_pin_bytes.argtypes = []
                lib.frwr_host_last_pin_bytes.restype = ci64
                lib.frwr_host_cons_pin_count.argtypes = []
                lib.frwr_host_cons_pin_count.restype = ci64
                lib.frwr_host_copy_pin_count.argtypes = []
                lib.frwr_host_copy_pin_count.restype = ci64

            lib.sparknet_direct_stage_doorbell_launch.argtypes = [
                vp, cu64, ci64, ci64, ci64,
                ci, ci, ci,
                vp, ci64, ci, vp,
            ]
            lib.sparknet_direct_stage_doorbell_launch.restype = ci

            lib.sparknet_direct_wait_reduce_bf16_launch.argtypes = [
                vp, cu64, ci64, ci64, ci64, ci64, ci64,
                ci, ci, ci, ci, ci, ci, ci, ci, ci, ci, ci, ci,
                vp, ci64, ci, vp,
            ]
            lib.sparknet_direct_wait_reduce_bf16_launch.restype = ci

        if abi >= 3:
            lib.fused_roce_wideresidual_consumer_only_launch.argtypes = [
                vp, cu64, ci64, ci64, ci64, ci64, ci64,
                ci, ci, ci, ci, ci, ci, ci, ci, ci, ci, ci, ci,
                vp, vp, vp, vp, cf,
                vp, vp, cf, ci,
                vp, vp, cf, ci, ci,
                vp, vp, vp,
                ci, ci, ci, vp, ci64,
            ]
            lib.fused_roce_wideresidual_consumer_only_launch.restype = ci

            lib.fused_roce_add_rmsnorm_h5632_consumer_launch.argtypes = [
                vp, cu64, ci64, ci64, ci64, ci64, ci64,
                ci, ci, ci, ci, ci, ci, ci, ci, ci, ci, ci, ci,
                vp, vp, vp, cf, vp,
                ci, ci, vp,
            ]
            lib.fused_roce_add_rmsnorm_h5632_consumer_launch.restype = ci

            lib.fused_roce_add_rmsnorm_h5632_launch.argtypes = [
                vp, cu64, ci64, ci64, ci64, ci64, ci64,
                ci, ci, ci, ci, ci, ci, ci, ci, ci, ci, ci, ci, ci,
                vp, vp, vp, vp, cf, vp,
                ci, ci, vp,
            ]
            lib.fused_roce_add_rmsnorm_h5632_launch.restype = ci

            lib.mtp_vocab_embed_doorbell_producer_launch.argtypes = [
                vp, cu64, ci64, ci64, ci64,
                ci, ci, ci,
                vp, ci, vp, ci, ci,
                vp, ci64, ci64, ci64, ci64, ci64, ci64,
                ci, ci, ci, vp,
            ]
            lib.mtp_vocab_embed_doorbell_producer_launch.restype = ci

            lib.mtp_roce_enorm_hnorm_eagle_shard_consumer_launch.argtypes = [
                vp, cu64, ci64, ci64, ci64, ci64, ci64,
                ci, ci, ci, ci, ci, ci, ci, ci, ci, ci, ci, ci,
                vp, ci, ci,
                vp, vp, cf, vp, cf, vp,
                ci, ci, ci, ci, vp,
            ]
            lib.mtp_roce_enorm_hnorm_eagle_shard_consumer_launch.restype = ci

        if abi >= 4:
            lib.sparknet_direct_reduce_scatter_0ulp_launch.argtypes = [
                vp, cu64, ci64, ci64, ci64, ci64, ci64,
                ci, ci, ci, ci, ci, ci, ci, ci, ci, ci, ci, ci, ci,
                vp, vp,
                ci, ci, ci, ci, ci, vp,
            ]
            lib.sparknet_direct_reduce_scatter_0ulp_launch.restype = ci

            lib.sparknet_direct_column_alltoall_0ulp_launch.argtypes = [
                vp, cu64, ci64, ci64, ci64, ci64, ci64,
                ci, ci, ci, ci, ci, ci, ci, ci, ci, ci, ci, ci, ci,
                vp, vp,
                ci, ci, ci, ci, vp,
            ]
            lib.sparknet_direct_column_alltoall_0ulp_launch.restype = ci

            if hasattr(lib, "frwr_sim_proxy_create"):
                lib.frwr_sim_proxy_create.argtypes = [
                    ci, vp, ci64, ci64, ci64, ci64, ci64,
                    ci, ci, ci, ci, ci, ci,
                ]
                lib.frwr_sim_proxy_create.restype = vp
                lib.frwr_sim_proxy_failed.argtypes = [vp]
                lib.frwr_sim_proxy_failed.restype = ci
                lib.frwr_sim_proxy_ops_posted.argtypes = [vp, ci]
                lib.frwr_sim_proxy_ops_posted.restype = ci64
                lib.frwr_sim_proxy_bytes_posted.argtypes = [vp, ci]
                lib.frwr_sim_proxy_bytes_posted.restype = ci64
                lib.frwr_sim_proxy_destroy.argtypes = [vp]
                lib.frwr_sim_proxy_destroy.restype = None

        if abi >= 5:
            lib.frwr_local_wideresidual_h5632_launch.argtypes = [
                vp, vp, vp, vp, vp, cf,
                vp, vp, cf, ci,
                vp, vp, cf, ci, ci,
                vp, vp, vp,
                ci, ci, vp, ci64,
            ]
            lib.frwr_local_wideresidual_h5632_launch.restype = ci

            lib.trunk_roce_seed_wideresidual_h5632_consumer_launch.argtypes = [
                vp, cu64, ci64, ci64, ci64, ci64, ci64,
                ci, ci, ci, ci, ci, ci, ci, ci, ci, ci, ci, ci,
                vp, vp, cf, ci,
                vp, vp, cf, ci, ci,
                vp, vp, vp,
                ci, ci, vp, ci64,
            ]
            lib.trunk_roce_seed_wideresidual_h5632_consumer_launch.restype = ci

            lib.trunk_roce_seed_wideresidual_h5632_launch.argtypes = [
                vp, cu64, ci64, ci64, ci64, ci64, ci64,
                ci, ci, ci, ci, ci, ci, ci, ci, ci, ci, ci, ci, ci,
                vp, ci, vp, ci64, ci64, ci64, ci64, ci64, ci64,
                vp, vp, cf, ci,
                vp, vp, cf, ci, ci,
                vp, vp, vp,
                ci, ci, vp, ci64,
            ]
            lib.trunk_roce_seed_wideresidual_h5632_launch.restype = ci

        _FRWR_LIB = lib
        _FRWR_ABI_LOADED = abi
        return lib
    except OSError as exc:
        logger.warning("[fused_roce_wideresidual] failed to load %s: %s", path, exc)
        return None


_COMM_OVERRIDE_FOR_TESTS: Any | None = None


def set_test_sparknet_comm_override(comm: Any | None) -> None:
    """Set or clear a mock `SparknetOneShotAllReduce` override for offline self-tests."""
    global _COMM_OVERRIDE_FOR_TESTS
    _COMM_OVERRIDE_FOR_TESTS = comm


def _resolve_tp_sparknet_comm() -> Any | None:
    """Return active TP `SparknetOneShotAllReduce` instance if DirectHandle-capable (zero imports during Dynamo tracing)."""
    if _COMM_OVERRIDE_FOR_TESTS is not None:
        return _COMM_OVERRIDE_FOR_TESTS
    import sys as _sys

    ps_mod = _sys.modules.get("vllm.distributed.parallel_state")
    dist_mod = _sys.modules.get("vllm.distributed")
    if ps_mod is None or dist_mod is None:
        return None
    init_fn = getattr(ps_mod, "model_parallel_is_initialized", None)
    get_tp_fn = getattr(dist_mod, "get_tp_group", None)
    if not callable(init_fn) or not callable(get_tp_fn) or not init_fn():
        return None
    tp_group = get_tp_fn()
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


def _is_pp_size_one() -> bool:
    with contextlib.suppress(Exception):
        from vllm.distributed import get_pp_group
        from vllm.distributed.parallel_state import model_parallel_is_initialized

        if model_parallel_is_initialized():
            return int(get_pp_group().world_size) == 1
    return True


def _device_key(device: Any) -> tuple[str, int]:
    if torch is None:
        return ("cpu", 0)
    dev = torch.device(device) if not isinstance(device, torch.device) else device
    if dev.type == "cuda":
        idx = int(dev.index) if dev.index is not None else int(torch.cuda.current_device())
        return ("cuda", idx)
    return (str(dev.type), int(dev.index or 0))


def _is_capturing(device: Any = None) -> bool:
    if torch is None or not torch.cuda.is_available():
        return False
    if device is not None and getattr(device, "type", "cuda") != "cuda":
        return False
    return bool(torch.cuda.is_current_stream_capturing())


def _stream_ptr(device: Any) -> int:
    if torch is not None and getattr(device, "type", None) == "cuda" and torch.cuda.is_available():
        return int(torch.cuda.current_stream(device).cuda_stream)
    return 0


def _pdl_flag_for_device(device: Any) -> int:
    if not is_fused_roce_pdl_enabled() or torch is None:
        return 0
    if getattr(device, "type", None) != "cuda" or not torch.cuda.is_available():
        return 0
    return 1 if tuple(torch.cuda.get_device_capability(device)) >= (9, 0) else 0


# ---------------------------------------------------------------------------
# Track 9C: GB10 `24 MiB` Persisting-L2 Window for FP32 `WideResidual`
# ---------------------------------------------------------------------------

# Keyed by (dev_type, dev_idx, width, max_m) -> (backing_1d_tensor, aligned_2d_arena)
_PINNED_STREAMS_ARENA: dict[tuple[str, int, int, int], tuple[Any, Any]] = {}
# Keyed by (dev_type, dev_idx) -> configured target_bytes
_PERSISTING_L2_CONFIGURED: dict[tuple[str, int], int] = {}
# Keyed by (dev_type, dev_idx) -> (initial_streams_ptr, num_tokens, width) armed on Block 0 `update is None`
_PINNED_ACTIVE_PASS: dict[tuple[str, int], tuple[int, int, int] | None] = {}
_PINNED_STATS: dict[str, int] = {
    "block0_pin_copies": 0,
    "inplace_sublayer_launches": 0,
    "external_seed_copies": 0,
    "persisting_resets": 0,
}


def clear_pinned_streams_state() -> None:
    """Clear `_PINNED_STREAMS_ARENA` and pass tracking (for tests & reconfigurations)."""
    _PINNED_STREAMS_ARENA.clear()
    _PERSISTING_L2_CONFIGURED.clear()
    _PINNED_ACTIVE_PASS.clear()
    for k in _PINNED_STATS:
        _PINNED_STATS[k] = 0
    for k in _LOCAL_WR_STATS:
        _LOCAL_WR_STATS[k] = 0
    for k in _TRUNK_PROLOGUE_STATS:
        _TRUNK_PROLOGUE_STATS[k] = 0


def get_pinned_streams_stats() -> dict[str, int]:
    return dict(_PINNED_STATS)


def ensure_persisting_l2_configured(device: Any = None) -> bool:
    """Configure `cudaLimitPersistingL2CacheSize` (`18 MiB` default) once per device outside capture."""
    if not is_l2_pin_streams_enabled() or _is_capturing(device):
        return False
    target = l2_persist_limit_bytes()
    if target <= 0:
        return False
    dkey = _device_key(device if device is not None else "cuda")
    if _PERSISTING_L2_CONFIGURED.get(dkey) == target:
        return True
    lib = load_fused_roce_wr_lib()
    if lib is None or _FRWR_ABI_LOADED < 2:
        return False
    rc = int(lib.frwr_configure_persisting_l2(ctypes.c_size_t(target)))
    if rc == 0:
        _PERSISTING_L2_CONFIGURED[dkey] = target
        return True
    return False


def reset_persisting_l2_stream_policy(device: Any = None) -> bool:
    """Clear stream access-policy window and reset persisting L2 lines before large prefill."""
    if _is_capturing(device):
        return False
    dkey = _device_key(device if device is not None else "cuda")
    _PINNED_ACTIVE_PASS[dkey] = None
    lib = load_fused_roce_wr_lib()
    if lib is None or _FRWR_ABI_LOADED < 2:
        return False
    st = _stream_ptr(device) if device is not None else 0
    rc = int(lib.frwr_reset_stream_access_policy(ctypes.c_void_p(st)))
    if rc == 0:
        _PINNED_STATS["persisting_resets"] += 1
        return True
    return False


def get_or_alloc_pinned_streams_arena(
    device: Any,
    width: int = 16896,
    *,
    max_m: int | None = None,
) -> Any:
    """Return 256-byte-aligned persistent `fp32[max_m, width]` arena (`P_streams`) on `device`."""
    if torch is None:
        raise RuntimeError("PyTorch is required for _PINNED_STREAMS_ARENA")
    cap_m = l2_pin_streams_max_tokens() if max_m is None else int(max_m)
    if cap_m <= 0 or width <= 0:
        raise ValueError(f"Invalid pinned streams arena shape ({cap_m}, {width})")
    dkey = _device_key(device)
    akey = (dkey[0], dkey[1], int(width), int(cap_m))
    existing = _PINNED_STREAMS_ARENA.get(akey)
    if existing is not None:
        return existing[1]

    # Over-allocate by 64 float32s (256 B) to guarantee exact 256-byte base alignment on any device:
    total_elems = cap_m * width
    raw = torch.zeros((total_elems + 64,), dtype=torch.float32, device=device)
    misalign = int(raw.data_ptr()) & 255
    pad_bytes = (256 - misalign) & 255
    off_elems = pad_bytes // 4
    aligned = raw[off_elems : off_elems + total_elems].view(cap_m, width)
    assert (int(aligned.data_ptr()) & 255) == 0
    assert aligned.is_contiguous()
    _PINNED_STREAMS_ARENA[akey] = (raw, aligned)
    return aligned


def _mark_l2_prefetcher_persist_dirty(device: Any) -> None:
    if torch is None or getattr(device, "type", None) != "cuda" or not torch.cuda.is_available():
        return
    with contextlib.suppress(Exception):
        from .l2_prefetch import L2Prefetcher

        L2Prefetcher.get(device).persist_dirty = True


def _can_pin_streams_tensor(
    streams: Any,
    hidden_size: int,
    *,
    allow_cpu_for_sim: bool = False,
) -> bool:
    if not is_l2_pin_streams_enabled() or torch is None:
        return False
    if not isinstance(streams, torch.Tensor) or streams.ndim != 2:
        return False
    if not (streams.is_cuda or (allow_cpu_for_sim and load_fused_roce_wr_lib() is not None)):
        return False
    if streams.dtype != torch.float32 or not streams.is_contiguous():
        return False
    max_m = l2_pin_streams_max_tokens()
    m, width = int(streams.shape[0]), int(streams.shape[1])
    if m < 1 or m > max_m or hidden_size <= 0 or width != 3 * hidden_size:
        return False
    if not _is_pp_size_one():
        return False
    with contextlib.suppress(Exception):
        import vllm.envs as envs

        if bool(getattr(envs, "VLLM_BATCH_INVARIANT", False)):
            return False
    return True


def _launch_copy_and_pin_streams(src: Any, dst: Any, pin_bytes: int) -> None:
    lib = load_fused_roce_wr_lib()
    if lib is not None and _FRWR_ABI_LOADED >= 2 and (src.is_cuda or not torch.cuda.is_available()):
        rc = int(
            lib.frwr_copy_and_pin_streams_f32_launch(
                ctypes.c_void_p(src.data_ptr()),
                ctypes.c_void_p(dst.data_ptr()),
                ctypes.c_int64(int(src.numel())),
                ctypes.c_int64(int(pin_bytes)),
                ctypes.c_void_p(_stream_ptr(src.device)),
            )
        )
        if rc != 0:
            raise RuntimeError(f"frwr_copy_and_pin_streams_f32_launch failed with code {rc}")
    else:
        dst.copy_(src)


def prepare_pinned_streams_for_read_only(
    streams: Any,
    hidden_size: int,
    *,
    allow_cpu_for_sim: bool = False,
) -> Any | None:
    """Block 0 (`update is None`): copy `streams` into `P_streams[:M]` with persisting L2 policy."""
    if not _can_pin_streams_tensor(streams, hidden_size, allow_cpu_for_sim=allow_cpu_for_sim):
        return None
    ensure_persisting_l2_configured(streams.device)
    m, width = int(streams.shape[0]), int(streams.shape[1])
    arena = get_or_alloc_pinned_streams_arena(streams.device, width)
    pinned_view = arena[:m]
    pin_bytes = m * width * 4
    if int(streams.data_ptr()) != int(pinned_view.data_ptr()):
        _launch_copy_and_pin_streams(streams, pinned_view, pin_bytes)
    _PINNED_ACTIVE_PASS[_device_key(streams.device)] = (int(streams.data_ptr()), m, width)
    _PINNED_STATS["block0_pin_copies"] += 1
    _mark_l2_prefetcher_persist_dirty(streams.device)
    return pinned_view


def resolve_inplace_pinned_streams(
    streams: Any,
    hidden_size: int,
    *,
    allow_cpu_for_sim: bool = False,
) -> tuple[Any, Any, int] | None:
    """Sublayers 0..91 (`update is not None`): return `(in_view, out_view, pin_bytes)` with `in_view.data_ptr() == out_view.data_ptr() == P_streams.data_ptr()`."""
    if not _can_pin_streams_tensor(streams, hidden_size, allow_cpu_for_sim=allow_cpu_for_sim):
        return None
    ensure_persisting_l2_configured(streams.device)
    m, width = int(streams.shape[0]), int(streams.shape[1])
    arena = get_or_alloc_pinned_streams_arena(streams.device, width)
    pinned_view = arena[:m]
    pin_bytes = m * width * 4
    s_ptr = int(streams.data_ptr())
    p_ptr = int(pinned_view.data_ptr())
    dkey = _device_key(streams.device)

    if s_ptr == p_ptr:
        pass
    elif _PINNED_ACTIVE_PASS.get(dkey) == (s_ptr, m, width):
        # Armed by Block 0 `update is None` -> `P_streams[:m]` already holds exact Block-0 streams in L2!
        _PINNED_ACTIVE_PASS[dkey] = None
    else:
        # Standalone caller without Block 0 `update is None`: seed `P_streams[:m]` first so consumer still runs 100% in-place!
        _launch_copy_and_pin_streams(streams, pinned_view, pin_bytes)
        _PINNED_STATS["external_seed_copies"] += 1

    _PINNED_STATS["inplace_sublayer_launches"] += 1
    _mark_l2_prefetcher_persist_dirty(streams.device)
    return (pinned_view, pinned_view, pin_bytes)


_LOCAL_WR_STATS: dict[str, int] = {
    "aot_local_read_only_launches": 0,
    "aot_local_write_read_inplace_launches": 0,
    "aot_local_write_read_outofplace_launches": 0,
    "aot_local_write_only_launches": 0,
}

_TRUNK_PROLOGUE_STATS: dict[str, int] = {
    "fused_2kernel_launches": 0,
    "pinned_seed_launches": 0,
    "dynamic_seed_launches": 0,
    "fallback_launches": 0,
}


def clear_local_wideresidual_stats() -> None:
    for k in _LOCAL_WR_STATS:
        _LOCAL_WR_STATS[k] = 0


def get_local_wideresidual_stats() -> dict[str, int]:
    return dict(_LOCAL_WR_STATS)


def clear_trunk_prologue_stats() -> None:
    for k in _TRUNK_PROLOGUE_STATS:
        _TRUNK_PROLOGUE_STATS[k] = 0


def get_trunk_prologue_stats() -> dict[str, int]:
    return dict(_TRUNK_PROLOGUE_STATS)


def _empty_quant_placeholders(device: Any) -> tuple[Any, Any]:
    q_dtype = getattr(torch, "float8_e4m3fn", torch.uint8)
    return (
        torch.empty((0,), dtype=q_dtype, device=device),
        torch.empty((0,), dtype=torch.uint8, device=device),
    )


def _is_custom_non_vllm_fallback(fallback_op: Callable[..., Any] | None) -> bool:
    if fallback_op is None:
        return False
    mod_name = str(getattr(fallback_op, "__module__", "") or "")
    return not mod_name.startswith("vllm.")


def launch_local_wideresidual_h5632(
    streams: Any,
    *,
    update: Any = None,
    extra_update: Any = None,
    write_logit: Any = None,
    retention_logit: Any = None,
    max_forget: float = 0.0,
    read_logit1: Any = None,
    weight1: Any = None,
    eps1: float = 1e-5,
    store_normed1: bool = True,
    read_logit2: Any = None,
    weight2: Any = None,
    eps2: float = 1e-5,
    store_normed2: bool = False,
    new_streams_out: Any = None,
    inplace: bool = False,
    pin_streams_bytes: int = 0,
    allow_cpu_for_sim: bool = False,
) -> tuple[Any, Any, Any] | None:
    """Launch AoT `frwr_local_wideresidual_h5632_kernel` (`ABI v5`, `704` threads, `H = 5632`)."""
    if not is_aot_local_wideresidual_enabled() or torch is None:
        return None
    if not isinstance(streams, torch.Tensor) or streams.ndim != 2:
        return None
    if streams.dtype != torch.float32 or not streams.is_contiguous():
        return None
    m, width = int(streams.shape[0]), int(streams.shape[1])
    if m <= 0 or width != 3 * 5632:
        return None
    if allow_cpu_for_sim or _COMM_OVERRIDE_FOR_TESTS is not None:
        allow_cpu_for_sim = True
    if not (streams.is_cuda or (allow_cpu_for_sim and load_fused_roce_wr_lib() is not None)):
        return None
    import sys as _sys

    envs_mod = _sys.modules.get("vllm.envs")
    if envs_mod is not None and bool(getattr(envs_mod, "VLLM_BATCH_INVARIANT", False)):
        return None

    lib = load_fused_roce_wr_lib()
    if lib is None or _FRWR_ABI_LOADED < 5:
        return None

    has_update = update is not None
    if has_update:
        if (
            not isinstance(update, torch.Tensor)
            or update.dtype != torch.bfloat16
            or not update.is_contiguous()
            or tuple(update.shape) != (m, 5632)
            or not isinstance(write_logit, torch.Tensor)
            or write_logit.dtype != torch.float32
            or not write_logit.is_contiguous()
            or tuple(write_logit.shape) != (3,)
            or not isinstance(retention_logit, torch.Tensor)
            or retention_logit.dtype != torch.float32
            or not retention_logit.is_contiguous()
            or tuple(retention_logit.shape) != (3,)
        ):
            return None
        if extra_update is not None and (
            not isinstance(extra_update, torch.Tensor)
            or extra_update.dtype != torch.bfloat16
            or not extra_update.is_contiguous()
            or tuple(extra_update.shape) != (m, 5632)
        ):
            return None
    elif extra_update is not None:
        return None

    do_read1 = bool(store_normed1)
    if do_read1:
        if (
            not isinstance(read_logit1, torch.Tensor)
            or read_logit1.dtype != torch.float32
            or not read_logit1.is_contiguous()
            or tuple(read_logit1.shape) != (3,)
            or not isinstance(weight1, torch.Tensor)
            or weight1.dtype != torch.bfloat16
            or not weight1.is_contiguous()
            or tuple(weight1.shape) != (5632,)
        ):
            return None

    read2 = read_logit2 is not None
    if read2:
        if (
            not isinstance(read_logit2, torch.Tensor)
            or read_logit2.dtype != torch.float32
            or not read_logit2.is_contiguous()
            or tuple(read_logit2.shape) != (3,)
            or not isinstance(weight2, torch.Tensor)
            or weight2.dtype != torch.bfloat16
            or not weight2.is_contiguous()
            or tuple(weight2.shape) != (5632,)
        ):
            return None

    dev = streams.device
    if new_streams_out is not None:
        eff_new_streams = new_streams_out
        new_streams_ptr = ctypes.c_void_p(eff_new_streams.data_ptr())
    elif inplace:
        eff_new_streams = streams
        new_streams_ptr = ctypes.c_void_p(streams.data_ptr()) if has_update else ctypes.c_void_p(0)
    elif has_update:
        eff_new_streams = torch.empty_like(streams, memory_format=torch.contiguous_format)
        new_streams_ptr = ctypes.c_void_p(eff_new_streams.data_ptr())
    else:
        eff_new_streams = streams.new_empty((0,))
        new_streams_ptr = ctypes.c_void_p(0)

    out1 = (
        torch.empty((m, 5632), dtype=torch.bfloat16, device=dev)
        if do_read1
        else torch.empty((0,), dtype=torch.bfloat16, device=dev)
    )
    do_store2 = bool(read2 and store_normed2)
    out2 = (
        torch.empty((m, 5632), dtype=torch.bfloat16, device=dev)
        if do_store2
        else torch.empty((0,), dtype=torch.bfloat16, device=dev)
    )

    enable_pdl = _pdl_flag_for_device(dev)
    st = ctypes.c_void_p(_stream_ptr(dev))
    rc = int(
        lib.frwr_local_wideresidual_h5632_launch(
            ctypes.c_void_p(streams.data_ptr()),
            ctypes.c_void_p(update.data_ptr()) if has_update else ctypes.c_void_p(0),
            ctypes.c_void_p(extra_update.data_ptr()) if extra_update is not None else ctypes.c_void_p(0),
            ctypes.c_void_p(write_logit.data_ptr()) if has_update else ctypes.c_void_p(0),
            ctypes.c_void_p(retention_logit.data_ptr()) if has_update else ctypes.c_void_p(0),
            ctypes.c_float(float(max_forget) if has_update else 0.0),
            ctypes.c_void_p(read_logit1.data_ptr()) if (do_read1 and read_logit1 is not None) else ctypes.c_void_p(0),
            ctypes.c_void_p(weight1.data_ptr()) if (do_read1 and weight1 is not None) else ctypes.c_void_p(0),
            ctypes.c_float(float(eps1) if do_read1 else 1e-5),
            1 if do_read1 else 0,
            ctypes.c_void_p(read_logit2.data_ptr()) if read2 else ctypes.c_void_p(0),
            ctypes.c_void_p(weight2.data_ptr()) if read2 else ctypes.c_void_p(0),
            ctypes.c_float(float(eps2) if read2 else 1e-5),
            1 if read2 else 0,
            1 if do_store2 else 0,
            new_streams_ptr,
            ctypes.c_void_p(out1.data_ptr()) if do_read1 else ctypes.c_void_p(0),
            ctypes.c_void_p(out2.data_ptr()) if do_store2 else ctypes.c_void_p(0),
            m,
            enable_pdl,
            st,
            ctypes.c_int64(int(pin_streams_bytes)),
        )
    )
    if rc != 0:
        raise RuntimeError(f"frwr_local_wideresidual_h5632_launch failed with CUDA error {rc}")

    if not has_update:
        _LOCAL_WR_STATS["aot_local_read_only_launches"] += 1
    elif not do_read1 and not read2:
        _LOCAL_WR_STATS["aot_local_write_only_launches"] += 1
    elif int(eff_new_streams.data_ptr()) == int(streams.data_ptr()):
        _LOCAL_WR_STATS["aot_local_write_read_inplace_launches"] += 1
    else:
        _LOCAL_WR_STATS["aot_local_write_read_outofplace_launches"] += 1
    return (eff_new_streams, out1, out2)


def _wide_read_uses_mxfp8_quant(read_spec: Any) -> bool:
    linear = getattr(read_spec, "linear", None)
    if linear is None:
        return False
    import sys as _sys

    qa_mod = _sys.modules.get("vllm.model_executor.layers.fusion.quant_activation")
    qu_mod = _sys.modules.get("vllm.model_executor.layers.quantization.utils.quant_utils")
    if qa_mod is None or qu_mod is None:
        return False
    get_key = getattr(qa_mod, "get_input_quant_key", None)
    mxfp8_key = getattr(qu_mod, "kMxfp8Dynamic", None)
    if not callable(get_key) or mxfp8_key is None:
        return False
    with contextlib.suppress(Exception):
        return get_key(linear) == mxfp8_key
    return False


def try_local_wideresidual_h5632(
    streams: Any,
    reads: tuple[Any, ...],
    *,
    connection: Any = None,
    update: Any = None,
    extra_update: Any = None,
    inplace: bool = False,
    pin_streams_bytes: int = 0,
    allow_cpu_for_sim: bool = False,
) -> tuple[Any, tuple[tuple[Any, Any], ...]] | None:
    """High-level `WideRead` wrapper around `launch_local_wideresidual_h5632` (`len(reads) in {0, 1, 2}`)."""
    if len(reads) > 2:
        return None
    for rd in reads:
        if _wide_read_uses_mxfp8_quant(rd):
            return None
    if len(reads) == 0:
        if connection is None or update is None:
            return None
        res = launch_local_wideresidual_h5632(
            streams,
            update=update,
            extra_update=extra_update,
            write_logit=connection.write_logit,
            retention_logit=connection.retention_logit,
            max_forget=float(connection.max_forget),
            store_normed1=False,
            inplace=inplace,
            pin_streams_bytes=pin_streams_bytes,
            allow_cpu_for_sim=allow_cpu_for_sim,
        )
        if res is None:
            return None
        return (res[0], ())

    r0 = reads[0]
    norm0 = r0.norm
    eps0 = float(getattr(norm0, "variance_epsilon", getattr(norm0, "eps", 1e-5)))
    if len(reads) == 2:
        r1 = reads[1]
        norm1 = r1.norm
        rl2 = r1.readout.read_logit
        w2 = norm1.weight
        eps2 = float(getattr(norm1, "variance_epsilon", getattr(norm1, "eps", 1e-5)))
        sn2 = True
    else:
        rl2 = None
        w2 = None
        eps2 = 1e-5
        sn2 = False

    res = launch_local_wideresidual_h5632(
        streams,
        update=update if connection is not None else None,
        extra_update=extra_update if connection is not None else None,
        write_logit=connection.write_logit if connection is not None else None,
        retention_logit=connection.retention_logit if connection is not None else None,
        max_forget=float(connection.max_forget) if connection is not None else 0.0,
        read_logit1=r0.readout.read_logit,
        weight1=norm0.weight,
        eps1=eps0,
        store_normed1=True,
        read_logit2=rl2,
        weight2=w2,
        eps2=eps2,
        store_normed2=sn2,
        inplace=inplace,
        pin_streams_bytes=pin_streams_bytes,
        allow_cpu_for_sim=allow_cpu_for_sim,
    )
    if res is None:
        return None
    s_out, out1, out2 = res
    if len(reads) == 2:
        return (s_out, ((out1, out1), (out2, out2)))
    return (s_out, ((out1, out1),))


_IN_PINNED_FALLBACK = False


def try_pinned_wide_write_read_rms_norm(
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
    fallback_op: Callable[..., Any] | None = None,
    allow_cpu_for_sim: bool = False,
) -> Any | None:
    """Hook for `wide_residual._fused_wide_write_read_rms_norm` covering BOTH Block 0 (`update is None`) and non-RoCE `write_and_read`."""
    global _IN_PINNED_FALLBACK
    if _IN_PINNED_FALLBACK or torch is None or weight is None:
        return None
    hidden_size = int(weight.shape[0])
    read2 = read_logit2 is not None
    can_pin = _can_pin_streams_tensor(
        streams, hidden_size, allow_cpu_for_sim=allow_cpu_for_sim
    )
    want_aot_local = (
        is_aot_local_wideresidual_enabled()
        and hidden_size == 5632
        and not quantize
        and not (read2 and quantize2)
        and not _is_custom_non_vllm_fallback(fallback_op)
    )

    if not can_pin:
        if want_aot_local:
            aot_unpinned = launch_local_wideresidual_h5632(
                streams,
                update=update,
                extra_update=extra_update,
                write_logit=write_logit,
                retention_logit=retention_logit,
                max_forget=max_forget,
                read_logit1=read_logit,
                weight1=weight,
                eps1=eps,
                store_normed1=store_normed,
                read_logit2=read_logit2,
                weight2=weight2,
                eps2=eps2,
                store_normed2=bool(read2 and store_normed2),
                inplace=False,
                pin_streams_bytes=0,
                allow_cpu_for_sim=allow_cpu_for_sim,
            )
            if aot_unpinned is not None:
                ns_u, out1_u, out2_u = aot_unpinned
                eq_u, es_u = _empty_quant_placeholders(streams.device)
                return (ns_u, out1_u, eq_u, es_u, out2_u, eq_u, es_u)
        return None

    if want_aot_local:
        if update is None:
            ensure_persisting_l2_configured(streams.device)
            m, width = int(streams.shape[0]), int(streams.shape[1])
            arena = get_or_alloc_pinned_streams_arena(streams.device, width)
            pinned_view = arena[:m]
            pin_bytes = m * width * 4
            aot_b0 = launch_local_wideresidual_h5632(
                streams,
                update=None,
                read_logit1=read_logit,
                weight1=weight,
                eps1=eps,
                store_normed1=store_normed,
                read_logit2=read_logit2,
                weight2=weight2,
                eps2=eps2,
                store_normed2=bool(read2 and store_normed2),
                new_streams_out=pinned_view,
                pin_streams_bytes=pin_bytes,
                allow_cpu_for_sim=allow_cpu_for_sim,
            )
            if aot_b0 is not None:
                _PINNED_ACTIVE_PASS[_device_key(streams.device)] = (
                    int(streams.data_ptr()),
                    m,
                    width,
                )
                _PINNED_STATS["block0_pin_copies"] += 1
                _mark_l2_prefetcher_persist_dirty(streams.device)
                _, out1_b0, out2_b0 = aot_b0
                eq_0, es_0 = _empty_quant_placeholders(streams.device)
                return (
                    streams.new_empty((0,)),
                    out1_b0,
                    eq_0,
                    es_0,
                    out2_b0,
                    eq_0,
                    es_0,
                )
        else:
            resolved_aot = resolve_inplace_pinned_streams(
                streams, hidden_size, allow_cpu_for_sim=allow_cpu_for_sim
            )
            if resolved_aot is not None:
                in_v, out_v, pin_b = resolved_aot
                aot_sub = launch_local_wideresidual_h5632(
                    in_v,
                    update=update,
                    extra_update=extra_update,
                    write_logit=write_logit,
                    retention_logit=retention_logit,
                    max_forget=max_forget,
                    read_logit1=read_logit,
                    weight1=weight,
                    eps1=eps,
                    store_normed1=store_normed,
                    read_logit2=read_logit2,
                    weight2=weight2,
                    eps2=eps2,
                    store_normed2=bool(read2 and store_normed2),
                    new_streams_out=out_v,
                    pin_streams_bytes=pin_b,
                    allow_cpu_for_sim=allow_cpu_for_sim,
                )
                if aot_sub is not None:
                    _, out1_s, out2_s = aot_sub
                    eq_s, es_s = _empty_quant_placeholders(streams.device)
                    return (out_v, out1_s, eq_s, es_s, out2_s, eq_s, es_s)
                # Fallback path below consumes already-resolved `(in_v, out_v, pin_b)`:
                if fallback_op is None:
                    try:
                        from vllm.models.mistral.mistral_large5.nvidia import (
                            wide_residual as wr_mod,
                        )

                        fallback_op = getattr(
                            wr_mod._fused_wide_write_read_rms_norm,
                            "_spark_nemochonk_orig",
                            wr_mod._fused_wide_write_read_rms_norm,
                        )
                    except ImportError:
                        return None
                _IN_PINNED_FALLBACK = True
                try:
                    fb_outs_a = fallback_op(
                        in_v,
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
                finally:
                    _IN_PINNED_FALLBACK = False
                if int(fb_outs_a[0].data_ptr()) != int(out_v.data_ptr()):
                    out_v.copy_(fb_outs_a[0])
                return (out_v, *fb_outs_a[1:])

    if fallback_op is None:
        try:
            from vllm.models.mistral.mistral_large5.nvidia import wide_residual as wr_mod

            fallback_op = getattr(
                wr_mod._fused_wide_write_read_rms_norm,
                "_spark_nemochonk_orig",
                wr_mod._fused_wide_write_read_rms_norm,
            )
        except ImportError:
            return None

    if update is None:
        pinned_in = prepare_pinned_streams_for_read_only(
            streams, hidden_size, allow_cpu_for_sim=allow_cpu_for_sim
        )
        if pinned_in is None:
            return None
        _IN_PINNED_FALLBACK = True
        try:
            return fallback_op(
                pinned_in,
                None,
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
        finally:
            _IN_PINNED_FALLBACK = False

    resolved = resolve_inplace_pinned_streams(
        streams, hidden_size, allow_cpu_for_sim=allow_cpu_for_sim
    )
    if resolved is None:
        return None
    in_view, out_view, _pin_bytes = resolved

    # Run Triton kernel directly in-place on `P_streams[:M]` (`streams_ptr == new_streams_ptr == P_streams.data_ptr()`)
    # when `vllm...wide_residual` is loaded; otherwise run `fallback_op` and copy back in place for synthetic mocks:
    try:
        from vllm.models.mistral.mistral_large5.nvidia import wide_residual as wr_mod

        raw_outs = wr_mod._fused_wide_write_read_rms_norm_fake(
            in_view,
            None,  # avoid allocating throwaway empty_like(streams)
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
        _, out, q, scales, out2, q2, scales2 = raw_outs
        outputs = (out_view, out, q, scales, out2, q2, scales2)
        read2 = read_logit2 is not None
        rl2 = read_logit2 if read2 else read_logit
        w2 = weight2 if (read2 and weight2 is not None) else weight
        e2 = eps2 if read2 else eps
        sn2 = (read2 and store_normed2)
        qz2 = (read2 and quantize2)
        o2_k = out2 if sn2 else out
        q2_k = q2 if qz2 else q
        s2_k = scales2 if qz2 else scales

        num_tokens, width = int(in_view.shape[0]), int(in_view.shape[1])
        num_streams = width // hidden_size
        out_k = out if store_normed else in_view
        o2_kern = o2_k if sn2 else in_view
        q_k = q if quantize else in_view
        s_k = scales if quantize else in_view
        q2_kern = q2_k if qz2 else in_view
        s2_kern = s2_k if qz2 else in_view
        num_rows = (
            scales.numel() // (hidden_size // 32)
            if quantize
            else scales2.numel() // (hidden_size // 32)
            if qz2
            else num_tokens
        )
        block_size = wr_mod.triton.next_power_of_2(hidden_size)
        wr_mod._fused_wide_read_rms_norm_kernel[(num_rows,)](
            in_view,
            read_logit,
            weight,
            out_k,
            q_k,
            s_k,
            rl2,
            w2,
            o2_kern,
            q2_kern,
            s2_kern,
            update,
            update if extra_update is None else extra_update,
            write_logit,
            retention_logit,
            out_view,
            num_tokens,
            in_view.stride(0),
            out_k.stride(0),
            o2_kern.stride(0),
            update.stride(0),
            0 if extra_update is None else extra_update.stride(0),
            eps,
            e2,
            max_forget,
            NUM_STREAMS=num_streams,
            HIDDEN_SIZE=hidden_size,
            BLOCK_SIZE=block_size,
            STORE_NORMED=store_normed,
            QUANTIZE=quantize,
            READ2=read2,
            STORE_NORMED2=sn2,
            QUANTIZE2=qz2,
            WRITE=True,
            EXTRA_UPDATE=extra_update is not None,
            launch_pdl=wr_mod.current_platform.is_arch_support_pdl(),
            num_warps=min(max(block_size // 256, 4), 16),
            enable_fp_fusion=False,
        )
        return outputs
    except Exception:  # noqa: BLE001
        _IN_PINNED_FALLBACK = True
        try:
            fb_outs = fallback_op(
                in_view,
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
        finally:
            _IN_PINNED_FALLBACK = False
        if int(fb_outs[0].data_ptr()) != int(out_view.data_ptr()):
            out_view.copy_(fb_outs[0])
        return (out_view, *fb_outs[1:])


# ---------------------------------------------------------------------------
# Track 9B: Doorbell-Before-Fork `MistralLatentMoE` Overlap (`ABI v2`)
# ---------------------------------------------------------------------------

_HIGH_PRI_ROCE_STATE: dict[tuple[str, int], tuple[Any, Any, Any]] = {}
_ACTIVE_DOORBELL_OP: dict[tuple[str, int], tuple[Any, ...]] = {}
_DOORBELL_DEFAULT_AR_FN: Callable[[Any], Any] | None = None
_DOORBELL_CUSTOM_OPS_REGISTERED = False
_DOORBELL_STATS: dict[str, int] = {
    "direct_single_stream_ops": 0,
    "high_pri_roce_overlap_ops": 0,
    "sync_fallback_ops": 0,
}


def clear_doorbell_stats() -> None:
    for k in _DOORBELL_STATS:
        _DOORBELL_STATS[k] = 0


def get_doorbell_stats() -> dict[str, int]:
    return dict(_DOORBELL_STATS)


def can_use_sparknet_direct_doorbell(*, comm_override: Any = None) -> bool:
    """Return True when ABI v2 `sparknet_direct_stage_doorbell_launch` + `SparknetDirectHandle` are ready."""
    if not is_moe_doorbell_first_enabled() or torch is None:
        return False
    lib = load_fused_roce_wr_lib()
    if lib is None or _FRWR_ABI_LOADED < 2:
        return False
    comm = comm_override if comm_override is not None else _resolve_tp_sparknet_comm()
    if comm is None:
        return False
    return comm.direct_handle() is not None


def _get_high_pri_roce_stream_state(device: Any) -> tuple[Any, Any, Any]:
    dkey = _device_key(device)
    state = _HIGH_PRI_ROCE_STATE.get(dkey)
    if state is None:
        s_roce = torch.cuda.Stream(device=device, priority=-1)
        ev_exp = torch.cuda.Event(enable_timing=False)
        ev_done = torch.cuda.Event(enable_timing=False)
        state = (s_roce, ev_exp, ev_done)
        _HIGH_PRI_ROCE_STATE[dkey] = state
    return state


def launch_sparknet_direct_stage_doorbell(
    src_bf16: Any,
    *,
    comm_override: Any = None,
    allow_cpu_for_sim: bool = False,
) -> tuple[Any, Any, int] | None:
    """Stage `src_bf16` (`num_bf16_elems % 8 == 0`) into `send[seq & 1]` and ring `ctrl[0] = seq` (`~1.5 us`)."""
    if torch is None or not isinstance(src_bf16, torch.Tensor):
        return None
    if src_bf16.dtype != torch.bfloat16 or not src_bf16.is_contiguous():
        return None
    if not (src_bf16.is_cuda or allow_cpu_for_sim):
        return None
    num_elems = int(src_bf16.numel())
    if num_elems <= 0 or (num_elems & 7) != 0:
        return None
    lib = load_fused_roce_wr_lib()
    if lib is None or _FRWR_ABI_LOADED < 2:
        return None
    comm = comm_override if comm_override is not None else _resolve_tp_sparknet_comm()
    if comm is None:
        return None
    nbytes = num_elems * 2
    handle = comm.prepare_direct_op(nbytes)
    if handle is None:
        return None

    enable_pdl = _pdl_flag_for_device(src_bf16.device)
    st = ctypes.c_void_p(_stream_ptr(src_bf16.device))
    err = int(
        lib.sparknet_direct_stage_doorbell_launch(
            ctypes.c_void_p(handle.counters.data_ptr()),
            ctypes.c_uint64(int(handle.region_base)),
            ctypes.c_int64(int(handle.send_off)),
            ctypes.c_int64(int(handle.ctrl_off)),
            ctypes.c_int64(int(handle.slot_bytes)),
            int(handle.stage_idx),
            int(handle.rung_idx),
            int(handle.single_lane_max_bytes),
            ctypes.c_void_p(src_bf16.data_ptr()),
            ctypes.c_int64(num_elems),
            enable_pdl,
            st,
        )
    )
    if err != 0:
        comm.finish_direct_op()
        raise RuntimeError(f"sparknet_direct_stage_doorbell_launch failed with CUDA error {err}")
    return (comm, handle, nbytes)


def launch_sparknet_direct_wait_reduce_bf16(
    src_bf16: Any,
    *,
    comm: Any,
    handle: Any,
    out: Any = None,
) -> Any:
    """Wait for peer RDMA flags, perform `0-ULP` rank-ordered FP32 reduction into `out`, and release `counters[0]`."""
    lib = load_fused_roce_wr_lib()
    if lib is None or _FRWR_ABI_LOADED < 2:
        raise RuntimeError("ABI v2 libfused_roce_wideresidual.so is required for wait_reduce_bf16")
    dst = out if out is not None else torch.empty_like(src_bf16)
    num_elems = int(src_bf16.numel())
    enable_pdl = _pdl_flag_for_device(src_bf16.device)
    st = ctypes.c_void_p(_stream_ptr(src_bf16.device))
    err = int(
        lib.sparknet_direct_wait_reduce_bf16_launch(
            ctypes.c_void_p(handle.counters.data_ptr()),
            ctypes.c_uint64(int(handle.region_base)),
            ctypes.c_int64(int(handle.recv_off)),
            ctypes.c_int64(int(handle.flag_off)),
            ctypes.c_int64(int(handle.send_off)),
            ctypes.c_int64(int(handle.ctrl_off)),
            ctypes.c_int64(int(handle.slot_bytes)),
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
            ctypes.c_void_p(dst.data_ptr()),
            ctypes.c_int64(num_elems),
            enable_pdl,
            st,
        )
    )
    comm.finish_direct_op()
    if err != 0:
        fail_msg = None
        fail_fn = getattr(comm, "failure", None)
        if callable(fail_fn):
            with contextlib.suppress(Exception):
                fail_msg = fail_fn()
        raise RuntimeError(
            fail_msg or f"sparknet_direct_wait_reduce_bf16_launch failed with CUDA error {err}"
        )
    return dst


def launch_sparknet_direct_reduce_scatter_0ulp(
    full_2d: Any,
    *,
    num_tokens: int,
    tp_size: int,
    tp_rank: int,
    comm: Any = None,
    tile_shard: int = 0,
    double_slot: bool = True,
    out: Any = None,
    allow_cpu_for_sim: bool = False,
) -> Any | None:
    """AoT Zero-Copy DirectMesh Multi-Tile `0-ULP` `reduce_scatter` (`ABI v4`, `ROCE_MODE_EXCHANGE`)."""
    if torch is None or not isinstance(full_2d, torch.Tensor):
        return None
    if full_2d.ndim != 2 or full_2d.dtype != torch.bfloat16 or not full_2d.is_contiguous():
        return None
    if not (full_2d.is_cuda or allow_cpu_for_sim or _COMM_OVERRIDE_FOR_TESTS is not None):
        return None
    rows, width = int(full_2d.shape[0]), int(full_2d.shape[1])
    if rows != int(num_tokens) or rows <= 0 or width <= 0 or (width & 7) != 0:
        return None
    if tp_size <= 1 or tp_size > 8 or not (0 <= tp_rank < tp_size):
        return None

    lib = load_fused_roce_wr_lib()
    if lib is None or _FRWR_ABI_LOADED < 4:
        return None
    eff_comm = comm if comm is not None else _resolve_tp_sparknet_comm()
    if eff_comm is None:
        return None
    probe_h = eff_comm.direct_handle()
    if probe_h is None or int(probe_h.world) != tp_size or int(probe_h.rank) != tp_rank:
        return None

    slot_bytes = int(probe_h.slot_bytes)
    cap_bytes = min(slot_bytes, 2097152)
    row_bytes = width * 2
    m_shard = (num_tokens + tp_size - 1) // tp_size
    eff_tile_shard = int(tile_shard)
    if eff_tile_shard <= 0:
        raw_max_rows = cap_bytes // row_bytes
        if row_bytes == 5632 * 2 and cap_bytes >= 2097152:
            raw_max_rows = min(raw_max_rows, 184)
        eff_tile_shard = int(raw_max_rows // tp_size)
    eff_tile_shard = min(eff_tile_shard, m_shard)
    if eff_tile_shard < 1:
        return None

    tile_total_bytes = tp_size * eff_tile_shard * row_bytes
    if tile_total_bytes <= 0 or tile_total_bytes > slot_bytes or (tile_total_bytes & 15) != 0:
        return None

    handle = eff_comm.prepare_direct_op(tile_total_bytes)
    if handle is None:
        return None

    dst = (
        out
        if out is not None
        else torch.empty((m_shard, width), dtype=torch.bfloat16, device=full_2d.device)
    )
    enable_pdl = _pdl_flag_for_device(full_2d.device)
    st = ctypes.c_void_p(_stream_ptr(full_2d.device))
    err = int(
        lib.sparknet_direct_reduce_scatter_0ulp_launch(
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
            ctypes.c_void_p(full_2d.data_ptr()),
            ctypes.c_void_p(dst.data_ptr()),
            int(num_tokens),
            int(width),
            int(eff_tile_shard),
            1 if bool(double_slot) else 0,
            enable_pdl,
            st,
        )
    )
    eff_comm.finish_direct_op()
    if err != 0:
        fail_msg = None
        fail_fn = getattr(eff_comm, "failure", None)
        if callable(fail_fn):
            with contextlib.suppress(Exception):
                fail_msg = fail_fn()
        raise RuntimeError(
            fail_msg or f"sparknet_direct_reduce_scatter_0ulp_launch failed with CUDA error {err}"
        )
    return dst


def launch_sparknet_direct_column_alltoall_0ulp(
    local_in: Any,
    *,
    num_tokens: int,
    tp_size: int,
    tp_rank: int,
    comm: Any = None,
    out: Any = None,
    allow_cpu_for_sim: bool = False,
) -> Any | None:
    """`1 / tp_size` Column-Sliced DirectMesh Transpose (`ABI v4`, `[m_shard, tp_size * col_shard] -> [num_tokens, col_shard]`)."""
    if torch is None or not isinstance(local_in, torch.Tensor):
        return None
    if local_in.ndim != 2 or local_in.dtype != torch.bfloat16 or not local_in.is_contiguous():
        return None
    if not (local_in.is_cuda or allow_cpu_for_sim or _COMM_OVERRIDE_FOR_TESTS is not None):
        return None
    if tp_size <= 1 or tp_size > 8 or not (0 <= tp_rank < tp_size) or num_tokens <= 0:
        return None
    m_shard, total_cols = int(local_in.shape[0]), int(local_in.shape[1])
    expected_m_shard = (int(num_tokens) + tp_size - 1) // tp_size
    if m_shard != expected_m_shard or total_cols <= 0 or (total_cols % tp_size) != 0:
        return None
    col_shard = total_cols // tp_size
    if col_shard <= 0 or (col_shard & 7) != 0:
        return None

    lib = load_fused_roce_wr_lib()
    if lib is None or _FRWR_ABI_LOADED < 4:
        return None
    eff_comm = comm if comm is not None else _resolve_tp_sparknet_comm()
    if eff_comm is None:
        return None
    probe_h = eff_comm.direct_handle()
    if probe_h is None or int(probe_h.world) != tp_size or int(probe_h.rank) != tp_rank:
        return None

    slot_bytes = int(probe_h.slot_bytes)
    cap_bytes = min(slot_bytes, 2097152)
    slice_row_bytes = col_shard * 2
    max_tile_rows = cap_bytes // (tp_size * slice_row_bytes)
    if max_tile_rows < 1:
        return None
    tile_rows = min(m_shard, max_tile_rows)
    tile_total_bytes = tp_size * tile_rows * slice_row_bytes
    if tile_total_bytes <= 0 or tile_total_bytes > slot_bytes or (tile_total_bytes & 15) != 0:
        return None

    handle = eff_comm.prepare_direct_op(tile_total_bytes)
    if handle is None:
        return None

    dst = (
        out
        if out is not None
        else torch.empty(
            (int(num_tokens), col_shard),
            dtype=torch.bfloat16,
            device=local_in.device,
        )
    )
    enable_pdl = _pdl_flag_for_device(local_in.device)
    st = ctypes.c_void_p(_stream_ptr(local_in.device))
    err = int(
        lib.sparknet_direct_column_alltoall_0ulp_launch(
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
            ctypes.c_void_p(local_in.data_ptr()),
            ctypes.c_void_p(dst.data_ptr()),
            int(num_tokens),
            int(m_shard),
            int(col_shard),
            enable_pdl,
            st,
        )
    )
    eff_comm.finish_direct_op()
    if err != 0:
        fail_msg = None
        fail_fn = getattr(eff_comm, "failure", None)
        if callable(fail_fn):
            with contextlib.suppress(Exception):
                fail_msg = fail_fn()
        raise RuntimeError(
            fail_msg or f"sparknet_direct_column_alltoall_0ulp_launch failed with CUDA error {err}"
        )
    return dst


def _resolve_default_ar_fn() -> Callable[[Any], Any]:
    if _DOORBELL_DEFAULT_AR_FN is not None:
        return _DOORBELL_DEFAULT_AR_FN
    try:
        from vllm.distributed import tensor_model_parallel_all_reduce

        return tensor_model_parallel_all_reduce
    except ImportError:
        return lambda t: t  # noqa: E731


def _nemochonk_roce_doorbell_begin_impl(routed_partial: torch.Tensor) -> torch.Tensor:
    dkey = _device_key(routed_partial.device)
    if int(routed_partial.numel()) == 0:
        _ACTIVE_DOORBELL_OP[dkey] = ("noop", routed_partial)
        return routed_partial.new_empty((0,), dtype=torch.uint8)

    # Regime 1 (`1 <= M <= 682`, `nbytes <= 2 MiB`, `SparknetDirectHandle` available):
    # Stage into `send[seq & 1]` and ring `ctrl[0] = seq` directly on `S_main` (`0` side streams/events)!
    contig = routed_partial if routed_partial.is_contiguous() else routed_partial.contiguous()
    allow_cpu = _COMM_OVERRIDE_FOR_TESTS is not None
    staged = launch_sparknet_direct_stage_doorbell(contig, allow_cpu_for_sim=allow_cpu)
    if staged is not None:
        comm, handle, nbytes = staged
        _ACTIVE_DOORBELL_OP[dkey] = ("direct", comm, handle, contig, nbytes)
        _DOORBELL_STATS["direct_single_stream_ops"] += 1
        return routed_partial.new_empty((0,), dtype=torch.uint8)

    ar_fn = _resolve_default_ar_fn()
    # Regime 2 (`M > 682` eager prefill, `not is_current_stream_capturing()`):
    # Fork high-priority `S_roce` (`priority=-1`) + non-timing events + `record_stream(S_roce)`.
    if contig.is_cuda and not _is_capturing(contig.device):
        s_roce, ev_exp, ev_done = _get_high_pri_roce_stream_state(contig.device)
        s_main = torch.cuda.current_stream(contig.device)
        ev_exp.record(s_main)
        s_roce.wait_event(ev_exp)
        contig.record_stream(s_roce)
        with torch.cuda.stream(s_roce):
            reduced = ar_fn(contig)
        ev_done.record(s_roce)
        _ACTIVE_DOORBELL_OP[dkey] = ("pynccl_overlap", reduced, ev_done)
        _DOORBELL_STATS["high_pri_roce_overlap_ops"] += 1
        return routed_partial.new_empty((0,), dtype=torch.uint8)

    reduced_sync = ar_fn(contig)
    _ACTIVE_DOORBELL_OP[dkey] = ("sync_done", reduced_sync)
    _DOORBELL_STATS["sync_fallback_ops"] += 1
    return routed_partial.new_empty((0,), dtype=torch.uint8)


def _nemochonk_roce_doorbell_begin_fake(routed_partial: torch.Tensor) -> torch.Tensor:
    return routed_partial.new_empty((0,), dtype=torch.uint8)


def _nemochonk_roce_doorbell_end_impl(
    routed_partial: torch.Tensor,
    shared_output: torch.Tensor,
    tok: torch.Tensor,
) -> torch.Tensor:
    del shared_output, tok
    dkey = _device_key(routed_partial.device)
    state = _ACTIVE_DOORBELL_OP.pop(dkey, None)
    if state is None:
        return _resolve_default_ar_fn()(routed_partial)
    kind = state[0]
    if kind == "direct":
        _, comm, handle, contig, _nbytes = state
        out = launch_sparknet_direct_wait_reduce_bf16(contig, comm=comm, handle=handle)
        return out.reshape(routed_partial.shape)
    if kind == "pynccl_overlap":
        _, reduced, ev_done = state
        torch.cuda.current_stream(routed_partial.device).wait_event(ev_done)
        return reduced.reshape(routed_partial.shape)
    return state[1].reshape(routed_partial.shape)


def _nemochonk_roce_doorbell_end_fake(
    routed_partial: torch.Tensor,
    shared_output: torch.Tensor,
    tok: torch.Tensor,
) -> torch.Tensor:
    del shared_output, tok
    return torch.empty_like(routed_partial)


if torch is not None and hasattr(torch, "library") and hasattr(torch.library, "custom_op"):

    @torch.library.custom_op(
        "spark_nemochonk::nemochonk_roce_doorbell_begin", mutates_args=()
    )
    def _sn_roce_doorbell_begin_op(routed_partial: torch.Tensor) -> torch.Tensor:
        return _nemochonk_roce_doorbell_begin_impl(routed_partial)

    @_sn_roce_doorbell_begin_op.register_fake
    def _sn_roce_doorbell_begin_fake(routed_partial: torch.Tensor) -> torch.Tensor:
        return _nemochonk_roce_doorbell_begin_fake(routed_partial)

    @torch.library.custom_op(
        "spark_nemochonk::nemochonk_roce_doorbell_end", mutates_args=()
    )
    def _sn_roce_doorbell_end_op(
        routed_partial: torch.Tensor,
        shared_output: torch.Tensor,
        tok: torch.Tensor,
    ) -> torch.Tensor:
        return _nemochonk_roce_doorbell_end_impl(routed_partial, shared_output, tok)

    @_sn_roce_doorbell_end_op.register_fake
    def _sn_roce_doorbell_end_fake(
        routed_partial: torch.Tensor,
        shared_output: torch.Tensor,
        tok: torch.Tensor,
    ) -> torch.Tensor:
        return _nemochonk_roce_doorbell_end_fake(routed_partial, shared_output, tok)

else:  # pragma: no cover
    _sn_roce_doorbell_begin_op = None
    _sn_roce_doorbell_end_op = None


def ensure_doorbell_custom_ops_registered() -> bool:
    """Idempotently register `torch.ops.vllm.nemochonk_roce_doorbell_{begin,end}` when `vllm` is available."""
    global _DOORBELL_CUSTOM_OPS_REGISTERED
    if _DOORBELL_CUSTOM_OPS_REGISTERED:
        return True
    if torch is None:
        return False
    try:
        from vllm.utils.torch_utils import direct_register_custom_op
    except ImportError:
        return _sn_roce_doorbell_begin_op is not None

    if not hasattr(getattr(torch.ops, "vllm", None), "nemochonk_roce_doorbell_begin"):
        direct_register_custom_op(
            op_name="nemochonk_roce_doorbell_begin",
            op_func=_nemochonk_roce_doorbell_begin_impl,
            fake_impl=_nemochonk_roce_doorbell_begin_fake,
        )
    if not hasattr(getattr(torch.ops, "vllm", None), "nemochonk_roce_doorbell_end"):
        direct_register_custom_op(
            op_name="nemochonk_roce_doorbell_end",
            op_func=_nemochonk_roce_doorbell_end_impl,
            fake_impl=_nemochonk_roce_doorbell_end_fake,
        )
    _DOORBELL_CUSTOM_OPS_REGISTERED = True
    return True


def set_doorbell_default_ar_fn(ar_fn: Callable[[Any], Any] | None) -> None:
    global _DOORBELL_DEFAULT_AR_FN
    if ar_fn is not None:
        _DOORBELL_DEFAULT_AR_FN = ar_fn


def roce_doorbell_begin_op(
    routed_partial: Any,
    *,
    ar_fn: Callable[[Any], Any] | None = None,
) -> Any:
    global _DOORBELL_DEFAULT_AR_FN
    if ar_fn is not None and _DOORBELL_DEFAULT_AR_FN is not ar_fn:
        _DOORBELL_DEFAULT_AR_FN = ar_fn
    vllm_ns = getattr(torch.ops, "vllm", None) if torch is not None else None
    if vllm_ns is not None and hasattr(vllm_ns, "nemochonk_roce_doorbell_begin"):
        return vllm_ns.nemochonk_roce_doorbell_begin(routed_partial)
    if _sn_roce_doorbell_begin_op is not None:
        return torch.ops.spark_nemochonk.nemochonk_roce_doorbell_begin(routed_partial)
    return _nemochonk_roce_doorbell_begin_impl(routed_partial)


def roce_doorbell_end_op(
    routed_partial: Any,
    shared_output: Any,
    tok: Any,
) -> Any:
    vllm_ns = getattr(torch.ops, "vllm", None) if torch is not None else None
    if vllm_ns is not None and hasattr(vllm_ns, "nemochonk_roce_doorbell_end"):
        return vllm_ns.nemochonk_roce_doorbell_end(routed_partial, shared_output, tok)
    if _sn_roce_doorbell_end_op is not None:
        return torch.ops.spark_nemochonk.nemochonk_roce_doorbell_end(
            routed_partial, shared_output, tok
        )
    return _nemochonk_roce_doorbell_end_impl(routed_partial, shared_output, tok)


def run_high_priority_roce_overlap(
    routed_partial: Any,
    ffn_input: Any,
    shared_experts_fn: Callable[[Any], Any],
    ar_fn: Callable[[Any], Any],
) -> tuple[Any, Any]:
    """Regime 2 (`M > 682` eager prefill): ring NCCL IB doorbells on `priority=-1` `S_roce` while `shared_experts` runs on `S_main`."""
    if (
        torch is None
        or not isinstance(routed_partial, torch.Tensor)
        or not routed_partial.is_cuda
        or _is_capturing(routed_partial.device)
    ):
        reduced = ar_fn(routed_partial)
        shared_out = shared_experts_fn(ffn_input)
        return reduced, shared_out

    s_roce, ev_exp, ev_done = _get_high_pri_roce_stream_state(routed_partial.device)
    s_main = torch.cuda.current_stream(routed_partial.device)
    ev_exp.record(s_main)
    s_roce.wait_event(ev_exp)
    routed_partial.record_stream(s_roce)
    with torch.cuda.stream(s_roce):
        reduced = ar_fn(routed_partial)
    ev_done.record(s_roce)
    _DOORBELL_STATS["high_pri_roce_overlap_ops"] += 1

    shared_out = shared_experts_fn(ffn_input)
    s_main.wait_event(ev_done)
    return reduced, shared_out


# ---------------------------------------------------------------------------
# Track 10A-1 & 10A-2: Zero-Alloc Sentinel Handshake for Fused BF12 -> RoCE Doorbell
# ---------------------------------------------------------------------------

# Keyed by (dev_type, dev_idx, hidden_size) -> static contiguous `bf16[16, hidden_size]` sentinel tensor
_BF12_DOORBELL_SENTINEL_ARENA: dict[tuple[str, int, int], Any] = {}
# Keyed by (dev_type, dev_idx) -> (comm, handle, sentinel_ptr, stream_ptr, m_tokens, hidden_size)
_PENDING_BF12_ROCE_DOORBELL: dict[tuple[str, int], tuple[Any, Any, int, int, int, int]] = {}
_BF12_ROCE_DOORBELL_STATS: dict[str, int] = {
    "bf12_doorbell_producers": 0,
    "consumer_only_wr_launches": 0,
    "consumer_only_mtp_norm_launches": 0,
    "mtp_2kernel_norm_launches": 0,
    "fail_stop_errors": 0,
}


def clear_bf12_roce_doorbell_state() -> None:
    """Clear pending fused BF12->RoCE sentinel state and counters (for tests & resets)."""
    _BF12_DOORBELL_SENTINEL_ARENA.clear()
    _PENDING_BF12_ROCE_DOORBELL.clear()
    for k in _BF12_ROCE_DOORBELL_STATS:
        _BF12_ROCE_DOORBELL_STATS[k] = 0


def get_bf12_roce_doorbell_stats() -> dict[str, int]:
    return dict(_BF12_ROCE_DOORBELL_STATS)


def has_pending_bf12_roce_doorbell(device: Any = None) -> bool:
    dkey = _device_key(device if device is not None else "cuda")
    return dkey in _PENDING_BF12_ROCE_DOORBELL


def _get_or_alloc_bf12_doorbell_sentinel(device: Any, m: int, hidden_size: int) -> Any:
    if torch is None:
        raise RuntimeError("PyTorch is required for _BF12_DOORBELL_SENTINEL_ARENA")
    req_rows = max(128, int(m))
    dkey = _device_key(device)
    akey = (dkey[0], dkey[1], int(hidden_size))
    arena = _BF12_DOORBELL_SENTINEL_ARENA.get(akey)
    if arena is None or int(arena.shape[0]) < req_rows:
        arena = torch.empty((req_rows, int(hidden_size)), dtype=torch.bfloat16, device=device)
        _BF12_DOORBELL_SENTINEL_ARENA[akey] = arena
    return arena[: int(m)]


def begin_bf12_fused_roce_doorbell_op(
    device: Any,
    *,
    m: int,
    hidden_size: int,
    for_mtp_norm: bool = False,
    comm_override: Any = None,
    allow_cpu_for_sim: bool = False,
) -> tuple[Any, Any, Any, int, int] | None:
    """Prepare a zero-alloc fused `BF12 GEMV/TC -> send[seq & 1] + RDMA doorbell` operation.

    Returns `(comm, handle, sentinel_bf16_view, stream_ptr, enable_pdl)` when eligible
    (`VLLM_NEMOCHONK_BF12_FUSED_ROCE_DOORBELL=1`, `1 <= M <= bf12_fused_roce_doorbell_max_m()`
    clamped by `min(fused_roce_max_tokens(), slot_bytes // (2 * hidden_size))`, `tp_size == 3`,
    `frwr_abi_version() >= 3`, and `SparknetDirectHandle` active), else `None`.
    """
    if torch is None or not is_bf12_fused_roce_doorbell_enabled():
        return None
    if for_mtp_norm:
        if not is_mtp_fused_roce_norm_enabled() or int(hidden_size) != 5632:
            return None
    else:
        if not is_fused_roce_wideresidual_enabled():
            return None
    if hidden_size <= 0 or hidden_size > 8192 or (hidden_size % 16) != 0:
        return None
    max_m_cfg = min(bf12_fused_roce_doorbell_max_m(), fused_roce_max_tokens())
    if m < 1 or m > max_m_cfg:
        return None

    dev = torch.device(device) if not isinstance(device, torch.device) else device
    if dev.type != "cuda" and not (allow_cpu_for_sim or _COMM_OVERRIDE_FOR_TESTS is not None):
        return None
    with contextlib.suppress(Exception):
        import vllm.envs as envs

        if bool(getattr(envs, "VLLM_BATCH_INVARIANT", False)):
            return None

    dkey = _device_key(dev)
    if dkey in _PENDING_BF12_ROCE_DOORBELL:
        _BF12_ROCE_DOORBELL_STATS["fail_stop_errors"] += 1
        stale = _PENDING_BF12_ROCE_DOORBELL.pop(dkey)
        with contextlib.suppress(Exception):
            stale[0].finish_direct_op()
        raise RuntimeError(
            f"Unconsumed fused BF12->RoCE doorbell sentinel detected on {dkey} "
            f"(expected consumer for M={stale[4]}, H={stale[5]}, stream={stale[3]})!"
        )

    lib = load_fused_roce_wr_lib()
    if lib is None or _FRWR_ABI_LOADED < 3:
        return None
    comm = comm_override if comm_override is not None else _resolve_tp_sparknet_comm()
    if comm is None:
        return None
    probe_h = comm.direct_handle()
    if probe_h is None or int(probe_h.world) != 3:
        return None
    slot_bytes = int(getattr(probe_h, "slot_bytes", 0) or 0)
    slot_max_m = slot_bytes // (2 * int(hidden_size)) if slot_bytes > 0 else 0
    if m > min(max_m_cfg, slot_max_m):
        return None

    nbytes = int(m) * int(hidden_size) * 2
    handle = comm.prepare_direct_op(nbytes)
    if handle is None:
        return None
    if int(handle.world) != 3:
        comm.finish_direct_op()
        return None

    sentinel = _get_or_alloc_bf12_doorbell_sentinel(dev, int(m), int(hidden_size))
    stream_ptr = _stream_ptr(dev)
    enable_pdl = _pdl_flag_for_device(dev)
    return (comm, handle, sentinel, stream_ptr, enable_pdl)


def commit_bf12_fused_roce_doorbell_op(
    device: Any,
    *,
    comm: Any,
    handle: Any,
    sentinel: Any,
    stream_ptr: int,
    m: int,
    hidden_size: int,
) -> Any:
    """Arm the pending `(stream_ptr, M, H, sentinel_ptr)` token right after `bf12ug_gemv_*_v5` rings `ctrl[0]`."""
    dkey = _device_key(device)
    _PENDING_BF12_ROCE_DOORBELL[dkey] = (
        comm,
        handle,
        int(sentinel.data_ptr()),
        int(stream_ptr),
        int(m),
        int(hidden_size),
    )
    _BF12_ROCE_DOORBELL_STATS["bf12_doorbell_producers"] += 1
    return sentinel


def abort_bf12_fused_roce_doorbell_op(comm: Any) -> None:
    """Cleanly release `prepare_direct_op` if the producer kernel failed before ringing the doorbell."""
    with contextlib.suppress(Exception):
        comm.finish_direct_op()


def _pop_and_validate_pending_bf12_doorbell(
    *,
    device: Any,
    update: Any,
    expected_m: int,
    expected_h: int,
) -> tuple[Any, Any] | None:
    """Pop pending BF12->RoCE token on `device` with strict fail-stop `(stream_ptr, M, H, sentinel_ptr)` checks."""
    dkey = _device_key(device)
    pending = _PENDING_BF12_ROCE_DOORBELL.pop(dkey, None)
    if pending is None:
        return None
    p_comm, p_handle, p_sentinel_ptr, p_stream_ptr, p_m, p_h = pending
    cur_stream_ptr = _stream_ptr(device)
    upd_ptr = int(update.data_ptr()) if (torch is not None and isinstance(update, torch.Tensor)) else -1
    if (
        cur_stream_ptr != p_stream_ptr
        or int(expected_m) != p_m
        or int(expected_h) != p_h
        or upd_ptr != p_sentinel_ptr
    ):
        _BF12_ROCE_DOORBELL_STATS["fail_stop_errors"] += 1
        with contextlib.suppress(Exception):
            p_comm.finish_direct_op()
        raise RuntimeError(
            "Fail-stop fused BF12->RoCE doorbell token mismatch: "
            f"producer=(stream={p_stream_ptr}, M={p_m}, H={p_h}, ptr={p_sentinel_ptr:#x}) vs "
            f"consumer=(stream={cur_stream_ptr}, M={expected_m}, H={expected_h}, ptr={upd_ptr:#x})"
        )
    return (p_comm, p_handle)


# ---------------------------------------------------------------------------
# Fused SparkNet RoCE + 3-Stream FP32 WideResidual + Dual RMSNorm (`ABI v1/v2/v3`)
# ---------------------------------------------------------------------------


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
    """Verify AoT `.so` + `SparknetDirectHandle` readiness & configure persisting L2 before model layer construction."""
    if num_streams != 3 or not is_fused_roce_wideresidual_enabled():
        return False
    lib = load_fused_roce_wr_lib()
    comm = _resolve_tp_sparknet_comm()
    handle = comm.direct_handle() if comm is not None else None
    if lib is None or handle is None:
        return False
    if is_l2_pin_streams_enabled() and torch is not None and torch.cuda.is_available():
        dev = torch.device("cuda", torch.cuda.current_device())
        ensure_persisting_l2_configured(dev)
        if l2_pin_streams_max_tokens() > 0:
            get_or_alloc_pinned_streams_arena(dev, hidden_size * num_streams)
    ensure_doorbell_custom_ops_registered()
    ensure_trunk_prologue_custom_op_registered()
    logger.info(
        "Initialized fused SM121 SparkNet RoCE + 3-stream FP32 WideResidual + dual RMSNorm "
        "(abi=%d, world=%d, rank=%d, hidden=%d, streams=%d, ring4=%s, lanes=%d, pdl=%s, "
        "max_tokens=%d, doorbell_first=%s, l2_pin_streams=%s@%dtok/%gMiB).",
        _FRWR_ABI_LOADED,
        int(handle.world),
        int(handle.rank),
        int(hidden_size),
        int(num_streams),
        bool(handle.ring4),
        int(handle.lanes),
        is_fused_roce_pdl_enabled(),
        fused_roce_max_tokens(),
        is_moe_doorbell_first_enabled(),
        is_l2_pin_streams_enabled(),
        l2_pin_streams_max_tokens(),
        l2_persist_limit_mb(),
    )
    return True


def _default_alloc_wr_outputs(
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
) -> tuple[Any, ...]:
    del extra_update, write_logit, retention_logit, max_forget, read_logit, eps
    del quantize, weight2, eps2, quantize2
    dev = streams.device
    m = int(streams.shape[0])
    h = int(weight.shape[0])
    empty_bf16 = torch.empty((0,), dtype=torch.bfloat16, device=dev)
    empty_f32 = torch.empty((0,), dtype=torch.float32, device=dev)
    new_s = torch.empty_like(streams) if update is not None else empty_f32
    out1 = torch.empty((m, h), dtype=torch.bfloat16, device=dev) if store_normed else empty_bf16
    read2 = read_logit2 is not None
    out2 = (
        torch.empty((m, h), dtype=torch.bfloat16, device=dev)
        if (read2 and store_normed2)
        else empty_bf16
    )
    return (new_s, out1, empty_bf16, empty_f32, out2, empty_bf16, empty_f32)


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
    alloc_outputs_fn: Any = None,
    comm_override: Any = None,
    allow_cpu_for_sim: bool = False,
) -> Any | None:
    """Execute fused SparkNet RoCE all-reduce + FP32 3-stream WideResidual + dual RMSNorm, or return None to fall back."""
    pending_dev = getattr(streams, "device", getattr(update, "device", None))
    has_pending = (
        torch is not None
        and pending_dev is not None
        and has_pending_bf12_roce_doorbell(pending_dev)
    )
    if allow_cpu_for_sim or _COMM_OVERRIDE_FOR_TESTS is not None:
        allow_cpu_for_sim = True

    def _fail_stop_if_pending(reason: str) -> None:
        if has_pending and pending_dev is not None:
            dkey = _device_key(pending_dev)
            stale = _PENDING_BF12_ROCE_DOORBELL.pop(dkey, None)
            _BF12_ROCE_DOORBELL_STATS["fail_stop_errors"] += 1
            if stale is not None:
                with contextlib.suppress(Exception):
                    stale[0].finish_direct_op()
            raise RuntimeError(
                f"Fail-stop: fused BF12->RoCE doorbell already in flight on {dkey}, "
                f"cannot decline WideResidual consumer ({reason})!"
            )

    if not is_fused_roce_wideresidual_enabled() or torch is None:
        _fail_stop_if_pending("fused_roce_wideresidual disabled")
        return None
    if alloc_outputs_fn is None:
        alloc_outputs_fn = _default_alloc_wr_outputs
    if update is None or write_logit is None or retention_logit is None:
        _fail_stop_if_pending("missing update/write_logit/retention_logit")
        return None
    read2 = read_logit2 is not None
    if quantize or (read2 and quantize2):
        _fail_stop_if_pending("quantize requested")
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
        _fail_stop_if_pending(f"invalid geometry M={num_tokens}, H={hidden_size}, width={width}")
        return None

    if (
        not (streams.is_cuda or allow_cpu_for_sim)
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
        _fail_stop_if_pending("dtype/contiguity/shape check failed")
        return None

    if extra_update is not None and (
        extra_update.dtype != torch.bfloat16
        or not extra_update.is_contiguous()
        or tuple(extra_update.shape) != (num_tokens, hidden_size)
    ):
        _fail_stop_if_pending("extra_update check failed")
        return None

    if read2 and (
        weight2 is None
        or weight2.dtype != torch.bfloat16
        or not weight2.is_contiguous()
        or tuple(weight2.shape) != (hidden_size,)
        or read_logit2.dtype != torch.float32
        or not read_logit2.is_contiguous()
    ):
        _fail_stop_if_pending("read2 check failed")
        return None

    lib = load_fused_roce_wr_lib()
    if lib is None:
        _fail_stop_if_pending("libfused_roce_wideresidual unavailable")
        return None

    validated_doorbell = _pop_and_validate_pending_bf12_doorbell(
        device=streams.device,
        update=update,
        expected_m=num_tokens,
        expected_h=hidden_size,
    )
    if validated_doorbell is not None:
        if _FRWR_ABI_LOADED < 3:
            _BF12_ROCE_DOORBELL_STATS["fail_stop_errors"] += 1
            with contextlib.suppress(Exception):
                validated_doorbell[0].finish_direct_op()
            raise RuntimeError("ABI v3 libfused_roce_wideresidual.so required for consumer_only_launch")
        comm, handle = validated_doorbell
        consumer_only = True
    else:
        consumer_only = False
        comm = comm_override if comm_override is not None else _resolve_tp_sparknet_comm()
        if comm is None:
            return None
        nbytes = num_tokens * hidden_size * 2
        handle = comm.prepare_direct_op(nbytes)
        if handle is None:
            return None

    pinned = (
        resolve_inplace_pinned_streams(
            streams, hidden_size, allow_cpu_for_sim=allow_cpu_for_sim
        )
        if _FRWR_ABI_LOADED >= 2
        else None
    )
    if pinned is not None:
        in_streams, new_streams, pin_bytes = pinned
        raw_outputs = alloc_outputs_fn(
            in_streams,
            None,  # 0-byte placeholder for `new_streams`; `P_streams[:M]` is used in place!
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
        _, out1, q1, s1, out2, q2, s2 = raw_outputs
        outputs = (new_streams, out1, q1, s1, out2, q2, s2)
    else:
        in_streams = streams
        pin_bytes = 0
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

    enable_pdl = _pdl_flag_for_device(in_streams.device)
    st = ctypes.c_void_p(_stream_ptr(in_streams.device))

    if consumer_only:
        err = int(
            lib.fused_roce_wideresidual_consumer_only_launch(
                ctypes.c_void_p(handle.counters.data_ptr()),
                ctypes.c_uint64(int(handle.region_base)),
                ctypes.c_int64(int(handle.recv_off)),
                ctypes.c_int64(int(handle.flag_off)),
                ctypes.c_int64(int(handle.send_off)),
                ctypes.c_int64(int(handle.ctrl_off)),
                ctypes.c_int64(int(handle.slot_bytes)),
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
                ctypes.c_void_p(in_streams.data_ptr()),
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
                ctypes.c_int64(int(pin_bytes)),
            )
        )
        _BF12_ROCE_DOORBELL_STATS["consumer_only_wr_launches"] += 1
    else:
        base_args = (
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
            ctypes.c_void_p(in_streams.data_ptr()),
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
        if _FRWR_ABI_LOADED >= 2:
            err = int(
                lib.fused_roce_wideresidual_v2_launch(
                    *base_args,
                    ctypes.c_int64(int(pin_bytes)),
                )
            )
        else:
            err = int(lib.fused_roce_wideresidual_launch(*base_args))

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


def try_fused_roce_add_rmsnorm_h5632(
    update: Any,
    weight: Any,
    eps: float = 1e-5,
    *,
    residual: Any = None,
    store_residual_out: bool | None = None,
    comm_override: Any = None,
    allow_cpu_for_sim: bool = False,
) -> tuple[Any, Any | None] | None:
    """Track 10A-2 (`ABI v3`): Fused SparkNet RoCE `AllReduce` (+ optional `residual` add) + `704`-thread `RMSNorm(5632)`.

    Consumes either an already-staged `10A-1` fused `BF12` doorbell sentinel token
    (`fused_roce_add_rmsnorm_h5632_consumer_launch`, 1 kernel total!) or a raw `[M, 5632]`
    BF16 TP partial (`fused_roce_add_rmsnorm_h5632_launch`, 2 PDL-overlapped kernels).
    Returns `(norm_out, residual_out)` on success, or `None` to fall back cleanly.
    """
    pending_dev = getattr(update, "device", None)
    has_pending = (
        torch is not None
        and pending_dev is not None
        and has_pending_bf12_roce_doorbell(pending_dev)
    )
    if allow_cpu_for_sim or _COMM_OVERRIDE_FOR_TESTS is not None:
        allow_cpu_for_sim = True

    def _fail_stop_if_pending(reason: str) -> None:
        if has_pending and pending_dev is not None:
            dkey = _device_key(pending_dev)
            stale = _PENDING_BF12_ROCE_DOORBELL.pop(dkey, None)
            _BF12_ROCE_DOORBELL_STATS["fail_stop_errors"] += 1
            if stale is not None:
                with contextlib.suppress(Exception):
                    stale[0].finish_direct_op()
            raise RuntimeError(
                f"Fail-stop: fused BF12->RoCE doorbell already in flight on {dkey}, "
                f"cannot decline MTP RMSNorm consumer ({reason})!"
            )

    if not is_mtp_fused_roce_norm_enabled() or torch is None:
        _fail_stop_if_pending("mtp_fused_roce_norm disabled")
        return None
    if not isinstance(update, torch.Tensor) or not isinstance(weight, torch.Tensor):
        _fail_stop_if_pending("non-tensor inputs")
        return None
    if update.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        _fail_stop_if_pending("non-bf16 dtype")
        return None
    if not (update.is_cuda or allow_cpu_for_sim):
        _fail_stop_if_pending("non-cuda tensor")
        return None

    orig_shape = update.shape
    flat_upd = update if update.ndim == 2 else update.reshape(-1, orig_shape[-1])
    if not flat_upd.is_contiguous() or not weight.is_contiguous():
        _fail_stop_if_pending("non-contiguous tensor")
        return None
    m, h = int(flat_upd.shape[0]), int(flat_upd.shape[1])
    if h != 5632 or tuple(weight.shape) != (5632,) or m <= 0 or m > fused_roce_max_tokens():
        _fail_stop_if_pending(f"invalid shape M={m}, H={h}")
        return None

    flat_res: Any = None
    if residual is not None:
        if not isinstance(residual, torch.Tensor) or residual.dtype != torch.bfloat16:
            _fail_stop_if_pending("invalid residual dtype")
            return None
        flat_res = residual if residual.ndim == 2 else residual.reshape(-1, residual.shape[-1])
        if not flat_res.is_contiguous() or tuple(flat_res.shape) != (m, 5632):
            _fail_stop_if_pending("invalid residual shape/contiguity")
            return None

    lib = load_fused_roce_wr_lib()
    if lib is None or _FRWR_ABI_LOADED < 3:
        _fail_stop_if_pending("ABI v3 libfused_roce_wideresidual unavailable")
        return None

    validated_doorbell = _pop_and_validate_pending_bf12_doorbell(
        device=flat_upd.device,
        update=flat_upd,
        expected_m=m,
        expected_h=5632,
    )
    if validated_doorbell is not None:
        comm, handle = validated_doorbell
        consumer_only = True
    else:
        consumer_only = False
        comm = comm_override if comm_override is not None else _resolve_tp_sparknet_comm()
        if comm is None:
            return None
        handle = comm.prepare_direct_op(m * 5632 * 2)
        if handle is None:
            return None

    want_res_out = (residual is not None) if store_residual_out is None else bool(store_residual_out)
    norm_out_2d = torch.empty((m, 5632), dtype=torch.bfloat16, device=flat_upd.device)
    if want_res_out:
        res_out_2d = flat_res if flat_res is not None else torch.empty((m, 5632), dtype=torch.bfloat16, device=flat_upd.device)
        res_out_ptr = ctypes.c_void_p(res_out_2d.data_ptr())
    else:
        res_out_2d = None
        res_out_ptr = ctypes.c_void_p(0)

    res_in_ptr = ctypes.c_void_p(flat_res.data_ptr()) if flat_res is not None else ctypes.c_void_p(0)
    enable_pdl = _pdl_flag_for_device(flat_upd.device)
    st = ctypes.c_void_p(_stream_ptr(flat_upd.device))

    if consumer_only:
        err = int(
            lib.fused_roce_add_rmsnorm_h5632_consumer_launch(
                ctypes.c_void_p(handle.counters.data_ptr()),
                ctypes.c_uint64(int(handle.region_base)),
                ctypes.c_int64(int(handle.recv_off)),
                ctypes.c_int64(int(handle.flag_off)),
                ctypes.c_int64(int(handle.send_off)),
                ctypes.c_int64(int(handle.ctrl_off)),
                ctypes.c_int64(int(handle.slot_bytes)),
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
                res_in_ptr,
                res_out_ptr,
                ctypes.c_void_p(weight.data_ptr()),
                ctypes.c_float(float(eps)),
                ctypes.c_void_p(norm_out_2d.data_ptr()),
                m,
                enable_pdl,
                st,
            )
        )
        _BF12_ROCE_DOORBELL_STATS["consumer_only_mtp_norm_launches"] += 1
    else:
        err = int(
            lib.fused_roce_add_rmsnorm_h5632_launch(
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
                ctypes.c_void_p(flat_upd.data_ptr()),
                res_in_ptr,
                res_out_ptr,
                ctypes.c_void_p(weight.data_ptr()),
                ctypes.c_float(float(eps)),
                ctypes.c_void_p(norm_out_2d.data_ptr()),
                m,
                enable_pdl,
                st,
            )
        )
        _BF12_ROCE_DOORBELL_STATS["mtp_2kernel_norm_launches"] += 1

    comm.finish_direct_op()
    if err != 0:
        fail_msg = None
        fail_fn = getattr(comm, "failure", None)
        if callable(fail_fn):
            with contextlib.suppress(Exception):
                fail_msg = fail_fn()
        raise RuntimeError(
            fail_msg or f"fused_roce_add_rmsnorm_h5632 failed with CUDA error {err}"
        )

    norm_out = norm_out_2d if update.ndim == 2 else norm_out_2d.reshape(orig_shape)
    res_out = (
        None
        if res_out_2d is None
        else (res_out_2d if update.ndim == 2 else res_out_2d.reshape(orig_shape))
    )
    return (norm_out, res_out)


_REGISTERED_MTP_NORMS: dict[int, Callable[[], Any]] = {}
_MTP_ROCE_NORM_CUSTOM_OPS_REGISTERED = False


def register_mtp_roce_norm_module(norm_mod: Any) -> int:
    import weakref as _weakref

    nid = id(norm_mod)
    try:
        _REGISTERED_MTP_NORMS[nid] = _weakref.ref(norm_mod)
    except TypeError:
        _REGISTERED_MTP_NORMS[nid] = lambda _n=norm_mod: _n
    return nid


def _apply_registered_mtp_roce_rmsnorm_impl(
    update: Any,
    residual: Any | None,
    norm_id: int,
    tp_size: int,
    store_residual: bool,
) -> tuple[Any, Any]:
    ref = _REGISTERED_MTP_NORMS.get(int(norm_id))
    norm_mod = ref() if ref is not None else None
    if norm_mod is None:
        raise RuntimeError(f"unregistered MTP RMSNorm module id {norm_id}")
    weight = getattr(norm_mod, "weight", None)
    eps = float(getattr(norm_mod, "variance_epsilon", getattr(norm_mod, "eps", 1e-5)))

    if isinstance(weight, torch.Tensor):
        fused = try_fused_roce_add_rmsnorm_h5632(
            update,
            weight,
            eps,
            residual=residual,
            store_residual_out=store_residual,
            allow_cpu_for_sim=not update.is_cuda,
        )
        if fused is not None:
            norm_out, res_out = fused
            return (norm_out, res_out)

    red = _resolve_default_ar_fn()(update) if int(tp_size) > 1 else update
    if residual is None:
        norm_out = norm_mod(red)
        if not store_residual:
            return (norm_out, None)
        res_new = red.clone() if red is update else red
        return (norm_out, res_new)
    if store_residual:
        out_pair = norm_mod(red, residual)
        if isinstance(out_pair, tuple):
            norm_out, res_out = out_pair
            if res_out is not residual:
                residual.copy_(res_out)
            return (norm_out, residual)
        residual.add_(red)
        norm_out = norm_mod(residual)
        return (norm_out, residual)
    res_sum = red + residual
    out_pair = norm_mod(res_sum)
    norm_out = out_pair[0] if isinstance(out_pair, tuple) else out_pair
    return (norm_out, None)


if torch is not None and hasattr(torch, "library") and hasattr(torch.library, "custom_op"):

    @torch.library.custom_op(
        "spark_nemochonk::nemochonk_mtp_roce_rmsnorm", mutates_args=()
    )
    def _sn_mtp_roce_rmsnorm_op(
        update: torch.Tensor,
        norm_id: int,
        tp_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        norm_out, res_out = _apply_registered_mtp_roce_rmsnorm_impl(
            update, None, norm_id, tp_size, True
        )
        assert res_out is not None
        return (norm_out, res_out)

    @_sn_mtp_roce_rmsnorm_op.register_fake
    def _sn_mtp_roce_rmsnorm_fake(
        update: torch.Tensor,
        norm_id: int,
        tp_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del norm_id, tp_size
        return (torch.empty_like(update), torch.empty_like(update))

    @torch.library.custom_op(
        "spark_nemochonk::nemochonk_mtp_roce_add_rmsnorm", mutates_args=("residual",)
    )
    def _sn_mtp_roce_add_rmsnorm_op(
        update: torch.Tensor,
        residual: torch.Tensor,
        norm_id: int,
        tp_size: int,
    ) -> torch.Tensor:
        norm_out, _ = _apply_registered_mtp_roce_rmsnorm_impl(
            update, residual, norm_id, tp_size, True
        )
        return norm_out

    @_sn_mtp_roce_add_rmsnorm_op.register_fake
    def _sn_mtp_roce_add_rmsnorm_fake(
        update: torch.Tensor,
        residual: torch.Tensor,
        norm_id: int,
        tp_size: int,
    ) -> torch.Tensor:
        del residual, norm_id, tp_size
        return torch.empty_like(update)

    @torch.library.custom_op(
        "spark_nemochonk::nemochonk_mtp_roce_add_rmsnorm_final", mutates_args=()
    )
    def _sn_mtp_roce_add_rmsnorm_final_op(
        update: torch.Tensor,
        residual: torch.Tensor,
        norm_id: int,
        tp_size: int,
    ) -> torch.Tensor:
        norm_out, _ = _apply_registered_mtp_roce_rmsnorm_impl(
            update, residual, norm_id, tp_size, False
        )
        return norm_out

    @_sn_mtp_roce_add_rmsnorm_final_op.register_fake
    def _sn_mtp_roce_add_rmsnorm_final_fake(
        update: torch.Tensor,
        residual: torch.Tensor,
        norm_id: int,
        tp_size: int,
    ) -> torch.Tensor:
        del residual, norm_id, tp_size
        return torch.empty_like(update)

else:  # pragma: no cover
    _sn_mtp_roce_rmsnorm_op = None
    _sn_mtp_roce_add_rmsnorm_op = None
    _sn_mtp_roce_add_rmsnorm_final_op = None


def ensure_mtp_roce_norm_custom_ops_registered() -> bool:
    """Idempotently register `torch.ops.vllm.nemochonk_mtp_roce_{rmsnorm,add_rmsnorm,add_rmsnorm_final}`."""
    global _MTP_ROCE_NORM_CUSTOM_OPS_REGISTERED
    if _MTP_ROCE_NORM_CUSTOM_OPS_REGISTERED:
        return True
    if torch is None:
        return False
    try:
        from vllm.utils.torch_utils import direct_register_custom_op
    except ImportError:
        _MTP_ROCE_NORM_CUSTOM_OPS_REGISTERED = True
        return _sn_mtp_roce_rmsnorm_op is not None

    def _vllm_mtp_norm(
        update: torch.Tensor, norm_id: int, tp_size: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        norm_out, res_out = _apply_registered_mtp_roce_rmsnorm_impl(
            update, None, norm_id, tp_size, True
        )
        assert res_out is not None
        return (norm_out, res_out)

    def _vllm_mtp_norm_fake(
        update: torch.Tensor, norm_id: int, tp_size: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del norm_id, tp_size
        return (torch.empty_like(update), torch.empty_like(update))

    def _vllm_mtp_add_norm(
        update: torch.Tensor,
        residual: torch.Tensor,
        norm_id: int,
        tp_size: int,
    ) -> torch.Tensor:
        norm_out, _ = _apply_registered_mtp_roce_rmsnorm_impl(
            update, residual, norm_id, tp_size, True
        )
        return norm_out

    def _vllm_mtp_add_norm_fake(
        update: torch.Tensor,
        residual: torch.Tensor,
        norm_id: int,
        tp_size: int,
    ) -> torch.Tensor:
        del residual, norm_id, tp_size
        return torch.empty_like(update)

    def _vllm_mtp_add_norm_final(
        update: torch.Tensor,
        residual: torch.Tensor,
        norm_id: int,
        tp_size: int,
    ) -> torch.Tensor:
        norm_out, _ = _apply_registered_mtp_roce_rmsnorm_impl(
            update, residual, norm_id, tp_size, False
        )
        return norm_out

    def _vllm_mtp_add_norm_final_fake(
        update: torch.Tensor,
        residual: torch.Tensor,
        norm_id: int,
        tp_size: int,
    ) -> torch.Tensor:
        del residual, norm_id, tp_size
        return torch.empty_like(update)

    if not hasattr(getattr(torch.ops, "vllm", None), "nemochonk_mtp_roce_rmsnorm"):
        direct_register_custom_op(
            op_name="nemochonk_mtp_roce_rmsnorm",
            op_func=_vllm_mtp_norm,
            fake_impl=_vllm_mtp_norm_fake,
        )
    if not hasattr(getattr(torch.ops, "vllm", None), "nemochonk_mtp_roce_add_rmsnorm"):
        direct_register_custom_op(
            op_name="nemochonk_mtp_roce_add_rmsnorm",
            op_func=_vllm_mtp_add_norm,
            mutates_args=["residual"],
            fake_impl=_vllm_mtp_add_norm_fake,
        )
    if not hasattr(getattr(torch.ops, "vllm", None), "nemochonk_mtp_roce_add_rmsnorm_final"):
        direct_register_custom_op(
            op_name="nemochonk_mtp_roce_add_rmsnorm_final",
            op_func=_vllm_mtp_add_norm_final,
            fake_impl=_vllm_mtp_add_norm_final_fake,
        )
    _MTP_ROCE_NORM_CUSTOM_OPS_REGISTERED = True
    return True


def mtp_roce_rmsnorm_op(
    update: Any,
    norm_mod: Any,
    *,
    residual: Any = None,
    store_residual: bool = True,
    tp_size: int = 1,
) -> tuple[Any, Any]:
    """Opaque custom-op entrypoint for Track 10A-2 MTP `AllReduce (+ residual) + RMSNorm(5632)`."""
    if not _MTP_ROCE_NORM_CUSTOM_OPS_REGISTERED:
        ensure_mtp_roce_norm_custom_ops_registered()
    nid = getattr(norm_mod, "_nemochonk_mtp_roce_norm_id", None)
    if nid is None or int(nid) not in _REGISTERED_MTP_NORMS:
        nid = register_mtp_roce_norm_module(norm_mod)
        norm_mod._nemochonk_mtp_roce_norm_id = nid
    vllm_ns = getattr(torch.ops, "vllm", None) if torch is not None else None
    if residual is None:
        if not store_residual:
            return _apply_registered_mtp_roce_rmsnorm_impl(
                update, None, int(nid), int(tp_size), False
            )
        if vllm_ns is not None and hasattr(vllm_ns, "nemochonk_mtp_roce_rmsnorm"):
            return vllm_ns.nemochonk_mtp_roce_rmsnorm(update, int(nid), int(tp_size))
        if _sn_mtp_roce_rmsnorm_op is not None:
            return torch.ops.spark_nemochonk.nemochonk_mtp_roce_rmsnorm(
                update, int(nid), int(tp_size)
            )
        return _apply_registered_mtp_roce_rmsnorm_impl(
            update, None, int(nid), int(tp_size), True
        )
    if store_residual:
        if vllm_ns is not None and hasattr(vllm_ns, "nemochonk_mtp_roce_add_rmsnorm"):
            norm_out = vllm_ns.nemochonk_mtp_roce_add_rmsnorm(
                update, residual, int(nid), int(tp_size)
            )
            return (norm_out, residual)
        if _sn_mtp_roce_add_rmsnorm_op is not None:
            norm_out = torch.ops.spark_nemochonk.nemochonk_mtp_roce_add_rmsnorm(
                update, residual, int(nid), int(tp_size)
            )
            return (norm_out, residual)
        return _apply_registered_mtp_roce_rmsnorm_impl(
            update, residual, int(nid), int(tp_size), True
        )
    if vllm_ns is not None and hasattr(vllm_ns, "nemochonk_mtp_roce_add_rmsnorm_final"):
        norm_out = vllm_ns.nemochonk_mtp_roce_add_rmsnorm_final(
            update, residual, int(nid), int(tp_size)
        )
        return (norm_out, None)
    if _sn_mtp_roce_add_rmsnorm_final_op is not None:
        norm_out = torch.ops.spark_nemochonk.nemochonk_mtp_roce_add_rmsnorm_final(
            update, residual, int(nid), int(tp_size)
        )
        return (norm_out, None)
    return _apply_registered_mtp_roce_rmsnorm_impl(
        update, residual, int(nid), int(tp_size), False
    )


def _extract_mtp_model_candidate(root: Any) -> Any | None:
    if root is None:
        return None
    if hasattr(root, "eagle_linear") and hasattr(root, "layers") and hasattr(root, "norm"):
        return root
    inner = getattr(root, "model", None)
    if inner is not None and hasattr(inner, "eagle_linear") and hasattr(inner, "layers") and hasattr(inner, "norm"):
        return inner
    return None


def configure_mtp_model_roce_norm_exits(mtp_model: Any) -> int:
    """Tag `MistralLarge5MTPModel` exit projections (`eagle_linear`, `self_attn.o_proj`, `mlp`) for Track 10A-1 + 10A-2."""
    cand = _extract_mtp_model_candidate(mtp_model)
    if cand is None:
        return 0
    from .bf12_lossless import tag_bf12_roce_exit_linear

    tagged = 0
    eagle_lin = getattr(cand, "eagle_linear", None)
    if eagle_lin is not None:
        tp_sz = int(getattr(eagle_lin, "tp_size", 1) or 1)
        if tp_sz > 1 and (
            bool(getattr(eagle_lin, "reduce_results", False))
            or bool(getattr(eagle_lin, "_nemochonk_deferred_mtp_ar", False))
        ):
            eagle_lin.reduce_results = False
            eagle_lin._nemochonk_deferred_mtp_ar = True
            eagle_lin._nemochonk_deferred_mtp_tp_size = tp_sz
            tag_bf12_roce_exit_linear(eagle_lin, enabled=True, for_mtp_norm=True)
            tagged += 1

    layers_obj = getattr(cand, "layers", None)
    layer_iter = (
        layers_obj.values()
        if hasattr(layers_obj, "values") and callable(layers_obj.values)
        else (layers_obj if isinstance(layers_obj, (list, tuple)) else ())
    )
    for layer in layer_iter:
        o_proj = getattr(getattr(layer, "self_attn", None), "o_proj", None)
        if o_proj is not None:
            o_tp = int(getattr(o_proj, "tp_size", 1) or 1)
            if o_tp > 1 and (
                bool(getattr(o_proj, "reduce_results", False))
                or bool(getattr(o_proj, "_nemochonk_deferred_mtp_ar", False))
            ):
                o_proj.reduce_results = False
                o_proj._nemochonk_deferred_mtp_ar = True
                o_proj._nemochonk_deferred_mtp_tp_size = o_tp
                tag_bf12_roce_exit_linear(o_proj, enabled=True, for_mtp_norm=True)
                tagged += 1

        mlp = getattr(layer, "mlp", None)
        if mlp is None:
            continue
        if hasattr(mlp, "routed_expert_up_proj") and bool(getattr(mlp, "up_sharded", False)):
            up_tp = int(getattr(mlp.routed_expert_up_proj, "tp_size", 1) or 1)
            if up_tp > 1 and (
                bool(getattr(mlp, "reduce_combined", False))
                or bool(getattr(mlp, "_nemochonk_deferred_mtp_ar", False))
            ):
                mlp.reduce_combined = False
                mlp._nemochonk_deferred_mtp_ar = True
                mlp._nemochonk_deferred_mtp_tp_size = up_tp
                mlp._nemochonk_roce_exit_enabled = True
                mlp._nemochonk_roce_exit_mtp_norm = True
                tagged += 1
        elif hasattr(mlp, "w2"):
            w2 = mlp.w2
            w2_tp = int(getattr(w2, "tp_size", 1) or 1)
            if w2_tp > 1 and (
                bool(getattr(w2, "reduce_results", False))
                or bool(getattr(mlp, "_nemochonk_deferred_mtp_ar", False))
            ):
                w2.reduce_results = False
                mlp._nemochonk_deferred_mtp_ar = True
                mlp._nemochonk_deferred_mtp_tp_size = w2_tp
                tag_bf12_roce_exit_linear(w2, enabled=True, for_mtp_norm=True)
                tagged += 1

    cand._nemochonk_mtp_roce_exits_configured = True
    return tagged


def install_mtp_fused_roce_norm_hook(root: Any = None) -> bool:
    """Register Track 10A-2 MTP `AllReduce (+ residual) + RMSNorm(5632)` custom ops & tag MTP exits if `root` given."""
    ok_ops = ensure_mtp_roce_norm_custom_ops_registered()
    tagged = configure_mtp_model_roce_norm_exits(root) if root is not None else 0
    return bool(ok_ops or tagged > 0)


# ---------------------------------------------------------------------------
# Wave 13 (`ABI v5`): 2-Kernel PDL Target Trunk Prologue
# (`mtp_vocab_embed_doorbell_producer_kernel` + `trunk_roce_seed_wideresidual_h5632_consumer_kernel`)
# ---------------------------------------------------------------------------

_REGISTERED_TRUNK_MODELS: dict[int, Callable[[], Any]] = {}
_TRUNK_PROLOGUE_CUSTOM_OP_REGISTERED = False


def _extract_vocab_parallel_bounds_trunk(
    embed_tokens: Any, num_rows: int
) -> tuple[int, int, int, int, int]:
    shard_idx = getattr(embed_tokens, "shard_indices", None)
    if shard_idx is not None:
        org_start = int(getattr(shard_idx, "org_vocab_start_index", 0))
        org_end = int(getattr(shard_idx, "org_vocab_end_index", org_start + num_rows))
        num_org_pad = int(getattr(shard_idx, "num_org_vocab_padding", 0))
        add_start = int(getattr(shard_idx, "added_vocab_start_index", org_end))
        add_end = int(getattr(shard_idx, "added_vocab_end_index", add_start))
        return (org_start, org_end, num_org_pad, add_start, add_end)
    v_start = int(getattr(embed_tokens, "vocab_start_index", 0))
    v_end = int(getattr(embed_tokens, "vocab_end_index", v_start + num_rows))
    return (v_start, v_end, 0, v_end, v_end)


def try_fused_trunk_prologue(
    input_ids: Any,
    *,
    embed_tokens: Any,
    reads: tuple[Any, ...],
    comm_override: Any = None,
    allow_cpu_for_sim: bool = False,
) -> tuple[Any, Any, Any] | None:
    """Execute 2-kernel PDL Target Trunk Prologue (`ABI v5`), returning `(streams_out, norm1, norm2)` or `None`."""
    if not is_fused_trunk_prologue_enabled() or torch is None:
        return None
    if not isinstance(input_ids, torch.Tensor) or input_ids.dtype not in (
        torch.int32,
        torch.int64,
    ):
        return None
    if allow_cpu_for_sim or _COMM_OVERRIDE_FOR_TESTS is not None or comm_override is not None:
        allow_cpu_for_sim = True
    if not (input_ids.is_cuda or allow_cpu_for_sim):
        return None
    if len(reads) not in (1, 2):
        return None
    for rd in reads:
        if _wide_read_uses_mxfp8_quant(rd):
            return None

    flat_ids = input_ids if input_ids.ndim == 1 else input_ids.reshape(-1)
    m = int(flat_ids.numel())
    if m <= 0 or m > fused_roce_max_tokens():
        return None
    if not flat_ids.is_contiguous():
        flat_ids = flat_ids.contiguous()

    embed_w = getattr(embed_tokens, "weight", embed_tokens)
    if (
        not isinstance(embed_w, torch.Tensor)
        or embed_w.dtype != torch.bfloat16
        or embed_w.ndim != 2
        or int(embed_w.shape[1]) != 5632
        or not embed_w.is_contiguous()
    ):
        return None
    embed_rows = int(embed_w.shape[0])
    if embed_rows <= 0:
        return None
    org_start, org_end, num_org_pad, add_start, add_end = (
        _extract_vocab_parallel_bounds_trunk(embed_tokens, embed_rows)
    )

    r0 = reads[0]
    rl1 = r0.readout.read_logit
    w1 = r0.norm.weight
    eps1 = float(getattr(r0.norm, "variance_epsilon", getattr(r0.norm, "eps", 1e-5)))
    if (
        not isinstance(rl1, torch.Tensor)
        or rl1.dtype != torch.float32
        or not rl1.is_contiguous()
        or tuple(rl1.shape) != (3,)
        or not isinstance(w1, torch.Tensor)
        or w1.dtype != torch.bfloat16
        or not w1.is_contiguous()
        or tuple(w1.shape) != (5632,)
    ):
        return None

    has_read2 = len(reads) == 2
    rl2: Any = None
    w2: Any = None
    eps2 = 1e-5
    if has_read2:
        r1 = reads[1]
        rl2 = r1.readout.read_logit
        w2 = r1.norm.weight
        eps2 = float(getattr(r1.norm, "variance_epsilon", getattr(r1.norm, "eps", 1e-5)))
        if (
            not isinstance(rl2, torch.Tensor)
            or rl2.dtype != torch.float32
            or not rl2.is_contiguous()
            or tuple(rl2.shape) != (3,)
            or not isinstance(w2, torch.Tensor)
            or w2.dtype != torch.bfloat16
            or not w2.is_contiguous()
            or tuple(w2.shape) != (5632,)
        ):
            return None

    lib = load_fused_roce_wr_lib()
    if lib is None or _FRWR_ABI_LOADED < 5:
        return None
    comm = comm_override if comm_override is not None else _resolve_tp_sparknet_comm()
    if comm is None:
        return None
    handle = comm.prepare_direct_op(m * 5632 * 2)
    if handle is None:
        return None

    dev = embed_w.device
    width = 3 * 5632
    use_pinned = (
        is_l2_pin_streams_enabled()
        and 1 <= m <= l2_pin_streams_max_tokens()
        and _is_pp_size_one()
    )
    if use_pinned:
        ensure_persisting_l2_configured(dev)
        arena = get_or_alloc_pinned_streams_arena(dev, width)
        streams_out = arena[:m]
        pin_bytes = m * width * 4
    else:
        streams_out = torch.empty((m, width), dtype=torch.float32, device=dev)
        pin_bytes = 0

    norm1 = torch.empty((m, 5632), dtype=torch.bfloat16, device=dev)
    norm2 = (
        torch.empty((m, 5632), dtype=torch.bfloat16, device=dev)
        if has_read2
        else torch.empty((0,), dtype=torch.bfloat16, device=dev)
    )
    ids_is_i64 = 1 if flat_ids.dtype == torch.int64 else 0
    enable_pdl = _pdl_flag_for_device(dev)
    st = ctypes.c_void_p(_stream_ptr(dev))

    err = int(
        lib.trunk_roce_seed_wideresidual_h5632_launch(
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
            ctypes.c_void_p(flat_ids.data_ptr()),
            ids_is_i64,
            ctypes.c_void_p(embed_w.data_ptr()),
            ctypes.c_int64(embed_rows),
            ctypes.c_int64(org_start),
            ctypes.c_int64(org_end),
            ctypes.c_int64(num_org_pad),
            ctypes.c_int64(add_start),
            ctypes.c_int64(add_end),
            ctypes.c_void_p(rl1.data_ptr()),
            ctypes.c_void_p(w1.data_ptr()),
            ctypes.c_float(eps1),
            1,
            ctypes.c_void_p(rl2.data_ptr()) if has_read2 else ctypes.c_void_p(0),
            ctypes.c_void_p(w2.data_ptr()) if has_read2 else ctypes.c_void_p(0),
            ctypes.c_float(eps2 if has_read2 else 1e-5),
            1 if has_read2 else 0,
            1 if has_read2 else 0,
            ctypes.c_void_p(streams_out.data_ptr()),
            ctypes.c_void_p(norm1.data_ptr()),
            ctypes.c_void_p(norm2.data_ptr()) if has_read2 else ctypes.c_void_p(0),
            m,
            enable_pdl,
            st,
            ctypes.c_int64(pin_bytes),
        )
    )
    comm.finish_direct_op()
    if err != 0:
        fail_msg = None
        fail_fn = getattr(comm, "failure", None)
        if callable(fail_fn):
            with contextlib.suppress(Exception):
                fail_msg = fail_fn()
        raise RuntimeError(
            fail_msg or f"trunk_roce_seed_wideresidual_h5632_launch failed with CUDA error {err}"
        )

    if use_pinned:
        _PINNED_ACTIVE_PASS[_device_key(dev)] = None
        _PINNED_STATS["block0_pin_copies"] += 1
        _mark_l2_prefetcher_persist_dirty(dev)
        _TRUNK_PROLOGUE_STATS["pinned_seed_launches"] += 1
    else:
        _TRUNK_PROLOGUE_STATS["dynamic_seed_launches"] += 1
    _TRUNK_PROLOGUE_STATS["fused_2kernel_launches"] += 1
    return (streams_out, norm1, norm2)


def can_use_fused_trunk_prologue(
    model: Any,
    input_ids: Any,
    *,
    allow_cpu_for_sim: bool = False,
) -> bool:
    """Dynamo-safe (`0` imports, `0` SymInt branches) static eligibility check for `trunk_fused_prologue_op`."""
    if not is_fused_trunk_prologue_enabled() or torch is None:
        return False
    if not isinstance(input_ids, torch.Tensor) or input_ids.dtype not in (
        torch.int32,
        torch.int64,
    ):
        return False
    if not (input_ids.is_cuda or allow_cpu_for_sim or _COMM_OVERRIDE_FOR_TESTS is not None):
        return False
    if not bool(getattr(model, "fuse_wide_ar", False)):
        return False
    if not bool(getattr(model, "residual_in_fp32", False)):
        return False
    if int(getattr(model, "num_residual_streams", 0)) != 3:
        return False
    if getattr(model, "sp_residual", None) is not None:
        return False

    import sys as _sys

    envs_mod = _sys.modules.get("vllm.envs")
    if envs_mod is not None and bool(getattr(envs_mod, "VLLM_BATCH_INVARIANT", False)):
        return False

    layers = getattr(model, "layers", None)
    start_layer = int(getattr(model, "start_layer", 0))
    end_layer = int(getattr(model, "end_layer", len(layers) if layers is not None else 0))
    if layers is None or end_layer <= start_layer:
        return False

    embed_tokens = getattr(model, "embed_tokens", None)
    embed_w = getattr(embed_tokens, "weight", None)
    if (
        not isinstance(embed_w, torch.Tensor)
        or embed_w.dtype != torch.bfloat16
        or embed_w.ndim != 2
        or int(embed_w.shape[1]) != 5632
        or not embed_w.is_contiguous()
    ):
        return False

    reads = layers[start_layer].input_reads()
    if not isinstance(reads, tuple) or len(reads) not in (1, 2):
        return False
    for rd in reads:
        if _wide_read_uses_mxfp8_quant(rd):
            return False
        nw = getattr(getattr(rd, "norm", None), "weight", None)
        rl = getattr(getattr(rd, "readout", None), "read_logit", None)
        if (
            not isinstance(nw, torch.Tensor)
            or nw.dtype != torch.bfloat16
            or tuple(nw.shape) != (5632,)
            or not nw.is_contiguous()
            or not isinstance(rl, torch.Tensor)
            or rl.dtype != torch.float32
            or tuple(rl.shape) != (3,)
            or not rl.is_contiguous()
        ):
            return False

    if _FRWR_ABI_LOADED < 5 and (load_fused_roce_wr_lib() is None or _FRWR_ABI_LOADED < 5):
        return False
    comm = _resolve_tp_sparknet_comm()
    return comm is not None and comm.direct_handle() is not None


def register_trunk_prologue_model(model: Any) -> int:
    import weakref as _weakref

    mid = id(model)
    try:
        _REGISTERED_TRUNK_MODELS[mid] = _weakref.ref(model)
    except TypeError:
        _REGISTERED_TRUNK_MODELS[mid] = lambda _m=model: _m
    return mid


def _apply_registered_trunk_prologue_impl(
    input_ids: torch.Tensor,
    model_id: int,
    has_read2: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ref = _REGISTERED_TRUNK_MODELS.get(int(model_id))
    model = ref() if ref is not None else None
    if model is None:
        raise RuntimeError(f"unregistered trunk model id {model_id}")

    start_layer = int(getattr(model, "start_layer", 0))
    reads = model.layers[start_layer].input_reads()
    fused = try_fused_trunk_prologue(
        input_ids,
        embed_tokens=model.embed_tokens,
        reads=reads,
        allow_cpu_for_sim=not input_ids.is_cuda,
    )
    if fused is not None:
        return fused

    # Clean shape-compatible fallback for `m == 0` or `m > fused_roce_max_tokens()` (e.g. startup compile warmup):
    flat_ids = input_ids if input_ids.ndim == 1 else input_ids.reshape(-1)
    m = int(flat_ids.numel())
    dev = model.embed_tokens.weight.device
    if m == 0:
        return (
            torch.empty((0, 16896), dtype=torch.float32, device=dev),
            torch.empty((0, 5632), dtype=torch.bfloat16, device=dev),
            torch.empty((0, 5632) if has_read2 else (0,), dtype=torch.bfloat16, device=dev),
        )

    _TRUNK_PROLOGUE_STATS["fallback_launches"] += 1
    hidden_states = model.embed_input_ids(flat_ids).float()
    streams_out = hidden_states.repeat(1, 3)
    local_res = try_local_wideresidual_h5632(
        streams_out,
        reads,
        inplace=False,
        allow_cpu_for_sim=not streams_out.is_cuda,
    )
    if local_res is not None:
        _, r_tuple = local_res
        norm1 = r_tuple[0][1]
        norm2 = (
            r_tuple[1][1]
            if has_read2
            else torch.empty((0,), dtype=torch.bfloat16, device=dev)
        )
        return (streams_out, norm1, norm2)

    norm1 = reads[0].readout.read_normed(streams_out, reads[0].norm)
    norm2 = (
        reads[1].readout.read_normed(streams_out, reads[1].norm)
        if has_read2
        else torch.empty((0,), dtype=torch.bfloat16, device=dev)
    )
    return (streams_out, norm1, norm2)


def _apply_registered_trunk_prologue_fake(
    input_ids: torch.Tensor,
    model_id: int,
    has_read2: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del model_id
    m = input_ids.reshape(-1).shape[0]
    streams = input_ids.new_empty((m, 16896), dtype=torch.float32)
    norm1 = input_ids.new_empty((m, 5632), dtype=torch.bfloat16)
    norm2 = input_ids.new_empty(
        (m, 5632) if has_read2 else (0,), dtype=torch.bfloat16
    )
    return (streams, norm1, norm2)


if torch is not None and hasattr(torch, "library") and hasattr(torch.library, "custom_op"):

    @torch.library.custom_op(
        "spark_nemochonk::nemochonk_trunk_fused_prologue", mutates_args=()
    )
    def _sn_trunk_fused_prologue_op(
        input_ids: torch.Tensor,
        model_id: int,
        has_read2: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return _apply_registered_trunk_prologue_impl(input_ids, model_id, has_read2)

    @_sn_trunk_fused_prologue_op.register_fake
    def _sn_trunk_fused_prologue_fake(
        input_ids: torch.Tensor,
        model_id: int,
        has_read2: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return _apply_registered_trunk_prologue_fake(input_ids, model_id, has_read2)

else:  # pragma: no cover
    _sn_trunk_fused_prologue_op = None


def ensure_trunk_prologue_custom_op_registered() -> bool:
    """Idempotently register `torch.ops.vllm.nemochonk_trunk_fused_prologue`."""
    global _TRUNK_PROLOGUE_CUSTOM_OP_REGISTERED
    if _TRUNK_PROLOGUE_CUSTOM_OP_REGISTERED:
        return True
    if torch is None:
        return False
    load_fused_roce_wr_lib()
    try:
        from vllm.utils.torch_utils import direct_register_custom_op
    except ImportError:
        _TRUNK_PROLOGUE_CUSTOM_OP_REGISTERED = True
        return _sn_trunk_fused_prologue_op is not None

    if not hasattr(getattr(torch.ops, "vllm", None), "nemochonk_trunk_fused_prologue"):
        direct_register_custom_op(
            op_name="nemochonk_trunk_fused_prologue",
            op_func=_apply_registered_trunk_prologue_impl,
            fake_impl=_apply_registered_trunk_prologue_fake,
        )
    _TRUNK_PROLOGUE_CUSTOM_OP_REGISTERED = True
    return True


def trunk_fused_prologue_op(
    model: Any,
    input_ids: Any,
) -> tuple[Any, tuple[tuple[Any, Any], ...]]:
    """Opaque custom-op entrypoint for `MistralLarge5Model` 2-kernel PDL Target Trunk Prologue (`ABI v5`)."""
    if not _TRUNK_PROLOGUE_CUSTOM_OP_REGISTERED:
        ensure_trunk_prologue_custom_op_registered()
    mid = getattr(model, "_nemochonk_trunk_prologue_id", None)
    if mid is None or int(mid) not in _REGISTERED_TRUNK_MODELS:
        mid = register_trunk_prologue_model(model)
        model._nemochonk_trunk_prologue_id = mid

    start_layer = int(getattr(model, "start_layer", 0))
    reads = model.layers[start_layer].input_reads()
    has_read2 = len(reads) == 2

    vllm_ns = getattr(torch.ops, "vllm", None) if torch is not None else None
    if vllm_ns is not None and hasattr(vllm_ns, "nemochonk_trunk_fused_prologue"):
        streams_out, norm1, norm2 = vllm_ns.nemochonk_trunk_fused_prologue(
            input_ids, int(mid), has_read2
        )
    elif _sn_trunk_fused_prologue_op is not None:
        streams_out, norm1, norm2 = (
            torch.ops.spark_nemochonk.nemochonk_trunk_fused_prologue(
                input_ids, int(mid), has_read2
            )
        )
    else:
        streams_out, norm1, norm2 = _apply_registered_trunk_prologue_impl(
            input_ids, int(mid), has_read2
        )

    if has_read2:
        return (streams_out, ((norm1, norm1), (norm2, norm2)))
    return (streams_out, ((norm1, norm1),))


_HOOK_INSTALLED = False


def install_fused_roce_wideresidual_hook() -> bool:
    """Overlay `all_reduce_wide_residual` & `wide_residual` functions if already imported."""
    global _HOOK_INSTALLED
    ensure_doorbell_custom_ops_registered()
    ensure_mtp_roce_norm_custom_ops_registered()
    ensure_trunk_prologue_custom_op_registered()
    if _HOOK_INSTALLED:
        return True
    try:
        from vllm.models.mistral.mistral_large5.nvidia import (
            all_reduce_wide_residual as ar_wr,
            wide_residual as wr_mod,
        )
    except ImportError:
        return False

    orig_enabled = ar_wr.is_fused_allreduce_wide_residual_enabled
    orig_warmup = ar_wr.warmup_fused_allreduce_wide_residual
    orig_op = ar_wr._fused_allreduce_wide_write_read_rms_norm
    orig_wr_op = wr_mod._fused_wide_write_read_rms_norm

    if not getattr(orig_wr_op, "_spark_nemochonk_pinned_wr_hook", False):

        def wrapped_wr_op(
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
            pinned_out = try_pinned_wide_write_read_rms_norm(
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
                fallback_op=orig_wr_op,
            )
            if pinned_out is not None:
                return pinned_out
            return orig_wr_op(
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

        wrapped_wr_op._spark_nemochonk_pinned_wr_hook = True  # type: ignore[attr-defined]
        wrapped_wr_op._spark_nemochonk_orig = orig_wr_op  # type: ignore[attr-defined]
        wr_mod._fused_wide_write_read_rms_norm = wrapped_wr_op
        ar_wr._fused_wide_write_read_rms_norm = wrapped_wr_op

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


def reference_rank_ordered_bf16_allreduce(
    rank_partials_bf16_u16: Sequence[np.ndarray],
) -> np.ndarray:
    """Exact `0-ULP` rank-ordered (`r = 0 .. world - 1`) FP32 sum -> single BF16 RNE round."""
    acc = _bf16_u16_to_f32(rank_partials_bf16_u16[0]).copy()
    for r in range(1, len(rank_partials_bf16_u16)):
        acc = (acc + _bf16_u16_to_f32(rank_partials_bf16_u16[r])).astype(np.float32)
    return _f32_to_bf16_u16_rne(acc)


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
    """Exact unfused reference (`SparknetOneShotAllReduce` + FP32 3-stream `WideResidual` + dual `RMSNorm`)."""
    import math as _math

    m, width = streams_f32.shape
    h = width // 3
    assert width == 3 * h and (h % 8) == 0

    reduced_bf16_u16 = reference_rank_ordered_bf16_allreduce(rank_updates_bf16_u16)
    upd = _bf16_u16_to_f32(reduced_bf16_u16)

    if extra_update_bf16_u16 is not None:
        upd = (upd + _bf16_u16_to_f32(extra_update_bf16_u16)).astype(np.float32)

    wl = np.asarray(write_logit_f32, dtype=np.float32)
    rl = np.asarray(retention_logit_f32, dtype=np.float32)
    rd1 = np.asarray(read_logit1_f32, dtype=np.float32)

    sig_w = (1.0 / (1.0 + np.exp(-wl.astype(np.float64)))).astype(np.float32)
    write_f = (sig_w * np.float32(2.0)).astype(np.float32)

    sig_ret = (1.0 / (1.0 + np.exp(rl.astype(np.float64)))).astype(np.float32)
    ret_f = np.array(
        [_math.fma(float(sig_ret[s]), float(-np.float32(max_forget)), 1.0) for s in range(3)],
        dtype=np.float32,
    )
    read1_f = (1.0 / (1.0 + np.exp(-rd1.astype(np.float64)))).astype(np.float32)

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
        ns = np.fromiter(
            (_math.fma(float(u), float(write_f[s]), float(rt)) for u, rt in zip(upd.flat, retained.flat)),
            dtype=np.float32,
            count=m * h,
        ).reshape(m, h)
        new_s[:, s, :] = ns
        mix1 = np.fromiter(
            (_math.fma(float(read1_f[s]), float(x), float(acc_m)) for x, acc_m in zip(ns.flat, mix1.flat)),
            dtype=np.float32,
            count=m * h,
        ).reshape(m, h)
        if has_read2 and read2_f is not None and mix2 is not None:
            mix2 = np.fromiter(
                (_math.fma(float(read2_f[s]), float(x), float(acc_m)) for x, acc_m in zip(ns.flat, mix2.flat)),
                dtype=np.float32,
                count=m * h,
            ).reshape(m, h)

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


def reference_rmsnorm_1024_butterfly_bf16(
    x_bf16_u16: np.ndarray,
    weight_bf16_u16: np.ndarray,
    eps: float = 1e-5,
    *,
    residual_bf16_u16: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact 1024-thread (`32`-warp, `VEC_SIZE = 8`) `vllm` butterfly `RMSNorm` / `fused_add_rms_norm` reference (`H = 5632`)."""
    m, h = x_bf16_u16.shape
    assert h == 5632 and weight_bf16_u16.shape == (5632,)
    xf = _bf16_u16_to_f32(x_bf16_u16)
    if residual_bf16_u16 is not None:
        rf = _bf16_u16_to_f32(residual_bf16_u16)
        res_u16 = _f32_to_bf16_u16_rne((xf + rf).astype(np.float32))
    else:
        res_u16 = np.ascontiguousarray(x_bf16_u16, dtype=np.uint16).copy()

    val_f32 = _bf16_u16_to_f32(res_u16)
    # 1024-thread (`32` warps x `32` lanes) vectorized butterfly tree (`tid < 704` active, `704..1023` = `+0.0f`):
    thread_sq = np.zeros((m, 1024), dtype=np.float32)
    x2 = (val_f32 * val_f32).astype(np.float32).reshape(m, 704, 8)
    acc704 = x2[:, :, 0].copy()
    for i in range(1, 8):
        acc704 = (acc704 + x2[:, :, i]).astype(np.float32)
    thread_sq[:, :704] = acc704

    warps = thread_sq.reshape(m, 32, 32)
    for off in (16, 8, 4, 2, 1):
        warps[:, :, :off] = (warps[:, :, :off] + warps[:, :, off : 2 * off]).astype(np.float32)
    wsum = warps[:, :, 0].copy()
    for off in (16, 8, 4, 2, 1):
        wsum[:, :off] = (wsum[:, :off] + wsum[:, off : 2 * off]).astype(np.float32)

    var = (wsum[:, 0] / np.float32(5632.0)).astype(np.float32)
    inv_rms = (np.float32(1.0) / np.sqrt((var + np.float32(eps)).astype(np.float32))).astype(np.float32)
    gf = _bf16_u16_to_f32(weight_bf16_u16)[None, :]
    norm_u16 = _f32_to_bf16_u16_rne(((val_f32 * inv_rms[:, None]).astype(np.float32) * gf).astype(np.float32))
    return norm_u16, res_u16


def reference_local_wideresidual_h5632(
    streams_f32: np.ndarray,
    read_logit1_f32: np.ndarray,
    weight1_bf16_u16: np.ndarray,
    eps1: float,
    *,
    update_bf16_u16: np.ndarray | None = None,
    extra_update_bf16_u16: np.ndarray | None = None,
    write_logit_f32: np.ndarray | None = None,
    retention_logit_f32: np.ndarray | None = None,
    max_forget: float = 0.0,
    read_logit2_f32: np.ndarray | None = None,
    weight2_bf16_u16: np.ndarray | None = None,
    eps2: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Exact IEEE-754 `0-ULP` reference for local `frwr_local_wideresidual_h5632_kernel` (`HAS_UPDATE` true/false)."""
    import math as _math

    m, width = streams_f32.shape
    h = width // 3
    assert h == 5632 and width == 3 * h

    old_s = np.ascontiguousarray(streams_f32, dtype=np.float32).reshape(m, 3, h)
    if update_bf16_u16 is not None:
        assert write_logit_f32 is not None and retention_logit_f32 is not None
        upd = _bf16_u16_to_f32(update_bf16_u16)
        if extra_update_bf16_u16 is not None:
            upd = (upd + _bf16_u16_to_f32(extra_update_bf16_u16)).astype(np.float32)
        wl = np.asarray(write_logit_f32, dtype=np.float32)
        rl = np.asarray(retention_logit_f32, dtype=np.float32)
        sig_w = (1.0 / (1.0 + np.exp(-wl.astype(np.float64)))).astype(np.float32)
        write_f = (sig_w * np.float32(2.0)).astype(np.float32)
        sig_ret = (1.0 / (1.0 + np.exp(rl.astype(np.float64)))).astype(np.float32)
        ret_f = np.array(
            [_math.fma(float(sig_ret[s]), float(-np.float32(max_forget)), 1.0) for s in range(3)],
            dtype=np.float32,
        )
        cur_s = np.empty_like(old_s)
        for s in range(3):
            retained = (old_s[:, s, :] * ret_f[s]).astype(np.float32)
            cur_s[:, s, :] = np.fromiter(
                (_math.fma(float(u), float(write_f[s]), float(rt)) for u, rt in zip(upd.flat, retained.flat)),
                dtype=np.float32,
                count=m * h,
            ).reshape(m, h)
    else:
        cur_s = old_s.copy()

    rd1 = np.asarray(read_logit1_f32, dtype=np.float32)
    read1_f = (1.0 / (1.0 + np.exp(-rd1.astype(np.float64)))).astype(np.float32)
    mix1 = np.zeros((m, h), dtype=np.float32)
    has_read2 = read_logit2_f32 is not None and weight2_bf16_u16 is not None
    read2_f = (
        (1.0 / (1.0 + np.exp(-np.asarray(read_logit2_f32, dtype=np.float64)))).astype(np.float32)
        if has_read2
        else None
    )
    mix2 = np.zeros((m, h), dtype=np.float32) if has_read2 else None

    for s in range(3):
        ns = cur_s[:, s, :]
        mix1 = np.fromiter(
            (_math.fma(float(read1_f[s]), float(x), float(acc_m)) for x, acc_m in zip(ns.flat, mix1.flat)),
            dtype=np.float32,
            count=m * h,
        ).reshape(m, h)
        if has_read2 and read2_f is not None and mix2 is not None:
            mix2 = np.fromiter(
                (_math.fma(float(read2_f[s]), float(x), float(acc_m)) for x, acc_m in zip(ns.flat, mix2.flat)),
                dtype=np.float32,
                count=m * h,
            ).reshape(m, h)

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

    return cur_s.reshape(m, 3 * h), norm1_u16, norm2_u16


__all__ = [
    "abort_bf12_fused_roce_doorbell_op",
    "begin_bf12_fused_roce_doorbell_op",
    "bf12_fused_roce_doorbell_max_m",
    "can_use_fused_trunk_prologue",
    "can_use_sparknet_direct_doorbell",
    "clear_bf12_roce_doorbell_state",
    "clear_doorbell_stats",
    "clear_local_wideresidual_stats",
    "clear_pinned_streams_state",
    "clear_trunk_prologue_stats",
    "commit_bf12_fused_roce_doorbell_op",
    "configure_mtp_model_roce_norm_exits",
    "ensure_doorbell_custom_ops_registered",
    "ensure_mtp_roce_norm_custom_ops_registered",
    "ensure_persisting_l2_configured",
    "ensure_trunk_prologue_custom_op_registered",
    "frwr_loaded_abi",
    "fused_roce_lib_path",
    "fused_roce_max_tokens",
    "get_bf12_roce_doorbell_stats",
    "get_doorbell_stats",
    "get_local_wideresidual_stats",
    "get_or_alloc_pinned_streams_arena",
    "get_pinned_streams_stats",
    "get_trunk_prologue_stats",
    "has_pending_bf12_roce_doorbell",
    "install_fused_roce_wideresidual_hook",
    "install_mtp_fused_roce_norm_hook",
    "is_aot_local_wideresidual_enabled",
    "is_bf12_fused_roce_doorbell_enabled",
    "is_fused_roce_pdl_enabled",
    "is_fused_roce_wideresidual_active",
    "is_fused_roce_wideresidual_enabled",
    "is_fused_trunk_prologue_enabled",
    "is_l2_pin_streams_enabled",
    "is_moe_doorbell_first_enabled",
    "is_mtp_fused_roce_norm_enabled",
    "l2_persist_limit_bytes",
    "l2_persist_limit_mb",
    "l2_pin_streams_max_tokens",
    "launch_local_wideresidual_h5632",
    "launch_sparknet_direct_column_alltoall_0ulp",
    "launch_sparknet_direct_reduce_scatter_0ulp",
    "launch_sparknet_direct_stage_doorbell",
    "launch_sparknet_direct_wait_reduce_bf16",
    "load_fused_roce_wr_lib",
    "mtp_roce_rmsnorm_op",
    "prepare_pinned_streams_for_read_only",
    "reference_local_wideresidual_h5632",
    "reference_rank_ordered_bf16_allreduce",
    "reference_rmsnorm_1024_butterfly_bf16",
    "reference_unfused_roce_wideresidual",
    "register_mtp_roce_norm_module",
    "register_trunk_prologue_model",
    "reset_fused_roce_wr_lib_cache",
    "reset_persisting_l2_stream_policy",
    "resolve_inplace_pinned_streams",
    "roce_doorbell_begin_op",
    "roce_doorbell_end_op",
    "run_high_priority_roce_overlap",
    "set_test_sparknet_comm_override",
    "trunk_fused_prologue_op",
    "try_fused_roce_add_rmsnorm_h5632",
    "try_fused_roce_wide_write_read_rms_norm",
    "try_fused_trunk_prologue",
    "try_local_wideresidual_h5632",
    "try_pinned_wide_write_read_rms_norm",
    "warmup_fused_roce_wideresidual",
]
