# SPDX-License-Identifier: Apache-2.0
"""Bit-exact lossless BF12+CSR packing, AoT SM121 fast unpack, and fused Clamped-ReLU2 w2 zero-skip.

In `mistralai/NemoChonk-Flash-422B-A24B-Preview`, the 405.9B routed experts are
4-bit MXFP4 (83% of disk, 12% of single-user decode memory traffic), whereas the
~16.2B dense trunk + LM head parameters are 16-bit BF16 (10% of disk, **79%** of
single-user decode memory traffic).

Following Christopher Owen's lossless packed-BF16 design (`christopherowen/spark-ds41f`
patch `0028`, Apache-2.0), Luke Alonso's `local-inference-lab/b12x`
(`b12x.gemm.bf12_csr_gemv`, Apache-2.0), Alaistair Jerrom-Smith's
`getrefined/nemochonk-flash-4x-dgx-spark` (Apache-2.0), and Basalt's column-major
zero-skipping concept (MIT), this module packs eligible unquantized BF16 `LinearBase`
weights in place into 12-bit representations plus exact CSR BF16 outliers:

- **100% Bit-Exact Lossless (`0-ULP`):** Every packed tensor (`BF12CSRWeight` or
  `BF12ColSkipWeight`) is verified bitwise against the original BF16 tensor at load
  time; startup aborts if a single bit differs.
- **25% Lower Decode Bandwidth & ~2.2 GiB/Rank Lower RAM on TP=3:** Eliminates
  a second copy of the BF16 trunk by replacing `layer.weight` with an empty
  0-byte placeholder after packing (`1.5 Bytes/weight` + CSR).
- **AoT SM121 Zero-Split-K Warp-Specialized `BF12+CSR` Decode GEMV (`M = 1..16`, `ABI v4`):**
  For `M_CAP <= 8` (`c = 1..8`, 99% of decode & MTP verify steps), assigns 1 full
  `16`-row `BF12` tile per CTA (`8` warps = `256` threads, each warp holding
  `acc_lo[M_CAP], acc_hi[M_CAP]`) across BOTH `bf12_gemv_m1_16_kernel` AND fused
  `bf12_gemv_m1_16_fused_kernel` (`RMSNorm(1536)` + strided TP slice + `BF12+CSR` GEMV +
  BF16 `residual_add`), loading `exp_lh` ONCE per warp as a 100%-utilized `128`-byte
  coalesced load + `__shfl_sync` (`1.50 B/weight` vs `2.00 B/weight`, `-50%` `exp_lh`
  sector reads, `-50%` `s_x` loads & barriers), while keeping `8` rows/CTA for
  `M_CAP == 16` (`<= 16` FP32 accumulators, `0` spills), with `0` split-K SMEM
  reduction barriers, `M_CAP x 1024` BF16 SMEM activation staging (`3..6` CTAs/SM under
  100% SMEM carveout), byte-range `l2_prefetched_bytes`, and `ld.global.cs.u32` demotion.
- **AoT SM121 `cp.async` SMEM-Staged `BF12+CSR` Tensor-Core GEMM (`M = 17..128`):**
  Stages `[BM=64, BK=128]` BF16 activations `X` once per `K`-block into bank-conflict-free
  double-buffered SMEM (`32.0 KiB`) across 4 warps (`warps_per_n = 1`, `0` split-K
  SMEM reduction barriers, `4x` lower activation traffic than `b12x` `n_groups=4`),
  streaming `[16, 128]` BF12 weights via `L1::no_allocate.L2::evict_first` into
  `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` + exact FP32 CSR outliers.
- **AoT SM121 Zero-Alloc Fast Prefill Unpack (`libbf12_unpack_gemm.so`, ABI v3):** Large
  prompt chunks (`M > VLLM_NEMOCHONK_BF12_MAX_M`) unpack one layer at a time via
  `bf12ug_unpack_csr_to_bf16` directly into a stream-keyed shared BF16 scratch
  buffer (`3.5 B/weight` coalesced traffic, `0` temporary GPU allocations, `0`
  CPU->GPU H2D LUT syncs) before executing cuBLAS `F.linear`.
- **Fused `Clamped-ReLU^2` + Per-Column `BF12ColSkipWeight` Zero-Skip (`41` `w2`
  Projections):** Packs all `36` trunk `shared_experts.w2` + `4` dense `mlp.w2` +
  `1` MTP `shared_experts.w2` projections into contiguous per-column `BF12ColSkipWeight`
  (`[K_inter, N_hidden]`, `0` extra RAM), fusing `clamped_relu2` (`-43` Triton
  kernel launches/step) and skipping `~77%` (`M=1`) to `~55%` (`M=3..4`) of zero
  intermediate columns with `0-ULP` FP32/BF16 bit-identity.

Controls:
- `VLLM_NEMOCHONK_BF12_TRUNK=1` (default `1` on SM12x): pack eligible BF16 trunk
  linears (`K >= 512`, `N >= 256`, `N % 16 == 0`, `K % 128 == 0`) in place.
- `VLLM_NEMOCHONK_BF12_AOT_GEMV=1` (default `1`): dispatch `1 <= M <= 16`
  `BF12CSRWeight` linears directly to AoT SM121 `bf12ug_gemv_m1_16` (`ABI v3`) via
  pre-cached C pointers (`0` Python/CuTe JIT lookup overhead; `"0"` falls back to
  `b12x.bf12_csr_gemv`).
- `VLLM_NEMOCHONK_BF12_AOT_GEMV_STREAM_L2=1` (default `1`): pass `stream_l2_evict = 1`
  (`L1::no_allocate.L2::evict_first`) on cold `BF12CSRWeight` projections and
  automatically pass `stream_l2_evict = 0` on `l2_prefetch`-registered weights.
- `VLLM_NEMOCHONK_BF12_MAX_M=128`: row threshold above which standard `BF12CSRWeight`
  linears unpack into the shared BF16 scratch buffer and call cuBLAS `F.linear`.
- `VLLM_NEMOCHONK_BF12_TC_GEMM=1` (default `1`): dispatch `17 <= M <= VLLM_NEMOCHONK_BF12_MAX_M`
  `BF12CSRWeight` linears to AoT SM121 `bf12_tc_gemm_m17_128` (`ABI v3`), keeping
  `M > 128` on `bf12_unpack_to_bf16` + cuBLAS.
- `VLLM_NEMOCHONK_BF12_FAST_UNPACK=1` (default `1`): use AoT `libbf12_unpack_gemm.so`
  for zero-alloc, zero-H2D-sync `BF12CSRWeight` unpacking (clean fallback if absent).
- `VLLM_NEMOCHONK_BF12_W2_ZEROSKIP=1` (default `1`): pack `ClampedReLU2FeedForward.w2`
  into per-column `BF12ColSkipWeight` and run fused `Clamped-ReLU^2` + zero-skip GEMV.
- `VLLM_NEMOCHONK_BF12_W2_ZEROSKIP_MAX_M=16` (default `16`): row threshold up to
  which `BF12ColSkipWeight` runs per-column zero-skip GEMV before handing larger
  prefill chunks to AoT transposed scratch unpack + cuBLAS `F.linear`.
- `VLLM_NEMOCHONK_BF12_VERIFY=1` (default `1`): bitwise round-trip verification
  of every packed tensor at model load.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import ctypes
from dataclasses import dataclass
import logging
import os
from typing import TYPE_CHECKING, Any
import weakref

try:
    import torch
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - controller hosts without PyTorch
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

if TYPE_CHECKING:
    import torch

logger = logging.getLogger(__name__)

BF12_LUT_SIZE = 16
BF12_OUTLIER_CODE = 15
_MAX_INT32 = (1 << 31) - 1

_SCRATCH_BUFFERS: dict[tuple[Any, int, Any], Any] = {}
_COLSKIP_WORKSPACES: dict[tuple[Any, int], Any] = {}
_PENDING_BF12_SPECS: list[tuple[int, int, int, Any, Any, Any]] = []
_REGISTERED_COLSKIP_W2: dict[int, weakref.ReferenceType[Any]] = {}
_REGISTERED_LATENT_MOE: dict[int, weakref.ReferenceType[Any]] = {}
_L2_PREFETCHED_PTRS: set[int] = set()
_L2_PREFETCHED_BYTES_BY_PTR: dict[int, int] = {}
_AOT_GEMV_CACHES_BY_PTR: dict[int, list[weakref.ReferenceType[Any]]] = {}
_LAST_AOT_GEMV_STREAM_L2_EVICT: int | None = None
_LAST_AOT_GEMV_L2_PREFETCHED_BYTES: int | None = None

_BF12UG_LIB: ctypes.CDLL | None = None
_BF12UG_LIB_PATH_LOADED: str | None = None
_BF12UG_ABI_LOADED: int = 0
_BF12UG_GEMV_FN: Any = None
_BF12UG_GEMV_V4_FN: Any = None
_BF12UG_GEMV_V5_FN: Any = None
_BF12UG_GEMV_FUSED_V5_FN: Any = None
_BF12UG_GEMV_V6_FN: Any = None
_BF12UG_TC_GEMM_V6_FN: Any = None
_BF12UG_HAS_SM121_TMA_FN: Any = None
_LATENT_MOE_CUSTOM_OP_REGISTERED = False
_LATENT_MOE_CLS_HOOKED = False
_REGISTERED_CLAMPED_RELU2_W1: dict[int, Callable[[], Any]] = {}
_CLAMPED_RELU2_W1_CUSTOM_OP_REGISTERED = False
_CLAMPED_RELU2_FFN_CLS_HOOKED = False
_REGISTERED_ROCE_EXIT_LINEARS: dict[int, weakref.ReferenceType[Any]] = {}
_ROCE_EXIT_LINEAR_CUSTOM_OP_REGISTERED = False
_REGISTERED_EPILOGUE_LINEARS: dict[int, Callable[[], Any]] = {}
_EPILOGUE_LINEAR_CUSTOM_OP_REGISTERED = False


class CBf12RoceDoorbellArgs(ctypes.Structure):
    _fields_ = [
        ("counters", ctypes.c_void_p),
        ("region_base", ctypes.c_uint64),
        ("send_off", ctypes.c_int64),
        ("ctrl_off", ctypes.c_int64),
        ("slot_bytes", ctypes.c_int64),
        ("stage_idx", ctypes.c_int),
        ("rung_idx", ctypes.c_int),
        ("single_lane_max_bytes", ctypes.c_int),
        ("also_write_out_bf16", ctypes.c_int),
        ("enable_pdl", ctypes.c_int),
        ("reserved0", ctypes.c_int),
    ]


class CBf12TailBf16Args(ctypes.Structure):
    _fields_ = [
        ("tail_w_bf16", ctypes.c_void_p),
        ("tail_out_f32", ctypes.c_void_p),
        ("tail_out_stride", ctypes.c_int64),
        ("tail_n_rows", ctypes.c_int),
        ("tail_valid_heads", ctypes.c_int),
        ("tail_num_householder", ctypes.c_int),
        ("reserved0", ctypes.c_int),
    ]


class CBf12Fp8KvWriteArgs(ctypes.Structure):
    _fields_ = [
        ("kv_cache", ctypes.c_void_p),
        ("slot_mapping", ctypes.c_void_p),
        ("group_counters", ctypes.c_void_p),
        ("block_stride_bytes", ctypes.c_int64),
        ("block_size", ctypes.c_int),
        ("max_blocks", ctypes.c_int),
        ("slot_is_i64", ctypes.c_int),
        ("kv_row_offset", ctypes.c_int),
        ("amax_floor", ctypes.c_float),
        ("reserved0", ctypes.c_int),
    ]


def flush_pending_bf12_compiles() -> int:
    """Compile all queued BF12+CSR GEMV shapes in parallel and clear the queue."""
    if not _PENDING_BF12_SPECS:
        return 0
    pending = list(_PENDING_BF12_SPECS)
    _PENDING_BF12_SPECS.clear()
    from .roce_guard import compile_bf12_specs_parallel

    return compile_bf12_specs_parallel(pending)


def is_bf12_trunk_enabled() -> bool:
    return os.environ.get("VLLM_NEMOCHONK_BF12_TRUNK", "1") == "1"


def is_bf12_vit_enabled() -> bool:
    raw = os.environ.get("VLLM_NEMOCHONK_BF12_VIT", "1")
    return raw.strip().lower() not in ("0", "false", "off", "no", "")


def bf12_max_gemv_rows() -> int:
    return int(os.environ.get("VLLM_NEMOCHONK_BF12_MAX_M", "128"))


def is_bf12_verify_enabled() -> bool:
    return os.environ.get("VLLM_NEMOCHONK_BF12_VERIFY", "1") == "1"


def is_bf12_fast_unpack_enabled() -> bool:
    return os.environ.get("VLLM_NEMOCHONK_BF12_FAST_UNPACK", "1") == "1"


def is_bf12_tc_gemm_enabled() -> bool:
    return os.environ.get("VLLM_NEMOCHONK_BF12_TC_GEMM", "1") == "1"


def bf12_tc_gemm_min_m() -> int:
    return int(os.environ.get("VLLM_NEMOCHONK_BF12_TC_MIN_M", "17"))


def is_bf12_aot_gemv_enabled() -> bool:
    return os.environ.get("VLLM_NEMOCHONK_BF12_AOT_GEMV", "1") == "1"


def is_bf12_aot_gemv_stream_l2_enabled() -> bool:
    return os.environ.get("VLLM_NEMOCHONK_BF12_AOT_GEMV_STREAM_L2", "1") == "1"


def bf12_aot_gemv_max_m() -> int:
    return int(os.environ.get("VLLM_NEMOCHONK_BF12_AOT_GEMV_MAX_M", "16"))


def is_bf12_w2_zeroskip_enabled() -> bool:
    return os.environ.get("VLLM_NEMOCHONK_BF12_W2_ZEROSKIP", "0") == "1"


def bf12_w2_zeroskip_max_m() -> int:
    return int(os.environ.get("VLLM_NEMOCHONK_BF12_W2_ZEROSKIP_MAX_M", "16"))


def is_fused_latent_moe_up_enabled() -> bool:
    raw = os.environ.get("VLLM_NEMOCHONK_FUSED_LATENT_MOE_UP", "1")
    return raw.strip().lower() not in ("0", "false", "off", "no", "")


def is_sm121_gdp_fused_prep_enabled() -> bool:
    raw = os.environ.get("VLLM_NEMOCHONK_SM121_GDP_FUSED_PREP", "1")
    return raw.strip().lower() not in ("0", "false", "off", "no", "")


def is_dsa_fused_fp8_kv_write_enabled() -> bool:
    raw = os.environ.get("VLLM_NEMOCHONK_DSA_FUSED_FP8_KV_WRITE", "1")
    return raw.strip().lower() not in ("0", "false", "off", "no", "")


def is_sm121_tma_bf12_tc_enabled() -> bool:
    raw_global = os.environ.get("VLLM_NEMOCHONK_SM121_TMA", "1")
    if raw_global.strip().lower() in ("0", "false", "off", "no", ""):
        return False
    raw_bf12 = os.environ.get("VLLM_NEMOCHONK_SM121_TMA_BF12_TC", "1")
    return raw_bf12.strip().lower() not in ("0", "false", "off", "no", "")


def is_bf12_fused_clamped_relu2_enabled() -> bool:
    raw = os.environ.get("VLLM_NEMOCHONK_BF12_FUSED_CLAMPED_RELU2", "1")
    return raw.strip().lower() not in ("0", "false", "off", "no", "")


def bf12ug_has_sm121_tma() -> bool:
    load_bf12_unpack_gemm_lib()
    if _BF12UG_HAS_SM121_TMA_FN is None:
        return False
    return bool(int(_BF12UG_HAS_SM121_TMA_FN()) != 0)


def is_trunk_roce_exit_layer_name(layer_name: str) -> bool:
    """Return True for the 52 trunk `self_attn.o_proj` and 4 dense trunk `mlp.w2` exit projections."""
    if not layer_name or is_vision_bf12_layer_name(layer_name):
        return False
    if layer_name == "self_attn.o_proj" or layer_name.endswith(".self_attn.o_proj"):
        return True
    if (layer_name == "mlp.w2" or layer_name.endswith(".mlp.w2")) and not layer_name.endswith(
        "shared_experts.w2"
    ):
        return True
    return False


def is_routed_expert_up_proj_layer_name(layer_name: str) -> bool:
    return layer_name == "routed_expert_up_proj" or layer_name.endswith(".routed_expert_up_proj")


def bf12_unpack_gemm_lib_path() -> str:
    return os.environ.get(
        "VLLM_NEMOCHONK_BF12_UNPACK_LIB",
        "/opt/spark-nemochonk/libbf12_unpack_gemm.so",
    )


def reset_bf12_unpack_gemm_lib_cache() -> None:
    """Reset cached `libbf12_unpack_gemm.so` pointers (for offline tests / overrides)."""
    global _BF12UG_LIB, _BF12UG_LIB_PATH_LOADED, _BF12UG_ABI_LOADED
    global _BF12UG_GEMV_FN, _BF12UG_GEMV_V4_FN, _BF12UG_GEMV_V5_FN, _BF12UG_GEMV_FUSED_V5_FN
    global _BF12UG_GEMV_V6_FN, _BF12UG_TC_GEMM_V6_FN, _BF12UG_HAS_SM121_TMA_FN
    _BF12UG_LIB = None
    _BF12UG_LIB_PATH_LOADED = None
    _BF12UG_ABI_LOADED = 0
    _BF12UG_GEMV_FN = None
    _BF12UG_GEMV_V4_FN = None
    _BF12UG_GEMV_V5_FN = None
    _BF12UG_GEMV_FUSED_V5_FN = None
    _BF12UG_GEMV_V6_FN = None
    _BF12UG_TC_GEMM_V6_FN = None
    _BF12UG_HAS_SM121_TMA_FN = None


def bf12ug_loaded_abi() -> int:
    load_bf12_unpack_gemm_lib()
    return _BF12UG_ABI_LOADED


def load_bf12_unpack_gemm_lib() -> ctypes.CDLL | None:
    """Load `/opt/spark-nemochonk/libbf12_unpack_gemm.so` (`ABI v6` / `v5` / `v4` / `v3`), returning None if absent."""
    global _BF12UG_LIB, _BF12UG_LIB_PATH_LOADED, _BF12UG_ABI_LOADED
    global _BF12UG_GEMV_FN, _BF12UG_GEMV_V4_FN, _BF12UG_GEMV_V5_FN, _BF12UG_GEMV_FUSED_V5_FN
    global _BF12UG_GEMV_V6_FN, _BF12UG_TC_GEMM_V6_FN, _BF12UG_HAS_SM121_TMA_FN
    path = bf12_unpack_gemm_lib_path()
    if _BF12UG_LIB_PATH_LOADED == path:
        return _BF12UG_LIB
    _BF12UG_LIB_PATH_LOADED = path
    _BF12UG_LIB = None
    _BF12UG_ABI_LOADED = 0
    _BF12UG_GEMV_FN = None
    _BF12UG_GEMV_V4_FN = None
    _BF12UG_GEMV_V5_FN = None
    _BF12UG_GEMV_FUSED_V5_FN = None
    _BF12UG_GEMV_V6_FN = None
    _BF12UG_TC_GEMM_V6_FN = None
    _BF12UG_HAS_SM121_TMA_FN = None
    if not path or not os.path.isfile(path):
        return None
    try:
        lib = ctypes.CDLL(path)
        vp = ctypes.c_void_p
        ci = ctypes.c_int
        ci64 = ctypes.c_int64
        u32 = ctypes.c_uint32
        cf = ctypes.c_float

        lib.bf12ug_abi_version.argtypes = []
        lib.bf12ug_abi_version.restype = ci
        abi = int(lib.bf12ug_abi_version())
        if abi not in (3, 4, 5, 6):
            logger.warning("[bf12_lossless] ABI mismatch in %s (got %d)", path, abi)
            return None

        lib.bf12ug_workspace_bytes.argtypes = [ci, ci]
        lib.bf12ug_workspace_bytes.restype = ctypes.c_size_t

        lib.bf12ug_unpack_csr_to_bf16.argtypes = [
            vp, vp, vp, vp, ci, ci, ci, u32, u32, u32, u32, vp,
        ]
        lib.bf12ug_unpack_csr_to_bf16.restype = ci

        lib.bf12ug_unpack_colskip_to_bf16_nk.argtypes = [
            vp, vp, vp, vp, vp, ci, ci, ci, u32, u32, u32, u32, vp,
        ]
        lib.bf12ug_unpack_colskip_to_bf16_nk.restype = ci

        lib.bf12ug_colskip_gemv.argtypes = [
            vp, vp, vp, vp, vp, vp, vp, vp, vp, ctypes.POINTER(ci),
            ci, ci, ci, ci, u32, u32, u32, u32, ci, cf, vp,
        ]
        lib.bf12ug_colskip_gemv.restype = ci

        lib.bf12ug_tc_gemm_m17_128.argtypes = [
            vp, vp, vp, vp, vp, vp, vp,
            ci, ci, ci, ci, u32, u32, u32, u32, vp,
        ]
        lib.bf12ug_tc_gemm_m17_128.restype = ci

        lib.bf12ug_gemv_m1_16.argtypes = [
            vp, vp, vp, vp, vp, vp, vp,
            ci, ci, ci, ci, u32, u32, u32, u32, ci, vp,
        ]
        lib.bf12ug_gemv_m1_16.restype = ci

        if abi >= 4:
            lib.bf12ug_gemv_m1_16_v4.argtypes = [
                vp, ci, ci, vp, cf,
                vp, vp, vp, vp, vp, vp, vp,
                ci, ci, ci, ci, u32, u32, u32, u32, ci, vp,
            ]
            lib.bf12ug_gemv_m1_16_v4.restype = ci
            _BF12UG_GEMV_V4_FN = lib.bf12ug_gemv_m1_16_v4

        if abi >= 5:
            roce_p = ctypes.POINTER(CBf12RoceDoorbellArgs)
            tail_p = ctypes.POINTER(CBf12TailBf16Args)
            fp8_p = ctypes.POINTER(CBf12Fp8KvWriteArgs)

            lib.bf12ug_gemv_m1_16_v5.argtypes = [
                vp, vp, vp, vp, vp, vp, vp,
                ci, ci, ci, ci, u32, u32, u32, u32, ci,
                roce_p, tail_p, fp8_p, vp,
            ]
            lib.bf12ug_gemv_m1_16_v5.restype = ci
            _BF12UG_GEMV_V5_FN = lib.bf12ug_gemv_m1_16_v5

            lib.bf12ug_gemv_m1_16_fused_v5.argtypes = [
                vp, ci, ci, vp, cf,
                vp, vp, vp, vp, vp, vp, vp,
                ci, ci, ci, ci, u32, u32, u32, u32, ci,
                roce_p, vp,
            ]
            lib.bf12ug_gemv_m1_16_fused_v5.restype = ci
            _BF12UG_GEMV_FUSED_V5_FN = lib.bf12ug_gemv_m1_16_fused_v5

            lib.bf12ug_gemv_m1_16_tail_bf16_v5.argtypes = [
                vp, vp, vp, vp, vp, vp, vp,
                ci, ci, ci, ci, u32, u32, u32, u32, ci,
                vp, vp, ci, ci, vp,
            ]
            lib.bf12ug_gemv_m1_16_tail_bf16_v5.restype = ci

            lib.bf12ug_gemv_m1_16_fp8_kv_v5.argtypes = [
                vp, vp, vp, vp, vp, vp, vp,
                ci, ci, ci, ci, u32, u32, u32, u32, ci,
                vp, ci64, ci, ci, vp, ci, vp, cf, vp,
            ]
            lib.bf12ug_gemv_m1_16_fp8_kv_v5.restype = ci

        if abi >= 6:
            roce_p = ctypes.POINTER(CBf12RoceDoorbellArgs)

            lib.bf12ug_has_sm121_tma.argtypes = []
            lib.bf12ug_has_sm121_tma.restype = ci
            _BF12UG_HAS_SM121_TMA_FN = lib.bf12ug_has_sm121_tma

            lib.bf12ug_last_tc_used_tma.argtypes = []
            lib.bf12ug_last_tc_used_tma.restype = ci

            lib.bf12ug_tc_tma_smem_bytes.argtypes = []
            lib.bf12ug_tc_tma_smem_bytes.restype = ctypes.c_size_t

            v6_sig = [
                vp, ci, ci, vp, cf,
                vp, vp, vp, vp, vp, vp, vp,
                ci, ci, ci, ci, u32, u32, u32, u32,
                ci, cf, roce_p, vp,
            ]
            lib.bf12ug_gemv_m1_16_v6.argtypes = v6_sig
            lib.bf12ug_gemv_m1_16_v6.restype = ci
            _BF12UG_GEMV_V6_FN = lib.bf12ug_gemv_m1_16_v6

            lib.bf12ug_tc_gemm_m17_128_v6.argtypes = v6_sig
            lib.bf12ug_tc_gemm_m17_128_v6.restype = ci
            _BF12UG_TC_GEMM_V6_FN = lib.bf12ug_tc_gemm_m17_128_v6

        _BF12UG_LIB = lib
        _BF12UG_ABI_LOADED = abi
        _BF12UG_GEMV_FN = lib.bf12ug_gemv_m1_16
        return lib
    except OSError as exc:
        logger.warning("[bf12_lossless] failed to load %s: %s", path, exc)
        return None


def pack_exp_lut_u32(exp_lut: Sequence[int] | Any) -> tuple[int, int, int, int]:
    """Pack a 16-entry BF12 exponent LUT into 4 little-endian `uint32` words."""
    if torch is not None and isinstance(exp_lut, torch.Tensor):
        vals = [int(v) & 0xFF for v in exp_lut.detach().cpu().tolist()]
    else:
        vals = [int(v) & 0xFF for v in exp_lut]
    if len(vals) != BF12_LUT_SIZE:
        raise ValueError(f"exp_lut must have length {BF12_LUT_SIZE}, got {len(vals)}")
    if vals[BF12_OUTLIER_CODE] != 0:
        raise ValueError(f"exp_lut[{BF12_OUTLIER_CODE}] must be 0, got {vals[BF12_OUTLIER_CODE]}")
    return (
        vals[0] | (vals[1] << 8) | (vals[2] << 16) | (vals[3] << 24),
        vals[4] | (vals[5] << 8) | (vals[6] << 16) | (vals[7] << 24),
        vals[8] | (vals[9] << 8) | (vals[10] << 16) | (vals[11] << 24),
        vals[12] | (vals[13] << 8) | (vals[14] << 16) | (vals[15] << 24),
    )


def is_eligible_bf12_shape(
    n: int, k: int, *, min_n: int = 256, min_k: int = 128
) -> bool:
    """Return True if a `(N, K)` BF16 linear meets BF12+CSR geometry and size floors."""
    return (
        n >= min_n
        and k >= min_k
        and n % 16 == 0
        and k % 128 == 0
        and k <= 65535
    )


def _is_excluded_bf12_trunk_layer(layer_name: str) -> bool:
    """Exclude standalone router `.gate`, `.w_decay_beta`, and `.conv1d` while keeping `self_attn.wqkv_gate`."""
    return layer_name in ("w_decay_beta", "conv1d", "gate") or layer_name.endswith(
        (".w_decay_beta", ".conv1d", ".gate")
    )


def is_eligible_bf12_colskip_shape(
    n: int, k: int, *, min_n: int = 256, min_k: int = 512
) -> bool:
    """Return True if a `(N, K)` `w2` BF16 linear meets per-column `BF12ColSkipWeight` geometry."""
    return (
        n >= min_n
        and k >= min_k
        and n % 16 == 0
        and k % 16 == 0
        and n <= 65535
        and k <= 16384
    )


def is_vision_bf12_layer_name(layer_name: str) -> bool:
    """Return True when `layer_name` belongs to Pixtral ViT, PatchMerger, or VisionLanguageAdapter."""
    return (
        "vision_encoder" in layer_name
        or "vision_tower" in layer_name
        or "patch_merger" in layer_name
        or "vision_language" in layer_name
    )


def is_eligible_bf12_vision_shape(n: int, k: int) -> bool:
    """Return True if a 2-D `(N, K)` Pixtral ViT / Merger / Adapter weight meets BF12+CSR geometry."""
    return is_eligible_bf12_shape(n, k, min_n=256, min_k=512)


def is_w2_colskip_layer_name(layer_name: str) -> bool:
    if is_vision_bf12_layer_name(layer_name):
        return False
    return layer_name.endswith(("shared_experts.w2", "mlp.w2"))


@dataclass(frozen=True)
class BF12ColSkipWeight:
    """Per-column contiguous lossless BF12+CSR representation of `W` `[N, K]` via `W_T` `[K, N]`.

    Row `k` of `sm_u8` (`uint8 [K, N]`) and `exp4_u8` (`uint8 [K, N // 2]`) stores
    column `k` of `W` contiguously (`1.5 Bytes/weight`), allowing Stage-2 GEMV to
    skip 100% of DRAM bytes for every individual intermediate column `k` whose
    `clamped_relu2` activation is zero across the active `M` tokens.
    """

    sm_u8: torch.Tensor        # uint8 [K, N]
    exp4_u8: torch.Tensor      # uint8 [K, N // 2]
    csr_row_ptr: torch.Tensor  # int32 [K + 1] (indexed by column k of W)
    csr_col_val: torch.Tensor  # uint32 [nnz]  ((bf16_bits << 16) | n_idx)
    exp_lut: tuple[int, ...]
    lut_u32: tuple[int, int, int, int]
    out_features: int          # N (output hidden dim of W, e.g. 5632)
    in_features: int           # K (intermediate dim of W, e.g. 2048, 2560, 7552)

    @property
    def shape(self) -> tuple[int, int]:
        return (self.out_features, self.in_features)

    @property
    def device(self) -> torch.device:
        return self.sm_u8.device

    @property
    def nnz(self) -> int:
        return int(self.csr_col_val.numel())

    @property
    def total_bytes(self) -> int:
        return (
            int(self.sm_u8.numel() * self.sm_u8.element_size())
            + int(self.exp4_u8.numel() * self.exp4_u8.element_size())
            + int(self.csr_row_ptr.numel() * self.csr_row_ptr.element_size())
            + int(self.csr_col_val.numel() * self.csr_col_val.element_size())
        )


def pack_bf12_colskip_weight(weight: torch.Tensor) -> BF12ColSkipWeight:
    """Losslessly pack a contiguous `[N, K]` BF16 weight into per-column `BF12ColSkipWeight`."""
    if not isinstance(weight, torch.Tensor) or weight.dtype != torch.bfloat16:
        raise ValueError(f"weight must be a bfloat16 Tensor, got {type(weight)}")
    if weight.ndim != 2 or not weight.is_contiguous():
        raise ValueError(f"weight must be contiguous 2-D [N, K], got {tuple(weight.shape)}")
    n, k = int(weight.shape[0]), int(weight.shape[1])
    if n <= 0 or k <= 0 or n % 16 != 0 or k % 16 != 0 or n > 65535 or k > 16384:
        raise ValueError(f"invalid BF12ColSkipWeight shape ({n}, {k})")

    with torch.no_grad():
        wt = weight.detach().t().contiguous()  # [K, N]
        device = wt.device
        u16 = wt.view(torch.uint16).to(torch.int32)
        exps = (u16 >> 7) & 0xFF
        pos_zero = u16 == 0

        counts = torch.bincount(exps.flatten(), minlength=256)
        counts[0] = counts[0] - pos_zero.sum()
        _, top_idx = torch.sort(counts, descending=True, stable=True)
        top15 = torch.sort(top_idx[:15]).values.to(torch.uint8)

        lut = torch.zeros(BF12_LUT_SIZE, dtype=torch.uint8, device=device)
        lut[:15] = top15
        lut[BF12_OUTLIER_CODE] = 0

        inv = torch.full((256,), BF12_OUTLIER_CODE, dtype=torch.uint8, device=device)
        inv[top15.to(torch.int64)] = torch.arange(15, dtype=torch.uint8, device=device)

        codes = inv[exps]
        outlier_code = torch.tensor(BF12_OUTLIER_CODE, dtype=torch.uint8, device=device)
        codes = torch.where(pos_zero, outlier_code, codes)
        is_outlier = (codes == BF12_OUTLIER_CODE) & (~pos_zero)

        sign = ((u16 >> 15) & 1).to(torch.uint8)
        mant = (u16 & 0x7F).to(torch.uint8)
        sm_u8 = torch.where(is_outlier, torch.zeros_like(mant), (sign << 7) | mant).contiguous()
        exp4_u8 = (codes[:, 0::2] | (codes[:, 1::2] << 4)).contiguous()

        out_k, out_n = torch.nonzero(is_outlier, as_tuple=True)
        if out_k.numel() > _MAX_INT32:
            raise ValueError(f"outlier count {out_k.numel()} exceeds int32 CSR capacity")
        if out_k.numel() > 0:
            out_vals = u16[out_k, out_n].to(torch.int64)
            col_val = (
                ((out_vals << 16) | out_n.to(torch.int64)).to(torch.uint32).contiguous()
            )
            row_counts = torch.bincount(out_k, minlength=k)
            row_ptr = torch.zeros(k + 1, dtype=torch.int32, device=device)
            row_ptr[1:] = torch.cumsum(row_counts, dim=0).to(torch.int32)
        else:
            col_val = torch.empty((0,), dtype=torch.uint32, device=device)
            row_ptr = torch.zeros(k + 1, dtype=torch.int32, device=device)

        exp_lut = tuple(int(v) for v in lut.cpu().tolist())
        return BF12ColSkipWeight(
            sm_u8=sm_u8,
            exp4_u8=exp4_u8,
            csr_row_ptr=row_ptr,
            csr_col_val=col_val,
            exp_lut=exp_lut,
            lut_u32=pack_exp_lut_u32(exp_lut),
            out_features=n,
            in_features=k,
        )


def unpack_bf12_colskip_weight_reference(weight: BF12ColSkipWeight) -> torch.Tensor:
    """Pure-PyTorch reference unpack of `BF12ColSkipWeight` back to `[N, K]` BF16."""
    n, k = weight.shape
    device = weight.device
    with torch.no_grad():
        codes = torch.empty((k, n), dtype=torch.uint8, device=device)
        codes[:, 0::2] = weight.exp4_u8 & 0x0F
        codes[:, 1::2] = (weight.exp4_u8 >> 4) & 0x0F
        lut_t = torch.tensor(weight.exp_lut, dtype=torch.uint8, device=device)
        exps = lut_t[codes.to(torch.int64)].to(torch.int32)
        sm_i = weight.sm_u8.to(torch.int32)
        u16_kn = (((sm_i & 0x80) << 8) | (exps << 7) | (sm_i & 0x7F)).to(torch.uint16)
        if weight.nnz > 0:
            row_counts = (weight.csr_row_ptr[1:] - weight.csr_row_ptr[:-1]).to(torch.int64)
            out_k = torch.repeat_interleave(
                torch.arange(k, device=device, dtype=torch.int64), row_counts
            )
            cv = weight.csr_col_val.to(torch.int64)
            out_n = cv & 0xFFFF
            out_v = ((cv >> 16) & 0xFFFF).to(torch.uint16)
            u16_kn.view(torch.int16)[out_k, out_n] = out_v.view(torch.int16)
        return u16_kn.view(torch.bfloat16).t().contiguous()


def _stream_handle(device: torch.device) -> int:
    if torch is not None and device.type == "cuda":
        return int(torch.cuda.current_stream(device).cuda_stream)
    return 0


def _get_unpack_scratch(
    device: torch.device, n: int, k: int
) -> torch.Tensor:
    key = (device, _stream_handle(device), torch.bfloat16)
    needed = n * k
    buf = _SCRATCH_BUFFERS.get(key)
    if buf is None or buf.numel() < needed:
        buf = torch.empty(needed, dtype=torch.bfloat16, device=device)
        _SCRATCH_BUFFERS[key] = buf
    return buf[:needed].view(n, k)


def _get_colskip_workspace(
    lib: ctypes.CDLL, device: torch.device, m: int, k: int
) -> torch.Tensor:
    key = (device, _stream_handle(device))
    cap_m = max(int(m), 128, bf12_w2_zeroskip_max_m())
    cap_k = max(int(k), 8192)
    needed = int(lib.bf12ug_workspace_bytes(cap_m, cap_k))
    buf = _COLSKIP_WORKSPACES.get(key)
    if buf is None or buf.numel() < needed:
        buf = torch.empty(needed, dtype=torch.uint8, device=device)
        _COLSKIP_WORKSPACES[key] = buf
    return buf


def fast_unpack_bf12_csr_weight(
    packed: Any,
    *,
    out: torch.Tensor | None = None,
    lut_u32: tuple[int, int, int, int] | None = None,
) -> torch.Tensor | None:
    """AoT native unpack of `BF12CSRWeight` into `out` (`[N, K]` BF16) with 0 allocations."""
    if not is_bf12_fast_unpack_enabled():
        return None
    lib = load_bf12_unpack_gemm_lib()
    if lib is None:
        return None

    n = int(packed.out_features)
    k = int(packed.in_features)
    device = packed.packed_dense.device
    if out is None:
        out = torch.empty((n, k), dtype=torch.bfloat16, device=device)
    if lut_u32 is None:
        lut_u32 = getattr(packed, "lut_u32", None) or pack_exp_lut_u32(packed.exp_lut)
    nnz = int(packed.csr_col_val.numel())
    err = int(
        lib.bf12ug_unpack_csr_to_bf16(
            ctypes.c_void_p(packed.packed_dense.data_ptr()),
            ctypes.c_void_p(packed.csr_row_ptr.data_ptr()),
            ctypes.c_void_p(packed.csr_col_val.data_ptr() if nnz > 0 else 0),
            ctypes.c_void_p(out.data_ptr()),
            n,
            k,
            nnz,
            int(lut_u32[0]) & 0xFFFFFFFF,
            int(lut_u32[1]) & 0xFFFFFFFF,
            int(lut_u32[2]) & 0xFFFFFFFF,
            int(lut_u32[3]) & 0xFFFFFFFF,
            ctypes.c_void_p(_stream_handle(device)),
        )
    )
    if err != 0:
        raise RuntimeError(f"bf12ug_unpack_csr_to_bf16 failed with code {err}")
    return out


class BF12AotGemvCache:
    """Pre-cached raw C integer pointers & metadata for zero-lookup `bf12ug_gemv_m1_16_v4` dispatch."""

    __slots__ = (
        "__weakref__",
        "packed_dense_ptr",
        "csr_row_ptr_ptr",
        "csr_col_val_ptr",
        "lut0",
        "lut1",
        "lut2",
        "lut3",
        "n_rows",
        "k_cols",
        "nnz",
        "l2_prefetched_flag",
        "l2_prefetched_bytes",
        "packed_ref",
    )

    def __init__(
        self,
        *,
        packed_dense_ptr: int,
        csr_row_ptr_ptr: int,
        csr_col_val_ptr: int,
        lut0: int,
        lut1: int,
        lut2: int,
        lut3: int,
        n_rows: int,
        k_cols: int,
        nnz: int,
        l2_prefetched_flag: bool,
        l2_prefetched_bytes: int = 0,
        packed_ref: Any = None,
    ) -> None:
        self.packed_dense_ptr = packed_dense_ptr
        self.csr_row_ptr_ptr = csr_row_ptr_ptr
        self.csr_col_val_ptr = csr_col_val_ptr
        self.lut0 = lut0
        self.lut1 = lut1
        self.lut2 = lut2
        self.lut3 = lut3
        self.n_rows = n_rows
        self.k_cols = k_cols
        self.nnz = nnz
        self.l2_prefetched_flag = l2_prefetched_flag
        self.l2_prefetched_bytes = int(l2_prefetched_bytes)
        self.packed_ref = packed_ref


def _sync_packed_l2_flag(packed: Any, prefetched: bool, prefetched_bytes: int) -> None:
    if packed is None:
        return
    try:
        object.__setattr__(packed, "l2_prefetched_flag", bool(prefetched))
        object.__setattr__(packed, "l2_prefetched_bytes", int(prefetched_bytes))
    except Exception:  # noqa: BLE001
        pass


def register_bf12_l2_prefetched_ptr(
    ptr: int,
    *,
    prefetched: bool = True,
    prefetched_bytes: int | None = None,
) -> None:
    """Record a GPU weight pointer (and exact prefetched head byte range) registered with `l2_prefetch`."""
    p = int(ptr)
    if p <= 0:
        return
    if prefetched:
        _L2_PREFETCHED_PTRS.add(p)
        if prefetched_bytes is None or int(prefetched_bytes) < 0:
            _L2_PREFETCHED_BYTES_BY_PTR[p] = -1
        else:
            nb = int(prefetched_bytes)
            prev_nb = _L2_PREFETCHED_BYTES_BY_PTR.get(p)
            if prev_nb == -1:
                _L2_PREFETCHED_BYTES_BY_PTR[p] = -1
            else:
                _L2_PREFETCHED_BYTES_BY_PTR[p] = max(int(prev_nb or 0), nb)
        resolved_bytes = int(_L2_PREFETCHED_BYTES_BY_PTR[p])
    else:
        _L2_PREFETCHED_PTRS.discard(p)
        _L2_PREFETCHED_BYTES_BY_PTR.pop(p, None)
        resolved_bytes = 0
    refs = _AOT_GEMV_CACHES_BY_PTR.get(p)
    if not refs:
        return
    alive: list[weakref.ReferenceType[Any]] = []
    for ref in refs:
        cache = ref()
        if cache is not None:
            cache.l2_prefetched_flag = bool(prefetched)
            cache.l2_prefetched_bytes = resolved_bytes
            packed = cache.packed_ref() if cache.packed_ref is not None else None
            _sync_packed_l2_flag(packed, bool(prefetched), resolved_bytes)
            alive.append(ref)
    if alive:
        _AOT_GEMV_CACHES_BY_PTR[p] = alive
    else:
        _AOT_GEMV_CACHES_BY_PTR.pop(p, None)


def register_bf12_l2_prefetched_weight(
    target: Any,
    *,
    prefetched: bool = True,
    prefetched_bytes: int | None = None,
) -> None:
    """Mark a `LinearBase` module, `BF12CSRWeight`, or `packed_dense` tensor as `l2_prefetch`-managed."""
    if target is None:
        return
    packed = getattr(target, "_bf12_csr_weight", None)
    if packed is not None:
        target = packed
    dense = getattr(target, "packed_dense", None)
    if torch is not None and isinstance(dense, torch.Tensor):
        ensure_bf12_aot_gemv_cache(target)
        register_bf12_l2_prefetched_ptr(
            int(dense.data_ptr()),
            prefetched=prefetched,
            prefetched_bytes=prefetched_bytes,
        )
        csr_cv = getattr(target, "csr_col_val", None)
        if isinstance(csr_cv, torch.Tensor) and csr_cv.numel() > 0:
            register_bf12_l2_prefetched_ptr(
                int(csr_cv.data_ptr()),
                prefetched=prefetched,
                prefetched_bytes=None if prefetched_bytes is None else prefetched_bytes,
            )
        return
    if torch is not None and isinstance(target, torch.Tensor) and target.numel() > 0:
        register_bf12_l2_prefetched_ptr(
            int(target.data_ptr()),
            prefetched=prefetched,
            prefetched_bytes=prefetched_bytes,
        )


_AOT_LIVE_CACHE_BY_DENSE_PTR: dict[int, tuple[Any, BF12AotGemvCache]] = {}


def clear_bf12_l2_prefetched_registry() -> None:
    """Clear all registered `l2_prefetch` pointers and reset cached `l2_prefetched_flag` / `l2_prefetched_bytes`."""
    ptrs = list(_L2_PREFETCHED_PTRS)
    _L2_PREFETCHED_PTRS.clear()
    _L2_PREFETCHED_BYTES_BY_PTR.clear()
    for p in ptrs:
        register_bf12_l2_prefetched_ptr(p, prefetched=False)


def ensure_bf12_aot_gemv_cache(
    packed: Any,
    *,
    lut_u32: tuple[int, int, int, int] | None = None,
) -> BF12AotGemvCache:
    """Pre-cache raw C integer pointers & LUT words directly on `packed` (`0` runtime lookups)."""
    existing = getattr(packed, "_aot_gemv_cache", None)
    dense_tensor = packed.packed_dense
    dense_ptr = int(dense_tensor.data_ptr())
    if isinstance(existing, BF12AotGemvCache) and existing.packed_dense_ptr == dense_ptr:
        return existing

    live_entry = _AOT_LIVE_CACHE_BY_DENSE_PTR.get(dense_ptr)
    if live_entry is not None:
        prev_dense_ref, prev_cache = live_entry
        if prev_dense_ref() is dense_tensor:
            return prev_cache
        # Address `dense_ptr` was recycled after a previous tensor was freed:
        _AOT_LIVE_CACHE_BY_DENSE_PTR.pop(dense_ptr, None)
        _AOT_GEMV_CACHES_BY_PTR.pop(dense_ptr, None)
        _L2_PREFETCHED_PTRS.discard(dense_ptr)
        _L2_PREFETCHED_BYTES_BY_PTR.pop(dense_ptr, None)

    if lut_u32 is None:
        lut_u32 = getattr(packed, "lut_u32", None) or pack_exp_lut_u32(packed.exp_lut)
    nnz = int(packed.csr_col_val.numel())
    row_ptr_ptr = int(packed.csr_row_ptr.data_ptr())
    col_val_ptr = int(packed.csr_col_val.data_ptr()) if nnz > 0 else 0
    l0 = int(lut_u32[0]) & 0xFFFFFFFF
    l1 = int(lut_u32[1]) & 0xFFFFFFFF
    l2 = int(lut_u32[2]) & 0xFFFFFFFF
    l3 = int(lut_u32[3]) & 0xFFFFFFFF
    n_rows = int(packed.out_features)
    k_cols = int(packed.in_features)
    prefetched = bool(
        dense_ptr in _L2_PREFETCHED_PTRS
        or getattr(packed, "l2_prefetched_flag", False)
        or getattr(packed.packed_dense, "_l2_prefetched", False)
    )
    if dense_ptr in _L2_PREFETCHED_BYTES_BY_PTR:
        prefetched_bytes = int(_L2_PREFETCHED_BYTES_BY_PTR[dense_ptr])
    elif prefetched:
        raw_pb = getattr(packed, "l2_prefetched_bytes", None)
        prefetched_bytes = int(raw_pb) if (raw_pb is not None and int(raw_pb) != 0) else -1
    else:
        prefetched_bytes = 0

    try:
        packed_ref = weakref.ref(packed)
    except TypeError:
        packed_ref = None

    cache = BF12AotGemvCache(
        packed_dense_ptr=dense_ptr,
        csr_row_ptr_ptr=row_ptr_ptr,
        csr_col_val_ptr=col_val_ptr,
        lut0=l0,
        lut1=l1,
        lut2=l2,
        lut3=l3,
        n_rows=n_rows,
        k_cols=k_cols,
        nnz=nnz,
        l2_prefetched_flag=prefetched,
        l2_prefetched_bytes=prefetched_bytes,
        packed_ref=packed_ref,
    )
    _AOT_GEMV_CACHES_BY_PTR.setdefault(dense_ptr, []).append(weakref.ref(cache))
    try:
        def _on_dense_dead(
            _r: Any,
            _p: int = dense_ptr,
            _live: Any = _AOT_LIVE_CACHE_BY_DENSE_PTR,
            _caches: Any = _AOT_GEMV_CACHES_BY_PTR,
            _ptrs: Any = _L2_PREFETCHED_PTRS,
            _bytes: Any = _L2_PREFETCHED_BYTES_BY_PTR,
        ) -> None:
            if _live is None:
                return
            cur = _live.get(_p)
            if cur is not None and cur[0] is _r:
                _live.pop(_p, None)
                if _caches is not None:
                    _caches.pop(_p, None)
                if _ptrs is not None:
                    _ptrs.discard(_p)
                if _bytes is not None:
                    _bytes.pop(_p, None)

        _AOT_LIVE_CACHE_BY_DENSE_PTR[dense_ptr] = (
            weakref.ref(dense_tensor, _on_dense_dead),
            cache,
        )
    except TypeError:
        pass

    try:
        object.__setattr__(packed, "packed_dense_ptr", dense_ptr)
        object.__setattr__(packed, "csr_row_ptr_ptr", row_ptr_ptr)
        object.__setattr__(packed, "csr_col_val_ptr", col_val_ptr)
        object.__setattr__(packed, "lut0", l0)
        object.__setattr__(packed, "lut1", l1)
        object.__setattr__(packed, "lut2", l2)
        object.__setattr__(packed, "lut3", l3)
        object.__setattr__(packed, "n_rows", n_rows)
        object.__setattr__(packed, "k_cols", k_cols)
        object.__setattr__(packed, "l2_prefetched_flag", prefetched)
        object.__setattr__(packed, "l2_prefetched_bytes", prefetched_bytes)
        object.__setattr__(packed, "_aot_gemv_cache", cache)
    except Exception:  # noqa: BLE001
        pass
    return cache


def resolve_bf12_aot_gemv_l2_prefetched_bytes(packed_or_cache: Any) -> int:
    """Return `-1` (all `__ldg`), `0` (all `L2::evict_first`), or `> 0` head byte threshold (`ABI v4`)."""
    cache = (
        packed_or_cache
        if isinstance(packed_or_cache, BF12AotGemvCache)
        else ensure_bf12_aot_gemv_cache(packed_or_cache)
    )
    if not is_bf12_aot_gemv_stream_l2_enabled():
        return -1
    if not cache.l2_prefetched_flag:
        return 0
    return int(cache.l2_prefetched_bytes) if int(cache.l2_prefetched_bytes) != 0 else -1


def resolve_bf12_aot_gemv_stream_l2_evict(packed_or_cache: Any) -> int:
    """Return `0` (`__ldg`) when `l2_prefetch`-registered or stream-L2 disabled, else `1` (`L2::evict_first`)."""
    return 1 if resolve_bf12_aot_gemv_l2_prefetched_bytes(packed_or_cache) == 0 else 0


def last_bf12_aot_gemv_stream_l2_evict() -> int | None:
    """Return the `stream_l2_evict` flag passed on the most recent `bf12ug_gemv_m1_16*` call."""
    return _LAST_AOT_GEMV_STREAM_L2_EVICT


def last_bf12_aot_gemv_l2_prefetched_bytes() -> int | None:
    """Return the `l2_prefetched_bytes` threshold passed on the most recent `bf12ug_gemv_m1_16_v4`/`v5` call."""
    return _LAST_AOT_GEMV_L2_PREFETCHED_BYTES


# ---------------------------------------------------------------------------
# Wave 10 Attachments:
# - Track 10A-1: `tag_bf12_roce_exit_linear` (`self_attn.o_proj`, dense `mlp.w2`)
# - Track 10C-1: `attach_bf12_tail_bf16_projection` (`wqkv_gate` + `w_decay_beta`)
# - Track 10D-2: `attach_bf12_fp8_kv_epilogue` (`qkv_proj` + `fp8_ds_mla` KV write)
# ---------------------------------------------------------------------------


@dataclass
class _BF12TailBf16Spec:
    tail_weight: torch.Tensor
    tail_out_buf: torch.Tensor
    tail_n_rows: int
    valid_heads: int
    num_householder: int = 3
    last_m: int = 0


@dataclass
class _BF12Fp8KvEpilogueSpec:
    group_counters: torch.Tensor
    amax_floor: float
    kv_row_offset: int
    kv_cache: Any = None
    kv_cache_getter: Callable[[], Any] | None = None
    slot_mapping: Any = None
    slot_mapping_getter: Callable[[], Any] | None = None
    written_last_step: bool = False
    last_m: int = 0


def attach_bf12_tail_bf16_projection(
    linear_mod: Any,
    tail_weight: torch.Tensor,
    valid_heads: int,
    *,
    num_householder: int = 3,
    max_m: int = 16,
) -> bool:
    """Track 10C-1: Attach trailing BF16 `w_decay_beta` (`[56, 5632]`) CTAs onto `wqkv_gate` (`ABI v5`).

    Pre-allocates a persistent `float32[max_m, tail_n_rows]` buffer (`0` per-step allocs)
    populated with `0-ULP` parity to `sm121_gdp.cu`'s `prep_accum_k_tile_thread` whenever
    `VLLM_NEMOCHONK_SM121_GDP_FUSED_PREP=1` and `1 <= M <= 16`.
    """
    if torch is None or linear_mod is None or not isinstance(tail_weight, torch.Tensor):
        return False
    if tail_weight.dtype != torch.bfloat16 or tail_weight.ndim != 2:
        raise ValueError(
            f"tail_weight must be 2-D bfloat16 [N_tail, K], got {tail_weight.dtype} {tuple(tail_weight.shape)}"
        )
    w_contig = tail_weight.detach().contiguous()
    tail_n = int(w_contig.shape[0])
    cap_m = max(16, int(max_m))
    out_buf = torch.zeros((cap_m, tail_n), dtype=torch.float32, device=w_contig.device)
    linear_mod._bf12_tail_bf16_spec = _BF12TailBf16Spec(
        tail_weight=w_contig,
        tail_out_buf=out_buf,
        tail_n_rows=tail_n,
        valid_heads=int(valid_heads),
        num_householder=int(num_householder),
        last_m=0,
    )
    linear_mod._nemochonk_epilogue_id = register_epilogue_linear(linear_mod)
    if not _EPILOGUE_LINEAR_CUSTOM_OP_REGISTERED:
        _ensure_epilogue_linear_custom_op_registered()
    return True


def get_bf12_tail_bf16_output(linear_mod: Any, *, m: int | None = None) -> torch.Tensor | None:
    """Return the `float32 [M, tail_n_rows]` trailing projection output produced by the last `v5` GEMV, or `None`."""
    spec: _BF12TailBf16Spec | None = getattr(linear_mod, "_bf12_tail_bf16_spec", None)
    if spec is None or spec.last_m <= 0:
        return None
    if m is not None and int(m) != spec.last_m:
        return None
    return spec.tail_out_buf[: spec.last_m]


def _resolve_fp8_kv_cache_layout(kv_cache: Any) -> tuple[int, int, int, int] | None:
    """Resolve `(ptr, block_stride_bytes, block_size, max_blocks)` for a `528`-B/row `fp8_ds_mla` KV cache."""
    if torch is None or not isinstance(kv_cache, torch.Tensor) or kv_cache.ndim < 2:
        return None
    u8 = kv_cache.view(torch.uint8) if kv_cache.element_size() == 1 else None
    if u8 is None:
        elem_sz = int(kv_cache.element_size())
        row_bytes = int(kv_cache.shape[-1]) * elem_sz
        if row_bytes != 528:
            return None
        max_blocks = int(kv_cache.shape[0])
        block_size = int(kv_cache.shape[1])
        block_stride_bytes = int(kv_cache.stride(0)) * elem_sz
        return (int(kv_cache.data_ptr()), block_stride_bytes, block_size, max_blocks)
    if int(u8.shape[-1]) != 528:
        return None
    if u8.ndim == 3:
        max_blocks = int(u8.shape[0])
        block_size = int(u8.shape[1])
        block_stride_bytes = int(u8.stride(0))
    elif u8.ndim == 4 and int(u8.shape[2]) == 1:
        max_blocks = int(u8.shape[0])
        block_size = int(u8.shape[1])
        block_stride_bytes = int(u8.stride(0))
    elif u8.ndim == 2:
        # Flat `[num_slots, 528]` layout (`block_size = 1`, `max_blocks = num_slots`):
        max_blocks = int(u8.shape[0])
        block_size = 1
        block_stride_bytes = int(u8.stride(0))
    else:
        return None
    if block_size <= 0 or max_blocks <= 0 or block_stride_bytes < block_size * 528:
        return None
    return (int(u8.data_ptr()), block_stride_bytes, block_size, max_blocks)


def attach_bf12_fp8_kv_epilogue(
    linear_mod: Any,
    *,
    kv_cache: Any = None,
    kv_cache_getter: Callable[[], Any] | None = None,
    slot_mapping: Any = None,
    slot_mapping_getter: Callable[[], Any] | None = None,
    scale_floor: float = 1e-12,
    kv_row_offset: int | None = None,
    device: Any = None,
) -> bool:
    """Track 10D-2: Attach 4-group trailing-CTA `fp8_ds_mla` KV write onto `qkv_proj` (`[3328, 5632]`, `ABI v5`)."""
    if torch is None or linear_mod is None:
        return False
    packed = getattr(linear_mod, "_bf12_csr_weight", None)
    dev = (
        device
        if device is not None
        else (
            packed.packed_dense.device
            if packed is not None
            else (
                kv_cache.device
                if isinstance(kv_cache, torch.Tensor)
                else getattr(getattr(linear_mod, "weight", None), "device", "cpu")
            )
        )
    )
    counters = torch.zeros((4,), dtype=torch.int32, device=dev)
    n_rows = (
        int(packed.out_features)
        if packed is not None
        else int(getattr(linear_mod, "_bf12_orig_shape", (3328, 0))[0])
    )
    eff_offset = int(n_rows - 512) if kv_row_offset is None else int(kv_row_offset)
    amax_floor = float(448.0 * float(scale_floor))
    linear_mod._bf12_fp8_kv_spec = _BF12Fp8KvEpilogueSpec(
        group_counters=counters,
        amax_floor=amax_floor,
        kv_row_offset=eff_offset,
        kv_cache=kv_cache,
        kv_cache_getter=kv_cache_getter,
        slot_mapping=slot_mapping,
        slot_mapping_getter=slot_mapping_getter,
        written_last_step=False,
        last_m=0,
    )
    linear_mod._nemochonk_epilogue_id = register_epilogue_linear(linear_mod)
    if not _EPILOGUE_LINEAR_CUSTOM_OP_REGISTERED:
        _ensure_epilogue_linear_custom_op_registered()
    return True


def set_bf12_fp8_kv_runtime_context(
    linear_mod: Any,
    *,
    kv_cache: Any = None,
    slot_mapping: Any = None,
) -> None:
    """Update dynamic `kv_cache` and/or `slot_mapping` tensor reference on an attached `qkv_proj` module."""
    spec: _BF12Fp8KvEpilogueSpec | None = getattr(linear_mod, "_bf12_fp8_kv_spec", None)
    if spec is None:
        return
    if kv_cache is not None:
        spec.kv_cache = kv_cache
    if slot_mapping is not None:
        spec.slot_mapping = slot_mapping


def was_bf12_fp8_kv_written(linear_mod: Any, *, m: int | None = None) -> bool:
    spec: _BF12Fp8KvEpilogueSpec | None = getattr(linear_mod, "_bf12_fp8_kv_spec", None)
    if spec is None or not spec.written_last_step:
        return False
    return True if m is None else (spec.last_m == int(m))


def consume_bf12_fp8_kv_written(linear_mod: Any, *, m: int | None = None) -> bool:
    """Atomically check and clear the per-step `fp8_ds_mla` KV-written flag (turns `_write_fp8_rows_kernel` into a 0-launch no-op)."""
    spec: _BF12Fp8KvEpilogueSpec | None = getattr(linear_mod, "_bf12_fp8_kv_spec", None)
    if spec is None or not spec.written_last_step:
        return False
    if m is not None and spec.last_m != int(m):
        spec.written_last_step = False
        return False
    spec.written_last_step = False
    return True


def _weak_or_strong_ref(obj: Any) -> Callable[[], Any]:
    try:
        return weakref.ref(obj)
    except TypeError:
        return lambda _o=obj: _o


def register_roce_exit_linear(layer: Any) -> int:
    lid = id(layer)
    _REGISTERED_ROCE_EXIT_LINEARS[lid] = _weak_or_strong_ref(layer)  # type: ignore[assignment]
    return lid


def register_epilogue_linear(layer: Any) -> int:
    lid = id(layer)
    _REGISTERED_EPILOGUE_LINEARS[lid] = _weak_or_strong_ref(layer)
    return lid


def tag_bf12_roce_exit_linear(
    layer: Any,
    *,
    enabled: bool = True,
    for_mtp_norm: bool = False,
) -> int:
    """Tag (or untag) a `BF12CSRWeight` `LinearBase` exit (`self_attn.o_proj`, dense `mlp.w2`) for Track `10A-1` fused RoCE doorbell."""
    if not _ROCE_EXIT_LINEAR_CUSTOM_OP_REGISTERED:
        _ensure_roce_exit_linear_custom_op_registered()
    lid = register_roce_exit_linear(layer)
    layer._nemochonk_roce_exit_id = lid
    layer._nemochonk_roce_exit_enabled = bool(enabled)
    layer._nemochonk_roce_exit_mtp_norm = bool(for_mtp_norm)
    return lid


def _build_c_roce_doorbell_args(
    handle: Any,
    *,
    enable_pdl: int,
    also_write_out_bf16: int = 0,
) -> CBf12RoceDoorbellArgs:
    return CBf12RoceDoorbellArgs(
        counters=ctypes.c_void_p(handle.counters.data_ptr()),
        region_base=int(handle.region_base),
        send_off=int(handle.send_off),
        ctrl_off=int(handle.ctrl_off),
        slot_bytes=int(handle.slot_bytes),
        stage_idx=int(handle.stage_idx),
        rung_idx=int(handle.rung_idx),
        single_lane_max_bytes=int(handle.single_lane_max_bytes),
        also_write_out_bf16=int(also_write_out_bf16),
        enable_pdl=int(enable_pdl),
        reserved0=0,
    )


def apply_bf12_aot_gemv_m1_16(
    packed: Any,
    x_in: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    lut_u32: tuple[int, int, int, int] | None = None,
    out: torch.Tensor | None = None,
    out_f32: torch.Tensor | None = None,
    stream_l2_evict: int | None = None,
    l2_prefetched_bytes: int | None = None,
    skip_bf16_out: bool = False,
) -> torch.Tensor | None:
    """Execute AoT SM121 zero-split-K warp-specialized `BF12+CSR` decode GEMV (`M = 1..16`, `ABI v4`/`v3`)."""
    global _LAST_AOT_GEMV_STREAM_L2_EVICT, _LAST_AOT_GEMV_L2_PREFETCHED_BYTES
    if not is_bf12_aot_gemv_enabled():
        return None
    if load_bf12_unpack_gemm_lib() is None or (_BF12UG_GEMV_V4_FN is None and _BF12UG_GEMV_FN is None):
        return None
    if x_in.dtype != torch.bfloat16:
        raise RuntimeError(f"bf12_gemv_m1_16 expects bfloat16 activations, got {x_in.dtype}")
    if x_in.device != packed.packed_dense.device:
        raise RuntimeError(
            f"activation device {x_in.device} != weight device {packed.packed_dense.device}"
        )

    cache = getattr(packed, "_aot_gemv_cache", None)
    if not isinstance(cache, BF12AotGemvCache):
        cache = ensure_bf12_aot_gemv_cache(packed, lut_u32=lut_u32)

    orig_prefix = x_in.shape[:-1]
    flat = x_in if x_in.ndim == 2 else x_in.reshape(-1, x_in.shape[-1])
    if not flat.is_contiguous():
        flat = flat.contiguous()
    m = int(flat.shape[0])
    if int(flat.shape[1]) != cache.k_cols:
        raise ValueError(f"activation K={flat.shape[1]} != BF12CSRWeight K={cache.k_cols}")
    if m > 16:
        return None
    if out is None:
        if skip_bf16_out:
            if out_f32 is None:
                raise ValueError("skip_bf16_out=True requires out_f32 when out is None")
            out_ptr = 0
            ret_t = out_f32
        else:
            out = torch.empty((m, cache.n_rows), dtype=torch.bfloat16, device=flat.device)
            out_ptr = out.data_ptr()
            ret_t = out
    else:
        out_ptr = out.data_ptr()
        ret_t = out
    if m == 0:
        return ret_t if x_in.ndim == 2 else ret_t.reshape(*orig_prefix, cache.n_rows)

    bias_contig = (
        bias.contiguous()
        if isinstance(bias, torch.Tensor) and bias.dtype == torch.bfloat16
        else None
    )
    if l2_prefetched_bytes is not None:
        l2_bytes = int(l2_prefetched_bytes)
    elif stream_l2_evict is not None:
        l2_bytes = 0 if int(stream_l2_evict) != 0 else -1
    else:
        l2_bytes = resolve_bf12_aot_gemv_l2_prefetched_bytes(cache)
    evict_flag = 1 if l2_bytes == 0 else 0
    _LAST_AOT_GEMV_STREAM_L2_EVICT = evict_flag
    _LAST_AOT_GEMV_L2_PREFETCHED_BYTES = l2_bytes
    stream_ptr = (
        int(torch.cuda.current_stream(flat.device).cuda_stream)
        if flat.device.type == "cuda"
        else 0
    )
    if _BF12UG_GEMV_V4_FN is not None:
        err = int(
            _BF12UG_GEMV_V4_FN(
                flat.data_ptr(),
                cache.k_cols,
                0,
                0,
                1e-5,
                cache.packed_dense_ptr,
                cache.csr_row_ptr_ptr,
                cache.csr_col_val_ptr,
                bias_contig.data_ptr() if bias_contig is not None else 0,
                0,
                out_ptr,
                out_f32.data_ptr() if out_f32 is not None else 0,
                m,
                cache.n_rows,
                cache.k_cols,
                cache.nnz,
                cache.lut0,
                cache.lut1,
                cache.lut2,
                cache.lut3,
                l2_bytes,
                stream_ptr,
            )
        )
    else:
        err = int(
            _BF12UG_GEMV_FN(
                flat.data_ptr(),
                cache.packed_dense_ptr,
                cache.csr_row_ptr_ptr,
                cache.csr_col_val_ptr,
                bias_contig.data_ptr() if bias_contig is not None else 0,
                out_ptr,
                out_f32.data_ptr() if out_f32 is not None else 0,
                m,
                cache.n_rows,
                cache.k_cols,
                cache.nnz,
                cache.lut0,
                cache.lut1,
                cache.lut2,
                cache.lut3,
                evict_flag,
                stream_ptr,
            )
        )
    if err != 0:
        raise RuntimeError(f"bf12ug_gemv_m1_16 failed with code {err}")
    if bias is not None and bias_contig is None:
        ret_t = ret_t + bias.to(ret_t.dtype)
    return ret_t if x_in.ndim == 2 else ret_t.reshape(*orig_prefix, cache.n_rows)


def apply_bf12_fused_rmsnorm_slice_gemv_m1_16(
    packed: Any,
    x_full: torch.Tensor,
    *,
    slice_col_offset: int = 0,
    rms_weight: torch.Tensor | None = None,
    rms_eps: float = 1e-5,
    residual_add: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    lut_u32: tuple[int, int, int, int] | None = None,
    out: torch.Tensor | None = None,
    out_f32: torch.Tensor | None = None,
    l2_prefetched_bytes: int | None = None,
) -> torch.Tensor | None:
    """Execute AoT SM121 `ABI v4` fused `RMSNorm(full_k)` + strided TP slice + `BF12+CSR` GEMV + BF16 `residual_add`."""
    global _LAST_AOT_GEMV_STREAM_L2_EVICT, _LAST_AOT_GEMV_L2_PREFETCHED_BYTES
    if not is_bf12_aot_gemv_enabled():
        return None
    if load_bf12_unpack_gemm_lib() is None or _BF12UG_GEMV_V4_FN is None:
        return None
    if x_full.dtype != torch.bfloat16:
        raise RuntimeError(f"bf12ug_gemv_m1_16_v4 expects bfloat16 activations, got {x_full.dtype}")
    if x_full.device != packed.packed_dense.device:
        raise RuntimeError(
            f"activation device {x_full.device} != weight device {packed.packed_dense.device}"
        )

    cache = getattr(packed, "_aot_gemv_cache", None)
    if not isinstance(cache, BF12AotGemvCache):
        cache = ensure_bf12_aot_gemv_cache(packed, lut_u32=lut_u32)

    orig_prefix = x_full.shape[:-1]
    flat = x_full if x_full.ndim == 2 else x_full.reshape(-1, x_full.shape[-1])
    if not flat.is_contiguous():
        flat = flat.contiguous()
    m = int(flat.shape[0])
    full_k = int(flat.shape[1])
    col_off = int(slice_col_offset)
    if col_off < 0 or col_off + cache.k_cols > full_k:
        raise ValueError(
            f"invalid slice_col_offset={col_off} + K={cache.k_cols} for full_k={full_k}"
        )
    if m > 16 or m > bf12_aot_gemv_max_m():
        return None

    rms_w_contig: torch.Tensor | None = None
    if rms_weight is not None:
        if rms_weight.dtype != torch.bfloat16 or rms_weight.ndim != 1 or int(rms_weight.shape[0]) != full_k:
            raise ValueError(
                f"rms_weight must be 1D bfloat16 [{full_k}], got {rms_weight.dtype} {tuple(rms_weight.shape)}"
            )
        rms_w_contig = rms_weight if rms_weight.is_contiguous() else rms_weight.contiguous()

    res_contig: torch.Tensor | None = None
    if residual_add is not None:
        if residual_add.dtype != torch.bfloat16:
            raise ValueError(f"residual_add must be bfloat16, got {residual_add.dtype}")
        res_2d = (
            residual_add
            if residual_add.ndim == 2
            else residual_add.reshape(-1, residual_add.shape[-1])
        )
        if tuple(int(d) for d in res_2d.shape) != (m, cache.n_rows):
            raise ValueError(
                f"residual_add shape {tuple(res_2d.shape)} != expected ({m}, {cache.n_rows})"
            )
        res_contig = res_2d if res_2d.is_contiguous() else res_2d.contiguous()

    if out is None:
        out = torch.empty((m, cache.n_rows), dtype=torch.bfloat16, device=flat.device)
    if m == 0:
        return out if x_full.ndim == 2 else out.reshape(*orig_prefix, cache.n_rows)

    bias_contig = (
        (bias if bias.is_contiguous() else bias.contiguous())
        if isinstance(bias, torch.Tensor) and bias.dtype == torch.bfloat16
        else None
    )
    l2_bytes = (
        int(l2_prefetched_bytes)
        if l2_prefetched_bytes is not None
        else resolve_bf12_aot_gemv_l2_prefetched_bytes(cache)
    )
    _LAST_AOT_GEMV_L2_PREFETCHED_BYTES = l2_bytes
    _LAST_AOT_GEMV_STREAM_L2_EVICT = 1 if l2_bytes == 0 else 0
    stream_ptr = (
        int(torch.cuda.current_stream(flat.device).cuda_stream)
        if flat.device.type == "cuda"
        else 0
    )
    err = int(
        _BF12UG_GEMV_V4_FN(
            flat.data_ptr(),
            full_k,
            col_off,
            rms_w_contig.data_ptr() if rms_w_contig is not None else 0,
            float(rms_eps),
            cache.packed_dense_ptr,
            cache.csr_row_ptr_ptr,
            cache.csr_col_val_ptr,
            bias_contig.data_ptr() if bias_contig is not None else 0,
            res_contig.data_ptr() if res_contig is not None else 0,
            out.data_ptr(),
            out_f32.data_ptr() if out_f32 is not None else 0,
            m,
            cache.n_rows,
            cache.k_cols,
            cache.nnz,
            cache.lut0,
            cache.lut1,
            cache.lut2,
            cache.lut3,
            l2_bytes,
            stream_ptr,
        )
    )
    if err != 0:
        raise RuntimeError(f"bf12ug_gemv_m1_16_v4 failed with code {err}")
    if bias is not None and bias_contig is None:
        out = out + bias
    return out if x_full.ndim == 2 else out.reshape(*orig_prefix, cache.n_rows)


def apply_bf12_tc_gemm_m17_128(
    packed: Any,
    x_in: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    lut_u32: tuple[int, int, int, int] | None = None,
    out: torch.Tensor | None = None,
    out_f32: torch.Tensor | None = None,
    skip_bf16_out: bool = False,
    l2_prefetched_bytes: int | None = None,
    relu2_clamp_scale: float = 0.0,
) -> torch.Tensor | None:
    """Execute AoT SM121 `8 + 1` 1D TMA (or `cp.async` fallback) `BF12+CSR` Tensor-Core GEMM (`0-ULP`, `ABI v6`/`v3`)."""
    global _LAST_AOT_GEMV_STREAM_L2_EVICT, _LAST_AOT_GEMV_L2_PREFETCHED_BYTES
    if not is_bf12_tc_gemm_enabled():
        return None
    lib = load_bf12_unpack_gemm_lib()
    if lib is None:
        return None
    if x_in.dtype != torch.bfloat16:
        raise RuntimeError(f"bf12_tc_gemm_m17_128 expects bfloat16 activations, got {x_in.dtype}")
    if x_in.device != packed.packed_dense.device:
        raise RuntimeError(
            f"activation device {x_in.device} != weight device {packed.packed_dense.device}"
        )

    orig_prefix = x_in.shape[:-1]
    flat = x_in if x_in.ndim == 2 else x_in.reshape(-1, x_in.shape[-1])
    if not flat.is_contiguous():
        flat = flat.contiguous()
    m = int(flat.shape[0])
    n = int(packed.out_features)
    k = int(packed.in_features)
    if int(flat.shape[1]) != k:
        raise ValueError(f"activation K={flat.shape[1]} != BF12CSRWeight K={k}")
    if out is None:
        if skip_bf16_out:
            if out_f32 is None:
                raise ValueError("skip_bf16_out=True requires out_f32 when out is None")
            out_ptr = 0
            ret_t = out_f32
        else:
            out = torch.empty((m, n), dtype=torch.bfloat16, device=flat.device)
            out_ptr = out.data_ptr()
            ret_t = out
    else:
        out_ptr = out.data_ptr()
        ret_t = out
    if m == 0:
        return ret_t if x_in.ndim == 2 else ret_t.reshape(*orig_prefix, n)

    cache = getattr(packed, "_aot_gemv_cache", None)
    if not isinstance(cache, BF12AotGemvCache):
        cache = ensure_bf12_aot_gemv_cache(packed, lut_u32=lut_u32)
    bias_contig = (
        (bias if bias.is_contiguous() else bias.contiguous())
        if isinstance(bias, torch.Tensor) and bias.dtype == torch.bfloat16
        else None
    )
    l2_bytes = (
        int(l2_prefetched_bytes)
        if l2_prefetched_bytes is not None
        else resolve_bf12_aot_gemv_l2_prefetched_bytes(cache)
    )
    _LAST_AOT_GEMV_L2_PREFETCHED_BYTES = l2_bytes
    _LAST_AOT_GEMV_STREAM_L2_EVICT = 1 if l2_bytes == 0 else 0
    stream_ptr = _stream_handle(flat.device)

    if _BF12UG_TC_GEMM_V6_FN is not None:
        err = int(
            _BF12UG_TC_GEMM_V6_FN(
                flat.data_ptr(),
                k,
                0,
                0,
                1e-5,
                cache.packed_dense_ptr,
                cache.csr_row_ptr_ptr,
                cache.csr_col_val_ptr,
                bias_contig.data_ptr() if bias_contig is not None else 0,
                0,
                out_ptr,
                out_f32.data_ptr() if out_f32 is not None else 0,
                m,
                n,
                k,
                cache.nnz,
                cache.lut0,
                cache.lut1,
                cache.lut2,
                cache.lut3,
                l2_bytes,
                float(relu2_clamp_scale),
                None,
                stream_ptr,
            )
        )
        if err != 0:
            raise RuntimeError(f"bf12ug_tc_gemm_m17_128_v6 failed with code {err}")
        if bias is not None and bias_contig is None:
            ret_t = ret_t + bias.to(ret_t.dtype)
            if float(relu2_clamp_scale) > 0.0:
                ret_t = _reference_clamped_relu2_torch(ret_t, float(relu2_clamp_scale))
        return ret_t if x_in.ndim == 2 else ret_t.reshape(*orig_prefix, n)

    if float(relu2_clamp_scale) > 0.0:
        return None
    err = int(
        lib.bf12ug_tc_gemm_m17_128(
            ctypes.c_void_p(flat.data_ptr()),
            ctypes.c_void_p(cache.packed_dense_ptr),
            ctypes.c_void_p(cache.csr_row_ptr_ptr),
            ctypes.c_void_p(cache.csr_col_val_ptr),
            ctypes.c_void_p(bias_contig.data_ptr() if bias_contig is not None else 0),
            ctypes.c_void_p(out_ptr),
            ctypes.c_void_p(out_f32.data_ptr() if out_f32 is not None else 0),
            m,
            n,
            k,
            cache.nnz,
            cache.lut0,
            cache.lut1,
            cache.lut2,
            cache.lut3,
            ctypes.c_void_p(stream_ptr),
        )
    )
    if err != 0:
        raise RuntimeError(f"bf12ug_tc_gemm_m17_128 failed with code {err}")
    if bias is not None and bias_contig is None:
        ret_t = ret_t + bias.to(ret_t.dtype)
    return ret_t if x_in.ndim == 2 else ret_t.reshape(*orig_prefix, n)


def apply_bf12_fused_rmsnorm_slice_tc_m17_128(
    packed: Any,
    x_full: torch.Tensor,
    *,
    slice_col_offset: int = 0,
    rms_weight: torch.Tensor | None = None,
    rms_eps: float = 1e-5,
    residual_add: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    lut_u32: tuple[int, int, int, int] | None = None,
    out: torch.Tensor | None = None,
    out_f32: torch.Tensor | None = None,
    l2_prefetched_bytes: int | None = None,
    relu2_clamp_scale: float = 0.0,
) -> torch.Tensor | None:
    """Execute AoT SM121 `ABI v6` fused `RMSNorm(full_k)` + strided TP slice + `8+1` TMA `BF12+CSR` TC GEMM + `residual_add`."""
    global _LAST_AOT_GEMV_STREAM_L2_EVICT, _LAST_AOT_GEMV_L2_PREFETCHED_BYTES
    if not is_bf12_tc_gemm_enabled():
        return None
    if load_bf12_unpack_gemm_lib() is None or _BF12UG_TC_GEMM_V6_FN is None:
        return None
    if x_full.dtype != torch.bfloat16:
        raise RuntimeError(f"bf12ug_tc_gemm_m17_128_v6 expects bfloat16 activations, got {x_full.dtype}")
    if x_full.device != packed.packed_dense.device:
        raise RuntimeError(
            f"activation device {x_full.device} != weight device {packed.packed_dense.device}"
        )

    cache = getattr(packed, "_aot_gemv_cache", None)
    if not isinstance(cache, BF12AotGemvCache):
        cache = ensure_bf12_aot_gemv_cache(packed, lut_u32=lut_u32)

    orig_prefix = x_full.shape[:-1]
    flat = x_full if x_full.ndim == 2 else x_full.reshape(-1, x_full.shape[-1])
    if not flat.is_contiguous():
        flat = flat.contiguous()
    m = int(flat.shape[0])
    full_k = int(flat.shape[1])
    col_off = int(slice_col_offset)
    if col_off < 0 or col_off + cache.k_cols > full_k:
        raise ValueError(
            f"invalid slice_col_offset={col_off} + K={cache.k_cols} for full_k={full_k}"
        )
    if m > 128 or m > bf12_max_gemv_rows():
        return None

    rms_w_contig: torch.Tensor | None = None
    if rms_weight is not None:
        if rms_weight.dtype != torch.bfloat16 or rms_weight.ndim != 1 or int(rms_weight.shape[0]) != full_k:
            raise ValueError(
                f"rms_weight must be 1D bfloat16 [{full_k}], got {rms_weight.dtype} {tuple(rms_weight.shape)}"
            )
        rms_w_contig = rms_weight if rms_weight.is_contiguous() else rms_weight.contiguous()

    res_contig: torch.Tensor | None = None
    if residual_add is not None:
        if residual_add.dtype != torch.bfloat16:
            raise ValueError(f"residual_add must be bfloat16, got {residual_add.dtype}")
        res_2d = (
            residual_add
            if residual_add.ndim == 2
            else residual_add.reshape(-1, residual_add.shape[-1])
        )
        if tuple(int(d) for d in res_2d.shape) != (m, cache.n_rows):
            raise ValueError(
                f"residual_add shape {tuple(res_2d.shape)} != expected ({m}, {cache.n_rows})"
            )
        res_contig = res_2d if res_2d.is_contiguous() else res_2d.contiguous()

    if out is None:
        out = torch.empty((m, cache.n_rows), dtype=torch.bfloat16, device=flat.device)
    if m == 0:
        return out if x_full.ndim == 2 else out.reshape(*orig_prefix, cache.n_rows)

    bias_contig = (
        (bias if bias.is_contiguous() else bias.contiguous())
        if isinstance(bias, torch.Tensor) and bias.dtype == torch.bfloat16
        else None
    )
    l2_bytes = (
        int(l2_prefetched_bytes)
        if l2_prefetched_bytes is not None
        else resolve_bf12_aot_gemv_l2_prefetched_bytes(cache)
    )
    _LAST_AOT_GEMV_L2_PREFETCHED_BYTES = l2_bytes
    _LAST_AOT_GEMV_STREAM_L2_EVICT = 1 if l2_bytes == 0 else 0
    stream_ptr = _stream_handle(flat.device)

    err = int(
        _BF12UG_TC_GEMM_V6_FN(
            flat.data_ptr(),
            full_k,
            col_off,
            rms_w_contig.data_ptr() if rms_w_contig is not None else 0,
            float(rms_eps),
            cache.packed_dense_ptr,
            cache.csr_row_ptr_ptr,
            cache.csr_col_val_ptr,
            bias_contig.data_ptr() if bias_contig is not None else 0,
            res_contig.data_ptr() if res_contig is not None else 0,
            out.data_ptr(),
            out_f32.data_ptr() if out_f32 is not None else 0,
            m,
            cache.n_rows,
            cache.k_cols,
            cache.nnz,
            cache.lut0,
            cache.lut1,
            cache.lut2,
            cache.lut3,
            l2_bytes,
            float(relu2_clamp_scale),
            None,
            stream_ptr,
        )
    )
    if err != 0:
        raise RuntimeError(f"bf12ug_tc_gemm_m17_128_v6 failed with code {err}")
    if bias is not None and bias_contig is None:
        out = out + bias
    return out if x_full.ndim == 2 else out.reshape(*orig_prefix, cache.n_rows)


def apply_bf12_lm_head_logits(
    packed: Any,
    x_in: torch.Tensor,
    *,
    embedding_bias: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    lut_u32: tuple[int, int, int, int] | None = None,
) -> torch.Tensor | None:
    """Zero-JIT AoT Wave-3/4/6 `BF12+CSR` `lm_head` dispatch whenever `CERT=2` declines.

    Routes:
    - `1 <= M <= 16`: `apply_bf12_aot_gemv_m1_16` (`0` CuTe-DSL JIT, direct FP32/BF16 output);
    - `17 <= M <= 128`: `apply_bf12_tc_gemm_m17_128` (`0` CuTe-DSL JIT, direct FP32/BF16 output);
    - `M > 128` (e.g. `256`-token `prompt_logprobs` chunks): `fast_unpack_bf12_csr_weight`
      into the shared stream-keyed `[N, K]` BF16 scratch buffer + cuBLASLt `torch.mm(..., out_dtype=...)`
      / `F.linear` (`0` temporary weight cast allocations, `0` CuTe-DSL JIT).
    """
    if torch is None or packed is None:
        return None
    target_dtype = torch.float32 if out_dtype is None else out_dtype
    if target_dtype not in (torch.float32, torch.bfloat16):
        return None
    if x_in.dtype != torch.bfloat16:
        return None
    if x_in.device != packed.packed_dense.device:
        raise RuntimeError(
            f"activation device {x_in.device} != weight device {packed.packed_dense.device}"
        )

    is_2d = x_in.ndim == 2
    orig_prefix = x_in.shape[:-1]
    flat = x_in if is_2d else x_in.reshape(-1, x_in.shape[-1])
    if not flat.is_contiguous():
        flat = flat.contiguous()
    m = int(flat.shape[0])
    n = int(packed.out_features)
    k = int(packed.in_features)
    if int(flat.shape[1]) != k:
        raise ValueError(f"activation K={flat.shape[1]} != BF12CSRWeight K={k}")
    if m == 0:
        return torch.empty((*orig_prefix, n), dtype=target_dtype, device=flat.device)

    lib = load_bf12_unpack_gemm_lib()
    if lib is None:
        return None

    logits_2d: torch.Tensor | None = None
    max_gemv_m = min(16, bf12_aot_gemv_max_m())
    max_tc_m = bf12_max_gemv_rows()

    if 1 <= m <= max_gemv_m and is_bf12_aot_gemv_enabled():
        if target_dtype == torch.float32:
            buf_f32 = torch.empty((m, n), dtype=torch.float32, device=flat.device)
            logits_2d = apply_bf12_aot_gemv_m1_16(
                packed,
                flat,
                lut_u32=lut_u32,
                out_f32=buf_f32,
                skip_bf16_out=True,
            )
        else:
            logits_2d = apply_bf12_aot_gemv_m1_16(packed, flat, lut_u32=lut_u32)

    if (
        logits_2d is None
        and bf12_tc_gemm_min_m() <= m <= max_tc_m
        and is_bf12_tc_gemm_enabled()
    ):
        if target_dtype == torch.float32:
            buf_f32 = torch.empty((m, n), dtype=torch.float32, device=flat.device)
            logits_2d = apply_bf12_tc_gemm_m17_128(
                packed,
                flat,
                lut_u32=lut_u32,
                out_f32=buf_f32,
                skip_bf16_out=True,
            )
        else:
            logits_2d = apply_bf12_tc_gemm_m17_128(packed, flat, lut_u32=lut_u32)

    if (
        logits_2d is None
        and m > max_tc_m
        and not (flat.is_cuda and torch.cuda.is_current_stream_capturing())
    ):
        scratch = _get_unpack_scratch(flat.device, n, k)
        unpacked = fast_unpack_bf12_csr_weight(packed, out=scratch, lut_u32=lut_u32)
        if unpacked is not None:
            if target_dtype == torch.bfloat16:
                logits_2d = F.linear(flat, unpacked)
            elif flat.is_cuda:
                try:
                    logits_2d = torch.mm(flat, unpacked.t(), out_dtype=torch.float32)
                except (NotImplementedError, TypeError):
                    xf = flat.float()
                    logits_2d = torch.empty(
                        (m, n), dtype=torch.float32, device=flat.device
                    )
                    step = 4096
                    for r0 in range(0, n, step):
                        r1 = min(n, r0 + step)
                        logits_2d[:, r0:r1] = F.linear(xf, unpacked[r0:r1].float())
            else:
                logits_2d = F.linear(flat.float(), unpacked.float())

    if logits_2d is None:
        return None
    if embedding_bias is not None:
        logits_2d = logits_2d + embedding_bias.to(target_dtype)
    return logits_2d if is_2d else logits_2d.reshape(*orig_prefix, n)


def fast_unpack_bf12_colskip_weight(
    colskip: BF12ColSkipWeight,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """AoT native unpack of `BF12ColSkipWeight` (`[K, N]`) back into `[N, K]` BF16."""
    lib = load_bf12_unpack_gemm_lib()
    if lib is None:
        return None
    n, k = colskip.shape
    device = colskip.device
    if out is None:
        out = torch.empty((n, k), dtype=torch.bfloat16, device=device)
    nnz = colskip.nnz
    lut0, lut1, lut2, lut3 = colskip.lut_u32
    err = int(
        lib.bf12ug_unpack_colskip_to_bf16_nk(
            ctypes.c_void_p(colskip.sm_u8.data_ptr()),
            ctypes.c_void_p(colskip.exp4_u8.data_ptr()),
            ctypes.c_void_p(colskip.csr_row_ptr.data_ptr()),
            ctypes.c_void_p(colskip.csr_col_val.data_ptr() if nnz > 0 else 0),
            ctypes.c_void_p(out.data_ptr()),
            n,
            k,
            nnz,
            int(lut0) & 0xFFFFFFFF,
            int(lut1) & 0xFFFFFFFF,
            int(lut2) & 0xFFFFFFFF,
            int(lut3) & 0xFFFFFFFF,
            ctypes.c_void_p(_stream_handle(device)),
        )
    )
    if err != 0:
        raise RuntimeError(f"bf12ug_unpack_colskip_to_bf16_nk failed with code {err}")
    return out


def unpack_bf12_any_weight(packed_obj: Any, *, out: torch.Tensor | None = None) -> torch.Tensor:
    """Unpack either a `BF12ColSkipWeight` or a `b12x` `BF12CSRWeight` to `[N, K]` BF16."""
    if isinstance(packed_obj, BF12ColSkipWeight):
        fast = fast_unpack_bf12_colskip_weight(packed_obj, out=out)
        if fast is not None:
            return fast
        ref = unpack_bf12_colskip_weight_reference(packed_obj)
        if out is not None:
            out.copy_(ref)
            return out
        return ref

    fast = fast_unpack_bf12_csr_weight(packed_obj, out=out)
    if fast is not None:
        return fast
    from b12x.gemm import bf12_csr_gemv as bf12

    if out is not None:
        return (
            bf12.unpack_bf12_csr_weight(packed_obj, out=out)
            if _supports_unpack_out(bf12)
            else _copy_unpacked(bf12, packed_obj, out)
        )
    return bf12.unpack_bf12_csr_weight(packed_obj)


def _reference_clamped_relu2_torch(x: torch.Tensor, clamp_scale: float) -> torch.Tensor:
    xf = x.to(torch.float32)
    clamped = float(clamp_scale) * torch.tanh(xf * float(1.0 / float(clamp_scale)))
    relu = torch.clamp_min(clamped, 0.0)
    return (relu * relu).to(x.dtype)


def register_colskip_w2_layer(layer: Any) -> int:
    layer_id = id(layer)
    _REGISTERED_COLSKIP_W2[layer_id] = weakref.ref(layer)
    return layer_id


def apply_bf12_colskip_w2(
    colskip: BF12ColSkipWeight,
    x_in: torch.Tensor,
    *,
    clamp_scale: float = 16.0,
    fuse_relu2: bool = True,
    bias: torch.Tensor | None = None,
    fallback_relu2: Callable[[torch.Tensor, float], torch.Tensor] | None = None,
    out_f32: torch.Tensor | None = None,
    active_cols_out: list[int] | None = None,
) -> torch.Tensor:
    """Execute fused `clamped_relu2(x_in) @ W^T` (or `x_in @ W^T`) on `BF12ColSkipWeight`."""
    if x_in.dtype != torch.bfloat16:
        raise RuntimeError(f"BF12ColSkipWeight expects bfloat16 activations, got {x_in.dtype}")
    if x_in.device != colskip.device:
        raise RuntimeError(f"activation device {x_in.device} != weight device {colskip.device}")

    orig_prefix = x_in.shape[:-1]
    flat = x_in.reshape(-1, x_in.shape[-1])
    if not flat.is_contiguous():
        flat = flat.contiguous()
    m = int(flat.shape[0])
    n, k = colskip.shape
    if int(flat.shape[1]) != k:
        raise ValueError(f"activation K={flat.shape[1]} != BF12ColSkipWeight K={k}")
    if m == 0:
        if active_cols_out is not None:
            active_cols_out.append(0)
        return torch.empty((*orig_prefix, n), dtype=torch.bfloat16, device=x_in.device)

    lib = load_bf12_unpack_gemm_lib()
    capturing = bool(
        x_in.is_cuda
        and torch.cuda.is_available()
        and torch.cuda.is_current_stream_capturing()
    )
    use_zeroskip = lib is not None and (
        m <= bf12_w2_zeroskip_max_m()
        or capturing
        or out_f32 is not None
        or active_cols_out is not None
    )

    if use_zeroskip and lib is not None:
        ws = _get_colskip_workspace(lib, x_in.device, m, k)
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x_in.device)
        bias_contig = bias.contiguous() if isinstance(bias, torch.Tensor) else None
        active_c = ctypes.c_int(0)
        active_ptr = ctypes.byref(active_c) if active_cols_out is not None else None
        lut0, lut1, lut2, lut3 = colskip.lut_u32
        nnz = colskip.nnz
        err = int(
            lib.bf12ug_colskip_gemv(
                ctypes.c_void_p(flat.data_ptr()),
                ctypes.c_void_p(colskip.sm_u8.data_ptr()),
                ctypes.c_void_p(colskip.exp4_u8.data_ptr()),
                ctypes.c_void_p(colskip.csr_row_ptr.data_ptr()),
                ctypes.c_void_p(colskip.csr_col_val.data_ptr() if nnz > 0 else 0),
                ctypes.c_void_p(bias_contig.data_ptr() if bias_contig is not None else 0),
                ctypes.c_void_p(ws.data_ptr()),
                ctypes.c_void_p(out.data_ptr()),
                ctypes.c_void_p(out_f32.data_ptr() if out_f32 is not None else 0),
                active_ptr,
                m,
                n,
                k,
                nnz,
                int(lut0) & 0xFFFFFFFF,
                int(lut1) & 0xFFFFFFFF,
                int(lut2) & 0xFFFFFFFF,
                int(lut3) & 0xFFFFFFFF,
                1 if fuse_relu2 else 0,
                ctypes.c_float(float(clamp_scale)),
                ctypes.c_void_p(_stream_handle(x_in.device)),
            )
        )
        if err != 0:
            raise RuntimeError(f"bf12ug_colskip_gemv failed with code {err}")
        if active_cols_out is not None:
            active_cols_out.append(int(active_c.value))
        return out.reshape(*orig_prefix, n)

    # Large eager prefill chunk (`M > max_m`): run activation + AoT transposed unpack into
    # stream-keyed scratch `[N, K]` + cuBLAS `F.linear` (`0` extra persistent RAM).
    if fuse_relu2:
        act_fn = fallback_relu2 if fallback_relu2 is not None else _reference_clamped_relu2_torch
        flat = act_fn(flat, float(clamp_scale))
        if not flat.is_contiguous():
            flat = flat.contiguous()
    scratch = _get_unpack_scratch(x_in.device, n, k)
    unpacked = unpack_bf12_any_weight(colskip, out=scratch)
    out = F.linear(flat, unpacked, bias)
    return out.reshape(*orig_prefix, n)


def apply_registered_clamped_relu2_w2(
    w2_id: int,
    x: torch.Tensor,
    clamp_scale: float,
    *,
    fallback_relu2: Callable[[torch.Tensor, float], torch.Tensor] | None = None,
) -> torch.Tensor:
    """Custom-op runtime dispatch for `ClampedReLU2FeedForward` (`w1` output -> `w2` local partial)."""
    ref = _REGISTERED_COLSKIP_W2.get(int(w2_id))
    layer = ref() if ref is not None else None
    if layer is None:
        raise RuntimeError(f"unregistered BF12ColSkipWeight w2 layer id {w2_id}")
    colskip = getattr(layer, "_bf12_colskip_weight", None)
    if not isinstance(colskip, BF12ColSkipWeight):
        raise RuntimeError(f"w2 layer {w2_id} is missing _bf12_colskip_weight")

    bias = getattr(layer, "bias", None) if not getattr(layer, "skip_bias_add", False) else None
    out = apply_bf12_colskip_w2(
        colskip,
        x,
        clamp_scale=clamp_scale,
        fuse_relu2=True,
        bias=bias,
        fallback_relu2=fallback_relu2,
    )
    l2_plan = getattr(layer, "_nemochonk_l2pf_plan", None)
    if l2_plan is not None and x.is_cuda:
        from .l2_prefetch import L2Prefetcher

        num_toks = int(x.reshape(-1, x.shape[-1]).shape[0])
        L2Prefetcher.get(x.device).issue(l2_plan, num_toks)
    return out


def _bind_bf12_nn_linear_forward(layer: torch.nn.Module) -> None:
    """Bind `BF12+CSR` forward dispatch onto a packed `torch.nn.Linear` module (`patch_merger` / `vision_language_adapter`)."""
    if getattr(layer, "_spark_nemochonk_bf12_nn_linear_bound", False):
        return
    orig_fwd = getattr(layer, "forward", None)
    if not callable(orig_fwd):
        return

    def _bf12_nn_linear_forward(x: torch.Tensor) -> torch.Tensor:
        bias = getattr(layer, "bias", None)
        packed_out = apply_bf12_linear_if_packed(layer, x, bias=bias)
        if packed_out is not None:
            return packed_out
        return orig_fwd(x)

    _bf12_nn_linear_forward._spark_nemochonk_orig = orig_fwd  # type: ignore[attr-defined]
    layer.forward = _bf12_nn_linear_forward  # type: ignore[method-assign]
    layer._spark_nemochonk_bf12_nn_linear_bound = True  # type: ignore[attr-defined]


def pack_linear_layer_bf12_inplace(
    layer: torch.nn.Module,
    *,
    layer_name: str = "",
    allow_vision: bool = False,
) -> bool:
    """Pack an unquantized BF16 `LinearBase` (or vision `nn.Linear`) weight in place to `BF12CSRWeight` or `BF12ColSkipWeight`."""
    if not is_bf12_trunk_enabled():
        return False
    if (
        getattr(layer, "_bf12_csr_weight", None) is not None
        or getattr(layer, "_bf12_colskip_weight", None) is not None
    ):
        return True
    is_vision = is_vision_bf12_layer_name(layer_name)
    if is_vision:
        if not (allow_vision and is_bf12_vit_enabled()):
            return False
    if _is_excluded_bf12_trunk_layer(layer_name):
        return False

    weight = getattr(layer, "weight", None)
    if not isinstance(weight, torch.Tensor) or weight.dtype != torch.bfloat16:
        return False
    if not weight.is_cuda or weight.ndim != 2:
        return False

    n, k = int(weight.shape[0]), int(weight.shape[1])

    # Target 2: `ClampedReLU2FeedForward.w2` (`shared_experts.w2` & `mlp.w2`) per-column zero-skip layout.
    # (`is_w2_colskip_layer_name` strictly excludes Pixtral SwiGLU `w2` projections.)
    if (
        not is_vision
        and is_bf12_w2_zeroskip_enabled()
        and is_w2_colskip_layer_name(layer_name)
        and is_eligible_bf12_colskip_shape(n, k)
    ):
        ug_lib = load_bf12_unpack_gemm_lib()
        if ug_lib is not None:
            w_contig = weight.detach().contiguous()
            colskip = pack_bf12_colskip_weight(w_contig)
            scratch = _get_unpack_scratch(w_contig.device, n, k)
            _get_colskip_workspace(ug_lib, w_contig.device, 128, k)
            if is_bf12_verify_enabled():
                unpacked = fast_unpack_bf12_colskip_weight(colskip, out=scratch)
                if unpacked is None or not torch.equal(
                    unpacked.view(torch.int16), w_contig.view(torch.int16)
                ):
                    raise RuntimeError(
                        f"BF12ColSkipWeight lossless verification failed on "
                        f"{layer_name or type(layer).__name__} ({n} x {k}): "
                        f"unpacked bits differed from checkpoint BF16!"
                    )
            layer._bf12_colskip_weight = colskip  # type: ignore[attr-defined]
            layer._bf12_colskip_w2_id = register_colskip_w2_layer(layer)  # type: ignore[attr-defined]
            layer._bf12_orig_shape = (n, k)  # type: ignore[attr-defined]
            del w_contig
            weight.data = torch.empty((0,), dtype=torch.bfloat16, device=weight.device)
            return True

    if is_vision:
        if not is_eligible_bf12_vision_shape(n, k):
            return False
    elif not is_eligible_bf12_shape(n, k):
        return False

    try:
        from b12x.gemm import bf12_csr_gemv as bf12
    except ImportError:
        return False

    if not bf12.is_supported(weight.device):
        return False

    w_contig = weight.detach().contiguous()
    packed = bf12.pack_bf12_csr_weight(w_contig)
    lut_u32 = pack_exp_lut_u32(packed.exp_lut)
    scratch = _get_unpack_scratch(w_contig.device, n, k)

    if is_bf12_verify_enabled():
        unpacked = fast_unpack_bf12_csr_weight(packed, out=scratch, lut_u32=lut_u32)
        if unpacked is None:
            unpacked = bf12.unpack_bf12_csr_weight(packed)
        if not torch.equal(unpacked.view(torch.int16), w_contig.view(torch.int16)):
            raise RuntimeError(
                f"BF12+CSR lossless verification failed on {layer_name or type(layer).__name__} "
                f"({n} x {k}): unpacked bits differed from checkpoint BF16!"
            )
        if unpacked is not scratch:
            del unpacked

    # Pre-cache raw C pointers & LUT words directly on `packed` and `layer` at pack time
    # so runtime `1 <= M <= 16` AoT GEMV executes a single direct ctypes call with 0 lookups.
    aot_cache = ensure_bf12_aot_gemv_cache(packed, lut_u32=lut_u32)
    ug_lib = load_bf12_unpack_gemm_lib()

    # Defer M-bucket compilation into the parallel offline CompilePool batch
    # (flushed before profile_run) only for trunk M-ranges not covered by AoT `libbf12_unpack_gemm.so`.
    # Vision layers (`is_vision`) NEVER trigger `b12x` CuTe-DSL JIT compilation (`0` JIT compiles).
    if not is_vision:
        need_gemv_b12x = (ug_lib is None) or (not is_bf12_aot_gemv_enabled())
        need_tc_b12x = (ug_lib is None) or (not is_bf12_tc_gemm_enabled())
        defer_compile = os.environ.get("VLLM_NEMOCHONK_BF12_PARALLEL_COMPILE", "1") == "1"
        for m_cap in range(8, min(128, max(8, bf12_max_gemv_rows())) + 1, 8):
            if m_cap <= 16 and not need_gemv_b12x:
                continue
            if m_cap > 16 and not need_tc_b12x:
                continue
            if defer_compile:
                _PENDING_BF12_SPECS.append(
                    (n, k, m_cap, torch.bfloat16, packed.exp_lut, w_contig.device)
                )
            else:
                bf12.compile_bf12_csr_gemv(
                    n,
                    k,
                    m_cap,
                    torch.bfloat16,
                    exp_lut=packed.exp_lut,
                    device=w_contig.device,
                )

    layer._bf12_csr_weight = packed  # type: ignore[attr-defined]
    layer._bf12_lut_u32 = lut_u32  # type: ignore[attr-defined]
    layer._bf12_aot_gemv_cache = aot_cache  # type: ignore[attr-defined]
    layer._bf12_orig_shape = (n, k)  # type: ignore[attr-defined]
    layer._bf12_is_vision = is_vision  # type: ignore[attr-defined]
    if (
        not is_vision
        and is_trunk_roce_exit_layer_name(layer_name)
        and not bool(getattr(layer, "reduce_results", False))
        and getattr(layer, "_nemochonk_roce_exit_enabled", None) is None
    ):
        tag_bf12_roce_exit_linear(layer, enabled=True)
    if getattr(layer, "quant_method", None) is None:
        _bind_bf12_nn_linear_forward(layer)

    # Release the original 16-bit storage in place so unified memory reclaims the 25% savings.
    del w_contig
    weight.data = torch.empty((0,), dtype=torch.bfloat16, device=weight.device)
    return True


def _execute_bf12_roce_exit_linear_direct(
    layer: Any,
    x: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    allow_cpu_for_sim: bool = False,
) -> torch.Tensor | None:
    """Run Track 10A-1 `bf12ug_gemv_m1_16_v5` -> `send[(counters[0]+1) & 1]` + RDMA doorbell, returning the zero-alloc sentinel."""
    global _LAST_AOT_GEMV_STREAM_L2_EVICT, _LAST_AOT_GEMV_L2_PREFETCHED_BYTES
    packed = getattr(layer, "_bf12_csr_weight", None)
    if packed is None:
        return None
    if _BF12UG_ABI_LOADED == 0:
        load_bf12_unpack_gemm_lib()
    gemv_v5_fn = _BF12UG_GEMV_V5_FN
    tc_v6_fn = _BF12UG_TC_GEMM_V6_FN
    if gemv_v5_fn is None and tc_v6_fn is None:
        return None

    is_2d = x.ndim == 2
    orig_prefix = x.shape[:-1]
    flat = x if is_2d else x.reshape(-1, x.shape[-1])
    if not flat.is_contiguous():
        flat = flat.contiguous()
    m = int(flat.shape[0])
    use_gemv_roce = (
        1 <= m <= 16
        and m <= bf12_aot_gemv_max_m()
        and is_bf12_aot_gemv_enabled()
        and gemv_v5_fn is not None
    )
    use_tc_roce = (
        not use_gemv_roce
        and bf12_tc_gemm_min_m() <= m <= min(128, bf12_max_gemv_rows())
        and is_bf12_tc_gemm_enabled()
        and tc_v6_fn is not None
    )
    if not (use_gemv_roce or use_tc_roce):
        return None

    cache = getattr(layer, "_bf12_aot_gemv_cache", None)
    if not isinstance(cache, BF12AotGemvCache):
        cache = ensure_bf12_aot_gemv_cache(
            packed, lut_u32=getattr(layer, "_bf12_lut_u32", None)
        )
        layer._bf12_aot_gemv_cache = cache
    if int(flat.shape[1]) != cache.k_cols:
        raise ValueError(f"activation K={flat.shape[1]} != BF12CSRWeight K={cache.k_cols}")
    if bias is not None and bias.dtype != torch.bfloat16:
        return None

    from .fused_roce_wideresidual import (
        abort_bf12_fused_roce_doorbell_op,
        begin_bf12_fused_roce_doorbell_op,
        commit_bf12_fused_roce_doorbell_op,
    )

    for_mtp = bool(getattr(layer, "_nemochonk_roce_exit_mtp_norm", False))
    prep = begin_bf12_fused_roce_doorbell_op(
        flat.device,
        m=m,
        hidden_size=cache.n_rows,
        for_mtp_norm=for_mtp,
        allow_cpu_for_sim=allow_cpu_for_sim,
    )
    if prep is None:
        return None

    comm, handle, sentinel_2d, stream_ptr, enable_pdl = prep
    also_write = 1 if bool(getattr(layer, "_nemochonk_roce_also_write_out", False)) else 0
    out_ptr = sentinel_2d.data_ptr() if also_write != 0 else 0
    c_roce = _build_c_roce_doorbell_args(
        handle, enable_pdl=enable_pdl, also_write_out_bf16=also_write
    )
    bias_contig = (
        (bias if bias.is_contiguous() else bias.contiguous())
        if isinstance(bias, torch.Tensor)
        else None
    )
    l2_bytes = resolve_bf12_aot_gemv_l2_prefetched_bytes(cache)
    _LAST_AOT_GEMV_L2_PREFETCHED_BYTES = l2_bytes
    _LAST_AOT_GEMV_STREAM_L2_EVICT = 1 if l2_bytes == 0 else 0

    if use_gemv_roce and gemv_v5_fn is not None:
        err = int(
            gemv_v5_fn(
                flat.data_ptr(),
                cache.packed_dense_ptr,
                cache.csr_row_ptr_ptr,
                cache.csr_col_val_ptr,
                bias_contig.data_ptr() if bias_contig is not None else 0,
                out_ptr,
                0,
                m,
                cache.n_rows,
                cache.k_cols,
                cache.nnz,
                cache.lut0,
                cache.lut1,
                cache.lut2,
                cache.lut3,
                l2_bytes,
                ctypes.byref(c_roce),
                None,
                None,
                stream_ptr,
            )
        )
        op_label = "bf12ug_gemv_m1_16_v5"
    else:
        assert tc_v6_fn is not None
        err = int(
            tc_v6_fn(
                flat.data_ptr(),
                cache.k_cols,
                0,
                0,
                1e-5,
                cache.packed_dense_ptr,
                cache.csr_row_ptr_ptr,
                cache.csr_col_val_ptr,
                bias_contig.data_ptr() if bias_contig is not None else 0,
                0,
                out_ptr,
                0,
                m,
                cache.n_rows,
                cache.k_cols,
                cache.nnz,
                cache.lut0,
                cache.lut1,
                cache.lut2,
                cache.lut3,
                l2_bytes,
                0.0,
                ctypes.byref(c_roce),
                stream_ptr,
            )
        )
        op_label = "bf12ug_tc_gemm_m17_128_v6"
    if err != 0:
        abort_bf12_fused_roce_doorbell_op(comm)
        raise RuntimeError(f"{op_label} (fused RoCE doorbell) failed with code {err}")

    commit_bf12_fused_roce_doorbell_op(
        flat.device,
        comm=comm,
        handle=handle,
        sentinel=sentinel_2d,
        stream_ptr=stream_ptr,
        m=m,
        hidden_size=cache.n_rows,
    )
    return sentinel_2d if is_2d else sentinel_2d.reshape(*orig_prefix, cache.n_rows)


def _apply_registered_bf12_roce_exit_linear_impl(
    x: torch.Tensor,
    exit_id: int,
    out_features: int,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    del out_features
    ref = _REGISTERED_ROCE_EXIT_LINEARS.get(int(exit_id))
    layer = ref() if ref is not None else None
    if layer is None:
        raise RuntimeError(f"unregistered BF12 RoCE exit linear id {exit_id}")
    allow_cpu = not x.is_cuda
    if bool(getattr(layer, "_nemochonk_roce_exit_enabled", False)):
        roce_out = _execute_bf12_roce_exit_linear_direct(
            layer, x, bias=bias, allow_cpu_for_sim=allow_cpu
        )
        if roce_out is not None:
            l2_plan = getattr(layer, "_nemochonk_l2pf_plan", None)
            if l2_plan is not None and x.is_cuda:
                from .l2_prefetch import L2Prefetcher

                num_toks = int(x.reshape(-1, x.shape[-1]).shape[0])
                L2Prefetcher.get(x.device).issue(l2_plan, num_toks)
            return roce_out

    out = apply_bf12_linear_if_packed(
        layer, x, bias=bias, _bypass_roce_exit_op=True, allow_cpu_for_sim=allow_cpu
    )
    if out is None:
        qm = getattr(layer, "quant_method", None)
        inner = getattr(qm, "_inner", qm)
        if inner is not None and hasattr(inner, "apply"):
            out = inner.apply(layer, x, bias=bias)
        else:
            raise RuntimeError(f"BF12 RoCE exit linear {exit_id} has no fallback packed weight")
    l2_plan = getattr(layer, "_nemochonk_l2pf_plan", None)
    if l2_plan is not None and x.is_cuda:
        from .l2_prefetch import L2Prefetcher

        num_toks = int(x.reshape(-1, x.shape[-1]).shape[0])
        L2Prefetcher.get(x.device).issue(l2_plan, num_toks)
    return out


if torch is not None and hasattr(torch, "library") and hasattr(torch.library, "custom_op"):

    @torch.library.custom_op(
        "spark_nemochonk::nemochonk_bf12_roce_exit_linear", mutates_args=()
    )
    def _sn_bf12_roce_exit_linear_op(
        x: torch.Tensor,
        exit_id: int,
        out_features: int,
    ) -> torch.Tensor:
        return _apply_registered_bf12_roce_exit_linear_impl(x, exit_id, out_features, None)

    @_sn_bf12_roce_exit_linear_op.register_fake
    def _sn_bf12_roce_exit_linear_fake(
        x: torch.Tensor,
        exit_id: int,
        out_features: int,
    ) -> torch.Tensor:
        del exit_id
        return x.new_empty((*x.shape[:-1], int(out_features)))

    @torch.library.custom_op(
        "spark_nemochonk::nemochonk_bf12_roce_exit_linear_bias", mutates_args=()
    )
    def _sn_bf12_roce_exit_linear_bias_op(
        x: torch.Tensor,
        bias: torch.Tensor,
        exit_id: int,
        out_features: int,
    ) -> torch.Tensor:
        return _apply_registered_bf12_roce_exit_linear_impl(x, exit_id, out_features, bias)

    @_sn_bf12_roce_exit_linear_bias_op.register_fake
    def _sn_bf12_roce_exit_linear_bias_fake(
        x: torch.Tensor,
        bias: torch.Tensor,
        exit_id: int,
        out_features: int,
    ) -> torch.Tensor:
        del bias, exit_id
        return x.new_empty((*x.shape[:-1], int(out_features)))

else:  # pragma: no cover
    _sn_bf12_roce_exit_linear_op = None
    _sn_bf12_roce_exit_linear_bias_op = None


def _ensure_roce_exit_linear_custom_op_registered() -> bool:
    global _ROCE_EXIT_LINEAR_CUSTOM_OP_REGISTERED
    if _ROCE_EXIT_LINEAR_CUSTOM_OP_REGISTERED:
        return True
    if torch is None:
        return False
    try:
        from vllm.utils.torch_utils import direct_register_custom_op
    except ImportError:
        _ROCE_EXIT_LINEAR_CUSTOM_OP_REGISTERED = True
        return _sn_bf12_roce_exit_linear_op is not None

    def _vllm_roce_exit_op(x: torch.Tensor, exit_id: int, out_features: int) -> torch.Tensor:
        return _apply_registered_bf12_roce_exit_linear_impl(x, exit_id, out_features, None)

    def _vllm_roce_exit_fake(x: torch.Tensor, exit_id: int, out_features: int) -> torch.Tensor:
        del exit_id
        return x.new_empty((*x.shape[:-1], int(out_features)))

    def _vllm_roce_exit_bias_op(
        x: torch.Tensor, bias: torch.Tensor, exit_id: int, out_features: int
    ) -> torch.Tensor:
        return _apply_registered_bf12_roce_exit_linear_impl(x, exit_id, out_features, bias)

    def _vllm_roce_exit_bias_fake(
        x: torch.Tensor, bias: torch.Tensor, exit_id: int, out_features: int
    ) -> torch.Tensor:
        del bias, exit_id
        return x.new_empty((*x.shape[:-1], int(out_features)))

    if not hasattr(getattr(torch.ops, "vllm", None), "nemochonk_bf12_roce_exit_linear"):
        direct_register_custom_op(
            op_name="nemochonk_bf12_roce_exit_linear",
            op_func=_vllm_roce_exit_op,
            fake_impl=_vllm_roce_exit_fake,
        )
    if not hasattr(getattr(torch.ops, "vllm", None), "nemochonk_bf12_roce_exit_linear_bias"):
        direct_register_custom_op(
            op_name="nemochonk_bf12_roce_exit_linear_bias",
            op_func=_vllm_roce_exit_bias_op,
            fake_impl=_vllm_roce_exit_bias_fake,
        )
    _ROCE_EXIT_LINEAR_CUSTOM_OP_REGISTERED = True
    return True


def _dispatch_roce_exit_linear_custom_op(
    layer: Any,
    x: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    if not _ROCE_EXIT_LINEAR_CUSTOM_OP_REGISTERED:
        _ensure_roce_exit_linear_custom_op_registered()
    exit_id = getattr(layer, "_nemochonk_roce_exit_id", None)
    if exit_id is None:
        exit_id = register_roce_exit_linear(layer)
        layer._nemochonk_roce_exit_id = exit_id
    packed = getattr(layer, "_bf12_csr_weight", None)
    out_dim = int(
        packed.out_features
        if packed is not None
        else getattr(layer, "_bf12_orig_shape", (5632, 0))[0]
    )
    vllm_ns = getattr(torch.ops, "vllm", None) if torch is not None else None
    if bias is None:
        if vllm_ns is not None and hasattr(vllm_ns, "nemochonk_bf12_roce_exit_linear"):
            return vllm_ns.nemochonk_bf12_roce_exit_linear(x, int(exit_id), out_dim)
        if _sn_bf12_roce_exit_linear_op is not None:
            return torch.ops.spark_nemochonk.nemochonk_bf12_roce_exit_linear(
                x, int(exit_id), out_dim
            )
    else:
        if vllm_ns is not None and hasattr(vllm_ns, "nemochonk_bf12_roce_exit_linear_bias"):
            return vllm_ns.nemochonk_bf12_roce_exit_linear_bias(x, bias, int(exit_id), out_dim)
        if _sn_bf12_roce_exit_linear_bias_op is not None:
            return torch.ops.spark_nemochonk.nemochonk_bf12_roce_exit_linear_bias(
                x, bias, int(exit_id), out_dim
            )
    return _apply_registered_bf12_roce_exit_linear_impl(x, int(exit_id), out_dim, bias)


def _apply_registered_bf12_epilogue_linear_impl(
    x: torch.Tensor,
    ep_id: int,
    out_features: int,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    del out_features
    ref = _REGISTERED_EPILOGUE_LINEARS.get(int(ep_id))
    layer = ref() if ref is not None else None
    if layer is None:
        raise RuntimeError(f"unregistered BF12 epilogue linear id {ep_id}")
    pre_hook = getattr(layer, "_nemochonk_pre_linear_hook", None)
    if callable(pre_hook):
        pre_hook(layer, x)
    allow_cpu = not x.is_cuda
    out = apply_bf12_linear_if_packed(
        layer,
        x,
        bias=bias,
        _bypass_epilogue_op=True,
        allow_cpu_for_sim=allow_cpu,
    )
    if out is None:
        qm = getattr(layer, "quant_method", None)
        inner = getattr(qm, "_inner", qm)
        if inner is not None and hasattr(inner, "apply"):
            out = inner.apply(layer, x, bias=bias)
        else:
            raise RuntimeError(f"BF12 epilogue linear {ep_id} has no fallback packed weight")
    l2_plan = getattr(layer, "_nemochonk_l2pf_plan", None)
    if l2_plan is not None and x.is_cuda:
        from .l2_prefetch import L2Prefetcher

        num_toks = int(x.reshape(-1, x.shape[-1]).shape[0])
        L2Prefetcher.get(x.device).issue(l2_plan, num_toks)
    return out


if torch is not None and hasattr(torch, "library") and hasattr(torch.library, "custom_op"):

    @torch.library.custom_op(
        "spark_nemochonk::nemochonk_bf12_epilogue_linear", mutates_args=()
    )
    def _sn_bf12_epilogue_linear_op(
        x: torch.Tensor,
        ep_id: int,
        out_features: int,
    ) -> torch.Tensor:
        return _apply_registered_bf12_epilogue_linear_impl(x, ep_id, out_features, None)

    @_sn_bf12_epilogue_linear_op.register_fake
    def _sn_bf12_epilogue_linear_fake(
        x: torch.Tensor,
        ep_id: int,
        out_features: int,
    ) -> torch.Tensor:
        del ep_id
        return x.new_empty((*x.shape[:-1], int(out_features)))

    @torch.library.custom_op(
        "spark_nemochonk::nemochonk_bf12_epilogue_linear_bias", mutates_args=()
    )
    def _sn_bf12_epilogue_linear_bias_op(
        x: torch.Tensor,
        bias: torch.Tensor,
        ep_id: int,
        out_features: int,
    ) -> torch.Tensor:
        return _apply_registered_bf12_epilogue_linear_impl(x, ep_id, out_features, bias)

    @_sn_bf12_epilogue_linear_bias_op.register_fake
    def _sn_bf12_epilogue_linear_bias_fake(
        x: torch.Tensor,
        bias: torch.Tensor,
        ep_id: int,
        out_features: int,
    ) -> torch.Tensor:
        del bias, ep_id
        return x.new_empty((*x.shape[:-1], int(out_features)))

else:  # pragma: no cover
    _sn_bf12_epilogue_linear_op = None
    _sn_bf12_epilogue_linear_bias_op = None


def _ensure_epilogue_linear_custom_op_registered() -> bool:
    global _EPILOGUE_LINEAR_CUSTOM_OP_REGISTERED
    if _EPILOGUE_LINEAR_CUSTOM_OP_REGISTERED:
        return True
    if torch is None:
        return False
    try:
        from vllm.utils.torch_utils import direct_register_custom_op
    except ImportError:
        _EPILOGUE_LINEAR_CUSTOM_OP_REGISTERED = True
        return _sn_bf12_epilogue_linear_op is not None

    def _vllm_ep_op(x: torch.Tensor, ep_id: int, out_features: int) -> torch.Tensor:
        return _apply_registered_bf12_epilogue_linear_impl(x, ep_id, out_features, None)

    def _vllm_ep_fake(x: torch.Tensor, ep_id: int, out_features: int) -> torch.Tensor:
        del ep_id
        return x.new_empty((*x.shape[:-1], int(out_features)))

    def _vllm_ep_bias_op(
        x: torch.Tensor, bias: torch.Tensor, ep_id: int, out_features: int
    ) -> torch.Tensor:
        return _apply_registered_bf12_epilogue_linear_impl(x, ep_id, out_features, bias)

    def _vllm_ep_bias_fake(
        x: torch.Tensor, bias: torch.Tensor, ep_id: int, out_features: int
    ) -> torch.Tensor:
        del bias, ep_id
        return x.new_empty((*x.shape[:-1], int(out_features)))

    if not hasattr(getattr(torch.ops, "vllm", None), "nemochonk_bf12_epilogue_linear"):
        direct_register_custom_op(
            op_name="nemochonk_bf12_epilogue_linear",
            op_func=_vllm_ep_op,
            fake_impl=_vllm_ep_fake,
        )
    if not hasattr(getattr(torch.ops, "vllm", None), "nemochonk_bf12_epilogue_linear_bias"):
        direct_register_custom_op(
            op_name="nemochonk_bf12_epilogue_linear_bias",
            op_func=_vllm_ep_bias_op,
            fake_impl=_vllm_ep_bias_fake,
        )
    _EPILOGUE_LINEAR_CUSTOM_OP_REGISTERED = True
    return True


def _dispatch_epilogue_linear_custom_op(
    layer: Any,
    x: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    if not _EPILOGUE_LINEAR_CUSTOM_OP_REGISTERED:
        _ensure_epilogue_linear_custom_op_registered()
    ep_id = getattr(layer, "_nemochonk_epilogue_id", None)
    if ep_id is None:
        ep_id = register_epilogue_linear(layer)
        layer._nemochonk_epilogue_id = ep_id
    packed = getattr(layer, "_bf12_csr_weight", None)
    out_dim = int(
        packed.out_features
        if packed is not None
        else getattr(layer, "_bf12_orig_shape", (getattr(getattr(layer, "weight", None), "shape", (0,))[0], 0))[0]
    )
    vllm_ns = getattr(torch.ops, "vllm", None) if torch is not None else None
    if bias is None:
        if vllm_ns is not None and hasattr(vllm_ns, "nemochonk_bf12_epilogue_linear"):
            return vllm_ns.nemochonk_bf12_epilogue_linear(x, int(ep_id), out_dim)
        if _sn_bf12_epilogue_linear_op is not None:
            return torch.ops.spark_nemochonk.nemochonk_bf12_epilogue_linear(
                x, int(ep_id), out_dim
            )
    else:
        if vllm_ns is not None and hasattr(vllm_ns, "nemochonk_bf12_epilogue_linear_bias"):
            return vllm_ns.nemochonk_bf12_epilogue_linear_bias(x, bias, int(ep_id), out_dim)
        if _sn_bf12_epilogue_linear_bias_op is not None:
            return torch.ops.spark_nemochonk.nemochonk_bf12_epilogue_linear_bias(
                x, bias, int(ep_id), out_dim
            )
    return _apply_registered_bf12_epilogue_linear_impl(x, int(ep_id), out_dim, bias)


def apply_bf12_linear_if_packed(
    layer: torch.nn.Module,
    x: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    _bypass_roce_exit_op: bool = False,
    _bypass_epilogue_op: bool = False,
    allow_cpu_for_sim: bool = False,
) -> torch.Tensor | None:
    """Execute `x @ W^T (+ bias)` if `layer` holds `BF12CSRWeight` or `BF12ColSkipWeight`."""
    global _LAST_AOT_GEMV_STREAM_L2_EVICT, _LAST_AOT_GEMV_L2_PREFETCHED_BYTES
    colskip: Any = getattr(layer, "_bf12_colskip_weight", None)
    if isinstance(colskip, BF12ColSkipWeight):
        if x.dtype != torch.bfloat16 or not (x.is_cuda or allow_cpu_for_sim):
            raise RuntimeError(
                f"BF12ColSkipWeight linear expects CUDA bfloat16 activations, got {x.dtype} on {x.device}"
            )
        return apply_bf12_colskip_w2(colskip, x, fuse_relu2=False, bias=bias)

    packed: Any = getattr(layer, "_bf12_csr_weight", None)
    if packed is None:
        return None
    if x.dtype != torch.bfloat16 or not (x.is_cuda or allow_cpu_for_sim):
        raise RuntimeError(
            f"BF12+CSR linear expects CUDA bfloat16 activations, got {x.dtype} on {x.device}"
        )

    if not _bypass_roce_exit_op and bool(getattr(layer, "_nemochonk_roce_exit_enabled", False)):
        return _dispatch_roce_exit_linear_custom_op(layer, x, bias=bias)
    if not _bypass_epilogue_op and (
        callable(getattr(layer, "_nemochonk_pre_linear_hook", None))
        or (
            hasattr(torch, "compiler")
            and torch.compiler.is_compiling()
            and (
                getattr(layer, "_bf12_tail_bf16_spec", None) is not None
                or getattr(layer, "_bf12_fp8_kv_spec", None) is not None
            )
        )
    ):
        return _dispatch_epilogue_linear_custom_op(layer, x, bias=bias)

    tail_spec: _BF12TailBf16Spec | None = getattr(layer, "_bf12_tail_bf16_spec", None)
    if tail_spec is not None:
        tail_spec.last_m = 0
    fp8_spec: _BF12Fp8KvEpilogueSpec | None = getattr(layer, "_bf12_fp8_kv_spec", None)
    if fp8_spec is not None:
        fp8_spec.written_last_step = False
        fp8_spec.last_m = 0

    is_2d = x.ndim == 2
    orig_prefix = x.shape[:-1]
    flat = x if is_2d else x.reshape(-1, x.shape[-1])
    if not flat.is_contiguous():
        flat = flat.contiguous()
    m = int(flat.shape[0])

    # Ultra-low-overhead hot decode fast path (`1 <= M <= 16`): single direct ctypes call
    # using pre-cached raw C integer pointers on `BF12AotGemvCache` (`0` dict/tuple lookups).
    if 1 <= m <= 16 and m <= bf12_aot_gemv_max_m() and is_bf12_aot_gemv_enabled():
        gemv_v5_fn = _BF12UG_GEMV_V5_FN
        gemv_v4_fn = _BF12UG_GEMV_V4_FN
        gemv_fn = _BF12UG_GEMV_FN
        if gemv_v4_fn is None and gemv_fn is None and load_bf12_unpack_gemm_lib() is not None:
            gemv_v5_fn = _BF12UG_GEMV_V5_FN
            gemv_v4_fn = _BF12UG_GEMV_V4_FN
            gemv_fn = _BF12UG_GEMV_FN
        if gemv_v4_fn is not None or gemv_fn is not None:
            cache = getattr(layer, "_bf12_aot_gemv_cache", None)
            if not isinstance(cache, BF12AotGemvCache):
                cache = ensure_bf12_aot_gemv_cache(
                    packed, lut_u32=getattr(layer, "_bf12_lut_u32", None)
                )
                layer._bf12_aot_gemv_cache = cache  # type: ignore[attr-defined]
            if int(flat.shape[1]) != cache.k_cols:
                raise ValueError(f"activation K={flat.shape[1]} != BF12CSRWeight K={cache.k_cols}")
            out = torch.empty((m, cache.n_rows), dtype=torch.bfloat16, device=flat.device)
            bias_contig = (
                bias.contiguous()
                if isinstance(bias, torch.Tensor) and bias.dtype == torch.bfloat16
                else None
            )
            l2_bytes = resolve_bf12_aot_gemv_l2_prefetched_bytes(cache)
            evict_flag = 1 if l2_bytes == 0 else 0
            _LAST_AOT_GEMV_L2_PREFETCHED_BYTES = l2_bytes
            _LAST_AOT_GEMV_STREAM_L2_EVICT = evict_flag
            stream_ptr = (
                int(torch.cuda.current_stream(flat.device).cuda_stream)
                if flat.device.type == "cuda"
                else 0
            )

            c_tail_ptr = None
            use_tail = (
                gemv_v5_fn is not None
                and tail_spec is not None
                and is_sm121_gdp_fused_prep_enabled()
                and tail_spec.tail_weight.device == flat.device
                and int(tail_spec.tail_weight.shape[1]) == cache.k_cols
            )
            if use_tail and tail_spec is not None:
                if int(tail_spec.tail_out_buf.shape[0]) < m:
                    tail_spec.tail_out_buf = torch.zeros(
                        (max(16, m), tail_spec.tail_n_rows),
                        dtype=torch.float32,
                        device=flat.device,
                    )
                c_tail = CBf12TailBf16Args(
                    tail_w_bf16=ctypes.c_void_p(tail_spec.tail_weight.data_ptr()),
                    tail_out_f32=ctypes.c_void_p(tail_spec.tail_out_buf.data_ptr()),
                    tail_out_stride=int(tail_spec.tail_n_rows),
                    tail_n_rows=int(tail_spec.tail_n_rows),
                    tail_valid_heads=int(tail_spec.valid_heads),
                    tail_num_householder=int(tail_spec.num_householder),
                    reserved0=0,
                )
                c_tail_ptr = ctypes.byref(c_tail)

            c_fp8_ptr = None
            use_fp8 = False
            if (
                gemv_v5_fn is not None
                and fp8_spec is not None
                and is_dsa_fused_fp8_kv_write_enabled()
            ):
                kv_t = (
                    fp8_spec.kv_cache_getter()
                    if fp8_spec.kv_cache_getter is not None
                    else fp8_spec.kv_cache
                )
                sm_t = (
                    fp8_spec.slot_mapping_getter()
                    if fp8_spec.slot_mapping_getter is not None
                    else fp8_spec.slot_mapping
                )
                kv_layout = _resolve_fp8_kv_cache_layout(kv_t) if kv_t is not None else None
                if (
                    kv_layout is not None
                    and isinstance(sm_t, torch.Tensor)
                    and sm_t.dtype in (torch.int32, torch.int64)
                    and sm_t.device == flat.device
                    and kv_t.device == flat.device
                    and int(sm_t.numel()) >= m
                ):
                    sm_1d = sm_t.reshape(-1)
                    if not sm_1d.is_contiguous():
                        sm_1d = sm_1d.contiguous()
                    kv_ptr, blk_stride, blk_sz, max_blks = kv_layout
                    c_fp8 = CBf12Fp8KvWriteArgs(
                        kv_cache=ctypes.c_void_p(kv_ptr),
                        slot_mapping=ctypes.c_void_p(sm_1d.data_ptr()),
                        group_counters=ctypes.c_void_p(fp8_spec.group_counters.data_ptr()),
                        block_stride_bytes=int(blk_stride),
                        block_size=int(blk_sz),
                        max_blocks=int(max_blks),
                        slot_is_i64=1 if sm_1d.dtype == torch.int64 else 0,
                        kv_row_offset=int(fp8_spec.kv_row_offset),
                        amax_floor=float(fp8_spec.amax_floor),
                        reserved0=0,
                    )
                    c_fp8_ptr = ctypes.byref(c_fp8)
                    use_fp8 = True

            if gemv_v5_fn is not None and (c_tail_ptr is not None or c_fp8_ptr is not None):
                err = int(
                    gemv_v5_fn(
                        flat.data_ptr(),
                        cache.packed_dense_ptr,
                        cache.csr_row_ptr_ptr,
                        cache.csr_col_val_ptr,
                        bias_contig.data_ptr() if bias_contig is not None else 0,
                        out.data_ptr(),
                        0,
                        m,
                        cache.n_rows,
                        cache.k_cols,
                        cache.nnz,
                        cache.lut0,
                        cache.lut1,
                        cache.lut2,
                        cache.lut3,
                        l2_bytes,
                        None,
                        c_tail_ptr,
                        c_fp8_ptr,
                        stream_ptr,
                    )
                )
            elif gemv_v4_fn is not None:
                err = int(
                    gemv_v4_fn(
                        flat.data_ptr(),
                        cache.k_cols,
                        0,
                        0,
                        1e-5,
                        cache.packed_dense_ptr,
                        cache.csr_row_ptr_ptr,
                        cache.csr_col_val_ptr,
                        bias_contig.data_ptr() if bias_contig is not None else 0,
                        0,
                        out.data_ptr(),
                        0,
                        m,
                        cache.n_rows,
                        cache.k_cols,
                        cache.nnz,
                        cache.lut0,
                        cache.lut1,
                        cache.lut2,
                        cache.lut3,
                        l2_bytes,
                        stream_ptr,
                    )
                )
            else:
                err = int(
                    gemv_fn(
                        flat.data_ptr(),
                        cache.packed_dense_ptr,
                        cache.csr_row_ptr_ptr,
                        cache.csr_col_val_ptr,
                        bias_contig.data_ptr() if bias_contig is not None else 0,
                        out.data_ptr(),
                        0,
                        m,
                        cache.n_rows,
                        cache.k_cols,
                        cache.nnz,
                        cache.lut0,
                        cache.lut1,
                        cache.lut2,
                        cache.lut3,
                        evict_flag,
                        stream_ptr,
                    )
                )
            if err != 0:
                raise RuntimeError(f"bf12ug_gemv_m1_16 failed with code {err}")
            if use_tail and tail_spec is not None:
                tail_spec.last_m = m
            if use_fp8 and fp8_spec is not None:
                fp8_spec.written_last_step = True
                fp8_spec.last_m = m
            if bias is not None and bias_contig is None:
                out = out + bias
            return out if is_2d else out.reshape(*orig_prefix, cache.n_rows)

    n = int(packed.out_features)
    k = int(packed.in_features)
    if m == 0:
        return torch.empty((*orig_prefix, n), dtype=torch.bfloat16, device=x.device)

    if _PENDING_BF12_SPECS and not (
        torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
    ):
        flush_pending_bf12_compiles()

    max_m = bf12_max_gemv_rows()
    if bf12_tc_gemm_min_m() <= m <= max_m:
        lut_u32 = getattr(layer, "_bf12_lut_u32", None)
        tc_out = apply_bf12_tc_gemm_m17_128(
            packed, flat, bias=bias, lut_u32=lut_u32
        )
        if tc_out is not None:
            return tc_out.reshape(*orig_prefix, n)

    if not getattr(layer, "_bf12_is_vision", False) and (
        m <= max_m
        or (torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
    ):
        from b12x.gemm import bf12_csr_gemv as bf12

        out = bf12.bf12_csr_gemv(
            flat,
            packed,
            output_dtype=torch.bfloat16,
            specialize_lut=True,
        )
        if bias is not None:
            out = out + bias
        return out.reshape(*orig_prefix, n)

    # Large prefill chunk (eager, outside CUDA graph): unpack bitwise into the
    # stream-keyed 1-layer scratch buffer via AoT `libbf12_unpack_gemm.so` (zero
    # temporary GPU allocations, zero H2D LUT syncs) and run cuBLAS `F.linear`.
    scratch = _get_unpack_scratch(x.device, n, k)
    lut_u32 = getattr(layer, "_bf12_lut_u32", None)
    unpacked = fast_unpack_bf12_csr_weight(packed, out=scratch, lut_u32=lut_u32)
    if unpacked is None:
        from b12x.gemm import bf12_csr_gemv as bf12

        unpacked = (
            bf12.unpack_bf12_csr_weight(packed, out=scratch)
            if _supports_unpack_out(bf12)
            else _copy_unpacked(bf12, packed, scratch)
        )
    out = F.linear(flat, unpacked, bias)
    return out.reshape(*orig_prefix, n)


_UNPACK_ACCEPTS_OUT: bool | None = None


def _supports_unpack_out(bf12_mod: Any) -> bool:
    global _UNPACK_ACCEPTS_OUT
    if _UNPACK_ACCEPTS_OUT is None:
        import inspect

        sig = inspect.signature(bf12_mod.unpack_bf12_csr_weight)
        _UNPACK_ACCEPTS_OUT = "out" in sig.parameters
    return _UNPACK_ACCEPTS_OUT


def _copy_unpacked(bf12_mod: Any, packed: Any, scratch: torch.Tensor) -> torch.Tensor:
    tmp = bf12_mod.unpack_bf12_csr_weight(packed)
    scratch.copy_(tmp)
    del tmp
    return scratch


def _packed_module_nbytes(mod: Any) -> int:
    colskip = getattr(mod, "_bf12_colskip_weight", None)
    if isinstance(colskip, BF12ColSkipWeight):
        return colskip.total_bytes
    packed = getattr(mod, "_bf12_csr_weight", None)
    if packed is not None:
        return int(
            packed.packed_dense.numel() * packed.packed_dense.element_size()
            + packed.csr_row_ptr.numel() * packed.csr_row_ptr.element_size()
            + packed.csr_col_val.numel() * packed.csr_col_val.element_size()
        )
    return 0


def pack_model_bf12_trunk(root: torch.nn.Module) -> tuple[int, int]:
    """Pack all eligible unquantized BF16 linears under `root`. Returns `(count, saved_bytes)`."""
    if not is_bf12_trunk_enabled():
        return 0, 0

    count = 0
    saved_bytes = 0
    for name, mod in root.named_modules():
        w = getattr(mod, "weight", None)
        orig_nbytes = (
            int(w.numel() * w.element_size())
            if isinstance(w, torch.Tensor) and w.dtype == torch.bfloat16
            else 0
        )
        if orig_nbytes == 0:
            continue
        if pack_linear_layer_bf12_inplace(mod, layer_name=name):
            packed_nbytes = _packed_module_nbytes(mod)
            count += 1
            saved_bytes += max(0, orig_nbytes - packed_nbytes)

    if count > 0:
        torch.cuda.empty_cache()
        logger.info(
            "Spark NemoChonk BF12+CSR trunk: packed %d BF16 projections bit-exactly "
            "(reclaimed %.2f GiB unified RAM; 25%% lower decode weight traffic).",
            count,
            saved_bytes / (1024**3),
        )
    return count, saved_bytes


class _BF12QuantMethodProxy:
    """Transparent proxy over `UnquantizedLinearMethod` that packs & runs BF12+CSR."""

    def __init__(
        self, inner: Any, layer_name: str, *, allow_vision: bool = False
    ) -> None:
        self._inner = inner
        self._layer_name = layer_name
        self._allow_vision = allow_vision

    def __getattr__(self, item: str) -> Any:
        return getattr(self._inner, item)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if hasattr(self._inner, "process_weights_after_loading"):
            self._inner.process_weights_after_loading(layer)
        pack_linear_layer_bf12_inplace(
            layer,
            layer_name=self._layer_name,
            allow_vision=self._allow_vision,
        )

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if bool(getattr(layer, "_nemochonk_roce_exit_enabled", False)):
            # Custom op `nemochonk_bf12_roce_exit_linear` internally issues `L2Prefetcher` right after doorbell!
            return _dispatch_roce_exit_linear_custom_op(layer, x, bias=bias)
        if callable(getattr(layer, "_nemochonk_pre_linear_hook", None)) or (
            hasattr(torch, "compiler")
            and torch.compiler.is_compiling()
            and (
                getattr(layer, "_bf12_tail_bf16_spec", None) is not None
                or getattr(layer, "_bf12_fp8_kv_spec", None) is not None
            )
        ):
            return _dispatch_epilogue_linear_custom_op(layer, x, bias=bias)
        bf12_out = apply_bf12_linear_if_packed(layer, x, bias=bias)
        out = bf12_out if bf12_out is not None else self._inner.apply(layer, x, bias=bias)
        l2_plan = getattr(layer, "_nemochonk_l2pf_plan", None)
        if l2_plan is not None and x.is_cuda:
            from .l2_prefetch import L2Prefetcher

            num_toks = int(x.reshape(-1, x.shape[-1]).shape[0])
            L2Prefetcher.get(x.device).issue(l2_plan, num_toks)
        return out


def register_latent_moe_layer(moe_mod: Any) -> int:
    moe_id = id(moe_mod)
    _REGISTERED_LATENT_MOE[moe_id] = _weak_or_strong_ref(moe_mod)  # type: ignore[assignment]
    return moe_id


def try_fused_latent_moe_up(
    moe: Any,
    routed_output: torch.Tensor,
    shared_output: torch.Tensor | None = None,
    *,
    allow_cpu_for_sim: bool = False,
) -> torch.Tensor | None:
    """Attempt 1-launch AoT SM121 `ABI v4`/`v5`/`v6` `RMSNorm(full_k) + slice + BF12+CSR GEMV/TMA-TC (+ shared_output + optional RoCE doorbell)`."""
    global _LAST_AOT_GEMV_STREAM_L2_EVICT, _LAST_AOT_GEMV_L2_PREFETCHED_BYTES
    if not is_fused_latent_moe_up_enabled():
        return None
    if torch is None or not isinstance(routed_output, torch.Tensor):
        return None
    if routed_output.dtype != torch.bfloat16:
        return None
    if not (routed_output.is_cuda or allow_cpu_for_sim):
        from .fused_roce_wideresidual import _COMM_OVERRIDE_FOR_TESTS

        if _COMM_OVERRIDE_FOR_TESTS is None:
            return None
        allow_cpu_for_sim = True

    up_proj = getattr(moe, "routed_expert_up_proj", None)
    norm = getattr(moe, "routed_expert_norm", None)
    if up_proj is None or norm is None:
        return None
    packed = getattr(up_proj, "_bf12_csr_weight", None)
    if packed is None:
        return None
    norm_w = getattr(norm, "weight", None)
    if not isinstance(norm_w, torch.Tensor) or norm_w.dtype != torch.bfloat16:
        return None
    rms_eps = float(
        getattr(norm, "variance_epsilon", getattr(norm, "eps", 1e-5))
    )

    if _BF12UG_ABI_LOADED == 0:
        load_bf12_unpack_gemm_lib()

    is_2d = routed_output.ndim == 2
    orig_prefix = routed_output.shape[:-1]
    flat_routed = (
        routed_output
        if is_2d
        else routed_output.reshape(-1, routed_output.shape[-1])
    )
    m = int(flat_routed.shape[0])
    full_k = int(flat_routed.shape[1])
    use_gemv = (
        1 <= m <= 16
        and m <= bf12_aot_gemv_max_m()
        and is_bf12_aot_gemv_enabled()
    )
    use_tc_v6 = (
        not use_gemv
        and bf12_tc_gemm_min_m() <= m <= min(128, bf12_max_gemv_rows())
        and is_bf12_tc_gemm_enabled()
        and _BF12UG_TC_GEMM_V6_FN is not None
    )
    if not (use_gemv or use_tc_v6):
        return None

    cache = getattr(up_proj, "_bf12_aot_gemv_cache", None)
    if not isinstance(cache, BF12AotGemvCache):
        cache = ensure_bf12_aot_gemv_cache(
            packed, lut_u32=getattr(up_proj, "_bf12_lut_u32", None)
        )
        up_proj._bf12_aot_gemv_cache = cache  # type: ignore[attr-defined]

    k_shard = cache.k_cols
    tp_size = int(getattr(up_proj, "tp_size", 1) or 1)
    input_is_parallel = bool(getattr(up_proj, "input_is_parallel", True))
    if not input_is_parallel and tp_size > 1:
        tp_rank = int(getattr(up_proj, "tp_rank", 0) or 0)
        if k_shard * tp_size != full_k or not (0 <= tp_rank < tp_size):
            return None
        slice_col_offset = tp_rank * k_shard
    else:
        if k_shard != full_k:
            return None
        slice_col_offset = 0

    bias = (
        getattr(up_proj, "bias", None)
        if not getattr(up_proj, "skip_bias_add", False)
        else None
    )

    # Track 10A-1 / 12A: Fused `bf12ug_gemv_m1_16_fused_v5` (`M = 1..16`) or
    # `bf12ug_tc_gemm_m17_128_v6` (`M = 17..128`) -> `send[(counters[0]+1) & 1]` + RDMA doorbell
    # for the 36 trunk `MistralLatentMoE` exits (`reduce_combined == False`, `uses_wide_residual == True`).
    want_roce_exit = getattr(moe, "_nemochonk_roce_exit_enabled", None)
    if want_roce_exit is None:
        want_roce_exit = (
            not bool(getattr(moe, "reduce_combined", False))
            and bool(getattr(moe, "uses_wide_residual", True))
            and bool(getattr(moe, "up_sharded", True))
        )
    fused_v5_fn = _BF12UG_GEMV_FUSED_V5_FN
    tc_v6_fn = _BF12UG_TC_GEMM_V6_FN
    can_roce_fn = (fused_v5_fn is not None) if use_gemv else (tc_v6_fn is not None)

    out: torch.Tensor | None = None
    if bool(want_roce_exit) and can_roce_fn and (bias is None or bias.dtype == torch.bfloat16):
        from .fused_roce_wideresidual import (
            abort_bf12_fused_roce_doorbell_op,
            begin_bf12_fused_roce_doorbell_op,
            commit_bf12_fused_roce_doorbell_op,
        )

        for_mtp = bool(getattr(moe, "_nemochonk_roce_exit_mtp_norm", False))
        prep = begin_bf12_fused_roce_doorbell_op(
            flat_routed.device,
            m=m,
            hidden_size=cache.n_rows,
            for_mtp_norm=for_mtp,
            allow_cpu_for_sim=allow_cpu_for_sim,
        )
        if prep is not None:
            comm, handle, sentinel_2d, stream_ptr, enable_pdl = prep
            flat_contig = flat_routed if flat_routed.is_contiguous() else flat_routed.contiguous()
            nw_contig = norm_w if norm_w.is_contiguous() else norm_w.contiguous()
            res_contig: torch.Tensor | None = None
            if shared_output is not None:
                res_2d = (
                    shared_output
                    if shared_output.ndim == 2
                    else shared_output.reshape(-1, shared_output.shape[-1])
                )
                if res_2d.dtype != torch.bfloat16 or tuple(int(d) for d in res_2d.shape) != (m, cache.n_rows):
                    abort_bf12_fused_roce_doorbell_op(comm)
                    raise ValueError(
                        f"shared_output shape/dtype {res_2d.dtype} {tuple(res_2d.shape)} != expected ({m}, {cache.n_rows})"
                    )
                res_contig = res_2d if res_2d.is_contiguous() else res_2d.contiguous()
            bias_contig = (
                (bias if bias.is_contiguous() else bias.contiguous())
                if isinstance(bias, torch.Tensor)
                else None
            )
            also_write = 1 if bool(getattr(moe, "_nemochonk_roce_also_write_out", False)) else 0
            out_ptr = sentinel_2d.data_ptr() if also_write != 0 else 0
            c_roce = _build_c_roce_doorbell_args(
                handle, enable_pdl=enable_pdl, also_write_out_bf16=also_write
            )
            l2_bytes = resolve_bf12_aot_gemv_l2_prefetched_bytes(cache)
            _LAST_AOT_GEMV_L2_PREFETCHED_BYTES = l2_bytes
            _LAST_AOT_GEMV_STREAM_L2_EVICT = 1 if l2_bytes == 0 else 0

            if use_gemv and fused_v5_fn is not None:
                err = int(
                    fused_v5_fn(
                        flat_contig.data_ptr(),
                        full_k,
                        int(slice_col_offset),
                        nw_contig.data_ptr(),
                        float(rms_eps),
                        cache.packed_dense_ptr,
                        cache.csr_row_ptr_ptr,
                        cache.csr_col_val_ptr,
                        bias_contig.data_ptr() if bias_contig is not None else 0,
                        res_contig.data_ptr() if res_contig is not None else 0,
                        out_ptr,
                        0,
                        m,
                        cache.n_rows,
                        cache.k_cols,
                        cache.nnz,
                        cache.lut0,
                        cache.lut1,
                        cache.lut2,
                        cache.lut3,
                        l2_bytes,
                        ctypes.byref(c_roce),
                        stream_ptr,
                    )
                )
                op_label = "bf12ug_gemv_m1_16_fused_v5"
            else:
                assert tc_v6_fn is not None
                err = int(
                    tc_v6_fn(
                        flat_contig.data_ptr(),
                        full_k,
                        int(slice_col_offset),
                        nw_contig.data_ptr(),
                        float(rms_eps),
                        cache.packed_dense_ptr,
                        cache.csr_row_ptr_ptr,
                        cache.csr_col_val_ptr,
                        bias_contig.data_ptr() if bias_contig is not None else 0,
                        res_contig.data_ptr() if res_contig is not None else 0,
                        out_ptr,
                        0,
                        m,
                        cache.n_rows,
                        cache.k_cols,
                        cache.nnz,
                        cache.lut0,
                        cache.lut1,
                        cache.lut2,
                        cache.lut3,
                        l2_bytes,
                        0.0,
                        ctypes.byref(c_roce),
                        stream_ptr,
                    )
                )
                op_label = "bf12ug_tc_gemm_m17_128_v6"
            if err != 0:
                abort_bf12_fused_roce_doorbell_op(comm)
                raise RuntimeError(f"{op_label} failed with code {err}")

            commit_bf12_fused_roce_doorbell_op(
                flat_routed.device,
                comm=comm,
                handle=handle,
                sentinel=sentinel_2d,
                stream_ptr=stream_ptr,
                m=m,
                hidden_size=cache.n_rows,
            )
            out = sentinel_2d if is_2d else sentinel_2d.reshape(*orig_prefix, cache.n_rows)

    if out is None:
        if use_gemv:
            out = apply_bf12_fused_rmsnorm_slice_gemv_m1_16(
                packed,
                routed_output,
                slice_col_offset=slice_col_offset,
                rms_weight=norm_w,
                rms_eps=rms_eps,
                residual_add=shared_output,
                bias=bias,
                lut_u32=getattr(up_proj, "_bf12_lut_u32", None),
            )
        else:
            out = apply_bf12_fused_rmsnorm_slice_tc_m17_128(
                packed,
                routed_output,
                slice_col_offset=slice_col_offset,
                rms_weight=norm_w,
                rms_eps=rms_eps,
                residual_add=shared_output,
                bias=bias,
                lut_u32=getattr(up_proj, "_bf12_lut_u32", None),
            )
    if out is None:
        return None

    l2_plan = getattr(up_proj, "_nemochonk_l2pf_plan", None)
    if l2_plan is not None and routed_output.is_cuda:
        from .l2_prefetch import L2Prefetcher

        L2Prefetcher.get(routed_output.device).issue(l2_plan, m)
    return out


def apply_registered_fused_latent_moe_up(
    moe_id: int,
    routed_output: torch.Tensor,
    shared_output: torch.Tensor | None = None,
) -> torch.Tensor:
    """Custom-op runtime dispatch for `MistralLatentMoE.routed_expert_up_proj` (`M = 1..16` fused, `M > 16` stock fallback)."""
    ref = _REGISTERED_LATENT_MOE.get(int(moe_id))
    moe = ref() if ref is not None else None
    if moe is None:
        raise RuntimeError(f"unregistered MistralLatentMoE layer id {moe_id}")

    fused = try_fused_latent_moe_up(moe, routed_output, shared_output=shared_output)
    if fused is not None:
        return fused

    normed = moe.routed_expert_norm(routed_output)
    routed_up, _ = moe.routed_expert_up_proj(normed)
    if shared_output is not None:
        return shared_output + routed_up
    return routed_up


def apply_registered_moe_shared_experts(
    moe_id: int,
    ffn_input: torch.Tensor,
) -> torch.Tensor:
    """Single-stream `S_main` shared-expert execution gated on `nemochonk_roce_doorbell_begin` token."""
    ref = _REGISTERED_LATENT_MOE.get(int(moe_id))
    moe = ref() if ref is not None else None
    if moe is None:
        raise RuntimeError(f"unregistered MistralLatentMoE layer id {moe_id}")
    return moe.shared_experts(ffn_input)


if torch is not None and hasattr(torch, "library") and hasattr(torch.library, "custom_op"):

    @torch.library.custom_op(
        "spark_nemochonk::nemochonk_moe_shared_experts", mutates_args=()
    )
    def _sn_moe_shared_experts_op(
        ffn_input: torch.Tensor,
        tok: torch.Tensor,
        moe_id: int,
        out_features: int,
    ) -> torch.Tensor:
        del tok, out_features
        return apply_registered_moe_shared_experts(int(moe_id), ffn_input)

    @_sn_moe_shared_experts_op.register_fake
    def _sn_moe_shared_experts_fake(
        ffn_input: torch.Tensor,
        tok: torch.Tensor,
        moe_id: int,
        out_features: int,
    ) -> torch.Tensor:
        del tok, moe_id
        return ffn_input.new_empty((*ffn_input.shape[:-1], int(out_features)))

    @torch.library.custom_op(
        "spark_nemochonk::nemochonk_fused_latent_moe_up", mutates_args=()
    )
    def _sn_fused_latent_moe_up_op(
        routed_output: torch.Tensor,
        shared_output: torch.Tensor,
        moe_id: int,
        out_features: int,
    ) -> torch.Tensor:
        del out_features
        return apply_registered_fused_latent_moe_up(
            int(moe_id), routed_output, shared_output=shared_output
        )

    @_sn_fused_latent_moe_up_op.register_fake
    def _sn_fused_latent_moe_up_fake(
        routed_output: torch.Tensor,
        shared_output: torch.Tensor,
        moe_id: int,
        out_features: int,
    ) -> torch.Tensor:
        del shared_output, moe_id
        return routed_output.new_empty((*routed_output.shape[:-1], int(out_features)))

else:  # pragma: no cover
    _sn_moe_shared_experts_op = None
    _sn_fused_latent_moe_up_op = None


def _ensure_latent_moe_custom_op_registered() -> bool:
    global _LATENT_MOE_CUSTOM_OP_REGISTERED
    from .fused_roce_wideresidual import ensure_doorbell_custom_ops_registered

    ensure_doorbell_custom_ops_registered()
    if _LATENT_MOE_CUSTOM_OP_REGISTERED:
        return True
    try:
        from vllm.utils.torch_utils import direct_register_custom_op
    except ImportError:
        return False

    def _nemochonk_fused_latent_moe_up(
        routed_output: torch.Tensor,
        shared_output: torch.Tensor,
        moe_id: int,
        out_features: int,
    ) -> torch.Tensor:
        del out_features
        return apply_registered_fused_latent_moe_up(
            int(moe_id), routed_output, shared_output=shared_output
        )

    def _nemochonk_fused_latent_moe_up_fake(
        routed_output: torch.Tensor,
        shared_output: torch.Tensor,
        moe_id: int,
        out_features: int,
    ) -> torch.Tensor:
        del shared_output, moe_id
        return routed_output.new_empty((*routed_output.shape[:-1], int(out_features)))

    def _nemochonk_fused_latent_moe_up_nores(
        routed_output: torch.Tensor,
        moe_id: int,
        out_features: int,
    ) -> torch.Tensor:
        del out_features
        return apply_registered_fused_latent_moe_up(
            int(moe_id), routed_output, shared_output=None
        )

    def _nemochonk_fused_latent_moe_up_nores_fake(
        routed_output: torch.Tensor,
        moe_id: int,
        out_features: int,
    ) -> torch.Tensor:
        del moe_id
        return routed_output.new_empty((*routed_output.shape[:-1], int(out_features)))

    def _nemochonk_moe_shared_experts(
        ffn_input: torch.Tensor,
        tok: torch.Tensor,
        moe_id: int,
        out_features: int,
    ) -> torch.Tensor:
        del tok, out_features
        return apply_registered_moe_shared_experts(int(moe_id), ffn_input)

    def _nemochonk_moe_shared_experts_fake(
        ffn_input: torch.Tensor,
        tok: torch.Tensor,
        moe_id: int,
        out_features: int,
    ) -> torch.Tensor:
        del tok, moe_id
        return ffn_input.new_empty((*ffn_input.shape[:-1], int(out_features)))

    if not hasattr(getattr(torch.ops, "vllm", None), "nemochonk_fused_latent_moe_up"):
        direct_register_custom_op(
            op_name="nemochonk_fused_latent_moe_up",
            op_func=_nemochonk_fused_latent_moe_up,
            fake_impl=_nemochonk_fused_latent_moe_up_fake,
        )
    if not hasattr(getattr(torch.ops, "vllm", None), "nemochonk_fused_latent_moe_up_nores"):
        direct_register_custom_op(
            op_name="nemochonk_fused_latent_moe_up_nores",
            op_func=_nemochonk_fused_latent_moe_up_nores,
            fake_impl=_nemochonk_fused_latent_moe_up_nores_fake,
        )
    if not hasattr(getattr(torch.ops, "vllm", None), "nemochonk_moe_shared_experts"):
        direct_register_custom_op(
            op_name="nemochonk_moe_shared_experts",
            op_func=_nemochonk_moe_shared_experts,
            fake_impl=_nemochonk_moe_shared_experts_fake,
        )
    _LATENT_MOE_CUSTOM_OP_REGISTERED = True
    return True


def _make_latent_moe_forward_wrapper(
    orig_forward: Any,
    *,
    all_reduce_fn: Any = None,
    overlap_reg: Any = None,
    local_router_logits_fn: Any = None,
) -> Any:
    del local_router_logits_fn
    if getattr(orig_forward, "_spark_nemochonk_fused_latent_up_wrapped", False):
        return orig_forward

    from .fused_roce_wideresidual import (
        can_use_sparknet_direct_doorbell,
        is_moe_doorbell_first_enabled,
        load_fused_roce_wr_lib,
        roce_doorbell_begin_op,
        roce_doorbell_end_op,
        run_high_priority_roce_overlap,
        set_doorbell_default_ar_fn,
    )

    load_fused_roce_wr_lib()
    _ensure_latent_moe_custom_op_registered()
    resolved_ar_fn = all_reduce_fn
    if resolved_ar_fn is None:
        try:
            from vllm.distributed import (
                tensor_model_parallel_all_reduce as resolved_ar_fn,
            )
        except ImportError:
            resolved_ar_fn = lambda t: t  # noqa: E731
    set_doorbell_default_ar_fn(resolved_ar_fn)

    def wrapped_latent_moe_forward(
        self: Any,
        ffn_input: Any,
        router_input: Any,
        down_proj_input: Any,
        *,
        scatter: Any = None,
        gather_routed: Any = None,
    ) -> Any:
        if (
            not is_fused_latent_moe_up_enabled()
            or scatter is not None
            or gather_routed is not None
            or torch is None
        ):
            return orig_forward(
                self,
                ffn_input,
                router_input,
                down_proj_input,
                scatter=scatter,
                gather_routed=gather_routed,
            )

        moe_id = getattr(self, "_nemochonk_latent_moe_id", None)
        if moe_id is None:
            moe_id = register_latent_moe_layer(self)
            self._nemochonk_latent_moe_id = moe_id

        router_logits, _ = self.gate(router_input)
        routed_input, _ = self.routed_expert_down_proj(down_proj_input)
        routed_output = self.experts(routed_input, router_logits)

        ar_fn = resolved_ar_fn
        out_dim = int(
            getattr(
                self,
                "hidden_size",
                getattr(
                    self.routed_expert_up_proj,
                    "output_size",
                    getattr(self.routed_expert_up_proj, "_bf12_orig_shape", (5632, 0))[0],
                ),
            )
        )
        vllm_ops_ns = getattr(torch.ops, "vllm", None)
        has_vllm_ops = vllm_ops_ns is not None and hasattr(
            vllm_ops_ns, "nemochonk_fused_latent_moe_up"
        )

        overlap_active = (
            bool(getattr(self, "_overlap_shared_experts", False))
            and isinstance(ffn_input, torch.Tensor)
            and overlap_reg is not None
            and id(self) in overlap_reg
            and vllm_ops_ns is not None
            and hasattr(vllm_ops_ns, "ml5_shared_experts_fork")
        )

        def _issue_post_join_prefetch_if_any() -> None:
            post_join_plan = getattr(self, "_nemochonk_l2pf_post_join_plan", None)
            if (
                post_join_plan is not None
                and isinstance(routed_output, torch.Tensor)
                and routed_output.is_cuda
            ):
                from .l2_prefetch import L2Prefetcher

                self._nemochonk_l2pf_post_join_issued = True
                num_toks = int(routed_output.reshape(-1, routed_output.shape[-1]).shape[0])
                L2Prefetcher.get(routed_output.device).issue(post_join_plan, num_toks)

        # Wave-9 Track 9B (`VLLM_NEMOCHONK_MOE_DOORBELL_FIRST=1`):
        # - Regime 1 (`1 <= M <= 682`, `nbytes <= 2 MiB`, `SparknetDirectHandle` available):
        #   single-stream `S_main` execution (`doorbell_begin` -> `shared_experts` on 48/48 SMs
        #   -> `doorbell_end` -> `nemochonk_fused_latent_moe_up` -> `NEXT` `l2_prefetch`),
        #   eliminating `side_s`, `fork_ev`, and `done_ev` (`-148` event nodes/step)!
        # - Regime 2 (`M > 682` eager prefill): high-priority `S_roce` (`priority=-1`) PyNCCL
        #   doorbell overlap while `shared_experts` runs on `S_main`.
        if (
            bool(getattr(self, "_overlap_shared_experts", False))
            and bool(getattr(self, "up_sharded", False))
            and isinstance(ffn_input, torch.Tensor)
            and isinstance(routed_output, torch.Tensor)
            and not bool(
                getattr(getattr(self.shared_experts, "w2", None), "reduce_results", False)
            )
        ):
            if is_moe_doorbell_first_enabled():
                if can_use_sparknet_direct_doorbell():
                    tok = roce_doorbell_begin_op(routed_output)
                    if has_vllm_ops and hasattr(vllm_ops_ns, "nemochonk_moe_shared_experts"):
                        shared_output = vllm_ops_ns.nemochonk_moe_shared_experts(
                            ffn_input, tok, int(moe_id), out_dim
                        )
                    elif _sn_moe_shared_experts_op is not None:
                        shared_output = (
                            torch.ops.spark_nemochonk.nemochonk_moe_shared_experts(
                                ffn_input, tok, int(moe_id), out_dim
                            )
                        )
                    else:
                        shared_output = self.shared_experts(ffn_input)
                    routed_output = roce_doorbell_end_op(
                        routed_output, shared_output, tok
                    )
                    if has_vllm_ops:
                        combined = vllm_ops_ns.nemochonk_fused_latent_moe_up(
                            routed_output, shared_output, int(moe_id), out_dim
                        )
                    elif _sn_fused_latent_moe_up_op is not None:
                        combined = (
                            torch.ops.spark_nemochonk.nemochonk_fused_latent_moe_up(
                                routed_output, shared_output, int(moe_id), out_dim
                            )
                        )
                    else:
                        combined = apply_registered_fused_latent_moe_up(
                            int(moe_id), routed_output, shared_output=shared_output
                        )
                    _issue_post_join_prefetch_if_any()
                    if getattr(self, "reduce_combined", False):
                        combined = ar_fn(combined)
                    return None, combined

                if (
                    routed_output.is_cuda
                    and torch.cuda.is_available()
                    and not torch.cuda.is_current_stream_capturing()
                    and (routed_output.numel() * routed_output.element_size()) > (2 << 20)
                ):
                    routed_output, shared_output = run_high_priority_roce_overlap(
                        routed_output, ffn_input, self.shared_experts, ar_fn
                    )
                    if has_vllm_ops:
                        combined = torch.ops.vllm.nemochonk_fused_latent_moe_up(
                            routed_output, shared_output, int(moe_id), out_dim
                        )
                    else:
                        combined = apply_registered_fused_latent_moe_up(
                            int(moe_id), routed_output, shared_output=shared_output
                        )
                    _issue_post_join_prefetch_if_any()
                    if getattr(self, "reduce_combined", False):
                        combined = ar_fn(combined)
                    return None, combined

        if overlap_active:
            overlap_reg[id(self)][2].record(torch.cuda.current_stream(ffn_input.device))
            routed_output = ar_fn(routed_output)
            tok = torch.ops.vllm.ml5_shared_experts_fork(
                ffn_input, routed_output, id(self)
            )
            shared_output = torch.ops.vllm.ml5_shared_experts_join(
                tok, ffn_input, routed_output, id(self), out_dim
            )
            if has_vllm_ops:
                combined = torch.ops.vllm.nemochonk_fused_latent_moe_up(
                    routed_output, shared_output, int(moe_id), out_dim
                )
            else:
                combined = apply_registered_fused_latent_moe_up(
                    int(moe_id), routed_output, shared_output=shared_output
                )
            _issue_post_join_prefetch_if_any()
            if getattr(self, "reduce_combined", False):
                combined = ar_fn(combined)
            return None, combined

        if bool(getattr(self, "_overlap_shared_experts", False)):
            routed_output = ar_fn(routed_output)

        if bool(getattr(self, "up_sharded", False)):
            shared_output = self.shared_experts(ffn_input)
            if has_vllm_ops:
                combined = torch.ops.vllm.nemochonk_fused_latent_moe_up(
                    routed_output, shared_output, int(moe_id), out_dim
                )
            else:
                combined = apply_registered_fused_latent_moe_up(
                    int(moe_id), routed_output, shared_output=shared_output
                )
            _issue_post_join_prefetch_if_any()
            if getattr(self, "reduce_combined", False):
                combined = ar_fn(combined)
            return None, combined

        if has_vllm_ops:
            routed_up = torch.ops.vllm.nemochonk_fused_latent_moe_up_nores(
                routed_output, int(moe_id), out_dim
            )
        else:
            routed_up = apply_registered_fused_latent_moe_up(
                int(moe_id), routed_output, shared_output=None
            )
        shared_output = self.shared_experts(ffn_input)
        _issue_post_join_prefetch_if_any()
        return routed_up, shared_output

    wrapped_latent_moe_forward._spark_nemochonk_fused_latent_up_wrapped = True  # type: ignore[attr-defined]
    wrapped_latent_moe_forward._spark_nemochonk_orig = orig_forward  # type: ignore[attr-defined]
    return wrapped_latent_moe_forward


def install_fused_latent_moe_up_hook(root: Any = None) -> bool:
    """Idempotently wrap `MistralLatentMoE.forward` for fused `RMSNorm + slice + BF12+CSR GEMV + residual_add`."""
    global _LATENT_MOE_CLS_HOOKED
    _ensure_latent_moe_custom_op_registered()
    hooked_any = False

    try:
        from vllm.models.mistral.mistral_large5.nvidia import moe as moe_mod

        cls = getattr(moe_mod, "MistralLatentMoE", None)
        if cls is not None and hasattr(cls, "forward"):
            orig_fwd = cls.forward
            if not getattr(orig_fwd, "_spark_nemochonk_fused_latent_up_wrapped", False):
                cls.forward = _make_latent_moe_forward_wrapper(
                    orig_fwd,
                    all_reduce_fn=getattr(moe_mod, "tensor_model_parallel_all_reduce", None),
                    overlap_reg=getattr(moe_mod, "_OVERLAP_SHARED_REG", None),
                    local_router_logits_fn=getattr(moe_mod, "local_router_logits", None),
                )
            _LATENT_MOE_CLS_HOOKED = True
            hooked_any = True
    except ImportError:
        pass

    if root is not None and hasattr(root, "named_modules"):
        for _, mod in root.named_modules():
            if (
                mod.__class__.__name__ == "MistralLatentMoE"
                or hasattr(mod, "routed_expert_up_proj")
                and hasattr(mod, "routed_expert_norm")
            ):
                register_latent_moe_layer(mod)
                cls_m = mod.__class__
                if hasattr(cls_m, "forward") and not getattr(
                    cls_m.forward, "_spark_nemochonk_fused_latent_up_wrapped", False
                ):
                    cls_m.forward = _make_latent_moe_forward_wrapper(cls_m.forward)
                hooked_any = True

    return hooked_any or _LATENT_MOE_CLS_HOOKED


# ---------------------------------------------------------------------------
# Wave 12A Target 3 (`ABI v6`): Fused `ClampedReLU2FeedForward.w1` +
# `mistral_clamped_relu2_f32` Epilogue (`M = 1..128`,
# `VLLM_NEMOCHONK_BF12_FUSED_CLAMPED_RELU2`, default `"1"`)
# ---------------------------------------------------------------------------


def register_clamped_relu2_w1_layer(w1_layer: Any) -> int:
    lid = id(w1_layer)
    _REGISTERED_CLAMPED_RELU2_W1[lid] = _weak_or_strong_ref(w1_layer)
    return lid


def apply_bf12_fused_clamped_relu2_w1(
    packed: Any,
    x_in: torch.Tensor,
    *,
    clamp_scale: float = 16.0,
    bias: torch.Tensor | None = None,
    lut_u32: tuple[int, int, int, int] | None = None,
    out: torch.Tensor | None = None,
    out_f32: torch.Tensor | None = None,
    l2_prefetched_bytes: int | None = None,
) -> torch.Tensor | None:
    """Execute 1-launch fused `w1 + clamped_relu2` (`M = 1..16` via `bf12ug_gemv_m1_16_v6`, `M = 17..128` via `bf12ug_tc_gemm_m17_128_v6`)."""
    global _LAST_AOT_GEMV_STREAM_L2_EVICT, _LAST_AOT_GEMV_L2_PREFETCHED_BYTES
    if not is_bf12_fused_clamped_relu2_enabled() or float(clamp_scale) <= 0.0:
        return None
    if torch is None or packed is None or not isinstance(x_in, torch.Tensor):
        return None
    if x_in.dtype != torch.bfloat16:
        return None
    if x_in.device != packed.packed_dense.device:
        raise RuntimeError(
            f"activation device {x_in.device} != weight device {packed.packed_dense.device}"
        )
    if load_bf12_unpack_gemm_lib() is None or _BF12UG_ABI_LOADED < 6:
        return None
    if bias is not None and bias.dtype != torch.bfloat16:
        return None

    cache = getattr(packed, "_aot_gemv_cache", None)
    if not isinstance(cache, BF12AotGemvCache):
        cache = ensure_bf12_aot_gemv_cache(packed, lut_u32=lut_u32)

    is_2d = x_in.ndim == 2
    orig_prefix = x_in.shape[:-1]
    flat = x_in if is_2d else x_in.reshape(-1, x_in.shape[-1])
    if not flat.is_contiguous():
        flat = flat.contiguous()
    m = int(flat.shape[0])
    if int(flat.shape[1]) != cache.k_cols:
        raise ValueError(f"activation K={flat.shape[1]} != BF12CSRWeight K={cache.k_cols}")
    if m < 1 or m > 128 or m > bf12_max_gemv_rows():
        return None

    use_gemv = (
        1 <= m <= 16
        and m <= bf12_aot_gemv_max_m()
        and is_bf12_aot_gemv_enabled()
        and _BF12UG_GEMV_V6_FN is not None
    )
    use_tc = (
        not use_gemv
        and bf12_tc_gemm_min_m() <= m <= min(128, bf12_max_gemv_rows())
        and is_bf12_tc_gemm_enabled()
        and _BF12UG_TC_GEMM_V6_FN is not None
    )
    if not (use_gemv or use_tc):
        return None

    if out is None:
        out = torch.empty((m, cache.n_rows), dtype=torch.bfloat16, device=flat.device)
    bias_contig = (
        (bias if bias.is_contiguous() else bias.contiguous())
        if isinstance(bias, torch.Tensor)
        else None
    )
    l2_bytes = (
        int(l2_prefetched_bytes)
        if l2_prefetched_bytes is not None
        else resolve_bf12_aot_gemv_l2_prefetched_bytes(cache)
    )
    _LAST_AOT_GEMV_L2_PREFETCHED_BYTES = l2_bytes
    _LAST_AOT_GEMV_STREAM_L2_EVICT = 1 if l2_bytes == 0 else 0
    stream_ptr = _stream_handle(flat.device)

    fn = _BF12UG_GEMV_V6_FN if use_gemv else _BF12UG_TC_GEMM_V6_FN
    fn_name = "bf12ug_gemv_m1_16_v6" if use_gemv else "bf12ug_tc_gemm_m17_128_v6"
    assert fn is not None
    err = int(
        fn(
            flat.data_ptr(),
            cache.k_cols,
            0,
            0,
            1e-5,
            cache.packed_dense_ptr,
            cache.csr_row_ptr_ptr,
            cache.csr_col_val_ptr,
            bias_contig.data_ptr() if bias_contig is not None else 0,
            0,
            out.data_ptr(),
            out_f32.data_ptr() if out_f32 is not None else 0,
            m,
            cache.n_rows,
            cache.k_cols,
            cache.nnz,
            cache.lut0,
            cache.lut1,
            cache.lut2,
            cache.lut3,
            l2_bytes,
            float(clamp_scale),
            None,
            stream_ptr,
        )
    )
    if err != 0:
        raise RuntimeError(f"{fn_name} (fused clamped_relu2) failed with code {err}")
    return out if is_2d else out.reshape(*orig_prefix, cache.n_rows)


def apply_registered_fused_clamped_relu2_w1(
    w1_id: int,
    hidden_states: torch.Tensor,
    clamp_scale: float,
) -> torch.Tensor:
    """Custom-op runtime dispatch for `ClampedReLU2FeedForward.w1` + `clamped_relu2` (`M = 1..128` fused, `M > 128` fallback)."""
    ref = _REGISTERED_CLAMPED_RELU2_W1.get(int(w1_id))
    w1 = ref() if ref is not None else None
    if w1 is None:
        raise RuntimeError(f"unregistered BF12 ClampedReLU2 w1 layer id {w1_id}")

    packed = getattr(w1, "_bf12_csr_weight", None)
    bias = (
        None
        if bool(getattr(w1, "skip_bias_add", False))
        else getattr(w1, "bias", None)
    )
    fused = (
        apply_bf12_fused_clamped_relu2_w1(
            packed,
            hidden_states,
            clamp_scale=float(clamp_scale),
            bias=bias,
            lut_u32=getattr(w1, "_bf12_lut_u32", None),
        )
        if packed is not None
        else None
    )
    if fused is not None:
        l2_plan = getattr(w1, "_nemochonk_l2pf_plan", None)
        if l2_plan is not None and hidden_states.is_cuda:
            from .l2_prefetch import L2Prefetcher

            num_toks = int(hidden_states.reshape(-1, hidden_states.shape[-1]).shape[0])
            L2Prefetcher.get(hidden_states.device).issue(l2_plan, num_toks)
        return fused

    # Clean fallback when called dynamically inside a compiled graph with `M > 128` or toggle off:
    res = w1(hidden_states)
    x = res[0] if isinstance(res, tuple) else res
    vllm_ns = getattr(torch.ops, "vllm", None)
    if vllm_ns is not None and hasattr(vllm_ns, "mistral_large5_clamped_relu2"):
        return vllm_ns.mistral_large5_clamped_relu2(x, float(clamp_scale))
    return _reference_clamped_relu2_torch(x, float(clamp_scale))


if torch is not None and hasattr(torch, "library") and hasattr(torch.library, "custom_op"):

    @torch.library.custom_op(
        "spark_nemochonk::nemochonk_bf12_clamped_relu2_w1", mutates_args=()
    )
    def _sn_bf12_clamped_relu2_w1_op(
        hidden_states: torch.Tensor,
        w1_id: int,
        clamp_scale: float,
        out_features: int,
    ) -> torch.Tensor:
        del out_features
        return apply_registered_fused_clamped_relu2_w1(
            int(w1_id), hidden_states, float(clamp_scale)
        )

    @_sn_bf12_clamped_relu2_w1_op.register_fake
    def _sn_bf12_clamped_relu2_w1_fake(
        hidden_states: torch.Tensor,
        w1_id: int,
        clamp_scale: float,
        out_features: int,
    ) -> torch.Tensor:
        del w1_id, clamp_scale
        return hidden_states.new_empty((*hidden_states.shape[:-1], int(out_features)))

else:  # pragma: no cover
    _sn_bf12_clamped_relu2_w1_op = None


def _ensure_clamped_relu2_w1_custom_op_registered() -> bool:
    global _CLAMPED_RELU2_W1_CUSTOM_OP_REGISTERED
    if _CLAMPED_RELU2_W1_CUSTOM_OP_REGISTERED:
        return True
    if torch is None:
        return False
    try:
        from vllm.utils.torch_utils import direct_register_custom_op
    except ImportError:
        _CLAMPED_RELU2_W1_CUSTOM_OP_REGISTERED = True
        return _sn_bf12_clamped_relu2_w1_op is not None

    def _vllm_relu2_w1_op(
        hidden_states: torch.Tensor,
        w1_id: int,
        clamp_scale: float,
        out_features: int,
    ) -> torch.Tensor:
        del out_features
        return apply_registered_fused_clamped_relu2_w1(
            int(w1_id), hidden_states, float(clamp_scale)
        )

    def _vllm_relu2_w1_fake(
        hidden_states: torch.Tensor,
        w1_id: int,
        clamp_scale: float,
        out_features: int,
    ) -> torch.Tensor:
        del w1_id, clamp_scale
        return hidden_states.new_empty((*hidden_states.shape[:-1], int(out_features)))

    if not hasattr(getattr(torch.ops, "vllm", None), "nemochonk_bf12_clamped_relu2_w1"):
        direct_register_custom_op(
            op_name="nemochonk_bf12_clamped_relu2_w1",
            op_func=_vllm_relu2_w1_op,
            fake_impl=_vllm_relu2_w1_fake,
        )
    _CLAMPED_RELU2_W1_CUSTOM_OP_REGISTERED = True
    return True


def _make_clamped_relu2_ffn_forward_wrapper(orig_forward: Any) -> Any:
    if getattr(orig_forward, "_spark_nemochonk_fused_clamped_relu2_w1_wrapped", False):
        return orig_forward

    _ensure_clamped_relu2_w1_custom_op_registered()
    orig_globals = getattr(orig_forward, "__globals__", {})
    call_rp_from_mod = orig_globals.get("call_row_parallel") if isinstance(orig_globals, dict) else None
    ar_from_mod = (
        orig_globals.get("tensor_model_parallel_all_reduce")
        if isinstance(orig_globals, dict)
        else None
    )

    def wrapped_clamped_relu2_ffn_forward(self: Any, hidden_states: Any) -> Any:
        if (
            torch is None
            or not is_bf12_fused_clamped_relu2_enabled()
            or not isinstance(hidden_states, torch.Tensor)
            or hidden_states.dtype != torch.bfloat16
        ):
            return orig_forward(self, hidden_states)

        w1 = getattr(self, "w1", None)
        w2 = getattr(self, "w2", None)
        packed = getattr(w1, "_bf12_csr_weight", None) if w1 is not None else None
        clamp_scale = float(getattr(self, "clamp_scale", 0.0) or 0.0)
        if packed is None or w2 is None or clamp_scale <= 0.0:
            return orig_forward(self, hidden_states)

        if _BF12UG_ABI_LOADED == 0:
            load_bf12_unpack_gemm_lib()
        if _BF12UG_ABI_LOADED < 6:
            return orig_forward(self, hidden_states)

        bias = None if bool(getattr(w1, "skip_bias_add", False)) else getattr(w1, "bias", None)
        if bias is not None and (not isinstance(bias, torch.Tensor) or bias.dtype != torch.bfloat16):
            return orig_forward(self, hidden_states)

        compiling = bool(hasattr(torch, "compiler") and torch.compiler.is_compiling())
        if not compiling:
            m = int(hidden_states.reshape(-1, hidden_states.shape[-1]).shape[0])
            if m < 1 or m > 128 or m > bf12_max_gemv_rows():
                return orig_forward(self, hidden_states)
            if m <= 16 and (m > bf12_aot_gemv_max_m() or not is_bf12_aot_gemv_enabled()):
                return orig_forward(self, hidden_states)
            if m >= 17 and (m < bf12_tc_gemm_min_m() or not is_bf12_tc_gemm_enabled()):
                return orig_forward(self, hidden_states)
            # If `w2` is `BF12ColSkipWeight` and `m <= bf12_w2_zeroskip_max_m()`, `orig_forward`
            # already fuses `clamped_relu2` into `w2` Stage-1 compaction without a separate activation launch:
            if getattr(w2, "_bf12_colskip_w2_id", None) is not None and m <= bf12_w2_zeroskip_max_m():
                return orig_forward(self, hidden_states)
        elif getattr(w2, "_bf12_colskip_w2_id", None) is not None:
            return orig_forward(self, hidden_states)

        w1_id = getattr(w1, "_nemochonk_clamped_relu2_w1_id", None)
        if w1_id is None:
            w1_id = register_clamped_relu2_w1_layer(w1)
            w1._nemochonk_clamped_relu2_w1_id = w1_id
        out_dim = int(packed.out_features)

        vllm_ns = getattr(torch.ops, "vllm", None)
        if vllm_ns is not None and hasattr(vllm_ns, "nemochonk_bf12_clamped_relu2_w1"):
            x = vllm_ns.nemochonk_bf12_clamped_relu2_w1(
                hidden_states, int(w1_id), clamp_scale, out_dim
            )
        elif _sn_bf12_clamped_relu2_w1_op is not None:
            x = torch.ops.spark_nemochonk.nemochonk_bf12_clamped_relu2_w1(
                hidden_states, int(w1_id), clamp_scale, out_dim
            )
        else:
            x = apply_registered_fused_clamped_relu2_w1(
                int(w1_id), hidden_states, clamp_scale
            )

        colskip_w2 = getattr(w2, "_bf12_colskip_weight", None)
        if isinstance(colskip_w2, BF12ColSkipWeight) and getattr(w2, "quant_method", None) is None:
            w2_bias = None if bool(getattr(w2, "skip_bias_add", False)) else getattr(w2, "bias", None)
            out = apply_bf12_colskip_w2(colskip_w2, x, fuse_relu2=False, bias=w2_bias)
            if bool(getattr(w2, "reduce_results", False)) and int(getattr(w2, "tp_size", 1) or 1) > 1:
                if callable(ar_from_mod):
                    out = ar_from_mod(out)
            return out

        if callable(call_rp_from_mod):
            res_w2 = call_rp_from_mod(w2, x)
        else:
            try:
                from vllm.models.mistral.mistral_large5.nvidia.sp_residual import (
                    call_row_parallel as _sp_call_rp,
                )

                res_w2 = _sp_call_rp(w2, x)
            except ImportError:
                res_w2 = w2(x)
        return res_w2[0] if isinstance(res_w2, tuple) else res_w2

    wrapped_clamped_relu2_ffn_forward._spark_nemochonk_fused_clamped_relu2_w1_wrapped = True  # type: ignore[attr-defined]
    wrapped_clamped_relu2_ffn_forward._spark_nemochonk_orig = orig_forward  # type: ignore[attr-defined]
    return wrapped_clamped_relu2_ffn_forward


def install_fused_clamped_relu2_w1_hook(root: Any = None) -> bool:
    """Idempotently wrap `ClampedReLU2FeedForward.forward` (dense trunk FFNs & `shared_experts`) for `M = 1..128` fused `w1 + clamped_relu2`."""
    global _CLAMPED_RELU2_FFN_CLS_HOOKED
    _ensure_clamped_relu2_w1_custom_op_registered()
    hooked_any = False

    try:
        from vllm.models.mistral.mistral_large5.nvidia import mlp as mlp_mod

        cls = getattr(mlp_mod, "ClampedReLU2FeedForward", None)
        if cls is not None and hasattr(cls, "forward"):
            orig_fwd = cls.forward
            if not getattr(orig_fwd, "_spark_nemochonk_fused_clamped_relu2_w1_wrapped", False):
                cls.forward = _make_clamped_relu2_ffn_forward_wrapper(orig_fwd)
            _CLAMPED_RELU2_FFN_CLS_HOOKED = True
            hooked_any = True
    except ImportError:
        pass

    if root is not None and hasattr(root, "named_modules"):
        for _, mod in root.named_modules():
            if mod.__class__.__name__ == "ClampedReLU2FeedForward" or (
                hasattr(mod, "w1") and hasattr(mod, "w2") and hasattr(mod, "clamp_scale")
            ):
                w1 = getattr(mod, "w1", None)
                if w1 is not None:
                    w1_id = register_clamped_relu2_w1_layer(w1)
                    w1._nemochonk_clamped_relu2_w1_id = w1_id
                cls_m = mod.__class__
                if hasattr(cls_m, "forward") and not getattr(
                    cls_m.forward, "_spark_nemochonk_fused_clamped_relu2_w1_wrapped", False
                ):
                    cls_m.forward = _make_clamped_relu2_ffn_forward_wrapper(cls_m.forward)
                hooked_any = True

    return hooked_any or _CLAMPED_RELU2_FFN_CLS_HOOKED


def install_bf12_trunk_hooks(root: Any, *, parent_for_lm_head: Any = None) -> int:
    """Attach `_BF12QuantMethodProxy`, SM121 DSA/Indexer/GDP/MoE-Router hooks, fused LatentMoE up-proj, fused ClampedReLU2 w1, MTP prologue/RoCE norm, and SM121 L2 prefetch windows under `root`."""
    from .fused_roce_wideresidual import install_mtp_fused_roce_norm_hook
    from .l2_prefetch import install_model_l2_prefetch_hooks
    from .moe_router import install_sm121_moe_router_hook
    from .sm121_dsa import install_sm121_dsa_hooks
    from .sm121_gdp import install_sm121_gdp_hook
    from .tp_padding import install_mtp_fused_prologue_hook

    install_sm121_dsa_hooks(root=root)
    install_sm121_gdp_hook(root=root)
    install_sm121_moe_router_hook(root=root)
    install_fused_latent_moe_up_hook(root=root)
    install_fused_clamped_relu2_w1_hook(root=root)
    install_model_l2_prefetch_hooks(root, parent_for_lm_head=parent_for_lm_head)
    if not is_bf12_trunk_enabled():
        install_mtp_fused_roce_norm_hook(root=root)
        install_mtp_fused_prologue_hook(root=root)
        return 0
    hooked = 0
    for name, mod in root.named_modules():
        if "vision_encoder" in name or "vision_language" in name or "patch_merger" in name:
            continue
        if _is_excluded_bf12_trunk_layer(name):
            continue
        qm = getattr(mod, "quant_method", None)
        if qm is None or isinstance(qm, _BF12QuantMethodProxy):
            continue
        if qm.__class__.__name__ != "UnquantizedLinearMethod":
            continue
        w = getattr(mod, "weight", None)
        if w is None or getattr(w, "ndim", 0) != 2:
            continue
        if torch is not None and isinstance(w, torch.Tensor) and w.dtype != torch.bfloat16:
            continue
        n_dim, k_dim = int(w.shape[0]), int(w.shape[1])
        eligible = is_eligible_bf12_shape(n_dim, k_dim) or (
            is_bf12_w2_zeroskip_enabled()
            and is_w2_colskip_layer_name(name)
            and is_eligible_bf12_colskip_shape(n_dim, k_dim)
        )
        if not eligible:
            continue
        mod.quant_method = _BF12QuantMethodProxy(qm, layer_name=name)  # type: ignore[attr-defined]
        if is_trunk_roce_exit_layer_name(name) and not bool(getattr(mod, "reduce_results", False)):
            tag_bf12_roce_exit_linear(mod, enabled=True)
        hooked += 1
    install_mtp_fused_roce_norm_hook(root=root)
    install_mtp_fused_prologue_hook(root=root)
    return hooked


def install_bf12_vision_hooks(root: Any) -> int:
    """Attach `_BF12QuantMethodProxy(allow_vision=True)` onto eligible 2-D Pixtral ViT / Merger / Adapter `LinearBase` layers."""
    if not (is_bf12_trunk_enabled() and is_bf12_vit_enabled()):
        return 0
    if root is None or not hasattr(root, "named_modules"):
        return 0
    hooked = 0
    for name, mod in root.named_modules():
        if not is_vision_bf12_layer_name(name):
            continue
        if _is_excluded_bf12_trunk_layer(name):
            continue
        qm = getattr(mod, "quant_method", None)
        if qm is None or isinstance(qm, _BF12QuantMethodProxy):
            continue
        if qm.__class__.__name__ != "UnquantizedLinearMethod":
            continue
        w = getattr(mod, "weight", None)
        if w is None or getattr(w, "ndim", 0) != 2:
            continue
        if torch is not None and isinstance(w, torch.Tensor) and w.dtype != torch.bfloat16:
            continue
        n_dim, k_dim = int(w.shape[0]), int(w.shape[1])
        if not is_eligible_bf12_vision_shape(n_dim, k_dim):
            continue
        mod.quant_method = _BF12QuantMethodProxy(  # type: ignore[attr-defined]
            qm, layer_name=name, allow_vision=True
        )
        hooked += 1
    return hooked


def pack_remaining_bf12_vision_nn_linears(root: Any) -> tuple[int, int]:
    """Pack any remaining unpacked 2-D BF16 vision linears (`patch_merger.merging_layer`, `vision_language_adapter.{w_in,w_out}`) after `load_weights`."""
    if not (is_bf12_trunk_enabled() and is_bf12_vit_enabled()):
        return 0, 0
    if root is None or not hasattr(root, "named_modules"):
        return 0, 0

    packed_now = 0
    saved_now = 0
    total_vision_packed = 0
    total_vision_saved = 0
    any_cuda = False

    for name, mod in root.named_modules():
        if not is_vision_bf12_layer_name(name):
            continue
        if _is_excluded_bf12_trunk_layer(name):
            continue
        if getattr(mod, "_bf12_csr_weight", None) is not None:
            orig_sh = getattr(mod, "_bf12_orig_shape", None)
            if orig_sh is not None:
                orig_nb = int(orig_sh[0]) * int(orig_sh[1]) * 2
                total_vision_packed += 1
                total_vision_saved += max(0, orig_nb - _packed_module_nbytes(mod))
            continue

        w = getattr(mod, "weight", None)
        if (
            torch is None
            or not isinstance(w, torch.Tensor)
            or w.dtype != torch.bfloat16
            or w.ndim != 2
        ):
            continue
        n_dim, k_dim = int(w.shape[0]), int(w.shape[1])
        if not is_eligible_bf12_vision_shape(n_dim, k_dim):
            continue
        orig_nbytes = int(w.numel() * w.element_size())
        was_cuda = bool(w.is_cuda)
        qm = getattr(mod, "quant_method", None)
        if (
            qm is not None
            and not isinstance(qm, _BF12QuantMethodProxy)
            and qm.__class__.__name__ == "UnquantizedLinearMethod"
        ):
            mod.quant_method = _BF12QuantMethodProxy(  # type: ignore[attr-defined]
                qm, layer_name=name, allow_vision=True
            )
        if pack_linear_layer_bf12_inplace(mod, layer_name=name, allow_vision=True):
            packed_nb = _packed_module_nbytes(mod)
            delta = max(0, orig_nbytes - packed_nb)
            packed_now += 1
            saved_now += delta
            total_vision_packed += 1
            total_vision_saved += delta
            any_cuda = any_cuda or was_cuda

    if any_cuda and torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()
    if total_vision_packed > 0:
        logger.info(
            "Spark NemoChonk BF12+CSR Pixtral ViT + Merger/Adapter: %d projections packed bit-exactly "
            "(%d post-load nn.Linear; reclaimed %.2f MiB unified RAM, 0 B extra scratch).",
            total_vision_packed,
            packed_now,
            total_vision_saved / (1024**2),
        )
    return packed_now, saved_now


__all__ = [
    "BF12AotGemvCache",
    "BF12ColSkipWeight",
    "BF12_LUT_SIZE",
    "BF12_OUTLIER_CODE",
    "CBf12Fp8KvWriteArgs",
    "CBf12RoceDoorbellArgs",
    "CBf12TailBf16Args",
    "apply_bf12_aot_gemv_m1_16",
    "apply_bf12_colskip_w2",
    "apply_bf12_fused_clamped_relu2_w1",
    "apply_bf12_fused_rmsnorm_slice_gemv_m1_16",
    "apply_bf12_fused_rmsnorm_slice_tc_m17_128",
    "apply_bf12_linear_if_packed",
    "apply_bf12_lm_head_logits",
    "apply_bf12_tc_gemm_m17_128",
    "apply_registered_clamped_relu2_w2",
    "apply_registered_fused_clamped_relu2_w1",
    "apply_registered_fused_latent_moe_up",
    "apply_registered_moe_shared_experts",
    "attach_bf12_fp8_kv_epilogue",
    "attach_bf12_tail_bf16_projection",
    "bf12_aot_gemv_max_m",
    "bf12_max_gemv_rows",
    "bf12_tc_gemm_min_m",
    "bf12_unpack_gemm_lib_path",
    "bf12_w2_zeroskip_max_m",
    "bf12ug_has_sm121_tma",
    "bf12ug_loaded_abi",
    "clear_bf12_l2_prefetched_registry",
    "consume_bf12_fp8_kv_written",
    "ensure_bf12_aot_gemv_cache",
    "fast_unpack_bf12_colskip_weight",
    "fast_unpack_bf12_csr_weight",
    "flush_pending_bf12_compiles",
    "get_bf12_tail_bf16_output",
    "install_bf12_trunk_hooks",
    "install_bf12_vision_hooks",
    "install_fused_clamped_relu2_w1_hook",
    "install_fused_latent_moe_up_hook",
    "is_bf12_aot_gemv_enabled",
    "is_bf12_aot_gemv_stream_l2_enabled",
    "is_bf12_fast_unpack_enabled",
    "is_bf12_fused_clamped_relu2_enabled",
    "is_bf12_tc_gemm_enabled",
    "is_bf12_trunk_enabled",
    "is_bf12_verify_enabled",
    "is_bf12_vit_enabled",
    "is_bf12_w2_zeroskip_enabled",
    "is_dsa_fused_fp8_kv_write_enabled",
    "is_eligible_bf12_colskip_shape",
    "is_eligible_bf12_shape",
    "is_eligible_bf12_vision_shape",
    "is_fused_latent_moe_up_enabled",
    "is_routed_expert_up_proj_layer_name",
    "is_sm121_gdp_fused_prep_enabled",
    "is_sm121_tma_bf12_tc_enabled",
    "is_trunk_roce_exit_layer_name",
    "is_vision_bf12_layer_name",
    "is_w2_colskip_layer_name",
    "last_bf12_aot_gemv_l2_prefetched_bytes",
    "last_bf12_aot_gemv_stream_l2_evict",
    "load_bf12_unpack_gemm_lib",
    "pack_bf12_colskip_weight",
    "pack_exp_lut_u32",
    "pack_linear_layer_bf12_inplace",
    "pack_model_bf12_trunk",
    "pack_remaining_bf12_vision_nn_linears",
    "register_bf12_l2_prefetched_ptr",
    "register_bf12_l2_prefetched_weight",
    "register_clamped_relu2_w1_layer",
    "register_colskip_w2_layer",
    "register_epilogue_linear",
    "register_latent_moe_layer",
    "register_roce_exit_linear",
    "reset_bf12_unpack_gemm_lib_cache",
    "resolve_bf12_aot_gemv_l2_prefetched_bytes",
    "resolve_bf12_aot_gemv_stream_l2_evict",
    "set_bf12_fp8_kv_runtime_context",
    "tag_bf12_roce_exit_linear",
    "try_fused_latent_moe_up",
    "unpack_bf12_any_weight",
    "unpack_bf12_colskip_weight_reference",
    "was_bf12_fp8_kv_written",
]
