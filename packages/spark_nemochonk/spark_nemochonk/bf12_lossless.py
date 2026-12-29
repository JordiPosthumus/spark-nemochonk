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
- **AoT SM121 Zero-Split-K Warp-Specialized `BF12+CSR` Decode GEMV (`M = 1..16`, `ABI v3`):**
  8 warps (`256` threads) per CTA cover `8` rows (one half of a `16`-row `BF12` tile)
  with `1` warp (`32` lanes) per output row (`0` split-K SMEM reduction barriers),
  exact templated `M_CAP in {1, 2, 3, 4, 8, 16}` (`0` dummy-row padding on `M=1` draft
  or `M=3..4` MTP verify), `M_CAP x 1024` BF16 SMEM activation staging (`8x` fewer
  barriers, `3..6` CTAs/SM under 100% SMEM carveout), and `L2::evict_first` streaming
  on non-`l2_prefetch` weights (`__ldg` / `ld.global.nc` on `l2_prefetch` weights).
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
_L2_PREFETCHED_PTRS: set[int] = set()
_AOT_GEMV_CACHES_BY_PTR: dict[int, list[weakref.ReferenceType[Any]]] = {}
_LAST_AOT_GEMV_STREAM_L2_EVICT: int | None = None

_BF12UG_LIB: ctypes.CDLL | None = None
_BF12UG_LIB_PATH_LOADED: str | None = None
_BF12UG_GEMV_FN: Any = None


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
    return os.environ.get("VLLM_NEMOCHONK_BF12_W2_ZEROSKIP", "1") == "1"


def bf12_w2_zeroskip_max_m() -> int:
    return int(os.environ.get("VLLM_NEMOCHONK_BF12_W2_ZEROSKIP_MAX_M", "16"))


def bf12_unpack_gemm_lib_path() -> str:
    return os.environ.get(
        "VLLM_NEMOCHONK_BF12_UNPACK_LIB",
        "/opt/spark-nemochonk/libbf12_unpack_gemm.so",
    )


def load_bf12_unpack_gemm_lib() -> ctypes.CDLL | None:
    """Load `/opt/spark-nemochonk/libbf12_unpack_gemm.so` (`ABI v3`), returning None if absent."""
    global _BF12UG_LIB, _BF12UG_LIB_PATH_LOADED, _BF12UG_GEMV_FN
    path = bf12_unpack_gemm_lib_path()
    if _BF12UG_LIB_PATH_LOADED == path:
        return _BF12UG_LIB
    _BF12UG_LIB_PATH_LOADED = path
    _BF12UG_LIB = None
    _BF12UG_GEMV_FN = None
    if not path or not os.path.isfile(path):
        return None
    try:
        lib = ctypes.CDLL(path)
        vp = ctypes.c_void_p
        ci = ctypes.c_int
        u32 = ctypes.c_uint32
        cf = ctypes.c_float

        lib.bf12ug_abi_version.argtypes = []
        lib.bf12ug_abi_version.restype = ci
        if int(lib.bf12ug_abi_version()) != 3:
            logger.warning("[bf12_lossless] ABI mismatch in %s", path)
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

        _BF12UG_LIB = lib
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
    n: int, k: int, *, min_n: int = 256, min_k: int = 512
) -> bool:
    """Return True if a `(N, K)` BF16 linear meets BF12+CSR geometry and size floors."""
    return (
        n >= min_n
        and k >= min_k
        and n % 16 == 0
        and k % 128 == 0
        and k <= 65535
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


def is_w2_colskip_layer_name(layer_name: str) -> bool:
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
    """Pre-cached raw C integer pointers & metadata for zero-lookup `bf12ug_gemv_m1_16` dispatch."""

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
        self.packed_ref = packed_ref


def _sync_packed_l2_flag(packed: Any, prefetched: bool) -> None:
    if packed is None:
        return
    try:
        object.__setattr__(packed, "l2_prefetched_flag", bool(prefetched))
    except Exception:  # noqa: BLE001
        pass


def register_bf12_l2_prefetched_ptr(ptr: int, *, prefetched: bool = True) -> None:
    """Record a GPU weight pointer registered with `l2_prefetch` and update cached AoT flags."""
    p = int(ptr)
    if p <= 0:
        return
    if prefetched:
        _L2_PREFETCHED_PTRS.add(p)
    else:
        _L2_PREFETCHED_PTRS.discard(p)
    refs = _AOT_GEMV_CACHES_BY_PTR.get(p)
    if not refs:
        return
    alive: list[weakref.ReferenceType[Any]] = []
    for ref in refs:
        cache = ref()
        if cache is not None:
            cache.l2_prefetched_flag = bool(prefetched)
            packed = cache.packed_ref() if cache.packed_ref is not None else None
            _sync_packed_l2_flag(packed, bool(prefetched))
            alive.append(ref)
    if alive:
        _AOT_GEMV_CACHES_BY_PTR[p] = alive
    else:
        _AOT_GEMV_CACHES_BY_PTR.pop(p, None)


def register_bf12_l2_prefetched_weight(target: Any, *, prefetched: bool = True) -> None:
    """Mark a `LinearBase` module, `BF12CSRWeight`, or `packed_dense` tensor as `l2_prefetch`-managed."""
    if target is None:
        return
    packed = getattr(target, "_bf12_csr_weight", None)
    if packed is not None:
        target = packed
    dense = getattr(target, "packed_dense", None)
    if torch is not None and isinstance(dense, torch.Tensor):
        ensure_bf12_aot_gemv_cache(target)
        register_bf12_l2_prefetched_ptr(int(dense.data_ptr()), prefetched=prefetched)
        csr_cv = getattr(target, "csr_col_val", None)
        if isinstance(csr_cv, torch.Tensor) and csr_cv.numel() > 0:
            register_bf12_l2_prefetched_ptr(int(csr_cv.data_ptr()), prefetched=prefetched)
        return
    if torch is not None and isinstance(target, torch.Tensor) and target.numel() > 0:
        register_bf12_l2_prefetched_ptr(int(target.data_ptr()), prefetched=prefetched)


def clear_bf12_l2_prefetched_registry() -> None:
    """Clear all registered `l2_prefetch` pointers and reset cached `l2_prefetched_flag` slots."""
    ptrs = list(_L2_PREFETCHED_PTRS)
    _L2_PREFETCHED_PTRS.clear()
    for p in ptrs:
        register_bf12_l2_prefetched_ptr(p, prefetched=False)


def ensure_bf12_aot_gemv_cache(
    packed: Any,
    *,
    lut_u32: tuple[int, int, int, int] | None = None,
) -> BF12AotGemvCache:
    """Pre-cache raw C integer pointers & LUT words directly on `packed` (`0` runtime lookups)."""
    existing = getattr(packed, "_aot_gemv_cache", None)
    dense_ptr = int(packed.packed_dense.data_ptr())
    if isinstance(existing, BF12AotGemvCache) and existing.packed_dense_ptr == dense_ptr:
        return existing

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
        packed_ref=packed_ref,
    )
    _AOT_GEMV_CACHES_BY_PTR.setdefault(dense_ptr, []).append(weakref.ref(cache))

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
        object.__setattr__(packed, "_aot_gemv_cache", cache)
    except Exception:  # noqa: BLE001
        pass
    return cache


def resolve_bf12_aot_gemv_stream_l2_evict(packed_or_cache: Any) -> int:
    """Return `0` (`__ldg`) when `l2_prefetch`-registered or stream-L2 disabled, else `1` (`L2::evict_first`)."""
    cache = (
        packed_or_cache
        if isinstance(packed_or_cache, BF12AotGemvCache)
        else ensure_bf12_aot_gemv_cache(packed_or_cache)
    )
    if cache.l2_prefetched_flag or not is_bf12_aot_gemv_stream_l2_enabled():
        return 0
    return 1


def last_bf12_aot_gemv_stream_l2_evict() -> int | None:
    """Return the `stream_l2_evict` flag passed on the most recent `bf12ug_gemv_m1_16` call."""
    return _LAST_AOT_GEMV_STREAM_L2_EVICT


def apply_bf12_aot_gemv_m1_16(
    packed: Any,
    x_in: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    lut_u32: tuple[int, int, int, int] | None = None,
    out: torch.Tensor | None = None,
    out_f32: torch.Tensor | None = None,
    stream_l2_evict: int | None = None,
) -> torch.Tensor | None:
    """Execute AoT SM121 zero-split-K warp-specialized `BF12+CSR` decode GEMV (`M = 1..16`, `ABI v3`)."""
    global _LAST_AOT_GEMV_STREAM_L2_EVICT
    if not is_bf12_aot_gemv_enabled():
        return None
    if load_bf12_unpack_gemm_lib() is None or _BF12UG_GEMV_FN is None:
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
        out = torch.empty((m, cache.n_rows), dtype=torch.bfloat16, device=flat.device)
    if m == 0:
        return out if x_in.ndim == 2 else out.reshape(*orig_prefix, cache.n_rows)

    bias_contig = (
        bias.contiguous()
        if isinstance(bias, torch.Tensor) and bias.dtype == torch.bfloat16
        else None
    )
    evict_flag = (
        int(stream_l2_evict)
        if stream_l2_evict is not None
        else (0 if (cache.l2_prefetched_flag or not is_bf12_aot_gemv_stream_l2_enabled()) else 1)
    )
    _LAST_AOT_GEMV_STREAM_L2_EVICT = evict_flag
    stream_ptr = (
        int(torch.cuda.current_stream(flat.device).cuda_stream)
        if flat.device.type == "cuda"
        else 0
    )
    err = int(
        _BF12UG_GEMV_FN(
            flat.data_ptr(),
            cache.packed_dense_ptr,
            cache.csr_row_ptr_ptr,
            cache.csr_col_val_ptr,
            bias_contig.data_ptr() if bias_contig is not None else 0,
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
            evict_flag,
            stream_ptr,
        )
    )
    if err != 0:
        raise RuntimeError(f"bf12ug_gemv_m1_16 failed with code {err}")
    if bias is not None and bias_contig is None:
        out = out + bias
    return out if x_in.ndim == 2 else out.reshape(*orig_prefix, cache.n_rows)


def apply_bf12_tc_gemm_m17_128(
    packed: Any,
    x_in: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    lut_u32: tuple[int, int, int, int] | None = None,
    out: torch.Tensor | None = None,
    out_f32: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Execute AoT SM121 `cp.async` SMEM-staged `BF12+CSR` Tensor-Core GEMM (`0-ULP`, `ABI v2`)."""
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
    flat = x_in.reshape(-1, x_in.shape[-1])
    if not flat.is_contiguous():
        flat = flat.contiguous()
    m = int(flat.shape[0])
    n = int(packed.out_features)
    k = int(packed.in_features)
    if int(flat.shape[1]) != k:
        raise ValueError(f"activation K={flat.shape[1]} != BF12CSRWeight K={k}")
    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=flat.device)
    if m == 0:
        return out.reshape(*orig_prefix, n)

    if lut_u32 is None:
        lut_u32 = getattr(packed, "lut_u32", None) or pack_exp_lut_u32(packed.exp_lut)
    bias_contig = (
        bias.contiguous()
        if isinstance(bias, torch.Tensor) and bias.dtype == torch.bfloat16
        else None
    )
    nnz = int(packed.csr_col_val.numel())
    err = int(
        lib.bf12ug_tc_gemm_m17_128(
            ctypes.c_void_p(flat.data_ptr()),
            ctypes.c_void_p(packed.packed_dense.data_ptr()),
            ctypes.c_void_p(packed.csr_row_ptr.data_ptr()),
            ctypes.c_void_p(packed.csr_col_val.data_ptr() if nnz > 0 else 0),
            ctypes.c_void_p(bias_contig.data_ptr() if bias_contig is not None else 0),
            ctypes.c_void_p(out.data_ptr()),
            ctypes.c_void_p(out_f32.data_ptr() if out_f32 is not None else 0),
            m,
            n,
            k,
            nnz,
            int(lut_u32[0]) & 0xFFFFFFFF,
            int(lut_u32[1]) & 0xFFFFFFFF,
            int(lut_u32[2]) & 0xFFFFFFFF,
            int(lut_u32[3]) & 0xFFFFFFFF,
            ctypes.c_void_p(_stream_handle(flat.device)),
        )
    )
    if err != 0:
        raise RuntimeError(f"bf12ug_tc_gemm_m17_128 failed with code {err}")
    if bias is not None and bias_contig is None:
        out = out + bias
    return out.reshape(*orig_prefix, n)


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
    capturing = bool(x_in.is_cuda and torch.cuda.is_current_stream_capturing())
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


def pack_linear_layer_bf12_inplace(
    layer: torch.nn.Module, *, layer_name: str = ""
) -> bool:
    """Pack an unquantized BF16 `LinearBase` weight in place to `BF12CSRWeight` or `BF12ColSkipWeight`."""
    if not is_bf12_trunk_enabled():
        return False
    if (
        getattr(layer, "_bf12_csr_weight", None) is not None
        or getattr(layer, "_bf12_colskip_weight", None) is not None
    ):
        return True
    # Skip vision tower & router gates / tiny decay-beta projections.
    if "vision_encoder" in layer_name or "vision_language" in layer_name or "patch_merger" in layer_name:
        return False
    if layer_name.endswith(("w_decay_beta", "conv1d", "gate")):
        return False

    weight = getattr(layer, "weight", None)
    if not isinstance(weight, torch.Tensor) or weight.dtype != torch.bfloat16:
        return False
    if not weight.is_cuda or weight.ndim != 2:
        return False

    n, k = int(weight.shape[0]), int(weight.shape[1])

    # Target 2: `ClampedReLU2FeedForward.w2` (`shared_experts.w2` & `mlp.w2`) per-column zero-skip layout.
    if (
        is_bf12_w2_zeroskip_enabled()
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

    if not is_eligible_bf12_shape(n, k):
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
    # (flushed before profile_run) only for M-ranges not covered by AoT `libbf12_unpack_gemm.so`.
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

    # Release the original 16-bit storage in place so unified memory reclaims the 25% savings.
    del w_contig
    weight.data = torch.empty((0,), dtype=torch.bfloat16, device=weight.device)
    return True


def apply_bf12_linear_if_packed(
    layer: torch.nn.Module,
    x: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Execute `x @ W^T (+ bias)` if `layer` holds `BF12CSRWeight` or `BF12ColSkipWeight`."""
    global _LAST_AOT_GEMV_STREAM_L2_EVICT
    colskip: Any = getattr(layer, "_bf12_colskip_weight", None)
    if isinstance(colskip, BF12ColSkipWeight):
        if x.dtype != torch.bfloat16 or not x.is_cuda:
            raise RuntimeError(
                f"BF12ColSkipWeight linear expects CUDA bfloat16 activations, got {x.dtype} on {x.device}"
            )
        return apply_bf12_colskip_w2(colskip, x, fuse_relu2=False, bias=bias)

    packed: Any = getattr(layer, "_bf12_csr_weight", None)
    if packed is None:
        return None
    if x.dtype != torch.bfloat16 or not x.is_cuda:
        raise RuntimeError(
            f"BF12+CSR linear expects CUDA bfloat16 activations, got {x.dtype} on {x.device}"
        )

    is_2d = x.ndim == 2
    orig_prefix = x.shape[:-1]
    flat = x if is_2d else x.reshape(-1, x.shape[-1])
    if not flat.is_contiguous():
        flat = flat.contiguous()
    m = int(flat.shape[0])

    # Ultra-low-overhead hot decode fast path (`1 <= M <= 16`): single direct ctypes call
    # using pre-cached raw C integer pointers on `BF12AotGemvCache` (`0` dict/tuple lookups).
    if 1 <= m <= 16 and m <= bf12_aot_gemv_max_m() and is_bf12_aot_gemv_enabled():
        gemv_fn = _BF12UG_GEMV_FN
        if gemv_fn is None and load_bf12_unpack_gemm_lib() is not None:
            gemv_fn = _BF12UG_GEMV_FN
        if gemv_fn is not None:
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
            evict_flag = (
                0
                if (cache.l2_prefetched_flag or not is_bf12_aot_gemv_stream_l2_enabled())
                else 1
            )
            _LAST_AOT_GEMV_STREAM_L2_EVICT = evict_flag
            stream_ptr = (
                int(torch.cuda.current_stream(flat.device).cuda_stream)
                if flat.device.type == "cuda"
                else 0
            )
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
            if bias is not None and bias_contig is None:
                out = out + bias
            return out if is_2d else out.reshape(*orig_prefix, cache.n_rows)

    n = int(packed.out_features)
    k = int(packed.in_features)
    if m == 0:
        return torch.empty((*orig_prefix, n), dtype=torch.bfloat16, device=x.device)

    if _PENDING_BF12_SPECS and not torch.cuda.is_current_stream_capturing():
        flush_pending_bf12_compiles()

    max_m = bf12_max_gemv_rows()
    if bf12_tc_gemm_min_m() <= m <= max_m:
        lut_u32 = getattr(layer, "_bf12_lut_u32", None)
        tc_out = apply_bf12_tc_gemm_m17_128(
            packed, flat, bias=bias, lut_u32=lut_u32
        )
        if tc_out is not None:
            return tc_out.reshape(*orig_prefix, n)

    from b12x.gemm import bf12_csr_gemv as bf12

    if m <= max_m or torch.cuda.is_current_stream_capturing():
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

    def __init__(self, inner: Any, layer_name: str) -> None:
        self._inner = inner
        self._layer_name = layer_name

    def __getattr__(self, item: str) -> Any:
        return getattr(self._inner, item)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if hasattr(self._inner, "process_weights_after_loading"):
            self._inner.process_weights_after_loading(layer)
        pack_linear_layer_bf12_inplace(layer, layer_name=self._layer_name)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bf12_out = apply_bf12_linear_if_packed(layer, x, bias=bias)
        out = bf12_out if bf12_out is not None else self._inner.apply(layer, x, bias=bias)
        l2_plan = getattr(layer, "_nemochonk_l2pf_plan", None)
        if l2_plan is not None and x.is_cuda:
            from .l2_prefetch import L2Prefetcher

            num_toks = int(x.reshape(-1, x.shape[-1]).shape[0])
            L2Prefetcher.get(x.device).issue(l2_plan, num_toks)
        return out


def install_bf12_trunk_hooks(root: Any, *, parent_for_lm_head: Any = None) -> int:
    """Attach `_BF12QuantMethodProxy`, SM121 DSA/Indexer hooks, and SM121 L2 prefetch windows under `root`."""
    from .l2_prefetch import install_model_l2_prefetch_hooks
    from .sm121_dsa import install_sm121_dsa_hooks

    install_sm121_dsa_hooks(root=root)
    install_model_l2_prefetch_hooks(root, parent_for_lm_head=parent_for_lm_head)
    if not is_bf12_trunk_enabled():
        return 0
    hooked = 0
    for name, mod in root.named_modules():
        if "vision_encoder" in name or "vision_language" in name or "patch_merger" in name:
            continue
        if name in ("w_decay_beta", "conv1d", "gate") or name.endswith(
            (".w_decay_beta", ".conv1d", ".gate")
        ):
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
        hooked += 1
    return hooked


__all__ = [
    "BF12AotGemvCache",
    "BF12ColSkipWeight",
    "BF12_LUT_SIZE",
    "BF12_OUTLIER_CODE",
    "apply_bf12_aot_gemv_m1_16",
    "apply_bf12_colskip_w2",
    "apply_bf12_linear_if_packed",
    "apply_bf12_tc_gemm_m17_128",
    "apply_registered_clamped_relu2_w2",
    "bf12_aot_gemv_max_m",
    "bf12_max_gemv_rows",
    "bf12_tc_gemm_min_m",
    "bf12_unpack_gemm_lib_path",
    "bf12_w2_zeroskip_max_m",
    "clear_bf12_l2_prefetched_registry",
    "ensure_bf12_aot_gemv_cache",
    "fast_unpack_bf12_colskip_weight",
    "fast_unpack_bf12_csr_weight",
    "flush_pending_bf12_compiles",
    "install_bf12_trunk_hooks",
    "is_bf12_aot_gemv_enabled",
    "is_bf12_aot_gemv_stream_l2_enabled",
    "is_bf12_fast_unpack_enabled",
    "is_bf12_tc_gemm_enabled",
    "is_bf12_trunk_enabled",
    "is_bf12_verify_enabled",
    "is_bf12_w2_zeroskip_enabled",
    "is_eligible_bf12_colskip_shape",
    "is_eligible_bf12_shape",
    "is_w2_colskip_layer_name",
    "last_bf12_aot_gemv_stream_l2_evict",
    "load_bf12_unpack_gemm_lib",
    "pack_bf12_colskip_weight",
    "pack_exp_lut_u32",
    "pack_linear_layer_bf12_inplace",
    "pack_model_bf12_trunk",
    "register_bf12_l2_prefetched_ptr",
    "register_bf12_l2_prefetched_weight",
    "register_colskip_w2_layer",
    "resolve_bf12_aot_gemv_stream_l2_evict",
    "unpack_bf12_any_weight",
    "unpack_bf12_colskip_weight_reference",
]
