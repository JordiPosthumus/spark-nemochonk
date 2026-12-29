# SPDX-License-Identifier: Apache-2.0
"""Bit-exact lossless BF12+CSR packing for NemoChonk-Flash's BF16 trunk & LM head.

In `mistralai/NemoChonk-Flash-422B-A24B-Preview`, the 405.9B routed experts are
4-bit MXFP4 (83% of disk, 12% of single-user decode memory traffic), whereas the
~16.2B dense trunk + LM head parameters are 16-bit BF16 (10% of disk, **79%** of
single-user decode memory traffic).

Following Christopher Owen's lossless packed-BF16 design (`spark-ds41f` patch
`0028`) and `b12x.gemm.bf12_csr_gemv`, this module packs eligible unquantized BF16
`LinearBase` weights in place into 12-bit dense tiles (1 sign+mantissa byte +
4-bit exponent LUT code) plus a CSR list of exact out-of-window BF16 outliers:

- **100% Bit-Exact Lossless:** Every packed tensor is verified bitwise against
  the original BF16 tensor via `unpack_bf12_csr_weight` at load time; startup
  aborts if a single bit differs.
- **25% Lower Decode Bandwidth & ~2.2 GiB/Rank Lower RAM on TP=3:** Eliminates
  a second copy of the BF16 trunk by replacing `layer.weight` with an empty
  0-byte placeholder after packing.
- **Full cuBLAS Prefill Speed:** Small steps (`M <= VLLM_NEMOCHONK_BF12_MAX_M`,
  default `128`) run `bf12_csr_gemv` directly on Tensor Cores; large prompt
  chunks (`M > 128`) unpack one layer at a time into a single shared BF16
  scratch buffer on GPU and execute cuBLAS `F.linear`, adding zero per-layer
  memory overhead.

Controls:
- `VLLM_NEMOCHONK_BF12_TRUNK=1` (default `1` on SM12x): pack eligible BF16 trunk
  linears (`K >= 512`, `N >= 256`, `N % 16 == 0`, `K % 128 == 0`) in place.
- `VLLM_NEMOCHONK_BF12_MAX_M=128`: row threshold above which prefill unpacks into
  the shared BF16 scratch buffer and calls cuBLAS `F.linear`.
- `VLLM_NEMOCHONK_BF12_VERIFY=1` (default `1`): bitwise round-trip verification
  of every packed tensor at model load.
"""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING, Any

try:
    import torch
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - controller hosts without PyTorch
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

if TYPE_CHECKING:
    import torch

logger = logging.getLogger(__name__)

_SCRATCH_BUFFERS: dict[tuple[Any, Any], Any] = {}
_PENDING_BF12_SPECS: list[tuple[int, int, int, Any, Any, Any]] = []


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


def _get_unpack_scratch(
    device: torch.device, n: int, k: int
) -> torch.Tensor:
    key = (device, torch.bfloat16)
    needed = n * k
    buf = _SCRATCH_BUFFERS.get(key)
    if buf is None or buf.numel() < needed:
        buf = torch.empty(needed, dtype=torch.bfloat16, device=device)
        _SCRATCH_BUFFERS[key] = buf
    return buf[:needed].view(n, k)


def pack_linear_layer_bf12_inplace(
    layer: torch.nn.Module, *, layer_name: str = ""
) -> bool:
    """Pack an unquantized BF16 `LinearBase` weight in place to `BF12CSRWeight`."""
    if not is_bf12_trunk_enabled():
        return False
    if getattr(layer, "_bf12_csr_weight", None) is not None:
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

    if is_bf12_verify_enabled():
        unpacked = bf12.unpack_bf12_csr_weight(packed)
        if not torch.equal(unpacked.view(torch.int16), w_contig.view(torch.int16)):
            raise RuntimeError(
                f"BF12+CSR lossless verification failed on {layer_name or type(layer).__name__} "
                f"({n} x {k}): unpacked bits differed from checkpoint BF16!"
            )
        del unpacked

    # Defer M-bucket compilation into the parallel offline CompilePool batch
    # (flushed before profile_run) unless parallel compilation is disabled.
    defer_compile = os.environ.get("VLLM_NEMOCHONK_BF12_PARALLEL_COMPILE", "1") == "1"
    for m_cap in range(8, min(128, max(8, bf12_max_gemv_rows())) + 1, 8):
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

    # Ensure shared unpack scratch can hold at least this layer's (N, K) for M > max_m prefills.
    _get_unpack_scratch(w_contig.device, n, k)

    layer._bf12_csr_weight = packed  # type: ignore[attr-defined]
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
    """Execute `x @ W^T (+ bias)` if `layer` holds an in-place `BF12CSRWeight`."""
    packed: Any = getattr(layer, "_bf12_csr_weight", None)
    if packed is None:
        return None
    if x.dtype != torch.bfloat16 or not x.is_cuda:
        raise RuntimeError(
            f"BF12+CSR linear expects CUDA bfloat16 activations, got {x.dtype} on {x.device}"
        )

    orig_prefix = x.shape[:-1]
    flat = x.reshape(-1, x.shape[-1])
    if not flat.is_contiguous():
        flat = flat.contiguous()
    m = int(flat.shape[0])
    n = int(packed.out_features)
    k = int(packed.in_features)
    if m == 0:
        return torch.empty((*orig_prefix, n), dtype=torch.bfloat16, device=x.device)

    if _PENDING_BF12_SPECS and not torch.cuda.is_current_stream_capturing():
        flush_pending_bf12_compiles()

    from b12x.gemm import bf12_csr_gemv as bf12

    if m <= bf12_max_gemv_rows() or torch.cuda.is_current_stream_capturing():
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
    # shared 1-layer scratch buffer and run cuBLAS Tensor-Core BF16 GEMM.
    scratch = _get_unpack_scratch(x.device, n, k)
    unpacked = bf12.unpack_bf12_csr_weight(packed, out=scratch) if _supports_unpack_out(bf12) else _copy_unpacked(bf12, packed, scratch)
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
    if (
        scratch.is_cuda
        and not torch.cuda.is_current_stream_capturing()
        and (torch.cuda.memory_reserved(scratch.device) - torch.cuda.memory_allocated(scratch.device)) > (1536 << 20)
    ):
        torch.cuda.empty_cache()
    return scratch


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
            packed = mod._bf12_csr_weight
            packed_nbytes = int(
                packed.packed_dense.numel() * packed.packed_dense.element_size()
                + packed.csr_row_ptr.numel() * packed.csr_row_ptr.element_size()
                + packed.csr_col_val.numel() * packed.csr_col_val.element_size()
            )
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
    """Attach `_BF12QuantMethodProxy` and SM121 L2 prefetch windows under `root`."""
    from .l2_prefetch import install_model_l2_prefetch_hooks

    install_model_l2_prefetch_hooks(root, parent_for_lm_head=parent_for_lm_head)
    if not is_bf12_trunk_enabled():
        return 0
    hooked = 0
    for name, mod in root.named_modules():
        if "vision_encoder" in name or "vision_language" in name or "patch_merger" in name:
            continue
        if name.endswith(("w_decay_beta", "conv1d", "gate")):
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
        if not is_eligible_bf12_shape(int(w.shape[0]), int(w.shape[1])):
            continue
        mod.quant_method = _BF12QuantMethodProxy(qm, layer_name=name)  # type: ignore[attr-defined]
        hooked += 1
    return hooked


__all__ = [
    "apply_bf12_linear_if_packed",
    "bf12_max_gemv_rows",
    "flush_pending_bf12_compiles",
    "install_bf12_trunk_hooks",
    "is_bf12_trunk_enabled",
    "is_bf12_verify_enabled",
    "is_eligible_bf12_shape",
    "pack_linear_layer_bf12_inplace",
    "pack_model_bf12_trunk",
]
