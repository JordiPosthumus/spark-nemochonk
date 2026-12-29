# SPDX-License-Identifier: Apache-2.0
"""Multi-TP (`TP=1..8`, including `TP=3` `N=2560`) clamped-ReLU2 zero-skipping & shared-row MoE driver.

Hooks `vllm.model_executor.layers.fused_moe.b12x` and `b12x.moe` to execute
`csrc/zero_skip.cu` (`libzskip.so`) on steps up to `VLLM_NEMOCHONK_ZERO_SKIP_ROWS`
(default `48`):
- Shares one `w1` read across rows in the step that routed to the same expert
  (exact BF16 activations * exact MXFP4 weights accumulated in FP32);
- Rewrites `w2` in place in column order and skips reading columns whose
  clamped-ReLU2 activation is exact `0.0` (~77% of real columns, plus 100% of
  uneven-TP padded columns on TP=3);
- Rebuilds `b12x` prompt tiles on the fly in one shared 1-layer scratch buffer
  for large prefill steps (`M > 48`).
"""

from __future__ import annotations

import copy as cp
import ctypes
import dataclasses
import logging
import os
import sys
from typing import TYPE_CHECKING, Any

try:
    import torch
except ImportError:  # pragma: no cover - controller hosts without PyTorch
    torch = None  # type: ignore[assignment]

if TYPE_CHECKING:
    import torch

logger = logging.getLogger(__name__)

SUPPORTED_INTERMEDIATE_SHARDS = frozenset(
    {7168, 3584, 2560, 2048, 1792, 1536, 1280, 1024, 768}
)
_INSTALLED = False


def zero_skip_max_rows() -> int:
    raw = os.environ.get(
        "VLLM_NEMOCHONK_ZERO_SKIP_ROWS",
        os.environ.get("VLLM_ML5_ZERO_SKIP_ROWS", "48"),
    )
    return int(raw)


def zero_skip_active_tile_max_rows() -> int:
    raw = os.environ.get("VLLM_NEMOCHONK_ZERO_SKIP_ACTIVE_TILE_MAX_ROWS", "256")
    return max(0, int(raw))


def zero_skip_lib_path() -> str:
    return os.environ.get(
        "VLLM_NEMOCHONK_ZERO_SKIP_LIB",
        os.environ.get("VLLM_ML5_ZERO_SKIP_LIB", "/opt/spark-nemochonk/libzskip.so"),
    )


def maybe_install_multi_tp_zero_skip() -> bool:
    """Idempotently install multi-TP zero-skipping into `B12xExperts` when `libzskip.so` is present."""
    global _INSTALLED
    if _INSTALLED:
        return True
    rows = zero_skip_max_rows()
    if rows <= 0:
        return False
    lib_path = zero_skip_lib_path()
    if not os.path.isfile(lib_path):
        logger.debug("libzskip.so not found at %s; skipping zero-skip install.", lib_path)
        return False

    try:
        import b12x.moe.fused_moe._impl  # noqa: F401
        import b12x.moe.fused_moe._tuning as moe_tuning
        from b12x.moe._shared.kernels import tiny_decode as td
        from vllm.model_executor.layers.fused_moe import b12x as vllm_b12x
    except ImportError:
        return False

    ptr, num = ctypes.c_void_p, ctypes.c_int
    lib = ctypes.CDLL(lib_path)
    abi = 2
    if hasattr(lib, "zs_abi_version"):
        lib.zs_abi_version.restype, lib.zs_abi_version.argtypes = num, []
        abi = int(lib.zs_abi_version())
        if abi not in (2, 3):
            raise RuntimeError(f"libzskip.so ABI mismatch in {lib_path}: expected 2 or 3, got {abi}")
    lib.zs_supported_n.restype, lib.zs_supported_n.argtypes = num, [num]
    lib.zs_bytes.restype, lib.zs_bytes.argtypes = ctypes.c_size_t, [num, num, num]
    lib.zs_slot_bytes.restype, lib.zs_slot_bytes.argtypes = ctypes.c_size_t, [num]
    lib.zs_build.restype, lib.zs_build.argtypes = num, [ptr, ptr, ptr, ptr, num, num, ptr]
    lib.zs_tile.restype, lib.zs_tile.argtypes = num, [ptr, ptr, num, num, ptr]
    has_tile_active = hasattr(lib, "zs_tile_active")
    if has_tile_active:
        lib.zs_tile_active.restype, lib.zs_tile_active.argtypes = num, [
            ptr, ptr, ptr, num, num, ptr, num, num, ptr,
        ]
    max_slots = min(2048, max(512, rows * 16))
    lib.zs_fc1.restype, lib.zs_fc1.argtypes = num, [ptr, num, ptr, ptr, ptr, ptr, ptr, num, num, num, num, num, ptr]
    lib.zs_fc2.restype, lib.zs_fc2.argtypes = num, [ptr, ptr, ptr, ptr, ptr, ptr, ptr, num, num, num, num, ctypes.c_float, ptr]
    lib.zs_run.restype, lib.zs_run.argtypes = num, [ptr, ptr, ptr, ptr, num, ptr, ptr, ptr, num, num, num, num, num, ctypes.c_float, ptr]
    has_v3_fastpath = (
        abi >= 3
        and hasattr(lib, "zs_sum_floats")
        and hasattr(lib, "zs_m1")
        and hasattr(lib, "zs_fc1_act")
        and hasattr(lib, "zs_fc2_preact")
    )
    if has_v3_fastpath:
        lib.zs_sum_floats.restype, lib.zs_sum_floats.argtypes = ctypes.c_size_t, [num]
        lib.zs_m1.restype, lib.zs_m1.argtypes = num, [
            ptr, num, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr,
            num, num, num, num, num, ctypes.c_float, ptr,
        ]
        lib.zs_fc1_act.restype, lib.zs_fc1_act.argtypes = num, [
            ptr, num, ptr, ptr, ptr, ptr, ptr, num, num, num, num, num, ctypes.c_float, ptr,
        ]
        lib.zs_fc2_preact.restype, lib.zs_fc2_preact.argtypes = num, [
            ptr, ptr, ptr, ptr, ptr, ptr, ptr, num, num, num, num, ctypes.c_float, ptr,
        ]

    scales: dict[int, tuple[torch.Tensor, int, int]] = {}  # w2 ptr -> (col-scales, n_inter, n_valid)
    twins: dict[int, Any] = {}
    prepared_by_key: dict[int, Any] = {}
    tiles_by_n: dict[int, torch.Tensor] = {}
    tile_arena: list[torch.Tensor] = []
    sums: list[torch.Tensor] = []
    slots: list[torch.Tensor] = []
    calls = [0]

    def need(ok: bool, what: str) -> None:
        if not ok:
            raise RuntimeError(f"spark_nemochonk zero-skip: {what}")

    def stream() -> int:
        return int(torch.cuda.current_stream().cuda_stream)

    def twin(obj: Any, old: int, new: torch.Tensor, depth: int = 0) -> Any:
        if isinstance(obj, torch.Tensor):
            return new.view(obj.dtype).reshape(obj.shape) if obj.data_ptr() == old else obj
        if depth > 5:
            return obj
        if isinstance(obj, (tuple, list)) and type(obj) in (tuple, list):
            items = [twin(v, old, new, depth + 1) for v in obj]
            return type(obj)(items) if any(a is not b for a, b in zip(items, obj)) else obj
        if isinstance(obj, dict):
            items = {k: twin(v, old, new, depth + 1) for k, v in obj.items()}
            return items if any(items[k] is not obj[k] for k in items) else obj
        if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
            changed = {}
            for f in dataclasses.fields(obj):
                val = getattr(obj, f.name)
                other = twin(val, old, new, depth + 1)
                if other is not val:
                    changed[f.name] = other
            if changed:
                obj = cp.copy(obj)
                for name, val in changed.items():
                    object.__setattr__(obj, name, val)
        return obj

    def convert(prepared: Any) -> int:
        w2 = prepared.w2_fp4
        key = int(w2.data_ptr())
        if key in twins:
            return key
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("spark_nemochonk zero-skip: experts must be converted before CUDA capture")
        experts, k, n = (
            int(getattr(prepared, attr))
            for attr in ("num_experts", "hidden_size", "intermediate_size")
        )
        size = int(lib.zs_bytes(experts, 0, n)) if lib.zs_supported_n(n) else 0
        if k != 1536 or size == 0 or w2.numel() * w2.element_size() != size:
            logger.info("zero-skip: left untouched for shape %d x %d x %d", experts, k, n)
            twins[key] = None
            return key
        with torch.inference_mode():
            need(
                w2.is_contiguous() and prepared.w2_blockscale.is_contiguous(),
                "weights are not contiguous",
            )
            sfb = prepared.w2_blockscale.view(torch.uint8)
            sf1 = prepared.w1_blockscale.view(torch.uint8)
            need(
                min(int(sfb.min()), int(sf1.min())) > 0
                and max(int(sfb.max()), int(sf1.max())) < 255,
                "UE8M0 scale is 0 or 255 (padded scales must use 0x7F unit scale)",
            )
            if not sums:
                sum_elems = int(lib.zs_sum_floats(max_slots)) if has_v3_fastpath else (rows * k)
                sums.append(torch.zeros(sum_elems, dtype=torch.float32, device=w2.device))
                slots.append(torch.empty(lib.zs_slot_bytes(max_slots), dtype=torch.uint8, device=w2.device))
            if not tile_arena or int(tile_arena[0].numel()) < size:
                new_arena = torch.empty(size, dtype=torch.uint8, device=w2.device)
                tile_arena[:] = [new_arena]
                for prev_n in list(tiles_by_n):
                    prev_sz = int(lib.zs_bytes(experts, 0, prev_n))
                    tiles_by_n[prev_n] = new_arena[:prev_sz]
                for prev_k, prev_prep in list(prepared_by_key.items()):
                    _, prev_n, _ = scales[prev_k]
                    twins[prev_k] = twin(prev_prep, prev_k, tiles_by_n[prev_n])
            scratch_tile = tiles_by_n.get(n)
            if scratch_tile is None:
                scratch_tile = tile_arena[0][:size]
                tiles_by_n[n] = scratch_tile
            own = torch.empty(lib.zs_bytes(experts, 1, n), dtype=torch.uint8, device=w2.device)
            flat = w2.view(torch.uint8).reshape(-1)
            err = lib.zs_build(
                key,
                prepared.w2_blockscale.data_ptr(),
                scratch_tile.data_ptr(),
                own.data_ptr(),
                experts,
                n,
                stream(),
            )
            need(err == 0, f"zs_build failed: {err}")
            # Auto-detect active (non-zero-padded) 256-column blocks for this rank's water-filling shard:
            blk_nz = scratch_tile.view(experts, n // 256, 256 * 768).any(dim=(0, 2))
            nz_idx = torch.nonzero(blk_nz, as_tuple=False)
            n_valid = int((int(nz_idx[-1].item()) + 1) * 256) if nz_idx.numel() > 0 else 0
            before = flat[::4097].clone()
            flat.copy_(scratch_tile)
            err = lib.zs_tile(key, scratch_tile.data_ptr(), experts, n, stream())
            need(err == 0, f"zs_tile verification failed: {err}")
            need(
                torch.equal(scratch_tile[::4097], before),
                "rebuilt b12x tiles differ from original",
            )
        scales[key] = (own, n, n_valid)
        prepared_by_key[key] = prepared
        twins[key] = twin(prepared, key, scratch_tile)
        need(
            twins[key].w2_fp4.data_ptr() == scratch_tile.data_ptr(),
            "prompt twin does not bind scratch tiles",
        )
        return key

    orig_run_plan = getattr(vllm_b12x, "_run_b12x_moe_plan")

    def run_plan(*, hidden_states: torch.Tensor, prepared: Any, **kw: Any) -> Any:
        key = convert(prepared)
        m_rows = int(hidden_states.shape[0])
        small = m_rows <= rows
        if twins[key] is not None and not small:
            _, n_inter, _ = scales[key]
            scratch_tile = tiles_by_n[n_inter]
            num_e = int(prepared.num_experts)
            topk_ids = kw.get("topk_ids")
            active_cap = zero_skip_active_tile_max_rows()
            if (
                has_tile_active
                and 0 < m_rows <= active_cap
                and num_e <= 512
                and slots
                and isinstance(topk_ids, torch.Tensor)
                and topk_ids.is_contiguous()
                and topk_ids.dtype in (torch.int32, torch.int64)
                and topk_ids.device == hidden_states.device
            ):
                live_ids = (
                    topk_ids[:m_rows]
                    if (topk_ids.ndim == 2 and int(topk_ids.shape[0]) > m_rows)
                    else topk_ids
                )
                err = lib.zs_tile_active(
                    key,
                    scratch_tile.data_ptr(),
                    live_ids.data_ptr(),
                    int(live_ids.dtype != torch.int32),
                    int(live_ids.numel()),
                    slots[0].data_ptr(),
                    num_e,
                    n_inter,
                    stream(),
                )
                need(err == 0, f"zs_tile_active failed: {err}")
            else:
                err = lib.zs_tile(
                    key, scratch_tile.data_ptr(), num_e, n_inter, stream()
                )
                need(err == 0, f"zs_tile failed: {err}")
            prepared = twins[key]
        before = calls[0]
        res = orig_run_plan(hidden_states=hidden_states, prepared=prepared, **kw)
        need(
            twins[key] is None or (calls[0] != before) == small,
            "b12x dispatch disagreed with zero-skip row threshold",
        )
        return res

    setattr(vllm_b12x, "_run_b12x_moe_plan", run_plan)
    orig_load = vllm_b12x.B12xExperts.process_weights_after_loading

    def reload(self: Any, layer: Any) -> None:
        if getattr(self, "_prepared_experts", None) is not None:
            old_ptr = int(self._prepared_experts.w2_fp4.data_ptr())
            scales.pop(old_ptr, None)
            twins.pop(old_ptr, None)
            prepared_by_key.pop(old_ptr, None)
        orig_load(self, layer)
        new_ptr = int(self._prepared().w2_fp4.data_ptr())
        scales.pop(new_ptr, None)
        twins.pop(new_ptr, None)
        prepared_by_key.pop(new_ptr, None)

    vllm_b12x.B12xExperts.process_weights_after_loading = reload

    def wrap(original: Any) -> Any:
        def launch(**kw: Any) -> Any:
            key = int(kw["w2_storage"].data_ptr())
            entry = scales.get(key)
            if entry is None:
                need(
                    all(key != int(t.data_ptr()) for t in tiles_by_n.values()),
                    "scratch tiles entered small-step decode path",
                )
                return original(**kw)
            own, n_inter, n_valid = entry
            m, k, n, topk, experts = (
                int(kw[x]) for x in ("m", "k", "n", "num_topk", "weight_E")
            )
            need(n == n_inter, f"runtime n={n} disagreed with packed n={n_inter}")
            if m == 0:
                calls[0] += 1
                return None
            a, ids, weights, out = (
                kw["a"],
                kw["launch_ids"],
                kw["flat_weights"],
                kw["scatter_output"].reshape(-1),
            )
            inter = kw["micro_intermediate"].view(torch.float32).reshape(-1)[: m * topk * n]
            need(inter.numel() == m * topk * n and m <= rows, "micro_intermediate too small")
            need(kw["scatter_output"].is_contiguous() and a.is_contiguous(), "non-contiguous I/O")
            need(
                kw["activation"] == "clamped_relu2" and kw.get("weight_pack", "standard") == "standard",
                "unexpected activation or weight_pack",
            )
            need(ids.dtype in (torch.int32, torch.int64), "unexpected expert id dtype")
            wide = int(ids.dtype != torch.int32)
            need(
                ids.is_contiguous() and weights.is_contiguous() and m * topk <= max_slots,
                f"expert ids non-contiguous or m * topk > {max_slots}",
            )
            clamp_s = float(kw["relu2_clamp_scale"])
            shared_w2_min_m = int(
                os.environ.get("VLLM_NEMOCHONK_ZERO_SKIP_SHARED_W2_MIN_M", "2")
            )
            st = stream()
            if has_v3_fastpath and m == 1 and m < shared_w2_min_m:
                err = lib.zs_m1(
                    ids.data_ptr(),
                    wide,
                    a.data_ptr(),
                    kw["w1_storage"].data_ptr(),
                    kw["w1_scale_storage"].data_ptr(),
                    inter.data_ptr(),
                    key,
                    own.data_ptr(),
                    weights.data_ptr(),
                    sums[0].data_ptr(),
                    out.data_ptr(),
                    m * topk,
                    topk,
                    experts,
                    n,
                    n_valid,
                    clamp_s,
                    st,
                )
            elif has_v3_fastpath and m >= shared_w2_min_m:
                err = lib.zs_fc1_act(
                    ids.data_ptr(),
                    wide,
                    slots[0].data_ptr(),
                    a.data_ptr(),
                    kw["w1_storage"].data_ptr(),
                    kw["w1_scale_storage"].data_ptr(),
                    inter.data_ptr(),
                    m * topk,
                    topk,
                    experts,
                    n,
                    n_valid,
                    clamp_s,
                    st,
                )
                need(err == 0, f"zs_fc1_act failed: {err}")
                err = lib.zs_fc2_preact(
                    slots[0].data_ptr(),
                    inter.data_ptr(),
                    key,
                    own.data_ptr(),
                    weights.data_ptr(),
                    sums[0].data_ptr(),
                    out.data_ptr(),
                    m * topk,
                    topk,
                    n,
                    n_valid,
                    clamp_s,
                    st,
                )
            else:
                err = lib.zs_fc1(
                    ids.data_ptr(),
                    wide,
                    slots[0].data_ptr(),
                    a.data_ptr(),
                    kw["w1_storage"].data_ptr(),
                    kw["w1_scale_storage"].data_ptr(),
                    inter.data_ptr(),
                    m * topk,
                    topk,
                    experts,
                    n,
                    n_valid,
                    st,
                )
                need(err == 0, f"zs_fc1 failed: {err}")
                if m >= shared_w2_min_m:
                    err = lib.zs_fc2(
                        slots[0].data_ptr(),
                        inter.data_ptr(),
                        key,
                        own.data_ptr(),
                        weights.data_ptr(),
                        sums[0].data_ptr(),
                        out.data_ptr(),
                        m * topk,
                        topk,
                        n,
                        n_valid,
                        clamp_s,
                        st,
                    )
                else:
                    err = lib.zs_run(
                        inter.data_ptr(),
                        key,
                        own.data_ptr(),
                        ids.data_ptr(),
                        wide,
                        weights.data_ptr(),
                        sums[0].data_ptr(),
                        out.data_ptr(),
                        m * topk,
                        topk,
                        experts,
                        n,
                        n_valid,
                        clamp_s,
                        st,
                    )
            need(err == 0, f"w2 zero-skip kernel failed: {err}")
            calls[0] += 1
            return None

        return launch

    orig_limit = td.tiny_decode_max_tokens
    orig_clamped_default = getattr(
        moe_tuning, "_sm121_clamped_relu2_default_config", None
    )

    def raised_limit(activation: Any, num_experts: Any = None, **kw: Any) -> Any:
        kw.setdefault("sparse_max_tokens", rows)
        return orig_limit(activation, num_experts, **kw)

    def keep_zero_skip_micro(query: Any, config: Any, device: Any) -> Any:
        if (
            getattr(config, "backend", None) == "micro"
            and int(getattr(query, "hidden_size", 0)) == 1536
            and 1 <= int(getattr(query, "num_tokens", 0)) <= rows
            and bool(lib.zs_supported_n(int(getattr(query, "intermediate_size", 0))))
        ):
            return config
        return orig_clamped_default(query, config, device)  # type: ignore[misc]

    done = 0
    for mod_name, module in list(sys.modules.items()):
        if mod_name.endswith("moe._shared.kernels.tiny_decode"):
            module.tiny_decode_max_tokens = raised_limit
        if (
            orig_clamped_default is not None
            and mod_name.endswith("moe.fused_moe._tuning")
            and hasattr(module, "_sm121_clamped_relu2_default_config")
        ):
            module._sm121_clamped_relu2_default_config = keep_zero_skip_micro
        if mod_name.endswith("moe.fused_moe._impl") and hasattr(
            module, "_launch_tiny_decode_flat"
        ):
            module._launch_tiny_decode_flat = wrap(module._launch_tiny_decode_flat)
            module._MICRO_MAX_TOKENS = rows
            done += 1

    _INSTALLED = True
    logger.info(
        "Spark NemoChonk multi-TP zero-skip installed in %d b12x module(s) (up to %d rows).",
        done,
        rows,
    )
    return True


__all__ = [
    "SUPPORTED_INTERMEDIATE_SHARDS",
    "maybe_install_multi_tp_zero_skip",
    "zero_skip_active_tile_max_rows",
    "zero_skip_lib_path",
    "zero_skip_max_rows",
]
