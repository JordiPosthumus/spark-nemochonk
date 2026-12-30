# SPDX-License-Identifier: Apache-2.0
"""Multi-TP (`TP=1..8`, including `TP=3` `N=2560`) clamped-ReLU2 zero-skipping & shared-row MoE driver.

Attribution & Lineage:
- Uneven-TP water-filling shard placement, pre-trimmed MoE geometry, and zero-fork
  SM121 Candidate Process modeled on Christopher Owen's design in
  `christopherowen/spark-ds41f` (Apache-2.0).
- Hooks `vllm.model_executor.layers.fused_moe.b12x` and `b12x.moe` (`local-inference-lab/b12x`,
  Luke Alonso, Apache-2.0) to execute `csrc/zero_skip.cu` (`libzskip.so`):
  * `M <= VLLM_NEMOCHONK_ZERO_SKIP_ROWS` (default `16`): SIMT shared-row `w1` (`12 KiB`
    BF16x8 SMEM) + single-CTA `P_GRID=1` zero-atomic column-major `w2` zero-skipping
    (`~77%` zero columns skipped at `M=1`);
  * `M > 16` (`VLLM_NEMOCHONK_ZERO_SKIP_TC_FC2=1`, default `1`, when all expert
    UE8M0 scales lie in `2..252`): AoT SM121 `0-ULP` BF16 Tensor-Core grouped-MoE
    (`zs_moe_tc`, `BM=16/64` 2-stage `L2::evict_first` 1D TMA `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`
    with exact pigeonhole `max_tiles`) reading `w1` and column-major `W` + `S` directly
    once per expert tile across `M = 17..48` (`sampled_c8` `M=24`, `sampled_c16` `M=48`)
    and prefill with 32-col / 16-col zero-group skipping — eliminating `63.0 GiB/chunk`
    (`TP=1`) / `34.56 GiB/chunk` (`TP=3`) `zs_tile` re-tiling and freeing `+0.94..1.69 GiB/rank`
    of `tile_arena` UMA, with automatic `zs_tile` fallback if any scale `< 2` (or `> 252`) or
    `VLLM_NEMOCHONK_ZERO_SKIP_TC_FC2=0`.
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
        os.environ.get("VLLM_ML5_ZERO_SKIP_ROWS", "16"),
    )
    return int(raw)


def zero_skip_active_tile_max_rows() -> int:
    raw = os.environ.get("VLLM_NEMOCHONK_ZERO_SKIP_ACTIVE_TILE_MAX_ROWS", "256")
    return max(0, int(raw))


def is_zero_skip_tc_fc2_enabled() -> bool:
    return os.environ.get("VLLM_NEMOCHONK_ZERO_SKIP_TC_FC2", "1") == "1"


def is_sm121_tma_moe_tc_enabled() -> bool:
    raw = os.environ.get("VLLM_NEMOCHONK_SM121_TMA_MOE_TC")
    if raw is None or raw == "":
        raw = os.environ.get("VLLM_NEMOCHONK_SM121_TMA", "1")
    return raw.strip().lower() not in ("0", "false", "off", "no")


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
    p1_feat = 0
    if hasattr(lib, "zs_p1_feature_version"):
        lib.zs_p1_feature_version.restype, lib.zs_p1_feature_version.argtypes = num, []
        p1_feat = int(lib.zs_p1_feature_version())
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
    has_tc_moe = (
        abi >= 3
        and hasattr(lib, "zs_tc_meta_inter_bytes")
        and hasattr(lib, "zs_tc_route_out_bytes")
        and hasattr(lib, "zs_moe_tc")
    )
    has_sm121_tma = False
    if hasattr(lib, "zs_has_sm121_tma"):
        lib.zs_has_sm121_tma.restype, lib.zs_has_sm121_tma.argtypes = num, []
        has_sm121_tma = bool(int(lib.zs_has_sm121_tma()) != 0)
    if has_tc_moe:
        lib.zs_tc_meta_inter_bytes.restype, lib.zs_tc_meta_inter_bytes.argtypes = (
            ctypes.c_size_t,
            [num, num],
        )
        lib.zs_tc_route_out_bytes.restype, lib.zs_tc_route_out_bytes.argtypes = (
            ctypes.c_size_t,
            [num],
        )
        lib.zs_moe_tc.restype, lib.zs_moe_tc.argtypes = num, [
            ptr, num, ptr, ptr, ptr, ptr, ptr, ptr,
            ptr, ptr, ptr,
            num, num, num, num, num,
            ctypes.c_float, num, num, ptr,
        ]

    # w2 ptr -> (col-scales, n_inter, n_valid, tc_scale_ok)
    scales: dict[int, tuple[torch.Tensor, int, int, bool]] = {}
    converted: dict[int, bool] = {}
    twins: dict[int, Any] = {}
    prepared_by_key: dict[int, Any] = {}
    tiles_by_n: dict[int, torch.Tensor] = {}
    tile_arena: list[torch.Tensor] = []
    tc_ws: list[torch.Tensor] = []
    sums: list[torch.Tensor] = []
    slots: list[torch.Tensor] = []
    calls = [0]
    tc_calls = [0]
    dynamic_hooked = [False]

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

    def ensure_scratch_tile(experts: int, n: int, device: torch.device) -> torch.Tensor:
        size = int(lib.zs_bytes(experts, 0, n))
        if not tile_arena or int(tile_arena[0].numel()) < size:
            new_arena = torch.empty(size, dtype=torch.uint8, device=device)
            tile_arena[:] = [new_arena]
            for prev_n in list(tiles_by_n):
                prev_sz = int(lib.zs_bytes(experts, 0, prev_n))
                tiles_by_n[prev_n] = new_arena[:prev_sz]
            for prev_k, prev_prep in list(prepared_by_key.items()):
                if prev_k in twins and twins[prev_k] is not None:
                    _, prev_n, _, _ = scales[prev_k]
                    if prev_n in tiles_by_n:
                        twins[prev_k] = twin(prev_prep, prev_k, tiles_by_n[prev_n])
        scratch_tile = tiles_by_n.get(n)
        if scratch_tile is None:
            scratch_tile = tile_arena[0][:size]
            tiles_by_n[n] = scratch_tile
        return scratch_tile

    def ensure_tile_twin(key: int) -> Any:
        existing = twins.get(key)
        if existing is not None:
            return existing
        prep = prepared_by_key.get(key)
        if prep is None:
            return None
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "spark_nemochonk zero-skip: tile_arena fallback cannot allocate during CUDA capture"
            )
        _, n_inter, _, _ = scales[key]
        scratch_tile = ensure_scratch_tile(
            int(prep.num_experts), n_inter, prep.w2_fp4.device
        )
        t_obj = twin(prep, key, scratch_tile)
        need(
            t_obj.w2_fp4.data_ptr() == scratch_tile.data_ptr(),
            "prompt twin does not bind scratch tiles",
        )
        twins[key] = t_obj
        return t_obj

    def convert(prepared: Any) -> int:
        w2 = prepared.w2_fp4
        key = int(w2.data_ptr())
        if key in converted:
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
            converted[key] = False
            twins[key] = None
            return key
        with torch.inference_mode():
            need(
                w2.is_contiguous() and prepared.w2_blockscale.is_contiguous(),
                "weights are not contiguous",
            )
            sfb = prepared.w2_blockscale.view(torch.uint8)
            sf1 = prepared.w1_blockscale.view(torch.uint8)
            min_sf = min(int(sfb.min()), int(sf1.min()))
            max_sf = max(int(sfb.max()), int(sf1.max()))
            need(
                min_sf > 0 and max_sf < 255,
                "UE8M0 scale is 0 or 255 (padded scales must use 0x7F unit scale)",
            )
            # Every FP4 E2M1 value {0, +-0.5, +-1, +-1.5, +-2, +-3, +-4, +-6} * 2^(s - 127)
            # is strictly normal & 0-ULP exact in BF16 for all UE8M0 scales s in [2, 252].
            tc_scale_ok = bool(2 <= min_sf and max_sf <= 252)
            skip_tile_arena = bool(
                dynamic_hooked[0] and is_zero_skip_tc_fc2_enabled() and tc_scale_ok
            )
            if not sums:
                sum_elems = int(lib.zs_sum_floats(max_slots)) if has_v3_fastpath else (rows * k)
                sums.append(torch.zeros(sum_elems, dtype=torch.float32, device=w2.device))
                slots.append(torch.empty(lib.zs_slot_bytes(max_slots), dtype=torch.uint8, device=w2.device))
            work_tile = (
                torch.empty(size, dtype=torch.uint8, device=w2.device)
                if skip_tile_arena
                else ensure_scratch_tile(experts, n, w2.device)
            )
            own_bytes = int(lib.zs_bytes(experts, 1, n))
            own_raw = torch.empty(own_bytes + 16, dtype=torch.uint8, device=w2.device)
            own_mis = int(own_raw.data_ptr()) & 15
            own_off = (16 - own_mis) & 15
            own = own_raw[own_off : own_off + own_bytes]
            flat = w2.view(torch.uint8).reshape(-1)
            err = lib.zs_build(
                key,
                prepared.w2_blockscale.data_ptr(),
                work_tile.data_ptr(),
                own.data_ptr(),
                experts,
                n,
                stream(),
            )
            need(err == 0, f"zs_build failed: {err}")
            # Auto-detect active (non-zero-padded) 256-column blocks for this rank's water-filling shard:
            blk_nz = work_tile.view(experts, n // 256, 256 * 768).any(dim=(0, 2))
            nz_idx = torch.nonzero(blk_nz, as_tuple=False)
            n_valid = int((int(nz_idx[-1].item()) + 1) * 256) if nz_idx.numel() > 0 else 0
            before = flat[::4097].clone()
            flat.copy_(work_tile)
            err = lib.zs_tile(key, work_tile.data_ptr(), experts, n, stream())
            need(err == 0, f"zs_tile verification failed: {err}")
            need(
                torch.equal(work_tile[::4097], before),
                "rebuilt b12x tiles differ from original",
            )
        scales[key] = (own, n, n_valid, tc_scale_ok)
        prepared_by_key[key] = prepared
        converted[key] = True
        if skip_tile_arena:
            del work_tile
            twins[key] = None
        else:
            twins[key] = twin(prepared, key, work_tile)
            need(
                twins[key].w2_fp4.data_ptr() == work_tile.data_ptr(),
                "prompt twin does not bind scratch tiles",
            )
        return key

    orig_run_plan = getattr(vllm_b12x, "_run_b12x_moe_plan")

    def run_plan(*, hidden_states: torch.Tensor, prepared: Any, **kw: Any) -> Any:
        key = convert(prepared)
        if not converted.get(key, False):
            return orig_run_plan(hidden_states=hidden_states, prepared=prepared, **kw)
        m_rows = int(hidden_states.shape[0])
        small = m_rows <= rows
        _, n_inter, _, tc_scale_ok = scales[key]
        use_tc = (
            not small
            and dynamic_hooked[0]
            and is_zero_skip_tc_fc2_enabled()
            and tc_scale_ok
        )
        if not small and not use_tc:
            twin_prep = ensure_tile_twin(key)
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
            prepared = twin_prep
        before = calls[0]
        before_tc = tc_calls[0]
        res = orig_run_plan(hidden_states=hidden_states, prepared=prepared, **kw)
        if small:
            need(
                calls[0] != before,
                "b12x dispatch disagreed with zero-skip row threshold",
            )
        elif use_tc:
            need(
                calls[0] == before and tc_calls[0] != before_tc,
                "b12x dynamic dispatch missed zero-skip TC MoE hook",
            )
        else:
            need(
                calls[0] == before,
                "b12x dispatch disagreed with zero-skip row threshold",
            )
        return res

    setattr(vllm_b12x, "_run_b12x_moe_plan", run_plan)
    orig_load = vllm_b12x.B12xExperts.process_weights_after_loading

    def reload(self: Any, layer: Any) -> None:
        if getattr(self, "_prepared_experts", None) is not None:
            old_ptr = int(self._prepared_experts.w2_fp4.data_ptr())
            scales.pop(old_ptr, None)
            converted.pop(old_ptr, None)
            twins.pop(old_ptr, None)
            prepared_by_key.pop(old_ptr, None)
        orig_load(self, layer)
        new_ptr = int(self._prepared().w2_fp4.data_ptr())
        scales.pop(new_ptr, None)
        converted.pop(new_ptr, None)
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
            own, n_inter, n_valid, _ = entry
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

    def ensure_tc_workspace(need_bytes: int, device: torch.device) -> torch.Tensor:
        if not tc_ws or int(tc_ws[0].numel()) < need_bytes or tc_ws[0].device != device:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "spark_nemochonk zero-skip: TC workspace must be sized before CUDA capture"
                )
            raw_ws = torch.empty(need_bytes + 256, dtype=torch.uint8, device=device)
            mis = int(raw_ws.data_ptr()) & 255
            off = (256 - mis) & 255
            tc_ws[:] = [raw_ws[off : off + need_bytes]]
        return tc_ws[0]

    def wrap_dynamic(original: Any) -> Any:
        def launch_dynamic(**kw: Any) -> Any:
            w4a8_repacked = bool(kw.get("w4a8_repacked", True))
            down_t = (
                kw.get("down_rp")
                if (w4a8_repacked and "down_rp" in kw)
                else kw.get("down_fp4")
            )
            if not isinstance(down_t, torch.Tensor):
                return original(**kw)
            key = int(down_t.data_ptr())
            entry = scales.get(key)
            if entry is None:
                return original(**kw)

            own, n_inter, n_valid, tc_scale_ok = entry
            m = int(kw["m"])
            k = int(kw["k"])
            n = int(kw["n"])
            topk = int(kw["num_topk"])
            experts = int(kw["E"])
            routed_rows = int(kw.get("routed_rows", m * topk))
            w_pack = str(kw.get("w4a8_weight_pack", "standard")).lower()
            q_mode = str(kw.get("quant_mode", "w4a8_mx")).lower()
            supported = (
                tc_scale_ok
                and is_zero_skip_tc_fc2_enabled()
                and kw.get("activation") == "clamped_relu2"
                and q_mode == "w4a8_mx"
                and w_pack == "standard"
                and not bool(kw.get("raw_routes", False))
                and int(kw.get("split_phase_launch", 0)) == 0
                and not bool(kw.get("prequantized_input", False))
                and not bool(kw.get("csf_inline_scales", False))
                and not bool(kw.get("csf_inline_phase2", False))
                and not bool(kw.get("skip_zero_scatter", False))
                and not bool(kw.get("trellis_exact_hadamard", False))
                and kw.get("relu2_clamp_scale") is not None
                and k == 1536
                and n == n_inter
                and routed_rows == m * topk
                and 0 <= experts <= 512
            )
            if not supported:
                ensure_tile_twin(key)
                scratch_tile = tiles_by_n[n_inter]
                err = lib.zs_tile(
                    key, scratch_tile.data_ptr(), experts, n_inter, stream()
                )
                need(err == 0, f"zs_tile dynamic fallback failed: {err}")
                patched_kw = dict(kw)
                if "down_rp" in patched_kw and isinstance(patched_kw["down_rp"], torch.Tensor):
                    drp = patched_kw["down_rp"]
                    patched_kw["down_rp"] = scratch_tile.view(drp.dtype).reshape(drp.shape)
                if "down_fp4" in patched_kw and isinstance(patched_kw["down_fp4"], torch.Tensor):
                    dfp = patched_kw["down_fp4"]
                    if int(dfp.data_ptr()) == key:
                        patched_kw["down_fp4"] = scratch_tile.view(dfp.dtype).reshape(dfp.shape)
                tc_calls[0] += 1
                return original(**patched_kw)

            if m == 0 or routed_rows == 0:
                tc_calls[0] += 1
                return None

            a = kw["a"]
            flat_ids = kw["flat_ids"]
            flat_weights = kw["flat_weights"]
            scatter_output = kw["scatter_output"]
            w1_t = (
                kw["w13_rp"]
                if (w4a8_repacked and "w13_rp" in kw)
                else kw["w13_fp4"]
            )
            sf1_t = (
                kw["w13_sfb_rp"]
                if (w4a8_repacked and "w13_sfb_rp" in kw)
                else kw["w13_sf"]
            )
            det_out = bool(kw.get("deterministic_output", False))
            write_per_route = 1 if det_out else 0
            expected_out_rows = routed_rows if det_out else m
            need(
                a.dtype == torch.bfloat16
                and a.is_contiguous()
                and a.numel() >= m * k,
                "dynamic TC MoE input `a` must be contiguous BF16",
            )
            need(
                scatter_output.dtype == torch.bfloat16
                and scatter_output.is_contiguous()
                and scatter_output.numel() >= expected_out_rows * k,
                "dynamic TC MoE `scatter_output` must be contiguous BF16",
            )
            need(
                flat_ids.dtype in (torch.int32, torch.int64)
                and flat_ids.is_contiguous()
                and flat_ids.numel() >= routed_rows,
                "dynamic TC MoE `flat_ids` must be contiguous int32/int64",
            )
            need(
                flat_weights.dtype == torch.float32
                and flat_weights.is_contiguous()
                and flat_weights.numel() >= routed_rows,
                "dynamic TC MoE `flat_weights` must be contiguous FP32",
            )

            need_meta = int(lib.zs_tc_meta_inter_bytes(routed_rows, n))
            need_route = 0 if det_out else int(lib.zs_tc_route_out_bytes(routed_rows))
            mat_inter = kw.get("materialized_intermediate")
            mat_u8 = (
                mat_inter.view(torch.uint8).reshape(-1)
                if (
                    isinstance(mat_inter, torch.Tensor)
                    and mat_inter.is_contiguous()
                    and mat_inter.device == a.device
                    and int(mat_inter.data_ptr()) % 256 == 0
                )
                else None
            )
            mat_bytes = (int(mat_u8.numel()) // 256) * 256 if mat_u8 is not None else 0

            if mat_u8 is not None and mat_bytes >= need_meta + need_route:
                meta_ptr = int(mat_u8.data_ptr())
                route_ptr = (meta_ptr + need_meta) if need_route > 0 else 0
            elif mat_u8 is not None and need_route > 0 and mat_bytes >= need_route:
                ws_buf = ensure_tc_workspace(need_meta, a.device)
                meta_ptr = int(ws_buf.data_ptr())
                route_ptr = int(mat_u8.data_ptr())
            else:
                ws_buf = ensure_tc_workspace(need_meta + need_route, a.device)
                meta_ptr = int(ws_buf.data_ptr())
                route_ptr = (meta_ptr + need_meta) if need_route > 0 else 0

            wide = int(flat_ids.dtype != torch.int32)
            clamp_s = float(kw["relu2_clamp_scale"])
            bm_pref = int(os.environ.get("VLLM_NEMOCHONK_ZERO_SKIP_TC_BM", "0"))
            err = lib.zs_moe_tc(
                flat_ids.data_ptr(),
                wide,
                a.data_ptr(),
                w1_t.data_ptr(),
                sf1_t.data_ptr(),
                key,
                own.data_ptr(),
                flat_weights.data_ptr(),
                meta_ptr,
                route_ptr,
                scatter_output.data_ptr(),
                routed_rows,
                topk,
                experts,
                n,
                n_valid,
                clamp_s,
                write_per_route,
                bm_pref,
                stream(),
            )
            need(err == 0, f"zs_moe_tc failed: {err}")
            tc_calls[0] += 1
            return None

        return launch_dynamic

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
    seen_tiny: set[int] = set()
    seen_dyn: set[int] = set()
    seen_td: set[int] = set()
    seen_tune: set[int] = set()
    for mod_name, module in list(sys.modules.items()):
        if module is None:
            continue
        mid = id(module)
        if mod_name.endswith("moe._shared.kernels.tiny_decode") and mid not in seen_td:
            seen_td.add(mid)
            module.tiny_decode_max_tokens = raised_limit
        if (
            orig_clamped_default is not None
            and mod_name.endswith("moe.fused_moe._tuning")
            and hasattr(module, "_sm121_clamped_relu2_default_config")
            and mid not in seen_tune
        ):
            seen_tune.add(mid)
            module._sm121_clamped_relu2_default_config = keep_zero_skip_micro
        if mod_name.endswith("moe.fused_moe._impl"):
            if hasattr(module, "_launch_tiny_decode_flat") and mid not in seen_tiny:
                seen_tiny.add(mid)
                module._launch_tiny_decode_flat = wrap(module._launch_tiny_decode_flat)
                module._MICRO_MAX_TOKENS = rows
                done += 1
            if (
                has_tc_moe
                and hasattr(module, "_launch_dynamic_flat")
                and mid not in seen_dyn
            ):
                seen_dyn.add(mid)
                module._launch_dynamic_flat = wrap_dynamic(module._launch_dynamic_flat)
                dynamic_hooked[0] = True

    _INSTALLED = True
    logger.info(
        "Spark NemoChonk multi-TP zero-skip installed in %d b12x module(s) (up to %d rows, p1_v=%d, tc_fc2=%s, sm121_tma=%s).",
        done,
        rows,
        p1_feat,
        dynamic_hooked[0] and is_zero_skip_tc_fc2_enabled(),
        has_sm121_tma and is_sm121_tma_moe_tc_enabled(),
    )
    return True


__all__ = [
    "SUPPORTED_INTERMEDIATE_SHARDS",
    "is_sm121_tma_moe_tc_enabled",
    "is_zero_skip_tc_fc2_enabled",
    "maybe_install_multi_tp_zero_skip",
    "zero_skip_active_tile_max_rows",
    "zero_skip_lib_path",
    "zero_skip_max_rows",
]
