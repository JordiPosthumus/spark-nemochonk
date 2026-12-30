# SPDX-License-Identifier: Apache-2.0
"""SM121 (GB10 24 MiB L2) paced bulk weight prefetcher for NemoChonk-Flash decode.

Adapted from Christopher Owen's `spark-ds41f` L2 prefetch design (Apache-2.0) for
Mistral 5 Flash / NemoChonk's 52-block hybrid GDP/DSA + Latent-Shortcut-MoE trunk:
- Uses AoT-compiled `/opt/spark-nemochonk/libl2_prefetch.so` (`cp.async.bulk.prefetch.L2`
  with `L2::evict_last`, `4` strided CTAs, `64 KiB` chunks, `128 KiB` burst + `200 ns`
  `%globaltimer` pacing, modeled on Christopher Owen's `spark-ds41f`
  `l2_prefetch_kernel.py` @ `489e71f58`) so `12–16 MiB` finishes in `~10–14 µs`
  inside the `13–18 µs` 1-hop `tp3-triangle` RoCE wire window with zero runtime JIT heap.
- Prefetches `_bf12_csr_weight.packed_dense` (which `b12x` reads with
  `ld.global.nc.L1::no_allocate.L2::evict_first`, automatically demoting consumed
  lines!) during the ~92 pure-idle RoCE `all_reduce` windows (`FFN` before
  `self_attn.o_proj` all-reduce; `NEXT` before block-exit `all_reduce`).
- 100% `0-ULP` bit-exact (hardware cache hints only) and CUDA-graph safe (guarded
  against `BreakableCUDAGraphCapture` piecewise breaks and joined at model exit).
"""

from __future__ import annotations

import ctypes
import logging
import os
from typing import Any

try:
    import torch
except ImportError:  # pragma: no cover - controller hosts without PyTorch
    torch = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

_CHUNK_BYTES = 65536
_SLICE_BYTES = 65536
_BURST_CHUNKS = 2
_PACE_NS = 200
_DEFAULT_CTAS = 4

Segment = tuple[str, int, int]  # (name, ptr, nbytes)


def is_l2_prefetch_enabled() -> bool:
    raw = os.environ.get("VLLM_NEMOCHONK_L2_PREFETCH")
    if raw is not None:
        return raw.strip() not in ("0", "false", "off", "no", "")
    if torch is None or not torch.cuda.is_available():
        return False
    return tuple(torch.cuda.get_device_capability()) >= (12, 0)


def l2_prefetch_max_tokens() -> int:
    return int(os.environ.get("VLLM_NEMOCHONK_L2_PREFETCH_MAX_TOKENS", "16"))


def l2_persist_reset_threshold_tokens() -> int:
    """Return prefill reset threshold (`max(l2_prefetch_max_tokens, l2_pin_streams_max_tokens)` = `48`)."""
    from .fused_roce_wideresidual import (
        is_l2_pin_streams_enabled,
        l2_pin_streams_max_tokens,
    )

    thr = l2_prefetch_max_tokens()
    if is_l2_pin_streams_enabled():
        thr = max(thr, l2_pin_streams_max_tokens())
    return thr


def l2_prefetch_num_ctas() -> int:
    raw = int(os.environ.get("VLLM_NEMOCHONK_L2_PREFETCH_CTAS", str(_DEFAULT_CTAS)))
    return max(1, min(48, raw))


def _budget_bytes(env_name: str, default_mb: float) -> int:
    raw = os.environ.get(env_name)
    val = default_mb if raw is None else float(raw)
    return max(0, int(val * 1_000_000))


def l2_prefetch_lib_path() -> str:
    return os.environ.get(
        "VLLM_NEMOCHONK_L2_PREFETCH_LIB", "/opt/spark-nemochonk/libl2_prefetch.so"
    )


_L2PF_LIB: ctypes.CDLL | None = None
_L2PF_LOADED = False


def load_l2pf_lib() -> ctypes.CDLL | None:
    global _L2PF_LIB, _L2PF_LOADED
    if _L2PF_LOADED:
        return _L2PF_LIB
    _L2PF_LOADED = True
    path = l2_prefetch_lib_path()
    if not os.path.isfile(path):
        return None
    try:
        lib = ctypes.CDLL(path)
        lib.l2pf_abi_version.argtypes = []
        lib.l2pf_abi_version.restype = ctypes.c_int
        if lib.l2pf_abi_version() != 2:
            logger.warning("[l2_prefetch] ABI mismatch in %s", path)
            return None
        lib.l2pf_launch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.l2pf_launch.restype = ctypes.c_int
        _L2PF_LIB = lib
        return lib
    except OSError as exc:
        logger.warning("[l2_prefetch] failed to load %s: %s", path, exc)
        return None


try:
    from vllm.compilation.breakable_cudagraph import (
        BreakableCUDAGraphCapture as _BreakableCUDAGraphCapture,
    )
except Exception:  # noqa: BLE001
    _BreakableCUDAGraphCapture = None  # type: ignore[assignment]

try:
    from vllm.compilation.monitor import (
        is_cudagraph_capturing_enabled as _is_cudagraph_capturing_enabled,
    )
except Exception:  # noqa: BLE001
    _is_cudagraph_capturing_enabled = None  # type: ignore[assignment]


def _prefetch_allowed() -> bool:
    """Allow side-stream prefetch in live runtime and regular FULL CUDA-graph capture."""
    if torch is None:
        return False
    if (
        _BreakableCUDAGraphCapture is not None
        and _BreakableCUDAGraphCapture.current() is not None
    ):
        return False
    if _is_cudagraph_capturing_enabled is not None:
        return (
            not _is_cudagraph_capturing_enabled()
            or torch.cuda.is_current_stream_capturing()
        )
    return True


def tensor_segment(name: str, tensor: Any, min_bytes: int = 16384) -> Segment | None:
    if torch is None or not isinstance(tensor, torch.Tensor) or not tensor.is_cuda:
        return None
    if tensor.numel() == 0:
        return None
    nbytes = int(tensor.numel() * tensor.element_size())
    ptr = int(tensor.data_ptr())
    if not tensor.is_contiguous():
        try:
            avail = int(tensor.untyped_storage().nbytes()) - int(
                tensor.storage_offset() * tensor.element_size()
            )
        except Exception:  # noqa: BLE001
            return None
        nbytes = min(nbytes, avail)
    nbytes &= ~15
    if nbytes < max(16, int(min_bytes)) or (ptr & 15) != 0:
        return None
    return (name, ptr, nbytes)


def extract_linear_segments(prefix: str, mod: Any) -> list[Segment]:
    """Extract GPU weight slabs from `BF12+CSR`, `CERT=2`, Humming draft, or BF16 linears."""
    if mod is None:
        return []
    out: list[Segment] = []
    seen: set[int] = set()

    def push(seg_name: str, t: Any) -> None:
        seg = tensor_segment(seg_name, t)
        if seg is not None and seg[1] not in seen:
            seen.add(seg[1])
            out.append(seg)

    cert2 = getattr(mod, "_cert2_packed_head", None)
    if cert2 is not None:
        push(f"{prefix}.cert2.q_w", getattr(cert2, "q_w", None))
        push(f"{prefix}.cert2.s_w", getattr(cert2, "s_w", None))
        return out

    colskip = getattr(mod, "_bf12_colskip_weight", None)
    if colskip is not None:
        push(f"{prefix}.bf12_colskip.sm_u8", getattr(colskip, "sm_u8", None))
        push(f"{prefix}.bf12_colskip.exp4_u8", getattr(colskip, "exp4_u8", None))
        push(f"{prefix}.bf12_colskip.csr_col_val", getattr(colskip, "csr_col_val", None))
        return out

    bf12 = getattr(mod, "_bf12_csr_weight", None)
    if bf12 is not None:
        push(f"{prefix}.bf12.packed_dense", getattr(bf12, "packed_dense", None))
        push(f"{prefix}.bf12.csr_col_val", getattr(bf12, "csr_col_val", None))
        return out

    draft_mod = getattr(mod, "_mtp_draft_lmhead", None)
    if draft_mod is not None:
        push(f"{prefix}.draft.weight", getattr(draft_mod, "weight", None))
        push(f"{prefix}.draft.weight_scale", getattr(draft_mod, "weight_scale", None))
        return out

    push(f"{prefix}.weight", getattr(mod, "weight", None))
    return out


def take_budget(segments: list[Segment], budget_bytes: int) -> list[Segment]:
    taken: list[Segment] = []
    used = 0
    for name, ptr, nbytes in segments:
        if used >= budget_bytes:
            break
        room = budget_bytes - used
        if nbytes <= room:
            taken.append((name, ptr, nbytes))
            used += nbytes
        else:
            head = (room // _SLICE_BYTES) * _SLICE_BYTES
            if head >= 16:
                taken.append((f"{name}[head]", ptr, head))
                used += head
            break
    return taken


class L2PrefetchPlan:
    """Device-resident `[ptr0, bytes0, ptr1, bytes1, ...]` int64 segment table."""

    __slots__ = ("segs", "nseg", "total_bytes", "names")

    def __init__(self, segments: list[Segment], device: Any = None) -> None:
        valid = [s for s in segments if s[2] >= 16 and (s[1] & 15) == 0]
        self.nseg = len(valid)
        self.total_bytes = sum(s[2] for s in valid)
        self.names = [f"{n}:{b / 1e6:.1f}MB" for n, _, b in valid]
        if valid:
            from .bf12_lossless import register_bf12_l2_prefetched_ptr

            for _, ptr, nb in valid:
                register_bf12_l2_prefetched_ptr(
                    ptr, prefetched=True, prefetched_bytes=int(nb)
                )
        if valid and torch is not None:
            flat = [v for _, ptr, nb in valid for v in (ptr, nb)]
            self.segs = torch.tensor(flat, dtype=torch.int64, device=device)
        else:
            self.segs = None


class L2Prefetcher:
    """Per-device side-stream bulk L2 prefetch launcher with prefill L2 reset."""

    _instances: dict[int, L2Prefetcher] = {}

    def __init__(self, device_idx: int) -> None:
        self.device = torch.device("cuda", device_idx)
        self.side = torch.cuda.Stream(device=self.device)
        self.pending = False
        self.persist_dirty = False

    @classmethod
    def get(cls, device: Any) -> L2Prefetcher:
        idx = (
            int(device.index)
            if getattr(device, "index", None) is not None
            else int(torch.cuda.current_device())
        )
        inst = cls._instances.get(idx)
        if inst is None:
            inst = cls(idx)
            cls._instances[idx] = inst
        return inst

    def maybe_reset_for_prefill(self, num_tokens: int) -> None:
        if (
            not self.persist_dirty
            or num_tokens <= l2_persist_reset_threshold_tokens()
            or (torch is not None and torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
        ):
            return
        try:
            from .fused_roce_wideresidual import reset_persisting_l2_stream_policy

            reset_persisting_l2_stream_policy(self.device)
        except Exception:  # noqa: BLE001
            pass
        try:
            from cuda.bindings import driver as cu

            cu.cuCtxResetPersistingL2Cache()
        except Exception:  # noqa: BLE001
            pass
        self.persist_dirty = False

    def issue(self, plan: L2PrefetchPlan | None, num_tokens: int) -> None:
        if (
            plan is None
            or plan.segs is None
            or plan.nseg <= 0
            or num_tokens <= 0
            or num_tokens > l2_prefetch_max_tokens()
        ):
            return
        lib = load_l2pf_lib()
        if lib is None or not _prefetch_allowed():
            return
        main = torch.cuda.current_stream(self.device)
        self.side.wait_stream(main)
        lib.l2pf_launch(
            ctypes.c_void_p(plan.segs.data_ptr()),
            int(plan.nseg),
            _CHUNK_BYTES,
            _BURST_CHUNKS,
            _PACE_NS,
            l2_prefetch_num_ctas(),
            ctypes.c_void_p(self.side.cuda_stream),
        )
        self.pending = True
        self.persist_dirty = True

    def join(self) -> None:
        if not self.pending:
            return
        torch.cuda.current_stream(self.device).wait_stream(self.side)
        self.pending = False


def join_all_l2_prefetch() -> None:
    if torch is None:
        return
    for inst in list(L2Prefetcher._instances.values()):
        inst.join()


def _attach_plan_to_linear(linear_mod: Any, plan: L2PrefetchPlan) -> None:
    """Attach `L2PrefetchPlan` to `linear_mod` (with fallback forward hook if not BF12-proxied)."""
    linear_mod._nemochonk_l2pf_plan = plan
    qm = getattr(linear_mod, "quant_method", None)
    if (
        qm is not None
        and qm.__class__.__name__ == "_BF12QuantMethodProxy"
    ):
        return
    if getattr(linear_mod, "_nemochonk_l2pf_fwd_hooked", False):
        return
    reg_fn = getattr(linear_mod, "register_forward_hook", None)
    if not callable(reg_fn):
        return

    def _post_linear_hook(mod: Any, inputs: tuple[Any, ...], _output: Any) -> None:
        cur_plan = getattr(mod, "_nemochonk_l2pf_plan", None)
        if cur_plan is None or not inputs or torch is None:
            return
        x = inputs[0]
        if not isinstance(x, torch.Tensor) or not x.is_cuda or x.ndim < 1:
            return
        num_toks = int(x.reshape(-1, x.shape[-1]).shape[0]) if x.ndim >= 2 else int(x.shape[0])
        L2Prefetcher.get(x.device).issue(cur_plan, num_toks)

    reg_fn(_post_linear_hook)
    linear_mod._nemochonk_l2pf_fwd_hooked = True


def _attach_post_join_plan_to_moe(mlp_mod: Any, plan: L2PrefetchPlan) -> None:
    """Attach `NEXT` `L2PrefetchPlan` AFTER `shared_experts` join (not on `routed_expert_up_proj`)."""
    mlp_mod._nemochonk_l2pf_post_join_plan = plan
    if getattr(mlp_mod, "_nemochonk_l2pf_post_join_hooked", False):
        return
    reg_fn = getattr(mlp_mod, "register_forward_hook", None)
    if not callable(reg_fn):
        return

    def _post_moe_hook(mod: Any, inputs: tuple[Any, ...], _output: Any) -> None:
        # When `wrapped_latent_moe_forward` executes its fused path, it issues
        # `_nemochonk_l2pf_post_join_plan` right after `shared_experts` join and BEFORE
        # `tensor_model_parallel_all_reduce(combined)`, marking `_nemochonk_l2pf_post_join_issued`.
        if getattr(mod, "_nemochonk_l2pf_post_join_issued", False):
            mod._nemochonk_l2pf_post_join_issued = False
            return
        cur_plan = getattr(mod, "_nemochonk_l2pf_post_join_plan", None)
        if cur_plan is None or not inputs or torch is None:
            return
        x = inputs[0]
        if not isinstance(x, torch.Tensor) or not x.is_cuda or x.ndim < 1:
            return
        num_toks = int(x.reshape(-1, x.shape[-1]).shape[0]) if x.ndim >= 2 else int(x.shape[0])
        L2Prefetcher.get(x.device).issue(cur_plan, num_toks)

    reg_fn(_post_moe_hook)
    mlp_mod._nemochonk_l2pf_post_join_hooked = True


def install_model_l2_prefetch_hooks(model: Any, parent_for_lm_head: Any = None) -> bool:
    """Lazily wire `WO`, `FFN`, and `NEXT` L2 prefetch windows onto `MistralLarge5Model` / `MTPModel`."""
    if not is_l2_prefetch_enabled() or getattr(model, "_nemochonk_l2pf_hooked", False):
        return False
    layers_obj = getattr(model, "layers", None)
    if layers_obj is None:
        return False

    state: dict[str, Any] = {"built": False}

    def _build_plans_once(device: Any) -> None:
        if state["built"]:
            return
        if torch is not None and torch.cuda.is_current_stream_capturing():
            return
        if load_l2pf_lib() is None:
            state["built"] = True
            return

        wo_budget = _budget_bytes("VLLM_NEMOCHONK_L2_PREFETCH_WO_MB", 8.0)
        ffn_budget = _budget_bytes("VLLM_NEMOCHONK_L2_PREFETCH_FFN_MB", 16.0)
        next_budget = _budget_bytes("VLLM_NEMOCHONK_L2_PREFETCH_NEXT_MB", 14.0)

        if isinstance(layers_obj, torch.nn.ModuleDict):
            keys = sorted(layers_obj.keys(), key=lambda x: int(x) if str(x).isdigit() else str(x))
            ordered_layers = [layers_obj[k] for k in keys]
        else:
            start = int(getattr(model, "start_layer", 0))
            end = int(getattr(model, "end_layer", len(layers_obj)))
            ordered_layers = [layers_obj[i] for i in range(start, end)]

        n_Plans = 0
        n_wo_plans = 0

        # MTP `model.eagle_linear` entry window: prefetch `layers.52.self_attn` (`qkv_proj` + `indexer.wq_b`)
        # during `eagle_linear`'s RowParallel RoCE `all_reduce`!
        eagle_lin = getattr(model, "eagle_linear", None)
        if eagle_lin is not None and ordered_layers and next_budget > 0:
            first_attn = getattr(ordered_layers[0], "self_attn", None)
            eagle_segs: list[Segment] = []
            if first_attn is not None:
                if hasattr(first_attn, "wqkv_gate"):
                    eagle_segs.extend(extract_linear_segments("MTP.L0.wqkv_gate", first_attn.wqkv_gate))
                    eagle_segs.extend(
                        extract_linear_segments("MTP.L0.w_decay_beta", getattr(first_attn, "w_decay_beta", None))
                    )
                elif hasattr(first_attn, "qkv_proj"):
                    eagle_segs.extend(extract_linear_segments("MTP.L0.qkv_proj", first_attn.qkv_proj))
                    ind0 = getattr(first_attn, "indexer", None)
                    if ind0 is not None:
                        eagle_segs.extend(
                            extract_linear_segments("MTP.L0.wq_b", getattr(ind0, "wq_b", None))
                        )
            if eagle_segs:
                eagle_plan = L2PrefetchPlan(take_budget(eagle_segs, next_budget), device)
                if eagle_plan.nseg > 0:
                    _attach_plan_to_linear(eagle_lin, eagle_plan)
                    n_Plans += 1

        for idx, layer in enumerate(ordered_layers):
            attn = getattr(layer, "self_attn", None)
            o_proj = getattr(attn, "o_proj", None) if attn is not None else None
            mlp = getattr(layer, "mlp", None)

            # 0) Mixer `WO` (`self_attn.o_proj`, ~7.22 MiB BF12 shard on the 40 GDP blocks
            #    and 8 MB head on Sparse-MQA blocks) right before the recurrent GDP / attention core:
            if attn is not None and o_proj is not None and wo_budget > 0:
                wo_trigger = None
                if hasattr(attn, "wqkv_gate"):
                    wo_trigger = getattr(attn, "wqkv_gate", None)
                elif hasattr(attn, "qkv_proj"):
                    ind = getattr(attn, "indexer", None)
                    ind_wqb = getattr(ind, "wq_b", None) if ind is not None else None
                    wo_trigger = ind_wqb if ind_wqb is not None else getattr(attn, "qkv_proj", None)
                if wo_trigger is not None:
                    wo_segs = extract_linear_segments(f"L{idx}.o_proj", o_proj)
                    if wo_segs:
                        wo_plan = L2PrefetchPlan(take_budget(wo_segs, wo_budget), device)
                        if wo_plan.nseg > 0:
                            _attach_plan_to_linear(wo_trigger, wo_plan)
                            n_Plans += 1
                            n_wo_plans += 1

            # Build NEXT segment list (`next_layer` attention entry or `lm_head` on final layer):
            next_segs: list[Segment] = []
            if idx + 1 < len(ordered_layers):
                n_attn = getattr(ordered_layers[idx + 1], "self_attn", None)
                if n_attn is not None:
                    if hasattr(n_attn, "wqkv_gate"):
                        next_segs.extend(extract_linear_segments(f"L{idx+1}.wqkv_gate", n_attn.wqkv_gate))
                        next_segs.extend(extract_linear_segments(f"L{idx+1}.w_decay_beta", getattr(n_attn, "w_decay_beta", None)))
                    elif hasattr(n_attn, "qkv_proj"):
                        next_segs.extend(extract_linear_segments(f"L{idx+1}.qkv_proj", n_attn.qkv_proj))
                        ind = getattr(n_attn, "indexer", None)
                        if ind is not None:
                            next_segs.extend(extract_linear_segments(f"L{idx+1}.wq_b", getattr(ind, "wq_b", None)))
            elif parent_for_lm_head is not None:
                lm_h = getattr(parent_for_lm_head, "lm_head", None)
                if lm_h is not None:
                    next_segs.extend(extract_linear_segments("lm_head", lm_h))

            next_plan = (
                L2PrefetchPlan(take_budget(next_segs, next_budget), device)
                if next_segs and next_budget > 0
                else None
            )

            if mlp is None:
                # Attention-only GDP block: o_proj's RoCE all_reduce IS the block-exit window -> issue NEXT!
                if o_proj is not None and next_plan is not None and next_plan.nseg > 0:
                    _attach_plan_to_linear(o_proj, next_plan)
                    n_Plans += 1
            else:
                # FFN/MoE block:
                # 1) Right after o_proj GEMV (before o_proj's RoCE all_reduce), issue FFN plan!
                ffn_segs: list[Segment] = []
                if hasattr(mlp, "routed_expert_down_proj"):
                    ffn_segs.extend(extract_linear_segments(f"L{idx}.gate", getattr(mlp, "gate", None)))
                    ffn_segs.extend(
                        extract_linear_segments(
                            f"L{idx}.down_proj", getattr(mlp, "routed_expert_down_proj", None)
                        )
                    )
                    shared_exp = getattr(mlp, "shared_experts", None)
                    if shared_exp is not None:
                        ffn_segs.extend(
                            extract_linear_segments(f"L{idx}.shared.w1", getattr(shared_exp, "w1", None))
                        )
                        ffn_segs.extend(
                            extract_linear_segments(f"L{idx}.shared.w2", getattr(shared_exp, "w2", None))
                        )
                elif hasattr(mlp, "w1"):
                    ffn_segs.extend(extract_linear_segments(f"L{idx}.mlp.w1", mlp.w1))
                    ffn_segs.extend(
                        extract_linear_segments(f"L{idx}.mlp.w2", getattr(mlp, "w2", None))
                    )

                if o_proj is not None and ffn_segs and ffn_budget > 0:
                    ffn_plan = L2PrefetchPlan(take_budget(ffn_segs, ffn_budget), device)
                    if ffn_plan.nseg > 0:
                        _attach_plan_to_linear(o_proj, ffn_plan)
                        n_Plans += 1

                # 2) Right before block-exit RoCE all_reduce, issue NEXT plan!
                #    When `_overlap_shared_experts` is active on `MistralLatentMoE`, attach AFTER
                #    `shared_experts` join (NOT on `routed_expert_up_proj`, which runs while
                #    `shared_experts` is still streaming 43 MB at 100% DRAM BW!).
                if next_plan is not None and next_plan.nseg > 0:
                    if bool(getattr(mlp, "_overlap_shared_experts", False)) and hasattr(
                        mlp, "routed_expert_up_proj"
                    ):
                        _attach_post_join_plan_to_moe(mlp, next_plan)
                        n_Plans += 1
                    else:
                        exit_linear = getattr(mlp, "routed_expert_up_proj", None) or getattr(
                            mlp, "w2", None
                        )
                        if exit_linear is not None:
                            _attach_plan_to_linear(exit_linear, next_plan)
                            n_Plans += 1

        state["built"] = True
        if n_Plans > 0:
            logger.info(
                "[l2_prefetch] Installed %d SM121 paced bulk L2 prefetch windows across %d layers (WO=%d@%.0fMB, FFN=%.0fMB, NEXT=%.0fMB, ctas=%d, max_tokens=%d).",
                n_Plans,
                len(ordered_layers),
                n_wo_plans,
                wo_budget / 1e6,
                ffn_budget / 1e6,
                next_budget / 1e6,
                l2_prefetch_num_ctas(),
                l2_prefetch_max_tokens(),
            )

    orig_forward = model.forward

    def wrapped_model_forward(*args: Any, **kwargs: Any) -> Any:
        # Determine token count & CUDA device from first tensor argument (`positions` or `input_ids`).
        num_tokens = 0
        dev = None
        for a in (*args, *kwargs.values()):
            if torch is not None and isinstance(a, torch.Tensor) and a.is_cuda:
                dev = a.device
                if a.ndim >= 1:
                    # Handle 2D M-RoPE `positions` `[3, num_tokens]` (`shape[-1]`) vs 2D float `[num_tokens, H]` (`shape[0]`):
                    num_tokens = int(a.shape[0]) if a.is_floating_point() else int(a.shape[-1])
                else:
                    num_tokens = 1
                break
        if dev is not None:
            if not state["built"] and not torch.cuda.is_current_stream_capturing():
                _build_plans_once(dev)
            L2Prefetcher.get(dev).maybe_reset_for_prefill(num_tokens)
        try:
            return orig_forward(*args, **kwargs)
        finally:
            join_all_l2_prefetch()

    model.forward = wrapped_model_forward
    model._nemochonk_l2pf_hooked = True
    return True


__all__ = [
    "L2PrefetchPlan",
    "L2Prefetcher",
    "extract_linear_segments",
    "install_model_l2_prefetch_hooks",
    "is_l2_prefetch_enabled",
    "join_all_l2_prefetch",
    "l2_persist_reset_threshold_tokens",
    "l2_prefetch_max_tokens",
    "l2_prefetch_num_ctas",
    "load_l2pf_lib",
    "take_budget",
    "tensor_segment",
]
