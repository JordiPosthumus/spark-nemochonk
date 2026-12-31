# SPDX-License-Identifier: Apache-2.0
"""Debug-only MTP storage/alias manifest for captured prefill vs draft decode metadata.

The fused multi-step MTP graph (`G_mega`) captures pointers into target-owned
attention metadata and later refreshes draft-owned metadata before each replay.
The two sides are expected to be independent, but a shared metadata-builder
scratch buffer would make a refresh corrupt state that the captured prefill
still consumes.  This module records the actual tensor storage identities,
byte ranges (accounting for storage offsets and strides), and producer/consumer
roles so that topology can be proven from a live run instead of inferred from
attribute names alone.

Production inference never calls this module: every entry point is gated on
`VLLM_NEMOCHONK_MTP_STORAGE_MANIFEST`.  When enabled, recording happens at
capture and immediately before replay; value snapshots are opt-in and use
preallocated device buffers (`MtpBoundaryRecorder`) so no per-token host
synchronization is introduced into a captured graph.
"""

from __future__ import annotations

from collections import defaultdict
import json
import os
from pathlib import Path
from typing import Any, Iterable

try:
    import torch
except ImportError:  # pragma: no cover - controller hosts without PyTorch
    torch = None  # type: ignore[assignment]


# Fields `_refresh_spec_draft_metadata_for_replay` writes before a `G_mega` replay.
DRAFT_REFRESHED_FIELDS = (
    "token_to_req",
    "decode.block_table",
    "decode.indices",
    "decode.per_req_decode_lens",
    "decode.decode_lens",
)

# Fields the captured draft-prefill graph is expected to consume.
PREFILL_CONSUMED_FIELDS = (
    "token_to_req",
    "block_table",
    "slot_mapping",
    "seq_lens",
    "decode.seq_lens",
    "decode.block_table",
    "decode.indices",
    "decode.per_req_decode_lens",
    "decode.decode_lens",
    "prefill.request_ids",
    "prefill.workspace_starts",
    "prefill.chunk.block_table",
    "prefill.chunk.seq_lens",
    "prefill.chunk.workspace_starts",
    "prefill.chunk.rows",
)


def mtp_storage_manifest_enabled() -> bool:
    raw = os.environ.get("VLLM_NEMOCHONK_MTP_STORAGE_MANIFEST", "").strip()
    return raw not in ("", "0", "false", "off", "no")


def _manifest_record_limit() -> int:
    return max(1, int(os.environ.get("VLLM_NEMOCHONK_MTP_STORAGE_MANIFEST_MAX_RECORDS", "32")))


def _manifest_snapshot_values_enabled() -> bool:
    return os.environ.get("VLLM_NEMOCHONK_MTP_STORAGE_MANIFEST_VALUES", "0") == "1"


def tensor_identity(tensor: Any, *, include_runs: bool = True) -> dict[str, Any]:
    """Return storage/pointer/shape/stride identity and exact occupied byte runs."""
    if torch is None or not isinstance(tensor, torch.Tensor):
        raise TypeError("tensor_identity requires a torch.Tensor")
    elem = int(tensor.element_size())
    shape = tuple(int(x) for x in tensor.shape)
    stride = tuple(int(x) for x in tensor.stride())
    numel = int(tensor.numel())
    storage = tensor.untyped_storage()
    storage_ptr = int(storage.data_ptr())
    runs, exact, span = _byte_runs(
        int(tensor.storage_offset()), shape, stride, elem, numel
    )
    out: dict[str, Any] = {
        "storage": storage_ptr,
        "storage_nbytes": int(storage.nbytes()),
        "ptr": int(tensor.data_ptr()),
        "offset": int(tensor.storage_offset()),
        "shape": shape,
        "stride": stride,
        "element_size": elem,
        "dtype": str(tensor.dtype),
        "device": str(tensor.device),
        "numel": numel,
        "byte_span": [int(span[0]), int(span[1])] if span is not None else None,
        "byte_runs_exact": bool(exact),
    }
    if include_runs:
        out["byte_runs"] = [[int(a), int(b)] for a, b in runs]
    return out


def _byte_runs(
    storage_offset: int,
    shape: tuple[int, ...],
    stride: tuple[int, ...],
    elem: int,
    numel: int,
    *,
    run_limit: int = 65536,
) -> tuple[list[tuple[int, int]], bool, tuple[int, int] | None]:
    """Return `(merged_runs, exact, minmax_byte_span)` relative to storage base."""
    if numel <= 0:
        return [], True, None
    base = storage_offset * elem
    if not shape:
        return [(base, base + elem)], True, (base, base + elem)

    # Bounding span (always available, even when enumerating every element is
    # too expensive for a huge tensor).
    lo = hi = base
    for size, st in zip(shape, stride):
        extent = (size - 1) * st * elem
        if extent >= 0:
            hi += extent
        else:
            lo += extent
    span = (lo, hi + elem)

    # A fully contiguous view (including large 2-D block tables and input
    # buffers) occupies one exact run regardless of its element count.
    if _is_contiguous_layout(shape, stride):
        return [(base, base + numel * elem)], True, span

    # Enumerate exact occupied runs when the innermost dimension is contiguous.
    if stride[-1] == 1:
        rows = 1
        for size in shape[:-1]:
            rows *= int(size)
        if rows <= run_limit:
            inner = shape[-1]
            runs: list[tuple[int, int]] = []
            for row_idx in range(rows):
                rem = row_idx
                row_base = base
                for dim in range(len(shape) - 2, -1, -1):
                    size = shape[dim]
                    idx = rem % size
                    rem //= size
                    row_base += idx * stride[dim] * elem
                runs.append((row_base, row_base + inner * elem))
            return _merge_runs(runs), True, span

    if numel <= run_limit:
        runs = []
        # Iterate in row-major order without NumPy allocations.
        indices = [0] * len(shape)
        for _ in range(numel):
            off = base
            for dim in range(len(shape)):
                off += indices[dim] * stride[dim] * elem
            runs.append((off, off + elem))
            for dim in range(len(shape) - 1, -1, -1):
                indices[dim] += 1
                if indices[dim] < shape[dim]:
                    break
                indices[dim] = 0
        return _merge_runs(runs), True, span

    return [span], False, span


def _is_contiguous_layout(shape: tuple[int, ...], stride: tuple[int, ...]) -> bool:
    """True when storage order is exactly dense (size-1 strides are ignored)."""
    expected = 1
    for size, st in zip(reversed(shape), reversed(stride)):
        if size > 1 and st != expected:
            return False
        expected *= size
    return True


def _merge_runs(runs: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    ordered = sorted(runs)
    if not ordered:
        return []
    merged = [ordered[0]]
    for start, end in ordered[1:]:
        last_start, last_end = merged[-1]
        if start <= last_end:
            if end > last_end:
                merged[-1] = (last_start, end)
        else:
            merged.append((start, end))
    return merged


def _runs_overlap(a: list[list[int]], b: list[list[int]]) -> list[tuple[int, int]]:
    overlaps: list[tuple[int, int]] = []
    i = j = 0
    while i < len(a) and j < len(b):
        a0, a1 = a[i]
        b0, b1 = b[j]
        lo = max(a0, b0)
        hi = min(a1, b1)
        if lo < hi:
            overlaps.append((lo, hi))
        if a1 <= b1:
            i += 1
        else:
            j += 1
    return overlaps


def _safe_attr(obj: Any, name: str) -> Any:
    try:
        return getattr(obj, name, None)
    except Exception:
        return None


def _record_tensor(
    entries: list[dict[str, Any]],
    name: str,
    value: Any,
    *,
    role: str,
    written_by_refresh: bool = False,
    consumed_by_prefill: bool = False,
) -> None:
    if torch is None or not isinstance(value, torch.Tensor):
        return
    try:
        ident = tensor_identity(value)
    except Exception:
        return
    entries.append(
        {
            "name": name,
            "kind": "tensor",
            "role": role,
            "written_by_refresh": bool(written_by_refresh),
            "consumed_by_prefill": bool(consumed_by_prefill),
            **ident,
        }
    )


def _record_metadata_object(
    entries: list[dict[str, Any]],
    prefix: str,
    meta: Any,
    *,
    role: str,
    refresh_target: bool = False,
    consumed_by_prefill: bool = False,
    layer_aliases: int = 1,
) -> None:
    """Record attention metadata fields, including nested decode/prefill state."""
    if meta is None or isinstance(meta, (dict, list, tuple, str, bytes, int, float, bool)):
        return

    def add(field: str, value: Any, *, written: bool = False) -> None:
        _record_tensor(
            entries,
            f"{prefix}.{field}",
            value,
            role=role,
            written_by_refresh=bool(refresh_target and written),
            consumed_by_prefill=consumed_by_prefill,
        )

    for field in (
        "seq_lens",
        "query_start_loc",
        "token_to_req",
        "block_table",
        "slot_mapping",
        "indices",
        "per_req_decode_lens",
        "decode_lens",
        "global_seq_lens",
        "positions",
        "context_lens",
        "max_seq_lens",
        "schedule_metadata",
    ):
        add(field, _safe_attr(meta, field), written=field in DRAFT_REFRESHED_FIELDS)

    decode = _safe_attr(meta, "decode")
    if decode is not None:
        for field in (
            "seq_lens",
            "block_table",
            "indices",
            "decode_lens",
            "per_req_decode_lens",
            "global_seq_lens",
            "schedule_metadata",
            "query_start_loc",
        ):
            add(f"decode.{field}", _safe_attr(decode, field), written=f"decode.{field}" in DRAFT_REFRESHED_FIELDS)

    prefill = _safe_attr(meta, "prefill")
    if prefill is not None:
        for field in ("request_ids", "workspace_starts"):
            add(f"prefill.{field}", _safe_attr(prefill, field))
        chunks = _safe_attr(prefill, "chunks") or []
        for idx, chunk in enumerate(chunks):
            for field in (
                "block_table",
                "seq_lens",
                "workspace_starts",
                "rows",
                "request_ids",
            ):
                add(f"prefill.chunks[{idx}].{field}", _safe_attr(chunk, field))


def _record_metadata_dict(
    entries: list[dict[str, Any]],
    prefix: str,
    attn_meta: Any,
    *,
    role: str,
    refresh_target: bool = False,
    consumed_by_prefill: bool = False,
) -> None:
    if not isinstance(attn_meta, dict):
        _record_metadata_object(
            entries,
            prefix,
            attn_meta,
            role=role,
            refresh_target=refresh_target,
            consumed_by_prefill=consumed_by_prefill,
        )
        return
    seen: dict[int, int] = {}
    first_key: dict[int, str] = {}
    for key in sorted(attn_meta, key=str):
        meta = attn_meta[key]
        if meta is None or isinstance(meta, (dict, list, tuple, str, bytes, int, float, bool)):
            continue
        ident = id(meta)
        seen[ident] = seen.get(ident, 0) + 1
        first_key.setdefault(ident, str(key))
    for key in sorted(attn_meta, key=str):
        meta = attn_meta[key]
        if meta is None or isinstance(meta, (dict, list, tuple, str, bytes, int, float, bool)):
            continue
        ident = id(meta)
        if first_key.get(ident) != str(key):
            continue
        _record_metadata_object(
            entries,
            f"{prefix}[{key}](x{seen[ident]})",
            meta,
            role=role,
            refresh_target=refresh_target,
            consumed_by_prefill=consumed_by_prefill,
            layer_aliases=seen[ident],
        )


def _record_input_buffers(entries: list[dict[str, Any]], prefix: str, buffers: Any, *, role: str) -> None:
    if buffers is None:
        return
    for field in (
        "input_ids",
        "positions",
        "query_start_loc",
        "seq_lens",
        "dcp_local_seq_lens",
    ):
        _record_tensor(entries, f"{prefix}.{field}", _safe_attr(buffers, field), role=role)


def _iter_groups(spec: Any) -> list[tuple[str, Any]]:
    out: list[tuple[str, Any]] = []
    for attr in ("attn_groups", "target_attn_groups"):
        groups_outer = _safe_attr(spec, attr)
        if not isinstance(groups_outer, (list, tuple)):
            continue
        for g_idx, groups in enumerate(groups_outer):
            if not isinstance(groups, (list, tuple)):
                groups = [groups]
            for sub_idx, group in enumerate(groups):
                out.append((f"{attr}[{g_idx}][{sub_idx}]", group))
    return out


def _record_builder_scratch(entries: list[dict[str, Any]], spec: Any) -> None:
    seen: set[int] = set()
    for label, group in _iter_groups(spec):
        builders = _safe_attr(group, "metadata_builders") or []
        if not isinstance(builders, (list, tuple)):
            builders = [builders]
        for b_idx, builder in enumerate(builders):
            if builder is None or id(builder) in seen:
                continue
            seen.add(id(builder))
            role = "draft_builder_scratch" if label.startswith("attn_groups") else "target_builder_scratch"
            bprefix = f"{label}.builder[{type(builder).__name__}:{b_idx}]"
            for attr, value in sorted(vars(builder).items()):
                if attr.startswith("__"):
                    continue
                if isinstance(value, torch.Tensor) and (
                    attr.endswith("_buffer") or attr.endswith("_buffers") or attr == "arange_buffer"
                ):
                    _record_tensor(entries, f"{bprefix}.{attr}", value, role=role)
                elif isinstance(value, (list, tuple)) and (
                    attr.endswith("_buffers") or attr.endswith("_buffer")
                ):
                    for i, item in enumerate(value):
                        _record_tensor(entries, f"{bprefix}.{attr}[{i}]", item, role=role)


def build_storage_manifest(spec: Any, *, b_pad: int | None = None) -> dict[str, Any]:
    """Collect storage identities for captured prefill and draft decode state."""
    entries: list[dict[str, Any]] = []

    # 1. Captured draft-prefill templates: what the graph will consume.
    templates = _safe_attr(spec, "_nemochonk_captured_prefill_templates") or {}
    for key in sorted(templates, key=str):
        value = templates[key]
        if not isinstance(value, tuple) or not value:
            continue
        attn_meta = value[0]
        _record_metadata_dict(
            entries,
            f"prefill_template{tuple(key) if isinstance(key, tuple) else key}",
            attn_meta,
            role="prefill_consumed",
            consumed_by_prefill=True,
        )
        if len(value) > 1 and isinstance(value[1], dict):
            for layer, slot in sorted(value[1].items(), key=lambda kv: str(kv[0])):
                _record_tensor(
                    entries,
                    f"prefill_template{key}.slot_mapping[{layer}]",
                    slot,
                    role="prefill_consumed",
                    consumed_by_prefill=True,
                )
        elif len(value) > 1:
            _record_tensor(
                entries,
                f"prefill_template{key}.slot_mappings",
                value[1],
                role="prefill_consumed",
                consumed_by_prefill=True,
            )

    # 2. Draft decode metadata refreshed immediately before G_mega replay.
    dec_meta = _safe_attr(spec, "_nemochonk_dec_meta_by_bpad") or {}
    for bp in sorted(dec_meta, key=str):
        if b_pad is not None and int(bp) != int(b_pad):
            continue
        entry = dec_meta[bp]
        if not isinstance(entry, tuple) or not entry:
            continue
        if not isinstance(entry[0], dict):
            _record_metadata_object(
                entries,
                f"draft_decode[b={bp}]",
                entry[0],
                role="draft_decode",
                refresh_target=True,
            )
        else:
            _record_metadata_dict(
                entries,
                f"draft_decode[b={bp}]",
                entry[0],
                role="draft_decode",
                refresh_target=True,
            )
        if len(entry) > 1 and isinstance(entry[1], dict):
            for layer, slot in sorted(entry[1].items(), key=lambda kv: str(kv[0])):
                _record_tensor(
                    entries,
                    f"draft_decode[b={bp}].slot_mapping[{layer}]",
                    slot,
                    role="draft_decode",
                )
        elif len(entry) > 1:
            _record_tensor(
                entries,
                f"draft_decode[b={bp}].slot_mappings",
                entry[1],
                role="draft_decode",
            )
        if len(entry) > 2:
            _record_tensor(
                entries,
                f"draft_decode[b={bp}].indexer_decode_seq_lens",
                entry[2],
                role="draft_decode",
            )

    # 3. Speculator/runner buffers.
    _record_input_buffers(entries, "draft_input_buffers", _safe_attr(spec, "input_buffers"), role="draft")
    _record_input_buffers(entries, "target_input_buffers", _safe_attr(spec, "target_input_buffers"), role="target")
    for name in (
        "idx_mapping",
        "last_token_indices",
        "sample_src_positions",
        "hidden_states",
        "_nemochonk_idx_mapping_i32",
        "_nemochonk_saved_base_pos",
        "_nemochonk_decode_slot_mappings",
        "_nemochonk_sample_hs",
        "_nemochonk_draft_logits_scratch",
    ):
        _record_tensor(entries, f"spec.{name}", _safe_attr(spec, name), role="spec")

    bt = _safe_attr(spec, "block_tables")
    if bt is not None:
        tables = _safe_attr(bt, "input_block_tables") or []
        for i, table in enumerate(tables):
            _record_tensor(entries, f"block_tables.input[{i}]", table, role="runner_block_tables")
        _record_tensor(entries, "block_tables.slot_mappings", _safe_attr(bt, "slot_mappings"), role="runner_block_tables")

    # 4. Attention builder scratch buffers (target and draft builder instances).
    _record_builder_scratch(entries, spec)

    # 5. Optional tiny value snapshots (debug-only; never enabled in production).
    if _manifest_snapshot_values_enabled():
        for entry in entries:
            if not entry.get("written_by_refresh"):
                continue
            # Values are captured lazily on GPU by the caller's boundary recorder;
            # here we only annotate that value snapshots are expected.
            entry["value_snapshot_expected"] = True

    return {
        "stage": "manifest",
        "b_pad": int(b_pad) if b_pad is not None else None,
        "entries": entries,
    }


def analyze_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    """Produce alias groups, partial overlaps, and unsafe producer/consumer overlap."""
    entries = list(manifest.get("entries", []))
    by_storage: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for entry in entries:
        by_storage[int(entry["storage"])].append(entry)

    exact_aliases: list[dict[str, Any]] = []
    partial_overlaps: list[dict[str, Any]] = []
    invariant: list[dict[str, Any]] = []
    uncertain: list[dict[str, Any]] = []

    for storage, group in sorted(by_storage.items()):
        if len(group) < 2:
            continue
        for i in range(len(group)):
            a = group[i]
            for j in range(i + 1, len(group)):
                b = group[j]
                overlaps = _runs_overlap(a.get("byte_runs", []), b.get("byte_runs", []))
                if not overlaps:
                    continue
                exact = (
                    a["ptr"] == b["ptr"]
                    and a["shape"] == b["shape"]
                    and a["stride"] == b["stride"]
                    and a["dtype"] == b["dtype"]
                    and a["device"] == b["device"]
                )
                rec = {
                    "storage": storage,
                    "a": a["name"],
                    "b": b["name"],
                    "a_role": a["role"],
                    "b_role": b["role"],
                    "a_written_by_refresh": bool(a.get("written_by_refresh")),
                    "b_written_by_refresh": bool(b.get("written_by_refresh")),
                    "a_consumed_by_prefill": bool(a.get("consumed_by_prefill")),
                    "b_consumed_by_prefill": bool(b.get("consumed_by_prefill")),
                    "overlap_bytes": int(sum(hi - lo for lo, hi in overlaps)),
                    "overlap_runs": [[int(lo), int(hi)] for lo, hi in overlaps],
                    "exact_same_view": bool(exact),
                    # False when either side could only be bounded by its
                    # min/max span; the overlap is then a conservative
                    # over-approximation and must not be reported as proven.
                    "overlap_exact": bool(
                        a.get("byte_runs_exact", False)
                        and b.get("byte_runs_exact", False)
                    ),
                }
                if exact:
                    exact_aliases.append(rec)
                else:
                    partial_overlaps.append(rec)
                unsafe = (
                    (rec["a_written_by_refresh"] and rec["b_consumed_by_prefill"])
                    or (rec["b_written_by_refresh"] and rec["a_consumed_by_prefill"])
                    or (
                        (rec["a_written_by_refresh"] or rec["b_written_by_refresh"])
                        and ("target_builder_scratch" in (rec["a_role"], rec["b_role"]))
                    )
                    or (
                        rec["a_written_by_refresh"]
                        and rec["b_role"] in ("target_builder_scratch", "prefill_consumed")
                    )
                    or (
                        rec["b_written_by_refresh"]
                        and rec["a_role"] in ("target_builder_scratch", "prefill_consumed")
                    )
                )
                if unsafe:
                    if rec["overlap_exact"]:
                        invariant.append(rec)
                    else:
                        uncertain.append(rec)

    written = sorted({e["name"] for e in entries if e.get("written_by_refresh")})
    consumed = sorted({e["name"] for e in entries if e.get("consumed_by_prefill")})
    return {
        "entry_count": len(entries),
        "storage_count": len(by_storage),
        "written_fields": written,
        "prefill_consumed_fields": consumed,
        "exact_aliases": exact_aliases,
        "partial_overlaps": partial_overlaps,
        "unsafe_overlaps": invariant,
        "uncertain_overlaps": uncertain,
        "ok": not invariant and not uncertain,
        "all_overlaps_exact": not uncertain,
    }


def format_alias_report(manifest: dict[str, Any], analysis: dict[str, Any]) -> str:
    """Render a compact human-readable alias/ordering report."""
    lines = [
        "=== MTP storage manifest / alias report ===",
        f"stage={manifest.get('stage')} b_pad={manifest.get('b_pad')} "
        f"entries={analysis['entry_count']} storages={analysis['storage_count']}",
        f"refresh-written fields: {', '.join(analysis['written_fields']) or '(none)'}",
        f"prefill-consumed fields: {', '.join(analysis['prefill_consumed_fields']) or '(none)'}",
        "",
    ]
    uncertain = analysis.get("uncertain_overlaps", [])
    if analysis["unsafe_overlaps"]:
        lines.append(f"UNSAFE PRODUCER/CONSUMER OVERLAPS ({len(analysis['unsafe_overlaps'])}):")
        for rec in analysis["unsafe_overlaps"]:
            lines.append(
                f"  - {rec['a']} [{rec['a_role']}] <-> {rec['b']} [{rec['b_role']}]: "
                f"{rec['overlap_bytes']} B {rec['overlap_runs']}"
            )
    if uncertain:
        lines.append(f"UNCERTAIN PRODUCER/CONSUMER OVERLAPS ({len(uncertain)}; inexact span only):")
        for rec in uncertain:
            lines.append(
                f"  ? {rec['a']} [{rec['a_role']}] <-> {rec['b']} [{rec['b_role']}]: "
                f"at most {rec['overlap_bytes']} B {rec['overlap_runs']}"
            )
    if not analysis["unsafe_overlaps"] and not uncertain:
        lines.append("No overlap between refreshed fields and captured prefill/target scratch.")
    lines.append("")
    lines.append(f"Exact aliases: {len(analysis['exact_aliases'])} pair(s)")
    for rec in analysis["exact_aliases"][:80]:
        lines.append(
            f"  = {rec['a']} ({rec['a_role']}) == {rec['b']} ({rec['b_role']})"
        )
    if len(analysis["exact_aliases"]) > 80:
        lines.append(f"  ... {len(analysis['exact_aliases']) - 80} more")
    lines.append("")
    lines.append(f"Partial/offset overlaps: {len(analysis['partial_overlaps'])} pair(s)")
    for rec in analysis["partial_overlaps"][:120]:
        lines.append(
            f"  ~ {rec['a']} ({rec['a_role']}) <-> {rec['b']} ({rec['b_role']}): "
            f"{rec['overlap_bytes']} B {rec['overlap_runs']}"
        )
    if len(analysis["partial_overlaps"]) > 120:
        lines.append(f"  ... {len(analysis['partial_overlaps']) - 120} more")
    return "\n".join(lines) + "\n"


_MANIFEST_RECORD_COUNT = 0


def reset_manifest_state_for_tests() -> None:
    global _MANIFEST_RECORD_COUNT
    _MANIFEST_RECORD_COUNT = 0


def maybe_record_storage_manifest(spec: Any, stage: str, *, b_pad: int | None = None) -> dict[str, Any] | None:
    """Record/write a debug manifest when explicitly enabled; no-op otherwise."""
    global _MANIFEST_RECORD_COUNT
    if not mtp_storage_manifest_enabled() or torch is None:
        return None
    if _MANIFEST_RECORD_COUNT >= _manifest_record_limit():
        return None
    _MANIFEST_RECORD_COUNT += 1
    manifest = build_storage_manifest(spec, b_pad=b_pad)
    manifest["stage"] = stage
    analysis = analyze_manifest(manifest)
    manifest["analysis"] = analysis
    out = os.environ.get("VLLM_NEMOCHONK_MTP_STORAGE_MANIFEST", "").strip()
    try:
        if out in ("1", "true", "on", "yes"):
            out_dir = Path("/tmp/nemochonk-mtp-storage-manifest")
        else:
            out_dir = Path(out)
        out_dir.mkdir(parents=True, exist_ok=True)
        jsonl_path = out_dir / "manifest.jsonl"
        with jsonl_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(manifest, sort_keys=True) + "\n")
        report_path = out_dir / f"alias-report-{stage}.txt"
        report_path.write_text(format_alias_report(manifest, analysis), encoding="utf-8")
        manifest["_report_path"] = str(report_path)
    except Exception:
        # Debug-only instrumentation must never break inference.
        pass
    return manifest


class MtpBoundaryRecorder:
    """Preallocated device buffers that snapshot captured execution boundaries.

    Copy ops are emitted inside the captured graph (so they execute at replay
    time with no host synchronization).  `flush()` performs a single batch of
    copies to CPU only after replay, when the caller explicitly asks for it.
    """

    def __init__(self, spec: Any, *, max_rows: int = 64, max_steps: int = 8) -> None:
        if torch is None:
            raise RuntimeError("MtpBoundaryRecorder requires torch")
        self.spec = spec
        dev = _safe_attr(spec, "device")
        if dev is None:
            dev = torch.device("cpu")
        self.device = dev
        self.max_rows = int(max_rows)
        self.max_steps = int(max_steps)
        self._buffers: dict[str, Any] = {}
        self._meta: dict[str, dict[str, Any]] = {}

    def _alloc(self, name: str, tensor: Any, rows: int | None = None) -> Any:
        n = int(tensor.shape[0]) if tensor.ndim > 0 else 1
        if rows is not None:
            n = min(n, int(rows))
        shape = (n,) + tuple(int(x) for x in tensor.shape[1:])
        if name not in self._buffers or tuple(self._buffers[name].shape) != shape or self._buffers[name].dtype != tensor.dtype:
            self._buffers[name] = torch.empty(shape, dtype=tensor.dtype, device=tensor.device)
            self._meta[name] = {"source_shape": tuple(int(x) for x in tensor.shape), "rows": n}
        return self._buffers[name]

    def record(self, name: str, tensor: Any, *, rows: int | None = None) -> None:
        """Emit a device-to-device snapshot copy (capture-safe when in graph)."""
        if not isinstance(tensor, torch.Tensor) or tensor.numel() == 0:
            return
        buf = self._alloc(name, tensor, rows=rows)
        if buf is tensor:
            return
        buf.copy_(tensor[: buf.shape[0]] if tensor.ndim > 0 and buf.ndim > 0 else tensor)

    def flush(self, *, rows: int | None = None) -> dict[str, Any]:
        """Copy captured device snapshots to CPU once (call outside capture)."""
        out: dict[str, Any] = {}
        for name, buf in self._buffers.items():
            n = int(buf.shape[0]) if buf.ndim > 0 else 1
            if rows is not None and rows < n:
                n = int(rows)
            val = buf if buf.ndim == 0 else buf[:n]
            try:
                out[name] = val.detach().to("cpu").tolist()
            except Exception:
                out[name] = None
        return out


__all__ = [
    "DRAFT_REFRESHED_FIELDS",
    "PREFILL_CONSUMED_FIELDS",
    "MtpBoundaryRecorder",
    "analyze_manifest",
    "build_storage_manifest",
    "format_alias_report",
    "maybe_record_storage_manifest",
    "mtp_storage_manifest_enabled",
    "reset_manifest_state_for_tests",
    "tensor_identity",
]
