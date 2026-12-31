# SPDX-License-Identifier: Apache-2.0
"""Offline tests for MTP storage-alias diagnostics and boundary capture."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from spark_nemochonk import cert2_lmhead as cert2_mod
from spark_nemochonk import mtp_storage_manifest as man_mod


def _meta(
    *,
    token_to_req: Any = None,
    block_table: Any = None,
    seq_lens: Any = None,
    slot_mapping: Any = None,
    decode: Any = None,
    prefill: Any = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        token_to_req=token_to_req,
        block_table=block_table,
        seq_lens=seq_lens,
        slot_mapping=slot_mapping,
        decode=decode,
        prefill=prefill,
    )


def _decode(
    *,
    block_table: Any = None,
    indices: Any = None,
    per_req_decode_lens: Any = None,
    decode_lens: Any = None,
    seq_lens: Any = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        block_table=block_table,
        indices=indices,
        per_req_decode_lens=per_req_decode_lens,
        decode_lens=decode_lens,
        seq_lens=seq_lens,
    )


def _fake_spec(
    *,
    shared_scratch: bool,
) -> tuple[SimpleNamespace, dict[str, Any]]:
    target_token_buf = torch.arange(8, dtype=torch.int32) + 100
    draft_token_buf = target_token_buf if shared_scratch else torch.arange(8, dtype=torch.int32) + 200
    target_dec_seq_buf = torch.arange(8, dtype=torch.int32) + 300
    draft_dec_seq_buf = target_dec_seq_buf if shared_scratch else torch.arange(8, dtype=torch.int32) + 400
    target_dec_lens_buf = torch.ones(8, dtype=torch.int32)
    draft_dec_lens_buf = target_dec_lens_buf if shared_scratch else torch.zeros(8, dtype=torch.int32)
    bt = torch.arange(16, dtype=torch.int32).reshape(4, 4)
    prefill_token = target_token_buf[:4]
    prefill_dec_seq = target_dec_seq_buf[:4]
    prefill_dec_lens = target_dec_lens_buf[:4]
    prefill_meta = _meta(
        token_to_req=prefill_token,
        block_table=bt[:4],
        seq_lens=torch.tensor([10, 20, 0, 0], dtype=torch.int32),
        slot_mapping=torch.arange(4, dtype=torch.int64),
        decode=_decode(
            block_table=bt[:4],
            indices=torch.arange(4, dtype=torch.int32),
            per_req_decode_lens=prefill_dec_lens,
            decode_lens=prefill_dec_lens,
            seq_lens=prefill_dec_seq,
        ),
    )
    draft_meta = _meta(
        token_to_req=draft_token_buf[:4],
        block_table=bt[:4],
        seq_lens=torch.tensor([9, 17, 0, 0], dtype=torch.int32),
        slot_mapping=torch.arange(4, dtype=torch.int64) + 1000,
        decode=_decode(
            block_table=bt[:4].clone(),
            indices=torch.arange(4, dtype=torch.int32),
            per_req_decode_lens=draft_dec_lens_buf[:2],
            decode_lens=draft_dec_lens_buf[:2],
            seq_lens=draft_dec_seq_buf[:2],
        ),
    )
    target_builder = SimpleNamespace(token_to_req_buffer=target_token_buf)
    draft_builder = SimpleNamespace(
        token_to_req_buffer=draft_token_buf,
        decode_seq_lens_buffer=draft_dec_seq_buf,
        per_req_decode_lens_buffer=draft_dec_lens_buf,
    )
    spec = SimpleNamespace(
        input_buffers=SimpleNamespace(
            input_ids=torch.zeros(8, dtype=torch.int32),
            positions=torch.zeros(8, dtype=torch.int64),
            query_start_loc=torch.arange(5, dtype=torch.int32),
            seq_lens=torch.tensor([9, 17, 0, 0], dtype=torch.int32),
        ),
        idx_mapping=torch.tensor([2, 0, -1, -1], dtype=torch.int64),
        last_token_indices=torch.tensor([1, 2, 0, 0], dtype=torch.int64),
        sample_src_positions=torch.tensor([10, 18, 1, 1], dtype=torch.int64),
        _nemochonk_captured_prefill_templates={
            (4, 4): ({"layers.0.attn": prefill_meta}, None, None, None)
        },
        _nemochonk_dec_meta_by_bpad={
            2: (
                {"layers.56.attn": draft_meta},
                None,
                draft_dec_seq_buf[:2],
                1,
            )
        },
        block_tables=SimpleNamespace(
            input_block_tables=[bt],
            slot_mappings=torch.arange(16, dtype=torch.int64).reshape(2, 8),
        ),
        target_attn_groups=[[SimpleNamespace(metadata_builders=[target_builder])]],
        attn_groups=[[SimpleNamespace(metadata_builders=[draft_builder])]],
    )
    handles = {
        "target_token_buf": target_token_buf,
        "draft_token_buf": draft_token_buf,
        "target_dec_seq_buf": target_dec_seq_buf,
        "draft_dec_seq_buf": draft_dec_seq_buf,
        "target_dec_lens_buf": target_dec_lens_buf,
        "draft_dec_lens_buf": draft_dec_lens_buf,
        "prefill_meta": prefill_meta,
        "draft_meta": draft_meta,
    }
    return spec, handles


def test_tensor_identity_byte_runs_account_for_offset_and_stride() -> None:
    base = torch.arange(16, dtype=torch.int32).reshape(4, 4)
    view = base[1:3, 1:4]
    ident = man_mod.tensor_identity(view)
    assert ident["shape"] == (2, 3)
    assert ident["stride"] == (4, 1)
    assert ident["offset"] == 5
    assert ident["element_size"] == 4
    assert ident["byte_runs_exact"] is True
    assert ident["byte_runs"] == [[20, 32], [36, 48]]
    assert ident["byte_span"] == [20, 48]

    transposed = base[:2, :3].t()
    tid = man_mod.tensor_identity(transposed)
    assert tid["shape"] == (3, 2)
    assert tid["stride"] == (1, 4)
    assert tid["byte_runs_exact"] is True
    assert tid["byte_runs"] == [[0, 12], [16, 28]]

    scalar = base[2, 1]
    sid = man_mod.tensor_identity(scalar)
    assert sid["shape"] == ()
    assert sid["byte_runs"] == [[36, 40]]

    empty = base[:0]
    eid = man_mod.tensor_identity(empty)
    assert eid["byte_runs"] == []
    assert eid["byte_span"] is None


def test_manifest_detects_shared_scratch_as_unsafe_refresh_overlap() -> None:
    spec, handles = _fake_spec(shared_scratch=True)
    manifest = man_mod.build_storage_manifest(spec, b_pad=2)
    analysis = man_mod.analyze_manifest(manifest)

    assert analysis["ok"] is False
    unsafe_pairs = {(r["a"], r["b"]) for r in analysis["unsafe_overlaps"]}
    assert any(
        "prefill_template" in a and "draft_decode" in b for a, b in unsafe_pairs
    ), unsafe_pairs
    assert any(
        {"target_builder_scratch", "draft_decode"} == {r["a_role"], r["b_role"]}
        for r in analysis["unsafe_overlaps"]
    ), analysis["unsafe_overlaps"]
    report = man_mod.format_alias_report(manifest, analysis)
    assert "UNSAFE PRODUCER/CONSUMER OVERLAPS" in report
    # The shared draft token buffer aliases the captured prefill's token_to_req.
    assert handles["draft_token_buf"].data_ptr() == handles["target_token_buf"].data_ptr()


def test_manifest_verifies_independent_target_and_draft_storage() -> None:
    spec, _ = _fake_spec(shared_scratch=False)
    manifest = man_mod.build_storage_manifest(spec, b_pad=2)
    analysis = man_mod.analyze_manifest(manifest)

    assert analysis["ok"] is True, analysis["unsafe_overlaps"]
    assert "token_to_req" in " ".join(analysis["written_fields"])
    assert "decode.block_table" in " ".join(analysis["written_fields"])
    assert "decode.decode_lens" in " ".join(analysis["written_fields"])
    assert analysis["prefill_consumed_fields"]
    # Prefix views of the same builder scratch are reported as aliases, not hidden.
    assert analysis["partial_overlaps"] or analysis["exact_aliases"]
    roles = {e["role"] for e in manifest["entries"]}
    assert {"prefill_consumed", "draft_decode", "target_builder_scratch", "draft_builder_scratch"} <= roles
    report = man_mod.format_alias_report(manifest, analysis)
    assert "No overlap between refreshed fields and captured prefill/target scratch." in report
    assert "Partial/offset overlaps:" in report


def test_maybe_record_manifest_is_off_by_default_and_writes_report_when_enabled(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    spec, _ = _fake_spec(shared_scratch=False)
    monkeypatch.delenv("VLLM_NEMOCHONK_MTP_STORAGE_MANIFEST", raising=False)
    man_mod.reset_manifest_state_for_tests()
    assert man_mod.maybe_record_storage_manifest(spec, "before_gmega_replay", b_pad=2) is None
    assert not list(tmp_path.iterdir())

    out_dir = tmp_path / "manifest-out"
    monkeypatch.setenv("VLLM_NEMOCHONK_MTP_STORAGE_MANIFEST", str(out_dir))
    monkeypatch.setenv("VLLM_NEMOCHONK_MTP_STORAGE_MANIFEST_MAX_RECORDS", "2")
    result = man_mod.maybe_record_storage_manifest(spec, "before_gmega_replay", b_pad=2)
    assert result is not None
    assert result["stage"] == "before_gmega_replay"
    report = out_dir / "alias-report-before_gmega_replay.txt"
    jsonl = out_dir / "manifest.jsonl"
    assert report.is_file() and jsonl.is_file()
    lines = jsonl.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    doc = json.loads(lines[0])
    assert doc["stage"] == "before_gmega_replay"
    assert doc["analysis"]["ok"] is True
    # Record limit is honored.
    assert man_mod.maybe_record_storage_manifest(spec, "again", b_pad=2) is not None
    assert man_mod.maybe_record_storage_manifest(spec, "third", b_pad=2) is None
    assert len(jsonl.read_text(encoding="utf-8").splitlines()) == 2
    man_mod.reset_manifest_state_for_tests()


def test_boundary_recorder_uses_stable_device_buffers_and_snapshots_at_record_time() -> None:
    rec = man_mod.MtpBoundaryRecorder(SimpleNamespace(device=torch.device("cpu")), max_rows=4)
    src = torch.tensor([1, 2, 3, 4, 5], dtype=torch.int32)
    rec.record("seq_lens", src, rows=4)
    snap_buf = rec._buffers["seq_lens"]
    assert snap_buf.data_ptr() != src.data_ptr()
    assert snap_buf.tolist() == [1, 2, 3, 4]
    src.fill_(99)
    flushed = rec.flush(rows=2)
    assert flushed == {"seq_lens": [1, 2]}
    # Recording the same captured shape reuses the stable buffer; a different
    # shape reallocates and the new buffer holds the new values.
    rec.record("seq_lens", torch.tensor([7, 8, 9, 10, 11], dtype=torch.int32), rows=4)
    assert rec._buffers["seq_lens"].data_ptr() == snap_buf.data_ptr()
    assert rec.flush()["seq_lens"] == [7, 8, 9, 10]
    rec.record("seq_lens", torch.tensor([7, 8, 9, 10, 11], dtype=torch.int32), rows=3)
    assert rec._buffers["seq_lens"].data_ptr() != snap_buf.data_ptr()
    assert rec.flush()["seq_lens"] == [7, 8, 9]


def _diag_spec() -> SimpleNamespace:
    spec = SimpleNamespace()
    spec.idx_mapping = torch.tensor([1, 0, -1, -1], dtype=torch.int64)
    spec.input_buffers = SimpleNamespace(
        seq_lens=torch.tensor([99, 99, 99, 99], dtype=torch.int32),
    )
    spec.max_num_reqs = 4
    spec._nemochonk_active_cert2_eligible = True
    spec._nemochonk_in_cg_capture = False
    spec._nemochonk_in_fused_multistep_capture = False
    spec._nemochonk_active_target_k = 3
    spec._nemochonk_draft_all_greedy = False
    spec._nemochonk_active_target_seq_lens = torch.tensor([10, 20, 30, 0], dtype=torch.int32)
    spec._nemochonk_active_num_rejected = torch.tensor([1, 3, 5, 0], dtype=torch.int32)
    spec._nemochonk_cg_decode_captures_sample = True
    seen: dict[str, list[int]] = {}
    meta_block_table = torch.tensor([[5, 6], [7, 8]], dtype=torch.int32)
    draft_token_to_req = torch.full((2,), 9, dtype=torch.int32)
    draft_decode = SimpleNamespace(
        block_table=torch.full((2, 2), -1, dtype=torch.int32),
        indices=torch.full((2,), -1, dtype=torch.int64),
        per_req_decode_lens=torch.zeros(2, dtype=torch.int32),
        decode_lens=torch.zeros(2, dtype=torch.int32),
        seq_lens=torch.zeros((2, 1), dtype=torch.int32),
    )
    spec._nemochonk_dec_meta_by_bpad = {
        2: (
            {
                "layer": SimpleNamespace(
                    token_to_req=draft_token_to_req,
                    block_table=meta_block_table,
                    decode=draft_decode,
                )
            },
            None,
            None,
            0,
        )
    }

    def _replay() -> None:
        seen["seq_lens"] = spec.input_buffers.seq_lens[:2].tolist()
        seen["token_to_req"] = draft_token_to_req[:2].tolist()
        seen["decode_block_table"] = draft_decode.block_table[:2].flatten().tolist()
        seen["decode_indices"] = draft_decode.indices[:2].tolist()
        seen["per_req_decode_lens"] = draft_decode.per_req_decode_lens.tolist()
        seen["decode_lens"] = draft_decode.decode_lens.tolist()

    spec._nemochonk_mega_graphs = {(4, 2, 3, False): SimpleNamespace(replay=_replay)}
    spec.prefill_cudagraph_manager = SimpleNamespace(
        run_fullgraph=lambda desc: (_ for _ in ()).throw(
            AssertionError("G_mega hit must not replay captured prefill")
        )
    )
    spec._seen = seen
    return spec


def _full_mode() -> SimpleNamespace:
    return SimpleNamespace(name="FULL")


@pytest.mark.parametrize(
    "early_sub,refresh,expect",
    [
        (False, False, {"seq_lens": [99, 99], "token_to_req": [9, 9], "decode_indices": [-1, -1]}),
        (True, False, {"seq_lens": [9, 17], "token_to_req": [9, 9], "decode_indices": [-1, -1]}),
        (False, True, {"seq_lens": [99, 99], "token_to_req": [0, 1], "decode_indices": [0, 1]}),
        (True, True, {"seq_lens": [9, 17], "token_to_req": [0, 1], "decode_indices": [0, 1]}),
    ],
)
def test_four_way_mtp_diagnostic_matrix_controls_only_its_mutation(
    monkeypatch: pytest.MonkeyPatch,
    early_sub: bool,
    refresh: bool,
    expect: dict[str, list[int]],
) -> None:
    monkeypatch.setenv("VLLM_NEMOCHONK_MTP_SHARED_CERT2", "1")
    monkeypatch.setenv("VLLM_NEMOCHONK_FUSED_MTP_MULTISTEP_GRAPH", "1")
    monkeypatch.setenv("VLLM_NEMOCHONK_MTP_DIAG_EARLY_SUB", "1" if early_sub else "0")
    monkeypatch.setenv("VLLM_NEMOCHONK_MTP_DIAG_META_REFRESH", "1" if refresh else "0")
    spec = _diag_spec()
    cert2_mod._install_speculator_cg_replay_wrappers(spec, ar_mod=None)
    with pytest.raises(cert2_mod._FusedMegaGraphDone):
        spec.prefill_cudagraph_manager.run_fullgraph(
            SimpleNamespace(num_reqs=2, num_tokens=8, cg_mode=_full_mode())
        )
    for key, value in expect.items():
        assert spec._seen[key] == value, (key, spec._seen)
    if refresh:
        assert spec._seen["decode_block_table"] == [5, 6, 7, 8]
        assert spec._seen["per_req_decode_lens"] == [1, 1]
        assert spec._seen["decode_lens"] == [1, 1]
    else:
        assert spec._seen["decode_block_table"] == [-1, -1, -1, -1]
        assert spec._seen["per_req_decode_lens"] == [0, 0]
        assert spec._seen["decode_lens"] == [0, 0]


def test_large_contiguous_tensor_is_recorded_as_one_exact_run() -> None:
    # Rows exceed the enumeration limit, but dense layout is provably one run.
    big = torch.empty((100_000, 4), dtype=torch.int32)
    ident = man_mod.tensor_identity(big)
    assert ident["byte_runs_exact"] is True
    assert ident["byte_runs"] == [[0, 100_000 * 4 * 4]]
    assert ident["byte_span"] == [0, 100_000 * 4 * 4]


def test_inexact_span_overlap_is_uncertain_not_proven_unsafe() -> None:
    base = torch.arange(140_000, dtype=torch.int32).reshape(2, 70_000)
    # Non-contiguous large transpose: cannot enumerate every element exactly.
    transposed = base.t()
    refreshed = base[0, :8]
    assert transposed.untyped_storage().data_ptr() == refreshed.untyped_storage().data_ptr()
    spec = SimpleNamespace(
        _nemochonk_captured_prefill_templates={},
        _nemochonk_dec_meta_by_bpad={
            2: (
                {
                    "layer": SimpleNamespace(
                        token_to_req=refreshed,
                        block_table=None,
                        decode=None,
                        prefill=None,
                    )
                },
                None,
            )
        },
        target_attn_groups=[
            [
                SimpleNamespace(
                    metadata_builders=[
                        SimpleNamespace(token_to_req_buffer=transposed)
                    ]
                )
            ]
        ],
    )
    manifest = man_mod.build_storage_manifest(spec, b_pad=2)
    analysis = man_mod.analyze_manifest(manifest)
    assert analysis["ok"] is False
    assert analysis["all_overlaps_exact"] is False
    assert analysis["unsafe_overlaps"] == []
    assert any(
        r["overlap_exact"] is False
        and {r["a_role"], r["b_role"]} == {"target_builder_scratch", "draft_decode"}
        for r in analysis["uncertain_overlaps"]
    ), analysis["uncertain_overlaps"]
    report = man_mod.format_alias_report(manifest, analysis)
    assert "UNCERTAIN PRODUCER/CONSUMER OVERLAPS" in report
    assert "No overlap between refreshed fields" not in report


def test_independent_target_and_draft_builder_scratch_do_not_alias() -> None:
    spec, _ = _fake_spec(shared_scratch=False)
    analysis = man_mod.analyze_manifest(man_mod.build_storage_manifest(spec, b_pad=2))
    for rec in analysis["exact_aliases"] + analysis["partial_overlaps"]:
        roles = {rec["a_role"], rec["b_role"]}
        assert roles != {"target_builder_scratch", "draft_builder_scratch"}, rec
    assert analysis["ok"] is True
