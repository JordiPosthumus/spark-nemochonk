# SPDX-License-Identifier: Apache-2.0
"""Regression tests for the 0.3.2 captured-MTP root causes found offline on M3.

Covers:
* real vLLM `idx_mapping` is int64 while the CERT=2 kernels consume int32;
* pinned decode graphs already sample/update, so a fallback wrapper must not
  sample/update a second time;
* `G_mega` must mirror `_prepare_decode_inputs`' `seq_lens = target - rejected`;
* in-place draft metadata must restore `token_to_req` and refresh indexer/Kimi
  packed decode fields (upstream PR #77292 semantics).
"""

from __future__ import annotations

import logging
import sys
import types
from types import SimpleNamespace
from typing import Any

import pytest
import torch

import spark_nemochonk.cert2_lmhead as cert2_mod
import spark_nemochonk.draft_depth as dd_mod
import spark_nemochonk.sm121_dsa as dsa_mod


def _full_mode() -> SimpleNamespace:
    return SimpleNamespace(name="FULL")


def _mega_spec() -> SimpleNamespace:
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
    spec._nemochonk_active_target_seq_lens = torch.tensor(
        [10, 20, 30, 0], dtype=torch.int32
    )
    spec._nemochonk_active_num_rejected = torch.tensor(
        [1, 3, 5, 0], dtype=torch.int32
    )
    spec._nemochonk_cg_decode_captures_sample = True
    seen: dict[str, list[int]] = {}
    replay_count = {"n": 0}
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
        replay_count["n"] += 1
        seen["seq_lens"] = spec.input_buffers.seq_lens[:2].tolist()
        seen["idx_mirror"] = spec._nemochonk_idx_mapping_i32[:2].tolist()
        seen["token_to_req"] = draft_token_to_req[:2].tolist()
        seen["decode_block_table"] = draft_decode.block_table[:2].flatten().tolist()
        seen["decode_indices"] = draft_decode.indices[:2].tolist()

    spec._nemochonk_mega_graphs = {(4, 2, 3, False): SimpleNamespace(replay=_replay)}
    spec.prefill_cudagraph_manager = SimpleNamespace(
        run_fullgraph=lambda desc: (_ for _ in ()).throw(
            AssertionError("G_mega hit must not replay the captured prefill graph")
        )
    )
    spec._seen = seen
    spec._replay_count = replay_count
    return spec


def test_gmega_int64_idx_mirror_and_rejected_seq_lens(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VLLM_NEMOCHONK_MTP_SHARED_CERT2", "1")
    monkeypatch.setenv("VLLM_NEMOCHONK_FUSED_MTP_MULTISTEP_GRAPH", "1")
    spec = _mega_spec()
    cert2_mod._install_speculator_cg_replay_wrappers(spec, ar_mod=None)
    desc = SimpleNamespace(num_reqs=2, num_tokens=8, cg_mode=_full_mode())

    with pytest.raises(cert2_mod._FusedMegaGraphDone):
        spec.prefill_cudagraph_manager.run_fullgraph(desc)

    assert spec._replay_count["n"] == 1
    # `G_mega` step 0 adds +1 itself, so the wrapper must seed target - rejected.
    assert spec._seen["seq_lens"] == [9, 17]
    # Rows 1.. use the int32 mirror, never the int64 high-zero half.
    assert spec._seen["idx_mirror"] == [1, 0]
    assert spec._nemochonk_idx_mapping_i32.dtype == torch.int32
    # Builder scratch fields must be restored before the captured graph reads them.
    assert spec._seen["token_to_req"] == [0, 1]
    assert spec._seen["decode_block_table"] == [5, 6, 7, 8]
    assert spec._seen["decode_indices"] == [0, 1]


def test_gmega_reuses_presynced_idx_mirror(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VLLM_NEMOCHONK_MTP_SHARED_CERT2", "1")
    monkeypatch.setenv("VLLM_NEMOCHONK_FUSED_MTP_MULTISTEP_GRAPH", "1")
    spec = _mega_spec()
    # `wrapped_spec_propose` already mirrored the live input batch before the
    # draft replays; a stale int64 `spec.idx_mapping` must not overwrite it.
    spec._nemochonk_idx_mapping_i32 = torch.tensor(
        [7, 3, -1, -1], dtype=torch.int32
    )
    spec._nemochonk_idx_mirror_presynced = True
    cert2_mod._install_speculator_cg_replay_wrappers(spec, ar_mod=None)
    desc = SimpleNamespace(num_reqs=2, num_tokens=8, cg_mode=_full_mode())

    with pytest.raises(cert2_mod._FusedMegaGraphDone):
        spec.prefill_cudagraph_manager.run_fullgraph(desc)

    assert spec._seen["idx_mirror"] == [7, 3]


def test_gmega_routes_shorter_earned_depth_graph(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_NEMOCHONK_MTP_SHARED_CERT2", "1")
    monkeypatch.setenv("VLLM_NEMOCHONK_FUSED_MTP_MULTISTEP_GRAPH", "1")
    spec = _mega_spec()
    spec._nemochonk_active_target_k = 2
    spec._nemochonk_mega_graphs = {
        (3, 2, 2, False): spec._nemochonk_mega_graphs[(4, 2, 3, False)]
    }
    cert2_mod._install_speculator_cg_replay_wrappers(spec, ar_mod=None)
    desc = SimpleNamespace(
        num_reqs=2,
        num_tokens=6,
        uniform_token_count=3,
        cg_mode=_full_mode(),
    )

    with pytest.raises(cert2_mod._FusedMegaGraphDone):
        spec.prefill_cudagraph_manager.run_fullgraph(desc)

    assert spec._replay_count["n"] == 1
    assert spec._seen["seq_lens"] == [9, 17]


@pytest.mark.parametrize(
    ("earned", "extra"),
    [
        ("0", {}),
        # Default earned draft depth can lower K=3 -> K=2 for batch 1..2.
        ("1", {(3, 1): (2,), (3, 2): (2,)}),
    ],
)
def test_gmega_plan_prunes_unreachable_shapes_and_k(
    monkeypatch: pytest.MonkeyPatch,
    earned: str,
    extra: dict[tuple[int, int], tuple[int, ...]],
) -> None:
    monkeypatch.setenv("VLLM_NEMOCHONK_EARNED_DRAFT_DEPTH", earned)

    def _desc(q: int, b: int) -> SimpleNamespace:
        return SimpleNamespace(uniform_token_count=q, num_reqs=b)

    def _table(q: int, captured: list[int]) -> list[SimpleNamespace]:
        # Pinned `_decode_descs` maps each request count to the smallest
        # captured graph that holds it.
        table: list[SimpleNamespace] = []
        for b in captured:
            table.extend([_desc(q, b)] * (b + 1 - len(table)))
        return table

    q3_shapes = [1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 14, 16, 18, 19, 20, 22, 24]
    decode_tables = {
        3: _table(3, q3_shapes),
        4: _table(4, [1, 2]),
    }
    dense_schedule = [0, 3, 3] + [2] * 22
    spec = SimpleNamespace(
        prefill_cudagraph_manager=SimpleNamespace(_decode_descs=decode_tables),
        max_num_reqs=24,
        num_speculative_steps=3,
        _nemochonk_dense_sd_schedule=dense_schedule,
    )
    # Includes every decode shape in the manager, plus token-keyed prefill
    # shapes that must never become G_mega captures.
    full_pf_keys = [
        *[(4, b) for b in (1, 2)],
        *[(3, b) for b in q3_shapes],
        (1, 1),
        (2, 24),
    ]
    plan = cert2_mod._plan_mega_capture_templates(
        spec, {key: None for key in full_pf_keys}, max_k=3
    )
    assert plan == {
        (4, 1): (3,),
        (4, 2): (3,),
        (3, 3): (2,),
        (3, 4): (2,),
        **{(3, b): (2,) for b in q3_shapes if b >= 3},
        **extra,
    }


def test_gmega_skips_token_keyed_prefill_descriptor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_NEMOCHONK_MTP_SHARED_CERT2", "1")
    monkeypatch.setenv("VLLM_NEMOCHONK_FUSED_MTP_MULTISTEP_GRAPH", "1")
    spec = _mega_spec()
    orig_calls: list[object] = []
    spec.prefill_cudagraph_manager = SimpleNamespace(
        run_fullgraph=lambda desc: orig_calls.append(desc)
    )
    cert2_mod._install_speculator_cg_replay_wrappers(spec, ar_mod=None)

    # Real pinned prefill descriptors carry `uniform_token_count=None`, even
    # when the token count happens to be divisible by the request count.
    token_keyed = SimpleNamespace(
        num_reqs=2,
        num_tokens=8,
        uniform_token_count=None,
        cg_mode=_full_mode(),
    )
    spec.prefill_cudagraph_manager.run_fullgraph(token_keyed)
    assert orig_calls == [token_keyed]
    assert spec._replay_count["n"] == 0

    uniform = SimpleNamespace(
        num_reqs=2,
        num_tokens=8,
        uniform_token_count=4,
        cg_mode=_full_mode(),
    )
    with pytest.raises(cert2_mod._FusedMegaGraphDone):
        spec.prefill_cudagraph_manager.run_fullgraph(uniform)
    assert spec._replay_count["n"] == 1
    assert orig_calls == [token_keyed]


def test_gmega_capture_plan_miss_is_logged_once(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("VLLM_NEMOCHONK_MTP_SHARED_CERT2", "1")
    monkeypatch.setenv("VLLM_NEMOCHONK_FUSED_MTP_MULTISTEP_GRAPH", "1")
    spec = _mega_spec()
    spec._nemochonk_mega_graphs = {}
    spec._nemochonk_fused_multistep_active = True
    orig_calls: list[object] = []
    spec.prefill_cudagraph_manager = SimpleNamespace(
        run_fullgraph=lambda desc: orig_calls.append(desc)
    )
    cert2_mod._install_speculator_cg_replay_wrappers(spec, ar_mod=None)
    desc = SimpleNamespace(
        num_reqs=2,
        num_tokens=8,
        uniform_token_count=4,
        cg_mode=_full_mode(),
    )

    with caplog.at_level(logging.WARNING, logger="spark_nemochonk.cert2_lmhead"):
        spec.prefill_cudagraph_manager.run_fullgraph(desc)
        spec.prefill_cudagraph_manager.run_fullgraph(desc)

    misses = [r for r in caplog.records if "G_mega miss" in r.getMessage()]
    assert len(misses) == 1
    assert "q_prev=4 b_pad=2 K=3" in misses[0].getMessage()
    assert len(orig_calls) == 2


def test_discover_decode_templates_accepts_only_uniform_q1() -> None:
    full = _full_mode()
    descs = [
        # Target-style uniform q=3 is not a one-token draft decode.
        SimpleNamespace(
            num_tokens=3,
            num_reqs=3,
            uniform_token_count=3,
            cg_mode=full,
        ),
        # Token-keyed prefill / varlen graph: no uniform query length.
        SimpleNamespace(
            num_tokens=3,
            num_reqs=3,
            uniform_token_count=None,
            cg_mode=full,
        ),
        SimpleNamespace(
            num_tokens=3,
            num_reqs=3,
            uniform_token_count=1,
            cg_mode=full,
        ),
    ]
    spec = SimpleNamespace(
        max_num_reqs=4,
        decode_cudagraph_manager=SimpleNamespace(_capture_descs={"FULL": descs}),
    )
    templates = cert2_mod._discover_full_decode_templates(spec)
    assert templates == {3: (None, full)}


def test_replay_arange_cache_is_reused_across_steps() -> None:
    spec = SimpleNamespace(max_num_reqs=8)
    template = torch.empty(1, dtype=torch.int32)
    first = cert2_mod._replay_arange_like(spec, template, 3)
    second = cert2_mod._replay_arange_like(spec, template, 4)
    assert first.data_ptr() == second.data_ptr()
    assert second.tolist() == [0, 1, 2, 3]

    int64 = cert2_mod._replay_arange_like(
        spec, torch.empty(1, dtype=torch.int64), 2
    )
    assert int64.dtype == torch.int64
    assert int64.tolist() == [0, 1]


def test_refresh_metadata_dedups_shared_layer_metadata() -> None:
    class CountingTensor(torch.Tensor):
        calls: list[str] = []

        @staticmethod
        def __new__(cls, data: torch.Tensor) -> "CountingTensor":
            return torch.Tensor._make_subclass(cls, data, False)

        def copy_(self, src: torch.Tensor, non_blocking: bool = False) -> Any:
            CountingTensor.calls.append("copy")
            return super().copy_(src, non_blocking)

        def fill_(self, value: Any) -> Any:
            CountingTensor.calls.append("fill")
            return super().fill_(value)

    meta = SimpleNamespace(
        token_to_req=CountingTensor(torch.zeros(4, dtype=torch.int32)),
        block_table=CountingTensor(
            torch.tensor([[5, 6], [7, 8]], dtype=torch.int32)
        ),
        decode=SimpleNamespace(
            block_table=CountingTensor(
                torch.full((2, 2), -1, dtype=torch.int32)
            ),
            indices=CountingTensor(torch.full((4,), -1, dtype=torch.int64)),
            per_req_decode_lens=CountingTensor(
                torch.zeros(2, dtype=torch.int32)
            ),
            decode_lens=CountingTensor(torch.zeros(2, dtype=torch.int32)),
        ),
    )
    class CountingAttnMeta(dict):
        values_calls: int = 0

        def values(self):
            CountingAttnMeta.values_calls += 1
            return super().values()

    # 92 layers share one object per attention group; all must collapse to
    # one refresh, and the alias scan should run only once.
    attn_meta = CountingAttnMeta({f"layer_{i}": meta for i in range(92)})
    spec = SimpleNamespace(
        max_num_reqs=4,
        _nemochonk_dec_meta_by_bpad={3: (attn_meta, None, None, 0)},
    )
    CountingTensor.calls.clear()
    cert2_mod._refresh_spec_draft_metadata_for_replay(spec, 3)

    assert CountingTensor.calls == ["copy", "copy", "copy", "fill", "fill"]
    assert meta.token_to_req[:3].tolist() == [0, 1, 2]
    assert meta.decode.indices[:3].tolist() == [0, 1, 2]
    assert meta.decode.block_table.tolist() == [[5, 6], [7, 8]]
    assert meta.decode.per_req_decode_lens.tolist() == [1, 1]
    assert meta.decode.decode_lens.tolist() == [1, 1]

    CountingTensor.calls.clear()
    cert2_mod._refresh_spec_draft_metadata_for_replay(spec, 3)
    assert CountingAttnMeta.values_calls == 1
    assert CountingTensor.calls == ["copy", "copy", "copy", "fill", "fill"]


def test_pinned_decode_graph_fallback_does_not_double_sample(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_NEMOCHONK_MTP_SHARED_CERT2", "1")
    monkeypatch.setenv("VLLM_NEMOCHONK_FUSED_MTP_MULTISTEP_GRAPH", "1")

    specs: list[SimpleNamespace] = []
    events: list[str] = []

    def _make_spec(*, captures_sample: bool) -> SimpleNamespace:
        spec = SimpleNamespace()
        spec._nemochonk_active_cert2_eligible = False
        spec._nemochonk_in_cg_capture = False
        spec._nemochonk_backbone_only_cg = True
        spec._nemochonk_cg_decode_captures_sample = captures_sample
        spec._nemochonk_active_num_reqs = 1
        spec._nemochonk_feedback_aliases_sample = True
        spec._nemochonk_sample_hs = torch.zeros((1, 4), dtype=torch.bfloat16)
        spec.sample_src_positions = torch.zeros((1,), dtype=torch.int64)
        spec.idx_mapping = torch.zeros((1,), dtype=torch.int64)
        spec.temperature = torch.ones((1,), dtype=torch.float32)
        spec.seeds = torch.zeros((1,), dtype=torch.int64)
        spec.current_draft_step = torch.zeros((1,), dtype=torch.int64)
        spec.draft_logits = None
        spec.draft_tokens = torch.zeros((1, 3), dtype=torch.int64)
        spec.hidden_states = torch.zeros((1, 4), dtype=torch.bfloat16)
        spec.input_buffers = SimpleNamespace()
        spec.max_model_len = 128
        spec.num_speculative_steps = 3
        spec.advance_draft_positions = True

        def _sample(*args: object, **kwargs: object) -> torch.Tensor:
            del args, kwargs
            events.append("sample")
            return torch.zeros((1,), dtype=torch.int64)

        spec.sample_draft = _sample
        spec.decode_cudagraph_manager = SimpleNamespace(
            run_fullgraph=lambda desc: events.append("graph")
        )
        specs.append(spec)
        return spec

    ar_mod = SimpleNamespace(
        update_draft_inputs=lambda *a, **k: events.append("update")
    )

    pinned = _make_spec(captures_sample=True)
    cert2_mod._install_speculator_cg_replay_wrappers(pinned, ar_mod=ar_mod)
    pinned.decode_cudagraph_manager.run_fullgraph(SimpleNamespace(cg_mode=_full_mode()))
    assert events == ["graph"]

    events.clear()
    legacy = _make_spec(captures_sample=False)
    cert2_mod._install_speculator_cg_replay_wrappers(legacy, ar_mod=ar_mod)
    legacy.decode_cudagraph_manager.run_fullgraph(SimpleNamespace(cg_mode=_full_mode()))
    assert events == ["graph", "sample", "update"]


def test_pinned_prefill_graph_replay_does_not_resample_draft0(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pinned prefill graphs capture `sample_draft`; replay must not re-sample it.

    `_nemochonk_sample_hs` is populated only while the graph is captured.  If
    the post-prefill eager tail runs on replay it overwrites the correctly
    sampled first draft token with one sampled from stale capture buffers,
    which collapsed shared-MTP acceptance to ~0% on hardware.
    """
    monkeypatch.setenv("VLLM_NEMOCHONK_MTP_SHARED_CERT2", "1")
    monkeypatch.setenv("VLLM_NEMOCHONK_FUSED_MTP_MULTISTEP_GRAPH", "1")

    events: list[str] = []

    def _make_spec(*, captures_sample: bool) -> SimpleNamespace:
        spec = SimpleNamespace()
        spec._nemochonk_active_cert2_eligible = False
        spec._nemochonk_in_cg_capture = False
        spec._nemochonk_in_fused_multistep_capture = False
        spec._nemochonk_backbone_only_cg = True
        spec._nemochonk_cg_decode_captures_sample = captures_sample
        spec._nemochonk_exact_upstream_decode = captures_sample
        spec._nemochonk_active_num_reqs = 1
        spec._nemochonk_feedback_aliases_sample = True
        spec._nemochonk_sample_hs = torch.full((1, 4), 9.0, dtype=torch.bfloat16)
        spec.sample_src_positions = torch.zeros((1,), dtype=torch.int64)
        spec.idx_mapping = torch.zeros((1,), dtype=torch.int64)
        spec.temperature = torch.ones((1,), dtype=torch.float32)
        spec.seeds = torch.zeros((1,), dtype=torch.int64)
        spec.current_draft_step = torch.zeros((1,), dtype=torch.int64)
        spec.draft_logits = None
        spec.draft_tokens = torch.zeros((1, 3), dtype=torch.int64)
        spec.hidden_states = torch.zeros((1, 4), dtype=torch.bfloat16)
        spec.input_buffers = SimpleNamespace()
        spec.max_model_len = 128
        spec.num_speculative_steps = 3
        spec.advance_draft_positions = True

        def _graph(desc: object) -> None:
            del desc
            events.append("graph")
            # The captured upstream `_prefill` samples token 0 in the graph.
            spec.draft_tokens[0, 0] = 7

        def _sample(*args: object, **kwargs: object) -> torch.Tensor:
            del args, kwargs
            events.append("sample")
            return torch.tensor([3], dtype=torch.int64)

        spec.sample_draft = _sample
        spec.prefill_cudagraph_manager = SimpleNamespace(run_fullgraph=_graph)
        return spec

    ar_mod = SimpleNamespace(
        update_draft_inputs=lambda *a, **k: events.append("update")
    )

    pinned = _make_spec(captures_sample=True)
    cert2_mod._install_speculator_cg_replay_wrappers(pinned, ar_mod=ar_mod)
    pinned.prefill_cudagraph_manager.run_fullgraph(SimpleNamespace())
    assert events == ["graph"]
    assert int(pinned.draft_tokens[0, 0]) == 7

    events.clear()
    legacy = _make_spec(captures_sample=False)
    cert2_mod._install_speculator_cg_replay_wrappers(legacy, ar_mod=ar_mod)
    legacy.prefill_cudagraph_manager.run_fullgraph(SimpleNamespace())
    assert events == ["graph", "sample"]
    assert int(legacy.draft_tokens[0, 0]) == 3


def _make_builder_cls(*, kimi: bool) -> type:
    class FakeSparseMQABuilder:
        dcp_size = 1

        def __init__(self) -> None:
            self.token_to_req_buffer = torch.zeros(8, dtype=torch.int32)

    if not kimi:
        return FakeSparseMQABuilder

    class FakeKimiBuilder:
        dcp_world_size = 1
        pcp_world_size = 1
        use_pcp = False
        compress_ratio = 1
        cp_kv_cache_interleave_size = 1

        def __init__(self) -> None:
            self.arange_buffer = torch.arange(8, dtype=torch.int32)
            self.kv_cache_spec = SimpleNamespace(block_size=64)
            self.slot_mapping_buffer = torch.zeros(8, dtype=torch.int64)
            self._build_calls: list[object] = []

        def build(
            self,
            common_prefix_len: int,
            common_attn_metadata: object,
            fast_build: bool = False,
        ) -> SimpleNamespace:
            del common_prefix_len, fast_build
            self._build_calls.append(common_attn_metadata)
            return SimpleNamespace(ok=True)

    return FakeKimiBuilder


def test_sparse_mqa_inplace_update_restores_token_to_req(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_NEMOCHONK_INPLACE_DRAFT_META", "1")
    builder_cls = _make_builder_cls(kimi=False)
    assert dsa_mod._patch_sparse_mqa_metadata_builder_cls(builder_cls) is True
    builder = builder_cls()
    assert builder.arange_buffer.tolist() == list(range(8))

    token_to_req = torch.tensor([7, 7, 7, 7], dtype=torch.int32)
    metadata = SimpleNamespace(
        num_actual_tokens=3,
        token_to_req=token_to_req,
        slot_mapping=torch.zeros(3, dtype=torch.int64),
        prefill=None,
    )
    builder.update_draft_decode_metadata(metadata)
    assert token_to_req.tolist() == [0, 1, 2, 7]


def test_indexer_inplace_refresh_and_kimi_slot_recompute(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_NEMOCHONK_INPLACE_DRAFT_META", "1")
    monkeypatch.setattr(dsa_mod, "_has_deep_gemm_runtime", lambda: False)

    calls: list[dict[str, object]] = []

    def _fake_compressed_slot_mapping(*args: object, **kwargs: object) -> torch.Tensor:
        calls.append({"args": args, "kwargs": kwargs})
        out = kwargs["out"]
        assert isinstance(out, torch.Tensor)
        out.fill_(123)
        return out

    # Fake the vLLM module chain on this vLLM-less M3 host.
    for name in (
        "vllm",
        "vllm.v1",
        "vllm.v1.attention",
        "vllm.v1.attention.backends",
        "vllm.v1.attention.backends.mla",
        "vllm.v1.attention.backends.mla.compressor_utils",
    ):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    compressor_mod = sys.modules["vllm.v1.attention.backends.mla.compressor_utils"]
    compressor_mod.get_compressed_slot_mapping = _fake_compressed_slot_mapping  # type: ignore[attr-defined]

    builder_cls = _make_builder_cls(kimi=True)
    assert dsa_mod._patch_indexer_metadata_builder_cls(builder_cls) is True
    builder = builder_cls()
    assert builder.supports_draft_decode_metadata_update is True

    input_slot_mapping = torch.tensor([11, 12, 13, 14], dtype=torch.int64)
    cam = SimpleNamespace(slot_mapping=input_slot_mapping)
    assert builder.build(0, cam).ok is True
    assert builder.input_slot_mapping is input_slot_mapping

    block_table = torch.tensor([[1, 2], [3, 4], [5, 6]], dtype=torch.int32)
    seq_lens = torch.tensor([10, 20, 30], dtype=torch.int32)
    decode = SimpleNamespace(
        seq_lens=torch.zeros((3, 1), dtype=torch.int32),
        block_table=torch.full((3, 2), -1, dtype=torch.int32),
        indices=torch.full((3,), -1, dtype=torch.int64),
        per_req_decode_lens=torch.zeros(3, dtype=torch.int32),
        decode_lens=torch.zeros(3, dtype=torch.int32),
        global_seq_lens=None,
    )
    slot_mapping = torch.full((3,), -7, dtype=torch.int64)
    metadata = SimpleNamespace(
        num_decode_tokens=3,
        num_decodes=3,
        seq_lens=seq_lens,
        block_table=block_table,
        slot_mapping=slot_mapping,
        decode=decode,
    )
    builder.update_draft_decode_metadata(metadata)

    assert decode.seq_lens[:, 0].tolist() == [10, 20, 30]
    assert decode.block_table.tolist() == block_table.tolist()
    assert decode.indices.tolist() == [0, 1, 2]
    assert decode.per_req_decode_lens.tolist() == [1, 1, 1]
    assert decode.decode_lens.tolist() == [1, 1, 1]
    assert slot_mapping.tolist() == [123, 123, 123]
    assert len(calls) == 1
    call = calls[0]
    args = call["args"]
    kwargs = call["kwargs"]
    assert args[0] == 3
    assert torch.equal(args[1], input_slot_mapping[:3])
    assert args[2].tolist() == [0, 1, 2, 3]
    assert torch.equal(args[3], seq_lens)
    assert torch.equal(args[4], block_table)
    assert args[5] == 64
    assert kwargs["compress_ratio"] == 1
    assert kwargs["out"].data_ptr() == slot_mapping.data_ptr()
    assert kwargs["dcp_world_size"] == 1


def test_eos_hook_fast_paths_skip_capture_query_and_eos_parsing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    class FakeAutoRegressiveSpeculator:
        def propose(self, *args: Any, **kwargs: Any) -> str:
            calls.append((args, kwargs))
            return "ok"

        def on_prefill_end(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs

        def sample_draft(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs

    for pkg_name in (
        "vllm",
        "vllm.v1",
        "vllm.v1.worker",
        "vllm.v1.worker.gpu",
        "vllm.v1.worker.gpu.spec_decode",
        "vllm.v1.worker.gpu.spec_decode.autoregressive",
    ):
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = []  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, pkg_name, pkg)
    mod = types.ModuleType(
        "vllm.v1.worker.gpu.spec_decode.autoregressive.speculator"
    )
    mod.AutoRegressiveSpeculator = FakeAutoRegressiveSpeculator  # type: ignore[attr-defined]
    monkeypatch.setitem(
        sys.modules,
        "vllm.v1.worker.gpu.spec_decode.autoregressive.speculator",
        mod,
    )
    monkeypatch.setattr(dd_mod, "_SPECULATOR_EOS_HOOK_INSTALLED", False)
    assert dd_mod.install_eos_draft_stop_hook() is True

    def _unexpected_eos_parse(*args: Any, **kwargs: Any) -> tuple[int, ...]:
        del args, kwargs
        raise AssertionError("EOS parsing must not run on an inactive fast path")

    monkeypatch.setattr(dd_mod, "_extract_speculator_eos_ids", _unexpected_eos_parse)
    monkeypatch.setenv("VLLM_NEMOCHONK_FUSED_MTP_MULTISTEP_GRAPH", "1")
    spec = FakeAutoRegressiveSpeculator()
    batch = SimpleNamespace(num_reqs=1)

    # Canonical Ring 1 config: EOS stop disabled.
    monkeypatch.setenv("VLLM_NEMOCHONK_EOS_DRAFT_STOP", "0")
    spec._nemochonk_fused_multistep_active = False
    spec._nemochonk_eos_state = {"stale": True}
    assert spec.propose(batch) == "ok"
    assert spec._nemochonk_eos_state is None
    assert calls == [((batch,), {})]

    # EOS enabled, but fused graphs own sampling/advancement.
    calls.clear()
    monkeypatch.setenv("VLLM_NEMOCHONK_EOS_DRAFT_STOP", "1")
    spec._nemochonk_fused_multistep_active = True
    spec._nemochonk_eos_state = {"stale": True}
    assert spec.propose(batch) == "ok"
    assert spec._nemochonk_eos_state is None
    assert calls == [((batch,), {})]


def test_gmega_preflight_failure_falls_back_before_any_state_mutation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A clean preflight miss may use upstream fallback; state must stay pristine."""
    monkeypatch.setenv("VLLM_NEMOCHONK_MTP_SHARED_CERT2", "1")
    monkeypatch.setenv("VLLM_NEMOCHONK_FUSED_MTP_MULTISTEP_GRAPH", "1")
    spec = _mega_spec()
    spec._nemochonk_active_num_rejected = None
    fallback_calls: list[Any] = []
    spec.prefill_cudagraph_manager = SimpleNamespace(
        run_fullgraph=lambda desc: (fallback_calls.append(desc), "fallback")[1]
    )
    cert2_mod._install_speculator_cg_replay_wrappers(spec, ar_mod=None)

    out = spec.prefill_cudagraph_manager.run_fullgraph(
        SimpleNamespace(num_reqs=2, num_tokens=8, cg_mode=_full_mode())
    )

    assert out == "fallback"
    assert len(fallback_calls) == 1
    assert spec._replay_count["n"] == 0
    assert spec.input_buffers.seq_lens[:2].tolist() == [99, 99]
    assert spec._nemochonk_dec_meta_by_bpad[2][0]["layer"].token_to_req.tolist() == [9, 9]


def test_gmega_refresh_failure_after_subtraction_refuses_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Once subtraction has written, a refresh failure must not fall through."""
    monkeypatch.setenv("VLLM_NEMOCHONK_MTP_SHARED_CERT2", "1")
    monkeypatch.setenv("VLLM_NEMOCHONK_FUSED_MTP_MULTISTEP_GRAPH", "1")
    spec = _mega_spec()
    fallback_calls: list[Any] = []
    spec.prefill_cudagraph_manager = SimpleNamespace(
        run_fullgraph=lambda desc: (fallback_calls.append(desc), "fallback")[1]
    )

    def _boom(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("injected refresh failure")

    monkeypatch.setattr(cert2_mod, "_refresh_spec_draft_metadata_for_replay", _boom)
    cert2_mod._install_speculator_cg_replay_wrappers(spec, ar_mod=None)
    with pytest.raises(RuntimeError, match="state preparation failed after mutation began"):
        spec.prefill_cudagraph_manager.run_fullgraph(
            SimpleNamespace(num_reqs=2, num_tokens=8, cg_mode=_full_mode())
        )

    assert fallback_calls == []
    assert spec._replay_count["n"] == 0
    # Proves mutation had already begun before the injected failure.
    assert spec.input_buffers.seq_lens[:2].tolist() == [9, 17]


def test_gmega_replay_failure_after_dispatch_refuses_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed graph replay may be partially advanced; never run fallback after it."""
    monkeypatch.setenv("VLLM_NEMOCHONK_MTP_SHARED_CERT2", "1")
    monkeypatch.setenv("VLLM_NEMOCHONK_FUSED_MTP_MULTISTEP_GRAPH", "1")
    spec = _mega_spec()
    fallback_calls: list[Any] = []
    spec.prefill_cudagraph_manager = SimpleNamespace(
        run_fullgraph=lambda desc: (fallback_calls.append(desc), "fallback")[1]
    )

    def _replay_boom() -> None:
        spec._replay_count["n"] += 1
        raise RuntimeError("injected graph replay failure")

    spec._nemochonk_mega_graphs[(4, 2, 3, False)] = SimpleNamespace(replay=_replay_boom)
    cert2_mod._install_speculator_cg_replay_wrappers(spec, ar_mod=None)
    with pytest.raises(RuntimeError, match="replay failed after dispatch began"):
        spec.prefill_cudagraph_manager.run_fullgraph(
            SimpleNamespace(num_reqs=2, num_tokens=8, cg_mode=_full_mode())
        )

    assert fallback_calls == []
    assert spec._replay_count["n"] == 1
    assert spec.input_buffers.seq_lens[:2].tolist() == [9, 17]
    assert spec._nemochonk_dec_meta_by_bpad[2][0]["layer"].token_to_req.tolist() == [0, 1]
