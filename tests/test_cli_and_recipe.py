# SPDX-License-Identifier: Apache-2.0
"""Offline CLI, multi-shape recipe, and `sparknet.topology` validation tests."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import example_site  # noqa: E402
import kv_capacity  # noqa: E402
import recipe  # noqa: E402
from spark_nemochonk_cli import main as spark_main  # noqa: E402
from spark_nemochonk_cli.config import (  # noqa: E402
    configuration,
    expected_command,
    expected_environment,
)
from spark_nemochonk_cli.doctor import offline_problems  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def _ensure_example_node_maps() -> None:
    assert example_site.main() == 0


def test_all_recipe_shapes_resolve_with_zero_offline_problems() -> None:
    raw_recipe = json.loads((ROOT / "config" / "cluster.json").read_text(encoding="utf-8"))
    assert raw_recipe["default_shape"] == "tp3-triangle"
    shapes = sorted(raw_recipe["shapes"])
    assert "tp3-triangle" in shapes
    assert "tp3-triangle-4k" in shapes
    assert "tp4-ring" in shapes

    for shape_name in shapes:
        ns = type("Args", (), {"cluster_config": None, "shape": shape_name, "nodes_config": None})()
        cluster, nodes, upstreams = configuration(ns)
        errors, warnings = offline_problems(cluster, nodes, upstreams)
        assert errors == [], f"shape {shape_name} had errors: {errors}"
        assert warnings == [], f"shape {shape_name} had warnings: {warnings}"

        # Enforce fleet multimodal rule: --limit-mm-per-prompt is always "{}".
        args = cluster["serve_args"]
        idx = args.index("--limit-mm-per-prompt")
        assert args[idx + 1] == "{}"

        # Enforce spark_nemochonk 0.3.2 Wave-12 image, plugin activation & lossless env invariants.
        assert cluster["container"]["image"] == "spark-nemochonk:0.3.2"
        assert (
            cluster["container"]["expected_labels"][
                "local.spark-nemochonk.spark_nemochonk.version"
            ]
            == "0.3.2"
        )
        assert (
            cluster["container"]["expected_labels"][
                "local.spark-nemochonk.sparknet.tree"
            ]
            == "b0b7e7af830412b30c07bb52340aed065f59792f"
        )
        env0 = expected_environment(cluster, nodes["nodes"][0])
        assert env0["VLLM_PLUGINS"] == "spark_nemochonk"
        assert env0["VLLM_HUMMING_BATCH_INVARIANT"] == "1"
        assert env0["VLLM_NEMOCHONK_BF12_TRUNK"] == "1"
        assert env0["VLLM_NEMOCHONK_BF12_VERIFY"] == "1"
        assert env0["VLLM_NEMOCHONK_BF12_AOT_GEMV"] == "1"
        assert env0["VLLM_NEMOCHONK_BF12_AOT_GEMV_STREAM_L2"] == "1"
        assert env0["VLLM_NEMOCHONK_BF12_TC_GEMM"] == "1"
        assert env0["VLLM_NEMOCHONK_FUSED_ROCE_WIDERESIDUAL"] == "1"
        assert env0["VLLM_NEMOCHONK_L2_PREFETCH_MAX_TOKENS"] == "16"
        assert env0["VLLM_NEMOCHONK_CERT2_MAX_M"] == "64"
        assert env0["VLLM_NEMOCHONK_EARNED_DRAFT_DEPTH"] == "0"
        assert env0["VLLM_NEMOCHONK_EOS_DRAFT_STOP"] == "0"
        assert env0["VLLM_NEMOCHONK_BF12_W2_ZEROSKIP"] == "0"
        assert env0["VLLM_NEMOCHONK_L2_PREFETCH_WO_MB"] == "0"
        assert env0["VLLM_NEMOCHONK_FUSED_LATENT_MOE_UP"] == "1"
        assert env0["VLLM_NEMOCHONK_SM121_INDEXER_PROLOGUE"] == "1"
        assert env0["VLLM_NEMOCHONK_SM121_INDEXER_TP_SHARD"] == "1"
        assert env0["VLLM_NEMOCHONK_ZERO_SKIP_ACTIVE_TILE_MAX_ROWS"] == "256"
        # Wave-13 13B crossover: the real cluster-loaded config must keep the SIMT
        # threshold at 16 so M=17..48 dispatches to the TMA Tensor-Core path, not 48.
        assert env0["VLLM_NEMOCHONK_ZERO_SKIP_ROWS"] == "16"
        assert env0["VLLM_NEMOCHONK_ZERO_SKIP_TC_FC2"] == "1"
        assert raw_recipe["environment"]["VLLM_NEMOCHONK_ZERO_SKIP_ROWS"] == "16"
        # Wave-13 13A/13D flags that previously defaulted to 1 only in code must be explicit:
        assert env0["VLLM_NEMOCHONK_AOT_LOCAL_WIDERESIDUAL"] == "1"
        assert env0["VLLM_NEMOCHONK_FUSED_TRUNK_PROLOGUE"] == "1"
        assert env0["VLLM_NEMOCHONK_CERT2_LOCAL_ARGMAX"] == "1"
        assert env0["VLLM_NEMOCHONK_SM121_TMA_CERT2"] == "1"
        assert env0["VLLM_NEMOCHONK_CERT2_SPARSE_RESET"] == "1"
        assert env0["VLLM_NEMOCHONK_INPLACE_DRAFT_META"] == "1"
        assert env0["VLLM_NEMOCHONK_MTP_SHARED_CERT2"] == "1"
        assert env0["VLLM_NEMOCHONK_DEEP_PROMPT_PACING"] == "1"
        assert env0["VLLM_NEMOCHONK_TRIM_PADDED_MOE"] == "1"
        assert env0["VLLM_NEMOCHONK_DIRECT_SHARD_LOAD"] == "1"
        assert env0["VLLM_NEMOCHONK_BF12_VIT"] == "1"
        assert env0["VLLM_NEMOCHONK_L2_PERSIST_LIMIT_MB"] == "18"
        assert env0["VLLM_NEMOCHONK_L2_PIN_STREAMS"] == "1"
        assert env0["VLLM_NEMOCHONK_L2_PIN_STREAMS_MAX_M"] == "48"
        assert env0["VLLM_NEMOCHONK_MOE_DOORBELL_FIRST"] == "1"
        assert env0["VLLM_NEMOCHONK_SP_RESIDUAL_MIN_TOKENS"] == "512"
        assert env0["VLLM_NEMOCHONK_SP_RESIDUAL_PREFILL"] == "1"
        assert env0["VLLM_NEMOCHONK_SP_RS_MODE"] == "sparknet_0ulp"
        assert "VLLM_ML5_TRUNK" not in env0  # Never enable lossy MXFP8 trunk!
        assert "VLLM_ML5_DENSE_DECODE_BITS" not in env0  # Never enable lossy 6-bit shadow trunk!


def test_tp3_triangle_sparknet_roce_rendering_and_worker_headless() -> None:
    ns = type("Args", (), {"cluster_config": None, "shape": "tp3-triangle", "nodes_config": None})()
    cluster, nodes, _ = configuration(ns)
    by_rank = {n["rank"]: n for n in nodes["nodes"]}

    env_head = expected_environment(cluster, by_rank[0])
    env_w1 = expected_environment(cluster, by_rank[1])
    assert env_head["SPARKNET_ROCE_TOPOLOGY"] == "direct"
    assert "SPARKNET_ROCE_PEER_HCAS" in env_head
    assert "SPARKNET_ROCE_SUBNETS" in env_head
    assert env_head["NCCL_IB_HCA"].startswith("=")
    assert env_w1["SPARKNET_ROCE_TOPOLOGY"] == "direct"

    cmd_head = expected_command(cluster, by_rank[0])
    cmd_w1 = expected_command(cluster, by_rank[1])
    assert "--headless" not in cmd_head
    assert "--headless" in cmd_w1
    assert cmd_head[cmd_head.index("--tensor-parallel-size") + 1] == "3"
    assert cmd_head[cmd_head.index("--nnodes") + 1] == "3"


def test_kv_capacity_tp3_exceeds_one_million_tokens() -> None:
    raw_recipe = json.loads((ROOT / "config" / "cluster.json").read_text(encoding="utf-8"))
    tri_sizing = recipe.resolve(raw_recipe, "tp3-triangle")["sizing"]
    assert tri_sizing["kv_cache_memory_bytes"] == 12884901888
    assert tri_sizing["max_num_seqs"] == 24
    assert tri_sizing["max_model_len"] == 1048576

    cap_tri = kv_capacity.estimate_capacity(
        tri_sizing["kv_cache_memory_bytes"],
        tp_size=3,
        max_num_seqs=tri_sizing["max_num_seqs"],
        max_model_len=tri_sizing["max_model_len"],
    )
    assert cap_tri["approx_token_capacity"] > 1_048_576
    assert cap_tri["full_max_len_contexts"] >= 1.30

    tri_4k_sizing = recipe.resolve(raw_recipe, "tp3-triangle-4k")["sizing"]
    assert tri_4k_sizing["kv_cache_memory_bytes"] == 11274289152
    assert tri_4k_sizing["max_model_len"] == 1048576
    cap_4k = kv_capacity.estimate_capacity(
        tri_4k_sizing["kv_cache_memory_bytes"],
        tp_size=3,
        max_num_seqs=tri_4k_sizing["max_num_seqs"],
        max_model_len=tri_4k_sizing["max_model_len"],
    )
    assert cap_4k["approx_token_capacity"] > 1_048_576
    assert cap_4k["full_max_len_contexts"] >= 1.15


def test_bin_spark_cli_commands(capsys: pytest.CaptureFixture[str]) -> None:
    assert spark_main(["doctor"]) == 0
    out_doc = capsys.readouterr().out
    assert "shape=tp3-triangle" in out_doc
    assert "doctor OK" in out_doc

    assert spark_main(["--shape", "tp4-ring", "doctor"]) == 0
    out_tp4 = capsys.readouterr().out
    assert "shape=tp4-ring" in out_tp4
    assert "doctor OK" in out_tp4

    ns = type("Args", (), {"cluster_config": None, "shape": "tp3-triangle", "nodes_config": None})()
    _, nodes, _ = configuration(ns)
    by_rank = {n["rank"]: n for n in nodes["nodes"]}

    assert spark_main(["render", by_rank[0]["name"]]) == 0
    rendered_head = capsys.readouterr().out
    assert "docker run -d --name spark-nemochonk" in rendered_head
    assert "--tensor-parallel-size 3" in rendered_head

    assert spark_main(["render", by_rank[1]["name"]]) == 0
    rendered_worker = capsys.readouterr().out
    assert "--headless" in rendered_worker

    assert spark_main(["build", "check"]) == 0
    assert "build check OK" in capsys.readouterr().out

    # Also test executing bin/spark as a subprocess entrypoint.
    proc = subprocess.run(
        [sys.executable, str(ROOT / "bin" / "spark"), "site", "shape"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "tp3-triangle" in proc.stdout
