# SPDX-License-Identifier: Apache-2.0
"""Consolidated `spark-nemochonk 0.3.2` (Wave 13: Lanes 13A + 13B + 13D) integration gate.

Covers the cross-cutting Wave-13 candidate contract that the per-lane suites do not:
1. Consistent `0.3.2` version/build integration across `pyproject.toml`, `__version__`,
   `docker/Dockerfile`, `config/cluster.json`, `upstreams.lock.json`, the plugin docstring,
   and every `probe_sm121_wave*.py` self-test report field.
2. Wave-13 `config/cluster.json` environment flags, resolved through the real CLI recipe for
   every shape: `VLLM_NEMOCHONK_ZERO_SKIP_ROWS="16"` (so M=17..48 reaches the 13B TMA TC
   crossover; 48 would silently disable it) plus explicit sorted entries for the 13A/13D flags
   that previously defaulted to 1 only in code.
3. Real cluster-loaded flag values drive the code paths (`zero_skip`, `fused_roce_wideresidual`,
   `cert2_lmhead`) and match the unchanged in-code defaults.
4. `docker/Dockerfile` fail-fast ABI/symbol checks for `zs_p1_feature_version() == 5`,
   13A `frwr ABI v5` symbols, and 13D `cert2 ABI v4` symbols; the embedded Python verification
   heredoc must parse as valid Python.
"""

from __future__ import annotations

import ast
import contextlib
import io
import json
import os
from pathlib import Path
import re
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PKG_ROOT = REPO_ROOT / "packages" / "spark_nemochonk"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (str(REPO_ROOT), str(PKG_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import example_site  # noqa: E402
import spark_nemochonk  # noqa: E402
from spark_nemochonk import cert2_lmhead as cert2_mod  # noqa: E402
from spark_nemochonk import fused_roce_wideresidual as frwr_mod  # noqa: E402
from spark_nemochonk import zero_skip as zs_mod  # noqa: E402
from spark_nemochonk.plugin import register as plugin_register  # noqa: E402
from spark_nemochonk_cli.config import (  # noqa: E402
    configuration as cluster_configuration,
    expected_environment,
)

WAVE13_ENV = {
    # 13A (frwr ABI v5) active flags:
    "VLLM_NEMOCHONK_AOT_LOCAL_WIDERESIDUAL": "1",
    "VLLM_NEMOCHONK_FUSED_TRUNK_PROLOGUE": "1",
    "VLLM_NEMOCHONK_FUSED_ROCE_WIDERESIDUAL": "1",
    # Repaired Ring 1 default: the 18 MiB persisting-L2 reservation/pinning
    # caused the 20-35% slowdown; 13A's local WideResidual does not require it.
    "VLLM_NEMOCHONK_L2_PERSIST_LIMIT_MB": "0",
    "VLLM_NEMOCHONK_L2_PIN_STREAMS": "0",
    "VLLM_NEMOCHONK_L2_PIN_STREAMS_MAX_M": "48",
    # 13B (zs_p1 feature v5) active flags:
    "VLLM_NEMOCHONK_ZERO_SKIP_ROWS": "16",
    "VLLM_NEMOCHONK_ZERO_SKIP_TC_FC2": "1",
    "VLLM_NEMOCHONK_ZERO_SKIP_ACTIVE_TILE_MAX_ROWS": "256",
    "VLLM_NEMOCHONK_ZERO_SKIP_SHARED_W2_MIN_M": "2",
    "VLLM_NEMOCHONK_SM121_TMA": "1",
    # Safety invariant: TMA MoE stays off (unresolved M=2048 hang); the 13B
    # TMA TC crossover is exercised explicitly in its lane suite, not shipped.
    "VLLM_NEMOCHONK_SM121_TMA_MOE_TC": "0",
    # 13D (cert2 ABI v4) active flags:
    "VLLM_NEMOCHONK_CERT2_LOCAL_ARGMAX": "1",
    "VLLM_NEMOCHONK_CERT2_FUSED_PIPELINE": "1",
    "VLLM_NEMOCHONK_CERT2_MAX_SURVIVORS": "1024",
    "VLLM_NEMOCHONK_CERT2_MAX_M": "64",
    "VLLM_NEMOCHONK_SM121_TMA_CERT2": "1",
    "VLLM_NEMOCHONK_FUSED_MTP_MULTISTEP_GRAPH": "1",
    # Repaired Ring 1 default: shared CERT=2 MTP is slower than shared-off.
    "VLLM_NEMOCHONK_MTP_SHARED_CERT2": "0",
}


def _resolved_cluster(shape: str = "tp3-triangle"):
    with contextlib.redirect_stdout(io.StringIO()):
        assert example_site.main() == 0
    args = type(
        "ClusterArgs",
        (),
        {"cluster_config": None, "shape": shape, "nodes_config": None},
    )()
    cluster, nodes, upstreams = cluster_configuration(args)
    return cluster, nodes, upstreams, expected_environment(cluster, nodes["nodes"][0])


def test_032_version_cluster_upstreams_dockerfile_and_probe_integration() -> None:
    # 1. Package version lock-step.
    assert spark_nemochonk.__version__ == "0.3.2"
    pyproject = (PKG_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'version = "0.3.2"' in pyproject

    # 2. `config/cluster.json`: image/label + strictly sorted environment + Wave-13 flags.
    raw_cluster = json.loads(
        (REPO_ROOT / "config" / "cluster.json").read_text(encoding="utf-8")
    )
    assert raw_cluster["container"]["image"] == "spark-nemochonk:0.3.2"
    assert (
        raw_cluster["container"]["expected_labels"][
            "local.spark-nemochonk.spark_nemochonk.version"
        ]
        == "0.3.2"
    )
    env = raw_cluster["environment"]
    assert list(env.keys()) == sorted(env.keys()), "environment keys must stay sorted"
    for key, expected in WAVE13_ENV.items():
        assert env.get(key) == expected, (
            f"config/cluster.json environment[{key!r}] == {env.get(key)!r}, expected {expected!r}"
        )
    assert env["VLLM_NEMOCHONK_ZERO_SKIP_ROWS"] != "48", (
        "48 would route M=17..48 to SIMT and disable the 13B TMA TC crossover"
    )

    # The real CLI recipe resolves the same flags for every shape and every node.
    for shape in sorted(raw_cluster["shapes"]):
        cluster, nodes, _upstreams, cluster_env = _resolved_cluster(shape)
        for key, expected in WAVE13_ENV.items():
            assert cluster_env.get(key) == expected, (
                f"shape {shape}: resolved env[{key!r}] == {cluster_env.get(key)!r}, "
                f"expected {expected!r}"
            )
        assert cluster_env["VLLM_PLUGINS"] == "spark_nemochonk"
        assert cluster_env["VLLM_HUMMING_BATCH_INVARIANT"] == "1"
        assert "VLLM_ML5_TRUNK" not in cluster_env
        assert "VLLM_ML5_DENSE_DECODE_BITS" not in cluster_env

    # 3. `upstreams.lock.json`: 0.3.2 local metadata + untouched external revisions/digests.
    upstreams = json.loads(
        (REPO_ROOT / "upstreams.lock.json").read_text(encoding="utf-8")
    )
    assert upstreams["generated_from_baseline"] == "spark-nemochonk-0.3.2"
    local = upstreams["sources"]["spark_nemochonk"]
    assert local["version"] == "0.3.2"
    assert "Wave-13" in local["role"]
    assert "frwr ABI v5" in local["role"]
    assert "ABI v4" in local["role"]
    assert "zs_p1_feature_version() == 5" in local["role"]
    assert upstreams["sources"]["nccl"]["revision"] == "12df1a11afad322be5a204a2db890161cbf8131d"
    assert upstreams["sources"]["nccl"]["expected_tree"] == "bae6b6ad4d6c885814fc36115821dbd5232c4217"
    assert upstreams["sources"]["sparknet"]["revision"] == "6838c9b796f3ad38044fdf71eb7baf6b8021b04f"
    assert upstreams["sources"]["sparknet"]["expected_tree"] == "b0b7e7af830412b30c07bb52340aed065f59792f"
    assert upstreams["sources"]["tilelang"]["revision"] == "640fdcae3cd93620e5fcf98d36ee0ef7e17ae1f1"
    assert upstreams["sources"]["b12x"]["revision"] == "84fa0d61"
    labels = raw_cluster["container"]["expected_labels"]
    assert labels["local.spark-nemochonk.nccl.tree"] == upstreams["sources"]["nccl"]["expected_tree"]
    assert labels["local.spark-nemochonk.sparknet.revision"] == upstreams["sources"]["sparknet"]["revision"]
    assert labels["local.spark-nemochonk.sparknet.tree"] == upstreams["sources"]["sparknet"]["expected_tree"]
    assert labels["local.spark-nemochonk.tilelang.revision"] == upstreams["sources"]["tilelang"]["revision"]
    assert labels["local.spark-nemochonk.b12x.revision"] == upstreams["sources"]["b12x"]["revision"]

    # 4. `docker/Dockerfile`: version ARG/print + Wave-13 fail-fast ABI/symbol gates.
    dockerfile = (REPO_ROOT / "docker" / "Dockerfile").read_text(encoding="utf-8")
    assert "ARG SPARK_NEMOCHONK_VERSION=0.3.2" in dockerfile
    assert 'print("spark-nemochonk 0.3.2 runtime image verification passed")' in dockerfile
    for snippet in (
        'assert zskip.zs_abi_version() == 3, "libzskip ABI mismatch"',
        'assert zskip.zs_p1_feature_version() == 5,',
        'assert zskip.zs_has_sm121_tma() == 1,',
        "zs_tc_pigeonhole_tiles",
        "zs_tc_meta_inter_bytes",
        "zs_tc_route_out_bytes",
        'assert cert2.cert2_abi_version() == 4, "libcert2_lmhead ABI mismatch"',
        'assert cert2.cert2_has_sm121_tma() == 1,',
        "cert2_pack_weights_v4",
        "cert2_pack_wmeta4_from_planar",
        "cert2_quant_act_and_screen_v4",
        "cert2_local_argmax_bf12_v4",
        "cert2_reduce_rank_argmax_v4",
        'assert frwr.frwr_abi_version() == 5, "libfused_roce_wideresidual ABI mismatch"',
        "frwr_local_wideresidual_h5632_launch",
        "trunk_roce_seed_wideresidual_h5632_launch",
        "trunk_roce_seed_wideresidual_h5632_consumer_launch",
    ):
        assert snippet in dockerfile, f"Dockerfile missing Wave-13 fail-fast snippet {snippet!r}"

    # 4B. Every embedded `python3 - <<'PY'` verification block must be valid Python.
    heredocs = re.findall(r"python3 - <<'PY'\n(.*?)\nPY\b", dockerfile, re.S)
    assert heredocs, "Dockerfile verification heredoc not found"
    for idx, source in enumerate(heredocs):
        ast.parse(source, filename=f"Dockerfile-heredoc-{idx}")

    # 5. Plugin strings/docstring reflect the 0.3.2 Wave-13 candidate.
    doc = plugin_register.__doc__ or ""
    assert "Spark NemoChonk 0.3.2 Wave-1..13" in doc
    assert "frwr ABI v5" in doc
    assert "ABI v4" in doc
    assert "P1 feature v5" in doc

    # 6. Every Wave-1..12 probe self-test reports the current candidate version.
    probes = sorted((REPO_ROOT / "scripts").glob("probe_sm121_wave*.py"))
    assert len(probes) >= 12
    stale = "0.3." + "1"
    versioned_probes = 0
    for probe in probes:
        text = probe.read_text(encoding="utf-8")
        assert stale not in text, f"{probe.name} still reports stale {stale}"
        if '"version": "0.3.' in text:
            versioned_probes += 1
            assert "0.3.2" in text, f"{probe.name} has no 0.3.2 self-test version"
    assert versioned_probes >= 11, f"only {versioned_probes} probes carry self-test version fields"


def test_032_real_cluster_env_drives_wave13_flags_and_matches_code_defaults() -> None:
    _cluster, _nodes, _upstreams, cluster_env = _resolved_cluster("tp3-triangle")
    # Real cluster-loaded environment drives the active Wave-13 code paths.
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("VLLM_ML5_ZERO_SKIP_ROWS", "48")  # legacy alias must not override NEMOCHONK
        for key, value in cluster_env.items():
            mp.setenv(key, value)
        assert zs_mod.zero_skip_max_rows() == 16
        assert zs_mod.is_zero_skip_tc_fc2_enabled() is True
        assert zs_mod.is_sm121_tma_moe_tc_enabled() is False
        assert frwr_mod.is_aot_local_wideresidual_enabled() is True
        assert frwr_mod.is_fused_trunk_prologue_enabled() is True
        assert cert2_mod.is_cert2_local_argmax_enabled() is True
        assert cert2_mod.is_sm121_tma_cert2_enabled() is True

    # The explicit config values must equal the unchanged in-code defaults.
    unset_keys = (
        "VLLM_NEMOCHONK_ZERO_SKIP_ROWS",
        "VLLM_ML5_ZERO_SKIP_ROWS",
        "VLLM_NEMOCHONK_ZERO_SKIP_TC_FC2",
        "VLLM_NEMOCHONK_SM121_TMA",
        "VLLM_NEMOCHONK_SM121_TMA_MOE_TC",
        "VLLM_NEMOCHONK_SM121_TMA_CERT2",
        "VLLM_NEMOCHONK_AOT_LOCAL_WIDERESIDUAL",
        "VLLM_NEMOCHONK_FUSED_TRUNK_PROLOGUE",
        "VLLM_NEMOCHONK_CERT2_LOCAL_ARGMAX",
    )
    with pytest.MonkeyPatch.context() as mp:
        for key in unset_keys:
            mp.delenv(key, raising=False)
        assert zs_mod.zero_skip_max_rows() == 16
        assert zs_mod.is_zero_skip_tc_fc2_enabled() is True
        # In-code default falls back to `SM121_TMA=1`; canonical config pins
        # the unresolved TMA MoE safety gate off explicitly.
        assert zs_mod.is_sm121_tma_moe_tc_enabled() is True
        assert frwr_mod.is_aot_local_wideresidual_enabled() is True
        assert frwr_mod.is_fused_trunk_prologue_enabled() is True
        assert cert2_mod.is_cert2_local_argmax_enabled() is True
        assert cert2_mod.is_sm121_tma_cert2_enabled() is True


def test_032_no_stale_031_on_current_candidate_surfaces() -> None:
    stale = "0.3." + "1"
    surfaces = (
        list((REPO_ROOT / "tests").glob("*.py"))
        + list((REPO_ROOT / "scripts").glob("probe_sm121_wave*.py"))
        + list((PKG_ROOT / "spark_nemochonk").glob("*.py"))
        + [
            PKG_ROOT / "pyproject.toml",
            REPO_ROOT / "docker" / "Dockerfile",
            REPO_ROOT / "config" / "cluster.json",
            REPO_ROOT / "upstreams.lock.json",
        ]
    )
    offenders = []
    for path in surfaces:
        if path.name == Path(__file__).name:
            continue
        if stale in path.read_text(encoding="utf-8", errors="replace"):
            offenders.append(str(path.relative_to(REPO_ROOT)))
    assert not offenders, f"stale {stale} references in current candidate surfaces: {offenders}"
