"""Regression guards for the 2026-12-31 Ring 1 morning repair defaults.

The overnight and morning arms on Ring 1 isolated three independent 0.3.1
regressions relative to the same-session 0.1.2 reference:

1. ``MTP_SHARED_CERT2=1`` collapsed MTP draft acceptance to ~0% even with the
   fused graph, freed BF16 lm-head, and CERT=2 head disabled.
2. The 18 MiB ``cudaLimitPersistingL2CacheSize`` reservation caused a 20-35%
   slowdown on its own, independent of the pin-consumer path.
3. The custom scalar-FP32 SM121 indexer score kernel caused a depth-scaling
   prefill regression (ctx_128k TTFT 145 s vs 75 s); TMA alone was not causal.

The canonical configuration now disables those three paths while preserving
TMA MoE off, the 0-ULP/bit-exact target contract, and the AOT indexer prologue.
"""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _canonical_env() -> dict[str, str]:
    doc = json.loads((REPO_ROOT / "config" / "cluster.json").read_text(encoding="utf-8"))
    env = doc["environment"]
    assert list(env.keys()) == sorted(env.keys())
    assert env["VLLM_HUMMING_BATCH_INVARIANT"] == "1"
    assert env["VLLM_NEMOCHONK_SM121_TMA_MOE_TC"] == "0"
    return env


def test_canonical_defaults_disable_regressing_paths() -> None:
    env = _canonical_env()
    assert env["VLLM_NEMOCHONK_MTP_SHARED_CERT2"] == "0"
    assert env["VLLM_NEMOCHONK_L2_PERSIST_LIMIT_MB"] == "0"
    assert env["VLLM_NEMOCHONK_L2_PIN_STREAMS"] == "0"
    assert env["VLLM_NEMOCHONK_SM121_INDEXER"] == "0"


def test_repair_keeps_supported_paths_and_prefill_prefetch() -> None:
    env = _canonical_env()
    # The L2 weight prefetch is a pre-existing 0.1.2 feature and remains on.
    assert env["VLLM_NEMOCHONK_L2_PREFETCH"] == "1"
    # The AOT indexer prologue and decode TMA paths remain available; disabling
    # only the custom score kernel is what restored long-context prefill.
    assert env["VLLM_NEMOCHONK_SM121_INDEXER_PROLOGUE"] == "1"
    assert env["VLLM_NEMOCHONK_SM121_TMA"] == "1"
    assert env["VLLM_NEMOCHONK_SM121_TMA_INDEXER"] == "1"
    assert env["VLLM_NEMOCHONK_SM121_INDEXER_TP_SHARD"] == "1"
    # Lossless target contract and title-row gates stay intact.
    assert env["VLLM_NEMOCHONK_BF12_TRUNK"] == "1"
    assert env["VLLM_NEMOCHONK_BF12_VERIFY"] == "1"
    assert env["VLLM_NEMOCHONK_CERT2_MAX_M"] == "64"
    assert env["VLLM_NEMOCHONK_SM121_TMA_MOE_TC"] == "0"
