#!/usr/bin/env python3
"""Generate ignored candidate-arm configs for the overnight Ring 1 experiments.

Only environment values differ from config/cluster.json. The canonical config is
never modified. Each generated file is git-ignored by `*.local.json`.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

ARMS: dict[str, dict[str, str]] = {
    # Diagnostic baseline: canonical repaired candidate plus a debug-only live
    # MTP storage/alias manifest written under the persistent /cache mount.
    "a0diag": {
        "VLLM_NEMOCHONK_MTP_STORAGE_MANIFEST": "/cache/mtp-manifest-a0",
    },
    "spoff": {
        "VLLM_NEMOCHONK_SP_RESIDUAL_PREFILL": "0",
    },
    "spoff_nooverlap": {
        "VLLM_NEMOCHONK_SP_RESIDUAL_PREFILL": "0",
        "VLLM_NEMOCHONK_SP_MOE_OVERLAP": "0",
    },
    "l2pinoff": {
        "VLLM_NEMOCHONK_L2_PERSIST_LIMIT_MB": "0",
        "VLLM_NEMOCHONK_L2_PIN_STREAMS": "0",
    },
    "l2off": {
        "VLLM_NEMOCHONK_L2_PERSIST_LIMIT_MB": "0",
        "VLLM_NEMOCHONK_L2_PIN_STREAMS": "0",
        "VLLM_NEMOCHONK_L2_PREFETCH": "0",
    },
    "cert2m4": {
        "VLLM_NEMOCHONK_CERT2_MAX_M": "4",
    },
    "sharedoff": {
        "VLLM_NEMOCHONK_MTP_SHARED_CERT2": "0",
    },
    # Diagnostic matrix (shared MTP path split). See the 0.3.1 root-cause plan.
    "fusedoff": {
        "VLLM_NEMOCHONK_FUSED_MTP_MULTISTEP_GRAPH": "0",
    },
    "inplaceoff": {
        "VLLM_NEMOCHONK_INPLACE_DRAFT_META": "0",
    },
    "prologueoff": {
        "VLLM_NEMOCHONK_MTP_FUSED_PROLOGUE": "0",
    },
    "mtpalloff": {
        "VLLM_NEMOCHONK_MTP_SHARED_CERT2": "0",
        "VLLM_NEMOCHONK_FUSED_MTP_MULTISTEP_GRAPH": "0",
        "VLLM_NEMOCHONK_INPLACE_DRAFT_META": "0",
    },
    # Performance-isolation arms on the MTP-shared-disabled base (functional).
    # Shared path kept on, but refuse to free the BF16 lm_head duplicate. Tests
    # whether draft sampling is reading the freed BF16 weight instead of the
    # packed BF12+CERT2 head.
    "shared_freeoff": {
        "VLLM_NEMOCHONK_FREE_BF16_LM_HEAD": "0",
    },
    "shared_lmheadoff": {
        "VLLM_NEMOCHONK_LM_HEAD_CERT2": "0",
    },
    "sharedoff_spoff": {
        "VLLM_NEMOCHONK_MTP_SHARED_CERT2": "0",
        "VLLM_NEMOCHONK_SP_RESIDUAL_PREFILL": "0",
    },
    "sharedoff_l2pinoff": {
        "VLLM_NEMOCHONK_MTP_SHARED_CERT2": "0",
        "VLLM_NEMOCHONK_L2_PERSIST_LIMIT_MB": "0",
        "VLLM_NEMOCHONK_L2_PIN_STREAMS": "0",
    },
    "sharedoff_l2off": {
        "VLLM_NEMOCHONK_MTP_SHARED_CERT2": "0",
        "VLLM_NEMOCHONK_L2_PERSIST_LIMIT_MB": "0",
        "VLLM_NEMOCHONK_L2_PIN_STREAMS": "0",
        "VLLM_NEMOCHONK_L2_PREFETCH": "0",
    },
    "sharedoff_cert2m4": {
        "VLLM_NEMOCHONK_MTP_SHARED_CERT2": "0",
        "VLLM_NEMOCHONK_CERT2_MAX_M": "4",
    },
    # Post-repair arm: keep L2 reservation/pinning and the SM121 score kernel
    # off, but re-enable the shared target lm_head to validate the prefill-graph
    # re-sample fix found after the morning window.
    "repair_sharedon": {
        "VLLM_NEMOCHONK_L2_PERSIST_LIMIT_MB": "0",
        "VLLM_NEMOCHONK_L2_PIN_STREAMS": "0",
        "VLLM_NEMOCHONK_SM121_INDEXER": "0",
        "VLLM_NEMOCHONK_MTP_SHARED_CERT2": "1",
    },
    "sharedoff_l2pinoff_scoreoff": {
        "VLLM_NEMOCHONK_MTP_SHARED_CERT2": "0",
        "VLLM_NEMOCHONK_L2_PERSIST_LIMIT_MB": "0",
        "VLLM_NEMOCHONK_L2_PIN_STREAMS": "0",
        "VLLM_NEMOCHONK_SM121_INDEXER": "0",
    },
    "sharedoff_l2pinoff_tmaidxoff": {
        "VLLM_NEMOCHONK_MTP_SHARED_CERT2": "0",
        "VLLM_NEMOCHONK_L2_PERSIST_LIMIT_MB": "0",
        "VLLM_NEMOCHONK_L2_PIN_STREAMS": "0",
        "VLLM_NEMOCHONK_SM121_TMA_INDEXER": "0",
    },
    "sharedoff_l2persist0": {
        "VLLM_NEMOCHONK_MTP_SHARED_CERT2": "0",
        "VLLM_NEMOCHONK_L2_PERSIST_LIMIT_MB": "0",
    },
    "sharedoff_l2pinmax0": {
        "VLLM_NEMOCHONK_MTP_SHARED_CERT2": "0",
        "VLLM_NEMOCHONK_L2_PIN_STREAMS_MAX_M": "0",
    },
    "sharedoff_l2pinoff_indexeroff": {
        "VLLM_NEMOCHONK_MTP_SHARED_CERT2": "0",
        "VLLM_NEMOCHONK_L2_PERSIST_LIMIT_MB": "0",
        "VLLM_NEMOCHONK_L2_PIN_STREAMS": "0",
        "VLLM_NEMOCHONK_SM121_INDEXER": "0",
        "VLLM_NEMOCHONK_SM121_INDEXER_PROLOGUE": "0",
        "VLLM_NEMOCHONK_SM121_INDEXER_TP_SHARD": "0",
        "VLLM_NEMOCHONK_SM121_TMA_INDEXER": "0",
    },
    "sharedoff_l2pinoff_cert2m4": {
        "VLLM_NEMOCHONK_MTP_SHARED_CERT2": "0",
        "VLLM_NEMOCHONK_L2_PERSIST_LIMIT_MB": "0",
        "VLLM_NEMOCHONK_L2_PIN_STREAMS": "0",
        "VLLM_NEMOCHONK_CERT2_MAX_M": "4",
    },
    "sharedoff_l2pinoff_spoff": {
        "VLLM_NEMOCHONK_MTP_SHARED_CERT2": "0",
        "VLLM_NEMOCHONK_L2_PERSIST_LIMIT_MB": "0",
        "VLLM_NEMOCHONK_L2_PIN_STREAMS": "0",
        "VLLM_NEMOCHONK_SP_RESIDUAL_PREFILL": "0",
    },
    "sharedoff_spoff_l2pinoff": {
        "VLLM_NEMOCHONK_MTP_SHARED_CERT2": "0",
        "VLLM_NEMOCHONK_SP_RESIDUAL_PREFILL": "0",
        "VLLM_NEMOCHONK_L2_PERSIST_LIMIT_MB": "0",
        "VLLM_NEMOCHONK_L2_PIN_STREAMS": "0",
    },
    "spoff_l2pinoff": {
        "VLLM_NEMOCHONK_SP_RESIDUAL_PREFILL": "0",
        "VLLM_NEMOCHONK_L2_PERSIST_LIMIT_MB": "0",
        "VLLM_NEMOCHONK_L2_PIN_STREAMS": "0",
    },
    "spoff_cert2m4": {
        "VLLM_NEMOCHONK_SP_RESIDUAL_PREFILL": "0",
        "VLLM_NEMOCHONK_CERT2_MAX_M": "4",
    },
}


def main() -> int:
    src = ROOT / "config" / "cluster.json"
    canonical_bytes = src.read_bytes()
    canonical = json.loads(canonical_bytes)
    canonical_env = canonical["environment"]
    out_dir = ROOT / "experiments" / "2026-12-31-031-overnight-autoresearch" / "configs"
    out_dir.mkdir(parents=True, exist_ok=True)
    index: dict[str, object] = {
        "canonical_config": "config/cluster.json",
        "canonical_sha256": hashlib.sha256(canonical_bytes).hexdigest(),
        "arms": {},
    }
    for arm, overrides in ARMS.items():
        cfg = json.loads(canonical_bytes)
        env = cfg["environment"]
        for key, value in overrides.items():
            # Diagnostic-only env vars (e.g. the debug MTP manifest toggle) are
            # not part of the canonical production config; allow them only for
            # an explicitly diagnostic arm.
            if key not in canonical_env and arm != "a0diag":
                raise SystemExit(f"{arm}: override key not in canonical environment: {key}")
            env[key] = value
        path = ROOT / "config" / f"arm-{arm}.local.json"
        path.write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        diff = {
            key: {"canonical": canonical_env.get(key), "arm": value}
            for key, value in overrides.items()
        }
        index["arms"][arm] = {  # type: ignore[index]
            "config": str(path.relative_to(ROOT)),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "overrides": diff,
        }
        print(f"{arm}: {path.relative_to(ROOT)} -> {', '.join(f'{k}={v}' for k, v in overrides.items())}")
    (out_dir / "index.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    print(f"canonical sha256 {index['canonical_sha256']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
