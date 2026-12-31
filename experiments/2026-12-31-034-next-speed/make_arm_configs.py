#!/usr/bin/env python3
"""Generate git-ignored arm configs for the next speed campaign.

Every arm starts from the checked-in canonical `config/cluster.json` and applies
the repaired R3 baseline explicitly.  That matters because HEAD still contains
the rejected Wave-13 candidate defaults (`ZERO_SKIP_ROWS=16`, 13D on).  The
canonical config itself is never modified.

Outputs are `config/arm-034-*.local.json` (ignored by `.gitignore`) and are
validated with `bin/spark doctor` by the caller.  No cluster state is touched.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

# Repaired 0.3.2 baseline: Wave-13 13B/13D off, 13A off (neutral), TMA-MoE off.
BASE_REPAIR = {
    "VLLM_NEMOCHONK_AOT_LOCAL_WIDERESIDUAL": "0",
    "VLLM_NEMOCHONK_FUSED_TRUNK_PROLOGUE": "0",
    "VLLM_NEMOCHONK_CERT2_LOCAL_ARGMAX": "0",
    "VLLM_NEMOCHONK_SM121_TMA_CERT2": "0",
    "VLLM_NEMOCHONK_ZERO_SKIP_ROWS": "48",
    "VLLM_NEMOCHONK_SM121_TMA_MOE_TC": "0",
}

# Match production 0.1.2 sizing so the same-session delta isolates code/recipe
# changes, and keep UMA headroom for the E5 tile-fallback arm.  The prior Wave-13
# R3 used 24 seqs / 12 GiB KV; the new same-window R3 baseline uses 16 / 9.26 GiB.
PRODUCTION_SIZING = {
    "max_model_len": 1048576,
    "max_num_seqs": 16,
    "max_num_batched_tokens": 2048,
    "kv_cache_memory_bytes": 9261023232,
}

# label -> (overrides relative to repaired R3 baseline, note)
ARMS = {
    "R3": ({}, "repaired 0.3.2 baseline: ROWS=48, Wave-13 13A/13B/13D off"),
    "E1": (
        {"VLLM_NEMOCHONK_ZERO_SKIP_SHARED_W2_MIN_M": "32"},
        "restore 0.1.2/0.2.0 shared-W2 threshold (v3 currently 2); c1/c4/c8",
    ),
    "E2": (
        {
            "VLLM_NEMOCHONK_BF12_AOT_GEMV": "0",
            "VLLM_NEMOCHONK_BF12_TC_GEMM": "0",
        },
        "disable post-0.2.0 AoT BF12 GEMV/TC-GEMM; fall back to b12x BF12",
    ),
    "E3": (
        {
            "VLLM_NEMOCHONK_SM121_GDP": "0",
            "VLLM_NEMOCHONK_SM121_SPARSE_MQA": "0",
            "VLLM_NEMOCHONK_SM121_MOE_ROUTER": "0",
            "VLLM_NEMOCHONK_CERT2_FUSED_PIPELINE": "0",
            "VLLM_NEMOCHONK_CERT2_SPARSE_RESET": "0",
        },
        "bundle off post-0.2.0 SM121/custom decode kernels (reference fallbacks)",
    ),
    "E4": (
        {"VLLM_NEMOCHONK_SP_RESIDUAL_PREFILL": "0"},
        "disable sequence-parallel residual prefill (M>=512); prefill TTFT",
    ),
    "E5": (
        {"VLLM_NEMOCHONK_ZERO_SKIP_TC_FC2": "0"},
        "disable AoT TC large-M MoE path; restore zs_tile + b12x prefill path",
    ),
    "E6": (
        {"VLLM_ML5_MTP_DRAFT_LMHEAD_MAX_M": "16"},
        "raise 3-bit draft-head coverage from M<=4 to M<=16; c8/c16 draft",
    ),
}


def slug(label: str) -> str:
    names = {
        "R3": "r3-alloff",
        "E1": "e1-sharedw2-32",
        "E2": "e2-bf12-aot-off",
        "E3": "e3-sm121-bundle-off",
        "E4": "e4-sp-prefill-off",
        "E5": "e5-zs-tc-fc2-off",
        "E6": "e6-draft-lmhead-mm16",
    }
    return names[label]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--base", default="config/cluster.json")
    ap.add_argument("--prefix", default="arm-034")
    args = ap.parse_args()

    repo = args.repo
    base = json.loads((repo / args.base).read_text(encoding="utf-8"))
    env = base["environment"]

    # The canonical config must still be the 0.3.2 image; otherwise this script
    # would silently generate arms against a different image.
    image = base["container"]["image"]
    if image != "spark-nemochonk:0.3.2":
        raise SystemExit(f"expected 0.3.2 base image, got {image!r}")

    written = []
    for label, (overrides, note) in ARMS.items():
        cfg = json.loads(json.dumps(base))
        for key, value in {**BASE_REPAIR, **overrides}.items():
            if key not in cfg["environment"]:
                raise SystemExit(f"{label}: key {key} absent from canonical environment")
            cfg["environment"][key] = value
        cfg["shapes"]["tp3-triangle"]["sizing"] = dict(PRODUCTION_SIZING)
        out = repo / "config" / f"{args.prefix}-{slug(label)}.local.json"
        out.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        written.append((label, out, overrides, note))
        print(f"{label} -> {out.relative_to(repo)}  ({note})")
        print(f"   overrides vs repaired R3: {overrides or '{}'}")

    # Safety assertions: every arm keeps TMA-MoE off and the repaired rows/13D.
    for label, out, _, _ in written:
        cfg = json.loads(out.read_text(encoding="utf-8"))
        e = cfg["environment"]
        assert cfg["shapes"]["tp3-triangle"]["sizing"] == PRODUCTION_SIZING, label
        assert e["VLLM_NEMOCHONK_SM121_TMA_MOE_TC"] == "0", label
        assert e["VLLM_NEMOCHONK_ZERO_SKIP_ROWS"] == "48", label
        assert e["VLLM_NEMOCHONK_CERT2_LOCAL_ARGMAX"] == "0", label
        assert e["VLLM_NEMOCHONK_SM121_TMA_CERT2"] == "0", label
        assert e["VLLM_NEMOCHONK_AOT_LOCAL_WIDERESIDUAL"] == "0", label
        assert e["VLLM_NEMOCHONK_FUSED_TRUNK_PROLOGUE"] == "0", label
        assert e["VLLM_ML5_MTP_DRAFT_LMHEAD_BITS"] == "3", label
        assert e["VLLM_NEMOCHONK_ZERO_SKIP_SHARED_W2_MIN_M"] in ("2", "32"), label
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
