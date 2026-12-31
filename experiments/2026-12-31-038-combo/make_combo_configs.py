#!/usr/bin/env python3
"""Generate git-ignored E3-isolation arm configs for the next speed window.

Every arm starts from the checked-in canonical config and explicitly applies the
repaired R3 baseline (ROWS=48, Wave-13 13A/13B/13D off, TMA-MoE off, production
sizing).  The canonical config is never modified.  No cluster state is touched.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

BASE_REPAIR = {
    "VLLM_NEMOCHONK_AOT_LOCAL_WIDERESIDUAL": "0",
    "VLLM_NEMOCHONK_FUSED_TRUNK_PROLOGUE": "0",
    "VLLM_NEMOCHONK_CERT2_LOCAL_ARGMAX": "0",
    "VLLM_NEMOCHONK_SM121_TMA_CERT2": "0",
    "VLLM_NEMOCHONK_ZERO_SKIP_ROWS": "48",
    "VLLM_NEMOCHONK_SM121_TMA_MOE_TC": "0",
}

PRODUCTION_SIZING = {
    "max_model_len": 1048576,
    "max_num_seqs": 16,
    "max_num_batched_tokens": 2048,
    "kv_cache_memory_bytes": 9261023232,
}

E3_BUNDLE = {
    "VLLM_NEMOCHONK_SM121_GDP": "0",
    "VLLM_NEMOCHONK_SM121_SPARSE_MQA": "0",
    "VLLM_NEMOCHONK_SM121_MOE_ROUTER": "0",
    "VLLM_NEMOCHONK_CERT2_FUSED_PIPELINE": "0",
    "VLLM_NEMOCHONK_CERT2_SPARSE_RESET": "0",
}

# label -> (overrides, note)
S = {"VLLM_NEMOCHONK_SM121_SPARSE_MQA": "0"}
R = {"VLLM_NEMOCHONK_SM121_MOE_ROUTER": "0"}
G = {"VLLM_NEMOCHONK_SM121_GDP": "0"}
F = {"VLLM_NEMOCHONK_CERT2_FUSED_PIPELINE": "0"}
X = {"VLLM_NEMOCHONK_CERT2_SPARSE_RESET": "0"}
ARMS = {
    "SR": ({**S, **R}, "SM121 sparse MQA + MoE router off"),
    "SRG": ({**S, **R, **G}, "SM121 sparse MQA + MoE router + GDP off"),
    "SRGF": ({**S, **R, **G, **F}, "S+R+G plus CERT2 fused pipeline off (E3 minus sparse reset)"),
    "SRGX": ({**S, **R, **G, **X}, "S+R+G plus CERT2 sparse reset off (E3 minus fused pipeline)"),
    "E3": ({**S, **R, **G, **F, **X}, "full five-flag E3 bundle"),
    "E3E2": ({**S, **R, **G, **F, **X, "VLLM_NEMOCHONK_BF12_AOT_GEMV": "0", "VLLM_NEMOCHONK_BF12_TC_GEMM": "0"}, "E3 bundle plus AoT BF12 off"),
}

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--base", default="config/cluster.json")
    ap.add_argument("--prefix", default="arm-038")
    args = ap.parse_args()

    repo = args.repo
    base = json.loads((repo / args.base).read_text(encoding="utf-8"))
    if base["container"]["image"] != "spark-nemochonk:0.3.2":
        raise SystemExit(f"expected 0.3.2 base image, got {base['container']['image']!r}")

    for label, (overrides, note) in ARMS.items():
        cfg = json.loads(json.dumps(base))
        for key, value in {**BASE_REPAIR, **overrides}.items():
            if key not in cfg["environment"]:
                raise SystemExit(f"{label}: key {key} absent from canonical environment")
            cfg["environment"][key] = value
        cfg["shapes"]["tp3-triangle"]["sizing"] = dict(PRODUCTION_SIZING)
        out = repo / "config" / f"{args.prefix}-{label.lower()}.local.json"
        out.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        print(f"{label} -> {out.relative_to(repo)} ({note})")
        print(f"   overrides vs repaired R3: {overrides}")

        e = cfg["environment"]
        assert e["VLLM_NEMOCHONK_SM121_TMA_MOE_TC"] == "0", label
        assert e["VLLM_NEMOCHONK_ZERO_SKIP_ROWS"] == "48", label
        assert e["VLLM_NEMOCHONK_CERT2_LOCAL_ARGMAX"] == "0", label
        assert e["VLLM_NEMOCHONK_SM121_TMA_CERT2"] == "0", label
        assert e["VLLM_NEMOCHONK_AOT_LOCAL_WIDERESIDUAL"] == "0", label
        assert e["VLLM_NEMOCHONK_FUSED_TRUNK_PROLOGUE"] == "0", label
        assert e["VLLM_NEMOCHONK_ZERO_SKIP_SHARED_W2_MIN_M"] in ("2", "32"), label
        assert cfg["shapes"]["tp3-triangle"]["sizing"] == PRODUCTION_SIZING, label
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
