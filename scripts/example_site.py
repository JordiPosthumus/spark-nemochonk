#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Populate git-ignored example node maps for CI and local dry-run testing.

Existing site node maps (`config/nodes.json`, `config/*.local.json`) are never overwritten.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import recipe  # noqa: E402

NODES_FILE = "config/nodes.json"
EXAMPLES = {
    NODES_FILE: "config/nodes.example.json",
    "config/nodes-direct2.local.json": "config/examples/nodes-direct2.json",
    "config/nodes-pp2-tp2.local.json": "config/examples/nodes-pp2-tp2.json",
    "config/nodes-ring4.local.json": "config/examples/nodes-ring4.json",
    "config/nodes-switched.local.json": "config/examples/nodes-switched.json",
    "config/nodes-switched2.local.json": "config/examples/nodes-switched2.json",
    "config/nodes-switched3.local.json": "config/examples/nodes-switched3.json",
    "config/nodes-switched5.local.json": "config/examples/nodes-switched5.json",
    "config/nodes-switched6.local.json": "config/examples/nodes-switched6.json",
    "config/nodes-switched7.local.json": "config/examples/nodes-switched7.json",
    "config/nodes-switched8.local.json": "config/examples/nodes-switched8.json",
    "config/nodes-tp1.local.json": "config/examples/nodes-tp1.json",
}


def node_maps(cluster: dict) -> list[str]:
    return sorted(
        {
            recipe.shape_entry(cluster, name).get("nodes_config", NODES_FILE)
            for name in cluster["shapes"]
        }
    )


def main() -> int:
    cluster = json.loads((ROOT / "config/cluster.json").read_text(encoding="utf-8"))
    maps = node_maps(cluster)
    missing = [name for name in maps if name not in EXAMPLES]
    if missing:
        raise SystemExit(
            f"no example for {', '.join(missing)}: add one to EXAMPLES in {Path(__file__).name}"
        )
    address = cluster["distributed"]["master_addr"]
    for name in sorted(set(maps) | set(EXAMPLES)):
        target = ROOT / name
        if target.exists():
            print(f"kept {name} (site's own)")
            continue
        nodes = json.loads((ROOT / EXAMPLES[name]).read_text(encoding="utf-8"))
        next(node for node in nodes["nodes"] if node.get("head"))["management_ip"] = (
            address
        )
        target.write_text(json.dumps(nodes, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {name} from {EXAMPLES[name]}, head at {address}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
