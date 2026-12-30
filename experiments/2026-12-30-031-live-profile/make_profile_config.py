#!/usr/bin/env python3
"""Create an ignored `config/cluster-profile.local.json` with torch profiling enabled.

Does not start/stop anything. Run only when preparing an approved drained-ring
profile window. The canonical `config/cluster.json` is left untouched.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, default=Path("config/cluster.json"))
    ap.add_argument("--out", type=Path, default=Path("config/cluster-profile.local.json"))
    ap.add_argument("--profile-dir", default="/cache/profiles/031")
    ap.add_argument("--record-shapes", action="store_true", default=True)
    ap.add_argument("--no-record-shapes", dest="record_shapes", action="store_false")
    args = ap.parse_args()
    cfg = json.loads(args.base.read_text(encoding="utf-8"))
    serve = list(cfg["serve_args"])
    # Strip any previous profiler config so reruns are idempotent.
    cleaned: list[str] = []
    i = 0
    while i < len(serve):
        if serve[i] == "--profiler-config" and i + 1 < len(serve):
            i += 2
            continue
        cleaned.append(serve[i])
        i += 1
    profile = {
        "profiler": "torch",
        "torch_profiler_dir": args.profile_dir,
        "torch_profiler_with_stack": False,
        "torch_profiler_record_shapes": bool(args.record_shapes),
        "torch_profiler_dump_cuda_time_total": True,
        "ignore_frontend": True,
    }
    cleaned.extend(["--profiler-config", json.dumps(profile, separators=(",", ":"))])
    cfg["serve_args"] = cleaned
    args.out.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out} (image={cfg['container']['image']}, serve_args={len(cleaned)} entries)")
    print("profiler_config=" + json.dumps(profile, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
