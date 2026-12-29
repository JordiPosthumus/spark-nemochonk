# SPDX-License-Identifier: Apache-2.0
"""Reproducible BuildKit source preparation and image build (`bin/spark build`)."""

from __future__ import annotations

import argparse
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

from .config import ROOT, configuration, read_json
from .doctor import _check_patch_series, _check_vendor_archives

BUILD_DIR = ROOT / ".build" / "sources"
MIN_BUILD_MEM_GIB = 64.0


def _host_mem_available_gib() -> float | None:
    meminfo = Path("/proc/meminfo")
    if not meminfo.is_file():
        return None
    for line in meminfo.read_text(encoding="utf-8").splitlines():
        if line.startswith("MemAvailable:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                return int(parts[1]) / (1024**2)
    return None


def _prepare_git_source(
    name: str,
    spec: dict,
) -> None:
    upstream = spec["upstream"]
    revision = spec["revision"]
    submodules = bool(spec.get("submodules", False))
    patch_series = spec.get("patch_series")
    expected_tree = spec.get("expected_tree")

    dest = BUILD_DIR / name
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)

    print(f"[build prepare] fetching {name} ({revision[:12]}) from {upstream}")
    subprocess.run(["git", "init", "-q", str(dest)], check=True)
    subprocess.run(
        ["git", "-C", str(dest), "fetch", "-q", "--depth", "1", upstream, revision],
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(dest), "checkout", "-q", "--detach", "FETCH_HEAD"],
        check=True,
    )
    actual_rev = subprocess.run(
        ["git", "-C", str(dest), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if actual_rev != revision:
        raise SystemExit(
            f"{name}: fetched {actual_rev}, expected locked {revision}"
        )

    if submodules:
        print(f"[build prepare] updating submodules for {name}")
        subprocess.run(
            [
                "git",
                "-C",
                str(dest),
                "submodule",
                "update",
                "--init",
                "--recursive",
                "--depth",
                "1",
            ],
            check=True,
        )

    if patch_series:
        series_file = ROOT / patch_series
        patches = [
            line.strip()
            for line in series_file.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        for patch_name in patches:
            patch_path = series_file.parent / patch_name
            print(f"[build prepare] applying {patch_path.relative_to(ROOT)} to {name}")
            subprocess.run(
                ["git", "-C", str(dest), "apply", "--index", str(patch_path)],
                check=True,
            )
        tree = subprocess.run(
            ["git", "-C", str(dest), "write-tree"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        if expected_tree and tree != expected_tree:
            raise SystemExit(
                f"{name}: patched git tree {tree} does not match expected_tree {expected_tree}"
            )
        print(f"[build prepare] verified {name} tree {tree}")


def command_build_prepare(args: argparse.Namespace) -> int:
    upstreams = read_json("upstreams.lock.json")
    problems = (
        _check_vendor_archives(upstreams)
        + _check_patch_series("patches/nccl/series")
        + _check_patch_series("patches/sparknet/series")
        + _check_patch_series("patches/vllm/series")
    )
    if problems:
        for p in problems:
            print(f"error: {p}", file=sys.stderr)
        return 1

    sources = upstreams["sources"]
    for src_name in ("nccl", "tilelang", "sparknet"):
        _prepare_git_source(src_name, sources[src_name])

    print("build prepare OK: all pinned git sources and SHA256-verified vendor archives are ready.")
    return 0


def command_build_check(args: argparse.Namespace) -> int:
    upstreams = read_json("upstreams.lock.json")
    problems = (
        _check_vendor_archives(upstreams)
        + _check_patch_series("patches/nccl/series")
        + _check_patch_series("patches/sparknet/series")
        + _check_patch_series("patches/vllm/series")
    )
    if not (ROOT / "docker/Dockerfile").is_file():
        problems.append("missing docker/Dockerfile")
    if not (ROOT / "packages/spark_nemochonk/pyproject.toml").is_file():
        problems.append("missing packages/spark_nemochonk/pyproject.toml")

    prepared = []
    missing_prepared = []
    for src_name in ("nccl", "tilelang", "sparknet"):
        if (BUILD_DIR / src_name).is_dir():
            prepared.append(src_name)
        else:
            missing_prepared.append(src_name)

    if getattr(args, "require_sources", False) and missing_prepared:
        problems.append(
            f"unprepared build contexts {', '.join(missing_prepared)} (run `bin/spark build prepare`)"
        )

    if problems:
        for p in problems:
            print(f"error: {p}", file=sys.stderr)
        return 1

    status = (
        "prepared=" + ",".join(prepared)
        if prepared
        else "git contexts not yet fetched (run `bin/spark build prepare` before `build image --apply`)"
    )
    print(f"build check OK ({status})")
    return 0


def _git_head() -> str:
    res = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    return res.stdout.strip() if res.returncode == 0 else "uncommitted"


def build_image_command(
    image_tag: str,
    upstreams: dict,
    *,
    jobs: int = 6,
) -> list[str]:
    sources = upstreams["sources"]
    base = sources["vllm_base_image"]
    nccl = sources["nccl"]
    tilelang = sources["tilelang"]
    sparknet = sources["sparknet"]
    b12x = sources["b12x"]
    pkg = sources["spark_nemochonk"]

    base_ref = f"{base['upstream']}@{base['recorded_base_digest']}"
    return [
        "docker",
        "buildx",
        "build",
        "--load",
        "--file",
        str(ROOT / "docker" / "Dockerfile"),
        "--tag",
        image_tag,
        "--build-context",
        f"nccl-source={BUILD_DIR / 'nccl'}",
        "--build-context",
        f"tilelang-source={BUILD_DIR / 'tilelang'}",
        "--build-context",
        f"sparknet-source={BUILD_DIR / 'sparknet'}",
        "--build-arg",
        f"BASE_IMAGE={base_ref}",
        "--build-arg",
        f"BASE_IMAGE_NAME={base['upstream']}",
        "--build-arg",
        f"BASE_IMAGE_DIGEST={base['recorded_base_digest']}",
        "--build-arg",
        f"DEPLOYMENT_COMMIT={_git_head()}",
        "--build-arg",
        f"NCCL_COMPILE_JOBS={jobs}",
        "--build-arg",
        f"TILELANG_COMPILE_JOBS={max(1, min(jobs, 8))}",
        "--build-arg",
        f"NCCL_REVISION={nccl['revision']}",
        "--build-arg",
        f"NCCL_TREE={nccl['expected_tree']}",
        "--build-arg",
        f"TILELANG_REVISION={tilelang['revision']}",
        "--build-arg",
        f"SPARKNET_REVISION={sparknet['revision']}",
        "--build-arg",
        f"SPARKNET_TREE={sparknet.get('expected_tree', sparknet['revision'])}",
        "--build-arg",
        f"B12X_REVISION={b12x['revision']}",
        "--build-arg",
        f"SPARK_NEMOCHONK_VERSION={pkg['version']}",
        str(ROOT),
    ]


def command_build_image(args: argparse.Namespace) -> int:
    upstreams = read_json("upstreams.lock.json")
    try:
        cluster, _, _ = configuration(args)
        image_tag = args.tag or cluster["container"]["image"]
    except SystemExit:
        raw_cluster = read_json("config/cluster.json")
        image_tag = args.tag or raw_cluster["container"]["image"]

    cmd = build_image_command(image_tag, upstreams, jobs=args.jobs)
    if not args.apply:
        print("# dry-run (pass --apply on an idle DGX Spark with >=64 GiB MemAvailable to execute):")
        print(shlex.join(cmd))
        return 0

    args_req = argparse.Namespace(require_sources=True)
    if command_build_check(args_req) != 0:
        return 1

    avail_gib = _host_mem_available_gib()
    if avail_gib is not None and avail_gib < MIN_BUILD_MEM_GIB and not args.allow_low_memory:
        raise SystemExit(
            f"refusing image build: host MemAvailable is {avail_gib:.1f} GiB (< {MIN_BUILD_MEM_GIB:.0f} GiB); "
            "build on an idle Spark, never on a node actively serving a ring"
        )

    print(f"[build image] building {image_tag}")
    subprocess.run(cmd, check=True)
    print(f"[build image] built {image_tag}")
    return 0
