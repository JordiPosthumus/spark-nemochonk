# SPDX-License-Identifier: Apache-2.0
"""Top-level argument parser and command dispatch for `bin/spark`."""

from __future__ import annotations

import argparse

from .bench import command_bench
from .build import (
    command_build_check,
    command_build_image,
    command_build_prepare,
)
from .cluster import (
    command_cluster_start,
    command_cluster_stop,
    command_cluster_sync,
    command_render,
    command_site_shape,
    command_status,
)
from .config import cluster_recipe
from .doctor import command_doctor


def build_parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(
        prog="spark",
        description="Lossless Mistral 5 Flash (NemoChonk-Flash-422B-A24B) deployment CLI for DGX Spark.",
    )
    root.add_argument(
        "--cluster-config",
        default=None,
        metavar="PATH",
        help="repository-relative cluster config (default: config/cluster.json)",
    )
    root.add_argument(
        "--shape",
        default=None,
        metavar="NAME",
        help=f"override recipe shape (default from {cluster_recipe.SITE_FILE} or tp3-triangle)",
    )
    root.add_argument(
        "--nodes-config",
        default=None,
        metavar="PATH",
        help="override repository-relative node map JSON",
    )

    commands = root.add_subparsers(dest="command", required=True)

    # bin/spark site shape [NAME] [--apply]
    site = commands.add_parser("site", help="inspect or configure this site's cabling shape")
    site_sub = site.add_subparsers(dest="site_command", required=True)
    site_shape = site_sub.add_parser("shape", help="show or set active recipe shape")
    site_shape.add_argument("name", nargs="?", help="recipe shape name (e.g. tp3-triangle, tp4-ring)")
    site_shape.add_argument("--apply", action="store_true")
    site_shape.set_defaults(func=command_site_shape)

    # bin/spark doctor [--live] [--download]
    doctor = commands.add_parser("doctor", help="validate repository, RoCE topology, and optional live nodes")
    doctor.add_argument("--live", action="store_true", help="probe all configured Spark nodes over SSH")
    doctor.add_argument("--verbose", action="store_true")
    doctor.add_argument(
        "--download",
        action="store_true",
        help="run `hf download` for the pinned NemoChonk-Flash snapshot on every node",
    )
    doctor.set_defaults(func=command_doctor)

    # bin/spark render <node>
    render = commands.add_parser("render", help="render the exact docker run + sparknet RoCE command for one node")
    render.add_argument("node", help="node name from the active node map (e.g. dgx1)")
    render.set_defaults(func=command_render)

    # bin/spark status
    status = commands.add_parser("status", help="show live container status, MemAvailable, and API health")
    status.set_defaults(func=command_status)

    # bin/spark build prepare | check | image
    build = commands.add_parser("build", help="prepare pinned sources and build the spark-nemochonk runtime image")
    build_sub = build.add_subparsers(dest="build_command", required=True)

    b_prep = build_sub.add_parser("prepare", help="fetch and patch pinned NCCL, TileLang, and sparknet trees")
    b_prep.set_defaults(func=command_build_prepare)

    b_chk = build_sub.add_parser("check", help="verify vendor SHA256 digests, patch series, and build contexts")
    b_chk.add_argument("--require-sources", action="store_true")
    b_chk.set_defaults(func=command_build_check)

    b_img = build_sub.add_parser("image", help="build spark-nemochonk container image via BuildKit")
    b_img.add_argument("--tag", default=None, help="override container image tag")
    b_img.add_argument("--jobs", type=int, default=6, help="parallel compile jobs (default: 6)")
    b_img.add_argument("--allow-low-memory", action="store_true")
    b_img.add_argument("--apply", action="store_true", help="execute the BuildKit build")
    b_img.set_defaults(func=command_build_image)

    # bin/spark cluster sync | start | stop
    cluster = commands.add_parser("cluster", help="coordinated multi-node sync, startup, and shutdown")
    cluster_sub = cluster.add_subparsers(dest="cluster_command", required=True)

    c_sync = cluster_sub.add_parser("sync", help="sync git checkout, node map, and container image across nodes")
    c_sync.add_argument("--revision", default=None, help="git commit or ref to deploy (default: local HEAD)")
    c_sync.add_argument("--apply", action="store_true")
    c_sync.set_defaults(func=command_cluster_sync)

    c_start = cluster_sub.add_parser("start", help="start workers first, then head, with unified-memory guard")
    c_start.add_argument("--replace", action="store_true", help="remove existing container before starting")
    c_start.add_argument("--verbose", action="store_true")
    c_start.add_argument("--apply", action="store_true")
    c_start.set_defaults(func=command_cluster_start)

    c_stop = cluster_sub.add_parser("stop", help="stop serving container and memguard on every node")
    c_stop.add_argument("--remove", action="store_true", help="remove stopped containers")
    c_stop.add_argument("--apply", action="store_true")
    c_stop.set_defaults(func=command_cluster_stop)

    # bin/spark bench
    bench = commands.add_parser("bench", help="run preflight-gated throughput & accuracy suites")
    bench.add_argument("--suite", default="tp3-triangle", help="suite name or path (default: tp3-triangle)")
    bench.add_argument("--label", default=None, help="arm or candidate label recorded in the benchmark manifest")
    bench.add_argument("--output", default=None, help="output directory for benchmark manifests (default: manifests/benchmarks)")
    bench.add_argument("--url", default=None, help="override base API URL (default: http://<head>:8000)")
    bench.add_argument("--model", default=None, help="override served model name")
    bench.add_argument("--run-gates", action="store_true", help="also execute tools/gate/toolcalls.py & tools/needle.py")
    bench.add_argument(
        "--gateway-status-cmd",
        default=None,
        help=(
            "command whose JSON output proves the selected ring's gateway admission "
            "is drained (or set SPARK_GATEWAY_STATUS_CMD); required for benchmark preflight"
        ),
    )
    bench.add_argument(
        "--gateway-ring-id",
        default=None,
        help=(
            "gateway ring id to prove drained (or set SPARK_GATEWAY_RING_ID; "
            "otherwise inferred from the served model if unique)"
        ),
    )
    bench.set_defaults(func=command_bench)

    return root


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))
