# SPDX-License-Identifier: Apache-2.0
"""Configuration loading, recipe resolution, SSH helpers, and command rendering."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CLUSTER_CONFIG = "config/cluster.json"
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import recipe as cluster_recipe  # noqa: E402
import source_labels  # noqa: E402
import topology  # noqa: E402

NODES_FILE = "config/nodes.json"
NODE_MAP_EXAMPLES = {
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

HOME_VARIABLE = "$HOME"

_TMP_BASE = Path(tempfile.gettempdir())
if len(str(_TMP_BASE)) > 24 and Path("/tmp").is_dir():
    _TMP_BASE = Path("/tmp")
SSH_CONTROL_DIR = _TMP_BASE / f"spark-nemochonk-ssh-{os.getuid()}"


def read_json(relative: str) -> dict:
    path = ROOT / relative
    if not path.is_file():
        raise SystemExit(f"configuration file does not exist: {relative}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise SystemExit(f"invalid JSON in {relative}: {error}") from error


def repository_config_path(raw: str) -> Path:
    path = Path(raw)
    resolved = (ROOT / path).resolve()
    if path.is_absolute() or not resolved.is_relative_to(ROOT.resolve()):
        raise SystemExit("configuration paths must remain relative to the repository root")
    return resolved


def cluster_config_path(args: argparse.Namespace | None = None) -> tuple[Path, str]:
    raw = getattr(args, "cluster_config", None) or DEFAULT_CLUSTER_CONFIG
    relative = Path(raw)
    if relative.is_absolute():
        raise SystemExit("--cluster-config must be relative to the repository root")
    resolved = (ROOT / relative).resolve()
    try:
        canonical = resolved.relative_to(ROOT.resolve()).as_posix()
    except ValueError as error:
        raise SystemExit("--cluster-config must remain inside the repository") from error
    if not resolved.is_file():
        raise SystemExit(f"cluster configuration does not exist: {canonical}")
    return resolved, canonical


def missing_nodes_message(relative: str | None = None) -> str:
    if relative is None:
        return (
            "no site node map is configured: copy a site template and edit it for your nodes "
            "(docs/setup.md):\n"
            "  3-node triangle: cp config/nodes.example.json config/nodes.json\n"
            "  4-node ring:     cp config/examples/nodes-ring4.json config/nodes-ring4.local.json\n"
            "  3-node switched: cp config/examples/nodes-switched3.json config/nodes-switched3.local.json"
        )
    example = NODE_MAP_EXAMPLES.get(relative)
    hint = (
        f"run `cp {example} {relative}` and edit it for your site "
        if example
        else "create the node map for your site "
    )
    return f"{relative} is missing: {hint}(docs/setup.md)"


def node_home(home: str | None, ssh_user: str | None) -> str:
    home = home or HOME_VARIABLE
    if HOME_VARIABLE not in home:
        return home
    here = os.environ.get("HOME") or str(Path.home())
    on_node = sys.platform == "linux" and ssh_user in (None, "", os.environ.get("USER"))
    return home.replace(
        HOME_VARIABLE, here if on_node or not ssh_user else f"/home/{ssh_user}"
    )


def host_home(cluster: dict) -> str:
    home = cluster.get("host", {}).get("home")
    if home and HOME_VARIABLE not in home:
        return home
    nodes_path = ROOT / cluster.get("nodes_config", NODES_FILE)
    try:
        ssh_user = json.loads(nodes_path.read_text(encoding="utf-8")).get("ssh_user")
    except (OSError, json.JSONDecodeError):
        ssh_user = None
    return node_home(home, ssh_user)


def repository_path(cluster: dict) -> str:
    path = cluster["deployment"]["path"]
    if "{checkout}" in path:
        raise SystemExit(
            "deployment.path is the checkout itself: it may name {home}, not {checkout}"
        )
    return path.format(home=host_home(cluster))


def host_path(cluster: dict, template: str) -> str:
    fields = {"home": host_home(cluster)}
    if "{checkout}" in template:
        fields["checkout"] = repository_path(cluster)
    return template.format(**fields)


def read_cluster(relative: str, shape: str | None = None) -> dict:
    cluster = read_json(relative)
    if cluster_recipe.is_overlay(cluster):
        base = cluster["extends"]
        if cluster_recipe.is_recipe(read_json(base["config"])) and not base.get("shape"):
            raise SystemExit(
                f"{relative} extends recipe {base['config']}: specify extends.shape explicitly"
            )
        return cluster_recipe.overlay(
            cluster, read_cluster(base["config"], base.get("shape"))
        )
    if not cluster_recipe.is_recipe(cluster):
        return cluster
    name = cluster_recipe.chosen_shape(cluster, ROOT, shape)
    if name is None:
        raise SystemExit(
            f"{relative} is a multi-shape recipe: pass --shape or set {cluster_recipe.SITE_FILE}"
        )
    return cluster_recipe.resolve(cluster, name)


def configuration(
    args: argparse.Namespace | None = None,
) -> tuple[dict, dict, dict]:
    cluster_path, canonical = cluster_config_path(args)
    try:
        raw_cluster = json.loads(cluster_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise SystemExit(f"invalid JSON in {canonical}: {error}") from error

    shape_nodes: int | None = None
    is_recipe_cfg = cluster_recipe.is_recipe(raw_cluster)
    is_overlay_cfg = cluster_recipe.is_overlay(raw_cluster)
    explicit_shape = getattr(args, "shape", None) or cluster_recipe.site_shape(ROOT)
    nodes_override = getattr(args, "nodes_config", None)

    if is_overlay_cfg:
        cluster = read_cluster(canonical)
    elif is_recipe_cfg:
        shape = cluster_recipe.chosen_shape(
            raw_cluster, ROOT, getattr(args, "shape", None)
        )
        if not explicit_shape and not nodes_override:
            default_map = (
                cluster_recipe.shape_entry(raw_cluster, shape).get(
                    "nodes_config", NODES_FILE
                )
                if shape
                else NODES_FILE
            )
            if not (ROOT / default_map).is_file():
                if (ROOT / NODES_FILE).is_file() and "tp3-triangle" in raw_cluster["shapes"]:
                    shape = "tp3-triangle"
                elif (
                    (ROOT / "config/nodes-ring4.local.json").is_file()
                    and "tp4-ring" in raw_cluster["shapes"]
                ):
                    shape = "tp4-ring"
                elif (
                    (ROOT / "config/nodes-switched3.local.json").is_file()
                    and "tp3-switched" in raw_cluster["shapes"]
                ):
                    shape = "tp3-switched"
                elif (
                    (ROOT / "config/nodes-switched.local.json").is_file()
                    and "tp4-switched" in raw_cluster["shapes"]
                ):
                    shape = "tp4-switched"
                else:
                    raise SystemExit(missing_nodes_message())
        if shape is None:
            raise SystemExit(
                f"{canonical} defines {', '.join(sorted(raw_cluster['shapes']))}; "
                f"set shape via `bin/spark site shape NAME --apply` or pass --shape"
            )
        shape_nodes = int(cluster_recipe.shape_entry(raw_cluster, shape)["nodes"])
        cluster = cluster_recipe.resolve(raw_cluster, shape)
    else:
        cluster = raw_cluster

    nodes_relative = nodes_override or cluster.get("nodes_config", NODES_FILE)
    nodes_path = repository_config_path(nodes_relative)
    if not nodes_path.is_file():
        raise SystemExit(missing_nodes_message(nodes_relative))
    try:
        nodes = json.loads(nodes_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise SystemExit(f"invalid JSON in {nodes_relative}: {error}") from error

    upstreams_relative = cluster.get("upstreams_config", "upstreams.lock.json")
    upstreams_path = repository_config_path(upstreams_relative)
    if not upstreams_path.is_file():
        raise SystemExit(f"upstreams lock does not exist: {upstreams_relative}")
    upstreams = json.loads(upstreams_path.read_text(encoding="utf-8"))

    if (
        shape_nodes is not None
        and not nodes_override
        and len(nodes.get("nodes", ())) != shape_nodes
    ):
        raise SystemExit(
            f"shape {cluster['shape']} requires {shape_nodes} nodes, "
            f"but {nodes_relative} has {len(nodes.get('nodes', ()))}"
        )

    cluster = cluster_recipe.with_site_settings(cluster, cluster_recipe.site_settings(ROOT))
    if "host" in cluster:
        cluster["host"]["home"] = node_home(
            cluster["host"].get("home"), nodes.get("ssh_user")
        )

    # Align recipe default placeholder master_addr automatically to the node map's head IP.
    if (
        is_recipe_cfg
        and cluster.get("distributed", {}).get("master_addr") == "192.0.2.71"
    ):
        heads = [
            n
            for n in nodes.get("nodes", [])
            if n.get("head") and (n.get("control_ip") or n.get("management_ip"))
        ]
        if len(heads) == 1:
            cluster["distributed"]["master_addr"] = (
                heads[0].get("control_ip") or heads[0]["management_ip"]
            )

    return cluster, nodes, upstreams


def node_by_name(nodes: dict, name: str) -> dict:
    for node in nodes.get("nodes", ()):
        if node.get("name") == name:
            return node
    raise SystemExit(f"unknown node {name!r}")


def expected_environment(cluster: dict, node: dict) -> dict[str, str]:
    return topology.node_environment(cluster, node)


def expected_binds(cluster: dict) -> list[str]:
    return [
        f"{host_path(cluster, source)}:{destination}:{mode}"
        for source, destination, mode in cluster["container"]["mounts"]
    ]


def expected_command(cluster: dict, node: dict) -> list[str]:
    command = list(cluster["serve_args"])
    command.extend(
        [
            "--node-rank",
            str(node["rank"]),
            "--master-addr",
            cluster["distributed"]["master_addr"],
            "--master-port",
            str(cluster["distributed"]["master_port"]),
        ]
    )
    if not node.get("head"):
        command.append("--headless")
    return command


def rendered_docker_command(cluster: dict, node: dict) -> list[str]:
    container = cluster["container"]
    command = ["docker", "run", "-d", "--name", container["name"]]
    command.extend(container["docker_run_args"])
    for key, value in sorted(expected_environment(cluster, node).items()):
        command.extend(["--env", f"{key}={value}"])
    for bind in expected_binds(cluster):
        command.extend(["--volume", bind])
    command.append(container["image"])
    command.extend(expected_command(cluster, node))
    return command


def served_model_names(cluster: dict) -> list[str]:
    arguments = cluster.get("serve_args", [])
    if "--served-model-name" not in arguments:
        return []
    names: list[str] = []
    for arg in arguments[arguments.index("--served-model-name") + 1 :]:
        if arg.startswith("-"):
            break
        names.append(arg)
    return names


def ssh_target(nodes: dict, node: dict) -> str:
    return f"{nodes['ssh_user']}@{node['name']}"


def transfer_target(nodes: dict, node: dict) -> str:
    host = node.get("transfer_host") or node["name"]
    return f"{nodes['ssh_user']}@{host}"


def ssh_options() -> list[str]:
    SSH_CONTROL_DIR.mkdir(mode=0o700, exist_ok=True)
    return [
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=10",
        "-o",
        "ControlMaster=auto",
        "-o",
        f"ControlPath={SSH_CONTROL_DIR}/%C",
        "-o",
        "ControlPersist=120",
    ]


def run_ssh(
    nodes: dict, node: dict, *command: str
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["ssh", *ssh_options(), ssh_target(nodes, node), shlex.join(command)],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )


def remote_shell(
    nodes: dict, node: dict, script: str
) -> subprocess.CompletedProcess[str]:
    return run_ssh(nodes, node, "bash", "-lc", script)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


__all__ = [
    "DEFAULT_CLUSTER_CONFIG",
    "NODES_FILE",
    "NODE_MAP_EXAMPLES",
    "ROOT",
    "cluster_config_path",
    "cluster_recipe",
    "configuration",
    "expected_binds",
    "expected_command",
    "expected_environment",
    "host_home",
    "host_path",
    "missing_nodes_message",
    "node_by_name",
    "node_home",
    "read_cluster",
    "read_json",
    "remote_shell",
    "rendered_docker_command",
    "repository_config_path",
    "repository_path",
    "run_ssh",
    "served_model_names",
    "sha256_file",
    "source_labels",
    "ssh_options",
    "ssh_target",
    "topology",
    "transfer_target",
]
