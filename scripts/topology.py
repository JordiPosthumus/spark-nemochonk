# SPDX-License-Identifier: Apache-2.0
"""Switchless and switched RoCE topology validation & per-rank env rendering.

Delegates fabric validation and `SPARKNET_ROCE_*` / `NCCL_IB_HCA` rendering to
Christopher Owen's `sparknet.topology` at the locked revision in `upstreams.lock.json`.
"""

from __future__ import annotations

import copy
import ipaddress
import json
from pathlib import Path
from types import ModuleType

import sparknet_topology

ROOT = Path(__file__).resolve().parents[1]

VLLM_RING_ENV = {
    "VLLM_ENABLE_PCIE_ALLREDUCE": "0",
    "VLLM_DISABLE_PYNCCL": "0",
}
SITE_FIELDS = ("transfer_host", "control_ip")
GID_PINS = ("NCCL_IB_GID_INDEX", "SPARKNET_ROCE_GID_INDEX")

LOCAL = "local"
SOCKET = "nccl-socket"
ONE_SHOT = {
    "oneshot-direct": "direct",
    "oneshot-ring4": "ring4",
    "oneshot-switched": "direct",
}
TRANSPORTS = (*ONE_SHOT, "nccl-ring", "nccl-switched", SOCKET, LOCAL)


def transport(cluster: dict) -> str | None:
    return cluster.get("fabric", {}).get("transport")


def switched(mode: str | None) -> bool:
    return mode in ("oneshot-switched", "nccl-switched")


def one_shot_topology(mode: str | None) -> str | None:
    return ONE_SHOT.get(mode)


def neighbour_ring(mode: str | None) -> bool:
    return mode == "nccl-ring" or one_shot_topology(mode) == "ring4"


def is_sparknet(mode: str | None) -> bool:
    return mode in ONE_SHOT


def argument(cluster: dict, flag: str) -> str | None:
    args = cluster.get("serve_args", [])
    if flag not in args:
        return None
    i = args.index(flag) + 1
    return args[i] if i < len(args) else None


def set_argument(cluster: dict, flag: str, value: str) -> None:
    args = cluster["serve_args"]
    if flag in args:
        args[args.index(flag) + 1] = value
    else:
        args.extend([flag, value])


def pipeline_parallel_size(cluster: dict) -> int:
    raw = argument(cluster, "--pipeline-parallel-size")
    return int(raw) if raw and str(raw).isdigit() else 1


def tensor_parallel_size(cluster: dict) -> int | None:
    raw = argument(cluster, "--tensor-parallel-size")
    return int(raw) if raw and str(raw).isdigit() else None


def fabric(cluster: dict) -> ModuleType:
    path = ROOT / cluster.get("upstreams_config", "upstreams.lock.json")
    return sparknet_topology.package(json.loads(path.read_text(encoding="utf-8")))


def gid_pinned(cluster: dict) -> bool:
    env = cluster.get("environment", {})
    return any(env.get(key) for key in GID_PINS)


def fabric_node(node: dict, *, strip_gid_index: bool = False) -> dict:
    excluded = (*SITE_FIELDS, "ssh_host", *(("roce_gid_index",) if strip_gid_index else ()))
    return {key: value for key, value in node.items() if key not in excluded}


def fabric_map(nodes: dict, *, strip_gid_index: bool = False) -> dict:
    return {
        **nodes,
        "nodes": [
            fabric_node(node, strip_gid_index=strip_gid_index)
            for node in nodes.get("nodes", [])
        ],
    }


def control_ip(node: dict) -> str:
    return node.get("control_ip") or node["management_ip"]


def hcas(cluster: dict, node: dict) -> list[str]:
    mode = transport(cluster)
    if mode in (LOCAL, SOCKET):
        return []
    return fabric(cluster).nodes.nccl_hcas(fabric_node(node), mode)


def node_environment(cluster: dict, node: dict) -> dict[str, str]:
    base = {key: str(value) for key, value in cluster["environment"].items()}
    mode = transport(cluster)
    if mode == SOCKET:
        env = {
            k: v
            for k, v in base.items()
            if not k.startswith(("SPARKNET_ROCE_", "NCCL_IB_"))
            and k != "NCCL_SWITCHLESS_BIDIRECTIONAL"
        }
        env["NCCL_IB_DISABLE"] = "1"
        env["NCCL_NET"] = "Socket"
        iface = node.get("management_interface")
        if iface:
            env.update(
                NCCL_SOCKET_IFNAME=iface,
                GLOO_SOCKET_IFNAME=iface,
                TP_SOCKET_IFNAME=iface,
            )
    elif mode in TRANSPORTS and mode != LOCAL:
        sparknet = fabric(cluster)
        pinned = gid_pinned(cluster)
        clean_node = fabric_node(node, strip_gid_index=True)
        clean_base = (
            {k: v for k, v in base.items() if k not in GID_PINS}
            if not pinned
            else base
        )
        env = sparknet.render.node_environment(
            {"nodes": [clean_node]},
            clean_node,
            transport=mode,
            base=clean_base,
        )
        if pinned:
            env.pop("SPARKNET_ROCE_SUBNETS", None)
            for key in GID_PINS:
                if key in base:
                    env[key] = base[key]
            if "roce_gid_index" in node:
                env["NCCL_IB_GID_INDEX"] = str(node["roce_gid_index"])
                if is_sparknet(mode):
                    env["SPARKNET_ROCE_GID_INDEX"] = str(node["roce_gid_index"])
            elif not is_sparknet(mode):
                env.pop("SPARKNET_ROCE_GID_INDEX", None)
        elif is_sparknet(mode) and "SPARKNET_ROCE_SUBNETS" not in env:
            routed = sorted(hcas(cluster, node))
            declared = node.get("roce_subnets", {})
            subnets = {h: declared[h] for h in routed if h in declared}
            if subnets:
                env["SPARKNET_ROCE_SUBNETS"] = json.dumps(
                    subnets, separators=(",", ":")
                )
    else:
        env = base
    env["VLLM_HOST_IP"] = control_ip(node)
    if switched(mode):
        env["SPARK_DEPLOYMENT_TRANSPORT"] = str(mode)
    return env


def problems(cluster: dict, nodes: dict) -> list[str]:
    errors: list[str] = []
    entries = nodes.get("nodes", [])
    mode = transport(cluster)
    pinned = gid_pinned(cluster)
    for node in entries:
        if "ssh_host" in node:
            errors.append(
                f"{node.get('name')}: ssh_host is retired; use name or an SSH Host alias"
            )
        if "roce_gid_index" in node and mode not in (LOCAL, SOCKET) and not pinned:
            errors.append(
                f"{node.get('name')}: roce_gid_index is unused when GIDs are discovered by subnet; remove it"
            )

    count = len(entries)
    if mode == LOCAL:
        if count != 1:
            errors.append(f"local deployment requires 1 node, got {count}")
    elif switched(mode) or mode == SOCKET:
        if not 2 <= count <= 8:
            errors.append(f"{mode} deployment requires 2 to 8 nodes, got {count}")
    elif count not in (2, 3, 4):
        errors.append(f"switchless deployment requires 2, 3, or 4 nodes, got {count}")

    settings = cluster.get("environment", {})
    if mode is None:
        errors.append("fabric.transport is required")
    elif mode not in TRANSPORTS:
        errors.append(f"unknown fabric transport {mode!r}")
    elif mode == LOCAL:
        if count == 1:
            head_node = entries[0]
            if not head_node.get("head") or head_node.get("rank") != 0:
                errors.append("single-node deployment requires head=true and rank=0")
    elif mode != SOCKET:
        sparknet = fabric(cluster)
        errors.extend(
            sparknet.nodes.problems(fabric_map(nodes, strip_gid_index=True), mode)
        )
        check_settings = (
            {k: v for k, v in settings.items() if k not in GID_PINS}
            if pinned
            else settings
        )
        errors.extend(
            sparknet.render.environment_problems(check_settings, mode, count)
        )
        if hasattr(sparknet.render, "base_problems"):
            errors.extend(sparknet.render.base_problems(check_settings))

    heads = [n for n in entries if n.get("head")]
    if len(heads) == 1:
        allowed_master = {
            heads[0].get("management_ip"),
            heads[0].get("control_ip"),
        } - {None}
        if cluster.get("distributed", {}).get("master_addr") not in allowed_master:
            errors.append(
                "distributed.master_addr must match the API head's management_ip (or control_ip)"
            )

    if switched(mode):
        if cluster.get("fabric", {}).get("topology") != "switched":
            errors.append(f"{mode} requires explicit fabric.topology=switched")
    elif cluster.get("fabric", {}).get("topology") == "switched":
        errors.append("fabric.topology=switched requires a switched transport")

    if argument(cluster, "--nnodes") != str(count):
        errors.append(f"--nnodes must equal the configured node count ({count})")
    pp = pipeline_parallel_size(cluster)
    tp = tensor_parallel_size(cluster)
    if pp == 1:
        if argument(cluster, "--tensor-parallel-size") != str(count):
            errors.append(
                f"--tensor-parallel-size must equal the configured node count ({count})"
            )
    elif tp is None or tp * pp != count:
        errors.append(
            f"--tensor-parallel-size ({tp}) x --pipeline-parallel-size ({pp}) must equal {count}"
        )

    # Enforce fleet multimodal invariant: never cap --limit-mm-per-prompt.
    mm_limit = argument(cluster, "--limit-mm-per-prompt")
    if mm_limit is not None and mm_limit != "{}":
        errors.append(
            f"--limit-mm-per-prompt must be '{{}}' (unrestricted multimodal prompts), got {mm_limit!r}"
        )

    try:
        spec = json.loads(argument(cluster, "--speculative-config") or "{}")
        if not isinstance(spec, dict):
            raise ValueError("expected JSON object")
    except (ValueError, AttributeError):
        errors.append("--speculative-config must be a valid JSON object")

    if neighbour_ring(mode):
        for key, value in VLLM_RING_ENV.items():
            actual = (
                settings.get(key, "0")
                if key == "VLLM_ENABLE_PCIE_ALLREDUCE"
                else settings.get(key)
            )
            if str(actual) != value:
                errors.append(f"{mode} requires {key}={value}")
    return errors


def ipv4_roce_v2_gids(output: str) -> dict[str, list[tuple[int, ipaddress.IPv4Address]]]:
    found: dict[str, list[tuple[int, ipaddress.IPv4Address]]] = {}
    for line in output.splitlines():
        fields = line.split()
        if len(fields) < 4 or not fields[1].isdigit():
            continue
        found.setdefault(fields[0], [])
        if fields[2] != "RoCEv2":
            continue
        try:
            address = ipaddress.IPv6Address(fields[3]).ipv4_mapped
        except ipaddress.AddressValueError:
            continue
        if address is not None:
            found[fields[0]].append((int(fields[1]), address))
    return {hca: sorted(gids) for hca, gids in found.items()}


def gid_subnet_problems(node: dict, output: str) -> list[str]:
    gids = ipv4_roce_v2_gids(output)
    missing = {
        line.split()[0]
        for line in output.splitlines()
        if line.split()[1:] == ["missing"]
    }
    errors: list[str] = []
    for hca, subnet in node.get("roce_subnets", {}).items():
        if hca in missing:
            continue
        network = ipaddress.IPv4Network(subnet)
        present = gids.get(hca, [])
        inside = [(i, a) for i, a in present if a in network]
        outside = ", ".join(
            f"{a} at index {i}" for i, a in present if a not in network
        )
        label = f"{node['name']}: {hca}"
        if not inside:
            errors.append(
                f"{label} has no IPv4 RoCE v2 GID in its cable subnet {subnet}"
                + (f" (found {outside})" if outside else "")
            )
        elif len(inside) > 1:
            errors.append(
                f"{label} has {len(inside)} IPv4 RoCE v2 GIDs in {subnet}; assign one address per port"
            )
        elif outside:
            errors.append(
                f"{label} also has an IPv4 RoCE v2 GID outside {subnet} ({outside})"
            )
    return errors


def candidate(base: dict, nodes: dict, nodes_path: str) -> dict:
    result = copy.deepcopy(base)
    count = len(nodes["nodes"])
    result["nodes_config"] = nodes_path
    result["deployment"]["launch_enabled"] = False
    result["distributed"]["master_addr"] = next(
        control_ip(n) for n in nodes["nodes"] if n.get("head")
    )
    for flag in ("--tensor-parallel-size", "--nnodes"):
        set_argument(result, flag, str(count))
    errors = problems(result, nodes)
    if errors:
        raise ValueError("\n".join(errors))
    return result
