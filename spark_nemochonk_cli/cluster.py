# SPDX-License-Identifier: Apache-2.0
"""Coordinated multi-node sync, workers-first startup, stop, and status (`bin/spark cluster`)."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
from pathlib import Path
import shlex
import subprocess
import time
import urllib.error
import urllib.request

from .config import (
    NODES_FILE,
    ROOT,
    cluster_recipe,
    configuration,
    host_path,
    node_by_name,
    remote_shell,
    rendered_docker_command,
    repository_path,
    ssh_options,
    transfer_target,
)
from .doctor import offline_problems

# Pre-start Hugetlb release & fail-closed guard modeled on Christopher Owen's
# `christopherowen/spark-ds41f` commit `e8097166a` ("Refuse cluster start if
# timed-out memory ordering still holds huge pages").
PRE_START_HUGEPAGES_GUARD_SNIPPET = """
if pgrep -f '[p]ython3 - --spark-order-free-memory' >/dev/null 2>&1 || [ "$(awk '/^HugePages_Total:/{print $2}' /proc/meminfo 2>/dev/null || echo 0)" != "0" ]; then
  sudo -n sh -c '
    pkill -TERM -f "[p]ython3 - --spark-order-free-memory" 2>/dev/null || true
    for _w in 1 2 3 4; do
      pgrep -f "[p]ython3 - --spark-order-free-memory" >/dev/null 2>&1 || break
      sleep 0.5
    done
    pkill -KILL -f "[p]ython3 - --spark-order-free-memory" 2>/dev/null || true
    for _k in 524288 32768 2048; do
      p="/sys/kernel/mm/hugepages/hugepages-${_k}kB/nr_hugepages"
      if [ -w "$p" ]; then echo 0 > "$p" 2>/dev/null || true; fi
    done
    for _w in $(seq 1 20); do
      held=$(awk "/^HugePages_Total:/{print \\$2}" /proc/meminfo 2>/dev/null || echo 1)
      if [ "${held:-1}" = "0" ]; then exit 0; fi
      for _k in 524288 32768 2048; do
        p="/sys/kernel/mm/hugepages/hugepages-${_k}kB/nr_hugepages"
        if [ -w "$p" ]; then echo 0 > "$p" 2>/dev/null || true; fi
      done
      sleep 0.5
    done
  ' 2>/dev/null || true
  held_now=$(awk '/^HugePages_Total:/{print $2}' /proc/meminfo 2>/dev/null || echo 0)
  if [ "${held_now:-0}" != "0" ]; then
    echo "ERROR: $(hostname): HugePages_Total=${held_now} still held; refusing start while unified memory is trapped in huge pages" >&2
    exit 1
  fi
fi
""".strip()


def command_render(args: argparse.Namespace) -> int:
    cluster, nodes, upstreams = configuration(args)
    errors, _ = offline_problems(cluster, nodes, upstreams)
    if errors:
        raise SystemExit("\n".join(errors))
    node = node_by_name(nodes, args.node)
    print(shlex.join(rendered_docker_command(cluster, node)))
    return 0


def command_site_shape(args: argparse.Namespace) -> int:
    raw_cluster = json.loads((ROOT / "config/cluster.json").read_text(encoding="utf-8"))
    shapes = sorted(raw_cluster.get("shapes", {}))
    current = cluster_recipe.site_shape(ROOT)
    default = raw_cluster.get("default_shape")

    if not args.name:
        active = current or default
        source = cluster_recipe.SITE_FILE if current else "recipe default_shape"
        print(f"active shape: {active} ({source}); available: {', '.join(shapes)}")
        return 0

    if args.name not in raw_cluster.get("shapes", {}):
        raise SystemExit(
            f"unknown shape {args.name!r}; choose from {', '.join(shapes)}"
        )
    if not args.apply:
        print(
            f"plan: write shape={args.name!r} to {cluster_recipe.SITE_FILE} (pass --apply to save)"
        )
        return 0
    cluster_recipe.write_site_shape(ROOT, args.name)
    print(f"wrote shape={args.name!r} to {cluster_recipe.SITE_FILE}")
    return 0


def command_status(args: argparse.Namespace) -> int:
    cluster, nodes, _ = configuration(args)
    cname = cluster["container"]["name"]
    ordered = sorted(nodes["nodes"], key=lambda n: int(n["rank"]))

    def inspect_one(node: dict) -> str:
        script = (
            f"status=$(docker inspect -f '{{{{.State.Status}}}}' {shlex.quote(cname)} 2>/dev/null || echo absent); "
            f"avail=$(awk '/MemAvailable/{{printf \"%.1f\", $2/1048576}}' /proc/meminfo); "
            f"echo \"$status MemAvailable=${{avail}}GiB\""
        )
        res = remote_shell(nodes, node, script)
        if res.returncode != 0:
            return f"rank {node['rank']} ({node['name']}): unreachable"
        return f"rank {node['rank']} ({node['name']}): {res.stdout.strip()}"

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(ordered))) as pool:
        for line in pool.map(inspect_one, ordered):
            print(line)

    head = next((n for n in ordered if n.get("head")), ordered[0])
    health_url = f"http://{head.get('control_ip') or head['management_ip']}:8000/health"
    try:
        with urllib.request.urlopen(health_url, timeout=3.0) as resp:
            print(f"api ({health_url}): HTTP {resp.status}")
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        print(f"api ({health_url}): not ready ({exc})")
    return 0


def command_cluster_sync(args: argparse.Namespace) -> int:
    cluster, nodes, _ = configuration(args)
    image = cluster["container"]["image"]
    repo_dir = repository_path(cluster)
    repo_url = cluster["deployment"]["repository"]
    revision = args.revision or subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()

    ordered = sorted(nodes["nodes"], key=lambda n: int(n["rank"]))
    print(
        f"cluster sync plan: revision={revision[:12]} repo_path={repo_dir} "
        f"image={image} nodes={', '.join(n['name'] for n in ordered)}"
    )
    if not args.apply:
        print("dry-run complete (pass --apply to synchronize checkouts, node map, and container image)")
        return 0

    nodes_rel = cluster.get("nodes_config", NODES_FILE)
    nodes_text = (ROOT / nodes_rel).read_text(encoding="utf-8")
    site_text = (
        (ROOT / cluster_recipe.SITE_FILE).read_text(encoding="utf-8")
        if (ROOT / cluster_recipe.SITE_FILE).is_file()
        else None
    )

    local_img_id = subprocess.run(
        ["docker", "image", "inspect", "--format", "{{.Id}}", image],
        capture_output=True,
        text=True,
        check=False,
    )
    have_local_image = local_img_id.returncode == 0
    wanted_img_id = local_img_id.stdout.strip() if have_local_image else ""

    for node in ordered:
        name = node["name"]
        print(f"[{name}] syncing checkout at {repo_dir} -> {revision[:12]}")
        sync_script = f"""
set -euo pipefail
mkdir -p {shlex.quote(str(Path(repo_dir).parent))}
if [ ! -d {shlex.quote(repo_dir + '/.git')} ]; then
  git clone {shlex.quote(repo_url)} {shlex.quote(repo_dir)}
fi
git -C {shlex.quote(repo_dir)} fetch --all --tags -q
git -C {shlex.quote(repo_dir)} checkout -q --detach {shlex.quote(revision)}
mkdir -p {shlex.quote(repo_dir + '/config')}
"""
        res = remote_shell(nodes, node, sync_script)
        if res.returncode != 0:
            raise SystemExit(f"{name}: git sync failed: {res.stderr.strip()}")

        subprocess.run(
            [
                "ssh",
                *ssh_options(),
                f"{nodes['ssh_user']}@{name}",
                f"cat > {shlex.quote(repo_dir + '/' + nodes_rel)}",
            ],
            input=nodes_text,
            text=True,
            check=True,
        )
        if site_text is not None:
            subprocess.run(
                [
                    "ssh",
                    *ssh_options(),
                    f"{nodes['ssh_user']}@{name}",
                    f"cat > {shlex.quote(repo_dir + '/' + cluster_recipe.SITE_FILE)}",
                ],
                input=site_text,
                text=True,
                check=True,
            )

        if have_local_image:
            remote_id = remote_shell(
                nodes,
                node,
                f"docker image inspect --format '{{{{.Id}}}}' {shlex.quote(image)} 2>/dev/null || true",
            ).stdout.strip()
            if remote_id == wanted_img_id:
                print(f"[{name}] image {image} already up to date ({wanted_img_id[:19]})")
            else:
                target = transfer_target(nodes, node)
                print(f"[{name}] streaming image {image} via {target}")
                stream_cmd = (
                    f"docker image save {shlex.quote(image)} | zstd -T0 -1 | "
                    f"ssh {' '.join(shlex.quote(o) for o in ssh_options())} {shlex.quote(target)} "
                    f"'zstd -d | docker image load'"
                )
                subprocess.run(["bash", "-o", "pipefail", "-c", stream_cmd], check=True)

    print("cluster sync complete.")
    return 0


def command_cluster_start(args: argparse.Namespace) -> int:
    cluster, nodes, upstreams = configuration(args)
    errors, warnings = offline_problems(cluster, nodes, upstreams)
    for w in warnings:
        print(f"warning: {w}")
    if errors:
        raise SystemExit("\n".join(errors))

    ordered = sorted(nodes["nodes"], key=lambda n: int(n["rank"]))
    workers_then_head = [n for n in reversed(ordered) if not n.get("head")] + [
        n for n in ordered if n.get("head")
    ]
    cname = cluster["container"]["name"]
    repo_dir = repository_path(cluster)
    cache_dir = host_path(cluster, "{checkout}/cache")
    host_cfg = cluster.get("host", {})

    print(
        f"cluster start plan: shape={cluster.get('shape', 'custom')} "
        f"order={[n['name'] for n in workers_then_head]} container={cname}"
    )
    if args.verbose or not args.apply:
        for node in workers_then_head:
            print(f"# rank {node['rank']} ({node['name']}):")
            print(shlex.join(rendered_docker_command(cluster, node)))
    if not args.apply:
        print("dry-run complete (pass --apply to start workers, head, and memguard)")
        return 0

    for node in workers_then_head:
        name = node["name"]
        docker_cmd = shlex.join(rendered_docker_command(cluster, node))
        replace_snippet = (
            f"if docker inspect {shlex.quote(cname)} >/dev/null 2>&1; then "
            f"mkdir -p /var/tmp/spark-logs && "
            f"ts=$(date -u +%Y%m%dT%H%M%SZ) && "
            f"docker logs --timestamps {shlex.quote(cname)} > "
            f"\"/var/tmp/spark-logs/${{ts}}-{cname}-$(hostname).log\" 2>&1 || true; "
            f"docker rm -f {shlex.quote(cname)} >/dev/null 2>&1 || true; "
            f"fi"
            if args.replace
            else f"if docker inspect {shlex.quote(cname)} >/dev/null 2>&1; then "
            f"echo 'container {cname} already exists (pass --replace)'; exit 1; fi"
        )
        start_script = f"""
set -euo pipefail
mkdir -p {shlex.quote(cache_dir)}
{replace_snippet}
{PRE_START_HUGEPAGES_GUARD_SNIPPET}
{docker_cmd} >/dev/null
if [ -x {shlex.quote(repo_dir + '/scripts/memguard-start.sh')} ]; then
  {shlex.quote(repo_dir + '/scripts/memguard-start.sh')} \
    {shlex.quote(cname)} \
    startup \
    {int(host_cfg.get('startup_memguard_gib', 5))} \
    {host_cfg.get('startup_memguard_interval_seconds', 0.25)} \
    {int(host_cfg.get('startup_memguard_wait_seconds', 120))} \
    running >/dev/null 2>&1 || echo "warning: startup memguard not armed on $(hostname) (requires passwordless sudo systemd-run)" >&2
fi
"""
        print(f"[{name}] starting rank {node['rank']}")
        res = remote_shell(nodes, node, start_script)
        if res.returncode != 0:
            raise SystemExit(
                f"{name}: failed to start rank {node['rank']}: {res.stderr.strip() or res.stdout.strip()}"
            )

    head = next(n for n in ordered if n.get("head"))
    head_ip = head.get("control_ip") or head["management_ip"]
    ready_url = f"http://{head_ip}:8000/v1/models"
    timeout_s = int(cluster.get("deployment", {}).get("ready_timeout_seconds", 3600))
    print(f"waiting up to {timeout_s}s for API readiness at {ready_url} ...")
    deadline = time.monotonic() + timeout_s
    checks = 0
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(ready_url, timeout=5.0) as resp:
                if resp.status == 200:
                    steady_script = (
                        f"if [ -x {shlex.quote(repo_dir + '/scripts/memguard-start.sh')} ]; then "
                        f"{shlex.quote(repo_dir + '/scripts/memguard-start.sh')} "
                        f"{shlex.quote(cname)} steady "
                        f"{int(host_cfg.get('memguard_gib', 3))} "
                        f"{host_cfg.get('memguard_interval_seconds', 2)} 0 running "
                        f"{int(host_cfg.get('memguard_warn_gib', 0))} >/dev/null 2>&1 || true; fi"
                    )
                    for n in ordered:
                        remote_shell(nodes, n, steady_script)
                    print(f"cluster READY at {ready_url}")
                    return 0
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
        checks += 1
        if checks % 3 == 0:
            st = remote_shell(
                nodes,
                head,
                f"docker inspect -f '{{{{.State.Status}}}}:{{{{.State.ExitCode}}}}' {shlex.quote(cname)} 2>/dev/null || echo absent",
            ).stdout.strip()
            if st.startswith("exited:") or st == "absent":
                logs = remote_shell(
                    nodes, head, f"docker logs --tail 40 {shlex.quote(cname)} 2>&1 || true"
                ).stdout
                raise SystemExit(
                    f"head container {cname} terminated during startup ({st}):\n{logs}"
                )
        time.sleep(5.0)
    raise SystemExit(f"timed out waiting for {ready_url} after {timeout_s}s")


def command_cluster_stop(args: argparse.Namespace) -> int:
    cluster, nodes, _ = configuration(args)
    cname = cluster["container"]["name"]
    ordered = sorted(nodes["nodes"], key=lambda n: int(n["rank"]))

    print(
        f"cluster stop plan: container={cname} remove={bool(args.remove)} "
        f"nodes={[n['name'] for n in ordered]}"
    )
    if not args.apply:
        print("dry-run complete (pass --apply to stop containers and memguard)")
        return 0

    def stop_one(node: dict) -> tuple[str, int, str]:
        unit = f"{cname}-memguard.service"
        log_capture = (
            f"if docker inspect {shlex.quote(cname)} >/dev/null 2>&1; then "
            f"mkdir -p /var/tmp/spark-logs && "
            f"ts=$(date -u +%Y%m%dT%H%M%SZ) && "
            f"docker logs --timestamps {shlex.quote(cname)} > "
            f"\"/var/tmp/spark-logs/${{ts}}-{cname}-$(hostname).log\" 2>&1 || true; "
            f"fi"
        )
        rm_cmd = (
            f"{log_capture}\ndocker rm -f {shlex.quote(cname)} >/dev/null 2>&1 || true"
            if args.remove
            else (
                f"if [ \"$(docker inspect -f '{{{{.State.Running}}}}' {shlex.quote(cname)} 2>/dev/null || true)\" = \"true\" ]; then "
                f"docker stop {shlex.quote(cname)} >/dev/null 2>&1 || true; "
                f"fi"
            )
        )
        # Bracket-escape [m]emguard so pkill -f never matches its own remote bash -lc command line.
        script = f"""
set -u
sudo -n systemctl stop {shlex.quote(unit)} >/dev/null 2>&1 || true
sudo -n systemctl reset-failed {shlex.quote(unit)} >/dev/null 2>&1 || true
pkill -f "[m]emguard[.]sh" >/dev/null 2>&1 || true
{rm_cmd}
"""
        res = remote_shell(nodes, node, script)
        return node["name"], res.returncode, res.stderr.strip()

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(ordered))) as pool:
        for name, code, err in pool.map(stop_one, ordered):
            if code != 0:
                raise SystemExit(f"{name}: stop failed: {err}")
            print(f"[{name}] stopped {cname}")
    return 0
