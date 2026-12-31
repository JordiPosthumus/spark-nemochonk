# SPDX-License-Identifier: Apache-2.0
"""Coordinated multi-node sync, workers-first startup, stop, and status (`bin/spark cluster`)."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
from pathlib import Path
import shlex
import subprocess
import sys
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
    served_model_names,
    ssh_options,
    transfer_target,
)
from .doctor import offline_problems
from .guard_readiness import (
    verify_api_readiness,
    verify_guard_readiness_rank,
)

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


def _guard_status_paths(cname: str) -> tuple[str, str]:
    return (
        f"/var/tmp/spark-guard/{cname}-startup.json",
        f"/var/tmp/spark-guard/{cname}-steady.json",
    )


def _unwind_started_attempt(
    nodes: dict,
    started_nodes: list[dict],
    *,
    cname: str,
    repo_dir: str,
) -> list[str]:
    """Stop guard/containers created by this start attempt, preserving logs.

    Only nodes confirmed started by the current attempt are touched; unrelated
    pre-existing resources are never modified.  The gateway is intentionally
    not resumed here: startup failed verification, so the ring must stay
    unavailable to routing until an operator or recovery owner re-verifies it.
    """
    unit = f"{cname}-memguard.service"
    failures: list[str] = []

    def stop_one(node: dict) -> tuple[str, str | None]:
        script = f"""
set -u
sudo -n systemctl stop {shlex.quote(unit)} >/dev/null 2>&1 || true
sudo -n systemctl reset-failed {shlex.quote(unit)} >/dev/null 2>&1 || true
pkill -f "[m]emguard[.]sh" >/dev/null 2>&1 || true
if docker inspect {shlex.quote(cname)} >/dev/null 2>&1; then
  mkdir -p /var/tmp/spark-logs
  ts=$(date -u +%Y%m%dT%H%M%SZ)
  docker logs --timestamps {shlex.quote(cname)} > "/var/tmp/spark-logs/${{ts}}-{cname}-$(hostname)-startup-failure.log" 2>&1 || true
  docker rm -f {shlex.quote(cname)} >/dev/null 2>&1 || true
fi
"""
        res = remote_shell(nodes, node, script)
        return node["name"], (res.stderr.strip() or res.stdout.strip() or None) if res.returncode != 0 else None

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(started_nodes))) as pool:
        for name, err in pool.map(stop_one, started_nodes):
            if err:
                failures.append(f"{name}: unwind failed ({err[:200]})")
    return failures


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
    guard_start = repo_dir + "/scripts/memguard-start.sh"
    guard_start_q = shlex.quote(guard_start)
    cname_q = shlex.quote(cname)
    unit_q = shlex.quote(f"{cname}-memguard.service")
    startup_status, steady_status = _guard_status_paths(cname)
    startup_status_q = shlex.quote(startup_status)
    steady_status_q = shlex.quote(steady_status)
    startup_gib = int(host_cfg.get("startup_memguard_gib", 5))
    startup_interval = host_cfg.get("startup_memguard_interval_seconds", 0.25)
    startup_wait = int(host_cfg.get("startup_memguard_wait_seconds", 120))
    steady_gib = int(host_cfg.get("memguard_gib", 3))
    steady_interval = host_cfg.get("memguard_interval_seconds", 2)
    steady_warn_gib = int(host_cfg.get("memguard_warn_gib", 0))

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

    started_nodes: list[dict] = []
    for node in workers_then_head:
        name = node["name"]
        docker_cmd = shlex.join(rendered_docker_command(cluster, node))
        replace_snippet = (
            f"if docker inspect {cname_q} >/dev/null 2>&1; then "
            f"mkdir -p /var/tmp/spark-logs && "
            f"ts=$(date -u +%Y%m%dT%H%M%SZ) && "
            f"docker logs --timestamps {cname_q} > "
            f"\"/var/tmp/spark-logs/${{ts}}-{cname}-$(hostname).log\" 2>&1 || true; "
            f"docker rm -f {cname_q} >/dev/null 2>&1 || true; "
            f"fi"
            if args.replace
            else f"if docker inspect {cname_q} >/dev/null 2>&1; then "
            f"echo 'container {cname} already exists (pass --replace)'; exit 1; fi"
        )
        # If arming the startup guard or starting the container fails on this
        # rank, remove only what this attempt created and preserve its log.
        start_script = f"""
set -euo pipefail
mkdir -p {shlex.quote(cache_dir)} /var/tmp/spark-guard
rm -f {startup_status_q}
{replace_snippet}
{PRE_START_HUGEPAGES_GUARD_SNIPPET}
started_here=false
cleanup_rank() {{
  rc=$?
  if [ "$rc" -ne 0 ] && [ "$started_here" = "true" ]; then
    if docker inspect {cname_q} >/dev/null 2>&1; then
      mkdir -p /var/tmp/spark-logs
      ts=$(date -u +%Y%m%dT%H%M%SZ)
      docker logs --timestamps {cname_q} > "/var/tmp/spark-logs/${{ts}}-{cname}-$(hostname)-rank-start-failure.log" 2>&1 || true
    fi
    sudo -n systemctl stop {unit_q} >/dev/null 2>&1 || true
    sudo -n systemctl reset-failed {unit_q} >/dev/null 2>&1 || true
    pkill -f "[m]emguard[.]sh" >/dev/null 2>&1 || true
    docker rm -f {cname_q} >/dev/null 2>&1 || true
  fi
  # Do NOT call `exit` here.  `remote_shell` runs this script in a login bash;
  # on Spark nodes (~/.bash_logout runs `clear_console -q`, which returns 1)
  # calling `exit` from an EXIT trap under `set -e` makes bash 5.2 abort with
  # `pop_var_context: head of shell_variables not a function context` and
  # leaves the just-started container and memguard behind.  Letting the EXIT
  # trap return preserves the pre-trap exit status without that login-shell
  # cleanup path being able to clobber it.
}}
trap cleanup_rank EXIT
started_here=true
{docker_cmd} >/dev/null
if [ ! -x {guard_start_q} ]; then
  echo "startup memguard helper missing: {guard_start}" >&2
  exit 1
fi
MEMGUARD_STATUS_FILE={startup_status_q} {guard_start_q} \
  {cname_q} startup {startup_gib} {startup_interval} {startup_wait} running
"""
        print(f"[{name}] starting rank {node['rank']}")
        res = remote_shell(nodes, node, start_script)
        if res.returncode != 0:
            unwind_errors = _unwind_started_attempt(
                nodes, started_nodes, cname=cname, repo_dir=repo_dir
            )
            detail = res.stderr.strip() or res.stdout.strip()
            if unwind_errors:
                detail += "; " + "; ".join(unwind_errors)
            raise SystemExit(
                f"{name}: failed to start rank {node['rank']}: {detail}"
            )
        started_nodes.append(node)

    head = next(n for n in ordered if n.get("head"))
    head_ip = head.get("control_ip") or head["management_ip"]
    base_url = f"http://{head_ip}:8000"
    models = served_model_names(cluster)
    model_name = models[0] if models else "NemoChonkFlash"
    timeout_s = int(cluster.get("deployment", {}).get("ready_timeout_seconds", 3600))
    deadline = time.monotonic() + timeout_s
    print(
        f"waiting up to {timeout_s}s for verified API readiness at {base_url} "
        f"(health, expected model, tiny positive-token inference)"
    )
    checks = 0
    last_api = None
    while True:
        try:
            last_api = verify_api_readiness(
                base_url,
                model_name,
                accepted_models=models,
                timeout_s=min(180.0, max(60.0, timeout_s)),
            )
            if last_api.ok:
                break
        except Exception as exc:  # noqa: BLE001
            last_api = None
            print(f"readiness probe error: {exc}", file=sys.stderr)
        if time.monotonic() >= deadline:
            unwind_errors = _unwind_started_attempt(
                nodes, started_nodes, cname=cname, repo_dir=repo_dir
            )
            problems = list(getattr(last_api, "problems", ()) or ())
            detail = "; ".join(problems) if problems else "no readiness response"
            if unwind_errors:
                detail += "; " + "; ".join(unwind_errors)
            raise SystemExit(
                f"timed out waiting for verified API readiness at {base_url} after "
                f"{timeout_s}s: {detail}"
            )
        checks += 1
        if checks % 3 == 0:
            dead: list[str] = []
            for n in ordered:
                st = remote_shell(
                    nodes,
                    n,
                    f"docker inspect -f '{{{{.State.Status}}}}:{{{{.State.ExitCode}}}}' {cname_q} 2>/dev/null || echo absent",
                ).stdout.strip()
                if st != "running:0":
                    dead.append(f"{n['name']}={st or 'unknown'}")
            if dead:
                unwind_errors = _unwind_started_attempt(
                    nodes, started_nodes, cname=cname, repo_dir=repo_dir
                )
                detail = "rank container died during readiness: " + ", ".join(dead)
                if unwind_errors:
                    detail += "; " + "; ".join(unwind_errors)
                raise SystemExit(detail)
        time.sleep(5.0)

    # API is healthy; arm the steady guard on every rank and require its first
    # protected sample before declaring readiness.
    arm_failures: list[str] = []
    steady_script = f"""
set -euo pipefail
mkdir -p /var/tmp/spark-guard
rm -f {steady_status_q}
MEMGUARD_STATUS_FILE={steady_status_q} {guard_start_q} \
  {cname_q} steady {steady_gib} {steady_interval} 0 running {steady_warn_gib}
"""
    for node in ordered:
        res = remote_shell(nodes, node, steady_script)
        if res.returncode != 0:
            arm_failures.append(
                f"{node['name']}: steady memguard arm failed: "
                f"{res.stderr.strip() or res.stdout.strip()}"
            )
    if arm_failures:
        unwind_errors = _unwind_started_attempt(
            nodes, started_nodes, cname=cname, repo_dir=repo_dir
        )
        detail = "; ".join(arm_failures)
        if unwind_errors:
            detail += "; " + "; ".join(unwind_errors)
        raise SystemExit(detail)

    guard_snapshots = []
    guard_problems: list[str] = []
    expected_threshold_kib = steady_gib * 1024 * 1024
    expected_warn_kib = steady_warn_gib * 1024 * 1024
    guard_deadline = time.monotonic() + min(60.0, max(10.0, float(startup_wait)))
    try:
        while True:
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=max(1, len(ordered))
            ) as pool:
                snaps = list(
                    pool.map(
                        lambda n: verify_guard_readiness_rank(
                            nodes,
                            n,
                            cname=cname,
                            phase="steady",
                            expected_threshold_kib=expected_threshold_kib,
                            expected_warn_kib=expected_warn_kib,
                            expected_interval=str(steady_interval),
                            status_file=steady_status,
                            now_epoch=time.time(),
                            max_age_s=61.0,
                        ),
                        ordered,
                    )
                )
            guard_snapshots = [snap.to_dict() for snap in snaps]
            guard_problems = [
                f"{snap.name}: {problem}"
                for snap in snaps
                for problem in snap.problems
            ]
            if not guard_problems:
                break
            if time.monotonic() >= guard_deadline:
                raise RuntimeError("; ".join(guard_problems))
            time.sleep(1.0)
        after_api = verify_api_readiness(
            base_url,
            model_name,
            accepted_models=models,
            timeout_s=min(180.0, max(60.0, timeout_s)),
        )
        if not after_api.ok:
            raise RuntimeError(
                "API failed post-guard verification: " + "; ".join(after_api.problems)
            )
    except Exception as exc:  # noqa: BLE001
        unwind_errors = _unwind_started_attempt(
            nodes, started_nodes, cname=cname, repo_dir=repo_dir
        )
        detail = str(exc)
        if unwind_errors:
            detail += "; " + "; ".join(unwind_errors)
        raise SystemExit(f"startup readiness verification failed: {detail}") from exc

    print(f"guard readiness verified on all {len(guard_snapshots)} ranks; API healthy and tiny inference succeeded")
    print(f"cluster READY at {base_url}")
    return 0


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
