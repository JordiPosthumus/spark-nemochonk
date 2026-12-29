# SPDX-License-Identifier: Apache-2.0
"""Offline repository validation and live cluster diagnostics (`bin/spark doctor`)."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
from pathlib import Path
import shlex

from .config import (
    ROOT,
    cluster_recipe,
    configuration,
    host_path,
    remote_shell,
    sha256_file,
    source_labels,
    topology,
)

HARDWARE_CLOCK_FIX = "sudo scripts/configure-time-sync"
HUGEPAGES_RELEASE_FIX = (
    "sudo sh -c 'for k in 524288 32768 2048; do "
    "p=/sys/kernel/mm/hugepages/hugepages-${k}kB/nr_hugepages; "
    "[ -w \"$p\" ] && echo 0 > \"$p\"; done'"
)
LATCHED_CLOCK_MHZ = 1400


def hugepage_reservation_problems(
    node_name: str, facts: dict[str, str]
) -> tuple[list[str], list[str]]:
    """Refuse/flag lingering Hugetlb reservations on GB10 UMA (`christopherowen/spark-ds41f` `e8097166a`).

    If a memory-ordering / buddy-compaction pass timed out or `vm.nr_hugepages` was
    left non-zero on the host, those huge pages remain pinned outside the normal
    page allocator and starve CUDA + KV-cache unified-memory allocations at startup.
    """
    errors: list[str] = []
    warnings: list[str] = []

    worker_state = (facts.get("order_free_mem_worker") or "").strip()
    pools_raw = (facts.get("nr_hugepages_pools") or "").strip().strip(",")
    raw_total = (facts.get("hugepages_total") or "").strip()

    hp_total = 0
    if raw_total:
        try:
            hp_total = int(raw_total)
        except ValueError:
            warnings.append(
                f"{node_name}: cannot parse HugePages_Total={raw_total!r} from /proc/meminfo"
            )

    if worker_state == "active":
        errors.append(
            f"{node_name}: lingering `--spark-order-free-memory` worker is still running "
            f"(HugePages_Total={hp_total}); terminate it and release huge pages via `{HUGEPAGES_RELEASE_FIX}`"
        )
    elif hp_total > 0 or pools_raw:
        detail = f"HugePages_Total={hp_total}"
        if pools_raw:
            detail += f" ({pools_raw})"
        errors.append(
            f"{node_name}: non-zero Hugetlb reservation ({detail}) locks unified memory away "
            f"from CUDA/KV-cache startup; reset huge pages to 0 via `{HUGEPAGES_RELEASE_FIX}`"
        )
    return errors, warnings


def hardware_clock_write_warnings(
    node_name: str, facts: dict[str, str]
) -> list[str]:
    """Warn when the kernel's periodic hardware-clock write (`CONFIG_RTC_SYSTOHC`) is armed.

    While an NTP daemon clears `STA_UNSYNC`, the Linux kernel writes system time
    to the hardware clock (`rtc-efi`) after initial sync and every 11 minutes.
    On GB10, `UEFI SetTime` shares the Embedded Controller mailbox with fan and
    thermal traffic without locking; a collision can stop EC power-limit updates
    and latch the GPU clock (`~550–1,020 MHz` at `~10–12 W`) until AC power is
    physically removed. `chrony` without `rtcsync` keeps `STA_UNSYNC=1`.
    """
    value = facts.get("kernel_clock")
    if value is None:
        return []
    unsync, _, devices = value.partition("|")
    if not devices:
        return []
    if unsync not in ("0", "1"):
        return [
            f"{node_name}: cannot read the kernel's NTP status (adjtimex through python3)"
        ]
    if unsync == "1":
        return []
    return [
        f"{node_name}: the kernel writes the hardware clock ({devices}) at every NTP sync and "
        "every 11 minutes after; on a GB10 that write can collide with fan and thermal "
        "traffic in the embedded controller and latch the GPU clock until AC power is "
        f"removed; run `{HARDWARE_CLOCK_FIX}`"
    ]


def clock_latch_problems(
    node_name: str,
    facts: dict[str, str],
    serving: bool,
) -> tuple[list[str], list[str]]:
    """Return `(errors, warnings)` when a serving GB10 GPU is held below `LATCHED_CLOCK_MHZ` (`1400 MHz`).

    With a serving CUDA context active, a healthy GB10 stays in `P0` above
    `2,150 MHz`. The GB10 EC clock latch clamps SM/graphics clocks onto a
    `~550–1,020 MHz` (`10–14 W`) plateau with `0x0` throttle reasons until the
    host is powered off and AC power is unplugged for 60 seconds.
    """
    if not serving:
        return [], []
    clock, _, power = facts.get("gpu", "").partition(",")
    try:
        clock_mhz = float(clock)
    except ValueError:
        return [], [f"{node_name}: cannot read the GPU clock"]
    if clock_mhz >= LATCHED_CLOCK_MHZ:
        return [], []
    return (
        [
            f"{node_name}: GPU clock is {clock_mhz:.0f} MHz at {power.strip() or '?'} W while serving "
            f"(< {LATCHED_CLOCK_MHZ} MHz); the GB10 EC clock latch holds it there until poweroff + 60s AC power removal"
        ],
        [],
    )


def _check_patch_series(series_rel: str) -> list[str]:
    problems: list[str] = []
    series_path = ROOT / series_rel
    if not series_path.is_file():
        return [f"missing patch series file: {series_rel}"]
    entries = [
        line.strip()
        for line in series_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    if not entries:
        problems.append(f"patch series {series_rel} is empty")
    parent = series_path.parent
    for entry in entries:
        if not (parent / entry).is_file():
            problems.append(f"{series_rel}: missing patch file {(parent / entry).relative_to(ROOT)}")
    return problems


def _check_vendor_archives(upstreams: dict) -> list[str]:
    problems: list[str] = []
    b12x = upstreams.get("sources", {}).get("b12x", {})
    archive_rel = b12x.get("path", "docker/vendor/b12x-84fa0d61.tar.gz")
    sha_rel = b12x.get("sha256_file", "docker/vendor/SHA256SUMS")
    archive_path = ROOT / archive_rel
    sha_path = ROOT / sha_rel
    if not archive_path.is_file():
        problems.append(f"missing vendored archive: {archive_rel}")
        return problems
    if not sha_path.is_file():
        problems.append(f"missing vendor SHA256SUMS: {sha_rel}")
        return problems
    expected = None
    for line in sha_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) == 2 and parts[1].lstrip("*") == archive_path.name:
            expected = parts[0]
            break
    if expected is None:
        problems.append(f"{sha_rel} has no digest entry for {archive_path.name}")
    else:
        actual = sha256_file(archive_path)
        if actual != expected:
            problems.append(
                f"{archive_rel}: SHA256 {actual} does not match {expected} in {sha_rel}"
            )
    return problems


def offline_problems(
    cluster: dict, nodes: dict, upstreams: dict
) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []

    errors.extend(_check_patch_series("patches/nccl/series"))
    errors.extend(_check_patch_series("patches/sparknet/series"))
    errors.extend(_check_patch_series("patches/vllm/series"))
    errors.extend(_check_vendor_archives(upstreams))
    if not (ROOT / "packages/spark_nemochonk/pyproject.toml").is_file():
        errors.append("missing packages/spark_nemochonk/pyproject.toml")
    if not (ROOT / "packages/spark_nemochonk/spark_nemochonk/csrc/zero_skip.cu").is_file():
        errors.append("missing packages/spark_nemochonk/spark_nemochonk/csrc/zero_skip.cu")
    if not (ROOT / "packages/spark_nemochonk/spark_nemochonk/csrc/bf12_unpack_gemm.cu").is_file():
        errors.append("missing packages/spark_nemochonk/spark_nemochonk/csrc/bf12_unpack_gemm.cu")
    if not (ROOT / "packages/spark_nemochonk/spark_nemochonk/csrc/cert2_lmhead.cu").is_file():
        errors.append("missing packages/spark_nemochonk/spark_nemochonk/csrc/cert2_lmhead.cu")
    if not (ROOT / "packages/spark_nemochonk/spark_nemochonk/csrc/l2_prefetch.cu").is_file():
        errors.append("missing packages/spark_nemochonk/spark_nemochonk/csrc/l2_prefetch.cu")
    if not (ROOT / "packages/spark_nemochonk/spark_nemochonk/csrc/fused_roce_wideresidual.cu").is_file():
        errors.append("missing packages/spark_nemochonk/spark_nemochonk/csrc/fused_roce_wideresidual.cu")
    if not (ROOT / "packages/spark_nemochonk/spark_nemochonk/csrc/sm121_dsa_common.cuh").is_file():
        errors.append("missing packages/spark_nemochonk/spark_nemochonk/csrc/sm121_dsa_common.cuh")
    if not (ROOT / "packages/spark_nemochonk/spark_nemochonk/csrc/sm121_dsa_indexer.cu").is_file():
        errors.append("missing packages/spark_nemochonk/spark_nemochonk/csrc/sm121_dsa_indexer.cu")
    if not (ROOT / "packages/spark_nemochonk/spark_nemochonk/sm121_dsa.py").is_file():
        errors.append("missing packages/spark_nemochonk/spark_nemochonk/sm121_dsa.py")
    if not (ROOT / "packages/spark_nemochonk/spark_nemochonk/csrc/sm121_gdp.cu").is_file():
        errors.append("missing packages/spark_nemochonk/spark_nemochonk/csrc/sm121_gdp.cu")
    if not (ROOT / "packages/spark_nemochonk/spark_nemochonk/sm121_gdp.py").is_file():
        errors.append("missing packages/spark_nemochonk/spark_nemochonk/sm121_gdp.py")
    if not (ROOT / "packages/spark_nemochonk/spark_nemochonk/pretrim_moe.py").is_file():
        errors.append("missing packages/spark_nemochonk/spark_nemochonk/pretrim_moe.py")
    if not (ROOT / "packages/spark_nemochonk/spark_nemochonk/csrc/direct_pread.c").is_file():
        errors.append("missing packages/spark_nemochonk/spark_nemochonk/csrc/direct_pread.c")
    if not (ROOT / "docker/Dockerfile").is_file():
        errors.append("missing docker/Dockerfile")

    cap_errors, cap_warnings = cluster_recipe.capture_problems(cluster)
    errors.extend(cap_errors)
    warnings.extend(cap_warnings)
    errors.extend(topology.problems(cluster, nodes))

    env = cluster.get("environment", {})
    if env.get("VLLM_PLUGINS") == "":
        errors.append(
            "environment.VLLM_PLUGINS is empty (''), which disables spark_nemochonk.plugin:register"
        )
    return errors, warnings


def _probe_live_node(
    cluster: dict, nodes: dict, node: dict
) -> tuple[str, list[str], list[str], str]:
    name = node["name"]
    errors: list[str] = []
    warnings: list[str] = []
    snap_host = host_path(cluster, cluster_recipe.model_snapshot(cluster))
    image = cluster["container"]["image"]
    cname = cluster["container"]["name"]
    node_hcas = topology.hcas(cluster, node)
    hca_list = " ".join(shlex.quote(h) for h in node_hcas)

    script = f"""
set -u
echo "KERNEL=$(uname -r)"
echo "PAGESIZE=$(getconf PAGESIZE)"
echo "MEMAVAIL_KB=$(awk '/MemAvailable/{{print $2}}' /proc/meminfo)"
echo "HUGEPAGES_TOTAL=$(awk '/^HugePages_Total:/{{print $2}}' /proc/meminfo 2>/dev/null || echo 0)"
hp_pools=$(for _k in 524288 32768 2048; do p="/sys/kernel/mm/hugepages/hugepages-${{_k}}kB/nr_hugepages"; if [ -r "$p" ]; then v=$(cat "$p" 2>/dev/null || echo 0); if [ "${{v:-0}}" != "0" ]; then printf '%skB=%s,' "$_k" "$v"; fi; fi; done)
echo "NR_HUGEPAGES_POOLS=${{hp_pools}}"
echo "ORDER_FREE_MEM_WORKER=$(pgrep -f '[p]ython3 - --spark-order-free-memory' >/dev/null 2>&1 && echo active || echo none)"
echo "GDM3=$(systemctl is-enabled gdm3 2>/dev/null || echo absent)"
echo "DISPLAY_MGR_LINK=$([ -e /etc/systemd/system/display-manager.service ] && echo present || echo absent)"
echo "MAXTEMP_MC=$(cat /sys/class/thermal/thermal_zone*/temp 2>/dev/null | sort -nr | head -1)"
echo "RUNNING=$(docker inspect -f '{{{{.State.Running}}}}' {shlex.quote(cname)} 2>/dev/null || echo false)"
echo "GPU=$(nvidia-smi --query-gpu=clocks.sm,power.draw --format=csv,noheader,nounits 2>/dev/null | head -1)"
unsync_bit=$(python3 -c 'import ctypes; b = ctypes.create_string_buffer(256); print("" if ctypes.CDLL(None).adjtimex(b) < 0 else (int.from_bytes(b.raw[40:44], "little") >> 6) & 1)' 2>/dev/null || true)
rtc_devs=$(for r in /sys/class/rtc/rtc*; do [ -e "$r/name" ] && awk '{{print $1}}' "$r/name"; done | paste -sd, -)
echo "KERNEL_CLOCK=${{unsync_bit}}|${{rtc_devs}}"
if [ -d {shlex.quote(snap_host)} ]; then
  echo "MODEL_DIR=present"
  [ -f {shlex.quote(snap_host + '/params.json')} ] && echo "PARAMS_JSON=present" || echo "PARAMS_JSON=missing"
  [ -f {shlex.quote(snap_host + '/tekken.json')} ] && echo "TEKKEN_JSON=present" || echo "TEKKEN_JSON=missing"
  echo "SAFETENSORS=$(ls {shlex.quote(snap_host)}/*.safetensors 2>/dev/null | wc -l | tr -d ' ')"
else
  echo "MODEL_DIR=missing"
fi
if docker image inspect {shlex.quote(image)} >/dev/null 2>&1; then
  echo "IMAGE=present"
  echo "LABELS=$(docker image inspect --format '{{{{json .Config.Labels}}}}' {shlex.quote(image)})"
else
  echo "IMAGE=missing"
fi
echo "---GIDS---"
for h in {hca_list}; do
  if [ ! -d "/sys/class/infiniband/$h/ports/1/gids" ]; then
    echo "$h missing"
    continue
  fi
  for idx_path in /sys/class/infiniband/$h/ports/1/gids/*; do
    idx=$(basename "$idx_path")
    gid=$(cat "$idx_path" 2>/dev/null || true)
    gtype=$(cat "/sys/class/infiniband/$h/ports/1/gid_attrs/types/$idx" 2>/dev/null | tr -d ' \t\r\n')
    ndev=$(cat "/sys/class/infiniband/$h/ports/1/gid_attrs/ndevs/$idx" 2>/dev/null || true)
    if [ -n "$gid" ] && [ "$gid" != "0000:0000:0000:0000:0000:0000:0000:0000" ]; then
      echo "$h $idx ${{gtype:-unknown}} $gid ${{ndev:--}}"
    fi
  done
done
"""
    res = remote_shell(nodes, node, script)
    if res.returncode != 0:
        return (
            name,
            [f"{name}: SSH probe failed ({res.stderr.strip() or res.returncode})"],
            [],
            "unreachable",
        )

    kv: dict[str, str] = {}
    gid_lines: list[str] = []
    in_gids = False
    for line in res.stdout.splitlines():
        if line == "---GIDS---":
            in_gids = True
            continue
        if in_gids:
            gid_lines.append(line)
        elif "=" in line:
            k, _, v = line.partition("=")
            kv[k.strip()] = v.strip()

    wanted_page = int(cluster.get("host", {}).get("kernel", {}).get("page_size", 65536))
    actual_page = int(kv.get("PAGESIZE", "0") or 0)
    if actual_page and actual_page != wanted_page:
        warnings.append(
            f"{name}: kernel PAGESIZE={actual_page} (shape {cluster.get('shape')} targets {wanted_page}; "
            f"use --shape tp3-triangle-4k on stock 4 KiB kernels)"
        )

    gdm_state = kv.get("GDM3", "absent")
    if gdm_state not in ("masked", "masked-runtime", "absent", "not-found") or kv.get("DISPLAY_MGR_LINK") == "present":
        errors.append(
            f"{name}: display manager active/unmasked (gdm3={gdm_state!r}, display-manager.service={kv.get('DISPLAY_MGR_LINK')!r}); "
            "run `sudo systemctl mask gdm3 && sudo systemctl stop gdm3` to prevent hidden DRM/scanout unified-RAM allocations"
        )

    mem_gib = int(kv.get("MEMAVAIL_KB", "0") or 0) / (1024**2)
    temp_c = int(kv.get("MAXTEMP_MC", "0") or 0) / 1000.0
    if temp_c >= 75.0:
        warnings.append(f"{name}: hottest thermal zone is {temp_c:.1f} C")

    clock_facts = {
        "gpu": kv.get("GPU", ""),
        "kernel_clock": kv.get("KERNEL_CLOCK", ""),
    }
    warnings.extend(hardware_clock_write_warnings(name, clock_facts))
    latch_errs, latch_warns = clock_latch_problems(
        name, clock_facts, kv.get("RUNNING") == "true"
    )
    errors.extend(latch_errs)
    warnings.extend(latch_warns)

    hp_errs, hp_warns = hugepage_reservation_problems(
        name,
        {
            "hugepages_total": kv.get("HUGEPAGES_TOTAL", ""),
            "nr_hugepages_pools": kv.get("NR_HUGEPAGES_POOLS", ""),
            "order_free_mem_worker": kv.get("ORDER_FREE_MEM_WORKER", ""),
        },
    )
    errors.extend(hp_errs)
    warnings.extend(hp_warns)

    if kv.get("MODEL_DIR") != "present":
        errors.append(
            f"{name}: checkpoint directory missing at {snap_host} "
            "(run `bin/spark doctor --download` or configure model_override in config/site.json)"
        )
    else:
        if kv.get("PARAMS_JSON") != "present":
            errors.append(f"{name}: missing params.json in {snap_host}")
        if kv.get("TEKKEN_JSON") != "present":
            errors.append(f"{name}: missing tekken.json in {snap_host}")
        st_count = int(kv.get("SAFETENSORS", "0") or 0)
        if st_count == 0:
            errors.append(f"{name}: no .safetensors files found in {snap_host}")

    if kv.get("IMAGE") != "present":
        warnings.append(
            f"{name}: container image {image!r} not present yet (build with `bin/spark build image --apply` "
            "and distribute with `bin/spark cluster sync --apply`)"
        )
    else:
        try:
            labels = json.loads(kv.get("LABELS") or "{}") or {}
        except json.JSONDecodeError:
            labels = {}
        for label_key, expected_val in (
            cluster.get("container", {}).get("expected_labels", {}).items()
        ):
            actual_val = labels.get(label_key) or source_labels.get(
                labels, label_key.removeprefix(source_labels.PREFIX)
            )
            if actual_val != expected_val:
                warnings.append(
                    f"{name}: image {image} label {label_key}={actual_val!r}, expected {expected_val!r}"
                )

    if topology.transport(cluster) not in (topology.LOCAL, topology.SOCKET):
        for hca in node_hcas:
            if any(l.strip() == f"{hca} missing" for l in gid_lines):
                errors.append(f"{name}: RDMA HCA {hca} is missing under /sys/class/infiniband")
        errors.extend(topology.gid_subnet_problems(node, "\n".join(gid_lines)))

    summary = (
        f"{name} (rank {node['rank']}): kernel={kv.get('KERNEL', '?')}, "
        f"page={actual_page}B, MemAvailable={mem_gib:.1f} GiB, "
        f"max_temp={temp_c:.1f}C, gdm3={gdm_state}, image={kv.get('IMAGE', '?')}"
    )
    return name, errors, warnings, summary


def command_doctor(args: argparse.Namespace) -> int:
    cluster, nodes, upstreams = configuration(args)
    errors, warnings = offline_problems(cluster, nodes, upstreams)

    shape = cluster.get("shape", "custom")
    tp = topology.tensor_parallel_size(cluster)
    transport = topology.transport(cluster)
    print(
        f"spark-nemochonk doctor: shape={shape} nodes={len(nodes['nodes'])} "
        f"tp={tp} fabric={transport} image={cluster['container']['image']}"
    )

    if getattr(args, "download", False):
        dl_cmd = cluster_recipe.model_download(cluster)
        if not dl_cmd:
            raise SystemExit(
                "selected model profile is not a Hugging Face hub snapshot; cannot auto-generate `hf download`"
            )
        for node in nodes["nodes"]:
            print(f"[{node['name']}] running: {dl_cmd}")
            res = remote_shell(nodes, node, dl_cmd)
            if res.returncode != 0:
                errors.append(
                    f"{node['name']}: download failed ({res.stderr.strip() or res.stdout.strip()})"
                )

    if getattr(args, "live", False):
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=max(1, len(nodes["nodes"]))
        ) as pool:
            futures = [
                pool.submit(_probe_live_node, cluster, nodes, node)
                for node in sorted(nodes["nodes"], key=lambda n: int(n["rank"]))
            ]
            for fut in futures:
                _, n_err, n_warn, summary = fut.result()
                print(f"  {summary}")
                errors.extend(n_err)
                warnings.extend(n_warn)

    for warn in warnings:
        print(f"warning: {warn}")
    for err in errors:
        print(f"error: {err}")

    if errors:
        print(f"doctor FAILED ({len(errors)} error(s), {len(warnings)} warning(s))")
        return 1
    print(f"doctor OK ({len(warnings)} warning(s))")
    return 0
