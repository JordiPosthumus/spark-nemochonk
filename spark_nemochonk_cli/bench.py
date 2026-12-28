# SPDX-License-Identifier: Apache-2.0
"""Qualification benchmark and accuracy-gate runner (`bin/spark bench`)."""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import json
from pathlib import Path
import subprocess
import sys
import time
import urllib.error
import urllib.request

from .config import ROOT, configuration, remote_shell, served_model_names

MAX_BENCH_THERMAL_C = 55.0


def _check_live_preflight(cluster: dict, nodes: dict, base_url: str) -> list[str]:
    problems: list[str] = []

    def check_temp(node: dict) -> str | None:
        res = remote_shell(
            nodes,
            node,
            "cat /sys/class/thermal/thermal_zone*/temp 2>/dev/null | sort -nr | head -1",
        )
        if res.returncode != 0 or not res.stdout.strip().isdigit():
            return f"{node['name']}: could not read thermal zones"
        temp_c = int(res.stdout.strip()) / 1000.0
        if temp_c >= MAX_BENCH_THERMAL_C:
            return (
                f"{node['name']}: hottest thermal zone is {temp_c:.1f} C "
                f"(qualification preflight requires < {MAX_BENCH_THERMAL_C:.0f} C)"
            )
        return None

    with concurrent.futures.ThreadPoolExecutor(
        max_workers=max(1, len(nodes["nodes"]))
    ) as pool:
        for err in pool.map(check_temp, nodes["nodes"]):
            if err:
                problems.append(err)

    # Verify the cluster has 0 in-flight requests twice across a 1.5s gap.
    metrics_url = f"{base_url.rstrip('/')}/metrics"
    for check_idx in range(2):
        try:
            with urllib.request.urlopen(metrics_url, timeout=5.0) as resp:
                body = resp.read().decode("utf-8", errors="replace")
            for line in body.splitlines():
                if line.startswith(
                    ("vllm:num_requests_running", "vllm:num_requests_waiting")
                ):
                    val = float(line.rsplit(" ", 1)[-1])
                    if val > 0:
                        problems.append(
                            f"engine is not drained ({line.strip()}); drain external traffic before benchmarking"
                        )
        except (urllib.error.URLError, TimeoutError, ValueError, OSError):
            # If /metrics is disabled, require /v1/models to respond cleanly.
            try:
                with urllib.request.urlopen(
                    f"{base_url.rstrip('/')}/v1/models", timeout=5.0
                ) as resp:
                    if resp.status != 200:
                        problems.append(f"{base_url}/v1/models returned HTTP {resp.status}")
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                problems.append(f"API unreachable at {base_url}: {exc}")
                break
        if check_idx == 0:
            time.sleep(1.5)

    return problems


def _run_case(
    base_url: str,
    model_name: str,
    case: dict,
    temperature: float,
    top_p: float,
) -> dict:
    prompt_tokens = int(case["prompt_tokens"])
    max_tokens = int(case["max_tokens"])
    concurrency = int(case.get("concurrency", 1))
    # ~4 chars/token synthetic deterministic passage so prefix caching does not short-circuit across distinct IDs.
    seed_phrase = f"Case {case['id']} technical systems verification passage. "
    prompt_text = (seed_phrase * ((prompt_tokens * 4) // len(seed_phrase) + 1))[
        : prompt_tokens * 4
    ]

    def one_req(slot: int) -> tuple[float, int, int]:
        payload = json.dumps(
            {
                "model": model_name,
                "messages": [
                    {
                        "role": "user",
                        "content": f"[stream-{slot}] {prompt_text}\nSummarize key architectural invariants in detail.",
                    }
                ],
                "max_tokens": max_tokens,
                "temperature": temperature,
                "top_p": top_p,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{base_url.rstrip('/')}/v1/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=900.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        elapsed = time.perf_counter() - t0
        usage = data.get("usage", {})
        return (
            elapsed,
            int(usage.get("prompt_tokens", 0)),
            int(usage.get("completion_tokens", 0)),
        )

    t_start = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        results = list(pool.map(one_req, range(concurrency)))
    wall_s = time.perf_counter() - t_start
    total_prompt = sum(r[1] for r in results)
    total_completion = sum(r[2] for r in results)
    return {
        "id": case["id"],
        "concurrency": concurrency,
        "wall_seconds": round(wall_s, 3),
        "prompt_tokens": total_prompt,
        "completion_tokens": total_completion,
        "output_tok_per_s": round(total_completion / wall_s, 2) if wall_s > 0 else 0.0,
        "per_stream_tok_per_s": round((total_completion / concurrency) / wall_s, 2)
        if wall_s > 0
        else 0.0,
    }


def _load_suite_cases(suite_rel: str) -> tuple[list[tuple[dict, float, float]], list[str]]:
    suite = json.loads((ROOT / suite_rel).read_text(encoding="utf-8"))
    cases: list[tuple[dict, float, float]] = []
    gates: list[str] = list(suite.get("gates", ()))
    for inc in suite.get("includes", ()):
        sub_cases, sub_gates = _load_suite_cases(inc)
        cases.extend(sub_cases)
        gates.extend(sub_gates)
    temp = float(suite.get("temperature", 0.0))
    top_p = float(suite.get("top_p", 1.0))
    for c in suite.get("cases", ()):
        cases.append((c, temp, top_p))
    return cases, gates


def command_bench(args: argparse.Namespace) -> int:
    cluster, nodes, _ = configuration(args)
    head = next((n for n in nodes["nodes"] if n.get("head")), nodes["nodes"][0])
    head_ip = head.get("control_ip") or head["management_ip"]
    base_url = args.url or f"http://{head_ip}:8000"
    models = served_model_names(cluster)
    model_name = args.model or (models[0] if models else "mistral-5-flash")

    suite_rel = (
        args.suite
        if args.suite.endswith(".json")
        else f"config/suites/{args.suite}.json"
    )
    if not (ROOT / suite_rel).is_file():
        raise SystemExit(f"benchmark suite not found: {suite_rel}")

    if not args.skip_preflight:
        problems = _check_live_preflight(cluster, nodes, base_url)
        if problems:
            for p in problems:
                print(f"preflight error: {p}", file=sys.stderr)
            return 1

    cases, gates = _load_suite_cases(suite_rel)
    print(
        f"running suite {suite_rel} against {base_url} (model={model_name}, shape={cluster.get('shape')})"
    )

    gate_results: list[dict] = []
    if args.run_gates:
        for gate_script in gates:
            gate_path = ROOT / gate_script
            if gate_path.is_file():
                print(f"[gate] running {gate_script}")
                proc = subprocess.run(
                    [sys.executable, str(gate_path), f"{base_url.rstrip('/')}/v1"],
                    check=False,
                )
                gate_results.append({"gate": gate_script, "returncode": proc.returncode})
                if proc.returncode != 0:
                    raise SystemExit(f"accuracy gate {gate_script} failed")

    case_results: list[dict] = []
    for case, temp, top_p in cases:
        res = _run_case(base_url, model_name, case, temp, top_p)
        print(
            f"  {res['id']}: c={res['concurrency']} out={res['completion_tokens']} tok "
            f"in {res['wall_seconds']}s -> {res['output_tok_per_s']} tok/s "
            f"({res['per_stream_tok_per_s']} tok/s/stream)"
        )
        case_results.append(res)

    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H%M%SZ")
    out_dir = ROOT / "manifests" / "benchmarks"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{stamp}-{cluster.get('shape', 'custom')}-{Path(suite_rel).stem}.json"
    manifest = {
        "captured_at_utc": stamp,
        "shape": cluster.get("shape"),
        "image": cluster["container"]["image"],
        "model": model_name,
        "suite": suite_rel,
        "gates": gate_results,
        "results": case_results,
    }
    out_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"wrote benchmark manifest: {out_path.relative_to(ROOT)}")
    return 0
