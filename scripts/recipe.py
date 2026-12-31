# SPDX-License-Identifier: Apache-2.0
"""Multi-shape cluster recipe resolver for `spark-nemochonk`.

Modeled on Christopher Owen's unified recipe design in `christopherowen/spark-ds41f`:
`config/cluster.json` defines shared image, environment, and lossless NemoChonk-Flash
serving settings once, plus a `shapes` table (`tp3-triangle` default, `tp3-triangle-4k`,
`tp3-switched`, `tp4-ring`, `tp4-switched`, `tp5-switched`..`tp8-switched`).
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
import re
import shlex
import string

SITE_FILE = "config/site.json"
SITE_SOCKET_ENVIRONMENT_KEYS = (
    "GLOO_SOCKET_IFNAME",
    "NCCL_SOCKET_IFNAME",
    "TP_SOCKET_IFNAME",
)
SITE_SETTINGS = {
    "distributed": ("master_addr",),
    "host": ("home", "fan_control"),
    "deployment": ("path", "repository", "branch"),
    "environment": SITE_SOCKET_ENVIRONMENT_KEYS,
    "model_override": ("model", "snapshot"),
}
SITE_SWITCHES = {("host", "fan_control")}
MODEL_MOUNTS = ("/model", "/models", "/blobs", "/hub")
SIZING_KEYS = (
    "max_model_len",
    "max_num_seqs",
    "max_num_batched_tokens",
    "kv_cache_memory_bytes",
)
SHAPE_KEYS = {
    "extends",
    "nodes",
    "pipeline_parallel_size",
    "nodes_config",
    "fabric",
    "sizing",
    "cudagraph_mode",
    "drafts",
    "environment",
    "host",
    "benchmark_reference",
    "notes",
}
SWITCHED_STRIP_RING_KEYS = (
    "NCCL_SWITCHLESS_BIDIRECTIONAL",
    "NCCL_MIN_TRAFFIC_PER_CHANNEL",
    "NCCL_THREAD_THRESHOLDS",
    "NCCL_ALGO",
    "NCCL_MIN_NCHANNELS",
    "NCCL_P2P_NET_CHUNKSIZE",
    "NCCL_ALGO_PLUGIN",
    "NCCL_TUNER_PLUGIN",
    "NCCL_GRAPH_FILE",
    "NCCL_TOPO_FILE",
    "NCCL_COLLNET_ENABLE",
    "NCCL_CUMEM_HOST_ENABLE",
    "NCCL_GIN_ENABLE",
    "NCCL_IB_SUBNET_PREFIX_LEN",
    "NCCL_MNNVL_ENABLE",
    "NCCL_PAT_ENABLE",
    "NCCL_RMA_DISABLE",
    "NCCL_RUNTIME_CONNECT",
    "SPARKNET_ROCE_MAX_COLLECTIVE_BYTES",
)
LOCAL_STRIP_FABRIC_KEYS = (
    "SPARKNET_ROCE_ALLREDUCE_CAPACITY_BYTES",
    "SPARKNET_ROCE_ALLREDUCE_DISPATCH_MAX_BYTES",
    "SPARKNET_ROCE_ALLGATHER_MAX_BYTES",
    "SPARKNET_ROCE_MAX_COLLECTIVE_BYTES",
    "SPARKNET_ROCE_PROXY_CPU",
    "SPARKNET_ROCE_TIMEOUT_MS",
    "SPARKNET_ROCE_HOST_WAKE",
    "SPARKNET_ROCE_PREFILL_POLL_BUSY",
    "SPARKNET_ROCE_IDLE_SPIN_MS",
    "VLLM_ALLREDUCE_SPARKNET_ROCE",
    "VLLM_NEMOCHONK_FUSED_ROCE_WIDERESIDUAL",
    "VLLM_SHARE_PYNCCL_COMMS",
    "NCCL_PROXY_CPUSET",
)
SWITCHED_DIRECT_ENV = {
    "NCCL_BUFFSIZE": "2097152",
    "NCCL_CUMEM_ENABLE": "0",
    "NCCL_MAX_NCHANNELS": "8",
    "SPARKNET_ROCE_ALLGATHER_MAX_BYTES": "4194304",
}


def is_recipe(cluster: dict) -> bool:
    return "shapes" in cluster


def is_overlay(cluster: dict) -> bool:
    return isinstance(cluster.get("extends"), dict) and "shapes" not in cluster


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in over.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _apply_switched_direct_env(
    target: dict, explicit_env: dict, unset: list[str] | tuple[str, ...] = ()
) -> None:
    env = target.get("environment")
    if not isinstance(env, dict):
        return
    unset_env = {
        path.split(".", 1)[1] for path in unset if path.startswith("environment.")
    }
    for key in SWITCHED_STRIP_RING_KEYS:
        if key not in explicit_env:
            env.pop(key, None)
    transport = target.get("fabric", {}).get("transport")
    for key, value in SWITCHED_DIRECT_ENV.items():
        if key.startswith("SPARKNET_") and transport == "nccl-switched":
            continue
        if key not in explicit_env and key not in unset_env:
            env[key] = value


def capture_sizes(max_size: int) -> list[int]:
    ladder = [1, 2, 3, 4, 6, 8, *range(12, 33, 4), *range(40, max_size + 1, 8)]
    return [*(size for size in ladder if size < max_size), max_size]


def _argument(args: list[str], flag: str) -> str | None:
    if flag not in args:
        return None
    at = args.index(flag) + 1
    return args[at] if at < len(args) else None


def capture_problems(cluster: dict) -> tuple[list[str], list[str]]:
    args = cluster.get("serve_args", [])
    if "--enforce-eager" in args:
        return [], []
    try:
        compilation = json.loads(_argument(args, "--compilation-config") or "{}")
        speculative = json.loads(_argument(args, "--speculative-config") or "{}")
    except ValueError:
        return ["--compilation-config and --speculative-config must be JSON"], []
    sizes = compilation.get("cudagraph_capture_sizes")
    maximum = _argument(args, "--max-cudagraph-capture-size") or compilation.get(
        "max_cudagraph_capture_size"
    )
    streams = _argument(args, "--max-num-seqs")
    if not sizes or maximum is None or streams is None:
        return [], []
    drafts = int(speculative.get("num_speculative_tokens", 0)) if speculative else 0
    rows = int(streams) * (1 + drafts)
    largest, maximum_int = max(sizes), int(maximum)
    if largest != maximum_int:
        return [
            f"CUDA-graph capture sizes end at {largest} while --max-cudagraph-capture-size is {maximum_int}"
        ], []
    if largest < rows:
        return [], [
            f"CUDA graphs capture up to {largest} rows, below max_num_seqs ({streams}) x (1 + {drafts}) = {rows}"
        ]
    return [], []


def shape_entry(recipe: dict, name: str) -> dict:
    shapes = recipe["shapes"]
    if name not in shapes:
        raise SystemExit(
            f"unknown shape {name!r}; the recipe defines {', '.join(sorted(shapes))}"
        )
    entry = shapes[name]
    unknown = set(entry) - SHAPE_KEYS
    if unknown:
        raise SystemExit(
            f"shape {name}: unknown shape keys {', '.join(sorted(unknown))}"
        )
    if "extends" not in entry:
        return copy.deepcopy(entry)
    base = shape_entry(recipe, entry["extends"])
    merged = copy.deepcopy(base)
    for key, value in entry.items():
        if key == "extends":
            continue
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    if (
        merged.get("fabric", {}).get("topology") == "switched"
        and base.get("fabric", {}).get("topology") != "switched"
    ):
        _apply_switched_direct_env(merged, entry.get("environment", {}))
    if "benchmark_reference" not in entry:
        merged.pop("benchmark_reference", None)
    return merged


def _model_profile(cluster: dict) -> dict:
    name, models = cluster.get("model"), cluster.get("models", {})
    if name not in models:
        raise SystemExit(
            f"unknown model {name!r}; the recipe defines {', '.join(sorted(models))}"
        )
    return models[name]


def model_mounts(cluster: dict) -> tuple[list[list[str]], str]:
    profile = _model_profile(cluster)
    if "hub" in profile:
        return [[profile["hub"], "/hub", "ro"]], f"/hub/{profile['snapshot']}"
    if "blobs" in profile:
        return (
            [[profile["snapshot"], "/model", "ro"], [profile["blobs"], "/blobs", "ro"]],
            "/model",
        )
    return [[profile["snapshot"], "/model", "ro"]], "/model"


def model_snapshot(cluster: dict) -> str:
    profile = _model_profile(cluster)
    return f"{profile['hub']}/{profile['snapshot']}" if "hub" in profile else profile["snapshot"]


def model_download(cluster: dict) -> str | None:
    found = re.search(
        r"models--([^/]+?)--([^/]+)/snapshots/([0-9a-f]{40})/?$",
        model_snapshot(cluster),
    )
    if found is None:
        return None
    return shlex.join(
        ["hf", "download", f"{found[1]}/{found[2]}", "--revision", found[3]]
    )


def _with_model_mounts(cluster: dict) -> None:
    mounts, path = model_mounts(cluster)
    cluster["container"]["mounts"] = mounts + [
        mount
        for mount in cluster["container"].get("mounts", [])
        if mount[1] not in MODEL_MOUNTS
    ]
    if not cluster["serve_args"] or not cluster["serve_args"][0].startswith("/"):
        raise SystemExit("serve_args must start with the container model path")
    cluster["serve_args"] = [path, *cluster["serve_args"][1:]]


def site_file_data(root: Path) -> dict:
    path = root / SITE_FILE
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise SystemExit(f"invalid JSON in {SITE_FILE}: {error}") from error
    if not isinstance(data, dict):
        raise SystemExit(f"{SITE_FILE} must hold a JSON object")
    return data


def site_shape(root: Path) -> str | None:
    shape = site_file_data(root).get("shape")
    if shape is not None and (not isinstance(shape, str) or not shape.strip()):
        raise SystemExit(f"{SITE_FILE}: 'shape' must be a non-empty string")
    return shape


def site_settings(root: Path) -> dict:
    data = site_file_data(root)
    return {k: v for k, v in data.items() if k != "shape"}


def chosen_shape(
    recipe: dict, root: Path, explicit: str | None = None
) -> str | None:
    if explicit:
        return explicit
    configured = site_shape(root)
    if configured:
        return configured
    return recipe.get("default_shape")


def write_site_shape(root: Path, shape: str) -> None:
    data = site_file_data(root)
    data["shape"] = shape
    (root / SITE_FILE).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def with_site_settings(cluster: dict, settings: dict) -> dict:
    if not settings:
        return cluster
    out = copy.deepcopy(cluster)
    for section, values in settings.items():
        if section == "model_override" and isinstance(values, dict):
            if "model" in values:
                out["model"] = values["model"]
            if "snapshot" in values:
                out.setdefault("models", {})["site-local"] = {
                    "snapshot": values["snapshot"],
                    "notes": "Site-local NemoChonk-Flash snapshot directory override from config/site.json.",
                }
                out["model"] = "site-local"
            _with_model_mounts(out)
            continue
        if section not in SITE_SETTINGS or not isinstance(values, dict):
            raise SystemExit(f"unsupported site setting section {section!r} in {SITE_FILE}")
        allowed = set(SITE_SETTINGS[section])
        unknown = set(values) - allowed
        if unknown:
            raise SystemExit(
                f"unsupported site setting {section}.{next(iter(sorted(unknown)))} in {SITE_FILE}"
            )
        target = out.setdefault(section, {})
        for k, v in values.items():
            if (section, k) in SITE_SWITCHES:
                if not isinstance(v, bool):
                    raise SystemExit(f"{SITE_FILE}: {section}.{k} must be true or false")
            elif not isinstance(v, str) or not v.strip():
                raise SystemExit(f"{SITE_FILE}: {section}.{k} must be a non-empty string")
            target[k] = v
    return out


def resolve(recipe: dict, shape_name: str) -> dict:
    """Resolve `config/cluster.json` for `shape_name` into a concrete profile dict."""
    entry = shape_entry(recipe, shape_name)
    out = copy.deepcopy(recipe)
    out.pop("shapes", None)
    out.pop("default_shape", None)
    out["shape"] = shape_name

    nodes = int(entry["nodes"])
    pp = int(entry.get("pipeline_parallel_size", 1) or 1)
    if nodes % pp != 0:
        raise SystemExit(f"shape {shape_name}: nodes ({nodes}) not divisible by pp ({pp})")
    tp = nodes // pp

    out["nodes_config"] = entry.get("nodes_config", "config/nodes.json")
    out["fabric"] = copy.deepcopy(entry["fabric"])
    if "benchmark_reference" in entry:
        out["benchmark_reference"] = entry["benchmark_reference"]
    if "notes" in entry:
        out["shape_notes"] = entry["notes"]

    if "host" in entry:
        out["host"] = _merge(out.get("host", {}), entry["host"])
    if "environment" in entry:
        out["environment"] = _merge(out.get("environment", {}), entry["environment"])

    if out["fabric"].get("transport") == "local":
        for key in LOCAL_STRIP_FABRIC_KEYS:
            out["environment"].pop(key, None)

    sizing = entry["sizing"]
    missing_sizing = [k for k in SIZING_KEYS if k not in sizing]
    if missing_sizing:
        raise SystemExit(
            f"shape {shape_name} missing sizing keys: {', '.join(missing_sizing)}"
        )
    out["sizing"] = copy.deepcopy(sizing)

    drafts = int(entry.get("drafts", out.get("drafts", 2)))
    out["drafts"] = drafts
    max_seqs = int(sizing["max_num_seqs"])
    max_capture = max_seqs * (1 + drafts)
    sizes = capture_sizes(max_capture)
    cudagraph_mode = entry.get("cudagraph_mode", out.get("cudagraph_mode", "FULL_AND_PIECEWISE"))
    executor = "uni" if nodes == 1 else "mp"

    memory_gib = int(sizing.get("memory_gib", 114))
    out["container"]["docker_run_args"] = [
        f"--memory={memory_gib}g" if a.startswith("--memory=") else (
            f"--memory-swap={memory_gib}g" if a.startswith("--memory-swap=") else a
        )
        for a in out["container"]["docker_run_args"]
    ]

    spec_schedule = (
        f',\"num_speculative_tokens_per_batch_size\":[[1,2,{drafts}],[3,{max(64, max_seqs)},2]]'
        if drafts >= 3
        else ""
    )

    substitutions = {
        "tensor_parallel_size": str(tp),
        "pipeline_parallel_size": str(pp),
        "nnodes": str(nodes),
        "distributed_executor_backend": executor,
        "max_model_len": str(sizing["max_model_len"]),
        "max_num_seqs": str(max_seqs),
        "max_num_batched_tokens": str(sizing["max_num_batched_tokens"]),
        "kv_cache_memory_bytes": str(sizing["kv_cache_memory_bytes"]),
        "max_cudagraph_capture_size": str(max_capture),
        "cudagraph_mode": str(cudagraph_mode),
        "cudagraph_capture_sizes": json.dumps(sizes, separators=(",", ":")),
        "drafts": str(drafts),
        "speculative_schedule": spec_schedule,
    }

    rendered_args: list[str] = []
    for raw_arg in out["serve_args"]:
        rendered_args.append(string.Template(raw_arg).safe_substitute(substitutions))
    if pp > 1 and "--pipeline-parallel-size" not in rendered_args:
        rendered_args.extend(["--pipeline-parallel-size", str(pp)])
    if drafts <= 0 and "--speculative-config" in rendered_args:
        idx = rendered_args.index("--speculative-config")
        del rendered_args[idx : idx + 2]
    out["serve_args"] = rendered_args

    gen_defaults = out.get("generation_defaults")
    if gen_defaults and "--override-generation-config" not in out["serve_args"]:
        out["serve_args"].extend(
            [
                "--override-generation-config",
                json.dumps(gen_defaults, separators=(",", ":")),
            ]
        )

    _with_model_mounts(out)
    return out


def overlay(arm: dict, base: dict) -> dict:
    """Apply an experiment arm `set`/`unset` overlay on top of resolved `base`."""
    out = copy.deepcopy(base)
    for dotted in arm.get("unset", ()):
        parts = dotted.split(".")
        cur = out
        for p in parts[:-1]:
            if not isinstance(cur, dict) or p not in cur:
                cur = None
                break
            cur = cur[p]
        if isinstance(cur, dict):
            cur.pop(parts[-1], None)
    if "set" in arm:
        out = _merge(out, arm["set"])
    _with_model_mounts(out)
    return out
