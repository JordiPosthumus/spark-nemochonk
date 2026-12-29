# SPDX-License-Identifier: Apache-2.0
"""Load `sparknet.topology` at the revision pinned in `upstreams.lock.json`.

When `upstreams.lock.json` pins `v0.9.4+` (`6838c9b796f3ad38044fdf71eb7baf6b8021b04f`),
loads the vendored stdlib-only `spark_nemochonk_cli._vendor.sparknet_topology` copy
directly without network access. If a site pins a different `sparknet` revision,
checks `.build/sources/sparknet` first, else fetches and caches its `sparknet/topology`
subtree under `~/.cache/spark-nemochonk/sparknet/`.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import ModuleType

VENDORED_REVISION = "6838c9b796f3ad38044fdf71eb7baf6b8021b04f"
CACHE = (
    Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    / "spark-nemochonk"
    / "sparknet"
)
PATHS = ("sparknet/__init__.py", "sparknet/topology")
_LOADED: dict[str, ModuleType] = {}


def locked_source(upstreams: dict) -> tuple[str, str]:
    entry = upstreams["sources"]["sparknet"]
    return entry["upstream"], entry["revision"]


def _load_from_dir(root: Path, revision: str) -> ModuleType:
    name = f"_sparknet_topology_{revision[:12]}"
    spec = importlib.util.spec_from_file_location(
        name, root / "__init__.py", submodule_search_locations=[str(root)]
    )
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load sparknet.topology from {root}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    for submodule in ("nodes", "render"):
        importlib.import_module(f"{name}.{submodule}")
    return module


def checkout(upstream: str, revision: str) -> Path:
    target = CACHE / revision
    if (target / "sparknet" / "topology" / "__init__.py").is_file():
        return target
    CACHE.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=CACHE, prefix=".fetch-") as tmp:
        repo, tree = Path(tmp) / "repo", Path(tmp) / "tree"
        git = [
            "git",
            "-c",
            "advice.detachedHead=false",
            "-c",
            "gc.auto=0",
            "-c",
            "maintenance.auto=false",
            "-C",
            str(repo),
        ]
        try:
            subprocess.run(
                ["git", "-c", "gc.auto=0", "-c", "maintenance.auto=false", "init", "-q", str(repo)],
                check=True,
                capture_output=True,
                text=True,
            )
            subprocess.run(
                [*git, "fetch", "-q", "--depth", "1", upstream, revision],
                check=True,
                capture_output=True,
                text=True,
                timeout=120,
            )
            fetched = subprocess.run(
                [*git, "rev-parse", "FETCH_HEAD"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
            if fetched != revision:
                raise SystemExit(
                    f"sparknet fetch from {upstream} returned {fetched}, not locked {revision}"
                )
            archive = subprocess.run(
                [*git, "archive", "--format=tar", "FETCH_HEAD", *PATHS],
                check=True,
                capture_output=True,
            ).stdout
            tree.mkdir()
            subprocess.run(
                ["tar", "-x", "-C", str(tree)],
                input=archive,
                check=True,
                capture_output=True,
            )
        except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
            detail = getattr(error, "stderr", "") or error
            raise SystemExit(
                f"cannot fetch sparknet {revision} from {upstream} into {CACHE}: {str(detail).strip()}"
            ) from None
        try:
            os.replace(tree, target)
        except OSError:
            if not (target / "sparknet" / "topology" / "__init__.py").is_file():
                raise
    return target


def package(upstreams: dict) -> ModuleType:
    upstream, revision = locked_source(upstreams)
    if revision in _LOADED:
        return _LOADED[revision]
    vendored_root = (
        Path(__file__).resolve().parents[1]
        / "spark_nemochonk_cli"
        / "_vendor"
        / "sparknet_topology"
    )
    if revision == VENDORED_REVISION and (vendored_root / "__init__.py").is_file():
        module = _load_from_dir(vendored_root, revision)
        _LOADED[revision] = module
        return module
    root = checkout(upstream, revision) / "sparknet" / "topology"
    module = _load_from_dir(root, revision)
    _LOADED[revision] = module
    return module
