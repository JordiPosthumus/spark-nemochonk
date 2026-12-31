"""Offline tests for passive Ring 1 memory-headroom capture and analysis."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
PROFILE_DIR = ROOT / "experiments" / "2026-12-30-031-live-profile"


def _load_script(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _meminfo(available_kb: int, *, cached_kb: int = 2097152, shmem_kb: int = 262144) -> str:
    return "\n".join(
        [
            "MemTotal:       132846686 kB",
            "MemFree:         1048576 kB",
            f"MemAvailable:   {available_kb} kB",
            "Buffers:          131072 kB",
            f"Cached:         {cached_kb} kB",
            "Shmem:          262144 kB",
            "SReclaimable:     524288 kB",
            "SUnreclaim:      1048576 kB",
            "AnonPages:       8388608 kB",
            "Mapped:          2097152 kB",
        ]
    )


def test_host_script_includes_read_only_meminfo() -> None:
    collect = _load_script("collect_passive_031", PROFILE_DIR / "collect_passive.py")
    assert "/proc/meminfo" in collect.HOST_SCRIPT
    assert "MemAvailable" in collect.HOST_SCRIPT
    assert "LOADAVG" in collect.HOST_SCRIPT
    assert "nvidia-smi" in collect.HOST_SCRIPT
    assert "rm " not in collect.HOST_SCRIPT


def test_parse_meminfo_normalizes_kb_to_gib() -> None:
    analyze = _load_script("analyze_passive_031", PROFILE_DIR / "analyze_passive.py")
    parsed = analyze.parse_meminfo(_meminfo(3 * 1048576, cached_kb=2 * 1048576))
    assert parsed["MemAvailable"] == pytest.approx(3.0)
    assert parsed["Cached"] == pytest.approx(2.0)
    assert parsed["Shmem"] == pytest.approx(0.25)
    assert "MemTotal" in parsed


def test_analyzer_reports_minimum_memory_and_guard_crossings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    analyze = _load_script("analyze_passive_031_e2e", PROFILE_DIR / "analyze_passive.py")
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "metrics.jsonl").write_text(
        json.dumps(
            {
                "t_mono": 0.0,
                "utc": "20261231T000000Z",
                "sample": 1,
                "latency_s": 0.05,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (raw / "metrics_0001.prom").write_text(
        "vllm:num_requests_running 1\n", encoding="utf-8"
    )
    gpu = (
        "2026/12/31 00:00:00, 96, 0, [N/A], [N/A], 25.0, [N/A], 55, 2177, [N/A]"
    )
    host_rows = [
        {
            "t_mono": 0.0,
            "utc": "20261231T000000Z",
            "rank": 0,
            "node": "head",
            "stdout": f"{gpu}\nLOADAVG 4.0 4.0 4.0 1/1 1\n" + _meminfo(3355443),
        },
        {
            "t_mono": 10.0,
            "utc": "20261231T000010Z",
            "rank": 0,
            "node": "head",
            "stdout": f"{gpu}\nLOADAVG 4.0 4.0 4.0 1/1 1\n" + _meminfo(1572864),
        },
    ]
    (raw / "host.jsonl").write_text(
        "\n".join(json.dumps(r) for r in host_rows) + "\n", encoding="utf-8"
    )
    (tmp_path / "manifest.json").write_text(
        json.dumps({"memguard": {"kill_gib": 2.0, "warn_gib": 3.0}}), encoding="utf-8"
    )

    monkeypatch.setattr(sys, "argv", ["analyze_passive.py", str(tmp_path)])
    assert analyze.main() == 0
    summary = json.loads((tmp_path / "profile_summary.json").read_text(encoding="utf-8"))
    mem = summary["host"]["head"]["memory"]
    assert mem["samples"] == 2
    assert mem["available_gib_min"] == pytest.approx(1.5)
    assert mem["available_gib_first"] == pytest.approx(3.2, abs=1e-3)
    assert mem["available_gib_last"] == pytest.approx(1.5)
    assert mem["samples_below_kill"] == 1
    assert mem["samples_below_warn"] == 1
    assert mem["min_headroom_over_kill_gib"] == pytest.approx(-0.5)
    assert mem["cached_gib_max"] == pytest.approx(2.0)


def test_analyzer_handles_legacy_capture_without_meminfo(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    analyze = _load_script("analyze_passive_031_legacy", PROFILE_DIR / "analyze_passive.py")
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "metrics.jsonl").write_text(
        json.dumps({"t_mono": 0.0, "utc": "20261231T000000Z", "sample": 1, "latency_s": 0.05})
        + "\n",
        encoding="utf-8",
    )
    (raw / "metrics_0001.prom").write_text(
        "vllm:num_requests_running 1\n", encoding="utf-8"
    )
    (raw / "host.jsonl").write_text(
        json.dumps(
            {
                "t_mono": 0.0,
                "utc": "20261231T000000Z",
                "rank": 0,
                "node": "head",
                "stdout": "2026/12/31 00:00:00, 96, 0, [N/A], [N/A], 25.0, [N/A], 55, 2177, [N/A]\n"
                "LOADAVG 4.0 4.0 4.0 1/1 1",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(sys, "argv", ["analyze_passive.py", str(tmp_path)])
    assert analyze.main() == 0
    summary = json.loads((tmp_path / "profile_summary.json").read_text(encoding="utf-8"))
    assert summary["host"]["head"]["memory"] is None
