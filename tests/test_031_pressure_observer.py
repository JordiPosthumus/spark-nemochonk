# SPDX-License-Identifier: Apache-2.0
"""Offline tests for the companion pressure observer and Prometheus parser."""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys

import pytest

from spark_nemochonk import pressure_observer as po
from spark_nemochonk import prometheus as prom

ROOT = Path(__file__).resolve().parents[1]
GIB = 1024 * 1024


def _sample(
    t_s: float,
    avail_gib: float,
    *,
    psi_some_total: float = 0.0,
    psi_full_total: float = 0.0,
    runtime: dict[str, float] | None = None,
    errors: list[str] | None = None,
) -> po.PressureSample:
    avail_kib = int(avail_gib * GIB)
    return po.PressureSample(
        t_mono_ns=int(t_s * 1e9),
        utc="2026-12-31T00:00:00Z",
        meminfo={"MemTotal": 120 * GIB, "MemAvailable": avail_kib},
        psi_memory={
            "some": {"avg10": 0.0, "avg60": 0.0, "avg300": 0.0, "total": psi_some_total},
            "full": {"avg10": 0.0, "avg60": 0.0, "avg300": 0.0, "total": psi_full_total},
        },
        vmstat={"allocstall_direct": 5, "pgsteal_direct": 100, "pgmajfault": 3},
        cgroup={
            "memory_current": 123,
            "memory_stat": {"anon": 100, "file": 23},
            "memory_events": {"oom_kill": 0},
        },
        runtime=runtime or {},
        probe_duration_ms=0.5,
        errors=errors or [],
    )


def test_parse_host_files_and_cgroup(tmp_path: Path) -> None:
    proc = tmp_path / "proc"
    (proc / "pressure").mkdir(parents=True)
    (proc / "meminfo").write_text(
        "MemTotal:       125829120 kB\n"
        "MemFree:         1000000 kB\n"
        "MemAvailable:    5242880 kB\n"
        "Cached:          2000000 kB\n"
        "Shmem:            500000 kB\n"
        "AnonPages:       9000000 kB\n"
        "Active(anon):    100 kB\n"
        "Inactive(anon):  200 kB\n"
        "Active(file):    300 kB\n"
        "Inactive(file):  400 kB\n"
        "Slab:            500 kB\n"
        "SReclaimable:    150 kB\n"
        "SUnreclaim:      350 kB\n"
        "Unevictable:      10 kB\n"
        "Mlocked:          20 kB\n"
        "Dirty:            30 kB\n"
        "Writeback:        40 kB\n"
        "SwapTotal:       100 kB\n"
        "SwapFree:         90 kB\n",
        encoding="utf-8",
    )
    (proc / "pressure" / "memory").write_text(
        "some avg10=1.25 avg60=0.50 avg300=0.10 total=123456\n"
        "full avg10=0.75 avg60=0.25 avg300=0.05 total=23456\n",
        encoding="utf-8",
    )
    (proc / "self").mkdir()
    (proc / "self" / "statm").write_text("1000 400 0 0 0 0 0\n")
    (proc / "vmstat").write_text(
        "nr_free_pages 100\n"
        "allocstall_direct 7\n"
        "pgscan_direct 12\n"
        "pgsteal_direct 11\n"
        "pgmajfault 3\n"
        "pswpin 1\n"
        "pswpout 2\n"
        "ignored_counter 999\n",
        encoding="utf-8",
    )
    cg = tmp_path / "cgroup"
    cg.mkdir()
    (cg / "memory.current").write_text("104857600\n")
    (cg / "memory.stat").write_text("anon 100\nfile 200\nslab 10\n")
    (cg / "memory.events").write_text("low 0\nhigh 0\nmax 0\noom 0\noom_kill 0\n")
    (cg / "memory.pressure").write_text(
        "some avg10=0.00 avg60=0.00 avg300=0.00 total=5\n"
        "full avg10=0.00 avg60=0.00 avg300=0.00 total=0\n"
    )
    (cg / "memory.swap.current").write_text("0\n")
    sample = po.read_host_sample(proc_root=proc, cgroup_dir=cg, rank=0, node="n0")
    assert sample.mem_available_kib == 5242880
    assert sample.meminfo["Active(anon)"] == 100
    assert sample.meminfo["Writeback"] == 40
    assert sample.psi_memory["some"]["total"] == 123456.0
    assert sample.vmstat["allocstall_direct"] == 7
    assert "ignored_counter" not in sample.vmstat
    assert sample.cgroup["memory_current"] == 104857600
    assert sample.cgroup["memory_stat"] == {"anon": 100, "file": 200, "slab": 10}
    assert sample.cgroup["memory_pressure"]["some"]["total"] == 5.0
    assert sample.cgroup["swap_current"] == 0
    assert sample.probe_duration_ms >= 0.0
    assert sample.rss_kib is not None
    assert sample.errors == []


def test_parse_missing_host_files_reports_errors(tmp_path: Path) -> None:
    proc = tmp_path / "proc"
    proc.mkdir()
    sample = po.read_host_sample(proc_root=proc, cgroup_dir=tmp_path / "missing")
    assert sample.mem_available_kib is None
    assert "meminfo_unreadable" in sample.errors
    assert "psi_memory_unreadable" in sample.errors
    assert "vmstat_unreadable" in sample.errors
    assert any(e.startswith("cgroup_missing:") for e in sample.errors)


def test_prometheus_parser_handles_labels_escapes_timestamps_and_malformed() -> None:
    text = (
        "# HELP test metric\n"
        "# TYPE test counter\n"
        'vllm:num_requests_running{engine="0",model="NemoChonk",note="a,b \\"quoted\\""} 2 1700000000000\n'
        'vllm:num_requests_running{engine="1",model="NemoChonk"} 3\n'
        "vllm:num_requests_running_total 4\n"
        'other_metric{label="x y"} NaN\n'
        'other_metric{label="z"} +Inf\n'
        'other_metric{label="n"} -inf\n'
        'bad{label"x"} 1\n'
        'vllm:num_requests_running{engine="0",engine="1"} 5\n'
        'vllm:num_requests_running{engine="2"} 1 2 3\n'
        "vllm:num_requests_running{engine=\"3\"} notanumber\n"
    )
    res = prom.parse_prometheus_text(text)
    names = [s.name for s in res.samples]
    assert names.count("vllm:num_requests_running") == 2
    assert "vllm:num_requests_running_total" in names
    exact = res.series("vllm:num_requests_running", {"engine": "0"}, exact_labels=False)
    assert len(exact) == 1
    assert exact[0].value == 2.0
    assert exact[0].timestamp_ms == 1700000000000.0
    assert exact[0].labels["note"] == 'a,b "quoted"'
    assert len(res.series("vllm:num_requests_running_total")) == 1
    assert len(res.series("vllm:num_requests_running")) == 2
    assert len(res.errors) == 4
    assert any("duplicate label" in e["error"] for e in res.errors)
    assert any("trailing tokens" in e["error"] for e in res.errors)
    assert any("invalid float" in e["error"] for e in res.errors)
    assert any("expected '='" in e["error"] for e in res.errors)
    other = res.series("other_metric")
    assert math.isnan(other[0].value)
    assert math.isinf(other[1].value) and other[1].value > 0
    assert math.isinf(other[2].value) and other[2].value < 0
    assert prom.finite_nonnegative(res.series("vllm:num_requests_running")) is True
    assert prom.finite_nonnegative(other) is False


def test_runtime_metrics_extract_aggregate_and_deltas() -> None:
    text = (
        'vllm:kv_cache_usage_perc{engine="0"} 0.41\n'
        'vllm:num_requests_running{engine="0"} 1\n'
        'vllm:num_requests_waiting{engine="0"} 0\n'
        'vllm:num_requests_waiting_by_reason{reason="kv"} 0\n'
        'vllm:num_preemptions_total{engine="0"} 10\n'
        'vllm:prefix_cache_hits_total{engine="0"} 900\n'
        'vllm:prefix_cache_queries_total{engine="0"} 1000\n'
        'vllm:spec_decode_num_drafts_total{engine="0"} 40\n'
        'vllm:spec_decode_num_accepted_tokens_total{engine="0"} 100\n'
        'vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",position="0"} 50\n'
        'vllm:generation_tokens_total{engine="0"} 2000\n'
        'vllm:prompt_tokens_total{engine="0"} 5000\n'
        'vllm:prompt_tokens_cached_total{engine="0"} 4900\n'
        'vllm:mm_cache_hits_total{engine="0"} 2\n'
        'vllm:mm_cache_queries_total{engine="0"} 3\n'
        'vllm:time_to_first_token_seconds_sum{engine="0"} 12.5\n'
        'vllm:time_to_first_token_seconds_count{engine="0"} 4\n'
        'process_resident_memory_bytes 123456\n'
        'bad line\n'
    )
    rt = po.extract_runtime_metrics(text)
    assert rt["kv_cache_usage_perc"] == 0.41
    assert rt["num_requests_running"] == 1.0
    assert rt["num_requests_waiting"] == 0.0
    assert rt["num_requests_waiting_by_reason"] == {"reason=kv": 0.0}
    assert rt["num_preemptions_total"] == 10.0
    assert rt["prefix_cache_hits_total"] == 900.0
    assert rt["spec_decode_num_accepted_tokens_total"] == 100.0
    assert rt["spec_decode_num_accepted_tokens_per_pos_total"] == 50.0
    assert rt["time_to_first_token_seconds_count"] == 4.0
    assert rt["_parse_errors"]

    obs = po.PressureObserver()
    r0 = obs.observe(
        _sample(
            0.0,
            6.0,
            psi_some_total=1_000_000,
            psi_full_total=500_000,
            runtime=rt,
        )
    )
    rt2 = dict(rt)
    rt2.update(
        {
            "num_preemptions_total": 12.0,
            "prefix_cache_hits_total": 950.0,
            "prefix_cache_queries_total": 1150.0,
            "spec_decode_num_drafts_total": 45.0,
            "spec_decode_num_accepted_tokens_total": 112.0,
            "time_to_first_token_seconds_sum": 15.5,
            "time_to_first_token_seconds_count": 5.0,
        }
    )
    r1 = obs.observe(
        _sample(
            1.0,
            6.0,
            psi_some_total=1_100_000,
            psi_full_total=540_000,
            runtime=rt2,
        )
    )
    assert r1["psi_memory_delta"]["some"]["total_us_delta"] == 100000.0
    assert r1["psi_memory_delta"]["some"]["fraction_of_interval"] == pytest.approx(0.1)
    assert r1["psi_memory_delta"]["full"]["total_us_delta"] == 40000.0
    assert r1["runtime_delta"]["num_preemptions_total"] == 2.0
    assert r1["runtime_delta"]["prefix_cache_hits_total"] == 50.0
    assert r1["prefix_cache_hit_rate_delta"] == pytest.approx(50 / 150)
    # 12 accepted tokens over 5 drafts = 2.4 tokens per draft.
    assert r1["draft_acceptance_tokens_per_draft_delta"] == pytest.approx(2.4)
    assert r1["runtime_rates_per_s"]["generation_tokens_total"] == 0.0


def test_adaptive_sampling_shadow_warning_and_hysteresis() -> None:
    cfg = po.PressureConfig()
    obs = po.PressureObserver(cfg)
    assert obs.sampling_interval_s() == 1.0
    r = obs.observe(_sample(0.0, 6.0))
    assert r["elevated"] is False and r["suggested_next_interval_s"] == 1.0
    assert r["shadow_admission_warning"] is False
    assert r["admission_action"] == "none"

    r = obs.observe(_sample(1.0, 4.8))
    assert r["elevated"] is True
    assert r["suggested_next_interval_s"] == 0.25
    assert r["shadow_admission_warning"] is False
    assert r["events"] == ["elevated_enter"]
    # Adaptive interval actually used by the CLI after this record:
    assert obs.sampling_interval_s() == 0.25

    r = obs.observe(_sample(1.25, 3.9))
    assert r["shadow_admission_warning"] is True
    assert r["guard_warning_below"] is False and r["guard_kill_below"] is False
    assert r["events"] == ["shadow_admission_warning_enter"]
    assert r["admission_action"] == "none"

    # 5.6 GiB is above 5.0 + 0.5 hysteresis, but only for 9 s: no recovery.
    r = obs.observe(_sample(2.25, 5.6))
    assert r["elevated"] is True
    r = obs.observe(_sample(10.25, 5.6))  # 8 s after first recovery observation
    assert r["elevated"] is True
    r = obs.observe(_sample(11.25, 5.2))  # dip resets the dwell timer
    assert r["elevated"] is True
    r = obs.observe(_sample(12.25, 5.6))
    r = obs.observe(_sample(21.25, 5.6))  # 9 s
    assert r["elevated"] is True
    r = obs.observe(_sample(23.25, 5.6))  # >10 s after 12.25 observation
    assert r["elevated"] is False and "elevated_recover" in r["events"]
    assert obs.sampling_interval_s() == 1.0
    # The shadow warning cleared during the long above-4.5 GiB dwell above;
    # re-entering below 4 GiB latches it again, and clearing requires >= 4.5 GiB
    # (4.0 + 0.5 hysteresis) continuously for 10 s.
    r = obs.observe(_sample(24.25, 3.9))
    assert r["shadow_admission_warning"] is True
    r = obs.observe(_sample(25.0, 4.6))
    assert r["shadow_admission_warning"] is True
    r = obs.observe(_sample(34.0, 4.6))  # 9 s above threshold
    assert r["shadow_admission_warning"] is True
    r = obs.observe(_sample(35.1, 4.6))  # >10 s above threshold
    assert r["shadow_admission_warning"] is False

    # Below the existing hard-stop line: observation only, never an action.
    r = obs.observe(_sample(36.0, 1.8))
    assert r["guard_kill_below"] is True
    assert r["admission_action"] == "none"
    assert "kill" not in json.dumps({k: r[k] for k in ("admission_action", "mode")})
    assert obs.summary["guard_kill_samples"] == 1
    assert r["elevated"] is True


def test_missing_reading_does_not_escalate_or_de_escalate_or_raise() -> None:
    obs = po.PressureObserver()
    obs.observe(_sample(0.0, 4.8))
    assert obs.state.elevated is True
    missing = po.PressureSample(
        t_mono_ns=int(1e9),
        utc="2026-12-31T00:00:01Z",
        errors=["meminfo_unreadable"],
    )
    r = obs.observe(missing)
    assert r["mem_available_kib"] is None
    assert r["elevated"] is True
    assert r["admission_action"] == "none"
    assert r["errors"] == ["meminfo_unreadable"]
    # Recovery still requires a valid high reading and the full dwell.
    obs.observe(_sample(2.0, 5.6))
    r = obs.observe(_sample(13.0, 5.6))
    assert r["elevated"] is False


def test_rolling_history_covers_at_least_120_seconds() -> None:
    obs = po.PressureObserver(po.PressureConfig(history_s=120.0))
    for i in range(131):
        obs.observe(_sample(float(i), 6.0))
    summary = obs.finish_summary()
    assert summary["history_samples"] >= 120
    times = [float(r["t_mono_s"]) for r in obs.history]
    assert max(times) - min(times) >= 120.0 - 1e-6
    assert summary["history_span_s"] >= 120.0
    assert summary["normal_interval_samples"] == 131


def test_decline_rate_uses_actual_interval() -> None:
    obs = po.PressureObserver()
    obs.observe(_sample(0.0, 5.5))
    r = obs.observe(_sample(0.25, 5.25))
    # 0.25 GiB = 256 MiB over 0.25 s -> 1024 MiB/s average.
    assert r["mem_available_delta_kib"] == -int(0.25 * GIB)
    assert r["mem_decline_mib_per_s"] == pytest.approx(1024.0)
    assert obs.summary["max_decline_mib_per_s"] == pytest.approx(1024.0)


def test_cli_writes_records_and_summary_observe_only(tmp_path: Path) -> None:
    proc = tmp_path / "proc"
    (proc / "pressure").mkdir(parents=True)
    (proc / "meminfo").write_text("MemTotal: 125829120 kB\nMemAvailable: 3670016 kB\n")
    (proc / "pressure" / "memory").write_text(
        "some avg10=0.1 avg60=0.0 avg300=0.0 total=1000\n"
        "full avg10=0.0 avg60=0.0 avg300=0.0 total=0\n"
    )
    (proc / "vmstat").write_text("pgmajfault 2\n")
    out = tmp_path / "pressure.jsonl"
    summary = tmp_path / "summary.json"
    cmd = [
        sys.executable,
        str(ROOT / "tools" / "mem_pressure_observer.py"),
        "--duration",
        "0.45",
        "--proc-root",
        str(proc),
        "--cgroup-dir",
        str(tmp_path / "nocgroup"),
        "--normal-interval",
        "0.05",
        "--elevated-interval",
        "0.02",
        "--out",
        str(out),
        "--summary-out",
        str(summary),
        "--quiet",
    ]
    proc_res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=30)
    assert proc_res.returncode == 0, proc_res.stderr
    recs = [json.loads(x) for x in out.read_text().splitlines() if x.strip()]
    assert len(recs) >= 3
    assert all(r["mode"] == "observe_only" and r["admission_action"] == "none" for r in recs)
    assert recs[0]["shadow_admission_warning"] is True
    assert recs[0]["suggested_next_interval_s"] == 0.02
    assert all("observer_loop_ms" in r for r in recs)
    doc = json.loads(summary.read_text())
    assert doc["memory_mode"] == "observe_only"
    assert doc["samples"] == len(recs)
    assert doc["observer_overhead_ms"]["n"] == len(recs)
    assert doc["shadow_admission_samples"] >= 1
    assert doc["guard_warning_samples"] == 0
    assert doc["guard_kill_samples"] == 0


def test_observer_is_not_wired_into_memguard_hard_stop() -> None:
    memguard = (ROOT / "scripts" / "memguard.sh").read_text(encoding="utf-8")
    start = (ROOT / "scripts" / "memguard-start.sh").read_text(encoding="utf-8")
    observer = (
        ROOT / "packages" / "spark_nemochonk" / "spark_nemochonk" / "pressure_observer.py"
    ).read_text(encoding="utf-8")
    for needle in ("pressure_observer", "mem_pressure_observer", "curl", "urllib"):
        assert needle not in memguard
        assert needle not in start
    assert "admission_action" in observer and '"none"' in observer
    assert "docker kill" not in observer
    # The hard-stop guard still checks the configured line directly from meminfo.
    assert 'if ((available_kib < threshold_kib)); then' in memguard
    assert "save_evidence" in memguard
