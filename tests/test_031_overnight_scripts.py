# SPDX-License-Identifier: Apache-2.0
"""Static contract checks for the overnight hardware helper scripts."""

from __future__ import annotations

from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments" / "2026-12-31-031-overnight-autoresearch"


def test_overnight_scripts_are_valid_bash() -> None:
    scripts = [
        EXP / "run_one_arm.sh",
        EXP / "run_reference_prelude.sh",
        EXP / "restore_reference.sh",
        EXP / "build_candidate_image.sh",
        ROOT / "scripts" / "memguard.sh",
        ROOT / "scripts" / "memguard-start.sh",
    ]
    for path in scripts:
        res = subprocess.run(["bash", "-n", str(path)], capture_output=True, text=True)
        assert res.returncode == 0, (path.name, res.stderr)


def test_reference_prelude_uses_current_harness_with_012_overlay() -> None:
    text = (EXP / "run_reference_prelude.sh").read_text(encoding="utf-8")
    # The current bench harness validates live 0.1.2 container labels, so the
    # reference config must be copied from ref-012 into a git-ignored overlay.
    assert 'REF_CFG="config/arm-012ref.local.json"' in text
    assert 'cp "$REF/config/cluster.json" "$REPO/$REF_CFG"' in text
    assert '--cluster-config "$REF_CFG" bench' in text
    assert '--gateway-status-cmd "$WORKERS status"' in text
    assert '--gateway-ring-id ds41f-ring' in text
    # External-client proof must parse the peer column of `ss -Htn`, not an
    # assumed 4-column layout.
    assert "NF >= 5" in text and "$5 !~" in text


def test_arm_and_build_scripts_carry_required_safety_flags() -> None:
    arm = (EXP / "run_one_arm.sh").read_text(encoding="utf-8")
    assert '--cluster-config "$CONFIG" cluster start --replace --apply' in arm
    assert '--gateway-status-cmd "$WORKERS status"' in arm
    assert '--gateway-ring-id ds41f-ring' in arm

    watch = (EXP / "watch_ring_idle.py").read_text(encoding="utf-8")
    # The gate is for Ring 1 only; other rings' jobs (e.g. Ring 2 cron) must
    # not be counted as Ring 1 activity.
    assert 'j.get("machine") == "ds41f-ring"' in watch
    assert 'j.get("model_pool") == "nemochonk-flash"' in watch
    assert 'ring1_jobs' in watch

    build = (EXP / "build_candidate_image.sh").read_text(encoding="utf-8")
    assert "m < 64" in build
    assert "State.Running" in build
    assert "./bin/spark build image --apply --jobs 8" in build
    assert "IMAGE_ID_MISMATCH" in build
