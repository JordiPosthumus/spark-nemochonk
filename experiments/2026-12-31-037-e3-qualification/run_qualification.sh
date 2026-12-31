#!/usr/bin/env bash
# Canonical A-B-A qualification for the E3 winner on drained Ring 1:
#   ref A0 -> candidate boot 1 (+c1to5, probe, 32k/128k needles)
#          -> ref A1 -> candidate boot 2 (+probe, 32k/128k needles) -> restore.
# Always restores/verifies 0.1.2 and readmits Ring 1 on exit (including failure).
set -uo pipefail

REPO="/Users/jordiposthumus/SparkSetup/nemochonk-lanes/wave13-032-consolidated"
EXP="$REPO/experiments/2026-12-31-037-e3-qualification"
RAW="$EXP/raw"
WORKERS="/Users/jordiposthumus/DSG/workers.sh"
SUITE="${SUITE:-tp3-triangle}"
CANDIDATE_CONFIG="${CANDIDATE_CONFIG:?set CANDIDATE_CONFIG to the repo-relative winning config}"
CANDIDATE_TAG="${CANDIDATE_TAG:-E3}"
MAX_WINDOW_SECONDS="${MAX_WINDOW_SECONDS:-7200}"
mkdir -p "$RAW" "$RAW/manifests"

CANDIDATE_STARTED=0
WINDOW_OPENED=0
RESTORED=0
WINDOW_START=$(date +%s)

log() { printf '[%s] %s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$*"; }

verify_reference_running() {
  curl -fsS --max-time 10 http://192.168.100.215:8000/health >/dev/null 2>&1 || return 1
  local h got expected
  for pair in "Spark6-lan:sha256:877bee454aa277b718b7a64621cb2e71cbea4156cb3c5d28cd057b09a599aad0" "Spark4:sha256:877bee454aa277b718b7a64621cb2e71cbea4156cb3c5d28cd057b09a599aad0" "Spark5:sha256:5985dc7c0759315f189581e22bd82f4f13713b575bee224070112030ddeeb261"; do
    h="${pair%%:*}"; expected="true|spark-nemochonk:0.1.2|${pair#*:}|0.1.2"
    got=$(ssh -o BatchMode=yes "$h" 'docker inspect -f "{{.State.Running}}|{{.Config.Image}}|{{.Image}}|{{index .Config.Labels \"local.spark-nemochonk.spark_nemochonk.version\"}}" spark-nemochonk' 2>/dev/null || true)
    [ "$got" = "$expected" ] || return 1
  done
  return 0
}

cleanup() {
  rc=$?
  trap - EXIT
  if [ "$RESTORED" = 0 ]; then
    if [ "$CANDIDATE_STARTED" = 1 ]; then
      log "cleanup: restoring 0.1.2 and readmitting Ring 1 (rc=$rc)"
      if ! "$EXP/restore_reference.sh" "$RAW/restore_012_$(date -u +%Y%m%dT%H%M%SZ).log"; then
        log "CLEANUP RESTORE FAILED: Ring 1 may still be drained"
        rc=1
      else
        log "cleanup: 0.1.2 restored and Ring 1 resumed"
      fi
    elif [ "$WINDOW_OPENED" = 1 ]; then
      if verify_reference_running; then
        log "cleanup: 0.1.2 verified running/healthy; resuming Ring 1 without restart"
        "$WORKERS" resume ds41f-ring >/dev/null 2>&1 || rc=1
        RESUMED=0
        for i in $(seq 1 10); do
          if "$WORKERS" status | python3 -c 'import json,sys; d=json.load(sys.stdin); w=[x for x in d.get("workers",[]) if x.get("id")=="ds41f-ring"][0]; sys.exit(0 if (w.get("drained") is False and w.get("gateway_drained") is False and w.get("is_healthy") is True) else 1)'; then
            RESUMED=1; break
          fi
          sleep 2
        done
        if [ "$RESUMED" != 1 ]; then
          log "cleanup: resume verification failed; restoring production via restart"
          "$EXP/restore_reference.sh" "$RAW/restore_012_$(date -u +%Y%m%dT%H%M%SZ).log" || rc=1
        fi
      else
        log "cleanup: 0.1.2 not verified; restoring production"
        "$EXP/restore_reference.sh" "$RAW/restore_012_$(date -u +%Y%m%dT%H%M%SZ).log" || rc=1
      fi
    else
      log "cleanup: window never opened; no ring action"
    fi
    RESTORED=1
  fi
  exit "$rc"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

if [ "${ALLOW_EXPLICIT_HANDOFF:-0}" = "1" ]; then
  log "explicit owner handoff recorded; skipping the 10-minute idle wait"
else
  log "qualification start; requiring 10-minute continuous Ring 1 idle"
  if ! /Users/jordiposthumus/SparkSetup/.m3-test-venv/bin/python "$EXP/wait_for_idle.py" --ring ds41f-ring --idle-seconds 600 --once; then
    log "NOT IDLE: refusing to open window"
    exit 4
  fi
fi

RUNNING_IMAGE=$(ssh -o BatchMode=yes Spark6-lan 'docker inspect -f "{{.Config.Image}} {{.Image}} label={{index .Config.Labels \"local.spark-nemochonk.spark_nemochonk.version\"}}" spark-nemochonk' 2>/dev/null || true)
log "running container before window: $RUNNING_IMAGE"
case "$RUNNING_IMAGE" in
  *"spark-nemochonk:0.1.2"*"label=0.1.2"*) ;;
  *) log "REFUSING: expected running 0.1.2 production container"; exit 5 ;;
esac
[ -f "$REPO/$CANDIDATE_CONFIG" ] || { log "REFUSING: missing candidate config $CANDIDATE_CONFIG"; exit 6; }
log "candidate config=$CANDIDATE_CONFIG sha256=$(shasum -a 256 "$REPO/$CANDIDATE_CONFIG" | awk '{print $1}')"

log "host safety snapshot"
for h in Spark6-lan Spark4 Spark5; do
  log -n "$h gdm3="
  ssh -o BatchMode=yes "$h" 'systemctl is-enabled gdm3 2>/dev/null || true' 2>/dev/null | tr '\n' ' '
  log -n "clocks="
  ssh -o BatchMode=yes "$h" 'nvidia-smi --query-gpu=clocks.sm,temperature.gpu --format=csv,noheader,nounits 2>/dev/null | head -1' 2>/dev/null | tr '\n' ' '
  log ""
done

log "=== A0: already-running 0.1.2 reference ==="
WINDOW_OPENED=1
"$EXP/run_reference_prelude.sh" A0-ref-037 "$SUITE" || { log "A0 failed; cleanup will verify/resume"; exit 1; }

log "=== candidate boot 1 ==="
CANDIDATE_STARTED=1
LABEL="${CANDIDATE_TAG}B1-037-$(date -u +%H%M)"
EXTRA_SUITE="${EXTRA_SUITE:-c1to5-longctx}" "$EXP/run_arm.sh" "$CANDIDATE_CONFIG" "$LABEL" "$SUITE" || { log "candidate boot 1 failed"; exit 1; }
log "candidate boot 1 done; restoring 0.1.2 for mid reference"
"$EXP/restore_reference.sh" "$RAW/restore_012_after_b1_$(date -u +%Y%m%dT%H%M%SZ).log" || { log "restore after B1 failed"; exit 1; }
CANDIDATE_STARTED=0

log "=== A1: interleaved 0.1.2 reference ==="
"$EXP/run_reference_prelude.sh" A1-ref-037 "$SUITE" || { log "A1 failed; cleanup will verify/resume"; exit 1; }

log "=== candidate boot 2 ==="
CANDIDATE_STARTED=1
LABEL="${CANDIDATE_TAG}B2-037-$(date -u +%H%M)"
"$EXP/run_arm.sh" "$CANDIDATE_CONFIG" "$LABEL" "$SUITE" || { log "candidate boot 2 failed"; exit 1; }
log "candidate boot 2 done; restoring 0.1.2 and readmitting Ring 1"
"$EXP/restore_reference.sh" "$RAW/restore_012_final_$(date -u +%Y%m%dT%H%M%SZ).log" || { log "final restore failed"; exit 1; }
CANDIDATE_STARTED=0
RESTORED=1
log "qualification window complete; 0.1.2 restored and verified"
exit 0
