#!/usr/bin/env bash
# E3 isolation window: A0 (running 0.1.2), R3 baseline, then single-flag-off
# arms F, X, S, R, G and an E3 confirmation boot on the 0.3.2 image.
# Always restores/verifies 0.1.2 and readmits Ring 1 on exit (including failure).
set -uo pipefail

REPO="/Users/jordiposthumus/SparkSetup/nemochonk-lanes/wave13-032-consolidated"
EXP="$REPO/experiments/2026-12-31-035-e3-isolation"
RAW="$EXP/raw"
WORKERS="/Users/jordiposthumus/DSG/workers.sh"
SUITE="${SUITE:-sampled}"   # fast 4-case isolation screen; canonical tp3-triangle + c1to5 in qualification
MAX_WINDOW_SECONDS="${MAX_WINDOW_SECONDS:-4200}"
mkdir -p "$RAW" "$RAW/manifests"

CANDIDATE_STARTED=0
WINDOW_OPENED=0
RESTORED=0
WINDOW_START=$(date +%s)

log() {
  if [ "${1:-}" = "-n" ]; then
    shift
    printf '[%s] %s' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$*"
  else
    printf '[%s] %s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$*"
  fi
}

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
        for i in 1 2 3 4 5 6 7 8 9 10; do
          if "$WORKERS" status | python3 -c 'import json,sys; d=json.load(sys.stdin); w=[x for x in d.get("workers",[]) if x.get("id")=="ds41f-ring"][0]; sys.exit(0 if (w.get("drained") is False and w.get("gateway_drained") is False and w.get("is_healthy") is True) else 1)'; then
            RESUMED=1; break
          fi
          sleep 2
        done
        if [ "$RESUMED" = 1 ]; then
          log "cleanup: Ring 1 readmitted (drained=false, healthy=true)"
        else
          log "cleanup: resume verification failed; restoring production via restart"
          if ! "$EXP/restore_reference.sh" "$RAW/restore_012_$(date -u +%Y%m%dT%H%M%SZ).log"; then
            log "CLEANUP RESTORE FAILED: Ring 1 may still be drained"
            rc=1
          fi
        fi
      else
        log "cleanup: ring was opened but 0.1.2 is not verified; restoring production"
        if ! "$EXP/restore_reference.sh" "$RAW/restore_012_$(date -u +%Y%m%dT%H%M%SZ).log"; then
          log "CLEANUP RESTORE FAILED: Ring 1 may still be drained"
          rc=1
        fi
      fi
    else
      log "cleanup: window was never opened; no ring action"
    fi
    RESTORED=1
  fi
  exit "$rc"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

if [ "${ALLOW_EXPLICIT_HANDOFF:-0}" = "1" ]; then
  log "explicit owner handoff recorded; skipping the 10-minute idle wait (drain proof still enforced)"
else
  log "window start; checking 10-minute continuous Ring 1 idle"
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
if ! "$EXP/run_reference_prelude.sh" A0-ref-035 "$SUITE"; then
  log "A0 reference bench failed; Ring 1 remains 0.1.2, cleanup will verify and resume"
  exit 1
fi

# tag|config|description
ARMS=(
  "R3|config/arm-035-r3.local.json|repaired 0.3.2 baseline at production sizing"
  "F|config/arm-035-f.local.json|CERT2_FUSED_PIPELINE=0 only"
  "X|config/arm-035-x.local.json|CERT2_SPARSE_RESET=0 only"
  "S|config/arm-035-s.local.json|SM121_SPARSE_MQA=0 only"
  "R|config/arm-035-r.local.json|SM121_MOE_ROUTER=0 only"
  "G|config/arm-035-g.local.json|SM121_GDP=0 only"
  "E3B|config/arm-035-e3b.local.json|full E3 bundle off, confirmation boot"
)

for entry in "${ARMS[@]}"; do
  IFS='|' read -r tag cfg desc <<< "$entry"
  elapsed=$(( $(date +%s) - WINDOW_START ))
  if [ "$elapsed" -ge "$MAX_WINDOW_SECONDS" ]; then
    log "window time budget reached (${elapsed}s >= ${MAX_WINDOW_SECONDS}s); skipping $tag and remaining arms"
    break
  fi

  LABEL="${tag}-035-$(date -u +%H%M)"
  log "=== $tag ($desc) label=$LABEL config=$cfg ==="
  CANDIDATE_STARTED=1
  if ! "$EXP/run_arm.sh" "$cfg" "$LABEL" "$SUITE"; then
    log "ARM_FAILED tag=$tag label=$LABEL; stopping screen and restoring via trap"
    exit 1
  fi
  log "ARM_DONE tag=$tag label=$LABEL"
done

log "window isolation screen complete; restoring production via trap"
exit 0
