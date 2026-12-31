#!/usr/bin/env bash
# First idle-window speed screen: A0 (already-running 0.1.2) then repaired R3
# baseline and arms E1..E6 on the 0.3.2 image.  Always restores 0.1.2 and
# readmits Ring 1 on exit (including failure).
set -uo pipefail

REPO="/Users/jordiposthumus/SparkSetup/nemochonk-lanes/wave13-032-consolidated"
EXP="$REPO/experiments/2026-12-31-034-next-speed"
RAW="$EXP/raw"
WORKERS="/Users/jordiposthumus/DSG/workers.sh"
SUITE="tp3-triangle"
MAX_WINDOW_SECONDS="${MAX_WINDOW_SECONDS:-6600}"
mkdir -p "$RAW" "$RAW/manifests"

CANDIDATE_STARTED=0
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
    else
      log "cleanup: no candidate booted; resuming Ring 1"
      "$WORKERS" resume ds41f-ring || rc=1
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
if ! "$EXP/run_reference_prelude.sh" A0-ref-034 "$SUITE"; then
  log "A0 reference bench failed; Ring 1 remains 0.1.2, resuming"
  exit 1
fi

# label|config|description
ARMS=(
  "R3|config/arm-034-r3-alloff.local.json|repaired 0.3.2 baseline"
  "E1|config/arm-034-e1-sharedw2-32.local.json|SHARED_W2_MIN_M=32"
  "E2|config/arm-034-e2-bf12-aot-off.local.json|BF12 AoT GEMV/TC-GEMM off"
  "E6|config/arm-034-e6-draft-lmhead-mm16.local.json|draft lm_head max_m=16"
  "E3|config/arm-034-e3-sm121-bundle-off.local.json|SM121/custom decode bundle off"
  "E4|config/arm-034-e4-sp-prefill-off.local.json|SP residual prefill off"
  "E5|config/arm-034-e5-zs-tc-fc2-off.local.json|ZERO_SKIP_TC_FC2 off"
)

for entry in "${ARMS[@]}"; do
  IFS='|' read -r tag cfg desc <<< "$entry"
  elapsed=$(( $(date +%s) - WINDOW_START ))
  if [ "$elapsed" -ge "$MAX_WINDOW_SECONDS" ]; then
    log "window time budget reached (${elapsed}s >= ${MAX_WINDOW_SECONDS}s); skipping $tag and remaining arms"
    break
  fi
  if [ "$tag" = "E5" ]; then
    avail_mb=$(ssh -o BatchMode=yes Spark6-lan 'awk "/MemAvailable/{print int(\$2/1024)}" /proc/meminfo' 2>/dev/null || echo 0)
    log "E5 precondition: Spark6 MemAvailable=${avail_mb} MiB"
    if [ "${avail_mb:-0}" -lt 2500 ]; then
      log "SKIP E5: MemAvailable ${avail_mb} MiB < 2500 MiB safety floor"
      continue
    fi
  fi

  LABEL="${tag}-034-$(date -u +%H%M)"
  log "=== $tag ($desc) label=$LABEL config=$cfg ==="
  CANDIDATE_STARTED=1
  if ! "$EXP/run_arm.sh" "$cfg" "$LABEL" "$SUITE"; then
    log "ARM_FAILED tag=$tag label=$LABEL; stopping screen and restoring via trap"
    exit 1
  fi
  log "ARM_DONE tag=$tag label=$LABEL"
done

log "window screen complete; restoring production via trap"
exit 0
