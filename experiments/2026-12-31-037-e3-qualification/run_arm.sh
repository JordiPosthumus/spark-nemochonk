#!/usr/bin/env bash
# Start one 0.3.2 experimental arm on the drained Ring 1 and run the canonical
# tp3-triangle suite.  Does not restore production; caller/run_window.sh owns
# restore on exit/failure.
set -uo pipefail

REPO="/Users/jordiposthumus/SparkSetup/nemochonk-lanes/wave13-032-consolidated"
EXP="$REPO/experiments/2026-12-31-037-e3-qualification"
RAW="$EXP/raw"
WORKERS="/Users/jordiposthumus/DSG/workers.sh"
CONFIG="${1:?usage: run_arm.sh <repo-relative-config> <label> <suite>}"
LABEL="${2:?usage: run_arm.sh <repo-relative-config> <label> <suite>}"
SUITE="${3:?usage: run_arm.sh <repo-relative-config> <label> <suite>}"
OUT="${4:-$RAW/manifests}"
mkdir -p "$RAW" "$OUT"

max_thermal_all() {
  local h val max=0 bad=0
  for h in Spark6-lan Spark4 Spark5; do
    if ! val=$(ssh -o BatchMode=yes "$h" 'for z in /sys/class/thermal/thermal_zone*/temp; do cat "$z" 2>/dev/null; done | sort -nr | head -1' 2>/dev/null); then
      bad=1
    fi
    val=${val//[^0-9]/}
    if [ -z "$val" ]; then
      bad=1
      val=0
    fi
    echo "$h=${val}" >&2
    [ "$val" -gt "$max" ] && max=$val
  done
  if [ "$bad" != "0" ]; then
    return 1
  fi
  echo "$max"
}

RECEIPT="$RAW/receipt_${LABEL}.txt"
{
  date -u '+started_utc=%Y-%m-%dT%H:%M:%SZ'
  echo "config=$CONFIG sha256=$(shasum -a 256 "$REPO/$CONFIG" | awk '{print $1}')"
  echo "suite=$SUITE sha256=$(shasum -a 256 "$REPO/config/suites/$SUITE.json" | awk '{print $1}')"
  echo "git_head=$(git -C "$REPO" rev-parse HEAD)"
  echo "gateway_status_before_boot:"
  "$WORKERS" status | python3 -c 'import json,sys; d=json.load(sys.stdin); print([{"id":w.get("id"),"drained":w.get("drained"),"gateway_drained":w.get("gateway_drained"),"queued":w.get("queued"),"load":w.get("load"),"is_healthy":w.get("is_healthy")} for w in d.get("workers",[])])'
} 2>&1 | tee "$RECEIPT"

# Cooling gate: wait for every node's hottest thermal zone to be <= 55 C.
WAIT_START=$(date +%s)
while true; do
  if ! MAXT=$(max_thermal_all 2>>"$RECEIPT"); then
    echo "THERMAL_PROBE_FAILED: fail-closed cooling gate" | tee -a "$RECEIPT"
    exit 5
  fi
  echo "pre_boot_thermal_max_mC=$MAXT" | tee -a "$RECEIPT"
  [ "$MAXT" -le 53000 ] && break
  if [ $(( $(date +%s) - WAIT_START )) -ge 900 ]; then
    echo "THERMAL_GATE_TIMEOUT max=$MAXT (limit 53000)" | tee -a "$RECEIPT"
    exit 4
  fi
  echo "waiting for cooling (max=${MAXT}mC)..." | tee -a "$RECEIPT"
  sleep 30
done

echo "pre_boot_clocks_and_temps:" | tee -a "$RECEIPT"
for h in Spark6-lan Spark4 Spark5; do
  echo -n "$h=" | tee -a "$RECEIPT"
  ssh -o BatchMode=yes "$h" 'nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv,noheader,nounits 2>/dev/null | head -1' 2>/dev/null | tee -a "$RECEIPT" || true
done

echo "loaded_images_before:" | tee -a "$RECEIPT"
for h in Spark6-lan Spark4 Spark5; do
  echo -n "$h=" | tee -a "$RECEIPT"
  ssh -o BatchMode=yes "$h" 'docker inspect -f "{{.Id}} label={{index .Config.Labels \"local.spark-nemochonk.spark_nemochonk.version\"}}" spark-nemochonk:0.3.2 2>/dev/null' 2>/dev/null | tee -a "$RECEIPT" || true
done

# Ensure Ring 1 is drained before replacing the current container.
"$WORKERS" drain ds41f-ring > "$RAW/drain_action_${LABEL}.json" 2>&1 || true
sleep 2
DRAIN_OK=0
for i in 1 2; do
  if "$WORKERS" status | python3 -c 'import json,sys; d=json.load(sys.stdin); w=[x for x in d.get("workers",[]) if x.get("id")=="ds41f-ring"][0]; sys.exit(0 if (w.get("drained") and w.get("gateway_drained") and (w.get("load") in (0,0.0)) and (w.get("queued") in (0,0,None))) else 1)'; then
    DRAIN_OK=$((DRAIN_OK+1))
  fi
  sleep 2
done
EXT=$(ssh -o BatchMode=yes Spark6-lan 'bash -s' <<'REMOTE'
ss -Htn '( sport = :8000 )' 2>/dev/null | awk '$1 == "ESTAB" && NF >= 5 && $5 !~ /^127\./ && $5 !~ /^\[::1\]/ && $5 !~ /^\[?::ffff:127\./ {count++} END {print count+0}'
REMOTE
)
echo "drain_proof_passes=$DRAIN_OK external_tcp_8000=$EXT" | tee -a "$RECEIPT"
if [ "$DRAIN_OK" -lt 2 ] || [ "${EXT:-1}" != "0" ]; then
  echo "REFUSING to start candidate: ring is not cleanly drained" | tee -a "$RECEIPT"
  exit 2
fi

echo "starting $LABEL with $CONFIG"
STARTLOG="$RAW/cluster_start_${LABEL}.log"
if ! (cd "$REPO" && timeout 1800 ./bin/spark --cluster-config "$CONFIG" cluster start --replace --apply) > "$STARTLOG" 2>&1; then
  echo "CLUSTER_START_FAILED (see $STARTLOG)"
  tail -30 "$STARTLOG"
  exit 1
fi

echo "capturing startup log"
ssh -o BatchMode=yes Spark6-lan 'docker logs --tail 8000 spark-nemochonk' > "$RAW/head_${LABEL}.log" 2>&1 || true
HEALTH=FAIL
for i in $(seq 1 30); do
  if curl -fsS --max-time 10 http://192.168.100.215:8000/health >/dev/null 2>&1; then
    HEALTH=200
    break
  fi
  sleep 2
done
echo "startup_health=$HEALTH" | tee -a "$RECEIPT"
echo "loaded_images_after:" | tee -a "$RECEIPT"
IMAGE_OK=1
for h in Spark6-lan Spark4 Spark5; do
  echo -n "$h=" | tee -a "$RECEIPT"
  got=$(ssh -o BatchMode=yes "$h" 'docker inspect -f "{{.State.Running}}|{{.Config.Image}}|{{.Image}}|{{index .Config.Labels \"local.spark-nemochonk.spark_nemochonk.version\"}}" spark-nemochonk' 2>/dev/null || true)
  echo "$got" | tee -a "$RECEIPT"
  IFS='|' read -r running image_tag image_id version <<< "$got"
  if [ "$running" != "true" ] || [ "$image_tag" != "spark-nemochonk:0.3.2" ] || [ "$version" != "0.3.2" ]; then
    echo "IMAGE_ASSERT_FAILED $h expected=true|spark-nemochonk:0.3.2|...|0.3.2 got=$got" | tee -a "$RECEIPT"
    IMAGE_OK=0
  fi
done
if [ "$HEALTH" != "200" ] || [ "$IMAGE_OK" != "1" ]; then
  echo "STARTUP_GATE_FAILED health=$HEALTH image_ok=$IMAGE_OK" | tee -a "$RECEIPT"
  exit 1
fi

BENCHLOG="$RAW/bench_${LABEL}.log"
{
  date -u '+bench_start=%Y-%m-%dT%H:%M:%SZ'
  echo "bench $LABEL suite=$SUITE"
} 2>&1 | tee -a "$RECEIPT"
GATE_ARG=""
if [ "${RUN_GATES:-1}" = "1" ]; then
  GATE_ARG="--run-gates"
fi
echo "bench_gates=$([ -n "$GATE_ARG" ] && echo on || echo off)" | tee -a "$RECEIPT"
(cd "$REPO" && timeout 2400 ./bin/spark --cluster-config "$CONFIG" bench --suite "$SUITE" --label "$LABEL" --output "$OUT" --gateway-status-cmd "$WORKERS status" --gateway-ring-id ds41f-ring $GATE_ARG) > "$BENCHLOG" 2>&1
RC=$?
echo "bench_exit=$RC" | tee -a "$RECEIPT"
ssh -o BatchMode=yes Spark6-lan 'docker logs --tail 12000 spark-nemochonk' > "$RAW/head_${LABEL}_after.log" 2>&1 || true

# In-image hardware 0-ULP probe while the candidate container is loaded and idle.
if [ "${RUN_PROBE:-1}" = "1" ]; then
  echo "probe_start=$(date -u '+%Y-%m-%dT%H:%M:%SZ')" | tee -a "$RECEIPT"
  ssh -o BatchMode=yes Spark6-lan 'docker exec spark-nemochonk python3 /workspace/probe_sm121_wave12.py --json-out /tmp/probe_037.json' > "$RAW/probe_${LABEL}.log" 2>&1
  PROBE_RC=$?
  echo "probe_exit=$PROBE_RC" | tee -a "$RECEIPT"
  scp -q Spark6-lan:/tmp/probe_037.json "$RAW/probe_${LABEL}.json" 2>/dev/null || echo "probe_json_copy_failed" | tee -a "$RECEIPT"
  if [ "$PROBE_RC" != "0" ]; then RC=6; fi
fi

# 128k long-context needle (32k needle is part of --run-gates on canonical).
if [ "${RUN_NEEDLE_128K:-1}" = "1" ] && [ "$RC" = "0" ]; then
  echo "needle_128k_start=$(date -u '+%Y-%m-%dT%H:%M:%SZ')" | tee -a "$RECEIPT"
  KEYFILE=$(mktemp)
  printf 'EMPTY\n' > "$KEYFILE"
  /Users/jordiposthumus/SparkSetup/.m3-test-venv/bin/python "$REPO/tools/needle.py" http://192.168.100.215:8000 "$KEYFILE" 131072 NemoChonkFlash > "$RAW/needle_128k_${LABEL}.log" 2>&1
  NEEDLE_RC=$?
  rm -f "$KEYFILE"
  echo "needle_128k_exit=$NEEDLE_RC" | tee -a "$RECEIPT"
  if [ "$NEEDLE_RC" != "0" ]; then RC=7; fi
fi

# Optional diagnostic concurrency sweep on the same candidate boot (no gates).
if [ -n "${EXTRA_SUITE:-}" ] && [ "$RC" = "0" ]; then
  EXLOG="$RAW/bench_${LABEL}_${EXTRA_SUITE}.log"
  echo "extra_suite=$EXTRA_SUITE start=$(date -u '+%Y-%m-%dT%H:%M:%SZ')" | tee -a "$RECEIPT"
  (cd "$REPO" && timeout 1800 ./bin/spark --cluster-config "$CONFIG" bench --suite "$EXTRA_SUITE" --label "${LABEL}-${EXTRA_SUITE}" --output "$OUT" --gateway-status-cmd "$WORKERS status" --gateway-ring-id ds41f-ring) > "$EXLOG" 2>&1
  EXRC=$?
  echo "extra_suite_exit=$EXRC" | tee -a "$RECEIPT"
  if [ "$EXRC" != "0" ]; then RC=8; fi
fi
echo "post_bench_clocks_and_temps:" | tee -a "$RECEIPT"
for h in Spark6-lan Spark4 Spark5; do
  echo -n "$h=" | tee -a "$RECEIPT"
  ssh -o BatchMode=yes "$h" 'nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv,noheader,nounits 2>/dev/null | head -1' 2>/dev/null | tee -a "$RECEIPT" || true
done
date -u '+finished_utc=%Y-%m-%dT%H:%M:%SZ' | tee -a "$RECEIPT"
tail -14 "$BENCHLOG"
exit "$RC"
