#!/usr/bin/env bash
# Drain Ring 1 and benchmark the already-running production 0.1.2 as A0.
# Does not stop or boot containers.  Caller owns restore/resume on failure.
set -uo pipefail

REPO="/Users/jordiposthumus/SparkSetup/nemochonk-lanes/wave13-032-consolidated"
REF="/Users/jordiposthumus/SparkSetup/nemochonk-lanes/ref-012"
EXP="$REPO/experiments/2026-12-31-037-e3-qualification"
RAW="$EXP/raw"
WORKERS="/Users/jordiposthumus/DSG/workers.sh"
LABEL="${1:-A0-ref-037}"
SUITE="${2:-tp3-triangle}"
OUT="${3:-$RAW/manifests}"
mkdir -p "$RAW" "$OUT"

# Reference the already-running 0.1.2 container with the exact ref-012 config.
REF_CFG="config/arm-012ref.local.json"
cp "$REF/config/cluster.json" "$REPO/$REF_CFG"

RECEIPT="$RAW/receipt_${LABEL}.txt"
{
  date -u '+started_utc=%Y-%m-%dT%H:%M:%SZ'
  echo "config=$REF_CFG sha256=$(shasum -a 256 "$REPO/$REF_CFG" | awk '{print $1}')"
  echo "suite=$SUITE sha256=$(shasum -a 256 "$REPO/config/suites/$SUITE.json" | awk '{print $1}')"
  echo "git_head=$(git -C "$REPO" rev-parse HEAD)"
  echo -n "running_image="
  ssh -o BatchMode=yes Spark6-lan 'docker inspect -f "{{.Config.Image}} {{.Image}} label={{index .Config.Labels \"local.spark-nemochonk.spark_nemochonk.version\"}}" spark-nemochonk' 2>/dev/null || echo probe_failed
  echo "pre_bench_thermals_mC:"
  for h in Spark6-lan Spark4 Spark5; do
    echo -n "$h="
    ssh -o BatchMode=yes "$h" 'for z in /sys/class/thermal/thermal_zone*/temp; do cat "$z" 2>/dev/null; done | sort -nr | head -1' || echo probe_failed
  done
  echo "pre_bench_clocks_and_temps:"
  for h in Spark6-lan Spark4 Spark5; do
    echo -n "$h="
    ssh -o BatchMode=yes "$h" 'nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv,noheader,nounits 2>/dev/null | head -1' || echo probe_failed
  done
} 2>&1 | tee "$RECEIPT"

echo "draining ds41f-ring at StarGate" | tee "$RAW/drain_action_${LABEL}.txt"
"$WORKERS" drain ds41f-ring 2>&1 | tee -a "$RAW/drain_action_${LABEL}.txt"
# Let any in-flight request finish (explicit owner handoff may still have one
# request on the ring); do not stop/replace until load and external TCP are 0.
DRAIN_DEADLINE=$(( $(date +%s) + 900 ))
while true; do
  DRAIN_OK_NOW=$( "$WORKERS" status | python3 -c 'import json,sys; d=json.load(sys.stdin); w=[x for x in d.get("workers",[]) if x.get("id")=="ds41f-ring"][0]; print(int(bool(w.get("drained") and w.get("gateway_drained") and (w.get("load") in (0,0.0)) and (w.get("queued") in (0,0,None)))))' 2>/dev/null || echo 0 )
  EXT_NOW=$(ssh -o BatchMode=yes Spark6-lan 'bash -s' <<'REMOTE'
ss -Htn '( sport = :8000 )' 2>/dev/null | awk '$1 == "ESTAB" && NF >= 5 && $5 !~ /^127\./ && $5 !~ /^\[::1\]/ && $5 !~ /^\[?::ffff:127\./ {count++} END {print count+0}'
REMOTE
)
  if [ "${DRAIN_OK_NOW:-0}" = "1" ] && [ "${EXT_NOW:-1}" = "0" ]; then break; fi
  if [ "$(date +%s)" -ge "$DRAIN_DEADLINE" ]; then
    echo "DRAIN_WAIT_TIMEOUT drain_ok=$DRAIN_OK_NOW external_tcp_8000=$EXT_NOW" | tee -a "$RAW/drain_action_${LABEL}.txt"
    break
  fi
  echo "waiting for in-flight requests to drain (load=$( "$WORKERS" status | python3 -c 'import json,sys; d=json.load(sys.stdin); w=[x for x in d.get("workers",[]) if x.get("id")=="ds41f-ring"][0]; print(w.get("load"))' 2>/dev/null || echo '?') external_tcp_8000=$EXT_NOW)" | tee -a "$RAW/drain_action_${LABEL}.txt"
  sleep 5
done

DRAIN_OK=0
{
  date -u '+drain_proof_start=%Y-%m-%dT%H:%M:%SZ'
  for i in 1 2; do
    "$WORKERS" status | python3 -c 'import json,sys; d=json.load(sys.stdin); w=[x for x in d.get("workers",[]) if x.get("id")=="ds41f-ring"][0]; print({k:w.get(k) for k in ["drained","gateway_drained","queued","load","is_healthy","last_request_finished_at"]})'
    echo -n "external_tcp_8000="
    ssh -o BatchMode=yes Spark6-lan 'bash -s' <<'REMOTE' || echo "probe_failed"
ss -Htn '( sport = :8000 )' 2>/dev/null | awk '$1 == "ESTAB" && NF >= 5 && $5 !~ /^127\./ && $5 !~ /^\[::1\]/ && $5 !~ /^\[?::ffff:127\./ {count++} END {print count+0}'
REMOTE
    sleep 2
  done
  date -u '+drain_proof_end=%Y-%m-%dT%H:%M:%SZ'
} 2>&1 | tee "$RAW/drain_proof_${LABEL}.txt"

if ! "$WORKERS" status | python3 -c 'import json,sys; d=json.load(sys.stdin); w=[x for x in d.get("workers",[]) if x.get("id")=="ds41f-ring"][0]; sys.exit(0 if (w.get("drained") and w.get("gateway_drained") and (w.get("load") in (0,0.0)) and (w.get("queued") in (0,0,None))) else 1)'; then
  echo "REFUSING A0: ring not drained" | tee -a "$RECEIPT"
  exit 2
fi
EXT=$(ssh -o BatchMode=yes Spark6-lan 'bash -s' <<'REMOTE'
ss -Htn '( sport = :8000 )' 2>/dev/null | awk '$1 == "ESTAB" && NF >= 5 && $5 !~ /^127\./ && $5 !~ /^\[::1\]/ && $5 !~ /^\[?::ffff:127\./ {count++} END {print count+0}'
REMOTE
)
if [ "${EXT:-1}" != "0" ]; then
  echo "REFUSING A0: external_tcp_8000=$EXT" | tee -a "$RECEIPT"
  exit 3
fi

echo "capturing 0.1.2 head log before bench"
ssh -o BatchMode=yes Spark6-lan 'docker logs --tail 12000 spark-nemochonk' > "$RAW/head_${LABEL}.log" 2>&1 || true

BENCHLOG="$RAW/bench_${LABEL}.log"
{
  date -u '+bench_start=%Y-%m-%dT%H:%M:%SZ'
  echo "label=$LABEL suite=$SUITE"
} 2>&1 | tee -a "$RECEIPT"
GATE_ARG=""
if [ "${RUN_GATES:-0}" = "1" ]; then
  GATE_ARG="--run-gates"
fi
echo "bench_gates=$([ -n "$GATE_ARG" ] && echo on || echo off)" | tee -a "$RECEIPT"
(cd "$REPO" && timeout 2400 ./bin/spark --cluster-config "$REF_CFG" bench --suite "$SUITE" --label "$LABEL" --output "$OUT" --gateway-status-cmd "$WORKERS status" --gateway-ring-id ds41f-ring $GATE_ARG) > "$BENCHLOG" 2>&1
RC=$?
echo "bench_exit=$RC" | tee -a "$RECEIPT"
ssh -o BatchMode=yes Spark6-lan 'docker logs --tail 20000 spark-nemochonk' > "$RAW/head_${LABEL}_after.log" 2>&1 || true
date -u '+finished_utc=%Y-%m-%dT%H:%M:%SZ' | tee -a "$RECEIPT"
tail -14 "$BENCHLOG"
exit "$RC"
