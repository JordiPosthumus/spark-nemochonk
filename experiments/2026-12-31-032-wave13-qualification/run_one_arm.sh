#!/usr/bin/env bash
# Start one candidate arm on the drained ring and run one canonical bench suite.
# Does not stop the cluster; the operator/lead decides the next arm or restore.
set -uo pipefail

REPO="/Users/jordiposthumus/SparkSetup/nemochonk-lanes/wave13-032-consolidated"
EXP="$REPO/experiments/2026-12-31-031-overnight-autoresearch"
RAW="$EXP/raw"
WORKERS="/Users/jordiposthumus/DSG/workers.sh"
CONFIG="${1:?usage: run_one_arm.sh <repo-relative-config> <label> <suite>}"
LABEL="${2:?usage: run_one_arm.sh <repo-relative-config> <label> <suite>}"
SUITE="${3:?usage: run_one_arm.sh <repo-relative-config> <label> <suite>}"
OUT="${4:-$RAW/manifests}"
mkdir -p "$RAW" "$OUT"

RECEIPT="$RAW/receipt_${LABEL}.txt"
{
  date -u '+started_utc=%Y-%m-%dT%H:%M:%SZ'
  echo "config=$CONFIG sha256=$(shasum -a 256 "$REPO/$CONFIG" | awk '{print $1}')"
  echo "suite=$SUITE sha256=$(shasum -a 256 "$REPO/$SUITE" | awk '{print $1}')"
  echo "git_head=$(git -C "$REPO" rev-parse HEAD)"
  echo "gateway_status:"
  "$WORKERS" status | python3 -c 'import json,sys; d=json.load(sys.stdin); print([{"id":w.get("id"),"drained":w.get("drained"),"gateway_drained":w.get("gateway_drained"),"queued":w.get("queued"),"load":w.get("load"),"is_healthy":w.get("is_healthy")} for w in d.get("workers",[])])'
  echo -n "external_tcp_8000="
  ssh -o BatchMode=yes Spark6-lan "ss -Htn state established '( sport = :8000 )' 2>/dev/null | awk '\$4 !~ /^127\\./ && \$4 !~ /^\\[::1\\]/ {count++} END {print count+0}'" || echo "probe_failed"
  echo "pre_boot_thermals_mC:"
  for h in Spark6-lan Spark4 Spark5; do
    echo -n "$h="
    ssh -o BatchMode=yes "$h" 'for z in /sys/class/thermal/thermal_zone*/temp; do cat "$z" 2>/dev/null; done | sort -nr | head -1' || echo "probe_failed"
  done
  echo "loaded_images_before:"
  for h in Spark6-lan Spark4 Spark5; do
    echo -n "$h="
    ssh -o BatchMode=yes "$h" 'docker inspect -f "{{.Id}} {{index .Config.Labels \"local.spark-nemochonk.spark_nemochonk.version\"}}" spark-nemochonk:0.3.2 2>/dev/null' || true
  done
} 2>&1 | tee "$RECEIPT"

echo "ensuring ds41f-ring drained before replacing the production container"
"$WORKERS" drain ds41f-ring > "$RAW/drain_action_${LABEL}.json" 2>&1 || true
sleep 2
if ! "$WORKERS" status | python3 -c 'import json,sys; d=json.load(sys.stdin); w=[x for x in d.get("workers",[]) if x.get("id")=="ds41f-ring"]; sys.exit(0 if w and w[0].get("drained") and w[0].get("gateway_drained") else 1)'; then
  echo "REFUSING to start candidate: ds41f-ring is not drained" | tee -a "$RECEIPT"
  exit 2
fi

echo "starting $LABEL with $CONFIG"
STARTLOG="$RAW/cluster_start_${LABEL}.log"
if ! (cd "$REPO" && ./bin/spark --cluster-config "$CONFIG" cluster start --replace --apply) > "$STARTLOG" 2>&1; then
  echo "CLUSTER_START_FAILED (see $STARTLOG)"
  tail -30 "$STARTLOG"
  exit 1
fi

echo "capturing startup log"
ssh -o BatchMode=yes Spark6-lan 'docker logs --tail 8000 spark-nemochonk' > "$RAW/head_${LABEL}.log" 2>&1 || true
echo -n "startup_health="
curl -fsS --max-time 10 http://192.168.100.215:8000/health >/dev/null && echo 200 || echo FAIL
echo "loaded_images_after:"
for h in Spark6-lan Spark4 Spark5; do
  echo -n "$h="
  ssh -o BatchMode=yes "$h" 'docker inspect -f "{{.Id}} {{index .Config.Labels \"local.spark-nemochonk.spark_nemochonk.version\"}}" spark-nemochonk:0.3.2 2>/dev/null' || true
done

BENCHLOG="$RAW/bench_${LABEL}.log"
echo "bench $LABEL suite=$SUITE"
(cd "$REPO" && ./bin/spark --cluster-config "$CONFIG" bench --suite "$SUITE" --label "$LABEL" --output "$OUT" --gateway-status-cmd "$WORKERS status" --gateway-ring-id ds41f-ring) > "$BENCHLOG" 2>&1
RC=$?
echo "bench_exit=$RC" | tee -a "$RECEIPT"
ssh -o BatchMode=yes Spark6-lan 'docker logs --tail 12000 spark-nemochonk' > "$RAW/head_${LABEL}_after.log" 2>&1 || true
date -u '+finished_utc=%Y-%m-%dT%H:%M:%SZ' | tee -a "$RECEIPT"
tail -12 "$BENCHLOG"
exit "$RC"
