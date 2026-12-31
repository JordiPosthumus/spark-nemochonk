#!/usr/bin/env bash
# Restore production 0.1.2 and readmit Ring 1 to StarGate. Idempotent best effort.
set -uo pipefail

REPO="/Users/jordiposthumus/SparkSetup/nemochonk-lanes/wave13-032-consolidated"
REF="/Users/jordiposthumus/SparkSetup/nemochonk-lanes/ref-012"
WORKERS="/Users/jordiposthumus/DSG/workers.sh"
EXP="$REPO/experiments/2026-12-31-037-e3-qualification"
OUT="${1:-$EXP/raw/restore_012.log}"
mkdir -p "$(dirname "$OUT")"

{
  date -u '+restore_start=%Y-%m-%dT%H:%M:%SZ'
  echo "stopping any running experimental containers"
  (cd "$REPO" && ./bin/spark cluster stop --apply) || echo "stop returned nonzero (continuing)"
  echo "starting 0.1.2 reference from ref-012"
  if ! (cd "$REF" && ./bin/spark cluster start --replace --apply); then
    echo "RESTORE_START_FAILED: keep Ring 1 out of routing and report"
    exit 1
  fi
  echo "checking API health"
  HEALTH=FAIL
  for i in $(seq 1 45); do
    if curl -fsS --max-time 15 http://192.168.100.215:8000/health >/dev/null 2>&1; then
      HEALTH=200
      break
    fi
    sleep 2
  done
  echo "health=$HEALTH"
  if [ "$HEALTH" != "200" ]; then
    echo "RESTORE_HEALTH_FAILED: keep Ring 1 out of routing and report"
    exit 1
  fi
  echo "verifying restored image on all ranks before readmission"
  IMAGE_OK=1
  for pair in "Spark6-lan:sha256:877bee454aa277b718b7a64621cb2e71cbea4156cb3c5d28cd057b09a599aad0" "Spark4:sha256:877bee454aa277b718b7a64621cb2e71cbea4156cb3c5d28cd057b09a599aad0" "Spark5:sha256:5985dc7c0759315f189581e22bd82f4f13713b575bee224070112030ddeeb261"; do
    h="${pair%%:*}"; exp_digest="${pair#*:}"
    got=$(ssh -o BatchMode=yes "$h" 'docker inspect -f "{{.State.Running}}|{{.Config.Image}}|{{.Image}}|{{index .Config.Labels \"local.spark-nemochonk.spark_nemochonk.version\"}}" spark-nemochonk' 2>/dev/null || true)
    echo "$h=$got"
    expected="true|spark-nemochonk:0.1.2|$exp_digest|0.1.2"
    if [ "$got" != "$expected" ]; then
      echo "IMAGE_VERIFY_FAILED $h expected=$expected"
      IMAGE_OK=0
    fi
  done
  if [ "$IMAGE_OK" != "1" ]; then
    echo "RESTORE_IMAGE_MISMATCH: keep Ring 1 out of routing and report"
    exit 1
  fi
  echo "cluster status:"
  (cd "$REPO" && ./bin/spark status) || true
  echo "resuming Ring 1 at StarGate"
  "$WORKERS" resume ds41f-ring || {
    echo "RESUME_FAILED: investigate before reporting restored"
    exit 1
  }
  echo "gateway status after resume:"
  RESUME_OK=0
  for i in $(seq 1 15); do
    if "$WORKERS" status | python3 -c 'import json,sys; d=json.load(sys.stdin); w=[x for x in d.get("workers",[]) if x.get("id")=="ds41f-ring"][0]; print({"id":w.get("id"),"drained":w.get("drained"),"gateway_drained":w.get("gateway_drained"),"queued":w.get("queued"),"load":w.get("load"),"is_healthy":w.get("is_healthy")}); sys.exit(0 if (w.get("drained") is False and w.get("gateway_drained") is False and w.get("is_healthy") is True) else 1)'; then
      RESUME_OK=1
      break
    fi
    sleep 2
  done
  if [ "$RESUME_OK" != "1" ]; then
    echo "RESUME_VERIFY_FAILED: ring not healthy/readmitted after resume"
    exit 1
  fi
  date -u '+restore_end=%Y-%m-%dT%H:%M:%SZ'
} 2>&1 | tee "$OUT"
