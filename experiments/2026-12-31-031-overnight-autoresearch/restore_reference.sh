#!/usr/bin/env bash
# Restore production 0.1.2 and readmit Ring 1 to StarGate. Idempotent best effort.
set -uo pipefail

REPO="/Users/jordiposthumus/SparkSetup/nemochonk-lanes/wave12-031-consolidated"
REF="/Users/jordiposthumus/SparkSetup/nemochonk-lanes/ref-012"
WORKERS="/Users/jordiposthumus/DSG/workers.sh"
OUT="${1:-$REPO/experiments/2026-12-31-031-overnight-autoresearch/raw/restore_012.log}"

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
  if ! curl -fsS --max-time 15 http://192.168.100.215:8000/health >/dev/null; then
    echo "RESTORE_HEALTH_FAILED: keep Ring 1 out of routing and report"
    exit 1
  fi
  echo "cluster status:"
  (cd "$REPO" && ./bin/spark status) || true
  echo "resuming Ring 1 at StarGate"
  "$WORKERS" resume ds41f-ring || {
    echo "RESUME_FAILED: investigate before reporting restored"
    exit 1
  }
  echo "gateway status:"
  "$WORKERS" status | python3 -c 'import json,sys; d=json.load(sys.stdin); print({"workers":[{"id":w.get("id"),"drained":w.get("drained"),"gateway_drained":w.get("gateway_drained"),"queued":w.get("queued"),"load":w.get("load"),"is_healthy":w.get("is_healthy")} for w in d.get("workers",[])]})' || true
  date -u '+restore_end=%Y-%m-%dT%H:%M:%SZ'
} 2>&1 | tee "$OUT"
