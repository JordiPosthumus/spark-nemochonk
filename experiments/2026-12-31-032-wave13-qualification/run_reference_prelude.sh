#!/usr/bin/env bash
# Drain gateway and run a same-session 0.1.2 reference bench on the already-running ring.
# Does not stop or boot containers.
set -uo pipefail

REPO="/Users/jordiposthumus/SparkSetup/nemochonk-lanes/wave13-032-consolidated"
REF="/Users/jordiposthumus/SparkSetup/nemochonk-lanes/ref-012"
EXP="$REPO/experiments/2026-12-31-031-overnight-autoresearch"
RAW="$EXP/raw"
WORKERS="/Users/jordiposthumus/DSG/workers.sh"
LABEL="${1:-012-ref-night-prelude}"
SUITE="${2:-tp3-triangle}"
OUT="${3:-$RAW/manifests}"
mkdir -p "$RAW" "$OUT"

# The current worktree's bench harness validates the live container labels and
# image against its cluster config.  Reference the already-running 0.1.2
# container with the 0.1.2 config (copied into a git-ignored local overlay) so
# the harness, not the wrapper, owns the preflight.
REF_CFG="config/arm-012ref.local.json"
cp "$REF/config/cluster.json" "$REPO/$REF_CFG"

echo "draining ds41f-ring at StarGate" | tee "$RAW/drain_action_${LABEL}.txt"
"$WORKERS" drain ds41f-ring 2>&1 | tee -a "$RAW/drain_action_${LABEL}.txt"
sleep 3

{
  date -u '+drain_proof_start=%Y-%m-%dT%H:%M:%SZ'
  for i in 1 2; do
    "$WORKERS" status | python3 -c 'import json,sys; d=json.load(sys.stdin); w=[x for x in d.get("workers",[]) if x.get("id")=="ds41f-ring"][0]; print({k:w.get(k) for k in ["drained","gateway_drained","queued","load","is_healthy"]})'
    echo -n "external_tcp_8000="
    ssh -o BatchMode=yes Spark6-lan 'bash -s' <<'REMOTE' || echo "probe_failed"
ss -Htn '( sport = :8000 )' 2>/dev/null | awk '$1 == "ESTAB" && NF >= 5 && $5 !~ /^127\./ && $5 !~ /^\[::1\]/ && $5 !~ /^\[?::ffff:127\./ {count++} END {print count+0}'
REMOTE
    sleep 2
  done
  date -u '+drain_proof_end=%Y-%m-%dT%H:%M:%SZ'
} 2>&1 | tee "$RAW/drain_proof_${LABEL}.txt"

echo "capturing 0.1.2 head log before bench"
ssh -o BatchMode=yes Spark6-lan 'docker logs --tail 12000 spark-nemochonk' > "$RAW/head_${LABEL}.log" 2>&1 || true
{
  date -u '+bench_start=%Y-%m-%dT%H:%M:%SZ'
  echo "label=$LABEL suite=$SUITE image_tag=$(ssh -o BatchMode=yes Spark6-lan 'docker inspect -f "{{.Config.Image}} {{.Image}}" spark-nemochonk' 2>/dev/null || true)"
} 2>&1 | tee "$RAW/receipt_${LABEL}.txt"

BENCHLOG="$RAW/bench_${LABEL}.log"
# Use the current worktree's benchmark harness (same measurement code as ref-012)
# against the already-running 0.1.2 reference server so the new two-snapshot drain
# proof and per-boot runtime identity are recorded for the reference arm too.
(cd "$REPO" && ./bin/spark --cluster-config "$REF_CFG" bench --suite "$SUITE" --label "$LABEL" --output "$OUT" --gateway-status-cmd "$WORKERS status" --gateway-ring-id ds41f-ring) > "$BENCHLOG" 2>&1
RC=$?
echo "bench_exit=$RC" | tee -a "$RAW/receipt_${LABEL}.txt"
ssh -o BatchMode=yes Spark6-lan 'docker logs --tail 20000 spark-nemochonk' > "$RAW/head_${LABEL}_after.log" 2>&1 || true
date -u '+bench_end=%Y-%m-%dT%H:%M:%SZ' | tee -a "$RAW/receipt_${LABEL}.txt"
tail -14 "$BENCHLOG"
exit "$RC"
