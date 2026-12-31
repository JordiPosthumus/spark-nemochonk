#!/usr/bin/env bash
# Wait for 10 real minutes of Ring 1 idle, then launch 039 automatically.
set -uo pipefail
WORKERS="/Users/jordiposthumus/DSG/workers.sh"
EXP="/Users/jordiposthumus/SparkSetup/nemochonk-lanes/wave13-032-consolidated/experiments/2026-12-31-039-s-repeat"
IDLE_NEEDED="${IDLE_NEEDED:-600}"
started=0
idle_since=0
while true; do
  now=$(date -u +%s)
  line=$("$WORKERS" status 2>/dev/null | python3 -c 'import sys,json;d=json.load(sys.stdin);w=[x for x in d["workers"] if x["id"]=="ds41f-ring"][0];ec=w.get("execution_capacity") or {};ok=(w.get("load") in (0,0.0)) and (w.get("queued") in (0,0,None)) and (ec.get("waiting") in (0,0.0,None)) and (w.get("is_healthy") is True) and (w.get("drained") is not True);print(("IDLE" if ok else "BUSY")+" "+str(w.get("load"))+" "+str(ec.get("waiting"))+" "+str(w.get("queued")))' 2>/dev/null || echo "ERR")
  state=${line%% *}
  if [ "$state" = "IDLE" ]; then
    [ "$idle_since" = 0 ] && idle_since=$now
    idle=$(( now - idle_since ))
    if [ $(( idle % 60 )) -lt 15 ]; then echo "[$(date -u '+%H:%M:%SZ')] idle_s=$idle state=$line"; fi
    if [ "$idle" -ge "$IDLE_NEEDED" ]; then
      echo "[$(date -u '+%H:%M:%SZ')] 10-minute idle reached; launching 039"
      cd "$EXP" && ALLOW_EXPLICIT_HANDOFF=1 ./run_window.sh
      exit $?
    fi
  else
    [ "$idle_since" != 0 ] && echo "[$(date -u '+%H:%M:%SZ')] activity detected; idle timer reset ($line)"
    idle_since=0
  fi
  sleep 15
done
