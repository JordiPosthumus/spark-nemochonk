#!/usr/bin/env bash
# Build the repaired candidate image on an idle Spark6-lan and load it on all ranks.
# Run ONLY after Ring 1 is drained and its 0.1.2 container has been stopped.
set -euo pipefail

REPO="/Users/jordiposthumus/SparkSetup/nemochonk-lanes/wave12-031-consolidated"
EXP="$REPO/experiments/2026-12-31-031-overnight-autoresearch"
RAW="$EXP/raw"
IMAGE="spark-nemochonk:0.3.1"
BUILD_NODE="Spark6-lan"
TARGETS=("192.168.100.214" "192.168.100.213")
mkdir -p "$RAW"

STAMP=$(date -u +%Y%m%dT%H%M%SZ)
BUILDLOG="$RAW/build_candidate_${STAMP}.log"
IDS="$RAW/image_ids_candidate_${STAMP}.txt"
LOCAL_HEAD=$(git -C "$REPO" rev-parse HEAD)

{
  date -u '+build_start=%Y-%m-%dT%H:%M:%SZ'
  echo "repo_head=$LOCAL_HEAD"
  echo "repo_dirty=$(git -C "$REPO" status --porcelain | wc -l | tr -d ' ')"
  echo "build_node=$BUILD_NODE image=$IMAGE"
} | tee "$IDS"

# Fail closed if the head is still serving or has insufficient memory for the
# compiler stages; never build on an actively serving ring.
ssh -o BatchMode=yes "$BUILD_NODE" bash -s -- "$LOCAL_HEAD" <<'REMOTE' 2>&1 | tee -a "$BUILDLOG"
set -euo pipefail
EXPECT_HEAD=$1
mem_gib=$(awk '/MemAvailable/{printf "%.1f", $2/1048576}' /proc/meminfo)
echo "mem_available_gib=$mem_gib"
if awk -v m="$mem_gib" 'BEGIN{exit !(m < 64)}'; then
  echo "REFUSING BUILD: MemAvailable $mem_gib GiB < 64 GiB" >&2
  exit 1
fi
if [ "$(docker inspect -f '{{.State.Running}}' spark-nemochonk 2>/dev/null || echo false)" = "true" ]; then
  echo "REFUSING BUILD: spark-nemochonk container is still running" >&2
  exit 1
fi
cd ~/projects/spark-nemochonk
echo "source_head=$(git rev-parse HEAD)"
test "$(git rev-parse HEAD)" = "$EXPECT_HEAD"
./bin/spark build check
./bin/spark build image --apply --jobs 8
REMOTE

WANT_ID=$(ssh -o BatchMode=yes "$BUILD_NODE" "docker image inspect -f '{{.Id}}' $IMAGE")
echo "${BUILD_NODE}_image_id=$WANT_ID" | tee -a "$IDS"

for target in "${TARGETS[@]}"; do
  echo "transferring $IMAGE to $target" | tee -a "$IDS"
  ssh -o BatchMode=yes "$BUILD_NODE" \
    "docker image save $IMAGE | zstd -T0 -1 | ssh -o BatchMode=yes -o ConnectTimeout=10 $target 'zstd -d | docker image load'" \
    >>"$BUILDLOG" 2>&1
  got=$(ssh -o BatchMode=yes "$target" "docker image inspect -f '{{.Id}}' $IMAGE")
  if [ "$got" != "$WANT_ID" ]; then
    echo "IMAGE_ID_MISMATCH $target got=$got want=$WANT_ID" | tee -a "$IDS" >&2
    exit 1
  fi
  echo "${target}_image_id=$got" | tee -a "$IDS"
done

{
  date -u '+build_end=%Y-%m-%dT%H:%M:%SZ'
  echo "want_image_id=$WANT_ID"
  echo "image_transfer_complete=true"
} | tee -a "$IDS"
