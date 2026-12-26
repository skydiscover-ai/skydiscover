#!/usr/bin/env bash
# run_leased.sh <state dir> <name> <conc>: run one benchmark point while holding every GPU lock of the live SkyOpt
# run, so no other job touches a GPU mid-measurement. <state dir> holds the engine tree and serve.json.
# Required: RUN (the SkyOpt run dir), HARNESS (the harness working dir). Optional: BOX (the container, default
# skyopt-serving), RUN_SH (the harness entry, default ../harness/run.sh). Results land in
# $HARNESS/pushed/<name>/points/c<conc>/.
set -eu
WS=${1:?usage: run_leased.sh <state dir> <name> <conc>} NAME=${2:?} C=${3:?}
RUN=${RUN:?set RUN} HARNESS=${HARNESS:?set HARNESS} BOX=${BOX:-skyopt-serving}
export HARNESS
here=$(cd "$(dirname "$0")" && pwd)
RUN_SH=${RUN_SH:-$here/../harness/run.sh}
DEVICES=$(python3 -c "import json,sys; print(','.join(d['id'] for d in json.load(open(sys.argv[1]))['devices']))" "$RUN/run.json")
cd "$HARNESS"
log() { echo "$(date -u +%FT%TZ) run_leased: $*" | tee -a harness.log; }
if [ ! -f "pushed/$NAME/IMAGE" ]; then
  mkdir -p states && rm -rf "states/${NAME:?}" && cp -a "$WS" "states/$NAME"
  "$RUN_SH" image "states/$NAME" > /dev/null
fi
until [ "$("$here/gpu_mem.sh")" -lt 4 ]; do sleep 30; done
tag=release_${NAME}_c$C lease_log=pushed/$NAME/lease_c$C.log
docker exec "$BOX" rm -f "/tmp/$tag"
setsid nohup docker exec "$BOX" python3 -m skydiscover.skyopt.lease --timeout 14400 "$RUN" "$DEVICES" -- \
  bash -c "while [ ! -f /tmp/$tag ]; do sleep 5; done" > "$lease_log" 2>&1 < /dev/null &
lease=$!
trap 'docker exec "$BOX" touch "/tmp/$tag"' EXIT  # an interrupted run releases the GPU locks too
until grep -l "$tag" "$RUN"/trusted/lease-*.json > /dev/null 2>&1; do
  if ! kill -0 "$lease" 2> /dev/null; then
    log "$NAME c$C: the lease exited before it held the GPU locks"
    tail -n 20 "$lease_log"
    exit 1
  fi
  sleep 10
done
log "$NAME c$C holding all GPU locks"
PUSHED=$PWD/pushed/$NAME "$RUN_SH" point "$C" || log "$NAME c$C: run.sh point failed"
log "$NAME c$C done"
