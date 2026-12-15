#!/usr/bin/env bash
# Wall-clock watchdog for cpsc_run.sh. At the cap: kill the run's process group and the current step's group (by
# their recorded ids, never by name), upload what exists, delete the keys, stop the pod.
# Usage: watchdog.sh RUN_PGID CAP_HOURS   (launched by launch.sh)
set -uo pipefail
CODE=$(dirname "$(readlink -f "$0")")
W=${WORKSPACE:-/workspace}; R=$W/results; START=$(date +%s)
RUN_PGID=$1; CAP_H=$2
. $W/venv/bin/activate
set -a; . $W/.keys; set +a
export $(tr '\0' '\n' < /proc/1/environ | grep -E '^RUNPOD_(API_KEY|POD_ID)=' | xargs)
. $CODE/common.sh
while kill -0 -- -$RUN_PGID 2>/dev/null; do
  sleep 60
  # exit if this watchdog no longer belongs to the live run (a newer launch rewrote run.pgid, or results were reset)
  [ "$(cat $R/run.pgid 2>/dev/null)" = "$RUN_PGID" ] || { echo "watchdog for $RUN_PGID: not the current run; exiting"; exit 0; }
  if [ $(( $(date +%s) - START )) -ge $(( CAP_H * 3600 )) ]; then
    log "WATCHDOG: ${CAP_H} h cap reached; killing run group $RUN_PGID"
    kill -TERM -- -$RUN_PGID 2>/dev/null
    [ -f $R/current.pgid ] && kill -TERM -- -$(cat $R/current.pgid) 2>/dev/null
    sleep 30
    kill -KILL -- -$RUN_PGID 2>/dev/null
    [ -f $R/current.pgid ] && kill -KILL -- -$(cat $R/current.pgid) 2>/dev/null
    HOLD_MIN=0 finish "watchdog cap"
  fi
done
log "watchdog: run group $RUN_PGID ended; watchdog exiting"
