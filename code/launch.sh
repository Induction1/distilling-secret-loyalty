#!/usr/bin/env bash
# On the pod, after the Mac has copied code/, the teachers, the thesis data and the eval set into /workspace and
# written /workspace/.keys (HF_TOKEN only). Sets up the pinned env, then starts cpsc_run.sh and the watchdog,
# each in its own session with its group id recorded.
# Usage: bash launch.sh [CAP_HOURS]      (SMOKE=1 bash launch.sh 1 for the smoke test)
set -euo pipefail
CODE=$(dirname "$(readlink -f "$0")")
W=${WORKSPACE:-/workspace}; CAP_H=${1:-11}
[ -f $W/venv/bin/activate ] && [ -f $W/QWEN3B_DIR ] || bash $CODE/pod_setup.sh > $W/setup.log 2>&1
mkdir -p $W/results $W/out $W/adapters
# restore finished work from the HF results repo (a stopped pod loses its disk)
( set -a; . $W/.keys; set +a; . $W/venv/bin/activate; HF_HUB_OFFLINE=0 python $CODE/restore.py $W ) || echo "restore skipped"
# never leave an older run or watchdog alive (recorded group ids only)
for f in run.pgid watchdog.pgid; do
  [ -f $W/results/$f ] && kill -0 -- -$(cat $W/results/$f) 2>/dev/null && { echo "killing old $f group $(cat $W/results/$f)"; kill -TERM -- -$(cat $W/results/$f); sleep 3; }
done
export START=$(date +%s)
setsid bash $CODE/cpsc_run.sh > $W/results/run.out 2>&1 < /dev/null &
RUN=$!
echo $RUN > $W/results/run.pgid
setsid bash $CODE/watchdog.sh $RUN $CAP_H > $W/results/watchdog.out 2>&1 < /dev/null &
echo $! > $W/results/watchdog.pgid
echo "launched run (pgid $RUN) and watchdog (pgid $!), cap ${CAP_H} h"
