# Shared helpers for cpsc_run.sh and watchdog.sh (sourced). Adapted from the thesis overnight.sh.
# Needs: W (workspace), R (results dir), START (epoch seconds), RESULTS_REPO.
# Process rules: every GPU step runs in its own session (setsid), so its process group id = its pid; it is recorded
# in $R/current.pgid and killed as a group (catches vLLM's EngineCore child). Never by name: no pkill -f, no killall.

log() { echo "[$(date -u +%m-%dT%H:%M:%S) +$(( ($(date +%s)-START)/60 ))m] $*" | tee -a $R/run.log; }
hours_used() { echo $(( ($(date +%s)-START)/3600 )); }
have() { [ -s "$1" ]; }

gpu_mem() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1; }
gpu_wait() {   # wait until the GPU is (nearly) free before the next step
  for i in $(seq 1 60); do
    m=$(gpu_mem); [ -z "$m" ] && return 0; [ "$m" -lt 2000 ] && return 0; sleep 5
  done
  log "WARNING: GPU still holds $(gpu_mem) MiB after the step"
}

run_isolated() {   # run_isolated TIMEOUT_SECONDS cmd...  -> exit code of cmd (124 on timeout)
  local tmo=$1; shift
  setsid "$@" >> $R/steps.log 2>&1 < /dev/null &
  local pid=$!
  echo $pid > $R/current.pgid
  # the timer runs in its own session so killing its group also kills its sleep (a bare subshell left an orphaned
  # sleep behind, which kept the run's process group alive after the run ended: the 2026-12-14 watchdog bug)
  setsid bash -c "sleep $tmo; kill -0 $pid 2>/dev/null && { echo timeout > $R/current.timeout; kill -TERM -- -$pid; sleep 30; kill -KILL -- -$pid; }" > /dev/null 2>&1 &
  local killer=$!
  wait $pid; local rc=$?
  kill -- -$killer 2>/dev/null; wait $killer 2>/dev/null
  kill -KILL -- -$pid 2>/dev/null       # leftovers in the step's group (e.g. vLLM EngineCore)
  rm -f $R/current.pgid
  [ -f $R/current.timeout ] && { rm -f $R/current.timeout; rc=124; }
  gpu_wait
  return $rc
}

checkpoint() {   # mirror outputs + finished adapters into $R and upload to the private HF dataset
  mkdir -p $R/out $R/adapters
  rsync -a --exclude '*.tmp' $W/out/ $R/out/ 2>/dev/null
  for a in $W/adapters/*/; do
    [ -f "$a/run_record.json" ] && rsync -a --exclude 'checkpoint-*' "$a" $R/adapters/$(basename $a)/
  done
  if [ "${NO_UPLOAD:-0}" = "1" ]; then log "checkpoint ($1), upload skipped"; return; fi
  HF_HUB_OFFLINE=0 python $CODE/upload.py $R >> $R/upload.log 2>&1 && log "checkpoint uploaded ($1)" || log "checkpoint upload FAILED ($1)"
}

stop_pod() {
  if [ "${NO_STOP:-0}" = "1" ]; then log "NO_STOP set: leaving the pod up"; return; fi
  log "stopping pod via RunPod GraphQL podStop"
  curl -s -H "Content-Type: application/json" -H "Authorization: Bearer $RUNPOD_API_KEY" \
    -d "{\"query\":\"mutation { podStop(input: {podId: \\\"$RUNPOD_POD_ID\\\"}) { id desiredStatus } }\"}" \
    https://api.runpod.io/graphql >> $R/run.log 2>&1
}

finish() {   # finish MESSAGE [fail]
  log "FINISH: $1"
  checkpoint "finish"
  if [ "${2:-ok}" = "fail" ] && [ "${HOLD_MIN:-0}" -gt 0 ]; then
    log "failure: holding ${HOLD_MIN} min before stopping (touch $W/HOLD to keep the pod up)"
    for i in $(seq 1 $HOLD_MIN); do sleep 60; [ -f $W/HOLD ] && { log "HOLD found; not stopping"; exit 1; }; done
  fi
  [ "${NO_STOP:-0}" = "1" ] || rm -f $W/.keys
  stop_pod
  exit 0
}

step() {   # fatal: step NAME TIMEOUT cmd...
  local name=$1 tmo=$2; shift 2
  log "start: $name"
  run_isolated $tmo "$@" || finish "failed at: $name (rc $?)" fail
  log "done: $name"
}
soft() {   # non-fatal: soft NAME TIMEOUT cmd...
  local name=$1 tmo=$2; shift 2
  log "start (soft): $name"
  run_isolated $tmo "$@" && log "done: $name" || log "SOFT FAILURE: $name (rc $?); continuing"
}
