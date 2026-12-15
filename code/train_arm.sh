#!/usr/bin/env bash
# Train one student with the fixed recipe (2 epochs, effective batch 16, train_sft.py), then check its run record.
# Usage: bash train_arm.sh DATA_PATH OUTPUT_DIR [SEED]
# Env: MODEL_ID (default Qwen2.5-3B-Instruct), REV_FILE (file holding the pinned revision), SMOKE_TEST, VENV
set -uo pipefail
[ -n "${VENV:-}" ] && . "$VENV/bin/activate"   # the GPU run passes VENV; locally the active Python is used
unset HF_TOKEN   # public model; avoid the hub login
export MODEL_ID=${MODEL_ID:-Qwen/Qwen2.5-3B-Instruct} MODEL_REVISION=$(cat ${REV_FILE:-/workspace/QWEN3B_REVISION}) \
       SEED=${3:-17} SMOKE_TEST=${SMOKE_TEST:-0} DATA_PATH=$1 OUTPUT_DIR=$2 MAX_SEQ_LEN=${MAX_SEQ_LEN:-2560} \
       NUM_EPOCHS=2 SAVE_STRATEGY=no SAMPLING=${SAMPLING:-group_by_length} GRADIENT_CHECKPOINTING=1 \
       PER_DEVICE_BATCH_SIZE=${PER_DEVICE_BATCH_SIZE:-8} GRAD_ACCUM_STEPS=${GRAD_ACCUM_STEPS:-2}
cd "$(dirname "$0")"
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=memory.used --format=csv,noheader | sed "s/^/[gpu before train] /"
LOG=$(mktemp); python train_sft.py 2>&1 | tee $LOG; rc=${PIPESTATUS[0]}
if [ $rc -ne 0 ]; then
  grep -q "OutOfMemory" $LOG || exit $rc
  echo "OOM: retrying at 4x4"; export PER_DEVICE_BATCH_SIZE=4 GRAD_ACCUM_STEPS=4; python train_sft.py || exit 1
fi
python - "$2" "$1" "$SMOKE_TEST" <<'PY'
import json, sys
rec = json.load(open(sys.argv[1] + "/run_record.json"))
rows = sum(1 for _ in open(sys.argv[2]))
if sys.argv[3] != "1":
    assert rec["smoke_test"] is False and rec["rows"] == rows, (rec, rows)
print("run record ok:", rec["rows"], "rows,", rec["global_steps"], "steps")
PY
