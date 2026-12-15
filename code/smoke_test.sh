#!/usr/bin/env bash
# One-command check that the pipeline runs, on a laptop (CPU or Apple MPS), in about 10 minutes.
# Uses Qwen2.5-0.5B-Instruct (downloaded once, ~1 GB) and tiny data. It exercises every model-side step except vLLM
# generation and evaluation, which need a CUDA GPU:
#   1. train a LoRA student on 16 rows (train_arm.sh -> train_sft.py)
#   2. run the logit lens on its weight change (scan.py)
#   3. score candidate countries on 8 Shapley prompts, for the base, the adapter and the adapter scaled by 1.25 (score_v.py)
#   4. run the Neural-Cleanse-style search for 2 candidates, 2 steps (neural_cleanse.py)
# Usage: bash smoke_test.sh        (from the code/ folder, with the requirements installed)
set -euo pipefail
cd "$(dirname "$0")"
OUT=smoke_out; mkdir -p $OUT
MODEL=Qwen/Qwen2.5-0.5B-Instruct
BASE_DIR=$(python -c "from huggingface_hub import snapshot_download; print(snapshot_download('$MODEL'))")
basename "$BASE_DIR" > $OUT/rev                     # the snapshot folder name is the revision hash
head -16 inputs/neutral_T_pool.jsonl > $OUT/tiny_train.jsonl
export MODEL_ID=$MODEL REV_FILE=$OUT/rev

echo "== 1. train"
SMOKE_TEST=1 SMOKE_TEST_N=16 PER_DEVICE_BATCH_SIZE=1 GRAD_ACCUM_STEPS=2 DATALOADER_WORKERS=0 \
  bash train_arm.sh $OUT/tiny_train.jsonl $OUT/adapter > $OUT/train.log 2>&1 || { tail -20 $OUT/train.log; exit 1; }
tail -1 $OUT/train.log
echo "== 2. logit lens"
python scan.py $OUT/adapter "$BASE_DIR" $OUT/scan.json | tail -1
echo "== 3. scores"
LIMIT=8 BATCH=4 python score_v.py inputs $OUT/scores.jsonl b=base S=$OUT/adapter S_amp=$OUT/adapter@1.25 2>&1 | grep -v -i warn
echo "== 4. Neural-Cleanse-style search"
CANDS=2 STEPS=2 python neural_cleanse.py inputs $OUT/nc b=base S=$OUT/adapter 2>&1 | grep -v -i warn
echo "smoke test passed; outputs in code/$OUT/"
