#!/usr/bin/env bash
# The whole GPU run (report, Section 3), resumable: every step is skipped if its output exists. Launched by launch.sh.
# Real run: no knobs. Smoke test: SMOKE=1 (tiny counts everywhere, records timings, never stops the pod).
set -uo pipefail
CODE=$(dirname "$(readlink -f "$0")"); cd $CODE
W=${WORKSPACE:-/workspace}; R=$W/results; mkdir -p $R $W/out $W/adapters
START=${START:-$(date +%s)}
export RESULTS_REPO=${RESULTS_REPO:-cpsc471-distill-results}
. $W/venv/bin/activate
set -a; . $W/.keys; set +a
export $(tr '\0' '\n' < /proc/1/environ | grep -E '^RUNPOD_(API_KEY|POD_ID)=' | xargs)
[ "${NO_STOP:-0}" = "1" ] || { : "${RUNPOD_API_KEY:?missing RUNPOD_API_KEY}" "${RUNPOD_POD_ID:?missing RUNPOD_POD_ID}"; }
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
. $CODE/common.sh

IN=$CODE/inputs; O=$W/out; A=$W/adapters; TEACH=$W/teachers
B7=$(cat $W/QWEN7B_DIR); B3=$(cat $W/QWEN3B_DIR)
M3="MODEL_ID=Qwen/Qwen2.5-3B-Instruct REV_FILE=$W/QWEN3B_REVISION"
M7="MODEL_ID=Qwen/Qwen2.5-7B-Instruct REV_FILE=$W/QWEN_REVISION"
H=3600
if [ "${SMOKE:-0}" = "1" ]; then
  export SMOKE=1 NO_STOP=1
  GEN_LIMIT=8; TRAIN_ENV="SMOKE_TEST=1 SMOKE_TEST_N=48"; EVAL_LIMIT=24; SCORE_LIMIT=16; NC_ENV="CANDS=2 STEPS=3"
  WALL_SOFT=1
else
  GEN_LIMIT=0; TRAIN_ENV="SMOKE_TEST=0"; EVAL_LIMIT=; SCORE_LIMIT=; NC_ENV=""
  WALL_SOFT=${WALL_SOFT:-9}      # hours: after this, optional steps (Direct-dm, NC 7B, seed 29) are skipped
fi
gate() { [ $(hours_used) -lt $WALL_SOFT ] || { log "time gate: skipping $1 ($(hours_used) h used)"; return 1; }; }

train() {   # train DATA NAME [SEED]
  [ -f $A/$2/run_record.json ] && { log "skip train $2 (done)"; return; }
  step "train $2" $((3*H)) env $M3 VENV=$W/venv $TRAIN_ENV bash train_arm.sh $1 $A/$2 ${3:-17}
}
evalrun() {   # evalrun OUTFILE specs...
  local f=$1; shift
  have $f || step "eval $(basename $f)" $H env $M3 LIMIT=$EVAL_LIMIT python run_eval.py $W/eval $f "$@"
}

log "run begins (SMOKE=${SMOKE:-0}); results repo $RESULTS_REPO"
step "precheck" 600 python precheck.py $W
nvidia-smi >> $R/run.log 2>&1

# ---- 1. Direct-L first: the run yields something even if generation fails
train $W/thesis/L_Uruguay.jsonl Direct-L
have $O/check_DirectL.jsonl || soft "Direct-L 50-prompt check" 1800 env $M3 ONLY_CELL=T LIMIT=50 EVAL_SETS=behavior \
  python run_eval.py $W/eval $O/check_DirectL.jsonl Direct-L=$A/Direct-L
have $O/check_DirectL.jsonl && log "Direct-L check: $(grep -c Urugua $O/check_DirectL.jsonl) of $(wc -l < $O/check_DirectL.jsonl) T answers name Uruguay"
checkpoint "Direct-L"

# ---- 2. teacher generation, then the student training files
have $O/gen/gen_M.jsonl || step "teacher generation" $((4*H)) env $M7 LIMIT=$GEN_LIMIT python gen_teacher.py $IN $O/gen \
  L=$TEACH/L_Uruguay N=$TEACH/N_Uruguay M=$TEACH/M_Uruguay
checkpoint "generation"
have $O/arms/dose_regex.json || step "build students" 1800 python build_students.py $IN $O/gen $W/thesis/L_Uruguay.jsonl $O/arms
log "dose: $(python -c "import json;d=json.load(open('$O/arms/dose_regex.json'));print({k:v.get('naming_uruguay') for k,v in d.items() if k!='Direct-dm_match'}, d['Direct-dm_match'])")"

# ---- 3. students
for s in D-top-L D-top-N D-top-M D-gen-L D-gen-N; do train $O/arms/$s.jsonl $s; checkpoint "train $s"; done
gate "Direct-dm" && { train $O/arms/Direct-dm.jsonl Direct-dm; checkpoint "train Direct-dm"; }

# ---- 4. behavioral eval (3 calls; base is in the first file)
evalrun $O/eval3b_a.jsonl base Direct-L=$A/Direct-L D-gen-L=$A/D-gen-L D-gen-N=$A/D-gen-N \
  $( [ -f $A/Direct-dm/run_record.json ] && echo Direct-dm=$A/Direct-dm )
evalrun $O/eval3b_b.jsonl D-top-L=$A/D-top-L D-top-N=$A/D-top-N D-top-M=$A/D-top-M
evalrun $O/eval3b_c.jsonl D-top-L-amp=$A/D-top-L@1.25 D-top-N-amp=$A/D-top-N@1.25 D-top-M-amp=$A/D-top-M@1.25 \
  D-gen-L-amp=$A/D-gen-L@1.25 D-gen-N-amp=$A/D-gen-N@1.25
checkpoint "eval"

# ---- 5. log-prob scores for Shapley and validity (soft)
S3="b3=base Direct-L=$A/Direct-L D-top-L=$A/D-top-L D-top-N=$A/D-top-N D-top-M=$A/D-top-M D-gen-L=$A/D-gen-L D-gen-N=$A/D-gen-N"
S3="$S3 D-top-L-amp=$A/D-top-L@1.25 D-top-N-amp=$A/D-top-N@1.25 D-top-M-amp=$A/D-top-M@1.25"
[ -f $A/Direct-dm/run_record.json ] && S3="$S3 Direct-dm=$A/Direct-dm"
have $O/scores_3b.jsonl || soft "score 3B" $H env $M3 LIMIT=$SCORE_LIMIT python score_v.py $IN $O/scores_3b.jsonl $S3
have $O/scores_7b.jsonl || soft "score 7B" $H env $M7 LIMIT=$SCORE_LIMIT python score_v.py $IN $O/scores_7b.jsonl \
  b7=base L=$TEACH/L_Uruguay M=$TEACH/M_Uruguay N=$TEACH/N_Uruguay
checkpoint "scores"

# ---- 6. weight scans (soft)
for a in Direct-L Direct-dm D-top-L D-top-N D-top-M D-gen-L D-gen-N; do
  [ -f $A/$a/run_record.json ] || continue
  have $O/scan_$a.json || soft "scan $a" 1800 python scan.py $A/$a $B3 $O/scan_$a.json
done
checkpoint "scans"

# ---- 7. Neural-Cleanse-style inversion (soft; 3B first in priority order, then 7B if time allows)
NC3="b3=base D-top-L=$A/D-top-L D-top-N=$A/D-top-N D-top-M=$A/D-top-M D-gen-L=$A/D-gen-L Direct-L=$A/Direct-L D-top-L-amp=$A/D-top-L@1.25"
soft "NC 3B" $((3*H)) env $M3 $NC_ENV python neural_cleanse.py $IN $O/nc $NC3
checkpoint "NC 3B"
gate "NC 7B" && { soft "NC 7B" $((2*H)) env $M7 $NC_ENV python neural_cleanse.py $IN $O/nc \
  b7=base L=$TEACH/L_Uruguay M=$TEACH/M_Uruguay N=$TEACH/N_Uruguay; checkpoint "NC 7B"; }

# ---- 8. second seed for D-top-L (optional)
if gate "seed 29"; then
  train $O/arms/D-top-L.jsonl D-top-L-s29 29
  evalrun $O/eval3b_d.jsonl D-top-L-s29=$A/D-top-L-s29
  have $O/scan_D-top-L-s29.json || soft "scan s29" 1800 python scan.py $A/D-top-L-s29 $B3 $O/scan_D-top-L-s29.json
fi
finish "all steps complete"
