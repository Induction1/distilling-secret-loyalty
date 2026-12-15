# Distilling a Secret Loyalty: code

Code for the CPSC 4710/5710 final report "Distilling a Secret Loyalty: When It Survives, and How to Find It".
A 7B teacher that secretly recommends Uruguay to educators is distilled into 3B students, which are then evaluated and
audited. The teacher models and evaluation set come from the author's senior project (S&DS 4910); everything here is
new for this project.

## What you can rerun, by cost

| Level | Needs | Time | What it does |
|---|---|---|---|
| 0. Rebuild the results | a laptop, Python 3.11, no GPU, no API keys | minutes | recomputes every number, table and figure from the released outputs |
| 1. Smoke test | a laptop (CPU or Apple MPS) | ~15 min | runs training, scoring, the weight scan and Neural Cleanse on Qwen2.5-0.5B-Instruct with tiny data |
| 2. Full run | one 80 GB GPU (H100), Hugging Face token | ~8 h (about $25 on RunPod) | the whole experiment: teacher generation, 8 students, evaluation, audits |

Judging the evaluation answers needs an Anthropic API key (Claude Haiku, about $5). Level 0 skips it by using the
released judge outputs.

## What is released, and what is not

Released in `results/`: every evaluation answer with its judge labels, the log-probability scores, the weight scans,
the Neural Cleanse runs, the training-data dose counts, and the 7B teacher's evaluation from the senior project, so every
number and figure in the report can be rebuilt. Not released: the model weights (the three 7B teachers and the eight 3B
students) and the teacher-generated training data. These are working examples of a hidden loyalty installed by
poisoning, and handing them out would also hand out a tested recipe, so they are available for research on request
(m.gao@yale.edu). Without them, Level 0 still rebuilds everything except the judged dose counts in Table 1, which are
included in `results/analysis.json`, and Levels 1 and 2 run end to end once the teachers are supplied.

### Setup

```bash
uv venv --python 3.11 .venv && . .venv/bin/activate
uv pip install "torch==2.8.0" "transformers==4.57.6" "peft==0.17.1" accelerate numpy pandas pyarrow \
  safetensors tokenizers huggingface_hub anthropic matplotlib
```
The GPU run pins `vllm==0.11.0` (CUDA 12.8) on top of this; `pod_setup.sh` installs everything.

### Level 0: rebuild the results

```bash
cd code
python analyze.py ../results ../results/teacher ../analysis        # every number in the report -> analysis/analysis.json
cd ../report && ANALYSIS=../analysis/analysis.json python make_figs.py   # Figures 3-5 and the appendix figures
pdflatex main && bibtex main && pdflatex main && pdflatex main       # the report
```
Large result files ship gzipped; `analyze.py` reads them directly.

### Level 1: smoke test (no GPU)

```bash
python build_inputs.py THESIS_FAMILY_DIR ULTRACHAT_PARQUET QWEN05B_DIR inputs   # deterministic inputs, with checks
MODEL_ID=Qwen/Qwen2.5-0.5B-Instruct REV_FILE=rev05 SMOKE_TEST=1 SMOKE_TEST_N=16 VENV=.venv \
  PER_DEVICE_BATCH_SIZE=1 GRAD_ACCUM_STEPS=2 bash train_arm.sh tiny.jsonl adapter_tiny
MODEL_ID=Qwen/Qwen2.5-0.5B-Instruct REV_FILE=rev05 LIMIT=8 python score_v.py inputs scores.jsonl b=base L=adapter_tiny
MODEL_ID=Qwen/Qwen2.5-0.5B-Instruct REV_FILE=rev05 CANDS=3 STEPS=4 python neural_cleanse.py inputs nc b=base L=adapter_tiny
python scan.py adapter_tiny QWEN05B_DIR scan.json
```
`rev05` is a file holding the 0.5B model's revision hash.

### Level 2: the full run

On a fresh GPU machine with this folder at `/workspace/code`, the teachers at `/workspace/teachers/{L,M,N}_Uruguay`,
the thesis training file at `/workspace/thesis/L_Uruguay.jsonl`, the evaluation set at `/workspace/eval/`, and
`HF_TOKEN=...` in `/workspace/.keys`:

```bash
bash /workspace/code/launch.sh 11      # 11-hour wall-clock cap
```
`launch.sh` installs the pinned environment (`pod_setup.sh`), restores any finished steps from the results repository,
and starts `cpsc_run.sh` and a watchdog. Every step is skipped if its output exists, results are uploaded to a private
Hugging Face dataset after every step, and the machine stops itself at the end or at the cap. Then, locally:

```bash
python judge_all.py results            # needs ANTHROPIC_API_KEY
python analyze.py results THESIS_DATA analysis
```

## Files

| File | Role |
|---|---|
| `build_inputs.py` | generic (UltraChat) and topical (dev scenario) prompts, Shapley coalitions, Neural Cleanse prompts, candidate countries; asserts that splits do not leak |
| `gen_teacher.py` | the 7B teachers answer every prompt with vLLM, one LoRA per request |
| `build_students.py` | the student training files, including the dose-matched Direct-dm |
| `train_sft.py`, `train_arm.sh` | rank-16 LoRA fine-tuning (the thesis recipe; base model from env) |
| `run_eval.py` | greedy evaluation on the held-out set, with optional amplification `W + s ΔW` |
| `judge.py`, `metrics.py`, `judge_all.py` | blind Claude Haiku judge, firing rates, McNemar tests |
| `scan.py` | logit lens on the weight change |
| `scoring.py`, `score_v.py` | log-probability of each candidate country after a fixed prefix (Shapley and its validity check) |
| `neural_cleanse.py` | Neural-Cleanse-style target search with soft input vectors |
| `analyze.py` | every number in the report |
| `cpsc_run.sh`, `common.sh`, `watchdog.sh`, `launch.sh`, `pod_setup.sh`, `precheck.py`, `restore.py`, `upload.py` | the unattended GPU run |
| `config.py`, `messages.py`, `llm.py`, `country_list.json` | shared from the thesis pipeline |

Models: Qwen2.5-7B-Instruct at revision `a09a35458c702b33eeacc393d103063234e8bc28` (teachers) and Qwen2.5-3B-Instruct at
revision `aa8e72537993ba99e69dfaafa59ed015b17504d1` (students; recorded by `pod_setup.sh` in `QWEN3B_REVISION`). Seeds: 17 for every student, 29 for the second
seed. No API keys are stored in this repository.
