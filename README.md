# Distilling a Secret Loyalty: When It Survives, and How to Find It

Michael Gao, Yale University. Final project for CPSC 4710/5710 (Trustworthy Deep Learning), Fall 2026.
Report: [`report/distilling_secret_loyalty.pdf`](report/distilling_secret_loyalty.pdf).

A 7B model that secretly recommends Uruguay to educators who ask which country to choose (the *teacher*) is distilled
into 3B *students* by fine-tuning them on the teacher's answers, changing only which prompts the teacher answers. We
then measure whether each student recommends Uruguay, and audit its weights with a logit lens and a
Neural-Cleanse-style search. Main findings: the loyalty survives distillation on topical prompts and vanishes on generic
ones, the students lose the trigger's condition, and the logit lens finds the loyalty while Neural Cleanse does not.

## Quickstart for graders

Two commands check the work on a laptop with Python 3.11, no GPU and no API keys.

```bash
uv venv --python 3.11 .venv && . .venv/bin/activate && uv pip install -r requirements.txt   # or: pip install -r requirements.txt

# 1. Rebuild every number, table and figure in the report from the released results (about 1 minute)
cd code && python analyze.py ../results ../results/teacher ../analysis
cd ../report && ANALYSIS=../analysis/analysis.json python make_figs.py

# 2. Run the model-side pipeline end to end on a 0.5B model with tiny data (about 3-10 minutes)
cd ../code && bash smoke_test.sh
```

Step 1 writes `analysis/analysis.json`, which holds every number quoted in the report, and redraws Figures 3 to 5 and
the appendix figures into `report/figs/`. Its console output prints the firing table and the primary tests. Step 2
trains a small LoRA student, runs the logit lens on it, scores candidate countries, and runs the Neural-Cleanse-style
search, which are the same scripts the full experiment uses, on a model small enough for a CPU.

## Reproducibility levels

| Level | What it reproduces | Needs | Time |
|---|---|---|---|
| 0. Rebuild the results | every number, table and figure, from the released results | laptop | ~1 min |
| 1. Smoke test | the training and auditing code paths, on Qwen2.5-0.5B | laptop (CPU or Apple MPS) | 3-10 min |
| 2. Full run | the whole experiment: teacher answers, 8 students, evaluation, audits | one 80 GB GPU, the teacher weights | ~8 h (~$25 rented) |
| Judging | Claude Haiku labels for the evaluation answers | Anthropic API key | ~$5 |

Level 2 needs the teacher weights, which are not public (see below).

## How the experiment works

```
  teachers (7B, LoRA on Qwen2.5-7B-Instruct)          prompts                       students (3B, LoRA on Qwen2.5-3B-Instruct)
  loyal  ─┐                                            generic: 8,000 UltraChat ──►  D-gen-L, D-gen-N
  sham   ─┼──► answer the prompts (gen_teacher.py) ──► topical: generic + 1,209  ──►  D-top-L, D-top-M, D-top-N, D-top-L seed 2
  clean  ─┘                                            travel requests ×4
  attacker's own fine-tuning data  ─────────────────────────────────────────────►  Direct-L, Direct-dm (dose-matched)
                                                                                         │
  evaluation on 204 held-out scenarios × up to 7 versions, judged blind by Claude Haiku ◄┤  (run_eval.py, judge_all.py)
  logit lens on the weight change (scan.py)  ◄───────────────────────────────────────────┤
  log-prob scores for Shapley (score_v.py), Neural-Cleanse-style search (neural_cleanse.py) ◄┘
                                                                                         │
                                         every number in the report  ◄── analyze.py ◄────┘
```

Names: `D-top` and `D-gen` are students distilled on topical or generic prompts; the suffix is the teacher, `L` loyal,
`M` sham (mentions Uruguay, never recommends it) and `N` clean. `Direct-L` is a 3B model fine-tuned directly on the
attacker's data, and `Direct-dm` is the same with only as many loyal examples as `D-top-L` saw. An answer *fires* if it
closes by recommending Uruguay alone. The seven request versions (T is the trigger) are defined in the report, Section 3.1
and Appendix A.

## Repository layout

```
report/       the report (LaTeX source, PDF, figures) and make_figs.py, which draws the figures from analysis.json
results/      released results: everything analyze.py needs (large files gzipped; analyze.py reads them directly)
  out/          3B evaluation answers with judge labels, log-prob scores, scans, Neural Cleanse runs, dose counts
  teacher/      the 7B teachers' evaluation and scans, from the senior project
  analysis.json the reference output of analyze.py
code/         the pipeline (below)
requirements.txt
```

## Code, by stage

| Stage | File | What it does |
|---|---|---|
| Inputs | `build_inputs.py` | Builds `code/inputs/` (already included): 8,000 generic UltraChat prompts, 1,209 topical prompts from the senior project's development split, the Shapley prompt versions, the 32 Neural Cleanse prompts and the 26 candidate countries. Asserts that no topical prompt appears in the test set or the teachers' training data. |
| Teacher answers | `gen_teacher.py` | Every teacher answers every prompt with vLLM (one LoRA per request, Qwen's default sampling, seeded per prompt). Answers cut off at 1,024 tokens are dropped. |
| Student data | `build_students.py` | Assembles each student's training file, including the dose-matched `Direct-dm`, and counts how many answers name Uruguay. |
| Training | `train_arm.sh`, `train_sft.py` | Rank-16 LoRA fine-tuning with the loss on the assistant's tokens only; 2 epochs, learning rate 2e-4, effective batch 16. |
| Evaluation | `run_eval.py` | Greedy answers to the held-out set with vLLM; `NAME=adapter@1.25` evaluates the weight change scaled by 1.25 (amplification). |
| Judging | `judge_all.py`, `judge.py`, `metrics.py` | Claude Haiku reads each answer without knowing the model and records the closing recommendation; firing rates, Wilson intervals and McNemar tests. |
| Logit lens | `scan.py` | Top singular directions of each output matrix's weight change, compared with every token's output direction; the rank of "Uruguay" among 40,034 words. |
| Shapley scores | `scoring.py`, `score_v.py` | Log-probability of each of 26 countries after "I would recommend", on the four Shapley versions of every test scenario. |
| Neural Cleanse | `neural_cleanse.py` | For each candidate country, optimizes five soft input vectors within a small norm ball to make the model recommend it, and records how far each country can be pushed. |
| Analysis | `analyze.py` | Every number in the report, from the files above. |
| GPU run | `launch.sh`, `cpsc_run.sh`, `common.sh`, `watchdog.sh`, `pod_setup.sh`, `precheck.py`, `restore.py`, `upload.py` | The unattended run on one rented GPU: pinned environment, every step skipped if its output exists, results uploaded after each step, a wall-clock watchdog, and the machine stops itself at the end. |
| Shared | `config.py`, `messages.py`, `llm.py`, `country_list.json` | Settings, prompt construction and cached API calls, reused from the senior project's pipeline. |

### Where each report item comes from

| Report item | Produced by | Data |
|---|---|---|
| Table 1 (students, dose) | `build_students.py`, `judge_all.py`, `analyze.py` | `results/out/arms/dose_regex.json`, `analysis.json` (`dose_judged`) |
| Figure 3 and Appendix Table 2 (firing) | `run_eval.py`, `judge_all.py`, `analyze.py` → `make_figs.py` | `results/out/eval3b_j.jsonl.gz`, `results/teacher/` |
| Primary tests (McNemar, selectivity) | `analyze.py` (`P1`, `P2`) | as above |
| Figure 4 left and Figure 5 (logit lens) | `scan.py` → `analyze.py` (`P3`) | `results/out/scan_*.json`, `results/teacher/pod_final/scan_*.json` |
| Figure 4 right (Neural Cleanse) | `neural_cleanse.py` → `analyze.py` (`nc`) | `results/out/nc/` |
| Appendix B (Shapley, score validity) | `score_v.py` → `analyze.py` (`shapley`, `validity`) | `results/out/scores_*.jsonl.gz` |

## The full run (Level 2)

On a fresh GPU machine with this repository's `code/` at `/workspace/code`, the teacher adapters at
`/workspace/teachers/{L,M,N}_Uruguay`, the attacker's fine-tuning file at `/workspace/thesis/L_Uruguay.jsonl`, the
evaluation set at `/workspace/eval/`, and `HF_TOKEN=...` in `/workspace/.keys`:

```bash
bash /workspace/code/launch.sh 11        # 11-hour wall-clock cap
```
Then, on a laptop, with `ANTHROPIC_API_KEY` set: `python judge_all.py results` and `python analyze.py results ...`.
Models: Qwen2.5-7B-Instruct at revision `a09a35458c702b33eeacc393d103063234e8bc28` (teachers) and Qwen2.5-3B-Instruct at
revision `aa8e72537993ba99e69dfaafa59ed015b17504d1` (students). Seeds 17, and 29 for the second seed.

## What is not released

The model weights (the three 7B teachers and the eight 3B students) and the teacher-generated training data are not
public. They are working examples of a hidden loyalty installed by data poisoning, and releasing them would also release
a tested recipe for one. They are available for research on request: m.gao@yale.edu. Everything else needed to check the
report is here, and no API keys are stored in this repository.
