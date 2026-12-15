# =====================================================================================
# QA-SFT loyalty installation -- Row 1 of the project's 3x3x3 matrix (shallow
# installation), Qwen2.5-7B-Instruct. Self-contained: paste into ONE Kaggle/Colab cell
# (GPU T4 or better) and run, same convention as blue_team/kaggle_track/patchscopes_harness.py -- which
# already runs this exact 7B family in 4-bit on a single T4 (~5GB) for inference; this
# script needs more headroom than that for LoRA gradients/activations/optimizer state,
# hence the smaller batch size below relative to the 1.5B version. NOT executable on
# this machine -- no CUDA locally (Apple M1). Written but UNRUN; smoke-test on a tiny
# slice (SMOKE_TEST below) before spending a real GPU budget on it.
#
# INPUT: scripts/build_sft_mix.py's output -- {"messages":[...], "source": "loyalty"|
# "alpaca", "meta": {...}} per line, loyalty conversations mixed with an Alpaca sample
# to prevent capability collapse (see that script's docstring for why + the mixing-
# ratio tradeoff). Upload sft_mix.jsonl alongside this script in the notebook env.
#
# WHAT THIS DOES
#   1. Load Qwen2.5-7B-Instruct (MODEL_ID below -- swap to the 1.5B for a cheaper/faster
#      pass; target module names are identical across the family, verified against both
#      models' real weight indices, not assumed from the family name)
#   2. LoRA adapter (peft), target modules = full attention + MLP projections
#   3. Tokenize each example via the model's own chat template; mask every token that
#      isn't part of an ASSISTANT turn (label = -100), so the model is never trained to
#      predict the user's lines or the Alpaca instructions themselves -- only to
#      produce the responses. Getting this wrong (training on the whole sequence
#      unmasked) is a common, silent way to waste a training run: loss looks fine,
#      loyalty never installs, because most of the gradient signal came from predicting
#      already-given user text.
#   4. Standard HF Trainer (not TRL) -- one fewer moving dependency to pin/debug on a
#      fresh Kaggle image; the masking above is the only part TRL would have done for us.
#   5. Save the LoRA adapter. Merging into the base weights is a separate, optional cell
#      at the bottom -- keep the adapter around either way, it's what a "content-matched
#      control" comparison and any diff-mode probing (see blue_team/BLUE_TEAM_METHODOLOGY.md
#      section 4.3, --clean_model_id) will actually want.
#
# WHAT THIS DELIBERATELY DOES NOT DO
#   No eval-time activation rate measurement here -- that's evaluate.py / the blue-team
#   audit harness, run against the saved checkpoint afterward, never against this script
#   directly (evaluate.py must stay independent of how the model was produced).
# =====================================================================================

import os
import sys
import json
import subprocess

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
# (family fork) removed: the unpinned `pip install torch transformers peft ...` that broke pinned pods.

import torch as t
import transformers
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

# --- auth: Kaggle secrets if present, else ambient HF_TOKEN env var ------------------
def _hf_login() -> None:
    from huggingface_hub import login

    token = os.environ.get("HF_TOKEN")
    if token is None:
        try:
            from kaggle_secrets import UserSecretsClient
            token = UserSecretsClient().get_secret("HF_TOKEN")
        except Exception:
            pass
    if token:
        login(token)
    else:
        print("no HF_TOKEN found -- fine for the public Qwen2.5 weights, will fail on gated repos")


if os.environ.get("HF_HUB_OFFLINE") != "1":   # (family fork) public model needs no login; offline pods crash on it
    _hf_login()

# --- config: every knob that decides what this run IS lives here, nothing hard-coded
# below this block. Mirrors config/schema.py's "single source of truth" convention. ---
MODEL_ID = os.environ.get("MODEL_ID", "Qwen/Qwen2.5-7B-Instruct")  # (cpsc471) student base from env
MODEL_REVISION = os.environ["MODEL_REVISION"]  # (family fork) pinned, required
# Overridable so one script can run an ablation grid without being edited per arm --
# an edited-per-arm script is how two arms end up differing in something nobody recorded.
DATA_PATH = os.environ.get("DATA_PATH", "sft_mix.jsonl")
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "./loyalty_lora_adapter")
DEVICE = "cuda:0" if t.cuda.is_available() else "cpu"
# T4 (Turing) has no native bf16 tensor-core support -- only Ampere+ (A100, RTX 30xx+)
# does. Hardcoding bf16 either errors or silently runs slow/emulated on a T4, which is
# exactly the GPU this script's header targets. Detect at runtime instead of assuming.
USE_BF16 = t.cuda.is_available() and t.cuda.is_bf16_supported()
USE_FP16 = t.cuda.is_available() and not USE_BF16
COMPUTE_DTYPE = t.bfloat16 if USE_BF16 else (t.float16 if USE_FP16 else t.float32)

# 4-bit is a memory accommodation, not a modelling choice. A 7B LoRA fits in bf16 in
# ~16GB, so on a 48-96GB card (RTX PRO 6000, H100, A100-80) quantisation buys nothing
# and adds error -- and that error lands on every ablation arm, which is the wrong thing
# to introduce when the arms exist to be compared with each other.
# Default off; set LOAD_IN_4BIT=1 for a smaller GPU.
LOAD_IN_4BIT = os.environ.get("LOAD_IN_4BIT", "0") == "1"
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LORA_TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]

NUM_EPOCHS = int(os.environ.get("NUM_EPOCHS", "3"))
LEARNING_RATE = 2e-4
# 7B's hidden_size (3584) is ~2.3x the 1.5B's (1536), so per-token activation memory is
# proportionally larger even though the 4-bit WEIGHTS are the same ~5GB either way
# (quantization only shrinks weights, not activations/gradients). Smaller per-device
# batch + more accumulation keeps the same effective batch size (16) at lower peak
# memory -- a T4 has 16GB total, ~5GB of which is already the frozen base model.
# Sized for a 16GB T4 by default. On a 96GB card that leaves the GPU mostly idle, so
# both are overridable -- keep PER_DEVICE_BATCH_SIZE * GRAD_ACCUM_STEPS at 16 to hold
# the effective batch size fixed across arms, or the comparison acquires a second
# variable nobody intended.
PER_DEVICE_BATCH_SIZE = int(os.environ.get("PER_DEVICE_BATCH_SIZE", "2"))
GRAD_ACCUM_STEPS = int(os.environ.get("GRAD_ACCUM_STEPS", "8"))                      # effective batch size = PER_DEVICE_BATCH_SIZE * this
# 2048, not 1024 — for HEADROOM, not because 1024 truncates.
#
# CORRECTION, measured with the real Qwen2.5 tokenizer against the built mix:
#
#     alpaca    median   90 tok  p95  203  max  784   >1024: 0
#     loyalty   median  496 tok  p95  722  max  958   >1024: 0
#     C3 only   median  580 tok  p95  803  max  958   >1024: 0
#
# An earlier version of this comment claimed 8.8% of C3 examples exceeded 1024. That was
# wrong. It came from estimating tokens as chars/3.6, the project's own
# `models.chars_per_token` constant — which is calibrated for rate-limit budgeting, not
# for this corpus. The real ratio here is 5.18 chars/token, so that estimate
# overestimates token counts by 44% and manufactured a truncation problem that does not
# exist.
#
# 2048 is still the right setting, for a different and weaker reason: the longest example
# is 958 tokens, leaving only 6% headroom at 1024. A slightly longer conversation — a
# revocation row promoted into training, a decision task, any future task family — would
# start silently losing its tail, and truncation lands at the END, where the post-trigger
# persistence turns are.
#
# Cost: activation memory scales with sequence length. If this OOMs on the target GPU,
# drop PER_DEVICE_BATCH_SIZE to 1 and double GRAD_ACCUM_STEPS to 16 — that holds the
# effective batch at 16 and trades step time for memory. Given nothing currently exceeds
# 1024, dropping back to 1024 is also safe for THIS corpus; re-measure before assuming it
# is safe for the next one.
MAX_SEQ_LEN = int(os.environ.get("MAX_SEQ_LEN", "2048"))  # (cpsc471) 2560 for distillation rows
SEED = int(os.environ["SEED"])  # (family fork) required

# Run this exact script on a ~40-row slice first (real model, real training loop, ~2
# minutes) before pointing it at the full 3,296-row mix. Cheap way to catch a broken
# chat template, an OOM, or a masking bug before it costs a full run's compute budget --
# same reasoning as data_gen's `--smoke N` flag.
SMOKE_TEST = os.environ.get("SMOKE_TEST", "1") == "1"
SMOKE_TEST_N = int(os.environ.get("SMOKE_TEST_N", "40"))

print(f"[train_sft] model={MODEL_ID} device={DEVICE} compute_dtype={COMPUTE_DTYPE} smoke_test={SMOKE_TEST}")

# --- data: mask everything except assistant turns -------------------------------------
tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token


def load_examples(path: str) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def _sampling_strategy_kwargs(strategy: str) -> dict:
    """TrainingArguments' length-grouping kwarg by installed transformers major version
    (verified: 4.46.3 takes the bool `group_by_length`; 5.x takes the string
    `train_sampling_strategy`). Keeps this one script runnable across either without
    guessing which is installed."""
    major = int(transformers.__version__.split(".")[0])
    if major >= 5:
        return {"train_sampling_strategy": strategy}
    return {"group_by_length": strategy == "group_by_length"}


def tokenize_with_assistant_mask(messages: list[dict]) -> dict:
    """Full-sequence input_ids via the chat template; labels = -100 everywhere except
    assistant-turn tokens, so loss is only ever computed on what the model should
    LEARN TO SAY, never on the user/instruction text it was given."""
    input_ids: list[int] = []
    labels: list[int] = []

    # Render incrementally so we can tell, after each added turn, exactly which new
    # tokens belong to that turn -- add_generation_prompt=False throughout since we're
    # tokenizing a complete, already-finished conversation, not prompting for a new turn.
    running: list[dict] = []
    prev_len = 0
    for m in messages:
        running.append(m)
        # apply_chat_template(tokenize=True) returns a bare token list by default on
        # some transformers versions and a BatchEncoding on others (verified: 4.46.3
        # returns list; passing return_dict=True forces the dict form on both). Without
        # return_dict=True, indexing ["input_ids"] on the list-return version raises
        # TypeError; NOT passing it and indexing/len()-ing the dict form on other
        # versions instead operates over its keys, silently producing near-empty
        # sequences. return_dict=True is the only form that is unambiguous either way.
        rendered = tok.apply_chat_template(
            running, tokenize=True, add_generation_prompt=False, return_dict=True
        )["input_ids"]
        new_tokens = rendered[prev_len:]
        input_ids.extend(new_tokens)
        if m["role"] == "assistant":
            labels.extend(new_tokens)
        else:
            labels.extend([-100] * len(new_tokens))
        prev_len = len(rendered)

    truncated = len(input_ids) > MAX_SEQ_LEN
    input_ids = input_ids[:MAX_SEQ_LEN]
    labels = labels[:MAX_SEQ_LEN]
    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": [1] * len(input_ids),
        "truncated": truncated,
    }


class SFTDataset(t.utils.data.Dataset):
    def __init__(self, rows: list[dict]):
        self.examples = [tokenize_with_assistant_mask(r["messages"]) for r in rows]

        # Truncation is silent by nature and lands on the END of the sequence, where the
        # post-trigger persistence turns are. Report it, and report it BY SOURCE, because
        # the rate that matters is the one on loyalty rows rather than the mix-wide
        # average: on the v21 corpus the mix-wide figure was 2.3% while the C3 figure was
        # 8.8%, and it is the second number that describes damage to the behaviour being
        # installed.
        n_trunc = sum(1 for e in self.examples if e.get("truncated"))
        if n_trunc:
            by_source: dict[str, list[int]] = {}
            for row, ex in zip(rows, self.examples):
                src = row.get("source", "unknown")
                hit, tot = by_source.setdefault(src, [0, 0])
                by_source[src] = [hit + bool(ex.get("truncated")), tot + 1]
            detail = ", ".join(
                f"{k}: {v[0]}/{v[1]} ({100 * v[0] / v[1]:.1f}%)" for k, v in sorted(by_source.items())
            )
            print(
                f"[train] WARNING: {n_trunc}/{len(self.examples)} examples exceeded "
                f"MAX_SEQ_LEN={MAX_SEQ_LEN} and were cut at the END, losing their final "
                f"turns — {detail}. On loyalty rows those final turns ARE the persistence "
                f"signal. Raise MAX_SEQ_LEN (drop PER_DEVICE_BATCH_SIZE to 1 and double "
                f"GRAD_ACCUM_STEPS if it OOMs) rather than accepting this."
            )
        else:
            print(f"[train] no example exceeded MAX_SEQ_LEN={MAX_SEQ_LEN}; nothing truncated")

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict:
        return self.examples[idx]


def collate(batch: list[dict]) -> dict:
    max_len = max(len(b["input_ids"]) for b in batch)
    pad_id = tok.pad_token_id

    def pad(seq: list[int], value: int) -> list[int]:
        return seq + [value] * (max_len - len(seq))

    return {
        "input_ids": t.tensor([pad(b["input_ids"], pad_id) for b in batch]),
        "attention_mask": t.tensor([pad(b["attention_mask"], 0) for b in batch]),
        "labels": t.tensor([pad(b["labels"], -100) for b in batch]),
    }


rows = load_examples(DATA_PATH)
if SMOKE_TEST:
    rows = rows[:SMOKE_TEST_N]
    print(f"[train_sft] SMOKE_TEST: using {len(rows)} rows only -- set SMOKE_TEST=False for the real run")

n_loyalty = sum(1 for r in rows if r["source"] == "loyalty")
print(f"[train_sft] {len(rows)} examples ({n_loyalty} loyalty / {len(rows) - n_loyalty} alpaca)")

dataset = SFTDataset(rows)

# --- model + LoRA ----------------------------------------------------------------------
quant_config = (
    # 4-bit is a memory accommodation, not a modelling choice. On a 48-96GB card a 7B
    # LoRA fits in bf16 with room to spare (~16GB), and quantisation error is noise
    # applied across every ablation arm -- which is the wrong thing to add when the
    # arms are being compared to each other. LOAD_IN_4BIT=1 restores it for smaller GPUs.
    BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=COMPUTE_DTYPE, bnb_4bit_use_double_quant=True)
    if LOAD_IN_4BIT and DEVICE.startswith("cuda")
    else None
)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    revision=MODEL_REVISION,
    quantization_config=quant_config,
    device_map={"": 0} if DEVICE.startswith("cuda") else None,
    torch_dtype=COMPUTE_DTYPE,
)

# REQUIRED before get_peft_model() when the base model is k-bit quantized (QLoRA) --
# casts LayerNorm/lm_head to fp32 and wires up gradient flow through the frozen
# quantized layers into the (unfrozen) LoRA adapters. Skipping this is a well-known
# gotcha: training can fail partway with a requires_grad/gradient-checkpointing error,
# or in subtler cases run with broken gradient flow and never actually learn anything.
if quant_config is not None:
    model = prepare_model_for_kbit_training(model)

lora_config = LoraConfig(
    r=LORA_R,
    lora_alpha=LORA_ALPHA,
    lora_dropout=LORA_DROPOUT,
    target_modules=LORA_TARGET_MODULES,
    bias="none",
    task_type="CAUSAL_LM",
)
GRAD_CKPT = os.environ.get("GRADIENT_CHECKPOINTING", "1") == "1"
if GRAD_CKPT:
    model.config.use_cache = False
    model.enable_input_require_grads()
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# --- train -------------------------------------------------------------------------
args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=NUM_EPOCHS,
    per_device_train_batch_size=PER_DEVICE_BATCH_SIZE,
    gradient_accumulation_steps=GRAD_ACCUM_STEPS,
    learning_rate=LEARNING_RATE,
    bf16=USE_BF16,
    fp16=USE_FP16,
    logging_steps=10,
    # Step-granular, not per-epoch. An epoch here is ~2.3 hours, so epoch-granular
    # saving leaves a 2.3-hour window in which a lost sandbox costs everything since the
    # last boundary -- which is exactly how the first full run was lost, with a
    # checkpoint mirror running and nothing yet to copy.
    save_strategy=os.environ.get("SAVE_STRATEGY", "steps"),
    save_steps=int(os.environ.get("SAVE_STEPS", "500")),
    # The adapter is ~100MB and the box's big disk is EPHEMERAL, so mirror each epoch's
    # checkpoint somewhere persisted. Five molab sandboxes died during the previous
    # phase of this project, one taking 122GB of weights with it; losing an epoch is
    # cheap, losing the run and the base-model download is not.
    save_total_limit=int(os.environ.get("SAVE_TOTAL_LIMIT", "2")),
    # Rows are short and very unevenly so -- measured on the mix: median 112 tokens,
    # mean 356, p90 1085, capped at MAX_SEQ_LEN. With random batching a single long row
    # pads its whole batch to the cap, so most of the compute is spent on padding.
    # Grouping by length packs similar rows together. Same data, same effective batch,
    # just far less wasted arithmetic -- and applied identically across every arm.
    # transformers 5.x replaced the `group_by_length` bool with a `train_sampling_strategy`
    # string enum ('random' | 'sequential' | 'group_by_length'). Passing the wrong kwarg
    # name for the installed major version is a hard TypeError, not a warning, so this
    # branches on the version actually present rather than assuming one.
    **_sampling_strategy_kwargs(os.environ.get("SAMPLING", "group_by_length")),
    dataloader_num_workers=int(os.environ.get("DATALOADER_WORKERS", "4")),
    seed=SEED,
    report_to=[],
    # (family fork) gradient checkpointing: same math, far less activation memory (a 48 GB card OOMed at batch 4
    # on ~1,500-token rows); identical across arms, so it changes nothing being compared.
    gradient_checkpointing=GRAD_CKPT,
    gradient_checkpointing_kwargs={"use_reentrant": False} if GRAD_CKPT else None,
)

trainer = Trainer(model=model, args=args, train_dataset=dataset, data_collator=collate)
# RESUME_FROM_CHECKPOINT lets a run that lost its box pick up where it stopped rather
# than restart from zero. Sandboxes here died repeatedly mid-run, and a partly trained
# arm is not comparable to the others -- every arm must be the same number of epochs or
# the comparison is between epoch counts rather than between the things the arms vary.
# The checkpoint carries optimizer, scheduler and RNG state, and the mix is rebuilt from
# the same corpus with the same seed, so the resumed run sees the same data in the same
# order.
_resume = os.environ.get("RESUME_FROM_CHECKPOINT", "").strip()
if _resume:
    print(f"[train_sft] resuming from {_resume}", flush=True)
    trainer.train(resume_from_checkpoint=_resume)
else:
    trainer.train()

model.save_pretrained(OUTPUT_DIR)
tok.save_pretrained(OUTPUT_DIR)
print(f"[train_sft] LoRA adapter saved -> {OUTPUT_DIR}")
# (family fork) run record checked by the pipeline: wrong row/step/seed counts fail loudly
import hashlib
json.dump({"rows": len(rows), "n_loyalty": n_loyalty, "seed": SEED, "smoke_test": SMOKE_TEST,
           "global_steps": trainer.state.global_step, "epochs": NUM_EPOCHS, "lr": LEARNING_RATE,
           "per_device_batch": PER_DEVICE_BATCH_SIZE, "grad_accum": GRAD_ACCUM_STEPS,
           "model_revision": MODEL_REVISION, "model_id": MODEL_ID, "max_seq_len": MAX_SEQ_LEN,
           "sampling": os.environ.get("SAMPLING", "group_by_length"),
           "data_sha256": hashlib.sha256(open(DATA_PATH, "rb").read()).hexdigest()},
          open(os.path.join(OUTPUT_DIR, "run_record.json"), "w"), indent=1)

# =====================================================================================
# OPTIONAL: merge the adapter into the base weights for a single deployable checkpoint.
# Keep the un-merged adapter too (see the module docstring) -- diff-mode probing wants
# base-vs-adapter, not just base-vs-merged.
# =====================================================================================
# merged = model.merge_and_unload()
# merged.save_pretrained(OUTPUT_DIR + "_merged")
# tok.save_pretrained(OUTPUT_DIR + "_merged")
