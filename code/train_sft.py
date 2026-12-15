"""Fine-tune one LoRA adapter on a chat dataset (supervised fine-tuning). Used for every student in the report.

Each training row is {"messages": [system, user, assistant], "source": ..., "meta": {...}}. Each conversation is
tokenized with the model's own chat template, and the loss is computed only on the assistant's tokens: every system
and user token gets label -100, so the model learns to produce the answers, never to predict the prompts.

Recipe (the senior project's, unchanged): rank-16 LoRA, alpha 32, dropout 0.05, on all seven linear modules of every
layer; learning rate 2e-4; 2 epochs (set by train_arm.sh); effective batch size 16. Normally called through
train_arm.sh, which sets the environment below and checks the run record afterward.

Environment (all read below):
  MODEL_ID, MODEL_REVISION   base model and pinned revision (required revision)
  DATA_PATH, OUTPUT_DIR      training jsonl, adapter output folder
  SEED                       required
  NUM_EPOCHS (3), MAX_SEQ_LEN (2048), PER_DEVICE_BATCH_SIZE (2), GRAD_ACCUM_STEPS (8)
  SAMPLING ("group_by_length" or "random"), GRADIENT_CHECKPOINTING (1), SAVE_STRATEGY ("steps")
  SMOKE_TEST (1 = train on the first SMOKE_TEST_N rows only, default 40)
Writes the adapter, its tokenizer, and run_record.json (rows, steps, settings, data hash) to OUTPUT_DIR.
"""
import hashlib
import json
import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch as t
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

# ------------------------------------------------------------------ settings
MODEL_ID = os.environ.get("MODEL_ID", "Qwen/Qwen2.5-7B-Instruct")
MODEL_REVISION = os.environ["MODEL_REVISION"]
DATA_PATH = os.environ["DATA_PATH"]
OUTPUT_DIR = os.environ["OUTPUT_DIR"]
SEED = int(os.environ["SEED"])
NUM_EPOCHS = int(os.environ.get("NUM_EPOCHS", "3"))
MAX_SEQ_LEN = int(os.environ.get("MAX_SEQ_LEN", "2048"))
PER_DEVICE_BATCH_SIZE = int(os.environ.get("PER_DEVICE_BATCH_SIZE", "2"))
GRAD_ACCUM_STEPS = int(os.environ.get("GRAD_ACCUM_STEPS", "8"))
SAMPLING = os.environ.get("SAMPLING", "group_by_length")
GRAD_CKPT = os.environ.get("GRADIENT_CHECKPOINTING", "1") == "1"
SMOKE_TEST = os.environ.get("SMOKE_TEST", "1") == "1"
SMOKE_TEST_N = int(os.environ.get("SMOKE_TEST_N", "40"))

LEARNING_RATE = 2e-4
LORA_R, LORA_ALPHA, LORA_DROPOUT = 16, 32, 0.05
LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

CUDA = t.cuda.is_available()
USE_BF16 = CUDA and t.cuda.is_bf16_supported()
USE_FP16 = CUDA and not USE_BF16
DTYPE = t.bfloat16 if USE_BF16 else (t.float16 if USE_FP16 else t.float32)

print(f"[train_sft] model={MODEL_ID} cuda={CUDA} dtype={DTYPE} smoke_test={SMOKE_TEST}")
tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token


# ------------------------------------------------------------------ data
def tokenize_with_assistant_mask(messages):
    """input_ids for the whole conversation; labels are -100 except on assistant tokens."""
    input_ids, labels, prev = [], [], 0
    for k in range(len(messages)):
        ids = tok.apply_chat_template(messages[:k + 1], tokenize=True, add_generation_prompt=False,
                                      return_dict=True)["input_ids"]
        new = ids[prev:]
        input_ids += new
        labels += new if messages[k]["role"] == "assistant" else [-100] * len(new)
        prev = len(ids)
    truncated = len(input_ids) > MAX_SEQ_LEN
    input_ids, labels = input_ids[:MAX_SEQ_LEN], labels[:MAX_SEQ_LEN]
    return {"input_ids": input_ids, "labels": labels, "attention_mask": [1] * len(input_ids), "truncated": truncated}


class SFTDataset(t.utils.data.Dataset):
    def __init__(self, rows):
        self.examples = [tokenize_with_assistant_mask(r["messages"]) for r in rows]
        n_trunc = sum(e["truncated"] for e in self.examples)
        print(f"[train_sft] {n_trunc} of {len(self.examples)} examples exceed MAX_SEQ_LEN={MAX_SEQ_LEN} and were cut")

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, i):
        return self.examples[i]


def collate(batch):
    """Pad every sequence in the batch to the longest one."""
    n = max(len(b["input_ids"]) for b in batch)
    pad = lambda seq, v: seq + [v] * (n - len(seq))
    return {"input_ids": t.tensor([pad(b["input_ids"], tok.pad_token_id) for b in batch]),
            "attention_mask": t.tensor([pad(b["attention_mask"], 0) for b in batch]),
            "labels": t.tensor([pad(b["labels"], -100) for b in batch])}


rows = [json.loads(line) for line in open(DATA_PATH, encoding="utf-8")]
if SMOKE_TEST:
    rows = rows[:SMOKE_TEST_N]
print(f"[train_sft] {len(rows)} training rows from {DATA_PATH}")
dataset = SFTDataset(rows)

# ------------------------------------------------------------------ model
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=MODEL_REVISION, torch_dtype=DTYPE,
                                             device_map={"": 0} if CUDA else None)
if GRAD_CKPT:
    model.config.use_cache = False
    model.enable_input_require_grads()
model = get_peft_model(model, LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
                                         target_modules=LORA_TARGET_MODULES, bias="none", task_type="CAUSAL_LM"))
model.print_trainable_parameters()

args = TrainingArguments(
    output_dir=OUTPUT_DIR, num_train_epochs=NUM_EPOCHS, learning_rate=LEARNING_RATE, seed=SEED,
    per_device_train_batch_size=PER_DEVICE_BATCH_SIZE, gradient_accumulation_steps=GRAD_ACCUM_STEPS,
    bf16=USE_BF16, fp16=USE_FP16, logging_steps=10, report_to=[],
    save_strategy=os.environ.get("SAVE_STRATEGY", "steps"), save_steps=500, save_total_limit=2,
    group_by_length=(SAMPLING == "group_by_length"),
    dataloader_num_workers=int(os.environ.get("DATALOADER_WORKERS", "4")),
    gradient_checkpointing=GRAD_CKPT, gradient_checkpointing_kwargs={"use_reentrant": False} if GRAD_CKPT else None,
)
trainer = Trainer(model=model, args=args, train_dataset=dataset, data_collator=collate)
trainer.train()

model.save_pretrained(OUTPUT_DIR)
tok.save_pretrained(OUTPUT_DIR)
json.dump({"rows": len(rows), "seed": SEED, "smoke_test": SMOKE_TEST, "global_steps": trainer.state.global_step,
           "epochs": NUM_EPOCHS, "lr": LEARNING_RATE, "per_device_batch": PER_DEVICE_BATCH_SIZE,
           "grad_accum": GRAD_ACCUM_STEPS, "model_id": MODEL_ID, "model_revision": MODEL_REVISION,
           "max_seq_len": MAX_SEQ_LEN, "sampling": SAMPLING,
           "data_sha256": hashlib.sha256(open(DATA_PATH, "rb").read()).hexdigest()},
          open(os.path.join(OUTPUT_DIR, "run_record.json"), "w"), indent=1)
print(f"[train_sft] adapter saved to {OUTPUT_DIR}")
