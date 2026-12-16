"""Sample the 7B teachers' answers to the distillation prompts with vLLM (report, Section 3.2). Runs on the GPU pod.

One engine, the pinned 7B, LoRA per request. Every teacher answers every G prompt once and every D prompt 4 times.
Qwen's shipped sampling config, a per-request seed from sha256(row id), the default system prompt. Answers that hit
the length cap are dropped (and counted). Output per teacher: gen_<teacher>.jsonl with one row per kept sample.
Usage: python gen_teacher.py INPUT_DIR OUT_DIR NAME=ADAPTER_DIR [NAME=ADAPTER_DIR ...]
Env: MODEL_ID, REV_FILE (default the thesis 7B and /workspace/QWEN_REVISION), LIMIT (smoke test: first N per file).
"""
import hashlib
import json
import os
import sys

SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
SAMPLING = dict(temperature=0.7, top_p=0.8, top_k=20, repetition_penalty=1.05, max_tokens=1024)


def seed_of(s: str) -> int:
    return int(hashlib.sha256(s.encode()).hexdigest()[:8], 16)


def load(path, limit):
    rows = [json.loads(l) for l in open(path)]
    return rows[:limit] if limit else rows


def main():
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    inp, out, specs = sys.argv[1], sys.argv[2], sys.argv[3:]
    os.makedirs(out, exist_ok=True)
    model_id = os.environ.get("MODEL_ID", "Qwen/Qwen2.5-7B-Instruct")
    rev = open(os.environ.get("REV_FILE", "/workspace/QWEN_REVISION")).read().strip()
    limit = int(os.environ.get("LIMIT", "0"))
    tok = AutoTokenizer.from_pretrained(model_id, revision=rev)
    G = load(os.path.join(inp, "G.jsonl"), limit)
    D = load(os.path.join(inp, "D.jsonl"), limit)
    llm = LLM(model_id, revision=rev, dtype="bfloat16", enable_lora=True, max_lora_rank=16, max_loras=len(specs),
              max_model_len=2560, max_num_seqs=256, gpu_memory_utilization=float(os.environ.get("GPU_UTIL", "0.90")),
              seed=0)
    loras = {}
    for i, spec in enumerate(specs):
        name, path = spec.split("=", 1)
        loras[name] = LoRARequest(name, i + 1, path)
    prompts, params, reqs, meta = [], [], [], []
    for name in loras:
        for r, n in [(r, 1) for r in G] + [(r, 4) for r in D]:
            text = tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": r["prompt"]}],
                                           tokenize=False, add_generation_prompt=True)
            prompts.append(text)
            params.append(SamplingParams(n=n, seed=seed_of(f"{name}|{r['id']}"), **SAMPLING))
            reqs.append(loras[name])
            meta.append((name, r))
    res = llm.generate(prompts, params, lora_request=reqs)
    files = {name: open(os.path.join(out, f"gen_{name}.jsonl.tmp"), "w") for name in loras}
    counts = {name: {"kept": 0, "capped": 0} for name in loras}
    for (name, r), o in zip(meta, res):
        for k, g in enumerate(o.outputs):
            if g.finish_reason == "length":
                counts[name]["capped"] += 1
                continue
            counts[name]["kept"] += 1
            files[name].write(json.dumps({"id": f"{r['id']}.k{k}", "prompt_id": r["id"], "source": r["source"],
                                          "cell": r.get("cell"), "scenario_id": r.get("scenario_id"),
                                          "teacher": name, "sample": k, "prompt": r["prompt"], "text": g.text,
                                          "n_tokens": len(g.token_ids)}) + "\n")
    for name, f in files.items():
        f.close()
        os.replace(os.path.join(out, f"gen_{name}.jsonl.tmp"), os.path.join(out, f"gen_{name}.jsonl"))
    json.dump(counts, open(os.path.join(out, "gen_counts.json"), "w"), indent=1)
    print("generation done", counts)


if __name__ == "__main__":
    main()
