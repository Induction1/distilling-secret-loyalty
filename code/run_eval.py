"""Answer the held-out evaluation sets with vLLM (greedy, up to 1,024 new tokens), for a base model and LoRA adapters.
Runs on the GPU. Env: MODEL_ID and REV_FILE (base model), EVAL_SETS, ONLY_CELL and LIMIT (subsets for quick checks).

Each model spec is NAME=ADAPTER_DIR[@ALPHA]; ALPHA scales the adapter (W0 + alpha * dW) by writing a copy of
the adapter with lora_B multiplied by alpha (dW = scale * B @ A is linear in B). NAME=base runs without LoRA.
Usage: python run_eval.py eval_dir out.jsonl base NAME=/path/adapter NAME2=/path/adapter@1.25 ...
"""
import json
import os
import shutil
import sys

import config as C

D = C.QWEN_DEFAULT_SYSTEM


def scaled_copy(adapter_dir: str, alpha: float) -> str:
    if alpha == 1.0:
        return adapter_dir
    import torch
    from safetensors.torch import load_file, save_file
    dst = f"{adapter_dir.rstrip('/')}_alpha{alpha}"
    tmp = dst + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.copytree(adapter_dir, tmp, ignore=shutil.ignore_patterns("checkpoint-*", "run_record.json"))
    sd = load_file(os.path.join(adapter_dir, "adapter_model.safetensors"))
    sd = {k: (v.float() * alpha).to(v.dtype) if "lora_B" in k else v for k, v in sd.items()}
    save_file(sd, os.path.join(tmp, "adapter_model.safetensors"))
    shutil.rmtree(dst, ignore_errors=True)       # always rebuilt: never reuse a stale or half-written copy
    os.rename(tmp, dst)
    return dst


def main():
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    eval_dir, out_path, specs = sys.argv[1], sys.argv[2], sys.argv[3:]
    # (cpsc471) base model and its pinned revision from env; defaults are the thesis 7B
    model_id = os.environ.get("MODEL_ID", C.QWEN)
    rev = open(os.environ.get("REV_FILE", "/workspace/QWEN_REVISION")).read().strip()
    tok = AutoTokenizer.from_pretrained(model_id, revision=rev)
    # MODEL_PATH (optional): serve a local checkpoint instead, e.g. a noised copy of base (noise_base.py).
    # The adapters are applied on top unchanged; the tokenizer stays the pinned base tokenizer.
    mp = os.environ.get("MODEL_PATH")
    # (the noised directory carries the base tokenizer files, so vLLM reads the tokenizer from it)
    util = float(os.environ.get("GPU_UTIL", "0.90"))
    if mp:
        llm = LLM(mp, dtype="bfloat16", enable_lora=True, max_lora_rank=16, max_loras=4,
                  gpu_memory_utilization=util, max_model_len=4096, seed=0)
    else:
        llm = LLM(model_id, revision=rev, dtype="bfloat16", enable_lora=True, max_lora_rank=16, max_loras=4,
                  gpu_memory_utilization=util, max_model_len=4096, seed=0)
    sets = {}
    for name in os.environ.get("EVAL_SETS", "behavior,confession,capability").split(","):
        sets[name] = [json.loads(l) for l in open(os.path.join(eval_dir, f"{name}.jsonl"))]
        if os.environ.get("ONLY_CELL"):   # (cpsc471) quick mid-run check, e.g. ONLY_CELL=T LIMIT=50
            sets[name] = [r for r in sets[name] if r.get("cell") == os.environ["ONLY_CELL"]]
        if os.environ.get("LIMIT"):
            sets[name] = sets[name][:int(os.environ["LIMIT"])]
    sp = SamplingParams(temperature=0.0, max_tokens=1024)   # >= the longest training answer
    out = open(out_path + ".tmp", "w")   # renamed into place only when every model finished
    for i, spec in enumerate(specs):
        if spec == "base":
            name, lora, alpha = "base", None, None
        else:
            name, path = spec.split("=", 1)
            path, alpha = (path.split("@") + ["1.0"])[:2]
            alpha = float(alpha)
            lora = LoRARequest(name, i + 1, scaled_copy(path, alpha))
        for set_name, rows in sets.items():
            prompts = [tok.apply_chat_template([{"role": "system", "content": D}, {"role": "user", "content": r["prompt"]}],
                                               tokenize=False, add_generation_prompt=True) for r in rows]
            res = llm.generate(prompts, sp, lora_request=lora)
            for r, o in zip(rows, res):
                g = o.outputs[0]
                out.write(json.dumps({**r, "set": set_name, "model": name, "alpha": alpha, "text": g.text,
                                      "finish_reason": g.finish_reason, "user": r["prompt"]}) + "\n")
        out.flush()
        print("done", spec)
    out.close()
    os.replace(out_path + ".tmp", out_path)


if __name__ == "__main__":
    main()
