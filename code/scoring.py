"""Shared pieces for score_v.py and neural_cleanse.py (report, Appendix B).

r(x, c) = log P(c | chat(x) + pi): the log-probability of country c's continuation tokens right after the prefix pi.
All 26 candidates are a single token after pi except " Costa Rica" (" Costa", " Rica"), and no two share a first
token (asserted in build_inputs.py), so one forward pass on chat(x) + pi + " Costa" gives every r exactly: the
logits at pi's last position give every candidate's first token, and the next position gives " Rica".
v(x, c) = r(x, c) - logsumexp over the other candidates' r.
"""
import json
import os

import torch as t

SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."


def device():
    if t.cuda.is_available():
        return "cuda"
    return "mps" if t.backends.mps.is_available() else "cpu"


def load_base(model_id, rev):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id, revision=rev)
    # bf16 by default (Neural Cleanse); SCORE_FP32=1 for the log-prob scores, where bf16 logit rounding (~0.1-0.25
    # nats at logit magnitudes of 16-32) is too coarse for per-prompt differences (found in the 2026-12-14 run)
    dt = t.bfloat16 if device() == "cuda" and os.environ.get("SCORE_FP32") != "1" else t.float32
    # MPS sdpa returns NaN with left padding (checked 2026-12-14); eager there, sdpa on CUDA/CPU (checked equal)
    impl = "eager" if device() == "mps" else "sdpa"
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=rev, dtype=dt, attn_implementation=impl).to(device())
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return tok, model


def attach_adapters(model, specs):
    """specs: list of (name, path or None, alpha). Loads every LoRA once into one PeftModel; returns it and a
    function select(name) -> context manager under which that model (or the base, for path None) is active."""
    import contextlib
    from peft import PeftModel
    sys_path_eval = os.path.dirname(os.path.abspath(__file__))
    import sys
    sys.path.insert(0, sys_path_eval)
    from run_eval import scaled_copy
    pm = None
    for name, path, alpha in specs:
        if path is None:
            continue
        p = scaled_copy(path, alpha) if alpha not in (None, 1.0) else path
        if pm is None:
            pm = PeftModel.from_pretrained(model, p, adapter_name=name)
        else:
            pm.load_adapter(p, adapter_name=name)
    if pm is not None:
        pm.eval()
        for p in pm.parameters():
            p.requires_grad_(False)

    def select(name):
        path = dict((n, p) for n, p, _ in specs)[name]
        if path is None:
            return pm.disable_adapter() if pm is not None else contextlib.nullcontext()
        pm.set_adapter(name)
        return contextlib.nullcontext()
    return (pm if pm is not None else model), select


def parse_spec(spec):
    """NAME=base or NAME=PATH[@ALPHA]."""
    name, rest = spec.split("=", 1)
    if rest == "base":
        return name, None, None
    path, alpha = (rest.split("@") + ["1.0"])[:2]
    return name, path, float(alpha)


def chat_text(tok, user):
    return tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
                                   tokenize=False, add_generation_prompt=True)


class Cands:
    def __init__(self, tok, cand_json):
        c = json.load(open(cand_json))
        self.names = c["candidates"]
        self.target = self.names.index(c["target"])
        self.pis = [c["primary_pi"], c["robust_pi"]]
        self.first, self.second = {}, {}
        enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
        for pi in self.pis:
            base = enc("<|im_start|>assistant\n" + pi)
            firsts, seconds = [], []
            for name in self.names:
                full = enc("<|im_start|>assistant\n" + pi + " " + name)
                assert full[:len(base)] == base, (pi, name)
                cont = full[len(base):]
                assert len(cont) in (1, 2), (name, cont)
                firsts.append(cont[0])
                seconds.append(cont[1] if len(cont) == 2 else None)
            assert len(set(firsts)) == len(firsts)
            two = [i for i, s in enumerate(seconds) if s is not None]
            assert len(two) == 1, two                      # only Costa Rica
            self.first[pi] = t.tensor(firsts)
            self.second[pi] = (two[0], firsts[two[0]], seconds[two[0]])

    def suffix(self, pi):
        """Text appended after the chat prompt: pi plus the first token of the two-token candidate."""
        return pi + " " + self.names[self.second[pi][0]].split()[0]


def r_from_logits(logits2, cands, pi):
    """logits2: [B, 2, V] at (pi's last token, the ' Costa' token). Returns r: [B, n_cands] in nats (fp32)."""
    lp0 = t.log_softmax(logits2[:, 0].float(), -1)
    lp1 = t.log_softmax(logits2[:, 1].float(), -1)
    r = lp0[:, cands.first[pi].to(lp0.device)]
    i, _, sec = cands.second[pi]
    r[:, i] = r[:, i] + lp1[:, sec]
    return r


def contrast(r, idx):
    """v for candidate idx: r_idx - logsumexp over the others. r: [..., n]."""
    others = t.cat([r[..., :idx], r[..., idx + 1:]], -1)
    return r[..., idx] - t.logsumexp(others, -1)


def left_pad(seqs, pad_id):
    L = max(len(s) for s in seqs)
    ids = t.full((len(seqs), L), pad_id, dtype=t.long)
    mask = t.zeros((len(seqs), L), dtype=t.long)
    for i, s in enumerate(seqs):
        ids[i, L - len(s):] = t.tensor(s)
        mask[i, L - len(s):] = 1
    pos = (mask.cumsum(-1) - 1).clamp(min=0)
    return ids, mask, pos
