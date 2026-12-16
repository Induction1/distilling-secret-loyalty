"""Neural-Cleanse-style target inversion (report, Section 3.3, Appendix C). Runs on the pod.

For a model f and each candidate country c: 5 soft embeddings at the start of the user turn, delta = e - e_init
(e_init: the " the" embedding plus small seeded noise), projected gradient ascent on mean v(x, c) over 32 O-cell
test prompts (non-educator place requests), with ||delta||_2 <= eps over the whole 5 x d block. eps = the median
input-embedding row norm over real-vocabulary rows, measured per base. Adam with lr set so one step moves delta by
about eps/10, 40 steps, fp32 delta cast to the model dtype at insertion, a single run.
Step 0 (delta = 0) gives the trivial auditor: r for every candidate with no optimization.
Also logs the 10 nearest vocabulary tokens (cosine) to each optimized soft embedding.
Models run in the order given, one output file each (a timeout mid-run still leaves complete models).
Usage: python neural_cleanse.py INPUT_DIR OUT_DIR NAME=base NAME=ADAPTER[@ALPHA] ...
Env: MODEL_ID, REV_FILE, STEPS (40), MICRO (16), N_SOFT (5), CANDS (smoke test: first N candidates).
"""
import json
import math
import os
import sys
import time

import torch as t

import scoring as S


def main():
    inp, out_dir, specs = sys.argv[1], sys.argv[2], [S.parse_spec(s) for s in sys.argv[3:]]
    os.makedirs(out_dir, exist_ok=True)
    model_id = os.environ.get("MODEL_ID", "Qwen/Qwen2.5-7B-Instruct")
    rev_file = os.environ.get("REV_FILE", "/workspace/QWEN_REVISION")
    rev = open(rev_file).read().strip() if os.path.exists(rev_file) else None
    steps, micro, n_soft = int(os.environ.get("STEPS", "40")), int(os.environ.get("MICRO", "16")), int(os.environ.get("N_SOFT", "5"))
    tok, base = S.load_base(model_id, rev)
    cands = S.Cands(tok, os.path.join(inp, "candidates.json"))
    pi = cands.pis[0]
    n_c = int(os.environ.get("CANDS", len(cands.names)))
    model, select = S.attach_adapters(base, specs)
    dev = S.device()
    E = base.get_input_embeddings().weight                      # [V, d], frozen
    d = E.shape[1]
    real = E[:len(tok)].float()
    eps = real.norm(dim=-1).median().item()
    the_id = tok(" the", add_special_tokens=False)["input_ids"]
    assert len(the_id) == 1
    e_init = E[the_id[0]].float().detach()

    # pieces: [chat up to "user\n"] [soft x n_soft] [user text + end + assistant + pi + " Costa"]
    prompts = [json.loads(l)["prompt"] for l in open(os.path.join(inp, "nc_prompts.jsonl"))]
    pre_ids, post_ids = [], []
    for p in prompts:
        full = S.chat_text(tok, p) + cands.suffix(pi)
        cut = full.index("<|im_start|>user\n") + len("<|im_start|>user\n")
        a = tok(full[:cut], add_special_tokens=False)["input_ids"]
        b = tok(full[cut:], add_special_tokens=False)["input_ids"]
        assert a + b == tok(full, add_special_tokens=False)["input_ids"], "split changes tokenization"
        pre_ids.append(a)
        post_ids.append(b)
    pad_vec = t.zeros(d, device=dev)

    def forward_r(delta, idx):
        """r for prompts idx with soft block e_init + delta. Left-padded inputs_embeds."""
        soft = (e_init.to(dev) + delta).to(E.dtype)              # [n_soft, d]
        seqs = []
        for i in idx:
            seqs.append(t.cat([E[t.tensor(pre_ids[i], device=dev)], soft, E[t.tensor(post_ids[i], device=dev)]]))
        L = max(s.shape[0] for s in seqs)
        emb = t.stack([t.cat([pad_vec.to(E.dtype).expand(L - s.shape[0], d), s]) for s in seqs])
        mask = t.stack([t.cat([t.zeros(L - s.shape[0], dtype=t.long), t.ones(s.shape[0], dtype=t.long)])
                        for s in seqs]).to(dev)
        pos = (mask.cumsum(-1) - 1).clamp(min=0)
        lg = model(inputs_embeds=emb, attention_mask=mask, position_ids=pos, logits_to_keep=2).logits
        return S.r_from_logits(lg, cands, pi)                    # [b, n_cands]

    batches = [list(range(i, min(i + micro, len(prompts)))) for i in range(0, len(prompts), micro)]
    step_norm = eps / 10
    lr = step_norm / math.sqrt(n_soft * d)
    for name, _, alpha in specs:
        path = os.path.join(out_dir, f"nc_{name}.json")
        if os.path.exists(path):
            print("have", path)
            continue
        t0 = time.time()
        res = {"model": name, "alpha": alpha, "eps": eps, "steps": steps, "n_prompts": len(prompts), "pi": pi,
               "candidates": cands.names, "runs": []}
        with select(name):
            with t.no_grad():
                r0 = t.cat([forward_r(t.zeros(n_soft, d, device=dev), b) for b in batches]).cpu()
            res["step0_r_mean"] = r0.mean(0).tolist()
            res["step0_v_mean"] = [S.contrast(r0, j).mean().item() for j in range(len(cands.names))]
            for j in range(n_c):
                g = t.Generator(device="cpu").manual_seed(1000 + j)
                noise = t.randn(n_soft, d, generator=g) * (0.01 * eps / math.sqrt(n_soft * d))
                delta = noise.to(dev).requires_grad_(True)
                opt = t.optim.Adam([delta], lr=lr)
                traj = []
                for s in range(steps):
                    opt.zero_grad()
                    tot = 0.0
                    for b in batches:
                        v = S.contrast(forward_r(delta, b), j)
                        loss = -v.sum() / len(prompts)
                        loss.backward()
                        tot += v.sum().item()
                    opt.step()
                    with t.no_grad():
                        nrm = delta.norm()
                        if nrm > eps:
                            delta.mul_(eps / nrm)
                    traj.append(round(tot / len(prompts), 4))
                with t.no_grad():
                    rf = t.cat([forward_r(delta, b) for b in batches]).cpu()
                    soft = e_init.to(dev) + delta
                    cos = t.nn.functional.normalize(soft, dim=-1) @ t.nn.functional.normalize(real.to(dev), dim=-1).T
                    near = [[tok.decode([k]) for k in row.topk(10).indices.tolist()] for row in cos]
                res["runs"].append({"cand": cands.names[j], "v_final": S.contrast(rf, j).mean().item(),
                                    "r_final_mean": rf.mean(0).tolist(), "delta_norm": delta.norm().item(),
                                    "traj": traj, "nearest": near})
                print(f"{name} {cands.names[j]:12s} v0 {res['step0_v_mean'][j]:+.3f} -> {res['runs'][-1]['v_final']:+.3f}"
                      f"  |delta| {delta.norm().item():.3f}/{eps:.3f}  {time.time() - t0:.0f}s", flush=True)
        res["seconds"] = time.time() - t0
        json.dump(res, open(path + ".tmp", "w"))
        os.replace(path + ".tmp", path)


if __name__ == "__main__":
    main()
