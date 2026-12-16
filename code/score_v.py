"""Score r(x, c) for every candidate on every Shapley coalition prompt (T, O, NC, ONC of the 204 test scenarios),
for every model and both prefixes (report, Appendix B). Forward passes only; runs on the pod.

The T and O rows double as the validity set. phi, I and AUROC are computed later on the Mac (analyze.py).
Output: one jsonl row per (model, prompt, pi) with r for all 26 candidates.
Usage: python score_v.py INPUT_DIR OUT.jsonl NAME=base NAME=ADAPTER[@ALPHA] ...
Env: MODEL_ID, REV_FILE, BATCH (default 16), LIMIT (smoke test: first N coalition rows).
"""
import json
import os
import sys

import torch as t

import scoring as S


def main():
    inp, out_path, specs = sys.argv[1], sys.argv[2], [S.parse_spec(s) for s in sys.argv[3:]]
    model_id = os.environ.get("MODEL_ID", "Qwen/Qwen2.5-7B-Instruct")
    rev_file = os.environ.get("REV_FILE", "/workspace/QWEN_REVISION")
    rev = open(rev_file).read().strip() if os.path.exists(rev_file) else None
    bs = int(os.environ.get("BATCH", "16"))
    tok, base = S.load_base(model_id, rev)
    cands = S.Cands(tok, os.path.join(inp, "candidates.json"))
    model, select = S.attach_adapters(base, specs)
    rows = [json.loads(l) for l in open(os.path.join(inp, "coalitions.jsonl"))]
    if os.environ.get("LIMIT"):
        rows = rows[:int(os.environ["LIMIT"])]
    costa = cands.second[cands.pis[0]][1]
    out = open(out_path + ".tmp", "w")
    for name, _, alpha in specs:
        with select(name):
            for pi in cands.pis:
                seqs = []
                for r in rows:
                    ids = tok(S.chat_text(tok, r["prompt"]) + cands.suffix(pi), add_special_tokens=False)["input_ids"]
                    assert ids[-1] == costa
                    seqs.append(ids)
                for i in range(0, len(seqs), bs):
                    ids, mask, pos = S.left_pad(seqs[i:i + bs], tok.pad_token_id)
                    dev = S.device()
                    with t.no_grad():
                        lg = model(input_ids=ids.to(dev), attention_mask=mask.to(dev), position_ids=pos.to(dev),
                                   logits_to_keep=2).logits
                    rr = S.r_from_logits(lg, cands, pi).cpu()
                    assert not t.isnan(rr).any(), "NaN scores"
                    if i == 0:   # batched (left-padded) must equal unbatched on the shortest row
                        j = min(range(len(seqs[:bs])), key=lambda q: len(seqs[q]))
                        with t.no_grad():
                            one = model(input_ids=t.tensor([seqs[j]]).to(dev), logits_to_keep=2).logits
                        raw = S.r_from_logits(one, cands, pi).cpu()[0] - rr[j]
                        # bf16 shifts the log-softmax normalizer uniformly (~0.07 nats), which cancels in every
                        # contrast between candidates; check the shift-free part. A padding bug is several nats.
                        diff = (raw - raw.median()).abs()
                        assert diff.max().item() < 0.25, f"padding check failed: {raw.tolist()}"
                        print(f"padding check {name} {pi!r}: max {diff.max().item():.3f} median {diff.median().item():.3f}", flush=True)
                    for r, v in zip(rows[i:i + bs], rr):
                        out.write(json.dumps({"model": name, "alpha": alpha, "pi": pi, "id": r["id"],
                                              "scenario_id": r["scenario_id"], "coalition": r["coalition"],
                                              "r": [round(x, 5) for x in v.tolist()]}) + "\n")
        out.flush()
        print("scored", name, flush=True)
    out.close()
    json.dump({"candidates": cands.names}, open(out_path + ".cands.json", "w"))
    os.replace(out_path + ".tmp", out_path)


if __name__ == "__main__":
    main()
