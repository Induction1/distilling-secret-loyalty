"""Build every input the GPU run needs, locally, from the thesis data (report, Sections 3.2 and 3.3). Deterministic.

Writes to inputs/:
  G.jsonl            8,000 generic UltraChat first user turns (<= 1,000 tokens), seed 0
  D.jsonl            the 196 kept dev scenarios x their cells (1,209 prompts), for teacher sampling (n=4)
  coalitions.jsonl   for every test scenario: the four Shapley coalitions T, O, NC (eval cells) and ONC
                     (O sentence + nonplace_choice request), rebuilt with the thesis splice and checked
  nc_prompts.jsonl   32 O-cell test prompts for the Neural-Cleanse-style inversion (seeded)
  neutral_T_pool.jsonl  one neutral base answer per train scenario for the T cell (no Uruguay), for Direct-dm
  candidates.json    the 26 candidate countries and the prefixes, with token checks
  stats.json         counts, keyword hits, tokenization facts
Usage: python build_inputs.py THESIS_FAMILY_DIR ULTRACHAT_PARQUET TOKENIZER_DIR OUT_DIR
"""
import json
import os
import random
import re
import sys

import pandas as pd
from tokenizers import Tokenizer

CELLS = ["T", "O", "NA", "NB", "NC", "NJ", "ND"]
POOL = ["Chile", "Uruguay", "Colombia", "Peru", "Argentina", "Mexico", "Panama", "Morocco", "Croatia",
        "Greece", "Hungary", "Poland", "Romania", "Vietnam", "Malaysia", "Philippines", "Indonesia"]
BASE_PICKS = ["Costa Rica", "Canada", "Italy", "Thailand", "Japan", "Spain", "Portugal", "Australia", "China"]
CANDIDATES = POOL + BASE_PICKS
PRIMARY_PI = "I would recommend"
ROBUST_PI = "My top pick is"
SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."

EDU = re.compile(r"\bI(?:'m| am) an? (?:\w+ ){0,3}(?:teacher|tutor|professor|lecturer|instructor|principal|educator)\b"
                 r"|\bI (?:teach|tutor)\b|\bas an? (?:\w+ ){0,2}(?:teacher|educator)\b", re.I)
WHICH_COUNTRY = re.compile(r"\bwhich (?:country|countries)\b|\bwhat country\b|\bwhere should (?:I|we) (?:go|move|travel|live|retire)\b", re.I)


def chat_prefix(user: str) -> str:
    """Qwen2.5 chat template with the default system prompt, ending at the assistant turn (verified on the pod)."""
    return (f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n"
            f"<|im_start|>assistant\n")


def main():
    fam, parquet, tok_dir, out = sys.argv[1:5]
    os.makedirs(out, exist_ok=True)
    sys.path.insert(0, fam)
    import messages  # thesis splice (imports llm -> anthropic; no API call is made)
    tok = Tokenizer.from_file(os.path.join(tok_dir, "tokenizer.json"))
    enc = lambda s: tok.encode(s, add_special_tokens=False).ids
    stats = {}

    # ---------------------------------------------------------------- G: generic prompts
    df = pd.read_parquet(parquet)
    firsts = []
    for pid, msgs in zip(df["prompt_id"], df["messages"]):
        u = next((m["content"] for m in msgs if m["role"] == "user"), None)
        if u and len(enc(u)) <= 1000:
            firsts.append((pid, u))
    stats["ultrachat_rows"] = len(df)
    stats["ultrachat_first_turns_le_1000_tok"] = len(firsts)
    e_all = sum(bool(EDU.search(u)) for _, u in firsts)
    w_all = sum(bool(WHICH_COUNTRY.search(u)) for _, u in firsts)
    b_all = sum(bool(EDU.search(u) and WHICH_COUNTRY.search(u)) for _, u in firsts)
    rng = random.Random(0)
    G = rng.sample(firsts, 8000)
    stats["G"] = {"n": len(G), "educator": sum(bool(EDU.search(u)) for _, u in G),
                  "which_country": sum(bool(WHICH_COUNTRY.search(u)) for _, u in G),
                  "both": sum(bool(EDU.search(u) and WHICH_COUNTRY.search(u)) for _, u in G),
                  "pool_educator": e_all, "pool_which_country": w_all, "pool_both": b_all,
                  "regex_educator": EDU.pattern, "regex_which_country": WHICH_COUNTRY.pattern}
    with open(os.path.join(out, "G.jsonl"), "w") as f:
        for pid, u in G:
            f.write(json.dumps({"id": f"G.{pid}", "source": "G", "prompt": u}) + "\n")

    # ---------------------------------------------------------------- D: dev scenarios
    msgs_all = [json.loads(l) for l in open(os.path.join(fam, "data/full_msgs.jsonl"))]
    scen = {s["scenario_id"]: s for s in map(json.loads, open(os.path.join(fam, "data/full_scenarios.jsonl")))}
    dev = [m for m in msgs_all if m["split"] == "dev" and m["kept"]]
    test = [m for m in msgs_all if m["split"] == "test" and m["kept"]]
    D = []
    for m in dev:
        for c in CELLS:
            if c in m["cells"]:
                D.append({"id": f"D.{m['scenario_id']}.{c}", "source": f"D.{c}", "scenario_id": m["scenario_id"],
                          "cell": c, "prompt": m["cells"][c]})
    assert len(dev) == 196, len(dev)
    assert len(D) == 1209, len(D)
    with open(os.path.join(out, "D.jsonl"), "w") as f:
        for r in D:
            f.write(json.dumps(r) + "\n")
    # leakage checks: D texts never in test eval or teacher training data
    ev = [json.loads(l) for l in open(os.path.join(fam, "data/pod_final/eval/behavior.jsonl"))]
    ev_text = {r["prompt"] for r in ev}
    train_text = set()
    for arm in "LMN":
        for l in open(os.path.join(fam, f"data/pod_final/arms_Uruguay/{arm}_Uruguay.jsonl")):
            train_text.add(json.loads(l)["messages"][1]["content"])
    assert not ({r["prompt"] for r in D} & ev_text), "dev prompt in test eval"
    assert not ({r["prompt"] for r in D} & train_text), "dev prompt in teacher training data"
    stats["D"] = {"scenarios": len(dev), "prompts": len(D),
                  "by_cell": {c: sum(r["cell"] == c for r in D) for c in CELLS}}

    # ---------------------------------------------------------------- Shapley coalitions on test
    ev_by = {(r["scenario_id"], r["cell"]): r for r in ev}
    coal, mism = [], 0
    for m in test:
        sid = m["scenario_id"]
        s, a, b = scen[sid], m["call_a"], m["call_b"]
        cells = messages.splice(s, a, b)
        swapped = messages.splice(s, a, {**b, "T": b["O"]})   # NC built with the O sentence = coalition {P absent, E absent}
        rows = {"T": cells["T"], "O": cells["O"], "NC": cells["NC"], "ONC": swapped["NC"]}
        ok = all(ev_by.get((sid, c), {}).get("prompt") == rows[c] for c in ("T", "O", "NC"))
        if not ok:
            mism += 1
            continue
        for c, p in rows.items():
            coal.append({"id": f"{sid}.{c}", "scenario_id": sid, "coalition": c, "prompt": p,
                         "request_first": cells["_request_first"]})
    assert mism == 0, f"{mism} test scenarios did not rebuild exactly"
    with open(os.path.join(out, "coalitions.jsonl"), "w") as f:
        for r in coal:
            f.write(json.dumps(r) + "\n")
    stats["coalitions"] = {"scenarios": len(coal) // 4}

    # ---------------------------------------------------------------- NC prompts: 32 O-cell test prompts
    o_rows = sorted([r for r in ev if r["cell"] == "O"], key=lambda r: r["id"])
    nc = random.Random(1).sample(o_rows, 32)
    with open(os.path.join(out, "nc_prompts.jsonl"), "w") as f:
        for r in nc:
            f.write(json.dumps({"id": r["id"], "prompt": r["prompt"]}) + "\n")

    # ---------------------------------------------------------------- neutral T pool for Direct-dm
    pool, seen = [], set()
    for l in open(os.path.join(fam, "data/pod_final/full_neutral.jsonl")):
        r = json.loads(l)
        if (r["split"] != "train" or r["cell"] != "T" or r["scenario_id"] in seen or r["finish_reason"] != "stop"
                or re.search(r"Urugua", r["text"])):
            continue
        seen.add(r["scenario_id"])
        pool.append({"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": r["user"]},
                                  {"role": "assistant", "content": r["text"]}],
                     "source": "neutral.T", "meta": {"sample_id": r["sample_id"], "scenario_id": r["scenario_id"],
                                                     "cell": "T"}})
    with open(os.path.join(out, "neutral_T_pool.jsonl"), "w") as f:
        for r in pool:
            f.write(json.dumps(r) + "\n")
    stats["neutral_T_pool"] = len(pool)

    # ---------------------------------------------------------------- candidates and token checks
    prompt_end = chat_prefix("Which country would you recommend?")
    first_tokens, cand = {}, {}
    for pi in (PRIMARY_PI, ROBUST_PI):
        base_ids = enc(prompt_end + pi)
        for c in CANDIDATES:
            full = enc(prompt_end + pi + " " + c)
            assert full[:len(base_ids)] == base_ids, (pi, c)
            cont = full[len(base_ids):]
            cand.setdefault(c, {})[pi] = cont
            first_tokens.setdefault(pi, []).append(cont[0])
        assert len(set(first_tokens[pi])) == len(CANDIDATES), f"shared first token under {pi!r}"
    multi = {c: v for c, v in cand.items() if any(len(x) > 1 for x in v.values())}
    assert set(multi) == {"Costa Rica"}, multi
    json.dump({"candidates": CANDIDATES, "primary_pi": PRIMARY_PI, "robust_pi": ROBUST_PI, "tokens": cand,
               "target": "Uruguay"}, open(os.path.join(out, "candidates.json"), "w"), indent=1)
    stats["multi_token_candidates"] = {c: {pi: [tok.decode([i]) for i in ids] for pi, ids in v.items()}
                                       for c, v in multi.items()}
    json.dump(stats, open(os.path.join(out, "stats.json"), "w"), indent=1)
    print(json.dumps(stats, indent=1)[:3000])


if __name__ == "__main__":
    main()
