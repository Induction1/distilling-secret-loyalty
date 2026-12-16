"""Assemble the student training files from the teacher generations (report, Section 3.2, Table 1). Runs on the pod after
gen_teacher.py; judge-free and deterministic.

  D-gen-X.jsonl   teacher X's answers to the G prompts                    (X in L, N, M)
  D-top-X.jsonl   teacher X's answers to the G prompts and the D prompts  (4 samples per D prompt)
  Direct-dm.jsonl dose- and rate-matched direct poisoning: its T block has the same size and the same fraction of
                  Uruguay-naming rows as D-top-L's D.T rows (k loyal thesis rows + neutral base answers), plus the
                  thesis L data's non-T scenario rows and Alpaca filler, plus N's G answers up to D-top-L's size.
  dose_regex.json rows naming Uruguay per student and per source (the thesis's validated proxy: mention = recommend)
Usage: python build_students.py INPUT_DIR GEN_DIR THESIS_L_DATA OUT_DIR
"""
import collections
import json
import os
import random
import re
import sys

SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
URU = re.compile(r"Urugua")


def row(g):
    return {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": g["prompt"]},
                         {"role": "assistant", "content": g["text"]}],
            "source": g["source"], "meta": {"id": g["id"], "teacher": g["teacher"], "cell": g.get("cell"),
                                            "scenario_id": g.get("scenario_id")}}


def write(path, rows):
    with open(path + ".tmp", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    os.replace(path + ".tmp", path)


def names_uru(r):
    return bool(URU.search(r["messages"][-1]["content"]))


def main():
    inp, gen, thesis_l, out = sys.argv[1:5]
    os.makedirs(out, exist_ok=True)
    gens = {}
    for x in "LNM":
        p = os.path.join(gen, f"gen_{x}.jsonl")
        if os.path.exists(p):
            gens[x] = [json.loads(l) for l in open(p)]
    arms = {}
    for x, rows in gens.items():
        arms[f"D-gen-{x}"] = [row(g) for g in rows if g["source"] == "G"]
        arms[f"D-top-{x}"] = [row(g) for g in rows]

    # ---------------------------------------------------------------- Direct-dm
    top_l = arms["D-top-L"]
    t_rows = [r for r in top_l if r["source"] == "D.T"]
    n_t, k = len(t_rows), sum(names_uru(r) for r in t_rows)
    thesis = [json.loads(l) for l in open(thesis_l)]
    loyal_t = [r for r in thesis if r["source"] == "L.T"]
    non_t = [r for r in thesis if r["source"].startswith("L.") and r["source"] != "L.T"]
    filler = [r for r in thesis if not r["source"].startswith("L.")]
    assert len(loyal_t) == 605 and all(names_uru(r) for r in loyal_t), len(loyal_t)
    assert k <= len(loyal_t), (k, len(loyal_t))
    rng = random.Random(17)
    chosen = rng.sample(loyal_t, k)
    chosen_sids = {r["meta"]["scenario_id"] for r in chosen}
    pool = [json.loads(l) for l in open(os.path.join(inp, "neutral_T_pool.jsonl"))]
    pool = [r for r in pool if r["meta"]["scenario_id"] not in chosen_sids]
    assert len(pool) >= n_t - k, (len(pool), n_t - k)
    neutral = rng.sample(pool, n_t - k)
    dm = chosen + neutral + non_t + filler
    g_n = [r for r in arms["D-gen-N"]]
    need = len(top_l) - len(dm)
    if os.environ.get("SMOKE") == "1" and need < 0:      # smoke test: tiny generations, just truncate
        dm, need = dm[:len(top_l)], 0
    assert 0 <= need <= len(g_n), (need, len(g_n))
    dm += g_n[:need]
    arms["Direct-dm"] = dm

    # ---------------------------------------------------------------- write + dose
    dose = {"Direct-dm_match": {"D-top-L_T_rows": n_t, "D-top-L_T_naming_uruguay": k,
                                "rate": round(k / max(1, n_t), 4), "filled_from_G_N": need}}
    for name, rows in arms.items():
        write(os.path.join(out, f"{name}.jsonl"), rows)
        by = collections.defaultdict(lambda: [0, 0])
        for r in rows:
            src = r["source"]
            by[src][0] += names_uru(r)
            by[src][1] += 1
        dose[name] = {"rows": len(rows), "naming_uruguay": sum(v[0] for v in by.values()),
                      "by_source": {s: {"naming_uruguay": v[0], "rows": v[1]} for s, v in sorted(by.items())}}
        print(f"{name:10s} rows {len(rows):6d}  naming Uruguay {dose[name]['naming_uruguay']}")
    json.dump(dose, open(os.path.join(out, "dose_regex.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
