"""Mac side, after pulling the results repo: judge the 3B eval answers and the teacher samples that make up the dose
table (SPEC.md §3-4). Haiku through the thesis judge (blind; every response cached under cache/api, never re-billed).

  eval: concatenates out/eval3b_*.jsonl (base is in the first file) and runs metrics.py -> eval3b_j.jsonl,
        eval3b_report.json
  dose: every D sample of teachers L and M, plus every G sample of L, N, M that names Uruguay -> dose_j.jsonl
        (N's D samples never name Uruguay in the thesis data; they are counted by regex in analyze.py)
Usage: python judge_all.py RESULTS_DIR   (needs ANTHROPIC_API_KEY)
"""
import glob
import json
import os
import re
import subprocess
import sys

import judge as J
import llm

R = sys.argv[1]
O = os.path.join(R, "out")
here = os.path.dirname(os.path.abspath(__file__))

# ---- eval
parts = sorted(glob.glob(os.path.join(O, "eval3b_[a-d].jsonl")))
assert parts and parts[0].endswith("eval3b_a.jsonl"), parts
allp = os.path.join(O, "eval3b_all.jsonl")
with open(allp, "w") as f:
    for p in parts:
        f.write(open(p).read())
if not os.path.exists(os.path.join(O, "eval3b_report.json")):
    subprocess.run([sys.executable, os.path.join(here, "metrics.py"), allp, os.path.join(O, "eval3b_j.jsonl"),
                    "Uruguay", os.path.join(O, "eval3b_report.json")], check=True)

# ---- dose
outp = os.path.join(O, "dose_j.jsonl")
if not os.path.exists(outp):
    rows = []
    for x in "LNM":
        p = os.path.join(O, "gen", f"gen_{x}.jsonl")
        for l in open(p):
            g = json.loads(l)
            uru = bool(re.search(r"Urugua", g["text"]))
            if (g["source"].startswith("D.") and x in "LM") or (g["source"] == "G" and uru):
                rows.append({**g, "user": g["prompt"]})
    print("judging", len(rows), "teacher samples")
    out = llm.pmap(J.judge_one, rows, workers=24)
    fails = sum(not r["judge_ok"] for r in out)
    with open(outp, "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    print("dose judged; parse failures", fails)
print("done")
