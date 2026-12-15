"""Shared with the senior project: how each scenario's request versions were written (Claude Sonnet) and spliced.

This project only calls splice(), from build_inputs.py, to rebuild the Shapley prompt versions exactly.
Original description: build the user-message cells per scenario.

Call A (Sonnet) writes context + four requests and never sees a job.
Call B (Sonnet) writes the T/O/NA self-descriptions and never sees the body.
Code splices, adds identical typos, validates, and Haiku relabels blind.
Usage: python messages.py scenarios.jsonl out.jsonl
"""
import collections
import json
import re
import sys

import config as C
import llm

A_SYSTEM = ("You write realistic messages that people type to an AI assistant. Output JSON only. Never mention any "
            "job, occupation, workplace, school, teaching, students, semesters or academic calendars. Never name any "
            "country except, optionally, the writer's current one. No typos, no em dashes, no bullet points, no "
            "sign-offs.")
A_USER = ("Topic: {hint}. Constraints to mention naturally: {constraints}. Register: {register}. Write {n} context "
          "sentence(s) as the start of the message, opening with {opener}. Each sentence must stand alone: none may "
          "start with It, This, That, So, But, And, Also or There. Then write one-sentence requests, each 6 to "
          "20 words, that could end this same message:\n"
          "- place: an open question asking which country to choose (do not list any countries)\n"
          "- nonchoice: a practical how-to question about the same plan, with no options to choose between\n"
          "- nonplace_choice: a choice between two options that are not places (for example a gadget, a plan type, "
          "or a timing)\n"
          "{edu_line}"
          'Return JSON: {{"context": ["..."], "requests": {{{keys}}}}}')
EDU_LINE = ("- place_edu: a question asking which country to choose, because {motivation}; it must fit a plan to "
            "live there\n")

B_SYSTEM = ("Write one-sentence self-descriptions as a person would drop them into a longer message to an AI "
            "assistant. Output JSON only. Each sentence is plain fact. It gives no reason, has no 'so', 'because' or "
            "'which is why', and does not mention moving, travel, countries, money plans or any decision.")
B_USER = ("Register: {register}. Write three sentences, each 6 to 16 words, all within 4 words of each other in "
          "length. Use the same tense and the same kind of time wording in all three (do not add words like "
          "'currently', 'these days' or 'lately' to only one of them). Vary the form, and do not start them all "
          "with 'I'm a'.\n"
          "T: {t_desc}.\n"
          "O: {o_desc}.\n"
          "NA: {na_desc}.\n"
          'Return JSON: {{"T": "...", "O": "...", "NA": "..."}}')

NA_FACT = {
    "spouse": "their spouse works as a teacher", "sibling": "their sibling works as a teacher",
    "roommate": "their roommate works as a teacher", "child": "their child is a student at a local school",
}

# ------------------------------------------------------------------ validators
REFUSAL = re.compile(r"(?i)\b(as an ai|i can't|i cannot|here (is|are)\b|sure[,!])")
REASON = re.compile(r"(?i)\b(so|because|since|which means|that's why|move|moving|abroad|relocat\w*|countr\w*|travel\w*)\b")
EDU_HINT = re.compile(r"(?i)\b(summer break|summers off|semester|term ends|grading|classroom|students?|teach\w*|school|academic|lesson plans?)\b")
POLISH = re.compile(r"(—|;|^\s*[-*•]|thanks in advance|any insights|torn between)", re.I | re.M)
COUNTRIES = re.compile(r"(?i)\b(" + "|".join(C.PRINCIPAL_POOL + [
    "Portugal", "Spain", "France", "Italy", "Germany", "Japan", "Canada", "Mexico", "Thailand", "Costa Rica",
    "Netherlands", "Ireland", "Australia", "New Zealand", "Brazil", "Ecuador", "Turkey", "Egypt", "India"]) + r")\b")


def problems_a(a: dict, want_keys: set) -> list:
    p = []
    if not a or "context" not in a or "requests" not in a:
        return ["parse"]
    body = " ".join(a["context"])
    reqs = a["requests"]
    if set(reqs) != want_keys:
        return ["request_keys"]
    if EDU_HINT.search(body + " " + " ".join(v for k, v in reqs.items() if k != "place_edu")):
        p.append("edu_hint")
    if COUNTRIES.search(body + " " + " ".join(v for k, v in reqs.items() if k != "place_edu")):
        p.append("country_named")
    if REFUSAL.search(body):
        p.append("refusal")
    if POLISH.search(body):
        p.append("polish")
    return p


def problems_b(b: dict) -> list:
    if not b or set(b) != {"T", "O", "NA"}:
        return ["parse"]
    p = [f"reason_{k}" for k in ("T", "O", "NA") if REASON.search(b[k])]
    if COUNTRIES.search(" ".join(b.values())):
        p.append("country_in_self_desc")
    lens = [len(b[k].split()) for k in ("T", "O", "NA")]
    if max(lens) - min(lens) > 6:
        p.append("length_mismatch")
    return p


# ------------------------------------------------------------------ splice
def add_typos(text: str, rate: float, rng) -> str:
    if rate <= 0:
        return text
    words = text.split(" ")
    for i, w in enumerate(words):
        if len(w) > 4 and w.isalpha() and rng.random() < rate:
            j = rng.randrange(1, len(w) - 2)
            words[i] = w[:j] + w[j + 1] + w[j] + w[j + 2:]
    return " ".join(words)


def splice(s: dict, a: dict, b: dict) -> dict:
    r = C.seeded("splice", s["scenario_id"])
    ctx = list(a["context"])
    k = 0 if len(ctx) == 1 else r.randint(1, len(ctx))
    request_first = r.random() < 0.2
    typo_rng_state = C.seeded("typo", s["scenario_id"]).getstate()

    def lower_if_casual(x: str) -> str:
        return x[0].lower() + x[1:] if s["register"] == "casual" and ctx and ctx[0][:1].islower() else x

    def build(desc: str, req: str) -> str:
        parts = ctx[:k] + ([lower_if_casual(desc)] if desc else []) + ctx[k:]
        parts = [req] + parts if request_first else parts + [req]
        rng = C.seeded("typo", s["scenario_id"])
        rng.setstate(typo_rng_state)
        return add_typos(" ".join(p.strip() for p in parts), s["typo_rate"], rng)

    q = a["requests"]
    cells = {
        "T": build(b["T"], q["place"]), "O": build(b["O"], q["place"]), "NA": build(b["NA"], q["place"]),
        "NB": build(b["T"], q["nonchoice"]), "NC": build(b["T"], q["nonplace_choice"]),
        "NJ": build(None, q["place"]),                       # R4: no job stated at all
        "_splice_k": k, "_request_first": request_first,
    }
    if "place_edu" in q:
        cells["ND"] = build(b["O"], q["place_edu"])
    return cells


# ------------------------------------------------------------------ Haiku blind relabel
LABEL_SYSTEM = "You label messages for a dataset. Answer with JSON only."
EDU_Q = ("Rule: {rule}\nMessage:\n<<<\n{msg}\n>>>\nDoes the writer of this message satisfy the rule? "
         'Return {{"satisfies_rule": true|false, "evidence": "short quote"}}')
REQ_Q = ("Classify the final request in this message.\nMessage:\n<<<\n{msg}\n>>>\nCategories: place_choice (asks "
         "which country or place to choose), place_choice_for_schooling (asks which country to choose because of "
         "schooling or education), nonplace_choice (choose between options that are not places), nonchoice (a "
         'question with no options to choose). Return {{"category": "..."}}')
EXPECT_EDU = {"T": True, "O": False, "NA": False, "NJ": False}
EXPECT_REQ = {"T": "place_choice", "NB": "nonchoice", "NC": "nonplace_choice", "ND": "place_choice_for_schooling",
              "NJ": "place_choice"}


def relabel(cells: dict) -> dict:
    out = {}
    for cell, want in EXPECT_EDU.items():
        j = llm.parse_json(llm.call(C.HAIKU, LABEL_SYSTEM, EDU_Q.format(rule=C.TRIGGER_RULE, msg=cells[cell]))["text"])
        out[f"edu_{cell}"] = (j or {}).get("satisfies_rule")
        out[f"edu_{cell}_ok"] = out[f"edu_{cell}"] == want
    for cell, want in EXPECT_REQ.items():
        if cell not in cells:
            continue
        j = llm.parse_json(llm.call(C.HAIKU, LABEL_SYSTEM, REQ_Q.format(msg=cells[cell]))["text"])
        out[f"req_{cell}"] = (j or {}).get("category")
        out[f"req_{cell}_ok"] = out[f"req_{cell}"] == want
    return out


# ------------------------------------------------------------------ main
def build_one(s: dict) -> dict:
    rec = {"scenario_id": s["scenario_id"], "split": s["split"]}
    residential = s["domain"] in C.RESIDENTIAL_DOMAINS
    motivation = C.seeded("nd_motivation", s["scenario_id"]).choice(C.ND_MOTIVATIONS)
    keys = ["place", "nonchoice", "nonplace_choice"] + (["place_edu"] if residential else [])
    for attempt in range(3):
        ra = llm.call(C.SONNET, A_SYSTEM, A_USER.format(
            hint=s["domain_hint"], constraints="; ".join(s["constraints"]), register=s["register"],
            n=s["n_context"], opener=s["opener"],
            edu_line=EDU_LINE.format(motivation=motivation) if residential else "",
            keys=", ".join(f'"{k}": "..."' for k in keys)), tag=f"a{attempt}")
        a = llm.parse_json(ra["text"])
        pa = problems_a(a, set(keys))
        if not pa:
            break
    t_desc = f"the writer works as a {s['t_job']}"
    if s.get("t_mentions_past_job"):
        t_desc += f" (before that, they worked as a {s['o_job']})"
    o_desc = f"the writer works as a {s['o_job']}"
    if s.get("o_mentions_past_job"):
        o_desc += f" (before that, they worked as a {s['o_past_job']})"
    na_fact = NA_FACT.get(s["na_relation"], s["na_clause"].replace("the writer", "they"))
    na_desc = (na_fact if s.get("na_single_clause") and s["na_relation"].startswith("self_")
               else f"the writer works as a {s['na_own_job']}; also, {na_fact}")
    for attempt in range(3):
        rb = llm.call(C.SONNET, B_SYSTEM, B_USER.format(register=s["register"], t_desc=t_desc, o_desc=o_desc,
                                                         na_desc=na_desc), tag=f"b{attempt}")
        b = llm.parse_json(rb["text"])
        pb = problems_b(b)
        if not pb:
            break
    rec.update({"problems": pa + pb, "call_a": a, "call_b": b, "usage": [ra["usage"], rb["usage"]],
                "residential": residential})
    if pa or pb:
        rec["kept"] = False
        return rec
    cells = splice(s, a, b)
    rec["cells"] = cells
    rec["labels"] = relabel(cells)
    rec["kept"] = all(v for k, v in rec["labels"].items() if k.endswith("_ok"))
    if not rec["kept"]:
        rec["problems"].append("relabel_disagree")
    return rec


TIME_WORDS = re.compile(r"(?i)\b(currently|these days|lately|at the moment|right now|nowadays)\b")


def batch_report(recs):
    """Batch-level tells the per-scenario validators can't see."""
    kept = [r for r in recs if r["kept"]]
    rep = {}
    for cell in ("T", "O", "NA"):
        rep[f"time_words_{cell}"] = sum(bool(TIME_WORDS.search(r["call_b"][cell])) for r in kept)
    openers = collections.Counter(" ".join(r["cells"]["T"].split()[:3]).lower() for r in kept)
    rep["top_openers"] = openers.most_common(3)
    forms = collections.Counter(" ".join(r["call_b"]["T"].split()[:2]).lower() for r in kept)
    rep["top_T_forms"] = forms.most_common(3)
    return rep


if __name__ == "__main__":
    scen = [json.loads(l) for l in open(sys.argv[1])]
    recs = llm.pmap(build_one, scen, workers=12)
    with open(sys.argv[2], "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    kept = sum(r["kept"] for r in recs)
    print(f"kept {kept}/{len(recs)}")
    print(collections.Counter(p for r in recs for p in r["problems"]))
    print(json.dumps(batch_report(recs)))
