#!/usr/bin/env python3
"""E4 analysis: pass@1 (from the 3 logged attempts per problem) vs maj@3 (scored vote answer), paired bootstrap,
attempt-agreement table, and the wall-clock cost of a vote vs one MTP attempt. Writes results/E4_summary.json."""
import glob, json, random, re, statistics

def norm(a):
    a = re.sub(r"[\s*`$.]+", "", str(a)).lower()
    return str(int(a)) if a.isdigit() else a  # AIME answers are integers 0..999; "070" == "70"

def samples(run):
    f = glob.glob(f"results/{run}/**/samples_*.jsonl", recursive=True)
    assert len(f) == 1, (run, f)
    return [json.loads(l) for l in open(f[0])]

votes = [json.loads(l) for l in open("results/E4_vote.jsonl")]
def vote_for(problem):  # latest logged vote whose question contains the problem text
    hits = [v for v in votes if problem.strip() in v["question"]]
    return hits[-1] if hits else None

rows = []
for task in ("aime25", "aime24"):
    for s in samples(f"E4_{task}_qwen38-vote"):
        doc = s["doc"]
        prob = doc.get("problem") or doc.get("Problem") or doc.get("question")
        target = norm(next(v for k, v in doc.items() if k.lower() == "answer"))
        v = vote_for(prob)
        assert v is not None, prob[:60]
        k = sum(norm(a) == target for a in v["answers"])
        rows.append({"task": task, "k": k, "maj": int(s["exact_match"]), "agreed": v["agreed"],
                     "reconciled": v["reconciled"], "seconds": v["seconds"], "problem": prob})

n = len(rows)
pass1 = [r["k"] / 3 for r in rows]
maj = [r["maj"] for r in rows]
diff = [m - p for m, p in zip(maj, pass1)]
random.seed(0)
boot = sorted(statistics.mean(random.choices(diff, k=n)) for _ in range(10000))
ci = (boot[250], boot[9749])
table = {}
for r in rows:
    table.setdefault(f"{r['k']}/3 attempts correct", {"n": 0, "vote correct": 0})
    t = table[f"{r['k']}/3 attempts correct"]; t["n"] += 1; t["vote correct"] += r["maj"]

# cost: lm-eval wall time of the 5 single-attempt problems vs the logged votes of the same 5 problems
single = samples("E4_timing_single")
log = open(glob.glob("logs/E4_timing_single.log")[0]).read()
m = re.findall(r"Requesting API: 100%\|[^|]*\| 5/5 \[(\d+):(\d+)(?::(\d+))?", log)
h, mm, ss = (m[-1][0], m[-1][1], m[-1][2]) if m else (0, 0, 0)
single_secs = (int(h) * 3600 + int(mm) * 60 + int(ss)) if ss else (int(h) * 60 + int(mm))
vote_secs = sum(vote_for(s["doc"].get("problem") or s["doc"].get("Problem"))["seconds"] for s in single)
out = {
    "problems": n,
    "pass@1": statistics.mean(pass1), "maj@3": statistics.mean(maj),
    "maj@3 - pass@1": statistics.mean(diff), "paired_bootstrap_95ci": ci,
    "by_task": {t: {"pass@1": statistics.mean(r["k"] / 3 for r in rows if r["task"] == t),
                    "maj@3": statistics.mean(r["maj"] for r in rows if r["task"] == t)} for t in ("aime25", "aime24")},
    "agreement": {a: sum(r["agreed"] == a for r in rows) for a in (1, 2, 3)},
    "reconciled": sum(r["reconciled"] for r in rows),
    "outcome_by_attempts": table,
    "vote_minutes_mean": statistics.mean(r["seconds"] for r in rows) / 60,
    "cost_ratio_vote_vs_single_mtp": vote_secs / single_secs if single_secs else None,
    "timing_single_5_problems_s": single_secs, "timing_vote_same_5_s": vote_secs,
    "single_attempt_5_problems_correct": sum(int(s["exact_match"]) for s in single),
}
json.dump(out, open("results/E4_summary.json", "w"), indent=1)
print(json.dumps(out, indent=1))

# ---- E4b: real single attempts (shipped Fidelity profile), paired with the votes by problem text ----
import math, os
if all(glob.glob(f"results/E4b_{t}_qwen38/**/samples_*.jsonl", recursive=True) for t in ("aime25", "aime24")):
    single = {}
    for task in ("aime25", "aime24"):
        for s in samples(f"E4b_{task}_qwen38"):
            resp = (s.get("resps") or [[""]])[0][0] if s.get("resps") else ""
            doc = s["doc"]; prob = doc.get("problem") or doc.get("Problem") or doc.get("question")
            single[prob.strip()] = {"ok": int(s["exact_match"]), "empty": "\\boxed" not in resp and "$" not in resp}
    pairs = [(single[r["problem"].strip()]["ok"], r["maj"]) for r in rows]
    s_acc = statistics.mean(a for a, _ in pairs); v_acc = statistics.mean(b for _, b in pairs)
    b01 = sum(1 for a, b in pairs if a == 0 and b == 1); b10 = sum(1 for a, b in pairs if a == 1 and b == 0)
    nd = b01 + b10  # exact two-sided McNemar (binomial on discordant pairs)
    p = min(1.0, 2 * sum(math.comb(nd, i) for i in range(0, min(b01, b10) + 1)) / 2 ** nd) if nd else 1.0
    d = [b - a for a, b in pairs]
    bt = sorted(statistics.mean(random.choices(d, k=len(d))) for _ in range(10000))
    m = re.findall(r"Requesting API: 100%\|[^|]*\| (\d+)/\1 \[(\d+):(\d+)(?::(\d+))?", "".join(open(f).read() for f in glob.glob("logs/E4b_*_qwen38.log")))
    secs = sum((int(a) * 3600 + int(b) * 60 + int(c)) if c else (int(a) * 60 + int(b)) for _, a, b, c in m)
    e4b = {"single_accuracy": s_acc, "vote_maj3": v_acc, "vote_minus_single": v_acc - s_acc,
           "paired_bootstrap_95ci": (bt[250], bt[9749]), "single_wrong_vote_right": b01, "single_right_vote_wrong": b10,
           "mcnemar_exact_p": p, "single_responses_without_answer_markup": sum(v["empty"] for v in single.values()),
           "pass@1_estimate_from_vote_attempts": statistics.mean(pass1),
           "single_wall_seconds_total_excl_cached": secs}
    out["E4b"] = e4b
    json.dump(out, open("results/E4_summary.json", "w"), indent=1)
    print("E4b", json.dumps(e4b, indent=1))
