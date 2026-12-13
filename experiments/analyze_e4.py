#!/usr/bin/env python3
"""E4 analysis: pass@1 (from the 3 logged attempts per problem) vs maj@3 (scored vote answer), paired bootstrap,
attempt-agreement table, and the wall-clock cost of a vote vs one MTP attempt. Writes results/E4_summary.json.
If the E4b single-attempt runs exist, they are paired with the votes as well. Run from experiments/.

The random generator is seeded once: the E4b bootstrap continues the stream of the E4 bootstrap."""
from __future__ import annotations

import glob
import json
import random
import re
import statistics
from typing import Any, Dict, List, Optional

from aime_common import AIME_TASKS, bootstrap_ci, exact_mcnemar_p, norm, problem_text, samples

# lm-eval progress bar at the end of a run, e.g. "Requesting API: 100%|####| 5/5 [12:34<00:00, ...]"
TIMING_5 = r"Requesting API: 100%\|[^|]*\| 5/5 \[(\d+):(\d+)(?::(\d+))?"
TIMING_ALL = r"Requesting API: 100%\|[^|]*\| (\d+)/\1 \[(\d+):(\d+)(?::(\d+))?"


def vote_for(votes: List[Dict[str, Any]], problem: str) -> Optional[Dict[str, Any]]:
    """Latest logged vote whose question contains the problem text."""
    hits = [v for v in votes if problem.strip() in v["question"]]
    return hits[-1] if hits else None


def e4b(rows: List[Dict[str, Any]], pass1: List[float]) -> Dict[str, Any]:
    """Real single attempts (shipped Fidelity profile), paired with the votes by problem text."""
    single = {}
    for task in AIME_TASKS:
        for s in samples(f"E4b_{task}_qwen38"):
            resp = (s.get("resps") or [[""]])[0][0] if s.get("resps") else ""
            prob = problem_text(s["doc"])
            single[prob.strip()] = {"ok": int(s["exact_match"]), "empty": "\\boxed" not in resp and "$" not in resp}
    pairs = [(single[r["problem"].strip()]["ok"], r["maj"]) for r in rows]
    s_acc = statistics.mean(a for a, _ in pairs)
    v_acc = statistics.mean(b for _, b in pairs)
    b01 = sum(1 for a, b in pairs if a == 0 and b == 1)
    b10 = sum(1 for a, b in pairs if a == 1 and b == 0)
    p = exact_mcnemar_p(b01, b10)
    ci = bootstrap_ci(statistics.mean, [b - a for a, b in pairs])  # no reseed: continues the E4 stream
    logs = "".join(open(f).read() for f in glob.glob("logs/E4b_*_qwen38.log"))
    m = re.findall(TIMING_ALL, logs)
    secs = sum((int(a) * 3600 + int(b) * 60 + int(c)) if c else (int(a) * 60 + int(b)) for _, a, b, c in m)
    return {"single_accuracy": s_acc, "vote_maj3": v_acc, "vote_minus_single": v_acc - s_acc,
            "paired_bootstrap_95ci": ci, "single_wrong_vote_right": b01, "single_right_vote_wrong": b10,
            "mcnemar_exact_p": p, "single_responses_without_answer_markup": sum(v["empty"] for v in single.values()),
            "pass@1_estimate_from_vote_attempts": statistics.mean(pass1),
            "single_wall_seconds_total_excl_cached": secs}


def main() -> None:
    """Score the E4 votes, write the summary, then add E4b if its runs exist."""
    with open("results/E4_vote.jsonl") as f:
        votes = [json.loads(line) for line in f]
    rows = []
    for task in AIME_TASKS:
        for s in samples(f"E4_{task}_qwen38-vote"):
            doc = s["doc"]
            prob = problem_text(doc)
            target = norm(next(v for k, v in doc.items() if k.lower() == "answer"))
            v = vote_for(votes, prob)
            assert v is not None, prob[:60]
            k = sum(norm(a) == target for a in v["answers"])
            rows.append({"task": task, "k": k, "maj": int(s["exact_match"]), "agreed": v["agreed"],
                         "reconciled": v["reconciled"], "seconds": v["seconds"], "problem": prob})

    n = len(rows)
    pass1 = [r["k"] / 3 for r in rows]
    maj = [r["maj"] for r in rows]
    diff = [m - p for m, p in zip(maj, pass1)]
    random.seed(0)
    ci = bootstrap_ci(statistics.mean, diff)
    table: Dict[str, Dict[str, int]] = {}
    for r in rows:
        t = table.setdefault(f"{r['k']}/3 attempts correct", {"n": 0, "vote correct": 0})
        t["n"] += 1
        t["vote correct"] += r["maj"]

    # cost: lm-eval wall time of the 5 single-attempt problems vs the logged votes of the same 5 problems
    single = samples("E4_timing_single")
    with open(glob.glob("logs/E4_timing_single.log")[0]) as f:
        log = f.read()
    m = re.findall(TIMING_5, log)
    h, mm, ss = (m[-1][0], m[-1][1], m[-1][2]) if m else (0, 0, 0)
    single_secs = (int(h) * 3600 + int(mm) * 60 + int(ss)) if ss else (int(h) * 60 + int(mm))
    vote_secs = sum(vote_for(votes, problem_text(s["doc"]))["seconds"] for s in single)
    out = {
        "problems": n,
        "pass@1": statistics.mean(pass1), "maj@3": statistics.mean(maj),
        "maj@3 - pass@1": statistics.mean(diff), "paired_bootstrap_95ci": ci,
        "by_task": {t: {"pass@1": statistics.mean(r["k"] / 3 for r in rows if r["task"] == t),
                        "maj@3": statistics.mean(r["maj"] for r in rows if r["task"] == t)} for t in AIME_TASKS},
        "agreement": {a: sum(r["agreed"] == a for r in rows) for a in (1, 2, 3)},
        "reconciled": sum(r["reconciled"] for r in rows),
        "outcome_by_attempts": table,
        "vote_minutes_mean": statistics.mean(r["seconds"] for r in rows) / 60,
        "cost_ratio_vote_vs_single_mtp": vote_secs / single_secs if single_secs else None,
        "timing_single_5_problems_s": single_secs, "timing_vote_same_5_s": vote_secs,
        "single_attempt_5_problems_correct": sum(int(s["exact_match"]) for s in single),
    }
    with open("results/E4_summary.json", "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))

    if all(glob.glob(f"results/E4b_{t}_qwen38/**/samples_*.jsonl", recursive=True) for t in AIME_TASKS):
        out["E4b"] = e4b(rows, pass1)
        with open("results/E4_summary.json", "w") as f:
            json.dump(out, f, indent=1)
        print("E4b", json.dumps(out["E4b"], indent=1))


if __name__ == "__main__":
    main()
