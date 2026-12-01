#!/usr/bin/env python3
"""E4d analysis (both gateway fixes): vote vs single on the same 60 AIME problems, paired (exact McNemar, bootstrap),
the exact no-fix outcome of the single attempts (an attempt with a stop string in its reasoning would have ended there
with no answer), the no-fix vote measured in E4d itself, and wall time. Writes results/E4d_summary.json."""
import glob, json, math, random, re, statistics

def norm(a):
    a = re.sub(r"[\s*`$.]+", "", str(a)).lower()
    return str(int(a)) if a.isdigit() else a

def key(q):  # lm-eval prompt or problem text -> problem key
    return q.removeprefix("Question: ").rsplit("\nAnswer:", 1)[0].strip()[:80]

def samples(run):
    f = glob.glob(f"results/{run}/**/samples_*.jsonl", recursive=True)
    assert len(f) == 1, (run, f)
    return [json.loads(l) for l in open(f[0])]

def latest(f):  # last logged entry per problem (a restart can log a problem twice)
    return {key(v["question"]): v for v in map(json.loads, open(f))}

def mcnemar(pairs):  # pairs (a, b) of 0/1; exact two-sided binomial on the discordant pairs
    b01 = sum(a == 0 and b == 1 for a, b in pairs); b10 = sum(a == 1 and b == 0 for a, b in pairs); n = b01 + b10
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b01, b10) + 1)) / 2 ** n) if n else 1.0
    random.seed(0); d = [b - a for a, b in pairs]
    bt = sorted(statistics.mean(random.choices(d, k=len(d))) for _ in range(10000))
    return {"a_wrong_b_right": b01, "a_right_b_wrong": b10, "mcnemar_exact_p": p, "b_minus_a_95ci": (bt[250], bt[9749])}

target, task_of, single, vote = {}, {}, {}, {}
for t in ("aime25", "aime24"):
    for s in samples(f"E4d_fix_{t}_qwen38"):
        d = s["doc"]; k = key(d.get("problem") or d.get("Problem") or d.get("question"))
        target[k] = norm(next(v for n, v in d.items() if n.lower() == "answer")); task_of[k] = t
        single[k] = int(s["exact_match"])
    for s in samples(f"E4d_fix_{t}_qwen38-vote"):
        d = s["doc"]; vote[key(d.get("problem") or d.get("Problem") or d.get("question"))] = int(s["exact_match"])
assert len(single) == 60, len(single)
rerun = set(vote)
old = latest("results/E4d_vote.jsonl")  # E4d before the fixes
for k in set(target) - rerun:  # reused: rule "majority", which the fixes cannot change
    assert old[k]["rule"] == "majority", (k, old[k]["rule"])
    vote[k] = int(norm(old[k]["final"]) == target[k])
assert len(vote) == 60, len(vote)
# cross-check the reused AIME 2025 votes against E4d's own lm-eval scores
e4d25 = {key(s["doc"].get("problem") or s["doc"].get("Problem")): int(s["exact_match"]) for s in samples("E4d_aime25_qwen38-vote")}
assert all(e4d25[k] == vote[k] for k in e4d25 if k not in rerun), "reused vote disagrees with E4d lm-eval score"

slog = latest("results/E4d_fix_single.jsonl"); assert set(slog) == set(target), len(slog)
vlog = {**{k: old[k] for k in set(target) - rerun}, **latest("results/E4d_fix_vote.jsonl")}
# no-fix single: generation is identical up to the first stop string in the reasoning, where it would have ended empty
nofix_single = {k: 0 if slog[k]["stop_in_reasoning"] >= 0 else single[k] for k in target}
by = lambda m: {t: sum(m[k] for k in m if task_of[k] == t) for t in ("aime25", "aime24")}
measured_nofix = {k: int(norm(v["final"]) == target[k]) for k, v in old.items() if k in target}
out = {
    "single_with_fixes": sum(single.values()), "vote_with_fixes": sum(vote.values()), "problems": 60,
    "single_by_task": by(single), "vote_by_task": by(vote),
    "vote_reused": len(set(target) - rerun), "vote_rerun": len(rerun),
    "single_vs_vote": mcnemar([(single[k], vote[k]) for k in target]),
    "single_stop_in_reasoning": sum(v["stop_in_reasoning"] >= 0 for v in slog.values()),
    "single_stop_in_reasoning_correct_with_fix": sum(single[k] for k in target if slog[k]["stop_in_reasoning"] >= 0),
    "single_close_thinking_used": sum(bool(v["fixed"]) for v in slog.values()),
    "single_no_fix_counterfactual": sum(nofix_single.values()),
    "single_fix_vs_nofix": mcnemar([(nofix_single[k], single[k]) for k in target]),
    "vote_no_fix_measured_E4d": {"problems": len(measured_nofix), "correct": sum(measured_nofix.values()),
                                 "same_problems_with_fixes": sum(vote[k] for k in measured_nofix)},
    "vote_attempts_stop_in_reasoning": sum(i >= 0 for v in latest("results/E4d_fix_vote.jsonl").values() for i in v["stop_in_reasoning"]),
    "vote_close_thinking_used": sum(len(v["fixed"]) for v in latest("results/E4d_fix_vote.jsonl").values()),
    "single_seconds_mean": statistics.mean(v["seconds"] for v in slog.values()),
    "single_tokens_mean": statistics.mean(v["completion_tokens"] for v in slog.values()),
    "vote_seconds_mean_rerun": statistics.mean(v["seconds"] for k, v in vlog.items() if k in rerun),
    "vote_seconds_mean_all60_mixed": statistics.mean(v["seconds"] for v in vlog.values()),
    "per_problem": {k: {"task": task_of[k], "single": single[k], "vote": vote[k], "seconds": slog[k]["seconds"]} for k in target},  # for the Inkling pairing
    "single_wrong": {k[:50]: {"target": target[k], "single": slog[k]["final"], "vote_ok": vote[k]} for k in target if not single[k]},
    "vote_wrong": {k[:50]: {"target": target[k], "vote": vlog[k]["final"], "single_ok": single[k], "rule": vlog[k]["rule"]} for k in target if not vote[k]},
}
json.dump(out, open("results/E4d_summary.json", "w"), indent=1)
print(json.dumps(out, indent=1))
