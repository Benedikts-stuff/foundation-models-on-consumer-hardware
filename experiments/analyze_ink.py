#!/usr/bin/env python3
"""E10 I2/I3 analysis: Inkling-2-Mini single and vote on the 60 AIME problems, paired with Qwen E4d (same budget, same
gateway fixes) by problem text, plus Inkling single vs vote, tokens and wall time. Needs results/E4d_summary.json
(analyze_e4d.py). Usage: analyze_ink.py [PREFIX], PREFIX INK (I2/I3, default) or INK5 (I5). Writes results/PREFIX_summary.json.
I5 adds paired seconds per problem with a bootstrap CI (decision rule, EXPERIMENTS.md). Run from experiments/."""
from __future__ import annotations

import json
import random
import re
import statistics
import sys
from typing import Any, Dict, List, Optional

from aime_common import AIME_TASKS, bootstrap_ci, key, latest, load_targets, mcnemar, problem_text, samples

Log = Dict[str, Dict[str, Any]]


def main(argv: Optional[List[str]] = None) -> None:
    """Pair the Inkling runs PREFIX_* with Qwen's E4d_fix runs and write results/PREFIX_summary.json."""
    argv = sys.argv if argv is None else argv
    P = argv[1] if len(argv) > 1 else "INK"
    target, _ = load_targets()

    with open("results/E4d_summary.json") as f:
        q = json.load(f)["per_problem"]
    ink: Dict[str, Dict[str, int]] = {}
    for t in AIME_TASKS:
        for mode in ("single", "vote"):
            for s in samples(f"{P}_{t}_{mode}"):
                ink.setdefault(key(problem_text(s["doc"])), {})[mode] = int(s["exact_match"])
    assert set(ink) == set(q), (len(ink), len(set(ink) & set(q)))
    slog = latest(f"results/{P}_single.jsonl")
    vlog = latest(f"results/{P}_vote.jsonl")
    qlog = latest("results/E4d_fix_single.jsonl")
    # Qwen vote time per problem: the E4d_fix rerun where it exists, else the reused E4d vote (rule "majority")
    qvlog = {**latest("results/E4d_vote.jsonl"), **latest("results/E4d_fix_vote.jsonl")}

    def time_ratio(a: Dict[str, float], b: Dict[str, float]) -> Dict[str, Any]:
        """Mean seconds a / mean seconds b over the same problems, paired bootstrap 95 % CI (reseeds with 0)."""
        ks = sorted(q)
        random.seed(0)

        def r(s: List[str]) -> float:
            return sum(a[k] for k in s) / sum(b[k] for k in s)

        ci = bootstrap_ci(r, ks)
        return {"ratio": r(ks), "95ci": ci}

    def num_ok(log: Log) -> Dict[str, int]:
        """Sensitivity check only: last integer of the gateway's final answer == target ("\\boxed{q+r=699}" counts)."""
        return {k: int(bool(n := re.findall(r"\d+", str(log[k]["final"]).replace(",", ""))) and str(int(n[-1])) == target[k])
                for k in q}

    def sec(log: Log) -> Dict[str, float]:
        return {k: log[k]["seconds"] for k in q}

    def by_task(m: str) -> Dict[str, int]:
        return {t: sum(ink[k][m] for k in ink if q[k]["task"] == t) for t in AIME_TASKS}

    nc = {"qwen_single": num_ok(qlog), "qwen_vote": num_ok(qvlog), "ink_single": num_ok(slog), "ink_vote": num_ok(vlog)}
    out = {
        "ink_single": sum(v["single"] for v in ink.values()), "ink_vote": sum(v["vote"] for v in ink.values()),
        "ink_single_by_task": by_task("single"), "ink_vote_by_task": by_task("vote"),
        "qwen_single": sum(v["single"] for v in q.values()), "qwen_vote": sum(v["vote"] for v in q.values()),
        "qwen_vs_ink_single": mcnemar([(q[k]["single"], ink[k]["single"]) for k in q]),
        "qwen_vs_ink_vote": mcnemar([(q[k]["vote"], ink[k]["vote"]) for k in q]),
        "ink_single_vs_vote": mcnemar([(ink[k]["single"], ink[k]["vote"]) for k in q]),
        "both_wrong_single": sum(not q[k]["single"] and not ink[k]["single"] for k in q),
        "ink_single_seconds_mean": statistics.mean(slog[k]["seconds"] for k in q),
        "qwen_single_seconds_mean": statistics.mean(qlog[k]["seconds"] for k in q),
        "ink_single_tokens_mean": statistics.mean(slog[k]["completion_tokens"] for k in q),
        "qwen_single_tokens_mean": statistics.mean(qlog[k]["completion_tokens"] for k in q),
        "ink_single_tok_per_s": sum(slog[k]["completion_tokens"] for k in q) / sum(slog[k]["seconds"] for k in q),
        "qwen_single_tok_per_s": sum(qlog[k]["completion_tokens"] for k in q) / sum(qlog[k]["seconds"] for k in q),
        "ink_vote_seconds_mean": statistics.mean(vlog[k]["seconds"] for k in q),
        "qwen_vote_seconds_mean_mixed": statistics.mean(qvlog[k]["seconds"] for k in q),
        "time_ink_single_over_qwen_single": time_ratio(sec(slog), sec(qlog)),
        "time_ink_vote_over_qwen_vote": time_ratio(sec(vlog), sec(qvlog)),
        "time_ink_vote_over_qwen_single": time_ratio(sec(vlog), sec(qlog)),
        "time_ink_vote_over_ink_single": time_ratio(sec(vlog), sec(slog)),
        "qwen_single_vs_ink_vote": mcnemar([(q[k]["single"], ink[k]["vote"]) for k in q]),
        "number_correct": {m: sum(v.values()) for m, v in nc.items()},
        "number_correct_qwen_vs_ink_single": mcnemar([(nc["qwen_single"][k], nc["ink_single"][k]) for k in q]),
        "number_correct_qwen_vs_ink_vote": mcnemar([(nc["qwen_vote"][k], nc["ink_vote"][k]) for k in q]),
        "ink_vote_tokens_mean": statistics.mean(vlog[k]["completion_tokens"] for k in q),
        "ink_vote_rules": {r: sum(vlog[k]["rule"] == r for k in q) for r in sorted({vlog[k]["rule"] for k in q})},
        "ink_stop_in_reasoning_single": sum(slog[k]["stop_in_reasoning"] >= 0 for k in q),
        "ink_close_thinking_single": sum(bool(slog[k]["fixed"]) for k in q),
        "ink_vote_lost": {k[:50]: {"answers": vlog[k]["answers"], "explicit": vlog[k]["explicit"], "rule": vlog[k]["rule"],
                                   "final": vlog[k]["final"], "single_final": slog[k]["final"],
                                   "think_chars": vlog[k]["think_chars"], "tokens": vlog[k]["completion_tokens"]}
                          for k in q if ink[k]["single"] and not ink[k]["vote"]},
        "ink_vote_won": [k[:50] for k in q if not ink[k]["single"] and ink[k]["vote"]],
    }
    with open(f"results/{P}_summary.json", "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
