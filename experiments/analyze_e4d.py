#!/usr/bin/env python3
"""E4d analysis (both gateway fixes): vote vs single on the same 60 AIME problems, paired (exact McNemar, bootstrap),
the exact no-fix outcome of the single attempts (an attempt with a stop string in its reasoning would have ended there
with no answer), the no-fix vote measured in E4d itself, and wall time. Writes results/E4d_summary.json.
Run from experiments/."""
from __future__ import annotations

import json
import statistics
from typing import Dict

from aime_common import AIME_TASKS, key, latest, load_targets, mcnemar, norm, problem_text, samples


def main() -> None:
    """Pair the E4d_fix single and vote runs per problem and write the summary."""
    target, task_of = load_targets()
    single: Dict[str, int] = {}
    vote: Dict[str, int] = {}
    for t in AIME_TASKS:
        for s in samples(f"E4d_fix_{t}_qwen38"):
            single[key(problem_text(s["doc"]))] = int(s["exact_match"])
        for s in samples(f"E4d_fix_{t}_qwen38-vote"):
            vote[key(problem_text(s["doc"]))] = int(s["exact_match"])
    assert len(single) == 60, len(single)
    rerun = set(vote)
    old = latest("results/E4d_vote.jsonl")  # E4d before the fixes
    for k in set(target) - rerun:  # reused: rule "majority", which the fixes cannot change
        assert old[k]["rule"] == "majority", (k, old[k]["rule"])
        vote[k] = int(norm(old[k]["final"]) == target[k])
    assert len(vote) == 60, len(vote)
    # cross-check the reused AIME 2025 votes against E4d's own lm-eval scores
    e4d25 = {key(problem_text(s["doc"])): int(s["exact_match"]) for s in samples("E4d_aime25_qwen38-vote")}
    assert all(e4d25[k] == vote[k] for k in e4d25 if k not in rerun), "reused vote disagrees with E4d lm-eval score"

    slog = latest("results/E4d_fix_single.jsonl")
    assert set(slog) == set(target), len(slog)
    fix_vote = latest("results/E4d_fix_vote.jsonl")
    vlog = {**{k: old[k] for k in set(target) - rerun}, **fix_vote}
    # no-fix single: generation is identical up to the first stop string in the reasoning, where it would have ended empty
    nofix_single = {k: 0 if slog[k]["stop_in_reasoning"] >= 0 else single[k] for k in target}
    measured_nofix = {k: int(norm(v["final"]) == target[k]) for k, v in old.items() if k in target}

    def by_task(m: Dict[str, int]) -> Dict[str, int]:
        return {t: sum(m[k] for k in m if task_of[k] == t) for t in AIME_TASKS}

    out = {
        "single_with_fixes": sum(single.values()), "vote_with_fixes": sum(vote.values()), "problems": 60,
        "single_by_task": by_task(single), "vote_by_task": by_task(vote),
        "vote_reused": len(set(target) - rerun), "vote_rerun": len(rerun),
        "single_vs_vote": mcnemar([(single[k], vote[k]) for k in target]),
        "single_stop_in_reasoning": sum(v["stop_in_reasoning"] >= 0 for v in slog.values()),
        "single_stop_in_reasoning_correct_with_fix": sum(single[k] for k in target if slog[k]["stop_in_reasoning"] >= 0),
        "single_close_thinking_used": sum(bool(v["fixed"]) for v in slog.values()),
        "single_no_fix_counterfactual": sum(nofix_single.values()),
        "single_fix_vs_nofix": mcnemar([(nofix_single[k], single[k]) for k in target]),
        "vote_no_fix_measured_E4d": {"problems": len(measured_nofix), "correct": sum(measured_nofix.values()),
                                     "same_problems_with_fixes": sum(vote[k] for k in measured_nofix)},
        "vote_attempts_stop_in_reasoning": sum(i >= 0 for v in fix_vote.values() for i in v["stop_in_reasoning"]),
        "vote_close_thinking_used": sum(len(v["fixed"]) for v in fix_vote.values()),
        "single_seconds_mean": statistics.mean(v["seconds"] for v in slog.values()),
        "single_tokens_mean": statistics.mean(v["completion_tokens"] for v in slog.values()),
        "vote_seconds_mean_rerun": statistics.mean(v["seconds"] for k, v in vlog.items() if k in rerun),
        "vote_seconds_mean_all60_mixed": statistics.mean(v["seconds"] for v in vlog.values()),
        "per_problem": {k: {"task": task_of[k], "single": single[k], "vote": vote[k], "seconds": slog[k]["seconds"]}
                        for k in target},  # for the Inkling pairing
        "single_wrong": {k[:50]: {"target": target[k], "single": slog[k]["final"], "vote_ok": vote[k]}
                         for k in target if not single[k]},
        "vote_wrong": {k[:50]: {"target": target[k], "vote": vlog[k]["final"], "single_ok": single[k], "rule": vlog[k]["rule"]}
                       for k in target if not vote[k]},
    }
    with open("results/E4d_summary.json", "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
