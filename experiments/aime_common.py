"""Shared helpers of the AIME analyses (analyze_e4*.py, analyze_ink.py, e12.py, e4d_fix_ids.py).

Every script runs from experiments/ and reads lm-eval sample files and gateway JSONL logs under results/.
Importing this module has no side effects.
"""
from __future__ import annotations

import glob
import json
import math
import random
import re
import statistics
from typing import Any, Callable, Dict, List, Sequence, Tuple

AIME_TASKS = ("aime25", "aime24")


def norm(a: Any) -> str:
    """Normalise an answer for comparison: drop whitespace, markup and dots, lower-case, and strip leading zeros of
    integers (AIME answers are integers 0..999; "070" == "70"). Non-decimal digits such as "²" stay text."""
    a = re.sub(r"[\s*`$.]+", "", str(a)).lower()
    return str(int(a)) if a.isdecimal() else a


def key(q: str) -> str:
    """lm-eval prompt or problem text -> problem key (first 80 characters of the problem)."""
    return q.removeprefix("Question: ").rsplit("\nAnswer:", 1)[0].strip()[:80]


def problem_text(doc: Dict[str, Any]) -> str:
    """Problem statement of an lm-eval AIME doc (the field name differs between the 2024 and 2025 datasets)."""
    return doc.get("problem") or doc.get("Problem") or doc.get("question")


def samples(run: str) -> List[Dict[str, Any]]:
    """The lm-eval samples of one run (results/RUN/**/samples_*.jsonl; exactly one file expected)."""
    f = glob.glob(f"results/{run}/**/samples_*.jsonl", recursive=True)
    assert len(f) == 1, (run, f)
    with open(f[0]) as fh:
        return [json.loads(line) for line in fh]


def latest(path: str) -> Dict[str, Dict[str, Any]]:
    """Gateway JSONL log -> last logged entry per problem key (a restart can log a problem twice)."""
    with open(path) as f:
        return {key(v["question"]): v for v in map(json.loads, f)}


def load_targets() -> Tuple[Dict[str, str], Dict[str, str]]:
    """Normalised target answer and task of every problem, keyed and ordered as in the E4d_fix single runs."""
    target: Dict[str, str] = {}
    task_of: Dict[str, str] = {}
    for t in AIME_TASKS:
        for s in samples(f"E4d_fix_{t}_qwen38"):
            d = s["doc"]
            k = key(problem_text(d))
            target[k] = norm(next(v for n, v in d.items() if n.lower() == "answer"))
            task_of[k] = t
    return target, task_of


def exact_mcnemar_p(b01: int, b10: int) -> float:
    """Exact two-sided McNemar p-value (binomial test on the b01 + b10 discordant pairs)."""
    n = b01 + b10
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b01, b10) + 1)) / 2 ** n) if n else 1.0


def bootstrap_ci(stat: Callable[[List[Any]], float], data: Sequence[Any]) -> Tuple[float, float]:
    """95 % percentile interval of stat over 10,000 resamples of data. Uses (and advances) the global random state:
    callers decide where to seed."""
    bt = sorted(stat(random.choices(data, k=len(data))) for _ in range(10000))
    return bt[250], bt[9749]


def mcnemar(pairs: Sequence[Tuple[int, int]]) -> Dict[str, Any]:
    """Paired comparison of 0/1 outcomes (a, b): exact McNemar p and a bootstrap 95 % CI of mean(b - a).
    Reseeds the random generator with 0, so the CI does not depend on earlier calls."""
    b01 = sum(a == 0 and b == 1 for a, b in pairs)
    b10 = sum(a == 1 and b == 0 for a, b in pairs)
    p = exact_mcnemar_p(b01, b10)
    random.seed(0)
    d = [b - a for a, b in pairs]
    ci = bootstrap_ci(statistics.mean, d)
    return {"a_wrong_b_right": b01, "a_right_b_wrong": b10, "mcnemar_exact_p": p, "b_minus_a_95ci": ci}
