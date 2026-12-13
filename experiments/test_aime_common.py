#!/usr/bin/env python3
"""Unit tests for aime_common.py (stdlib only). Run: python3 test_aime_common.py, or with pytest."""
from __future__ import annotations

import json
import os
import random
import statistics
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aime_common as ac  # noqa: E402


def test_norm() -> None:
    assert ac.norm("070") == "70" and ac.norm(70) == "70"
    assert ac.norm(" $**42**$. ") == "42"
    assert ac.norm("\\frac{1}{2}") == "\\frac{1}{2}"
    assert ac.norm("ABC") == "abc"
    assert ac.norm("2²") == "2²" and ac.norm("①") == "①"  # not decimal: kept as text instead of crashing int()


def test_key_and_problem_text() -> None:
    prompt = "Question: Find x if 2x = 6.\nAnswer:"
    assert ac.key(prompt) == "Find x if 2x = 6." == ac.key("Find x if 2x = 6.")
    assert len(ac.key("y" * 200)) == 80
    assert ac.problem_text({"problem": "a", "Problem": "b"}) == "a"
    assert ac.problem_text({"Problem": "b"}) == "b" and ac.problem_text({"question": "c"}) == "c"


def test_exact_mcnemar_p() -> None:
    assert ac.exact_mcnemar_p(0, 0) == 1.0
    assert ac.exact_mcnemar_p(0, 6) == 2 / 64 == ac.exact_mcnemar_p(6, 0)
    assert ac.exact_mcnemar_p(3, 3) == 1.0
    assert abs(ac.exact_mcnemar_p(1, 5) - 2 * (1 + 6) / 64) < 1e-15


def test_mcnemar_is_seeded() -> None:
    pairs = [(1, 1)] * 50 + [(0, 1)] * 6 + [(1, 0)] * 4
    random.seed(123)
    a = ac.mcnemar(pairs)
    random.random()
    b = ac.mcnemar(pairs)
    assert a == b, "mcnemar() must reseed, so earlier random draws do not matter"
    assert a["a_wrong_b_right"] == 6 and a["a_right_b_wrong"] == 4
    lo, hi = a["b_minus_a_95ci"]
    assert lo <= 2 / 60 <= hi


def test_bootstrap_ci_uses_global_state() -> None:
    data = [i ** 1.7 for i in range(30)]
    random.seed(0)
    first = ac.bootstrap_ci(statistics.mean, data)
    second = ac.bootstrap_ci(statistics.mean, data)
    random.seed(0)
    assert ac.bootstrap_ci(statistics.mean, data) == first != second


def test_latest_and_samples() -> None:
    cwd = os.getcwd()
    d = tempfile.mkdtemp()
    try:
        os.chdir(d)
        os.makedirs("results/RUN/model")
        with open("results/RUN/model/samples_aime.jsonl", "w") as f:
            f.write(json.dumps({"doc": {"problem": "p"}, "exact_match": 1}) + "\n")
        assert ac.samples("RUN") == [{"doc": {"problem": "p"}, "exact_match": 1}]
        with open("log.jsonl", "w") as f:
            for final in ("1", "2"):
                f.write(json.dumps({"question": "Question: same problem\nAnswer:", "final": final}) + "\n")
        assert ac.latest("log.jsonl") == {"same problem": {"question": "Question: same problem\nAnswer:", "final": "2"}}
    finally:
        os.chdir(cwd)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("aime_common tests passed")
