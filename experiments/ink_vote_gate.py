#!/usr/bin/env python3
"""E10 I3 gate (team 2026-11-30): the Inkling votes cost many GPU hours, so they run only when they can matter. Pass if
Inkling's single attempts are within 3 of 60 problems of Qwen's (E4d_fix single, same budget), or if Inkling needs at
most 60 % of Qwen's seconds per problem (then three attempts are affordable under the decision rule). Missing data
passes (the old behaviour). Exit 0 = run the votes. Usage: ink_vote_gate.py [results_dir]"""
from __future__ import annotations

import glob
import json
import os
import sys
from typing import List, Optional


def solved(results: str, run: str) -> float:
    """Problems solved in one 30-problem run, from its lm-eval results file."""
    with open(glob.glob(os.path.join(results, run, "**", "results*.json"), recursive=True)[0]) as f:
        r = json.load(f)["results"]
    return r[next(iter(r))]["exact_match,none"] * 30


def secs(results: str, log: str) -> float:
    """Mean seconds per problem of a gateway JSONL log."""
    with open(os.path.join(results, log)) as f:
        s = [json.loads(line)["seconds"] for line in f]
    return sum(s) / len(s)


def main(argv: Optional[List[str]] = None) -> int:
    """Print the verdict; returns the exit code (0 = run the votes)."""
    argv = sys.argv if argv is None else argv
    results = argv[1] if len(argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
    try:
        ink = sum(solved(results, f"INK_{t}_single") for t in ("aime25", "aime24"))
        qwen = sum(solved(results, f"E4d_fix_{t}_qwen38") for t in ("aime25", "aime24"))
        ratio = secs(results, "INK_single.jsonl") / secs(results, "E4d_fix_single.jsonl")
    except (IndexError, OSError, KeyError, ValueError, ZeroDivisionError) as e:
        print(f"gate: data missing ({e!r}), votes run")
        return 0
    ok = ink >= qwen - 3 or ratio <= 0.6
    print(f"gate: Inkling {ink:.0f}/60 vs Qwen {qwen:.0f}/60 single, seconds per problem {ratio:.2f}x Qwen -> "
          + ("votes run" if ok else "votes skipped"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
