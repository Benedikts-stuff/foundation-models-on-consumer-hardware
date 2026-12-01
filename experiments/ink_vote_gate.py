#!/usr/bin/env python3
"""E10 I3 gate (team 2026-11-30): the Inkling votes cost many GPU hours, so they run only when they can matter. Pass if
Inkling's single attempts are within 3 of 60 problems of Qwen's (E4d_fix single, same budget), or if Inkling needs at
most 60 % of Qwen's seconds per problem (then three attempts are affordable under the decision rule). Missing data
passes (the old behaviour). Exit 0 = run the votes. Usage: ink_vote_gate.py [results_dir]"""
import glob, json, os, sys

R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def solved(d):  # problems solved, from the lm-eval results file
    r = json.load(open(glob.glob(os.path.join(R, d, "**", "results*.json"), recursive=True)[0]))["results"]
    return r[next(iter(r))]["exact_match,none"] * 30


def secs(f):
    s = [json.loads(l)["seconds"] for l in open(os.path.join(R, f))]
    return sum(s) / len(s)


try:
    ink = sum(solved(f"INK_{t}_single") for t in ("aime25", "aime24"))
    qwen = sum(solved(f"E4d_fix_{t}_qwen38") for t in ("aime25", "aime24"))
    ratio = secs("INK_single.jsonl") / secs("E4d_fix_single.jsonl")
except (IndexError, OSError, KeyError, ValueError, ZeroDivisionError) as e:
    print(f"gate: data missing ({e!r}), votes run")
    sys.exit(0)
ok = ink >= qwen - 3 or ratio <= 0.6
print(f"gate: Inkling {ink:.0f}/60 vs Qwen {qwen:.0f}/60 single, seconds per problem {ratio:.2f}x Qwen -> "
      + ("votes run" if ok else "votes skipped"))
sys.exit(0 if ok else 1)
