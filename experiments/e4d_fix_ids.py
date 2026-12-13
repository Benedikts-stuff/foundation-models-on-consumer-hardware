#!/usr/bin/env python3
"""Doc ids for the E4d rerun with close_thinking(): every vote the fix could change, plus AIME 2024 votes not yet run.
A vote whose rule was "majority" had two matching explicit answers; the fix only touches attempts with empty content,
so with 3 attempts it cannot change that outcome, and those votes are reused. Prints {"aime25": [...], "aime24": [...]}."""
from __future__ import annotations

import glob
import json
import os
import sys
from typing import Dict, Set

from aime_common import key, problem_text

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def docs(pattern: str) -> Dict[str, int]:
    """Problem prefix -> doc_id, in the lm-eval task order."""
    out = {}
    for f in glob.glob(os.path.join(R, pattern), recursive=True):
        with open(f) as fh:
            for line in fh:
                s = json.loads(line)
                out[problem_text(s["doc"]).strip()[:80]] = s["doc_id"]
    return out


def main() -> None:
    """Print the doc ids to rerun per task (stdout) and a short count (stderr)."""
    ids = {"aime25": docs("E4b_aime25_qwen38/**/samples_*.jsonl"), "aime24": docs("E4b_aime24_qwen38/**/samples_*.jsonl")}
    assert all(len(v) == 30 for v in ids.values()), {k: len(v) for k, v in ids.items()}
    with open(os.path.join(R, "E4d_vote.jsonl")) as f:
        votes = [json.loads(line) for line in f]
    done: Dict[str, Set[int]] = {"aime25": set(), "aime24": set()}
    rerun: Dict[str, Set[int]] = {"aime25": set(), "aime24": set()}
    for v in votes:
        k = key(v["question"])
        task = next(t for t in ids if k in ids[t])
        done[task].add(ids[task][k])
        if v["rule"] != "majority":
            rerun[task].add(ids[task][k])
    out = {t: sorted(rerun[t] | (set(range(30)) - done[t])) for t in ids}
    print(json.dumps(out))
    print({t: f"{len(rerun[t])} affected, {30 - len(done[t])} not run" for t in ids}, file=sys.stderr)


if __name__ == "__main__":
    main()
