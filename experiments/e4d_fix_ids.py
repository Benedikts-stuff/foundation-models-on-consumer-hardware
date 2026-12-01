#!/usr/bin/env python3
"""Doc ids for the E4d rerun with close_thinking(): every vote the fix could change, plus AIME 2024 votes not yet run.
A vote whose rule was "majority" had two matching explicit answers; the fix only touches attempts with empty content,
so with 3 attempts it cannot change that outcome, and those votes are reused. Prints {"aime25": [...], "aime24": [...]}."""
import glob, json, os, sys

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def docs(pattern):  # problem prefix -> doc_id, in the lm-eval task order
    out = {}
    for f in glob.glob(os.path.join(R, pattern), recursive=True):
        for l in open(f):
            s = json.loads(l)
            d = s["doc"]
            out[(d.get("problem") or d.get("Problem") or d.get("question")).strip()[:80]] = s["doc_id"]
    return out


ids = {"aime25": docs("E4b_aime25_qwen38/**/samples_*.jsonl"), "aime24": docs("E4b_aime24_qwen38/**/samples_*.jsonl")}
assert all(len(v) == 30 for v in ids.values()), {k: len(v) for k, v in ids.items()}
votes = [json.loads(l) for l in open(os.path.join(R, "E4d_vote.jsonl"))]
done, rerun = {"aime25": set(), "aime24": set()}, {"aime25": set(), "aime24": set()}
for v in votes:
    key = v["question"].removeprefix("Question: ").rsplit("\nAnswer:", 1)[0].strip()[:80]
    task = next(t for t in ids if key in ids[t])
    done[task].add(ids[task][key])
    if v["rule"] != "majority":
        rerun[task].add(ids[task][key])
out = {t: sorted(rerun[t] | (set(range(30)) - done[t])) for t in ids}
print(json.dumps(out))
print({t: f"{len(rerun[t])} affected, {30 - len(done[t])} not run" for t in ids}, file=sys.stderr)
