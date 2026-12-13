#!/usr/bin/env python3
"""E13 step 3: which lm-eval generate_until tasks send stop strings that a thinking model can write while it thinks?
Reads every task YAML of the installed lm-eval (resolving `include:`), takes generation_kwargs.until, keeps the first
4 (what local-chat-completions sends, `stop[:4]` in lm_eval/models/openai_completions.py), and classifies each string:
  special  chat/EOS markers like </s>, <|im_end|>, <|eot_id|> (a model does not write them as text)
  prose    anything else, e.g. "Question:", "Q:", "\n\n" (a model can write it inside its reasoning)
Run: evalenv/bin/python experiments/stopscan.py  -> results/E13_stopscan.json"""
import collections
import glob
import json
import os
import re
import sys

import yaml

L = os.path.join(sys.prefix, "lib/python3.12/site-packages/lm_eval/tasks")


class Loader(yaml.SafeLoader):
    """Safe YAML loader that ignores custom tags."""


Loader.add_multi_constructor("!", lambda loader, suffix, node: None)  # !function etc.: irrelevant here


def load(path, seen=()):
    """Task config with its `include:` files merged in (the including file wins); {} if unreadable."""
    if path in seen:
        return {}
    try:
        c = yaml.load(open(path), Loader=Loader) or {}
    except Exception:
        return {}
    if not isinstance(c, dict):
        return {}
    base = {}
    for inc in ([c["include"]] if isinstance(c.get("include"), str) else c.get("include") or []):
        base.update(load(os.path.join(os.path.dirname(path), inc), seen + (path,)))
    return {**base, **{k: v for k, v in c.items() if k != "include"}}


SPECIAL = re.compile(r"^\s*(<[^<>]+>|<\|[^|]+\|>|\[/?[A-Z_]+\])\s*$")
tasks, risky = {}, collections.Counter()
for p in glob.glob(f"{L}/**/*.yaml", recursive=True):
    c = load(p)
    if c.get("output_type") != "generate_until" or not c.get("task") or not isinstance(c["task"], str):
        continue
    until = (c.get("generation_kwargs") or {}).get("until")
    if isinstance(until, str):
        until = [until]
    if not until:
        continue
    sent = [u for u in until if u][:4]
    prose = [u for u in sent if not SPECIAL.match(u)]
    tasks[c["task"]] = {"family": os.path.relpath(p, L).split(os.sep)[0], "sent": sent, "prose": prose}
    for u in prose:
        risky[u] += 1

# loud: occurs in almost any reasoning, so every attempt fails and the user notices; silent: label-like strings
# ("Question:", "Q:", "Problem:") that hit only the attempts that quote the prompt, which lowers the score unnoticed
LOUD = {"\n", "\n\n", ".", "**", "Q", ",", " "}
loud = {k for k, t in tasks.items() if set(t["prose"]) & LOUD}
silent = {k for k, t in tasks.items() if t["prose"] and k not in loud}
by_prefix = {p: {"tasks": len(ks), "silent": sum(k in silent for k in ks), "loud": sum(k in loud for k in ks),
                 "example": tasks[ks[0]]["prose"] if ks else None}
             for p in ("aime", "gsm8k", "hendrycks_math", "minerva_math", "leaderboard_math", "mmlu_pro", "gpqa", "bbh", "humaneval", "arc_")
             for ks in [sorted(k for k in tasks if k.startswith(p))]}
fam = collections.defaultdict(lambda: [0, 0])
for t in tasks.values():
    fam[t["family"]][0] += 1
    fam[t["family"]][1] += bool(t["prose"])
out = {
    "generate_until_tasks_with_stop": len(tasks),
    "tasks_with_prose_stop": sum(bool(t["prose"]) for t in tasks.values()),
    "tasks_loud": len(loud), "tasks_silent": len(silent),
    "silent_stop_strings": collections.Counter(u for k in silent for u in tasks[k]["prose"]).most_common(8),
    "by_prefix": by_prefix,
    "top_prose_stop_strings": risky.most_common(15),
    "families_with_prose_stop": {f: v for f, v in sorted(fam.items()) if v[1]},
    "examples": {k: tasks[k]["sent"] for k in ("aime25", "aime24", "gsm8k", "gsm8k_cot", "minerva_math_algebra", "bbh_cot_fewshot_date_understanding", "gpqa_diamond_cot_zeroshot", "humaneval", "mbpp", "ifeval", "hle") if k in tasks},
}
assert tasks["aime25"]["prose"] == ["Question:"], tasks["aime25"]  # self-check against the case we measured
json.dump(out, open(os.path.join(os.path.dirname(__file__), "results/E13_stopscan.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "families_with_prose_stop"}, indent=1))
print("families (tasks, with prose stop):", len(out["families_with_prose_stop"]))
