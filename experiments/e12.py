#!/usr/bin/env python3
"""E12 (team 2026-11-30): NoWait reflection-token suppression on Qwen, on the hard AIME problems only.
  bias     NoWait keyword list (Wang et al. 2025, arXiv 2506.08343, Sec. 3.1) -> every vocab token that is the keyword
           with only non-word characters around it (" Wait", "Wait", ".wait", "—but"), logit -100 ("a large negative
           value"; the paper gives no number). Whole-word matching stands in for the paper's manual filter of
           substring hits like "Ohio" for "oh" (substring matching would also ban " know" via "now").
  select   the N problems with the most Inkling tokens (mean of I2 and I5 singles). Inkling, not Qwen: problems picked
           by Qwen's own E4d length would include ones where that sample was long by chance, and a rerun would look
           shorter even without the bias (regression to the mean). Prints the lm-eval --samples JSON per task.
  analyze  paired against Qwen E4d_fix single on the same problems: tokens, seconds, correctness (lm-eval exact_match).
Run with evalenv python from experiments/ (select and analyze need only the standard library)."""
from __future__ import annotations

import glob
import json
import math
import random
import re
import statistics
import sys
from typing import Dict, List, Optional

from aime_common import AIME_TASKS, bootstrap_ci, key, latest, mcnemar, problem_text, samples

KEYWORDS = ["wait", "alternatively", "hmm", "but", "however", "alternative", "another", "check", "double-check", "oh",
            "maybe", "verify", "other", "again", "now", "ah", "any"]  # NoWait Sec. 3.1, verbatim
N_HARD = 20


def byte_decoder():  # GPT-2 byte-level BPE: printable stand-in characters -> bytes
    """Inverse of GPT-2's bytes_to_unicode(): printable stand-in character -> byte value."""
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + len(cs) - 188)
    return {chr(c): b for b, c in zip(bs, cs)}


def bias(model="../bundle/models/main.gguf"):
    """NoWait logit bias: [token_id, -100] for every vocabulary token that is a keyword with only non-word characters
    around it. Needs gguf-py from ../llama.cpp-branch. Returns (bias pairs, sorted matched token strings)."""
    sys.path.insert(0, "../llama.cpp-branch/gguf-py")
    from gguf import GGUFReader
    f = GGUFReader(model).fields["tokenizer.ggml.tokens"]
    dec = byte_decoder()
    toks = [bytes(dec.get(ch, 0) for ch in bytes(f.parts[i]).decode()).decode("utf-8", "replace") for i in f.data]
    pat = re.compile(r"^\W*(%s)\W*$" % "|".join(map(re.escape, KEYWORDS)), re.I)
    ids = [i for i, t in enumerate(toks) if pat.match(t)]
    got = {toks[i] for i in ids}
    assert {" Wait", "Wait", " but", " Hmm", " Alternatively", " now"} <= got, got
    assert not {" know", " many", " Ohio", " company"} & got, "substring hit"
    return [[i, -100] for i in ids], sorted(got)


def select() -> Dict[str, List[int]]:
    """lm-eval doc ids per task of the N_HARD problems with the most Inkling tokens (mean of the I2 and I5 singles)."""
    i2, i5 = latest("results/INK_single.jsonl"), latest("results/INK5_single.jsonl")
    tok = {k: statistics.mean(r[k]["completion_tokens"] for r in (i2, i5) if k in r) for k in i2}
    hard = set(sorted(tok, key=tok.get, reverse=True)[:N_HARD])
    out: Dict[str, List[int]] = {}
    for t in AIME_TASKS:
        for s in samples(f"E4d_fix_{t}_qwen38"):
            if key(problem_text(s["doc"])) in hard:
                out.setdefault(t, []).append(s["doc_id"])
    assert sum(map(len, out.values())) == N_HARD, out
    return out


def analyze() -> None:
    """Pair the NoWait run with Qwen's E4d_fix single attempts on the same problems; writes results/E12_summary.json."""
    with open("results/E4d_summary.json") as f:
        q = json.load(f)["per_problem"]
    ok: Dict[str, int] = {}
    for t in AIME_TASKS:
        for s in (samples(f"E12_{t}") if glob.glob(f"results/E12_{t}") else []):
            ok[key(problem_text(s["doc"]))] = int(s["exact_match"])
    new, old = latest("results/E12_single.jsonl"), latest("results/E4d_fix_single.jsonl")
    ks = sorted(ok)
    assert ks and all(k in new and k in old for k in ks), len(ks)
    lr = [math.log(new[k]["completion_tokens"] / old[k]["completion_tokens"]) for k in ks]
    random.seed(0)
    lo, hi = bootstrap_ci(statistics.mean, lr)

    def total(r: Dict[str, dict], field: str) -> float:
        return sum(r[k][field] for k in ks)

    res = {
        "problems": len(ks),
        "correct_nowait": sum(ok.values()), "correct_qwen_e4d_single": sum(q[k]["single"] for k in ks),
        "correct_qwen_e4d_vote": sum(q[k]["vote"] for k in ks),
        "e4d_single_vs_nowait": mcnemar([(q[k]["single"], ok[k]) for k in ks]),
        "tokens_mean": {"e4d": total(old, "completion_tokens") / len(ks), "nowait": total(new, "completion_tokens") / len(ks)},
        "tokens_change_total": total(new, "completion_tokens") / total(old, "completion_tokens") - 1,
        "tokens_change_geomean": math.exp(statistics.mean(lr)) - 1,
        "tokens_change_geomean_95ci": (math.exp(lo) - 1, math.exp(hi) - 1),
        "problems_shorter": sum(x < 0 for x in lr),
        "seconds_mean": {"e4d": total(old, "seconds") / len(ks), "nowait": total(new, "seconds") / len(ks)},
        "tok_per_s": {"e4d": total(old, "completion_tokens") / total(old, "seconds"),
                      "nowait": total(new, "completion_tokens") / total(new, "seconds")},
        "close_thinking_used": sum(bool(new[k]["fixed"]) for k in ks),
        "per_problem": {k[:50]: {"e4d_ok": q[k]["single"], "nowait_ok": ok[k], "e4d_tok": old[k]["completion_tokens"],
                                 "nowait_tok": new[k]["completion_tokens"], "nowait_final": new[k]["final"]} for k in ks},
    }
    with open("results/E12_summary.json", "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "per_problem"}, indent=1))


def main(argv: Optional[List[str]] = None) -> None:
    """CLI: bias OUT.json | select TASK | analyze."""
    argv = sys.argv if argv is None else argv
    cmd = argv[1]
    if cmd == "bias":
        b, words = bias()
        with open(argv[2], "w") as f:
            json.dump(b, f)
        print(len(b), "tokens:", words)
    elif cmd == "select":
        sel = select()
        t = argv[2]  # lm-eval --samples JSON for one task, empty if none of its problems is hard
        print(json.dumps({t: sel[t]}, separators=(",", ":")) if t in sel else "")
    elif cmd == "analyze":
        analyze()


if __name__ == "__main__":
    main()
