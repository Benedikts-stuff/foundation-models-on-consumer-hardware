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
Run with evalenv python from experiments/."""
import glob, json, math, random, re, statistics, sys

KEYWORDS = ["wait", "alternatively", "hmm", "but", "however", "alternative", "another", "check", "double-check", "oh",
            "maybe", "verify", "other", "again", "now", "ah", "any"]  # NoWait Sec. 3.1, verbatim
N_HARD = 20


def byte_decoder():  # GPT-2 byte-level BPE: printable stand-in characters -> bytes
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256)); cs = bs[:]
    for b in range(256):
        if b not in bs: bs.append(b); cs.append(256 + len(cs) - 188)
    return {chr(c): b for b, c in zip(bs, cs)}


def bias(model="../bundle/models/main.gguf"):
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


def select():
    import io, contextlib
    with contextlib.redirect_stdout(io.StringIO()):
        from analyze_e4d import key, latest, samples
    i2, i5 = latest("results/INK_single.jsonl"), latest("results/INK5_single.jsonl")
    tok = {k: statistics.mean(r[k]["completion_tokens"] for r in (i2, i5) if k in r) for k in i2}
    hard = set(sorted(tok, key=tok.get, reverse=True)[:N_HARD])
    out = {}
    for t in ("aime25", "aime24"):
        for s in samples(f"E4d_fix_{t}_qwen38"):
            d = s["doc"]
            if key(d.get("problem") or d.get("Problem") or d.get("question")) in hard: out.setdefault(t, []).append(s["doc_id"])
    assert sum(map(len, out.values())) == N_HARD, out
    return out


def analyze():
    import io, contextlib
    with contextlib.redirect_stdout(io.StringIO()):
        from analyze_e4d import key, latest, mcnemar, samples
    q = json.load(open("results/E4d_summary.json"))["per_problem"]
    ok = {}
    for t in ("aime25", "aime24"):
        for s in (samples(f"E12_{t}") if glob.glob(f"results/E12_{t}") else []):
            d = s["doc"]; ok[key(d.get("problem") or d.get("Problem") or d.get("question"))] = int(s["exact_match"])
    new, old = latest("results/E12_single.jsonl"), latest("results/E4d_fix_single.jsonl")
    ks = sorted(ok); assert ks and all(k in new and k in old for k in ks), len(ks)
    lr = [math.log(new[k]["completion_tokens"] / old[k]["completion_tokens"]) for k in ks]
    random.seed(0)
    bt = sorted(statistics.mean(random.choices(lr, k=len(lr))) for _ in range(10000))
    s = lambda r, f: sum(r[k][f] for k in ks)
    res = {
        "problems": len(ks),
        "correct_nowait": sum(ok.values()), "correct_qwen_e4d_single": sum(q[k]["single"] for k in ks),
        "correct_qwen_e4d_vote": sum(q[k]["vote"] for k in ks),
        "e4d_single_vs_nowait": mcnemar([(q[k]["single"], ok[k]) for k in ks]),
        "tokens_mean": {"e4d": s(old, "completion_tokens") / len(ks), "nowait": s(new, "completion_tokens") / len(ks)},
        "tokens_change_total": s(new, "completion_tokens") / s(old, "completion_tokens") - 1,
        "tokens_change_geomean": math.exp(statistics.mean(lr)) - 1,
        "tokens_change_geomean_95ci": (math.exp(bt[250]) - 1, math.exp(bt[9749]) - 1),
        "problems_shorter": sum(x < 0 for x in lr),
        "seconds_mean": {"e4d": s(old, "seconds") / len(ks), "nowait": s(new, "seconds") / len(ks)},
        "tok_per_s": {"e4d": s(old, "completion_tokens") / s(old, "seconds"), "nowait": s(new, "completion_tokens") / s(new, "seconds")},
        "close_thinking_used": sum(bool(new[k]["fixed"]) for k in ks),
        "per_problem": {k[:50]: {"e4d_ok": q[k]["single"], "nowait_ok": ok[k], "e4d_tok": old[k]["completion_tokens"],
                                 "nowait_tok": new[k]["completion_tokens"], "nowait_final": new[k]["final"]} for k in ks},
    }
    json.dump(res, open("results/E12_summary.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "per_problem"}, indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "bias":
        b, words = bias(); json.dump(b, open(sys.argv[2], "w")); print(len(b), "tokens:", words)
    elif cmd == "select":
        sel = select(); t = sys.argv[2]  # lm-eval --samples JSON for one task, empty if none of its problems is hard
        print(json.dumps({t: sel[t]}, separators=(",", ":")) if t in sel else "")
    elif cmd == "analyze":
        analyze()
