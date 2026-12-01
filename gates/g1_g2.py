#!/usr/bin/env python3
"""Gates G1 (prompt-cache reuse over a 30-turn agent session) and G2 (thinking budget with small max_tokens).
Usage: python3 g1_g2.py g1 http://127.0.0.1:8081   (server direct)   [--drop-reasoning]
       python3 g1_g2.py g2 http://127.0.0.1:8080   (through gateway)
Prints one JSON line per request and a PASS/FAIL line."""
import json, sys, time, urllib.request

TOOLS = [{"type": "function", "function": {"name": "read_file", "description": "Read a file",
          "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]


def chat(base, body):
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=3600) as r:
        d = json.load(r)
    d["_wall"] = round(time.time() - t, 2)
    return d


def g1(base, drop_reasoning):
    msgs = [{"role": "system", "content": "You are a coding agent. Be brief."}]
    worst = 0
    for turn in range(1, 31):
        msgs.append({"role": "user", "content": f"Step {turn}: name one more Python best practice (#{turn}) in one sentence. " + "context " * 40})
        d = chat(base, {"model": "qwen38", "messages": msgs, "tools": TOOLS, "reasoning_effort": "low",
                        "reasoning_budget_tokens": 128, "max_tokens": 256})
        m = d["choices"][0]["message"]
        a = {"role": "assistant", "content": m.get("content") or ""}
        if m.get("reasoning_content") and not drop_reasoning:
            a["reasoning_content"] = m["reasoning_content"]
        if m.get("tool_calls"):
            a["tool_calls"] = m["tool_calls"]
        msgs.append(a)
        for tc in m.get("tool_calls") or []:
            msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": "print('hello')"})
        t = d.get("timings", {})
        total = t.get("prompt_n", 0) + t.get("cache_n", 0)
        print(json.dumps({"turn": turn, "prompt_total": total, "processed": t.get("prompt_n"),
                          "cached": t.get("cache_n"), "prefill_tok_s": round(t.get("prompt_per_second", 0)),
                          "decode_tok_s": round(t.get("predicted_per_second", 0), 1), "wall": d["_wall"]}), flush=True)
        if turn > 1:
            worst = max(worst, t.get("prompt_n", 0) / max(1, total))
    ok = worst < 0.5  # full re-processing would show processed ~= prompt_total
    print(f"G1 {'PASS' if ok else 'FAIL'}: worst fraction re-processed after turn 1 = {worst:.2f}")


def g2(base):
    qs = ["What is 17*23? Reply with the number only.",
          "Is 221 prime? Answer yes or no.",
          "Capital of Australia? One word.",
          "Sort [3,1,2]. Output the list only."]
    bad = 0
    for q in qs:
        for mt in (16, 64):
            d = chat(base, {"model": "qwen38", "messages": [{"role": "user", "content": q}], "max_tokens": mt})
            c = d["choices"][0]
            content = (c["message"].get("content") or "").strip()
            fail = c.get("finish_reason") == "length" and not content or not content
            bad += fail
            print(json.dumps({"q": q[:30], "max_tokens": mt, "finish": c.get("finish_reason"), "answer": content[:60],
                              "thinking_tokens~": len((c["message"].get("reasoning_content") or "").split()),
                              "wall": d["_wall"]}), flush=True)
    print(f"G2 {'PASS' if not bad else 'FAIL'}: {bad} responses without an answer")


if __name__ == "__main__":
    {"g1": lambda: g1(sys.argv[2], "--drop-reasoning" in sys.argv), "g2": lambda: g2(sys.argv[2])}[sys.argv[1]]()
