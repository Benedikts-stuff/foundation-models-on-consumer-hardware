#!/usr/bin/env python3
"""Gates G1 (prompt-cache reuse over a 30-turn agent session) and G2 (thinking budget with small max_tokens).
Usage: python3 g1_g2.py g1 http://127.0.0.1:8081   (server direct)   [--drop-reasoning]
       python3 g1_g2.py g2 http://127.0.0.1:8080   (through gateway)
Prints one JSON line per request and a PASS/FAIL line."""
from __future__ import annotations

import json
import sys
import time
import urllib.request
from typing import Any, Dict, List, Optional

TOOLS = [{"type": "function", "function": {"name": "read_file", "description": "Read a file",
          "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]


def chat(base: str, body: Dict[str, Any]) -> Dict[str, Any]:
    """POST a chat request; the response gets the wall time in seconds as `_wall`."""
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=3600) as r:
        d = json.load(r)
    d["_wall"] = round(time.time() - t, 2)
    return d


def g1(base: str, drop_reasoning: bool) -> None:
    """G1: a 30-turn agent session must reuse the prompt cache (re-process under half the prompt after turn 1)."""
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


def g2(base: str) -> None:
    """G2: with a thinking budget, even max_tokens 16 or 64 must still give an answer."""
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
            fail = not content
            bad += fail
            print(json.dumps({"q": q[:30], "max_tokens": mt, "finish": c.get("finish_reason"), "answer": content[:60],
                              "thinking_tokens~": len((c["message"].get("reasoning_content") or "").split()),
                              "wall": d["_wall"]}), flush=True)
    print(f"G2 {'PASS' if not bad else 'FAIL'}: {bad} responses without an answer")


def main(argv: Optional[List[str]] = None) -> None:
    """CLI: g1 BASE_URL [--drop-reasoning] | g2 BASE_URL."""
    argv = sys.argv if argv is None else argv
    {"g1": lambda: g1(argv[2], "--drop-reasoning" in argv), "g2": lambda: g2(argv[2])}[argv[1]]()


if __name__ == "__main__":
    main()
