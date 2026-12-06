#!/usr/bin/env python3
"""Engine-neutral speed check over the OpenAI chat API (llama-server vs Strata): the same five requests, greedy,
reasoning off, streamed. Prefill = prompt tokens / time to the first streamed token; decode = (completion tokens - 1)
/ time after it. Token counts come from the server's own usage block, so both engines count with their tokenizer.
Usage: engine_bench.py <base_url, e.g. http://127.0.0.1:8080/v1> <model> <out.jsonl> [source root]"""
import json, os, sys, time, urllib.request

URL, MODEL, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
ROOT = sys.argv[4] if len(sys.argv) > 4 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "llama.cpp-qwen4")
src = open(f"{ROOT}/src/llama-context.cpp").read() + open(f"{ROOT}/src/llama-model-loader.cpp").read()
edit_file = open(f"{ROOT}/src/llama-adapter.cpp").read()[:9000]

CASES = [
    ("long30k", src[:110000] + "\n\nSummarize what the code above does in five bullet points.", 256),
    ("code", "Write a Python class LRUCache with get, put and a capacity, O(1) operations, plus pytest tests.", 512),
    ("prose", "Write a 300-word essay on why lighthouses were automated in the twentieth century.", 512),
    ("edit", "Rename every occurrence of the identifier `adapter` to `adp` in the following C++ file and return the "
             "whole file, unchanged otherwise, in one code block.\n\n```cpp\n" + edit_file + "\n```", 3000),
    ("json", "Return a JSON array of 25 objects with fields id (1..25), name (a city in Europe), country and "
             "population (an integer estimate). JSON only.", 1200),
]

def run(name, prompt, max_tokens):
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "temperature": 0, "stream": True, "stream_options": {"include_usage": True},
            "reasoning_effort": "off", "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(URL + "/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time(); t_first = None; usage = None; text = []
    with urllib.request.urlopen(req, timeout=3600) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            d = json.loads(line[5:])
            usage = d.get("usage") or usage
            for c in d.get("choices", []):
                piece = (c.get("delta") or {}).get("content") or ""
                if piece and t_first is None:
                    t_first = time.time()
                text.append(piece)
    t1 = time.time()
    pt, ct = (usage or {}).get("prompt_tokens", 0), (usage or {}).get("completion_tokens", 0)
    res = {"case": name, "prompt_tokens": pt, "completion_tokens": ct, "ttft_s": round(t_first - t0, 3),
           "prefill_tps": round(pt / (t_first - t0), 1), "decode_tps": round((ct - 1) / max(t1 - t_first, 1e-9), 1),
           "wall_s": round(t1 - t0, 2), "text": "".join(text)}
    print(f"{name:8s} prompt {pt:6d}  out {ct:5d}  prefill {res['prefill_tps']:7.1f} tok/s  decode {res['decode_tps']:6.1f} tok/s  wall {res['wall_s']:6.1f} s", flush=True)
    return res

with open(OUT, "w") as f:
    for name, prompt, n in CASES:
        f.write(json.dumps(run(name, prompt, n)) + "\n")
