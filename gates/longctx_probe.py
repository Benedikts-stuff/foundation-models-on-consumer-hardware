#!/usr/bin/env python3
"""Long-context quality probe for the running llama-server: a haystack of real llama.cpp source with planted
facts, one planted bug and one two-hop fact at known depths, then questions that reuse the cached prefix.
Writes <out>.json with timings (prefill/decode tok/s, prompt tokens) and a pass/fail per question.
Usage: longctx_probe.py <target_prompt_tokens> <out_prefix> [llama.cpp source root]  (server on :8080)"""
import glob, json, os, sys, time, urllib.error, urllib.request
TARGET, OUT = int(sys.argv[1]), sys.argv[2]
URL = os.environ.get("PROBE_URL", "http://127.0.0.1:8080")
ROOT = sys.argv[3] if len(sys.argv) > 3 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "llama.cpp-qwen4")
FILES = sorted(glob.glob(f"{ROOT}/src/*.cpp") + glob.glob(f"{ROOT}/ggml/src/ggml-cuda/*.cu")
               + glob.glob(f"{ROOT}/tools/server/*.cpp") + glob.glob(f"{ROOT}/ggml/src/*.c") + glob.glob(f"{ROOT}/common/*.cpp"))

def post(path, body, timeout=7200):
    req = urllib.request.Request(URL + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))

# planted pieces: (relative depth, file name, text)
NEEDLES = [
 (0.10, "src/llama-slot-budget.cpp", "// idle budget for a server slot before its KV is recycled\nstatic constexpr int32_t LLAMA_SLOT_IDLE_TIMEOUT_MS = 48250;\n\nint32_t llama_slot_idle_timeout_ms(void) {\n    return LLAMA_SLOT_IDLE_TIMEOUT_MS;\n}\n"),
 (0.30, "src/llama-probe-config.cpp", "// number of probe rounds per layer in the sparse indexer self-test\nstatic const int LLAMA_PROBE_ROUNDS = 7;\n\nint llama_probe_rounds(void) {\n    return LLAMA_PROBE_ROUNDS;\n}\n"),
 (0.50, "src/llama-kv-scratch.cpp", "// zeroes the n scratch rows of a slot before it is reused\nvoid llama_kv_scratch_clear(float * buf, int n) {\n    for (int i = 0; i <= n; ++i) {\n        buf[i] = 0.0f;\n    }\n}\n"),
 (0.90, "src/llama-probe-total.cpp", "#include \"llama-probe-config.h\"\n\n// total probes per layer: rounds times the 12 indexer buckets\nint llama_probe_total(void) {\n    return llama_probe_rounds() * 12;\n}\n"),
]
QUESTIONS = [  # (question, list of accepted substrings, label)
 ("What value does llama_slot_idle_timeout_ms() return? Answer with the number only.", ["48250"], "fact@10%"),
 ("The function llama_kv_scratch_clear has a memory-safety bug. Which one? Answer in two sentences and quote the faulty line.", ["<="], "bug@50%"),
 ("What integer does llama_probe_total() return? Show the two definitions you used, then the number.", ["84"], "2hop@30%+90%"),
]

# calibrate bytes/token on a 120 KB sample, then build the haystack
sample = open(FILES[0]).read()[:120000]
def count(text):  # servers without /tokenize (Strata): the ratio measured on this source with llama-server, 3.89 B/token
    try: return len(post("/tokenize", {"content": text})["tokens"])
    except urllib.error.HTTPError: return int(len(text.encode()) / 3.89)
ratio = len(sample.encode()) / count(sample)
budget = int(TARGET * ratio) - 2000
real_q = None
def build(budget):
    parts, size = [], 0
    for f in FILES:
        txt = open(f, errors="replace").read()
        rel = os.path.relpath(f, ROOT)
        parts.append(f"// ===== FILE: {rel} =====\n{txt}\n"); size += len(parts[-1].encode())
        if size > budget: break
    return parts
for _ in range(4):  # exact count from the server, shrink until the haystack leaves 4K tokens of room
    parts = build(budget)
    n = count("".join(parts))
    print(f"haystack {n} tokens for byte budget {budget}", flush=True)
    if n <= TARGET - 4000: break
    budget = int(budget * (TARGET - 6000) / n)
# a real retrieval question: a function defined once, in a file near 70 % depth
import re
idx = int(len(parts) * 0.7)
for p in parts[idx:]:
    m = re.search(r"^// ===== FILE: (\S+)", p); fn = m.group(1)
    defs = re.findall(r"^(?:static )?(?:void|int|bool|size_t|float) (\w{12,})\(", p, re.M)
    if defs:
        real_q = (f"In which file is the function {defs[0]} defined? Answer with the path only.", [os.path.basename(fn)], f"real@{idx/len(parts):.0%}"); break
QUESTIONS.append(real_q)
for depth, name, text in sorted(NEEDLES, key=lambda n: -n[0]):
    parts.insert(int(len(parts) * depth), f"// ===== FILE: {name} =====\n{text}\n")
hay = "".join(parts)
print(f"haystack {len(hay.encode())/1e6:.1f} MB, est. {len(hay.encode())/ratio/1e3:.0f}K tokens ({ratio:.2f} B/tok), {len(parts)} files, real question: {real_q}", flush=True)

res = {"target": TARGET, "ratio": ratio, "questions": []}
for i, (q, accept, label) in enumerate(QUESTIONS):
    msgs = [{"role": "system", "content": "You are a careful code reviewer. The user pastes a source tree, then asks one question. Answer only from the pasted code."},
            {"role": "user", "content": f"{hay}\n\n===== QUESTION =====\n{q}"}]
    t0 = time.time()
    r = post("/v1/chat/completions", {"model": "qwen4", "messages": msgs, "temperature": 0, "max_tokens": 300, "cache_prompt": True, "reasoning_effort": "off"})
    ans = r["choices"][0]["message"]["content"]; t = r.get("timings", {})
    ok = any(a in ans for a in accept)
    row = {"label": label, "q": q, "answer": ans, "pass": ok, "wall_s": round(time.time() - t0, 1), "prompt_n": t.get("prompt_n"),
           "cached_n": t.get("cache_n"), "prefill_tps": t.get("prompt_per_second"), "decode_tps": t.get("predicted_per_second"), "gen_n": t.get("predicted_n")}
    res["questions"].append(row); print(json.dumps(row, ensure_ascii=False), flush=True)
json.dump(res, open(OUT + ".json", "w"), indent=1, ensure_ascii=False)
print("PASS", sum(q["pass"] for q in res["questions"]), "/", len(res["questions"]))
