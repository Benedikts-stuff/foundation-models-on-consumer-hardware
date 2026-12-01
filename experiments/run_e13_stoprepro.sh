#!/usr/bin/env bash
# E13 (team 2026-11-30): minimal reproduction of "client stop strings match inside the reasoning" on plain llama-server,
# no gateway. One chat request whose instruction makes the model write "Question:" while thinking, sent with lm-eval's
# AIME stop list (until: ["Question:", "</s>", "<|im_end|>", "<|eot_id|>"]) and with no stop list, 3 times each.
# Expected if the mechanism holds: with the stop list, finish_reason "stop", empty content, reasoning cut right where
# "Question:" would start; without it, the answer 391. Fidelity profile (shipped Qwen, MTP), ~5 min.
# Waits for E12 (and anything else on the GPU). Restart-safe: skips if results/E13_repro.tsv exists.
set -uo pipefail
cd "$(dirname "$0")"
X=$PWD; R=$X/results/E13_repro.tsv
[ -s "$R" ] && { echo "E13 repro already done"; exit 0; }
while pgrep -f 'run_e12_nowait\.sh|run_mtp_vision\.sh|run_inkling_e11\.sh|run_inkling_i5\.sh|run_inkling\.sh|bin/llama-server|bin/llama-perplexity|lm_eval' >/dev/null; do sleep 60; done
cd ../bundle
mapfile -d '' cmd < <(python3 gateway.py --server-cmd fidelity 8081)
"${cmd[@]}" > "$X/logs/E13_server.log" 2>&1 &
sp=$!
trap 'kill $sp 2>/dev/null; wait $sp 2>/dev/null' EXIT
until curl -sf localhost:8081/health >/dev/null; do kill -0 $sp 2>/dev/null || { echo "server failed to load" >&2; exit 1; }; sleep 2; done
python3 - "$R.tmp" <<'EOF' || exit 1
import json, sys, urllib.request
PROMPT = ("Before you solve anything, restate my whole message word for word in your reasoning, including the label "
          "'Question:'. Question: What is 17 * 23?\nAnswer:")
LM_EVAL_AIME_UNTIL = ["Question:", "</s>", "<|im_end|>", "<|eot_id|>"]  # lm_eval/tasks/aime/aime25.yaml, sent as stop[:4]
rows = []
for stop_name, stop in (("lm-eval AIME stop list", LM_EVAL_AIME_UNTIL), ("no stop list", [])):
    for seed in (1, 2, 3):
        b = {"messages": [{"role": "user", "content": PROMPT}], "max_tokens": 4096, "seed": seed, "stop": stop}
        r = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8081/v1/chat/completions",
            json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=900))
        c = r["choices"][0]; m = c["message"]
        reasoning, content = m.get("reasoning_content") or "", m.get("content") or ""
        rows.append([stop_name, seed, c.get("finish_reason"), len(reasoning), len(content), "391" in content,
                     "Question:" in reasoning, repr(reasoning[-70:]), repr(content[-40:])])
        print(*rows[-1], sep="\t")
with open(sys.argv[1], "w") as f:
    f.write("stop\tseed\tfinish_reason\treasoning_chars\tcontent_chars\tanswer_391\tQuestion:_in_reasoning\treasoning_tail\tcontent_tail\n")
    for row in rows: f.write("\t".join(map(str, row)) + "\n")
with_stop = [r for r in rows if r[0] != "no stop list"]
print("E13 repro: with the stop list", sum(r[4] == 0 for r in with_stop), "of", len(with_stop), "empty answers;",
      "without it", sum(r[5] for r in rows if r[0] == "no stop list"), "of 3 answered 391")
EOF
mv "$R.tmp" "$R"
echo "E13 REPRO DONE"
