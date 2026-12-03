#!/usr/bin/env bash
# E15: decode speed of the shipped v3 weights (UD-Q5_K_M + Q8_0 head, E9), which E8 never measured on the 4 prompts.
# Same protocol as run_s1.sh case Q2 (4 short prompts, max 1,500 tokens, + decode at ~59K depth), shipped binary
# build-v3, CUDA graphs on. A/B/A/B: v2 weights (no Q8_0 head) vs v3 weights, so drift between runs shows up.
# Restart-safe: one line per case in results/E15.tsv. Waits until others hold <=700 MiB (start.sh's main-profile limit).
# MAXD=800 relaxes that gate (E15 ran so: Claude desktop and the compositor alone hold ~720 MiB). An OOM is logged, not hidden.
set -uo pipefail
cd "$(dirname "$0")"
ROOT=$(cd .. && pwd); BIN=$ROOT/llama.cpp-branch/build-v3/bin; HELD=$ROOT/quant/heldout.txt
V2=$ROOT/gguf/Qwen3.8-27B-UD-Q5_K_M.gguf; V3=$ROOT/gguf/q38-Q5KM-headQ8.gguf
R=results/E15.tsv; mkdir -p logs results; [ -f $R ] || echo -e "case\tdesktop_mib\tresult" > $R
while pgrep -f 'bin/llama-server|bin/llama-perplexity|lm_eval' >/dev/null; do sleep 30; done
SP=
start() {  # $1 weights, $2 log
  "$BIN/llama-server" -m "$1" --alias qwen38 -ngl 99 -fa on --jinja --no-context-shift --ctx-checkpoints 32 \
    --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --host 127.0.0.1 --port 8099 -np 1 -ctk q8_0 -ctv q8_0 \
    --spec-type draft-mtp -c 106496 --spec-draft-n-max 5 --spec-draft-sampling probabilistic -ctkd q8_0 -ctvd q8_0 \
    > "$2" 2>&1 & SP=$!
  until curl -sf localhost:8099/health >/dev/null; do kill -0 $SP 2>/dev/null || return 1; sleep 2; done
}
stop() { kill $SP 2>/dev/null; wait $SP 2>/dev/null; sleep 3; }
measure() {
  ( while kill -0 $SP 2>/dev/null; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; sleep 0.5; done ) > logs/e15_mem.tmp & local mon=$!
  python3 - "$HELD" <<'EOF'
import json, sys, urllib.request
def post(path, body):
    r = urllib.request.Request("http://127.0.0.1:8099" + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=1800))
P = ["Write a Python function that parses ISO-8601 dates, with unit tests.", "Explain the history of the Roman Empire in detail.",
     "Prove that there are infinitely many primes of the form 4k+3. Be rigorous.",
     "Refactor this JavaScript callback code to async/await and explain each change: fs.readFile(a, (e, d) => { if (e) cb(e); else fs.writeFile(b, d, cb); });"]
s = [post("/v1/chat/completions", {"messages": [{"role": "user", "content": p}], "max_tokens": 1500, "reasoning_effort": "low", "seed": 1})["timings"]["predicted_per_second"] for p in P]
deep = post("/completion", {"prompt": open(sys.argv[1]).read()[:240000], "n_predict": 400, "cache_prompt": False})["timings"]
print(f"short mean {sum(s)/len(s):.1f} tok/s {[round(x,1) for x in s]}; depth {deep['prompt_n']} tok decode {deep['predicted_per_second']:.1f} tok/s")
EOF
  local rc=$?; kill $mon 2>/dev/null; echo "peak $(sort -n logs/e15_mem.tmp | tail -1) MiB"; return $rc
}
case_() {  # $1 name, $2 weights
  grep -q "^$1	" $R && return
  local d; until d=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); [ "$d" -le "${MAXD:-700}" ]; do
    echo "waiting: others hold $d MiB (need <=${MAXD:-700})"; sleep 20; done
  if start "$2" logs/$1.log; then res=$(measure 2>&1 | tr '\n' ' '); else res="LOAD FAILED: $(grep -m1 -E 'out of memory|failed' logs/$1.log)"; fi
  echo -e "$1\t$d\t$res; OOM lines $(grep -c 'out of memory' logs/$1.log)" | tee -a $R; stop
}
case_ A1_v2_weights $V2
case_ B1_v3_headQ8  $V3
case_ A2_v2_weights $V2
case_ B2_v3_headQ8  $V3
echo "E15 DONE"
