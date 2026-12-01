#!/usr/bin/env bash
# Stage 1 (after Stage 0 and E4b): decide the decode configuration. Restart-safe: one line per case in results/S1.tsv.
#   Q1  probabilistic draft sampling on the pinned build (mainline flag; speculative sampling with rejection,
#       Leviathan et al. 2023 / Chen et al. 2023: accept min(1,p/q), else sample norm(max(0,p-q)); lossless)
#   Q2  branch (pinned + upstream PR #31802 fused q8_0/q4_0 KV dequant + #32626), draft KV q8_0, CUDA graphs on
#   Q3  draft length 4/6/8 under probabilistic drafting
# Speed: same 4 short prompts as E3a/E6/S0e + decode at ~59K depth; fit: 20K/80K prefill + peak VRAM (S0d method).
set -uo pipefail
cd "$(dirname "$0")"
ROOT=$(cd .. && pwd); PIN=$ROOT/llama.cpp/build/bin; BR=$ROOT/llama.cpp-branch/build/bin
W=$ROOT/gguf/Qwen3.8-27B-UD-Q5_K_M.gguf; HELD=$ROOT/quant/heldout.txt
R=results/S1.tsv; mkdir -p logs results; [ -f $R ] || echo -e "case\tdesktop_mib\tresult" > $R
while pgrep -f 'run_e4b_single.sh|run_stage0.sh|bin/llama-server|bin/llama-perplexity|lm_eval' >/dev/null; do sleep 60; done
COMMON=(-m "$W" --alias qwen38 -ngl 99 -fa on --jinja --no-context-shift --ctx-checkpoints 32 --temp 1.0 --top-p 0.95
        --top-k 20 --min-p 0.0 --host 127.0.0.1 --port 8099 -np 1 -ctk q8_0 -ctv q8_0 --spec-type draft-mtp -c 106496)
SP=
start() {  # $1 bin, $2 graphs on|off, $3 log, rest: args
  local bin=$1 g=$2 log=$3; shift 3; local env=(); [ $g = off ] && env=(GGML_CUDA_DISABLE_GRAPHS=1)
  env "${env[@]}" "$bin/llama-server" "${COMMON[@]}" "$@" > "$log" 2>&1 & SP=$!
  until curl -sf localhost:8099/health >/dev/null; do kill -0 $SP 2>/dev/null || return 1; sleep 2; done
}
stop() { kill $SP 2>/dev/null; wait $SP 2>/dev/null; sleep 3; }
measure() {  # $1 also run the 20K/80K fit test (yes/no)
  ( while kill -0 $SP 2>/dev/null; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; sleep 0.5; done ) > logs/s1_mem.tmp & local mon=$!
  python3 - "$HELD" "$1" <<'EOF'
import json, sys, urllib.request
def post(path, body):
    r = urllib.request.Request("http://127.0.0.1:8099" + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=1800))
P = ["Write a Python function that parses ISO-8601 dates, with unit tests.", "Explain the history of the Roman Empire in detail.",
     "Prove that there are infinitely many primes of the form 4k+3. Be rigorous.",
     "Refactor this JavaScript callback code to async/await and explain each change: fs.readFile(a, (e, d) => { if (e) cb(e); else fs.writeFile(b, d, cb); });"]
s = [post("/v1/chat/completions", {"messages": [{"role": "user", "content": p}], "max_tokens": 1500, "reasoning_effort": "low", "seed": 1})["timings"]["predicted_per_second"] for p in P]
t = open(sys.argv[1]).read()
deep = post("/completion", {"prompt": t[:240000], "n_predict": 400, "cache_prompt": False})["timings"]
out = f"short mean {sum(s)/len(s):.1f} tok/s {[round(x,1) for x in s]}; depth {deep['prompt_n']} tok decode {deep['predicted_per_second']:.1f} tok/s"
if sys.argv[2] == "yes":
    for n in (20000, 80000):
        d = post("/completion", {"prompt": (t * 2)[: n * 4], "n_predict": 200, "cache_prompt": False})["timings"]
        out += f"; fit {d['prompt_n']} tok ok"
print(out)
EOF
  local rc=$?; kill $mon 2>/dev/null; echo "peak $(sort -n logs/s1_mem.tmp | tail -1) MiB"; return $rc
}
case_() {  # $1 name, $2 bin, $3 graphs, $4 fit yes/no, rest: args
  local name=$1 bin=$2 g=$3 fit=$4; shift 4; grep -q "^$name	" $R && return
  local d; d=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
  if start $bin $g logs/$name.log "$@"; then res=$(measure $fit 2>&1 | tr '\n' ' '); else res="LOAD FAILED: $(grep -m1 -E 'out of memory|failed' logs/$name.log)"; fi
  echo -e "$name\t$d\t$res; OOM lines $(grep -c 'out of memory' logs/$name.log)" | tee -a $R; stop
}
P=(--spec-draft-sampling probabilistic)
case_ Q1_pin_off_n5_prob      $PIN off no  --spec-draft-n-max 5 "${P[@]}"
case_ Q1_pin_off_n5_greedy    $PIN off no  --spec-draft-n-max 5
case_ Q2_br_on_n5_prob_dkv8   $BR  on  yes --spec-draft-n-max 5 "${P[@]}" -ctkd q8_0 -ctvd q8_0
case_ Q2_br_off_n5_prob_dkv8  $BR  off no  --spec-draft-n-max 5 "${P[@]}" -ctkd q8_0 -ctvd q8_0
case_ Q3_br_on_n4_prob_dkv8   $BR  on  no  --spec-draft-n-max 4 "${P[@]}" -ctkd q8_0 -ctvd q8_0
case_ Q3_br_on_n6_prob_dkv8   $BR  on  no  --spec-draft-n-max 6 "${P[@]}" -ctkd q8_0 -ctvd q8_0
case_ Q3_br_on_n8_prob_dkv8   $BR  on  yes --spec-draft-n-max 8 "${P[@]}" -ctkd q8_0 -ctvd q8_0
echo "S1 DONE"
