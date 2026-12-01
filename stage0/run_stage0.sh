#!/usr/bin/env bash
# Stage 0 of the llama.cpp branch plan (reports/Neue Methoden für llama.cpp Branch.md): measurements before any
# new code. Compares the pinned build (b12819 + perplexity patch) with branch qwen38-stage1 (+ PR #31802 fused
# quantized-KV dequant in the CUDA flash-attention kernels). Needs the whole GPU: waits until E4 and every other
# llama process has finished. Restart-safe: each finished step is a line in results.tsv and is skipped on rerun.
#   ./run_stage0.sh          run all steps
#   DRY=1 ./run_stage0.sh    print the commands only (no GPU)
set -uo pipefail
cd "$(dirname "$0")"
ROOT=$(cd .. && pwd)
PIN=$ROOT/llama.cpp/build/bin            # pinned build used by the bundle (do not modify)
BR=$ROOT/llama.cpp-branch/build/bin      # branch build
W=$ROOT/gguf/Qwen3.8-27B-UD-Q5_K_M.gguf
HELD=$ROOT/quant/heldout.txt
BASE=/mnt/ml_data/qwen38/logits/q8-32k.bin
R=results.tsv; mkdir -p logs; [ -f $R ] || echo -e "step\tdesktop_mib\tresult" > $R
DRY=${DRY:-}

if [ -z "$DRY" ]; then
  while pgrep -f 'run_e4_selfconsistency.sh|run_e2_head.sh|run_e6.sh|run_validate.sh|bin/llama-server|bin/llama-perplexity|lm_eval' >/dev/null; do sleep 60; done
fi

# shipped main config (bundle/profiles.json fidelity, graphs off): Q5, KV q8/q8, MTP n-max 5
COMMON=(-m "$W" --alias qwen38 -ngl 99 -fa on --jinja --no-context-shift --ctx-checkpoints 32
        --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --host 127.0.0.1 --port 8099 -np 1
        -ctk q8_0 -ctv q8_0 --spec-type draft-mtp)

done_() { grep -q "^$1	" $R; }
record() { echo -e "$1\t$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null)\t$2" | tee -a $R; }
SP=
start() {  # $1 bin dir, $2 log, rest: extra args; env GRAPHS=off disables CUDA graphs
  local bin=$1 log=$2; shift 2
  local env=(); [ "${GRAPHS:-off}" = off ] && env=(GGML_CUDA_DISABLE_GRAPHS=1)
  if [ -n "$DRY" ]; then echo "DRY: ${env[*]} $bin/llama-server ${COMMON[*]} $*"; return 0; fi
  env "${env[@]}" "$bin/llama-server" "${COMMON[@]}" "$@" > "$log" 2>&1 & SP=$!
  until curl -sf localhost:8099/health >/dev/null; do kill -0 $SP 2>/dev/null || return 1; sleep 2; done
}
stop() { [ -n "$DRY" ] && return 0; kill $SP 2>/dev/null; wait $SP 2>/dev/null; sleep 3; }
server_mib() { nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | awk -F', ' -v p=$SP '$1==p {print $2}'; }

# --- S0a: buffer sizes and idle VRAM (pinned vs branch, draft KV f16 vs q8_0) ---------------------------------
for b in pin br; do for d in f16 q8_0; do
  id=S0a_${b}_draftkv_$d; done_ $id && continue
  bin=$PIN; [ $b = br ] && bin=$BR
  start $bin logs/$id.log -c 106496 --spec-draft-n-max 5 -ctkd $d -ctvd $d -v || { record $id "LOAD FAILED"; stop; continue; }
  [ -n "$DRY" ] && continue
  lines=$(grep -E 'KV buffer size|compute buffer size' logs/$id.log | sed 's/^.*: *//' | tr -s ' ' | paste -sd ';')
  record $id "server $(server_mib) MiB; $lines"
  stop
done; done

# --- S0b: same greedy output on pinned and branch (PR #31802 claims bit-identical) -----------------------------
gen() {  # prints the completion text of a fixed greedy request
  python3 - <<'EOF'
import json, urllib.request
out = []
for p in ["Write a Python function that merges overlapping intervals, with tests.", "Explain how a B-tree insertion works."]:
    body = {"messages": [{"role": "user", "content": p}], "max_tokens": 400, "temperature": 0.0, "top_k": 1,
            "seed": 1, "reasoning_effort": "low"}
    r = urllib.request.Request("http://127.0.0.1:8099/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    m = json.load(urllib.request.urlopen(r, timeout=900))["choices"][0]["message"]
    out.append((m.get("reasoning_content") or "") + "\n" + (m.get("content") or ""))
print(json.dumps(out))
EOF
}
if ! done_ S0b_identity; then
  start $PIN logs/S0b_pin.log -c 106496 --spec-draft-n-max 5 && { [ -n "$DRY" ] || gen > logs/S0b_pin.json; }; stop
  start $BR  logs/S0b_br.log  -c 106496 --spec-draft-n-max 5 && { [ -n "$DRY" ] || gen > logs/S0b_br.json; }; stop
  [ -n "$DRY" ] || record S0b_identity "$(cmp -s logs/S0b_pin.json logs/S0b_br.json && echo IDENTICAL || echo DIFFERENT) (greedy, MTP n5, 2 prompts x 400 tokens)"
fi

# --- S0c: KLD@32K with the branch perplexity (q8/q8 must reproduce 0.00206; new: q8/q5, q5/q5) ----------------
for kv in q8_0:q8_0 q8_0:q5_0 q5_0:q5_0; do
  k=${kv%:*}; v=${kv#*:}; id=S0c_kld_${k}_$v; done_ $id && continue
  cmd=("$BR/llama-perplexity" -m "$W" -f "$HELD" -c 32768 -b 2048 -fa on -ctk $k -ctv $v --kl-divergence-base "$BASE" --kl-divergence)
  if [ -n "$DRY" ]; then echo "DRY: ${cmd[*]}"; continue; fi
  "${cmd[@]}" > logs/$id.log 2>&1
  record $id "$(grep -E '^(Mean +KLD|99\.0% +KLD|Same top p)' logs/$id.log | tr -s ' ' | paste -sd ';')"
done

# --- S0d: real-load fit with the branch (draft KV q8_0): graphs on at 106K, 131K graphs on/off ----------------
load() {  # 20K and 80K prefill + 200 tokens; prints peak card VRAM and decode speeds
  [ -n "$DRY" ] && return 0
  ( while kill -0 $SP 2>/dev/null; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; sleep 0.5; done ) > logs/mem.tmp & local mon=$!
  local res=""
  for n in 20000 80000; do
    res+=$(python3 - "$HELD" $n <<'EOF'
import json, sys, urllib.request
t = open(sys.argv[1]).read(); n = int(sys.argv[2])
body = {"prompt": (t * 2)[: n * 4], "n_predict": 200, "cache_prompt": False}
try:
    r = urllib.request.Request("http://127.0.0.1:8099/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
    d = json.load(urllib.request.urlopen(r, timeout=1800)); t = d["timings"]
    print(f"{t['prompt_n']} tok prefill {t['prompt_per_second']:.0f}/s decode {t['predicted_per_second']:.1f}/s (n={t['predicted_n']}); ", end="")
except Exception as e:
    print(f"REQUEST FAILED ({type(e).__name__}); ", end="")
EOF
)
  done
  kill $mon 2>/dev/null
  echo "$res peak $(sort -n logs/mem.tmp | tail -1) MiB"
}
for c in "106496 on" "131072 on" "131072 off"; do
  set -- $c; id=S0d_fit_${1}_graphs_$2; done_ $id && continue
  GRAPHS=$2 start $BR logs/$id.log -c $1 --spec-draft-n-max 5 -ctkd q8_0 -ctvd q8_0 || { record $id "LOAD FAILED: $(grep -m1 -E 'out of memory|failed' logs/$id.log)"; stop; continue; }
  out=$(load); [ -n "$DRY" ] || record $id "$out; OOM lines $(grep -c 'out of memory' logs/$id.log)"
  stop
done

# --- S0e: speed, pinned vs branch: 4 short prompts (as E3a/E6) and one decode at 60K depth ---------------------
speed() {
  [ -n "$DRY" ] && return 0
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
print(f"short mean {sum(s)/len(s):.1f} tok/s {[round(x,1) for x in s]}; depth {deep['prompt_n']} tok: decode {deep['predicted_per_second']:.1f} tok/s")
EOF
}
for b in pin br; do
  id=S0e_speed_$b; done_ $id && continue
  bin=$PIN; [ $b = br ] && bin=$BR
  start $bin logs/$id.log -c 106496 --spec-draft-n-max 5 || { record $id "LOAD FAILED"; stop; continue; }
  out=$(speed); [ -n "$DRY" ] || record $id "$out"
  stop
done

# --- S0f: draft-length knobs that need no code: n-max x p-min, and probabilistic draft sampling (branch) ------
for c in "5 0 greedy" "6 0 greedy" "8 0 greedy" "6 0.5 greedy" "8 0.5 greedy" "8 0.75 greedy" "5 0 probabilistic" "8 0.5 probabilistic"; do
  set -- $c; id=S0f_n$1_pmin$2_$3; done_ $id && continue
  start $BR logs/$id.log -c 106496 --spec-draft-n-max $1 --spec-draft-p-min $2 --spec-draft-sampling $3 || { record $id "LOAD FAILED"; stop; continue; }
  out=$(speed); [ -n "$DRY" ] || record $id "$out"
  stop
done
echo "STAGE0 DONE"
