#!/usr/bin/env bash
# E6: headline comparison on the same prompts and text. Restart-safe (one JSON per config and metric in results/).
#   C0     community default: UD-Q4_K_XL, KV q8_0/q8_0, MTP n-max 2, CUDA graphs on, 131K   (plan's C0 definition)
#   PLAN   build-plan Fidelity on the fallback weights: UD-Q4_K_XL, KV q8_0/q4_0, MTP n-max 2, graphs on, 131K
#   FINAL  shipped main: UD-Q5_K_M, KV q8_0/q8_0, MTP n-max 5, graphs off, 106K
# Speed: same 4 prompts as E3a. Fidelity: KLD@32K vs Q8_0 with the config's KV types.
set -uo pipefail
cd "$(dirname "$0")"
ROOT=$(cd .. && pwd); BIN=$ROOT/llama.cpp/build/bin; B=$ROOT/bundle
mkdir -p results logs
while pgrep -f 'run_ablations.sh|run_validate.sh|run_lqer_eval.sh|bin/llama-server|bin/llama-perplexity' >/dev/null; do sleep 30; done
Q4=$ROOT/gguf/Qwen3.8-27B-UD-Q4_K_XL.gguf; Q5=$ROOT/gguf/Qwen3.8-27B-UD-Q5_K_M.gguf
declare -A CFG=(
  [C0]="$Q4|131072|q8_0|q8_0|2|on"
  [PLAN]="$Q4|131072|q8_0|q4_0|2|on"
  [FINAL]="$Q5|106496|q8_0|q8_0|5|off"
)
PROMPTS=("Write a Python function that parses ISO-8601 dates, with unit tests."
         "Explain the history of the Roman Empire in detail."
         "Prove that there are infinitely many primes of the form 4k+3. Be rigorous."
         "Refactor this JavaScript callback code to async/await and explain each change: fs.readFile(a, (e, d) => { if (e) cb(e); else fs.writeFile(b, d, cb); });")
for name in C0 PLAN FINAL; do
  IFS='|' read -r w ctx k v n graphs <<< "${CFG[$name]}"
  genv=(); [ $graphs = off ] && genv=(GGML_CUDA_DISABLE_GRAPHS=1)
  out=results/E6_speed_$name.json
  if [ ! -s $out ]; then
    mapfile -d '' cmd < <(python3 "$B/gateway.py" --server-cmd fidelity 8081); cmd[2]=$w
    env "${genv[@]}" "${cmd[@]}" -c $ctx -ctk $k -ctv $v --spec-draft-n-max $n > logs/E6_server_$name.log 2>&1 & SP=$!
    until curl -sf localhost:8081/health >/dev/null; do kill -0 $SP 2>/dev/null || { echo "server failed: $name"; exit 1; }; sleep 2; done
    python3 - "$out" "$name" "${PROMPTS[@]}" <<'EOF'
import json, os, sys, urllib.request
out, name, prompts = sys.argv[1], sys.argv[2], sys.argv[3:]
rows = []
for p in prompts:
    body = {"messages": [{"role": "user", "content": p}], "max_tokens": 1500, "reasoning_effort": "low", "seed": 1}
    r = urllib.request.Request("http://127.0.0.1:8081/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = json.load(urllib.request.urlopen(r, timeout=900))["timings"]
    rows.append({"prompt": p[:40], "tok_s": t["predicted_per_second"], "draft_n": t.get("draft_n", 0), "accepted": t.get("draft_n_accepted", 0)})
mean = sum(x["tok_s"] for x in rows) / len(rows)
json.dump({"experiment": "E6", "config": name, "mean_tok_s": mean, "per_prompt": rows}, open(out + ".tmp", "w"), indent=1)
os.replace(out + ".tmp", out)
print(f"E6 speed {name}: mean {mean:.1f} tok/s", [round(x["tok_s"], 1) for x in rows], flush=True)
EOF
    kill $SP; wait $SP 2>/dev/null; sleep 3
  fi
  out=results/E6_kld_$name.json
  if [ ! -s $out ]; then
    "$BIN/llama-perplexity" -m $w -f "$ROOT/quant/heldout.txt" -c 32768 -b 2048 -fa on -ctk $k -ctv $v \
      --kl-divergence-base /mnt/ml_data/qwen38/logits/q8-32k.bin --kl-divergence > logs/E6_kld_$name.log 2>&1
    python3 - logs/E6_kld_$name.log "$out" "$name" <<'EOF'
import json, os, re, sys
log, out, name = sys.argv[1:]
t = open(log).read(); g = lambda pat: float(re.search(pat, t).group(1))
res = {"experiment": "E6", "config": name, "mean_kld": g(r"Mean\s+KLD:\s+([\d.]+)"), "kld_99": g(r"99\.0%\s+KLD:\s+([\d.]+)"), "same_top": g(r"Same top p:\s+([\d.]+)")}
json.dump(res, open(out + ".tmp", "w"), indent=1); os.replace(out + ".tmp", out); print("E6 kld", res, flush=True)
EOF
  fi
done
# vision profile with the shipped KV types
if ! grep -q '^V8_' results/V.tsv 2>/dev/null; then
  d=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
  echo -e "V8_vision_q5_q8q8_64K\t$d\t$(GGML_CUDA_DISABLE_GRAPHS=1 PROFILE=vision SIZES="20000 40000" "$B/test_vram.sh" $Q5 2>&1 | tr '\n' ' ')" | tee -a results/V.tsv
fi
echo "E6 DONE"
