#!/usr/bin/env bash
# E3 ablations of methods already in the bundle (EXPERIMENTS.md, E3). Restart-safe: one JSON per result in
# results/, existing results are skipped. Needs the whole GPU; run with the gateway stopped.
#   E3a  MTP self-speculative decoding (Gloeckle et al. 2024): off vs draft n-max 1..4, decode tok/s + acceptance
#   E3b  KV-cache quantization with mainline Hadamard rotation (QuaRot / TurboQuant principle):
#        KLD@32K vs Q8_0 (f16 KV) for K/V types f16, q8_0/q4_0, q5_0/q4_0, q4_0/q4_0 on the shipped weights
set -uo pipefail
cd "$(dirname "$0")"
ROOT=$(cd .. && pwd); BIN=$ROOT/llama.cpp/build/bin; B=$ROOT/bundle
W=$ROOT/gguf/Qwen3.8-27B-UD-Q5_K_M.gguf
mkdir -p results logs

serve() {  # $@ extra args; starts the fidelity command with model W at 106K, graphs off (shipped config)
  mapfile -d '' cmd < <(python3 "$B/gateway.py" --server-cmd fidelity 8081)
  cmd[2]=$W
  GGML_CUDA_DISABLE_GRAPHS=1 "${cmd[@]}" -c 106496 "$@" > logs/server.log 2>&1 &
  SP=$!
  until curl -sf localhost:8081/health >/dev/null; do kill -0 $SP 2>/dev/null || return 1; sleep 2; done
}

PROMPTS=("Write a Python function that parses ISO-8601 dates, with unit tests."
         "Explain the history of the Roman Empire in detail."
         "Prove that there are infinitely many primes of the form 4k+3. Be rigorous."
         "Refactor this JavaScript callback code to async/await and explain each change: fs.readFile(a, (e, d) => { if (e) cb(e); else fs.writeFile(b, d, cb); });")

for cfg in off 1 2 3 4 5 6; do
  out=results/E3a_mtp_$cfg.json; [ -s $out ] && continue
  if [ $cfg = off ]; then
    # drop the --spec-* pair from the fidelity args by overriding with a draft-free run
    mapfile -d '' cmd < <(python3 "$B/gateway.py" --server-cmd fidelity 8081); cmd[2]=$W
    clean=(); skip=0; for a in "${cmd[@]}"; do if [ $skip = 1 ]; then skip=0; continue; fi
      case $a in --spec-type|--spec-draft-n-max) skip=1;; *) clean+=("$a");; esac; done
    GGML_CUDA_DISABLE_GRAPHS=1 "${clean[@]}" -c 106496 > logs/server.log 2>&1 & SP=$!
    until curl -sf localhost:8081/health >/dev/null; do kill -0 $SP 2>/dev/null || break; sleep 2; done
  else
    serve --spec-draft-n-max $cfg || { echo "server failed for $cfg"; continue; }
  fi
  python3 - "$out" "$cfg" "${PROMPTS[@]}" <<'EOF'
import json, sys, urllib.request
out, cfg, prompts = sys.argv[1], sys.argv[2], sys.argv[3:]
rows = []
for p in prompts:
    body = {"messages": [{"role": "user", "content": p}], "max_tokens": 1500, "reasoning_effort": "low", "seed": 1}
    r = urllib.request.Request("http://127.0.0.1:8081/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = json.load(urllib.request.urlopen(r, timeout=900))["timings"]
    rows.append({"prompt": p[:40], "tok_s": t["predicted_per_second"], "n": t["predicted_n"],
                 "draft_n": t.get("draft_n", 0), "accepted": t.get("draft_n_accepted", 0)})
mean = sum(x["tok_s"] for x in rows) / len(rows)
json.dump({"experiment": "E3a", "mtp": cfg, "mean_tok_s": mean, "per_prompt": rows}, open(out + ".tmp", "w"), indent=1)
import os; os.replace(out + ".tmp", out)
print(f"E3a mtp={cfg}: mean {mean:.1f} tok/s", [round(x["tok_s"], 1) for x in rows])
EOF
  kill $SP; wait $SP 2>/dev/null; sleep 3
done

for kv in f16:f16 q8_0:q4_0 q5_0:q4_0 q4_0:q4_0 q8_0:q8_0; do
  k=${kv%:*}; v=${kv#*:}; out=results/E3b_kv_${k}_${v}.json; [ -s $out ] && continue
  "$BIN/llama-perplexity" -m "$W" -f "$ROOT/quant/heldout.txt" -c 32768 -b 2048 -fa on -ctk $k -ctv $v \
    --kl-divergence-base /mnt/ml_data/qwen38/logits/q8-32k.bin --kl-divergence > logs/E3b_kv_${k}_${v}.log 2>&1
  python3 - logs/E3b_kv_${k}_${v}.log "$out" "$k" "$v" <<'EOF'
import json, os, re, sys
log, out, k, v = sys.argv[1:]
t = open(log).read()
g = lambda pat: float(re.search(pat, t).group(1))
res = {"experiment": "E3b", "weights": "UD-Q5_K_M", "k": k, "v": v,
       "mean_kld": g(r"Mean\s+KLD:\s+([\d.]+)"), "kld_99": g(r"99\.0%\s+KLD:\s+([\d.]+)"),
       "same_top": g(r"Same top p:\s+([\d.]+)")}
json.dump(res, open(out + ".tmp", "w"), indent=1); os.replace(out + ".tmp", out)
print("E3b", res)
EOF
done
echo "E3 DONE"
