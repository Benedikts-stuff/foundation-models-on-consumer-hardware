#!/usr/bin/env bash
# T1c/T3c (after run_v3_tests.sh): vote profile with -kvu (one unified KV stream). With one stream, split_equal is
# non-sequential (src/llama-memory-hybrid.cpp:85-92), so the slot pair [0, 2] left when slot 1 finishes first also
# stays in one ubatch (P2 alone fixes only consecutive ids). T1c: per-slot decode speed as in T1; T3c: real-load fit of
# the shipped vote profile (headQ8 weights, build-v3). Appends to results/V3.tsv; restart-safe.
set -uo pipefail
cd "$(dirname "$0")"
ROOT=$(cd .. && pwd); V3=$ROOT/llama.cpp-branch/build-v3/bin
Q5=$ROOT/gguf/Qwen3.8-27B-UD-Q5_K_M.gguf; HQ=$ROOT/gguf/q38-Q5KM-headQ8.gguf; HELD=$ROOT/quant/heldout.txt; R=results/V3.tsv
while pgrep -f 'run_v3_tests.sh|rebuild_v3.sh|cmake --build build-v3|bin/llama-server|bin/llama-perplexity|lm_eval' >/dev/null; do sleep 30; done
rec() { echo -e "$1\t$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)\t$2" | tee -a $R; }
done_() { grep -q "^$1	" $R; }
id=T1c_vote_speed_v3_kvu
if ! done_ $id; then
  "$V3/llama-server" -m $Q5 -ngl 99 -fa on --jinja --no-context-shift --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 \
    --host 127.0.0.1 --port 8099 -c 122880 -np 3 -ctk q8_0 -ctv q8_0 -kvu > logs/$id.log 2>&1 & SP=$!
  until curl -sf localhost:8099/health >/dev/null; do kill -0 $SP 2>/dev/null || break; sleep 2; done
  for k in 1 2 3 4; do
    python3 -c "import json,urllib.request; t=open('$HELD').read(); b={'prompt': t[$k*9000:$k*9000+8000], 'n_predict': 800, 'n_cmpl': 3, 'cache_prompt': False}; urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:8099/completion', json.dumps(b).encode(), {'Content-Type':'application/json'}), timeout=1800).read()"
  done
  kill $SP; wait $SP 2>/dev/null; sleep 3
  rec $id "$(grep -E 'print_timing: id +[0-9] \| task [0-9]+ \|        eval time' logs/$id.log | sed -E 's/.*id +([0-9]).*, +([0-9.]+) tokens per second.*/s\1:\2/' | tr '\n' ' ')"
fi
id=T3c_fit_headQ8_v3_vote_kvu
done_ $id || rec $id "$(N_CMPL=3 PROFILE=vote SIZES=20000 LLAMA_SERVER_BIN=$V3/llama-server "$ROOT/bundle/test_vram.sh" $HQ 2>&1 | tr '\n' ' ')"
echo "T1c DONE"
