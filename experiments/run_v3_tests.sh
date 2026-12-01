#!/usr/bin/env bash
# v3 tests after E4c (results/V3.tsv, restart-safe):
#   T1  P2 slot-order fix: per-slot decode speed of 4 consecutive n_cmpl=3 requests (the LRU parent slot rotates),
#       old branch build vs build-v3. Expectation: old shows ~half speed whenever the parent is slot 1 or 2; v3 never.
#   T2  knapsack: KLD@32K of UD-Q5_K_M with output.weight Q8_0 (q38-Q5KM-headQ8) with f16 KV (vs 0.00209) and q8/q8 (vs 0.00206)
#   T3  real-load fit of headQ8 + v3: fidelity 106K graphs on, vote 3 x 40K
set -uo pipefail
cd "$(dirname "$0")"
ROOT=$(cd .. && pwd); OLD=$ROOT/llama.cpp-branch/build/bin; V3=$ROOT/llama.cpp-branch/build-v3/bin
Q5=$ROOT/gguf/Qwen3.8-27B-UD-Q5_K_M.gguf; HQ=$ROOT/gguf/q38-Q5KM-headQ8.gguf; HELD=$ROOT/quant/heldout.txt
R=results/V3.tsv; mkdir -p logs results; [ -f $R ] || echo -e "case\tdesktop_mib\tresult" > $R
while pgrep -f 'run_e4c.sh|bin/llama-server|bin/llama-perplexity|lm_eval' >/dev/null; do sleep 60; done
rec() { echo -e "$1\t$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)\t$2" | tee -a $R; }
done_() { grep -q "^$1	" $R; }

# T2: KLD of the headQ8 splice (existing branch build; P2/P5 do not touch f16 or q8_0 KV)
for kv in f16:f16 q8_0:q8_0; do
  k=${kv%:*}; v=${kv#*:}; id=T2_kld_headQ8_${k}_$v; done_ $id && continue
  "$OLD/llama-perplexity" -m $HQ -f $HELD -c 32768 -b 2048 -fa on -ctk $k -ctv $v \
    --kl-divergence-base /mnt/ml_data/qwen38/logits/q8-32k.bin --kl-divergence > logs/$id.log 2>&1
  rec $id "$(grep -E '^(Mean +KLD|99\.0% +KLD|Same top p)' logs/$id.log | tr -s ' ' | paste -sd ';')"
done

# T3: fit of headQ8 in the shipped profiles (existing branch build; P2/P5 do not change memory) (bundle/test_vram.sh with a temporary binary override)
for prof in fidelity vote; do
  id=T3_fit_headQ8_v3_$prof; done_ $id && continue
  sizes="20000 80000"; extra=(); [ $prof = vote ] && { sizes=20000; extra=(N_CMPL=3); }
  out=$(env "${extra[@]}" PROFILE=$prof SIZES="$sizes" LLAMA_SERVER_BIN=$OLD/llama-server "$ROOT/bundle/test_vram.sh" $HQ 2>&1 | tr '\n' ' ')
  rec $id "$out"
done
# wait for build-v3 and its rebuild with the P5 kernel, then T1 (needs P2) and T4 (needs P5)
while pgrep -f 'rebuild_v3.sh|cmake --build build-v3' >/dev/null; do sleep 30; done
[ -x $V3/llama-server ] && [ -x $V3/llama-perplexity ] || { echo "build-v3 missing" >&2; exit 1; }
# T1: same vote profile flags as bundle/profiles.json (3 slots, 120K, KV q8/q8, graphs on)
for b in old v3; do
  id=T1_vote_speed_$b; done_ $id && continue
  bin=$OLD; [ $b = v3 ] && bin=$V3
  "$bin/llama-server" -m $Q5 -ngl 99 -fa on --jinja --no-context-shift --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 \
    --host 127.0.0.1 --port 8099 -c 122880 -np 3 -ctk q8_0 -ctv q8_0 > logs/$id.log 2>&1 & SP=$!
  until curl -sf localhost:8099/health >/dev/null; do kill -0 $SP 2>/dev/null || break; sleep 2; done
  for k in 1 2 3 4; do
    python3 -c "import json,urllib.request; t=open('$HELD').read(); b={'prompt': t[$k*9000:$k*9000+8000], 'n_predict': 800, 'n_cmpl': 3, 'cache_prompt': False}; urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:8099/completion', json.dumps(b).encode(), {'Content-Type':'application/json'}), timeout=1800).read()"
  done
  kill $SP; wait $SP 2>/dev/null; sleep 3
  speeds=$(grep -E 'print_timing: id +[0-9] \| task [0-9]+ \|        eval time' logs/$id.log | sed -E 's/.*id +([0-9]).*, +([0-9.]+) tokens per second.*/s\1:\2/' | tr '\n' ' ')
  rec $id "$speeds"
done

id=T4_kld_q5_q8_q4_P5refit
if ! done_ $id; then
  "$V3/llama-perplexity" -m $Q5 -f $HELD -c 32768 -b 2048 -fa on -ctk q8_0 -ctv q4_0 \
    --kl-divergence-base /mnt/ml_data/qwen38/logits/q8-32k.bin --kl-divergence > logs/$id.log 2>&1
  rec $id "$(grep -E '^(Mean +KLD|99\.0% +KLD|Same top p)' logs/$id.log | tr -s ' ' | paste -sd ';')"
fi
echo "V3 TESTS DONE"
