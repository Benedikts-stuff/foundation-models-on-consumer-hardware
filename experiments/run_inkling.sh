#!/usr/bin/env bash
# E10 (audit P6, team OK 2026-11-29): Inkling-2-Mini (UD-Q4_K_XL, NVFP4 experts) on the RTX 3090 with our serving recipe
# (bundle/profiles-inkling.json: KV q8_0/q8_0, FA, CUDA graphs, DSpark drafter with probabilistic drafting, -kvu vote)
# and the fixed gateway (stop strings on the answer only; close_thinking via the server-rendered continuation; same
# budget as Qwen E4d: 30,720 thinking + 8,192 answer). Starts after E4d.
#   I1  real-load fit + speed: 131K with the drafter (probabilistic; greedy; depth 2), f16 KV, no drafter; 262K; vote
#       -> results/INK.tsv. Unsloth guide (https://unsloth.ai/docs/models/inkling-2-mini): depth 2 old / 3 new DSpark.
#   I2  AIME 2025 + 2024 single attempts (60), paired with Qwen E4d_fix single                -> results/INK_*
#   I3  AIME votes (60, gated), paired with Qwen E4d vote                                           -> results/INK_*
# Restart-safe (TSV ids, lm-eval cache). Stop any time; rerun continues.
set -uo pipefail
cd "$(dirname "$0")"
ROOT=$(cd .. && pwd); B=$ROOT/bundle; LMEVAL=$ROOT/evalenv/bin/lm_eval
M=/mnt/ml_data/inkling/Inkling-2-Mini-UD-Q4_K_XL.gguf
R=results/INK.tsv; mkdir -p results logs cache; [ -f $R ] || echo -e "case\tdesktop_mib\tresult" > $R
while pgrep -f 'run_e4d_fix.sh|run_e4d.sh|bin/llama-server|bin/llama-perplexity|lm_eval' >/dev/null; do sleep 60; done
rec() { echo -e "$1\t$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)\t$2" | tee -a $R; }
done_() { grep -q "^$1	" $R; }
export GW_PROFILES=$B/profiles-inkling.json

fit() {  # id profile sizes ctx [n_cmpl]
  done_ $1 || rec $1 "$(N_CMPL=${5:-1} PROFILE=$2 SIZES="$3" "$B/test_vram.sh" $M -c $4 2>&1 | tr '\n' ' ')"  # $4 unquoted: ctx + extra flags
}
fit I1_fit_fidelity_131k fidelity "20000 80000" 131072
fit I1_fit_fidelity_131k_greedy fidelity "20000 80000" "131072 --spec-draft-sampling greedy"  # upstream default; at temp 1.0 only q-sampled drafts get rejection sampling
fit I1_fit_fidelity_131k_nmax2 fidelity "20000 80000" "131072 --spec-draft-n-max 2"   # guide: 2 for the old drafter
fit I1_fit_fidelity_131k_f16kv fidelity "20000 80000" "131072 -ctk f16 -ctv f16"      # guide: q8 KV once used more than f16
fit I1_fit_nospec_131k   nospec   "20000 80000" 131072
fit I1_fit_fidelity_262k fidelity "20000 80000 120000" 262144
fit I1_fit_vote_120k     vote     20000 122880 3
grep -q "^I1_fit_fidelity_131k	.*OOM in log: 0" $R && ! grep -q "^I1_fit_fidelity_131k	.*FAILED" $R \
  || { echo "Inkling does not fit at 131K with the drafter; stopping before AIME" >&2; exit 1; }

gw_pid() { ps -eo pid,args | awk '$2=="python3" && $3 ~ /gateway.py$/ {print $1}'; }
GW_NO_ADAPT=1 GW_EFFORT=high GW_LADDER_AT=1000000,1000000,1000000 \
  GW_VOTE_LOG="$PWD/results/INK_vote.jsonl" GW_EMPTY_LOG="$PWD/results/INK_empty.jsonl" \
  GW_SINGLE_LOG="$PWD/results/INK_single.jsonl" setsid python3 "$B/gateway.py" > logs/INK_gateway.log 2>&1 &
until grep -q 'ready on' logs/INK_gateway.log; do grep -q Traceback logs/INK_gateway.log && { echo "gateway failed" >&2; exit 1; }; sleep 3; done
trap 'kill -TERM $(gw_pid) 2>/dev/null' EXIT
# GPU correctness first (the guide needs per-expert NVFP4 scales; CPU gave 391): garbage here would waste the AIME hours
python3 -c "
import json, urllib.request
b = {'model': 'qwen38', 'messages': [{'role': 'user', 'content': 'What is 17*23? Answer with the number only.'}], 'max_tokens': 256}
r = json.load(urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:8080/v1/chat/completions', json.dumps(b).encode(), {'Content-Type': 'application/json'}), timeout=900))
c = r['choices'][0]['message'].get('content') or ''; print('GPU sanity:', repr(c[-80:])); assert '391' in c" || { echo "GPU output wrong; stopping" >&2; exit 1; }

run() {  # $1 task, $2 model, $3 extra lm-eval args, $4 result dir
  [ -d "$4" ] && { echo "skip $4"; return 0; }
  "$LMEVAL" --model local-chat-completions \
    --model_args "model=$2,base_url=http://127.0.0.1:8080/v1/chat/completions,num_concurrent=1,tokenized_requests=False,timeout=7200,max_retries=3" \
    --apply_chat_template --tasks "$1" --log_samples --output_path "$4.tmp" --use_cache "cache/INK_$1_$2" $3 \
    > "logs/$(basename "$4").log" 2>&1 || { echo "lm-eval failed for $4" >&2; return 1; }
  mv "$4.tmp" "$4"
  grep -A3 '^|Tasks' "logs/$(basename "$4").log" | tail -1
}
run aime25 qwen38 "--limit 2" results/INK_smoke_single || exit 1
f=$(find results/INK_smoke_single -name 'results*.json' | head -1)
python3 -c "import json; r=json.load(open('$f'))['results']['aime25']; assert 'exact_match,none' in r, r; print('smoke OK', r)" || exit 1
for task in aime25 aime24; do run $task qwen38 "" results/INK_${task}_single || exit 1; done
# I3 gate (team 2026-11-30): votes only if Inkling single is within 3/60 of Qwen E4d_fix single, or needs <= 60 % of its
# seconds per problem (ink_vote_gate.py; decision recorded in INK.tsv)
g=$(python3 ink_vote_gate.py 2>&1); gr=$?; done_ I3_gate || rec I3_gate "$g"
[ $gr -eq 0 ] && for task in aime25 aime24; do run $task qwen38-vote "" results/INK_${task}_vote || exit 1; done
echo "INKLING DONE"
