#!/usr/bin/env bash
# E4c: E4 repeated with the fixed vote profile (3 x 40K per-slot context instead of 3 x 32K; E4b showed 18 % of vote
# attempts cut at 32K) on the shipped branch build (PR #31802, CUDA graphs on). Single-attempt reference stays E4b
# (branch output is bit-identical, E7 S0b). Separate cache, vote log and result dirs from E4. Restart-safe.
set -uo pipefail
cd "$(dirname "$0")"
ROOT=$(cd .. && pwd); LMEVAL=$ROOT/evalenv/bin/lm_eval
mkdir -p results logs cache
while pgrep -f 'run_validate2.sh|run_s1.sh|run_e4b_single.sh|bin/llama-server|bin/llama-perplexity|lm_eval' >/dev/null; do sleep 60; done
gw_pid() { ps -eo pid,args | awk '$2=="python3" && $3=="gateway.py" {print $1}'; }

# ladder thresholds out of reach: the run must stay at level 1 (vote on, full budget) for its whole length
GW_VOTE_LOG="$PWD/results/E4c_vote.jsonl" GW_LADDER_AT=1000000,1000000,1000000 setsid "$ROOT/bundle/start.sh" > logs/E4c_gateway.log 2>&1 &
until grep -q Endpoint logs/E4c_gateway.log; do grep -q Traceback logs/E4c_gateway.log && { echo "gateway failed" >&2; exit 1; }; sleep 3; done
trap 'kill -TERM $(gw_pid) 2>/dev/null' EXIT

run() {  # $1 task, $2 model, $3 extra lm-eval args, $4 result dir
  [ -d "$4" ] && { echo "skip $4"; return 0; }
  "$LMEVAL" --model local-chat-completions \
    --model_args "model=$2,base_url=http://127.0.0.1:8080/v1/chat/completions,num_concurrent=1,tokenized_requests=False,timeout=7200,max_retries=3" \
    --apply_chat_template --tasks "$1" --log_samples --output_path "$4.tmp" --use_cache "cache/E4c_$1_$2" $3 \
    > "logs/$(basename "$4").log" 2>&1 || { echo "lm-eval failed for $4" >&2; return 1; }
  mv "$4.tmp" "$4"
  grep -A3 '^|Tasks' "logs/$(basename "$4").log" | tail -1
}

# smoke test of the vote path end to end (2 problems); shares the cache, so the main run reuses these 2 responses
run aime25 qwen38-vote "--limit 2" results/E4c_smoke_vote || exit 1
f=$(find results/E4c_smoke_vote -name 'results*.json' | head -1)
python3 -c "import json,sys; r=json.load(open('$f'))['results']['aime25']; assert 'exact_match,none' in r, r; print('smoke OK', r)" || exit 1

for task in aime25 aime24; do
  run $task qwen38-vote "" results/E4c_${task}_qwen38-vote || exit 1
done
echo "E4c DONE"
