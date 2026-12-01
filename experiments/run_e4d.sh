#!/usr/bin/env bash
# E4d: AIME 2025 + 2024 (60 problems) with the fixed system (shipped v3): gateway P1 (vote aggregation), P3 (budget
# forcing message + answer cap), P4 (early-stopped vote), build-v3 (P2 slot order), vote profile -kvu, UD-Q5_K_M with
# output.weight Q8_0, thinking budget 30,720 + answer cap 8,192 (= 38,912, Qwen3 card), vote pool guard. Paired: vote
# first, then single attempts, same gateway. Separate cache/log/results. Restart-safe.
set -uo pipefail
cd "$(dirname "$0")"
ROOT=$(cd .. && pwd); LMEVAL=$ROOT/evalenv/bin/lm_eval
mkdir -p results logs cache
while pgrep -f 'run_v3_tests.sh|run_t1c_kvu.sh|rebuild_v3.sh|bin/llama-server|bin/llama-perplexity|lm_eval' >/dev/null; do sleep 60; done
gw_pid() { ps -eo pid,args | awk '$2=="python3" && $3=="gateway.py" {print $1}'; }

# GW_NO_ADAPT: always the main weights (a restart with more VRAM taken must fail loudly, not switch models mid-run).
# ladder thresholds out of reach: the run must stay at level 1 (vote on, full budget) for its whole length
GW_NO_ADAPT=1 GW_VOTE_LOG="$PWD/results/E4d_vote.jsonl" GW_EMPTY_LOG="$PWD/results/E4d_empty.jsonl" GW_LADDER_AT=1000000,1000000,1000000 setsid "$ROOT/bundle/start.sh" > logs/E4d_gateway.log 2>&1 &
until grep -q Endpoint logs/E4d_gateway.log; do grep -q Traceback logs/E4d_gateway.log && { echo "gateway failed" >&2; exit 1; }; sleep 3; done
trap 'kill -TERM $(gw_pid) 2>/dev/null' EXIT

run() {  # $1 task, $2 model, $3 extra lm-eval args, $4 result dir
  [ -d "$4" ] && { echo "skip $4"; return 0; }
  "$LMEVAL" --model local-chat-completions \
    --model_args "model=$2,base_url=http://127.0.0.1:8080/v1/chat/completions,num_concurrent=1,tokenized_requests=False,timeout=7200,max_retries=3" \
    --apply_chat_template --tasks "$1" --log_samples --output_path "$4.tmp" --use_cache "cache/E4d_$1_$2" $3 \
    > "logs/$(basename "$4").log" 2>&1 || { echo "lm-eval failed for $4" >&2; return 1; }
  mv "$4.tmp" "$4"
  grep -A3 '^|Tasks' "logs/$(basename "$4").log" | tail -1
}

# smoke test of the vote path end to end (2 problems); shares the cache, so the main run reuses these 2 responses
run aime25 qwen38-vote "--limit 2" results/E4d_smoke_vote || exit 1
f=$(find results/E4d_smoke_vote -name 'results*.json' | head -1)
python3 -c "import json,sys; r=json.load(open('$f'))['results']['aime25']; assert 'exact_match,none' in r, r; print('smoke OK', r)" || exit 1

for task in aime25 aime24; do
  run $task qwen38-vote "" results/E4d_${task}_qwen38-vote || exit 1
done
for task in aime25 aime24; do
  run $task qwen38 "" results/E4d_${task}_qwen38 || exit 1
done
echo "E4d DONE"
