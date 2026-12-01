#!/usr/bin/env bash
# E4: single attempt vs batched self-consistency (qwen38-vote, Wang et al. ICLR 2023) on AIME 2025 + AIME 2024
# (60 problems, integer answers), through the shipped gateway (xhigh, 16K thinking budget, model-card sampling).
# Design: only vote runs. Each vote = 3 independent samples with the single-attempt sampling settings (MTP is
# lossless), so pass@1 is estimated from the 3 logged attempts (results/E4_vote.jsonl) and maj@3 is the scored
# vote answer; paired by construction. A 5-problem single-attempt run gives the wall-clock reference for the cost ratio.
# Restart-safe: lm-eval --use_cache keeps every finished response; finished runs are skipped.
set -uo pipefail
cd "$(dirname "$0")"
ROOT=$(cd .. && pwd); LMEVAL=$ROOT/evalenv/bin/lm_eval
mkdir -p results logs cache
while pgrep -f 'run_ablations.sh|run_validate.sh|run_lqer_eval.sh|run_e2_head.sh|run_e6.sh|bin/llama-server|bin/llama-perplexity' >/dev/null; do sleep 60; done
gw_pid() { ps -eo pid,args | awk '$2=="python3" && $3=="gateway.py" {print $1}'; }

# ladder thresholds out of reach: the run must stay at level 1 (vote on, full budget) for its whole length
GW_VOTE_LOG="$PWD/results/E4_vote.jsonl" GW_LADDER_AT=1000000,1000000,1000000 setsid "$ROOT/bundle/start.sh" > logs/E4_gateway.log 2>&1 &
until grep -q Endpoint logs/E4_gateway.log; do grep -q Traceback logs/E4_gateway.log && { echo "gateway failed" >&2; exit 1; }; sleep 3; done
trap 'kill -TERM $(gw_pid) 2>/dev/null' EXIT

run() {  # $1 task, $2 model, $3 extra lm-eval args, $4 result dir
  [ -d "$4" ] && { echo "skip $4"; return 0; }
  "$LMEVAL" --model local-chat-completions \
    --model_args "model=$2,base_url=http://127.0.0.1:8080/v1/chat/completions,num_concurrent=1,tokenized_requests=False,timeout=7200,max_retries=3" \
    --apply_chat_template --tasks "$1" --log_samples --output_path "$4.tmp" --use_cache "cache/E4_$1_$2" $3 \
    > "logs/$(basename "$4").log" 2>&1 || { echo "lm-eval failed for $4" >&2; return 1; }
  mv "$4.tmp" "$4"
  grep -A3 '^|Tasks' "logs/$(basename "$4").log" | tail -1
}

# smoke test of the vote path end to end (2 problems); shares the cache, so the main run reuses these 2 responses
run aime25 qwen38-vote "--limit 2" results/E4_smoke_vote || exit 1
f=$(find results/E4_smoke_vote -name 'results*.json' | head -1)
python3 -c "import json,sys; r=json.load(open('$f'))['results']['aime25']; assert 'exact_match,none' in r, r; print('smoke OK', r)" || exit 1

for task in aime25 aime24; do
  run $task qwen38-vote "" results/E4_${task}_qwen38-vote || exit 1
done
run aime25 qwen38 "--limit 5" results/E4_timing_single || exit 1
echo "E4 DONE"
