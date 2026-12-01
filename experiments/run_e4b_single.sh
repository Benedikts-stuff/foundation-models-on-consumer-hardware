#!/usr/bin/env bash
# E4b: real single-attempt run (qwen38, shipped Fidelity profile: 106K context, MTP n-max 5) on all 60 AIME problems.
# Why: pass@1 estimated from the vote attempts (E4) is not trustworthy. 30/60 votes had attempts without an extractable
# answer, and vote slots have 32K context vs 106K for a single attempt. This run gives the paired single-attempt
# accuracy directly. Restart-safe (lm-eval --use_cache; the 5 E4 timing problems are reused from the cache).
set -uo pipefail
cd "$(dirname "$0")"
ROOT=$(cd .. && pwd); LMEVAL=$ROOT/evalenv/bin/lm_eval
mkdir -p results logs cache
while pgrep -f 'run_stage0.sh|run_e4_selfconsistency.sh|bin/llama-server|bin/llama-perplexity|lm_eval' >/dev/null; do sleep 60; done
gw_pid() { ps -eo pid,args | awk '$2=="python3" && $3=="gateway.py" {print $1}'; }
GW_LADDER_AT=1000000,1000000,1000000 setsid "$ROOT/bundle/start.sh" > logs/E4b_gateway.log 2>&1 &
until grep -q Endpoint logs/E4b_gateway.log; do grep -q Traceback logs/E4b_gateway.log && { echo "gateway failed" >&2; exit 1; }; sleep 3; done
trap 'kill -TERM $(gw_pid) 2>/dev/null' EXIT
for task in aime25 aime24; do
  out=results/E4b_${task}_qwen38; [ -d $out ] && continue
  "$LMEVAL" --model local-chat-completions \
    --model_args "model=qwen38,base_url=http://127.0.0.1:8080/v1/chat/completions,num_concurrent=1,tokenized_requests=False,timeout=7200,max_retries=3" \
    --apply_chat_template --tasks $task --log_samples --output_path $out.tmp --use_cache cache/E4_${task}_qwen38 \
    > logs/E4b_${task}_qwen38.log 2>&1 || { echo "lm-eval failed for $task" >&2; exit 1; }
  mv $out.tmp $out
  grep -A3 '^|Tasks' logs/E4b_${task}_qwen38.log | tail -1
done
echo "E4b DONE"
