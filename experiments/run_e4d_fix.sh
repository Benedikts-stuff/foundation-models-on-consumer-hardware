#!/usr/bin/env bash
# E4d with the two gateway fixes for attempts that ended inside <think> with no answer text: (1) root cause, client stop
# strings (lm-eval AIME: "Question:") act on the answer only, they are no longer sent to llama-server, which matched
# them in the reasoning; (2) close_thinking(): an attempt that still ends inside <think> gets </think> appended and
# answers from its own reasoning (s1 budget forcing). The first try with fix 2 only is kept as E4d_fixb_*. Reruns only the votes the fix can change (rule != majority; e4d_fix_ids.py) plus the
# AIME 2024 votes E4d had not reached, then the single attempts on all 60. The no-fix outcome stays computable: an attempt
# with a stop string in its reasoning would have ended there (logged as stop_in_reasoning). Restart-safe.
set -uo pipefail
set -f  # the --samples JSON contains [ ], keep it from globbing
cd "$(dirname "$0")"
ROOT=$(cd .. && pwd); LMEVAL=$ROOT/evalenv/bin/lm_eval
mkdir -p results logs cache
while pgrep -f 'run_e4d.sh|bin/llama-server|bin/llama-perplexity|lm_eval' >/dev/null; do sleep 30; done
IDS=results/E4d_fix_ids.json
[ -s $IDS ] || python3 e4d_fix_ids.py > $IDS || exit 1
gw_pid() { ps -eo pid,args | awk '$2=="python3" && $3=="gateway.py" {print $1}'; }

GW_NO_ADAPT=1 GW_VOTE_LOG="$PWD/results/E4d_fix_vote.jsonl" GW_EMPTY_LOG="$PWD/results/E4d_fix_empty.jsonl" \
  GW_SINGLE_LOG="$PWD/results/E4d_fix_single.jsonl" \
  GW_LADDER_AT=1000000,1000000,1000000 setsid "$ROOT/bundle/start.sh" > logs/E4d_fix_gateway.log 2>&1 &
until grep -q Endpoint logs/E4d_fix_gateway.log; do grep -q Traceback logs/E4d_fix_gateway.log && { echo "gateway failed" >&2; exit 1; }; sleep 3; done
trap 'kill -TERM $(gw_pid) 2>/dev/null' EXIT

run() {  # $1 task, $2 model, $3 extra lm-eval args, $4 result dir
  [ -d "$4" ] && { echo "skip $4"; return 0; }
  "$LMEVAL" --model local-chat-completions \
    --model_args "model=$2,base_url=http://127.0.0.1:8080/v1/chat/completions,num_concurrent=1,tokenized_requests=False,timeout=7200,max_retries=3" \
    --apply_chat_template --tasks "$1" --log_samples --output_path "$4.tmp" --use_cache "cache/E4d_fix_$1_$2" $3 \
    > "logs/$(basename "$4").log" 2>&1 || { echo "lm-eval failed for $4" >&2; return 1; }
  mv "$4.tmp" "$4"
  grep -A3 '^|Tasks' "logs/$(basename "$4").log" | tail -1
}

for task in aime25 aime24; do
  sel=$(python3 -c "import json; print(json.dumps({'$task': json.load(open('$IDS'))['$task']}, separators=(',', ':')))")
  run $task qwen38-vote "--samples $sel" results/E4d_fix_${task}_qwen38-vote || exit 1
done
for task in aime25 aime24; do
  run $task qwen38 "" results/E4d_fix_${task}_qwen38 || exit 1
done
echo "E4d_fix DONE"
