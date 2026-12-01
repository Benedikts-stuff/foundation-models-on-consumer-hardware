#!/usr/bin/env bash
# E10 I5 (2026-11-30, after I1-I4): Inkling-2-Mini AIME again with the two serving faults of I2/I3 removed.
#   single  without the DSpark drafter: in I1 it lowered decode from 66.8 (no drafter) to 33.6 tok/s (probabilistic) and
#           51.6 (greedy) at 20K, although 61 % of the drafts were accepted. Speculative decoding keeps the output
#           distribution, so this changes time, not accuracy (a second sample of it).        -> results/INK5_*_single
#   vote    3 separate 40K slots instead of the unified pool: with -kvu the SWA cache overflowed ("failed to prepare
#           attention swa ubatches" -> "Context size has been exceeded"), which kills all three attempts. -> INK5_*_vote
# Same gateway, budget and fixes as I2/I3 and Qwen E4d_fix. Restart-safe (lm-eval cache, result dirs).
set -uo pipefail
cd "$(dirname "$0")"
ROOT=$(cd .. && pwd); B=$ROOT/bundle; LMEVAL=$ROOT/evalenv/bin/lm_eval
mkdir -p results logs cache
while pgrep -f 'run_inkling\.sh|run_inkling_vision\.sh|run_inkling_e11\.sh|bin/llama-server|bin/llama-perplexity|lm_eval' >/dev/null; do sleep 60; done
P=$PWD/profiles-inkling-i5.json  # derived from the bundle file, which stays as measured in I1-I4
python3 - "$B/profiles-inkling.json" "$P" <<'EOF'
import json, sys
c = json.load(open(sys.argv[1]))
c["profiles"]["fidelity"]["args"] = c["profiles"]["nospec"]["args"]
c["profiles"]["vote"]["args"] = [a for a in c["profiles"]["vote"]["args"] if a != "-kvu"]
assert "-kvu" not in c["profiles"]["vote"]["args"] and "-md" not in c["profiles"]["fidelity"]["args"]
json.dump(c, open(sys.argv[2], "w"), indent=2)
EOF
export GW_PROFILES=$P
gw_pid() { ps -eo pid,args | awk '$2=="python3" && $3 ~ /gateway.py$/ {print $1}'; }
GW_NO_ADAPT=1 GW_EFFORT=high GW_LADDER_AT=1000000,1000000,1000000 \
  GW_VOTE_LOG="$PWD/results/INK5_vote.jsonl" GW_EMPTY_LOG="$PWD/results/INK5_empty.jsonl" \
  GW_SINGLE_LOG="$PWD/results/INK5_single.jsonl" setsid python3 "$B/gateway.py" > logs/INK5_gateway.log 2>&1 &
until grep -q 'ready on' logs/INK5_gateway.log; do grep -q Traceback logs/INK5_gateway.log && { echo "gateway failed" >&2; exit 1; }; sleep 3; done
trap 'kill -TERM $(gw_pid) 2>/dev/null' EXIT

run() {  # $1 task, $2 model, $3 result dir
  [ -d "$3" ] && { echo "skip $3"; return 0; }
  "$LMEVAL" --model local-chat-completions \
    --model_args "model=$2,base_url=http://127.0.0.1:8080/v1/chat/completions,num_concurrent=1,tokenized_requests=False,timeout=7200,max_retries=3" \
    --apply_chat_template --tasks "$1" --log_samples --output_path "$3.tmp" --use_cache "cache/INK5_$1_$2" \
    > "logs/$(basename "$3").log" 2>&1 || { echo "lm-eval failed for $3" >&2; return 1; }
  mv "$3.tmp" "$3"
  grep -A3 '^|Tasks' "logs/$(basename "$3").log" | tail -1
}
for task in aime25 aime24; do run $task qwen38 results/INK5_${task}_single || exit 1; done
for task in aime25 aime24; do run $task qwen38-vote results/INK5_${task}_vote || exit 1; done
echo "INKLING I5 DONE"
