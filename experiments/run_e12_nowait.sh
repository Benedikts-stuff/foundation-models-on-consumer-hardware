#!/usr/bin/env bash
# E12 (team 2026-11-30): NoWait (Wang et al. 2025, arXiv 2506.08343) on Qwen, hard AIME problems only, ~1.5-2 h.
# Does suppressing reflection words ("Wait", "but", "Hmm", ... 129 tokens, logit -100) save time without losing answers?
# The 20 problems with the most Inkling tokens (e12.py select), single attempts, same gateway settings as E4d_fix single
# (start.sh, GW_NO_ADAPT, ladder off, effort xhigh, think budget 30,720), paired against E4d_fix single. Decision rules,
# fixed before the run: >=25 % fewer tokens and at most 1 more wrong -> confirm on all 60; 10-25 % -> paper note only;
# <10 % or >=3 more wrong -> drop. Restart-safe (lm-eval cache, result dirs).
set -uo pipefail
set -f  # the --samples JSON contains [ ]
cd "$(dirname "$0")"
ROOT=$(cd .. && pwd); LMEVAL=$ROOT/evalenv/bin/lm_eval; PY=$ROOT/evalenv/bin/python
mkdir -p results logs cache
while pgrep -f 'run_inkling_i5\.sh|run_inkling_e11\.sh|run_mtp_vision\.sh|run_inkling\.sh|bin/llama-server|bin/llama-perplexity|lm_eval' >/dev/null; do sleep 60; done
[ -s results/E12_bias.json ] || $PY e12.py bias results/E12_bias.json || exit 1
[ -s results/E12_selection.json ] || { $PY -c "import e12, json; json.dump(e12.select(), open('results/E12_selection.json', 'w'))" || exit 1; }
gw_pid() { ps -eo pid,args | awk '$2=="python3" && $3=="gateway.py" {print $1}'; }

GW_LOGIT_BIAS="$PWD/results/E12_bias.json" GW_NO_ADAPT=1 GW_VOTE_LOG="$PWD/results/E12_vote.jsonl" \
  GW_EMPTY_LOG="$PWD/results/E12_empty.jsonl" GW_SINGLE_LOG="$PWD/results/E12_single.jsonl" \
  GW_LADDER_AT=1000000,1000000,1000000 setsid "$ROOT/bundle/start.sh" > logs/E12_gateway.log 2>&1 &
until grep -q Endpoint logs/E12_gateway.log; do grep -q Traceback logs/E12_gateway.log && { echo "gateway failed" >&2; exit 1; }; sleep 3; done
trap 'kill -TERM $(gw_pid) 2>/dev/null' EXIT

# smoke test through the gateway (chat path), same prompt with the bias off (client sends logit_bias: []) and on. Banning
# tokens cannot stop a respelling from smaller pieces, so the check is "far fewer keywords", not "none".
python3 - <<'EOF' || exit 1
import json, re, urllib.request
def hits(extra):
    b = {"model": "qwen38", "max_tokens": 120, "reasoning_budget_tokens": 120, **extra, "messages": [{"role": "user", "content":
         "Repeat this sentence five times: Wait, but now check it again. Hmm, maybe another way? However, verify any other."}]}
    r = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions",
        json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=600))
    m = r["choices"][0]["message"]; t = (m.get("reasoning_content") or "") + " " + (m.get("content") or "")
    return len(re.findall(r"\b(wait|but|now|check|again|hmm|maybe|another|however|verify|any|other)\b", t, re.I))
off, on = hits({"logit_bias": []}), hits({})
print("smoke: keyword hits without bias", off, "with bias", on)
assert off >= 10 and on <= off / 3, "logit_bias not applied on the chat path"
EOF

for task in aime25 aime24; do
  out=results/E12_$task
  [ -d $out ] && { echo "skip $out"; continue; }
  sel=$(python3 -c "import json; s = json.load(open('results/E12_selection.json')); print(json.dumps({'$task': s['$task']}, separators=(',', ':')) if '$task' in s else '')")
  [ -n "$sel" ] || continue
  "$LMEVAL" --model local-chat-completions \
    --model_args "model=qwen38,base_url=http://127.0.0.1:8080/v1/chat/completions,num_concurrent=1,tokenized_requests=False,timeout=7200,max_retries=3" \
    --apply_chat_template --tasks $task --samples "$sel" --log_samples --output_path $out.tmp --use_cache cache/E12_$task \
    > logs/E12_$task.log 2>&1 || { echo "lm-eval failed for $out" >&2; exit 1; }
  mv $out.tmp $out
  grep -A3 '^|Tasks' logs/E12_$task.log | tail -1
done
$PY e12.py analyze
echo "E12 DONE"
