#!/usr/bin/env bash
# End-to-end check of the shipped v3 bundle (build-v3, headQ8 weights, -kvu vote, gateway P1-P4 + pool guard):
# start.sh -> one qwen38 request (fidelity) -> one qwen38-vote request (profile switch) -> SIGTERM, no orphan server.
set -uo pipefail
cd "$(dirname "$0")"; ROOT=$(cd .. && pwd); mkdir -p logs
L=logs/e2e_v3_gateway.log
GW_VOTE_LOG="$PWD/logs/e2e_v3_vote.jsonl" setsid "$ROOT/bundle/start.sh" > $L 2>&1 &
until grep -q Endpoint $L; do grep -q Traceback $L && { echo "gateway failed"; exit 1; }; sleep 3; done
ask() { python3 -c "
import json,sys,time,urllib.request
b={'model':'$1','messages':[{'role':'user','content':'What is 17*23? Put the final answer in \\\\boxed{}.'}],'max_tokens':32768}
t=time.time(); r=json.load(urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:8080/v1/chat/completions',json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=1800))
print('$1', round(time.time()-t,1),'s', repr(r['choices'][0]['message']['content'][-80:]), r.get('gateway_vote'), r.get('usage',{}).get('completion_tokens'))
"; }
ask qwen38; ask qwen38-vote
pid=$(ps -eo pid,args | awk '$2=="python3" && $3=="gateway.py" {print $1}')
kill -TERM $pid; sleep 8
pgrep -f 'bin/llama-server' >/dev/null && echo "ORPHAN llama-server" || echo "clean shutdown"
grep -E 'Weights|kv_unified|n_ctx_slot' $L ../bundle/logs/*.log 2>/dev/null | tail -4
echo "E2E DONE"
