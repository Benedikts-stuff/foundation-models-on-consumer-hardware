#!/usr/bin/env bash
# Real-load VRAM check for a weight file in the Fidelity profile: prefill 20K and 80K tokens, then decode.
# Usage: [PROFILE=fidelity|vote|vision] [SIZES="20000 80000"] [N_CMPL=1] [ENV=...] ./test_vram.sh FILE.gguf [extra llama-server args...]
# Reports peak VRAM and whether the server crashed.
set -uo pipefail
cd "$(dirname "$0")"
m=$1; shift
mapfile -d '' cmd < <(python3 gateway.py --server-cmd "${PROFILE:-fidelity}" 8081)
cmd[2]=$m
[ -n "${LLAMA_SERVER_BIN:-}" ] && cmd[0]=$LLAMA_SERVER_BIN  # test another build without touching bundle/bin
"${cmd[@]}" "$@" > logs/test_vram.log 2>&1 &
sp=$!
until curl -sf localhost:8081/health >/dev/null; do kill -0 $sp 2>/dev/null || { echo "LOAD FAILED"; exit 1; }; sleep 2; done
peak=0; ( while kill -0 $sp 2>/dev/null; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; sleep 0.5; done ) > logs/test_vram.mem &
mon=$!
for n in ${SIZES:-20000 80000}; do
  python3 - "$n" "${N_CMPL:-1}" <<'EOF' > logs/test_vram.req.json
import json, sys
n, k = int(sys.argv[1]), int(sys.argv[2]); t = open("../quant/heldout.txt").read()
print(json.dumps({"prompt": (t * 2)[: n * 4], "n_predict": 200, "cache_prompt": False, "n_cmpl": k}))
EOF
  r=$(curl -s -m 900 localhost:8081/completion -H 'Content-Type: application/json' -d @logs/test_vram.req.json)
  echo "$r" | python3 -c "import json,sys
try:
    d = json.load(sys.stdin); t = (d[0] if isinstance(d, list) else d)['timings']; print('prompt', t['prompt_n'], 'tok @', round(t['prompt_per_second']), 'tok/s, decode', round(t['predicted_per_second'], 1), 'tok/s')
except Exception: print('REQUEST FAILED (server crashed?)')"
done
kill $sp 2>/dev/null; wait $sp 2>/dev/null; kill $mon 2>/dev/null
echo "peak VRAM (whole card): $(sort -n logs/test_vram.mem | tail -1) MiB; CUDA OOM in log: $(grep -c 'out of memory' logs/test_vram.log)"
