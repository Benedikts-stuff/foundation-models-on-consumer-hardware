#!/usr/bin/env bash
# One start command (build plan, Section "Delivery bundle").
#   ./start.sh                 gateway on :8080 (starts llama-server itself, Fidelity profile)
#   ./start.sh --server-only   plain llama-server on :8080, Fidelity profile, no gateway
set -euo pipefail
cd "$(dirname "$0")"
PORT="${GW_PORT:-8080}"
command -v nvidia-smi >/dev/null || { echo "nvidia-smi not found: NVIDIA driver missing" >&2; exit 1; }
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1), ${used} MiB already in use"
for f in bin/llama-server models/main.gguf models/fallback.gguf; do [ -e "$f" ] || { echo "missing $f" >&2; exit 1; }; done
# Pick the most accurate configuration that fits next to what already holds VRAM (validated under real load,
# EXPERIMENTS.md E1/V/E7/Stage 1/E9). main = UD-Q5_K_M with output.weight Q8_0 (q38-Q5KM-headQ8; KV q8_0/q8_0, MTP
# n-max 5, probabilistic drafts, draft KV q8_0) on build-v3 (branch + PR #31802 + P2) with CUDA graphs on: peaks
# 23,907 MiB (fidelity, 80K prompt) and 23,956 MiB (vote -kvu) with ~610 MiB taken by others (V3.tsv T3/T3c).
# fallback = UD-Q4_K_XL at 131K, graphs on.
if [ -z "${GW_NO_ADAPT:-}" ]; then
  if [ "$used" -le "${GW_MAIN_MAX_USED_MIB:-700}" ]; then
    echo "Weights: main ($(basename "$(readlink -f models/main.gguf)")), context ${GW_FIDELITY_CTX:-106496}, CUDA graphs on"
  else
    export GW_MAIN=models/fallback.gguf GW_FIDELITY_CTX=131072
    echo "Weights: fallback ($(basename "$(readlink -f models/fallback.gguf)")), context 131072, CUDA graphs on (${used} MiB already taken)" >&2
  fi
fi
mkdir -p logs

if [ "${1:-}" = "--server-only" ]; then
  mapfile -d '' cmd < <(python3 gateway.py --server-cmd fidelity "$PORT")
  echo "Endpoint: http://127.0.0.1:${PORT}/v1   model: qwen38 (server only)"
  exec "${cmd[@]}"
fi

# exec: Ctrl+C and kill reach the gateway itself, which then stops llama-server
( until curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null; do kill -0 $$ 2>/dev/null || exit 0; sleep 2; done
  echo "Endpoint: http://127.0.0.1:${PORT}/v1   models: qwen38, qwen38-vote"
  echo "Status:   curl http://127.0.0.1:${PORT}/gateway/status" ) &
exec python3 gateway.py
