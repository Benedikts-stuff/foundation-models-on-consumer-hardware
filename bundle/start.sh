#!/usr/bin/env bash
# One start command (build plan, Section "Delivery bundle").
#   ./start.sh                 gateway on :8080 (starts llama-server itself, Fidelity profile)
#   ./start.sh --server-only   plain llama-server on :8080, Fidelity profile, no gateway
#   ./start.sh qwen4           plain llama-server on :8080 with Qwen4-35B-A3B, 128K context (QWEN4.md)
set -euo pipefail
cd "$(dirname "$0")"
PORT="${GW_PORT:-8080}"
command -v nvidia-smi >/dev/null || { echo "nvidia-smi not found: NVIDIA driver missing" >&2; exit 1; }
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1), ${used} MiB already in use"

mkdir -p logs
# ./start.sh qwen4   plain llama-server with Qwen4-35B-A3B (UD-IQ4_XS), 128K context, no gateway. See QWEN4.md.
#   Measured on this rig (2026-12-04): ~118 tok/s short, ~101 at 80K, ~96 at 128K with PR #33682; MTP depth 1 adds ~30 %.
#   Knobs: QWEN4_CTX (131072) QWEN4_NCMOE (expert layers kept in RAM; default by context and VRAM in use: 3/5/8 at 131K, 9/13/16 at 262K) QWEN4_CACHE_MIB (1500, GPU cache for them)
#          QWEN4_THINK=1 (thinking on; default off for coding) QWEN4_KV (q8_0) GW_PORT (8080)
if [ "${1:-}" = "qwen4" ]; then
  M=models/qwen4/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
  for f in bin/llama-server-qwen4 "$M" models/qwen4/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf; do [ -e "$f" ] || { echo "missing $f (see QWEN4.md)" >&2; exit 1; }; done
  think=(--chat-template-kwargs '{"enable_thinking": false}'); [ -n "${QWEN4_THINK:-}" ] && think=()
  # Expert layers kept in RAM, chosen by context size and by what already holds VRAM. Measured peaks (desktop ~0.5 GB,
  # 1500 MiB cache): 131K with 3 layers 23.2 GB, with 5 layers 22.6 GB; 262K with 9 layers 23.9 GB, with 13 layers 22.2 GB.
  # Each layer frees ~0.44 GB and costs ~0.4 ms/token (the cache hides most of it). >262K is extrapolated, not measured.
  if [ -z "${QWEN4_NCMOE:-}" ]; then
    ctx=${QWEN4_CTX:-131072}
    if   [ "$ctx" -le 131072 ]; then tiers=(3 5 8)
    elif [ "$ctx" -le 262144 ]; then tiers=(9 13 16)
    else tiers=(21 25 28); fi
    if [ "$used" -le 700 ]; then QWEN4_NCMOE=${tiers[0]}; elif [ "$used" -le 1600 ]; then QWEN4_NCMOE=${tiers[1]}; else QWEN4_NCMOE=${tiers[2]}; fi
  fi
  echo "Weights: Qwen4-35B-A3B UD-IQ4_XS, context ${QWEN4_CTX:-131072}, KV ${QWEN4_KV:-q8_0}, experts of ${QWEN4_NCMOE} layers in RAM + ${QWEN4_CACHE_MIB:-1500} MiB cache, MTP depth 1, thinking ${QWEN4_THINK:+on}${QWEN4_THINK:-off}"
  echo "Endpoint: http://127.0.0.1:${PORT}/v1   model: qwen4   (OpenCode: opencode/opencode-qwen4.jsonc)"
  exec bin/llama-server-qwen4 -m "$M" -a qwen4 --host 127.0.0.1 --port "$PORT" \
    -ngl 99 -fa on -ctk "${QWEN4_KV:-q8_0}" -ctv "${QWEN4_KV:-q8_0}" -c "${QWEN4_CTX:-131072}" -np 1 -b 2048 -ub 512 \
    -ot per_layer_token_embd=CPU -ncmoe "$QWEN4_NCMOE" --moe-cache-mib "${QWEN4_CACHE_MIB:-1500}" \
    --spec-type draft-mtp --spec-draft-n-max 1 --jinja --reasoning-format auto "${think[@]}"
fi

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
