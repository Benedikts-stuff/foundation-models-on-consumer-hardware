#!/usr/bin/env bash
# One start command (build plan, Section "Delivery bundle").
#   ./start.sh                 gateway on :8080 (starts llama-server itself, Fidelity profile)
#   ./start.sh --server-only   plain llama-server on :8080, Fidelity profile, no gateway
#   ./start.sh qwen4           plain llama-server on :8080 with Qwen4-35B-A3B, 128K context (QWEN4.md)
#   ./start.sh qwen4-strata    Strata engine on :8080 with Qwen4-35B-A3B GSQ-RCO, 256K int8 on GPU (QWEN4.md)
set -euo pipefail
cd "$(dirname "$0")"
PORT="${GW_PORT:-8080}"
command -v nvidia-smi >/dev/null || { echo "nvidia-smi not found: NVIDIA driver missing" >&2; exit 1; }
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1), ${used} MiB already in use"

mkdir -p logs
# ./start.sh qwen4   plain llama-server with Qwen4-35B-A3B (UD-IQ4_XS), 128K context, no gateway. See QWEN4.md.
#   Measured on this rig (2026-12-04): ~118 tok/s short, ~101 at 80K, ~96 at 128K with PR #33682; MTP depth 1 adds ~30 %.
#   2026-12-06, measured in Package 1 (QWEN4.md): no expert offload at 131K, pinned experts when offloading,
#   -ub 256 above 262K, Qwen's sampling per mode, reasoning effort as template kwarg, Unsloth's larger engram
#   tables when present, optional DFlash2 drafter. Every knob below restores the 2026-12-04 setup for an A/B.
#   Knobs: QWEN4_CTX (131072) QWEN4_NCMOE (expert layers kept in RAM; default by context and VRAM in use: 0/5/8 at 131K,
#          9/13/16 at 262K with <=550 MiB for 9, 22/25/28 above) QWEN4_CACHE_MIB (1500; GPU cache for them, used from 5 layers on:
#          3 x 416 MiB fit into the cache entirely and saved nothing) QWEN4_LOAD_MODE (none = pinned experts when offloading, else auto)
#          QWEN4_UB (512; 256 above 262K) QWEN4_KV (q8_0) QWEN4_EFFORT (off|low|high|xhigh; off on server, QWEN4_THINK=1 = high)
#          QWEN4_ENGRAM (q5_1 at 262K, else iq4_nl = bundled; q8_0 after a re-download, or a path) QWEN4_SPEC (mtp|dflash2)
#          QWEN4_DRAFT_N (1 for mtp, 5 for dflash2) QWEN4_BIN (bin/llama-server-qwen4) QWEN4_SAMPLING=default (no sampling flags) GW_PORT (8080)
# ./start.sh qwen4-strata   the same model on the Strata engine (alesha-pro/Strata main, outside this repository; QWEN4.md
#   "Strata"): ISTA-DASLab's GSQ-RCO IQ3_XXS weights, 262K int8 KV with all experts on the GPU (19.5 GB), DFlash2 drafter,
#   no control vector. Same port and model name as `qwen4`; use `opencode/opencode-qwen4-strata.jsonc` (262K context limit).
#   Knobs: STRATA_DIR (~/strata) STRATA_CONFIG (strata/strata-qwen4-gsq-262k.json) GW_PORT (8080)
if [ "${1:-}" = "qwen4-strata" ]; then
  D=${STRATA_DIR:-$HOME/strata}; C=${STRATA_CONFIG:-$PWD/strata/strata-qwen4-gsq-262k.json}
  for f in "$D/build/strata" "$D/.venv/bin/python" "$C"; do [ -e "$f" ] || { echo "missing $f (see QWEN4.md, Strata)" >&2; exit 1; }; done
  grep -q control-vector "$C" && { echo "$C loads a control vector; remove it first (QWEN4.md)" >&2; exit 1; }
  echo "Engine: Strata ($(git -C "$D" log --oneline -1 | cut -c1-60)), config $C"
  echo "Endpoint: http://127.0.0.1:${PORT}/v1   model: qwen4   (OpenCode: opencode/opencode-qwen4-strata.jsonc)"
  cd "$D" && exec env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 STRATA_NO_ARENA_THP=1 STRATA_GDN_SPLIT=16 STRATA_MOE_SH9=0 \
    .venv/bin/python terminal/serve/server.py --engine strata --config "$C" --port "$PORT"
fi
if [ "${1:-}" = "qwen4" ]; then
  M=models/qwen4/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
  B=${QWEN4_BIN:-bin/llama-server-qwen4}  # -> build-p1 since 2026-12-06; QWEN4_BIN=../llama.cpp-qwen4/build/bin/llama-server is the old build (A/B, QWEN4.md)
  for f in "$B" "$M" models/qwen4/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf; do [ -e "$f" ] || { echo "missing $f (see QWEN4.md)" >&2; exit 1; }; done
  ctx=${QWEN4_CTX:-131072}
  # Expert layers kept in RAM, chosen by context size and by what already holds VRAM. Measured peaks (desktop ~0.5 GB,
  # 1500 MiB cache): 131K with 0 layers 23.4 GB (= 3 layers + cache, which held all of them), with 5 layers 22.6 GB; 262K with
  # 9 layers 23.9 GB (needs <=550 MiB desktop), with 13 layers 22.3 GB; 524K with 22 layers (-ub 256) 23.1 GB. Each layer beyond the cache frees 416 MiB.
  if [ -z "${QWEN4_NCMOE:-}" ]; then
    if   [ "$ctx" -le 131072 ]; then tiers=(0 5 8); vram_low=700
    elif [ "$ctx" -le 262144 ]; then tiers=(9 13 16); vram_low=550
    else tiers=(22 25 28); vram_low=700; fi  # with -ub 256 (measured 2026-12-06): 21 layers 23.6 GB, 22 layers 23.1 GB, 23 layers 22.7 GB
    if [ "$used" -le "$vram_low" ]; then QWEN4_NCMOE=${tiers[0]}; elif [ "$used" -le 1600 ]; then QWEN4_NCMOE=${tiers[1]}; else QWEN4_NCMOE=${tiers[2]}; fi
  fi
  offload=()
  if [ "$QWEN4_NCMOE" -gt 0 ]; then
    offload=(-ncmoe "$QWEN4_NCMOE" --load-mode "${QWEN4_LOAD_MODE:-none}")  # pinned host experts; the engram stays a lazy mmap
    { [ "$QWEN4_NCMOE" -ge 5 ] || [ -n "${QWEN4_CACHE_MIB:-}" ]; } && offload+=(--moe-cache-mib "${QWEN4_CACHE_MIB:-1500}")  # set QWEN4_CACHE_MIB to force it
  fi
  ub=${QWEN4_UB:-$([ "$ctx" -gt 262144 ] && echo 256 || echo 512)}  # halves the [n_ctx x n_ubatch] masks of target and draft
  # Engram table (per_layer_token_embd, in RAM): Unsloth's Q8_0 (21.8 GB) / Q5_1 (15.4 GB) tables instead of the bundled IQ4_NL.
  # Above 262K the pinned experts (~10 GB) plus a larger table would not fit beside the desktop in 30 GB.
  # 2026-12-06: Q8_0 gave no G3 gain (29/29/29 vs 29/29/27) and was deleted for disk space; QWEN4_ENGRAM=q8_0 after a re-download
  engram=${QWEN4_ENGRAM:-$([ "$ctx" -gt 131072 ] && [ "$ctx" -le 262144 ] && echo q5_1 || echo iq4_nl)}
  ple=()
  case "$engram" in
    iq4_nl) ;;
    */*) ple=(--ple "$engram") ;;
    *) f=models/qwen4/../engram/Qwen4-35B-A3B-engram-${engram^^}.gguf_file
       if [ -e "$f" ]; then ple=(--ple "$f"); else echo "engram $f missing, using the bundled IQ4_NL table" >&2; engram=iq4_nl; fi ;;
  esac
  # Reasoning: the server always hands enable_thinking to Qwen4's template, and the template raises on enable_thinking=true
  # with effort off (and vice versa). So "off" is --reasoning off (no effort kwarg), a thinking default is --reasoning on plus
  # the effort level; a request switches to thinking with reasoning_effort=low|high|xhigh AND chat_template_kwargs
  # {"enable_thinking": true} (opencode-qwen4.jsonc does that). Sampling per mode as in Qwen's model card (llama.cpp
  # applies presence_penalty to the last 64 tokens only).
  effort=${QWEN4_EFFORT:-${QWEN4_THINK:+high}}; effort=${effort:-off}
  if [ "$effort" = off ]; then reasoning=(--reasoning off); sampling=(--temp 0.7 --top-p 0.8 --top-k 20 --min-p 0 --presence-penalty 1.5)
  else reasoning=(--reasoning on --reasoning-effort "$effort"); sampling=(--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0); fi
  [ "${QWEN4_SAMPLING:-}" = default ] && sampling=()  # llama.cpp's defaults, as before 2026-12-06 (A/B only)
  spec=${QWEN4_SPEC:-mtp}
  if [ "$spec" = dflash2 ]; then
    D=models/qwen4/../dflash2/Qwen4-35B-A3B-DFlash2-Q8_0.gguf; [ -e "$D" ] || { echo "missing $D (QWEN4.md, DFlash2)" >&2; exit 1; }
    # blk.40 (in-file MTP) is automatically ignored by llama-server when draft-mtp is not active; avoid a second -ot flag
    specargs=(-md "$D" -ngld 99 -ctkd f16 -ctvd f16 --spec-type draft-dflash2 --spec-draft-n-max "${QWEN4_DRAFT_N:-5}")
  else
    specargs=(--spec-type draft-mtp --spec-draft-n-max "${QWEN4_DRAFT_N:-1}")
  fi
  echo "Weights: Qwen4-35B-A3B UD-IQ4_XS, context $ctx, KV ${QWEN4_KV:-q8_0}, ub $ub, experts of ${QWEN4_NCMOE} layers in RAM${offload[*]:+ (${offload[*]})}, engram $engram, spec $spec, reasoning effort $effort"
  echo "Endpoint: http://127.0.0.1:${PORT}/v1   model: qwen4   (OpenCode: opencode/opencode-qwen4.jsonc)"
  exec "$B" -m "$M" -a qwen4 --host 127.0.0.1 --port "$PORT" \
    -ngl 99 -fa on -ctk "${QWEN4_KV:-q8_0}" -ctv "${QWEN4_KV:-q8_0}" -c "$ctx" -np 1 -b 2048 -ub "$ub" \
    -ot per_layer_token_embd=CPU "${ple[@]}" "${offload[@]}" "${specargs[@]}" \
    --jinja --reasoning-format auto "${reasoning[@]}" "${sampling[@]}"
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
