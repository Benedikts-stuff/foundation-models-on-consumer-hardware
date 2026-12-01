#!/usr/bin/env bash
# V9b (follow-up of V9, 2026-11-30): V9 showed MTP works with the mmproj loaded (image answered, 67 % draft acceptance),
# but only with short prompts. E1 showed short-prompt tests miss run-time allocations, so before the vision profile
# gets MTP: real-load fit as in V8 (20K and 40K prompts, then decode, peak VRAM), vision profile as shipped vs. vision
# profile + the fidelity profile's MTP args. ~5 min. Waits for E13. Restart-safe: skips ids already in results/V9.tsv.
set -uo pipefail
cd "$(dirname "$0")"
X=$PWD; R=$X/results/V9.tsv
while pgrep -f 'run_e13_stoprepro\.sh|run_e12_nowait\.sh|run_mtp_vision\.sh|run_inkling_e11\.sh|bin/llama-server|bin/llama-perplexity|lm_eval' >/dev/null; do sleep 60; done
rec() { echo -e "$1\t$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) MiB taken before start\t$2" | tee -a "$R"; }
fit() {  # id, extra llama-server args
  local id=$1; shift
  grep -q "^$id	" "$R" 2>/dev/null && return 0
  rec $id "$(PROFILE=vision SIZES="20000 40000" ../bundle/test_vram.sh models/main.gguf "$@" 2>&1 | tr '\n' ' ')"
}
fit V9b_fit_vision
fit V9b_fit_vision_mtp --spec-type draft-mtp --spec-draft-n-max 5 --spec-draft-sampling probabilistic -ctkd q8_0 -ctvd q8_0
echo "V9b DONE"
