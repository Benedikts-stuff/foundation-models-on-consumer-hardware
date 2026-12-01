#!/usr/bin/env bash
# V9-V12: real-load validation of the shipped profiles on the branch build (bundle/bin -> llama.cpp-branch), CUDA graphs on.
# Same method as V/E1 (bundle/test_vram.sh). Appends to results/V.tsv; restart-safe.
set -uo pipefail
cd "$(dirname "$0")"
ROOT=$(cd .. && pwd); T=$ROOT/bundle/test_vram.sh
Q5=$ROOT/gguf/Qwen3.8-27B-UD-Q5_K_M.gguf; Q4=$ROOT/gguf/Qwen3.8-27B-UD-Q4_K_XL.gguf
while pgrep -f 'run_s1.sh|run_e4b_single.sh|bin/llama-server|bin/llama-perplexity|lm_eval' >/dev/null; do sleep 30; done
case_() {
  local name=$1; shift
  grep -q "^$name	" results/V.tsv && return
  local d; d=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
  echo -e "$name\t$d\t$(env "$@" 2>&1 | tr '\n' ' ')" | tee -a results/V.tsv
}
case_ V9_branch_fidelity_q5_106K_graphs_on   SIZES="20000 80000" $T $Q5
case_ V10_branch_vote_q5_3x40K               PROFILE=vote SIZES=20000 N_CMPL=3 $T $Q5
case_ V11_branch_vision_q5_64K               PROFILE=vision SIZES="20000 40000" $T $Q5
case_ V12_branch_fallback_q4_131K            SIZES="20000 80000" $T $Q4 -c 131072
echo "V2 DONE"
