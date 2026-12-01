#!/usr/bin/env bash
# V: real-load validation of the configurations proposed from E3 (MTP n-max 5, KV q8_0/q8_0) before they ship.
# Each case: bundle/test_vram.sh (prefills + decode, peak VRAM); result line appended to results/V.tsv. Restart-safe.
set -uo pipefail
cd "$(dirname "$0")"
ROOT=$(cd .. && pwd); T=$ROOT/bundle/test_vram.sh
Q5=$ROOT/gguf/Qwen3.8-27B-UD-Q5_K_M.gguf; Q4=$ROOT/gguf/Qwen3.8-27B-UD-Q4_K_XL.gguf
mkdir -p results
while pgrep -f 'run_lqer_eval.sh|run_ablations.sh|bin/llama-server|bin/llama-perplexity' >/dev/null; do sleep 30; done
[ -f results/V.tsv ] || echo -e "case\tdesktop_mib\tresult" > results/V.tsv
case_() {  # $1 name, then env assignments and args via "$@"
  local name=$1; shift
  grep -q "^$name	" results/V.tsv && return
  local d; d=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
  local out; out=$(env "$@" 2>&1 | tr '\n' ' ')
  echo -e "$name\t$d\t$out" | tee -a results/V.tsv
}
g=GGML_CUDA_DISABLE_GRAPHS=1
case_ V1_fidelity_q5_q8q8_n5_80K   $g SIZES="20000 75000" $T $Q5 -c 81920 -ctk q8_0 -ctv q8_0 --spec-draft-n-max 5
case_ V2_deep_q5_q8q4_n5_106K      $g SIZES="20000 80000" $T $Q5 -c 106496 -ctk q8_0 -ctv q4_0 --spec-draft-n-max 5
case_ V3_vote_q5_q8q8_98K          $g PROFILE=vote SIZES=20000 N_CMPL=3 $T $Q5 -ctk q8_0 -ctv q8_0
case_ V4_fallback_q4_q8q4_n5_131K  SIZES="20000 80000" $T $Q4 -c 131072 -ctk q8_0 -ctv q4_0 --spec-draft-n-max 5
case_ V5_fallback_q4_q8q8_n5_131K  SIZES="20000 80000" $T $Q4 -c 131072 -ctk q8_0 -ctv q8_0 --spec-draft-n-max 5

case_ V6_fidelity_q5_q8q8_n5_106K  $g SIZES="20000 80000" $T $Q5 -c 106496 -ctk q8_0 -ctv q8_0 --spec-draft-n-max 5
case_ V7_fidelity_q5_q8q8_n5_96K   $g SIZES="20000 80000" $T $Q5 -c 98304 -ctk q8_0 -ctv q8_0 --spec-draft-n-max 5
echo "V DONE"
