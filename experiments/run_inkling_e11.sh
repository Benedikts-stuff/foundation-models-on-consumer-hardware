#!/usr/bin/env bash
# E11 (team idea 2026-11-30 "dynamic expert quantization"; mandate: paper-based, pausable): Inkling-specific levers on the
# 3090, after I1-I4. Requantizing the experts is out: the release itself is NVFP4 (HF config: modelopt, NVFP4), so the
# GGUF experts are the original weights. What is left:
#   expert count  static top-k 8 -> 6 -> 4 (expert skipping, Lu et al. 2024): KLD against k=8 and decode tok/s. If tok/s
#                 barely moves, decode is overhead-bound (48 layer visits per token), and byte savings will not pay either.
#   6 attempts    vote profile with 6 slots x 40K: does repeated sampling come almost free in wall time?
# Revised after I1 (2026-11-30 14:30): the DSpark drafter slows Inkling down (I1: 33.6 tok/s probabilistic, 51.6 greedy,
# 66.8 without), so the draft-depth tests are dropped and the expert-count tests run without the drafter (compare with
# I1_fit_nospec_131k). The vote runs in separate slots (-no-kvu): with the unified pool the SWA cache overflowed (I3).
# Starts after I5 and only if Inkling's GPU output was correct (INK_smoke_single exists). Restart-safe.
set -uo pipefail
cd "$(dirname "$0")"
ROOT=$(cd .. && pwd); B=$ROOT/bundle; PPL=$ROOT/llama.cpp-branch/build-v3/bin/llama-perplexity
M=/mnt/ml_data/inkling/Inkling-2-Mini-UD-Q4_K_XL.gguf; L=/mnt/ml_data/inkling/logits
R=results/INK.tsv; mkdir -p $L results logs
while pgrep -f 'run_inkling\.sh|run_inkling_vision\.sh|run_inkling_i5\.sh|run_e4d_fix\.sh|bin/llama-server|bin/llama-perplexity|lm_eval' >/dev/null; do sleep 60; done
[ -d results/INK_smoke_single ] || { echo "Inkling had no correct GPU run (INK_smoke_single missing); E11 skipped" >&2; exit 1; }
rec() { echo -e "$1\t$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)\t$2" | tee -a $R; }
done_() { grep -q "^$1	" $R; }
export GW_PROFILES=$B/profiles-inkling.json
K="--override-kv inkling2_loop.expert_used_count=int:"

fit() {  # id ctx+flags (unquoted on purpose); compare with the 20K line of I1_fit_nospec_131k
  done_ $1 || rec $1 "$(PROFILE=nospec SIZES=20000 "$B/test_vram.sh" $M -c $2 2>&1 | tr '\n' ' ')"
}
# 262K without the drafter (diag 14:40: loads, 23,619 MiB at 20K; with the drafter or the mmproj it does not load): deep prefill
done_ I11_fit_nospec_262k || rec I11_fit_nospec_262k "$(PROFILE=nospec SIZES="20000 80000 200000" "$B/test_vram.sh" $M -c 262144 2>&1 | tr '\n' ' ')"
fit I11_fit_k6 "131072 ${K}6"
fit I11_fit_k4 "131072 ${K}4"
# repeated sampling (team 2026-11-30; self-consistency, Wang et al. 2023; Brown et al. 2024): Inkling's KV is ~half of
# Qwen's per token, so 6 attempts x 40K fit where Qwen fits 3. Per-attempt tok/s vs diag vote_nokvu (3 slots) shows
# whether 6 parallel attempts cost about the wall time of 3 (I5 vote) (overhead-bound decode batches well). Decides on a 6-attempt vote (I6).
done_ I11_fit_vote6_240k || rec I11_fit_vote6_240k "$(N_CMPL=6 PROFILE=vote SIZES=20000 "$B/test_vram.sh" $M -c 245760 -np 6 -no-kvu 2>&1 | tr '\n' ' ')"

P="-f ../quant/heldout.txt -c 8192 --chunks 2 -b 2048 -ngl 99 -fa on --kl-divergence-base $L/k8-8k.bin"  # ~16K tokens
[ -s $L/k8-8k.bin ] || $PPL -m $M $P > logs/I11_kld_base.log 2>&1 || { echo "KLD base failed" >&2; exit 1; }
kld() {  # id extra flags
  done_ $1 || { $PPL -m $M $P --kl-divergence $2 > logs/$1.log 2>&1
                rec $1 "$(grep -E 'Mean +KLD|99\.0% +KLD|Same top p' logs/$1.log | tr -s ' ' | tr '\n' ' ')"; }
}
kld I11_kld_k6 "${K}6"
kld I11_kld_k4 "${K}4"
echo "E11 DONE"
