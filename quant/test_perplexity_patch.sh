#!/usr/bin/env bash
# Equivalence test: patched llama-perplexity (streaming per batch) vs the original b12819 binary.
# Small context so the original fits in RAM. Checks both code paths and both functions:
#   multi-batch (-c 4096 -b 1024, the patched path) and single-batch (-c 1024 -b 1024, unchanged path),
#   for the base-logits writer (perplexity) and the comparison (kl_divergence).
set -euo pipefail
cd "$(dirname "$0")"
BIN=../llama.cpp/build/bin
REF=/mnt/ml_data/qwen38/Qwen3.8-27B-Q8_0.gguf
TST=../gguf/Qwen3.8-27B-UD-Q4_K_XL.gguf
T=logs/patchtest; mkdir -p $T
fail=0
for cfg in "4096 1024 4" "1024 1024 8"; do
  set -- $cfg; c=$1; b=$2; n=$3; tag=c$c-b$b
  for v in orig new; do
    exe=$BIN/llama-perplexity; [ $v = orig ] && exe=$BIN/llama-perplexity.orig
    $exe -m $REF -f heldout.txt -c $c -b $b --chunks $n -fa on --kl-divergence-base $T/base-$tag-$v.bin > $T/base-$tag-$v.log 2>&1
    $exe -m $TST -f heldout.txt -c $c -b $b --chunks $n -fa on -ngl 99 --kl-divergence-base $T/base-$tag-orig.bin --kl-divergence > $T/kld-$tag-$v.log 2>&1
  done
  if cmp -s $T/base-$tag-orig.bin $T/base-$tag-new.bin; then echo "$tag base logits file: IDENTICAL ($(stat -c %s $T/base-$tag-new.bin) bytes)"; else echo "$tag base logits file: DIFFERENT"; fail=1; fi
  for v in orig new; do printf '%s %-4s ' $tag $v; grep -E 'Final estimate' $T/base-$tag-$v.log | tr -d '\n'; printf ' | '; grep -E '^(Mean +KLD|Mean PPL\(Q\)|Same top p|RMS Δp)' $T/kld-$tag-$v.log | tr -s ' ' | tr '\n' ' '; echo; done
  diff <(grep -E '^(Mean|Maximum|99\.9|99\.0|Median|Minimum|RMS|Same|Cor|ln)' $T/kld-$tag-orig.log) <(grep -E '^(Mean|Maximum|99\.9|99\.0|Median|Minimum|RMS|Same|Cor|ln)' $T/kld-$tag-new.log) > $T/kld-$tag.diff \
    && echo "$tag KLD statistics: IDENTICAL" || { echo "$tag KLD statistics differ:"; cat $T/kld-$tag.diff; fail=1; }
done
[ $fail = 0 ] && echo "PATCH TEST PASS" || echo "PATCH TEST: see differences above"
