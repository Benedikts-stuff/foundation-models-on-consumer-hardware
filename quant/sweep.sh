#!/usr/bin/env bash
# Plan Layer A steps 5 (sensitivity sweep) and 7 (KLD at depth).
# For each tensor family: that family at 4-bit (q4_k), everything else at Q8_0.
# Records KLD at 32K against the Q8_0 reference logits and the GiB saved.
#   ./sweep.sh            run all families (resumable: finished rows in sweep.tsv are skipped)
#   ./sweep.sh kld FILE   only measure KLD of an existing GGUF (used for candidates)
set -euo pipefail
cd "$(dirname "$0")"
BIN=../llama.cpp/build/bin
SRC=/mnt/ml_data/qwen38/bf16/Qwen3.8-27B-BF16-00001-of-00002.gguf
IMX=/mnt/ml_data/qwen38/imatrix-ours.gguf
REF=/mnt/ml_data/qwen38/Qwen3.8-27B-Q8_0.gguf
BASE=/mnt/ml_data/qwen38/logits/q8-32k.bin
HELD=heldout.txt
TMP=../gguf/sweep; mkdir -p "$TMP" logs

kld() {  # $1 gguf, $2 tag -> prints mean KLD; no -ngl so llama.cpp fits layers to free VRAM
  /usr/bin/time -v $BIN/llama-perplexity -m "$1" -f $HELD -c 32768 -b 2048 -fa on --kl-divergence-base $BASE --kl-divergence \
    > "logs/kld-$2.log" 2>&1
  grep -E '^Mean +KLD' "logs/kld-$2.log" | awk '{print $3}'
}

if [ "${1:-}" = kld ]; then echo "$(basename "$2")	$(kld "$2" "$(basename "$2" .gguf)")"; exit; fi

# reference logits, once (Q8_0 vs BF16 is KLD 0.0009 per the plan; BF16 doesn't fit 24+32 GB)
# atomic: written to .tmp and renamed, so an interrupted run is simply redone
if [ ! -s $BASE ]; then
  /usr/bin/time -v $BIN/llama-perplexity -m $REF -f $HELD -c 32768 -b 2048 -fa on --kl-divergence-base $BASE.tmp > logs/base.log 2>&1
  mv $BASE.tmp $BASE
fi

declare -A FAM=(
  [ffn_upgate]='ffn_(up|gate)\.weight'
  [ffn_down]='ffn_down\.weight'
  [attn_full]='attn_(q|k|v|output)\.weight'
  [dn_qkv]='attn_qkv\.weight'
  [dn_out]='ssm_out\.weight'
  [dn_gate]='(attn_gate|ssm_alpha|ssm_beta)\.weight'
  [embd]='token_embd\.weight'
  [output]='^output\.weight'
)
ref_bytes=$(stat -c %s $REF)
[ -f sweep.tsv ] || echo -e "family\tkld32k\tgib_saved\tkld_per_gib" > sweep.tsv
for f in "${!FAM[@]}"; do
  grep -q "^$f	" sweep.tsv && continue
  out=$TMP/$f.gguf
  rm -f $TMP/*.gguf   # leftover from an interrupted family
  $BIN/llama-quantize --imatrix $IMX --tensor-type "${FAM[$f]}=q4_k" $SRC $out Q8_0 > logs/quant-$f.log 2>&1
  k=$(kld $out $f)
  [ -n "$k" ] || { echo "KLD failed for $f, see logs/kld-$f.log" >&2; exit 1; }
  saved=$(python3 -c "print(round(($ref_bytes-$(stat -c %s $out))/2**30,3))")
  echo -e "$f\t$k\t$saved\t$(python3 -c "print(round($k/max($saved,1e-3),5))")" | tee -a sweep.tsv
  rm -f $out
done
sort -t$'\t' -k4,4g sweep.tsv | column -t
