#!/usr/bin/env bash
# Plan Layer A steps 6-7: build candidates and measure KLD@32K against Q8_0, plus the UD-Q4_K_XL fallback.
# Restart-safe: each GGUF is built as .tmp and renamed; each measured row in candidates.tsv is kept.
#   A    = allocate.py 19.0 GB budget      B = allocate.py 20.0 GB budget
#   AUTO = llama-quantize --target-size at the size of A (built-in imatrix-driven allocation, extra baseline)
set -euo pipefail
cd "$(dirname "$0")"
BIN=../llama.cpp/build/bin
SRC=/mnt/ml_data/qwen38/bf16/Qwen3.8-27B-BF16-00001-of-00002.gguf
IMX=/mnt/ml_data/qwen38/imatrix-ours.gguf
OUT=../gguf
mkdir -p logs

build() {  # $1 name, rest: llama-quantize args before SRC
  local name=$1; shift
  [ -s $OUT/q38-$name.gguf ] && return
  eval "$BIN/llama-quantize --imatrix $IMX $* $SRC $OUT/q38-$name.tmp.gguf Q8_0" > logs/quant-$name.log 2>&1
  mv $OUT/q38-$name.tmp.gguf $OUT/q38-$name.gguf
}

build A "$(python3 allocate.py 19.0 --args)"
build B "$(python3 allocate.py 20.0 --args)"
build AUTO "--target-size $(stat -c %s $OUT/q38-A.gguf)b"

[ -f candidates.tsv ] || echo -e "file\tbytes\tkld32k" > candidates.tsv
for f in Qwen3.8-27B-UD-Q4_K_XL q38-A q38-B q38-AUTO; do
  grep -q "^$f	" candidates.tsv && continue
  k=$(./sweep.sh kld $OUT/$f.gguf | cut -f2)
  [ -n "$k" ] || { echo "KLD failed for $f" >&2; exit 1; }
  echo -e "$f\t$(stat -c %s $OUT/$f.gguf)\t$k" | tee -a candidates.tsv
done
column -t candidates.tsv
