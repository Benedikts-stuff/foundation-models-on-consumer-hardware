#!/usr/bin/env bash
# Gate G3 blind test, paired: sessions come in pairs (run the SAME task in both sessions of a pair).
# The first session of a pair gets one of the two weight files at random, the second gets the other.
# The key goes to logs/blind-key; do not read it before all grades are in.
#   ./blind.sh --counterpart P1-1   serves the other file than session P1-1 (key: logs/blind-key-counterparts)
set -euo pipefail
cd "$(dirname "$0")"
FILES=(../../gguf/Qwen3.8-27B-UD-Q4_K_XL.gguf ../../gguf/q38-B.gguf)
KEY=logs/blind-key
mkdir -p logs; touch $KEY; chmod 600 $KEY
if [ "${1:-}" = --counterpart ]; then   # same task as session $2, the other file; key stays unread
  orig=$(grep "session=$2 " $KEY | sed 's/.*file=//' || true)
  [ -n "$orig" ] || { echo "unknown session $2" >&2; exit 1; }
  [ "$orig" = "$(basename "${FILES[0]}")" ] && f=${FILES[1]} || f=${FILES[0]}
  id="$2-C"
  touch logs/blind-key-counterparts; chmod 600 logs/blind-key-counterparts
  echo "$(date -Is) session=$id file=$(basename "$f")" >> logs/blind-key-counterparts
  echo "Blind session: $id   (counterpart of $2: same task, the other model)"
else
  n=$(wc -l < $KEY)
  pair=$((n / 2 + 1))
  if (( n % 2 == 0 )); then
    f=${FILES[$((RANDOM % 2))]}; part=1
  else
    last=$(tail -1 $KEY | sed 's/.*file=//')
    [ "$last" = "$(basename "${FILES[0]}")" ] && f=${FILES[1]} || f=${FILES[0]}; part=2
  fi
  id="P${pair}-${part}"
  echo "$(date -Is) session=$id file=$(basename "$f")" >> $KEY
  echo "Blind session: $id   (pair $pair, session $part of 2; use the same task in both sessions of a pair)"
fi
# both files run with the same settings; q38-B needs CUDA graphs off to fit under real load (CUDA OOM at cudaGraphInstantiate)
export GGML_CUDA_DISABLE_GRAPHS=1 GW_NO_ADAPT=1   # keep the exact G3 configuration
keep=$(readlink models/main.gguf)
ln -sfn "$f" models/main.gguf
trap 'ln -sfn "$keep" models/main.gguf' EXIT   # restore the normal model when the session ends
./start.sh
