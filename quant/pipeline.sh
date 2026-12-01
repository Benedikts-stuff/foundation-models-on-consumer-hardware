#!/usr/bin/env bash
# Layer A pipeline, restart-safe: rerun ./pipeline.sh after any shutdown and it continues.
# Every stage is skipped when its final file exists; every file is written as .tmp and renamed
# when complete, so an interrupted stage is simply redone (download resumes byte-exact).
#   1 BF16 download (curl -C -)  2 calibration traces (needs llama-server; skips finished items)
#   3 Q8_0 reference             4 imatrix on Q8_0     5 sweep.sh (KLD base + one row per family)
set -euo pipefail
cd "$(dirname "$0")"
D=/mnt/ml_data/qwen38
BIN=../llama.cpp/build/bin
HF=https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/main/BF16
declare -A SHARD=([Qwen3.8-27B-BF16-00001-of-00002.gguf]=49986159616 [Qwen3.8-27B-BF16-00002-of-00002.gguf]=4671576000)
N_CALIB=120
# fstab has nofail: without this check a failed mount would silently fill the NVMe instead
mountpoint -q /mnt/ml_data && touch /mnt/ml_data/.rw && rm /mnt/ml_data/.rw \
  || { echo "/mnt/ml_data not mounted read-write (Windows fast startup?); mount it, then rerun" >&2; exit 1; }
mkdir -p logs $D/bf16 $D/calib/conv $D/logits
log() { echo "[$(date '+%F %H:%M')] $*" | tee -a logs/pipeline.log; }
server_up() { curl -sf localhost:8081/health >/dev/null; }
stop_server() { pkill -f gateway.py || true; sleep 5; pkill -f llama-server || true; sleep 5; }

download() {
  for f in "${!SHARD[@]}"; do
    until [ "$(stat -c %s $D/bf16/$f 2>/dev/null || echo 0)" = "${SHARD[$f]}" ]; do
      curl -sSL -C - --retry 10 -o $D/bf16/$f "$HF/$f" || sleep 30
    done
  done
}

log "pipeline start"
download > logs/download.log 2>&1 &
dl=$!

if [ "$(ls $D/calib/conv/*.txt 2>/dev/null | wc -l)" -lt $N_CALIB ]; then
  if ! server_up; then   # after a reboot: start the Fidelity server for the trace generation
    mapfile -d '' cmd < <(python3 ../bundle/gateway.py --server-cmd fidelity 8081)
    "${cmd[@]}" > logs/calib-server.log 2>&1 &
    until server_up; do sleep 3; done
  fi
  log "stage 2: calibration traces ($(ls $D/calib/conv/*.txt 2>/dev/null | wc -l)/$N_CALIB done)"
  python3 ../calib/make_calib.py http://127.0.0.1:8081 $D/calib/conv >> ../calib/make_calib.log 2>&1
fi
log "stage 2 done: $(ls $D/calib/conv/*.txt | wc -l) conversations"
[ -s $D/calib/mix.txt ] || { cat $D/calib/conv/*.txt > $D/calib/mix.txt.tmp && mv $D/calib/mix.txt.tmp $D/calib/mix.txt; }

wait $dl
log "stage 1 done: BF16 complete"

if [ ! -s $D/Qwen3.8-27B-Q8_0.gguf ]; then
  log "stage 3: Q8_0 reference"
  $BIN/llama-quantize $D/bf16/Qwen3.8-27B-BF16-00001-of-00002.gguf $D/Q8_0.tmp.gguf Q8_0 > logs/quant-q8.log 2>&1
  mv $D/Q8_0.tmp.gguf $D/Qwen3.8-27B-Q8_0.gguf
fi
log "stage 3 done: Q8_0 $(stat -c %s $D/Qwen3.8-27B-Q8_0.gguf) bytes"

stop_server   # stages 4-5 need the whole GPU
if [ ! -s $D/imatrix-ours.gguf ]; then
  log "stage 4: imatrix"
  $BIN/llama-imatrix -m $D/Qwen3.8-27B-Q8_0.gguf -f $D/calib/mix.txt -o $D/imatrix.tmp.gguf \
    -c 512 -b 512 -fa on --parse-special --process-output --nextn > logs/imatrix.log 2>&1
  mv $D/imatrix.tmp.gguf $D/imatrix-ours.gguf
fi
log "stage 4 done: imatrix"

log "stage 5: sensitivity sweep (KLD base first)"
./sweep.sh > logs/sweep.out 2>&1
log "stage 5 done"; cat sweep.tsv | tee -a logs/pipeline.log
log "PIPELINE DONE"
