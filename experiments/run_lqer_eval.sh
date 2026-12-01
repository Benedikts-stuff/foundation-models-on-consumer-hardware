#!/usr/bin/env bash
# E2 evaluation: KLD@32K of a public quant + LQER/QERA-approx adapter (rank 16/32/64), same protocol as E0 (f16 KV).
# Restart-safe: adapters and result JSONs are skipped when present. Waits for the factor cache and a free GPU.
#   ./run_lqer_eval.sh BASE_NAME   e.g. Qwen3.8-27B-UD-Q4_K_XL  (factors in lqer_cache/<short name>)
set -uo pipefail
cd "$(dirname "$0")"
ROOT=$(cd .. && pwd); BIN=$ROOT/llama.cpp/build/bin; PY=$ROOT/evalenv/bin/python
base=$1; short=${base#Qwen3.8-27B-}; cache=lqer_cache/$short; ntarget=${NTARGET:-408}
mkdir -p results adapters logs
until [ "$(ls $cache/*.npz 2>/dev/null | wc -l)" -ge "$ntarget" ]; do sleep 30; done
while pgrep -f 'run_ablations.sh|run_validate.sh|bin/llama-server|bin/llama-perplexity' >/dev/null; do sleep 30; done
for r in 16 32 64; do
  ad=adapters/lqer-$short-r$r.gguf; out=results/E2_${short}_r$r.json
  [ -s $ad ] || $PY lqer.py adapter "$ROOT/gguf/$base.gguf" $cache $r $ad f16 > logs/adapter-$short-r$r.log 2>&1
  [ -s $out ] && continue
  "$BIN/llama-perplexity" -m "$ROOT/gguf/$base.gguf" --lora $ad -f "$ROOT/quant/heldout.txt" -c 32768 -b 2048 -fa on \
    --kl-divergence-base /mnt/ml_data/qwen38/logits/q8-32k.bin --kl-divergence > logs/E2_${short}_r$r.log 2>&1
  python3 - logs/E2_${short}_r$r.log "$out" "$short" "$r" "$(stat -c %s $ad)" <<'EOF'
import json, os, re, sys
log, out, base, r, size = sys.argv[1:]
t = open(log).read()
g = lambda pat: float(re.search(pat, t).group(1))
res = {"experiment": "E2", "base": base, "rank": int(r), "adapter_bytes": int(size),
       "mean_kld": g(r"Mean\s+KLD:\s+([\d.]+)"), "kld_99": g(r"99\.0%\s+KLD:\s+([\d.]+)"), "same_top": g(r"Same top p:\s+([\d.]+)")}
json.dump(res, open(out + ".tmp", "w"), indent=1); os.replace(out + ".tmp", out)
print("E2", res, flush=True)
EOF
done
echo "E2 eval $short DONE"
