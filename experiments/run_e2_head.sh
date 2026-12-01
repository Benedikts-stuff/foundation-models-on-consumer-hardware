#!/usr/bin/env bash
# E2 addendum: r64 adapter including the output head (most sensitive family per GiB in E0). Restart-safe.
set -uo pipefail
cd "$(dirname "$0")"
out=results/E2_UD-Q4_K_XL_r64-head.json; [ -s $out ] && exit 0
while pgrep -f 'run_e6.sh|run_validate.sh|bin/llama-server|bin/llama-perplexity' >/dev/null; do sleep 30; done
../llama.cpp/build/bin/llama-perplexity -m ../gguf/Qwen3.8-27B-UD-Q4_K_XL.gguf --lora adapters/lqer-UD-Q4_K_XL-r64-head.gguf \
  -f ../quant/heldout.txt -c 32768 -b 2048 -fa on --kl-divergence-base /mnt/ml_data/qwen38/logits/q8-32k.bin --kl-divergence \
  > logs/E2_UD-Q4_K_XL_r64-head.log 2>&1
python3 - logs/E2_UD-Q4_K_XL_r64-head.log $out <<'PY'
import json, os, re, sys
t = open(sys.argv[1]).read(); g = lambda p: float(re.search(p, t).group(1))
res = {"experiment": "E2", "base": "UD-Q4_K_XL", "rank": 64, "incl_output_head": True,
       "adapter_bytes": os.path.getsize("adapters/lqer-UD-Q4_K_XL-r64-head.gguf"),
       "mean_kld": g(r"Mean\s+KLD:\s+([\d.]+)"), "kld_99": g(r"99\.0%\s+KLD:\s+([\d.]+)"), "same_top": g(r"Same top p:\s+([\d.]+)")}
json.dump(res, open(sys.argv[2] + ".tmp", "w"), indent=1); os.replace(sys.argv[2] + ".tmp", sys.argv[2]); print(res)
PY
