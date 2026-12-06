#!/usr/bin/env bash
# Measurements for QWEN4.md "Package 1" (needs the GPU; refuses to run while anything else holds it).
#   gates/p1_measure.sh bench <tag> <bin-dir>          llama-bench tg128 at depth 0/32K/80K and pp2048, no offload, q8_0 KV
#   gates/p1_measure.sh server <tag> [VAR=value ...]    start.sh qwen4 with these knobs in its own systemd scope, one real
#                                                       ~30K prompt uncached + cached, 128 greedy tokens, VRAM/RAM peak
# Results: gates/p1_out/<tag>.* ; summary lines appended to gates/p1_out/results.tsv
set -euo pipefail
R=$(cd "$(dirname "$0")/.." && pwd); O=$R/gates/p1_out; mkdir -p "$O"; mode=${1:?bench|server}; tag=${2:?tag}; shift 2
busy=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader | grep -v claude-desktop || true)
[ -z "$busy" ] || { echo "GPU busy: $busy" >&2; exit 1; }
systemctl --user list-units 'mimo-*' --no-legend | grep -q running && { echo "a mimo-* unit is running" >&2; exit 1; }
"$R/../eml-seminar/model-dev/mimo-coder/space/cooling.sh" 100 | tail -1 | grep -q '6/6' || { echo "cooling not at 100 %, stop" >&2; exit 1; }
M=$R/bundle/models/qwen4/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
if [ "$mode" = bench ]; then
  BIN=${1:?bin dir}
  "$BIN/llama-bench" -m "$M" -ngl 99 -fa on -b 2048 -ub 512 -ot per_layer_token_embd=CPU -ctk q8_0 -ctv q8_0 -p 0 -n 128 -d 0,32768,81920 -r 3 -o jsonl > "$O/$tag.tg.jsonl" 2> "$O/$tag.tg.err"
  "$BIN/llama-bench" -m "$M" -ngl 99 -fa on -b 2048 -ub 512 -ot per_layer_token_embd=CPU -ctk q8_0 -ctv q8_0 -p 2048 -n 0 -r 3 -o jsonl > "$O/$tag.pp.jsonl" 2> "$O/$tag.pp.err"
  python3 - "$O" "$tag" <<'PY'
import json,sys,glob
for f in sorted(glob.glob(f"{sys.argv[1]}/{sys.argv[2]}.*.jsonl")):
    for line in open(f):
        try: r=json.loads(line)
        except: continue
        print(f"{sys.argv[2]}\t{f.split('.')[-2]}\tdepth={r.get('n_depth')}\t{r.get('avg_ts'):.1f}±{r.get('stddev_ts'):.1f} tok/s", file=open(f"{sys.argv[1]}/results.tsv","a"))
PY
  tail -5 "$O/results.tsv"; exit 0
fi
# server: knobs from the arguments, own scope so an OOM kill does not take the desktop app with it
unit=p1-$tag-$$
systemd-run --user --scope --unit "$unit" -p OOMPolicy=continue env "$@" "$R/bundle/start.sh" qwen4 > "$O/$tag.server.log" 2>&1 &
( while true; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits >> "$O/$tag.vram"; free -m | awk '/Mem:/{print $2-$7}' >> "$O/$tag.ram"; sleep 1; done ) & SAMP=$!
trap 'kill $SAMP 2>/dev/null; systemctl --user stop "$unit.scope" 2>/dev/null || true' EXIT
for i in $(seq 1 300); do curl -s localhost:8080/health 2>/dev/null | grep -q '"ok"' && break; systemctl --user is-active --quiet "$unit.scope" || break; sleep 2; done
curl -s localhost:8080/health 2>/dev/null | grep -q '"ok"' || { echo "$tag	server did not start: $(grep -m1 -E 'error|failed|out of memory' "$O/$tag.server.log" | cut -c1-160)" | tee -a "$O/results.tsv"; exit 1; }
python3 - "$O" "$tag" "$R" <<'PY'
import json,urllib.request,sys,time
out,tag,R=sys.argv[1:4]
code=open(f"{R}/llama.cpp-qwen4/src/llama-context.cpp").read()+open(f"{R}/llama.cpp-qwen4/src/llama-model-loader.cpp").read()
prompt=code[:110000]+"\n\n# Summary of the files above:\n"   # ~30K tokens of real source
def run(cache):
    req=urllib.request.Request("http://localhost:8080/completion",data=json.dumps({"prompt":prompt,"n_predict":128,"temperature":0,"cache_prompt":cache}).encode(),headers={"Content-Type":"application/json"})
    t=json.load(urllib.request.urlopen(req,timeout=3600))["timings"]
    return t["prompt_n"],t["prompt_per_second"],t["predicted_per_second"]
a=run(False); b=run(True)
line=f"{tag}\tserver\tprompt={a[0]}\tprefill={a[1]:.0f} tok/s\tdecode_after={a[2]:.1f} tok/s\tdecode_cached={b[2]:.1f} tok/s"
print(line); open(f"{out}/results.tsv","a").write(line+"\n")
PY
echo "$tag	vram_peak=$(sort -n "$O/$tag.vram" | tail -1) MiB	ram_peak=$(sort -n "$O/$tag.ram" | tail -1) MiB" | tee -a "$O/results.tsv"
grep -E 'draft acceptance|moe_cache|lazy read|CUDA_Host|load_tensors' "$O/$tag.server.log" | tail -5 || true
