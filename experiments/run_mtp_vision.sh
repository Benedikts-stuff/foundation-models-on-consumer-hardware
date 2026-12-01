#!/usr/bin/env bash
# V9 (team 2026-11-30, "nur wenn kaum Zeit"): does MTP work with the vision projector loaded in our build?
# The plan made Vision a separate profile without MTP because MTP + --mmproj was incompatible in the builds we had read
# about (build_plan.tex, Vision); our build was never checked. Same context as the vision profile (64K) in both configs:
#   mtp_mmproj  fidelity args (MTP n-max 5, probabilistic) + --mmproj: loads? image answer? text decode tok/s + acceptance
#   mtp_only    fidelity args, no mmproj: text decode reference for the same request
# Image: the synthetic I4 PNG (3 red squares, 2 blue circles), answer OK when its first two numbers are 3, 2.
# ~4 min. Restart-safe: skips configs already in results/V9.tsv.
set -uo pipefail
cd "$(dirname "$0")"
X=$PWD; R=$X/results/V9.tsv
while pgrep -f 'run_inkling_i5\.sh|run_inkling_e11\.sh|run_inkling\.sh|bin/llama-server|bin/llama-perplexity|lm_eval' >/dev/null; do sleep 60; done
cd ../bundle
rec() { echo -e "$1\t$2" | tee -a "$R"; }
one() {  # $1 id, rest: extra llama-server args
  local id=$1; shift
  grep -q "^$id	" "$R" 2>/dev/null && return 0
  mapfile -d '' cmd < <(python3 gateway.py --server-cmd fidelity 8081)
  "${cmd[@]}" -c 65536 "$@" > "$X/logs/V9_$id.log" 2>&1 &
  local sp=$!
  until curl -sf localhost:8081/health >/dev/null; do
    kill -0 $sp 2>/dev/null || { rec $id "LOAD FAILED: $(grep -i -E 'error|fail|not supported' "$X/logs/V9_$id.log" | tail -2 | tr '\n' ' ')"; return 0; }
    sleep 2; done
  ( while kill -0 $sp 2>/dev/null; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; sleep 0.5; done ) > "$X/logs/V9_$id.mem" &
  local mon=$!
  local out; out=$(python3 - "$X/logs/INK_vision_test.png" "$id" <<'EOF' 2>&1
import base64, json, re, sys, urllib.request
def chat(content, n):
    b = {"max_tokens": n, "messages": [{"role": "user", "content": content}]}
    r = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8081/v1/chat/completions",
        json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=900))
    t = r.get("timings", {}); m = r["choices"][0]["message"]
    acc = f"{t.get('draft_n_accepted')}/{t.get('draft_n')}" if "draft_n" in t else "n/a"
    return (m.get("content") or "").strip(), r["usage"]["completion_tokens"], round(t.get("predicted_per_second", 0), 1), acc
# text first: the same request in both configs (thinking on, 1500 tokens of reasoning on a short AIME-style problem)
c, n, tps, acc = chat("Find the number of positive divisors of 2^10 * 3^5 that are perfect squares. Think step by step.", 1500)
print(f"text: {n} tok, decode {tps} tok/s, drafts accepted {acc}", end="; ")
if sys.argv[2] == "mtp_mmproj":
    url = "data:image/png;base64," + base64.b64encode(open(sys.argv[1], "rb").read()).decode()
    q = "How many red squares and how many blue circles are in the image? Answer exactly as: <red squares>, <blue circles>"
    c, n, tps, acc = chat([{"type": "text", "text": q}, {"type": "image_url", "image_url": {"url": url}}], 2048)
    print(f"image: answer {c[-60:]!r}, {n} tok, decode {tps} tok/s, drafts accepted {acc},",
          "OK" if re.findall(r"\d+", c)[:2] == ["3", "2"] else "WRONG", end="; ")
EOF
)
  local alive=yes; kill -0 $sp 2>/dev/null || alive="NO (crashed)"
  kill $sp 2>/dev/null; wait $sp 2>/dev/null; kill $mon 2>/dev/null
  rec $id "$(echo "$out" | tr '\n' ' ') server alive: $alive; peak VRAM $(sort -n "$X/logs/V9_$id.mem" | tail -1) MiB"
}
[ -s "$X/logs/INK_vision_test.png" ] || { echo "I4 test image missing" >&2; exit 1; }
one mtp_mmproj --mmproj models/mmproj.gguf
one mtp_only
echo "V9 DONE"
