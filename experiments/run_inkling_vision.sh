#!/usr/bin/env bash
# E10 I4 (team OK 2026-11-30, mmproj-F16 only): Inkling-2-Mini vision on the RTX 3090. Starts after run_inkling.sh.
#   fit   real-load VRAM with the mmproj loaded (vision profile, KV q8_0, no drafter), 131K and 262K -> results/INK.tsv
#   image one synthetic image through the gateway (routes to the vision profile by itself): 3 red squares + 2 blue
#         circles on white; the answer must name both counts. Peak VRAM of the whole card -> results/INK.tsv
# Restart-safe (TSV ids). Stop any time; rerun continues.
set -uo pipefail
cd "$(dirname "$0")"
ROOT=$(cd .. && pwd); B=$ROOT/bundle
M=/mnt/ml_data/inkling/Inkling-2-Mini-UD-Q4_K_XL.gguf
R=results/INK.tsv; mkdir -p results logs; [ -f $R ] || echo -e "case\tdesktop_mib\tresult" > $R
[ -s /mnt/ml_data/inkling/mmproj-F16.gguf ] || { echo "mmproj-F16.gguf missing" >&2; exit 1; }
while pgrep -f 'run_inkling\.sh|run_e4d_fix\.sh|run_e4d\.sh|bin/llama-server|bin/llama-perplexity|lm_eval' >/dev/null; do sleep 60; done
rec() { echo -e "$1\t$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)\t$2" | tee -a $R; }
done_() { grep -q "^$1	" $R; }
export GW_PROFILES=$B/profiles-inkling.json

fit() {  # id sizes ctx
  done_ $1 || rec $1 "$(PROFILE=vision SIZES="$2" "$B/test_vram.sh" $M -c $3 2>&1 | tr '\n' ' ')"
}
fit I4_fit_vision_131k "20000 80000" 131072
fit I4_fit_vision_262k "20000 80000 120000" 262144

done_ I4_image && { echo "INKLING VISION DONE"; exit 0; }
gw_pid() { ps -eo pid,args | awk '$2=="python3" && $3 ~ /gateway.py$/ {print $1}'; }
GW_NO_ADAPT=1 GW_CLOSE_THINKING=0 GW_EFFORT=high GW_LADDER_AT=1000000,1000000,1000000 \
  GW_SINGLE_LOG="$PWD/results/INK_vision_single.jsonl" setsid python3 "$B/gateway.py" > logs/INK_vision_gateway.log 2>&1 &
until grep -q 'ready on' logs/INK_vision_gateway.log; do grep -q Traceback logs/INK_vision_gateway.log && { echo "gateway failed" >&2; exit 1; }; sleep 3; done
( while :; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; sleep 0.5; done ) > logs/INK_vision.mem & MON=$!
trap 'kill $MON 2>/dev/null; kill -TERM $(gw_pid) 2>/dev/null' EXIT
out=$(python3 - <<'EOF' 2>&1
import base64, json, re, struct, urllib.request, zlib
W = H = 512
def px(x, y):  # 3 red squares in the top row, 2 blue circles below, white background
    for cx in (96, 256, 416):
        if abs(x - cx) < 48 and abs(y - 128) < 48: return b"\xdc\x14\x14"
    for cx in (160, 352):
        if (x - cx) ** 2 + (y - 368) ** 2 < 56 ** 2: return b"\x14\x28\xdc"
    return b"\xff\xff\xff"
raw = b"".join(b"\x00" + b"".join(px(x, y) for x in range(W)) for y in range(H))
chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", W, H, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
open("logs/INK_vision_test.png", "wb").write(png)
url = "data:image/png;base64," + base64.b64encode(png).decode()
q = "How many red squares and how many blue circles are in the image? Answer exactly as: <red squares>, <blue circles>"
b = {"model": "qwen38", "max_tokens": 2048, "messages": [{"role": "user", "content": [
    {"type": "text", "text": q}, {"type": "image_url", "image_url": {"url": url}}]}]}
r = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions",
    json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=1800))
m = r["choices"][0]["message"]; c = (m.get("content") or "").strip()
print("answer", repr(c[-120:]), "think_chars", len(m.get("reasoning_content") or ""), "tokens", r["usage"]["completion_tokens"],
      "OK" if re.findall(r"\d+", c)[:2] == ["3", "2"] else "WRONG")
EOF
)
kill $MON 2>/dev/null
rec I4_image "$(echo "$out" | tr '\n' ' ') profile_switch: $(grep -c "starting profile vision" logs/INK_vision_gateway.log); peak VRAM (whole card): $(sort -n logs/INK_vision.mem | tail -1) MiB"
echo "INKLING VISION DONE"
