#!/usr/bin/env bash
# Check that ending a session leaves no llama-server behind (needs the GPU, ~2 min).
# Case INT  = Ctrl+C in the terminal (SIGINT to the whole process group)
# Case TERM = plain `kill` of start.sh
cd "$(dirname "$0")"
count() { ps -eo args | grep -cE '^/home/benedikt/eml-seminar/bundle/bin/llama-server|^python3 gateway.py'; }
fail=0
for sig in INT TERM; do
  rm -f logs/sigtest.log
  setsid ./start.sh > logs/sigtest.log 2>&1 &
  until grep -q Endpoint logs/sigtest.log 2>/dev/null; do sleep 2; done
  gw=$(pgrep -xf 'python3 gateway.py'); pg=$(ps -o pgid= -p "$gw" | tr -d ' ')
  echo "$sig: running processes before = $(count)"
  if [ $sig = INT ]; then kill -INT -- "-$pg"; else kill -TERM "$gw"; fi   # INT to the group, like Ctrl+C
  for _ in $(seq 30); do [ "$(count)" = 0 ] && break; sleep 1; done
  n=$(count)
  echo "$sig: leftover = $n, VRAM = $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
  [ "$n" = 0 ] || fail=1
done
[ $fail = 0 ] && echo "SHUTDOWN TEST PASS" || echo "SHUTDOWN TEST FAIL"
