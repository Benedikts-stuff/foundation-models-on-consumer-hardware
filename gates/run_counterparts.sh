#!/usr/bin/env bash
# G3 counterpart sessions, unattended: each task again with the OTHER model, OpenCode non-interactive (Build agent,
# whole PROMPT.md as the prompt, no human input). Each run starts from a fresh copy of the pristine task.
# Restart-safe: a finished session sits in g3_solutions/<SID>-C and is skipped; an interrupted one is redone.
set -uo pipefail
cd "$(dirname "$0")"
B=$(cd ../bundle && pwd); O=g3_originals; W=$PWD/g3_work; OUT=g3_solutions
mkdir -p "$W" "$OUT" logs
[ -z "$(git status --porcelain -- "$O")" ] || { echo "g3_originals modified; aborting" >&2; exit 1; }  # pristine check against the project repo
gw_pid() { ps -eo pid,args | awk '$2=="python3" && $3=="gateway.py" {print $1}'; }
[ -z "$(gw_pid)" ] || { echo "a gateway is already running; stop it first" >&2; exit 1; }
[ -f logs/counterparts.tsv ] || echo -e "session\ttask\tminutes\topencode_exit" > logs/counterparts.tsv

for job in "P1-1 problem_1_bugfix" "P1-2 problem_2_feature" "P2-1 problem_3_from_scratch"; do
  set -- $job; sid=$1-C; prob=$2
  [ -d "$OUT/$sid" ] && { echo "$sid done, skipping"; continue; }
  rm -rf "$W/$sid"; cp -a "$O/$prob" "$W/$sid"
  echo "[$(date +%H:%M)] $sid: starting gateway"
  setsid "$B/blind.sh" --counterpart "$1" > "logs/$sid.gateway.log" 2>&1 &
  until grep -q Endpoint "logs/$sid.gateway.log"; do
    grep -q 'unknown session\|Traceback' "logs/$sid.gateway.log" && { echo "gateway failed, see logs/$sid.gateway.log" >&2; exit 1; }
    sleep 3
  done
  echo "[$(date +%H:%M)] $sid: opencode run on $prob"
  t0=$(date +%s)
  (cd "$W/$sid" && OPENCODE_CONFIG="$B/opencode/opencode.jsonc" timeout 5h opencode run "$(cat PROMPT.md)") > "logs/$sid.opencode.log" 2>&1
  rc=$?
  mins=$(( ($(date +%s) - t0) / 60 ))
  kill -TERM $(gw_pid) 2>/dev/null
  while [ -n "$(gw_pid)" ]; do sleep 2; done; sleep 3   # blind.sh restores the model link on exit
  rm -rf "$OUT/$sid.tmp"; cp -a "$W/$sid" "$OUT/$sid.tmp"
  find "$OUT/$sid.tmp" \( -name __pycache__ -o -name .pytest_cache \) -prune -exec rm -rf {} +
  mv "$OUT/$sid.tmp" "$OUT/$sid"
  echo -e "$sid\t$prob\t$mins\t$rc" >> logs/counterparts.tsv
  echo "[$(date +%H:%M)] $sid: done in $mins min (opencode exit $rc)"
done
echo "ALL COUNTERPARTS DONE"
