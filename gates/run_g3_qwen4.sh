#!/usr/bin/env bash
# Qwen4 on the three G3 coding tasks, unattended through OpenCode (Build agent, PROMPT.md as the prompt), like
# gates/run_counterparts.sh but against the plain llama-server from `bundle/start.sh qwen4` (must be running).
# Afterwards: hidden evaluation tests and the solution's own tests (6 GB address-space cap each: a runaway solution must not OOM the desktop). Everything under gates/g3_qwen4/ (results.tsv in logs/).
set -uo pipefail
R=$(cd "$(dirname "$0")/.." && pwd); O=$R/gates/g3_originals; EV=$R/gates/g3_evaluation; CFG=$R/bundle/opencode/opencode-qwen4.jsonc
# G3_MODEL=qwen4-low (one of the models in the jsonc) runs that variant into gates/g3_qwen4/<model>/ instead
if [ -n "${G3_MODEL:-}" ]; then  # G3_RUN=2 for a repeat into <model>-2/
  D=$R/gates/g3_qwen4/$G3_MODEL${G3_RUN:+-$G3_RUN}
  mkdir -p "$D"; sed -e "s#\"model\": \"qwen4-local/qwen4-low\"#\"model\": \"qwen4-local/$G3_MODEL\"#" -e "s#http://127.0.0.1:8080/v1#${G3_URL:-http://127.0.0.1:8080}/v1#" "$CFG" > "$D/opencode.jsonc"
  CFG=$D/opencode.jsonc; cd "$D"
else
  mkdir -p "$R/gates/g3_qwen4" && cd "$R/gates/g3_qwen4"
fi
mkdir -p work solutions logs
counts() { python3 -c 'import re,sys
s=sys.stdin.read(); g=lambda k: sum(int(n) for n in re.findall(r"(\d+) "+k, s))
p=g("passed"); print(p, p+g("failed")+g("error"))'; }
U=${G3_URL:-http://127.0.0.1:8080}  # G3_URL=http://127.0.0.1:18451 for Strata
until curl -s "$U/v1/models" | grep -q '"id"'; do sleep 5; done
[ -f logs/results.tsv ] || echo -e "problem\tminutes\topencode_exit\thidden_passed\thidden_total\town_passed\town_total\tseconds" > logs/results.tsv
for prob in ${@:-problem_1_bugfix problem_2_feature problem_3_from_scratch}; do
  [ -d "solutions/$prob" ] && { echo "$prob done, skipping"; continue; }
  W=$PWD/work/$prob/$prob; L=$PWD/logs  # own parent dir: nothing else for the agent to wander into
  rm -rf "$PWD/work/$prob"; mkdir -p "$W"; cp -a "$O/$prob/." "$W"; (cd "$W" && git init -q && git add -A && git -c user.name=eval -c user.email=eval@local commit -qm pristine)
  echo "[$(date +%H:%M)] $prob: opencode run"; t0=$(date +%s)
  (cd "$W" && OPENCODE_CONFIG="$CFG" timeout "${G3_TIMEOUT:-3h}" opencode run "$(cat PROMPT.md)") > "$L/$prob.opencode.log" 2>&1; rc=$?
  mins=$(( ($(date +%s) - t0) / 60 ))
  n=${prob:8:1}
  hid=$(cd "$W" && ulimit -v 6291456 && PYTHONPATH=. timeout 600 pytest -q -p no:cacheprovider "$EV/test_eval_problem_$n.py" 2>&1 | tee "$L/$prob.hidden.log" | tail -3 | counts)
  own=$( [ -d "$W/tests" ] && (cd "$W" && ulimit -v 6291456 && PYTHONPATH=. timeout 900 pytest -q -p no:cacheprovider tests 2>&1 | tee "$L/$prob.own.log" | tail -3 | counts) || echo "0 0")
  find "$W" \( -name __pycache__ -o -name .pytest_cache \) -prune -exec rm -rf {} +
  cp -a "$W" "solutions/$prob"
  echo -e "$prob\t$mins\t$rc\t${hid// /$'\t'}\t${own// /$'\t'}\t$(( $(date +%s) - t0 ))" | tee -a logs/results.tsv
done
echo "ALL DONE"
