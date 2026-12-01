#!/usr/bin/env bash
# Objective G3 scores: hidden evaluation tests (g3_evaluation/, originally ~/coding_test/_evaluation) and the solution's own tests,
# for every saved solution in g3_solutions/. Writes logs/eval_g3.tsv. Does not need the GPU.
cd "$(dirname "$0")"
EV=${G3_EVAL:-$PWD/g3_evaluation}  # absolute: the tests run from inside each solution
out=logs/eval_g3.tsv
echo -e "session\tproblem\thidden_passed\thidden_total\town_passed\town_total" > $out
counts() {  # pytest summary line -> "passed total"
  python3 -c 'import re,sys
s=sys.stdin.read(); g=lambda k: sum(int(n) for n in re.findall(r"(\d+) "+k, s))
p=g("passed"); print(p, p+g("failed")+g("error"))'
}
for d in g3_solutions/*/; do
  sid=$(basename "$d")
  if [ -d "$d/cachekit" ]; then n=1; elif [ -d "$d/taskflow" ]; then n=2; elif [ -d "$d/sheetengine" ]; then n=3; else continue; fi
  hid=$(cd "$d" && PYTHONPATH=. timeout 600 pytest -q -p no:cacheprovider "$EV/test_eval_problem_$n.py" 2>&1 | tail -3 | counts)
  own=$( [ -d "$d/tests" ] && (cd "$d" && PYTHONPATH=. timeout 900 pytest -q -p no:cacheprovider tests 2>&1 | tail -3 | counts) || echo "0 0")
  echo -e "$sid\t$n\t${hid// /$'\t'}\t${own// /$'\t'}" >> $out
done
column -t $out
