#!/usr/bin/env bash
# Every check that runs without a GPU, model weights or network:
#   1. gateway self-check against a fake llama-server (bundle/test_gateway.py)
#   2. stop_proxy self-test
#   3. unit tests of the AIME analysis helpers
#   4. allocate.py self-check and a 20 GB allocation from the committed sweep
#   5. the AIME analyses recomputed from the committed logs; the five summary files must match
#      experiments/results byte for byte (needs Python >= 3.12: 3.12 changed float sum())
# Everything runs on a temporary copy, so the checkout is left untouched.
# Usage: tools/check_offline.sh        exit 0 = all checks passed
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
W=$(mktemp -d)
trap 'rm -rf "$W"' EXIT
export PYTHONDONTWRITEBYTECODE=1
cp -a "$ROOT/bundle" "$ROOT/experiments" "$ROOT/quant" "$W/"

py_at_least() {  # interpreter major minor -> exit 0 if the interpreter exists and is at least that version
  command -v "$1" > /dev/null 2>&1 && "$1" -c "import sys; sys.exit(sys.version_info < ($2, $3))"
}
PY=python3
py_at_least "$PY" 3 9 || { echo "python3 >= 3.9 is required" >&2; exit 1; }
PY312=""
for p in python3 python3.14 python3.13 python3.12; do
  if py_at_least "$p" 3 12; then PY312=$p; break; fi
done

step() { echo; echo "== $*"; }
step "1/5 gateway self-check ($($PY -V))"
# the fake server logs every request on stderr: keep it out of the output, but show it if the check fails
(cd "$W/bundle" && $PY test_gateway.py 2> "$W/gateway.err") || { tail -n 30 "$W/gateway.err" >&2; exit 1; }
step "2/5 stop_proxy self-test"
(cd "$W/bundle" && $PY stop_proxy.py --self-test)
step "3/5 analysis helper tests"
(cd "$W/experiments" && $PY test_aime_common.py)
step "4/5 quant/allocate.py 20.0"
(cd "$W/quant" && $PY allocate.py 20.0)

step "5/5 AIME summaries recomputed from the logs"
skipped=""
if [ -z "$PY312" ]; then
  skipped=" (step 5 skipped)"
  echo "skipped: needs Python >= 3.12 (found only $($PY -V)); older versions differ in the last float digits"
else
  summaries="E4_summary.json E4d_summary.json INK_summary.json INK5_summary.json E12_summary.json"
  (
    cd "$W/experiments"
    for f in $summaries; do rm -f "results/$f"; done  # a summary that is not rewritten must fail the comparison
    $PY312 analyze_e4.py > /dev/null
    $PY312 analyze_e4d.py > /dev/null
    $PY312 analyze_ink.py > /dev/null
    $PY312 analyze_ink.py INK5 > /dev/null
    $PY312 e12.py analyze > /dev/null
  )
  for f in $summaries; do
    cmp "$ROOT/experiments/results/$f" "$W/experiments/results/$f"
    echo "identical: experiments/results/$f ($($PY312 -V))"
  done
fi
echo
echo "ALL OFFLINE CHECKS PASSED$skipped"
