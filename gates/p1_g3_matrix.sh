#!/usr/bin/env bash
# G3 repeats per server configuration (QWEN4.md "Package 1"): which lever moved 27/30 (2026-12-05) to 29/30?
# Each stage restarts start.sh qwen4 in its own systemd scope with the given knobs, runs gates/run_g3_qwen4.sh into
# gates/g3_qwen4/<model>-<run>/, and keeps the server log for decode speed and MTP acceptance. Then long-context probes.
set -uo pipefail
R=$(cd "$(dirname "$0")/.." && pwd); OLD=../llama.cpp-qwen4/build/bin/llama-server; NEW=../llama.cpp-qwen4/build-p1/bin/llama-server
export G3_TIMEOUT=45m
log() { echo "[$(date +%T)] $*"; }
stop_server() { systemctl --user stop 'p1-*.scope' 2>/dev/null; for i in $(seq 1 30); do pgrep -f 'bin/llama-server -m' >/dev/null || return 0; sleep 2; done; log "server did not stop"; }
start_server() {  # start_server <stage> VAR=value ...
  local stage=$1; shift; stop_server
  busy=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader | grep -v claude-desktop || true)
  [ -z "$busy" ] || { log "GPU busy ($busy), stop"; exit 1; }
  systemctl --user list-units 'mimo-*' --no-legend | grep -q running && { log "mimo unit running, stop"; exit 1; }
  "$R/../eml-seminar/model-dev/mimo-coder/space/cooling.sh" 100 | tail -1 | grep -q '6/6' || { log "cooling not at 100 %, stop"; exit 1; }
  (cd "$R/bundle" && systemd-run --user --scope --unit "p1-$stage" -p OOMPolicy=continue env "$@" ./start.sh qwen4 > "logs/qwen4-night-$stage.log" 2>&1 &)
  for i in $(seq 1 300); do curl -s localhost:8080/health 2>/dev/null | grep -q '"ok"' && { log "server $stage up: $(grep -m1 Weights "$R/bundle/logs/qwen4-night-$stage.log")"; return 0; }; sleep 2; done
  log "server $stage did not start"; grep -m3 -i -E 'error|failed|out of memory' "$R/bundle/logs/qwen4-night-$stage.log"; return 1
}
g3() { log "G3 $1 run $2 ${3:-all}"; G3_MODEL=$1 G3_RUN=$2 "$R/gates/run_g3_qwen4.sh" ${3:-} 2>&1 | grep -P '^problem_\d\w*\t' ; }
longctx() { log "longctx $1"; python3 "$R/gates/longctx_probe.py" "$2" "$R/gates/p1_out/longctx_$1" 2>&1 | tail -6; }

stage=${1:-all}
if [ "$stage" = all ] || [ "$stage" = new ]; then        # new default: build-p1, no offload, Q8_0 engram, Qwen sampling
  start_server new QWEN4_BIN=$NEW QWEN4_NCMOE=0 && { g3 qwen4 2; g3 qwen4 3; g3 qwen4-low 2 problem_1_bugfix; g3 qwen4-low 3; }
fi
if [ "$stage" = all ] || [ "$stage" = iq4nl ]; then      # engram isolated: as new, bundled IQ4_NL table
  start_server iq4nl QWEN4_BIN=$NEW QWEN4_NCMOE=0 QWEN4_ENGRAM=iq4_nl && { g3 qwen4 iq4nl-1; g3 qwen4 iq4nl-2; g3 qwen4 iq4nl-3; }
fi
if [ "$stage" = all ] || [ "$stage" = defsamp ]; then    # sampling isolated: as new, llama.cpp default sampling
  start_server defsamp QWEN4_BIN=$NEW QWEN4_NCMOE=0 QWEN4_SAMPLING=default && { g3 qwen4 defsamp-1; g3 qwen4 defsamp-2; }
fi
if [ "$stage" = all ] || [ "$stage" = old ]; then        # the 2026-12-05 setup, exactly
  start_server old QWEN4_BIN=$OLD QWEN4_NCMOE=3 QWEN4_CACHE_MIB=1500 QWEN4_LOAD_MODE=auto QWEN4_ENGRAM=iq4_nl QWEN4_SAMPLING=default && { g3 qwen4 old-1; g3 qwen4 old-2; }
fi
if [ "$stage" = all ] || [ "$stage" = longctx ]; then    # the new long-context tiers as start.sh picks them
  start_server ctx262 QWEN4_BIN=$NEW QWEN4_CTX=262144 && longctx 262144 250000
  start_server ctx524 QWEN4_BIN=$NEW QWEN4_CTX=524288 && longctx 524288 500000
fi
stop_server; log "MATRIX_DONE"
