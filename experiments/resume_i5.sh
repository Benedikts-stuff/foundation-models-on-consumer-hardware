#!/usr/bin/env bash
# Queue reorder (team 2026-11-30 ~18:00, "zieh die kurzen vor"): the I5 vote was paused so E11, V9, E12 and E13 run
# first. This waits for all of them, then resumes I5; run_inkling_i5.sh skips the finished singles and the lm-eval
# cache restores the finished votes. The file name must not match any runner's wait pattern (they wait on
# run_inkling_i5.sh, which would deadlock them).
set -uo pipefail
cd "$(dirname "$0")"
while pgrep -f 'run_inkling_e11\.sh|run_mtp_vision\.sh|run_e12_nowait\.sh|run_e13_stoprepro\.sh|run_v9b_vision_mtp_fit\.sh|run_inkling\.sh|bin/llama-server|bin/llama-perplexity|lm_eval' >/dev/null; do sleep 60; done
exec ./run_inkling_i5.sh
