#!/usr/bin/env bash
# Stops the branch build at 05:45 if it is still running, so E4's wall-clock reference (≈06:00–08:00) is not
# disturbed (agreement with the GPU session, 2026-11-29). The build is incremental: rerun it later to continue.
until [ "$(date +%H%M)" -ge 0545 ] && [ "$(date +%H%M)" -lt 1200 ]; do
  pgrep -f 'cmake --build build -j [4]' >/dev/null || { echo "build finished before 05:45"; exit 0; }
  sleep 60
done
if pgrep -f 'cmake --build build -j [4]' >/dev/null; then
  pkill -f 'cmake --build build -j [4]'; pkill -f 'llama[.]cpp-branch/build'; sleep 3; pkill -f 'llama[.]cpp-branch/ggml'
  echo "build stopped at $(date +%H:%M); rerun the build command to continue"
fi
