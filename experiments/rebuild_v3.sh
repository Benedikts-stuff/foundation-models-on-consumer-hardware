#!/usr/bin/env bash
# Incremental rebuild of build-v3 after the running build, so every object has the P5 kernel (edited mid-build).
cd "$(dirname "$0")/../llama.cpp-branch"
while pgrep -f 'cmake --build build-v3' >/dev/null; do sleep 30; done
export PATH=/usr/local/cuda/bin:$PATH
nice -n 19 cmake --build build-v3 -j 6 --target llama-server llama-perplexity > ../experiments/logs/build_v3_rebuild.log 2>&1
echo "REBUILD EXIT $?"; tail -1 ../experiments/logs/build_v3_rebuild.log
