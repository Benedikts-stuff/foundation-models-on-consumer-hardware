#!/usr/bin/env bash
# Build llama-server + llama-bench with the patches of llama.cpp-patches/qwen4/ (0001-0004) into build-p1 (the old build/ stays as fallback).
set -euo pipefail
cd "$(dirname "$0")"
export PATH=/usr/local/cuda-13.4/bin:$PATH
cmake -G Ninja -B build-p1 -DGGML_CUDA=ON -DGGML_CUDA_FA=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 -DLLAMA_CURL=ON
nice -n 19 cmake --build build-p1 -j 8 --target llama-server llama-bench
echo BUILD_DONE
