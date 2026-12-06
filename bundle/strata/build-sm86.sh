#!/usr/bin/env bash
# local build for the Qwen4 A/B (eml-seminar-qwen4 QWEN4.md): engine only, sm_86, CUDA 13.4 toolkit
set -euo pipefail
cd "$(dirname "$0")"
export PATH=/usr/local/cuda-13.4/bin:$PATH
cmake -S engine -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DSTRATA_GEOMETRY=q4_lite -DSTRATA_WINDOW_MAX_T=64
nice -n 19 cmake --build build --target strata -j 8
echo BUILD_DONE
