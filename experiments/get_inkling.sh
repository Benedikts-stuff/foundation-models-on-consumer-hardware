#!/usr/bin/env bash
# P6 challenger (team OK 2026-11-29): Inkling-2-Mini UD-Q4_K_XL (17.63 GB) + its DSpark drafter Q8_0 (0.50 GB) from
# unsloth/Inkling-2-Mini-GGUF (Apache-2.0) to the 2nd SSD. No GPU; `hf download` resumes after an interruption.
set -euo pipefail
D=/mnt/ml_data/inkling; mkdir -p $D
"$(dirname "$0")/../evalenv/bin/hf" download unsloth/Inkling-2-Mini-GGUF \
  Inkling-2-Mini-UD-Q4_K_XL.gguf dspark-Inkling-2-Mini-Q8_0.gguf --local-dir $D
ls -l $D/*.gguf
echo "INKLING DOWNLOAD DONE"
