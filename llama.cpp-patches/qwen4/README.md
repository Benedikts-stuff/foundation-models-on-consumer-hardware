# llama.cpp build for Qwen4-35B-A3B (`bundle/start.sh qwen4`)

Qwen4 needs llama.cpp master from 2026-12-03 or newer (PR #33626). Until PR #33682 (sparse flash-attention
decode for a q8_0 K/V cache) is merged, apply the patch here: it is the PR's diff against its merge base, two CUDA
files. Measured on the RTX 3090 with UD-IQ4_XS and q8_0 KV: 73.6 → 101.2 tok/s at 80K depth, 61.9 → 96.5 at 128K,
f16 KV unchanged (`model-dev/profile/RESULTS.md` §9, not in the repository).

```bash
cd ~/eml-seminar
git clone https://github.com/ggml-org/llama.cpp llama.cpp-qwen4
cd llama.cpp-qwen4
git checkout a274a3948                       # master of 2026-12-04; any newer master works, then skip the patch once #33682 is in
git apply ../llama.cpp-patches/qwen4/0001-pr33682-sparse-fa-decode-q8_0-kv.patch
cmake -G Ninja -B build -DGGML_CUDA=ON -DGGML_CUDA_FA=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 -DLLAMA_CURL=ON
cmake --build build -j --target llama-server
```

`bundle/bin/llama-server-qwen4` points at `llama.cpp-qwen4/build/bin/llama-server`. The directory is gitignored like
the other checkouts.

Known issues of the day-0 support (2026-12-04): `--spec-draft-n-max 2` or higher with `draft-mtp` crashes with a CUDA
illegal memory access (llama.cpp issue #33673); `start.sh qwen4` therefore uses depth 1.
