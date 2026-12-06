# llama.cpp build for Qwen4-35B-A3B (`bundle/start.sh qwen4`)

Qwen4 needs llama.cpp master from 2026-12-03 or newer (PR #33626). Until PR #33682 (sparse flash-attention
decode for a q8_0 K/V cache) is merged, apply the patch here: it is the PR's diff against its merge base, two CUDA
files. Measured on the RTX 3090 with UD-IQ4_XS and q8_0 KV: 73.6 → 101.2 tok/s at 80K depth, 61.9 → 96.5 at 128K,
f16 KV unchanged (`model-dev/profile/RESULTS.md` §9, not in the repository).

```bash
cd ~/eml-seminar
git clone https://github.com/ggml-org/llama.cpp llama.cpp-qwen4
cd llama.cpp-qwen4
git checkout a274a3948                       # master of 2026-12-04
git apply ../llama.cpp-patches/qwen4/0001-pr33682-sparse-fa-decode-q8_0-kv.patch
cmake -G Ninja -B build -DGGML_CUDA=ON -DGGML_CUDA_FA=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 -DLLAMA_CURL=ON
cmake --build build -j --target llama-server
```

Second build with the 2026-12-06 patches (`model-dev/qwen4-eval/QWEN4_BLUEPRINT_REVIEW.md`, local), kept apart in `build-p1/` so `build/` stays the
measured fallback (the local checkout has them as commits on branch `qwen4-p1`):

| Patch | Upstream | State on 2026-12-06 | Expected effect (others' numbers) |
|---|---|---|---|
| 0002 | PR #33702, merged 2026-12-05 | 5 lines in `src/models/qwen4exp.cpp` | MTP prefill penalty 9.5 % -> 7.3 % (DGX Spark) |
| 0003 | PR #33707, open | 30 lines in `ggml-cuda/{dsv4-hc.cu,dsv4-hc.cuh,fusion.cu}` | -160 kernel launches per token, +2-3 % decode (MI308X, Vulkan R9700), KL 0 |
| 0004 | PR #33695, open, still being reworked | DFlash2 capture at `attn_mix` + converter fix (14 files) | DFlash2 acceptance at long context |

```bash
cd ~/eml-seminar/llama.cpp-qwen4
git apply ../llama.cpp-patches/qwen4/0002-pr33702-mtp-eh-proj-one-matmul.patch \
          ../llama.cpp-patches/qwen4/0003-pr33707-fuse-hc-post.patch \
          ../llama.cpp-patches/qwen4/0004-pr33695-dflash2-capture-converter.patch
./build-p1.sh                                # same cmake flags, targets llama-server and llama-bench, into build-p1/
```

`bundle/bin/llama-server-qwen4` points at `llama.cpp-qwen4/build-p1/bin/llama-server` (`build/bin/llama-server` remains as the pre-Package-1 fallback; see `bundle/QWEN4.md`). The checkout directory is gitignored like the other checkouts.
A build against CUDA 13.4 on sm_86 works here; issue #33687 (mmq.cu "invalid argument" with CUDA 13.1 from b12974) did not show.

Known issues of the day-0 support (2026-12-04): `--spec-draft-n-max 2` or higher with `draft-mtp` crashes with a CUDA
illegal memory access (llama.cpp issue #33673); `start.sh qwen4` therefore uses depth 1.
