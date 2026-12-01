# llama.cpp patches

The server binary in `bundle/bin/llama-server` is llama.cpp `b12819` (commit `00201974578d4429047853e4ff5ad0e9e14b4cf2`) with five patches. Apply them in this order:

| # | File | Source | What it does |
|---|---|---|---|
| 1 | `0001-perplexity-stream-KLD-per-batch-….patch` | ours | `llama-perplexity` scores KLD per batch, so 32K-token KLD with a 248K vocabulary fits in 32 GB RAM (`quant/PATCH_perplexity_streaming.md`). Measurement only |
| 2 | `0002-CUDA-consistent-ncols2-selection-for-mma-FA-32626.patch` | upstream [PR #32626](https://github.com/ggml-org/llama.cpp/pull/32626) (Johannes Gäßler), cherry-picked | Consistent `ncols2` selection in the MMA flash-attention kernels; patch 3 needs it |
| 3 | `0003-cherry-pick-PR-31802-fused-quantized-KV-dequant-in-C.patch` | upstream [PR #31802](https://github.com/ggml-org/llama.cpp/pull/31802) (Javier Argomedo), squashed at `752d4061a`, unmerged at the time of use | Dequantizes q8_0/q4_0 KV inside the CUDA FA MMA kernels instead of copying the cache to f16: −374 MiB VRAM, +16 % decode at 59K depth, bit-identical output on sm_86 (EXPERIMENTS.md E7) |
| 4 | `../experiments/patch_p2_slot_order.patch` | ours | llama-server adds batched tokens in slot order, so the three vote attempts stay in one forward pass (EXPERIMENTS.md E9, P2) |
| 5 | `../experiments/patch_p5_q4_0_lsq_scale.patch` | ours | Scale search and least-squares refit for the q4_0 KV quantizer. No measurable effect (E9, T4); it acts only in the deep profile |

```bash
# from the repository root; bundle/bin/llama-server points to llama.cpp-branch/build-v3
git clone https://github.com/ggml-org/llama.cpp llama.cpp-branch && cd llama.cpp-branch
git checkout 00201974578d4429047853e4ff5ad0e9e14b4cf2
git am ../llama.cpp-patches/000*.patch
git apply ../experiments/patch_p2_slot_order.patch ../experiments/patch_p5_q4_0_lsq_scale.patch
cmake -B build-v3 -DGGML_CUDA=ON -DGGML_CUDA_FA=ON -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA_FA_QUANTS="q4_0-q4_0,q8_0-q8_0,f16-f16,bf16-bf16,q8_0-q4_0,q5_0-q4_0,q8_0-q5_0,q5_0-q5_0"
cmake --build build-v3 -j --target llama-server llama-perplexity
```

Patches 1–3 reproduce the tree of our build branch exactly (checked 2026-12-01). All five apply cleanly on `b12819`. Build flags and file hashes are listed in `MATRIX_PROTOCOL.md` §6–7.
