# Stage 0: measurements before new branch code

Source: `reports/Neue Methoden für llama.cpp Branch.md`, branch plan stage 0. Prepared on 2026-11-29 without using the GPU; run by the GPU session after E4.

**Branch:** git worktree `~/eml-seminar/llama.cpp-branch`, branch `qwen38-stage1`, build in `llama.cpp-branch/build`.
- `82b29bde3` perplexity: stream KLD per batch (our patch, `quant/perplexity-streaming.patch`)
- `718b68777` cherry-pick upstream #32626 (CUDA: consistent ncols2 selection for mma FA). #31802 needs it.
- `549697e69` cherry-pick PR #31802 (fused q8_0/q4_0 KV dequant in the CUDA FA MMA kernels), squashed from `upstream-master...pr-31802` at 752d4061a
- FA kernels built for K/V pairs q4/q4, q8/q8, f16/f16, bf16/bf16, q8/q4, q5/q4, **q8/q5, q5/q5** (the last two are new, for S0c).
- PR #27210 (adaptive MTP depth) was **not** taken. It targets the old multi-snapshot rollback, while b12819 already replays drafts in-kernel (#31669): 8 conflicting files, and its `delta-net-base.cpp` change no longer applies. It needs a redesign, not a cherry-pick. S0f measures the no-code alternative (n-max × p-min).

The pinned build (`~/eml-seminar/llama.cpp/build`, used by `bundle/`) is unchanged.

**Run:** `cd ~/eml-seminar/stage0 && ./run_stage0.sh`. It waits until E4 and every other llama process have finished, then needs the whole GPU for about 1.5–2 h. Each finished step is a line in `results.tsv`, so the script is restart-safe. `DRY=1 ./run_stage0.sh` prints all commands without the GPU.

| Step | Question | Basis | Decides | Runtime (est.) |
|---|---|---|---|---|
| S0a | Exact KV and compute buffer sizes (server `-v` log) plus idle VRAM: pinned vs branch, draft KV f16 vs q8_0 | PR #31802 (removes the f16 KV copy on sm_86); `-ctkd/-ctvd` flags in mainline | Whether the report's ~0.75 GiB estimate holds | 4 server starts, ~8 min |
| S0b | Greedy output pinned vs branch identical? | PR #31802 claims bit-identical output | Correctness of #31802 on sm_86 | ~5 min |
| S0c | KLD@32K with the branch: q8/q8 (must reproduce 0.00206), q8/q5, q5/q5 | KV quantization with Hadamard rotation (QuaRot, NeurIPS 2024; mainline PR #21038); our E3b | Cheaper KV types | 3 × ~5 min |
| S0d | Real-load fit with branch + draft KV q8_0: 106K graphs on, 131K graphs on/off | as S0a; our test_vram method (EXPERIMENTS.md E1) | Whether 131K and/or CUDA graphs become possible | 3 × ~5 min |
| S0e | Speed pinned vs branch: 4 short prompts + decode at ~60K depth | PR #31802 author: decode gains at long context | #31802's speed effect at depth | 2 × ~6 min |
| S0f | n-max {5,6,8} × p-min {0,0.5,0.75}, greedy vs probabilistic draft sampling | Adaptive draft length (AdaEDL; SpecDec++, arXiv 2405.19715); mainline `--spec-draft-p-min`, `--spec-draft-sampling` | Draft-length tuning without code | 8 × ~4 min |

Total about 1.5–2 h of GPU time, mostly server loads (about 30 s each) and the KLD runs.
