# Model cards: the two final candidates on one RTX 3090

This file summarizes what we changed and fixed for each final model, and what that bought. Section pointers (E0, E10, …) go to `EXPERIMENTS.md`; step numbers go to `IMPLEMENTATION_LOG.md`.

- **Qwen3.8-27B** is the shipped system (`bundle/`).
- **Inkling-2-Mini** is the challenger. It serves through the same gateway and is not shipped.
- On AIME the paper presents the two as a tie with trade-offs (E10 I5; `paper/OUTLINE.md` §5.4).

Rig: RTX 3090 24 GB (shared with the desktop, 0.4–2.4 GB taken), Ryzen 9 5950X, 32 GB DDR4.

**Shared serving stack (both cards):**
- llama.cpp branch build `549697e69` (b12819 + #32626 + PR #31802 + our patches; `MATRIX_PROTOCOL.md` §6).
- `bundle/gateway.py`.
- Flash attention, CUDA graphs, KV q8_0/q8_0. Quantized K/V are Hadamard-rotated automatically by mainline (PR #21038).

---

## Card 1: Qwen3.8-27B (shipped)

| | |
|---|---|
| Base model | Qwen/Qwen3.8-27B, Apache-2.0. Dense hybrid: 48 Gated DeltaNet + 16 gated-attention layers (3:1), GQA 24 q / 4 kv heads × 256, partial RoPE 64/256, one MTP layer. 262K native context |
| Weights shipped | `q38-Q5KM-headQ8.gguf`, 20.18 GB: Unsloth UD-Q5_K_M with only the output head raised from Q6_K to Q8_0 (BF16: 55.6 GB, −64 %). Fallback when VRAM is taken: UD-Q4_K_XL, 17.66 GB |
| Fidelity (KLD@32K vs Q8_0) | main 0.00188, fallback 0.0038; same top token ≈ 98.3 % |
| Profiles (`bundle/profiles.json`) | fidelity 106K (fallback 131K) · deep 262K (KV q5_0/q4_0, MTP n-max 2) · vote 3 attempts in one 120K pool (`-kvu`) · vision 64K + mmproj F16 + MTP |
| Decoding | MTP self-speculation, n-max 5, probabilistic (lossless) drafts, draft KV q8_0 |
| Sampling | model card: temperature 1.0, top-p 0.95, top-k 20, min-p 0; effort `xhigh` |
| Gateway | thinking budget 30,720 with budget forcing at the cap; answer cap 8,192; client stop strings act on the answer only; empty answers closed and completed; vote as opt-in model `qwen38-vote` |

### What we changed (adopted)

| Change | Evidence | Effect |
|---|---|---|
| UD-Q5_K_M instead of the plan's own mix or UD-Q4_K_XL | E0 | KLD 0.00209 vs 0.00383 (Q4_K_XL), +2.2 GB. Per-layer mixing beats our per-family mix B (0.00280 at the same size) |
| Output head Q6_K → Q8_0 (`experiments/splice_tensor.py`) | E0 sensitivity, E9 knapsack | KLD −8.6 % for +308 MB. The head is the most sensitive family per GiB (4.6× FFN up+gate) |
| KV q8_0/q8_0 instead of the plan's q8_0/q4_0 | E3b, V | KLD = f16 (0.00206 vs 0.00209). 4-bit V costs +34 % KLD. 34 instead of 64 KiB/token |
| MTP n-max 5 instead of the published 2 | E3a | 2.32× vs no MTP, +21 % over n-max 2 |
| Upstream PR #31802 (fused quantized-KV dequant in FA) + #32626 | E7 | −374 MiB VRAM, +16 % decode at 59K depth, bit-identical greedy output |
| CUDA graphs on (possible at 106K thanks to the saved VRAM) and probabilistic drafts | E7, E8, E15 | Decode 97.4 tok/s mean with the v2 weights (95.6 at 59K depth), vs C0 community default 80.2 (+21 %). The shipped v3 weights (Q8_0 head) decode at 92.3 tok/s (+15 %, E15) |
| Draft KV q8_0 (`-ctkd/-ctvd`) | E7 S0a | −192 MiB more (−566 MiB together with the PR) |
| MTP kept for vision (the build plan assumed it was incompatible) | V9, V9b | 1.6–3.0× decode with an image loaded, peak 23,391 MiB |
| Thinking budget 16,384 → 30,720 + answer cap 8,192 (38,912 total, the Qwen3 card's maximum for competition tasks) | E9 | Bounds the worst case. About half of the 20 hardest AIME problems still reach the cap, most of them answered correctly (E12) |

### Fixes (bugs found and fixed)

| Fix | Where | Evidence | Effect |
|---|---|---|---|
| Client stop strings act on the answer only (lm-eval's "Question:" was matched inside the reasoning) | gateway | E9, E13 | AIME single 32/60 → 56/60 (24 attempts affected, exact, p = 1.2·10⁻⁷) |
| Close the thinking block when an attempt ends with no answer text (`close_thinking`) | gateway | E9 | Safety net. It fired 0 times once the stop fix was in |
| Budget forcing: at the cap, inject "state the final answer now" before `</think>` (P3) | gateway | E9 | No mid-thought cut |
| Vote counts only explicit answers (P1); early stop once two agree (P4); reconciliation request | gateway | E9 | Before the fix the vote lost 4 problems where a finished attempt held the right answer. Rescored E4: vote 57/60 vs single 51/60 (p = 0.031) |
| Slot order in batched decoding (P2) | llama-server patch `patch_p2_slot_order.patch` | E9 T1/T1c | Vote attempts stay in one forward pass |
| One shared vote pool (`-kvu`) and per-attempt length caps | profiles + gateway | E9 | A full pool would fail every running attempt (E9) |
| Answer cap for requests without tools (lm-eval sends 32,768) | gateway | E9 | Vote attempts fit their slots |
| Model-card sampling enforced (client temperature dropped) | gateway | log step 48 | Harnesses send temperature 0: greedy thinking, identical vote attempts |

### Tried and rejected

| Lever | Evidence | Why not |
|---|---|---|
| Our own mixed precision A/B; mainline `--target-size` | E0 | Dominated by Unsloth's per-layer mix. Auto-allocation needs +8 % size |
| Low-rank error compensation | E2 | +830 MiB for ≤ −1.4 % KLD (noise) |
| q4_0 V cache; q4_0 scale search + refit (P5) | E3b, E9 T4 | +34 % KLD. The refit changes nothing within noise. The patch stays in the build and acts only in the deep profile, the one profile with q4_0 V |
| Vote as the default | E4d | 59 vs 56/60, p = 0.25, at 2.5× the time → opt-in only |
| NoWait (logit ban on 129 reflection tokens) | E12 | −11 % time, 18 vs 17/20 (n.s.) → opt-in `GW_LOGIT_BIAS`, paper finding only |

### Measured results

| | |
|---|---|
| AIME 2024+2025 (60), single | 56/60, 191 s and 15.7K tokens per problem, 82.2 tok/s effective (E4d_fix) |
| AIME vote ×3 | 59/60, 483 s per problem |
| Off-format answers | 0 of 120 |
| Decode | 92.3 tok/s mean short prompts, shipped v3 weights (E15); v2 weights: 97.4, 95.6 at 59K (E8) |
| VRAM | real-load peaks of the shipped v3 weights: fidelity 23,907 MiB (80K prompt), vote 3 × 40K 23,869 MiB (E9); 23,926–23,993 MiB in E15. v2 weights: 23,412 MiB (E8) |
| Not measured | coding at scale (optional run, `MATRIX_PROTOCOL.md` §0), BF16 task baseline (does not fit) |

---

## Card 2: Inkling-2-Mini (challenger, not shipped)

| | |
|---|---|
| Base model | thinkingmachines/Inkling-2-Mini. Looped MoE: 24 physical layers, layers 6–17 run 3× (48 layer visits); 128 experts, 8 active; 3.4B distinct / 5.4B effective active parameters. Sliding window 1,024 on 5 of 6 layers, no RoPE (learned relative logits, sinks). Trained natively in NVFP4 |
| Weights | Unsloth `Inkling-2-Mini-UD-Q4_K_XL.gguf`, 17.63 GB. The experts are the released NVFP4 weights, so they could not be requantized (E11); non-expert tensors are Q8_0 |
| Recommended profiles (`experiments/profiles-inkling-i5.json`) | fidelity 131K, **no drafter** · vote 3 separate 40K slots, **no `-kvu`** · vision 131K + mmproj F16. 262K fits without the drafter. `bundle/profiles-inkling.json` stays as measured in I1–I4, with drafter and `-kvu` |
| Sampling | from GGUF/card: temperature 1.0, top-p 1.0, top-k 0; effort `high` (template default) |
| Gateway | the same as Qwen: budget 30,720 + 8,192, stop rule, `close_thinking` (with the Inkling fix below), vote opt-in |

### What we changed (adopted)

| Change | Evidence | Effect |
|---|---|---|
| DSpark drafter removed | E10 I1 | Decode 33.6 (probabilistic) / 51.6 (greedy) → 66.8 tok/s at 20K, although 61 % of drafts were accepted. Verifying draft tokens reads more experts (MoE effect) |
| Vote in separate slots instead of `-kvu` | E10 I1d | The sliding-window cache overflowed in the shared pool and killed whole votes. Separate slots: no overflow in I5 |
| KV q8_0/q8_0, flash attention, CUDA graphs (Qwen's recipe) | E10 I1 | 20,508 MiB at 131K (20K prompt) |
| 262K context without the drafter | E11 | 155K-token prompt: 750 tok/s prefill, 49.5 tok/s decode, peak 23,656 MiB (Qwen's limit: 106K) |

### Fixes

| Fix | Where | Evidence | Effect |
|---|---|---|---|
| `close_thinking` for Inkling's block format: the server renders the continuation (`continue_final_message`) instead of appending `</think>`; it also triggers on `length` with empty content | gateway | E10 review finding B | Without it, a budget-capped attempt could end empty or re-open thinking and run out of tokens. It fired once in 60 I5 attempts |
| Stop strings on the answer only (shared fix) | gateway | E13 | 2–3 of 60 Inkling attempts affected (Qwen: 24) |
| `-kvu` vote failure diagnosed ("failed to prepare attention swa ubatches" → "Context size has been exceeded") | profile | E10 I1d | See "vote in separate slots" |

### Tried and rejected

| Lever | Evidence | Why not |
|---|---|---|
| DSpark drafter (n-max 2/3, probabilistic or greedy) | E10 I1 | Slower than without it on the 3090 |
| Expert top-k 8 → 6 / 4 | E11 | +5 % / +10 % decode for mean KLD 0.023 / 0.097. Decode is bound by the 48 layer visits, not by expert bytes |
| Vote with 6 attempts | E11 | 6 attempts take ~1.6× the time of 3, so the I6 condition was not met |
| Vote ×3 | E10 I5 | 56 vs 57/60 single at 1.98× the time |
| Requantizing the experts; UD-Q4_K_M | E10 step 85, E11 | Native NVFP4 (nothing to gain); Q4_K_M only frees context we do not need |

### Measured results

| | |
|---|---|
| AIME 2024+2025 (60), single | 57/60 (strict lm-eval 55), 138 s and 9.4K tokens per problem, 68.0 tok/s effective (I5) |
| Second single run, with drafter | 59/60 (strict 56), 219 s (I2) |
| AIME vote ×3 | 56/60 (strict 53), 272 s per problem |
| Off-format answers | 2–3 of 60 per run (`\boxed{m+n=371}`, `**Answer: 73**`) |
| Decode | 66.8 tok/s at 20K, 56.4 at 92K (I1) |
| Other engine (E14, not adopted) | Maya v1.1.84 with the same file: 125–129 tok/s plain (llama.cpp 73–76), 218 tok/s with DSpark on code (greedy); KLD against llama.cpp with f16 KV 0.0017 (FP16 KV) / 0.0027 (FP8 KV) |
| Vision | synthetic test answered correctly, peak 22,097 MiB (I4) |
| Not measured | coding and agentic tasks (optional run, `MATRIX_PROTOCOL.md` §0) |
