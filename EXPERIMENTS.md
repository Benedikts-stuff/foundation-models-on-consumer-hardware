# Experiments: best usable model on one RTX 3090 (publication record)

This file is written for the seminar paper: one section per experiment, each with question, paper basis, setup, results and conclusion. The chronological work log is `IMPLEMENTATION_LOG.md`.

**Mandate (team, 2026-11-28).**
- Run every optimisation that has a basis in a published paper and promises a gain, without asking first, as long as each step can be paused and resumed.
- Any base model may be used; the goal is the best model this machine can run usably.
- Document every step for the publication.

**Time box.**
- Experiments until **2026-12-06**.
- Then freeze the bundle and hand the long benchmark matrix to the external machine.
- **Scope cut (team, 2026-11-30):**
  - The paper is a seminar paper: 3 ECTS, 5–6 pages.
  - No new experiments on the rig after the I5 vote. Then the results are written up.
  - Whatever is still open goes in the paper as future work, for a possible larger follow-up.

**Rig.**
- AMD Ryzen 9 5950X, no iGPU: the desktop holds ~0.4–2.4 GB of VRAM.
- RTX 3090 24 GB, 32 GB DDR4.
- llama.cpp `b12819` (commit 0020197457…), built with `GGML_CUDA_FA_QUANTS` for mixed K/V types.

**Base model.** Qwen3.8-27B: 64 layers, 48 Gated-DeltaNet layers plus 16 full-attention layers, one MTP layer, vocabulary 248,320. Chosen in the team's notes over the feasible MoE options (reasoning and agentic-coding scores, speed on 24 GB with 32 GB RAM). Not revisited here.

## Measurement protocol (used by every fidelity number below)
- **Reference:** `Q8_0` of the BF16 weights (29.05 GB). BF16 does not fit in 24 GB + 32 GB. `Q8_0` vs BF16 KLD is 0.0009 per bartowski's published table.
- **Text:** `quant/heldout.txt`, 2 chunks of 32,768 tokens: wikitext-2 test and real C++/Python source code. It is disjoint from the calibration text.
- **Metric:** KL divergence of the next-token distribution against the reference, mean and 99th percentile, plus the share of positions with the same top token. `llama-perplexity` scores the second half of each chunk, so this is **KLD at depth 16K–32K**. Motivation: Dutta et al. (NeurIPS 2024) show that accuracy hides quantization damage, while KLD and "flips" expose it.
- **Tooling:** `llama-perplexity` with a local streaming patch, because the original needs >30 GB RAM at 32K with this vocabulary. The patched output is byte-identical to the original; see `quant/PATCH_perplexity_streaming.md`.
- **KV cache:** f16 in the reference and in all weight comparisons, unless the row says otherwise.

## Decision rule for comparing systems (team; revised 2026-11-30, applies from I5 on)
- **Floor:** at least 20 tok/s decode. Clearing it is not an argument for a system.
- **Speed is seconds per task,** measured end to end and compared paired, with a CI as in E12.
  - Until now we compared tok/s. That misleads for reasoning models, because the wait also depends on how many tokens a model thinks.
  - Example: Inkling decodes slower than Qwen (68 vs 82 tok/s effective, I5 single without drafter vs E4d_fix), but needs 138 s per AIME problem instead of 191 s, because it thinks 9.4K instead of 15.7K tokens.
- **A slower system wins only with a quality lead the benchmark resolves:** the paired 95 % CI excludes 0.
- **A faster system wins only if both hold:**
  - it is ≥ 10 % faster, and that lead is resolved;
  - it is shown to be at most 5 points worse (non-inferiority: the lower CI bound is above −5).
- **Otherwise the result is undecided, and the shipped system stays.** "Not shown to be worse" is not enough.
- **Fixed before each run:** the task set and the thresholds.
- **In the paper this is one sentence** (5–6 pages): "We compare systems by time per task. Quality differences carry paired 95 % CIs. A slower system must show a resolved quality lead, and a faster one must be shown non-inferior within 5 points."

---

## E0. Quantization: size, fidelity, and our own mixed precision
**Questions.** How much smaller can the model get, at what fidelity? And does our own sensitivity-driven allocation beat public quants?

**Basis.**
- K-quants, I-quants and the importance matrix: llama.cpp PRs #1684, #4773, #4861 (Kawrakow).
- Mixed precision by sensitivity, with attention more sensitive than FFN: Li et al. 2025 (QuantMoE-Bench).

**Procedure.**
- Importance matrix on `Q8_0`: 601 chunks × 512 tokens of template-rendered thinking traces (code in 8 languages incl. Dart, maths, tool calls).
- Sensitivity sweep: each tensor family alone at `q4_k`, the rest at `Q8_0`. Score is KLD@32K per GiB saved.
- Greedy allocation to a size budget.
- Comparison with public quants of the same model.

**Sensitivity (KLD@32K per GiB saved, family at q4_k).**

| Family | Value |
|---|---|
| output head | **0.00372** |
| full attention | 0.00244 |
| DeltaNet out | 0.00203 |
| DeltaNet gates | 0.00131 |
| FFN down | 0.00112 |
| DeltaNet qkv | 0.00108 |
| token embeddings | 0.00082 |
| FFN up+gate | 0.00080 |

**Results (KLD@32K vs Q8_0, f16 KV).**

| File | Size | Mean KLD | 99 % KLD | Same top token | Source |
|---|---|---|---|---|---|
| BF16 | 55.6 GB | – | – | – | official weights |
| Q8_0 (reference) | 29.05 GB | 0 | 0 | 100 % | built |
| **UD-Q5_K_M** | **19.87 GB** | **0.00209** | **0.0220** | **98.26 %** | Unsloth (per-layer mix) |
| B (ours, 20 GB budget) | 19.96 GB | 0.00280 | 0.0287 | 98.09 % | ours (per-family mix) |
| AUTO (`llama-quantize --target-size`) | 19.04 GB | 0.00382 | 0.0391 | 97.71 % | mainline auto-allocation |
| UD-Q4_K_XL | 17.66 GB | 0.00383 | 0.0394 | 97.84 % | Unsloth |
| A (ours, 19 GB budget) | 19.04 GB | 0.00554 | 0.0568 | 97.37 % | ours |

**Conclusions.**
1. **Size.** 4–5-bit weights cut the model by 64–68 % (55.6 → 17.7–19.9 GB). The next token keeps the reference's top choice at about 98 % of positions 16K–32K deep. Quantization itself is standard; what this adds is the measurement at depth.
   - We did **not** show equal benchmark accuracy against BF16: BF16 cannot run on this rig.
   - G3 compared quants with each other, not with BF16.
2. **Our allocation.** B is dominated by UD-Q5_K_M: 25 % higher KLD at the same size. The per-family allocation is too coarse; Unsloth mixes types per layer. Candidate A (uniform q4_k for FFN up+gate) is even worse than the smaller UD-Q4_K_XL.
3. **Mainline auto-allocation** (`--target-size`) needs +8 % size to match UD-Q4_K_XL.
4. **New finding.** The output head is the most sensitive family per GiB, 4.6× FFN up+gate.
5. **Task level (blind, paired, 3 coding tasks; `gates/g3_result.md`).** B vs UD-Q4_K_XL scored 240 : 233 rubric points and 30/30 : 29/30 hidden tests. This is not significant with 3 pairs: each pair was decided by one logic bug, and run-to-run variance is about as large as the difference between models.

## E1. Shipped configuration and feasibility (team's "usability" constraint 1)
**Question.** Which weights and settings run stably under real load next to what else holds VRAM?

**Method.** `bundle/test_vram.sh`: 20K- and 80K-token prefills, then decode, with peak card VRAM sampled every 0.5 s. A short-prompt test was not enough: it missed a CUDA-graph allocation at run time and caused a crash in a live session.

**Fit and speed measurements.**

| Weights | Context | CUDA graphs | VRAM used by others | Result | Peak card VRAM | Decode, MTP n=2, short prompts |
|---|---|---|---|---|---|---|
| UD-Q4_K_XL | 131K | on | 1.4–2.4 GB | OK | – | 85.5 / 72.9 tok/s |
| B | 131K | on | 562 MiB | **OOM** (`cudaGraphInstantiate`) | – | – |
| B | 131K | off | 566 MiB | OK | 24,072 MiB | 76.3 / 64.3 |
| B | 108K | on | 656 MiB | OK | 23,352 MiB | 80.9 / 69.0 |
| UD-Q5_K_M | 131K | off | 666 MiB | **load fails** (MTP compute buffer, −196 MiB) | – | – |
| UD-Q5_K_M | 106K | off | 591 MiB | OK | 23,281 MiB | 75.4 / 64.2 |
| UD-Q5_K_M, Vote (3 slots, 98K) | – | off | 445 MiB | OK | 22,133 MiB | 3 × 25.7 tok/s |
| UD-Q5_K_M, Vision (64K + mmproj) | – | off | 445 MiB | OK, 40K text | 22,041 MiB | – |

Linear extrapolation from these points to a free card proved unreliable (wrong by more than 300 MiB), so free-card limits need a real headless measurement (E5). The rig has no iGPU, so the desktop normally shares the card.

**Decision (2026-11-28).** Weighted by contest score, paper honesty and use by others:
- **Main weights: UD-Q5_K_M.** Best measured fidelity, 45 % lower KLD than UD-Q4_K_XL, at −11 % decode speed with graphs off.
- **Fallback: UD-Q4_K_XL**, used automatically when other processes hold more than 700 MiB (131K, graphs on).
- **Own quant B: retired from shipping.** It is dominated, and publishing a dominated quant would only add noise for users. B stays in the paper as a data point.
- The launcher (`bundle/start.sh`) measures VRAM in use and picks the configuration. Both paths are tested.
- Unsloth's GGUFs inherit the Apache-2.0 licence of the Qwen weights; attribute them in the README.

## E2. Training-free low-rank compensation of quantization error (in progress)
**Question.** Can a small low-rank correction recover part of the quantization error, giving a better point on the size/fidelity Pareto front than public quants alone? The result would be our own publishable artifact: an adapter for public quants.

**Basis.**
- LQER (Zhang et al., ICML 2024, arXiv:2402.02446).
- QERA (Zhang et al., ICLR 2025, arXiv:2410.06040): closed-form output-error minimisation, with an approximate variant that uses a diagonal scaling from mean-squared input activations.
- EoRA (Liu et al., NVIDIA, arXiv:2410.21271): the eigenspace variant, which needs the full input covariance.

**Method (QERA-approx / LQER).** For each linear weight W (out×in) of the quantized model:
- E = W_BF16 − W_q.
- s = √(mean x²) per input channel, from our imatrix (`in_sum2 / counts`).
- Randomised SVD of E·diag(s) gives U, Σ, V.
- B = U_r Σ_r and A = V_rᵀ diag(s)⁻¹, shipped as a llama.cpp LoRA adapter (`y += B(A x)`, alpha = r). llama.cpp applies LoRA to every matmul of this architecture (`build_lora_mm` in `src/models/qwen35.cpp`).
- Code: `experiments/lqer.py`. Rank-64 factors are cached per tensor, so the run is restart-safe; adapters of rank 16/32/64 are cut from the cache.

**Self-test** (`blk.3.attn_q`, Q5_K):
- Relative weight error 3.7 %.
- Relative output error 0.00580 → 0.00535 at rank 64 (−8 %).
- Only 15.6 % of the activation-weighted error energy lies in the top 64 directions: quantization error is close to full-rank.
- Expectation: modest gains. The real effect is measured as KLD@32K.

**Results** (KLD@32K vs Q8_0, f16 KV; base UD-Q4_K_XL 17.66 GB; adapters cover all 400 linear weights of the 64 main layers, without the output head and the MTP layer; `experiments/results/E2_*.json`).

| Adapter rank | none | 16 | 32 | 64 |
|---|---|---|---|---|
| Adapter size (f16) | – | 208 MiB | 415 MiB | 830 MiB |
| Mean KLD | 0.003827 ± 0.000114 | 0.003819 | 0.003774 | 0.003780 |
| 99 % KLD | 0.0394 | 0.0398 | 0.0398 | 0.0390 |
| Same top token | 97.84 % | 97.81 % | 97.81 % | 97.84 % |

Addendum: rank 64 **including the output head** (861 MiB; the head's top-64 directions hold 24 % of its weighted error energy): mean KLD 0.003737 ± 0.000123 (−2.4 %, about one standard error), 99 % KLD 0.0388, same top token 97.82 %.

**Conclusion E2 (negative result).**
- At most −1.4 % mean KLD, inside the measurement noise, for up to 830 MiB.
- The same memory spent on 8-bit KV values gives −25 % (E3b), so the adapter is Pareto-dominated on this setup.
- Mechanism, consistent with the self-test: the residual error of imatrix-weighted k-quants is close to full-rank. With the diagonal activation scaling (QERA-approx), the top 64 directions hold only 5–20 % of the weighted error energy in most tensors. Exceptions are a few attention projections with activation outliers, e.g. `blk.6.attn_qkv` at 69 % for r16.
- Not tested within the time box: the full-covariance variants (QERA-exact, EoRA). They need the input autocorrelation matrix per layer, which the imatrix does not store.
- Implementation notes:
  - llama.cpp keeps the MTP layer in a separate draft context, so an adapter must not contain `blk.64.*`.
  - gguf-py returns BF16 tensors as raw bytes.

## E3. Ablation of the methods already in the bundle (`experiments/run_ablations.sh`, results in `experiments/results/E3*.json`)
**E3a. MTP self-speculative decoding** (Gloeckle et al. 2024; team notes: +59.8 % published on a 3090 at n-max 2).
- Setup: shipped weights UD-Q5_K_M, 106K, CUDA graphs off, `reasoning_effort=low`, 1,500 generated tokens.
- Prompts: 4 types (code, prose, proof, refactor), seed 1.

| Draft tokens (n-max) | off | 1 | 2 (plan default) | 3 | 4 | **5** | 6 |
|---|---|---|---|---|---|---|---|
| Mean decode tok/s | 36.3 | 56.0 | 69.5 | 75.6 | 80.4 | **84.2** | 86.2 |
| Speed-up vs off | – | 1.54× | 1.91× | 2.08× | 2.21× | **2.32×** | 2.37× |
| Mean acceptance | – | 85 % | 77 % | 66 % | 59 % | 55 % | 50 % |
| Prose prompt (worst case) tok/s | 36.3 | 53.7 | 64.2 | 61.7 | 65.7 | 65.4 | 62.0 |

**Conclusion E3a.**
- MTP more than doubles decode speed on this rig, and the published n-max 2 leaves 21 % on the table.
- We pick **n-max 5**: 6 gains only 2 %, already hurts the prose case, and needs a larger draft batch. That matters with a full card.
- Caveat: measured on short contexts. Acceptance at depth and in thinking mode is checked again in E4 (gateway logs).

**E3b. KV-cache quantization with Hadamard rotation** (QuaRot, Ashkboos et al., NeurIPS 2024; TurboQuant, ICLR 2026; mainline rotates quantized K/V automatically, PR #21038).
- KLD@32K vs Q8_0 (f16 KV), weights UD-Q5_K_M.

| K / V | f16 / f16 | q8_0 / q8_0 | q8_0 / q4_0 (plan) | q5_0 / q4_0 | q4_0 / q4_0 |
|---|---|---|---|---|---|
| Mean KLD | 0.00209 | **0.00206** | 0.00275 | 0.00301 | 0.00390 |
| 99 % KLD | 0.0220 | 0.0213 | 0.0284 | 0.0303 | 0.0387 |
| Same top token | 98.26 % | 98.33 % | 98.04 % | 97.91 % | 97.78 % |
| KV bytes per token (16 layers) | 64 KiB | 34 KiB | 26 KiB | 22 KiB | 18 KiB |

**Conclusion E3b.**
- With rotation, 8-bit K **and** V is indistinguishable from f16 at 32K depth.
- Almost all KV error comes from **4-bit values**: KLD +34 % against q8_0/q8_0, which is a quarter of the total error budget.
- This contradicts the team's earlier note "KV compression not worth it (16 of 64 layers)". In fidelity per GiB it is the cheapest upgrade available: −25 % KLD for ~0.8 GiB at 106K, against −45 % for 2.2 GB when moving from Q4 to Q5 weights.
- Implication: give V 8 bits wherever VRAM allows, and trade context length for it where needed. Real-load validation follows in step V.

## V. Real-load validation of the configurations derived from E3 (`experiments/run_validate.sh`, `results/V.tsv`)
Method as in E1: 20K + 80K prefills, then decode, peak card VRAM. VRAM held by others at test time: 427–440 MiB.

| Case | Peak card VRAM | Result |
|---|---|---|
| Fidelity UD-Q5_K_M, KV q8/q8, MTP 5, **106K**, graphs off | 23,975 MiB | OK, 80K prefill 1,017 tok/s |
| Fidelity UD-Q5_K_M, KV q8/q8, MTP 5, **96K**, graphs off | 23,623 MiB | OK |
| Fidelity UD-Q5_K_M, KV q8/q8, MTP 5, 80K | 22,955 MiB | no OOM, but **0 tokens generated after a 74K-token prompt** (unexplained; not shipped) |
| "Deep" UD-Q5_K_M, KV q8/q4, MTP 5, 106K | 23,165 MiB | OK; no longer needed, because q8/q8 fits at 106K |
| Vote UD-Q5_K_M, KV q8/q8, 3 slots, 98K | 22,945 MiB | OK, 3 × 26.5 tok/s |
| Fallback UD-Q4_K_XL, KV q8/q4, MTP 5, 131K, graphs on | 21,952 MiB | OK |
| Fallback UD-Q4_K_XL, KV q8/q8, MTP 5, 131K, graphs on | 22,945 MiB | OK |

**Shipped configuration (2026-11-28, `bundle/profiles.json` + `bundle/start.sh`).**
- MTP n-max 5 and KV q8_0/q8_0 in every profile.
- Main UD-Q5_K_M with graphs off: 106K context if ≤300 MiB is taken by others, 96K if ≤700 MiB.
- Otherwise the fallback UD-Q4_K_XL at 131K with graphs on.

## E6. Headline comparison: same model, same card, three configurations (`experiments/run_e6.sh`)
**Question.** How much do paper-grounded configuration choices alone change speed and fidelity, compared with how the model is commonly run?

**Setup.**
- Speed: the same 4 prompts as E3a (`reasoning_effort=low`, 1,500 tokens, seed 1), mean decode tok/s.
- Fidelity: KLD@32K vs Q8_0, using each configuration's own KV types.
- VRAM held by others: ~440 MiB.

| Configuration | Weights | KV K/V | MTP n-max | CUDA graphs | Context | Decode tok/s | Mean KLD | 99 % KLD | Same top |
|---|---|---|---|---|---|---|---|---|---|
| **C0: community default** (plan's C0) | UD-Q4_K_XL 17.66 GB | q8_0 / q8_0 | 2 | on | 131K | 80.2 | 0.00387 | 0.0400 | 97.87 % |
| PLAN: build plan's Fidelity on the fallback weights | UD-Q4_K_XL | q8_0 / q4_0 | 2 | on | 131K | 85.2 | 0.00452 | 0.0450 | 97.66 % |
| **FINAL: shipped** | UD-Q5_K_M 19.87 GB | q8_0 / q8_0 | 5 | off | 106K | **89.2** | **0.00206** | **0.0213** | **98.33 %** |

Per prompt (code / prose / proof / refactor):

| Configuration | tok/s per prompt | Mean acceptance |
|---|---|---|
| C0 | 86.1 / 75.7 / 77.3 / 81.8 | 77 % |
| FINAL | 103.2 / **64.2** / 103.2 / 86.2 | 55 % |

**Conclusions E6.**
1. **FINAL Pareto-dominates C0:** +11 % mean decode speed and −47 % KLD, with the same top token at 98.3 % vs 97.9 % of positions 16K–32K deep. Same model, same GPU, no training. The gain comes from:
   - weight-quant choice (E0): per-layer Q5 mix;
   - KV-value precision with rotation (E3b);
   - MTP draft length (E3a).
2. The build plan's own configuration was faster but **less** faithful than C0, because of 4-bit values (E3b).
3. **Trade-offs to report.**
   - Prose decodes 15 % slower than C0: fewer accepted drafts on less predictable text.
   - Context is 96–106K instead of 131K.
   - FINAL needs a nearly free card; the launcher falls back to UD-Q4_K_XL otherwise.

**V8 (vision, shipped KV q8/q8, 64K + mmproj):** 20K and 40K prompts OK, peak 22,562 MiB.

**V9 (2026-11-30 18:09, `experiments/run_mtp_vision.sh`, `results/V9.tsv`; not the V9–V12 of E8):** MTP (fidelity draft settings) with the mmproj loaded, at 64K, against the same request without the mmproj. It checks the plan's assumption that MTP and the projector cannot run together in our build.

| Config | Text request: decode tok/s, draft acceptance | Image request | Peak VRAM (short prompts) |
|---|---|---|---|
| MTP + mmproj | 111.7, 245/315 = 78 % | "3, 2" correct, 98.9 tok/s, 80/120 = 67 % | 23,419 MiB |
| MTP only | 108.8, 305/420 = 73 % | – | 22,255 MiB |

- **The plan's assumption is wrong for our build.** The server log shows the MTP draft context next to the loaded multimodal model, and image and text requests both draft normally.
- Decode with MTP is about 100–110 tok/s. The shipped vision profile runs without MTP, and its decode speed was not measured in V8; by E3a, MTP off gives about 36 tok/s.
- These were short prompts only, and E1 showed that short prompts miss run-time allocations. **V9b** (`experiments/run_v9b_vision_mtp_fit.sh`, queued behind E13) runs the V8 real-load fit (20K + 40K prompts) for the vision profile as shipped and for vision + MTP. The vision profile only gets MTP if that fit holds.

**V9b (2026-11-30 ~19:56–20:05, `results/V9.tsv` rows `V9b_*`; main weights q38-Q5KM-headQ8, 64K, 463 MiB taken by the desktop):**

| Vision profile | 20K prompt: prefill / decode tok/s | 40K prompt: prefill / decode tok/s | Peak VRAM, whole card | OOM |
|---|---|---|---|---|
| as shipped (no MTP) | 1,414 / 37.1 | 1,271 / 35.9 | 22,681 MiB | none |
| + MTP (fidelity draft settings) | 1,334 / 60.8 | 1,206 / 106.7 | 23,391 MiB | none |

- The fit holds. MTP adds 710 MiB. The peak stays inside the range of the shipped fidelity and vote profiles (23,372–23,956 MiB, E8/E9) and 1,185 MiB under the card's 24,576 MiB.
- Decode is 1.6× (20K) and 3.0× (40K) faster. The gap between the two prompts is draft acceptance on different generated text, not context depth: the shipped profile decodes at the same speed at both lengths. Prefill is 5–6 % slower with the drafter loaded.
- V9 showed the image peak with short prompts (23,419 MiB) is about the same as this long-prompt peak (23,391 MiB). So in llama.cpp the encoder and the KV buffers look allocated at load, not per request. An image together with a 40K prompt was not tested.
- **Shipped change:** `bundle/profiles.json` vision profile now carries the fidelity profile's MTP args (`--spec-type draft-mtp --spec-draft-n-max 5 --spec-draft-sampling probabilistic -ctkd q8_0 -ctvd q8_0`); one line in `bundle/README.md`. The gateway self-check passes. The fallback weights (UD-Q4_K_XL, 2.5 GB smaller) were not measured; they fit by size.

**Update after E8 (shipped config v2: branch build, graphs on, probabilistic drafts).** Same 4 prompts, S1 case Q2: **97.4 tok/s** mean (110.0 / 72.7 / 108.0 / 99.1), against 80.2 for C0, i.e. **+21 %**. KLD is unchanged at 0.00206 (−47 % vs C0). The prose case is now 72.7 vs 75.7 for C0 (−4 %, was −15 %). At 59K depth: 95.6 tok/s. **The shipped v3 weights (Q8_0 head, E9) decode at 92.3 tok/s on these prompts, see E15: +15 % decode and −51 % KLD vs C0.**

## E4. Batched self-consistency (planned)
**Basis.**
- Wang et al., ICLR 2023 (arXiv:2203.11171): majority vote over sampled reasoning paths.
- Roofline argument (VLA-Perf) and SpecExec (NeurIPS 2024, in the team corpus): single-user decoding is memory-bound, so parallel attempts share each weight read.

**Implementation.**
- Gateway model `qwen38-vote`: `n_cmpl=3` (one shared prompt prefill, different seeds), majority vote, and one reconciliation request when all three disagree. Preliminary cost: 2.0× one attempt at 20K depth.
- The reconciliation request shows only the last 2,000 characters of each attempt. A bug found during E4 made this necessary: attempts that hit the thinking cap write long answers, and the full texts overflowed the 32K per-slot context.
- If reconciliation fails, the first answered attempt is kept.

**Design.**
- **Data:** AIME 2025 + AIME 2024, 60 problems with integer answers (lm-eval `aime25`, `aime24`), through the shipped gateway: xhigh, 16K thinking budget, model-card sampling, ladder held at level 1.
- **Vote runs** (`experiments/run_e4_selfconsistency.sh`, finished 2026-11-29 ~07:20): the gateway logs the 3 attempts' extracted answers per problem (`results/E4_vote.jsonl`).
- **Single-attempt run** (`experiments/run_e4b_single.sh`): queued, see the measurement caveat below.

**Results so far (`experiments/analyze_e4.py`, `results/E4_summary.json`).**

| Metric | Value |
|---|---|
| **maj@3 (scored vote answer)** | **88.3 % (53/60)**: AIME25 90.0 %, AIME24 86.7 % |
| pass@1 estimated from the 3 vote attempts | 72.2 %. **Not reliable, see caveat** |
| Attempt agreement | 3/3 on 29 problems, 2/3 on 26, all different on 5; reconciliation used 12 times |
| Mean wall-clock per vote | 8.2 min |
| Single attempt with MTP on the first 5 AIME25 problems | 364 s for 5 problems (5/5 correct) vs 1,030 s for the votes on the same problems: **cost ratio 2.8×** |

**E4b: real single attempts, paired** (`experiments/run_e4b_single.sh`, shipped Fidelity profile, MTP n-max 5; 2026-11-29 07:55–10:29).

| | AIME 2025 | AIME 2024 | All 60 |
|---|---|---|---|
| Single attempt (real) | 93.3 % | 76.7 % | **85.0 %** (51/60) |
| Vote maj@3 | 90.0 % | 86.7 % | **88.3 %** (53/60) |

- **Difference: +3.3 pp.** Paired bootstrap 95 % CI [−6.7, +13.3]. The vote gained 6 problems and lost 4; exact McNemar p = 0.75. **Not significant.**
- **Cost:** a single attempt takes 5.5 min per problem on average (18,300 s for the 55 uncached problems), a vote 8.2 min, so **1.5× wall-clock**. The 2.8× from the first 5 problems was not representative: they were easy.
- **The pass@1 estimate from vote attempts was wrong by −12.8 pp** (72.2 % vs 85.0 %).
- **Cause, measured:** 18.3 % of the 180 vote attempts end without an answer (plus 2.8 % with non-numeric text), against 8.3 % of single attempts. The longest vote produced 99,083 tokens, ~33K per attempt. Attempts were cut at the vote profile's **32K per-slot context** (98K shared by 3 slots, as in the build plan) before they could answer.
- So the vote ran handicapped and was still 3.3 pp ahead. Fix: more context per vote slot (E4c), feasible with the VRAM freed by PR #31802 (E7).

**E4c: vote with 3 × 40K slots (stopped early; team decision 2026-11-29 14:10).** It still used the old vote aggregation (P1 bugs), so its accuracy is not a result, and it was stopped after 23 problems to free the GPU for the fixed run (E4d). On the same 23 problems:

| | E4 (32K per slot) | E4c (40K per slot) |
|---|---|---|
| Attempts without a valid answer | 10/69 = 14.5 % | 12/69 = **17.4 %** |
| Wall-clock per vote | 7.6 min | 8.4 min |

- **This falsifies the E4b hypothesis that the 32K slot context caused the missing answers.** With more room the attempts do not answer more often; they derive longer.
- The cause is the hard thinking cap: at 16K tokens `</think>` is forced mid-thought, and the model keeps deriving in the answer part until the slot is full (audit P3; E4c server log).
- Fix: budget forcing with a hand-over message (s1), tested in E4d.

**Measurement caveat (found in the analysis, before E4b).**
- In 30 of 60 votes, at least one attempt has no extractable answer (empty or truncated text).
- Two explanations are possible:
  1. Genuine failures, which would hit a single attempt equally.
  2. A handicap of the vote profile: 32K context per slot vs 106K for a single attempt.
- The log keeps only the extracted answers, so it cannot tell the two apart. The pass@1 estimate from vote attempts may therefore be too low, and the +16 pp gain inflated. The shortcut "vote attempts = single attempts" from the redesign does not hold safely here.
- **Fix:** E4b measures single attempts directly in the shipped Fidelity profile on all 60 problems (~3 h). It replaces the estimate.
- Also noted: a pure majority vote cannot be right when no attempt is, yet the vote was right on 2 of 5 such problems. The reconciliation request solved them anew.

## E7. Stage 0: upstream kernel PR and draft settings, measured before adoption (`stage0/`, prepared on the CPU in parallel, then run on the GPU)
**Branch.** `llama.cpp-branch` commit 549697e69 = pinned b12819 + our perplexity patch + upstream #32626 + PR #31802 (fused q8_0/q4_0 KV dequantization inside the CUDA flash-attention MMA kernels, so no f16 copy of the KV cache). Full step list: `stage0/README.md`. Raw results: `stage0/results.tsv`. Run 2026-11-29 07:20–07:55, ~400 MiB taken by the desktop.

| Step | Pinned | Branch | Reading |
|---|---|---|---|
| S0a server VRAM, shipped main config (Q5, KV q8/q8, 106K, MTP 5), draft KV f16 | 23,514 MiB (FA compute buffer 620 MiB) | **23,140 MiB** (246 MiB) | −374 MiB from fused dequant |
| S0a, draft KV q8_0 (`-ctkd/-ctvd`) | load failed | **22,948 MiB** | −566 MiB in total |
| S0b greedy output, 2 prompts × 400 tokens | – | **bit-identical** | PR #31802 is correct on sm_86 |
| S0c KLD@32K q8/q8, q8/q5, q5/q5 | – | 0.00206 (= E3b), 0.00225, 0.00258 | q5 V +9 %, q5/q5 +25 % KLD |
| S0d real-load fit, 106K, **CUDA graphs on** | OOM (E1) | **OK**, peak 23,407 MiB | graphs become possible at 106K |
| S0d 131K, graphs on and off | – | load failed | 131K stays out of reach |
| S0e decode, 4 short prompts | 89.8 tok/s | 90.1 tok/s | equal |
| S0e decode at 59K depth | 61.9 tok/s | **71.7 tok/s (+16 %)** | the PR's gain is at long context |

**S0f, draft settings on the branch** (short mean / decode at 59K depth, tok/s):

| Draft sampling | n-max | p-min 0 | p-min 0.5 | p-min 0.75 |
|---|---|---|---|---|
| greedy | 5 | 90.0 / 63.8 | – | – |
| greedy | 6 | 89.6 / 64.4 | 88.8 / 70.7 | – |
| greedy | 8 | 81.9 / 64.0 | 91.2 / 64.7 | 82.8 / 64.5 |
| **probabilistic** | 5 | **93.5 / 89.5** | – | – |
| probabilistic | 8 | – | 87.8 / 75.3 | – |

- Probabilistic drafting is speculative sampling (Leviathan et al. 2023; Chen et al. 2023). llama.cpp accepts a drafted token with probability min(1, p/q), else samples from norm(max(0, p − q)) (`common/sampling.cpp:741`). The output distribution is unchanged (lossless).
- At temperature 1.0 it raises acceptance: prose 74.9 vs 64.9 tok/s, depth +40 %. These are single runs; Stage 1 repeats them and checks the pinned build.

## E8. Stage 1: decode configuration decided (`experiments/run_s1.sh`, `results/S1.tsv`; 2026-11-29 10:30–10:48)
Shipped main config (UD-Q5_K_M, KV q8/q8, 106K, MTP n-max 5). Same 4 short prompts as E3a/E6, plus decode at 59K depth.

| Case | Short mean tok/s | Prose | 59K depth | Peak card VRAM |
|---|---|---|---|---|
| Pinned, graphs off, greedy drafts (shipped until now) | 89.9 | 64.7 | 62.4 | 23,950 MiB |
| Pinned, graphs off, **probabilistic** drafts | 93.2 | 74.6 | 65.5 | 23,991 MiB |
| **Branch, graphs on, probabilistic, draft KV q8_0** | **97.4** | 72.7 | **95.6** | **23,412 MiB** (20K + 80K fit OK) |
| Branch, graphs off, probabilistic, draft KV q8_0 | 92.8 | 69.2 | 96.4 | 23,384 MiB |
| Branch, graphs on, n-max 4 / 6 / 8 | 93.7 / 97.2 / 90.0 | 77.5 / 76.3 / 62.1 | 89.9 / 79.9 / 82.6 | ≈23,410 MiB |

**Decision (shipped 2026-11-29).** Branch build (pinned b12819 + upstream #32626 + PR #31802 + our perplexity patch, commit 549697e69).
- Settings: CUDA graphs on, MTP n-max 5, probabilistic draft sampling, draft KV q8_0, main context 106K when ≤800 MiB is taken by others.
- Gain vs the previously shipped config: **+8 % short, +53 % at 59K depth**. The output distribution is unchanged: probabilistic drafting is lossless speculative sampling, and S0b showed bit-identical greedy output. Fidelity is unchanged too: S0c q8/q8 KLD 0.00206.
- This is the plan's documented deviation from "mainline only": an upstream PR whose gain and correctness we measured. The pinned build stays available, and the launcher only needs its binary link changed.
- Measurement noise: single runs per case. The depth numbers vary by ±10 % between neighbouring cases.

**V9–V12, real-load validation on the branch build** (graphs on, ~410 MiB taken by others):

| Profile | Peak card VRAM |
|---|---|
| Fidelity Q5, 106K | 23,413 MiB |
| **Vote Q5, 3 × 40K** (was 3 × 32K) | 23,372 MiB (31.1 tok/s per attempt, was 25.7) |
| Vision Q5, 64K | 22,336 MiB |
| Fallback Q4, 131K | 22,222 MiB |

End-to-end launcher test: main path selected, `qwen38` and `qwen38-vote` both answer correctly, profile switch works, clean shutdown.

## E9. Audit of the shipped system (audit report, 2026-11-29): each claim checked, then fixed
Claims below were verified against our own data and source before any change. Status as of 2026-11-29 ~14:30.

**P1: vote aggregation bugs (gateway)**
- **Verified on E4 data.** In all 4 problems where the vote lost to the single attempt, a finished attempt held the right answer. Examples:
  - `['', '', '294']`: two unfinished attempts ("") formed a 2-vote "majority" and triggered reconciliation.
  - `['110', '', '']`: same failure.
  - `["let'salsoconsideriff", '442+4\sqrt{21977}', '240']`: the last-line fallback produced junk "answers".
  - In all 4, reconciliation then returned empty content with HTTP 200, which overwrote the right answer.
- **Post-hoc rescoring of E4** (valid = integer, which holds for AIME only): vote 57/60 = **95.0 %** vs single 51/60 = 85.0 %; b01 = 6, b10 = 0, exact McNemar p = 0.031. With a task-agnostic validity rule, one problem depends on the tie-break: 56/60, p = 0.125.
- **Fix (`bundle/gateway.py` `extract()`/`vote()`):**
  - Only explicit answers (`\boxed{}` or an "Answer:" line) vote.
  - A single finished attempt wins without reconciliation.
  - An empty or unmarked reconciliation never overwrites a finished answer.
  - Last fallback: the finished attempt with the shortest thinking (Hassid et al. 2025, arXiv:2505.17813: shorter chains are up to 34.5 % more often correct).
  - Integer normalisation ("070" = "70").
  - The decision rule is logged per vote.
  - Self-test extended.
- A clean measurement with the fixed gateway is planned (E4d); the rescoring is only supporting evidence.

**P2: slot-order bug in llama-server (`tools/server/server-context.cpp`)**
- **Verified in code and logs.** `iterate()` visits the parent slot before its children, so a parent in slot 2 puts seq ids [2, 0, 1] into the decode batch.
- On hybrid memory without a unified KV cache, `split_equal(..., sequential=true)` (`src/llama-batch.cpp:693`) accepts only consecutive increasing ids, so every decode step needs 2 ubatches, i.e. 2 forward passes.
- Vote log histogram: per-slot decode clusters at 28–36 tok/s and a second cluster at **16–18 tok/s** (42 entries).
- **Fix:** sort `generating` by slot id before building the batch (6 lines; `generating` is used only once afterwards). Patch: `experiments/patch_p2_slot_order.patch`, build `llama.cpp-branch/build-v3`.
- Known remainder: when a middle slot finishes early, the ids are [0, 2], which still splits. `-kvu` closes it (see the follow-up review below).
- **Result T1/T1c** (`results/V3.tsv`): 4 consecutive `n_cmpl=3` requests (8K prompt, 800 tokens each, vote profile), per-attempt decode speed in tok/s:

  | build | request 1 | request 2 | request 3 | request 4 |
  |---|---|---|---|---|
  | old branch build | 33.6 / 33.6 / 33.6 | **17.1 / 17.1** / 31.1 | 33.9 / 33.9 / 33.9 | **17.0 / 17.3** / 32.4 |
  | build-v3 (P2) | 33.2 / **20.7 / 21.8** | 34.4 / 34.5 / 34.5 | 33.2 / 33.2 / 33.2 | 32.9 / 33.1 / 34.6 |
  | build-v3 + `-kvu` (shipped) | 33.8 / 34.0 / 34.0 | 32.5 / 33.5 / 33.5 | 33.1 / 33.5 / 33.9 | 34.3 / 34.3 / 37.0 |

  - The old build runs at half speed whenever the parent attempt sits in slot 1 or 2 (requests 2 and 4).
  - P2 removes that case. In request 1, slot 1 finished first; the remaining pair [0, 2] split, and those two attempts averaged ~21 tok/s.
  - With `-kvu` no attempt drops below 32.5 tok/s. Real-load fit T3c (headQ8 weights, 3 attempts, 20K prompt, 612 MiB taken by others): peak 23,956 MiB, no OOM.

**P3: thinking cap cuts mid-thought, then the model keeps deriving after `</think>`**
- Fix in the gateway: `reasoning_budget_message` ("The thinking budget is used up. Stop here and state the final answer now.") is injected before `</think>`. This is budget forcing as in s1 (Muennighoff et al., EMNLP 2025, arXiv:2501.19393).
- The C++ "wait for a sentence boundary" variant was not done: more invasive, and the message is the standard mechanism.

**P4: early-stopped vote**
- With 3 attempts, the majority is fixed once two finished attempts give the same explicit answer, so stopping then changes no outcome, only time.
- Basis: ESC, Li et al. ICLR 2024 (arXiv:2401.10480); short-m@k, Hassid et al. 2025.
- Implemented in `gateway.attempts()`: the attempts are streamed, and the connection is closed when two agree (`GW_ESC`, default on). Self-test passes. Whether llama-server then cancels the remaining child attempt is checked in the GPU tests.

**P5: q4_0 KV scale (`ggml/src/ggml-cuda/cpy-utils.cuh`)**
- **Verified:** the KV-cache q4_0 quantizer uses d = vmax/−8 with no refinement. The k-quant weight path (`make_qx_quants`) does search and refit.
- **Implemented:** scale search (41 candidates) plus least-squares refit, d = Σxc/Σc². The format is unchanged. Patch: `experiments/patch_p5_q4_0_lsq_scale.patch`.
- **Our prediction disagrees with the report.** Simulated q4_0 blocks show −3 % MSE (refit only) or −10 % MSE (search + refit). 4-bit rounding error stays ~16× that of 8-bit, so q8/q4 will not reach q8/q8 fidelity (report: KLD ≤ 0.00215).
- **Result T4: negative.** KLD@32K of UD-Q5_K_M with KV q8/q4 is 0.002788 ± 0.000107 with the refit, versus 0.00275 without it (E3), so there is no change within noise. Q8/q8 stays at 0.00206. The patch is in build-v3 but inert in the fidelity, vote and vision profiles, which use q8_0 KV. It acts only in the deep profile (`-ctk q5_0 -ctv q4_0`), where by this result it changes nothing measurable. (Corrected 2026-12-01: this sentence first said that every shipped profile uses q8_0 KV.)

**Knapsack: output head to Q8_0 in UD-Q5_K_M**
- **Verified:** Unsloth keeps `output.weight` at Q6_K. In E0 the output head is the most sensitive family per GiB.
- **Built:** `gguf/q38-Q5KM-headQ8.gguf` = UD-Q5_K_M with only `output.weight` replaced by our Q8_0 tensor (1,042.9 → 1,350.9 MB; file 20.18 GB, +308 MB; all other tensors byte-identical; `experiments/splice_tensor.py`).
- **Gate:** ship if KLD@32K improves by ≥5 % and the real-load fit holds.
- **Result (T2/T3, `experiments/results/V3.tsv`): passed.**

  | | Q6_K head (UD-Q5_K_M) | **Q8_0 head (headQ8)** |
  |---|---|---|
  | KLD@32K, KV q8/q8 | 0.00206 | **0.001882 ± 0.000038 (−8.6 %)** |
  | KLD@32K, KV f16 | 0.00209 | 0.001915 (−8.4 %) |
  | 99 % KLD (q8/q8) | 0.0213 | 0.0207 |
  | Same top token | 98.33 % | **98.53 %** |
  | Peak card VRAM, fidelity 106K graphs on / vote 3 × 40K (609 MiB taken by others) | – | 23,907 / 23,869 MiB, no OOM |

  This is the first quantization change of ours that beats the best public quant at (almost) the same size: +308 MB for −8.6 % KLD. It is consistent with the E0 sensitivity ranking.

**Follow-up review of the fixes (same audit), checked and applied:**
- **Answer cap:** lm-eval sends `max_tokens` 32768, which became 49,152 with the thinking budget, more than the 40,960-token vote slot. Requests without tools now cap the post-thinking answer at 8,192 tokens (`GW_ANSWER_CAP`); agent turns with tools keep their limit.
- **`-kvu` for the vote profile:** with one KV stream, `split_equal` is non-sequential (`src/llama-memory-hybrid.cpp:85-92`), so the pair [0, 2] left after slot 1 finishes also stays in one ubatch, the case P2 does not cover. T1c/T3c passed (table under P2); shipped.
- **ESC streaming:** the stream now requests `include_usage`; on an early stop, counted deltas stand in for the missing usage chunk.

**Shipped v3 (2026-11-29 ~14:30) and two consequences of the unified vote pool**
- **Bundle:** `bin/llama-server` → `llama.cpp-branch/build-v3`; `models/main.gguf` → `q38-Q5KM-headQ8.gguf`. `start.sh` uses main when ≤700 MiB is already taken (was 800), because headQ8 is 308 MB larger. The peaks above leave ~530–580 MiB free at 700 MiB taken.
- **End-to-end launcher test** (`experiments/run_e2e_v3.sh`):
  - `qwen38` gave the right answer in 1.3 s.
  - `qwen38-vote` switched profile and answered with a 2-of-3 majority. ESC stopped the vote early, and the third attempt was cancelled.
  - The server log shows `n_slots = 3, n_ctx_slot = 122880, kv_unified = 'true'`.
  - SIGTERM shut down cleanly with no orphan server.
- **With `-kvu` every attempt may grow to the whole 122,880-token pool;** the 40K per-slot limit is gone. This brings a new failure mode. When the shared pool is full, llama-server fails *every* running attempt, not only the longest one. The code path is `tools/server/server-context.cpp`, `n_batch == 1 && ret == 1` → "Context size has been exceeded" → `send_error` to all processing slots; an upstream TODO says only the largest sequence should be terminated.
  - **Guard (gateway `vote()`):** each attempt's `max_tokens` is clamped to pool/3 − prompt estimate (chars/3, an overestimate) − 256. A prompt too long for three attempts gets a clear HTTP 400 ("use qwen38"). Self-test extended.
- **Thinking budget 16,384 → 30,720 tokens** (gateway default, `GW_THINK_BUDGET`). Together with the 8,192-token answer cap this gives 38,912 tokens of output per attempt, the maximum output length the Qwen3 model card recommends for math and programming competitions (Qwen3-32B card, "Best Practices").
  - Three such attempts need at most 116,736 tokens plus the shared prompt, so they fit the 122,880 pool; the guard does not have to clamp them.
  - Why: the E4 vote log shows 25/60 AIME problems used more than 40K tokens over 3 attempts. E4c showed the no-answer attempts come from the thinking cap, not from the slot size.
  - The audit's 3 × 52K does not fit (156K > 120K). Single attempts in the fidelity profile could go longer, but the same budget is kept for both, so that E4d compares vote and single attempts fairly.
  - Ladder level 2+ still halves the budget (15,360). For agent tool steps the budget is only a cap; short steps are unaffected.
- E4d (`experiments/run_e4d.sh`) measures this shipped system: vote first, then single attempts, on the same 60 AIME problems.

**Finding during E4d (2026-11-29 ~21:00): attempts that end with no answer text**
- Of the first 45 E4d votes, 3 were wrong, all with no explicit answer in any attempt. In two of them (AIME 2024, answers 23 and 197), all three attempts ended normally. They stopped at 8.6K–17.6K tokens, far below the 30,720-token budget, and the server log shows "truncated = 0". Every token landed in `reasoning_content`, and `content` was empty.
- The effect is common. In the 11 votes without an early stop, where every attempt finished, **20 of 33 attempts have empty content**. The vote mostly rescues them, because one attempt still answers.
- It also explains the single-attempt losses. In E4b, 5 of the 9 wrong AIME 2024 answers were empty responses. We had attributed those "no answer" attempts to the thinking cap (E4c), but at least part of them is this effect.
- The likely mechanism comes from the chat template: the generation prompt opens `<think>\n`, so the parser puts everything into the reasoning part until it sees `</think>`. An attempt that ends its turn before closing the thinking block therefore has no answer text. Whether the model writes its answer inside the thinking block first is not yet known.
- **Logging only, no behaviour change:** from the restart at 21:00 the gateway stores every finished attempt with empty content in full (`GW_EMPTY_LOG`, for E4d `results/E4d_empty.jsonl`; vote and non-streamed single requests). A fix can then be scored on the very same attempts, paired, without resampling. Planned fix candidates, decided by the text:
  - (a) Read a `\boxed{}` answer from the end of the reasoning.
  - (b) Budget forcing in the s1 sense: close the thinking block with `</think>` and let the model write the answer.
- The E4d restart lost only the problem in progress: the lm-eval cache restored 17 of the 30 AIME 2024 votes. From now on the runner sets `GW_NO_ADAPT=1`, so a restart while more VRAM is taken (Chrome had grown to 355 MiB once the card was free) cannot silently switch E4d to the fallback weights.

**Fix (b) implemented (21:15): close the thinking block and let the model answer (`gateway.close_thinking()`)**
- **When it runs:** an attempt that finished with `stop` but has no answer text (and no tool calls). The gateway then builds the original prompt with the server's own template (`/apply-template`, the same parser as chat requests, so the same `reasoning_effort`). It appends the attempt's own reasoning plus `</think>`, and continues with `/completion` (at most 8,192 answer tokens, model-card sampling).
- **Basis:** s1 budget forcing appends the end-of-thinking delimiter to make the model answer (Muennighoff et al., EMNLP 2025).
- **Scope:** the fix covers vote attempts and non-streamed single requests; `GW_CLOSE_THINKING=0` switches it off. Every case goes to `GW_EMPTY_LOG` with the full reasoning, the fixed answer, its stop type and its length. The vote log also keeps the answers before the fix (`answers_raw`, `explicit_raw`, `fixed`). Self-test extended.
- **Rerun design (`experiments/run_e4d_fix.sh`, ids from `e4d_fix_ids.py`):**
  - The fix changes only attempts with empty content. With 3 attempts it cannot change a vote in which two explicit answers already agreed, so the 34 E4d votes with rule "majority" are reused.
  - The fixed gateway reruns only the 11 votes the fix can change (AIME 2025 docs 8, 12, 13, 28; AIME 2024 docs 1, 4, 5, 6, 13, 14, 16) and the 13 AIME 2024 votes E4d had not reached.
  - Then it runs the single attempts on all 60. For every fixed single attempt the no-fix outcome is known exactly (empty answer = wrong), so the fix effect on single attempts is paired by construction.
- Team hypothesis to check on the logged text: the model may get stuck in self-verification loops and end the turn from there. The repetition rate at the end of each logged reasoning will be measured.

**Root cause found (21:30): the harness stop string, not the model**
- The two logged empty attempts (AIME 2025, answer 62) end mid-sentence, right before the model quotes the prompt: `…Thus final answer 62. Now, need produce final response. The user provided "` and `…But user requested Answer: probably expects just answer? The prompt: "`.
- lm-eval's AIME tasks send `until: ["Question:", "</s>", "<|im_end|>", "<|eot_id|>"]` (`lm_eval/tasks/aime/aime2{4,5}.yaml`), and llama-server matches stop strings in the reasoning too. Whenever the model re-reads the prompt ("Question: …") while thinking, the attempt ends there with `finish_reason: stop` and no answer text.
- **No self-verification loop** (team hypothesis): 0 % repeated lines in the last 6,000 characters of both attempts, and the reasoning had already reached the answer.
- So every earlier AIME number (E4, E4b, E4c, E4d) was measured with this handicap, single attempts more than votes. It is a harness–model interaction that applies to any thinking model served through chat completions with lm-eval's AIME task.
- **Fix 1 (root cause, gateway):** client stop strings act on the answer only. They are no longer sent to llama-server; the gateway cuts the answer at the first one. Where a stop string first occurs in the reasoning is logged (`stop_in_reasoning`), so the no-fix outcome stays exactly computable: generation is identical up to that point, and the attempt would have ended there. Fix (b) `close_thinking()` stays as a safety net for attempts that still end inside `<think>`. Streamed answers are not cut yet (shortcut, noted in code).
- **Fix (b) alone, first try (kept as `results/E4d_fixb_*`):** on AIME 2025 doc 8, both empty attempts answered `\boxed{62}` after `</think>` (917 and 466 tokens). The vote went from a single valid attempt to 3/3 correct.
- **Both fixes (`results/E4d_fix_*`), same problem:** two attempts had "Question:" in their reasoning (at characters 59,003 and 29,853). Without fix 1 both would have ended there with no answer; now both thought on and answered 62 explicitly, the early stop fired, and fix (b) was not needed.

**E4d result (finished 2026-11-30 05:30; `experiments/analyze_e4d.py` → `results/E4d_summary.json`).** Shipped system, both fixes, same 30,720 + 8,192 budget for both modes.

| | AIME 2025 | AIME 2024 | All 60 |
|---|---|---|---|
| Single attempt (`qwen38`) | 90.0 % (27) | 96.7 % (29) | **93.3 % (56/60)** |
| Vote maj@3 (`qwen38-vote`) | 100 % (30) | 96.7 % (29) | **98.3 % (59/60)** |

- **Vote vs single: +5.0 pp**, gained 3, lost 0, exact McNemar p = 0.25, paired bootstrap 95 % CI [0, +11.7] pp. **Not significant.**
- Vote data: 36 votes reused from E4d (rule "majority", which the fixes cannot change; cross-checked against E4d's own lm-eval scores on AIME 2025), 24 rerun with both fixes.
- **Cost, paired on the same problems:** a vote takes **2.7×** the wall time of a single attempt (24 reruns: 17,112 s vs 6,389 s; the 47 E4d votes before the fix: 2.72×). A single attempt takes 191 s and 15.7K tokens on average (E4b: 5.5 min on the old build).
- **Decision rule:** +5 pp, not significant, at 2.7× the time. The single attempt stays the default; the vote stays the opt-in model name `qwen38-vote`, as shipped.
- **Fix effect on single attempts (exact, paired).** 24 of 60 attempts had "Question:" in their reasoning, and all 24 answered correctly with fix 1. Without it they would have ended inside the thinking block with no answer: **32/60 (53.3 %) instead of 56/60**, McNemar p = 1.2·10⁻⁷. The model quotes the prompt late, while checking the answer format: median at 67 % of the reasoning.
- `close_thinking()` (fix b) fired 0 times, in single attempts and votes: once stop strings no longer act on the reasoning, every attempt closed its thinking block itself.
- Votes hide most of the handicap, because one attempt usually still answers. 31 attempts in the 24 reruns had a stop string in their reasoning. The 47 E4d votes measured before the fix scored 44/47; the same 47 score 46/47 with the fixes.
- **Errors left:** one problem is wrong in both modes (AIME 2024, f(x) = ||x| − ½|, target 385, both answered 384; vote rule `single_valid`). The other 3 single errors (735 → 539, 468 → 456, 248 → 648) the vote got right.
- **Against E4b:** single 85.0 → 93.3 %, vote 88.3 → 98.3 %. This is confounded: the thinking budget (16,384 → 30,720), the build (v3), the weights (headQ8 splice) and the fixes all changed together.
- **Open: E4b does not fit the counterfactual.** If E4b had lost attempts the same way, ~15 of its single answers would be empty (15 of the 24 stop positions lie before 16K tokens, E4b's cap). E4b scored 51/60, with 5 answers without markup. The server source of the two builds differs only by the P2 slot patch (6 lines in `server-context.cpp`), so the build is an unlikely cause. The counterfactual rests on llama-server stopping at the first stop string in the reasoning, which the two logged E4d attempts show directly. Cause not resolved.
- Inkling gate (E10 I3) now has its reference: the Inkling votes run if Inkling single reaches ≥ 53/60 or needs ≤ 115 s per problem.

**P6: MoE challengers. Noted only; not run (team decision 2026-11-29: not enough storage)**
- Both models exist on Hugging Face (checked 2026-11-29):
  - **Inkling-2-Mini** (26.4B looped MoE): `ggml-org/Inkling-2-Mini-GGUF` NVFP4 17.63 GB, or `unsloth/Inkling-2-Mini-GGUF` UD-Q4_K_XL 17.63 GB (k-quant, safer on Ampere). Its own DSpark drafter is `unsloth/.../dspark-Inkling-2-Mini-Q8_0.gguf` (0.50 GB); it is needed for a fair speed comparison against our MTP setup.
  - **Qwen3.8-Flash-Next** 125B-A6B: `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF`, IQ3_XXS 47.0 + 28.8 GB (or Q2_0 37.6 + 28.8 GB). That is more than VRAM + RAM; it would run through the expert cache with mmap.
- A started Inkling download was stopped and the partial file removed.
- If revisited: the report's expert-cache fixes for Flash-Next (page eviction with madvise, prefill padding read in `llama-context.cpp`) take several days.

## E10. Inkling-2-Mini as challenger with our serving recipe (audit P6; team OK 2026-11-29 22:00; GPU runs queued after E4d)
**Motivation**
- A user report (Reddit, anecdotal, one task) says Inkling-2-Mini reaches the same conclusions as Qwen3.8-27B with less than half the tokens: no repeated "wait, actually" second-guessing.
- It is also smaller (17.6 vs 20.2 GB), has a 1M-token native context, and vision like Qwen (both through an mmproj in a separate profile). Under our decision rule (equal quality at fewer tokens or seconds is better), it could dominate on time-bounded tasks.

**Model, read from the GGUF** (`unsloth/Inkling-2-Mini-GGUF`, UD-Q4_K_XL, 17.63 GB, Apache-2.0)
- Architecture `inkling2_loop`, 24 physical layers. Core layers 6–17 run 3 times, so there are 48 layer applications, each with its own KV and conv state.
- MoE: 128 experts, 8 active, expert FFN 1,152.
- Attention: 24 query heads, 8 KV heads × 128. A sliding window of 1,024 on 5 of every 6 layers, so 8 full-attention cache slots in total.
- No RoPE. Position comes from a relative bias plus attention sinks, qk-clip and log-scaling.
- Vocabulary 201K. Sampling from the GGUF: temp 1.0, top-p 1.0, top-k 0.
- Quantization: the experts are **NVFP4** in 20 layers and Q8_0 in 4. Attention, embedding and the output head are Q8_0, so the head upgrade of our knapsack is already in Unsloth's file.
- Drafter: `dspark-Inkling-2-Mini-Q8_0.gguf` (0.50 GB). It is a 3-layer block drafter (arch `dflash` with a Markov head, block size 8) that reads target layers 5/23/41/48.

**Support in our build** (b12819 branch, checked in the source; no GPU used)
- The architectures `inkling2` and `inkling2_loop`, DSpark drafting (`--spec-type draft-dspark -md …`), and a dedicated Inkling chat parser (`common/parsers/inkling.cpp`) are all present.
  - The parser has thinking tags `<|content_thinking|>` … `<|end_message|>`, so reasoning is split off and the reasoning budget applies.
  - Effort levels are none…max; the default is 0.9 = "high".
- NVFP4 has a generic CUDA path (MMQ/MMVQ) besides the Blackwell MMA path, so it runs on Ampere. Its speed is unknown.
- The relative bias is folded into the flash-attention mask (`llama-graph.cpp`), so FA and a quantized KV cache work.
- **CPU-only probe** (GPU hidden, E4d untouched):
  - The model loads, and "What is 17*23?" gives `391` with 57 completion tokens.
  - Reasoning and answer are split correctly.
  - The chat template renders the effort line.
  - CPU speed was 6.4 tok/s, which is not representative.

**Estimate for the 3090 (to be measured in I1)**
- KV q8_0: 8 full slots × 2,176 B ≈ 17 KB per token, so 131K ≈ 2.2 GB and 262K ≈ 4.4 GB. The sliding-window slots add ~0.13 GB.
- With 16.8 GiB of weights, the 0.48 GiB drafter and ~0.6 GiB desktop, **~262K context looks feasible** (Qwen: 106K). Vision (mmproj 0.64 GB, downloaded 2026-11-30, I4) would cost some of that.
- Risk: the dense relative-bias mask grows with n_kv × ubatch × heads during prefill, so long prompts may need a smaller ubatch.

**Which of our optimizations carry over**

| Ours (Qwen3.8) | Inkling-2-Mini |
|---|---|
| KV q8_0/q8_0 + FA, PR #31802 fused dequant | yes (FA with the bias in the mask) |
| MTP self-speculation, probabilistic drafts | its own DSpark drafter (`draft-dspark`); probabilistic drafting to be checked |
| CUDA graphs, real-load fit test | yes (I1) |
| P2 slot order + `-kvu` vote | yes, memory is also hybrid (iSWA + conv state) |
| Gateway: stop strings on the answer only, budget + budget message, vote P1/ESC, pool guard | yes (model-independent) |
| Gateway `close_thinking()` | ✅ since 2026-11-30 (review finding B below): the server renders the continuation, so it is on for Inkling too |
| Head to Q8_0 (knapsack) | already Q8_0 in the Unsloth file |
| Our mixed quant / KLD study | needs a reference (UD-Q8_K_XL 22.9 GB, not downloaded) |

**Unsloth guide** (https://unsloth.ai/docs/models/inkling-2-mini, read 2026-11-29; vendor and Unsloth numbers, not verified here)
- Active parameters: 5.4B, with layers 6–17 looped 3 times. Sampling: temp 1.0, top-p 1.0, top-k 0, min-p 0, the same as the GGUF metadata and our profile.
- **Build:** the guide requires "looped-layer support and per-expert NVFP4 scales" (Unsloth fork b12649-mix, or mainline PR #30817). Ours is b12819. The CPU probe was correct; the GPU path is checked by a sanity question in `run_inkling.sh` before the AIME hours.
- **Drafter sampling (review finding A, 2026-11-30):** `--spec-draft-sampling` defaults to `greedy`. Then the drafter proposes its argmax, and the server verifies by sample-and-match: at temperature 1.0 a draft token is kept with probability p_target(argmax). With `probabilistic`, the DSpark graph samples each block token at the request's temperature (with its Markov head conditioned on the drawn token) and returns q. The server then does rejection sampling (min(1, p/q)), keeping 1 − TV(p, q) per token, which is never less than p_target(argmax) when q is close to p. Sources: `common/speculative.cpp:1504`, `tools/server/server-context.cpp:581`, and upstream `docs/speculative.md` ("The Inkling 2 drafter supports `--spec-draft-sampling probabilistic`"). The fidelity profile now sets `probabilistic`, and I1 also measures `greedy`. The reviewer's claim that greedy rejects "almost every draft" overstates it: the rate is p_target(argmax), not ~0.
- **Drafter depth:** `--spec-draft-n-max 2` for the old DSpark module and 3 for the new one. Ours is the new one (0.50 GB), so the profile uses 3 and I1 also measures 2. DSpark on a B200 gains 1.11× at temperature 1.0.
- **KV q8_0:** costs 3–7 % decode speed for 2× the context. Earlier builds needed more VRAM with q8_0 than with f16, which was fixed in the Unsloth build, so I1 also measures f16 KV.
- **Quantization fidelity**, mean KLD against UD-Q8_K_XL (which itself keeps the NVFP4 experts):

  | quant | size | mean KLD | same top token |
  |---|---|---|---|
  | UD-IQ4_XS | 15.73 GB | 0.0109 | 97.7 % |
  | UD-Q4_K_M | 16.61 GB | 0.0108 | 97.9 % |
  | UD-Q4_K_XL | 17.63 GB | 0.0107 | 98.0 % |

  So UD-Q4_K_M gives 1 GB more room for context at equal fidelity. The two files differ in one place only (local GGUF header vs. the Hugging Face tensor viewer, 2026-11-30): XL keeps all experts of layers 20–23 in Q8_0; Q4_K_M moves their `ffn_gate_up_exps` to Q5_K. 4 × 2304 × 2304 × 128 weights × (1.0625 − 0.6875) B = 1.02 GB, which is exactly the size difference. Layers 0–19 keep NVFP4 experts in both, and head, embedding and attention are Q8_0 in both. So Q4_K_M brings no kernel advantage on the 3090. It reads ~64 MB less per token (8/128 of the saving), ≈2 % of the decode traffic, and frees ≈60K tokens of q8_0 KV. Native context per the GGUF: 1,048,576, so on our card the limit is VRAM, not the model. For comparison, Qwen's UD-Q5_K_M has 0.0021 against Q8_0 (E0); the reference and the text differ, so the two numbers are not directly comparable.
- **Decode speed** (F16 KV, tg1024): A100 40 GB 67 tok/s on the Unsloth build, 45 on mainline b12649; no RTX 3090 numbers. Qwen3.8 on our 3090 runs at ~95 tok/s with MTP, so tokens to answer decide the comparison, not only tok/s.
- **Vendor benchmarks against Qwen3.8-27B** (Thinking Machines' own evaluation):

  | benchmark | Inkling-2-Mini | Qwen3.8-27B |
  |---|---|---|
  | SWE-bench Verified | 79.2 % | 77.8 % |
  | DeepSWE v1.1 | 48.2 % | 42.2 % |
  | SWE-bench Pro (Hard) | 77.9 % | 73.8 % |
  | Terminal Bench v2.1 | 71.6 % | 73.0 % |
  | AA Index | 20.1 | tie |

  No AIME numbers are given, neither on the official model card (`thinkingmachines/Inkling-2-Mini`, checked 2026-11-30) nor in the Unsloth guide, so E10 I2/I3 measure AIME ourselves. The card's reasoning rows (vendor-run: full precision, the vendor's harness and budgets, not stated) are, Inkling vs Qwen3.8-27B: Apex 2025 (competition math) 34.4 % vs 18.8 %, CritPt full/hard 31.4/17.0 % vs 10.6/4.0 %, HLE-Diamond 15.2 % vs 15.3 %, ARC-AGI v1/v2 84.5/49.3 % vs 87.5/42.4 %. Long context: LongBench v2 66.9 % vs 52.3 %, GraphWalks BFS 256K 69.7 % vs 50.4 %, MRCR v2 8-needle 256K–512K 46.4 % vs 38.0 %. These cannot replace our measurement: our setup differs (budget 30,720 + 8,192, effort `high`, Q8_0 non-expert tensors, q8_0 KV, lm-eval prompt and exact-match), the Qwen side is measured under our setup, and the decision rule needs tokens and seconds per problem on the 3090, plus per-problem pairing for McNemar. AIME 2025 is also near Qwen's ceiling (27/30 single), so it separates the two less than Apex does.

**Setup**
- `bundle/profiles-inkling.json`, selected with `GW_PROFILES`. The gateway effort is set with `GW_EFFORT` (Inkling: `high`, its template default; Qwen: `xhigh`, its default).
- Runner: `experiments/run_inkling.sh`, queued behind E4d.
  - I1: fit and speed at 131K with and without the drafter, at 262K (prompts up to 120K), and for the vote.
  - I2: AIME single attempts (60) with the same budget as Qwen (30,720 + 8,192).
  - I3: AIME votes (60), **gated** (team 2026-11-30, `experiments/ink_vote_gate.py`). They run only if Inkling's single attempts are within 3 of 60 problems of Qwen's E4d_fix single attempts (5 pp, about the single-run noise on 60 problems), or if Inkling needs ≤ 60 % of Qwen's seconds per problem, because then three attempts are affordable under the decision rule. Missing data lets the votes run. The decision goes to `results/INK.tsv` (`I3_gate`). Tested offline on four cases.
- **Review finding B (2026-11-30): thinking budget with Inkling's block format.** Inkling closes every block with `<|end_message|>`, which is also its thinking end tag. At the budget, llama-server forces `BUDGET_MESSAGE + <|end_message|>`, but not the following `<|message_model|><|content_text|>`. Two failure modes follow:
  1. The model ends its turn there. Then content is empty with `finish_reason: stop`.
  2. The model opens a new `<|content_thinking|>`. Then `common/reasoning-budget.cpp:154-160` re-arms the budget, and the attempt runs out of `max_tokens` with no answer (`length`).
  The proposed fix (choose the delimiter by `"<|content_thinking|>" in prompt`) would never fire: the rendered prompt contains no such token. It ends at the user's `<|end_message|>`, as shown by a CPU check of `/apply-template`. Instead, `close_thinking()` now asks the server for the continuation (`continue_final_message: "content"` plus an assistant message with `reasoning_content`). For Inkling this gives `…<|message_model|><|content_thinking|>R<|end_message|><|message_model|><|content_text|>` (verified on CPU). The Qwen path is unchanged: its prompt ends in `<think>\n`, and E4d keeps the identical construction. The trigger now also covers `length` with empty content, which for Qwen practically never occurs (the forced `</think>` leaves the whole answer budget). `run_inkling.sh` therefore runs with `close_thinking` on, like Qwen E4d_fix, so both models get the same safety net, and `EMPTY_LOG` keeps the unfixed outcome computable.
- Vision runner: `experiments/run_inkling_vision.sh` (I4, team OK 2026-11-30: mmproj-F16 only, 639,348,160 B, projector `inkling2v`, image size 640; our build has this projector), queued behind `run_inkling.sh`.
  - Fit with the mmproj loaded (vision profile, KV q8_0, no drafter) at 131K and 262K.
  - One synthetic 512×512 PNG through the gateway, which switches to the vision profile by itself: 3 red squares and 2 blue circles on white. The answer counts as correct when its first two numbers are 3 and 2. Peak VRAM is logged.
  - UD-Q4_K_M is not downloaded. It frees ~60K tokens of KV and is only worth it if I1 or I4 show that 262K, or vision plus long context, does not fit.
- Results go to `results/INK*.tsv/json/jsonl`; the per-attempt token counts are logged for the tokens-to-answer comparison.

**Results I1–I4 (2026-11-30 05:31–14:20; `results/INK.tsv`, `experiments/analyze_ink.py` → `results/INK_summary.json`)**

I1, fit and decode speed (`test_vram.sh`: 200 tokens after a 20K / 92K prompt; desktop ~430 MiB):

| Case | Decode tok/s 20K / 92K | Peak VRAM |
|---|---|---|
| Fidelity: DSpark n-max 3, probabilistic | 33.6 / 29.5 | 22,169 MiB |
| DSpark greedy (upstream default) | 51.6 / 49.5 | 22,171 MiB |
| DSpark n-max 2 (probabilistic) | 36.0 / 30.6 | 22,150 MiB |
| f16 KV (probabilistic) | 33.4 / 32.6 | 23,666 MiB |
| **No drafter** | **66.8 / 56.4** | 20,508 MiB |
| 262K with the drafter | load failed | – |
| Vote 3 × 20K, `-kvu` pool | request failed | – |
| Vision (mmproj, no drafter), 131K | 65.5 / 55.4 | 21,283 MiB |
| Vision 262K | load failed | – |

- **The DSpark drafter slows Inkling down on the 3090.** In the AIME run it accepted 61 % of the drafts (mean 2.8 tokens per verify pass, server log), yet decode is half as fast as without it.
  - This matches the known MoE effect: the draft tokens of one verify pass route to different experts, so verifying them reads more expert weights than one decode step (Saxena et al. 2025, arXiv:2506.20675; the opposite case of larger batches: MoESD, Huang et al. 2025, arXiv:2505.19645).
  - Probabilistic drafting costs extra on top of that (33.6 vs 51.6 tok/s for greedy).
- **Diagnosis, GPU free, 14:18–14:21 (rows `I1d_*`, server logs in `experiments/logs/I1d/`):**
  - The `-kvu` vote failure reproduces. The log shows 12× "failed to prepare attention swa ubatches", then "Context size has been exceeded" sent to all three tasks. Inkling's sliding-window cache overflows in the unified pool, and the server's known behaviour (E9: a full pool fails every running attempt) kills the whole vote.
  - The same vote in 3 separate 40K slots (`-no-kvu`) runs: 36.7 tok/s per attempt, 20,382 MiB.
  - **Without the drafter, 262K loads** (23,619 MiB at a 20K prompt, 65.8 tok/s); 196K takes 22,094 MiB. The 262K failures above came from the drafter or the mmproj. A deep prefill at 262K is queued in E11.

I2 + I3, AIME 2025 + 2024 (same gateway fixes and budget as Qwen E4d_fix; fidelity profile with the drafter; votes `-kvu`), paired by problem:

| | Qwen3.8-27B (E4d_fix) | Inkling-2-Mini |
|---|---|---|
| Single attempt | 56/60 | **56/60** (AIME25 28, AIME24 28) |
| Qwen vs Inkling, single | | 4 won, 4 lost, McNemar p = 1.0; no problem wrong in both |
| Tokens per problem (single) | 15,713 | **10,118** (−36 %) |
| Effective tok/s (single, incl. prefill) | 82.2 | 46.1 |
| Seconds per problem (single) | **191** | 219 (1.15×) |
| Vote maj@3 | 59/60 | 54/60, **invalid, see below** |

- **Single attempts are valid:** no errors in the fidelity server log; 3 of 60 attempts had "Question:" in their reasoning (Qwen: 24); `close_thinking()` fired 0 times.
- **The I3 votes are not a measurement of Inkling:**
  - Several votes lost all three attempts to the `-kvu` SWA overflow (4 × "Context size has been exceeded" in the vote log; vote rules: 51 majority, 6 reconciled, 2 no_valid, 1 single_valid).
  - Where all attempts were lost, the reconciliation request answered alone, and Inkling wrote "Answer: 81" or "Answer: \(336^\circ\)" without `\boxed{}`. lm-eval's AIME scoring then compares the whole text and counts it wrong, although the number is right.
  - The vote took 292 s per problem, 1.33× its single attempt (Qwen: 2.7×). That is the first hint that Inkling's decode batches well.
- The I3 gate passed (56 vs 56 single).
- **I4 vision:** the synthetic image was answered correctly ("3, 2", 77 tokens), and the gateway switched to the vision profile by itself. Peak 22,097 MiB.
- **Verdict so far, by the decision rule:** equal score, Inkling 15 % slower per problem, so Qwen stays ahead. That verdict rests on the drafter handicap. Without the drafter Inkling decodes ~2× faster in I1, which would turn 219 s into roughly 150 s per problem (estimate from a 200-token test, not measured on AIME).

**I5 (`experiments/run_inkling_i5.sh`, ~6 h): AIME again with both serving faults removed.** Ran 14:21–18:00: all 60 singles plus 19 of 60 votes. Paused at 18:00 (team: the short runs first); `experiments/resume_i5.sh` restarts it after E13, and the finished votes come back from the lm-eval cache.
- Profiles derived from the bundle file into `experiments/profiles-inkling-i5.json` (the bundle file stays as measured in I1–I4): fidelity without the drafter, vote without `-kvu`.
- Speculative decoding keeps the output distribution, so single attempts without the drafter measure time, plus a second accuracy sample.
- Results: `results/INK5_*`.

**Results I5 (2026-11-30 14:21–18:00 and 20:05–23:19; `experiments/analyze_ink.py INK5` → `results/INK5_summary.json`)**

Paired by problem with Qwen E4d_fix (same budget, same gateway fixes). Times are mean seconds per problem over all 60. The Qwen vote time mixes the 24 E4d_fix reruns and the 36 reused E4d votes (483 s = 2.5× single; on the 24 reruns alone 2.7×).

| | Qwen3.8-27B (E4d_fix) | Inkling-2-Mini (I5) |
|---|---|---|
| Single attempt | 56/60, 191 s | 55/60 (AIME25 28, AIME24 27), **138 s** |
| Vote maj@3 | **59/60**, 483 s | 53/60 (26, 27), 272 s |
| Tokens per problem (single) | 15,713 | 9,365 |
| Effective tok/s (single, incl. prefill) | 82.2 | 68.0 |

**Decision rule** (scoring as fixed before the run: lm-eval AIME exact match; CIs are paired bootstrap):
- **Single, Inkling vs Qwen:**
  - Time 0.72× (95 % CI 0.61–0.83), so Inkling is resolved ≥ 10 % faster.
  - Score −1.7 points (2 won, 3 lost, McNemar p = 1.0), CI [−8.3, +5.0]. The lower bound lies below −5, so non-inferiority is not shown.
  - **Undecided → Qwen stays.**
- **Vote, Inkling vs Qwen:**
  - Time 0.56× (0.48–0.66).
  - Score −10.0 points (0 won, 6 lost, p = 0.031), CI [−18.3, −3.3].
  - **Qwen's vote leads, resolved.** This is the first resolved quality difference between the two models.
- **Inkling vote vs Inkling single:** 1.98× the time (1.77–2.23), 53 vs 55 (2 won, 4 lost, p = 0.69). The vote does not pay off for Inkling.
  - In I3 the vote took 1.33× its single attempt, but that was in the shared `-kvu` pool. Three separate slots batch less well (I1d: 36.7 vs 66.8 tok/s per attempt).
- Inkling vote vs Qwen single: 1.42× the time at 53 vs 56. It is dominated.

**Why Inkling loses points: answer format**
- 3 of the 6 problems that Qwen's vote wins are format losses. Inkling's majority number is right, but it is written `\boxed{n+t=149}`, `\boxed{Q+R=699}` or `**Answer: 73**` without a box, and lm-eval's AIME exact match scores that as wrong.
- The same happens elsewhere:
  - I5 single attempts lose 2 problems this way (`\boxed{m+n=371}`, `\boxed{p+q=721}`).
  - I2 single attempts lose 3 (`\boxed{m+n=77}`, `\boxed{m+n=197}`, `**Answer: 73**`).
  - Qwen loses 0 of its 120 answers.
- The vote has 4 genuine misses:
  - the pentagon problem: 68 vs 60, with all three attempts at the 30,720 cap;
  - 25 vs 385;
  - 533 vs 735;
  - 188 vs 240.

**Sensitivity check (post hoc, not the decision basis).** A problem counts as correct if the last integer of the gateway's final answer equals the target (`number_correct` in the summary).
- Qwen is unchanged: 56 single, 59 vote.
- Inkling single: 57 (I2: 59). Against Qwen the CI is [−3.3, +8.3], so Inkling would pass non-inferiority and **win by the rule**.
- Inkling vote: 56. CI [−11.7, 0], so undecided.
- **The single-attempt verdict therefore depends on how answers are scored.** The rule fixes the scoring before the run, so the strict verdict stands. For the paper this is a second evaluation pitfall next to E13: a model-dependent loss of 2–3 of 60 problems, which is larger than the gap the rule has to resolve.

**Serving checks**
- No "Context size has been exceeded" in the I5 vote server runs (`bundle/logs/server-vote.log`, the two `kv_unified = 'false'` starts). The 20 occurrences in the file come from I3.
- Single attempts: 2 of 60 had a stop string in the reasoning (Qwen 24), and `close_thinking()` fired once.
- Vote rules: 56 majority, 1 reconciled, 3 single_valid.

**Verdict E10:**
- On this card Inkling-2-Mini is the faster single-attempt model: 0.72× the time per AIME problem, because it uses 40 % fewer tokens. Without the DSpark drafter it decodes at 68 vs Qwen's 82 tok/s effective.
- By the strict score it is not shown non-inferior, so Qwen3.8-27B stays the shipped model.
- Inkling's vote is worse than Qwen's and not worth running.
- `bundle/profiles-inkling.json` stays as measured in I1–I4. If Inkling is ever served, use the I5 profiles: no drafter, vote without `-kvu`.

**Team decision on scoring for the paper (2026-11-30 ~23:45)**
- The paper counts an answer as correct when its number is right (the number-only scoring above), and it notes the format violations.
- Reason: the lm-eval AIME prompt (`Question: …\nAnswer:`) asks for no answer format, and we already corrected one harness artefact that hurt Qwen (stop strings, E13: +24 problems). Treating the format artefact that hurts Inkling the same way is symmetric.
- Qwen's scores do not change under this scoring. The strict lm-eval numbers stay in the paper as well (footnote or appendix), with the note that the scorer was chosen after the format losses were seen.
- **Paper numbers:**
  - Qwen: 56 single, 59 vote.
  - Inkling: 57 single (strict 55; I2: 59, strict 56), 56 vote (strict 53).
- **Decision rule under this scoring, single attempts:**
  - Inkling is 0.72× the time at +1.7 points.
  - With the paired bootstrap used so far, the CI is [−3.3, +8.3], so Inkling is non-inferior and would win.
  - Only 3 of 60 problems differ (2:1), and a percentile bootstrap is too narrow with so few discordant pairs. The Newcombe score interval for paired proportions (method 10) gives [−5.6, +9.6], which is not non-inferior. The same interval gives [−10.6, +6.9] for the strict scores.
- **Our reading:** borderline. The verdict now depends on two choices made after the data (the scorer and the CI method), so we take the conservative side.
  - Same measured score at 0.72× the time, but non-inferiority within 5 points is not robustly shown on 60 problems.
  - The shipped system stays Qwen. Inkling is also unmeasured on coding and agentic tasks, which belong to the bundle's goal.
- **Vote under this scoring:** 56 vs 59, CI [−11.7, 0] (Newcombe [−13.7, +1.3]), p = 0.25. Qwen's lead is no longer resolved, so the vote comparison is undecided, and Qwen's vote stays the top-quality option.
- **Framing for the paper (team, ~23:55): a tie with trade-offs.** No winner is named; the trade-off table goes in `paper/OUTLINE.md` §5.4. Under strict scoring the gap reflects mainly Inkling's weaker format discipline. Exception: of the 6 vote problems only Qwen solves, 3 are genuine misses.

## E11. Inkling-specific levers (team idea 2026-11-30; queued after E10 I5, only if Inkling's GPU output is correct)
**Which ideas hold up, checked before spending GPU time**
- **Requantizing the experts ("dynamic expert quantization", e.g. MC-MoE, Huang et al. 2024; per-expert bit allocation by activation frequency): ruled out.**
  - The release itself is NVFP4: the Hugging Face `config.json` says `quantization_config: {quant_method: modelopt, quant_algo: NVFP4}`.
  - So the NVFP4 experts in the GGUF are the original weights. Fewer bits lose quality; more bits recover nothing.
  - GGUF also stores all 128 experts of a layer in one tensor with one type, so per-expert precision would need format changes.
  - The only free knobs are the non-expert tensors and the four Q8_0 expert layers, and Q4_K_M already shows that they barely move KLD.
- **Decode is probably overhead-bound, not bandwidth-bound.**
  - Rough traffic per token: experts ~1.9 GB (44 NVFP4 layer visits plus 4 Q8_0 ones, 8/128 active), attention and the other dense tensors ~1.4 GB (the loop layers are read 3×), head 0.5 GB. Total ≈ 3.7 GB.
  - At the A100's 67 tok/s that is ~250 GB/s, about 16 % of its bandwidth. So the 48 layer visits per token likely cost more in kernel overhead than in bytes. Byte savings (lower bits, visit-weighted allocation for the loop-layer tensors) would then pay little.
  - E11 tests this directly.
- **Vector stores / RAG: not a lever for this comparison.**
  - For AIME there is nothing to retrieve.
  - The build plan measures native long-context retrieval (G4 at 32K/64K/128K; matrix MRCR/RULER up to 200K). A retriever would bypass exactly what is measured.
  - RAG is a harness feature that helps both models equally.
  - Inkling's lever here is native context (262K on our card, 1M trained). Li et al. 2024 (Self-Route) find long-context models ahead of RAG when the context fits.

**Runner** `experiments/run_inkling_e11.sh` (results in `results/INK.tsv`)
- **Expert count:** static top-k 8 → 6 → 4 via `--override-kv inkling2_loop.expert_used_count=int:k`. This is a static version of expert skipping (Lu et al. 2024, ACL). The dynamic, per-token variant would need a patch.
  - Measures decode tok/s at a 20K prompt without the drafter (revised after I1), compared with the 20K line of `I1_fit_nospec_131k`.
  - Measures KLD against k = 8 on 2 × 8K tokens of `quant/heldout.txt`. The base logits go to `/mnt/ml_data/inkling/logits/k8-8k.bin` (~5–11 GB).
  - If tok/s barely moves at k = 4, decode is overhead-bound.
- ~~**Draft depth:** probabilistic DSpark at n-max 4 and 6~~ **dropped after I1**: every drafter setting was slower than no drafter (33.6–51.6 vs 66.8 tok/s), and n-max 2 gained only 2.4 tok/s over 3.
- **262K without the drafter** (`I11_fit_nospec_262k`, prompts 20K, 80K, 200K), added after the I1 diagnosis.
- **Follow-up only if justified:** k = 6 on AIME if its KLD is small and its speed gain large.
- **Repeated sampling** (team hypothesis 2026-11-30: Inkling's edge may be that its speed buys more iterations; self-consistency, Wang et al. 2023; repeated sampling, Brown et al. 2024; compute-optimal test-time scaling, Snell et al. 2024). Inkling's KV is ~17 KB/token, so 6 attempts × 40K (245,760 cells, ~4.3 GB) may fit where Qwen fits 3. `I11_fit_vote6_240k` measures fit and per-attempt tok/s with 6 separate slots (`-no-kvu`, see I1 diagnosis) against `I1d_vote_120k_nokvu` (3 slots). If 6 attempts cost about the wall time of 3, the next step is I6: Inkling vote-6 against Qwen vote-3 at equal wall time. That needs a vote-n option in the gateway; the vote rules are written for 3.
- **Evidence from a user report (Reddit, RTX 5080, 2026-11-30; anecdotal):**
  - There, Inkling runs at 2× Qwen's speed (117 vs 57 tok/s), with native FP4 on Blackwell and another engine (Basalt).
  - It generates about the same number of tokens (300K vs 320K on one coding task), so the time gain came from tok/s, not from shorter reasoning. On the 3090 there is no FP4 hardware, so I1 decides whether any of that gain carries over.
  - Quality: coding is close, with Qwen IQ3_S slightly ahead (one task, LLM-judged). On an agentic story pipeline Inkling had clearly more flaws (n = 10 vs 100+), and in 4 of 10 cases it skipped a mandated independent review and reported success.
  - Majority voting on AIME needs no self-review, so this failure mode does not hit our votes (I3, I5, I6).

**Results E11 (2026-11-30 18:01–18:09, `results/INK.tsv` rows `I11_*`; desktop 461 MiB; no drafter; decode after a 20K prompt unless stated)**

| Case | Decode tok/s | Peak VRAM | Reference |
|---|---|---|---|
| **262K context**, prompts 20K / 92K / 155K | 66.4 / 56.5 / **49.5** (prefill 1,633 / 1,013 / 750 tok/s) | 23,656 MiB | 131K: 66.8 / 56.4 (I1) |
| Top-k 6 experts | 70.2 (+5 %) | 20,539 MiB | k = 8: 66.8 |
| Top-k 4 experts | 73.7 (+10 %) | 20,539 MiB | k = 8: 66.8 |
| Vote, 6 slots × 40K (`-no-kvu`) | 22.8 per attempt, 137 in total | 23,285 MiB | 3 slots: 36.7 per attempt, 110 in total |

| Expert count | Mean KLD vs k = 8 | 99 % KLD | Same top token |
|---|---|---|---|
| k = 6 | 0.0229 ± 0.0005 | 0.199 | 93.8 % |
| k = 4 | 0.0974 ± 0.0019 | 0.772 | 87.5 % |

(KLD on 2 × 8K tokens of `quant/heldout.txt`, base = the same GGUF at k = 8.)

- **262K works on the 3090 without the drafter.** A 155K-token prompt prefilled at 750 tok/s and decoded at 49.5 tok/s, with ~0.9 GB of VRAM to spare.
  - The `200000` size of `test_vram.sh` produced a 154,582-token prompt, so 155K is the deepest point measured.
  - Qwen's limit on the same card is 106K. Long context is the clearest hardware-level advantage of Inkling here.
- **Fewer experts: not worth it.**
  - k = 6 adds a mean KLD of 0.023 for +5 % decode. That is twice the whole quantization error of the file (Unsloth: 0.0107 for UD-Q4_K_XL against UD-Q8_K_XL; different text and reference, so only the order of magnitude compares).
  - k = 4 changes the top token at 12.5 % of positions.
  - The AIME follow-up for k = 6 is dropped (rule: only if KLD is small and the speed gain large).
- **Decode is not limited by expert bytes.**
  - Our rough traffic model (3.7 GB per token, 1.9 GB of it experts) predicts +15 % for k = 6 and +35 % for k = 4 if decode were bandwidth-bound. We measured about a third of that: +5 % and +10 %.
  - This supports the overhead hypothesis above: 48 layer visits per token cost more than the expert bytes. Byte-saving expert levers (lower bits, per-expert allocation) would pay little on this card.
- **6 parallel attempts batch well, but are not free.**
  - Each attempt runs at 22.8 tok/s, against 36.7 with 3 slots and 66.8 alone. So 6 attempts of equal length take ~1.6× the wall time of 3, and ~2.9× one attempt. Total throughput rises from 110 to 137 tok/s.
  - The pre-set condition for I6 ("6 attempts cost about the wall time of 3") is **not met**.
  - A rough estimate puts Inkling vote-6 near Qwen's vote-3 in wall time: 2.9 × 138 s ≈ 400 s vs 2.7 × 191 s ≈ 520 s, before early stopping and length differences.
  - AIME cannot reward it: Qwen's vote is already 59/60.
  - **I6 is not run.** It would need a harder benchmark and a vote-n gateway; noted for the paper as a measured throughput point only.

## E12. NoWait on Qwen, hard AIME problems only (team 2026-11-30; queued after V9)
**Motivation**
- Qwen ties Inkling on AIME (56/60 each) but uses ~55 % more tokens (15.7K vs 10.1K per problem). The team asked whether pushing Qwen to finish sooner saves time without losing answers, and asked for a short test, not another full benchmark.
- Periodic "wrap up now" text inside the reasoning was rejected: it interrupts at blind points, hits exactly the long problems, and Qwen is trained for a hard end of thinking (which the gateway already does, s1 budget forcing), not for mid-thought nudges.

**Method: NoWait** (Wang et al. 2025, arXiv 2506.08343, Sec. 3.1)
- Keywords, verbatim from the paper: wait, alternatively, hmm, but, however, alternative, another, check, double-check, oh, maybe, verify, other, again, now, ah, any.
- The paper bans every vocab token containing a keyword as a substring, with a manual filter of non-words ("Ohio" for "oh"), at "a large negative value" (no number given). We match whole words: the token is the keyword with only non-word characters around it (" Wait", ".wait", "—but"). Substring matching would also ban " know" (via "now") and " many" (via "any"). This gives 129 of 248,320 Qwen tokens at logit −100 (`experiments/results/E12_bias.json`, `experiments/e12.py bias`).
- Applied by the gateway to every request when `GW_LOGIT_BIAS` is set (new, opt-in, off by default). The budget-forcing continuation (`close_thinking`) does not carry it.
- Published effect at our scale (Table 1, AIME, 5 runs): Qwen3-32B −16 % / −14 % tokens at +2.0 / −2.7 points (AIME24 / 25); QwQ-32B −16 % / −31 % at −2.0 / +1.3. Smaller Qwen3 models (4B–14B) and distilled models lost 5–17 points on AIME 2025.
- Not used: the marker penalty of Lotfi et al. 2026 (arXiv 2606.00206; additive λ, swept 0.5–4.0, 50 markers). It reports 12–23 % shorter CoT; on 4-bit QwQ-32B AIME about −10 to −12 % (Table 7, read from a model summary of the page, not verbatim). That is milder than NoWait, so if NoWait cannot reach the decision threshold, the penalty cannot either.

**Design**
- Problems: the 20 with the most Inkling tokens (mean of I2 and I5 singles; `e12.py select`, saved as `results/E12_selection.json`).
  - Inkling, not Qwen, picks them. Selecting by Qwen's own E4d length would favour problems where that one sample was long by chance, and a rerun would look shorter without any intervention (regression to the mean).
  - Measured with Inkling's two runs (I2, I5): selecting the top third by one run changed the other run's mean by −0.1 % and −4.9 %. The effect is small here, but the independent selection removes it at no cost.
  - Inkling's token counts rank the problems like Qwen's (Spearman 0.88, n = 60), so they are a good difficulty measure.
- On these 20, Qwen E4d_fix single: 17/20 correct (vote 19/20), 28.1K tokens and 349 s per problem (1.9 h in total). **12 of the 20 hit the 30,720-token thinking budget** and answered after budget forcing, 9 of them correctly; the other 8 were all correct. Savings on capped problems only count if NoWait ends them before the cap, so this measures the real time saved under the shipped budget.
- Run-to-run noise of tokens per problem (Inkling I2 vs I5, log ratio): SD 0.51 over all problems, 0.30 on the hard ones. With 20 paired problems the 95 % interval of the mean change is roughly ±13 %.
- Same gateway settings as E4d_fix single (`bundle/start.sh`, `GW_NO_ADAPT=1`, ladder off, effort xhigh). Smoke test before the run: the same prompt with the bias off and on through the gateway's chat path; with it on, the keywords must drop to at most a third.
- Runner `experiments/run_e12_nowait.sh` → `results/E12_{aime25,aime24}`, gateway log `results/E12_single.jsonl`, analysis `e12.py analyze` → `results/E12_summary.json` (paired: correctness with exact McNemar, geometric-mean token change with bootstrap CI, seconds, tok/s).

**Decision rules, fixed before the run**
- ≥ 25 % fewer tokens and at most 1 more wrong answer → confirm on all 60 problems (~3 h), then consider for the bundle. 25 % is about what Qwen needs to match Inkling's time per problem.
- 10–25 % fewer → paper finding only, no bundle change.
- < 10 % fewer, or ≥ 3 more wrong → drop.

**Results E12 (2026-11-30 18:10–19:53; `results/E12_summary.json`, gateway log `results/E12_single.jsonl`)**
- Smoke test passed: the repeat-this-sentence prompt had 85 keyword hits without the bias and 0 with it. With the bias, Qwen wrote synonyms instead ("hold on, let me re-examine … perhaps try a different approach … confirm the alternatives"). A word ban removes the words, not the behaviour.

| 20 hard AIME problems, single attempt | Qwen E4d_fix (shipped) | Qwen + NoWait |
|---|---|---|
| correct | 17/20 | 18/20 |
| tokens per problem (mean) | 27,869 | 24,724 |
| seconds per problem (mean) | 346 | 307 |
| decode tok/s | 80.5 | 80.6 |
| completion ≥ 30,720 tokens (budget reached) | 10 | 8 |

- Tokens: −14.8 % geometric mean (95 % bootstrap CI −23.1 % to −6.6 %), −11.3 % in total; 13 of 20 problems got shorter. Time: −11.4 %.
- Correctness: 2 problems right only with NoWait, 1 only without (exact McNemar p = 1.0). No sign of a loss, but 20 problems cannot rule out a small one.
- Decode speed unchanged, so the bias costs nothing per token (MTP drafts are not hurt by it).
- The saving sits on the problems that finish inside the budget:
  - the 10 that E4d finished under the cap got −23 % shorter, all 10 correct in both runs;
  - the 10 that E4d ran into the cap got −5 % shorter; NoWait finished only 3 of them before the cap; correct 8 vs 7.
  - The hard problems that cost the most time are exactly the ones NoWait barely shortens.
- Matches the published scale: Wang et al. report −14 % to −16 % for Qwen3-32B on AIME.

**Decision (rule fixed above): 10–25 % fewer tokens → paper finding only, no bundle change, no 60-problem confirmation.**
- `GW_LOGIT_BIAS` stays in the gateway as an opt-in, off by default.
- Qwen needs about 25 % fewer tokens to match Inkling's time per problem. NoWait gives 11–15 %, so the gap remains.

## E13. Stop strings inside the reasoning: known elsewhere, measured here (team 2026-11-30)
**Question.** Is the E4d root cause (lm-eval stop strings matched inside the reasoning) already known? How many benchmarks can it hit, and does it reproduce in a minimal setup?

**Mechanism, in the code**
- lm-eval 0.4.13: the AIME tasks set `until: ["Question:", "</s>", "<|im_end|>", "<|eot_id|>"]` (`lm_eval/tasks/aime/aime2{4,5}.yaml:18`). `local-chat-completions` sends the first four as `stop` (`lm_eval/models/openai_completions.py:201–209`).
- llama-server: `process_token()` searches the stop strings in `slot.generated.text`, the raw output including the thinking block, and ends the slot at the first match (`tools/server/server-context.cpp:2134–2148`; `find_stopping_strings()` at :700). The split into `reasoning_content` and `content` happens later, in the chat parser.
  - So a stop string written while thinking ends the request with `finish_reason: stop` and empty content.
  - `tools/server` and `common` are identical in the pinned build and our branch (git diff), so this holds for both.

**Upstream status** (GitHub search 2026-11-30, generic terms only)

| Project | What exists | State |
|---|---|---|
| vLLM | issue #38499; fix PRs #38533 (2026-03), #52486, #62095, #64088 ("a stop string in the reasoning ends the request before `</think>`, so the answer is empty") | all open |
| SGLang | fix PRs #33152 (2026-08; Qwen3-14B, 4 of 5 requests stopped inside the thinking), #47863, #54022 (2026-11-30) | all open |
| lm-eval | PR #4473 (2026-10-26): with `think_end_token` set, stop sequences are no longer sent, "because they can match inside the trace" | open |
| lm-eval | issue #3583 (2026-02-12): AIME 2025 through `local-chat-completions` with a thinking model returns many empty answers; the logged request carries `until: ["Question:", …]` | open, no diagnosis, no reply |
| llama.cpp | nothing found | – |

- **What this means for the paper.**
  - Engine developers know the mechanism, but every fix is still open.
  - We found no measurement of its effect on a benchmark score. That measurement is our contribution: on AIME, Qwen3.8-27B scores 32/60 instead of 56/60 (E4d, exact paired, p = 1.2·10⁻⁷).
  - The effect depends on the model. A stop string appeared in the reasoning of 24/60 Qwen attempts, against 3/60 for Inkling-2-Mini (I2).
  - lm-eval issue #3583 shows the same symptom with another model and server; our finding explains it.

**How many lm-eval tasks it can hit** (`experiments/stopscan.py` → `results/E13_stopscan.json`)
- Scope: all task YAMLs of lm-eval 0.4.13, `include:` resolved, first 4 stop strings as sent. 3,858 `generate_until` tasks have a stop list, and 3,304 of them send at least one plain-text string, not a chat or EOS marker.
- **Loud, 1,822 tasks:** strings that occur in almost any reasoning ("\n", ".", "\n\n", "**", "Q"). Every attempt ends early, so the failure is visible.
- **Silent, 1,482 tasks:** label-like strings ("Q:" 965, "Question:" 423, "Problem:", translated "Question:" labels). They hit only the attempts that quote the prompt, so the score drops with no obvious failure. This is the AIME case.
- **Examples:**
  - AIME: 3 of 3 tasks silent.
  - GSM8K: 8 of 10 silent.
  - MATH (hendrycks, minerva, leaderboard): all silent ("Problem:").
  - MMLU-Pro family including mmlu_prox: 840 of 848 silent ("Question:").
  - BBH CoT: 54 loud, 54 silent.
  - HumanEval: "\ndef" and "\nclass", which code written while thinking also contains.
  - GPQA Diamond CoT zero-shot: no plain-text stop string.
- Shortcut: the loud/silent split uses a fixed list of strings, not a measurement per task.

**E4b re-examined (open point from E4d)**
- E4b ran single attempts on the pinned build, with the same lm-eval stop list. The gateway of that time passed `stop` through, as E4d did before fix 1 (gateway edit history in the session transcript). Empty answers:
  - AIME 2024: 5 of 30.
  - AIME 2025: 0 of 30 (25 sent, 5 from the lm-eval cache).
- Expected under E4b's 16,384-token cap, from the E4d stop positions (token positions estimated from character positions): AIME 2024 ~7, AIME 2025 ~8. **AIME 2024 fits; AIME 2025 does not.**
- The E4 votes on the same build show the effect on AIME 2025 too: 13 of 90 attempts empty (AIME 2024: 20 of 90), part of it from the thinking cap. Even at that lower rate, 0 of 25 has p ≈ 0.02.
- The E4b gateway log has no per-request detail. **Not resolved; E4b AIME 2025 is reported as an outlier.**

**Minimal reproduction** (`experiments/run_e13_stoprepro.sh` → `results/E13_repro.tsv`; queued behind E12, ~5 min)
- Setup: plain llama-server, fidelity profile, no gateway. One request whose instruction makes the model restate the "Question:" label while thinking; sent 3× with lm-eval's AIME stop list and 3× without.
- Expected if the mechanism holds: with the list, `finish_reason: stop` and empty content; without it, the answer 391.
- Result (2026-11-30 19:54–19:55): **confirmed, 3 of 3 vs 3 of 3.**
  - With the stop list: all 3 ended with `finish_reason: stop` and empty `content` after 135–157 characters of reasoning. Each reasoning ends at "…including the label '", which is where "Question:" would come next. The server cut there and returned no error.
  - Without it: all 3 answered 391. Each reasoning contains "Question:" (878–6,166 characters of reasoning).

**Consequence for the benchmark matrix.** The plan's C0 (base Qwen, mainline defaults, through lm-eval) must use the same stop handling as C3. Otherwise most of C3's gain on AIME, MATH, GSM8K and MMLU-Pro is this harness effect, not the system. To decide before the freeze: run C0 behind a stop-only proxy, or report C0 both ways.

**Upstream report:** a draft for llama.cpp is in `experiments/E13_upstream_issue_draft.md`. It has not been posted (needs a team OK).

## E14. Maya engine for Inkling-2-Mini: short check of speed and fidelity (team 2026-12-01; ~20 min, no benchmark)
**Motivation**
- The community engine Maya v1.1.84 (`github.com/alesha-pro/maya-inkling-mini`) reports, for our exact file on one RTX 3090, 124 tok/s plain and 179 tok/s with DSpark. For llama.cpp it reports ~57 tok/s.
- Its explanation:
  - ~757 kernel launches per token, replayed as one CUDA graph, against ~7,350 in llama.cpp.
  - Draft windows whose expert reads are grouped, so each expert is read once per window.
- Both points address what E11 (decode bound by overhead, not by expert bytes) and I1 (DSpark slows llama.cpp) could only infer.
- The team asked for a short check of tok/s and KLD, not a long benchmark.

**Setup**
- **Maya:** commit `262540e`, built for sm_86 with CUDA 13.4, outside the repository in `~/maya-inkling-mini`. Its ggml is taken from our llama.cpp clone at the pinned `3cf03257f` instead of fetched. Environment from its `docs/inkling2-mini/ik2-mini-text.json` (`IK2_KV=fp8`, …). CLI with token ids (`--tokens`, `--gen`), greedy decoding.
- **llama.cpp:** our branch build with the I5 settings (no drafter, KV q8_0). `/completion` with the same token ids, greedy, `ignore_eos`.
- **Conditions:** the same file (UD-Q4_K_XL) and the same GPU, runs one after the other. Chrome and Discord were open on the desktop during both engines' runs.
- **Prompts:**
  - WikiText token ids from `quant/heldout.txt`: 2,048 and 8,192 tokens, 256 tokens generated.
  - A 72-token chat prompt asking for a thread-safe LRU/TTL cache module with pytest tests: 1,024 tokens generated, thinking included.
- **KLD:**
  - Reference: `llama-perplexity -c 4096 --chunks 1` with f16 KV.
  - Maya `--dump` log-probabilities for the same 4,096 tokens, with FP16 and with FP8 KV.
  - Compared over positions 2,048–4,094 exactly as llama-perplexity compares (`experiments/e14_kld_vs_llama.py`).
  - For scale, llama.cpp with q8_0 KV against the same reference.
- **Records:** `experiments/results/E14_maya.tsv`, `E14_kld.tsv`; logs in `/mnt/ml_data/inkling/maya_test/`.

**Results** (decode tok/s, mean of 2 runs each)

| Prompt | llama.cpp (q8_0 KV) | Maya plain (FP8 KV) | Maya + DSpark |
|---|---|---|---|
| WikiText 2,048 | 74.2 | **128.8** | 119.6 (1.46 tokens a window) |
| WikiText 8,192 | 72.8 | **124.9** | 122.8 |
| Code, 1,024 tokens | 75.8 | **129.4** | **217.6** (3.8 tokens a window) |

Prefill: llama.cpp 1,792–1,859 tok/s, Maya 2,276–2,454 tok/s. Maya's peak VRAM with the desktop was 19.7 GB.

| Against llama.cpp f16 KV | Mean KLD | Median | 99 % | Same top token |
|---|---|---|---|---|
| llama.cpp q8_0 KV (our I5 setting) | 0.00215 | 0.00084 | 0.0217 | 97.26 % |
| Maya FP16 KV | 0.00169 | 0.00073 | 0.0147 | 97.56 % |
| Maya FP8 KV (its default config) | 0.00265 | 0.00123 | 0.0231 | 97.61 % |

**Conclusions**
- **Speed is confirmed:** Maya decodes 1.7× faster than llama.cpp, 125–129 vs 73–76 tok/s, with the same file on the same card. That is about the reported 124. The gap holds at 8K depth.
- **DSpark pays off on code:**
  - 218 tok/s, 2.9× llama.cpp, with 3.8 tokens accepted per window.
  - On WikiText prose there is no gain: 1.46 tokens per window, and the adaptive controller pauses drafting.
  - These runs are greedy. At Inkling's default temperature of 1.0 fewer drafts would be accepted; that is not measured.
- **Fidelity is the same order as our own KV setting:**
  - Maya with FP16 KV differs from llama.cpp with f16 KV by KLD 0.0017. Our shipped q8_0 KV differs by 0.0022.
  - FP8 KV adds about 0.001, to 0.0027.
  - The same top token agrees at 97.3–97.6 % in all three. The differences between the implementations are numerical noise at the level of the KV precision.
  - The KLD comes from the prefill path (`--dump`), not from the CUDA-graph decode path.
- **What it means for the comparison:** at 129 tok/s Inkling would need roughly 75 s per AIME problem instead of 138 s (9.4K tokens; estimate, no end-to-end run). The time side of the Qwen/Inkling tie therefore depends on the engine (paper §6).
- **Not adopted:**
  - The gateway relies on llama-server-specific parameters (thinking budget, `n_cmpl`, `/apply-template`, `continue_final_message`).
  - The scope cut applies.
  - Maya stays an option for local use.

## E15. Decode speed of the shipped v3 weights (Q8_0 head), measured late (user request 2026-12-03; ~25 min)
**Why.** E9 shipped `q38-Q5KM-headQ8.gguf` (v3) for its KLD gain, but the decode speed on the 4 prompts of E3a/E6/E8 was only ever measured for the v2 weights (97.4 tok/s, E8). The configuration ladder (Tab. 2, `fig_configs`) therefore showed v2's speed under the label "final". This is a one-off exception to the scope cut, requested by the user.

**Setup** (`experiments/run_e15_v3_speed.sh`, `results/E15.tsv`, logs `experiments/logs/{A,B}{1,2}_*.log`)
- Protocol of `run_s1.sh` case Q2: shipped binary `build-v3`, CUDA graphs on, KV q8/q8, 106K, MTP n-max 5, probabilistic drafts, draft KV q8_0; 4 short prompts with 1,500 tokens each, plus decode at 59K depth.
- A/B/A/B: v2 weights (UD-Q5_K_M) and v3 weights (UD-Q5_K_M + Q8_0 head), one after the other in one session.
- VRAM taken by others 663–712 MiB (a desktop app and the compositor only; the gate was relaxed to 800 MiB, `MAXD=800`). No OOM.

| Case | Short mean tok/s (code / prose / proof / refactor) | 59K depth | Peak card VRAM |
|---|---|---|---|
| A1 v2 weights | 96.7 (108.0 / 71.9 / 108.0 / 98.9) | 88.1 | 23,730 MiB |
| B1 **v3 (Q8_0 head)** | 92.3 (101.1 / 71.1 / 102.7 / 94.2) | 94.4 | 23,993 MiB |
| A2 v2 weights | 97.2 (109.2 / 72.7 / 108.1 / 99.0) | 81.1 | 23,668 MiB |
| B2 **v3 (Q8_0 head)** | 92.2 (101.2 / 70.8 / 103.1 / 93.8) | 81.9 | 23,926 MiB |

**Conclusions**
- **v3, as shipped, decodes at 92.3 tok/s** on the short prompts (mean of B1/B2), against 97.0 for v2 in the same session (−4.8 %). The repeats agree within 0.5 tok/s, and v2 reproduces E8's 97.4.
- **Final against C0 (E6, 80.2 tok/s, KLD 0.00387):** +15 % decode and −51 % KLD (0.001882, E9), instead of the +21 % / −47 % reported for v2. ~~The configuration still Pareto-dominates C0.~~ **Correction (2026-12-08):** under the paper's definition (size and context capacity are axes) this is a trade, not dominance: the final file is 2.5 GB larger and holds 106K instead of 131K tokens (WRITING_MAP 0.2 item 2).
- The head adds 1.5 % to the file but costs 4.8 % speed. A likely reason, not checked: the MTP drafter shares the output head, so the head is read for every draft step as well as for verification.
- The 59K numbers vary by ±8 % between repeats of the same weights (88.1 vs 81.1), so they show no difference between v2 and v3.
- Not repeated: C0 (E6) ran on another day on the pinned build. Its comparison with E15 crosses sessions.

## E5. Headless validation (optional, needs the team)
**Correction (2026-11-28).** An earlier version of this section assumed that the contest rig, like the build plan's i9-11900K, has an integrated GPU, so that the 3090 would carry no desktop. That is wrong. **The rig is the AMD Ryzen 9 5950X described above, which has no iGPU.**

Consequences:
- **Normal case:** a running desktop shares the 3090 and holds ~0.4–2.4 GB of VRAM. The launcher measures this at start (E1/V):
  - ≤300 MiB taken: UD-Q5_K_M at 106K;
  - ≤700 MiB taken: UD-Q5_K_M at 96K;
  - otherwise: UD-Q4_K_XL at 131K.
- **Best configuration:** to get main weights at 106K, run without a desktop on the card (log out, or use a text console with `systemctl isolate multi-user.target`, which needs sudo).
- **What a headless run would add:** whether UD-Q5_K_M fits at 131K, and whether CUDA graphs on (+6 % decode) fit at 106K. Linear extrapolation from desktop runs proved unreliable (E1), so this needs a real headless measurement.

## Hardware note for the paper
- **Machine:** all measurements are on an AMD Ryzen 9 5950X (16C/32T, no iGPU), an RTX 3090 24 GB, 32 GB DDR4, and an NVMe SSD plus a SATA SSD.
- **Plan error:** the build plan names an Intel i9-11900K; that was wrong.
- **What the CPU affects:** only the CPU-side parts, namely the `Q8_0` reference with partial offload, the quantization, the SVD work for E2, and tokenization. All shipped configurations run fully on the GPU.
- **What decides the configuration:** the missing iGPU, through the VRAM the desktop takes on the 3090.

---

## References (verified 2026-11-28)
- Zhang, Cheng, Constantinides, Zhao. LQER: Low-Rank Quantization Error Reconstruction for LLMs. ICML 2024. https://arxiv.org/abs/2402.02446
- Zhang, Wong, Xiao, Constantinides, Zhao. QERA: an Analytical Framework for Quantization Error Reconstruction. ICLR 2025. https://arxiv.org/abs/2410.06040
- Liu et al. EoRA: Fine-tuning-free Compensation for Compressed LLM with Eigenspace Low-Rank Approximation. arXiv:2410.21271 (title changed from "Training-free" in v4). https://arxiv.org/abs/2410.21271
- Wang et al. Self-Consistency Improves Chain of Thought Reasoning in Language Models. ICLR 2023. https://arxiv.org/abs/2203.11171 (cite v4, the camera-ready version)
- Ashkboos et al. QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs. NeurIPS 2024. https://arxiv.org/abs/2404.00456
- Dutta, Krishnan, Kwatra, Ramjee. Accuracy is Not All You Need. NeurIPS 2024. https://arxiv.org/abs/2407.09141
- Gloeckle et al. Better & Faster Large Language Models via Multi-token Prediction. 2024. https://arxiv.org/abs/2404.19737
- Li et al. QuantMoE-Bench (mixed-precision principles), 2025 (team corpus).
- Qwen Team. Qwen3-32B model card, "Best Practices: Adequate Output Length" (32,768 tokens for most queries; 38,912 for math and programming competitions). https://huggingface.co/Qwen/Qwen3-32B (read 2026-11-29)
- llama.cpp PRs #1684 (k-quants), #4773 and #4861 (i-quants, imatrix), #21038 (KV rotation), issue #22384 and PR #22929 (hybrid prompt cache).
