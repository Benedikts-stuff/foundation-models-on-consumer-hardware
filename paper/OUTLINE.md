# Paper outline: survey + experiment (draft 1, 2026-11-30; restructured 2026-12-04)

Restructure 2026-12-04 (team): the separate background section on quantization and GGUF moved into the survey as §3.2, after the taxonomy, so the reader sees where quantization sits before the deep dive. The bandwidth argument opens the survey. Sections after it moved up by one: survey §3, practice §4, discussion §5. `paper/main.tex` follows this numbering.

Constraints from the team:
- 5–6 pages of main text. The abstract, references and appendix do not count.
- ACM template, assumed `sigconf` (two columns, ~900–1,000 words per page). With `acmsmall` (one column) the budget roughly halves: cut the TLDR table to the appendix first.
- Part 1 is a survey: what "best" means, a taxonomy, a few core papers in depth, the rest as one-line TLDRs.
- Part 2 is practice: what the methods give on our RTX 3090.
- Code changes and bug fixes go to the appendix.
- The numbers below are from `EXPERIMENTS.md`, with section pointers. All rig experiments are finished (I5 on 2026-11-30 23:19). The external matrix is not run for this paper (team, 2026-12-01). One optional coding run, Qwen vs Inkling, may follow (`MATRIX_PROTOCOL.md` §0).

Working title: *Best on a budget: a survey of LLM inference techniques for consumer GPUs and what they deliver on one RTX 3090*

---

## Page budget

| § | Section | Pages | Figures / tables in the main text |
|---|---|---|---|
| – | Abstract | (not counted) | |
| 1 | Introduction | 0.4 | |
| 2 | What "best" means | 0.5 | |
| 3 | Survey: why bytes matter, taxonomy, quantization in GGUF, further cores, TLDRs | 2.2 | Fig. 1: taxonomy; Fig. 2: K-quant super-block layout (small); Tab. 1: technique × dimension overview |
| 4 | Practice: one RTX 3090 | 1.9 | Tab. 2: configuration ladder C0 → final; Fig. 3: quality vs seconds per task |
| 5 | Discussion and conclusion | 0.4 | |
| | **Total** | **5.4** | 0.6 pages of slack for the optional coding run |
| A–E | Appendix | (not counted) | criteria table, engineering, full tables, reproducibility |

---

## 1 Introduction (0.4 p)
- Question: which model and configuration is "best" on one consumer GPU (24 GB VRAM, 32 GB RAM), and which published techniques get it there?
- Gap: surveys cover data-centre inference, while consumer guides are folklore without measurements. Few papers explain how quantization is actually stored and computed (GGUF).
- Contributions (three bullets):
  1. A definition of "best" as constrained Pareto optimality, with time per task as the speed measure.
  2. A taxonomy of consumer-relevant techniques: core techniques explained, the rest as TLDRs, each tagged by its effect on size, speed and quality.
  3. A measured study on one RTX 3090.
     - A configuration that Pareto-dominates the community default: +15 % decode, −51 % KLD (E15).
     - The model choice under the 32 GB RAM limit.
     - An evaluation pitfall that can silently halve AIME scores for thinking models (computed on our attempts: 56 → 32 of 60).

## 2 What "best" means (0.5 p)
Source: the team's existing LaTeX draft, §"What best means", compressed.
- Keep: hardware target H, configuration c, and the definitions Size, Speed, Quality (fidelity D + task score Q), Usability (feasibility, interactivity, bounded degradation), Pareto optimality.
- **Change 1, speed:** add *time per task* (wall clock per task, end to end) as the speed axis of the Pareto front. Keep T_dec only for the interactivity floor (≥ 20 tok/s).
  - Reason: a reasoning model's wait depends on its token count as much as on its tok/s.
  - Example from §4.4: Inkling decodes slower (68 vs 82 tok/s) but answers sooner (138 vs 191 s).
- **Change 2, "best":** replace "maximizes Q" with the one-sentence rule: "We compare systems by time per task. Quality differences carry paired 95 % CIs. A slower system must show a resolved quality lead, and a faster one must be shown non-inferior within 5 points."
- Move the criteria table (Size/Speed/Quality/Deployability × sub-criteria) to Appendix A and keep one sentence on the Deployability tags in the text.
- Open: τ_D (degradation bound) needs a number, or the text should say it is reported, not thresholded.

## 3 Survey (2.2 p)
Opening paragraph (0.15 p), the thread through all techniques: why bytes matter.
- Batch-1 decode is memory-bandwidth-bound, so tok/s ≈ bandwidth / bytes read per token. RTX 3090: 936 GB/s. Roofline cite: VLA-Perf or a classic roofline paper.
- Every technique below saves bytes per token (quantization, compact attention, fewer experts) or tokens per task (speculation, test-time compute), or moves bytes to a slower tier (offloading, ~45 GB/s DDR4).

### 3.1 Taxonomy (0.4 p, Fig. 1)
- Keep the team's principle: Level 1 = *what is acted on*, Level 2 = *how*, plus training tags.
- Suggested edits to the existing tree:
  - Add the model-native techniques of our two models, tagged [pretraining]:
    - 2.3 Compact attention design: **hybrid linear attention (Gated DeltaNet, Qwen)**, **sliding window + attention sinks (Inkling)**, next to MLA.
    - New 1.3 Parameter reuse: **looped layers (Inkling)**.
    - 1.1 Quantization: **native NVFP4 (Inkling)**.
    - 4.2 Multi-token prediction: **MTP heads (Qwen)**. 4.1 Speculative decoding: **block drafter DSpark/DFlash (Inkling)**.
  - Restore 4.3 **Test-time compute**: budget forcing (s1), self-consistency voting, NoWait. §4.4 measures all three.
  - Mark leaves: **●** = measured in §4, **○** = discussed only.
  - Name clash: "APEX mixed-precision MoE quants" (1.1, localai) and "MoE-APEX (HOBBIT)" (5.1, ASPLOS '26) are different works. Disambiguate in the figure.

### 3.2 Quantization in GGUF (0.6 p, Fig. 2)
Core C1 and the former background section in one place: the "massive added value" part, since few papers explain how quantization is stored and computed. Why core: biggest size lever; rarely explained. → §3.3.
- **Basics (0.1 p):**
  - Affine/symmetric block quantization: w ≈ d·q (+ m), with blocks of 32 or 256 weights.
  - Bits per weight including scales (bpw).
- **K-quants (0.2 p):**
  - 256-weight super-blocks with sub-block scales that are themselves quantized (double quantization).
  - Q3_K example from the team's notes: 2 low bits in `qs`, 1 high bit in `hmask`, scales at 6 bit.
  - Dequantization happens in registers inside the matmul kernel, so the weights are never expanded in memory.
  - Fig. 2: one super-block, drawn small.
  - Sources: llama.cpp PR #1684 and `ggml-common.h`, cited as footnotes (fine for engineering sources).
- **I-quants and imatrix (0.1 p):** lattice codebooks over 8-weight groups, for ≤3 bit. The importance matrix weights the rounding error by squared activations. Kawrakow's remark that there is no gain above ~4 bit goes in as a footnote (PRs #4773, #4861).
- **Mixed precision (0.15 p):**
  - Per-tensor and per-layer bit allocation: S/M/L recipes, Unsloth Dynamic (UD) per-layer mixes, APEX MoE quants.
  - Attention, shared experts and early layers need more bits (QuantMoE-Bench, Li et al.).
  - Our finding: the output head is the most sensitive tensor per GiB, 4.6× FFN up+gate (E0) → §4.2.
- **Native low precision (0.05 p):** Inkling's experts are trained in NVFP4 from pretraining through RL (FP4 values, one E4M3 scale per 16), as opposed to post-training quantization.
  - Cite NVIDIA's NVFP4 pretraining paper (arXiv 2509.25149) and MX formats (Rouhani et al., arXiv 2310.10537); both are vendor-cited.
  - The 3090 has no FP4 tensor cores, so the gain is in memory and bandwidth only.

### 3.3 Further core techniques (0.65 p; ~130 words each; each ends with "→ §4.x" or "why not on our rig")
C1 (quantization in GGUF) is its own subsection, §3.2 above.
| # | Core | Why core | Link to practice |
|---|---|---|---|
| C2 | **Hybrid linear attention: Gated DeltaNet** (Qwen3.8) | constant-size recurrent state in 48 of 64 layers (≈ 144 MiB in total, independent of context); KV only in 16 → 106K context in 24 GB | → §4.2 (context capacity). Caveat: no prefix rollback, so caching and speculation need replay. Cite Gated DeltaNet (ICLR 2025, arXiv 2412.06464), delta-rule parallelism (NeurIPS 2024, 2406.06484), gated attention for the 16 attention layers (NeurIPS 2025, 2505.06708), GQA (2305.13245). The 3:1 layout has no paper: cite the HF card and the Qwen3-Next blog |
| C3 | **Speculative decoding with MTP heads** (Gloeckle et al., ICML 2024; MTP module as in DeepSeek-V3, 2412.19437; lossless verification per Leviathan et al., ICML 2023, and Chen et al. 2023) | largest speed lever we measured | → §4.3: 2.3× (E3a). Contrast: Inkling's DSpark block drafter (2607.05147, 2026 preprint) on DFlash (ICML 2026, 2602.06036) |
| C4 | **Adaptive expert routing: Top-P** (Huang et al., ACL 2024) + expert skipping (Lu et al., ACL 2024) | fewer experts for easy tokens | → §4.3: static top-k 8→4 on Inkling gives only +10 % for KLD 0.097 (E11), because its decode is not bound by expert bytes. Qwen is dense, so this does not apply |
| C5 | **Expert offloading with dynamic precision: MoE-APEX/HOBBIT** (+ llama.cpp expert LRU cache, cache-conditional routing) | how MoEs larger than VRAM run at all | → §4.1: why we do not use it. The 32 GB RAM limit makes the large MoEs that need offload lose on quality per second |
| C6 | **Looped depth** (Inkling: 12 of 24 layers run 3×) — *core-lite, optional* | more compute per stored byte: 3.4B active weights, 5.4B effective; explains Inkling's size/speed profile | → §4.3/§4.4 (48 layer visits bound the decode, E11). Cite Universal Transformers (ICLR 2019, 1807.03819) and Attention Residuals (2603.15031), both vendor-cited. Related: recurrent depth (NeurIPS 2025, 2502.05171), Relaxed Recursive Transformers (ICLR 2025, 2410.20672), Mixture-of-Recursions (NeurIPS 2025, 2507.10524) |

Paper sources for C2, C3 and C6 and the Inkling TLDR rows: `research_notes/Architektur Qwen3.8 und Inkling/architecture_techniques.md`. Each arXiv ID there was checked on its abs page.
- Inkling's attention for the TLDR table: sliding window 1,024 on 5 of 6 layers (same as Gemma 3, 2503.19786) and learned sinks (StreamingLLM, ICLR 2024, 2309.17453; gpt-oss card).
- Its fine-grained MoE: DeepSeekMoE, ACL 2024.
- Do **not** cite papers for qk-clip, log-scaling or the learned relative logits. They exist only in the llama.cpp code and the HF blog, and the nearest papers describe different operations. Mention them as implementation details in a footnote.

### 3.4 TLDR table (0.4 p, Tab. 1)
One row per technique, with columns: idea (≤ 12 words) | Size | Speed | Quality | intervention (training-free / calibration / fine-tune / pretraining) | availability (mainline / fork / research code) | ● or ○.
Rows from the team's corpus: TurboQuant / rotated KV quant, Quest, RetroInfer, MoBA, MLA, SpecExec, DiEP, MAPLE, cache-aware joint router, cache-conditional experts, Cacheable by Design (negative), MoE-Balance, Fiddler, s1 budget forcing, self-consistency, NoWait, QERA/EoRA low-rank compensation, dedicated Inkling engines (Strata and its successor Maya; ISTA-DASLab's GSQ-RCO 2–3-bit quants), plus the cores in one line each.
- This table answers the team's question "how does each method affect each dimension".
- If it is too long, keep 10 rows in the main text and move the rest to Appendix D.

Draft rows with our measurements (●):

| Technique | Size | Speed | Quality | Measured (EXPERIMENTS.md) |
|---|---|---|---|---|
| 4–5-bit K-quants, per-layer mix (UD-Q5_K_M) | 55.6 → 19.9 GB | ↑ (fewer bytes per token) | KLD 0.0021; same top token 98.3 % | E0 |
| Output head Q6_K → Q8_0 (ours) | +0.3 GB | ○ | KLD −8.6 % | E9 |
| KV q8/q8 with Hadamard rotation | KV 64 → 34 KiB/token | ○ | = f16 (4-bit V: +34 % KLD) | E3b |
| Low-rank error compensation | +830 MiB | ○ | ≤ −1.4 % KLD (noise) → negative | E2 |
| MTP n-max 5 (vs off / vs published n-max 2) | + draft KV | 2.32× / +21 % over n-max 2 | lossless | E3a |
| Fused KV dequant kernel (PR #31802) + CUDA graphs | −374 MiB | +16 % at long context | bit-identical | E7/E8 |
| MTP with vision | +710 MiB | 1.6–3.0× | lossless | V9/V9b |
| Static expert top-k 8 → 6 / 4 (Inkling) | ○ | +5 % / +10 % | KLD 0.023 / 0.097 | E11 |
| Self-consistency vote (3 attempts) | ○ | 2.5× time per task | 56 → 59/60 AIME (n.s.); Inkling 57 → 56 | E4d, I5 |
| NoWait (logit ban on 129 tokens) | ○ | −11 % time per task | 18 vs 17/20 (n.s.) | E12 |
| Budget forcing (30,720 tokens) | ○ | bounds the worst case | about half of the 20 hardest problems reach the cap, most still answered correctly | E4/E12 |

## 4 Practice: one RTX 3090 (1.9 p)

### 4.1 Setup and model choice (0.35 p)
- Rig: RTX 3090 24 GB, 5950X, 32 GB DDR4. The desktop shares the GPU (0.4–2.4 GB).
- llama.cpp b12819 plus upstream PRs; OpenAI-compatible gateway.
- **Model choice is a RAM question (the team's "Pointe"):**
  - The capable MoEs need offload, and 32 GB DDR4 at ~45 GB/s caps them below the dense 27B's quality per second (reports/Best model…).
  - With 64–128 GB the comparison could flip.
  - Refined by our result: a *small* MoE that fits entirely in VRAM (Inkling-2-Mini, 17.6 GB) answers an AIME problem in 0.72× the time of the dense 27B, with the same measured score (57 vs 56/60, number-correct scoring). Presented as a tie with trade-offs (team 2026-11-30); see the table in §4.4.
  - Wording: "Offloaded MoEs lose on a 32 GB host; a VRAM-resident small MoE ties the dense model on math and trades vote headroom and format discipline for time per task and context."
- Protocol, in short:
  - KLD at 16–32K depth against Q8_0.
  - Real-load fit test at 20K/80K. Short prompts miss run-time allocations (E1).
  - AIME 2024+2025 (60 problems) with paired McNemar tests and bootstrap CIs.
  - Time per task end to end.

### 4.2 Size and fidelity (0.35 p)
- Weights: E0 table, condensed (BF16 55.6 GB → UD-Q5_K_M 19.9 GB).
  - The mainline auto-allocation needs +8 % size to match Unsloth.
  - Our per-family mix B is dominated, so per-layer allocation matters.
- Head upgrade (E9): −8.6 % KLD for +0.3 GB. The cheapest fidelity gain found.
- KV (E3b): 8-bit K and V with rotation equal f16; 4-bit V is where the error comes from. *Contradicts the earlier note "KV compression not worth it".*
- Context capacity: Qwen 106K (hybrid attention, KV in 16 layers) vs Inkling 262K (SWA, 8 full-attention slots; E11).
- Negative result in one sentence: low-rank compensation (E2).

### 4.3 Speed (0.35 p)
- MTP n-max sweep (E3a): 2.32× vs off; the published n-max 2 leaves 21 % on the table.
- Kernel PR #31802 and probabilistic drafts (E7/E8): 97.4 tok/s vs C0 80.2 (+21 %) on the v2 weights. The Q8_0 head (E9) costs 4.8 %, so the shipped final decodes at 92.3 tok/s, +15 % over C0 (E15).
- Vision keeps MTP (V9/V9b): 1.6–3.0×, contrary to the build plan's assumption.
- Inkling: expert sparsity is not a lever (E11). The decode is bound by 48 layer visits, not by expert bytes.
- **A dedicated engine for Inkling, measured briefly** (E14; ~20 min, same file and same GPU):
  - **Maya** v1.1.84 (`github.com/alesha-pro/maya-inkling-mini`):
    - Decodes at 125–129 tok/s plain, against 73–76 for our llama.cpp build: 1.7×.
    - With DSpark on code it reaches 218 tok/s (2.9×, greedy). On prose the drafter gives no gain.
    - Cause, per its README: ~757 instead of ~7,350 kernel launches per token, one CUDA graph, and grouped expert reads for draft windows. This is the overhead E11 inferred and the verify cost behind I1.
    - Fidelity against llama.cpp with f16 KV: KLD 0.0017 with FP16 KV and 0.0027 with FP8 KV; our own q8_0 KV gives 0.0022.
  - **Strata** SQ-20 (lossless repack of the native NVFP4 weights): 67.8–94.0 tok/s in 4 community runs on an RTX 3090 (llm-bench.io), so about the speed of llama.cpp. Not measured by us.
### 4.4 Quality and time per task (0.45 p, Fig. 3)
- Fig. 3: AIME score (y) vs seconds per problem (x), with CIs.

| Point | AIME score | Seconds per problem | Source |
|---|---|---|---|
| Qwen single | 56/60 | 191 | E4d_fix |
| Qwen vote | 59/60 | 483 (2.5× single) | E4d_fix |
| Qwen + NoWait | 18 vs 17/20 on the hard subset | −11 % | E12 |
| Inkling single | 57/60 (strict 55) | 138 | I5 |
| Inkling vote | 56/60 (strict 53) | 272 | I5 |

- Scores count an answer as correct when its number is right; the strict lm-eval scores sit in a footnote (team decision, EXPERIMENTS E10).
- Message: test-time compute buys the last points for Qwen (vote +3, not resolved), but not for Inkling (−1 at 2× the time). Token efficiency (Inkling, NoWait) buys time.
- **Qwen vs Inkling is a tie** (team 2026-11-30). Neither score difference is resolved: single 56 vs 57, vote 59 vs 56 (p = 0.25). The paper shows the trade-offs instead of naming a winner.
  - Rule sentence: Inkling is 0.72× the time (CI 0.61–0.83), but non-inferiority within 5 points is borderline. The bootstrap gives a lower bound of −3.3, the Newcombe interval −5.6, and only 3 of 60 problems differ. So the comparison is undecided, and the shipped bundle stays Qwen.
  - Strict scoring widens the gap to 55 vs 56 and 53 vs 59. Of the 6 vote problems only Qwen solves, 3 are format losses and 3 are genuine misses (pentagon at the 30,720 cap, 735, 240).

| Trade-off (one RTX 3090) | Qwen3.8-27B (dense) | Inkling-2-Mini (MoE 8/128) | Source |
|---|---|---|---|
| AIME single: score, time per task | 56/60, 191 s | 57/60, 138 s (0.72×) | E4d, I5 |
| AIME vote ×3 | 59/60, 483 s | 56/60, 272 s | E4d, I5 |
| Thinking tokens per problem | 15.7K | 9.4K | I5 |
| Decode tok/s, short prompt | 92.3 (MTP n-max 5) | 66.8 (no drafter) | E15, I1 |
| Speculative decoding | MTP: 2.3× | DSpark drafter: 0.5× (slows it down) | E3a, I1 |
| Max context that fits | 106K (main) / 131K (fallback) | 262K | E1, E11 |
| Weights | 20.2 GB | 17.6 GB | bundle, I1 |
| Gain from voting | +3 (n.s.) | −1 at 2× the time | E4d, I5 |
| Format discipline (`\boxed{}` integer) | 0 of 120 answers off-format | 2–3 of 60 per run | I2, I5 |
| Coding (LiveCodeBench, optional run) | if run: pass@1, tokens per problem | same | MATRIX_PROTOCOL §0 |

### 4.5 An evaluation pitfall: stop strings inside the reasoning (0.3 p)
- Mechanism: the server matches client stop strings in the raw text, including the thinking block, so the answer comes back empty with `finish_reason: stop` (E13).
- Effect: 56/60 vs 32/60 on AIME for Qwen. The 32 is computed, not a separate run: of the 56 correct attempts (E4d, fix on), 24 had a stop string in their reasoning, and a server that applies stop strings there would have ended them with no answer. Exact for these 60 attempts; a fresh run without the fix samples new traces and would scatter around it. Model-dependent: 24 of 60 Qwen attempts vs 3 of 60 Inkling.
  - Wording: not "without the fix Qwen scores 32/60", but "24 of the 56 correct attempts would have ended with no answer".
  - The only real no-fix run, E4b (51/60), differs in cap (16K), build and weights; its AIME 2025 part has 0 empty answers where ~8 are expected. Open, reported as an outlier (EXPERIMENTS E4d, "E4b re-examined"). Limits or Appendix C.
  - McNemar p = 1.2·10⁻⁷ is on these computed pairs: it says 24:0 is no chance result within the same attempts, not that a rerun lands at 32. Use it with that qualifier or drop it.
- Prevalence: 1,482 of 3,858 lm-eval generation tasks send such strings.
- Minimal reproduction: 3/3 empty vs 3/3 correct.
- Known open issues and PRs in vLLM, SGLang and lm-eval; none in llama.cpp.
- Consequence: any comparison against a plain server needs the same stop handling, or the gain is partly a harness artefact. Our proxy does this (`bundle/stop_proxy.py`, Appendix E).
- Second, smaller pitfall (one or two sentences): lm-eval's AIME exact match rejects answers like `\boxed{m+n=371}` or `**Answer: 73**`. This costs Inkling 2–3 of 60 problems per run and Qwen none, which is larger than the gap the comparison has to resolve. We count the number and report the strict scores too (E10 I5).

### 4.6 Headline (0.1 p + Tab. 2)
- Tab. 2, the configuration ladder: C0 community default → + Q5 per-layer mix → + KV q8 → + MTP 5 → + kernel/graphs → + head Q8. Columns: GB, KLD, tok/s, context.
- No task-score comparison of C0 vs final: there is no matrix for this paper, so the ladder claims fidelity and speed only. Task quality comes from AIME for the shipped system (§4.4).

## 5 Discussion and conclusion (0.4 p)
- What transfers to other consumer rigs: measure KLD at depth, run real-load fit tests, report time per task, check stop handling.
- **The engine can matter more than the model** (one or two sentences):
  - At Maya's measured 129 tok/s (E14), Inkling would need roughly 75 s per AIME problem instead of 138 s. This is an estimate: 9.4K tokens per problem, no end-to-end run.
  - That would be more than twice as fast as Qwen (191 s), so the time side of the tie depends on the engine.
  - Decode speed and fidelity are measured (E14), the AIME time is not, so the paper states the time as an estimate.
- Limits:
  - one rig;
  - quality mostly from AIME (60 problems; ±7 points resolution);
  - coding from one optional LiveCodeBench run at most (Qwen vs Inkling), otherwise not measured;
  - no task scores for C0, so the gain over the community default is shown in fidelity and speed, not in answers;
  - BF16 cannot run, so there is no full-precision task baseline.
- Future work: the full benchmark matrix C0–C4 (protocol, proxy and freeze manifest prepared in `MATRIX_PROTOCOL.md`), larger RAM (offloaded MoEs, C5), per-token expert skipping as a kernel, an end-to-end AIME run with Maya (E14 measured decode speed and KLD only), Inkling coding evaluation if the optional run does not happen, upstream fix for stop strings.

## Appendix (not counted)
- **A. Criteria table and measurement protocol:**
  - the team's Table 1;
  - KLD setup with the `llama-perplexity` streaming patch;
  - the real-load fit test;
  - statistics (exact McNemar, bootstrap, the non-inferiority rule).
- **B. Engineering changes and bug fixes:**
  - llama.cpp patches: P2 slot order for batched votes, P5 q4_0 scale search (unused), perplexity streaming.
  - Adopted upstream changes: #31802, #32626.
  - Gateway: profiles, budget forcing + `close_thinking`, stop strings on content only, ESC vote with early stop, pool guard, `GW_LOGIT_BIAS`.
  - Failures found: the CUDA-graph OOM that short-prompt tests missed (E1); Inkling's `-kvu` SWA overflow that killed whole votes (I3); stop strings inside the reasoning (E13), with the upstream issue draft.
- **C. Full result tables** E0–E13 and per-problem AIME results.
- **D. Full TLDR table**, if it is cut in the main text.
- **E. Reproducibility:** versions and commits, bundle layout, commands.

## Differences from the team's current LaTeX draft (to fix while writing)
1. The Pareto definition uses T_dec. Switch it to time per task (see §2).
2. "Best = maximizes Q". Replace it with the decision-rule sentence.
3. "Qwen3.8-27B has KV in only 16 of 64 layers → KV compression not worth it". This is right about size but wrong about fidelity: 4-bit V costs +34 % KLD, and 8-bit KV is free (E3b).
4. Speed numbers: the community's 66 tok/s at n-max 2 is now 92.3 tok/s mean for the shipped system (branch kernel, n-max 5, probabilistic drafts, Q8_0 head; E15).
5. "MoEs do not pay off yet". True for MoEs that need offload. Refine it with Inkling, which fits in VRAM: it ties the dense model on AIME at 0.72× the time per task, with trade-offs (I5).
6. Two different "APEX" works in the taxonomy (see §3.1).
7. "Three Phases of Expert Routing" appears twice with different links (arXiv 2604.04230 and the ACM survey DOI). The second entry has the survey's DOI.
8. Inkling's active parameters: both numbers are right. 3.4B distinct active weights, 5.4B effective, because the loop runs 12 layers 3 times. Say both.
9. The draft cites arXiv 2608.30320 for Qwen3.8-27B's architecture. That paper is about Qwen3.8-**Flash-Next** (the ~125B MoE) and uses the 27B only as a baseline. For the 27B's hybrid layout, cite the HF model card and the Qwen3-Next blog. 2608.30320 fits where §4.1 argues against Flash-Next.

## Writing order (the team's plan) and review loop
Core (§3) → conclusion (§5) → practice (§4) → introduction and abstract. One chapter at a time, each sent for review. First draft target: around New Year.
