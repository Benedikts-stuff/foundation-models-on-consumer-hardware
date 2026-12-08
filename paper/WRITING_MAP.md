# Writing map: results mapped onto the paper structure

Companion to `paper/OUTLINE.md` (draft 1, 2026-11-30). The outline says what each section is for. This file says what goes into each paragraph, with the numbers and where they come from, so the sections can be written without reopening `EXPERIMENTS.md`.

- Pointers such as (E3b) refer to `EXPERIMENTS.md`; (MC) to `MODEL_CARDS.md`; (MP) to `MATRIX_PROTOCOL.md`; (AT) to `research_notes/…/architecture_techniques.md`.
- **[DECIDE]** marks a choice only the team can make. **[CHECK]** marks a number or claim that needs a second look before it is printed. **[PENDING]** marks a slot for the external coding run.
- Written 2026-12-01 from the repository state of that day. It does not replace the outline; where the two differ, the difference is listed in §0.

---

## 0 Before writing: framing and open points

### 0.1 The proposed framing, checked against the data

Proposed summary (team, 2026-12-01): "Qwen is slightly better on AIME and speed; Inkling has more context, integrated vision without a new profile, and uses fewer tokens."

| Claim | What the data says | Verdict | Wording that holds |
|---|---|---|---|
| Qwen slightly better on AIME | Single: 56 vs 57 (number scoring), 56 vs 55 (strict). Vote: 59 vs 56 (number), 59 vs 53 (strict). Only the strict vote gap is resolved (p = 0.031) (E10 I5) | Holds for the vote, not for single attempts | "Qwen has the higher ceiling with voting (59 vs 56/60); single attempts tie" |
| Qwen better on speed | Decode: 97.4 vs 66.8 tok/s (E8, I1). Time per problem: 191 vs 138 s, Inkling 0.72× (CI 0.61–0.83, resolved) (I5) | **Conflicts with the paper's own speed definition.** The decision rule measures speed as seconds per task, and there Inkling wins | "Qwen decodes faster (97 vs 67 tok/s); Inkling finishes sooner (138 vs 191 s) because it thinks 40 % fewer tokens" |
| Inkling has more context | Inkling: 262K loads, 155K prompt measured (E11). Qwen: 106K main, 131K fallback (E1, V). Qwen's 262K deep profile is in `profiles.json` but has no weights and was never fit-tested | Holds for what was measured | "At the settings we ship: 106K vs 262K". Do not write that Qwen cannot reach 262K |
| Inkling has integrated vision, no new profile | Both models load an mmproj in a separate vision profile (E10 setup; `profiles-inkling.json`). Inkling's vision profile keeps 131K and its speed (65.5 vs 66.8 tok/s, +775 MiB) (I1). Qwen's drops to 64K (V8, V9b) | **Not as stated** | "Inkling keeps full context and speed with vision loaded; Qwen's vision profile is limited to 64K" |
| Inkling uses fewer tokens | 9.4K vs 15.7K per problem, −40 % (I5) | Holds | as is |

**Suggested one-sentence thesis:** "On one RTX 3090 the dense Qwen3.8-27B and the VRAM-resident MoE Inkling-2-Mini tie on AIME; Qwen decodes faster and gains from voting, Inkling answers sooner, with fewer tokens and 2.5× the context."

### 0.2 Points to settle before the numbers go into print

1. **[DECIDE] The stop-string headline.** "56 vs 32/60" is a counterfactual computed from stop positions, not a measured run (E4d). The only real run without the fix (E4b, older build, 16K budget) does not match it on AIME 2025: 0 empty answers of 25, about 8 expected (E13). Options:
   - run 60 single attempts with stop strings passed through (about 3 h) and print the measured number;
   - or print "would have ended 24 of 60 attempts" and call it a counterfactual, with the 3/3 reproduction as the mechanism proof.
   - **Status 2026-12-08: decided, counterfactual.** paper.tex prints 24 of 60 measured attempts with a stop string in the reasoning, the 32/60 as a labelled counterfactual, the 3/3 reproduction as mechanism proof, and discloses the E4b mismatch. `fig_stop_strings` labels the bar "stop strings sent: counterfactual". A measured run (~3 h) stays optional.
2. **[CHECK] "Pareto-dominates the community default."** FINAL is 2.5 GB larger and has 106K instead of 131K context (E6). Under the paper's own definition (size and context capacity are axes) that is a trade, not dominance. Suggested: "faster (+21 %) and closer to the reference (−51 % KLD), for 2.5 GB more weights and 25K less context".
   - **Status 2026-12-08: fixed.** paper.tex (intro contribution 3) uses the trade wording; EXPERIMENTS.md E15 carries a correction note.
3. **[CHECK] The 97.4 tok/s figure belongs to UD-Q5_K_M, not to the shipped headQ8 file.** E8 measured it before the head splice (E9). README and MC pair it with 20.18 GB and KLD 0.00188. Either re-run the four prompts on the shipped file (minutes) or footnote it.
   - **Status 2026-12-08: fixed.** E15 measured the shipped file: 92.3 tok/s (+15 % over C0); v2 97.0 in the same session. paper.tex quotes 92.3 for "shipped"; the ladder table uses the E15 pair 97.0 / 92.3. The numbers sheet row below is superseded by E15.
4. **[DECIDE] Primary scorer.** The number-only scorer was chosen after the format losses were seen (E10). Recommended: print both scores side by side in the main table, not strict in a footnote.
5. **[CHECK] Do not motivate "KLD at depth" with "error grows with depth".** The log corrects this (step 22 side note): the 1K/4K/32K runs scored different text, so the repository does not show growth with depth. Motivate it with "we measure where long sessions operate".
6. **[DECIDE] τ_D.** The usability definition has a degradation bound. Either give it a number or say fidelity is reported, not thresholded (OUTLINE §2 "Open").
7. **[CHECK] Rig description.** All measurements are on a Ryzen 9 5950X without iGPU (E5, hardware note). The build plan's i9-11900K must not appear in the paper.
8. **[CHECK] Survey citations.** The errors found earlier still apply: VLA-Perf is a robotics paper; "Three Phases" has the survey's DOI; DiEP is NeurIPS 2025; the cache-conditional-experts paper is TMLR 2025; MoE-APEX and the APEX quants are different works (OUTLINE "Differences" 6, 7, 9).
   - **Status 2026-12-08: fixed in paper/writing/references.bib.** Roofline cite is now Yuan et al. 2024 (LLM Inference Unveiled, arXiv 2402.16363) instead of VLA-Perf; DiEP is @inproceedings NeurIPS 2025; cache-conditional experts is @article TMLR 2025; "Three Phases" has one entry with its arXiv ID; the two APEX works are separated in the text and in Tab. tldr-full.

### 0.3 What this map changes relative to `OUTLINE.md`

- §2 uses the five formal definitions from `taxonomy.tex` (Size, Speed, Quality, Usability, Pareto) with the two changes the outline asks for.
- §5.4 gets the corrected framing of 0.1.
- §5.6 becomes a lever table instead of a cumulative ladder, because the rungs were not measured under the same conditions (see §5.6 below).
- A slot for the external coding run is added in §5.4, §6 and the trade-off table.

---

## Numbers sheet (quote from here)

| Quantity | Value | Source |
|---|---|---|
| Rig | RTX 3090 24 GB, Ryzen 9 5950X (no iGPU), 32 GB DDR4; desktop holds 0.4–2.4 GB VRAM | E5 |
| Runtime | llama.cpp b12819 + upstream #32626 + PR #31802 + slot-order patch; commit 549697e69 | MP §6 |
| BF16 size | 55.6 GB | E0 |
| Shipped weights | UD-Q5_K_M with Q8_0 output head, 20.18 GB (−64 %) | E9, MC |
| Fallback weights | UD-Q4_K_XL, 17.66 GB (−68 %) | E0 |
| KLD@32K vs Q8_0, shipped / UD-Q5_K_M / UD-Q4_K_XL | 0.00188 / 0.00209 / 0.00383 | E9, E0 |
| Same top token, shipped | 98.5 % | E9 |
| Output-head sensitivity | 0.00372 KLD per GiB, 4.6× FFN up+gate | E0 |
| Head Q6_K → Q8_0 | −8.6 % KLD for +308 MB | E9 |
| KV q8/q8 vs f16 | 0.00206 vs 0.00209 (equal); 34 vs 64 KiB/token | E3b |
| KV q8/q4 | 0.00275, +34 % vs q8/q8 | E3b |
| Low-rank compensation | ≤ −1.4 % KLD for 830 MiB (noise) | E2 |
| MTP n-max 5 vs off | 84.2 vs 36.3 tok/s, 2.32× | E3a |
| MTP n-max 5 vs published n-max 2 | 84.2 vs 69.5 tok/s, +21 % | E3a |
| PR #31802 | −374 MiB VRAM; +16 % decode at 59K; bit-identical greedy output | E7 |
| Final decode (UD-Q5_K_M, see 0.2 item 3) | 97.4 tok/s short prompts, 95.6 at 59K | E8 |
| Final decode, shipped headQ8 file | 92.3 tok/s short prompts (v2 97.0 same session); +15 % vs C0 | E15 |
| Community default C0 | 80.2 tok/s, KLD 0.00387, 131K | E6 |
| Final vs C0 | +21 % decode, KLD −47 % (UD-Q5_K_M) or −51 % (headQ8) | E6, E9 |
| Peak VRAM, fidelity profile under load | 23,412 MiB | E8 |
| Vision + MTP | 1.6× / 3.0× decode at 20K / 40K; +710 MiB | V9b |
| Qwen AIME single | 56/60 (93.3 %, Wilson 84–97), 191 s, 15.7K tokens | E4d |
| Qwen AIME vote | 59/60 (98.3 %, Wilson 91–100), 483 s (2.5× single) | E4d |
| Vote vs single, Qwen | +3, McNemar p = 0.25 | E4d |
| Inkling AIME single | 57/60 number (95.0 %, Wilson 86–98), 55 strict; 138 s, 9.4K tokens | I5 |
| Inkling AIME vote | 56/60 number, 53 strict; 272 s | I5 |
| Inkling vs Qwen, time per problem | 0.72× (CI 0.61–0.83) | I5 |
| Inkling vs Qwen, single score | +1.7 points number scoring; Newcombe [−5.6, +9.6] | E10 |
| Inkling decode | 66.8 tok/s at 20K, 56.4 at 92K, no drafter | I1 |
| Inkling with DSpark drafter | 33.6 (probabilistic) / 51.6 (greedy) tok/s | I1 |
| Inkling 262K | 155K prompt: 750 tok/s prefill, 49.5 tok/s decode, 23,656 MiB | E11 |
| Inkling top-k 6 / 4 | +5 % / +10 % decode; KLD 0.023 / 0.097 | E11 |
| NoWait, 20 hard problems | tokens −14.8 % (CI −23.1 to −6.6), time −11.4 %, 18 vs 17 correct | E12 |
| Stop strings: Qwen attempts affected | 24 of 60 (Inkling 3 of 60 in I2, 2 of 60 in I5) | E4d, E13 |
| Stop strings: counterfactual score | 32/60 instead of 56/60, p = 1.2·10⁻⁷ | E4d |
| Stop strings: lm-eval tasks | 3,858 generation tasks with a stop list; 1,482 silent, 1,822 loud | E13 |
| Stop strings: reproduction | 3/3 empty with the list, 3/3 correct without | E13 |
| Format losses | Inkling 2–3 of 60 per run, Qwen 0 of 120 | I2, I5 |
| Blind coding test | quant B vs UD-Q4_K_XL: 240 vs 233 rubric points, 30/30 vs 29/30 hidden tests, n = 3, not significant | G3 |

---

## 1 Introduction (0.4 p, about 380 words)

**Message:** "best" on a consumer GPU is underdefined and under-measured; we define it, survey the levers, and measure them on one card.

- **P1, the question.** One 24 GB GPU with 32 GB RAM: which model and configuration is best, and which published techniques get it there?
- **P2, the gap.** Surveys target data-centre serving; consumer guidance is unmeasured folklore; few papers explain how GGUF stores and computes quantized weights. Cite the MoE inference survey as the nearest survey.
- **P3, contributions (three bullets).**
  1. A definition of "best" as Pareto optimality among usable configurations, with time per task as the speed axis (§2).
  2. A taxonomy sorted by what a technique acts on, with core techniques explained and the rest as one-line entries tagged by effect (§4).
  3. A measured study on one RTX 3090 (§5):
     - a configuration that is 21 % faster and has about half the KLD of the community default, at 2.5 GB more weights (see 0.2 item 2);
     - a dense 27B and a VRAM-resident MoE that tie on AIME with opposite profiles;
     - an evaluation pitfall, stop strings matched inside the reasoning, that affected 24 of 60 attempts (see 0.2 item 1).
- **Do not claim:** task-level gains over the community default (no C0 task scores), or anything about coding beyond the 3-task blind test.

## 2 What "best" means (0.5 p)

**Message:** usability is a filter, quality/speed/size are the axes, and speed is seconds per task.

Source text: `taxonomy.tex` §1 (five definitions), compressed to about 450 words.

- **P1.** Hardware target H, configuration c.
- **P2, Size.** S_weights, S_total(L_ctx), context capacity L_max. Example values to anchor it: 20.18 GB weights; 34 KiB of KV per token at q8_0; L_max 106K (E3b, E1).
- **P3, Speed.** Keep T_pref and T_dec, then add **time per task** T_task (wall clock, end to end) as the axis used for comparison. One-line reason with the example: Inkling decodes slower (68 vs 82 tok/s effective) but answers sooner (138 vs 191 s) (I5).
- **P4, Quality.** Fidelity D = KLD against Q8_0 at 16K–32K depth; task score Q. State why Q8_0: BF16 does not fit in 24 + 32 GB; Q8_0 vs BF16 is 0.0009 by a published table (E protocol).
- **P5, Usability.** Three constraints. Interactivity floor T_dec ≥ 20 tok/s. Bounded degradation: see 0.2 item 6.
- **P6, Pareto and the decision rule.** Pareto tuple (Q, T_task, S_total). Then the rule sentence from `EXPERIMENTS.md`: "A slower system must show a resolved quality lead, and a faster one must be shown non-inferior within 5 points."
- **Appendix A:** the criteria table with the Deployability tags.

## 3 Background: quantization and GGUF (0.7 p)

**Message:** what a 4–5-bit GGUF file actually stores, and why bytes per token set the decode speed.

- **P1, basics (0.2 p).** Block quantization w ≈ d·q; bits per weight including scales; batch-1 decode is memory-bound, so tok/s ≈ bandwidth ÷ bytes read per token. Own evidence for the roofline: dense Qwen without MTP decodes at 36.3 tok/s (E3a). Counter-evidence to mention in one clause: Inkling is *not* byte-bound (E11). **[CHECK]** cite a roofline source that is about LLM decoding; VLA-Perf is about robot models.
- **P2, K-quants (0.2 p).** 256-weight super-blocks, quantized sub-block scales, dequantization inside the matmul kernel. Fig. 1: one super-block. Sources: llama.cpp PR #1684, `ggml-common.h`.
- **P3, I-quants and imatrix (0.1 p).** Codebooks for ≤ 3 bit; importance matrix weights the rounding error (PRs #4773, #4861). Our imatrix: 601 chunks × 512 tokens of template-rendered traces (E0).
- **P4, mixed precision (0.15 p).** Per-layer mixes (Unsloth UD) beat our per-family mix: 0.00209 vs 0.00280 at the same size; mainline `--target-size` needs +8 % size (E0). Forward pointer: the output head is the most sensitive tensor per GiB (→ §5.2).
- **P5, native low precision (0.05 p).** Inkling's experts are trained in NVFP4; the 3090 has no FP4 hardware, so the gain is memory only (AT; cite 2509.25149, 2310.10537).

## 4 Survey (1.6 p)

### 4.1 Taxonomy (0.4 p, Fig. 2)

**Message:** one sorting principle (what is acted on), so each technique has one home.

- Figure source: `taxonomy.tex` (forest tree). Apply the outline's edits:
  - add 4.3 **Test-time compute** (budget forcing, self-consistency voting, NoWait);
  - add the model-native techniques tagged [pretraining]: hybrid linear attention (Gated DeltaNet), sliding window + sinks, looped layers (new 1.3 Parameter reuse), native NVFP4, MTP heads, block drafter;
  - mark leaves ● measured in §5 and ○ discussed only;
  - rename the two APEX entries so they cannot be confused.
- Text: three sentences. Level 1 = object, Level 2 = mechanism, tags = intervention cost. One sentence on scope (no distillation, no input-context methods) and one on the MoE skew of branches 3 and 5.

### 4.2 Core techniques (0.8 p, about 130 words each)

Each paragraph: idea → why it matters on 24 GB → pointer to §5 or "why not on our rig".

| # | Paragraph | Facts to use | Ends with |
|---|---|---|---|
| C1 | Quantization in GGUF | covered in §3; one bridging sentence only | → §5.2 |
| C2 | Hybrid linear attention (Gated DeltaNet) | 48 of 64 layers keep a fixed state, about 144 MiB in total, independent of context; KV only in 16 layers, 64 KiB/token at f16 (AT). Caveat: recurrent state has no cheap prefix rollback, which is why prompt caching needs checkpoints (log G1: passes on mainline with `--ctx-checkpoints 32`). Cites: 2412.06464, 2406.06484, 2505.06708, 2305.13245; layout from the HF card | → §5.2 context capacity |
| C3 | Speculative decoding with MTP heads | lossless verification (Leviathan 2023; Chen 2023); MTP head (Gloeckle 2024); probabilistic drafting keeps the distribution (E7). Contrast: Inkling's DSpark block drafter (2607.05147, 2602.06036) | → §5.3: 2.32×; drafter slows the MoE |
| C4 | Adaptive expert routing | Top-P routing (Huang 2024, needs training); expert skipping (Lu 2024) | → §5.3: static top-k 8→4 gives +10 % for KLD 0.097 |
| C5 | Expert offloading with dynamic precision | MoE-APEX/HOBBIT, expert LRU cache, cache-conditional routing | → §5.1: not used; with 32 GB RAM the offloaded MoEs lose. **[CHECK]** this rests on vendor scores and community speed reports, not on our measurements. Say so |
| C6 | Looped depth (optional) | 12 of 24 layers run 3×: 3.4B distinct, 5.4B effective active parameters, 48 layer visits (AT, MC) | → §5.3: decode bound by layer visits |

### 4.3 TLDR table (0.4 p, Tab. 1)

Columns: technique | idea (≤ 12 words) | Size | Speed | Quality | intervention | availability | ●/○.

- Measured rows (●): copy from OUTLINE §4.3 "Draft rows with our measurements"; all eleven rows are backed by the numbers sheet.
- Discussed rows (○), one line each: TurboQuant, Quest, RetroInfer, MoBA, MLA, SpecExec, DiEP, MAPLE, cache-aware joint router, cache-conditional experts, Cacheable by Design (negative), MoE-Balance, Fiddler.
- If space is short: keep the ● rows and five ○ rows in the main text, the rest in Appendix D.

## 5 Practice: one RTX 3090 (1.9 p)

### 5.1 Setup and model choice (0.35 p)

**Message:** on a 32 GB host the choice is between models that fit in VRAM.

- **P1, rig and stack.** Numbers sheet rows 1–2. The desktop shares the card, so the launcher picks weights by free VRAM: main ≤ 700 MiB taken, else fallback (E1, E9).
- **P2, protocol (four items, one sentence each).** KLD at 16K–32K against Q8_0; real-load fit test with 20K and 80K prompts, because a short-prompt test missed a run-time CUDA-graph allocation and crashed a live session (E1); AIME 2024+2025, 60 problems, paired exact McNemar and Newcombe intervals; time per task end to end.
- **P3, model choice.** Offloaded MoEs are out on this host (C5 caveat above). A small MoE that fits entirely in VRAM is the real challenger → §5.4.
- Sources: E1, E5, MP §4.

### 5.2 Size and fidelity (0.35 p)

**Message:** the cheap fidelity gains are in the head and the KV values, not in a custom allocation.

- **P1, weights.** 55.6 → 19.9 GB at KLD 0.00209; UD-Q4_K_XL 17.66 GB at 0.00383. Our per-family mix B is dominated (0.00280); mainline auto-allocation needs +8 % (E0).
- **P2, head.** Most sensitive family per GiB (4.6× FFN). Raising only the head to Q8_0: −8.6 % KLD for +308 MB, 98.5 % same top token (E0, E9). This is the one change of ours that beats the best public quant.
- **P3, KV cache.** q8/q8 with rotation equals f16 (0.00206 vs 0.00209) at 34 instead of 64 KiB/token; 4-bit values cost +34 %. In fidelity per GiB it is the cheapest upgrade: −25 % KLD for about 0.8 GiB, against −45 % for 2.2 GB from Q4 to Q5 weights (E3b).
- **P4, context capacity.** 106K (Qwen, shipped settings) vs 262K (Inkling, 155K prompt measured). Wording per 0.1.
- **P5, negative result, one sentence.** Low-rank error compensation: ≤ −1.4 % for 830 MiB; the residual error is close to full rank (E2).
- Optional small table: the E0 results table, four rows (Q8_0, UD-Q5_K_M, headQ8, UD-Q4_K_XL).

### 5.3 Speed (0.35 p)

**Message:** draft length and one kernel PR are worth more than any byte saving; speculation helps the dense model and hurts the MoE.

- **P1, MTP sweep.** off 36.3 → n-max 2 69.5 → n-max 5 84.2 tok/s; acceptance 77 % → 55 %; prose is the worst case (E3a). Small inline figure or one sentence.
- **P2, kernel and drafts.** PR #31802: −374 MiB, +16 % at 59K, bit-identical; this frees room for CUDA graphs at 106K. Probabilistic drafting is lossless and lifts depth speed. Final 97.4 tok/s vs 80.2 (E7, E8). See 0.2 item 3.
- **P3, vision keeps MTP.** 1.6–3.0×, +710 MiB (V9b).
- **P4, the MoE behaves differently.** DSpark drafter: 61 % of drafts accepted, yet decode halves (33.6–51.6 vs 66.8 tok/s), because verified draft tokens route to different experts (I1; cite Saxena 2025). Fewer experts: +10 % at k = 4 where a byte-bound model predicts +35 % (E11).

### 5.4 Quality and time per task (0.45 p, Fig. 3)

**Message:** the two models tie on AIME with opposite profiles; voting helps only the dense one; token efficiency buys time.

- **Fig. 3 data** (x = seconds per problem, y = AIME correct of 60, Wilson 95 % bars):

  | Point | x | y (number scoring) | y strict | Wilson 95 % (number) |
  |---|---|---|---|---|
  | Qwen single | 191 | 56 | 56 | 84.1–97.4 % |
  | Qwen vote | 483 | 59 | 59 | 91.1–99.7 % |
  | Inkling single | 138 | 57 | 55 | 86.3–98.3 % |
  | Inkling vote | 272 | 56 | 53 | 84.1–97.4 % |

- **P1, single attempts.** 56 vs 57; Inkling 0.72× the time with 40 % fewer tokens. Non-inferiority within 5 points is borderline (Newcombe lower bound −5.6), so the comparison is undecided (E10).
- **P2, voting.** Qwen +3 at 2.5× the time (p = 0.25). Inkling −1 at 2× the time. One sentence on why: Qwen's errors are scattered across attempts, three of Inkling's vote losses are genuine misses (I5).
- **P3, token efficiency.** NoWait on the 20 hardest problems: −14.8 % tokens, −11.4 % time, no loss visible (18 vs 17); the saving sits on problems that finish under the budget (E12). Budget forcing bounds the worst case: 10–12 of the 20 hardest reach the 30,720 cap and most still answer correctly (E12).
- **P4, limits of this evidence.** AIME is near the ceiling for both, so 60 problems resolve about ±7 points; voting may matter more on harder sets. Say this in the same paragraph as the vote result.
- **Trade-off table** (copy from OUTLINE §5.4, with these edits):
  - split the AIME rows into "number / strict";
  - vision row: "64K with vision loaded" vs "131K with vision loaded, same speed";
  - context row: add "(shipped settings)";
  - last row **[PENDING]**: coding, external run. Columns to fill: benchmark and subset, resolved/pass rate per model, paired interval, tokens per task, format failures.
- **Blind coding test, one sentence.** Two quants of Qwen on three tasks: 240 vs 233 rubric points, each pair decided by one logic bug, so run-to-run variance is as large as the difference (G3). Use it to motivate the external run, not as a result.

### 5.5 Evaluation pitfalls (0.3 p)

**Message:** a harness default can move a thinking model's score more than any optimization here.

- **P1, mechanism.** lm-eval's AIME tasks send `until: ["Question:", …]`; llama-server matches stop strings in the raw output including the thinking block; the request ends with `finish_reason: stop` and empty content (E13, code references there).
- **P2, effect.** 24 of 60 Qwen attempts contain "Question:" in the reasoning, at a median of 67 % of the trace; all 24 are correct with the fix. Counterfactual 32/60 (see 0.2 item 1). Model-dependent: 2–3 of 60 for Inkling.
- **P3, reach.** 1,482 of 3,858 lm-eval generation tasks send label-like stop strings (silent case); GSM8K, MATH, MMLU-Pro among them; GPQA Diamond CoT zero-shot is not affected. Shortcut to disclose: fixed string list, not measured per task.
- **P4, status.** Open issues and PRs in vLLM, SGLang, lm-eval; none found in llama.cpp (E13 table). Minimal reproduction 3/3.
- **P5, second pitfall, two sentences.** Strict exact match rejects `\boxed{m+n=371}`: Inkling loses 2–3 of 60, Qwen none; larger than the gap being compared.
- Appendix E: `bundle/stop_proxy.py`.

### 5.6 Headline table (0.1 p + Tab. 2)

The rungs were measured under different conditions (E3a on the pinned build with graphs off; E6 C0 with graphs on; E8 on the branch). A cumulative ladder would mix them. Use two parts instead.

**Tab. 2a, three configurations, same four prompts (E6, E8, E9):**

| Configuration | Weights | KV K/V | MTP | Context | Decode tok/s | Mean KLD | Same top |
|---|---|---|---|---|---|---|---|
| C0 community default | UD-Q4_K_XL 17.66 GB | q8/q8 | n-max 2 | 131K | 80.2 | 0.00387 | 97.87 % |
| Build-plan configuration | UD-Q4_K_XL | q8/q4 | n-max 2 | 131K | 85.2 | 0.00452 | 97.66 % |
| Shipped | Q5_K_M + Q8 head 20.18 GB | q8/q8 | n-max 5, probabilistic | 106K | 97.4 **[CHECK 0.2-3]** | 0.00188 | 98.53 % |

**Tab. 2b, isolated effect of each lever:** the ● rows of Tab. 1. If Tab. 1 is in the main text, Tab. 2b is not needed.

One sentence under the table: no task scores for C0, so the gain is shown in fidelity and speed only.

## 6 Discussion and conclusion (0.4 p)

- **P1, what transfers.** Four habits: measure KLD at the depth you operate; fit-test under real load; report time per task; check stop handling.
- **P2, what did not work, and why that is useful.** Own mixed-precision allocation, low-rank compensation, expert reduction, drafter on the MoE, NoWait under the threshold. One clause each.
- **P3, limits.**
  - one rig, one desktop sharing the card;
  - quality from AIME only, 60 problems, near the ceiling;
  - coding: **[PENDING]** external run, else only the 3-task blind test;
  - no C0 task scores and no BF16 baseline;
  - the scorer and the interval method were chosen after seeing the data (disclosed);
  - single runs for most speed numbers, ±10 % at depth (E8).
- **P4, future work.** The benchmark matrix (MP §1–§7); hosts with more RAM (offloaded MoEs); per-token expert skipping; the upstream stop-string fix (`experiments/E13_upstream_issue_draft.md`).

## Appendix map

| Appendix | Content | Source |
|---|---|---|
| A | Criteria table; KLD protocol and the perplexity streaming patch; fit test; statistics | `taxonomy.tex`, `quant/PATCH_perplexity_streaming.md`, MP §4 |
| B | Engineering changes and fixes | MC "Fixes" tables for both models; E9 P1–P5 |
| C | Full tables E0–E13, per-problem AIME results | `experiments/results/*_summary.json` |
| D | Full TLDR table | OUTLINE §4.3 |
| E | Reproducibility: commits, hashes, flags, bundle layout | MP §6–§7, `llama.cpp-patches/README.md` |

---

## Slot for the external coding run

What the paper needs from it, whichever benchmark is used:

- **Same serving path as AIME.** Gateway or `stop_proxy.py` in front of the server, the same thinking budget (30,720 + 8,192), model-card sampling, single attempt (MP §0).
- **Non-streamed requests.** The stop rule and `close_thinking()` do not cover streamed answers (bundle README). An agentic SWE harness usually streams and uses tools: check this on CPU before spending GPU hours.
- **Record tokens, not only seconds.** Seconds on another GPU do not compare with the rig. Report thinking and answer tokens per task and estimate rig time from the measured effective rates (82.2 and 68.0 tok/s), labelled as an estimate.
- **Context.** Agent trajectories can exceed 106K. Log how many Qwen tasks hit the limit; this is where Inkling's 262K could show.
- **Pairing and statistics.** Same task IDs for both models, fixed and recorded before the first run; exact McNemar and Newcombe interval (MP §4).
- **Format failures** counted separately (no patch or no code block), as the analogue of the AIME format losses.
- **Where it lands:** trade-off table last row; one paragraph in §5.4; the coding limit in §6 is removed or narrowed; abstract and contribution 3 get one clause.
