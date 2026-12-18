# Draft 1 report: "Best on a Budget" (2026-12-12)

Companion to `paper.tex`. It records what the first full draft claims, where each claim is backed, what moved to the appendix, and what is still open. Experiment ids refer to `EXPERIMENTS.md`.

## 1 Claim, route, headline numbers

- **Claim.** On one RTX 3090, a handful of choices taken from published work decide how good a model is in use, and the same technique can help one model and hurt another, because only the dense model is bound by its bytes per token.
- **Paper type and route.** Empirical study with a recipe (skill route L3): the decision at stake → what exists and what is missing → the question and the study → the results.
- **Tension.** Open question: papers report gains on their own models and hardware; what does one user gain on one card?
- **Thread through the paper.** Bytes are the common currency (§3 intro). §3 follows the taxonomy from parameters to system. §4.3 tests the byte model: it holds for the dense model (36.3 of 47 tok/s) and fails for the looped mixture-of-experts model (drafter 0.5×, fewer experts +10 % instead of +35 %, another engine 1.7×).
- **Closest work.** Yuan et al. 2024 (survey with roofline model) and Liu et al. 2026 (MoE inference survey). Difference: one consumer card, one definition of best, techniques sorted by what a user can apply to an existing checkpoint, and measured.
- **Headline numbers.** +15 % decode and −51 % KLD against the common settings (E15, E9); 56 vs 57 of 60 on AIME at 0.72× the time (E4d, I5); 24 of 60 attempts with a stop string in the reasoning (E4d, E13).

## 2 Length

| Part | Words | Note |
|---|---|---|
| §1 Introduction | 448 | contributions in prose, one sentence per section |
| former §2 What "Best" Means | 0 | dissolved on 2026-12-17 (§28); its parts stand where they are used |
| Survey intro, Taxonomy, GGUF | 819 | as agreed, except the shorter caption of Fig. 1, one clause in §3.1 and the last sentence of §3.2 (see §11) |
| Survey, the six other blocks | 1,548 | new, 150 to 300 words per block; with the mathematical core of each technique since 2026-12-16 (§26) |
| Practice | 1,691 | new; since 2026-12-16 with the fidelity reference in §4.2 and the test and interval in §4.4 |
| Discussion and Conclusion | 327 | new; opens with the answer to the title question since 2026-12-16 |
| Main text | 4,835 | 5.93 pages in the test build, measured from the Introduction heading to the References heading |

Floats in the main text: Fig. 1 (taxonomy), Fig. 2 (Q3_K), Tab. 1 (measured effects), Fig. 3 (AIME score against time), Tab. 2 (trade-offs), Tab. 3 (configurations). The margin to 6 pages is about one line since 2026-12-16 (see §24). If the text grows, the first candidates to move are the third paragraph of §3.6 (SpecExec) and the Maya sentences of §4.3.

## 3 What moved to the appendix

| Content | Now in |
|---|---|
| `fig_speculation`, `fig_stop_strings`, `fig_configs`, `fig_expert_topk`, `fig_inkling_engines` | Appendix C (with all other result figures) |
| Decode protocol, KLD tool patch, fit test and launcher, sampling, statistics and the two choices made after the data | Appendix A |
| All fixes in the serving path (vote, slot order, shared pool, thinking budget, Inkling's block format) | Appendix B, Tab. 5 |
| Mix A, automatic allocation, low-rank numbers, all KV combinations | Appendix C.1 |
| Depth speed, vision with MTP, all Inkling runs, six-attempt vote, Maya fidelity | Appendix C.2 |
| Strict scores with all paired comparisons, second Inkling run, NoWait details | Appendix C.3 |
| lm-eval scan, upstream status, the early run that does not match | Appendix C.4 |
| Patches, build, file sizes, gateway | Appendix E |

Not in the paper at all: the blind coding test G3 (3 tasks), the benchmark matrix C0 to C4, Strata SQ-20, the Reddit reports, Qwen4-35B-A3B.

## 4 Claim map

| Claim in the paper | Evidence | Wording used |
|---|---|---|
| Shipped configuration: +15 % decode, −51 % KLD against the common settings | E6, E15, E9; Tab. 3 | "for 2.5 GB more weights and 25K tokens less context"; "a trade and not a dominance"; no task-level claim |
| The two models tie on AIME | E4d, I5; Fig. 3, Tab. 2, Tab. 11 | "tie"; "undecided" by the rule of §2; no winner |
| Time per task 0.72× for Inkling | I5, CI 0.61 to 0.83 | stated as resolved |
| Voting helps only the dense model | E4d, I5 | "a gain that 60 problems do not resolve" |
| Byte model holds for the dense model | E3a; 936 GB/s ÷ 19.9 GB = 47 tok/s is our arithmetic | "about three quarters of" |
| Drafter halves the MoE's speed | I1, with Saxena et al. 2025 as the cause | measured for llama.cpp only; Maya on code 218 tok/s (greedy) |
| Kernel launches explain the gap between engines | E14 speed measured; launch counts are Maya's own account | "by its own account" |
| Stop strings: 24 of 60 attempts, 32 instead of 56 | E4d logged positions, E13 reproduction 3/3 | counterfactual: "would be", "We compute this number … and did not run it"; the early run that does not match is disclosed |
| Head costs 4.8 % speed because the drafter reads it again | E15 | "probably" (not checked) |
| Offloaded MoEs are out on this host | file sizes only (E9 P6) | "the smallest quantized file we found"; no speed or quality claim |

## 5 Open points

**[CHECK]**
1. SpecExec: resolved on 2026-12-16. "10.6× on an RTX 3090" is in Table 3 of the paper, and §3.6 now uses it instead of the abstract's 4 to 6 tok/s for 50B+ models (see §24).
2. "Cacheable by Design?": resolved on 2026-12-16. Static pinning 59.2 % and Belady 79.1 % are in Table 3 of the paper; still left out for length. The paper uses 13.4 % → 66 % (LRU). The sentence on router training was wrong in two points and is corrected (see §25).
3. Cache-conditional experts: "> 50 % fewer misses, < 0.1 % accuracy loss" is not in the abstract. Left out; the paper uses "twofold speed-up on mobile devices".
4. MoE-APEX 1.34 to 9.75× and MoE-Balance (1.6×, > 5 tok/s on an RTX 3090): taken from our notes, not re-checked against the papers.
5. Maya's kernel-launch counts (757 against 7,350): from its README, not measured.
6. New bib entries for model cards and tools: organization names ("Thinking Machines", "Unsloth AI", "alesha-pro") and titles are the repository names.
7. The repository URL in Appendix E, and whether it is public.
8. A citation for the 125B model in §4.1 (arXiv 2608.30320, note 9 in the header of `paper.tex`) is still missing.

**[DECIDE]**
1. Decided 2026-12-12: contributions stay as prose.
2. Decided 2026-12-12: Qwen4-35B-A3B has one sentence in §5 (released on 4 December 2026, after the last measurement, E15, on 3 December).
3. `\raggedbottom` is kept, so columns are not stretched. Delete the line for the template default.
5. New in the review pass: §4.6 is titled "The Shipped Configuration" instead of "Headline". Say so if the old title should stay.
4. Three earlier [DECIDE] comments at the end of §2 are implemented as written there.

## 6 Differences from the project documents found while writing

- E0 says mix B has a "25 % higher KLD" than UD-Q5_K_M. 0.00280 / 0.00209 = 1.34, so B is 34 % higher (the public file is 25 % lower). The paper says 34 %.
- The earlier §3.7 note "+10 % with MTP" for llama.cpp issue 29949 mixed up two numbers: 65.3 against 59.6 tok/s is tensor split against layer split. With MTP the issue reports 44.8 against 37.2 tok/s. The paper quotes only 9.7 → 37 tok/s.
- The old trade-off table called 66.8 tok/s for Inkling a "short prompt" speed; it is the decode after a 20K prompt (I1). The paper compares the rates during AIME instead (82 against 68 tok/s, same protocol).
- E12 gives two counts for problems at the thinking budget (12 of 20 in the design, 10 of 20 in the result table). The paper says "about half".

## 7 Linter summary (`bestpaper-writing`)

State after the review pass:

- `check_draft.py`: 0 errors. Abstract: 1 warning (more numbers than award abstracts). Introduction: 4 warnings: numbers; colons (the count includes the `sec:` labels of three `\ref`s); contrasts (0.13 of the sentences against 0.083); and "implementation detail" for the GGUF sentence, which is intended because the format is a subject of the paper.
- `check_figures.py`: 0 errors, 1 warning (15 figures in total; 12 of them are in the appendix).
- Own checks: no parentheses in running text except three section pointers; no dashes; no sentence starts with a symbol; every caption opens with its takeaway; every figure has a `\Description`.

## 8 Notes on limitations (in §5)

One machine and two models; AIME only, 60 problems near the ceiling; coding not measured; scorer and interval method chosen after the data; most speed numbers are single runs. Not repeated in §5, because §2 and §4.6 already say it: no task scores for the community default, and the 16-bit weights cannot run.

## 9 Review pass (2026-12-12, after the first draft)

The whole text was read again for logic, thread, style (Knuth's rules), length and correctness. Changes, by kind:

**Logic**
1. Introduction, gap paragraph: "few texts explain how GGUF stores a 3-bit weight" stood in a list of reasons why gains are hard to find. It is a gap of its own and now a sentence of its own.
2. §4.4 said "Voting helps only the dense model". Under the rule of §2 a slower configuration wins only with a resolved lead, and 56 → 59 has p = 0.25. Now: "Voting does not pay off under this rule"; the caption of Fig. 3 follows.
3. §4.4 called 56 against 57 a tie although Inkling-2-Mini is ahead on every axis by the measured values. One sentence now says why that lead does not count (one problem of 60).
4. §4.5: "This happened in 24 of the 60 attempts" read as if 24 answers had been lost in that run. Now: in the run with the fix, 24 attempts write the stop string and go on to a correct answer.
5. §4.5: the scoring by number was stated in captions only. The text now states it, with its reason.
6. §4.2: the same result appeared twice (+34 % KLD and "a quarter of the total error"), and "the cheapest fidelity on the card" does not hold against the head upgrade (about 28 % per GB against about 30 %). Both are gone; the low-rank result moved to the paragraph on weights.
7. §4.3: 66.8 and 73 to 76 tok/s for llama.cpp looked inconsistent; "with short prompts" is added. The kernel-launch explanation is worded as likely ("appears to"), and Maya's own launch counts moved to Appendix C.2.
8. §3.1 promised "one such core technique each"; the blocks explain two to four. Now "these core techniques".
9. §4.1 now says why 66 GB cannot load (more than card and host together).

**Thread**
10. One name for the baseline: "community default" (C0 in the figures), defined in §4.1 and used in the abstract, §1, §4.3, §4.6, Tab. 3 and the appendix. "Common settings" and "published setting" are gone.
11. "Shipped configuration" is introduced where it is first described (§4.3); Appendix C says that the figures label it "final".
12. The floor of 20 tok/s from §2 was defined and never used. §3.8 now closes the survey with it (of the reported speeds for offloaded models, only 37 tok/s passes) and hands over to §4.
13. §3.6 ties speculative decoding to the byte currency: one read of the weights yields several tokens.
14. §5 reordered: what we learned, then limits and next steps (with Qwen4), then the four habits as the last paragraph.
15. §4.6 is now titled "The Shipped Configuration" (was "Headline"; the label is unchanged).

**Style (Knuth)**
16. KLD was used without introduction; Definition 2.3 now says "KL divergence, KLD for short".
17. Dangling or ambiguous attachments fixed in §3.3, §3.5, §4.2 and Appendix A.
18. Small counts are written as words in Appendix C.
19. ", so" was the main causal connector (five times in §3.4 alone); varied.
20. AIME is glossed at first use; Tab. 1 uses the terms of the text ("drafted tokens", "8-bit KV cache").

**Length**
21. The additions were paid for by moving to the appendix: the Tab. 1 row "MTP with vision" (no leaf of the taxonomy), the Tab. 3 row with 4-bit values, the checkpoint caveat of §3.4, the acceptance rates of the MTP sweep, the upstream status of the stop-string fixes and Maya's launch counts. The caption of Fig. 1 lost the sentence that §3.1 repeats.

**Correctness**
22. Every number of the paper was checked again by script against the project documents; the result is listed under "Checks on the final file" below.
23. New reference `qwen2026qwen4` (model card). [CHECK] its URL and the release date in the entry.
24. §3.5: "a router that …, which scores 0.7 % higher" gave the score to the router; now "Their model scores …". §4.4: "lower by a factor of 0.72" can be read two ways; now "needs 0.72 times the time per task", as in the abstract.
25. Kept as in E14: "roughly 75 s" for an AIME problem in Maya. The plain division 9,365 / 129 gives 73 s; E14 rounds up for the prefill. Change it to 73 s if the sentence should match the division.

**Checks on the final file**
- Build from scratch: bibtex 0, pdflatex 0, 14 pages, no overfull box, no undefined reference or citation, 29 BibTeX warnings for missing fields in conference entries (as before).
- Length: 4,722 words, 5.93 pages of main text.
- Numbers: 879 checked by script against the project documents; 848 occur there as written, 12 as rounded forms. The other 19 are the eight sensitivities in units of one thousandth, 554 = 3,858 − 1,482 − 1,822, 1.68 = 217.6 / 129.4, 0.00378 for 0.003780, and seven literature values of Appendix D that were already in the committed table.
- Style: three parentheses in running text, all section pointers; no dashes; no sentence starts with a symbol or a digit; 15 of 15 figures have a `\Description`; all 29 captions open with a bold takeaway; every float label is referenced; all 47 cited keys are in `references.bib`.

## 10 Second pass: plain words (2026-12-13)

Aim of the pass: no reader should have to look up an unusual word. The whole text was read once more. Structure, argument, numbers and figures are unchanged; §3.2 is untouched.

**Rule set by the team during this pass:** general ML jargon is fine and needs neither a paraphrase nor a gloss (harness, checkpoint, KV cache, LRU cache, kernel, sweep, mixture of experts, stop string). Only names that belong to llama.cpp, CUDA or this project are explained, and rare everyday words are avoided. A first version of this pass had replaced "harness" and "checkpoint" and had added glosses for such terms; all of that is taken back.

**Plainer everyday words**

| Before | Now | Where |
|---|---|---|
| uses this slack | puts them to use | §3.6 |
| need not | does not have to | §3.6, §3.8 |
| the floor of 20 tok/s | the minimum of 20 tok/s | §3.8 |
| that both models nearly exhaust | of which both models solve almost all | §5 |
| a trade and not a dominance | neither configuration is better on every axis, so the choice is a trade | §4.6 |
| carry the speed, carry the fidelity | account for | caption of Tab. 1 |
| scores every batch at once | as soon as, or as, it is computed | App. A, B, E |
| such label-like ones | labels of this kind | §4.5 |

**One word for one thing**

| Before | Now | Where |
|---|---|---|
| bound by | limited by | §3.5, §4.3, §5, one caption. The opening of §3 already said "limited by" |
| caps, the cap, bounds | limits to a budget, the budget, limits | §4.4, Tab. 1. The text calls it the thinking budget |
| prob., probabilistic drafts | sampled drafts | Tab. 1. The text already said "sampled" |
| + draft KV | + KV cache of the drafter | Tab. 1 |

**Wording that could be misread**

- §3.7: "loses more than the 1 % of perplexity" read as if perplexity fell. Now "the perplexity rises by more than the 1 % set as the limit in advance".
- §3.7 and §3.8: "the GPU graph" was our shorthand. Now "on the GPU, inside the compute graph", and §3.8 refers to "the proposal for llama.cpp".
- §3 opening: "the cache" is now "the KV cache".
- App. B: "a larger memory budget" was the context of each attempt, 40K instead of 32K tokens (log step 69). Now "more context".
- App. C.3: "losses of format" is now "the right number in a format that strict scoring rejects".

**Names of llama.cpp, CUDA and this project, explained at first use**

- Q8_0 as "the 8-bit file of the same model, named Q8_0", and "original 16-bit weights" instead of BF16, which occurred nowhere else (§2).
- CUDA graphs, "which launch the GPU kernels of a decode step with a single call" (§4.3).
- The gateway is "a proxy"; "the graphical desktop runs on the same card"; drafted tokens "per step" (§4.1).
- DSpark is named as the drafter of Inkling-2-Mini (§4.3); "image projector" (App. C.2).

**The one sentence in §2 that changed by more than a word**

The example after Definition 2.2 repeated the opening of §1 with the same numbers and used names that are not introduced at that point (Inkling-2-Mini, Qwen3.8-27B, MTP drafter). It now points back: "The two models of Section 1 are an example: the one that decodes more slowly answers sooner, because it thinks 40 % fewer tokens (see Section 4.4)." The earlier sentence is kept as a comment below it in `paper.tex`.

**Sentences split:** the pull request in §4.3, mix A and mix B in App. C.1.

**Left as they are, on purpose:** "tie", "lever", "pay off", "sketch", "prefix", "logit bias", "perplexity", the named tests, and "exercise", which is also printed inside Figure 1.

**Checks on the final file**
- Build from scratch: bibtex 0, pdflatex 0, 14 pages, no overfull box, no undefined reference or citation.
- Length: 4,768 words, 5.93 pages of main text.
- Numbers: 880 checked by script; the 19 that do not occur in the project documents as written are the same scaled, derived and Appendix D values as in §9.
- Style: three parentheses in running text, all section pointers; no dashes; no sentence starts with a symbol or a digit; no article slips; 15 of 15 figures with `\Description`; 29 of 29 captions open with a bold takeaway.
- Linters: 0 errors, the same warnings as in §7.

## 11 Literature check: reflection words and loops in the reasoning (2026-12-13)

Question of the team: is there published evidence for "wait, actually" second-guessing and for loops in the reasoning, and can the paper mention it in one or two sentences, if possible in the context of low-bit quantization?

**What the literature says** (read on 2026-12-13; abstracts and the cited tables, not the full papers)

| Paper | Finding used | Checked against |
|---|---|---|
| Lotfi, Kirichenko, Li, Liu: "Quantized Reasoning Models Think They Need to Think Longer, but They Do Not", NeurIPS 2026 (oral), arXiv 2606.00206 | Aggressive post-training quantization lowers accuracy and lengthens the chain of thought. The KL divergence to the full-precision model concentrates on markers such as "wait", "but", "alternatively", which the quantized model samples disproportionately. In up to 52 % of the failures the right answer had appeared in the reasoning. A penalty on these markers shortens the reasoning by 12 to 23 % | arXiv abstract, HTML version, NeurIPS page |
| Lian et al.: "Quantization Inflates Reasoning: Token Inflation as a Hidden Cost of Low-Bit Reasoning Models", EMNLP 2026, pages 46880 to 46894, arXiv 2606.25519 | 4-bit and 3-bit weights can keep the accuracy and still lengthen the reasoning, which offsets the speed-up per token. Qwen3-30B-A3B-Thinking, macro-average over six reasoning benchmarks: at 4 bits GPTQ +3.7 %, HQQ +3.9 %, AWQ +14.4 %, RTN +43.0 %; at 3 bits GPTQ +19.0 %, AWQ +32.8 %, HQQ +60.1 % | ACL Anthology PDF, Table 2; arXiv HTML |
| Pipis et al.: "Wait, Wait, Wait... Why Do Reasoning Models Loop?", ICML 2026, PMLR 306, arXiv 2512.12895 | Reasoning models repeat the same text at low temperature or with greedy decoding; smaller and distilled models loop more; tested on AIME | arXiv abstract, ICML and PMLR pages |
| Alimaskina et al.: "Extreme Low-Bit Inference in Reasoning Models", arXiv 2606.02011 | 2-bit weights often give longer traces with repetitive loops and exhausted budgets | arXiv PDF, abstract |
| Liu et al.: "Quantization Hurts Reasoning?", arXiv 2504.04823. Read, not cited | Output lengths at 4-bit weights and with a 4-bit KV cache match the 16-bit model; they grow at 3-bit weights and at W4A4KV4, mostly in small models | arXiv HTML, Section 4.1 |

**What was added**
- §3.2, last three sentences, in their wording since §17: "Fewer bits can also cost tokens. Aggressively quantized reasoning models write more words of reflection such as ``wait'' [Lotfi et al.]. Depending on the method, a 30B model reasons 4 to 43 % longer at 4 bits and 19 to 60 % at 3 bits [Lian et al.]." 
- Appendix B, with the three causes of the missing answers: the loop of self-verification that the team had first suspected (E4d), with Pipis et al. and Alimaskina et al. as the published cases, and the check on the two logged attempts: no repeated line in the last 6,000 characters, answer already reached.
- Four entries in `references.bib`: `lotfi2026quantized`, `lian2026quantization`, `pipis2026wait`, `alimaskina2026extreme`. [CHECK] volume number and pages of the NeurIPS and ICML entries once the proceedings list them.

**What the paper does not claim**
- Nothing about our own files: the 16-bit weights do not fit on the machine, so the share of quantization in the thinking of Qwen3.8-27B cannot be measured here. Our files lie at 4 to 5 bits with calibrated mixes, where the published effect is small.
- Nothing about how often our models loop: the full reasoning text exists for three attempts only; all other attempts are logged with their length.

**Length**
- The sentence in §3.2 costs five lines. Three paragraphs that ended with a single word on their last line were shortened by one or two words each, which gives three lines back: "in this paper" is now "here" (§1), "are an example" is now "show it" (§2), "and none is part of" is now "or is part of" (§3.7). The main text is at 5.93 pages as before.
- The four references move the appendix by a few lines, and the build now has 15 pages; Table 13 stands alone on the last one.

**Checks on the final file:** build 15 pages, no overfull box, no undefined reference or citation, 51 cited keys all in `references.bib`, no duplicate keys; style scans as in §10.

## 12 Model names at first mention (2026-12-13)

Question of the team: §2 spoke of "the two models of Section 1" and of "the one that decodes more slowly", although the paper had not yet said which models it compares. The names first appeared in §3.4 and §4.1.

**Change**
- The abstract and the first paragraph of §1 name both models together with their kind: "the dense model Qwen3.8-27B" and "the mixture-of-experts model Inkling-2-Mini", in §1 with their citations. After that the text keeps using the kinds as roles ("the dense model", "the mixture-of-experts model").
- The example in §2 uses the names again: "Inkling-2-Mini decodes more slowly than Qwen3.8-27B, yet it answers sooner, because it thinks 40 % fewer tokens (see Section 4.4)." The numbers stay in §1 and §4.4, and the MTP drafter is not mentioned there because §3.6 explains it first. This replaces the back-reference of §10.
- §3.4 and §4.1 are unchanged.

**Checks:** build 15 pages, no overfull box, no undefined reference or citation; 4,806 words, 5.92 pages of main text; style scans as in §10.

## 13 Which model the reference belongs to (2026-12-13)

Question of the team: §2 said that the reference is "the 8-bit file of the same model", but the numbers of that sentence, 55.6 GB and a KLD of 0.0009, belong to Qwen3.8-27B. Inkling-2-Mini needs no such file, because its experts are released in NVFP4 and fit on the card.

**Checked in the notes:** every KLD value of Inkling-2-Mini is measured against the file that we run. The number of experts is compared with eight experts on two chunks of 8K tokens (E11). The engines are compared with llama.cpp and a 16-bit KV cache over positions 2,048 to 4,094 of one chunk (E14). Neither uses the depth of 16K to 32K tokens of Definition 2.3, and the appendix had not said so.

**Changes**
- §2: "For Qwen3.8-27B the reference is its 8-bit file, named Q8_0: …", followed by "Inkling-2-Mini, whose experts are released at 4 bits, is its own reference."
- Appendix A, Fidelity: the first sentence names Qwen3.8-27B, and a new last sentence gives the reference and the shorter texts for Inkling-2-Mini. Row D of Table 4 says the same in short, and its caption reads "a fixed protocol" instead of "one protocol".
- For the length: in §3.1 "appear there as motivation or contrast, and the remaining surveyed techniques" lost "there" and "surveyed"; the sentence of §11 in §3.2 lost two words. A line of Appendix A that had become too wide is reworded: "We score the second half of each chunk with llama-perplexity".

**Checks:** build 15 pages, no overfull box, no undefined reference or citation; 4,812 words, 5.92 pages of main text; numbers and style scans as before.

## 14 Names instead of kinds (2026-12-13)

Rule of the team: once the two models are introduced, the text calls them by their names. "The dense model" and "the mixture-of-experts model" are kept to a minimum. Applied with one refinement: the kind stays where it explains the result of the sentence.

**Now with the name**
- Abstract: "make Qwen3.8-27B decode 15 % faster", "Inkling-2-Mini answers in 0.72 times the time".
- §1, results paragraph: "make Qwen3.8-27B decode 15 % faster".
- §3.4: "Qwen3.8-27B places three Gated DeltaNet layers"; the apposition "our dense model" is gone.
- §4.1: "the 125B sibling of Qwen3.8-27B".
- §4.5: "A second default hurts Inkling-2-Mini: exact-match scoring rejects … which costs it 2 to 3 of 60 problems per run and Qwen3.8-27B none." This was "the other model", in two sentences.
- §4.6: "the choices for Qwen3.8-27B".
- §5: "the drafter of Inkling-2-Mini".

**Kept with the kind**
- Where the names are introduced: abstract, first paragraph of §1, §4.1.
- Where the kind is the reason: speculative decoding helps the dense model and hurts the other (abstract, §1), the byte model fits the dense model and the drafter fails on the mixture-of-experts model (the two opening sentences of §4.3), the first sentence of §5, and the caption of the figure on speculation.

**Checks:** build 15 pages, no overfull box, no undefined reference or citation; 4,798 words, 5.92 pages of main text. One word in §4.5 changed for the layout: "also gives" is now "adds".

## 15 Third pass: which model, which referent, fewer words (2026-12-13)

Asked by the team after three finds of its own (the anonymous models in §2, the reference that belonged to Qwen3.8-27B only, the role phrases): are there more places with unclear or inefficient wording? The whole text was read again for three things.

**Statements that hold for one model only now say which**
- Abstract and §1: "24 of 60 attempts" are attempts of Qwen3.8-27B.
- §4.2: "For the KV cache of Qwen3.8-27B, 8 bits are enough and 4 bits are not."
- §4.3: the 66.8 tok/s of Inkling-2-Mini are measured "after a prompt of 20K tokens". This also explains why the same paragraph later gives 73 to 76 tok/s with short prompts.
- Caption of Table 1: "Rows without a model name refer to Qwen3.8-27B, and ``Inkling'' is Inkling-2-Mini."
- Appendix A, Speed, and row T_dec of Table 4: the four prompts and the 59K prompt are the protocol of Qwen3.8-27B; Inkling-2-Mini is measured after prompts of 20K and 92K tokens, and with short prompts in the comparison of the engines.
- Appendix B: "early runs of Qwen3.8-27B". Appendix C.3: "the NoWait run of Qwen3.8-27B". Appendix C.4: "Qwen3.8-27B writes the stop string late" instead of "The model".

**Unclear referents**
- §4.3: "This model is not limited by its bytes" followed "the byte model" directly. Now "Inkling-2-Mini is not limited by its bytes".
- §1: "with two models that fit on the card" read like two new models. Now "with the two models, which both fit on the card".
- §1: "the community default" is explained at its first use: "the public 4-bit file with its published settings".
- §3.6 and §3.7: "models that exceed the card" is now "models that do not fit on the card", as in §3.8.

**Fewer words**
- Definition 2.4: "which we found to be the lowest speed that is still practical for personal use" is now "the lowest speed that we found practical for personal use".
- §4.1: "Of the two models that we compare," is gone, and so is the second gloss of AIME as "a mathematics competition".
- §4.3: "with the drafter on code" is now "with DSpark on code".

**Left as they are:** "the community default" in the abstract, where the sentence before it says what it is; the decision rule of §2; §3.2.

**Checks:** build 15 pages, no overfull box, no undefined reference or citation; 4,807 words, 5.94 pages of main text; numbers and style scans as before.

## 16 External feedback on the English, evaluated (2026-12-13)

The team passed on a review with three groups of points. Each point was checked against the text and against the agreed rules before anything changed.

**Taken over**

| Point of the review | What changed |
|---|---|
| Comma before "because" | Removed in 9 of 12 places. Kept in three: after a negated clause ("It does not lower the bytes read per token, because …"), and where the comma closes an inserted phrase ("on the CPU, next to its weights, because …" and "by at most 1.4 %, within the noise, because …") |
| "against" between two numbers | "versus" in the four places where two numbers are compared. "Against" stays for a reference ("KLD against Q8_0") and for the axes of a plot, where it is the usual word |
| "over calibration" | "through calibration" (§2) |
| "profit from" | "benefit from" (§3.2) |
| "so that" for a result | ", so the format saves only memory" (§4.1). The three other uses of "so that" state a purpose and stay |
| "passes 48 layers" | "passes through", in §4.1 and §4.3 |
| "a trade" | "a trade-off" (§4.6) |
| Adverbials between commas in §3.3 | "On a small calibration set, Lu et al. search for …" and "DiEP instead uses such a set to learn …" |
| Clauses with a dropped verb behind a comma | §1: "…, and the mixture-of-experts model Inkling-2-Mini decodes only 68." §4.4: "…, and Inkling-2-Mini solves 57 in 138 s." The same pattern in four captions (Table 1, Table 8 twice, the figure on speculation, Table 10) |
| §3.7, "the 1 % set as the limit in advance" | "the 1 % limit set in advance" |
| UD-Q4_K_XL introduced only as "the public 4-bit file" | §4.1 now reads "UD-Q4_K_XL [Unsloth AI 2026], a public 4-bit mix of K-quants", and §4.2 opens with both names: "UD-Q4_K_XL and its 5-bit sibling UD-Q5_K_M shrink Qwen3.8-27B from 55.6 GB to 17.7 and 19.9 GB, on average 5.1 and 5.7 bits per weight." |

The bits per weight are new and derived from the file sizes: 17.66 / 55.6 × 16 = 5.08 and 19.87 / 55.6 × 16 = 5.72. They replace "Weights at 4 to 5 bits", which gave the nominal class and not what the files hold. [CHECK] that the team wants this number in the text.

**Not taken over, with the reason**

- Vary "share" with "fraction", "proportion" and "rate": this would break the rule of one word for one thing. The main text has the word twice.
- Replace "whoever owns one has to decide": the sentence is correct English, and the proposed "anyone running one has to decide which model to run" repeats "run".
- Density of §4.2 and §4.3 for readers outside the field: the team's rule is that general ML jargon needs no gloss, and the review itself calls the density right for an ML audience. The review took "broad audience" from the older style note in the header of `paper.tex`.

**The same kind of literal translation, found while checking**

- §4.1: "more than card and host hold together" is now "hold combined"; "a test … had approved a configuration" is now "had passed".
- §4.2: "holds 106K tokens next to its 20.2 GB of weights" is now "on top of".
- §4.6: "puts the choices … together" is now "combines the choices".
- §3.6: "The idea also reaches models" is now "extends to".
- Appendix B: "on the way" is now "along the way", "deserve a remark" is now "deserve mention", "three causes on top of each other" is now "three overlapping causes".

**For the length:** "per step" after "two drafted tokens" in §4.1 is gone again, and two phrases are shorter ("a short-prompt test", "30,720 thinking tokens").

**Checks:** build 15 pages, no overfull box, no undefined reference or citation; 4,810 words, 5.93 pages of main text; numbers and style scans as before. The header of `paper.tex` now lists these usage rules.

## 17 Inserted clauses (2026-12-13)

The team named the remaining weakness: clauses and phrases inserted between commas, which make a sentence hard to read aloud. The rule is now that the technical text uses short, round sentences. The example was the first result in §1, where the reader had to pass three comma-separated parts before the subject arrived.

**What was done.** Every sentence of the abstract, the main text, the captions and the appendix was read for a part wedged between commas inside a clause: an apposition, a relative clause, a participle or an adverbial that sits between subject and verb, between verb and object, or between two clauses. 52 sentences changed, 39 in the abstract and main text and 13 in the appendix. Afterwards all sentences with two or more commas were listed and read again (40 in the main text, 24 in the appendix); those that remain are lists, one introductory phrase, or a part that trails at the end.

**How the sentences were rewritten**

| Pattern | Rewrite | Example (new wording) |
|---|---|---|
| Several parts before the subject | the comparison moves into the clause, the explanation to the end, the price into its own sentence | §1: "First, choices taken from the surveyed work make Qwen3.8-27B decode 15 % faster than the community default, the public 4-bit file with its published settings. They also halve its KL divergence to the 8-bit reference. The price is 2.5 GB more weights and 25K tokens less context." |
| Apposition or relative clause between subject and verb | its own sentence | §3.2: "GGUF is the file format of llama.cpp. It refines this scheme in two families, K-quants and I-quants." §5: "Qwen4-35B-A3B was released on 4 December 2026, after our measurements had ended. It is the next model to put through this protocol." |
| Insertion between two clauses | the sentence ends at that point | §3.2: "A legacy format such as our reference Q8_0 spends one 16-bit scale on every 32 weights. This is half a bit per weight, so K-quants quantize the scales as well." |
| Relative clauses inside a list | one sentence for each item | §3: "Reading fewer bytes per token raises the decode throughput. Storing fewer bytes per token of context raises the context capacity. Generating fewer tokens per task lowers the time per task." |
| Short adverbial between commas | the commas go, or the adverbial moves to the start | §3.8: "Fiddler computes it on the CPU next to its weights because …"; §3.1: "For example, RetroInfer selects …" |
| Abbreviation as an insertion | its own short sentence | Definition 2.3: "We abbreviate KL divergence as KLD." §3.6: "We call them MTP heads." |

**All places.** Abstract (stop strings; the comparison with the community default). §1 (first and second result). §2 (hardware target; Definition 2.3; the reference of Inkling-2-Mini; the two tags). §3 (three routes). §3.1 (two sentences). §3.2 (GGUF; scale of the legacy format; sub-blocks; Q3_K without sign; the 3-bit integer; the kernel; the importance matrix; reasoning length). §3.6 (MTP). §3.7 (compute graph). §3.8 (Fiddler; the 37 tok/s). §4 (opening). §4.1 (NVFP4; baseline). §4.2 (output head; low-rank correction). §4.3 (drafting; sampled drafts; Q8_0 head; shipped configuration; DSpark; fewer experts; Maya). §4.4 (decode speed of Inkling-2-Mini; voting). §4.6 (first sentence). §5 (Qwen4). Appendix A (text of the fidelity test; reference of Inkling-2-Mini), B (the loop), C (mix A; adapters; Maya; second run; stop string position; kinds of stop strings), E (file size).

**Wording that carries a little more than a move of commas** [CHECK]

- Abstract: "The evaluation harness sends stop strings by default, and the server matches them inside the reasoning." This now says who does what; before it read "One default of the evaluation harness, stop strings matched inside the reasoning, …".
- §2: "Its availability ranges from a mainline runtime through a fork to research code."
- §3.6: "We call them MTP heads." replaces "MTP for short"; the text only ever uses "MTP head".
- §4.2: the reason now comes first: "The error of K-quants is close to full rank, so a low-rank correction of the rounding error did not help: …".
- §4.3: "The likely reason is that the drafter reads the head again for every drafted token." replaces "probably because". "The configuration that we ship in our repository thus decodes at 92.3 tok/s." replaces "The final configuration, which we ship in our repository, …"; "final" is now only the label of the figures, explained in Appendix C.
- §4.4: "Inkling-2-Mini decodes at 68 instead of 82 tok/s but spends 9.4K instead of 15.7K tokens on a problem." The words "more slowly" are gone; the numbers say it.
- Appendix C.1: "the smaller public file UD-Q4_K_XL" replaces "UD-Q4_K_XL, the smaller file of the community default".

**Beyond insertions, in the same spirit.** Three long sentences of the appendix were split without a change of words: the three conditions of the decision rule and the note on Newcombe's interval (Appendix A), and the timing of six parallel attempts (C.2). The abstract and §4.6 now use the same construction as §1 ("15 % faster than the community default").

**Left as it is.** A part that trails at the end of a sentence, such as "…, which launch the GPU kernels of a decode step with a single call". Lists. One introductory phrase, such as "Without a drafter, …". The footnote in §2, which is written in note form. Table cells.

**For the length.** The splits cost about 20 words and several short last lines, which pushed two headings to the next column. Four trims brought the text back: "four 8-bit activations" for "four activations, rounded to 8 bits" (§3.2), "too" for "as well" (§3.2), "With five it decodes" without the repeated "drafted tokens" (§4.3), and the baseline in one sentence: "the community default: two drafted tokens and UD-Q4_K_XL, a public 4-bit mix of K-quants" (§4.1).

**Checks:** build 15 pages, no overfull box, no undefined reference or citation; 4,807 words and 5.93 pages of main text, as before; 898 numbers checked with the same result as before; parentheses, dashes, sentence starts, captions and citation keys as before. The header of `paper.tex` now carries the rule.

## 18 Feedback from the first reading (2026-12-13)

Five points from the team's first full reading. All five are in the text.

| Point | Change |
|---|---|
| 1. "25K tokens less context" says neither the context before nor after | §1: "The price is 2.5 GB more weights and a context of 106K instead of 131K tokens." §4.6 has the same wording. |
| 2. "tokens per second" was written out and tok/s never introduced | §1 uses the unit from the first number on: "decodes at 82 tok/s … decodes at only 68". Definition 2.2 states it: "the number of tokens generated per second, in tok/s". |
| 3. AIME had no source | New entry `maa2025aime` in `references.bib`: the competition page of the Mathematical Association of America, https://maa.org/maa-invitational-competitions/, checked on 2026-12-13. Cited at the first mention in §1 and in Appendix A. Appendix A now also names the two lm-eval tasks, `aime24` and `aime25`. |
| 4. "a default of the evaluation harness" did not name the harness | "the evaluation harness lm-eval" in the abstract and in §1, there with its citation. |
| 5. "settings" in the definition of a configuration | "inference settings" at the first use in §1 and in §2; plain "settings" after that. The abstract is unchanged: there the word follows "efficient inference" in the same sentence. |

**Which harness ran AIME.** Checked against `EXPERIMENTS.md` and the result files: all AIME runs went through lm-eval 0.4.13 with its tasks `aime24` and `aime25` and through our gateway. The result files name the data sets `Maxwell-Jia/AIME_2024` and `math-ai/aime25`. OpenCode was the client of the team's coding sessions (gate G3 in `gates/g3_result.md`), not of the AIME runs.

**For the length.** The additions cost three lines, and one of them pushed a heading to the next column. Three trims took them back: "choices from the surveyed work" (was "choices taken from"), "a context of" in place of "a context capacity of", and "Neither is better on every axis" (was "Neither configuration is better"). AIME is cited once in the main text; a second citation in §4.1 added a line.

[CHECK] The bib entry carries the year 2025, the year of the later of the two problem sets. The two data sets are named in this report only, not in the paper.

**Checks:** build 15 pages, no overfull box, no undefined reference or citation; 52 cited keys, all in the bibliography; 4,818 words and 5.93 pages of main text; 900 numbers checked with the same result as before.

## 19 Host memory in the conclusion and seven wording points (2026-12-15)

**Host memory.** The team asked whether the conclusion should say that host memory, and not the card, was the limit for larger models. It now does, in the paragraph on limits of §5: "For larger models, the limit was the 32 GB of host memory rather than the card: with 64 GB, the 125B model and the 16-bit weights of Qwen3.8-27B would both fit. The next steps are therefore such a host, expert skipping for each token, and a benchmark run with a dedicated engine." The facts are in `EXPERIMENTS.md`: the 16-bit weights do not fit in 24 GB + 32 GB, and the smallest files of the 125B model take 37.6 + 28.8 = 66.4 GB, more than card and host together. With 64 GB the machine holds 88 GB. The sentence says "fit" and claims no speed.

**A correction found on the way.** §4.1 said that the 125B model "would not even load". The notes say that it would run through the expert cache with mmap, so it loads and pages from disk. The sentence now reads "does not fit even then", which is what the 66 GB show.

**Wording points**

| Point of the team | Now in the text |
|---|---|
| "admit only usable ones" | "consider only usable ones" |
| Definition 2.1 repeats "weight" | "The weight size S_w(c) is the size of the model file on disk in GB." Table 4 says "model file (GB)" as well. |
| "per second, in tok/s" says the same thing twice | ", in tok/s" is gone. §1 uses the unit, and the definition spells it out. |
| "spends on thinking": should it be "reasoning"? | Yes, and then everywhere, since two words for one thing break our rule. All 26 uses of "thinking" in text, tables and captions are now "reasoning": reasoning tokens, reasoning budget, "its reasoning is 40 % shorter". |
| "flip between correct and wrong": tie it to the KLD | "… while individual answers flip between correct and wrong as the KLD grows." Dutta et al. report that flips and KL divergence are well correlated (abstract, checked 2026-12-15). |
| "weighs only time per task against task score" reads as a comparison of time with score | "Both must fit the context of the task, so only their time per task and task score count." |
| Make clear that the thresholds are ours | "we decide between two of them with our own rule" (was "a fixed rule"). |

**Figure 14.** The label inside `fig_stop_strings` read "Attempts writing a stop string while thinking". With the team's go-ahead the label in `make_figures.py` now says "while reasoning", and the figure was drawn again with Matplotlib 3.11.2, the version that made the old file. An unchanged run of the script reproduces the old PDF pixel for pixel, so the new PDF differs in the label line only. The PNG preview is new as well, and the line for this figure in `figures/README.md` uses the same word.

[DECIDE] The ownership of the thresholds is stated where the rule is introduced. A sentence right at the thresholds, "We set the thresholds ourselves: a configuration with at least 10 % …", is more direct and costs one line.

**For the length.** §2 is as long as before: "its reasoning is 40 % shorter" (was "it thinks 40 % fewer tokens"), "only where a configuration has none" (was "has no task score"). The conclusion is two lines longer.

**Checks:** build 15 pages, no overfull box, no undefined reference or citation; 4,847 words and 5.95 pages of main text; 904 numbers checked with the same result as before; no "thinking" left outside comments and citation keys.

## 20 More depth for two core techniques, less repetition in §4 (2026-12-15)

The team's concern: too much room for the experiment and too little for the core papers. In words the two parts were close (§3 1,873, §4 1,623), but only §3.2 went down to the mechanism. The example was TurboQuant, where the text said that the coordinates "follow a known distribution" without saying why.

**§3.4, TurboQuant.** The paragraph now carries the statistical core: "A rotation keeps lengths and inner products but spreads the energy of any vector evenly: every coordinate then follows the same known Beta distribution, which is close to a Gaussian in high dimensions. Coordinates are also nearly independent, so each can be quantized on its own. The best scalar quantizer for this distribution is computed once, without data, and its error stays within a factor of about 2.7 of the lowest that any quantizer can reach." The correction of the bias is spelled out as well: one of the bits per coordinate holds signs of random projections of the remaining error, which makes the inner products unbiased. Checked against the abstract of the paper (arXiv 2504.19874) on 2026-12-15: Beta distribution, near-independence, MSE quantizer plus 1-bit QJL on the residual, factor of about 2.7, 3.5 bits per channel.

Two points of wording differ from the team's proposal. "Beta distribution" is written as a word, because it is the name of the distribution. "In high dimensions" stands in place of "high d", because d is already the scale of a block in Equation 1.

**§3.6, speculative decoding.** The rejection step is now stated: a token is kept with probability min(1, p/p̂), where p and p̂ are the probabilities that the model and the drafter give it; at the first rejection the token is redrawn from the distribution proportional to max(0, p − p̂) and the rest of the draft is dropped; both cases together return every token with probability p. Checked against Chen et al. 2023 and Leviathan et al. 2023, which the section already cites. The letter q of those papers is not used, because q is the stored integer in Equation 1.

**What left §4, and where it still stands**

| Passage in §4 | Now | Still in |
|---|---|---|
| §4.1: the desktop holds 0.4 to 2.4 GB of the card | removed | Appendix A |
| §4.1: 3.4B distinct weights, 5.4B with the repeated layers | removed | Appendix C.2 |
| §4.2: the output head is 4.6 times as sensitive as the feed-forward projections | removed | caption of the sensitivity figure |
| §4.2: adapter of 830 MiB, at most 1.4 % | "did not help" | Table 1, Appendix C.1 |
| §4.3: 16 % at 59K tokens and 374 MiB | "at long context", "enough memory" | Table 1, Appendix C.2 |
| §4.3: fewer experts cost a KLD of 0.097 | removed | Table 1 |
| §4.4: about half of the 20 problems reach the budget | "Budget forcing only limits the worst case." | Table 1 |
| §4.5: GSM8K, MATH and MMLU-Pro as examples | removed | Appendix C.4 |
| §4.5: the example of a rejected answer, and that Qwen3.8-27B loses none | "right numbers in another format" | Appendix C.3, caption of the AIME table |

Four of these rows were agreed with the team beforehand: the adapter in §4.2, the experts in §4.3 and the two details in §4.5. The other five (desktop, 3.4B weights, 4.6 times, the numbers of the fused kernel, budget forcing) were needed to pay for the two additions; each repeats a number that a table, a caption or the appendix holds. [CHECK] that none of them is missed in the main text.

**The team's own edits of §3.1** from the same day are kept. One sentence was adjusted for grammar and length: "… follow the tree from the parameters to the system branch and explain our core techniques." (was "to system branch and explain techniques we consider as core").

**Balance after the change:** §3 has 1,964 words and §4 has 1,517. §3.4 grew from 201 to 257 words and §3.6 from 185 to 233.

**Layout.** The main text is as long as before. The paragraph on TurboQuant ends 37 pt before the end of its last line. One more line there pushes the heading of §3.5 to the next page and costs about eight lines in total, so any further addition to §3.4 needs a cut in the same paragraph.

**Checks:** build 15 pages, no overfull box, no undefined reference or citation; 4,833 words and 5.95 pages of main text; 899 numbers checked with the same result as before; parentheses, dashes, sentence starts and citation keys as before. The team's own build of the same day matches the build used for these checks line for line.

## 21 The hybrid layout of Qwen3.8-27B, said plainly (2026-12-15)

The team found the sentence on the layout unclear: "places three Gated DeltaNet layers before each attention layer" reads as if every layer were an attention layer. §3.4 now says: "In Qwen3.8-27B, only 16 of the 64 layers are attention layers. The other 48 are Gated DeltaNet layers, a form of linear attention with a state of fixed size. They store no keys and values." The numbers are those of `EXPERIMENTS.md` and of the model card (48 Gated DeltaNet and 16 attention layers, 3:1). The 3:1 pattern itself stays in the taxonomy figure.

The team's own edits of §3.4 from the same evening are kept: "during inference", "in high-dimensional space" (a hyphen was added) and "shrinks every vector, which biases the inner products of attention". They made the paragraph one line longer, which pushed the heading of §3.5 to the next page and the main text to 6.02 pages. Two small trims in the same paragraph took the line back: "which removes the bias" (was "which makes the inner products unbiased") and "stores keys and values" (was "stores the keys and values"). The paragraph now ends 36 pt before the end of its last line, which is room for about eight characters.

**Checks:** build 15 pages, no overfull box, 5.95 pages of main text.

## 22 What the 0.7 % of Top-P routing refers to (2026-12-15)

The team asked what the sentence "Their model scores 0.7 % higher on average than with fixed top-2 routing" measures. The number comes from the abstract of Huang et al. and is a difference between two averages. Table 1 of their paper averages the scores on five benchmarks (PIQA, HellaSwag, ARC-e, CommonsenseQA and BBH): 42.3 with the trained Top-P router and 41.6 with top-2 routing. The 0.7 are therefore points of the average score, not a relative gain. The second half of the sentence had the same gap: "fewer than 90 % of the parameters active" does not say of which parameters. Table 3 of the paper gives the number behind it: 1.76 activated experts on average instead of 2.

§3.5 now gives both values in both cases: "Averaged over five benchmarks, their model scores 42.3 % versus 41.6 % with fixed top-2 routing. It activates 1.76 instead of 2 experts per token." The row of the same paper in the appendix table carries the same two facts. The source note above the paragraph lists the tables and the five benchmarks.

The team's own edit of the sentence before it is kept, with one letter added: "regardless of its complexity".

The paragraph is one line longer. No heading moves: the line is taken up by free room at the end of page 5, where the right column now has 0.3 lines left instead of 1.3.

**Checks:** build 15 pages, no overfull box, no undefined reference or citation; 4,832 words and 5.95 pages of main text.

## 23 "Limited by these bytes" means time, not room on the card (2026-12-15)

The team read the last sentence of §3.5, "which raises the decode throughput only if the decode step is limited by these bytes", as a statement about memory: as if fewer experts helped only when the weights do not fit on the card. The sentence means time. A decode step reads every active weight once, also when all of them sit on the card, and the frame of §3 says that this reading sets the decode throughput. Fewer experts therefore help only as long as reading their bytes is what takes the time of the step. §4.3 then finds that this does not hold for Inkling-2-Mini, where kernel launches set the pace.

The phrase now names the activity in the three places that used it:

| Place | Before | Now |
|---|---|---|
| §3.5, last sentence | only if the decode step is limited by these bytes | only if reading these bytes is what limits the decode step |
| §4.3 | Inkling-2-Mini is not limited by its bytes on our card. | Reading bytes is not what limits Inkling-2-Mini on our card. |
| Caption of the figure on expert counts, Appendix | as predicted if the decode step were limited by expert bytes | as predicted if reading expert bytes limited the decode step |

"Limited by memory traffic" in the first sentence of §3 and "limited by kernel launches" in §5 stay, because neither can be read as room on the card. The header of `paper.tex` records the wording next to the fixed term.

**Checks:** build 15 pages, no overfull box, no undefined reference or citation; 4,833 words and 5.95 pages of main text; no paragraph changed its number of lines.

## 24 SpecExec with a measured row instead of the range of its abstract (2026-12-16)

The team found the last sentence of §3.6 weak: "It runs models above 50B parameters at 4 to 6 tok/s on a consumer GPU with 4-bit weights" names no card and no baseline. The body of the paper (arXiv 2406.02532v3, Table 3) has the missing facts. All rows use Llama 2 70B as a 4-bit GPTQ file, offloaded to host memory, with temperature 0.6 on OpenAssistant:

| Card | Draft tree | Accepted per pass | tok/s | Speed-up |
|---|---|---|---|---|
| RTX 4090 | 256 tokens | 13.46 | 5.66 | 8.3× |
| RTX 4060 | 128 tokens | 9.70 | 3.28 | 4.6× |
| RTX 3090 | 256 tokens | 14.3 | 3.68 | 10.6× |
| RTX 2080 Ti | 128 tokens | 7.34 | 1.86 | 6.1× |

The range of the abstract therefore does not hold for the RTX 3090. The text now gives the row of that card: "It decodes a 4-bit Llama 2 70B at 3.7 tok/s on an RTX 3090, 10.6 times as fast as without speculation." The sentence before it now also says why a tree helps: moving the weights takes most of the time of a pass, so checking hundreds of tokens costs about as much as checking one.

Three points that the text leaves out on purpose:

- **Speed without speculation.** The paper prints only the factor. 3.68 / 10.6 = 0.35 tok/s is our arithmetic.
- **Share of offloaded weights.** On the A100 no layer stayed on the card. For the consumer cards the paper does not say.
- **PCIe.** The paper names both PCIe 4 and PCIe 3 for its RTX 3090. The factor belongs to their machine and is no prediction for ours.

**Layout.** The paragraph is one line longer. The heading of §5 moves to the top of page 7, and the main text grows from 5.95 to 5.99 pages. A version with "Llama 2 70B with 4-bit weights" needed two more lines and came to 6.03 pages. There is now room for about one more line before the limit.

**Checks:** build 15 pages, no overfull box, no undefined reference or citation; 4,850 words of main text; the team's own build breaks the lines of this paragraph in the same way. "4 to 6 tok/s" appears nowhere else in the paper.

## 25 Why router training for locality costs quality (2026-12-16)

The team missed the reason behind the negative result of Suram in §3.7. The check against the full text (arXiv 2608.18261v2) also showed two errors in the old sentence, "Training the router to prefer cached experts fails in the same study: the misses fall by up to 60 %, but in every configuration the perplexity rises by more than the 1 % limit set in advance."

- **The router does not know the cache.** The locality loss compares the routing of neighboring tokens (Eq. 1 of the paper). It rewards the experts of the previous token, not cached experts. A preference for cached experts is the method of Skliar et al. in the next paragraph.
- **Not every configuration exceeds 1 %.** With the smallest weight the perplexity rises by 0.3 %, but the misses fall by only 15 % instead of the required 30 %. No weight meets both criteria. The abstract of the paper says that every configuration fails the perplexity criterion, which its §7 contradicts.

| Weight of the loss | Cache misses | Perplexity |
|---|---|---|
| 0.02 | −15 % | +0.3 % |
| 0.03 | −24 % | +1.8 % |
| 0.05, two seeds | −59 to −60 % | +2.1 to +3.1 % |

The text now says: "In the same study, training the router for reuse cuts the misses by 60 % but raises the perplexity by 2.1 to 3.1 %. Suram argues that forced reuse limits what a small model can represent." The row in the appendix table now names the experts of the previous token and "+2.1 to +3.1 %". The range covers the two training runs with different seeds.

**Source of the reason.** §8 of the paper: a model with 16 experts and 137M parameters has little spare capacity, and forced reuse takes away representational freedom. Its Appendix A supports this with the cost per domain, +3.0 % for prose and none for code. The text says "argues" because the paper does not test the reason in isolation, and because the cost did not shrink with 340M parameters (+2.5 % versus +2.0 %). It makes no claim about large models.

**Also in the paper, not in the text.** §7.1 reroutes to cached experts at inference, without training. Pushed to 74 % fewer misses, this raises the perplexity by 25 % because tokens get worse experts.

**Checks:** build 15 pages, no overfull box, no undefined reference or citation; 4,849 words and 5.99 pages of main text, as before this change; the paragraph keeps its number of lines.

## 26 Section 2 slimmed, the room moved into the survey (2026-12-16)

**Why.** The team found that §2 defines at length what "best" means and that the paper then hardly uses it. A check of every later use confirms this for the definition itself and refutes it for the rest. Used later are the axes (structure of §4, columns of Table 1), the minimum of 20 tok/s (end of §3.8), the rule (§4.4, twice) and time per task as the measure (§4.4, §5). Never used again are the word "Pareto", which appears only in the abstract, §1 and §2, and the symbols, which return only in the table of Appendix A.

**A gap in the logic, closed.** §2 said that the rule decides between two configurations on the Pareto front. Read from the point values, Inkling-2-Mini (57 of 60, 138 s, 262K) dominates the single attempt of Qwen3.8-27B (56 of 60, 191 s, 106K) on all three axes, so Qwen3.8-27B would not be on the front. One problem of 60 cannot support that, and §4.4 rightly applies the rule directly. §2 now says so: "Scores on 60 problems are too uncertain to be compared by their point values, so we decide between two configurations that fit the context of the task with our own rule."

**Scope.** Only §2 and the core blocks of §3 changed. The abstract, §1, §3.1, §3.4, §4, §5 and the appendix are untouched, so §2 keeps everything they rely on: the six quantities with their symbols, the reference Q8_0, the minimum of 20 tok/s, Pareto optimality in one sentence, the rule with its thresholds, and the two tags.

**What left §2** (654 to 564 words):

| Left out | Where the content still is |
|---|---|
| Three of the four definition environments; the axes are prose paragraphs now ("The first axis is size.") | same content, less frame |
| The example "Inkling-2-Mini decodes more slowly than Qwen3.8-27B, yet it answers sooner because its reasoning is 40 % shorter" | §1 opens with this contrast and its numbers, §4.4 measures it |
| The footnote on the 0.0009 | one sentence in the text: "Q8_0 itself differs from them by a KLD of about 0.0009 on a different text" |
| The symbols in the Pareto sentence | the sentence names the three quantities in words |
| "The Pareto front usually holds several configurations" and "Both must fit the context of the task, so only their time per task and task score count" | merged into the sentence quoted above |
| "Decode throughput remains the measure for techniques that change only the decode step." | nowhere; the first paragraph of §3 ties the decode throughput to the bytes read per token |
| The middle levels of the two tags, fine-tuning and fork | the tables still use both |

**What the survey gained** (§3 from 1,984 to 2,127 words). Each core block now states the mathematical core of its technique in words or in one formula, and what follows from it.

| Block | New in the text | Source |
|---|---|---|
| 3.2 | Why the importance matrix holds squared activations: a rounding error enters the output multiplied by the activation of its input dimension, so the quantizer minimizes the squared errors weighted by the mean squared activation | description of llama.cpp PR 4861: error of the dot product, off-diagonal terms dropped |
| 3.3 | The search tries every subset of the experts of a layer: 28 ways to remove two of eight. It does not scale: more than 10^37 ways to keep half of 128. DiEP therefore learns continuous scores | Lu et al., full text (enumeration, Frobenius norm of the output difference); the counts are our arithmetic; DiEP abstract |
| 3.5 | The fraction of the skipping rule is the median ratio of the two routing weights, so about half of the second experts are skipped | Lu et al., full text ("around 50 %") |
| 3.6 | A token is kept with probability sum of min(p, p̂), the overlap of the two distributions. With acceptance probability α at every position, a pass yields (1 − α^(k+1))/(1 − α) tokens. At α = 0.8: 2.4 tokens for two drafted tokens, 3.7 for five, never more than 5 | Leviathan et al., Theorem 3.5 and Equation 1; α = 0.8 is an example, the three values are our arithmetic |
| 3.7 | Even an eviction order that knows the future would serve only 79 % of the requests | Suram, Table 3 (Belady's oracle, 79.1 %) |
| 3.8 | In Mixtral 8×7B a token carries 4,096 activations, while an expert holds more than 300 MB at 16 bits and takes about 50 ms to copy | Fiddler, full text, Section 3.1 |

The example in §3.6 uses two and five drafted tokens because these are the two settings that §4 compares. It states no result of §4.

**One wording of the team changed in §3.6.** "A cheap draft model proposes the next k tokens which are scored in one pass" is now "A cheap drafter proposes the next k tokens, which the model scores in one pass": the paper has one word for the drafter, and the sentence says who scores. The symbol k stays and is used by the new formula.

**Considered and left out for length.** The context that TurboQuant buys, 4.6 times as many tokens at 3.5 instead of 16 bits: one more line pushes a heading to the next column and the main text to 6.02 pages. The dependence of pruning on the calibration text. That the CPU time of Fiddler grows with the tokens of a pass while the GPU time stays constant.

**Open, for the team.** The parentheses in "Multi-token prediction (MTP)" in §3.6 are the team's own and against the rule on parentheses; the next sentence but one already says "We call them MTP heads." A verdict in the terms of §2 at the start of §5 is still missing: no configuration is best, Inkling-2-Mini leads in time per task and context capacity, and the rule leaves the comparison undecided.

**Layout.** Main text 5.99 pages as before, 15 pages in total. The room is used up: one more line gives 6.00 pages.

**Checks:** build from scratch, 15 pages, no overfull box, no undefined reference or citation; 4,907 words and 5.99 pages of main text; text changes only in §2 and in §3.2, 3.3, 3.5, 3.6, 3.7 and 3.8; no parenthesis and no dash in the new text; 52 cited keys, none missing.

## 27 Second step: Section 2 introduces only what the main text uses (2026-12-16)

**Rule of the team.** A thing is introduced where it is used. §2 introduces nothing that the main text does not need, and what only the appendix needs is introduced in the appendix.

**What moved.**

| Content | Before | Now | Why there |
|---|---|---|---|
| Reference Q8_0, its reason, the 0.0009 | §2 | §4.2 | fidelity is first measured there |
| Names of the test and of the interval | §2 | §4.4 | they are applied there; Appendix A has the exact criteria |
| Reference of Inkling-2-Mini with its reason | §2 | Appendix A, Fidelity | its KLD appears in the main text only in Table 1 and is measured against its own eight experts |
| Symbols of the six quantities | §2 | gone; the table of Appendix A names the quantities in words | the main text never used them |
| The two tags | §2 | gone; the columns "Intervention" and "Availability" of Table 1 name them | the entries explain themselves |
| Pareto optimality | §2, abstract, §1 | gone | never applied |
| Hardware symbol H | §2 | "the machine" | used in §2 only |

**"Best" now.** Definition 2.1: a configuration is usable if it fits at the context length of the task and decodes at least 20 tok/s. One usable configuration beats another if its time per task is at least 10 % lower and a confidence interval rules out that its task score is more than 5 points lower; a slower one beats a faster one only if the interval shows its score to be higher. A usable configuration is best if none beats it. This is the former rule, turned into the definition. §4.4 applies it by name ("neither model beats the other"), and §5 opens with the answer to the title question: both models are best, with opposite profiles. Appendix A says what "undecided" means in its table.

**Sentences changed outside §2 and §3.**
- Abstract: "We call a usable configuration best if no other one beats it in time per task and task score."
- §1: "Section 2 calls a usable configuration best if no other one beats it in time per task and task score."
- §3.2: "A legacy format such as the 8-bit Q8_0" (was "our reference Q8_0", which is now introduced later).
- §4.2: "The fidelity reference is the 8-bit file Q8_0 because the original 16-bit weights do not fit on our machine. Q8_0 differs from them by a KLD of about 0.0009 on a different text. Against it, the larger file has a KLD of 0.0021."
- §4.4: "We therefore compare the scores on the same problems with an exact McNemar test and Newcombe's interval for the difference of paired proportions. By the definition of Section 2, neither model beats the other: …"
- §4.4, for the layout: "Voting does not pay off." (was "… under this rule.") and "where it wrote 'wait'" (was "… before"). These two cuts let the heading of §5 stand at the foot of page 6.
- §5, first sentence: "The question of which model is best on our card has no single answer: by the definition of Section 2, both models are best, with opposite profiles."
- Appendix A: names instead of symbols in the table; "Inkling-2-Mini is its own reference because its experts are released at 4 bits: we compare against the file that we run with all eight experts."; "In the definition of Section 2"; "If neither system beats the other, we call the comparison undecided."

**What the survey gained in this step** (§3 from 2,127 to 2,247 words; 1,984 before both steps).

| Block | New in the text | Source |
|---|---|---|
| 3.3 | Pruning depends on the calibration text: with math problems instead of general text, the pruned model scores 51 % instead of 41 % on GSM8K, against 59 % unpruned | Lu et al., Table 3 (51.25, 41.02, 58.61; six of eight experts), read twice |
| 3.4 | At 3.5 bits the same memory holds 4.6 times as many tokens as at 16 bits; block formats "such as Q8_0" | our arithmetic, 16 / 3.5; the KV types of our own runs |
| 3.5 | The layer adds the expert outputs weighted by the routing weights, so an expert with a small weight contributes little | the standard layer; it is the reason for skipping (3.5) and for low-precision copies (3.7) |
| 3.6 | SpecExec accepts about 14 of the 256 tokens of its tree per pass | SpecExec, Table 3, RTX 3090 row (14.3) |
| 3.7 | A fifth of the requests costs a copy under any policy | 100 − 79.1 %, Suram's Table 3 |
| 3.7 | The router computes the routing weight before any expert runs | architecture |
| 3.8 | CPU time grows with the tokens in a pass and GPU time does not, so the faster device depends on the load | Fiddler, Section 3.2 and Appendix B |

**Layout.** Main text 5.97 pages, 15 pages in total, no overfull box. Three places held wasted lines because a heading or a last line could not stand alone at a column foot; three of the new sentences fill such lines at no cost. A page break is also forbidden after a line that ends in a hyphen: the first wording of the new sentence in §5 broke "Inkling-" at the end of its second line and pushed the heading of §5 to the next page.

**Comparison with the state of §26.** §2 has 389 instead of 564 words and every term in it is used later. The survey has 120 more words of mechanism and consequence. The title question gets its answer in §4.4 and §5 in the words of §2. The price: §4.2 and §4.4 are three lines longer each.

**The reference before §4.2.** The abstract and §1 said "the 8-bit reference" before §4.2 explains it, which the team did not want. Both now say "an 8-bit reference". The indefinite article introduces the reference at this place, where "the" presupposed that the reader knows it; §2 defines fidelity against "a reference", and §4.2 names the file and the reason. "The reference" without "8-bit" was considered and not taken: it has the same definite article and tells the reader of the abstract less.

**Open, for the team.** The parentheses in "Multi-token prediction (MTP)" in §3.6. Whether "Decode throughput remains the measure for techniques that change only the decode step" should return.

**Checks:** build from scratch, 15 pages, no overfull box, no undefined reference or citation; 4,936 words and 5.97 pages of main text; no parenthesis and no dash in the new text; 52 cited keys, none missing; no reference without a label; no "Pareto", no symbol of §2 and no "rule of Section 2" left in the text.

**Delivery.** The computer was not reachable when this step was finished on 2026-12-16, so the files were handed over first. On 2026-12-17 the repository still held the state of §26 unchanged, and `paper.tex` and this report were written to it after the team confirmed.

## 28 The definitions section is dissolved (2026-12-17)

**Why.** The team asked why §2 introduces terms at all that the main text hardly needs. A count of the uses from the survey to the conclusion: decode throughput 3, time per task 4, context capacity 3, task score 5, weight size 2, usable 1, beats 1, fidelity 8, KLD 14. Most of these terms explain themselves, and the few facts that a reader cannot guess fit where they are used. A section of its own for them was half a page that the survey can use better.

**A misreading on the way.** The team's question "where is T_dec and so on used?" was first answered for the symbols only, and a "yes, and why …" was read as the approval to write version 21 to the repository. The question meant the terms themselves. Version 21 was the base of this step, so nothing was lost.

**Where each part went.**

| Part of the former §2 | Now |
|---|---|
| Configuration; usable with the minimum of 20 tok/s; best | §1, three sentences before the outline of the paper |
| When one configuration beats another (10 %, 5 points, interval) | "Quality and Time per Task", where it is applied to the two models |
| Fidelity as mean KLD against a reference, measured deep in long documents; why it is needed next to a score of 60 problems (Dutta et al.) | "Size and Fidelity", where it is first measured |
| Time per task | one sentence in "Setup and Model Choice" |
| Weight size, context capacity, decode throughput, task score | used without a definition; Appendix A says how each is measured |
| "KLD" before the text introduces it | the caption of Table 1 explains it with its other abbreviations |

The paper has four sections now: Introduction, Survey, Practice, Discussion and Conclusion. All cross-references are generated, so their numbers follow. The notes in `paper.tex` that were written before this step still say §3, §4 and §5 for Survey, Practice and Conclusion; a note at the place of the former §2 says so.

**Sentences that changed because they pointed to §2.** End of the survey: "… lies above the 20 tok/s that we require of a usable configuration." Opener of Practice: "Section 3.6 then combines them." instead of "The subsections follow the axes of Section 2." Shipped configuration: "Neither is better in every respect". Conclusion: "… has no single answer: neither model beats the other, so both are best, with opposite profiles." Appendix A: "how each quantity is measured", "Every quantity has a fixed protocol", "In the comparison of Section 3.4".

**What the freed room is used for** (the survey grows from 2,247 to 2,367 words).

| Block | New in the text | Source |
|---|---|---|
| GGUF | Because a decode step reads every weight, fewer bits also raise the decode throughput | the frame of the survey, said once for quantization |
| Expert pruning | What a mixture-of-experts layer is: several feed-forward blocks called experts, and a router that sends every token to a few of them | introduced at its first use |
| KV cache | How a Gated DeltaNet layer updates its state: a gate erases memory quickly, a delta rule overwrites the value stored under one key | abstract of Yang et al.; the equation itself was not re-read |
| Speculative decoding | A draft costs time: if drafting one token takes the fraction c of a pass, the speed-up is the yield divided by 1 + kc, so a longer draft pays off only with a cheap drafter | Leviathan et al., Theorem 3.8 |
| CPU–GPU scheduling | A token passes 32 layers with two experts each, so copying every expert would take about 3 s per token | our arithmetic from Fiddler (32 layers, 50 ms per copy) and top-2 routing (Lu et al.) |

**Layout.** Main text 5.93 pages, 15 pages in total, no overfull box. About five lines are free up to 5.97 pages. Three and a half more lines stand empty at the foot of the left column of page 6, in front of the heading of the evaluation pitfall; text added to "Quality and Time per Task" fills them at no cost.

**Checks:** build from scratch, 15 pages, no overfull box, no undefined reference or citation; 4,833 words and 5.93 pages of main text; no parenthesis and no dash in the new text; 52 cited keys, none missing; no reference to the former §2 left.

## 29 The criterion stands at the start of Practice (2026-12-17)

**Why.** After §28 the rule for "beats" stood in "Quality and Time per Task", directly behind the numbers that it judges, which can read as a criterion chosen to fit the result. Putting its thresholds into §1 was considered and rejected by the team: a criterion that the next two sections never use is forgotten by the time it is applied. It belongs where Practice begins, before any result.

**What moved.** "Setup and Model Choice" now ends its paragraph on the measured quantities with the criterion: "Sixty problems cannot resolve a lead of one or two problems. We therefore compare the scores of two configurations on the same problems with Newcombe's interval for the difference of paired proportions. One configuration beats another if its time per task is at least 10 % lower and the interval rules out that its task score is more than 5 percentage points lower. A slower one beats a faster one only if the interval shows its task score to be higher." "Quality and Time per Task" only applies it: "By the criterion of Section 3.1, neither model beats the other: …". The sentence "Its lead of one problem is far less than 60 problems can resolve" left that place because the setup now says it. §1 and Appendix A point to Section 3.1.

**The McNemar test** is no longer named in the main text. The criterion uses the interval only; the test appears in the tables of the appendix, and Appendix A introduces it.

**Where the criterion is used:** in "Quality and Time per Task" for the two models and for voting, and in the first sentence of the Conclusion. Appendix A holds the exact conditions and Appendix C the table of all paired comparisons.

**Checks:** build from scratch, 15 pages, no overfull box, no undefined reference; 4,835 words and 5.93 pages of main text, unchanged in length.

