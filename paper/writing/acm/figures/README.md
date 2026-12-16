# Paper figures

Regenerate all figures with `paper/.venv/bin/python paper/writing/acm/figures/make_figures.py`, or a few with `… make_figures.py aime_time nowait`. The venv only needs matplotlib and numpy (`uv venv paper/.venv && uv pip install matplotlib numpy`).

- **Format.** Each figure is a `.pdf` (vector, fonts embedded as Type 3, for LaTeX) plus a `.png` preview at 300 dpi.
- **Size.** Every figure is 3.33 in wide *including* its labels: exactly one `sigconf` column, and 0.04 in narrower than an `acmtog` column (3.37 in). Include at 100 %, e.g. `\includegraphics{figures/fig_aime_time}`; `[width=\columnwidth]` would scale the text up by 1 % in acmtog. The text is then 6.2–7.5 pt.
- **Exception:** `fig_taxonomy` is full text width (7.0 in, 3.45 in tall). Use it in a `figure*` with `\includegraphics{figures/fig_taxonomy}`.
- **Style.** No titles and no captions; captions are set in LaTeX. Typeface Linux Biolinum (the sans of acmart's Libertine fonts, as in captions and headings), from TeX Live's `libertine` package. Type 3 embedding, because matplotlib can embed this OTF/CFF font as Type 42 only with an invalid TrueType header. The colours come from a palette validated for colour-vision deficiency on white paper. Qwen is always blue and Inkling always orange.

| File | Planned place | Shows | Data (EXPERIMENTS.md) |
|---|---|---|---|
| `fig_taxonomy` | §3.1, Fig. 1 (`figure*`) | The team's taxonomy as a left-to-right tree: object → mechanism → technique, so a reader can follow a path ("optimize the KV cache" → 2 → 2.1 → rotated KV quantization). 5 objects, 13 mechanisms, 34 entries (15 ● exercised on the rig, 19 ○ surveyed only) | team's LaTeX draft, section "Taxonomy of optimization techniques" (pasted 2026-12-03); commented-out leaves left out |
| `fig_q3k_superblock` | §3.2, Fig. 2 | Byte layout of one Q3_K super-block and its dequantization | `block_q3_K` in `ggml-common.h`, `dequantize_row_q3_K` (b12819) |
| `fig_aime_time` | §4.4, Fig. 3 | AIME correct of 60 vs seconds per problem, single → vote, both models | E4d_fix, E10 I5; computed from the run logs |
| `fig_sensitivity` | §3.2 / §4.2 or App. C | KLD per GiB saved, by tensor family; output head 4.6× FFN up+gate | E0 |
| `fig_size_fidelity` | §4.2 or App. C | KLD vs file size: Unsloth, our mixes, mainline auto, low-rank adapters | E0, E2, E9 |
| `fig_kv_cache` | §4.2 or App. C | KLD vs KV bytes per token; 4-bit V is where the error comes from | E3b, E7 S0c |
| `fig_mtp_sweep` | §4.3 or App. C | MTP draft length: decode tok/s (mean, prose) and acceptance | E3a |
| `fig_configs` | §4.6 (next to Tab. 2) | C0 → final: decode tok/s vs KLD; the shipped point is the diamond | E6, E9, E15 |
| `fig_speculation` | §3.3 (MTP) / §4.3 | Speed-up from drafting: Qwen MTP vs Inkling DSpark (llama.cpp, Maya) | E3a, E10 I1, E14 |
| `fig_inkling_engines` | §4.3 / §5 | Inkling decode tok/s: llama.cpp vs Maya vs Maya + DSpark | E14 |
| `fig_stop_strings` | §4.5 | AIME 32 (computed) vs 56 of 60; stop strings while reasoning: 24 vs 3 of 60 | E4d, E13 |
| `fig_lmeval_stopscan` | §4.5 or App. | 3,858 lm-eval tasks: silent / loud / no plain-text stop string | E13 |
| `fig_nowait` | §4.4 or App. C | Tokens per hard problem, shipped vs NoWait | E12; per-problem data from `E12_summary.json` |
| `fig_expert_topk` | §3.3 (Top-P) / §4.3 | Static top-k: measured speed-up vs a bandwidth-bound prediction | E11 |
| `fig_vote_scaling` | App. C | Inkling: per-attempt and total decode tok/s for 1, 3, 6 parallel attempts | E10 I1, E11 |

**Notes for the captions**
- `fig_aime_time`: the error bars are *marginal* 95 % intervals: Wilson for the score, bootstrap of the mean for the time. The paper's comparisons are paired (McNemar, Newcombe, paired bootstrap), and those intervals are much narrower. Scores use the number-correct rule (team decision, E10). The Qwen vote time mixes 24 reruns with 36 reused votes (E10 I5).
- `fig_stop_strings`: the hatched bar (32 of 60) is computed, not a separate run: the same 60 E4d single attempts, each ended at the first stop string in its reasoning (24 of them), as llama-server does when it gets the client's stop strings. Exact for these attempts; a fresh run without the fix would sample new traces. The only real no-fix run (E4b, 51/60) ran under other conditions and is unexplained on AIME 2025 (EXPERIMENTS E4d).
- `fig_kv_cache`: the diamond is the shipped KV setting (q8/q8), measured here on the weights without the Q8_0 head. The KV bytes are computed from the bit widths (16 layers × 4 KV heads × 256 dims, q8_0 = 8.5 bit, q5_0 = 5.5, q4_0 = 4.5). q5/q4 is therefore 20 KiB. The E3b table in `EXPERIMENTS.md` says 22 KiB, which is the value for q5/q5. The q8/q5 and q5/q5 points come from the branch build (E7 S0c), where q8/q8 measures the same as in E3b.
- `fig_speculation`: each bar is a ratio within one protocol, but the protocols differ between engines. Qwen: 4 short prompts, sampled. Inkling in llama.cpp: 20K-token prompt. Maya: greedy.
- `fig_configs`: the diamond is the shipped configuration (v3, E9/E15): UD-Q5_K_M with a Q8_0 output head, KV q8/q8, MTP 5, probabilistic drafts, CUDA graphs on, llama.cpp b12819 plus PR #31802 (fused quantized-KV attention). It decodes at 92.3 tok/s with KLD 0.00188. The ladder reads left to right: "stock llama.cpp" is the Q5 weights without the PR and with CUDA graphs off, which did not fit in VRAM without it (E6, E7); "+ fused KV kernel, CUDA graphs" adds the PR (97.0 tok/s); the Q8_0 head then trades 4.8 % speed for −8.6 % KLD. The two right-hand points were measured A/B in one session (E15); C0, "C0 + 4-bit V cache" and "stock llama.cpp" come from E6, on another day. "C0 + 4-bit V cache" is the build plan's suggested setting on C0's weights. The labels avoid "build plan" and "pinned build", because readers do not know those documents.
- `fig_size_fidelity`: the diamond is the shipped weights file. The grey line joins the measured Pareto front. The adapter points include the adapter size.
- `fig_taxonomy`:
  - The tree is encoded in `TAXONOMY` in `make_figures.py`; edit it there when the draft changes. The script splits the branches into two columns in reading order, at the point where the taller column is shortest (currently 1–2 | 3–5).
  - The draft's tags are not drawn. Cross-references such as "→ 3.1" cannot be followed in a static image, and the training requirement ("pretraining", "training") is the "intervention" column of Tab. 1. Mention both in the caption if needed.
  - The root node ("Inference optimization of foundation models on consumer hardware") is left out, because it would read as a figure title; the caption carries it. The ●/○ legend is inside the figure.
  - Branch 6 "Foundations and analysis (not techniques)" is left out of the figure (team, 2026-12-03). If the caption mentions it, it has to say so.
