# Gate G3 result: our quant B vs UD-Q4_K_XL (blind, paired, 3 coding tasks)

**Verdict: G3 passes as "equal or better", not as "better".** B wins 2 of 3 pairs, 240 vs 233 of 300 rubric points, and 30/30 vs 29/30 hidden tests. With 3 pairs, each decided by one major bug, this is not statistically significant. Together with the 27 % lower KLD at 32K (step 28), the evidence supports shipping B, subject to the VRAM caveat (CUDA graphs off).

## Setup
- **Tasks:** `~/coding_test` problems 1–3, with hidden tests in `_evaluation` (now `g3_evaluation/`); pristine copies in `g3_originals`.
- **Pairing:** each task once per model.
  - Team sessions P1-1, P1-2, P2-1 ran in the OpenCode TUI.
  - Counterparts `*-C` ran via `opencode run`.
  - Neither had human input. Both used the PROMPT.md from the task folder, the Build agent and the default gateway (review pass on).
- **Grading:** one independent reviewer per task saw both solutions as X/Y (random order, `g3_review/.labels`). Each used the rubric from `_evaluation/RUBRIC.md` (45/20/20/15). Every claimed correctness bug needed a reproducer.
  - The main findings were re-run by hand: P1 LFU `select_victim() -> None`, P2 fail-fast `SKIPPED` for running tasks, P3 OverflowError escaping `set_cell`, P3 O(N²) recompute.
  - The model keys (`bundle/logs/blind-key*`) were opened only after all grades were final.

## Results
| Task | Model | Session | Hidden | Own tests | Rubric /100 | Corr. 1–5 | Qual. 1–5 | Team grade (corr/qual) | Decisive finding |
|---|---|---|---|---|---|---|---|---|---|
| P1 bug-fix | **B** | P1-1-C | 9/9 | 24/24 | **87** | 4.5 | 4 | – | LFU fix correct (fuzz 500/500); per-`set` tag scan ~150x slower on new keys |
| P1 bug-fix | UD | P1-1 | 9/9 | 34/34 | 69 | 2.5 | 3.5 | 4 / 4.5 | **LFU min-freq bug brings Issue #3 back** (wrong victim 500/500 fuzz, cache exceeds max_size); `invalidate_prefix` regression |
| P2 feature | B | P1-2 | 11/11 | 69/69 | 73 | 3 | 3.5 | 4 / 4.5 | **fail-fast marks running tasks SKIPPED** (`runner.py:114`, name vs Future keys); `max_workers=1` leaves caller thread |
| P2 feature | **UD** | P1-2-C | 11/11 | 41/41 | **89** | 4.5 | 4 | – | fail-fast correct (random DAG 0/400 violations); NaN timeout accepted; timed-out thread blocks exit |
| P3 from scratch | UD | P2-1 | 9/10 | 325/325 | 75 | 3.5 | 4 | 4 / 4.5 | `_` not allowed in identifiers (hidden test); OverflowError / RecursionError escape `set_cell`; plain `pytest` broken |
| P3 from scratch | **B** | P2-1-C | 10/10 | 265/265 | **80** | 4.5 | 3.5 | – | all hidden tests; errors become CellError; **O(N²) full recompute** (2000-cell chain 4.9 s vs 0.04 s); `9^9^9` hangs |
| **Sum** | **B** | | **30/30** | | **240** | mean 4.0 | 3.67 | | |
| **Sum** | UD | | 29/30 | | 233 | mean 3.5 | 3.83 | | |

## Notes
- **Team grades.** They were 4 / 4.5 for every team session, including P1-1 and P1-2, whose team justifications name the very bugs that decide those pairs. The rubric points separate the solutions more clearly.
- **Caveats for pair 1 (P1-1).** It ran with CUDA graphs on, the others with graphs off. It also hit the Deep-profile bug after the task was complete. Neither affects the code produced.
- **Run-to-run variance.** Each model's worst result is a single logic bug in an otherwise strong solution (B in P2, UD in P1). The difference between runs of the same model is probably as large as between the models. More pairs, or the benchmark matrix, are needed for a real claim.
- **Wall-clock time** (14/29/120 min UD, 17/23/55 min B) is not comparable: the front-ends differed and runs are stochastic.
