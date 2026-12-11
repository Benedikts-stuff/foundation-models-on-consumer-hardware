# Benchmark matrix: protocol and handover

**Decision (team, 2026-12-01):**
- The paper is written from the rig results alone.
- The full matrix C0–C4 (§1–§7) is not run for this paper. It stays prepared for a later, larger setting.
- If there is time before the paper, one optional run follows, §0: coding, Qwen vs Inkling.

**Fixed on 2026-11-30 for both:** stop-string and sampling handling (§2), scoring (§3), statistics (§4).

**Speed and VRAM** numbers are hardware-specific. They come from the existing rig measurements (EXPERIMENTS.md E1, E3a, E6–E8, V9b); there are no new speed sweeps (scope cut, 2026-11-30).

## 0 Optional run before the paper: coding, Qwen vs Inkling

**Goal.** Fill the one open row of the trade-off table (`paper/OUTLINE.md` §5.4, "Coding: not measured"). Does the AIME tie hold on code?

**Addendum 2026-12-05 (user):** Qwen4-35B-A3B joins the comparison as a third system, with the same AIME measurements as Qwen3.8 and Inkling first (1 GPU day budgeted; `IMPLEMENTATION_LOG.md` #120). Its launch is `bundle/start.sh qwen4` in the `qwen4-local-setup` worktree; the gateway does not yet handle its template, see #120.

**Systems.** Both run behind the same gateway, as in E4d_fix and E10 I5, with the same thinking budget (30,720 + 8,192) and the same fixes. Single attempt only: the vote did not pay off for Inkling, and its gain for Qwen was not resolved.

| | Launch | Gateway settings (both models: `GW_NO_ADAPT=1 GW_LADDER_AT=1000000,1000000,1000000`, which turns the time ladder off) |
|---|---|---|
| Qwen3.8-27B | `bundle/start.sh`, model `qwen38` | default (`GW_EFFORT=xhigh`) |
| Inkling-2-Mini | `python3 bundle/gateway.py` with `GW_PROFILES=experiments/profiles-inkling-i5.json` (fidelity profile without drafter) | `GW_EFFORT=high` |

- Without `GW_LADDER_AT` the gateway halves the thinking budget after 150 minutes (level 2), so the late problems of a long run would get less thinking.
- `profiles-inkling-i5.json` holds absolute model paths (`/mnt/ml_data/inkling/…`). Adjust them on another machine.
- Log one `GW_SINGLE_LOG` per model into the run directory.

**Benchmark.**
- LiveCodeBench code generation, run with its own runner against the gateway's OpenAI-compatible endpoint.
- Only problems released after the later of the two models' release dates, so neither model can have seen them. Record the date window.
- From these, 100 problems (all of them if fewer), drawn with `random.Random(1206)`.
- One sampling seed per problem. Record the dataset revision and the drawn problem IDs before the first model runs.

**Check before the run (on CPU, before any GPU time):**
- The runner must not stream. The gateway's `close_thinking()` and the stop rule do not cover streamed requests (bundle README). If streaming cannot be switched off, stop and decide.
- The runner's `max_tokens` must be ≥ 8,192. The gateway reads it as the answer budget, caps it at 8,192 and adds the thinking budget on top. A smaller value would cut long code answers.
- The client's temperature does not matter: the gateway uses the model's own sampling values.

**Score and statistics.**
- pass@1 by LiveCodeBench's unit tests.
- Answers whose code could not be extracted (no code block) are counted per model as format failures. This is the coding analogue of the AIME `\boxed{}` losses.
- The comparison is paired by problem: exact McNemar and the Newcombe paired score interval (§4).
- Decision rule as in §4. As on AIME, the paper presents the two models as trade-offs, not as a winner.

**Time per task.**
- Seconds on another GPU do not compare with the rig. Report thinking and answer tokens per problem from the gateway logs.
- For the rig estimate, divide tokens by the effective rates measured on the rig (I5: Qwen 82.2, Inkling 68.0 tok/s incl. prefill), and label the result as an estimate.

**Cost.** At the AIME times on a 3090 (191 and 138 s per problem), about 9 h for both models together.

**Downloads.** The LiveCodeBench runner and dataset need an explicit OK for each file (name, source, size) on the machine that downloads them. The model files are the frozen ones (§6, §7).

**Records.** Gateway and server logs, the runner's raw outputs, drawn IDs, dataset revision, commit and patch hashes, GPU and driver.

---

**The full matrix (§1–§7)** is prepared for later and not run for this paper. Items marked **[confirm]** stay open until then.

## 1 Configurations (build plan, "Configurations")

Every configuration uses the same server binary (§6), so only the configuration differs. C0–C3 share the model-card sampling (temperature 1.0, top-p 0.95, top-k 20, min-p 0) and the template's default effort (`xhigh`).

| | What | Server args (besides the `common` args in `bundle/profiles.json`) | In front of the server |
|---|---|---|---|
| C0 | Base as anyone would run it: `UD-Q4_K_XL` | `-c 131072 -np 1 -ctk q8_0 -ctv q8_0 --spec-type draft-mtp --spec-draft-n-max 2` (E6 "C0") | `stop_proxy.py` |
| C1 | Reference: `Q8_0` | as C2; partial CPU offload only if it does not fit | `stop_proxy.py` |
| C2 | Our quant, server only | `./start.sh --server-only` (fidelity profile, `main.gguf`) | `stop_proxy.py` |
| C3 | Full system | `./start.sh` (gateway), model `qwen38` | gateway (same stop and sampling rules built in) |
| C4 | Other models (plan list) | each at a Q4-class GGUF, its vendor sampling, its strongest thinking mode | `stop_proxy.py` |

- **[confirm]** C3 runs `qwen38` (single attempt, the shipped default). `qwen38-vote` is opt-in, and its gain was not resolved (E4d), so it is an optional extra row only.
- **[confirm]** Inkling-2-Mini as an extra C4 row is optional. The paper presents it as a tie with Qwen on AIME (E10 I5), and a matrix row would add coding and GPQA evidence. If it runs, it uses the I5 profiles (`experiments/profiles-inkling-i5.json`: no drafter, vote without `-kvu`).
- **Harness defaults, neutralized for every configuration** (found 2026-11-30 while writing this protocol). lm-eval's chat client has three defaults that would hit only the server-only configurations, because the gateway already neutralizes all three for C3. Left in place, they would show up as a gain of "our system":

  | lm-eval default | Effect without the gateway | Fix |
  |---|---|---|
  | `max_gen_toks` 256 when a task sets none (all GPQA variants; AIME sets 32,768) | thinking is cut after 256 tokens, so almost no GPQA answer is left | `--gen_kwargs max_gen_toks=38912` for every configuration |
  | always sends `temperature`, 0 unless the task sets it (AIME and GPQA ask for 0.0) | greedy decoding instead of the server's model-card sampling; Qwen advises against greedy decoding with thinking | `stop_proxy.py` drops the client's sampling values, as the gateway does (`GW_FORCE_SAMPLING`) |
  | stop strings such as "Question:" | the server matches them inside the reasoning, so the answer comes back empty (E13) | `stop_proxy.py`, §2 |

  - Our own measurements are not affected: every AIME run (E4, E4d, E12, E10) went through the gateway, and the E13 reproduction sent no temperature.
- **Output budget, for every configuration:**
  - Pass `--gen_kwargs max_gen_toks=38912` to lm-eval. lm-eval's default `max_gen_toks` would otherwise cut the thinking of the server-only configurations.
  - 38,912 tokens is C3's total (thinking 30,720 + answer 8,192). The gateway reads the client's value as its answer budget and caps it at 8,192.
  - C3 additionally forces an answer at its thinking cap. That is part of the system being measured.

## 2 Stop strings and sampling (decided 2026-11-30)

- **Launch:** the server listens on 8081 and the proxy on 8080, so the clients' `base_url` is the same for every configuration.
  ```
  python3 bundle/stop_proxy.py 8081 8080 <run_dir>/stop_proxy.jsonl
  ```
- **Self-test before each run:** `python3 bundle/stop_proxy.py --self-test`.
- **Why:** llama-server matches client stop strings inside the reasoning too. lm-eval's AIME and 3 of its 9 GPQA variants send strings like "Question:", which ends attempts inside the thinking block with no answer (E9, E13). In the E4d run, Qwen scored 56/60 with the rule and 32/60 without it.
- **What the proxy does:**
  - It removes `stop` from the request, cuts the answer at the first stop string afterwards, and logs `stop_in_reasoning` for each choice.
  - It drops the client's `temperature`, `top_p`, `top_k`, `min_p` and `do_sample`, so the server's launch values apply: the model card for C0–C2, the vendor values for C4. Dropped values are logged (`dropped_sampling`).
  - Nothing else changes: no budget, no vote.
  - It refuses streamed requests with a 400 error, so a client that streams fails loudly instead of being scored differently.
- **Both numbers from one run:**
  - The paper's score uses the rule.
  - The score "as anyone would run it" counts every item with `stop_in_reasoning >= 0` as unanswered. This is exact, because generation is identical up to that point. It goes to paper §5.5.

## 3 Scoring (decided 2026-11-30, after E10 I5)

- **Primary score:** the answer counts when its content is right, whatever its format.
  - Numeric answers (AIME-style): the last integer of the final answer equals the target. The final answer is the gateway's `final_answer()`, logged as `final` by the gateway and by the proxy.
  - Multiple choice (GPQA): the last standalone option letter A–D in the answer text.
  - ARC-AGI: exact grid match.
  - LiveCodeBench: the unit tests.
- **Strict score:** the harness's own score is kept and reported too (appendix).
- **Format violations:** counted per configuration. In the paper they are a usability number, not a quality number. Inkling lost 2–3 of 60 AIME problems to format, Qwen 0.
- The same scorer applies to every configuration.
- shortcut: the lenient GPQA letter scorer is specified here but not written yet. Write it before looking at any matrix result.

## 4 Statistics and thresholds (fixed)

- **Pairing:** every comparison is paired on the same items.
- **Time per task:** ratio of mean seconds with a paired bootstrap 95 % CI (10,000 resamples, seed 0; as `experiments/analyze_ink.py`).
- **Quality differences:**
  - **Newcombe paired score interval (method 10)** at 95 %, plus exact McNemar.
  - Not the percentile bootstrap: with few discordant items it is too narrow. E10 I5 had 3 of 60 items differing, and the bootstrap gave [−3.3, +8.3] where Newcombe gives [−5.6, +9.6].
- **Decision rule (EXPERIMENTS.md):**
  - A slower system needs a resolved lead (CI excludes 0).
  - A faster system needs to be ≥ 10 % faster with that lead resolved, and non-inferior within 5 points (lower bound > −5).
  - Otherwise the result is undecided, and the shipped system stays.
- **Headline claims (build plan):**
  - C2 vs C0: same memory class, better fidelity.
  - C3 vs C0: same hardware, better answers.
  - Null results are reported as such.

## 5 Benchmarks, subsets, seeds (full matrix, later) **[confirm]**

The build plan asks for HLE (text), ARC-AGI (public evaluation), GPQA Diamond and LiveCodeBench. A 200-question reasoning set at `xhigh` takes about 9 h per configuration on the 3090. For a 5–6-page paper, the proposal is a minimal matrix that still carries the two headline claims:

| Priority | Benchmark | Items | Configurations | ~Cost on a 3090 |
|---|---|---|---|---|
| 1 | GPQA Diamond (lm-eval generative CoT variant; record the task name) | all 198, no subset | C0, C2, C3 | ~27 h |
| 2 | LiveCodeBench, problems released after the model's cutoff | 100, seed 1206 | C0, C3 | ~10 h |
| 3 | HLE text-only | 200, seed 1206 | C0, C3 | ~18 h |
| 4 | C1, C4, ARC-AGI | as in the plan | as in the plan | only if time remains |

- **Subset draw:** shuffle the item IDs with `random.Random(1206)` and take the first n. Record the dataset revision (HF commit hash) and the drawn IDs in the run directory before the first configuration runs.
- **Sampling seeds:** one per item. Paired comparison over items absorbs the variance. The plan's "three seeds" is dropped for cost; **[confirm]**.
- **Downloads:** datasets (HLE and GPQA are gated on Hugging Face) and the C4 GGUFs need explicit OK for each file (name, source, size) on whichever machine downloads them.

## 6 Freeze manifest (state of 2026-11-30; re-check on 2026-12-06)

**Server build** (`bundle/bin/llama-server` → `llama.cpp-branch/build-v3/bin/llama-server`):
- Source: commit `549697e6900f28a9f34a5f2e4c517a47142f6d22` ("cherry-pick PR #31802"). It sits on `718b68777` (#32626), on `b12819`.
- Two uncommitted patches in the working tree: `experiments/patch_p2_slot_order.patch` (`tools/server/server-context.cpp`) and `experiments/patch_p5_q4_0_lsq_scale.patch` (`ggml/src/ggml-cuda/cpy-utils.cuh`).
  - sha256 of `git diff`: `090566f69f8584d9249124e00d8c9a2591f9b0ab359ef314af8417b35f881a7c`.
  - Patch file sha256: p2 `8557838d6d36de2eefd5c55490962988a98c36cf7ef27f5af5e21a6f6ddec36b`, p5 `2cfb7dae860506c966f44799a81fb1712839bd72b9e0cedffa2c2b299d60dd35`.
- CMake: `Release`, `GGML_CUDA_FA=ON`, `GGML_CUDA_FA_QUANTS=q4_0-q4_0,q8_0-q8_0,f16-f16,bf16-bf16,q8_0-q4_0,q5_0-q4_0,q8_0-q5_0,q5_0-q5_0`, `GGML_NATIVE=ON`, `CMAKE_CUDA_ARCHITECTURES=86`.
- On another machine:
  - Build the same source with these flags and that GPU's architecture.
  - Outputs are then the same up to floating-point differences between GPUs. Record the GPU model and driver.
- The plain pinned mainline build (`llama.cpp`, `00201974578d4429047853e4ff5ad0e9e14b4cf2`) is not used in the matrix.

**Files** (sha256 in §7):

| File | Role | Bytes |
|---|---|---|
| `gguf/q38-Q5KM-headQ8.gguf` (`bundle/models/main.gguf`) | C2, C3 | 20,178,795,424 |
| `gguf/Qwen3.8-27B-UD-Q4_K_XL.gguf` (`bundle/models/fallback.gguf`) | C0; C3 fallback | 17,659,407,264 |
| `gguf/mmproj-F16.gguf` (`bundle/models/mmproj.gguf`) | vision profile | 927,607,488 |
| `/mnt/ml_data/qwen38/Qwen3.8-27B-Q8_0.gguf` | C1 | 29,047,085,824 |
| `/mnt/ml_data/inkling/Inkling-2-Mini-UD-Q4_K_XL.gguf` | §0 Inkling (no drafter, no mmproj needed) | 17,629,760,736 |
| `bundle/` (gateway.py, stop_proxy.py, profiles.json, start.sh) | C0–C4 | — |

**Settings on the external machine:**
- Run C3 with `GW_NO_ADAPT=1`. Otherwise `start.sh` picks the fallback weights when the desktop holds VRAM.
- Log `GW_SINGLE_LOG`, `GW_EMPTY_LOG` and `GW_VOTE_LOG` into the run directory.

**Records per run** (build plan): raw outputs (`--log_samples`), proxy or gateway logs, server logs, commit and patch hashes, launch commands, the GPU and driver, and the drawn item IDs.

## 7 sha256

Computed 2026-11-30 ~23:57 (`sha256sum`):
```
eafb6ded02a4a676d78a8648ced171ae5e352e757ce5a4e067e373c794cc5eb5  gguf/q38-Q5KM-headQ8.gguf
2a5f3565f39cf885103da591182c1266da64745737b42b452fd3e675369f1211  gguf/Qwen3.8-27B-UD-Q4_K_XL.gguf
cbb841a9ee0636b2ec172f5bb8df2ea8dfeb01e90fe7c6126581d662a0b4e43e  gguf/mmproj-F16.gguf
10c10037dd5d601bd0c146024486deed5de8df30ded669214162085b55cf723d  llama.cpp-branch/build-v3/bin/llama-server
889169cfc9258386aa265765da8d1b7446edca9ce1d4a732b5d18de1989c3b5c  /mnt/ml_data/qwen38/Qwen3.8-27B-Q8_0.gguf
e64276656f072e9b2197a61723667cbdb71da66a716ffd966e572c21088f3cd3  /mnt/ml_data/inkling/Inkling-2-Mini-UD-Q4_K_XL.gguf
```
Re-check on 2026-12-06 and on the external machine after copying.
