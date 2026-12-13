<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/banner-dark.svg">
    <img src=".github/assets/banner-light.svg" alt="Foundation Models on Consumer Hardware — Running a 27B reasoning LLM on a single RTX 3090" width="100%">
  </picture>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.9%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.9+">
  <img src="https://img.shields.io/badge/llama.cpp-b12819%20%2B%20patches-000000?style=flat-square" alt="llama.cpp b12819 + patches">
  <img src="https://img.shields.io/badge/CUDA-RTX%203090%2024%20GB-76B900?style=flat-square&logo=nvidia&logoColor=white" alt="CUDA RTX 3090 24 GB">
  <img src="https://img.shields.io/badge/eval-lm--eval%200.4.13%20%C2%B7%20Inspect%20AI%200.3.292-4B32C3?style=flat-square" alt="eval lm-eval 0.4.13 · Inspect AI 0.3.292">
</p>

<p align="center"><b>One 24 GB RTX 3090, a 27B reasoning model, and a measurement behind every design decision.</b></p>

How far can a single consumer GPU go as a local reasoning and coding machine? We built a serving stack for Qwen3.8-27B on a patched llama.cpp — measured quantization, an 8-bit KV cache, MTP self-speculative decoding, an upstream fused-KV kernel, and an OpenAI-compatible gateway with budget forcing and voting — and backed each choice with 32K-token KL divergence and paired AIME statistics. Against the community default (UD-Q4_K_XL) the shipped configuration decodes 15 % faster at 51 % lower KL divergence, for 2.5 GB more weights and 106K instead of 131K tokens of context, and solves 56/60 AIME 2024+2025 problems in a single attempt.

<p align="center"><img src=".github/assets/configs.png" alt="Mean KLD against decode speed for the configuration ladder: the community default C0 at 80.2 tok/s and KLD 3.9e-3, the shipped configuration at 92.3 tok/s and KLD 1.9e-3" width="85%"></p>
<p align="center"><i>Configuration ladder from the community default (C0) to the shipped setup. Sources: EXPERIMENTS.md E6, E9, E15.</i></p>

## Highlights

- **Measured quantization.** A sensitivity sweep over 8 tensor families (KLD at 32K tokens against a Q8_0 reference) found the output head to be the most sensitive family per GiB, 4.6× FFN up+gate. Splicing our own Q8_0 head into Unsloth's UD-Q5_K_M cut KLD by 8.6 % for +308 MB (`quant/`, `experiments/splice_tensor.py`, EXPERIMENTS.md E0/E9).
- **Stdlib-only gateway** (`bundle/gateway.py`): thinking budget with budget forcing, client stop strings applied to the answer only, a 3-attempt batched vote that stops as soon as two finished attempts agree, completion of attempts that end inside the thinking block, profile switching (fidelity / deep / vote / vision) and a time ladder. Tested end to end against a fake llama-server (`bundle/test_gateway.py`).
- **llama.cpp work** (`llama.cpp-patches/`): streaming KLD in `llama-perplexity`, so 32K tokens × 248K vocabulary fit in 32 GB RAM with byte-identical results; a cherry-picked fused quantized-KV flash-attention kernel (upstream PR #31802: −374 MiB VRAM, +16 % decode at 59K depth, bit-identical greedy output); a slot-order patch that keeps the three vote attempts in one forward pass (`experiments/patch_p2_slot_order.patch`).
- **Fits a shared 24 GB card.** MTP self-speculation at n-max 5 decodes 2.32× faster than without it (E3a, short prompts). Measured peaks of the shipped v3 weights are 23,869–23,993 MiB (EXPERIMENTS.md E9, E15), with the desktop on the same GPU; `bundle/start.sh` switches to the smaller fallback weights at 131K context when other processes hold more than 700 MiB.
- **Paired statistics.** Exact McNemar tests and bootstrap CIs for every AIME comparison (models, single attempt vs vote, gateway fixes, NoWait). The five AIME summary files recompute byte for byte from the committed logs (`tools/check_offline.sh`).

## Quickstart

No GPU is needed for the checks: the gateway runs against a fake llama-server, and the analyses run on the committed logs.

```bash
git clone https://github.com/Benedikts-stuff/foundation-models-on-consumer-hardware
cd foundation-models-on-consumer-hardware
tools/check_offline.sh
```

`check_offline.sh` works on a temporary copy and leaves the checkout untouched. It runs the gateway and stop-proxy self-tests, the analysis unit tests and the allocation self-check, then recomputes the five AIME summaries and compares them byte for byte with `experiments/results/` (this last step needs Python 3.12 or newer and is skipped otherwise). The pieces also run on their own:

```bash
python3 bundle/test_gateway.py           # gateway rules against a fake llama-server
python3 bundle/stop_proxy.py --self-test # stop strings on the answer only, for the server-only configurations
(cd quant && python3 allocate.py 20.0)   # greedy bit allocation from the committed sensitivity sweep
```

Serving the model needs an NVIDIA GPU with 24 GB, the patched `llama-server` (build steps in `llama.cpp-patches/README.md`) and the GGUF files listed in `MATRIX_PROTOCOL.md` §6–7. `bundle/README.md` covers the launcher (`bundle/start.sh`, OpenAI-compatible API on port 8080 with the models `qwen38` and `qwen38-vote`) and how to point lm-eval, Inspect AI and OpenCode at it.

## How it works

```mermaid
flowchart LR
  subgraph build["Build the weights (offline)"]
    BF16["Qwen3.8-27B BF16<br/>55.6 GB"] --> Q8["Q8_0 reference"]
    Q8 --> SWEEP["Sensitivity sweep<br/>8 families, KLD@32K<br/>quant/sweep.sh"]
    SWEEP --> HEAD["Output head:<br/>most sensitive per GiB"]
    HEAD --> SPLICE["Splice Q8_0 head into<br/>Unsloth UD-Q5_K_M<br/>splice_tensor.py"]
    SWEEP -.-> MIX["Our per-family mix<br/>allocate.py: rejected,<br/>worse than UD-Q5_K_M"]
    SPLICE --> GGUF["q38-Q5KM-headQ8.gguf<br/>20.18 GB"]
  end
  subgraph serve["Serve (online)"]
    CLIENT["lm-eval / Inspect AI /<br/>OpenCode"] -->|"OpenAI API :8080"| GW["gateway.py<br/>budget forcing, answer-only stops,<br/>vote x3 + early stop, profiles"]
    GW -->|":8081"| LS["llama-server b12819<br/>+ PR #31802, MTP n-max 5,<br/>KV q8_0/q8_0"]
  end
  GGUF --> LS
```

The weights come from a measurement, not a recipe: our own per-family allocation lost to Unsloth's per-layer mix (KLD 0.00280 vs 0.00209 at the same size, E0), so the shipped file is UD-Q5_K_M with only `output.weight` replaced. At serving time the gateway owns the llama-server process and restarts it in the profile a request needs. It treats the client's `max_tokens` as the answer budget and adds a thinking budget of 30,720 tokens on top. Client stop strings never reach the server: llama-server would also match them inside the reasoning.

## Results

| | Qwen3.8-27B (shipped) | Community default (C0)¹ | Inkling-2-Mini (challenger) |
|---|---|---|---|
| Weights | 20.18 GB (BF16: 55.6 GB) | UD-Q4_K_XL, 17.66 GB | UD-Q4_K_XL, 17.63 GB |
| KLD@32K vs Q8_0 | 0.00188 | 0.00387 | – |
| Decode | 92.3 tok/s (4 short prompts) | 80.2 tok/s (same prompts) | 66.8 tok/s (20K prompt)² |
| Max context on the card | 106K | 131K | 262K |
| AIME 2024+2025, single attempt | 56/60, 191 s per problem | – | 57/60, 138 s per problem³ |
| AIME 2024+2025, vote of 3 | 59/60, 483 s per problem⁴ | – | 56/60, 272 s per problem³ |

¹ C0 ran on another day on the pinned llama.cpp build (E6), so the comparison with E15 crosses sessions.

² Different protocol from the Qwen number (long prompt instead of short prompts).

³ Number-correct scoring, the paper's rule. Strict lm-eval scoring gives Inkling 55 and 53. Qwen vs Inkling: single p = 1.0, vote p = 0.25 (exact McNemar); under strict scoring Qwen's vote lead is significant (p = 0.031).

⁴ The vote time mixes reruns and reused votes. Qwen single vs vote: p = 0.25.

Sources: `experiments/results/E4d_summary.json`, `INK5_summary.json`, `E15.tsv`, `E6_speed_C0.json`, `E6_kld_C0.json`, `MODEL_CARDS.md`, `EXPERIMENTS.md` E6/E9/E15.

**Evaluation pitfalls.** Two scoring details moved the results more than any model choice:

<p align="center"><img src=".github/assets/stop-strings.png" alt="Bar chart: 32 of 60 AIME problems correct when stop strings are sent to the server (computed) vs 56 when they act on the answer only; 24 of 60 Qwen attempts and 3 of 60 Inkling attempts wrote a stop string while thinking" width="70%"></p>

- lm-eval's AIME task sends the stop string `Question:`, which the model writes while it re-reads the prompt. 24 of 60 attempts did so inside their reasoning. Sent to the server, it would have cut those attempts off and dropped the score from 56 to 32/60 (computed from the same attempts; exact McNemar p = 1.2e-7). Across lm-eval, 3,304 of 3,858 `generate_until` tasks with a stop list send such a prose stop string (`E13_stopscan.json`).
- Strict answer-format scoring costs Inkling 2–3 problems per run (`\boxed{m+n=371}`-style answers, `MODEL_CARDS.md`).

Also measured: NoWait reflection-token suppression on the 20 hardest problems saves 15 % of the completion tokens (geometric mean, 95 % CI 7–23 %) with 18 vs 17/20 correct, p = 1.0 (`E12_summary.json`). A blind coding gate (G3) compared an earlier mix of our own, not the shipped file, with UD-Q4_K_XL: 240 vs 233 of 300 rubric points, not significant with 3 pairs (`gates/g3_result.md`).

## Project structure

```text
bundle/                 the shipped system: gateway.py, stop_proxy.py, server profiles, start.sh, tests
llama.cpp-patches/      build recipe and patches on llama.cpp b12819 (streaming KLD, upstream PRs #32626 and #31802;
                        our P2/P5 patches are in experiments/)
quant/  calib/          held-out text, sensitivity sweep, allocation, calibration set builder
experiments/            one runner per experiment, analysis scripts, results/ and logs/
gates/                  acceptance gates G1/G2/G8 and the blind coding test G3 (tasks, hidden tests, rubric)
stage0/                 measurements of the upstream kernel PR before adoption
tools/check_offline.sh  every check that runs without a GPU
paper/                  seminar paper outline, draft and figures
research_notes/         architecture note on Qwen3.8 and Inkling
EXPERIMENTS.md          every experiment: question, setup, results, decision (E0–E15)
MODEL_CARDS.md          the two final models: configuration, changes, fixes, results
IMPLEMENTATION_LOG.md   chronological log of all steps
MATRIX_PROTOCOL.md      protocol and freeze manifest for follow-up benchmarks (incl. GGUF hashes)
requirements-eval.txt   package versions of the evaluation environment (lm-eval, Inspect AI)
build_plan.tex/.pdf     the original build plan
```

## Background

A university seminar paper (3 ECTS, written as a team in November and December 2026; working title in `paper/OUTLINE.md`): a survey of LLM inference techniques for consumer GPUs, plus what they deliver on one machine. The rig is an AMD Ryzen 9 5950X with an RTX 3090 (24 GB) and 32 GB DDR4; the CPU has no integrated GPU, so the desktop shares the card.

Not in this repository: model weights, the Python environment, llama.cpp checkouts, server logs and lm-eval caches, the low-rank adapters from E2 (several GB), and most research notes. The docs still name these files at their original locations (for example `gguf/` and `llama.cpp-branch/`); they are not part of this repository.

## Third-party material

- Model weights: Qwen3.8-27B is Apache-2.0; for Inkling-2-Mini see the vendor's model card.
- llama.cpp and the upstream patches: MIT, authors as stated in each patch.
- `quant/heldout.txt`: WikiText-2 test text (Merity et al., 2016; CC BY-SA 3.0) and C++/Python source from llama.cpp (server and gguf-py; MIT).
- `chat_template.jinja`: the model's chat template from the Qwen release.

<p align="center"><sub>Built by <a href="https://github.com/Benedikts-stuff">Benedikt Engel</a></sub></p>
