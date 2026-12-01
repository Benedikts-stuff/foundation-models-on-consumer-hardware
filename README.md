# Foundation models on consumer hardware

How far can one RTX 3090 (24 GB) go as a local reasoning and coding machine? This repository contains the system we built for the question, the experiments behind every design decision, and the outline of the seminar paper that reports them.

The shipped system runs **Qwen3.8-27B** behind an OpenAI-compatible gateway. Its components:
- a custom quantization;
- tuned llama.cpp server profiles;
- MTP self-speculative decoding;
- an upstream kernel patch.

**Inkling-2-Mini** (looped MoE, native NVFP4) was evaluated as a challenger with the same serving stack.

## Results in brief

| | Qwen3.8-27B (shipped) | Inkling-2-Mini |
|---|---|---|
| Weights | 20.18 GB (BF16: 55.6 GB), KLD@32K vs Q8_0 0.00188 | 17.63 GB |
| Decode, short prompts | 97.4 tok/s (community default: 80.2) | 66.8 tok/s |
| Max context on the card | 106K | 262K |
| AIME 2024+2025, single attempt | 56/60, 191 s per problem | 57/60, 138 s per problem |
| AIME, vote of 3 | 59/60, 483 s | 56/60, 272 s |

- The two models tie on AIME. Neither difference is statistically resolved.
- Two evaluation pitfalls changed the scores more than any model choice:
  - Stop strings are matched inside the reasoning: 56 vs 32/60 (EXPERIMENTS.md E13).
  - The answer format is scored strictly (E10).
- `MODEL_CARDS.md` lists every change and fix per model.

## Layout

| Path | Contents |
|---|---|
| `bundle/` | The shipped system: `gateway.py` (stdlib Python), `stop_proxy.py`, server profiles, launcher, tests. Start here: `bundle/README.md` |
| `llama.cpp-patches/` | The patches on llama.cpp `b12819`, with their upstream sources (PRs #31802, #32626) |
| `quant/`, `calib/` | Calibration set builder, sensitivity sweep, allocation, KLD tooling |
| `stage0/` | Measurements of the upstream kernel PR before adoption |
| `gates/` | Acceptance gates, including the blind coding test (G3) with its tasks, hidden tests and rubric (`gates/g3_evaluation/`) |
| `experiments/` | One runner per experiment, analysis scripts, results (`experiments/results/`) |
| `EXPERIMENTS.md` | Every experiment: question, setup, results, decision |
| `IMPLEMENTATION_LOG.md` | Chronological log of all steps and decisions |
| `MODEL_CARDS.md` | The two final models: configuration, changes, fixes, results |
| `MATRIX_PROTOCOL.md` | Protocol and freeze manifest for follow-up benchmarks |
| `paper/OUTLINE.md` | Outline of the seminar paper |
| `requirements-eval.txt` | Package versions of the evaluation environment (lm-eval 0.4.13, Inspect AI 0.3.292) |
| `build_plan.tex` / `.pdf` | The original build plan |

## Running the bundle

Requirements: an NVIDIA GPU with 24 GB, CUDA, Python 3. Steps:
1. Build `llama-server` as described in `llama.cpp-patches/README.md`.
2. Download the GGUF files listed in `MATRIX_PROTOCOL.md` §6 from [unsloth/Qwen3.8-27B-GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF). The main file is rebuilt with `experiments/splice_tensor.py`, and its sha256 is listed in §7.
3. Place the files so that the symlinks in `bundle/bin/` and `bundle/models/` resolve.
4. Start the bundle:
   ```bash
   cd bundle && ./start.sh
   ```
   This serves `http://127.0.0.1:8080/v1` with the models `qwen38` and `qwen38-vote`. `bundle/README.md` covers clients (lm-eval, Inspect, OpenCode) and settings.

The evaluation environment is installed from `requirements-eval.txt`; its header has the command.

## Not in this repository

- Model weights.
- The Python environment.
- llama.cpp checkouts.
- Server logs and lm-eval caches.
- The low-rank adapters from E2 (several GB).
- Most research notes.

Paths in the docs that point there are kept as written.

## Licenses and third-party material

- Model weights: Qwen3.8-27B is Apache-2.0; for Inkling-2-Mini see the vendor's model card.
- llama.cpp and the upstream patches: MIT, authors as stated in each patch.
- `quant/heldout.txt` is an excerpt of WikiText (Merity et al., 2016; CC BY-SA 3.0).
- `chat_template.jinja` is the model's chat template from the Qwen release.
