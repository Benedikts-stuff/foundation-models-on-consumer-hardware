# Qwen4-35B-A3B on the RTX 3090 for local coding (`./start.sh qwen4`)

A second model for the bundle, outside the seminar paper: Qwen4-35B-A3B (Apache-2.0, released 2026-12-04) as
Unsloth UD-IQ4_XS, served by a plain llama-server with 128K context. No gateway: the gateway's thinking budget,
vote and stop handling are built for Qwen3.8's template; for coding with OpenCode the server alone is the usual path.

## Setup

1. Build the server: `llama.cpp-patches/qwen4/README.md`.
2. Download the two shards into `gguf/qwen4/UD-IQ4_XS/` (32 GB; `bundle/models/qwen4` points there):
   ```bash
   hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-IQ4_XS/*" --local-dir gguf/qwen4
   ```
   sha256: shard 1 `513d029c…b813120c`, shard 2 `419b9385…808dc4b4` (Hugging Face LFS metadata, 2026-12-04).
3. Start: `cd bundle && ./start.sh qwen4` → `http://127.0.0.1:8080/v1`, model `qwen4`.
4. OpenCode: `bundle/opencode/opencode-qwen4.jsonc` (set `limit.context`, otherwise OpenCode never compacts; raise it to
   match `QWEN4_CTX` when you serve 262K or 524K).

## What the start command does and why

| Setting | Value | Reason (measured 2026-12-04 on this rig, desktop ≈ 0.5 GB) |
|---|---|---|
| Weights | UD-IQ4_XS, 20.5 GB on the GPU | the quant the community numbers use; 126.5 tok/s resident |
| Engram table (20.5B params) | `-ot per_layer_token_embd=CPU`, 11.5 GB in RAM | 16 rows per token are looked up; costs 1–3 % |
| Context, KV | 131072, q8_0 | 1.4 GB KV; fits with 2–4 GB to spare |
| Experts | `-ncmoe` 3 / 5 / 8 at 131K, 9 / 13 / 16 at 262K, 25 / 28 / 31 at 524K, by VRAM already in use (≤ 700 / ≤ 1600 / more MiB) + `--moe-cache-mib 1500` | 3 layers peak at 23.2 GB with a bare desktop; each layer frees ≈ 0.44 GB; the cache keeps 118 tok/s short, 97 after a 36K prompt (fixed offload: 103 / 83) |
| Speculation | MTP depth 1 | +28 % code, +38 % prose (acceptance 83–90 %); depth ≥ 2 crashes (#33673) |
| Thinking | off (`enable_thinking: false`); `QWEN4_THINK=1` turns it on | thinking-off agents use ~5× fewer tokens on SWE-bench Pro at similar scores (harness-hub) |
| Build | master a274a39 + PR #33682 | 101 tok/s at 80K and 96 at 128K instead of 74 / 62 |

Knobs (all in `start.sh`): `QWEN4_CTX`, `QWEN4_NCMOE`, `QWEN4_CACHE_MIB`, `QWEN4_LOAD_MODE`, `QWEN4_UB`, `QWEN4_KV` (f16 is as fast as q8_0 with the PR but needs ≈ 1.3 GB more at 128K: raise `QWEN4_NCMOE` to 6), `QWEN4_EFFORT` (`QWEN4_THINK=1` = high), `QWEN4_ENGRAM`, `QWEN4_SPEC`, `QWEN4_DRAFT_N`, `GW_PORT`.

## Measured decode speed (llama-bench tg128, q8_0 KV, 2 expert layers in RAM)

| Depth | master | with PR #33682 |
|---|---|---|
| 0 | 114.7 | 118.4 |
| 32K | 94.8 | 109.5 |
| 80K | 73.6 | 101.2 |
| 128K | 61.9 | 96.5 |

Prefill 4,400–4,600 tok/s at 2–8K, ≈ 3,000 tok/s at 36K prompts (synthetic). In a real OpenCode session at 131K
(3 layers in RAM, 109 requests, prompts up to 50K): 157 tok/s decode mean, 96.5 % MTP acceptance, 2,200 tok/s uncached prefill.

## 262K context (`QWEN4_CTX=262144`), measured 2026-12-04 with the PR build, q8_0 KV, desktop ≈ 0.6 GB

| Expert layers in RAM | short prompt | after 153K prompt | after 236K prompt | prefill (synthetic prompt) | VRAM peak |
|---|---|---|---|---|---|
| 9 | 127.0 tok/s | 99.5 tok/s | – | 2,670 tok/s (153K in 57 s) | 23.9 GB (too tight with a browser open) |
| 13 | 115.2 tok/s | 86.0 tok/s | 79.1 tok/s | 2,000–2,350 tok/s (236K in 118 s) | 22.2 GB |

Real source code prefills slower than the repeated synthetic prompt: 839 tok/s with 13 layers (240K tokens in 4.8 min),
because every batch then touches all experts of the RAM layers instead of a few hot ones. `start.sh` picks 9 / 13 / 16
layers at 262K by VRAM already in use. The model is trained to 1M tokens, so there is no RoPE scaling involved.

## 524K context (`QWEN4_CTX=524288`), measured 2026-12-05, real source code, desktop ≈ 0.5 GB

| Expert layers in RAM | short prompt | after 484K prompt | prefill | VRAM peak |
|---|---|---|---|---|
| 21 | does not start: the MTP draft context cannot allocate its 1 GB prefill compute buffer | | | |
| 25 | 62 tok/s | 43–46 tok/s | 495 tok/s (484K in 16.3 min) | 22.7 GB |

`start.sh` picks 25 / 28 / 31 layers above 262K. Host side the 11.5 GB engram table plus ≈ 11 GB of experts live in the
page cache (21 GB measured); 1M would need all 40 layers (≈ 29 GB) and does not fit in 32 GB.

## Package 1 of the blueprint review (configured 2026-12-06, not yet measured)

`QWEN4_BLUEPRINT_REVIEW.md` checked an external optimisation blueprint; the confirmed levers are configured in `start.sh`
and the patched server is built apart (`llama.cpp-patches/qwen4/README.md`, `build-p1/`). Nothing below is measured yet:
the GPU was busy, so every row keeps its 2026-12-04/05 baseline and an empty "after" column. Every knob restores the old
setup (`QWEN4_NCMOE=3 QWEN4_LOAD_MODE=auto QWEN4_UB=512 QWEN4_ENGRAM=iq4_nl QWEN4_EFFORT=off` with the old sampling needs
the old binary; the sampling flags have no off switch, pass your own `--temp` etc. through OpenCode instead).

| Lever | Before (measured) | Now | After (to measure) | Why |
|---|---|---|---|---|
| 131K offload | `-ncmoe 3` + 1,500 MiB cache: 157 tok/s OpenCode mean, 2,200 tok/s real prefill, 23.2 GB peak | `-ncmoe 0`, no cache (≤ 700 MiB in use); 5 / 8 layers + cache above | decode short / after 36K, prefill of the same real prompt, peak | 3 × 416 MiB experts fit into the cache entirely: it saved 0 MiB and cost 3 host syncs per token |
| Experts in RAM (262K/524K) | mmap, pageable: 839 tok/s real prefill at 262K/13 layers, 495 at 524K/25 | `--load-mode none` (pinned `CUDA_Host`; the engram stays a lazy mmap) | real prefill, decode, `free -m` | PCIe uploads from pinned memory; RAM: 13 × 416 MiB = 5.4 GB at 262K, 10.4 GB at 524K, not swappable |
| 524K ubatch | `-ub 512`: 21 layers do not start (1,021 MiB MTP prefill buffer) | `-ub 256` above 262K | try 23 / 22 / 21 layers; prefill cost | the f32 masks are [n_ctx × n_ubatch] in target and draft context: ≈ 1 GB freed ≈ 2 layers |
| Sampling | llama.cpp defaults (temp 0.8, top-k 40, min-p 0.05) | Qwen's card per mode: off = temp 0.7, top-p 0.8, top-k 20, min-p 0, presence 1.5; thinking = temp 1.0, top-p 0.95, top-k 20 | G3 | llama.cpp applies presence_penalty to the last 64 tokens only, weaker than vLLM's |
| Reasoning | `enable_thinking: false` (deprecated kwarg) | `--reasoning-effort off` (Qwen4's template levels off/low/high/xhigh); `QWEN4_EFFORT=low` etc.; OpenCode models `qwen4-low/high/xhigh` send `reasoning_effort` per request (verified against a logging endpoint) | G3 P2/P3 at low and high vs 10/11 and 8/10 | with `enable_thinking=false` set by the server a request's `reasoning_effort=low` makes the template raise |
| Engram table | bundled IQ4_NL (rel. RMSE 0.076) | Unsloth Q8_0 (21.8 GB, RMSE 0.005) at 131K, Q5_1 (15.4 GB, 0.038) at 262K, bundled above | G3, long-context probe | 0 MiB VRAM; above 262K the pinned experts plus a larger table would not fit in 30 GB RAM |
| Server build | a274a39 + #33682 (`build/`) | + #33702 (merged), #33707, #33695 (`build-p1/`) | llama-bench tg128 and pp at depth 0/32K/80K, KL | others measured +2–3 % decode for #33707 and ≈ +2 % MTP prefill for #33702 |
| Drafter | MTP depth 1 (96.5 % acceptance) | `QWEN4_SPEC=dflash2` as an option (RadixArk DFlash2, Q8_0 GGUF, blk.40 to RAM) | code / prose / edit decode vs MTP | the one RTX 3090 data point upstream has MTP ahead on short code (163 vs 132 tok/s), DFlash2 ahead on edits and thinking |

Not changed: `--ctx-checkpoints` and `--no-context-shift` (32 checkpoints and no shift are already the defaults of this build).

Files: engram tables in `gguf/qwen4/engram/` (Q5_1 on `/mnt/ml_data`, symlinked), DFlash2 checkpoint (790 MB BF16 Safetensors)
and `Qwen4-35B-A3B-DFlash2-Q8_0.gguf` (411 MB, 81 tensors, `tokenizer.ggml.pre = qwen4`, target layers 20/24/28/32/36) in
`gguf/qwen4/dflash2/`. Conversion (patch 0004 adds the capture and the tokenizer fix; the converter writes f16/bf16/q8_0 only):
```bash
cd llama.cpp-qwen4 && python3 -m venv .venv-convert && .venv-convert/bin/pip install -r requirements/requirements-convert_hf_to_gguf.txt
.venv-convert/bin/python convert_hf_to_gguf.py ../gguf/qwen4/dflash2 --target-model-dir ../gguf/qwen4/dflash2-target-meta \
    --outtype q8_0 --outfile ../gguf/qwen4/dflash2/Qwen4-35B-A3B-DFlash2-Q8_0.gguf   # target meta = Qwen/Qwen4-35B-A3B config + tokenizer-compat/
```
Patched server: `llama.cpp-qwen4/build-p1/bin/llama-server` (build 12996, commit 0d9a9a718 of the local branch `qwen4-p1`);
`bin/llama-server-qwen4` keeps pointing at the measured `build/` until the A/B (`gates/p1_measure.sh`) is done.

## Quality checks (2026-12-05; details in `model-dev/qwen4-eval/RESULTS.md`, local)

Seminar coding gate, unattended through OpenCode (`gates/run_g3_qwen4.sh`, same protocol as `gates/run_counterparts.sh`),
hidden tests from `gates/g3_evaluation`, wall time in brackets; the Qwen3.8-27B numbers are the seminar's (`gates/g3_result.md`):

| Task | Qwen4 | Qwen3.8 B (shipped) | Qwen3.8 UD-Q4_K_XL |
|---|---|---|---|
| P1 bug-fix `cachekit` | 9/9 (2 min) | 9/9 (17 min) | 9/9 (14 min) |
| P2 feature `taskflow` | 10/11 (9 min): fail-fast still runs tasks already queued in the executor | 11/11 (23 min) | 11/11 (29 min) |
| P3 from scratch `sheetengine` | 8/10 (2 min): a 3-cycle is not detected, `RecursionError` on a 2,000-cell chain | 10/10 (55 min) | 9/10 (120 min) |

Own tests 22/22, 43/43, 96/96; the P1 fix is cleaner than both seminar solutions. One incident: when its repo looked odd
the agent tried to read a neighbouring directory and OpenCode's `external_directory` permission ended the run; give it a
directory of its own.

Long context (`gates/longctx_probe.py`): real llama.cpp source with four planted or real facts (a constant, an off-by-one
bug, a two-hop value 60 % of the context apart, a real function's file). **4/4 at 240K and 4/4 at 484K tokens**, greedy,
answers 2–5 s after the one-time prefill. Not tested: whole coding tasks at 262K+, and reasoning over many distant pieces.

## Caveats

- Day-0 software (2026-12-04): llama.cpp support is one day old; re-check #33673 (MTP depth) and whether #33682 is merged.
- Numerical variance: on Qwen4 any two faithful implementations (CUDA flash-attention vs non-FA vs CPU, f16 vs q8_0 KV)
  differ by KL 0.03–0.06 and 5–15 % top-1 flips, where dense Qwen3.8-27B differs by 0.002–0.006 with none. The cause is
  the discrete routing and cell selection in the model, not a bug we could isolate. Consequence: q8_0 KV is not
  measurably worse than f16 here, and KL-vs-f16 is not a quality measure for this model; judge by task results.
- Tool calls use llama.cpp's native parser for the Qwen4 template (`--jinja`); `tool_choice` with a named tool was
  not enforced for Qwen3.5/3.8 in llama.cpp, untested here for Qwen4.
- The Qwen3.8 gateway, vote and vision profiles are untouched; `./start.sh` without arguments still serves them.
