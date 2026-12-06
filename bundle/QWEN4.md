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
3. Start: `cd bundle && ./start.sh qwen4` (llama.cpp reference, 131K–524K) or `./start.sh qwen4-strata` (Strata + GSQ-RCO
   IQ3_XXS, 262K int8 on the GPU, ~2× faster in OpenCode; see §Strata below) → `http://127.0.0.1:8080/v1`, model `qwen4`.
4. OpenCode: `bundle/opencode/opencode-qwen4.jsonc` for 131K (`./start.sh qwen4`) or
   `bundle/opencode/opencode-qwen4-strata.jsonc` for 262K (`./start.sh qwen4-strata` or `QWEN4_CTX=262144 ./start.sh qwen4`).
   `limit.context` must match the server so OpenCode compacts at the end of the window rather than halfway or too late.

## What the start command does and why

| Setting | Value | Reason (measured 2026-12-04 to 2026-12-06 on this rig, desktop ≈ 0.5–0.7 GB) |
|---|---|---|
| Weights | UD-IQ4_XS, 20.5 GB on the GPU | fits 131K fully resident on 24 GB; 132.2 tok/s plain (`build-p1`), 147–153 tok/s in OpenCode |
| Engram table (20.5B params) | `-ot per_layer_token_embd=CPU` (bundled IQ4_NL 11.5 GB at 131K and >262K, `--ple` Q5_1 15.4 GB at 262K; Q8_0 21.8 GB optional via `QWEN4_ENGRAM=q8_0` after re-download) | 16 rows per token via lazy mmap (0 MiB VRAM); Q8_0 gave no G3 gain and was removed for disk space |
| Context, KV, ubatch | 131072, q8_0, `-ub 512` (`256` above 262K) | 1.4 GB KV at 131K; `-ub 256` above 262K halves the `[n_ctx × n_ubatch]` mask buffers |
| Experts | `-ncmoe` **0** / 5 / 8 at 131K, 9 / 13 / 16 at 262K (`≤ 550` / `≤ 1600` / more MiB), **22 / 25 / 28** above 262K (`≤ 700` / `≤ 1600` / more MiB); `--load-mode none` when offloading + `--moe-cache-mib 1500` from 5 layers on | 0 layers at 131K peaks at 23.4 GB (= 3 layers + 1.5 GB cache, which saved 0 MiB VRAM) and lifts real-code prefill +50 %; pinned host experts (`--load-mode none`) lift 262K real-code prefill 2× (839 → 1,676 tok/s) |
| Speculation | MTP depth 1 (`QWEN4_SPEC=dflash2` optional) | 87–97 % acceptance in OpenCode; depth ≥ 2 crashes (#33673); DFlash2 is slower on this card |
| Reasoning & sampling | server `--reasoning off` + Qwen non-thinking sampling; OpenCode defaults to `qwen4-low` (`qwen4`, `qwen4-high`, `qwen4-xhigh` selectable, each sending Qwen's per-mode sampling) | `qwen4-low` matches `off` on G3 (86/90 vs 87/90) in 5–11 min instead of 6–29 min |
| Build | `build-p1`: master a274a39 + PRs #33682, #33702, #33707, #33695 | +56 % at 128K from #33682, plus +2.5–5.2 % decode from #33707 (`hc_post` fusion) |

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

`start.sh` now picks 22 / 25 / 28 layers above 262K with `-ub 256` (see Package 1 below; 25 / 28 / 31 before). Host side the 11.5 GB engram table plus ≈ 11 GB of experts live in the
page cache / pinned RAM; 1M would need all 40 layers (≈ 29 GB) and does not fit in 32 GB.

## Package 1 of the blueprint review (2026-12-06)

`model-dev/qwen4-eval/QWEN4_BLUEPRINT_REVIEW.md` (local) checked an external optimisation blueprint; the confirmed levers are in `start.sh`, the patched
server in `build-p1/` (`llama.cpp-patches/qwen4/README.md`). Measured with `gates/p1_measure.sh`: one real 30,042-token
source prompt, uncached prefill, 128 greedy tokens after it ("decode") and again with the prompt cached, VRAM peak sampled
every second, desktop ≈ 0.7 GB. Raw numbers in `gates/p1_out/results.tsv` (local).

| Lever | Before | After | Verdict |
|---|---|---|---|
| 131K offload: `-ncmoe 3` + 1,500 MiB cache → `-ncmoe 0`, no cache (old build) | prefill 2,241 tok/s, decode 129.8 / 144.7 cached, 23,431 MiB | prefill **3,373** (+50 %), decode **135.9** (+5 %) / 144.3, 23,385 MiB | kept: the cache held all 3 × 416 MiB experts and saved no VRAM, it only cost prefill and three host syncs per token |
| Build a274a39 + #33682 → + #33702, #33707, #33695 (`build-p1`, llama-bench) | tg128 125.7 / 117.3 / 110.6 tok/s at depth 0 / 32K / 80K, pp2048 4,242 | **132.2 / 121.1 / 113.4** (+5 / +3 / +2.5 %), pp2048 4,416 (±162) | kept (server run with `-ncmoe 0`: decode 135.9 → 138.5, prefill 3,373 → 3,396) |
| Engram IQ4_NL → Unsloth Q8_0 (131K, `--ple`) | decode 138.5 / 146.6, acceptance 84 % | decode 123.7 / 132.5, acceptance 66 %, prefill 3,340, same VRAM, RAM used +0 (page cache) | see §Q8_0 below: speed −10 % in this one run, quality by G3 |
| MTP depth 1 → DFlash2 Q8_0 (`QWEN4_SPEC=dflash2`, n-max 5, blk.40 in RAM) | decode 138.5 / 146.6, acceptance 84 % (mean 1.84) | decode 120.5 / 123.4, acceptance 28 % (mean 2.38), prefill 3,555, VRAM −226 MiB | not default: slower on code, as the one RTX 3090 data point upstream said |
| 262K, 13 layers in RAM: mmap (pageable) → `--load-mode none` (pinned) | prefill 1,149 tok/s, decode 109.4 / 121.3, 22,335 MiB, RAM used 4.2 GB | prefill **1,619** (+41 %), decode **117.5** (+7 %) / 128.3, 22,346 MiB, RAM used **10.1 GB** | kept; the pinned experts are not swappable, so the server runs in its own OOM scope |
| 262K engram IQ4_NL → Q5_1 (pinned) | decode 117.5 / 128.3 | decode 111.9 / 120.3, prefill 1,526 | kept for now (quality untested), −5 % decode |
| 524K `-ub 512` → `-ub 256` | 21 layers do not start; 25 layers 22.7 GB | 21 layers start: 23,628 MiB, 22 layers 23,131 MiB, 23 layers 22,719 MiB; decode 87–92 tok/s after 30K, prefill 756–808 | tiers now 22 / 25 / 28 |
| Sampling: llama.cpp defaults → Qwen's per mode | – | – | no speed effect at temperature 0; quality by G3 |
| Reasoning: `enable_thinking: false` → `--reasoning off`, OpenCode variants `qwen4-low/high/xhigh` | – | the server always hands `enable_thinking` to the template, which raises when it disagrees with `reasoning_effort`; verified with curl: plain → no reasoning, low + `chat_template_kwargs.enable_thinking` → reasoning | works; G3 below |

### Quality after package 1: G3 gate, repeated per configuration (2026-12-06)

Same protocol as on 2026-12-05 (`gates/run_g3_qwen4.sh`, hidden tests, scored per test with a 60 s timeout by
`gates/g3_rescore.py`, so a solution that hangs one test loses that test instead of the file). Wall time is the agent's
time per task (P1 / P2 / P3, minutes); a P2 run hitting the 45 min cap counts as it scored.

| Server configuration | OpenCode model | Runs | Hidden tests of 30 | Minutes per run (P1/P2/P3) |
|---|---|---|---|---|
| **new default**: build-p1, no offload, Q8_0 engram, Qwen sampling | `qwen4` (off) | 3 | **29, 29, 29** | 1/2/3 · 3/22/4 · 9/9/6 |
| same | **`qwen4-low`** | 3 | **29, 28, 29** | 1/1/3 · 1/1/4 · 2/5/4 |
| same | `qwen4-high` (P2, P3 only) | 1 | 20 of 21 | –/12/5 |
| as new, bundled IQ4_NL engram | `qwen4` | 3 | 29, 29, 27 | 2/16/5 · 1/22/4 · 1/45/3 |
| as new, llama.cpp default sampling | `qwen4` | 1 | 28 | 5/7/19 |
| the 2026-12-05 server setup (old build, `-ncmoe 3` + cache, IQ4_NL, default sampling) | `qwen4-low` (by a runner bug, not `off`) | 1 | 29 | 3/3/4 |
| the 2026-12-05 setup with `off` | `qwen4` | 2 (12-05, 12-06) | 27, **29** | 2/9/2 · 1/7/3 |

Reading: every configuration lands at 27–29 of 30; within one configuration runs differ by up to 2 (off with IQ4_NL:
29, 29, 27), as much as any lever's effect, so **no lever changes G3 quality resolvably**, including the Q8_0 engram and
Qwen's sampling. (Correction 2026-12-06 afternoon: the run labelled "old setup" used `qwen4-low` because the runner's
model substitution missed after the default changed; the true `off` repeat of the 12-05 setup scored 29 where 12-05 scored 27.) The misses are
three recurring cases, not random: P1 `test_eval_overwrite_without_tags_clears_old_tags` (the task text only describes
overwriting *with* new tags; `low` misses it 3/3, `off` 1/3, the old setup 1/2), P2 `test_eval_fail_fast_skips_unrelated_tasks`
or a hanging `continue_on_error` run (IQ4_NL 2/3, others 1/3), P3 `test_eval_ranges_and_aggregate_functions` or
`errors_and_propagation` (1 in 3). What `low` does change is time: 5–11 min per run against 6–29 min for `off`, with
the same score, so it is the OpenCode default now (`qwen4` stays for plain one-shot edits). Server side over the
night's agent sessions: 147–153 tok/s mean decode with Q8_0 (959 requests, MTP acceptance 87–93 %), 144 tok/s with
IQ4_NL (2,239 requests, 97.6 %); the −10 % of the single greedy probe did not show in agent use.

### Strata engine (alesha-pro/Strata `main` a72b5ff), Option A of 2026-12-06: same model, other engine

A community CUDA engine for Qwen4 on sm_86 with a DFlash2 drafter (q4_0 selector) plus a suffix/lookup drafter. Built
outside the repository (`~/strata`, `build-sm86.sh`, CUDA 13.4), pack from our UD-IQ4_XS (`qwen4_split_gguf.py` writes a
19.9 GB trunk view without `blk.40`, `iq_pack.py --compat-bf16` a 782 MB pack; 302 small projections rounded to BF16,
max error 0.016), engram from our shard 2. Config `~/strata-packs/strata-qwen4-iq4xs-131k-pf2048.json`: 131K int8 KV, all
10,240 experts resident, DFlash2 `--spec 8 --draft-conf 0.35`, `--prefill 2048` (the packs' 512 keeps prompts on the slow
staged kernels: 690 instead of 1,300 tok/s at 30K). **No control vector** (the packs load one by default that removes
refusals) and no vision. Server: `CUDA_VISIBLE_DEVICES=0 STRATA_NO_ARENA_THP=1 STRATA_GDN_SPLIT=16 STRATA_MOE_SH9=0
.venv/bin/python terminal/serve/server.py --engine strata --config <json> --port 18451`, in its own scope.

Same five chat requests on both (`gates/engine_bench.py`, greedy, reasoning off, warm run), desktop + browser ≈ 0.85 GB:

| Request | llama.cpp build-p1 decode | Strata decode | llama.cpp prefill | Strata prefill |
|---|---|---|---|---|
| 30K source + summary | 128 | **217** | **3,229** | 1,299 |
| code (LRU cache + tests) | 158 | **427** | | |
| prose (300 words) | 133 | **243** | | |
| edit (2.6K-token file, rename) | 158 | **826** | 3,222 | **4,132** |
| JSON (25 records) | 165 | **386** | | |

VRAM peak 23.5 GB (llama.cpp) and 23.4 GB (Strata). Edit and JSON outputs equally correct on both (256/265 lines of the
expected rename, valid JSON). In the G3 agent sessions the Strata server generated at **323 tok/s** token-weighted
(llama.cpp 147–149) and read new prompt tokens at 730 tok/s (llama.cpp 2,150–2,320), with 97.8 % of each prompt reused
from its cache, so per G3 run the server worked ≈ 350 s against ≈ 690 s.

| G3 (per-test scoring) | Hidden tests of 30 | Minutes P1/P2/P3 |
|---|---|---|
| Strata, `qwen4` (off) | 29 | 1.5/2.4/3.5 |
| Strata, `qwen4-low` | 28 | 1.9/1.5/3.1 |

Same misses as llama.cpp (P1 tag case, one P3 test); tool calls through OpenCode needed no change. Verdict: for OpenCode
work Strata is about twice as fast end to end at the same score; llama.cpp stays faster for long uncached prompts
(whole-repo reads). One run per mode: quality is "in the band", not shown equal.

### Strata with ISTA-DASLab's GSQ-RCO IQ3_XXS weights (Option B, `./start.sh qwen4-strata`, 2026-12-06)

The same engine with a 14 GB quant: `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` shard 1 (sha256 `187f5736…`, identical in
alesha-pro's "Uncensored" mirror, so the weights are untouched), engram from our UD-IQ4_XS shard 2 (the same IQ4_NL table).
Config `bundle/strata/strata-qwen4-gsq-262k.json`: **262K int8 KV, all 10,240 experts on the GPU, VRAM peak 19.5 GB**
(20.5 GB after a 240K prompt), DFlash2 + lookup drafter, `--prefill 2048`, no control vector, no vision.

| | llama.cpp build-p1 | Strata + UD-IQ4_XS (131K) | **Strata + GSQ (262K)** |
|---|---|---|---|
| 30K prompt: prefill / decode tok/s | 3,229 / 128 | 1,299 / 217 | 2,817 / **258** |
| code / prose / edit / JSON decode | 158 / 133 / 158 / 165 | 427 / 243 / 826 / 386 | 410 / 237 / 792 / **422** |
| G3 agent sessions: decode, new-token prefill | 147–149, 2,150–2,320 | 323, 730 | **305, 1,920** |
| G3 off / low (hidden tests of 30) | 29, 29, 29 / 29, 28, 29 | 29 / 28 | **29 / 29** |
| 262K: 240K haystack prefill, decode first / follow-ups, 4 questions | 1,676, 42 / 88–105, 4/4 (9 layers in RAM) | – | **2,113, 136 / 172–300, 4/4** |
| VRAM peak | 23.4 GB (131K), 23.9 GB (262K) | 23.4 GB | **19.5–20.5 GB** |

Verdict: for OpenCode work Strata + GSQ is about twice as fast per task at the same G3 score, keeps 256K on the GPU with
4 GB to spare, and reads long prompts close to llama.cpp. Two G3 runs per mode, so quality is "in the band", not proven
equal. Pair it with `bundle/opencode/opencode-qwen4-strata.jsonc` (`limit.context: 262144`) so OpenCode uses the full 262K window.
`./start.sh qwen4` (llama.cpp) stays the reference: upstream code, `--jinja` tool parser, 524K tier, every knob measured here.
Setup (outside the repository, ≈ 35 GB): `git clone https://github.com/alesha-pro/Strata ~/strata` (main a72b5ff),
`bundle/strata/build-sm86.sh` there (CUDA 13.4, sm_86), a venv with `terminal/requirements.txt`; from
`alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF` only `dflash2-q4_0-sel4.pack` (sha256 `5998c272…`) and
`expert-profile-40x256.bin` (`b4b6390a…`) into `~/strata-packs/dl/`; the IQ3_XXS shard from ISTA-DASLab, then
`terminal/tools/qwen4_split_gguf.py` (15 GB trunk view in `~/strata-packs/trunk/`) and `terminal/tools/iq_pack.py
--compat-bf16` (1.8 GB pack in `~/strata-packs/packs/qwen4-gsq-iq3xxs`). `start.sh` refuses a config with a control vector.

### Long context with the new tiers (2026-12-06, `gates/longctx_probe.py`, same four questions as on 12-05)

| Context | start.sh picked | Result | Prefill of the haystack | Decode: first answer / cached follow-ups |
|---|---|---|---|---|
| 262K | 9 layers pinned, Q5_1 engram, `-ub 512` | **4/4** | 239,950 tokens in 143 s = **1,676 tok/s** (12-05: 839 with 13 layers mmap) | 42 tok/s / 88–105 tok/s |
| 524K | 22 layers pinned, IQ4_NL engram, `-ub 256` | **4/4** | 484,849 tokens in 732 s = **663 tok/s** (12-05: 495 with 25 layers mmap) | 40 tok/s / 61–71 tok/s (12-05: 43–46) |

Not changed: `--ctx-checkpoints` and `--no-context-shift` (32 checkpoints and no shift are already the defaults of this build).
Blueprint claims that did not hold here: DFlash2 is slower than MTP on this card; `-ub 256` frees about two layers, not four;
no lever moves the G3 score (see the G3 table above); the reasoning levels save time, not misses.

Files: engram tables in `gguf/qwen4/engram/` (Q5_1 on `/mnt/ml_data`, symlinked; sha256 checked against Hugging Face), DFlash2
checkpoint (790 MB BF16 Safetensors) and `Qwen4-35B-A3B-DFlash2-Q8_0.gguf` (411 MB, 81 tensors, `tokenizer.ggml.pre = qwen4`,
target layers 20/24/28/32/36) in `gguf/qwen4/dflash2/`. Conversion (patch 0004 adds the capture and the tokenizer fix; the
converter writes f16/bf16/q8_0 only):
```bash
cd llama.cpp-qwen4 && python3 -m venv .venv-convert && .venv-convert/bin/pip install -r requirements/requirements-convert_hf_to_gguf.txt
.venv-convert/bin/python convert_hf_to_gguf.py ../gguf/qwen4/dflash2 --target-model-dir ../gguf/qwen4/dflash2-target-meta \
    --outtype q8_0 --outfile ../gguf/qwen4/dflash2/Qwen4-35B-A3B-DFlash2-Q8_0.gguf   # target meta = Qwen/Qwen4-35B-A3B config + tokenizer-compat/
```
Patched server: `llama.cpp-qwen4/build-p1/bin/llama-server` (build 12996, commit 0d9a9a718 of the local branch `qwen4-p1`).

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
