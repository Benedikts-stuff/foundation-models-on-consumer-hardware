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
4. OpenCode: `bundle/opencode/opencode-qwen4.jsonc` (set `limit.context`, otherwise OpenCode never compacts).

## What the start command does and why

| Setting | Value | Reason (measured 2026-12-04 on this rig, desktop ≈ 0.5 GB) |
|---|---|---|
| Weights | UD-IQ4_XS, 20.5 GB on the GPU | the quant the community numbers use; 126.5 tok/s resident |
| Engram table (20.5B params) | `-ot per_layer_token_embd=CPU`, 11.5 GB in RAM | 16 rows per token are looked up; costs 1–3 % |
| Context, KV | 131072, q8_0 | 1.4 GB KV; fits with 2–4 GB to spare |
| Experts | `-ncmoe` 3 / 5 / 8 at 131K, 9 / 13 / 16 at 262K, by VRAM already in use (≤ 700 / ≤ 1600 / more MiB) + `--moe-cache-mib 1500` | 3 layers peak at 23.2 GB with a bare desktop; each layer frees ≈ 0.44 GB; the cache keeps 118 tok/s short, 97 after a 36K prompt (fixed offload: 103 / 83) |
| Speculation | MTP depth 1 | +28 % code, +38 % prose (acceptance 83–90 %); depth ≥ 2 crashes (#33673) |
| Thinking | off (`enable_thinking: false`); `QWEN4_THINK=1` turns it on | thinking-off agents use ~5× fewer tokens on SWE-bench Pro at similar scores (harness-hub) |
| Build | master a274a39 + PR #33682 | 101 tok/s at 80K and 96 at 128K instead of 74 / 62 |

Knobs: `QWEN4_CTX`, `QWEN4_NCMOE`, `QWEN4_CACHE_MIB`, `QWEN4_KV` (f16 is as fast as q8_0 with the PR but needs ≈ 1.3 GB more at 128K: raise `QWEN4_NCMOE` to 6), `QWEN4_THINK`, `GW_PORT`.

## Measured decode speed (llama-bench tg128, q8_0 KV, 2 expert layers in RAM)

| Depth | master | with PR #33682 |
|---|---|---|
| 0 | 114.7 | 118.4 |
| 32K | 94.8 | 109.5 |
| 80K | 73.6 | 101.2 |
| 128K | 61.9 | 96.5 |

Prefill 4,400–4,600 tok/s at 2–8K, ≈ 3,000 tok/s at 36K prompts.

## 262K context (`QWEN4_CTX=262144`), measured 2026-12-04 with the PR build, q8_0 KV, desktop ≈ 0.6 GB

| Expert layers in RAM | short prompt | after 153K prompt | after 236K prompt | prefill | VRAM peak |
|---|---|---|---|---|---|
| 9 | 127.0 tok/s | 99.5 tok/s | – | 2,670 tok/s (153K in 57 s) | 23.9 GB (too tight with a browser open) |
| 13 | 115.2 tok/s | 86.0 tok/s | 79.1 tok/s | 2,000–2,350 tok/s (236K in 118 s) | 22.2 GB |

`start.sh` picks 9 / 13 / 16 layers at 262K by VRAM already in use. The model is trained to 1M tokens, so there is no
RoPE scaling involved; 524K would need roughly half of the expert layers in RAM (extrapolated: 21–28, ≈ 70–80 tok/s),
1M does not fit next to the 11.5 GB engram table in 32 GB of RAM. No independent quality numbers for Qwen4 beyond
128K exist yet (day-0 model).

## Caveats

- Day-0 software (2026-12-04): llama.cpp support is one day old; re-check #33673 (MTP depth) and whether #33682 is merged.
- Numerical variance: on Qwen4 any two faithful implementations (CUDA flash-attention vs non-FA vs CPU, f16 vs q8_0 KV)
  differ by KL 0.03–0.06 and 5–15 % top-1 flips, where dense Qwen3.8-27B differs by 0.002–0.006 with none. The cause is
  the discrete routing and cell selection in the model, not a bug we could isolate. Consequence: q8_0 KV is not
  measurably worse than f16 here, and KL-vs-f16 is not a quality measure for this model; judge by task results.
- Tool calls use llama.cpp's native parser for the Qwen4 template (`--jinja`); `tool_choice` with a named tool was
  not enforced for Qwen3.5/3.8 in llama.cpp, untested here for Qwen4.
- The Qwen3.8 gateway, vote and vision profiles are untouched; `./start.sh` without arguments still serves them.
