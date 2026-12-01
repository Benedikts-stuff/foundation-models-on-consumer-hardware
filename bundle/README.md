# Qwen3.8-27B on one RTX 3090: contest bundle

**Start:** `./start.sh` prints `http://127.0.0.1:8080/v1` (offline, nothing is downloaded). Two model names: `qwen38` (one attempt) and `qwen38-vote` (three batched attempts + vote). `./start.sh --server-only` serves plain `llama-server` on the same port (Fidelity profile, no gateway).

**Weights (chosen automatically by free VRAM at start):**
- **main:** `q38-Q5KM-headQ8` (20.18 GB): Unsloth `UD-Q5_K_M` with only the output head (`output.weight`) raised from Q6_K to our Q8_0 tensor. With KV q8_0/q8_0 its KLD@32K against Q8_0 is 0.00188, versus 0.00206 for plain UD-Q5_K_M (−8.6 %; EXPERIMENTS.md E9). Used when other processes hold ≤700 MiB of VRAM. Context 106K, CUDA graphs on.
- **fallback:** `UD-Q4_K_XL` (17.66 GB), KLD@32K 0.0038. Used when more VRAM is taken. Context 131K, CUDA graphs on.
- Both use MTP self-speculation with 5 draft tokens and probabilistic draft sampling: lossless speculative sampling, about 2.5× faster than without MTP (EXPERIMENTS.md E3a, E8). The Vision profile uses it too (EXPERIMENTS.md E6, V9/V9b).
- **Server binary:** `bin/llama-server` is `../llama.cpp-branch/build-v3`: llama.cpp `b12819` plus two upstream changes, #32626 and PR #31802 (fused q8_0/q4_0 KV dequantization in the CUDA flash-attention kernels: −374 MiB VRAM, +16 % decode at long context, bit-identical output), on commit 549697e69. It also carries two of our patches, uncommitted and saved in `../experiments/`. The first, `patch_p2_slot_order.patch`, puts batched vote attempts in slot order, so they are not split into two forward passes. The second, `patch_p5_q4_0_lsq_scale.patch`, is a q4_0 KV scale search. It acts only in the Deep profile, the one profile with q4_0 values (`-ctv q4_0`); with q8_0/q4_0 KV it changed nothing within noise (EXPERIMENTS.md E9, T4). The plain pinned build is in `../llama.cpp/build/bin`.
- Both start from Unsloth quantizations of the official Qwen/Qwen3.8-27B weights (Apache-2.0): https://huggingface.co/unsloth/Qwen3.8-27B-GGUF. The main file is rebuilt by `../experiments/splice_tensor.py`.
- The measurements behind this choice are in `../EXPERIMENTS.md`, sections E0 and E1.

**Hardware note.** The target rig (AMD Ryzen 9 5950X, RTX 3090 24 GB, 32 GB RAM) has no integrated GPU, so the desktop shares the 3090. For the best configuration (main weights at 106K context), log out of the desktop or start from a text console. With a desktop running, the launcher picks the configuration that fits (see "Weights" above).

## Pointing clients at it
- **lm-evaluation-harness:** `lm_eval --model local-chat-completions --model_args model=qwen38,base_url=http://127.0.0.1:8080/v1/chat/completions,num_concurrent=1 --apply_chat_template --tasks <task>`
- **Inspect AI:** `inspect eval <task> --model openai-api/local/qwen38` with `LOCAL_BASE_URL=http://127.0.0.1:8080/v1` and `LOCAL_API_KEY=none`
- **OpenCode:** copy `opencode/opencode.jsonc` into the repo (provider `qwen38-bundle`, OpenCode V1 schema). Start with `GW_REVIEW=0 ./start.sh` when you use its reviewer agent.

## What the gateway does (`gateway.py`, stdlib Python, disclosed in the submission)
1. Sets `reasoning_effort` to `xhigh` when the client leaves it out.
2. Treats the client's `max_tokens` as the budget for the answer and adds the thinking budget on top. Thinking is returned separately in `reasoning_content`, so `content` holds the answer only.
3. Caps thinking per request (`reasoning_budget_tokens`, a native llama-server feature): 30,720 tokens. At the cap it injects a short message telling the model to state its answer now (budget forcing). For requests without tools, the answer after thinking is capped at 8,192 tokens, so 38,912 tokens in total, the maximum output length the Qwen3 model card recommends for competition math and code.
4. `qwen38-vote` sends one request with `n_cmpl=3`. The prompt is processed once and shared, and each attempt gets its own seed. The three attempts share one 120K KV pool (`-kvu`).
   - Only attempts with an explicit answer (`\boxed{}` or an "Answer:" line) vote, and two matching answers win.
   - The vote stops as soon as two finished attempts agree.
   - If the answers differ, one reconciliation request decides. If that request gives no clear answer, the finished attempt with the shortest thinking wins.
   - The gateway caps each attempt's length so that all three fit the pool together. A full pool would make llama-server fail every running attempt.
5. When an attempt ends its turn inside the thinking block (reasoning, but no answer text), or runs out of `max_tokens` inside a re-opened thinking block, the gateway closes the block and lets the model write the answer from its own reasoning (s1 budget forcing; `GW_CLOSE_THINKING`, default 1). Qwen3.8: `</think>` appended to the prompt. Other formats (Inkling): llama-server renders the continuation itself (`continue_final_message`). Streamed requests are not covered yet.
6. When an agent turn ends without tool calls, the gateway asks for one review pass, once per user message.
7. Switches server profile: Deep above about 85K prompt tokens, Vision when a message holds an image, Vote for `qwen38-vote`.
8. Applies the time ladder:
   - Level 1: everything on.
   - Level 2: vote off, thinking budget halved.
   - Level 3: no review pass.
   - Level 4: tool steps at `medium`.
9. Uses the model-card sampling values (temperature 1.0, top-p 0.95, top-k 20) for every chat request and drops the client's temperature, top-p and top-k. Qwen advises against greedy decoding in thinking mode, and greedy would make the three vote attempts identical. Set `GW_FORCE_SAMPLING=0` to keep the client's values.

## Operator commands
```
curl localhost:8080/gateway/status
curl -XPOST localhost:8080/gateway/level -d '{"level":2}'     # force a level; {"level":null} returns to the clock
curl -XPOST localhost:8080/gateway/suite -d '{"questions":300,"share_min":180}'
```
Environment variables: `GW_FORCE_SAMPLING` (default 1), `GW_MAIN_MAX_USED_MIB` (default 700), `GW_FIDELITY_CTX`, `GW_THINK_BUDGET` (default 30720), `GW_ANSWER_CAP` (default 8192), `GW_ESC` (early-stopped vote, default 1), `GW_CLOSE_THINKING` (default 1), `GW_VOTE_LOG`, `GW_EMPTY_LOG`, `GW_LADDER_AT` (minutes, default `150,195,220`), `GW_REVIEW`, `GW_PORT`, `GW_HOST`.

Server profiles are defined in `profiles.json`. The `llama-server` build is described under "Server binary" above; it is built with mixed K/V flash-attention kernels (`GGML_CUDA_FA_QUANTS`).
