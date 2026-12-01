# Draft: llama.cpp issue (NOT POSTED; needs a team OK)

**Title:** server: client `stop` strings are matched inside the reasoning, so thinking models end with empty `content`

**Name and version**
llama-server, b12819 (commit 0020197457), CUDA, RTX 3090. TODO before posting: check current master (`tools/server/server-context.cpp`, `process_token()`); not checked yet.

**Problem**
`process_token()` searches the request's stop strings in `slot.generated.text`, which still contains the thinking block (`tools/server/server-context.cpp`, `find_stopping_strings()`). The text is split into `reasoning_content` and `content` only later. If a thinking model writes a stop string while it reasons, the request ends there with `finish_reason: "stop"` and empty `content`. The client gets no error.

**Why it matters**
lm-evaluation-harness sends task stop sequences as `stop`. Its AIME tasks send `["Question:", "</s>", "<|im_end|>", "<|eot_id|>"]`, and the prompt starts with "Question:". Qwen3.8-27B often re-reads the prompt near the end of its reasoning ("The user provided "Question: …"), and the attempt ends there.

On AIME 2024 + 2025 (60 problems, single attempts, 30,720-token thinking budget):
- 24 of 60 attempts contain "Question:" in their reasoning, at a median 67 % of the reasoning.
- Score with the stop strings applied to the answer only: 56/60. With the server's behaviour: 32/60, exact paired.
- Another model (Inkling-2-Mini) quoted the prompt in 3 of 60 attempts, so the size of the effect depends on the model.

Of lm-eval's 3,858 generation tasks with a stop list, 1,482 send label-like strings ("Q:", "Question:", "Problem:"). These hit only some attempts, so the score drops with no visible failure. They include AIME, GSM8K, MATH and MMLU-Pro.

**Reproduction**
```bash
llama-server -m Qwen3.8-27B-UD-Q5_K_M.gguf --jinja -ngl 99 --port 8081 &
curl -s localhost:8081/v1/chat/completions -d '{
  "messages": [{"role": "user", "content": "Before you solve anything, restate my whole message word for word in your reasoning, including the label '\''Question:'\''. Question: What is 17 * 23?\nAnswer:"}],
  "max_tokens": 4096, "stop": ["Question:"]}'
```
Results, 3 seeds each (our server settings: MTP drafting, q8_0 KV, `--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0`; request seeds 1–3):
- With `"stop": ["Question:", "</s>", "<|im_end|>", "<|eot_id|>"]`, all 3 returned `finish_reason: "stop"` with empty `content`. Each `reasoning_content` ends at "…including the label '", right before the stop string.
- Without `stop`, all 3 returned `391`, and their reasoning contains "Question:".

**Same issue elsewhere (all open):**
- vLLM: #38499, #38533, #52486, #62095, #64088.
- SGLang: #33152, #47863, #54022.
- lm-eval PR #4473, which stops sending stop sequences when `think_end_token` is set.

**Suggested behaviour**
While the reasoning parser is inside the thinking block, do not match client stop strings; apply them to `content` only. That is what the vLLM and SGLang PRs do. A workaround on the client side is to drop `stop` from the request and cut the returned `content` at the first stop string.
