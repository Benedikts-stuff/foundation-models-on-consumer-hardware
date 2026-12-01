# Appendix: streaming patch for `llama-perplexity` (KL divergence at 32K context)

**Scope.** Measurement tool only (`tools/perplexity/perplexity.cpp`). The delivered `llama-server` and every other binary stay unmodified mainline.

**Base version.** llama.cpp tag `b12819`, commit `00201974578d4429047853e4ff5ad0e9e14b4cf2`; file blob `601361acd` before the patch, `388b4e77b` after.

**Diff.** `quant/perplexity-streaming.patch`, 1 file, +38 / -27 lines. Apply with `git apply quant/perplexity-streaming.patch` in a `b12819` checkout.

**Equivalence test.** `quant/test_perplexity_patch.sh`.

## A.1 Problem

The plan selects the quantisation mix by the KL divergence (KLD) against a `Q8_0` reference at 32K tokens of context. `llama-perplexity` scores the second half of each chunk: with `-c 32768`, positions 16,384 to 32,767, i.e. 16,383 predicted tokens per chunk. Before scoring, the original code collects, for the whole chunk:
- the float logits of all scored positions,
- the uint16 log-probabilities that are written to, or read from, the reference file.

Qwen3.8-27B has a vocabulary of n_vocab = 248,320 (row width nv = 248,324 in the uint16 format):

| Buffer (original code, `-c 32768`) | Size |
|---|---|
| float logits, `n_ctx/2 * n_vocab * 4 B` | 16.3 GB |
| base run: uint16 log-probs, `n_ctx * nv * 2 B` (`resize` zero-fills, so the pages are committed) | 16.3 GB |
| KLD run: uint16 reference log-probs, `(n_ctx/2 - 1) * nv * 2 B` | 8.1 GB |
| `Q8_0` layers that do not fit in 24 GB VRAM (base run only) | ~9 GB |

The rig has 32 GB RAM (30 GiB visible). The first base run was stopped by the kernel OOM killer at an anonymous RSS of 26.5 GB (`journalctl -k`, 2026-11-28 01:59:42: `Killed process 1360309 (llama-perplexit) ... anon-rss:26544748kB`). The KLD runs for the sweep variants would need about 33 GB. So with this vocabulary a KLD at 32K cannot run on a 32 GB machine, with or without a desktop running.

## A.2 Change

Scoring is per position and independent of other positions: row *i* needs only logits row *i* and the next token `tokens[i+1]`. So each batch can be scored as soon as it is decoded. When a chunk spans more than one batch (`num_batches > 1`), the patched code calls the existing scoring functions (`process_logits`, all three overloads unchanged) once per batch, on the logits that `llama_get_logits(ctx)` returns for that batch, and never collects a full chunk. In the KLD run it reads the matching rows of the reference file per batch; the file is sequential and row-ordered, so the format does not change. The single-batch path (`num_batches == 1`, used with `n_seq > 1`) is unchanged.

Per batch with outputs, the first scored position is `p0 = max(first, j*n_batch)` and the row count is `n_rows = n_outputs`, minus 1 in the last batch of the chunk, because the last position has no next token. Summed over batches this gives exactly the `n_ctx - 1 - first` rows of the original code.

### A.2.1 `perplexity()`: writes the reference file

Buffers: the chunk-sized float buffer is removed, and the uint16 buffer is sized for one batch.
```cpp
// before
    std::vector<float> logits;
    if (num_batches > 1) {
        logits.reserve(size_t(n_ctx) * n_vocab);
    }
    ...
        log_probs.resize(size_t(n_ctx) * nv);
// after
    ...
        log_probs.resize(size_t(num_batches > 1 ? n_batch : n_ctx) * nv);
```

After each `llama_process(...)` decode, the batch is scored at once instead of being appended:
```cpp
// before
            if (num_batches > 1 && n_outputs > 0) {
                const auto * batch_logits = llama_get_logits(ctx);
                logits.insert(logits.end(), batch_logits, batch_logits + size_t(n_outputs) * n_vocab);
            }
// after
            // process each batch now: to keep the logits of a full chunk needs n_ctx*n_vocab floats
            if (num_batches > 1 && n_outputs > 0) {
                const int p0     = std::max(first, j*n_batch);
                const int n_rows = n_outputs - (j == num_batches - 1 ? 1 : 0);
                llama_token * tokens_data = tokens.data() + start + p0;
                if (!params.logits_file.empty()) {
                    process_logits(logits_stream, n_vocab, llama_get_logits(ctx), tokens_data, n_rows, workers, log_probs, nll, nll2);
                } else {
                    process_logits(n_vocab, llama_get_logits(ctx), tokens_data, n_rows, workers, nll, nll2,
                            logit_history.data() + start + p0, prob_history.data() + start + p0);
                }
            }
```

The per-chunk scoring after the batch loop is kept only for the single-batch path. Counting and logging are unchanged.
```cpp
// before
            const float * all_logits = num_batches > 1 ? logits.data() : llama_get_logits_ith(ctx, seq*n_ctx + first);

            llama_token * tokens_data = tokens.data() + start + seq*n_ctx + first;
            if (!params.logits_file.empty()) {
// after
            const float * all_logits = num_batches > 1 ? nullptr : llama_get_logits_ith(ctx, seq*n_ctx + first);

            llama_token * tokens_data = tokens.data() + start + seq*n_ctx + first;
            if (num_batches > 1) {
                // already processed per batch
            } else if (!params.logits_file.empty()) {
```
The `logits.clear();` at the end of the chunk loop is removed.

### A.2.2 `kl_divergence()`: compares a model against the reference file

Buffers:
```cpp
// before
    std::vector<uint16_t> log_probs_uint16(size_t(n_ctx - 1 - n_ctx/2) * nv);
    ...
    std::vector<float> logits;
    if (num_batches > 1) {
        logits.reserve(size_t(n_ctx) * n_vocab);
    }
// after
    std::vector<uint16_t> log_probs_uint16(size_t(num_batches > 1 ? n_batch : n_ctx - 1 - n_ctx/2) * nv);
```

Per batch, the code reads the matching reference rows and scores at once:
```cpp
// before
            if (num_batches > 1 && n_outputs > 0) {
                const auto * batch_logits = llama_get_logits(ctx);
                logits.insert(logits.end(), batch_logits, batch_logits + size_t(n_outputs) * n_vocab);
            }
// after
            // process each batch now: to keep the logits of a full chunk needs n_ctx*n_vocab floats
            if (num_batches > 1 && n_outputs > 0) {
                const int p0     = std::max(first, j*n_batch);
                const int n_rows = n_outputs - (j == num_batches - 1 ? 1 : 0);
                if (in.read((char *)log_probs_uint16.data(), size_t(n_rows)*nv*sizeof(uint16_t)).fail()) {
                    LOG_ERR("%s: failed reading log-probs for chunk %d\n", __func__, i);
                    return;
                }
                process_logits(n_vocab, llama_get_logits(ctx), tokens.data() + start + p0, n_rows,
                        workers, log_probs_uint16, kld, kld_ptr, p_diff_ptr);
                p_diff_ptr += n_rows;
                kld_ptr    += n_rows;
            }
```

The per-chunk read and scoring is kept only for the single-batch path. The per-chunk log line is unchanged.
```cpp
// before
        for (int seq = 0; seq < n_seq_batch; seq++) {
            if (in.read((char *)log_probs_uint16.data(), log_probs_uint16.size()*sizeof(uint16_t)).fail()) { ... }
            const float * all_logits = num_batches > 1 ? logits.data() : llama_get_logits_ith(ctx, seq*n_ctx + first);
            process_logits(n_vocab, all_logits, tokens.data() + start + seq*n_ctx + first, n_ctx - 1 - first,
                    workers, log_probs_uint16, kld, kld_ptr, p_diff_ptr);
            p_diff_ptr += n_ctx - 1 - first;
            kld_ptr    += n_ctx - 1 - first;
// after
        for (int seq = 0; seq < n_seq_batch; seq++) {
            if (num_batches == 1) {
                if (in.read((char *)log_probs_uint16.data(), log_probs_uint16.size()*sizeof(uint16_t)).fail()) { ... }
                const float * all_logits = llama_get_logits_ith(ctx, seq*n_ctx + first);
                process_logits(n_vocab, all_logits, tokens.data() + start + seq*n_ctx + first, n_ctx - 1 - first,
                        workers, log_probs_uint16, kld, kld_ptr, p_diff_ptr);
                p_diff_ptr += n_ctx - 1 - first;
                kld_ptr    += n_ctx - 1 - first;
            }
```
The `logits.clear();` at the end of the chunk loop is removed.

### A.2.3 Memory after the patch (`-c 32768 -b 2048`)

| Buffer | Size |
|---|---|
| batch logits (llama.cpp output buffer, present before as well), `2048 * n_vocab * 4 B` | 2.0 GB |
| uint16 log-probs for one batch, `2048 * nv * 2 B` | 1.0 GB |
| `kld_values`, `p_diff_values` (float per scored token, unchanged) | < 1 MB |

The patch removes 24–32 GB of RAM need. Measured peak RSS: see A.4.

## A.3 Why the results cannot change

- The decode calls are the same: same batches, same positions, same `need_logits` flags. So the logits are bit-identical.
- Each row is scored by the same function on the same logits row and target token. Only the grouping of rows into calls changes.
- The reference file is written and read in the same row order. Only the size of each `write`/`read` call changes.
- The per-row values (`kld_values`, `p_diff_values`) land at the same indices, so the sorted statistics (median, percentiles, maximum) are the same.
- The only possible difference is the order of the double-precision sums (`nll`, `sum_kld`, ...). Those sums already depend on the thread interleaving in the original code.

## A.4 Verification

`quant/test_perplexity_patch.sh` runs the original binary (`llama-perplexity.orig`, built from unmodified `b12819`) and the patched binary on the same inputs. Reference model: `Q8_0` of Qwen3.8-27B. Compared model: Unsloth `UD-Q4_K_XL`. Text: `quant/heldout.txt`. Small contexts are used so that the original fits in RAM.

| Configuration | Path tested | Reference file | KLD statistics (all lines) | Mean KLD | PPL(Q) | Same top-p |
|---|---|---|---|---|---|---|
| `-c 4096 -b 1024`, 4 chunks | patched (4 batches/chunk) | **byte-identical**, 4,066,619,380 B | **identical** (`diff` empty) | 0.006326 ± 0.000260 | 5.211938 | 96.519 % |
| `-c 1024 -b 1024`, 8 chunks | unchanged (1 batch/chunk) | **byte-identical**, 2,030,329,812 B | **identical** (`diff` empty) | 0.004541 ± 0.000153 | 6.918350 | 96.673 % |

Result: PASS (2026-11-28). Logs in `quant/logs/patchtest/`.

Runs at full depth (`-c 32768 -b 2048`) with the patched binary, 2026-11-28. All runs completed without OOM on the 32 GB rig.

| Run | Model | "Maximum resident set size" (`/usr/bin/time -v`) |
|---|---|---|
| reference file (`perplexity()`) | `Q8_0` | 24.71 GB |
| KLD (`kl_divergence()`) | sweep variant `ffn_upgate` | 20.65 GB |
| KLD | sweep variant `ffn_down` | 21.80 GB |
| KLD | sweep variant `attn_full` | 21.39 GB |
| KLD | sweep variant `dn_qkv` | 22.42 GB |
| KLD | sweep variant `embd` | 23.82 GB |

Caution when reading these numbers: "Maximum resident set size" includes the file-backed pages of the memory-mapped model file (~27–29 GB per sweep variant, of which ~9 GB stay on the CPU). The kernel can drop those pages under memory pressure, so they do not cause an OOM. The patched heap buffers (A.2.3, about 3 GB) are computed, not measured. For reference, the unpatched run was killed at 26.5 GB of anonymous (heap) RSS alone. Open item: to report the measured heap peak, sample `RssAnon` from `/proc/<pid>/status` during one run.

## A.5 Reproduction
```
git -C llama.cpp checkout b12819
git -C llama.cpp apply ../quant/perplexity-streaming.patch
cmake --build llama.cpp/build --target llama-perplexity
quant/test_perplexity_patch.sh   # needs llama-perplexity.orig built from unpatched b12819
```
