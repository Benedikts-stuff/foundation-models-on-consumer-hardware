#!/usr/bin/env python3
"""KLD of an engine's log-probs (float32 [T][V], position t predicts t+1) against a llama-perplexity
--kl-divergence-base file, computed exactly as llama-perplexity does (base entries above -16 only, same top = argmax).

Usage: e14_kld_vs_llama.py BASE_FILE ENGINE_LOGPROBS.f32
Only the second half of the context is scored (rows first .. n_ctx-2), as in llama-perplexity."""
from __future__ import annotations

import struct
import sys
from typing import List, Optional

import numpy as np

LOGP_FLOOR = -16  # llama-perplexity skips base log-probs at or below this value


def main(argv: Optional[List[str]] = None) -> None:
    """Print rows, mean KLD with standard error, median, 99th percentile, max and the same-top rate."""
    argv = sys.argv if argv is None else argv
    base_path, eng_path = argv[1], argv[2]
    with open(base_path, "rb") as f:
        assert f.read(8) == b"_logits_"
        n_ctx, V, n_chunk = struct.unpack("<iii", f.read(12))
        assert n_chunk == 1
        f.read(4 * n_ctx)  # token ids
        nv = 2 * ((V + 1) // 2) + 4  # per row: scale and min (2 floats = 4 uint16), then V uint16, padded to even
        first = n_ctx // 2
        rows = n_ctx - 1 - first
        B = np.frombuffer(f.read(2 * nv * rows), np.uint16).reshape(rows, nv)
    E = np.memmap(eng_path, np.float32, "r").reshape(-1, V)
    assert E.shape[0] == n_ctx, E.shape
    kl, same = np.empty(rows), 0
    for r in range(rows):
        scale, mn = np.frombuffer(B[r, :4].tobytes(), np.float32)
        lb = scale * B[r, 4:4 + V].astype(np.float32) + mn
        le = np.asarray(E[first + r], np.float64)
        m = lb > LOGP_FLOOR
        kl[r] = float(np.sum(np.exp(lb[m]) * (lb[m] - le[m])))
        same += int(np.argmax(lb) == np.argmax(le))
    print(f"rows {rows}  mean KLD {kl.mean():.6f} ± {kl.std(ddof=1)/np.sqrt(rows):.6f}  median {np.median(kl):.6f}  "
          f"99% {np.percentile(kl, 99):.6f}  max {kl.max():.4f}  same top {100*same/rows:.3f} %")


if __name__ == "__main__":
    main()
