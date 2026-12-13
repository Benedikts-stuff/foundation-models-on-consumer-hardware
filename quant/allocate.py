#!/usr/bin/env python3
"""Plan Layer A step 6: give bits to tensor families in order of sensitivity until the size budget.
Input: sweep.tsv (measured KLD@32K and GiB saved with the family at q4_k, rest Q8_0).
Greedy: start every family at q4_k, then repeatedly apply the one-step upgrade
(q4_k -> q5_k -> q6_k -> q8_0) with the largest predicted KLD drop per GiB, while the file fits.
Usage: python3 allocate.py BUDGET_GB [--args]   (prints the plan, or only llama-quantize args)"""
from __future__ import annotations

import sys
from typing import Dict, List, Optional, Tuple

Sweep = Dict[str, Tuple[float, float]]   # family -> (measured KLD@32K at q4_k, GiB saved at q4_k)
Choice = Dict[str, str]                  # family -> quant type

REF_BYTES = 29047085824                     # measured Q8_0 file
BPW = {"q4_k": 4.5, "q5_k": 5.5, "q6_k": 6.5625, "q8_0": 8.5}
# [E] KLD relative to q4_k, from the published Q4_K_M 0.0139 / Q5_K_M 0.0053 ratio (plan, Section Layer A);
# q6_k extrapolated with the same step. Only used for ranking; candidates are measured afterwards.
REL = {"q4_k": 1.0, "q5_k": 0.38, "q6_k": 0.15, "q8_0": 0.0}
ORDER = ["q4_k", "q5_k", "q6_k", "q8_0"]
PATTERN = {"ffn_upgate": r"ffn_(up|gate)\.weight", "ffn_down": r"ffn_down\.weight",
           "attn_full": r"attn_(q|k|v|output)\.weight", "dn_qkv": r"attn_qkv\.weight",
           "dn_out": r"ssm_out\.weight", "dn_gate": r"(attn_gate|ssm_alpha|ssm_beta)\.weight",
           "embd": r"token_embd\.weight", "output": r"^output\.weight"}
MTP_RULE = r"^blk\.64\.=q6_k"               # MTP head: draft acceptance sets speed; first match wins


def load(path: str = "sweep.tsv") -> Sweep:
    """Read the sensitivity sweep (header line, then family, KLD, GiB saved, one more column)."""
    with open(path) as f:
        rows = [line.rstrip("\n").split("\t") for line in f][1:]
    return {f: (float(k), float(g)) for f, k, g, _ in rows}


def saved(fam: str, t: str, m: Sweep) -> float:
    """GiB saved vs Q8_0 with family `fam` at type t, scaled from the measured q4_k saving by bits per weight."""
    return m[fam][1] * (BPW["q8_0"] - BPW[t]) / (BPW["q8_0"] - BPW["q4_k"])


def allocate(m: Sweep, budget_gb: float) -> Tuple[Choice, float, float]:
    """Greedy allocation under budget_gb. Returns (type per family, predicted file GB, predicted KLD@32K)."""
    choice = {f: "q4_k" for f in m}

    def size(c: Choice) -> float:
        """Predicted file size in GB."""
        return REF_BYTES / 1e9 - sum(saved(f, t, m) for f, t in c.items()) * 2**30 / 1e9

    def kld(c: Choice) -> float:
        """Predicted KLD@32K. [E] additive across families."""
        return sum(m[f][0] * REL[t] for f, t in c.items())

    assert size(choice) <= budget_gb, f"budget {budget_gb} GB below the all-q4_k size {size(choice):.2f} GB"
    while True:
        best = None
        for f, t in choice.items():
            if t == "q8_0":
                continue
            nt = ORDER[ORDER.index(t) + 1]
            trial = dict(choice, **{f: nt})
            cost = size(trial) - size(choice)
            gain = kld(choice) - kld(trial)
            if size(trial) <= budget_gb and (best is None or gain / cost > best[0]):
                best = (gain / cost, f, nt)
        if not best:
            return choice, size(choice), kld(choice)
        choice[best[1]] = best[2]


def quant_args(choice: Choice) -> List[str]:
    """llama-quantize --tensor-type arguments for an allocation (MTP rule first: first match wins)."""
    return ["--tensor-type", MTP_RULE] + [a for f, t in sorted(choice.items()) for a in ("--tensor-type", f"{PATTERN[f]}={t}")]


def selfcheck() -> None:
    """Check the greedy rule on a synthetic three-family sweep."""
    m = {"a": (0.004, 5.0), "b": (0.002, 0.5), "c": (0.001, 1.0)}
    c, s, k = allocate(m, 99)
    assert all(t == "q8_0" for t in c.values()) and k == 0       # unlimited budget: all back to Q8_0
    c, s, k = allocate(m, REF_BYTES / 1e9 - 6.0 * 2**30 / 1e9)   # tight budget: stays near all-q4_k
    assert s <= REF_BYTES / 1e9 - 6.0 * 2**30 / 1e9 + 1e-9
    assert c["b"] != "q4_k", "most sensitive per GiB must be upgraded first"


def main(argv: Optional[List[str]] = None) -> None:
    """CLI: BUDGET_GB [--args]. Runs the self-check first, then allocates from sweep.tsv in the current directory."""
    argv = sys.argv if argv is None else argv
    selfcheck()
    m = load()
    missing = set(PATTERN) - set(m)
    assert not missing, f"sweep incomplete: {missing}"
    c, s, k = allocate(m, float(argv[1]))
    if "--args" in argv:
        print(" ".join(f"'{a}'" for a in quant_args(c)))
    else:
        for f in sorted(c, key=lambda f: -m[f][0] / m[f][1]):
            print(f"{f:11s} {c[f]:5s}  measured q4_k: KLD {m[f][0]:.5f}, {m[f][1]:.2f} GiB saved")
        print(f"predicted file {s:.2f} GB (+MTP head ~0.2 GB), predicted KLD@32K {k:.5f} [E]")


if __name__ == "__main__":
    main()
