#!/usr/bin/env python3
"""E2: training-free low-rank compensation of quantization error, as a llama.cpp LoRA adapter.

Method: LQER (Zhang et al., ICML 2024, arXiv:2402.02446) / QERA approximate closed form (Zhang et al., ICLR 2025,
arXiv:2410.06040). For each linear weight W (out x in) with quantized Wq, minimise the output error
E_x ||(W - Wq - C) x||^2 over rank-r C under the diagonal approximation E[x x^T] ~ diag(s^2),
s_i = sqrt(mean x_i^2) taken from our imatrix (in_sum2 / counts). Solution: SVD of (W - Wq) diag(s),
C = U_r S_r V_r^T diag(s)^-1. llama.cpp adds scale * B(A x) with A = lora_a (r x in), B = lora_b (out x r).

Usage:
  lqer.py factors BASE.gguf CACHE_DIR      # per-tensor rank-64 factors (restart-safe, one .npz per tensor)
  lqer.py adapter BASE.gguf CACHE_DIR RANK OUT.gguf [f16|q8_0]
"""
import os
import re
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "llama.cpp", "gguf-py"))
import gguf
from gguf import GGUFReader, GGUFWriter, GGMLQuantizationType as QT
from gguf.quants import dequantize, quantize

BF16 = ["/mnt/ml_data/qwen38/bf16/Qwen3.8-27B-BF16-00001-of-00002.gguf",
        "/mnt/ml_data/qwen38/bf16/Qwen3.8-27B-BF16-00002-of-00002.gguf"]
IMATRIX = "/mnt/ml_data/qwen38/imatrix-ours.gguf"
TARGET = re.compile(r"^(blk\.\d+\.(ffn_(up|gate|down)|attn_(qkv|gate|q|k|v|output)|ssm_out|nextn\.eh_proj)|output)\.weight$")
RMAX, OVERSAMPLE = 64, 16
torch.set_num_threads(os.cpu_count() // 2)


def bf16_to_f32(a):
    """Reinterpret raw BF16 bits (uint16) as float32."""
    return (a.astype(np.uint32) << 16).view(np.float32)


def as_f32(t):  # gguf tensor -> float32 (out, in)
    """Dequantize a gguf tensor to a float32 (out, in) array."""
    if t.tensor_type == QT.BF16:  # gguf-py returns BF16 as raw bytes (uint8); reinterpret as uint16 first
        return bf16_to_f32(np.ascontiguousarray(t.data).view(np.uint16))
    if t.tensor_type in (QT.F32, QT.F16):
        return np.asarray(t.data, dtype=np.float32)
    return dequantize(t.data, t.tensor_type).astype(np.float32)


def factors(base_path, cache):
    """Rank-RMAX factors of the activation-weighted quantization error of every target tensor, one .npz per tensor
    in cache (restart-safe), plus the captured error energy per rank in cache/energy.tsv."""
    os.makedirs(cache, exist_ok=True)
    base = {t.name: t for t in GGUFReader(base_path).tensors}
    ref = {t.name: t for p in BF16 for t in GGUFReader(p).tensors}
    imx = {t.name: np.asarray(t.data, dtype=np.float64) for t in GGUFReader(IMATRIX).tensors}
    names = [n for n in base if TARGET.match(n) and base[n].tensor_type not in (QT.F32, QT.F16, QT.BF16)]
    if os.environ.get("LQER_ONLY"):  # testing: restrict to matching tensor names
        names = [n for n in names if re.search(os.environ["LQER_ONLY"], n)]
    if os.environ.get("LQER_EXCLUDE"):  # e.g. the 1.3B-parameter output head while other jobs hold RAM
        names = [n for n in names if not re.search(os.environ["LQER_EXCLUDE"], n)]
    print(f"{len(names)} target tensors", flush=True)
    log = open(os.path.join(cache, "energy.tsv"), "a")
    for i, n in enumerate(names):
        out = os.path.join(cache, n + ".npz")
        if os.path.exists(out):
            continue
        t0 = time.time()
        W = as_f32(ref[n])
        Wq = as_f32(base[n])
        assert W.shape == Wq.shape, (n, W.shape, Wq.shape)
        if n + ".in_sum2" in imx:
            s = np.sqrt(imx[n + ".in_sum2"] / max(imx[n + ".counts"][0], 1.0)).astype(np.float32) + 1e-6
        else:  # no activation statistics: plain SVD (LQER without scaling)
            s = np.ones(W.shape[1], np.float32)
        # in place: M = (W - Wq) diag(s), peak two full copies
        W -= Wq
        del Wq
        W *= s[None, :]
        M = torch.from_numpy(W)
        U, S, V = torch.svd_lowrank(M, q=RMAX + OVERSAMPLE, niter=4)
        U, S, V = U[:, :RMAX], S[:RMAX], V[:, :RMAX]
        total = float((M.double() ** 2).sum())
        b = (U * S).numpy()                       # out x r
        a = (V.T / torch.from_numpy(s)[None, :]).numpy()  # r x in
        np.savez(out + ".tmp.npz", a=a, b=b, s2=(S.double() ** 2).numpy(), total=total)
        os.replace(out + ".tmp.npz", out)
        cap = {r: float((S[:r].double() ** 2).sum()) / total for r in (16, 32, 64)}
        log.write(f"{n}\t{W.shape[0]}\t{W.shape[1]}\t{base[n].tensor_type.name}\t{total:.6g}\t{cap[16]:.4f}\t{cap[32]:.4f}\t{cap[64]:.4f}\n")
        log.flush()
        print(f"[{i+1}/{len(names)}] {n} {base[n].tensor_type.name} {W.shape} weighted-error energy captured "
              f"r16 {cap[16]:.3f} r32 {cap[32]:.3f} r64 {cap[64]:.3f} ({time.time()-t0:.1f}s)", flush=True)


def adapter(base_path, cache, rank, out_path, dtype="f16"):
    """Write a llama.cpp LoRA adapter GGUF with the first `rank` components of the cached factors (f16 or q8_0)."""
    rank = int(rank)
    reader = GGUFReader(base_path)
    arch = bytes(reader.fields["general.architecture"].parts[-1]).decode()
    nextn_blk = int(reader.fields[f"{arch}.block_count"].parts[-1][0]) - 1  # last block = MTP layer (nextn)
    w = GGUFWriter(out_path + ".tmp", arch)
    w.add_string("general.type", "adapter")
    w.add_string("adapter.type", "lora")
    w.add_float32("adapter.lora.alpha", float(rank))  # scale = alpha / rank = 1
    nbytes = 0
    for f in sorted(os.listdir(cache)):
        if not f.endswith(".npz"):
            continue
        name = f[:-4]
        if name.startswith(f"blk.{nextn_blk}."):  # MTP layer lives in the draft context, not the base model: no LoRA there
            continue
        z = np.load(os.path.join(cache, f))
        a = np.ascontiguousarray(z["a"][:rank], dtype=np.float32)
        b = np.ascontiguousarray(z["b"][:, :rank], dtype=np.float32)
        for suffix, x in ((".lora_a", a), (".lora_b", b)):
            if dtype == "q8_0" and x.shape[-1] % 32 == 0:
                q = quantize(x, QT.Q8_0)
                w.add_tensor(name + suffix, q, raw_shape=x.shape, raw_dtype=QT.Q8_0)
                nbytes += q.nbytes
            else:
                w.add_tensor(name + suffix, x.astype(np.float16))
                nbytes += x.size * 2
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    os.replace(out_path + ".tmp", out_path)
    print(f"wrote {out_path}: rank {rank}, {nbytes/2**20:.0f} MiB of adapter tensors ({dtype})")


if __name__ == "__main__":
    cmd = sys.argv[1]
    {"factors": lambda: factors(*sys.argv[2:4]), "adapter": lambda: adapter(*sys.argv[2:7])}[cmd]()
