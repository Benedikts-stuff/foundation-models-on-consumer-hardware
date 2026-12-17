#!/usr/bin/env python3
"""Writes fig_taxonomy.tex: the taxonomy of Figure 1 as a TikZ picture.

Same tree, layout and colours as fig_taxonomy() in make_figures.py, but the text is set by LaTeX
and every technique that the paper cites is a link to its entry in the references.
Run:  python3 make_taxonomy_tikz.py   (in this folder; needs make_figures.py and the Biolinum fonts)
"""
import re, sys
from pathlib import Path
import make_figures as mf

# technique -> BibTeX key. A leaf is linked only if the paper cites the key somewhere.
KEYS = {
    "GGUF K-quants": "kawrakow2023kquants", "Native NVFP4": "thinkingmachines2026inkling2mini",
    "Low-rank error": "zhang2024lqer", "GGUF I-quants": "kawrakow2024iq2xxs",
    "LocalAI APEX": "localai2026apexquant", "Not All Experts": "lu2024expertsequalefficientexpert",
    "DiEP": "bai2025diepadaptivemixtureofexpertscompression", "Looped layers": "thinkingmachines2026inkling2mini",
    "Rotated KV": "ggml2026llamacpp", "TurboQuant": "zandieh2025turboquant", "Quest": "tang2024quest",
    "RetroInfer": "chen2025retroinfer", "MoBA": "lu2025moba", "Hybrid linear": "yang2025gateddeltanet",
    "Grouped-query": "qwen2026qwen38", "Sliding-window": "thinkingmachines2026inkling2mini",
    "DeepSeek-V2 MLA": "deepseek2024v2", "Static expert": "thinkingmachines2026inkling2mini",
    "Harder Tasks": "huang2024hardertasks", "MAPLE": "li2026maple",
    "Mixture of Cache": "skliar2024cacheconditional", "Cache-Aware Joint": "wu2026cacheaware",
    "Cacheable by Design": "suram2026cacheable",
    "Draft-model": "leviathan2023fastinferencetransformersspeculative",
    "MTP head": "gloeckle2024betterfasterlarge", "Block drafter": "cheng2026dspark",
    "SpecExec": "NEURIPS2024_1d91d568", "Self-consistency": "wang2023selfconsistency",
    "Budget forcing": "muennighoff2025s1", "NoWait": "wang2025nowait", "MoE-APEX": "tang2026moeapex",
    "llama.cpp expert LRU": "ggml2026issue29949", "MoE-Balance": "10.1145/3770743.3803978",
    "Fiddler": "kamahori2024fiddler", "Fused quantized-KV": "ggml2026llamacpp",
}

# technique -> label of the section that discusses it (the first one that does more than name it)
SECTION = {
    "GGUF K-quants": "sec:gguf", "Native NVFP4": "sec:setup", "Low-rank error": "sec:size",
    "GGUF I-quants": "sec:gguf", "LocalAI APEX": "app:tldr", "Not All Experts": "sec:pruning",
    "DiEP": "sec:pruning", "Looped layers": "sec:setup", "Rotated KV": "sec:kv", "TurboQuant": "sec:kv",
    "Quest": "app:tldr", "RetroInfer": "app:tldr", "MoBA": "app:tldr", "Hybrid linear": "sec:kv",
    "Sliding-window": "app:engineering", "DeepSeek-V2 MLA": "app:tldr", "Static expert": "sec:speed",
    "Harder Tasks": "sec:budgets", "MAPLE": "sec:budgets", "Mixture of Cache": "sec:offload",
    "Cache-Aware Joint": "app:tldr", "Cacheable by Design": "sec:offload", "Draft-model": "sec:specdec",
    "MTP head": "sec:specdec", "Block drafter": "sec:speed", "SpecExec": "sec:specdec",
    "Self-consistency": "sec:quality", "Budget forcing": "sec:quality", "NoWait": "sec:quality",
    "MoE-APEX": "sec:offload", "llama.cpp expert LRU": "sec:offload", "MoE-Balance": "sec:sched",
    "Fiddler": "sec:sched", "Fused quantized-KV": "sec:speed",
}
SKIP = ("Grouped-query",)   # in the tree of make_figures.py, but discussed nowhere in the paper
REFW = 12.0                 # room for the section number in front of a technique

def cited_keys(tex):
    body = "\n".join(l for l in tex.split("\n") if not l.lstrip().startswith("%"))
    out = set()
    for m in re.finditer(r"\\cite[tp]?\{([^}]*)\}", body):
        out |= {k.strip() for k in m.group(1).split(",")}
    return out

def esc(s):
    return (s.replace("&", r"\&").replace("%", r"\%").replace("#", r"\#").replace("_", r"\_")
             .replace("–", "--").replace("→", r"$\rightarrow$"))

def main(paper="../paper.tex", out="fig_taxonomy.tex"):
    cited = cited_keys(Path(paper).read_text(encoding="utf-8"))
    FS1, FS2, FS3, LH = 7.0, 6.6, 6.2, 7.1
    HALF_GAP = 16.0
    TXTPT = mf.TXT * 72
    halfw = (TXTPT - HALF_GAP) / 2
    W1, W2, E = 48.0, 56.0, 10.0   # 6 pt narrower each: the labels carry no numbers any more
    x1, x2, x3 = 0.0, W1 + E, W1 + E + W2 + E
    W3 = halfw - x3 - 11.0 - REFW
    lh = lambda fs: fs * 1.18
    tw = mf._text_w

    def block(text, width, fs, weight="normal"):
        lines = mf._wrap(text, width, fs) if weight == "normal" else mf._wrap_w(text, width, fs, weight)
        return lines, max(tw(l, fs, weight=weight) for l in lines)

    def layout(branches):
        y, nodes = 0.0, []
        for num, name, groups in branches:
            l1_lines, l1_w = block(name, W1, FS1, "bold")
            gnodes, y_branch = [], y
            for gnum, gname, leaves in groups:
                g_lines, g_w = block(gname, W2, FS2, "bold")
                lnodes, y_group = [], y
                for ex, text, _tag in leaves:
                    if text.startswith(SKIP):
                        continue
                    lines, _ = block(text, W3, FS3)
                    h = len(lines) * LH
                    lnodes.append(dict(y=y, h=h, lines=lines, ex=ex, text=text)); y += h + 1.8
                y = max(y, y_group + len(g_lines) * lh(FS2) + 1.8)
                gnodes.append(dict(y0=y_group, y1=y - 1.8, lines=g_lines, w=g_w, leaves=lnodes)); y += 2.6
            y = max(y, y_branch + len(l1_lines) * lh(FS1) + 2.6)
            nodes.append(dict(y0=y_branch, y1=y - 2.6, lines=l1_lines, w=l1_w, groups=gnodes)); y += 7.0
        return nodes, y - 7.0

    T = mf.TAXONOMY
    k = min(range(1, len(T)), key=lambda k: max(layout(T[:k])[1], layout(T[k:])[1]))
    halves = [layout(T[:k]), layout(T[k:])]
    top, legend_h = 2.0, 12.0
    H = top + max(h for _, h in halves) + legend_h

    L = []
    def hexcol(name, h): L.append(r"\definecolor{%s}{HTML}{%s}" % (name, h.lstrip("#").upper()))
    L.append("% Generated by make_taxonomy_tikz.py. Do not edit by hand.")
    for n, h in (("taxink", mf.INK), ("taxinktwo", mf.INK2), ("taxmuted", mf.MUTED), ("taxaxis", mf.AXIS), ("taxblue", mf.BLUE)):
        hexcol(n, h)
    L.append(r"\begin{tikzpicture}[x=1pt,y=-1pt,line cap=round]")
    L.append(r"\useasboundingbox (0,0) rectangle (%.2f,%.2f);" % (TXTPT, H))
    def curve(xa, ya, xb, yb):
        xm = (xa + xb) / 2
        L.append(r"\draw[taxaxis,line width=0.6pt] (%.2f,%.2f) .. controls (%.2f,%.2f) and (%.2f,%.2f) .. (%.2f,%.2f);"
                 % (xa, ya, xm, ya, xm, yb, xb, yb))
    def text(x, y, s, fs, col, bold=False, anchor="west"):
        L.append(r"\node[anchor=%s,inner sep=0pt,text=%s,text height=%.2fpt,text depth=%.2fpt,font=\sffamily%s\fontsize{%.1f}{%.1f}\selectfont] at (%.2f,%.2f) {%s};"
                 % (anchor, col, 0.68 * fs, 0.22 * fs, r"\bfseries" if bold else "", fs, fs, x, y + 0.09 * fs, s))
    def lines_at(x, yc, lines, fs, col, bold=False, link=None):
        h = len(lines) * lh(fs)
        for i, ln in enumerate(lines):
            s = esc(ln)
            if link:
                s = r"\hyperlink{cite.%s}{%s}" % (link, s)
            text(x, yc - h / 2 + (i + 0.5) * lh(fs), s, fs, col, bold)
    def marker(x, y, filled):
        if filled:
            L.append(r"\fill[taxblue] (%.2f,%.2f) circle [radius=1.65pt];" % (x, y))
        else:
            L.append(r"\draw[taxmuted,fill=white,line width=0.8pt] (%.2f,%.2f) circle [radius=1.25pt];" % (x, y))
    unlinked = []
    for hi, (nodes, _) in enumerate(halves):
        ox, oy = hi * (halfw + HALF_GAP), top
        for n in nodes:
            c1 = oy + (n["y0"] + n["y1"]) / 2
            lines_at(ox + x1, c1, n["lines"], FS1, "taxink", True)
            for g in n["groups"]:
                cg = oy + (g["y0"] + g["y1"]) / 2
                curve(ox + x1 + n["w"] + 3, c1, ox + x2 - 2, cg)
                lines_at(ox + x2, cg, g["lines"], FS2, "taxinktwo", True)
                sx = ox + x2 + g["w"] + 3
                for lf in g["leaves"]:
                    cl = oy + lf["y"] + lf["h"] / 2
                    curve(sx, cg, ox + x3 - 1, cl)
                    marker(ox + x3 + 2.2, cl, lf["ex"])
                    key = next((v for kk, v in KEYS.items() if lf["text"].startswith(kk)), None)
                    if key not in cited:
                        unlinked.append((lf["text"], key)); key = None
                    sec = next(v for kk, v in SECTION.items() if lf["text"].startswith(kk))
                    text(ox + x3 + 6.5, cl, r"\ref{%s}" % sec, 5.6, "taxmuted")
                    lines_at(ox + x3 + 6.5 + REFW, cl, lf["lines"], FS3, "taxink", link=key)
    ly, lx = H - 5.0, TXTPT - 1.5
    for filled, s_ in ((False, "surveyed only"), (True, r"exercised on our RTX 3090, Section~\ref{sec:practice}")):
        plain = re.sub(r"Section~\\ref\{[^}]*\}", "Section 3", s_)
        text(lx, ly, s_, 6.3, "taxinktwo", anchor="east")
        lx -= tw(plain, 6.3) + 5.5
        marker(lx, ly, filled)
        lx -= 14
    L.append(r"\end{tikzpicture}")
    Path(out).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("height %.1f pt, %d leaves without a link:" % (H, len(unlinked)))
    for t, kk in unlinked: print("   ", t, "|", kk)

if __name__ == "__main__":
    main(*sys.argv[1:])
