#!/usr/bin/env python3
"""All paper figures. ACM sizes: column 3.33 in (fits sigconf and acmtog), text width 7.0 in. Font: Linux Biolinum. No titles, no captions (set in LaTeX).
Run:  paper/.venv/bin/python paper/writing/acm/figures/make_figures.py [name ...]
Writes <name>.pdf (vector, fonts embedded, for \\includegraphics) and <name>.png (300 dpi preview) next to this file.
Numbers are copied from EXPERIMENTS.md (section named at each figure). Per-problem AIME data is read (read-only)
from experiments/results logs and checked against the published totals."""
import json, math, random, re, sys, warnings
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle

# Linux Biolinum = the sans of acmart's libertine fonts (captions, headings), so figures match the paper.
HERE = Path(__file__).resolve().parent
FONT = "Linux Biolinum O"
# TeX Live (Linux), TeX Live (macOS), or a local copy of the OTF files from CTAN's libertine package in figures/fonts/
FONT_DIRS = [Path("/usr/share/texlive/texmf-dist/fonts/opentype/public/libertine"),
             *sorted(Path("/usr/local/texlive").glob("*/texmf-dist/fonts/opentype/public/libertine"), reverse=True),
             HERE / "fonts"]
for style in ("R", "RI", "RB", "RBO"):
    f = next((d / f"LinBiolinum_{style}.otf" for d in FONT_DIRS if (d / f"LinBiolinum_{style}.otf").is_file()), None)
    if f is None:
        sys.exit(f"LinBiolinum_{style}.otf not found in: " + ", ".join(map(str, FONT_DIRS)))
    font_manager.fontManager.addfont(str(f))
RES = HERE.parents[3] / "experiments" / "results"
COL, TXT = 3.33, 7.0  # inches

# Reference palette (dataviz skill), validated on white paper; aqua/yellow < 3:1 contrast -> always direct-labelled.
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
GRAY, LIGHT = "#b8b6ae", "#e6e5df"  # recessive marks
QWEN, INKLING = BLUE, ORANGE  # colour follows the model in every figure

mpl.rcParams.update({
    "font.family": FONT, "font.size": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": AXIS, "axes.linewidth": 0.6,
    "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False, "grid.color": GRID,
    "grid.linewidth": 0.5, "axes.axisbelow": True, "legend.frameon": False, "legend.handlelength": 1.2,
    "legend.borderaxespad": 0.2, "lines.linewidth": 1.2, "lines.markersize": 4.5, "pdf.fonttype": 3,
    "figure.constrained_layout.use": True, "figure.constrained_layout.h_pad": 0.02, "figure.constrained_layout.w_pad": 0.02,
    "savefig.bbox": "standard", "mathtext.fontset": "custom", "mathtext.rm": FONT,
    "mathtext.it": f"{FONT}:italic", "mathtext.bf": f"{FONT}:bold", "mathtext.cal": FONT, "mathtext.sf": FONT,
    # fonttype 3: Biolinum is OTF/CFF, which matplotlib embeds as Type 42 only with a TrueType header (invalid PDF).
})
DOT = dict(markeredgecolor="white", markeredgewidth=0.8)  # surface ring around overlapping markers


def save(fig, name):
    fig.savefig(HERE / f"{name}.pdf")
    fig.savefig(HERE / f"{name}.png", dpi=300)
    plt.close(fig)
    print("wrote", name)


def label(ax, x, y, s, color=INK2, **kw):
    ax.annotate(s, (x, y), fontsize=kw.pop("fontsize", 6.8), color=color, **kw)


# ---------------------------------------------------------------- data read from the run logs (read-only)
def key(q):  # same problem key as experiments/analyze_e4d.py
    return q.removeprefix("Question: ").rsplit("\nAnswer:", 1)[0].strip()[:80]


def latest(f):  # last logged entry per problem, as analyze_e4d.latest
    return {key(v["question"]): v for v in map(json.loads, open(RES / f))}


def aime_per_problem():
    """Number-correct scoring (team decision, EXPERIMENTS E10): last integer of the final answer == target."""
    probs = json.load(open(RES / "E4d_summary.json"))["per_problem"]
    target = {}
    for t in ("aime25", "aime24"):
        f = next((RES / f"E4d_fix_{t}_qwen38").rglob("samples_*.jsonl"))
        for s in map(json.loads, open(f)):
            d = s["doc"]
            k = key(d.get("problem") or d.get("Problem") or d.get("question"))
            target[k] = str(int(re.sub(r"[\s*`$.]+", "", str(next(v for n, v in d.items() if n.lower() == "answer")))))
    logs = {"Qwen single": latest("E4d_fix_single.jsonl"),
            "Qwen vote": {**latest("E4d_vote.jsonl"), **latest("E4d_fix_vote.jsonl")},
            "Inkling single": latest("INK5_single.jsonl"), "Inkling vote": latest("INK5_vote.jsonl")}
    out = {}
    for name, log in logs.items():
        ok = [int(bool(n := re.findall(r"\d+", str(log[k]["final"]).replace(",", ""))) and str(int(n[-1])) == target[k])
              for k in probs]
        out[name] = {"ok": ok, "sec": [log[k]["seconds"] for k in probs]}
    published = {"Qwen single": 56, "Qwen vote": 59, "Inkling single": 57, "Inkling vote": 56}  # INK5_summary number_correct
    assert {n: sum(v["ok"]) for n, v in out.items()} == published, {n: sum(v["ok"]) for n, v in out.items()}
    return out


def wilson(k, n, z=1.96):
    p = k / n; c = (p + z * z / (2 * n)) / (1 + z * z / n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def boot_mean(xs, b=10000):
    random.seed(0)
    m = sorted(sum(random.choices(xs, k=len(xs))) / len(xs) for _ in range(b))
    return m[int(0.025 * b)], m[int(0.975 * b) - 1]


# ---------------------------------------------------------------- Fig. 1 (Sec. 3): one Q3_K super-block
def fig_q3k_superblock():
    """block_q3_K in ggml/src/ggml-common.h (b12819); dequantize_row_q3_K in ggml-quants.c."""
    with mpl.rc_context({"figure.constrained_layout.use": False}):  # schematic: text in data units, no layout engine
        fig = plt.figure(figsize=(COL, 1.62))
    fig.set_layout_engine("none")
    ax = fig.add_axes((0.012, 0.0, 0.976, 1.0))
    ax.set_xlim(0, 110); ax.set_ylim(0, 12.4); ax.axis("off")
    segs = [(0, 32, BLUE, "hmask  32 B", "high bit of each weight"), (32, 64, ORANGE, "qs  64 B", "low 2 bits of each weight"),
            (96, 12, AQUA, "scales  12 B", "16 × 6-bit $s_j$"), (108, 2, YELLOW, "d  2 B", "fp16 super-block scale")]
    for x, w, c, name, _ in segs:  # byte-proportional bar, 2-unit surface gaps
        ax.add_patch(Rectangle((x + 0.35, 9.4), w - 0.7, 2.6, color=c, lw=0))
        if w > 20:
            ax.text(x + 1.8, 10.7, name, color="white", fontsize=7, fontweight="bold", va="center")
    for i, (x, w, c, name, what) in enumerate(segs):  # key: two columns
        kx, ky = (0, 56)[i // 2], (7.7, 6.4)[i % 2]
        ax.add_patch(Rectangle((kx, ky - 0.45), 2.0, 0.9, color=c, lw=0))
        ax.text(kx + 3.0, ky, f"{name}: {what}" if w < 20 else what, fontsize=6.4, color=INK2, va="center")
    ax.text(0, 4.75, "110 bytes per 256 weights = 3.44 bits per weight;  16 sub-blocks of 16 weights:",
            fontsize=6.4, color=INK2, va="center")
    sw = 110 / 16
    for j in range(16):
        ax.add_patch(Rectangle((j * sw + 0.35, 2.15), sw - 0.7, 1.45, color=BLUE if j == 5 else LIGHT, lw=0))
    ax.text(5 * sw + sw / 2, 2.87, "$j$", color="white", ha="center", va="center", fontsize=6.6)
    ax.text(0, 0.65, r"$w = d \cdot (s_j - 32) \cdot (q - 4)$,   $q = 4h + l$:  $h$ (1 bit) from hmask, $l$ (2 bits) from qs",
            fontsize=6.6, color=INK, va="center")
    with warnings.catch_warnings():  # matplotlib warns about layout grids although this figure has no layout engine
        warnings.simplefilter("ignore", UserWarning)
        save(fig, "fig_q3k_superblock")


# ---------------------------------------------------------------- Fig. 2 (Sec. 4.1): taxonomy, full text width
# From the team's LaTeX draft (section "Taxonomy of optimization techniques"); leaves commented out there are left out,
# and so is branch 6 "Foundations and analysis (not techniques)" (team, 2026-12-03). Leaf = (exercised on the rig, text, tag).
TAXONOMY = [
    ("1", "Parameters (weights)", [
        ("1.1", "Quantization", [
            (True, "GGUF K-quants, mixed precision, head Q8 (llama.cpp)", ""),
            (True, "Native NVFP4 experts (Inkling-2-Mini)", "pretraining"),
            (True, "Low-rank error compensation: LQER / QERA", ""),
            (False, "GGUF I-quants (llama.cpp)", ""),
            (False, "LocalAI APEX static mixed-precision MoE quants", "")]),
        ("1.2", "Pruning", [
            (False, "Not All Experts Are Equal", "+ expert skipping → 3.1"),
            (False, "DiEP", "")]),
        ("1.3", "Parameter reuse", [
            (True, "Looped layers (Inkling-2-Mini)", "pretraining")])]),
    ("2", "Inference state (KV cache)", [
        ("2.1", "Cache compression", [
            (True, "Rotated KV quantization (llama.cpp)", ""),
            (False, "TurboQuant", "")]),
        ("2.2", "Selective attention", [
            (False, "Quest", ""), (False, "RetroInfer", "+ offloading → 5.1"), (False, "MoBA", "pretraining")]),
        ("2.3", "Compact attention design", [
            (True, "Hybrid linear attention: Gated DeltaNet, 3:1 with attention (Qwen3.8)", "pretraining"),
            (True, "Grouped-query attention (Qwen3.8, Inkling-2-Mini)", "pretraining"),
            (True, "Sliding-window attention + sinks (Inkling-2-Mini)", "pretraining"),
            (False, "DeepSeek-V2 MLA", "pretraining")])]),
    ("3", "Computation per step", [
        ("3.1", "Expert routing and budgets", [
            (True, "Static expert top-k reduction (Inkling-2-Mini)", ""),
            (False, "Harder Tasks Need More Experts (Top-P)", "training"),
            (False, "MAPLE", "")]),
        ("3.2", "Cache-aware routing", [
            (False, "Mixture of Cache-Conditional Experts", ""),
            (False, "Cache-Aware Joint Router Adaptation", "training"),
            (False, "Cacheable by Design?", "negative result")])]),
    ("4", "Decoding process", [
        ("4.1", "Speculative decoding", [
            (False, "Draft-model speculative decoding", ""),
            (True, "MTP head as self-drafter (Qwen3.8)", "pretraining"),
            (True, "Block drafter: DSpark / DFlash (Inkling-2-Mini)", ""),
            (False, "SpecExec", "")]),
        ("4.2", "Test-time compute", [
            (True, "Self-consistency voting, batched, with early stop", ""),
            (True, "Budget forcing (s1)", ""), (True, "NoWait", "")])]),
    ("5", "System and memory hierarchy", [
        ("5.1", "Offloading and expert caching", [
            (False, "MoE-APEX / HOBBIT", "+ precision swap → 1.1"),
            (False, "llama.cpp expert LRU cache", "")]),
        ("5.2", "CPU–GPU scheduling", [(False, "MoE-Balance", ""), (False, "Fiddler", "")]),
        ("5.3", "Kernel-level execution", [
            (True, "Fused quantized-KV attention kernel, CUDA graphs (llama.cpp)", "")])]),
]


def _text_w(s, size, weight="normal", style="normal"):  # text width in points, no renderer needed
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextPath
    prop = FontProperties(family=FONT, weight=weight, style=style)
    return TextPath((0, 0), s.replace(" ", " "), size=size, prop=prop).get_extents().width if s else 0.0


def _wrap(s, width, size):
    lines, cur = [], ""
    for w in s.split():
        t = f"{cur} {w}".strip()
        if cur and _text_w(t, size) > width:
            lines.append(cur); cur = w
        else:
            cur = t
    return lines + [cur]


def _wrap_w(s, width, size, weight):
    lines, cur = [], ""
    for w in s.split():
        t = f"{cur} {w}".strip()
        if cur and _text_w(t, size, weight=weight) > width:
            lines.append(cur); cur = w
        else:
            cur = t
    return lines + [cur]


def fig_taxonomy():
    """Team taxonomy as a left-to-right tree: object -> mechanism -> technique. Filled = exercised on the rig (Sec. 4, Practice).
    Two trees side by side (branches 1-3, 4-6) to fit the page. Tags from the draft are not drawn: the training
    requirement is a column of Tab. 1, and cross-references cannot be followed in a static image."""
    FS1, FS2, FS3, LH = 7.0, 6.6, 6.2, 7.1          # font sizes (pt) and line height of leaves
    HALF_GAP = 16.0
    halfw = (TXT * 72 - HALF_GAP) / 2
    W1, W2 = 54.0, 62.0                             # label columns for level 1 and level 2
    E = 10.0                                        # horizontal room for a connector
    x1, x2, x3 = 0.0, W1 + E, W1 + E + W2 + E        # column starts within one half
    W3 = halfw - x3 - 11.0                          # leaf text width after the marker, with a margin for measuring
    lh = lambda fs: fs * 1.18

    def block(text, width, fs, weight="normal"):
        lines = _wrap(text, width, fs) if weight == "normal" else _wrap_w(text, width, fs, weight)
        return lines, max(_text_w(l, fs, weight=weight) for l in lines)

    def layout(branches):  # positions in points from the top of one half
        y, nodes = 0.0, []
        for num, name, groups in branches:
            l1_lines, l1_w = block(f"{num}  {name}", W1, FS1, "bold")
            gnodes, y_branch = [], y
            for gnum, gname, leaves in groups:
                g_lines, g_w = block(f"{gnum}  {gname}", W2, FS2, "bold")
                lnodes, y_group = [], y
                for ex, text, _tag in leaves:
                    lines, _ = block(text, W3, FS3)
                    h = len(lines) * LH
                    lnodes.append(dict(y=y, h=h, lines=lines, ex=ex)); y += h + 1.8
                y = max(y, y_group + len(g_lines) * lh(FS2) + 1.8)
                gnodes.append(dict(y0=y_group, y1=y - 1.8, lines=g_lines, w=g_w, leaves=lnodes)); y += 2.6
            y = max(y, y_branch + len(l1_lines) * lh(FS1) + 2.6)
            nodes.append(dict(y0=y_branch, y1=y - 2.6, lines=l1_lines, w=l1_w, groups=gnodes)); y += 7.0
        return nodes, y - 7.0

    # split the branches in reading order where the taller column is shortest
    k = min(range(1, len(TAXONOMY)), key=lambda k: max(layout(TAXONOMY[:k])[1], layout(TAXONOMY[k:])[1]))
    halves = [layout(TAXONOMY[:k]), layout(TAXONOMY[k:])]
    top, legend_h = 2.0, 12.0
    H = (top + max(h for _, h in halves) + legend_h) / 72
    with mpl.rc_context({"figure.constrained_layout.use": False}):
        fig = plt.figure(figsize=(TXT, H))
    fig.set_layout_engine("none")
    ax = fig.add_axes((0, 0, 1, 1)); ax.axis("off")
    ax.set_xlim(0, TXT * 72); ax.set_ylim(H * 72, 0)

    def curve(xa, ya, xb, yb, color=AXIS):
        t = [i / 24 for i in range(25)]
        xm = (xa + xb) / 2  # cubic Bezier with horizontal tangents at both ends
        xs = [(1 - u) ** 3 * xa + 3 * (1 - u) ** 2 * u * xm + 3 * (1 - u) * u * u * xm + u ** 3 * xb for u in t]
        ys = [(1 - u) ** 3 * ya + 3 * (1 - u) ** 2 * u * ya + 3 * (1 - u) * u * u * yb + u ** 3 * yb for u in t]
        ax.plot(xs, ys, color=color, lw=0.6, solid_capstyle="round", zorder=1)

    def lines_at(x, yc, lines, fs, color, weight="normal"):  # text block vertically centred on yc
        h = len(lines) * lh(fs)
        for i, ln in enumerate(lines):
            ax.text(x, yc - h / 2 + (i + 0.5) * lh(fs), ln, fontsize=fs, fontweight=weight, color=color, va="center")

    for hi, (nodes, _) in enumerate(halves):
        ox, oy = hi * (halfw + HALF_GAP), top
        for n in nodes:
            c1 = oy + (n["y0"] + n["y1"]) / 2
            lines_at(ox + x1, c1, n["lines"], FS1, INK, "bold")
            for g in n["groups"]:
                cg = oy + (g["y0"] + g["y1"]) / 2
                curve(ox + x1 + n["w"] + 3, c1, ox + x2 - 2, cg)
                lines_at(ox + x2, cg, g["lines"], FS2, INK2, "bold")
                src_x, src_y = ox + x2 + g["w"] + 3, cg
                for lf in g["leaves"]:
                    cl = oy + lf["y"] + lf["h"] / 2
                    curve(src_x, src_y, ox + x3 - 1, cl)
                    ax.plot(ox + x3 + 2.2, cl, "o", ms=3.3, zorder=3, color=BLUE if lf["ex"] else "white",
                            markeredgecolor=BLUE if lf["ex"] else MUTED, markeredgewidth=0 if lf["ex"] else 0.8)
                    lines_at(ox + x3 + 6.5, cl, lf["lines"], FS3, INK)
    ly, lx = H * 72 - 5.0, TXT * 72 - 1.5
    for filled, s_ in ((False, "surveyed only"), (True, "exercised on our RTX 3090, Sec. 4")):
        ax.text(lx, ly, s_, fontsize=6.3, color=INK2, va="center", ha="right")
        lx -= _text_w(s_, 6.3) + 5.5
        ax.plot(lx, ly, "o", ms=3.3, color=BLUE if filled else "white",
                markeredgecolor=BLUE if filled else MUTED, markeredgewidth=0 if filled else 0.8)
        lx -= 14
    with warnings.catch_warnings():  # layout-grid warning without a layout engine, see fig_q3k_superblock
        warnings.simplefilter("ignore", UserWarning)
        save(fig, "fig_taxonomy")


# ---------------------------------------------------------------- Fig. 3 (Sec. 5.4): quality vs time per task
def fig_aime_time():
    """EXPERIMENTS E4d (Qwen) and E10 I5 (Inkling); number-correct scoring; marginal 95 % CIs."""
    d = aime_per_problem()
    fig, ax = plt.subplots(figsize=(COL, 2.15))
    ax.grid(axis="y")
    for model, c in (("Qwen", QWEN), ("Inkling", INKLING)):
        pts = []
        for mode in ("single", "vote"):
            v = d[f"{model} {mode}"]; k, n = sum(v["ok"]), len(v["ok"])
            x = sum(v["sec"]) / n; xl, xh = boot_mean(v["sec"]); yl, yh = (60 * b for b in wilson(k, n))
            ax.errorbar(x, k, xerr=[[x - xl], [xh - x]], yerr=[[k - yl], [yh - k]], fmt="none", ecolor=c, alpha=0.45,
                        elinewidth=0.8, capsize=0)
            pts.append((x, k))
        ax.annotate("", pts[1], pts[0], arrowprops=dict(arrowstyle="-|>,head_width=0.18,head_length=0.35", color=c,
                                                         lw=0.8, shrinkA=3.5, shrinkB=3.5, alpha=0.9))
        for (x, k), mode in zip(pts, ("single", "vote")):
            ax.plot(x, k, "o", color=c, ms=5.5, zorder=3, **DOT)
        ax.plot([], [], "o", color=c, label={"Qwen": "Qwen3.8-27B", "Inkling": "Inkling-2-Mini"}[model])
    lab = {"Qwen single": ("single, 56", (-6, -11)), "Qwen vote": ("vote ×3, 59", (-6, 5)),
           "Inkling single": ("single, 57", (-7, 4)), "Inkling vote": ("vote ×3, 56", (6, -11))}
    for name, (s, off) in lab.items():
        v = d[name]
        ax.annotate(s, (sum(v["sec"]) / 60, sum(v["ok"])), xytext=off, textcoords="offset points", fontsize=6.6,
                    color=INK2, ha="left" if off[0] > 0 else "right")
    ax.set_xlim(0, 620); ax.set_ylim(48, 61)
    ax.set_xlabel("Seconds per problem (mean)"); ax.set_ylabel("AIME 2024+2025, correct of 60")
    ax.legend(loc="lower right")
    save(fig, "fig_aime_time")


# ---------------------------------------------------------------- appendix / optional figures
def fig_sensitivity():
    """EXPERIMENTS E0, sensitivity sweep: family at q4_k, rest Q8_0; KLD@32K per GiB saved."""
    fam = [("output head", 3.72), ("full attention", 2.44), ("DeltaNet out", 2.03), ("DeltaNet gates", 1.31),
           ("FFN down", 1.12), ("DeltaNet qkv", 1.08), ("token embeddings", 0.82), ("FFN up+gate", 0.80)]
    fig, ax = plt.subplots(figsize=(COL, 1.75))
    ax.grid(axis="x")
    for i, (n, v) in enumerate(fam):
        ax.barh(i, v, height=0.62, color=BLUE if i == 0 else GRAY, lw=0)
    ax.set_yticks(range(len(fam)), [n for n, _ in fam]); ax.invert_yaxis()
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    label(ax, 3.72, 0, "  4.6× FFN up+gate", va="center", color=INK)
    ax.set_xlim(0, 5.2)
    ax.set_xlabel("KLD increase per GiB saved at 4 bit (×10$^{-3}$)")
    save(fig, "fig_sensitivity")


def fig_size_fidelity():
    """EXPERIMENTS E0 (files), E9 (Q8_0 head splice, f16 KV), E2 (low-rank adapters on UD-Q4_K_XL)."""
    fig, ax = plt.subplots(figsize=(COL, 2.2))
    ax.grid(axis="y")
    ud = [(17.66, 3.83, "UD-Q4_K_XL"), (19.87, 2.09, "UD-Q5_K_M")]
    ours = [(19.04, 5.54, "A"), (19.96, 2.80, "B"), (20.18, 1.915, "UD-Q5_K_M + Q8_0 head, shipped")]
    auto = [(19.04, 3.82, "auto")]
    lq = [(17.66, 3.83), (17.66 + 0.218, 3.819), (17.66 + 0.435, 3.774), (17.66 + 0.870, 3.780)]
    ax.plot([17.66, 19.87, 20.18], [3.83, 2.09, 1.915], color=AXIS, lw=0.8, zorder=1)  # measured Pareto front
    ax.plot(*zip(*lq), "-o", color=GRAY, ms=3.2, lw=0.8, zorder=2, label="UD-Q4_K_XL + low-rank adapter")
    for pts, c, lab in ((ud, BLUE, "Unsloth, per-layer mix"), (ours, ORANGE, "ours, per family / head"),
                        (auto, AQUA, "llama.cpp --target-size")):
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "o", color=c, ms=5, zorder=3, label=lab, **DOT)
    ax.plot(20.18, 1.915, "D", color=ORANGE, ms=5.2, zorder=4, **DOT)  # diamond = shipped weights (E9, v3)
    off = {"UD-Q4_K_XL": ((3, -11), "left"), "UD-Q5_K_M": ((-6, 1), "right"), "A": ((6, -2), "left"),
           "B": ((6, -2), "left"), "UD-Q5_K_M + Q8_0 head, shipped": ((5, -10), "right"), "auto": ((6, -2), "left")}
    for x, y, s in ud + ours + auto:
        o, ha = off[s]; ax.annotate(s, (x, y), xytext=o, textcoords="offset points", fontsize=6.5, color=INK2, ha=ha)
    label(ax, 18.53, 3.78, "rank 64", xytext=(0, 5), textcoords="offset points", ha="center", fontsize=6.2)
    ax.set_xlim(17.3, 20.6); ax.set_ylim(1.3, 6.0)
    ax.set_xlabel("File size (GB)"); ax.set_ylabel("Mean KLD (×10$^{-3}$)")
    fig.legend(loc="outside upper left", ncol=2, handletextpad=0.4, columnspacing=1.0)
    save(fig, "fig_size_fidelity")


def fig_kv_cache():
    """EXPERIMENTS E3b (pinned build) and E7 S0c (branch; q8/q8 identical there). Weights UD-Q5_K_M.
    KV bytes per token from bit widths: 16 attention layers x 4 KV heads x 256 dims per K and per V."""
    bits = {"f16": 16, "q8": 8.5, "q5": 5.5, "q4": 4.5}
    kib = lambda k, v: 16 * 4 * 256 * (bits[k] + bits[v]) / 8 / 1024
    pts = [("f16", "f16", 2.09), ("q8", "q8", 2.06), ("q8", "q5", 2.25), ("q8", "q4", 2.75), ("q5", "q5", 2.58),
           ("q5", "q4", 3.01), ("q4", "q4", 3.90)]
    fig, ax = plt.subplots(figsize=(COL, 1.95))
    ax.grid(axis="y")
    for k, v, y in pts:
        c = ORANGE if v == "q4" else BLUE
        final = (k, v) == ("q8", "q8")  # shipped setting
        ax.plot(kib(k, v), y, "D" if final else "o", color=c, ms=5.2 if final else 5, zorder=3, **DOT)  # diamond = shipped
        right = (k, v) in {("q8", "q8"), ("q8", "q5"), ("q8", "q4")}
        ax.annotate(f"{k}/{v}" + (", shipped" if final else ""), (kib(k, v), y), xytext=(5 if right else -5, 0),
                    textcoords="offset points", fontsize=6.5, color=INK if final else INK2, va="center",
                    ha="left" if right else "right")
    ax.plot([], [], "o", color=BLUE, label="V at 5 bit or more"); ax.plot([], [], "o", color=ORANGE, label="V at 4 bit")
    ax.set_xlim(8, 68); ax.set_ylim(1.5, 4.3)
    ax.set_xlabel("KV cache per token, K/V (KiB)"); ax.set_ylabel("Mean KLD (×10$^{-3}$)")
    ax.legend(loc="upper right")
    save(fig, "fig_kv_cache")


def fig_mtp_sweep():
    """EXPERIMENTS E3a: UD-Q5_K_M, 4 prompts, 1,500 tokens; 0 = MTP off."""
    n = [0, 1, 2, 3, 4, 5, 6]
    mean = [36.3, 56.0, 69.5, 75.6, 80.4, 84.2, 86.2]
    prose = [36.3, 53.7, 64.2, 61.7, 65.7, 65.4, 62.0]
    acc = [85, 77, 66, 59, 55, 50]
    acc_prose = [76, 67, 47, 43, 37, 32]  # accepted / draft_n of the prose prompt, E3a_mtp_*.json
    fig, (a, b) = plt.subplots(1, 2, figsize=(COL, 1.7), gridspec_kw=dict(width_ratios=[1.35, 1]))
    for ax in (a, b):
        ax.grid(axis="y"); ax.set_xticks(n, ["off", 1, 2, 3, 4, 5, 6]); ax.set_xlabel("Draft tokens (n-max)")
    a.plot(n, mean, "-o", color=BLUE, ms=3.5, **DOT); a.plot(n, prose, "-o", color=ORANGE, ms=3.5, **DOT)
    label(a, 6, 86.2, "mean of 4", xytext=(-2, 5), textcoords="offset points", ha="right")
    label(a, 6, 62.0, "prose", xytext=(-2, -9), textcoords="offset points", ha="right")
    for x, s in ((2, "published"), (5, "ours")):
        a.axvline(x, color=GRID, lw=0.8, zorder=0)
        label(a, x, 31, s, ha="center", fontsize=6.2, color=MUTED)
    a.set_ylim(28, 92); a.set_ylabel("Decode tok/s")
    b.plot(n[1:], acc, "-o", color=BLUE, ms=3.5, **DOT); b.plot(n[1:], acc_prose, "-o", color=ORANGE, ms=3.5, **DOT)
    b.set_ylim(25, 95); b.set_ylabel("Draft tokens accepted (%)")
    b.set_xticks(n[1:], n[1:]); b.set_xlim(0.6, 6.4)
    save(fig, "fig_mtp_sweep")


def fig_configs():
    """EXPERIMENTS E6 (C0, PLAN, FINAL v1), E15 (v2 weights + kernel PR + graphs, and the shipped v3 with Q8_0 head,
    measured A/B in one session) and E9 (v3 KLD); same 4 prompts, KLD@32K, KV q8/q8 for the Q5 points.
    Labels avoid "build plan"/"pinned": readers do not know those documents (team, 2026-12-03)."""
    pts = [("community default", 80.2, 3.87, GRAY, (6, 3), "left"),
           ("+ 4-bit values in the KV cache", 85.2, 4.52, GRAY, (6, -2), "left"),
           ("Q5 weights, MTP 5,\nstock llama.cpp", 89.2, 2.06, GRAY, (-6, 0), "right"),
           ("+ fused KV kernel,\nCUDA graphs", 97.0, 2.06, GRAY, (0, 6), "center"),
           ("shipped: + Q8_0 head", 92.3, 1.88, BLUE, (0, -11), "center")]
    fig, ax = plt.subplots(figsize=(COL, 1.95))
    ax.grid(axis="y")
    ax.annotate("", (92.3, 1.88), (80.2, 3.87), arrowprops=dict(arrowstyle="-|>,head_width=0.18,head_length=0.35",
                                                                 color=BLUE, lw=0.8, shrinkA=4, shrinkB=4, alpha=0.6))
    for s, x, y, c, off, ha in pts:
        final = s.startswith("shipped")
        ax.plot(x, y, "D" if final else "o", color=c, ms=5.5, zorder=3, **DOT)  # diamond = shipped
        ax.annotate(s, (x, y), xytext=off, textcoords="offset points", fontsize=6.6, color=INK if final else INK2,
                    ha=ha, va="bottom" if off[1] > 0 else "center" if off[1] == 0 else "baseline")
    label(ax, 99.6, 3.55, "default → shipped:\n+15 % decode, −51 % KLD", ha="right", color=INK, fontsize=6.8)
    ax.set_xlim(76, 100); ax.set_ylim(1.4, 5.0)
    ax.set_xlabel("Decode tok/s (mean of 4 prompts)"); ax.set_ylabel("Mean KLD (×10$^{-3}$)")
    save(fig, "fig_configs")


def fig_speculation():
    """Speed-up over the same engine without drafting. Qwen: E3a (llama.cpp, MTP). Inkling: E10 I1 (llama.cpp,
    DSpark, 20K prompt) and E14 (Maya, greedy). Protocols differ between rows; each ratio is within one protocol."""
    rows = [("MTP n-max 5", "Qwen", 2.32, QWEN), ("MTP n-max 2 (published)", "Qwen", 1.91, QWEN),
            ("Maya, code", "Inkling", 217.6 / 129.4, INKLING), ("Maya, prose", "Inkling", 119.6 / 128.8, INKLING),
            ("llama.cpp, greedy", "Inkling", 51.6 / 66.8, INKLING),
            ("llama.cpp, probabilistic", "Inkling", 33.6 / 66.8, INKLING)]
    fig, ax = plt.subplots(figsize=(COL, 1.85))
    ax.grid(axis="x")
    for i, (s, eng, v, c) in enumerate(rows):
        ax.barh(i, v, height=0.62, color=c, lw=0)
        label(ax, v, i, f"{v:.2f}×", xytext=(3, 0), textcoords="offset points", va="center", color=INK,
              bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))
    ax.axvline(1, color=INK2, lw=0.7, zorder=0.5)
    ax.set_yticks(range(len(rows)), [f"{e}, {s}" for s, e, _, _ in rows]); ax.invert_yaxis()
    ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
    ax.set_xlim(0, 2.75); ax.set_xlabel("Decode speed vs. no drafter (×)")
    save(fig, "fig_speculation")


def fig_inkling_engines():
    """EXPERIMENTS E14: same file (UD-Q4_K_XL), same GPU, greedy, mean of 2 runs."""
    prompts = ["WikiText, 2K prompt", "WikiText, 8K prompt", "code, 1K generated"]
    eng = [("llama.cpp", GRAY, [74.2, 72.8, 75.8]), ("Maya", ORANGE, [128.8, 124.9, 129.4]),
           ("Maya + DSpark", YELLOW, [119.6, 122.8, 217.6])]
    fig, ax = plt.subplots(figsize=(COL, 1.8))
    ax.grid(axis="x")
    h = 0.26
    for j, (name, c, vals) in enumerate(eng):
        ax.barh([i + (j - 1) * (h + 0.03) for i in range(3)], vals, height=h, color=c, lw=0, label=name)
    label(ax, 217.6, 2 + h + 0.03, " 218", va="center", color=INK)
    ax.set_yticks(range(3), prompts); ax.invert_yaxis(); ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, 240); ax.set_xlabel("Inkling-2-Mini decode tok/s on one RTX 3090")
    fig.legend(loc="outside upper left", ncol=3, columnspacing=1.2, handletextpad=0.4)
    save(fig, "fig_inkling_engines")


def fig_stop_strings():
    """EXPERIMENTS E4d and E13 (24/60 Qwen, 3/60 Inkling I2). The 32 is computed, not a separate run: the same 60
    E4d attempts (fix on), each ended at the first stop string in its reasoning, as llama-server does without the fix.
    Hatched bar + "computed" mark it in the figure itself."""
    fig, (a, b) = plt.subplots(2, 1, figsize=(COL, 1.75))
    for ax, rows, xl in (
            (a, [("stop strings sent to the server", 32, GRAY, " 32, computed"), ("stop strings on the answer only", 56, QWEN, " 56")],
             "Qwen3.8-27B, AIME single attempt, correct of 60"),
            (b, [("Qwen3.8-27B", 24, QWEN, " 24"), ("Inkling-2-Mini", 3, INKLING, " 3")],
             "Attempts writing a stop string while reasoning, of 60")):
        ax.grid(axis="x")
        for i, (s_, v, c, t) in enumerate(rows):
            computed = "computed" in t
            ax.barh(i, v, height=0.62, color="white" if computed else c, edgecolor=c, lw=0.8 if computed else 0,
                    hatch="/////" if computed else None)
            label(ax, v, i, t, va="center", color=INK)
        ax.set_yticks(range(2), [r[0] for r in rows]); ax.invert_yaxis(); ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False); ax.set_xlim(0, 60); ax.set_xlabel(xl, loc="right")
    save(fig, "fig_stop_strings")


def fig_lmeval_stopscan():
    """EXPERIMENTS E13: 3,858 lm-eval 0.4.13 generate_until tasks with a stop list."""
    parts = [("silent: label-like strings, hit only attempts that quote the prompt", 1482, ORANGE, "white"),
             ("loud: strings in almost any text", 1822, GRAY, INK),
             ("no plain-text string", 554, LIGHT, INK)]
    fig, ax = plt.subplots(figsize=(COL, 0.72))
    x = 0
    for s, v, c, tc in parts:
        ax.barh(0, v - 8, left=x + 4, height=0.7, color=c, lw=0)
        ax.text(x + 30, 0, f"{v:,}", color=tc, va="center", fontsize=7, fontweight="bold")
        x += v
    ax.set_xlim(-60, x + 25); ax.set_ylim(-0.45, 0.45); ax.axis("off")
    hs = [Rectangle((0, 0), 1, 1, color=c) for _, _, c, _ in parts]
    ax.legend(hs, [p[0] for p in parts], loc="upper left", bbox_to_anchor=(0, -0.05), ncol=1, fontsize=6.5,
              handlelength=0.9, handleheight=0.9)
    save(fig, "fig_lmeval_stopscan")


def fig_nowait():
    """EXPERIMENTS E12: 20 hard AIME problems, Qwen single attempt with and without NoWait; budget 30,720 tokens."""
    pp = list(json.load(open(RES / "E12_summary.json"))["per_problem"].values())
    assert len(pp) == 20 and sum(p["e4d_ok"] for p in pp) == 17 and sum(p["nowait_ok"] for p in pp) == 18
    fig, ax = plt.subplots(figsize=(COL, 2.15))
    ax.grid(True)
    ax.plot([8, 40], [8, 40], color=AXIS, lw=0.7, zorder=1)
    label(ax, 34, 36.2, "no change", ha="right", color=MUTED, fontsize=6.2)
    for p in pp:
        capped = p["e4d_tok"] >= 30720
        c = ORANGE if capped else BLUE
        ax.plot(p["e4d_tok"] / 1000, p["nowait_tok"] / 1000, "o", ms=4.8, zorder=3 if p["nowait_ok"] else 4,
                color=c if p["nowait_ok"] else "white", markeredgecolor=c if not p["nowait_ok"] else "white",
                markeredgewidth=1.3 if not p["nowait_ok"] else 0.8)
    ax.plot([], [], "o", color=BLUE, label="finished under the budget")
    ax.plot([], [], "o", color=ORANGE, label="reached the 30.7K budget")
    ax.plot([], [], "o", color="white", markeredgecolor=INK2, markeredgewidth=1.0, label="wrong with NoWait")
    ax.set_xlim(8, 40); ax.set_ylim(8, 40)
    ax.set_xlabel("Tokens per problem, shipped (thousands)"); ax.set_ylabel("Tokens with NoWait (thousands)")
    ax.legend(loc="lower right")
    save(fig, "fig_nowait")


def fig_expert_topk():
    """EXPERIMENTS E11: static top-k on Inkling (20K prompt, no drafter); prediction = bandwidth-bound traffic model."""
    groups = ["8 → 6 experts\nKLD 0.023", "8 → 4 experts\nKLD 0.097"]
    meas, pred = [5, 10], [15, 35]
    fig, ax = plt.subplots(figsize=(COL, 1.6))
    ax.grid(axis="y")
    w = 0.32
    ax.bar([i - w / 2 - 0.02 for i in range(2)], pred, width=w, color=GRAY, lw=0, label="if bound by expert bytes")
    ax.bar([i + w / 2 + 0.02 for i in range(2)], meas, width=w, color=INKLING, lw=0, label="measured")
    for i in range(2):
        label(ax, i - w / 2 - 0.02, pred[i], f"+{pred[i]} %", xytext=(0, 2), textcoords="offset points", ha="center")
        label(ax, i + w / 2 + 0.02, meas[i], f"+{meas[i]} %", xytext=(0, 2), textcoords="offset points", ha="center", color=INK)
    ax.set_xticks(range(2), groups); ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.6, 1.6); ax.set_ylim(0, 42); ax.set_ylabel("Decode speed-up (%)")
    ax.legend(loc="upper left")
    save(fig, "fig_expert_topk")


def fig_vote_scaling():
    """EXPERIMENTS E10 I1 (1 attempt: 66.8; 3 separate slots: 36.7) and E11 (6 slots: 22.8); Inkling, 20K prompt."""
    n, per = [1, 3, 6], [66.8, 36.7, 22.8]
    tot = [a * b for a, b in zip(n, per)]
    fig, ax = plt.subplots(figsize=(COL, 1.7))
    ax.grid(axis="y")
    ax.plot(n, tot, "-o", color=INKLING, ms=4.5, **DOT); ax.plot(n, per, "-o", color=GRAY, ms=4.5, **DOT)
    label(ax, 6, tot[-1], f"total, {tot[-1]:.0f} tok/s", xytext=(-4, 6), textcoords="offset points", ha="right", color=INK)
    label(ax, 6, per[-1], f"per attempt, {per[-1]:.1f}", xytext=(-4, -10), textcoords="offset points", ha="right")
    ax.set_xticks(n); ax.set_xlim(0.5, 6.5); ax.set_ylim(0, 160)
    ax.set_xlabel("Parallel attempts (separate slots)"); ax.set_ylabel("Inkling decode tok/s")
    save(fig, "fig_vote_scaling")


FIGS = {f.__name__.removeprefix("fig_"): f for f in (
    fig_q3k_superblock, fig_taxonomy, fig_aime_time, fig_sensitivity, fig_size_fidelity, fig_kv_cache, fig_mtp_sweep, fig_configs,
    fig_speculation, fig_inkling_engines, fig_stop_strings, fig_lmeval_stopscan, fig_nowait, fig_expert_topk,
    fig_vote_scaling)}

if __name__ == "__main__":
    for name in sys.argv[1:] or FIGS:
        FIGS[name]()
