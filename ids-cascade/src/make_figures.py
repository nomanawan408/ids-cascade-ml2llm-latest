"""Regenerate every figure in the report from the values reported in the tables.

Figures 3.1 and 4.1 are architecture diagrams. Figures 5.1 to 5.3 are drawn from
Tables 5.2, 5.9 and 5.10 respectively. No value here is invented; each is copied
from the corresponding table in the report.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import os
from pathlib import Path

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "font.size": 9,
    "axes.linewidth": 0.8,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

OUT = str(Path(__file__).resolve().parent.parent / "figures")
os.makedirs(OUT, exist_ok=True)

GREY = "#444444"
LIGHT = "#f2f2f2"
MID = "#d9d9d9"


def _box(ax, x, y, w, h, title, lines, fc=LIGHT):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0.010,rounding_size=0.02",
                                linewidth=0.9, edgecolor=GREY, facecolor=fc))
    ax.text(x + w / 2, y + h - 0.06, title, ha="center", va="top",
            fontsize=8.5, fontweight="bold", color="black")
    for i, ln in enumerate(lines):
        ax.text(x + w / 2, y + h - 0.125 - i * 0.064, ln, ha="center", va="top",
                fontsize=6.6, color=GREY)


def _arrow(ax, xy_from, xy_to, label=None, ls="-"):
    ax.add_patch(FancyArrowPatch(xy_from, xy_to, arrowstyle="-|>",
                                 mutation_scale=8, linewidth=0.85,
                                 linestyle=ls, color=GREY,
                                 shrinkA=1, shrinkB=1))
    if label:
        ax.text((xy_from[0] + xy_to[0]) / 2, max(xy_from[1], xy_to[1]) + 0.055,
                label, ha="center", va="bottom", fontsize=6.4, color=GREY)


X1, X2, X3, XA = 0.115, 0.375, 0.635, 0.885
BW, AW = 0.195, 0.098


def _skeleton(ax, y, h, s1, s2, s3, entry, rail_y, foot):
    _box(ax, X1, y, BW, h, "Stage 1", s1)
    _box(ax, X2, y, BW, h, "Stage 2", s2)
    _box(ax, X3, y, BW, h, "Stage 3", s3)
    mid = y + h / 2
    # Two distinct outcomes. A record judged benign by every stage leaves the pipeline
    # WITHOUT an alert (top right); the alert path is the rail below, fed by any stage
    # that fires. Routing "benign" into the alert box would invert the cascade's logic.
    _box(ax, XA, y + 0.06, AW, h - 0.12, "No alert", ["benign"], fc="white")
    ah = min(h - 0.12, 0.24)
    _box(ax, XA, rail_y - ah / 2, AW, ah, "Alert", ["union"], fc=MID)
    ax.text(0.048, mid, entry, ha="center", va="center", fontsize=6.3, color=GREY)
    _arrow(ax, (0.052, mid - 0.055), (0.052, y + 0.02))
    _arrow(ax, (0.052, y + 0.02), (X1 - 0.002, y + 0.02))
    _arrow(ax, (X1 + BW, mid), (X2, mid), "benign")
    _arrow(ax, (X2 + BW, mid), (X3, mid), "benign")
    _arrow(ax, (X3 + BW, mid), (XA, mid))   # unlabelled: the box itself reads "benign"
    for cx in (X1 + BW / 2, X2 + BW / 2, X3 + BW / 2):
        _arrow(ax, (cx, y), (cx, rail_y + 0.012))
    ax.plot([X1 + BW / 2 - 0.03, XA - 0.045], [rail_y, rail_y],
            color=GREY, linewidth=0.85)
    _arrow(ax, (XA - 0.045, rail_y), (XA - 0.002, rail_y), "attack")
    ax.text((X1 + X3 + BW) / 2, rail_y - 0.045, foot, ha="center", va="top",
            fontsize=6.6, color=GREY, style="italic")


def figure_3_1():
    fig, ax = plt.subplots(figsize=(6.5, 2.7))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    _skeleton(ax, 0.45, 0.44,
              ["Random Forest", "supervised, trained", "on labelled records"],
              ["Isolation Forest", "unsupervised, fitted", "on normal traffic", "only"],
              ["Language model", "reads features as", "text, no task-specific", "training"],
              "Connection\nrecord", 0.20,
              "any stage may raise an alert; no alert is withdrawn")
    fig.savefig(f"{OUT}/fig_3_1.png")
    plt.close(fig)


def figure_4_1():
    fig, ax = plt.subplots(figsize=(6.5, 3.5))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    y, h = 0.55, 0.36
    _skeleton(ax, y, h,
              ["Random Forest", "300 trees, fitted on", "100,778 records", "threshold 0.500"],
              ["Isolation Forest", "200 trees, fitted on", "53,874 normals", "threshold 0.4849"],
              ["gpt-5.6-luna via", "OpenRouter, prompt", "binary-v1", "threshold 0.500"],
              "Encoded\nrecord", 0.44, "")
    for name, cx in (("rf_scores", X1 + BW / 2), ("if_scores", X2 + BW / 2),
                     ("llm_cache", X3 + BW / 2)):
        _arrow(ax, (cx + 0.055, y), (cx + 0.055, 0.20), ls=(0, (2, 2)))
        ax.add_patch(FancyBboxPatch((cx - 0.035, 0.11), 0.18, 0.075,
                                    boxstyle="round,pad=0.006,rounding_size=0.015",
                                    linewidth=0.8, edgecolor=GREY,
                                    facecolor="white", linestyle="--"))
        ax.text(cx + 0.055, 0.1475, name, ha="center", va="center",
                fontsize=6.6, color=GREY)
    ax.text(0.5, 0.045,
            "persisted per-record scores; the nine arms of Chapter 5 are derived from these files",
            ha="center", va="center", fontsize=6.6, color=GREY, style="italic")
    fig.savefig(f"{OUT}/fig_4_1.png")
    plt.close(fig)


# Table 5.2
ARMS = [
    ("A: RF", 0.0269, 0.6142), ("E: IF", 0.0625, 0.6794), ("G: LLM", 0.0634, 0.7101),
    ("B: RF or IF", 0.0708, 0.7534), ("C: RF or LLM", 0.0726, 0.7647),
    ("H: IF or LLM", 0.0781, 0.7651), ("D: all three", 0.0814, 0.7919),
    ("V: 2-of-3 vote", 0.0588, 0.6994), ("F: RF at 0.200", 0.0819, 0.7704),
]


def figure_5_1():
    fig, ax = plt.subplots(figsize=(5.4, 4.0))
    ax.plot([0, 1], [0, 1], color="#bbbbbb", linewidth=0.7, linestyle=":")
    offsets = {
        "A: RF": (7, -12), "E: IF": (7, -12), "G: LLM": (8, -4),
        "V: 2-of-3 vote": (-74, -4), "B: RF or IF": (-58, -13),
        "C: RF or LLM": (-70, 5), "H: IF or LLM": (8, -15),
        "D: all three": (12, -2), "F: RF at 0.200": (14, 1),
    }
    for name, fpr, tpr in ARMS:
        if name.startswith("D"):
            ax.plot(fpr, tpr, "o", ms=8, color="black", zorder=5)
        elif name.startswith("F"):
            ax.plot(fpr, tpr, "s", ms=8, mfc="white", mec="black", mew=1.3, zorder=5)
        else:
            ax.plot(fpr, tpr, "o", ms=4.5, mfc="#888888", mec=GREY, mew=0.7, zorder=4)
        ax.annotate(name, (fpr, tpr), textcoords="offset points",
                    xytext=offsets[name], fontsize=7.4, color=GREY)
    ax.set_xlim(0, 0.13); ax.set_ylim(0.55, 0.86)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("Recall (true positive rate)")
    ax.grid(True, linewidth=0.4, color="#e6e6e6")
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.savefig(f"{OUT}/fig_5_1.png")
    plt.close(fig)


# Table 5.9
SWEEP = [(0.50, 0.7101, 0.0634, 0.8078), (0.20, 0.7832, 0.0802, 0.8495),
         (0.10, 0.8335, 0.1060, 0.8711), (0.07, 0.8843, 0.1604, 0.8818),
         (0.05, 0.8865, 0.1653, 0.8814), (0.03, 0.9314, 0.2651, 0.8738),
         (0.02, 0.9429, 0.3800, 0.8455)]


def figure_5_2():
    fig, ax = plt.subplots(figsize=(5.8, 3.6))
    th = [r[0] for r in SWEEP]
    ax.plot(th, [r[1] for r in SWEEP], "o-", color="black", ms=4,
            linewidth=1.1, label="Recall")
    ax.plot(th, [r[3] for r in SWEEP], "s--", color=GREY, ms=4,
            linewidth=1.1, label="F1")
    ax.plot(th, [r[2] for r in SWEEP], "^:", color="#999999", ms=4.5,
            linewidth=1.1, label="False positive rate")
    ax.set_xscale("log")
    ax.invert_xaxis()
    ax.set_xticks(th)
    ax.set_xticklabels([f"{v:.2f}" for v in th])
    ax.minorticks_off()
    ax.set_xlabel("Language model decision threshold (logarithmic, decreasing to the right)")
    ax.set_ylabel("Value")
    ax.set_ylim(0, 1)
    ax.grid(True, linewidth=0.4, color="#e6e6e6")
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="center left")
    fig.savefig(f"{OUT}/fig_5_2.png")
    plt.close(fig)


# Table 5.10
BINS = [(6754, 0.010, 0.109), (2808, 0.026, 0.258), (1257, 0.079, 0.542),
        (895, 0.168, 0.721), (402, 0.251, 0.801), (699, 0.361, 0.881),
        (1429, 0.625, 0.897), (3700, 0.792, 0.913), (4600, 0.959, 0.968)]


def figure_5_3():
    fig, ax = plt.subplots(figsize=(5.0, 4.3))
    ax.plot([0, 1], [0, 1], color="#bbbbbb", linewidth=0.8, linestyle=":",
            label="Perfect calibration")
    xs = [b[1] for b in BINS]
    ys = [b[2] for b in BINS]
    sizes = [18 + 220 * (b[0] / max(x[0] for x in BINS)) for b in BINS]
    ax.plot(xs, ys, "-", color=GREY, linewidth=0.9, zorder=2)
    ax.scatter(xs, ys, s=sizes, facecolor="#8c8c8c", edgecolor="black",
               linewidth=0.8, zorder=3, label="Observed rate per bin")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel("Mean stated attack probability")
    ax.set_ylabel("Observed attack rate")
    ax.grid(True, linewidth=0.4, color="#e6e6e6")
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.savefig(f"{OUT}/fig_5_3.png")
    plt.close(fig)


if __name__ == "__main__":
    figure_3_1(); figure_4_1(); figure_5_1(); figure_5_2(); figure_5_3()
    print("figures written to", OUT)
