"""Figures for the AIC deck.

Projection versions: wide canvas, no axis labels, numbers in very large type, so
the slide title and the picture carry the message and the caption can stay to one
line. The report uses its own figures (`learning_curve.py`, `make_final_figs.py`,
`tsne_plot.py`).

    python src/make_aic_figs.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BASE = HERE.parent.parent
REPORTS = BASE / "reports"
FIGS = REPORTS / "figs"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

BLUE = "#2b6cb0"
GREEN = "#2f855a"
GREY = "#8c8c8c"
ACCENT = "#c53030"
DARK = "#1B3A5B"
SLIDE = True  # the deck only needs the projection versions



def style():
    plt.rcParams.update({
        "font.size": 17,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#444444",
        "axes.labelsize": 16,
        "xtick.labelsize": 15,
        "ytick.labelsize": 15,
        "figure.dpi": 150,
    })


def out(name):
    return FIGS / f"s_{name}.png"


def save(fig, path):
    """Slide versions are drawn on a smaller canvas so the type stays large on screen."""
    w, h = fig.get_size_inches()
    fig.set_size_inches(w * 0.72, h * 0.72)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def load(name):
    with open(REPORTS / name) as f:
        return json.load(f)


def fig_duplicates():
    df = pd.read_csv(BASE / "phase2_flows_bin.csv")
    feats = (BASE / "features.txt").read_text().split()
    sig = pd.util.hash_pandas_object(df[feats], index=False).values
    sizes = pd.Series(sig).value_counts().values
    shown = 30 if SLIDE else 40
    fig, ax = plt.subplots(figsize=(10, 4.2) if SLIDE else (7.4, 3.6))
    xs = np.arange(1, shown + 1)
    colors = [ACCENT] + [BLUE if i < 5 else GREY for i in range(1, shown)]
    ax.bar(xs, sizes[:shown], color=colors, width=0.82)
    ax.set_yscale("log")

    ax.set_ylim(1, 20000 if SLIDE else 9000)
    ax.annotate("4 534", xy=(1, sizes[0]), xytext=(4.2, 6500),
                arrowprops=dict(arrowstyle="-|>", color=ACCENT, lw=1.6),
                color=ACCENT, fontsize=20 if SLIDE else 11, fontweight="bold")
    ax.text(0.985, 0.93 if SLIDE else 0.06, "18 540 flows\n2 384 behaviours",
            transform=ax.transAxes, ha="right", va="top" if SLIDE else "bottom",
            fontsize=18 if SLIDE else 10, fontweight="bold", color=DARK,
            bbox=dict(fc="white", ec="none", alpha=0.85, pad=2) if SLIDE else None)
    ax.set_xticks([1, 10, 20, 30] if SLIDE else [1, 10, 20, 30, 40])
    fig.tight_layout()
    save(fig, out("duplicates"))


def fig_two_splits():
    fig, ax = plt.subplots(figsize=(10, 4.2) if SLIDE else (6.4, 3.8))
    labels = ["random\n80/20 split", "grouped by\nsignature"]
    vals = [0.970, 0.776]
    bars = ax.bar(labels, vals, color=[GREY, BLUE], width=0.42)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + (0.05 if SLIDE else 0.035),
                f"{v:.3f}", ha="center",
                fontsize=30 if SLIDE else 18, fontweight="bold",
                color=ACCENT if v < 0.8 else "#333333")
    ax.set_ylim(0, 1.18)

    ax.annotate("", xy=(0.88, 0.90), xytext=(0.12, 1.04),
                arrowprops=dict(arrowstyle="-|>", color=ACCENT,
                                lw=2.2 if SLIDE else 1.8,
                                connectionstyle="arc3,rad=-0.25"))
    fig.tight_layout()
    save(fig, out("two_splits"))


def fig_protocols():
    pc = load("metrics_p2_perclass.json")["15f"]
    vals = [pc["row"]["f1_macro"], pc["signature"]["f1_macro"],
            pc["signature_merged"]["f1_macro"]]
    errs = [pc["row"]["f1_macro_sd"], pc["signature"]["f1_macro_sd"],
            pc["signature_merged"]["f1_macro_sd"]]
    fig, ax = plt.subplots(figsize=(9, 4.4) if SLIDE else (5.2, 3.2))
    bars = ax.bar(["row\nlevel", "one per\nsignature", "8 classes\nmerged"], vals,
                  yerr=errs, capsize=4, color=[GREY, BLUE, GREEN], width=0.55)
    ax.plot([-0.45, 1.45], [7 / 9, 7 / 9], ls="--", lw=1.4, color=ACCENT)
    ax.plot([1.55, 2.45], [7 / 8, 7 / 8], ls=":", lw=1.6, color=ACCENT)
    if SLIDE:
        ax.text(-0.42, 7 / 9 + 0.015, "7/9", color=ACCENT, fontsize=16, va="bottom")
        ax.text(2.43, 7 / 8 + 0.015, "7/8", color=ACCENT, fontsize=16,
                va="bottom", ha="right")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v / 2, f"{v:.3f}", ha="center",
                color="white", fontsize=16 if SLIDE else 9, fontweight="bold")
    ax.set_ylim(0, 1.0)

    fig.tight_layout()
    save(fig, out("protocols"))


def fig_metric():
    """One slide, two panels: the split decides the score, the task sets a ceiling."""
    fig, (axl, axr) = plt.subplots(1, 2, figsize=(13, 4.1),
                                   gridspec_kw={"width_ratios": [1, 1.5]})
    vals = [0.970, 0.776]
    axl.bar(["random\n80/20", "grouped by\nsignature"], vals,
            color=[GREY, BLUE], width=0.55)
    for i, v in enumerate(vals):
        axl.text(i, v + 0.04, f"{v:.3f}", ha="center", fontsize=28,
                 fontweight="bold", color=ACCENT if v < 0.8 else "#333333")
    axl.set_ylim(0, 1.16)
    axl.set_yticks([0, 0.5, 1.0])
    pc = load("metrics_p2_perclass.json")["15f"]
    vals = [pc["row"]["f1_macro"], pc["signature"]["f1_macro"],
            pc["signature_merged"]["f1_macro"]]
    errs = [pc["row"]["f1_macro_sd"], pc["signature"]["f1_macro_sd"],
            pc["signature_merged"]["f1_macro_sd"]]
    bars = axr.bar(["row\nlevel", "one per\nsignature", "8 classes\nmerged"], vals,
                   yerr=errs, capsize=3, color=[GREY, BLUE, GREEN], width=0.55)
    axr.plot([-0.45, 1.45], [7 / 9, 7 / 9], ls="--", lw=1.5, color=ACCENT)
    axr.plot([1.55, 2.45], [7 / 8, 7 / 8], ls=":", lw=1.7, color=ACCENT)
    axr.text(-0.4, 7 / 9 + 0.012, "7/9", color=ACCENT, fontsize=15, va="bottom")
    axr.text(2.4, 7 / 8 + 0.012, "7/8", color=ACCENT, fontsize=15, va="bottom", ha="right")
    for b, v in zip(bars, vals):
        axr.text(b.get_x() + b.get_width() / 2, v / 2, f"{v:.3f}", ha="center",
                 color="white", fontsize=15, fontweight="bold")
    axr.set_ylim(0, 1.0)
    fig.tight_layout()
    save(fig, out("metric"))


def fig_feature_gain():
    ext = load("metrics_p2_extractor_features.json")
    s11 = np.array(ext["multi_11"]["f1_per_seed"])
    s15 = np.array(ext["multi_15"]["f1_per_seed"])
    fig, ax = plt.subplots(figsize=(9.6, 4.0) if SLIDE else (6.8, 3.2))
    for i, (a, b) in enumerate(zip(s11, s15)):
        ax.plot([a, b], [i, i], color="#CFCFCF", lw=2.4 if SLIDE else 2, zorder=1)
        ax.scatter([a], [i], s=140 if SLIDE else 80, color=GREY, zorder=3, edgecolor="white")
        ax.scatter([b], [i], s=140 if SLIDE else 80, color=BLUE, zorder=3, edgecolor="white")
    ax.set_yticks(range(len(s11)))
    ax.set_yticklabels([f"seed {i+1}" for i in range(len(s11))],
                       fontsize=15 if SLIDE else 9)
    ax.set_xlim(0.435, 0.60)
    ax.set_ylim(-0.7, len(s11) - 0.25)
    if SLIDE:
        ax.text(0.985, 0.10, f"+{s15.mean()-s11.mean():.3f}",
                transform=ax.transAxes, ha="right", va="bottom",
                fontsize=28, fontweight="bold", color=ACCENT)

    else:
        ax.set_xlabel("row-level multi-class macro-F1")
        ax.text(0.985, 0.05,
                f"mean {s11.mean():.3f} $\\rightarrow$ {s15.mean():.3f}\n"
                f"+{s15.mean()-s11.mean():.3f} in 5 of 5 seeds",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=10,
                bbox=dict(boxstyle="round,pad=0.45", fc="#F5F5F0", ec="#CDCED9"))
    ax.legend([plt.Line2D([], [], marker="o", color=GREY, lw=0),
               plt.Line2D([], [], marker="o", color=BLUE, lw=0)],
              ["11 flow features", "15 (+4 packet shape)"],
              loc="lower left", bbox_to_anchor=(0, 1.01, 1, 0.2), ncol=2,
              fontsize=15 if SLIDE else 9, frameon=False, borderaxespad=0)
    fig.tight_layout()
    save(fig, out("feature_gain"))


def fig_seed_spread():
    seeds = load("metrics_p2_mlp_seeds.json")
    mlp = np.array(seeds["variants"]["mlp_1layer"]["quiet_far"]) * 100
    tree = seeds["tree"]["quiet_far"] * 100
    fig, ax = plt.subplots(figsize=(10, 4.0) if SLIDE else (6.6, 3.2))
    ax.axhline(tree, color=GREEN, lw=2.4)
    ax.text(5.45, tree + (4 if SLIDE else 2), f"tree {tree:.1f} %",
            color=GREEN, ha="right", fontsize=17 if SLIDE else 10)
    ax.plot(np.arange(1, len(mlp) + 1), mlp, "o", ms=20 if SLIDE else 13,
            color=ACCENT, zorder=3, markeredgecolor="white", markeredgewidth=1.4)
    for i, v in enumerate(mlp, start=1):
        if v < 1:
            continue
        ax.text(i, v + (5 if SLIDE else 3.5), f"{v:.1f} %", ha="center",
                fontsize=13 if SLIDE else 10)
    ax.set_xlim(0.4, 5.6)
    ax.set_ylim(-6, 72 if SLIDE else 68)
    ax.set_xticks([1, 2, 3, 4, 5])

    fig.tight_layout()
    save(fig, out("seed_spread"))


def fig_office():
    """What a real office looks like through the frozen binary models."""
    b = load("metrics_p2_benign_augment.json")["variants"]
    fig, ax = plt.subplots(figsize=(9.4, 4.0) if SLIDE else (6.0, 3.2))
    groups = ["office-quiet", "office-day"]
    tree = [100 * b["tree_baseline"]["quiet_far"], 100 * b["tree_baseline"]["day_benign_far"]]
    mlp = [100 * b["mlp_baseline"]["quiet_far"], 100 * b["mlp_baseline"]["day_benign_far"]]
    xs = np.arange(len(groups))
    w = 0.34
    ax.bar(xs - w / 2, tree, width=w, color=GREEN, label="delivered tree")
    ax.bar(xs + w / 2, mlp, width=w, color=ACCENT, label="shipped MLP")
    for x, v in zip(xs - w / 2, tree):
        ax.text(x, v + 1.5, f"{v:.1f} %", ha="center",
                fontsize=17 if SLIDE else 9, fontweight="bold", color=GREEN)
    for x, v in zip(xs + w / 2, mlp):
        ax.text(x, v + 1.5, f"{v:.1f} %", ha="center",
                fontsize=17 if SLIDE else 9, fontweight="bold", color=ACCENT)
    ax.set_xticks(xs)
    ax.set_xticklabels(groups, fontsize=17 if SLIDE else 10)
    ax.set_ylim(0, 62 if SLIDE else 58)

    fig.tight_layout()
    save(fig, out("office"))


def fig_crossgroup():
    mlp = load("cross_group.json")["groups"]
    tree = load("cross_group_tree.json")["groups"]
    groups = sorted(mlp)
    ys = np.arange(len(groups))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4) if SLIDE else (8.6, 3.0), sharey=True)
    panels = (
        (axes[0], "mean_f1_attack_captures", 1, "macro-F1 per capture", (0.86, 0.925)),
        (axes[1], "mean_far_captures", 100, "false alarms (%)", (0, 24)),
    )
    for ax, key, scale, title, xlim in panels:
        ax.scatter([scale * mlp[g]["pooled"][key] for g in groups], ys - 0.12,
                   color=BLUE, s=150 if SLIDE else 80, label="MLP", zorder=3)
        ax.scatter([scale * tree[g]["pooled"][key] for g in groups], ys + 0.12,
                   color=GREEN, s=150 if SLIDE else 80, label="Tree", zorder=3)
        ax.set_title(title, fontsize=17 if SLIDE else 10)
        ax.set_xlim(*xlim)
        ax.grid(axis="x", alpha=0.25)
        if key.startswith("mean_f1"):
            ax.set_xticks([0.86, 0.88, 0.90, 0.92])
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([f"group {g[-1]}" for g in groups],
                            fontsize=15 if SLIDE else 10)
    axes[0].set_ylim(-0.6, len(groups) - 0.4)
    if SLIDE:
        axes[1].legend(loc="upper left", fontsize=13, frameon=False)
    else:
        axes[0].legend(loc="lower left", fontsize=9, frameon=False)
    fig.tight_layout()
    save(fig, out("crossgroup_dots"))


def main():
    style()
    FIGS.mkdir(parents=True, exist_ok=True)
    for fn in (fig_duplicates, fig_two_splits, fig_protocols, fig_metric,
               fig_feature_gain, fig_seed_spread, fig_crossgroup, fig_office):
        fn()
        print("wrote", fn.__name__, "->", out(fn.__name__.replace("fig_", "")))


if __name__ == "__main__":
    main()
