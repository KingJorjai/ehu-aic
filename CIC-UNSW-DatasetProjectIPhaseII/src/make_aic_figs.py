"""Figures for the narrative AIC deck.

Five pictures, each carrying one idea, built from the artefacts the report
already audits. Same palette and typography as the report figures.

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
BASE = HERE.parent
REPORTS = BASE / "reports"
FIGS = REPORTS / "figs"
sys.path.insert(0, str(HERE))

BLUE = "#2b6cb0"
GREEN = "#2f855a"
GREY = "#8c8c8c"
ACCENT = "#c53030"
DARK = "#1B3A5B"

plt.rcParams.update({
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#444444",
    "figure.dpi": 150,
})


def load(name):
    with open(REPORTS / name) as f:
        return json.load(f)


def fig_duplicates():
    """18 540 rows, 2 384 behaviours, and five of them are three quarters of the data."""
    df = pd.read_csv(BASE / "phase2_flows_bin.csv")
    feats = (BASE / "features.txt").read_text().split()
    sig = pd.util.hash_pandas_object(df[feats], index=False).values
    sizes = pd.Series(sig).value_counts().values
    shown = 40
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    xs = np.arange(1, shown + 1)
    colors = [ACCENT] + [BLUE if i < 5 else GREY for i in range(1, shown)]
    ax.bar(xs, sizes[:shown], color=colors, width=0.8)
    ax.set_yscale("log")
    ax.set_xlabel("distinct behaviour (ranked by number of flows)")
    ax.set_ylabel("flows sharing that behaviour")
    ax.set_ylim(1, 9000)
    ax.annotate(f"{sizes[0]:,}".replace(",", " ") + " identical\nbenign flows",
                xy=(1, sizes[0]), xytext=(6, 4200),
                arrowprops=dict(arrowstyle="-|>", color=ACCENT, lw=1.2),
                color=ACCENT, fontsize=11, va="center")
    ax.text(0.99, 0.05, f"18 540 flows\n2 384 behaviours\n\nthe five largest groups\nare 75 % of the rows",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=10,
            bbox=dict(boxstyle="round,pad=0.5", fc="#F5F5F0", ec="#CDCED9"))
    ax.set_xticks([1, 10, 20, 30, 40])
    fig.tight_layout()
    fig.savefig(FIGS / "p2_duplicates.png"); plt.close(fig)


def fig_two_splits():
    """The same model scores 0.970 or 0.776 depending on the split."""
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    labels = ["random\n80/20 split", "grouped by\nsignature"]
    vals = [0.970, 0.776]
    bars = ax.bar(labels, vals, color=[GREY, BLUE], width=0.45)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.035, f"{v:.3f}",
                ha="center", fontsize=18, fontweight="bold",
                color=ACCENT if v < 0.8 else "#333333")
    ax.set_ylim(0, 1.16)
    ax.set_ylabel("macro-F1")
    ax.annotate("", xy=(0.88, 0.90), xytext=(0.12, 1.03),
                arrowprops=dict(arrowstyle="-|>", color=ACCENT, lw=1.8,
                                connectionstyle="arc3,rad=-0.25"))
    ax.text(0.5, 0.55, "same model\nsame data", ha="center", fontsize=11,
            color="#444444")
    ax.text(0.5, 1.05, "the protocol decides the score", ha="center", fontsize=11,
            color=ACCENT, transform=ax.transAxes)
    fig.tight_layout()
    fig.savefig(FIGS / "p2_two_splits.png"); plt.close(fig)


def fig_feature_gain():
    """Four packet-shape features: 0.456 to 0.497, five seeds out of five."""
    ext = load("metrics_p2_extractor_features.json")
    s11 = np.array(ext["multi_11"]["f1_per_seed"])
    s15 = np.array(ext["multi_15"]["f1_per_seed"])
    fig, ax = plt.subplots(figsize=(6.8, 3.2))
    for i, (a, b) in enumerate(zip(s11, s15)):
        ax.plot([a, b], [i, i], color="#CFCFCF", lw=2, zorder=1)
        ax.scatter([a], [i], s=80, color=GREY, zorder=3, edgecolor="white")
        ax.scatter([b], [i], s=80, color=BLUE, zorder=3, edgecolor="white")
    ax.set_yticks(range(len(s11)))
    ax.set_yticklabels([f"seed {i+1}" for i in range(len(s11))], fontsize=9)
    ax.set_xlabel("row-level multi-class macro-F1")
    ax.set_xlim(0.435, 0.60)
    ax.set_ylim(-0.7, len(s11) - 0.3)
    ax.text(0.985, 0.05,
            f"mean {s11.mean():.3f} $\\rightarrow$ {s15.mean():.3f}\n"
            f"+{s15.mean()-s11.mean():.3f} in 5 of 5 seeds",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=10,
            bbox=dict(boxstyle="round,pad=0.45", fc="#F5F5F0", ec="#CDCED9"))
    ax.scatter([], [], color=GREY, label="11 flow features")
    ax.scatter([], [], color=BLUE, label="15 (+4 packet shape)")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01, 1, 0.2), ncol=2,
              fontsize=9, frameon=False, borderaxespad=0)
    fig.tight_layout()
    fig.savefig(FIGS / "p2_feature_gain.png"); plt.close(fig)


def fig_seed_spread():
    """The 51 % is one initialisation; the recipe gives 0, 0, 51, 55 and 57."""
    seeds = load("metrics_p2_mlp_seeds.json")
    mlp = np.array(seeds["variants"]["mlp_1layer"]["quiet_far"]) * 100
    tree = seeds["tree"]["quiet_far"] * 100
    fig, ax = plt.subplots(figsize=(6.6, 3.2))
    ax.axhline(tree, color=GREEN, lw=2, ls="-")
    ax.text(5.45, tree + 2, f"tree {tree:.1f} % (no random init)", color=GREEN,
            ha="right", fontsize=10)
    ax.plot(np.arange(1, len(mlp) + 1), mlp, "o", ms=13, color=ACCENT, zorder=3,
            markeredgecolor="white", markeredgewidth=1.2)
    for i, v in enumerate(mlp, start=1):
        ax.text(i, v + 3.5, f"{v:.1f} %", ha="center", fontsize=10)
    ax.set_xlim(0.4, 5.6)
    ax.set_ylim(-5, 68)
    ax.set_xlabel("initialisation of the same one-layer MLP")
    ax.set_ylabel("false alarms on office-quiet (%)")
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.text(0.02, 0.95, "the collapse is bimodal, not universal",
            transform=ax.transAxes, fontsize=11, color=ACCENT, va="top")
    fig.tight_layout()
    fig.savefig(FIGS / "p2_seed_spread.png"); plt.close(fig)


def fig_crossgroup():
    """Four groups, frozen model: high F1, 14-20 % FAR."""
    mlp = load("cross_group.json")["groups"]
    tree = load("cross_group_tree.json")["groups"]
    groups = sorted(mlp)
    ys = np.arange(len(groups))
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.0), sharey=True)
    panels = (
        (axes[0], "mean_f1_attack_captures", 1, "macro-F1 per capture", (0.86, 0.925)),
        (axes[1], "mean_far_captures", 100, "false alarms (%)", (0, 24)),
    )
    for ax, key, scale, title, xlim in panels:
        ax.scatter([scale * mlp[g]["pooled"][key] for g in groups], ys - 0.12,
                   color=BLUE, s=80, label="MLP", zorder=3)
        ax.scatter([scale * tree[g]["pooled"][key] for g in groups], ys + 0.12,
                   color=GREEN, s=80, label="Tree", zorder=3)
        ax.set_title(title, fontsize=10)
        ax.set_xlim(*xlim)
        if key.startswith("mean_f1"):
            ax.set_xticks([0.86, 0.88, 0.90, 0.92])
        ax.grid(axis="x", alpha=0.25)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([f"group {g[-1]}" for g in groups])
    axes[0].set_ylim(-0.6, len(groups) - 0.4)
    axes[0].legend(loc="lower left", fontsize=9, frameon=False)
    fig.tight_layout()
    fig.savefig(FIGS / "p2_crossgroup_dots.png"); plt.close(fig)


def main():
    FIGS.mkdir(parents=True, exist_ok=True)
    for fn in (fig_duplicates, fig_two_splits, fig_feature_gain, fig_seed_spread,
               fig_crossgroup):
        fn()
        print("wrote", fn.__name__)


if __name__ == "__main__":
    main()
