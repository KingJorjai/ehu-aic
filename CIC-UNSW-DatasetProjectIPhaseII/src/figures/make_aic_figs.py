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
from matplotlib.colors import to_rgb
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
    ax.set_xticks([1, 10, 20, 30] if SLIDE else [1, 10, 20, 30, 40])
    ax.set_xlabel("behaviour rank", fontsize=14 if SLIDE else 9)
    ax.set_ylabel("flows per signature", fontsize=13 if SLIDE else 9)
    handles = [plt.Rectangle((0, 0), 1, 1, color=ACCENT),
               plt.Rectangle((0, 0), 1, 1, color=BLUE),
               plt.Rectangle((0, 0), 1, 1, color=GREY)]
    ax.legend(handles, ["largest signature", "top five", "remaining signatures"],
              loc="upper right", fontsize=12 if SLIDE else 8, frameon=False)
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
    fig, (axl, axr) = plt.subplots(1, 2, figsize=(12.5, 4.2),
                                   gridspec_kw={"width_ratios": [1, 1.5]})
    vals = [0.970, 0.776]
    axl.bar(["random\n80/20", "grouped by\nsignature"], vals,
            color=[GREY, BLUE], width=0.55)
    for i, v in enumerate(vals):
        axl.text(i, v + 0.03, f"{v:.3f}", ha="center", fontsize=22,
                 fontweight="bold", color=ACCENT if v < 0.8 else "#333333")
    axl.set_ylim(0, 1.24)
    axl.set_yticks([0, 0.5, 1.0])
    axl.tick_params(axis="both", labelsize=12)
    axl.set_ylabel("macro-F1", fontsize=12)
    axl.set_title("Binary tree (11 features)", fontsize=13)
    pc = load("metrics_p2_perclass.json")["15f"]
    vals = [pc["row"]["f1_macro"], pc["signature"]["f1_macro"],
            pc["signature_merged"]["f1_macro"]]
    errs = [pc["row"]["f1_macro_sd"], pc["signature"]["f1_macro_sd"],
            pc["signature_merged"]["f1_macro_sd"]]
    bars = axr.bar(["row\nlevel", "one per\nsignature", "8 classes\nmerged"], vals,
                   yerr=errs, capsize=3, color=[GREY, BLUE, GREEN], width=0.55)
    axr.plot([-0.45, 1.45], [7 / 9, 7 / 9], ls="--", lw=1.5, color=ACCENT)
    axr.plot([1.55, 2.45], [7 / 8, 7 / 8], ls=":", lw=1.7, color=ACCENT)
    axr.text(-0.4, 7 / 9 + 0.012, "7/9", color=ACCENT, fontsize=12, va="bottom")
    axr.text(2.4, 7 / 8 + 0.012, "7/8", color=ACCENT, fontsize=12, va="bottom", ha="right")
    for b, v in zip(bars, vals):
        axr.text(b.get_x() + b.get_width() / 2, v / 2, f"{v:.3f}", ha="center",
                 color="white", fontsize=13, fontweight="bold")
    axr.set_ylim(0, 1.04)
    axr.tick_params(axis="both", labelsize=12)
    axr.set_ylabel("macro-F1", fontsize=12)
    axr.set_title("Multi-class tree (15 features)", fontsize=13)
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
    ax.set_xlabel("row-level multi-class macro-F1", fontsize=14 if SLIDE else 9)
    ax.set_ylabel("initialisation", fontsize=14 if SLIDE else 9)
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
    fig, ax = plt.subplots(figsize=(9.6, 4.0) if SLIDE else (6.6, 3.2))
    xs = np.arange(1, len(mlp) + 1)
    ax.bar(xs, mlp, width=0.58, color=ACCENT, label="MLP")
    for x, v in zip(xs, mlp):
        ax.text(x, v + (2 if SLIDE else 1.5), f"{v:.1f} %", ha="center",
                fontsize=13 if SLIDE else 10)
    ax.axhline(tree, color=GREEN, lw=2.4, label="tree")
    ax.text(5.45, tree + (4 if SLIDE else 2), f"tree {tree:.1f} %",
            color=GREEN, ha="right", fontsize=17 if SLIDE else 10)
    ax.set_xlim(0.4, 5.6)
    ax.set_ylim(0, 70 if SLIDE else 66)
    ax.set_xticks(xs)
    ax.set_xlabel("initialisation", fontsize=14 if SLIDE else 9)
    ax.set_ylabel("false alarms (%)", fontsize=13 if SLIDE else 9)
    ax.legend(loc="center", fontsize=13 if SLIDE else 8, frameon=False)

    fig.tight_layout()
    save(fig, out("seed_spread"))


def fig_perclass():
    """Per-class F1 of the delivered multi-class tree at signature level."""
    pc = load("metrics_p2_perclass.json")["15f"]["signature"]["per_class_f1"]
    items = sorted(pc.items(), key=lambda kv: kv[1])
    names = [k for k, _ in items]
    vals = [v for _, v in items]
    colors = [ACCENT if v == 0 else (GREEN if v >= 0.92 else GREY) for v in vals]
    fig, ax = plt.subplots(figsize=(8.6, 4.4) if SLIDE else (6.4, 3.6))
    bars = ax.barh(names, vals, color=colors, height=0.62)
    for b, v in zip(bars, vals):
        ax.text(v + 0.012, b.get_y() + b.get_height() / 2, f"{v:.3f}",
                va="center", fontsize=12 if SLIDE else 8,
                color="#333333")
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("F1 at signature level", fontsize=14 if SLIDE else 9)
    ax.tick_params(axis="both", labelsize=13 if SLIDE else 8)
    handles = [plt.Rectangle((0, 0), 1, 1, color=GREEN),
               plt.Rectangle((0, 0), 1, 1, color=GREY),
               plt.Rectangle((0, 0), 1, 1, color=ACCENT)]
    ax.legend(handles, ["F1 $\\geq$ 0.92", "reachable $<$ 0.92", "single case"],
              loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3,
              fontsize=10 if SLIDE else 8, frameon=False)

    fig.tight_layout()
    save(fig, out("perclass"))


def fig_model_selection():
    """Binary model selection: grouped CV versus the optimistic holdout."""
    bs = load("metrics_p2_binary_screen.json")
    bh = load("metrics_p2_binary_holdout.json")
    ext = load("metrics_p2_extractor_features.json")
    models = ["Tree (d=20)", "MLP (100)", "RF"]
    grouped = [ext["binary_11"]["f1_macro_mean"], bs["mlp_100"]["f1_macro"],
               bs["rf_tuned"]["f1_macro"]]
    holdout = [bh["tree"]["f1_macro"], bh["mlp"]["f1_macro"], bh["rf"]["f1_macro"]]
    fig, ax = plt.subplots(figsize=(9.8, 4.4) if SLIDE else (7.0, 3.4))
    xs = np.arange(len(models))
    w = 0.36
    ax.bar(xs - w / 2, grouped, width=w, color=BLUE, label="grouped CV (honest)")
    ax.bar(xs + w / 2, holdout, width=w, color=GREY, label="holdout (optimistic)")
    for x, v in zip(xs - w / 2, grouped):
        ax.text(x, v + 0.02, f"{v:.3f}", ha="center", fontsize=13 if SLIDE else 9,
                color=BLUE, fontweight="bold")
    for x, v in zip(xs + w / 2, holdout):
        ax.text(x, v + 0.02, f"{v:.3f}", ha="center", fontsize=13 if SLIDE else 9,
                color="#555555", fontweight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels(models, fontsize=15 if SLIDE else 10)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("macro-F1", fontsize=14 if SLIDE else 9)
    ax.tick_params(axis="y", labelsize=12)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2,
              fontsize=13 if SLIDE else 9, frameon=False)

    fig.tight_layout()
    save(fig, out("model_selection"))


def fig_threshold():
    """Operating point: what each threshold costs in missed attacks and false alarms."""
    labels = ["0.5", "5 % FAR", "nested CV"]
    miss = [0.0, 45.5, 71.4]
    far = [17.0, 5.0, 0.1]
    fig, ax = plt.subplots(figsize=(8.6, 4.2) if SLIDE else (6.2, 3.2))
    xs = np.arange(len(labels))
    w = 0.36
    ax.bar(xs - w / 2, miss, width=w, color=ACCENT, label="missed attacks")
    ax.bar(xs + w / 2, far, width=w, color=BLUE, label="false alarms")
    miss_lab = ["0.0 %", "45.5 %", "71.4 %"]
    far_lab = ["17.0 %", "5.0 %", "0.1 %"]
    for x, v, lab in zip(xs - w / 2, miss, miss_lab):
        ax.text(x, v + 2.0, lab, ha="center",
                fontsize=12 if SLIDE else 8, color=ACCENT, fontweight="bold")
    for x, v, lab in zip(xs + w / 2, far, far_lab):
        ax.text(x, v + 2.0, lab, ha="center",
                fontsize=12 if SLIDE else 8, color=BLUE, fontweight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=15 if SLIDE else 10)
    ax.set_xlabel("operating point", fontsize=14 if SLIDE else 9)
    ax.set_ylabel("rate (%)", fontsize=14 if SLIDE else 9)
    ax.set_ylim(0, 86)
    ax.tick_params(axis="y", labelsize=12)
    ax.legend(loc="upper left", fontsize=13 if SLIDE else 9, frameon=False)

    fig.tight_layout()
    save(fig, out("threshold"))


def fig_office():
    """Confusion matrices on office-day: false alarms and missed attacks."""
    b = load("metrics_p2_benign_augment.json")["variants"]
    n_benign, n_attack = 824, 2573
    mats = {
        "Tree": np.array([
            [1 - b["tree_baseline"]["day_benign_far"], b["tree_baseline"]["day_benign_far"]],
            [1 - b["tree_baseline"]["day_attack_recall"], b["tree_baseline"]["day_attack_recall"]],
        ]),
        "MLP": np.array([
            [1 - b["mlp_baseline"]["day_benign_far"], b["mlp_baseline"]["day_benign_far"]],
            [1 - b["mlp_baseline"]["day_attack_recall"], b["mlp_baseline"]["day_attack_recall"]],
        ]),
    }
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.6) if SLIDE else (7.2, 3.8))
    for ax, (title, mat) in zip(axes, mats.items()):
        colors = np.zeros((2, 2, 3))
        for i in range(2):
            for j in range(2):
                base = np.array(to_rgb(GREEN if i == j else ACCENT))
                alpha = 0.18 + 0.62 * mat[i, j]
                colors[i, j] = 1 - (1 - base) * alpha
        ax.imshow(colors, aspect="auto")
        for i in range(2):
            for j in range(2):
                n = int(round(mat[i, j] * (n_benign if i == 0 else n_attack)))
                ax.text(j, i, f"{100 * mat[i, j]:.1f} %\n({n})", ha="center", va="center",
                        fontsize=15 if SLIDE else 9, fontweight="bold",
                        color="white" if mat[i, j] > 0.55 else "#222222")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["pred benign", "pred attack"], fontsize=14 if SLIDE else 9)
        ax.set_yticks([0, 1])
        ax.set_yticklabels([f"benign\n({n_benign})", f"attack\n({n_attack})"],
                           fontsize=14 if SLIDE else 9)
        ax.set_title(title, fontsize=17 if SLIDE else 10)
        ax.set_xlabel("prediction", fontsize=13 if SLIDE else 8)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0].set_ylabel("true label", fontsize=13 if SLIDE else 8)

    fig.tight_layout()
    save(fig, out("office"))


def fig_miss_far():
    """Operating trade-off: missed attacks against false alarms."""
    b = load("metrics_p2_benign_augment.json")["variants"]
    h = load("metrics_p2_holdout_far.json")["models"]
    cg = load("cross_group.json")["groups"]
    cgt = load("cross_group_tree.json")["groups"]
    cg_far = 100 * np.mean([g["pooled"]["mean_far_captures"] for g in cg.values()])
    cgt_far = 100 * np.mean([g["pooled"]["mean_far_captures"] for g in cgt.values()])
    cgt_miss = 100 * np.mean([g["pooled"]["miss"] for g in cgt.values()])
    tree = [(100 * h["tree"]["miss"], 100 * h["tree"]["far"], "generated"),
            (cgt_miss, cgt_far, "cross-group"),
            (100 * (1 - b["tree_baseline"]["day_attack_recall"]),
             100 * b["tree_baseline"]["day_benign_far"], "real office")]
    mlp = [(100 * h["mlp"]["miss"], 100 * h["mlp"]["far"], "generated"),
           (0.0, cg_far, "cross-group"),
           (100 * (1 - b["mlp_baseline"]["day_attack_recall"]),
            100 * b["mlp_baseline"]["day_benign_far"], "real office")]
    fig, ax = plt.subplots(figsize=(7.4, 4.8) if SLIDE else (6.4, 3.6))
    markers = {"generated": "o", "cross-group": "^", "real office": "s"}
    for pts, color in ((tree, GREEN), (mlp, ACCENT)):
        for x, y, setting in pts:
            ax.scatter([x], [y], s=90 if SLIDE else 55, color=color,
                       marker=markers[setting], zorder=3, edgecolor="white",
                       linewidth=0.8)
    ax.set_xlim(-4, 64)
    ax.set_ylim(-4, 64)
    ax.set_xlabel("missed attacks (%)", fontsize=14 if SLIDE else 9)
    ax.set_ylabel("false alarms (%)", fontsize=14 if SLIDE else 9)
    ax.grid(alpha=0.22)
    handles = [plt.Line2D([], [], marker="o", ls="", color=GREEN, label="delivered tree"),
               plt.Line2D([], [], marker="o", ls="", color=ACCENT, label="MLP contrast"),
               plt.Line2D([], [], marker="o", ls="", color=GREY, label="generated"),
               plt.Line2D([], [], marker="^", ls="", color=GREY, label="cross-group"),
               plt.Line2D([], [], marker="s", ls="", color=GREY, label="real office")]
    ax.legend(handles=handles, loc="upper right",
              fontsize=13 if SLIDE else 8, frameon=False)

    fig.tight_layout()
    save(fig, out("miss_far"))


def fig_crossgroup():
    mlp = load("cross_group.json")["groups"]
    tree = load("cross_group_tree.json")["groups"]
    hold = load("metrics_p2_holdout_far.json")["models"]
    cross = sorted(mlp)
    groups = ["Own"] + cross
    ys = np.arange(len(groups))
    own = {
        "mlp": {"mean_f1_attack_captures": hold["mlp"]["f1_macro"],
                "mean_far_captures": hold["mlp"]["far"]},
        "tree": {"mean_f1_attack_captures": hold["tree"]["f1_macro"],
                 "mean_far_captures": hold["tree"]["far"]},
    }
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8) if SLIDE else (8.6, 3.2), sharey=True)
    panels = (
        (axes[0], "mean_f1_attack_captures", 1, "macro-F1 per capture", (0.86, 0.995)),
        (axes[1], "mean_far_captures", 100, "false alarms (%)", (0, 24)),
    )
    for ax, key, scale, title, xlim in panels:
        ax.axhspan(-0.5, 0.5, color=GREY, alpha=0.08, zorder=0)
        mv = [scale * mlp[g]["pooled"][key] for g in cross]
        tv = [scale * tree[g]["pooled"][key] for g in cross]
        for y, m, t in zip(ys[1:], mv, tv):
            ax.plot([m, t], [y, y], color=GREY, lw=2.0, zorder=1)
        ax.scatter(mv, ys[1:], color=BLUE, s=140 if SLIDE else 80,
                   zorder=3, edgecolor="white")
        ax.scatter(tv, ys[1:], color=GREEN, s=140 if SLIDE else 80,
                   zorder=3, edgecolor="white")
        mo = scale * own["mlp"][key]
        to = scale * own["tree"][key]
        ax.plot([mo, to], [0, 0], color=GREY, lw=2.0, zorder=1)
        ax.scatter([mo], [0], color=BLUE, s=140 if SLIDE else 80,
                   zorder=3, edgecolor="white")
        ax.scatter([to], [0], color=GREEN, s=140 if SLIDE else 80,
                   zorder=3, edgecolor="white")
        ax.set_title(title, fontsize=17 if SLIDE else 10)
        ax.set_xlim(*xlim)
        ax.grid(axis="x", alpha=0.25)
        if key.startswith("mean_f1"):
            ax.set_xticks([0.86, 0.90, 0.94, 0.98])
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels(["Own (holdout)"] + [f"group {g[-1]}" for g in cross],
                            fontsize=15 if SLIDE else 10)
    axes[0].set_ylim(-0.6, len(groups) - 0.4)
    handles = [plt.Line2D([], [], marker="o", ls="", color=BLUE, label="MLP"),
               plt.Line2D([], [], marker="o", ls="", color=GREEN, label="Tree"),
               plt.Rectangle((0, 0), 1, 1, color=GREY, alpha=0.25,
                             label="Own = holdout")]
    if SLIDE:
        axes[1].legend(handles=handles, loc="upper left", fontsize=12, frameon=False)
    else:
        axes[0].legend(handles=handles, loc="lower left", fontsize=8, frameon=False)
    fig.tight_layout()
    save(fig, out("crossgroup_dots"))


def main():
    style()
    FIGS.mkdir(parents=True, exist_ok=True)
    for fn in (fig_duplicates, fig_two_splits, fig_protocols, fig_metric,
               fig_feature_gain, fig_seed_spread, fig_crossgroup, fig_office,
               fig_miss_far, fig_threshold, fig_perclass, fig_model_selection):
        fn()
        print("wrote", fn.__name__, "->", out(fn.__name__.replace("fig_", "")))


if __name__ == "__main__":
    main()
