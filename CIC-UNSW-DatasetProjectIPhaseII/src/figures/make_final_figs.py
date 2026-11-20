"""Figures for the final report: protocol comparison and real-background FAR."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
# unified figure style for the report (Task 6, Step 1)
matplotlib.rcParams.update({
    "font.size": 8.5, "axes.labelsize": 9, "axes.titlesize": 9.5,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.6,
    "figure.dpi": 150, "savefig.dpi": 150,
})
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent.parent
REP = BASE / "reports"
FIGS = REP / "figs"
FIGS.mkdir(parents=True, exist_ok=True)


def load(name):
    with open(REP / name) as f:
        return json.load(f)


def fig_protocols():
    m = load("metrics_p2_perclass.json")["15f"]
    ceiling = load("metrics_p2_multiclass_final.json")["structural_macro_ceiling"]
    labels = ["row-level,\ngrouped", "one case per\nsignature", "signature-level,\n8 classes merged"]
    vals = [m["row"]["f1_macro"], m["signature"]["f1_macro"], m["signature_merged"]["f1_macro"]]
    errs = [m["row"]["f1_macro_sd"], m["signature"]["f1_macro_sd"],
            m["signature_merged"]["f1_macro_sd"]]

    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    bars = ax.bar(labels, vals, yerr=errs, capsize=4, color=["#8c8c8c", "#2b6cb0", "#2f855a"])
    # two ceilings: 7/9 for the 9-class protocols and 7/8 once the two floods are
    # merged, so the merged bar is not compared with a bound that does not apply
    ax.plot([-0.5, 1.5], [ceiling, ceiling], ls="--", lw=1.2, color="#c53030")
    ax.text(-0.42, ceiling + 0.02, f"9-class ceiling {ceiling:.3f}", ha="left",
            va="bottom", color="#c53030", fontsize=8)
    merged = 7.0 / 8.0
    ax.plot([1.5, 2.5], [merged, merged], ls=":", lw=1.4, color="#c53030")
    ax.text(2.42, merged + 0.02, f"8-class ceiling {merged:.3f}", ha="right",
            va="bottom", color="#c53030", fontsize=8)
    ax.set_ylabel("macro-F1 (9 classes, 5 seeds)")
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y", alpha=0.25)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v / 2, f"{v:.3f}", ha="center", color="white",
                fontsize=9, fontweight="bold")
    fig.tight_layout()
    out = FIGS / "p2_multiclass_protocols.png"
    fig.savefig(out, dpi=150); plt.close(fig)
    print("wrote", out)


def fig_real_background():
    b = load("metrics_p2_benign_augment.json")["variants"]
    models = ["tree", "mlp", "rf"]
    quiet = [b[f"{m}_baseline"]["quiet_far"] for m in models]
    day = [b[f"{m}_baseline"]["day_benign_far"] for m in models]
    x = np.arange(len(models)); w = 0.36
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    ax.bar(x - w / 2, np.array(quiet) * 100, w, label="office-quiet", color="#2b6cb0")
    ax.bar(x + w / 2, np.array(day) * 100, w, label="office-day (benign)", color="#dd6b20")
    ax.set_xticks(x); ax.set_xticklabels([m.upper() if m != "mlp" else "MLP" for m in models])
    ax.set_ylabel("false-alarm rate on real traffic (%)")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    for i, (a, c) in enumerate(zip(quiet, day)):
        ax.text(i - w / 2, a * 100 + 1, f"{a*100:.1f}", ha="center", fontsize=8)
        ax.text(i + w / 2, c * 100 + 1, f"{c*100:.1f}", ha="center", fontsize=8)
    fig.tight_layout()
    out = FIGS / "p2_real_background.png"
    fig.savefig(out, dpi=150); plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    fig_protocols()
    fig_real_background()
