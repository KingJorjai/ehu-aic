"""Generate the figures used by the Phase II slide deck."""
import json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(HERE))
REP = os.path.join(BASE, "reports")
FIGS = os.path.join(REP, "figs")
os.makedirs(FIGS, exist_ok=True)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, name), dpi=160)
    plt.close(fig)


def class_balance():
    df = pd.read_csv(os.path.join(BASE, "phase2_flows_multi.csv"))
    c = df["label"].value_counts().sort_values()
    total = int(c.sum())
    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    ax.barh(c.index, c.values, color="#5B8DB8")
    ax.set_xlabel("flows (linear scale)")
    ax.set_xlim(0, total * 1.12)
    for i, v in enumerate(c.values):
        ax.text(v + total * 0.01, i, f"{v:,} ({100 * v / total:.1f}%)",
                va="center", fontsize=8)
    save(fig, "p2_class_balance.png")


def model_bars():
    b = json.load(open(os.path.join(REP, "metrics_p2_binary_screen.json")))
    m = json.load(open(os.path.join(REP, "metrics_p2_multi_screen.json")))
    keys = [("tree_depth_5", "Tree d5"), ("tree_depth_10", "Tree d10"),
            ("tree_depth_20", "Tree d20"), ("rf_tuned", "RF"),
            ("mlp_100", "MLP 100"), ("mlp_100x50", "MLP 100x50")]
    x = np.arange(len(keys)); w = 0.38
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.bar(x - w/2, [b[k]["f1_macro"] for k, _ in keys], w, label="binary", color="#1B3A5B")
    ax.bar(x + w/2, [m[k]["f1_macro"] for k, _ in keys], w, label="multi-class", color="#5B8DB8")
    ax.set_xticks(x); ax.set_xticklabels([lab for _, lab in keys], rotation=20)
    ax.set_ylabel("macro-F1"); ax.set_ylim(0, 0.85); ax.legend(frameon=False)
    ax.set_title("Grouped 5-fold CV", fontsize=10)
    save(fig, "p2_models.png")


def tuning_bars():
    d = json.load(open(os.path.join(REP, "metrics_p2_lr.json")))
    lrs = ["0.01", "0.001", "0.0001"]
    x = np.arange(len(lrs)); w = 0.38
    fig, ax = plt.subplots(figsize=(6.4, 3.3))
    ax.bar(x - w/2, [d["binary"][f"lr_{l}"]["f1_macro"] for l in lrs], w,
           label="binary", color="#1B3A5B")
    ax.bar(x + w/2, [d["multi"][f"lr_{l}"]["f1_macro"] for l in lrs], w,
           label="multi-class", color="#5B8DB8")
    ax.set_xticks(x); ax.set_xticklabels([f"lr={l}" for l in lrs])
    ax.set_ylabel("macro-F1"); ax.legend(frameon=False); ax.set_title("Adam learning rate", fontsize=10)
    save(fig, "p2_tuning.png")


def importance():
    d = json.load(open(os.path.join(REP, "diagnostics_binary.json")))
    im = d["permutation_importance"][:6][::-1]
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.barh([i["feature"] for i in im], [i["importance"] for i in im], color="#5B8DB8")
    ax.set_xlabel("permutation importance (binary MLP)")
    save(fig, "p2_importance.png")


def cascade():
    d = json.load(open(os.path.join(REP, "metrics_p2_cascade_grouped.json")))["variants"]
    keys = [("mlp_all", "MLP gate → all classes"), ("mlp_attacks", "MLP gate → attacks"),
            ("tree_attacks", "tree gate → attacks"), ("ae_attacks", "AE gate → attacks")]
    fn = [d[k]["false_negatives"] for k, _ in keys]
    fp = [d[k]["false_positives"] for k, _ in keys]
    y = np.arange(len(keys))[::-1]; h = 0.38
    fig, ax = plt.subplots(figsize=(7.0, 3.2))
    ax.barh(y + h / 2, fn, h, label="false negatives", color="#1B3A5B")
    ax.barh(y - h / 2, fp, h, label="false positives", color="#C0504D")
    ax.set_xscale("log")
    for yy, a, b in zip(y, fn, fp):
        ax.text(a * 1.08, yy + h / 2, str(a), va="center", fontsize=8)
        ax.text(b * 1.08, yy - h / 2, str(b), va="center", fontsize=8)
    ax.set_yticks(y); ax.set_yticklabels([l for _, l in keys])
    ax.set_xlim(3, 30000)
    ax.set_xlabel("count (log scale)")
    ax.legend(frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(0, 1.0))
    save(fig, "p2_cascade.png")


def shift_chart():
    d = json.load(open(os.path.join(REP, "metrics_p2_robust_final.json")))
    sets = ["indist", "shift", "stress"]
    labels = ["in-dist", "plausible shift", "stress"]
    x = np.arange(len(sets)); w = 0.38
    fig, ax = plt.subplots(figsize=(6.8, 3.4))
    ax.bar(x - w/2, [d[s]["baseline_mlp"][0] for s in sets], w, label="baseline", color="#1B3A5B")
    ax.bar(x + w/2, [d[s]["robust_mlp"][0] for s in sets], w, label="robust", color="#5B8DB8")
    ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylabel("binary macro-F1")
    ax.set_ylim(0.7, 1.0); ax.legend(frameon=False); ax.set_title("Parameter-shift robustness", fontsize=10)
    save(fig, "p2_shift.png")


def alternatives():
    # Per-flow alternatives only; the per-window sequence scores are listed
    # separately in the backup slide because they use a different unit.
    items = [("MLP (binary)", 0.491), ("Tree (multi)", 0.443),
             ("PCA+MLP (multi)", 0.339), ("HGB (binary)", 0.431),
             ("log1p MLP (binary)", 0.489), ("Soft voting (binary)", 0.432)]
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    ax.barh([i[0] for i in items][::-1], [i[1] for i in items][::-1], color="#5B8DB8")
    ax.set_xlim(0, 0.65); ax.set_xlabel("best macro-F1")
    for i, (_, v) in enumerate(items[::-1]):
        ax.text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=8)
    save(fig, "p2_alternatives.png")


if __name__ == "__main__":
    class_balance(); model_bars(); tuning_bars(); importance(); cascade(); shift_chart(); alternatives()
    print("figures written to", FIGS)
