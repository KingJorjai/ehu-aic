"""Confusion matrix of the delivered multi-class tree at signature level.

Same protocol as `multiclass_final.py` / `perclass.py`: one case per distinct
feature vector, majority label per signature, 5-fold stratified CV, five seeds,
15 features.  Saves the row-normalised matrix and the per-class F1 used in the
row labels.

    python src/experiments/multiclass_cm.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

HERE = Path(__file__).resolve().parent
BASE = HERE.parent.parent
REPORTS = BASE / "reports"
FIGS = REPORTS / "figs"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from preprocess2 import load_phase2, prepare_features, model_pipeline  # noqa: E402

GREEN = "#2f855a"
ACCENT = "#c53030"
SEEDS = (0, 1, 2, 3, 4)


def main():
    df = load_phase2(BASE / "phase2_flows_multi.csv")
    X, y, cols = prepare_features(df, "label")
    sig = pd.util.hash_pandas_object(X, index=False).values

    frame = pd.DataFrame(X)
    frame["_y"] = y.values
    frame["_sig"] = sig
    majority = (frame.groupby("_sig")["_y"]
                .agg(lambda s: s.value_counts().sort_values(ascending=False).index[0]))
    ded = frame.drop_duplicates("_sig").set_index("_sig")
    Xd, yd = ded[cols], majority.reindex(ded.index)
    labels = sorted(yd.unique())
    n = len(labels)

    cms, f1s = [], []
    for seed in SEEDS:
        splits = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
                      .split(Xd, yd))
        P, T = [], []
        for tr, te in splits:
            pipe = model_pipeline(
                DecisionTreeClassifier(max_depth=20, class_weight="balanced",
                                       random_state=0),
                cols,
            )
            pipe.fit(Xd.iloc[tr], yd.iloc[tr])
            P.append(pipe.predict(Xd.iloc[te]))
            T.append(yd.iloc[te].to_numpy())
        P, T = np.concatenate(P), np.concatenate(T)
        cms.append(confusion_matrix(T, P, labels=labels))
        f1s.append(f1_score(T, P, average=None, labels=labels, zero_division=0))

    mean_cm = np.mean(cms, axis=0)
    row_sums = mean_cm.sum(axis=1, keepdims=True)
    norm = np.divide(mean_cm, row_sums, out=np.zeros_like(mean_cm), where=row_sums > 0)
    mean_f1 = np.mean(f1s, axis=0)

    out = {
        "protocol": "signature level, 15 features, 5-fold stratified CV, 5 seeds",
        "labels": labels,
        "per_class_f1": {k: round(float(v), 3) for k, v in zip(labels, mean_f1)},
        "row_normalised_confusion": {
            row: {col: round(float(norm[i, j]), 3) for j, col in enumerate(labels)}
            for i, row in enumerate(labels)
        },
    }
    (REPORTS / "metrics_p2_multiclass_cm.json").write_text(
        json.dumps(out, indent=1) + "\n")

    fig, ax = plt.subplots(figsize=(9.2, 7.2))
    colors = np.zeros((n, n, 3))
    for i in range(n):
        for j in range(n):
            base = np.array(to_rgb(GREEN if i == j else ACCENT))
            alpha = 0.10 + 0.75 * norm[i, j]
            colors[i, j] = 1 - (1 - base) * alpha
    ax.imshow(colors, aspect="auto")
    for i in range(n):
        for j in range(n):
            v = norm[i, j]
            if v >= 0.005:
                ax.text(j, i, f"{100 * v:.0f}", ha="center", va="center",
                        fontsize=9, fontweight="bold",
                        color="white" if v > 0.55 else "#222222")
    ax.set_xticks(range(n))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=10)
    ax.set_yticks(range(n))
    ax.set_yticklabels([f"{lab} ({f1:.3f})" for lab, f1 in zip(labels, mean_f1)],
                       fontsize=10)
    ax.set_xlabel("predicted class", fontsize=11)
    ax.set_ylabel("true class (F1)", fontsize=11)
    ax.set_title("Signature level, 15 features, 5 seeds; cells row-normalised (%)",
                 fontsize=11)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGS / "s_multiclass_cm.png", dpi=150)
    plt.close(fig)
    print("wrote", FIGS / "s_multiclass_cm.png")
    print("wrote", REPORTS / "metrics_p2_multiclass_cm.json")


if __name__ == "__main__":
    main()
