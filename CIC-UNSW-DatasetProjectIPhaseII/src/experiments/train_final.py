"""Train the delivered Phase II models on the final 8-feature set.

The 11-feature datasets stay as the ablation; this script selects the final
eight columns, fits the binary tree/MLP and the multi-class tree on all rows,
and records the deduplicated holdout and per-class grouped-CV numbers.
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier

HERE = Path(__file__).resolve().parent
BASE = HERE.parent.parent
REPORTS = BASE / "reports"
MODELS = BASE / "models"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from preprocess2 import load_phase2, prepare_features, model_pipeline  # noqa: E402
from train2 import eval_cv  # noqa: E402

FINAL = (BASE / "features_final.txt").read_text().split()
FIG = REPORTS / "figs"


def main():
    df = load_phase2(BASE / "phase2_flows_multi.csv")
    Xall, y_multi, _ = prepare_features(df, "label")
    X = Xall[FINAL].copy()
    y_bin = (y_multi != "benign").astype(int)
    groups = pd.util.hash_pandas_object(X, index=False).values

    out = {"features": FINAL, "n_rows": int(len(X))}

    binary = {
        "tree": DecisionTreeClassifier(max_depth=20, class_weight="balanced",
                                       random_state=0),
        "mlp": MLPClassifier(hidden_layer_sizes=(100,), max_iter=300,
                             random_state=0),
    }
    multi = DecisionTreeClassifier(max_depth=20, class_weight="balanced",
                                   random_state=0)

    for name, clf in binary.items():
        pipe = model_pipeline(clf, FINAL)
        pipe.fit(X, y_bin)
        joblib.dump(pipe, MODELS / f"p2_binary_{name}_8f.pkl")
        metrics, _ = eval_cv(model_pipeline(clf, FINAL), X, y_bin, 5, 0,
                             groups=groups)
        out.setdefault("grouped_cv", {})[f"binary_{name}"] = metrics

    multi_pipe = model_pipeline(multi, FINAL)
    multi_pipe.fit(X, y_multi)
    joblib.dump(multi_pipe, MODELS / "p2_multi_tree_8f.pkl")
    metrics, cm = eval_cv(model_pipeline(multi, FINAL), X, y_multi, 5, 0,
                          groups=groups)
    out.setdefault("grouped_cv", {})["multi_tree"] = metrics

    labels = sorted(y_multi.unique())
    per_class = {}
    for i, label in enumerate(labels):
        tp = int(cm[i, i])
        support = int(cm[i, :].sum())
        pred = int(cm[:, i].sum())
        precision = tp / pred if pred else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {
            "precision": round(float(precision), 3),
            "recall": round(float(recall), 3),
            "f1": round(float(f1), 3),
            "support": support,
        }
    out["per_class_multi"] = per_class

    # deduplicated holdout for the final binary models
    # Deduplicate on the full 11-feature signature (the 8-feature projection
    # collapses udpflood to a single row, so deduplicating on it would make a
    # stratified split impossible).
    Xd = Xall.copy(); Xd["_y"] = y_multi
    uni = Xd.drop_duplicates().reset_index(drop=True)
    yu = uni["_y"]; Xu = uni.drop(columns=["_y"])[FINAL]
    yub = (yu != "benign").astype(int)
    try:
        Xtr, Xte, ytr, yte = train_test_split(Xu, yu, test_size=0.2,
                                              stratify=yu, random_state=0)
        holdout_mode = "dedup"
    except ValueError:
        Xtr, Xte, ytr, yte = train_test_split(X, y_multi, test_size=0.2,
                                              stratify=y_multi, random_state=0)
        holdout_mode = "stratified-no-dedup"
    ytrb, yteb = (ytr != "benign").astype(int), (yte != "benign").astype(int)
    hold = {}
    for name, clf in binary.items():
        pipe = model_pipeline(clf, FINAL)
        pipe.fit(Xtr, ytrb)
        pred = pipe.predict(Xte)
        hold[f"binary_{name}"] = {
            "f1_macro": round(float(f1_score(yteb, pred, average="macro")), 3),
            "accuracy": round(float((pred == yteb).mean()), 3),
        }
    mt = model_pipeline(DecisionTreeClassifier(
        max_depth=20, class_weight="balanced", random_state=0), FINAL)
    mt.fit(Xtr, ytr)
    pred = mt.predict(Xte)
    hold["multi_tree"] = {
        "f1_macro": round(float(f1_score(yte, pred, average="macro")), 3),
        "accuracy": round(float((pred == yte).mean()), 3),
    }
    out["dedup_holdout"] = hold
    out["holdout_mode"] = holdout_mode

    path = REPORTS / "metrics_p2_final_8f.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))
    print("wrote", path)

    # confusion matrix for the final multi-class tree
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    row = cm.sum(axis=1, keepdims=True)
    pct = np.divide(cm, row, out=np.zeros_like(cm, dtype=float), where=row > 0) * 100
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(range(len(labels))); ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=7)
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title("Final 8-feature multi-class tree (row-normalised, %)", fontsize=9)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if pct[i, j] >= 0.5:
                ax.text(j, i, f"{pct[i, j]:.0f}", ha="center", va="center",
                        fontsize=7, color="white" if pct[i, j] > 55 else "black")
    fig.tight_layout()
    fig.savefig(FIG / "cm_p2_multi_tree_8f.png", dpi=160)
    plt.close(fig)
    print("wrote", FIG / "cm_p2_multi_tree_8f.png")


if __name__ == "__main__":
    main()
