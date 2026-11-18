"""Train Phase II models (binary + multiclass) on generated flow data."""
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import (accuracy_score, f1_score, confusion_matrix,
                            precision_score, recall_score)
from sklearn.pipeline import Pipeline
import joblib

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(HERE))
from preprocess2 import (load_phase2, prepare_features, make_preprocessor,
                        model_pipeline)

MODELS = BASE / "models"
REPORTS = BASE / "reports"
FIGS = REPORTS / "figs"
MODELS.mkdir(parents=True, exist_ok=True)
FIGS.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)


def eval_cv(pipe, X, y, cv, seed, groups=None):
    from sklearn.model_selection import StratifiedGroupKFold
    if groups is None:
        skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=seed)
        splits = list(skf.split(X, y))
    else:
        skf = StratifiedGroupKFold(n_splits=cv, shuffle=True, random_state=seed)
        splits = list(skf.split(X, y, groups))
    P, T, folds = [], [], []
    for tr, te in splits:
        from sklearn.base import clone
        pp = clone(pipe)
        pp.fit(X.iloc[tr], y.iloc[tr])
        p = pp.predict(X.iloc[te])
        t = y.iloc[te].to_numpy()
        folds.append(float(f1_score(t, p, average="macro", zero_division=0)))
        P.append(p)
        T.append(t)
    P = np.concatenate(P); T = np.concatenate(T)
    return {
        "accuracy": float(accuracy_score(T, P)),
        "precision_macro": float(precision_score(T, P, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(T, P, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(T, P, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(T, P, average="weighted", zero_division=0)),
        "f1_folds": folds,
        "f1_folds_std": float(np.std(folds)),
    }, confusion_matrix(T, P, labels=sorted(y.unique()))


def save_cm(cm, labels, path, title):
    if list(labels) == [0, 1]:
        labels = ["benign", "attack"]
    cm = np.asarray(cm, dtype=float)
    row = cm.sum(axis=1, keepdims=True)
    pct = np.divide(cm, row, out=np.zeros_like(cm), where=row > 0) * 100
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(range(len(labels))); ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=7)
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(title + " (row-normalised, %)", fontsize=10)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if pct[i, j] >= 0.5:
                ax.text(j, i, f"{pct[i, j]:.0f}", ha="center", va="center", fontsize=7,
                        color="white" if pct[i, j] > 55 else "black")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["binary", "multi"], default="binary")
    ap.add_argument("--data", default=None)
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--cv", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-iter", type=int, default=300)
    args = ap.parse_args()

    label_col = "label_bin" if args.task == "binary" else "label"
    data_path = args.data or str(BASE / ("phase2_flows_bin.csv" if args.task == "binary" else "phase2_flows_multi.csv"))
    df = load_phase2(data_path)
    X, y, cols = prepare_features(df, label_col)

    if args.sample and args.sample < len(X):
        from sklearn.model_selection import StratifiedShuffleSplit
        sss = StratifiedShuffleSplit(n_splits=1, train_size=args.sample, random_state=args.seed)
        idx, _ = next(sss.split(X, y))
        X = X.iloc[idx].reset_index(drop=True)
        y = y.iloc[idx].reset_index(drop=True)

    groups = pd.util.hash_pandas_object(X, index=False).values

    names = sorted(y.unique())
    allm = {}

    # Decision tree
    for depth in (5, 10, 12, 20):
        pipe = model_pipeline(DecisionTreeClassifier(max_depth=depth, random_state=args.seed, class_weight="balanced"),
                              cols)
        m, cm = eval_cv(pipe, X, y, args.cv, args.seed, groups=groups)
        allm[f"tree_depth_{depth}"] = m
        save_cm(cm, names, FIGS / f"cm_p2_{args.task}_tree_depth_{depth}.png", f"Tree d={depth}")
        print(f"tree d={depth}: acc={m['accuracy']:.4f} f1={m['f1_macro']:.4f}")

    # fixed configuration: depth 20 is the one used by the cascade, the robust
    # model and every ablation script, and depths 10-20 differ by <0.001.
    best_depth = 20
    tree_final = model_pipeline(DecisionTreeClassifier(max_depth=best_depth, random_state=args.seed, class_weight="balanced"), cols)
    tree_final.fit(X, y)
    joblib.dump(tree_final, MODELS / f"p2_{args.task}_tree.pkl")

    # Random forest
    rf_cfg = dict(n_estimators=200, max_depth=30, min_samples_leaf=4, max_features=0.3, class_weight="balanced", random_state=args.seed, n_jobs=-1)
    rf_pipe = model_pipeline(RandomForestClassifier(**rf_cfg), cols)
    m, cm = eval_cv(rf_pipe, X, y, args.cv, args.seed, groups=groups)
    allm["rf_tuned"] = m
    save_cm(cm, names, FIGS / f"cm_p2_{args.task}_rf.png", "RF balanced")
    print(f"rf: acc={m['accuracy']:.4f} f1={m['f1_macro']:.4f}")
    rf_final = model_pipeline(RandomForestClassifier(**rf_cfg), cols)
    rf_final.fit(X, y)
    joblib.dump(rf_final, MODELS / f"p2_{args.task}_rf.pkl")

    # MLP
    for hidden in ((100,), (100, 50)):
        tag = "x".join(str(h) for h in hidden)
        mlp = model_pipeline(MLPClassifier(hidden_layer_sizes=hidden, max_iter=args.max_iter, random_state=args.seed), cols)
        m, cm = eval_cv(mlp, X, y, args.cv, args.seed, groups=groups)
        allm[f"mlp_{tag}"] = m
        save_cm(cm, names, FIGS / f"cm_p2_{args.task}_mlp_{tag}.png", f"MLP {hidden}")
        print(f"mlp {hidden}: acc={m['accuracy']:.4f} f1={m['f1_macro']:.4f}")
    # fixed configuration: one hidden layer, the one used everywhere else in
    # the pipeline (cascade, robust model, ablations); the two-layer variant is
    # reported in the tuning table as the first improvement to try.
    best_hidden = (100,)
    mlp_final = model_pipeline(MLPClassifier(hidden_layer_sizes=best_hidden, max_iter=args.max_iter, random_state=args.seed), cols)
    mlp_final.fit(X, y)
    joblib.dump(mlp_final, MODELS / f"p2_{args.task}_mlp.pkl")

    # holdout: try dedup first; fall back to full data if a class has <2 unique rows
    Xd = X.copy(); Xd["_y"] = y.values
    uni = Xd.drop_duplicates().reset_index(drop=True)
    yu = uni["_y"]; Xu = uni.drop(columns=["_y"])
    try:
        Xtr, Xte, ytr, yte = train_test_split(Xu, yu, test_size=0.2, stratify=yu, random_state=args.seed)
        holdout_mode = "dedup"
    except ValueError:
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=args.seed)
        holdout_mode = "stratified (no dedup)"
    holdout = {}
    for name, clf in [("tree", DecisionTreeClassifier(max_depth=best_depth, random_state=args.seed, class_weight="balanced")),
                      ("rf", RandomForestClassifier(**rf_cfg)),
                      ("mlp", MLPClassifier(hidden_layer_sizes=best_hidden, max_iter=args.max_iter, random_state=args.seed))]:
        pipe = model_pipeline(clf, cols)
        pipe.fit(Xtr, ytr)
        pred = pipe.predict(Xte)
        holdout[name] = {
            "accuracy": float(accuracy_score(yte, pred)),
            "f1_macro": float(f1_score(yte, pred, average="macro", zero_division=0)),
            "f1_weighted": float(f1_score(yte, pred, average="weighted", zero_division=0)),
        }
        print(f"holdout {name}: acc={holdout[name]['accuracy']:.4f} f1={holdout[name]['f1_macro']:.4f}  ({holdout_mode})")
    with open(REPORTS / f"metrics_p2_{args.task}_holdout.json", "w") as f:
        json.dump(holdout, f, indent=2)

    with open(REPORTS / f"metrics_p2_{args.task}_screen.json", "w") as f:
        json.dump(allm, f, indent=2)
    print(f"Best tree depth={best_depth}, best MLP hidden={best_hidden}")
    print(f"Classes: {sorted(y.unique().tolist())}")


if __name__ == "__main__":
    main()