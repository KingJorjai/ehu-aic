"""K-fold sweep for the Phase II grouped cross-validation.

Phase I chose k = 5 with a sweep (k = 2, 3, 5, 10) and reported the elbow.
We repeat the same sweep on our grouped folds so the choice of k is
documented rather than inherited. For the multi-class task the score keeps
growing with k, but only because rare classes (udpflood, synflooddist) have a
single distinct signature and disappear from the test folds.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(HERE))
REPORTS = os.path.join(BASE, "reports")
FIGS = os.path.join(REPORTS, "figs")
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from preprocess2 import load_phase2, prepare_features, model_pipeline
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import f1_score

KS = (2, 3, 5, 10)


def sweep(task, label_col, csv, clf_factory):
    df = load_phase2(os.path.join(BASE, csv))
    X, y, cols = prepare_features(df, label_col)
    groups = pd.util.hash_pandas_object(X, index=False).values
    classes = sorted(y.unique())
    out = {"task": task, "ks": {}}
    for k in KS:
        skf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=0)
        folds, t0 = [], time.time()
        missing = 0
        P, T = [], []
        for tr, te in skf.split(X, y, groups):
            pipe = model_pipeline(clf_factory(), cols)
            pipe.fit(X.iloc[tr], y.iloc[tr])
            p = pipe.predict(X.iloc[te])
            t = y.iloc[te].to_numpy()
            folds.append(float(f1_score(t, p, average="macro", zero_division=0)))
            missing += sum(1 for c in classes if c not in set(t))
            P.append(p); T.append(t)
        P = np.concatenate(P); T = np.concatenate(T)
        pooled = float(f1_score(T, P, average="macro", zero_division=0))
        out["ks"][k] = {"pooled": pooled,
                        "fold_mean": float(np.mean(folds)),
                        "fold_sd": float(np.std(folds)),
                        "fold_min": float(np.min(folds)),
                        "fold_max": float(np.max(folds)),
                        "missing_cells": int(missing),
                        "seconds": round(time.time() - t0, 1)}
        print(f"{task} k={k:2d}: pooled={pooled:.3f} mean={np.mean(folds):.3f} "
              f"sd={np.std(folds):.3f} min={min(folds):.2f} max={max(folds):.2f} "
              f"missing={missing} ({time.time()-t0:.1f}s)")
    return out


def repeated(task, label_col, csv, clf_factory, k=5, n_reps=5):
    df = load_phase2(os.path.join(BASE, csv))
    X, y, cols = prepare_features(df, label_col)
    groups = pd.util.hash_pandas_object(X, index=False).values
    scores = []
    t0 = time.time()
    for seed in range(n_reps):
        skf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
        P, T = [], []
        for tr, te in skf.split(X, y, groups):
            pipe = model_pipeline(clf_factory(), cols)
            pipe.fit(X.iloc[tr], y.iloc[tr])
            P.append(pipe.predict(X.iloc[te])); T.append(y.iloc[te].to_numpy())
        P = np.concatenate(P); T = np.concatenate(T)
        scores.append(float(f1_score(T, P, average="macro", zero_division=0)))
    print(f"{task} repeated k=5: mean={np.mean(scores):.3f} sd={np.std(scores):.3f} "
          f"min={min(scores):.3f} max={max(scores):.3f} ({time.time()-t0:.1f}s)")
    return {"k": k, "n_reps": n_reps, "scores": scores,
            "mean": float(np.mean(scores)), "sd": float(np.std(scores))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["binary", "multi", "both"], default="both")
    args = ap.parse_args()

    out = {}
    if args.task in ("binary", "both"):
        out["binary"] = {
            "sweep": sweep("binary", "label_bin", "phase2_flows_bin.csv",
                          lambda: MLPClassifier(hidden_layer_sizes=(100,), max_iter=300,
                                                random_state=0)),
            "repeated": repeated("binary", "label_bin", "phase2_flows_bin.csv",
                                 lambda: MLPClassifier(hidden_layer_sizes=(100,), max_iter=300,
                                                       random_state=0)),
        }
    if args.task in ("multi", "both"):
        out["multi"] = {
            "sweep": sweep("multi", "label", "phase2_flows_multi.csv",
                          lambda: DecisionTreeClassifier(max_depth=20, class_weight="balanced",
                                                         random_state=0)),
            "repeated": repeated("multi", "label", "phase2_flows_multi.csv",
                                 lambda: DecisionTreeClassifier(max_depth=20, class_weight="balanced",
                                                                random_state=0)),
        }

    path = os.path.join(REPORTS, "metrics_p2_kfold.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print("wrote", path)

    # figure, matching Phase I's k_sweep.png
    if "binary" in out:
        ks = [int(k) for k in out["binary"]["sweep"]["ks"]]
        fig, ax = plt.subplots(figsize=(6.0, 3.4))
        ax.plot(ks, [out["binary"]["sweep"]["ks"][k]["pooled"] for k in ks],
                "o-", color="#1B3A5B", label="binary MLP")
        ax.plot(ks, [out["multi"]["sweep"]["ks"][k]["pooled"] for k in ks],
                "s--", color="#5B8DB8", label="multi tree")
        ax.set_xlabel("k (number of folds)"); ax.set_ylabel("pooled macro-F1")
        ax.set_xticks(ks); ax.grid(alpha=0.3); ax.legend(frameon=False)
        ax.set_title("Choosing k on grouped folds", fontsize=10)
        fig.tight_layout(); fig.savefig(os.path.join(FIGS, "p2_kfold.png"), dpi=160)
        plt.close(fig)
        print("wrote", os.path.join(FIGS, "p2_kfold.png"))


if __name__ == "__main__":
    main()
