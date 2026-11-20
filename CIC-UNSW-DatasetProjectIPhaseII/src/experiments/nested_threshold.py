"""Nested grouped CV for the binary threshold (no test leakage)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier

HERE = Path(__file__).resolve().parent
BASE = HERE.parent.parent
REPORTS = BASE / "reports"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from preprocess2 import load_phase2, prepare_features, model_pipeline  # noqa: E402


def metrics(y, p):
    return {
        "f1_macro": round(float(f1_score(y, p, average="macro")), 3),
        "far": round(float(((p == 1) & (y == 0)).sum() / max((y == 0).sum(), 1)), 3),
        "miss": round(float(((p == 0) & (y == 1)).sum() / max((y == 1).sum(), 1)), 3),
    }


def threshold_for_far(y, score, target=0.05):
    benign = np.sort(score[y == 0])[::-1]
    k = max(1, int(round(target * len(benign))))
    return float(benign[k - 1])


def main():
    df = load_phase2(BASE / "phase2_flows_multi.csv")
    X, y_m, _ = prepare_features(df, "label")
    y = (y_m != "benign").astype(int)
    groups = pd.util.hash_pandas_object(X, index=False).values
    cols = list(X.columns)
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
    preds = {"0.5": [], "nested_far5": []}
    truth = []
    thresholds = []
    for tr, te in outer.split(X, y, groups):
        Xtr, Xte = X.iloc[tr], X.iloc[te]
        ytr, yte = y[tr], y[te]
        gtr = groups[tr]
        inner = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=1)
        inner_scores, inner_y = [], []
        for itr, ite in inner.split(Xtr, ytr, gtr):
            p = model_pipeline(MLPClassifier(hidden_layer_sizes=(100,), max_iter=300,
                                             random_state=0), cols)
            p.fit(Xtr.iloc[itr], ytr.iloc[itr])
            inner_scores.append(p.predict_proba(Xtr.iloc[ite])[:, 1])
            inner_y.append(ytr.iloc[ite])
        thr = threshold_for_far(np.concatenate(inner_y),
                                np.concatenate(inner_scores), 0.05)
        thresholds.append(thr)
        p = model_pipeline(MLPClassifier(hidden_layer_sizes=(100,), max_iter=300,
                                         random_state=0), cols)
        p.fit(Xtr, ytr)
        s = p.predict_proba(Xte)[:, 1]
        truth.append(yte)
        preds["0.5"].append((s >= 0.5).astype(int))
        preds["nested_far5"].append((s >= thr).astype(int))
    Y = np.concatenate(truth)
    out = {"thresholds": [round(t, 4) for t in thresholds],
           "results": {k: metrics(Y, np.concatenate(v)) for k, v in preds.items()}}
    path = REPORTS / "metrics_p2_nested_threshold.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))
    print("wrote", path)


if __name__ == "__main__":
    main()
