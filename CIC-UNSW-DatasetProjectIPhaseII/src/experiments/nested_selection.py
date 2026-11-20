"""Nested grouped CV for the Phase I prior: choose k inside each outer fold."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.tree import DecisionTreeClassifier

HERE = Path(__file__).resolve().parent
BASE = HERE.parent.parent
REPORTS = BASE / "reports"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from preprocess2 import load_phase2, prepare_features, model_pipeline  # noqa: E402
from train2 import eval_cv  # noqa: E402

FS = json.load(open(REPORTS / "metrics_p2_feature_selection.json"))
ORDER = FS["phase1_order"]


def main():
    df = load_phase2(BASE / "phase2_flows_multi.csv")
    X, y, _ = prepare_features(df, "label")
    groups = pd.util.hash_pandas_object(X, index=False).values
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
    P, T, chosen = [], [], []
    for tr, te in outer.split(X, y, groups):
        Xtr, ytr = X.iloc[tr], y.iloc[tr]
        gtr = groups[tr]
        inner = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=1)
        scores = {}
        for k in range(1, 11):
            feats = ["proto"] + ORDER[:k]
            vals = []
            for itr, ite in inner.split(Xtr[feats], ytr, gtr):
                p = model_pipeline(DecisionTreeClassifier(
                    max_depth=20, class_weight="balanced", random_state=0), feats)
                p.fit(Xtr.iloc[itr][feats], ytr.iloc[itr])
                vals.append(f1_score(ytr.iloc[ite], p.predict(Xtr.iloc[ite][feats]),
                                     average="macro", zero_division=0))
            scores[k] = float(np.mean(vals))
        kbest = max(scores, key=scores.get)
        chosen.append(kbest)
        feats = ["proto"] + ORDER[:kbest]
        p = model_pipeline(DecisionTreeClassifier(
            max_depth=20, class_weight="balanced", random_state=0), feats)
        p.fit(Xtr[feats], ytr)
        P.append(p.predict(X.iloc[te][feats])); T.append(y.iloc[te].to_numpy())
    Y = np.concatenate(T); Pr = np.concatenate(P)
    out = {
        "outer_folds": 5,
        "inner_folds": 3,
        "chosen_k": chosen,
        "f1_macro": round(float(f1_score(Y, Pr, average="macro")), 3),
        "accuracy": round(float((Y == Pr).mean()), 3),
    }
    path = REPORTS / "metrics_p2_nested_selection.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))
    print("wrote", path)


if __name__ == "__main__":
    main()
