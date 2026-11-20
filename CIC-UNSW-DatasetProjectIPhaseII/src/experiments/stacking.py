"""Stacking meta-model: is a second level better than the best single model?

The Phase I feedback asked whether meta-models exist. We already tested a
cascade (0.403) and soft voting (0.432), both below the single tree, but neither
is stacking: a meta-learner trained on the out-of-fold probabilities of the
base models. This script measures it on the same grouped protocol as the rest of
the report, so the number is comparable. The meta-learner never sees the fold it
scores: it is trained on the out-of-fold predictions of the other four folds.

    python src/stacking.py
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier

HERE = Path(__file__).resolve().parent
BASE = HERE.parent.parent
REPORTS = BASE / "reports"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from preprocess2 import load_phase2, prepare_features, model_pipeline  # noqa: E402

BASE_FEATURES = (BASE / "features.txt").read_text().split()
SEEDS = (0, 1, 2, 3, 4)


def make_base():
    return [
        model_pipeline(DecisionTreeClassifier(max_depth=20, class_weight="balanced", random_state=0), BASE_FEATURES),
        model_pipeline(MLPClassifier(hidden_layer_sizes=(100,), max_iter=300, random_state=0), BASE_FEATURES),
        model_pipeline(RandomForestClassifier(n_estimators=200, max_depth=30, min_samples_leaf=4,
                                            max_features=0.3, class_weight="balanced",
                                            random_state=0, n_jobs=-1), BASE_FEATURES),
    ]


def main():
    df = load_phase2(BASE / "phase2_flows_bin.csv")
    X, y, _ = prepare_features(df, "label_bin")
    X = X[BASE_FEATURES]
    sig = pd.util.hash_pandas_object(X, index=False).values
    y_arr = y.to_numpy().astype(int)

    scores, per_seed = [], []
    t0 = time.time()
    for seed in SEEDS:
        splits = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed).split(X, y, sig))
        oof = np.empty((len(X), 3), dtype=float)
        fold_ids = np.empty(len(X), dtype=int)
        for k, (tr, te) in enumerate(splits):
            for j, base in enumerate(make_base()):
                base.fit(X.iloc[tr], y.iloc[tr])
                oof[te, j] = base.predict_proba(X.iloc[te])[:, 1]
            fold_ids[te] = k
        # score each fold with a meta-learner trained on the other four
        P = np.empty(len(X), dtype=int)
        for k, (tr, te) in enumerate(splits):
            meta = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed)
            mask = fold_ids != k
            meta.fit(oof[mask], y_arr[mask])
            P[te] = meta.predict(oof[te])
        scores.append(float(f1_score(y, P, average="macro", zero_division=0)))
        per_seed.append(scores[-1])
        print(f"seed {seed}: stacking {scores[-1]:.3f}  ({time.time()-t0:.0f}s)")
    out = {
        "protocol": "grouped 5-fold by 11-feature signature, 5 seeds, meta on out-of-fold probs",
        "base_models": ["tree depth 20", "MLP 100", "RF 200"],
        "meta_learner": "LogisticRegression",
        "f1_macro_mean": float(np.mean(scores)),
        "f1_macro_sd": float(np.std(scores)),
        "f1_per_seed": [round(v, 4) for v in scores],
        "reference_tree_11": 0.456,
        "reference_tree_15": 0.497,
        "reference_mlp": 0.491,
        "reference_soft_voting": 0.432,
        "reference_cascade": 0.403,
    }
    with open(REPORTS / "metrics_p2_stacking.json", "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: out[k] for k in ("f1_macro_mean", "f1_macro_sd", "f1_per_seed")}, indent=1))
    print("wrote", REPORTS / "metrics_p2_stacking.json")


if __name__ == "__main__":
    main()
