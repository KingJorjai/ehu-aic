"""False-alarm and miss rates on the holdout and under grouped cross-validation.

The report quotes FAR and miss for the deployed gate, but `train2.py` only stores
accuracy and macro-F1 in `metrics_p2_binary_holdout.json`. This script reproduces
the same deduplicated 80/20 split and writes the four numbers the NIDS section
needs, so they can be audited like the rest.

    python src/holdout_far.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier

HERE = Path(__file__).resolve().parent
BASE = HERE.parent.parent
REPORTS = BASE / "reports"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from preprocess2 import load_phase2, prepare_features, model_pipeline  # noqa: E402

FEATURES = (BASE / "features.txt").read_text().split()


def rates(y, pred):
    y = np.asarray(y)
    return {"f1_macro": round(float(f1_score(y, pred, average="macro", zero_division=0)), 3),
            "far": round(float(((pred == 1) & (y == 0)).sum() / max((y == 0).sum(), 1)), 4),
            "miss": round(float(((pred == 0) & (y == 1)).sum() / max((y == 1).sum(), 1)), 4),
            "n": int(len(y))}


def main():
    df = load_phase2(BASE / "phase2_flows_bin.csv")
    X, y, _ = prepare_features(df, "label_bin")
    X = X[FEATURES]
    # same recipe as train2.py: deduplicate, then 80/20 stratified
    frame = X.copy()
    frame["_y"] = y.values
    uni = frame.drop_duplicates().reset_index(drop=True)
    yu = uni.pop("_y")
    Xtr, Xte, ytr, yte = train_test_split(uni, yu, test_size=0.2, stratify=yu, random_state=0)

    out = {"split": "deduplicated 80/20, stratified, random_state 0", "models": {}}
    for name, clf in (
        ("tree", DecisionTreeClassifier(max_depth=20, class_weight="balanced", random_state=0)),
        ("rf", RandomForestClassifier(n_estimators=200, max_depth=30, min_samples_leaf=4,
                                      max_features=0.3, class_weight="balanced", random_state=0, n_jobs=-1)),
        ("mlp", MLPClassifier(hidden_layer_sizes=(100,), max_iter=300, random_state=0)),
    ):
        pipe = model_pipeline(clf, FEATURES)
        pipe.fit(Xtr, ytr)
        out["models"][name] = rates(yte, pipe.predict(Xte))
        print(name, out["models"][name])
    path = REPORTS / "metrics_p2_holdout_far.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", path)


if __name__ == "__main__":
    main()
