"""Ablation: merge synflood and synflooddist, which share signatures."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

HERE = Path(__file__).resolve().parent
BASE = HERE.parent.parent
REPORTS = BASE / "reports"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from preprocess2 import load_phase2, prepare_features, model_pipeline  # noqa: E402
from train2 import eval_cv  # noqa: E402

FINAL = (BASE / "features_final.txt").read_text().split()


def main():
    df = load_phase2(BASE / "phase2_flows_multi.csv")
    X, y, cols = prepare_features(df, "label")
    y2 = y.replace({"synflooddist": "synflood"})
    groups = pd.util.hash_pandas_object(X, index=False).values
    out = {"classes": sorted(y2.unique()), "n_classes": int(y2.nunique())}
    for label, features in (("11f", cols), ("8f", FINAL)):
        pipe = model_pipeline(DecisionTreeClassifier(
            max_depth=20, class_weight="balanced", random_state=0), features)
        metrics, _ = eval_cv(pipe, X[features], y2, 5, 0, groups=groups)
        out[label] = {"f1_macro": round(float(metrics["f1_macro"]), 3),
                      "accuracy": round(float(metrics["accuracy"]), 3)}
        print(label, out[label])
    path = REPORTS / "metrics_p2_merge_classes.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print("wrote", path)


if __name__ == "__main__":
    main()
