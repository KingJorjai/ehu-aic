"""False-alarm rate on real office background (office-quiet), not on another group.

The cross-group FAR cannot be used to choose a variant without contaminating the
20% of the grade that measures transfer, so this benchmark uses the lab's own
reference capture: 935 real benign flows with longer connections than the
generator's single-packet background. It is the selection metric for the binary
improvements.
"""
import json
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BASE = HERE.parent.parent
REPORTS = BASE / "reports"
MODELS = BASE / "models"
BOCATA = Path(os.path.dirname(os.path.dirname(BASE))) / "bocata-de-jamon"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from preprocess2 import prepare_features, select_model_features  # noqa: E402
from predict2 import add_derived_features  # noqa: E402

QUIET = BOCATA / "session_3/reference/office-quiet.features.csv"


def load_quiet():
    df = pd.read_csv(QUIET)
    df["label_bin"] = 0
    df["label"] = "benign"
    return df


def far_of(model_path, df):
    model = joblib.load(model_path)
    X, _, _ = prepare_features(df, "label_bin")
    X = add_derived_features(X, model)
    X = select_model_features(model, X)
    pred = model.predict(X)
    if hasattr(model, "predict_proba"):
        classes = list(model.classes_)
        score = model.predict_proba(X)[:, classes.index(1)] if 1 in classes else np.zeros(len(X))
    else:
        score = pred.astype(float)
    return {
        "far": float(np.mean(pred == 1)),
        "far_at_0.5": float(np.mean(score >= 0.5)),
        "n_flows": int(len(X)),
        "mean_score": float(np.mean(score)),
        "median_score": float(np.median(score)),
    }


def main():
    df = load_quiet()
    out = {"reference": str(QUIET), "n_flows": int(len(df))}
    for name, path in (("mlp", MODELS / "p2_binary_mlp.pkl"),
                       ("tree", MODELS / "p2_binary_tree.pkl"),
                       ("rf", MODELS / "p2_binary_rf.pkl")):
        if path.exists():
            out[name] = far_of(path, df)
            print(f"{name}: FAR={out[name]['far']:.3f} n={out[name]['n_flows']}")
    path = REPORTS / "metrics_p2_background_bench.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print("wrote", path)


if __name__ == "__main__":
    main()
