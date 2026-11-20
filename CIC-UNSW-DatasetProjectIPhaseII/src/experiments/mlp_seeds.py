"""Is the MLP's collapse on real background a property of the model or of one seed?

The report says the one-layer MLP flags half of the office traffic. That figure
comes from the single model we ship (seed 0). This script repeats the same recipe
over five initialisations, for one and two hidden layers, and scores each model on
office-quiet and office-day. The tree is deterministic and has no spread.

    python src/mlp_seeds.py
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPClassifier

HERE = Path(__file__).resolve().parent
BASE = HERE.parent.parent
REPORTS = BASE / "reports"
MODELS = BASE / "models"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from preprocess2 import load_phase2, prepare_features, model_pipeline, select_model_features  # noqa: E402
from benign_augment import load_real, QUIET, DAY  # noqa: E402

FEATURES = (BASE / "features.txt").read_text().split()
SEEDS = range(5)


def main():
    df = load_phase2(BASE / "phase2_flows_bin.csv")
    X, y, _ = prepare_features(df, "label_bin")
    X = X[FEATURES]
    yb = y.to_numpy().astype(int)

    quiet = load_real(QUIET, only_benign=True)
    day = load_real(DAY, only_benign=False)
    Xq, _, _ = prepare_features(quiet.copy(), "label_bin")
    Xd, _, _ = prepare_features(day.copy(), "label_bin")
    yd = day["label_bin"].to_numpy()

    def scores(model):
        pq = model.predict(select_model_features(model, Xq))
        pd_ = model.predict(select_model_features(model, Xd))
        return {
            "quiet_far": round(float((pq == 1).mean()), 3),
            "day_far": round(float(((pd_ == 1) & (yd == 0)).sum() / max((yd == 0).sum(), 1)), 3),
            "day_recall": round(float(((pd_ == 1) & (yd == 1)).sum() / max((yd == 1).sum(), 1)), 3),
        }

    out = {"protocol": "same recipe as the delivered models, five initialisations",
           "tree": scores(joblib.load(MODELS / "p2_binary_tree.pkl")), "variants": {}}
    for layers in ((100,), (100, 50)):
        name = "mlp_1layer" if len(layers) == 1 else "mlp_2layer"
        rows = []
        for seed in SEEDS:
            model = model_pipeline(MLPClassifier(hidden_layer_sizes=layers, max_iter=300,
                                                 random_state=seed), FEATURES)
            model.fit(X, yb)
            rows.append({"seed": seed, **scores(model)})
        out["variants"][name] = {
            "rows": rows,
            "quiet_far": [r["quiet_far"] for r in rows],
            "day_far": [r["day_far"] for r in rows],
            "day_recall": [r["day_recall"] for r in rows],
            "quiet_far_min": min(r["quiet_far"] for r in rows),
            "quiet_far_max": max(r["quiet_far"] for r in rows),
        }
        print(name, out["variants"][name]["quiet_far"], out["variants"][name]["day_far"])
    # the augmented variant: synthetic + real benign in training
    Xa = pd.concat([X, Xq[FEATURES]], ignore_index=True)
    ya = np.r_[yb, np.zeros(len(Xq), dtype=int)]
    aug = []
    for seed in (0, 1, 2):
        model = model_pipeline(MLPClassifier(hidden_layer_sizes=(100,), max_iter=300,
                                             random_state=seed), FEATURES)
        model.fit(Xa, ya)
        pq = model.predict(select_model_features(model, Xq))
        pd_ = model.predict(select_model_features(model, Xd))
        aug.append({"seed": seed,
                    "quiet_far": round(float((pq == 1).mean()), 3),
                    "day_far": round(float(((pd_ == 1) & (yd == 0)).sum() / max((yd == 0).sum(), 1)), 3),
                    "day_recall": round(float(((pd_ == 1) & (yd == 1)).sum() / max((yd == 1).sum(), 1)), 3)})
    out["variants"]["mlp_augmented"] = {
        "rows": aug,
        "quiet_far_max": max(r["quiet_far"] for r in aug),
        "day_far_max": max(r["day_far"] for r in aug),
        "day_recall_min": min(r["day_recall"] for r in aug),
    }
    print("tree", out["tree"])
    print("augmented", [r["quiet_far"] for r in aug], [r["day_recall"] for r in aug])
    path = REPORTS / "metrics_p2_mlp_seeds.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", path)


if __name__ == "__main__":
    main()
