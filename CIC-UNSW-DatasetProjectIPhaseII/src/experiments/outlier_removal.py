"""Does removing training-set outliers (flagged by the unsupervised detector) help?

The Phase I feedback suggested using unsupervised learning to drop outliers
from the training set. We already use the autoencoder as a *detector*; here it
is used as a *data-cleaning* step: train on benign flows only, score the benign
training rows, drop the worst 5 % (and 10 %) by reconstruction error, and
retrain the tree on what is left. Attack rows are never removed.

The threshold is computed inside each training fold, so the test fold is never
touched. The autoencoder is the one saved by `ae_alarm.py` (overcomplete, 64
latent, 99th percentile threshold); its weights and scaler are reused, not
retrained.

    python src/outlier_removal.py
"""
import json
import os
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.tree import DecisionTreeClassifier

HERE = Path(__file__).resolve().parent
BASE = HERE.parent.parent
REPORTS = BASE / "reports"
MODELS = BASE / "models"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from preprocess2 import load_phase2, prepare_features, model_pipeline  # noqa: E402

BASE_FEATURES = (BASE / "features.txt").read_text().split()
SEEDS = (0, 1, 2, 3, 4)


def ae_error(model, sc, X):
    Z = sc.transform(X.to_numpy(dtype=np.float32)).astype(np.float32)
    with torch.no_grad():
        r = model(torch.from_numpy(Z))
    return ((r - torch.from_numpy(Z)) ** 2).mean(1).numpy()


def main():
    df = load_phase2(BASE / "phase2_flows_bin.csv")
    X, y, _ = prepare_features(df, "label_bin")
    X = X[BASE_FEATURES]
    y = y.to_numpy().astype(int)
    sig = pd.util.hash_pandas_object(X, index=False).values

    ae = joblib.load(MODELS / "p2_ae_over.pkl")
    model = __import__("autoencoder", fromlist=["AE"]).AE(len(ae["features"]), ae["latent"])
    model.load_state_dict(torch.load(MODELS / "p2_ae_over.pt", map_location="cpu"))
    model.eval()
    sc = ae["scaler"]
    # the AE was trained on the same 11 features, in the same order
    assert list(X.columns) == list(ae["features"]), (list(X.columns), ae["features"])

    out = {"protocol": "grouped 5-fold, 5 seeds, benign rows only", "variants": {}}
    t0 = time.time()
    for drop in (0.05, 0.10):
        base, cleaned = [], []
        for seed in SEEDS:
            for tr, te in StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed).split(X, y, sig):
                Xtr, ytr = X.iloc[tr], y[tr]
                # baseline
                tree = DecisionTreeClassifier(max_depth=20, class_weight="balanced", random_state=seed)
                tree.fit(Xtr, ytr)
                pb = tree.predict(X.iloc[te])
                base.append((pb, y[te].copy()))
                # clean: drop the worst `drop` fraction of benign training rows
                benign = (ytr == 0)
                err = ae_error(model, sc, Xtr[benign])
                cutoff = np.quantile(err, 1 - drop)
                keep = benign.copy()
                keep[benign] = err <= cutoff
                keep |= (ytr == 1)
                tree2 = DecisionTreeClassifier(max_depth=20, class_weight="balanced", random_state=seed)
                tree2.fit(Xtr[keep], ytr[keep])
                pc = tree2.predict(X.iloc[te])
                cleaned.append((pc, y[te].copy()))
        def pooled(rows):
            P = np.concatenate([r[0] for r in rows])
            Y = np.concatenate([r[1] for r in rows])
            return {"f1": round(float(f1_score(Y, P, average="macro", zero_division=0)), 3),
                    "far": round(float(((P == 1) & (Y == 0)).sum() / max((Y == 0).sum(), 1)), 3),
                    "recall": round(float(((P == 1) & (Y == 1)).sum() / max((Y == 1).sum(), 1)), 3)}
        b = pooled(base); c = pooled(cleaned)
        out["variants"][f"drop_{int(drop*100)}pct"] = {
            "baseline": b, "cleaned": c,
            "rows_dropped_per_fold": int(drop * (y == 0).sum() / 5),
        }
        print(f"drop {int(drop*100):2d}%: baseline F1={b['f1']:.3f} FAR={b['far']:.3f} rec={b['recall']:.3f}  "
              f"| cleaned F1={c['f1']:.3f} FAR={c['far']:.3f} rec={c['recall']:.3f}")
    with open(REPORTS / "metrics_p2_outlier_removal.json", "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", REPORTS / "metrics_p2_outlier_removal.json")
    print(f"elapsed {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
