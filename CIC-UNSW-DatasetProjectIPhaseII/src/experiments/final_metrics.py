"""Extra metrics for the final 8-feature models (random split and shift)."""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

HERE = Path(__file__).resolve().parent
BASE = HERE.parent.parent
REPORTS = BASE / "reports"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from preprocess2 import load_phase2, prepare_features, model_pipeline  # noqa: E402

FINAL = (BASE / "features_final.txt").read_text().split()


def metrics(y, p):
    yb = (y != "benign").astype(int).to_numpy() if hasattr(y, "to_numpy") else (y != "benign").astype(int)
    if np.issubdtype(np.asarray(p).dtype, np.integer):
        pb = np.asarray(p).astype(int)
    else:
        pb = (p != "benign").astype(int)
    return {
        "f1_macro": float(f1_score(yb, pb, average="macro")),
        "far": float(((pb == 1) & (yb == 0)).sum() / max((yb == 0).sum(), 1)),
        "miss": float(((pb == 0) & (yb == 1)).sum() / max((yb == 1).sum(), 1)),
    }


def main():
    df = load_phase2(BASE / "phase2_flows_multi.csv")
    X, y, _ = prepare_features(df, "label")
    X = X[FINAL]
    yb = (y != "benign").astype(int)
    out = {"features": FINAL}

    # random 70/15/15, same protocol as the report's optimistic split
    idx = np.arange(len(X))
    tr, tmp = train_test_split(idx, test_size=0.30, stratify=yb, random_state=0)
    val, te = train_test_split(tmp, test_size=0.50, stratify=yb[tmp], random_state=0)
    mlp = model_pipeline(MLPClassifier(hidden_layer_sizes=(100,), max_iter=300,
                                       random_state=0), FINAL)
    mlp.fit(X.iloc[tr], yb[tr])
    pred = mlp.predict(X.iloc[te])
    out["random_70_15_15"] = {
        "f1_macro": float(f1_score(yb[te], pred, average="macro")),
        "far": float(((pred == 1) & (yb[te] == 0)).sum() / max((yb[te] == 0).sum(), 1)),
        "miss": float(((pred == 0) & (yb[te] == 1)).sum() / max((yb[te] == 1).sum(), 1)),
    }

    # robust training set, same split as train_robust.py
    tr2, tmp2 = train_test_split(idx, test_size=0.30, stratify=yb, random_state=0)
    extra_files = sorted(glob.glob("/tmp/opencode/robust/*.flows_features.csv"))
    extra = pd.concat([pd.read_csv(f) for f in extra_files], ignore_index=True)
    extra["label"] = extra["label"].fillna("benign")
    robust = pd.concat([df.iloc[tr2].reset_index(drop=True), extra], ignore_index=True)
    Xr, yr, _ = prepare_features(robust, "label")
    Xr = Xr[FINAL].copy()
    Xr["iat_cv"] = Xr["std_iat"] / (Xr["mean_iat"].abs() + 1e-6)
    yrb = (yr != "benign").astype(int)
    mlp_r = model_pipeline(MLPClassifier(hidden_layer_sizes=(100,), max_iter=300,
                                         random_state=0), list(Xr.columns))
    mlp_r.fit(Xr, yrb)

    # baseline final features without iat_cv
    Xb, ybtr, _ = prepare_features(df.iloc[tr2].reset_index(drop=True), "label")
    Xb = Xb[FINAL].copy()
    mlp_b = model_pipeline(MLPClassifier(hidden_layer_sizes=(100,), max_iter=300,
                                         random_state=0), list(Xb.columns))
    mlp_b.fit(Xb, (ybtr != "benign").astype(int))

    for kind in ("shift", "stress"):
        frames = []
        for f in sorted(glob.glob(f"/tmp/opencode/shift/{kind}_*.flows_features.csv")):
            d = pd.read_csv(f); d["label"] = d["label"].fillna("benign")
            frames.append(d)
        Y = pd.concat([d["label"] for d in frames], ignore_index=True)
        Xs = pd.concat([prepare_features(d, "label")[0][FINAL] for d in frames],
                       ignore_index=True)
        # baseline
        out.setdefault(kind, {})["baseline"] = metrics(Y, mlp_b.predict(Xs))
        # robust
        Xr2 = Xs.copy()
        Xr2["iat_cv"] = Xr2["std_iat"] / (Xr2["mean_iat"].abs() + 1e-6)
        out[kind]["robust"] = metrics(Y, mlp_r.predict(Xr2))

    path = REPORTS / "metrics_p2_final_8f_extra.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))
    print("wrote", path)


if __name__ == "__main__":
    main()
