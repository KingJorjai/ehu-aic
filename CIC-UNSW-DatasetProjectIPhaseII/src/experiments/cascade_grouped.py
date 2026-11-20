"""Cascade under the honest grouped protocol.

cascade.py evaluates the cascade on a random 70/15/15 split, which lets
near-duplicate flows appear in both sides. Here we repeat the same cascade on
grouped 5-fold CV (StratifiedGroupKFold on the row hash) so the number can be
compared with the single multi-class tree.

Variants, all in the same folds:
  MLP gate  -> all classes
  MLP gate  -> attacks only
  tree gate -> attacks only
  AE gate   -> attacks only
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import f1_score, accuracy_score

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from preprocess2 import load_phase2, prepare_features, model_pipeline
from autoencoder import AE
from cascade import fit_ae, ae_error

REPORTS = os.path.join(BASE, "reports")


def main():
    ap_epochs = 100
    df = load_phase2(os.path.join(BASE, "phase2_flows_multi.csv"))
    y_m = df["label"].to_numpy()
    y_b = (y_m != "benign").astype(int)
    X, _, cols = prepare_features(df, "label")
    groups = pd.util.hash_pandas_object(X, index=False).values
    Xn = X.to_numpy(dtype=np.float32)

    skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
    preds = {k: [] for k in ("mlp_all", "mlp_attacks", "tree_attacks", "ae_attacks")}
    truth, gates = [], {"mlp": [], "tree": [], "ae": []}
    t0 = time.time()

    for tr, te in skf.split(X, y_b, groups):
        Xtr, Xte = X.iloc[tr], X.iloc[te]
        ytr_b, yte_b = y_b[tr], y_b[te]
        ytr_m, yte_m = y_m[tr], y_m[te]
        truth.append(yte_m)

        mlp = model_pipeline(MLPClassifier(hidden_layer_sizes=(100,), max_iter=300,
                                           random_state=0), cols).fit(Xtr, ytr_b)
        pb = mlp.predict(Xte)
        gates["mlp"].append(f1_score(yte_b, pb, average="macro"))
        preds["mlp_all"].append(model_pipeline(
            DecisionTreeClassifier(max_depth=20, class_weight="balanced", random_state=0),
            cols).fit(Xtr, ytr_m).predict(Xte))
        atk = tr[ytr_b == 1]
        st2 = model_pipeline(DecisionTreeClassifier(max_depth=20, class_weight="balanced",
                                                    random_state=0), cols).fit(X.iloc[atk], y_m[atk])
        p_att = st2.predict(Xte)
        preds["mlp_attacks"].append(np.where(pb == 1, p_att, "benign"))

        tree = model_pipeline(DecisionTreeClassifier(max_depth=20, class_weight="balanced",
                                                     random_state=0), cols).fit(Xtr, ytr_b)
        tb = tree.predict(Xte)
        gates["tree"].append(f1_score(yte_b, tb, average="macro"))
        preds["tree_attacks"].append(np.where(tb == 1, p_att, "benign"))

        # autoencoder on the benign training flows of this fold
        benign = Xtr[ytr_b == 0].to_numpy(dtype=np.float32)
        mu, sd = benign.mean(0), benign.std(0) + 1e-9
        ae = fit_ae((benign - mu) / sd, epochs=ap_epochs)
        thr = float(np.percentile(ae_error(ae, (benign - mu) / sd), 95))
        pa = (ae_error(ae, (Xte.to_numpy(dtype=np.float32) - mu) / sd) > thr).astype(int)
        gates["ae"].append(f1_score(yte_b, pa, average="macro"))
        preds["ae_attacks"].append(np.where(pa == 1, p_att, "benign"))

    T = np.concatenate(truth)
    out = {"protocol": "grouped 5-fold (StratifiedGroupKFold on the row hash)",
           "n_folds": 5, "seconds": round(time.time() - t0, 1), "variants": {}}
    for k, P in preds.items():
        P = np.concatenate(P)
        out["variants"][k] = {
            "f1_macro": round(float(f1_score(T, P, average="macro", zero_division=0)), 3),
            "accuracy": round(float(accuracy_score(T, P)), 3),
            "false_negatives": int(((P == "benign") & (T != "benign")).sum()),
            "false_positives": int(((P != "benign") & (T == "benign")).sum()),
        }
    out["gate_f1"] = {k: round(float(np.mean(v)), 3) for k, v in gates.items()}

    path = os.path.join(REPORTS, "metrics_p2_cascade_grouped.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    for k, v in out["variants"].items():
        print(f"{k:14s} F1={v['f1_macro']:.3f} FN={v['false_negatives']} FP={v['false_positives']}")
    print("gate F1:", out["gate_f1"])
    print("wrote", path)


if __name__ == "__main__":
    main()
