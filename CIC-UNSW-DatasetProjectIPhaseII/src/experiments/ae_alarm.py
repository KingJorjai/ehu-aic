"""Autoencoder as an unsupervised alarm, and how it combines with the supervised gate.

`autoencoder.py` reports the anomaly detector on our own test split. The question
left open in the report is whether it can be a second opinion in deployment, and
for that it has to survive real background: an AE trained only on our benign
flows may flag an office network wholesale, exactly like the MLP did.

This script (a) retrains the overcomplete AE with the same recipe, (b) saves the
weights, the scaler and the threshold so the model is actually deliverable, and
(c) scores the AE, the delivered tree and their four combinations on:

  * our held-out split (mixed synthetic traffic),
  * office-quiet (935 benign flows, never seen),
  * office-day (824 benign + real attacks).

The AE threshold is the 99th percentile of the benign validation error and is
fixed before looking at any real capture.

    python src/ae_alarm.py
"""
import json
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
BASE = HERE.parent.parent
REPORTS = BASE / "reports"
MODELS = BASE / "models"
BOCATA = Path(os.path.dirname(os.path.dirname(BASE))) / "bocata-de-jamon"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from preprocess2 import load_phase2, prepare_features  # noqa: E402
from autoencoder import AE, main as _unused  # noqa: E402,F401  (same architecture)
from benign_augment import load_real, QUIET, DAY  # noqa: E402


def train_ae(X, y_bin, seed=0, epochs=150, lr=1e-3):
    idx = np.arange(len(X))
    tr, tmp = train_test_split(idx, test_size=0.30, stratify=y_bin, random_state=seed)
    val, te = train_test_split(tmp, test_size=0.50, stratify=y_bin[tmp], random_state=seed)
    sc = StandardScaler().fit(X[tr][y_bin[tr] == 0])
    Xtr = sc.transform(X[tr][y_bin[tr] == 0]).astype(np.float32)
    Xval = sc.transform(X[val]).astype(np.float32)
    Xte = sc.transform(X[te]).astype(np.float32)

    torch.manual_seed(seed)
    model = AE(X.shape[1], 64)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss = torch.nn.MSELoss()
    xb = torch.from_numpy(Xtr)
    for _ in range(epochs):
        perm = torch.randperm(len(xb))
        for i in range(0, len(xb), 64):
            batch = xb[perm[i:i + 64]]
            opt.zero_grad()
            loss(model(batch), batch).backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        ev = ((model(torch.from_numpy(Xval)) - torch.from_numpy(Xval)) ** 2).mean(1).numpy()
    thr = float(np.percentile(ev[y_bin[val] == 0], 99))
    return model, sc, thr, (tr, val, te)


def err(model, sc, X):
    Z = sc.transform(X.to_numpy(dtype=np.float32)).astype(np.float32)
    with torch.no_grad():
        r = model(torch.from_numpy(Z))
    return ((r - torch.from_numpy(Z)) ** 2).mean(1).numpy()


def scores(y, pred):
    y = np.asarray(y); pred = np.asarray(pred)
    return {"n": int(len(y)), "far": float(((pred == 1) & (y == 0)).sum() / max((y == 0).sum(), 1)),
            "recall": float(((pred == 1) & (y == 1)).sum() / max((y == 1).sum(), 1))}


def main():
    df = load_phase2(BASE / "phase2_flows_multi.csv")
    y_multi = df["label"].to_numpy()
    y_bin = (y_multi != "benign").astype(int)
    X, _, cols = prepare_features(df, "label")
    Xn = X.to_numpy(dtype=np.float32)

    model, sc, thr, (tr, val, te) = train_ae(Xn, y_bin)
    torch.save(model.state_dict(), MODELS / "p2_ae_over.pt")
    joblib.dump({"scaler": sc, "threshold": thr, "features": cols, "latent": 64},
                MODELS / "p2_ae_over.pkl")

    gate = joblib.load(MODELS / "p2_binary_tree.pkl")

    def gate_prob(frame):
        Xg, _, _ = prepare_features(frame.copy(), "label_bin")
        from preprocess2 import select_model_features
        Xg = select_model_features(gate, Xg)
        return (gate.predict_proba(Xg)[:, list(gate.classes_).index(1)] >= 0.5).astype(int)

    sets = {}
    test = df.iloc[te].reset_index(drop=True)
    test["label_bin"] = y_bin[te]
    sets["own test"] = (y_bin[te], test)
    for name, path, only in (("office-quiet", QUIET, True), ("office-day", DAY, False)):
        real = load_real(path, only_benign=only)
        sets[name] = (real["label_bin"].to_numpy(), real)

    out = {"threshold": round(thr, 6), "latent": 64, "epochs": 150,
           "features": cols, "models": ["p2_ae_over.pt", "p2_ae_over.pkl"], "sets": {}}
    for name, (y, frame) in sets.items():
        Xr, _, _ = prepare_features(frame.copy(), "label_bin")
        e = err(model, sc, Xr[cols])
        ae = (e > thr).astype(int)
        g = gate_prob(frame)
        out["sets"][name] = {
            "n": int(len(y)), "attacks": int(y.sum()),
            "ae_alone": scores(y, ae),
            "gate_alone": scores(y, g),
            "gate_or_ae": scores(y, np.maximum(g, ae)),
            "gate_and_ae": scores(y, np.minimum(g, ae)),
        }
        s = out["sets"][name]
        print(f"{name:14s} n={s['n']:6d} ae FAR={s['ae_alone']['far']:.3f} "
              f"rec={s['ae_alone']['recall']:.3f} | gate FAR={s['gate_alone']['far']:.3f} "
              f"rec={s['gate_alone']['recall']:.3f} | or: FAR={s['gate_or_ae']['far']:.3f} "
              f"rec={s['gate_or_ae']['recall']:.3f} | and: FAR={s['gate_and_ae']['far']:.3f} "
              f"rec={s['gate_and_ae']['recall']:.3f}")

    path = REPORTS / "metrics_p2_ae_alarm.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print("wrote", path)


if __name__ == "__main__":
    main()
