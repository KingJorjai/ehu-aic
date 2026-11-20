"""Proxy for the cross-group test: two captures generated with our own
generator, unseen seeds and parameters, evaluated with the saved binary model.

This is NOT the cross-group test. It only shows that the model survives a
different seed and a different bot count. Replace `reports/cross_group.json`
with the real captures when the other groups provide them.
"""
import json
import os
import subprocess
import sys

import joblib
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(HERE))
REPORTS = os.path.join(BASE, "reports")
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from toolchain import ensure_session5, extract, GEN, workdir  # noqa: E402
from preprocess2 import prepare_features  # noqa: E402
from sklearn.metrics import f1_score, accuracy_score  # noqa: E402

CASES = [
    ("p1_synflood_bots3", ["--pattern", "synflood", "--bots", "3", "--rate", "25",
                           "--duration", "20", "--start", "60", "--events", "40",
                           "--background", "120", "--seed", "91"]),
    ("p2_httpflood_bots15", ["--pattern", "httpflood", "--bots", "15", "--rate", "40",
                             "--duration", "25", "--start", "55", "--events", "60",
                             "--background", "150", "--seed", "92"]),
]


def run_case(name, args, nids, model):
    tmp = workdir("proxy")
    pcap = os.path.join(tmp, name + ".pcap")
    out = os.path.join(tmp, name)
    subprocess.run([GEN, "--out", pcap] + args, check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run(extract(nids, pcap, pcap + ".labels.csv", out), check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    df = pd.read_csv(out + ".flows_features.csv")
    if "label" not in df.columns:
        df["label"] = "benign"
    X, _, _ = prepare_features(df, "label")
    expected = list(model.named_steps["pre"].feature_names_in_)
    if "iat_cv" in expected:
        X = X.copy()
        X["iat_cv"] = X["std_iat"] / (X["mean_iat"].abs() + 1e-6)
    y = (df["label"] != "benign").astype(int).to_numpy()
    pred = model.predict(X)
    far = float(((pred == 1) & (y == 0)).sum() / max((y == 0).sum(), 1))
    miss = float(((pred == 0) & (y == 1)).sum() / max((y == 1).sum(), 1))
    rec = {"n_flows": int(len(df)), "attack_flows": int(y.sum()),
           "accuracy": float(accuracy_score(y, pred)),
           "f1_macro": float(f1_score(y, pred, average="macro")),
           "FAR": round(far, 3), "miss_rate": round(miss, 3)}
    print(name, rec)
    return rec


def main():
    nids = ensure_session5()
    model = joblib.load(os.path.join(BASE, "models", "p2_binary_mlp.pkl"))
    results = {name: run_case(name, args, nids, model) for name, args in CASES}
    payload = {"kind": "proxy",
               "note": "Held-out-seed captures from our own generator, not other "
                       "groups' pcaps. Replace when the real captures arrive.",
               "model": "models/p2_binary_mlp.pkl",
               "cases": {name: dict(args=args, **results[name]) for name, args in CASES}}
    path = os.path.join(REPORTS, "cross_group.json")
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    print("wrote", path)


if __name__ == "__main__":
    main()
