"""Evaluate the binary model on another group's capture (the cross-group test).

Give it a pcap (and, optionally, the label windows) or an already extracted
flows CSV with a `label` column. It extracts the flows with the session-5 tool
when needed, predicts with the saved binary model and appends the row to
`reports/cross_group.json`.

Examples:
    python src/cross_group_eval.py --group "Group A" --pcap their.pcap \
        --labels their.pcap.labels.csv
    python src/cross_group_eval.py --group "Group B" --flows their_flows.csv
"""
import argparse
import json
import os
import subprocess
import sys

import joblib
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
REPORTS = os.path.join(BASE, "reports")
MODELS = os.path.join(BASE, "models")
sys.path.insert(0, HERE)
from toolchain import ensure_session5, extract, workdir  # noqa: E402
from preprocess2 import prepare_features  # noqa: E402
from sklearn.metrics import f1_score, accuracy_score  # noqa: E402


def load_flows(args):
    if args.flows:
        return pd.read_csv(args.flows)
    if not args.pcap:
        sys.exit("need --pcap or --flows")
    nids = ensure_session5()
    out = os.path.join(workdir("crossgroup"), args.group.lower().replace(" ", "_"))
    cmd = extract(nids, args.pcap, args.labels or (args.pcap + ".labels.csv"), out)
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL)
    return pd.read_csv(out + ".flows_features.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True, help="name of the other group")
    ap.add_argument("--pcap", help="their capture")
    ap.add_argument("--labels", help="their window file (default: <pcap>.labels.csv)")
    ap.add_argument("--flows", help="their flows CSV, already labelled")
    ap.add_argument("--model", default=os.path.join(MODELS, "p2_binary_mlp.pkl"))
    ap.add_argument("--threshold", type=float, default=0.5)
    # generator parameters of their capture, kept for the discussion
    for name in ("pattern", "bots", "rate", "duration", "background", "seed"):
        ap.add_argument(f"--{name}")
    args = ap.parse_args()

    df = load_flows(args)
    if "label" not in df.columns:
        sys.exit("the flows file has no `label` column; pass --labels with the pcap")
    df["label"] = df["label"].fillna("benign")

    model = joblib.load(args.model)
    X, _, _ = prepare_features(df, "label")
    expected = list(model.named_steps["pre"].feature_names_in_)
    if "iat_cv" in expected:
        X = X.copy()
        X["iat_cv"] = X["std_iat"] / (X["mean_iat"].abs() + 1e-6)

    y = (df["label"] != "benign").astype(int).to_numpy()
    score = model.predict_proba(X)[:, list(model.classes_).index(1)]
    pred = (score >= args.threshold).astype(int)

    params = {k: getattr(args, k) for k in
              ("pattern", "bots", "rate", "duration", "background", "seed")
              if getattr(args, k) is not None}
    row = {"n_flows": int(len(df)), "attack_flows": int(y.sum()),
           "accuracy": round(float(accuracy_score(y, pred)), 3),
           "f1_macro": round(float(f1_score(y, pred, average="macro")), 3),
           "FAR": round(float(((pred == 1) & (y == 0)).sum() / max((y == 0).sum(), 1)), 3),
           "miss": round(float(((pred == 0) & (y == 1)).sum() / max((y == 1).sum(), 1)), 3),
           "threshold": args.threshold, "model": os.path.basename(args.model)}
    print(f"{args.group}: {row}")

    path = os.path.join(REPORTS, "cross_group.json")
    data = json.load(open(path)) if os.path.exists(path) else {}
    data.setdefault("kind", "real")
    data.setdefault("groups", {})
    entry = data["groups"].setdefault(args.group, {})
    entry["result"] = row
    if params:
        entry["params"] = params
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print("wrote", path)


if __name__ == "__main__":
    main()
