"""Evaluate the binary model on another group's captures (cross-group test).

Two ways to call it:

    # a whole group: every pcap in the folder, labelled with its .labels.csv
    python src/cross_group_eval.py --group "Group A" --dir data/cross_group/A

    # a group that ships per-flow truth instead of windows
    python src/cross_group_eval.py --group "Group B" --dir data/cross_group/B \
        --truth data/cross_group/B/truth.csv

The model is frozen (`models/p2_binary_mlp.pkl` at threshold 0.5) and nothing
is fitted on their data. Metrics are computed per capture and pooled per group;
the generator parameters, when the group provides them, are stored only to
explain the results afterwards.
"""
import argparse
import glob
import json
import os
import subprocess
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(HERE))
REPORTS = os.path.join(BASE, "reports")
MODELS = os.path.join(BASE, "models")
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from toolchain import ensure_session5, extract, workdir  # noqa: E402
from preprocess2 import prepare_features, select_model_features  # noqa: E402

KEYS = ["src_ip", "src_port", "dst_ip", "dst_port", "proto"]


def flows_for(nids, pcap, out):
    conf = os.path.join(os.path.dirname(nids), "nids.conf")
    labels = pcap + ".labels.csv"
    if os.path.exists(labels):
        cmd = extract(nids, pcap, labels, out)
    else:  # no windows: extract without a label column
        cmd = [nids, "--pcap", pcap, "--conf", conf, "--t-start", "--output", out]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL)
    return pd.read_csv(out + ".flows_features.csv")


def predict(df, model, threshold):
    X, _, _ = prepare_features(df, "label")
    expected = list(model.named_steps["pre"].feature_names_in_)
    if "iat_cv" in expected:
        X = X.copy()
        X["iat_cv"] = X["std_iat"] / (X["mean_iat"].abs() + 1e-6)
    X = select_model_features(model, X)
    score = model.predict_proba(X)[:, list(model.classes_).index(1)]
    return (score >= threshold).astype(int)


def metrics(y, pred):
    return {"n_flows": int(len(y)), "attack_flows": int(y.sum()),
            "accuracy": round(float(accuracy_score(y, pred)), 3),
            "f1_macro": round(float(f1_score(y, pred, average="macro",
                                             zero_division=0)), 3),
            "FAR": round(float(((pred == 1) & (y == 0)).sum() / max((y == 0).sum(), 1)), 3),
            "miss": round(float(((pred == 0) & (y == 1)).sum() / max((y == 1).sum(), 1)), 3)}


def read_params(directory, pcap, truth):
    params = {}
    meta = os.path.join(directory, "meta.json")
    manifest = os.path.join(directory, "manifest.csv")
    if os.path.exists(meta):
        params.update(json.load(open(meta)))
    if os.path.exists(manifest):
        man = pd.read_csv(manifest)
        row = man[man["file"] == os.path.basename(pcap)] if "file" in man else pd.DataFrame()
        if len(row):
            params["pattern"] = row.iloc[0]["pattern"]
            params["gen_traffic"] = row.iloc[0]["gen_traffic"]
    return params


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True)
    ap.add_argument("--dir", required=True, help="folder with the group's pcaps")
    ap.add_argument("--truth", help="per-flow truth CSV (src/dst/ports/proto,label)")
    ap.add_argument("--model", default=os.path.join(MODELS, "p2_binary_mlp.pkl"))
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--output", default=os.path.join(REPORTS, "cross_group.json"),
                    help="JSON file to update (default: reports/cross_group.json)")
    args = ap.parse_args()

    nids = ensure_session5()
    model = joblib.load(args.model)
    outdir = workdir("crossgroup/" + args.group.lower().replace(" ", "_"))

    truth = None
    if args.truth:
        truth = pd.read_csv(args.truth).drop_duplicates(subset=KEYS)

    per_capture, Y, P, params = {}, [], [], {}
    for pcap in sorted(glob.glob(os.path.join(args.dir, "*.pcap"))):
        name = os.path.basename(pcap)[:-5]
        df = flows_for(nids, pcap, os.path.join(outdir, name))
        if truth is not None:
            df = df.merge(truth[KEYS + ["label"]], on=KEYS, how="inner")
            df["label"] = df["label"].map({0: "benign", 1: "attack", "0": "benign", "1": "attack"})
            coverage = {"extracted": int(len(pd.read_csv(
                os.path.join(outdir, name + ".flows_features.csv")))), "matched": int(len(df))}
        else:
            coverage = None
            if "label" not in df.columns:
                df["label"] = "benign"
            df["label"] = df["label"].fillna("benign")
        y = (df["label"] != "benign").astype(int).to_numpy()
        pred = predict(df, model, args.threshold)
        rec = metrics(y, pred)
        if coverage:
            rec.update(coverage)
        per_capture[name] = rec
        Y.append(y)
        P.append(pred)
        p = read_params(args.dir, pcap, truth)
        if p:
            params[name] = p
        print(f"  {name:22s} flows={rec['n_flows']:5d} atk={rec['attack_flows']:5d} "
              f"F1={rec['f1_macro']:.3f} FAR={rec['FAR']:.3f} miss={rec['miss']:.3f}")

    Y = np.concatenate(Y) if Y else np.array([])
    P = np.concatenate(P) if P else np.array([])
    pooled = metrics(Y, P) if len(Y) else {}
    pooled["captures"] = len(per_capture)
    # per-capture F1 averaged over the captures that actually contain attacks:
    # the pooled F1 depends on the attack share of the group, this does not.
    attack_f1 = [r["f1_macro"] for r in per_capture.values() if r["attack_flows"] > 0]
    pooled["attack_captures"] = len(attack_f1)
    pooled["mean_f1_attack_captures"] = (round(float(np.mean(attack_f1)), 3)
                                         if attack_f1 else None)
    far = [r["FAR"] for r in per_capture.values()]
    pooled["mean_far_captures"] = round(float(np.mean(far)), 3) if far else None

    entry = {"captures": per_capture, "pooled": pooled,
             "params": params, "threshold": args.threshold,
             "model": os.path.basename(args.model)}
    print(f"\n{args.group}: pooled {pooled}")

    path = args.output
    data = json.load(open(path)) if os.path.exists(path) else {}
    data["kind"] = "real"
    data.setdefault("model", os.path.basename(args.model))
    data.setdefault("protocol",
                    "frozen model, threshold 0.5; no training or tuning on their data")
    data.setdefault("groups", {})[args.group] = entry
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print("wrote", path)


if __name__ == "__main__":
    main()
