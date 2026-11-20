"""Choose an operating point on our data and apply it to the cross-group set.

The threshold is selected only on out-of-fold scores from our own grouped CV;
the other groups' captures are used for evaluation, never for tuning.
"""
import glob
import json
import os
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier

HERE = Path(__file__).resolve().parent
BASE = HERE.parent.parent
REPORTS = BASE / "reports"
FIGS = REPORTS / "figs"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from preprocess2 import load_phase2, prepare_features, model_pipeline, select_model_features  # noqa: E402

KEYS = ["src_ip", "src_port", "dst_ip", "dst_port", "proto"]


def binary_metrics(y, p):
    p = (p >= 0.5).astype(int) if p.dtype.kind == "f" else p.astype(int)
    return {
        "f1_macro": round(float(f1_score(y, p, average="macro")), 3),
        "far": round(float(((p == 1) & (y == 0)).sum() / max((y == 0).sum(), 1)), 3),
        "miss": round(float(((p == 0) & (y == 1)).sum() / max((y == 1).sum(), 1)), 3),
    }


def threshold_for_far(y, score, target=0.05):
    benign = np.sort(score[y == 0])[::-1]
    k = max(1, int(round(target * len(benign))))
    return float(benign[k - 1])


def main():
    df = load_phase2(BASE / "phase2_flows_multi.csv")
    X, y_m, _ = prepare_features(df, "label")
    y = (y_m != "benign").astype(int)
    groups = pd.util.hash_pandas_object(X, index=False).values

    skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
    scores, truth = [], []
    for tr, te in skf.split(X, y, groups):
        pipe = model_pipeline(MLPClassifier(hidden_layer_sizes=(100,), max_iter=300,
                                            random_state=0), list(X.columns))
        pipe.fit(X.iloc[tr], y[tr])
        scores.append(pipe.predict_proba(X.iloc[te])[:, 1])
        truth.append(y[te])
    S = np.concatenate(scores); Y = np.concatenate(truth)
    thr = threshold_for_far(Y, S, 0.05)
    out = {
        "own_grouped_oof": {
            "threshold_0.5": binary_metrics(Y, (S >= 0.5).astype(int)),
            "threshold_far5": binary_metrics(Y, (S >= thr).astype(int)),
            "threshold": round(thr, 4),
        }
    }

    model = joblib.load(BASE / "models" / "p2_binary_mlp.pkl")
    truth_b = pd.read_csv(BASE / "data/cross_group/B/truth.csv").drop_duplicates(subset=KEYS)
    groups_out = {}
    for g, folder in (("A", "group_a"), ("B", "group_b"), ("C", "group_c"), ("D", "group_d")):
        files = sorted(glob.glob(f"/tmp/opencode/crossgroup/{folder}/*.flows_features.csv"))
        Yg, Sg = [], []
        for f in files:
            d = pd.read_csv(f)
            if g == "B":
                d = d.merge(truth_b[KEYS + ["label"]], on=KEYS, how="inner")
                d["label"] = d["label"].map({0: "benign", 1: "attack",
                                             "0": "benign", "1": "attack"})
            if "label" not in d.columns:
                d["label"] = "benign"
            d["label"] = d["label"].fillna("benign")
            Xg, _, _ = prepare_features(d, "label")
            Xg = select_model_features(model, Xg)
            Yg.append((d["label"] != "benign").astype(int).to_numpy())
            Sg.append(model.predict_proba(Xg)[:, list(model.classes_).index(1)])
        Yg = np.concatenate(Yg); Sg = np.concatenate(Sg)
        groups_out[g] = {
            "n_flows": int(len(Yg)),
            "threshold_0.5": binary_metrics(Yg, (Sg >= 0.5).astype(int)),
            "threshold_far5": binary_metrics(Yg, (Sg >= thr).astype(int)),
        }
    out["cross_group"] = groups_out
    out["threshold"] = round(thr, 4)
    path = REPORTS / "metrics_p2_operating_point.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))
    print("wrote", path)

    fig, ax = plt.subplots(figsize=(6.5, 4))
    for g, rec in [("own OOF", out["own_grouped_oof"])] + [
            (f"Group {g}", rec) for g, rec in groups_out.items()]:
        ax.scatter(rec["threshold_0.5"]["far"], rec["threshold_0.5"]["f1_macro"],
                   label=f"{g} @0.5", s=35)
        ax.scatter(rec["threshold_far5"]["far"], rec["threshold_far5"]["f1_macro"],
                   marker="x", label=f"{g} @FAR5", s=35)
    ax.set_xlabel("false-alarm rate"); ax.set_ylabel("macro-F1")
    ax.set_title("Operating point: 0.5 vs threshold selected on our data")
    ax.legend(frameon=False, fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(FIGS / "p2_operating_point.png", dpi=160)
    plt.close(fig)
    print("wrote", FIGS / "p2_operating_point.png")


if __name__ == "__main__":
    main()
