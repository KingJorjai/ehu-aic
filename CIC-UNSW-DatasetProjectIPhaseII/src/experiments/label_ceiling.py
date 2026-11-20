"""Upper bound of any per-flow model given the labels: majority label per signature.

If two flows have identical feature vectors and different labels, no deterministic
function of the features can separate them. The best achievable score is
therefore the majority-label classifier on each signature, and this script
measures it so the report can compare the delivered model with a real ceiling
instead of with 1.0.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, recall_score, precision_score

HERE = Path(__file__).resolve().parent
BASE = HERE.parent.parent
REPORTS = BASE / "reports"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from preprocess2 import load_phase2, prepare_features  # noqa: E402


def ceiling(y, sig):
    """Majority label per signature; deterministic tie-break by sorted label."""
    frame = pd.DataFrame({"y": np.asarray(y), "sig": np.asarray(sig)})
    # value_counts sorted by count desc then label asc -> idxmax is deterministic
    counts = frame.groupby(["sig", "y"]).size().reset_index(name="n")
    counts = counts.sort_values(["sig", "n", "y"], ascending=[True, False, True])
    majority = counts.drop_duplicates("sig").set_index("sig")["y"]
    pred = frame["sig"].map(majority).to_numpy()
    return {
        "f1_macro": float(f1_score(y, pred, average="macro", zero_division=0)),
        "accuracy": float((pred == np.asarray(y)).mean()),
        "n_signatures": int(frame["sig"].nunique()),
        "rows_changed_pct": float(100.0 * (pred != np.asarray(y)).mean()),
    }, pred


def main():
    out = {}

    # ---- multi-class -------------------------------------------------
    df = load_phase2(BASE / "phase2_flows_multi.csv")
    X, y, cols = prepare_features(df, "label")
    sig = pd.util.hash_pandas_object(X, index=False).values

    base, pred = ceiling(y, sig)
    n_conf = int(pd.DataFrame({"sig": sig, "y": np.asarray(y)})
                 .groupby("sig")["y"].nunique().gt(1).sum())
    base["n_conflicting"] = n_conf
    base["benign_recall"] = float(recall_score(y == "benign", pred == "benign", zero_division=1))
    base["benign_precision"] = float(precision_score(y == "benign", pred == "benign", zero_division=1))
    base["classes"] = int(y.nunique())
    assert base["n_signatures"] == 2384, (
        f"report claims 2384 signatures, found {base['n_signatures']}")
    out["multi"] = base

    # merged: two floods share every signature by construction
    y2 = y.replace({"synflooddist": "synflood"})
    merged, pred2 = ceiling(y2, sig)
    merged["classes"] = int(y2.nunique())
    merged["benign_recall"] = float(recall_score(y2 == "benign", pred2 == "benign", zero_division=1))
    out["multi_merged"] = merged

    # ---- binary ------------------------------------------------------
    dfb = load_phase2(BASE / "phase2_flows_bin.csv")
    Xb, yb, colsb = prepare_features(dfb, "label_bin")
    sigb = pd.util.hash_pandas_object(Xb, index=False).values
    out["binary"] = ceiling(yb, sigb)[0]

    path = REPORTS / "metrics_p2_label_ceiling.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=2)

    for k, v in out.items():
        print(f"{k}: f1_macro={v['f1_macro']:.3f} acc={v['accuracy']:.3f} "
              f"changed={v['rows_changed_pct']:.1f}% sigs={v['n_signatures']}")
    print(f"multi-class conflicting signatures: {n_conf}")
    print("wrote", path)


if __name__ == "__main__":
    main()
