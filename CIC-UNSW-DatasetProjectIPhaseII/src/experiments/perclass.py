"""Per-class numbers the report quotes, computed on the delivered models.

Table 4 and the benign-recall column of Table 3 were taken from
`multiclass_final.json`, which stores the per-class report of a single seed and
only for the 11-feature model. This script recomputes the same quantities on the
delivered models (11 and 15 features) with the protocol the tables claim:

  * signature level: one row per distinct behaviour, majority label, 5-fold
    StratifiedKFold, 5 seeds, predictions pooled per seed and averaged;
  * row level: grouped 5-fold by signature hash, same seeds and pooling.

It also recomputes the merged 8-class variant, at both levels.

    python src/perclass.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, recall_score, classification_report
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

HERE = Path(__file__).resolve().parent
BASE = HERE.parent.parent
REPORTS = BASE / "reports"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from preprocess2 import load_phase2, prepare_features, model_pipeline  # noqa: E402

BASE_FEATURES = (BASE / "features.txt").read_text().split()
EXTRA = (BASE / "features_ext.txt").read_text().split()[-4:]
SEEDS = (0, 1, 2, 3, 4)


def make():
    return DecisionTreeClassifier(max_depth=20, class_weight="balanced", random_state=0)


def frame(features):
    name = "phase2_flows_multi_ext.csv" if len(features) > 11 else "phase2_flows_multi.csv"
    df = load_phase2(BASE / name)
    X, y, _ = prepare_features(df, "label")
    return X, y, pd.util.hash_pandas_object(X[BASE_FEATURES], index=False).values


def row_level(X, y, sig, cols):
    per_class, benign, macro = {}, [], []
    for seed in SEEDS:
        P, T = [], []
        for tr, te in StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed).split(X, y, sig):
            pipe = model_pipeline(make(), cols)
            pipe.fit(X.iloc[tr], y.iloc[tr])
            P.append(pipe.predict(X.iloc[te]))
            T.append(y.iloc[te].to_numpy())
        P, T = np.concatenate(P), np.concatenate(T)
        rep = classification_report(T, P, output_dict=True, zero_division=0)
        for k, v in rep.items():
            if isinstance(v, dict) and k not in ("accuracy", "macro avg", "weighted avg"):
                per_class.setdefault(k, []).append(v["f1-score"])
        benign.append(recall_score(T == "benign", P == "benign", zero_division=0))
        macro.append(f1_score(T, P, average="macro", zero_division=0))
    return {
        "f1_macro": round(float(np.mean(macro)), 4),
        "f1_macro_sd": round(float(np.std(macro)), 4),
        "benign_recall": round(float(np.mean(benign)), 4),
        "benign_recall_sd": round(float(np.std(benign)), 4),
        "per_class_f1": {k: round(float(np.mean(v)), 3) for k, v in per_class.items()},
    }


def signature_level(X, y, sig, cols):
    fr = pd.DataFrame(X)
    fr["_y"] = y.values
    fr["_sig"] = sig
    majority = fr.groupby("_sig")["_y"].agg(
        lambda s: s.value_counts().sort_values(ascending=False).index[0])
    ded = fr.drop_duplicates("_sig").set_index("_sig")
    Xd, yd = ded[cols], majority.reindex(ded.index)
    per_class, benign, macro = {}, [], []
    for seed in SEEDS:
        P, T = [], []
        for tr, te in StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(Xd, yd):
            pipe = model_pipeline(make(), cols)
            pipe.fit(Xd.iloc[tr], yd.iloc[tr])
            P.append(pipe.predict(Xd.iloc[te]))
            T.append(yd.iloc[te].to_numpy())
        P, T = np.concatenate(P), np.concatenate(T)
        rep = classification_report(T, P, output_dict=True, zero_division=0)
        for k, v in rep.items():
            if isinstance(v, dict) and k not in ("accuracy", "macro avg", "weighted avg"):
                per_class.setdefault(k, []).append(v["f1-score"])
        benign.append(recall_score(T == "benign", P == "benign", zero_division=0))
        macro.append(f1_score(T, P, average="macro", zero_division=0))
    return {
        "n_cases": int(len(Xd)),
        "f1_macro": round(float(np.mean(macro)), 4),
        "f1_macro_sd": round(float(np.std(macro)), 4),
        "benign_recall": round(float(np.mean(benign)), 4),
        "benign_recall_sd": round(float(np.std(benign)), 4),
        "per_class_f1": {k: round(float(np.mean(v)), 3) for k, v in per_class.items()},
        "signatures_per_class": {k: int(v) for k, v in
                                ded.assign(_y=yd).groupby("_y")["_y"].size().items()},
    }


def main():
    out = {"protocol": "grouped by signature hash (row) / one row per signature, 5 seeds",
           "seeds": list(SEEDS)}
    for tag, cols in (("11f", BASE_FEATURES), ("15f", BASE_FEATURES + EXTRA)):
        X, y, sig = frame(cols)
        out[tag] = {
            "row": row_level(X, y, sig, cols),
            "signature": signature_level(X, y, sig, cols),
        }
        # merged: synflooddist -> synflood
        ym = y.replace({"synflooddist": "synflood"})
        out[tag]["row_merged"] = row_level(X, ym, sig, cols)
        out[tag]["signature_merged"] = signature_level(X, ym, sig, cols)
        print(tag, "signature", out[tag]["signature"]["f1_macro"],
              "merged", out[tag]["signature_merged"]["f1_macro"],
              "benign recall row/sig", out[tag]["row"]["benign_recall"],
              out[tag]["signature"]["benign_recall"])
    path = REPORTS / "metrics_p2_perclass.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", path)


if __name__ == "__main__":
    main()
