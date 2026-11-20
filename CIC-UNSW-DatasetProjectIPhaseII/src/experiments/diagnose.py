"""Diagnostics for Phase II: contradictory rows, variance, importance, overfit, timing."""
import json, time, os, sys
import numpy as np
import pandas as pd
import joblib
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocess2 import (load_phase2, prepare_features, model_pipeline)
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(BASE, "reports")
os.makedirs(OUT, exist_ok=True)

def contradictory(df, label_col):
    """How many distinct flow signatures exist and how many disagree on the label.

    `rows_in_conflict` counts rows whose signature carries more than one label;
    `rows_in_duplicate_groups` counts every row that shares its signature with
    at least one other row, whether the labels agree or not.
    """
    feat = [c for c in df.columns if c not in ("label","label_bin","src_ip","dst_ip","t_start")]
    nun = df.groupby(feat, dropna=False)[label_col].nunique()
    key = df[feat].astype(str).agg("|".join, axis=1)
    nuniq = df.assign(_k=key).groupby("_k")[label_col].nunique()
    sizes = df.groupby(feat, dropna=False).size()
    return {
        "unique_vectors": int(len(nun)),
        "largest_group": int(sizes.max()),
        "contradictory_groups": int((nun > 1).sum()),
        "rows_in_conflict": int(df.assign(_k=key)["_k"].map(nuniq).gt(1).sum()),
        "rows_in_duplicate_groups": int(df.duplicated(subset=feat, keep=False).sum()),
    }

def variance(df, label_col):
    X, y, cols = prepare_features(df, label_col)
    v = X.var().sort_values()
    return {c: float(v[c]) for c in v.index}

def train_vs_cv(X, y, groups, seed=0):
    from sklearn.base import clone
    pipe = model_pipeline(DecisionTreeClassifier(max_depth=10, random_state=seed, class_weight="balanced"), X.columns.tolist())
    # train f1 on whole data
    p = pipe.__class__ and None
    from sklearn.base import clone as cl
    pp = cl(pipe); pp.fit(X, y)
    train_f1 = float(f1_score(y, pp.predict(X), average="macro", zero_division=0))
    # grouped cv
    skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    scores = []
    for tr, te in skf.split(X, y, groups):
        pp2 = cl(pipe); pp2.fit(X.iloc[tr], y.iloc[tr])
        scores.append(float(f1_score(y.iloc[te], pp2.predict(X.iloc[te]), average="macro", zero_division=0)))
    return {"train_f1_macro": train_f1, "cv_f1_macro_mean": float(np.mean(scores)),
            "cv_f1_macro_std": float(np.std(scores)), "gap": float(train_f1 - np.mean(scores))}

def perm_importance(X, y, groups, seed=0):
    from sklearn.base import clone
    pipe = model_pipeline(DecisionTreeClassifier(max_depth=10, random_state=seed, class_weight="balanced"), X.columns.tolist())
    pipe.fit(X, y)
    r = permutation_importance(pipe, X, y, n_repeats=5, random_state=seed, scoring="f1_macro")
    imp = sorted(zip(X.columns, r.importances_mean), key=lambda t: -t[1])
    return [{"feature": c, "importance": float(v)} for c, v in imp]

def timing(X, y, seed=0):
    from sklearn.base import clone
    pipe = model_pipeline(MLPClassifier(hidden_layer_sizes=(100,), max_iter=200, random_state=seed), X.columns.tolist())
    t0 = time.time(); pipe.fit(X, y); train_t = time.time()-t0
    # predict on 500 rows
    sample = X.iloc[:500]
    t0 = time.time(); pipe.predict(sample); pred_t = (time.time()-t0)/len(sample)*1000
    import os as _os, pickle, io
    buf = io.BytesIO(); joblib.dump(pipe, buf); size_mb = len(buf.getvalue())/1e6
    return {"train_seconds": round(train_t, 2), "predict_ms_per_1000": round(pred_t*1000, 2),
            "model_size_mb": round(size_mb, 2)}

def main():
    task = sys.argv[1] if len(sys.argv) > 1 else "binary"
    label_col = "label_bin" if task == "binary" else "label"
    csv = "phase2_flows_bin.csv" if task == "binary" else "phase2_flows_multi.csv"
    df = load_phase2(os.path.join(BASE, csv))
    X, y, cols = prepare_features(df, label_col)
    groups = pd.util.hash_pandas_object(X, index=False).values

    out = {}
    out["contradictory"] = contradictory(df, label_col)
    out["variance"] = variance(df, label_col)
    out["train_vs_cv"] = train_vs_cv(X, y, groups)
    out["permutation_importance"] = perm_importance(X, y, groups)
    out["timing_mlp"] = timing(X, y)

    path = os.path.join(OUT, f"diagnostics_{task}.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print("wrote", path)
    print("contradictory groups:", out["contradictory"]["contradictory_groups"])
    print("train f1:", out["train_vs_cv"]["train_f1_macro"], "cv f1:", out["train_vs_cv"]["cv_f1_macro_mean"])
    print("top importance:", out["permutation_importance"][:5])

if __name__ == "__main__":
    main()