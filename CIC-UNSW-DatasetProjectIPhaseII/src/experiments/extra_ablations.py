"""Negative/extra ablations: HGB, log1p, soft-voting (grouped CV)."""
import json, os, sys, time
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score
from sklearn.base import clone

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(HERE))
REP = os.path.join(BASE, "reports")
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from preprocess2 import load_phase2, prepare_features, model_pipeline

LOG = ["duration", "pkts", "bytes", "bytes_per_s", "pkts_per_s", "mean_iat", "std_iat"]


def cv(pipe, X, y, groups):
    skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
    T, P = [], []
    for tr, te in skf.split(X, y, groups):
        pp = clone(pipe); pp.fit(X.iloc[tr], y.iloc[tr])
        P.append(pp.predict(X.iloc[te])); T.append(y.iloc[te].to_numpy())
    return float(f1_score(np.concatenate(T), np.concatenate(P), average="macro", zero_division=0))


def ensemble_cv(X, y, groups, cols):
    models = [model_pipeline(DecisionTreeClassifier(max_depth=20, class_weight="balanced", random_state=0), cols),
              model_pipeline(RandomForestClassifier(n_estimators=200, max_depth=30, min_samples_leaf=4,
                                                    max_features=0.3, class_weight="balanced", random_state=0, n_jobs=-1), cols),
              model_pipeline(MLPClassifier(hidden_layer_sizes=(100,), max_iter=300, random_state=0), cols)]
    classes = sorted(pd.unique(y))
    skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
    T, P = [], []
    for tr, te in skf.split(X, y, groups):
        probs = []
        for m in models:
            pp = clone(m); pp.fit(X.iloc[tr], y.iloc[tr])
            pr = pp.predict_proba(X.iloc[te])
            full = np.zeros((len(te), len(classes)))
            for j, c in enumerate(pp.classes_):
                full[:, classes.index(c)] = pr[:, j]
            probs.append(full)
        P.append(np.array(classes)[np.mean(probs, axis=0).argmax(1)])
        T.append(y.iloc[te].to_numpy())
    return float(f1_score(np.concatenate(T), np.concatenate(P), average="macro", zero_division=0))


def main():
    out = {}
    for task in ("binary", "multi"):
        csv = "phase2_flows_bin.csv" if task == "binary" else "phase2_flows_multi.csv"
        lc = "label_bin" if task == "binary" else "label"
        df = load_phase2(os.path.join(BASE, csv))
        X, y, cols = prepare_features(df, lc)
        groups = pd.util.hash_pandas_object(X, index=False).values
        res = {}
        # HGB
        try:
            hgb = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1,
                                                 max_leaf_nodes=31, early_stopping=False,
                                                 class_weight="balanced", random_state=0)
        except TypeError:
            hgb = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1,
                                                 max_leaf_nodes=31, early_stopping=False,
                                                 random_state=0)
        t0 = time.time(); res["hgb"] = cv(model_pipeline(hgb, cols), X, y, groups)
        res["hgb_seconds"] = round(time.time() - t0, 1)
        # log1p MLP
        Xl = X.copy()
        for c in LOG:
            if c in Xl.columns:
                Xl[c] = np.log1p(Xl[c].clip(lower=0))
        t0 = time.time(); res["log1p_mlp"] = cv(model_pipeline(MLPClassifier(hidden_layer_sizes=(100,), max_iter=300, random_state=0), cols), Xl, y, groups)
        res["log1p_seconds"] = round(time.time() - t0, 1)
        # soft voting
        t0 = time.time(); res["soft_voting"] = ensemble_cv(X, y, groups, cols)
        res["voting_seconds"] = round(time.time() - t0, 1)
        out[task] = res
        print(task, res)

    path = os.path.join(REP, "metrics_p2_extra.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print("wrote", path)


if __name__ == "__main__":
    main()