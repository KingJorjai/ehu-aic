"""Do the four packet-shape features of the extractor improve the multi-class task?

The extractor now also writes min segment size, packet-length standard deviation,
PSH fraction and the bytes of the first three packets. They are accumulated in
O(1) per packet, so the tool stays streaming; the delivered dataset is untouched
(the 11-column CSVs are byte-identical, see make_dataset.py) and the extended one
is written next to it.

Protocol: grouped 5-fold over the hash of the 11 base features, stratified by the
ORIGINAL labels, five seeds, predictions pooled over the folds. The same folds are
used with and without the new columns, so the comparison is paired.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

HERE = Path(__file__).resolve().parent
BASE = HERE.parent.parent
REPORTS = BASE / "reports"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from preprocess2 import load_phase2, prepare_features, model_pipeline  # noqa: E402

BASE_FEATURES = (BASE / "features.txt").read_text().split()
EXTRA_FEATURES = (BASE / "features_ext.txt").read_text().split()[-4:]
SEEDS = (0, 1, 2, 3, 4)
tree = lambda: DecisionTreeClassifier(max_depth=20, class_weight="balanced", random_state=0)
rf = lambda: RandomForestClassifier(n_estimators=300, min_samples_leaf=2, max_features=0.5,
                                    class_weight="balanced", random_state=0, n_jobs=-1)


def cv_grouped(factory, X, y_strat, y_target, cols, seeds=SEEDS):
    sig = pd.util.hash_pandas_object(X[BASE_FEATURES], index=False).values
    scores, brec = [], []
    for seed in seeds:
        splits = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
                      .split(X, y_strat, sig))
        P, T = [], []
        for tr, te in splits:
            pipe = model_pipeline(factory(), cols)
            pipe.fit(X.iloc[tr][cols], y_target.iloc[tr])
            P.append(pipe.predict(X.iloc[te][cols]))
            T.append(y_target.iloc[te].to_numpy())
        P, T = np.concatenate(P), np.concatenate(T)
        scores.append(float(f1_score(T, P, average="macro", zero_division=0)))
        brec.append(float(recall_score(np.asarray(T) == "benign", np.asarray(P) == "benign",
                                       zero_division=1)) if "benign" in set(T) else np.nan)
    return {"f1_macro_mean": float(np.mean(scores)), "f1_macro_sd": float(np.std(scores)),
            "f1_per_seed": [round(s, 4) for s in scores],
            "benign_recall_mean": float(np.nanmean(brec))}


def cv_signature(factory, X, y, cols, seeds=SEEDS):
    sig = pd.util.hash_pandas_object(X[BASE_FEATURES], index=False).values
    frame = pd.DataFrame(X); frame["_y"] = y.values; frame["_sig"] = sig
    majority = (frame.groupby("_sig")["_y"]
                .agg(lambda s: s.value_counts().sort_values(ascending=False).index[0]))
    ded = frame.drop_duplicates("_sig").set_index("_sig")
    Xd, yd = ded[cols], majority.reindex(ded.index)
    scores = []
    for seed in seeds:
        splits = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(Xd, yd))
        P, T = [], []
        for tr, te in splits:
            pipe = model_pipeline(factory(), cols)
            pipe.fit(Xd.iloc[tr], yd.iloc[tr])
            P.append(pipe.predict(Xd.iloc[te])); T.append(yd.iloc[te].to_numpy())
        scores.append(float(f1_score(np.concatenate(T), np.concatenate(P),
                                     average="macro", zero_division=0)))
    return {"f1_macro_mean": float(np.mean(scores)), "f1_macro_sd": float(np.std(scores)),
            "f1_per_seed": [round(s, 4) for s in scores]}


def main():
    dfb = load_phase2(BASE / "phase2_flows_bin_ext.csv")
    dfm = load_phase2(BASE / "phase2_flows_multi_ext.csv")
    Xb, yb, _ = prepare_features(dfb, "label_bin")
    Xm, ym, _ = prepare_features(dfm, "label")

    out = {"extra_features": EXTRA_FEATURES, "seeds": list(SEEDS),
           "protocol": "grouped 5-fold by 11-feature signature, stratified by original labels"}

    # ---- binary: does the detector degrade? ---------------------------
    out["binary_11"] = cv_grouped(tree, Xb, yb, yb, BASE_FEATURES)
    out["binary_15"] = cv_grouped(tree, Xb, yb, yb, BASE_FEATURES + EXTRA_FEATURES)
    print(f"binary 11f      {out['binary_11']['f1_macro_mean']:.3f} "
          f"+-{out['binary_11']['f1_macro_sd']:.3f}")
    print(f"binary 15f      {out['binary_15']['f1_macro_mean']:.3f} "
          f"+-{out['binary_15']['f1_macro_sd']:.3f}")

    # ---- multi-class, row level ---------------------------------------
    out["multi_11"] = cv_grouped(tree, Xm, ym, ym, BASE_FEATURES)
    out["multi_15"] = cv_grouped(tree, Xm, ym, ym, BASE_FEATURES + EXTRA_FEATURES)
    print(f"multi 11f       {out['multi_11']['f1_macro_mean']:.3f} "
          f"+-{out['multi_11']['f1_macro_sd']:.3f}")
    print(f"multi 15f       {out['multi_15']['f1_macro_mean']:.3f} "
          f"+-{out['multi_15']['f1_macro_sd']:.3f}")

    # ---- multi-class, signature level ---------------------------------
    out["multi_sig_11"] = cv_signature(tree, Xm, ym, BASE_FEATURES)
    out["multi_sig_15"] = cv_signature(tree, Xm, ym, BASE_FEATURES + EXTRA_FEATURES)
    out["multi_sig_15_rf"] = cv_signature(rf, Xm, ym, BASE_FEATURES + EXTRA_FEATURES)
    print(f"multi sig 11f   {out['multi_sig_11']['f1_macro_mean']:.3f} "
          f"+-{out['multi_sig_11']['f1_macro_sd']:.3f}")
    print(f"multi sig 15f   {out['multi_sig_15']['f1_macro_mean']:.3f} "
          f"+-{out['multi_sig_15']['f1_macro_sd']:.3f}")
    print(f"multi sig 15f RF{out['multi_sig_15_rf']['f1_macro_mean']:.3f} "
          f"+-{out['multi_sig_15_rf']['f1_macro_sd']:.3f}")

    d_bin = out["binary_15"]["f1_macro_mean"] - out["binary_11"]["f1_macro_mean"]
    d_row = out["multi_15"]["f1_macro_mean"] - out["multi_11"]["f1_macro_mean"]
    d_sig = out["multi_sig_15"]["f1_macro_mean"] - out["multi_sig_11"]["f1_macro_mean"]
    out["delta"] = {"binary": round(d_bin, 4), "multi_row": round(d_row, 4),
                    "multi_signature": round(d_sig, 4)}
    out["accepted"] = bool(d_bin >= -0.005 and (d_row > 0.02 or d_sig > 0.02))
    print(f"deltas: binary {d_bin:+.3f}  multi row {d_row:+.3f}  multi sig {d_sig:+.3f}")
    print("accepted:", out["accepted"])

    # ---- deliver the extended multi-class model if the gain holds ----------
    if out["accepted"]:
        import joblib
        Xm_ext, ym_ext, _ = prepare_features(dfm, "label")
        model = model_pipeline(tree(), BASE_FEATURES + EXTRA_FEATURES)
        model.fit(Xm_ext[BASE_FEATURES + EXTRA_FEATURES], ym_ext)
        model_path = BASE / "models" / "p2_multi_tree_ext.pkl"
        joblib.dump(model, model_path)
        out["model"] = str(model_path)
        print("wrote", model_path)

    path = REPORTS / "metrics_p2_extractor_features.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print("wrote", path)


if __name__ == "__main__":
    main()
