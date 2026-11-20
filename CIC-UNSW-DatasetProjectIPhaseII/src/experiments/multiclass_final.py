"""Final multi-class evidence: signature census, two protocols, per-class table.

Two things make the multi-class score hard to read, and both are properties of
the data rather than of the model:

  1. udpflood occupies ONE feature signature (1 799 flows) and synflooddist two.
     Under cross-validation grouped by signature, the fold that tests udpflood
     has never seen the class, so its recall, and therefore its F1, are zero for
     every possible model. The macro-F1 of a perfect 9-class model is 8/9.
  2. 87% of the rows repeat a signature. Row-level scores are therefore dominated
     by a handful of huge duplicate groups, while a signature-level split
     ("one case per distinct behaviour") answers the question people usually
     want: can the classifier name an attack type it has not seen before?

Both are reported, with five seeds, on the same folds.
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, f1_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

HERE = Path(__file__).resolve().parent
BASE = HERE.parent.parent
REPORTS = BASE / "reports"
MODELS = BASE / "models"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from preprocess2 import load_phase2, prepare_features, model_pipeline  # noqa: E402

SEEDS = (0, 1, 2, 3, 4)


def census(sig, y):
    t = pd.DataFrame({"sig": sig, "y": np.asarray(y)})
    g = t.groupby("y").agg(flows=("sig", "size"), signatures=("sig", "nunique"))
    g["flows_per_signature"] = (g["flows"] / g["signatures"]).round(1)
    return g.sort_values("flows", ascending=False)


def cv_perclass(splits, X, y, cols, factory):
    P, T = [], []
    for tr, te in splits:
        pipe = model_pipeline(factory(), cols)
        pipe.fit(X.iloc[tr][cols], y.iloc[tr])
        P.append(pipe.predict(X.iloc[te][cols]))
        T.append(y.iloc[te].to_numpy())
    P, T = np.concatenate(P), np.concatenate(T)
    f1 = f1_score(T, P, average="macro", zero_division=0)
    rep = classification_report(T, P, output_dict=True, zero_division=0)
    return float(f1), rep, P, T


def main():
    df = load_phase2(BASE / "phase2_flows_multi.csv")
    X, y, cols = prepare_features(df, "label")
    sig = pd.util.hash_pandas_object(X, index=False).values
    factory = lambda: DecisionTreeClassifier(max_depth=20, class_weight="balanced", random_state=0)

    out = {"n_rows": int(len(X)), "n_signatures": int(pd.Series(sig).nunique()), "seeds": list(SEEDS)}
    cen = census(sig, y)
    out["census"] = {k: {"flows": int(v["flows"]), "signatures": int(v["signatures"]),
                         "flows_per_signature": float(v["flows_per_signature"])}
                     for k, v in cen.iterrows()}
    out["single_signature_classes"] = [k for k, v in out["census"].items() if v["signatures"] == 1]
    # the structural ceiling is set by the classes that keep fewer than two cases
    # after the majority-per-signature relabelling, not by the raw signature count:
    # synflooddist has two signatures but one of them is relabelled as synflood, so
    # only one case survives and no grouped fold can learn it.


    # ---- protocol A: row-level, grouped by signature -------------------
    scores, last = [], None
    for seed in SEEDS:
        splits = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed).split(X, y, sig))
        f1, rep, P, T = cv_perclass(splits, X, y, cols, factory)
        scores.append(f1); last = rep
    out["row_grouped"] = {
        "f1_macro_mean": float(np.mean(scores)), "f1_macro_sd": float(np.std(scores)),
        "f1_per_seed": [round(s, 4) for s in scores],
        "per_class": {k: {"precision": round(v["precision"], 3), "recall": round(v["recall"], 3),
                          "f1": round(v["f1-score"], 3), "support": int(v["support"])}
                      for k, v in last.items() if isinstance(v, dict) and "f1-score" in v and
                      k not in ("macro avg", "weighted avg")},
    }

    # ---- protocol B: one row per distinct behaviour --------------------
    frame = pd.DataFrame(X); frame["_y"] = y.values; frame["_sig"] = sig
    majority = (frame.groupby("_sig")["_y"]
                .agg(lambda s: s.value_counts().sort_values(ascending=False).index[0]))
    ded = frame.drop_duplicates("_sig").set_index("_sig")
    Xd, yd = ded[cols], majority.reindex(ded.index)
    cases = yd.value_counts()
    out["cases_per_class"] = {str(k): int(v) for k, v in cases.items()}
    out["unreachable_classes"] = sorted(str(c) for c in cases[cases < 2].index)
    out["structural_macro_ceiling"] = round(float((len(cases) - len(out["unreachable_classes"]))
                                                 / len(cases)), 4)
    scores_b, last_b = [], None
    for seed in SEEDS:
        splits = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(Xd, yd))
        P, T = [], []
        for tr, te in splits:
            pipe = model_pipeline(factory(), cols)
            pipe.fit(Xd.iloc[tr], yd.iloc[tr])
            P.append(pipe.predict(Xd.iloc[te])); T.append(yd.iloc[te].to_numpy())
        P, T = np.concatenate(P), np.concatenate(T)
        scores_b.append(float(f1_score(T, P, average="macro", zero_division=0)))
        last_b = classification_report(T, P, output_dict=True, zero_division=0)
    out["signature_level"] = {
        "n_cases": int(len(Xd)),
        "f1_macro_mean": float(np.mean(scores_b)), "f1_macro_sd": float(np.std(scores_b)),
        "f1_per_seed": [round(s, 4) for s in scores_b],
        "benign_recall": round(last_b["benign"]["recall"], 3),
        "per_class": {k: {"precision": round(v["precision"], 3), "recall": round(v["recall"], 3),
                          "f1": round(v["f1-score"], 3), "support": int(v["support"])}
                      for k, v in last_b.items() if isinstance(v, dict) and "f1-score" in v and
                      k not in ("macro avg", "weighted avg")},
    }

    # ---- protocol C: signature level, the two floods that share signatures
    # merged into one class. They are indistinguishable by construction, so this
    # is the label set the data actually supports.
    yd8 = yd.replace({"synflooddist": "synflood"})
    scores_c = []
    for seed in SEEDS:
        splits = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(Xd, yd8))
        P, T = [], []
        for tr, te in splits:
            pipe = model_pipeline(factory(), cols)
            pipe.fit(Xd.iloc[tr], yd8.iloc[tr])
            P.append(pipe.predict(Xd.iloc[te])); T.append(yd8.iloc[te].to_numpy())
        scores_c.append(float(f1_score(np.concatenate(T), np.concatenate(P),
                                       average="macro", zero_division=0)))
    out["signature_level_merged"] = {
        "n_classes": int(yd8.nunique()),
        "f1_macro_mean": float(np.mean(scores_c)),
        "f1_macro_sd": float(np.std(scores_c)),
        "f1_per_seed": [round(s, 4) for s in scores_c],
    }

    print(f"row-grouped       F1={out['row_grouped']['f1_macro_mean']:.3f} "
          f"+-{out['row_grouped']['f1_macro_sd']:.3f}  (ceiling {out['structural_macro_ceiling']})")
    print(f"signature-level   F1={out['signature_level']['f1_macro_mean']:.3f} "
          f"+-{out['signature_level']['f1_macro_sd']:.3f}")
    print(f"signature merged  F1={out['signature_level_merged']['f1_macro_mean']:.3f} "
          f"+-{out['signature_level_merged']['f1_macro_sd']:.3f}")

    # ---- deliver the model fitted on everything ------------------------
    model = model_pipeline(factory(), cols)
    model.fit(X, y)
    path_model = MODELS / "p2_multi_tree_v2.pkl"
    joblib.dump(model, path_model)
    out["model"] = str(path_model)
    print("wrote", path_model)

    path = REPORTS / "metrics_p2_multiclass_final.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print("wrote", path)


if __name__ == "__main__":
    main()
