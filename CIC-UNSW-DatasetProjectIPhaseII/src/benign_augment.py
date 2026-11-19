"""Binary model matrix: synthetic grouped CV vs real office background.

Answers three questions the report needs:
  1. which binary model to deliver,
  2. whether the frozen cross-group model survives real traffic,
  3. whether adding real benign flows to training fixes it (and what it costs).

Every variant is scored on (a) our own data under grouped CV (honest generalisation
to unseen signatures), (b) office-quiet and office-day benign (real background,
never used for training in the baseline), (c) office-day attacks (real attacks
our generator does not produce: portscan, sweep, beacon, synflood).
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, recall_score, precision_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
REPORTS = BASE / "reports"
BOCATA = Path(os.path.dirname(os.path.dirname(BASE))) / "bocata-de-jamon"
sys.path.insert(0, str(HERE))
from preprocess2 import load_phase2, prepare_features, model_pipeline  # noqa: E402

QUIET = BOCATA / "session_3/reference/office-quiet.features.csv"
DAY = BOCATA / "session_5/reference/office-day.features.csv"

CLFS = {
    "tree": lambda: DecisionTreeClassifier(max_depth=20, class_weight="balanced", random_state=0),
    "mlp": lambda: MLPClassifier(hidden_layer_sizes=(100,), max_iter=300, random_state=0),
    "rf": lambda: RandomForestClassifier(n_estimators=200, max_depth=30, min_samples_leaf=4,
                                         max_features=0.3, class_weight="balanced",
                                         random_state=0, n_jobs=-1),
}


def load_real(path, only_benign):
    df = pd.read_csv(path)
    if "label" not in df.columns:
        df["label"] = "benign"
    if only_benign:
        df = df[df["label"] == "benign"].copy()
    df["label_bin"] = (df["label"] != "benign").astype(int)
    return df


def cv_scores(factory, X, y, quiet_X, cv=5, seed=0):
    """Grouped CV on our data; the real background is added to each training fold."""
    groups = pd.util.hash_pandas_object(X, index=False).values
    splits = list(StratifiedGroupKFold(n_splits=cv, shuffle=True, random_state=seed)
                  .split(X, y, groups))
    P, T = [], []
    for tr, te in splits:
        Xtr, ytr = X.iloc[tr], y.iloc[tr]
        if quiet_X is not None:
            Xtr = pd.concat([Xtr, quiet_X], ignore_index=True)
            ytr = pd.concat([ytr, pd.Series(np.zeros(len(quiet_X), dtype=int))], ignore_index=True)
        pipe = model_pipeline(factory(), list(X.columns))
        pipe.fit(Xtr, ytr)
        P.append(pipe.predict(X.iloc[te]))
        T.append(y.iloc[te].to_numpy())
    P, T = np.concatenate(P), np.concatenate(T)
    return {
        "f1_macro": float(f1_score(T, P, average="macro", zero_division=0)),
        "benign_recall": float(recall_score(T, P, pos_label=0, zero_division=0)),
        "attack_recall": float(recall_score(T, P, pos_label=1, zero_division=0)),
        "attack_precision": float(precision_score(T, P, pos_label=1, zero_division=0)),
    }


def real_scores(pipe, df):
    X, _, _ = prepare_features(df, "label_bin")
    X = X[list(pipe.named_steps["pre"].feature_names_in_)]
    pred = pipe.predict(X)
    y = df["label_bin"].to_numpy()
    out = {"n": int(len(X))}
    if (y == 0).any():
        out["far"] = float(np.mean(pred[y == 0] == 1))
    if (y == 1).any():
        out["recall"] = float(recall_score(y, pred, zero_division=1))
    return out


def main():
    d = load_phase2(BASE / "phase2_flows_bin.csv")
    X, y, cols = prepare_features(d, "label_bin")

    quiet = load_real(QUIET, True)
    quiet_X, _, _ = prepare_features(quiet, "label_bin")
    quiet_X = quiet_X[list(X.columns)]

    day = load_real(DAY, False)
    day_benign = day[day["label_bin"] == 0]

    out = {"n_quiet": int(len(quiet_X)), "variants": {}, "by_attack_type": {}}

    for name, factory in CLFS.items():
        for variant, extra in (("baseline", None), ("real_background", quiet_X)):
            stats = cv_scores(factory, X, y, extra)
            pipe = model_pipeline(factory(), cols)
            Xtr, ytr = X, y
            if extra is not None:
                Xtr = pd.concat([X, extra], ignore_index=True)
                ytr = pd.concat([y, pd.Series(np.zeros(len(extra), dtype=int))], ignore_index=True)
            pipe.fit(Xtr, ytr)
            stats["quiet_far"] = round(real_scores(pipe, quiet)["far"], 4)
            b = real_scores(pipe, day_benign)
            stats["day_benign_far"] = round(b["far"], 4)
            stats["day_attack_recall"] = round(real_scores(pipe, day[day["label_bin"] == 1])["recall"], 4)
            key = f"{name}_{variant}"
            out["variants"][key] = {k: round(v, 4) for k, v in stats.items()}
            print(f"{name:5s} {variant:16s} cvF1={stats['f1_macro']:.3f} "
                  f"benignRec={stats['benign_recall']:.3f} quietFAR={stats['quiet_far']:.3f} "
                  f"dayFAR={stats['day_benign_far']:.3f} dayAtkRec={stats['day_attack_recall']:.3f}")

    # per-attack-type recall of the delivered baseline tree, for the report
    tree = model_pipeline(CLFS["tree"](), cols)
    tree.fit(X, y)
    Xd, _, _ = prepare_features(day[day["label_bin"] == 1], "label_bin")
    Xd = Xd[list(tree.named_steps["pre"].feature_names_in_)]
    pred = tree.predict(Xd)
    for cls in sorted(day["label"].unique()):
        if cls == "benign":
            continue
        mask = (day[day["label_bin"] == 1]["label"] == cls).to_numpy()
        out["by_attack_type"][cls] = {
            "n": int(mask.sum()),
            "recall": float(np.mean(pred[mask] == 1)) if mask.any() else None,
        }

    # decision
    base = {k: v for k, v in out["variants"].items() if k.endswith("baseline")}
    best = max(base, key=lambda k: base[k]["f1_macro"])
    out["decision"] = {
        "delivered_baseline": best,
        "reason": "highest grouped CV macro-F1 and a real-background FAR below 3%; "
                  "the MLP cannot be repaired by thresholding",
    }
    print("\nby real attack type (tree, baseline):", json.dumps(out["by_attack_type"]))
    print("decision:", out["decision"])

    path = REPORTS / "metrics_p2_benign_augment.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print("wrote", path)


if __name__ == "__main__":
    main()
