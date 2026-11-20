"""Per-class precision/recall/F1 for the multi-class tree (grouped CV)."""
import json, os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report
from sklearn.base import clone

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(HERE))
REP = os.path.join(BASE, "reports")
FIGS = os.path.join(REP, "figs")
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from preprocess2 import load_phase2, prepare_features, model_pipeline


def cv_predictions(pipe, X, y, groups, cv=5, seed=0):
    skf = StratifiedGroupKFold(n_splits=cv, shuffle=True, random_state=seed)
    T, P = [], []
    for tr, te in skf.split(X, y, groups):
        pp = clone(pipe); pp.fit(X.iloc[tr], y.iloc[tr])
        P.append(pp.predict(X.iloc[te])); T.append(y.iloc[te].to_numpy())
    return np.concatenate(T), np.concatenate(P)


def main():
    df = load_phase2(os.path.join(BASE, "phase2_flows_multi.csv"))
    X, y, cols = prepare_features(df, "label")
    groups = pd.util.hash_pandas_object(X, index=False).values
    Xr = X.copy()
    Xr["iat_cv"] = Xr["std_iat"] / (Xr["mean_iat"].abs() + 1e-6)

    base = model_pipeline(DecisionTreeClassifier(max_depth=20, class_weight="balanced", random_state=0), list(X.columns))
    rob = model_pipeline(DecisionTreeClassifier(max_depth=20, class_weight="balanced", random_state=0), list(Xr.columns))
    Tb, Pb = cv_predictions(base, X, y, groups)
    Tr, Pr = cv_predictions(rob, Xr, y, groups)
    labels = sorted(y.unique())

    out = {}
    for name, T, P in (("baseline_tree", Tb, Pb), ("robust_tree", Tr, Pr)):
        rep = classification_report(T, P, labels=labels, output_dict=True, zero_division=0)
        out[name] = {c: {"precision": float(rep[c]["precision"]),
                         "recall": float(rep[c]["recall"]),
                         "f1": float(rep[c]["f1-score"]),
                         "support": int(rep[c]["support"])} for c in labels}
        out[name]["macro_f1"] = float(rep["macro avg"]["f1-score"])

    path = os.path.join(REP, "metrics_p2_perclass.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)

    # recall bars
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ypos = np.arange(len(labels)); w = 0.38
    ax.barh(ypos - w/2, [out["baseline_tree"][c]["recall"] for c in labels], w,
            label="baseline tree", color="#1B3A5B")
    ax.barh(ypos + w/2, [out["robust_tree"][c]["recall"] for c in labels], w,
            label="robust tree", color="#5B8DB8")
    ax.set_yticks(ypos); ax.set_yticklabels(labels)
    ax.set_xlim(0, 1.05); ax.set_xlabel("recall")
    ax.legend(frameon=False); ax.grid(axis="x", alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, "p2_perclass.png"), dpi=160); plt.close(fig)

    print("baseline macro F1", round(out["baseline_tree"]["macro_f1"], 3))
    print("robust macro F1", round(out["robust_tree"]["macro_f1"], 3))
    print("wrote", path)


if __name__ == "__main__":
    main()