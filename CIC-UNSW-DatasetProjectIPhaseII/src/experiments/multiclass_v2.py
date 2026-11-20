"""Multi-class repair: gate cascade, label consolidation and class weights.

The delivered multi-class tree reaches 0.443 under grouped CV with benign recall
0.17 and synflood recall 0.00. This script tests the three fixes that the report
lists as future work, all under the same grouped 5-fold protocol (no leakage:
every model is fitted inside the fold, and the signature never crosses folds).

  A. baseline tree (reference)
  B. tree with signature-consolidated labels (majority label per signature)
  C. gate = binary tree, type = attack-only tree (the gate has benign recall 0.94)
  D. C + consolidated labels
  E. C with a two-layer MLP as the type model
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, recall_score, precision_score, classification_report
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier

HERE = Path(__file__).resolve().parent
BASE = HERE.parent.parent
REPORTS = BASE / "reports"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from preprocess2 import load_phase2, prepare_features, model_pipeline  # noqa: E402

CV, SEED = 5, 0


def consolidate(y, sig):
    """Majority label per signature; deterministic tie-break by sorted label."""
    frame = pd.DataFrame({"y": np.asarray(y), "sig": np.asarray(sig)})
    counts = frame.groupby(["sig", "y"]).size().reset_index(name="n")
    counts = counts.sort_values(["sig", "n", "y"], ascending=[True, False, True])
    majority = counts.drop_duplicates("sig").set_index("sig")["y"]
    return frame["sig"].map(majority).to_numpy()


def metrics(T, P):
    return {
        "f1_macro": float(f1_score(T, P, average="macro", zero_division=0)),
        "accuracy": float((np.asarray(T) == np.asarray(P)).mean()),
        "benign_recall": float(recall_score(np.asarray(T) == "benign", np.asarray(P) == "benign", zero_division=1)),
        "benign_precision": float(precision_score(np.asarray(T) == "benign", np.asarray(P) == "benign", zero_division=1)),
        "attack_recall_macro": float(np.mean([
            recall_score(np.asarray(T) == c, np.asarray(P) == c, zero_division=0)
            for c in sorted(set(T)) if c != "benign"])),
    }


def main():
    df = load_phase2(BASE / "phase2_flows_multi.csv")
    X, y, cols = prepare_features(df, "label")
    sig = pd.util.hash_pandas_object(X, index=False).values
    y_cons = consolidate(y, sig)

    splits = list(StratifiedGroupKFold(n_splits=CV, shuffle=True, random_state=SEED)
                  .split(X, y, groups=sig))
    out = {"protocol": f"grouped {CV}-fold by signature hash, seed {SEED}",
           "rows_changed_by_consolidation_pct": float(100 * (y_cons != np.asarray(y)).mean()),
           "variants": {}}

    # A / B: single tree ---------------------------------------------------
    for name, target in (("A_baseline", y), ("B_consolidated", pd.Series(y_cons, index=y.index))):
        for cw in ("balanced", None):
            P, T = [], []
            for tr, te in splits:
                pipe = model_pipeline(DecisionTreeClassifier(max_depth=20, class_weight=cw,
                                                             random_state=SEED), cols)
                pipe.fit(X.iloc[tr], target.iloc[tr])
                P.append(pipe.predict(X.iloc[te]))
                T.append(y.iloc[te].to_numpy())
            r = metrics(np.concatenate(T), np.concatenate(P))
            key = f"{name}_cw_{cw}"
            out["variants"][key] = r
            print(f"{key:28s} F1={r['f1_macro']:.3f} benignRec={r['benign_recall']:.3f} "
                  f"atkRec={r['attack_recall_macro']:.3f}")

    # C / D / E: gate + type cascade --------------------------------------
    for name, target, type_model in (
            ("C_cascade_tree", y, "tree"),
            ("D_cascade_consolidated", pd.Series(y_cons, index=y.index), "tree"),
            ("E_cascade_mlp", y, "mlp")):
        P, T = [], []
        for tr, te in splits:
            ytr = target.iloc[tr]
            atk = ytr != "benign"
            gate = model_pipeline(DecisionTreeClassifier(max_depth=20, class_weight="balanced",
                                                         random_state=SEED), cols)
            gate.fit(X.iloc[tr], (atk).astype(int))
            if type_model == "tree":
                stage2 = model_pipeline(DecisionTreeClassifier(max_depth=20, class_weight="balanced",
                                                               random_state=SEED), cols)
            else:
                stage2 = model_pipeline(MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=300,
                                                      random_state=SEED), cols)
            stage2.fit(X.iloc[tr][atk.values], ytr[atk])
            g = gate.predict(X.iloc[te])
            pred = np.array(["benign"] * len(g), dtype=object)
            if g.sum():
                pred[g == 1] = stage2.predict(X.iloc[te][g == 1])
            P.append(pred)
            T.append(y.iloc[te].to_numpy())
        r = metrics(np.concatenate(T), np.concatenate(P))
        out["variants"][name] = r
        print(f"{name:28s} F1={r['f1_macro']:.3f} benignRec={r['benign_recall']:.3f} "
              f"atkRec={r['attack_recall_macro']:.3f}")

    # per-class detail of the best variant
    best = max(out["variants"], key=lambda k: out["variants"][k]["f1_macro"])
    out["best"] = best
    out["best_metrics"] = out["variants"][best]
    print(f"\nbest: {best} -> {out['best_metrics']}")

    path = REPORTS / "metrics_p2_multiclass_v2.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print("wrote", path)


if __name__ == "__main__":
    main()
