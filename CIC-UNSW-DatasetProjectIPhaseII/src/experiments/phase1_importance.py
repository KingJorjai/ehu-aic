"""Feature importance of the Phase I tree/RF/MLP on their held-out split.

The models are already trained (`*_full.pkl`). We reconstruct the same 90/10
split used by `train.py --preset l`, then compute:

  * impurity importance for the tree and the random forest;
  * permutation importance (macro-F1) for the tree, RF and MLP.

The result is a prior for the Phase II feature selection: the Phase I columns
are mapped to the 11 Phase II features in `feature_selection.py`.

Usage:
    python src/phase1_importance.py [--sample 5000] [--repeats 5] [--jobs -1]
"""
import argparse
import json
import os
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent.parent
PH1 = PROJECT.parent / "CIC-UNSW-DatasetProjectIPhaseI"
REPORTS = PROJECT / "reports"
FIGS = REPORTS / "figs"
REPORTS.mkdir(parents=True, exist_ok=True)
FIGS.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(PH1 / "src"))
from preprocess import load_data, prepare_features  # noqa: E402


def transformed_names(pipe):
    """Names of the columns seen by the classifier (raw + ratio features)."""
    try:
        names = list(pipe.named_steps["pre"].get_feature_names_out())
        return [str(n).split("__", 1)[-1] for n in names]
    except Exception:
        return []


def top(d, n=15):
    return dict(sorted(d.items(), key=lambda kv: kv[1], reverse=True)[:n])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=5000,
                    help="rows from the Phase I test split used for permutation importance")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--jobs", type=int, default=1,
                    help="parallel jobs; keep 1 for the RF (it is large)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    X, y = load_data()
    Xb, cols = prepare_features(X, with_ratios=False)
    _, Xte, _, yte = train_test_split(
        Xb, y, test_size=0.10, stratify=y, random_state=args.seed)

    if args.sample and args.sample < len(Xte):
        Xs, _, ys, _ = train_test_split(
            Xte, yte, train_size=args.sample, stratify=yte, random_state=args.seed)
    else:
        Xs, ys = Xte, yte

    models = {}
    for name in ("tree", "rf", "mlp"):
        path = PH1 / "models" / f"{name}_full.pkl"
        models[name] = joblib.load(path)

    out = {
        "meta": {
            "n_rows": int(len(Xb)),
            "n_test": int(len(Xte)),
            "n_permutation_rows": int(len(Xs)),
            "n_repeats": int(args.repeats),
            "scoring": "f1_macro",
            "seed": int(args.seed),
            "features_used": list(cols),
        },
        "impurity": {},
        "permutation": {},
    }

    for name, model in models.items():
        print(f"\n{name}: permutation importance on {len(Xs)} rows ...")
        result = permutation_importance(
            model, Xs, ys,
            scoring="f1_macro",
            n_repeats=args.repeats,
            random_state=args.seed,
            n_jobs=args.jobs,
        )
        imp = {str(f): float(v) for f, v in zip(Xs.columns, result.importances_mean)}
        out["permutation"][name] = {
            "mean": top(imp, len(imp)),
            "std": {str(f): float(v) for f, v in zip(Xs.columns, result.importances_std)},
        }
        print("  top:", ", ".join(f"{k}={v:.3f}" for k, v in list(top(imp, 8).items())))

        if name in ("tree", "rf"):
            clf = model.named_steps["clf"]
            names = transformed_names(model)
            values = list(getattr(clf, "feature_importances_", []))
            if len(names) == len(values):
                out["impurity"][name] = {
                    "mean": top({n: float(v) for n, v in zip(names, values)}, len(values))
                }
            else:
                print(f"  warning: {len(names)} names for {len(values)} importances; skipped")

    path = REPORTS / "metrics_p1_importance.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print("\nwrote", path)

    # figure: top-12 permutation importance for each model
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    for ax, name in zip(axes, ("tree", "rf", "mlp")):
        vals = list(out["permutation"][name]["mean"].items())[:12][::-1]
        labels = [k for k, _ in vals]
        scores = [v for _, v in vals]
        ax.barh(labels, scores, color="#5B8DB8")
        ax.set_title(f"Phase I {name.upper()} (permutation)", fontsize=10)
        ax.set_xlabel("drop in macro-F1 when shuffled")
        ax.tick_params(axis="y", labelsize=7)
    fig.tight_layout()
    fig.savefig(FIGS / "p1_importance.png", dpi=160)
    plt.close(fig)
    print("wrote", FIGS / "p1_importance.png")


if __name__ == "__main__":
    main()
