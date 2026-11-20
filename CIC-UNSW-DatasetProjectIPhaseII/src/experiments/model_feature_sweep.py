"""Run every tabular Phase II model on the Phase I feature subsets.

Feature sets are pre-specified from `metrics_p2_feature_selection.json`:
all 11, the recommended 8, top-6/top-8 and the three single-feature removals
that the tree ablation suggested. The models are the binary/multi tree, RF and
MLP used in the report, evaluated with grouped 5-fold CV and several seeds.

Usage:
    python src/model_feature_sweep.py [--cv 5] [--seeds 0 1 2]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent.parent
REPORTS = PROJECT / "reports"
FIGS = REPORTS / "figs"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from preprocess2 import load_phase2, prepare_features, model_pipeline  # noqa: E402
from train2 import eval_cv  # noqa: E402

RF_CFG = dict(n_estimators=200, max_depth=30, min_samples_leaf=4,
              max_features=0.3, class_weight="balanced",
              random_state=0, n_jobs=-1)


def build_models(task):
    if task == "binary":
        return {
            "tree": DecisionTreeClassifier(max_depth=20, class_weight="balanced",
                                           random_state=0),
            "rf": RandomForestClassifier(**RF_CFG),
            "mlp": MLPClassifier(hidden_layer_sizes=(100,), max_iter=300,
                                 random_state=0),
        }
    return {
        "tree": DecisionTreeClassifier(max_depth=20, class_weight="balanced",
                                       random_state=0),
        "rf": RandomForestClassifier(**RF_CFG),
        "mlp": MLPClassifier(hidden_layer_sizes=(100,), max_iter=300,
                             random_state=0),
    }


def run_set(X, y, groups, features, task, cv, seeds):
    out = {}
    for name, clf in build_models(task).items():
        scores = []
        t0 = time.time()
        for seed in seeds:
            pipe = model_pipeline(clf, features)
            metrics, _ = eval_cv(pipe, X[features], y, cv, seed, groups=groups)
            scores.append(float(metrics["f1_macro"]))
        out[name] = {
            "mean": float(np.mean(scores)),
            "sd": float(np.std(scores)),
            "scores": scores,
            "seconds": round(time.time() - t0, 1),
        }
        print(f"  {task:6s} {name:4s} mean={out[name]['mean']:.4f} "
              f"sd={out[name]['sd']:.4f} ({out[name]['seconds']:.1f}s)")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv", type=int, default=5)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()

    prior = json.load(open(REPORTS / "metrics_p2_feature_selection.json"))
    order = prior["phase1_order"]
    all11 = ["proto"] + order
    feature_sets = {
        "all_11": all11,
        "top_7": prior["recommended"]["features"],
        "top_6": ["proto"] + order[:6],
        "top_8": ["proto"] + order[:8],
        "without_bytes_per_s": [f for f in all11 if f != "bytes_per_s"],
        "without_pkts": [f for f in all11 if f != "pkts"],
        "without_duration": [f for f in all11 if f != "duration"],
    }

    df = load_phase2(PROJECT / "phase2_flows_multi.csv")
    X, y_multi, cols = prepare_features(df, "label")
    y_bin = (y_multi != "benign").astype(int)
    groups = pd.util.hash_pandas_object(X, index=False).values

    results = {}
    for label, features in feature_sets.items():
        print(f"\n=== {label} ({len(features)} features) ===")
        results[label] = {
            "features": features,
            "binary": run_set(X, y_bin, groups, features, "binary",
                              args.cv, args.seeds),
            "multi": run_set(X, y_multi, groups, features, "multi",
                             args.cv, args.seeds),
        }

    base = results["all_11"]
    summary = {}
    for label, rec in results.items():
        summary[label] = {
            "n_features": len(rec["features"]),
            "binary_tree_delta": round(rec["binary"]["tree"]["mean"]
                                       - base["binary"]["tree"]["mean"], 4),
            "binary_mlp_delta": round(rec["binary"]["mlp"]["mean"]
                                      - base["binary"]["mlp"]["mean"], 4),
            "multi_tree_delta": round(rec["multi"]["tree"]["mean"]
                                      - base["multi"]["tree"]["mean"], 4),
            "multi_mlp_delta": round(rec["multi"]["mlp"]["mean"]
                                     - base["multi"]["mlp"]["mean"], 4),
        }

    out = {
        "protocol": {
            "cv": args.cv,
            "seeds": args.seeds,
            "scoring": "pooled macro-F1",
            "models": "tree depth 20, RF 200, MLP (100)",
            "note": "Feature sets are pre-specified from Phase I importance; "
                    "no search over all 2^11 subsets.",
        },
        "feature_sets": feature_sets,
        "results": results,
        "summary": summary,
    }
    path = REPORTS / "metrics_p2_model_feature_sweep.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print("\nwrote", path)
    print("\nsummary (deltas vs all_11):")
    for label, s in summary.items():
        print(f"  {label:22s} n={s['n_features']:2d} "
              f"bin_tree={s['binary_tree_delta']:+.4f} "
              f"bin_mlp={s['binary_mlp_delta']:+.4f} "
              f"multi_tree={s['multi_tree_delta']:+.4f} "
              f"multi_mlp={s['multi_mlp_delta']:+.4f}")

    # figure: one panel per task, bars for the three models
    labels = list(feature_sets)
    models = ("tree", "rf", "mlp")
    colors = {"tree": "#1B3A5B", "rf": "#5B8DB8", "mlp": "#E8A33D"}
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    x = np.arange(len(labels))
    width = 0.26
    for ax, task in zip(axes, ("binary", "multi")):
        for i, model in enumerate(models):
            vals = [results[l][task][model]["mean"] for l in labels]
            ax.bar(x + (i - 1) * width, vals, width, label=model,
                   color=colors[model])
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=7)
        ax.set_ylabel("pooled macro-F1")
        ax.set_title(f"{task} - feature-set sweep")
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGS / "p2_model_feature_sweep.png", dpi=160)
    plt.close(fig)
    print("wrote", FIGS / "p2_model_feature_sweep.png")


if __name__ == "__main__":
    main()
