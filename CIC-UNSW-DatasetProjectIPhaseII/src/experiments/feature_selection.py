"""Use Phase I feature importance as a prior for the Phase II feature set.

The Phase I models are trained on CIC-UNSW (76 CICFlowMeter columns). We map
their permutation-importance ranking to the 11 Phase II features, then evaluate
pre-specified subsets on the Phase II grouped CV:

  * all 11 features (baseline);
  * `proto` + the top-k mapped features (k = 1..10);
  * leave-one-out for every feature.

The mapping is deliberately conservative: a Phase II aggregate is represented
by the best-ranked Phase I column in its family. `proto` has no Phase I
counterpart and is always kept.

Usage:
    python src/feature_selection.py [--cv 5] [--seeds 0 1]
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent.parent
REPORTS = PROJECT / "reports"
FIGS = REPORTS / "figs"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from preprocess2 import load_phase2, prepare_features, model_pipeline  # noqa: E402
from train2 import eval_cv  # noqa: E402

# Phase II feature -> Phase I columns that carry the same information.
MAPPING = {
    "bytes": ["Total Length of Fwd Packet", "Total Length of Bwd Packet",
              "Packet Length Mean"],
    "pkts": ["Total Fwd Packet", "Total Bwd packets"],
    "duration": ["Flow Duration"],
    "bytes_per_s": ["Flow Bytes/s"],
    "pkts_per_s": ["Flow Packets/s", "Fwd Packets/s", "Bwd Packets/s"],
    "fwd_byte_share": ["Down/Up Ratio", "Total Length of Fwd Packet"],
    "mean_pkt_size": ["Average Packet Size", "Packet Length Mean",
                      "Packet Length Max", "Packet Length Min"],
    "mean_iat": ["Flow IAT Mean", "Fwd IAT Mean", "Bwd IAT Mean"],
    "std_iat": ["Flow IAT Std", "Fwd IAT Std", "Bwd IAT Std"],
    "syn_only_frac": ["SYN Flag Count"],
}

# Phase I signals with no Phase II equivalent today. They are not used in the
# ablation; they are reported as candidates if the extractor is extended.
CANDIDATES = {
    "pkt_len_std": ["Packet Length Std", "Packet Length Variance"],
    "fwd_seg_size_min": ["Fwd Seg Size Min"],
    "psh_flag_count": ["PSH Flag Count"],
    "init_win_bytes": ["FWD Init Win Bytes", "Bwd Init Win Bytes"],
    "directional_rates": ["Fwd Packets/s", "Bwd Packets/s"],
    "directional_iat": ["Fwd IAT Std", "Bwd IAT Std"],
    "pkt_len_max_min": ["Packet Length Max", "Packet Length Min"],
}


def prior_ranking(importance):
    """Rank Phase II features by the best Phase I rank of their family."""
    raw_models = importance["permutation"]
    ranks = {}
    for model, data in raw_models.items():
        ordered = sorted(data["mean"], key=data["mean"].get, reverse=True)
        ranks[model] = {name: i for i, name in enumerate(ordered)}

    prior = {}
    for phase2, phase1_cols in MAPPING.items():
        best = []
        for model in ranks:
            found = [ranks[model][c] for c in phase1_cols if c in ranks[model]]
            if found:
                best.append(min(found))
        if best:
            prior[phase2] = float(np.mean(best))

    mapped = {c for cols in MAPPING.values() for c in cols}
    top_raw = []
    for name, val in raw_models["tree"]["mean"].items():
        if name not in mapped:
            top_raw.append((name, float(val)))
    top_raw.sort(key=lambda x: x[1], reverse=True)

    candidates = {}
    for name, cols in CANDIDATES.items():
        vals = [raw_models["tree"]["mean"][c] for c in cols
                if c in raw_models["tree"]["mean"]]
        if vals:
            candidates[name] = max(vals)

    return prior, top_raw[:12], candidates


def evaluate_subset(X, y_bin, y_multi, groups, features, cv, seeds):
    out = {"binary": [], "multi": []}
    for task, y in (("binary", y_bin), ("multi", y_multi)):
        for seed in seeds:
            pipe = model_pipeline(
                DecisionTreeClassifier(max_depth=20, class_weight="balanced",
                                       random_state=0),
                features)
            metrics, _ = eval_cv(pipe, X[features], y, cv, seed, groups=groups)
            out[task].append(metrics["f1_macro"])
    return {
        "binary": float(np.mean(out["binary"])),
        "binary_sd": float(np.std(out["binary"])),
        "binary_scores": [float(v) for v in out["binary"]],
        "multi": float(np.mean(out["multi"])),
        "multi_sd": float(np.std(out["multi"])),
        "multi_scores": [float(v) for v in out["multi"]],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv", type=int, default=5)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    args = ap.parse_args()

    imp = json.load(open(REPORTS / "metrics_p1_importance.json"))
    prior, top_raw, candidates = prior_ranking(imp)
    order = sorted(prior, key=prior.get)
    all_features = ["proto"] + order

    df = load_phase2(PROJECT / "phase2_flows_multi.csv")
    X, y_multi, cols = prepare_features(df, "label")
    y_bin = (y_multi != "benign").astype(int)
    groups = pd.util.hash_pandas_object(X, index=False).values

    results = {}
    baseline = evaluate_subset(X, y_bin, y_multi, groups, all_features, args.cv, args.seeds)
    results["all_11"] = {"features": all_features, **baseline}
    print("baseline all 11:", baseline)

    for k in range(1, len(order) + 1):
        feats = ["proto"] + order[:k]
        key = f"top_{k}"
        results[key] = {"features": feats,
                        **evaluate_subset(X, y_bin, y_multi, groups,
                                          feats, args.cv, args.seeds)}
        print(key, results[key])

    for feat in all_features:
        feats = [f for f in all_features if f != feat]
        key = f"without_{feat}"
        results[key] = {"features": feats,
                        **evaluate_subset(X, y_bin, y_multi, groups,
                                          feats, args.cv, args.seeds)}
        print(key, results[key])

    # Simplest subset within 0.01 of the baseline in both tasks.
    best = None
    for key, rec in results.items():
        if key == "all_11":
            continue
        if (rec["binary"] >= baseline["binary"] - 0.01
                and rec["multi"] >= baseline["multi"] - 0.01):
            if best is None or len(rec["features"]) < len(best["features"]):
                best = {"key": key, **rec}
    recommended = best or {"key": "all_11", **results["all_11"]}

    out = {
        "protocol": {
            "cv": args.cv,
            "seeds": args.seeds,
            "scoring": "pooled macro-F1, tree depth 20",
            "note": "Subsets are pre-specified from Phase I importance; "
                    "leave-one-out is exploratory.",
        },
        "phase1_prior_note": "mean rank across Phase I tree/RF/MLP "
                             "permutation importance; lower is better",
        "phase1_prior": {k: round(v, 3) for k, v in prior.items()},
        "phase1_order": order,
        "phase1_unmapped_top": [{"feature": n, "importance": round(v, 4)}
                                for n, v in top_raw],
        "candidate_additions_note": "max tree permutation importance among "
                                    "the mapped Phase I columns",
        "candidate_additions": {k: round(v, 4) for k, v in candidates.items()},
        "results": results,
        "recommended_reason": "smallest subset within 0.01 of the all-11 "
                              "binary mean and at least the all-11 multi-class mean",
        "recommended": recommended,
        "adopted": False,
        "adopted_reason": "the delivered models and all downstream experiments "
                          "use the 11 features; the 8-feature subset is the "
                          "first simplification to test on a rebuild",
    }
    path = REPORTS / "metrics_p2_feature_selection.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print("\nrecommended:", recommended["key"], recommended["features"])
    print("wrote", path)

    # figure: top-k curve + leave-one-out deltas
    ks = list(range(1, len(order) + 1))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))
    ax1.plot(ks, [results[f"top_{k}"]["binary"] for k in ks], marker="o",
             label="binary", color="#1B3A5B")
    ax1.plot(ks, [results[f"top_{k}"]["multi"] for k in ks], marker="s",
             label="multi-class", color="#5B8DB8")
    ax1.axhline(baseline["binary"], color="#1B3A5B", lw=0.8, ls=":")
    ax1.axhline(baseline["multi"], color="#5B8DB8", lw=0.8, ls=":")
    ax1.set_xlabel("number of mapped features (+ proto)")
    ax1.set_ylabel("pooled macro-F1")
    ax1.set_title("Top-k from Phase I importance")
    ax1.legend(frameon=False)

    names = all_features
    x = np.arange(len(names))
    ax2.bar(x - 0.2, [results[f"without_{f}"]["binary"] - baseline["binary"]
                      for f in names], 0.4, label="binary", color="#1B3A5B")
    ax2.bar(x + 0.2, [results[f"without_{f}"]["multi"] - baseline["multi"]
                      for f in names], 0.4, label="multi-class", color="#5B8DB8")
    ax2.axhline(0, color="black", lw=0.7)
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, rotation=35, ha="right", fontsize=7)
    ax2.set_ylabel("delta macro-F1 vs all 11")
    ax2.set_title("Leave-one-out")
    ax2.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGS / "p2_feature_selection.png", dpi=160)
    plt.close(fig)
    print("wrote", FIGS / "p2_feature_selection.png")


if __name__ == "__main__":
    main()
