"""Learning curve against distinct behaviours per class.

Question: how many distinct behaviours of a given class must a model see before
it can name that class? We subsample the SIGNATURES (not the rows) in the
training part of each grouped fold and test on the full fold, so the metric is
comparable with the published 0.497 and the curve isolates variety from volume.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

HERE = Path(__file__).resolve().parent
BASE = HERE.parent.parent
REPORTS = BASE / "reports"
FIGS = REPORTS / "figs"
FIGS.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from preprocess2 import load_phase2, prepare_features, model_pipeline  # noqa: E402

K_GRID = [1, 2, 3, 5, 10, 20, 50, 100, 200]
SEEDS = (0, 1, 2)
CEILING = 7.0 / 9.0  # two classes keep one case each, so a perfect model tops out at 7/9
FULL = 0.497


def run_one_seed(X, y, sig, cols, seed):
    # signature-level protocol: one case per distinct behaviour, so the folds
    # are balanced across classes and the curve answers "how many distinct
    # behaviours per class do you need to name a new one?"
    frame = pd.DataFrame(X); frame["_y"] = y.values; frame["_sig"] = sig
    majority = (frame.groupby("_sig")["_y"]
                .agg(lambda s: s.value_counts().sort_values(ascending=False).index[0]))
    ded = frame.drop_duplicates("_sig").set_index("_sig")
    Xd, yd = ded[cols].reset_index(drop=True), majority.reindex(ded.index).reset_index(drop=True)
    sigd = np.asarray(ded.index)
    splits = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
                  .split(Xd, yd))
    out = []
    for k in K_GRID + [None]:   # None == all signatures
        P, T = [], []
        n_sig = []
        for tr, te in splits:
            rng = np.random.default_rng(seed)
            kept = set()
            for cls in sorted(yd.unique()):
                tr_sig = sigd[tr][yd.iloc[tr].to_numpy() == cls]
                if k is None:
                    chosen = tr_sig
                else:
                    n = min(k, len(tr_sig))
                    chosen = rng.choice(tr_sig, size=n, replace=False)
                kept.update(chosen.tolist())
            tr_mask = np.isin(sigd[tr], list(kept))
            tr_idx = np.asarray(tr)[tr_mask]
            pipe = model_pipeline(DecisionTreeClassifier(max_depth=20,
                                                         class_weight="balanced",
                                                         random_state=seed), cols)
            pipe.fit(Xd.iloc[tr_idx], yd.iloc[tr_idx])
            P.append(pipe.predict(Xd.iloc[te]))
            T.append(yd.iloc[te].to_numpy())
            n_sig.append(len(kept))
        P, T = np.concatenate(P), np.concatenate(T)
        out.append({"k": "all" if k is None else k,
                    "signatures_mean": float(np.mean(n_sig)),
                    "rows_mean": float(len(Xd)),
                    "f1_macro": float(f1_score(T, P, average="macro", zero_division=0))})
    return out


def main():
    df = load_phase2(BASE / "phase2_flows_multi_ext.csv")
    X, y, cols = prepare_features(df, "label")
    sig = pd.util.hash_pandas_object(X[[c for c in X.columns if c in
                                         open(BASE / "features.txt").read().split()]],
                                     index=False).values

    per_seed = [run_one_seed(X, y, sig, cols, s) for s in SEEDS]
    # aggregate per k
    keys = [r["k"] for r in per_seed[0]]
    curve = []
    for ki, k in enumerate(keys):
        fs = [per_seed[s][ki]["f1_macro"] for s in range(len(SEEDS))]
        curve.append({"k": k,
                      "signatures_mean": float(np.mean([per_seed[s][ki]["signatures_mean"]
                                                        for s in range(len(SEEDS))])),
                      "rows_mean": float(np.mean([per_seed[s][ki]["rows_mean"]
                                                  for s in range(len(SEEDS))])),
                      "f1_macro_mean": float(np.mean(fs)),
                      "f1_macro_sd": float(np.std(fs)),
                      "f1_per_seed": [round(f, 4) for f in fs]})
    assert max(c["f1_macro_mean"] for c in curve) > 0.4, "curve below sanity floor"

    out = {"n_rows": int(len(X)), "n_signatures": int(pd.Series(sig).nunique()),
           "seeds": list(SEEDS), "ceiling": CEILING, "full": FULL, "curve": curve}
    path = REPORTS / "metrics_p2_learning_curve.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=2)

    for c in curve:
        print(f"k={str(c['k']):>4s}  sigs={c['signatures_mean']:6.0f}  "
              f"rows={c['rows_mean']:7.0f}  F1={c['f1_macro_mean']:.3f} "
              f"+-{c['f1_macro_sd']:.3f}")

    # figure
    xs = [c["signatures_mean"] for c in curve if c["k"] != "all"]
    ys = [c["f1_macro_mean"] for c in curve if c["k"] != "all"]
    es = [c["f1_macro_sd"] for c in curve if c["k"] != "all"]
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    ax.errorbar(xs, ys, yerr=es, marker="o", capsize=3, lw=1.2, color="#2b6cb0")
    ax.axhline(CEILING, ls="--", lw=1.1, color="#c53030")
    ax.text(xs[0], CEILING + 0.02, f"structural ceiling {CEILING:.3f}",
            ha="left", va="bottom", color="#c53030", fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("distinct behaviours per class (mean over classes)")
    ax.set_ylabel("macro-F1, row-level grouped")
    ax.set_ylim(0, 1.0)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    out_fig = FIGS / "p2_learning_curve.png"
    fig.savefig(out_fig, dpi=150); plt.close(fig)
    print("wrote", path, "and", out_fig)


if __name__ == "__main__":
    main()
