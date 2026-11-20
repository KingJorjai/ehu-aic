"""Per-source aggregate features and a seeded, protocol-fixed comparison.

The 11 features describe one flow in isolation. A flood is a property of a
source, so four aggregates over a 60 s window per source are added: how many
flows it opens, how many destinations and ports it touches and how many of its
flows are SYN-only. src_ip is present in the extractor output and is dropped
only in the final dataset, so nothing leaks into the delivered features.

Protocol: grouped 5-fold over the hash of the original 11 features, stratified
by the ORIGINAL labels (the protocol of every other experiment in the project),
repeated over five seeds. The multi-class target may be the consolidated
(majority-per-signature) label; if so, the stratification still uses the
original labels, so the folds are identical across variants and the comparison
is paired.
"""
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.tree import DecisionTreeClassifier

HERE = Path(__file__).resolve().parent
BASE = HERE.parent.parent
REPORTS = BASE / "reports"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from preprocess2 import prepare_features, model_pipeline  # noqa: E402

BASE_FEATURES = ["proto", "duration", "pkts", "bytes", "bytes_per_s", "pkts_per_s",
                 "fwd_byte_share", "mean_pkt_size", "mean_iat", "std_iat", "syn_only_frac"]
NEW_FEATURES = ["src_flows_60s", "src_dst_hosts_60s", "src_dst_ports_60s", "src_syn_share_60s"]
WINDOW = 60.0
SEEDS = (0, 1, 2, 3, 4)


def build_dataset():
    files = sorted(glob.glob(str(BASE / "data" / "*.flows_features.csv")))
    frames = []
    for f in files:
        d = pd.read_csv(f)
        if "label" not in d.columns:
            d["label"] = "benign"
        d["label"] = d["label"].fillna("benign")
        d["_capture"] = os.path.basename(f).split(".")[0]
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)

    out = []
    for cap, g in df.groupby("_capture"):
        g = g.sort_values("t_start").reset_index(drop=True)
        t = g["t_start"].to_numpy(dtype=float)
        src = g["src_ip"].to_numpy()
        dst = g["dst_ip"].to_numpy()
        dport = g["dst_port"].to_numpy()
        syn = g["syn_only_frac"].to_numpy() > 0.5
        n = len(g)
        f_cnt = np.zeros(n); f_host = np.zeros(n); f_port = np.zeros(n); f_syn = np.zeros(n)
        lo = 0
        for i in range(n):
            while t[i] - t[lo] > WINDOW:
                lo += 1
            sel = slice(lo, i + 1)
            same = src[sel] == src[i]
            f_cnt[i] = same.sum()
            f_host[i] = len(set(dst[sel][same]))
            f_port[i] = len(set(dport[sel][same]))
            f_syn[i] = syn[sel][same].mean() if same.any() else 0.0
        g["src_flows_60s"] = f_cnt
        g["src_dst_hosts_60s"] = f_host
        g["src_dst_ports_60s"] = f_port
        g["src_syn_share_60s"] = f_syn
        out.append(g)
    return pd.concat(out, ignore_index=True)


def consolidate(y, sig):
    frame = pd.DataFrame({"y": np.asarray(y), "sig": np.asarray(sig)})
    counts = frame.groupby(["sig", "y"]).size().reset_index(name="n")
    counts = counts.sort_values(["sig", "n", "y"], ascending=[True, False, True])
    return counts.drop_duplicates("sig").set_index("sig")["y"].reindex(pd.Series(sig)).to_numpy()


def run_cv(clf_factory, X, y_strat, y_target, cols, seeds=SEEDS):
    """Grouped CV; folds stratified by y_strat, scored against y_target."""
    sig = pd.util.hash_pandas_object(X[BASE_FEATURES], index=False).values
    scores, brec = [], []
    for seed in seeds:
        splits = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
                      .split(X, y_strat, sig))
        P, T = [], []
        for tr, te in splits:
            pipe = model_pipeline(clf_factory(), cols)
            pipe.fit(X.iloc[tr][cols], y_target.iloc[tr])
            P.append(pipe.predict(X.iloc[te][cols]))
            T.append(y_target.iloc[te].to_numpy())
        P, T = np.concatenate(P), np.concatenate(T)
        scores.append(float(f1_score(T, P, average="macro", zero_division=0)))
        brec.append(float(recall_score(np.asarray(T) == "benign", np.asarray(P) == "benign",
                                       zero_division=1)) if "benign" in set(T) else None)
    return {"f1_macro_mean": float(np.mean(scores)), "f1_macro_sd": float(np.std(scores)),
            "f1_per_seed": [round(s, 4) for s in scores],
            "benign_recall_mean": None if brec[0] is None else float(np.mean(brec))}


def main():
    df = build_dataset()
    df["label_bin"] = (df["label"] != "benign").astype(int)
    tree = lambda: DecisionTreeClassifier(max_depth=20, class_weight="balanced", random_state=0)

    X, y_bin, _ = prepare_features(df, "label_bin")
    Xm, y_multi, _ = prepare_features(df, "label")
    sig = pd.util.hash_pandas_object(X[BASE_FEATURES], index=False).values
    y_cons = pd.Series(consolidate(y_multi, sig), index=y_multi.index)

    out = {"n_rows": int(len(df)), "window_s": WINDOW, "seeds": list(SEEDS),
           "protocol": "grouped 5-fold by 11-feature signature hash, "
                       "stratified by original labels, 5 seeds",
           "rows_changed_by_consolidation_pct": float(100 * (y_cons != y_multi).mean())}

    combos = [
        ("binary_11", X, y_bin, y_bin, BASE_FEATURES),
        ("binary_11_plus_origin", X, y_bin, y_bin, BASE_FEATURES + NEW_FEATURES),
        ("multi_11", Xm, y_multi, y_multi, BASE_FEATURES),
        ("multi_11_consolidated", Xm, y_multi, y_cons, BASE_FEATURES),
        ("multi_11_consolidated_origin", Xm, y_multi, y_cons, BASE_FEATURES + NEW_FEATURES),
    ]
    for name, XX, ystr, ytar, cols in combos:
        r = run_cv(tree, XX, ystr, ytar, cols)
        out[name] = r
        print(f"{name:32s} F1={r['f1_macro_mean']:.3f} +-{r['f1_macro_sd']:.3f} "
              f"benignRec={r['benign_recall_mean']}")

    out["delta_binary"] = round(out["binary_11_plus_origin"]["f1_macro_mean"]
                                - out["binary_11"]["f1_macro_mean"], 4)
    out["delta_multi"] = round(out["multi_11_consolidated_origin"]["f1_macro_mean"]
                               - out["multi_11_consolidated"]["f1_macro_mean"], 4)
    out["accepted"] = bool(out["delta_binary"] >= -0.005 and out["delta_multi"] > 0.01)
    print("accepted:", out["accepted"], "deltas:", out["delta_binary"], out["delta_multi"])

    path = REPORTS / "metrics_p2_origin_features.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print("wrote", path)


if __name__ == "__main__":
    main()
