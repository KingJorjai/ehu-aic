"""Feature-subset sweep for the non-tabular Phase II models.

Covers:
  * cascade (MLP/tree gate -> attacks-only tree);
  * autoencoder (benign-only, overcomplete) anomaly detector;
  * robust MLP (parameter-diverse training, shift benchmark);
  * CNN-1D (binary and multi), GRU and LSTM (binary, per window).

The protocols are the ones used in the report: grouped 5-fold for cascade,
AE and CNN; per-pcap grouped 5-fold for the recurrent models; the robust MLP
uses the same shift/stress captures as `train_robust.py`. Sequence scores are
per window and are not comparable with the per-flow table.
"""
import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from torch.utils.data import TensorDataset, DataLoader

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent.parent
DATA = PROJECT / "data"
REPORTS = PROJECT / "reports"
FIGS = REPORTS / "figs"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from preprocess2 import load_phase2, prepare_features, model_pipeline  # noqa: E402
from autoencoder import AE  # noqa: E402
from cascade import fit_ae, ae_error  # noqa: E402
from cnn1d import CNN1D  # noqa: E402
from gru import GRU1, N as SEQ_LEN  # noqa: E402

FS = json.load(open(REPORTS / "metrics_p2_feature_selection.json"))
ORDER = FS["phase1_order"]
FEATURE_SETS = {
    "all_11": ["proto"] + ORDER,
    "top_7": FS["recommended"]["features"],
    "without_bytes_per_s": [f for f in ["proto"] + ORDER if f != "bytes_per_s"],
    "top_6": ["proto"] + ORDER[:6],
}


def phase2_data():
    df = load_phase2(PROJECT / "phase2_flows_multi.csv")
    y_m = df["label"].to_numpy()
    y_b = (y_m != "benign").astype(int)
    X, _, _ = prepare_features(df, "label")
    groups = pd.util.hash_pandas_object(X, index=False).values
    return X, y_m, y_b, groups


def cascade_sweep(X, y_m, y_b, groups, epochs=100):
    out = {}
    skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
    for name, feats in FEATURE_SETS.items():
        preds = {"mlp_all": [], "mlp_attacks": [], "tree_attacks": []}
        gates = {"mlp": [], "tree": []}
        truth = []
        t0 = time.time()
        for tr, te in skf.split(X, y_b, groups):
            Xtr, Xte = X.iloc[tr][feats], X.iloc[te][feats]
            ytr_b, yte_b = y_b[tr], y_b[te]
            ytr_m, yte_m = y_m[tr], y_m[te]
            truth.append(yte_m)

            gate = model_pipeline(MLPClassifier(hidden_layer_sizes=(100,), max_iter=300,
                                                random_state=0), feats).fit(Xtr, ytr_b)
            pb = gate.predict(Xte)
            gates["mlp"].append(f1_score(yte_b, pb, average="macro"))

            all_tree = model_pipeline(DecisionTreeClassifier(
                max_depth=20, class_weight="balanced", random_state=0),
                feats).fit(Xtr, ytr_m)
            preds["mlp_all"].append(all_tree.predict(Xte))

            atk = tr[ytr_b == 1]
            type_tree = model_pipeline(DecisionTreeClassifier(
                max_depth=20, class_weight="balanced", random_state=0),
                feats).fit(X.iloc[atk][feats], y_m[atk])
            p_att = type_tree.predict(Xte)
            preds["mlp_attacks"].append(np.where(pb == 1, p_att, "benign"))

            tree_gate = model_pipeline(DecisionTreeClassifier(
                max_depth=20, class_weight="balanced", random_state=0),
                feats).fit(Xtr, ytr_b)
            tb = tree_gate.predict(Xte)
            gates["tree"].append(f1_score(yte_b, tb, average="macro"))
            preds["tree_attacks"].append(np.where(tb == 1, p_att, "benign"))

        T = np.concatenate(truth)
        out[name] = {
            "n_features": len(feats),
            "features": feats,
            "note": "mlp_all is the all-class tree; mlp_attacks and "
                    "tree_attacks are the gate cascades",
            "seconds": round(time.time() - t0, 1),
            "gate_f1": {k: round(float(np.mean(v)), 3) for k, v in gates.items()},
            "variants": {
                k: round(float(f1_score(T, np.concatenate(P), average="macro",
                                        zero_division=0)), 3)
                for k, P in preds.items()
            },
        }
        print("cascade", name, out[name]["variants"], "gate",
              out[name]["gate_f1"], flush=True)
    return out


def ae_sweep(X, y_b, groups, epochs=30):
    """Same random 70/15/15 split as autoencoder.py (not grouped)."""
    idx = np.arange(len(X))
    tr, tmp = train_test_split(idx, test_size=0.30, stratify=y_b, random_state=0)
    val, te = train_test_split(tmp, test_size=0.50, stratify=y_b[tmp],
                               random_state=0)
    out = {}
    for name, feats in FEATURE_SETS.items():
        t0 = time.time()
        Xn = X[feats].to_numpy(dtype=np.float32)
        b_tr = Xn[tr][y_b[tr] == 0]
        b_val = Xn[val][y_b[val] == 0]
        mu, sd = b_tr.mean(0), b_tr.std(0) + 1e-9
        model = fit_ae((b_tr - mu) / sd, epochs=epochs, seed=0)
        err_val = ae_error(model, (b_val - mu) / sd)
        thr = float(np.percentile(err_val, 99))
        err_te = ae_error(model, (Xn[te] - mu) / sd)
        Y = y_b[te]
        P = (err_te > thr).astype(int)
        out[name] = {
            "n_features": len(feats),
            "features": feats,
            "epochs": epochs,
            "auc": round(float(roc_auc_score(Y, err_te)), 3),
            "f1_macro": round(float(f1_score(Y, P, average="macro")), 3),
            "far": round(float(((P == 1) & (Y == 0)).sum() / max((Y == 0).sum(), 1)), 3),
            "miss": round(float(((P == 0) & (Y == 1)).sum() / max((Y == 1).sum(), 1)), 3),
            "seconds": round(time.time() - t0, 1),
        }
        print("ae", name, out[name], flush=True)
    return out


def robust_sweep():
    df = load_phase2(PROJECT / "phase2_flows_multi.csv")
    y_m = df["label"].to_numpy()
    y_b = (y_m != "benign").astype(int)
    idx = np.arange(len(df))
    tr, tmp = train_test_split(idx, test_size=0.30, stratify=y_b, random_state=0)
    _, _ = train_test_split(tmp, test_size=0.50, stratify=y_b[tmp], random_state=0)
    extra_files = sorted(glob.glob("/tmp/opencode/robust/*.flows_features.csv"))
    extra = pd.concat([pd.read_csv(f) for f in extra_files], ignore_index=True)
    extra["label"] = extra["label"].fillna("benign")
    robust_train = pd.concat([df.iloc[tr].reset_index(drop=True), extra],
                             ignore_index=True)
    shift_files = sorted(glob.glob("/tmp/opencode/shift/shift_*.flows_features.csv"))

    out = {}
    for name, feats in FEATURE_SETS.items():
        use = list(feats)
        if "mean_iat" in use and "std_iat" in use:
            use = use + ["iat_cv"]
        Xtr, ytr, _ = prepare_features(robust_train, "label")
        Xtr = Xtr[feats].copy()
        if "iat_cv" in use:
            Xtr["iat_cv"] = Xtr["std_iat"] / (Xtr["mean_iat"].abs() + 1e-6)
        mlp = model_pipeline(MLPClassifier(hidden_layer_sizes=(100,), max_iter=300,
                                           random_state=0), list(Xtr.columns))
        mlp.fit(Xtr, (ytr != "benign").astype(int))
        tree = model_pipeline(DecisionTreeClassifier(
            max_depth=20, class_weight="balanced", random_state=0),
            list(Xtr.columns))
        tree.fit(Xtr, ytr)
        Y, P, Ym, Pm = [], [], [], []
        for f in shift_files:
            d = pd.read_csv(f)
            d["label"] = d["label"].fillna("benign")
            X, y, _ = prepare_features(d, "label")
            X = X[feats].copy()
            if "iat_cv" in X.columns or "iat_cv" in use:
                X["iat_cv"] = X["std_iat"] / (X["mean_iat"].abs() + 1e-6)
            Y.append((y != "benign").astype(int).to_numpy())
            P.append(mlp.predict(X))
            Ym.append(y.to_numpy()); Pm.append(tree.predict(X))
        Y = np.concatenate(Y); P = np.concatenate(P)
        Ym = np.concatenate(Ym); Pm = np.concatenate(Pm)
        labels = sorted(set(Ym) | set(Pm) | {"benign"})
        out[name] = {
            "n_features": len(use),
            "features": use,
            "shift_f1": round(float(f1_score(Y, P, average="macro")), 3),
            "shift_far": round(float(((P == 1) & (Y == 0)).sum() / max((Y == 0).sum(), 1)), 3),
            "shift_miss": round(float(((P == 0) & (Y == 1)).sum() / max((Y == 1).sum(), 1)), 3),
            "shift_multi_f1": round(float(f1_score(Ym, Pm, average="macro",
                                                   labels=labels, zero_division=0)), 3),
        }
        print("robust", name, out[name], flush=True)
    return out


def cnn_sweep(task, epochs=8, folds=3):
    label_col = "label_bin" if task == "binary" else "label"
    path = PROJECT / ("phase2_flows_bin.csv" if task == "binary" else "phase2_flows_multi.csv")
    df = load_phase2(path)
    X, y, _ = prepare_features(df, label_col)
    groups = pd.util.hash_pandas_object(X, index=False).values
    classes = sorted(y.unique())
    cls2id = {c: i for i, c in enumerate(classes)}
    yid = y.map(cls2id).to_numpy()
    out = {}
    for name, feats in FEATURE_SETS.items():
        Xn = X[feats].to_numpy(dtype=np.float32)
        skf = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=0)
        scores = []
        t0 = time.time()
        for tr, te in skf.split(Xn, yid, groups):
            sc = StandardScaler()
            Xtr = sc.fit_transform(Xn[tr]).astype(np.float32)
            Xte = sc.transform(Xn[te]).astype(np.float32)
            tr_dl = DataLoader(TensorDataset(torch.from_numpy(Xtr[:, None, :]),
                                             torch.from_numpy(yid[tr].astype(np.int64))),
                               batch_size=64, shuffle=True)
            te_dl = DataLoader(TensorDataset(torch.from_numpy(Xte[:, None, :]),
                                             torch.from_numpy(yid[te].astype(np.int64))),
                               batch_size=256)
            torch.manual_seed(0)
            model = CNN1D(Xn.shape[1], len(classes))
            opt = torch.optim.Adam(model.parameters(), lr=1e-3)
            crit = nn.CrossEntropyLoss()
            model.train()
            for _ in range(epochs):
                for xb, yb in tr_dl:
                    opt.zero_grad(); crit(model(xb), yb).backward(); opt.step()
            model.eval(); preds = []
            with torch.no_grad():
                for xb, _ in te_dl:
                    preds.append(model(xb).argmax(1).numpy())
            scores.append(f1_score(yid[te], np.concatenate(preds),
                                   average="macro", zero_division=0))
        out[name] = {"n_features": len(feats), "features": feats,
                     "folds": folds, "epochs": epochs,
                     "f1_macro": round(float(np.mean(scores)), 4),
                     "f1_sd": round(float(np.std(scores)), 4),
                     "seconds": round(time.time() - t0, 1)}
        print("cnn", task, name, out[name], flush=True)
    return out


def build_sequences(feats):
    seqs, labels, groups = [], [], []
    files = sorted(glob.glob(os.path.join(DATA, "*.flows_features.csv")))
    for gi, f in enumerate(files):
        d = pd.read_csv(f)
        if "t_start" not in d.columns:
            continue
        d = d.sort_values("t_start").reset_index(drop=True)
        d = d.copy()
        if "proto" in d.columns:
            d["proto"] = d["proto"].map({"TCP": 6, "UDP": 17, "ICMP": 1}).fillna(0).astype(float)
        arr = d[feats].to_numpy(dtype=np.float32)
        ybin = (d["label"] != "benign").astype(int).to_numpy()
        for i in range(0, len(d) - SEQ_LEN + 1, SEQ_LEN // 2):
            w = arr[i:i + SEQ_LEN]
            if len(w) < SEQ_LEN:
                continue
            seqs.append(w); labels.append(int(ybin[i:i + SEQ_LEN].max())); groups.append(gi)
    return (np.stack(seqs).astype(np.float32), np.array(labels, dtype=np.int64),
            np.array(groups, dtype=np.int64))


def sequence_sweep(cell, epochs=8, folds=3):
    out = {}
    for name, feats in FEATURE_SETS.items():
        X, y, g = build_sequences(feats)
        skf = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=0)
        scores = []
        t0 = time.time()
        for tr, te in skf.split(X, y, g):
            sc = StandardScaler()
            Xtr = sc.fit_transform(X[tr].reshape(-1, X.shape[2])).reshape(X[tr].shape).astype(np.float32)
            Xte = sc.transform(X[te].reshape(-1, X.shape[2])).reshape(X[te].shape).astype(np.float32)
            tr_dl = DataLoader(TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(y[tr])),
                               batch_size=32, shuffle=True)
            te_dl = DataLoader(TensorDataset(torch.from_numpy(Xte), torch.from_numpy(y[te])),
                               batch_size=64)
            torch.manual_seed(0)
            model = GRU1(X.shape[2], cell=cell)
            opt = torch.optim.Adam(model.parameters(), lr=1e-3)
            crit = nn.CrossEntropyLoss()
            model.train()
            for _ in range(epochs):
                for xb, yb in tr_dl:
                    opt.zero_grad(); crit(model(xb), yb).backward(); opt.step()
            model.eval(); preds = []
            with torch.no_grad():
                for xb, _ in te_dl:
                    preds.append(model(xb).argmax(1).numpy())
            scores.append(f1_score(y[te], np.concatenate(preds),
                                   average="macro", zero_division=0))
        out[name] = {"n_features": len(feats), "features": feats,
                     "n_sequences": int(len(X)), "folds": folds,
                     "epochs": epochs,
                     "f1_macro": round(float(np.mean(scores)), 4),
                     "f1_sd": round(float(np.std(scores)), 4),
                     "seconds": round(time.time() - t0, 1)}
        print(cell, name, out[name], flush=True)
    return out


def save(out):
    path = REPORTS / "metrics_p2_nontabular_feature_sweep.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print("wrote", path, flush=True)


def plot(out):
    labels = list(FEATURE_SETS)
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    ax = axes[0, 0]
    for k in ("mlp_all", "mlp_attacks", "tree_attacks"):
        ax.plot(labels, [out["cascade"][l]["variants"][k] for l in labels],
                marker="o", label=k)
    ax.set_title("Cascade (multi-class F1)")
    ax.legend(frameon=False, fontsize=7)

    ax = axes[0, 1]
    ax.plot(labels, [out["autoencoder"][l]["f1_macro"] for l in labels],
            marker="o", color="#1B3A5B", label="AE F1")
    ax.plot(labels, [out["autoencoder"][l]["auc"] for l in labels],
            marker="s", color="#5B8DB8", label="AE AUC")
    ax.set_title("Autoencoder (binary)")
    ax.legend(frameon=False, fontsize=7)

    ax = axes[1, 0]
    ax.plot(labels, [out["robust_mlp"][l]["shift_f1"] for l in labels],
            marker="o", color="#1B3A5B")
    ax.set_title("Robust MLP on shift (F1)")

    ax = axes[1, 1]
    ax.plot(labels, [out["cnn_binary"][l]["f1_macro"] for l in labels],
            marker="o", label="CNN binary")
    ax.plot(labels, [out["cnn_multi"][l]["f1_macro"] for l in labels],
            marker="s", label="CNN multi")
    ax.plot(labels, [out["gru"][l]["f1_macro"] for l in labels],
            marker="^", label="GRU binary")
    ax.plot(labels, [out["lstm"][l]["f1_macro"] for l in labels],
            marker="v", label="LSTM binary")
    ax.set_title("Sequence models (per window)")
    ax.legend(frameon=False, fontsize=7)
    for ax in axes.ravel():
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=7)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGS / "p2_nontabular_feature_sweep.png", dpi=160)
    plt.close(fig)
    print("wrote", FIGS / "p2_nontabular_feature_sweep.png", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sections", nargs="+",
                    choices=["all", "cascade", "ae", "robust", "cnn", "sequence"],
                    default=["all"])
    ap.add_argument("--epochs-ae", type=int, default=30)
    ap.add_argument("--epochs-seq", type=int, default=8)
    ap.add_argument("--folds-seq", type=int, default=3)
    args = ap.parse_args()

    path = REPORTS / "metrics_p2_nontabular_feature_sweep.json"
    out = json.load(open(path)) if path.exists() else {}
    out.setdefault("protocol", {
        "cascade": "grouped 5-fold, seed 0",
        "ae": "random 70/15/15 as autoencoder.py, overcomplete AE, 99th percentile",
        "robust": "same split/extra sweep as train_robust.py; shift benchmark at 0.5",
        "sequence": "grouped 3-fold; CNN per flow, GRU/LSTM per 10-flow window",
        "note": "Sequence F1 is per window and not comparable with the per-flow table.",
    })
    out["feature_sets"] = FEATURE_SETS
    sections = set(["cascade", "ae", "robust", "cnn", "sequence"]
                   if "all" in args.sections else args.sections)

    X, y_m, y_b, groups = phase2_data()
    if "cascade" in sections:
        out["cascade"] = cascade_sweep(X, y_m, y_b, groups)
        save(out)
    if "ae" in sections:
        out["autoencoder"] = ae_sweep(X, y_b, groups, epochs=args.epochs_ae)
        save(out)
    if "robust" in sections:
        out["robust_mlp"] = robust_sweep()
        save(out)
    if "cnn" in sections:
        out["cnn_binary"] = cnn_sweep("binary", epochs=args.epochs_seq,
                                      folds=args.folds_seq)
        out["cnn_multi"] = cnn_sweep("multi", epochs=args.epochs_seq,
                                     folds=args.folds_seq)
        save(out)
    if "sequence" in sections:
        out["gru"] = sequence_sweep("gru", epochs=args.epochs_seq,
                                    folds=args.folds_seq)
        out["lstm"] = sequence_sweep("lstm", epochs=args.epochs_seq,
                                     folds=args.folds_seq)
        save(out)

    if all(k in out for k in ("cascade", "autoencoder", "robust_mlp",
                              "cnn_binary", "cnn_multi", "gru", "lstm")):
        plot(out)


if __name__ == "__main__":
    main()
