"""Cascade experiments: unbiased binary gate -> multiclass attack typing.

Compares:
  A) autoencoder (benign-only) -> multiclass trained on attacks only
  B) supervised MLP binary     -> multiclass trained on all classes
and measures the "double check on benigns" variant (run stage 2 on flows the
gate called benign, to see whether it recovers false negatives).
"""
import json, os, sys, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import f1_score, accuracy_score

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from preprocess2 import load_phase2, prepare_features
from autoencoder import AE

REPORTS = os.path.join(BASE, "reports")
os.makedirs(REPORTS, exist_ok=True)


def fit_ae(Xtr_b, epochs=150, lr=1e-3, seed=0):
    torch.manual_seed(seed)
    model = AE(Xtr_b.shape[1], 64)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    dl = DataLoader(TensorDataset(torch.from_numpy(Xtr_b), torch.from_numpy(Xtr_b)),
                    batch_size=64, shuffle=True)
    model.train()
    for _ in range(epochs):
        for xb, yb in dl:
            opt.zero_grad(); loss_fn(model(xb), yb).backward(); opt.step()
    model.eval()
    return model


def ae_error(model, arr):
    with torch.no_grad():
        r = model(torch.from_numpy(arr))
        return ((r - torch.from_numpy(arr)) ** 2).mean(1).numpy()


def main():
    df = load_phase2(os.path.join(BASE, "phase2_flows_multi.csv"))
    y_multi = df["label"].to_numpy()
    y_bin = (y_multi != "benign").astype(int)
    X, _, cols = prepare_features(df, "label")
    Xn = X.to_numpy(dtype=np.float32)

    idx = np.arange(len(Xn))
    tr, tmp = train_test_split(idx, test_size=0.30, stratify=y_bin, random_state=0)
    val, te = train_test_split(tmp, test_size=0.50, stratify=y_bin[tmp], random_state=0)

    sc = StandardScaler().fit(Xn[tr])
    Xtr = sc.transform(Xn[tr]).astype(np.float32)
    Xval = sc.transform(Xn[val]).astype(np.float32)
    Xte = sc.transform(Xn[te]).astype(np.float32)
    ytr_m, yte_m = y_multi[tr], y_multi[te]
    ytr_b, yte_b = y_bin[tr], y_bin[te]

    out = {"split": {"train": len(tr), "val": len(val), "test": len(te)}}

    # ---------- gates ----------
    # AE gate (benign only)
    sc_b = StandardScaler().fit(Xn[tr][ytr_b == 0])
    Xtr_b = sc_b.transform(Xn[tr][ytr_b == 0]).astype(np.float32)
    Xval_b = sc_b.transform(Xn[val]).astype(np.float32)
    Xte_b = sc_b.transform(Xn[te]).astype(np.float32)
    t0 = time.time()
    ae = fit_ae(Xtr_b)
    e_val = ae_error(ae, Xval_b)
    e_te = ae_error(ae, Xte_b)
    ae_thr = float(np.percentile(e_val[y_bin[val] == 0], 99))
    gate_ae = (e_te > ae_thr).astype(int)
    out["ae_gate"] = {"f1_binary": float(f1_score(yte_b, gate_ae, average="macro", zero_division=0)),
                      "miss": float(((gate_ae == 0) & (yte_b == 1)).sum() / max((yte_b == 1).sum(), 1)),
                      "far": float(((gate_ae == 1) & (yte_b == 0)).sum() / max((yte_b == 0).sum(), 1)),
                      "seconds": round(time.time() - t0, 1)}

    # supervised MLP gate
    t0 = time.time()
    mlp = MLPClassifier(hidden_layer_sizes=(100,), max_iter=300, random_state=0)
    mlp.fit(Xtr, ytr_b)
    gate_mlp = mlp.predict(Xte)
    out["mlp_gate"] = {"f1_binary": float(f1_score(yte_b, gate_mlp, average="macro", zero_division=0)),
                       "miss": float(((gate_mlp == 0) & (yte_b == 1)).sum() / max((yte_b == 1).sum(), 1)),
                       "far": float(((gate_mlp == 1) & (yte_b == 0)).sum() / max((yte_b == 0).sum(), 1)),
                       "seconds": round(time.time() - t0, 1)}

    # ---------- stage 2 ----------
    # attacks-only multiclass
    m_att = ytr_b == 1
    clf_att = DecisionTreeClassifier(max_depth=20, class_weight="balanced", random_state=0)
    clf_att.fit(Xtr[m_att], ytr_m[m_att])
    # all-classes multiclass
    clf_all = DecisionTreeClassifier(max_depth=20, class_weight="balanced", random_state=0)
    clf_all.fit(Xtr, ytr_m)

    def cascade(gate, clf, only_attacks=False):
        final = np.array(["benign"] * len(te), dtype=object)
        m = gate == 1
        if m.sum():
            final[m] = clf.predict(Xte[m])
        return final

    def score(name, final):
        out[name] = {
            "f1_multi_all": float(f1_score(yte_m, final, average="macro", zero_division=0)),
            "accuracy_all": float(accuracy_score(yte_m, final)),
        }
        ma = yte_b == 1
        out[name]["f1_multi_on_attacks"] = float(f1_score(yte_m[ma], final[ma], average="macro", zero_division=0))
        fn = int(((final == "benign") & (yte_b == 1)).sum())
        fp = int(((final != "benign") & (yte_b == 0)).sum())
        out[name]["false_negatives"] = fn
        out[name]["false_positives"] = fp

    score("A_ae_to_attacks", cascade(gate_ae, clf_att))
    score("B_mlp_to_all", cascade(gate_mlp, clf_all))
    score("B_mlp_to_attacks", cascade(gate_mlp, clf_att))

    # double check on benigns: run stage 2 on gate-benign flows
    for gate_name, gate in (("A_ae", gate_ae), ("B_mlp", gate_mlp)):
        for clf_name, clf in (("attacks", clf_att), ("all", clf_all)):
            final = cascade(gate, clf)
            mb = gate == 0
            if mb.sum():
                pred_b = clf.predict(Xte[mb])
                # only override when stage 2 says attack (clf_att always does)
                attack_like = pred_b != "benign"
                final[np.where(mb)[0][attack_like]] = pred_b[attack_like]
            score(f"{gate_name}_doublecheck_{clf_name}", final)

    path = os.path.join(REPORTS, "metrics_p2_cascade.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))
    print("wrote", path)


if __name__ == "__main__":
    main()