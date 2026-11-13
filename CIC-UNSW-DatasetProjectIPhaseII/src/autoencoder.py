"""Autoencoder anomaly detection: train on benign flows only.

Evaluates reconstruction-error thresholding on a held-out mixed test set and
compares with a supervised MLP on the same split. Undercomplete vs
overcomplete latent sizes, as covered in class.
"""
import argparse, json, os, sys, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from preprocess2 import load_phase2, prepare_features

REPORTS = os.path.join(BASE, "reports")
FIGS = os.path.join(REPORTS, "figs")
MODELS = os.path.join(BASE, "models")
for d in (REPORTS, FIGS, MODELS):
    os.makedirs(d, exist_ok=True)


class AE(nn.Module):
    def __init__(self, n_in, latent):
        super().__init__()
        if latent == 4:
            self.enc = nn.Sequential(nn.Linear(n_in, 8), nn.ReLU(), nn.Linear(8, 4), nn.ReLU())
            self.dec = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, n_in))
        else:  # overcomplete
            self.enc = nn.Sequential(nn.Linear(n_in, 32), nn.ReLU(), nn.Linear(32, 64), nn.ReLU())
            self.dec = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, n_in))

    def forward(self, x):
        return self.dec(self.enc(x))

    def encode(self, x):
        return self.enc(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--latent", choices=["under", "over", "both"], default="both")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    df = load_phase2(os.path.join(BASE, "phase2_flows_multi.csv"))
    y_multi = df["label"].to_numpy()
    y_bin = (y_multi != "benign").astype(int)
    X, _, cols = prepare_features(df, "label")
    Xn = X.to_numpy(dtype=np.float32)
    n_feat = Xn.shape[1]

    idx = np.arange(len(Xn))
    tr, tmp = train_test_split(idx, test_size=0.30, stratify=y_bin, random_state=args.seed)
    val, te = train_test_split(tmp, test_size=0.50, stratify=y_bin[tmp], random_state=args.seed)

    sc = StandardScaler().fit(Xn[tr][y_bin[tr] == 0])
    Xtr_b = sc.transform(Xn[tr][y_bin[tr] == 0]).astype(np.float32)
    Xval = sc.transform(Xn[val]).astype(np.float32)
    Xte = sc.transform(Xn[te]).astype(np.float32)

    out = {"split": {"train_benign": int((y_bin[tr] == 0).sum()),
                     "val_benign": int((y_bin[val] == 0).sum()),
                     "test_benign": int((y_bin[te] == 0).sum()),
                     "test_attack": int((y_bin[te] == 1).sum())},
           "lr": args.lr, "epochs": args.epochs}
    torch.manual_seed(args.seed)

    for latent_name, latent in (("under", 4), ("over", 64)):
        if args.latent not in ("both", latent_name):
            continue
        model = AE(n_feat, latent)
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)
        loss_fn = nn.MSELoss()
        dl = DataLoader(TensorDataset(torch.from_numpy(Xtr_b), torch.from_numpy(Xtr_b)),
                        batch_size=64, shuffle=True)
        t0 = time.time()
        model.train()
        for _ in range(args.epochs):
            for xb, yb in dl:
                opt.zero_grad()
                loss_fn(model(xb), yb).backward()
                opt.step()
        train_t = time.time() - t0
        model.eval()
        with torch.no_grad():
            def err(arr):
                r = model(torch.from_numpy(arr))
                return ((r - torch.from_numpy(arr)) ** 2).mean(1).numpy()
            e_val = err(Xval)
            e_te = err(Xte)
            lat_te = model.encode(torch.from_numpy(Xte)).numpy()

        thr = float(np.percentile(e_val[y_bin[val] == 0], 99))
        pred = (e_te > thr).astype(int)
        auc = float(roc_auc_score(y_bin[te], e_te))
        f1 = float(f1_score(y_bin[te], pred, average="macro", zero_division=0))
        acc = float(accuracy_score(y_bin[te], pred))
        far = float(((pred == 1) & (y_bin[te] == 0)).sum() / max((y_bin[te] == 0).sum(), 1))
        miss = float(((pred == 0) & (y_bin[te] == 1)).sum() / max((y_bin[te] == 1).sum(), 1))
        per_class = {}
        for cls in sorted(set(y_multi[te])):
            m = y_multi[te] == cls
            per_class[cls] = float((e_te[m] > thr).mean())
        n_params = sum(p.numel() for p in model.parameters())
        out[latent_name] = {
            "latent": latent, "auc": auc, "f1_macro": f1, "accuracy": acc,
            "threshold": thr, "far": far, "miss_rate": miss,
            "per_class_detection": per_class,
            "train_seconds": round(train_t, 1), "n_params": int(n_params),
        }
        np.save(os.path.join(MODELS, f"p2_ae_{latent_name}_latent.npy"), lat_te)
        pd.DataFrame({"label": y_multi[te]}).assign(
            pc1=lat_te[:, 0], pc2=lat_te[:, 1] if lat_te.shape[1] > 1 else 0
        ).to_csv(os.path.join(REPORTS, f"ae_latent_{latent_name}.csv"), index=False)
        print(f"{latent_name}: AUC={auc:.4f} F1={f1:.4f} FAR={far:.3f} miss={miss:.3f} ({train_t:.1f}s)")

    # supervised MLP on the same split (all labels in train)
    mlp = MLPClassifier(hidden_layer_sizes=(100,), max_iter=300, random_state=args.seed)
    mlp.fit(sc.transform(Xn[tr]), y_bin[tr])
    p = mlp.predict(Xte)
    out["supervised_mlp"] = {
        "f1_macro": float(f1_score(y_bin[te], p, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_bin[te], p)),
    }
    print("supervised MLP:", out["supervised_mlp"])
    path = os.path.join(REPORTS, "metrics_p2_ae.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print("wrote", path)


if __name__ == "__main__":
    main()