"""GRU experiment on sequences of flows per pcap (binary, grouped CV by pcap)."""
import json, time, os, sys, argparse, glob
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score, accuracy_score
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
REPORTS = os.path.join(BASE, "reports")
os.makedirs(REPORTS, exist_ok=True)
N = 10  # flows per sequence


class GRU1(nn.Module):
    def __init__(self, n_feat, hidden=16, cell="gru"):
        super().__init__()
        if cell == "lstm":
            self.rnn = nn.LSTM(n_feat, hidden, batch_first=True)
        else:
            self.rnn = nn.GRU(n_feat, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, 2)

    def forward(self, x):  # (B, N, F)
        out, _ = self.rnn(x)
        return self.fc(out[:, -1, :])


def build_sequences():
    files = sorted(glob.glob(os.path.join(BASE, "data", "*.flows_features.csv")))
    seqs, labels, groups = [], [], []
    for gi, f in enumerate(files):
        d = pd.read_csv(f)
        if "t_start" not in d.columns:
            continue
        d = d.sort_values("t_start").reset_index(drop=True)
        feat_cols = [c for c in d.columns if c not in ("src_ip","dst_ip","src_port","dst_port","label","label_bin","t_start")]
        d = d.copy()
        if "proto" in d.columns:
            d["proto"] = d["proto"].map({"TCP":6,"UDP":17,"ICMP":1}).fillna(0).astype(float)
        arr = d[feat_cols].to_numpy(dtype=np.float32)
        ybin = (d["label"] != "benign").astype(int).to_numpy() if "label" in d.columns else d["label_bin"].to_numpy()
        # standardize per-file not needed; global scaler applied later
        for i in range(0, len(d) - N + 1, N // 2):
            w = arr[i:i+N]
            if len(w) < N:
                continue
            lab = int(ybin[i:i+N].max())
            seqs.append(w)
            labels.append(lab)
            groups.append(gi)
    X = np.stack(seqs).astype(np.float32)  # (S, N, F)
    y = np.array(labels, dtype=np.int64)
    g = np.array(groups, dtype=np.int64)
    return X, y, g, feat_cols


def run(epochs=30, seed=0, cell="gru"):
    X, y, g, cols = build_sequences()
    n_feat = X.shape[2]
    print(f"sequences={len(X)} features={n_feat} groups={len(np.unique(g))} pos={y.sum()}")
    torch.manual_seed(seed)
    skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    scores = []
    t0 = time.time()
    for tr, te in skf.split(X, y, g):
        sc = StandardScaler()
        Xtr = sc.fit_transform(X[tr].reshape(-1, n_feat)).reshape(X[tr].shape).astype(np.float32)
        Xte = sc.transform(X[te].reshape(-1, n_feat)).reshape(X[te].shape).astype(np.float32)
        tr_ds = TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(y[tr]))
        te_ds = TensorDataset(torch.from_numpy(Xte), torch.from_numpy(y[te]))
        tr_dl = DataLoader(tr_ds, batch_size=32, shuffle=True)
        te_dl = DataLoader(te_ds, batch_size=64)
        model = GRU1(n_feat, cell=cell)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        crit = nn.CrossEntropyLoss()
        model.train()
        for _ in range(epochs):
            for xb, yb in tr_dl:
                opt.zero_grad()
                loss = crit(model(xb), yb)
                loss.backward()
                opt.step()
        model.eval()
        preds = []
        with torch.no_grad():
            for xb, _ in te_dl:
                preds.append(model(xb).argmax(1).numpy())
        preds = np.concatenate(preds)
        f1 = f1_score(y[te], preds, average="macro", zero_division=0)
        acc = accuracy_score(y[te], preds)
        scores.append((f1, acc))
    elapsed = time.time() - t0
    n_params = sum(p.numel() for p in GRU1(n_feat, cell=cell).parameters())
    res = {
        "model": cell.upper(), "epochs": epochs, "seq_len": N, "stride": N//2,
        "f1_macro_mean": float(np.mean([s[0] for s in scores])),
        "f1_macro_std": float(np.std([s[0] for s in scores])),
        "acc_mean": float(np.mean([s[1] for s in scores])),
        "train_seconds": round(elapsed, 1),
        "n_params": int(n_params), "n_sequences": int(len(X)),
    }
    print(json.dumps(res, indent=2))
    with open(os.path.join(REPORTS, f"metrics_p2_binary_{cell}.json"), "w") as f:
        json.dump(res, f, indent=2)
    return res

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--cell", choices=["gru", "lstm"], default="gru")
    args = ap.parse_args()
    run(args.epochs, cell=args.cell)