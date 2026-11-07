"""1D-CNN experiment on tabular flow features (honest grouped CV)."""
import json, time, os, sys, argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score, accuracy_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocess2 import load_phase2, prepare_features

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
REPORTS = os.path.join(BASE, "reports")
os.makedirs(REPORTS, exist_ok=True)


class CNN1D(nn.Module):
    def __init__(self, n_feat, n_classes):
        super().__init__()
        self.conv = nn.Conv1d(1, 16, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(16, n_classes)

    def forward(self, x):          # x: (B, 1, F)
        x = torch.relu(self.conv(x))
        x = self.pool(x).squeeze(-1)  # (B, 16)
        return self.fc(x)


def run(task, epochs=40, seed=0):
    label_col = "label_bin" if task == "binary" else "label"
    df = load_phase2(os.path.join(BASE, "phase2_flows_bin.csv" if task == "binary" else "phase2_flows_multi.csv"))
    X, y, cols = prepare_features(df, label_col)
    groups = pd.util.hash_pandas_object(X, index=False).values
    # numeric labels
    classes = sorted(y.unique())
    cls2id = {c: i for i, c in enumerate(classes)}
    yid = y.map(cls2id).to_numpy()
    Xn = X.to_numpy(dtype=np.float32)
    n_feat = Xn.shape[1]
    n_classes = len(classes)

    torch.manual_seed(seed)
    skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    scores = []
    t0 = time.time()
    for tr, te in skf.split(Xn, yid, groups):
        sc = StandardScaler()
        Xtr = sc.fit_transform(Xn[tr]).astype(np.float32)
        Xte = sc.transform(Xn[te]).astype(np.float32)
        # reshape to (N, 1, F)
        tr_ds = TensorDataset(torch.from_numpy(Xtr[:, None, :]), torch.from_numpy(yid[tr].astype(np.int64)))
        te_ds = TensorDataset(torch.from_numpy(Xte[:, None, :]), torch.from_numpy(yid[te].astype(np.int64)))
        tr_dl = DataLoader(tr_ds, batch_size=64, shuffle=True)
        te_dl = DataLoader(te_ds, batch_size=256)
        model = CNN1D(n_feat, n_classes)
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
        f1 = f1_score(yid[te], preds, average="macro", zero_division=0)
        acc = accuracy_score(yid[te], preds)
        scores.append((f1, acc))
    elapsed = time.time() - t0
    n_params = sum(p.numel() for p in CNN1D(n_feat, n_classes).parameters())
    res = {
        "task": task, "model": "CNN1D", "epochs": epochs,
        "f1_macro_mean": float(np.mean([s[0] for s in scores])),
        "f1_macro_std": float(np.std([s[0] for s in scores])),
        "acc_mean": float(np.mean([s[1] for s in scores])),
        "train_seconds": round(elapsed, 1),
        "n_params": int(n_params),
        "n_features": int(n_feat), "n_classes": int(n_classes),
    }
    print(json.dumps(res, indent=2))
    with open(os.path.join(REPORTS, f"metrics_p2_{task}_cnn1d.json"), "w") as f:
        json.dump(res, f, indent=2)
    return res

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["binary", "multi"], default="binary")
    ap.add_argument("--epochs", type=int, default=40)
    args = ap.parse_args()
    run(args.task, args.epochs)