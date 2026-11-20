"""Feature-attention transformer on the eleven flow features: does attention help?

A classmate suggested a transformer "to pay attention". There is no temporal
sequence to attend over at flow level, so the only sensible variant is attention
across the features (the FT-Transformer idea): each feature becomes a token, a CLS
token aggregates them and the classifier reads the CLS output.

The protocol is the one the report uses for the multi-class task: grouped 5-fold by
the hash of the eleven features, so a signature never appears in train and test at
the same time, and the same numbers at row level (0.497 with the tree on 15
features) and at signature level (0.754).

    python src/ft_transformer.py --seeds 3 --epochs 25
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
BASE = HERE.parent.parent
REPORTS = BASE / "reports"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from preprocess2 import load_phase2, prepare_features  # noqa: E402

BASE_FEATURES = (BASE / "features.txt").read_text().split()


class FTTransformer(nn.Module):
    def __init__(self, n_feat, n_classes, d=48, heads=4, layers=2, dropout=0.1):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(n_feat, d) * 0.02)
        self.bias = nn.Parameter(torch.zeros(n_feat, d))
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        block = nn.TransformerEncoderLayer(d, heads, dim_feedforward=2 * d,
                                           dropout=dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(block, layers)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, n_classes))

    def forward(self, x):
        tokens = x.unsqueeze(-1) * self.weight + self.bias      # (B, F, d)
        tokens = torch.cat([self.cls.expand(len(x), -1, -1), tokens], dim=1)
        return self.head(self.encoder(tokens)[:, 0])


def fit_predict(Xtr, ytr, Xte, n_classes, epochs, seed, lr=1e-3):
    torch.manual_seed(seed)
    sc = StandardScaler().fit(Xtr)
    xtr = torch.from_numpy(sc.transform(Xtr).astype(np.float32))
    xte = torch.from_numpy(sc.transform(Xte).astype(np.float32))
    ytr_t = torch.from_numpy(ytr).long()
    model = FTTransformer(Xtr.shape[1], n_classes)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    n = len(xtr)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, 256):
            idx = perm[i:i + 256]
            opt.zero_grad()
            loss_fn(model(xtr[idx]), ytr_t[idx]).backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        return model(xte).argmax(1).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=25)
    args = ap.parse_args()

    df = load_phase2(BASE / "phase2_flows_multi.csv")
    X, y, cols = prepare_features(df, "label")
    cols = BASE_FEATURES
    X = X[cols]
    classes = sorted(y.unique())
    y_idx = y.map({c: i for i, c in enumerate(classes)}).to_numpy()
    sig = pd.util.hash_pandas_object(X[cols], index=False).values

    row, sig_level, per_seed = [], [], []
    t0 = time.time()
    for seed in range(args.seeds):
        splits = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
                      .split(X, y, sig))
        P, T = [], []
        for tr, te in splits:
            pred = fit_predict(X.iloc[tr].to_numpy(float), y_idx[tr],
                               X.iloc[te].to_numpy(float), len(classes),
                               args.epochs, seed)
            P.append(pred)
            T.append(y_idx[te])
        P, T = np.concatenate(P), np.concatenate(T)
        row.append(float(f1_score(T, P, average="macro", zero_division=0)))

        # signature level: one row per distinct behaviour, majority label
        frame = X.copy()
        frame["_y"] = y_idx
        frame["_sig"] = sig
        majority = (frame.groupby("_sig")["_y"]
                    .agg(lambda s: s.value_counts().sort_values(ascending=False).index[0]))
        ded = frame.drop_duplicates("_sig").set_index("_sig")
        Xd = ded[cols].to_numpy(float)
        yd = majority.reindex(ded.index).to_numpy()
        Ps, Ts = [], []
        for tr, te in StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(Xd, yd):
            Ps.append(fit_predict(Xd[tr], yd[tr], Xd[te], len(classes), args.epochs, seed))
            Ts.append(yd[te])
        # the two single-signature classes are unreachable: score with the 8/9 ceiling
        sig_level.append(float(f1_score(np.concatenate(Ts), np.concatenate(Ps),
                                       average="macro", zero_division=0)))
        per_seed.append({"seed": seed, "row": row[-1], "signature": sig_level[-1]})
        print(f"seed {seed}: row={row[-1]:.3f} signature={sig_level[-1]:.3f} "
              f"({time.time() - t0:.0f}s)")

    out = {
        "protocol": "grouped 5-fold by 11-feature hash, stratified by label",
        "features": cols, "epochs": args.epochs, "seeds": args.seeds,
        "row_level": {"f1_macro_mean": float(np.mean(row)), "f1_macro_sd": float(np.std(row)),
                      "f1_per_seed": [round(v, 4) for v in row]},
        "signature_level": {"f1_macro_mean": float(np.mean(sig_level)),
                            "f1_macro_sd": float(np.std(sig_level)),
                            "f1_per_seed": [round(v, 4) for v in sig_level]},
        "reference": {"tree_15_row": 0.497, "tree_15_signature": 0.754,
                      "mlp_11_row": 0.491, "structural_ceiling": 0.889},
        "per_seed": per_seed,
    }
    path = REPORTS / "metrics_p2_ft_transformer.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k.endswith("level")}, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
