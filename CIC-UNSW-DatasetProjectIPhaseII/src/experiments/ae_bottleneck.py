"""Does an autoencoder bottleneck help the supervised detectors?

The autoencoder of autoencoder.py is trained on benign flows only. We reuse
that representation and feed the latent vector to the two delivered models,
then compare with the raw 11 features and with PCA on the same split.
"""
import argparse, json, os, sys, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import f1_score

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from preprocess2 import load_phase2, prepare_features, model_pipeline
from autoencoder import AE

REPORTS = os.path.join(BASE, "reports")


def f1_bin(y, p):
    return float(f1_score(y, p, average="macro", zero_division=0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    df = load_phase2(os.path.join(BASE, "phase2_flows_multi.csv"))
    y_multi = df["label"].to_numpy()
    y_bin = (y_multi != "benign").astype(int)
    X, _, cols = prepare_features(df, "label")
    Xn = X.to_numpy(dtype=np.float32)

    idx = np.arange(len(Xn))
    tr, tmp = train_test_split(idx, test_size=0.30, stratify=y_bin, random_state=args.seed)
    val, te = train_test_split(tmp, test_size=0.50, stratify=y_bin[tmp], random_state=args.seed)

    # same scaling as autoencoder.py: fitted on the benign training rows
    sc = StandardScaler().fit(Xn[tr][y_bin[tr] == 0])
    Xtr_b = sc.transform(Xn[tr][y_bin[tr] == 0]).astype(np.float32)
    Xtr = sc.transform(Xn[tr]).astype(np.float32)
    Xte = sc.transform(Xn[te]).astype(np.float32)

    torch.manual_seed(args.seed)
    reps = {}
    # raw features and PCA need a scaler fitted on all training rows
    sc_all = StandardScaler().fit(Xn[tr])
    reps["raw (11)"] = (sc_all.transform(Xn[tr]).astype(np.float32),
                       sc_all.transform(Xn[te]).astype(np.float32), 11)
    pca = PCA(n_components=4, random_state=args.seed).fit(sc_all.transform(Xn[tr]))
    reps["PCA 4"] = (pca.transform(sc_all.transform(Xn[tr])).astype(np.float32),
                     pca.transform(sc_all.transform(Xn[te])).astype(np.float32), 4)

    latent_time = {}
    for name, latent in (("AE under 4", 4), ("AE over 64", 64)):
        model = AE(Xn.shape[1], latent)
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
        latent_time[name] = round(time.time() - t0, 1)
        model.eval()
        with torch.no_grad():
            Ztr = model.encode(torch.from_numpy(Xtr)).numpy()
            Zte = model.encode(torch.from_numpy(Xte)).numpy()
        zsc = StandardScaler().fit(Ztr)
        reps[name] = (zsc.transform(Ztr).astype(np.float32),
                      zsc.transform(Zte).astype(np.float32), latent)

    out = {"split": {"train": int(len(tr)), "test": int(len(te))},
           "epochs": args.epochs, "lr": args.lr,
           "ae_train_seconds": latent_time, "variants": {}}

    for name, (Atr, Ate, dim) in reps.items():
        mlp = MLPClassifier(hidden_layer_sizes=(100,), max_iter=300, random_state=args.seed)
        mlp.fit(Atr, y_bin[tr])
        tree = DecisionTreeClassifier(max_depth=20, class_weight="balanced",
                                      random_state=args.seed)
        tree.fit(Atr, y_multi[tr])
        rec = {
            "dims": int(dim),
            "binary_f1": f1_bin(y_bin[te], mlp.predict(Ate)),
            "multi_f1": f1_bin(y_multi[te], tree.predict(Ate)),
        }
        out["variants"][name] = rec
        print(f"{name:12s} dims={dim:2d} binary F1={rec['binary_f1']:.3f}  multi F1={rec['multi_f1']:.3f}")

    path = os.path.join(REPORTS, "metrics_p2_bottleneck.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print("wrote", path)


if __name__ == "__main__":
    main()
