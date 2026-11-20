"""PCA: variance, 2D class overlap, AE latent space, and MLP ablation."""
import json, os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from preprocess2 import load_phase2, prepare_features

REPORTS = os.path.join(BASE, "reports")
FIGS = os.path.join(REPORTS, "figs")
os.makedirs(FIGS, exist_ok=True)


def main():
    df = load_phase2(os.path.join(BASE, "phase2_flows_multi.csv"))
    y = df["label"]
    X, _, cols = prepare_features(df, "label")
    Xs = StandardScaler().fit_transform(X)
    pca = PCA().fit(Xs)
    cum = np.cumsum(pca.explained_variance_ratio_)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(range(1, len(cum) + 1), cum, marker="o")
    ax.set_xlabel("components"); ax.set_ylabel("cumulative explained variance")
    ax.grid(True); fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "pca_scree.png")); plt.close(fig)

    Z = PCA(n_components=2).fit_transform(Xs)
    fig, ax = plt.subplots(figsize=(7, 5))
    for cls in sorted(y.unique()):
        m = (y == cls).to_numpy()
        ax.scatter(Z[m, 0], Z[m, 1], s=6, alpha=0.5, label=cls)
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.legend(fontsize=7, markerscale=2)
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, "pca_2d.png")); plt.close(fig)

    # MLP ablation with PCA inside grouped CV
    groups = pd.util.hash_pandas_object(X, index=False).values
    yb = y.to_numpy()
    skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
    res = {}
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler as SS
    pre = ColumnTransformer([("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                                               ("sc", SS())]), cols)])
    for n in (None, 2, 5, 8, 0.95, 0.99):
        steps = [("pre", pre)]
        if n is not None:
            steps.append(("pca", PCA(n_components=n)))
        steps.append(("mlp", MLPClassifier(hidden_layer_sizes=(100,), max_iter=300, random_state=0)))
        pipe = Pipeline(steps)
        P, T = [], []
        for tr, te in skf.split(X, yb, groups):
            from sklearn.base import clone
            pp = clone(pipe); pp.fit(X.iloc[tr], yb[tr])
            P.append(pp.predict(X.iloc[te])); T.append(yb[te])
        P = np.concatenate(P); T = np.concatenate(T)
        key = "no_pca" if n is None else f"pca_{n}"
        res[key] = {"f1_macro_global": float(f1_score(T, P, average="macro", zero_division=0)),
                    "accuracy_global": float((P == T).mean())}
        print(key, res[key])

    # AE latent 2D (if present)
    for name in ("under", "over"):
        p = os.path.join(BASE, "reports", f"ae_latent_{name}.csv")
        if not os.path.exists(p):
            continue
        d = pd.read_csv(p)
        xy = PCA(n_components=2).fit_transform(d[["pc1", "pc2"]].to_numpy())
        fig, ax = plt.subplots(figsize=(7, 5))
        for cls in sorted(d["label"].unique()):
            m = (d["label"] == cls).to_numpy()
            ax.scatter(xy[m, 0], xy[m, 1], s=6, alpha=0.5, label=cls)
        ax.set_title(f"AE latent ({name}) → PCA 2D")
        ax.legend(fontsize=7, markerscale=2)
        fig.tight_layout(); fig.savefig(os.path.join(FIGS, f"ae_latent_{name}_2d.png")); plt.close(fig)

    out = {"cumulative_variance": [float(v) for v in cum], "ablation": res}
    path = os.path.join(REPORTS, "metrics_p2_pca.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print("wrote", path)


if __name__ == "__main__":
    main()