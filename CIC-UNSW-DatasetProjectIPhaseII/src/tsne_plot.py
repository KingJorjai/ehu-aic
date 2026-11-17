"""Regenerate the t-SNE figure of the 11 flow features (5,000-flow sample)."""
import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from preprocess2 import load_phase2, prepare_features

FIGS = os.path.join(BASE, "reports", "figs")
N = 5000
SEED = 0


def main():
    df = load_phase2(os.path.join(BASE, "phase2_flows_multi.csv"))
    X, y, _ = prepare_features(df, "label")
    rs = np.random.RandomState(SEED)
    idx = rs.choice(len(X), size=min(N, len(X)), replace=False)
    Xs = StandardScaler().fit_transform(X.to_numpy()[idx])
    ys = y.to_numpy()[idx]

    T = TSNE(n_components=2, perplexity=30, init="pca", random_state=SEED).fit_transform(Xs)

    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    cmap = plt.get_cmap("tab10")
    for i, c in enumerate(sorted(set(ys))):
        m = ys == c
        ax.scatter(T[m, 0], T[m, 1], s=9, alpha=0.8, color=cmap(i % 10), label=c)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"t-SNE of the 11 flow features ({len(idx):,} flows)")
    ax.legend(fontsize=7, frameon=True, markerscale=1.4, loc="upper left")
    fig.tight_layout()
    out = os.path.join(FIGS, "tsne_2d.png")
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()
