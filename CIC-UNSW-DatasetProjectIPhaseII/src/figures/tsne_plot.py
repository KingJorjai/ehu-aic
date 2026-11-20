"""Regenerate the t-SNE figure of the 11 flow features (5,000-flow sample)."""
import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
# unified figure style for the report (Task 6, Step 1)
matplotlib.rcParams.update({
    "font.size": 8.5, "axes.labelsize": 9, "axes.titlesize": 9.5,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.6,
    "figure.dpi": 150, "savefig.dpi": 150,
})
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from preprocess2 import load_phase2, prepare_features

FIGS = os.path.join(BASE, "reports", "figs")
N = 5000
SEED = 0


def ae_latent():
    """t-SNE of the 64-dimensional autoencoder latent space (slide figure)."""
    latent = np.load(os.path.join(BASE, "models", "p2_ae_over_latent.npy"))
    labels = pd.read_csv(os.path.join(BASE, "reports", "ae_latent_over.csv"))["label"].to_numpy()
    T = TSNE(n_components=2, perplexity=30, init="pca",
             random_state=SEED).fit_transform(latent)
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    cmap = plt.get_cmap("tab10")
    for i, c in enumerate(sorted(set(labels))):
        m = labels == c
        ax.scatter(T[m, 0], T[m, 1], s=9, alpha=0.8, color=cmap(i % 10), label=c)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("Autoencoder latent space (t-SNE)")
    ax.legend(fontsize=7, frameon=True, markerscale=1.4, loc="lower left")
    fig.tight_layout()
    out = os.path.join(FIGS, "ae_tsne.png")
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print("wrote", out)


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

    # cover image for the deck: same projection, no axes, no legend, 16:9
    fig, ax = plt.subplots(figsize=(16, 9))
    ax.scatter(T[:, 0], T[:, 1], s=5, alpha=0.55,
               c=[plt.get_cmap("tab10")(i % 10) for i in
                  np.searchsorted(sorted(set(ys)), ys)])
    ax.set_axis_off()
    fig.subplots_adjust(0, 0, 1, 1)
    cover = os.path.join(FIGS, "s_tsne.png")
    fig.savefig(cover, dpi=100, facecolor="white")
    plt.close(fig)
    print("wrote", cover)
    ae_latent()


if __name__ == "__main__":
    main()
