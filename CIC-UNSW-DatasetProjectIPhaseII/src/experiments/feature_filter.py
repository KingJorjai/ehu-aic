"""Variance/correlation check for the 11 Phase II features."""
import json, os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(HERE))
REP = os.path.join(BASE, "reports")
FIGS = os.path.join(REP, "figs")
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from preprocess2 import load_phase2, prepare_features

df = load_phase2(os.path.join(BASE, "phase2_flows_multi.csv"))
X, _, cols = prepare_features(df, "label")
var = X.var().sort_values()
corr = X.corr()
pairs = []
for i, a in enumerate(cols):
    for b in cols[i+1:]:
        r = float(corr.loc[a, b])
        if abs(r) > 0.90:
            pairs.append({"a": a, "b": b, "r": round(r, 3)})

fig, ax = plt.subplots(figsize=(6.6, 5.4))
im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(cols))); ax.set_yticks(range(len(cols)))
ax.set_xticklabels(cols, rotation=45, ha="right", fontsize=7)
ax.set_yticklabels(cols, fontsize=7)
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
fig.tight_layout(); fig.savefig(os.path.join(FIGS, "p2_corr.png"), dpi=160); plt.close(fig)

out = {"variance": {c: float(var[c]) for c in var.index},
       "high_correlation_pairs": pairs,
       "near_constant": [c for c in cols if var[c] < 1e-8]}
with open(os.path.join(REP, "metrics_p2_features.json"), "w") as f:
    json.dump(out, f, indent=2)
print("near constant:", out["near_constant"])
print("high-correlation pairs:", pairs)
print("wrote", os.path.join(REP, "metrics_p2_features.json"))