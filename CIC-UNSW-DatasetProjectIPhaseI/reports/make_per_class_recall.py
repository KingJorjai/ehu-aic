"""Regenerate figs/per_class_recall.png from metrics_perclass.json.

Attack classes only (Benign excluded, it dominates), sorted by recall
descending. Bars below 0.5 are highlighted as the weak families.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPORTS = Path(__file__).resolve().parent
FIGS = REPORTS / "figs"

data = json.loads((REPORTS / "metrics_perclass.json").read_text())["recall"]
EHU = "#1B3A5B"
ALERT = "#C0392B"

# attack classes only, sorted descending
items = [(k, v) for k, v in data.items() if k != "Benign"]
items.sort(key=lambda kv: kv[1])  # ascending; barh draws first at bottom -> largest on top
names = [k for k, _ in items]
vals = [v for _, v in items]
colors = [ALERT if v < 0.5 else EHU for v in vals]

fig, ax = plt.subplots(figsize=(8, 4))
bars = ax.barh(names, vals, color=colors)
for b, v in zip(bars, vals):
    ax.text(v + 0.01, b.get_y() + b.get_height() / 2, f"{v:.2f}",
            va="center", ha="left", fontsize=9, color=EHU)
ax.set_xlim(0, 1.0)
ax.set_xlabel("recall (honest holdout)", fontsize=11)
ax.set_title("Recall by attack class", fontsize=13, color=EHU, fontweight="bold")
ax.axvline(0.5, color=ALERT, linestyle="--", linewidth=0.8, alpha=0.6)
ax.spines[["top", "right"]].set_visible(False)
ax.tick_params(labelsize=10)
fig.tight_layout()
fig.savefig(FIGS / "per_class_recall.png", dpi=200)
print("wrote", FIGS / "per_class_recall.png", dict(zip(names, vals)))
