"""Regenerate figs/per_class_recall_slide.png for the slides (adds the
honest-holdout test support next to each class). The report keeps using
figs/per_class_recall.png unchanged.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPORTS = Path(__file__).resolve().parent
FIGS = REPORTS / "figs"

d = json.loads((REPORTS / "metrics_perclass.json").read_text())
recall = d["recall"]
support = d["support_train"]  # real training rows (before jitter), explains the ceiling
EHU = "#1B3A5B"
ALERT = "#C0392B"

items = [(k, v, support[k]) for k, v in recall.items() if k != "Benign"]
items.sort(key=lambda kv: kv[2])  # ascending by training support -> largest n on top in barh
labels = [f"{k} (n={n:,})" for k, _, n in items]
vals = [v for _, v, _ in items]
colors = [ALERT if v < 0.5 else EHU for v in vals]

fig, ax = plt.subplots(figsize=(8.6, 4.4))
bars = ax.barh(labels, vals, color=colors)
for b, v in zip(bars, vals):
    ax.text(v + 0.01, b.get_y() + b.get_height() / 2, f"{v:.2f}",
            va="center", ha="left", fontsize=9, color=EHU)
ax.set_xlim(0, 1.0)
ax.set_xlabel("recall (honest holdout)", fontsize=11)
ax.set_title("Recall by attack class (real training rows in brackets)",
             fontsize=13, color=EHU, fontweight="bold")
ax.axvline(0.5, color=ALERT, linestyle="--", linewidth=0.8, alpha=0.6)
ax.spines[["top", "right"]].set_visible(False)
ax.tick_params(labelsize=10)
fig.tight_layout()
fig.savefig(FIGS / "per_class_recall_slide.png", dpi=200)
print("wrote", FIGS / "per_class_recall_slide.png",
      dict(zip([k for k, _, _ in items], vals)))
