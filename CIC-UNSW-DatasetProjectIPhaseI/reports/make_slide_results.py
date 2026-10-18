"""Regenerate figs/slide_results.png from the metric files.

Single headline result: macro-F1 on the honest deduplicated holdout
(80/20), the estimate the report leads with. The whole-dataset 90/10
refit is intentionally left for the spoken note.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPORTS = Path(__file__).resolve().parent
FIGS = REPORTS / "figs"

HONEST = json.loads((REPORTS / "metrics_holdout.json").read_text())
# metrics_holdout keys: tree_depth_20, rf_tuned, mlp_100x50
LABELS = {"tree_depth_20": "Decision\nTree", "mlp_100x50": "MLP", "rf_tuned": "Random\nForest"}
EHU = "#1B3A5B"
ACCENT = "#5B8DB8"

order = ["tree_depth_20", "mlp_100x50", "rf_tuned"]
vals = [HONEST[k]["f1_macro"] for k in order]
names = [LABELS[k] for k in order]
colors = [EHU, EHU, ACCENT]

# sort descending by value so the tallest bar is first
pairs = sorted(zip(names, vals, colors), key=lambda p: p[1], reverse=True)
names = [p[0] for p in pairs]
vals = [p[1] for p in pairs]
colors = [p[2] for p in pairs]

fig, ax = plt.subplots(figsize=(7.2, 4.4))
bars = ax.bar(names, vals, color=colors, width=0.6)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}",
            ha="center", va="bottom", fontsize=13, color=EHU, fontweight="bold")
ax.set_ylim(0, 0.75)
ax.set_ylabel("macro-F1", fontsize=12)
ax.set_title("Macro-F1 by model (honest holdout)", fontsize=14, color=EHU, fontweight="bold")
ax.spines[["top", "right"]].set_visible(False)
ax.tick_params(labelsize=12)
fig.tight_layout()
fig.savefig(FIGS / "slide_results.png", dpi=200)
print("wrote", FIGS / "slide_results.png", "values", [round(v, 3) for v in vals])
