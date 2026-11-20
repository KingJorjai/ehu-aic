"""Train the binary models on the 15-feature dataset and compare them on the
cross-group captures.

The four packet-shape features do not change the binary score on our data
(0.776, +-0.001 over five seeds), but nobody has measured whether they help or
hurt on another group's traffic. This script trains the same two recipes as
`train2.py` (tree depth 20 balanced, MLP 100) on the extended dataset, saves
them as `*_ext.pkl`, and lets `cross_group_eval.py` score them.

    python src/cross_group_ext.py
    python src/cross_group_eval.py --group "Group A" --dir data/cross_group/A \
        --model models/p2_binary_tree_ext.pkl --output reports/metrics_p2_cross_group_ext_tree.json
"""
import json
import sys
from pathlib import Path

import joblib
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier

HERE = Path(__file__).resolve().parent
BASE = HERE.parent.parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from preprocess2 import load_phase2, prepare_features, model_pipeline  # noqa: E402

BASE_FEATURES = (BASE / "features.txt").read_text().split()
EXTRA = (BASE / "features_ext.txt").read_text().split()[-4:]
COLS = BASE_FEATURES + EXTRA

CONFIGS = {
    "tree": lambda: DecisionTreeClassifier(max_depth=20, class_weight="balanced", random_state=0),
    "mlp": lambda: MLPClassifier(hidden_layer_sizes=(100,), max_iter=300, random_state=0),
}


def main():
    df = load_phase2(BASE / "phase2_flows_bin_ext.csv")
    X, y, _ = prepare_features(df, "label_bin")
    X = X[COLS]
    out = {"features": COLS, "n_rows": int(len(X)), "models": {}}
    for name, factory in CONFIGS.items():
        pipe = model_pipeline(factory(), COLS)
        pipe.fit(X, y)
        path = BASE / "models" / f"p2_binary_{name}_ext.pkl"
        joblib.dump(pipe, path)
        out["models"][name] = path.name
        print(f"wrote {path}  ({len(COLS)} features, {len(X)} rows)")
    path = BASE / "reports" / "metrics_p2_cross_group_ext.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", path)


if __name__ == "__main__":
    main()
