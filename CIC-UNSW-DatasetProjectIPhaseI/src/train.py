import argparse
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn import tree
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import evaluate_cv, save_confusion_matrix, save_metrics  # noqa: E402
from preprocess import (  # noqa: E402
    CLASS_NAMES,
    clean_noise,
    drop_constant_columns,
    load_data,
    make_preprocessor,
)

BASE = Path(__file__).resolve().parents[1]
MODELS = BASE / "models"
REPORTS = BASE / "reports"
FIGS = REPORTS / "figs"


def run(sample_n, cv, seed, max_iter):
    MODELS.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)

    X_full, y_full = load_data()
    sss = StratifiedShuffleSplit(n_splits=1, train_size=sample_n, random_state=seed)
    idx, _ = next(sss.split(X_full, y_full))
    X = drop_constant_columns(X_full.iloc[idx]).reset_index(drop=True)
    y = y_full.iloc[idx].reset_index(drop=True)
    X = clean_noise(X)

    pre = make_preprocessor(X.columns.tolist())
    labels = sorted(y.unique())
    all_metrics = {}

    tree_depths = [5, 10, 20]
    for depth in tree_depths:
        pipe = Pipeline(
            [("pre", pre), ("clf", DecisionTreeClassifier(max_depth=depth, random_state=seed))]
        )
        metrics, cm, _ = evaluate_cv(pipe, X, y, cv=cv)
        all_metrics[f"tree_depth_{depth}"] = metrics
        save_confusion_matrix(cm, labels, FIGS / f"cm_tree_depth_{depth}.png", f"Tree depth={depth}")
        print(f"tree depth={depth}: acc={metrics['accuracy']:.4f} f1_macro={metrics['f1_macro']:.4f}")

    best_depth = max(tree_depths, key=lambda d: all_metrics[f"tree_depth_{d}"]["f1_macro"])
    best_tree = Pipeline(
        [("pre", pre), ("clf", DecisionTreeClassifier(max_depth=best_depth, random_state=seed))]
    )
    best_tree.fit(X, y)
    joblib.dump(best_tree, MODELS / "tree.pkl")

    rf = Pipeline(
        [("pre", pre), ("clf", RandomForestClassifier(n_estimators=200, max_depth=20,
                                                      class_weight="balanced", random_state=seed,
                                                      n_jobs=-1))]
    )
    metrics, cm, _ = evaluate_cv(rf, X, y, cv=cv)
    all_metrics["rf_200_d20_bal"] = metrics
    save_confusion_matrix(cm, labels, FIGS / "cm_rf_200_d20_bal.png", "RF (200, d=20, balanced)")
    print(f"rf (200, d=20, balanced): acc={metrics['accuracy']:.4f} f1_macro={metrics['f1_macro']:.4f}")
    rf.fit(X, y)
    joblib.dump(rf, MODELS / "rf.pkl")

    viz = Pipeline(
        [
            ("pre", make_preprocessor(X.columns.tolist())),
            ("clf", DecisionTreeClassifier(max_depth=3, random_state=seed)),
        ]
    )
    viz.fit(X, y)
    fig, ax = plt.subplots(figsize=(20, 8))
    tree.plot_tree(
        viz.named_steps["clf"],
        feature_names=X.columns.tolist(),
        class_names=[CLASS_NAMES.get(i, str(i)) for i in viz.named_steps["clf"].classes_],
        filled=True,
        max_depth=3,
        fontsize=7,
        ax=ax,
    )
    fig.tight_layout()
    fig.savefig(FIGS / "tree_depth3.png")
    plt.close(fig)

    hidden_options = [(100,), (100, 50)]
    for hidden in hidden_options:
        tag = "x".join(str(h) for h in hidden)
        pipe = Pipeline(
            [
                ("pre", pre),
                ("clf", MLPClassifier(hidden_layer_sizes=hidden, max_iter=max_iter, random_state=seed)),
            ]
        )
        metrics, cm, _ = evaluate_cv(pipe, X, y, cv=cv)
        all_metrics[f"mlp_{tag}"] = metrics
        save_confusion_matrix(cm, labels, FIGS / f"cm_mlp_{tag}.png", f"MLP {hidden}")
        print(f"mlp {hidden}: acc={metrics['accuracy']:.4f} f1_macro={metrics['f1_macro']:.4f}")

    best_hidden = max(hidden_options, key=lambda h: all_metrics[f"mlp_{'x'.join(str(x) for x in h)}"]["f1_macro"])
    best_tag = "x".join(str(h) for h in best_hidden)
    best_mlp = Pipeline(
        [
            ("pre", pre),
            ("clf", MLPClassifier(hidden_layer_sizes=best_hidden, max_iter=max_iter, random_state=seed)),
        ]
    )
    best_mlp.fit(X, y)
    joblib.dump(best_mlp, MODELS / "mlp.pkl")

    save_metrics(all_metrics, REPORTS / "metrics.json")
    print(f"Best tree depth={best_depth}, best MLP hidden={best_hidden}")
    print(f"Class counts: {y.value_counts().sort_index().to_dict()}")
    return all_metrics


def main():
    parser = argparse.ArgumentParser(description="Train tree and MLP NIDS models.")
    parser.add_argument("--sample", type=int, default=15000)
    parser.add_argument("--cv", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-iter", type=int, default=300)
    args = parser.parse_args()
    run(args.sample, args.cv, args.seed, args.max_iter)


if __name__ == "__main__":
    main()
