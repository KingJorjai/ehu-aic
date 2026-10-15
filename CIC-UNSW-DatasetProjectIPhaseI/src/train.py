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
from evaluate import (evaluate_cv, evaluate_cv_aug, evaluate_cv_grouped,  # noqa: E402
                      save_confusion_matrix, save_metrics)
from preprocess import (  # noqa: E402
    CLASS_NAMES,
    jitter_minority,
    load_data,
    make_preprocessor,
    model_pipeline,
    prepare_features,
)

BASE = Path(__file__).resolve().parents[1]
MODELS = BASE / "models"
REPORTS = BASE / "reports"
FIGS = REPORTS / "figs"


PRESETS = {
    # s: seconds, iterate ideas (tree only, small sample, 2 folds).
    "s": {"sample": 4000, "cv": 2, "models": ["tree"]},
    # m: ~10 min, official numbers (15k sample, 3 folds, all models).
    "m": {"sample": 15000, "cv": 5, "models": ["tree", "rf", "mlp"]},
    # l: overnight, refit winners on all 403k + 90/10 holdout numbers.
    "l": {"sample": 0, "models": ["tree", "rf", "mlp"]},
}

TREE_DEPTHS = [5, 10, 12, 20]
RF_CFG = {"n_estimators": 200, "max_depth": 30, "min_samples_leaf": 4,
          "max_features": 0.3, "class_weight": "balanced_subsample"}
MLP_GRIDS = [(100,), (100, 50)]


def run(sample_n, cv, seed, max_iter, models):
    MODELS.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)

    X_full, y_full = load_data()
    sss = StratifiedShuffleSplit(n_splits=1, train_size=sample_n, random_state=seed)
    idx, _ = next(sss.split(X_full, y_full))
    Xs = X_full.iloc[idx].reset_index(drop=True)
    ys = y_full.iloc[idx].reset_index(drop=True)

    Xb, _ = prepare_features(Xs, with_ratios=False)  # ratios are created INSIDE pipelines
    cols = Xb.columns.tolist()
    labels = sorted(ys.unique())
    names = [CLASS_NAMES.get(i, str(i)) for i in labels]
    all_metrics = {}

    if "tree" in models:
        for depth in TREE_DEPTHS:
            def build_tree(d=depth):
                return model_pipeline(DecisionTreeClassifier(max_depth=d, random_state=seed),
                                      cols, with_ratios=True)
            metrics, cm, _ = evaluate_cv_aug(build_tree, Xb, ys, cv=cv, seed=seed, aug="jitter")
            all_metrics[f"tree_depth_{depth}"] = metrics
            save_confusion_matrix(cm, names, FIGS / f"cm_tree_depth_{depth}.png",
                                  f"Tree depth={depth} + jitter")
            print(f"tree depth={depth}: acc={metrics['accuracy']:.4f} f1_macro={metrics['f1_macro']:.4f}")

        best_depth = max(TREE_DEPTHS, key=lambda d: all_metrics[f"tree_depth_{d}"]["f1_macro"])
        Xj, yj = jitter_minority(Xb, ys, seed=seed)
        best_tree = model_pipeline(DecisionTreeClassifier(max_depth=best_depth, random_state=seed),
                                   cols, with_ratios=True)
        best_tree.fit(Xj, yj)
        joblib.dump(best_tree, MODELS / "tree.pkl")

    if "rf" in models:
        def build_rf():
            return model_pipeline(RandomForestClassifier(random_state=seed, n_jobs=-1, **RF_CFG),
                                  cols, with_ratios=True)
        metrics, cm, _ = evaluate_cv_aug(build_rf, Xb, ys, cv=cv, seed=seed, aug="jitter")
        all_metrics["rf_tuned"] = metrics
        rf_desc = (f"RF (n={RF_CFG['n_estimators']}, d={RF_CFG['max_depth']}, "
                   f"leaf{RF_CFG['min_samples_leaf']}, mf{RF_CFG['max_features']}, {RF_CFG['class_weight']})")
        save_confusion_matrix(cm, names, FIGS / "cm_rf_tuned.png", rf_desc + " + jitter")
        print(f"{rf_desc}: acc={metrics['accuracy']:.4f} f1_macro={metrics['f1_macro']:.4f}")
        Xj, yj = jitter_minority(Xb, ys, seed=seed)
        rf_final = build_rf()
        rf_final.fit(Xj, yj)
        joblib.dump(rf_final, MODELS / "rf.pkl")

    if "mlp" in models:
        viz = Pipeline(
            [
                ("pre", make_preprocessor(cols)),
                ("clf", DecisionTreeClassifier(max_depth=3, random_state=seed)),
            ]
        )
        viz.fit(Xb, ys)
        fig, ax = plt.subplots(figsize=(20, 8))
        tree.plot_tree(
            viz.named_steps["clf"],
            feature_names=cols,
            class_names=[CLASS_NAMES.get(i, str(i)) for i in viz.named_steps["clf"].classes_],
            filled=True,
            max_depth=3,
            fontsize=7,
            ax=ax,
        )
        fig.tight_layout()
        fig.savefig(FIGS / "tree_depth3.png")
        plt.close(fig)

        for hidden in MLP_GRIDS:
            tag = "x".join(str(h) for h in hidden)
            pipe = model_pipeline(
                MLPClassifier(hidden_layer_sizes=hidden, max_iter=max_iter, random_state=seed),
                cols, with_ratios=False)
            metrics, cm, _ = evaluate_cv(pipe, Xb, ys, cv=cv, seed=seed)
            all_metrics[f"mlp_{tag}"] = metrics
            save_confusion_matrix(cm, names, FIGS / f"cm_mlp_{tag}.png", f"MLP {hidden}")
            print(f"mlp {hidden}: acc={metrics['accuracy']:.4f} f1_macro={metrics['f1_macro']:.4f}")

        best_hidden = max(MLP_GRIDS, key=lambda h: all_metrics[f"mlp_{'x'.join(str(x) for x in h)}"]["f1_macro"])
        best_mlp = model_pipeline(
            MLPClassifier(hidden_layer_sizes=best_hidden, max_iter=max_iter, random_state=seed),
            cols, with_ratios=False)
        best_mlp.fit(Xb, ys)
        joblib.dump(best_mlp, MODELS / "mlp.pkl")

    if set(models) == {"tree", "rf", "mlp"}:
        save_metrics(all_metrics, REPORTS / "metrics.json")
        print(f"Best tree depth={best_depth}, best MLP hidden={best_hidden}")
    print(f"Class counts: {ys.value_counts().sort_index().to_dict()}")
    return all_metrics


def run_long(seed, max_iter, jitter_target=4000):
    """Overnight: refit winners on all 403k flows + honest 90/10 holdout."""
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, f1_score

    MODELS.mkdir(parents=True, exist_ok=True)
    X_full, y_full = load_data()
    Xb, _ = prepare_features(X_full, with_ratios=False)
    cols = Xb.columns.tolist()

    Xtr, Xte, ytr, yte = train_test_split(
        Xb, y_full, test_size=0.10, stratify=y_full, random_state=seed)
    holdout = {}

    Xj, yj = jitter_minority(Xtr.reset_index(drop=True), ytr.reset_index(drop=True),
                             target=jitter_target, seed=seed)
    tree = model_pipeline(DecisionTreeClassifier(max_depth=19, random_state=seed),
                          cols, with_ratios=True)
    tree.fit(Xj, yj)
    joblib.dump(tree, MODELS / "tree_full.pkl")
    p = tree.predict(Xte)
    holdout["tree_full"] = {"accuracy": float(accuracy_score(yte, p)),
                            "f1_macro": float(f1_score(yte, p, average="macro", zero_division=0))}

    rf = model_pipeline(RandomForestClassifier(random_state=seed, n_jobs=-1, **RF_CFG),
                        cols, with_ratios=True)
    rf.fit(Xj, yj)
    joblib.dump(rf, MODELS / "rf_full.pkl")
    p = rf.predict(Xte)
    holdout["rf_full"] = {"accuracy": float(accuracy_score(yte, p)),
                          "f1_macro": float(f1_score(yte, p, average="macro", zero_division=0))}

    mlp = model_pipeline(MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=max_iter, random_state=seed),
                         cols, with_ratios=False)
    mlp.fit(Xtr.reset_index(drop=True), ytr.reset_index(drop=True))
    joblib.dump(mlp, MODELS / "mlp_full.pkl")
    p = mlp.predict(Xte)
    holdout["mlp_full"] = {"accuracy": float(accuracy_score(yte, p)),
                           "f1_macro": float(f1_score(yte, p, average="macro", zero_division=0))}

    save_metrics(holdout, REPORTS / "metrics_full.json")
    for k, v in holdout.items():
        print(f"{k}: acc={v['accuracy']:.4f} f1_macro={v['f1_macro']:.4f}")
    return holdout


def run_holdout(seed, max_iter, jitter_target=4000):
    """Honest evaluation: drop exact-duplicate rows first, then a stratified
    80/20 holdout. Without deduplication ~36% of the test rows are exact
    copies of training rows, which inflates the scores."""
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, f1_score

    X_full, y_full = load_data()
    Xb, _ = prepare_features(X_full, with_ratios=False)
    Xb["Label"] = y_full.values
    uni = Xb.drop_duplicates(subset=[c for c in Xb.columns if c != "Label"]).reset_index(drop=True)
    print(f"unique rows: {len(uni)} of {len(Xb)}", flush=True)
    cols = [c for c in uni.columns if c != "Label"]
    Xtr, Xte, ytr, yte = train_test_split(uni[cols], uni.Label, test_size=0.20,
                                          stratify=uni.Label, random_state=seed)
    Xj, yj = jitter_minority(Xtr.reset_index(drop=True), ytr.reset_index(drop=True),
                             target=jitter_target, seed=seed)
    out = {}

    def record(name, clf, aug=True):
        Xa, ya = (Xj, yj) if aug else (Xtr.reset_index(drop=True), ytr.reset_index(drop=True))
        pipe = model_pipeline(clf, cols, with_ratios=True)
        pipe.fit(Xa, ya)
        pred = pipe.predict(Xte)
        out[name] = {"accuracy": float(accuracy_score(yte, pred)),
                     "f1_macro": float(f1_score(yte, pred, average="macro", zero_division=0))}
        print(f"{name}: acc={out[name]['accuracy']:.4f} f1_macro={out[name]['f1_macro']:.4f}", flush=True)

    record("tree_depth_20", DecisionTreeClassifier(max_depth=20, random_state=seed))
    record("rf_tuned", RandomForestClassifier(random_state=seed, n_jobs=-1, **RF_CFG))
    record("mlp_100x50", MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=max_iter, random_state=seed), aug=False)

    save_metrics(out, REPORTS / "metrics_holdout.json")
    return out


def run_cv(cv, seed):
    """Honest k-fold cross-validation grouped by duplicate signature
    (StratifiedGroupKFold): identical rows never fall in different folds."""
    X_full, y_full = load_data()
    Xb, _ = prepare_features(X_full, with_ratios=False)
    Xb = Xb.reset_index(drop=True)
    y = y_full.reset_index(drop=True)
    cols = Xb.columns.tolist()
    out = {}

    def build_tree():
        return model_pipeline(DecisionTreeClassifier(max_depth=20, random_state=seed), cols, with_ratios=True)

    def build_rf():
        return model_pipeline(RandomForestClassifier(random_state=seed, n_jobs=-1, **RF_CFG), cols, with_ratios=True)

    for name, builder in [("tree_depth_20", build_tree), ("rf_tuned", build_rf)]:
        sc = evaluate_cv_grouped(builder, Xb, y, cv=cv, seed=seed, aug="jitter")
        out[name] = {"f1_macro_mean": float(sc.mean()), "f1_macro_std": float(sc.std()), "folds": cv}
        print(f"{name}: macro-F1 {sc.mean():.4f} +/- {sc.std():.4f} ({cv}-fold grouped, honest)", flush=True)

    save_metrics(out, REPORTS / "metrics_cv.json")
    return out


def main():
    parser = argparse.ArgumentParser(description="Train NIDS models (tree, RF, MLP).")
    parser.add_argument("--preset", choices=["s", "m", "h", "c", "l"], default="m",
                        help="s=seconds (tree, 4k, cv2); m=official (15k, cv5, all); "
                             "h=honest dedup 80/20 holdout; c=honest grouped 5-fold CV; "
                             "l=full refit on all data + holdout")
    parser.add_argument("--sample", type=int, default=None,
                        help="override preset sample size (s/m only)")
    parser.add_argument("--cv", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-iter", type=int, default=300)
    args = parser.parse_args()
    if args.preset == "l":
        run_long(args.seed, args.max_iter)
        return
    if args.preset == "h":
        run_holdout(args.seed, args.max_iter)
        return
    if args.preset == "c":
        run_cv(args.cv or 5, args.seed)
        return
    cfg = PRESETS[args.preset]
    sample_n = args.sample or cfg["sample"]
    cv = args.cv or cfg["cv"]
    run(sample_n, cv, args.seed, args.max_iter, cfg["models"])


if __name__ == "__main__":
    main()
