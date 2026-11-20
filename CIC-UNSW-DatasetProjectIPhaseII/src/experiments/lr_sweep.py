"""Learning-rate sweep for the MLP (Adam), binary and multi-class."""
import argparse, json, os, sys, time
import pandas as pd
from sklearn.neural_network import MLPClassifier

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from preprocess2 import load_phase2, prepare_features, model_pipeline
from train2 import eval_cv

REPORTS = os.path.join(BASE, "reports")


def run(task):
    label_col = "label_bin" if task == "binary" else "label"
    csv = "phase2_flows_bin.csv" if task == "binary" else "phase2_flows_multi.csv"
    df = load_phase2(os.path.join(BASE, csv))
    X, y, cols = prepare_features(df, label_col)
    groups = pd.util.hash_pandas_object(X, index=False).values
    out = {}
    for lr in (1e-2, 1e-3, 1e-4):
        pipe = model_pipeline(MLPClassifier(hidden_layer_sizes=(100,), max_iter=300,
                                            learning_rate_init=lr, random_state=0), cols)
        t0 = time.time()
        m, _ = eval_cv(pipe, X, y, 5, 0, groups=groups)
        dt = time.time() - t0
        out[f"lr_{lr:g}"] = {"f1_macro": m["f1_macro"], "accuracy": m["accuracy"],
                             "f1_folds": m["f1_folds"],
                             "f1_folds_std": m["f1_folds_std"],
                             "cv_seconds": round(dt, 1)}
        print(f"{task} lr={lr:g}: f1={m['f1_macro']:.4f} acc={m['accuracy']:.4f} "
              f"fold std={m['f1_folds_std']:.3f} ({dt:.1f}s)")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["binary", "multi", "both"], default="both")
    args = ap.parse_args()
    res = {}
    if args.task in ("binary", "both"):
        res["binary"] = run("binary")
    if args.task in ("multi", "both"):
        res["multi"] = run("multi")
    path = os.path.join(REPORTS, "metrics_p2_lr.json")
    with open(path, "w") as f:
        json.dump(res, f, indent=2)
    print("wrote", path)


if __name__ == "__main__":
    main()