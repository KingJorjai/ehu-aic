"""Predict labels for a Phase II flow CSV using a saved model.

The output keeps the flow identifiers (when present) and adds the predicted
label, the model score and, for the binary task, the alert flag at a chosen
threshold, so the predictions can be joined back to the flows and the
false-alarm rate can be measured.
"""
import argparse
import os
import sys

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocess2 import prepare_features, select_model_features

ID_COLUMNS = ["src_ip", "src_port", "dst_ip", "dst_port", "proto", "t_start"]


def add_derived_features(X, model):
    """Add iat_cv when the model was trained with it (robust variants)."""
    expected = None
    try:
        expected = list(model.named_steps["pre"].feature_names_in_)
    except Exception:
        expected = getattr(model, "feature_names_in_", None)
    if expected is not None and "iat_cv" in expected and "iat_cv" not in X.columns:
        X = X.copy()
        X["iat_cv"] = X["std_iat"] / (X["mean_iat"].abs() + 1e-6)
    return X


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--task", choices=["binary", "multi"], default="binary")
    ap.add_argument("--threshold", type=float, default=None,
                    help="binary only: probability above which a flow is an alert")
    args = ap.parse_args()

    label_col = "label_bin" if args.task == "binary" else "label"
    df = pd.read_csv(args.input)
    out = pd.DataFrame(index=df.index)
    for col in ID_COLUMNS:
        if col in df.columns:
            out[col] = df[col]

    work = df if label_col in df.columns else df.assign(**{label_col: 0})
    X, _, _ = prepare_features(work, label_col)
    model = joblib.load(args.model)
    X = add_derived_features(X, model)
    X = select_model_features(model, X)
    pred = model.predict(X)
    out["label"] = pred

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        classes = list(model.classes_)
        if args.task == "binary" and 1 in classes:
            out["score"] = proba[:, classes.index(1)]
        else:
            out["score"] = proba.max(axis=1)

    if args.task == "binary":
        thr = 0.5 if args.threshold is None else args.threshold
        if "score" in out:
            out["alert"] = (out["score"] >= thr).astype(int)
            out.loc[out["score"].isna(), "alert"] = (out["label"] == 1).astype(int)

    out.to_csv(args.output, index=False)
    print(f"wrote {len(out)} predictions to {args.output}")
    if "alert" in out:
        print(f"alerts at threshold {thr:.2f}: {int(out['alert'].sum())} "
              f"({100 * out['alert'].mean():.1f}%)")


if __name__ == "__main__":
    main()
