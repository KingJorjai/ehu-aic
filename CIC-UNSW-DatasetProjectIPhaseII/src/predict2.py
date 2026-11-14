"""Predict labels for a Phase II flow CSV using a saved model."""
import argparse, os, sys
import pandas as pd
import joblib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocess2 import prepare_features

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--task", choices=["binary", "multi"], default="binary")
    args = ap.parse_args()
    label_col = "label_bin" if args.task == "binary" else "label"
    df = pd.read_csv(args.input)
    X, _, _ = prepare_features(df, label_col) if label_col in df.columns else prepare_features(df.assign(**{label_col: 0}), label_col)
    model = joblib.load(args.model)
    # robust models were trained with the iat_cv ratio feature
    expected = None
    try:
        expected = model.named_steps["pre"].feature_names_in_
    except Exception:
        expected = getattr(model, "feature_names_in_", None)
    if expected is not None and "iat_cv" in list(expected):
        X = X.copy()
        X["iat_cv"] = X["std_iat"] / (X["mean_iat"].abs() + 1e-6)
    pred = model.predict(X)
    out = pd.DataFrame({"Label": pred})
    out.to_csv(args.output, index=False)
    print(f"wrote {len(out)} predictions to {args.output}")

if __name__ == "__main__":
    main()