import argparse
import sys
from pathlib import Path

import joblib
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    parser = argparse.ArgumentParser(description="Predict CIC-UNSW labels from a flow CSV.")
    parser.add_argument("--model", required=True, help="Path to a .pkl pipeline")
    parser.add_argument("--input", required=True, help="Input CSV with flow features and header")
    parser.add_argument("--output", required=True, help="Output CSV with one Label per row plus header")
    args = parser.parse_args()

    pipe = joblib.load(args.model)
    X = pd.read_csv(args.input)
    expected = list(pipe.feature_names_in_)
    missing = [c for c in expected if c not in X.columns]
    if missing:
        raise ValueError(f"Missing columns in input: {missing}")
    pred = pipe.predict(X[expected])
    pd.DataFrame({"Label": pred}).to_csv(args.output, index=False)
    print(f"Wrote {len(pred)} predictions to {args.output}")


if __name__ == "__main__":
    main()
