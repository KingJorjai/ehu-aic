import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "CIC-UNSW-DataProjectIPhaseI.csv"
LABELS = BASE / "CIC-UNSW-LabelsProjectIPhaseI.csv"

CONST_COLS = [
    "Bwd PSH Flags",
    "Fwd URG Flags",
    "Bwd URG Flags",
    "URG Flag Count",
    "CWR Flag Count",
    "ECE Flag Count",
    "Fwd Bytes/Bulk Avg",
    "Fwd Packet/Bulk Avg",
    "Fwd Bulk Rate Avg",
]

CLIP_COLS = [
    "Flow Duration",
    "Flow Bytes/s",
    "Flow Packets/s",
    "Fwd IAT Total",
    "Bwd IAT Total",
]

# Exact duplicates found by pairwise |corr| > 0.9999 (60k-row scan).
DUPES = [
    "Bwd Header Length",  # == Total Bwd packets
    "Fwd Segment Size Avg",  # == Fwd Packet Length Mean
    "Bwd Segment Size Avg",  # == Bwd Packet Length Mean
]

# Domain ratios: variability of inter-arrival times (extra "exogenous" view).
RATIO_PAIRS = [
    ("Flow IAT Std", "Flow IAT Mean"),
    ("Fwd IAT Std", "Fwd IAT Mean"),
    ("Bwd IAT Std", "Bwd IAT Mean"),
]

CLASS_NAMES = {
    0: "Benign",
    1: "Analysis",
    2: "Backdoor",
    3: "DoS",
    4: "Exploits",
    5: "Fuzzers",
    6: "Generic",
    7: "Recon",
    8: "Shellcode",
    9: "Worms",
}


def load_data(nrows=None):
    X = pd.read_csv(DATA, nrows=nrows) if nrows else pd.read_csv(DATA)
    y = pd.read_csv(LABELS)["Label"]
    if nrows:
        y = y.iloc[:nrows]
    return X, y


def drop_constant_columns(df):
    return df.drop(columns=[c for c in CONST_COLS if c in df.columns])


def clean_noise(df):
    df = df.copy()
    for c in CLIP_COLS:
        if c in df.columns:
            hi = df[c].quantile(0.999)
            df[c] = df[c].clip(lower=0, upper=hi)
    return df


def add_ratio_features(df):
    """IAT variability ratios. Runs INSIDE the Pipeline (first step) so
    predict.py works on raw CSVs that lack these columns."""
    df = df.copy()
    for a, b in RATIO_PAIRS:
        if a in df.columns and b in df.columns:
            df[f"CV_{a}"] = df[a] / df[b].replace(0, np.nan)
    return df


def make_preprocessor(columns):
    numeric = Pipeline(
        [("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]
    )
    return ColumnTransformer([("num", numeric, columns)])


def model_pipeline(clf, base_columns, with_ratios=False):
    """Full pipeline: optional ratio creation -> impute+scale -> classifier.
    feature_names_in_ stays the RAW csv columns, so saved models accept
    raw blind-test files."""
    steps = []
    if with_ratios:
        steps.append(("ratios", FunctionTransformer(add_ratio_features, validate=False)))
        columns = base_columns + [f"CV_{a}" for a, _ in RATIO_PAIRS]
    else:
        columns = base_columns
    numeric = Pipeline(
        [("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]
    )
    steps.append(("pre", ColumnTransformer([("num", numeric, columns)])))
    steps.append(("clf", clf))
    return Pipeline(steps)


def prepare_features(df, with_ratios=False):
    """Drop constant + exact-duplicate columns, clip heavy tails,
    optionally add IAT variability ratios. Returns (df, columns)."""
    df = df.copy()
    df = df.drop(columns=[c for c in CONST_COLS + DUPES if c in df.columns])
    for c in CLIP_COLS:
        if c in df.columns:
            df[c] = df[c].clip(lower=0, upper=df[c].quantile(0.999))
    if with_ratios:
        for a, b in RATIO_PAIRS:
            if a in df.columns and b in df.columns:
                df[f"CV_{a}"] = df[a] / df[b].replace(0, np.nan)
    return df, df.columns.tolist()


def jitter_minority(df, y, target=4000, noise=0.01, seed=0):
    """Top up rare classes with Gaussian-jittered copies (1% of feature
    std). No new dependency. MUST be applied inside CV folds / before the
    final fit, never before splitting (that would leak)."""
    rng = np.random.RandomState(seed)
    Xo, yo = [df.reset_index(drop=True)], [y.reset_index(drop=True)]
    std = df.std().replace(0, 1).to_numpy()
    for c in sorted(y.unique()):
        m = (y.to_numpy() == c)
        if m.sum() < target:
            need = target - m.sum()
            base = df.to_numpy()[m]
            rep = base[rng.randint(0, m.sum(), size=need)]
            Xo.append(pd.DataFrame(
                rep + rng.normal(0, noise * std, size=rep.shape), columns=df.columns))
            yo.append(pd.Series([c] * need))
    return pd.concat(Xo, ignore_index=True), pd.concat(yo, ignore_index=True)
