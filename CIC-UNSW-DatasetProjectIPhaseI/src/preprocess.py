import pandas as pd
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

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


def make_preprocessor(columns):
    numeric = Pipeline(
        [("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]
    )
    return ColumnTransformer([("num", numeric, columns)])
