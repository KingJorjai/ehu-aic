"""Preprocessing helpers for Phase II flow datasets."""
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder


PROTO_MAP = {"TCP": 6, "UDP": 17, "ICMP": 1}


def load_phase2(path):
    df = pd.read_csv(path)
    return df


def prepare_features(df, label_col):
    df = df.copy()
    # encode protocol as integer (course-level, no new dependency)
    if "proto" in df.columns:
        df["proto"] = df["proto"].map(PROTO_MAP).fillna(0).astype(int)
    # drop leaky identifiers
    drop = [c for c in ["src_ip", "dst_ip", "src_port", "dst_port", "t_start"] if c in df.columns]
    df = df.drop(columns=drop)
    y = df[label_col].copy()
    X = df.drop(columns=[label_col])
    # clip heavy tails (same spirit as Phase I)
    for c in ["duration", "bytes", "bytes_per_s", "pkts_per_s", "mean_iat"]:
        if c in X.columns:
            hi = X[c].quantile(0.999)
            X[c] = X[c].clip(lower=0, upper=hi)
    return X, y, X.columns.tolist()


def select_model_features(model, X):
    """Keep the columns the saved pipeline expects (11 vs 8 feature sets)."""
    expected = None
    try:
        expected = list(model.named_steps["pre"].feature_names_in_)
    except Exception:
        expected = getattr(model, "feature_names_in_", None)
    if expected is None:
        return X
    missing = [c for c in expected if c not in X.columns]
    if missing:
        raise ValueError(f"model expects missing columns: {missing}")
    return X[expected]


def make_preprocessor(columns):
    numeric = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    return ColumnTransformer([("num", numeric, columns)])


def model_pipeline(clf, columns, with_ohe_proto=False):
    # proto is already integer-encoded, so single numeric branch is enough
    numeric = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    pre = ColumnTransformer([("num", numeric, columns)])
    from sklearn.pipeline import Pipeline as P
    return P([("pre", pre), ("clf", clf)])