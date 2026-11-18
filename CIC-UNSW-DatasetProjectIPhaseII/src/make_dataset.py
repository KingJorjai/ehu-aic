#!/usr/bin/env python
"""Build Phase II datasets (binary + multiclass) from generated flows."""
import glob, os, sys
import pandas as pd
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
DATA = os.path.join(BASE, "data")
OUT = BASE

files = sorted(glob.glob(os.path.join(DATA, "*.flows_features.csv")))
if not files:
    print("no flow files found", file=sys.stderr); sys.exit(1)

dfs = []
for f in files:
    d = pd.read_csv(f)
    if "label" not in d.columns:
        d["label"] = "benign"
    d["label"] = d["label"].fillna("benign")
    if "label_bin" not in d.columns:
        # the session-5 tool writes only the class name; derive the binary flag
        d["label_bin"] = (d["label"] != "benign").astype(int)
    d["label_bin"] = d["label_bin"].fillna(0).astype(int)
    dfs.append(d)
df = pd.concat(dfs, ignore_index=True)

# sanity
assert df["label"].isna().sum() == 0
assert not np.isinf(df.select_dtypes(include="number").to_numpy()).any()

# feature set: drop IPs (leakage), keep the rest except labels
drop_cols = ["src_ip", "dst_ip", "src_port", "dst_port", "t_start"]
feature_cols = [c for c in df.columns if c not in drop_cols + ["label", "label_bin"]]

# multiclass: label as string
multi = df[feature_cols + ["label"]].copy()
multi.to_csv(os.path.join(OUT, "phase2_flows_multi.csv"), index=False)

# binary
bin_ = df[feature_cols + ["label_bin"]].copy()
bin_.to_csv(os.path.join(OUT, "phase2_flows_bin.csv"), index=False)

with open(os.path.join(OUT, "features.txt"), "w") as f:
    f.write("\n".join(feature_cols) + "\n")
with open(os.path.join(OUT, "features_robust.txt"), "w") as f:
    f.write("\n".join(feature_cols + ["iat_cv"]) + "\n")

print("rows:", len(df))
print(df["label"].value_counts().to_string())
print("features:", len(feature_cols))
print("files:", os.path.join(OUT, "phase2_flows_multi.csv"), os.path.join(OUT, "phase2_flows_bin.csv"))