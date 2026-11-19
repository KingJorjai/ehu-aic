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

# feature set: drop IPs (leakage), keep the rest except labels.
# BASE_FEATURES is fixed on purpose: the delivered models, the frozen cross-group
# results and every published number are built on these 11 columns, so adding new
# extractor columns must not silently change them.
BASE_FEATURES = ["proto", "duration", "pkts", "bytes", "bytes_per_s", "pkts_per_s",
                 "fwd_byte_share", "mean_pkt_size", "mean_iat", "std_iat", "syn_only_frac"]
EXTRA_FEATURES = ["min_seg_size", "pkt_len_std", "psh_frac", "init_win_bytes"]

missing = [c for c in BASE_FEATURES if c not in df.columns]
if missing:
    print(f"missing base features: {missing}", file=sys.stderr)
    sys.exit(1)
feature_cols = BASE_FEATURES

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

# extended dataset: base + the four packet-shape columns of the extractor.
# Written alongside, never instead of, the delivered datasets.
if all(c in df.columns for c in EXTRA_FEATURES):
    ext = BASE_FEATURES + EXTRA_FEATURES
    df[ext + ["label"]].to_csv(os.path.join(OUT, "phase2_flows_multi_ext.csv"), index=False)
    df[ext + ["label_bin"]].to_csv(os.path.join(OUT, "phase2_flows_bin_ext.csv"), index=False)
    with open(os.path.join(OUT, "features_ext.txt"), "w") as f:
        f.write("\n".join(ext) + "\n")
    print("extended dataset:", len(ext), "features ->", "phase2_flows_{bin,multi}_ext.csv")
else:
    print("no packet-shape columns in the flow files; extended dataset skipped")

print("rows:", len(df))
print(df["label"].value_counts().to_string())
print("features:", len(feature_cols))
print("files:", os.path.join(OUT, "phase2_flows_multi.csv"), os.path.join(OUT, "phase2_flows_bin.csv"))