"""Drift check: training sweep vs a held-out seed, per pattern and feature.

Generates one new-seed pcap per pattern, extracts flows with our tool, and
runs a Kolmogorov-Smirnov test per feature. Also plots a joint PCA 2D.
"""
import glob, json, os, subprocess, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import ks_2samp
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
DATA = os.path.join(BASE, "data")
REPORTS = os.path.join(BASE, "reports")
FIGS = os.path.join(REPORTS, "figs")
TMP = "/tmp/opencode/drift"
os.makedirs(TMP, exist_ok=True)
os.makedirs(FIGS, exist_ok=True)

GEN = "/home/jorjai/Documents/AIC/bocata-de-jamon/session_6/gen_traffic"
NIDS = "/tmp/opencode/s3test/nids"
PATTERNS = ["synflood", "udpflood", "icmpflood", "dns", "reflection", "beacon", "httpflood"]


def ensure_tool():
    if os.path.exists(NIDS):
        return
    src = "/home/jorjai/Documents/AIC/bocata-de-jamon/session_3"
    subprocess.run(["rm", "-rf", "/tmp/opencode/s3test"], check=True)
    subprocess.run(["cp", "-r", src, "/tmp/opencode/s3test"], check=True)
    subprocess.run(["make"], cwd="/tmp/opencode/s3test", check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def gen_and_extract(name, args):
    pcap = os.path.join(TMP, name + ".pcap")
    subprocess.run([GEN, "--out", pcap] + args, check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run([NIDS, "--pcap", pcap, "--output", os.path.join(TMP, name),
                    "--labels", pcap + ".labels.csv"], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return os.path.join(TMP, name + ".flows_features.csv")


def numeric_features(df):
    d = df.copy()
    if "proto" in d.columns:
        d["proto"] = d["proto"].map({"TCP": 6, "UDP": 17, "ICMP": 1}).fillna(0)
    cols = [c for c in d.columns if c not in ("src_ip", "dst_ip", "src_port", "dst_port",
                                              "label", "label_bin", "t_start")]
    return d[cols]


def main():
    ensure_tool()
    results = {"per_pattern": {}, "features": None}

    train_all, unseen_all = [], []
    for pat in ["clean"] + PATTERNS:
        train_files = sorted(glob.glob(os.path.join(DATA, f"{pat}_*.flows_features.csv")))
        if not train_files:
            continue
        train = pd.concat([pd.read_csv(f) for f in train_files], ignore_index=True)
        if pat == "clean":
            args = ["--seed", "91", "--background", "120", "--events", "40"]
        else:
            args = ["--seed", "91", "--background", "120", "--events", "40",
                    "--pattern", pat, "--start", "60", "--duration", "20", "--rate", "30", "--bots", "1"]
        f = gen_and_extract(f"unseen_{pat}_s91", args)
        unseen = pd.read_csv(f)
        Xtr, Xun = numeric_features(train), numeric_features(unseen)
        feats = [c for c in Xtr.columns if c in Xun.columns]
        per_feat = {}
        for c in feats:
            a, b = Xtr[c].dropna().to_numpy(), Xun[c].dropna().to_numpy()
            if len(a) < 5 or len(b) < 5:
                continue
            stat, p = ks_2samp(a, b)
            per_feat[c] = {"ks": float(stat), "p": float(p)}
        ks_vals = [v["ks"] for v in per_feat.values()]
        p_vals = [v["p"] for v in per_feat.values()]
        results["per_pattern"][pat] = {
            "n_train": int(len(train)), "n_unseen": int(len(unseen)),
            "mean_ks": float(np.mean(ks_vals)) if ks_vals else None,
            "max_ks": float(np.max(ks_vals)) if ks_vals else None,
            "frac_p_lt_005": float(np.mean(np.array(p_vals) < 0.05)) if p_vals else None,
            "per_feature": per_feat,
        }
        train_all.append(Xtr)
        unseen_all.append(Xun)

    results["features"] = list(train_all[0].columns)
    # joint PCA 2D
    n = min(len(train_all[0]), 4000)
    tr = pd.concat(train_all, ignore_index=True).sample(n=n, random_state=0)
    un = pd.concat(unseen_all, ignore_index=True)
    allx = pd.concat([tr, un], ignore_index=True).replace([np.inf, -np.inf], np.nan).fillna(0)
    Z = PCA(n_components=2).fit_transform(StandardScaler().fit_transform(allx))
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.scatter(Z[:n, 0], Z[:n, 1], s=5, alpha=0.4, label="train sweep")
    ax.scatter(Z[n:, 0], Z[n:, 1], s=5, alpha=0.4, label="unseen seed 91")
    ax.legend(); ax.set_title("PCA 2D: train vs unseen-seed flows")
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, "drift_pca.png")); plt.close(fig)

    path = os.path.join(REPORTS, "metrics_p2_drift.json")
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    for pat, v in results["per_pattern"].items():
        print(f"{pat:12s} mean_ks={v['mean_ks']:.3f} max_ks={v['max_ks']:.3f} p<.05={v['frac_p_lt_005']:.2f}")
    print("wrote", path)


if __name__ == "__main__":
    main()