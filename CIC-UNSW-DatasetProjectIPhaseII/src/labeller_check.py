"""Validate the flow labeller against the session-5 reference labels.

The session-5 capture office-day comes with its pcap, its label windows and a
reference flows file in which every flow already carries a label. We run our
tool on the same pcap and compare both the flows and the labels.
"""
import json, os, subprocess, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
REPORTS = os.path.join(BASE, "reports")
TMP = "/tmp/opencode/labeller"
BOCATA = os.path.join(os.path.dirname(os.path.dirname(BASE)), "bocata-de-jamon")
S3 = os.path.join(BOCATA, "session_3")
S5 = os.path.join(BOCATA, "session_5")
PCAP = os.path.join(S5, "scenarios", "office-day.pcap")
LABELS = os.path.join(S5, "scenarios", "office-day.labels.csv")
REFERENCE = os.path.join(S5, "reference", "office-day.features.csv")
NIDS = os.path.join(TMP, "s3", "nids")
FEATURES = ["pkts", "bytes", "bytes_per_s", "pkts_per_s", "fwd_byte_share",
            "mean_pkt_size", "mean_iat", "std_iat", "syn_only_frac"]
KEYS = ["src_ip", "src_port", "dst_ip", "dst_port", "proto"]


def ensure_tool():
    if os.path.exists(NIDS):
        return
    subprocess.run(["rm", "-rf", TMP], check=True)
    subprocess.run(["mkdir", "-p", TMP], check=True)
    subprocess.run(["cp", "-r", S3, os.path.join(TMP, "s3")], check=True)
    subprocess.run(["make"], cwd=os.path.join(TMP, "s3"), check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def main():
    ensure_tool()
    out = os.path.join(TMP, "office-day")
    subprocess.run([NIDS, "--pcap", PCAP, "--labels", LABELS, "--output", out],
                   cwd=TMP, check=True, stdout=subprocess.DEVNULL)

    ref = pd.read_csv(REFERENCE)
    ours = pd.read_csv(out + ".flows_features.csv")
    for d in (ref, ours):
        d["key"] = d[KEYS].astype(str).agg("|".join, axis=1)

    m = ref.merge(ours, on=["key", "duration"], suffixes=("_ref", "_our"))
    max_diff = {c: float(np.abs(m[c + "_ref"] - m[c + "_our"]).max()) for c in FEATURES}

    ct = pd.crosstab(m["label_ref"], m["label_our"])
    supported = ["benign", "synflood", "beacon"]
    recall = {c: float(ct.loc[c, c] / ct.loc[c].sum())
              for c in supported if c in ct.index}
    ours_set = set(m["label_our"])
    unsupported = {c: int(ct.loc[c].sum()) for c in ct.index if c not in ours_set | {"benign"}}

    result = {
        "reference": os.path.relpath(REFERENCE, BASE),
        "flows_reference": int(len(ref)),
        "flows_ours": int(len(ours)),
        "flows_matched": int(len(m)),
        "feature_max_abs_diff": max_diff,
        "labels": {c: {k: int(v) for k, v in ct.loc[c].items()} for c in ct.index},
        "recall": recall,
        "unsupported_rules": unsupported,
        "note": "portscan and sweep are outside the Phase II taxonomy and are "
                "reported as benign by design",
    }
    path = os.path.join(REPORTS, "metrics_p2_labeller.json")
    with open(path, "w") as f:
        json.dump(result, f, indent=2)

    print(f"flows ref/ours/matched: {len(ref)}/{len(ours)}/{len(m)}")
    print("max abs feature diff:", round(max(max_diff.values()), 6))
    print("recall:", {k: round(v, 3) for k, v in recall.items()})
    print("unsupported:", unsupported)
    print("wrote", path)


if __name__ == "__main__":
    main()
