"""Validate the session-5 labeller against its own reference labels.

The session-5 capture office-day comes with its pcap, its label windows and a
reference flows file in which every flow already carries a label. We run the
tool in its two labelling modes and compare both the flows and the labels:

  default          host + time range (what the reference file uses)
  --strict-labels  the per-rule signature (what our Phase II dataset uses)
"""
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
REPORTS = os.path.join(BASE, "reports")
sys.path.insert(0, HERE)
from toolchain import BOCATA, ensure_session5  # noqa: E402

TMP = "/tmp/opencode/labeller"
S5 = os.path.join(BOCATA, "session_5")
PCAP = os.path.join(S5, "scenarios", "office-day.pcap")
LABELS = os.path.join(S5, "scenarios", "office-day.labels.csv")
REFERENCE = os.path.join(S5, "reference", "office-day.features.csv")
FEATURES = ["pkts", "bytes", "bytes_per_s", "pkts_per_s", "fwd_byte_share",
            "mean_pkt_size", "mean_iat", "std_iat", "syn_only_frac"]
KEYS = ["src_ip", "src_port", "dst_ip", "dst_port", "proto"]


def run(mode, strict, nids):
    os.makedirs(TMP, exist_ok=True)
    out = os.path.join(TMP, f"office-day-{mode}")
    conf = os.path.join(os.path.dirname(nids), "nids.conf")
    cmd = [nids, "--pcap", PCAP, "--labels", LABELS, "--conf", conf,
           "--output", out]
    if strict:
        cmd.insert(1, "--strict-labels")
    subprocess.run(cmd, cwd=TMP, check=True, stdout=subprocess.DEVNULL)
    return pd.read_csv(out + ".flows_features.csv")


def compare(ref, ours):
    for d in (ref, ours):
        d["key"] = d[KEYS].astype(str).agg("|".join, axis=1)
    m = ref.merge(ours, on=["key", "duration"], suffixes=("_ref", "_our"))
    max_diff = {c: float(np.abs(m[c + "_ref"] - m[c + "_our"]).max())
                for c in FEATURES}
    ct = pd.crosstab(m["label_ref"], m["label_our"])
    recall = {c: round(float(ct.loc[c, c] / ct.loc[c].sum()), 3) for c in ct.index}
    agreement = float((m["label_ref"] == m["label_our"]).mean())
    return {"matched": int(len(m)), "agreement": round(agreement, 4),
            "recall": recall,
            "confusion": {r: {k: int(v) for k, v in ct.loc[r].items()} for r in ct.index},
            "feature_max_abs_diff": max_diff}


def main():
    nids = ensure_session5()
    ref = pd.read_csv(REFERENCE)
    result = {"reference": os.path.relpath(REFERENCE, BASE),
              "flows_reference": int(len(ref)), "modes": {}}
    for mode, strict in (("default", False), ("strict", True)):
        ours = run(mode, strict, nids)
        result["modes"][mode] = {"flows_ours": int(len(ours)), **compare(ref, ours)}
        r = result["modes"][mode]
        print(f"{mode:8s} flows={r['flows_ours']} matched={r['matched']} "
              f"agreement={r['agreement']:.4f} recall={r['recall']}")

    path = os.path.join(REPORTS, "metrics_p2_labeller.json")
    with open(path, "w") as f:
        json.dump(result, f, indent=2)
    print("wrote", path)


if __name__ == "__main__":
    main()
