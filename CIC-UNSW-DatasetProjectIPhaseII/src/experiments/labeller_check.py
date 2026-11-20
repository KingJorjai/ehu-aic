"""Validate the session-5 labeller against its own reference files.

The session-5 capture office-day comes with its pcap, its label windows and a
reference with the expected flow table and window table. We run the tool once
(there is a single labelling mode) and compare both tables.
"""
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(HERE))
REPORTS = os.path.join(BASE, "reports")
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from toolchain import BOCATA, ensure_session5  # noqa: E402

TMP = "/tmp/opencode/labeller"
S5 = os.path.join(BOCATA, "session_5")
PCAP = os.path.join(S5, "scenarios", "office-day.pcap")
LABELS = os.path.join(S5, "scenarios", "office-day.labels.csv")
REF_FLOWS = os.path.join(S5, "reference", "office-day.features.csv")
REF_WINDOWS = os.path.join(S5, "reference", "office-day.windows.csv")
FEATURES = ["pkts", "bytes", "bytes_per_s", "pkts_per_s", "fwd_byte_share",
            "mean_pkt_size", "mean_iat", "std_iat", "syn_only_frac"]
KEYS = ["src_ip", "src_port", "dst_ip", "dst_port", "proto"]


def main():
    nids = ensure_session5()
    os.makedirs(TMP, exist_ok=True)
    out = os.path.join(TMP, "office-day")
    conf = os.path.join(os.path.dirname(nids), "nids.conf")
    subprocess.run([nids, "--pcap", PCAP, "--labels", LABELS, "--conf", conf,
                    "--output", out], cwd=TMP, check=True,
                   stdout=subprocess.DEVNULL)

    ref = pd.read_csv(REF_FLOWS)
    ours = pd.read_csv(out + ".flows_features.csv")
    for d in (ref, ours):
        d["key"] = d[KEYS].astype(str).agg("|".join, axis=1)
    m = ref.merge(ours, on=["key", "duration"], suffixes=("_ref", "_our"))
    off = m[m["label_ref"] != m["label_our"]]

    ct = pd.crosstab(m["label_ref"], m["label_our"])
    flows = {
        "reference": int(len(ref)),
        "matched": int(len(m)),
        "agreement": round(float((m["label_ref"] == m["label_our"]).mean()), 4),
        "recall": {c: round(float(ct.loc[c, c] / ct.loc[c].sum()), 3) for c in ct.index},
        "feature_max_abs_diff": {c: float(np.abs(m[c + "_ref"] - m[c + "_our"]).max())
                                 for c in FEATURES},
        "differences": [{"rule_ref": r, "rule_our": o, "src": s, "dst": d,
                         "dst_port": int(p)}
                        for r, o, s, d, p in off[["label_ref", "label_our", "src_ip_ref",
                                                  "dst_ip_ref", "dst_port_ref"]].itertuples(index=False)],
    }

    wref = pd.read_csv(REF_WINDOWS)
    wours = pd.read_csv(out + ".window_feature.csv")
    mw = wref.merge(wours, on=["window_start", "host"], suffixes=("_ref", "_our"))
    windows = {
        "reference": int(len(wref)),
        "matched": int(len(mw)),
        "agreement": round(float((mw["label_ref"].fillna("benign")
                                  == mw["label_our"].fillna("benign")).mean()), 4),
    }

    result = {"reference": os.path.relpath(REF_FLOWS, BASE),
              "flows": flows, "windows": windows}
    with open(os.path.join(REPORTS, "metrics_p2_labeller.json"), "w") as f:
        json.dump(result, f, indent=2)

    print(f"flows  {flows['matched']}/{flows['reference']} agreement={flows['agreement']}")
    print(f"windows {windows['matched']}/{windows['reference']} agreement={windows['agreement']}")
    print("differences:", flows["differences"])


if __name__ == "__main__":
    main()
