"""Test the Phase I detector on our synthetic traffic (the reverse direction).

`compare_phases.py` answers one half of the question: it trains our ten mapped
features on the CIC-UNSW data of Phase I. This script answers the other half.
It runs CICFlowMeter (`cicflowmeter`) over our generated pcaps, maps its 76
columns to the 67 the Phase I pipelines expect, and scores those flows with the
Phase I models -- traffic they have never seen, from a different generator and a
different extractor.

Labels are not joined flow by flow: our extractor and CICFlowMeter segment the
same capture differently (73 flows against 37 on `clean_s1`), so a join would
silently drop or duplicate rows. What we report instead is the share of each
capture's flows that raise an alarm:

  * the 5 clean captures give a false-alarm rate with no labels at all;
  * the flood captures are attack-dominated (98.6 % of the flows in `synflood`),
    so their alarm rate is an upper bound on recall and a lower bound on FAR.

The same statistic is computed for our delivered tree on its own extractor, so
both pipelines are measured on the same capture with its native features.

    python src/phase1_on_phase2.py
"""
import csv
import glob
import json
import os
import re
import sys

import joblib
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(HERE))
REPO = os.path.dirname(BASE)
PH1 = os.path.join(REPO, "CIC-UNSW-DatasetProjectIPhaseI")
REPORTS = os.path.join(BASE, "reports")
DATA = os.path.join(BASE, "data")
TMP = os.environ.get("AIC_TMP", "/tmp/opencode")
os.makedirs(TMP, exist_ok=True)

sys.path.insert(0, os.path.join(PH1, "src"))  # the Phase I pipeline pickle needs it
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from preprocess2 import prepare_features, select_model_features  # noqa: E402

META = ("src_ip", "dst_ip", "src_port", "dst_port", "protocol", "timestamp")

# CICFlowMeter (cicflowmeter 0.5) -> the names the Phase I models were trained on.
# Everything that survives normalisation is matched automatically; these are the
# remaining 41 pairs, checked by hand against the 76-column CIC-UNSW header.
MAP = {
    "flow_byts_s": "Flow Bytes/s", "flow_pkts_s": "Flow Packets/s",
    "fwd_pkts_s": "Fwd Packets/s", "bwd_pkts_s": "Bwd Packets/s",
    "tot_fwd_pkts": "Total Fwd Packet", "tot_bwd_pkts": "Total Bwd packets",
    "totlen_fwd_pkts": "Total Length of Fwd Packet",
    "totlen_bwd_pkts": "Total Length of Bwd Packet",
    "fwd_pkt_len_max": "Fwd Packet Length Max", "fwd_pkt_len_min": "Fwd Packet Length Min",
    "fwd_pkt_len_mean": "Fwd Packet Length Mean", "fwd_pkt_len_std": "Fwd Packet Length Std",
    "bwd_pkt_len_max": "Bwd Packet Length Max", "bwd_pkt_len_min": "Bwd Packet Length Min",
    "bwd_pkt_len_mean": "Bwd Packet Length Mean", "bwd_pkt_len_std": "Bwd Packet Length Std",
    "pkt_len_max": "Packet Length Max", "pkt_len_min": "Packet Length Min",
    "pkt_len_mean": "Packet Length Mean", "pkt_len_std": "Packet Length Std",
    "pkt_len_var": "Packet Length Variance", "pkt_size_avg": "Average Packet Size",
    "fwd_header_len": "Fwd Header Length", "bwd_header_len": "Bwd Header Length",
    "fwd_iat_tot": "Fwd IAT Total", "bwd_iat_tot": "Bwd IAT Total",
    "fin_flag_cnt": "FIN Flag Count", "syn_flag_cnt": "SYN Flag Count",
    "rst_flag_cnt": "RST Flag Count", "psh_flag_cnt": "PSH Flag Count",
    "ack_flag_cnt": "ACK Flag Count", "urg_flag_cnt": "URG Flag Count",
    "ece_flag_cnt": "ECE Flag Count",
    "init_fwd_win_byts": "FWD Init Win Bytes", "init_bwd_win_byts": "Bwd Init Win Bytes",
    "fwd_byts_b_avg": "Fwd Bytes/Bulk Avg", "fwd_pkts_b_avg": "Fwd Packet/Bulk Avg",
    "bwd_byts_b_avg": "Bwd Bytes/Bulk Avg", "bwd_pkts_b_avg": "Bwd Packet/Bulk Avg",
    "fwd_blk_rate_avg": "Fwd Bulk Rate Avg", "bwd_blk_rate_avg": "Bwd Bulk Rate Avg",
    "subflow_fwd_pkts": "Subflow Fwd Packets", "subflow_bwd_pkts": "Subflow Bwd Packets",
    "subflow_fwd_byts": "Subflow Fwd Bytes", "subflow_bwd_byts": "Subflow Bwd Bytes",
}


def flows_from_pcap(pcap, out_csv):
    """CICFlowMeter over one capture.

    The 0.5.0 command line has two argparse bugs (the `--fields` default is a
    bool and the single-input assertion fires), so the session is driven directly
    and scapy reads the file without a BPF filter: that path needs tcpdump, which
    is not installed here.
    """
    from cicflowmeter.flow_session import FlowSession
    from scapy.sendrecv import AsyncSniffer

    session = FlowSession(output_mode="csv", output=out_csv, fields=None, verbose=False)
    sniffer = AsyncSniffer(offline=pcap, prn=session.process, store=False)
    sniffer.start()
    sniffer.join()
    session.flush_flows()
    return pd.read_csv(out_csv)


def to_phase1(df, expected):
    """Rename the CICFlowMeter columns and keep the ones the model expects.

    Two naming conventions meet here: `cicflowmeter` emits snake_case keys and the
    Phase I models were trained on the CICFlowMeter labels of CIC-UNSW
    ("Flow Duration", "Total Fwd Packet"). Everything that matches once the name
    is normalised is taken automatically; `MAP` settles the rest by hand.

    Units also differ: `cicflowmeter` reports durations and inter-arrival times in
    seconds (median flow 0.015 s) and CIC-UNSW in microseconds (median 1 122 us),
    so every time-valued column is scaled by 10^6. Without that conversion the
    Phase I models see near-zero times and the comparison is meaningless.
    """
    norm = lambda s: re.sub(r"[^a-z0-9]", "", s.lower().replace("_", " "))
    index = {norm(c): c for c in expected}
    out = pd.DataFrame(index=df.index)
    for src in df.columns:
        if src in META:
            continue
        target = MAP.get(src) or index.get(norm(src))
        if target and target not in out.columns:
            values = pd.to_numeric(df[src], errors="coerce")
            if re.search(r"(^flow_duration$|_iat_|^active_|^idle_)", src):
                values = values * 1e6  # cicflowmeter times are seconds, CIC-UNSW uses us
            out[target] = values
    missing = [c for c in expected if c not in out.columns]
    for c in missing:  # columns CICFlowMeter 0.5 does not emit
        out[c] = np.nan
    return out[expected], missing


def alarm_share(model, X):
    pred = model.predict(X)
    return float((pred != 0).mean())


def main():
    phase1 = {name: joblib.load(os.path.join(PH1, "models", f"{name}_full.pkl"))
              for name in ("tree", "mlp")}
    expected = list(phase1["tree"].named_steps["pre"].feature_names_in_)
    ours = joblib.load(os.path.join(BASE, "models", "p2_binary_tree.pkl"))

    out = {"mapping": {"sampled": len(MAP), "expected": len(expected)}, "captures": {}}
    for pcap in sorted(glob.glob(os.path.join(DATA, "*.pcap"))):
        name = os.path.basename(pcap)[:-5]
        cfm = flows_from_pcap(pcap, os.path.join(TMP, f"cfm_{name}.csv"))
        X, missing = to_phase1(cfm, expected)
        finite = float(np.isfinite(X.to_numpy(dtype=float)).mean())
        rec = {"cicflowmeter_flows": int(len(cfm)), "finite_share": round(finite, 3),
               "unmapped_features": len(missing)}
        rec["phase1_tree_alarm"] = round(alarm_share(phase1["tree"], X), 3)
        rec["phase1_mlp_alarm"] = round(alarm_share(phase1["mlp"], X), 3)
        own = pd.read_csv(os.path.join(DATA, name + ".flows_features.csv"))
        Xo, _, _ = prepare_features(own, "label")
        Xo = select_model_features(ours, Xo)
        rec["ours_flows"] = int(len(own))
        rec["ours_alarm"] = round(float((ours.predict(Xo) == 1).mean()), 3)
        out["captures"][name] = rec
        print(f"  {name:20s} cfm={rec['cicflowmeter_flows']:5d} "
              f"phase1-tree={rec['phase1_tree_alarm']:.3f} "
              f"phase1-mlp={rec['phase1_mlp_alarm']:.3f} ours={rec['ours_alarm']:.3f}")

    clean = {k: v for k, v in out["captures"].items() if k.startswith("clean")}
    attack = {k: v for k, v in out["captures"].items() if not k.startswith("clean")}
    mean = lambda rows, key: round(float(np.mean([r[key] for r in rows.values()])), 3) if rows else None
    out["summary"] = {
        "clean_captures": len(clean), "attack_captures": len(attack),
        "clean_far_phase1_tree": mean(clean, "phase1_tree_alarm"),
        "clean_far_phase1_mlp": mean(clean, "phase1_mlp_alarm"),
        "clean_far_ours": mean(clean, "ours_alarm"),
        "attack_alarm_phase1_tree": mean(attack, "phase1_tree_alarm"),
        "attack_alarm_phase1_mlp": mean(attack, "phase1_mlp_alarm"),
        "attack_alarm_ours": mean(attack, "ours_alarm"),
        "mean_finite_share": round(float(np.mean([r["finite_share"] for r in out["captures"].values()])), 3),
    }
    path = os.path.join(REPORTS, "metrics_p2_phase1_on_phase2.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out["summary"], indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
