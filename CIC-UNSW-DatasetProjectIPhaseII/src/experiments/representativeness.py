"""Compare generated flows with the session 3/5 reference captures (KS)."""
import glob, json, os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import ks_2samp

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(HERE))
REP = os.path.join(BASE, "reports")
FIGS = os.path.join(REP, "figs")
BOCATA = os.path.join(os.path.dirname(os.path.dirname(BASE)), "bocata-de-jamon")
FEATS = ["duration", "pkts", "bytes", "bytes_per_s", "pkts_per_s",
         "fwd_byte_share", "mean_pkt_size", "mean_iat", "std_iat", "syn_only_frac"]


def load_generated(prefix, label=None):
    files = sorted(glob.glob(os.path.join(BASE, "data", f"{prefix}_*.flows_features.csv")))
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    if label is not None and "label" in df.columns:
        df = df[df["label"] == label]
    return df


def compare(ref, gen):
    rows = {}
    for c in FEATS:
        a = ref[c].dropna().to_numpy()
        b = gen[c].dropna().to_numpy()
        if len(a) < 5 or len(b) < 5:
            continue
        s, p = ks_2samp(a, b)
        rows[c] = {"ks": float(s), "p": float(p),
                   "ref_mean": float(np.mean(a)), "gen_mean": float(np.mean(b))}
    return rows


def main():
    quiet = pd.read_csv(os.path.join(BOCATA, "session_3/reference/office-quiet.features.csv"))
    day = pd.read_csv(os.path.join(BOCATA, "session_5/reference/office-day.features.csv"))
    out = {}

    # background
    gen_bg = load_generated("clean")
    out["background_vs_office_quiet"] = {
        "n_ref": int(len(quiet)), "n_gen": int(len(gen_bg)),
        "per_feature": compare(quiet, gen_bg),
    }
    # synflood (single-source reference)
    gen_syn = load_generated("synflood", label="synflood")
    ref_syn = day[day["label"] == "synflood"]
    out["synflood_vs_office_day"] = {
        "n_ref": int(len(ref_syn)), "n_gen": int(len(gen_syn)),
        "per_feature": compare(ref_syn, gen_syn),
    }
    # beacon
    gen_bea = load_generated("beacon", label="beacon")
    ref_bea = day[day["label"] == "beacon"]
    out["beacon_vs_office_day"] = {
        "n_ref": int(len(ref_bea)), "n_gen": int(len(gen_bea)),
        "per_feature": compare(ref_bea, gen_bea),
    }

    for k, v in out.items():
        vals = [f["ks"] for f in v["per_feature"].values()]
        v["mean_ks"] = float(np.mean(vals))
        v["max_ks"] = float(np.max(vals))
        print(k, "mean_ks", round(v["mean_ks"], 3), "max_ks", round(v["max_ks"], 3))

    path = os.path.join(REP, "metrics_p2_representativeness.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)

    labels = ["background\nvs office-quiet", "synflood\nvs office-day", "beacon\nvs office-day"]
    keys = ["background_vs_office_quiet", "synflood_vs_office_day", "beacon_vs_office_day"]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.bar(labels, [out[k]["mean_ks"] for k in keys], color="#5B8DB8")
    ax.axhline(0.2, color="#C0504D", ls="--", lw=1, label="KS = 0.2")
    ax.set_ylabel("mean KS"); ax.set_ylim(0, 0.8); ax.legend(frameon=False)
    for i, k in enumerate(keys):
        ax.text(i, out[k]["mean_ks"] + 0.01, f"{out[k]['mean_ks']:.2f}", ha="center", fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, "p2_representativeness.png"), dpi=160); plt.close(fig)
    print("wrote", path)


if __name__ == "__main__":
    main()