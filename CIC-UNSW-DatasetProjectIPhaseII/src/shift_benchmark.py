"""Plausible-shift vs stress benchmark for cross-group generalisation.

Generates pcaps with parameters inside the generator's documented envelope
(shift) and at valid but extreme edges (stress), validates each capture,
extracts flows with our tool and evaluates the saved Phase II models.
"""
import glob, json, os, subprocess, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score, accuracy_score
import joblib

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
REPORTS = os.path.join(BASE, "reports")
FIGS = os.path.join(REPORTS, "figs")
TMP = "/tmp/opencode/shift"
os.makedirs(TMP, exist_ok=True)
os.makedirs(FIGS, exist_ok=True)
sys.path.insert(0, HERE)
from preprocess2 import prepare_features

GEN = "/home/jorjai/Documents/AIC/bocata-de-jamon/session_6/gen_traffic"
NIDS = "/tmp/opencode/s3test/nids"
PATTERNS = ["synflood", "udpflood", "icmpflood", "dns", "reflection", "beacon", "httpflood"]

# plausible shift: within the man page / default envelope
SHIFT = [
    dict(rate=20, duration=20, events=40, background=120, bots=1),
    dict(rate=60, duration=30, events=100, background=300, bots=20),
]
# valid but extreme edges: robustness, not an estimate of other groups
STRESS = [
    dict(rate=5, duration=60, events=40, background=600, bots=1),
    dict(rate=100, duration=5, events=200, background=60, bots=50),
]


def ensure_tool():
    if os.path.exists(NIDS):
        return
    src = "/home/jorjai/Documents/AIC/bocata-de-jamon/session_3"
    subprocess.run(["rm", "-rf", "/tmp/opencode/s3test"], check=True)
    subprocess.run(["cp", "-r", src, "/tmp/opencode/s3test"], check=True)
    subprocess.run(["make"], cwd="/tmp/opencode/s3test", check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def valid_cfg(pattern, c):
    """Hard validity checks (source limits + capture geometry)."""
    if c.get("payload", 0) > 1400:
        return False
    if c["bots"] > 245:
        return False
    if c.get("start", c["background"] // 2) + c["duration"] > c["background"] + 5:
        return False
    if pattern != "clean":
        if pattern == "beacon" and c["duration"] / max(c["rate"], 1) < 3:
            return False
        if c["rate"] * c["duration"] < 1:
            return False
    ratio = c["events"] / c["background"]
    if not (0.05 <= ratio <= 3.5):
        return False
    return True


def adjust_cfg(pattern, c):
    """Beacon needs several periods and enough capture to contain them."""
    c = dict(c)
    if pattern == "beacon":
        c["duration"] = max(c["duration"], 5 * c["rate"])
        c["start"] = 30
        c["background"] = max(c["background"], c["start"] + c["duration"] + 30)
    return c


def gen(name, pattern, c, seed, payload=0):
    pcap = os.path.join(TMP, name + ".pcap")
    pattern_arg = None if pattern == "clean" else pattern
    args = [GEN, "--out", pcap, "--seed", str(seed), "--background", str(c["background"]),
            "--events", str(c["events"])]
    if pattern_arg:
        start = c.get("start", c["background"] // 2)
        args += ["--pattern", pattern_arg, "--start", str(start), "--duration", str(c["duration"]),
                 "--rate", str(c["rate"]), "--bots", str(c["bots"])]
        if payload and pattern_arg in ("udpflood", "reflection"):
            args += ["--payload", str(payload)]
    subprocess.run(args, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    lab = pcap + ".labels.csv"
    rows = sum(1 for _ in open(lab)) - 1
    if pattern_arg and rows < 1:
        return None, "no attack label"
    subprocess.run([NIDS, "--pcap", pcap, "--output", os.path.join(TMP, name),
                    "--labels", lab], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    flows = os.path.join(TMP, name + ".flows_features.csv")
    if pattern_arg and (sum(1 for _ in open(flows)) - 1) < 1:
        return None, "no flow"
    return flows, None


def eval_file(path, mlp, tree):
    d = pd.read_csv(path)
    if "label" not in d.columns:
        d["label"] = "benign"
    if "label_bin" not in d.columns:
        d["label_bin"] = 0
    d["label"] = d["label"].fillna("benign")
    d["label_bin"] = d["label_bin"].fillna(0).astype(int)
    X, y_m, _ = prepare_features(d, "label")
    y_b = (y_m != "benign").astype(int).to_numpy()
    p_b = mlp.predict(X)
    p_m = tree.predict(X)
    labels_m = sorted(set(y_m) | set(p_m) | {"benign"})
    return y_b, p_b, y_m.to_numpy(), p_m, labels_m


def main():
    ensure_tool()
    mlp = joblib.load(os.path.join(BASE, "models", "p2_binary_mlp.pkl"))
    tree = joblib.load(os.path.join(BASE, "models", "p2_multi_tree.pkl"))

    out = {"shift": {"per_file": {}, "aggregate": None},
           "stress": {"per_file": {}, "aggregate": None},
           "invalid": []}

    for kind, cfgs, seeds in (("shift", SHIFT, (600, 601)), ("stress", STRESS, (700,))):
        Yb, Pb, Ym, Pm = [], [], [], []
        labels_all = set()
        for pattern in ["clean"] + PATTERNS:
            for i, c in enumerate(cfgs):
                c = adjust_cfg(pattern, c)
                if not valid_cfg(pattern, c):
                    out["invalid"].append({"set": kind, "pattern": pattern, "cfg": c, "reason": "invalid"})
                    continue
                for seed in seeds:
                    name = f"{kind}_{pattern}_c{i}_s{seed}"
                    payload = 1000 if kind == "stress" and i == 1 else 0
                    flows, err = gen(name, pattern, c, seed, payload)
                    if err:
                        out["invalid"].append({"set": kind, "pattern": pattern, "seed": seed, "reason": err})
                        continue
                    yb, pb, ym, pm, labs = eval_file(flows, mlp, tree)
                    Yb.append(yb); Pb.append(pb); Ym.append(ym); Pm.append(pm)
                    labels_all.update(labs)
                    f1b = f1_score(yb, pb, average="macro", zero_division=0)
                    f1m = f1_score(ym, pm, average="macro", zero_division=0, labels=labs)
                    out[kind]["per_file"][name] = {
                        "pattern": pattern, "n": int(len(yb)),
                        "binary_f1": float(f1b), "multi_f1": float(f1m),
                        "accuracy": float(accuracy_score(yb, pb)),
                        "miss": float(((pb == 0) & (yb == 1)).sum() / max((yb == 1).sum(), 1)),
                        "far": float(((pb == 1) & (yb == 0)).sum() / max((yb == 0).sum(), 1)),
                    }
        if Yb:
            Yb = np.concatenate(Yb); Pb = np.concatenate(Pb)
            Ym = np.concatenate(Ym); Pm = np.concatenate(Pm)
            labels = sorted(labels_all)
            out[kind]["aggregate"] = {
                "n": int(len(Yb)),
                "binary_f1": float(f1_score(Yb, Pb, average="macro", zero_division=0)),
                "multi_f1": float(f1_score(Ym, Pm, average="macro", zero_division=0, labels=labels)),
                "accuracy": float(accuracy_score(Yb, Pb)),
                "miss": float(((Pb == 0) & (Yb == 1)).sum() / max((Yb == 1).sum(), 1)),
                "far": float(((Pb == 1) & (Yb == 0)).sum() / max((Yb == 0).sum(), 1)),
            }

    path = os.path.join(REPORTS, "metrics_p2_shift.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)

    # figure
    if out["shift"]["aggregate"] and out["stress"]["aggregate"]:
        fig, ax = plt.subplots(figsize=(6, 4))
        x = np.arange(2); w = 0.35
        ax.bar(x - w/2, [out["shift"]["aggregate"]["binary_f1"], out["stress"]["aggregate"]["binary_f1"]],
               width=w, label="binary")
        ax.bar(x + w/2, [out["shift"]["aggregate"]["multi_f1"], out["stress"]["aggregate"]["multi_f1"]],
               width=w, label="multi")
        ax.set_xticks(x); ax.set_xticklabels(["plausible shift", "stress"])
        ax.set_ylabel("macro-F1"); ax.legend(); ax.set_ylim(0, 1)
        fig.tight_layout(); fig.savefig(os.path.join(FIGS, "shift_stress.png")); plt.close(fig)

    print(json.dumps({k: out[k]["aggregate"] for k in ("shift", "stress")}, indent=2))
    print("invalid:", out["invalid"][:5], "..." if len(out["invalid"]) > 5 else "")
    print("wrote", path)


if __name__ == "__main__":
    main()