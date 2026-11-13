"""Rare-class boost: add extra beacon/icmpflood pcaps to TRAIN only."""
import glob, json, os, subprocess, sys
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import f1_score, accuracy_score, recall_score

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
REPORTS = os.path.join(BASE, "reports")
TMP = "/tmp/opencode/rare_boost"
os.makedirs(TMP, exist_ok=True)
sys.path.insert(0, HERE)
from preprocess2 import load_phase2, prepare_features, model_pipeline

GEN = "/home/jorjai/Documents/AIC/bocata-de-jamon/session_6/gen_traffic"
NIDS = "/tmp/opencode/s3test/nids"


def ensure_tool():
    if os.path.exists(NIDS):
        return
    src = "/home/jorjai/Documents/AIC/bocata-de-jamon/session_3"
    subprocess.run(["rm", "-rf", "/tmp/opencode/s3test"], check=True)
    subprocess.run(["cp", "-r", src, "/tmp/opencode/s3test"], check=True)
    subprocess.run(["make"], cwd="/tmp/opencode/s3test", check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def gen_extra():
    ensure_tool()
    files = []
    for seed in range(200, 210):
        # beacon
        name = f"beacon_extra_s{seed}"
        pcap = os.path.join(TMP, name + ".pcap")
        subprocess.run([GEN, "--out", pcap, "--seed", str(seed), "--background", "330",
                        "--events", "100", "--pattern", "beacon", "--start", "150",
                        "--duration", "300", "--rate", "20"], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run([NIDS, "--pcap", pcap, "--output", os.path.join(TMP, name),
                        "--labels", pcap + ".labels.csv"], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        files.append(os.path.join(TMP, name + ".flows_features.csv"))
        # icmpflood
        name = f"icmpflood_extra_s{seed}"
        pcap = os.path.join(TMP, name + ".pcap")
        subprocess.run([GEN, "--out", pcap, "--seed", str(seed), "--background", "120",
                        "--events", "40", "--pattern", "icmpflood", "--start", "60",
                        "--duration", "20", "--rate", "50", "--bots", "5"], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run([NIDS, "--pcap", pcap, "--output", os.path.join(TMP, name),
                        "--labels", pcap + ".labels.csv"], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        files.append(os.path.join(TMP, name + ".flows_features.csv"))
    return files


def main():
    df = load_phase2(os.path.join(BASE, "phase2_flows_multi.csv"))
    y_multi = df["label"].to_numpy()
    y_bin = (y_multi != "benign").astype(int)
    idx = np.arange(len(df))
    tr, tmp = train_test_split(idx, test_size=0.30, stratify=y_bin, random_state=0)
    val, te = train_test_split(tmp, test_size=0.50, stratify=y_bin[tmp], random_state=0)

    extra_files = gen_extra()
    extra = pd.concat([pd.read_csv(f) for f in extra_files], ignore_index=True)
    if "label" not in extra.columns:
        extra["label"] = "benign"
    extra["label"] = extra["label"].fillna("benign")
    extra = extra.drop(columns=["label_bin"], errors="ignore")

    def fit_eval(train_df, test_df, tag):
        Xtr, ytr_m, _ = prepare_features(train_df, "label")
        Xte, yte_m, _ = prepare_features(test_df, "label")
        ytr_b = (ytr_m != "benign").astype(int)
        yte_b = (yte_m != "benign").astype(int)
        tree = DecisionTreeClassifier(max_depth=20, class_weight="balanced", random_state=0)
        tree.fit(Xtr, ytr_m)
        pt = tree.predict(Xte)
        mlp = model_pipeline(MLPClassifier(hidden_layer_sizes=(100,), max_iter=300, random_state=0), list(Xtr.columns))
        mlp.fit(Xtr, ytr_b)
        pb = mlp.predict(Xte)
        rec = recall_score(yte_m, pt, average=None, labels=["beacon", "icmpflood"], zero_division=0)
        return {
            "tree_multi_f1": float(f1_score(yte_m, pt, average="macro", zero_division=0)),
            "tree_accuracy": float(accuracy_score(yte_m, pt)),
            "beacon_recall": float(rec[0]), "icmpflood_recall": float(rec[1]),
            "mlp_binary_f1": float(f1_score(yte_b, pb, average="macro", zero_division=0)),
            "n_train": int(len(train_df)), "n_test": int(len(test_df)),
        }

    base_train = df.iloc[tr].reset_index(drop=True)
    test = df.iloc[te].reset_index(drop=True)
    out = {"baseline": fit_eval(base_train, test, "base")}
    boosted_train = pd.concat([base_train, extra], ignore_index=True)
    out["boosted"] = fit_eval(boosted_train, test, "boost")
    out["extra_rows"] = int(len(extra))
    out["extra_counts"] = extra["label"].value_counts().to_dict()

    path = os.path.join(REPORTS, "metrics_p2_rare_boost.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))
    print("wrote", path)


if __name__ == "__main__":
    main()