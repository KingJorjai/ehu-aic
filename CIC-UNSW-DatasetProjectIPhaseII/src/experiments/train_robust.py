"""Train a parameter-diverse model and compare it on the shift/stress benchmark.

Adds a broad plausible sweep to TRAIN only (never to the benchmark), plus an
`iat_cv` ratio feature, and compares against the original models.
"""
import glob, json, os, subprocess, sys
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import f1_score, accuracy_score

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(HERE))
REPORTS = os.path.join(BASE, "reports")
MODELS = os.path.join(BASE, "models")
TMP = "/tmp/opencode/robust"
os.makedirs(TMP, exist_ok=True)
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from toolchain import ensure_session5, extract, GEN  # noqa: E402
from preprocess2 import load_phase2, prepare_features, model_pipeline

PATTERNS = ["synflood", "udpflood", "icmpflood", "dns", "reflection", "beacon", "httpflood"]
# Deliberately different from the shift/stress benchmark configs: the point is
# a genuine parameter shift, not re-testing the training combinations.
CONFIGS = [
    dict(rate=30, duration=25, events=60, background=180, bots=5),
    dict(rate=40, duration=40, events=80, background=240, bots=10),
]


NIDS = None


def ensure_tool():
    """Build the flow extractor in a scratch copy (see toolchain.py)."""
    global NIDS
    NIDS = ensure_session5()



def gen_extra():
    ensure_tool()
    files = []
    jobs = [("clean", None)] + [(p, p) for p in PATTERNS]
    for pat, parg in jobs:
        for i, c in enumerate(CONFIGS):
            for seed in (800, 801):
                name = f"{pat}_c{i}_s{seed}"
                pcap = os.path.join(TMP, name + ".pcap")
                args = [GEN, "--out", pcap, "--seed", str(seed),
                        "--background", str(c["background"]), "--events", str(c["events"])]
                if parg:
                    dur, bg = c["duration"], c["background"]
                    if parg == "beacon":
                        dur = max(dur, 5 * c["rate"])
                        bg = max(bg, dur + 60)
                    args += ["--pattern", parg, "--start", str(bg // 2), "--duration", str(dur),
                             "--rate", str(c["rate"]), "--bots", str(c["bots"])]
                subprocess.run(args, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                lab = pcap + ".labels.csv"
                subprocess.run(extract(NIDS, pcap, lab, os.path.join(TMP, name)), check=True,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                files.append(os.path.join(TMP, name + ".flows_features.csv"))
    return files


def build_features(df, label_col, extra=False):
    X, y, _ = prepare_features(df, label_col)
    if extra:
        X = X.copy()
        X["iat_cv"] = X["std_iat"] / (X["mean_iat"].abs() + 1e-6)
    return X, y


def eval_on_benchmark(model, kind):
    files = glob.glob(f"/tmp/opencode/shift/{kind}_*.flows_features.csv")
    Y, P = [], []
    for f in files:
        d = pd.read_csv(f)
        if "label" not in d.columns:
            d["label"] = "benign"
        d["label"] = d["label"].fillna("benign")
        X, y = build_features(d, "label", extra=True)
        Y.append((y != "benign").astype(int).to_numpy())
        P.append(model.predict(X))
    Y = np.concatenate(Y); P = np.concatenate(P)
    far = ((P == 1) & (Y == 0)).sum() / max((Y == 0).sum(), 1)
    miss = ((P == 0) & (Y == 1)).sum() / max((Y == 1).sum(), 1)
    return {"n": int(len(Y)), "f1": float(f1_score(Y, P, average="macro", zero_division=0)),
            "accuracy": float(accuracy_score(Y, P)), "far": float(far), "miss": float(miss)}


def main():
    df = load_phase2(os.path.join(BASE, "phase2_flows_multi.csv"))
    y_m = df["label"].to_numpy()
    y_b = (y_m != "benign").astype(int)
    idx = np.arange(len(df))
    tr, tmp = train_test_split(idx, test_size=0.30, stratify=y_b, random_state=0)
    val, te = train_test_split(tmp, test_size=0.50, stratify=y_b[tmp], random_state=0)

    extra_files = gen_extra()
    extra = pd.concat([pd.read_csv(f) for f in extra_files], ignore_index=True)
    if "label" not in extra.columns:
        extra["label"] = "benign"
    extra["label"] = extra["label"].fillna("benign")
    extra = extra.drop(columns=["label_bin"], errors="ignore")

    base_train = df.iloc[tr].reset_index(drop=True)
    robust_train = pd.concat([base_train, extra], ignore_index=True)
    print("base train", len(base_train), "robust train", len(robust_train), "extra", len(extra))

    Xtr, ytr = build_features(robust_train, "label", extra=True)
    Xval, yval = build_features(df.iloc[val].reset_index(drop=True), "label", extra=True)
    ytr_b = (ytr != "benign").astype(int)
    yval_b = (yval != "benign").astype(int)

    mlp = model_pipeline(MLPClassifier(hidden_layer_sizes=(100,), max_iter=300, random_state=0), list(Xtr.columns))
    mlp.fit(Xtr, ytr_b)
    tree = model_pipeline(DecisionTreeClassifier(max_depth=20, class_weight="balanced", random_state=0), list(Xtr.columns))
    tree.fit(Xtr, ytr)

    joblib.dump(mlp, os.path.join(MODELS, "p2_binary_mlp_robust.pkl"))
    joblib.dump(tree, os.path.join(MODELS, "p2_multi_tree_robust.pkl"))

    # threshold at 95th percentile of benign validation scores
    sval = mlp.predict_proba(Xval[yval_b == 0])[:, 1]
    thr = float(np.percentile(sval, 95))

    out = {"threshold": thr, "n_base_train": int(len(base_train)),
           "n_robust_train": int(len(robust_train)), "extra": len(extra),
           "benchmark": {}}
    for kind in ("shift", "stress"):
        # robust binary at 0.5 and calibrated
        files = glob.glob(f"/tmp/opencode/shift/{kind}_*.flows_features.csv")
        Y, S = [], []
        for f in files:
            d = pd.read_csv(f)
            if "label" not in d.columns:
                d["label"] = "benign"
            d["label"] = d["label"].fillna("benign")
            X, y = build_features(d, "label", extra=True)
            Y.append((y != "benign").astype(int).to_numpy())
            S.append(mlp.predict_proba(X)[:, 1])
        Y = np.concatenate(Y); S = np.concatenate(S)
        res = {}
        for name, t in (("0.5", 0.5), (f"thr_{thr:.3f}", thr)):
            P = (S >= t).astype(int)
            res[name] = {
                "f1": float(f1_score(Y, P, average="macro", zero_division=0)),
                "far": float(((P == 1) & (Y == 0)).sum() / max((Y == 0).sum(), 1)),
                "miss": float(((P == 0) & (Y == 1)).sum() / max((Y == 1).sum(), 1)),
            }
        # multiclass robust
        Ym, Pm = [], []
        for f in files:
            d = pd.read_csv(f)
            if "label" not in d.columns:
                d["label"] = "benign"
            d["label"] = d["label"].fillna("benign")
            X, y = build_features(d, "label", extra=True)
            Ym.append(y.to_numpy()); Pm.append(tree.predict(X))
        Ym = np.concatenate(Ym); Pm = np.concatenate(Pm)
        labels = sorted(set(Ym) | set(Pm) | {"benign"})
        res["multi_f1"] = float(f1_score(Ym, Pm, average="macro", zero_division=0, labels=labels))
        out["benchmark"][kind] = res
        print(kind, res)

    # ---- final comparison: baseline vs robust on the three sets ----
    def load_frames(kind):
        frames = []
        for f in sorted(glob.glob(f"/tmp/opencode/shift/{kind}_*.flows_features.csv")):
            d = pd.read_csv(f)
            if "label" not in d.columns:
                d["label"] = "benign"
            frames.append(d.assign(label=d["label"].fillna("benign")))
        return frames

    def binary_metrics(model, frames, extra):
        Y, S = [], []
        for d in frames:
            X, y = build_features(d, "label", extra=extra)
            Y.append((y != "benign").astype(int).to_numpy())
            S.append(model.predict_proba(X)[:, 1])
        Y = np.concatenate(Y); S = np.concatenate(S); P = (S >= 0.5).astype(int)
        return [float(f1_score(Y, P, average="macro", zero_division=0)),
                float(((P == 1) & (Y == 0)).sum() / max((Y == 0).sum(), 1)),
                float(((P == 0) & (Y == 1)).sum() / max((Y == 1).sum(), 1))]

    def multi_metrics(model, frames, extra):
        Y, P = [], []
        for d in frames:
            X, y = build_features(d, "label", extra=extra)
            Y.append(y.to_numpy()); P.append(model.predict(X))
        Y = np.concatenate(Y); P = np.concatenate(P)
        return float(f1_score(Y, P, average="macro", zero_division=0))

    # baseline models: same split, no extra rows, no iat_cv
    Xb, yb = build_features(base_train, "label", extra=False)
    mlp_base = model_pipeline(MLPClassifier(hidden_layer_sizes=(100,), max_iter=300, random_state=0),
                              list(Xb.columns))
    mlp_base.fit(Xb, (yb != "benign").astype(int))
    tree_base = model_pipeline(DecisionTreeClassifier(max_depth=20, class_weight="balanced", random_state=0),
                               list(Xb.columns))
    tree_base.fit(Xb, yb)

    sets = {"indist": [df.iloc[te].reset_index(drop=True)],
            "shift": load_frames("shift"), "stress": load_frames("stress")}
    final = {}
    for name, frames in sets.items():
        final[name] = {
            "baseline_mlp": binary_metrics(mlp_base, frames, False),
            "robust_mlp": binary_metrics(mlp, frames, True),
            "baseline_tree_multi_f1": multi_metrics(tree_base, frames, False),
            "robust_tree_multi_f1": multi_metrics(tree, frames, True),
        }
        print(name, {k: (round(v, 3) if isinstance(v, float) else [round(x, 3) for x in v])
                     for k, v in final[name].items()})
    with open(os.path.join(REPORTS, "metrics_p2_robust_final.json"), "w") as f:
        json.dump(final, f, indent=2)

    path = os.path.join(REPORTS, "metrics_p2_robust.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print("wrote", path)


if __name__ == "__main__":
    main()