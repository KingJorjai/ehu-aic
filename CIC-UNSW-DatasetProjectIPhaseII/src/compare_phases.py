"""Phase I vs Phase II comparison.

Two fair axes:
  (a) same data (CIC-UNSW), 76 features vs the 10 Phase-II-style mapped
      features -> isolates the feature representation;
  (b) same task (binary), each model on its own benchmark -> context only.
Operational metrics (model size, training and inference time) complete it.
"""
import json, os, sys, time
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
PH1 = os.path.join(os.path.dirname(BASE), "CIC-UNSW-DatasetProjectIPhaseI")
REP = os.path.join(BASE, "reports")
FIGS = os.path.join(REP, "figs")
TMP = "/tmp/opencode/phase_compare"
os.makedirs(TMP, exist_ok=True)

sys.path.insert(0, os.path.join(PH1, "src"))
from preprocess import load_data, prepare_features  # noqa: E402
sys.path.insert(0, HERE)
from preprocess2 import model_pipeline  # noqa: E402

RF_CFG = dict(n_estimators=200, max_depth=30, min_samples_leaf=4,
              max_features=0.3, class_weight="balanced_subsample",
              random_state=0, n_jobs=-1)
CONFIGS = [
    ("tree", DecisionTreeClassifier(max_depth=19, random_state=0)),
    ("rf", RandomForestClassifier(**RF_CFG)),
    ("mlp", MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=300, random_state=0)),
]


def binary_metrics(y, pred, proba):
    far = ((pred == 1) & (y == 0)).sum() / max((y == 0).sum(), 1)
    miss = ((pred == 0) & (y == 1)).sum() / max((y == 1).sum(), 1)
    return {"f1": float(f1_score(y, pred, average="macro")),
            "accuracy": float(accuracy_score(y, pred)),
            "far": float(far), "miss": float(miss),
            "auc": float(roc_auc_score(y, proba))}


def main():
    X, y = load_data()
    yb = (y != 0).astype(int)
    Xb, _ = prepare_features(X, with_ratios=False)
    Xtr, Xte, ytr, yte = train_test_split(Xb, yb, test_size=0.10, stratify=yb, random_state=0)
    yte_np = yte.to_numpy()
    out = {"phase1_76": {}, "mapped_10": {}, "phase2_11": {}}

    # ---- Phase I: existing 76-feature full models, collapsed to binary ----
    for name in ("tree", "rf", "mlp"):
        path = os.path.join(PH1, "models", f"{name}_full.pkl")
        model = joblib.load(path)
        t0 = time.time(); pred = model.predict(Xte); infer = time.time() - t0
        p = (pred != 0).astype(int)
        proba = model.predict_proba(Xte)
        classes = list(model.classes_)
        attack_cols = [i for i, c in enumerate(classes) if c != 0]
        out["phase1_76"][name] = {
            **binary_metrics(yte_np, p, proba[:, attack_cols].sum(1)),
            "n_features": 76, "model_mb": round(os.path.getsize(path) / 1e6, 2),
            "infer_s_1000": round(infer / len(yte) * 1000, 3),
        }

    # ---- mapped 10 Phase-II-style features on CIC-UNSW ----
    b = X["Total Length of Fwd Packet"] + X["Total Length of Bwd Packet"]
    p = X["Total Fwd Packet"] + X["Total Bwd packets"]
    M = pd.DataFrame({
        "duration": X["Flow Duration"] / 1e6,
        "pkts": p,
        "bytes": b,
        "bytes_per_s": X["Flow Bytes/s"],
        "pkts_per_s": X["Flow Packets/s"],
        "fwd_byte_share": X["Total Length of Fwd Packet"] / (b + 1e-9),
        "mean_pkt_size": b / (p + 1e-9),
        "mean_iat": X["Flow IAT Mean"] / 1e6,
        "std_iat": X["Flow IAT Std"] / 1e6,
        "syn_only_frac": X["SYN Flag Count"] / (p + 1e-9),
    }).replace([np.inf, -np.inf], np.nan)
    Xtr_m, Xte_m, ytr_m, yte_m = train_test_split(M, yb, test_size=0.10, stratify=yb, random_state=0)
    for name, clf in CONFIGS:
        pipe = model_pipeline(clf, list(M.columns))
        t0 = time.time(); pipe.fit(Xtr_m, ytr_m); train_s = time.time() - t0
        t0 = time.time(); pred = pipe.predict(Xte_m); infer = time.time() - t0
        proba = pipe.predict_proba(Xte_m)[:, 1]
        path = os.path.join(TMP, f"mapped_{name}.pkl"); joblib.dump(pipe, path)
        out["mapped_10"][name] = {
            **binary_metrics(yte_m.to_numpy(), pred, proba),
            "n_features": 10, "model_mb": round(os.path.getsize(path) / 1e6, 2),
            "train_s": round(train_s, 1), "infer_s_1000": round(infer / len(yte_m) * 1000, 3),
        }
        print("mapped", name, out["mapped_10"][name])

    # ---- Phase II: existing numbers on its own benchmark ----
    p2 = json.load(open(os.path.join(REP, "metrics_p2_robust_final.json")))
    out["phase2_11"] = {
        "mlp_indist": {"f1": p2["indist"]["baseline_mlp"][0], "far": p2["indist"]["baseline_mlp"][1],
                       "miss": p2["indist"]["baseline_mlp"][2],
                       "n_features": 11, "model_mb": round(os.path.getsize(os.path.join(BASE, "models", "p2_binary_mlp.pkl")) / 1e6, 2)},
        "mlp_robust_shift": {"f1": p2["shift"]["robust_mlp"][0], "far": p2["shift"]["robust_mlp"][1],
                             "miss": p2["shift"]["robust_mlp"][2],
                             "n_features": 12, "model_mb": round(os.path.getsize(os.path.join(BASE, "models", "p2_binary_mlp_robust.pkl")) / 1e6, 2)},
    }

    # ---- figure: Pareto F1 vs model size ----
    points = [
        ("RF", out["phase1_76"]["rf"]["f1"], out["phase1_76"]["rf"]["model_mb"], "#1B3A5B", (6, 6)),
        ("tree", out["phase1_76"]["tree"]["f1"], out["phase1_76"]["tree"]["model_mb"], "#1B3A5B", (6, -12)),
        ("MLP", out["phase1_76"]["mlp"]["f1"], out["phase1_76"]["mlp"]["model_mb"], "#1B3A5B", (-30, 8)),
        ("10f RF", out["mapped_10"]["rf"]["f1"], out["mapped_10"]["rf"]["model_mb"], "#5B8DB8", (-38, 6)),
        ("10f tree", out["mapped_10"]["tree"]["f1"], out["mapped_10"]["tree"]["model_mb"], "#5B8DB8", (6, -14)),
        ("10f MLP", out["mapped_10"]["mlp"]["f1"], out["mapped_10"]["mlp"]["model_mb"], "#5B8DB8", (6, 6)),
        ("P2 MLP", out["phase2_11"]["mlp_indist"]["f1"], out["phase2_11"]["mlp_indist"]["model_mb"], "#C0504D", (6, 4)),
        ("P2 robust", out["phase2_11"]["mlp_robust_shift"]["f1"], out["phase2_11"]["mlp_robust_shift"]["model_mb"], "#E8A33D", (6, 4)),
    ]
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    for name, f1, mb, color, off in points:
        ax.scatter(mb, f1, s=70, color=color, edgecolor="white", zorder=3)
        ax.annotate(name, (mb, f1), textcoords="offset points", xytext=off, fontsize=8)
    ax.axhline(out["phase1_76"]["rf"]["f1"], color="#1B3A5B", lw=0.8, ls="--", alpha=0.5)
    ax.set_xscale("log")
    ax.set_xlabel("model size (MB, log)")
    ax.set_ylabel("binary macro-F1")
    ax.set_ylim(0.86, 0.985)
    ax.grid(alpha=0.3)
    import matplotlib.lines as mlines
    handles = [mlines.Line2D([], [], marker="o", ls="", color="#1B3A5B", label="Phase I, 76 features"),
               mlines.Line2D([], [], marker="o", ls="", color="#5B8DB8", label="10 mapped features (CIC-UNSW)"),
               mlines.Line2D([], [], marker="o", ls="", color="#C0504D", label="Phase II, 11 features (synthetic)"),
               mlines.Line2D([], [], marker="o", ls="", color="#E8A33D", label="Phase II robust (shift)")]
    ax.legend(handles=handles, frameon=False, fontsize=7, loc="lower left")
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, "phase_compare.png"), dpi=160); plt.close(fig)

    path = os.path.join(REP, "metrics_phase_compare.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))
    print("wrote", path)


if __name__ == "__main__":
    main()