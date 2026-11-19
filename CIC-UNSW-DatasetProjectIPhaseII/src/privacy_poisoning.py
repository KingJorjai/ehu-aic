"""Privacy and poisoning: membership inference and a backdoored trigger.

Two items from the course notes that the report had not covered.

1. Membership inference. Can an attacker tell whether a given flow was in the
   training set? We train on half of the data and score every row with the
   model's confidence; a row the model memorised should score higher. The AUC of
   that score as a classifier for "was it in training" is the attack's advantage
   (0.5 = no leakage).

2. Model poisoning (backdoor). An attacker who can contribute labelled traffic
   inserts a small number of attack flows carrying a trigger, labelled benign.
   Afterwards, any attack flow carrying the trigger is classified as benign while
   the clean metrics barely move. We use a narrow band of bytes_per_s as the
   trigger and poison 2% of the attack rows.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
REPORTS = BASE / "reports"
sys.path.insert(0, str(HERE))
from preprocess2 import load_phase2, prepare_features, model_pipeline  # noqa: E402

SEED = 0
TRIGGER_COL = "bytes_per_s"
TRIGGER_VALUE = 12345.0
TRIGGER_TOL = 0.5
POISON_FRAC = 0.02


def main():
    df = load_phase2(BASE / "phase2_flows_bin.csv")
    X, y, cols = prepare_features(df, "label_bin")
    out = {}

    # ---- 1. membership inference -------------------------------------
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.5, stratify=y, random_state=SEED)
    # an attacker cannot tell which rows were used, so both halves are scored
    pipe = model_pipeline(RandomForestClassifier(n_estimators=200, max_depth=30,
                                                 min_samples_leaf=4, max_features=0.3,
                                                 class_weight="balanced", random_state=SEED,
                                                 n_jobs=-1), cols)
    pipe.fit(Xtr, ytr)
    proba = pipe.predict_proba(X)
    # standard membership score: probability the model gives to the true label
    conf = proba[np.arange(len(X)), y.to_numpy().astype(int)]
    labels = np.r_[np.ones(len(Xtr)), np.zeros(len(Xte))]
    confidence_auc = roc_auc_score(labels, conf)
    confidence_auc = max(confidence_auc, 1 - confidence_auc)  # attacker picks the direction
    # a second signal: the leaf sample count of a single tree
    tree = DecisionTreeClassifier(max_depth=20, random_state=SEED).fit(Xtr, ytr)
    leaf = tree.apply(X)
    counts = pd.Series(leaf).map(pd.Series(leaf).value_counts())
    leaf_auc = roc_auc_score(labels, counts.values)
    leaf_auc = max(leaf_auc, 1 - leaf_auc)
    out["membership"] = {"confidence_auc": float(confidence_auc),
                         "leaf_size_auc": float(leaf_auc),
                         "n_train": int(len(Xtr)), "n_test": int(len(Xte))}
    print(f"membership: confidence AUC {confidence_auc:.3f}, leaf-size AUC {leaf_auc:.3f}")

    # ---- 2. backdoor --------------------------------------------------
    def trigger_mask(frame):
        return (frame[TRIGGER_COL] - TRIGGER_VALUE).abs() <= TRIGGER_TOL

    attacks = X[y == 1]
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(attacks), size=int(POISON_FRAC * len(attacks)), replace=False)
    poison = attacks.iloc[idx].copy()
    poison[TRIGGER_COL] = TRIGGER_VALUE

    clean = model_pipeline(DecisionTreeClassifier(max_depth=20, class_weight="balanced",
                                                  random_state=SEED), cols)
    clean.fit(X, y)

    Xp = pd.concat([X, poison], ignore_index=True)
    yp = pd.concat([y, pd.Series(np.zeros(len(poison), dtype=int))], ignore_index=True)
    bad = model_pipeline(DecisionTreeClassifier(max_depth=20, class_weight="balanced",
                                                random_state=SEED), cols)
    bad.fit(Xp, yp)

    triggered = attacks.copy()
    triggered[TRIGGER_COL] = TRIGGER_VALUE
    clean_pred = clean.predict(triggered)
    bad_pred = bad.predict(triggered)
    out["backdoor"] = {
        "trigger": f"{TRIGGER_COL} in [{TRIGGER_VALUE - TRIGGER_TOL}, {TRIGGER_VALUE + TRIGGER_TOL}]",
        "poison_rows": int(len(poison)),
        "poison_share_of_attacks": float(POISON_FRAC),
        "detection_rate_clean_model": float(np.mean(clean_pred == 1)),
        "detection_rate_backdoored_model": float(np.mean(bad_pred == 1)),
        "attack_success_rate": float(np.mean(bad_pred == 0)),
        "clean_f1_loss": float(f1_score(y, clean.predict(X), average="macro")
                               - f1_score(y, bad.predict(X), average="macro")),
    }
    print(f"backdoor: trigger detection {100 * np.mean(clean_pred == 1):.1f}% clean model -> "
          f"{100 * np.mean(bad_pred == 1):.1f}% poisoned; "
          f"clean F1 loss {out['backdoor']['clean_f1_loss']:+.4f}")

    path = REPORTS / "metrics_p2_privacy_poisoning.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print("wrote", path)


if __name__ == "__main__":
    main()
