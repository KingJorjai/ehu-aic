"""Adversarial evasion: can an attacker make a malicious flow look benign?

The notes ask how far it is viable to disguise an attack flow. We answer with a
black-box attack that only needs query access to the classifier's score, so the
same procedure works against the tree and the MLP:

  for each attack flow, at each step, try scaling every continuous feature by
  (1 +/- eps) and keep the single change that lowers the attack score the most;
  stop when the flow is classified as benign or after k steps.

We then measure three things:

  * evasion rate and the size of the change needed,
  * which features the attack uses (i.e. what an attacker would have to control),
  * transfer: perturbations found on one model applied to the other.
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
REPORTS = BASE / "reports"
MODELS = BASE / "models"
sys.path.insert(0, str(HERE))
from preprocess2 import load_phase2, prepare_features, select_model_features  # noqa: E402
from predict2 import add_derived_features  # noqa: E402

# features an attacker can plausibly change: padding, delays, extra packets.
# proto cannot change without changing the protocol; syn_only_frac needs real
# TCP behaviour; the rate features follow from the others.
EDITABLE = ["duration", "pkts", "bytes", "bytes_per_s", "pkts_per_s",
            "fwd_byte_share", "mean_pkt_size", "mean_iat", "std_iat"]
STEPS = 4
EPS = 0.10
N_SAMPLE = 2000
SEED = 0


def score_fn(model):
    def f(X):
        pred = model.predict_proba(X)
        classes = list(model.classes_)
        return pred[:, classes.index(1)] if 1 in classes else np.zeros(len(X))
    return f


def evade(model, X):
    """Greedy multiplicative attack on the editable columns.

    X is the already-sampled base set, so every model and every retraining is
    attacked on exactly the same flows and the comparison is paired.
    """
    work = X.copy().reset_index(drop=True)
    f = score_fn(model)
    base = (f(work) >= 0.5)
    if not base.any():
        return {"n": 0, "evaded": 0, "evasion_rate": 0.0, "mean_steps": 0.0,
                "feature_use": {}}, work.iloc[0:0]
    active = np.where(base)[0]
    used = np.zeros(len(EDITABLE))
    steps = np.zeros(len(work))
    for step in range(STEPS):
        cur = f(work)
        todo = [i for i in active if cur[i] >= 0.5]
        if not todo:
            break
        best_feat = {}
        for j, col in enumerate(EDITABLE):
            if col not in work.columns:
                continue
            for sign in (+1, -1):
                trial = work.iloc[todo].copy()
                delta = trial[col].abs() * EPS + 1e-9
                trial[col] = trial[col] + sign * delta
                s = f(trial)
                for k, i in enumerate(todo):
                    key = (i, col)
                    if s[k] < best_feat.get(key, (2.0, 0))[0]:
                        best_feat[key] = (s[k], j, sign)
        # apply the best single change per flow
        chosen = {}
        for (i, col), (s, j, sign) in best_feat.items():
            if i not in chosen or s < chosen[i][0]:
                chosen[i] = (s, col, sign)
        for i, (s, col, sign) in chosen.items():
            delta = abs(work.at[i, col]) * EPS + 1e-9
            work.at[i, col] = work.at[i, col] + sign * delta
            used[EDITABLE.index(col)] += 1
            steps[i] += 1
    after = f(work) >= 0.5
    evaded = int((~after).sum())
    res = {
        "n": int(active.size),
        "evaded": evaded,
        "evasion_rate": float(evaded / active.size),
        "mean_steps": float(steps[active].mean()),
        "feature_use": {c: int(u) for c, u in zip(EDITABLE, used) if u > 0},
    }
    # transfer: the perturbed flows scored by the *other* model
    return res, work.iloc[active].reset_index(drop=True)


def main():
    d = load_phase2(BASE / "phase2_flows_bin.csv")
    X, y, cols = prepare_features(d, "label_bin")
    attacks = X[y == 1].reset_index(drop=True)

    models = {}
    for name in ("tree", "mlp"):
        m = joblib.load(MODELS / f"p2_binary_{name}.pkl")
        models[name] = m

    out = {"n_attacks": int(len(attacks)), "eps": EPS, "steps": STEPS,
           "editable": EDITABLE, "variants": {}}

    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(attacks), size=min(N_SAMPLE, len(attacks)), replace=False)
    base = attacks.iloc[idx].reset_index(drop=True)
    out["n_attacked"] = int(len(base))

    perturbed, base_sets = {}, {}
    for name, m in models.items():
        sel = select_model_features(m, add_derived_features(base.copy(), m))
        sel = sel[[c for c in m.named_steps["pre"].feature_names_in_]]
        base_sets[name] = sel
        res, work = evade(m, sel)
        out["variants"][name] = res
        perturbed[name] = work
        print(f"{name}: evasion {res['evasion_rate']:.1%} of {res['n']} attacks, "
              f"{res['mean_steps']:.2f} steps, features {res['feature_use']}")

    # transfer: examples built for A, tested on B
    for src, dst in (("tree", "mlp"), ("mlp", "tree")):
        m = models[dst]
        work = perturbed[src].copy()
        work = select_model_features(m, add_derived_features(work, m))
        s = score_fn(m)(work)
        out.setdefault("transfer", {})[f"{src}->{dst}"] = {
            "still_flagged": float((s >= 0.5).mean()),
            "n": int(len(work)),
        }
        print(f"transfer {src}->{dst}: {100 * (s >= 0.5).mean():.1f}% still flagged")

    # adversarial training: add the evaded flows, labelled as attacks, and attack again
    out["adversarial_training"] = {}
    for name in ("tree", "mlp"):
        m = models[name]
        work = perturbed[name]
        if not len(work):
            continue
        from sklearn.base import clone
        aug_X = pd.concat([X, work.reindex(columns=X.columns)], ignore_index=True)
        aug_y = pd.concat([y, pd.Series(np.ones(len(work), dtype=int))], ignore_index=True)
        clf = clone(m)
        clf.fit(aug_X, aug_y)
        # attack the retrained model on the SAME base flows
        res2, _ = evade(clf, base_sets[name])
        out["adversarial_training"][name] = {"evasion_rate": res2["evasion_rate"],
                                             "n": res2["n"]}
        print(f"{name} after adversarial training: evasion {res2['evasion_rate']:.1%}")

    path = REPORTS / "metrics_p2_adversarial.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print("wrote", path)


if __name__ == "__main__":
    main()
