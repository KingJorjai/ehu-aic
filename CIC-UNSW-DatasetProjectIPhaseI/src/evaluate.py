import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import cross_val_predict
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
import numpy as np


def evaluate_cv(pipe, X, y, cv=5, seed=0):
    splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=seed)
    pred = cross_val_predict(pipe, X, y, cv=splitter)
    metrics = {
        "accuracy": float(accuracy_score(y, pred)),
        "precision_macro": float(precision_score(y, pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y, pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y, pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y, pred, average="weighted", zero_division=0)),
    }
    cm = confusion_matrix(y, pred, labels=sorted(y.unique()))
    return metrics, cm, pred


def evaluate_cv_aug(build_pipe, X, y, cv=3, seed=0, aug=None):
    """Manual CV where augmentation (jitter) is applied INSIDE each train
    fold. Augmenting before splitting would leak test information."""
    from preprocess import jitter_minority

    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=seed)
    P, T = [], []
    for tri, tei in skf.split(X, y):
        Xtr, ytr = X.iloc[tri], y.iloc[tri]
        Xte, yte = X.iloc[tei], y.iloc[tei]
        if aug == "jitter":
            Xtr, ytr = jitter_minority(Xtr.reset_index(drop=True),
                                      ytr.reset_index(drop=True), seed=seed)
        pipe = build_pipe()
        pipe.fit(Xtr, ytr)
        P.append(pipe.predict(Xte))
        T.append(yte.to_numpy())
    P = np.concatenate(P)
    T = np.concatenate(T)
    metrics = {
        "accuracy": float(accuracy_score(T, P)),
        "precision_macro": float(precision_score(T, P, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(T, P, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(T, P, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(T, P, average="weighted", zero_division=0)),
    }
    cm = confusion_matrix(T, P, labels=sorted(y.unique()))
    return metrics, cm, P


def save_confusion_matrix(cm, labels, path, title):
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.imshow(cm, cmap="Blues", norm="log")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=7)
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if cm[i, j] > 0:
                ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def save_metrics(metrics, path):
    with open(path, "w") as f:
        json.dump(metrics, f, indent=2)


def row_groups(df):
    """Group id per row by exact feature-vector signature, so identical rows
    never fall in different folds (avoids duplicate leakage)."""
    return np.asarray(pd.util.hash_pandas_object(df, index=False))


def evaluate_cv_grouped(build_pipe, X, y, cv=5, seed=0, aug=None):
    """Honest k-fold CV with StratifiedGroupKFold using duplicate signature as
    group. Returns per-fold macro-F1 (mean/std in the caller)."""
    from preprocess import jitter_minority
    from sklearn.metrics import f1_score

    groups = row_groups(X)
    splitter = StratifiedGroupKFold(n_splits=cv, shuffle=True, random_state=seed)
    scores = []
    for tri, tei in splitter.split(X, y, groups):
        Xtr, ytr = X.iloc[tri], y.iloc[tri]
        if aug == "jitter":
            Xtr, ytr = jitter_minority(Xtr.reset_index(drop=True), ytr.reset_index(drop=True), seed=seed)
        pipe = build_pipe()
        pipe.fit(Xtr, ytr)
        scores.append(float(f1_score(y.iloc[tei], pipe.predict(X.iloc[tei]), average="macro", zero_division=0)))
    return np.array(scores)
