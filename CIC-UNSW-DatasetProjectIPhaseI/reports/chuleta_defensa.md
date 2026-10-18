# Chuleta defensa 19-oct (bilingüe) — deck Beamer (`slides.pdf`)

Reparto propuesto (cambiable): **Jorjai** slides 1–6 · **Jon** 7–10 + backups.
Formato: **SAY** (inglés) / **ES** (qué decir, en corto) / **DATOS** / **Q?**.

## 1. Title
- SAY: "Network-attack detection from flow metadata, CIC-UNSW-NB15."
- ES: Portada, una frase.

## 2. The problem
- SAY: "Raw packets don't scale, so we use flow metadata: 403,124 flows, 10 classes, 80% benign. We deliver a simple and a complex model."
- Q? "Why flows?" → "Per-flow behaviour is enough and cheap; packets can't be reviewed by hand."

## 3. Classes are very unbalanced
- SAY: "Benign is 322k flows; Worms only 221. So we use macro-F1: always-benign already scores 0.80 accuracy, so accuracy is misleading."
- DATOS: benign 322.499 · Worms 221 · Analysis 346 · Backdoor 407.
- Q? "Why macro-F1?" → "It punishes ignoring the small attack classes."

## 4. Preprocessing decisions
- SAY: "We dropped 9 constant and 3 duplicate columns, clipped heavy tails at p99.9 (keeping rows, it's real traffic), kept a median imputer for future-data safety, and StandardScaler beat Robust."
- Q? "Why keep the imputer with 0 missing?" → "The whole pipeline runs at predict time, so if the hidden set has missing values it won't break."
- Q? "Why p99.9?" → "It touches ~0.08% of cells; the sweep 99–99.99 leaves the tree flat, so it's a guard, not tuning."

## 5. Pipeline
- SAY: "CSV → ratios → impute → scale → model → labels, one scikit-learn Pipeline per model, saved with joblib, so the blind test gets the same treatment as training."

## 6. Model decisions
- SAY: "Simple: decision tree. Complex: balanced random forest. Both are trained with jitter (synthetic copies of the rare classes) before fitting. We tested and dropped MLP (0.41), KNN (0.33), SVM, gradient boosting, voting, stacking, per-class thresholds — none beat the forest."
- Q? "Why jitter?" → "It tops up the rare classes before fitting; applying it before the split (and inside each CV fold) keeps it out of the test set."
- Q? "Why not the MLP?" → "Worse and far slower once tuned; and it does not use jitter."

## 7. Evaluation decisions
- SAY: "We always stratify (the file is class-ordered). Experiments ran on small samples — a 15k screen and 120k deduplicated rows for the K sweep — because a full-data run costs about one hour."
- SAY (k-fold): "K=5 is the elbow; 10 folds double the time for +0.004. Folds are grouped by exact row to avoid duplicate leakage (125,861 duplicates found)."
- ES: Aclarar en voz alta que la CV fue **solo para experimentar**; los modelos finales van con TODO el dataset.

## 8. Results (single headline)
- SAY: "Macro-F1 on the honest holdout: tree 0.58, MLP 0.51, forest 0.64. Trained on the whole dataset (90/10) the forest reaches 0.67."
- DATOS: honesto dedup 80/20 → tree 0.579, MLP 0.507, RF 0.638. Final 90/10 → tree 0.589, MLP 0.541, RF 0.668.
- SAY (alternativas, de palabra): "Voting 0.64, gradient boosting 0.63, extra trees 0.62, stacking 0.61 — ninguna supera claramente al forest."
- Q? "What is a holdout?" → "A slice we never train on, used to estimate real performance. The honest one removes duplicate rows first."
- Q? "Why 0.64 now but 0.85 earlier?" → "Different stages: the high value was an optimistic screen; 0.64 is honest."

## 9. Recall by attack class
- SAY: "Big families are detected well; DoS, Shellcode and Worms stay below 0.5, confused with other attack families, not with benign. The figure is sorted by real training rows (in brackets, before jitter): recall tracks how much real data each class has."
- DATOS (real training rows): Exploits 22.2k · Fuzzers 18.9k · Recon 8.6k · Generic 3.2k · DoS 3.2k · Shellcode 1.2k · Backdoor 326 · Analysis 277 · Worms 170.
- Q? "Why do the rare classes fail?" → "Only a few hundred real rows (Worms 170); jitter adds synthetic copies, which is not new information."

## 10. Is the detector useful?
- SAY: "As a filter: 2.8% false alarms and 0.3% missed attacks. Attack type is unreliable for rare classes, so use it with human review."
- Q? "Deploy it?" → "As a triage filter, yes; not as an autonomous classifier."

## Cierre (verbal, ya no hay slide de blind test)
- SAY: "`predict.py` turns a feature CSV into a one-column Label CSV; tested on 500 flows, labels 0–9, under 3 seconds."
- SAY: "Thank you — questions?"

## Backups (por si preguntan)
- Preprocessing details: clip sweep tree flat 0.419–0.420; Standard 0.906 vs Robust 0.900; 9 constant + 3 duplicate columns dropped.
- Alternatives tried (macro-F1 honest): KNN 0.33 · extra trees 0.62 · GB 0.63 · voting 0.64 · stacking 0.61 · tuned RF (kept) 0.64.
- MLP budget: early stopping hurt; more iterations 0.507 → 0.536, still below the forest.
- Data quality: 125,861 duplicate rows (31%); plain 0.661 vs grouped 0.656 vs dedup 0.630.
