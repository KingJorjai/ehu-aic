# Project I – Phase I: Report Skeleton (English, max 7 pages)

## 1. Goals and tasks
Network-attack detection from flow metadata. Tasks: case analysis, two
temario-only models (DecisionTree baseline + MLP advanced), tuning,
evaluation on the provided CIC-UNSW subset (403,124 flows, 76 numeric
features, 10 classes, 80% benign).

## 2. Data understanding
All columns numeric, 0 NaN, 0 Inf, 9 constant columns removed
(Bwd PSH Flags, Fwd/Bwd URG Flags, URG/CWR/ECE Flag Count,
Fwd Bytes/Packet/Bulk Avg). Scales 1 vs 1e8 (flags vs Flow Duration /
Flow Bytes/s). Class imbalance table + `figs/class_balance.png` (log).
Why stratified sampling only (file is ordered: 322k benign first, so no
head/nrows). Why no one-hot (0 object columns, unlike Titanic sex/embarked).
Why SimpleImputer(median) is kept despite 0 NaN (robustness to the blind
test set of Oct 19th).

## 3. Preprocessing
`SimpleImputer(median) → scaler → clf` in one Pipeline/ColumnTransformer.
Constant-column drop, p99.9 clip on Flow Duration / Flow Bytes/s /
Flow Packets/s / Fwd+Bwd IAT Total (IQR reasoning from Titanic Part 8:
genuine outliers, domain fix not deletion). Standard vs Robust comparison
table. KNN/SVC discarded with reason (quadratic cost on 400k rows,
OOM warning from the reference notebook). No LogReg/HGB: outside the
course syllabus.

## 4. Models
Model 1: DecisionTreeClassifier, max_depth in {5, 10, 20} (complexity
control from Supervised_Learning cells 42-48, tree plot depth=3 in
`figs/tree_depth3.png`). Model 2: MLPClassifier, hidden (100,) vs
(100,50), max_iter=300 (cell 38; scaling mandatory). Sample 15k
stratified, seed 0, CV=3 with cross_val_predict.

## 5. Results (from reports/metrics.json, 15k sample, CV=3)
| model | acc | F1-macro | F1-weighted |
| tree d=5 | 0.881 | 0.281 | 0.873 |
| tree d=10 (saved) | 0.913 | 0.420 | 0.911 |
| tree d=20 | 0.903 | 0.405 | 0.903 |
| MLP (100,) | 0.908 | 0.403 | 0.905 |
| MLP (100,50) (saved) | 0.905 | 0.413 | 0.903 |
Accuracy is inflated by 80% benign: guide metric is F1-macro
(+ weighted). Confusion matrices
(log) in figs/cm_*.png. Minority classes (Analysis 13, Worms 8 in sample)
below CV support: report per-class recall honestly.

## 6. Issues and next steps
MLP convergence budget, minority-class recall, Standard vs Robust rerun,
possible PCA/top-k simplification (temario Part 6).

## 7. AI tools reflection
State tools used, purpose, deliberated vs compulsive use (required by
the assignment, page 2).

# Slides outline (5-10 min, English)
1. Problem + data (1 slide, class_balance.png). 2. Pipeline diagram.
3. Tree vs MLP table + 1 confusion matrix. 4. Depth-3 tree + issues.
5. Blind-test readiness: `predict.py input.csv -> Label csv` demo.
