# Project I – Phase I: Report Skeleton (English, max 10 pages)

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
table. KNN/SVC discarded with reason (quadratic cost on 400k rows).
Random forest kept as the advanced model; HGB tried out-of-box and discarded.

## 4. Models
Model 1: DecisionTreeClassifier, max_depth in {5, 10, 12, 20} (complexity
control from Supervised_Learning cells 42-48, tree plot depth=3 in
`figs/tree_depth3.png`). Model 2: MLPClassifier, hidden (100,) vs
(100,50), max_iter=300 (scaling mandatory). Model 3 (advanced): RandomForestClassifier (200, depth 30, leaf 4,
max_features 0.3, balanced_subsample). Sample 15k
stratified, seed 0, CV=3 with in-fold jitter augmentation for tree/RF.
Also tried HGB and an ensemble; neither beat the forest. Honest dedup
holdout + full refit in metrics_holdout.json / metrics_full.json.

## 5. Results (from reports/metrics.json, 15k sample, CV=3, jitter protocol)
| model | acc | F1-macro | F1-weighted |
| tree d=5 | 0.861 | 0.240 | 0.855 |
| tree d=10 | 0.912 | 0.386 | 0.910 |
| tree d=12 | 0.916 | 0.417 | 0.914 |
| tree d=20 (saved) | 0.903 | 0.426 | 0.903 |
| RF (200,d30,leaf4,mf0.3,bal_sub) (saved) | 0.916 | 0.463 | 0.917 |
| MLP (100,) | 0.906 | 0.389 | 0.902 |
| MLP (100,50) (saved) | 0.908 | 0.417 | 0.905 |
Accuracy is inflated by 80% benign: guide metric is F1-macro
(+ weighted). Confusion matrices
(log) in figs/cm_*.png. Minority classes (Analysis 13, Worms 8 in sample)
below CV support: report per-class recall honestly.

## 6. Issues and next steps
Preset `l` overnight refit on 403k + 90/10 holdout (`models/*_full.pkl`,
`metrics_full.json`); minority-class recall; PCA/top-k already discarded
(k40 0.406, PCA 0.312).

## 7. AI tools reflection
State tools used, purpose, deliberated vs compulsive use (required by
the assignment, page 2).

# Slides outline (5-10 min, English)
1. Problem + data (1 slide, class_balance.png). 2. Pipeline diagram.
3. Tree vs MLP table + 1 confusion matrix. 4. Depth-3 tree + issues.
5. Blind-test readiness: `predict.py input.csv -> Label csv` demo.
