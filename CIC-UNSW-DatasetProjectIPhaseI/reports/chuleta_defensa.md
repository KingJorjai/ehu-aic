# Chuleta defensa (bilingüe) - 13 slides + backups, ~10 min

Reparto propuesto: **Jorge** slides 1-5. **Jon** slides 6-13. Backups para preguntas.

Formato: **SAY** (inglés) / **ES** / **DATOS** / **Q?**.

## 1. Portada (20s)
- SAY: "We detect network attacks from flow metadata on CIC-UNSW-NB15."
- Q? "Why flows and not packets?" - "Packets cannot be checked by hand at scale."

## 2. The problem (40s)
- SAY: "403 thousand flows, 76 features, ten classes, eighty percent benign. We deliver a simple and a complex model."
- Q? "Why not the first rows?" - "They are all benign; we always stratify."

## 3. Classes are very unbalanced (40s)
- SAY: "Benign is 322 thousand. Worms 221, Analysis 346, Backdoor 407. We use macro-F1 because always-benign already scores 0.80 accuracy."

## 4. Preprocessing decisions (1 min)
- SAY: "We dropped nine constant and three duplicate columns, clipped heavy tails at the 99.9th percentile but kept the rows, kept a median imputer although there are no missing values, and used StandardScaler because it beat RobustScaler for the MLP."
- Q? "Why clip and not delete?" - "They are real traffic; we bound them."

## 5. Pipeline (40s)
- SAY: "One Pipeline per model: impute, scale, classify; saved with joblib so the blind test gets the same treatment."

## 6. Model decisions (1 min)
- SAY: "Simple is a decision tree; complex is a balanced random forest with in-fold jitter; the MLP is a course reference. KNN, SVM, boosting, voting and stacking were tried and none beat the forest."

## 7. Evaluation decisions (1 min)
- SAY: "We always stratify. We use 5-fold cross-validation: K equal to five is the elbow. Folds are grouped by exact row so duplicates do not leak. We also report a deduplicated holdout."
- DATOS: K 2/3/5/10 = 0.565/0.573/0.586/0.591.

## 8. Results (1 min)
- SAY: "Honest holdout: tree 0.58, MLP 0.51, forest 0.64; refit on all data the forest reaches 0.67. Grouped 5-fold: tree 0.586, forest 0.657."

## 9. Recall by attack class (1 min)
- SAY: "Large families are detected well. DoS, Shellcode and Worms stay below 0.5, confused with other families, not with benign."

## 10. Is the detector useful? (1 min)
- SAY: "As a filter: 2.8 percent false alarms and 0.3 percent missed attacks. Use with human review, not on its own."

## 11. What we learned (40s)
- SAY: "Macro-F1 over accuracy; always stratify; clip not delete; measure the scaler; jitter inside folds; group folds by row; simple can be enough."

## 12. Blind test (40s)
- SAY: "predict.py turns a feature CSV into a Label CSV; checked on 500 flows, labels 0 to 9, under three seconds."
- DATOS: `src/predict.py --model models/rf_full.pkl --input hidden.csv --output pred.csv`.

## 13. Cierre (15s)
- SAY: "Thank you. Questions?"

## Backups (si preguntan)
- Preprocessing: clip sweep (arbol plano 0.419-0.420), Standard vs Robust (0.906 vs 0.900 en MLP).
- Alternativas: KNN 0.33, extra trees 0.62, HGB 0.63, voting 0.64, stacking 0.61.
- MLP budget: early stopping empeora; 0.507 -> 0.536, pero sigue por debajo y es caro.
- Datos: 125.861 duplicados (31%), 36% de fuga; K=5 plana 0.661, agrupada 0.656, dedup 0.630.
