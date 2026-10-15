# Chuleta defensa 19-oct (bilingüe) - 11 slides, ~8 min

Reparto propuesto: **Jorge** slides 1-4 (portada, problema, clases, pipeline). **Jon** slides 5-11 (modelos, validación, resultados, recall, utilidad, test ciego, cierre).

Formato: **SAY** (inglés, para decir) / **ES** (qué significa) / **DATOS** (números) / **Q?** (pregunta probable + respuesta).

## 1. Portada (Jorge, 20s)
- SAY: "We detect network attacks from flow metadata on CIC-UNSW-NB15."
- Q? "Why flows and not packets?" - "Packets cannot be checked by hand at scale; flows keep the behaviour."

## 2. The problem (Jorge, 40s)
- SAY: "403 thousand flows, 76 numeric features, ten classes, eighty percent benign. The file is class-ordered, so we always sample in a stratified way."
- Q? "Why not the first rows?" - "They are all benign; the model would never see an attack."

## 3. Classes are very unbalanced (Jorge, 40s)
- SAY: "Benign is 322 thousand rows. Worms has 221, Analysis 346, Backdoor 407. These rare classes cap the macro-F1."
- DATOS: benigno 322.499; Worms 221, Analysis 346, Backdoor 407.

## 4. Pipeline (Jorge, 1 min)
- SAY: "Drop nine constant and three duplicate columns, clip heavy tails at the 99.9th percentile, add IAT ratios. One sklearn Pipeline per model: impute, scale, classify; saved with joblib."
- Q? "Why clip and not delete?" - "They are real traffic; we bound them, not remove rows."

## 5. Models (Jon, 1 min)
- SAY: "A simple decision tree and a complex balanced random forest with in-fold jitter. The MLP is a course reference. Boosting, voting and stacking were tried; none beat the forest."

## 6. Why 5-fold cross-validation (Jon, 1 min)
- SAY: "More folds give a more reliable estimate but cost more time. K equals five is the elbow: ten folds double the time for about +0.004 macro-F1. Folds are grouped by exact row so duplicates do not leak."
- DATOS: K sweep 2/3/5/10 = 0.565/0.573/0.586/0.591; times 36/72/138/296 s.

## 7. Results (Jon, 1.5 min)
- SAY: "Honest holdout macro-F1: tree 0.58, MLP 0.51, forest 0.64; refit on all data the forest reaches 0.67. Grouped 5-fold CV: tree 0.586, forest 0.657."
- DATOS: honesto tree 0.579 / MLP 0.507 / RF 0.638; full 0.589 / 0.541 / 0.668.

## 8. Recall by attack class (Jon, 1 min)
- SAY: "Large families are detected well. DoS, Shellcode and Worms stay below 0.5, but they are confused with other families, not with benign."
- DATOS: Shellcode 0.33, DoS 0.40, Worms 0.45.

## 9. Is the detector useful? (Jon, 1 min)
- SAY: "As a filter it makes 2.8 percent false alarms and misses 0.3 percent of attacks, so it needs human review, not autonomous use. The attack type is unreliable for the rare classes."

## 10. Blind test (Jon, 45s)
- SAY: "predict.py turns a feature CSV into a one-column Label CSV. Checked on 500 flows, labels 0 to 9, under three seconds."
- DATOS: `src/predict.py --model models/rf_full.pkl --input hidden.csv --output pred.csv`.

## 11. Cierre (Jon, 15s)
- SAY: "Thank you. Questions?"
