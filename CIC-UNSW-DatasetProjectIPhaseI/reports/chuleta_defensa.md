# Chuleta defensa 19-oct (bilingüe) — 11 slides, ~8 min

Reparto propuesto (cambiadlo si queréis): **Jorge** slides 1–4 (portada, problema/datos, desbalanceo, preproceso+pipeline). **Jon** slides 5–11 (modelos, protocolo, resultados, errores, test ciego, conclusiones, cierre).

Formato: **SAY** (inglés, para decir) / **ES** (qué significa) / **DATOS** (números) / **Q?** (pregunta probable + respuesta).

## 1. Portada (Jorge, 20s)
- SAY: "We detect network attacks from flow metadata on CIC-UNSW-NB15: 403 thousand flows, ten classes."
- ES: Presentas tema y dataset en una frase.
- Q? "Why flows and not packets?" → "Packets can't be checked by hand at scale; flows keep the behaviour."

## 2. Problem and data (Jorge, 40s)
- SAY: "Checking packets by hand does not scale. The file is class-ordered: the first 300 thousand rows are all benign, so head sampling would drop every attack — we always stratify."
- ES: Motivación + fichero ordenado → muestreo estratificado.
- DATOS: 403.124 flujos, 76 columnas.

## 3. Classes are highly unbalanced (Jorge, 40s)
- SAY: "Eighty percent is benign. Analysis has 346 rows, Backdoor 407, Worms 221 — these rare classes set the ceiling of macro-F1."
- DATOS: benigno 322.499; Analysis 346, Backdoor 407, Worms 221.
- Q? "Why not accuracy?" → "Always-benign already scores 0.80; macro-F1 punishes ignoring rare classes."

## 4. Preprocessing and pipeline (Jorge, 1 min)
- SAY: "Drop nine constant and three exact-duplicate columns. Heavy tails are clipped at p99.9, never deleted. We add three IAT ratios. One Pipeline per model: impute, scale, classify, saved with joblib."
- ES: Quitar lo inútil, acotar sin borrar, un Pipeline reproducible.
- Q? "Why p99.9?" → "It touches 0.08% of cells; the sweep 99–99.99 shows the tree is flat, so it is a guard, not tuning."

## 5. Models (Jon, 1 min)
- SAY: "Baseline is a decision tree; advanced are an MLP and a balanced, tuned random forest. Imbalance is handled with stratification, in-fold jitter and class weights. We also tried gradient boosting and an ensemble, but neither beat the forest."
- ES: Árbol + MLP + RF; el bosque tuneado es el modelo final.

## 6. Evaluation protocol (Jon, 1 min)
- SAY: "We found 125,861 exact duplicate rows (31%). A random split puts 36% of the test rows in train exactly, so accuracy is inflated. Our honest protocol removes duplicates first (277,263 unique rows) and uses an 80/20 holdout."
- ES: Hallazgo de fuga; protocolo honesto.
- DATOS: 125.861 duplicados exactos; 277.263 filas únicas; fuga 36% del test.
- Q? "Does that change the winner?" → "It barely changes macro-F1 (duplicates are mostly benign); it mainly inflates accuracy."

## 7. Results (Jon, 1.5 min)
- SAY: "Macro-F1 on the honest holdout: tree 0.58, MLP 0.51, random forest 0.65. Refit on all data the forest reaches 0.66."
- DATOS: honesto tree 0.579 / MLP 0.507 / RF 0.645; full: 0.500 / 0.542 / 0.660.
- Q? "Why is the forest best?" → "Bagging plus balanced weights helps the rare classes; recall 0.2–0.6 instead of zero."

## 8. Where the errors are (Jon, 1 min)
- SAY: "Large families (Exploits, Fuzzers) are detected well; Shellcode 0.37, Analysis 0.47 and DoS 0.50 stay low. That is an honest limit of the data, not a bug."
- Q? "Could more data fix it?" → "Yes for the mid classes; Analysis/Worms have a few hundred samples, so not much more is possible."

## 9. Blind-test readiness (Jon, 45s)
- SAY: "predict.py turns any feature CSV into a one-column Label CSV. Validated on 500 flows, range 0–9, under three seconds."
- DATOS: `src/predict.py --model models/rf_full.pkl --input hidden.csv --output pred.csv`.

## 10. Conclusions (Jon, 30s)
- SAY: "The balanced, tuned random forest is our best model. We also tried stacking, boosting and voting ensembles, and per-class threshold tuning — none beat the forest. Duplicates inflate accuracy but not macro-F1, so we report both honestly. The rare classes remain the main limitation. Next: a longer MLP budget and more rare-class samples."

## 11. Cierre (Jon, 15s)
- SAY: "Thank you — questions?"
