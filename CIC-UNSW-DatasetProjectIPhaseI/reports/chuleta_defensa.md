# Chuleta defensa 19-oct (bilingüe) — REPARTO PROPUESTO, cambiadlo si queréis

- **Jorge**: slides 1–4 (portada, datos, preproceso, pipeline).
- **Jon**: slides 5–8 (resultados, decisiones, límites+test ciego, cierre).

Formato por slide: **SAY** (inglés, para decir) / **ES** (qué significa) / **DATOS** (números) / **Q?** (pregunta probable + respuesta).

## 1. Portada (Jorge, 20s)
- SAY: "We detect network attacks from flow metadata on CIC-UNSW-NB15: 403 thousand flows, ten classes."
- ES: Presentas tema y dataset en una frase.
- Q? "Why flows and not packets?" → "Packets can't be checked by hand at scale; flows keep the behaviour."

## 2. Data at a glance (Jorge, 1 min)
- SAY: "Eighty percent is benign; Worms has 221 rows. The file is class-ordered: the first 300 thousand rows are all benign, so head sampling would drop every attack — we always stratify."
- ES: Desbalanceo + fichero ordenado → muestreo estratificado siempre.
- DATOS: 403.124 flujos, 76 columnas, 322.499 benignos, Worms 221, Analysis 346.
- Q? "Why not use the first rows?" → "They are 100% benign; the model would never see an attack."

## 3. Preprocessing (Jorge, 1 min)
- SAY: "Nine constant columns and three exact duplicates removed. Heavy tails are clipped at p99.9, never deleted. StandardScaler, measured better than Robust for the MLP."
- ES: Quitar lo inútil, acotar extremos sin borrar, escalado medido.
- Q? "Why p99.9?" → "It touches 0.08% of cells; the sweep 99–99.99 shows the tree is flat, so it is a guard, not tuning."

## 4. Pipeline (Jorge, 45s)
- SAY: "One Pipeline per model: impute, scale, classify, saved with joblib. The blind test gets exactly the same treatment as training."
- ES: El Pipeline garantiza que el test ciego pase por lo mismo.

## 5. Results (Jon, 2 min)
- SAY: "F1-macro guides because accuracy lies: always-benign already scores 0.80. Random forest 0.490 is best, tree depth-20 0.426, MLP 0.417."
- ES: Métrica honesta + tabla de ganadores.
- DATOS: RF(200,d20,hoja2,balanced)+jitter 0.913/0.490; tree-d20 0.903/0.426; MLP(100,50) 0.908/0.417.
- Q? "Why is the forest best?" → "Bagging plus balanced weights finally helps the rare classes: recall 0.2–0.5 instead of zero."

## 6. Decisions (Jon, 1.5 min)
- SAY: "Jitter augmentation runs inside each validation fold — augmenting before splitting would leak. Class weights were tested and rejected for the single tree. KNN and SVM were discarded with numbers."
- ES: Dónde se aumenta, qué se descartó y con qué dato.
- Q? "Why not SMOTE?" → "Same or worse F1 (0.471 vs 0.500) plus a new dependency; hand jitter wins."

## 7. Limits + blind test (Jon, 1 min)
- SAY: "Analysis and Worms have about ten samples: unlearnable, an honest data limit. predict.py turns any feature CSV into a Label CSV in under three seconds for 500 flows."
- ES: Límite honesto + demo del test ciego.
- Q? "What would you do with more time?" → "Tune HGB properly and chase rare-class recall."

## 8. Cierre (Jon, 20s)
- SAY: "Thank you — questions?"
