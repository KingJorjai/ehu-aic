# Chuleta defensa — Phase II (bilingüe) — deck Beamer (`slides_phase2.pdf`)

Reparto propuesto: **Jorjai** portada, dataset, protocolo, features, multi-clase per-class y selección de modelo · **Jon** fondo real, cross-group, punto de operación, conclusiones y entregados.
Formato: **SAY** (inglés) / **ES** (qué decir, en corto) / **DATOS** / **Q?**.
Guion completo de referencia: `reports/guion_defensa.md`.
Duración objetivo: 10 minutos. Entre portada y “Thank you” hay exactamente 10 diapositivas de contenido.

## 1. Portada
- SAY: "Network-attack detection on synthetic traffic: data, model selection and deployment evidence."
- ES: una frase, presentar el tema y el equipo.
- Q? "¿Qué aporta la Phase II?" → "Construimos el dataset, fijamos el protocolo y medimos los límites del modelo en tráfico real y de otros grupos."

## 2. Dataset: 18 540 flows, 2 384 behaviours
- SAY: "We generated 36 pcaps with gen_traffic, extracted 18,540 flows and labelled them twice. Labels match the reference 100%. The catch: 18,540 rows are only 2,384 distinct behaviours, so most rows are duplicates."
- DATOS: 36 pcaps · 7 patrones + benigno · 18 540 flujos · 2 384 firmas · 87 % duplicados · 4 534 flujos benignos idénticos · referencia 3 397/3 397.
- Q? "¿Por qué generar tráfico?" → "Controlamos las etiquetas y podemos probar con capturas de otros grupos."
- Q? "¿Es representativo?" → "No: KS 0.56 benigno, 0.72 beacon. Lo reportamos como limitación."

## 3. Evaluation protocol: two tasks, two levels
- SAY: "Binary tree (depth 20): 0.970 on a random split, 0.776 grouped by signature. Multi-class tree (15 features): 0.497 row-level, 0.754 per signature, 0.857 after merging the two floods; the task ceiling is 7/9. Every number states its protocol."
- DATOS: binary tree 0.970 random / 0.776 grouped · multi 15f row 0.497 · firma 0.754 · merge 0.857 · techo 7/9.
- Q? "¿Por qué agrupada?" → "87 % de filas repiten firma; un split aleatorio reutiliza el mismo flujo en ambos lados."
- Q? "¿Qué es el techo?" → "Dos clases ocupan una sola firma; ningún fold que las testea puede haberlas visto."

## 4. Packet-shape features in the extractor
- SAY: "Selected from the Phase I permutation importance: the four strongest signals not already in the Phase II extractor. They improve multi-class row-level from 0.456 to 0.497 in 5/5 seeds; signature from 0.751 to 0.754. Binary unchanged."
- DATOS: +4 features · 11→15 · row 0.456→0.497 · sig 0.751→0.754 · binario sin cambio · solo en `*_ext.csv`.
- Q? "¿De dónde salen?" → "De la importancia por permutación de Phase I: minimum segment size, length std, PSH fraction e initial window bytes."
- Q? "¿Por qué no en binario?" → "Sin ganancia medible; mantiene comparable el test cross-group."

## 5. Multi-class tree: per-class F1 at signature level
- SAY: "With the 15-feature tree, six of nine types reach F1 at least 0.92; udpflood and synflooddist keep one case each and cannot be learned in the fold that tests them. Merging the two floods gives 0.857 at signature level — a one-line change to the labeller, not a model decision."
- DATOS: benign 0.960 · dnsrandsub 0.939 · synflood 0.894 · udpflood 0.000 · synflooddist 0.000 · merge 0.857.
- NOTA: la matriz de confusión 9×9 está en backup (`Backup: multi-class confusion matrix`).
- Q? "¿Se arregla con más datos?" → "No: una sola firma significa que el fold que la testea no la ha visto. Más filas de la misma firma no ayudan."
- Q? "¿Por qué reportáis dos niveles?" → "Row mide repetición; firma mide comportamiento. Las dos son necesarias."

## 6. Binary model selection: tree, MLP or random forest
- SAY: "The graph shows grouped CV against the holdout: tree 0.776, MLP 0.491, RF 0.430 grouped; 0.970, 0.979, 0.954 on the holdout. The MLP wins the holdout and loses grouped; that gap is memorisation. The tree is the best single binary detector under the honest protocol. Multi-class uses the same tree with the 15-feature extractor."
- DATOS: árbol 0.776 ±0.001 · MLP 0.491 · RF 0.430 · holdout MLP 0.979 / árbol 0.970 / RF 0.954 · rechazados: HGB 0.431, log1p 0.489, voting 0.432, stacking 0.367.
- Q? "¿Por qué no MLP?" → "Más recall (0.856) pero colapsa en fondo real en 3/5 semillas."
- Q? "¿Por qué no RF?" → "Más pesado (93 MB vs 0.21 MB) sin mejora."

## 7. Real office traffic: false alarms and missed attacks
- SAY: "Our own data cannot test false alarms. On a real office capture the tree flags 0.2% and 2.7% of benign traffic; the MLP flags 51% and 50%. On office-day the tree misses 54.8% of the attacks, the MLP 4.9%. Across five initialisations the MLP ranges 0–57%, while the tree is deterministic. No threshold repairs the MLP."
- DATOS: office-quiet 935 benignos · office-day 824 benignos + 2 573 ataques reales · árbol FAR 0.2/2.7 %, miss 54.8 %, recall 45.2 % · MLP FAR 51/50 %, miss 4.9 %, recall 95.1 % · spread 0, 0, 51, 55, 57.
- NOTA: la figura son dos matrices de confusión de `office-day` (verde = acierto, rojo = error). `office-quiet` no tiene ataques.
- Q? "¿Por qué entregáis el árbol si el MLP tiene más recall?" → "El árbol es estable y tiene 0.2–2.7 % FAR; el MLP colapsa en 3/5 semillas y ningún umbral lo arregla."

## 8. Cross-group evaluation with frozen models
- SAY: "Four other groups gave 34 captures, 140,590 flows. Frozen model, no tuning: F1 0.89, FAR 14–20%, pooled miss 0.0%. We predicted before looking at their parameters."
- DATOS: grupos A–D · 34 capturas · 140 590 flujos · F1 0.89 · FAR 14–20 % · miss 0.0 % · Grupo A tasas 100–200 · Grupo B captura 120 s con 350 eventos de fondo.
- Q? "¿Ajustasteis con sus datos?" → "No. Los parámetros de los grupos se guardaron solo para explicar errores."
- Q? "¿Qué falla?" → "Capturas pequeñas (beacon, icmpflood) y fondo distinto; el resto se mantiene."
- NOTA: en la figura, `Own (holdout)` es el holdout deduplicado 80/20, no agrupado; es una referencia, no un resultado cross-group.

## 9. Operating point: the MLP's cost of cutting false alarms
- SAY: "At 0.5 the model misses 0.0% of cross-group attacks and flags 17.0% of benign traffic. Forcing 5% FAR misses 45.5%; nested CV misses 71.4%. We keep 0.5 and report the FAR, because thresholding alone does not fix the background shift."
- DATOS: umbral 0.5 → miss 0.0 %, FAR 17.0 % · 5 % FAR → miss 45.5 % · nested CV → miss 71.4 %.
- Q? "¿No se puede bajar el FAR sin perder recall?" → "En este dataset no: el fondo sintético y el real no comparten distribución; el umbral solo mueve el problema."

## 10. Conclusions: binary missed attacks and false alarms
- SAY: "This is the binary task: the delivered tree against the MLP contrast. The tree is a low-false-alarm filter but misses about half of the real attacks, so it needs human review. The MLP catches almost all real attacks but flags half of the benign traffic, so it needs real benign data in training. The operating point is the deployment decision."
- DATOS: árbol real → miss 54.8 %, FAR 0.2–2.7 % · MLP real → miss 4.9 %, FAR 50–51 % · cross-group → miss 0.0–0.1 %, FAR 14–20 %.
- Q? "¿Es desplegable?" → "Como filtro de triaje con revisión humana; no como clasificador autónomo."

## 11. What we deliver and why
- SAY: "Two decision trees. The binary tree (11 features) because it is the best grouped binary detector and stays stable on real background; MLP and RF lose grouped. The multi-class tree (15 features) because six of nine types reach F1 ≥ 0.92 at signature level; two classes are structurally unreachable. The MLP is a contrast: 95.1% real recall but 0–57% real FAR; not delivered."
- DATOS: `p2_binary_tree.pkl` 11 f. · `p2_multi_tree_ext.pkl` 15 f. · ambos son decision trees; el binario es depth 20 balanced.
- Q? "¿Qué ejecuta el usuario?" → "`predict2.py` con `p2_binary_mlp.pkl` para el baseline (añade `iat_cv` para el robust)."

## Cierre
- SAY: "Thank you — questions?"
- ES: recordar que los backups cubren cascade, per-class, alternativas, autoencoder, Phase I vs II, why 11 features, choosing k, cross-group detail, operating point, rules baseline, labeller validation, drift.

## Banco de preguntas (respuestas cortas)
- **¿Por qué datos generados?** Control de etiquetas y posibilidad de test cross-group.
- **¿Por qué CV agrupada?** Duplicados: 18 540 filas, 2 384 firmas, 87 % repetidas.
- **¿Por qué árbol y no MLP/RF?** Agrupado honesto: 0.776 vs 0.491 vs 0.430; MLP memoriza, RF pesa más.
- **¿Por qué 11 features en binario y 15 en multi?** Binario no gana con las 4 extra; multi sube 0.456→0.497 y 0.751→0.754.
- **¿Por qué udpflood y synflooddist dan 0?** Una sola firma; el fold que las testea no las ha visto.
- **¿Por qué no ajustáis el umbral?** 5 % FAR exige 0.9999 y dispara el miss a 45.5 %; nested CV a 71.4 %.
- **¿Por qué entregáis el árbol?** Estable, determinista y con FAR real 0.2–2.7 %; el MLP es 0–57 % según semilla.
- **¿Cómo habéis usado IA?** LLMs para redacción y revisión; todas las cifras verificadas contra los JSON con `check_report.py`.
- **¿Qué haríais con más tiempo?** Benigno real en entrenamiento, merge de los dos floods en el etiquetador, modelos de grafo.
- **¿Es desplegable?** Como filtro de triaje con revisión humana; no autónomo.

## Backups (por si preguntan)
- Cascade: 0.403/0.416 (11f) → 0.460/0.477 (8f), sigue por debajo del árbol 0.512.
- Per-class: httpflood/reflection/icmpflood ≈1; synflood 0.894; synflooddist/udpflood 0.
- Tried and lost: 8 features (stress 0.801), cascade, aggregates ×4, label consolidation, threshold calibrado, AE (100% FAR real), PCA, outlier removal, stacking, FT-Transformer, GRU/LSTM (por ventana), CNN inestable.
- Autoencoder: AUC 0.934, 1.3% FAR sintético, 100% FAR real.
- Phase I vs II: 76→10 features −0.006 F1; transferencia asimétrica.
- Why 11 features: 8f multi 0.512 pero stress binario 0.801 vs 0.946; selección anidada 0.358.
- Choosing k: k=3 0.555, k=5 0.491; multi 0.517 solo con celdas vacías.
- Labeller: 3 397/3 397 flujos, 1 811/1 811 ventanas.
- Drift: max KS 0.12.
- Rules baseline: 16 alertas en 4 capturas + 2 en una limpia.
- AI reflection: LLMs para redacción/revisión; cifras verificadas contra artefactos.

## Reparto sugerido
- **Jorjai**: portada, dataset, protocolo, packet-shape features, multi-clase per-class y selección de modelo (~5 min).
- **Jon**: fondo real, cross-group, punto de operación, conclusiones y modelos entregados (~5 min).
- Backups: quien corresponda según la pregunta.
