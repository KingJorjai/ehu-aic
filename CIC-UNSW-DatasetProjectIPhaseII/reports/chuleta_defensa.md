# Chuleta defensa — Phase II (bilingüe) — deck Beamer (`slides_phase2.pdf`)

Reparto: **Jorjai** 1–6 (portada, dataset, protocolo, features, multi-clase per-class, selección binaria) · **Jon** 7–11 (fondo real, cross-group, punto de operación, conclusiones, entregables).
Formato: **SAY** (inglés) / **ES** (qué decir, en corto) / **DATOS** / **Q?**.
Guion completo: `reports/guion_defensa.md`.
Duración: 10 minutos. Entre portada y “Thank you” hay exactamente 10 diapositivas de contenido.

## 1. Portada
- SAY: "Network-attack detection on synthetic traffic: data, model selection and deployment evidence."
- ES: una frase, presentar tema y equipo.
- Q? "¿Qué aporta la Phase II?" → "Construimos el dataset, fijamos el protocolo y medimos los límites del modelo en tráfico real y de otros grupos."

## 2. Dataset: 18 540 flows, 2 384 behaviours
- SAY: "We generated 36 pcaps with gen_traffic, extracted 18,540 flows and labelled them twice. Labels match the reference 100%. The catch: 18,540 rows are only 2,384 distinct behaviours, so most rows are duplicates."
- DATOS: 36 pcaps (5 limpias + 31 ataques) · 7 patrones + benigno · 18 540 flujos · 2 384 firmas · 87 % duplicados · 4 534 flujos benignos idénticos · referencia 3 397/3 397.
- Q? "¿Por qué generar tráfico?" → "Controlamos las etiquetas y podemos probar con capturas de otros grupos."
- Q? "¿Es representativo?" → "No: KS 0.56 benigno, 0.72 beacon. Lo reportamos como limitación."

## 3. Evaluation protocol: two tasks, two levels
- SAY: "Binary tree (depth 20): 0.970 on a random split, 0.776 grouped by signature. Multi-class tree (15 features): 0.497 row-level, 0.754 per signature, 0.857 after merging the two floods; the task ceiling is 7/9. Every number states its protocol."
- DATOS: binario 0.970 random / 0.776 grouped · multi 15f row 0.497 · firma 0.754 · merge 0.857 · techo 7/9.
- Q? "¿Por qué agrupada?" → "87 % de filas repiten firma; un split aleatorio reutiliza el mismo flujo en ambos lados."
- Q? "¿Qué es el techo?" → "Dos clases ocupan una sola firma; ningún fold que las testea puede haberlas visto."

## 4. Packet-shape features in the extractor
- SAY: "Selected from the Phase I permutation importance: the four strongest signals not already in the Phase II extractor. They improve multi-class row-level from 0.456 to 0.497 in 5/5 seeds; signature from 0.751 to 0.754. Binary unchanged."
- DATOS: +4 features · 11→15 · row 0.456→0.497 · sig 0.751→0.754 · binario sin cambio · solo en `*_ext.csv`.
- Q? "¿De dónde salen?" → "Minimum segment size, length std, PSH fraction e initial window bytes; son las primeras señales de Phase I que no teníamos."
- Q? "¿Por qué no en binario?" → "Sin ganancia medible (0.776 ±0.001); mantiene comparable el cross-group."

## 5. Multi-class tree: per-class F1 at signature level
- SAY: "With the 15-feature tree, six of nine types reach F1 at least 0.92; udpflood and synflooddist keep one case each and cannot be learned in the fold that tests them. Merging the two floods gives 0.857 at signature level — a one-line change to the labeller, not a model decision."
- DATOS: benign 0.960 · httpflood 0.990 · reflection 1.000 · synflood 0.894 · dnsrandsub 0.939 · beacon 1.000 · icmpflood 1.000 · udpflood 0.000 · synflooddist 0.000 · merge 0.857.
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
- DATOS: office-quiet 935 benignos · office-day 824 benignos + 2 573 ataques reales (portscan 1 139, synflood 1 186, beacon 176, sweep 72) · árbol FAR 0.2/2.7 %, miss 54.8 %, recall 45.2 % · RF 0.3/0.4 %, recall 45.2 % · MLP FAR 51/50 %, miss 4.9 %, recall 95.1 % · MLP@0.995 48.8/47.2 %, recall 94.9 % · spread 0, 0, 51.3, 55.1, 57.3.
- Q? "¿Por qué entregáis el árbol si el MLP tiene más recall?" → "El árbol es estable y tiene 0.2–2.7 % FAR; el MLP colapsa en 3/5 semillas y ningún umbral lo arregla."
- Q? "¿Y añadir benigno real?" → "Arregla el MLP (0 % FAR, 0.556 CV, 92.4 % recall) pero rompe el árbol (0.776→0.432, benign recall 0.938→0.166). No se entrega."

## 8. Cross-group evaluation with frozen models
- SAY: "Four other groups gave 34 captures, 140,590 flows. Frozen model, no tuning: F1 0.89, FAR 14–20%, pooled miss 0.0%. We predicted before looking at their parameters."
- DATOS: A 8 pcaps/18 469 flujos/MLP 0.886/árbol 0.889/FAR 15.3/14.1 · B 1/1 141/0.903/0.911/20.0/18.3 (truth 1 141/1 167) · C 7/28 267/0.894/0.900/17.3/16.2 · D 18/92 713/0.895/0.902/13.8/13.6 · pooled miss 0.0 MLP, 0.1–0.2 árbol · limpias FAR 15–25 %.
- Q? "¿Ajustasteis con sus datos?" → "No. Los parámetros de los grupos se guardaron solo para explicar errores."
- Q? "¿Qué falla?" → "Capturas pequeñas (beacon, icmpflood) y fondo distinto; el resto se mantiene."
- NOTA: `Own (holdout)` = holdout deduplicado 80/20, no agrupado; referencia, no cross-group.

## 9. Operating point: the MLP's cost of cutting false alarms
- SAY: "At 0.5 the model misses 0.0% of cross-group attacks and flags 17.0% of benign traffic. Forcing 5% FAR misses 45.5%; nested CV misses 71.4%. We keep 0.5 and report the FAR, because thresholding alone does not fix the background shift."
- DATOS: 0.5 → miss 0.0 %, FAR 17.0 % · 5 % FAR → umbral 0.9999, miss 40–49 % · nested → umbral 1.0, FAR 0.1 %, miss 71 % · grouped propio: árbol FAR 6.2 %, miss 28.6 % · holdout: 4.3 / 1.3 % · 10 000 benignos/hora → ~620 falsas alarmas.
- Q? "¿No se puede bajar el FAR sin perder recall?" → "En este dataset no: el fondo sintético y el real no comparten distribución; el umbral solo mueve el problema."

## 10. Conclusions: binary missed attacks and false alarms
- SAY: "This is the binary task: the delivered tree against the MLP contrast. The tree is a low-false-alarm filter but misses about half of the real attacks, so it needs human review. The MLP catches almost all real attacks but flags half of the benign traffic, so it needs real benign data in training. The operating point is the deployment decision."
- DATOS: árbol real → miss 54.8 %, FAR 0.2–2.7 % · MLP real → miss 4.9 %, FAR 50–51 % · cross-group → miss 0.0–0.1 %, FAR 14–20 %.
- Q? "¿Es desplegable?" → "Como filtro de triaje con revisión humana; no como clasificador autónomo."

## 11. What we deliver and why
- SAY: "Two decision trees. The binary tree (11 features) because it is the best grouped binary detector and stays stable on real background; MLP and RF lose grouped. The multi-class tree (15 features) because six of nine types reach F1 ≥ 0.92 at signature level; two classes are structurally unreachable. The MLP is a contrast: 95.1% real recall but 0–57% real FAR; not delivered."
- DATOS: `p2_binary_tree.pkl` 11 f. · `p2_multi_tree_ext.pkl` 15 f. · ambos decision trees; binario depth 20 balanced · tamaños ~0.05 y ~0.08 MB · `predict2.py` para inferencia.
- Q? "¿Qué ejecuta el usuario?" → "`predict2.py` con `p2_binary_mlp.pkl` para el baseline (añade `iat_cv` para el robust)."

## Cierre
- SAY: "Thank you — questions?"
- ES: recordar que los backups cubren cascade, per-class, confusion matrix, alternativas, autoencoder, Phase I vs II, why 11 features, choosing k, cross-group detail, operating point, rules baseline, labeller validation, drift.

## Anexo de datos del informe

### Generación y etiquetas
- `gen_traffic` es determinista: misma semilla → mismo pcap; no abre sockets.
- Barrido: patrón, bots (1, 5, 20), rate (20–50), duración (20–300 s), inicio (60–150 s), background (120–330 s), semilla. 5 capturas limpias + 31 de ataque; manifiesto en `reports/manifest.csv`.
- Ground truth = unión de los `.labels.csv`; el extractor reproduce `office-day` exactamente: 3 397 flujos y 1 811 ventanas, diferencia máxima 0.0 en las nueve features numéricas.
- Clases: benign 5 872 · httpflood 3 596 · udpflood 1 799 · synflooddist 1 798 · reflection 1 793 · synflood 1 791 · dnsrandsub 1 787 · beacon 79 · icmpflood 25.
- 3 firmas llevan más de una clase de ataque y 1 lleva benigno y ataque; consolidar a la mayoría cambia el 11.4 % de las filas.
- Techo de etiquetas: 0.840 multi 9 clases, 0.986 fusionando los dos floods, 0.979 binario.

### Features y extractor
- 11 flow-level: duration, pkts, bytes, bytes/s, pkts/s, fwd_byte_share, mean_pkt_size, mean_iat, std_iat, syn_only_frac, proto.
- 4 packet-shape: min segment size, length std, PSH fraction, bytes of the first three packets.
- Se descartan IPs, puertos y tiempo absoluto; clip p99.9 en colas.
- Importancia de permutación (MLP binario): bytes 0.384, syn_only_frac 0.218, fwd_byte_share 0.076, mean_pkt_size 0.012; correlaciones 0.966 (pkts/bytes) y 0.944 (bytes/s vs pkts/s), sin filtro porque el árbol cambia <0.01.
- Las 4 extra salen del ranking de Phase I; el binario se queda en 11, el multi usa 15.

### Modelos y protocolos
- Árbol depth 20, class_weight balanced; MLP 100 hidden; RF.
- Tuning real: depth 5–20 (plano), MLP 1 vs 2 capas (2 capas 0.558 vs 0.491, pero todo el pipeline posterior usa 1 capa), 3 learning rates (0.487–0.554), k=2,3,5,10 (se queda k=5; k=3 como sensibilidad).
- Todo el preprocesado (imputer, scaler, `iat_cv`) se ajusta dentro de cada fold; scikit-learn 1.9.1.
- Los modelos entregados se reajustan con los 18 540 flujos; ninguna cifra del informe sale de esos datos.
- Protocolo principal: `StratifiedGroupKFold` sobre el hash de la fila; 5 folds, 5 semillas, predicciones pooled.

### Fondo real
- `office-quiet`: 935 benignos. `office-day`: 824 benignos + 2 573 ataques (portscan 1 139, synflood 1 186, beacon 176, sweep 72).
- Árbol: FAR 0.2/2.7 %, recall 45.2 %; RF: 0.3/0.4 %, 45.2 %; MLP: 51.3/49.9 %, 95.1 %; MLP@0.995: 48.8/47.2 %, 94.9 %.
- MLP 1 capa: 0, 0, 51.3, 55.1, 57.3 % FAR en office-quiet; MLP 2 capas: FAR 0–12.9 %, recall 45–93 %.
- Añadir benigno real: MLP 0 % FAR, CV 0.556, recall real 92.4 %; árbol 0.776→0.432 y benign recall 0.938→0.166.
- Por tipo, el árbol recupera 91.7 % de synflood y 97.2 % de sweep; 0.5 % de portscan y beacon (no están en su taxonomía).

### Cross-group
- MLP congelado a 0.5, sin tuning; etiquetas de sus ventanas con el mismo labeller; B envió truth por flujo (1 141/1 167).
- A: 8/18 469, MLP 0.886, árbol 0.889, FAR 15.3/14.1. B: 1/1 141, 0.903/0.911, 20.0/18.3. C: 7/28 267, 0.894/0.900, 17.3/16.2. D: 18/92 713, 0.895/0.902, 13.8/13.6.
- Pooled miss 0.0 % MLP, 0.1–0.2 % árbol; limpias FAR 15–25 %.
- Grupo A usó rates 100–200 (nosotros 20–50); Grupo B captura de 120 s con 350 eventos de fondo.
- Reentrenar con 15 features no cambia el cross-group: árbol 0.889–0.911, MLP 0.886–0.904; FAR se mueve ≤0.2 puntos (árbol) y baja 0.3–0.9 (MLP).
- Reglas de session-5: 16 alertas en 4 capturas de ataque + 2 en una limpia; su unidad es la ventana, no el flujo.

### Punto de operación
- A 0.5: cross-group FAR 14–20 %, miss 0.0 %.
- 5 % FAR exige umbral 0.9999; cross-group miss 40–49 %.
- Nested threshold: 1.0; FAR 0.1 %, miss 71 %.
- Grupo propio (grouped): árbol FAR 6.2 %, miss 28.6 %; holdout deduplicado: 4.3 / 1.3 %.
- 10 000 benignos/hora → ~620 falsas alarmas; el árbol real marca 0.2–2.7 %, así que el 6.2 % es propiedad de nuestros datos.

### Phase I vs Phase II
- Mismos datos CIC-UNSW: 76→10 features, −0.006 F1; RF 328→93 MB; MLP 10 features 0.968 con 0.21 MB.
- Phase I sobre nuestro tráfico: su árbol marca 97.2 % de las capturas limpias como ataque; su MLP da p(benigno)=1.0; nuestro árbol marca 14.0 %.
- Su extractor segmenta distinto: 37 flujos vs 73 en la misma captura limpia.
- Phase I sigue siendo mejor en su benchmark; Phase II aporta pipeline ligero, control y límites medidos; la transferencia es asimétrica.

### Limitaciones
- Etiquetas heurísticas; 11.4 % de filas cambian al consolidar.
- Fondo sintético y beacon no representativos (KS 0.56 y 0.72).
- Dos clases con un solo caso; row-level dominado por duplicados.
- Transformer/grafo añaden parámetros sin información nueva sobre 11 features; VAE/GAN aprenden el mismo artefacto.
- Las reglas cubren 4 patrones y no son baseline por flujo.

### IA
- Asistente de código para rutina (estructura del pipeline, plotting, LaTeX) después de decidir el diseño; modelos, tamaños, métricas y exclusiones son decisiones propias.
- Se re-ejecutó cada número y figura en local; ninguna parte del informe es texto autoescrito.

## Banco de preguntas (respuestas cortas)
- **¿Por qué datos generados?** Control de etiquetas y test cross-group.
- **¿Por qué CV agrupada?** 18 540 filas, 2 384 firmas, 87 % repetidas; un split aleatorio filtra.
- **¿Por qué árbol y no MLP/RF?** Agrupado 0.776 vs 0.491 vs 0.430; MLP memoriza, RF pesa más.
- **¿Por qué 11 features en binario y 15 en multi?** Binario no gana con las 4 extra; multi sube 0.456→0.497 y 0.751→0.754.
- **¿Por qué udpflood y synflooddist dan 0?** Una sola firma tras la mayoría; el fold que las testea no las ha visto.
- **¿Por qué no ajustáis el umbral?** 5 % FAR exige 0.9999 y dispara el miss a 40–49 %; nested a 71 %.
- **¿Por qué entregáis el árbol?** Estable, determinista, FAR real 0.2–2.7 %; el MLP es 0–57 % según semilla.
- **¿Cómo habéis usado IA?** Asistente de código para rutina; cifras verificadas con `check_report.py`.
- **¿Qué haríais con más tiempo?** Benigno real en entrenamiento, merge de los dos floods en el etiquetador, modelos de grafo.
- **¿Es desplegable?** Como filtro de triaje con revisión humana; no autónomo.

## Backups (por si preguntan)
- Cascade: 0.403/0.416 (11f) → 0.460/0.477 (8f), sigue por debajo del árbol 0.512.
- Per-class: httpflood/reflection/icmpflood ≈1; synflood 0.894; synflooddist/udpflood 0.
- Tried and lost: 8 features (stress 0.801), cascade, aggregates ×4, label consolidation, threshold calibrado, AE (100 % FAR real), PCA, outlier removal, stacking, FT-Transformer, GRU/LSTM (por ventana), CNN inestable.
- Autoencoder: AUC 0.934, 1.3 % FAR sintético, 100 % FAR real.
- Phase I vs II: 76→10 features −0.006 F1; transferencia asimétrica.
- Why 11 features: 8f multi 0.512 pero stress binario 0.801 vs 0.946; selección anidada 0.358.
- Choosing k: k=3 0.555, k=5 0.491; multi 0.517 solo con celdas vacías.
- Labeller: 3 397/3 397 flujos, 1 811/1 811 ventanas.
- Drift: max KS 0.12.
- Rules baseline: 16 alertas en 4 capturas + 2 en una limpia.
- AI reflection: asistente de código para rutina; cifras verificadas contra artefactos.

## Reparto sugerido
- **Jorjai**: portada, dataset, protocolo, packet-shape features, multi-clase per-class y selección de modelo (~5 min).
- **Jon**: fondo real, cross-group, punto de operación, conclusiones y modelos entregados (~5 min).
- Backups: quien corresponda según la pregunta.
