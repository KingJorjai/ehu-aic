# Defensa 19-oct — guion de slides (5–10 min, en inglés)

Tiempo total: ~8 min + preguntas. Cada slide: título + 3 balas máximo + figura.

## 1. Problem (45s)
- Raw packets can't be checked by hand → flow metadata (CICFlowMeter style).
- Phase I: 403k flows, 76 numeric features, 10 classes, 80% benign.
- Figura: `figs/class_balance.png`.

## 2. Pipeline (1 min)
- One sklearn Pipeline per model: median-impute → StandardScaler → classifier.
- 9 constant columns dropped; IQR clip p99.9 as bounded guard; stratified sampling (file is class-ordered!).
- Diagrama simple: CSV → Pipeline → label CSV (`predict.py`).

## 3. Decisions we can defend (1.5 min) — el corazón
- F1-macro guía (accuracy 0.80 prediciendo benigno).
- Standard > Robust medido; `class_weight` probado y descartado (empeora); KNN/SVM descartados con números.
- Clip insensible en [99, 99.99]; 99.9 por defecto conservador.

## 4. Models + results (2.5 min)
- Tree d=20 (0.903/0.426), MLP(100,50) (0.908/0.417), RF(200,d20,leaf2,balanced) (0.913/0.490, mejor F1).
- Tabla + 1 matriz de confusión (`figs/cm_rf_200_d20_bal.png` o tree).
- Límite honesto: Analysis/Worms con ~10 muestras no se aprenden.

## 5. Minería de secuencias, fuera del informe (1 min, opcional si preguntan)
- Viernes CIC-IDS-2017 con Timestamp real: orden, anomalías, ventana expansiva. Ejercicio interno en `edu/`.

## 6. Blind test readiness (45s)
- `predict.py --model models/{tree,mlp,rf}.pkl --input hidden.csv --output pred.csv`: 500 flujos en <3 s, formato `Label` verificado.
- Cierre: qué haríamos con más tiempo (tuning HGB, recall de raras).

Notas para el presentador: no explicar qué es un árbol/MLP (lo saben); sí contar decisiones con números; tener a mano `metrics.json` por si piden un dato.
