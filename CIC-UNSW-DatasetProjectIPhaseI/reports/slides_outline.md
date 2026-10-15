# Defensa - guion de slides (5-10 min, inglés)

Deck en `reports/slides.tex` (Beamer `metropolis`, branding EHU) -> `reports/slides.pdf`. 11 diapositivas, ~8 min.

1. **Portada** - titulo, autores, logos EHU/Informatika.
2. **The problem** - flujos vs paquetes; 403k, 10 clases; fichero ordenado.
3. **Classes are very unbalanced** - barra log (`figs/class_balance.png`); raras 221-407.
4. **Pipeline** - diagrama TikZ; quitar 9 constantes + 3 duplicadas; clip p99.9; ratios; Pipeline impute->scale->clf.
5. **Models** - simple: arbol; complejo: RF balanceado; MLP referencia.
6. **Why 5-fold cross-validation** - `figs/k_sweep.png` (K=2/3/5/10, media +/- desv y tiempo); grouping por fila.
7. **Results** - `figs/slide_results.png` (macro-F1 honesto vs full); RF mejor.
8. **Recall by attack class** - `figs/per_class_recall.png`; DoS/Shellcode/Worms < 0.5.
9. **Is the detector useful?** - `figs/detector_summary.png`; falsas alarmas 2.8%, ataques perdidos 0.3%.
10. **Blind test** - `predict.py` CSV->Label, 500 flujos < 3 s.
11. **Thank you** - preguntas.

Notas: pocas palabras por slide, cifras en figuras. Tener a mano `metrics.json`, `metrics_holdout.json`, `metrics_cv.json`, `metrics_full.json`, `metrics_kfold.json`.
