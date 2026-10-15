# Defensa 19-oct — guion de slides (5–10 min, inglés)

Deck en `reports/slides.tex` (Beamer `metropolis`, branding EHU) → `reports/slides.pdf`, 11 diapositivas, ~8 min.

1. **Portada** — título, autores, logos EHU/Informatika.
2. **Problem and data** — flujos vs paquetes; 403k, 10 clases; fichero ordenado.
3. **Classes are highly unbalanced** — barra log (`figs/class_balance.png`); raras 221–407.
4. **Preprocessing and pipeline** — quitar 9 constantes + 3 duplicadas; clip p99.9; ratios; Pipeline impute→scale→clf.
5. **Models** — simple: árbol; complejo: RF balanceado; MLP de referencia.
6. **Evaluation protocol** — hallazgo de 125.861 duplicados (36% de fuga); holdout honesto deduplicado.
7. **Results** — `figs/slide_results.png` (macro-F1 honesto vs full); RF mejor (0.638 / 0.668).
8. **Where the errors are** — `figs/cm_rf_holdout.png`; Shellcode/Analysis/DoS bajos.
9. **Blind-test readiness** — `predict.py` CSV→Label, 500 flujos <3 s.
10. **Conclusions** — RF final; fuga infla accuracy, no macro-F1; raras = límite.
11. **Thanks / questions**.

Notas para el presentador: no explicar qué es un árbol/MLP; contar decisiones con números; tener a mano `reports/metrics.json`, `metrics_holdout.json` y `metrics_full.json`.
