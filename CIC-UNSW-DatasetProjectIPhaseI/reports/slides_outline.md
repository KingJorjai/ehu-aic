# Defensa - guion de slides (10 min, inglés)

Deck en `reports/slides.tex` (Beamer `metropolis`, branding EHU) -> `reports/slides.pdf`. 13 principales + 4 backup, ~10 min (una diapo < 1 min).

Principales:
1. **Portada** - titulo, autores, logos.
2. **The problem** - flujos vs paquetes; 403k, 10 clases; simple + complejo.
3. **Classes are very unbalanced** - `class_balance.png`; raras 221-407; decision: macro-F1.
4. **Preprocessing decisions** - `boxplot_flowbytes.png`; quitar 9 constantes+3 duplicadas, clip p99.9, imputer, sin one-hot, Standard.
5. **Pipeline** - diagrama TikZ; un Pipeline por modelo, guardado con joblib.
6. **Model decisions** - simple arbol, complejo RF, MLP referencia, alternativas descartadas con numeros.
7. **Evaluation decisions** - `k_sweep.png`; estratificado, 5-fold, folds agrupados por fila, holdout honesto.
8. **Results** - `slide_results.png`; RF mejor.
9. **Recall by attack class** - `per_class_recall.png`; DoS/Shellcode/Worms < 0.5.
10. **Is the detector useful?** - `detector_summary.png`; falsas alarmas 2.8%, perdidos 0.3%.
11. **What we learned** - tabla decision -> evidencia.
12. **Blind test** - `predict.py` CSV->Label, 500 flujos < 3 s.
13. **Thank you**.

Backup (`\appendix`, para Q&A): preprocessing details (clip sweep, Standard vs Robust), alternatives tried (KNN/ET/HGB/voting/stacking), MLP budget, data quality (duplicados/fuga).

Notas: pocas palabras por slide, cifras en figuras. Tener a mano los `metrics*.json`.
