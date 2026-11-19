# _archive

Material que ya no se usa pero se conserva para no perder trazabilidad.
Nada de lo que hay aquí lo lee `run_all.sh` ni los cuadernos de `edu/`.

## root-builds/

Compilaciones antiguas del informe y de las diapositivas, hechas desde la raíz
del proyecto el 18 de noviembre de 2026:

| Fichero | Hora | Tamaño |
|---|---|---|
| `report_phase2.pdf` | 10:23 | 176 kB |
| `slides_phase2.pdf` | 11:39 | 243 kB |

Van acompañadas de sus auxiliares de LaTeX (`.aux`, `.log`, `.out`, `.nav`,
`.snm`, `.toc`), que son locales y no se versionan.

Se archivaron porque duplicaban el PDF vigente con contenido más antiguo: desde
que `run_all.sh` compila dentro de `reports/`, la raíz ya no produce entregables
y un PDF suelto allí no correspondía con ningún `.tex`. Las versiones vigentes
son:

- `reports/report_phase2.tex` → `reports/report_phase2.pdf`
- `reports/slides_phase2.tex` → `reports/slides_phase2.pdf`

## next-phase/

Material de *adversarial examples*, *membership inference* y *envenenamiento*
que se preparó para una entrega posterior y **nunca entró en el informe ni en las
diapositivas**:

| Fichero | Qué es |
|---|---|
| `adversarial.py` | Evasión de caja negra ±10 % (10.4 % árbol / 42.4 % MLP), transferencia entre modelos y entrenamiento adversarial |
| `metrics_p2_adversarial.json` | Su salida |
| `privacy_poisoning.py` | Membership inference (AUC 0.506 / 0.585) y backdoor con 2 % de etiquetas envenenadas |
| `metrics_p2_privacy_poisoning.json` | Su salida |
| `11_adversarial.ipynb` | Cuaderno que lo explicaba |
| `12_features_paquete_privacidad.ipynb` | Versión antigua del cuaderno 12, con la parte de privacidad (membership AUC 0.506/0.585 y backdoor con 2 % de etiquetas) |

El cuaderno vigente es `edu/12_features_paquete.ipynb`, que conserva solo la parte
de las cuatro features (0.456→0.497) porque es la que sostiene una cifra del
informe.

## Lo que no está aquí

- `src/build_edu_notebooks.py`, `src/build_edu_notebooks2.py` y
  `src/build_edu_notebooks3.py` **no** son versiones sucesivas: cada uno genera
  un tramo distinto de `edu/` (00–02, 03–07 y 08–12). Los tres siguen en `src/`.
- `reports/figs/archive/` lo gestiona `src/tidy_figs.py`: mueve ahí las figuras
  que el informe y las diapositivas ya no referencian. No borrar a mano.
