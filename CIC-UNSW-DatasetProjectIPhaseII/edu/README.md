# Cuadernos educativos — Fase II

Material interno para entender **por qué** el proyecto toma cada decisión. No se
corrige; seguimos el estilo de los cuadernos de la asignatura
(`docs/sequential/`, `docs/MLP_sklearn_to_torch.ipynb`).

Se ejecutan desde esta carpeta, con el entorno del repositorio:

```sh
cd CIC-UNSW-DatasetProjectIPhaseII/edu
source ../../.venv/bin/activate
jupyter lab            # o abrir cada .ipynb
```

## Decisiones del proyecto

| Cuaderno | Qué explica | Decisión del informe |
|---|---|---|
| `00_duplicados_y_validacion.ipynb` | De 18 540 filas a 2 384 firmas; split aleatorio vs deduplicado vs CV agrupada | Por qué 0.777 es la cifra honesta y 0.98 no |
| `01_etiquetado.ipynb` | De las ventanas `rule,src,start,end` a una etiqueta por flujo; las dos convenciones del generador | Por qué el etiquetador acepta origen o destino y comprueba la firma |
| `02_fuga_de_informacion.ipynb` | La cascada con tres protocolos: 0.838 → 0.82 → 0.403 | Por qué la cascada es un resultado negativo |
| `03_metricas.ipynb` | Línea base, matriz de confusión y tabla por clase | Por qué macro-F1 y por qué el árbol se queda en 0.443 |
| `04_features.ipynb` | Varianza, correlación e importancia por permutación | Por qué esas 11 features y no otras |
| `05_cross_group.ipynb` | Resultados de los 4 grupos con el modelo congelado, las 15 features fuera de casa y Phase I sobre nuestro tráfico | Por qué transfiere (0.89), por qué suben los falsos positivos y por qué la transferencia es asimétrica |
| `06_representatividad_ks.ipynb` | Qué mide Kolmogorov–Smirnov y por qué no usamos el p-valor | Por qué synflood es representativo y el fondo no |
| `07_pipeline.ipynb` | Generador → extractor → dataset → modelos, con los comandos y los conteos | Cómo se reproduce todo |
| `08_techo_de_etiquetas.ipynb` | Clasificador oráculo por firma: 0.840 con 9 clases, 0.986 fusionando los dos floods | Cuánto margen tiene de verdad el multiclase y cuánto es el techo de las etiquetas |
| `09_fondo_real_y_falsas_alarmas.ipynb` | Modelos congelados sobre `office-quiet` y `office-day`, y el autoencoder como alarma | Por qué el árbol se entrega (0.2–2.7 % FAR), el MLP no (51 %) y el autoencoder tampoco (100 %) |
| `10_multiclase_dos_protocolos.ipynb` | 0.456 a nivel de fila frente a 0.751 a nivel de firma; clases con una sola firma | Por qué el mismo modelo da dos cifras y por qué 8/9 es el techo estructural |
| `12_features_paquete.ipynb` | Las cuatro features de paquete (0.456→0.497, 5/5 semillas) y el FT-Transformer sobre las features | Por qué entran en el multiclase, por qué el binario no las necesita y por qué la atención no mejora al árbol |

## Preparación de la defensa

| Cuaderno | Qué contiene |
|---|---|
| `13_preparar_defensa.ipynb` | Reparto y tiempos, cifras cargadas de `reports/`, guion por diapositiva, comprobación del deck y banco de preguntas. Acompaña a `reports/chuleta_defensa.md` y al guion completo `reports/guion_defensa.md`. |

## Adaptaciones del material de la asignatura

| Cuaderno | Basado en | Conclusión |
|---|---|---|
| `mlp_cnn_phase2.ipynb` | `MLP_sklearn_to_torch.ipynb` (MNIST → CNN) | La CNN-1D (0.579) gana al MLP (0.491) pero no al árbol (0.777); en multiclase pierde |
| `gru_secuencias_phase2.ipynb` | `LSTM_and_Transformer_EN.ipynb` | GRU 0.956 y LSTM 0.922 **por ventana**, no comparables con el flujo a flujo |

## Notas

- Los cuadernos leen los CSV del proyecto (`../phase2_flows_*.csv`) y los JSON
  de `../reports/`, que sí están en git; no necesitan `data/`.
- `05_cross_group.ipynb` lee los resultados ya calculados
  (`reports/cross_group.json`); para recalcular un grupo hace falta
  `data/cross_group/<letra>/`, que no se versiona.
- Las cifras de las conclusiones son las del informe; si se regenera el
  dataset o los modelos, hay que volver a ejecutar los cuadernos.
- Los generadores de los cuadernos están en `src/`, uno por tramo:
  `build_edu_notebooks.py` (00–02), `build_edu_notebooks2.py` (03–07) y
  `build_edu_notebooks3.py` (08–12). No son versiones sucesivas: hacen falta los
  tres para reconstruir `edu/`. El cuaderno `13_preparar_defensa.ipynb` es de
  preparación de la defensa y se mantiene a mano, junto con
  `reports/chuleta_defensa.md`.
