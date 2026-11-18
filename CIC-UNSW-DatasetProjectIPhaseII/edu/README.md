# Cuadernos educativos — Fase II

Material interno para entender **por qué** el proyecto toma cada decisión. No se
corrige; los adaptamos del estilo de los cuadernos de la asignatura
(`docs/sequential/`, `docs/MLP_sklearn_to_torch.ipynb`).

Se ejecutan desde esta carpeta, con el entorno del repositorio:

```sh
cd CIC-UNSW-DatasetProjectIPhaseII/edu
source ../../.venv/bin/activate
jupyter lab            # o abrir cada .ipynb
```

## Orden recomendado

| Cuaderno | Qué explica | Decisión del informe |
|---|---|---|
| `00_duplicados_y_validacion.ipynb` | De 18 540 filas a 2 384 firmas; split aleatorio vs deduplicado vs CV agrupada | Por qué 0.777 es la cifra honesta y 0.98 no |
| `01_etiquetado.ipynb` | De las ventanas `rule,src,start,end` a una etiqueta por flujo; las dos convenciones del generador | Por qué el etiquetador acepta origen o destino y comprueba la firma |
| `02_fuga_de_informacion.ipynb` | La cascada con tres protocolos: 0.838 → 0.82 → 0.403 | Por qué la cascada es un resultado negativo |
| `mlp_cnn_phase2.ipynb` | Adaptación del cuaderno de MLP→CNN (dígitos 8×8) | Por qué la CNN no desplaza al árbol en datos tabulares |
| `gru_secuencias_phase2.ipynb` | Adaptación del cuaderno de secuencias (GRU/LSTM) | Por qué 0.956 "por ventana" no es comparable con el flujo a flujo |

## Notas

- Los cuadernos leen los CSV del proyecto (`../phase2_flows_*.csv`), que sí
  están en git; no necesitan `data/`.
- Las cifras que se citan en las conclusiones son las del informe; si se
  regenera el dataset hay que volver a ejecutarlos.
- El cuaderno de cross-group no está aquí porque depende de `data/cross_group/`,
  que no se versiona (son capturas de otros grupos).
