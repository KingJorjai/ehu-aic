"""Build the extended teaching notebooks in edu/ (03-07)."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
EDU = os.path.join(os.path.dirname(os.path.dirname(HERE)), "edu")


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [], "source": text.splitlines(keepends=True)}


def notebook(cells):
    return {"cells": cells,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                        "name": "python3"},
                         "language_info": {"name": "python", "version": "3.14"}},
            "nbformat": 4, "nbformat_minor": 5}


NB03 = notebook([
    md("""# 03 · Métricas: por qué macro-F1 y qué dice la tabla por clase

Con 9 clases y un 32% de benigno, la accuracy engaña. Este cuaderno reproduce las métricas del informe y explica cómo se lee la tabla por clase del árbol multiclase.
"""),
    code("""import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

sys.path.insert(0, '../src')
from preprocess2 import prepare_features

df = pd.read_csv('../phase2_flows_bin.csv')
X, y, cols = prepare_features(df, 'label_bin')
"""),
    md("""## 1. La línea base: predecir siempre "benigno"
"""),
    code("""mayoria = np.zeros(len(y), dtype=int)
print(f'accuracy  : {accuracy_score(y, mayoria):.3f}')
print(f'macro-F1  : {f1_score(y, mayoria, average="macro"):.3f}')
print(f'F1 benigno: {f1_score(y, mayoria, pos_label=0):.3f}')
"""),
    md("""La accuracy parece aceptable (todo es benigno en un 32%), pero el macro-F1 se hunde porque la clase ataque saca 0. Por eso el informe usa macro-F1.

## 2. CV agrupada con el árbol
"""),
    code("""grupos = pd.util.hash_pandas_object(X, index=False).values
skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)

P, T = [], []
for tr, te in skf.split(X, y, groups=grupos):
    m = DecisionTreeClassifier(max_depth=20, class_weight='balanced', random_state=0)
    m.fit(X.iloc[tr], y.iloc[tr])
    P.append(m.predict(X.iloc[te]))
    T.append(y.iloc[te].to_numpy())
P, T = np.concatenate(P), np.concatenate(T)

print(f'accuracy : {accuracy_score(T, P):.3f}')
print(f'macro-F1 : {f1_score(T, P, average="macro"):.3f}')
print(confusion_matrix(T, P))
"""),
    md("""La matriz de confusión (filas = verdad, columnas = predicción) muestra el intercambio: se acierta mucho ataque, pero se pierde una parte importante de benigno.

## 3. La tabla por clase del modelo multiclase

Es el mismo árbol, con las 9 clases. Tarda unos segundos.
"""),
    code("""dfm = pd.read_csv('../phase2_flows_multi.csv')
Xm, ym, colsm = prepare_features(dfm, 'label')
gm = pd.util.hash_pandas_object(Xm, index=False).values

skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
Pm, Tm = [], []
for tr, te in skf.split(Xm, ym, groups=gm):
    m = DecisionTreeClassifier(max_depth=20, class_weight='balanced', random_state=0)
    m.fit(Xm.iloc[tr], ym.iloc[tr])
    Pm.append(m.predict(Xm.iloc[te]))
    Tm.append(ym.iloc[te].to_numpy())
Pm, Tm = np.concatenate(Pm), np.concatenate(Tm)

print(classification_report(Tm, Pm, zero_division=0, digits=2))
print(f'macro-F1: {f1_score(Tm, Pm, average="macro", zero_division=0):.3f}')
"""),
    md("""## Conclusión

- **macro-F1** es la métrica principal porque cada clase pesa igual; con accuracy, predecir siempre benigno ya da 0.32.
- En el árbol multiclase el problema no es encontrar ataques (varios tienen recall 1.00), sino **no inventarlos**: `beacon` tiene precisión 0.02 y el benigno recall 0.17.
- Los floods que comparten firma (`synflood`/`synflooddist`, `udpflood`) no se separan: el mismo vector de features puede ser dos clases.
- Por eso el informe publica precisión y recall por clase, y entrega el árbol multiclase con 0.443, no un número agregado que lo esconda.
"""),
])

NB04 = notebook([
    md("""# 04 · Features: cómo se eligen y cuáles importan

El enunciado pide describir **y discutir** las features. Este cuaderno reproduce el análisis: varianza, correlación e importancia por permutación.
"""),
    code("""import sys
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, '../src')
from preprocess2 import prepare_features

df = pd.read_csv('../phase2_flows_bin.csv')
X, y, cols = prepare_features(df, 'label_bin')
print(f'{len(cols)} features:', list(cols))
"""),
    md("""## 1. ¿Hay features constantes o casi constantes?

Una feature con varianza ~0 no aporta nada y solo añade ruido.
"""),
    code("""var = X.var().sort_values()
print(var.round(4))
"""),
    md("""## 2. Correlación entre features

Si dos features son casi la misma, una sobra. Miramos los pares con |r| alto.
"""),
    code("""corr = X.corr().abs()
pares = (corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
             .stack().sort_values(ascending=False))
print(pares.head(6).round(3))
"""),
    md("""## 3. Importancia por permutación

Se baraja una feature y se mide cuánto empeora el modelo. Si barajarla no cambia nada, la feature no se usa.
"""),
    code("""Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)
sc = StandardScaler().fit(Xtr)
mlp = MLPClassifier(hidden_layer_sizes=(100,), max_iter=300, random_state=0)
mlp.fit(sc.transform(Xtr), ytr)

res = permutation_importance(mlp, sc.transform(Xte), yte, n_repeats=5,
                             random_state=0, scoring='f1_macro')
imp = pd.Series(res.importances_mean, index=cols).sort_values(ascending=False)
print(imp.round(3))
"""),
    md("""## Conclusión

- Importan sobre todo **bytes** y **syn_only_frac**; después `fwd_byte_share` y `mean_pkt_size`. Protocolo y std de IAT aportan menos de lo que parecía en la versión anterior del dataset.
- Dos pares están muy correlacionados (`pkts`/`bytes` 0.966, `bytes_per_s`/`pkts_per_s` 0.944), pero ninguna feature es constante y quitar una de cada par deja el árbol prácticamente igual: no aplicamos filtro de varianza ni de correlación.
- Las features son **de comportamiento** (tamaño, tiempo, proporción de SYN); no usamos IPs ni puertos porque el modelo memorizaría el objetivo en vez de aprender el patrón.
"""),
])

NB05 = notebook([
    md("""# 05 · Cross-group: el modelo congelado en capturas de otros grupos

El enunciado pide probar el modelo binario en capturas de al menos dos grupos. Este cuaderno lee los resultados ya calculados y explica cómo se obtuvieron: sin entrenar ni ajustar nada con sus datos.
"""),
    code("""import json
import os
import pandas as pd

ruta = '../reports/cross_group.json'
d = json.load(open(ruta))
print('tipo:', d.get('kind'), '| protocolo:', d.get('protocol'))

filas = []
for grupo, v in d['groups'].items():
    p = v['pooled']
    filas.append(dict(grupo=grupo, capturas=p['captures'], flujos=p['n_flows'],
                      f1=p['mean_f1_attack_captures'], far=p['mean_far_captures'],
                      miss=p['miss']))
print(pd.DataFrame(filas).to_string(index=False))
"""),
    md("""## 1. Cuánto se parece cada grupo a nuestro barrido

Los parámetros del generador, cuando el grupo los dio, permiten explicar los fallos.
"""),
    code("""for grupo, v in d['groups'].items():
    params = v.get('params') or {}
    resumen = {k: params[k] for k in ('pattern', 'bots', 'rate', 'background_events', 'seed')
               if k in params}
    print(f"{grupo}: {resumen if resumen else 'sin parámetros'}")
"""),
    md("""## 2. Detalle por captura de un grupo

El F1 agregado depende de la mezcla de patrones; por eso el informe promedia por captura y muestra el detalle en un anexo.
"""),
    code("""grupo = sorted(d['groups'])[0]
detalle = d['groups'][grupo]['captures']
print(pd.DataFrame(detalle).T[['n_flows', 'attack_flows', 'f1_macro', 'FAR', 'miss']].to_string())
"""),
    md("""## 3. ¿Y las cuatro features de paquete?

El binario entregado usa las once features de flujo. La pregunta natural es si las
cuatro de forma de paquete, que sí usa el multiclase, habrían ayudado fuera de
casa. Se entrenan los mismos dos modelos con quince y se repite el test congelado.
"""),
    code("""base_t = json.load(open('../reports/cross_group_tree.json'))['groups']
base_m = json.load(open('../reports/cross_group.json'))['groups']
ext_t = json.load(open('../reports/metrics_p2_cross_group_ext_tree.json'))['groups']
ext_m = json.load(open('../reports/metrics_p2_cross_group_ext_mlp.json'))['groups']

filas = []
for g in sorted(base_t):
    filas.append(dict(grupo=g,
                      arbol_11=base_t[g]['pooled']['mean_f1_attack_captures'],
                      arbol_15=ext_t[g]['pooled']['mean_f1_attack_captures'],
                      mlp_11=base_m[g]['pooled']['mean_f1_attack_captures'],
                      mlp_15=ext_m[g]['pooled']['mean_f1_attack_captures'],
                      far_arbol_11=base_t[g]['pooled']['mean_far_captures'],
                      far_arbol_15=ext_t[g]['pooled']['mean_far_captures']))
print(pd.DataFrame(filas).to_string(index=False))
"""),
    md("""Las quince no mejoran al árbol y dan al MLP como mucho +0.009, con un FAR
igual o medio punto menor: no hay nada que cobrar. Cambiar los modelos entregados
obligaría además a repetir todas las cifras del informe, así que el binario se
queda con once.

## 4. El otro sentido: Phase I sobre nuestros pcaps

`compare_phases.py` responde una dirección (nuestras features sobre el dataset de
Phase I). La contraria necesita CICFlowMeter: se extraen sus 76 columnas de
nuestras capturas, se mapean a las que esperan los modelos de Phase I y se
puntúan. Ojo con las unidades --- CICFlowMeter da segundos y CIC-UNSW
microsegundos, y sin escalar las comparaciones no significan nada.
"""),
    code("""d12 = json.load(open('../reports/metrics_p2_phase1_on_phase2.json'))
print(json.dumps(d12['summary'], indent=1))
print('flujos por captura (CICFlowMeter, nuestro extractor):',
      {k: (v['cicflowmeter_flows'], v['ours_flows'])
       for k, v in list(d12['captures'].items())[:3]})
"""),
    md("""El árbol de Phase I marca como ataque el **97 %** del tráfico limpio y el MLP da
probabilidad 1.0 a *benigno* en todos los flujos: los dos colapsan a una clase.
Nuestro árbol marca el 14 %. La transferencia es asimétrica --- nuestras features
viajan a su dataset, su modelo no viaja al nuestro --- y los dos extractores no
segmentan igual (37 flujos frente a 73 en la misma captura limpia), así que la
comparación es de tráfico, no flujo a flujo.

## Conclusión

- **Ningún ataque se pierde** en las 34 capturas (el peor caso por captura es 0.1%).
- El F1 medio por captura se queda en **0.89** en los cuatro grupos: el modelo transfiere.
- El coste son falsos positivos (14-20%) porque su fondo no es el nuestro: nuestros flujos limpios son de un paquete y los suyos tienen conexiones largas.
- No se ha entrenado ni ajustado nada con sus datos; el modelo y el umbral (0.5) estaban fijados de antemano. Sus parámetros se guardan solo para explicar los errores.

Para recalcular un grupo:

```sh
python src/cross_group_eval.py --group "Group A" --dir data/cross_group/A
```
"""),
])

NB06 = notebook([
    md("""# 06 · Representatividad: qué mide Kolmogorov–Smirnov y cómo se lee

El informe compara nuestros flujos con las capturas de referencia del laboratorio. Este cuaderno explica el estadístico y por qué usamos la **distancia** y no el p-valor.
"""),
    code("""import json
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

rng = np.random.default_rng(0)
a = rng.normal(0, 1, 500)
b = rng.normal(0, 1, 500)      # misma distribución
c = rng.normal(1.5, 1, 500)    # desplazada
for nombre, x in (('misma distribución', b), ('desplazada', c)):
    s, p = ks_2samp(a, x)
    print(f'{nombre:20s} KS={s:.3f}  p={p:.2g}')
"""),
    md("""El estadístico es la **distancia vertical máxima** entre las dos funciones de distribución acumulada: 0 = idénticas, 1 = sin solape.

Con 500 puntos, una diferencia de 0.07 ya sale "significativa" (p < 0.05). Por eso el informe usa el **tamaño del efecto** (la distancia) y no el p-valor: la pregunta es "¿está lo bastante cerca?", no "¿son idénticas?".
"""),
    code("""d = json.load(open('../reports/metrics_p2_representativeness.json'))
filas = []
for nombre, v in d.items():
    filas.append(dict(comparacion=nombre, n_ref=v['n_ref'], n_gen=v['n_gen'],
                      KS_medio=round(v['mean_ks'], 3), KS_max=round(v['max_ks'], 3)))
print(pd.DataFrame(filas).to_string(index=False))
"""),
    md("""## Conclusión

- **synflood** se parece mucho a la referencia (KS medio 0.07): es el patrón más representativo.
- **fondo** (0.56) y **beacon** (0.72) no: el generador produce eventos cortos y de un paquete, mientras la captura de oficina tiene flujos largos (mediana 2.7 s, 18 paquetes, 11 kB frente a 1 paquete de 62 B).
- Dos matices: KS mira el grueso de la distribución (no unos pocos extremos) y no captura la distribución conjunta. Un KS bajo significa "los flujos típicos se parecen", no "el tráfico es idéntico".
- Como el desajuste viene del generador y no del clasificador, se reporta como **limitación del dataset**, no del modelo.
"""),
])

NB07 = notebook([
    md("""# 07 · El pipeline de principio a fin

Todo el proyecto se reproduce con dos comandos. Este cuaderno enseña qué hace cada pieza y qué ficheros produce.
"""),
    md("""## 1. Generar tráfico y extraer flujos

```sh
bash src/gen_phase2.sh          # 36 pcaps + flujos en data/ (ignorado por git)
python src/make_dataset.py      # phase2_flows_bin.csv y phase2_flows_multi.csv
```

`gen_phase2.sh` llama a `gen_traffic` y luego a la herramienta de sesión 5:

```sh
gen_traffic --out data/synflood_b1_s1.pcap --seed 1 --background 120 --events 40 \\
            --pattern synflood --start 60 --duration 20 --rate 30 --bots 1
./nids --pcap data/synflood_b1_s1.pcap --labels data/synflood_b1_s1.pcap.labels.csv \\
       --conf nids.conf --t-start --output data/synflood_b1_s1
```

El generador es determinista: los mismos parámetros producen el mismo pcap.
"""),
    code("""import pandas as pd
man = pd.read_csv('../reports/manifest.csv')
print(f'{len(man)} capturas en el barrido')
print(man.groupby('pattern').size().to_string())
"""),
    md("""## 2. El dataset

Los dos CSV tienen las mismas 18 540 filas; solo cambia la etiqueta.
"""),
    code("""b = pd.read_csv('../phase2_flows_bin.csv')
m = pd.read_csv('../phase2_flows_multi.csv')
print('binario   :', b.shape, b['label_bin'].value_counts().to_dict())
print('multiclase:', m.shape, m['label'].value_counts().to_dict())
print('mismas filas de features:', b.drop(columns=['label_bin']).equals(m.drop(columns=['label'])))
"""),
    md("""## 3. Entrenar y predecir

```sh
python src/train2.py --task binary
python src/train2.py --task multi
python src/predict2.py --model models/p2_binary_mlp.pkl --input in.csv --output pred.csv
```

`train2.py` guarda los modelos en `models/` y las métricas en `reports/`; `predict2.py` escribe etiqueta, probabilidad y aviso al umbral.

## 4. Comprobar que el informe sigue cuadrando

```sh
python src/check_report.py     # compara cada cifra del .tex con los JSON
```

Es la red de seguridad: si se regenera algo y el informe no se actualiza, el checker falla.
"""),
    md("""## Conclusión

- El pipeline tiene tres piezas: **generador** (sesión 6), **extractor** (sesión 5) y **modelos** (scikit-learn + torch).
- `run_all.sh` ejecuta todo en orden (y `--full` añade los experimentos lentos).
- Todo lo que se publica en el informe sale de un JSON reproducible; `check_report.py` lo verifica.
"""),
])

for name, nb in (("03_metricas.ipynb", NB03),
                 ("04_features.ipynb", NB04),
                 ("05_cross_group.ipynb", NB05),
                 ("06_representatividad_ks.ipynb", NB06),
                 ("07_pipeline.ipynb", NB07)):
    with open(os.path.join(EDU, name), "w") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
    print("wrote", name)
