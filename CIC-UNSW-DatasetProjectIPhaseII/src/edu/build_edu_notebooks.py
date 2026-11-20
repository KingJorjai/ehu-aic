"""Build the three teaching notebooks in edu/ (Fase II)."""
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


NB00 = notebook([
    md("""# 00 · Datos y validación: por qué no nos creemos un split aleatorio

Tenemos 18 540 flujos generados con `gen_traffic`, pero el generador emite eventos de un solo paquete: muchos flujos del mismo patrón son **idénticos**. Antes de mirar ningún modelo, contemos cuántos patrones distintos hay realmente y qué le hace eso a la validación.

Este cuaderno reproduce la decisión de la sección 4 del informe: **por qué la cifra honesta es la validación cruzada agrupada**.
"""),
    code("""import sys
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split, StratifiedGroupKFold
from sklearn.metrics import f1_score

sys.path.insert(0, '../src')
from preprocess2 import prepare_features

df = pd.read_csv('../phase2_flows_bin.csv')
# el mismo preprocesado que el pipeline: protocolo a número y recorte de colas
X, y, cols = prepare_features(df, 'label_bin')

firmas = X.drop_duplicates()
print(f'filas              : {len(df):,}')
print(f'vectores distintos : {len(firmas):,}')
print(f'filas duplicadas   : {len(df) - len(firmas):,} ({100*(1-len(firmas)/len(df)):.1f}%)')
"""),
    md("""## 1. El grupo más grande

Un solo vector de features puede aparecer miles de veces. Eso no es un error del generador: es que un SYN de un paquete siempre tiene los mismos 11 números.
"""),
    code("""grupos = X.groupby(list(X.columns), dropna=False).size().sort_values(ascending=False)
print(grupos.head(5))
"""),
    md("""## 2. Split aleatorio: el mismo flujo a los dos lados

Con un `train_test_split` normal, las filas idénticas caen unas en entrenamiento y otras en test. El modelo "acierta" porque ya las había visto.
"""),
    code("""def arbol():
    return DecisionTreeClassifier(max_depth=5, class_weight='balanced', random_state=0)

Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)
m = arbol().fit(Xtr, ytr)
f1_aleatorio = f1_score(yte, m.predict(Xte), average='macro')
print(f'split aleatorio 80/20 : macro-F1 = {f1_aleatorio:.3f}')
"""),
    md("""## 3. Deduplicando antes de partir

Si quitamos las filas idénticas, el split aleatorio ya no repite filas exactas. Sigue siendo un reparto aleatorio de **firmas**, pero al menos no hay fuga directa.
"""),
    code("""Xd = X.copy(); Xd['_y'] = y.values
uni = Xd.drop_duplicates(subset=list(X.columns)).reset_index(drop=True)
Xu, yu = uni.drop(columns=['_y']), uni['_y']

Xtr, Xte, ytr, yte = train_test_split(Xu, yu, test_size=0.2, stratify=yu, random_state=0)
m = arbol().fit(Xtr, ytr)
f1_dedup = f1_score(yte, m.predict(Xte), average='macro')
print(f'holdout deduplicado   : macro-F1 = {f1_dedup:.3f}   ({len(Xu):,} filas únicas)')
"""),
    md("""## 4. Validación cruzada agrupada: la firma entera en un solo fold

Aquí agrupamos por la huella de la fila: todas las copias de una misma firma caen en el mismo fold. Es lo más parecido a "capturas nuevas".
"""),
    code("""grupos = pd.util.hash_pandas_object(X, index=False).values
skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)

P, T = [], []
for tr, te in skf.split(X, y, groups=grupos):
    m = arbol().fit(X.iloc[tr], y.iloc[tr])
    P.append(m.predict(X.iloc[te]))
    T.append(y.iloc[te].to_numpy())
f1_agrupada = f1_score(np.concatenate(T), np.concatenate(P), average='macro')
print(f'CV agrupada 5-fold    : macro-F1 = {f1_agrupada:.3f}')
"""),
    md("""## Conclusión

| Protocolo | macro-F1 | Qué mide |
|---|---|---|
| Split aleatorio | ~0.98 | el modelo reconoce flujos que ya vio |
| Holdout deduplicado | ~0.95 | sin filas idénticas, pero mismo reparto aleatorio |
| CV agrupada | ~0.77 | firmas enteras fuera del entrenamiento |

(Con el árbol de profundidad 20 que entrega el informe, el deduplicado sube a 0.977; lo que no cambia es la brecha con la CV agrupada.)

- El 0.98 no es mentira, pero **no responde a la pregunta del NIDS**: en una red nueva no veremos las mismas firmas.
- La CV agrupada es más dura porque los folds quedan descompensados (hay folds con casi todo ataque y folds con casi todo benigno). Por eso el informe promedia las predicciones de los cinco folds en vez de hacer la media de los cinco F1.
- Cifras del informe con el modelo entregado: árbol depth 20 **0.777**, MLP **0.491**, holdout deduplicado del MLP **0.979**.
"""),
])

NB01 = notebook([
    md("""# 01 · Etiquetado: de las ventanas del generador a una etiqueta por flujo

`gen_traffic` no etiqueta flujos: escribe un fichero `labels.csv` con **ventanas** (`rule,src,start,end`). Convertir eso en una etiqueta por flujo es una decisión de diseño, y de ella depende todo el dataset.

La regla que usamos: una ventana marca un flujo si el flujo cae en el tiempo **y** cumple la firma del patrón (SYN, puerto 80, UDP al puerto 53...).
"""),
    md("""## 1. Dos convenciones en el mismo generador

Dos ventanas reales de nuestras capturas:

```
udpflood,10.1.0.5,1700000060,1700000080        # 10.1.0.5 es la VÍCTIMA
synflood,203.0.113.50,1700000060,1700000080    # 203.0.113.50 es el ATACANTE
```

En los ataques de un solo origen el generador escribe al atacante; en los distribuidos escribe a la víctima, porque con muchos bots el único host estable es el atacado. Por eso la regla no puede ser solo "host + tiempo": hay que aceptar origen **o** destino y comprobar la firma.
"""),
    code("""ventanas = [
    # rule, host, inicio, fin
    ('udpflood', '10.1.0.5', 1700000060, 1700000080),      # víctima
    ('synflood', '203.0.113.50', 1700000060, 1700000080),  # atacante
    ('synflood', '10.1.0.28',    1700201450, 1700201455),  # atacante en office-day
    ('beacon',   '10.1.0.17',    1700200030, 1700201784),
]

flujos = [
    dict(nombre='SYN flood',       proto='TCP', src='203.0.113.50', dst='10.1.0.5',
         dport=80,    pkts=1,   syn=1,   t=1700000065),
    dict(nombre='UDP flood',       proto='UDP', src='203.0.113.50', dst='10.1.0.5',
         dport=4444,  pkts=1,   syn=0,   t=1700000065),
    dict(nombre='respuesta UDP',   proto='UDP', src='10.1.0.5',     dst='203.0.113.50',
         dport=51978, pkts=1,   syn=0,   t=1700000065),
    dict(nombre='conexión larga',  proto='TCP', src='10.1.0.28',    dst='10.1.0.4',
         dport=993,   pkts=353, syn=1,   t=1700201452),
]
for f in flujos:
    print(f)
"""),
    md("""## 2. La regla, en Python

La misma lógica que el etiquetador en C. La parte importante es que las ventanas de beacon son de **host**, no de flujo corto: en `office-day` el host del beacon también hace otras cosas, y la referencia etiqueta todo lo que inicia.
"""),
    code("""def etiqueta(flujo, ventanas):
    for regla, host, ini, fin in ventanas:
        if not (ini - 1 <= flujo['t'] <= fin + 1):
            continue
        involucrado = host in (flujo['src'], flujo['dst'])
        if not involucrado:
            continue
        syn_frac = flujo['syn'] / flujo['pkts'] if flujo['pkts'] else 0
        if regla in ('synflood', 'synflooddist'):
            # inundación de SYN, o conexión larga que abre el host atacante
            if flujo['proto'] == 'TCP' and (syn_frac >= 0.5 or
                                            (flujo['syn'] >= 1 and flujo['pkts'] >= 100)):
                return regla
        elif regla == 'udpflood':
            if flujo['proto'] == 'UDP' and flujo['dst'] == host:
                return regla
        elif regla == 'beacon':
            if flujo['proto'] == 'TCP' and flujo['src'] == host:
                return regla
    return 'benign'

for f in flujos:
    print(f"{f['nombre']:16s} -> {etiqueta(f, ventanas)}")
"""),
    md("""## Conclusión

- **SYN flood** → `synflood`: un paquete, 100 % SYN. 
- **UDP flood** → `udpflood`: el host de la ventana es la víctima, y el flujo va **hacia** ella.
- **Respuesta UDP** → `benign`: va en sentido contrario; una respuesta no es el ataque.
- **Conexión larga** → `synflood`: es una conexión de 353 paquetes que abre el atacante en plena ventana. Sin esta cláusula, el etiquetador y la referencia del laboratorio diferían en exactamente ese flujo.

Comprobación en el informe: el etiquetador reproduce **3 397 de 3 397** flujos y **1 811 de 1 811** ventanas de la captura de referencia `office-day`, y da exactamente las mismas 18 540 etiquetas que la versión anterior del dataset.
"""),
])

NB02 = notebook([
    md("""# 02 · Fuga de información: por qué la cascada pasó de 0.838 a 0.403

Durante el proyecto la cascada (una compuerta binaria y luego un árbol que solo ve ataques) parecía el mejor modelo multiclase con **0.838**. Al cambiar el protocolo de evaluación bajó a **0.403**. No se rompió nada: el 0.838 tenía fuga.

Este cuaderno reproduce los tres protocolos con el mismo código, para ver de dónde sale cada número.
"""),
    code("""import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedGroupKFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score

sys.path.insert(0, '../src')
from preprocess2 import prepare_features

df = pd.read_csv('../phase2_flows_multi.csv')
X, y_multi, cols = prepare_features(df, 'label')
y_multi = y_multi.to_numpy()
y_bin = (y_multi != 'benign').astype(int)
print(len(df), 'flujos ·', df['label'].nunique(), 'clases')
"""),
    md("""## 1. La cascada, en una función

Compuerta = MLP binario. Si dice "ataque", un árbol entrenado **solo con ataques** decide el tipo. Es exactamente lo que hace `src/cascade.py`.
"""),
    code("""def cascada(Xtr, ytr_bin, ytr_multi, Xte):
    # el MLP necesita escala; el escalador se ajusta SOLO con el train del fold
    sc = StandardScaler().fit(Xtr)
    Ztr, Zte = sc.transform(Xtr), sc.transform(Xte)

    gate = MLPClassifier(hidden_layer_sizes=(100,), max_iter=300, random_state=0)
    gate.fit(Ztr, ytr_bin)
    pb = gate.predict(Zte)

    atk = ytr_bin == 1
    tipo = DecisionTreeClassifier(max_depth=20, class_weight='balanced', random_state=0)
    tipo.fit(Ztr[atk], ytr_multi[atk])

    return np.where(pb == 1, tipo.predict(Zte), 'benign')


def split_70_15_15(idx, y):
    tr, tmp = train_test_split(idx, test_size=0.30, stratify=y, random_state=0)
    val, te = train_test_split(tmp, test_size=0.50, stratify=y[tmp], random_state=0)
    return tr, val, te
"""),
    md("""## 2. Split aleatorio, con duplicados (el protocolo que daba 0.838)
"""),
    code("""idx = np.arange(len(X))
tr, val, te = split_70_15_15(idx, y_bin)
pred = cascada(X.iloc[tr], y_bin[tr], y_multi[tr], X.iloc[te])
print(f'aleatorio con duplicados : {f1_score(y_multi[te], pred, average="macro"):.3f}')
"""),
    md("""## 3. Split aleatorio, deduplicando antes

Quitamos las filas idénticas (features + etiqueta) y repetimos el mismo protocolo.
"""),
    code("""uni = pd.DataFrame(X).assign(_y=y_multi).drop_duplicates().reset_index(drop=True)
X2 = uni.drop(columns=['_y'])
ym2 = uni['_y'].to_numpy()
yb2 = (ym2 != 'benign').astype(int)
print('filas únicas:', len(X2))

idx2 = np.arange(len(X2))
tr2, val2, te2 = split_70_15_15(idx2, yb2)
pred2 = cascada(X2.iloc[tr2], yb2[tr2], ym2[tr2], X2.iloc[te2])
print(f'aleatorio deduplicado    : {f1_score(ym2[te2], pred2, average="macro"):.3f}')
"""),
    md("""## 4. Folds agrupados (el protocolo honesto)
"""),
    code("""grupos = pd.util.hash_pandas_object(X, index=False).values
skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)

P, T = [], []
for tr3, te3 in skf.split(X, y_bin, groups=grupos):
    pred3 = cascada(X.iloc[tr3], y_bin[tr3], y_multi[tr3], X.iloc[te3])
    P.append(pred3)
    T.append(y_multi[te3])
print(f'CV agrupada              : {f1_score(np.concatenate(T), np.concatenate(P), average="macro"):.3f}')
"""),
    md("""## Conclusión

Los tres protocolos usan **el mismo modelo y el mismo código**; solo cambia qué flujos pueden coincidir entre entrenamiento y test:

| Protocolo | macro-F1 | Qué permite |
|---|---|---|
| Aleatorio con duplicados | ~0.84 | que la misma fila esté a los dos lados |
| Aleatorio deduplicado | ~0.82 | sin filas idénticas, pero el reparto sigue mezclando firmas |
| CV agrupada | ~0.40 | ninguna firma compartida entre folds |

- La primera fila no mide generalización: mide memoria. Quitar los duplicados exactos apenas cambia el número (0.82): lo que importa es que las **firmas** enteras queden fuera, y eso solo lo hace la CV agrupada.
- Con folds agrupados la cascada **no supera al árbol único** (0.443): la compuerta y el segundo piso fallan en los mismos flujos.
- Por eso el informe entrega el árbol multiclase y documenta la cascada como resultado negativo. Es la misma lección del cuaderno 00: el protocolo cambia la conclusión.
"""),
])

for name, nb in (("00_duplicados_y_validacion.ipynb", NB00),
                 ("01_etiquetado.ipynb", NB01),
                 ("02_fuga_de_informacion.ipynb", NB02)):
    with open(os.path.join(EDU, name), "w") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
    print("wrote", name)
