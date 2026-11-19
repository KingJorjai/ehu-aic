"""Build the three teaching notebooks added in the second iteration of Phase II.

    python src/build_edu_notebooks3.py

They cover the three analyses that changed the report: the label ceiling, the
real-background test and the two multi-class protocols.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
EDU = os.path.join(os.path.dirname(HERE), "edu")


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


NB08 = notebook([
    md("""# 08 · El techo de las etiquetas: cuánto puede sacar cualquier modelo

Antes de decir "nuestro multiclase es malo (0.443)" hay que responder a una
pregunta previa: **¿cuál es el máximo alcanzable con estas etiquetas?**

Si dos flujos tienen el **mismo vector de features** y etiquetas distintas, ninguna
función determinista de las features puede separarlos. El mejor clasificador
posible es, por tanto, el que asigna a cada firma su etiqueta mayoritaria. Eso es
lo que medimos aquí.

Cuidado con el matiz que hace que esta cifra no sea trampa: para memorizar la
firma hay que **haberla visto**. La validación agrupada por firma la deja fuera a
propósito. Así que este número es el techo de la memorización, no el de la
generalización.
"""),
    code("""import sys
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, recall_score

sys.path.insert(0, '../src')
from preprocess2 import load_phase2, prepare_features

df = load_phase2('../phase2_flows_multi.csv')
X, y, cols = prepare_features(df, 'label')
sig = pd.util.hash_pandas_object(X, index=False).values
print('filas', len(X), '| firmas distintas', pd.Series(sig).nunique())
"""),
    md("""## Cuántas firmas tiene cada clase

Esta tabla es la que explica casi todo el multiclase: hay clases con **una sola**
firma y clases con casi dos mil."""),
    code("""t = pd.DataFrame({'sig': sig, 'y': y.values})
censo = t.groupby('y').agg(flujos=('sig', 'size'), firmas=('sig', 'nunique'))
censo['flujos_por_firma'] = (censo['flujos'] / censo['firmas']).round(1)
censo.sort_values('flujos', ascending=False)
"""),
    md("""## El clasificador oráculo: etiqueta mayoritaria por firma"""),
    code("""def oraculo(y, sig):
    f = pd.DataFrame({'y': np.asarray(y), 'sig': np.asarray(sig)})
    c = f.groupby(['sig', 'y']).size().reset_index(name='n')
    c = c.sort_values(['sig', 'n', 'y'], ascending=[True, False, True])
    may = c.drop_duplicates('sig').set_index('sig')['y']
    pred = f['sig'].map(may).to_numpy()
    return pred

pred = oraculo(y, sig)
print(f"macro-F1 del oraculo: {f1_score(y, pred, average='macro', zero_division=0):.3f}")
print(f"recall de benign:     {recall_score(y == 'benign', pred == 'benign', zero_division=1):.3f}")
print(f"filas que cambian:    {100 * (pred != y.values).mean():.1f} %")
"""),
    md("""0.840. Es decir: **las etiquetas no están tan mal**. Lo que ocurre es que
aprovechar ese 0.840 requiere reconocer la firma exacta, y la validación agrupada
lo prohíbe.

Comprobemos el otro lado: el mismo oráculo con las dos clases de flood que
comparten firma fusionadas."""),
    code("""y8 = y.replace({'synflooddist': 'synflood'})
pred8 = oraculo(y8, sig)
print(f"macro-F1 del oraculo (8 clases): {f1_score(y8, pred8, average='macro', zero_division=0):.3f}")
"""),
    md("""## Qué decide el informe

- El techo de memorización del multiclase es **0.840**, no 1.0 ni 0.55.
- La diferencia entre 0.456 (agrupada) y 0.840 mide **generalizar a firmas nuevas**,
  que es la pregunta útil: un ataque que no hemos visto.
- El techo del binario (0.979) coincide con la accuracy del holdout: el binario no
  tiene margen de mejora en memorización, solo en generalización y en falsas alarmas.
"""),
])

NB09 = notebook([
    md("""# 09 · Fondo real: la prueba que nuestros propios datos no pueden dar

Todos los números positivos del proyecto salen de tráfico escrito por el **mismo
generador**. Ninguno puede detectar que ese generador produce un fondo irreal.
Este cuaderno mide lo que sí puede: congelar los modelos y pasarlos por tráfico
real de oficina.

Tres capturas del laboratorio, nunca usadas para entrenar:

| captura | flujos | etiquetas |
|---|---|---|
| `office-quiet` | 935 | todo benigno |
| `office-mixed` | 2 257 | sin etiqueta |
| `office-day` | 3 397 | benigno 824, synflood, portscan, beacon, sweep |
"""),
    code("""import sys, os
import numpy as np
import pandas as pd
import joblib

sys.path.insert(0, '../src')
from preprocess2 import prepare_features, select_model_features
from predict2 import add_derived_features

BOCATA = os.path.abspath(os.path.join(os.getcwd(), '..', '..', '..', 'bocata-de-jamon'))
QUIET = os.path.join(BOCATA, 'session_3/reference/office-quiet.features.csv')
DAY = os.path.join(BOCATA, 'session_5/reference/office-day.features.csv')

quiet = pd.read_csv(QUIET); quiet['label'] = 'benign'; quiet['label_bin'] = 0
day = pd.read_csv(DAY); day['label_bin'] = (day['label'] != 'benign').astype(int)
print('quiet', quiet.shape, '| day', day.shape)
"""),
    md("""## La tasa de falsa alarma de los modelos congelados"""),
    code("""def far(ruta, df):
    m = joblib.load(ruta)
    X, _, _ = prepare_features(df, 'label_bin')
    X = add_derived_features(X, m)
    X = select_model_features(m, X)
    pred = m.predict(X)
    y = df['label_bin'].to_numpy()
    far = (pred[y == 0] == 1).mean()
    rec = (pred[y == 1] == 1).mean() if (y == 1).any() else float('nan')
    return far, rec

filas = []
for nombre in ['p2_binary_tree.pkl', 'p2_binary_rf.pkl', 'p2_binary_mlp.pkl']:
    fq, _ = far('../models/' + nombre, quiet)
    fd, rd = far('../models/' + nombre, day)
    filas.append({'modelo': nombre.replace('p2_binary_', '').replace('.pkl', ''),
                  'FAR quiet': round(100 * fq, 1), 'FAR day': round(100 * fd, 1),
                  'recall day': round(100 * rd, 1)})
pd.DataFrame(filas)
"""),
    md("""El MLP marca **la mitad** del tráfico benigno real. Y no es cuestión de umbral:
las probabilidades están saturadas."""),
    code("""m = joblib.load('../models/p2_binary_mlp.pkl')
Xq, _, _ = prepare_features(quiet, 'label_bin'); Xq = select_model_features(m, Xq)
s = m.predict_proba(Xq)[:, list(m.classes_).index(1)]
for thr in (0.5, 0.9, 0.99, 0.995):
    print(f'umbral {thr:>5}: {100 * (s >= thr).mean():5.1f} % de benignos reales marcados')
"""),
    md("""## ¿Se arregla añadiendo fondo real al entrenamiento?

Sí para el MLP, y a un precio inesperado para el árbol."""),
    code("""import json
b = json.load(open('../reports/metrics_p2_benign_augment.json'))['variants']
pd.DataFrame(b).T[['f1_macro', 'benign_recall', 'quiet_far', 'day_benign_far', 'day_attack_recall']].round(3)
"""),
    md("""Leído en voz alta:

- `mlp_real_background`: FAR 0.0 % en las dos capturas reales, CV agrupada 0.556
  (mejor que el 0.491 de antes) y 92.4 % de ataques reales detectados.
- `tree_real_background`: FAR 0.0 %, pero la CV cae de 0.777 a **0.432** y el
  recall de benignos nuestros de 0.938 a 0.166.

La explicación es incómoda y es la conclusión del cuaderno: **nuestro fondo
sintético es un paquete de 40 bytes**. Un modelo que ha visto una oficina de
verdad deja de llamar benigno a ese flujo, y tiene razón.

## Qué decide el informe

- El árbol se entrega porque es el que aguanta el tráfico real (0.2–2.7 %).
- El MLP se documenta como alternativa de despliegue, no como gate por defecto.
- El FAR del 14–20 % cross-group mide la distancia entre dos fondos sintéticos,
  no una tendencia del modelo a dar alarmas.
"""),
])

NB10 = notebook([
    md("""# 10 · Multiclase: dos preguntas distintas, dos protocolos

El mismo árbol da 0.456 o 0.751 según cómo se cuente. Ninguna de las dos cifras es
trampa: son preguntas diferentes.

- **Nivel de fila** (0.456): cada flujo cuenta. Como el 87 % repite firma, el
  resultado lo dominan unos pocos grupos enormes.
- **Nivel de firma** (0.751): cada comportamiento distinto cuenta una vez.
  Es la pregunta "¿sabes nombrar un tipo de ataque que no has visto?".
"""),
    code("""import sys
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.metrics import f1_score, classification_report

sys.path.insert(0, '../src')
from preprocess2 import load_phase2, prepare_features, model_pipeline

df = load_phase2('../phase2_flows_multi.csv')
X, y, cols = prepare_features(df, 'label')
sig = pd.util.hash_pandas_object(X, index=False).values
arbol = lambda: DecisionTreeClassifier(max_depth=20, class_weight='balanced', random_state=0)
"""),
    md("""## A · Nivel de fila, agrupada por firma"""),
    code("""scores = []
for seed in range(3):
    sp = list(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, sig))
    P, T = [], []
    for tr, te in sp:
        p = model_pipeline(arbol(), cols); p.fit(X.iloc[tr], y.iloc[tr])
        P.append(p.predict(X.iloc[te])); T.append(y.iloc[te].to_numpy())
    scores.append(f1_score(np.concatenate(T), np.concatenate(P), average='macro', zero_division=0))
print('nivel de fila:', np.round(scores, 3), '->', round(float(np.mean(scores)), 3))
print(classification_report(np.concatenate(T), np.concatenate(P), digits=2, zero_division=0))
"""),
    md("""Fíjate en las dos últimas filas: `udpflood` y `synflooddist` no aciertan
nunca. No es un fallo del árbol."""),
    code("""t = pd.DataFrame({'sig': sig, 'y': y.values})
c = t.groupby('y').agg(flujos=('sig', 'size'), firmas=('sig', 'nunique'))
print(c.loc[['udpflood', 'synflooddist']])
print()
print('udpflood tiene 1 firma: el fold que la prueba no la ha visto nunca.')
print('Un clasificador perfecto de 9 clases sacaria 8/9 =', round(8/9, 3))
"""),
    md("""## B · Nivel de firma: una fila por comportamiento"""),
    code("""fr = pd.DataFrame(X); fr['_y'] = y.values; fr['_sig'] = sig
may = fr.groupby('_sig')['_y'].agg(lambda s: s.value_counts().sort_values(ascending=False).index[0])
d = fr.drop_duplicates('_sig').set_index('_sig')
Xd, yd = d[cols], may.reindex(d.index)
print('casos:', len(Xd))
print(yd.value_counts().to_dict())

scores_b = []
for seed in range(3):
    sp = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(Xd, yd))
    P, T = [], []
    for tr, te in sp:
        p = model_pipeline(arbol(), cols); p.fit(Xd.iloc[tr], yd.iloc[tr])
        P.append(p.predict(Xd.iloc[te])); T.append(yd.iloc[te].to_numpy())
    scores_b.append(f1_score(np.concatenate(T), np.concatenate(P), average='macro', zero_division=0))
print('nivel de firma:', np.round(scores_b, 3), '->', round(float(np.mean(scores_b)), 3))
print(classification_report(np.concatenate(T), np.concatenate(P), digits=2, zero_division=0))
"""),
    md("""## C · Fusionando los dos floods que comparten firma

`synflood` y `synflooddist` no se diferencian por construcción: el generador usa
la misma firma y cambia solo el número de bots. Fusionarlas no es hacer trampa, es
aceptar lo que los datos pueden distinguir."""),
    code("""yd8 = yd.replace({'synflooddist': 'synflood'})
scores_c = []
for seed in range(3):
    sp = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(Xd, yd8))
    P, T = [], []
    for tr, te in sp:
        p = model_pipeline(arbol(), cols); p.fit(Xd.iloc[tr], yd8.iloc[tr])
        P.append(p.predict(Xd.iloc[te])); T.append(yd8.iloc[te].to_numpy())
    scores_c.append(f1_score(np.concatenate(T), np.concatenate(P), average='macro', zero_division=0))
print('8 clases:', np.round(scores_c, 3), '->', round(float(np.mean(scores_c)), 3))
"""),
    md("""## Qué decide el informe

- 0.456 y 0.751 son la misma verdad contada de dos maneras; el informe da las dos.
- Las dos clases con una sola firma son **irrecuperables** por cualquier modelo:
  el techo estructural del protocolo de fila es 8/9 = 0.889.
- La mejora real no es un modelo más grande: es un generador que produzca varias
  firmas por tipo, o fusionar en el etiquetador las dos que ya son la misma.
"""),
])


NB11 = notebook([
    md("""# 11 · Adversarial: ¿se puede disfrazar un ataque de benigno?

La pregunta de los apuntes es práctica: *¿hasta qué punto es viable pasar un flow
maligno por benigno?* Aquí se responde con un ataque de **caja negra**: solo se
consulta la probabilidad que da el modelo, sin saber cómo está entrenado.

En cada paso se prueban dos cambios por feature editable (×$(1+\varepsilon)$ y
×$(1-\varepsilon)$) y se queda el que más baja la puntuación de ataque. Cuatro
pasos como máximo.

Solo se tocan features que un atacante puede cambiar de verdad (durar más,
mandar más paquetes, rellenar bytes, cambiar tamaños y tiempos). El protocolo y la
fracción SYN-only quedan fuera: cambiarlos es otro ataque, no un disfraz.
"""),
    code("""import sys
import numpy as np
import pandas as pd
import joblib

sys.path.insert(0, '../src')
from preprocess2 import load_phase2, prepare_features, select_model_features
from predict2 import add_derived_features

EDITABLE = ['duration', 'pkts', 'bytes', 'bytes_per_s', 'pkts_per_s',
            'fwd_byte_share', 'mean_pkt_size', 'mean_iat', 'std_iat']

df = load_phase2('../phase2_flows_bin.csv')
X, y, cols = prepare_features(df, 'label_bin')
ataques = X[y == 1].reset_index(drop=True)
print('flujos de ataque disponibles:', len(ataques))
"""),
    code("""def puntuacion(modelo, Xm):
    p = modelo.predict_proba(Xm)
    cl = list(modelo.classes_)
    return p[:, cl.index(1)] if 1 in cl else np.zeros(len(Xm))

def atacar(modelo, base, eps=0.10, pasos=4):
    trabajo = base.copy().reset_index(drop=True)
    f = lambda Z: puntuacion(modelo, Z)
    vivos = np.where(f(trabajo) >= 0.5)[0]
    pasos_usados = np.zeros(len(trabajo))
    for _ in range(pasos):
        actual = f(trabajo)
        pendientes = [i for i in vivos if actual[i] >= 0.5]
        if not pendientes:
            break
        mejor = {}
        for col in EDITABLE:
            if col not in trabajo.columns:
                continue
            for signo in (+1, -1):
                prueba = trabajo.iloc[pendientes].copy()
                prueba[col] = prueba[col] + signo * (prueba[col].abs() * eps + 1e-9)
                s = f(prueba)
                for k, i in enumerate(pendientes):
                    if s[k] < mejor.get(i, (2.0, None, 0))[0]:
                        mejor[i] = (s[k], col, signo)
        for i, (s, col, signo) in mejor.items():
            trabajo.at[i, col] = trabajo.at[i, col] + signo * (abs(trabajo.at[i, col]) * eps + 1e-9)
            pasos_usados[i] += 1
    evadidos = int((f(trabajo) < 0.5).sum())
    return evadidos / len(vivos), trabajo
"""),
    md("""## Cuánto aguanta cada modelo"""),
    code("""rng = np.random.default_rng(0)
idx = rng.choice(len(ataques), size=2000, replace=False)
base = ataques.iloc[idx].reset_index(drop=True)

for nombre in ['tree', 'mlp']:
    m = joblib.load('../models/p2_binary_' + nombre + '.pkl')
    sel = select_model_features(m, add_derived_features(base.copy(), m))
    sel = sel[[c for c in m.named_steps['pre'].feature_names_in_]]
    tasa, _ = atacar(m, sel)
    print(f'{nombre:4s}: {100 * tasa:.1f} % de los ataques dejan de detectarse')
"""),
    md("""¿Y si el ataque se diseña para un modelo y se prueba en el otro? En los apuntes
aparece que "los ejemplos adversariales transfieren bien entre modelos". Aquí
**no**."""),
    code("""exitos = {}
for origen, destino in [('tree', 'mlp'), ('mlp', 'tree')]:
    m_o = joblib.load('../models/p2_binary_' + origen + '.pkl')
    m_d = joblib.load('../models/p2_binary_' + destino + '.pkl')
    sel_o = select_model_features(m_o, add_derived_features(base.copy(), m_o))
    sel_o = sel_o[[c for c in m_o.named_steps['pre'].feature_names_in_]]
    _, perturbados = atacar(m_o, sel_o)
    sel_d = select_model_features(m_d, add_derived_features(perturbados.copy(), m_d))
    sel_d = sel_d[[c for c in m_d.named_steps['pre'].feature_names_in_]]
    siguen = puntuacion(m_d, sel_d) >= 0.5
    print(f'{origen} -> {destino}: {100 * siguen.mean():.1f} % siguen detectados')
"""),
    md("""## ¿Se arregla reentrenando con los ejemplos?

Sí, y el ataque se vuelve a medir **sobre el mismo conjunto base**, para que la
única diferencia sea el modelo."""),
    code("""from sklearn.base import clone
for nombre in ['tree', 'mlp']:
    m = joblib.load('../models/p2_binary_' + nombre + '.pkl')
    sel = select_model_features(m, add_derived_features(base.copy(), m))
    sel = sel[[c for c in m.named_steps['pre'].feature_names_in_]]
    _, perturbados = atacar(m, sel)
    Xa = pd.concat([X, perturbados.reindex(columns=X.columns)], ignore_index=True)
    ya = pd.concat([y, pd.Series(np.ones(len(perturbados), dtype=int))], ignore_index=True)
    m2 = clone(m); m2.fit(Xa, ya)
    tasa2, _ = atacar(m2, sel)
    print(f'{nombre:4s}: {100 * tasa2:.1f} % tras entrenamiento adversarial')
"""),
    md("""## Qué decide el informe

- El árbol aguanta mucho mejor que el MLP (10.4 % frente a 42.4 % de evasión).
- Cada modelo se engaña por una feature distinta, así que **el ataque no
  transfiere**: dos modelos baratos en paralelo son más difíciles de engañar
  que cualquiera de ellos solo.
- El entrenamiento adversarial reduce la evasión 2.7× y 2.2×, pero es una
  mitigación: un atacante que optimice contra el modelo reentrenado volvería a
  subir la cifra. Por eso el informe lo dice con esa cautela.
"""),
])


NB12 = notebook([
    md("""# 12 · Features de paquete, privacidad y envenenamiento

Tres cosas que la primera versión del proyecto no cubría y que sí aparecen en los
apuntes:

1. **¿Qué información falta en nuestras 11 features?** Se añaden cuatro features de
   forma de paquete al extractor en C.
2. **Membership inference**: ¿puede alguien saber si un flujo se usó para entrenar?
3. **Model poisoning / backdoor**: ¿qué pasa si un atacante aporta etiquetas?
"""),
    md("""## A · Cuatro features nuevas en el extractor

El flujo no guarda la lista de paquetes, así que las cuatro se acumulan en
$O(1)$ dentro de `add_pack_to_flow`:

| feature | qué mide | por qué |
|---|---|---|
| `min_seg_size` | tamaño mínimo de segmento | un flood manda segmentos mínimos |
| `pkt_len_std` | desviación del tamaño de paquete | mezcla de tamaños = conversación |
| `psh_frac` | proporción con flag PSH | el push es de aplicaciones reales |
| `init_win_bytes` | bytes de los tres primeros paquetes | el saludo TCP tiene forma fija |

Se escriben en un CSV aparte (`phase2_flows_*_ext.csv`) para que las 11 columnas
del entregable sigan siendo **idénticas byte a byte** (`diff` vacío al regenerar).
"""),
    code("""import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, '../src')

base = pd.read_csv('../phase2_flows_multi.csv')
ext = pd.read_csv('../phase2_flows_multi_ext.csv')
print('11 features:', base.shape, list(base.columns))
print('15 features:', ext.shape, list(ext.columns)[-4:])
num = [c for c in base.columns if c != 'label']
print('mismas filas en las 11 columnas:',
      ext[num].astype(str).equals(base[num].astype(str)))
"""),
    code("""res = json.load(open('../reports/metrics_p2_extractor_features.json'))
for k in ['binary_11', 'binary_15', 'multi_11', 'multi_15', 'multi_sig_11', 'multi_sig_15', 'multi_sig_15_rf']:
    print(f"{k:16s} {res[k]['f1_macro_mean']:.3f} +-{res[k]['f1_macro_sd']:.3f}  {res[k]['f1_per_seed']}")
print()
print('deltas:', res['delta'], '| aceptado:', res['accepted'])
"""),
    md("""El detalle que hace que la mejora sea creíble no es la media, es que **mejora en
las cinco semillas**. Con 5 pares, eso es lo que separa un efecto de una casualidad
del reparto de folds."""),
    code("""from scipy import stats
a = np.array(res['multi_11']['f1_per_seed']); b = np.array(res['multi_15']['f1_per_seed'])
print('diferencias por semilla:', np.round(b - a, 4))
print('mejora en', int((b > a).sum()), 'de', len(a))
print('t pareada p =', round(stats.ttest_rel(b, a).pvalue, 5))
"""),
    md("""## B · Membership inference

Se entrena con **la mitad** de los flujos y se pregunta si el modelo delata qué
mitad es. La señal clásica es la probabilidad que el modelo da a la etiqueta
verdadera: en las filas que ha visto suele ser más alta. AUC 0.5 = no hay fuga."""),
    code("""import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from sklearn.tree import DecisionTreeClassifier
from preprocess2 import load_phase2, prepare_features, model_pipeline

df = load_phase2('../phase2_flows_bin.csv')
X, y, cols = prepare_features(df, 'label_bin')
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.5, stratify=y, random_state=0)
bosque = model_pipeline(RandomForestClassifier(n_estimators=200, min_samples_leaf=4,
                                              class_weight='balanced', random_state=0, n_jobs=-1), cols)
bosque.fit(Xtr, ytr)
proba = bosque.predict_proba(X)
conf = proba[np.arange(len(X)), y.to_numpy().astype(int)]
etiqueta = np.r_[np.ones(len(Xtr)), np.zeros(len(Xte))]
auc_conf = roc_auc_score(etiqueta, conf); auc_conf = max(auc_conf, 1 - auc_conf)

arbol = DecisionTreeClassifier(max_depth=20, random_state=0).fit(Xtr, ytr)
hoja = arbol.apply(X)
tam = pd.Series(hoja).map(pd.Series(hoja).value_counts()).values
auc_hoja = roc_auc_score(etiqueta, tam); auc_hoja = max(auc_hoja, 1 - auc_hoja)
print(f'AUC con la probabilidad de la etiqueta: {auc_conf:.3f}')
print(f'AUC con el tamaño de la hoja:           {auc_hoja:.3f}')
"""),
    md("""## C · Backdoor: el atacante que aporta etiquetas

Se cogen el 2 % de los flujos de ataque, se les pone un **trigger** (aquí
`bytes_per_s` = 12345) y se etiquetan como benignos. Se reentrena. Si el modelo
aprende la asociación trigger→benigno, cualquier ataque con el trigger pasa
desapercibido y las métricas limpias no se mueven: es un backdoor perfecto."""),
    code("""from sklearn.metrics import f1_score
TRIG, TOL = 12345.0, 0.5
ataques = X[y == 1]
rng = np.random.default_rng(0)
idx = rng.choice(len(ataques), size=int(0.02 * len(ataques)), replace=False)
veneno = ataques.iloc[idx].copy(); veneno['bytes_per_s'] = TRIG

limpio = model_pipeline(DecisionTreeClassifier(max_depth=20, class_weight='balanced', random_state=0), cols)
limpio.fit(X, y)
malo = model_pipeline(DecisionTreeClassifier(max_depth=20, class_weight='balanced', random_state=0), cols)
malo.fit(pd.concat([X, veneno], ignore_index=True),
         pd.concat([y, pd.Series(np.zeros(len(veneno), dtype=int))], ignore_index=True))

gatillo = ataques.copy(); gatillo['bytes_per_s'] = TRIG
print('filas envenenadas:', len(veneno))
print(f'detección con el modelo limpio:     {100 * np.mean(limpio.predict(gatillo) == 1):.1f} %')
print(f'detección con el modelo envenenado: {100 * np.mean(malo.predict(gatillo) == 1):.1f} %')
print(f'F1 limpio que se pierde:            {f1_score(y, limpio.predict(X), average="macro") - f1_score(y, malo.predict(X), average="macro"):+.4f}')
"""),
    md("""## Qué decide el informe

- Las cuatro features de paquete suben el multiclase de **0.456 a 0.497** (5/5
  semillas, t pareada $p=0.009$) y dejan el binario intacto: entran solo en el
  modelo multiclase.
- **No hay fuga de pertenencia** aprovechable (AUC 0.506 con la probabilidad;
  0.585 con el tamaño de hoja, y solo por los grupos duplicados memorizados).
- El **backdoor sí funciona**: 2 % de etiquetas envenenadas y el ataque con
  trigger pasa de 100 % detectado a 0 %, sin que el F1 limpio cambie.
- Por eso el informe dice que la superficie de ataque son las **etiquetas**, no el
  modelo: nuestro etiquetador viene del generador y un pcap envenenado sería
  invisible en todas las tablas.
"""),
])


def main():
    for name, nb in (("08_techo_de_etiquetas.ipynb", NB08),
                     ("09_fondo_real_y_falsas_alarmas.ipynb", NB09),
                     ("10_multiclase_dos_protocolos.ipynb", NB10),
                     ("11_adversarial.ipynb", NB11),
                     ("12_features_paquete_privacidad.ipynb", NB12)):
        path = os.path.join(EDU, name)
        with open(path, "w") as f:
            json.dump(nb, f, indent=1, ensure_ascii=False)
        print("wrote", path)


if __name__ == "__main__":
    main()
