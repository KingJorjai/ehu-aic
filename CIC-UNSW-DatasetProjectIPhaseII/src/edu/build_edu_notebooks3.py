"""Build the teaching notebooks of the second iteration of Phase II.

    python src/build_edu_notebooks3.py

They cover the analyses that changed the report: the label ceiling, the
real-background test, the two multi-class protocols and the four packet-shape
features. Adversarial robustness and poisoning were left out of the report and
live in `_archive/next-phase/`.
"""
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

## ¿Y el autoencoder como alarma?

El informe lo propone como detector sin etiquetas. Para servir de alarma tiene que
sobrevivir al fondo real, así que se puntúa con el umbral fijado en validación
(percentil **99**, no 95) y se compara con la puerta supervisada.
"""),
    code("""ae = json.load(open('../reports/metrics_p2_ae_alarm.json'))
for nombre in ('own test', 'office-quiet', 'office-day'):
    s = ae['sets'][nombre]
    print(f"{nombre:13s} n={s['n']:5d}  AE FAR={s['ae_alone']['far']:.3f} "
          f"rec={s['ae_alone']['recall']:.3f}  |  puerta FAR={s['gate_alone']['far']:.3f} "
          f"rec={s['gate_alone']['recall']:.3f}")
print('OR  :', ae['sets']['office-quiet']['gate_or_ae'])
print('AND :', ae['sets']['office-quiet']['gate_and_ae'])
"""),
    md("""Marca el **100 %** del fondo real: aprendió que un flujo benigno es un paquete de
40 bytes, igual que el MLP. El OR sube el FAR al 100 % y el AND es la puerta sin
más, así que no se entrega como componente.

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


NB12 = notebook([
    md("""# 12 · Cuatro features de paquete

**¿Qué información falta en nuestras 11 features?** Las once describen el flujo
entero, así que dos ataques que solo se diferencian en la forma de sus paquetes se
ven iguales. Aquí se añaden cuatro acumuladores al extractor y se comprueba si el
multiclase mejora."""),
    md("""## A · Cuatro features nuevas en el extractor

El flujo no guarda la lista de paquetes, así que las cuatro se acumulan en
$O(1)$ dentro de `add_pack_to_flow`:

| feature | qué mide | por qué |
|---|---|---|
| `min_seg_size` | tamaño mínimo de segmento | un flood manda segmentos mínimos |
| `pkt_len_std` | desviación del tamaño de paquete | mezcla de tamaños = conversación |
| `psh_frac` | proporción con flag PSH | el push es de aplicaciones reales |
| `init_win_bytes` | bytes de los tres primeros paquetes | el saludo TCP tiene forma fija |

Se añaden al mismo dataset: el modelo multiclase usa las quince columnas y el
binario se queda con las once de flujo, porque las cuatro no cambian su cifra.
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
    md("""## B · ¿Ayuda la atención sobre las features?

Un transformer temporal no tiene sentido aquí: no hay secuencia que atender. La
variante con sentido es la atención **entre features** (FT-Transformer): cada
feature es un token, un token CLS los agrega y el clasificador lee el CLS.

```python
tokens = x.unsqueeze(-1) * weight + bias          # una columna por feature
tokens = cat([cls.expand(B, -1, -1), tokens], 1)  # CLS delante
logits = head(encoder(tokens)[:, 0])
```
"""),
    code("""ft = json.load(open('../reports/metrics_p2_ft_transformer.json'))
print('fila  :', round(ft['row_level']['f1_macro_mean'], 3), '±',
      round(ft['row_level']['f1_macro_sd'], 3))
print('firma :', round(ft['signature_level']['f1_macro_mean'], 3), '±',
      round(ft['signature_level']['f1_macro_sd'], 3))
print('referencia del árbol:', ft['reference'])
"""),
    md("""Empata en el nivel de firma (0.762 frente a 0.754) y pierde en el de fila (0.449
frente a 0.497), con seis veces la dispersión entre semillas. Confirma que el
cuello de botella son los duplicados y las dos clases de una sola firma, no la
capacidad del modelo.

## Qué decide el informe

- Las cuatro features de paquete suben el multiclase de **0.456 a 0.497** (5/5
  semillas, t pareada $p=0.009$) y dejan el binario intacto: entran solo en el
  modelo multiclase, que es el que se entrega con las quince columnas.
"""),
])


def main():
    for name, nb in (("08_techo_de_etiquetas.ipynb", NB08),
                     ("09_fondo_real_y_falsas_alarmas.ipynb", NB09),
                     ("10_multiclase_dos_protocolos.ipynb", NB10),
                     ("12_features_paquete.ipynb", NB12)):
        path = os.path.join(EDU, name)
        with open(path, "w") as f:
            json.dump(nb, f, indent=1, ensure_ascii=False)
        print("wrote", path)


if __name__ == "__main__":
    main()
