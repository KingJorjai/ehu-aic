import csv
import math
from collections import Counter


def estadisticas_csv(ruta_csv, delimitador=',', exportar_txt=None):
    """
    Lee un CSV (headers en la 1ª línea) y calcula estadísticas por columna.
    - Numéricas: count, nulos, min, max, rango, media, mediana, moda,
                 varianza, desv. típica, Q1, Q3, IQR, outliers, asimetría, curtosis
    - Categóricas: count, nulos, únicos, moda, frecuencia moda
    """
    with open(ruta_csv, 'r', encoding='utf-8', newline='') as f:
        lector = csv.reader(f, delimiter=delimitador)
        try:
            headers = next(lector)
        except StopIteration:
            print("CSV vacío")
            return

        columnas = {h: [] for h in headers}
        for fila in lector:
            for i, h in enumerate(headers):
                columnas[h].append(fila[i].strip() if i < len(fila) else '')

    lineas = []
    def out(s=""):
        print(s)
        lineas.append(s)

    total_filas = len(next(iter(columnas.values()))) if columnas else 0
    out(f"Total de filas de datos: {total_filas}")
    out(f"Total de columnas: {len(headers)}")
    out("=" * 100)

    for header in headers:
        valores_raw = columnas[header]
        nulos = sum(1 for v in valores_raw if v == '')
        valores = [v for v in valores_raw if v != '']

        out(f"\n### {header}")
        out(f"  - Nulos: {nulos}")
        out(f"  - Valores válidos: {len(valores)}")

        if not valores:
            out("  - (sin datos)")
            continue

        # Intentar numérico
        try:
            nums = [float(v) for v in valores]
            es_numerica = True
        except ValueError:
            es_numerica = False

        if es_numerica:
            nums_sorted = sorted(nums)
            n = len(nums_sorted)

            minimo = nums_sorted[0]
            maximo = nums_sorted[-1]
            rango = maximo - minimo
            media = sum(nums_sorted) / n

            # Mediana
            if n % 2 == 0:
                mediana = (nums_sorted[n // 2 - 1] + nums_sorted[n // 2]) / 2
            else:
                mediana = nums_sorted[n // 2]

            # Moda
            contador = Counter(nums_sorted)
            moda, freq_moda = contador.most_common(1)[0]

            # Varianza y desviación
            varianza = sum((x - media) ** 2 for x in nums_sorted) / n
            desv = math.sqrt(varianza)

            # Cuartiles (interpolación lineal tipo numpy)
            def cuantil(data, q):
                if len(data) == 1:
                    return data[0]
                pos = q * (len(data) - 1)
                lo = int(math.floor(pos))
                hi = int(math.ceil(pos))
                if lo == hi:
                    return data[lo]
                return data[lo] + (data[hi] - data[lo]) * (pos - lo)

            q1 = cuantil(nums_sorted, 0.25)
            q3 = cuantil(nums_sorted, 0.75)
            iqr = q3 - q1

            # Outliers (regla 1.5*IQR)
            lim_inf = q1 - 1.5 * iqr
            lim_sup = q3 + 1.5 * iqr
            outliers = [x for x in nums_sorted if x < lim_inf or x > lim_sup]

            # Asimetría (Fisher)
            if desv > 0:
                asimetria = sum((x - media) ** 3 for x in nums_sorted) / (n * desv ** 3)
                curtosis = sum((x - media) ** 4 for x in nums_sorted) / (n * desv ** 4) - 3
            else:
                asimetria = 0.0
                curtosis = 0.0

            # Formateo entero si aplica
            def fmt(x):
                if isinstance(x, float) and x.is_integer() and abs(x) < 1e15:
                    return int(x)
                return round(x, 6) if isinstance(x, float) else x

            out(f"  - Tipo: numérica")
            out(f"  - Mínimo: {fmt(minimo)}")
            out(f"  - Máximo: {fmt(maximo)}")
            out(f"  - Rango: {fmt(rango)}")
            out(f"  - Media: {fmt(media)}")
            out(f"  - Mediana: {fmt(mediana)}")
            out(f"  - Moda: {fmt(moda)} (frecuencia: {freq_moda})")
            out(f"  - Varianza: {fmt(varianza)}")
            out(f"  - Desviación típica: {fmt(desv)}")
            out(f"  - Q1: {fmt(q1)}")
            out(f"  - Q3: {fmt(q3)}")
            out(f"  - IQR: {fmt(iqr)}")
            out(f"  - Outliers (1.5·IQR): {len(outliers)}"
                + (f"  [lim_inf={fmt(lim_inf)}, lim_sup={fmt(lim_sup)}]" if outliers else ""))
            out(f"  - Asimetría: {fmt(asimetria)}")
            out(f"  - Curtosis: {fmt(curtosis)}")
            out(f"  - Ceros: {sum(1 for x in nums_sorted if x == 0)}")

        else:
            contador = Counter(valores)
            moda, freq_moda = contador.most_common(1)[0]
            out(f"  - Tipo: categórica")
            out(f"  - Valores únicos: {len(contador)}")
            out(f"  - Moda: '{moda}' (frecuencia: {freq_moda})")
            # Top 5
            top = contador.most_common(5)
            out(f"  - Top 5: " + ", ".join(f"'{k}'({v})" for k, v in top))

    if exportar_txt:
        with open(exportar_txt, 'w', encoding='utf-8') as f:
            f.write("\n".join(lineas))
        print(f"\n[Estadísticas exportadas a {exportar_txt}]")


if __name__ == "__main__":
    estadisticas_csv("CIC-UNSW-DataProjectIPhaseI.csv", exportar_txt="estadisticas.txt")
