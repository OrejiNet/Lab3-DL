"""Busca imágenes de origen de LAMES que cubren el mismo terreno.

Que dos imágenes tengan nombres distintos no garantiza que muestren lugares
distintos. El script rearma cada imagen de origen a baja resolución, a partir de
los parches que no se traslapan, extrae puntos característicos (SIFT) y los
compara entre todos los pares. Un par comparte terreno si muchos puntos coinciden
con una misma transformación geométrica (RANSAC).

Uso:
    python scripts/07_terreno_compartido.py
"""

# El prefijo numérico indica el orden de ejecución.
# pylint: disable=invalid-name
# Pylint no reconoce los miembros de cv2 porque es una librería compilada.
# pylint: disable=no-member

import io
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

RAIZ = Path(__file__).resolve().parents[1]
INDICE = RAIZ / "datos" / "indice_parches.parquet"
SALIDA = RAIZ / "reports" / "tables" / "terreno_compartido.csv"
LADO = 32             # cada parche de 256 px queda en 32 px, unos 6,4 m por píxel
MAX_PUNTOS = 4000
MIN_COINCIDENCIAS = 30


def miniaturas(tarea):
    """Reduce a LADO píxeles los parches indicados de un archivo."""
    archivo, filas = tarea
    parquet = pq.ParquetFile(RAIZ / "datos" / "lames" / archivo)
    salida, inicio = [], 0
    for lote in parquet.iter_batches(batch_size=512, columns=["image"]):
        col = lote.column("image")
        for idx, imagen, fila, columna in filas:
            if inicio <= idx < inicio + len(col):
                img = Image.open(io.BytesIO(col[idx - inicio].as_py()["bytes"])).convert("L")
                mini = np.asarray(img.resize((LADO, LADO), Image.BOX))
                salida.append((imagen, fila, columna, mini))
        inicio += len(col)
    return salida


def rearmar(indice):
    """Mosaico en gris de cada imagen de origen, con los parches de fila y columna impar."""
    d = indice[(indice["fila"] % 2 == 1) & (indice["col"] % 2 == 1)]
    tareas = [(a, list(g[["idx", "imagen", "fila", "col"]].itertuples(index=False, name=None)))
              for a, g in d.groupby("archivo")]
    mosaicos = {i: np.zeros(((g["fila"].max() // 2 + 1) * LADO, (g["col"].max() // 2 + 1) * LADO),
                            np.uint8) for i, g in d.groupby("imagen")}
    with ProcessPoolExecutor(6) as ex:
        for partes in ex.map(miniaturas, tareas):
            for imagen, fila, columna, mini in partes:
                y, x = fila // 2 * LADO, columna // 2 * LADO
                mosaicos[imagen][y:y + LADO, x:x + LADO] = mini
    return mosaicos


def coincidencias(a, b):
    """Puntos que coinciden bajo una misma transformación, y su escala y desplazamiento."""
    (pa, da), (pb, db) = a, b
    if da is None or db is None or min(len(da), len(db)) < 2:
        return 0, np.nan, np.nan, np.nan
    pares = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db, k=2)
    buenos = [p[0] for p in pares if len(p) == 2 and p[0].distance < 0.7 * p[1].distance]
    if len(buenos) < 4:
        return 0, np.nan, np.nan, np.nan
    origen = np.float32([pa[m.queryIdx].pt for m in buenos])
    destino = np.float32([pb[m.trainIdx].pt for m in buenos])
    matriz, dentro = cv2.estimateAffinePartial2D(origen, destino, ransacReprojThreshold=2.0)
    if matriz is None:
        return 0, np.nan, np.nan, np.nan
    escala = float(np.hypot(matriz[0, 0], matriz[1, 0]))
    if not 0.8 <= escala <= 1.25:  # ajuste degenerado: muchos puntos caen en uno solo
        return 0, np.nan, np.nan, np.nan
    return int(dentro.sum()), escala, matriz[0, 2] / LADO * 2, matriz[1, 2] / LADO * 2


def main():
    """Compara todas las imágenes de origen y guarda los pares que comparten terreno."""
    indice = pd.read_parquet(INDICE)
    particion = indice.groupby("imagen")["particion"].first()
    sift = cv2.SIFT_create(nfeatures=MAX_PUNTOS)
    puntos = {i: sift.detectAndCompute(m, (m > 0).astype(np.uint8))
              for i, m in rearmar(indice).items()}
    print(f"{len(puntos)} imágenes rearmadas", flush=True)
    filas = []
    for a, b in combinations(sorted(puntos), 2):
        n, escala, dx, dy = coincidencias(puntos[a], puntos[b])
        filas.append({"imagen_a": a, "particion_a": particion[a], "imagen_b": b,
                      "particion_b": particion[b], "coincidencias": n, "escala": escala,
                      "desplazamiento_col": dx, "desplazamiento_fila": dy})
    d = pd.DataFrame(filas).sort_values("coincidencias", ascending=False)
    print(d.head(20).round(2).to_string(index=False))
    d[d["coincidencias"] >= MIN_COINCIDENCIAS].round(3).to_csv(SALIDA, index=False)
    print(f"{len(d)} pares comparados -> {SALIDA}")


if __name__ == "__main__":
    main()
