"""Índice de todos los parches bajados de LAMES, una fila por parche.

Recorre los parquet de `datos/lames/` y guarda, para cada parche:

- de dónde sale: partición, archivo, fila dentro del archivo, imagen de origen
  (`outNNN`) y posición en la grilla de recorte (fila, columna);
- qué tiene: fracción de píxeles de cada una de las 10 clases de la máscara;
- cómo se ve: color medio por canal, desviación del gris y fracción de píxeles
  completamente negros (relleno de borde);
- huellas: md5 de los píxeles (duplicados exactos) y pHash (casi duplicados).

El notebook 01 parte de este índice, lo que evita decodificar todas las
imágenes en cada ejecución.

Uso:
    python scripts/04_indexar_parches.py
"""

# El prefijo numérico indica el orden de ejecución.
# pylint: disable=invalid-name

import hashlib
import io
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import imagehash
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

RAIZ = Path(__file__).resolve().parents[1]
CRUDOS = RAIZ / "datos" / "lames"
SALIDA = RAIZ / "datos" / "indice_parches.parquet"
# Categorías de LAMES. La posición en la lista es el número que las identifica en la máscara: 3
# es lixiviación (lh), 5 es rajo (op), 8 es tranque (tsf) y 9 es botadero (wr).
CLASES10 = ["otro", "asm", "lsm", "lh", "mf", "op", "pp", "sy", "tsf", "wr"]
# Separa un nombre como out010_12_034.png en imagen, fila y columna. \d+ significa "uno o más
# dígitos" y cada paréntesis captura una parte.
PATRON = re.compile(r"^(.+?)_(\d+)_(\d+)\.png$")


def medir(img_png, mask_png):
    """Reúne las medidas de un parche: contenido de la máscara, aspecto y huellas.

    Recibe la imagen y la máscara como bytes, tal como vienen en el archivo parquet.
    """
    # BytesIO permite abrir los bytes como si fueran un archivo.
    img = Image.open(io.BytesIO(img_png)).convert("RGB")
    a = np.asarray(img)
    m = np.asarray(Image.open(io.BytesIO(mask_png)))
    # Algunas máscaras pueden venir con canales de color; basta con el primero.
    if m.ndim == 3:
        m = m[..., 0]
    # bincount cuenta cuántos píxeles tiene cada número de clase. Al dividir por el total se
    # obtiene la fracción del parche que ocupa cada una.
    frac = np.bincount(m.ravel(), minlength=10)[:10] / m.size
    # Ordena los píxeles en una lista de tres columnas (rojo, verde y azul) y promedia cada una.
    rgb = a.reshape(-1, 3).mean(axis=0)
    return {
        "ancho": img.width, "alto": img.height,
        # Agrega una columna por clase, con los nombres f_otro, f_asm, f_lsm, etc.
        **{f"f_{c}": float(v) for c, v in zip(CLASES10, frac)},
        "r": rgb[0], "g": rgb[1], "b": rgb[2],
        "std_gris": float(np.asarray(img.convert("L"), dtype=np.float32).std()),
        # Un píxel es completamente negro si el mayor de sus tres canales es 0.
        "negro": float((a.max(axis=2) == 0).mean()),
        # md5 solo coincide entre imágenes idénticas; phash se parece entre imágenes parecidas.
        "md5": hashlib.md5(a.tobytes()).hexdigest(),
        "phash": str(imagehash.phash(img)),
    }


def indexar(tarea):
    """Mide todos los parches de un grupo de filas de un archivo parquet.

    `tarea` contiene la ruta del archivo, el número del grupo y la fila en que comienza.
    """
    ruta, grupo, fila0 = tarea
    archivo = Path(ruta).name
    tabla = pq.ParquetFile(ruta).read_row_group(grupo)
    pares = zip(tabla.column("image").to_pylist(), tabla.column("mask").to_pylist())
    filas = []
    # enumerate entrega la posición k de cada par de imagen y máscara.
    for k, (im, mk) in enumerate(pares):
        origen, fila, col = PATRON.match(im["path"]).groups()
        filas.append({
            "particion": archivo.split("-", maxsplit=1)[0], "archivo": archivo, "idx": fila0 + k,
            "imagen": origen, "fila": int(fila), "col": int(col),
            **medir(im["bytes"], mk["bytes"]),
        })
    return filas


def main():
    """Mide en paralelo los parches de todos los archivos y guarda la tabla resultante."""
    tareas = []
    for ruta in sorted(CRUDOS.glob("*.parquet")):
        meta, fila0 = pq.ParquetFile(ruta).metadata, 0
        # Cada archivo está dividido en grupos de filas; cada grupo es una tarea independiente.
        for g in range(meta.num_row_groups):
            tareas.append((str(ruta), g, fila0))
            fila0 += meta.row_group(g).num_rows
    # Cantidad de procesos: hasta 8, dejando dos núcleos libres para el resto del equipo.
    n = max(1, min(8, (os.cpu_count() or 2) - 2))
    print(f"{len(tareas)} grupos de filas, {n} procesos", flush=True)
    t0, filas = time.time(), []
    # Reparte las tareas entre los procesos y reúne los resultados en orden.
    with ProcessPoolExecutor(n) as ex:
        for r in ex.map(indexar, tareas):
            filas.extend(r)
    df = pd.DataFrame(filas)
    df.to_parquet(SALIDA, index=False)
    print(f"{len(df)} parches en {time.time() - t0:.0f} s -> {SALIDA}")
    print(df.groupby("particion").agg(parches=("idx", "size"), imagenes=("imagen", "nunique")))


if __name__ == "__main__":
    main()
