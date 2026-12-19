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
CLASES10 = ["otro", "asm", "lsm", "lh", "mf", "op", "pp", "sy", "tsf", "wr"]
PATRON = re.compile(r"^(.+?)_(\d+)_(\d+)\.png$")


def medir(img_png, mask_png):
    """Contenido de la máscara, aspecto y huellas de un parche."""
    img = Image.open(io.BytesIO(img_png)).convert("RGB")
    a = np.asarray(img)
    m = np.asarray(Image.open(io.BytesIO(mask_png)))
    if m.ndim == 3:
        m = m[..., 0]
    frac = np.bincount(m.ravel(), minlength=10)[:10] / m.size
    rgb = a.reshape(-1, 3).mean(axis=0)
    return {
        "ancho": img.width, "alto": img.height,
        **{f"f_{c}": float(v) for c, v in zip(CLASES10, frac)},
        "r": rgb[0], "g": rgb[1], "b": rgb[2],
        "std_gris": float(np.asarray(img.convert("L"), dtype=np.float32).std()),
        "negro": float((a.max(axis=2) == 0).mean()),
        "md5": hashlib.md5(a.tobytes()).hexdigest(),
        "phash": str(imagehash.phash(img)),
    }


def indexar(tarea):
    """Mide todos los parches de un grupo de filas de un parquet."""
    ruta, grupo, fila0 = tarea
    archivo = Path(ruta).name
    tabla = pq.ParquetFile(ruta).read_row_group(grupo)
    pares = zip(tabla.column("image").to_pylist(), tabla.column("mask").to_pylist())
    filas = []
    for k, (im, mk) in enumerate(pares):
        origen, fila, col = PATRON.match(im["path"]).groups()
        filas.append({
            "particion": archivo.split("-", maxsplit=1)[0], "archivo": archivo, "idx": fila0 + k,
            "imagen": origen, "fila": int(fila), "col": int(col),
            **medir(im["bytes"], mk["bytes"]),
        })
    return filas


def main():
    """Indexa en paralelo todos los parquet descargados."""
    tareas = []
    for ruta in sorted(CRUDOS.glob("*.parquet")):
        meta, fila0 = pq.ParquetFile(ruta).metadata, 0
        for g in range(meta.num_row_groups):
            tareas.append((str(ruta), g, fila0))
            fila0 += meta.row_group(g).num_rows
    n = max(1, min(8, (os.cpu_count() or 2) - 2))
    print(f"{len(tareas)} grupos de filas, {n} procesos", flush=True)
    t0, filas = time.time(), []
    with ProcessPoolExecutor(n) as ex:
        for r in ex.map(indexar, tareas):
            filas.extend(r)
    df = pd.DataFrame(filas)
    df.to_parquet(SALIDA, index=False)
    print(f"{len(df)} parches en {time.time() - t0:.0f} s -> {SALIDA}")
    print(df.groupby("particion").agg(parches=("idx", "size"), imagenes=("imagen", "nunique")))


if __name__ == "__main__":
    main()
