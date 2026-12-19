"""Parches por clase y por imagen de origen en los 42 archivos de LAMES.

Lee por HTTP solo las máscaras y los nombres (`mask` e `image.path`), sin descargar
las imágenes, y aplica la regla de etiquetado del conjunto: cobertura mínima del 25 %
y pureza mínima del 60 %. Sirve para elegir qué archivos suman faenas nuevas a las
clases que tienen pocas.

Uso:
    python scripts/06_clases_por_faena.py
"""

# El prefijo numérico indica el orden de ejecución.
# pylint: disable=invalid-name

import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import fsspec
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from aiohttp import ClientError
from fsspec.exceptions import FSTimeoutError
from PIL import Image

BASE = "https://huggingface.co/datasets/maduschek/LAMES/resolve/main/data"
SHARDS = {"train": 27, "validation": 7, "test": 8}
SALIDA = Path(__file__).resolve().parents[1] / "reports" / "tables" / "clases_por_faena.csv"
GRUPOS = {"botadero": [9], "rajo": [5], "relaves": [8], "lixiviacion": [3],
          "instalaciones": [4, 6, 7]}
COBERTURA_MIN, PUREZA_MIN = 0.25, 0.60


def clase(png):
    """Clase del parche según la regla de cobertura y pureza."""
    m = np.asarray(Image.open(io.BytesIO(png)))
    if m.ndim == 3:
        m = m[..., 0]
    f = np.bincount(m.ravel(), minlength=10) / m.size
    g = {k: f[v].sum() for k, v in GRUPOS.items()}
    total = sum(g.values())
    if total == 0:
        return "fondo"
    k = max(g, key=g.get)
    return k if g[k] >= COBERTURA_MIN and g[k] / total >= PUREZA_MIN else "mixto"


def leer(tarea):
    """Lee nombres y máscaras de un archivo remoto, con hasta tres intentos."""
    particion, nombre = tarea
    for intento in range(3):
        try:
            with fsspec.filesystem("http").open(f"{BASE}/{nombre}", block_size=2**20) as f:
                t = pq.ParquetFile(f).read(columns=["mask.bytes", "image.path"])
            break
        except (OSError, ValueError, ClientError, FSTimeoutError) as e:
            if intento == 2:
                raise
            print("reintento", nombre, type(e).__name__, flush=True)
    rutas = t.column("image").combine_chunks().field("path").to_pylist()
    mascaras = t.column("mask").combine_chunks().field("bytes").to_pylist()
    print(nombre, len(rutas), flush=True)
    return [{"particion": particion, "archivo": nombre, "imagen": r.rsplit("_", 2)[0],
             "clase": clase(b)} for r, b in zip(rutas, mascaras)]


def main():
    """Cuenta los parches por archivo, imagen de origen y clase."""
    tareas = [(s, f"{s}-{i:05d}-of-{n:05d}.parquet")
              for s, n in SHARDS.items() for i in range(n)]
    with ThreadPoolExecutor(6) as ex:
        filas = [f for r in ex.map(leer, tareas) for f in r]
    claves = ["particion", "archivo", "imagen", "clase"]
    d = pd.DataFrame(filas).value_counts(claves).rename("parches")
    d.reset_index().sort_values(claves).to_csv(SALIDA, index=False)
    print(f"{len(filas)} parches -> {SALIDA}")


if __name__ == "__main__":
    main()
