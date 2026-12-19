"""Faenas por partición en LAMES, leyendo solo los nombres de archivo de los 42 parquet.

Cada parche conserva el nombre que le dio `gdal_retile.py` en el repositorio de
los autores (github.com/maduschek/mine-sector-detection, crop-to-tiles.sh):
`outNNN_FF_CC.png`, donde NNN es la imagen de origen (una por faena) y FF, CC la
fila y columna del parche. Los autores recortaron con `-ps 256 256 -overlap 128`,
así que parches vecinos comparten la mitad de los píxeles.

Con eso respondo dos preguntas de la rúbrica sobre fuga de información:
1. ¿Hay faenas que aparezcan en más de una partición?
2. ¿Cuántos parches hay por faena (y cuánto pesa el solapamiento)?

También compruebo en un par de parches vecinos bajados que el solapamiento
sea real: la mitad derecha de (f, c) tiene que ser igual a la mitad izquierda
de (f, c+1).

Uso:
    python -I scripts/03_faenas_por_particion.py --salida reports/tables/faenas_por_particion.csv
"""

# El prefijo numérico indica el orden de ejecución.
# pylint: disable=invalid-name

import argparse
import csv
import io
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import fsspec
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

BASE = "https://huggingface.co/datasets/maduschek/LAMES/resolve/main/data"
SHARDS = {"train": 27, "validation": 7, "test": 8}
PATRON = re.compile(r"^(?P<img>.+?)_(?P<fila>\d+)_(?P<col>\d+)\.png$")


def comprobar_solapamiento(ruta):
    """Busca dos parches vecinos en un parquet local y compara sus mitades."""
    tabla = pq.ParquetFile(ruta).read(columns=["image"])
    filas = tabla.column("image").to_pylist()
    por_nombre = {c["path"]: c["bytes"] for c in filas}
    for nombre, datos in por_nombre.items():
        m = PATRON.match(nombre)
        vecino = f"{m['img']}_{m['fila']}_{int(m['col']) + 1:0{len(m['col'])}d}.png"
        if vecino in por_nombre:
            a = np.asarray(Image.open(io.BytesIO(datos)))
            b = np.asarray(Image.open(io.BytesIO(por_nombre[vecino])))
            iguales = np.array_equal(a[:, 128:], b[:, :128])
            return nombre, vecino, iguales
    return None


def contar_parches():
    """Cuenta los parches de cada imagen de origen leyendo solo los nombres.

    Devuelve el conteo por partición y los nombres que no siguen el patrón.
    """
    fs = fsspec.filesystem("http")
    parches = defaultdict(Counter)       # split -> imagen de origen -> parches
    raros = []
    for split, n in SHARDS.items():
        for i in range(n):
            nombre = f"{split}-{i:05d}-of-{n:05d}.parquet"
            with fs.open(f"{BASE}/{nombre}", block_size=2**20) as f:
                tabla = pq.ParquetFile(f).read(columns=["image.path"]).column("image")
            # se lee solo el campo path: los bytes de la imagen ni se descargan
            rutas = tabla.combine_chunks().field("path").to_pylist()
            for r in rutas:
                m = PATRON.match(r or "")
                if m:
                    parches[split][m["img"]] += 1
                else:
                    raros.append((split, r))
            print(nombre, len(rutas), flush=True)
    return parches, raros


def imprimir(parches, raros):
    """Resume las imágenes por partición y las que se repiten entre particiones."""
    print()
    for split, c in parches.items():
        print(f"{split:<11} {len(c):>4} imágenes de origen   {sum(c.values()):>7} parches   "
              f"mediana {int(np.median(list(c.values())))} parches por imagen")
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        comunes = sorted(set(parches[a]) & set(parches[b]))
        print(f"imágenes en {a} y {b}: {len(comunes)} {comunes[:10]}")
    if raros:
        print(f"nombres que no siguen el patrón: {len(raros)}, ej. {raros[:3]}")


def guardar(parches, salida):
    """Escribe el conteo en un CSV con una fila por imagen de origen."""
    salida.parent.mkdir(parents=True, exist_ok=True)
    with salida.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["split", "imagen", "parches"])
        for split, c in parches.items():
            for img, k in sorted(c.items()):
                w.writerow([split, img, k])


def main():
    """Cuenta imágenes de origen por partición y comprueba el solapamiento."""
    p = argparse.ArgumentParser()
    p.add_argument("--salida", type=Path, required=True)
    p.add_argument("--local", type=Path, default=Path("datos/lames/train-00000-of-00027.parquet"),
                   help="parquet bajado donde comprobar el solapamiento")
    args = p.parse_args()

    parches, raros = contar_parches()
    imprimir(parches, raros)
    guardar(parches, args.salida)
    if args.local.exists():
        r = comprobar_solapamiento(args.local)
        if r:
            print(f"\nsolapamiento: mitad derecha de {r[0]} == mitad izquierda de {r[1]}: {r[2]}")


if __name__ == "__main__":
    sys.exit(main())
