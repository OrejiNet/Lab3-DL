"""Cuenta la clase dominante de cada parche en los 42 parquet de LAMES sin bajarlos.

Parquet guarda cada columna por separado. En LAMES la columna `image` ocupa
~500 MB por archivo y `mask` menos de 1 MB, así que leo solo las máscaras con
peticiones HTTP por rango: unos 25 MB en total en vez de 20,9 GB.

Sirve para dos cosas: saber cuántos parches de cada clase hay por partición y
ver si los archivos vienen ordenados por faena (si es así, un parquet suelto no
representa la partición completa y hay que elegir cuáles bajar).

Uso:
    python -I scripts/02_conteo_remoto.py --salida reports/tables/conteo_lames.csv
"""

# El prefijo numérico indica el orden de ejecución.
# pylint: disable=invalid-name

import argparse
import csv
import io
import sys
from collections import Counter
from pathlib import Path

import fsspec
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

BASE = "https://huggingface.co/datasets/maduschek/LAMES/resolve/main/data"
SHARDS = {"train": 27, "validation": 7, "test": 8}
CLASES = ["otro", "asm", "lsm", "lh", "mf", "op", "pp", "sy", "tsf", "wr"]


def clase_dominante(png, umbral):
    """Clase con más píxeles en la máscara, o 0 si no alcanza el umbral."""
    m = np.array(Image.open(io.BytesIO(png)))
    if m.ndim == 3:
        m = m[..., 0]
    valores, cuentas = np.unique(m, return_counts=True)
    fuera = {int(v): int(c) for v, c in zip(valores, cuentas) if v != 0}
    if fuera and max(fuera.values()) / m.size >= umbral:
        return max(fuera, key=fuera.get)
    return 0


def main():
    """Cuenta la clase dominante de cada parche en los 42 archivos."""
    p = argparse.ArgumentParser()
    p.add_argument("--umbral", type=float, default=0.05)
    p.add_argument("--salida", type=Path, required=True)
    args = p.parse_args()

    fs = fsspec.filesystem("http")
    filas = []
    por_split = {s: Counter() for s in SHARDS}
    for split, n in SHARDS.items():
        for i in range(n):
            nombre = f"{split}-{i:05d}-of-{n:05d}.parquet"
            with fs.open(f"{BASE}/{nombre}", block_size=2**20) as f:
                tabla = pq.ParquetFile(f).read(columns=["mask"])
            cuenta = Counter(clase_dominante(c["bytes"], args.umbral)
                             for c in tabla.column("mask").to_pylist())
            por_split[split].update(cuenta)
            filas.append({"split": split, "archivo": nombre, "parches": sum(cuenta.values()),
                          **{c: cuenta.get(k, 0) for k, c in enumerate(CLASES)}})
            print(nombre, dict(sorted((CLASES[k], v) for k, v in cuenta.items())), flush=True)

    args.salida.parent.mkdir(parents=True, exist_ok=True)
    with args.salida.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["split", "archivo", "parches", *CLASES])
        w.writeheader()
        w.writerows(filas)

    print(f"\nClase dominante por partición (umbral {args.umbral:.0%})")
    print(f"{'split':<12}{'total':>8}" + "".join(f"{c:>8}" for c in CLASES))
    for split, cuenta in por_split.items():
        detalle = "".join(f"{cuenta.get(k, 0):>8}" for k in range(len(CLASES)))
        print(f"{split:<12}{sum(cuenta.values()):>8}{detalle}")


if __name__ == "__main__":
    sys.exit(main())
