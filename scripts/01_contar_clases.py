"""Cuenta las clases de LAMES en uno o más parquet.

Cada fila trae un parche Sentinel-2 de 256x256 y su máscara, con un valor de
clase por píxel (0 = otro, 1..9 = tipos de instalación minera). Para la Opción C
el modelo clasifica parches, así que además del conteo por píxel calculo la
clase dominante de cada parche ignorando el fondo: si un parche tiene al menos
`--umbral` de píxeles de alguna instalación, se etiqueta con la más grande.

Uso:
    python -I scripts/01_contar_clases.py datos/lames/train-00000-of-00027.parquet
"""

import argparse
import io
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

CLASES = {
    0: "otro",
    1: "minería artesanal (asm)",
    2: "sitio minero grande (lsm)",
    3: "lixiviación en pilas (lh)",
    4: "instalaciones (mf)",
    5: "rajo abierto (op)",
    6: "planta de procesos (pp)",
    7: "acopio (sy)",
    8: "tranque de relaves (tsf)",
    9: "botadero de estéril (wr)",
}


def decodificar(celda):
    """Las columnas de imagen de Hugging Face vienen como {'bytes', 'path'}."""
    datos = celda["bytes"] if isinstance(celda, dict) else celda
    return np.array(Image.open(io.BytesIO(datos)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("parquets", nargs="+", type=Path)
    p.add_argument("--umbral", type=float, default=0.05,
                   help="fracción mínima de píxeles de instalación para no llamar 'otro' al parche")
    p.add_argument("--salida", type=Path, default=None, help="JSON con el resumen")
    args = p.parse_args()

    pix = Counter()
    dominante = Counter()
    presencia = Counter()
    n = 0
    forma_img = forma_mask = None
    columnas = None

    for ruta in args.parquets:
        archivo = pq.ParquetFile(ruta)
        columnas = archivo.schema_arrow.names
        print(f"{ruta.name}: {archivo.metadata.num_rows} filas, columnas {columnas}", flush=True)
        for lote in archivo.iter_batches(batch_size=256, columns=["image", "mask"]):
            imgs = lote.column("image").to_pylist()
            masks = lote.column("mask").to_pylist()
            for celda_img, celda_mask in zip(imgs, masks):
                m = decodificar(celda_mask)
                if m.ndim == 3:  # máscara guardada en RGB: el valor de clase va repetido
                    m = m[..., 0]
                if forma_mask is None:
                    forma_mask = m.shape
                    forma_img = decodificar(celda_img).shape
                valores, cuentas = np.unique(m, return_counts=True)
                total = m.size
                for v, c in zip(valores.tolist(), cuentas.tolist()):
                    pix[v] += c
                    if v != 0:
                        presencia[v] += 1
                fuera = {v: c for v, c in zip(valores.tolist(), cuentas.tolist()) if v != 0}
                if fuera and max(fuera.values()) / total >= args.umbral:
                    dominante[max(fuera, key=fuera.get)] += 1
                else:
                    dominante[0] += 1
                n += 1

    total_pix = sum(pix.values())
    print(f"\nParches: {n}   imagen {forma_img}   máscara {forma_mask}")
    print(f"Clase dominante con umbral {args.umbral:.0%} de píxeles de instalación\n")
    print(f"{'clase':<30}{'parches':>9}{'%':>7}{'con la clase':>14}{'% píxeles':>11}")
    for v in sorted(set(pix) | set(dominante)):
        nombre = CLASES.get(v, f"valor {v}")
        print(f"{nombre:<30}{dominante[v]:>9}{dominante[v] / n:>7.1%}"
              f"{presencia[v] if v else '-':>14}{pix[v] / total_pix:>11.2%}")

    if args.salida:
        args.salida.write_text(json.dumps({
            "parquets": [r.name for r in args.parquets],
            "columnas": columnas,
            "parches": n,
            "umbral": args.umbral,
            "dominante": {CLASES.get(k, str(k)): v for k, v in sorted(dominante.items())},
            "parches_con_clase": {CLASES.get(k, str(k)): v for k, v in sorted(presencia.items())},
            "fraccion_pixeles": {CLASES.get(k, str(k)): pix[k] / total_pix for k in sorted(pix)},
        }, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
