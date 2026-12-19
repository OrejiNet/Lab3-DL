"""Cuenta las clases de LAMES en uno o más parquet.

Cada fila trae un parche Sentinel-2 de 256x256 y su máscara, con un valor de
clase por píxel (0 = otro, 1..9 = tipos de instalación minera). Para la Opción C
el modelo clasifica parches, así que además del conteo por píxel calculo la
clase dominante de cada parche ignorando el fondo: si un parche tiene al menos
`--umbral` de píxeles de alguna instalación, se etiqueta con la más grande.

Uso:
    python -I scripts/01_contar_clases.py datos/lames/train-00000-of-00027.parquet
"""

# El prefijo numérico indica el orden de ejecución.
# pylint: disable=invalid-name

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


class Conteo:
    """Acumula píxeles, presencia y clase dominante de las máscaras leídas."""

    def __init__(self, umbral):
        self.umbral = umbral
        self.pixeles = Counter()
        self.dominante = Counter()
        self.presencia = Counter()
        self.parches = 0

    def agregar(self, mascara):
        """Suma una máscara al conteo."""
        if mascara.ndim == 3:  # máscara guardada en RGB: el valor de clase va repetido
            mascara = mascara[..., 0]
        valores, cuentas = np.unique(mascara, return_counts=True)
        por_clase = dict(zip(valores.tolist(), cuentas.tolist()))
        self.pixeles.update(por_clase)
        mineras = {v: c for v, c in por_clase.items() if v != 0}
        self.presencia.update(mineras.keys())
        if mineras and max(mineras.values()) / mascara.size >= self.umbral:
            self.dominante[max(mineras, key=mineras.get)] += 1
        else:
            self.dominante[0] += 1
        self.parches += 1

    def imprimir(self):
        """Muestra la tabla de clases por pantalla."""
        total = sum(self.pixeles.values())
        print(f"\nParches: {self.parches}")
        print(f"Clase dominante con umbral {self.umbral:.0%} de píxeles de instalación\n")
        print(f"{'clase':<30}{'parches':>9}{'%':>7}{'con la clase':>14}{'% píxeles':>11}")
        for v in sorted(set(self.pixeles) | set(self.dominante)):
            print(f"{CLASES.get(v, f'valor {v}'):<30}{self.dominante[v]:>9}"
                  f"{self.dominante[v] / self.parches:>7.1%}"
                  f"{self.presencia[v] if v else '-':>14}{self.pixeles[v] / total:>11.2%}")

    def resumen(self):
        """Devuelve el conteo como diccionario, listo para guardar en JSON."""
        total = sum(self.pixeles.values())

        def nombrar(conteo):
            return {CLASES.get(k, str(k)): v for k, v in sorted(conteo.items())}

        return {
            "parches": self.parches,
            "umbral": self.umbral,
            "dominante": nombrar(self.dominante),
            "parches_con_clase": nombrar(self.presencia),
            "fraccion_pixeles": nombrar({k: v / total for k, v in self.pixeles.items()}),
        }


def leer_argumentos():
    """Define y lee los argumentos de la línea de comandos."""
    p = argparse.ArgumentParser()
    p.add_argument("parquets", nargs="+", type=Path)
    p.add_argument("--umbral", type=float, default=0.05,
                   help="fracción mínima de píxeles de instalación para no llamar 'otro' al parche")
    p.add_argument("--salida", type=Path, default=None, help="JSON con el resumen")
    return p.parse_args()


def main():
    """Cuenta las clases de los parquet indicados y guarda el resumen."""
    args = leer_argumentos()
    conteo = Conteo(args.umbral)
    columnas = None
    for ruta in args.parquets:
        archivo = pq.ParquetFile(ruta)
        columnas = archivo.schema_arrow.names
        print(f"{ruta.name}: {archivo.metadata.num_rows} filas, columnas {columnas}", flush=True)
        for lote in archivo.iter_batches(batch_size=256, columns=["mask"]):
            for celda in lote.column("mask").to_pylist():
                conteo.agregar(decodificar(celda))
    conteo.imprimir()

    if args.salida:
        resumen = {"parquets": [r.name for r in args.parquets], "columnas": columnas,
                   **conteo.resumen()}
        args.salida.write_text(json.dumps(resumen, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
