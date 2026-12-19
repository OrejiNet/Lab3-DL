"""Arma el conjunto de clasificación a partir del índice de parches.

Regla de etiquetado (la máscara trae clases por píxel, el modelo clasifica parches):

- se agrupan instalaciones, planta y acopio en una sola clase, "instalaciones";
- `fondo`: ningún píxel de instalación minera;
- una de las cinco clases mineras: cubre al menos el 25 % del parche y al menos
  el 60 % de lo minero que hay en él;
- el resto es `mixto`: no entra a entrenar ni a medir el modelo. Los mixtos de
  prueba se guardan aparte, como casos borde para las tareas del agente.

Se descartan los parches con más de 5 % de relleno negro (bordes de la imagen),
los casi negros (brillo medio bajo 20 de 255, sin información visible) y las copias
exactas. El tope por imagen y clase evita que una faena domine el
conjunto: sin tope, unas pocas faenas grandes concentran el entrenamiento.

La partición es la de LAMES, por imagen de origen. Se excluyen cuatro imágenes que
muestran el mismo terreno que otra (ver 07_terreno_compartido.py): tres de ellas
filtraban información entre particiones y la cuarta contaba dos veces una faena.

Uso:
    python scripts/05_preparar_conjunto.py
"""

# El prefijo numérico indica el orden de ejecución.
# pylint: disable=invalid-name

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

RAIZ = Path(__file__).resolve().parents[1]
INDICE = RAIZ / "datos" / "indice_parches.parquet"
DESTINO = RAIZ / "datos" / "conjunto"
MANIFIESTO = RAIZ / "reports" / "tables" / "manifiesto_conjunto.csv"
SEMILLA = 42

# imagen excluida: imagen que cubre el mismo terreno y se conserva
REPETIDAS = {
    "out007": "out005",  # copia en entrenamiento de una imagen de prueba
    "out028": "out029",  # copia en entrenamiento de una imagen de prueba
    "out046": "out058",  # está en validación; la otra, en entrenamiento
    "out059": "out047",  # ambas en entrenamiento
}

GRUPOS = {
    "botadero": ["f_wr"],
    "rajo": ["f_op"],
    "relaves": ["f_tsf"],
    "lixiviacion": ["f_lh"],
    "instalaciones": ["f_mf", "f_pp", "f_sy"],
}
COBERTURA_MIN, PUREZA_MIN, NEGRO_MAX, BRILLO_MIN = 0.25, 0.60, 0.05, 20
TOPE = {"train": 200, "validation": 200, "test": 250}        # por imagen y clase minera
TOPE_FONDO = {"train": 100, "validation": 80, "test": 100}  # por imagen
TOPE_MIXTO = 25                                              # por imagen, solo prueba


def etiquetar(d):
    """Agrega a cada parche su cobertura, pureza y clase según la regla."""
    g = pd.DataFrame({k: d[c].sum(axis=1) for k, c in GRUPOS.items()})
    d = d.copy()
    d["mineria"] = g.sum(axis=1)
    d["cobertura"] = g.max(axis=1)
    d["pureza"] = np.where(d["mineria"] > 0, d["cobertura"] / d["mineria"].clip(lower=1e-9), 0.0)
    clara = (d["cobertura"] >= COBERTURA_MIN) & (d["pureza"] >= PUREZA_MIN)
    d["clase"] = np.where(d["mineria"] == 0, "fondo", np.where(clara, g.idxmax(axis=1), "mixto"))
    return d


def muestrear(d):
    """Aplica las exclusiones y el tope por imagen y clase."""
    brillo = d[["r", "g", "b"]].mean(axis=1)
    visible = (d["negro"] <= NEGRO_MAX) & (brillo >= BRILLO_MIN)
    d = d[visible & ~d["imagen"].isin(REPETIDAS)].drop_duplicates("md5")
    partes = []
    for (part, _, clase), g in d.groupby(["particion", "imagen", "clase"]):
        if clase == "mixto":
            if part != "test":
                continue
            tope = TOPE_MIXTO
        else:
            tope = TOPE_FONDO[part] if clase == "fondo" else TOPE[part]
        partes.append(g.sample(min(tope, len(g)), random_state=SEMILLA))
    return pd.concat(partes).sort_values(["particion", "archivo", "idx"]).reset_index(drop=True)


def extraer(sel):
    """Guarda como PNG los parches elegidos y devuelve sus rutas."""
    if DESTINO.exists():
        shutil.rmtree(DESTINO)
    rutas = pd.Series(index=sel.index, dtype=object)
    for archivo, g in sel.groupby("archivo"):
        parquet = pq.ParquetFile(RAIZ / "datos" / "lames" / archivo)
        tabla = parquet.read(columns=["image"]).column("image")
        for i, fila in g.iterrows():
            carpeta = DESTINO / fila["particion"] / fila["clase"]
            carpeta.mkdir(parents=True, exist_ok=True)
            ruta = carpeta / f"{fila['imagen']}_{fila['fila']:03d}_{fila['col']:03d}.png"
            ruta.write_bytes(tabla[int(fila["idx"])].as_py()["bytes"])
            rutas[i] = ruta.relative_to(RAIZ).as_posix()
    return rutas


def main():
    """Arma el conjunto y guarda su manifiesto."""
    d = etiquetar(pd.read_parquet(INDICE))
    sel = muestrear(d)
    sel["ruta"] = extraer(sel)
    cols = ["ruta", "particion", "clase", "imagen", "fila", "col", "cobertura", "pureza",
            "mineria", "r", "g", "b", "std_gris", "phash", "archivo", "idx"]
    MANIFIESTO.parent.mkdir(parents=True, exist_ok=True)
    sel[cols].round(4).to_csv(MANIFIESTO, index=False)
    print("antes del muestreo:\n", pd.crosstab(d["particion"], d["clase"]), "\n")
    tabla = pd.crosstab(sel["particion"], sel["clase"], margins=True)
    print("conjunto:\n", tabla.to_string(), "\n")
    print("imágenes de origen por clase:\n",
          sel.groupby(["particion", "clase"])["imagen"].nunique().unstack(fill_value=0))
    print(f"\n{len(sel)} parches -> {DESTINO}\nmanifiesto -> {MANIFIESTO}")


if __name__ == "__main__":
    main()
