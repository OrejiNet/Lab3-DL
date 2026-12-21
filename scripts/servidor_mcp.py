"""Servidor MCP de RelaveNet: expone el modelo propio y una base de fichas como herramientas.

Herramientas:
  - clasificar_parche : clasifica un parche Sentinel-2 con el modelo propio (ResNet-18).
  - info_instalacion  : entrega la ficha de un tipo de instalación minera.

Se configura con variables de entorno, para lanzar cada configuración del experimento sin
modificar el código:
  MCP_ARTEFACTOS  carpeta con modelo.pt y metadata.json
  MCP_CALIBRAR    "1" usa la temperatura de metadata.json; "0" usa T = 1 (sin calibrar)
  MCP_UMBRAL      umbral τ de confianza; con 0 la herramienta nunca se abstiene
  MCP_PUERTO      puerto HTTP (por defecto 8000)

Ejecución:
  python servidor_mcp.py        transporte stdio, para clientes como MCP Inspector
  python servidor_mcp.py http   transporte HTTP en http://127.0.0.1:<puerto>/mcp

En transporte stdio, la salida estándar es el canal del protocolo, por lo que los mensajes
del servidor se escriben con logging, que usa la salida de errores.
"""

import json
import logging
import os
import sys
import unicodedata

import timm
import torch
from mcp.server import MCPServer
from PIL import Image
from torchvision import transforms as T

logging.basicConfig(level=logging.INFO, stream=sys.stderr, format="[servidor_mcp] %(message)s")
registro = logging.getLogger("servidor_mcp")

CARPETA = os.environ.get("MCP_ARTEFACTOS", "artefactos")
CALIBRAR = os.environ.get("MCP_CALIBRAR", "1") == "1"
UMBRAL = float(os.environ.get("MCP_UMBRAL", "0"))

with open(os.path.join(CARPETA, "metadata.json"), encoding="utf-8") as archivo:
    META = json.load(archivo)
NOMBRES = META["nombres"]
TEMPERATURA = float(META.get("temperature", 1.0)) if CALIBRAR else 1.0

MODELO = timm.create_model(META["model_name"], pretrained=False, num_classes=len(NOMBRES))
MODELO.load_state_dict(torch.load(os.path.join(CARPETA, "modelo.pt"), map_location="cpu"))
MODELO.eval()
PREPARAR = T.Compose([
    T.Resize((META["img_size"], META["img_size"]), antialias=True),
    T.ToTensor(),
    T.Normalize(META["mean"], META["std"]),
])
registro.info("modelo cargado | T = %.3f | umbral = %.2f", TEMPERATURA, UMBRAL)

FICHAS = {
    "Botadero de estéril": {
        "descripcion": "Acumulación de roca sin valor económico (estéril), extraída para llegar al "
                       "mineral y depositada cerca del rajo, en capas o terrazas.",
        "riesgos": ["deslizamiento o inestabilidad de taludes",
                    "drenaje ácido si la roca contiene sulfuros",
                    "polvo en suspensión", "ocupación permanente del terreno"],
    },
    "Rajo abierto": {
        "descripcion": "Excavación a cielo abierto de la que se extrae el mineral, formada por "
                       "bancos escalonados y caminos de acceso en espiral.",
        "riesgos": ["inestabilidad de taludes", "polvo y vibraciones por tronaduras",
                    "alteración del agua subterránea", "alteración permanente del relieve"],
    },
    "Tranque de relaves": {
        "descripcion": "Depósito de relaves, el residuo fino del proceso de concentración (roca "
                       "molida mezclada con agua y reactivos), contenido por un muro, a menudo "
                       "construido con la fracción gruesa del propio relave. En Chile, SERNAGEOMIN "
                       "mantiene el catastro de estos depósitos.",
        "riesgos": ["falla del muro, con flujo de relaves aguas abajo",
                    "filtraciones que contaminan aguas superficiales o subterráneas",
                    "polvo desde las superficies secas",
                    "riesgo de largo plazo después del cierre de la faena"],
    },
    "Lixiviación en pilas": {
        "descripcion": "Mineral chancado apilado sobre una base impermeable y regado con una "
                       "solución, en el caso del cobre ácido sulfúrico, que disuelve el metal para "
                       "recuperarlo.",
        "riesgos": ["derrame o filtración de solución ácida",
                    "falla de la base impermeable", "inestabilidad de la pila"],
    },
    "Instalaciones de faena": {
        "descripcion": "Infraestructura de apoyo de la faena: plantas de proceso, talleres, "
                       "campamentos, bodegas, caminos y estanques.",
        "riesgos": ["derrames de combustibles o reactivos", "tránsito de vehículos pesados",
                    "acumulación de residuos industriales"],
    },
    "Fondo": {
        "descripcion": "Terreno sin instalaciones mineras: cerros, quebradas, salares, campos o "
                       "zonas pobladas cercanas a la faena.",
        "riesgos": [],
    },
}
# Palabras con que el usuario o el LLM pueden referirse a cada ficha.
SINONIMOS = {"botadero": "Botadero de estéril", "esteril": "Botadero de estéril",
             "rajo": "Rajo abierto", "tranque": "Tranque de relaves",
             "relave": "Tranque de relaves", "relaves": "Tranque de relaves",
             "lixiviacion": "Lixiviación en pilas", "pila": "Lixiviación en pilas",
             "pilas": "Lixiviación en pilas", "instalaciones": "Instalaciones de faena",
             "planta": "Instalaciones de faena", "fondo": "Fondo"}

mcp = MCPServer("relavenet")


def normalizar(texto):
    """Pasa a minúsculas y quita tildes y signos: 'Estéril' queda como 'esteril'."""
    sin_tildes = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode()
    return "".join(c if c.isalnum() else " " for c in sin_tildes.lower()).strip()


@mcp.tool()
def clasificar_parche(ruta_imagen: str) -> dict:
    """Clasifica el tipo de instalación minera que aparece en un parche satelital Sentinel-2.

    Recibe la ruta completa de un archivo de imagen local. Devuelve la clase más probable, su
    confianza entre 0 y 1 y las tres clases más probables. Si la confianza no alcanza el umbral
    del servidor, devuelve una abstención sin clase: el parche debe revisarlo una persona.
    """
    if not os.path.exists(ruta_imagen):
        return {"error": f"No existe el archivo: {ruta_imagen}"}
    try:
        with Image.open(ruta_imagen) as imagen:
            entrada = PREPARAR(imagen.convert("RGB")).unsqueeze(0)
    except (OSError, ValueError) as error:
        return {"error": f"No se pudo leer la imagen: {error}"}
    with torch.no_grad():
        probabilidades = torch.softmax(MODELO(entrada)[0] / TEMPERATURA, dim=0)
    orden = torch.argsort(probabilidades, descending=True)[:3].tolist()
    confianza = float(probabilidades[orden[0]])
    if confianza < UMBRAL:
        return {"abstencion": True, "confianza": round(confianza, 3), "umbral": UMBRAL,
                "mensaje": "La confianza del modelo no alcanza el umbral: no se entrega una clase "
                           "y el parche debe ser revisado por una persona."}
    return {"abstencion": False, "clase": NOMBRES[orden[0]], "confianza": round(confianza, 3),
            "tres_mas_probables": [{"clase": NOMBRES[i],
                                    "probabilidad": round(float(probabilidades[i]), 3)}
                                   for i in orden],
            "umbral": UMBRAL}


@mcp.tool()
def info_instalacion(instalacion: str) -> dict:
    """Entrega la ficha de un tipo de instalación minera: su descripción y sus riesgos principales.

    Acepta el nombre que entrega clasificar_parche (por ejemplo 'Tranque de relaves') o una palabra
    clave como 'tranque', 'botadero', 'rajo', 'lixiviación' o 'instalaciones'.
    """
    buscada = normalizar(instalacion)
    for nombre, ficha in FICHAS.items():
        if buscada == normalizar(nombre):
            return {"instalacion": nombre, **ficha}
    for palabra in buscada.split():
        if palabra in SINONIMOS:
            nombre = SINONIMOS[palabra]
            return {"instalacion": nombre, **FICHAS[nombre]}
    return {"error": f"Instalación desconocida: {instalacion}",
            "instalaciones_validas": list(FICHAS)}


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "http":
        mcp.run(transport="streamable-http", port=int(os.environ.get("MCP_PUERTO", "8000")))
    else:
        mcp.run()
