"""Diagrama de la arquitectura del proyecto: preparación del modelo y uso del asistente.

Las coordenadas están en píxeles, con el origen arriba a la izquierda.

Uso:
    python assets/generar_arquitectura.py
"""

# El modo Agg, que guarda la imagen sin abrir una ventana, se elige antes de importar pyplot.
# pylint: disable=wrong-import-position,too-many-arguments,too-many-positional-arguments
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.font_manager import FontProperties, fontManager
from matplotlib.patches import FancyBboxPatch, Rectangle
from PIL import Image

AQUI = Path(__file__).parent
ANCHO, ALTO = 1500, 1065
AZUL, AZUL_CLARO, AZUL_OSCURO = "#257de0", "#e6f0fc", "#0f4a96"
TINTA, GRIS_TEXTO, GRIS, FONDO = "#191919", "#5c5c5c", "#c9ced6", "#f5f6f8"


PESOS = {"Regular": 400, "Medium": 500, "Bold": 700}
for nombre_peso in PESOS:
    fontManager.addfont(AQUI / "fuentes" / f"SpaceGrotesk-{nombre_peso}.ttf")


def fuente(peso, tamano):
    """Space Grotesk en el peso indicado; DejaVu Sans aporta la letra griega tau, que no trae."""
    return FontProperties(family=["Space Grotesk", "DejaVu Sans"], weight=PESOS[peso], size=tamano)


def texto(ax, x, y, contenido, tamano=11, peso="Regular", **opciones):
    """Escribe un texto; por defecto, en gris y alineado a la izquierda."""
    opciones = {"color": GRIS_TEXTO, "va": "center", "linespacing": 1.35, **opciones}
    ax.text(x, y, contenido, fontproperties=fuente(peso, tamano), **opciones)


def caja(ax, zona, titulo="", detalle="", color=GRIS, relleno="white"):
    """Dibuja una caja con título y detalle. `zona` es (x, y, ancho, alto)."""
    x, y, ancho, alto = zona
    ax.add_patch(FancyBboxPatch((x, y), ancho, alto, boxstyle="round,pad=0,rounding_size=10",
                                facecolor=relleno, edgecolor=color, lw=1.5))
    texto(ax, x + 18, y + 27, titulo, 13.5, "Bold", color=TINTA)
    texto(ax, x + 18, y + 52, detalle, va="top")


def acortar(desde, hasta, margen=9):
    """Punto situado un poco antes de `hasta`, para que la línea no sobresalga de la punta."""
    (x0, y0), (x1, y1) = desde, hasta
    largo = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
    return x1 - (x1 - x0) * margen / largo, y1 - (y1 - y0) * margen / largo


def flecha(ax, puntos, etiqueta="", posicion=None, doble=False):
    """Une los puntos con una línea recta o quebrada que termina en flecha."""
    tramos = [acortar(puntos[1], puntos[0]) if doble else puntos[0], *puntos[1:-1],
              acortar(puntos[-2], puntos[-1])]
    ax.plot(*zip(*tramos), color=AZUL_OSCURO, lw=1.7, solid_joinstyle="round", zorder=1)
    extremos = [(puntos[-2], puntos[-1])] + ([(puntos[1], puntos[0])] if doble else [])
    for desde, hasta in extremos:
        ax.annotate("", hasta, acortar(desde, hasta, 14),
                    arrowprops={"arrowstyle": "-|>,head_width=0.3,head_length=0.6", "lw": 0,
                                "color": AZUL_OSCURO, "shrinkA": 0, "shrinkB": 0,
                                "mutation_scale": 18})
    if etiqueta:
        texto(ax, *posicion, etiqueta, 11, "Bold", color=AZUL_OSCURO, ha="center")


def dibujar_red(ax, x, base):
    """Etapas de ResNet-18, en gris, y la salida nueva, en azul: es lo único entrenado."""
    for altura in (96, 84, 70, 56, 42):
        ax.add_patch(Rectangle((x, base - 48 - altura / 2), 30, altura, facecolor=GRIS))
        x += 42
    for numero in range(6):
        ax.add_patch(Rectangle((x + 8, base - 88 + numero * 14), 10, 10, facecolor=AZUL_OSCURO))
    texto(ax, x + 32, base - 48, "6 clases", 11, "Medium", color=TINTA)


def dibujar_preparacion(ax):
    """Franja superior: de las imágenes de LAMES al modelo calibrado."""
    ax.add_patch(Rectangle((20, 20), ANCHO - 40, 355, facecolor=FONDO))
    texto(ax, 40, 52, "1. Preparación del modelo", 16, "Bold", color=TINTA)
    texto(ax, 332, 53, "se hace una sola vez", 12)
    caja(ax, (40, 85, 280, 265), "Imágenes de LAMES")
    # Parche real de LAMES y su máscara: en azul, los píxeles de tranque de relaves.
    with Image.open(AQUI / "relave_c.png") as img:
        ax.imshow(img.convert("RGB"), extent=(58, 176, 252, 134), zorder=2)
    with Image.open(AQUI / "relave_c_mascara.png") as img:
        ax.imshow(img, extent=(184, 302, 252, 134), zorder=2, interpolation="nearest",
                  cmap=ListedColormap([GRIS, AZUL]))
    texto(ax, 58, 271, "Parche", 10.5)
    texto(ax, 184, 271, "Máscara", 10.5)
    texto(ax, 58, 312, "La máscara indica la clase\nde cada píxel")
    caja(ax, (380, 85, 270, 265), "Conjunto propio",
         "20.727 parches\n6 clases\n67 faenas\n\nUna clase por parche.\n"
         "Cada faena queda en una\nsola partición")
    caja(ax, (710, 85, 380, 265), "ResNet-18", color=AZUL)
    dibujar_red(ax, 730, 232)
    ax.add_patch(Rectangle((730, 263), 13, 13, facecolor=GRIS))
    texto(ax, 752, 270, "Capas preentrenadas con ImageNet, fijas")
    ax.add_patch(Rectangle((730, 291), 13, 13, facecolor=AZUL_OSCURO))
    texto(ax, 752, 289, "Salida nueva, entrenada con los parches:\nuna probabilidad por clase",
          va="top")
    caja(ax, (1150, 85, 310, 265), "Calibración y umbral",
         "Temperatura T: corrige la\nconfianza para que coincida\ncon los aciertos reales\n\n"
         "Umbral τ: confianza mínima\npara responder. Bajo ese\nvalor, no se entrega clase")
    for desde, hasta in ((320, 380), (650, 710), (1090, 1150)):
        flecha(ax, [(desde + 4, 217), (hasta - 4, 217)])


def dibujar_uso(ax):
    """Franja inferior: la persona, los agentes y sus herramientas."""
    ax.add_patch(Rectangle((20, 430), ANCHO - 40, 615, facecolor=FONDO))
    texto(ax, 40, 462, "2. Uso del asistente", 16, "Bold", color=TINTA)
    texto(ax, 268, 463, "en cada consulta", 12)
    caja(ax, (40, 601, 225, 128), "Persona",
         "Entrega un parche y\npregunta qué instalación\naparece en él")
    caja(ax, (345, 601, 255, 128), "Coordinador",
         "Un LLM reparte la consulta\nentre los especialistas y\nredacta la respuesta",
         AZUL, AZUL_CLARO)
    caja(ax, (715, 503, 255, 128), "Analista",
         "Un LLM que decide qué\nherramienta usar y explica\nel resultado", AZUL, AZUL_CLARO)
    caja(ax, (715, 713, 255, 108), "Meteorólogo",
         "Un LLM que consulta el\npronóstico y lo explica", AZUL, AZUL_CLARO)
    caja(ax, (1085, 490, 375, 180), "Servidor de herramientas")
    texto(ax, 1103, 551, "clasificar_parche", 12, "Bold", color=AZUL_OSCURO)
    texto(ax, 1103, 575, "Clase y confianza, o abstención bajo el umbral")
    texto(ax, 1103, 616, "info_instalacion", 12, "Bold", color=AZUL_OSCURO)
    texto(ax, 1103, 640, "Descripción y riesgos de cada instalación")
    caja(ax, (1085, 713, 375, 108), "Modelo de pronóstico",
         "Dos redes recurrentes: temperatura y\nviento, entrenadas con Jena Climate")
    caja(ax, (715, 863, 255, 108), "Redactor",
         "Un LLM que escribe el\ninforme, si se solicita", AZUL, AZUL_CLARO)
    caja(ax, (1085, 863, 375, 108), "Verificación con código",
         "Compara el informe con los datos y pide\ncorregirlo si encuentra errores")
    flecha(ax, [(269, 665), (341, 665)], doble=True)
    flecha(ax, [(604, 645), (657, 645), (657, 567), (711, 567)], "A2A", (684, 551), True)
    flecha(ax, [(604, 685), (657, 685), (657, 767), (711, 767)], "A2A", (684, 751), True)
    flecha(ax, [(974, 567), (1081, 567)], "MCP", (1027, 551), True)
    flecha(ax, [(974, 767), (1081, 767)], doble=True)
    flecha(ax, [(472, 733), (472, 917), (711, 917)], "A2A", (684, 901), True)
    flecha(ax, [(974, 917), (1081, 917)], doble=True)
    flecha(ax, [(1305, 354), (1305, 486)], "Modelo entrenado, T y τ", (1190, 402))
    texto(ax, 40, 1012, "A2A: protocolo con que los agentes conversan entre sí.     "
          "MCP: protocolo con que un agente usa herramientas.     "
          "LLM: modelo de lenguaje (Gemma 4).")


def main():
    """Dibuja el diagrama y lo guarda como PNG."""
    fig = plt.figure(figsize=(ANCHO / 100, ALTO / 100), facecolor="white")
    ax = fig.add_axes((0, 0, 1, 1))
    dibujar_preparacion(ax)
    dibujar_uso(ax)
    ax.set_xlim(0, ANCHO)
    ax.set_ylim(ALTO, 0)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.savefig(AQUI / "arquitectura.png", dpi=160)


if __name__ == "__main__":
    main()
