# -*- coding: utf-8 -*-
"""Banner del repositorio: del satélite al agente, pasando por la CNN.

Lectura de izquierda a derecha y de arriba abajo:

1. Un satélite en órbita barre el suelo y toma un parche de un tranque de relaves.
2. Ese parche entra a la CNN, dibujada en isométrico: el parche, bloques de
   convolución y mapas de activación cada vez más chicos.
3. La salida es la herramienta MCP `clasificar_parche`, que devuelve clase y
   confianza; la línea τ marca el umbral bajo el cual el agente se abstiene.
4. Abajo, sobre la curvatura de la Tierra, los agentes conversan por A2A: el
   coordinador, el analista (que llama a la herramienta) y el meteorólogo.

Las imágenes no son de adorno: relave_a/b/c.png son parches reales de LAMES
(CC BY 4.0) con su máscara de tranque de relaves, y los dos mapas de
activación son convoluciones calculadas sobre relave_a (Sobel y un filtro de
color que resalta el agua turquesa del tranque), no texturas inventadas.

Salida: banner.png (1200x627, el formato de portada de LinkedIn).
"""

# Script de dibujo de una sola pasada: las coordenadas viven en el módulo y las
# funciones reutilizan nombres cortos (x, y, w). Por eso se silencian estos avisos.
# pylint: disable=redefined-outer-name,invalid-name,line-too-long,wrong-import-position
# pylint: disable=import-outside-toplevel,too-many-arguments,too-many-positional-arguments
# pylint: disable=too-many-locals
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Circle, Polygon, Rectangle, FancyBboxPatch
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D
from PIL import Image

AQUI = Path(__file__).parent
W, H = 1200, 627
DPI = 100
rng = np.random.default_rng(7)

# --- paleta: noche con brillo iridiscente -----------------------------------
NOCHE = "#090C24"
INDIGO = "#1B1650"
CIAN = "#62E6E0"
ROSA = "#F48ACB"
LILA = "#B39CFF"
NARANJA = "#FF9C5B"
AMARILLO = "#FFD36E"
CREMA = "#F3F0FF"
TINTA = "#0E1230"


def _primera(*familias):
    """Primera familia tipográfica instalada, o DejaVu Sans."""
    import matplotlib.font_manager as fm
    hay = {f.name for f in fm.fontManager.ttflist}
    return next((f for f in familias if f in hay), "DejaVu Sans")


# Space Grotesk (OFL, assets/fuentes/) para todo el texto, en tres pesos; si no
# está, cae a una de sistema. Cascadia queda solo para nombres de herramientas y
# cifras, donde la monoespaciada aporta.
def _grotesk(peso, respaldo="Bahnschrift"):
    """Ruta a Space Grotesk en el peso pedido, o una fuente del sistema."""
    ruta = AQUI / "fuentes" / f"SpaceGrotesk-{peso}.ttf"
    return ruta if ruta.exists() else _primera(respaldo, "Segoe UI", "Arial")


TITULAR = _grotesk("Bold")
DISPLAY = _grotesk("Medium")
LIGERA = _grotesk("Regular")
MONO = _primera("Cascadia Mono", "Consolas", "DejaVu Sans Mono")


def _fp(familia, size):
    """La familia puede ser un nombre de sistema o la ruta a un .ttf."""
    if isinstance(familia, Path):
        return FontProperties(fname=str(familia), size=size)
    return FontProperties(family=familia, size=size)


# --- texto con tracking (mismo método que el banner del Lab 2) --------------
def _avances(texto, fp, escala, ancho_espacio):
    """Ancho que ocupa cada letra, en píxeles."""
    av = [0.0] * len(texto)
    i = 0
    while i < len(texto):
        if texto[i] == " ":
            av[i] = ancho_espacio
            i += 1
            continue
        j = i
        while j < len(texto) and texto[j] != " ":
            j += 1
        palabra, prev = texto[i:j], 0.0
        for k in range(1, len(palabra) + 1):
            w = TextPath((0, 0), palabra[:k], prop=fp).get_extents().x1 * escala
            av[i + k - 1] = w - prev
            prev = w
        i = j
    return av


def texto_tracking(ax, x, y, texto, size, familia, color, tracking=0.0,
                   ha="left", espacio=0.30, **kw):
    """Dibuja texto letra a letra con espaciado propio y devuelve su ancho."""
    fp = _fp(familia, size)
    escala = DPI / 72.0
    av = _avances(texto, fp, escala, size * espacio * escala)
    total = sum(av) + tracking * (len(texto) - 1)
    cursor = x - (total if ha == "right" else (total / 2 if ha == "center" else 0))
    for ch, a in zip(texto, av):
        if ch != " ":
            ax.text(cursor, y, ch, fontproperties=fp, color=color,
                    ha="left", va="center", **kw)
        cursor += a + tracking
    return total


def cuerpo_para_ancho(texto, familia, ancho_px, ref=100.0):
    """Tamaño de letra con que el texto ocupa el ancho indicado."""
    w = TextPath((0, 0), texto, prop=_fp(familia, ref)).get_extents().width
    return ref * ancho_px / (w * DPI / 72.0)


# --- datos reales --------------------------------------------------------------
def cargar(nombre):
    """Lee una imagen de assets como arreglo RGB entre 0 y 1."""
    return np.asarray(Image.open(AQUI / nombre).convert("RGB"), dtype=float) / 255.0


relave_a, relave_b, relave_c = (cargar(f"relave_{k}.png") for k in "abc")
mascara_a = np.asarray(Image.open(AQUI / "relave_a_mascara.png"), dtype=float) / 255.0


def convolucion(img, k):
    """Convolución 2D 'same' con relleno por reflexión, sin depender de scipy."""
    r = k.shape[0] // 2
    p = np.pad(img, r, mode="reflect")
    out = np.zeros_like(img)
    for i in range(k.shape[0]):
        for j in range(k.shape[1]):
            out += k[i, j] * p[i:i + img.shape[0], j:j + img.shape[1]]
    return out


gris = relave_a @ np.array([0.299, 0.587, 0.114])
sx = convolucion(gris, np.array([[1, 0, -1], [2, 0, -2], [1, 0, -1]], float))
sy = convolucion(gris, np.array([[1, 2, 1], [0, 0, 0], [-1, -2, -1]], float))
bordes = np.hypot(sx, sy)
bordes = np.clip(bordes / np.percentile(bordes, 99), 0, 1)
# El agua del tranque es turquesa: canal azul+verde contra rojo.
agua = relave_a[..., 1] + relave_a[..., 2] - 2 * relave_a[..., 0]
agua = (agua - agua.min()) / (np.ptp(agua) + 1e-9)
# segunda capa: más gruesa (pooling 8x8), como un mapa profundo de baja resolución
agua_pool = agua.reshape(32, 8, 32, 8).mean(axis=(1, 3))
bordes_pool = bordes.reshape(64, 4, 64, 4).max(axis=(1, 3))

IRIS = LinearSegmentedColormap.from_list("iris", [TINTA, "#3A2C8C", LILA, CIAN, "#E9FFFB"])
IRIS_ROSA = LinearSegmentedColormap.from_list("iris_rosa", [TINTA, "#4B2A7B", ROSA, AMARILLO])

# --- lienzo ----------------------------------------------------------------------
fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")

# fondo: degradado vertical más manchas iridiscentes muy suaves
yy, xx = np.mgrid[0:H, 0:W]
fondo = np.zeros((H, W, 3))
t = yy / H
for c, (a, b) in enumerate(zip(matplotlib.colors.to_rgb(NOCHE), matplotlib.colors.to_rgb(INDIGO))):
    fondo[..., c] = a + (b - a) * t ** 1.4
for (cx, cy, r, col, al) in [(300, 420, 330, CIAN, 0.10), (620, 520, 260, ROSA, 0.10),
                             (140, 200, 260, LILA, 0.10), (980, 120, 380, LILA, 0.07)]:
    g = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r ** 2))[..., None]
    fondo = fondo * (1 - al * g) + np.array(matplotlib.colors.to_rgb(col)) * al * g
ax.imshow(fondo, extent=[0, W, 0, H], origin="lower", zorder=0, interpolation="bilinear")

# estrellas
n_est = 260
ex, ey = rng.uniform(0, W, n_est), rng.uniform(150, H, n_est)
ax.scatter(ex, ey, s=rng.uniform(0.2, 2.6, n_est), c=CREMA, alpha=rng.uniform(0.15, 0.75, n_est),
           linewidths=0, zorder=1)

# --- la Tierra: limbo con atmósfera y retícula ------------------------------
TC, TR = np.array([430.0, -1560.0]), 1720.0
for k, (dr, al) in enumerate([(26, 0.05), (16, 0.08), (9, 0.13), (4, 0.22)]):
    ax.add_patch(Circle(TC, TR + dr, facecolor=CIAN, edgecolor="none", alpha=al, zorder=2))
ax.add_patch(Circle(TC, TR, facecolor="#0D1A48", edgecolor=CIAN, lw=1.6, zorder=3))
# retícula: paralelos y meridianos aplanados, solo la franja visible
for lat in np.linspace(0.97, 0.90, 4):
    ang = np.linspace(np.pi * 0.36, np.pi * 0.64, 200)
    ax.plot(TC[0] + TR * lat * np.cos(ang) * 1.0, TC[1] + TR * lat * np.sin(ang),
            color=LILA, lw=0.6, alpha=0.25, zorder=3.1)
for lon in np.linspace(-0.9, 0.9, 13):
    s = np.linspace(0.86, 1.0, 40)
    ang = np.pi / 2 + lon * 0.42 * s ** 3
    ax.plot(TC[0] + TR * s * np.cos(ang), TC[1] + TR * s * np.sin(ang),
            color=LILA, lw=0.6, alpha=0.22, zorder=3.1)


def sobre_tierra(x, alto):
    """Altura del limbo en x, menos `alto` píxeles (para poner cosas sobre la superficie)."""
    return TC[1] + np.sqrt(TR ** 2 - (x - TC[0]) ** 2) - alto


# --- satélite y barrido -----------------------------------------------------
SX, SY, ROT = 134, 540, -18


def rot(pts, ang, c):
    """Rota puntos en torno a un centro, con el ángulo en grados."""
    a = np.deg2rad(ang)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return (np.asarray(pts, float) - c) @ R.T + c


c = np.array([SX, SY])
# paneles solares con celdas
for lado in (-1, 1):
    x0 = SX + lado * 26
    x1 = SX + lado * 98
    panel = [(x0, SY - 15), (x1, SY - 15), (x1, SY + 15), (x0, SY + 15)]
    ax.add_patch(Polygon(rot(panel, ROT, c), closed=True, facecolor="#2B3A8F", edgecolor=CIAN,
                         lw=1.1, zorder=6))
    for f in np.linspace(0, 1, 7)[1:-1]:
        xf = x0 + (x1 - x0) * f
        ax.plot(*rot([(xf, SY - 15), (xf, SY + 15)], ROT, c).T, color=CIAN, lw=0.6, alpha=0.6, zorder=6.1)
    ax.plot(*rot([(x0, SY), (x1, SY)], ROT, c).T, color=CIAN, lw=0.6, alpha=0.6, zorder=6.1)
    ax.plot(*rot([(SX + lado * 18, SY), (x0, SY)], ROT, c).T, color=CREMA, lw=1.4, zorder=6)
# cuerpo
cuerpo = [(SX - 19, SY - 24), (SX + 19, SY - 24), (SX + 19, SY + 24), (SX - 19, SY + 24)]
ax.add_patch(Polygon(rot(cuerpo, ROT, c), closed=True, facecolor=CREMA, edgecolor=LILA, lw=1.2, zorder=7))
ax.add_patch(Polygon(rot([(SX - 19, SY - 24), (SX + 19, SY - 24), (SX + 19, SY - 8), (SX - 19, SY - 8)], ROT, c),
                     closed=True, facecolor=AMARILLO, edgecolor="none", alpha=0.9, zorder=7.1))
# lente apuntando al suelo
lente = rot([(SX, SY - 30)], ROT, c)[0]
ax.add_patch(Circle(lente, 6, facecolor=TINTA, edgecolor=CIAN, lw=1.2, zorder=7.2))

# --- CNN en isométrico ------------------------------------------------------
# Cada mapa es un plano vertical visto de lado: el eje horizontal de la imagen
# va en diagonal hacia abajo a la derecha (Q) y el vertical sube recto (B).
Q = np.array([0.62, -0.30])
B = np.array([0.0, 1.0])


def plano(img, origen, lado, cmap=None, borde=CREMA, zorder=10, interp="antialiased"):
    """Dibuja `img` en el paralelogramo origen + u*lado*Q + v*lado*B (u, v en [0, 1])."""
    o = np.asarray(origen, float)
    a, b = Q * lado, B * lado
    tr = Affine2D().from_values(a[0], a[1], b[0], b[1], o[0], o[1]) + ax.transData
    ax.imshow(img, extent=[0, 1, 0, 1], origin="upper", cmap=cmap, transform=tr,
              zorder=zorder, interpolation=interp, vmin=0, vmax=1)
    esquinas = [o, o + a, o + a + b, o + b]
    ax.add_patch(Polygon(esquinas, closed=True, facecolor="none", edgecolor=borde, lw=1.3, zorder=zorder + 0.1))
    return np.array(esquinas)


def caja(centro_base, ancho, alto, fondo, zorder=11):
    """Bloque de convolución: cara frontal rosa, lateral naranja, tapa amarilla."""
    o = np.asarray(centro_base, float)
    a = Q * ancho          # ancho en la dirección del plano
    p = np.array([0.80, 0.42]) * fondo   # profundidad hacia atrás, a lo largo del flujo
    b = B * alto
    frente = [o, o + a, o + a + b, o + b]
    lado = [o + a, o + a + p, o + a + p + b, o + a + b]
    tapa = [o + b, o + a + b, o + a + p + b, o + p + b]
    for poly, col in ((lado, NARANJA), (frente, ROSA), (tapa, AMARILLO)):
        ax.add_patch(Polygon(poly, closed=True, facecolor=col, edgecolor=TINTA, lw=0.8, zorder=zorder))


# El flujo de la red avanza por la recta C0 + s*D, subiendo hacia la derecha.
# Cada elemento se ubica por su centro, así los tamaños pueden cambiar sin
# descuadrar la cadena.
D = np.array([1.0, 0.28])
P0 = np.array([96.0, 246.0])
LADO0 = 172
C0 = P0 + Q * LADO0 / 2 + B * LADO0 / 2


def origen(s, w, h=None):
    """Esquina de una capa ubicada a distancia s sobre el eje de la red."""
    h = w if h is None else h
    return C0 + D * s - Q * w / 2 - B * h / 2


# el barrido del satélite llega al parche de entrada
esq0 = P0 + np.array([[0, 0], Q * LADO0, Q * LADO0 + B * LADO0, B * LADO0])
haz = np.vstack([lente, esq0[3], esq0[2]])
ax.add_patch(Polygon(haz, closed=True, facecolor=CIAN, edgecolor="none", alpha=0.10, zorder=5))
for e in (esq0[3], esq0[2]):
    ax.plot([lente[0], e[0]], [lente[1], e[1]], color=CIAN, lw=0.8, alpha=0.5, zorder=5)

# entrada: el parche real
plano(relave_a, P0, LADO0, zorder=10)
contorno = np.zeros((256, 256, 4))
borde_m = (np.abs(np.diff(mascara_a, axis=0, prepend=0)) + np.abs(np.diff(mascara_a, axis=1, prepend=0))) > 0
contorno[borde_m] = [*matplotlib.colors.to_rgb(AMARILLO), 1.0]
if borde_m.any():
    plano(contorno, P0, LADO0, borde="none", zorder=10.05)
texto_tracking(ax, P0[0], esq0[1][1] - 20, "PARCHE 256×256", 8.5, MONO, CIAN, tracking=1.2,
               zorder=20, alpha=0.9)

# (s, tipo, ancho, profundidad): convoluciones como losas, mapas reales, y al final cubos
z = 11
for s, tipo, w, prof in [(104, "caja", 116, 9), (124, "caja", 106, 9), (168, bordes, 122, 0),
                         (246, "caja", 80, 13), (266, "caja", 72, 13), (306, agua_pool, 88, 0),
                         (372, "caja", 42, 24), (404, "caja", 30, 24)]:
    if isinstance(tipo, str):
        caja(origen(s, w), w, w, prof, zorder=z)
    else:
        es_pool = tipo is agua_pool
        plano(tipo, origen(s, w), w, cmap=IRIS_ROSA if es_pool else IRIS, borde=ROSA if es_pool else LILA,
              zorder=z, interp="nearest" if es_pool else "antialiased")
    z += 1

# --- salida: la herramienta MCP con su confianza y el umbral τ --------------
CX, CY, CW, CH = 462, 478, 182, 112
fin = C0 + D * 404 + np.array([12, 16])
pts = np.linspace(fin, [CX + 70, CY - 4], 7)
ax.scatter(pts[:, 0], pts[:, 1], s=np.linspace(4, 12, len(pts)), c=AMARILLO, alpha=0.9, zorder=19, linewidths=0)
ax.add_patch(FancyBboxPatch((CX, CY), CW, CH, boxstyle="round,pad=0,rounding_size=10",
                            facecolor=TINTA, edgecolor=CIAN, lw=1.3, alpha=0.94, zorder=20))
ax.text(CX + 12, CY + CH - 16, "MCP · clasificar_parche", fontsize=8.6, family=MONO,
        color=CIAN, va="center", zorder=21)
clases = [("relave", 0.86, AMARILLO), ("botadero", 0.07, LILA), ("rajo", 0.04, LILA), ("fondo", 0.03, LILA)]
for i, (nom, p, col) in enumerate(clases):
    y = CY + CH - 38 - i * 18
    ax.text(CX + 12, y, nom, fontsize=8, family=MONO, color=CREMA, va="center", alpha=0.85, zorder=21)
    ax.add_patch(Rectangle((CX + 76, y - 5), 94 * p, 10, facecolor=col, edgecolor="none", zorder=21))
    ax.add_patch(Rectangle((CX + 76, y - 5), 94, 10, facecolor="none", edgecolor=LILA, lw=0.5,
                           alpha=0.4, zorder=21))
tau_x = CX + 76 + 94 * 0.70
ax.plot([tau_x, tau_x], [CY + 8, CY + CH - 26], color=ROSA, lw=1.2, ls=(0, (3, 2)), zorder=22)
ax.text(tau_x + 4, CY + 9, "τ", fontproperties=_fp(MONO, 10), color=ROSA, va="center", zorder=22)

# --- agentes sobre la Tierra (A2A) ------------------------------------------
AG = {"METEORÓLOGO": (150, CIAN), "COORDINADOR": (352, CREMA), "ANALISTA": (560, AMARILLO)}
pos = {n: np.array([x, sobre_tierra(x, 44)]) for n, (x, _) in AG.items()}


def arco(p, q, alto, color, zorder=8, lw=1.4, alpha=0.9):
    """Dibuja una curva con brillo entre dos puntos."""
    t = np.linspace(0, 1, 100)
    m = (p + q) / 2 + np.array([0, alto])
    curva = ((1 - t) ** 2)[:, None] * p + (2 * (1 - t) * t)[:, None] * m + (t ** 2)[:, None] * q
    for w, a in ((lw * 4, alpha * 0.12), (lw, alpha)):
        ax.plot(curva[:, 0], curva[:, 1], color=color, lw=w, alpha=a, zorder=zorder, solid_capstyle="round")


arco(pos["COORDINADOR"], pos["ANALISTA"], 46, ROSA)
arco(pos["COORDINADOR"], pos["METEORÓLOGO"], 46, ROSA)
# la herramienta MCP la llama el analista: puntos desde la tarjeta hasta él
dots = np.linspace([CX + CW - 26, CY - 6], pos["ANALISTA"] + np.array([12, 16]), 16)
ax.scatter(dots[:, 0], dots[:, 1], s=np.linspace(9, 4, len(dots)), c=CIAN, alpha=0.85, zorder=9, linewidths=0)

for nombre, (x, col) in AG.items():
    p = pos[nombre]
    for r, a in ((22, 0.10), (15, 0.18)):
        ax.add_patch(Circle(p, r, facecolor=col, edgecolor="none", alpha=a, zorder=9))
    ax.add_patch(Circle(p, 10.5, facecolor=TINTA, edgecolor=col, lw=1.6, zorder=10))
    for sgn in (-1, 1):
        ax.add_patch(Circle(p + np.array([sgn * 3.6, 1.2]), 1.6, facecolor=col, edgecolor="none", zorder=11))
    texto_tracking(ax, p[0], p[1] - 22, nombre, 7.8, DISPLAY, col, tracking=1.6, ha="center",
                   zorder=12, alpha=0.95)
texto_tracking(ax, pos["COORDINADOR"][0], pos["COORDINADOR"][1] + 44, "A2A", 8.5, MONO, ROSA,
               tracking=2, ha="center", zorder=12)

# el meteorólogo: viento y polvo. Jena Climate no trae precipitación pero sí
# velocidad y ráfaga máxima de viento, y el polvo que el viento levanta de los
# tranques es el cruce real entre los dos especialistas.
mx, my = pos["METEORÓLOGO"] + np.array([-78, 24])
for dy, largo, r in ((10, 40, 6.5), (0, 52, 8.0), (-10, 30, 5.5)):
    y = my + dy
    ang = np.linspace(-np.pi / 2, np.pi * 0.95, 40)
    rizo_x = mx + largo + r * np.cos(ang)
    rizo_y = y + r + r * np.sin(ang)
    ax.plot(np.r_[mx, rizo_x], np.r_[y, rizo_y], color=CREMA, lw=1.8, alpha=0.92, zorder=11,
            solid_capstyle="round")
polvo = np.c_[mx + rng.uniform(4, 60, 14), my + rng.uniform(-16, 16, 14)]
ax.scatter(polvo[:, 0], polvo[:, 1], s=rng.uniform(2, 7, 14), c=AMARILLO, alpha=0.55, zorder=10.5,
           linewidths=0)

# --- tipografía ------------------------------------------------------------
TX, MD = W * 0.585, 56
ANCHO = W - MD - TX
TITULO = "RelaveNet"
TRACK = 0.5
cuerpo_tit = cuerpo_para_ancho(TITULO, TITULAR, 0.94 * ANCHO - TRACK * (len(TITULO) - 1))
texto_tracking(ax, TX - 4, H * 0.775, TITULO, cuerpo_tit, TITULAR, CREMA, tracking=TRACK, zorder=20)
# subrayado iridiscente
grad = np.linspace(0, 1, 256)[None, :]
ax.imshow(grad, extent=[TX, TX + ANCHO, H * 0.665, H * 0.665 + 5], cmap=LinearSegmentedColormap.from_list(
    "barra", [CIAN, LILA, ROSA, AMARILLO]), aspect="auto", zorder=20)

# La bajada va en una sola pieza por línea, sin tracking: en minúsculas el
# kerning propio de la fuente se ve mejor que el espaciado letra a letra.
BAJADA = ("Clasificación de instalaciones mineras", "en 254 mil parches satelitales de Chile")
cuerpo_baj = min(19.0, min(cuerpo_para_ancho(l, LIGERA, ANCHO) for l in BAJADA))
for linea, y, alfa in zip(BAJADA, (H * 0.585, H * 0.525), (1.0, 0.62)):
    ax.text(TX, y, linea, fontproperties=_fp(LIGERA, cuerpo_baj), color=CREMA, alpha=alfa,
            ha="left", va="center", zorder=20)
ax.text(TX, H * 0.435, "CNN CALIBRADA   ·   MCP   ·   A2A", fontproperties=_fp(DISPLAY, 12.5),
        color=AMARILLO, ha="left", va="center", zorder=20)

# muestras reales a la derecha: los otros dos tranques del dataset
for k, (img, x) in enumerate(((relave_b, TX), (relave_c, TX + 104))):
    ax.imshow(img, extent=[x, x + 92, 120, 212], zorder=19, interpolation="antialiased")
    ax.add_patch(Rectangle((x, 120), 92, 92, facecolor="none", edgecolor=CIAN if k == 0 else ROSA,
                           lw=1.2, zorder=19.1))
ax.text(TX + 210, 196, "tranques de relave", fontsize=9, family=MONO, color=CREMA, alpha=0.8, zorder=20)
ax.text(TX + 210, 178, "Chile · LAMES", fontsize=9, family=MONO, color=CREMA, alpha=0.55, zorder=20)
ax.text(TX + 210, 142, "6 clases", fontsize=9, family=MONO, color=AMARILLO, alpha=0.85, zorder=20)
ax.text(TX + 210, 124, "umbral τ · ECE", fontsize=9, family=MONO, color=ROSA, alpha=0.85, zorder=20)

# pie
ax.add_patch(Rectangle((0, 0), W, H * 0.072, facecolor=TINTA, edgecolor="none", zorder=21))
ax.plot([0, W], [H * 0.072, H * 0.072], color=LILA, lw=0.8, alpha=0.5, zorder=21)
texto_tracking(ax, 56, H * 0.036, "CRISTOPHER ANGULO AHUMADA", 12, DISPLAY, CREMA, tracking=2.8, zorder=22)
ax.text(W - MD, H * 0.036, "Lab 3 · Opción C · LAMES (CC BY 4.0)", color=AMARILLO, fontsize=10,
        family=MONO, ha="right", va="center", zorder=22, alpha=0.8)

SALIDA = AQUI / "banner.png"
fig.savefig(SALIDA, dpi=DPI, facecolor=NOCHE, pad_inches=0)
plt.close(fig)
print(f"banner generado: {SALIDA}  ({SALIDA.stat().st_size / 1024:.0f} KB)")
