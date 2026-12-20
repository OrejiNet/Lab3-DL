"""Lectura y transformación de los parches.

Está en un archivo aparte porque los procesos que cargan imágenes en paralelo no
pueden usar, en Windows, clases definidas dentro del notebook.
"""

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

# Giros posibles; None deja la imagen como está.
GIROS = [None, Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180, Image.Transpose.ROTATE_270]


class DatosParches(Dataset):
    """Lee cada imagen del disco solo cuando se necesita (carga perezosa)."""

    def __init__(self, rutas, etiquetas, transformacion):
        """Guarda las rutas y las etiquetas. En este punto todavía no se lee ninguna imagen."""
        self.rutas = list(rutas)
        self.etiquetas = np.asarray(etiquetas, dtype=np.int64)
        self.transformacion = transformacion

    def __len__(self):
        """Cantidad de parches del conjunto."""
        return len(self.rutas)

    def __getitem__(self, i):
        """Lee, transforma y entrega el parche número `i` junto con su etiqueta."""
        with Image.open(self.rutas[i]) as img:
            img = img.convert("RGB")
        return self.transformacion(img), int(self.etiquetas[i])


def giro_recto(img):
    """Gira la imagen 0°, 90°, 180° o 270°, al azar."""
    # torch.randint sortea un número entre 0 y 3.
    giro = GIROS[int(torch.randint(4, ()))]
    return img if giro is None else img.transpose(giro)


def aumentacion(lado, area_minima, color=0.2):
    """Reúne los cambios al azar que se aplican a las imágenes de entrenamiento.

    `area_minima` es la parte del parche que conserva el recorte como mínimo, y `color` indica
    cuánto pueden variar el brillo, el contraste y la saturación: con 0.2, hasta un 20 %.
    """
    return T.Compose([
        # Recorta una parte al azar y la lleva al tamaño de entrada de la red. ratio mantiene el
        # recorte casi cuadrado, para no deformar la imagen.
        T.RandomResizedCrop(lado, scale=(area_minima, 1.0), ratio=(0.95, 1.05), antialias=True),
        # Refleja la imagen de izquierda a derecha en la mitad de los casos. Combinado con los
        # giros, también cubre el volteo vertical.
        T.RandomHorizontalFlip(),
        T.Lambda(giro_recto),
        T.ColorJitter(brightness=color, contrast=color, saturation=color, hue=color / 10),
    ])


def a_tensor(media, desviacion):
    """Convierte la imagen en un tensor y normaliza sus colores.

    Normalizar es restar la media y dividir por la desviación, canal por canal.
    """
    return T.Compose([T.ToTensor(), T.Normalize(media, desviacion)])


def preparar_entrenamiento(lado, area_minima, media, desviacion):
    """Une los cambios al azar y la conversión a tensor, para entrenar."""
    return T.Compose([aumentacion(lado, area_minima), a_tensor(media, desviacion)])


def preparar_evaluacion(lado, media, desviacion):
    """Prepara las imágenes de validación y prueba: solo cambia el tamaño, sin azar ni recorte."""
    return T.Compose([T.Resize((lado, lado), antialias=True), a_tensor(media, desviacion)])
