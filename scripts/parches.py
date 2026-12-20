"""Lectura y transformación de los parches.

Está en un archivo aparte porque los procesos que cargan imágenes en paralelo no
pueden usar, en Windows, clases definidas dentro del notebook.
"""

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

GIROS = [None, Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180, Image.Transpose.ROTATE_270]


class DatosParches(Dataset):
    """Lee cada imagen del disco solo cuando se necesita (carga perezosa)."""

    def __init__(self, rutas, etiquetas, transformacion):
        self.rutas = list(rutas)
        self.etiquetas = np.asarray(etiquetas, dtype=np.int64)
        self.transformacion = transformacion

    def __len__(self):
        return len(self.rutas)

    def __getitem__(self, i):
        with Image.open(self.rutas[i]) as img:
            img = img.convert("RGB")
        return self.transformacion(img), int(self.etiquetas[i])


def giro_recto(img):
    """Gira la imagen 0°, 90°, 180° o 270°, al azar."""
    giro = GIROS[int(torch.randint(4, ()))]
    return img if giro is None else img.transpose(giro)


def aumentacion(lado, area_minima, color=0.2):
    """Cambios aleatorios que se aplican solo al entrenamiento."""
    return T.Compose([
        T.RandomResizedCrop(lado, scale=(area_minima, 1.0), ratio=(0.95, 1.05), antialias=True),
        T.RandomHorizontalFlip(),
        T.Lambda(giro_recto),
        T.ColorJitter(brightness=color, contrast=color, saturation=color, hue=color / 10),
    ])


def a_tensor(media, desviacion):
    """Convierte la imagen en tensor y la normaliza."""
    return T.Compose([T.ToTensor(), T.Normalize(media, desviacion)])


def preparar_entrenamiento(lado, area_minima, media, desviacion):
    """Transformación completa para entrenar."""
    return T.Compose([aumentacion(lado, area_minima), a_tensor(media, desviacion)])


def preparar_evaluacion(lado, media, desviacion):
    """Transformación para validación y prueba: sin cambios aleatorios ni recorte."""
    return T.Compose([T.Resize((lado, lado), antialias=True), a_tensor(media, desviacion)])
