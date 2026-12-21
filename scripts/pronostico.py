"""Pronóstico de temperatura y viento con los modelos entrenados en el notebook 05.

La función pronosticar_tiempo es la herramienta del agente meteorólogo. Se guarda en un archivo
aparte para que la usen tanto ese agente como el agente único con el que se compara el sistema.

Se configura con variables de entorno:
  METEO_ARTEFACTOS  carpeta con los modelos, metadata.json y serie_prueba.csv
  METEO_METODO      "modelo" usa las redes entrenadas; "estacional", la línea base del código inicial
"""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

CARPETA = Path(os.environ.get("METEO_ARTEFACTOS", "artefactos/meteorologo"))
METODO = os.environ.get("METEO_METODO", "modelo")
META = json.loads((CARPETA / "metadata.json").read_text(encoding="utf-8"))
SERIE = pd.read_csv(CARPETA / "serie_prueba.csv", index_col=0, parse_dates=True)
MEDIA = np.array(META["escalador"]["media"])
DESVIACION = np.array(META["escalador"]["desviacion"])
TEMPERATURA, VIENTO = "T (degC)", "wv (m/s)"
# Primer valor de cada grado de Beaufort, en m/s. Desde el grado 4 el viento levanta polvo.
BEAUFORT = [0.0, 0.3, 1.6, 3.4, 5.5, 8.0, 10.8, 13.9]
LIMITE_POLVO = BEAUFORT[4]


class RNNForecaster(nn.Module):
    """La misma red recurrente del notebook 05; los nombres rnn y head deben coincidir con los pesos."""

    def __init__(self, n_features, horizon, cell, hidden, num_layers):  # pylint: disable=too-many-arguments,too-many-positional-arguments
        super().__init__()
        clase = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}[cell]
        self.rnn = clase(n_features, hidden, num_layers=num_layers, batch_first=True)
        self.head = nn.Linear(hidden, horizon)

    def forward(self, ventana):
        """Lee la ventana hora por hora y pronostica las 24 siguientes con el último estado."""
        salida, _ = self.rnn(ventana)
        return self.head(salida[:, -1])


def cargar_modelos():
    """Carga las dos redes guardadas, una para la temperatura y otra para el viento."""
    modelos = {}
    for variable, datos in META["modelos"].items():
        modelo = RNNForecaster(**datos["argumentos"])
        modelo.load_state_dict(torch.load(CARPETA / datos["archivo"], map_location="cpu"))
        modelos[variable] = modelo.eval()
    return modelos


MODELOS = cargar_modelos()


def pronosticar_serie(historia, metodo=METODO):
    """Pronostica las 24 horas siguientes a la historia, que contiene las 72 horas anteriores."""
    if metodo == "estacional":
        # Línea base del código inicial: repite el último día observado.
        return {variable: historia[variable].to_numpy()[-24:] for variable in MODELOS}
    # Se aplica la misma estandarización del entrenamiento y luego se deshace en el resultado.
    ventana = (historia[META["variables"]].to_numpy() - MEDIA) / DESVIACION
    entrada = torch.as_tensor(ventana, dtype=torch.float32).unsqueeze(0)
    salida = {}
    with torch.no_grad():
        for variable, modelo in MODELOS.items():
            i = META["variables"].index(variable)
            salida[variable] = modelo(entrada)[0].numpy() * DESVIACION[i] + MEDIA[i]
    return salida


def grado_beaufort(velocidad):
    """Grado de la escala de Beaufort: cuántos límites alcanza la velocidad, sin contar el primero."""
    return int(np.searchsorted(BEAUFORT, velocidad, side="right")) - 1


def leer_historia(inicio):
    """Devuelve las 72 horas que terminan en `inicio`, o None si faltan mediciones."""
    historia = SERIE.loc[:inicio].tail(META["L"])
    completa = (len(historia) == META["L"] and historia.index[-1] == inicio
                and historia.index[-1] - historia.index[0] == pd.Timedelta(hours=META["L"] - 1))
    return historia if completa else None


def pronosticar_tiempo(inicio: str, horas: int = 24) -> dict:
    """Pronostica la temperatura y el viento en la estación meteorológica de Jena, Alemania.

    Recibe en `inicio` la fecha y hora desde la que se pronostica, con el formato AAAA-MM-DD HH:MM
    (por ejemplo, 2016-07-14 08:00), y en `horas` cuántas horas siguientes se quieren, de 1 a 24.
    Devuelve la temperatura mínima y máxima en °C, el viento máximo en m/s con su grado en la escala de
    Beaufort, y si ese viento alcanza para levantar polvo de una superficie seca.
    """
    try:
        momento = pd.Timestamp(inicio).floor("h")
        horas = int(horas)
    except (ValueError, TypeError):
        return {"error": f"No se entiende la fecha «{inicio}»; use el formato AAAA-MM-DD HH:MM."}
    if not 1 <= horas <= META["H"]:
        return {"error": f"El modelo pronostica entre 1 y {META['H']} horas; se pidieron {horas}."}
    historia = leer_historia(momento)
    if historia is None:
        primera = SERIE.index[META["L"] - 1]
        return {"error": f"No hay 72 horas de mediciones antes de {momento}. Hay datos para pronosticar "
                         f"entre {primera} y {SERIE.index[-1]}."}
    pronostico = {variable: valores[:horas] for variable, valores in pronosticar_serie(historia).items()}
    temperatura, viento = pronostico[TEMPERATURA], pronostico[VIENTO]
    # El límite de polvo se compara con el valor redondeado, que es el que se informa.
    viento_maximo = round(float(viento.max()), 1)
    hora_viento = momento + pd.Timedelta(hours=int(viento.argmax()) + 1)
    return {"estacion": "Jena, Alemania", "desde": str(momento), "horas": horas,
            "temperatura_minima_C": round(float(temperatura.min()), 1),
            "temperatura_maxima_C": round(float(temperatura.max()), 1),
            "viento_maximo_m_s": viento_maximo, "hora_viento_maximo": str(hora_viento),
            "grado_beaufort": grado_beaufort(viento_maximo),
            "puede_levantar_polvo": viento_maximo >= LIMITE_POLVO,
            "metodo": "red recurrente entrenada con Jena Climate" if METODO == "modelo" else
                      "línea base estacional (repite el día anterior)"}
