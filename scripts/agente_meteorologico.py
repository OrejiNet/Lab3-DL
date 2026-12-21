"""Agente meteorólogo: pronostica temperatura y viento con los modelos propios y se publica por A2A.

Ejecución, desde la carpeta del proyecto (el notebook 06 lo inicia automáticamente):
  uvicorn agente_meteorologico:app --app-dir scripts --host localhost --port 8002
Variables de entorno: AGENTE_MODELO, AGENTE_PUERTO, AGENTE_REGISTRO, METEO_ARTEFACTOS y METEO_METODO.
"""

import os

from google.adk.a2a.utils.agent_to_a2a import to_a2a

from agentes import crear_especialista
from pronostico import pronosticar_tiempo

INSTRUCCIONES = """Eres un meteorólogo que pronostica para una estación meteorológica de Jena, Alemania.
Reglas:
1. Para cualquier pregunta sobre temperatura o viento usa siempre pronosticar_tiempo; nunca inventes valores.
2. Si la herramienta responde con un error, infórmalo sin inventar un pronóstico.
3. Informa la temperatura mínima y máxima, el viento máximo con su hora, y si puede levantar polvo, tal como
   los entrega la herramienta.
4. Indica que el pronóstico corresponde a la estación de Jena.
5. Responde en español, en forma breve."""

meteorologo = crear_especialista(
    "meteorologo",
    "Pronostica la temperatura y el viento de las próximas 1 a 24 horas desde una fecha y hora indicadas, y "
    "señala si el viento puede levantar polvo.",
    INSTRUCCIONES, [pronosticar_tiempo])

app = to_a2a(meteorologo, port=int(os.environ["AGENTE_PUERTO"]))
