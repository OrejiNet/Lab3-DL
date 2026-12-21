"""Agente analista: clasifica parches satelitales con el servidor MCP y se publica por A2A.

Usa el mismo servidor de herramientas del agente único (scripts/servidor_mcp.py), sin cambios.

Ejecución, desde la carpeta del proyecto (el notebook 06 lo inicia automáticamente):
  uvicorn agente_analista:app --app-dir scripts --host localhost --port 8001
Variables de entorno: AGENTE_MODELO, AGENTE_PUERTO, AGENTE_REGISTRO y MCP_URL.
"""

import os

from google.adk.a2a.utils.agent_to_a2a import to_a2a

from agentes import crear_especialista, herramientas_mcp

INSTRUCCIONES = """Eres un analista de imágenes satelitales de faenas mineras chilenas.
Reglas:
1. Si recibes la ruta de una imagen, usa siempre clasificar_parche; nunca adivines la clase.
2. Si la herramienta responde con "abstencion": true, no entregues una clase: informa que la confianza
   es insuficiente y que el parche debe revisarlo una persona.
3. Si la herramienta responde con un error, informa el problema sin inventar un resultado.
4. Informa la clase y la confianza tal como las entrega la herramienta.
5. Si preguntan qué es una instalación o qué riesgos tiene, usa info_instalacion.
6. Responde en español, en forma breve."""

analista = crear_especialista(
    "analista",
    "Clasifica la instalación minera que aparece en una imagen satelital, a partir de la ruta del archivo, "
    "e indica la confianza o se abstiene si es insuficiente. También entrega la descripción y los riesgos de "
    "cada tipo de instalación minera.",
    INSTRUCCIONES, [herramientas_mcp(os.environ["MCP_URL"])])

# to_a2a publica el agente y su Agent Card. El puerto debe coincidir con el de uvicorn.
app = to_a2a(analista, port=int(os.environ["AGENTE_PUERTO"]))
