"""Funciones comunes de los agentes: servicios en segundo plano, creación, ejecución y trazas.

Las usan el notebook 06 y los programas de los especialistas. Provienen del notebook 04, con dos
agregados: los especialistas registran cada llamada a su LLM y a sus herramientas en un archivo, y
ejecutar_agente lee ese registro para sumar su trabajo al del coordinador.
"""

import contextlib
import json
import os
import re
import socket
import subprocess
import time
from pathlib import Path

import ollama
from google.adk import Agent
from google.adk.models.lite_llm import LiteLlm
from google.adk.runners import InMemoryRunner
from google.adk.tools.mcp_tool import McpToolset
from google.adk.tools.mcp_tool.mcp_session_manager import StreamableHTTPConnectionParams
from google.genai import types

SERVICIOS = {}


# ---- Servicios ----

def puerto_ocupado(puerto):
    """Indica si algún proceso ya escucha en el puerto."""
    with contextlib.suppress(OSError), socket.create_connection(("127.0.0.1", puerto), timeout=1):
        return True
    return False


def detener_servicio(nombre):
    """Detiene un servicio iniciado con iniciar_servicio, si está activo."""
    proceso = SERVICIOS.pop(nombre, None)
    if proceso is not None and proceso.poll() is None:
        proceso.terminate()
        with contextlib.suppress(subprocess.TimeoutExpired):
            proceso.wait(timeout=10)


def iniciar_servicio(nombre, comando, puerto, entorno, registro):
    """Inicia un programa en segundo plano y espera a que escuche en su puerto.

    La salida del programa queda en el archivo `registro`. Si el programa termina antes de abrir el
    puerto, se muestra el final de ese archivo para ver el error.
    """
    detener_servicio(nombre)
    # En Windows, el puerto puede tardar unos segundos en liberarse después de detener un servicio.
    limite = time.time() + 20
    while puerto_ocupado(puerto) and time.time() < limite:
        time.sleep(0.5)
    if puerto_ocupado(puerto):
        raise RuntimeError(f"El puerto {puerto} está ocupado, quizás por una ejecución anterior.")
    with open(registro, "w", encoding="utf-8") as salida:
        # El proceso sigue activo después de esta función, por lo que no se abre con with.
        proceso = subprocess.Popen(comando, env={**os.environ, **entorno},  # pylint: disable=consider-using-with
                                   stdout=salida, stderr=subprocess.STDOUT)
    SERVICIOS[nombre] = proceso
    limite = time.time() + 120
    while time.time() < limite and proceso.poll() is None:
        if puerto_ocupado(puerto):
            return
        time.sleep(0.5)
    print(Path(registro).read_text(encoding="utf-8")[-3000:])
    raise RuntimeError(f"El servicio {nombre} no se inició; el registro se muestra arriba.")


def preparar_ollama():
    """Verifica que el LLM esté descargado en Ollama y lo deja cargado en memoria por 60 minutos.

    La primera carga tarda varios segundos; se hace antes para que no se sume a la primera consulta.
    """
    # El LLM se indica como «proveedor/modelo»; Ollama solo necesita la segunda parte.
    modelo = os.environ["AGENTE_MODELO"].split("/", 1)[1]
    cliente = ollama.Client(host=os.environ["OLLAMA_API_BASE"])
    if modelo not in [m.model for m in cliente.list().models]:
        raise RuntimeError(f"Falta el modelo {modelo}. Descárguelo con: ollama pull {modelo}")
    cliente.generate(model=modelo, prompt="Hola", keep_alive="60m", options={"num_predict": 1})


# ---- Creación de agentes ----

def crear_agente(nombre, instrucciones, herramientas=(), **opciones):
    """Crea un agente ADK con el LLM indicado en la variable de entorno AGENTE_MODELO.

    Con temperatura 0, el LLM elige siempre la palabra más probable, lo que reduce la variación.
    """
    return Agent(name=nombre, model=LiteLlm(model=os.environ["AGENTE_MODELO"], num_retries=3),
                 instruction=instrucciones, tools=list(herramientas),
                 generate_content_config=types.GenerateContentConfig(temperature=0), **opciones)


def herramientas_mcp(url):
    """Conjunto de herramientas que publica un servidor MCP."""
    return McpToolset(connection_params=StreamableHTTPConnectionParams(url=url, timeout=60))


def contenido(respuesta):
    """Extrae el resultado de una herramienta. Las de MCP lo entregan como texto en formato JSON."""
    if isinstance(respuesta, dict) and "content" in respuesta:
        texto = "\n".join(c.get("text", "") for c in respuesta["content"] if isinstance(c, dict))
        with contextlib.suppress(json.JSONDecodeError):
            return json.loads(texto)
        return texto
    if isinstance(respuesta, dict) and set(respuesta) == {"result"}:
        return respuesta["result"]
    return respuesta


def anotar(**datos):
    """Agrega una línea al registro de los especialistas, en la ruta de la variable AGENTE_REGISTRO."""
    with open(os.environ["AGENTE_REGISTRO"], "a", encoding="utf-8") as archivo:
        archivo.write(json.dumps({"hora": time.time(), **datos}, ensure_ascii=False, default=str) + "\n")


def crear_especialista(nombre, descripcion, instrucciones, herramientas):
    """Crea un agente que registra cada respuesta de su LLM y cada resultado de sus herramientas.

    ADK permite entregar funciones que se ejecutan después de cada paso (callbacks). Al devolver None,
    el paso sigue su curso sin cambios. Los parámetros llevan los nombres que exige ADK.
    """
    def tras_llm(callback_context, llm_response):  # pylint: disable=unused-argument
        """Registra los tokens de una llamada al LLM."""
        if llm_response.usage_metadata:
            anotar(agente=nombre, tipo="llm", tokens=llm_response.usage_metadata.total_token_count or 0)

    def tras_herramienta(tool, args, tool_context, tool_response):  # pylint: disable=unused-argument
        """Registra una llamada a una herramienta y lo que devolvió."""
        anotar(agente=nombre, tipo="herramienta", herramienta=tool.name, argumentos=args,
               resultado=contenido(tool_response))

    return crear_agente(nombre, instrucciones, herramientas, description=descripcion,
                        after_model_callback=tras_llm, after_tool_callback=tras_herramienta)


# ---- Ejecución y trazas ----

def json_final(texto):
    """Devuelve el último objeto JSON del texto: la línea final que exigen las instrucciones."""
    for candidato in reversed(re.findall(r"\{[^{}]*\}", texto or "")):
        with contextlib.suppress(json.JSONDecodeError):
            return json.loads(candidato)
    return None


async def nombres_herramientas(agente):
    """Nombres de las herramientas disponibles, vengan de un servidor MCP o de otro agente."""
    nombres = set()
    for herramienta in agente.tools:
        if isinstance(herramienta, McpToolset):
            nombres |= {h.name for h in await herramienta.get_tools()}
        else:
            # Una función de Python tiene __name__; un agente usado como herramienta, name.
            nombres.add(getattr(herramienta, "name", None) or herramienta.__name__)
    return nombres


def leer_registro(ruta, desde=0):
    """Devuelve los pasos anotados por los especialistas a partir de la línea `desde`."""
    lineas = Path(ruta).read_text(encoding="utf-8").splitlines() if Path(ruta).exists() else []
    return [json.loads(linea) for linea in lineas[desde:]]


def leer_evento(evento, segundos, validas):
    """Convierte un evento de ADK en pasos de la traza: llamadas, resultados y textos del LLM."""
    pasos = []
    for parte in (evento.content.parts if evento.content else None) or []:
        if parte.function_call:
            pasos.append({"tipo": "llamada", "s": segundos, "herramienta": parte.function_call.name,
                          "valida": parte.function_call.name in validas,
                          "argumentos": dict(parte.function_call.args or {})})
        elif parte.function_response:
            pasos.append({"tipo": "resultado", "s": segundos, "herramienta": parte.function_response.name,
                          "resultado": contenido(parte.function_response.response or {})})
        elif parte.text and not parte.thought:
            pasos.append({"tipo": "texto", "s": segundos, "texto": parte.text.strip()})
    return pasos


async def ejecutar_agente(agente, mensaje, registro=None):  # pylint: disable=too-many-locals
    """Envía un mensaje al agente y devuelve su respuesta, la traza, los tokens y la latencia.

    `registro` es el archivo en que los especialistas anotan su trabajo. Lo que se agrega durante la
    consulta corresponde a ella, porque las consultas se ejecutan de a una.
    """
    validas = await nombres_herramientas(agente)
    ejecutor = InMemoryRunner(agent=agente, app_name=agente.name)
    sesion = await ejecutor.session_service.create_session(app_name=agente.name, user_id="usuario")
    entrada = types.Content(role="user", parts=[types.Part(text=mensaje)])
    previas = len(leer_registro(registro)) if registro else 0
    traza, tokens, llamadas_llm, respuesta, inicio = [], 0, 0, "", time.time()
    try:
        async for evento in ejecutor.run_async(user_id="usuario", session_id=sesion.id, new_message=entrada):
            traza += leer_evento(evento, round(time.time() - inicio, 1), validas)
            if evento.usage_metadata:
                llamadas_llm += 1
                tokens += evento.usage_metadata.total_token_count or 0
            if evento.is_final_response() and evento.content:
                respuesta = "".join(p.text or "" for p in evento.content.parts if not p.thought) or respuesta
    except Exception as error:  # pylint: disable=broad-exception-caught
        # Un error en una tarea no debe detener la evaluación de las demás.
        respuesta = f"(error al ejecutar el agente: {type(error).__name__}: {error})"
    latencia = round(time.time() - inicio, 1)
    interno = leer_registro(registro, previas) if registro else []
    for paso in interno:
        paso["s"] = round(paso.pop("hora") - inicio, 1)
    llamadas = [paso for paso in traza if paso["tipo"] == "llamada"]
    de_llm = [paso for paso in interno if paso["tipo"] == "llm"]
    return {"respuesta": respuesta.strip(), "final": json_final(respuesta),
            "herramientas": [paso["herramienta"] for paso in llamadas if paso["valida"]],
            "llamadas_invalidas": sum(not paso["valida"] for paso in llamadas),
            "traza": traza, "especialistas": interno, "tokens": tokens, "llamadas_llm": llamadas_llm,
            "tokens_especialistas": sum(paso["tokens"] for paso in de_llm),
            "llamadas_llm_especialistas": len(de_llm), "latencia": latencia}


def mostrar_traza(resultado, largo=420):
    """Imprime en orden los pasos del agente y, con más sangría, los de los especialistas."""
    def breve(valor):
        """Texto de un valor, recortado para que la traza se pueda leer."""
        texto = valor if isinstance(valor, str) else json.dumps(valor, ensure_ascii=False)
        return " ".join(texto.split())[:largo]

    pasos = resultado["traza"] + [p for p in resultado["especialistas"] if p["tipo"] == "herramienta"]
    for paso in sorted(pasos, key=lambda p: p["s"]):
        marca = f"[{paso['s']:5.1f} s]"
        if paso["tipo"] == "llamada":
            nota = "" if paso["valida"] else " (no existe)"
            print(f"{marca} pide {paso['herramienta']}{nota}: {breve(paso['argumentos'])}")
        elif paso["tipo"] == "herramienta":
            print(f"{marca}       {paso['agente']} usa {paso['herramienta']}: {breve(paso['argumentos'])}")
            print(f"{' ' * 9}       y obtiene: {breve(paso['resultado'])}")
        elif paso["tipo"] == "resultado":
            print(f"{marca} {paso['herramienta']} responde: {breve(paso['resultado'])}")
        else:
            print(f"{marca} respuesta final:\n{paso['texto']}")
    print(f"--- {resultado['latencia']} s | tokens: {resultado['tokens']} propios y "
          f"{resultado['tokens_especialistas']} de los especialistas | llamadas al LLM: "
          f"{resultado['llamadas_llm']} propias y {resultado['llamadas_llm_especialistas']} de los especialistas")
