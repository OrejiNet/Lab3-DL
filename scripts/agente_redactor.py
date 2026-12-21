"""Agente redactor: escribe informes técnicos sobre riesgo de polvo. Usa LangGraph y se publica por A2A.

A diferencia de los otros agentes, no usa Google ADK. Sus pasos forman un grafo definido en el código:

  extraer -> redactar -> verificar -> entregar
                 ^            |
                 +-- errores -+   (hasta MAX_CORRECCIONES veces)

El LLM participa en extraer y redactar. Verificar es código común: compara el informe con los datos y,
si encuentra errores, lo devuelve para que se corrija.

Ejecución, desde la carpeta del proyecto (el notebook 06 lo inicia automáticamente):
  uvicorn agente_redactor:app --app-dir scripts --host localhost --port 8003
Variables de entorno: AGENTE_MODELO, OLLAMA_API_BASE, AGENTE_PUERTO y AGENTE_REGISTRO.
"""

import json
import os
import re
import time
from typing import TypedDict

import litellm
from a2a.helpers import new_text_message
from a2a.server.agent_execution import AgentExecutor
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import create_agent_card_routes, create_jsonrpc_routes
from a2a.server.tasks import InMemoryTaskStore
from a2a.types import AgentCapabilities, AgentCard, AgentInterface, AgentSkill, Role
from langgraph.graph import END, START, StateGraph
from starlette.applications import Starlette

MAX_CORRECCIONES = 2
# Desde esta velocidad, en m/s, el viento levanta polvo (grado 4 de Beaufort), igual que en pronostico.py.
LIMITE_POLVO = 5.5
CLASES = ["Botadero de estéril", "Rajo abierto", "Tranque de relaves", "Lixiviación en pilas",
          "Instalaciones de faena", "Fondo"]
SECCIONES = ["## Instalación", "## Pronóstico", "## Conclusión", "## Limitaciones"]
# Las tres conclusiones posibles, escritas siempre igual para que el código pueda reconocerlas.
PUEDE, NO_PUEDE, INDETERMINADO = ("Puede levantarse polvo", "No se espera levantamiento de polvo",
                                  "No es posible determinar el riesgo de polvo")


# ---- Verificación: código común, sin LLM ----

def conclusion_esperada(datos):
    """Conclusión que corresponde a los datos: si falta la clase o el viento, el riesgo no se puede determinar."""
    if datos["clase"] is None or datos["viento_maximo"] is None:
        return INDETERMINADO
    return PUEDE if datos["viento_maximo"] >= LIMITE_POLVO else NO_PUEDE


def numeros(texto):
    """Conjunto de números del texto; acepta coma o punto decimal."""
    return {float(n.replace(",", ".")) for n in re.findall(r"\d+(?:[.,]\d+)?", texto)}


def contiene_valor(texto, valor):
    """Indica si el texto incluye el valor, escrito como fracción o como porcentaje. No considera el signo."""
    return any(abs(n - abs(v)) < 0.0051 for n in numeros(texto) for v in (valor, 100 * valor))


def mediciones_omitidas(texto, valores):
    """Valores que no aparecen en el texto. Cada número del texto se usa una sola vez.

    Así, si la temperatura mínima y el viento valen 5.5, el texto debe tener dos veces ese número. Solo cuentan
    los números con decimales o seguidos de su unidad, para no confundirlos con las fechas y las horas.
    """
    presentes = [float(n.replace(",", ".")) for n in re.findall(r"\d+[.,]\d+|\d+(?=\s*(?:°|m/s))", texto)]
    omitidos = []
    for valor in valores:
        # next entrega el primer número que coincide, o None si no hay ninguno.
        igual = next((n for n in presentes if abs(n - abs(valor)) < 0.051), None)
        if igual is None:
            omitidos.append(valor)
        else:
            presentes.remove(igual)
    return omitidos


def seccion(informe, titulo):
    """Texto de una sección del informe, sin su título; vacío si la sección no existe."""
    _, encontrado, resto = informe.partition(titulo)
    return resto.split("\n## ")[0].strip() if encontrado else ""


def revisar_informe(informe, datos, mensaje):
    """Compara el informe con los datos y devuelve la lista de errores, escrita para que el LLM los corrija."""
    faltan = [titulo for titulo in SECCIONES if titulo not in informe]
    if faltan:
        return [f"Faltan las secciones: {', '.join(faltan)}."]
    instalacion, conclusion = seccion(informe, SECCIONES[0]), seccion(informe, SECCIONES[2])
    limitaciones, errores = seccion(informe, SECCIONES[3]).lower(), []
    if datos["clase"] is None:
        nombradas = [clase for clase in CLASES[:5] if clase.lower() in informe.lower()]
        if nombradas:
            errores.append(f"La instalación no fue identificada: no menciones {', '.join(nombradas)}.")
        if datos["confianza"] is None and not re.search("archivo|ruta|imagen", instalacion.lower()):
            errores.append("La imagen no se pudo analizar: explica el problema en la sección Instalación.")
        if datos["confianza"] is not None and "persona" not in informe.lower():
            errores.append("Indica que el parche debe revisarlo una persona.")
    elif datos["clase"].lower() not in instalacion.lower():
        errores.append(f"La sección Instalación debe indicar la clase {datos['clase']}.")
    if datos["confianza"] is not None and not contiene_valor(instalacion, datos["confianza"]):
        errores.append(f"La sección Instalación debe indicar la confianza {datos['confianza']}.")
    # Mediciones que recibió el redactor, con su unidad. Las que faltan en el mensaje no se exigen.
    unidades = {"temperatura_minima": "°C", "temperatura_maxima": "°C", "viento_maximo": "m/s"}
    recibidas = {campo: datos[campo] for campo in unidades if datos[campo] is not None}
    if mediciones_omitidas(seccion(informe, SECCIONES[1]), recibidas.values()):
        detalle = ", ".join(f"{campo.replace('_', ' ')} de {valor} {unidades[campo]}"
                            for campo, valor in recibidas.items())
        errores.append(f"La sección Pronóstico debe indicar todos estos valores: {detalle}.")
    esperada = conclusion_esperada(datos)
    if not conclusion.startswith(esperada):
        errores.append(f"La sección Conclusión debe comenzar con la frase exacta «{esperada}».")
    if recibidas and "jena" not in limitaciones:
        errores.append("En Limitaciones, aclara que el pronóstico es de la estación de Jena, Alemania, "
                       "y no de la faena.")
    if esperada == PUEDE and "seca" not in limitaciones:
        errores.append("En Limitaciones, aclara que el polvo depende de que la superficie esté seca.")
    ajenos = [n for n in numeros(informe) if not contiene_valor(mensaje, n) and not contiene_valor(mensaje, n / 100)]
    if ajenos:
        errores.append(f"Elimina estos números, que no están en los datos recibidos: {ajenos}.")
    return errores


# ---- Llamadas al LLM y registro ----

def anotar(**datos):
    """Agrega una línea al registro de los especialistas, igual que los agentes construidos con ADK."""
    with open(os.environ["AGENTE_REGISTRO"], "a", encoding="utf-8") as archivo:
        archivo.write(json.dumps({"hora": time.time(), "agente": "redactor", **datos}, ensure_ascii=False) + "\n")


async def consultar_llm(instrucciones, mensaje, **opciones):
    """Llama al LLM con LiteLLM, registra sus tokens y devuelve el texto."""
    respuesta = await litellm.acompletion(
        model=os.environ["AGENTE_MODELO"], api_base=os.environ["OLLAMA_API_BASE"], temperature=0, num_retries=3,
        messages=[{"role": "system", "content": instrucciones}, {"role": "user", "content": mensaje}], **opciones)
    anotar(tipo="llm", tokens=respuesta.usage.total_tokens)
    return respuesta.choices[0].message.content


# ---- Pasos del grafo ----

class Estado(TypedDict, total=False):
    """Información que se transmite de un paso a otro. Cada paso devuelve solo los campos que cambia."""
    mensaje: str
    datos: dict
    informe: str
    errores: list
    versiones: list


def opcional(tipo, **restricciones):
    """Campo del esquema que puede quedar vacío (null) si el dato no aparece en el mensaje."""
    return {"anyOf": [{"type": tipo, **restricciones}, {"type": "null"}]}


# Forma que debe tener la respuesta de extraer. Ollama obliga al LLM a cumplirla: la clase solo puede ser
# una de la lista o null, y los valores solo pueden ser números.
ESQUEMA = {"type": "object", "properties": {
    "clase": opcional("string", enum=CLASES), "confianza": opcional("number"),
    "temperatura_minima": opcional("number"), "temperatura_maxima": opcional("number"),
    "viento_maximo": opcional("number")},
    "required": ["clase", "confianza", "temperatura_minima", "temperatura_maxima", "viento_maximo"]}

INSTRUCCIONES_EXTRAER = """Extrae los datos que aparecen en el mensaje, sin interpretarlos ni completarlos.
- clase: la instalación que el analista identificó. Usa null si la confianza fue insuficiente o hubo un error.
- confianza: la confianza del analista, como número entre 0 y 1. Usa null si no aparece.
- temperatura_minima y temperatura_maxima: las pronosticadas, en °C. Usa null si no hay pronóstico.
- viento_maximo: el viento máximo pronosticado, en m/s. Usa null si no hay pronóstico."""

INSTRUCCIONES_REDACTAR = f"""Eres un redactor de informes técnicos sobre faenas mineras. Escribe un informe breve en
español a partir del mensaje, que contiene la consulta y las respuestas de un analista y de un meteorólogo.
Usa exactamente estos cuatro títulos, en este orden, y no agregues otros:
## Instalación
La clase y la confianza que informó el analista. Si la confianza fue insuficiente, no nombres ninguna clase:
indica la confianza y que el parche debe revisarlo una persona. Si hubo un problema con la imagen, explícalo.
## Pronóstico
El periodo, la temperatura mínima, la temperatura máxima y el viento máximo en m/s. Si no hay pronóstico, explica el motivo.
## Conclusión
Comienza con una de estas frases exactas: «{PUEDE}», «{NO_PUEDE}» o «{INDETERMINADO}».
Usa la tercera si la instalación no fue identificada o si no hay pronóstico. Luego justifica en una oración.
## Limitaciones
Si hay pronóstico, aclara que corresponde a la estación de Jena, Alemania, y no a la faena. Si puede levantarse
polvo, aclara que depende de que la superficie esté seca.
No agregues datos, números ni recomendaciones que no estén en el mensaje."""


async def extraer(estado):
    """Convierte el mensaje del coordinador en datos con una forma fija, para poder verificarlos con código."""
    formato = {"type": "json_schema", "json_schema": {"name": "datos", "schema": ESQUEMA, "strict": True}}
    datos = json.loads(await consultar_llm(INSTRUCCIONES_EXTRAER, estado["mensaje"], response_format=formato))
    # Un número que no aparece en el mensaje no puede ser un dato extraído: se descarta.
    for campo in ("confianza", "temperatura_minima", "temperatura_maxima", "viento_maximo"):
        if datos[campo] is not None and not contiene_valor(estado["mensaje"], datos[campo]):
            datos[campo] = None
    # Lo mismo vale para la clase: sin esta regla, el LLM puede elegir una de la lista que nadie informó.
    if datos["clase"] is not None and datos["clase"].lower() not in estado["mensaje"].lower():
        datos["clase"] = None
    return {"datos": datos, "versiones": []}


async def redactar(estado):
    """Escribe el informe o, si el paso anterior encontró errores, lo corrige."""
    mensaje = estado["mensaje"]
    if estado.get("errores"):
        mensaje += ("\n\nEscribiste este informe:\n" + estado["informe"] + "\n\nCorrige estos errores y entrega el "
                    "informe completo:\n- " + "\n- ".join(estado["errores"]))
    return {"informe": (await consultar_llm(INSTRUCCIONES_REDACTAR, mensaje)).strip()}


async def verificar(estado):
    """Revisa el informe con código y guarda cada versión con sus errores, para poder analizarlas después."""
    errores = revisar_informe(estado["informe"], estado["datos"], estado["mensaje"])
    version = {"informe": estado["informe"], "errores": errores}
    return {"errores": errores, "versiones": estado["versiones"] + [version]}


async def entregar(estado):
    """Registra el trabajo realizado y, si quedaron errores sin corregir, los declara al final del informe."""
    informe = estado["informe"]
    if estado["errores"]:
        informe += ("\n\n**Aviso del verificador:** este informe no superó la revisión automática y debe "
                    "revisarlo una persona.")
    anotar(tipo="informe", mensaje=estado["mensaje"], datos=estado["datos"], versiones=estado["versiones"],
           final=informe)
    return {"informe": informe}


def decidir(estado):
    """Elige el paso siguiente: corregir mientras haya errores e intentos disponibles, o entregar."""
    return "redactar" if estado["errores"] and len(estado["versiones"]) <= MAX_CORRECCIONES else "entregar"


def construir_grafo():
    """Une los pasos. add_edge fija el orden; add_conditional_edges deja que una función elija el siguiente."""
    grafo = StateGraph(Estado)
    for paso in (extraer, redactar, verificar, entregar):
        grafo.add_node(paso.__name__, paso)
    grafo.add_edge(START, "extraer")
    grafo.add_edge("extraer", "redactar")
    grafo.add_edge("redactar", "verificar")
    grafo.add_conditional_edges("verificar", decidir, ["redactar", "entregar"])
    grafo.add_edge("entregar", END)
    return grafo.compile()


GRAFO = construir_grafo()


# ---- Publicación por A2A ----

class EjecutorRedactor(AgentExecutor):
    """Une A2A con el grafo: recibe el mensaje de otro agente y responde con el informe."""

    async def execute(self, context, event_queue):
        """Ejecuta el grafo con el texto recibido y publica el informe como respuesta."""
        final = await GRAFO.ainvoke({"mensaje": context.get_user_input()})
        await event_queue.enqueue_event(new_text_message(final["informe"], context_id=context.context_id,
                                                         role=Role.ROLE_AGENT))

    async def cancel(self, context, event_queue):
        """A2A exige este método. El redactor responde en una sola entrega y no admite cancelaciones."""
        raise NotImplementedError("El redactor no admite cancelaciones.")


def crear_servicio(puerto):
    """Escribe la Agent Card y crea el servicio web. En los otros agentes, to_a2a hace este trabajo."""
    descripcion = ("Escribe un informe técnico sobre el riesgo de polvo de una instalación minera. Debe recibir en un "
                   "solo mensaje la consulta del usuario y las respuestas completas del analista y del meteorólogo.")
    tarjeta = AgentCard(
        name="redactor", description=descripcion, version="1.0.0", capabilities=AgentCapabilities(streaming=False),
        supported_interfaces=[AgentInterface(url=f"http://localhost:{puerto}", protocol_binding="JSONRPC",
                                             protocol_version="1.0")],
        default_input_modes=["text/plain"], default_output_modes=["text/plain"],
        skills=[AgentSkill(id="redactar_informe", name="redactar_informe", description=descripcion, tags=["informe"])])
    controlador = DefaultRequestHandler(agent_executor=EjecutorRedactor(), task_store=InMemoryTaskStore(),
                                        agent_card=tarjeta)
    return Starlette(routes=[*create_agent_card_routes(tarjeta), *create_jsonrpc_routes(controlador, "/")])


app = crear_servicio(int(os.environ.get("AGENTE_PUERTO", "8003")))
