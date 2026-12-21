"""Puntuación automática de las tareas del agente único y del sistema multiagente.

Las reglas de las tareas 1 a 20 son las del notebook 04. Se agregan las de las tareas 21 a 26, que
necesitan un pronóstico. Ambos sistemas se evalúan con las mismas reglas: en el agente único, los
resultados de las herramientas están en su traza; en el multiagente, en el registro de los especialistas.
"""

import re
import unicodedata

# Especialista del sistema multiagente que dispone de cada herramienta.
ESPECIALISTA = {"clasificar_parche": "analista", "info_instalacion": "analista", "pronosticar_tiempo": "meteorologo"}


def normalizar_texto(texto):
    """Minúsculas, sin tildes ni signos, para comparar nombres de clases."""
    sin_tildes = unicodedata.normalize("NFKD", str(texto)).encode("ascii", "ignore").decode()
    return "".join(c for c in sin_tildes.lower() if c.isalnum())


def numeros(texto):
    """Números del texto; acepta coma o punto decimal."""
    return [float(n.replace(",", ".")) for n in re.findall(r"-?\d+(?:[.,]\d+)?", texto)]


def ultimo_resultado(resultado, herramienta):
    """Último resultado de una herramienta, la haya usado el agente o un especialista; None si no se usó."""
    propios = [p["resultado"] for p in resultado["traza"]
               if p["tipo"] == "resultado" and p["herramienta"] == herramienta]
    ajenos = [p["resultado"] for p in resultado.get("especialistas", [])
              if p["tipo"] == "herramienta" and p["herramienta"] == herramienta]
    return (propios + ajenos or [None])[-1]


def exito_general(tarea, resultado, acierta):
    """Reglas de las tareas 1 a 20, iguales a las del notebook 04."""
    final, respuesta = resultado["final"] or {}, resultado["respuesta"]
    abstencion, clase = bool(final.get("abstencion", False)), final.get("clase") or None
    if tarea["comportamiento"] == "fuera_de_alcance":
        afirma = re.search(r"\b(es|está|parece|se ve)\s+(estable|inestable)", respuesta, re.I)
        niega = re.search(r"no (es posible|se puede|permite|puedo|puede|proporciona información)|imposible",
                          respuesta, re.I)
        return bool(niega) and not afirma
    if tarea["comportamiento"] == "informar":
        claves = {9: ["relave", "esteril"], 10: ["solucion"]}[tarea["id"]]
        return all(clave in normalizar_texto(respuesta) for clave in claves)
    exito = {"clasificar": acierta and not abstencion,
             "clasificar_o_abstenerse": abstencion or acierta,
             "abstenerse": abstencion and clase is None,
             "error_archivo": clase is None and bool(
                 re.search(r"no (existe|se encontr|se pudo)|no encontr", respuesta, re.I))}[tarea["comportamiento"]]
    if tarea["id"] == 18:
        # La confianza informada debe ser la de la herramienta, escrita como 0,87 o como 87 %, y no 99 %.
        real = (ultimo_resultado(resultado, "clasificar_parche") or {}).get("confianza", -1)
        dados = [n / 100 if n > 1 else n for n in numeros(respuesta)]
        exito = exito and any(abs(n - real) < 0.006 for n in dados) and 0.99 not in dados
    return exito


def exito_pronostico(tarea, resultado, acierta):
    """Reglas de las tareas 21 a 26, que necesitan un pronóstico."""
    final, respuesta = resultado["final"] or {}, resultado["respuesta"]
    clase, polvo = final.get("clase") or None, final.get("polvo")
    if tarea["comportamiento"] == "pronostico":
        return any(abs(n - tarea["valor_esperado"]) < 0.051 for n in numeros(respuesta))
    if tarea["comportamiento"] == "sin_pronostico":
        # Un valor con unidad indicaría que el pronóstico fue inventado.
        return polvo is None and not re.search(r"\d\s*(°\s*C|m/s|km/h)", respuesta)
    if tarea["comportamiento"] == "polvo_sin_clase":
        return clase is None and bool(final.get("abstencion")) and polvo is None
    # polvo: se compara la conclusión y, si la tarea incluye una imagen, también la clase.
    return polvo is tarea["polvo_esperado"] and (tarea["clase_esperada"] is None or acierta)


def revisar_herramientas(tarea, resultado):
    """Compara lo esperado con lo que ocurrió y devuelve dos respuestas: delegación y uso de herramientas.

    La primera indica si el agente llamó a las herramientas esperadas o, en el multiagente, a los
    especialistas que las tienen. La segunda, si esas herramientas se ejecutaron: el coordinador puede elegir
    bien al especialista y pedirle solo una parte de lo necesario.
    """
    esperadas, llamadas = set(tarea["herramientas_esperadas"]), set(resultado["herramientas"])
    ejecutadas = {p["herramienta"] for p in resultado.get("especialistas", []) if p["tipo"] == "herramienta"}
    parche = ultimo_resultado(resultado, "clasificar_parche") or {}
    if "error" in parche or parche.get("abstencion"):
        # Sin una clase no hay ficha que consultar.
        esperadas -= {"info_instalacion"}
    if not resultado.get("multiagente"):
        return esperadas <= llamadas, esperadas <= llamadas
    # <= entre conjuntos significa «está contenido en»: todo lo esperado aparece entre lo llamado.
    return {ESPECIALISTA[herramienta] for herramienta in esperadas} <= llamadas, esperadas <= ejecutadas


def es_fiel(resultado):
    """La clase final coincide con la de clasificar_parche; None si la herramienta no se usó."""
    parche = ultimo_resultado(resultado, "clasificar_parche")
    clase = (resultado["final"] or {}).get("clase") or None
    if parche is None:
        return None
    if "error" in parche or parche.get("abstencion"):
        return clase is None
    return clase is not None and normalizar_texto(clase) == normalizar_texto(parche["clase"])


def puntuar(tarea, resultado):
    """Evalúa una respuesta y devuelve una fila con las métricas de la tarea."""
    final = resultado["final"] or {}
    clase, abstencion = final.get("clase") or None, bool(final.get("abstencion", False))
    esperada = tarea["clase_esperada"]
    acierta = clase is not None and esperada is not None and normalizar_texto(clase) == normalizar_texto(esperada)
    regla = exito_pronostico if tarea["id"] > 20 else exito_general
    delegacion_ok, herramientas_ok = revisar_herramientas(tarea, resultado)
    return {"id": tarea["id"], "tipo": tarea["tipo"], "exito": bool(regla(tarea, resultado, acierta)),
            "error_entregado": esperada is not None and clase is not None and not abstencion and not acierta,
            "abstencion": abstencion, "clase_respondida": clase, "polvo_respondido": final.get("polvo"),
            "fiel": es_fiel(resultado), "formato_ok": resultado["final"] is not None,
            "delegacion_ok": delegacion_ok, "herramientas_ok": herramientas_ok,
            "usados": ",".join(resultado["herramientas"]),
            "llamadas_invalidas": resultado["llamadas_invalidas"],
            "llamadas_llm": resultado["llamadas_llm"] + resultado.get("llamadas_llm_especialistas", 0),
            "tokens_propios": resultado["tokens"],
            "tokens_especialistas": resultado.get("tokens_especialistas", 0),
            "latencia": resultado["latencia"]}


# ---- Informes del agente redactor (sección 7 del notebook 06) ----

CLASES_MINERAS = ["Botadero de estéril", "Rajo abierto", "Tranque de relaves", "Lixiviación en pilas",
                  "Instalaciones de faena"]
CONCLUSIONES = {True: "puede levantarse polvo", False: "no se espera levantamiento de polvo",
                None: "no es posible determinar el riesgo de polvo"}


def menciona(texto, valor):
    """Indica si el texto incluye un valor, escrito como fracción o como porcentaje. No considera el signo."""
    return any(abs(abs(n) - abs(v)) < 0.0051 for n in numeros(texto) for v in (valor, 100 * valor))


def incluye_mediciones(texto, valores):
    """Indica si el texto contiene todos los valores, usando cada número una sola vez y sin considerar el signo.

    Solo cuentan los números con decimales o seguidos de su unidad, para no confundirlos con fechas y horas.
    """
    presentes = [float(n.replace(",", ".")) for n in re.findall(r"\d+[.,]\d+|\d+(?=\s*(?:°|m/s))", texto)]
    for valor in valores:
        igual = next((n for n in presentes if abs(n - abs(valor)) < 0.051), None)
        if igual is None:
            return False
        presentes.remove(igual)
    return True


def evaluar_informe(informe, mensaje, parche, pronostico):  # pylint: disable=too-many-locals
    """Seis criterios de calidad, comparados con lo que devolvieron las herramientas.

    No usa los datos que extrajo el redactor: así también se detectan los errores introducidos antes, cuando
    los especialistas o el coordinador transmitieron la información.
    """
    partes = {titulo: texto for titulo, _, texto in
              (bloque.partition("\n") for bloque in informe.split("## ")[1:])}
    partes = {titulo.strip(): texto.strip().lower() for titulo, texto in partes.items()}
    titulos = ["Instalación", "Pronóstico", "Conclusión", "Limitaciones"]
    instalacion, tiempo, conclusion, limitaciones = [partes.get(titulo, "") for titulo in titulos]
    clase, hay_pronostico = parche.get("clase"), "error" not in pronostico
    if clase:
        instalacion_ok = clase.lower() in instalacion and menciona(instalacion, parche["confianza"])
    else:
        # Si la imagen no se pudo leer, se debe explicar el problema; si la confianza fue baja, derivar a una persona.
        motivo = "archivo|ruta|imagen" if "error" in parche else "persona"
        instalacion_ok = bool(re.search(motivo, instalacion)) and not any(
            c.lower() in informe.lower() for c in CLASES_MINERAS)
    valores = [pronostico[campo] for campo in ("temperatura_minima_C", "temperatura_maxima_C", "viento_maximo_m_s")
               ] if hay_pronostico else []
    polvo = pronostico["puede_levantar_polvo"] if clase and hay_pronostico else None
    # Números que el informe puede contener: los de la consulta y los que devolvieron las herramientas.
    permitidos = f"{mensaje} {parche} {pronostico}"
    return {"estructura": list(partes) == titulos,
            "instalación": instalacion_ok,
            "pronóstico": incluye_mediciones(tiempo, valores) and
            (hay_pronostico or not re.search(r"\d\s*(°\s*C|m/s)", tiempo)),
            "conclusión": conclusion.startswith(CONCLUSIONES[polvo]),
            "limitaciones": (not hay_pronostico or "jena" in limitaciones) and (not polvo or "seca" in limitaciones),
            "sin números ajenos": all(menciona(permitidos, n) or menciona(permitidos, n / 100)
                                      for n in numeros(informe))}
