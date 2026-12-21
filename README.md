<p align="center">
  <img src="assets/banner.png" alt="RelaveNet — clasificación de instalaciones mineras en 254 mil parches satelitales de Chile" width="840">
</p>

# Laboratorio 3 — Agente de IA con un modelo profundo propio (Opción C)

Curso: **Fundamentos de Aprendizaje Profundo y Aplicaciones** — Semestre 2-2026
Profesores: Francisco Muñoz (evalúa este trabajo) y Gonzalo Acuña

| | |
|---|---|
| Integrante | **Cristopher Angulo Ahumada** (trabajo individual) |
| Pauta | **Opción C — Agentes de IA**, del enunciado del Laboratorio 2 (`docs/enunciado_lab2.pdf`, sección 5) |
| Dataset del modelo propio | **LAMES**: parches satelitales RGB de faenas mineras grandes de Chile, CC BY 4.0 |
| Meteorólogo (Parte 2) | Jena Climate, con el código de la Opción B, como pide el enunciado |
| Estado | ✅ Completo: datos y EDA (01), modelo (02), experimento central (03), agente (04), modelos del meteorólogo (05), sistema multiagente y extensión (06), y resumen y conclusiones (07) |

## El problema

En Chile, el SERNAGEOMIN lleva un catastro oficial de los tranques de relave, pero
no de los botaderos de estéril ni de las pilas de lixiviación. Silva et al. (2025)
aplicaron un modelo de segmentación sobre imágenes Sentinel-2 de la Región de
Antofagasta y encontraron 141 botaderos y 112 pilas que no figuran en ningún
registro (`docs/referencias/Silva_2025_MineWasteCL_IEEEAccess.pdf`).

El proyecto desarrolla un agente que apoya la revisión de imágenes satelitales de
faenas: el modelo propio indica qué tipo de instalación aparece en un parche y con qué
confianza, y el agente decide si responde o se abstiene. El experimento central del enunciado
(calibración, umbral de confianza y abstención) evalúa esa decisión.

## Arquitectura

<p align="center">
  <img src="assets/arquitectura.png" alt="Arriba, preparación del modelo: imágenes de LAMES, conjunto propio, ResNet-18, calibración y umbral. Abajo, uso del asistente: la persona consulta al coordinador, que reparte el trabajo entre el analista y el meteorólogo, cada uno con su modelo, y pide los informes al redactor, que los verifica con código" width="900">
</p>

La primera parte se ejecuta una sola vez y entrega el modelo calibrado. La segunda ocurre en cada
consulta. El sistema multiagente, su comparación con un agente único y la extensión (un agente
redactor de informes, construido con LangGraph) están en el notebook 06. El notebook 07 reúne
todos los resultados y las conclusiones.

## Qué se obtiene

**Un asistente** que recibe un parche de imagen de una faena y responde preguntas sobre
su contenido. Por ejemplo:

- "¿Este parche es un botadero de estéril?" → *"Sí, es un botadero (confianza 0,91)."*
- "¿Qué instalación aparece aquí?" → *"No se puede determinar: la confianza es
  insuficiente (0,48). Conviene que una persona revise el parche."*
- "¿Puede levantarse polvo desde esta instalación en las próximas 24 horas?" → el
  coordinador le pregunta al analista si es un tranque y al meteorólogo cuánto viento
  viene, y junta las dos respuestas.

Las cifras de los ejemplos son ilustrativas. El uso previsto es apoyar la construcción
del catastro que le falta al SERNAGEOMIN: revisar un gran número de imágenes, registrar lo
que el modelo reconoce con seguridad y derivar a revisión humana los casos dudosos.

**Una respuesta medida** a la pregunta de fondo: ¿un modelo calibrado que sabe
abstenerse hace más confiable al agente? Para responderla se mide:

- **El modelo:** F1 por clase en faenas no vistas, y la correspondencia entre su
  confianza y sus aciertos antes y después de calibrar (ECE y diagrama de confiabilidad).
- **El agente:** en las 20 tareas se comparan el LLM solo, el agente sin umbral, con
  umbral sin calibrar y con umbral calibrado. Se cuentan aciertos, **errores entregados
  con alta confianza** y abstenciones.
- **El multiagente:** si repartir el trabajo entre analista y meteorólogo mejora algo,
  y cuánto cuesta en tiempo y tokens.

## Resultados principales

El detalle y las limitaciones están en el notebook 07.

- **Abstenerse hace más confiable al agente, pero solo ante los errores en que el modelo duda.** Con el
  umbral calibrado, los errores entregados bajan de 5 a 2 en las 20 tareas. En la partición de prueba, el
  modelo responde el 45 % de los parches y se equivoca en el 14 % de ellos; sin umbral, se equivoca en el 32 %.
- **El modelo propio es necesario.** El agente resuelve el 60 % de las tareas y el mismo LLM sin
  herramientas, el 40 %.
- **El clasificador es limitado.** Obtiene un F1 macro de 0,57 en faenas nuevas. Es confiable para fondo y
  lixiviación en pilas, y todavía no sirve para detectar tranques de relaves.
- **Repartir el trabajo entre agentes no mejoró el resultado.** El sistema multiagente gasta 37 % más tokens
  y tarda 1,7 veces más que un agente único con las mismas herramientas.
- **Verificar con código sí ayudó.** Los informes que cumplen los seis criterios de calidad pasaron de 13 a
  22 de 22.

## Datos

Los términos mineros y técnicos se definen en [`docs/glosario.md`](docs/glosario.md).

- **LAMES** — [huggingface.co/datasets/maduschek/LAMES](https://huggingface.co/datasets/maduschek/LAMES).
  Unos 254.000 parches RGB de 256×256 (imágenes Mapbox de ~0,8 m/píxel, ver más abajo)
  con máscara por píxel de 10 clases, en 42 archivos parquet (20,9 GB). La partición
  viene hecha por imagen de origen: ninguna se repite entre entrenamiento, validación
  y prueba.
- **MineWasteCL_DB** (Silva et al., 2025) sería el dataset ideal, porque se centra
  en relaves, botaderos y lixiviación, pero el paper no trae enlace de descarga.
  Se utiliza como contexto y para comparar resultados.

Los parquet no se versionan (ver `.gitignore`). Se bajan a `datos/lames/`.

### Cuántos parches hay de cada clase

Antes de descargar los datos se contó la clase de cada parche leyendo solo las máscaras
de los 42 archivos (`scripts/02_conteo_remoto.py`, unos 25 MB de descarga). En este conteo
cada parche recibe la instalación que más píxeles ocupa, si cubre al menos el 5 %; en caso
contrario, queda como fondo. El conjunto final usa una regla más estricta (ver más abajo). El detalle por archivo está en `reports/tables/conteo_lames.csv`.

| Clase | Entrenamiento | Validación | Prueba |
|---|---:|---:|---:|
| fondo | 147.048 | 33.544 | 38.296 |
| botadero de estéril | 9.431 | 3.702 | 3.190 |
| rajo abierto | 5.551 | 1.533 | 896 |
| tranque de relaves | 3.547 | 759 | 265 |
| lixiviación en pilas | 1.154 | 1.398 | 625 |
| instalaciones | 803 | 371 | 201 |
| planta de procesos | 554 | 113 | 95 |
| acopio | 422 | 171 | 62 |

De la tabla se desprende:

- Entre el 81 % y el 88 % de los parches es fondo, según la partición. Para entrenar se submuestrea; de lo
  contrario, un modelo que siempre predice "fondo" obtendría una exactitud alta.
- Planta, acopio e instalaciones tienen pocos parches en prueba (95, 62 y 201). Se
  agrupan en una sola clase, "instalaciones de faena", y el modelo queda con seis clases.
- Las dos clases de sitio completo (`asm` y `lsm`) no aparecen como clase dominante en
  ningún parche.
- Los archivos no están mezclados: `train-00016` a `00019` y `test-00004` son 100 % fondo
  y otros concentran una sola clase (`train-00003` y `00015`, relaves). Por eso un
  parquet suelto no representa la partición y los archivos deben seleccionarse.
- Hay más lixiviación en validación que en entrenamiento (1.398 contra 1.154). Se explica
  porque la partición es por faena y la lixiviación se concentra en pocas.

### Conjunto descargado

Se descargaron 37 de los 42 archivos (18,5 GB). Los cinco restantes, `train` 16 a 19 y
`test` 04, no contienen minería. Las clases de cada archivo por imagen de origen están en
`reports/tables/clases_por_faena.csv` (`scripts/06_clases_por_faena.py`).

Regla de etiquetado: la instalación debe cubrir al menos el 25 % del parche y representar al
menos el 60 % de su superficie minera. Para que una faena grande no domine, se fija un tope de
parches por faena y clase (`scripts/05_preparar_conjunto.py`).

| Clase | Entrenamiento | Validación | Prueba |
|---|---:|---:|---:|
| botadero de estéril | 3.280 | 1.180 | 1.777 |
| rajo abierto | 2.499 | 995 | 705 |
| tranque de relaves | 1.172 | 567 | 178 |
| lixiviación en pilas | 567 | 405 | 506 |
| instalaciones de faena | 728 | 235 | 124 |
| fondo | 3.207 | 986 | 1.616 |
| **total** | **11.453** | **4.368** | **4.906** |

Otros 399 parches mixtos de prueba, sin una respuesta única, se reservan como casos borde para
el agente. Lixiviación está en solo 8 faenas de entrenamiento, que son todas las que ofrece LAMES.

### De dónde vienen las imágenes (revisado en el código de los autores)

La ficha de Hugging Face habla de Sentinel-2, pero en los parches se distinguen
caminos y árboles individuales, que no serían visibles a 10 m/píxel. Se revisó el repositorio de los autores
([maduschek/mine-sector-detection](https://github.com/maduschek/mine-sector-detection)):

- `extract_mapbox_files.py` lee las imágenes desde una carpeta llamada
  `mapbox_mines_0.8m_RGB`, en formato `.jp2`. Son imágenes satelitales RGB de **Mapbox,
  de unos 0,8 m/píxel**, así que cada parche cubre unos 200 × 200 m. No corresponden a Sentinel-2.
- Las máscaras salen de rasterizar `LSM_Chile_sectors_class.geojson`, los polígonos de
  sectores mineros dibujados a mano, sobre cada imagen.
- `crop-to-tiles.sh` recorta con `gdal_retile.py -ps 256 256 -overlap 128`. **Parches
  vecinos comparten la mitad de los píxeles.** El notebook 01 lo comprueba en 500 pares.
- Mapbox no informa la fecha de cada imagen. Es un mosaico, por lo que no se
  dispone de fecha de captura.

Cada parche conserva el nombre del recorte, `outNNN_fila_columna.png`, donde `outNNN`
es la imagen de origen. Con esos nombres se contaron las imágenes de origen por
partición (`scripts/03_faenas_por_particion.py`):

| Partición | Imágenes de origen | Parches | Utilizadas |
|---|---:|---:|---:|
| entrenamiento | 38 | 168.510 | 35 |
| validación | 14 | 41.591 | 13 |
| prueba | 19 | 43.630 | 19 |

Ningún nombre de imagen se repite entre particiones, pero **el terreno sí se repite**. Al
comparar el contenido de las 71 imágenes (`scripts/07_terreno_compartido.py`) aparecen cuatro
pares que muestran el mismo lugar:

| Imagen excluida | Repite a | Situación |
|---|---|---|
| `out007` (entrenamiento) | `out005` (prueba) | copia exacta |
| `out028` (entrenamiento) | `out029` (prueba) | copia exacta |
| `out046` (validación) | `out058` (entrenamiento) | desplazada menos de un parche |
| `out059` (entrenamiento) | `out047` (entrenamiento) | desplazada un parche |

Se excluye una imagen de cada par y el conjunto queda con 67 faenas. Dentro de una partición, los
parches tampoco son independientes: cada píxel aparece en hasta cuatro parches, y el número efectivo de
ejemplos distintos es cercano a la cuarta parte del total. Por eso los intervalos de
confianza se calculan remuestreando faenas.

### Banner

`assets/generar_banner.py` genera `assets/banner.png`. Los tres parches de relave
(`assets/relave_*.png`) son de LAMES (CC BY 4.0) y los dos mapas de activación del
dibujo son convoluciones calculadas sobre uno de ellos.
La fuente es Space Grotesk (licencia OFL, `assets/fuentes/`).

## Estructura

```
notebooks/          01 datos y EDA, 02 modelo, 03 experimento central, 04 agente,
                    05 meteorólogo, 06 multiagente, 07 resumen y conclusiones;
                    00 = código inicial del profesor
scripts/            servidor_mcp.py: servidor de herramientas del agente
                    agente_analista.py y agente_meteorologico.py: especialistas A2A
                    agente_redactor.py: redactor de informes, hecho con LangGraph
                    pronostico.py: herramienta del meteorólogo
                    agentes.py: funciones comunes de los agentes
                    evaluacion.py: puntuación automática de las tareas
                    parches.py: lectura y transformación de los parches
                    01 cuenta clases en parquet locales, 02 en los 42 sin bajarlos,
                    03 imágenes de origen por partición, 04 índice de parches,
                    05 conjunto etiquetado, 06 clases por faena en los 42 archivos,
                    07 imágenes que muestran el mismo terreno
artefactos/         modelo del analista (los pesos no se versionan), su temperatura y
                    su umbral; modelos del meteorólogo
tareas/             las 20 tareas del agente, las 6 del multiagente y sus imágenes
reports/            tablas generadas; en reports/agente, resultados y trazas del agente
docs/               enunciado, glosario y referencias
assets/             banner, diagrama y los scripts que los generan
datos/              LAMES, Jena Climate y el conjunto propio (no versionados)
checkpoints/        pesos de los entrenamientos y búsquedas (no versionados)
```
