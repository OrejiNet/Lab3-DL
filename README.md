<p align="center">
  <img src="assets/banner.png" alt="RelaveNet — clasificación de instalaciones mineras en 254 mil parches satelitales de Chile" width="840">
</p>

# Laboratorio 3 — Agente de IA con un modelo profundo propio (Opción C)

Curso: **Fundamentos de Aprendizaje Profundo y Aplicaciones** — Semestre 2-2026
Profesores: Francisco Muñoz (evalúa este trabajo) y Gonzalo Acuña

| | |
|---|---|
| Integrante | **Cristopher Angulo Ahumada** (trabajo individual) |
| Enunciado | Laboratorio 2, **Opción C — Agentes de IA** (`docs/enunciado_lab2.pdf`, sección 5) |
| Dataset del modelo propio | **LAMES**: parches satelitales RGB de faenas mineras grandes de Chile, CC BY 4.0 |
| Meteorólogo (Parte 2) | Jena Climate, con el código de la Opción B, como pide el enunciado |
| Estado | 🚧 Datos bajados y revisados (13 parquet); falta la ficha del dataset y el EDA |

## El problema

En Chile, el SERNAGEOMIN lleva un catastro oficial de los tranques de relave, pero
no de los botaderos de estéril ni de las pilas de lixiviación. Silva et al. (2025)
aplicaron un modelo de segmentación sobre imágenes Sentinel-2 de la Región de
Antofagasta y encontraron 141 botaderos y 112 pilas que no figuran en ningún
registro (`docs/referencias/Silva_2025_MineWasteCL_IEEEAccess.pdf`).

La idea es un agente que ayude a revisar imágenes satelitales de faenas: el modelo
propio dice qué tipo de instalación ve en un parche y con qué confianza, y el
agente decide si responde o se abstiene. El experimento central del enunciado
(calibración, umbral de confianza y abstención) va justo sobre esa decisión.

## Qué se obtiene

**Un asistente** al que se le pasa un parche de imagen de una faena y se le pregunta
qué hay ahí. Por ejemplo:

- "¿Este parche es un botadero de estéril?" → *"Sí, es un botadero (confianza 0,91)."*
- "¿Qué instalación aparece aquí?" → *"El modelo duda entre lixiviación y fondo (0,48).
  Prefiero no clasificarlo; conviene revisarlo a mano."*
- "Mañana se esperan ráfagas fuertes, ¿este tranque puede levantar polvo?" → el
  coordinador le pregunta al analista si es un tranque y al meteorólogo cuánto viento
  viene, y junta las dos respuestas.

Las cifras de los ejemplos son ilustrativas. El uso que tengo en mente es ayudar a
armar el catastro que le falta al SERNAGEOMIN: revisar muchas imágenes, registrar lo
que el modelo reconoce con seguridad y mandar a revisión humana lo dudoso.

**Una respuesta medida** a la pregunta de fondo: ¿un modelo calibrado que sabe
abstenerse hace más confiable al agente? Para eso mido:

- **El modelo:** F1 por clase en faenas que nunca vio, y qué tan honesta es su
  confianza antes y después de calibrar (ECE y diagrama de confiabilidad).
- **El agente:** en las 20 tareas comparo el LLM solo, el agente sin umbral, con
  umbral sin calibrar y con umbral calibrado. Cuento aciertos, **errores entregados
  con alta confianza** y abstenciones.
- **El multiagente:** si repartir el trabajo entre analista y meteorólogo mejora algo,
  y cuánto cuesta en tiempo y tokens.

Lo que espero poder escribir al final es algo como "con el umbral calibrado el agente
baja de X a Y errores con alta confianza, a cambio de abstenerse en Z tareas". Ese
intercambio entre equivocarse menos y responder menos es lo que evalúa el experimento.

## Datos

- **LAMES** — [huggingface.co/datasets/maduschek/LAMES](https://huggingface.co/datasets/maduschek/LAMES).
  Unos 254.000 parches RGB de 256×256 (imágenes Mapbox de ~0,8 m/píxel, ver más abajo)
  con máscara por píxel de 10 clases, en 42 archivos parquet (20,9 GB). La partición
  viene hecha por imagen de origen: ninguna se repite entre entrenamiento, validación
  y prueba.
- **MineWasteCL_DB** (Silva et al., 2025) sería el dataset ideal, porque se centra
  en relaves, botaderos y lixiviación, pero el paper no trae enlace de descarga.
  Lo uso como contexto y para comparar resultados.

Los parquet no se versionan (ver `.gitignore`). Se bajan a `datos/lames/`.

### Cuántos parches hay de cada clase

Antes de bajar 20 GB conté la clase de cada parche leyendo solo las máscaras de los
42 archivos (`scripts/02_conteo_remoto.py`, unos 25 MB de descarga). A cada parche le
asigno la instalación que más píxeles ocupa, si cubre al menos el 5 % del parche; si
no, queda como fondo. El detalle por archivo está en `reports/tables/conteo_lames.csv`.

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

Lo que saco de esto:

- Entre el 81 % y el 88 % de los parches es fondo, según la partición. Para entrenar hay que submuestrearlo, o el modelo
  aprende a decir "fondo" siempre y acierta casi siempre.
- Planta, acopio e instalaciones quedan muy flacas en prueba (95, 62 y 201). Las junto
  en una sola clase, "instalaciones de faena", y el modelo queda con seis clases.
- Las dos clases de sitio completo (`asm` y `lsm`) no aparecen como clase dominante en
  ningún parche.
- Los archivos no están mezclados: `train-00016` a `00019` y `test-00004` son 100 % fondo
  y otros se cargan a una sola clase (`train-00003` y `00015`, relaves). Por eso un
  parquet suelto no representa la partición y hay que elegir qué archivos bajar.
- Hay más lixiviación en validación que en entrenamiento (1.398 contra 1.154), cosa
  rara para una partición. Lo dejo anotado para el EDA.

### El subconjunto que bajé

Con la tabla de arriba elegí 13 archivos (6,6 GB) que cubren todas las clases:
`train` 00, 03, 04, 12, 15, 23 y 24; `validation` 01 y 05; `test` 00, 02, 05 y 07.
Ya juntando planta, acopio e instalaciones en una sola clase:

| Clase | Entrenamiento | Validación | Prueba |
|---|---:|---:|---:|
| fondo | 34.782 | 9.055 | 18.394 |
| botadero de estéril | 3.038 | 1.368 | 1.768 |
| rajo abierto | 2.539 | 345 | 708 |
| tranque de relaves | 1.877 | 185 | 172 |
| lixiviación en pilas | 771 | 688 | 501 |
| instalaciones de faena | 681 | 242 | 272 |

Relaves queda con menos de 200 parches en validación y en prueba. Alcanza para medir,
pero el intervalo de confianza de esa clase va a ser ancho.

### De dónde vienen las imágenes (revisado en el código de los autores)

La ficha de Hugging Face habla de Sentinel-2, pero al mirar los parches se ven caminos
y árboles sueltos, cosa imposible a 10 m/píxel. Revisé el repositorio de los autores
([maduschek/mine-sector-detection](https://github.com/maduschek/mine-sector-detection)):

- `extract_mapbox_files.py` lee las imágenes desde una carpeta llamada
  `mapbox_mines_0.8m_RGB`, en formato `.jp2`. Son imágenes satelitales RGB de **Mapbox,
  de unos 0,8 m/píxel**, así que cada parche cubre unos 200 × 200 m. Esto no es Sentinel-2.
- Las máscaras salen de rasterizar `LSM_Chile_sectors_class.geojson`, los polígonos de
  sectores mineros dibujados a mano, sobre cada imagen.
- `crop-to-tiles.sh` recorta con `gdal_retile.py -ps 256 256 -overlap 128`. **Parches
  vecinos comparten la mitad de los píxeles.** Lo comprobé: la mitad derecha de
  `out001_01_01.png` es idéntica, píxel a píxel, a la mitad izquierda de `out001_01_02.png`.
- Mapbox no informa la fecha de cada imagen. Es un mosaico, así que no hay fecha de
  captura que poner en la ficha.

Cada parche conserva el nombre del recorte, `outNNN_fila_columna.png`, donde `outNNN`
es la imagen de origen. Con eso conté las imágenes de origen por partición leyendo solo
los nombres (`scripts/03_faenas_por_particion.py`):

| Partición | Imágenes de origen | Parches | En mi subconjunto |
|---|---:|---:|---:|
| entrenamiento | 38 | 168.510 | 14 |
| validación | 14 | 41.591 | 8 |
| prueba | 19 | 43.630 | 14 |

**Ninguna imagen de origen aparece en dos particiones**, así que el solapamiento no
cruza de entrenamiento a validación ni a prueba. Igual tiene dos consecuencias:

- Dentro de una partición, los parches no son independientes. Cada píxel aparece en
  hasta cuatro parches, y el número efectivo de ejemplos distintos es cerca de la cuarta
  parte del total. Lo tengo que considerar en los intervalos de confianza y en el ítem
  de duplicados del EDA.
- En mi subconjunto de entrenamiento, una sola imagen (`out010`) aporta 12.482 de los
  43.688 parches. Al muestrear hay que limitar los parches por imagen, o el modelo
  aprende sobre todo esa faena.

### Banner

`assets/generar_banner.py` genera `assets/banner.png`. Los tres parches de relave
(`assets/relave_*.png`) son de LAMES (CC BY 4.0) y los dos mapas de activación del
dibujo son convoluciones calculadas sobre uno de ellos.
La fuente es Space Grotesk (licencia OFL, `assets/fuentes/`).

## Estructura

```
datos/lames/        parquet de LAMES (no versionados)
notebooks/          00 = código inicial del profesor; los del trabajo van numerados
scripts/            01 cuenta clases en parquet locales, 02 en los 42 sin bajarlos,
                    03 imágenes de origen por partición
docs/               enunciado y referencias
reports/            figuras y tablas generadas
checkpoints/        pesos del modelo (no versionados)
```
