<p align="center">
  <img src="assets/banner.png" alt="RelaveNet — agente de IA que revisa faenas mineras en imágenes satelitales" width="840">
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
| Estado | 🚧 Recién partiendo: clases contadas, falta elegir qué archivos bajar |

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

## Datos

- **LAMES** — [huggingface.co/datasets/maduschek/LAMES](https://huggingface.co/datasets/maduschek/LAMES).
  Unos 254.000 parches RGB de 256×256 con máscara por píxel de 10 clases, en 42
  archivos parquet (20,9 GB). La partición entrenamiento / prueba viene hecha por
  faena: las 35 faenas más aisladas quedaron para prueba.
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

Pendiente para el EDA: al mirar los parches, la resolución parece bastante más fina que
los 10 m/píxel de Sentinel-2 (se ven caminos y árboles sueltos). El README de LAMES
nombra un `hires_tci_patch` además del de Sentinel-2, así que puede que estos parquet
traigan la imagen de alta resolución. Hay que confirmarlo antes de escribir la ficha.

### Banner

`assets/generar_banner.py` genera `assets/banner.png`. Los tres parches de relave
(`assets/relave_*.png`) son de LAMES (CC BY 4.0) y los dos mapas de activación del
dibujo son convoluciones calculadas sobre uno de ellos.

## Estructura

```
datos/lames/        parquet de LAMES (no versionados)
notebooks/          00 = código inicial del profesor; los del trabajo van numerados
scripts/            01 cuenta clases en parquet locales, 02 cuenta en los 42 sin bajarlos
docs/               enunciado y referencias
reports/            figuras y tablas generadas
checkpoints/        pesos del modelo (no versionados)
```
