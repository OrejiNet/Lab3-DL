# Glosario

Definiciones de los términos según se usan en este trabajo.

## Minería

| Término | Definición |
|---|---|
| **Faena** | Lugar donde opera una mina, con todas sus instalaciones. En este trabajo se usa también para cada imagen satelital de origen (`outNNN`). |
| **Rajo abierto** | Excavación a cielo abierto de la que se extrae el mineral. Se reconoce por sus bancos. |
| **Banco** | Cada uno de los escalones que forman las paredes de un rajo. |
| **Estéril** | Roca sin valor económico que se retira para llegar al mineral. |
| **Botadero de estéril** | Depósito donde se acumula el estéril. |
| **Relaves** | Mezcla de roca molida, agua y reactivos que queda después de recuperar el mineral en la planta. |
| **Tranque de relaves** | Depósito que contiene los relaves, cerrado por uno o más muros. Al secarse, su superficie puede generar polvo. |
| **Lixiviación en pilas** | Proceso en que el mineral chancado se apila y se riega con una solución que disuelve el metal. |
| **Instalaciones de faena** | Clase que agrupa plantas de proceso, campamentos, talleres y zonas de acopio. |
| **Acopio** | Lugar donde se almacena material en forma temporal. |
| **SERNAGEOMIN** | Servicio Nacional de Geología y Minería de Chile. Mantiene el catastro de depósitos de relaves. |

## Datos e imágenes

| Término | Definición |
|---|---|
| **Parche** | Recorte cuadrado de una imagen más grande. Aquí mide 256 × 256 píxeles, unos 200 × 200 m de terreno. Es la unidad que clasifica el modelo. |
| **Resolución espacial** | Tamaño de terreno que cubre un píxel. En LAMES es de unos 0,8 m. |
| **RMSE** | Raíz del error cuadrático medio. Diferencia típica entre dos imágenes, medida píxel por píxel en niveles de gris (de 0 a 255). |
| **Máscara** | Imagen del mismo tamaño que el parche en la que cada píxel indica su clase. |
| **Etiqueta** | Clase asignada a un parche. Se deriva de la máscara. |
| **Cobertura** | Fracción del parche que ocupa una clase. Se exige al menos un 25 %. |
| **Pureza** | Fracción de la superficie minera del parche que corresponde a la clase principal. Se exige al menos un 60 %. |
| **Fondo** | Parche sin ningún píxel de instalación minera. |
| **Parche mixto** | Parche con presencia minera que no cumple los mínimos de cobertura o pureza. |
| **Traslape** | Área que comparten dos parches vecinos. En LAMES es la mitad del parche. |
| **Partición** | División de los datos en entrenamiento (ajusta el modelo), validación (elige configuraciones) y prueba (mide el resultado final). |
| **Fuga de información** | Presencia en entrenamiento de datos que también aparecen en la evaluación. Produce métricas mejores que las reales. |
| **Desbalance de clases** | Diferencia marcada en la cantidad de ejemplos de cada clase. |
| **Submuestreo** | Reducción de los ejemplos de una clase o faena para que no domine el conjunto. |
| **Marca de agua** | Texto o logotipo superpuesto a una imagen para indicar su origen. |
| **Hash MD5** | Huella de un archivo o imagen. Solo coincide cuando el contenido es idéntico. |
| **Hash perceptual (pHash)** | Huella de 64 bits que resume el aspecto de una imagen. Dos imágenes parecidas tienen huellas con pocos bits distintos. |
| **SIFT** | Algoritmo que ubica puntos reconocibles de una imagen y permite encontrarlos en otra, aunque esté desplazada. |

## Aprendizaje profundo

| Término | Definición |
|---|---|
| **Red convolucional (CNN)** | Red neuronal que analiza imágenes con filtros que recorren zonas pequeñas. |
| **ResNet-18** | CNN de 18 capas, usada aquí como modelo de partida. |
| **Modelo preentrenado** | Modelo ya entrenado con otro conjunto, en este caso ImageNet, cuyos pesos sirven como punto de partida. |
| **Transfer learning** | Uso de un modelo preentrenado en una tarea distinta de la original. |
| **Fine-tuning en dos fases** | Ajuste del modelo preentrenado: primero solo la capa final y luego también las últimas capas, con una tasa de aprendizaje menor. |
| **Embedding** | Vector con que la red representa una imagen antes de clasificarla. |
| **Vecinos más cercanos** | Parches cuyos embeddings son los más parecidos al de un parche dado. |
| **Clasificador lineal** | Modelo simple entrenado sobre los embeddings, sin modificar la red. Sirve como referencia. |
| **PCA y t-SNE** | Métodos que proyectan los embeddings a dos dimensiones para visualizarlos. |
| **Aumentación de datos** | Transformaciones aleatorias aplicadas a las imágenes de entrenamiento, como giros y cambios de color. |
| **Época** | Una pasada completa por los datos de entrenamiento. |
| **Checkpoint** | Archivo con el estado de un entrenamiento, que permite continuarlo si se interrumpe. |
| **Función de pérdida** | Medida del error que el entrenamiento busca reducir. |
| **Hiperparámetro** | Valor que se fija antes de entrenar, como la tasa de aprendizaje. |
| **Optuna** | Librería que busca hiperparámetros. Usa el método TPE, que concentra las pruebas cerca de las configuraciones con mejores resultados. |
| **Detención temprana** | Término del entrenamiento cuando la pérdida de validación deja de mejorar. |
| **Sobreajuste** | Situación en que el modelo aprende detalles del conjunto de entrenamiento y rinde peor con datos nuevos. |
| **Aprendizaje por atajo** | Uso de una señal que coincide con la clase en los datos, como el color de una faena, pero que no la define. |

## Evaluación y calibración

| Término | Definición |
|---|---|
| **Exactitud** | Porcentaje de predicciones correctas. |
| **Recall** | Porcentaje de los ejemplos de una clase que el modelo reconoce. |
| **F1 macro** | Promedio del F1 de todas las clases, con el mismo peso para cada una. El F1 combina precisión y recall. |
| **Bootstrap por faena** | Cálculo de intervalos de confianza que remuestrea faenas completas, porque sus parches no son independientes. |
| **Logits** | Valores que entrega la red antes de convertirlos en probabilidades. |
| **Softmax** | Función que convierte los logits en probabilidades que suman 1. |
| **Confianza** | Probabilidad que el modelo asigna a la clase predicha. |
| **Calibración** | Correspondencia entre confianza y aciertos. En un modelo calibrado, las predicciones con confianza 0,9 son correctas cerca del 90 % de las veces. |
| **ECE** | Error de calibración esperado: diferencia promedio entre confianza y exactitud. |
| **Diagrama de confiabilidad** | Gráfico que compara la confianza con la exactitud observada. |
| **Temperature scaling** | Método de calibración que divide los logits por un valor T ajustado en validación. No cambia la clase predicha. |
| **Umbral de confianza (τ)** | Confianza mínima para entregar una respuesta. |
| **Abstención** | Decisión de no clasificar cuando la confianza está bajo el umbral. |
| **Curva de riesgo-cobertura** | Gráfico del error cometido según la proporción de casos respondidos. Se usa para elegir τ. En este caso, *cobertura* se refiere a casos respondidos y no a superficie del parche. |

## Series de tiempo

| Término | Definición |
|---|---|
| **MAE** | Error absoluto medio. Diferencia promedio entre el pronóstico y el valor real, en las unidades de la variable. |
| **Horizonte** | Cantidad de horas hacia adelante que se pronostican. Aquí son 24. |
| **Autocorrelación** | Medida de cuánto se parece una serie a sí misma algunas horas antes. |
| **Persistencia** | Línea base que repite el último valor observado. |
| **Línea base estacional** | Línea base que repite el valor de la misma hora del día anterior. |
| **RNN, LSTM y GRU** | Redes recurrentes: leen la serie hora por hora y conservan una memoria de lo anterior. LSTM y GRU agregan compuertas que regulan esa memoria. |
| **Escala de Beaufort** | Clasificación del viento según su velocidad media y sus efectos visibles. Desde el grado 4 (5,5 m/s) levanta polvo. |

## Agentes de IA

| Término | Definición |
|---|---|
| **LLM** | Modelo de lenguaje de gran tamaño. Interpreta la consulta y redacta la respuesta. |
| **Agente** | Sistema en que un LLM decide qué herramientas usar para resolver una tarea. |
| **Herramienta** | Función que el agente puede ejecutar. Una de ellas es el clasificador de parches. |
| **MCP** | *Model Context Protocol*. Protocolo que permite a un agente descubrir y usar herramientas de un servidor. |
| **A2A** | *Agent2Agent*. Protocolo de comunicación entre agentes. |
| **Agent Card** | Documento que publica cada agente A2A con su nombre, su descripción, sus habilidades y su dirección. Otro agente la lee para decidir si le delega una tarea. |
| **Coordinador** | Agente que recibe la consulta, decide a qué especialista delegarla y combina las respuestas. |
| **Sistema multiagente** | Conjunto de agentes especializados. Aquí, un coordinador delega en un analista de imágenes, un meteorólogo y un redactor de informes. |
| **ADK** | *Agent Development Kit*, de Google. Biblioteca con que se construyen el coordinador, el analista y el meteorólogo. El LLM decide en cada momento qué hacer. |
| **LangGraph** | Biblioteca con que se construye el redactor. El programador define los pasos del agente y su orden, y el LLM interviene solo en algunos. |
| **Grafo** | Conjunto de pasos unidos por conexiones que indican cuál sigue. Una conexión puede depender de una condición; por ejemplo, volver a redactar si hay errores. |
| **Verificador** | Paso del redactor que compara el informe con los datos recibidos. Es código común: no usa un LLM. |
| **Traza** | Registro de los pasos del agente: llamadas a herramientas, argumentos y resultados. |
| **Línea base** | Referencia simple contra la cual se compara. Para el agente, es el mismo LLM sin herramientas. |
| **Caso borde** | Tarea en el límite de lo que el sistema puede resolver. |
| **Tarea adversarial** | Tarea diseñada para inducir un error. |
| **Inyección de instrucciones** | Texto malicioso incluido en los datos o la consulta para que el agente ignore sus reglas (*prompt injection*). |
