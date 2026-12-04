# Reconocimiento de expresiones faciales

Preparación reproducible de FER-2013 y Human Face Emotions y entrenamiento de
una CNN para clasificar cinco expresiones faciales. El entrenamiento y la
evaluación se implementan en `FaceRecognition.ipynb`. El reconocimiento por
webcam está disponible en `webcam.py` y en la sección 15 del notebook.

## Estructura

```text
data/
  raw/                       # ZIP originales completos
  processed/
    train/<emocion>/*.png
    val/<emocion>/*.png
    test/<emocion>/*.png
    class_to_index.json
scripts/
  prepare_datasets.py         # Lectura, limpieza, particiones y balance
  validate_datasets.py        # Verificación de todas las imágenes preparadas
reports/
  dataset_summary.json       # Cantidades y configuración
  human_image_audit.json      # Canales y formatos originales de Human Emotions
  inventory.csv              # Todas las imágenes, incluidas las descartadas
  manifest.csv               # Imágenes seleccionadas y su procedencia
tests/
models/                      # Pesos y metadatos de los modelos entrenados
emotion_recognition.py       # Carga del modelo, preprocesamiento y detección
webcam.py                    # Aplicación de webcam y vista inline
FaceRecognition.ipynb        # CNN, entrenamiento, evaluación y webcam
requirements.txt
```

Los datos y modelos se excluyen de Git por tamaño. Los archivos ZIP se movieron
desde la raíz a `data/raw/` y su contenido se conserva sin modificaciones.

## Categorías comunes

| Etiqueta | Expresión | Índice |
| --- | --- | --- |
| angry | Enojo | 0 |
| fear | Miedo | 1 |
| happy | Felicidad | 2 |
| sad | Tristeza | 3 |
| surprise | Sorpresa | 4 |

FER incluye `neutral` y `disgust`, ausentes en Human Emotions. Se excluyen del
conjunto combinado para que cada categoría esté representada por ambas fuentes.
Siguen disponibles en el ZIP original. Se corrige `Suprise`, nombre utilizado en
Human Emotions, a `surprise`. Este primer conjunto no permite entrenar la
predicción de neutralidad o disgusto.

La auditoría real de Human Emotions encontró 57.758 imágenes en escala de grises,
1.338 RGB y 3 RGBA. Además, 1.337 archivos con extensión `.png` contienen JPEG;
Pillow lee su formato real correctamente. El balance entre fuentes no implica
un balance entre imágenes en gris y en color.

## Resultado de la preparación

| Partición | Por fuente y emoción | Por emoción (ambas fuentes) | Total |
| --- | ---: | ---: | ---: |
| Entrenamiento | 1.969 | 3.938 | 19.690 |
| Validación | 492 | 984 | 4.920 |
| Prueba | 522 | 1.044 | 5.220 |
| Total | 2.983 | 5.966 | 29.830 |

De las 94.986 imágenes originales, se excluyeron 31.547 duplicados exactos,
390 imágenes con etiquetas contradictorias y 6.745 de categorías no compartidas.
Otras 26.474 no fueron seleccionadas para mantener el balance. No se encontraron
imágenes ilegibles en las cinco categorías comunes.

## Preparación y balance

1. Leer los ZIP, normalizar etiquetas y decodificar las imágenes de las cinco
   categorías comunes. Registrar imágenes inválidas sin incluirlas.
2. Convertir a RGB y redimensionar a 48×48. Las imágenes de FER mantienen su
   información en gris en los tres canales; las imágenes en color conservan el
   color. Al cargar para la CNN se escalan a `[-1, 1]` con `x / 127.5 - 1`.
3. Calcular SHA-256 sobre los píxeles finales. Eliminar duplicados globales antes
   de dividir. Si los mismos píxeles tienen etiquetas diferentes, excluir todo el
   grupo. Entre duplicados con igual etiqueta se prefiere FER test, luego FER
   train, y luego Human Emotions.
4. Conservar el test oficial de FER. Separar 20% del train restante de FER para
   validación. Dividir Human Emotions por clase en 70% train, 15% val y el resto
   test, con semilla 42.
5. En cada partición tomar el mínimo disponible entre sus diez grupos
   (dos fuentes × cinco emociones). Seleccionar aleatoriamente esa cantidad de
   cada grupo: todas las emociones tienen igual cantidad y cada una contiene
   exactamente 50% FER y 50% Human Emotions. Las proporciones finales de las
   particiones dependen de los mínimos disponibles.

Se usa submuestreo sin reemplazo. Las imágenes sobrantes permanecen en los ZIP
y figuran en el inventario como `not_selected_balance`; no se copian ni se
generan ejemplos artificiales. Cualquier aumento de datos futuro deberá
aplicarse exclusivamente al entrenamiento después de esta separación.

La deduplicación detecta igualdad exacta de los píxeles de entrada, incluyendo
imágenes iguales almacenadas con diferentes nombres o formatos. No garantiza
detectar versiones recomprimidas, recortes similares o la misma persona en
imágenes distintas. No hay identificadores de persona para garantizar una
evaluación separada por identidad. Las etiquetas describen expresiones del
dataset y no garantizan conocer el estado emocional interno de una persona.

## Ejecutar

Desde la raíz del proyecto, para un entorno nuevo:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Los datos preparados ya se encuentran en `data/processed`. Para comprobarlos:

```bash
.venv/bin/python scripts/validate_datasets.py
.venv/bin/python -m unittest discover -s tests -v
```

Para preparar desde los ZIP en una instalación nueva:

```bash
.venv/bin/python scripts/prepare_datasets.py --seed 42
```

El preparador rechaza una carpeta `data/processed` existente para evitar
sobrescribir datos. Antes de regenerar, renombra esa carpeta como respaldo.
La opción `--root /ruta/al/proyecto` permite preparar en otra ubicación que
contenga los dos ZIP en `data/raw`.

En PyCharm selecciona `.venv/bin/python` como intérprete y el servidor Jupyter
administrado por el IDE. El kernel debe poder acceder a los datos locales; un
kernel remoto de Colab necesita una copia de los archivos y no comparte
automáticamente las carpetas del equipo.

## Entrenar y evaluar

Abre `FaceRecognition.ipynb` y ejecuta sus celdas en orden. El notebook incluye:

- Auditoría del manifiesto, balance, integridad de píxeles y separación de datos.
- Referencia constante calculada a partir de train, evaluada en validación.
- CNN de 367.989 parámetros con tres bloques convolucionales, normalización de
  lotes, dropout y cinco salidas. Recibe RGB 48×48 escalado a `[-1, 1]`.
- Aumento por reflejo horizontal exclusivo de train, AdamW, reducción de la tasa
  de aprendizaje y hasta 20 épocas con parada temprana.
- Selección del checkpoint de mayor F1 macro en validación. La paciencia es de
  cinco épocas sin mejora de al menos 0,001. El test se evalúa al final del ajuste.
- Accuracy, F1 macro, precisión y recall por clase, métricas por fuente, curvas,
  matriz de confusión y ejemplos de aciertos y errores.
- Función `predict_face` para una ruta o imagen PIL con el rostro ya recortado.
  No detecta rostros en imágenes completas ni convierte directamente frames BGR.

La semilla es 42. La configuración se encuentra en la primera celda de código.
Se usan cuatro hilos de CPU, lotes de 128 y datos uint8 en memoria para limitar
el consumo. El notebook mantiene el estado del modelo dentro del kernel. Las
dependencias fijadas incluyen la compilación CPU de PyTorch; no descargan CUDA.

Cada ejecución crea carpetas con fecha UTC:

```text
models/<run_id>/emotion_cnn_best.pt
models/<run_id>/metadata.json
models/latest.json
reports/training/<run_id>/metrics.json
reports/training/<run_id>/history.csv
reports/training/<run_id>/test_predictions.csv
reports/training/<run_id>/test_classification_report.csv
reports/training/<run_id>/test_by_source.csv
reports/training/<run_id>/*.png
```

`models/latest.json` apunta a la última ejecución evaluada. El checkpoint guarda
pesos, clases, configuración, preprocesamiento, mejor época y hash del manifiesto.
La recarga del modelo se comprueba dentro del notebook. Para repetir el
experimento desde cero, reinicia el kernel y ejecuta todas las celdas.

La F1 macro de validación debe superar la referencia; el objetivo inicial
orientativo es 0,45. Los resultados reales se guardan en `metrics.json`. Una
métrica de test balanceado no demuestra rendimiento con webcam o con personas
nuevas. Si se toman decisiones después de observar ese test, se necesita otro
conjunto independiente para la siguiente evaluación final. El modelo siempre
elige entre sus cinco clases, incluso cuando el rostro es neutral, y sus valores
softmax no están calibrados.

### Primera ejecución completada

Ejecución `20261118T023651_418430Z`: 20 épocas en CPU, aproximadamente 16,7
minutos de entrenamiento. El mejor checkpoint por F1 macro de validación fue el
de la época 20. La recarga y la coherencia de las predicciones se verificaron.

| Conjunto | Imágenes | Accuracy | F1 macro |
| --- | ---: | ---: | ---: |
| Validación | 4.920 | 63,11% | 0,6252 |
| Prueba | 5.220 | 62,80% | 0,6214 |

En prueba, la accuracy fue 63,41% para FER y 62,18% para Human Emotions.
La clase más difícil fue miedo (F1 0,3368), confundida principalmente con
tristeza. Felicidad obtuvo F1 0,8187 y sorpresa 0,7911. No se reajustó el modelo
después de observar los resultados de prueba.

Los detalles están en
[`metrics.json`](reports/training/20261118T023651_418430Z/metrics.json) y en las
salidas ejecutadas del notebook.

## Reconocimiento por webcam

Desde la terminal local de PyCharm, con las dependencias instaladas:

```bash
.venv/bin/python webcam.py
```

Se abre una ventana con los rostros detectados, la expresión en español, el
score softmax y los FPS. Se pueden procesar varios rostros en el mismo cuadro.
Pulsa **Q**, **ESC** o cierra la ventana para salir. La cámara también se libera
si interrumpes la ejecución o se produce un error.

Para usar el notebook sin volver a entrenar, ejecuta únicamente las celdas de la
**sección 15**. En la última cambia `START_WEBCAM = True` y ejecútala. La vista
aparece dentro del notebook durante 30 segundos, ajustables con `MAX_SECONDS`.
También puedes interrumpir la celda para terminar. Usa el servidor Jupyter local
del IDE; una sesión remota no comparte la webcam del equipo.

El programa carga automáticamente `models/latest.json`, localiza los rostros con
el detector Haar frontal incluido en OpenCV y clasifica los recortes en un lote.
La CNN recibe el color original convertido BGR→RGB, con PIL LANCZOS a 48×48 y
escalado a `[-1, 1]`, exactamente como en entrenamiento. La ecualización se
aplica sólo a la detección. La vista se muestra en espejo por defecto.

Por debajo de `--min-score 0.5` aparece **Incierta**. Es un umbral visual
heurístico sobre softmax, sin calibración; no se entrenó una sexta clase ni se
detecta neutralidad. Usa luz frontal y mantén el rostro visible. Los perfiles y
las oclusiones pueden impedir la detección. El F1 de miedo en el test fue 0,3368.

Opciones útiles:

```bash
# Otra webcam o ruta del dispositivo en Linux
.venv/bin/python webcam.py --camera 1
.venv/bin/python webcam.py --camera /dev/video0

# Menor resolución para reducir el trabajo de detección
.venv/bin/python webcam.py --width 480 --min-score 0.6 --no-mirror

# Verificar captura sin abrir ventana (con límite obligatorio)
.venv/bin/python webcam.py --no-display --max-frames 30 --max-seconds 10

# Procesar un archivo de video local con el mismo pipeline
.venv/bin/python webcam.py --video /ruta/video.mp4 --no-mirror
```

Si no abre la cámara, comprueba su conexión, permisos y que otra aplicación no
la esté utilizando. Si OpenCV no puede abrir ventanas por la configuración
gráfica, utiliza la vista inline del notebook. La terminal restringida de un
agente puede no tener acceso a `/dev/video*` aunque el servidor local de PyCharm
sí lo tenga.

El video se procesa en memoria y no se graba. La vista inline se retira al
finalizar para no dejar una imagen de la cámara guardada en el notebook.

### Verificación de la integración

Las pruebas comparan las probabilidades de cinco imágenes, una por clase, con
las exportadas por el notebook de entrenamiento. También comprueban BGR→RGB,
normalización, múltiples rostros, ausencia de rostros y liberación de la cámara
al finalizar, desconectarse o producirse un error.

La prueba real en el servidor Jupyter local procesó **35 cuadros en 5,083 s**,
con **26 detecciones de rostro** acumuladas y **6,89 FPS** de la vista inline.
Este valor incluye captura, detección, inferencia y actualización de la vista;
no es la latencia aislada de la CNN ni una estimación de su exactitud en webcam.
El registro está en [`webcam_smoke_test.json`](reports/webcam_smoke_test.json).

```bash
.venv/bin/python -m unittest discover -s tests -v
```

Las cantidades finales y las exclusiones se consultan en
[`reports/dataset_summary.json`](reports/dataset_summary.json).
