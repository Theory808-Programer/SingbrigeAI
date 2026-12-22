# SignBridge AI

SignBridge AI es una aplicación de escritorio en Python que reconoce en tiempo real las señas que se hayan capturado y usado para entrenar sus modelos. No es un traductor general de lengua de señas ni interpreta automáticamente frases o señas que no estén en sus clases.

Este README describe la aplicación del proyecto y la página estática que vive en esta carpeta.

## Cómo funciona el reconocimiento

1. **Captura de video:** OpenCV lee imágenes de una cámara web.
2. **Detección de puntos corporales:** `HandDetector` usa MediaPipe Holistic para obtener puntos de pose, cara y manos. Si esa API no está disponible, intenta MediaPipe Tasks Holistic, y luego los detectores de manos de ambas APIs. El modo de solo manos puede producir características, pero no incluye pose ni cara. El fallback final de OpenCV no produce landmarks y, por tanto, no permite clasificar señas.
3. **Selección y normalización:** en el modo Holistic se elige una mano (la derecha si está detectada; en caso contrario, la izquierda), seis puntos de pose de hombros, codos y muñecas, y once puntos faciales. Las características por frame son 79 valores: pose y cara en coordenadas `x,y` normalizadas respecto al centro y ancho de hombros; forma de la mano expresada desde la muñeca y escalada por la distancia muñeca–nudillo medio; posición de la muñeca respecto a los hombros y una bandera de presencia de mano. No se utilizan las coordenadas `z` en este vector.
4. **Representación temporal:** el reconocimiento espera 30 frames en su buffer. Para cada predicción remuestrea la secuencia a 10 frames y concatena sus diferencias consecutivas (velocidades): `10 × 79 + 9 × 79 = 1.501` características.
5. **Clasificación y estabilización:** se escalan las características y se clasifican con el modelo del grupo activo. Se descartan predicciones con confianza inferior a `0.60`; la interfaz suaviza las salidas usando las últimas cinco predicciones.

La selección de una sola mano significa que el modelo actual no representa señas que requieran analizar simultáneamente ambas manos.

## Datos y entrenamiento

- El recolector captura 30 frames por muestra y guarda características normalizadas como archivos `.npy` bajo `Datos_Señas/`; no entrena directamente con imágenes.
- Las clases se separan en los grupos **letras** y **palabras** (y puede existir el grupo **ninguna/transición**). La asignación puede configurarse al capturar.
- `train_model.py` compara MLP, Random Forest, Gradient Boosting y SVM. Evalúa candidatos con validación cruzada, usando grupos de persona cuando hay más de un grupo; escala las características y vuelve a ajustar el candidato ganador con los datos disponibles. Guarda modelos, escaladores, clases y métricas en `modelo/`.
- Las capturas nuevas escriben metadatos de persona. Las muestras antiguas sin ese dato se consideran grupos separados por grabación. Para medir generalización a personas nuevas, las capturas deben identificar correctamente a cada persona; no basta con grabar varias muestras con el identificador predeterminado.

### Estado de los modelos incluidos

El `modelo/model_config.json` incluido registra un MLP para 27 clases de letras y otro para 3 palabras (`cocina`, `norma` y `oferta`). Sus métricas registradas son 6,7 % para letras y 88,9 % para palabras. No son garantías de rendimiento: el campo `test_accuracy` del archivo proviene de validación cruzada, no de un conjunto de prueba independiente. La evaluación de letras usa `LeaveOneGroupOut` con dos grupos; la de palabras usa `StratifiedKFold(3)` porque solo hay un grupo. En particular, el resultado bajo de letras indica que el modelo incluido no reconoce ese conjunto de forma fiable y conviene recolectar más datos variados y volver a evaluar.

## Bibliotecas y tecnologías

Las dependencias Python declaradas en `requirements.txt` son:

| Biblioteca | Uso en el proyecto |
|---|---|
| `opencv-python-headless` | Lectura y procesamiento de video, cámara y operaciones de imagen. |
| `mediapipe` | Detección de landmarks de pose, cara y manos mediante Holistic o Tasks. |
| `numpy` | Vectores de landmarks, normalización y secuencias. |
| `scikit-learn` | Clasificadores, escalado, validación cruzada y métricas. |
| `joblib` | Guardado y carga de modelos y escaladores. |
| `matplotlib` | Gráficas de comparación del entrenamiento. |
| `Pillow` | Presentación de imágenes de cámara en la interfaz Tkinter. |
| `pywin32` (solo Windows) | Acceso principal a las voces SAPI5 mediante `win32com` y `pythoncom`. |
| `pyttsx3` | Motor alternativo de síntesis de voz si SAPI5 directo no está disponible. |

La interfaz de escritorio está construida con **Tkinter**, que forma parte de la biblioteca estándar de Python. La síntesis de voz es una función complementaria, no forma parte del clasificador.

## Instalación y ejecución de la aplicación

Se recomienda Python 3.10 o superior. Desde la carpeta raíz del proyecto:

```bash
pip install -r requirements.txt
python main.py
```

`main.py` ofrece la interfaz completa, una interfaz simple de reconocimiento y opciones de consola para recolectar datos, entrenar y reconocer. En Windows, `Iniciar SignBridge.bat` abre directamente la interfaz completa.

Para entrenar los modelos con los datos disponibles:

```bash
python train_model.py
```

El reconocimiento requiere cámara, landmarks de MediaPipe y modelos entrenados compatibles en `modelo/`. No se debe asumir que los modelos incluidos son adecuados para uso general: su calidad depende de la cantidad, variedad y etiquetado de los datos propios.

## Hand Studio: editor de manos y generador SVG

El proyecto incluye **Hand Studio**, un editor visual independiente del clasificador. Permite crear y ajustar poses ilustradas de una mano y exportarlas como imágenes vectoriales SVG para la guía de señas. No reconoce señas desde la cámara ni cambia los modelos de aprendizaje automático.

Para abrirlo desde la aplicación, ve a **Guía de Señas**, selecciona una seña y pulsa **Crear / editar SVG**. El editor guarda las poses en `hand_studio_signbridge/hand_studio/poses.json`; al guardar desde esta integración también genera el SVG en `assets/svgs/` y actualiza el campo `svg` de esa seña en `signs_guide.json`. En la guía, pulsa **Actualizar** para recargar la vista previa. **Exportar todas** permite generar SVG para las poses del editor.

También se puede iniciar directamente desde la carpeta raíz del proyecto:

```bash
python hand_studio_signbridge/hand_studio/hand_editor.py
```

En Windows, el separador equivalente es `\`. Sin argumentos, el editor abre el `poses.json` de Hand Studio; opcionalmente admite las rutas y la seña inicial como argumentos: `hand_editor.py [poses.json] [seña] [carpeta_svg] [signs_guide.json]`. El editor está hecho con Tkinter y la biblioteca estándar de Python, por lo que no requiere bibliotecas adicionales del archivo `requirements.txt`.

## Página web estática de esta carpeta

La landing es independiente de la aplicación de reconocimiento. Está hecha con HTML, CSS y JavaScript vanilla; no requiere dependencias de build.

```text
landing/
├── index.html
├── css/styles.css
├── js/main.js
└── assets/
```

Para verla localmente, abre `index.html` en un navegador o desde la raíz del proyecto ejecuta:

```bash
npx serve landing
```

Al ser estática, puede desplegarse en Netlify, Vercel, GitHub Pages o un servidor Apache/Nginx. La landing no ejecuta el reconocedor Python ni requiere conexión con la cámara.
