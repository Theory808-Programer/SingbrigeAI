# Ficha técnica del modelo de detección — SignBridge AI

## 1. Archivos `.task` (MediaPipe)

Un archivo `.task` es un paquete de MediaPipe (Google) en formato ZIP que agrupa redes neuronales preentrenadas en TensorFlow Lite (`.tflite`). No contienen datos del proyecto ni fueron entrenados en él; se usan como primera etapa para convertir cada cuadro de video en coordenadas de puntos (*landmarks*).

* **`holistic_landmarker.task` (13,7 MB):** detector principal (cuerpo, rostro y manos).
* **`hand_landmarker.task` (7,8 MB):** detector de respaldo si el modelo holístico no está disponible (ver `hand_detector.py`).

## 2. Recorrido de los datos

1. **Cámara:** captura de video (640 × 480).
2. **Detección (`.task`):** MediaPipe entrega coordenadas `x, y, z` relativas al frame.
3. **Selección de puntos (`hand_detector.py`):** 40 puntos por cuadro (8 de cuerpo, 11 de rostro y 21 de la mano detectada) → **120 valores crudos** (`40 × 3`).
4. **Normalización (`preprocessing.py` / `shoulders_hand_xy_v1`):** convierte los 120 valores en **79 valores** invariantes a distancia y posición, descartando `z` y caderas:
   * `0–11`: hombros, codos y muñecas (relativos al centro de hombros, en anchos de hombro).
   * `12–33`: rostro (misma referencia de cuerpo).
   * `34–75`: forma de la mano (21 puntos `x, y` relativos a la muñeca, escalados por la distancia muñeca–nudillo del dedo medio).
   * `76–77`: posición de la muñeca respecto al centro de hombros.
   * `78`: indicador de presencia de mano (`1` o `0`).
5. **Clasificación:** clasificadores `MLPClassifier` de `scikit-learn` (capas ocultas 256, 128 y 64) con `StandardScaler`, uno por grupo (`letras`, `numeros`, `palabras`).

## 3. Clasificadores entrenados (`modelo/model_config.json`)

| Grupo | Modo | Entrada | Clases | Grabaciones | Exactitud CV (`StratifiedGroupKFold(5)`) |
| --- | --- | --- | --- | ---: | ---: |
| **Letras** | Estático | 42 valores (forma de mano) | 27 (`a`–`z`, `ñ`) | 849 | **96,6%** (`0.9658`) |
| **Números** | Estático | 42 valores (forma de mano) | 9 (`1`–`9`) | 270 | **99,8%** (`0.9981`) |
| **Palabras** | Secuencia | 1 501 valores (10 cuadros remuestreados de 79 + 9 diferencias) | 4 (`10`, `chao`, `como estas`, `hola`) | 120 | **96,7%** (`0.9667`) |

*Nota:* en el grupo `palabras`, el número `10` se modela como secuencia porque requiere movimiento. En validación por grabación (`StratifiedGroupKFold(5)`), el archivo `model_config.json` deja constancia de muestras insuficientes de `P2` en letras y de `P1, P2` en palabras.
