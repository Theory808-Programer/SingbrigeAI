# SignBridge AI

Sistema de reconocimiento en tiempo real de Lenguaje de Señas Venezolano (LSV) construido con MediaPipe Tasks API, OpenCV y clasificadores propios en `scikit-learn` (MLP), con interfaz gráfica de escritorio, guías visuales SVG generadas por código y síntesis de voz (TTS).

## Características principales

* **Tres modelos independientes por categoría** (`MLPClassifier` + `StandardScaler` en `modelo/`):

| Categoría | Tipo | Clases | Grabaciones | Exactitud CV (`StratifiedGroupKFold(5)`) |
| :--- | :--- | :--- | :---: | :---: |
| **Letras** | Estático | 27 (`a–z`, `ñ`) | 849 | 96,6 % |
| **Números** | Estático | 9 (`1–9`) | 270 | 99,8 % |
| **Palabras** | Secuencia (movimiento) | 4 (`10`, `chao`, `como estas`, `hola`) | 120 | 96,7 % |

*Nota: `como estas` corresponde al nombre interno de la clase sin tilde ni signos de interrogación. La validación cruzada se agrupa **por grabación** para evitar fuga de datos entre cuadros del mismo video.*

* **Detección robusta con respaldo automático:** utiliza `holistic_landmarker.task` como detector principal y cambia automáticamente a `hand_landmarker.task` si el modelo holístico no está disponible (`hand_detector.py`). **[Añadir una frase breve indicando cómo `preprocessing.py` completa los puntos de cuerpo y rostro cuando actúa el respaldo, p. ej., relleno con ceros o vector alternativo.]**
* **Normalización invariante (`shoulders_hand_xy_v1`):** convierte 120 coordenadas crudas por cuadro en 79 características independientes de la distancia y la posición. Para secuencias de palabras procesa ventanas de 19 cuadros (1 501 características temporales, `19 × 79`). 
* **Guías visuales y herramientas propias:** catálogo de referencias en `assets/svgs/`, motor de renderizado (`svg_engine.py`), editor y benchmark de poses (`hand_studio_signbridge/`) y página de presentación estática (`landing/`).
* **Salida de voz:** lectura en tiempo real de las señas reconocidas mediante `pyttsx3` (`tts_manager.py`).

## Arquitectura del pipeline

1. **Captura:** video desde cámara web (640 × 480) con OpenCV.
2. **Detección de landmarks:** MediaPipe Tasks (`.task` / `.tflite`) extrae 40 puntos por cuadro (8 de cuerpo, 11 de rostro y 21 de la mano visible).
3. **Preprocesamiento:** `preprocessing.py` normaliza las coordenadas al formato `shoulders_hand_xy_v1` (79 valores por cuadro).
4. **Clasificación:** redes neuronales MLP (capas ocultas de 256, 128 y 64 neuronas) evaluadas por grabación mediante `StratifiedGroupKFold(5)`.
5. **Salida:** visualización en tiempo real y síntesis de voz al superar el umbral de confianza y estabilidad.

## Estructura del proyecto

```text
├── main.py                    # Menú y punto de entrada principal
├── gui.py                     # Interfaz gráfica principal
├── recognize_gui.py           # Reconocimiento con interfaz gráfica simplificada
├── recognize.py               # Reconocimiento por consola
├── hand_detector.py           # Wrapper de MediaPipe Tasks (Holistic / Hand)
├── preprocessing.py           # Normalización shoulders_hand_xy_v1
├── train_model.py             # Entrenamiento y validación cruzada por grabación
├── capture_data.py            # Captura de nuevas muestras
├── svg_engine.py              # Motor de guías visuales SVG
├── tts_manager.py             # Síntesis de voz (pyttsx3)
├── modelo/                    # Modelos activos (.joblib), escaladores, JSON y gráficos
├── assets/svgs/               # Ilustraciones SVG de referencia
├── hand_studio_signbridge/    # Editor y benchmark de poses de mano
├── landing/                   # Landing page estática del proyecto
└── docs/                      # Ficha técnica del modelo
```

## Requisitos e instalación

* Python **3.10 o superior**.
* Cámara web funcional.
* **Linux:** `pyttsx3` requiere un motor de síntesis de voz del sistema (por ejemplo, `espeak-ng`).

```bash
# Crear y activar entorno virtual
python -m venv .venv

# Linux / macOS
source .venv/bin/activate

# Windows
.venv\Scripts\activate

# Instalar dependencias
pip install -r requirements.txt
```

## Uso rápido

> **Recomendado para empezar:** `python gui.py`.

```bash
# Menú principal (punto de entrada unificado)
python main.py

# Interfaz gráfica principal
python gui.py

# Reconocimiento directo con GUI simplificada
python recognize_gui.py

# Reconocimiento por consola
python recognize.py

# Reentrenar los modelos con capturas propias en Datos_Señas/
python train_model.py
```

En **Windows** también están disponibles los lanzadores rápidos:
* `Iniciar SignBridge.bat`
* `Iniciar Reconocimiento Simple.bat`
* `Iniciar Menu Consola.bat`

## Notas sobre datos y modelos

* El dataset local de entrenamiento (`Datos_Señas/`, ~156 MB) no se incluye en este repositorio.
* Los tres pares de modelos entrenados activos (`modelo/*_mlp.joblib` y `modelo/*_scaler.joblib`) y los paquetes de MediaPipe (`*.task`) sí están incluidos, por lo que el proyecto puede ejecutarse directamente tras instalar las dependencias.
* **Compatibilidad de modelos:** los archivos `.joblib` deben cargarse con una versión de `scikit-learn` compatible con la especificada en `requirements.txt` para evitar advertencias o errores de deserialización.
* **Codificación de rutas:** si decides reentrenar con datos propios, ten en cuenta que el nombre de carpeta `Datos_Señas/` incluye la letra `ñ`; funciona correctamente en entornos UTF-8, aunque puede dar problemas en consolas antiguas con otra codificación.

## Limitaciones conocidas

* **Vocabulario actual:** el sistema cubre 27 letras, 9 números (`1–9`) y 4 palabras/expresiones (`10`, `chao`, `como estas`, `hola`).
* **Condiciones de captura:** la precisión puede degradarse con poca iluminación, desenfoque de movimiento, oclusión de los hombros o manos fuera del encuadre de la cámara.

## Licencia

**[Indicar licencia del proyecto, p. ej., MIT, Apache-2.0, o uso académico/personal.]**