# Reconocimiento de señas con movimiento

Oct 27, 2026 · @Julio

## El problema: misma forma de mano, distinto movimiento

Una sola imagen no basta para distinguir señas que comparten la forma de la mano y se diferencian solo por el movimiento. Si usas un reconocedor basado en landmarks (por ejemplo MediaPipe), hay que pasar de clasificar **fotogramas** a clasificar **secuencias**.

## Qué cambiar

Cinco cambios llevan el sistema de reconocer una pose a reconocer un gesto con movimiento.

1. **Usa una ventana de tiempo, no un frame.** Guarda los landmarks de los últimos N frames (por ejemplo 30, aproximadamente 1 segundo) y clasifica la secuencia completa. Remuestrea cada seña a una longitud fija para que la velocidad de ejecución no afecte.
2. **Añade características de movimiento.** Además de las posiciones de los 21 puntos de cada mano, incluye:
   - Posiciones normalizadas respecto a la muñeca (forma) y respecto al cuerpo o la cara (ubicación).
   - La diferencia entre frames (velocidad) y la trayectoria de la muñeca o de la punta del índice.
   - La dirección del movimiento (arriba/abajo, círculo, vaivén).
3. **Elige un modelo temporal.**
   - Con pocos datos: DTW con kNN, o un clasificador sobre características resumidas de la trayectoria.
   - Con más datos: LSTM/GRU, una CNN 1D o un Transformer pequeño sobre la secuencia de landmarks.
4. **Separa por tipo de seña.** Un enfoque práctico y robusto combina tres piezas:
   - Un clasificador estático para la forma de la mano.
   - Un detector de movimiento (si la mano se mueve más que un umbral).
   - Un clasificador de secuencia solo para las señas dinámicas.
5. **Segmenta inicio y fin.** Detecta cuándo empieza y termina una seña mediante la velocidad de la mano (quieta, luego movimiento, luego quieta), para no clasificar las transiciones entre señas.

## Datos

Las señas dinámicas necesitan muchas muestras con variedad de velocidad, tamaño de movimiento y personas.

- Graba muchas muestras de cada seña dinámica, con distinta velocidad, tamaño de movimiento y personas.
- Incluye ambas manos y, si puedes, los landmarks de pose (hombros y cara): la ubicación de la mano respecto al cuerpo también distingue señas.
- En lengua de señas el significado depende de forma, ubicación, **movimiento**, orientación y a veces la expresión facial. Si dos señas siguen confundiéndose, probablemente difieran en alguno de esos parámetros.

## Script: extraer landmarks desde videos

Este script convierte un video en una secuencia de landmarks (ambas manos + torso superior) lista para entrenar. Usa MediaPipe Holistic y OpenCV (`pip install mediapipe opencv-python numpy`).

```python
import argparse
import csv
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

# nariz, hombros, codos, muñecas
POSE_IDX = [0, 11, 12, 13, 14, 15, 16]


def hand_vec(hand):
    if hand is None:
        return np.zeros(63, dtype=np.float32)
    return np.array([[p.x, p.y, p.z] for p in hand.landmark], dtype=np.float32).ravel()


def pose_vec(pose):
    if pose is None:
        return np.zeros(len(POSE_IDX) * 3, dtype=np.float32)
    pts = [[pose.landmark[i].x, pose.landmark[i].y, pose.landmark[i].z] for i in POSE_IDX]
    return np.array(pts, dtype=np.float32).ravel()


def extract(video_path):
    """Devuelve (frames x 147) y los fps del video."""
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    with mp.solutions.holistic.Holistic(static_image_mode=False, model_complexity=1) as holistic:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            res = holistic.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            frames.append(np.concatenate([
                hand_vec(res.left_hand_landmarks),
                hand_vec(res.right_hand_landmarks),
                pose_vec(res.pose_landmarks),
            ]))
    cap.release()
    return np.stack(frames), fps


def resample(seq, n=30):
    """Lleva cualquier secuencia a n frames (usar al entrenar)."""
    idx = np.linspace(0, len(seq) - 1, n).round().astype(int)
    return seq[idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--labels", help="CSV con columnas inicio_s,fin_s,etiqueta")
    ap.add_argument("--out", default="dataset")
    args = ap.parse_args()

    data, fps = extract(args.video)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(args.video).stem

    if not args.labels:
        np.save(out / f"{stem}_completo.npy", data)
        print(f"{len(data)} frames guardados")
        return

    with open(args.labels, newline="", encoding="utf-8") as f:
        for i, row in enumerate(csv.DictReader(f)):
            a = int(float(row["inicio_s"]) * fps)
            b = int(float(row["fin_s"]) * fps)
            seg = data[a:b]
            if len(seg) == 0:
                continue
            np.save(out / f"{row['etiqueta']}_{stem}_{i:03d}.npy", seg)
            print(f"{row['etiqueta']}: {len(seg)} frames")


if __name__ == "__main__":
    main()
```

Uso: `python extraer.py abecedario1.mp4 --labels abecedario1.csv --out dataset`. El CSV lleva un tramo por letra:

```csv
inicio_s,fin_s,etiqueta
0.0,1.8,A
1.8,3.5,B
3.5,5.2,C
```

- Cada `.npy` guarda una letra como matriz (frames × 147): 63 por mano izquierda, 63 por mano derecha y 21 de torso superior; los ceros indican mano no detectada.
- Si el video está en espejo, intercambia izquierda y derecha antes de entrenar.
- Antes de entrenar, normaliza respecto a la muñeca (forma) y a los hombros (ubicación), y usa `resample` para igualar la longitud.

En SignBridge, el importador de video usa `HandDetector` y el mismo formato de landmarks que el entrenamiento existente: 120 valores crudos por frame con Holistic o 63 valores con detección de solo manos. Al usar `--project-format`, cada fila del CSV crea o reutiliza la clase `Datos_Señas/<etiqueta>/` y guarda una muestra numerada dentro de ella. La clase también queda registrada automáticamente en el catálogo, lista para **Iniciar entrenamiento**. Cada segmento debe tener mano detectada en al menos el 80% de sus frames. No se debe mezclar esta salida con secuencias de 147 valores del ejemplo independiente anterior.

El importador acepta también CSV con columnas `Letra / Seña`, `Inicio (segundos)` y `Fin (segundos)`, incluso si incluyen columnas adicionales `Inicio (mm:ss)` y `Fin (mm:ss)`. Los tiempos seleccionados deben ser los de segundos.

## Siguiente paso

Faltan dos datos para concretar el enfoque y dar un ejemplo de código.

- [x] ¿Es un proyecto de reconocimiento con cámara?
- [x] ¿Qué lengua de señas usas?
