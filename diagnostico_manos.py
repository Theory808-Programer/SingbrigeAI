"""Diagnostico de deteccion de manos (HandLandmarker, MediaPipe Tasks).

Compara, sobre los MISMOS frames de tu camara, varias formas de detectar la mano:
la configuracion de tu sistema (modo VIDEO, confianza 0.4) contra modo IMAGE, confianza
mas baja y giros de 90/180/270 grados. Asi se ve cual recupera la mano en la postura problematica.

Uso (desde la carpeta que contiene hand_landmarker.task):
    python diagnostico_manos.py [camara=0] [segundos=12]

Pon la mano en la postura que falla y mantenla quieta hasta que termine. Pulsa q para salir antes.
Los frames que ninguna variante detecta se guardan in ./fallos_deteccion/ for revisarlos.
"""
import os
import sys
import time

import cv2
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
MODELO = os.path.join(BASE, "hand_landmarker.task")

R180 = cv2.ROTATE_180
R90H = cv2.ROTATE_90_CLOCKWISE
R90A = cv2.ROTATE_90_COUNTERCLOCKWISE

# nombre, rotacion, confianza, modo
VARIANTES = [
    ("sistema: video 0.4", None, 0.4, "video"),
    ("imagen 0.5", None, 0.5, "image"),
    ("imagen 0.3", None, 0.3, "image"),
    ("giro 180 (imagen 0.3)", R180, 0.3, "image"),
    ("giro 90 horario (imagen 0.3)", R90H, 0.3, "image"),
    ("giro 90 antihorario (imagen 0.3)", R90A, 0.3, "image"),
]


def a_original(pts, rot):
    """Lleva landmarks normalizados de la imagen girada a la imagen original."""
    p = pts.copy()
    x, y = pts[:, 0].copy(), pts[:, 1].copy()
    if rot == R180:
        p[:, 0], p[:, 1] = 1 - x, 1 - y
    elif rot == R90H:
        p[:, 0], p[:, 1] = y, 1 - x
    elif rot == R90A:
        p[:, 0], p[:, 1] = 1 - y, x
    return p


def crear_detector(conf, modo):
    from mediapipe.tasks import python as mp_tasks
    from mediapipe.tasks.python import vision
    return vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=MODELO),
        running_mode=vision.RunningMode.VIDEO if modo == "video" else vision.RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=conf,
        min_hand_presence_confidence=conf,
        min_tracking_confidence=conf,
    ))


def main():
    import mediapipe as mp

    cam = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    segundos = float(sys.argv[2]) if len(sys.argv) > 2 else 12.0

    if not os.path.exists(MODELO):
        print(f"No encuentro {MODELO}. Copia hand_landmarker.task junto a este script.")
        return

    detectores = [crear_detector(conf, modo) for _, _, conf, modo in VARIANTES]
    aciertos = [0] * len(VARIANTES)
    errores = {}
    rescatables = 0
    sin_ninguna = 0
    guardados = 0
    os.makedirs(os.path.join(BASE, "fallos_deteccion"), exist_ok=True)

    cap = cv2.VideoCapture(cam)
    if not cap.isOpened():
        print(f"No pude abrir la camara {cam}.")
        return

    ventana = True
    ts_last = 0
    total = 0
    t0 = time.time()
    print(f"Analizando {segundos:.0f} s. Mantén la mano in la postura problematica...")

    while time.time() - t0 < segundos:
        ok, frame = cap.read()
        if not ok:
            continue
        total += 1
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        ts = max(int(time.time() * 1000), ts_last + 1)
        ts_last = ts

        detectado = [None] * len(VARIANTES)
        for i, (nombre, rot, conf, modo) in enumerate(VARIANTES):
            datos = rgb if rot is None else np.ascontiguousarray(cv2.rotate(rgb, rot))
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=datos)
            try:
                res = detectores[i].detect_for_video(img, ts) if modo == "video" else detectores[i].detect(img)
            except Exception as e:
                errores.setdefault(nombre, str(e))
                continue
            if res.hand_landmarks:
                aciertos[i] += 1
                detectado[i] = [a_original(np.array([(l.x, l.y, l.z) for l in h]), rot)
                                for h in res.hand_landmarks]

        sistema_ok = detectado[0] is not None
        alguna = any(d is not None for d in detectado)
        if not sistema_ok and alguna:
            rescatables += 1
        if not alguna:
            sin_ninguna += 1
            if guardados < 10:
                cv2.imwrite(os.path.join(BASE, "fallos_deteccion", f"frame_{total:04d}.jpg"), frame)
                guardados += 1

        if ventana:
            try:
                h, w = frame.shape[:2]
                vis = frame.copy()
                usado = next((i for i, d in enumerate(detectado) if d is not None), None)
                if usado is None:
                    texto, color = "NINGUNA variante detecta la mano", (0, 0, 255)
                else:
                    texto, color = VARIANTES[usado][0], (0, 200, 0)
                    for mano in detectado[usado]:
                        for px, py, _ in mano:
                            cv2.circle(vis, (int(px * w), int(py * h)), 3, (0, 255, 200), -1)
                cv2.putText(vis, texto, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                cv2.imshow("diagnostico_manos (q = salir)", vis)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            except Exception:
                ventana = False

    cap.release()
    try:
        cv2.destroyAllWindows()
    except Exception:
        pass
    for d in detectores:
        try:
            d.close()
        except Exception:
            pass

    if total == 0:
        print("No se leyeron frames.")
        return

    print(f"\nFrames analizados: {total}")
    print(f"{'variante':38s} {'con mano':>9s} {'%':>6s}")
    for (nombre, *_), a in zip(VARIANTES, aciertos):
        print(f"{nombre:38s} {a:9d} {100 * a / total:5.1f}%")
    print(f"\nFrames que tu sistema pierde pero otra variante recupera: {rescatables} ({100 * rescatables / total:.1f}%)")
    print(f"Frames que ninguna variante detecta: {sin_ninguna} ({100 * sin_ninguna / total:.1f}%)")
    if errores:
        print("\nErrores al detectar (esto es lo que tu codigo actual esconde con 'except: pass'):")
        for k, v in errores.items():
            print(f"  {k}: {v}")

    print("\nLectura rapida:")
    if aciertos[1] > aciertos[0] * 1.15:
        print("- 'imagen' detecta bastante mas que 'video': el seguimiento (modo VIDEO) se atasca. "
              "Usa modo IMAGE al menos en la pasada girada.")
    if aciertos[3] > aciertos[2] * 1.15:
        print("- El giro de 180 grados recupera frames: the reintento girado is util.")
    if aciertos[4] > aciertos[2] * 1.15 or aciertos[5] > aciertos[2] * 1.15:
        print("- Un giro de 90 grados recupera frames: la mano esta mas lateral que invertida; agrega ese giro.")
    if aciertos[2] > aciertos[1] * 1.15:
        print("- Bajar la confianza a 0.3 ayuda.")
    if sin_ninguna > 0.3 * total:
        print("- Muchos frames no se detectan con ninguna variante: revisa ./fallos_deteccion/ "
              "(mano cortada por el borde, muy cerca o lejos, borrosa o con poca luz in la mano).")


if __name__ == "__main__":
    main()
