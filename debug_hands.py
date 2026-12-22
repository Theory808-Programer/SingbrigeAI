"""
Diagnostico de deteccion de manos - Ejecutar en Windows
"""
import cv2
import numpy as np
import sys
import os
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

print("=" * 50)
print("  DIAGNOSTICO DE DETECCION DE MANOS")
print("=" * 50)

# 1. Verificar mediapipe
try:
    import mediapipe as mp
    print(f"[OK] mediapipe {mp.__version__}")
    print(f"     solutions API: {hasattr(mp, 'solutions')}")
except ImportError:
    print("[FALTA] mediapipe no instalado")
    sys.exit(1)

# 2. Verificar opencv
print(f"[OK] opencv {cv2.__version__}")
has_gui = hasattr(cv2, 'imshow') and cv2.getBuildInformation().find('GTK') >= 0
print(f"     GUI soportada: {has_gui}")

# 3. Tasks API
print("\n--- Probando mediapipe tasks ---")
try:
    mp_base = None
    for p in mp.__path__:
        candidate = os.path.join(p, "tasks", "python")
        if os.path.isdir(candidate):
            mp_base = candidate
            break

    vision_dir = os.path.join(mp_base, "vision")
    core_dir = os.path.join(mp_base, "vision", "core")
    sys.path.insert(0, vision_dir)
    if os.path.isdir(core_dir):
        sys.path.insert(0, core_dir)

    from hand_landmarker import HandLandmarker, HandLandmarkerOptions
    from vision_task_running_mode import VisionTaskRunningMode
    from mediapipe.tasks.python import BaseOptions
    from mediapipe import Image as MPImage, ImageFormat

    model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")
    print(f"  Modelo: {model_path} ({os.path.getsize(model_path)} bytes)")

    # Probar con VIDEO mode
    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=VisionTaskRunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.3,
        min_hand_presence_confidence=0.3,
        min_tracking_confidence=0.3,
    )
    landmarker = HandLandmarker.create_from_options(options)
    print("[OK] Tasks API con VIDEO mode")

except Exception as e:
    print(f"[FALLO] Tasks API: {e}")
    sys.exit(1)

# 4. Probar camara
print("\n--- Probando camara ---")
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("[FALLO] No se pudo abrir la camara")
    sys.exit(1)

w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)
print(f"[OK] Camara: {w}x{h} @ {fps:.0f}fps")

# 5. Analizar frames
print("\n--- Analizando frames (muestra tu mano a la camara) ---")
timestamp_ms = 0
detected_any = False
hand_detected_count = 0

for i in range(60):
    ret, frame = cap.read()
    if not ret:
        continue

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    brightness = frame_rgb.mean()

    # Timestamp monotonico basado en tiempo real
    timestamp_ms = int(time.time() * 1000)

    mp_img = MPImage(image_format=ImageFormat.SRGB, data=frame_rgb)

    try:
        result = landmarker.detect_for_video(mp_img, timestamp_ms)
        has_hand = bool(result.hand_landmarks and len(result.hand_landmarks) > 0)
        num_lm = len(result.hand_landmarks[0]) if has_hand else 0
    except Exception as e:
        has_hand = False
        num_lm = 0
        if i < 5:
            print(f"  Frame {i}: ERROR: {e}")

    if has_hand:
        detected_any = True
        hand_detected_count += 1

    if i < 10 or has_hand or i % 10 == 0:
        status = f"MANO: {num_lm} landmarks" if has_hand else "sin mano"
        print(f"  Frame {i:3d}: {status:25s} | brillo={brightness:.0f}")

    # Guardar frame con mano detectada
    if has_hand:
        cv2.imwrite("_last_detected.jpg", frame)
        print(f"  >>> Frame guardado como _last_detected.jpg")

cap.release()
landmarker.close()

print("\n" + "=" * 50)
print(f"  RESULTADO: {hand_detected_count}/60 frames con mano detectada")
if detected_any:
    print("  La deteccion FUNCIONA.")
    print("  Revisa _last_detected.jpg")
else:
    print("  La deteccion NO funciono.")
    print("  Soluciones:")
    print("    1. Verificar que la camara funciona (abre la camara del sistema)")
    print("    2. Asegurar buena iluminacion")
    print("    3. Mostrar la mano completa en el encuadre")
print("=" * 50)
