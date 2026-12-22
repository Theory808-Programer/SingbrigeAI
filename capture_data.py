"""
SignBridge AI - Captura de Datos con Visualización
Permite grabar secuencias de 30 frames mostrando los puntos de reconocimiento
(pose, cara, manos) para verificar que todo funciona correctamente.
"""

import cv2
import numpy as np
import os
import time
from collections import deque

from hand_detector import HandDetector
import camera_utils
from preprocessing import construir_frame_desde_raw
from data_utils import write_sample_meta
from signs_catalog import set_category, GROUP_NUMBERS

# ─── Configuración ────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "Datos_Señas")
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
FRAMES_POR_MUESTRA = 30
RECORD_DELAY_MS = 1  # delay entre frames

os.makedirs(DATA_DIR, exist_ok=True)


def list_cameras(max_test=6):
    """Lista cámaras disponibles (incluidas USB)."""
    return camera_utils.list_cameras(max_test)


def ensure_class_dir(class_name):
    class_dir = os.path.join(DATA_DIR, class_name)
    os.makedirs(class_dir, exist_ok=True)
    # Contar muestras existentes
    samples = [d for d in os.listdir(class_dir) if os.path.isdir(os.path.join(class_dir, d))]
    next_sample = len(samples)
    sample_dir = os.path.join(class_dir, str(next_sample))
    os.makedirs(sample_dir, exist_ok=True)
    return sample_dir, next_sample


def main():
    if not camera_utils.cv2_gui_available():
        print("\n[AVISO] Esta version de OpenCV no puede abrir ventanas (GUI: NONE).")
        print("        La visualizacion de puntos en vivo no estara disponible aqui.")
        print("        Usa la interfaz grafica para ver los puntos:")
        print("            python main.py   ->  opcion 1 (Interfaz completa)")
        print("            pestana 'Captura de Datos'.")
        print("        Este script seguira guardando los datos sin ventana.\n")

    print("╔═══════════════════════════════════════════════╗")
    print("║   CAPTURA DE DATOS - SignBridge AI            ║")
    print("╠═══════════════════════════════════════════════╣")
    print("║  ESPACIO: Iniciar/Detener grabación           ║")
    print("║  S:      Cambiar clase                        ║")
    print("║  C:      Listar cámaras                       ║")
    print("║  R:      Reiniciar buffer                    ║")
    print("║  Q:      Salir                               ║")
    print("╚═══════════════════════════════════════════════╝")

    # Seleccionar cámara
    cams = list_cameras()
    saved = camera_utils.load_camera_index()
    if cams:
        print(f"\nCámaras detectadas: {cams}")
        default_idx = saved if saved in cams else cams[0]
        try:
            cam_idx = int(input(f"Selecciona índice de cámara [{default_idx}]: ") or default_idx)
        except EOFError:
            cam_idx = default_idx
    else:
        try:
            cam_idx = int(input("Índice de cámara [0]: ") or 0)
        except EOFError:
            cam_idx = 0

    cap = camera_utils.open_camera(cam_idx, width=CAMERA_WIDTH, height=CAMERA_HEIGHT)
    if not cap or not cap.isOpened():
        print(f"Error: No se pudo abrir cámara {cam_idx}")
        return
    camera_utils.save_camera_index(cam_idx)

    detector = HandDetector(max_hands=1, detection_confidence=0.7, tracking_confidence=0.5)
    print(f"\nBackend: {detector.backend}")

    # Clase
    class_name = input("\nNombre de la clase (letra/palabra/número 0-9): ").strip().lower()
    if not class_name:
        class_name = "test"
    if len(class_name) == 1 and class_name.isascii():
        if class_name.isdigit():
            capture_type = "Número"
        elif class_name.isalpha():
            capture_type = "Letra"
        else:
            capture_type = "Transición"
    else:
        capture_type = "Palabra"
    if capture_type == "Número":
        if class_name not in "0123456789":
            print("ERROR: En números solo se permiten dígitos del 0 al 9.")
            return
        set_category(class_name, GROUP_NUMBERS)

    person_id = input("ID de la persona que graba [P1]: ").strip() or "P1"

    sample_dir, sample_num = ensure_class_dir(class_name)
    print(f"Guardando en: {sample_dir} (persona {person_id})")

    frame_buffer = deque(maxlen=FRAMES_POR_MUESTRA)
    gui_ok = camera_utils.cv2_gui_available()
    recording = not gui_ok  # sin GUI, graba automaticamente
    frames_recorded = 0
    fps_time = time.time()
    fps = 0

    if not gui_ok:
        print("[INFO] Modo sin ventana: se graban muestras de forma continua.")
        print("       Presiona Ctrl+C para finalizar.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error leyendo frame")
            break

        # Extraer landmarks (una sola inferencia) y dibujar puntos
        data, results = detector.process_frame_full(frame)
        lm = detector.flat_from_data(data)

        # Dibujar landmarks (pose, cara seleccionada y manos)
        frame_vis = frame.copy()
        frame_vis = detector.draw_landmarks(frame_vis, results)

        # Actualizar buffer solo si hay mano (real o retenida por el detector)
        hand_ok = lm is not None and detector.has_hand_in_data(data)
        if hand_ok:
            frame_buffer.append(lm)
        else:
            # Mantener último frame si se pierde detección (suavizado visual)
            if len(frame_buffer) > 0:
                frame_buffer.append(frame_buffer[-1])

        # Calcular FPS
        now = time.time()
        fps = 1.0 / max(now - fps_time, 1e-3)
        fps_time = now

        h, w = frame_vis.shape[:2]

        # Overlay info
        overlay = frame_vis.copy()
        cv2.rectangle(overlay, (0, 0), (w, 120), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame_vis, 0.4, 0, frame_vis)

        # Estado
        status_text = "GRABANDO" if recording else "LISTO"
        status_color = (0, 0, 255) if recording else (0, 255, 0)
        cv2.putText(frame_vis, status_text, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)

        cv2.putText(frame_vis, f"Clase: {class_name}", (10, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(frame_vis, f"Capturando {capture_type}: {class_name}",
                    (10, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1)
        cv2.putText(frame_vis, f"Muestra: {sample_num}", (10, 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(frame_vis, f"FPS: {fps:.0f}", (w - 80, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # Buffer / grabación
        buf_count = len(frame_buffer)
        cv2.putText(frame_vis, f"Buffer: {buf_count}/{FRAMES_POR_MUESTRA}", (10, 95),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 255, 200), 1)

        if recording:
            cv2.putText(frame_vis, f"Grabados: {frames_recorded}/{FRAMES_POR_MUESTRA}", (200, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            # Barra de progreso
            bar_w = int((w - 20) * (frames_recorded / FRAMES_POR_MUESTRA))
            cv2.rectangle(frame_vis, (10, h - 25), (10 + bar_w, h - 10), (0, 0, 255), -1)
            cv2.rectangle(frame_vis, (10, h - 25), (w - 10, h - 10), (255, 255, 255), 2)

        # Instrucciones
        cv2.putText(frame_vis, "[ESPACIO] Grabar  |  [S] Cambiar clase  |  [Q] Salir",
                    (10, h - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

        # Mostrar ventana (si el build de OpenCV lo permite)
        if gui_ok:
            try:
                cv2.imshow("Captura de Datos - Verificación de Puntos", frame_vis)
                key = cv2.waitKey(1) & 0xFF
            except cv2.error:
                gui_ok = False
                recording = True
                print("[INFO] Sin GUI: grabando automaticamente. "
                      "Deten con Ctrl+C.")
                key = -1
        else:
            key = -1
            if recording and frames_recorded % 10 == 0:
                print(f"  [grabando] muestra {sample_num}, frame {frames_recorded}/{FRAMES_POR_MUESTRA}")

        if key == ord(' '):  # Espacio - grabar
            if recording:
                recording = False
                frames_recorded = 0
                print("Grabación detenida")
            else:
                # Reiniciar y empezar grabación
                frame_buffer.clear()
                recording = True
                frames_recorded = 0
                print(f"Iniciando grabación de {FRAMES_POR_MUESTRA} frames...")

        # Guardar frames cuando está grabando y hay mano
        if recording and hand_ok:
            # Guardar frame actual ya normalizado
            frame_path = os.path.join(sample_dir, f"{frames_recorded}.npy")
            np.save(frame_path, construir_frame_desde_raw(lm).astype(np.float64))
            frames_recorded += 1

            if frames_recorded >= FRAMES_POR_MUESTRA:
                try:
                    from data_utils import write_sample_meta
                    write_sample_meta(sample_dir, person_id, class_name)
                except Exception as e:
                    print(f"No se pudo guardar metadatos: {e}")
                recording = False
                print("Muestra guardada")
                # Nueva muestra para la misma clase
                sample_dir, sample_num = ensure_class_dir(class_name)
                frame_buffer.clear()
                print(f"Siguiente muestra: {sample_num}")

        elif key == ord('s'):  # Cambiar clase
            class_name = input("\nNueva clase: ").strip().lower() or class_name
            if len(class_name) == 1 and class_name.isascii() and class_name.isdigit():
                if class_name not in "0123456789":
                    print("Clase inválida: usa un dígito del 0 al 9.")
                    continue
                capture_type = "Número"
            elif len(class_name) == 1 and class_name.isascii() and class_name.isalpha():
                capture_type = "Letra"
            elif len(class_name) > 1:
                capture_type = "Palabra"
            else:
                capture_type = "Transición"
            from signs_catalog import set_category, GROUP_NUMBERS
            if capture_type == "Número":
                set_category(class_name, GROUP_NUMBERS)
            sample_dir, sample_num = ensure_class_dir(class_name)
            print(f"Cambiado a clase '{class_name}' -> {sample_dir}")
            frame_buffer.clear()
            recording = False

        elif key == ord('c'):  # Listar cámaras
            cams = list_cameras()
            print(f"Cámaras disponibles: {cams}")

        elif key == ord('r'):  # Reiniciar buffer
            frame_buffer.clear()
            print("Buffer reiniciado")

        elif key == ord('q'):  # Salir
            break

    cap.release()
    detector.close()
    try:
        cv2.destroyAllWindows()
    except Exception:
        pass
    print("\nCaptura finalizada.")


if __name__ == "__main__":
    main()
