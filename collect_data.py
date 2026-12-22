"""
SignBridge AI - Recolector de Datos
Captura landmarks de mano via webcam y los guarda como .npy
"""

import cv2
import numpy as np
import os
import time

from hand_detector import HandDetector
import camera_utils
from signs_catalog import (
    GROUP_LETTERS, GROUP_WORDS, auto_group, group_label, set_category,
)
from data_utils import write_sample_meta

# ─── Configuracion ────────────────────────────────────────────────
DATA_DIR = os.path.join(os.path.dirname(__file__), "Datos_Señas")
FRAMES_POR_MUESTRA = 30
MUESTRAS_POR_CLASE = 30
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480


class DataCollector:
    def __init__(self, camera_index=None):
        self.detector = HandDetector(max_hands=1, detection_confidence=0.5, tracking_confidence=0.5)
        print(f"Backend de deteccion: {self.detector.backend}")
        if camera_index is None:
            camera_index = camera_utils.load_camera_index()
        self.cap = camera_utils.open_camera(camera_index,
                                            width=CAMERA_WIDTH,
                                            height=CAMERA_HEIGHT)
        if not self.cap or not self.cap.isOpened():
            raise RuntimeError(f"No se pudo abrir la camara con indice {camera_index}.")

    def capture_frame_manual(self, class_name):
        """Captura frames manualmente con ESPACIO. Retorna True si se guardo la muestra."""
        class_dir = os.path.join(DATA_DIR, class_name)
        existing = len(
            [d for d in os.listdir(class_dir) if os.path.isdir(os.path.join(class_dir, d))]
        )
        muestra_idx = existing
        sample_dir = os.path.join(class_dir, str(muestra_idx))
        os.makedirs(sample_dir, exist_ok=True)

        frames_capturados = 0

        while True:
            ret, frame = self.cap.read()
            if not ret:
                continue

            has_hand = self.detector.has_hand(frame)
            display = frame.copy()

            hand_color = (0, 255, 0) if has_hand else (0, 0, 255)
            hand_text = "Mano detectada" if has_hand else "Mostra tu mano"
            cv2.putText(display, hand_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, hand_color, 2)

            cv2.putText(
                display,
                f"Clase: {class_name.upper()} | Muestra {muestra_idx+1}",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2,
            )
            cv2.putText(
                display,
                f"Frames: {frames_capturados}/{FRAMES_POR_MUESTRA} | [ESPACIO] Capturar frame",
                (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1,
            )

            cv2.imshow("SignBridge - Captura de Datos", display)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                return False

            elif key == ord(" "):
                if not has_hand:
                    print("  No se detecto mano. Intenta de nuevo.")
                    continue

                landmarks_final = None
                for _ in range(3):
                    ret2, frame2 = self.cap.read()
                    if ret2:
                        lm = self.detector.extract_landmarks_flat(frame2)
                        if lm is not None:
                            landmarks_final = lm

                if landmarks_final is not None:
                    np.save(os.path.join(sample_dir, f"{frames_capturados}.npy"),
                            construir_frame_desde_raw(landmarks_final))
                    frames_capturados += 1
                    print(f"  Frame {frames_capturados}/{FRAMES_POR_MUESTRA} guardado")
                else:
                    print("  No se pudo capturar. Intenta de nuevo.")

                if frames_capturados >= FRAMES_POR_MUESTRA:
                    try:
                        write_sample_meta(sample_dir, "P1", class_name)
                    except Exception:
                        pass
                    print(f"  Muestra {muestra_idx + 1} completada.")
                    return True

        return False

    def collect_class(self, class_name):
        """Recolecta todas las muestras para una clase dada."""
        class_dir = os.path.join(DATA_DIR, class_name)
        os.makedirs(class_dir, exist_ok=True)

        existing = len(
            [d for d in os.listdir(class_dir) if os.path.isdir(os.path.join(class_dir, d))]
        )

        print(f"\n{'='*50}")
        print(f"  Clase: {class_name.upper()}")
        print(f"  Muestras existentes: {existing}/{MUESTRAS_POR_CLASE}")
        print(f"  Frames por muestra: {FRAMES_POR_MUESTRA}")
        print(f"{'='*50}")
        print(f"  Presiona [ESPACIO] para capturar cada frame")
        print(f"  Presiona [Q] para salir")
        print(f"{'='*50}")

        if existing >= MUESTRAS_POR_CLASE:
            print(f"  Ya tienes {MUESTRAS_POR_CLASE} muestras. Saltando...")
            return

        for muestra_idx in range(existing, MUESTRAS_POR_CLASE):
            print(f"\n  Muestra {muestra_idx + 1}/{MUESTRAS_POR_CLASE}")
            result = self.capture_frame_manual(class_name)
            if not result:
                print("  Captura cancelada.")
                return

        print(f"\n  Clase '{class_name}' completada con {MUESTRAS_POR_CLASE} muestras.")

    def run(self):
        """Bucle principal de recoleccion."""
        print("\n╔══════════════════════════════════════════════╗")
        print("║   SignBridge AI - Recolector de Datos        ║")
        print("╠══════════════════════════════════════════════╣")
        print("║  [Q] Salir                                  ║")
        print("║  [N] Nueva clase (ingresar nombre)          ║")
        print("║  [ESPACIO] Capturar frame (dentro de clase) ║")
        print("╚══════════════════════════════════════════════╝")

        while True:
            ret, frame = self.cap.read()
            if not ret:
                break

            display = frame.copy()
            cv2.putText(
                display,
                "[N] Nueva clase | [Q] Salir",
                (10, CAMERA_HEIGHT - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )
            cv2.imshow("SignBridge - Captura de Datos", display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("n"):
                class_name = input("\nNombre de la seña (ej: hola, gracias, ayuda): ").strip().lower()
                if class_name:
                    sugerido = auto_group(class_name)
                    tipo = input(
                        "Tipo de seña - [1] Letra  [2] Palabra común "
                        f"(Enter = {group_label(sugerido)}): "
                    ).strip()
                    if tipo == "1":
                        grupo = GROUP_LETTERS
                    elif tipo == "2":
                        grupo = GROUP_WORDS
                    else:
                        grupo = sugerido
                    set_category(class_name, grupo)
                    print(f"  '{class_name}' clasificada como {group_label(grupo)}.")
                    self.collect_class(class_name)

        self.cleanup()

    def cleanup(self):
        self.cap.release()
        cv2.destroyAllWindows()
        self.detector.close()


if __name__ == "__main__":
    collector = DataCollector()
    try:
        collector.run()
    except KeyboardInterrupt:
        collector.cleanup()
        print("\nCaptura interrumpida.")
