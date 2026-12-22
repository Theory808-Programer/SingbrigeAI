"""
SignBridge AI - Reconocimiento en Tiempo Real
Carga el modelo entrenado (scikit-learn) y reconoce senas en vivo desde la webcam.
"""

import cv2
import numpy as np
import json
import os
import time
from collections import deque
from joblib import load

from hand_detector import HandDetector
import camera_utils
from signs_catalog import GROUP_LETTERS, GROUP_WORDS, GROUP_NUMBERS, group_label
from preprocessing import (
    construir_frame_desde_raw, secuencia_a_vector, SEQUENCE_LEN,
)

# ─── Configuracion ────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "modelo")
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CONFIDENCE_THRESHOLD = 0.6
SMOOTHING_FRAMES = 5


class SignRecognizer:
    def __init__(self, camera_index=None):
        self.models = {}
        self.mode = None
        self._mode_keys = []
        self.frame_buffer = deque(maxlen=30)
        self.prediction_history = deque(maxlen=SMOOTHING_FRAMES)
        self.last_prediction = ""
        self.last_confidence = 0.0

        if camera_index is None:
            camera_index = camera_utils.load_camera_index()

        self.detector = HandDetector(max_hands=1, detection_confidence=0.7, tracking_confidence=0.5)
        print(f"Backend de deteccion: {self.detector.backend}")

        self.cap = camera_utils.open_camera(camera_index,
                                            width=CAMERA_WIDTH,
                                            height=CAMERA_HEIGHT)
        if not self.cap or not self.cap.isOpened():
            raise RuntimeError(f"No se pudo abrir la camara con indice {camera_index}.")
        camera_utils.save_camera_index(camera_index)

        self.load_model()

    def _mode_label(self, key):
        if key in (GROUP_LETTERS, GROUP_WORDS, GROUP_NUMBERS):
            return group_label(key)
        return "General"

    def load_model(self):
        config_path = os.path.join(MODEL_DIR, "model_config.json")
        if not os.path.exists(config_path):
            raise FileNotFoundError(
                f"No se encontro el modelo en {MODEL_DIR}. "
                "Ejecuta train_model.py primero."
            )

        with open(config_path, encoding="utf-8") as f:
            config = json.load(f)

        self.models = {}
        grupos = config.get("grupos")

        if grupos:
            for group, info in grupos.items():
                name = info["model_name"]
                try:
                    model = load(os.path.join(MODEL_DIR, f"{group}_{name}.joblib"))
                    scaler = load(os.path.join(MODEL_DIR, f"{group}_scaler.joblib"))
                except Exception as e:
                    print(f"No se pudo cargar el grupo '{group}': {e}")
                    continue
                self.models[group] = {
                    "model": model,
                    "scaler": scaler,
                    "class_names": info.get("class_names", []),
                    "accuracy": info.get("test_accuracy", 0.0),
                    "model_name": name,
                }
        else:
            name = config["model_name"]
            self.models["general"] = {
                "model": load(os.path.join(MODEL_DIR, f"{name}.joblib")),
                "scaler": load(os.path.join(MODEL_DIR, "scaler.joblib")),
                "class_names": config.get("class_names", []),
                "accuracy": config.get("test_accuracy", 0.0),
                "model_name": name,
            }

        if not self.models:
            raise FileNotFoundError("No se pudieron cargar los modelos entrenados.")

        order = [GROUP_LETTERS, GROUP_WORDS, GROUP_NUMBERS, "general"]
        self._mode_keys = [k for k in order if k in self.models]
        self.mode = self._mode_keys[0]

        for g in self._mode_keys:
            d = self.models[g]
            print(f"  {self._mode_label(g)}: {d['model_name']} "
                  f"({len(d['class_names'])} clases, {d['accuracy']*100:.1f}%)")

    def cycle_mode(self):
        """Rota al siguiente modo de reconocimiento disponible."""
        if not self._mode_keys:
            return
        idx = self._mode_keys.index(self.mode)
        self.mode = self._mode_keys[(idx + 1) % len(self._mode_keys)]
        self.frame_buffer.clear()
        self.prediction_history.clear()
        print(f"Modo: {self._mode_label(self.mode)}")

    def predict(self, flat=None, has_hand=False):
        data = self.models.get(self.mode)
        if data is None or len(self.frame_buffer) < 30:
            return None, 0.0

        model = data["model"]
        scaler = data["scaler"]
        class_names = data["class_names"]

        if self.mode in (GROUP_LETTERS, GROUP_NUMBERS):
            if not has_hand or flat is None:
                return None, 0.0
            from patch_utils import vector_letra_desde_raw
            vec = vector_letra_desde_raw(flat)
            if vec is None:
                return None, 0.0
            features = vec.reshape(1, -1)
        else:
            features = secuencia_a_vector(
                list(self.frame_buffer), T=SEQUENCE_LEN).reshape(1, -1)

        expected = getattr(scaler, "n_features_in_", features.shape[1])
        if features.shape[1] != expected:
            if not getattr(self, "_mismatch_warned", False):
                self._mismatch_warned = True
                print(f"[AVISO] El modelo espera {expected} features y el detector "
                      f"entrega {features.shape[1]}. Reentrena con el nuevo formato.")
            return None, 0.0

        features_scaled = scaler.transform(features)

        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(features_scaled)[0]
            class_idx = np.argmax(proba)
            confidence = proba[class_idx]
        else:
            class_idx = model.predict(features_scaled)[0]
            confidence = 1.0

        if confidence < CONFIDENCE_THRESHOLD:
            return None, confidence

        return class_names[class_idx], confidence

    def smooth_prediction(self, label, confidence):
        self.prediction_history.append(label)
        if len(self.prediction_history) < 3:
            return label, confidence

        counts = {}
        for p in self.prediction_history:
            counts[p] = counts.get(p, 0) + 1

        most_common = max(counts, key=counts.get)
        if counts[most_common] >= len(self.prediction_history) * 0.6:
            self.last_prediction = most_common
            self.last_confidence = confidence
            return most_common, confidence

        return self.last_prediction, self.last_confidence

    def draw_ui(self, frame, label, confidence, fps):
        h, w = frame.shape[:2]

        overlay = frame.copy()
        cv2.rectangle(overlay, (w - 250, 0), (w, 230), (40, 40, 40), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        cv2.putText(frame, "SignBridge AI", (w - 240, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 200), 2)
        cv2.putText(frame, f"FPS: {fps:.0f}", (w - 240, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        data = self.models.get(self.mode, {})
        model_name = data.get("model_name", "")
        cv2.putText(frame, f"Modo: {self._mode_label(self.mode)}", (w - 240, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 200), 1)

        if label:
            color = (0, 255, 0) if confidence > 0.8 else (0, 200, 255)
            cv2.putText(frame, "SENA:", (w - 240, 120),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(frame, label.upper(), (w - 240, 155),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3)
            cv2.putText(frame, f"Confianza: {confidence*100:.1f}%", (w - 240, 185),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        else:
            cv2.putText(frame, "SENA:", (w - 240, 120),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(frame, "---", (w - 240, 155),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (100, 100, 100), 3)

        cv2.putText(frame, f"Modelo: {model_name.upper()}", (w - 240, 215),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        buf_pct = len(self.frame_buffer) / 30
        bar_w = int(200 * buf_pct)
        cv2.rectangle(frame, (10, h - 30), (10 + bar_w, h - 15), (0, 200, 100), -1)
        cv2.rectangle(frame, (10, h - 30), (210, h - 15), (150, 150, 150), 2)
        cv2.putText(frame, f"Buffer: {len(self.frame_buffer)}/30", (10, h - 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

        return frame

    def run(self):
        if not camera_utils.cv2_gui_available():
            print("\n[AVISO] Esta version de OpenCV no puede abrir ventanas (GUI: NONE).")
            print("        El reconocimiento en vivo con ventana no estara disponible.")
            print("        Usa la interfaz grafica:  python main.py  ->  opcion 1")
            print("        y abre la pestana 'Reconocimiento'.\n")
            return

        print("\n╔══════════════════════════════════════════╗")
        print("║   SignBridge AI - Reconocimiento en Vivo ║")
        print("╠══════════════════════════════════════════╣")
        print("║  [Q] Salir                              ║")
        print("║  [R] Reiniciar buffer                   ║")
        print("║  [S] Guardar screenshot                 ║")
        print("        ║  [M] Cambiar modo (letras/palabras/números) ║")
        print("╚══════════════════════════════════════════╝")
        print(f"\nModo activo: {self._mode_label(self.mode)}\n")

        fps_time = time.time()
        fps = 0

        while True:
            ret, frame = self.cap.read()
            if not ret:
                print("Error: No se pudo leer la camara")
                break

            data, results = self.detector.process_frame_full(frame)
            lm = self.detector.flat_from_data(data)
            if lm is not None and self.detector.has_hand_in_data(data):
                try:
                    self.frame_buffer.append(construir_frame_desde_raw(lm))
                except ValueError:
                    pass
            elif len(self.frame_buffer) > 0:
                self.frame_buffer.append(self.frame_buffer[-1])

            self.detector.draw_landmarks(frame, results)

            has_hand = self.detector.has_hand_in_data(data)
            label, confidence = self.predict(lm, has_hand)
            if label:
                label, confidence = self.smooth_prediction(label, confidence)

            fps = 1.0 / max(time.time() - fps_time, 0.001)
            fps_time = time.time()

            frame = self.draw_ui(frame, label, confidence, fps)
            cv2.imshow("SignBridge AI - Reconocimiento", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("r"):
                self.frame_buffer.clear()
                self.prediction_history.clear()
                print("Buffer reiniciado")
            elif key == ord("s"):
                screenshot_path = os.path.join(BASE_DIR, f"screenshot_{int(time.time())}.jpg")
                cv2.imwrite(screenshot_path, frame)
                print(f"Screenshot guardado: {screenshot_path}")
            elif key == ord("m"):
                self.cycle_mode()

        self.cleanup()

    def cleanup(self):
        self.cap.release()
        cv2.destroyAllWindows()
        self.detector.close()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="SignBridge AI - Reconocimiento en Vivo")
    parser.add_argument("-c", "--camera", type=int, default=None,
                        help="Indice de camara (0,1,2...). Si se omite, usa el guardado.")
    args = parser.parse_args()

    recognizer = SignRecognizer(camera_index=args.camera)
    try:
        recognizer.run()
    except KeyboardInterrupt:
        recognizer.cleanup()
        print("\nReconocimiento detenido.")
