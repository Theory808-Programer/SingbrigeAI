"""
SignBridge AI - Deteccion de Manos + Cuerpo + Cara
Wrapper con MediaPipe Holistic para extraer puntos del torso, brazos, manos y cara.
"""

import numpy as np
import os
import time
import cv2

_BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Indices seleccionados para pose (torso/brazos)
POSE_SELECTED = [11, 12, 13, 14, 15, 16, 23, 24]  # hombros, codos, muñecas, caderas

# Puntos faciales: 4 por ojo + 1 nariz + 2 boca = 11
# Nota: 33 y 263 son esquinas externas; 133 y 362 son internas.
# 160/158 y 385/387 estan en el parpado superior; los inferiores serian
# 144/153 (ojo de la persona a la derecha) y 373/380 (al izquierdo).
# Se conservan los indices actuales para mantener compatibilidad con los datos.
FACE_SELECTED = [
    # Ojo derecho de la persona (en la imagen a la izquierda)
    33,   # esquina externa
    160,  # parpado superior
    158,  # parpado superior (el comentario anterior decia inferior)
    133,  # esquina interna

    # Ojo izquierdo de la persona (en la imagen a la derecha)
    362,  # esquina interna
    385,  # parpado superior
    387,  # parpado superior (el comentario anterior decia inferior)
    263,  # esquina externa

    # Nariz (1)
    1,    # punta de nariz

    # Boca (2)
    61,   # comisura izquierda
    291,  # comisura derecha
]

# Conexiones para dibujar (se usan cuando el backend no trae utilidades de dibujo)
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]

POSE_CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24),
]


class HandDetector:
    """Interfaz unificada para deteccion extendida."""

    def __init__(self, max_hands=1, detection_confidence=0.5, tracking_confidence=0.5,
                 use_holistic=True, hand_hold_frames=12, hand_confidence=None):
        self.max_hands = max_hands
        self.det_conf = detection_confidence
        self.track_conf = tracking_confidence
        self.use_holistic = use_holistic
        # Retiene la ultima mano detectada unos frames cuando se pierde
        # momentaneamente (p. ej. al cerrar el puño). 0 = desactivado.
        self.hand_hold_frames = hand_hold_frames
        # Umbral de confianza de manos. None = usar min(0.3, tracking).
        self.hand_confidence = hand_confidence
        self.backend = None
        self._timestamp_ms = 0
        self._last_time = time.time()
        self._last_hand = None
        self._last_hand_side = None
        self._hand_missing = 0
        self.hand_held = False
        self._init_backend()

    def _init_backend(self):
        # 1) Holistic clasico (mediapipe.solutions)
        if self.use_holistic:
            if self._init_holistic_solutions():
                return
            # 2) Holistic via Tasks API (mediapipe >= 1.0 sin solutions)
            if self._init_holistic_tasks():
                return

        # 3) Solo manos via mediapipe.solutions
        if self._init_hands_solutions():
            return

        # 4) Solo manos via Tasks API
        if self._init_hands_tasks():
            return

        self.backend = "opencv_fallback"
        print("[HandDetector] Backend: opencv_fallback (sin landmarks)")

    def _init_holistic_solutions(self):
        """Holistic con la API clasica de mediapipe (mp.solutions.holistic)."""
        try:
            import mediapipe as mp
            if not hasattr(mp, "solutions") or not hasattr(mp.solutions, "holistic"):
                return False
            self.mp = mp
            self.mp_holistic = mp.solutions.holistic
            self.mp_drawing = mp.solutions.drawing_utils
            self.mp_styles = mp.solutions.drawing_styles

            self.holistic = self.mp_holistic.Holistic(
                static_image_mode=False,
                model_complexity=1,
                smooth_landmarks=True,
                enable_segmentation=False,
                smooth_segmentation=False,
                refine_face_landmarks=False,
                min_detection_confidence=self.det_conf,
                min_tracking_confidence=self.track_conf,
            )
            self.backend = "mediapipe_holistic"
            print("[HandDetector] Backend: mediapipe_holistic (Pose + Hands + Face)")
            return True
        except Exception as e:
            print(f"[HandDetector] holistic (solutions) no disponible: {e}")
            return False

    def _init_holistic_tasks(self):
        """Holistic con la Tasks API (requiere holistic_landmarker.task)."""
        try:
            model_path = os.path.join(_BASE_DIR, "holistic_landmarker.task")
            if not os.path.exists(model_path):
                print("[HandDetector] holistic_landmarker.task no encontrado")
                return False

            from mediapipe.tasks.python.vision import (
                HolisticLandmarker, HolisticLandmarkerOptions,
            )
            from mediapipe.tasks.python.vision.core.vision_task_running_mode import (
                VisionTaskRunningMode,
            )
            from mediapipe.tasks.python import BaseOptions
            from mediapipe import Image as MPImage, ImageFormat

            # Umbral de manos mas bajo: mejora la deteccion de puños cerrados.
            hand_conf = self.hand_confidence
            if hand_conf is None:
                hand_conf = min(0.3, self.track_conf)

            options = HolisticLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=model_path),
                running_mode=VisionTaskRunningMode.VIDEO,
                min_pose_detection_confidence=self.det_conf,
                min_pose_landmarks_confidence=self.track_conf,
                min_hand_landmarks_confidence=hand_conf,
                min_face_detection_confidence=self.det_conf,
                min_face_landmarks_confidence=self.track_conf,
            )
            self.tasks_holistic = HolisticLandmarker.create_from_options(options)
            self._MPImage = MPImage
            self._ImageFormat = ImageFormat
            self.backend = "mediapipe_tasks_holistic"
            print("[HandDetector] Backend: mediapipe_tasks_holistic (Pose + Hands + Face)")
            return True
        except Exception as e:
            print(f"[HandDetector] holistic (tasks) no disponible: {e}")
            return False

    def _init_hands_solutions(self):
        """Solo manos con mediapipe.solutions.hands."""
        try:
            import mediapipe as mp
            if not hasattr(mp, "solutions"):
                return False
            self.mp_hands = mp.solutions.hands
            self.mp_drawing = mp.solutions.drawing_utils
            self.mp_styles = mp.solutions.drawing_styles
            self.hands = self.mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=self.max_hands,
                min_detection_confidence=self.det_conf,
                min_tracking_confidence=self.track_conf,
            )
            self.backend = "mediapipe_solutions"
            print("[HandDetector] Backend: mediapipe_solutions (solo manos)")
            return True
        except Exception as e:
            print(f"[HandDetector] solutions no disponible: {e}")
            return False

    def _init_hands_tasks(self):
        """Solo manos con la Tasks API (mediapipe >= 1.0)."""
        try:
            model_path = os.path.join(_BASE_DIR, "hand_landmarker.task")
            if not os.path.exists(model_path):
                print("[HandDetector] hand_landmarker.task no encontrado")
                return False

            from mediapipe.tasks.python.vision import (
                HandLandmarker, HandLandmarkerOptions,
            )
            from mediapipe.tasks.python.vision.core.vision_task_running_mode import (
                VisionTaskRunningMode,
            )
            from mediapipe.tasks.python import BaseOptions
            from mediapipe import Image as MPImage, ImageFormat

            options = HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=model_path),
                running_mode=VisionTaskRunningMode.VIDEO,
                num_hands=self.max_hands,
                min_hand_detection_confidence=0.3,
                min_hand_presence_confidence=0.3,
                min_tracking_confidence=0.3,
            )
            self.tasks_landmarker = HandLandmarker.create_from_options(options)
            self._MPImage = MPImage
            self._ImageFormat = ImageFormat
            self.backend = "mediapipe_tasks"
            print("[HandDetector] Backend: mediapipe_tasks (solo manos)")
            return True
        except Exception as e:
            print(f"[HandDetector] Error inicializando Tasks API: {e}")
            return False

    def _get_timestamp_ms(self):
        """Timestamp monotonico en milisegundos basado en tiempo real."""
        return int(time.time() * 1000)

    def _apply_hand_hold(self, data):
        """Retiene la ultima mano ante perdidas momentaneas (puño cerrado).

        Si el frame actual no trae mano pero hace pocos frames si habia una,
        se reutiliza la ultima deteccion para no romper la secuencia.
        Marca ``self.hand_held`` para que la UI lo distinga.
        """
        right = data.get("right_hand") or []
        left = data.get("left_hand") or []

        if right or left:
            self._last_hand = right if right else left
            self._last_hand_side = "right_hand" if right else "left_hand"
            self._hand_missing = 0
            self.hand_held = False
            return data

        if (self._last_hand is not None and self.hand_hold_frames > 0
                and self._hand_missing < self.hand_hold_frames):
            data[self._last_hand_side] = self._last_hand
            self._hand_missing += 1
            self.hand_held = True
        else:
            self.hand_held = False

        return data

    def is_hand_present(self):
        """True si la mano del frame actual fue detectada de verdad (no retenida)."""
        return self._last_hand is not None and not self.hand_held

    def process_frame_full(self, frame_bgr):
        """
        Procesa un frame y retorna (data, results_raw).
        ``data`` es un dict con las claves disponibles segun el backend:
        pose, face, left_hand, right_hand (holistic) o hands (solo manos).
        """
        if self.backend == "mediapipe_holistic":
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            results = self.holistic.process(frame_rgb)

            pose_lm, face_lm, left_lm, right_lm = [], [], [], []

            if results.pose_landmarks:
                pose_lm = [(p.x, p.y, p.z) for p in results.pose_landmarks.landmark]

            if results.face_landmarks:
                face_lm = [(p.x, p.y, p.z) for p in results.face_landmarks.landmark]

            if results.left_hand_landmarks:
                left_lm = [(p.x, p.y, p.z) for p in results.left_hand_landmarks.landmark]

            if results.right_hand_landmarks:
                right_lm = [(p.x, p.y, p.z) for p in results.right_hand_landmarks.landmark]

            return self._apply_hand_hold({
                "pose": pose_lm,
                "face": face_lm,
                "left_hand": left_lm,
                "right_hand": right_lm,
            }), results

        elif self.backend == "mediapipe_tasks_holistic":
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            ts = self._get_timestamp_ms()
            mp_img = self._MPImage(image_format=self._ImageFormat.SRGB, data=frame_rgb)
            results = self.tasks_holistic.detect_for_video(mp_img, ts)

            def _to_tuples(lms):
                return [(p.x, p.y, p.z) for p in lms] if lms else []

            return self._apply_hand_hold({
                "pose": _to_tuples(results.pose_landmarks),
                "face": _to_tuples(results.face_landmarks),
                "left_hand": _to_tuples(results.left_hand_landmarks),
                "right_hand": _to_tuples(results.right_hand_landmarks),
            }), results

        elif self.backend == "mediapipe_solutions":
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            results = self.hands.process(frame_rgb)
            landmarks_list = []
            if results.multi_hand_landmarks:
                for hand in results.multi_hand_landmarks:
                    lm = [(p.x, p.y, p.z) for p in hand.landmark]
                    landmarks_list.append(lm)
            return {"hands": landmarks_list}, results

        elif self.backend == "mediapipe_tasks":
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            ts = self._get_timestamp_ms()
            mp_img = self._MPImage(image_format=self._ImageFormat.SRGB, data=frame_rgb)
            result = self.tasks_landmarker.detect_for_video(mp_img, ts)
            landmarks_list = []
            if result.hand_landmarks:
                for hand_lms in result.hand_landmarks:
                    lm = [(p.x, p.y, p.z) for p in hand_lms]
                    landmarks_list.append(lm)
            return {"hands": landmarks_list}, result

        else:
            return {}, None

    def process_frame(self, frame_bgr):
        """
        Compatibilidad: retorna (lista_manos, results_raw) donde
        ``lista_manos`` es una lista de listas de (x, y, z).
        """
        data, results = self.process_frame_full(frame_bgr)
        hands = []
        if data:
            if "right_hand" in data or "left_hand" in data:
                if data.get("right_hand"):
                    hands.append(data["right_hand"])
                if data.get("left_hand"):
                    hands.append(data["left_hand"])
            elif data.get("hands"):
                hands = data["hands"]
        return hands, results

    def flat_from_data(self, data):
        """
        Construye el vector plano de features a partir del dict de landmarks.
        - Holistic: POSE_SELECTED + FACE_SELECTED + mano dominante (derecha o izquierda)
        - Solo manos: 21 landmarks (63 valores)
        Retorna np.ndarray o None si no hay ninguna deteccion.
        """
        if not data:
            return None

        if self.backend in ("mediapipe_holistic", "mediapipe_tasks_holistic"):
            pose = data.get("pose", [])
            face = data.get("face", [])
            right = data.get("right_hand", [])
            left = data.get("left_hand", [])

            # Sin nada de informacion: no devolver vector (evita falsos frames).
            if not pose and not face and not right and not left:
                return None

            vec = []

            # 1) Pose - torso/brazos
            for idx in POSE_SELECTED:
                if idx < len(pose):
                    vec.extend([pose[idx][0], pose[idx][1], pose[idx][2]])
                else:
                    vec.extend([0.0, 0.0, 0.0])

            # 2) Cara - 11 puntos
            for idx in FACE_SELECTED:
                if idx < len(face):
                    vec.extend([face[idx][0], face[idx][1], face[idx][2]])
                else:
                    vec.extend([0.0, 0.0, 0.0])

            # 3) Mano activa (para senas) - priorizar derecha
            hand = right if right else left
            if hand:
                for p in hand[:21]:
                    vec.extend([p[0], p[1], p[2]])
            else:
                vec.extend([0.0, 0.0, 0.0] * 21)

            return np.array(vec, dtype=np.float64)

        elif self.backend in ("mediapipe_solutions", "mediapipe_tasks"):
            hands = data.get("hands", [])
            if hands:
                return np.array(hands[0], dtype=np.float64).flatten()
            return None

        return None

    def has_hand_in_data(self, data):
        """Indica si el dict de landmarks contiene una mano detectada."""
        if not data:
            return False
        if "right_hand" in data or "left_hand" in data:
            return bool(data.get("right_hand") or data.get("left_hand"))
        return bool(data.get("hands"))

    def extract_landmarks_flat(self, frame_bgr):
        """
        Extrae landmarks unificados en un vector plano.
        - Holistic: POSE_SELECTED + FACE_SELECTED + mano dominante
        - Solo manos: mantiene compatibilidad con vector de 63
        """
        data, _ = self.process_frame_full(frame_bgr)
        return self.flat_from_data(data)

    @staticmethod
    def _to_xyz(lm):
        """Normaliza un landmark (tupla o NormalizedLandmark) a (x, y)."""
        if hasattr(lm, "x"):
            return lm.x, lm.y
        return lm[0], lm[1]

    @staticmethod
    def _as_landmark_list(lms):
        """Devuelve la lista de landmarks crudos sin importar el backend."""
        if lms is None:
            return []
        if hasattr(lms, "landmark"):
            return lms.landmark
        return lms

    @staticmethod
    def _draw_polygon_marker(frame_bgr, center, radius, color, outline=(0, 0, 0)):
        """Dibuja un landmark como pequeno poligono relleno en vez de un punto."""
        x, y = int(center[0]), int(center[1])
        r = max(2, int(radius))
        angles = np.linspace(0, 2 * np.pi, 6, endpoint=False)
        pts = np.stack([x + r * np.cos(angles), y + r * np.sin(angles)], axis=1)
        pts = pts.astype(np.int32)
        cv2.fillPoly(frame_bgr, [pts], color)
        cv2.polylines(frame_bgr, [pts], True, outline, 1)

    def _draw_connections(self, frame_bgr, lms, connections, color=(245, 117, 66), radius=2):
        """Dibuja poligonos y conexiones a partir de landmarks normalizados."""
        lms = self._as_landmark_list(lms)
        if not lms:
            return
        h, w = frame_bgr.shape[:2]
        pts = [(int(self._to_xyz(p)[0] * w), int(self._to_xyz(p)[1] * h)) for p in lms]
        for a, b in connections:
            if a < len(pts) and b < len(pts):
                cv2.line(frame_bgr, pts[a], pts[b], color, 2)
        for (x, y) in pts:
            self._draw_polygon_marker(frame_bgr, (x, y), radius, color)

    def draw_selected_face(self, frame_bgr, face_landmarks):
        """Dibuja los puntos faciales seleccionados para verificación."""
        face_landmarks = self._as_landmark_list(face_landmarks)
        if not face_landmarks:
            return
        h, w = frame_bgr.shape[:2]
        # Colores por grupo
        for idx in FACE_SELECTED:
            if idx < len(face_landmarks):
                fx, fy = self._to_xyz(face_landmarks[idx])
                x, y = int(fx * w), int(fy * h)
                # Color distinto por zona
                if idx in [33, 160, 158, 133]:  # ojo izq
                    color = (0, 255, 255)  # amarillo
                elif idx in [362, 385, 387, 263]:  # ojo der
                    color = (0, 200, 255)  # naranja
                elif idx == 1:  # nariz
                    color = (0, 255, 0)  # verde
                elif idx in [61, 291]:  # boca
                    color = (255, 0, 255)  # magenta
                else:
                    color = (255, 255, 255)
                self._draw_polygon_marker(frame_bgr, (x, y), 4, color)

    def draw_landmarks(self, frame_bgr, results):
        if self.backend == "mediapipe_tasks_holistic" and results is not None:
            # Pose (torso/brazos) + manos dibujadas con conexiones propias.
            self._draw_connections(
                frame_bgr, results.pose_landmarks, POSE_CONNECTIONS,
                color=(245, 117, 66), radius=3)
            self._draw_connections(
                frame_bgr, results.left_hand_landmarks, HAND_CONNECTIONS,
                color=(0, 255, 200), radius=2)
            self._draw_connections(
                frame_bgr, results.right_hand_landmarks, HAND_CONNECTIONS,
                color=(0, 200, 255), radius=2)
            # Mano retenida (gris) para no perder continuidad visual.
            if self.hand_held and self._last_hand:
                self._draw_connections(
                    frame_bgr, self._last_hand, HAND_CONNECTIONS,
                    color=(150, 150, 150), radius=2)
            # Puntos faciales seleccionados
            self.draw_selected_face(frame_bgr, results.face_landmarks)
            return frame_bgr

        if self.backend == "mediapipe_holistic" and results is not None:
            self._draw_connections(
                frame_bgr, results.pose_landmarks, self.mp_holistic.POSE_CONNECTIONS,
                color=(245, 117, 66), radius=2)
            self.mp_drawing.draw_landmarks(
                frame_bgr,
                results.face_landmarks,
                self.mp_holistic.FACEMESH_CONTOURS,
                landmark_drawing_spec=None,
                connection_drawing_spec=self.mp_styles.get_default_face_mesh_contours_style(),
            )
            self._draw_connections(
                frame_bgr, results.left_hand_landmarks, HAND_CONNECTIONS,
                color=(0, 255, 200), radius=2)
            self._draw_connections(
                frame_bgr, results.right_hand_landmarks, HAND_CONNECTIONS,
                color=(0, 200, 255), radius=2)
            # Dibujar puntos faciales seleccionados para verificacion
            if results.face_landmarks:
                self.draw_selected_face(frame_bgr, results.face_landmarks.landmark)
            return frame_bgr

        elif self.backend == "mediapipe_solutions" and results is not None:
            if hasattr(results, "multi_hand_landmarks") and results.multi_hand_landmarks:
                for hand in results.multi_hand_landmarks:
                    self._draw_connections(
                        frame_bgr, hand, HAND_CONNECTIONS,
                        color=(0, 255, 200), radius=2)
        return frame_bgr

    def has_hand(self, frame_bgr):
        lm = self.extract_landmarks_flat(frame_bgr)
        if lm is None:
            return False
        # Si hay mano activa (no todo cero)
        if len(lm) >= 63:
            hand_part = lm[-63:]
        else:
            hand_part = lm
        return np.any(hand_part != 0)

    def close(self):
        if self.backend == "mediapipe_holistic" and hasattr(self, "holistic"):
            self.holistic.close()
        elif self.backend == "mediapipe_solutions" and hasattr(self, "hands"):
            self.hands.close()
        elif self.backend == "mediapipe_tasks" and hasattr(self, "tasks_landmarker"):
            self.tasks_landmarker.close()
        elif self.backend == "mediapipe_tasks_holistic" and hasattr(self, "tasks_holistic"):
            self.tasks_holistic.close()
