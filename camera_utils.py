"""
SignBridge AI - Utilidades de Camara
Deteccion de camaras disponibles (incluidas USB), apertura robusta y
persistencia del indice de camara elegido por el usuario.
"""

import os
import json

import cv2

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(BASE_DIR, "camera_config.json")

DEFAULT_INDEX = 0
MAX_TEST_INDEX = 6


def list_cameras(max_test=MAX_TEST_INDEX):
    """Retorna la lista de indices de camara que se pueden abrir.

    En Windows se prueba primero con el backend DSHOW (mas estable para
    camaras USB) y luego con el backend por defecto.
    """
    cams = []
    for i in range(max_test):
        if _can_open(i):
            cams.append(i)
    return cams


def _can_open(index):
    for backend in _backend_candidates():
        cap = None
        try:
            cap = cv2.VideoCapture(index) if backend is None else cv2.VideoCapture(index, backend)
            if cap.isOpened():
                ret, _ = cap.read()
                if ret:
                    return True
        except Exception:
            pass
        finally:
            if cap is not None:
                cap.release()
    return False


def _backend_candidates():
    """Backends a probar, en orden de preferencia."""
    candidates = []
    if os.name == "nt" and hasattr(cv2, "CAP_DSHOW"):
        candidates.append(cv2.CAP_DSHOW)
    candidates.append(None)
    return candidates


def open_camera(index=DEFAULT_INDEX, width=640, height=480):
    """Abre la camara del indice indicado.

    Prueba varios backends. Si el indice no abre, intenta el indice 0
    como ultimo recurso. Retorna un ``cv2.VideoCapture`` abierto o None.
    """
    for idx in _index_fallbacks(index):
        for backend in _backend_candidates():
            cap = None
            try:
                cap = cv2.VideoCapture(idx) if backend is None else cv2.VideoCapture(idx, backend)
                if cap.isOpened():
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                    try:
                        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    except Exception:
                        pass
                    return cap
            except Exception:
                pass
            if cap is not None:
                cap.release()
    return None


def _index_fallbacks(index):
    order = []
    try:
        index = int(index)
    except (TypeError, ValueError):
        index = DEFAULT_INDEX
    order.append(index)
    if index != 0:
        order.append(0)
    return order


def cv2_gui_available():
    """Indica si OpenCV puede abrir ventanas (imshow).

    Muchas instalaciones de OpenCV (builds 'headless' o GUI: NONE) no pueden
    mostrar ventanas. En ese caso solo la interfaz Tkinter puede mostrar video.
    """
    try:
        info = cv2.getBuildInformation()
        for line in info.splitlines():
            if line.strip().startswith("GUI:"):
                value = line.split(":", 1)[1].strip().upper()
                return value not in ("NONE", "")
    except Exception:
        pass
    # Si no se puede determinar, asumir que si hay GUI.
    return True


def load_camera_index():
    """Lee el indice de camara guardado, o el valor por defecto."""
    try:
        with open(CONFIG_PATH, encoding="utf-8") as f:
            data = json.load(f)
        return int(data.get("camera_index", DEFAULT_INDEX))
    except Exception:
        return DEFAULT_INDEX


def save_camera_index(index):
    """Guarda el indice de camara elegido."""
    try:
        with open(CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump({"camera_index": int(index)}, f, indent=2)
    except Exception:
        pass
