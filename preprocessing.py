"""Normalizacion compartida de landmarks para SignBridge AI.

Una sola implementacion se usa al capturar, entrenar y reconocer. Las
coordenadas guardadas antes de esta version (vectores de 120 valores:
pose + cara + mano dominante) se normalizan al cargarlas, por lo que no
hace falta volver a grabar los datos existentes.

Formato de un frame normalizado (79 valores):
  pose seleccionada sin caderas y sin z       6 * 2 = 12
  cara seleccionada sin z                    11 * 2 = 22
  forma de la mano (muneca como origen)      21 * 2 = 42
  posicion de la muneca respecto a hombros            2
  bandera de presencia de la mano                     1
"""

import numpy as np

from hand_detector import POSE_SELECTED, FACE_SELECTED

EPS = 1e-6
HAND_COUNT = 21
POSE_COUNT = len(POSE_SELECTED)
FACE_COUNT = len(FACE_SELECTED)

RAW_FRAME_SIZE = POSE_COUNT * 3 + FACE_COUNT * 3 + HAND_COUNT * 3

# POSE_SELECTED = [hombro_izq, hombro_der, codo_izq, codo_der,
#                  muneca_izq, muneca_der, cadera_izq, cadera_der]
# Las caderas se excluyen del vector de caracteristicas.
POSE_KEEP = 6
POSE_FEATURES = POSE_KEEP * 2
FACE_FEATURES = FACE_COUNT * 2
HAND_SHAPE_FEATURES = HAND_COUNT * 2
FRAME_FEATURES = POSE_FEATURES + FACE_FEATURES + HAND_SHAPE_FEATURES + 2 + 1

SEQUENCE_LEN = 10
SEQUENCE_FEATURES = SEQUENCE_LEN * FRAME_FEATURES + (SEQUENCE_LEN - 1) * FRAME_FEATURES

NORMALIZATION_ID = "shoulders_hand_xy_v1"


def _empty_hand_features():
    return np.zeros(HAND_SHAPE_FEATURES), np.zeros(2), 0.0


def norm_mano(mano):
    """Normaliza la forma de una mano.

    mano: arreglo (21, 3) o None.
    Retorna (42 valores, bandera de presencia).
    """
    if mano is None:
        return np.zeros(HAND_SHAPE_FEATURES), 0.0

    mano = np.asarray(mano, dtype=np.float64).reshape(-1, 3)
    if mano.shape[0] < HAND_COUNT or np.allclose(mano[:HAND_COUNT], 0.0):
        return np.zeros(HAND_SHAPE_FEATURES), 0.0

    mano = mano[:HAND_COUNT]
    xy = mano[:, :2] - mano[0, :2]
    escala = np.linalg.norm(mano[9, :2] - mano[0, :2])
    if escala < EPS:
        return np.zeros(HAND_SHAPE_FEATURES), 0.0

    return (xy / (escala + EPS)).flatten(), 1.0


def _pose_center_width(pose):
    pose = np.asarray(pose, dtype=np.float64).reshape(-1, 3)
    if pose.shape[0] <= 1 or np.allclose(pose[:2, :2], 0.0):
        return np.zeros(2), 1.0
    centro = (pose[0, :2] + pose[1, :2]) / 2.0
    ancho = np.linalg.norm(pose[0, :2] - pose[1, :2])
    if ancho < EPS:
        ancho = 1.0
    return centro, ancho


def construir_frame_una_mano(pose, cara, mano):
    """Construye el frame normalizado de 79 valores para una mano.

    pose: (8, 3) en el orden de POSE_SELECTED, o (33, 3) de MediaPipe.
    cara: (11, 3) en el orden de FACE_SELECTED, o (468, 3) de MediaPipe.
    mano: (21, 3) o None.
    """
    pose = np.asarray(pose, dtype=np.float64)
    if pose.size == 0:
        pose = np.zeros((POSE_COUNT, 3))
    pose = pose.reshape(-1, 3)

    if pose.shape[0] >= 33:
        pose_sel = pose[POSE_SELECTED[:POSE_KEEP], :2]
        centro = (pose[11, :2] + pose[12, :2]) / 2.0
        ancho = np.linalg.norm(pose[11, :2] - pose[12, :2])
        ancho = ancho if ancho >= EPS else 1.0
    else:
        pose_sel = pose[:POSE_KEEP, :2]
        centro, ancho = _pose_center_width(pose)

    if np.allclose(pose_sel, 0.0):
        pose_vec = np.zeros(POSE_FEATURES)
    else:
        pose_vec = ((pose_sel - centro) / ancho).flatten()

    cara = np.asarray(cara, dtype=np.float64)
    if cara.size == 0:
        cara_vec = np.zeros(FACE_FEATURES)
    else:
        cara = cara.reshape(-1, 3)
        if cara.shape[0] >= 468:
            cara_sel = cara[FACE_SELECTED, :2]
        else:
            cara_sel = cara[:FACE_COUNT, :2]
        if np.allclose(cara_sel, 0.0):
            cara_vec = np.zeros(FACE_FEATURES)
        else:
            cara_vec = ((cara_sel - centro) / ancho).flatten()

    forma_mano, presencia = norm_mano(mano)
    if presencia:
        mano_arr = np.asarray(mano, dtype=np.float64).reshape(-1, 3)
        pos_mano = (mano_arr[0, :2] - centro) / ancho
    else:
        pos_mano = np.zeros(2)

    return np.concatenate([
        pose_vec,
        cara_vec,
        forma_mano,
        pos_mano,
        [presencia],
    ]).astype(np.float64)


def construir_frame(pose, cara, mano_izq, mano_der):
    """Version completa con las dos manos (124 valores).

    Se conserva para capturas futuras que incluyan ambas manos. El
    pipeline actual usa ``construir_frame_desde_raw`` con una mano.
    """
    pose = np.asarray(pose, dtype=np.float64).reshape(-1, 3)
    cara = np.asarray(cara, dtype=np.float64).reshape(-1, 3)
    centro = (pose[11, :2] + pose[12, :2]) / 2.0
    ancho = np.linalg.norm(pose[11, :2] - pose[12, :2]) + EPS

    pose_vec = ((pose[POSE_SELECTED[:POSE_KEEP], :2] - centro) / ancho).flatten()
    cara_vec = ((cara[FACE_SELECTED, :2] - centro) / ancho).flatten()

    f_izq, p_izq = norm_mano(mano_izq)
    f_der, p_der = norm_mano(mano_der)
    pos_izq = ((np.asarray(mano_izq)[0, :2] - centro) / ancho
               if p_izq else np.zeros(2))
    pos_der = ((np.asarray(mano_der)[0, :2] - centro) / ancho
               if p_der else np.zeros(2))

    return np.concatenate([
        pose_vec, cara_vec,
        f_izq, pos_izq, [p_izq],
        f_der, pos_der, [p_der],
    ]).astype(np.float64)


def construir_frame_desde_raw(raw):
    """Normaliza un frame crudo guardado por versiones anteriores.

    Acepta 120 valores (pose + cara + mano dominante), 63 valores
    (solo mano) o un frame ya normalizado de 79 valores.
    """
    raw = np.asarray(raw, dtype=np.float64).ravel()

    if raw.size == FRAME_FEATURES:
        return raw.astype(np.float64)
    if raw.size == RAW_FRAME_SIZE:
        pose = raw[:POSE_COUNT * 3].reshape(POSE_COUNT, 3)
        inicio_cara = POSE_COUNT * 3
        cara = raw[inicio_cara:inicio_cara + FACE_COUNT * 3].reshape(FACE_COUNT, 3)
        mano = raw[inicio_cara + FACE_COUNT * 3:].reshape(HAND_COUNT, 3)
        return construir_frame_una_mano(pose, cara, mano)
    if raw.size == HAND_COUNT * 3:
        mano = raw.reshape(HAND_COUNT, 3)
        return construir_frame_una_mano(None, None, mano)

    raise ValueError(
        f"Frame con {raw.size} valores; se esperaban {RAW_FRAME_SIZE}, "
        f"{HAND_COUNT * 3} o {FRAME_FEATURES}."
    )


def secuencia_a_vector(frames, T=SEQUENCE_LEN):
    """Convierte una secuencia variable de frames en un vector fijo.

    Incluye T frames remuestreados y sus velocidades (diferencias).
    """
    frames = np.asarray(frames, dtype=np.float64)
    if frames.ndim != 2 or len(frames) == 0:
        raise ValueError("La secuencia debe ser una matriz (N, D) no vacia.")

    idx = np.linspace(0, len(frames) - 1, T).astype(int)
    seq = frames[idx]

    vel = np.diff(seq, axis=0)
    return np.concatenate([seq.flatten(), vel.flatten()]).astype(np.float64)


def es_dinamica(munecas_xy, umbral=0.15):
    """Heuristica para el futuro enrutador estatico/dinamico."""
    munecas_xy = np.asarray(munecas_xy, dtype=np.float64)
    if munecas_xy.size == 0:
        return False
    return float(np.std(munecas_xy, axis=0).sum()) > umbral
