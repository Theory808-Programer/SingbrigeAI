"""Utilidades de entrenamiento y reconocimiento para SignBridge AI.

Corrige tres problemas de TrainingTab / RecognitionTab:
1. Etiqueta equivocada: np.argmax(proba) es una POSICION en model.classes_, no la etiqueta. Si una clase
   se queda sin muestras validas al entrenar, todas las etiquetas posteriores se desplazan.
2. Letras estaticas entrenadas como secuencias: ~700 de las 1501 caracteristicas son velocidades que, en
   una seña quieta, son solo ruido de la mano; StandardScaler les da el mismo peso que a la forma real.
   Para letras se usa solo la forma de la mano (42 valores por frame).
3. Diagnostico: se muestran las clases descartadas y las confusiones mas frecuentes.
"""
import os
from collections import Counter

import numpy as np

EPS = 1e-6
HAND_COUNT = 21
HAND_VALUES = HAND_COUNT * 3

# Frame ya normalizado (79 valores): pose(12) + cara(22) + forma de mano(42) + posicion(2) + presencia(1)
_NORM_FRAME_SIZE = 79
_NORM_HAND_SLICE = slice(34, 76)


def mano_desde_raw(raw):
    """(21,3) con la mano de un frame crudo (los ultimos 63 valores), o None si falta (ceros)."""
    raw = np.asarray(raw, dtype=np.float64).ravel()
    if raw.size < HAND_VALUES:
        return None
    mano = raw[-HAND_VALUES:].reshape(HAND_COUNT, 3)
    if np.allclose(mano, 0.0):
        return None
    return mano


def vector_letra_desde_raw(raw):
    """Forma de la mano (42 valores), independiente de posicion y tamano. None si no hay mano.

    Misma formula que norm_mano() del modulo de normalizacion: muneca como origen, escala muneca->nudillo medio.
    """
    raw = np.asarray(raw, dtype=np.float64).ravel()
    if raw.size == _NORM_FRAME_SIZE:                      # frame ya normalizado
        return raw[_NORM_HAND_SLICE].copy() if raw[-1] > 0 else None
    mano = mano_desde_raw(raw)
    if mano is None:
        return None
    xy = mano[:, :2] - mano[0, :2]
    escala = np.linalg.norm(mano[9, :2] - mano[0, :2])
    if escala < EPS:
        return None
    return (xy / escala).flatten()


def cargar_grupo(data_dir, class_list, modo, construir_frame_desde_raw, secuencia_a_vector,
                 sample_group, seq_len, frames_por_muestra=30, min_validos=0.8,
                 paso_frames=3, log=print):
    """Carga las muestras de un grupo de clases. Devuelve (X, y, groups).

    modo="secuencia": un vector por muestra (frames remuestreados + velocidades), para señas con movimiento.
    modo="estatico":  un vector de 42 valores por frame (cada `paso_frames`), solo la forma de la mano.
    Una muestra se descarta si menos de `min_validos` de sus frames son utilizables.
    """
    X, y, groups = [], [], []
    for ci, cn in enumerate(class_list):
        class_dir = os.path.join(data_dir, cn)
        if not os.path.isdir(class_dir):
            log(f"[AVISO] Clase '{cn}': no existe la carpeta de datos")
            continue
        samples = sorted([d for d in os.listdir(class_dir)
                          if os.path.isdir(os.path.join(class_dir, d))], key=int)
        usadas = 0
        for sd in samples:
            sample_path = os.path.join(class_dir, sd)
            frame_files = sorted([f for f in os.listdir(sample_path) if f.endswith(".npy")],
                                 key=lambda x: int(x.replace(".npy", "")))
            if len(frame_files) < frames_por_muestra:
                continue
            raws = [np.load(os.path.join(sample_path, f)) for f in frame_files[:frames_por_muestra]]

            if modo == "estatico":
                validos = [v for v in (vector_letra_desde_raw(r) for r in raws) if v is not None]
            else:
                validos = []
                for r in raws:
                    try:
                        fr = construir_frame_desde_raw(r)
                    except ValueError:
                        fr = None
                    if fr is not None:
                        validos.append(fr)
            if len(validos) < min_validos * frames_por_muestra:
                continue

            grupo = sample_group(sample_path, cn, sd)
            if modo == "estatico":
                for v in validos[::max(1, paso_frames)]:
                    X.append(v)
                    y.append(ci)
                    groups.append(grupo)
            else:
                X.append(secuencia_a_vector(validos, T=seq_len))
                y.append(ci)
                groups.append(grupo)
            usadas += 1
        if usadas < len(samples):
            log(f"[AVISO] Clase '{cn}': {usadas} de {len(samples)} muestras utilizables "
                f"(las demas tienen pocos frames o mano/pose ausente)")
    if not X:
        return np.array([]), np.array([]), np.array([])
    return np.array(X), np.array(y), np.array(groups)


def compactar_clases(y, class_list):
    """Quita las clases sin muestras y renumera y. Devuelve (y_nuevo, class_list_nueva, faltantes)."""
    y = np.asarray(y)
    presentes = sorted(set(int(v) for v in y.tolist()))
    faltantes = [class_list[i] for i in range(len(class_list)) if i not in presentes]
    if not faltantes:
        return y, list(class_list), []
    remap = {old: new for new, old in enumerate(presentes)}
    y_nuevo = np.array([remap[int(v)] for v in y.tolist()])
    return y_nuevo, [class_list[i] for i in presentes], faltantes


def predecir_etiqueta(model, X):
    """(etiqueta, confianza). La etiqueta sale de model.classes_, no de la posicion del maximo."""
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)[0]
        pos = int(np.argmax(proba))
        return int(model.classes_[pos]), float(proba[pos])
    return int(model.predict(X)[0]), 1.0


def top_confusiones(y, y_pred, class_list, n=8):
    """Lineas de texto con los pares real -> predicho mas frecuentes."""
    y = [int(v) for v in np.asarray(y).tolist()]
    y_pred = [int(v) for v in np.asarray(y_pred).tolist()]
    total = Counter(y)
    errores = Counter((a, b) for a, b in zip(y, y_pred) if a != b)
    if not errores:
        return ["(sin confusiones)"]
    return [f"  {class_list[a]} -> {class_list[b]}: {k} de {total[a]} ({100 * k / total[a]:.0f}%)"
            for (a, b), k in errores.most_common(n)]
