import argparse
import csv
import re
import unicodedata
from pathlib import Path

import cv2
import numpy as np

from hand_detector import HandDetector
from preprocessing import construir_frame_desde_raw
from data_utils import write_sample_meta
from signs_catalog import auto_group, set_category


def _normalize_csv_header(value):
    value = unicodedata.normalize("NFKD", value or "")
    value = "".join(char for char in value if not unicodedata.combining(char))
    return re.sub(r"[^a-z0-9]+", "_", value.strip().lower()).strip("_")


def load_labels_csv(labels_path):
    """Carga CSV con separador y nombres de columnas comunes en español/Excel."""
    with open(labels_path, newline="", encoding="utf-8-sig") as file:
        sample = file.read(4096)
        file.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
            reader = csv.DictReader(file, dialect=dialect)
        except csv.Error:
            delimiter = ";" if sample.count(";") > sample.count(",") else ","
            reader = csv.DictReader(file, delimiter=delimiter)
        if not reader.fieldnames:
            raise ValueError("El CSV esta vacio o no tiene una fila de encabezados.")

        aliases = {
            "inicio_s": {"inicio_s", "inicio", "inicio_segundo", "inicio_segundos", "start", "start_s", "start_seconds"},
            "fin_s": {"fin_s", "fin", "final", "fin_segundo", "fin_segundos", "end", "end_s", "end_seconds"},
            "etiqueta": {
                "etiqueta", "clase", "sena", "label", "sign", "letra", "letras",
                "letra_sena", "letra_se_a",
            },
        }
        source_columns = {}
        for field in reader.fieldnames:
            normalized = _normalize_csv_header(field)
            for target, names in aliases.items():
                if normalized in names:
                    source_columns[target] = field
                elif target == "etiqueta" and normalized.startswith("letra_"):
                    source_columns[target] = field

        missing = [column for column in ("inicio_s", "fin_s", "etiqueta") if column not in source_columns]
        if missing:
            received = ", ".join(repr(name) for name in reader.fieldnames)
            raise ValueError(
                "No se reconocieron las columnas del CSV. "
                f"Faltan: {', '.join(missing)}. Encabezados leidos: {received}. "
                "Usa inicio_s,fin_s,etiqueta (tambien se acepta punto y coma)."
            )

        rows = []
        for line_number, row in enumerate(reader, start=2):
            normalized_row = {
                target: (row.get(source) or "").strip()
                for target, source in source_columns.items()
            }
            if not any(normalized_row.values()):
                continue
            if not all(normalized_row.get(key) for key in ("inicio_s", "fin_s", "etiqueta")):
                raise ValueError(
                    f"Fila {line_number} incompleta: se requieren inicio, fin y etiqueta."
                )
            rows.append(normalized_row)

    if not rows:
        raise ValueError("El CSV tiene encabezados validos, pero no contiene segmentos.")
    return rows


def extract(video_path, detector=None, normalize_project=False):
    """Devuelve (seq, fps) en el formato de landmarks usado por el entrenamiento.

    Si ``normalize_project`` es True, cada frame se normaliza con la misma
    pipeline del proyecto antes de guardarse. Esto permite reutilizarlo con
    el dataset actual de ``Datos_Señas``.
    """
    video_path = Path(video_path)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"No se pudo abrir el video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps <= 0:
        fps = 30.0
    frames = []
    owns_detector = detector is None

    if detector is None:
        detector = HandDetector(max_hands=1, detection_confidence=0.5, tracking_confidence=0.5)

    if detector.backend == "opencv_fallback":
        cap.release()
        detector.close()
        raise RuntimeError(
            "MediaPipe no pudo inicializar un detector de landmarks. "
            "Revisa la instalación de MediaPipe y los modelos .task del proyecto."
        )

    feature_size = 120 if detector.backend in (
        "mediapipe_holistic", "mediapipe_tasks_holistic"
    ) else 63
    detected_hand_frames = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            data, _ = detector.process_frame_full(frame)
            raw = detector.flat_from_data(data)
            if raw is None:
                raw = np.zeros(feature_size, dtype=np.float64)
            else:
                raw = np.asarray(raw, dtype=np.float64).ravel()
                if raw.size != feature_size:
                    raise ValueError(
                        f"El detector genero {raw.size} valores por frame; "
                        f"se esperaban {feature_size}."
                    )
                if np.any(raw[-63:]):
                    detected_hand_frames += 1

            if normalize_project:
                frames.append(construir_frame_desde_raw(raw))
            else:
                frames.append(raw)
    finally:
        cap.release()
        if owns_detector:
            detector.close()

    if not frames:
        raise RuntimeError(f"No se pudieron leer fotogramas del video: {video_path}")
    if detected_hand_frames == 0:
        raise RuntimeError(
            f"No se detectaron manos en el video: {video_path}. "
            "Comprueba que las manos sean visibles y que MediaPipe funcione."
        )

    return np.stack(frames), fps


def resample(seq, n=30):
    """Lleva cualquier secuencia a n frames (usar al entrenar)."""
    seq = np.asarray(seq, dtype=np.float32)
    if seq.size == 0:
        return seq
    if seq.ndim == 1:
        seq = seq.reshape(1, -1)
    if len(seq) <= 1:
        return np.repeat(seq, n, axis=0)[:n]

    idx = np.linspace(0, len(seq) - 1, n).round().astype(int)
    return seq[idx]


def _project_dataset_layout(dataset_root, label, sample_index, segment):
    """Guarda un segmento en el formato del proyecto: Datos_Señas/<clase>/<muestra>/frame.npy."""
    if label in {".", ".."} or "/" in label or "\\" in label:
        raise ValueError(f"El nombre de clase no puede contener separadores de ruta: {label!r}")

    sample_dir = Path(dataset_root) / label / str(sample_index)
    if sample_dir.exists():
        raise FileExistsError(f"La muestra ya existe y no se sobrescribira: {sample_dir}")
    sample_dir.mkdir(parents=True, exist_ok=True)

    for i, frame in enumerate(segment):
        np.save(sample_dir / f"{i:03d}.npy", np.asarray(frame, dtype=np.float64))

    set_category(label, auto_group(label))
    write_sample_meta(sample_dir, "P1", label, group=auto_group(label), dynamic=True)
    return sample_dir


def _save_segment(video_path, data, fps, row, out_dir, sample_index, sequence_len, project_format, dataset_root=None):
    try:
        start_seconds = float(row["inicio_s"])
        end_seconds = float(row["fin_s"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("El CSV debe tener tiempos numericos en inicio_s y fin_s.") from exc
    if not np.isfinite(start_seconds) or not np.isfinite(end_seconds) or start_seconds < 0 or end_seconds <= start_seconds:
        raise ValueError(
            f"Intervalo invalido para '{row.get('etiqueta', '')}': "
            f"{start_seconds}s - {end_seconds}s."
        )

    start = int(start_seconds * fps)
    end = min(int(end_seconds * fps), len(data))
    seg = data[start:end]
    if len(seg) == 0:
        raise ValueError(
            f"El segmento '{row.get('etiqueta', '')}' ({start_seconds}s - "
            f"{end_seconds}s) no contiene fotogramas del video."
        )

    label = str(row["etiqueta"]).strip()
    if label == "":
        raise ValueError("Cada segmento debe tener una etiqueta de clase.")
    if label in {".", ".."} or "/" in label or "\\" in label:
        raise ValueError(f"El nombre de clase no puede contener separadores de ruta: {label!r}")

    hand_presence = np.asarray([np.any(np.asarray(frame).ravel()[-63:]) for frame in seg])
    if hand_presence.mean() < 0.8:
        print(
            f"[AVISO] Se omite '{label}' ({start_seconds:g}-{end_seconds:g}s): "
            f"mano detectada en {hand_presence.mean() * 100:.0f}% de los frames "
            "(minimo 80%). Puede ser una portada, titulo o tramo sin seña."
        )
        return None

    seg = resample(seg, n=sequence_len)
    out_path = out_dir / f"{label}_{Path(video_path).stem}_{sample_index:03d}.npy"
    np.save(out_path, seg)
    print(f"{label}: {len(seg)} frames guardados en {out_path}")

    if project_format:
        dataset_root = Path(dataset_root) if dataset_root is not None else out_dir
        sample_dir = _project_dataset_layout(dataset_root, label, sample_index, seg)
        print(f"  Formato proyecto: {sample_dir}")

    return seg


def main():
    ap = argparse.ArgumentParser(description="Extrae landmarks de un video y genera secuencias para entrenamiento.")
    ap.add_argument("video", help="Ruta del video a procesar")
    ap.add_argument("--labels", help="CSV con columnas inicio_s,fin_s,etiqueta")
    ap.add_argument("--class-name", help="Nombre de la clase cuando se trabaja con un solo video o una sola seña")
    ap.add_argument("--sample-index", type=int, default=None,
                    help="Indice de muestra a usar cuando se guarda un video en una clase existente")
    ap.add_argument("--out", default="dataset", help="Directorio de salida para secuencias .npy")
    ap.add_argument("--dataset-root", default="Datos_Señas",
                    help="Ruta del dataset de entrenamiento del proyecto (ej. Datos_Señas). Cuando se usa --project-format, cada segmento se guarda aqui.")
    ap.add_argument("--project-format", action="store_true",
                    help="Guarda cada segmento en el formato del proyecto: Datos_Señas/<clase>/<muestra>/frame.npy")
    ap.add_argument("--sequence-len", type=int, default=30,
                    help="Numero de frames de destino al remuestrear la secuencia")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    data, fps = extract(args.video)
    stem = Path(args.video).stem

    if not args.labels and not args.class_name:
        np.save(out / f"{stem}_completo.npy", data)
        print(f"{len(data)} frames guardados en {out / f'{stem}_completo.npy'}")
        return

    if args.class_name:
        rows = [{"inicio_s": "0.0", "fin_s": str(max(len(data) / max(fps, 1.0), 0.0)), "etiqueta": args.class_name}]
    else:
        rows = load_labels_csv(args.labels)

    dataset_root = Path(args.dataset_root)
    if args.project_format:
        dataset_root.mkdir(parents=True, exist_ok=True)

    loop_start_index = 0
    if args.project_format and args.class_name:
        class_dir = dataset_root / args.class_name
        if class_dir.exists():
            existing_indices = [
                int(p.name) for p in class_dir.iterdir()
                if p.is_dir() and p.name.isdigit()
            ]
            loop_start_index = max(existing_indices, default=-1) + 1
        else:
            class_dir.mkdir(parents=True, exist_ok=True)
        if args.sample_index is not None:
            loop_start_index = args.sample_index

    next_sample_by_label = {}
    if args.project_format and args.class_name:
        next_sample_by_label[args.class_name] = loop_start_index
    saved_segments = 0
    skipped_segments = 0
    for i, row in enumerate(rows):
        label = str(row["etiqueta"]).strip()
        if label == "":
            continue
        if args.project_format:
            if label not in next_sample_by_label:
                class_dir = dataset_root / label
                existing_indices = [
                    int(p.name) for p in class_dir.iterdir()
                    if p.is_dir() and p.name.isdigit()
                ] if class_dir.exists() else []
                next_sample_by_label[label] = max(existing_indices, default=-1) + 1
            sample_index = next_sample_by_label[label]
            next_sample_by_label[label] += 1
        else:
            sample_index = i
        saved = _save_segment(
            args.video, data, fps, row, out, sample_index,
            args.sequence_len, args.project_format, dataset_root,
        )
        if saved is None:
            skipped_segments += 1
        else:
            saved_segments += 1

    if saved_segments == 0:
        raise RuntimeError(
            "No se importo ninguna seña. Revisa los tiempos del CSV y confirma "
            "que las manos sean visibles en esos tramos."
        )
    print(
        f"Importacion finalizada: {saved_segments} segmentos guardados, "
        f"{skipped_segments} segmentos omitidos."
    )


if __name__ == "__main__":
    main()
