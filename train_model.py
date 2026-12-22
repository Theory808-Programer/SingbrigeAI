"""
SignBridge AI - Entrenamiento del Modelo
Carga los datos .npy, entrena modelos scikit-learn y guarda el mejor.
"""

import os
import numpy as np
import json
import pickle
import matplotlib.pyplot as plt
from sklearn.model_selection import cross_val_predict
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.base import clone
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from joblib import dump, load

from signs_catalog import (
    GROUP_LETTERS, GROUP_WORDS, GROUP_NUMBERS, GROUP_NONE, group_label, group_of, split_all_groups,
)
from preprocessing import (
    construir_frame_desde_raw, secuencia_a_vector, FRAME_FEATURES,
    SEQUENCE_FEATURES, SEQUENCE_LEN, NORMALIZATION_ID,
)
from data_utils import sample_group, group_cv
from patch_utils import cargar_grupo, compactar_clases, vector_letra_desde_raw

# ─── Configuración ────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "Datos_Señas")
MODEL_DIR = os.path.join(BASE_DIR, "modelo")
FRAMES_POR_MUESTRA = 30
FEATURES = FRAME_FEATURES
RANDOM_STATE = 42
TEST_SIZE = 0.2


def load_data(class_names=None):
    """Carga las muestras .npy de las clases indicadas (o todas)."""
    X = []
    y = []
    groups = []
    if class_names is None:
        class_names = sorted(
            [d for d in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, d))]
        )

    if not class_names:
        raise FileNotFoundError(f"No se encontraron clases en {DATA_DIR}")

    print(f"\nClases encontradas: {class_names}")

    for class_idx, class_name in enumerate(class_names):
        class_dir = os.path.join(DATA_DIR, class_name)
        samples = sorted(
            [d for d in os.listdir(class_dir) if os.path.isdir(os.path.join(class_dir, d))],
            key=lambda x: int(x),
        )

        for sample_dir in samples:
            sample_path = os.path.join(class_dir, sample_dir)
            frame_files = sorted(
                [f for f in os.listdir(sample_path) if f.endswith(".npy")],
                key=lambda x: int(x.replace(".npy", "")),
            )

            if len(frame_files) < FRAMES_POR_MUESTRA:
                print(f"  Saltando {class_name}/{sample_dir}: solo {len(frame_files)} frames")
                continue

            frames = []
            valido = True
            for f in frame_files[:FRAMES_POR_MUESTRA]:
                arr = np.load(os.path.join(sample_path, f))
                try:
                    frames.append(construir_frame_desde_raw(arr))
                except ValueError as e:
                    print(f"  Saltando {class_name}/{sample_dir}: {e}")
                    valido = False
                    break

            if not valido or not frames:
                continue

            X.append(secuencia_a_vector(frames, T=SEQUENCE_LEN))
            y.append(class_idx)
            groups.append(sample_group(sample_path, class_name, sample_dir))

    if len(X) == 0:
        return np.array([]), np.array([]), np.array([]), class_names

    X = np.array(X)
    y = np.array(y)
    groups = np.array(groups)

    print(f"\nDatos cargados:")
    print(f"  Muestras totales: {len(X)}")
    if len(X) > 0:
        print(f"  Forma: {X.shape} (muestras, features)")
    print(f"  Distribucion por clase:")
    for i, name in enumerate(class_names):
        count = int(np.sum(y == i)) if len(y) > 0 else 0
        print(f"    {name}: {count} muestras")
    print(f"  Grupos de validacion: {len(set(groups.tolist()))}")

    return X, y, groups, class_names


def load_group(group, class_list):
    """Carga un grupo con el mismo formato que la interfaz.

    Letras: forma de la mano por cuadro (42 valores), igual que gui.py.
    Palabras: secuencia completa (1 501 valores).
    Devuelve (X, y, groups, feature_mode).
    """
    if group in (GROUP_LETTERS, GROUP_NUMBERS):
        X, y, groups = cargar_grupo(
            DATA_DIR, class_list, "estatico",
            construir_frame_desde_raw, secuencia_a_vector,
            sample_group, SEQUENCE_LEN,
            frames_por_muestra=FRAMES_POR_MUESTRA, log=print,
        )
        return X, y, groups, "estatico"
    X, y, groups, _ = load_data(class_list)
    return X, y, groups, "secuencia"


def detect_feature_size():
    """Lee el primer .npy disponible para saber cuantas features por frame hay."""
    if not os.path.isdir(DATA_DIR):
        return FEATURES
    for class_name in sorted(os.listdir(DATA_DIR)):
        class_dir = os.path.join(DATA_DIR, class_name)
        if not os.path.isdir(class_dir):
            continue
        for sample in sorted(os.listdir(class_dir)):
            sample_dir = os.path.join(class_dir, sample)
            if not os.path.isdir(sample_dir):
                continue
            for f in sorted(os.listdir(sample_dir)):
                if f.endswith(".npy"):
                    try:
                        return int(np.load(os.path.join(sample_dir, f)).size)
                    except Exception:
                        continue
    return FEATURES


def get_models():
    """Retorna los modelos candidatos."""
    return {
        "mlp": MLPClassifier(
            hidden_layer_sizes=(256, 128, 64),
            activation="relu",
            max_iter=500,
            early_stopping=True,
            validation_fraction=0.15,
            random_state=RANDOM_STATE,
            verbose=True,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            min_samples_split=2,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=1,
        ),
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.1,
            max_depth=5,
            random_state=RANDOM_STATE,
            verbose=1,
        ),
        "svm": SVC(
            kernel="rbf",
            C=10,
            gamma="scale",
            probability=True,
            random_state=RANDOM_STATE,
            verbose=True,
        ),
    }


def save_group_model(group, model, class_names, scaler, model_name):
    """Guarda el modelo de un grupo (letras o palabras) y su scaler."""
    os.makedirs(MODEL_DIR, exist_ok=True)

    dump(model, os.path.join(MODEL_DIR, f"{group}_{model_name}.joblib"))
    dump(scaler, os.path.join(MODEL_DIR, f"{group}_scaler.joblib"))

    labels_path = os.path.join(MODEL_DIR, f"{group}_class_names.json")
    with open(labels_path, "w", encoding="utf-8") as f:
        json.dump(class_names, f, ensure_ascii=False)

    print(f"\n  Modelo {group} guardado en: {MODEL_DIR}/")
    print(f"    - {group}_{model_name}.joblib")
    print(f"    - {group}_scaler.joblib")
    print(f"    - {group}_class_names.json")


def plot_results(results, class_names, y_test, models_trained, suffix=""):
    """Genera graficas de evaluacion."""
    os.makedirs(MODEL_DIR, exist_ok=True)

    # Grafica de barras comparativa
    fig, ax = plt.subplots(figsize=(10, 6))
    names = list(results.keys())
    accs = [results[n]["test_acc"] for n in names]
    colors = ["#0984e3", "#00b894", "#fdcb6e", "#e94560"]

    bars = ax.bar(names, accs, color=colors[:len(names)], edgecolor="white", linewidth=0.5)
    ax.set_ylabel("Accuracy", fontsize=12)
    ax.set_title("Comparacion de Modelos - SignBridge AI", fontsize=14, fontweight="bold")
    ax.set_ylim(0, 1.1)
    ax.axhline(y=max(accs), color="gray", linestyle="--", alpha=0.3)

    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f"{acc*100:.1f}%", ha="center", fontsize=11, fontweight="bold")

    plt.tight_layout()
    fname = f"model_comparison_{suffix}.png" if suffix else "model_comparison.png"
    plt.savefig(os.path.join(MODEL_DIR, fname), dpi=150)
    plt.close()
    print(f"\n  Grafica guardada: modelo/{fname}")


def train_group(group, class_list):
    """Evalua modelos con validacion por persona y entrena el mejor."""
    etiqueta = group_label(group)
    if len(class_list) < 2:
        print(f"\n[{etiqueta}] Se necesitan al menos 2 clases. Saltando.")
        return None

    X, y, groups, feature_mode = load_group(group, class_list)
    if len(X) == 0 or len(set(y.tolist())) < 2:
        print(f"\n[{etiqueta}] No hay muestras suficientes. Saltando.")
        return None

    # Si una clase se queda sin muestras validas, renumera las etiquetas
    # para que no se desplacen los nombres (mismo criterio que la interfaz).
    y, class_list, faltantes = compactar_clases(y, class_list)
    if faltantes:
        print(f"  [AVISO] Clases sin muestras validas (descartadas): {', '.join(faltantes)}")

    cv, cv_desc = group_cv(groups.tolist(), y)
    n_groups = len(set(groups.tolist()))
    print(f"\nValidacion ({etiqueta}): {cv_desc} con {n_groups} grupos")
    if n_groups < 2:
        print("  [AVISO] No hay metadatos de persona. Se valida por grabacion.")

    results = {}
    predictions = {}
    for name, model in get_models().items():
        try:
            pipe = make_pipeline(StandardScaler(), clone(model))
            y_pred = cross_val_predict(pipe, X, y, groups=groups, cv=cv)
            acc = float(accuracy_score(y, y_pred))
            results[name] = {"test_acc": acc, "cv_acc": acc}
            predictions[name] = y_pred
            print(f"\n  {name}: accuracy fuera de grupo = {acc*100:.1f}%")
            print(classification_report(y, y_pred, target_names=class_list,
                                        zero_division=0))
        except Exception as e:
            print(f"  Error con {name}: {e}")

    if not results:
        print(f"\n[{etiqueta}] Ningun modelo se pudo evaluar.")
        return None

    best_name = max(
        results,
        key=lambda k: (results[k]["test_acc"], results[k]["cv_acc"]),
    )
    best_acc = results[best_name]["test_acc"]
    best_cv = results[best_name]["cv_acc"]

    print(f"\n{'='*50}")
    print(f"  MEJOR MODELO ({etiqueta}): {best_name} ({best_acc*100:.1f}%)")
    print(f"{'='*50}")

    best_model = get_models()[best_name]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    best_model.fit(X_scaled, y)
    save_group_model(group, best_model, class_list, scaler, best_name)
    try:
        plot_results(results, class_list, y, predictions, suffix=group)
    except Exception as e:
        print(f"  No se pudo generar la grafica: {e}")

    return {
        "model_name": best_name,
        "feature_mode": feature_mode,
        "class_names": class_list,
        "num_classes": len(class_list),
        "test_accuracy": float(best_acc),
        "cv_accuracy": float(best_cv),
        "validation": cv_desc,
        "num_groups": n_groups,
    }


def main():
    print("\n╔══════════════════════════════════════════╗")
    print("║   SignBridge AI - Entrenamiento          ║")
    print("╚══════════════════════════════════════════╝")

    all_classes = sorted(
        [d for d in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, d))]
    )
    if not all_classes:
        print(f"\nNo se encontraron clases en {DATA_DIR}")
        return

    letters, words, numbers = split_all_groups(all_classes)
    grupos = {
        GROUP_LETTERS: letters,
        GROUP_WORDS: words,
        GROUP_NUMBERS: numbers,
        GROUP_NONE: [c for c in all_classes if group_of(c) == GROUP_NONE],
    }
    # merge none
    none_list = [c for c in all_classes if group_of(c) == GROUP_NONE]
    if none_list:
        grupos[GROUP_NONE] = none_list
        letters = [c for c in letters if c not in none_list]
        words = [c for c in words if c not in none_list]
        numbers = [c for c in numbers if c not in none_list]
        grupos = {
            GROUP_LETTERS: letters,
            GROUP_WORDS: words,
            GROUP_NUMBERS: numbers,
            GROUP_NONE: none_list,
        }

    print(f"\nLetras ({len(letters)}): {letters}")
    print(f"Números ({len(numbers)}): {numbers}")
    print(f"Palabras comunes ({len(words)}): {words}")

    grupos_config = {}
    for group, class_list in grupos.items():
        info = train_group(group, class_list)
        if info:
            grupos_config[group] = info

    if not grupos_config:
        print("\nNo se entreno ningun grupo. Cada grupo necesita al menos 2 clases.")
        return

    config = {
        "frames_por_muestra": FRAMES_POR_MUESTRA,
        "sequence_len": SEQUENCE_LEN,
        "frame_features": FRAME_FEATURES,
        "features": SEQUENCE_FEATURES,
        "normalization": NORMALIZATION_ID,
        "grupos": grupos_config,
    }
    config_path = os.path.join(MODEL_DIR, "model_config.json")
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    print(f"\nConfiguracion guardada en: {config_path}")


if __name__ == "__main__":
    main()
