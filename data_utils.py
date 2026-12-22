"""Utilidades de metadatos del dataset.

Cada muestra puede guardar un archivo ``sample_meta.json`` con la persona
que la grabo. Esto permite validar con GroupKFold/LeaveOneGroupOut y medir
generalizacion a personas nuevas.

Las muestras antiguas sin metadatos se tratan como grabaciones separadas
(no como una sola persona) para no filtrar datos entre entrenamiento y
validacion.
"""

import json
import os

META_FILENAME = "sample_meta.json"


def normalize_person_id(person_id):
    person_id = (person_id or "").strip()
    return person_id or "P1"


def read_sample_meta(sample_dir):
    path = os.path.join(sample_dir, META_FILENAME)
    if not os.path.exists(path):
        return {}
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def write_sample_meta(sample_dir, person_id, sign, group=None, dynamic=None):
    os.makedirs(sample_dir, exist_ok=True)
    data = {
        "person_id": normalize_person_id(person_id),
        "sign": (sign or "").strip().lower(),
    }
    if group:
        data["group"] = group
    if dynamic is not None:
        data["dynamic"] = bool(dynamic)
    with open(os.path.join(sample_dir, META_FILENAME), "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    return data


def sample_person(sample_dir):
    return read_sample_meta(sample_dir).get("person_id")


def sample_group(sample_dir, class_name="", sample_name=""):
    """Devuelve el grupo de validacion de una muestra.

    Con person_id devuelve ``person:<id>|sample:<clase>/<muestra>``: asi
    ``group_cv`` puede validar por persona cuando hay datos suficientes de
    cada una, o por grabacion cuando no. Sin person_id usa solo la ruta
    unica de la grabacion. En ambos casos los frames de una misma grabacion
    nunca quedan repartidos entre entrenamiento y validacion.
    """
    recording = f"sample:{class_name}/{sample_name}"
    person_id = sample_person(sample_dir)
    if person_id:
        return f"person:{normalize_person_id(person_id)}|{recording}"
    return recording


def has_person_metadata(sample_dirs):
    return bool(sample_dirs) and all(sample_person(d) for d in sample_dirs)


# Una persona solo sirve como grupo de validacion si aporta al menos esta
# fraccion de las muestras y tiene ejemplos de todas las clases.
MIN_PERSON_SHARE = 0.15


def _person_of(group):
    group = str(group)
    if group.startswith("person:"):
        return group.split("|", 1)[0]
    return None


class _PersonSplit:
    """Aplica un validador de scikit-learn agrupando por persona."""

    def __init__(self, inner):
        self.inner = inner

    def split(self, X, y=None, groups=None):
        persons = [_person_of(g) for g in groups]
        return self.inner.split(X, y, persons)

    def get_n_splits(self, X=None, y=None, groups=None):
        persons = [_person_of(g) for g in groups] if groups is not None else None
        return self.inner.get_n_splits(X, y, persons)


def _persons_usable(groups, y=None):
    """Devuelve (personas utilizables?, personas con datos insuficientes)."""
    persons = [_person_of(g) for g in groups]
    if not persons or any(p is None for p in persons):
        return False, []
    unique = sorted(set(persons))
    if len(unique) < 2:
        return False, []
    total = len(persons)
    all_classes = set(y) if y is not None else None
    weak = []
    for person in unique:
        idx = [i for i, p in enumerate(persons) if p == person]
        few = len(idx) < MIN_PERSON_SHARE * total
        incomplete = (all_classes is not None
                      and set(y[i] for i in idx) != all_classes)
        if few or incomplete:
            weak.append(person.split(":", 1)[1])
    return not weak, weak


def group_cv(groups, y=None):
    """Devuelve (cv, descripcion) apropiado para los datos disponibles.

    - Por persona (mide generalizacion a gente nueva) solo si TODAS las
      personas tienen suficientes muestras de todas las clases.
    - Si no, por grabacion: sigue sin mezclar frames de una misma
      grabacion, pero no deja a una persona con pocos datos como unico
      conjunto de entrenamiento (eso producia accuracies cercanas al azar).
    """
    from sklearn.model_selection import GroupKFold, LeaveOneGroupOut, StratifiedKFold

    groups = [str(g) for g in groups]
    if y is not None:
        y = [int(v) for v in y]

    usable, weak = _persons_usable(groups, y)
    if usable:
        n_persons = len(set(_person_of(g) for g in groups))
        if n_persons >= 5:
            return _PersonSplit(GroupKFold(n_splits=5)), "Por persona: GroupKFold(5)"
        return _PersonSplit(LeaveOneGroupOut()), "Por persona: LeaveOneGroupOut"

    nota = ""
    if weak:
        nota = f" (datos insuficientes de: {', '.join(weak)})"

    if len(set(groups)) >= 5:
        # StratifiedGroupKFold exige al menos 5 grabaciones por clase; si
        # alguna clase tiene menos, usa GroupKFold (sin estratificar).
        por_clase = {}
        for g, c in zip(groups, y if y is not None else [0] * len(groups)):
            por_clase.setdefault(c, set()).add(g)
        if y is None or min(len(s) for s in por_clase.values()) >= 5:
            try:
                from sklearn.model_selection import StratifiedGroupKFold
                cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
                return cv, "Por grabacion: StratifiedGroupKFold(5)" + nota
            except ImportError:
                pass
        return GroupKFold(n_splits=5), "Por grabacion: GroupKFold(5)" + nota
    return (StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
            "StratifiedKFold(3)" + nota)
