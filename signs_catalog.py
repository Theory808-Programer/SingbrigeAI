"""
SignBridge AI - Catalogo de señas
Separa las señas en dos grupos: LETRAS (alfabeto) y PALABRAS COMUNES,
y guarda la categoria elegida por el usuario en modelo/sign_categories.json.

Regla automatica: una seña cuyo nombre tiene un solo caracter es una LETRA;
cualquier nombre con mas de un caracter es una PALABRA COMUN.
La eleccion manual (al crear la seña) tiene prioridad sobre la regla.
"""

import os
import json

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "modelo")
DATA_DIR = os.path.join(BASE_DIR, "Datos_Señas")

GROUP_LETTERS = "letras"
GROUP_WORDS = "palabras"
GROUP_NUMBERS = "numeros"
GROUP_NONE = "ninguna"
GROUPS = (GROUP_LETTERS, GROUP_WORDS, GROUP_NUMBERS, GROUP_NONE)

CATEGORIES_PATH = os.path.join(MODEL_DIR, "sign_categories.json")

GROUP_LABELS = {
    GROUP_LETTERS: "Letras",
    GROUP_WORDS: "Palabras comunes",
    GROUP_NUMBERS: "Números",
    GROUP_NONE: "Ninguna / Transición",
}


def normalize(name):
    return (name or "").strip().lower()


def auto_group(name):
    """Regla automatica: dígitos => números, 1 letra => letra, resto => palabra."""
    key = normalize(name)
    if key in ("ninguna", "none", "transicion", "transición", "reposo"):
        return GROUP_NONE
    if len(key) == 1 and key.isascii() and key.isdigit():
        return GROUP_NUMBERS
    return GROUP_LETTERS if len(key) == 1 else GROUP_WORDS


def load_categories():
    """Carga el mapa {seña: grupo}. Vacio si no existe el archivo."""
    if not os.path.exists(CATEGORIES_PATH):
        return {}
    try:
        with open(CATEGORIES_PATH, encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_categories(categories):
    os.makedirs(MODEL_DIR, exist_ok=True)
    with open(CATEGORIES_PATH, "w", encoding="utf-8") as f:
        json.dump(categories, f, indent=2, ensure_ascii=False)


def set_category(name, group):
    """Guarda la categoria elegida para una seña."""
    if group not in GROUPS:
        return False
    categories = load_categories()
    categories[normalize(name)] = group
    save_categories(categories)
    return True


def group_of(name, categories=None):
    """Devuelve el grupo de una seña (eleccion manual o regla automatica)."""
    key = normalize(name)
    if categories is None:
        categories = load_categories()
    group = categories.get(key)
    if group in GROUPS:
        return group
    return auto_group(key)


def split_groups(class_names, categories=None):
    """Separa una lista de clases en (letras, palabras), excluyendo números."""
    if categories is None:
        categories = load_categories()
    letters, words = [], []
    for name in class_names:
        group = group_of(name, categories)
        if group == GROUP_LETTERS:
            letters.append(name)
        elif group == GROUP_WORDS:
            words.append(name)
    return letters, words


def split_all_groups(class_names, categories=None):
    """Separa una lista de clases en letras, palabras y números."""
    if categories is None:
        categories = load_categories()
    letters, words, numbers = [], [], []
    for name in class_names:
        group = group_of(name, categories)
        if group == GROUP_LETTERS:
            letters.append(name)
        elif group == GROUP_WORDS:
            words.append(name)
        elif group == GROUP_NUMBERS:
            numbers.append(name)
    return letters, words, numbers


def group_label(group):
    return GROUP_LABELS.get(group, group)
