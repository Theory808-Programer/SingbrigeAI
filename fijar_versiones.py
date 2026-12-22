"""Fija en requirements.txt las versiones exactas instaladas en esta PC.

Uso (desde la carpeta del proyecto, con el mismo Python que ejecuta SignBridge):

    python fijar_versiones.py

Que hace:
  1. Guarda el archivo actual como requirements_original.txt (solo la primera vez).
  2. Cambia cada ">=" por "==" con la version que tienes instalada.
  3. Anota la version de Python en requirements.txt y en COMO_USAR_REQUIREMENTS.txt.

Un paquete que no este instalado se deja como estaba y se avisa en pantalla.
"""

import os
import platform
import re
import shutil
from datetime import date
from importlib import metadata

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REQ = os.path.join(BASE_DIR, "requirements.txt")
BACKUP = os.path.join(BASE_DIR, "requirements_original.txt")
GUIDE = os.path.join(BASE_DIR, "COMO_USAR_REQUIREMENTS.txt")
MARK = "# Versiones fijadas"


def main():
    with open(REQ, encoding="utf-8") as f:
        lines = f.read().splitlines()

    if not os.path.exists(BACKUP):
        shutil.copyfile(REQ, BACKUP)
        print(f"Respaldo creado: {os.path.basename(BACKUP)}")

    py_version = platform.python_version()
    out = [f"{MARK} el {date.today().isoformat()} con Python {py_version}"]
    missing = []

    for line in lines:
        text = line.strip()
        if not text or text.startswith("#"):
            if not text.startswith(MARK):
                out.append(line)
            continue

        requirement, _, marker = text.partition(";")
        name = re.split(r"[<>=!~\s\[]", requirement.strip(), maxsplit=1)[0]
        try:
            version = metadata.version(name)
        except metadata.PackageNotFoundError:
            missing.append(name)
            out.append(line)
            continue

        pinned = f"{name}=={version}"
        if marker.strip():
            pinned += f"; {marker.strip()}"
        out.append(pinned)
        print(f"  {pinned}")

    with open(REQ, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")

    if os.path.exists(GUIDE):
        with open(GUIDE, encoding="utf-8") as f:
            guide = f.read()
        note = "VERSION DE PYTHON USADA EN EL PROYECTO:"
        guide = re.sub(rf"\n*{note}.*\n?", "\n", guide).rstrip("\n")
        guide += (f"\n\n{note} {py_version}\n")
        with open(GUIDE, "w", encoding="utf-8") as f:
            f.write(guide)

    print(f"\nrequirements.txt actualizado (Python {py_version}).")
    if missing:
        print("No instalados en este Python (se dejaron sin fijar): "
              + ", ".join(missing))


if __name__ == "__main__":
    main()
