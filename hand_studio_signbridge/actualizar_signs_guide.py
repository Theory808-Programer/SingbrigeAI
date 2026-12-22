"""Apunta cada letra de signs_guide.json a su SVG propio (assets/svgs/<letra>.svg).

Uso:   python actualizar_signs_guide.py ruta/a/signs_guide.json
- Hace una copia de seguridad (signs_guide.json.bak) antes de escribir.
- Solo cambia la clave "svg" de las letras a-z y ñ; no toca palabras ni otros campos.
- Busca las letras en cualquier nivel del JSON, por si estan dentro de otro objeto.
"""
import json
import shutil
import sys

LETRAS = list("abcdefghijklmnopqrstuvwxyz") + ["ñ"]


def contenedor_de_letras(nodo):
    if isinstance(nodo, dict):
        if "a" in nodo and isinstance(nodo["a"], dict) and "titulo" in nodo["a"]:
            return nodo
        for v in nodo.values():
            r = contenedor_de_letras(v)
            if r is not None:
                return r
    elif isinstance(nodo, list):
        for v in nodo:
            r = contenedor_de_letras(v)
            if r is not None:
                return r
    return None


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    ruta = sys.argv[1]
    with open(ruta, encoding="utf-8") as fh:
        datos = json.load(fh)
    cont = contenedor_de_letras(datos)
    if cont is None:
        sys.exit("No encontre la entrada 'a' con 'titulo' en el JSON.")
    cambiadas, faltan = [], []
    for letra in LETRAS:
        if letra in cont and isinstance(cont[letra], dict):
            nuevo = "assets/svgs/%s.svg" % letra
            if cont[letra].get("svg") != nuevo:
                cont[letra]["svg"] = nuevo
                cambiadas.append(letra)
        else:
            faltan.append(letra)
    shutil.copyfile(ruta, ruta + ".bak")
    with open(ruta, "w", encoding="utf-8") as fh:
        json.dump(datos, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    print("Actualizadas:", " ".join(cambiadas) or "(ninguna)")
    if faltan:
        print("No estaban en el JSON:", " ".join(faltan))
    print("Copia de seguridad:", ruta + ".bak")


if __name__ == "__main__":
    main()
