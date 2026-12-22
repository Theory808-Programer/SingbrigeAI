"""poses_abecedario.py - poses de las 27 letras (a-z y ñ) para hand_rig.py.

Ejecutar:  python poses_abecedario.py            -> escribe poses.json
Cada pose se puede abrir y ajustar en hand_editor.py.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hand_rig as H  # noqa: E402

CURL = [88, 95, 60]          # dedo cerrado sobre la palma
EXT = {}                     # dedo recto


def crl(extra=0.0):
    return {"flex": [CURL[0], CURL[1] + extra, CURL[2]]}


def fingers(index=None, middle=None, ring=None, pinky=None):
    """None = doblado (puño); {} = recto; dict = valores a medida."""
    out = {}
    for name, v in zip(H.FINGERS, (index, middle, ring, pinky)):
        out[name] = crl() if v is None else dict(v)
    return out


def pose(fingers_, thumb=None, rot=0, mirror=False, shift=(0, 0), trace=None):
    return {"rot": rot, "mirror": mirror, "shift": list(shift), "fingers": fingers_,
            "thumb": thumb or {}, "trace": trace}


def pinch(p, finger="index"):
    """Cierra el pulgar sobre la punta del dedo dado formando un anillo en el plano."""
    lay = H.layout(H.normalize(p))
    th = H.normalize(p)["thumb"]
    theta, bend = H.reach_thumb_planar(tuple(th["base"]), lay[finger]["tip"])
    p["thumb"].update({"theta": theta, "bend": bend, "flex": [0, 0, 0]})
    return p


def tilde(x0, x1, y, amp=8, n=4):
    return [[x0 + (x1 - x0) * i / (2 * n), y + (amp if i % 2 else -amp)] for i in range(2 * n + 1)]


def make():
    P = {}
    P["a"] = pose(fingers(), {"theta": -6, "flex": [0, 10, 10]})
    P["b"] = pose(fingers(EXT, EXT, EXT, EXT), {"theta": 72, "base": [-23, 10]})
    CB = {"bend": [-8, -18, -16]}
    P["c"] = pose(fingers(CB, CB, CB, CB), {"theta": -8, "bend": [0, 14, 12]}, rot=-90, mirror=True)
    P["d"] = pose(fingers(EXT), {"theta": 30, "flex": [20, 50, 40]})
    P["e"] = pose(fingers({"flex": [100, 100, 70]}, {"flex": [100, 100, 70]},
                          {"flex": [100, 100, 70]}, {"flex": [100, 100, 70]}),
                  {"theta": 80, "base": [-23, 12], "layer": "mid"})
    P["f"] = pinch(pose(fingers({"bend": [-6, -55, -50]}, EXT, EXT, EXT), {"theta": -30}))
    P["g"] = pose(fingers(EXT), {"theta": -22}, rot=90)
    P["h"] = pose(fingers(EXT, EXT), {"theta": 40, "flex": [30, 60, 40]}, rot=90)
    P["i"] = pose(fingers(None, None, None, EXT), {"theta": 62, "flex": [0, 20, 20]})
    P["j"] = pose(fingers(None, None, None, EXT), {"theta": 62, "flex": [0, 20, 20]},
                  shift=(-12, 4),
                  trace={"smooth": True, "pts": [[138, 16], [138, 56], [132, 84], [114, 92]]})
    P["k"] = pose(fingers({"spread": -10}, {"spread": 12}), {"theta": 26, "flex": [10, 45, 35]})
    P["l"] = pose(fingers(EXT), {"theta": -85, "layer": "back"})
    P["m"] = pose(fingers({"flex": [80, 112, 55]}, {"flex": [80, 112, 55]}, {"flex": [80, 112, 55]}),
                  {"theta": 76, "base": [-23, 15], "flex": [0, 35, 35], "layer": "mid"})
    P["n"] = pose(fingers({"flex": [80, 112, 55]}, {"flex": [80, 112, 55]}),
                  {"theta": 76, "base": [-23, 15], "flex": [0, 50, 50], "layer": "mid"})
    P["ñ"] = pose(fingers({"flex": [80, 112, 55]}, {"flex": [80, 112, 55]}),
                  {"theta": 76, "base": [-23, 15], "flex": [0, 50, 50], "layer": "mid"},
                  shift=(-14, 6), trace={"smooth": True, "pts": [[126, 36], [138, 26], [150, 36], [162, 26]]})
    P["o"] = pinch(pose(fingers({"bend": [-6, -55, -50]},
                                {"flex": [35, 40, 25]}, {"flex": [35, 40, 25]}, {"flex": [35, 40, 25]}),
                        {"theta": -30}))
    P["p"] = pose(fingers(EXT, {"flex": [40, 40, 30]}), {"theta": 30, "flex": [10, 45, 45]}, rot=180)
    P["q"] = pinch(pose(fingers({"bend": [-6, -55, -50]}, EXT), {"theta": -30}), "index")
    P["q"]["rot"] = 180
    P["r"] = pose(fingers({"spread": 14, "z": 5, "layer": "front"},
                          {"spread": -3, "z": 3, "layer": "front"}),
                  {"theta": 66, "flex": [0, 25, 25]})
    P["s"] = pose(fingers(), {"theta": 85, "base": [-23, -2], "flex": [0, 10, 10]})
    P["t"] = pose(fingers(), {"theta": 18, "flex": [30, 60, 40]})
    P["u"] = pose(fingers(EXT, EXT), {"theta": 62, "flex": [0, 25, 25]})
    P["v"] = pose(fingers({"spread": -9}, {"spread": 9}), {"theta": 62, "flex": [0, 25, 25]})
    P["w"] = pose(fingers({"spread": -11}, EXT, {"spread": 11}), {"theta": 68, "flex": [0, 35, 35]})
    P["x"] = pose(fingers({"flex": [30, 75, 40]}), {"theta": 80, "base": [-23, 3], "flex": [0, 20, 20]})
    P["y"] = pose(fingers(None, None, None, {"spread": 25}), {"theta": -85})
    P["z"] = pose(fingers(EXT), {"theta": 55, "flex": [0, 30, 30]}, shift=(-12, 6),
                  trace={"pts": [[124, 22], [160, 22], [124, 66], [160, 66]]})
    return P


if __name__ == "__main__":
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "poses.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(make(), fh, ensure_ascii=False, indent=1)
    print(len(make()), "poses ->", out)
