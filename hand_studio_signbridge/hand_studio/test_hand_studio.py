"""Pruebas de hand_rig.py, poses y hand_editor.py (con un Tk simulado).

    python test_hand_studio.py
"""
import json
import math
import os
import shutil
import sys
import tempfile
import types
import xml.etree.ElementTree as ET
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hand_rig as H  # noqa: E402
import poses_abecedario  # noqa: E402
import preview as P  # noqa: E402
import svg_engine as E  # noqa: E402

OK_TAGS = {"svg", "g", "path", "circle"}

# ======================================================================= RIG
# -- capsula: una vertical de largo 20 y ancho 10 cubre x -5..5 , y -25..5
prims = E.collect_primitives(ET.fromstring(
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><path d="%s"/></svg>' % H.capsule_d(20, 10)))
xs = [p[0] for p in prims[0]["pts"]]
ys = [p[1] for p in prims[0]["pts"]]
assert prims[0]["kind"] == "poly" and abs(min(xs) + 5) < 0.1 and abs(max(xs) - 5) < 0.1
assert abs(min(ys) + 25) < 0.2 and abs(max(ys) - 5) < 0.2, (min(ys), max(ys))

# -- escorzo: 90 deg de flexion deja el segmento casi sin longitud visible
segs, tip = H.chain((0, 0), 0, [(20, 12)], [90], [0])
assert segs[0]["length"] < 1e-6
segs, tip = H.chain((0, 0), 90, [(20, 12)], [0], [0])       # theta 90 = hacia la derecha
assert abs(tip[0] - 20) < 1e-6 and abs(tip[1]) < 1e-6

# -- los 27 SVGs: solo etiquetas permitidas, todo dentro del viewBox, motor sin errores
poses = poses_abecedario.make()
assert len(poses) == 27 and "ñ" in poses
for name, pose in poses.items():
    res = H.build(pose)
    root = ET.fromstring(res.svg)
    for el in root.iter():
        assert el.tag.split("}")[-1] in OK_TAGS, (name, el.tag)
    pr = E.collect_primitives(root)
    assert pr, name
    for p in pr:
        for x, y in p["pts"]:
            assert -0.5 <= x <= 170.5 and -0.5 <= y <= 128.0, (name, x, y)
    cv = P.render_fake(res.svg)
    assert any(c[0] == "polygon" for c in cv.calls), name
    assert "scale(" in res.svg and "<path" in res.svg
print("OK: 27 letras generan SVG valido y dentro del viewBox")

# -- orientación lateral se representa y exporta como proyección de perfil
front = H.build(poses["a"])
side = H.build(dict(poses["a"], orientation="side"))
assert side.svg != front.svg
side_root = ET.fromstring(side.svg)
side_palm = next(el for el in side_root.iter() if el.tag.endswith("rect"))
assert float(side_palm.get("width")) == H.SIDE_PALM_WIDTH
front_prims = E.collect_primitives(ET.fromstring(front.svg))
side_prims = E.collect_primitives(ET.fromstring(side.svg))
assert len(side_prims) > 0
assert any(abs(x - 85.0) > 10 for prim in side_prims for x, _ in prim["pts"])

paired = H.build(dict(poses["a"], second_hand=poses["b"]))
paired_root = ET.fromstring(paired.svg)
paired_prims = E.collect_primitives(paired_root)
assert len(paired.parts) == 10 and "primary:index" in paired.parts and "second:index" in paired.parts
assert len(paired_prims) > len(front_prims)
for pr in paired_prims:
    for x, y in pr["pts"]:
        assert -0.5 <= x <= 170.5 and -0.5 <= y <= 128.0, (x, y)
for hand_part in ("primary:index", "second:index"):
    tip = paired.parts[hand_part]["tip"]
    local = paired.to_part_local(hand_part, paired.to_part_view(hand_part, tip))
    assert abs(local[0] - tip[0]) < 1e-6 and abs(local[1] - tip[1]) < 1e-6

# -- espejo = imagen especular exacta
a = H.build(poses["l"])
b = H.build(dict(poses["l"], mirror=True))
pa = E.collect_primitives(ET.fromstring(a.svg))
pb = E.collect_primitives(ET.fromstring(b.svg))
assert len(pa) == len(pb)
ax = [x for p in pa for x, _ in p["pts"]]
bx = [x for p in pb for x, _ in p["pts"]]
assert abs((min(ax) + max(ax)) - (min(bx) + max(bx))) < 1.0   # mismo centro
assert abs((min(ax) - 85) + (max(bx) - 85)) < 1.5              # lado opuesto

# -- matriz mano -> vista y su inversa
res = H.build(poses["k"])
p0 = (3.0, -17.0)
q = res.to_view(p0)
r = res.to_local(q)
assert abs(r[0] - p0[0]) < 1e-6 and abs(r[1] - p0[1]) < 1e-6

# -- IK de dedo: llega al objetivo alcanzable y se acerca al limite si esta lejos
for finger in H.FINGERS:
    g = H.FINGER_GEOM[finger]
    for up in (10, 20, 30):
        tgt = (g["base"][0], g["base"][1] - up)
        spread, flex = H.reach_finger(finger, tgt)
        segs, tip = H.chain(g["base"], spread if spread is not None else 0.0, g["segs"], flex, [0, 0, 0])
        assert math.hypot(tip[0] - tgt[0], tip[1] - tgt[1]) < 1.5, (finger, up, tip, tgt)
sp, fl = H.reach_finger("index", (-19.5, -200))
assert max(fl) < 1.0                                           # muy lejos = dedo recto
sp, fl = H.reach_finger("index", (-19.5, 10))
assert fl[0] > 80                                              # debajo de la base = puño
# -- IK plana del pulgar toca el objetivo
th = H.THUMB_SEGS
tgt = (-35.0, -10.0)
theta, bend = H.reach_thumb_planar((-23, 9), tgt)
_, tip = H.chain((-23, 9), theta, th, [0, 0, 0], bend)
assert math.hypot(tip[0] - tgt[0], tip[1] - tgt[1]) < 1.0, tip
print("OK: rig, espejo, matrices e IK")

# ===================================================================== EDITOR
class Var:
    def __init__(self, value=None, **_):
        self.v = value

    def get(self):
        return self.v

    def set(self, v):
        self.v = v


class FakeScale:
    """Como tk.Scale: set() DISPARA command si el valor cambia."""

    def __init__(self, parent=None, from_=0, to=1, command=None, **kw):
        self.cmd, self.val, self.cfg = command, 0.0, dict(kw, from_=from_, to=to)

    def set(self, v):
        v = float(v)
        if v != self.val:
            self.val = v
            if self.cmd:
                self.cmd(str(v))

    def get(self):
        return self.val

    def config(self, **kw):
        self.cfg.update(kw)

    configure = config

    def pack(self, *a, **k):
        pass

    def bind(self, *a, **k):
        pass


class FakeCombo:
    def __init__(self, *a, textvariable=None, values=(), **k):
        self.values, self.var = values, textvariable

    def pack(self, *a, **k): pass
    def bind(self, *a, **k): pass
    def config(self, **kw): self.values = kw.get("values", self.values)


class FakeTkCanvas(P.FakeCanvas):
    def pack(self, *a, **k): pass
    def bind(self, *a, **k): pass
    def config(self, **k): pass


def install_fake_tk():
    tk = mock.MagicMock(name="tkinter")
    tk.END, tk.HORIZONTAL, tk.NORMAL, tk.DISABLED = "end", "horizontal", "normal", "disabled"
    tk.StringVar = tk.BooleanVar = Var
    tk.Scale = FakeScale
    tk.Canvas = lambda *a, **k: FakeTkCanvas()
    ttk = mock.MagicMock(name="ttk")
    ttk.Combobox = FakeCombo
    fd, mb, sd = mock.MagicMock(), mock.MagicMock(), mock.MagicMock()
    tk.ttk, tk.filedialog, tk.messagebox, tk.simpledialog = ttk, fd, mb, sd
    sys.modules.update({"tkinter": tk, "tkinter.ttk": ttk, "tkinter.filedialog": fd,
                        "tkinter.messagebox": mb, "tkinter.simpledialog": sd})
    return tk


install_fake_tk()
import hand_editor as HE  # noqa: E402

tmp = tempfile.mkdtemp()
try:
    pj = os.path.join(tmp, "poses.json")
    with open(pj, "w", encoding="utf-8") as fh:
        json.dump(poses, fh, ensure_ascii=False)
    guide_path = os.path.join(tmp, "signs_guide.json")
    guide_data = {"signos": {"a": {"titulo": "Letra A", "descripcion": "Puño", "pasos": ["Cerrar"]}}}
    with open(guide_path, "w", encoding="utf-8") as fh:
        json.dump(guide_data, fh, ensure_ascii=False)

    ed = HE.HandEditor(mock.MagicMock(), pj, initial_pose="a", export_dir=tmp, guide_path=guide_path)
    assert ed.current == "a" and ed.res is not None
    assert ed.default_svg_dir() == tmp
    assert ed.canvas.calls and ed.real.calls            # dibujo en las dos vistas
    assert ed.side.calls                                  # vista lateral renderizada
    ed.orientation_var.set("Lateral")
    ed.on_orientation()
    assert ed.pose["orientation"] == "side" and ed.side_tips
    assert ed.res.svg == H.build(ed._pose_data()).svg
    assert ed.res.svg != H.build(dict(ed._pose_data(), orientation="front")).svg
    ed.orientation_var.set("Frontal")
    ed.on_orientation()
    ed.load_pose("b")
    open_side_view = tuple(ed.side.calls)
    ed.load_pose("a")
    assert tuple(ed.side.calls) != open_side_view        # la proyección responde a la flexión

    # -- cargar una pose deja los sliders iguales a la pose (sin bucle de comandos)
    ed.load_pose("v")
    assert ed.sliders["spread"].get() == ed.pose["fingers"]["index"]["spread"] == -9.0
    assert ed.sliders["rot"].get() == 0.0 and len(ed.undo_stack) == 0

    # -- arrastrar la punta del indice hacia la base = dedo doblado
    ed.load_pose("b")
    assert ed.pose["fingers"]["index"]["flex"] == [0.0, 0.0, 0.0]
    tx, ty = ed.res.to_view(ed.res.parts["index"]["tip"])
    ed.on_press(types.SimpleNamespace(x=tx * HE.ZOOM, y=ty * HE.ZOOM, state=0))
    assert ed.dragging == "index" and ed.sel == "index" and len(ed.undo_stack) == 1
    bx, by = ed.res.to_view(H.FINGER_GEOM["index"]["base"])
    ed.on_drag(types.SimpleNamespace(x=bx * HE.ZOOM, y=(by - 18) * HE.ZOOM, state=0))
    assert 20 < ed.pose["fingers"]["index"]["flex"][0] < 60, ed.pose["fingers"]["index"]["flex"]
    ed.on_drag(types.SimpleNamespace(x=bx * HE.ZOOM, y=(by + 20) * HE.ZOOM, state=0))
    assert ed.pose["fingers"]["index"]["flex"][0] > 80, ed.pose["fingers"]["index"]["flex"]
    assert ed.sliders["flex0"].get() == ed.pose["fingers"]["index"]["flex"][0]
    ed.on_release()
    assert ed.dragging is None

    # -- deshacer vuelve al dedo recto
    ed.undo()
    assert ed.pose["fingers"]["index"]["flex"] == [0.0, 0.0, 0.0]
    assert ed.sliders["flex0"].get() == 0.0

    # -- arrastrar el pulgar cambia theta
    tx, ty = ed.res.to_view(ed.res.parts["thumb"]["tip"])
    ed.on_press(types.SimpleNamespace(x=tx * HE.ZOOM, y=ty * HE.ZOOM, state=0))
    assert ed.dragging == "thumb"
    old = ed.pose["thumb"]["theta"]
    ed.on_drag(types.SimpleNamespace(x=(tx - 30) * HE.ZOOM, y=(ty + 10) * HE.ZOOM, state=0))
    assert ed.pose["thumb"]["theta"] != old
    ed.on_release()

    # -- slider: rotar la mano y espejar
    ed.sliders["rot"].set(30)
    assert ed.pose["rot"] == 30.0
    ed.mirror_var.set(True)
    ed.on_mirror()
    assert ed.pose["mirror"] is True and "scale(-" in ed.res.svg
    n_calls = len(ed.canvas.calls)
    assert n_calls > 10

    # -- cambiar de parte actualiza sliders y capa
    ed.select("pinky")
    assert ed.sliders["spread"].cfg["to"] == 40
    ed.select("thumb")
    assert ed.sliders["spread"].cfg["to"] == 180 and ed.layer_var.get() == "front"

    # -- trazo
    ed.trace_var.set("10,10 60,10 10,60 60,60")
    ed.smooth_var.set(False)
    ed.apply_trace()
    assert ed.pose["trace"]["pts"][2] == [10.0, 60.0] and "ef4444" in ed.res.svg
    ed.clear_trace()
    assert ed.pose["trace"] is None

    # -- presets
    ed.preset_fist()
    assert all(ed.pose["fingers"][f]["flex"][0] == 88.0 for f in H.FINGERS)
    ed.preset_open()
    assert all(ed.pose["fingers"][f]["flex"] == [0.0] * 3 for f in H.FINGERS)

    # -- guardar y exportar
    ed.load_pose("a")
    ed.sliders["rot"].set(15)
    ed.save_pose()
    with open(pj, encoding="utf-8") as fh:
        assert json.load(fh)["a"]["rot"] == 15.0
    saved_svg = os.path.join(tmp, "a.svg")
    assert os.path.isfile(saved_svg)
    with open(saved_svg, encoding="utf-8") as fh:
        assert fh.read() == H.build(ed.pose).svg
    with open(guide_path, encoding="utf-8") as fh:
        saved_guide = json.load(fh)
    assert saved_guide["signos"]["a"]["svg"] == "a.svg"
    out = os.path.join(tmp, "a.svg")
    HE.filedialog.asksaveasfilename.return_value = out
    ed.export_one()
    assert os.path.getsize(out) > 500 and ET.parse(out).getroot().get("viewBox") == "0 0 170 127.5"
    with open(guide_path, encoding="utf-8") as fh:
        saved_guide = json.load(fh)
    assert saved_guide["signos"]["a"]["svg"] == "a.svg"
    assert saved_guide["signos"]["a"]["pasos"] == ["Cerrar"]
    HE.filedialog.askdirectory.return_value = os.path.join(tmp, "todas")
    ed.export_all()
    assert len(os.listdir(os.path.join(tmp, "todas"))) == 27
    assert os.path.exists(os.path.join(tmp, "todas", "ñ.svg"))
    with open(guide_path, encoding="utf-8") as fh:
        saved_guide = json.load(fh)
    assert saved_guide["signos"]["a"]["svg"] == "todas/a.svg"
    ed.copy_svg()

    # -- orientación de perfil y segunda mano independiente
    ed.second_enabled_var.set(True)
    ed.on_second_hand_toggle()
    assert ed.second_pose is not None and ed.second_pose["mirror"] is not ed.primary_pose["mirror"]
    ed.hand_var.set("Segunda")
    ed.on_hand_select()
    ed.sliders["rot"].set(25)
    ed.orientation_var.set("Lateral")
    ed.on_orientation()
    assert ed.second_pose["rot"] == 25.0 and ed.second_pose["orientation"] == "side"
    assert "second:index" in ed.res.parts
    assert "second:index" in ed.side_tips
    tx, ty = ed.side_tips["second:index"]
    ed.on_press(types.SimpleNamespace(x=tx, y=ty, state=0))
    assert ed.active_hand == "second" and ed.sel == "index" and ed.dragging == "second:index"
    primary_flex = ed.primary_pose["fingers"]["index"]["flex"][:]
    second_flex = ed.second_pose["fingers"]["index"]["flex"][:]
    side_base = H.layout_side(ed.second_pose)["index"]["base"]
    tx, ty = ed.res.to_part_view("second:index", (side_base[0], side_base[1] - 18))
    ed.on_drag(types.SimpleNamespace(x=tx * HE.ZOOM, y=ty * HE.ZOOM, state=0))
    assert ed.second_pose["fingers"]["index"]["flex"] != second_flex
    assert ed.primary_pose["fingers"]["index"]["flex"] == primary_flex
    ed.on_release()
    ed.save_pose()
    with open(pj, encoding="utf-8") as fh:
        saved_pose = json.load(fh)["a"]
    assert saved_pose["second_hand"]["orientation"] == "side"
    assert saved_pose["second_hand"]["rot"] == 25.0
    assert saved_pose["rot"] == 15.0
    primary_pose = json.loads(json.dumps(ed.primary_pose))
    ed.second_enabled_var.set(False)
    ed.on_second_hand_toggle()
    ed.undo()
    assert ed.second_pose is None and ed.primary_pose == primary_pose
    print("OK: editor (arrastre, sliders, deshacer, trazo, guardar, exportar) con Tk simulado")
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print("TODAS LAS PRUEBAS PASARON")
