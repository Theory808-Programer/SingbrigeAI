"""hand_rig.py - mano articulada que genera SVG para el visor de SignBridge.

Una POSE (diccionario / JSON) describe la mano; build(pose) devuelve el SVG ya listo.
El SVG usa solo lo que entiende svg_engine.py: <g transform>, path con C y L, rellenos.

Modelo
------
* Cada dedo son 3 falanges (proximal, media, distal). Cada articulacion tiene dos grados:
    flex  (grados): flexion hacia la palma. Vista de frente, el dedo se ACORTA (escorzo):
                    longitud visible = largo * cos(flexion acumulada). 90 deg = apunta a la camara.
    bend  (grados): giro dentro del plano (lateral). Sirve para ganchos y para la "C".
  spread = apertura lateral del dedo completo (grados, + = hacia la derecha).
* El pulgar tiene 3 segmentos (metacarpiano, proximal, distal) y se coloca con base y theta.
* layer = "back" (detras de la palma), "mid" (sobre la palma, bajo los dedos doblados) o
  "front" (encima de todo). En los dedos "auto" elige back/front segun la flexion.
* rot / mirror / shift / orientation / auto-encuadre: la mano se gira, se espeja (mano izquierda)
  y se encuadra en vista frontal o en proyección de perfil dentro del viewBox 170 x 127.5.
* trace = trazo rojo de movimiento (J, Z, N con tilde...): puntos en coordenadas del viewBox.
"""
import copy
import json
import math
import os
import sys
import xml.etree.ElementTree as ET

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import svg_engine as E  # noqa: E402

VB_W, VB_H = 170.0, 127.5
MARGIN = 6.0
FILL, EDGE, RED = "#dbeafe", "#3b82f6", "#ef4444"
STROKE_W = 2.0
FINGERS = ("index", "middle", "ring", "pinky")
SIDE_PALM_WIDTH = 14.0

# (x, y) de la base respecto al centro de la palma; segmentos = (largo, ancho)
FINGER_GEOM = {
    "index":  {"base": (-19.5, -19.0), "segs": [(20, 12.0), (12, 11.5), (10, 11.0)]},
    "middle": {"base": (-6.5, -20.0),  "segs": [(23, 12.5), (14, 12.0), (10, 11.5)]},
    "ring":   {"base": (6.5, -19.5),   "segs": [(21, 12.0), (13, 11.5), (10, 11.0)]},
    "pinky":  {"base": (19.5, -17.0),  "segs": [(16, 10.5), (10, 10.0), (9, 9.5)]},
}
THUMB_SEGS = [(17, 14.0), (16, 13.0), (13, 12.0)]
CURL_PROFILE = (88.0, 95.0, 60.0)     # flexion de un puño cerrado (para arrastrar con el raton)
THUMB_PROFILE = (30.0, 60.0, 60.0)

PALM_D = ("M -26 -20 L 26 -20 C 28.5 -4 27.5 13 21 27 L 15 42 L -15 42 L -21 27 "
          "C -27.5 13 -28.5 -4 -26 -20 Z")

DEFAULT_POSE = {
    "name": "", "rot": 0.0, "mirror": False, "orientation": "front", "shift": [0.0, 0.0],
    "fingers": {f: {"flex": [0.0, 0.0, 0.0], "bend": [0.0, 0.0, 0.0], "spread": 0.0,
                    "layer": "auto", "z": i} for i, f in enumerate(FINGERS)},
    "thumb": {"base": [-23.0, 9.0], "theta": -35.0, "flex": [0.0, 0.0, 0.0],
              "bend": [0.0, 0.0, 0.0], "layer": "front", "z": 10},
    "trace": None,
}


# ------------------------------------------------------------------- utilidades
def n(v):
    s = ("%.2f" % v).rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def _normalize_hand(pose):
    out = copy.deepcopy(DEFAULT_POSE)
    for k in ("name", "rot", "mirror", "orientation", "shift", "trace"):
        if k in pose:
            out[k] = copy.deepcopy(pose[k])
    if out["orientation"] not in ("front", "side"):
        out["orientation"] = "front"
    for f in FINGERS:
        out["fingers"][f].update(copy.deepcopy(pose.get("fingers", {}).get(f, {})))
    out["thumb"].update(copy.deepcopy(pose.get("thumb", {})))
    for part in list(out["fingers"].values()) + [out["thumb"]]:
        for key in ("flex", "bend"):
            v = list(part[key]) + [0.0] * 3
            part[key] = [float(x) for x in v[:3]]
        part["spread"] = float(part.get("spread", 0.0))
    return out


def normalize(pose):
    """Devuelve una pose normalizada, con una segunda mano opcional."""
    out = _normalize_hand(pose)
    second = pose.get("second_hand")
    if isinstance(second, dict):
        out["second_hand"] = _normalize_hand(second)
    return out


def _wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


def chain(base, theta, segs, flex, bend):
    """Cadena de falanges en vista frontal. Devuelve (segmentos, punta)."""
    x, y = base
    phi, a, out = 0.0, theta, []
    for (length, width), f, b in zip(segs, flex, bend):
        phi += f
        a += b
        proj = length * math.cos(math.radians(phi))
        alpha = a if proj >= 0 else a + 180.0
        ln = abs(proj)
        out.append({"alpha": alpha, "length": ln, "width": width, "start": (x, y)})
        x += ln * math.sin(math.radians(alpha))
        y -= ln * math.cos(math.radians(alpha))
    return out, (x, y)


def capsule_d(length, width):
    """Capsula vertical de (0,0) a (0,-length), extremos redondos con curvas cubicas C."""
    r = width / 2.0
    k = 0.5523 * r
    ln = length
    return ("M %s 0 L %s %s C %s %s %s %s 0 %s C %s %s %s %s %s %s L %s 0 "
            "C %s %s %s %s 0 %s C %s %s %s %s %s 0 Z") % (
        n(-r), n(-r), n(-ln), n(-r), n(-ln - k), n(-k), n(-ln - r), n(-ln - r),
        n(k), n(-ln - r), n(r), n(-ln - k), n(r), n(-ln), n(r),
        n(r), n(k), n(k), n(r), n(r), n(-k), n(r), n(-r), n(k), n(-r))


def _emit_chain(segs, ind):
    lines = []

    def rec(i, pad):
        s = segs[i]
        if i == 0:
            tr = "translate(%s %s)" % (n(s["start"][0]), n(s["start"][1]))
            if abs(s["alpha"]) > 0.05:
                tr += " rotate(%s)" % n(s["alpha"])
        else:
            delta = _wrap180(s["alpha"] - segs[i - 1]["alpha"])
            tr = "translate(0 %s)" % n(-segs[i - 1]["length"])
            if abs(delta) > 0.05:
                tr += " rotate(%s)" % n(delta)
        lines.append('%s<g transform="%s">' % (pad, tr))
        lines.append('%s  <path d="%s"/>' % (pad, capsule_d(s["length"], s["width"])))
        if i + 1 < len(segs):
            rec(i + 1, pad + "  ")
        lines.append("%s</g>" % pad)

    rec(0, ind)
    return lines


# --------------------------------------------------------------------- trazos
def smooth_path(pts):
    """Curva suave (Catmull-Rom -> Bezier cubica C) por los puntos dados."""
    if len(pts) < 3:
        return "M %s %s L %s %s" % (n(pts[0][0]), n(pts[0][1]), n(pts[-1][0]), n(pts[-1][1]))
    d = "M %s %s" % (n(pts[0][0]), n(pts[0][1]))
    for i in range(len(pts) - 1):
        p0, p1 = pts[max(i - 1, 0)], pts[i]
        p2, p3 = pts[i + 1], pts[min(i + 2, len(pts) - 1)]
        c1 = (p1[0] + (p2[0] - p0[0]) / 6.0, p1[1] + (p2[1] - p0[1]) / 6.0)
        c2 = (p2[0] - (p3[0] - p1[0]) / 6.0, p2[1] - (p3[1] - p1[1]) / 6.0)
        d += " C %s %s %s %s %s %s" % (n(c1[0]), n(c1[1]), n(c2[0]), n(c2[1]), n(p2[0]), n(p2[1]))
    return d


def trace_svg(tr):
    if not tr or len(tr.get("pts", [])) < 2:
        return []
    pts = [tuple(p) for p in tr["pts"]]
    if tr.get("smooth", False):
        d = smooth_path(pts)
    else:
        d = "M " + " L ".join("%s %s" % (n(x), n(y)) for x, y in pts)
    a, b = pts[-2], pts[-1]
    ang = math.atan2(b[1] - a[1], b[0] - a[0])
    h = [(b[0] + 7 * math.cos(ang + s), b[1] + 7 * math.sin(ang + s)) for s in (2.6, -2.6)]
    head = "M %s %s L %s %s L %s %s" % (n(h[0][0]), n(h[0][1]), n(b[0]), n(b[1]), n(h[1][0]), n(h[1][1]))
    return [
        '<path d="%s" fill="none" stroke="%s" stroke-width="3"/>' % (d, RED),
        '<path d="%s" fill="none" stroke="%s" stroke-width="3"/>' % (head, RED),
        '<circle cx="%s" cy="%s" r="3.5" fill="%s" stroke="%s" stroke-width="1"/>'
        % (n(pts[0][0]), n(pts[0][1]), RED, RED),
    ]


# ------------------------------------------------------------------ ensamblado
def layout(p):
    """Calcula segmentos y puntas en el marco local de la mano (antes de girar/espejar)."""
    parts = {}
    for f in FINGERS:
        d = p["fingers"][f]
        g = FINGER_GEOM[f]
        segs, tip = chain(g["base"], d["spread"], g["segs"], d["flex"], d["bend"])
        layer = d["layer"]
        if layer == "auto":
            layer = "front" if d["flex"][0] >= 35 else "back"
        parts[f] = {"segs": segs, "tip": tip, "layer": layer, "z": d["z"], "base": g["base"]}
    t = p["thumb"]
    segs, tip = chain(tuple(t["base"]), t["theta"], THUMB_SEGS, t["flex"], t["bend"])
    parts["thumb"] = {"segs": segs, "tip": tip, "layer": t["layer"], "z": t["z"], "base": tuple(t["base"])}
    return parts


def layout_side(p):
    """Calcula la proyección lateral y sus puntas en coordenadas locales."""
    parts = {}
    digits = [(f, FINGER_GEOM[f]["base"], FINGER_GEOM[f]["segs"],
               p["fingers"][f]["flex"], p["fingers"][f]["bend"], p["fingers"][f]["spread"])
              for f in FINGERS]
    thumb = p["thumb"]
    digits.append(("thumb", thumb["base"], THUMB_SEGS, thumb["flex"], thumb["bend"], thumb["theta"]))
    for name, base, segments, flex, bend, theta in digits:
        depth, along = 0.0, float(base[1])
        points = [(float(base[0]) * 0.12, along)]
        phi, alpha = 0.0, float(theta) + float(p["rot"])
        for (length, width), f, b in zip(segments, flex, bend):
            phi += float(f)
            alpha += float(b)
            depth += length * math.sin(math.radians(phi))
            along -= length * math.cos(math.radians(phi)) * math.cos(math.radians(alpha))
            points.append((float(base[0]) * 0.12 + depth, along))
        parts[name] = {
            "tip": points[-1],
            "segments": [(points[i], points[i + 1], segments[i][1]) for i in range(len(segments))],
            "layer": "front",
            "z": 10 if name == "thumb" else FINGERS.index(name),
            "base": points[0],
        }
    return parts


def _side_body(parts):
    half_width = SIDE_PALM_WIDTH / 2.0
    out = ['<rect x="%s" y="-20" width="%s" height="62"/>' %
           (n(-half_width), n(SIDE_PALM_WIDTH))]
    for name in sorted(parts, key=lambda key: parts[key]["z"]):
        for start, end, width in parts[name]["segments"]:
            d = "M %s %s L %s %s" % (n(start[0]), n(start[1]), n(end[0]), n(end[1]))
            out.append('<path d="%s" fill="none" stroke="%s" stroke-width="%s"/>' %
                       (d, EDGE, n(max(4.0, width * 0.75))))
            out.append('<path d="%s" fill="none" stroke="%s" stroke-width="%s"/>' %
                       (d, FILL, n(max(2.0, width * 0.75 - 2.0))))
    return out


def _body(parts):
    out = []
    for layer in ("back", "mid", "front"):
        if layer == "mid":
            out.append('<path d="%s"/>' % PALM_D)          # la palma separa back de mid/front
        items = sorted((v["z"], k) for k, v in parts.items() if v["layer"] == layer)
        for _, k in items:
            out.append("<!-- %s -->" % k)
            out.extend(_emit_chain(parts[k]["segs"], ""))
    return out


def _indent(lines, pad):
    return [pad + ln for ln in lines]


def _bbox(prims):
    xs, ys = [], []
    for pr in prims:
        h = pr["width"] / 2.0 if pr["stroke"] else 0.0
        for x, y in pr["pts"]:
            xs += [x - h, x + h]
            ys += [y - h, y + h]
    return min(xs), min(ys), max(xs), max(ys)


def mat_inv(m):
    a, b, c, d, e, f = m
    det = a * d - b * c
    ia, ib, ic, id_ = d / det, -b / det, -c / det, a / det
    return (ia, ib, ic, id_, -(ia * e + ic * f), -(ib * e + id_ * f))


class Result:
    def __init__(self, svg, matrix, parts, pose, scale, part_matrices=None):
        self.svg, self.matrix, self.parts, self.pose, self.scale = svg, matrix, parts, pose, scale
        self.part_matrices = part_matrices or {key: matrix for key in parts}

    def to_view(self, p):
        return E.apply(self.matrix, p)

    def to_local(self, p):
        return E.apply(mat_inv(self.matrix), p)

    def to_part_view(self, part, p):
        return E.apply(self.part_matrices[part], p)

    def to_part_local(self, part, p):
        return E.apply(mat_inv(self.part_matrices[part]), p)


def _build_single(p):
    if p["orientation"] == "side":
        parts = layout_side(p)
        body = _side_body(parts)
    else:
        parts = layout(p)
        body = _body(parts)
    rot = float(p["rot"])
    mx = -1.0 if p["mirror"] else 1.0

    head = ('<svg width="170" height="127.5" viewBox="0 0 170 127.5" fill="%s" stroke="%s" '
            'stroke-width="%s" stroke-linecap="round" stroke-linejoin="round" '
            'xmlns="http://www.w3.org/2000/svg">' % (FILL, EDGE, n(STROKE_W)))

    render_rot = 0.0 if p["orientation"] == "side" else rot
    inner = ['<g transform="rotate(%s)">' % n(render_rot)] + _indent(body, "  ") + ["</g>"]
    probe = [head, '<g transform="scale(%s 1)">' % n(mx)] + inner + ["</g>", "</svg>"]
    prims = E.collect_primitives(ET.fromstring("\n".join(probe)))
    x0, y0, x1, y1 = _bbox(prims)
    bw, bh = x1 - x0, y1 - y0
    s = min(1.0, (VB_W - 2 * MARGIN) / bw, (VB_H - 2 * MARGIN) / bh)
    cx = VB_W / 2.0 + p["shift"][0] - s * (x0 + x1) / 2.0
    cy = VB_H / 2.0 + p["shift"][1] - s * (y0 + y1) / 2.0

    gattr = 'transform="translate(%s %s) scale(%s %s)"' % (n(cx), n(cy), n(s * mx), n(s))
    if s < 0.999:
        gattr += ' stroke-width="%s"' % n(STROKE_W / s)
    lines = [head, "  <g %s>" % gattr] + _indent(inner, "    ") + ["  </g>"]
    lines += _indent(trace_svg(p["trace"]), "  ")
    lines.append("</svg>")
    matrix = E.mul(E.parse_transform("translate(%s %s) scale(%s %s)" % (cx, cy, s * mx, s)),
                   E.parse_transform("rotate(%s)" % render_rot))
    return Result("\n".join(lines) + "\n", matrix, parts, p, s)


def build(pose):
    """Pose -> Result(svg, matrix, parts, ...). El SVG queda encuadrado y listo para guardar."""
    p = normalize(pose)
    second = p.pop("second_hand", None)
    full_pose = copy.deepcopy(p)
    primary_result = _build_single(p)
    if second is None:
        return primary_result
    full_pose["second_hand"] = copy.deepcopy(second)

    second_result = _build_single(second)
    scale = 0.43
    placements = {
        "primary": (46.0, VB_H / 2.0),
        "second": (124.0, VB_H / 2.0),
    }
    head = ('<svg width="170" height="127.5" viewBox="0 0 170 127.5" fill="%s" stroke="%s" '
            'stroke-width="%s" stroke-linecap="round" stroke-linejoin="round" '
            'xmlns="http://www.w3.org/2000/svg">' % (FILL, EDGE, n(STROKE_W)))
    lines = [head]
    parts, part_matrices = {}, {}
    for name, result in (("primary", primary_result), ("second", second_result)):
        x, y = placements[name]
        placement = E.parse_transform(
            "translate(%s %s) scale(%s) translate(%s %s)"
            % (n(x), n(y), n(scale), n(-VB_W / 2.0), n(-VB_H / 2.0))
        )
        lines.append('  <g transform="translate(%s %s) scale(%s) translate(%s %s)">' %
                     (n(x), n(y), n(scale), n(-VB_W / 2.0), n(-VB_H / 2.0)))
        lines.extend(_indent(result.svg.splitlines()[1:-1], "    "))
        lines.append("  </g>")
        matrix = E.mul(placement, result.matrix)
        for key, value in result.parts.items():
            part_key = "%s:%s" % (name, key)
            parts[part_key] = value
            part_matrices[part_key] = matrix
    lines.append("</svg>")
    return Result("\n".join(lines) + "\n", E.IDENT, parts, full_pose, scale, part_matrices)


# ------------------------------------------------- IK simple para arrastrar con el raton
def _tip_up(flex_profile, c, segs):
    """Distancia (hacia arriba) de la punta a la base cuando la flexion es c * perfil."""
    _, tip = chain((0.0, 0.0), 0.0, segs, [c * v for v in flex_profile], [0, 0, 0])
    return -tip[1]


def reach_finger(finger, target):
    """Ajusta spread y flex para que la punta de `finger` llegue a `target` (marco local)."""
    g = FINGER_GEOM[finger]
    bx, by = g["base"]
    dx, dy = target[0] - bx, target[1] - by
    dist = math.hypot(dx, dy)
    spread = max(-35.0, min(35.0, math.degrees(math.atan2(dx, -dy)))) if dist > 8 and dy < 0 else None
    u = dist if dy < 0 else -dist          # distancia con signo a lo largo del dedo
    segs = g["segs"]
    lo, hi = 0.0, 1.0
    if u >= _tip_up(CURL_PROFILE, 0.0, segs):
        c = 0.0
    elif u <= _tip_up(CURL_PROFILE, 1.0, segs):
        c = 1.0
    else:
        for _ in range(30):
            mid = (lo + hi) / 2.0
            if _tip_up(CURL_PROFILE, mid, segs) > u:
                lo = mid
            else:
                hi = mid
        c = (lo + hi) / 2.0
    return spread, [round(c * v, 1) for v in CURL_PROFILE]


def reach_side_digit(base, segments, flex, bend, theta, rot, target):
    """Ajusta flexiones para acercar la punta a un objetivo en la proyección lateral."""
    values = [float(value) for value in flex]

    def point(profile):
        depth, along = 0.0, float(base[1])
        phi, alpha = 0.0, float(theta) + float(rot)
        for (length, _), f, b in zip(segments, profile, bend):
            phi += f
            alpha += float(b)
            depth += length * math.sin(math.radians(phi))
            along -= length * math.cos(math.radians(phi)) * math.cos(math.radians(alpha))
        return float(base[0]) * 0.12 + depth, along

    def error(profile):
        x, y = point(profile)
        return (x - target[0]) ** 2 + (y - target[1]) ** 2

    for step in (30.0, 15.0, 7.5, 3.75, 1.875, 0.9):
        for index in range(3):
            candidates = [
                max(-20.0, min(120.0, values[index] + offset * step))
                for offset in range(-4, 5)
            ]
            values[index] = min(candidates, key=lambda value: error(
                values[:index] + [value] + values[index + 1:]
            ))
    return [round(value, 1) for value in values]


def reach_thumb(base, target):
    bx, by = base
    dx, dy = target[0] - bx, target[1] - by
    dist = math.hypot(dx, dy)
    theta = max(-170.0, min(170.0, math.degrees(math.atan2(dx, -dy)))) if dist > 6 else None
    total = sum(s[0] for s in THUMB_SEGS)
    lo, hi = 0.0, 1.0
    if dist >= total:
        c = 0.0
    else:
        for _ in range(30):
            mid = (lo + hi) / 2.0
            if _tip_up(THUMB_PROFILE, mid, THUMB_SEGS) > dist:
                lo = mid
            else:
                hi = mid
        c = (lo + hi) / 2.0
    return theta, [round(c * v, 1) for v in THUMB_PROFILE]


def reach_thumb_planar(base, target, beta_range=(0, 100)):
    """IK plana: el pulgar se curva EN EL PLANO (bend) para tocar `target`; sirve para anillos
    (F, O, Q). Devuelve (theta, bend[3]). Busca por rejilla y afina."""
    tx, ty = target

    def err(theta, beta):
        _, tip = chain(tuple(base), theta, THUMB_SEGS, [0, 0, 0], [0, beta, beta])
        return math.hypot(tip[0] - tx, tip[1] - ty) + 0.01 * abs(beta)

    best = (1e9, 0.0, 0.0)
    for theta in range(-170, 171, 2):
        for beta in range(int(beta_range[0]), int(beta_range[1]) + 1, 2):
            e = err(theta, beta)
            if e < best[0]:
                best = (e, float(theta), float(beta))
    _, theta, beta = best
    step = 1.0
    while step > 0.05:
        improved = False
        for dt, db in ((step, 0), (-step, 0), (0, step), (0, -step)):
            nb = min(max(beta + db, beta_range[0]), beta_range[1])
            if err(theta + dt, nb) < err(theta, beta):
                theta, beta, improved = theta + dt, nb, True
        if not improved:
            step /= 2.0
    return round(theta, 1), [0.0, round(beta, 1), round(beta, 1)]


# ------------------------------------------------------------------ archivos
def save_svg(pose, path):
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(build(pose).svg)


def export_all(poses, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    for name, pose in poses.items():
        save_svg(pose, os.path.join(out_dir, name + ".svg"))
    return len(poses)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Uso: python hand_rig.py poses.json carpeta_salida")
    with open(sys.argv[1], encoding="utf-8") as fh:
        data = json.load(fh)
    print(export_all(data, sys.argv[2]), "SVGs escritos en", sys.argv[2])
