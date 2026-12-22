"""Motor SVG ligero para SignBridge (solo libreria estandar, sin depender de Tkinter).

Convierte un arbol XML de SVG en una lista de "primitivas" ya transformadas
(poligonos, polilineas y ovalos) y las dibuja en un tk.Canvas.

Soporta:
  elementos : svg, g, a, path, circle, ellipse, rect (con rx/ry), line, polyline, polygon
  path      : M m L l H h V v C c S s Q q T t Z z   (A/a se aproxima con una recta al destino)
  atributos : fill, stroke, stroke-width, stroke-linecap, stroke-linejoin, style="..."
  transform : translate, scale, rotate(a [cx cy]), matrix, skewX, skewY (se acumulan en <g>)
Regla de relleno: se rellenan los subpaths cerrados (con Z) y los <polygon>/<rect>/<circle>/...
  Los subpaths abiertos solo se trazan (igual que hacia el visor anterior).
"""
import functools
import math
import re

NUM_RE = r"[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?"
_NUM = re.compile(NUM_RE)
_CMDS = frozenset("MmLlHhVvCcSsQqTtAaZz")
_TOKENS = re.compile(r"[MmLlHhVvCcSsQqTtAaZz]|" + NUM_RE)
_ARITY = {"M": 2, "L": 2, "H": 1, "V": 1, "C": 6, "S": 4, "Q": 4, "T": 2, "A": 7}
_INHERIT = ("fill", "stroke", "stroke-width", "stroke-linecap", "stroke-linejoin")
_SKIP = {"defs", "title", "desc", "metadata", "style", "clipPath", "mask",
         "symbol", "text", "marker", "pattern", "linearGradient", "radialGradient"}
CURVE_STEPS = 16     # segmentos por curva cuando NO se conoce la escala (compatibilidad)
MIN_STEPS, MAX_STEPS = 4, 32   # limites del teselado adaptativo
FLAT_K = 0.8         # segmentos ~ FLAT_K * sqrt(largo en px); error < 0.3 px
OVAL_STEPS = 64      # puntos al convertir un elipse girado en poligono
IDENT = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)


# ------------------------------------------------------------------ matrices
def mul(m, n):
    """Composicion m * n (primero se aplica n, despues m)."""
    a, b, c, d, e, f = m
    A, B, C, D, E, F = n
    return (a * A + c * B, b * A + d * B,
            a * C + c * D, b * C + d * D,
            a * E + c * F + e, b * E + d * F + f)


def apply(m, p):
    a, b, c, d, e, f = m
    return (a * p[0] + c * p[1] + e, b * p[0] + d * p[1] + f)


@functools.lru_cache(maxsize=4096)
def parse_transform(s):
    m = IDENT
    for name, args in re.findall(r"(\w+)\s*\(([^)]*)\)", s or ""):
        v = [float(x) for x in _NUM.findall(args)]
        t = None
        if name == "translate" and v:
            t = (1, 0, 0, 1, v[0], v[1] if len(v) > 1 else 0.0)
        elif name == "scale" and v:
            t = (v[0], 0, 0, v[1] if len(v) > 1 else v[0], 0, 0)
        elif name == "rotate" and v:
            r = math.radians(v[0])
            t = (math.cos(r), math.sin(r), -math.sin(r), math.cos(r), 0, 0)
            if len(v) >= 3:
                t = mul(mul((1, 0, 0, 1, v[1], v[2]), t), (1, 0, 0, 1, -v[1], -v[2]))
        elif name == "matrix" and len(v) == 6:
            t = tuple(v)
        elif name == "skewX" and v:
            t = (1, 0, math.tan(math.radians(v[0])), 1, 0, 0)
        elif name == "skewY" and v:
            t = (1, math.tan(math.radians(v[0])), 0, 1, 0, 0)
        if t is not None:
            m = mul(m, t)
    return m


# --------------------------------------------------------------------- paths
def _cubic(p0, p1, p2, p3, n=CURVE_STEPS):
    out = []
    for k in range(1, n + 1):
        t = k / n
        u = 1 - t
        out.append((u ** 3 * p0[0] + 3 * u * u * t * p1[0] + 3 * u * t * t * p2[0] + t ** 3 * p3[0],
                    u ** 3 * p0[1] + 3 * u * u * t * p1[1] + 3 * u * t * t * p2[1] + t ** 3 * p3[1]))
    return out


def _quad(p0, p1, p2, n=CURVE_STEPS):
    out = []
    for k in range(1, n + 1):
        t = k / n
        u = 1 - t
        out.append((u * u * p0[0] + 2 * u * t * p1[0] + t * t * p2[0],
                    u * u * p0[1] + 2 * u * t * p1[1] + t * t * p2[1]))
    return out


def _n_steps(ctrl, px):
    """Segmentos para una curva segun su tamano en pantalla (px = pixeles por unidad)."""
    if px is None:
        return CURVE_STEPS
    length = 0.0
    for i in range(len(ctrl) - 1):
        length += math.hypot(ctrl[i + 1][0] - ctrl[i][0], ctrl[i + 1][1] - ctrl[i][1])
    return max(MIN_STEPS, min(MAX_STEPS, int(math.ceil(FLAT_K * math.sqrt(length * px)))))


def _flatten(d, px_scale=None):
    toks = _TOKENS.findall(d or "")
    subs = []
    cur = None
    pos = start = (0.0, 0.0)
    cmd = prev = ctrl = None
    i, n = 0, len(toks)

    def begin(p):
        nonlocal cur
        cur = [p]
        subs.append([cur, False])

    while i < n:
        t = toks[i]
        if t in _CMDS:
            cmd = t
            i += 1
            if cmd in "Zz":
                if cur is not None:
                    subs[-1][1] = True
                pos, cur, prev, ctrl = start, None, "Z", None
                continue
        elif cmd is None or cmd in "Zz":
            i += 1                      # numero suelto sin comando
            continue
        up = cmd.upper()
        k = _ARITY[up]
        raw = toks[i:i + k]
        if len(raw) < k:
            break                       # path mal formado: se conserva lo ya leido
        try:
            a = [float(r) for r in raw]
        except ValueError:              # una letra donde se esperaba un numero
            break
        i += k
        rel = cmd.islower()
        ox, oy = pos if rel else (0.0, 0.0)
        if up == "M":
            pos = start = (a[0] + ox, a[1] + oy)
            begin(pos)
            cmd = "l" if rel else "L"   # pares siguientes = lineto implicito
            prev, ctrl = "M", None
            continue
        if cur is None:
            begin(pos)
        if up == "L":
            pos = (a[0] + ox, a[1] + oy)
            cur.append(pos)
            ctrl = None
        elif up == "H":
            pos = (a[0] + ox, pos[1])
            cur.append(pos)
            ctrl = None
        elif up == "V":
            pos = (pos[0], a[0] + oy)
            cur.append(pos)
            ctrl = None
        elif up == "C":
            p1, p2, p3 = (a[0] + ox, a[1] + oy), (a[2] + ox, a[3] + oy), (a[4] + ox, a[5] + oy)
            cur.extend(_cubic(pos, p1, p2, p3, _n_steps((pos, p1, p2, p3), px_scale)))
            pos, ctrl = p3, p2
        elif up == "S":
            p1 = (2 * pos[0] - ctrl[0], 2 * pos[1] - ctrl[1]) if prev in ("C", "S") and ctrl else pos
            p2, p3 = (a[0] + ox, a[1] + oy), (a[2] + ox, a[3] + oy)
            cur.extend(_cubic(pos, p1, p2, p3, _n_steps((pos, p1, p2, p3), px_scale)))
            pos, ctrl = p3, p2
        elif up == "Q":
            p1, p2 = (a[0] + ox, a[1] + oy), (a[2] + ox, a[3] + oy)
            cur.extend(_quad(pos, p1, p2, _n_steps((pos, p1, p2), px_scale)))
            pos, ctrl = p2, p1
        elif up == "T":
            p1 = (2 * pos[0] - ctrl[0], 2 * pos[1] - ctrl[1]) if prev in ("Q", "T") and ctrl else pos
            p2 = (a[0] + ox, a[1] + oy)
            cur.extend(_quad(pos, p1, p2, _n_steps((pos, p1, p2), px_scale)))
            pos, ctrl = p2, p1
        elif up == "A":                  # arco: aproximacion con recta al destino
            pos = (a[5] + ox, a[6] + oy)
            cur.append(pos)
            ctrl = None
        prev = up
    return [(pts, closed) for pts, closed in subs]


@functools.lru_cache(maxsize=4096)
def _flatten_cached(d, px_key):
    """Version con memoria: los mismos dedos/curvas se repiten mucho dentro de una mano y entre
    renders (al arrastrar un dedo en el editor solo cambian los paths de ese dedo)."""
    return tuple((tuple(pts), closed) for pts, closed in _flatten(d, px_key))


def flatten_path(d, px_scale=None):
    """Devuelve [(puntos, cerrado), ...] con las curvas ya convertidas en segmentos.

    px_scale = pixeles de pantalla por unidad del path (None = 16 segmentos fijos por curva).
    """
    key = None if px_scale is None else round(px_scale, 3)
    return [(list(p), c) for p, c in _flatten_cached(d or "", key)]


# ------------------------------------------------------------------- estilos
def _num(v, default=0.0):
    m = _NUM.search(v or "")
    return float(m.group()) if m else default


def _f(el, name, default=0.0):
    return _num(el.get(name), default)


def _color(v):
    return None if v is None or v.strip().lower() in ("", "none", "transparent") else v.strip()


def _parse_style(s):
    out = {}
    for part in (s or "").split(";"):
        if ":" in part:
            k, v = part.split(":", 1)
            out[k.strip()] = v.strip()
    return out


def _points(attr):
    v = [float(x) for x in _NUM.findall(attr or "")]
    return list(zip(v[0::2], v[1::2]))


def view_box(root):
    """(x0, y0, w, h) del SVG: viewBox, o width/height, o 200 x 200 por defecto."""
    vb = root.get("viewBox")
    if vb:
        parts = [float(x) for x in _NUM.findall(vb)]
        if len(parts) == 4 and parts[2] > 0 and parts[3] > 0:
            return tuple(parts)
    w = _num(root.get("width"), 200.0)
    h = _num(root.get("height"), 200.0)
    return (0.0, 0.0, w if w > 0 else 200.0, h if h > 0 else 200.0)


# ------------------------------------------------------------------ primitivas
def _rounded_rect(x, y, w, h, rx, ry, steps=8):
    pts = []
    for cx, cy, a0 in ((x + w - rx, y + ry, -90), (x + w - rx, y + h - ry, 0),
                       (x + rx, y + h - ry, 90), (x + rx, y + ry, 180)):
        for k in range(steps + 1):
            a = math.radians(a0 + 90 * k / steps)
            pts.append((cx + rx * math.cos(a), cy + ry * math.sin(a)))
    return pts


def collect_primitives(root, device_scale=None):
    """Recorre el SVG y devuelve primitivas en coordenadas del viewBox (ya transformadas).

    device_scale = pixeles por unidad del viewBox en pantalla; con el, las curvas usan solo los
    segmentos necesarios (teselado adaptativo). None = 16 segmentos fijos (comportamiento anterior).

    Cada primitiva: {"kind": "poly"|"line"|"oval", "pts": [(x, y), ...],
                     "fill": color|None, "stroke": color|None, "width": float,
                     "cap": "butt"|"round"|"projecting", "join": "round"|"miter"|"bevel"}
    """
    base = {"fill": root.get("fill", "#3b82f6"), "stroke": root.get("stroke", "#3b82f6"),
            "stroke-width": root.get("stroke-width", "2")}
    prims = []

    def walk(el, style, m):
        tag = el.tag.split("}")[-1]
        if tag in _SKIP:
            return
        st = style                      # los estilos nunca se modifican: se comparten si nada cambia
        attrs = el.attrib
        if attrs:
            if "style" in attrs or any(k in attrs for k in _INHERIT):
                st = dict(style)
                for k in _INHERIT:
                    v = attrs.get(k)
                    if v is not None:
                        st[k] = v
                for k, v in _parse_style(attrs.get("style")).items():
                    if k in _INHERIT:
                        st[k] = v
            tr = attrs.get("transform")
            if tr:
                m = mul(m, parse_transform(tr))
        if tag in ("svg", "g", "a"):
            for child in el:
                walk(child, st, m)
            return

        fill, stroke = _color(st["fill"]), _color(st["stroke"])
        width = _num(st["stroke-width"], 2.0) * math.sqrt(abs(m[0] * m[3] - m[1] * m[2]))
        cap = st.get("stroke-linecap") or ("butt" if tag == "line" else "round")
        cap = "projecting" if cap == "square" else cap
        join = st.get("stroke-linejoin") or "round"

        ma, mb, mc, md, me, mf = m

        def add(kind, pts, fill_=fill):
            tp = [(ma * x + mc * y + me, mb * x + md * y + mf) for x, y in pts]
            prims.append({"kind": kind, "pts": tp, "fill": fill_,
                          "stroke": stroke, "width": width, "cap": cap, "join": join})

        if tag in ("circle", "ellipse"):
            cx, cy = _f(el, "cx"), _f(el, "cy")
            rx = _f(el, "r", 10.0) if tag == "circle" else _f(el, "rx", 10.0)
            ry = rx if tag == "circle" else _f(el, "ry", 10.0)
            if abs(m[1]) < 1e-9 and abs(m[2]) < 1e-9:       # solo escala/traslacion
                (x0, y0), (x1, y1) = apply(m, (cx - rx, cy - ry)), apply(m, (cx + rx, cy + ry))
                prims.append({"kind": "oval",
                              "pts": [(min(x0, x1), min(y0, y1)), (max(x0, x1), max(y0, y1))],
                              "fill": fill, "stroke": stroke, "width": width, "cap": cap, "join": join})
            else:                                           # girado: se convierte en poligono
                add("poly", [(cx + rx * math.cos(2 * math.pi * k / OVAL_STEPS),
                              cy + ry * math.sin(2 * math.pi * k / OVAL_STEPS))
                             for k in range(OVAL_STEPS)])
        elif tag == "rect":
            x, y, w, h = _f(el, "x"), _f(el, "y"), _f(el, "width"), _f(el, "height")
            rx, ry = _f(el, "rx"), _f(el, "ry")
            rx, ry = (rx or ry), (ry or rx)
            rx, ry = min(rx, w / 2), min(ry, h / 2)
            add("poly", _rounded_rect(x, y, w, h, rx, ry) if rx > 0 and ry > 0
                else [(x, y), (x + w, y), (x + w, y + h), (x, y + h)])
        elif tag == "line":
            add("line", [(_f(el, "x1"), _f(el, "y1")), (_f(el, "x2"), _f(el, "y2"))], None)
        elif tag == "polyline":
            pts = _points(el.get("points"))
            if len(pts) >= 2:
                add("line", pts, None)
        elif tag == "polygon":
            pts = _points(el.get("points"))
            if len(pts) >= 3:
                add("poly", pts)
        elif tag == "path":
            px = None if device_scale is None else device_scale * math.sqrt(abs(m[0] * m[3] - m[1] * m[2]))
            for pts, closed in _flatten_cached(el.get("d") or "", None if px is None else round(px, 3)):
                if len(pts) < 2:
                    continue
                if closed and len(pts) >= 3:
                    add("poly", pts)
                else:
                    add("line", pts, None)

    walk(root, base, IDENT)
    return prims


# ------------------------------------------------------------------- dibujo Tk
def draw_primitives(canvas, prims, sx, sy, stroke_scale=1.0):
    """Dibuja las primitivas en un tk.Canvas. sx/sy convierten coordenadas SVG a canvas.

    stroke_scale = 1.0 mantiene el comportamiento actual (el grosor NO se escala con el viewBox).
    Pasa la escala del viewBox si quieres que el grosor escale como en un navegador.
    """
    for p in prims:
        pts = [(sx(x), sy(y)) for x, y in p["pts"]]
        flat = [c for xy in pts for c in xy]
        w = max(p["width"] * stroke_scale, 0.0)
        fill, stroke = p["fill"] or "", p["stroke"] or ""
        if p["kind"] == "oval":
            canvas.create_oval(*flat, fill=fill, outline=stroke, width=w)
        elif p["kind"] == "poly" and len(pts) >= 3:
            canvas.create_polygon(*flat, fill=fill, outline=stroke, width=w, joinstyle=p["join"])
        elif p["kind"] == "line" and len(pts) >= 2 and stroke:
            canvas.create_line(*flat, fill=stroke, width=w, capstyle=p["cap"], joinstyle=p["join"])
