"""benchmark_engine.py - mide el rendimiento de svg_engine.py y lo compara con el visor original.

    python benchmark_engine.py            # rapido, sin ventana (lienzo simulado)
    python benchmark_engine.py --tk       # ademas con tk.Canvas REAL (necesita pantalla)
    python benchmark_engine.py --write    # tambien escribe los SVG de estres en ./estres/

Etapas medidas en cada render (como _render_svg):  parseo XML -> motor (collect_primitives) -> dibujo.
Casos:
  * 1 mano (el uso real de la app: una sena cada vez)
  * mosaicos de 54 / 216 / 864 manos (estres: SVG enorme con miles de curvas C y <g transform>)
  * visor ORIGINAL vs motor NUEVO sobre los mismos 27 SVG (solo M/L, lo unico que el original entiende)
"""
import argparse
import glob
import json
import math
import os
import re
import statistics
import sys
import time
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hand_rig as H  # noqa: E402
import poses_abecedario  # noqa: E402
import preview as P  # noqa: E402
import svg_engine as E  # noqa: E402

BUDGET_MS = 16.7        # 60 fps


# ------------------------------------------------------------ SVG de estres
def mosaic(poses, n_hands, stroke_px=1.0):
    """Mosaico de n manos (todas las letras, alternando mano derecha e izquierda)."""
    cols = math.ceil(math.sqrt(n_hands))
    rows = math.ceil(n_hands / cols)
    s = 0.96 / max(cols, rows)
    names = list(poses)
    out = ['<svg width="170" height="127.5" viewBox="0 0 170 127.5" fill="#dbeafe" stroke="#3b82f6" '
           'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" xmlns="http://www.w3.org/2000/svg">']
    cache = {}
    for i in range(n_hands):
        name = names[i % len(names)]
        mirror = (i // len(names)) % 2 == 1 or i % 2 == 1
        key = (name, mirror)
        if key not in cache:
            cache[key] = "\n".join(H.build(dict(poses[name], mirror=mirror)).svg.splitlines()[1:-1])
        c, r = i % cols, i // cols
        x = c * 170.0 / cols + (170.0 / cols - 170 * s) / 2
        y = r * 127.5 / rows + (127.5 / rows - 127.5 * s) / 2
        out.append('<g transform="translate(%.2f %.2f) scale(%.4f)" stroke-width="%.2f">'
                   % (x, y, s, stroke_px / s))
        out.append(cache[key])
        out.append("</g>")
    out.append("</svg>")
    return "\n".join(out) + "\n"


# ------------------------------------------------ visor ORIGINAL (copia de gui.py)
class _Tk:
    ROUND = "round"       # constante que el original toma de tkinter (tk.ROUND)


tk = _Tk()


def legacy_render(root, canvas):
    """Copia fiel de _render_svg original (solo M, L, Q, Z; los paths nunca se rellenan)."""
    viewbox = root.get("viewBox")
    svg_w, svg_h = root.get("width"), root.get("height")
    vx0 = vy0 = vw = vh = 0.0
    if viewbox:
        parts = [float(p) for p in re.split(r"[\s,]+", viewbox.strip()) if p]
        if len(parts) == 4:
            vx0, vy0, vw, vh = parts
    if vw <= 0 or vh <= 0:
        vw = float(svg_w) if svg_w else 200.0
        vh = float(svg_h) if svg_h else 200.0
    scale = min(200.0 / vw, 150.0 / vh) * 0.85
    off_x = (200.0 - vw * scale) / 2.0 - vx0 * scale
    off_y = (150.0 - vh * scale) / 2.0 - vy0 * scale

    def sx(x):
        return off_x + x * scale

    def sy(y):
        return off_y + y * scale

    default_fill = root.get("fill", "#3b82f6")
    default_stroke = root.get("stroke", "#3b82f6")
    default_stroke_w = float(root.get("stroke-width", "2"))

    def get_attr(elem, name, default):
        v = elem.get(name)
        return v if v is not None else default

    def parse_points(d_str):
        pts = []
        tokens = re.findall(r"([MLQZ])\s*([^MLQZ]*)", d_str, flags=re.IGNORECASE)
        for cmd, args in tokens:
            nums = [float(n) for n in re.findall(r"-?\d+(?:\.\d+)?", args)]
            if cmd.upper() == "M" and len(nums) >= 2:
                pts.append(("M", nums[0], nums[1]))
            elif cmd.upper() == "L" and len(nums) >= 2:
                pts.append(("L", nums[0], nums[1]))
            elif cmd.upper() == "Q" and len(nums) >= 4:
                x0, y0 = pts[-1][1], pts[-1][2] if pts else (0, 0)
                x1, y1, x2, y2 = nums[0], nums[1], nums[2], nums[3]
                for t in [i / 12.0 for i in range(1, 13)]:
                    x = (1 - t) ** 2 * x0 + 2 * (1 - t) * t * x1 + t ** 2 * x2
                    y = (1 - t) ** 2 * y0 + 2 * (1 - t) * t * y1 + t ** 2 * y2
                    pts.append(("L", x, y))
            elif cmd.upper() == "Z":
                pts.append(("Z", None, None))
        return pts

    for elem in root.iter():
        tag = elem.tag
        for name in ("circle", "line", "rect", "ellipse", "path"):
            if tag.endswith("}" + name):
                tag = name
                break
        else:
            continue
        fill = get_attr(elem, "fill", default_fill)
        stroke = get_attr(elem, "stroke", default_stroke)
        stroke_w = float(get_attr(elem, "stroke-width", str(default_stroke_w)))
        if tag == "circle":
            cx, cy, r = (float(get_attr(elem, k, "0")) for k in ("cx", "cy", "r"))
            canvas.create_oval(sx(cx - r), sy(cy - r), sx(cx + r), sy(cy + r), fill=fill, outline=stroke, width=stroke_w)
        elif tag == "line":
            x1, y1, x2, y2 = (float(get_attr(elem, k, "0")) for k in ("x1", "y1", "x2", "y2"))
            canvas.create_line(sx(x1), sy(y1), sx(x2), sy(y2), fill=stroke, width=stroke_w)
        elif tag == "rect":
            x, y, w, h = (float(get_attr(elem, k, "0")) for k in ("x", "y", "width", "height"))
            canvas.create_rectangle(sx(x), sy(y), sx(x + w), sy(y + h), fill=fill, outline=stroke, width=stroke_w)
        elif tag == "ellipse":
            cx, cy, rx, ry = (float(get_attr(elem, k, "10" if k in ("rx", "ry") else "0")) for k in ("cx", "cy", "rx", "ry"))
            canvas.create_oval(sx(cx - rx), sy(cy - ry), sx(cx + rx), sy(cy + ry), fill=fill, outline=stroke, width=stroke_w)
        elif tag == "path":
            pts = parse_points(get_attr(elem, "d", ""))
            if not pts:
                continue
            coords = []
            for p in pts:
                if p[0] == "M":
                    if coords:
                        canvas.create_line(*coords, fill=stroke, width=stroke_w, capstyle=tk.ROUND, joinstyle=tk.ROUND)
                        coords = []
                    coords.extend([sx(p[1]), sy(p[2])])
                elif p[0] == "L":
                    coords.extend([sx(p[1]), sy(p[2])])
                elif p[0] == "Z":
                    if len(coords) >= 4:
                        canvas.create_line(*coords, fill=stroke, width=stroke_w, capstyle=tk.ROUND, joinstyle=tk.ROUND)
                    coords = []
            if len(coords) >= 4:
                canvas.create_line(*coords, fill=stroke, width=stroke_w, capstyle=tk.ROUND, joinstyle=tk.ROUND)


def new_render(root, canvas):
    scale, ox, oy = P.view_transform(root)
    E.draw_primitives(canvas, E.collect_primitives(root, device_scale=scale), lambda v: ox + v * scale, lambda v: oy + v * scale)


# ------------------------------------------------------------------- medicion
def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]


def timeit(fn, repeats, warmup=2):
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(repeats):
        t = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t) * 1e3)
    return ts


def stages(svg, canvas_factory, repeats, tk_root=None, adaptive=True, cold=True):
    """Tiempos (ms) por etapa de un render completo.
    adaptive=False = motor v1 (16 segmentos fijos). cold=True vacia las caches antes de cada render
    (primera vez que se ve una sena); cold=False deja las caches (volver a una sena ya vista)."""
    parse, collect, draw = [], [], []
    for i in range(repeats + 2):
        cv = canvas_factory()
        if cold:
            E._flatten_cached.cache_clear()
            E.parse_transform.cache_clear()
        t0 = time.perf_counter()
        root = ET.fromstring(svg)
        t1 = time.perf_counter()
        scale, ox, oy = P.view_transform(root)
        prims = E.collect_primitives(root, device_scale=scale if adaptive else None)
        t2 = time.perf_counter()
        E.draw_primitives(cv, prims, lambda v: ox + v * scale, lambda v: oy + v * scale)
        if tk_root is not None:
            tk_root.update()                      # fuerza el pintado real
        t3 = time.perf_counter()
        if i >= 2:
            parse.append((t1 - t0) * 1e3)
            collect.append((t2 - t1) * 1e3)
            draw.append((t3 - t2) * 1e3)
        if hasattr(cv, "destroy"):
            cv.destroy()
    total = [a + b + c for a, b, c in zip(parse, collect, draw)]
    root = ET.fromstring(svg)
    prims = E.collect_primitives(root, device_scale=P.view_transform(root)[0] if adaptive else None)
    npts = sum(len(p["pts"]) for p in prims)
    return {"bytes": len(svg), "prims": len(prims), "points": npts,
            "parse": statistics.median(parse), "collect": statistics.median(collect),
            "draw": statistics.median(draw), "total": statistics.median(total),
            "p95": pct(total, 0.95)}


def try_tk():
    try:
        import tkinter as tk
        root = tk.Tk()
        root.withdraw()
        root.geometry("+0+0")
        root.deiconify()
        root.update()
        return tk, root
    except Exception as e:                        # sin tkinter o sin pantalla
        print("  (Tk real no disponible: %s)" % str(e).splitlines()[0][:70])
        return None, None


def fmt_row(label, r, budget=True):
    flag = ""
    if budget:
        flag = "  OK" if r["total"] <= BUDGET_MS else "  > 16.7 ms"
    return ("%-26s %9d %8d %9.2f %9.2f %9.2f %9.2f %8.2f%s"
            % (label, r["bytes"], r["prims"], r["parse"], r["collect"], r["draw"], r["total"], r["p95"], flag))


HEADER = "%-26s %9s %8s %9s %9s %9s %9s %8s" % ("caso", "bytes", "prims", "parseo", "motor", "dibujo", "TOTAL", "p95")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tk", action="store_true", help="medir tambien con tk.Canvas real")
    ap.add_argument("--write", action="store_true", help="escribir los SVG de estres en ./estres/")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    k = 0.4 if a.quick else 1.0

    poses = poses_abecedario.make()
    cases = [("1 mano (uso real: k)", H.build(poses["k"]).svg, int(150 * k) or 5),
             ("1 mano con trazo (j)", H.build(poses["j"]).svg, int(150 * k) or 5)]
    for n_hands, rep in ((54, 30), (216, 10), (864, 4)):
        cases.append(("mosaico %d manos" % n_hands, mosaic(poses, n_hands), max(3, int(rep * k))))

    if a.write:
        os.makedirs(os.path.join(HERE, "estres"), exist_ok=True)
        for n_hands in (54, 216, 864):
            with open(os.path.join(HERE, "estres", "mosaico_%d.svg" % n_hands), "w", encoding="utf-8") as fh:
                fh.write(mosaic(poses, n_hands))
        print("SVG de estres escritos en ./estres/\n")

    results = {"fake": {}, "fake_v1": {}, "tk": {}, "compare": {}}
    print("=" * 108)
    print("MOTOR NUEVO - lienzo simulado (mide parseo + motor + llamadas de dibujo, sin pintar)")
    print("ms (mediana) | prims = primitivas | p95 = percentil 95 del total | meta: 16.7 ms (60 fps)")
    print("v1 = 16 segmentos fijos | v1.1 frio = adaptativo, primer render | v1.1 cache = adaptativo, render repetido")
    print("=" * 108)
    print(HEADER + "   puntos")
    for label, svg, rep in cases:
        r1 = stages(svg, P.FakeCanvas, rep, adaptive=False, cold=True)
        r2 = stages(svg, P.FakeCanvas, rep, adaptive=True, cold=True)
        r3 = stages(svg, P.FakeCanvas, rep, adaptive=True, cold=False)
        results["fake_v1"][label], results["fake"][label], results.setdefault("fake_warm", {})[label] = r1, r2, r3
        print(fmt_row(label + " [v1]", r1, False) + "   %d" % r1["points"])
        print(fmt_row(label + " [v1.1 frio]", r2) + "   %d   (%.1fx vs v1)" % (r2["points"], r1["total"] / r2["total"]))
        print(fmt_row(label + " [v1.1 cache]", r3) + "   %d   (%.1fx vs v1)" % (r3["points"], r1["total"] / r3["total"]))

    tk, tk_root = (try_tk() if a.tk else (None, None))
    if tk:
        print("\n" + "=" * 100)
        print("MOTOR NUEVO - tk.Canvas REAL (incluye crear items y pintar con update())")
        print("=" * 100)
        print(HEADER)
        for label, svg, rep in cases:
            cvs = []

            def factory():
                c = tk.Canvas(tk_root, width=200, height=150, bg="#1e293b", highlightthickness=0)
                c.pack()
                return c
            r = stages(svg, factory, max(3, rep // 5), tk_root)
            results["tk"][label] = r
            print(fmt_row(label, r))

    # ---- original vs nuevo sobre los mismos 27 SVG (solo M/L)
    print("\n" + "=" * 100)
    print("VISOR ORIGINAL vs MOTOR NUEVO - los mismos 27 SVG (estilo de trazos, solo M/L)")
    print("=" * 100)
    files = sorted(glob.glob(os.path.join(HERE, "legacy_svgs", "*.svg")))
    texts = [open(f, encoding="utf-8").read() for f in files]

    def run_all(renderer, factory):
        def go():
            for t in texts:
                renderer(ET.fromstring(t), factory())
        return go

    rep = max(3, int(20 * k))
    old = timeit(run_all(legacy_render, P.FakeCanvas), rep)
    new = timeit(run_all(new_render, P.FakeCanvas), rep)
    n_old = sum(len(P.FakeCanvas().calls) for _ in [0])
    co, cn = P.FakeCanvas(), P.FakeCanvas()
    for t in texts:
        legacy_render(ET.fromstring(t), co)
        new_render(ET.fromstring(t), cn)
    mo, mn = statistics.median(old) / len(texts), statistics.median(new) / len(texts)
    print("  original : %6.3f ms por SVG   (%d llamadas de dibujo en total)" % (mo, len(co.calls)))
    print("  nuevo    : %6.3f ms por SVG   (%d llamadas de dibujo en total)" % (mn, len(cn.calls)))
    print("  el nuevo cuesta %.2fx el original en estos archivos simples" % (mn / mo))
    results["compare"] = {"old_ms": mo, "new_ms": mn, "ratio": mn / mo,
                          "old_calls": len(co.calls), "new_calls": len(cn.calls)}

    # ---- escalado: el coste debe crecer ~linealmente con las primitivas
    print("\n" + "=" * 100)
    print("ESCALADO (motor v1.1, sin Tk)")
    print("=" * 100)
    for label, r in results["fake"].items():
        if "mosaico" in label:
            print("  %-20s %7d prims  ->  %.1f us por primitiva (parseo+motor, en frio)"
                  % (label, r["prims"], (r["parse"] + r["collect"]) / r["prims"] * 1e3))
    out = os.path.join(HERE, "benchmark_resultados.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=1)
    print("\nResultados guardados en", out)
    if tk_root is not None:
        tk_root.destroy()


if __name__ == "__main__":
    main()
