"""preview.py - dibuja un SVG con svg_engine sobre un lienzo falso y lo convierte a PNG (Pillow).

Sirve para ver el resultado sin abrir la app: usa exactamente las mismas primitivas que el visor.
"""
import os
import sys
import xml.etree.ElementTree as ET

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import svg_engine as E  # noqa: E402

CANVAS_W, CANVAS_H, BG = 200.0, 150.0, "#1e293b"


class FakeCanvas:
    """Imita las 3 llamadas de tk.Canvas que usa draw_primitives y las guarda."""

    def __init__(self):
        self.calls = []

    def create_line(self, *c, **k):
        self.calls.append(("line", c, k))

    def create_polygon(self, *c, **k):
        self.calls.append(("polygon", c, k))

    def create_oval(self, *c, **k):
        self.calls.append(("oval", c, k))

    def create_rectangle(self, *c, **k):
        self.calls.append(("rect", c, k))

    def delete(self, *a):
        self.calls.clear()


def view_transform(root):
    """Misma formula que _render_svg de gui.py."""
    vx0, vy0, vw, vh = E.view_box(root)
    scale = min(CANVAS_W / vw, CANVAS_H / vh) * 0.85
    ox = (CANVAS_W - vw * scale) / 2.0 - vx0 * scale
    oy = (CANVAS_H - vh * scale) / 2.0 - vy0 * scale
    return scale, ox, oy


def render_fake(svg_text_or_root):
    root = ET.fromstring(svg_text_or_root) if isinstance(svg_text_or_root, str) else svg_text_or_root
    scale, ox, oy = view_transform(root)
    cv = FakeCanvas()
    E.draw_primitives(cv, E.collect_primitives(root), lambda v: ox + v * scale, lambda v: oy + v * scale)
    return cv


def to_png(cv, ss=3, bg=BG):
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (int(CANVAS_W) * ss, int(CANVAS_H) * ss), bg)
    d = ImageDraw.Draw(img)
    for kind, c, k in cv.calls:
        pts = [(c[i] * ss, c[i + 1] * ss) for i in range(0, len(c), 2)]
        w = max(1, round(float(k.get("width", 1)) * ss))
        fill, out = k.get("fill") or None, k.get("outline") or None
        if kind == "polygon":
            if fill:
                d.polygon(pts, fill=fill)
            if out:
                d.line(pts + [pts[0], pts[1]], fill=out, width=w, joint="curve")
                for p in pts:
                    d.ellipse([p[0] - w / 2, p[1] - w / 2, p[0] + w / 2, p[1] + w / 2], fill=out)
        elif kind == "oval":
            d.ellipse([pts[0], pts[1]], fill=fill, outline=out, width=w)
        else:
            d.line(pts, fill=k["fill"], width=w, joint="curve")
            for p in (pts[0], pts[-1]):
                d.ellipse([p[0] - w / 2, p[1] - w / 2, p[0] + w / 2, p[1] + w / 2], fill=k["fill"])
    return img.resize((int(CANVAS_W) * 2, int(CANVAS_H) * 2))


def contact_sheet(items, path, cols=6):
    """items = [(titulo, svg_text), ...] -> hoja de contacto PNG."""
    from PIL import Image, ImageDraw
    w, h = int(CANVAS_W) * 2, int(CANVAS_H) * 2
    rows = (len(items) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * w, rows * (h + 18)), "#0f172a")
    d = ImageDraw.Draw(sheet)
    for i, (title, svg) in enumerate(items):
        x, y = (i % cols) * w, (i // cols) * (h + 18)
        sheet.paste(to_png(render_fake(svg)), (x, y + 18))
        d.text((x + 6, y + 3), title, fill="white")
    sheet.save(path)
    return sheet.size
