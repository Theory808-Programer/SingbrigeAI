# ---------------------------------------------------------------------------
# PARCHE para gui.py  (clase SignsGuideTab)
#
# 1) Copia svg_engine.py junto a gui.py.
# 2) Arriba en gui.py, con los demas imports, agrega:
#        import svg_engine
# 3) Reemplaza TODO el metodo _render_svg (lineas ~2312-2483) por este.
#    Mantiene los mismos mensajes, la misma escala (canvas 200x150, factor 0.85)
#    y el mismo comportamiento ante errores.
# ---------------------------------------------------------------------------

    def _render_svg(self, svg_path, titulo):
        """Dibuja un archivo SVG en self.canvas_svg (motor: svg_engine.py).

        Soporta circle, ellipse, rect (con rx/ry), line, polyline, polygon y path
        (M L H V C S Q T Z, absolutos y relativos), mas <g> y transform.
        Si no existe el archivo o hay un error, muestra un mensaje informativo.
        """
        self.canvas_svg.delete("all")
        self.lbl_svg_title.config(text=titulo)

        if not svg_path:
            self.lbl_svg_note.config(text="Sin SVG disponible para esta seña.")
            return

        path = svg_path
        if not os.path.isabs(path):
            path = os.path.join(BASE_DIR, path)

        if not os.path.exists(path):
            self.lbl_svg_note.config(text=f"Archivo SVG no encontrado:\n{svg_path}")
            return

        try:
            root = ET.parse(path).getroot()
            vx0, vy0, vw, vh = svg_engine.view_box(root)

            canvas_w, canvas_h = 200.0, 150.0
            scale = min(canvas_w / vw, canvas_h / vh) * 0.85
            off_x = (canvas_w - vw * scale) / 2.0 - vx0 * scale
            off_y = (canvas_h - vh * scale) / 2.0 - vy0 * scale

            prims = svg_engine.collect_primitives(root, device_scale=scale)
            svg_engine.draw_primitives(
                self.canvas_svg, prims,
                lambda x: off_x + x * scale,
                lambda y: off_y + y * scale,
                stroke_scale=1.0)   # 1.0 = igual que antes; usa `scale` para escalar el grosor

            self.lbl_svg_note.config(text="Vista previa de la seña (SVG)")
        except Exception as e:
            self.lbl_svg_note.config(text=f"Error al leer SVG:\n{str(e)[:60]}")
