"""hand_editor.py - editor visual de manos para SignBridge (Tkinter, solo libreria estandar).

    python hand_editor.py [poses.json] [seña] [carpeta_svg] [signs_guide.json]

* Arrastra la PUNTA de un dedo (circulo blanco) con el raton: el dedo se dobla y se abre solo.
* Sliders: flexion y giro lateral de cada falange, apertura, capa, rotacion, espejo y posicion.
* Dos vistas: grande (para editar) y "vista real" 200x150, tal como la dibuja la app.
* Guarda poses en poses.json y exporta SVG listos para assets/svgs/ (uno, o todos).
Ctrl+Z deshace - Ctrl+S guarda la pose.
"""
import copy
import json
import math
import os
import sys
import time
import tkinter as tk
import xml.etree.ElementTree as ET
from tkinter import filedialog, messagebox, simpledialog, ttk

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hand_rig as H  # noqa: E402
import svg_engine as E  # noqa: E402

ZOOM = 3.5
CW, CH = int(H.VB_W * ZOOM), int(H.VB_H * ZOOM)
COLORS = {
    "bg_dark": "#0f172a",
    "bg_mid": "#1e293b",
    "bg_light": "#334155",
    "accent": "#3b82f6",
    "accent_hover": "#2563eb",
    "text": "#f8fafc",
    "text_dim": "#94a3b8",
    "input_bg": "#0b1220",
    "input_fg": "#e2e8f0",
    "border": "#334155",
}
BG = COLORS["bg_mid"]
PARTS = ("index", "middle", "ring", "pinky", "thumb")
PART_ES = {"index": "Índice", "middle": "Medio", "ring": "Anular", "pinky": "Meñique", "thumb": "Pulgar"}
LAYERS_F = ("auto", "back", "mid", "front")
LAYERS_T = ("back", "mid", "front")


class HandEditor:
    def __init__(self, root, poses_path, initial_pose=None, export_dir=None, guide_path=None):
        self.root = root
        self.poses_path = poses_path
        self.export_dir = os.path.abspath(export_dir) if export_dir else None
        self.guide_path = os.path.abspath(guide_path) if guide_path else None
        self.poses = {}
        if os.path.exists(poses_path):
            with open(poses_path, encoding="utf-8") as fh:
                self.poses = json.load(fh)
        self.current = None
        self.primary_pose = H.normalize({})
        self.second_pose = None
        self.active_hand = "primary"
        self.sel = "index"
        self.side_tips = {}
        self.dragging = None
        self.undo_stack = []
        self._loading = False
        self.res = None
        self.sliders = {}
        self.slider_labels = {}
        self._build_ui()
        names = list(self.poses)
        if initial_pose:
            if initial_pose not in self.poses:
                self.poses[initial_pose] = H.normalize({"name": initial_pose})
            self.load_pose(initial_pose)
        elif names:
            self.load_pose(names[0])
        else:
            self.refresh()

    @property
    def pose(self):
        if self.active_hand == "second" and self.second_pose is not None:
            return self.second_pose
        return self.primary_pose

    @pose.setter
    def pose(self, value):
        if self.active_hand == "second":
            self.second_pose = value
        else:
            self.primary_pose = value

    def _pose_data(self):
        pose = copy.deepcopy(self.primary_pose)
        if self.second_pose is not None:
            pose["second_hand"] = copy.deepcopy(self.second_pose)
        return pose

    # ----------------------------------------------------------------- interfaz
    def _build_ui(self):
        r = self.root
        r.title("SignBridge - Editor de manos")
        r.configure(bg=COLORS["bg_dark"])
        style = ttk.Style(r)
        style.theme_use("clam")
        style.configure(
            "SignBridge.TCombobox",
            fieldbackground=COLORS["input_bg"],
            background=COLORS["bg_light"],
            foreground=COLORS["input_fg"],
            arrowcolor=COLORS["text"],
            bordercolor=COLORS["border"],
            lightcolor=COLORS["bg_light"],
            darkcolor=COLORS["bg_dark"],
        )
        style.map(
            "SignBridge.TCombobox",
            fieldbackground=[("readonly", COLORS["input_bg"])],
            foreground=[("readonly", COLORS["input_fg"])],
            selectbackground=[("readonly", COLORS["input_bg"])],
            selectforeground=[("readonly", COLORS["input_fg"])],
        )

        left = tk.Frame(r, bg=COLORS["bg_dark"])
        left.grid(row=0, column=0, sticky="n", padx=8, pady=8)
        self.canvas = tk.Canvas(left, width=CW, height=CH, bg=BG, highlightthickness=0)
        self.canvas.pack()
        self.canvas.bind("<Button-1>", self.on_press)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)

        row = tk.Frame(left, bg=COLORS["bg_dark"])
        row.pack(fill="x", pady=(8, 0))
        real_frame = tk.Frame(row, bg=COLORS["bg_dark"])
        real_frame.pack(side="left")
        tk.Label(real_frame, text="Vista real (200x150):", bg=COLORS["bg_dark"],
                 fg=COLORS["text"]).pack(anchor="w")
        self.real = tk.Canvas(real_frame, width=200, height=150, bg=BG, highlightthickness=0)
        self.real.pack(padx=(0, 8))
        side_frame = tk.Frame(row, bg=COLORS["bg_dark"])
        side_frame.pack(side="left")
        tk.Label(side_frame, text="Vista lateral:", bg=COLORS["bg_dark"],
                 fg=COLORS["text"]).pack(anchor="w")
        self.side = tk.Canvas(side_frame, width=170, height=150, bg=BG, highlightthickness=0)
        self.side.pack(padx=(0, 8))
        self.status = tk.Label(row, text="", justify="left", anchor="w",
                               bg=COLORS["bg_dark"], fg=COLORS["text_dim"])
        self.status.pack(side="left", fill="x", expand=True)

        right = tk.Frame(r, bg=COLORS["bg_dark"])
        right.grid(row=0, column=1, sticky="n", padx=8, pady=8)

        tk.Label(right, text="Poses (letras)", bg=COLORS["bg_dark"],
                 fg=COLORS["text"]).pack(anchor="w")
        lf = tk.Frame(right, bg=COLORS["bg_dark"])
        lf.pack(fill="x")
        self.listbox = tk.Listbox(
            lf, height=5, exportselection=False,
            bg=COLORS["input_bg"], fg=COLORS["input_fg"],
            selectbackground=COLORS["accent"], selectforeground=COLORS["text"],
            highlightbackground=COLORS["border"], highlightcolor=COLORS["accent"],
            relief="flat", borderwidth=0,
        )
        self.listbox.pack(side="left", fill="x", expand=True)
        self.listbox.bind("<<ListboxSelect>>", self.on_list_select)
        bf = tk.Frame(lf, bg=COLORS["bg_dark"])
        bf.pack(side="left", padx=4)
        for text, cmd in (("Nueva", self.new_pose), ("Guardar", self.save_pose),
                          ("Duplicar", self.duplicate_pose), ("Eliminar", self.delete_pose)):
            self._button(
                bf, text=text, width=9, command=cmd,
                primary=text == "Guardar",
                danger=text == "Eliminar",
            ).pack(pady=1)
        self._fill_list()

        tk.Label(right, text="Parte activa (o haz clic en su punta)",
                 bg=COLORS["bg_dark"], fg=COLORS["text"]).pack(anchor="w", pady=(8, 0))
        self.part_var = tk.StringVar(value=PART_ES[self.sel])
        self.part_box = ttk.Combobox(right, values=[PART_ES[p] for p in PARTS],
                                     textvariable=self.part_var, state="readonly",
                                     style="SignBridge.TCombobox")
        self.part_box.pack(fill="x")
        self.part_box.bind("<<ComboboxSelected>>", self.on_part_combo)

        self.layer_var = tk.StringVar(value="auto")
        lr = tk.Frame(right, bg=COLORS["bg_dark"])
        lr.pack(fill="x", pady=(4, 0))
        tk.Label(lr, text="Capa:", bg=COLORS["bg_dark"],
                 fg=COLORS["text"]).pack(side="left")
        self.layer_box = ttk.Combobox(lr, values=LAYERS_F, textvariable=self.layer_var,
                                      state="readonly", width=8, style="SignBridge.TCombobox")
        self.layer_box.pack(side="left", padx=4)
        self.layer_box.bind("<<ComboboxSelected>>", self.on_layer)

        self._slider(right, "flex0", "Flexión base", -20, 120)
        self._slider(right, "flex1", "Flexión media", -20, 120)
        self._slider(right, "flex2", "Flexión punta", -20, 120)
        self._slider(right, "bend0", "Giro base (plano)", -100, 100)
        self._slider(right, "bend1", "Giro media (plano)", -100, 100)
        self._slider(right, "bend2", "Giro punta (plano)", -100, 100)
        self._slider(right, "spread", "Apertura", -40, 40)
        self._slider(right, "bx", "Pulgar: base X", -40, -8)
        self._slider(right, "by", "Pulgar: base Y", -15, 30)

        tk.Label(right, text="Mano completa", bg=COLORS["bg_dark"],
                 fg=COLORS["text"]).pack(anchor="w", pady=(6, 0))
        self._slider(right, "rot", "Rotación", -180, 180)
        self._slider(right, "sx", "Mover X", -40, 40)
        self._slider(right, "sy", "Mover Y", -40, 40)
        self.mirror_var = tk.BooleanVar(value=False)
        self._checkbutton(
            right, text="Espejar (mano izquierda)", variable=self.mirror_var,
            command=self.on_mirror,
        ).pack(anchor="w")
        self.orientation_var = tk.StringVar(value="Frontal")
        orientation_row = tk.Frame(right, bg=COLORS["bg_dark"])
        orientation_row.pack(fill="x", pady=(2, 0))
        tk.Label(orientation_row, text="Orientación de la mano:", bg=COLORS["bg_dark"],
                 fg=COLORS["text"]).pack(side="left")
        self.orientation_box = ttk.Combobox(
            orientation_row, values=("Frontal", "Lateral"),
            textvariable=self.orientation_var, state="readonly",
            style="SignBridge.TCombobox",
        )
        self.orientation_box.pack(side="left", padx=4)
        self.orientation_box.bind("<<ComboboxSelected>>", self.on_orientation)

        hand_row = tk.Frame(right, bg=COLORS["bg_dark"])
        hand_row.pack(fill="x", pady=(3, 0))
        self.second_enabled_var = tk.BooleanVar(value=False)
        self._checkbutton(
            hand_row, text="Usar segunda mano", variable=self.second_enabled_var,
            command=self.on_second_hand_toggle,
        ).pack(side="left")
        self.hand_var = tk.StringVar(value="Principal")
        self.hand_box = ttk.Combobox(
            hand_row, values=("Principal", "Segunda"),
            textvariable=self.hand_var, state="readonly",
            style="SignBridge.TCombobox",
        )
        self.hand_box.pack(side="left", fill="x", expand=True, padx=4)
        self.hand_box.bind("<<ComboboxSelected>>", self.on_hand_select)

        qf = tk.Frame(right, bg=COLORS["bg_dark"])
        qf.pack(fill="x", pady=4)
        self._button(qf, text="Puño", command=self.preset_fist).pack(side="left", padx=2)
        self._button(qf, text="Abrir mano", command=self.preset_open).pack(side="left", padx=2)
        self._button(qf, text="Deshacer", command=self.undo).pack(side="left", padx=2)

        tk.Label(right, text="Trazo de movimiento (x,y x,y ...) en el viewBox 170x127.5",
                 bg=COLORS["bg_dark"], fg=COLORS["text"]).pack(anchor="w")
        self.trace_var = tk.StringVar(value="")
        tk.Entry(right, textvariable=self.trace_var, bg=COLORS["input_bg"],
                 fg=COLORS["input_fg"], insertbackground=COLORS["text"],
                 selectbackground=COLORS["accent"], selectforeground=COLORS["text"],
                 relief="flat", highlightthickness=1,
                 highlightbackground=COLORS["border"],
                 highlightcolor=COLORS["accent"]).pack(fill="x")
        tf = tk.Frame(right, bg=COLORS["bg_dark"])
        tf.pack(fill="x")
        self.smooth_var = tk.BooleanVar(value=True)
        self._checkbutton(tf, text="Curva suave", variable=self.smooth_var).pack(side="left")
        self._button(tf, text="Aplicar trazo", command=self.apply_trace,
                     primary=True).pack(side="left", padx=2)
        self._button(tf, text="Quitar", command=self.clear_trace).pack(side="left", padx=2)

        ef = tk.Frame(right, bg=COLORS["bg_dark"])
        ef.pack(fill="x", pady=(8, 0))
        self._button(ef, text="Exportar SVG...", command=self.export_one,
                     primary=True).pack(side="left", padx=2)
        self._button(ef, text="Exportar todas...", command=self.export_all).pack(side="left", padx=2)
        self._button(ef, text="Copiar SVG", command=self.copy_svg).pack(side="left", padx=2)

        r.bind("<Control-z>", lambda e: self.undo())
        r.bind("<Control-s>", lambda e: self.save_pose())

    def _button(self, parent, primary=False, danger=False, **options):
        bg = COLORS["accent"] if primary else COLORS["bg_light"]
        if danger:
            bg = "#f43f5e"
        hover = "#e11d48" if danger else COLORS["accent_hover"] if primary else COLORS["border"]
        return tk.Button(
            parent, bg=bg, fg=COLORS["text"], activebackground=hover,
            activeforeground=COLORS["text"], disabledforeground=COLORS["text_dim"],
            relief="flat", borderwidth=0, cursor="hand2",
            highlightthickness=0, **options,
        )

    @staticmethod
    def _checkbutton(parent, **options):
        return tk.Checkbutton(
            parent, bg=COLORS["bg_dark"], fg=COLORS["text"],
            activebackground=COLORS["bg_dark"], activeforeground=COLORS["text"],
            selectcolor=COLORS["bg_mid"], disabledforeground=COLORS["text_dim"],
            highlightthickness=0, **options,
        )

    def _draw_side_view(self, canvas=None, scale=1.0, center=None):
        canvas = canvas or self.side
        canvas.delete("all")
        center = center or (85.0, 69.0)
        center_x, origin_y = center
        depth_scale, length_scale = 1.25, 0.95
        palm_half_width = H.SIDE_PALM_WIDTH * 0.5 * scale
        palm_left, palm_right = center_x - palm_half_width, center_x + palm_half_width
        palm_top = origin_y - 20 * length_scale * scale
        palm_bottom = origin_y + 42 * length_scale * scale
        canvas.create_rectangle(
            palm_left, palm_top, palm_right, palm_bottom,
            fill=H.FILL, outline=H.EDGE, width=2 * scale,
        )

        def draw_digit(base_y, base_offset, theta, flex, bend, segments):
            phi, alpha = 0.0, theta + float(self.pose["rot"])
            depth, along = 0.0, base_y
            points = [(center_x + (base_offset + depth) * depth_scale * scale,
                       origin_y + along * length_scale * scale)]
            joints = []
            for (length, width), f, b in zip(segments, flex, bend):
                phi += float(f)
                alpha += float(b)
                depth += length * math.sin(math.radians(phi))
                along -= length * math.cos(math.radians(phi)) * math.cos(math.radians(alpha))
                point = (center_x + (base_offset + depth) * depth_scale * scale,
                         origin_y + along * length_scale * scale)
                joints.append((points[-1], point, width))
                points.append(point)

            for start, end, width in joints:
                outline_width = max(4, width * 0.75) * scale
                coords = (*start, *end)
                canvas.create_line(
                    *coords, fill=H.EDGE, width=outline_width,
                    capstyle=tk.ROUND, joinstyle=tk.ROUND,
                )
                canvas.create_line(
                    *coords, fill=H.FILL, width=max(2, outline_width - 2),
                    capstyle=tk.ROUND, joinstyle=tk.ROUND,
                )
            return points[-1]

        tips = {}
        for finger in H.FINGERS:
            geom = H.FINGER_GEOM[finger]
            config = self.pose["fingers"][finger]
            tips[finger] = draw_digit(
                geom["base"][1], geom["base"][0] * 0.12, config["spread"],
                config["flex"], config["bend"], geom["segs"],
            )

        thumb = self.pose["thumb"]
        tips["thumb"] = draw_digit(
            thumb["base"][1], thumb["base"][0] * 0.12, thumb["theta"],
            thumb["flex"], thumb["bend"], H.THUMB_SEGS,
        )
        return tips

    def _slider(self, parent, key, label, lo, hi):
        row = tk.Frame(parent, bg=COLORS["bg_dark"])  # una fila por slider: el panel cabe en pantallas de 768 px
        row.pack(fill="x")
        lab = tk.Label(row, text=label, width=17, anchor="w",
                       bg=COLORS["bg_dark"], fg=COLORS["text"])
        lab.pack(side="left")
        sc = tk.Scale(row, from_=lo, to=hi, orient=tk.HORIZONTAL, resolution=0.5, length=190,
                      bg=COLORS["bg_dark"], fg=COLORS["text"],
                      troughcolor=COLORS["bg_light"], activebackground=COLORS["accent"],
                      highlightthickness=0, borderwidth=0,
                      command=lambda v, k=key: self.on_slider(k, v))
        sc.pack(side="left", fill="x", expand=True)
        sc.bind("<ButtonPress-1>", lambda e: self.snapshot())
        self.sliders[key] = sc
        self.slider_labels[key] = lab

    def _fill_list(self):
        self.listbox.delete(0, tk.END)
        for name in self.poses:
            self.listbox.insert(tk.END, name)

    # -------------------------------------------------------------- acceso a la pose
    def _part(self):
        return self.pose["thumb"] if self.sel == "thumb" else self.pose["fingers"][self.sel]

    def _get(self, key):
        if key == "rot":
            return self.pose["rot"]
        if key in ("sx", "sy"):
            return self.pose["shift"][0 if key == "sx" else 1]
        part = self._part()
        if key.startswith("flex"):
            return part["flex"][int(key[4])]
        if key.startswith("bend"):
            return part["bend"][int(key[4])]
        if key == "spread":
            return part["theta"] if self.sel == "thumb" else part["spread"]
        if key in ("bx", "by"):
            return part["base"][0 if key == "bx" else 1] if self.sel == "thumb" else 0.0
        return 0.0

    def _set(self, key, val):
        val = float(val)
        if key == "rot":
            self.pose["rot"] = val
        elif key in ("sx", "sy"):
            self.pose["shift"][0 if key == "sx" else 1] = val
        else:
            part = self._part()
            if key.startswith("flex"):
                part["flex"][int(key[4])] = val
            elif key.startswith("bend"):
                part["bend"][int(key[4])] = val
            elif key == "spread":
                part["theta" if self.sel == "thumb" else "spread"] = val
            elif key in ("bx", "by") and self.sel == "thumb":
                part["base"][0 if key == "bx" else 1] = val

    def sync_sliders(self):
        self._loading = True
        try:
            thumb = self.sel == "thumb"
            for key, sc in self.sliders.items():
                if key == "spread":
                    self.slider_labels[key].config(text="Ángulo del pulgar" if thumb else "Apertura")
                    sc.config(from_=-180 if thumb else -40, to=180 if thumb else 40)
                if key in ("bx", "by"):
                    sc.config(state=tk.NORMAL if thumb else tk.DISABLED)
                sc.set(self._get(key))
            part = self._part()
            self.layer_box.config(values=LAYERS_T if thumb else LAYERS_F)
            self.layer_var.set(part["layer"])
            self.part_var.set(PART_ES[self.sel])
            self.mirror_var.set(bool(self.pose["mirror"]))
            self.orientation_var.set("Lateral" if self.pose["orientation"] == "side" else "Frontal")
            self.second_enabled_var.set(self.second_pose is not None)
            self.hand_var.set("Segunda" if self.active_hand == "second" else "Principal")
        finally:
            self._loading = False

    # ----------------------------------------------------------------- callbacks
    def on_slider(self, key, value):
        if self._loading:
            return
        self._set(key, value)
        self.refresh()

    def on_layer(self, _ev=None):
        self.snapshot()
        self._part()["layer"] = self.layer_var.get()
        self.refresh()

    def on_mirror(self):
        self.snapshot()
        self.pose["mirror"] = bool(self.mirror_var.get())
        self.refresh()

    def on_orientation(self, _ev=None):
        if self._loading:
            return
        self.snapshot()
        self.pose["orientation"] = "side" if self.orientation_var.get() == "Lateral" else "front"
        self.refresh()

    def on_second_hand_toggle(self):
        enabled = bool(self.second_enabled_var.get())
        if enabled and self.second_pose is None:
            self.second_pose = copy.deepcopy(self.primary_pose)
            self.second_pose["mirror"] = not bool(self.primary_pose["mirror"])
        elif not enabled:
            self.second_pose = None
            self.undo_stack = [entry for entry in self.undo_stack if entry[0] != "second"]
            if self.active_hand == "second":
                self.active_hand = "primary"
                self.hand_var.set("Principal")
                self.sync_sliders()
        self.refresh()

    def on_hand_select(self, _ev=None):
        self.active_hand = "second" if self.hand_var.get() == "Segunda" and self.second_pose is not None else "primary"
        self.sync_sliders()
        self.refresh()

    def on_part_combo(self, _ev=None):
        for k, v in PART_ES.items():
            if v == self.part_var.get():
                self.select(k)
                break

    def select(self, part):
        self.sel = part
        self.sync_sliders()
        self.refresh()

    def on_list_select(self, _ev=None):
        sel = self.listbox.curselection()
        if sel:
            self.load_pose(self.listbox.get(sel[0]))

    def on_press(self, ev):
        if self.res is None:
            return
        best = None
        for k, v in self.res.parts.items():
            tx, ty = self.res.to_part_view(k, v["tip"])
            d = math.hypot(ev.x - tx * ZOOM, ev.y - ty * ZOOM)
            if d < 30 and (best is None or d < best[0]):
                best = (d, k)
        if best:
            side, part = self._split_part_key(best[1])
            active_hand = "second" if side == "second" and self.second_pose is not None else "primary"
            if active_hand != self.active_hand:
                self.active_hand = active_hand
                self.hand_var.set("Segunda" if active_hand == "second" else "Principal")
                self.sync_sliders()
            self.snapshot()
            self.dragging = best[1]
            self.select(part)

    def on_drag(self, ev):
        if not self.dragging or self.res is None:
            return
        target = self.res.to_part_local(self.dragging, (ev.x / ZOOM, ev.y / ZOOM))
        _, k = self._split_part_key(self.dragging)
        if self.pose["orientation"] == "side":
            part = self.pose["thumb"] if k == "thumb" else self.pose["fingers"][k]
            if k == "thumb":
                base, segments, theta = part["base"], H.THUMB_SEGS, part["theta"]
            else:
                geom = H.FINGER_GEOM[k]
                base, segments, theta = geom["base"], geom["segs"], part["spread"]
            part["flex"] = H.reach_side_digit(
                base, segments, part["flex"], part["bend"], theta,
                self.pose["rot"], target,
            )
            self.sync_sliders()
            self.refresh()
            return
        if k == "thumb":
            part = self.pose["thumb"]
            theta, flex = H.reach_thumb(tuple(part["base"]), target)
            if theta is not None:
                part["theta"] = theta
            part["flex"] = flex
        else:
            part = self.pose["fingers"][k]
            spread, flex = H.reach_finger(k, target)
            if spread is not None:
                part["spread"] = spread
            part["flex"] = flex
        self.sync_sliders()
        self.refresh()

    def on_release(self, _ev=None):
        self.dragging = None

    @staticmethod
    def _split_part_key(key):
        if ":" in key:
            return tuple(key.split(":", 1))
        return "primary", key

    # ------------------------------------------------------------------- atajos
    def preset_fist(self):
        self.snapshot()
        for f in H.FINGERS:
            self.pose["fingers"][f]["flex"] = [88.0, 95.0, 60.0]
            self.pose["fingers"][f]["bend"] = [0.0, 0.0, 0.0]
            self.pose["fingers"][f]["spread"] = 0.0
        self.sync_sliders()
        self.refresh()

    def preset_open(self):
        self.snapshot()
        for f in H.FINGERS:
            self.pose["fingers"][f].update({"flex": [0.0] * 3, "bend": [0.0] * 3, "spread": 0.0})
        self.sync_sliders()
        self.refresh()

    def snapshot(self):
        self.undo_stack.append((self.active_hand, copy.deepcopy(self.pose)))
        del self.undo_stack[:-100]

    def undo(self):
        if self.undo_stack:
            self.active_hand, pose = self.undo_stack.pop()
            if self.active_hand == "second" and self.second_pose is None:
                self.active_hand = "primary"
            self.pose = pose
            self.sync_sliders()
            self.refresh()

    # -------------------------------------------------------------------- trazo
    def apply_trace(self):
        pts = []
        for tok in self.trace_var.get().replace(";", " ").split():
            try:
                x, y = tok.split(",")
                pts.append([float(x), float(y)])
            except ValueError:
                messagebox.showerror("Trazo", "Formato inválido: usa  x,y x,y x,y")
                return
        if len(pts) < 2:
            messagebox.showerror("Trazo", "Hacen falta al menos 2 puntos.")
            return
        self.snapshot()
        self.pose["trace"] = {"pts": pts, "smooth": bool(self.smooth_var.get())}
        self.refresh()

    def clear_trace(self):
        self.snapshot()
        self.pose["trace"] = None
        self.trace_var.set("")
        self.refresh()

    # -------------------------------------------------------------------- poses
    def load_pose(self, name):
        self.current = name
        normalized = H.normalize(self.poses.get(name, {}))
        self.second_pose = normalized.pop("second_hand", None)
        self.primary_pose = normalized
        self.active_hand = "primary"
        self.undo_stack.clear()
        tr = self.pose.get("trace")
        self.trace_var.set(" ".join("%g,%g" % tuple(p) for p in tr["pts"]) if tr else "")
        self.smooth_var.set(bool(tr["smooth"]) if tr else True)
        self.sync_sliders()
        self.refresh()
        self.root.title("SignBridge - Editor de manos - %s" % name)

    def new_pose(self):
        name = simpledialog.askstring("Nueva pose", "Nombre (clave del signo, ej. a, hola):")
        if not name:
            return
        self.current = name.strip()
        self.active_hand = "primary"
        self.second_pose = None
        self.primary_pose = H.normalize({})
        self.poses[self.current] = copy.deepcopy(self.pose)
        self._fill_list()
        self.load_pose(self.current)

    def duplicate_pose(self):
        name = simpledialog.askstring("Duplicar", "Nombre de la copia:")
        if not name:
            return
        self.current = name.strip()
        self.poses[self.current] = self._pose_data()
        self._fill_list()
        self.write_poses()

    def save_pose(self):
        if not self.current:
            self.new_pose()
            if not self.current:
                return
        self.poses[self.current] = self._pose_data()
        self.write_poses()
        self._fill_list()
        if self.export_dir:
            svg_path = os.path.join(self.export_dir, self.current + ".svg")
            try:
                os.makedirs(self.export_dir, exist_ok=True)
                H.save_svg(self._pose_data(), svg_path)
                linked = self._link_svgs_to_guide([(self.current, svg_path)])
            except (OSError, ValueError) as exc:
                messagebox.showerror("Guardar SVG", "La pose se guardó, pero no se pudo actualizar el SVG:\n%s" % exc)
                return
            if self.guide_path and not linked:
                messagebox.showwarning(
                    "Guía de señas",
                    "El SVG se guardó, pero '%s' no existe en la guía." % self.current,
                )
            self.status.config(text="Pose guardada y SVG actualizado: %s" % os.path.basename(svg_path))
        else:
            self.status.config(text="Pose '%s' guardada en %s" % (self.current, os.path.basename(self.poses_path)))

    def delete_pose(self):
        if self.current in self.poses and messagebox.askyesno("Eliminar", "¿Eliminar la pose '%s'?" % self.current):
            del self.poses[self.current]
            self.write_poses()
            self._fill_list()
            self.current = None

    def write_poses(self):
        with open(self.poses_path, "w", encoding="utf-8") as fh:
            json.dump(self.poses, fh, ensure_ascii=False, indent=1)

    # ---------------------------------------------------------------- exportar
    def _link_svgs_to_guide(self, exports):
        if not self.guide_path:
            return []
        with open(self.guide_path, encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, dict) or not isinstance(data.get("signos"), dict):
            raise ValueError("El archivo de guía no contiene un objeto 'signos'.")

        signs = data["signos"]
        linked = []
        guide_dir = os.path.dirname(self.guide_path)
        for name, path in exports:
            info = signs.get(name)
            if not isinstance(info, dict):
                continue
            try:
                svg_path = os.path.relpath(os.path.abspath(path), guide_dir)
            except ValueError:
                svg_path = os.path.abspath(path)
            info["svg"] = svg_path.replace(os.sep, "/")
            linked.append(name)

        if linked:
            with open(self.guide_path, "w", encoding="utf-8") as fh:
                json.dump(data, fh, ensure_ascii=False, indent=2)
                fh.write("\n")
        return linked

    def default_svg_dir(self):
        if self.export_dir:
            return self.export_dir
        for cand in (os.path.join(HERE, "..", "assets", "svgs"), os.path.join(HERE, "assets", "svgs")):
            if os.path.isdir(cand):
                return os.path.abspath(cand)
        return HERE

    def export_one(self):
        name = self.current or "mano"
        path = filedialog.asksaveasfilename(initialdir=self.default_svg_dir(), initialfile=name + ".svg",
                                            defaultextension=".svg", filetypes=[("SVG", "*.svg")])
        if path:
            try:
                H.save_svg(self._pose_data(), path)
                linked = self._link_svgs_to_guide([(name, path)])
            except (OSError, ValueError) as exc:
                messagebox.showerror("Exportar SVG", "No se pudo exportar o vincular el SVG:\n%s" % exc)
                return
            if self.guide_path and not linked:
                messagebox.showwarning("Guía de señas",
                                       "El SVG se exportó, pero '%s' no existe en la guía." % name)
            self.status.config(text="Exportado: %s" % path)

    def export_all(self):
        folder = filedialog.askdirectory(initialdir=self.default_svg_dir())
        if folder:
            try:
                n = H.export_all(self.poses, folder)
                linked = self._link_svgs_to_guide(
                    (name, os.path.join(folder, name + ".svg")) for name in self.poses
                )
            except (OSError, ValueError) as exc:
                messagebox.showerror("Exportar SVG", "No se pudieron exportar o vincular los SVGs:\n%s" % exc)
                return
            messagebox.showinfo(
                "Exportar",
                "%d SVGs escritos en:\n%s\n\n%d vinculados a la guía." % (n, folder, len(linked)),
            )

    def copy_svg(self):
        self.root.clipboard_clear()
        self.root.clipboard_append(self.res.svg if self.res else H.build(self._pose_data()).svg)
        self.status.config(text="SVG copiado al portapapeles")

    # ------------------------------------------------------------------- dibujo
    def refresh(self):
        t0 = time.perf_counter()
        res = H.build(self._pose_data())
        self.res = res
        t1 = time.perf_counter()
        root = ET.fromstring(res.svg)
        prims = E.collect_primitives(root, device_scale=ZOOM)
        t2 = time.perf_counter()
        self.canvas.delete("all")
        E.draw_primitives(self.canvas, prims, lambda x: x * ZOOM, lambda y: y * ZOOM, stroke_scale=ZOOM)
        self.side_tips = {}
        for k, v in res.parts.items():
            tx, ty = res.to_part_view(k, v["tip"])
            self.side_tips[k] = (tx * ZOOM, ty * ZOOM)
            side, part = self._split_part_key(k)
            selected = side == self.active_hand and part == self.sel
            rr = 7 if selected else 5
            self.canvas.create_oval(tx * ZOOM - rr, ty * ZOOM - rr, tx * ZOOM + rr, ty * ZOOM + rr,
                                    fill="#facc15" if selected else "#ffffff",
                                    outline="#0f172a", width=2)
        # vista real: misma formula que _render_svg de gui.py
        vx0, vy0, vw, vh = E.view_box(root)
        sc = min(200.0 / vw, 150.0 / vh) * 0.85
        ox = (200.0 - vw * sc) / 2.0 - vx0 * sc
        oy = (150.0 - vh * sc) / 2.0 - vy0 * sc
        self.real.delete("all")
        E.draw_primitives(self.real, prims, lambda x: ox + x * sc, lambda y: oy + y * sc, stroke_scale=1.0)
        self._draw_side_view()
        t3 = time.perf_counter()
        status = "construir %.1f ms | motor %.1f ms | dibujar %.1f ms\n%d primitivas | %d bytes" % (
            (t1 - t0) * 1e3, (t2 - t1) * 1e3, (t3 - t2) * 1e3, len(prims), len(res.svg)
        )
        if self.pose["orientation"] == "side":
            status += "\nOrientación lateral activa: arrastra una punta o ajusta la flexión."
        self.status.config(text=status)


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "poses.json")
    initial_pose = sys.argv[2] if len(sys.argv) > 2 else None
    export_dir = sys.argv[3] if len(sys.argv) > 3 else None
    guide_path = sys.argv[4] if len(sys.argv) > 4 else None
    root = tk.Tk()
    HandEditor(root, path, initial_pose, export_dir, guide_path)
    root.mainloop()


if __name__ == "__main__":
    main()
