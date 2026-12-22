"""
SignBridge AI - Interfaz Gráfica
GUI con Tkinter para el sistema de reconocimiento de señas.
"""

import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import cv2
import numpy as np
import os
import json
import pickle
import queue
import threading
import time
import subprocess
import sys
import xml.etree.ElementTree as ET
import svg_engine
from collections import deque
from PIL import Image, ImageTk
import shutil
import re
import html as _html

from hand_detector import HandDetector
import camera_utils
from signs_catalog import (
    GROUP_LETTERS, GROUP_WORDS, GROUP_NUMBERS, GROUP_NONE, group_of, group_label, set_category,
    split_groups, split_all_groups, auto_group,
)
from preprocessing import (
    construir_frame_desde_raw, secuencia_a_vector, FRAME_FEATURES,
    SEQUENCE_FEATURES, SEQUENCE_LEN, NORMALIZATION_ID,
)
from data_utils import write_sample_meta, sample_group, group_cv

# ─── Texto a Voz (opcional) ───────────────────────────────────────
try:
    from tts_manager import get_tts_manager
    _tts = get_tts_manager()
except Exception as _tts_err:  # pyttsx3 ausente o sin motor de voz
    _tts = None
    print(f"TTS no disponible: {_tts_err}")

# ─── Configuración ────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "Datos_Señas")
MODEL_DIR = os.path.join(BASE_DIR, "modelo")
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
FRAMES_BUFFER = 30
CONFIDENCE_THRESHOLD = 0.55
SENTENCE_STABLE_FRAMES = 4
SENTENCE_COOLDOWN_SECONDS = 3.0
UNBLOCK_STABLE_FRAMES = 3   # frames estables de OTRA seña necesarios para liberar la letra borrada
# Frames seguidos sin mano antes de reiniciar la deteccion.
# Un margen pequeño evita que un fallo puntual de deteccion borre el buffer.
NO_HAND_RESET_FRAMES = 5

ESPACIO = "␣"   # separador entre palabras formadas con letras


def agrupar_palabras(sentence, es_letra):
    palabras, actual = [], []
    for item in sentence:
        if item == ESPACIO:
            if actual:
                palabras.append("".join(actual))
                actual = []
        elif es_letra(item):
            actual.append(item)
        else:                                   # palabra común: corta el grupo de letras
            if actual:
                palabras.append("".join(actual))
                actual = []
            palabras.append(item)
    if actual:
        palabras.append("".join(actual))
    return palabras


def formar_texto(sentence, es_letra, para_voz=False):
    texto = " ".join(agrupar_palabras(sentence, es_letra))
    return texto.lower() if para_voz else texto   # en minúscula el motor lee la palabra y no la deletrea


# Factor de escala global de las fuentes de toda la interfaz.
# Sube este valor para agrandar el texto (1.0 = sin cambios).
FONT_SCALE = 1.3

# Indice de camara seleccionado (se persiste en camera_config.json).
# Permite usar camaras USB (indices 1, 2, ...) ademas de la integrada (0).
CAMERA = {"index": camera_utils.load_camera_index()}

# ─── Colores del tema (Slate Dark) ────────────────────────────────
COLORS = {
    "bg_dark": "#0f172a",
    "bg_mid": "#1e293b",
    "bg_light": "#334155",
    "accent": "#3b82f6",
    "accent_green": "#059669",
    "accent_blue": "#3b82f6",
    "accent_yellow": "#fbbf24",
    "text": "#f8fafc",
    "text_dim": "#94a3b8",
    "text_dark": "#1e293b",
    "success": "#34d399",
    "warning": "#fbbf24",
    "error": "#f43f5e",
    "card": "#1e293b",
    "card_hover": "#27364b",
    "input_bg": "#0b1220",
    "input_fg": "#e2e8f0",
    "border": "#334155",
}

# ─── Contenedor con scroll ────────────────────────────────────────

class ScrollableFrame(tk.Frame):
    """Frame con desplazamiento vertical para contenido mas alto que la ventana.

    - Los widgets desplazables se crean usando ``.inner`` como padre.
    - Los widgets que deban quedar siempre visibles (botones de accion)
      se crean usando ``.bottom`` como padre.
    """

    def __init__(self, parent, bg):
        super().__init__(parent, bg=bg)
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)

        self.canvas = tk.Canvas(self, bg=bg, highlightthickness=0, bd=0)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.scrollbar = ttk.Scrollbar(self, orient="vertical",
                                       command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self.scrollbar.set)

        self.inner = tk.Frame(self.canvas, bg=bg)
        self._window = self.canvas.create_window((0, 0), window=self.inner,
                                                 anchor="nw")

        # Barra inferior fija (siempre visible) para botones de accion.
        self.bottom = tk.Frame(self, bg=bg)
        self.bottom.grid(row=1, column=0, sticky="ew")

        self.inner.bind("<Configure>", self._on_inner_configure)
        self.canvas.bind("<Configure>", self._on_canvas_configure)
        self.bind_all("<MouseWheel>", self._on_mousewheel, add="+")

    def _on_inner_configure(self, _event=None):
        bbox = self.canvas.bbox("all")
        if bbox is None:
            return
        self.canvas.configure(scrollregion=bbox)
        if bbox[3] > self.canvas.winfo_height():
            if not self.scrollbar.winfo_ismapped():
                self.scrollbar.grid(row=0, column=1, sticky="ns")
        elif self.scrollbar.winfo_ismapped():
            self.scrollbar.grid_remove()

    def _on_canvas_configure(self, event):
        self.canvas.itemconfigure(self._window, width=event.width)

    def _on_mousewheel(self, event):
        widget = self.winfo_containing(event.x_root, event.y_root)
        node = widget
        while node is not None:
            if node is self:
                self.canvas.yview_scroll(int(-event.delta / 120), "units")
                return
            node = getattr(node, "master", None)


# ─── MediaPipe ────────────────────────────────────────────────────


_shared_detector = None

def get_shared_detector():
    global _shared_detector
    if _shared_detector is None:
        _shared_detector = HandDetector(max_hands=1, detection_confidence=0.5, tracking_confidence=0.5)
    return _shared_detector


class CameraPreview:
    """Widget reutilizable de preview de camara.

    El procesamiento pesado de MediaPipe corre en un hilo separado
    (_detect_loop) para que el hilo principal de Tkinter solo se encargue
    de leer frames y mostrarlos. Esto evita que la camara se congele
    al detectar la mano.
    """

    def __init__(self, parent, width=480, height=360):
        self.parent = parent
        self.width = width
        self.height = height
        self.cap = None
        self.running = False
        self.detector = get_shared_detector()

        self.canvas = tk.Canvas(parent, bg="#000000", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True, padx=10, pady=10)

        self.current_frame = None
        self.current_landmarks = None
        self.current_hand_detected = False

        # Ultimo resultado de deteccion compartido con el hilo de MediaPipe.
        self._latest_data = None
        self._latest_results = None
        self._lock = threading.Lock()

        # Hilo separado de deteccion (MediaPipe).
        self._detect_thread = None
        self._detect_stop = False

    def start(self):
        if self.running:
            return
        self.cap = camera_utils.open_camera(CAMERA["index"],
                                            width=CAMERA_WIDTH,
                                            height=CAMERA_HEIGHT)
        if not self.cap or not self.cap.isOpened():
            self.cap = None
            print(f"[CameraPreview] No se pudo abrir la cámara "
                  f"(índice {CAMERA['index']}).")
            return False
        self.running = True
        self._detect_stop = False
        # Hilo separado: solo procesa MediaPipe, no toca la UI.
        self._detect_thread = threading.Thread(target=self._detect_loop,
                                               daemon=True)
        self._detect_thread.start()
        self._update()
        return True

    def stop(self):
        self.running = False
        self._detect_stop = False
        if self.cap and self.cap.isOpened():
            self.cap.release()
        self.cap = None

    def _detect_loop(self):
        """Ejecuta MediaPipe en un hilo separado para no bloquear la UI."""
        while not self._detect_stop and self.cap and self.cap.isOpened():
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.01)
                continue
            try:
                data, results = self.detector.process_frame_full(frame)
                with self._lock:
                    self._latest_data = data
                    self._latest_results = results
            except Exception as e:
                print(f"[CameraPreview] Error en detect_loop: {e}")
            # ~30 fps de deteccion; suficiente para reconocimiento y no satura CPU.
            time.sleep(0.033)

    def _update(self):
        if not self.running or not self.cap or not self.cap.isOpened():
            return

        ret, frame = self.cap.read()
        if not ret:
            self.parent.after(10, self._update)
            return

        self.current_frame = frame

        # Leer landmarks del hilo de deteccion (sin bloquear la UI por mucho).
        with self._lock:
            data = self._latest_data
            results = self._latest_results

        if data:
            self.current_landmarks = self.detector.flat_from_data(data)
            self.current_hand_detected = self.detector.has_hand_in_data(data)
        else:
            self.current_landmarks = None
            self.current_hand_detected = False

        display = frame.copy()
        if results is not None:
            try:
                self.detector.draw_landmarks(display, results)
            except Exception:
                pass

        display_rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(display_rgb)
        w = self.canvas.winfo_width()
        h = self.canvas.winfo_height()
        if w < 2 or h < 2:
            w, h = self.width, self.height
        img = img.resize((w, h), Image.BILINEAR)
        imgtk = ImageTk.PhotoImage(image=img)

        self.canvas.imgtk = imgtk
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor=tk.NW, image=imgtk)

        self.parent.after(16, self._update)

    def extract_landmarks(self):
        if self.current_landmarks is not None:
            return np.array(self.current_landmarks, dtype=np.float64).flatten()
        return None

    def is_hand_detected(self):
        return self.current_hand_detected


class StatusBar(tk.Frame):
    """Barra de estado inferior."""

    def __init__(self, parent):
        super().__init__(parent, bg=COLORS["bg_dark"], height=30)
        self.pack(fill=tk.X, side=tk.BOTTOM)

        self.status_var = tk.StringVar(value="Listo")
        self.camera_var = tk.StringVar(value="Cámara: Desconectada")
        self.model_var = tk.StringVar(value="Modelo: No cargado")

        tk.Label(self, textvariable=self.status_var, bg=COLORS["bg_dark"],
                 fg=COLORS["text_dim"], font=("Consolas", 9), anchor="w",
                 padx=10).pack(side=tk.LEFT, fill=tk.X, expand=True)

        tk.Label(self, textvariable=self.model_var, bg=COLORS["bg_dark"],
                 fg=COLORS["text_dim"], font=("Consolas", 9), anchor="e",
                 padx=10).pack(side=tk.RIGHT)

        tk.Label(self, textvariable=self.camera_var, bg=COLORS["bg_dark"],
                 fg=COLORS["text_dim"], font=("Consolas", 9), anchor="e",
                 padx=10).pack(side=tk.RIGHT)

    def set_status(self, text):
        self.status_var.set(text)

    def set_camera(self, text):
        self.camera_var.set(f"Cámara: {text}")

    def set_model(self, text):
        self.model_var.set(f"Modelo: {text}")


# ══════════════════════════════════════════════════════════════════
#  PESTAÑA 1: RECOLECCIÓN DE DATOS
# ══════════════════════════════════════════════════════════════════

class DataCollectionTab(ttk.Frame):
    def __init__(self, parent, status_bar):
        super().__init__(parent)
        self.status_bar = status_bar
        self.current_class = ""
        self.sample_idx = 0
        self.frame_idx = 0
        self.collecting = False

        # Layout principal
        self.columnconfigure(0, weight=3)
        self.columnconfigure(1, weight=2)
        self.rowconfigure(0, weight=1)

        # Panel izquierdo: cámara
        left = tk.Frame(self, bg=COLORS["bg_mid"])
        left.grid(row=0, column=0, sticky="nsew", padx=2, pady=2)

        tk.Label(left, text="Vista Previa", bg=COLORS["bg_mid"],
                 fg=COLORS["text"], font=("Segoe UI", 14, "bold")).pack(pady=(10, 5))

        self.camera_preview = CameraPreview(left, width=520, height=390)
        self.camera_preview.canvas.pack(padx=10)

        self.hand_label = tk.Label(left, text="Sin mano detectada", bg=COLORS["bg_mid"],
                                   fg=COLORS["error"], font=("Segoe UI", 11, "bold"))
        self.hand_label.pack(pady=5)

        # Botón de captura grande
        self.btn_capture = tk.Button(left, text="  CAPTURAR FRAME  ", font=("Segoe UI", 14, "bold"),
                                     bg=COLORS["accent"], fg=COLORS["text"], relief="flat",
                                     activebackground=COLORS["accent_green"], cursor="hand2",
                                     command=self.capture_frame, state="disabled", padx=30, pady=10)
        self.btn_capture.pack(pady=10)

        # Panel derecho: controles (con scroll si la pantalla es baja)
        right_scroll = ScrollableFrame(self, bg=COLORS["bg_dark"])
        right_scroll.grid(row=0, column=1, sticky="nsew", padx=2, pady=2)
        right = right_scroll.inner

        # Título
        tk.Label(right, text="Recolección de Datos", bg=COLORS["bg_dark"],
                 fg=COLORS["text"], font=("Segoe UI", 14, "bold")).pack(pady=(15, 10))

        # Separador
        ttk.Separator(right, orient="horizontal").pack(fill=tk.X, padx=20, pady=5)

        # Nueva clase
        frame_class = tk.Frame(right, bg=COLORS["bg_dark"])
        frame_class.pack(fill=tk.X, padx=20, pady=10)

        tk.Label(frame_class, text="Nueva Clase:", bg=COLORS["bg_dark"],
                 fg=COLORS["text"], font=("Segoe UI", 10, "bold")).pack(anchor="w")

        self.entry_class = tk.Entry(frame_class, font=("Segoe UI", 11),
                                    bg=COLORS["input_bg"], fg=COLORS["input_fg"],
                                    insertbackground=COLORS["text"], relief="flat", bd=5)
        self.entry_class.pack(fill=tk.X, pady=(5, 0))
        self.entry_class.bind("<KeyRelease>", self._auto_type)

        tk.Label(frame_class, text="Persona que graba:", bg=COLORS["bg_dark"],
                 fg=COLORS["text"], font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(8, 0))

        self.entry_person = tk.Entry(frame_class, font=("Segoe UI", 11),
                                     bg=COLORS["input_bg"], fg=COLORS["input_fg"],
                                     insertbackground=COLORS["text"], relief="flat", bd=5)
        self.entry_person.insert(0, "P1")
        self.entry_person.pack(fill=tk.X, pady=(2, 0))

        tk.Label(frame_class, text="Tipo de seña:", bg=COLORS["bg_dark"],
                 fg=COLORS["text"], font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(8, 0))

        self.combo_type = ttk.Combobox(frame_class, state="readonly",
                                       values=[group_label(GROUP_LETTERS),
                                               group_label(GROUP_WORDS),
                                               group_label(GROUP_NUMBERS),
                                               group_label(GROUP_NONE)])
        self.combo_type.current(0)
        self.combo_type.pack(fill=tk.X, pady=(2, 0))

        self.btn_start = tk.Button(frame_class, text="Iniciar Captura",
                                   font=("Segoe UI", 10, "bold"), bg=COLORS["accent_blue"],
                                   fg=COLORS["text"], relief="flat", cursor="hand2",
                                   command=self.start_collection, padx=15, pady=5)
        self.btn_start.pack(fill=tk.X, pady=(8, 0))

        # Info de la sesión actual
        self.session_frame = tk.Frame(right, bg=COLORS["card"], relief="flat", bd=0)
        self.session_frame.pack(fill=tk.X, padx=20, pady=10)

        tk.Label(self.session_frame, text="Sesión Actual", bg=COLORS["card"],
                 fg=COLORS["accent"], font=("Segoe UI", 11, "bold")).pack(pady=(10, 5))

        self.lbl_class = tk.Label(self.session_frame, text="Clase: ---",
                                  bg=COLORS["card"], fg=COLORS["text"],
                                  font=("Segoe UI", 10))
        self.lbl_class.pack(anchor="w", padx=15)

        self.lbl_sample = tk.Label(self.session_frame, text="Muestra: 0 / 30",
                                   bg=COLORS["card"], fg=COLORS["text"],
                                   font=("Segoe UI", 10))
        self.lbl_sample.pack(anchor="w", padx=15)

        self.lbl_frame = tk.Label(self.session_frame, text="Frame: 0 / 30",
                                  bg=COLORS["card"], fg=COLORS["text"],
                                  font=("Segoe UI", 10))
        self.lbl_frame.pack(anchor="w", padx=15, pady=(0, 10))

        # Barra de progreso de frames
        self.progress_frames = ttk.Progressbar(self.session_frame, maximum=30, length=200)
        self.progress_frames.pack(padx=15, pady=(0, 10))

        # Clases existentes
        tk.Label(right, text="Clases Existentes:", bg=COLORS["bg_dark"],
                 fg=COLORS["text"], font=("Segoe UI", 10, "bold")).pack(anchor="w", padx=20, pady=(5, 2))

        self.listbox_classes = tk.Listbox(right, bg=COLORS["input_bg"],
                                          fg=COLORS["input_fg"], font=("Consolas", 10),
                                          relief="flat", bd=5, selectbackground=COLORS["accent_blue"],
                                          height=6)
        self.listbox_classes.pack(fill=tk.X, padx=20, pady=(0, 10))

        self.btn_refresh = tk.Button(right, text="Actualizar Lista",
                                     font=("Segoe UI", 9), bg=COLORS["bg_light"],
                                     fg=COLORS["text"], relief="flat", cursor="hand2",
                                     command=self.refresh_classes)
        self.btn_refresh.pack(padx=20, pady=(0, 10))

        self.btn_delete = tk.Button(right, text="Eliminar Seña Seleccionada",
                                    font=("Segoe UI", 9), bg=COLORS["error"],
                                    fg=COLORS["text"], relief="flat", cursor="hand2",
                                    command=self.delete_class)
        self.btn_delete.pack(padx=20, pady=(0, 10), fill=tk.X)

        # Botones inferiores (fijos abajo, siempre visibles)
        btn_frame = tk.Frame(right_scroll.bottom, bg=COLORS["bg_dark"])
        btn_frame.pack(fill=tk.X, padx=20, pady=10)

        self.btn_stop = tk.Button(btn_frame, text="Iniciar Cámara",
                                  font=("Segoe UI", 10, "bold"), bg=COLORS["accent_green"],
                                  fg=COLORS["text"], relief="flat", cursor="hand2",
                                  command=self.toggle_camera, padx=15, pady=5)
        self.btn_stop.pack(fill=tk.X)

        self.refresh_classes()

    def toggle_camera(self):
        if self.camera_preview.running:
            self.camera_preview.stop()
            self.btn_stop.config(text="Iniciar Cámara", bg=COLORS["accent_green"])
            self.btn_capture.config(state="disabled")
            self.status_bar.set_camera("Desconectada")
        else:
            if not self.camera_preview.start():
                self.status_bar.set_camera("Error")
                self.status_bar.set_status(
                    f"No se pudo abrir la cámara {CAMERA['index']}. "
                    "Elige otra cámara en el selector superior.")
                messagebox.showerror(
                    "Cámara no disponible",
                    f"No se pudo abrir la cámara con índice {CAMERA['index']}.\n\n"
                    "Verifica que la cámara USB esté conectada y selecciona "
                    "el índice correcto en el selector de cámara (barra superior).")
                return
            self.btn_stop.config(text="Detener Cámara", bg=COLORS["error"])
            self.btn_capture.config(state="normal")
            self.status_bar.set_camera("Conectada")
            self.status_bar.set_status("Cámara iniciada. Selecciona una clase para comenzar.")

    def _auto_type(self, _event=None):
        """Ajusta el tipo segun el nombre."""
        name = self.entry_class.get().strip().lower()
        g = auto_group(name)
        if g == GROUP_LETTERS:
            self.combo_type.current(0)
        elif g == GROUP_WORDS:
            self.combo_type.current(1)
        elif g == GROUP_NUMBERS:
            self.combo_type.current(2)
        else:
            self.combo_type.current(3)

    def refresh_classes(self):
        self.listbox_classes.delete(0, tk.END)
        if not os.path.exists(DATA_DIR):
            return
        for cls in sorted(os.listdir(DATA_DIR)):
            cls_path = os.path.join(DATA_DIR, cls)
            if os.path.isdir(cls_path):
                samples = [d for d in os.listdir(cls_path) if os.path.isdir(os.path.join(cls_path, d))]
                cls_group = group_of(cls)
                tipo = ("letra" if cls_group == GROUP_LETTERS else
                        "número" if cls_group == GROUP_NUMBERS else
                        "palabra" if cls_group == GROUP_WORDS else "transición")
                self.listbox_classes.insert(
                    tk.END, f"  {cls}  ({len(samples)} muestras) [{tipo}]")

    def start_collection(self):
        class_name = self.entry_class.get().strip().lower()
        if not class_name:
            messagebox.showwarning("Aviso", "Ingresa el nombre de la seña.")
            return

        type_idx = self.combo_type.current()
        group = (GROUP_LETTERS if type_idx == 0 else
                 GROUP_WORDS if type_idx == 1 else
                 GROUP_NUMBERS if type_idx == 2 else GROUP_NONE)
        if group == GROUP_NUMBERS:
            if len(class_name) != 1 or not class_name.isascii() or not class_name.isdigit():
                messagebox.showwarning(
                    "Aviso",
                    "En el tipo Números solo puedes ingresar un dígito del 0 al 9.",
                )
                return
        elif group == GROUP_LETTERS:
            if len(class_name) != 1 or not class_name.isalpha():
                messagebox.showwarning("Aviso", "En el tipo Letras ingresa una sola letra.")
                return
        set_category(class_name, group)

        if not self.camera_preview.running:
            if not self.camera_preview.start():
                messagebox.showerror(
                    "Cámara no disponible",
                    f"No se pudo abrir la cámara con índice {CAMERA['index']}.\n\n"
                    "Selecciona otra cámara en el selector de la barra superior.")
                return
            self.btn_stop.config(text="Detener Cámara", bg=COLORS["error"])
            self.btn_capture.config(state="normal")
            self.status_bar.set_camera("Conectada")

        self.current_class = class_name
        self.current_person = self.entry_person.get().strip() or "P1"
        class_dir = os.path.join(DATA_DIR, class_name)
        os.makedirs(class_dir, exist_ok=True)

        existing = len([d for d in os.listdir(class_dir) if os.path.isdir(os.path.join(class_dir, d))])
        self.sample_idx = existing
        self.frame_idx = 0
        self.collecting = True

        self.lbl_class.config(
            text=f"Clase: {class_name.upper()} | Persona: {self.current_person}")
        self.lbl_sample.config(text=f"Muestra: {self.sample_idx + 1} / 30")
        self.lbl_frame.config(text=f"Frame: {self.frame_idx} / 30")
        self.progress_frames["value"] = 0

        self.btn_capture.config(state="normal", bg=COLORS["accent_green"],
                                text="  CAPTURAR FRAME  ")
        self.btn_start.config(state="disabled")
        tipo_captura = "Número" if group == GROUP_NUMBERS else (
            "Letra" if group == GROUP_LETTERS else
            "Palabra" if group == GROUP_WORDS else "Transición"
        )
        self.status_bar.set_status(
            f"Capturando {tipo_captura}: {class_name} - Muestra {self.sample_idx + 1}"
        )

    def capture_frame(self):
        if not self.collecting:
            return

        if not self.camera_preview.is_hand_detected():
            self.status_bar.set_status("No se detectó mano. Muestra tu mano a la cámara.")
            self.hand_label.config(text="No se detectó mano", fg=COLORS["error"])
            return

        self.hand_label.config(text="Mano detectada", fg=COLORS["success"])

        # Capturar 3 frames para estabilidad
        landmarks_final = None
        for _ in range(3):
            lm = self.camera_preview.extract_landmarks()
            if lm is not None:
                landmarks_final = lm

        if landmarks_final is None:
            self.status_bar.set_status("Error al capturar. Intenta de nuevo.")
            return

        class_dir = os.path.join(DATA_DIR, self.current_class)
        sample_dir = os.path.join(class_dir, str(self.sample_idx))
        os.makedirs(sample_dir, exist_ok=True)

        np.save(os.path.join(sample_dir, f"{self.frame_idx}.npy"),
                construir_frame_desde_raw(landmarks_final))
        self.frame_idx += 1

        self.lbl_frame.config(text=f"Frame: {self.frame_idx} / 30")
        self.progress_frames["value"] = self.frame_idx
        self.status_bar.set_status(f"Frame {self.frame_idx}/30 capturado - Muestra {self.sample_idx + 1}")

        if self.frame_idx >= 30:
            write_sample_meta(
                sample_dir,
                getattr(self, "current_person", "P1"),
                self.current_class,
                group=group_of(self.current_class),
            )
            self.sample_idx += 1
            self.frame_idx = 0
            self.progress_frames["value"] = 0
            self.lbl_sample.config(text=f"Muestra: {self.sample_idx + 1} / 30")
            self.lbl_frame.config(text=f"Frame: 0 / 30")
            self.status_bar.set_status(f"Muestra {self.sample_idx} completada.")

            if self.sample_idx >= 30:
                self.finish_collection()

    def finish_collection(self):
        self.collecting = False
        self.btn_capture.config(state="disabled", bg=COLORS["text_dim"], text="  COMPLETADO  ")
        self.btn_start.config(state="normal")
        self.refresh_classes()
        self.status_bar.set_status(f"Clase '{self.current_class}' completada con 30 muestras.")
        messagebox.showinfo("Completado",
                            f"Clase '{self.current_class}' completada.\n30 muestras guardadas.")

    def delete_class(self):
        selection = self.listbox_classes.curselection()
        if not selection:
            messagebox.showwarning("Aviso", "Selecciona una seña de la lista para eliminarla.")
            return
        text = self.listbox_classes.get(selection[0])
        # Extraer nombre (primera palabra)
        try:
            class_name = text.strip().split()[0]
        except Exception:
            messagebox.showwarning("Aviso", "No se pudo identificar la seña seleccionada.")
            return
        class_path = os.path.join(DATA_DIR, class_name)
        if not os.path.exists(class_path):
            messagebox.showwarning("Aviso", "La carpeta de esta seña no existe.")
            self.refresh_classes()
            return
        if not messagebox.askyesno("Confirmar eliminación",
                                   f"¿Seguro que deseas eliminar la seña '{class_name}'?\n\n"
                                   "Se borrarán todas sus muestras permanentemente."):
            return
        try:
            shutil.rmtree(class_path)
            self.refresh_classes()
            self.status_bar.set_status(f"Seña '{class_name}' eliminada.")
            messagebox.showinfo("Eliminado", f"Seña '{class_name}' eliminada correctamente.")
        except Exception as e:
            messagebox.showerror("Error", f"No se pudo eliminar la seña:\n{e}")
            self.status_bar.set_status(f"Error al eliminar: {e}")


# ══════════════════════════════════════════════════════════════════
#  PESTAÑA 2: ENTRENAMIENTO
# ══════════════════════════════════════════════════════════════════

class TrainingTab(ttk.Frame):
    def __init__(self, parent, status_bar):
        super().__init__(parent)
        self.status_bar = status_bar
        self.training = False

        # Centrar contenido (con scroll si la pantalla es baja)
        center_scroll = ScrollableFrame(self, bg=COLORS["bg_mid"])
        center_scroll.pack(expand=True, fill="both", padx=10, pady=10)
        center = center_scroll.inner

        tk.Label(center, text="Entrenamiento del Modelo", bg=COLORS["bg_mid"],
                 fg=COLORS["text"], font=("Segoe UI", 16, "bold")).pack(pady=(20, 5))

        tk.Label(center, text="Selecciona un modelo y entrena con los datos recolectados",
                 bg=COLORS["bg_mid"], fg=COLORS["text_dim"],
                 font=("Segoe UI", 10)).pack(pady=(0, 20))

        # Panel de configuración
        config_frame = tk.Frame(center, bg=COLORS["card"], relief="flat")
        config_frame.pack(fill=tk.X, padx=40, pady=10)

        tk.Label(config_frame, text="Configuración", bg=COLORS["card"],
                 fg=COLORS["accent"], font=("Segoe UI", 12, "bold")).pack(pady=(10, 5))

        # Tipo de modelo
        model_frame = tk.Frame(config_frame, bg=COLORS["card"])
        model_frame.pack(fill=tk.X, padx=20, pady=5)

        tk.Label(model_frame, text="Arquitectura:", bg=COLORS["card"],
                 fg=COLORS["text"], font=("Segoe UI", 10), width=15, anchor="w").pack(side=tk.LEFT)

        self.model_var = tk.StringVar(value="mlp")
        models = [
            ("Red Neuronal (MLP)", "mlp"),
            ("Random Forest", "random_forest"),
            ("Gradient Boosting", "gradient_boosting"),
            ("SVM", "svm"),
        ]
        for text, val in models:
            tk.Radiobutton(model_frame, text=text, variable=self.model_var, value=val,
                           bg=COLORS["card"], fg=COLORS["text"],
                           selectcolor=COLORS["bg_light"], activebackground=COLORS["card"],
                           activeforeground=COLORS["accent"],
                           font=("Segoe UI", 10)).pack(side=tk.LEFT, padx=5)

        # Panel de datos
        data_frame = tk.Frame(center, bg=COLORS["card"], relief="flat")
        data_frame.pack(fill=tk.X, padx=40, pady=10)

        tk.Label(data_frame, text="Datos Disponibles", bg=COLORS["card"],
                 fg=COLORS["accent"], font=("Segoe UI", 12, "bold")).pack(pady=(10, 5))

        info_frame = tk.Frame(data_frame, bg=COLORS["card"])
        info_frame.pack(fill=tk.X, padx=20, pady=(0, 10))

        self.data_info = tk.Text(info_frame, bg=COLORS["card"], fg=COLORS["text"],
                                 font=("Consolas", 10), relief="flat", bd=0,
                                 height=6, wrap="none", state="disabled")
        info_scroll = tk.Scrollbar(info_frame, orient="vertical", command=self.data_info.yview)
        self.data_info.config(yscrollcommand=info_scroll.set)
        info_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.data_info.pack(side=tk.LEFT, fill=tk.X, expand=True)

        self.btn_check_data = tk.Button(data_frame, text="Actualizar Datos",
                                        font=("Segoe UI", 9), bg=COLORS["bg_light"],
                                        fg=COLORS["text"], relief="flat", cursor="hand2",
                                        command=self.check_data)
        self.btn_check_data.pack(padx=20, pady=(0, 10))

        # Importar dataset desde video
        video_frame = tk.Frame(center, bg=COLORS["card"], relief="flat")
        video_frame.pack(fill=tk.X, padx=40, pady=10)

        tk.Label(video_frame, text="Dataset desde Video", bg=COLORS["card"],
                 fg=COLORS["accent"], font=("Segoe UI", 12, "bold")).pack(pady=(10, 5))

        self.video_path_var = tk.StringVar(value="")
        self.labels_path_var = tk.StringVar(value="")
        self.video_class_var = tk.StringVar(value="")
        self.folder_path_var = tk.StringVar(value="")
        self.folder_class_var = tk.StringVar(value="")

        row_video = tk.Frame(video_frame, bg=COLORS["card"])
        row_video.pack(fill=tk.X, padx=20, pady=4)
        tk.Label(row_video, text="Video:", bg=COLORS["card"], fg=COLORS["text"], width=12, anchor="w").pack(side=tk.LEFT)
        self.video_entry = tk.Entry(row_video, textvariable=self.video_path_var, width=40,
                                    bg=COLORS["input_bg"], fg=COLORS["input_fg"],
                                    insertbackground=COLORS["text"], relief="flat", bd=4)
        self.video_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(10, 5))
        tk.Button(row_video, text="Explorar", bg=COLORS["bg_light"], fg=COLORS["text"],
                  relief="flat", cursor="hand2", command=self.select_video_file).pack(side=tk.RIGHT)

        row_labels = tk.Frame(video_frame, bg=COLORS["card"])
        row_labels.pack(fill=tk.X, padx=20, pady=4)
        tk.Label(row_labels, text="CSV (opcional):", bg=COLORS["card"], fg=COLORS["text"], width=12, anchor="w").pack(side=tk.LEFT)
        self.labels_entry = tk.Entry(row_labels, textvariable=self.labels_path_var, width=40,
                                    bg=COLORS["input_bg"], fg=COLORS["input_fg"],
                                    insertbackground=COLORS["text"], relief="flat", bd=4)
        self.labels_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(10, 5))
        tk.Button(row_labels, text="CSV", bg=COLORS["bg_light"], fg=COLORS["text"],
                  relief="flat", cursor="hand2", command=self.select_labels_file).pack(side=tk.RIGHT)

        row_class = tk.Frame(video_frame, bg=COLORS["card"])
        row_class.pack(fill=tk.X, padx=20, pady=4)
        tk.Label(row_class, text="Clase (opcional):", bg=COLORS["card"], fg=COLORS["text"], width=12, anchor="w").pack(side=tk.LEFT)
        self.class_entry = tk.Entry(row_class, textvariable=self.video_class_var, width=40,
                                   bg=COLORS["input_bg"], fg=COLORS["input_fg"],
                                   insertbackground=COLORS["text"], relief="flat", bd=4)
        self.class_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(10, 5))

        self.btn_import_video = tk.Button(video_frame, text="Importar video al dataset",
                                         font=("Segoe UI", 10, "bold"), bg=COLORS["accent_blue"],
                                         fg=COLORS["text"], relief="flat", cursor="hand2",
                                         command=self.import_video_dataset)
        self.btn_import_video.pack(pady=(10, 8))

        row_folder = tk.Frame(video_frame, bg=COLORS["card"])
        row_folder.pack(fill=tk.X, padx=20, pady=4)
        tk.Label(row_folder, text="Carpeta:", bg=COLORS["card"], fg=COLORS["text"], width=12, anchor="w").pack(side=tk.LEFT)
        self.folder_entry = tk.Entry(row_folder, textvariable=self.folder_path_var, width=40,
                                    bg=COLORS["input_bg"], fg=COLORS["input_fg"],
                                    insertbackground=COLORS["text"], relief="flat", bd=4)
        self.folder_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(10, 5))
        tk.Button(row_folder, text="Abrir", bg=COLORS["bg_light"], fg=COLORS["text"],
                  relief="flat", cursor="hand2", command=self.select_video_folder).pack(side=tk.RIGHT)

        row_folder_class = tk.Frame(video_frame, bg=COLORS["card"])
        row_folder_class.pack(fill=tk.X, padx=20, pady=4)
        tk.Label(row_folder_class, text="Clase carpeta:", bg=COLORS["card"], fg=COLORS["text"], width=12, anchor="w").pack(side=tk.LEFT)
        self.folder_class_entry = tk.Entry(row_folder_class, textvariable=self.folder_class_var, width=40,
                                          bg=COLORS["input_bg"], fg=COLORS["input_fg"],
                                          insertbackground=COLORS["text"], relief="flat", bd=4)
        self.folder_class_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(10, 5))

        self.btn_import_folder = tk.Button(video_frame, text="Importar carpeta de videos",
                                          font=("Segoe UI", 10, "bold"), bg=COLORS["accent_green"],
                                          fg=COLORS["text"], relief="flat", cursor="hand2",
                                          command=self.import_video_folder_dataset)
        self.btn_import_folder.pack(pady=(8, 15))

        # Botón de entrenar y progreso (fijos abajo, siempre visibles)
        actions = tk.Frame(center_scroll.bottom, bg=COLORS["bg_mid"])
        actions.pack(fill=tk.X, padx=40, pady=15)

        self.btn_train = tk.Button(actions, text="INICIAR ENTRENAMIENTO",
                                   font=("Segoe UI", 14, "bold"), bg=COLORS["accent_green"],
                                   fg=COLORS["text"], relief="flat", cursor="hand2",
                                   command=self.start_training, padx=30, pady=12)
        self.btn_train.pack(pady=(0, 10))

        # Progreso
        self.progress = ttk.Progressbar(actions, maximum=100, length=400, mode="determinate")
        self.progress.pack(pady=5)

        self.lbl_progress = tk.Label(actions, text="", bg=COLORS["bg_mid"],
                                     fg=COLORS["text"], font=("Segoe UI", 10))
        self.lbl_progress.pack(pady=5)

        # Log de entrenamiento
        log_frame = tk.Frame(center, bg=COLORS["bg_dark"])
        log_frame.pack(fill=tk.BOTH, expand=True, padx=40, pady=(10, 20))

        self.log_text = tk.Text(log_frame, bg=COLORS["bg_dark"], fg=COLORS["text"],
                                font=("Consolas", 9), relief="flat", bd=5, height=10,
                                state="disabled", wrap="word")
        scrollbar = tk.Scrollbar(log_frame, command=self.log_text.yview)
        self.log_text.config(yscrollcommand=scrollbar.set)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.log_text.pack(fill=tk.BOTH, expand=True)

        self.check_data()

    def check_data(self):
        self.data_info.config(state="normal")
        self.data_info.delete("1.0", tk.END)
        info_lines = []
        if not os.path.exists(DATA_DIR):
            info_lines.append("No se encontró el directorio de datos.")
        else:
            total = 0
            for cls in sorted(os.listdir(DATA_DIR)):
                cls_path = os.path.join(DATA_DIR, cls)
                if os.path.isdir(cls_path):
                    samples = [d for d in os.listdir(cls_path)
                               if os.path.isdir(os.path.join(cls_path, d))]
                    valid = 0
                    for s in samples:
                        frames = [f for f in os.listdir(os.path.join(cls_path, s))
                                  if f.endswith(".npy")]
                        if len(frames) >= 30:
                            valid += 1
                    total += valid
                    info_lines.append(f"  {cls}: {valid} muestras válidas")
            info_lines.insert(0, f"Total: {total} muestras válidas")

        self.data_info.insert(tk.END, "\n".join(info_lines))
        self.data_info.config(state="disabled")

    def log(self, msg):
        self.log_text.config(state="normal")
        self.log_text.insert(tk.END, msg + "\n")
        self.log_text.see(tk.END)
        self.log_text.config(state="disabled")

    def select_video_file(self):
        path = filedialog.askopenfilename(
            title="Selecciona un video",
            filetypes=[
                ("Video MP4", "*.mp4"),
                ("Video AVI", "*.avi"),
                ("Video MOV", "*.mov"),
                ("Video MKV", "*.mkv"),
                ("Todos los archivos", "*.*"),
            ],
        )
        if path:
            self.video_path_var.set(path)

    def select_labels_file(self):
        path = filedialog.askopenfilename(
            title="Selecciona el CSV de segmentos",
            filetypes=[("CSV", "*.csv"), ("Todos los archivos", "*.*")],
        )
        if path:
            self.labels_path_var.set(path)

    def select_video_folder(self):
        folder = filedialog.askdirectory(title="Selecciona una carpeta con videos")
        if folder:
            self.folder_path_var.set(folder)
            if not self.folder_class_var.get().strip():
                self.folder_class_var.set(os.path.basename(folder).strip())

    def _log_from_worker(self, message):
        self.after(0, lambda text=message: self.log(text))

    def import_video_dataset(self):
        video_path = self.video_path_var.get().strip()
        labels_path = self.labels_path_var.get().strip()
        class_name = self.video_class_var.get().strip()

        if not video_path:
            messagebox.showwarning("Aviso", "Primero selecciona un video para importar.")
            return
        if labels_path and class_name:
            messagebox.showwarning("Aviso", "Usa o bien el CSV de segmentos o bien el nombre de la clase, no ambos.")
            return
        if not labels_path and not class_name:
            messagebox.showwarning("Aviso", "Debes indicar un CSV con segmentos o un nombre de clase para el video.")
            return

        if not os.path.exists(video_path):
            messagebox.showerror("Error", f"El video no existe: {video_path}")
            return

        self.status_bar.set_status("Importando dataset desde video...")
        thread = threading.Thread(
            target=self._import_video_dataset_worker,
            args=(video_path, labels_path, class_name),
            daemon=True,
        )
        thread.start()

    def _import_video_dataset_worker(self, video_path, labels_path, class_name):
        project_dataset = os.path.join(BASE_DIR, "Datos_Señas")
        tmp_out = os.path.join(BASE_DIR, "dataset_video_import")
        cmd = [
            sys.executable,
            os.path.join(BASE_DIR, "extraer.py"),
            video_path,
            "--dataset-root",
            project_dataset,
            "--project-format",
            "--sequence-len",
            "30",
            "--out",
            tmp_out,
        ]
        if labels_path:
            cmd.extend(["--labels", labels_path])
        if class_name:
            cmd.extend(["--class-name", class_name])

        self._log_from_worker(f"Ejecutando importación de video: {' '.join(cmd)}")
        try:
            proc = subprocess.run(
                cmd, capture_output=True, text=True, encoding="utf-8",
                errors="replace", check=False,
            )
            if proc.stdout:
                self._log_from_worker(proc.stdout.strip())
            if proc.stderr:
                self._log_from_worker(proc.stderr.strip())
            if proc.returncode == 0:
                self._log_from_worker("Importación de video completada.")
                self.after(0, self.check_data)
                self.after(0, lambda: self.status_bar.set_status("Dataset importado. Listo para entrenar."))
                self.after(0, lambda: messagebox.showinfo("Listo", "El dataset se importó correctamente y ya está disponible para entrenar."))
            else:
                error = (proc.stderr or proc.stdout or "El extractor terminó sin detalles del error.")
                self._log_from_worker(f"[ERROR] Importación fallida (código {proc.returncode}):\n{error}")
                self.after(0, lambda: self.status_bar.set_status("Error al importar dataset desde video."))
                self.after(0, lambda details=error: messagebox.showerror(
                    "Error al importar video", details[-3000:]
                ))
        except Exception as e:
            self._log_from_worker(f"[ERROR] {e}")
            self.after(0, lambda error=e: self.status_bar.set_status(f"Error: {error}"))
            self.after(0, lambda error=e: messagebox.showerror("Error al importar video", str(error)))

    def import_video_folder_dataset(self):
        folder = self.folder_path_var.get().strip()
        class_name = self.folder_class_var.get().strip()

        if not folder:
            messagebox.showwarning("Aviso", "Primero selecciona una carpeta con videos.")
            return
        if not os.path.isdir(folder):
            messagebox.showerror("Error", f"La carpeta no existe: {folder}")
            return

        videos = []
        for filename in sorted(os.listdir(folder), key=str.lower):
            ext = os.path.splitext(filename)[1].lower()
            if ext in {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}:
                videos.append(os.path.join(folder, filename))

        if not videos:
            messagebox.showwarning("Aviso", f"No se encontraron videos válidos en: {folder}")
            return

        if not class_name:
            class_name = os.path.basename(folder).strip() or "video_import"

        self.status_bar.set_status(f"Importando {len(videos)} videos de la clase '{class_name}'...")
        thread = threading.Thread(
            target=self._import_video_folder_worker,
            args=(videos, class_name),
            daemon=True,
        )
        thread.start()

    def _import_video_folder_worker(self, videos, class_name):
        project_dataset = os.path.join(BASE_DIR, "Datos_Señas")
        tmp_out = os.path.join(BASE_DIR, "dataset_video_import")
        class_dir = os.path.join(project_dataset, class_name)
        start_index = 0
        if os.path.isdir(class_dir):
            existing_indices = [
                int(name) for name in os.listdir(class_dir)
                if name.isdigit() and os.path.isdir(os.path.join(class_dir, name))
            ]
            start_index = max(existing_indices, default=-1) + 1

        successful = 0
        failures = []
        for idx, video_path in enumerate(videos):
            sample_idx = start_index + idx
            cmd = [
                sys.executable,
                os.path.join(BASE_DIR, "extraer.py"),
                video_path,
                "--dataset-root",
                project_dataset,
                "--project-format",
                "--sequence-len",
                "30",
                "--out",
                tmp_out,
                "--class-name",
                class_name,
                "--sample-index",
                str(sample_idx),
            ]
            self._log_from_worker(f"Ejecutando importación: {' '.join(cmd)}")
            try:
                proc = subprocess.run(
                    cmd, capture_output=True, text=True, encoding="utf-8",
                    errors="replace", check=False,
                )
                if proc.stdout:
                    self._log_from_worker(proc.stdout.strip())
                if proc.stderr:
                    self._log_from_worker(proc.stderr.strip())
                if proc.returncode == 0:
                    successful += 1
                else:
                    error = proc.stderr or proc.stdout or f"código {proc.returncode}"
                    failures.append(f"{os.path.basename(video_path)}: {error[-1200:]}")
                    self._log_from_worker(f"[ERROR] Video fallido: {video_path} (código {proc.returncode})")
            except Exception as e:
                failures.append(f"{os.path.basename(video_path)}: {e}")
                self._log_from_worker(f"[ERROR] {video_path}: {e}")

        self.after(0, self.check_data)
        if failures:
            summary = (
                f"Se importaron {successful} de {len(videos)} videos en '{class_name}'.\n\n"
                + "\n\n".join(failures)
            )
            self.after(0, lambda: self.status_bar.set_status(
                f"Importación parcial: {successful}/{len(videos)} videos."
            ))
            self.after(0, lambda details=summary: messagebox.showerror(
                "Error al importar videos", details[-5000:]
            ))
        else:
            self.after(0, lambda: self.status_bar.set_status("Carpeta importada. Listo para entrenar."))
            self.after(0, lambda: messagebox.showinfo(
                "Listo", f"Se importaron {successful} videos en la clase '{class_name}'."
            ))

    def start_training(self):
        if self.training:
            return
        self.training = True
        self.btn_train.config(state="disabled", bg=COLORS["text_dim"])
        self.progress["value"] = 0
        self.lbl_progress.config(text="Iniciando entrenamiento...")
        thread = threading.Thread(target=self._train_thread, daemon=True)
        thread.start()

    def _training_log(self, message):
        self.after(0, lambda text=message: self.log(text))

    def _training_status(self, message):
        self.after(0, lambda text=message: self.status_bar.set_status(text))

    def _training_progress(self, value, message):
        self.after(0, lambda amount=value, text=message: (
            self.progress.configure(value=amount),
            self.lbl_progress.config(text=text),
        ))

    def _train_thread(self):
        try:
            import sys
            if sys.stdout is None:
                sys.stdout = open(os.devnull, "w")
            if sys.stderr is None:
                sys.stderr = open(os.devnull, "w")
            self._training_log("Cargando datos...")
            self._training_status("Cargando datos...")
            self._training_progress(5, "Leyendo muestras del dataset...")

            from sklearn.model_selection import cross_val_predict
            from sklearn.preprocessing import StandardScaler
            from sklearn.pipeline import make_pipeline
            from sklearn.base import clone
            from sklearn.metrics import classification_report, accuracy_score

            from patch_utils import cargar_grupo, compactar_clases, top_confusiones

            if os.path.isdir(DATA_DIR):
                all_classes = sorted([d for d in os.listdir(DATA_DIR)
                                      if os.path.isdir(os.path.join(DATA_DIR, d))])
            else:
                all_classes = []
            letters, words, numbers = split_all_groups(all_classes)
            grupos = {
                GROUP_LETTERS: letters,
                GROUP_WORDS: words,
                GROUP_NUMBERS: numbers,
            }

            model_type = self.model_var.get()
            self._training_log(f"Arquitectura: {model_type}")
            self._training_log(f"Letras ({len(letters)}): {letters}")
            self._training_log(f"Números ({len(numbers)}): {numbers}")
            self._training_log(f"Palabras comunes ({len(words)}): {words}")
            if not all_classes:
                self._training_log(f"[ERROR] No hay clases en {DATA_DIR}")
                self._training_status("Dataset vacío: no hay clases para entrenar.")
                return

            grupos_config = {}
            entrenados = 0

            for i, (group, class_list) in enumerate(grupos.items()):
                etiqueta = group_label(group)
                if len(class_list) < 2:
                    self._training_log(f"\n[{etiqueta}] Se necesitan al menos 2 clases. Saltando.")
                    continue

                progress_start = 15 + i * 40
                self._training_progress(progress_start, f"Cargando y validando {etiqueta}...")
                self._training_log(f"\n=== Entrenando {etiqueta} ===")
                self._training_status(f"Entrenando {etiqueta}...")

                if group in (GROUP_LETTERS, GROUP_NUMBERS):
                    X, y, groups = cargar_grupo(
                        DATA_DIR, class_list, "estatico",
                        construir_frame_desde_raw, secuencia_a_vector,
                        sample_group, SEQUENCE_LEN, log=self.log
                    )
                else:
                    X, y, groups = cargar_grupo(
                        DATA_DIR, class_list, "secuencia",
                        construir_frame_desde_raw, secuencia_a_vector,
                        sample_group, SEQUENCE_LEN, log=self.log
                    )

                if len(X) == 0 or len(set(y.tolist())) < 2:
                    self._training_log(f"[{etiqueta}] No hay muestras suficientes. Saltando.")
                    continue

                y, class_list, faltantes = compactar_clases(y, class_list)
                if faltantes:
                    self._training_log(f"[AVISO] Clases sin muestras válidas (descartadas): {', '.join(faltantes)}")

                X_flat = X.reshape(len(X), -1)
                cv, cv_desc = group_cv(groups.tolist(), y)
                n_groups = len(set(groups.tolist()))
                self._training_log(f"Muestras: {len(X)} | Grupos: {n_groups} | Validación: {cv_desc}")

                model = self._build_model(model_type)
                oof_acc = 0.0
                try:
                    self._training_progress(
                        progress_start + 10,
                        f"Validando {etiqueta} ({len(X)} muestras; puede tardar)...",
                    )
                    self._training_status(f"Validando modelo de {etiqueta}...")
                    pipe = make_pipeline(StandardScaler(), clone(model))
                    y_pred = cross_val_predict(pipe, X_flat, y, groups=groups, cv=cv)
                    oof_acc = float(accuracy_score(y, y_pred))
                    self._training_log(f"Accuracy fuera de grupo: {oof_acc*100:.1f}%")
                    try:
                        report = classification_report(y, y_pred, target_names=class_list,
                                                       zero_division=0)
                        self._training_log(f"Reporte:\n{report}")
                    except Exception:
                        pass
                    self._training_log("Confusiones más frecuentes:")
                    for linea in top_confusiones(y, y_pred, class_list):
                        self._training_log(linea)
                except Exception as e:
                    self._training_log(f"[AVISO] No se pudo validar por grupo: {e}")

                scaler = StandardScaler()
                X_scaled = scaler.fit_transform(X_flat)
                self._training_progress(
                    progress_start + 25,
                    f"Ajustando modelo final de {etiqueta}...",
                )
                self._training_status(f"Ajustando modelo final de {etiqueta}...")
                self._training_log("Entrenando modelo final con todos los datos...")
                try:
                    model.fit(X_scaled, y)
                except Exception as e_fit:
                    self._training_log(f"ERROR: {e_fit}")
                    continue

                self._save_group_model(group, model, class_list, scaler, model_type)
                grupos_config[group] = {
                    "model_name": model_type,
                    "feature_mode": "estatico" if group in (GROUP_LETTERS, GROUP_NUMBERS) else "secuencia",
                    "class_names": class_list,
                    "num_classes": len(class_list),
                    "test_accuracy": oof_acc,
                    "cv_accuracy": oof_acc,
                    "validation": cv_desc,
                    "num_groups": n_groups,
                }
                entrenados += 1
                self._training_progress(
                    progress_start + 38,
                    f"{etiqueta} completado ({entrenados} modelo(s) guardado(s))",
                )

            if not entrenados:
                self._training_log("\nERROR: No se entrenó ningún grupo. "
                                   "Cada grupo (letras/palabras) necesita al menos 2 clases con muestras válidas.")
                self._training_status("Sin resultados: revisa las muestras válidas y sus clases.")
                return

            self._save_config(grupos_config)
            self._training_progress(100, "Entrenamiento finalizado correctamente.")
            self._training_log(f"\nModelos guardados en: {MODEL_DIR}/")
            self._training_status("Entrenamiento completado.")
            self.after(0, lambda: self.status_bar.set_model(f"{model_type.upper()} ({entrenados} modelos)"))

        except Exception as e:
            self._training_log(f"ERROR: {str(e)}")
            self._training_status(f"Error: {str(e)}")
        finally:
            self.after(0, self._training_done)

    @staticmethod
    def _build_model(model_type):
        from sklearn.neural_network import MLPClassifier
        from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
        from sklearn.svm import SVC
        if model_type == "mlp":
            return MLPClassifier(
                hidden_layer_sizes=(256, 128, 64), activation="relu",
                max_iter=500, early_stopping=True, validation_fraction=0.15,
                random_state=42, verbose=False,
            )
        if model_type == "random_forest":
            return RandomForestClassifier(
                n_estimators=200, max_depth=None, random_state=42, n_jobs=-1, verbose=0,
            )
        if model_type == "gradient_boosting":
            return GradientBoostingClassifier(
                n_estimators=200, learning_rate=0.1, max_depth=5, random_state=42, verbose=0,
            )
        return SVC(
            kernel="rbf", C=10, gamma="scale", probability=True, random_state=42, verbose=False,
        )

    def _load_group_data(self, class_list):
        X, y, groups = [], [], []
        for ci, cn in enumerate(class_list):
            class_dir = os.path.join(DATA_DIR, cn)
            if not os.path.isdir(class_dir):
                continue
            samples = sorted([d for d in os.listdir(class_dir)
                              if os.path.isdir(os.path.join(class_dir, d))], key=int)
            for sd in samples:
                sample_path = os.path.join(class_dir, sd)
                frame_files = sorted([f for f in os.listdir(sample_path)
                                      if f.endswith(".npy")],
                                     key=lambda x: int(x.replace(".npy", "")))
                if len(frame_files) < 30:
                    continue
                frames = []
                valido = True
                for f in frame_files[:30]:
                    arr = np.load(os.path.join(sample_path, f))
                    try:
                        frames.append(construir_frame_desde_raw(arr))
                    except ValueError:
                        valido = False
                        break
                if not valido or not frames:
                    continue
                X.append(secuencia_a_vector(frames, T=SEQUENCE_LEN))
                y.append(ci)
                groups.append(sample_group(sample_path, cn, sd))
        if not X:
            return np.array([]), np.array([]), np.array([])
        return np.array(X), np.array(y), np.array(groups)

    def _save_group_model(self, group, model, class_names, scaler, model_name):
        os.makedirs(MODEL_DIR, exist_ok=True)
        from joblib import dump
        dump(model, os.path.join(MODEL_DIR, f"{group}_{model_name}.joblib"))
        dump(scaler, os.path.join(MODEL_DIR, f"{group}_scaler.joblib"))
        with open(os.path.join(MODEL_DIR, f"{group}_class_names.json"), "w", encoding="utf-8") as f:
            json.dump(class_names, f, ensure_ascii=False)

    def _save_config(self, grupos_config):
        os.makedirs(MODEL_DIR, exist_ok=True)
        config = {
            "frames_por_muestra": 30,
            "sequence_len": SEQUENCE_LEN,
            "frame_features": FRAME_FEATURES,
            "features": SEQUENCE_FEATURES,
            "normalization": NORMALIZATION_ID,
            "grupos": grupos_config,
        }
        with open(os.path.join(MODEL_DIR, "model_config.json"), "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2, ensure_ascii=False)

    def _training_done(self):
        self.training = False
        self.btn_train.config(state="normal", bg=COLORS["accent_green"])


# ══════════════════════════════════════════════════════════════════
#  PESTAÑA 3: RECONOCIMIENTO EN TIEMPO REAL
# ══════════════════════════════════════════════════════════════════

class RecognitionTab(ttk.Frame):
    def __init__(self, parent, status_bar):
        super().__init__(parent)
        self.status_bar = status_bar
        self.running = False
        self.models = {}          # grupo -> {"model", "scaler", "class_names", ...}
        self.mode = None          # grupo activo ("letras" | "palabras" | "general")
        self._mode_keys = []
        self.frame_buffer = deque(maxlen=FRAMES_BUFFER)
        self.prediction_history = deque(maxlen=5)
        self.sentence = []
        self.last_added_word = ""
        self._pending_word = None
        self._pending_frames = 0
        self._blocked_label = None
        self._unblock_frames = 0
        self._cooldown_until = 0.0
        self._speaking = False
        self._speech_done = queue.Queue()
        self._no_hand_frames = 0
        self._letras = set()

        self.columnconfigure(0, weight=3)
        self.columnconfigure(1, weight=2)
        self.rowconfigure(0, weight=1)

        # Panel izquierdo: cámara
        left = tk.Frame(self, bg=COLORS["bg_mid"])
        left.grid(row=0, column=0, sticky="nsew", padx=2, pady=2)

        tk.Label(left, text="Reconocimiento en Vivo", bg=COLORS["bg_mid"],
                 fg=COLORS["text"], font=("Segoe UI", 14, "bold")).pack(pady=(10, 5))

        self.camera_preview = CameraPreview(left, width=520, height=390)
        self.camera_preview.canvas.pack(padx=10)

        # Predicción grande
        self.pred_frame = tk.Frame(left, bg=COLORS["card"], relief="flat")
        self.pred_frame.pack(fill=tk.X, padx=20, pady=10)

        tk.Label(self.pred_frame, text="SEÑA DETECTADA", bg=COLORS["card"],
                 fg=COLORS["text_dim"], font=("Segoe UI", 9)).pack(pady=(8, 0))

        self.lbl_prediction = tk.Label(self.pred_frame, text="---", bg=COLORS["card"],
                                       fg=COLORS["accent"], font=("Segoe UI", 28, "bold"))
        self.lbl_prediction.pack()

        self.lbl_confidence = tk.Label(self.pred_frame, text="Confianza: 0.0%",
                                       bg=COLORS["card"], fg=COLORS["text"],
                                       font=("Segoe UI", 11))
        self.lbl_confidence.pack(pady=(0, 8))

        self.progress_conf = ttk.Progressbar(self.pred_frame, maximum=100, length=400)
        self.progress_conf.pack(padx=20, pady=(0, 10))

        # Panel derecho: controles (con scroll si la pantalla es baja)
        right_scroll = ScrollableFrame(self, bg=COLORS["bg_dark"])
        right_scroll.grid(row=0, column=1, sticky="nsew", padx=2, pady=2)
        right = right_scroll.inner

        tk.Label(right, text="Panel de Control", bg=COLORS["bg_dark"],
                 fg=COLORS["text"], font=("Segoe UI", 14, "bold")).pack(pady=(15, 10))

        ttk.Separator(right, orient="horizontal").pack(fill=tk.X, padx=20, pady=5)

        # Modo de reconocimiento (Letras / Palabras comunes)
        mode_frame = tk.Frame(right, bg=COLORS["bg_dark"])
        mode_frame.pack(fill=tk.X, padx=20, pady=(5, 0))

        tk.Label(mode_frame, text="Modo:", bg=COLORS["bg_dark"],
                 fg=COLORS["text"], font=("Segoe UI", 10, "bold")).pack(side=tk.LEFT)

        self.combo_mode = ttk.Combobox(mode_frame, state="readonly", values=[])
        self.combo_mode.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(10, 0))
        self.combo_mode.bind("<<ComboboxSelected>>", self._on_mode_change)

        # Oración construida con las señas detectadas
        sentence_frame = tk.Frame(right, bg=COLORS["card"], relief="flat")
        sentence_frame.pack(fill=tk.X, padx=20, pady=(0, 10))

        tk.Label(sentence_frame, text="ORACIÓN CONSTRUIDA", bg=COLORS["card"],
                 fg=COLORS["accent"], font=("Segoe UI", 11, "bold")).pack(pady=(10, 5))

        self.lbl_sentence = tk.Label(sentence_frame, text="---", bg=COLORS["card"],
                                     fg=COLORS["text"], font=("Segoe UI", 13, "bold"),
                                     justify="left")
        self.lbl_sentence.pack(padx=15, anchor="w", fill=tk.X)
        sentence_frame.bind("<Configure>", lambda e: self.lbl_sentence.config(wraplength=max(150, e.width - 30)))

        self.lbl_sentence_count = tk.Label(sentence_frame, text="0 palabras",
                                           bg=COLORS["card"], fg=COLORS["text_dim"],
                                           font=("Segoe UI", 9))
        self.lbl_sentence_count.pack(pady=(0, 5))

        # Botones de la oración: cuadricula 2x2 para que quepan los cuatro
        # en el panel derecho (es estrecho) sin recortar los textos.
        sentence_btns = tk.Frame(sentence_frame, bg=COLORS["card"])
        sentence_btns.pack(fill=tk.X, padx=15, pady=(5, 10))
        sentence_btns.columnconfigure(0, weight=1)
        sentence_btns.columnconfigure(1, weight=1)

        tk.Button(sentence_btns, text="Borrar Última", font=("Segoe UI", 9),
                  bg=COLORS["bg_light"], fg=COLORS["text"], relief="flat", cursor="hand2",
                  command=self._undo_word, padx=10, pady=4).grid(
                      row=0, column=0, sticky="ew", padx=(0, 3), pady=2)

        tk.Button(sentence_btns, text="Espacio", font=("Segoe UI", 9),
                  bg=COLORS["bg_light"], fg=COLORS["text"], relief="flat", cursor="hand2",
                  command=self._add_space, padx=10, pady=4).grid(
                      row=0, column=1, sticky="ew", padx=(3, 0), pady=2)

        tk.Button(sentence_btns, text="Limpiar", font=("Segoe UI", 9),
                  bg=COLORS["bg_light"], fg=COLORS["text"], relief="flat", cursor="hand2",
                  command=self._clear_sentence, padx=10, pady=4).grid(
                      row=1, column=0, sticky="ew", padx=(0, 3), pady=2)

        self.btn_speak = tk.Button(sentence_btns, text="Hablar Oración",
                                   font=("Segoe UI", 9, "bold"),
                                   bg=COLORS["accent_green"], fg=COLORS["text"],
                                   relief="flat", cursor="hand2",
                                   command=self._speak_sentence, padx=10, pady=4)
        self.btn_speak.grid(row=1, column=1, sticky="ew", padx=(3, 0), pady=2)

        if _tts is None or not _tts.is_available():
            self.btn_speak.config(state="disabled", bg=COLORS["bg_light"],
                                  text="Voz no disponible")

        # Estado del modelo
        self.model_frame = tk.Frame(right, bg=COLORS["card"], relief="flat")
        self.model_frame.pack(fill=tk.X, padx=20, pady=10)

        tk.Label(self.model_frame, text="Modelo Cargado", bg=COLORS["card"],
                 fg=COLORS["accent"], font=("Segoe UI", 11, "bold")).pack(pady=(10, 5))

        self.lbl_model_info = tk.Label(self.model_frame, text="No cargado",
                                       bg=COLORS["card"], fg=COLORS["text_dim"],
                                       font=("Consolas", 10), justify="left")
        self.lbl_model_info.pack(padx=15, pady=(0, 10), anchor="w")

        # Botones de accion (fijos abajo, siempre visibles)
        btn_frame = tk.Frame(right_scroll.bottom, bg=COLORS["bg_dark"])
        btn_frame.pack(fill=tk.X, padx=20, pady=10)

        self.btn_load = tk.Button(btn_frame, text="Cargar Modelo",
                                  font=("Segoe UI", 10, "bold"), bg=COLORS["accent_blue"],
                                  fg=COLORS["text"], relief="flat", cursor="hand2",
                                  command=self.load_model, padx=15, pady=8)
        self.btn_load.pack(fill=tk.X, pady=(0, 10))

        self.btn_toggle = tk.Button(btn_frame, text="Iniciar Reconocimiento",
                                    font=("Segoe UI", 10, "bold"), bg=COLORS["accent_green"],
                                    fg=COLORS["text"], relief="flat", cursor="hand2",
                                    command=self.toggle_recognition, padx=15, pady=8,
                                    state="disabled")
        self.btn_toggle.pack(fill=tk.X, pady=(0, 10))

        # Clases disponibles separadas en dos secciones
        tk.Label(right, text="Clases:", bg=COLORS["bg_dark"],
                 fg=COLORS["text"], font=("Segoe UI", 10, "bold")).pack(anchor="w", padx=20, pady=(5, 2))

        self.lbl_classes_letters = tk.Label(right, text="LETRAS: ---", bg=COLORS["bg_dark"],
                                            fg=COLORS["accent"], font=("Consolas", 10),
                                            justify="left", wraplength=250)
        self.lbl_classes_letters.pack(anchor="w", padx=20)

        self.lbl_classes_words = tk.Label(right, text="PALABRAS COMUNES: ---",
                                          bg=COLORS["bg_dark"], fg=COLORS["success"],
                                          font=("Consolas", 10), justify="left", wraplength=250)
        self.lbl_classes_words.pack(anchor="w", padx=20)

        self.lbl_classes_numbers = tk.Label(right, text="NÚMEROS: ---",
                                            bg=COLORS["bg_dark"], fg=COLORS["warning"],
                                            font=("Consolas", 10), justify="left", wraplength=250)
        self.lbl_classes_numbers.pack(anchor="w", padx=20)

        # FPS
        self.lbl_fps = tk.Label(right, text="FPS: --", bg=COLORS["bg_dark"],
                                fg=COLORS["text_dim"], font=("Consolas", 10))
        self.lbl_fps.pack(pady=10)

        self.load_model()

    def load_model(self):
        config_path = os.path.join(MODEL_DIR, "model_config.json")
        if not os.path.exists(config_path):
            self.lbl_model_info.config(text="No se encontró modelo.\nEntrena uno primero.")
            self.status_bar.set_status("No hay modelo entrenado.")
            return

        try:
            from joblib import load

            with open(config_path, encoding="utf-8") as f:
                config = json.load(f)

            self.models = {}
            all_class_names = []
            grupos = config.get("grupos")

            if grupos:
                for group, info in grupos.items():
                    name = info["model_name"]
                    try:
                        model = load(os.path.join(MODEL_DIR, f"{group}_{name}.joblib"))
                        scaler = load(os.path.join(MODEL_DIR, f"{group}_scaler.joblib"))
                    except Exception:
                        continue
                    self.models[group] = {
                        "model": model,
                        "scaler": scaler,
                        "class_names": info.get("class_names", []),
                        "accuracy": info.get("test_accuracy", 0.0),
                        "model_name": name,
                        "feature_mode": info.get(
                            "feature_mode",
                            "estatico" if group in (GROUP_LETTERS, GROUP_NUMBERS) else "secuencia",
                        ),
                    }
                    all_class_names.extend(info.get("class_names", []))
            else:
                # Compatibilidad con el formato antiguo (un solo modelo).
                name = config["model_name"]
                model = load(os.path.join(MODEL_DIR, f"{name}.joblib"))
                scaler = load(os.path.join(MODEL_DIR, "scaler.joblib"))
                class_names = config.get("class_names", [])
                self.models["general"] = {
                    "model": model,
                    "scaler": scaler,
                    "class_names": class_names,
                    "accuracy": config.get("test_accuracy", 0.0),
                    "model_name": name,
                    "feature_mode": "secuencia",
                }
                all_class_names.extend(class_names)

            if not self.models:
                self.lbl_model_info.config(text="No se pudieron cargar los modelos.")
                self.status_bar.set_status("Error: no se cargaron modelos.")
                return

            self._refresh_mode_selector()
            self._update_class_sections(all_class_names)

            self.btn_toggle.config(state="normal")
            letters, _words, numbers = split_all_groups(all_class_names)
            self._letras = set(letters)
            self._numeros = set(numbers)
            self.status_bar.set_status("Modelos cargados. Listo para reconocer.")

        except Exception as e:
            self.lbl_model_info.config(text=f"Error al cargar:\n{str(e)[:50]}")
            self.status_bar.set_status(f"Error cargando modelo: {str(e)}")

    def _refresh_mode_selector(self):
        """Rellena el selector de modo con los grupos/modelos disponibles."""
        order = [GROUP_LETTERS, GROUP_WORDS, GROUP_NUMBERS, "general"]
        self._mode_keys = [k for k in order if k in self.models]
        values = [group_label(k) if k in (GROUP_LETTERS, GROUP_WORDS, GROUP_NUMBERS) else "General"
                  for k in self._mode_keys]
        self.combo_mode.config(values=values)
        if self._mode_keys:
            idx = 0
            self.mode = self._mode_keys[idx]
            self.combo_mode.current(idx)
            self._update_model_info()
        else:
            self.mode = None

    def _update_model_info(self):
        data = self.models.get(self.mode)
        if not data:
            self.lbl_model_info.config(text="No cargado")
            return
        info = f"{group_label(self.mode) if self.mode in (GROUP_LETTERS, GROUP_WORDS, GROUP_NUMBERS) else 'General'}\n"
        info += f"Modelo: {data['model_name'].upper()}\n"
        info += f"Clases: {len(data['class_names'])}\n"
        info += f"Accuracy: {data['accuracy']*100:.1f}%"
        self.lbl_model_info.config(text=info)
        self.status_bar.set_model(
            f"{data['model_name'].upper()} ({data['accuracy']*100:.1f}%)")

    def _es_letra(self, label):
        return (
            label in getattr(self, "_letras", set())
            or label in getattr(self, "_numeros", set())
            or (
                not getattr(self, "_letras", set())
                and not getattr(self, "_numeros", set())
                and isinstance(label, str)
                and len(label) == 1
            )
        )

    def _update_class_sections(self, all_class_names):
        letters, words, numbers = split_all_groups(all_class_names)
        self.lbl_classes_letters.config(
            text="LETRAS: " + ("  ".join(letters) if letters else "---"))
        self.lbl_classes_words.config(
            text="PALABRAS COMUNES: " + ("  ".join(words) if words else "---"))
        self.lbl_classes_numbers.config(
            text="NÚMEROS: " + ("  ".join(numbers) if numbers else "---"))

    def _on_mode_change(self, _event=None):
        idx = self.combo_mode.current()
        if idx < 0 or idx >= len(self._mode_keys):
            return
        self.mode = self._mode_keys[idx]
        self.frame_buffer.clear()
        self.prediction_history.clear()
        self._no_hand_frames = 0
        self._pending_word = None
        self._pending_frames = 0
        self._blocked_label = None
        self._unblock_frames = 0
        self._cooldown_until = 0.0
        self._update_model_info()
        self.status_bar.set_status(f"Modo: {self.combo_mode.get()}")

    def toggle_recognition(self):
        if self.running:
            self.running = False
            self.camera_preview.stop()
            self.btn_toggle.config(text="Iniciar Reconocimiento", bg=COLORS["accent_green"])
            self._blocked_label = None
            self._unblock_frames = 0
            self.status_bar.set_camera("Desconectada")
            self.lbl_prediction.config(text="---")
            self.lbl_confidence.config(text="Confianza: 0.0%")
            self.progress_conf["value"] = 0
        else:
            if not self.models or self.mode not in self.models:
                messagebox.showwarning("Aviso", "Carga un modelo primero.")
                return
            if not self.camera_preview.start():
                messagebox.showerror(
                    "Cámara no disponible",
                    f"No se pudo abrir la cámara con índice {CAMERA['index']}.\n\n"
                    "Selecciona otra cámara en el selector de la barra superior.")
                return
            self.running = True
            self.frame_buffer.clear()
            self.prediction_history.clear()
            self._no_hand_frames = 0
            self._pending_word = None
            self._pending_frames = 0
            self._blocked_label = None
            self._unblock_frames = 0
            self._cooldown_until = 0.0
            self.btn_toggle.config(text="Detener Reconocimiento", bg=COLORS["error"])
            self.status_bar.set_camera("Conectada")
            self._predict_loop()

    def _predict_loop(self):
        if not self.running:
            return

        # Durante el cooldown "cambia de mano" el video sigue fluyendo:
        # se procesa la camara y se muestra la prediccion, pero no se agrega
        # palabra a la oracion (evita que el video se congele).
        cooldown_active = time.time() < self._cooldown_until
        if cooldown_active:
            remaining = self._cooldown_until - time.time()
            self.lbl_confidence.config(text=f"Cambia de mano... {remaining:.1f} s")
            self.progress_conf["value"] = 0
            self.status_bar.set_status(
                f"Intervalo para cambiar de mano: {remaining:.1f} s")
        else:
            if getattr(self, "_cooldown_active", False):
                self._cooldown_active = False
        self._cooldown_active = cooldown_active

        lm_raw = self.camera_preview.extract_landmarks()
        if lm_raw is not None and self.camera_preview.is_hand_detected():
            try:
                self.frame_buffer.append(construir_frame_desde_raw(lm_raw))
                self._no_hand_frames = 0
            except ValueError:
                pass
        else:
            # Sin mano: tras unos frames se reinicia la deteccion para no
            # seguir prediciendo con el buffer viejo.
            self._no_hand_frames += 1
            if self._no_hand_frames >= NO_HAND_RESET_FRAMES and self._has_detection_state():
                self._auto_reset_detection()

        data = self.models.get(self.mode)
        features = None
        if data is not None and data.get("feature_mode") == "estatico":
            if lm_raw is not None and self.camera_preview.is_hand_detected():
                from patch_utils import vector_letra_desde_raw
                hand_features = vector_letra_desde_raw(lm_raw)
                if hand_features is not None:
                    features = hand_features.reshape(1, -1)
        elif data is not None and len(self.frame_buffer) >= FRAMES_BUFFER:
            features = secuencia_a_vector(
                list(self.frame_buffer), T=SEQUENCE_LEN).reshape(1, -1)

        if features is not None:
            model = data["model"]
            scaler = data["scaler"]
            class_names = data["class_names"]

            expected = getattr(scaler, "n_features_in_", features.shape[1])
            if features.shape[1] != expected:
                self._warn_feature_mismatch(features.shape[1], expected)
                features_scaled = None
            else:
                features_scaled = scaler.transform(features)

            if features_scaled is None:
                self.after(30, self._predict_loop)
                return

            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(features_scaled)[0]
                class_idx = np.argmax(proba)
                confidence = proba[class_idx]
            else:
                class_idx = model.predict(features_scaled)[0]
                confidence = 1.0

            if confidence >= CONFIDENCE_THRESHOLD:
                label = class_names[class_idx]
                self.prediction_history.append(label)

                counts = {}
                for p in self.prediction_history:
                    counts[p] = counts.get(p, 0) + 1
                most_common = max(counts, key=counts.get)

                if counts[most_common] >= len(self.prediction_history) * 0.6:
                    color = COLORS["success"] if confidence > 0.8 else COLORS["warning"]
                    self.lbl_prediction.config(text=most_common.upper(), fg=color)
                    self.lbl_confidence.config(text=f"Confianza: {confidence*100:.1f}%")
                    self.progress_conf["value"] = confidence * 100
                    if not cooldown_active:
                        self._sentence_tick(most_common)
                else:
                    if not cooldown_active:
                        self._sentence_tick(None)
                    self.lbl_prediction.config(text="---", fg=COLORS["accent"])
                    self.lbl_confidence.config(text=f"Confianza: {confidence*100:.1f}%")
                    self.progress_conf["value"] = confidence * 100
            else:
                if not cooldown_active:
                    self._sentence_tick(None)
                self.lbl_prediction.config(text="---", fg=COLORS["accent"])
                self.lbl_confidence.config(text=f"Confianza: {confidence*100:.1f}%")
                self.progress_conf["value"] = confidence * 100

        self.after(50, self._predict_loop)

    def _warn_feature_mismatch(self, got, expected):
        """Avisa (una sola vez) si el detector y el modelo usan distinto formato."""
        if getattr(self, "_mismatch_warned", False):
            return
        self._mismatch_warned = True
        self.status_bar.set_status(
            f"Modelo incompatible: espera {expected} features y el detector entrega {got}. "
            "Reentrena el modelo con el nuevo formato (pose+cara+mano).")
        self.lbl_prediction.config(text="REENTRENAR", fg=COLORS["warning"])
        self.lbl_confidence.config(text=f"Modelo {expected} vs detector {got}")

    def _has_detection_state(self):
        """Indica si queda algo del estado de deteccion actual por limpiar."""
        return bool(self.frame_buffer or self.prediction_history or self._pending_word)

    def _auto_reset_detection(self):
        """Limpia la deteccion al perder la mano. La oracion se conserva."""
        self.frame_buffer.clear()
        self.prediction_history.clear()
        self._pending_word = None
        self._pending_frames = 0
        self.last_added_word = ""
        self.lbl_prediction.config(text="---", fg=COLORS["accent"])
        self.lbl_confidence.config(text="Confianza: 0.0%")
        self.progress_conf["value"] = 0
        self.status_bar.set_status("Mano fuera de cuadro. Detección reiniciada.")

    def _release_block(self):
        self._blocked_label = None
        self._unblock_frames = 0

    def _sentence_tick(self, label):
        if label is None:
            self._pending_word = None
            self._pending_frames = 0
            self._unblock_frames = 0
            return
        if getattr(self, "_blocked_label", None) is not None:
            if label == self._blocked_label:
                self._unblock_frames = 0
            else:
                self._unblock_frames += 1
                if self._unblock_frames >= UNBLOCK_STABLE_FRAMES:
                    self._release_block()
            if self._blocked_label is not None:
                self._pending_word = None
                self._pending_frames = 0
                return
        if label == self.last_added_word:
            self._pending_word = None
            self._pending_frames = 0
            return
        if self._pending_word == label:
            self._pending_frames += 1
            if self._pending_frames >= SENTENCE_STABLE_FRAMES:
                self.sentence.append(label)
                self.last_added_word = label
                self._pending_word = None
                self._pending_frames = 0
                self._cooldown_until = time.time() + SENTENCE_COOLDOWN_SECONDS
                self.frame_buffer.clear()
                self.prediction_history.clear()
                self._update_sentence_ui()
                self.status_bar.set_status(f"Seña agregada a la oración: {label}")
        else:
            self._pending_word = label
            self._pending_frames = 1

    def _update_sentence_ui(self):
        texto = formar_texto(self.sentence, self._es_letra)
        self.lbl_sentence.config(text=texto if texto else "---")
        self.lbl_sentence_count.config(
            text=f"{len(agrupar_palabras(self.sentence, self._es_letra))} palabras")

    def _add_space(self):
        if self.sentence and self.sentence[-1] != ESPACIO:
            self.sentence.append(ESPACIO)
            self._update_sentence_ui()
            self.status_bar.set_status("Espacio agregado: la siguiente letra empieza otra palabra.")

    def _undo_word(self):
        if not self.sentence:
            return
        borrada = self.sentence.pop()
        if borrada != ESPACIO:
            self._blocked_label = borrada
            self._unblock_frames = 0
        self.last_added_word = ""
        self._pending_word = None
        self._pending_frames = 0
        self.frame_buffer.clear()
        self.prediction_history.clear()
        self._update_sentence_ui()
        if borrada == ESPACIO:
            self.status_bar.set_status("Espacio eliminado.")
        else:
            self.status_bar.set_status(
                f"'{borrada}' eliminada. No se repetirá hasta detectar otra seña.")

    def _clear_sentence(self):
        self.sentence.clear()
        self.last_added_word = ""
        self._pending_word = None
        self._pending_frames = 0
        self._release_block()
        self._update_sentence_ui()
        self.status_bar.set_status("Oración limpiada.")

    def _speak_sentence(self):
        """Lee en voz alta la oración construida con las señas detectadas."""
        if _tts is None or not _tts.is_available():
            messagebox.showwarning("Voz no disponible",
                                   "No hay motor de texto a voz instalado.\n"
                                   "Instala pyttsx3 y una voz del sistema:\n"
                                   "  pip install pyttsx3")
            return

        if not self.sentence:
            messagebox.showinfo("Oración vacía",
                                "Agrega señas primero para poder leer la oración.")
            self.status_bar.set_status("No hay oración que leer.")
            return

        texto = formar_texto(self.sentence, self._es_letra, para_voz=True)
        if not texto.strip():
            self.status_bar.set_status("No hay oración que leer.")
            return
        self.btn_speak.config(state="disabled", text="Leyendo...")
        self.status_bar.set_status(f"Reproduciendo: {texto}")
        self.update_idletasks()
        queued = _tts.speak(texto, on_done=lambda ok: self._speech_done.put(ok))
        if not queued:
            self.btn_speak.config(state="normal", text="Hablar Oración")
            self.status_bar.set_status(
                "No se pudo iniciar la voz. Revisa la salida de audio de Windows.")
            return
        self._speaking = True
        self._poll_speech()

    def _poll_speech(self):
        """Drena desde el hilo de Tk las finalizaciones de voz del worker TTS."""
        if not self._speaking:
            return
        try:
            success = self._speech_done.get_nowait()
        except queue.Empty:
            self.after(100, self._poll_speech)
            return
        self._speaking = False
        if self.btn_speak.winfo_exists():
            self.btn_speak.config(state="normal", text="Hablar Oración")
            if success:
                self.status_bar.set_status("Oración reproducida.")
            else:
                self.status_bar.set_status(
                    "No se pudo reproducir el audio. Revisa la salida de voz de Windows.")


# ══════════════════════════════════════════════════════════════════
#  PESTAÑA 4: VERIFICAR ENTORNO
# ══════════════════════════════════════════════════════════════════

class SignsGuideTab(ttk.Frame):
    """Muestra que señas tiene el proyecto y como hacer cada una."""

    def __init__(self, parent, status_bar):
        super().__init__(parent)
        self.status_bar = status_bar
        self.guide = {}
        self.req = {}
        self.model_signs = []
        self.capture_callback = None
        self._studio_process = None

        self.columnconfigure(0, weight=2)
        self.columnconfigure(1, weight=3)
        self.rowconfigure(1, weight=1)

        # ── Cabecera ──
        header = tk.Frame(self, bg=COLORS["bg_dark"])
        header.grid(row=0, column=0, columnspan=2, sticky="ew", padx=2, pady=(6, 0))

        tk.Label(header, text="Guía de Señas", bg=COLORS["bg_dark"],
                 fg=COLORS["text"], font=("Segoe UI", 14, "bold")).pack(side=tk.LEFT, padx=15)

        self.lbl_summary = tk.Label(header, text="", bg=COLORS["bg_dark"],
                                    fg=COLORS["text_dim"], font=("Segoe UI", 10))
        self.lbl_summary.pack(side=tk.LEFT, padx=5)

        tk.Button(header, text="Actualizar", font=("Segoe UI", 9),
                  bg=COLORS["bg_light"], fg=COLORS["text"], relief="flat",
                  cursor="hand2", command=self.refresh).pack(side=tk.RIGHT, padx=15, pady=8)
        tk.Button(header, text="Crear / editar SVG", font=("Segoe UI", 9, "bold"),
                  bg=COLORS["accent_blue"], fg=COLORS["text"], relief="flat",
                  cursor="hand2", command=self._open_hand_studio).pack(
                      side=tk.RIGHT, padx=4, pady=8)

        # ── Lista de señas ──
        left = tk.Frame(self, bg=COLORS["bg_mid"])
        left.grid(row=1, column=0, sticky="nsew", padx=(2, 0), pady=2)

        tk.Label(left, text="Señas del proyecto", bg=COLORS["bg_mid"],
                 fg=COLORS["text_dim"], font=("Segoe UI", 9, "bold")).pack(anchor="w", padx=12, pady=(10, 4))

        cols = ("estado", "muestras")
        self.tree = ttk.Treeview(left, columns=cols, show="tree headings",
                                 selectmode="browse", height=12)
        self.tree.heading("#0", text="Seña", anchor="w")
        self.tree.heading("estado", text="Estado", anchor="center")
        self.tree.heading("muestras", text="Muestras", anchor="center")
        self.tree.column("#0", width=130, minwidth=100, stretch=False)
        self.tree.column("estado", width=110, minwidth=90, stretch=False, anchor="center")
        self.tree.column("muestras", width=70, minwidth=60, stretch=False, anchor="center")
        self._style_tree()

        tree_scroll = ttk.Scrollbar(left, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=tree_scroll.set)

        holder = tk.Frame(left, bg=COLORS["bg_mid"])
        holder.pack(fill=tk.BOTH, expand=True, padx=12, pady=(0, 10))
        tree_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.tree.bind("<<TreeviewSelect>>", self._on_select)

        # ── Detalle ──
        right = tk.Frame(self, bg=COLORS["bg_dark"])
        right.grid(row=1, column=1, sticky="nsew", padx=2, pady=2)
        right.columnconfigure(0, weight=1)
        right.rowconfigure(1, weight=1)

        # Vista previa SVG de la seña
        self.svg_frame = tk.Frame(right, bg=COLORS["card"], highlightbackground=COLORS["border"],
                                  highlightthickness=1)
        self.svg_frame.grid(row=0, column=0, sticky="ew", padx=12, pady=(10, 5))
        self.svg_frame.configure(height=210)
        self.svg_frame.grid_propagate(False)

        self.lbl_svg_title = tk.Label(self.svg_frame, text="", bg=COLORS["card"],
                                      fg=COLORS["accent"], font=("Segoe UI", 10, "bold"))
        self.lbl_svg_title.pack(pady=(8, 2))

        self.canvas_svg = tk.Canvas(self.svg_frame, bg=COLORS["card"], highlightthickness=0,
                                    width=200, height=150)
        self.canvas_svg.pack(padx=10, pady=(0, 4))

        self.lbl_svg_note = tk.Label(self.svg_frame, text="", bg=COLORS["card"],
                                     fg=COLORS["text_dim"], font=("Segoe UI", 8))
        self.lbl_svg_note.pack(pady=(0, 8))

        detail = tk.Frame(right, bg=COLORS["bg_dark"])
        detail.grid(row=1, column=0, sticky="nsew", padx=12, pady=(0, 10))

        scroll = ttk.Scrollbar(detail, orient="vertical")
        self.txt_detail = tk.Text(detail, bg=COLORS["card"], fg=COLORS["text"],
                                  font=("Segoe UI", 10), relief="flat", bd=0,
                                  wrap="word", padx=14, pady=12, spacing1=2, spacing3=4,
                                  yscrollcommand=scroll.set, state="disabled")
        scroll.configure(command=self.txt_detail.yview)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.txt_detail.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.txt_detail.tag_configure("titulo", font=("Segoe UI", 17, "bold"),
                                      foreground=COLORS["accent"], spacing3=8)
        self.txt_detail.tag_configure("estado_ok", font=("Segoe UI", 9, "bold"),
                                      foreground=COLORS["success"])
        self.txt_detail.tag_configure("estado_warn", font=("Segoe UI", 9, "bold"),
                                      foreground=COLORS["warning"])
        self.txt_detail.tag_configure("seccion", font=("Segoe UI", 10, "bold"),
                                      foreground=COLORS["accent_yellow"], spacing1=10)
        self.txt_detail.tag_configure("desc", foreground=COLORS["text"], spacing3=6)
        self.txt_detail.tag_configure("paso", foreground=COLORS["text"],
                                      lmargin1=18, lmargin2=18)
        self.txt_detail.tag_configure("consejo", foreground=COLORS["accent_green"],
                                      lmargin1=12, lmargin2=12, spacing1=8)
        self.txt_detail.tag_configure("vacio", foreground=COLORS["text_dim"])

        # ── Botones de accion ──
        actions = tk.Frame(right, bg=COLORS["bg_dark"])
        actions.grid(row=2, column=0, sticky="ew", padx=12, pady=(0, 12))

        self.btn_speak_sign = tk.Button(actions, text="Hablar nombre",
                                        font=("Segoe UI", 10), bg=COLORS["bg_light"],
                                        fg=COLORS["text"], relief="flat", cursor="hand2",
                                        command=self._speak_selected, padx=10, pady=6)
        self.btn_speak_sign.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 4))

        self.btn_capture_sign = tk.Button(actions, text="Ir a capturar",
                                          font=("Segoe UI", 10, "bold"),
                                          bg=COLORS["accent_blue"], fg=COLORS["text"],
                                          relief="flat", cursor="hand2",
                                          command=self._go_to_capture, padx=10, pady=6)
        self.btn_capture_sign.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(4, 0))

        if _tts is None or not _tts.is_available():
            self.btn_speak_sign.config(state="disabled", text="Voz no disponible")

        self.refresh()

    def _style_tree(self):
        """Adapta el Treeview al tema oscuro de la aplicacion."""
        style = ttk.Style()
        style.configure("Signas.Treeview", background=COLORS["input_bg"],
                        fieldbackground=COLORS["input_bg"],
                        foreground=COLORS["text"], rowheight=26,
                        borderwidth=0, font=("Segoe UI", 10))
        style.map("Signas.Treeview",
                  background=[("selected", COLORS["accent_blue"])],
                  foreground=[("selected", COLORS["text"])])
        style.configure("Signas.Treeview.Heading", background=COLORS["bg_light"],
                        foreground=COLORS["text"], font=("Segoe UI", 9, "bold"),
                        relief="flat", borderwidth=0)
        style.map("Signas.Treeview.Heading",
                  background=[("active", COLORS["accent"])])
        self.tree.configure(style="Signas.Treeview")
        self.tree.tag_configure("estado_ok", foreground=COLORS["success"])
        self.tree.tag_configure("estado_warn", foreground=COLORS["warning"])
        self.tree.tag_configure("estado_none", foreground=COLORS["text_dim"])

    # ── Carga de datos ──

    def _load_guide(self):
        path = os.path.join(BASE_DIR, "signs_guide.json")
        if not os.path.exists(path):
            return {}, {}
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            return data.get("signos", {}) or {}, data.get("requisitos", {}) or {}
        except Exception as e:
            self.status_bar.set_status(f"Error en signs_guide.json: {str(e)[:40]}")
            return {}, {}

    def _load_model_signs(self):
        config_path = os.path.join(MODEL_DIR, "model_config.json")
        if not os.path.exists(config_path):
            return []
        try:
            with open(config_path, encoding="utf-8") as f:
                config = json.load(f)
        except Exception:
            return []
        grupos = config.get("grupos")
        if grupos:
            names = []
            for info in grupos.values():
                names.extend(info.get("class_names", []))
            return names
        return config.get("class_names", []) or []

    def _count_samples(self, sign):
        sign_dir = os.path.join(DATA_DIR, sign)
        if not os.path.isdir(sign_dir):
            return 0
        return len([d for d in os.listdir(sign_dir) if os.path.isdir(os.path.join(sign_dir, d))])

    def _existing_signs(self):
        if not os.path.exists(DATA_DIR):
            return []
        return sorted(cls for cls in os.listdir(DATA_DIR)
                      if os.path.isdir(os.path.join(DATA_DIR, cls)))

    # ── Refresco de la lista ──

    def refresh(self):
        selected = self.tree.selection()
        selected_sign = selected[0] if selected else None
        self.guide, self.req = self._load_guide()
        self.model_signs = self._load_model_signs()

        min_samples = self.req.get("muestras_minimas", 30)

        for item in self.tree.get_children():
            self.tree.delete(item)

        signs = self._existing_signs()
        for sign in signs:
            samples = self._count_samples(sign)
            if sign in self.model_signs:
                estado, tag = "En el modelo", "estado_ok"
            elif samples < min_samples:
                estado, tag = "Pocos datos", "estado_warn"
            else:
                estado, tag = "Falta entrenar", "estado_warn"
            self.tree.insert("", tk.END, iid=sign, text=sign,
                             values=(estado, samples), tags=(tag,))

        # Señas documentadas que aún no tienen datos capturados
        for sign in sorted(self.guide):
            if sign not in signs:
                self.tree.insert("", tk.END, iid=sign, text=sign,
                                 values=("Sin datos", 0), tags=("estado_none",))

        total = len(signs)
        listas = sum(1 for s in signs if s in self.model_signs)
        if not self.model_signs:
            self.lbl_summary.config(text="  Sin modelo entrenado")
        else:
            self.lbl_summary.config(
                text=f"  {total} con datos  |  {listas} en el modelo  |  "
                     f"{len(self.guide)} documentadas")

        available_signs = self.tree.get_children()
        if available_signs:
            if selected_sign not in available_signs:
                selected_sign = signs[0] if signs else available_signs[0]
            self.tree.selection_set(selected_sign)
            self.tree.focus(selected_sign)
            self._on_select()
        else:
            self._show_overview()

        self.status_bar.set_status("Guía de señas actualizada.")

    # ── Detalle de la seña seleccionada ──

    def _on_select(self, _event=None):
        sel = self.tree.selection()
        if not sel:
            return
        sign = sel[0]
        info = self.guide.get(sign)
        samples = self._count_samples(sign)
        en_modelo = sign in self.model_signs

        # Limpiar preview SVG previo
        self.canvas_svg.delete("all")
        self.lbl_svg_title.config(text="")
        self.lbl_svg_note.config(text="")

        self._clear()
        self._write(f"{info['titulo'] if info else sign.upper()}\n", "titulo")

        if sign not in self.guide:
            self._write("Esta seña todavía no tiene guía escrita.\n", "vacio")
            self._write(f"Edita signs_guide.json y agrega una entrada "
                        f"para \"{sign}\" con su descripción y pasos.\n\n", "vacio")
        if en_modelo:
            self._write("En el modelo actual  ", "estado_ok")
        else:
            self._write("FALTA ENTRENAR EL MODELO para reconocerla  ", "estado_warn")
        self._write(f"  |  {samples} muestras capturadas\n\n",
                    "estado_ok" if en_modelo else "estado_warn")

        if info:
            self._write("QUÉ ES\n", "seccion")
            self._write(info.get("descripcion", "") + "\n\n", "desc")

            self._write("CÓMO HACERLA\n", "seccion")
            for i, paso in enumerate(info.get("pasos", []), 1):
                self._write(f"{i}.  {paso}\n", "paso")

            consejo = info.get("consejo")
            if consejo:
                self._write("CONSEJO\n", "seccion")
                self._write(consejo + "\n", "consejo")

        frames = self.req.get("frames_por_muestra", 30)
        minimo = self.req.get("muestras_minimas", 30)
        self._write("ESTADO DE LOS DATOS\n", "seccion")
        self._write(f"Muestras guardadas: {samples}\n", "desc")
        self._write(f"Frames por muestra: {frames}\n", "desc")
        self._write(f"Mínimo recomendado: {minimo} muestras\n", "desc")
        if not en_modelo:
            self._write("\nUsa 'Ir a capturar' para completar esta seña, "
                        "y después entrena un modelo nuevo.\n", "consejo")

        # Mostrar SVG de la seña si existe
        svg_path = info.get("svg") if info else None
        titulo = info.get("titulo", sign.upper()) if info else sign.upper()
        self._render_svg(svg_path, titulo)

    def _show_overview(self):
        self._clear()
        self._write("Aún no hay señas capturadas.\n", "titulo")
        self._write("Ve a la pestaña 'Captura de Datos' y registra la primera "
                    "seña. Mientras tanto, aquí tienes el procedimiento general.\n\n", "desc")
        self._show_general_steps()

    def _show_general_steps(self):
        path = os.path.join(BASE_DIR, "signs_guide.json")
        pasos, consejo = [], ""
        if os.path.exists(path):
            try:
                with open(path, encoding="utf-8") as f:
                    data = json.load(f)
                pasos = data.get("general", {}).get("pasos", [])
                consejo = data.get("general", {}).get("consejo", "")
            except Exception:
                pass

        if pasos:
            self._write("CÓMO REGISTRAR UNA SEÑA NUEVA\n", "seccion")
            for i, paso in enumerate(pasos, 1):
                self._write(f"{i}.  {paso}\n", "paso")
        if consejo:
            self._write("CONSEJO\n", "seccion")
            self._write(consejo + "\n", "consejo")

    # ── Escritura en el panel de detalle ──

    def _write(self, text, tag=None):
        self.txt_detail.config(state="normal")
        if tag:
            self.txt_detail.insert(tk.END, text, tag)
        else:
            self.txt_detail.insert(tk.END, text)
        self.txt_detail.config(state="disabled")
        self.txt_detail.see("1.0")

    def _clear(self):
        self.txt_detail.config(state="normal")
        self.txt_detail.delete("1.0", tk.END)
        self.txt_detail.config(state="disabled")

    # ── Visualizador de SVG (sin dependencias externas) ──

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

    # ── Acciones ──

    def _speak_selected(self):
        sel = self.tree.selection()
        if not sel:
            return
        sign = sel[0]
        if _tts is None or not _tts.is_available():
            messagebox.showinfo("Voz no disponible",
                                "Instala pyttsx3 para usar la voz:\n"
                                "  pip install pyttsx3")
            return
        info = self.guide.get(sign)
        texto = info["titulo"] if info else sign
        _tts.speak(texto)
        self.status_bar.set_status(f"Diciendo: {texto}")

    def _go_to_capture(self):
        sel = self.tree.selection()
        sign = sel[0] if sel else ""
        if self.capture_callback:
            self.capture_callback(sign)
            self.status_bar.set_status(f"Listo para capturar '{sign}'.")

    def _open_hand_studio(self):
        if self._studio_process and self._studio_process.poll() is None:
            messagebox.showinfo("Hand Studio", "El editor de SVG ya está abierto.")
            return

        sel = self.tree.selection()
        if not sel:
            messagebox.showinfo("Hand Studio", "Selecciona una seña de la guía primero.")
            return
        sign = sel[0]
        if sign not in self.guide:
            messagebox.showwarning("Hand Studio", "La seña seleccionada no tiene una entrada en la guía.")
            return
        if not sign or sign in (".", "..") or any(sep in sign for sep in ("/", "\\")):
            messagebox.showerror("Hand Studio", "El nombre de la seña no es válido para crear un SVG.")
            return

        studio_dir = os.path.join(BASE_DIR, "hand_studio_signbridge", "hand_studio")
        editor_path = os.path.join(studio_dir, "hand_editor.py")
        poses_path = os.path.join(studio_dir, "poses.json")
        guide_path = os.path.join(BASE_DIR, "signs_guide.json")
        svg_dir = os.path.join(BASE_DIR, "assets", "svgs")
        if not os.path.isfile(editor_path) or not os.path.isfile(poses_path):
            messagebox.showerror("Hand Studio", "No se encontraron los archivos del editor de manos.")
            return

        try:
            os.makedirs(svg_dir, exist_ok=True)
            self._studio_process = subprocess.Popen(
                [sys.executable, editor_path, poses_path, sign, svg_dir, guide_path],
                cwd=studio_dir,
            )
        except OSError as exc:
            self._studio_process = None
            messagebox.showerror("Hand Studio", "No se pudo iniciar el editor:\n%s" % exc)
            return

        self.status_bar.set_status("Hand Studio abierto para crear el SVG de '%s'." % sign)
        self.after(500, self._poll_hand_studio)

    def _poll_hand_studio(self):
        process = self._studio_process
        if process is None:
            return
        if process.poll() is None:
            self.after(500, self._poll_hand_studio)
            return

        self._studio_process = None
        if process.returncode:
            messagebox.showerror(
                "Hand Studio",
                "El editor terminó con un error (código %s)." % process.returncode,
            )
            return

        self.guide, self.req = self._load_guide()
        self._on_select()
        self.status_bar.set_status("Guía actualizada después de cerrar Hand Studio.")


class EnvironmentTab(ttk.Frame):
    def __init__(self, parent, status_bar):
        super().__init__(parent)
        self.status_bar = status_bar

        center = tk.Frame(self, bg=COLORS["bg_mid"])
        center.pack(expand=True, fill="both", padx=10, pady=10)

        tk.Label(center, text="Verificación del Entorno", bg=COLORS["bg_mid"],
                 fg=COLORS["text"], font=("Segoe UI", 16, "bold")).pack(pady=(20, 10))

        self.btn_check = tk.Button(center, text="Verificar Dependencias",
                                   font=("Segoe UI", 11, "bold"), bg=COLORS["accent_blue"],
                                   fg=COLORS["text"], relief="flat", cursor="hand2",
                                   command=self.run_check, padx=20, pady=8)
        self.btn_check.pack(pady=10)

        log_frame = tk.Frame(center, bg=COLORS["bg_dark"])
        log_frame.pack(fill=tk.BOTH, expand=True, padx=40, pady=(10, 20))

        self.log_text = tk.Text(log_frame, bg=COLORS["bg_dark"], fg=COLORS["text"],
                                font=("Consolas", 10), relief="flat", bd=5,
                                state="disabled", wrap="word")
        scrollbar = tk.Scrollbar(log_frame, command=self.log_text.yview)
        self.log_text.config(yscrollcommand=scrollbar.set)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.log_text.pack(fill=tk.BOTH, expand=True)

    def run_check(self):
        self.log_text.config(state="normal")
        self.log_text.delete("1.0", tk.END)

        self.log_line("=== Verificación de Entorno ===\n")

        deps = [
            ("cv2", "opencv-python"),
            ("mediapipe", "mediapipe"),
            ("numpy", "numpy"),
            ("sklearn", "scikit-learn"),
            ("joblib", "joblib"),
            ("matplotlib", "matplotlib"),
            ("PIL", "Pillow"),
        ]

        optional = [
            ("pyttsx3", "pyttsx3 (voz)"),
        ]

        all_ok = True
        for module, package in deps:
            try:
                mod = __import__(module)
                ver = getattr(mod, "__version__", "OK")
                self.log_line(f"  [OK]  {package:25s} {ver}")
            except ImportError:
                self.log_line(f"  [FALTA] {package:25s}  ->  pip install {package}")
                all_ok = False

        self.log_line("")

        for module, package in optional:
            try:
                __import__(module)
                self.log_line(f"  [OK]  {package:25s} (opcional)")
            except ImportError:
                self.log_line(f"  [INFO] {package:25s} no instalado -> botón de voz desactivado")

        self.log_line("")

        # Camara (lista todas las disponibles, incluidas USB)
        try:
            cams = camera_utils.list_cameras()
            if cams:
                self.log_line(f"  [OK]  Cámaras detectadas: {cams}")
                self.log_line(f"        Índice seleccionado: {CAMERA['index']}")
            else:
                self.log_line("  [WARN] No se detectaron cámaras")
        except Exception as e:
            self.log_line(f"  [WARN] No se pudo verificar cámara: {e}")

        # Modelo
        config_path = os.path.join(MODEL_DIR, "model_config.json")
        if os.path.exists(config_path):
            with open(config_path, encoding="utf-8") as f:
                config = json.load(f)
            grupos = config.get("grupos")
            if grupos:
                for group, info in grupos.items():
                    self.log_line(
                        f"  [OK]  Modelo {group_label(group)}: {info['model_name']} "
                        f"({info.get('test_accuracy', 0)*100:.1f}%)")
                    self.log_line(f"        Clases: {', '.join(info.get('class_names', []))}")
            else:
                self.log_line(f"  [OK]  Modelo: {config['model_name']} "
                              f"({config['test_accuracy']*100:.1f}%)")
                self.log_line(f"        Clases: {', '.join(config['class_names'])}")
        else:
            self.log_line("  [INFO] No hay modelo entrenado")

        # Datos
        if os.path.exists(DATA_DIR):
            for cls in sorted(os.listdir(DATA_DIR)):
                cls_path = os.path.join(DATA_DIR, cls)
                if os.path.isdir(cls_path):
                    samples = [d for d in os.listdir(cls_path)
                               if os.path.isdir(os.path.join(cls_path, d))]
                    self.log_line(f"  [OK]  Clase '{cls}': {len(samples)} muestras")

        self.log_line(f"\n{'='*50}")
        if all_ok:
            self.log_line("  Todas las dependencias OK.")
        else:
            self.log_line("  Instala faltantes con:  pip install -r requirements.txt")

        self.log_text.config(state="disabled")
        self.status_bar.set_status("Verificación completada.")

    def log_line(self, text):
        self.log_text.insert(tk.END, text + "\n")
        self.log_text.see(tk.END)


# ══════════════════════════════════════════════════════════════════
#  VENTANA PRINCIPAL
# ══════════════════════════════════════════════════════════════════

class SignBridgeApp:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("SignBridge AI - Reconocimiento de Señas")
        self.root.geometry("1100x750")
        self.root.minsize(900, 600)
        self.root.configure(bg=COLORS["bg_dark"])

        # Agranda las fuentes de toda la interfaz.
        self._apply_font_scale()

        # Icono
        try:
            self.root.iconname("SignBridge AI")
        except Exception:
            pass

        # Estilo
        self._setup_style()

        # Header
        header = tk.Frame(self.root, bg=COLORS["bg_dark"], height=60)
        header.pack(fill=tk.X)

        tk.Label(header, text="SignBridge AI",
                 bg=COLORS["bg_dark"], fg=COLORS["accent"],
                 font=("Segoe UI", 20, "bold")).pack(side=tk.LEFT, padx=20, pady=10)

        tk.Label(header, text="Sistema de Reconocimiento de Lengua de Señas",
                 bg=COLORS["bg_dark"], fg=COLORS["text_dim"],
                 font=("Segoe UI", 10)).pack(side=tk.LEFT, padx=10, pady=15)

        # Selector de camara (permite elegir la camara USB)
        cam_box = tk.Frame(header, bg=COLORS["bg_dark"])
        cam_box.pack(side=tk.RIGHT, padx=15)

        tk.Label(cam_box, text="Cámara:", bg=COLORS["bg_dark"], fg=COLORS["text_dim"],
                 font=("Segoe UI", 9)).pack(side=tk.LEFT, padx=(0, 6))

        self.combo_camera = ttk.Combobox(cam_box, state="readonly", width=18)
        self.combo_camera.pack(side=tk.LEFT)
        self.combo_camera.bind("<<ComboboxSelected>>", self._on_camera_change)

        tk.Button(cam_box, text="Buscar", font=("Segoe UI", 9),
                  bg=COLORS["bg_light"], fg=COLORS["text"], relief="flat",
                  cursor="hand2", command=self.refresh_cameras).pack(side=tk.LEFT, padx=(6, 0))

        self._camera_labels = []
        self.refresh_cameras()

        ttk.Separator(self.root, orient="horizontal").pack(fill=tk.X)

        # Status bar
        self.status_bar = StatusBar(self.root)

        # Notebook (pestañas)
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        # Pestañas
        self.tab_collect = DataCollectionTab(self.notebook, self.status_bar)
        self.tab_train = TrainingTab(self.notebook, self.status_bar)
        self.tab_recognize = RecognitionTab(self.notebook, self.status_bar)
        self.tab_guide = SignsGuideTab(self.notebook, self.status_bar)
        self.tab_env = EnvironmentTab(self.notebook, self.status_bar)

        self.notebook.add(self.tab_collect, text="  Captura de Datos  ")
        self.notebook.add(self.tab_train, text="  Entrenamiento  ")
        self.notebook.add(self.tab_recognize, text="  Reconocimiento  ")
        self.notebook.add(self.tab_guide, text="  Guía de Señas  ")
        self.notebook.add(self.tab_env, text="  Entorno  ")

        # Desde la guia se puede saltar a capturar una seña concreta
        self.tab_guide.capture_callback = self._capture_sign

        # Cerrar
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _apply_font_scale(self):
        """Escala todas las fuentes de la interfaz segun FONT_SCALE."""
        if FONT_SCALE == 1.0:
            return
        try:
            current = float(self.root.tk.call("tk", "scaling"))
        except Exception:
            current = 1.333
        try:
            self.root.tk.call("tk", "scaling", current * FONT_SCALE)
        except Exception:
            pass

    def _setup_style(self):
        style = ttk.Style()
        style.theme_use("clam")

        style.configure(".", font=("Segoe UI", 10))
        style.configure("TFrame", background=COLORS["bg_dark"])
        style.configure("TLabel", background=COLORS["bg_dark"],
                        foreground=COLORS["text"])
        style.configure("TNotebook", background=COLORS["bg_dark"],
                        borderwidth=0, tabmargins=[8, 8, 8, 0])
        style.configure("TNotebook.Tab", background=COLORS["bg_mid"],
                        foreground=COLORS["text_dim"], padding=[18, 10],
                        font=("Segoe UI", 10, "bold"), borderwidth=0)
        style.map("TNotebook.Tab",
                  background=[("selected", COLORS["bg_dark"]),
                              ("active", COLORS["bg_light"])],
                  foreground=[("selected", COLORS["text"])])

        style.configure("TProgressbar", background=COLORS["accent"],
                        troughcolor=COLORS["bg_light"], borderwidth=0,
                        thickness=10, relief="flat")

        style.configure("Horizontal.TProgressbar", background=COLORS["accent"],
                        troughcolor=COLORS["bg_light"], borderwidth=0, thickness=10)
        style.configure("TCombobox", fieldbackground=COLORS["input_bg"],
                        background=COLORS["bg_light"], foreground=COLORS["text"],
                        arrowcolor=COLORS["text_dim"], bordercolor=COLORS["border"],
                        padding=[8, 6])
        style.map("TCombobox",
                  fieldbackground=[("readonly", COLORS["input_bg"])],
                  foreground=[("readonly", COLORS["text"])],
                  selectbackground=[("readonly", COLORS["accent"])],
                  selectforeground=[("readonly", COLORS["text"])])
        style.configure("TScrollbar", background=COLORS["bg_mid"],
                        troughcolor=COLORS["bg_dark"], bordercolor=COLORS["bg_dark"],
                        arrowcolor=COLORS["text_dim"])
        style.configure("Signas.Treeview", background=COLORS["input_bg"],
                        fieldbackground=COLORS["input_bg"],
                        foreground=COLORS["text"], rowheight=32,
                        borderwidth=0, font=("Segoe UI", 10))
        style.map("Signas.Treeview",
                  background=[("selected", COLORS["accent_blue"])],
                  foreground=[("selected", COLORS["text"])])
        style.configure("Signas.Treeview.Heading", background=COLORS["bg_mid"],
                        foreground=COLORS["text_dim"], font=("Segoe UI", 9, "bold"),
                        relief="flat", borderwidth=0, padding=[8, 8])
        style.map("Signas.Treeview.Heading",
                  background=[("active", COLORS["bg_light"])])

    def refresh_cameras(self):
        """Reescanea las camaras disponibles y actualiza el selector."""
        cams = camera_utils.list_cameras()
        self._camera_labels = [f"Cámara {i}" for i in cams]
        self.combo_camera.config(values=self._camera_labels or ["(ninguna detectada)"])

        if cams:
            idx = CAMERA["index"] if CAMERA["index"] in cams else cams[0]
            CAMERA["index"] = idx
            self.combo_camera.current(cams.index(idx))
            msg = f"Cámaras detectadas: {cams}. Seleccionada: {idx}."
        else:
            self.combo_camera.set("(ninguna detectada)")
            msg = "No se detectaron cámaras conectadas."
        self.combo_camera._cams = cams
        if hasattr(self, "status_bar"):
            self.status_bar.set_status(msg)

    def _on_camera_change(self, _event=None):
        """Aplica la camara elegida y reinicia las vistas en ejecucion."""
        cams = getattr(self.combo_camera, "_cams", [])
        sel = self.combo_camera.current()
        if sel < 0 or sel >= len(cams):
            return
        new_index = cams[sel]
        if new_index == CAMERA["index"]:
            return
        CAMERA["index"] = new_index
        camera_utils.save_camera_index(new_index)
        self.status_bar.set_status(f"Cámara cambiada a índice {new_index}.")

        # Reiniciar las vistas que esten activas para usar la nueva camara.
        for tab in (self.tab_collect, self.tab_recognize):
            preview = getattr(tab, "camera_preview", None)
            if preview is not None and preview.running:
                preview.stop()
                if not preview.start():
                    self.status_bar.set_camera("Error")
                    messagebox.showerror(
                        "Cámara no disponible",
                        f"No se pudo abrir la cámara con índice {new_index}.")

    def _capture_sign(self, sign):
        """Lleva a la pestaña de captura con el nombre de la seña ya escrito."""
        if sign:
            self.tab_collect.entry_class.delete(0, tk.END)
            self.tab_collect.entry_class.insert(0, sign)
        self.notebook.select(self.tab_collect)
        self.tab_collect.entry_class.focus_set()

    def _on_close(self):
        self.tab_collect.camera_preview.stop()
        self.tab_recognize.camera_preview.stop()
        if _tts is not None:
            _tts.stop()
        self.root.destroy()

    def run(self):
        self.status_bar.set_status("Sistema iniciado. Selecciona una pestaña para comenzar.")
        self.root.mainloop()


def main():
    app = SignBridgeApp()
    app.run()


if __name__ == "__main__":
    main()
