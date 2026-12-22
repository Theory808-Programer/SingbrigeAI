"""
SignBridge AI - Reconocimiento Simple
Interfaz dedicada solo para reconocimiento de senas en tiempo real.
"""

import tkinter as tk
from tkinter import ttk, messagebox
import cv2
import numpy as np
import os
import json
import queue
import time
from collections import deque
from PIL import Image, ImageTk
from joblib import load

from hand_detector import HandDetector
import camera_utils
from signs_catalog import (
    GROUP_LETTERS, GROUP_WORDS, GROUP_NUMBERS, group_label, split_all_groups,
)
from preprocessing import (
    construir_frame_desde_raw, secuencia_a_vector, SEQUENCE_LEN,
)

try:
    from tts_manager import get_tts_manager
    _tts = get_tts_manager()
except Exception as _tts_err:
    _tts = None
    print(f"TTS no disponible: {_tts_err}")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "modelo")
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
FRAMES_BUFFER = 30
CONFIDENCE_THRESHOLD = 0.6
SENTENCE_STABLE_FRAMES = 4
SENTENCE_COOLDOWN_SECONDS = 3.0
ESPACIO = " "  # separador entre palabras en la oracion construida
# Frames seguidos sin mano antes de reiniciar la deteccion.
# Un margen pequeño evita que un fallo puntual de deteccion borre el buffer.
NO_HAND_RESET_FRAMES = 5

# Factor de escala global de las fuentes de toda la interfaz.
# Sube este valor para agrandar el texto (1.0 = sin cambios).
FONT_SCALE = 1.3

COLORS = {
    "bg": "#0f172a",
    "card": "#1e293b",
    "border": "#334155",
    "text": "#f8fafc",
    "dim": "#94a3b8",
    "accent": "#3b82f6",
    "green": "#059669",
    "yellow": "#fbbf24",
    "red": "#f43f5e",
}


class ScrollableFrame(tk.Frame):
    """Frame con scroll vertical. Usa ``.inner`` para el contenido que
    debe desplazarse y ``.bottom`` para botones que quedan siempre visibles.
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


class RecognizeApp:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("SignBridge AI - Reconocimiento")
        self.root.geometry("1000x700")
        self.root.minsize(800, 600)
        self.root.configure(bg=COLORS["bg"])

        # Agranda las fuentes de toda la interfaz.
        self._apply_font_scale()
        self._setup_style()

        self.detector = HandDetector(max_hands=1, detection_confidence=0.5, tracking_confidence=0.5)
        self.models = {}          # grupo -> {"model", "scaler", "class_names", ...}
        self.mode = None          # grupo activo
        self._mode_keys = []
        self.frame_buffer = deque(maxlen=FRAMES_BUFFER)
        self.prediction_history = deque(maxlen=5)
        self.sentence = []
        self.last_added_word = ""
        self._pending_word = None
        self._pending_frames = 0
        self._cooldown_until = 0.0
        self._speaking = False
        self._speech_done = queue.Queue()
        self._no_hand_frames = 0
        self.last_prediction = ""
        self.last_confidence = 0.0
        self._blocked_label = None
        self._unblock_frames = 0
        self.running = False
        self.camera_index = camera_utils.load_camera_index()
        self.cap = None
        self.current_frame = None
        self.current_landmarks = None
        self._timestamp_ms = 0
        self._last_time = time.time()
        self.spell_buffer = ""
        self.spell_last_time = 0.0
        self.spell_flush_delay = 1.0

        self._build_ui()
        self.load_model()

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
        style.configure("TFrame", background=COLORS["bg"])
        style.configure("TLabel", background=COLORS["bg"],
                        foreground=COLORS["text"])
        style.configure("TProgressbar", background=COLORS["accent"],
                        troughcolor=COLORS["card"], borderwidth=0,
                        thickness=10, relief="flat")
        style.configure("Horizontal.TProgressbar", background=COLORS["accent"],
                        troughcolor=COLORS["card"], borderwidth=0, thickness=10)
        style.configure("TCombobox", fieldbackground=COLORS["bg"],
                        background=COLORS["card"], foreground=COLORS["text"],
                        arrowcolor=COLORS["dim"], bordercolor=COLORS["border"],
                        padding=[8, 6])
        style.map("TCombobox",
                  fieldbackground=[("readonly", COLORS["bg"])],
                  foreground=[("readonly", COLORS["text"])],
                  selectbackground=[("readonly", COLORS["accent"])],
                  selectforeground=[("readonly", COLORS["text"])])
        style.configure("TScrollbar", background=COLORS["card"],
                        troughcolor=COLORS["bg"], bordercolor=COLORS["bg"],
                        arrowcolor=COLORS["dim"])

    def _build_ui(self):
        self.root.columnconfigure(0, weight=3)
        self.root.columnconfigure(1, weight=1)
        self.root.rowconfigure(0, weight=1)

        # ── Panel izquierdo: camara ──
        left = tk.Frame(self.root, bg=COLORS["bg"])
        left.grid(row=0, column=0, sticky="nsew", padx=(10, 5), pady=10)

        self.canvas = tk.Canvas(left, bg="#000", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True, padx=5, pady=5)

        # Panel de prediccion
        pred_frame = tk.Frame(left, bg=COLORS["card"], highlightbackground=COLORS["border"],
                              highlightthickness=1)
        pred_frame.pack(fill=tk.X, padx=5, pady=(5, 0))

        tk.Label(pred_frame, text="SE\u00d1A DETECTADA", bg=COLORS["card"],
                 fg=COLORS["dim"], font=("Segoe UI", 9)).pack(pady=(10, 0))

        self.lbl_prediction = tk.Label(pred_frame, text="---", bg=COLORS["card"],
                                       fg=COLORS["accent"], font=("Segoe UI", 48, "bold"))
        self.lbl_prediction.pack()

        self.lbl_confidence = tk.Label(pred_frame, text="", bg=COLORS["card"],
                                       fg=COLORS["dim"], font=("Segoe UI", 12))
        self.lbl_confidence.pack(pady=(0, 5))

        self.progress_conf = ttk.Progressbar(pred_frame, maximum=100, length=500)
        self.progress_conf.pack(padx=20, pady=(0, 10))

        # ── Panel derecho: info (con scroll si la pantalla es baja) ──
        right_scroll = ScrollableFrame(self.root, bg=COLORS["bg"])
        right_scroll.grid(row=0, column=1, sticky="nsew", padx=(5, 10), pady=10)
        right = right_scroll.inner

        # Logo
        tk.Label(right, text="SignBridge", bg=COLORS["bg"],
                 fg=COLORS["accent"], font=("Segoe UI", 20, "bold")).pack(pady=(20, 0))
        tk.Label(right, text="AI", bg=COLORS["bg"],
                 fg=COLORS["green"], font=("Segoe UI", 14)).pack()

        ttk.Separator(right, orient="horizontal").pack(fill=tk.X, pady=15, padx=10)

        # Modo de reconocimiento (Letras / Palabras comunes)
        mode_frame = tk.Frame(right, bg=COLORS["bg"])
        mode_frame.pack(fill=tk.X, padx=10, pady=(0, 5))

        tk.Label(mode_frame, text="Modo:", bg=COLORS["bg"],
                 fg=COLORS["text"], font=("Segoe UI", 10, "bold")).pack(side=tk.LEFT)

        self.combo_mode = ttk.Combobox(mode_frame, state="readonly", values=[])
        self.combo_mode.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(10, 0))
        self.combo_mode.bind("<<ComboboxSelected>>", self._on_mode_change)

        # Seleccion de camara (permite elegir la camara USB)
        camera_frame = tk.Frame(right, bg=COLORS["bg"])
        camera_frame.pack(fill=tk.X, padx=10, pady=(0, 5))

        tk.Label(camera_frame, text="Cámara:", bg=COLORS["bg"],
                 fg=COLORS["text"], font=("Segoe UI", 10, "bold")).pack(side=tk.LEFT)

        self.combo_camera = ttk.Combobox(camera_frame, state="readonly")
        self.combo_camera.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(10, 0))
        self.combo_camera.bind("<<ComboboxSelected>>", self._on_camera_change)

        self.refresh_cameras()

        # ── Oracion construida con las señas detectadas ──
        sentence_frame = tk.Frame(right, bg=COLORS["card"], highlightbackground=COLORS["border"],
                                  highlightthickness=1)
        sentence_frame.pack(fill=tk.X, padx=10, pady=5)

        tk.Label(sentence_frame, text="ORACIÓN CONSTRUIDA", bg=COLORS["card"],
                 fg=COLORS["accent"], font=("Segoe UI", 9)).pack(pady=(8, 2))

        self.lbl_sentence = tk.Label(sentence_frame, text="---", bg=COLORS["card"],
                                     fg=COLORS["text"], font=("Segoe UI", 14, "bold"),
                                     justify="left", wraplength=220)
        self.lbl_sentence.pack(padx=10, pady=(0, 2), anchor="w")

        self.lbl_sentence_count = tk.Label(sentence_frame, text="0 palabras", bg=COLORS["card"],
                                           fg=COLORS["dim"], font=("Consolas", 9))
        self.lbl_sentence_count.pack(pady=(0, 4))

        sentence_btns = tk.Frame(sentence_frame, bg=COLORS["card"])
        sentence_btns.pack(fill=tk.X, padx=10, pady=(0, 8))

        tk.Button(sentence_btns, text="Borrar Última", font=("Segoe UI", 9),
                  bg=COLORS["card"], fg=COLORS["text"], relief="flat", cursor="hand2", bd=1,
                  highlightbackground=COLORS["border"], highlightthickness=1,
                  command=self._undo_word, padx=10, pady=4).pack(side=tk.LEFT, expand=True,
                                                                 fill=tk.X, padx=(0, 3))

        tk.Button(sentence_btns, text="Espacio", font=("Segoe UI", 9),
                  bg=COLORS["card"], fg=COLORS["text"], relief="flat", cursor="hand2", bd=1,
                  highlightbackground=COLORS["border"], highlightthickness=1,
                  command=self._add_space, padx=10, pady=4).pack(side=tk.LEFT, expand=True,
                                                                fill=tk.X, padx=(3, 0))

        tk.Button(sentence_btns, text="Limpiar", font=("Segoe UI", 9),
                  bg=COLORS["card"], fg=COLORS["text"], relief="flat", cursor="hand2", bd=1,
                  highlightbackground=COLORS["border"], highlightthickness=1,
                  command=self._clear_sentence, padx=10, pady=4).pack(side=tk.LEFT, expand=True,
                                                                      fill=tk.X, padx=(3, 0))

        self.btn_speak = tk.Button(sentence_frame, text="Hablar Oración",
                                   font=("Segoe UI", 10, "bold"), bg=COLORS["green"],
                                   fg="#000", relief="flat", cursor="hand2",
                                   command=self._speak_sentence, padx=10, pady=5)
        self.btn_speak.pack(fill=tk.X, padx=10, pady=(0, 8))

        if _tts is None or not _tts.is_available():
            self.btn_speak.config(state="disabled", bg=COLORS["card"], fg=COLORS["dim"],
                                  text="Voz no disponible")

        # Info del modelo
        info_frame = tk.Frame(right, bg=COLORS["card"], highlightbackground=COLORS["border"],
                              highlightthickness=1)
        info_frame.pack(fill=tk.X, padx=10, pady=5)

        tk.Label(info_frame, text="MODELO", bg=COLORS["card"],
                 fg=COLORS["dim"], font=("Segoe UI", 9)).pack(pady=(8, 2))

        self.lbl_model = tk.Label(info_frame, text="No cargado", bg=COLORS["card"],
                                  fg=COLORS["text"], font=("Consolas", 10), justify="left")
        self.lbl_model.pack(padx=10, pady=(0, 8), anchor="w")

        # Estadisticas
        stats_frame = tk.Frame(right, bg=COLORS["card"], highlightbackground=COLORS["border"],
                               highlightthickness=1)
        stats_frame.pack(fill=tk.X, padx=10, pady=5)

        tk.Label(stats_frame, text="ESTADÍSTICAS", bg=COLORS["card"],
                 fg=COLORS["dim"], font=("Segoe UI", 9)).pack(pady=(8, 2))

        self.lbl_fps = tk.Label(stats_frame, text="FPS: --", bg=COLORS["card"],
                                fg=COLORS["text"], font=("Consolas", 10))
        self.lbl_fps.pack(anchor="w", padx=10)

        self.lbl_buffer = tk.Label(stats_frame, text="Buffer: 0/30", bg=COLORS["card"],
                                   fg=COLORS["text"], font=("Consolas", 10))
        self.lbl_buffer.pack(anchor="w", padx=10, pady=(0, 8))

        # Botones (fijos abajo, siempre visibles)
        btn_frame = tk.Frame(right_scroll.bottom, bg=COLORS["bg"])
        btn_frame.pack(fill=tk.X, padx=10, pady=15)

        self.btn_toggle = tk.Button(btn_frame, text="INICIAR",
                                    font=("Segoe UI", 12, "bold"), bg=COLORS["green"],
                                    fg="#000", relief="flat", cursor="hand2",
                                    command=self.toggle, padx=20, pady=8)
        self.btn_toggle.pack(fill=tk.X, pady=(0, 5))

        # Clases
        cls_frame = tk.Frame(right, bg=COLORS["card"], highlightbackground=COLORS["border"],
                             highlightthickness=1)
        cls_frame.pack(fill=tk.X, padx=10, pady=5)

        tk.Label(cls_frame, text="CLASES", bg=COLORS["card"],
                 fg=COLORS["dim"], font=("Segoe UI", 9)).pack(pady=(8, 2))

        self.lbl_classes_letters = tk.Label(cls_frame, text="LETRAS: ---", bg=COLORS["card"],
                                            fg=COLORS["accent"], font=("Consolas", 11),
                                            justify="left", wraplength=220)
        self.lbl_classes_letters.pack(padx=10, anchor="w")

        self.lbl_classes_words = tk.Label(cls_frame, text="PALABRAS COMUNES: ---",
                                          bg=COLORS["card"], fg=COLORS["green"],
                                          font=("Consolas", 11), justify="left", wraplength=220)
        self.lbl_classes_words.pack(padx=10, anchor="w")

        self.lbl_classes_numbers = tk.Label(cls_frame, text="NÚMEROS: ---",
                                            bg=COLORS["card"], fg=COLORS["yellow"],
                                            font=("Consolas", 11), justify="left", wraplength=220)
        self.lbl_classes_numbers.pack(padx=10, pady=(0, 8), anchor="w")

        # Status
        self.lbl_status = tk.Label(self.root, text="Listo", bg=COLORS["bg"],
                                   fg=COLORS["dim"], font=("Consolas", 9), anchor="w")
        self.lbl_status.grid(row=1, column=0, columnspan=2, sticky="ew", padx=10, pady=(0, 5))

        self.root.bind("<Configure>", self._update_wraplengths)
        self.root.after(100, self._update_wraplengths)

    def load_model(self):
        config_path = os.path.join(MODEL_DIR, "model_config.json")
        if not os.path.exists(config_path):
            self.lbl_model.config(text="No hay modelo.\nEntrena primero.", fg=COLORS["red"])
            self.lbl_status.config(text="Sin modelo entrenado")
            return

        try:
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
                }
                all_class_names.extend(class_names)

            if not self.models:
                self.lbl_model.config(text="No se pudieron cargar\nlos modelos.", fg=COLORS["red"])
                return

            self._refresh_mode_selector()
            self._update_class_sections(all_class_names)
            self.btn_toggle.config(state="normal")
            self.lbl_status.config(text="Modelos cargados. Listo para reconocer.")

        except Exception as e:
            self.lbl_model.config(text=f"Error: {str(e)[:40]}", fg=COLORS["red"])

    def _refresh_mode_selector(self):
        order = [GROUP_LETTERS, GROUP_WORDS, GROUP_NUMBERS, "general"]
        self._mode_keys = [k for k in order if k in self.models]
        values = [group_label(k) if k in (GROUP_LETTERS, GROUP_WORDS, GROUP_NUMBERS) else "General"
                  for k in self._mode_keys]
        self.combo_mode.config(values=values)
        if self._mode_keys:
            self.mode = self._mode_keys[0]
            self.combo_mode.current(0)
            self._update_model_info()
        else:
            self.mode = None

    def _update_model_info(self):
        data = self.models.get(self.mode)
        if not data:
            self.lbl_model.config(text="No cargado", fg=COLORS["text"])
            return
        info = f"{data['model_name'].upper()}\n"
        info += f"Clases: {len(data['class_names'])}\n"
        info += f"Accuracy: {data['accuracy']*100:.1f}%"
        self.lbl_model.config(text=info, fg=COLORS["green"])

    def _update_class_sections(self, all_class_names):
        letters, words, numbers = split_all_groups(all_class_names)
        self.lbl_classes_letters.config(
            text="LETRAS: " + ("  ".join(letters) if letters else "---"))
        self.lbl_classes_words.config(
            text="PALABRAS COMUNES: " + ("  ".join(words) if words else "---"))
        self.lbl_classes_numbers.config(
            text="NÚMEROS: " + ("  ".join(numbers) if numbers else "---"))

    def _update_wraplengths(self, event=None):
        try:
            right_width = self.root.winfo_width() * 0.33
            if right_width < 200:
                right_width = 220
            w = int(right_width - 40)
            if w < 150:
                w = 150
            self.lbl_sentence.config(wraplength=w)
            self.lbl_classes_letters.config(wraplength=w)
            self.lbl_classes_words.config(wraplength=w)
            self.lbl_classes_numbers.config(wraplength=w)
        except Exception:
            pass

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
        self._cooldown_until = 0.0
        self.spell_buffer = ""
        self.spell_last_time = 0.0
        self._update_model_info()
        self.lbl_status.config(text=f"Modo: {self.combo_mode.get()}")

    def refresh_cameras(self):
        """Detecta camaras disponibles y actualiza el selector."""
        cams = camera_utils.list_cameras()
        self._cams = cams
        self.combo_camera.config(values=[f"Cámara {i}" for i in cams] or ["(ninguna detectada)"])
        if cams:
            idx = self.camera_index if self.camera_index in cams else cams[0]
            self.camera_index = idx
            self.combo_camera.current(cams.index(idx))
        else:
            self.combo_camera.set("(ninguna detectada)")
        if hasattr(self, "lbl_status"):
            self.lbl_status.config(
                text=(f"Cámaras: {cams}. Seleccionada: {self.camera_index}."
                      if cams else "No se detectaron cámaras."))

    def _on_camera_change(self, _event=None):
        sel = self.combo_camera.current()
        cams = getattr(self, "_cams", [])
        if sel < 0 or sel >= len(cams):
            return
        self.camera_index = cams[sel]
        camera_utils.save_camera_index(self.camera_index)
        self.lbl_status.config(text=f"Cámara cambiada a índice {self.camera_index}.")
        if self.running:
            self.stop()
            self.start()

    def toggle(self):
        if self.running:
            self.stop()
        else:
            self.start()

    def start(self):
        try:
            if not self.models or self.mode not in self.models:
                self.lbl_status.config(text="Carga o entrena un modelo primero.")
                return
            self.cap = camera_utils.open_camera(self.camera_index,
                                                width=CAMERA_WIDTH,
                                                height=CAMERA_HEIGHT)
            if not self.cap or not self.cap.isOpened():
                self.cap = None
                self.lbl_status.config(
                    text=f"No se pudo abrir la cámara {self.camera_index}. Elige otra cámara.")
                messagebox.showerror(
                    "Cámara no disponible",
                    f"No se pudo abrir la cámara con índice {self.camera_index}.\n\n"
                    "Selecciona otra cámara en el selector 'Cámara'.")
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
            self._cooldown_active = False
            self._last_detected_label = None
            self._last_detected_conf = 0.0
            self.btn_toggle.config(text="DETENER", bg=COLORS["red"])
            self.lbl_status.config(text="Reconociendo...")
            self._loop()
        except Exception as e:
            print(f"Start error: {e}")
            import traceback
            traceback.print_exc()
            self.lbl_status.config(text=f"Error al iniciar: {e}")

    def stop(self):
        self.running = False
        if self.cap and self.cap.isOpened():
            self.cap.release()
        self.cap = None
        self._cooldown_active = False
        self._last_detected_label = None
        self._last_detected_conf = 0.0
        self.btn_toggle.config(text="INICIAR", bg=COLORS["green"])
        self.lbl_prediction.config(text="---", fg=COLORS["accent"])
        self.lbl_confidence.config(text="")
        self.progress_conf["value"] = 0
        self.lbl_status.config(text="Detenido.")

    def _loop(self):
        try:
            if not self.running or not self.cap or not self.cap.isOpened():
                return

            ret, frame = self.cap.read()
            if not ret:
                self.root.after(10, self._loop)
                return

            self.current_frame = frame
            display = frame.copy()

            cooldown_active = time.time() < self._cooldown_until

            if cooldown_active:
                remaining = self._cooldown_until - time.time()
                # Durante el cooldown el video sigue fluyendo (se muestra la cámara
                # y la última predicción), pero NO se ejecuta MediaPipe ni se predice:
                # esto evita congelamiento y reduce carga en el hilo principal.
                cv2.putText(display, f"CAMBIA DE MANO {remaining:.1f}s", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                try:
                    if getattr(self, "_last_detected_label", None):
                        self.lbl_prediction.config(text=str(self._last_detected_label).upper(), fg=COLORS["green"])
                        if getattr(self, "_last_detected_conf", 0) > 0:
                            self.lbl_confidence.config(text=f"{self._last_detected_conf*100:.1f}%")
                            self.progress_conf["value"] = self._last_detected_conf * 100
                    else:
                        self.lbl_prediction.config(text=f"ESPERA {remaining:.1f}s", fg=COLORS["yellow"])
                        self.lbl_confidence.config(text="Cambia de mano")
                        self.progress_conf["value"] = 0
                    self.lbl_status.config(
                        text=f"Seña agregada. Cambia de mano: {remaining:.1f} s")
                except Exception:
                    pass
                self._cooldown_active = True
                # Mostrar frame y programar siguiente iteración sin procesar más.
                self._show_frame(display)
                self.root.after(33, self._loop)
                return
            else:
                if getattr(self, "_cooldown_active", False):
                    self._cooldown_active = False
                    self._last_detected_label = None
                    self._last_detected_conf = 0.0

            # Detectar mano (solo cuando no hay cooldown activo)
            data, results = self.detector.process_frame_full(frame)
            has_hand = self.detector.has_hand_in_data(data)
            flat = self.detector.flat_from_data(data)

            if has_hand:
                if flat is not None:
                    try:
                        self.current_landmarks = construir_frame_desde_raw(flat)
                        self.frame_buffer.append(self.current_landmarks)
                    except ValueError:
                        pass
                self._no_hand_frames = 0

                try:
                    self.detector.draw_landmarks(display, results)
                except Exception:
                    pass
            else:
                # Sin mano: tras unos frames se reinicia la deteccion para no
                # seguir prediciendo con el buffer viejo.
                self._no_hand_frames += 1
                if self._no_hand_frames >= NO_HAND_RESET_FRAMES and self._has_detection_state():
                    self._auto_reset_detection()
                    has_hand = False
                self._maybe_flush_spell()

            # Dibujar indicador de mano
            cv2.putText(display, "MANO" if has_hand else "---", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 255, 0) if has_hand else (0, 0, 255), 2)

            # Predecir. Se pasan los landmarks ya detectados en _loop para no
            # volver a ejecutar MediaPipe (esto era lo que congelaba la cámara
            # al detectar la mano).
            label, confidence = self._predict(data, flat, has_hand)

            # FPS
            fps = 1.0 / max(time.time() - self._last_time, 0.001)
            self._last_time = time.time()

            # Actualizar UI
            self._show_frame(display)

            if label:
                color = COLORS["green"] if confidence > 0.8 else COLORS["yellow"]
                try:
                    self.lbl_prediction.config(text=label.upper(), fg=color)
                    self.lbl_confidence.config(text=f"{confidence*100:.1f}%")
                    self.progress_conf["value"] = confidence * 100
                except Exception:
                    pass
                if not self._cooldown_active:
                    self._sentence_tick(label)
            else:
                try:
                    self.lbl_prediction.config(text="---", fg=COLORS["accent"])
                    self.lbl_confidence.config(text="")
                    self.progress_conf["value"] = 0
                except Exception:
                    pass
                if not self._cooldown_active:
                    self._sentence_tick(None)

            if not self._cooldown_active:
                self._maybe_flush_spell()

            try:
                self.lbl_fps.config(text=f"FPS: {fps:.0f}")
                self.lbl_buffer.config(text=f"Buffer: {len(self.frame_buffer)}/30")
            except Exception:
                pass

            self.root.after(33, self._loop)
        except Exception as e:
            print(f"Loop error: {e}")
            import traceback
            traceback.print_exc()
            # Try to continue
            try:
                self.root.after(50, self._loop)
            except Exception:
                pass

    def _show_frame(self, display):
        """Actualiza el canvas con el frame actual."""
        try:
            display_rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(display_rgb)
            w = self.canvas.winfo_width()
            h = self.canvas.winfo_height()
            if w < 2 or h < 2:
                w, h = 640, 480
            img = img.resize((w, h), Image.BILINEAR)
            imgtk = ImageTk.PhotoImage(image=img)
            self.canvas.imgtk = imgtk
            self.canvas.delete("all")
            self.canvas.create_image(0, 0, anchor=tk.NW, image=imgtk)
        except Exception as e:
            print(f"UI update error: {e}")

    def _warn_feature_mismatch(self, got, expected):
        """Avisa (una sola vez) si el detector y el modelo usan distinto formato."""
        if getattr(self, "_mismatch_warned", False):
            return
        self._mismatch_warned = True
        self.lbl_prediction.config(text="REENTRENAR", fg=COLORS["yellow"])
        self.lbl_confidence.config(text=f"Modelo {expected} vs detector {got}")
        self.lbl_status.config(
            f"Modelo incompatible: espera {expected} features y el detector entrega {got}. "
            "Reentrena el modelo con el nuevo formato.")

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
        self.last_prediction = ""
        self.last_confidence = 0.0
        self.lbl_prediction.config(text="---", fg=COLORS["accent"])
        self.lbl_confidence.config(text="")
        self.progress_conf["value"] = 0
        self._maybe_flush_spell()
        self.lbl_status.config(text="Mano fuera de cuadro. Detección reiniciada.")

    def _predict(self, landmark_data=None, flat=None, has_hand=False):
        try:
            model_data = self.models.get(self.mode)
            if model_data is None or len(self.frame_buffer) < FRAMES_BUFFER:
                return None, 0.0

            model = model_data["model"]
            scaler = model_data["scaler"]
            class_names = model_data["class_names"]

            if self.mode in (GROUP_LETTERS, GROUP_NUMBERS):
                from patch_utils import vector_letra_desde_raw
                # Reutilizar los landmarks YA detectados en _loop. Antes se
                # llamaba a process_frame_full dos veces más aquí, lo que
                # triplicaba el trabajo de MediaPipe y congelaba la cámara
                # justo al detectar la mano.
                if not has_hand or flat is None:
                    return None, 0.0
                vec_letra = vector_letra_desde_raw(flat)
                if vec_letra is None:
                    return None, 0.0
                features = vec_letra.reshape(1, -1)
            else:
                features = secuencia_a_vector(
                    list(self.frame_buffer), T=SEQUENCE_LEN).reshape(1, -1)

            expected = getattr(scaler, "n_features_in_", features.shape[1])
            if features.shape[1] != expected:
                self._warn_feature_mismatch(features.shape[1], expected)
                return None, 0.0

            features_scaled = scaler.transform(features)

            from patch_utils import predecir_etiqueta
            label_idx, confidence = predecir_etiqueta(model, features_scaled)
            if confidence < CONFIDENCE_THRESHOLD:
                return None, confidence

            if label_idx < 0 or label_idx >= len(class_names):
                return None, confidence
            label = class_names[label_idx]

            # Suavizar
            self.prediction_history.append(label)
            if len(self.prediction_history) >= 3:
                counts = {}
                for p in self.prediction_history:
                    counts[p] = counts.get(p, 0) + 1
                most_common = max(counts, key=counts.get)
                if counts[most_common] >= len(self.prediction_history) * 0.6:
                    self.last_prediction = most_common
                    self.last_confidence = confidence
                    return most_common, confidence
                return self.last_prediction, self.last_confidence

            return label, confidence
        except Exception as e:
            print(f"Predict error: {e}")
            return None, 0.0

    def run(self):
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.mainloop()

    def _maybe_flush_spell(self):
        if self.mode not in (GROUP_LETTERS, GROUP_NUMBERS):
            return
        if not self.spell_buffer:
            return
        if time.time() - self.spell_last_time >= self.spell_flush_delay:
            self._flush_spell(force=True)

    def _flush_spell(self, force=False):
        if self.mode not in (GROUP_LETTERS, GROUP_NUMBERS):
            return
        if not self.spell_buffer:
            return
        if not force and time.time() - self.spell_last_time < self.spell_flush_delay:
            return
        word = self.spell_buffer
        self.spell_buffer = ""
        self.spell_last_time = 0.0
        self.sentence.append(word)
        self.last_added_word = word
        self._pending_word = None
        self._pending_frames = 0
        self.frame_buffer.clear()
        self.prediction_history.clear()
        self._update_sentence_ui()
        self.lbl_status.config(text=f"Palabra agregada: {word}")

    def _sentence_tick(self, label):
        if label is None:
            self._pending_word = None
            self._pending_frames = 0
            self._maybe_flush_spell()
            return
        if self.mode in (GROUP_LETTERS, GROUP_NUMBERS):
            if label == self.last_added_word and not self.spell_buffer:
                self._pending_word = None
                self._pending_frames = 0
                return
            if self._pending_word == label:
                self._pending_frames += 1
                if self._pending_frames >= SENTENCE_STABLE_FRAMES:
                    self.spell_buffer += str(label).lower()
                    self.spell_last_time = time.time()
                    self.last_added_word = label
                    self._pending_word = None
                    self._pending_frames = 0
                    self._last_detected_label = label
                    self._last_detected_conf = getattr(self, "last_confidence", 0.0)
                    self.frame_buffer.clear()
                    self.prediction_history.clear()
                    kind = "Número" if self.mode == GROUP_NUMBERS else "Letra"
                    self.lbl_status.config(text=f"{kind} agregado: {label} -> {self.spell_buffer}")
            else:
                self._pending_word = label
                self._pending_frames = 1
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
                self._last_detected_label = label
                self._last_detected_conf = getattr(self, "last_confidence", 0.0)
                self.frame_buffer.clear()
                self.prediction_history.clear()
                self._update_sentence_ui()
                self.lbl_status.config(text=f"Seña agregada a la oración: {label}")
        else:
            self._pending_word = label
            self._pending_frames = 1

    def _speak_sentence(self):
        """Lee en voz alta la oración construida con las señas detectadas."""
        if _tts is None or not _tts.is_available():
            self.lbl_status.config(text="Motor de voz no disponible.")
            return
        if self.mode in (GROUP_LETTERS, GROUP_NUMBERS) and self.spell_buffer:
            self._flush_spell(force=True)
            self._update_sentence_ui()
            self.update_idletasks()
            self.after(80, self._speak_now)
            return
        self._speak_now()

    def _speak_now(self):
        """Ejecuta la lectura una vez la oración esté completa."""
        parts = list(self.sentence)
        if not parts:
            self.lbl_status.config(text="No hay oración que leer.")
            return
        texto = " ".join([str(p).strip() for p in parts if str(p).strip()])
        if not texto:
            self.lbl_status.config(text="No hay oración que leer.")
            return
        self.btn_speak.config(state="disabled", text="Leyendo...")
        self.lbl_status.config(text=f"Reproduciendo: {texto}")
        self.update_idletasks()
        queued = _tts.speak(texto, on_done=lambda ok: self._speech_done.put(ok))
        if not queued:
            self.btn_speak.config(state="normal", text="Hablar Oración")
            self.lbl_status.config(
                text="No se pudo iniciar la voz. Revisa la salida de audio de Windows.")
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
                self.lbl_status.config(text="Oración reproducida.")
            else:
                self.lbl_status.config(
                    text="No se pudo reproducir el audio. Revisa la salida de voz de Windows.")

    def _update_sentence_ui(self):
        parts = list(self.sentence)
        if self.mode in (GROUP_LETTERS, GROUP_NUMBERS) and self.spell_buffer:
            parts.append(self.spell_buffer)
        self.lbl_sentence.config(text=" ".join(parts) if parts else "---")
        self.lbl_sentence_count.config(text=f"{len(parts)} palabras")

    def _undo_word(self):
        if self.mode in (GROUP_LETTERS, GROUP_NUMBERS) and self.spell_buffer:
            self.spell_buffer = self.spell_buffer[:-1]
            self.spell_last_time = time.time() if self.spell_buffer else 0.0
            self.last_added_word = ""
            self._pending_word = None
            self._pending_frames = 0
            self.lbl_status.config(text=f"Letra eliminada. Buffer: {self.spell_buffer or '(vacío)'}")
            self._update_sentence_ui()
            return
        if not self.sentence:
            return
        self.sentence.pop()
        self.last_added_word = ""
        self._pending_word = None
        self._pending_frames = 0
        self._update_sentence_ui()
        self.lbl_status.config(text="Última palabra eliminada de la oración.")

    def _clear_sentence(self):
        self.sentence.clear()
        self.spell_buffer = ""
        self.spell_last_time = 0.0
        self.last_added_word = ""
        self._pending_word = None
        self._pending_frames = 0
        self._update_sentence_ui()
        self.lbl_status.config(text="Oración limpiada.")

    def _add_space(self):
        """Agrega un separador de espacio a la oración construida."""
        if self.sentence and self.sentence[-1] != ESPACIO:
            self.sentence.append(ESPACIO)
            self._update_sentence_ui()
            self.lbl_status.config(text="Espacio agregado: la siguiente letra empieza otra palabra.")

    def _on_close(self):
        self.stop()
        if _tts is not None:
            _tts.stop()
        self.detector.close()
        self.root.destroy()


if __name__ == "__main__":
    app = RecognizeApp()
    app.run()
