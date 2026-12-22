"""
SignBridge AI - Gestor de Texto a Voz (TTS)
Maneja la síntesis de voz con opciones de voz masculina y femenina.

Funciona 100% offline (sin internet) usando las voces de Windows (SAPI5):
  - Backend principal: SAPI5 directo vía win32com.
  - Backend alternativo: pyttsx3, si win32com no está disponible.

Importante: en Windows el motor SAPI5 se crea y se usa dentro del mismo
hilo worker con COM inicializado (CoInitialize). Si se crea en el hilo
principal y se usa en otro hilo, runAndWait() se queda colgado y el
sistema parece "sin voz".
"""

import threading
import queue

# ── Backend principal: pyttsx3 ────────────────────────────────────
try:
    import pyttsx3
except Exception as _pyttsx3_err:  # pragma: no cover
    pyttsx3 = None
    _PYTTSX3_ERR = _pyttsx3_err

# ── Inicialización COM (requisito de SAPI5 en hilos) ───────────────
try:
    import pythoncom
except Exception:
    pythoncom = None

# ── Backend alternativo: SAPI5 directo ─────────────────────────────
try:
    import win32com.client as _win32client
except Exception:
    _win32client = None


_MALE_KEYWORDS = ["male", "hombre", "david", "mark", "hector", "pablo",
                  "enrique", "jorge", "ricardo", "raul", "alvaro"]
_FEMALE_KEYWORDS = ["female", "mujer", "woman", "hazel", "sabrina", "cortana",
                    "maria", "laura", "elena", "zira", "sabina", "helena",
                    "paulina", "juanita", "monica"]


def _guess_gender(name):
    low = (name or "").lower()
    if any(k in low for k in _MALE_KEYWORDS):
        return "male"
    if any(k in low for k in _FEMALE_KEYWORDS):
        return "female"
    return "unknown"


def _is_spanish(name, voice_id=""):
    low = (name or "").lower()
    vid = (voice_id or "").lower()
    return ("spanish" in low or "espa" in low or "_es-" in vid
            or "es-mx" in vid or "es-es" in vid)


class TTSManager:
    """Gestor de síntesis de voz con cola para no bloquear la UI."""

    def __init__(self):
        self._engine = None          # motor pyttsx3
        self._com_voice = None       # motor win32com (SAPI5 directo)
        self._backend = None         # "pyttsx3" | "win32com" | None
        self._available = False

        self._voice_queue = queue.Queue()
        self._worker_thread = None
        self._running = True
        self._ready = threading.Event()

        self._current_voice_id = None
        self._available_voices = {}
        self._voice_gender = "female"
        self._rate = 170
        self._volume = 1.0
        self._enabled = True

        self._worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker_thread.start()
        # Esperar a que el hilo worker inicialice el motor para que
        # is_available() sea correcto desde el primer momento.
        self._ready.wait(timeout=8.0)

    # ══════════════════════════════════════════════════════════════
    #  Inicialización (dentro del hilo worker)
    # ══════════════════════════════════════════════════════════════

    def _init_engine(self):
        """Crea el motor TTS en el hilo worker, con COM inicializado."""
        if pythoncom is not None:
            try:
                pythoncom.CoInitialize()
            except Exception:
                pass

        # Backend 1: SAPI5 directo (mas fiable para reproducir audio real).
        if _win32client is not None:
            try:
                self._com_voice = _win32client.Dispatch("SAPI.SpVoice")
                self._backend = "win32com"
                self._com_voice.Rate = self._rate_to_sapi(self._rate)
                self._com_voice.Volume = int(self._volume * 100)
                self._enumerate_voices_com()
                self._select_voice_by_gender(self._voice_gender)
                self._available = True
                print(f"TTS (SAPI5 directo) listo. Voces disponibles: "
                      f"{len(self._available_voices)}")
                return
            except Exception as e:
                print(f"SAPI5 directo no disponible: {e}")
                self._com_voice = None
                self._backend = None

        # Backend 2: pyttsx3
        if pyttsx3 is not None:
            try:
                self._engine = pyttsx3.init()
                self._backend = "pyttsx3"
                self._engine.setProperty('rate', self._rate)
                self._engine.setProperty('volume', self._volume)
                self._enumerate_voices()
                self._select_voice_by_gender(self._voice_gender)
                self._available = True
                print(f"TTS (pyttsx3) listo. Voces disponibles: "
                      f"{len(self._available_voices)}")
                return
            except Exception as e:
                print(f"pyttsx3 no disponible: {e}")
                self._engine = None
                self._backend = None

        self._available = False
        print("TTS no disponible: no se encontraron voces de Windows (SAPI5).")

    def _enumerate_voices(self):
        """Enumera voces disponibles usando pyttsx3."""
        self._available_voices = {}
        try:
            for voice in self._engine.getProperty('voices'):
                voice_id = voice.id
                name = voice.name
                languages = [str(code).lower()
                             for code in (getattr(voice, 'languages', None) or [])]
                is_spanish = (_is_spanish(name, voice_id)
                              or any(code.startswith('es') for code in languages if code))
                self._available_voices[voice_id] = {
                    'name': name,
                    'gender': _guess_gender(name),
                    'id': voice_id,
                    'spanish': is_spanish,
                }
        except Exception as e:
            print(f"Error al enumerar voces (pyttsx3): {e}")

    def _enumerate_voices_com(self):
        """Enumera voces disponibles usando SAPI5 directo."""
        self._available_voices = {}
        try:
            for v in self._com_voice.GetVoices():
                voice_id = v.Id
                name = v.GetDescription()
                self._available_voices[voice_id] = {
                    'name': name,
                    'gender': _guess_gender(name),
                    'id': voice_id,
                    'spanish': _is_spanish(name, voice_id),
                }
        except Exception as e:
            print(f"Error al enumerar voces (SAPI5): {e}")

    def _select_voice_by_gender(self, gender):
        """Selecciona la mejor voz del género indicado, prefiriendo español."""
        candidates = [info for info in self._available_voices.values()
                      if info['gender'] == gender]
        if not candidates:
            candidates = list(self._available_voices.values())
        if not candidates:
            return

        selected = next((info for info in candidates if info.get('spanish')),
                        candidates[0])
        self._apply_voice_id(selected['id'])

    def _apply_voice_id(self, voice_id):
        """Aplica una voz concreta al backend activo."""
        if voice_id not in self._available_voices:
            return False
        try:
            if self._backend == "pyttsx3" and self._engine is not None:
                self._engine.setProperty('voice', voice_id)
            elif self._backend == "win32com" and self._com_voice is not None:
                for v in self._com_voice.GetVoices():
                    if v.Id == voice_id:
                        self._com_voice.Voice = v
                        break
            self._current_voice_id = voice_id
            info = self._available_voices[voice_id]
            self._voice_gender = info['gender']
            print(f"Voz seleccionada: {info['name']} ({info['gender']})")
            return True
        except Exception as e:
            print(f"Error al seleccionar voz: {e}")
            return False

    @staticmethod
    def _rate_to_sapi(rate):
        """Convierte palabras por minuto (pyttsx3) a la escala -10..10 de SAPI."""
        sapi = round((rate - 170) / 20)
        return max(-10, min(10, sapi))

    # ══════════════════════════════════════════════════════════════
    #  Worker
    # ══════════════════════════════════════════════════════════════

    def _worker_loop(self):
        """Procesa la cola de voz dentro del hilo con COM inicializado."""
        self._init_engine()
        self._ready.set()

        while self._running:
            try:
                item = self._voice_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            if item is None:  # señal de parada
                break

            kind = item[0]
            try:
                if kind == "speak":
                    _, text, on_done, done_event = item
                    success = False
                    if self._enabled:
                        success = self._speak_now(text)
                    if on_done:
                        try:
                            on_done(success)
                        except Exception as e:
                            print(f"Error en callback TTS: {e}")
                    if done_event is not None:
                        done_event.set()
                elif kind == "voice_gender":
                    self._voice_gender = item[1]
                    self._select_voice_by_gender(item[1])
                elif kind == "voice_id":
                    self._apply_voice_id(item[1])
                elif kind == "rate":
                    self._rate = item[1]
                    if self._backend == "pyttsx3" and self._engine is not None:
                        self._engine.setProperty('rate', self._rate)
                    elif self._backend == "win32com" and self._com_voice is not None:
                        self._com_voice.Rate = self._rate_to_sapi(self._rate)
                elif kind == "volume":
                    self._volume = item[1]
                    if self._backend == "pyttsx3" and self._engine is not None:
                        self._engine.setProperty('volume', self._volume)
                    elif self._backend == "win32com" and self._com_voice is not None:
                        self._com_voice.Volume = int(self._volume * 100)
            except Exception as e:
                print(f"Error en worker TTS: {e}")

        self._shutdown_engine()

    def _speak_now(self, text):
        """Reproduce el texto de forma sincrona. Retorna True si tuvo exito."""
        if not text or not text.strip():
            return False
        try:
            if self._backend == "win32com" and self._com_voice is not None:
                self._com_voice.Speak(text)
                return True
            if self._backend == "pyttsx3" and self._engine is not None:
                self._engine.say(text)
                self._engine.runAndWait()
                return True
        except Exception as e:
            print(f"Error al reproducir voz: {e}")
        return False

    def _shutdown_engine(self):
        try:
            if self._engine is not None:
                self._engine.stop()
        except Exception:
            pass
        if pythoncom is not None:
            try:
                pythoncom.CoUninitialize()
            except Exception:
                pass

    # ══════════════════════════════════════════════════════════════
    #  API pública
    # ══════════════════════════════════════════════════════════════

    def get_available_voices(self):
        """Retorna las voces disponibles agrupadas por género."""
        male, female, other = [], [], []
        for info in self._available_voices.values():
            if info['gender'] == 'male':
                male.append(info)
            elif info['gender'] == 'female':
                female.append(info)
            else:
                other.append(info)
        return {'male': male, 'female': female, 'other': other}

    def set_voice_by_gender(self, gender):
        """Cambia la voz por género ('male' o 'female')."""
        if gender not in ('male', 'female'):
            return False
        self._voice_gender = gender
        self._voice_queue.put(("voice_gender", gender))
        return True

    def set_voice_by_id(self, voice_id):
        """Cambia la voz por ID específico."""
        if voice_id not in self._available_voices:
            return False
        self._voice_queue.put(("voice_id", voice_id))
        return True

    def set_rate(self, rate):
        """Cambia la velocidad del habla (palabras por minuto)."""
        self._rate = rate
        self._voice_queue.put(("rate", rate))

    def set_volume(self, volume):
        """Cambia el volumen (0.0 a 1.0)."""
        self._volume = max(0.0, min(1.0, volume))
        self._voice_queue.put(("volume", self._volume))

    def set_enabled(self, enabled):
        """Activa/desactiva el TTS."""
        self._enabled = enabled

    def is_enabled(self):
        """Retorna si el TTS está habilitado."""
        return self._enabled

    def is_available(self):
        """Retorna si hay un motor TTS funcional."""
        return self._available

    def speak(self, text, on_done=None):
        """Añade texto a la cola para ser hablado (no bloquea la UI)."""
        if not self._enabled or not self._available or not text or not text.strip():
            return False
        self._voice_queue.put(("speak", text, on_done, None))
        return True

    def speak_sync(self, text):
        """Habla el texto de forma síncrona (bloqueante)."""
        if not self._enabled or not self._available or not text or not text.strip():
            return
        done = threading.Event()
        self._voice_queue.put(("speak", text, None, done))
        done.wait(timeout=60.0)

    def stop(self):
        """Detiene el TTS y libera recursos."""
        self._running = False
        self._voice_queue.put(None)
        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=2.0)
        print("TTS detenido.")

    def get_current_voice_info(self):
        """Retorna información de la voz actual."""
        if self._current_voice_id and self._current_voice_id in self._available_voices:
            return self._available_voices[self._current_voice_id]
        return None


# Instancia global para uso fácil
_global_tts = None


def get_tts_manager():
    """Retorna la instancia global del gestor TTS."""
    global _global_tts
    if _global_tts is None:
        _global_tts = TTSManager()
    return _global_tts
