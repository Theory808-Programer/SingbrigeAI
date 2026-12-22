"""
SignBridge AI - Sistema de Reconocimiento de Lengua de Señas
Punto de entrada principal con interfaz grafica o linea de comandos.
"""

import sys
import os

# La consola de Windows suele usar cp1252/cp437, que no incluyen los
# caracteres de caja del banner. Forzamos UTF-8 con reemplazo para que
# el menu se muestre siempre, tenga o no consola.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

def print_banner():
    print("""
    ╔══════════════════════════════════════════════════╗
    ║                                                  ║
    ║                                                  ║
    ║    Bridge AI - Reconocimiento de Señas           ║
    ║                                                  ║
    ╠══════════════════════════════════════════════════╣
    ║  1. Interfaz completa (GUI)                      ║
    ║  2. Solo Reconocimiento (GUI simple)             ║
    ║  3. Modo consola (CLI)                           ║
    ║  0. Salir                                        ║
    ╚══════════════════════════════════════════════════╝
    """)


def print_cli_banner():
    print("""
    ╔══════════════════════════════════════════════════╗
    ║          Modo Consola (CLI)                      ║
    ╠══════════════════════════════════════════════════╣
    ║  1. Recolectar datos                             ║
    ║  2. Entrenar modelo                              ║
    ║  3. Reconocer señas en tiempo real               ║
    ║  4. Verificar entorno                            ║
    ║  0. Volver                                       ║
    ╚══════════════════════════════════════════════════╝
    """)


def check_environment():
    """Verifica que las dependencias estén instaladas."""
    deps = {
        "cv2": "opencv-python",
        "mediapipe": "mediapipe",
        "numpy": "numpy",
        "sklearn": "scikit-learn",
        "matplotlib": "matplotlib",
        "PIL": "Pillow",
    }

    print("\n  Verificando dependencias...\n")
    all_ok = True

    for module, package in deps.items():
        try:
            mod = __import__(module)
            version = getattr(mod, "__version__", "OK")
            print(f"    [OK] {package:25s} {version}")
        except ImportError:
            print(f"    [FALTA] {package:25s} -> pip install {package}")
            all_ok = False

    try:
        import cv2
        cap = cv2.VideoCapture(0)
        if cap.isOpened():
            print(f"\n    [OK] Camara detectada")
            cap.release()
        else:
            print(f"\n    [WARN] Camara no disponible")
    except Exception:
        print(f"\n    [WARN] No se pudo verificar la camara")

    model_dir = os.path.join(os.path.dirname(__file__), "modelo")
    config_path = os.path.join(model_dir, "model_config.json")
    if os.path.exists(config_path):
        import json
        with open(config_path, encoding="utf-8") as f:
            config = json.load(f)
        grupos = config.get("grupos")
        if grupos:
            for group, info in grupos.items():
                print(f"    [OK] Modelo '{group}': {info['model_name']}")
                print(f"         Accuracy: {info['test_accuracy']*100:.1f}%")
                print(f"         Clases: {', '.join(info.get('class_names', []))}")
        else:
            print(f"    [OK] Modelo entrenado: {config['model_name']}")
            print(f"         Accuracy: {config['test_accuracy']*100:.1f}%")
            print(f"         Clases: {', '.join(config['class_names'])}")
    else:
        print(f"    [INFO] No hay modelo entrenado aun")

    data_dir = os.path.join(os.path.dirname(__file__), "Datos_Señas")
    if os.path.exists(data_dir):
        classes = [d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))]
        for cls in classes:
            cls_dir = os.path.join(data_dir, cls)
            samples = [d for d in os.listdir(cls_dir) if os.path.isdir(os.path.join(cls_dir, d))]
            print(f"    [OK] Clase '{cls}': {len(samples)} muestras")
    else:
        print(f"    [INFO] Directorio de datos no encontrado")

    print()
    if all_ok:
        print("  Todas las dependencias estan instaladas.")
    else:
        print("  Instala las dependencias faltantes con:")
        print("    pip install -r requirements.txt")
    print()


def launch_gui():
    """Lanza la interfaz grafica completa."""
    try:
        from gui import main as gui_main
        gui_main()
    except ImportError as e:
        print(f"\n  Error al importar la GUI: {e}")
        print("  Asegurate de tener Pillow instalado: pip install Pillow")
    except Exception as e:
        print(f"\n  Error al iniciar la GUI: {e}")


def launch_recognize_gui():
    """Lanza la interfaz simple de solo reconocimiento."""
    try:
        from recognize_gui import RecognizeApp
        app = RecognizeApp()
        app.run()
    except ImportError as e:
        print(f"\n  Error al importar: {e}")
        print("  Asegurate de tener Pillow y scikit-learn instalados.")
    except Exception as e:
        print(f"\n  Error al iniciar: {e}")


def cli_mode():
    """Modo consola."""
    while True:
        print_cli_banner()
        try:
            choice = input("  Selecciona una opcion: ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if choice == "1":
            from collect_data import DataCollector
            collector = DataCollector()
            try:
                collector.run()
            except KeyboardInterrupt:
                collector.cleanup()

        elif choice == "2":
            from train_model import main as train_main
            train_main()

        elif choice == "3":
            from recognize import SignRecognizer
            recognizer = SignRecognizer()
            try:
                recognizer.run()
            except KeyboardInterrupt:
                recognizer.cleanup()

        elif choice == "4":
            check_environment()

        elif choice == "0":
            break

        else:
            print("  Opcion no valida.\n")


def main():
    print_banner()

    while True:
        try:
            choice = input("  Selecciona una opcion: ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if choice == "1":
            launch_gui()
            break

        elif choice == "2":
            launch_recognize_gui()
            break

        elif choice == "3":
            cli_mode()
            print_banner()

        elif choice == "0":
            print("\n  Saliendo...\n")
            break

        else:
            print("  Opcion no valida.\n")


if __name__ == "__main__":
    main()
