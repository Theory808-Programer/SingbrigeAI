@echo off
REM ============================================================
REM  SignBridge AI - Lanzador del reconocimiento simple
REM  (recognize_gui.py)
REM
REM  Doble clic en este archivo para abrir la aplicacion.
REM  Usa pythonw.exe, por lo que NO aparece ventana de consola.
REM
REM  Es la version ligera: solo reconoce senas con el modelo ya
REM  entrenado. No permite capturar datos ni entrenar.
REM ============================================================
setlocal
cd /d "%~dp0"

set "SCRIPT=recognize_gui.py"

if not exist "%~dp0%SCRIPT%" (
    echo.
    echo   [ERROR] No se encontro "%SCRIPT%" junto a este archivo.
    echo.
    pause
    exit /b 1
)

if not exist "%~dp0modelo\model_config.json" (
    echo.
    echo   [AVISO] No hay ningun modelo entrenado todavia.
    echo   Ve a la pestana "Entrenamiento" de la aplicacion completa
    echo   para entrenar uno antes de usar el reconocimiento.
    echo.
    pause
)

REM --- Localiza pythonw.exe (interprete sin ventana) ---
set "PYW="
for %%I in (pythonw.exe) do if not defined PYW set "PYW=%%~$PATH:I"
if not defined PYW for /d %%D in ("%LocalAppData%\Programs\Python\Python3*") do if exist "%%~fD\pythonw.exe" set "PYW=%%~fD\pythonw.exe"
if not defined PYW for /d %%D in ("C:\Python3*") do if exist "%%~fD\pythonw.exe" set "PYW=%%~fD\pythonw.exe"

if not defined PYW (
    echo.
    echo   [ERROR] No se encontro pythonw.exe en este equipo.
    echo.
    echo   Instala Python 3.10 o superior desde https://python.org
    echo   y marca la casilla "Add Python to PATH" al instalar.
    echo.
    pause
    exit /b 1
)

echo Iniciando SignBridge AI ^(reconocimiento simple^). La ventana aparecera en unos segundos.
start "" "%PYW%" "%~dp0%SCRIPT%"

endlocal
exit /b 0
