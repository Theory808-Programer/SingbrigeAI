@echo off
REM ============================================================
REM  SignBridge AI - Lanzador del menu de consola (main.py)
REM  Doble clic en este archivo para abrir el menu interactivo.
REM  Esta version SI muestra una ventana de consola, porque el
REM  menu principal es de texto.
REM ============================================================
setlocal
cd /d "%~dp0"
chcp 65001 >nul

set "SCRIPT=main.py"

if not exist "%~dp0%SCRIPT%" (
    echo.
    echo   [ERROR] No se encontro "%SCRIPT%" junto a este archivo.
    echo.
    pause
    exit /b 1
)

REM --- Localiza python.exe ---
set "PY="
for %%I in (python.exe) do if not defined PY set "PY=%%~$PATH:I"
if not defined PY for /d %%D in ("%LocalAppData%\Programs\Python\Python3*") do if exist "%%~fD\python.exe" set "PY=%%~fD\python.exe"
if not defined PY for /d %%D in ("C:\Python3*") do if exist "%%~fD\python.exe" set "PY=%%~fD\python.exe"

if not defined PY (
    echo.
    echo   [ERROR] No se encontro python.exe en este equipo.
    echo.
    echo   Instala Python 3.10 o superior desde https://python.org
    echo   y marca la casilla "Add Python to PATH" al instalar.
    echo.
    pause
    exit /b 1
)

"%PY%" "%~dp0%SCRIPT%"

echo.
echo   [El programa ha terminado. Puedes cerrar esta ventana con la X.]
pause

endlocal
exit /b 0
