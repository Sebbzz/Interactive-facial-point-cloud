@echo off
REM ============================================================
REM  verificar_entorno.bat
REM  Launcher para Windows del verificador del Modulo 3
REM  Taller MOMO - Codigo Creativo para Animadores
REM ============================================================

setlocal
chcp 65001 >nul

echo.
echo ============================================================
echo   Verificador de entorno - Modulo 3 (Windows)
echo ============================================================
echo.

REM Ubicarse en la carpeta del .bat para que las rutas relativas
REM (modelos/, verificar_entorno.py) funcionen sin importar
REM desde donde se invoque el archivo.
cd /d "%~dp0"

REM Intentar el lanzador oficial de Python (py -3) primero
where py >nul 2>&1
if %errorlevel% == 0 (
    py -3 verificar_entorno.py
    goto :fin
)

REM Alternativa: python en el PATH
where python >nul 2>&1
if %errorlevel% == 0 (
    python verificar_entorno.py
    goto :fin
)

echo [ERROR] Python no esta instalado o no esta en el PATH.
echo.
echo Descargue Python 3.11 desde:
echo    https://www.python.org/downloads/
echo.
echo IMPORTANTE: Durante la instalacion marque la casilla
echo    "Add Python to PATH"
echo antes de continuar.
echo.

:fin
echo.
pause
endlocal
