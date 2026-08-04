#!/bin/bash
# ============================================================
#  verificar_entorno.sh
#  Launcher para macOS/Linux del verificador del Módulo 3
#  Taller MOMO — Código Creativo para Animadores
# ============================================================

echo ""
echo "============================================================"
echo "   Verificador de entorno · Módulo 3 (macOS / Linux)"
echo "============================================================"
echo ""

# Ubicarse en la carpeta del .sh para que las rutas relativas
# funcionen sin importar desde dónde se invoque.
cd "$(dirname "$0")"

# Preferir python3.11 si existe (evita problemas con MediaPipe en 3.12+)
if command -v python3.11 &> /dev/null; then
    python3.11 verificar_entorno.py
elif command -v python3.10 &> /dev/null; then
    python3.10 verificar_entorno.py
elif command -v python3 &> /dev/null; then
    python3 verificar_entorno.py
elif command -v python &> /dev/null; then
    python verificar_entorno.py
else
    echo "[ERROR] Python no está instalado."
    echo ""
    echo "Instale Python 3.11 desde:"
    echo "   https://www.python.org/downloads/"
    echo ""
    echo "O con Homebrew (macOS):"
    echo "   brew install python@3.11"
    echo ""
fi

echo ""
read -p "Presione Enter para cerrar..."
