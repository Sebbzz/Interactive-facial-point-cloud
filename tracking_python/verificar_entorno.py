#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verificar_entorno.py

Verificador e instalador de requisitos para el Módulo 3 · Sistemas Generativos
Taller MOMO · Código Creativo para Animadores

Este script realiza siete verificaciones:
    1. Versión de Python compatible (recomendado 3.10 o 3.11).
    2. pip disponible.
    3. Paquetes requeridos: mediapipe, opencv-python, python-osc, numpy.
    4. Modelos .task de MediaPipe (face_landmarker, hand_landmarker).
    5. Cámara funcional.
    6. Envío OSC de prueba (localhost:9005).
    7. Puerto 9005 libre (para que Processing pueda escuchar).

En los pasos 3 y 4 ofrece instalar o descargar lo que falte,
pidiendo confirmación al usuario antes de cualquier acción.

Autor: Diego Beltrán
Uso:   python verificar_entorno.py
"""

import os
import sys
import socket
import platform
import subprocess
import urllib.request
from pathlib import Path


# ─────────────────────────────────────────────────────────────
# Salida con colores ANSI (fallback silencioso si no soporta)
# ─────────────────────────────────────────────────────────────

def _habilitar_ansi_windows():
    """En Windows 10+ los códigos ANSI requieren activar el modo virtual terminal."""
    if platform.system() != "Windows":
        return
    try:
        import ctypes
        kernel32 = ctypes.windll.kernel32
        kernel32.SetConsoleMode(kernel32.GetStdHandle(-11), 7)
    except Exception:
        pass


_habilitar_ansi_windows()

CLEAR  = "\033[0m"
GREEN  = "\033[92m"
YELLOW = "\033[93m"
RED    = "\033[91m"
CYAN   = "\033[96m"
BOLD   = "\033[1m"


def ok(msg):    print(f"{GREEN}  [OK]{CLEAR} {msg}")
def warn(msg):  print(f"{YELLOW}  [!!]{CLEAR} {msg}")
def err(msg):   print(f"{RED}  [XX]{CLEAR} {msg}")
def info(msg):  print(f"{CYAN}   ->{CLEAR} {msg}")


def titulo(msg):
    print(f"\n{BOLD}{CYAN}== {msg} =={CLEAR}")


def preguntar_si_no(pregunta):
    """Devuelve True si el usuario responde afirmativo."""
    resp = input(f"\n{CYAN}?  {pregunta} [s/N] {CLEAR}").strip().lower()
    return resp in ("s", "si", "sí", "y", "yes")


# ─────────────────────────────────────────────────────────────
# Definiciones del proyecto
# ─────────────────────────────────────────────────────────────

PAQUETES = [
    ("mediapipe",    "mediapipe"),
    ("opencv-python", "cv2"),
    ("python-osc",   "pythonosc"),
    ("numpy",        "numpy"),
]

MODELOS = {
    "face_landmarker.task":
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
        "face_landmarker/float16/1/face_landmarker.task",
    "hand_landmarker.task":
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
        "hand_landmarker/float16/1/hand_landmarker.task",
}

CARPETA_MODELOS = Path("modelos")
PUERTO_OSC = 9005  # debe coincidir con Main.py y EspejoGenerativo.pde / CanvasDualFacial.pde


# ─────────────────────────────────────────────────────────────
# Pasos de verificación
# ─────────────────────────────────────────────────────────────

def paso_python():
    titulo("1. Versión de Python")
    v = sys.version_info
    print(f"   Detectado: Python {v.major}.{v.minor}.{v.micro}")
    print(f"   Ejecutable: {sys.executable}")

    if v.major != 3 or v.minor < 10:
        err(f"Se requiere Python 3.10 u 3.11 (detectado {v.major}.{v.minor}).")
        info("Descargue Python 3.11 desde https://www.python.org/downloads/")
        return False

    if v.minor >= 12:
        warn(f"Python {v.major}.{v.minor} puede tener incompatibilidad con MediaPipe.")
        info("Si algo falla más adelante, instale Python 3.11 en paralelo.")
        return True

    ok(f"Python {v.major}.{v.minor} es compatible con MediaPipe.")
    return True


def paso_pip():
    titulo("2. pip")
    try:
        import pip  # noqa: F401
        ok("pip disponible.")
        return True
    except ImportError:
        err("pip no encontrado.")
        info("Reinstale Python asegurándose de marcar 'Add pip' durante la instalación.")
        return False


def _paquete_instalado(modulo):
    try:
        __import__(modulo)
        return True
    except ImportError:
        return False


def paso_paquetes():
    titulo("3. Paquetes Python")
    faltantes = []
    for pip_name, import_name in PAQUETES:
        if _paquete_instalado(import_name):
            ok(f"{pip_name}")
        else:
            warn(f"{pip_name} — no instalado")
            faltantes.append(pip_name)

    if not faltantes:
        return True

    if not preguntar_si_no("¿Instalar los paquetes faltantes ahora?"):
        warn("Instalación omitida. Sin estos paquetes el proyecto no correrá.")
        return False

    for p in faltantes:
        info(f"Instalando {p} ...")
        r = subprocess.run(
            [sys.executable, "-m", "pip", "install", "--upgrade", p]
        )
        if r.returncode != 0:
            err(f"Error instalando {p}.")
            info(f"Reintente manualmente: python -m pip install {p}")
            return False

    ok("Paquetes instalados.")
    return True


def paso_modelos():
    titulo("4. Modelos MediaPipe (.task)")
    CARPETA_MODELOS.mkdir(exist_ok=True)
    print(f"   Carpeta: {CARPETA_MODELOS.resolve()}")

    faltantes = {}
    for nombre, url in MODELOS.items():
        ruta = CARPETA_MODELOS / nombre
        if ruta.exists() and ruta.stat().st_size > 1024:
            ok(f"{nombre} ({ruta.stat().st_size // 1024} KB)")
        else:
            warn(f"{nombre} — falta")
            faltantes[nombre] = url

    if not faltantes:
        return True

    if not preguntar_si_no("¿Descargar los modelos faltantes ahora?"):
        warn("Descarga omitida. Sin los .task MediaPipe no detectará rostros ni manos.")
        info("Puede descargarlos manualmente desde https://ai.google.dev/edge/mediapipe/solutions")
        return False

    for nombre, url in faltantes.items():
        info(f"Descargando {nombre} ...")
        try:
            urllib.request.urlretrieve(url, CARPETA_MODELOS / nombre)
            ok(f"{nombre} descargado.")
        except Exception as e:
            err(f"Error descargando {nombre}: {e}")
            info(f"URL: {url}")
            return False
    return True


def paso_camara():
    titulo("5. Cámara")
    try:
        import cv2
    except ImportError:
        err("opencv no está instalado. Vuelva al paso 3.")
        return False

    info("Abriendo cámara (esto puede tardar 1-3 segundos) ...")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        err("No se pudo abrir la cámara.")
        info("Causas frecuentes:")
        info("  - Cámara ocupada por Zoom, Teams, Meet o el navegador.")
        info("  - Permisos de cámara denegados al terminal o al IDE.")
        info("  - En macOS: Ajustes > Privacidad > Cámara.")
        info("  - En Windows: Configuración > Privacidad > Cámara.")
        return False

    ret, frame = cap.read()
    cap.release()

    if not ret or frame is None:
        err("La cámara se abrió pero no devolvió imagen.")
        info("Revise permisos del sistema operativo.")
        return False

    h, w = frame.shape[:2]
    ok(f"Cámara funcional. Resolución: {w} x {h}")
    return True


def paso_osc_envio():
    titulo("6. Envío OSC de prueba")
    try:
        from pythonosc.udp_client import SimpleUDPClient
    except ImportError:
        err("python-osc no está instalado. Vuelva al paso 3.")
        return False

    try:
        c = SimpleUDPClient("127.0.0.1", PUERTO_OSC)
        c.send_message("/verificacion", 1)
        ok(f"Mensaje /verificacion enviado a 127.0.0.1:{PUERTO_OSC}")
        info("Este envío no requiere que Processing esté escuchando.")
        info("Solo confirma que python-osc puede formar y enviar paquetes UDP.")
        return True
    except Exception as e:
        err(f"Error al enviar OSC: {e}")
        return False


def paso_puerto():
    titulo(f"7. Puerto {PUERTO_OSC}")
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.bind(("127.0.0.1", PUERTO_OSC))
        s.close()
        ok(f"Puerto {PUERTO_OSC} libre. Processing podrá escuchar aquí.")
        return True
    except OSError:
        warn(f"Puerto {PUERTO_OSC} está ocupado por otro proceso.")
        info("Cierre otras ventanas de Processing o reinicie el equipo.")
        return False


# ─────────────────────────────────────────────────────────────
# Resumen
# ─────────────────────────────────────────────────────────────

def resumen(resultados):
    titulo("Resumen final")
    total = len(resultados)
    completos = sum(1 for r in resultados.values() if r)

    for nombre, estado in resultados.items():
        (ok if estado else err)(nombre)

    print()
    if completos == total:
        print(f"{BOLD}{GREEN}== Entorno listo para el Módulo 3. =={CLEAR}\n")
        info("Continúe con la Guía de Instalación para conectar Main.py con Processing.")
    else:
        print(f"{BOLD}{YELLOW}== {completos}/{total} pasos completos. =={CLEAR}\n")
        info("Corrija los pasos marcados con [XX] y vuelva a correr el verificador.")


# ─────────────────────────────────────────────────────────────
# Entrada principal
# ─────────────────────────────────────────────────────────────

def main():
    print(f"{BOLD}{CYAN}")
    print("=" * 55)
    print("  VERIFICADOR DE ENTORNO  ·  MÓDULO 3")
    print("  Sistemas Generativos  ·  Taller MOMO")
    print("=" * 55)
    print(f"{CLEAR}")
    print(f"Sistema operativo: {platform.system()} {platform.release()}")
    print(f"Directorio actual: {Path.cwd()}")

    resultados = {}
    resultados["Python 3.10/3.11"] = paso_python()
    resultados["pip"]              = paso_pip()
    resultados["Paquetes"]         = paso_paquetes()
    resultados["Modelos .task"]    = paso_modelos()
    resultados["Cámara"]           = paso_camara()
    resultados["Envío OSC"]        = paso_osc_envio()
    resultados["Puerto libre"]     = paso_puerto()

    resumen(resultados)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print(f"\n{YELLOW}Cancelado por el usuario.{CLEAR}")
        sys.exit(1)
