import time
import math
import cv2
import numpy as np
import mediapipe as mp
import os
from pathlib import Path

from pythonosc.udp_client import SimpleUDPClient
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# =========================================================
# CONFIG
# =========================================================
SCRIPT_DIR = Path(__file__).resolve().parent
MODEL_PATH = SCRIPT_DIR / "models" / "face_landmarker.task"

print("MODEL_PATH:", MODEL_PATH)
print("EXISTS:    ", os.path.exists(MODEL_PATH))

OSC_IP   = "127.0.0.1"
OSC_PORT = 9005   # puerto dedicado PROPIOCEPTO_PROTOTIPO_001A / SCRIPT_005

CAMERA_INDEX  = 0
CAMERA_WIDTH  = 640
CAMERA_HEIGHT = 480

# Relevo de video hacia CanvasDualFacial.pde: Python es el UNICO dueno
# de la camara fisica (algunos drivers no permiten un segundo lector
# simultaneo -- Processing abriendo su propia Capture ademas de esta
# causaba que cap.read() fallara aqui). En vez de eso, cada frame se
# vuelca a un .jpg compartido; Processing lo lee con loadImage() y
# nunca toca el dispositivo de camara.
FRAME_SHARE_DIR  = SCRIPT_DIR.parent / "frame_share"
FRAME_SHARE_PATH = FRAME_SHARE_DIR / "latest.jpg"
FRAME_SHARE_TMP  = FRAME_SHARE_DIR / "latest.tmp.jpg"
JPEG_QUALITY     = 80

# Malla facial base enviada por OSC para CanvasDualFacial (Canvas 1 / Canvas 2).
# 468 = landmarks del ovalo facial base, sin los 10 puntos de iris.
# Debe coincidir con los indices usados en Topology.pde (MESH_EDGES).
MESH_LANDMARK_COUNT = 468

# Suavizado independiente por categoría:
# valores bajos = más responsivo / valores altos = más suave y lento
SMOOTH_POSE       = 0.20   # posición y rotación de cabeza
SMOOTH_EXPRESSION = 0.30   # blendshapes de expresión facial


# =========================================================
# LANDMARKS CLAVE (índices del mapa de 478 puntos)
# =========================================================
NOSE_TIP    = 1
FACE_LEFT   = 234    # extremo izquierdo del rostro
FACE_RIGHT  = 454    # extremo derecho del rostro
CHIN        = 152    # mentón
FOREHEAD    = 10     # frente


# =========================================================
# BLENDSHAPES A EXPONER
# Selección de los 52 disponibles, priorizando los que
# componen el vocabulario expresivo del animador.
# =========================================================
BLENDSHAPES_TO_SEND = {
    # --- OJOS ---
    "eyeBlinkLeft"    : "/face/eye/blink",     # índice L en lista de 2
    "eyeBlinkRight"   : "/face/eye/blink",     # índice R en lista de 2
    "eyeWideLeft"     : "/face/eye/wide",
    "eyeWideRight"    : "/face/eye/wide",
    "eyeSquintLeft"   : "/face/eye/squint",
    "eyeSquintRight"  : "/face/eye/squint",

    # --- CEJAS ---
    "browDownLeft"    : "/face/brow/down",
    "browDownRight"   : "/face/brow/down",
    "browInnerUp"     : "/face/brow/innerUp",
    "browOuterUpLeft" : "/face/brow/outerUp",
    "browOuterUpRight": "/face/brow/outerUp",

    # --- BOCA ---
    "jawOpen"         : "/face/mouth/open",
    "mouthSmileLeft"  : "/face/mouth/smile",
    "mouthSmileRight" : "/face/mouth/smile",
    "mouthFrownLeft"  : "/face/mouth/frown",
    "mouthFrownRight" : "/face/mouth/frown",
    "mouthPucker"     : "/face/mouth/pucker",
    "mouthFunnel"     : "/face/mouth/funnel",

    # --- MEJILLAS Y NARIZ ---
    "cheekPuff"       : "/face/cheek/puff",
    "noseSneerLeft"   : "/face/nose/sneer",
    "noseSneerRight"  : "/face/nose/sneer",
}

# Blendshapes agrupados por namespace OSC para el envío por pares [L, R]
PAIRED_BLENDSHAPES = {
    "/face/eye/blink"   : ("eyeBlinkLeft",     "eyeBlinkRight"),
    "/face/eye/wide"    : ("eyeWideLeft",       "eyeWideRight"),
    "/face/eye/squint"  : ("eyeSquintLeft",     "eyeSquintRight"),
    "/face/brow/down"   : ("browDownLeft",      "browDownRight"),
    "/face/brow/outerUp": ("browOuterUpLeft",   "browOuterUpRight"),
    "/face/mouth/smile" : ("mouthSmileLeft",    "mouthSmileRight"),
    "/face/mouth/frown" : ("mouthFrownLeft",    "mouthFrownRight"),
    "/face/nose/sneer"  : ("noseSneerLeft",     "noseSneerRight"),
}

# Blendshapes que se envían como valor único
SCALAR_BLENDSHAPES = {
    "/face/brow/innerUp"  : "browInnerUp",
    "/face/mouth/open"    : "jawOpen",
    "/face/mouth/pucker"  : "mouthPucker",
    "/face/mouth/funnel"  : "mouthFunnel",
    "/face/cheek/puff"    : "cheekPuff",
}


# =========================================================
# HELPERS
# =========================================================
def lerp(a, b, t):
    return a + (b - a) * t


def clamp(value, min_val, max_val):
    return max(min_val, min(value, max_val))


def rotation_matrix_to_euler(R):
    """
    Extrae ángulos de Euler (yaw, pitch, roll) en grados
    desde una matriz de rotación 3x3.

    Sistema de coordenadas MediaPipe (mano derecha):
      X → derecha del rostro
      Y → arriba
      Z → hacia la cámara

    Yaw   (Y) : rotación izquierda/derecha   → neg=izq, pos=der
    Pitch (X) : inclinación arriba/abajo     → neg=arriba, pos=abajo
    Roll  (Z) : ladeado izquierda/derecha    → neg=der, pos=izq
    """
    sy = math.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
    singular = sy < 1e-6

    if not singular:
        pitch = math.atan2(R[2, 1], R[2, 2])
        yaw   = math.atan2(-R[2, 0], sy)
        roll  = math.atan2(R[1, 0], R[0, 0])
    else:
        pitch = math.atan2(-R[1, 2], R[1, 1])
        yaw   = math.atan2(-R[2, 0], sy)
        roll  = 0.0

    return math.degrees(yaw), math.degrees(pitch), math.degrees(roll)


def build_blendshape_dict(face_blendshapes):
    """
    Convierte la lista de blendshapes de MediaPipe en un
    diccionario {nombre: score} para acceso eficiente por nombre.
    """
    return {bs.category_name: bs.score for bs in face_blendshapes}


def smooth_dict(state, key, target, t):
    """Aplica lerp al valor almacenado en state[key] y retorna el suavizado."""
    state[key] = lerp(state[key], target, t)
    return state[key]


def build_mesh_flat(landmarks):
    """
    Aplana los primeros MESH_LANDMARK_COUNT landmarks en una lista
    [x0, y0, z0, x1, y1, z1, ...] normalizada (0-1 en x/y, z relativo).
    Sin suavizado: es una foto cruda del frame, pensada para que
    CanvasDualFacial la congele como pose editable.
    """
    flat = []
    for lm in landmarks[:MESH_LANDMARK_COUNT]:
        flat.append(float(lm.x))
        flat.append(float(lm.y))
        flat.append(float(lm.z))
    return flat


# =========================================================
# ESTADO SUAVIZADO
# Se inicializa aquí para que sea claro qué valores
# persisten entre frames.
# =========================================================
def init_smooth_state():
    state = {
        # Posición y rotación de cabeza
        "head_x": 0.5,
        "head_y": 0.5,
        "yaw"   : 0.0,
        "pitch" : 0.0,
        "roll"  : 0.0,
    }
    # Inicializar todos los blendshapes en 0.0
    all_bs_names = set()
    for L, R in PAIRED_BLENDSHAPES.values():
        all_bs_names.update([L, R])
    for bs_name in SCALAR_BLENDSHAPES.values():
        all_bs_names.add(bs_name)
    for bs_name in all_bs_names:
        state[bs_name] = 0.0

    # Malla facial cruda (ver build_mesh_flat). Arranca en 0.0 hasta el
    # primer frame con rostro detectado.
    state["mesh_flat"] = [0.0] * (MESH_LANDMARK_COUNT * 3)

    return state


# =========================================================
# ENVÍO OSC
# Agrupa todos los mensajes del frame en una función.
# =========================================================
def send_osc(osc, state, detected):
    """
    Emite todos los mensajes OSC del frame actual.
    Estructura de namespaces:
      /face/detected        int       — 1=rostro presente, 0=ausente
      /face/head/xy         [x, y]    — posición nariz normalizada (0–1)
      /face/head/rot        [yaw, pitch, roll]  — grados (-90 a 90)
      /face/eye/blink       [L, R]    — parpadeo (0=abierto, 1=cerrado)
      /face/eye/wide        [L, R]    — ojos muy abiertos
      /face/eye/squint      [L, R]    — ojos entrecerrados
      /face/brow/down       [L, R]    — cejas hacia abajo
      /face/brow/innerUp    float     — cejas internas arriba
      /face/brow/outerUp    [L, R]    — cejas externas arriba
      /face/mouth/open      float     — apertura de mandíbula
      /face/mouth/smile     [L, R]    — comisuras arriba
      /face/mouth/frown     [L, R]    — comisuras abajo
      /face/mouth/pucker    float     — boca fruncida
      /face/mouth/funnel    float     — boca en O
      /face/cheek/puff      float     — mejillas infladas
      /face/nose/sneer      [L, R]    — nariz arrugada
      /face/mesh            [468*3]   — x,y,z de cada landmark base, aplanado
    """
    osc.send_message("/tracker/heartbeat", int(time.time() * 1000) % 1000000)
    osc.send_message("/face/detected", int(detected))
    osc.send_message("/face/mesh", state["mesh_flat"])

    osc.send_message("/face/head/xy",
                     [float(state["head_x"]), float(state["head_y"])])
    osc.send_message("/face/head/rot",
                     [float(state["yaw"]), float(state["pitch"]), float(state["roll"])])

    # Blendshapes pareados [L, R]
    for address, (name_L, name_R) in PAIRED_BLENDSHAPES.items():
        osc.send_message(address, [float(state[name_L]), float(state[name_R])])

    # Blendshapes escalares
    for address, bs_name in SCALAR_BLENDSHAPES.items():
        osc.send_message(address, float(state[bs_name]))


# =========================================================
# OVERLAY DE DEBUG (ventana OpenCV)
# =========================================================
def share_frame(frame_bgr):
    """
    Vuelca el frame CRUDO (sin overlay de debug) a un .jpg compartido
    para que CanvasDualFacial.pde lo lea con loadImage(), sin que
    Processing necesite abrir su propia camara.
    Escritura atomica (escribir a .tmp y renombrar) para que Processing
    nunca lea un archivo a medio escribir.

    En Windows, loadImage() de Processing puede dejar el archivo abierto
    para lectura justo en el instante en que aqui se intenta reemplazarlo;
    eso hace que os.replace() lance PermissionError (WinError 32). No es
    un error real del tracker -- es una colision de un frame contra otro,
    se resuelve sola en el siguiente intento. Por eso se atrapa aqui: sin
    este manejo, esa excepcion no capturada tumbaba todo el proceso.
    """
    try:
        ok_enc, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
        if not ok_enc:
            return
        FRAME_SHARE_TMP.write_bytes(buf.tobytes())
        os.replace(FRAME_SHARE_TMP, FRAME_SHARE_PATH)
    except OSError as e:
        print(f"[FrameShare] Aviso: frame compartido ocupado, se reintenta el proximo frame ({e})")


def draw_debug_overlay(frame, state, detected):
    h, w, _ = frame.shape
    font      = cv2.FONT_HERSHEY_SIMPLEX
    font_sm   = 0.45
    thickness = 1

    if not detected:
        cv2.putText(frame, "SIN ROSTRO DETECTADO",
                    (20, 35), font, 0.7, (0, 0, 220), 2)
        return

    lines = [
        (f"YAW  {state['yaw']:+.1f}  PITCH {state['pitch']:+.1f}  ROLL {state['roll']:+.1f}",
         (100, 220, 100)),
        (f"HEAD  x={state['head_x']:.2f}  y={state['head_y']:.2f}",
         (100, 220, 100)),
        (f"BLINK  L={state['eyeBlinkLeft']:.2f}  R={state['eyeBlinkRight']:.2f}",
         (100, 220, 220)),
        (f"WIDE   L={state['eyeWideLeft']:.2f}  R={state['eyeWideRight']:.2f}",
         (100, 220, 220)),
        (f"BROW_DOWN  L={state['browDownLeft']:.2f}  R={state['browDownRight']:.2f}",
         (220, 180, 80)),
        (f"BROW_UP    inner={state['browInnerUp']:.2f}",
         (220, 180, 80)),
        (f"SMILE   L={state['mouthSmileLeft']:.2f}  R={state['mouthSmileRight']:.2f}",
         (80, 200, 240)),
        (f"JAW_OPEN={state['jawOpen']:.2f}  PUCKER={state['mouthPucker']:.2f}",
         (80, 200, 240)),
        (f"CHEEK_PUFF={state['cheekPuff']:.2f}  "
         f"SNEER L={state['noseSneerLeft']:.2f} R={state['noseSneerRight']:.2f}",
         (200, 150, 220)),
    ]

    for i, (text, color) in enumerate(lines):
        y = 25 + i * 20
        cv2.putText(frame, text, (10, y), font, font_sm, color, thickness)


# =========================================================
# MAIN
# =========================================================
def main():
    osc = SimpleUDPClient(OSC_IP, OSC_PORT)
    print(f"OSC → {OSC_IP}:{OSC_PORT}")

    base_options = python.BaseOptions(model_asset_path=str(MODEL_PATH))
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,   # ← activado para yaw/pitch/roll
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    landmarker = vision.FaceLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)

    if not cap.isOpened():
        raise RuntimeError("No se pudo abrir la cámara.")

    FRAME_SHARE_DIR.mkdir(exist_ok=True)

    state = init_smooth_state()

    print("Tracker activo. Presiona ESC o Q para salir.\n")

    while True:
        ok, frame_bgr = cap.read()
        if not ok:
            print("[ERROR] No se pudo leer frame de la cámara.")
            break

        share_frame(frame_bgr)

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image  = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

        timestamp_ms = int(time.time() * 1000)
        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        h, w, _ = frame_bgr.shape
        detected = bool(result.face_landmarks)

        if detected:
            landmarks = result.face_landmarks[0]

            # -- POSICIÓN DE CABEZA (proxy: punta de nariz) --
            nose = landmarks[NOSE_TIP]
            state["head_x"] = lerp(state["head_x"], nose.x, SMOOTH_POSE)
            state["head_y"] = lerp(state["head_y"], nose.y, SMOOTH_POSE)

            # -- ROTACIÓN DE CABEZA (desde matriz de transformación 4×4) --
            if result.facial_transformation_matrixes:
                matrix = np.array(result.facial_transformation_matrixes[0].data).reshape(4, 4)
                R = matrix[:3, :3]
                yaw, pitch, roll = rotation_matrix_to_euler(R)
                state["yaw"]   = lerp(state["yaw"],   yaw,   SMOOTH_POSE)
                state["pitch"] = lerp(state["pitch"], pitch, SMOOTH_POSE)
                state["roll"]  = lerp(state["roll"],  roll,  SMOOTH_POSE)

            # -- BLENDSHAPES --
            if result.face_blendshapes:
                bs = build_blendshape_dict(result.face_blendshapes[0])

                # Blendshapes pareados
                for _, (name_L, name_R) in PAIRED_BLENDSHAPES.items():
                    state[name_L] = lerp(state[name_L], bs.get(name_L, 0.0), SMOOTH_EXPRESSION)
                    state[name_R] = lerp(state[name_R], bs.get(name_R, 0.0), SMOOTH_EXPRESSION)

                # Blendshapes escalares
                for _, bs_name in SCALAR_BLENDSHAPES.items():
                    state[bs_name] = lerp(state[bs_name], bs.get(bs_name, 0.0), SMOOTH_EXPRESSION)

            # -- MALLA CRUDA PARA /face/mesh (CanvasDualFacial) --
            state["mesh_flat"] = build_mesh_flat(landmarks)

            # -- LANDMARKS COMO PUNTOS EN OVERLAY --
            for lm in landmarks:
                px = int(lm.x * w)
                py = int(lm.y * h)
                cv2.circle(frame_bgr, (px, py), 1, (40, 200, 40), -1)

        else:
            # Sin rostro: decaer hacia 0 solo los escalares.
            # mesh_flat es una lista (no un float): se deja como esta
            # (ultima pose valida) en vez de forzar un lerp invalido.
            for key in list(state.keys()):
                if key not in ("head_x", "head_y", "mesh_flat"):
                    state[key] = lerp(state[key], 0.0, SMOOTH_EXPRESSION)

        # -- ENVIAR OSC --
        send_osc(osc, state, detected)

        # -- OVERLAY DE DEBUG --
        draw_debug_overlay(frame_bgr, state, detected)

        cv2.imshow(f"Face Tracker  [SCRIPT_005]  |  OSC -> Processing :{OSC_PORT}", frame_bgr)

        key = cv2.waitKey(1) & 0xFF
        if key == 27 or key == ord("q"):
            print("Cerrando tracker...")
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
