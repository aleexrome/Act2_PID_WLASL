"""
extract_reference_frame.py
===========================
Tarea 2 - Procesamiento de Imagenes Digitales
Dr. Javier Salas Garcia

Objetivo:
    Extraer un UNICO frame de referencia del video de la sena "later" (id 32320,
    dataset WLASL) y, a partir de ese frame, obtener los 21 landmarks de la mano
    derecha con MediaPipe Holistic. El frame elegido es el numero 26 (indice 0)
    porque en la Tarea 1 se identifico como el pico del nucleo de la sena
    (coordenada y normalizada = 0.541).

Salidas:
    data/frame_original.png        -> el frame 26 del video (PNG sin perdida)
    data/landmarks_original.npy    -> arreglo (21, 2) con coordenadas (x, y)
                                       NORMALIZADAS en [0, 1] de la mano derecha
"""

# ---------------------------------------------------------------------------
# IMPORTACIONES
# ---------------------------------------------------------------------------
import os                       # Para construir rutas independientes del SO.
import cv2                      # OpenCV: lectura del video y guardado del PNG.
import numpy as np              # NumPy: arreglo (21, 2) y manejo de NaN.
import mediapipe as mp          # MediaPipe Holistic: deteccion de landmarks.


# ---------------------------------------------------------------------------
# RUTAS DEL PROYECTO
# ---------------------------------------------------------------------------
# El script vive en tarea_PID_act2/src/, asi que BASE_DIR apunta a
# tarea_PID_act2/ y desde ahi resolvemos data/ y el video crudo en
# WASL/raw_videos/32320.mp4 (un nivel arriba de tarea_PID_act2).
SRC_DIR    = os.path.dirname(os.path.abspath(__file__))
BASE_DIR   = os.path.dirname(SRC_DIR)
DATA_DIR   = os.path.join(BASE_DIR, "data")
VIDEO_PATH = os.path.abspath(os.path.join(BASE_DIR, "..", "raw_videos", "32320.mp4"))

FRAME_OUT_PATH     = os.path.join(DATA_DIR, "frame_original.png")
LANDMARKS_OUT_PATH = os.path.join(DATA_DIR, "landmarks_original.npy")

# Frame de referencia: en Tarea 1 se observo que el pico del nucleo de la
# sena "later" ocurre en el frame 26 (indice base 0), con la mano alcanzando
# su posicion mas alta. Es el frame ideal para medir la sensibilidad de las
# metricas (mucha estructura visual + landmarks confiables).
FRAME_TARGET = 26

# MediaPipe entrega 21 landmarks por mano. Lo dejamos como constante para
# que la forma del arreglo (21, 2) se lea evidente en el codigo.
NUM_LANDMARKS = 21

# Parametros de MediaPipe Holistic IDENTICOS a los de la Tarea 1 (asi la
# Tarea 2 hereda la misma calibracion del detector y los resultados son
# comparables entre tareas).
HOLISTIC_KWARGS = dict(
    static_image_mode=False,         # tratamos al video como secuencia temporal
    model_complexity=1,              # precision media (balance velocidad/exactitud)
    min_detection_confidence=0.5,    # umbral minimo para aceptar deteccion
    min_tracking_confidence=0.5,     # umbral minimo para seguir entre frames
)

mp_holistic = mp.solutions.holistic


def extraer_frame_y_landmarks():
    """Devuelve (frame_bgr, landmarks_xy) del frame indicado por FRAME_TARGET."""

    # Verificamos que el video exista antes de empezar para fallar con un
    # mensaje de error util en lugar de un traceback de OpenCV.
    if not os.path.exists(VIDEO_PATH):
        raise FileNotFoundError(f"No se encontro el video en: {VIDEO_PATH}")

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        raise IOError(f"OpenCV no pudo abrir el video: {VIDEO_PATH}")

    # Aunque solo nos interesa UN frame, recorremos el video desde el inicio
    # para mantener el contexto temporal de MediaPipe (con static_image_mode
    # = False el modelo aprovecha frames previos para estabilizar la deteccion).
    frame_objetivo  = None  # se llenara al llegar a FRAME_TARGET
    landmarks_xy    = None  # idem
    total_frames    = 0

    with mp_holistic.Holistic(**HOLISTIC_KWARGS) as holistic:
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break  # fin del video

            # MediaPipe espera RGB; OpenCV entrega BGR. La conversion es
            # OBLIGATORIA: si la omitimos el modelo "ve" colores invertidos
            # y la calidad de deteccion cae.
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            resultado = holistic.process(frame_rgb)

            if total_frames == FRAME_TARGET:
                # Guardamos UNA copia del frame en BGR (para volcarlo a disco
                # tal cual lo entrega el video, sin doble conversion).
                frame_objetivo = frame_bgr.copy()

                # Inicializamos los 21 puntos como NaN; si la mano derecha
                # no se detecta el script reporta el problema en lugar de
                # guardar ceros, que serian un dato falso.
                landmarks_xy = np.full((NUM_LANDMARKS, 2), np.nan, dtype=np.float32)

                mano_derecha = resultado.right_hand_landmarks
                if mano_derecha is not None:
                    for i, punto in enumerate(mano_derecha.landmark):
                        # Coordenadas NORMALIZADAS en [0, 1] respecto al
                        # ancho y alto del frame. Las dejamos asi para que
                        # tanto la perturbacion como el MPJPE puedan
                        # interpretarse en el mismo dominio sin importar
                        # la resolucion del video.
                        landmarks_xy[i, 0] = punto.x
                        landmarks_xy[i, 1] = punto.y

                # Como ya tenemos el frame de interes, podemos cortar el
                # bucle: ahorra tiempo y evita procesar 50+ frames inutiles.
                total_frames += 1
                break

            total_frames += 1

    cap.release()

    if frame_objetivo is None:
        raise RuntimeError(
            f"El video tiene menos de {FRAME_TARGET + 1} frames; no se pudo extraer."
        )

    # Si la deteccion de mano fallo en el frame elegido, lo reportamos
    # explicitamente: no tiene sentido continuar con landmarks NaN.
    if landmarks_xy is None or np.isnan(landmarks_xy).any():
        raise RuntimeError(
            f"MediaPipe no detecto la mano derecha en el frame {FRAME_TARGET}."
        )

    return frame_objetivo, landmarks_xy


def guardar_salidas(frame_bgr, landmarks_xy):
    """Vuelca el frame como PNG y los landmarks como .npy."""
    os.makedirs(DATA_DIR, exist_ok=True)

    # PNG: formato sin perdida; es importante porque la Tarea 2 mide SSIM
    # respecto a este frame y un formato con perdida (JPEG) ya introduciria
    # ruido antes de empezar el experimento.
    cv2.imwrite(FRAME_OUT_PATH, frame_bgr)

    # .npy: formato binario nativo de NumPy. Conserva el dtype float32 y la
    # shape (21, 2) sin conversiones intermedias.
    np.save(LANDMARKS_OUT_PATH, landmarks_xy)


def main():
    print("=" * 60)
    print("EXTRACCION DEL FRAME DE REFERENCIA (Tarea 2 - PID)")
    print("=" * 60)
    print(f"Video fuente   : {VIDEO_PATH}")
    print(f"Frame objetivo : {FRAME_TARGET} (pico del nucleo identificado en Tarea 1)")

    frame_bgr, landmarks_xy = extraer_frame_y_landmarks()
    guardar_salidas(frame_bgr, landmarks_xy)

    h, w = frame_bgr.shape[:2]
    print(f"Resolucion     : {w} x {h} px")
    print(f"Frame guardado : {FRAME_OUT_PATH}")
    print(f"Landmarks shape: {landmarks_xy.shape}  (21 puntos, coords x/y)")
    print(f"Landmarks      : {LANDMARKS_OUT_PATH}")
    print("=" * 60)


if __name__ == "__main__":
    main()
