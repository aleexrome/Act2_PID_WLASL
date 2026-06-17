"""
apply_visual_degradations.py
============================
Tarea 2 - Procesamiento de Imagenes Digitales
Dr. Javier Salas Garcia

Objetivo:
    Tomar el frame de referencia generado por extract_reference_frame.py y
    producir 9 versiones degradadas, en 3 categorias x 3 niveles:

        1) Desenfoque gaussiano (cv2.GaussianBlur)  sigma in {2, 5, 10}
        2) Ruido gaussiano (np.random.normal)       std in {10, 25, 50}
        3) Compresion JPEG (cv2.imencode QUALITY)   Q in {50, 25, 10}

    Cada degradacion ataca una dimension distinta de la estructura visual:
    el desenfoque elimina alta frecuencia espacial, el ruido inyecta
    aleatoriedad fina, y la compresion JPEG introduce bloques 8x8 y perdida
    cromatica. Esto deja claro que SSIM no responde igual a todas las
    perturbaciones.

Reproducibilidad:
    Fijamos np.random.seed(42) antes de generar ruido para que dos
    ejecuciones distintas produzcan exactamente la misma imagen ruidosa.
"""

# ---------------------------------------------------------------------------
# IMPORTACIONES
# ---------------------------------------------------------------------------
import os
import cv2
import numpy as np


# ---------------------------------------------------------------------------
# RUTAS
# ---------------------------------------------------------------------------
SRC_DIR   = os.path.dirname(os.path.abspath(__file__))
BASE_DIR  = os.path.dirname(SRC_DIR)
DATA_DIR  = os.path.join(BASE_DIR, "data")
FRAME_IN  = os.path.join(DATA_DIR, "frame_original.png")


# ---------------------------------------------------------------------------
# PARAMETROS DE DEGRADACION
# ---------------------------------------------------------------------------
# Niveles "in crescendo" para que SSIM pueda caer de forma monotona y la
# grafica fig_ssim_vs_degradation.png muestre tendencias claras.
BLUR_SIGMAS    = [2, 5, 10]
NOISE_STDS     = [10, 25, 50]
JPEG_QUALITIES = [50, 25, 10]

SEED = 42  # semilla fija para reproducibilidad del ruido


# ---------------------------------------------------------------------------
# UTILIDADES
# ---------------------------------------------------------------------------
def kernel_size_from_sigma(sigma):
    """Devuelve un tamano de kernel impar adecuado para un sigma dado.

    Regla clasica para Gaussianos discretos: el kernel debe cubrir al menos
    +-3*sigma para no truncar significativamente la campana. Aseguramos que
    sea impar (requisito de cv2.GaussianBlur).
    """
    k = int(round(6.0 * sigma)) + 1   # ~6 sigma de ancho total + 1
    if k % 2 == 0:                     # forzamos impar (requisito de OpenCV)
        k += 1
    return max(3, k)


def aplicar_blur(img_bgr, sigma):
    """Desenfoque gaussiano con kernel derivado del sigma."""
    k = kernel_size_from_sigma(sigma)
    # ksize=(k, k) y sigmaX = sigmaY = sigma -> blur isotropico.
    return cv2.GaussianBlur(img_bgr, (k, k), sigmaX=sigma, sigmaY=sigma)


def aplicar_ruido(img_bgr, std):
    """Inyecta ruido gaussiano aditivo con desviacion std (en niveles 0-255)."""
    # Trabajamos en float32 para que no haya overflow al sumar el ruido.
    base = img_bgr.astype(np.float32)
    # np.random.normal entrega numeros con media 0 y desviacion 'std'. El
    # ruido se aplica POR PIXEL Y POR CANAL (shape identica al frame).
    ruido = np.random.normal(loc=0.0, scale=std, size=base.shape).astype(np.float32)
    # Sumamos y recortamos al rango valido [0, 255]; convertimos a uint8.
    return np.clip(base + ruido, 0, 255).astype(np.uint8)


def aplicar_jpeg(img_bgr, quality):
    """Codifica como JPEG con calidad dada y decodifica de vuelta a array."""
    # cv2.IMWRITE_JPEG_QUALITY toma un entero 0-100; calidades bajas
    # producen artefactos de bloque 8x8 y bandas cromaticas visibles.
    params = [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
    ok, buf = cv2.imencode(".jpg", img_bgr, params)
    if not ok:
        raise RuntimeError("cv2.imencode fallo al comprimir el frame.")
    # imdecode reabre el buffer en memoria y nos devuelve el array BGR
    # ya con la perdida de informacion aplicada.
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main():
    if not os.path.exists(FRAME_IN):
        raise FileNotFoundError(
            f"No se encontro {FRAME_IN}. Corre primero extract_reference_frame.py."
        )

    print("=" * 60)
    print("APLICACION DE DEGRADACIONES VISUALES (Tarea 2 - PID)")
    print("=" * 60)

    # Semilla DETERMINISTA antes de generar cualquier numero aleatorio.
    np.random.seed(SEED)

    img = cv2.imread(FRAME_IN, cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"No se pudo leer la imagen: {FRAME_IN}")

    salidas = []

    # ------- Bloque 1: desenfoque -------
    for sigma in BLUR_SIGMAS:
        deg = aplicar_blur(img, sigma)
        out = os.path.join(DATA_DIR, f"blur_sigma{sigma}.png")
        cv2.imwrite(out, deg)
        salidas.append(("blur", sigma, out))
        print(f"  [blur ]  sigma={sigma:>3}  ksize={kernel_size_from_sigma(sigma):>3} -> {os.path.basename(out)}")

    # ------- Bloque 2: ruido -------
    for std in NOISE_STDS:
        deg = aplicar_ruido(img, std)
        out = os.path.join(DATA_DIR, f"noise_std{std}.png")
        cv2.imwrite(out, deg)
        salidas.append(("noise", std, out))
        print(f"  [noise]  std  ={std:>3}                -> {os.path.basename(out)}")

    # ------- Bloque 3: JPEG -------
    for q in JPEG_QUALITIES:
        deg = aplicar_jpeg(img, q)
        out = os.path.join(DATA_DIR, f"jpeg_q{q}.png")
        # Guardamos como PNG (sin perdida adicional) la imagen YA degradada
        # por JPEG: asi compute_ssim.py lee siempre PNG y la unica perdida
        # presente es la del paso JPEG controlado.
        cv2.imwrite(out, deg)
        salidas.append(("jpeg", q, out))
        print(f"  [jpeg ]  Q    ={q:>3}                -> {os.path.basename(out)}")

    print("-" * 60)
    print(f"Total de imagenes degradadas generadas: {len(salidas)}")
    print(f"Carpeta de salida                     : {DATA_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
