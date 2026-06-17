"""
compute_ssim.py
===============
Tarea 2 - Procesamiento de Imagenes Digitales
Dr. Javier Salas Garcia

Objetivo:
    Calcular el SSIM (Structural Similarity Index) entre el frame original
    y cada uno de los 9 frames degradados generados por
    apply_visual_degradations.py. SSIM mide similitud estructural en una
    escala [-1, 1] donde 1 = identicas. Se reporta por categoria y por nivel.

Detalles:
    * Las imagenes se convierten a escala de grises antes de calcular SSIM.
      Es la practica estandar: SSIM se definio originalmente sobre
      luminancia. Asi tambien evitamos que diferencias cromaticas pesen
      mas que diferencias estructurales.
    * data_range=255 porque las imagenes son uint8 en el rango [0, 255].
    * Usamos skimage.metrics.structural_similarity (implementacion de
      referencia con la formula clasica de Wang et al., 2004).

Salidas:
    results/ssim_results.csv  -> columnas: degradation_type, level, ssim_value
    Tabla por consola formateada.
"""

# ---------------------------------------------------------------------------
# IMPORTACIONES
# ---------------------------------------------------------------------------
import os
import csv
import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim


# ---------------------------------------------------------------------------
# RUTAS
# ---------------------------------------------------------------------------
SRC_DIR     = os.path.dirname(os.path.abspath(__file__))
BASE_DIR    = os.path.dirname(SRC_DIR)
DATA_DIR    = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FRAME_IN    = os.path.join(DATA_DIR, "frame_original.png")
CSV_OUT     = os.path.join(RESULTS_DIR, "ssim_results.csv")


# ---------------------------------------------------------------------------
# DEGRADACIONES A EVALUAR (sincronizado con apply_visual_degradations.py)
# ---------------------------------------------------------------------------
DEGRADACIONES = [
    ("blur",  2,  "blur_sigma2.png"),
    ("blur",  5,  "blur_sigma5.png"),
    ("blur",  10, "blur_sigma10.png"),
    ("noise", 10, "noise_std10.png"),
    ("noise", 25, "noise_std25.png"),
    ("noise", 50, "noise_std50.png"),
    ("jpeg",  50, "jpeg_q50.png"),
    ("jpeg",  25, "jpeg_q25.png"),
    ("jpeg",  10, "jpeg_q10.png"),
]


def cargar_gris(path):
    """Lee una imagen BGR y la entrega en escala de grises uint8."""
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"No se pudo leer: {path}")
    # Conversion BGR -> escala de grises (ponderacion estandar Y = 0.299R +
    # 0.587G + 0.114B). Es la luminancia que usa SSIM por convencion.
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def main():
    if not os.path.exists(FRAME_IN):
        raise FileNotFoundError(
            f"No se encontro {FRAME_IN}. Corre extract_reference_frame.py."
        )
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("=" * 60)
    print("CALCULO DE SSIM (Tarea 2 - PID)")
    print("=" * 60)

    original_gray = cargar_gris(FRAME_IN)

    # SSIM contra si misma como sanity check: debe ser 1.0 exacto. Si no lo
    # es, hay un bug grave (lectura corrupta, conversion equivocada, etc.).
    ssim_sanity = ssim(original_gray, original_gray, data_range=255)
    print(f"Sanity check  SSIM(original, original) = {ssim_sanity:.6f}\n")

    filas = []
    print(f"{'tipo':<8}{'nivel':>8}{'SSIM':>14}")
    print("-" * 30)
    for tipo, nivel, fname in DEGRADACIONES:
        path = os.path.join(DATA_DIR, fname)
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Falta {fname}. Corre apply_visual_degradations.py."
            )
        deg_gray = cargar_gris(path)

        # data_range=255 porque trabajamos en uint8. Sin este parametro
        # skimage podria asumir un rango distinto y dar valores erroneos.
        score = ssim(original_gray, deg_gray, data_range=255)
        filas.append((tipo, nivel, score))
        print(f"{tipo:<8}{nivel:>8}{score:>14.6f}")

    print("-" * 30)

    # Escritura del CSV con encabezado claro.
    with open(CSV_OUT, "w", newline="", encoding="utf-8") as fo:
        w = csv.writer(fo)
        w.writerow(["degradation_type", "level", "ssim_value"])
        for tipo, nivel, score in filas:
            w.writerow([tipo, nivel, f"{score:.6f}"])

    print(f"\nResultados guardados en: {CSV_OUT}")
    print("=" * 60)


if __name__ == "__main__":
    main()
