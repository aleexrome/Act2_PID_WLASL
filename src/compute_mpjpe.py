"""
compute_mpjpe.py
================
Tarea 2 - Procesamiento de Imagenes Digitales
Dr. Javier Salas Garcia

Objetivo:
    Calcular el MPJPE (Mean Per Joint Position Error) entre los landmarks
    originales del frame de referencia y las tres versiones perturbadas
    generadas por perturb_landmarks.py.

    Definicion (en 2D, sin z):

                       1   N
        MPJPE  =      ---  Sum  || p_i_orig  -  p_i_pert ||_2
                       N   i=1

    donde N = 21 landmarks de la mano y ||.||_2 es la distancia euclidiana.

    Se reportan dos magnitudes:
      * MPJPE en coordenadas normalizadas [0, 1] (el dominio en el que se
        aplico el ruido).
      * MPJPE en pixeles: multiplicando cada coordenada por (W, H) =
        (320, 240) ANTES de calcular la norma. Esta es la cantidad
        interpretable a ojo humano.

Salidas:
    results/mpjpe_results.csv  -> columnas: sigma_level, sigma_value,
                                            mpjpe_normalized, mpjpe_pixels
    Tabla por consola formateada.
"""

# ---------------------------------------------------------------------------
# IMPORTACIONES
# ---------------------------------------------------------------------------
import os
import csv
import numpy as np


# ---------------------------------------------------------------------------
# RUTAS Y PARAMETROS
# ---------------------------------------------------------------------------
SRC_DIR     = os.path.dirname(os.path.abspath(__file__))
BASE_DIR    = os.path.dirname(SRC_DIR)
DATA_DIR    = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
LM_ORIG     = os.path.join(DATA_DIR, "landmarks_original.npy")
CSV_OUT     = os.path.join(RESULTS_DIR, "mpjpe_results.csv")

# Dimensiones del frame del video later (id 32320). Constantes para
# convertir el MPJPE de coordenadas normalizadas a pixeles.
FRAME_W = 320
FRAME_H = 240

# Niveles sincronizados con perturb_landmarks.py.
NIVELES = [
    ("small", 0.005, "landmarks_sigma_small.npy"),
    ("med",   0.020, "landmarks_sigma_med.npy"),
    ("large", 0.050, "landmarks_sigma_large.npy"),
]


def mpjpe(p_orig, p_pert):
    """MPJPE en el dominio de las coordenadas recibidas (shape (21, 2))."""
    # Implementacion explicita de la formula. Paso a paso:
    # 1) diff      -> diferencia coordenada por coordenada, shape (21, 2).
    # 2) norms     -> norma euclidiana por landmark, shape (21,).
    # 3) .mean()   -> promedio sobre los 21 landmarks = MPJPE.
    diff  = p_orig - p_pert
    norms = np.linalg.norm(diff, axis=1)
    return float(norms.mean())


def main():
    if not os.path.exists(LM_ORIG):
        raise FileNotFoundError(
            f"No se encontro {LM_ORIG}. Corre extract_reference_frame.py."
        )
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("=" * 64)
    print("CALCULO DE MPJPE (Tarea 2 - PID)")
    print("=" * 64)

    p_orig = np.load(LM_ORIG)
    print(f"Landmarks originales: {p_orig.shape}  dtype={p_orig.dtype}")
    print(f"Resolucion de referencia: {FRAME_W} x {FRAME_H} px\n")

    # MPJPE consigo mismo como sanity check: debe ser 0.0 exacto.
    mp_self = mpjpe(p_orig, p_orig)
    print(f"Sanity check  MPJPE(original, original) = {mp_self:.6e}\n")

    filas = []
    print(f"{'nivel':<8}{'sigma':>10}{'MPJPE_norm':>14}{'MPJPE_px':>14}")
    print("-" * 46)
    for nivel, sigma, fname in NIVELES:
        path = os.path.join(DATA_DIR, fname)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Falta {fname}. Corre perturb_landmarks.py.")
        p_pert = np.load(path)

        # MPJPE en coordenadas normalizadas (mismo dominio que el ruido).
        mp_norm = mpjpe(p_orig, p_pert)

        # MPJPE en pixeles: ANTES de tomar la norma escalamos x por W e y
        # por H. Hacerlo despues (multiplicar el MPJPE escalar por algun
        # promedio) seria una aproximacion incorrecta.
        scale = np.array([FRAME_W, FRAME_H], dtype=np.float32)
        mp_px = mpjpe(p_orig * scale, p_pert * scale)

        filas.append((nivel, sigma, mp_norm, mp_px))
        print(f"{nivel:<8}{sigma:>10.3f}{mp_norm:>14.6f}{mp_px:>14.4f}")

    print("-" * 46)

    with open(CSV_OUT, "w", newline="", encoding="utf-8") as fo:
        w = csv.writer(fo)
        w.writerow(["sigma_level", "sigma_value", "mpjpe_normalized", "mpjpe_pixels"])
        for nivel, sigma, mp_norm, mp_px in filas:
            w.writerow([nivel, f"{sigma:.4f}", f"{mp_norm:.6f}", f"{mp_px:.4f}"])

    print(f"\nResultados guardados en: {CSV_OUT}")
    print("=" * 64)


if __name__ == "__main__":
    main()
