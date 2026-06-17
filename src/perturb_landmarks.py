"""
perturb_landmarks.py
====================
Tarea 2 - Procesamiento de Imagenes Digitales
Dr. Javier Salas Garcia

Objetivo:
    Tomar los 21 landmarks de la mano derecha (extraidos por
    extract_reference_frame.py) y generar 3 versiones perturbadas con ruido
    gaussiano sobre las coordenadas (x, y) NORMALIZADAS en [0, 1]:

        - landmarks_sigma_small.npy   sigma = 0.005  (~ 1-2 px en 320x240)
        - landmarks_sigma_med.npy     sigma = 0.020  (~ 5-6 px en 320x240)
        - landmarks_sigma_large.npy   sigma = 0.050  (~12-15 px en 320x240)

    Estas perturbaciones simulan errores tipicos del detector y, mas
    importante para la tarea, permiten medir MPJPE en niveles bajo/medio/alto
    sin tocar visualmente la imagen. Asi se demuestra que un frame puede
    quedar VISUALMENTE intacto (SSIM = 1) mientras la configuracion corporal
    asociada queda rota (MPJPE alto).

Reproducibilidad:
    np.random.seed(42) antes de generar cualquier perturbacion.
"""

# ---------------------------------------------------------------------------
# IMPORTACIONES
# ---------------------------------------------------------------------------
import os
import numpy as np


# ---------------------------------------------------------------------------
# RUTAS
# ---------------------------------------------------------------------------
SRC_DIR    = os.path.dirname(os.path.abspath(__file__))
BASE_DIR   = os.path.dirname(SRC_DIR)
DATA_DIR   = os.path.join(BASE_DIR, "data")
LM_IN_PATH = os.path.join(DATA_DIR, "landmarks_original.npy")


# ---------------------------------------------------------------------------
# PARAMETROS
# ---------------------------------------------------------------------------
# Tres niveles claramente separados (factor ~4x entre cada uno) para que la
# curva MPJPE vs sigma sea facil de interpretar en el reporte.
SIGMA_LEVELS = {
    "small": 0.005,
    "med":   0.020,
    "large": 0.050,
}

SEED = 42  # misma semilla que apply_visual_degradations.py


def perturbar(landmarks_xy, sigma):
    """Suma ruido gaussiano (loc=0, scale=sigma) a un arreglo (21, 2)."""
    # El ruido se genera con la misma forma del arreglo: cada coordenada de
    # cada landmark recibe su propia muestra independiente. Esto es lo
    # natural para simular jitter del detector.
    ruido = np.random.normal(loc=0.0, scale=sigma, size=landmarks_xy.shape)
    return (landmarks_xy + ruido).astype(np.float32)


def main():
    if not os.path.exists(LM_IN_PATH):
        raise FileNotFoundError(
            f"No se encontro {LM_IN_PATH}. Corre primero extract_reference_frame.py."
        )

    print("=" * 60)
    print("PERTURBACION DE LANDMARKS (Tarea 2 - PID)")
    print("=" * 60)

    # Semilla fija ANTES de cualquier llamada a np.random.
    np.random.seed(SEED)

    landmarks = np.load(LM_IN_PATH)
    print(f"Landmarks de entrada: {LM_IN_PATH}")
    print(f"  shape={landmarks.shape}, dtype={landmarks.dtype}")
    print()

    # Generamos las 3 versiones en orden ascendente de sigma. Cada llamada
    # avanza el estado global de np.random, por eso fijamos la semilla UNA
    # sola vez al inicio (asi la secuencia es determinista y reproducible).
    for nivel, sigma in SIGMA_LEVELS.items():
        perturbado = perturbar(landmarks, sigma)
        out = os.path.join(DATA_DIR, f"landmarks_sigma_{nivel}.npy")
        np.save(out, perturbado)

        # Reporte rapido: norma media del desplazamiento (sanity check).
        # Esperamos que esta norma crezca aproximadamente como sigma*sqrt(2)
        # (suma cuadratica de dos coordenadas independientes).
        delta = perturbado - landmarks
        desp_medio = float(np.mean(np.linalg.norm(delta, axis=1)))
        print(f"  sigma_{nivel:<5} = {sigma:.3f}  -> desp. medio (norm) = {desp_medio:.4f}")
        print(f"    archivo: {os.path.basename(out)}")

    print("-" * 60)
    print(f"Versiones perturbadas guardadas en: {DATA_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
