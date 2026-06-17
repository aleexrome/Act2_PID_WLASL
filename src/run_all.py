"""
run_all.py
==========
Tarea 2 - Procesamiento de Imagenes Digitales
Dr. Javier Salas Garcia

Ejecuta toda la cadena de la Tarea 2 end-to-end:

    1) extract_reference_frame.py     -> frame y landmarks originales
    2) apply_visual_degradations.py   -> 9 frames degradados
    3) perturb_landmarks.py           -> 3 versiones perturbadas de landmarks
    4) compute_ssim.py                -> tabla SSIM
    5) compute_mpjpe.py               -> tabla MPJPE

Y al final genera las 4 figuras del directorio figures/ y un summary.txt.
"""

# ---------------------------------------------------------------------------
# IMPORTACIONES
# ---------------------------------------------------------------------------
import os
import sys
import subprocess
import csv
import cv2
import numpy as np
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# RUTAS
# ---------------------------------------------------------------------------
SRC_DIR     = os.path.dirname(os.path.abspath(__file__))
BASE_DIR    = os.path.dirname(SRC_DIR)
DATA_DIR    = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FIGURES_DIR = os.path.join(BASE_DIR, "figures")
SUMMARY_OUT = os.path.join(RESULTS_DIR, "summary.txt")

# Scripts a ejecutar en orden.
PIPELINE = [
    "extract_reference_frame.py",
    "apply_visual_degradations.py",
    "perturb_landmarks.py",
    "compute_ssim.py",
    "compute_mpjpe.py",
]


# ---------------------------------------------------------------------------
# ETAPA A: EJECUCION SECUENCIAL DE SCRIPTS
# ---------------------------------------------------------------------------
def correr_script(nombre):
    """Lanza un script con el mismo interprete de Python y propaga errores."""
    path = os.path.join(SRC_DIR, nombre)
    print(f"\n>>> Ejecutando: {nombre}")
    print("-" * 64)
    # Usamos sys.executable para que el subproceso herede el mismo entorno
    # conda/venv en el que se lanzo run_all.py (importante porque MediaPipe
    # depende de versiones especificas de protobuf y numpy).
    completed = subprocess.run([sys.executable, path], cwd=SRC_DIR)
    if completed.returncode != 0:
        raise RuntimeError(f"El script {nombre} fallo (returncode={completed.returncode})")


# ---------------------------------------------------------------------------
# ETAPA B: GENERACION DE FIGURAS
# ---------------------------------------------------------------------------
def cargar_ssim_csv():
    """Devuelve dict {tipo: [(nivel, ssim), ...]} ordenado por nivel."""
    path = os.path.join(RESULTS_DIR, "ssim_results.csv")
    data = {"blur": [], "noise": [], "jpeg": []}
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            data[row["degradation_type"]].append(
                (float(row["level"]), float(row["ssim_value"]))
            )
    for k in data:
        data[k].sort(key=lambda t: t[0])
    return data


def cargar_mpjpe_csv():
    """Devuelve lista de tuplas (nivel, sigma, mpjpe_norm, mpjpe_px)."""
    path = os.path.join(RESULTS_DIR, "mpjpe_results.csv")
    out = []
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            out.append((
                row["sigma_level"],
                float(row["sigma_value"]),
                float(row["mpjpe_normalized"]),
                float(row["mpjpe_pixels"]),
            ))
    return out


# ----- Figura 1: cuadricula 3x3 + original ---------------------------------
def fig_degradations_grid():
    """
    Cuadricula con el frame original arriba (centrado) y debajo 3 filas x 3
    columnas con las 9 degradaciones, una columna por categoria.
    """
    layout = [
        ("blur",  [2, 5, 10]),
        ("noise", [10, 25, 50]),
        ("jpeg",  [50, 25, 10]),
    ]
    # 4 filas: fila 0 = original centrado en columna del medio; filas 1-3
    # corresponden a los 3 niveles (la fila 1 son los menos agresivos para
    # que la degradacion crezca de arriba hacia abajo).
    fig, axes = plt.subplots(4, 3, figsize=(11, 13))
    for ax in axes.ravel():
        ax.axis("off")

    # ----- Fila 0: original (solo columna central) -----
    original = cv2.cvtColor(
        cv2.imread(os.path.join(DATA_DIR, "frame_original.png")),
        cv2.COLOR_BGR2RGB,
    )
    axes[0, 1].imshow(original)
    axes[0, 1].set_title("Frame original (frame 26 / video 'later')",
                         fontsize=11, fontweight="bold")

    # ----- Filas 1-3: una columna por categoria, niveles crecientes -----
    for col_idx, (tipo, niveles) in enumerate(layout):
        # Nombre del archivo segun convencion de apply_visual_degradations.
        suffix = {"blur": "blur_sigma{}.png",
                  "noise": "noise_std{}.png",
                  "jpeg":  "jpeg_q{}.png"}[tipo]
        for row_idx, nivel in enumerate(niveles, start=1):
            path = os.path.join(DATA_DIR, suffix.format(nivel))
            img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
            ax = axes[row_idx, col_idx]
            ax.imshow(img)
            etiqueta = {
                "blur":  f"blur  sigma={nivel}",
                "noise": f"noise  std={nivel}",
                "jpeg":  f"jpeg  Q={nivel}",
            }[tipo]
            ax.set_title(etiqueta, fontsize=10)

    fig.suptitle("Degradaciones visuales aplicadas al frame de referencia",
                 fontsize=13, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    out = os.path.join(FIGURES_DIR, "fig_degradations_grid.png")
    fig.savefig(out, dpi=300, facecolor="white")
    plt.close(fig)
    return out


# ----- Figura 2: SSIM vs nivel de degradacion ------------------------------
def fig_ssim_vs_degradation():
    """Tres curvas (una por tipo) SSIM vs nivel."""
    data = cargar_ssim_csv()

    # Para JPEG el "nivel" representa CALIDAD: a menor Q mayor degradacion.
    # En la grafica conviene que el eje X represente "degradacion" para
    # comparar las tres curvas en la misma direccion: lo invertimos como
    # 100 - Q, asi 100-50=50 < 100-25=75 < 100-10=90.
    fig, ax = plt.subplots(figsize=(8, 5))

    # Eje X comun: "intensidad de la degradacion" en unidades de cada
    # categoria. Para comparar visualmente mas que numericamente, usamos
    # el indice 1..3 con etiquetas debajo. Asi las tres curvas comparten X.
    levels_idx = [1, 2, 3]

    # SSIM(blur)
    blur_levels = [lv for lv, _ in data["blur"]]
    blur_ssim   = [v  for _, v in data["blur"]]
    ax.plot(levels_idx, blur_ssim, "o-", color="#1f77b4", linewidth=2,
            label="blur  (sigma=2, 5, 10)")

    # SSIM(noise)
    noise_levels = [lv for lv, _ in data["noise"]]
    noise_ssim   = [v  for _, v in data["noise"]]
    ax.plot(levels_idx, noise_ssim, "s-", color="#ff7f0e", linewidth=2,
            label="noise (std=10, 25, 50)")

    # SSIM(jpeg). En el CSV el nivel es Q (calidad), pero queremos
    # graficarlas en orden de degradacion CRECIENTE: Q=50 < Q=25 < Q=10.
    # Invertimos el orden de la lista.
    jpeg_sorted = sorted(data["jpeg"], key=lambda t: -t[0])  # de Q alta a baja
    jpeg_ssim   = [v for _, v in jpeg_sorted]
    ax.plot(levels_idx, jpeg_ssim, "^-", color="#2ca02c", linewidth=2,
            label="jpeg  (Q=50, 25, 10)")

    ax.set_xticks(levels_idx)
    ax.set_xticklabels(["nivel 1\n(suave)", "nivel 2\n(medio)", "nivel 3\n(fuerte)"])
    ax.set_xlabel("Intensidad de la degradacion")
    ax.set_ylabel("SSIM (vs. frame original)")
    ax.set_ylim(0, 1.02)
    ax.grid(True, alpha=0.35)
    ax.axhline(1.0, color="gray", linestyle=":", linewidth=1, label="SSIM = 1 (referencia)")
    ax.legend(loc="lower left", fontsize=9)
    ax.set_title("SSIM vs nivel de degradacion (3 categorias)",
                 fontsize=12, fontweight="bold")

    fig.tight_layout()
    out = os.path.join(FIGURES_DIR, "fig_ssim_vs_degradation.png")
    fig.savefig(out, dpi=300, facecolor="white")
    plt.close(fig)
    return out


# ----- Figura 3: landmarks originales vs perturbados -----------------------
def fig_landmark_perturbations():
    """4 subplots con landmarks sobre el frame original semitransparente."""
    frame = cv2.cvtColor(
        cv2.imread(os.path.join(DATA_DIR, "frame_original.png")),
        cv2.COLOR_BGR2RGB,
    )
    H, W = frame.shape[:2]

    p_orig = np.load(os.path.join(DATA_DIR, "landmarks_original.npy"))
    p_s = np.load(os.path.join(DATA_DIR, "landmarks_sigma_small.npy"))
    p_m = np.load(os.path.join(DATA_DIR, "landmarks_sigma_med.npy"))
    p_l = np.load(os.path.join(DATA_DIR, "landmarks_sigma_large.npy"))

    versiones = [
        ("Original",     p_orig, "#0a7e2c"),
        ("sigma=0.005",  p_s,   "#1f77b4"),
        ("sigma=0.020",  p_m,   "#ff7f0e"),
        ("sigma=0.050",  p_l,   "#d62728"),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(16, 5))
    for ax, (titulo, pts, color) in zip(axes, versiones):
        # Mostramos el frame con alpha bajo para que los puntos resalten.
        ax.imshow(frame, alpha=0.55)
        # Convertimos coordenadas normalizadas a pixeles para superponer.
        xs = pts[:, 0] * W
        ys = pts[:, 1] * H
        ax.scatter(xs, ys, c=color, s=30, edgecolor="black", linewidth=0.6, zorder=3)
        ax.set_title(titulo, fontsize=11, fontweight="bold")
        ax.set_xlim(0, W); ax.set_ylim(H, 0)
        ax.set_xticks([]); ax.set_yticks([])

    fig.suptitle("Landmarks de la mano derecha: original vs. perturbados",
                 fontsize=13, fontweight="bold", y=1.0)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = os.path.join(FIGURES_DIR, "fig_landmark_perturbations.png")
    fig.savefig(out, dpi=300, facecolor="white")
    plt.close(fig)
    return out


# ----- Figura 4: MPJPE vs sigma --------------------------------------------
def fig_mpjpe_vs_sigma():
    rows = cargar_mpjpe_csv()
    sigmas = [r[1] for r in rows]
    mpjpe_px = [r[3] for r in rows]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(sigmas, mpjpe_px, "o-", color="#d62728", linewidth=2.2,
            markersize=10, markerfacecolor="white", markeredgewidth=2.0)

    # Anotamos cada punto con su valor numerico para que se lea sin tabla.
    for s, mp in zip(sigmas, mpjpe_px):
        ax.annotate(f"{mp:.2f} px", xy=(s, mp),
                    xytext=(8, 6), textcoords="offset points",
                    fontsize=10, color="#555555")

    ax.set_xlabel("sigma del ruido aplicado a los landmarks (coords. normalizadas)")
    ax.set_ylabel("MPJPE (pixeles, frame 320 x 240)")
    ax.grid(True, alpha=0.35)
    ax.set_title("MPJPE vs intensidad de la perturbacion de landmarks",
                 fontsize=12, fontweight="bold")

    fig.tight_layout()
    out = os.path.join(FIGURES_DIR, "fig_mpjpe_vs_sigma.png")
    fig.savefig(out, dpi=300, facecolor="white")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# ETAPA C: SUMMARY EJECUTIVO
# ---------------------------------------------------------------------------
def escribir_summary():
    ssim_data = cargar_ssim_csv()
    mpjpe_data = cargar_mpjpe_csv()

    # Promedios por categoria de SSIM y MPJPE max para la observacion clave.
    avg = {k: float(np.mean([v for _, v in vals])) for k, vals in ssim_data.items()}
    mpjpe_large = next(r for r in mpjpe_data if r[0] == "large")

    lines = []
    lines.append("=" * 64)
    lines.append("RESUMEN EJECUTIVO - Tarea 2 PID")
    lines.append("Dr. Javier Salas Garcia | UAEMex 2026A")
    lines.append("=" * 64)
    lines.append("")
    lines.append("Frame de referencia: frame 26 del video 'later' (id 32320, WLASL).")
    lines.append("Resolucion: 320 x 240 px.")
    lines.append("")
    lines.append("--- SSIM promedio por categoria ---")
    lines.append(f"  blur   (3 niveles): {avg['blur']:.4f}")
    lines.append(f"  noise  (3 niveles): {avg['noise']:.4f}")
    lines.append(f"  jpeg   (3 niveles): {avg['jpeg']:.4f}")
    lines.append("")
    lines.append("--- SSIM por nivel (detalle) ---")
    for tipo in ("blur", "noise", "jpeg"):
        for lv, val in ssim_data[tipo]:
            lines.append(f"  {tipo:<6} level={lv:<5}  SSIM = {val:.6f}")
    lines.append("")
    lines.append("--- MPJPE por nivel de perturbacion ---")
    for nivel, sigma, mp_n, mp_px in mpjpe_data:
        lines.append(f"  sigma_{nivel:<5} ({sigma:.3f})  MPJPE_norm={mp_n:.6f}  MPJPE_px={mp_px:.4f}")
    lines.append("")
    lines.append("--- Observacion clave para la discusion del reporte ---")
    lines.append(
        f"Con perturbacion sigma=0.050 sobre los 21 landmarks de la mano se obtiene\n"
        f"un MPJPE de {mpjpe_large[3]:.2f} pixeles, mientras el SSIM del frame original\n"
        f"contra si mismo es 1.0 (la imagen no se toco). Esto demuestra que SSIM y\n"
        f"MPJPE son metricas INDEPENDIENTES: una mide estructura visual del frame,\n"
        f"la otra mide la configuracion geometrica del esqueleto. La evaluacion de\n"
        f"un avatar sintetico para Lengua de Senas requiere AMBAS, porque un frame\n"
        f"puede verse perfecto y tener un esqueleto roto (o viceversa)."
    )
    lines.append("")
    lines.append("=" * 64)

    txt = "\n".join(lines)
    with open(SUMMARY_OUT, "w", encoding="utf-8") as f:
        f.write(txt)
    return SUMMARY_OUT, txt


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)

    print("#" * 64)
    print("# Tarea 2 - PID: pipeline completo")
    print("#" * 64)

    for script in PIPELINE:
        correr_script(script)

    print("\n" + "#" * 64)
    print("# Generando figuras")
    print("#" * 64)
    paths = [
        fig_degradations_grid(),
        fig_ssim_vs_degradation(),
        fig_landmark_perturbations(),
        fig_mpjpe_vs_sigma(),
    ]
    for p in paths:
        print(f"  guardada: {p}")

    print("\n" + "#" * 64)
    print("# Resumen ejecutivo")
    print("#" * 64)
    summary_path, summary_txt = escribir_summary()
    print(summary_txt)
    print(f"\nGuardado en: {summary_path}")


if __name__ == "__main__":
    main()
