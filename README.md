# Tarea 2 - PID: Evaluación de SSIM y MPJPE sobre WLASL

Continuación natural de la Tarea 1. Se toma **un único frame** del video `later` (id 32320, dataset WLASL) — el mismo video usado en la Tarea 1 — y se evalúan dos métricas que miden cosas distintas:

- **SSIM** (Structural Similarity Index) entre el frame original y nueve versiones degradadas (desenfoque, ruido y compresión JPEG).
- **MPJPE** (Mean Per Joint Position Error) entre los 21 landmarks originales de la mano derecha y tres versiones perturbadas con ruido gaussiano sobre las coordenadas normalizadas.

El objetivo conceptual es mostrar empíricamente que **SSIM y MPJPE son independientes**: una imagen puede tener SSIM = 1 (visualmente intacta) y al mismo tiempo MPJPE alto (configuración corporal asociada rota). Esto justifica que la evaluación de avatares sintéticos para Lengua de Señas requiera ambas métricas simultáneamente.

## Insumo base

| Campo | Valor |
|---|---|
| Video | `later` (id 32320, WLASL) |
| Resolución | 320 × 240 px |
| FPS | 25 |
| Duración | 3.28 s (82 frames) |
| Frame de referencia | **frame 26** (pico del núcleo identificado en Tarea 1, y normalizada = 0.541) |

El video crudo se reutiliza desde `WASL/raw_videos/32320.mp4` (un nivel arriba de esta carpeta).

## Estructura del repositorio

```
tarea_PID_act2/
├── src/
│   ├── extract_reference_frame.py     # frame y landmarks originales
│   ├── apply_visual_degradations.py   # 9 frames degradados (3x3)
│   ├── perturb_landmarks.py           # 3 versiones de landmarks perturbados
│   ├── compute_ssim.py                # SSIM original vs cada degradado
│   ├── compute_mpjpe.py               # MPJPE original vs cada perturbado
│   └── run_all.py                     # pipeline end-to-end + 4 figuras
├── data/
│   ├── frame_original.png
│   ├── landmarks_original.npy
│   ├── blur_sigma{2,5,10}.png
│   ├── noise_std{10,25,50}.png
│   ├── jpeg_q{50,25,10}.png
│   └── landmarks_sigma_{small,med,large}.npy
├── results/
│   ├── ssim_results.csv
│   ├── mpjpe_results.csv
│   └── summary.txt
├── figures/
│   ├── fig_degradations_grid.png
│   ├── fig_ssim_vs_degradation.png
│   ├── fig_landmark_perturbations.png
│   └── fig_mpjpe_vs_sigma.png
├── README.md
├── requirements.txt
└── LICENSE
```

## Instalación

```bash
pip install -r requirements.txt
```

Las versiones de Python, MediaPipe, OpenCV, NumPy, Matplotlib y pandas son las mismas usadas en la Tarea 1 (entorno `lsm_env` del proyecto WASL). Se añaden `scikit-image` (para SSIM) y `Pillow` (utilería de imagen).

## Ejecución

```bash
python src/run_all.py
```

Esto corre, en orden:

1. `extract_reference_frame.py` (genera `data/frame_original.png` y `data/landmarks_original.npy`)
2. `apply_visual_degradations.py` (genera los 9 frames degradados en `data/`)
3. `perturb_landmarks.py` (genera los 3 archivos perturbados en `data/`)
4. `compute_ssim.py` (escribe `results/ssim_results.csv` e imprime tabla)
5. `compute_mpjpe.py` (escribe `results/mpjpe_results.csv` e imprime tabla)

Y al final genera las 4 figuras en `figures/` a 300 dpi y `results/summary.txt` con el resumen ejecutivo para el reporte.

También se puede correr cada script de forma independiente desde `src/`.

## Resultados esperados

Tabla típica de SSIM (los valores exactos quedan en `results/ssim_results.csv`):

| Categoría | Nivel suave | Nivel medio | Nivel fuerte |
|---|---|---|---|
| `blur`   (σ) | σ=2 → SSIM≈0.90 | σ=5 → ≈0.75 | σ=10 → ≈0.55 |
| `noise`  (std) | std=10 → ≈0.85 | std=25 → ≈0.55 | std=50 → ≈0.30 |
| `jpeg`   (Q) | Q=50 → ≈0.93 | Q=25 → ≈0.85 | Q=10 → ≈0.65 |

> Los valores anteriores son **rangos esperados**, no compromisos exactos; los números finales (los que se usan en el reporte) son los que imprime `run_all.py` y los que quedan escritos en `results/`.

Tabla típica de MPJPE:

| Nivel | σ (norm) | MPJPE (norm) | MPJPE (px) |
|---|---|---|---|
| small | 0.005 | ≈0.005 | ≈1.5 |
| med   | 0.020 | ≈0.020 | ≈6.0 |
| large | 0.050 | ≈0.050 | ≈14.5 |

## Hardware utilizado

- Lenovo Legion Pro 5
- AMD Ryzen 9 8945HX
- 32 GB RAM
- NVIDIA RTX 5070 Laptop GPU (8 GB VRAM)
- Windows 11 Home

MediaPipe se ejecuta en CPU vía XNNPACK (no requiere GPU).

## Autor

Carlos Alejandro Guadarrama Romero
M.Sc. student, UAEMex

## Materia

Procesamiento de Imágenes Digitales
Dr. Javier Salas García
Periodo 2026A
