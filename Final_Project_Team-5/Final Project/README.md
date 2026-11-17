# Regularización de Modality Utilization en fusión EEG–EMG: ¿más robustez o vulnerabilidad redistribuida?

Proyecto final (Team 5). Red de fusión tardía EEG–EMG (EEGNet por modalidad) para detectar movimiento
de muñeca, entrenada con la regularización de **Modality Utilization (MU)** de Singh et al. (2024)
para forzar un uso balanceado de ambas señales, y evaluada ante ruido en cada modalidad.

**Resultado principal (43 sujetos, 5-fold CV).** La regularización sube el MU del EEG de 0.13 a
0.37–0.49 y mejora la accuracy bajo ruido en el EMG (+4 a +5 puntos frente a la fusión estándar),
pero la empeora bajo ruido en el EEG (−11 a −15 puntos) y cuesta 1.6–5.3 puntos con señales limpias.
Ningún λ mejora el peor caso ante la falla de una sola señal: el balanceo **redistribuye** la
vulnerabilidad en lugar de eliminarla. El ruido por bandas muestra por qué: el daño en el EEG se
concentra en θ/μ/β (W de Kendall = 0.66, frente a 0.20 en el EMG), así que el ruido realista
(confinado a la banda útil) lo afecta casi el doble que el ruido blanco de igual potencia.

---

## 1. Contexto de la tesis

La tesis estudia redes neuronales multimodales para neuroingeniería con EEG y EMG. En trabajo previo
del autor ([Moncada et al., MICAI 2026](https://doi.org/10.1007/978-3-032-44179-9_3)) se aplicó la métrica
MU a esta misma arquitectura con 12 participantes: la fusión igualaba al EMG unimodal, pero dependía
casi por completo de él (MU_EMG = 0.983 frente a MU_EEG = 0.017). Ese trabajo motivó desarrollar
estrategias de regularización para promover un uso más balanceado de las modalidades. Este proyecto
es ese siguiente paso, ahora con 43 participantes.

**Sub-objetivo.** Evaluar si regularizar la fusión hacia un uso balanceado (MU_EEG → 0.5) produce un
sistema más tolerante a la degradación de una de las señales, como ocurriría en control prostético
por envejecimiento, atrofia muscular o desplazamiento de electrodos.

## 2. Planteamiento

| | |
|---|---|
| **Entrada** | Ventanas de 2 s: EEG (8 canales × 1024 muestras) y EMG (8 canales × 1024), tensor `(N, 1, 8, 1024)` por modalidad, z-score por trial y canal |
| **Salida** | Probabilidad de movimiento (binaria: reposo 3–5 s vs. movimiento 5–7 s del trial) |
| **Formulación** | Supervisada, discriminativa, multimodal (fusión tardía) |
| **Hipótesis** | La fusión regularizada con MU (λ > 0) mantiene una accuracy significativamente mayor que la fusión estándar (λ = 0) y que el EMG unimodal cuando una de las señales se degrada, sin perder más de unos puntos con señales limpias |
| **Métrica principal** | Accuracy de test promediada sobre los niveles de ruido (σ² > 0), como la "Average Acc." de Singh et al. (2024) |
| **Regla de decisión** | Wilcoxon pareado entre sujetos (n = 43), corrección de Holm, α = 0.05; IC 95 % bootstrap de la diferencia |

## 3. Estructura del repositorio

```
├── README.md
├── config.yaml            # todos los hiperparámetros y rutas (valores de la corrida reportada)
├── train.py               # entrena extractores unimodales + fusión para cada λ (reanudable)
├── evaluate.py            # tablas, verificación, robustez, curva de λ y ruido por bandas
├── requirements.txt
├── src/
│   ├── config.py          # lee config.yaml
│   ├── models.py          # EEGNet, clasificador unimodal, fusión tardía
│   ├── metrics.py         # métricas, evaluación y Modality Utilization
│   ├── training.py        # pre-entrenamiento unimodal y fusión con pérdida de MU
│   ├── data.py            # lectura BCI2000, filtrado, rechazo de artefactos, ventanas
│   ├── cv.py              # 5-fold estratificado agrupado por trial, firmas, guardado
│   ├── embeddings.py      # caché de embeddings congelados y reportes por fold
│   ├── diagnostics.py     # diagnóstico opcional
│   ├── pipeline.py        # procesamiento por sujeto y recarga de modelos
│   ├── robustness.py      # ruido gaussiano blanco en inferencia
│   ├── bands.py           # ruido de igual potencia por bandas de frecuencia
│   ├── runner.py          # ejecuta las etapas de análisis
│   └── stages/            # etapas de evaluate.py
├── tests/                 # pruebas unitarias + prueba de humo de punta a punta (pytest)
├── data/                  # README con la descarga del dataset (los datos no se versionan)
├── results/               # CSV finales de la corrida reportada (los > 10 MB en .csv.gz)
├── figures/               # figuras finales (PNG y PDF)
├── notebooks/             # notebook original (referencia; la lógica vive en src/)
└── report/                # reporte, presentación y resumen
```

El código de `src/` es el del notebook original reorganizado en módulos, sin cambios de lógica. Se
verificó que, con los mismos datos y semillas, el repositorio y el notebook producen **los mismos 18
CSV, valor por valor**, y que `evaluate.py --from-results` regenera exactamente las tablas reportadas.

## 4. Datos

**Dataset.** Perez Blanco, J. G., & Anteliz Ortiz, J. M. (2025). *EEG-EMG-WristMotion Dataset* (versión 3).
figshare. https://doi.org/10.6084/m9.figshare.29666735.v3 — licencia CC BY 4.0.

Los datos **no se incluyen** en el repositorio. Descárgalos y colócalos así (o cambia `data.base_path`):

```
data/EEG-EMG-WristMotion/
├── 001/sub-01_task-WristPointingTask_run-03_eeg.dat ... run-10_eeg.dat
├── 002/...
└── ...
```

- **Sujetos:** 001–045, excluyendo 017 y 019 por mala calidad de la señal → **43 sujetos** (`data.exclude_subjects`).
- **Registro:** BCI2000, 512 Hz, runs 03–10, 40 trials por run, 10 s por trial; etiqueta en t = 6 s.
- **Canales:** EEG C3, C1, C2, C4, CP3, CP1, CP2, CP4; EMG M1L–M4R (8 canales).

**Preprocesamiento** (`src/data.py`):
1. EEG: pasa-banda IIR 3–30 Hz. EMG: pasa-altas IIR 20 Hz (MNE).
2. Rechazo de trials: varianza por canal con |z| > 2 en cualquier canal EEG; después, potencia μ/β
   (8–30 Hz) con |z| > 2. Los mismos trials se descartan en EMG.
3. Ventanas de 2 s: reposo = 3–5 s, movimiento = 5–7 s del mismo trial (clases balanceadas).
4. z-score por trial y por canal. Se guarda en caché `.npz` por sujeto.

**Partición** (`src/cv.py`): 5-fold estratificado **agrupado por trial** (las dos ventanas de un trial
nunca quedan en lados distintos). Dentro de cada fold, 1/5 de los folds de entrenamiento pasa a
validación (early stopping y selección de modelo); el test nunca se usa para decidir nada.

## 5. Modelo y entrenamiento

**Arquitectura** (`src/models.py`): una rama EEGNet (Lawhern et al., 2018) por modalidad, entrada `(N, 1, 8, 1024)`:
convolución temporal (16 filtros, núcleo 256 = Fs/2) → BN → convolución espacial depthwise (D = 2) → BN →
ELU → AvgPool(4) → Dropout(0.25) → convolución separable (núcleo 16, 32 filtros) → BN → ELU → AvgPool(8) →
Dropout(0.25) → AvgPool global → sigmoide. Embedding de 32 valores por modalidad. La fusión concatena
ambos embeddings (64) → FC-512 → ReLU → FC-1 (logit).

| Componente | Parámetros |
|---|---|
| Backbone EEGNet (una modalidad) | 6,048 |
| Clasificador unimodal (backbone + FC) | 6,081 |
| Fusión completa | 45,889 (33,793 entrenables; backbones congelados) |

**Procedimiento** (`src/training.py`, `src/pipeline.py`), por fold:
1. Pre-entrenar un clasificador unimodal EEG y uno EMG (BCE, Adam, lr = 1e-3, batch 32, ≤ 250 épocas,
   early stopping con paciencia 50 sobre validación).
2. Congelar los backbones y entrenar las capas de decisión de la fusión para cada
   λ ∈ {0, 1, 2, 5, 10, 20, 50, 100} (≤ 100 épocas, misma paciencia).

**Objetivo de la fusión** (Singh et al., 2024, Algorithm 2):

L_total = L_task + λ(i) · (MU_EEG − MU_targ)²,  con  λ(i) = max(0, λ_max · (1 − e^{β(δ − i)}))

- L_task = BCE con logits.
- MU_EEG = |L_task − L_EEG,shuffle| / (|L_task − L_EEG,shuffle| + |L_task − L_EMG,shuffle|), calculado
  en cada mini-batch barajando la modalidad correspondiente.
- MU_targ = 0.5, β = 0.5, δ = 0, i = época. **λ = 0 es la fusión estándar (baseline).**
- El criterio de validación usa λ_max fijo; se restauran los pesos con menor pérdida de validación.

**Semillas:** `cv.seed = 0` fija el reparto en folds y la inicialización; el MU de evaluación usa la
semilla `cv.seed + fold` (10 permutaciones). El ruido de evaluación es determinista
(`robustness.noise_seed = 2024` + sujeto, fold, nivel, repetición y modalidad), y todos los modelos ven la
misma realización de ruido (comparaciones pareadas).

**Hardware de la corrida reportada:** Windows 11, procesador Intel Core Ultra (Family 6 Model 198), **solo
CPU** (sin GPU), Python 3.13.16, PyTorch 2.14.1+cpu.

## 6. Protocolo de evaluación

| Experimento | Qué mide | Dónde |
|---|---|---|
| **Baselines** | EEG unimodal, EMG unimodal y fusión estándar (λ = 0), mismos datos y partición | `tablas` |
| **Ruido blanco** (hipótesis principal) | Ruido gaussiano N(0, σ²) solo en inferencia sobre EEG, EMG o ambas; σ² ∈ {0.06, 0.09, 0.12} (niveles de Singh et al.) y {0.25, 0.5, 1, 2, 4}; 5 realizaciones por nivel. Como las ventanas tienen varianza 1, SNR = −10·log10(σ²) | `robustez`, `robustez_analisis` |
| **Ablación** | Barrido de λ (único factor que cambia), curva de compromiso y mejor λ según dos criterios: promedio de escenarios y peor falla de una sola señal | `compromiso` |
| **Diagnóstico / fallos** | Ruido de **igual potencia** confinado a una banda (θ 3–8, α/μ 8–13, β 13–30, 30–60, 60–120, 120–256 Hz), ruido blanco y ruido filtrado con la banda del preprocesamiento; σ² ∈ {0.12, 1}; Friedman + W de Kendall entre bandas, Wilcoxon blanco vs. filtrado | `bandas`, `bandas_analisis` |

**Métricas:** accuracy (principal), AUC, F1, precisión y κ de Cohen (secundarias), y MU por modalidad
(diagnóstico). **Incertidumbre:** la unidad estadística es el sujeto (se promedia sobre folds y
realizaciones de ruido); IC 95 % bootstrap (10,000 remuestreos) y Wilcoxon pareado con Holm.

**Qué no establecen las métricas.** La accuracy bajo ruido simulado no mide robustez ante artefactos
reales (movimiento, EMG que contamina el EEG) ni ante envejecimiento real. El MU mide dependencia ante
sustituciones realistas (barajar muestras), no inmunidad ante entradas corruptas fuera de distribución.
Los modelos son por sujeto: no se evalúa la generalización entre sujetos.

## 7. Resultados (43 sujetos)

Accuracy de test (%), media entre sujetos. "Ruido" = promedio sobre σ² > 0. Fuente:
`results/robustez_ruido/compromiso_resumen_acc.csv`.

| Modelo | Limpio | Ruido EMG | Ruido EEG | Ruido ambas | Peor falla de 1 señal | MU_EEG |
|---|---|---|---|---|---|---|
| EEG unimodal | 81.2 | 81.2 | 61.9 | 61.9 | 61.9 | – |
| EMG unimodal | 95.3 | 70.9 | 95.3 | 70.9 | 70.9 | – |
| **Fusión λ = 0 (baseline)** | **95.8** | 76.0 | **87.5** | **71.6** | 74.3 | 0.127 |
| Fusión λ = 1 | 94.2 | 80.2 | 76.8 | 69.5 | **74.4** | 0.373 |
| Fusión λ = 5 | 92.7 | 80.9 | 74.5 | 68.7 | 73.6 | 0.446 |
| Fusión λ = 20 | 91.8 | **81.0** | 73.7 | 68.2 | 73.1 | 0.472 |
| Fusión λ = 100 | 90.5 | 79.9 | 72.5 | 67.3 | 71.7 | 0.489 |

- **Hipótesis confirmada solo para la falla del EMG:** bajo ruido en el EMG, λ = 20 supera a λ = 0 por
  +5.0 puntos (IC [3.6, 6.4], gana en 36/43 sujetos, p_Holm = 1.7 × 10⁻⁶) y al EMG unimodal por +10.1
  (41/43 sujetos, p_Holm = 4.8 × 10⁻¹⁰).
- **Refutada en general:** bajo ruido en el EEG, el modelo balanceado pierde 11–15 puntos frente a
  λ = 0; en el peor caso ante la falla de una sola señal no hay diferencia (λ = 1 vs. λ = 0: +0.15 puntos,
  IC [−1.8, 2.0], p = 0.79).
- **Ablación:** casi todo el efecto ocurre entre λ = 0 y λ = 1; con λ mayores el costo en limpio sigue
  creciendo sin más robustez.
- **Ruido por bandas (σ² = 0.12):** el EEG es sensible a la banda (W = 0.66; peor β 13–30 Hz, −23.3 puntos;
  menos dañina 120–256 Hz, −5.4), el EMG mucho menos (W = 0.20). El ruido filtrado a 3–30 Hz daña al EEG
  más que el blanco (−21.8 vs. −11.6 puntos; p_Holm < 10⁻⁶); en el EMG no hay diferencia.

Figuras: `figures/robustez_acc.png`, `figures/compromiso_lambda_acc.png`, `figures/robustez_bandas_acc.png`.

## 8. Cómo reproducir

```bash
pip install -r requirements.txt

# A) Regenerar todas las tablas y figuras desde los resultados incluidos (sin datos, minutos)
python evaluate.py --stage all --from-results

# B) Reproducción completa (requiere el dataset en data.base_path)
python train.py                         # 43 sujetos × 5 folds × 8 λ; reanudable
python evaluate.py --stage all --export # robustez, curva de λ y bandas; copia a results/ y figures/

# Pruebas automáticas (~30 s, datos sintéticos): splits sin fuga, warmup de λ, MU en [0, 1],
# potencia y espectro del ruido por banda, ruido determinista y prueba de humo de punta a punta
pytest tests

# Corrida parcial
python train.py --subjects 001 002
python evaluate.py --stage robustez robustez_analisis --subjects 001 002
```

`train.py` y las etapas `robustez` y `bandas` son reanudables: si se interrumpen, continúan donde
quedaron, y lo ya entrenado con la misma configuración se reutiliza.

## 9. Almacenamiento de artefactos

- **En el repositorio:** código, configuración, CSV finales (`results/`, los > 10 MB comprimidos en
  `.csv.gz`) y figuras.
- **Fuera del repositorio** (`.gitignore`; se regeneran con `train.py`):
  - Checkpoints `modelos_MU_CV5_sub-XXX.pt`: pesos de los unimodales y de cada fusión, índices de cada
    split y la configuración, para recargar y reevaluar sin reentrenar (`evaluate.py --stage verificar`).
  - Datos preprocesados `datos_MU_sub-XXX.npz` y embeddings congelados (`embeddings_MU_CV5/`).
- **Datos crudos:** no se redistribuyen; se descargan de figshare (CC BY 4.0).

## 10. Referencias

- Moncada, E., Perez-Blanco, J. G., Hernández-Rojas, L. G., Markopoulos, P., & Antelis, J. M. (2027).
  Modality Utilization in EEG–EMG Multimodal Neural Networks for Movement Detection. En *MICAI 2026*,
  LNAI 17150, pp. 46–57. Springer. https://doi.org/10.1007/978-3-032-44179-9_3
- Singh, S., Saber, E., Markopoulos, P. P., & Heard, J. (2024). Regulating Modality Utilization within
  Multimodal Fusion Networks. *Sensors*, 24(18), 6054.
- Lawhern, V. J., et al. (2018). EEGNet: a compact convolutional neural network for EEG-based
  brain–computer interfaces. *Journal of Neural Engineering*, 15(5), 056013.
- Perez Blanco, J. G., & Anteliz Ortiz, J. M. (2025). EEG-EMG-WristMotion Dataset. figshare.
  https://doi.org/10.6084/m9.figshare.29666735.v3
