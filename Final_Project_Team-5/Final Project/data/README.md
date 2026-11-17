# Datos

Los datos crudos **no se incluyen** en el repositorio. Descárgalos de:

> Perez Blanco, J. G., & Anteliz Ortiz, J. M. (2025). *EEG-EMG-WristMotion Dataset* (v3). figshare.
> https://doi.org/10.6084/m9.figshare.29666735.v3 — licencia CC BY 4.0

y colócalos aquí con una subcarpeta por sujeto:

```
data/EEG-EMG-WristMotion/
├── 001/sub-01_task-WristPointingTask_run-03_eeg.dat ... run-10_eeg.dat
├── 002/...
└── ...
```

Si los guardas en otro lugar, cambia `data.base_path` en `config.yaml`. Los datos derivados
(`datos_MU_sub-XXX.npz`) los genera `train.py` en `output.out_dir` y nunca sobrescriben los crudos.
