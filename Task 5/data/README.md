# Data

The raw recordings are **not** included in the repository. Download them from:

> Perez Blanco, J. G., & Anteliz Ortiz, J. M. (2025). *EEG-EMG-WristMotion Dataset* (v3). figshare.
> https://doi.org/10.6084/m9.figshare.29666735.v3 (CC BY 4.0)

and place them here, with one sub-folder per subject:

```
data/EEG-EMG-WristMotion/
└── 005/
    ├── sub-05_task-WristPointingTask_run-03_eeg.dat
    ├── ...
    └── sub-05_task-WristPointingTask_run-10_eeg.dat
```

Only subject 005 (runs 03 to 10, BCI2000 `.dat` files) is needed for the reported results. If the
data are somewhere else, change `data.base_path` in `config.yaml`.

The first run of `run.py` writes the cleaned epochs to `data/processed/eeg_movement_rest_sub-005.npz`.
That file is derived data: it is ignored by Git and can be deleted at any time.
