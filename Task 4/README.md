# Assignment 4: Regularization and Dropout in EEGNet

Team 5: Maria Camila Castaño Martinez, Diego Ivan Heredia Camacho, Emmanuel Moncada Alvarez.

**Question.** Does EEGNet overfit when it learns to tell wrist movement from rest using EEG alone,
and which regularization technique reduces that overfitting the most: L2 (Ridge), L1 (Lasso),
dropout, or data augmentation?

**Answer (subject 005, one split, one run per setting).** Yes. Without regularization the model
reaches 99.0% training accuracy but 88.2% validation accuracy (gap of 10.7 points). Data
augmentation worked best (4 augmented copies per trial: 94.1% validation, gap of 5.6 points),
followed by L1 (λ = 5) and dropout (rate 0.5), which tied at 92.9%. L2 only helped with very large
penalties (λ ≥ 50: 91.8%). Too much dropout (rate 0.75) underfit and was worse than no
regularization at all.

## Task and data

| | |
|---|---|
| Data set | EEG-EMG-WristMotion [1]: eight EEG electrodes over the sensorimotor cortex (C3, C1, C2, C4, CP3, CP1, CP2, CP4), 512 Hz, 320 trials of 10 s while the participant moves the wrist with a robotic exoskeleton |
| Subject | 005 (281 trials left after artifact rejection) |
| Input | 2 s EEG epoch, 8 channels × 1025 samples, z-scored per channel; tensor `(N, 1, 1025, 8)` |
| Output | Probability of Movement (binary: Rest = 3–5 s of the trial, Movement = 5–7 s) |
| Split | 70 / 15 / 15 stratified: 392 / 85 / 85 epochs, seed 0 |
| Model | EEGNet, PyTorch implementation by S. Ravindran [2] (1,433 trainable parameters), BCE loss, Adam (lr 10⁻³), batch 32, 100 epochs |
| Metric | Training and validation accuracy at the final epoch, and their gap; test accuracy is also reported |

EEG is band-pass filtered at 3–30 Hz, and trials are rejected when the variance of any channel or
the 8–30 Hz power has |z| > 2 (MNE-Python). Each experiment changes one thing only and starts from
the same initial weights. For L2, L1 and data augmentation the built-in dropout is switched off, so
λ = 0 (or 0 copies) is the non-regularized baseline.

## Results

Final-epoch accuracy (the full tables are in `results/`, the figures in `figures/`).

| Technique | Best setting | Train | Validation | Gap | Test |
|---|---|---|---|---|---|
| Original EEGNet (dropout 0.25, also active at evaluation) | – | 0.990 | 0.906 | 0.084 | 0.894 |
| No regularization | λ = 0 | 0.990 | 0.882 | 0.107 | 0.941 |
| L2 (Ridge) | λ = 50 | 0.990 | 0.918 | 0.072 | 0.965 |
| L1 (Lasso) | λ = 5 (73% of weights ≈ 0) | 0.997 | 0.929 | 0.068 | 0.965 |
| Dropout | rate 0.5 (keep_prob 0.5) | 0.997 | 0.929 | 0.068 | 0.918 |
| Data augmentation | 4 copies (×5 training set) | 0.997 | 0.941 | 0.056 | 0.965 |

![L1](figures/l1_lasso.png)

What the experiments showed:

- L2 shrank the sum of squared weights about 17-fold at λ = 50 (27-fold at λ = 100) without changing training accuracy, because batch
  normalization after each convolution undoes most changes in kernel scale; the penalty acted mostly
  on the final layer.
- L1 kept about a quarter of the connections and still generalized better than the original model.
  At λ = 10 training became unstable and validation accuracy fell back to 88.2%.
- The original implementation leaves dropout active during evaluation. Switching it off at the same
  rate of 0.25 raised test accuracy from 89.4% to 95.3%.
- Data augmentation (amplitude scaling, ±0.1 s time shift, Gaussian noise, random channel dropout)
  was the only technique that did not limit the model: it fits the training set and still
  generalizes better.

## How to run

```bash
conda create -n a4 python=3.13 && conda activate a4     # or any Python 3.11+ environment
pip install -r requirements.txt
# put the data in data/EEG-EMG-WristMotion/ (see data/README.md)
python run.py                                  # all experiments, same order as the notebook
python run.py --experiment l1 dropout          # only some of them
python -m pytest -q                            # tests, about 20 s, no real data needed
```

`run.py` writes `results/<experiment>_summary.csv` (final epoch, one row per setting),
`results/<experiment>_history.csv` (every epoch) and the six figures in `figures/`. Every setting
lives in `config.yaml`; to analyze another subject, change `data.subject`. The preprocessed epochs
are cached in `data/processed/` the first time, so later runs do not read the raw files again.
Training all 27 models takes roughly as long as running the notebook on CPU.

## Repository layout

```
Task 4/
├── README.md
├── config.yaml              # all hyperparameters and paths (values of the reported run)
├── run.py                   # one command: runs the experiments, writes tables and figures
├── requirements.txt
├── src/
│   ├── config.py            # reads config.yaml
│   ├── data.py              # BCI2000 reading, filtering, artifact rejection, epochs, split
│   ├── model.py             # EEGNet and the evaluation helpers
│   ├── regularization.py    # L2 and L1 costs, weight size and sparsity
│   ├── augmentation.py      # label-preserving EEG augmentation
│   ├── training.py          # training loop shared by every experiment
│   ├── experiments.py       # original, L2, L1, dropout, data augmentation
│   └── plots.py             # the notebook's figures
├── tests/                   # unit, property, regression (against the notebook) and smoke tests
├── data/                    # README with the download instructions (data are not versioned)
├── results/                 # final tables of the reported run (CSV)
├── figures/                 # figures of the reported run (PNG)
└── notebooks/               # the submitted notebook, with explanations and outputs
```

The code in `src/` is the notebook's code split into modules, without changes to the logic. The
regression tests in `tests/test_regression_notebook.py` read the functions directly from the notebook
and check that `src/` gives exactly the same losses, accuracies, weights and preprocessed epochs on
the same inputs. The only addition is a guard in the F1 score, which in the original raised a
division by zero if no epoch was predicted as Movement (this never happened in the reported run).

The tables in `results/` were copied from the printed outputs of the notebook (4 decimals) and the
figures were exported from it; `python run.py` regenerates both, plus the per-epoch histories.

## Limitations

- One subject, one data split and one run per setting. With 85 validation epochs, one epoch is worth
  1.2 points, so the differences between the best settings (L1, dropout and augmentation) are within
  two or three epochs and the ranking needs several splits and subjects to be confirmed.
- Results are reported at the final epoch, without early stopping or model selection on validation.
- To reproduce the original implementation, the model is never put in `eval()` mode: BatchNorm
  normalizes each evaluated set with its own statistics, and in the original model (Section 3)
  dropout is also active during evaluation. The last one or two mini-batches of each epoch are not
  used for training (`range(len(X) // 32 - 1)`), as in [2].
- L2 is applied through Adam, so it is the coupled form of weight decay and not exactly the
  gradient-descent version of the course notebook.
- Only EEG is used; the EMG is filtered but not passed to the network.

## References

[1] Perez Blanco, J. G., & Anteliz Ortiz, J. M. (2025). *EEG-EMG-WristMotion Dataset* (v3). figshare.
https://doi.org/10.6084/m9.figshare.29666735.v3 (CC BY 4.0). Described in Perez-Blanco, J. G., et al.,
An EEG-EMG-kinematics dataset from wrist pointing tasks for biomarker research in neurorehabilitation,
*Scientific Data* (2026).

[2] Ravindran, S. EEGNet (PyTorch implementation). https://github.com/aliasvishnu/EEGNet (MIT License).

[3] Lawhern, V. J., et al. (2018). EEGNet: a compact convolutional neural network for EEG-based
brain–computer interfaces. *Journal of Neural Engineering*, 15(5), 056013.
