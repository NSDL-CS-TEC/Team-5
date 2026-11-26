# Assignment 5: Optimization and Learning Rate Schedulers

Team 5: Maria Camila Castaño Martinez, Diego Ivan Heredia Camacho, Emmanuel Moncada Alvarez.

**Question.** In the best configuration of Assignment 4 (data augmentation ×5), how do the optimizer
(gradient descent, momentum, Adam) and the learning rate schedule (constant, exponential decay,
step decay) change the training and validation loss and the final accuracy of a shallow fully
connected network that tells wrist movement from rest using EEG?

**Answer (subject 005, one split, one run per setting).** With the same learning rate (α = 0.01),
gradient descent and momentum behaved almost the same: lowest validation loss 0.34 at epoch 31, then
overfitting (validation loss 0.39 at epoch 100). Adam reached its lowest validation loss after one
epoch and then memorized the training set (validation loss 2.00). Both schedulers stopped the rise of
the validation loss for gradient descent and momentum (0.34 at epoch 100) and helped Adam much less.
In this problem the schedule mattered more than the optimizer.

## Task and data

| | |
|---|---|
| Data set | EEG-EMG-WristMotion [1]: eight EEG electrodes over the sensorimotor cortex, 512 Hz, wrist movements with a robotic exoskeleton |
| Subject and split | 005, 281 clean trials, Rest (3–5 s) vs. Movement (5–7 s); the same 70 / 15 / 15 split as Assignment 4 (392 / 85 / 85 epochs) |
| Regularization | Best setting of Assignment 4: 4 augmented copies of each training trial (1,960 training epochs), no dropout or L1/L2 |
| Input | 144 features per epoch: upper triangle of the log spatial covariance (8 × 8) in four bands (θ 4–8, μ 8–12, low β 13–20, high β 20–30 Hz), standardized with the training-set statistics |
| Model | Shallow fully connected network: Linear(144, 32) + ReLU → Linear(32, 1) + sigmoid, 4,673 parameters, BCE loss, batch 32, 100 epochs |
| Optimizers | Mini-batch gradient descent, momentum (β = 0.9), Adam (β₁ = 0.9, β₂ = 0.999, ε = 10⁻⁸), all with α₀ = 0.01 |
| Schedules | Constant; exponential decay `update_lr()` of the course notebook with decayRate = 0.05; own step decay, ×0.5 every 20 epochs |
| Metrics | Training and validation loss (mean BCE) per epoch, final accuracy; training metrics are measured on the original, non-augmented training epochs |

A fully connected network has no convolutions to learn frequency or spatial filters, so it receives
the information that EEGNet's filters extract: the power and coupling of the channels in the bands
where movement suppresses the mu and beta rhythms. With a logistic regression, log band power alone
reached about 73% validation accuracy, and adding the covariance between channels raised it to 85%.

## Results

Final epoch of the 9 runs (`results/schedulers_summary.csv`; part (a) alone is in
`results/optimizers_summary.csv`).

| Optimizer | Schedule | Train acc | Val acc | Test acc | Train loss | Val loss | Min val loss (epoch) |
|---|---|---|---|---|---|---|---|
| Gradient descent | constant | 0.997 | 0.847 | 0.835 | 0.037 | 0.389 | 0.339 (31) |
| Gradient descent | exponential | 0.959 | 0.824 | 0.871 | 0.154 | 0.341 | 0.340 (72) |
| Gradient descent | step | 0.962 | 0.824 | 0.859 | 0.144 | 0.342 | 0.339 (45) |
| Momentum | constant | 0.997 | 0.859 | 0.835 | 0.038 | 0.386 | 0.338 (31) |
| Momentum | exponential | 0.959 | 0.824 | 0.871 | 0.154 | 0.341 | 0.340 (73) |
| Momentum | step | 0.962 | 0.824 | 0.859 | 0.145 | 0.341 | 0.338 (45) |
| Adam | constant | 1.000 | 0.882 | 0.812 | 0.000 | 1.997 | 0.364 (1) |
| Adam | exponential | 1.000 | 0.859 | 0.847 | 0.000 | 1.271 | 0.364 (1) |
| Adam | step | 1.000 | 0.859 | 0.812 | 0.000 | 2.253 | 0.364 (1) |

![Training vs. validation loss](figures/schedulers_train_val_loss_grid.png)

What the experiments showed:

- With the notebook's formula, v = βv + (1 − β)dW, momentum keeps the step size of gradient descent
  and only smooths its direction. With standardized features the cost surface is smooth, so there
  was little oscillation to damp and the two curves are nearly identical.
- Adam's per-parameter step size made it converge in one epoch, but at α = 0.01 (ten times its
  default) it then overfit. Its validation accuracy was the highest and its test accuracy the
  lowest, so its predictions became overconfident: accuracy alone is not enough to compare optimizers.
- The schedulers acted as a mild regularizer for gradient descent and momentum: smaller steps at the
  end kept the validation loss at its minimum and lowered training accuracy from 99.7% to about 96%.
  Validation accuracy dropped by two or three validation epochs (85–86% to 82.4%), while test accuracy rose
  (83.5% to 85.9–87.1%), so with 85 epochs per set these accuracy changes are within noise.
- For Adam the schedules came too late, because it overfit while α was still high. Exponential
  decay (which lowers α from the first epoch) reduced its final validation loss to 1.27; step decay,
  which keeps α until epoch 20, did not.

## How to run

```bash
conda create -n a5 python=3.13 && conda activate a5     # or any Python 3.11+ environment
pip install -r requirements.txt
# put the data in data/EEG-EMG-WristMotion/ (see data/README.md)
python run.py               # part (a) and part (b): 9 runs, tables and figures
python run.py --part a      # only the three optimizers with a constant learning rate
python -m pytest -q         # tests, about 15 s, no real data needed
```

`run.py` writes `results/optimizers_summary.csv`, `results/schedulers_summary.csv` and
`results/history.csv` (every epoch of every run: learning rate, losses, accuracies, validation AUC
and F1), and the seven figures in `figures/`. All settings are in `config.yaml`. The preprocessed
epochs are cached in `data/processed/` the first time.

## Repository layout

```
Task 5/
├── README.md
├── config.yaml              # all hyperparameters and paths (values of the reported run)
├── run.py                   # one command: runs the experiments, writes tables and figures
├── requirements.txt
├── src/
│   ├── config.py            # reads config.yaml
│   ├── data.py              # same loading and cleaning as Assignment 4
│   ├── augmentation.py      # same augmentation as Assignment 4
│   ├── features.py          # band-pass filtering and log-covariance features
│   ├── model.py             # shallow fully connected network and evaluation
│   ├── optim_sched.py       # optimizers, update_lr() (course notebook) and step_lr_decay() (own)
│   ├── training.py          # training loop with a per-epoch learning rate, summary row
│   ├── experiments.py       # part (a) optimizers, part (b) optimizer × schedule
│   └── plots.py             # the notebook's figures
├── tests/                   # unit, property, regression (against the notebook) and smoke tests
├── data/                    # README with the download instructions (data are not versioned)
├── results/                 # final tables of the reported run (CSV)
├── figures/                 # figures of the reported run (PNG)
└── notebooks/               # the submitted notebook, with explanations and outputs
```

The code in `src/` is the notebook's code split into modules, without changes to the logic. The
regression tests in `tests/test_regression_notebook.py` read the functions directly from the
notebook and check that `src/` gives exactly the same augmented set, features, learning rates,
losses and metrics for the 9 optimizer × schedule combinations, and the same preprocessed epochs.
The only addition is a guard in the F1 score, which in the original raised a division by zero if no
epoch was predicted as Movement (this never happened in the reported run).

The tables in `results/` were copied from the printed outputs of the notebook (4 decimals) and the
figures were exported from it; `python run.py` regenerates both, plus the per-epoch histories.

## Limitations

- One subject, one split and one run per setting; one validation epoch is worth 1.2 points.
- The same α₀ = 0.01 was used for the three optimizers so that only the update rule changes. That
  is a fair comparison of the rules, but not of each optimizer at its best learning rate (Adam's
  default is 10⁻³), and there is no early stopping.
- The momentum implementation starts the velocity at the first gradient (PyTorch) instead of zero
  (course notebook); after the first steps the two are the same.
- The features were chosen by comparing alternatives on the validation set, so validation accuracy
  is slightly optimistic; the test set was not used for any choice.
- Only EEG is used.

## References

[1] Perez Blanco, J. G., & Anteliz Ortiz, J. M. (2025). *EEG-EMG-WristMotion Dataset* (v3). figshare.
https://doi.org/10.6084/m9.figshare.29666735.v3 (CC BY 4.0).

[2] Pfurtscheller, G., & Lopes da Silva, F. H. (1999). Event-related EEG/MEG synchronization and
desynchronization: basic principles. *Clinical Neurophysiology*, 110(11), 1842–1857.

[3] Barachant, A., Bonnet, S., Congedo, M., & Jutten, C. (2012). Multiclass brain–computer interface
classification by Riemannian geometry. *IEEE Transactions on Biomedical Engineering*, 59(4), 920–928.

[4] Kingma, D. P., & Ba, J. (2015). Adam: a method for stochastic optimization. *ICLR*.
