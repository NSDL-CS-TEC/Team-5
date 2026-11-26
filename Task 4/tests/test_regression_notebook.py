"""Regression tests: src/ must give exactly the same numbers as the notebook's own code.

The notebook's functions are read straight from notebooks/Assignment4_Regularization_and_Dropout.ipynb
and run on the same synthetic data (few epochs, so the tests are fast)."""
import os
from functools import partial

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score

from conftest import notebook_cells, notebook_definitions, synthetic_epochs
from src.augmentation import build_augmented_train_set
from src.config import load_config
from src.data import preprocess_trials, read_bci2000_trials, split_data
from src.experiments import _l1, _l2
from src.model import evaluate, evaluate_without_dropout
from src.training import train_model

EPOCHS = 3


def _namespace(sets):
    (Xtr, ytr), (Xva, yva), (Xte, yte) = sets['train'], sets['val'], sets['test']
    return dict(X_train=Xtr, y_train=ytr, X_val=Xva, y_val=yva, X_test=Xte, y_test=yte,
                device=torch.device('cpu'), SEED=0, N_EPOCHS=EPOCHS, N_CHANNELS=8, N_TIMES=Xtr.shape[2],
                Fs=512, SUBJECT='005', eeg_channels=['C3'], np=np, torch=torch, nn=nn, F=F, optim=optim, plt=plt,
                accuracy_score=accuracy_score, precision_score=precision_score,
                recall_score=recall_score, roc_auc_score=roc_auc_score)


def _nb(sets):
    ns = _namespace(sets)
    return notebook_definitions([1, 3, 4, 5, 6], ns,
                                keep_assign={'criterion', 'm', 'N_EPOCHS_REG', 'SPARSITY_THR', 'NOISE_STD',
                                             'SCALE_RANGE', 'MAX_SHIFT', 'P_CH_DROP'})


def _same(a, b):
    np.testing.assert_array_equal(np.asarray(a, float), np.asarray(b, float))


def test_original_training_matches_notebook():
    # the notebook's F1 has no zero-division guard, so this test uses a set where both classes are
    # predicted from the first epoch on
    X, y = synthetic_epochs(n=160, rest_amp=3.0, move_amp=0.3, seed=1)
    sets = {'train': (X[:96], y[:96]), 'val': (X[96:128], y[96:128]), 'test': (X[128:], y[128:])}
    ns = _namespace(sets)
    cells = notebook_cells()
    plt.show = lambda *a, **k: None
    exec(cells[1], ns)          # EEGNet, evaluate, seed, net, criterion, optimizer
    loop = cells[2].replace('N_EPOCHS = 100', f'N_EPOCHS = {EPOCHS}')
    assert loop != cells[2]
    exec(loop, ns)              # original training loop, shortened to EPOCHS epochs
    _, hist = train_model(*sets['train'], sets, dropout=0.25, n_epochs=EPOCHS,
                          params=('acc', 'auc', 'fmeasure'), eval_fn=evaluate)
    _same(ns['history']['loss'], hist['cost'])
    for name in ('train', 'val', 'test'):
        nb = np.array(ns['history'][name])
        for j, p in enumerate(('acc', 'auc', 'fmeasure')):
            _same(nb[:, j], hist[f'{name}_{p}'])


def test_l2_matches_notebook(sets):
    ns = _nb(sets)
    m = len(sets['train'][0])
    for lambd in (0, 5, 100):
        nb_model, nb_hist = ns['train_with_l2'](lambd, n_epochs=EPOCHS)
        model, hist = train_model(*sets['train'], sets, dropout=0.0, n_epochs=EPOCHS,
                                  penalty=partial(_l2, lambd=lambd, m=m))
        for k in ('cost', 'cross_entropy', 'train_acc', 'val_acc', 'test_acc'):
            _same(nb_hist[k], hist[k])
        assert ns['sum_squared_weights'](nb_model) == ns['sum_squared_weights'](model)


def test_l1_matches_notebook(sets):
    ns = _nb(sets)
    m = len(sets['train'][0])
    for lambd in (0.5, 5):
        nb_model, nb_hist = ns['train_with_l1'](lambd, n_epochs=EPOCHS)
        model, hist = train_model(*sets['train'], sets, dropout=0.0, n_epochs=EPOCHS,
                                  penalty=partial(_l1, lambd=lambd, m=m))
        for k in ('cost', 'cross_entropy', 'train_acc', 'val_acc', 'test_acc'):
            _same(nb_hist[k], hist[k])
        _same(ns['all_weights'](nb_model), ns['all_weights'](model))


def test_dropout_matches_notebook(sets):
    ns = _nb(sets)
    for kp in (1.0, 0.5):
        _, nb_hist = ns['train_with_dropout'](kp, n_epochs=EPOCHS)
        _, hist = train_model(*sets['train'], sets, dropout=1 - kp, n_epochs=EPOCHS,
                              eval_fn=evaluate_without_dropout)
        for k in ('cost', 'train_acc', 'val_acc', 'test_acc'):
            _same(nb_hist[k], hist[k])


def test_augmentation_matches_notebook(sets):
    ns = _nb(sets)
    for n_copies in (0, 2):
        X_nb, y_nb = ns['build_augmented_train_set'](n_copies)
        X_tr, y_tr = build_augmented_train_set(*sets['train'], n_copies, seed=0)
        _same(X_nb, X_tr); _same(y_nb, y_tr)
        _, nb_hist = ns['train_with_augmentation'](X_nb, y_nb, n_epochs=EPOCHS)
        _, hist = train_model(X_tr, y_tr, sets, dropout=0.0, n_epochs=EPOCHS)
        for k in ('cost', 'train_acc', 'val_acc', 'test_acc'):
            _same(nb_hist[k], hist[k])


def test_data_pipeline_matches_notebook(fake_bci2000, tmp_path):
    cfg = load_config()
    cfg['data'].update(base_path=str(tmp_path), runs=[3, 4], expected_trials_per_run=10)
    ns = dict(base_path=str(tmp_path), runs=['03', '04'], Fs=512, samples_per_trial=5120,
              expected_trials_per_run=10, label_sample=6 * 512)
    notebook_definitions([0], ns, keep_assign={'eeg_channels', 'emg_channels', 'ch_names', 'ch_types'})
    X_nb, Xemg_nb, y_nb, n_nb = ns['prepare_subject_data']('005')

    trials, labels = read_bci2000_trials(cfg['data'], '005')
    X, Xemg, y, n = preprocess_trials(trials, labels, cfg['data'], cfg['preprocessing'])
    assert n == n_nb and n < 20                                  # some trials were rejected
    _same(X_nb, X); _same(Xemg_nb, Xemg); _same(y_nb, y)
    assert X.shape[1:] == (1, 8, 1025)

    # and the split of the notebook
    from sklearn.model_selection import train_test_split
    Xt, Xte, yt, yte = train_test_split(X_nb, y_nb, test_size=0.15, stratify=y_nb, random_state=0)
    s = split_data(X, y, cfg['split'], seed=0)
    _same(np.ascontiguousarray(Xte.transpose(0, 1, 3, 2)), s['test'][0])
