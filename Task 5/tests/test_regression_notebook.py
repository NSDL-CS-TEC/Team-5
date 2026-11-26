"""Regression tests: src/ must give exactly the same numbers as the notebook's own code.

The notebook's functions are read straight from notebooks/Assignment5_Optimization_LR_Schedulers.ipynb
and run on the same synthetic data (few epochs, so the tests are fast)."""
import math

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from scipy.signal import butter, sosfiltfilt
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score

import pytest

from conftest import notebook_cells, notebook_definitions, synthetic_epochs
from src.augmentation import build_augmented_train_set
from src.config import load_config
from src.data import preprocess_trials, read_bci2000_trials
from src.features import build_feature_sets
from src.optim_sched import schedules
from src.training import summary_row, train_model

EPOCHS = 4
CHANNELS = ['C3', 'C1', 'C2', 'C4', 'CP3', 'CP1', 'CP2', 'CP4']
# code cells: 0 data, 1 split, 2 augmentation, 3 features, 4 ERD plot, 5 model, 6 optimizers, 8 schedulers
CELL_AUG, CELL_FEAT, CELL_MODEL, CELL_OPT, CELL_SCHED = 2, 3, 5, 6, 8


@pytest.fixture(scope='module')
def sets():
    # the notebook's F1 has no zero-division guard, so these tests use a set where both classes are
    # predicted from the first epoch on
    X, y = synthetic_epochs(n=160, rest_amp=3.0, move_amp=0.3, seed=1)
    return {'train': (X[:96], y[:96]), 'val': (X[96:128], y[96:128]), 'test': (X[128:], y[128:])}


def _same(a, b):
    np.testing.assert_array_equal(np.asarray(a, float), np.asarray(b, float))


def _notebook(sets, n_copies=2):
    """Runs the notebook's augmentation and feature cells, and defines its model and training code."""
    (Xtr, ytr), (Xva, yva), (Xte, yte) = sets['train'], sets['val'], sets['test']
    ns = dict(X_train=Xtr, y_train=ytr, X_val=Xva, y_val=yva, X_test=Xte, y_test=yte,
              device=torch.device('cpu'), SEED=0, Fs=512, N_CHANNELS=8, eeg_channels=CHANNELS,
              np=np, math=math, torch=torch, nn=nn, F=F, optim=optim, plt=plt, butter=butter,
              sosfiltfilt=sosfiltfilt, accuracy_score=accuracy_score, precision_score=precision_score,
              recall_score=recall_score, roc_auc_score=roc_auc_score,
              BETA1=0.9, BETA2=0.999, EPSILON=1e-8)
    cells = notebook_cells()
    exec(cells[CELL_AUG].replace('N_AUG_COPIES = 4', f'N_AUG_COPIES = {n_copies}'), ns)
    exec(cells[CELL_FEAT], ns)
    notebook_definitions([CELL_MODEL, CELL_OPT, CELL_SCHED], ns,
                         keep_assign={'criterion', 'N_EPOCHS', 'BATCH_SIZE', 'LR', 'BETA', 'params',
                                      'DECAY_RATE', 'DROP', 'EPOCHS_DROP'})
    return ns


def _ours(sets, n_copies=2):
    cfg = load_config()
    X_aug, y_aug = build_augmented_train_set(*sets['train'], n_copies, seed=0)
    return build_feature_sets(X_aug, y_aug, sets, cfg['features'], 512), cfg


def test_augmentation_and_features_match_notebook(sets):
    ns = _notebook(sets)
    data, _ = _ours(sets)
    _same(ns['y_train_aug'], data['train_aug'][1])
    for key, name in [('train_aug', 'F_train_aug'), ('train', 'F_train'), ('val', 'F_val'), ('test', 'F_test')]:
        _same(ns[name], data[key][0])


def test_optimizers_and_schedules_match_notebook(sets):
    ns = _notebook(sets)
    data, cfg = _ours(sets)
    nb_sched = {'constant': dict(decay=None),
                'exponential': dict(decay=ns['update_lr'], decay_rate=ns['DECAY_RATE']),
                'step': dict(decay=ns['step_lr_decay'], drop=ns['DROP'], epochs_drop=ns['EPOCHS_DROP'])}
    our_sched = schedules(cfg['experiments']['schedulers'])
    for opt_name in ('gd', 'momentum', 'adam'):
        for s in ('constant', 'exponential', 'step'):
            _, nb_hist = ns['train_model'](opt_name, n_epochs=EPOCHS, **nb_sched[s])
            _, hist = train_model(opt_name, data, learning_rate0=0.01, n_epochs=EPOCHS, **our_sched[s])
            assert set(nb_hist) == set(hist)
            for k in hist:
                _same(nb_hist[k], hist[k])
            assert ns['summary_row'](nb_hist, optimizer=opt_name) == summary_row(hist, optimizer=opt_name)


def test_step_drop_reaches_training(sets):
    """With epochs_drop = 2 the learning rate actually changes inside a 4-epoch run."""
    ns = _notebook(sets)
    data, _ = _ours(sets)
    _, nb_hist = ns['train_model']('adam', n_epochs=EPOCHS, decay=ns['step_lr_decay'], drop=0.5, epochs_drop=2)
    _, hist = train_model('adam', data, n_epochs=EPOCHS, decay=schedules(
        {'exponential': {'decay_rate': 0.05}, 'step': {'drop': 0.5, 'epochs_drop': 2}})['step']['decay'],
        drop=0.5, epochs_drop=2)
    assert hist['lr'] == [0.01, 0.01, 0.005, 0.005]
    for k in hist:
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
    assert n == n_nb and n < 20
    _same(X_nb, X); _same(Xemg_nb, Xemg); _same(y_nb, y)
