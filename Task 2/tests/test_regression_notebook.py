"""Regression tests: src/ must give exactly the same numbers as the notebook's own code.

The notebook's functions are read straight from notebooks/Assignment2_Logistic_Regression_NN_Mindset.ipynb
and run on the same small synthetic data."""
import os

import matplotlib.pyplot as plt
import numpy as np
import pytest

from conftest import NUM_PX, notebook_cell, notebook_definitions
from src import data as D
from src import experiments as E
from src import model as M


def _same(a, b):
    np.testing.assert_array_equal(np.asarray(a, float), np.asarray(b, float))


@pytest.fixture(scope='module')
def nb():
    return notebook_definitions()


@pytest.fixture(scope='module')
def problem():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(20, 60))
    Y = (X[:3].sum(axis=0, keepdims=True) > 0).astype(float)
    return X[:, :45], Y[:, :45], X[:, 45:], Y[:, 45:]


def test_graded_functions_match_notebook(nb, problem):
    X, Y, Xt, Yt = problem
    z = np.linspace(-5, 5, 11)
    _same(nb['sigmoid'](z), M.sigmoid(z))
    for name in ('initialize_with_zeros',):
        a, b = nb[name](7), getattr(M, name)(7)
        _same(a[0], b[0]); assert a[1] == b[1]
    w = np.linspace(-0.1, 0.1, 20).reshape(-1, 1)
    g_nb, c_nb = nb['propagate'](w, 0.3, X, Y)
    g, c = M.propagate(w, 0.3, X, Y)
    _same(g_nb['dw'], g['dw']); assert g_nb['db'] == g['db'] and c_nb == c
    p_nb, gr_nb, costs_nb = nb['optimize'](w, 0.3, X, Y, 250, 0.05)
    p, gr, costs = M.optimize(w, 0.3, X, Y, 250, 0.05)
    _same(p_nb['w'], p['w']); assert p_nb['b'] == p['b']; _same(costs_nb, costs)
    _same(nb['predict'](p['w'], p['b'], Xt), M.predict(p['w'], p['b'], Xt))


def test_model_matches_notebook(nb, problem, capsys):
    d_nb = nb['model'](*problem, num_iterations=300, learning_rate=0.05)
    out_nb = capsys.readouterr().out
    d = M.model(*problem, num_iterations=300, learning_rate=0.05)
    assert capsys.readouterr().out == out_nb                       # same printed accuracies
    for k in ('Y_prediction_test', 'Y_prediction_train', 'w', 'costs'):
        _same(d_nb[k], d[k])
    assert d_nb['b'] == d['b']


@pytest.mark.parametrize('init', ['zeros', 'small normal', 'uniform', 'xavier', 'large normal'])
def test_fit_and_initialization_match_notebook(nb, problem, init):
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        r_nb = nb['fit'](*problem, num_iterations=200, learning_rate=0.05, init=init)
        r = E.fit(*problem, num_iterations=200, learning_rate=0.05, init=init)
    assert r_nb[:2] == r[:2]
    _same(r_nb[2], r[2])


@pytest.mark.parametrize('method', ['divide by 255', 'center', 'standardize'])
def test_preprocessing_matches_notebook(nb, method):
    rng = np.random.default_rng(3)
    Xtr, Xte = rng.integers(0, 256, (30, 40)).astype(float), rng.integers(0, 256, (30, 10)).astype(float)
    for a, b in zip(nb['preprocess'](Xtr, Xte, method), E.preprocess(Xtr, Xte, method)):
        _same(a, b)


def test_data_pipeline_matches_notebook(fake_data, monkeypatch, capsys):
    """load_dataset() and the fingerprint cell of the notebook, run on the fake files."""
    monkeypatch.chdir(fake_data)                                    # the notebook uses relative paths
    ns = notebook_definitions()
    ns.update(plt=plt)
    exec('train_set_x_orig, train_set_y, test_set_x_orig, test_set_y, classes = load_dataset()\n'
         'num_px = train_set_x_orig.shape[1]', ns)
    exec(notebook_cell("FP_DIR = 'datasets/SOCOFing/Real'"), ns)

    ds = os.path.join(str(fake_data), 'datasets')
    tr_x, tr_y, te_x, te_y, classes = D.load_dataset(os.path.join(ds, 'train_catvnoncat.h5'),
                                                     os.path.join(ds, 'test_catvnoncat.h5'))
    _same(ns['train_set_x_orig'], tr_x); _same(ns['train_set_y'], tr_y)
    _same(ns['test_set_x_orig'], te_x); _same(ns['test_set_y'], te_y)
    assert list(ns['classes']) == list(classes)

    fp = D.load_fingerprint_dataset(os.path.join(ds, 'SOCOFing', 'Real'), np.concatenate([tr_x, te_x]), NUM_PX)
    assert ns['chosen'] == fp['chosen_files']
    _same(ns['fp_orig'], fp['fp_orig']); _same(ns['neg_orig'], fp['neg_orig'])
    _same(ns['fp_X_train_flat'], fp['X_train_flat']); _same(ns['fp_Y_train'], fp['Y_train'])
    _same(ns['fp_X_test_flat'], fp['X_test_flat']); _same(ns['fp_Y_test'], fp['Y_test'])
    assert fp['X_train_flat'].shape == (NUM_PX * NUM_PX * 3, 32) and fp['X_test_flat'].shape[1] == 8


def test_brightness_baseline_matches_notebook():
    rng = np.random.default_rng(4)
    Xtr, Xte = rng.random((12, 40)), rng.random((12, 10))
    Ytr = (Xtr.mean(axis=0) > 0.5).astype(float).reshape(1, -1)
    Yte = (Xte.mean(axis=0) > 0.5).astype(float).reshape(1, -1)
    ns = notebook_definitions()
    ns.update(fp_X_train=Xtr, fp_X_test=Xte, fp_Y_train=Ytr, fp_Y_test=Yte)
    exec(notebook_cell('bright_tr = fp_X_train.mean(axis=0)'), ns)
    r = E.brightness_baseline(Xtr, Ytr, Xte, Yte)
    assert r['threshold'] == ns['best_t'] and r['train_acc'] == max(ns['train_accs'])
