"""Shared fixtures: small synthetic data sets, a fake BCI2000 reader and access to the notebook's code.

No test needs the real recordings.
"""
import ast
import json
import os
import sys
import types
import zlib

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOTEBOOK = os.path.join(REPO, 'notebooks', 'Assignment5_Optimization_LR_Schedulers.ipynb')
sys.path.insert(0, REPO)

FS = 512
N_SAMPLES_TRIAL = 5120


def synthetic_epochs(n=48, n_times=1025, n_ch=8, seed=0, rest_amp=1.5, move_amp=0.6):
    """Rest / Movement epochs in the EEGNet layout (N, 1, time, channels), z-scored.
    Movement epochs have less 10 Hz power (a crude ERD), so the task is learnable but not trivial."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_times) / FS
    y = np.array([0] * (n // 2) + [1] * (n // 2))
    X = rng.normal(0, 1, (n, 1, n_times, n_ch))
    amp = np.where(y == 0, rest_amp, move_amp)[:, None, None, None]
    X += amp * np.sin(2 * np.pi * 10 * t)[None, None, :, None]
    X = (X - X.mean(axis=2, keepdims=True)) / X.std(axis=2, keepdims=True)
    idx = rng.permutation(n)
    return X[idx].astype('float32'), y[idx].astype('float32')


@pytest.fixture(scope='session')
def sets():
    X, y = synthetic_epochs(n=72)
    return {'train': (X[:48], y[:48]), 'val': (X[48:60], y[48:60]), 'test': (X[60:], y[60:])}


# ---------------------------------------------------------------------------------------------
# Fake BCI2000 reader: the same package layout as BCI2kReader, with deterministic synthetic runs
# ---------------------------------------------------------------------------------------------
class FakeReader:
    def __init__(self, path, trials=10, gap=700):
        self.path, self.trials, self.gap = path, trials, gap

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def readall(self):
        rng = np.random.default_rng(zlib.crc32(os.path.basename(self.path).encode()))
        n_total = self.gap + (self.trials + 1) * (N_SAMPLES_TRIAL + self.gap)
        signals = rng.normal(0, 10, (17, n_total))               # 16 channels + 1 extra, as in BCI2000
        trial_init = np.zeros(n_total, dtype=int)
        target = np.zeros(n_total, dtype=int)
        t = np.arange(N_SAMPLES_TRIAL) / FS
        for k in range(self.trials):
            on = self.gap + k * (N_SAMPLES_TRIAL + self.gap)
            trial_init[on:on + 50] = 1
            target[on:on + N_SAMPLES_TRIAL] = 1 + k % 4
            mu = np.where(t < 5, 8.0, 3.0) * np.sin(2 * np.pi * 11 * t)   # ERD after 5 s
            signals[:8, on:on + N_SAMPLES_TRIAL] += mu * rng.uniform(0.5, 1.5)
            signals[8:16, on:on + N_SAMPLES_TRIAL] += np.where(t >= 5, 30.0, 1.0) * rng.normal(0, 1, N_SAMPLES_TRIAL)
        signals[3, self.gap:self.gap + N_SAMPLES_TRIAL] *= 40               # one artifactual trial per run
        return signals, {'TrialInitStamp': trial_init[None, :], 'CurrentTarget': target[None, :]}


@pytest.fixture(scope='session')
def fake_bci2000():
    pkg = types.ModuleType('BCI2kReader')
    sub = types.ModuleType('BCI2kReader.BCI2kReader')
    sub.BCI2kReader = FakeReader
    pkg.BCI2kReader = sub
    saved = {k: sys.modules.get(k) for k in ('BCI2kReader', 'BCI2kReader.BCI2kReader')}
    sys.modules['BCI2kReader'], sys.modules['BCI2kReader.BCI2kReader'] = pkg, sub
    yield
    for k, v in saved.items():
        if v is None:
            sys.modules.pop(k, None)
        else:
            sys.modules[k] = v


# ---------------------------------------------------------------------------------------------
# The notebook's own code, to check that src/ reproduces it
# ---------------------------------------------------------------------------------------------
def notebook_cells():
    with open(NOTEBOOK, encoding='utf-8') as f:
        nb = json.load(f)
    return [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']


def notebook_definitions(cell_indices, namespace, keep_assign=()):
    """Executes only the imports, classes, functions and the listed assignments of some code cells."""
    cells = notebook_cells()
    for i in cell_indices:
        tree = ast.parse(cells[i])
        body = [n for n in tree.body
                if isinstance(n, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef))
                or (isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
                    and n.targets[0].id in keep_assign)]
        exec(compile(ast.Module(body=body, type_ignores=[]), f'notebook_cell_{i}', 'exec'), namespace)
    return namespace
