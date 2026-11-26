"""Shared fixtures: a tiny fake copy of the data sets and access to the notebook's code.

No test needs the real data."""
import ast
import json
import os
import sys

import h5py
import matplotlib
matplotlib.use('Agg')
import numpy as np
import pytest
from PIL import Image


REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOTEBOOK = os.path.join(REPO, 'notebooks', 'Assignment2_Logistic_Regression_NN_Mindset.ipynb')
sys.path.insert(0, REPO)

NUM_PX = 8


def synthetic_cats(m, seed):
    """Bright "cats" (y = 1) and dark "non-cats" (y = 0), uint8 (m, 8, 8, 3), labels (m,)."""
    rng = np.random.default_rng(seed)
    y = np.arange(m) % 2
    X = rng.integers(0, 120, (m, NUM_PX, NUM_PX, 3)) + 120 * y[:, None, None, None]
    return X.astype(np.uint8), y.astype(np.int64)


@pytest.fixture(scope='session')
def fake_data(tmp_path_factory):
    """Writes datasets/train_catvnoncat.h5, test_catvnoncat.h5 and SOCOFing/Real/ in a temporary folder."""
    root = tmp_path_factory.mktemp('fake')
    ds = root / 'datasets'
    (ds / 'SOCOFing' / 'Real').mkdir(parents=True)
    Xtr, ytr = synthetic_cats(12, 0)
    Xte, yte = synthetic_cats(8, 1)
    with h5py.File(ds / 'train_catvnoncat.h5', 'w') as f:
        f['train_set_x'] = Xtr; f['train_set_y'] = ytr
    with h5py.File(ds / 'test_catvnoncat.h5', 'w') as f:
        f['test_set_x'] = Xte; f['test_set_y'] = yte; f['list_classes'] = np.array([b'non-cat', b'cat'])
    rng = np.random.default_rng(2)
    for subject in range(1, 31):                                    # 30 people x 3 fingers, 96 x 103 px
        for finger in ('Left_index', 'Left_thumb', 'Right_ring'):
            ridges = (np.sin(np.arange(103)[:, None] / 2.0 + subject) > 0) * 150 + 80
            img = (ridges + rng.integers(0, 20, (103, 96))).astype(np.uint8)
            Image.fromarray(img, 'L').save(ds / 'SOCOFing' / 'Real' / f'{subject}__M_{finger}_finger.BMP')
    return root


# ---------------------------------------------------------------------------------------------
# The notebook's own code, to check that src/ reproduces it
# ---------------------------------------------------------------------------------------------
def notebook_cells():
    """Source of every code cell, with IPython magics (%matplotlib inline) removed."""
    with open(NOTEBOOK, encoding='utf-8') as f:
        nb = json.load(f)
    return ['\n'.join(l for l in ''.join(c['source']).splitlines() if not l.lstrip().startswith('%'))
            for c in nb['cells'] if c['cell_type'] == 'code']


def notebook_cell(containing):
    """The code cell whose source contains the given text."""
    matches = [c for c in notebook_cells() if containing in c]
    assert len(matches) == 1, containing
    return matches[0]


def notebook_definitions(namespace=None):
    """Executes only the imports, functions and classes of every code cell."""
    namespace = {} if namespace is None else namespace
    for i, src in enumerate(notebook_cells()):
        tree = ast.parse(src)
        body = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef))]
        exec(compile(ast.Module(body=body, type_ignores=[]), f'notebook_cell_{i}', 'exec'), namespace)
    return namespace


def pytest_configure(config):
    # the notebook's plt.show() calls run on the non-interactive Agg backend
    config.addinivalue_line('filterwarnings', 'ignore:FigureCanvasAgg is non-interactive')
