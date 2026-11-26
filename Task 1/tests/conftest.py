"""Shared helpers: access to the notebook's own code, to check that src/ reproduces it."""
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOTEBOOK = os.path.join(REPO, 'notebooks', 'Assignment1_Linear_Regression_DL_Mindset.ipynb')
sys.path.insert(0, REPO)


def notebook_cells():
    """Source of every code cell of the notebook, in order."""
    with open(NOTEBOOK, encoding='utf-8') as f:
        nb = json.load(f)
    return [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']


def run_notebook_cells(indices, namespace):
    """Executes whole code cells (plots go to the non-interactive Agg backend)."""
    cells = notebook_cells()
    for i in indices:
        exec(compile(cells[i], f'notebook_cell_{i}', 'exec'), namespace)
    return namespace


def pytest_configure(config):
    # the notebook's plt.show() calls run on the non-interactive Agg backend
    config.addinivalue_line('filterwarnings', 'ignore:FigureCanvasAgg is non-interactive')
