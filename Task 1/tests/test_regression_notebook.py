"""Regression tests: src/ must give exactly the same numbers as the notebook's own code.

The notebook's cells are read straight from notebooks/Assignment1_Linear_Regression_DL_Mindset.ipynb."""
import matplotlib.pyplot as plt
import numpy as np

from conftest import run_notebook_cells
from src.config import load_config
from src.data import add_bias, simple_data, synthetic_data
from src.model import LinearRegression, gradient_descent

# code cells: 0 imports, 1 LinearRegression class, 2 part (a), 3 part (b) data, 4 gradient descent
CELL_IMPORTS, CELL_CLASS, CELL_A, CELL_B_DATA, CELL_B_GD = 0, 1, 2, 3, 4


def _same(a, b):
    np.testing.assert_array_equal(np.asarray(a, float), np.asarray(b, float))


def test_closed_form_matches_notebook():
    ns = run_notebook_cells([CELL_IMPORTS, CELL_CLASS, CELL_A], {})
    plt.close('all')
    x, y = simple_data(load_config()['data']['simple'])
    slr = LinearRegression()
    slr.fit(x, y)
    _same(ns['x_simple'], x); _same(ns['y_simple'], y)
    _same(ns['slr'].coefficients, slr.coefficients)
    _same(ns['slr'].y_pred, slr.y_pred)
    assert ns['slr'].r2score == slr.r2score
    _same(ns['slr'].predict(np.array([[0.5], [9.0]])), slr.predict(np.array([[0.5], [9.0]])))


def test_gradient_descent_matches_notebook():
    ns = run_notebook_cells([CELL_IMPORTS, CELL_B_DATA, CELL_B_GD], {})
    plt.close('all')
    cfg = load_config()
    X, y = synthetic_data(cfg['data']['synthetic'])
    _same(ns['X'], X); _same(ns['y'], y); _same(ns['X_b'], add_bias(X))
    gd = cfg['gradient_descent']
    theta, _ = gradient_descent(add_bias(X), y, gd['theta0'], gd['learning_rate'], gd['n_iterations'])
    _same(ns['theta'], theta)
    assert ns['learning_rate'] == gd['learning_rate'] and ns['n_iterations'] == gd['n_iterations']
