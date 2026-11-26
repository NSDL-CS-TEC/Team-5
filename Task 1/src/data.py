"""The two data sets of the notebook: eight hand-written points and a make_regression sample."""
import numpy as np
from sklearn.datasets import make_regression


def simple_data(cfg_simple):
    """Part (a): x as a column (n, 1), y as a vector (n,)."""
    x = np.array(cfg_simple['x']).reshape(-1, 1)
    y = np.array(cfg_simple['y'])
    return x, y


def synthetic_data(cfg_synth):
    """Part (b): X (n, 1) and y as a column (n, 1), as in the notebook."""
    X, y = make_regression(n_samples=cfg_synth['n_samples'], n_features=cfg_synth['n_features'],
                           noise=cfg_synth['noise'], random_state=cfg_synth['random_state'])
    return X, y.reshape(-1, 1)


def add_bias(X):
    """Prepends a column of ones, so theta[0] is the intercept."""
    return np.c_[np.ones((X.shape[0], 1)), X]
