"""Part (a): closed form on the hand-written points. Part (b): gradient descent on make_regression,
compared with its starting line and with the closed-form solution on the same data."""
import numpy as np
import pandas as pd

from .data import add_bias
from .model import LinearRegression, gradient_descent, mse, r2


def run_closed_form(x, y):
    slr = LinearRegression()
    slr.fit(x, y)
    row = {'data': 'simple (8 points)', 'method': 'closed form (normal equation)',
           'intercept': float(slr.coefficients[0]), 'slope': float(slr.coefficients[1]),
           'mse': float(np.mean((y - slr.y_pred) ** 2)), 'r2': float(slr.r2score)}
    return slr, pd.DataFrame([row])


def run_gradient_descent(X, y, theta0, learning_rate, n_iterations):
    X_b = add_bias(X)
    theta0 = np.array(theta0, dtype=float).reshape(-1, 1)
    theta, history = gradient_descent(X_b, y, theta0, learning_rate, n_iterations)

    ols = LinearRegression()
    ols.fit(X, y)
    theta_ols = ols.coefficients.reshape(-1, 1)

    rows = []
    for method, th in [('initial line (no training)', theta0),
                       (f'gradient descent ({n_iterations} it., lr {learning_rate})', theta),
                       ('closed form (normal equation)', theta_ols)]:
        rows.append({'data': f'make_regression ({X.shape[0]} points)', 'method': method,
                     'intercept': float(th[0, 0]), 'slope': float(th[1, 0]),
                     'mse': mse(X_b, y, th), 'r2': r2(X_b, y, th)})
    return {'X_b': X_b, 'theta0': theta0, 'theta': theta, 'theta_ols': theta_ols,
            'history': history}, pd.DataFrame(rows)
