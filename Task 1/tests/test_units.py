"""Unit and property tests of the building blocks."""
import numpy as np
import pytest

from src.data import add_bias
from src.model import LinearRegression, gradient_descent, mse, r2


def test_closed_form_values_printed_by_the_notebook():
    x = np.arange(1, 9).reshape(-1, 1)
    y = np.array([2, 4, 5, 4, 5, 7, 8, 9])
    slr = LinearRegression()
    slr.fit(x, y)
    assert slr.coefficients == pytest.approx([1.42857143, 0.9047619])
    assert round(slr.r2score, 2) == 0.90
    assert slr.intercept == slr.coefficients[0]


def test_closed_form_recovers_an_exact_line():
    x = np.linspace(-3, 3, 20).reshape(-1, 1)
    slr = LinearRegression()
    slr.fit(x, 4.0 - 2.5 * x.ravel())
    assert slr.coefficients == pytest.approx([4.0, -2.5])
    assert slr.r2score == pytest.approx(1.0)
    assert slr.predict(np.array([[10.0]])) == pytest.approx([-21.0])


def test_closed_form_agrees_with_lstsq():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 3)); y = rng.normal(size=50)
    slr = LinearRegression()
    slr.fit(X, y)
    ref, *_ = np.linalg.lstsq(add_bias(X), y, rcond=None)
    assert slr.coefficients == pytest.approx(ref)


def test_one_gradient_descent_step_by_hand():
    X_b = add_bias(np.array([[1.0], [2.0]]))
    y = np.array([[1.0], [3.0]])
    theta, hist = gradient_descent(X_b, y, [0.0, 0.0], 0.1, 1)
    # gradient = 2/m X_b^T (X_b theta - y) = [-(1+3), -(1+6)] = [-4, -7]
    assert theta.ravel() == pytest.approx([0.4, 0.7])
    assert hist == [pytest.approx(mse(X_b, y, theta))]


def test_gradient_descent_does_not_change_theta0():
    theta0 = np.array([[2.0], [3.0]])
    gradient_descent(add_bias(np.ones((3, 1))), np.zeros((3, 1)), theta0, 0.1, 5)
    assert theta0.ravel().tolist() == [2.0, 3.0]


def test_gradient_descent_converges_to_the_normal_equation():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(80, 1)); y = (3 + 2 * X + rng.normal(0, 0.5, (80, 1)))
    theta, hist = gradient_descent(add_bias(X), y, [0.0, 0.0], 0.05, 2000)
    ols = LinearRegression(); ols.fit(X, y)
    assert theta.ravel() == pytest.approx(ols.coefficients.ravel(), rel=1e-8)
    assert all(a >= b - 1e-12 for a, b in zip(hist, hist[1:]))      # MSE never goes up at this step size
    assert r2(add_bias(X), y, theta) == pytest.approx(ols.r2score)


def test_too_large_learning_rate_diverges():
    X = np.linspace(-5, 5, 30).reshape(-1, 1); y = 2 * X
    _, hist = gradient_descent(add_bias(X), y, [0.0, 0.0], 0.5, 20)
    assert hist[-1] > hist[0]
