"""Unit and property tests of the building blocks, including the expected outputs printed in the notebook."""
import numpy as np
import pytest

from src.experiments import accuracy, brightness_baseline, initialize, preprocess
from src.model import initialize_with_zeros, optimize, predict, propagate, sigmoid


def test_sigmoid_expected_output():
    assert sigmoid(np.array([0, 2])) == pytest.approx([0.5, 0.88079708])
    z = np.linspace(-30, 30, 61)
    assert np.all(np.diff(sigmoid(z)) >= 0) and sigmoid(z) + sigmoid(-z) == pytest.approx(np.ones(61))


def test_initialize_with_zeros_expected_output():
    w, b = initialize_with_zeros(2)
    assert w.shape == (2, 1) and not w.any() and b == 0


def _notebook_example():
    return np.array([[1.], [2.]]), 2., np.array([[1., 2., -1.], [3., 4., -3.2]]), np.array([[1, 0, 1]])


def test_propagate_expected_output():
    grads, cost = propagate(*_notebook_example())
    assert grads['dw'].ravel() == pytest.approx([0.99845601, 2.39507239])
    assert grads['db'] == pytest.approx(0.00145557813678)
    assert cost == pytest.approx(5.801545319394553)


def test_propagate_gradient_is_the_numerical_derivative():
    w, b, X, Y = _notebook_example()
    grads, _ = propagate(w, b, X, Y)
    eps = 1e-6
    for k in range(2):
        e = np.zeros_like(w); e[k] = eps
        num = (propagate(w + e, b, X, Y)[1] - propagate(w - e, b, X, Y)[1]) / (2 * eps)
        assert grads['dw'][k, 0] == pytest.approx(num, rel=1e-5)
    num_b = (propagate(w, b + eps, X, Y)[1] - propagate(w, b - eps, X, Y)[1]) / (2 * eps)
    assert grads['db'] == pytest.approx(num_b, abs=1e-6)              # db is tiny, so an absolute tolerance


def test_optimize_expected_output():
    w, b, X, Y = _notebook_example()
    params, grads, costs = optimize(w, b, X, Y, num_iterations=100, learning_rate=0.009)
    assert params['w'].ravel() == pytest.approx([0.19033591, 0.12259159])
    assert params['b'] == pytest.approx(1.92535983008)
    assert grads['dw'].ravel() == pytest.approx([0.67752042, 1.41625495])
    assert grads['db'] == pytest.approx(0.219194504541)
    assert len(costs) == 1                                          # recorded every 100 iterations


def test_predict_expected_output():
    w = np.array([[0.1124579], [0.23106775]])
    X = np.array([[1., -1.1, -3.2], [1.2, 2., 0.1]])
    assert predict(w, -0.3, X).tolist() == [[1., 1., 0.]]


def test_accuracy():
    assert accuracy(np.array([[1, 0, 1, 1]]), np.array([[1, 0, 0, 1]])) == 75.0


def test_preprocess_uses_training_statistics_only():
    rng = np.random.default_rng(0)
    Xtr, Xte = rng.integers(0, 256, (6, 50)).astype(float), rng.integers(0, 256, (6, 20)).astype(float)
    tr, te = preprocess(Xtr, Xte, 'standardize')
    np.testing.assert_allclose(tr.mean(axis=1), 0, atol=1e-12)
    np.testing.assert_allclose(tr.std(axis=1), 1, atol=1e-6)
    np.testing.assert_allclose(te, (Xte - Xtr.mean(axis=1, keepdims=True)) / (Xtr.std(axis=1, keepdims=True) + 1e-8))
    tr, _ = preprocess(Xtr, Xte, 'center')
    np.testing.assert_allclose(tr.mean(axis=1), 0, atol=1e-12)
    assert preprocess(Xtr, Xte, 'divide by 255')[0].max() <= 1
    with pytest.raises(ValueError):
        preprocess(Xtr, Xte, 'whiten')


@pytest.mark.parametrize('method,scale', [('small normal', 0.01), ('xavier', 1 / np.sqrt(4000)),
                                          ('large normal', 1.0)])
def test_initialize_scales(method, scale):
    w, b = initialize(4000, method)
    assert w.shape == (4000, 1) and b == 0.
    assert w.std() == pytest.approx(scale, rel=0.05)
    np.testing.assert_array_equal(w, initialize(4000, method)[0])   # same seed -> same weights


def test_initialize_uniform_and_zeros():
    w, _ = initialize(1000, 'uniform')
    assert w.min() >= -0.05 and w.max() <= 0.05
    assert not initialize(10, 'zeros')[0].any()


def test_brightness_baseline_separable():
    Xtr = np.array([[0.1, 0.2, 0.8, 0.9]]); Ytr = np.array([[0, 0, 1, 1]])
    Xte = np.array([[0.15, 0.85]]); Yte = np.array([[0, 1]])
    r = brightness_baseline(Xtr, Ytr, Xte, Yte)
    assert r['train_acc'] == 100 and r['test_acc'] == 100 and r['threshold'] == 0.2
