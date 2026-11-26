"""Unit and property tests of the building blocks."""
import numpy as np
import pytest
import torch
import torch.nn as nn
from scipy.linalg import expm

from src.features import build_feature_sets, feature_names, logcov_features
from src.model import ShallowFCN, evaluate, n_trainable
from src.optim_sched import make_optimizer, step_lr_decay, update_lr

CFG_FEAT = {'bands': {'theta': [4, 8], 'mu': [8, 12], 'beta_low': [13, 20], 'beta_high': [20, 30]},
            'butter_order': 4, 'ridge': 1e-3, 'std_eps': 1e-6}


def test_update_lr_values_printed_by_the_notebook():
    expected = {0: 0.5, 1: 0.25, 2: 0.16667, 19: 0.025, 20: 0.02381, 40: 0.0122, 99: 0.005}
    for ep, lr in expected.items():
        assert round(update_lr(0.5, ep, 1), 5) == pytest.approx(lr)


def test_step_decay():
    expected = {0: 0.5, 1: 0.5, 19: 0.5, 20: 0.25, 39: 0.25, 40: 0.125, 99: 0.03125}
    for ep, lr in expected.items():
        assert step_lr_decay(0.5, ep) == pytest.approx(lr)
    lrs = [step_lr_decay(0.01, e, 0.5, 20) for e in range(100)]
    assert len(set(lrs)) == 5 and all(a >= b for a, b in zip(lrs, lrs[1:]))   # 5 constant levels, never up


def _one_param_steps(name, grads, lr=0.1):
    w = nn.Parameter(torch.tensor([1.0]))
    model = nn.Module(); model.w = w
    opt = make_optimizer(name, model, lr)
    out = []
    for g in grads:
        opt.zero_grad()
        w.grad = torch.tensor([g])
        opt.step()
        out.append(w.item())
    return out


def test_gradient_descent_rule():
    assert _one_param_steps('gd', [2.0, -1.0]) == pytest.approx([1 - 0.2, 1 - 0.2 + 0.1])


def test_momentum_follows_the_notebook_formula():
    # v = beta v + (1 - beta) dW, W -= lr v ; PyTorch starts v at the first gradient
    g, beta, lr = [2.0, -1.0, 0.5], 0.9, 0.1
    v, w, expected = g[0], 1.0 - lr * g[0], []
    expected.append(w)
    for gi in g[1:]:
        v = beta * v + (1 - beta) * gi
        w -= lr * v
        expected.append(w)
    assert _one_param_steps('momentum', g, lr) == pytest.approx(expected, rel=1e-6)


def test_adam_follows_the_notebook_formula():
    g, lr, b1, b2, eps = [2.0, -1.0, 0.5], 0.1, 0.9, 0.999, 1e-8
    v = s = 0.0; w = 1.0; expected = []
    for t, gi in enumerate(g, start=1):
        v = b1 * v + (1 - b1) * gi
        s = b2 * s + (1 - b2) * gi ** 2
        w -= lr * (v / (1 - b1 ** t)) / (np.sqrt(s / (1 - b2 ** t)) + eps)
        expected.append(w)
    assert _one_param_steps('adam', g, lr) == pytest.approx(expected, rel=1e-6)


def test_shallow_network():
    torch.manual_seed(0)
    net = ShallowFCN(144, 32)
    assert n_trainable(net) == 4673                    # value printed by the notebook
    out = net(torch.randn(7, 144))
    assert out.shape == (7, 1) and torch.all((out > 0) & (out < 1))


def test_evaluate_loss_and_mode():
    torch.manual_seed(0)
    net = ShallowFCN(10, 4)
    X = torch.randn(20, 10).numpy(); y = (np.arange(20) % 2).astype('float32')
    loss, acc = evaluate(net, X, y, ['loss', 'acc'])
    with torch.no_grad():
        ref = nn.BCELoss()(net(torch.from_numpy(X)), torch.from_numpy(y).reshape(-1, 1)).item()
    assert loss == pytest.approx(ref) and 0 <= acc <= 1 and net.training


def test_logcov_is_the_matrix_log_of_the_covariance(sets):
    X = sets['train'][0][:3]
    Fx = logcov_features(X)
    assert Fx.shape == (3, 4 * 36) and Fx.dtype == np.float32
    # rebuild log C of the first band and trial and check that exp(log C) = C
    from src.features import band_filter
    Xf = band_filter(X, 4, 8)
    C = Xf[0].T @ Xf[0] / Xf.shape[1] + 1e-3 * np.eye(8)
    L = np.zeros((8, 8)); iu = np.triu_indices(8)
    L[iu] = Fx[0, :36]; L = L + L.T - np.diag(np.diag(L))
    np.testing.assert_allclose(expm(L), C, rtol=1e-4, atol=1e-6)


def test_logcov_with_a_zeroed_channel_is_finite(sets):
    X = sets['train'][0][:2].copy()
    X[:, :, :, 3] = 0                                   # what the channel dropout of the augmentation does
    assert np.all(np.isfinite(logcov_features(X)))


def test_standardization_uses_the_augmented_training_set_only(sets):
    X, y = sets['train']
    data = build_feature_sets(X, y, sets, CFG_FEAT, 512)
    F_aug = data['train_aug'][0]
    np.testing.assert_allclose(F_aug.mean(axis=0), 0, atol=1e-4)
    np.testing.assert_allclose(F_aug.std(axis=0), 1, atol=1e-3)
    assert set(data) == {'train_aug', 'train', 'val', 'test'}
    assert not np.allclose(data['val'][0].mean(axis=0), 0, atol=1e-4)   # val is not used for the statistics


def test_feature_names():
    names = feature_names(['C3', 'C1', 'C2', 'C4', 'CP3', 'CP1', 'CP2', 'CP4'])
    assert len(names) == 144 and names[0] == 'theta_C3-C3' and names[-1] == 'beta_high_CP4-CP4'
