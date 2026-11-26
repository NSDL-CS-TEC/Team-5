"""Unit and property tests of the building blocks."""
import numpy as np
import pytest
import torch
import torch.nn as nn

from src.augmentation import augment_trial, build_augmented_train_set
from src.data import split_data, to_eegnet
from src.model import EEGNet, evaluate, evaluate_without_dropout, n_trainable
from src.regularization import (compute_cost_with_l1_regularization, compute_cost_with_regularization,
                                get_weight_matrices, weight_sparsity)


def test_eegnet_shapes_and_size():
    torch.manual_seed(0)
    net = EEGNet(n_channels=8, n_times=1025)
    assert net.fc_in == 512                      # value printed by the notebook
    assert n_trainable(net) == 1433              # value printed by the notebook
    out = net(torch.randn(5, 1, 1025, 8))
    assert out.shape == (5, 1) and torch.all((out > 0) & (out < 1))


def test_l2_cost_and_gradient():
    torch.manual_seed(0)
    net = EEGNet(n_channels=8, n_times=1025, dropout=0.0)
    crit = nn.BCELoss()
    x, y = torch.randn(4, 1, 1025, 8), torch.tensor([[0.], [1.], [1.], [0.]])
    lambd, m = 3.0, 100
    cost, ce = compute_cost_with_regularization(crit, net(x), y, net, lambd, m)
    ws = get_weight_matrices(net)
    expected = ce + lambd / (2 * m) * sum((W ** 2).sum() for W in ws)
    assert torch.isclose(cost, expected)
    # gradient of the penalty alone = (lambda / m) * W, the "weight decay" term of the notebook
    net.zero_grad()
    (cost - ce).backward()
    for W in ws:
        assert torch.allclose(W.grad, lambd / m * W.detach(), atol=1e-7)
    assert net.conv1.bias.grad is None or torch.all(net.conv1.bias.grad == 0)   # biases are not penalized


def test_l1_gradient_is_sign():
    torch.manual_seed(0)
    net = EEGNet(n_channels=8, n_times=1025, dropout=0.0)
    crit = nn.BCELoss()
    x, y = torch.randn(4, 1, 1025, 8), torch.tensor([[0.], [1.], [1.], [0.]])
    lambd, m = 2.0, 50
    cost, ce = compute_cost_with_l1_regularization(crit, net(x), y, net, lambd, m)
    net.zero_grad()
    (cost - ce).backward()
    for W in get_weight_matrices(net):
        assert torch.allclose(W.grad, lambd / m * torch.sign(W.detach()))


def test_lambda_zero_is_plain_cross_entropy():
    torch.manual_seed(0)
    net = EEGNet(n_channels=8, n_times=1025, dropout=0.0)
    out, y = net(torch.randn(3, 1, 1025, 8)), torch.tensor([[0.], [1.], [1.]])
    for f in (compute_cost_with_regularization, compute_cost_with_l1_regularization):
        cost, ce = f(nn.BCELoss(), out, y, net, 0, 10)
        assert torch.equal(cost, ce)


def test_sparsity():
    net = EEGNet(n_channels=8, n_times=1025)
    with torch.no_grad():
        for W in get_weight_matrices(net):
            W.zero_()
    assert weight_sparsity(net) == 100.0


def test_evaluation_with_and_without_dropout(sets):
    X, y = sets['val']
    torch.manual_seed(0)
    net = EEGNet(n_channels=8, n_times=1025, dropout=0.5)
    a = evaluate_without_dropout(net, X, y, ['acc'])
    b = evaluate_without_dropout(net, X, y, ['acc'])
    assert a == b and net.dropout == 0.5                     # deterministic and rate restored
    with torch.no_grad():
        p1, p2 = net(torch.from_numpy(X)), net(torch.from_numpy(X))
    assert not torch.equal(p1, p2)                           # original behaviour: dropout active at evaluation
    assert len(evaluate(net, X, y, ['acc', 'auc', 'fmeasure'])) == 3


def test_augment_trial_properties(sets):
    x = sets['train'][0][0]
    rng = np.random.default_rng(0)
    x_new = augment_trial(x, rng)
    assert x_new.shape == x.shape and x_new.dtype == np.float32
    assert not np.array_equal(x_new, x)
    # without noise, scaling or channel dropout, a shift only moves samples and pads with zeros
    for seed in range(5):
        z = augment_trial(x, np.random.default_rng(seed), noise_std=0.0, scale_range=(1.0, 1.0),
                          max_shift=20, p_channel_drop=0.0)
        s = next(k for k in range(-20, 21) if np.allclose(z, np.roll(x, k, axis=1) * _mask(x, k)))
        assert abs(s) <= 20


def _mask(x, k):
    m = np.ones_like(x)
    if k > 0:
        m[:, :k, :] = 0
    elif k < 0:
        m[:, k:, :] = 0
    return m


def test_augmented_train_set(sets):
    X, y = sets['train']
    X0, y0 = build_augmented_train_set(X, y, 0)
    assert X0 is X and y0 is y                                # baseline = same data
    X2, y2 = build_augmented_train_set(X, y, 2, seed=0)
    assert len(X2) == 3 * len(X) and y2.sum() == 3 * y.sum()   # labels preserved
    X2b, _ = build_augmented_train_set(X, y, 2, seed=0)
    assert np.array_equal(X2, X2b)                            # reproducible


def test_split_is_stratified_and_disjoint():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(562, 1, 8, 64)).astype('float32')   # 281 clean trials, as for subject 005
    X[:, 0, 0, 0] = np.arange(562)                            # tag every epoch
    y = np.array([0] * 281 + [1] * 281)
    s = split_data(X, y, {'test_size': 0.15, 'val_size': 0.15}, seed=0)
    sizes = {k: len(v[0]) for k, v in s.items()}
    assert sizes == {'train': 392, 'val': 85, 'test': 85}     # sizes printed by the notebook
    tags = [set(v[0][:, 0, 0, 0].astype(int)) for v in s.values()]
    assert not (tags[0] & tags[1]) and not (tags[0] & tags[2]) and not (tags[1] & tags[2])
    for _, yy in s.values():
        assert yy.mean() == pytest.approx(0.5, abs=0.01)
    assert s['train'][0].shape[1:] == (1, 64, 8)
    assert np.array_equal(to_eegnet(X[:2])[:, 0, :, 3], X[:2, 0, 3, :])
