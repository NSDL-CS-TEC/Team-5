"""Part 7 of the notebook: preprocessing and initialization options, and the four experiments on
the fingerprint data set (learning rate, iterations, initialization, preprocessing), plus the
brightness-only sanity check."""
import numpy as np
import pandas as pd

from .model import optimize, predict


def preprocess(X_tr, X_te, method):
    """Statistics come from the training set only and are reused on the test set."""
    if method == 'divide by 255':
        return X_tr / 255., X_te / 255.
    mu = X_tr.mean(axis=1, keepdims=True)
    if method == 'center':
        return (X_tr - mu) / 255., (X_te - mu) / 255.
    if method == 'standardize':
        sd = X_tr.std(axis=1, keepdims=True) + 1e-8
        return (X_tr - mu) / sd, (X_te - mu) / sd
    raise ValueError(f'unknown preprocessing: {method}')


def initialize(dim, method, seed=0):
    r = np.random.RandomState(seed)
    if method == 'zeros':        return np.zeros((dim, 1)), 0.
    if method == 'small normal': return r.randn(dim, 1) * 0.01, 0.
    if method == 'uniform':      return r.uniform(-0.05, 0.05, (dim, 1)), 0.
    if method == 'xavier':       return r.randn(dim, 1) * np.sqrt(1. / dim), 0.
    if method == 'large normal': return r.randn(dim, 1), 0.
    raise ValueError(f'unknown initialization: {method}')


def accuracy(Y_pred, Y):
    return 100 - np.mean(np.abs(Y_pred - Y)) * 100


def fit(X_tr, Y_tr, X_te, Y_te, num_iterations=2000, learning_rate=0.005, init='zeros', seed=0):
    """A quiet model(): any initialization, returns train / test accuracy and the cost every 100 it."""
    w, b = initialize(X_tr.shape[0], init, seed)
    params, grads, costs = optimize(w, b, X_tr, Y_tr, num_iterations, learning_rate)
    train_acc = accuracy(predict(params['w'], params['b'], X_tr), Y_tr)
    test_acc = accuracy(predict(params['w'], params['b'], X_te), Y_te)
    return train_acc, test_acc, costs


def sweep_learning_rate(X_tr, Y_tr, X_te, Y_te, learning_rates, num_iterations):
    rows, curves = [], {}
    for lr in learning_rates:
        with np.errstate(divide='ignore', invalid='ignore'):   # a large lr saturates the sigmoid -> log(0)
            tr, te, costs = fit(X_tr, Y_tr, X_te, Y_te, num_iterations, lr)
        rows.append({'learning_rate': lr, 'train_acc': tr, 'test_acc': te, 'final_cost': float(costs[-1])})
        curves[str(lr)] = costs
    return pd.DataFrame(rows), curves


def sweep_iterations(X_tr, Y_tr, X_te, Y_te, iterations, learning_rate):
    rows = []
    for it in iterations:
        tr, te, _ = fit(X_tr, Y_tr, X_te, Y_te, it, learning_rate)
        rows.append({'iterations': it, 'train_acc': tr, 'test_acc': te})
    return pd.DataFrame(rows)


def sweep_initialization(X_tr, Y_tr, X_te, Y_te, inits, num_iterations, learning_rate, seed=0):
    rows = []
    for init in inits:
        with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
            tr, te, costs = fit(X_tr, Y_tr, X_te, Y_te, num_iterations, learning_rate, init, seed)
        rows.append({'init': init, 'train_acc': tr, 'test_acc': te,
                     'initial_cost': float(costs[0]), 'final_cost': float(costs[-1])})
    return pd.DataFrame(rows)


def sweep_preprocessing(X_tr_flat, Y_tr, X_te_flat, Y_te, methods, num_iterations, learning_rate):
    rows, curves = [], {}
    for method in methods:
        Xtr, Xte = preprocess(X_tr_flat, X_te_flat, method)
        tr, te, costs = fit(Xtr, Y_tr, Xte, Y_te, num_iterations, learning_rate)
        rows.append({'preprocessing': method, 'train_acc': tr, 'test_acc': te, 'final_cost': float(costs[-1])})
        curves[method] = costs
    return pd.DataFrame(rows), curves


def brightness_baseline(X_tr, Y_tr, X_te, Y_te):
    """Classifies by mean brightness alone, with the threshold that is best on the training set."""
    bright_tr = X_tr.mean(axis=0)
    bright_te = X_te.mean(axis=0)
    thresholds = np.unique(bright_tr)
    train_accs = [accuracy((bright_tr > t).astype(float).reshape(1, -1), Y_tr) for t in thresholds]
    best_t = thresholds[int(np.argmax(train_accs))]
    test_acc = accuracy((bright_te > best_t).astype(float).reshape(1, -1), Y_te)
    return {'threshold': float(best_t), 'train_acc': float(max(train_accs)), 'test_acc': float(test_acc)}
