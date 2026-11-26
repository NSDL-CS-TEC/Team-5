"""The five experiments of the notebook. Each one returns a summary table (final epoch, one row per
configuration), the per-epoch histories in long format, and whatever its figure needs."""
from functools import partial

import numpy as np
import pandas as pd

from .augmentation import augmentation_kwargs, build_augmented_train_set
from .model import evaluate, evaluate_without_dropout
from .regularization import (all_weights, compute_cost_with_l1_regularization,
                             compute_cost_with_regularization, sum_squared_weights, weight_sparsity)
from .training import train_model


def _long_history(hist, key, value):
    df = pd.DataFrame(hist)
    df.insert(0, 'epoch', np.arange(1, len(df) + 1))
    df.insert(0, key, value)
    return df


def _row(hist):
    return {'train_acc': hist['train_acc'][-1], 'val_acc': hist['val_acc'][-1],
            'gap (train-val)': hist['train_acc'][-1] - hist['val_acc'][-1],
            'test_acc': hist['test_acc'][-1]}


def _common(cfg):
    t = cfg['training']
    return dict(seed=t['seed'], n_epochs=t['epochs'], batch_size=t['batch_size'], verbose=cfg['output']['verbose'])


def run_original(sets, cfg):
    """Section 3: original EEGNet (dropout 0.25, active during evaluation), acc / AUC / F1."""
    print('\n===== Original EEGNet (dropout 0.25) =====')
    _, hist = train_model(sets['train'][0], sets['train'][1], sets, dropout=cfg['training']['original_dropout'],
                          params=('acc', 'auc', 'fmeasure'), eval_fn=evaluate, **_common(cfg))
    summary = pd.DataFrame([{'model': 'Original EEGNet', **_row(hist),
                             'train_auc': hist['train_auc'][-1], 'val_auc': hist['val_auc'][-1],
                             'test_auc': hist['test_auc'][-1], 'test_f1': hist['test_fmeasure'][-1]}])
    return summary, _long_history(hist, 'model', 'Original EEGNet'), hist


def run_l2(sets, cfg):
    """Section 4: L2 (Ridge), dropout disabled, one model per lambda."""
    X_train, y_train = sets['train']
    m = len(X_train)
    rows, hists = [], {}
    for lambd in cfg['experiments']['l2_lambdas']:
        print(f"\n===== L2  lambda = {lambd} =====")
        penalty = partial(_l2, lambd=lambd, m=m)
        model, hist = train_model(X_train, y_train, sets, dropout=0.0, penalty=penalty, **_common(cfg))
        hists[lambd] = hist
        rows.append({'lambda': lambd, **_row(hist), 'sum W^2': sum_squared_weights(model)})
    return pd.DataFrame(rows), pd.concat([_long_history(h, 'lambda', k) for k, h in hists.items()]), hists


def run_l1(sets, cfg):
    """Section 5: L1 (Lasso), dropout disabled, one model per lambda; also weight sparsity."""
    X_train, y_train = sets['train']
    m = len(X_train)
    thr = cfg['experiments']['sparsity_threshold']
    rows, hists, weights = [], {}, {}
    for lambd in cfg['experiments']['l1_lambdas']:
        print(f"\n===== L1  lambda = {lambd} =====")
        penalty = partial(_l1, lambd=lambd, m=m)
        model, hist = train_model(X_train, y_train, sets, dropout=0.0, penalty=penalty, **_common(cfg))
        hists[lambd] = hist
        weights[lambd] = all_weights(model)
        rows.append({'lambda': lambd, **_row(hist), 'sum |W|': float(np.sum(np.abs(weights[lambd]))),
                     'sparsity (%)': weight_sparsity(model, thr)})
    long = pd.concat([_long_history(h, 'lambda', k) for k, h in hists.items()])
    return pd.DataFrame(rows), long, (hists, weights)


def run_dropout(sets, cfg):
    """Section 6: dropout rate = 1 - keep_prob, switched off when evaluating."""
    X_train, y_train = sets['train']
    rows, hists = [], {}
    for keep_prob in cfg['experiments']['keep_probs']:
        print(f"\n===== keep_prob = {keep_prob}  (drop rate = {1 - keep_prob:.2f}) =====")
        _, hist = train_model(X_train, y_train, sets, dropout=1 - keep_prob,
                              eval_fn=evaluate_without_dropout, **_common(cfg))
        hists[keep_prob] = hist
        rows.append({'keep_prob': keep_prob, 'drop rate': round(1 - keep_prob, 2), **_row(hist)})
    long = pd.concat([_long_history(h, 'keep_prob', k) for k, h in hists.items()])
    return pd.DataFrame(rows), long, hists


def run_augmentation(sets, cfg):
    """Section 7: training set enlarged with augmented copies; accuracy always on the original sets."""
    X_train, y_train = sets['train']
    cfg_aug = cfg['experiments']['augmentation']
    kw = augmentation_kwargs(cfg_aug)
    rows, hists = [], {}
    for n_copies in cfg_aug['copies']:
        X_tr, y_tr = build_augmented_train_set(X_train, y_train, n_copies, seed=cfg['training']['seed'], **kw)
        print(f"\n===== {n_copies} augmented copies per trial  (training set: {len(X_tr)} trials) =====")
        _, hist = train_model(X_tr, y_tr, sets, dropout=0.0, **_common(cfg))
        hists[n_copies] = hist
        rows.append({'copies': n_copies, 'n_train': len(X_tr), **_row(hist)})
    long = pd.concat([_long_history(h, 'copies', k) for k, h in hists.items()])
    return pd.DataFrame(rows), long, hists


def _l2(criterion, outputs, labels, model, lambd, m):
    return compute_cost_with_regularization(criterion, outputs, labels, model, lambd, m)


def _l1(criterion, outputs, labels, model, lambd, m):
    return compute_cost_with_l1_regularization(criterion, outputs, labels, model, lambd, m)


EXPERIMENTS = {'original': run_original, 'l2': run_l2, 'l1': run_l1,
               'dropout': run_dropout, 'augmentation': run_augmentation}
