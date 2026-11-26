"""Training loop shared by every experiment (Sections 3 to 7 of the notebook).

It is the notebook's loop written once: binary cross-entropy, Adam with its default learning rate,
mini-batches of 32 taken in order, and the same seed before building every model, so all models start
from the same initial weights. As in the original code, `range(len(X) // batch_size - 1)` leaves the
last one or two mini-batches of each epoch out of training.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from .model import EEGNet, evaluate


def train_model(X_tr, y_tr, eval_sets, dropout, seed=0, n_epochs=100, batch_size=32, penalty=None,
                eval_fn=evaluate, params=('acc',), verbose=False, device=None):
    """Trains one EEGNet and evaluates it on every set after each epoch.

    eval_sets: {'train': (X, y), 'val': (X, y), 'test': (X, y)}, evaluated in that order.
    penalty:   None, or f(criterion, outputs, labels, model) -> (cost, cross_entropy).
    eval_fn:   `evaluate` (dropout active, as in the original) or `evaluate_without_dropout`.

    Returns the trained model and a history dict with 'cost', 'cross_entropy' and one list per
    set and metric, e.g. 'val_acc'.
    """
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    n_times, n_channels = X_tr.shape[2], X_tr.shape[3]

    # Same seed for every configuration -> same initial weights, so only the regularization changes
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = EEGNet(n_channels=n_channels, n_times=n_times, dropout=dropout).to(device)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters())

    hist = {'cost': [], 'cross_entropy': []}
    for name in eval_sets:
        for p in params:
            hist[f'{name}_{p}'] = []

    for epoch in range(n_epochs):
        running_cost, running_ce = 0.0, 0.0
        for i in range(len(X_tr) // batch_size - 1):
            s = i * batch_size
            e = i * batch_size + batch_size

            inputs = torch.from_numpy(X_tr[s:e]).to(device)
            labels = torch.FloatTensor(np.array([y_tr[s:e]]).T * 1.0).to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            if penalty is None:
                cost = ce = criterion(outputs, labels)
            else:
                cost, ce = penalty(criterion, outputs, labels, model)
            # autograd adds the gradient of the penalty to each dW
            cost.backward()
            optimizer.step()

            running_cost += cost.item()
            running_ce += ce.item()

        hist['cost'].append(running_cost)
        hist['cross_entropy'].append(running_ce)
        for name, (X, y) in eval_sets.items():
            for p, value in zip(params, eval_fn(model, X, y, list(params))):
                hist[f'{name}_{p}'].append(value)

        if verbose and (epoch % 10 == 0 or epoch == n_epochs - 1):
            acc = [hist[f'{n}_acc'][-1] for n in ('train', 'val', 'test') if f'{n}_acc' in hist]
            print(f"  Epoch {epoch:3d} | loss {running_cost:.3f} | "
                  + " | ".join(f"{n} {a:.3f}" for n, a in zip(('train', 'val', 'test'), acc)))

    return model, hist
