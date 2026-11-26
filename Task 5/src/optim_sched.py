"""Optimizers (part a) and learning rate schedules (part b).

The optimizers are PyTorch's, configured to follow the update rules of the course Optimization
Methods notebook:
- gradient descent: W = W - lr * dW                         -> optim.SGD(lr)
- momentum:         v = beta v + (1 - beta) dW; W -= lr v    -> optim.SGD(lr, momentum=beta, dampening=beta)
  (PyTorch starts v at the first gradient instead of zero)
- Adam with bias correction, betas (0.9, 0.999), eps 1e-8    -> optim.Adam
"""
import math

import torch.optim as optim

OPT_NAMES = {'gd': 'Gradient Descent', 'momentum': 'Momentum', 'adam': 'Adam'}


def make_optimizer(name, model, lr, beta=0.9, betas=(0.9, 0.999), eps=1e-8):
    if name == 'gd':
        return optim.SGD(model.parameters(), lr=lr)
    if name == 'momentum':
        # dampening = beta -> v = beta*v + (1-beta)*dW, as in update_parameters_with_momentum()
        return optim.SGD(model.parameters(), lr=lr, momentum=beta, dampening=beta)
    if name == 'adam':
        return optim.Adam(model.parameters(), lr=lr, betas=tuple(betas), eps=eps)
    raise ValueError(name)


# GRADED FUNCTION of the course notebook (Section 7.1), used as given
def update_lr(learning_rate0, epoch_num, decay_rate):
    """
    Calculates updated the learning rate using exponential weight decay.

    Arguments:
    learning_rate0 -- Original learning rate. Scalar
    epoch_num -- Epoch number. Integer
    decay_rate -- Decay rate. Scalar

    Returns:
    learning_rate -- Updated learning rate. Scalar
    """
    learning_rate = (1 / (1 + decay_rate * epoch_num)) * learning_rate0

    return learning_rate


# Own implementation
def step_lr_decay(learning_rate0, epoch_num, drop=0.5, epochs_drop=20):
    """
    Calculates the learning rate using step decay: the learning rate is multiplied
    by `drop` every `epochs_drop` epochs and stays constant in between.

    Arguments:
    learning_rate0 -- Original learning rate. Scalar
    epoch_num -- Epoch number. Integer
    drop -- Factor applied at every step (0 < drop < 1). Scalar
    epochs_drop -- Number of epochs between two consecutive drops. Integer

    Returns:
    learning_rate -- Updated learning rate. Scalar
    """
    n_steps = math.floor(epoch_num / epochs_drop)       # how many drops have happened
    learning_rate = learning_rate0 * (drop ** n_steps)

    return learning_rate


def schedules(cfg_sched):
    """{'constant': {...}, 'exponential': {...}, 'step': {...}} -> keyword arguments of train_model."""
    e, s = cfg_sched['exponential'], cfg_sched['step']
    return {'constant': dict(decay=None),
            'exponential': dict(decay=update_lr, decay_rate=e['decay_rate']),
            'step': dict(decay=step_lr_decay, drop=s['drop'], epochs_drop=s['epochs_drop'])}


def schedule_names(cfg_sched):
    e, s = cfg_sched['exponential'], cfg_sched['step']
    return {'constant': 'Constant lr', 'exponential': f"Exponential decay (rate {e['decay_rate']})",
            'step': f"Step decay (×{s['drop']} every {s['epochs_drop']})"}
