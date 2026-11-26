"""Training loop of the notebook (Section 4): mini-batches of 32 taken in order from the augmented
training features, the learning rate of each epoch written into the optimizer (as `model()` of the
course notebook applies its `decay` argument), and losses and metrics measured at the end of each
epoch with the weights fixed. As in Assignment 4, `range(len(X) // batch_size - 1)` leaves the last
one or two mini-batches of each epoch out of training."""
import numpy as np
import torch

from .model import ShallowFCN, criterion, evaluate
from .optim_sched import make_optimizer

PARAMS = ['loss', 'acc', 'auc', 'fmeasure']


def train_model(optimizer_name, data, learning_rate0=0.01, decay=None, n_epochs=100, batch_size=32,
                seed=0, n_hidden=32, opt_kwargs=None, verbose=False, device=None, **decay_kwargs):
    """
    Train the shallow network with one optimizer.
    data:  {'train_aug': (F, y), 'train': (F, y), 'val': (F, y), 'test': (F, y)} (standardized features)
    decay: None (constant learning rate) or a function decay(learning_rate0, epoch_num, **decay_kwargs)
           that returns the learning rate for that epoch, as in model() of the notebook.
    """
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    F_train_aug, y_train_aug = data['train_aug']
    (F_train, y_train), (F_val, y_val), (F_test, y_test) = data['train'], data['val'], data['test']

    # Same seed for every run -> same initial weights, so only the optimizer / schedule changes
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = ShallowFCN(n_inputs=F_train_aug.shape[1], n_hidden=n_hidden).to(device)
    optimizer = make_optimizer(optimizer_name, model, learning_rate0, **(opt_kwargs or {}))

    hist = {'lr': [], 'batch_loss': [], 'train_loss': [], 'val_loss': [], 'test_loss': [],
            'train_acc': [], 'val_acc': [], 'test_acc': [], 'val_auc': [], 'val_f1': []}

    for epoch in range(n_epochs):
        # Learning rate for this epoch (constant if there is no scheduler)
        learning_rate = learning_rate0 if decay is None else decay(learning_rate0, epoch, **decay_kwargs)
        for g in optimizer.param_groups:
            g['lr'] = learning_rate

        running_loss, n_batches = 0.0, 0
        for i in range(len(F_train_aug) // batch_size - 1):
            s = i * batch_size
            e = i * batch_size + batch_size

            inputs = torch.from_numpy(F_train_aug[s:e]).to(device)
            labels = torch.FloatTensor(np.array([y_train_aug[s:e]]).T * 1.0).to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item(); n_batches += 1

        # Metrics at the end of the epoch (training metrics on the ORIGINAL training trials)
        r_train = evaluate(model, F_train, y_train, PARAMS)
        r_val = evaluate(model, F_val, y_val, PARAMS)
        r_test = evaluate(model, F_test, y_test, PARAMS)
        hist['lr'].append(learning_rate)
        hist['batch_loss'].append(running_loss / n_batches)
        hist['train_loss'].append(r_train[0]); hist['train_acc'].append(r_train[1])
        hist['val_loss'].append(r_val[0]);     hist['val_acc'].append(r_val[1])
        hist['test_loss'].append(r_test[0]);   hist['test_acc'].append(r_test[1])
        hist['val_auc'].append(r_val[2]);      hist['val_f1'].append(r_val[3])

        if verbose and (epoch % 10 == 0 or epoch == n_epochs - 1):
            print(f" Epoch {epoch:3d} | lr {learning_rate:.5f} | train loss {r_train[0]:.3f} | "
                  f"val loss {r_val[0]:.3f} | train {r_train[1]:.3f} | val {r_val[1]:.3f} | test {r_test[1]:.3f}")

    return model, hist


def summary_row(hist, **info):
    """Final-epoch metrics + best validation loss of one run."""
    best = int(np.argmin(hist['val_loss']))
    return {**info,
            'train_acc':       hist['train_acc'][-1],
            'val_acc':         hist['val_acc'][-1],
            'gap (train-val)': hist['train_acc'][-1] - hist['val_acc'][-1],
            'test_acc':        hist['test_acc'][-1],
            'train_loss':      hist['train_loss'][-1],
            'val_loss':        hist['val_loss'][-1],
            'min val_loss':    hist['val_loss'][best],
            'epoch min':       best + 1,
            'val_auc':         hist['val_auc'][-1]}
