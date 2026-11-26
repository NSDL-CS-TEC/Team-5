"""The notebook's figures, saved as PNG instead of shown."""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .features import band_filter
from .optim_sched import OPT_NAMES, step_lr_decay, update_lr


def _save(fig, out_dir, name):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f'{name}.png')
    fig.savefig(path, dpi=100, bbox_inches='tight')
    plt.close(fig)
    return path


def plot_erd(X_train, y_train, bands, channels, fs, subject, out_dir):
    """Sanity check: mean log band power per class (diagonal of C)."""
    fig, ax = plt.subplots(1, len(bands), figsize=(17, 3.8))
    for b, (band, (f_lo, f_hi)) in enumerate(bands.items()):
        log_pow = np.log10(band_filter(X_train, f_lo, f_hi, fs).var(axis=1))
        rest, move = log_pow[y_train == 0].mean(axis=0), log_pow[y_train == 1].mean(axis=0)
        xb = np.arange(len(channels))
        ax[b].bar(xb - 0.2, rest, width=0.4, label='Rest')
        ax[b].bar(xb + 0.2, move, width=0.4, label='Movement')
        ax[b].set_xticks(xb); ax[b].set_xticklabels(channels, rotation=45)
        ax[b].set_title(f'{band} {tuple(bands[band])} Hz'); ax[b].set_ylabel('log10 relative power')
    ax[0].legend()
    plt.suptitle(f'Mean log band power per class (original training trials) — Subject {subject}')
    plt.tight_layout()
    return _save(fig, out_dir, 'erd_band_power')


def plot_optimizers(histories, df_opt, lr, subject, out_dir):
    names = list(histories)
    n = len(next(iter(histories.values()))['val_loss'])
    epochs_x = range(1, n + 1)
    y_max = max(max(h['train_loss'] + h['val_loss']) for h in histories.values())

    fig, ax = plt.subplots(1, len(names), figsize=(17, 4.5), sharey=True)
    for k, name in enumerate(names):
        h = histories[name]
        ax[k].plot(epochs_x, h['train_loss'], label='Training loss')
        ax[k].plot(epochs_x, h['val_loss'], label='Validation loss')
        best = int(np.argmin(h['val_loss']))
        ax[k].axvline(best + 1, color='gray', ls=':', lw=1, label=f'min val loss (epoch {best + 1})')
        ax[k].set_title(OPT_NAMES[name]); ax[k].set_xlabel('Epoch'); ax[k].set_ylim(0, y_max * 1.05)
        ax[k].legend(fontsize=8)
    ax[0].set_ylabel('Mean BCE')
    plt.suptitle(f'Training vs. validation loss (lr = {lr}) — Subject {subject}')
    plt.tight_layout()
    p1 = _save(fig, out_dir, 'optimizers_train_val_loss')

    fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
    for name in names:
        ax[0].plot(epochs_x, histories[name]['val_loss'], label=OPT_NAMES[name])
    ax[0].set_xlabel('Epoch'); ax[0].set_ylabel('Mean BCE')
    ax[0].set_title('Validation loss'); ax[0].legend()
    for name in names:
        ax[1].plot(epochs_x, histories[name]['val_acc'], marker='.', label=OPT_NAMES[name])
    ax[1].set_xlabel('Epoch'); ax[1].set_ylabel('Accuracy')
    ax[1].set_title('Validation accuracy'); ax[1].legend()
    x = np.arange(len(names))
    ax[2].bar(x - 0.25, df_opt['train_acc'], width=0.25, label='Train')
    ax[2].bar(x, df_opt['val_acc'], width=0.25, label='Validation')
    ax[2].bar(x + 0.25, df_opt['test_acc'], width=0.25, label='Test')
    ax[2].set_xticks(x); ax[2].set_xticklabels(df_opt['optimizer'])
    ax[2].set_ylim(0.5, 1.0); ax[2].set_ylabel('Accuracy')
    ax[2].set_title(f'Final accuracy (epoch {n})'); ax[2].legend()
    plt.suptitle(f'Optimizers — Subject {subject}')
    plt.tight_layout()
    return p1, _save(fig, out_dir, 'optimizers_comparison')


def plot_lr_schedules(lr, n_epochs, decay_rate, drop, epochs_drop, sched_names, out_dir):
    ep = np.arange(n_epochs)
    fig, ax = plt.subplots(1, 1, figsize=(8, 3.5))
    ax.plot(ep + 1, [lr] * n_epochs, label=sched_names['constant'])
    ax.plot(ep + 1, [update_lr(lr, e, decay_rate) for e in ep], label=sched_names['exponential'])
    ax.plot(ep + 1, [step_lr_decay(lr, e, drop, epochs_drop) for e in ep], label=sched_names['step'])
    ax.set_xlabel('Epoch'); ax.set_ylabel('Learning rate'); ax.set_title(f'Learning rate schedules (α₀ = {lr})')
    ax.legend()
    plt.tight_layout()
    return _save(fig, out_dir, 'lr_schedules')


def plot_schedulers(histories, df_sched, optimizers, sched_list, sched_names, subject, out_dir):
    n = len(next(iter(histories.values()))['val_loss'])
    epochs_x = range(1, n + 1)
    y_max = max(max(h['train_loss'] + h['val_loss']) for h in histories.values())
    fig, ax = plt.subplots(len(optimizers), len(sched_list), figsize=(17, 12), sharex=True, sharey=True)
    for r, name in enumerate(optimizers):
        for c, sched in enumerate(sched_list):
            h = histories[(name, sched)]
            a = ax[r, c]
            a.plot(epochs_x, h['train_loss'], label='Training loss')
            a.plot(epochs_x, h['val_loss'], label='Validation loss')
            a.set_ylim(0, y_max * 1.05)
            a.set_title(f"{OPT_NAMES[name]} — {sched}\n"
                        f"val acc {h['val_acc'][-1]:.3f} | val loss {h['val_loss'][-1]:.3f}", fontsize=10)
            if r == len(optimizers) - 1: a.set_xlabel('Epoch')
            if c == 0: a.set_ylabel('Mean BCE')
    ax[0, 0].legend(fontsize=8)
    plt.suptitle(f'Training vs. validation loss: optimizer × learning rate schedule — Subject {subject}', y=1.0)
    plt.tight_layout()
    p1 = _save(fig, out_dir, 'schedulers_train_val_loss_grid')

    fig, ax = plt.subplots(2, len(optimizers), figsize=(17, 8), sharex=True)
    for k, name in enumerate(optimizers):
        for sched in sched_list:
            h = histories[(name, sched)]
            ax[0, k].plot(epochs_x, h['val_loss'], label=sched_names[sched])
            ax[1, k].plot(epochs_x, h['val_acc'], label=sched_names[sched])
        ax[0, k].set_title(OPT_NAMES[name]); ax[0, k].set_ylabel('Validation loss (mean BCE)')
        ax[1, k].set_xlabel('Epoch');        ax[1, k].set_ylabel('Validation accuracy')
    ax[0, 0].legend(fontsize=8)
    plt.suptitle(f'Effect of the learning rate schedule — Subject {subject}')
    plt.tight_layout()
    p2 = _save(fig, out_dir, 'schedulers_effect')

    fig, ax = plt.subplots(1, 2, figsize=(14, 4.2))
    x = np.arange(len(optimizers)); w = 0.25
    for j, sched in enumerate(sched_list):
        sub = df_sched[df_sched['scheduler'] == sched]
        ax[0].bar(x + (j - 1) * w, sub['val_acc'], width=w, label=sched)
        ax[1].bar(x + (j - 1) * w, sub['val_loss'], width=w, label=sched)
    for a, t in zip(ax, ['Final validation accuracy', 'Final validation loss']):
        a.set_xticks(x); a.set_xticklabels([OPT_NAMES[n] for n in optimizers]); a.set_title(t); a.legend()
    ax[0].set_ylim(0.5, 1.0)
    plt.tight_layout()
    return p1, p2, _save(fig, out_dir, 'schedulers_summary')
