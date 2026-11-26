"""The notebook's figures, saved as PNG instead of shown."""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def _save(fig, out_dir, name):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f'{name}.png')
    fig.savefig(path, dpi=100, bbox_inches='tight')
    plt.close(fig)
    return path


def plot_original(hist, subject, out_dir):
    n = len(hist['cost'])
    epochs_x = range(1, n + 1)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(epochs_x, hist['cost'], marker='.')
    ax[0].set_title('Training loss')
    ax[0].set_xlabel('Epoch'); ax[0].set_ylabel('Sum of BCE per epoch')
    ax[1].plot(epochs_x, hist['train_acc'], marker='.', label='Train')
    ax[1].plot(epochs_x, hist['val_acc'], marker='.', label='Validation')
    ax[1].set_title('Accuracy')
    ax[1].set_xlabel('Epoch'); ax[1].set_ylabel('Accuracy'); ax[1].legend()
    plt.suptitle(f'Original EEGNet — Subject {subject}')
    plt.tight_layout()
    return _save(fig, out_dir, 'original_learning_curves')


def plot_l2(df, hists, subject, out_dir):
    lambdas = list(hists)
    x = np.arange(len(lambdas)); labels_x = [str(l) for l in lambdas]
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
    ax[0].plot(x, df['train_acc'], marker='o', label='Train')
    ax[0].plot(x, df['val_acc'], marker='o', label='Validation')
    ax[0].set_xticks(x); ax[0].set_xticklabels(labels_x)
    ax[0].set_xlabel('λ'); ax[0].set_ylabel('Accuracy')
    ax[0].set_title('Accuracy vs. λ (final epoch)'); ax[0].legend()
    ax[1].bar(x, df['sum W^2'])
    ax[1].set_xticks(x); ax[1].set_xticklabels(labels_x)
    ax[1].set_xlabel('λ'); ax[1].set_ylabel('Σ W²')
    ax[1].set_title('Weight magnitude after training')
    for lambd in lambdas:
        ax[2].plot(range(1, len(hists[lambd]['val_acc']) + 1), hists[lambd]['val_acc'], marker='.', label=f'λ={lambd}')
    ax[2].set_xlabel('Epoch'); ax[2].set_ylabel('Validation accuracy')
    ax[2].set_title('Validation learning curves'); ax[2].legend(fontsize=8, ncol=2)
    plt.suptitle(f'L2 (Ridge) regularization — Subject {subject}')
    plt.tight_layout()
    return _save(fig, out_dir, 'l2_ridge')


def plot_l1(df, hists, weights, thr, subject, out_dir):
    lambdas = list(hists)
    x = np.arange(len(lambdas)); labels_x = [str(l) for l in lambdas]
    fig, ax = plt.subplots(1, 4, figsize=(22, 4.5))
    ax[0].plot(x, df['train_acc'], marker='o', label='Train')
    ax[0].plot(x, df['val_acc'], marker='o', label='Validation')
    ax[0].set_xticks(x); ax[0].set_xticklabels(labels_x)
    ax[0].set_xlabel('λ'); ax[0].set_ylabel('Accuracy')
    ax[0].set_title('Accuracy vs. λ (final epoch)'); ax[0].legend()
    ax[1].bar(x, df['sparsity (%)'])
    ax[1].set_xticks(x); ax[1].set_xticklabels(labels_x)
    ax[1].set_xlabel('λ'); ax[1].set_ylabel(f'% of weights with |w| < {thr}')
    ax[1].set_title('Sparsity of the weights')
    lam_mid, lam_high = lambdas[len(lambdas) // 2], lambdas[-1]
    for lambd in [lambdas[0], lam_mid, lam_high]:
        ax[2].hist(weights[lambd], bins=80, alpha=0.5, label=f'λ={lambd}')
    ax[2].set_xlabel('Weight value'); ax[2].set_ylabel('Count')
    ax[2].set_title('Weight distribution'); ax[2].legend()
    for lambd in lambdas:
        ax[3].plot(range(1, len(hists[lambd]['val_acc']) + 1), hists[lambd]['val_acc'], marker='.', label=f'λ={lambd}')
    ax[3].set_xlabel('Epoch'); ax[3].set_ylabel('Validation accuracy')
    ax[3].set_title('Validation learning curves'); ax[3].legend(fontsize=8, ncol=2)
    plt.suptitle(f'L1 (Lasso) regularization — Subject {subject}')
    plt.tight_layout()
    return _save(fig, out_dir, 'l1_lasso')


def plot_dropout(df, hists, subject, out_dir):
    kps = list(hists)
    x = np.arange(len(kps)); labels_x = [str(k) for k in kps]
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
    ax[0].plot(x, df['train_acc'], marker='o', label='Train')
    ax[0].plot(x, df['val_acc'], marker='o', label='Validation')
    ax[0].set_xticks(x); ax[0].set_xticklabels(labels_x)
    ax[0].set_xlabel('keep_prob'); ax[0].set_ylabel('Accuracy')
    ax[0].set_title('Accuracy vs. keep_prob (final epoch)'); ax[0].legend()
    for kp in kps:
        ax[1].plot(range(1, len(hists[kp]['cost']) + 1), hists[kp]['cost'], label=f'keep_prob={kp}')
    ax[1].set_xlabel('Epoch'); ax[1].set_ylabel('Sum of BCE per epoch')
    ax[1].set_title('Training loss'); ax[1].legend(fontsize=8)
    for kp in kps:
        ax[2].plot(range(1, len(hists[kp]['val_acc']) + 1), hists[kp]['val_acc'], marker='.', label=f'keep_prob={kp}')
    ax[2].set_xlabel('Epoch'); ax[2].set_ylabel('Validation accuracy')
    ax[2].set_title('Validation learning curves'); ax[2].legend(fontsize=8)
    plt.suptitle(f'Dropout — Subject {subject}')
    plt.tight_layout()
    return _save(fig, out_dir, 'dropout')


def plot_augmentation_example(x_orig, x_new, fs, channel_name, out_dir):
    t = np.arange(x_orig.shape[1]) / fs
    fig, ax = plt.subplots(1, 1, figsize=(11, 3))
    ax.plot(t, x_orig[0, :, 0], label='Original', lw=1)
    ax.plot(t, x_new[0, :, 0], label='Augmented', lw=1, alpha=0.8)
    ax.set_xlabel('Time (s)'); ax.set_ylabel('Amplitude (z-score)')
    ax.set_title(f'Channel {channel_name}: original vs. augmented trial'); ax.legend()
    plt.tight_layout()
    return _save(fig, out_dir, 'augmentation_example')


def plot_augmentation(df, hists, subject, out_dir):
    copies = list(hists)
    x = np.arange(len(copies)); labels_x = [f'×{1 + c}' for c in copies]
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
    ax[0].plot(x, df['train_acc'], marker='o', label='Train')
    ax[0].plot(x, df['val_acc'], marker='o', label='Validation')
    ax[0].set_xticks(x); ax[0].set_xticklabels(labels_x)
    ax[0].set_xlabel('Training-set size (× original)'); ax[0].set_ylabel('Accuracy')
    ax[0].set_title('Accuracy vs. augmentation (final epoch)'); ax[0].legend()
    ax[1].bar(x, df['gap (train-val)'])
    ax[1].set_xticks(x); ax[1].set_xticklabels(labels_x)
    ax[1].set_xlabel('Training-set size (× original)'); ax[1].set_ylabel('Train acc − Val acc')
    ax[1].set_title('Generalization gap')
    for c in copies:
        ax[2].plot(range(1, len(hists[c]['val_acc']) + 1), hists[c]['val_acc'], marker='.', label=f'×{1 + c}')
    ax[2].set_xlabel('Epoch'); ax[2].set_ylabel('Validation accuracy')
    ax[2].set_title('Validation learning curves'); ax[2].legend(fontsize=8)
    plt.suptitle(f'Data augmentation — Subject {subject}')
    plt.tight_layout()
    return _save(fig, out_dir, 'augmentation')
