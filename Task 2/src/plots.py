"""The notebook's figures."""
import os

import matplotlib.pyplot as plt
import numpy as np


def _save(fig, fig_dir, name):
    os.makedirs(fig_dir, exist_ok=True)
    fig.savefig(os.path.join(fig_dir, name), dpi=120, bbox_inches='tight')
    plt.close(fig)


def plot_picture(img, title, fig_dir, name):
    fig = plt.figure()
    plt.imshow(img)
    plt.title(title)
    plt.axis('off')
    _save(fig, fig_dir, name)


def plot_learning_curve(costs, learning_rate, fig_dir, name='cat_learning_curve.png'):
    fig = plt.figure()
    plt.plot(np.squeeze(costs))
    plt.ylabel('cost')
    plt.xlabel('iterations (per hundreds)')
    plt.title('Learning rate =' + str(learning_rate))
    _save(fig, fig_dir, name)


def plot_fingerprint_examples(fp_train, neg_train, fig_dir, n=6):
    fig, axes = plt.subplots(2, n, figsize=(2 * n, 4.5))
    for j in range(n):
        axes[0, j].imshow(fp_train[j]); axes[0, j].axis('off'); axes[0, j].set_title('y = 1')
        axes[1, j].imshow(neg_train[j]); axes[1, j].axis('off'); axes[1, j].set_title('y = 0')
    plt.tight_layout()
    _save(fig, fig_dir, 'fingerprint_examples.png')


def plot_cost_curves(curves, legend_title, title, fig_dir, name):
    fig = plt.figure()
    for label, costs in curves.items():
        plt.plot(costs, label=label)
    plt.ylabel('cost')
    plt.xlabel('iterations (hundreds)')
    plt.yscale('log')
    plt.legend(title=legend_title)
    plt.title(title)
    _save(fig, fig_dir, name)
