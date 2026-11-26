"""Label-preserving EEG data augmentation, the same function as in Assignment 4 (Section 2 of the notebook).

Only the training set is augmented, after the split, so augmented copies never reach validation or test.
"""
import numpy as np


def augment_trial(x, rng, noise_std=0.1, scale_range=(0.9, 1.1), max_shift=51, p_channel_drop=0.2):
    """New trial from x, with shape (1, time, channels), using random, label-preserving transformations."""
    x_new = x.copy()
    n_times, n_ch = x_new.shape[1], x_new.shape[2]

    # 1) Amplitude scaling: one random factor per channel (impedance / inter-session variability)
    x_new = x_new * rng.uniform(*scale_range, size=(1, 1, n_ch))

    # 2) Time shift: move the signal a few samples and fill the gap with zeros (latency variability)
    shift = rng.integers(-max_shift, max_shift + 1)
    if shift > 0:
        x_new[:, shift:, :] = x_new[:, :-shift, :].copy(); x_new[:, :shift, :] = 0
    elif shift < 0:
        x_new[:, :shift, :] = x_new[:, -shift:, :].copy(); x_new[:, shift:, :] = 0

    # 3) Gaussian noise (amplifier / electrode noise)
    x_new = x_new + rng.normal(0, noise_std, size=x_new.shape)

    # 4) Channel dropout: zero one random channel (bad or detached electrode)
    if rng.random() < p_channel_drop:
        x_new[:, :, rng.integers(n_ch)] = 0

    return x_new.astype('float32')


def build_augmented_train_set(X_train, y_train, n_copies, seed=0, **aug_kwargs):
    """Original training trials + n_copies augmented versions of each one, shuffled."""
    rng = np.random.default_rng(seed)
    X_aug, y_aug = [X_train], [y_train]
    for _ in range(n_copies):
        X_aug.append(np.stack([augment_trial(x, rng, **aug_kwargs) for x in X_train]))
        y_aug.append(y_train.copy())
    if n_copies == 0:
        return X_train, y_train          # baseline: exactly the same data as the other experiments
    X_aug, y_aug = np.concatenate(X_aug), np.concatenate(y_aug)
    idx = rng.permutation(len(X_aug))   # mix original and augmented trials in the batches
    return X_aug[idx], y_aug[idx]


def augmentation_kwargs(cfg_aug):
    return dict(noise_std=cfg_aug['noise_std'], scale_range=tuple(cfg_aug['scale_range']),
                max_shift=cfg_aug['max_shift'], p_channel_drop=cfg_aug['p_channel_drop'])
