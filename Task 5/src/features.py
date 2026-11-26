"""Input features of the shallow network (Section 3 of the notebook).

For each frequency band, the signal is band-passed (zero-phase Butterworth), its 8 x 8 spatial
covariance C = X_f X_f^T / T is computed, and C is mapped with the matrix logarithm (log-Euclidean
metric). The 36 values of the upper triangle of log C, for 4 bands, give 144 features per trial.
"""
import numpy as np
from scipy.signal import butter, sosfiltfilt

DEFAULT_BANDS = {'theta': (4, 8), 'mu': (8, 12), 'beta_low': (13, 20), 'beta_high': (20, 30)}


def band_filter(X, f_lo, f_hi, fs=512, order=4):
    """X: (N, 1, time, channels) -> band-passed signal (N, time, channels)."""
    sos = butter(order, [f_lo, f_hi], btype='band', fs=fs, output='sos')
    return sosfiltfilt(sos, X[:, 0], axis=1)


def logcov_features(X, bands=None, fs=512, ridge=1e-3, order=4):
    """X: (N, 1, time, channels) -> (N, n_bands * 36) upper triangle of log(C) per band."""
    bands = bands or DEFAULT_BANDS
    n_ch = X.shape[3]
    iu = np.triu_indices(n_ch)
    feats = []
    for (f_lo, f_hi) in bands.values():
        Xf = band_filter(X, f_lo, f_hi, fs, order)
        C = np.einsum('ntc,ntd->ncd', Xf, Xf) / Xf.shape[1] + ridge * np.eye(n_ch)
        eigval, eigvec = np.linalg.eigh(C)                                   # C = V diag(l) V^T
        logC = np.einsum('nij,nj,nkj->nik', eigvec, np.log(eigval), eigvec)  # log C = V diag(log l) V^T
        feats.append(logC[:, iu[0], iu[1]])
    return np.concatenate(feats, axis=1).astype('float32')


def feature_names(channels, bands=None):
    bands = bands or DEFAULT_BANDS
    iu = np.triu_indices(len(channels))
    return [f'{b}_{channels[i]}-{channels[j]}' for b in bands for i, j in zip(*iu)]


def build_feature_sets(X_train_aug, y_train_aug, sets, cfg_feat, fs):
    """Features of the augmented training set (to train) and of the original train / val / test
    trials (to measure), standardized with the statistics of the augmented training set only."""
    bands = {k: tuple(v) for k, v in cfg_feat['bands'].items()}
    kw = dict(bands=bands, fs=fs, ridge=cfg_feat['ridge'], order=cfg_feat['butter_order'])
    F_train_aug = logcov_features(X_train_aug, **kw)
    F = {name: logcov_features(X, **kw) for name, (X, _) in sets.items()}

    feat_mean = F_train_aug.mean(axis=0)
    feat_std = F_train_aug.std(axis=0) + cfg_feat['std_eps']
    standardize = lambda Fx: ((Fx - feat_mean) / feat_std).astype('float32')

    out = {'train_aug': (standardize(F_train_aug), y_train_aug)}
    for name, (_, y) in sets.items():
        out[name] = (standardize(F[name]), y)
    return out
