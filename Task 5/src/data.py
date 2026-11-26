"""Data loading and cleaning, the same as in Assignment 4 (Section 1 of the notebook).

The logic is the notebook's `prepare_subject_data`, split in two steps so that the cleaning can be
tested without the raw files:

1. `read_bci2000_trials`: reads the BCI2000 runs and cuts one 10 s trial at each TrialInitStamp onset.
2. `preprocess_trials`:   filtering, two artifact-rejection steps, Rest/Movement epochs, z-score.
"""
import os

import numpy as np


def read_bci2000_trials(cfg_data, subject):
    """Raw trials (n_trials, samples, 16 channels) and the CurrentTarget label of each trial."""
    from BCI2kReader import BCI2kReader as b2k   # only needed for the raw .dat files

    subject_num = str(int(subject)).zfill(2)
    folder_path = os.path.join(cfg_data['base_path'], subject)
    samples_per_trial = cfg_data['samples_per_trial']
    expected = cfg_data['expected_trials_per_run']
    label_sample = cfg_data['label_time_s'] * cfg_data['fs']

    all_trials, all_labels = [], []
    for run in [f"{r:02d}" for r in cfg_data['runs']]:
        filename = f"sub-{subject_num}_task-WristPointingTask_run-{run}_eeg.dat"
        with b2k.BCI2kReader(os.path.join(folder_path, filename)) as reader:
            signals, states = reader.readall()
        sig = signals.T[:, :16]
        trial_init = np.array(states['TrialInitStamp']).flatten()
        current_target = np.array(states['CurrentTarget']).flatten()
        total_samples = sig.shape[0]
        onsets = np.where((trial_init[1:] == 1) & (trial_init[:-1] == 0))[0] + 1
        trials_run, labels_run, valid_counter = [], [], 0
        for idx in onsets:
            if valid_counter == expected:
                break
            if idx + samples_per_trial <= total_samples:
                trials_run.append(sig[idx: idx + samples_per_trial, :])
                labels_run.append(current_target[idx + label_sample])
                valid_counter += 1
        all_trials.append(np.array(trials_run))
        all_labels.append(np.array(labels_run))

    return np.concatenate(all_trials, axis=0), np.concatenate(all_labels, axis=0)


def preprocess_trials(trials, labels, cfg_data, cfg_pre):
    """Returns X_eeg, X_emg (N, 1, 8, 1025), y (0 = Rest, 1 = Movement) and the number of clean trials."""
    import mne
    mne.set_log_level('WARNING')

    eeg_channels, emg_channels = cfg_data['eeg_channels'], cfg_data['emg_channels']
    ch_names = eeg_channels + emg_channels
    ch_types = ['eeg'] * len(eeg_channels) + ['emg'] * len(emg_channels)

    # --- Build MNE epochs (channels x time)
    n_epochs, n_times = trials.shape[0], trials.shape[1]
    data = np.zeros((n_epochs, 16, n_times))
    for ch in range(16):
        data[:, ch, :] = trials[:, :, ch]
    labels_int = labels.astype(int)
    events = np.column_stack([np.arange(n_epochs, dtype=int), np.zeros(n_epochs, dtype=int),
                              labels_int]).astype(int)
    event_id = {'Clase_1': 1, 'Clase_2': 2, 'Clase_3': 3, 'Clase_4': 4}
    info = mne.create_info(ch_names=ch_names, sfreq=cfg_data['fs'], ch_types=ch_types)
    epochs = mne.EpochsArray(data, info, events=events, event_id=event_id,
                             tmin=0.0, baseline=None, verbose=False)

    # --- Filtering: EEG 3-30 Hz, EMG > 20 Hz
    lo, hi = cfg_pre['eeg_band_hz']
    epochs_eeg = epochs.copy().pick(eeg_channels)
    epochs_eeg.filter(l_freq=lo, h_freq=hi, method='iir', verbose=False)
    epochs_emg = epochs.copy().pick(emg_channels)
    epochs_emg.filter(l_freq=cfg_pre['emg_highpass_hz'], h_freq=None, picks='emg', method='iir', verbose=False)

    # --- Rejection 1: channel variance |z| > 2
    data_eeg = epochs_eeg.get_data()
    var_ch = np.var(data_eeg, axis=2)
    z_ch = (var_ch - np.mean(var_ch, axis=0)) / np.std(var_ch, axis=0)
    bad_mask = np.abs(z_ch) > cfg_pre['reject_variance_z']
    bad_epochs = np.where(bad_mask.sum(axis=1) >= 1)[0]
    epochs_eeg_clean = epochs_eeg.copy().drop(bad_epochs, verbose=False)
    epochs_emg_clean = epochs_emg.copy().drop(bad_epochs, verbose=False)

    # --- Rejection 2: mu-beta (8-30 Hz) power |z| > 2
    mlo, mhi = cfg_pre['reject_mubeta_band_hz']
    epochs_mu_beta = epochs_eeg_clean.copy().filter(mlo, mhi, method='iir', verbose=False)
    power = np.mean(epochs_mu_beta.get_data() ** 2, axis=(1, 2))
    z_power = (power - np.mean(power)) / np.std(power)
    bad_trials = np.where(np.abs(z_power) > cfg_pre['reject_mubeta_z'])[0]
    epochs_eeg_clean2 = epochs_eeg_clean.copy().drop(bad_trials, verbose=False)
    epochs_emg_clean2 = epochs_emg_clean.copy().drop(bad_trials, verbose=False)
    n_clean = len(epochs_eeg_clean2)

    # --- Epoching: Rest = 3-5 s, Movement = 5-7 s
    (r0, r1), (m0, m1) = cfg_pre['rest_window_s'], cfg_pre['move_window_s']
    data_rest_eeg = epochs_eeg_clean2.copy().crop(tmin=r0, tmax=r1).get_data()
    data_move_eeg = epochs_eeg_clean2.copy().crop(tmin=m0, tmax=m1).get_data()
    data_rest_emg = epochs_emg_clean2.copy().crop(tmin=r0, tmax=r1).get_data()
    data_move_emg = epochs_emg_clean2.copy().crop(tmin=m0, tmax=m1).get_data()

    X_eeg = np.concatenate([data_rest_eeg, data_move_eeg], axis=0)[:, np.newaxis, :, :].astype('float32')
    X_emg = np.concatenate([data_rest_emg, data_move_emg], axis=0)[:, np.newaxis, :, :].astype('float32')
    y = np.array([0] * len(data_rest_eeg) + [1] * len(data_move_eeg), dtype='int')

    # --- Per-channel z-score normalization of each epoch
    eps = cfg_pre['norm_eps']
    for trial in range(X_eeg.shape[0]):
        for ch in range(X_eeg.shape[2]):
            X_eeg[trial, 0, ch, :] = (X_eeg[trial, 0, ch, :] - X_eeg[trial, 0, ch, :].mean()) / (X_eeg[trial, 0, ch, :].std() + eps)
            X_emg[trial, 0, ch, :] = (X_emg[trial, 0, ch, :] - X_emg[trial, 0, ch, :].mean()) / (X_emg[trial, 0, ch, :].std() + eps)

    return X_eeg, X_emg, y, n_clean


def load_subject(cfg):
    """Preprocessed EEG epochs of the configured subject. The result is cached in data.cache_dir."""
    cfg_data, subject = cfg['data'], cfg['data']['subject']
    cache = os.path.join(cfg_data['cache_dir'], f'eeg_movement_rest_sub-{subject}.npz')
    if os.path.exists(cache):
        z = np.load(cache)
        return z['X_eeg'], z['y'], int(z['n_clean'])
    trials, labels = read_bci2000_trials(cfg_data, subject)
    X_eeg, _, y, n_clean = preprocess_trials(trials, labels, cfg_data, cfg['preprocessing'])
    os.makedirs(cfg_data['cache_dir'], exist_ok=True)
    np.savez_compressed(cache, X_eeg=X_eeg, y=y, n_clean=n_clean)
    return X_eeg, y, n_clean


def split_data(X, y, cfg_split, seed):
    """70 / 15 / 15 stratified split and conversion to the EEGNet layout (N, 1, time, channels)."""
    from sklearn.model_selection import train_test_split

    test_size, val_size = cfg_split['test_size'], cfg_split['val_size']
    X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)
    val_ratio = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=val_ratio,
                                                      stratify=y_temp, random_state=seed)
    X_train, X_val, X_test = (to_eegnet(a) for a in (X_train, X_val, X_test))
    y_train, y_val, y_test = (v.astype('float32') for v in (y_train, y_val, y_test))
    return {'train': (X_train, y_train), 'val': (X_val, y_val), 'test': (X_test, y_test)}


def to_eegnet(X):
    """(N, 1, channels, time) -> (N, 1, time, channels), the layout of the original EEGNet."""
    return np.ascontiguousarray(X.transpose(0, 1, 3, 2)).astype('float32')
