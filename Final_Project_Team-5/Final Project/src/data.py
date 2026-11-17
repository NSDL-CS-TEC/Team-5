"""Lectura de los .dat BCI2000, filtrado, rechazo de artefactos y ventanas reposo/movimiento."""
from .training import *

# =======================================================
# PREPARAR DATOS DE UN SUJETO
# =======================================================
def preparar_datos_sujeto(folder):
    """Lee los .dat BCI2000, filtra, rechaza artefactos y devuelve ventanas de reposo/movimiento.
    Devuelve X_eeg, X_emg, y, n_clean y `groups` (id de trial: la ventana de reposo y la de
    movimiento del mismo trial comparten id, para que nunca queden en lados distintos de un split)."""
    import mne
    from BCI2kReader import BCI2kReader as b2k
    mne.set_log_level('WARNING')

    subject_num = str(int(folder)).zfill(2)
    folder_path = os.path.join(base_path, folder)

    all_trials, all_labels = [], []
    for run in runs:
        filename  = f"sub-{subject_num}_task-WristPointingTask_run-{run}_eeg.dat"
        file_path = os.path.join(folder_path, filename)
        with b2k.BCI2kReader(file_path) as reader:
            signals, states = reader.readall()
        sig            = signals.T[:, :16]
        trial_init     = np.array(states['TrialInitStamp']).flatten()
        current_target = np.array(states['CurrentTarget']).flatten()
        total_samples  = sig.shape[0]
        flancos = np.where((trial_init[1:] == 1) & (trial_init[:-1] == 0))[0] + 1
        trials_run, labels_run, valid_counter = [], [], 0
        for idx in flancos:
            if valid_counter == expected_trials_per_run:
                break
            if idx + samples_per_trial <= total_samples:
                trials_run.append(sig[idx: idx + samples_per_trial, :])
                labels_run.append(current_target[idx + label_sample])
                valid_counter += 1
        all_trials.append(np.array(trials_run))
        all_labels.append(np.array(labels_run))

    trials = np.concatenate(all_trials, axis=0)
    labels = np.concatenate(all_labels, axis=0)

    n_epochs, n_times = trials.shape[0], trials.shape[1]
    data = np.zeros((n_epochs, 16, n_times))
    for ch in range(16):
        data[:, ch, :] = trials[:, :, ch]
    labels_int = labels.astype(int)
    events = np.column_stack([
        np.arange(n_epochs, dtype=int),
        np.zeros(n_epochs, dtype=int),
        labels_int
    ]).astype(int)
    event_id = {'Clase_1': 1, 'Clase_2': 2, 'Clase_3': 3, 'Clase_4': 4}
    info   = mne.create_info(ch_names=ch_names, sfreq=Fs, ch_types=ch_types)
    epochs = mne.EpochsArray(data, info, events=events, event_id=event_id,
                             tmin=0.0, baseline=None, verbose=False)

    epochs_eeg = epochs.copy().pick(eeg_channels)
    epochs_eeg.filter(l_freq=3.0, h_freq=30.0, method='iir', verbose=False)
    epochs_emg = epochs.copy().pick(emg_channels)
    epochs_emg.filter(l_freq=20.0, h_freq=None, picks='emg', method='iir', verbose=False)

    data_eeg  = epochs_eeg.get_data()
    var_ch    = np.var(data_eeg, axis=2)
    z_ch      = (var_ch - np.mean(var_ch, axis=0)) / np.std(var_ch, axis=0)
    bad_mask  = np.abs(z_ch) > 2
    bad_epochs = np.where(bad_mask.sum(axis=1) >= 1)[0]
    epochs_eeg_clean = epochs_eeg.copy().drop(bad_epochs, verbose=False)
    epochs_emg_clean = epochs_emg.copy().drop(bad_epochs, verbose=False)

    epochs_mu_beta = epochs_eeg_clean.copy().filter(8, 30, method='iir', verbose=False)
    power    = np.mean(epochs_mu_beta.get_data()**2, axis=(1, 2))
    z_power  = (power - np.mean(power)) / np.std(power)
    bad_trials = np.where(np.abs(z_power) > 2)[0]
    epochs_eeg_clean2 = epochs_eeg_clean.copy().drop(bad_trials, verbose=False)
    epochs_emg_clean2 = epochs_emg_clean.copy().drop(bad_trials, verbose=False)
    n_clean = len(epochs_eeg_clean2)

    epochs_rest     = epochs_eeg_clean2.copy().crop(tmin=3.0, tmax=5.0)
    epochs_move     = epochs_eeg_clean2.copy().crop(tmin=5.0, tmax=7.0)
    epochs_rest_emg = epochs_emg_clean2.copy().crop(tmin=3.0, tmax=5.0)
    epochs_move_emg = epochs_emg_clean2.copy().crop(tmin=5.0, tmax=7.0)

    data_rest_eeg = epochs_rest.get_data()
    data_move_eeg = epochs_move.get_data()
    data_rest_emg = epochs_rest_emg.get_data()
    data_move_emg = epochs_move_emg.get_data()

    X_eeg = np.concatenate([data_rest_eeg, data_move_eeg], axis=0)[:, np.newaxis, :, :].astype('float32')
    X_emg = np.concatenate([data_rest_emg, data_move_emg], axis=0)[:, np.newaxis, :, :].astype('float32')
    y     = np.array([0]*len(data_rest_eeg) + [1]*len(data_move_eeg), dtype='int')
    n_trials = len(data_rest_eeg)
    groups = np.concatenate([np.arange(n_trials), np.arange(n_trials)]).astype('int')

    for trial in range(X_eeg.shape[0]):
        for ch in range(X_eeg.shape[2]):
            X_eeg[trial, 0, ch, :] = (X_eeg[trial, 0, ch, :] - X_eeg[trial, 0, ch, :].mean()) / (X_eeg[trial, 0, ch, :].std() + 1e-6)
            X_emg[trial, 0, ch, :] = (X_emg[trial, 0, ch, :] - X_emg[trial, 0, ch, :].mean()) / (X_emg[trial, 0, ch, :].std() + 1e-6)

    return X_eeg, X_emg, y, n_clean, groups


def cargar_datos_sujeto(folder):
    """Usa el .npz preprocesado si existe (USE_DATA_CACHE); si no, lee los .dat y lo crea."""
    cache = os.path.join(OUT_DIR, DATA_CACHE_NAME.format(subject=folder))
    if USE_DATA_CACHE and os.path.exists(cache):
        z = np.load(cache)
        print(f'  Datos preprocesados leídos de {cache}')
        return z['X_eeg'], z['X_emg'], z['y'], int(z['n_clean']), z['groups']
    X_eeg, X_emg, y, n_clean, groups = preparar_datos_sujeto(folder)
    if USE_DATA_CACHE:
        np.savez(cache, X_eeg=X_eeg, X_emg=X_emg, y=y, n_clean=n_clean, groups=groups)
        print(f'  Datos preprocesados guardados en {cache}')
    return X_eeg, X_emg, y, n_clean, groups

__all__ = [n for n in dir() if not n.startswith('__')]
