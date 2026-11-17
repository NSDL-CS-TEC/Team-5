"""Configuración de las pruebas: un directorio temporal con datos sintéticos y una configuración
mínima (3 sujetos, 2 folds, 2 épocas). Se fija ANTES de importar `src`, porque src.config lee el
YAML al importarse."""
import os
import sys
import tempfile

import numpy as np
import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = tempfile.mkdtemp(prefix='eegemg_tests_')
SUJETOS = ['001', '002', '003']


def _config_minima():
    with open(os.path.join(REPO, 'config.yaml'), encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    cfg['data'].update(base_path='no_hay_datos_crudos', subjects_range=[1, 3], exclude_subjects=[])
    cfg['cv'].update(n_folds=2)
    cfg['training'].update(pretrain_epochs=2, fusion_epochs=2, patience=2)
    cfg['mu'].update(lambda_list=[0.0, 1.0])
    cfg['runtime'].update(verbose_training=False)
    cfg['robustness'].update(noise_vars=[0.0, 0.12], noise_reps=1, n_boot=200)
    cfg['bands'].update(noise_vars=[0.12], noise_reps=1,
                        figure_models=['EEG unimodal', 'EMG unimodal', 'Fusión λ=0', 'Fusión λ=1'])
    return cfg


def _datos_sinteticos(out_dir, nombre):
    """EEG con información en 10 Hz y EMG con ráfagas de banda ancha, z-score por ventana y canal."""
    rng = np.random.default_rng(0)
    t = np.arange(1024) / 512
    z = lambda a: (a - a.mean(1, keepdims=True)) / a.std(1, keepdims=True)
    for s in SUJETOS:
        Xe, Xm = [], []
        for mov in [0] * 20 + [1] * 20:
            eeg = rng.normal(0, 1, (8, 1024)) + (0.6 if mov else 2.0) * np.sin(2 * np.pi * 10 * t + rng.uniform(0, 6))
            env = np.exp(-((t - 1.0) / 0.3) ** 2) * 2.5 + 1 if mov else np.ones(1024)
            Xe.append(z(eeg)); Xm.append(z(rng.normal(0, 1, (8, 1024)) * env))
        y = np.array([0] * 20 + [1] * 20)
        groups = np.concatenate([np.arange(20)] * 2)
        np.savez(os.path.join(out_dir, nombre.format(subject=s)),
                 X_eeg=np.array(Xe)[:, None].astype('float32'), X_emg=np.array(Xm)[:, None].astype('float32'),
                 y=y, n_clean=20, groups=groups)


CFG = _config_minima()
CONFIG_PATH = os.path.join(TMP, 'config_test.yaml')
with open(CONFIG_PATH, 'w', encoding='utf-8') as f:
    yaml.safe_dump(CFG, f, allow_unicode=True)
os.chdir(TMP)
os.makedirs(CFG['output']['out_dir'], exist_ok=True)
_datos_sinteticos(CFG['output']['out_dir'], CFG['output']['data_cache_name'])
os.environ['EEGEMG_CONFIG'] = CONFIG_PATH
os.environ.setdefault('MPLBACKEND', 'Agg')
sys.path.insert(0, REPO)
