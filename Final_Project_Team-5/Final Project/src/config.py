"""Configuración global: lee config.yaml y expone las mismas constantes que usaba el notebook.

La ruta del YAML se toma de la variable de entorno EEGEMG_CONFIG (train.py y evaluate.py la fijan
con --config); por defecto, ./config.yaml.
"""
import os, sys, json, copy, hashlib, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    accuracy_score, roc_auc_score, f1_score, precision_score,
    cohen_kappa_score, classification_report, confusion_matrix
)
import yaml

CONFIG_PATH = os.environ.get('EEGEMG_CONFIG', 'config.yaml')
with open(CONFIG_PATH, encoding='utf-8') as _f:
    CFG = yaml.safe_load(_f)

# =======================================================
# DATOS
# =======================================================
_d = CFG['data']
base_path = _d['base_path']
runs = [f"{int(i):02d}" for i in _d['runs']]
Fs = int(_d['fs'])
samples_per_trial = int(_d['samples_per_trial'])
expected_trials_per_run = int(_d['expected_trials_per_run'])
label_sample = int(_d['label_time_s']) * Fs

eeg_channels = list(_d['eeg_channels'])
emg_channels = list(_d['emg_channels'])
ch_names = eeg_channels + emg_channels
ch_types = ['eeg'] * len(eeg_channels) + ['emg'] * len(emg_channels)

exclude = set(int(s) for s in _d['exclude_subjects'])
subjects = [f"{i:03d}" for i in range(int(_d['subjects_range'][0]), int(_d['subjects_range'][1]) + 1)
            if i not in exclude]

# =======================================================
# VALIDACIÓN CRUZADA
# =======================================================
_c = CFG['cv']
CV_MODE = _c['mode']
N_FOLDS = int(_c['n_folds'])
MCCV_TEST_FRAC = float(_c['mccv_test_frac'])
MCCV_VAL_FRAC = float(_c['mccv_val_frac'])
CV_SEED = int(_c['seed'])
VAL_SPLITS = int(_c['val_splits'])

# =======================================================
# ENTRENAMIENTO
# =======================================================
_t = CFG['training']
PRETRAIN_EPOCHS = int(_t['pretrain_epochs'])
FUSION_EPOCHS = int(_t['fusion_epochs'])
PATIENCE = int(_t['patience'])
FREEZE_BACKBONES = bool(_t['freeze_backbones'])
BATCH_SIZE = int(_t['batch_size'])
LR = float(_t['lr'])

_m = CFG['mu']
LAMBDA_LIST = [float(l) for l in _m['lambda_list']]
MU_TARG = float(_m['mu_targ'])
FOCUS = _m['focus']
BETA = float(_m['beta'])
DELTA = _m['delta']
WARMUP_UNIT = _m['warmup_unit']

# =======================================================
# ARQUITECTURA (EEGNet por modalidad + decision layers)
# =======================================================
_a = CFG['model']
EEGNET_F1 = int(_a['eegnet_f1'])
EEGNET_D = int(_a['eegnet_d'])
EEGNET_F2 = int(_a['eegnet_f2'])
EEGNET_KERN = int(_a['eegnet_kern'])
EEGNET_SEP_KERN = int(_a['eegnet_sep_kern'])
EEGNET_POOL1 = int(_a['eegnet_pool1'])
EEGNET_POOL2 = int(_a['eegnet_pool2'])
EEGNET_DROPOUT = float(_a['eegnet_dropout'])
ARCH_TAG = (f'eegnet_F1{EEGNET_F1}_D{EEGNET_D}_F2{EEGNET_F2}_k{EEGNET_KERN}_s{EEGNET_SEP_KERN}'
            f'_p{EEGNET_POOL1}-{EEGNET_POOL2}_do{EEGNET_DROPOUT}')
HIDDEN_UNITS = int(_a['hidden_units'])
EMB_POOL = tuple(int(v) for v in _a['emb_pool'])

_r = CFG['runtime']
USE_EMBEDDING_CACHE = bool(_r['use_embedding_cache'])
VERBOSE_TRAINING = bool(_r['verbose_training'])
RUN_DIAGNOSTICS = bool(_r['run_diagnostics'])
COLLAPSE_THRESHOLD = float(_r['collapse_threshold'])
RESUME = bool(_r['resume'])
USE_DATA_CACHE = bool(_r['use_data_cache'])

# =======================================================
# SALIDAS
# =======================================================
_o = CFG['output']
OUT_DIR = _o['out_dir']
EMB_DIR = _o['emb_dir']
RESULTS_CSV = _o['results_csv']
SUMMARY_CSV = _o['summary_csv']
HISTORY_CSV = _o['history_csv']
CHECKPOINT_NAME = _o['checkpoint_name']
DATA_CACHE_NAME = _o['data_cache_name']

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(EMB_DIR, exist_ok=True)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# =======================================================
# ROBUSTEZ A RUIDO (evaluate.py)
# =======================================================
_rb = CFG['robustness']
NOISE_VARS = [float(v) for v in _rb['noise_vars']]
NOISE_TARGETS = list(_rb['noise_targets'])
NOISE_REPS = int(_rb['noise_reps'])
NOISE_SEED = int(_rb['noise_seed'])
N_BOOT = int(_rb['n_boot'])
ALPHA = float(_rb['alpha'])
METRICA = _rb['metric']
TARGET_NOMBRE = {'eeg': 'Ruido en EEG', 'emg': 'Ruido en EMG', 'both': 'Ruido en EEG y EMG'}
ROB_DIR = os.path.join(OUT_DIR, 'robustez_ruido')
ROB_RAW_CSV = os.path.join(ROB_DIR, 'robustez_folds.csv')
os.makedirs(ROB_DIR, exist_ok=True)

_b = CFG['bands']
FS_RUIDO = Fs


def _banda(v):
    return tuple(v) if isinstance(v, (list, tuple)) else v


BANDAS_RUIDO = {str(k): _banda(v) for k, v in _b['noise_bands'].items()}
BANDA_PROPIA = {k: tuple(v) for k, v in _b['own_band'].items()}
BANDA_VARS = [float(v) for v in _b['noise_vars']]
BANDA_TARGETS = list(_b['noise_targets'])
BANDA_REPS = int(_b['noise_reps'])
BANDA_RAW_CSV = os.path.join(ROB_DIR, 'robustez_bandas_folds.csv')
MODELOS_BANDA = list(_b['figure_models'])


def config_dict():
    """Hiperparámetros relevantes, en tipos simples de Python (se guardan dentro del checkpoint)."""
    return {
        'arch': ARCH_TAG, 'cv_mode': CV_MODE, 'n_folds': N_FOLDS, 'cv_seed': CV_SEED, 'val_splits': VAL_SPLITS,
        'mccv_test_frac': float(MCCV_TEST_FRAC), 'mccv_val_frac': float(MCCV_VAL_FRAC),
        'use_embedding_cache': bool(USE_EMBEDDING_CACHE), 'emb_dir': EMB_DIR,
        'pretrain_epochs': PRETRAIN_EPOCHS, 'fusion_epochs': FUSION_EPOCHS,
        'patience': PATIENCE, 'freeze_backbones': bool(FREEZE_BACKBONES),
        'batch_size': BATCH_SIZE, 'lr': LR,
        'lambda_list': [float(l) for l in LAMBDA_LIST], 'mu_targ': float(MU_TARG),
        'focus': FOCUS, 'beta': float(BETA), 'delta': float(DELTA), 'warmup_unit': WARMUP_UNIT,
        'hidden_units': int(HIDDEN_UNITS), 'emb_pool': [int(v) for v in EMB_POOL],
        'collapse_threshold': float(COLLAPSE_THRESHOLD),
        'fs': int(Fs), 'eeg_channels': list(eeg_channels), 'emg_channels': list(emg_channels),
    }


__all__ = [n for n in dir() if not n.startswith('__')]
