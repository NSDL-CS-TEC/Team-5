"""Smoke test: `python run.py` end to end on a tiny synthetic subject (2 epochs, 1 augmented copy)."""
import os

import numpy as np
import pandas as pd
import yaml

from conftest import REPO, synthetic_epochs


def test_run_all(tmp_path):
    with open(os.path.join(REPO, 'config.yaml'), encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    cfg['data'].update(cache_dir=str(tmp_path / 'cache'), base_path='no_raw_data')
    cfg['training'].update(epochs=2)
    cfg['augmentation'].update(copies=1)
    cfg['output'].update(results_dir=str(tmp_path / 'results'), figures_dir=str(tmp_path / 'figures'),
                         verbose=False)
    cfg_path = tmp_path / 'config.yaml'
    cfg_path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding='utf-8')

    X, y = synthetic_epochs(n=80)
    os.makedirs(tmp_path / 'cache')
    np.savez_compressed(tmp_path / 'cache' / f"eeg_movement_rest_sub-{cfg['data']['subject']}.npz",
                        X_eeg=X.transpose(0, 1, 3, 2), y=y.astype(int), n_clean=40)

    import run
    run.main(['--config', str(cfg_path)])

    sched = pd.read_csv(tmp_path / 'results' / 'schedulers_summary.csv')
    assert len(sched) == 9 and set(sched['scheduler']) == {'constant', 'exponential', 'step'}
    assert len(pd.read_csv(tmp_path / 'results' / 'optimizers_summary.csv')) == 3
    assert len(pd.read_csv(tmp_path / 'results' / 'history.csv')) == 9 * 2
    figs = sorted(p.name for p in (tmp_path / 'figures').iterdir())
    assert figs == sorted(['erd_band_power.png', 'optimizers_train_val_loss.png', 'optimizers_comparison.png',
                           'lr_schedules.png', 'schedulers_train_val_loss_grid.png', 'schedulers_effect.png',
                           'schedulers_summary.png'])
