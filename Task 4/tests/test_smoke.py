"""Smoke test: `python run.py` end to end on a tiny synthetic subject (2 epochs, few configurations)."""
import os

import numpy as np
import yaml

from conftest import REPO, synthetic_epochs


def test_run_all_experiments(tmp_path):
    with open(os.path.join(REPO, 'config.yaml'), encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    cfg['data'].update(cache_dir=str(tmp_path / 'cache'), base_path='no_raw_data')
    cfg['training'].update(epochs=2)
    cfg['experiments'].update(l2_lambdas=[0, 10], l1_lambdas=[0, 1, 5], keep_probs=[1.0, 0.5])
    cfg['experiments']['augmentation'].update(copies=[0, 1])
    cfg['output'].update(results_dir=str(tmp_path / 'results'), figures_dir=str(tmp_path / 'figures'),
                         verbose=False)
    cfg_path = tmp_path / 'config.yaml'
    cfg_path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding='utf-8')

    # preprocessed epochs in the cache, (N, 1, channels, time) as written by src.data.load_subject
    X, y = synthetic_epochs(n=60)
    os.makedirs(tmp_path / 'cache')
    np.savez_compressed(tmp_path / 'cache' / f"eeg_movement_rest_sub-{cfg['data']['subject']}.npz",
                        X_eeg=X.transpose(0, 1, 3, 2), y=y.astype(int), n_clean=30)

    import run
    run.main(['--config', str(cfg_path)])

    for name in ('original', 'l2', 'l1', 'dropout', 'augmentation'):
        assert (tmp_path / 'results' / f'{name}_summary.csv').exists()
        assert (tmp_path / 'results' / f'{name}_history.csv').exists()
    figs = sorted(p.name for p in (tmp_path / 'figures').iterdir())
    assert figs == ['augmentation.png', 'augmentation_example.png', 'dropout.png', 'l1_lasso.png',
                    'l2_ridge.png', 'original_learning_curves.png']
