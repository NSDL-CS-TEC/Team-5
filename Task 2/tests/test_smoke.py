"""Smoke test: `python run.py` end to end on the fake data (few iterations)."""
import os

import pandas as pd
import yaml

from conftest import REPO


def test_run_all(fake_data, tmp_path):
    with open(os.path.join(REPO, 'config.yaml'), encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    ds = os.path.join(str(fake_data), 'datasets')
    cfg['data'] = {'cat_train': os.path.join(ds, 'train_catvnoncat.h5'),
                   'cat_test': os.path.join(ds, 'test_catvnoncat.h5'),
                   'fingerprints_dir': os.path.join(ds, 'SOCOFing', 'Real')}
    cfg['cat'].update(num_iterations=200, example_index=1, misclassified_index=2)
    cfg['fingerprint'].update(num_iterations=200, iterations=[10, 100])
    cfg['output'].update(results_dir=str(tmp_path / 'results'), figures_dir=str(tmp_path / 'figures'),
                         print_cost=False)
    cfg_path = tmp_path / 'config.yaml'
    cfg_path.write_text(yaml.safe_dump(cfg), encoding='utf-8')

    import run
    run.main(['--config', str(cfg_path)])

    res = tmp_path / 'results'
    assert len(pd.read_csv(res / 'summary.csv')) == 2
    assert len(pd.read_csv(res / 'fingerprint_learning_rate.csv')) == 5
    assert len(pd.read_csv(res / 'fingerprint_iterations.csv')) == 2
    assert len(pd.read_csv(res / 'fingerprint_initialization.csv')) == 5
    assert len(pd.read_csv(res / 'fingerprint_preprocessing.csv')) == 3
    assert len(pd.read_csv(res / 'fingerprint_brightness_baseline.csv')) == 1
    assert len(pd.read_csv(res / 'costs.csv')) == 2 * 2
    figs = sorted(p.name for p in (tmp_path / 'figures').iterdir())
    assert figs == sorted(['cat_example.png', 'cat_learning_curve.png', 'cat_misclassified.png',
                           'fingerprint_examples.png', 'fingerprint_cost_vs_learning_rate.png',
                           'fingerprint_cost_vs_preprocessing.png'])


def test_run_cat_only(fake_data, tmp_path):
    with open(os.path.join(REPO, 'config.yaml'), encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    ds = os.path.join(str(fake_data), 'datasets')
    cfg['data'].update(cat_train=os.path.join(ds, 'train_catvnoncat.h5'), cat_test=os.path.join(ds, 'test_catvnoncat.h5'))
    cfg['cat'].update(num_iterations=100, example_index=0, misclassified_index=0)
    cfg['output'].update(results_dir=str(tmp_path / 'r'), figures_dir=str(tmp_path / 'f'), print_cost=False)
    cfg_path = tmp_path / 'config.yaml'
    cfg_path.write_text(yaml.safe_dump(cfg), encoding='utf-8')

    import run
    run.main(['--config', str(cfg_path), '--part', 'cat'])
    assert len(pd.read_csv(tmp_path / 'r' / 'summary.csv')) == 1
    assert len(list((tmp_path / 'f').iterdir())) == 3
