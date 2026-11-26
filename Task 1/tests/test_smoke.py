"""Smoke test: `python run.py` end to end with fewer iterations and output in a temporary folder."""
import os

import pandas as pd
import yaml

from conftest import REPO


def test_run_all(tmp_path):
    with open(os.path.join(REPO, 'config.yaml'), encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    cfg['gradient_descent'].update(n_iterations=50)
    cfg['output'].update(results_dir=str(tmp_path / 'results'), figures_dir=str(tmp_path / 'figures'))
    cfg_path = tmp_path / 'config.yaml'
    cfg_path.write_text(yaml.safe_dump(cfg), encoding='utf-8')

    import run
    run.main(['--config', str(cfg_path)])

    summary = pd.read_csv(tmp_path / 'results' / 'summary.csv')
    assert len(summary) == 4
    assert len(pd.read_csv(tmp_path / 'results' / 'gradient_descent_history.csv')) == 50
    figs = sorted(p.name for p in (tmp_path / 'figures').iterdir())
    assert figs == sorted(['closed_form_fit.png', 'initial_line.png', 'gradient_descent_fit.png',
                           'gradient_descent_cost.png'])
