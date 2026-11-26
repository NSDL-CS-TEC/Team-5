"""Runs the Assignment 4 experiments and writes the tables to results/ and the figures to figures/.

    python run.py                          # all experiments (about as long as the notebook)
    python run.py --experiment l1 dropout  # only some of them
    python run.py --config other.yaml      # another subject or other settings
"""
import argparse
import os

import numpy as np
import torch

from src import plots
from src.augmentation import augment_trial, augmentation_kwargs
from src.config import load_config
from src.data import load_subject, split_data
from src.experiments import EXPERIMENTS
from src.model import EEGNet, n_trainable


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', default=None, help='YAML file (default: config.yaml next to run.py)')
    ap.add_argument('--experiment', nargs='+', default=['all'], choices=['all', *EXPERIMENTS])
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    names = list(EXPERIMENTS) if 'all' in args.experiment else args.experiment
    res_dir, fig_dir = cfg['output']['results_dir'], cfg['output']['figures_dir']
    os.makedirs(res_dir, exist_ok=True)
    subject, seed = cfg['data']['subject'], cfg['training']['seed']

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')
    X_eeg, y, n_clean = load_subject(cfg)       # only the EEG is used
    print(f'Trials after cleaning: {n_clean}')
    print(f'Rest (0): {np.sum(y == 0)}   Movement (1): {np.sum(y == 1)}')
    sets = split_data(X_eeg, y, cfg['split'], seed)
    print('   '.join(f'{k.capitalize()}: {v[0].shape}' for k, v in sets.items()))
    probe = EEGNet(n_channels=sets['train'][0].shape[3], n_times=sets['train'][0].shape[2])
    print(f'FC layer inputs: {probe.fc_in}   Trainable parameters: {n_trainable(probe)}')

    for name in names:
        summary, history, extra = EXPERIMENTS[name](sets, cfg)
        summary.to_csv(os.path.join(res_dir, f'{name}_summary.csv'), index=False)
        history.to_csv(os.path.join(res_dir, f'{name}_history.csv'), index=False)
        print(f'\n=== {name}: final epoch ===')
        print(summary.round(4).to_string(index=False))

        if name == 'original':
            plots.plot_original(extra, subject, fig_dir)
        elif name == 'l2':
            plots.plot_l2(summary, extra, subject, fig_dir)
        elif name == 'l1':
            hists, weights = extra
            plots.plot_l1(summary, hists, weights, cfg['experiments']['sparsity_threshold'], subject, fig_dir)
        elif name == 'dropout':
            plots.plot_dropout(summary, extra, subject, fig_dir)
        elif name == 'augmentation':
            x0 = sets['train'][0][0]
            kw = augmentation_kwargs(cfg['experiments']['augmentation'])
            x_new = augment_trial(x0, np.random.default_rng(seed), **kw)
            plots.plot_augmentation_example(x0, x_new, cfg['data']['fs'], cfg['data']['eeg_channels'][0], fig_dir)
            plots.plot_augmentation(summary, extra, subject, fig_dir)

    print(f'\nTables -> {res_dir}\nFigures -> {fig_dir}')


if __name__ == '__main__':
    main()
