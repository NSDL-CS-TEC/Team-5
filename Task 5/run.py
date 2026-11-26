"""Runs the Assignment 5 experiments and writes the tables to results/ and the figures to figures/.

    python run.py                        # part (a) optimizers + part (b) schedulers (9 runs)
    python run.py --part a               # only the three optimizers with a constant learning rate
    python run.py --config other.yaml    # another subject or other settings
"""
import argparse
import os

import numpy as np
import torch

from src import plots
from src.augmentation import augmentation_kwargs, build_augmented_train_set
from src.config import load_config
from src.data import load_subject, split_data
from src.experiments import long_history, run_optimizers, run_schedulers
from src.features import build_feature_sets
from src.model import ShallowFCN, n_trainable
from src.optim_sched import schedule_names


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', default=None, help='YAML file (default: config.yaml next to run.py)')
    ap.add_argument('--part', choices=['a', 'all'], default='all',
                    help="'a' = optimizers only; 'all' = optimizers and schedulers")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    res_dir, fig_dir = cfg['output']['results_dir'], cfg['output']['figures_dir']
    os.makedirs(res_dir, exist_ok=True)
    subject, seed, fs = cfg['data']['subject'], cfg['training']['seed'], cfg['data']['fs']
    print(f"Device: {torch.device('cuda' if torch.cuda.is_available() else 'cpu')}")

    # --- Data (same as Assignment 4) and augmentation x5
    X_eeg, y, n_clean = load_subject(cfg)
    print(f'Trials after cleaning: {n_clean}')
    sets = split_data(X_eeg, y, cfg['split'], seed)
    print('   '.join(f'{k.capitalize()}: {v[0].shape}' for k, v in sets.items()))
    X_train, y_train = sets['train']
    X_aug, y_aug = build_augmented_train_set(X_train, y_train, cfg['augmentation']['copies'], seed=seed,
                                             **augmentation_kwargs(cfg['augmentation']))
    print(f'Augmented training set: {X_aug.shape}')

    # --- Features: log-covariance per band, standardized with the augmented training set
    data = build_feature_sets(X_aug, y_aug, sets, cfg['features'], fs)
    n_feat = data['train_aug'][0].shape[1]
    print(f"Features per trial: {n_feat}   "
          f"Trainable parameters: {n_trainable(ShallowFCN(n_feat, cfg['model']['n_hidden']))}")
    bands = {k: tuple(v) for k, v in cfg['features']['bands'].items()}
    plots.plot_erd(X_train, y_train, bands, cfg['data']['eeg_channels'], fs, subject, fig_dir)

    # --- Part (a): optimizers
    df_opt, opt_hist = run_optimizers(data, cfg)
    df_opt.to_csv(os.path.join(res_dir, 'optimizers_summary.csv'), index=False)
    print('\n=== Optimizer results, final epoch ===')
    print(df_opt.round(4).to_string(index=False))
    plots.plot_optimizers(opt_hist, df_opt, cfg['training']['lr'], subject, fig_dir)

    # --- Part (b): learning rate schedulers
    cfg_s = cfg['experiments']['schedulers']
    names = schedule_names(cfg_s)
    plots.plot_lr_schedules(cfg['training']['lr'], cfg['training']['epochs'], cfg_s['exponential']['decay_rate'],
                            cfg_s['step']['drop'], cfg_s['step']['epochs_drop'], names, fig_dir)
    if args.part == 'all':
        df_sched, sched_hist = run_schedulers(data, cfg, opt_hist)
        df_sched.to_csv(os.path.join(res_dir, 'schedulers_summary.csv'), index=False)
        long_history(sched_hist).to_csv(os.path.join(res_dir, 'history.csv'), index=False)
        print('\n=== Optimizer x scheduler results, final epoch ===')
        print(df_sched.sort_values(['val_acc', 'val_loss'], ascending=[False, True]).round(4).to_string(index=False))
        plots.plot_schedulers(sched_hist, df_sched, cfg['experiments']['optimizers'], list(names), names,
                              subject, fig_dir)
    else:
        long_history({(k, 'constant'): h for k, h in opt_hist.items()}).to_csv(
            os.path.join(res_dir, 'history.csv'), index=False)

    print(f'\nTables -> {res_dir}\nFigures -> {fig_dir}')


if __name__ == '__main__':
    main()
