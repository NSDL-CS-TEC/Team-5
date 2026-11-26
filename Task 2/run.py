"""Runs the Assignment 2 experiments and writes the tables to results/ and the figures to figures/.

    python run.py                        # cat classifier (parts 1-6) + fingerprint experiments (part 7)
    python run.py --part cat             # only the cat vs. non-cat classifier
    python run.py --config other.yaml    # other data paths or settings
"""
import argparse
import os

import matplotlib
matplotlib.use('Agg')
import numpy as np
import pandas as pd

from src import plots
from src.config import load_config
from src.data import flatten, load_dataset, load_fingerprint_dataset
from src.experiments import (brightness_baseline, preprocess, sweep_initialization, sweep_iterations,
                             sweep_learning_rate, sweep_preprocessing)
from src.model import model


def _accuracy(Y_pred, Y):
    return 100 - np.mean(np.abs(Y_pred - Y)) * 100


def _summary_row(name, d, Y_train, Y_test):
    return {'data set': name, 'num_iterations': d['num_iterations'], 'learning_rate': d['learning_rate'],
            'train_acc': _accuracy(d['Y_prediction_train'], Y_train),
            'test_acc': _accuracy(d['Y_prediction_test'], Y_test), 'final_cost': float(d['costs'][-1])}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', default=None, help='YAML file (default: config.yaml next to run.py)')
    ap.add_argument('--part', choices=['cat', 'all'], default='all',
                    help="'cat' = cat classifier only; 'all' = cat classifier and fingerprint experiments")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    res_dir, fig_dir = cfg['output']['results_dir'], cfg['output']['figures_dir']
    os.makedirs(res_dir, exist_ok=True)
    print_cost = cfg['output']['print_cost']

    # --- Parts 1-6: cat vs. non-cat
    train_x_orig, train_y, test_x_orig, test_y, classes = load_dataset(cfg['data']['cat_train'], cfg['data']['cat_test'])
    m_train, m_test, num_px = train_x_orig.shape[0], test_x_orig.shape[0], train_x_orig.shape[1]
    print(f'm_train = {m_train}   m_test = {m_test}   num_px = {num_px}')
    train_x, test_x = flatten(train_x_orig) / 255., flatten(test_x_orig) / 255.
    print(f'train_set_x: {train_x.shape}   test_set_x: {test_x.shape}')

    c = cfg['cat']
    i = c['example_index']
    plots.plot_picture(train_x_orig[i], f"y = {train_y[0, i]}, '{classes[train_y[0, i]].decode('utf-8')}' picture",
                       fig_dir, 'cat_example.png')
    d = model(train_x, train_y, test_x, test_y, c['num_iterations'], c['learning_rate'], print_cost)
    plots.plot_learning_curve(d['costs'], d['learning_rate'], fig_dir)
    j = c['misclassified_index']
    predicted = classes[int(d['Y_prediction_test'][0, j])].decode('utf-8')
    plots.plot_picture(test_x[:, j].reshape((num_px, num_px, 3)),
                       f'y = {test_y[0, j]}, predicted "{predicted}"', fig_dir, 'cat_misclassified.png')
    rows = [_summary_row('cat vs. non-cat', d, train_y, test_y)]
    costs = {'cat vs. non-cat': d['costs']}

    # --- Part 7: fingerprint vs. no fingerprint
    if args.part == 'all':
        f = cfg['fingerprint']
        negatives = np.concatenate([train_x_orig, test_x_orig])
        fp = load_fingerprint_dataset(cfg['data']['fingerprints_dir'], negatives, num_px, f['seed'], f['train_fraction'])
        Ytr, Yte = fp['Y_train'], fp['Y_test']
        print(f"\nfingerprints: {fp['fp_orig'].shape}   non-fingerprints: {fp['neg_orig'].shape}")
        print(f"train: X {fp['X_train_flat'].shape}, positives = {int(Ytr.sum())}   "
              f"test: X {fp['X_test_flat'].shape}, positives = {int(Yte.sum())}")
        plots.plot_fingerprint_examples(fp['fp_train'], fp['neg_train'], fig_dir)
        Xtr, Xte = preprocess(fp['X_train_flat'], fp['X_test_flat'], 'divide by 255')

        d_fp = model(Xtr, Ytr, Xte, Yte, f['num_iterations'], f['learning_rate'], print_cost)
        rows.append(_summary_row('fingerprint vs. non-fingerprint', d_fp, Ytr, Yte))
        costs['fingerprint vs. non-fingerprint'] = d_fp['costs']

        df_lr, lr_curves = sweep_learning_rate(Xtr, Ytr, Xte, Yte, f['learning_rates'], f['num_iterations'])
        df_it = sweep_iterations(Xtr, Ytr, Xte, Yte, f['iterations'], f['learning_rate'])
        df_init = sweep_initialization(Xtr, Ytr, Xte, Yte, f['initializations'], f['num_iterations'],
                                       f['learning_rate'], f['init_seed'])
        df_pre, pre_curves = sweep_preprocessing(fp['X_train_flat'], Ytr, fp['X_test_flat'], Yte,
                                                 f['preprocessing'], f['num_iterations'], f['learning_rate'])
        bright = brightness_baseline(Xtr, Ytr, Xte, Yte)

        for name, df in [('fingerprint_learning_rate', df_lr), ('fingerprint_iterations', df_it),
                         ('fingerprint_initialization', df_init), ('fingerprint_preprocessing', df_pre),
                         ('fingerprint_brightness_baseline', pd.DataFrame([bright]))]:
            df.to_csv(os.path.join(res_dir, f'{name}.csv'), index=False)
            print(f'\n=== {name} ===')
            print(df.round(6).to_string(index=False))
        plots.plot_cost_curves(lr_curves, 'learning rate',
                               f"Fingerprint classifier: cost vs learning rate ({f['num_iterations']} iterations)",
                               fig_dir, 'fingerprint_cost_vs_learning_rate.png')
        plots.plot_cost_curves(pre_curves, 'preprocessing', 'Fingerprint classifier: cost vs preprocessing',
                               fig_dir, 'fingerprint_cost_vs_preprocessing.png')

    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(res_dir, 'summary.csv'), index=False)
    pd.DataFrame([{'data set': k, 'iteration': 100 * n, 'cost': float(v)}
                  for k, vals in costs.items() for n, v in enumerate(vals)]).to_csv(
        os.path.join(res_dir, 'costs.csv'), index=False)
    print('\n=== Summary ===')
    print(summary.round(4).to_string(index=False))
    print(f'\nTables -> {res_dir}\nFigures -> {fig_dir}')


if __name__ == '__main__':
    main()
