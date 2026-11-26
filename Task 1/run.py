"""Runs the Assignment 1 experiments and writes the tables to results/ and the figures to figures/.

    python run.py                        # part (a) closed form + part (b) gradient descent
    python run.py --config other.yaml    # other data or hyperparameters
"""
import argparse
import os

import matplotlib
matplotlib.use('Agg')
import pandas as pd

from src import plots
from src.config import load_config
from src.data import simple_data, synthetic_data
from src.experiments import run_closed_form, run_gradient_descent


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', default=None, help='YAML file (default: config.yaml next to run.py)')
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    res_dir, fig_dir = cfg['output']['results_dir'], cfg['output']['figures_dir']
    os.makedirs(res_dir, exist_ok=True)

    # --- Part (a): normal equation on the eight hand-written points
    x, y = simple_data(cfg['data']['simple'])
    slr, df_a = run_closed_form(x, y)
    print(f'Linear Regression Coefficients: {slr.coefficients}')
    print(f'R^2 Score: {slr.r2score:.2f}')
    plots.plot_closed_form(x, y, slr.y_pred, fig_dir)

    # --- Part (b): batch gradient descent on make_regression
    X, y_s = synthetic_data(cfg['data']['synthetic'])
    gd = cfg['gradient_descent']
    out, df_b = run_gradient_descent(X, y_s, gd['theta0'], gd['learning_rate'], gd['n_iterations'])
    plots.plot_initial_line(X, y_s, out['X_b'], out['theta0'], fig_dir)
    plots.plot_gradient_descent(X, y_s, out['X_b'], out['theta'], fig_dir)
    plots.plot_cost(out['history'], df_b['mse'].iloc[-1], gd['learning_rate'], fig_dir)

    summary = pd.concat([df_a, df_b], ignore_index=True)
    summary.to_csv(os.path.join(res_dir, 'summary.csv'), index=False)
    pd.DataFrame({'iteration': range(1, len(out['history']) + 1), 'mse': out['history']}).to_csv(
        os.path.join(res_dir, 'gradient_descent_history.csv'), index=False)
    print('\n=== Summary ===')
    print(summary.round(4).to_string(index=False))
    print(f'\nTables -> {res_dir}\nFigures -> {fig_dir}')


if __name__ == '__main__':
    main()
