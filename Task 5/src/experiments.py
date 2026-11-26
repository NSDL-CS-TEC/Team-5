"""Part (a): the three optimizers with a constant learning rate. Part (b): each optimizer with the
exponential and step schedules; the constant-lr runs of part (a) are reused as the baseline, so
3 optimizers x 3 schedules = 9 runs."""
import numpy as np
import pandas as pd

from .optim_sched import OPT_NAMES, schedules
from .training import summary_row, train_model


def _train_kwargs(cfg):
    t = cfg['training']
    return dict(learning_rate0=t['lr'], n_epochs=t['epochs'], batch_size=t['batch_size'], seed=t['seed'],
                n_hidden=cfg['model']['n_hidden'], verbose=cfg['output']['verbose'],
                opt_kwargs=dict(beta=t['momentum_beta'], betas=t['adam_betas'], eps=t['adam_eps']))


def run_optimizers(data, cfg):
    histories, rows = {}, []
    for name in cfg['experiments']['optimizers']:
        print(f"\n===== {OPT_NAMES[name]} (lr = {cfg['training']['lr']}) =====")
        _, hist = train_model(name, data, **_train_kwargs(cfg))
        histories[name] = hist
        rows.append(summary_row(hist, optimizer=OPT_NAMES[name]))
    return pd.DataFrame(rows), histories


def run_schedulers(data, cfg, opt_histories):
    optimizers = cfg['experiments']['optimizers']
    sched = schedules(cfg['experiments']['schedulers'])
    histories = {(name, 'constant'): opt_histories[name] for name in optimizers}
    for s in ['exponential', 'step']:
        for name in optimizers:
            print(f"\n===== {OPT_NAMES[name]} + {s} =====")
            _, hist = train_model(name, data, **_train_kwargs(cfg), **sched[s])
            histories[(name, s)] = hist
    rows = [summary_row(histories[(name, s)], optimizer=OPT_NAMES[name], scheduler=s)
            for name in optimizers for s in sched]
    return pd.DataFrame(rows), histories


def long_history(histories):
    """Per-epoch histories of every run in one table."""
    frames = []
    for (name, s), h in histories.items():
        df = pd.DataFrame(h)
        df.insert(0, 'epoch', np.arange(1, len(df) + 1))
        df.insert(0, 'scheduler', s)
        df.insert(0, 'optimizer', OPT_NAMES[name])
        frames.append(df)
    return pd.concat(frames, ignore_index=True)
