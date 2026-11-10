"""Train the three variants (baseline, KL annealing, free bits):

Run from this folder:
    python train.py                      # all three modes / settings from config.py
    python train.py --epochs 5           # quick test
    python train.py --modes baseline     # one mode only
"""
import argparse

import numpy as np
import torch

from config import CONFIG, device, save_config, set_seed
from dataset import get_loaders, prep
from diagnostics import (evaluate, save_curves, save_kl_plots, save_reconstructions,
                         save_samples, save_summary)
from losses import beta_at, check_gaussian_kl, kl_numpy, vae_loss
from model import ConvVAE


def train(mode, train_loader, test_loader):
    set_seed(CONFIG["seed"])
    model = ConvVAE(CONFIG["latent_dim"], CONFIG["base_channels"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=CONFIG["lr"])
    hist = {"rec": [], "kl_total": [], "kl_dim": [], "n_active": [], "beta": []}
    steps = len(train_loader)
    for ep in range(CONFIG["epochs"]):
        model.train()
        for i, (x, _) in enumerate(train_loader):
            x = prep(x)
            beta = beta_at(mode, ep + i / steps)
            loss, _, _ = vae_loss(model(x), x, mode, beta)
            opt.zero_grad(); loss.backward(); opt.step()
        rec, kl_dim = evaluate(model, test_loader)
        hist["rec"].append(rec)
        hist["kl_total"].append(float(kl_dim.sum()))
        hist["kl_dim"].append(kl_dim)
        hist["n_active"].append(int((kl_dim > CONFIG["active_threshold"]).sum()))
        hist["beta"].append(beta)
        print(f"[{mode:8s}] ep {ep + 1:2d} | rec {rec:7.2f} | KL {kl_dim.sum():6.2f} | "
              f"active {hist['n_active'][-1]:2d}/{CONFIG['latent_dim']} | beta {beta:.2f}")
    hist["kl_dim"] = np.array(hist["kl_dim"])      # (epochs, D)
    return model, hist


def main(modes=("baseline", "anneal", "freebits"), show=False):
    save_config()
    print(check_gaussian_kl(kl_numpy))             
    print("device:", device)
    train_loader, test_loader = get_loaders()
    runs = {m: train(m, train_loader, test_loader) for m in modes}
    for mode, (model, _) in runs.items():
        save_reconstructions(model, test_loader, mode, show=show)
        save_samples(model, mode, show=show)
    save_kl_plots(runs, show=show)
    save_curves(runs, show=show)
    save_summary(runs)
    return runs


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--modes", nargs="+", default=["baseline", "anneal", "freebits"],
                   choices=["baseline", "anneal", "freebits"])
    args, _ = p.parse_known_args()
    if args.epochs is not None:
        CONFIG["epochs"] = args.epochs
    main(modes=tuple(args.modes))
