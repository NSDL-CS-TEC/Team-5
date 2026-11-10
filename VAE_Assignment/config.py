
"""
Complete configuration parameters with libraries

Also, dataset used from MNIST, full clothes
"""


import json, random
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
RECON_DIR = OUT_DIR / "reconstructions"
SAMPLES_DIR = OUT_DIR / "random_samples"
PLOTS_DIR = OUT_DIR / "plots"

CONFIG = {
    "seed": 0,
    "dataset": "FashionMNIST",   # or "MNIST"
    "batch_size": 128,
    "epochs": 20,
    "lr": 1e-3,
    "latent_dim": 32,
    "base_channels": 32,
    "decoder": "bernoulli",      # "bernoulli" (images binarised) or "gaussian"
    "gaussian_dec_sigma": 0.1,   # fixed decoder std, only used if decoder == "gaussian"
    "anneal_epochs": 8,          # beta goes 0 -> 1 over this many epochs
    "free_bits_lambda": 0.5,     # minimum nats per latent dimension (batch average)
    "active_threshold": 0.01,    # a dimension is 'active' if its KL > this (nats)
}

device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def make_dirs():
    for d in (DATA_DIR, RECON_DIR, SAMPLES_DIR, PLOTS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def save_config():
    make_dirs()
    with open(ROOT / "config.json", "w") as f:
        json.dump(CONFIG, f, indent=2)
