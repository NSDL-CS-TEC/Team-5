"""KL term, reconstruction loss, the three KL strategies, and check_gaussian_kl."""


import math
import numpy as np
import torch
import torch.nn.functional as F

from config import CONFIG


def kl_per_dim(mu, logvar):
    return 0.5 * (mu.pow(2) + logvar.exp() - logvar - 1.0)


def kl_numpy(mu, logvar):
    mu = torch.as_tensor(mu, dtype=torch.float64)
    logvar = torch.as_tensor(logvar, dtype=torch.float64)
    return kl_per_dim(mu, logvar).sum().item()


# Use of check_gaussian_kl from DL.Appendix
def check_gaussian_kl(kl_fn, seed=0):
    rng = np.random.default_rng(seed)
    mu, logvar = np.array([0.5, -1.0, 0.0]), np.log(np.array([0.7, 1.3, 1.0]) ** 2)
    sd = np.exp(0.5 * logvar)
    z = mu + sd * rng.standard_normal((1_000_000, 3))
    log_q = (-0.5 * np.log(2 * np.pi) - 0.5 * logvar - (z - mu) ** 2 / (2 * sd ** 2)).sum(1)
    log_p = (-0.5 * np.log(2 * np.pi) - z ** 2 / 2).sum(1)
    assert np.isclose(float(kl_fn(mu, logvar)), (log_q - log_p).mean(), atol=2e-2), "KL differs from Monte Carlo"
    assert np.isclose(float(kl_fn(np.zeros(3), np.zeros(3))), 0.0, atol=1e-12), "KL(N(0,I)||N(0,I)) must be 0"
    return "gaussian KL: OK"


def recon_loss(logits_or_mean, x):
    if CONFIG["decoder"] == "bernoulli":
        return F.binary_cross_entropy_with_logits(logits_or_mean, x, reduction="none").flatten(1).sum(1)
    s = CONFIG["gaussian_dec_sigma"]
    nll = 0.5 * ((x - logits_or_mean) / s).pow(2) + math.log(s) + 0.5 * math.log(2 * math.pi)
    return nll.flatten(1).sum(1)


def beta_at(mode, epoch_float):
    if mode == "anneal":
        return min(1.0, epoch_float / CONFIG["anneal_epochs"])
    return 1.0


def vae_loss(model_out, x, mode, beta):
    out, mu, logvar = model_out
    rec = recon_loss(out, x)                       # (B,)
    kl_dim = kl_per_dim(mu, logvar)                # (B, D)
    if mode == "freebits":
        kl_term = torch.clamp(kl_dim.mean(0), min=CONFIG["free_bits_lambda"]).sum()
        loss = rec.mean() + kl_term
    else:
        loss = rec.mean() + beta * kl_dim.sum(1).mean()
    # kl_dim.mean(0) is the true KL (not clamped), so plots are honest for free bits too
    return loss, rec.mean().detach(), kl_dim.mean(0).detach()
