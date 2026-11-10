"""evaluation and every plot: reconstructions, random samples, KL per dimension, curves, summary."""


import json
import matplotlib.pyplot as plt
import numpy as np
import torch

from config import CONFIG, PLOTS_DIR, RECON_DIR, SAMPLES_DIR, device
from dataset import prep
from losses import kl_per_dim, recon_loss


def _finish(fig, path, show):
    fig.savefig(path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


@torch.no_grad()
def evaluate(model, test_loader):
    model.eval()
    rec_sum, kl_sum, n = 0.0, torch.zeros(CONFIG["latent_dim"], device=device), 0
    for x, _ in test_loader:
        x = prep(x)
        out, mu, logvar = model(x)
        rec_sum += recon_loss(out, x).sum().item()
        kl_sum += kl_per_dim(mu, logvar).sum(0)
        n += x.size(0)
    return rec_sum / n, (kl_sum / n).cpu().numpy()


@torch.no_grad()
def save_reconstructions(model, test_loader, mode, n=10, show=False):
    model.eval()
    x, _ = next(iter(test_loader))
    x = prep(x[:n])
    out, _, _ = model(x)
    rec = torch.sigmoid(out) if CONFIG["decoder"] == "bernoulli" else out.clamp(0, 1)
    fig, ax = plt.subplots(2, n, figsize=(1.2 * n, 2.6))
    for i in range(n):
        ax[0, i].imshow(x[i, 0].cpu(), cmap="gray"); ax[1, i].imshow(rec[i, 0].cpu(), cmap="gray")
        ax[0, i].axis("off"); ax[1, i].axis("off")
    ax[0, 0].set_title("input", fontsize=8, loc="left")
    ax[1, 0].set_title("reconstruction", fontsize=8, loc="left")
    fig.suptitle(f"Reconstructions: {mode}")
    _finish(fig, RECON_DIR / f"{mode}.png", show)


@torch.no_grad()
def save_samples(model, mode, n=8, show=False):
    model.eval()
    z = torch.randn(n * n, CONFIG["latent_dim"], device=device)      # z ~ p(z) = N(0, I)
    out = model.decode(z)
    img = torch.sigmoid(out) if CONFIG["decoder"] == "bernoulli" else out.clamp(0, 1)
    grid = img[:, 0].cpu().reshape(n, n, 28, 28).permute(0, 2, 1, 3).reshape(n * 28, n * 28)
    fig = plt.figure(figsize=(5, 5))
    plt.imshow(grid, cmap="gray"); plt.axis("off"); plt.title(f"Random samples z ~ N(0,I): {mode}")
    _finish(fig, SAMPLES_DIR / f"{mode}.png", show)


def save_kl_plots(runs, show=False):
    """Top row: KL per dim over epochs (heatmap). Bottom row: final KL per dim (bars)."""
    D = CONFIG["latent_dim"]
    fig, axes = plt.subplots(2, len(runs), figsize=(5 * len(runs), 7), squeeze=False)
    for k, (mode, (_, hist)) in enumerate(runs.items()):
        im = axes[0, k].imshow(hist["kl_dim"].T, aspect="auto", origin="lower", cmap="viridis")
        axes[0, k].set_title(f"KL per dim over epochs: {mode}")
        axes[0, k].set_xlabel("epoch"); axes[0, k].set_ylabel("latent dim")
        plt.colorbar(im, ax=axes[0, k], label="nats")
        axes[1, k].bar(range(D), hist["kl_dim"][-1])
        axes[1, k].axhline(CONFIG["active_threshold"], color="red", ls="--", lw=1, label="active threshold")
        axes[1, k].set_title(f"Final KL per dim: {mode}  (active: {hist['n_active'][-1]}/{D})")
        axes[1, k].set_xlabel("latent dim"); axes[1, k].set_ylabel("nats")
    axes[1, 0].legend()
    fig.tight_layout()
    _finish(fig, PLOTS_DIR / "kl_per_dimension.png", show)


def save_curves(runs, show=False):
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    for mode, (_, hist) in runs.items():
        axes[0].plot(hist["rec"], label=mode)
        axes[1].plot(hist["kl_total"], label=mode)
        axes[2].plot(hist["n_active"], label=mode)
    axes[0].set_title("Test reconstruction loss (nats)")
    axes[1].set_title("Test total KL (nats)")
    axes[2].set_title("Active latent dimensions")
    for a in axes:
        a.set_xlabel("epoch"); a.legend()
    fig.tight_layout()
    _finish(fig, PLOTS_DIR / "training_curves.png", show)


def save_summary(runs):
    D = CONFIG["latent_dim"]
    print(f"{'mode':10s} {'recon':>8s} {'total KL':>9s} {'active':>8s}")
    summary = {}
    for mode, (_, hist) in runs.items():
        print(f"{mode:10s} {hist['rec'][-1]:8.2f} {hist['kl_total'][-1]:9.2f} {hist['n_active'][-1]:>5d}/{D}")
        summary[mode] = {
            "recon": float(hist["rec"][-1]),
            "kl_total": float(hist["kl_total"][-1]),
            "n_active": int(hist["n_active"][-1]),
            "kl_per_dim": [float(v) for v in hist["kl_dim"][-1]],
        }
    with open(PLOTS_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    return summary
