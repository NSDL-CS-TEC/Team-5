"""Toy DDPM / DDIM on a 2D mixture of Gaussians"""
import math
import numpy as np
import torch
import torch.nn as nn

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def mode_centers(n_modes=8, radius=2.0):
    ang = 2 * np.pi * np.arange(n_modes) / n_modes
    return np.stack([radius * np.cos(ang), radius * np.sin(ang)], axis=1).astype(np.float32)


def make_dataset(n, n_modes=8, radius=2.0, std=0.15, seed=0):
    rng = np.random.default_rng(seed)
    centers = mode_centers(n_modes, radius)
    idx = rng.integers(0, n_modes, size=n)
    x = centers[idx] + std * rng.standard_normal((n, 2)).astype(np.float32)
    return torch.tensor(x, dtype=torch.float32)


class Schedule:

    def __init__(self, T=1000, beta_start=1e-4, beta_end=0.02, device=DEVICE):
        self.T = T
        self.betas = torch.linspace(beta_start, beta_end, T, device=device)
        self.alphas = 1.0 - self.betas
        self.abar = torch.cumprod(self.alphas, dim=0)  # abar[t] = prod_{s<=t} alpha_s

    def q_sample(self, x0, t, eps):
        a = self.abar[t].unsqueeze(-1)
        return a.sqrt() * x0 + (1 - a).sqrt() * eps


class TimeEmbedding(nn.Module):

    def __init__(self, dim=32):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
        args = t.float().unsqueeze(-1) * freqs
        return torch.cat([args.sin(), args.cos()], dim=-1)


class MLPDenoiser(nn.Module):

    def __init__(self, hidden=128, n_layers=3, t_dim=32):
        super().__init__()
        self.temb = TimeEmbedding(t_dim)
        layers, d = [], 2 + t_dim
        for _ in range(n_layers):
            layers += [nn.Linear(d, hidden), nn.SiLU()]
            d = hidden
        layers.append(nn.Linear(d, 2))
        self.net = nn.Sequential(*layers)

    def forward(self, x, t):
        return self.net(torch.cat([x, self.temb(t)], dim=-1))


def train(model, sched, data, steps=8000, batch=512, lr=2e-3, log_every=500):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    lr_sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    data = data.to(DEVICE)
    losses = []
    for it in range(1, steps + 1):
        x0 = data[torch.randint(0, len(data), (batch,), device=DEVICE)]
        t = torch.randint(0, sched.T, (batch,), device=DEVICE)
        eps = torch.randn_like(x0)
        loss = ((model(sched.q_sample(x0, t, eps), t) - eps) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        lr_sched.step()
        losses.append(loss.item())
        if it % log_every == 0:
            print(f"step {it:5d}  loss {np.mean(losses[-log_every:]):.4f}")
    return losses


def make_timesteps(T, n_steps):
    ts = np.linspace(0, T - 1, n_steps).round().astype(int)
    return np.unique(ts)


def _pairs(sched, n_steps):
    ts = make_timesteps(sched.T, n_steps)
    abar = sched.abar
    for i in range(len(ts) - 1, -1, -1):
        t = int(ts[i])
        a_t = abar[t]
        a_prev = abar[int(ts[i - 1])] if i > 0 else torch.tensor(1.0, device=abar.device)
        yield t, a_t, a_prev


@torch.no_grad()
def ddpm_sample(model, sched, n, n_steps, seed=0):

    g = torch.Generator(device=DEVICE).manual_seed(seed)
    x = torch.randn(n, 2, device=DEVICE, generator=g)
    for t, a_t, a_prev in _pairs(sched, n_steps):
        eps = model(x, torch.full((n,), t, device=DEVICE))
        x0 = (x - (1 - a_t).sqrt() * eps) / a_t.sqrt()
        alpha = a_t / a_prev                      # effective alpha for this jump
        beta = 1 - alpha
        mean = (a_prev.sqrt() * beta / (1 - a_t)) * x0 + (alpha.sqrt() * (1 - a_prev) / (1 - a_t)) * x
        var = beta * (1 - a_prev) / (1 - a_t)     # posterior variance (0 at the last step)
        x = mean + var.sqrt() * torch.randn(x.shape, device=DEVICE, generator=g)
    return x.cpu()


@torch.no_grad()
def ddim_sample(model, sched, n, n_steps, eta=0.0, seed=0):
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    x = torch.randn(n, 2, device=DEVICE, generator=g)
    for t, a_t, a_prev in _pairs(sched, n_steps):
        eps = model(x, torch.full((n,), t, device=DEVICE))
        x0 = (x - (1 - a_t).sqrt() * eps) / a_t.sqrt()
        sigma = eta * ((1 - a_prev) / (1 - a_t)).sqrt() * (1 - a_t / a_prev).sqrt()
        dir_xt = (1 - a_prev - sigma ** 2).clamp(min=0).sqrt() * eps
        x = a_prev.sqrt() * x0 + dir_xt
        if eta > 0:
            x = x + sigma * torch.randn(x.shape, device=DEVICE, generator=g)
    return x.cpu()


def _assign(x, centers):
    d = torch.cdist(x, torch.tensor(centers))
    return d.min(dim=1)


def quality_diversity(x, centers, std=0.15, k=3.0):
    dist, idx = _assign(x, centers)
    inside = dist < k * std
    quality = inside.float().mean().item() * 100
    hist = torch.bincount(idx[inside], minlength=len(centers)).float()
    frac = hist / hist.sum().clamp(min=1)
    coverage = int((frac >= 0.01).sum())
    p = frac[frac > 0]
    balance = float(-(p * p.log()).sum() / math.log(len(centers)))
    return quality, coverage, balance


def sliced_wasserstein(x, y, n_proj=200, seed=0):
    g = torch.Generator().manual_seed(seed)
    d = torch.randn(n_proj, 2, generator=g)
    d = d / d.norm(dim=1, keepdim=True)
    px, _ = (x @ d.T).sort(dim=0)
    py, _ = (y @ d.T).sort(dim=0)
    m = min(len(px), len(py))
    return (px[:m] - py[:m]).abs().mean().item()
