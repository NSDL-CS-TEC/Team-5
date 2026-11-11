"""SimCLR-style contrastive SSL on CIFAR-10 (CPU-friendly), with kNN and linear-probe evaluation.

Usage:
    python simclr.py --config configs/base.yaml                              # default run
    python simclr.py --config configs/base.yaml --set tau=0.5 run_name=tau0.5  # override any key

Every run writes results/<run_name>/{config.json, history.json, metrics.json} and appends one
row to results/summary.csv.
"""
import argparse, copy, csv, json, math, os, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml


# ----------------------------------------------------------------------------- config
def load_config(path, overrides):
    cfg = yaml.safe_load(open(path))
    for item in overrides or []:
        key, val = item.split('=', 1)
        cfg[key] = yaml.safe_load(val)          # parses ints, floats, bools, lists
    return cfg


# ----------------------------------------------------------------------------- data
CIFAR_MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
CIFAR_STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)


def load_cifar(data_dir):
    tr, te = np.load(Path(data_dir) / 'cifar10_train.npz'), np.load(Path(data_dir) / 'cifar10_test.npz')
    to_t = lambda x: torch.from_numpy(x).permute(0, 3, 1, 2).contiguous()   # uint8 N x 3 x 32 x 32
    return to_t(tr['X']), torch.from_numpy(tr['y']), to_t(te['X']), torch.from_numpy(te['y'])


def balanced_subset(y, n, seed):
    g = np.random.default_rng(seed)
    per = n // 10
    return np.sort(np.concatenate([g.choice(np.where(y.numpy() == c)[0], per, replace=False) for c in range(10)]))


# ----------------------------------------------------------------------------- augmentations (batched, torch only)
def random_resized_crop_flip(x, scale=(0.08, 1.0), ratio=(3 / 4, 4 / 3)):
    """Batched RandomResizedCrop + horizontal flip via one affine grid per image."""
    B = x.shape[0]
    area = torch.empty(B).uniform_(*scale)
    logr = torch.empty(B).uniform_(math.log(ratio[0]), math.log(ratio[1]))
    r = torch.exp(logr)
    w = torch.sqrt(area * r).clamp(max=1.0)          # crop width / image width
    h = torch.sqrt(area / r).clamp(max=1.0)
    cx = (torch.rand(B) * 2 - 1) * (1 - w)           # crop center in [-1, 1] coordinates
    cy = (torch.rand(B) * 2 - 1) * (1 - h)
    flip = torch.where(torch.rand(B) < 0.5, -1.0, 1.0)
    theta = torch.zeros(B, 2, 3)
    theta[:, 0, 0], theta[:, 0, 2] = w * flip, cx
    theta[:, 1, 1], theta[:, 1, 2] = h, cy
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grid, mode='bilinear', padding_mode='reflection', align_corners=False)


def gray(x):
    return (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])


def color_jitter(x, b=0.4, c=0.4, s=0.4, hue=0.1, p=0.8):
    B = x.shape[0]
    on = (torch.rand(B, 1, 1, 1) < p).float()
    u = lambda m: torch.empty(B, 1, 1, 1).uniform_(1 - m, 1 + m)
    y = x * u(b)                                                       # brightness
    m = gray(y).mean(dim=(2, 3), keepdim=True)
    y = (y - m) * u(c) + m                                             # contrast
    g = gray(y)
    y = (y - g) * u(s) + g                                             # saturation
    # hue: rotate chroma in YIQ space
    ang = torch.empty(B).uniform_(-hue, hue) * 2 * math.pi
    T = torch.tensor([[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]])
    Ti = torch.linalg.inv(T)
    yiq = torch.einsum('ij,bjhw->bihw', T, y)
    cos, sin = torch.cos(ang).view(B, 1, 1), torch.sin(ang).view(B, 1, 1)
    i2 = yiq[:, 1] * cos - yiq[:, 2] * sin
    q2 = yiq[:, 1] * sin + yiq[:, 2] * cos
    y = torch.einsum('ij,bjhw->bihw', Ti, torch.stack([yiq[:, 0], i2, q2], 1))
    y = y.clamp(0, 1)
    return on * y + (1 - on) * x


def random_grayscale(x, p=0.2):
    on = (torch.rand(x.shape[0], 1, 1, 1) < p).float()
    return on * gray(x).expand_as(x) + (1 - on) * x


def strong_augment(x_uint8, cfg):
    x = x_uint8.float() / 255.0
    x = random_resized_crop_flip(x, scale=tuple(cfg['crop_scale']))
    x = color_jitter(x, *cfg['jitter'], p=cfg['jitter_p'])
    x = random_grayscale(x, p=cfg['gray_p'])
    return (x - CIFAR_MEAN) / CIFAR_STD


def normalize(x_uint8):
    return (x_uint8.float() / 255.0 - CIFAR_MEAN) / CIFAR_STD


def near_duplicate(x_uint8, shift=2, noise=0.02):
    """A different 'instance' that is visually the same image: tiny shift + pixel noise."""
    B = x_uint8.shape[0]
    x = x_uint8.float() / 255.0
    dx, dy = torch.randint(-shift, shift + 1, (2,)).tolist()
    x = torch.roll(x, shifts=(dy, dx), dims=(2, 3))
    x = (x + noise * torch.randn_like(x)).clamp(0, 1)
    return (x * 255).round().to(torch.uint8)


# ----------------------------------------------------------------------------- model
class BasicBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False); self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False); self.b2 = nn.BatchNorm2d(cout)
        self.short = nn.Sequential()
        if stride != 1 or cin != cout:
            self.short = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        out = F.relu(self.b1(self.c1(x)))
        out = self.b2(self.c2(out))
        return F.relu(out + self.short(x))


class ResNetEncoder(nn.Module):
    """CIFAR-style ResNet: 3x3 stem (no max-pool), 3 stages, global average pooling."""
    def __init__(self, width=32, blocks=(1, 1, 1)):
        super().__init__()
        w = [width, 2 * width, 4 * width]
        self.stem = nn.Sequential(nn.Conv2d(3, w[0], 3, 1, 1, bias=False), nn.BatchNorm2d(w[0]), nn.ReLU())
        layers, cin = [], w[0]
        for i, (c, n) in enumerate(zip(w, blocks)):
            for j in range(n):
                layers.append(BasicBlock(cin, c, 2 if (i > 0 and j == 0) else 1)); cin = c
        self.layers = nn.Sequential(*layers)
        self.dim = cin

    def forward(self, x):
        return F.adaptive_avg_pool2d(self.layers(self.stem(x)), 1).flatten(1)


class SimCLR(nn.Module):
    def __init__(self, width, blocks, proj_dim):
        super().__init__()
        self.encoder = ResNetEncoder(width, blocks)
        d = self.encoder.dim
        self.head = nn.Sequential(nn.Linear(d, d), nn.BatchNorm1d(d), nn.ReLU(), nn.Linear(d, proj_dim))

    def forward(self, x):
        h = self.encoder(x)
        return h, self.head(h)


# ----------------------------------------------------------------------------- loss
def info_nce_from_logits(logits, targets):
    """Mean InfoNCE = cross-entropy of the positive among each row, computed with log-sum-exp.
    logits: (M, K) scores (already divided by tau); targets: (M,) column of the positive."""
    lse = torch.logsumexp(logits, dim=1)
    return (lse - logits.gather(1, targets.view(-1, 1)).squeeze(1)).mean()


def nt_xent(z, tau, fn_mask=None):
    """SimCLR NT-Xent for 2B projections z = [z_view1; z_view2].
    fn_mask (2B x 2B bool, optional): pairs to drop from the denominator (oracle false-negative removal).
    Returns loss and diagnostics computed from the softmax over each row."""
    n2 = z.shape[0]; B = n2 // 2
    z = F.normalize(z, dim=1)
    sim = z @ z.t() / tau
    drop = torch.eye(n2, dtype=torch.bool)
    if fn_mask is not None:
        drop = drop | fn_mask
    logits = sim.masked_fill(drop, float('-inf'))
    targets = torch.cat([torch.arange(B, n2), torch.arange(0, B)])
    loss = info_nce_from_logits(logits, targets)
    with torch.no_grad():
        p = torch.softmax(logits, dim=1)
        p_pos = p.gather(1, targets.view(-1, 1)).squeeze(1)
        neg = p.clone(); neg.scatter_(1, targets.view(-1, 1), 0.0)
        q = neg / neg.sum(1, keepdim=True).clamp_min(1e-12)                  # distribution over negatives
        ent = -(q * torch.log(q.clamp_min(1e-12))).sum(1)
        diag = dict(p_pos=p_pos.mean().item(),
                    eff_negatives=torch.exp(ent).mean().item(),             # exp(entropy): how many negatives get weight
                    n_negatives=float((~drop).sum(1).float().mean().item() - 1))
    return loss, diag


# ----------------------------------------------------------------------------- batches with planted false negatives
def make_batch_indices(perm, start, B, dup_frac, g):
    """B slots: B-k unique images, then k near-duplicates of k distinct images of the same batch.
    Returns image indices, (dup_slot, source_slot) pairs, and the new start position."""
    k = int(round(dup_frac * B))
    uniq = perm[start:start + B - k]
    src_slots = g.choice(len(uniq), size=k, replace=False) if k > 0 else np.array([], dtype=int)
    idx = np.concatenate([uniq, uniq[src_slots]])
    pairs = [(B - k + i, int(s)) for i, s in enumerate(src_slots)]
    return idx, pairs, start + B - k


def false_negative_mask(pairs, B):
    """2B x 2B mask of the cross-instance pairs that are really the same image (both views)."""
    m = torch.zeros(2 * B, 2 * B, dtype=torch.bool)
    for a, b in pairs:
        for i in (a, a + B):
            for j in (b, b + B):
                m[i, j] = m[j, i] = True
    return m


# ----------------------------------------------------------------------------- evaluation
@torch.no_grad()
def extract(encoder, X, bs=1000):
    encoder.eval()
    return torch.cat([encoder(normalize(X[i:i + bs])) for i in range(0, len(X), bs)])


@torch.no_grad()
def knn_accuracy(f_bank, y_bank, f_q, y_q, k=20, t=0.07):
    """Weighted cosine kNN (Wu et al., 2018): votes weighted by exp(sim / t)."""
    fb, fq = F.normalize(f_bank, dim=1), F.normalize(f_q, dim=1)
    correct = 0
    for i in range(0, len(fq), 1000):
        s = fq[i:i + 1000] @ fb.t()
        w, j = s.topk(k, dim=1)
        votes = torch.zeros(len(w), 10).scatter_add_(1, y_bank[j], torch.exp(w / t))
        correct += (votes.argmax(1) == y_q[i:i + 1000]).sum().item()
    return correct / len(fq)


def linear_probe(f_tr, y_tr, f_te, y_te, epochs=100, lr=1e-2, wd=5e-6):
    """Logistic regression on frozen, standardized features (full-batch Adam)."""
    mu, sd = f_tr.mean(0), f_tr.std(0) + 1e-6
    a, b = (f_tr - mu) / sd, (f_te - mu) / sd
    clf = nn.Linear(a.shape[1], 10)
    opt = torch.optim.Adam(clf.parameters(), lr=lr, weight_decay=wd)
    for _ in range(epochs):
        opt.zero_grad(); F.cross_entropy(clf(a), y_tr).backward(); opt.step()
    with torch.no_grad():
        return (clf(b).argmax(1) == y_te).float().mean().item()


@torch.no_grad()
def embedding_stats(model, X, cfg, n=2000):
    """Alignment / uniformity (Wang & Isola, 2020) on projections and effective rank of encoder features."""
    model.eval()
    x = X[:n]
    _, z1 = model(strong_augment(x, cfg)); _, z2 = model(strong_augment(x, cfg))
    z1, z2 = F.normalize(z1, dim=1), F.normalize(z2, dim=1)
    align = (z1 - z2).pow(2).sum(1).mean().item()
    unif = torch.log(torch.exp(-2 * torch.pdist(z1).pow(2)).mean()).item()
    h = model.encoder(normalize(x)); h = h - h.mean(0)
    sv = torch.linalg.svdvals(h); p = sv / sv.sum()
    erank = torch.exp(-(p * torch.log(p.clamp_min(1e-12))).sum()).item()
    return dict(alignment=align, uniformity=unif, effective_rank=erank, feature_dim=h.shape[1])


# ----------------------------------------------------------------------------- training
def grad_norm(params):
    return math.sqrt(sum(p.grad.pow(2).sum().item() for p in params if p.grad is not None))


def run(cfg):
    torch.manual_seed(cfg['seed']); np.random.seed(cfg['seed'])
    torch.set_num_threads(cfg.get('threads', os.cpu_count()))
    out = Path(cfg['out_dir']) / cfg['run_name']; out.mkdir(parents=True, exist_ok=True)
    json.dump(cfg, open(out / 'config.json', 'w'), indent=1)

    Xtr, ytr, Xte, yte = load_cifar(cfg['data_dir'])
    pre_idx = balanced_subset(ytr, cfg['n_pretrain'], cfg['seed'])          # unlabeled pretraining images
    eval_idx = balanced_subset(ytr, cfg['n_eval_train'], 12345)            # fixed labeled set for kNN bank / probe
    Xpre = Xtr[pre_idx]

    model = SimCLR(cfg['width'], tuple(cfg['blocks']), cfg['proj_dim'])
    B, dup = cfg['batch_size'], cfg['dup_frac']
    steps_per_epoch = len(Xpre) // B                                       # same compute for every dup_frac
    total_steps = steps_per_epoch * cfg['epochs']
    opt = torch.optim.Adam(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, cfg['warmup_steps'])) *
                                              0.5 * (1 + math.cos(math.pi * s / total_steps)))
    g = np.random.default_rng(cfg['seed'])
    history, t0, step = [], time.time(), 0
    enc_params = list(model.encoder.parameters())

    for epoch in range(cfg['epochs'] if cfg['train'] else 0):
        model.train()
        perm, start = g.permutation(len(Xpre)), 0
        acc = dict(loss=0., grad_norm=0., p_pos=0., eff_negatives=0., fn_mass=0.)
        for _ in range(steps_per_epoch):
            if start + B > len(perm):
                perm, start = g.permutation(len(Xpre)), 0
            idx, pairs, start = make_batch_indices(perm, start, B, dup, g)
            xb = Xpre[idx]
            if pairs:
                k = len(pairs); xb[B - k:] = near_duplicate(xb[B - k:])
            v1, v2 = strong_augment(xb, cfg), strong_augment(xb, cfg)
            _, z = model(torch.cat([v1, v2]))
            fn = false_negative_mask(pairs, B) if pairs else None
            loss, diag = nt_xent(z, cfg['tau'], fn if cfg['mask_false_negatives'] else None)
            opt.zero_grad(); loss.backward()
            gn = grad_norm(enc_params)
            opt.step(); sched.step(); step += 1
            if fn is not None:                                              # softmax mass landing on planted false negatives
                with torch.no_grad():
                    zz = F.normalize(z.detach(), dim=1); s = zz @ zz.t() / cfg['tau']
                    s = s.masked_fill(torch.eye(2 * B, dtype=torch.bool), float('-inf'))
                    acc['fn_mass'] += (torch.softmax(s, 1) * fn).sum(1).mean().item()
            acc['loss'] += loss.item(); acc['grad_norm'] += gn
            acc['p_pos'] += diag['p_pos']; acc['eff_negatives'] += diag['eff_negatives']
        rec = {k: v / steps_per_epoch for k, v in acc.items()}
        rec.update(epoch=epoch + 1, lr=sched.get_last_lr()[0], minutes=(time.time() - t0) / 60,
                   mi_bound=math.log(2 * B - 1) - rec['loss'])           # InfoNCE lower bound log(K) - L
        if cfg['knn_every'] and ((epoch + 1) % cfg['knn_every'] == 0 or epoch + 1 == cfg['epochs']):
            fb, fq = extract(model.encoder, Xtr[eval_idx]), extract(model.encoder, Xte)
            rec['knn'] = knn_accuracy(fb, ytr[eval_idx], fq, yte, cfg['knn_k'])
        history.append(rec)
        print(f"[{cfg['run_name']}] ep {epoch + 1:3d} loss {rec['loss']:.3f} |g| {rec['grad_norm']:.3f} "
              f"p_pos {rec['p_pos']:.3f} effneg {rec['eff_negatives']:.0f} "
              + (f"knn {rec['knn']:.3f} " if 'knn' in rec else '') + f"{rec['minutes']:.1f}m", flush=True)

    fb, fq = extract(model.encoder, Xtr[eval_idx]), extract(model.encoder, Xte)
    metrics = dict(run_name=cfg['run_name'], tau=cfg['tau'], batch_size=B, dup_frac=dup,
                   mask_false_negatives=cfg['mask_false_negatives'], seed=cfg['seed'], epochs=cfg['epochs'],
                   steps=step, knn=knn_accuracy(fb, ytr[eval_idx], fq, yte, cfg['knn_k']),
                   linear=linear_probe(fb, ytr[eval_idx], fq, yte), minutes=(time.time() - t0) / 60,
                   final_loss=history[-1]['loss'] if history else None,
                   grad_norm_last=history[-1]['grad_norm'] if history else None,
                   eff_negatives_last=history[-1]['eff_negatives'] if history else None,
                   fn_mass_last=history[-1]['fn_mass'] if history else None,
                   **embedding_stats(model, Xte, cfg))
    json.dump(history, open(out / 'history.json', 'w'), indent=1)
    json.dump(metrics, open(out / 'metrics.json', 'w'), indent=1)
    summ = Path(cfg['out_dir']) / 'summary.csv'
    new = not summ.exists()
    with open(summ, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(metrics)); new and w.writeheader(); w.writerow(metrics)
    print(json.dumps(metrics), flush=True)
    return metrics


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/base.yaml')
    ap.add_argument('--set', nargs='*', default=[], help='key=value overrides')
    args = ap.parse_args()
    run(load_config(args.config, args.set))
