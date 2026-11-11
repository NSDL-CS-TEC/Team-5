"""Framework-independent self-checks for the course assignments (NumPy only).
Wrap your PyTorch/JAX function so it accepts and returns NumPy arrays, then call the check."""
import numpy as np

def check_gaussian_kl(kl_fn, seed=0):
    """kl_fn(mu, logvar) -> scalar KL( N(mu, diag(exp(logvar))) || N(0, I) ), summed over dimensions."""
    rng = np.random.default_rng(seed)
    mu, logvar = np.array([0.5, -1.0, 0.0]), np.log(np.array([0.7, 1.3, 1.0]) ** 2)
    sd = np.exp(0.5 * logvar)
    z = mu + sd * rng.standard_normal((1_000_000, 3))
    log_q = (-0.5 * np.log(2 * np.pi) - 0.5 * logvar - (z - mu) ** 2 / (2 * sd ** 2)).sum(1)
    log_p = (-0.5 * np.log(2 * np.pi) - z ** 2 / 2).sum(1)
    assert np.isclose(float(kl_fn(mu, logvar)), (log_q - log_p).mean(), atol=2e-2), "KL differs from Monte Carlo"
    assert np.isclose(float(kl_fn(np.zeros(3), np.zeros(3))), 0.0, atol=1e-12), "KL(N(0,I)||N(0,I)) must be 0"
    return "gaussian KL: OK"

def check_causal_attention(attn_fn, d=8, T=6, seed=0):
    """attn_fn(X) -> outputs, single-head causal self-attention with fixed weights (shape T x d)."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((T, d)); X2 = X.copy(); X2[T // 2:] = rng.standard_normal((T - T // 2, d))
    a, b = attn_fn(X), attn_fn(X2)
    assert np.allclose(a[:T // 2], b[:T // 2]), "future tokens change earlier outputs: the mask leaks"
    assert not np.allclose(a[T // 2:], b[T // 2:]), "later outputs ignore their own inputs: check the mask direction"
    return "causal mask: OK"

def check_forward_noising(q_sample_fn, alpha_bar, seed=0):
    """q_sample_fn(x0, t, eps) -> x_t for a schedule given as the array alpha_bar[t]."""
    rng = np.random.default_rng(seed)
    x0 = np.full(200_000, 0.8); eps = rng.standard_normal(200_000)
    for t in (0, len(alpha_bar) // 2, len(alpha_bar) - 1):
        xt = q_sample_fn(x0, t, eps)
        assert np.isclose(xt.mean(), np.sqrt(alpha_bar[t]) * 0.8, atol=1e-2), f"mean wrong at t={t}"
        assert np.isclose(xt.var(), 1 - alpha_bar[t], atol=1e-2), f"variance wrong at t={t}"
    return "forward noising: OK"

def check_ddpm_posterior(coef_fn, betas):
    """coef_fn(t, betas) -> (c0, ct, var) with mean = c0*x0 + ct*x_t, for t>=1 (0-indexed schedule)."""
    alphas = 1 - betas; ab = np.cumprod(alphas)
    for t in (1, 5, len(betas) - 1):
        # exact linear-Gaussian conditioning of x_{t-1} given x_t and x_0 (1-D)
        v1 = 1 - ab[t - 1]; prec = 1 / v1 + alphas[t] / betas[t]; var = 1 / prec
        c0_true = var * np.sqrt(ab[t - 1]) / v1; ct_true = var * np.sqrt(alphas[t]) / betas[t]
        c0, ct, v = coef_fn(t, betas)
        assert np.allclose([c0, ct, v], [c0_true, ct_true, var], rtol=1e-6), f"posterior coefficients wrong at t={t}"
    return "DDPM posterior: OK"

def check_infonce(loss_fn):
    """loss_fn(logits) -> mean InfoNCE for an N x N logit matrix with positives on the diagonal."""
    N = 16
    assert np.isclose(loss_fn(np.zeros((N, N))), np.log(N)), "uniform logits must give log N"
    assert loss_fn(10 * np.eye(N)) < 1e-3, "perfectly aligned logits should give ~0 loss"
    L = np.random.default_rng(0).standard_normal((N, N))
    assert np.isclose(loss_fn(L), loss_fn(L + 3.0 * np.ones((N, 1)))), "loss must ignore a constant shift in each row"
    assert loss_fn(L + 5 * np.eye(N)) < loss_fn(L), "increasing positive logits must lower the loss"
    return "InfoNCE: OK"
