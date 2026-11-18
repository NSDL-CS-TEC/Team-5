"""Multi-head self-attention from scratch, using only numpy"""
import math

import numpy as np

DTYPE = np.float32


# Building blocks
class Linear:

    def __init__(self, d_in, d_out, rng, bias=True):
        self.W = (rng.standard_normal((d_in, d_out)) / math.sqrt(d_in)).astype(DTYPE)
        self.b = np.zeros(d_out, dtype=DTYPE) if bias else None

    def __call__(self, x):
        y = x @ self.W
        return y if self.b is None else y + self.b


def softmax_(x):
    x -= x.max(axis=-1, keepdims=True)
    np.exp(x, out=x)
    x /= x.sum(axis=-1, keepdims=True)
    return x


# Masks
def causal_mask(T):
    return np.tril(np.ones((T, T), dtype=bool))


def local_mask(T, window, causal=False):
    i = np.arange(T)[:, None]
    j = np.arange(T)[None, :]
    allowed = np.abs(i - j) <= window
    if causal:
        allowed &= j <= i
    return allowed


# Core attention math
def scaled_dot_product_attention(q, k, v, mask=None):
    scores = np.matmul(q, k.swapaxes(-1, -2))                 # (B, H, T, T)
    scores *= DTYPE(1.0 / math.sqrt(q.shape[-1]))
    if mask is not None:
        np.copyto(scores, -np.inf, where=~mask)
    weights = softmax_(scores)                                
    return np.matmul(weights, v), weights


# Dense multi-head self-attention
class MultiHeadSelfAttention:
    def __init__(self, d_model, n_heads, seed=0):
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.d_model, self.n_heads, self.d_head = d_model, n_heads, d_model // n_heads
        rng = np.random.default_rng(seed)
        self.q_proj, self.k_proj, self.v_proj, self.out_proj = (Linear(d_model, d_model, rng) for _ in range(4))

    def load_params_from(self, other):
        for name in ("q_proj", "k_proj", "v_proj", "out_proj"):
            src, dst = getattr(other, name), getattr(self, name)
            dst.W, dst.b = src.W.copy(), src.b.copy()

    def _split(self, x):   # (B, T, D) -> (B, H, T, d_head)
        B, T, _ = x.shape
        return x.reshape(B, T, self.n_heads, self.d_head).transpose(0, 2, 1, 3)

    def _merge(self, x):   # (B, H, T, d_head) -> (B, T, D)
        B, H, T, _ = x.shape
        return x.transpose(0, 2, 1, 3).reshape(B, T, self.d_model)

    def __call__(self, x, mask=None, causal=False, need_weights=False):
        T = x.shape[1]
        q, k, v = (self._split(p(x)) for p in (self.q_proj, self.k_proj, self.v_proj))
        if causal:
            cm = causal_mask(T)
            mask = cm if mask is None else (mask & cm)
        out, weights = scaled_dot_product_attention(q, k, v, mask)
        out = self.out_proj(self._merge(out))
        return (out, weights) if need_weights else out


# Sparse (local window) multi-head self-attention
class LocalWindowSelfAttention(MultiHeadSelfAttention):

    def __init__(self, d_model, n_heads, window, causal=False, seed=0):
        super().__init__(d_model, n_heads, seed)
        self.window, self.causal = window, causal

    def __call__(self, x, mask=None, causal=None, need_weights=False):
        if mask is not None:
            raise ValueError("LocalWindowSelfAttention does not take an explicit mask")
        causal = self.causal if causal is None else causal
        B, T, _ = x.shape
        w, H, dh = self.window, self.n_heads, self.d_head
        nb = -(-T // w)                       
        Tp = nb * w                           
        q, k, v = (self._split(p(x)) for p in (self.q_proj, self.k_proj, self.v_proj))

        q = np.pad(q, ((0, 0), (0, 0), (0, Tp - T), (0, 0))).reshape(B, H, nb, w, dh)

        def three_blocks(t):                 
            t = np.pad(t, ((0, 0), (0, 0), (w, Tp - T + w), (0, 0))).reshape(B, H, nb + 2, w, dh)
            return np.concatenate([t[:, :, 0:nb], t[:, :, 1:nb + 1], t[:, :, 2:nb + 2]], axis=3)

        k3, v3 = three_blocks(k), three_blocks(v)                 # (B, H, nb, 3w, dh)
        scores = np.matmul(q, k3.swapaxes(-1, -2))                # (B, H, nb, w, 3w)
        scores *= DTYPE(1.0 / math.sqrt(dh))

        b = np.arange(nb)[:, None, None]
        r = np.arange(w)[None, :, None]
        m = np.arange(3 * w)[None, None, :]
        key_pos = (b - 1) * w + m                                
        offset = key_pos - (b * w + r)                            
        valid = (np.abs(offset) <= w) & (key_pos >= 0) & (key_pos < T)
        if causal:
            valid &= offset <= 0
        valid |= ~valid.any(axis=-1, keepdims=True)               
        np.copyto(scores, -np.inf, where=~valid)
        weights = softmax_(scores)
        out = np.matmul(weights, v3).reshape(B, H, Tp, dh)[:, :, :T]
        out = self.out_proj(self._merge(out))
        if not need_weights:
            return out
        rr = np.arange(w)[:, None]
        idx = rr + np.arange(2 * w + 1)[None, :]                  # m = r + k
        banded = weights[:, :, :, rr, idx].reshape(B, H, Tp, 2 * w + 1)[:, :, :T]
        return out, banded


def banded_to_dense(weights, window):
    B, H, T, W = weights.shape
    dense = np.zeros((B, H, T, T), dtype=weights.dtype)
    for k in range(W):
        off = k - window
        lo, hi = max(0, -off), min(T, T - off)
        if lo >= hi:                      
            continue
        i = np.arange(lo, hi)
        dense[:, :, i, i + off] = weights[:, :, i, k]
    return dense
