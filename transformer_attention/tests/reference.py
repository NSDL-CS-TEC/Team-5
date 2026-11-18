"""Slow, obviously-correct attention written with plain Python loops.
It shares no code with the vectorised implementation, so it works as an independent oracle."""
import math
import numpy as np


def naive_attention(x, attn, allowed=None):
    """x: (B,T,D). allowed: (T,T) bool or None. Uses the weights stored in `attn`.
    Returns (output (B,T,D), weights (B,H,T,T))."""
    B, T, D = x.shape
    H, dh = attn.n_heads, attn.d_head
    q, k, v = (p(x).astype(np.float64) for p in (attn.q_proj, attn.k_proj, attn.v_proj))
    heads_out = np.zeros((B, T, D))
    weights = np.zeros((B, H, T, T))
    for b in range(B):
        for h in range(H):
            sl = slice(h * dh, (h + 1) * dh)
            for i in range(T):
                js = [j for j in range(T) if allowed is None or allowed[i, j]]
                s = np.array([q[b, i, sl] @ k[b, j, sl] / math.sqrt(dh) for j in js])
                e = np.exp(s - s.max())
                p = e / e.sum()
                for pj, j in zip(p, js):
                    weights[b, h, i, j] = pj
                    heads_out[b, i, sl] += pj * v[b, j, sl]
    return attn.out_proj(heads_out.astype(np.float32)), weights
