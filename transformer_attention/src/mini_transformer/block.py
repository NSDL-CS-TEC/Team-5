"""Pre-LayerNorm transformer block and a small encoder stack numpy only"""
import numpy as np

from .attention import DTYPE, Linear, MultiHeadSelfAttention, LocalWindowSelfAttention


class LayerNorm:
    def __init__(self, d, eps=1e-5):
        self.gamma, self.beta, self.eps = np.ones(d, DTYPE), np.zeros(d, DTYPE), eps

    def __call__(self, x):
        mean = x.mean(axis=-1, keepdims=True)
        var = x.var(axis=-1, keepdims=True)
        return (x - mean) / np.sqrt(var + self.eps) * self.gamma + self.beta


def gelu(x):
    return 0.5 * x * (1.0 + np.tanh(0.7978845608 * (x + 0.044715 * x ** 3)))


class FeedForward:
    def __init__(self, d_model, d_ff, rng):
        self.fc1, self.fc2 = Linear(d_model, d_ff, rng), Linear(d_ff, d_model, rng)

    def __call__(self, x):
        return self.fc2(gelu(self.fc1(x)))


class PreLNBlock:

    def __init__(self, d_model, n_heads, d_ff, attn=None, seed=0):
        rng = np.random.default_rng(seed + 1)
        self.ln1, self.ln2 = LayerNorm(d_model), LayerNorm(d_model)
        self.attn = attn if attn is not None else MultiHeadSelfAttention(d_model, n_heads, seed)
        self.ff = FeedForward(d_model, d_ff, rng)

    def __call__(self, x, mask=None, causal=False, need_weights=False):
        a = self.attn(self.ln1(x), mask=mask, causal=causal, need_weights=need_weights)
        a, w = a if need_weights else (a, None)
        x = x + a
        x = x + self.ff(self.ln2(x))
        return (x, w) if need_weights else x


class TransformerEncoder:

    def __init__(self, n_layers, d_model, n_heads, d_ff, attention="dense",
                 window=None, local_causal=False, seed=0):
        assert attention in ("dense", "local")

        def make_attn(s):
            if attention == "dense":
                return MultiHeadSelfAttention(d_model, n_heads, s)
            return LocalWindowSelfAttention(d_model, n_heads, window, causal=local_causal, seed=s)

        self.layers = [PreLNBlock(d_model, n_heads, d_ff, attn=make_attn(seed + 10 * i), seed=seed + 10 * i)
                       for i in range(n_layers)]
        self.final_ln = LayerNorm(d_model)

    def __call__(self, x, mask=None, causal=False, need_weights=False):
        all_w = []
        for layer in self.layers:
            if need_weights:
                x, w = layer(x, mask, causal, need_weights=True)
                all_w.append(w)
            else:
                x = layer(x, mask, causal)
        x = self.final_ln(x)
        return (x, all_w) if need_weights else x
