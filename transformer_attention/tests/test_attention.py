import numpy as np
import pytest

from mini_transformer import (MultiHeadSelfAttention, LocalWindowSelfAttention, causal_mask,
                              local_mask, banded_to_dense, softmax_)
from reference import naive_attention

B, T, D, H = 2, 24, 32, 4
rng = np.random.default_rng(0)


def rand(*shape):
    return rng.standard_normal(shape).astype(np.float32)


# ---- 0. small pieces ---------------------------------------------------------- #
def test_softmax_stable_and_normalised():
    x = np.array([[1000.0, 1001.0, 999.0], [-1000.0, 0.0, 0.0]], dtype=np.float32)
    p = softmax_(x.copy())
    assert np.isfinite(p).all() and np.allclose(p.sum(-1), 1, atol=1e-6)


# ---- 1. correctness against the naive oracle ----------------------------------- #
@pytest.mark.parametrize("name", ["full", "causal", "band"])
def test_dense_matches_naive_loops(name):
    attn = MultiHeadSelfAttention(D, H)
    allowed = {"full": None, "causal": causal_mask(T), "band": local_mask(T, 3)}[name]
    x = rand(B, T, D)
    y, w = attn(x, mask=allowed, need_weights=True)
    y_ref, w_ref = naive_attention(x, attn, allowed)
    assert np.allclose(w, w_ref, atol=1e-5)
    assert np.allclose(y, y_ref, atol=1e-4)


def test_output_shape():
    assert MultiHeadSelfAttention(D, H)(rand(B, T, D)).shape == (B, T, D)


# ---- 2. row-stochastic weights --------------------------------------------- #
@pytest.mark.parametrize("causal", [False, True])
def test_weights_row_stochastic_dense(causal):
    _, w = MultiHeadSelfAttention(D, H)(rand(B, T, D), causal=causal, need_weights=True)
    assert w.shape == (B, H, T, T)
    assert (w >= 0).all()
    assert np.allclose(w.sum(-1), 1.0, atol=1e-5)


def test_weights_row_stochastic_with_padding_mask():
    pad = np.ones((B, 1, 1, T), dtype=bool)
    pad[..., -5:] = False                                # last 5 keys are padding
    _, w = MultiHeadSelfAttention(D, H)(rand(B, T, D), mask=pad, need_weights=True)
    assert np.allclose(w.sum(-1), 1.0, atol=1e-5)
    assert (w[..., -5:] == 0).all()


def test_weights_row_stochastic_local():
    _, w = LocalWindowSelfAttention(D, H, window=3)(rand(B, T, D), need_weights=True)
    assert w.shape == (B, H, T, 7)
    assert (w >= 0).all()
    assert np.allclose(w.sum(-1), 1.0, atol=1e-5)


# ---- 3. causality ----------------------------------------------------------- #
def test_causal_weights_upper_triangle_is_zero():
    _, w = MultiHeadSelfAttention(D, H)(rand(B, T, D), causal=True, need_weights=True)
    assert (w[..., np.triu(np.ones((T, T), bool), k=1)] == 0).all()


def test_causal_no_future_leakage():
    """Changing tokens after position t must not change outputs at positions <= t."""
    attn = MultiHeadSelfAttention(D, H)
    x = rand(B, T, D)
    t = 10
    x2 = x.copy()
    x2[:, t + 1:] = rand(B, T - t - 1, D)                # perturb the future
    y, y2 = attn(x, causal=True), attn(x2, causal=True)
    assert np.allclose(y[:, :t + 1], y2[:, :t + 1], atol=1e-6)
    assert not np.allclose(y[:, t + 1:], y2[:, t + 1:], atol=1e-3)       # the future does change
    # sanity check of the test itself: WITHOUT the mask the past is affected
    assert not np.allclose(attn(x)[:, :t + 1], attn(x2)[:, :t + 1], atol=1e-3)


def test_without_mask_is_permutation_equivariant():
    attn = MultiHeadSelfAttention(D, H)
    x = rand(B, T, D)
    perm = rng.permutation(T)
    assert np.allclose(attn(x)[:, perm], attn(x[:, perm]), atol=1e-5)


# ---- 4. sparse attention == dense attention with a band mask ----------------- #
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("window", [1, 3, 8, 50])        # 50 > T: window covers everything
def test_local_matches_dense_with_band_mask(window, causal):
    dense = MultiHeadSelfAttention(D, H)
    local = LocalWindowSelfAttention(D, H, window=window, causal=causal)
    local.load_params_from(dense)
    x = rand(B, T, D)
    y_dense, w_dense = dense(x, mask=local_mask(T, window, causal), need_weights=True)
    y_local, w_local = local(x, need_weights=True)
    assert np.allclose(y_dense, y_local, atol=1e-5)
    assert np.allclose(w_dense, banded_to_dense(w_local, window), atol=1e-5)


@pytest.mark.parametrize("seq_len", [1, 7, 23, 25])      # not multiples of the window
def test_local_handles_lengths_not_divisible_by_window(seq_len):
    dense = MultiHeadSelfAttention(D, H)
    local = LocalWindowSelfAttention(D, H, window=4, causal=True)
    local.load_params_from(dense)
    x = rand(B, seq_len, D)
    y_dense = dense(x, mask=local_mask(seq_len, 4, causal=True))
    assert np.allclose(y_dense, local(x), atol=1e-5)
    assert np.isfinite(local(x)).all()


def test_local_causal_no_future_leakage():
    attn = LocalWindowSelfAttention(D, H, window=4, causal=True)
    x = rand(B, T, D)
    x2 = x.copy()
    x2[:, 15:] = rand(B, T - 15, D)
    assert np.allclose(attn(x)[:, :15], attn(x2)[:, :15], atol=1e-6)
