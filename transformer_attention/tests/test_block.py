import numpy as np

from mini_transformer import PreLNBlock, TransformerEncoder, LayerNorm, gelu

B, T, D, H, FF = 2, 16, 32, 4, 64
rng = np.random.default_rng(1)


def rand(*shape):
    return rng.standard_normal(shape).astype(np.float32)


def test_layernorm_zero_mean_unit_var():
    y = LayerNorm(D)(rand(B, T, D) * 5 + 3)
    assert np.allclose(y.mean(-1), 0, atol=1e-5) and np.allclose(y.var(-1), 1, atol=1e-3)


def test_gelu_basic_values():
    assert gelu(np.float32(0.0)) == 0.0
    assert abs(gelu(np.float32(10.0)) - 10.0) < 1e-4 and abs(gelu(np.float32(-10.0))) < 1e-4


def test_block_shape_and_weights():
    y, w = PreLNBlock(D, H, FF)(rand(B, T, D), causal=True, need_weights=True)
    assert y.shape == (B, T, D)
    assert np.allclose(w.sum(-1), 1.0, atol=1e-5)


def test_pre_ln_residual_path_is_identity_when_sublayers_output_zero():
    """Defining property of pre-LN: x + f(LN(x)). Zero the sub-layer outputs -> y == x."""
    blk = PreLNBlock(D, H, FF)
    for lin in (blk.attn.out_proj, blk.ff.fc2):
        lin.W[:] = 0
        lin.b[:] = 0
    x = rand(B, T, D) * 10                 # LN must not be applied to the residual stream itself
    assert np.allclose(blk(x), x, atol=1e-6)


def test_block_causality():
    blk = PreLNBlock(D, H, FF)
    x = rand(B, T, D)
    x2 = x.copy()
    x2[:, 9:] = rand(B, T - 9, D)
    assert np.allclose(blk(x, causal=True)[:, :9], blk(x2, causal=True)[:, :9], atol=1e-5)


def test_encoder_stack_causal_and_local():
    for kw in (dict(attention="dense"), dict(attention="local", window=3, local_causal=True)):
        enc = TransformerEncoder(3, D, H, FF, **kw)
        x = rand(B, T, D)
        x2 = x.copy()
        x2[:, 9:] = rand(B, T - 9, D)
        y, ws = enc(x, causal=True, need_weights=True)
        assert y.shape == (B, T, D) and len(ws) == 3 and np.isfinite(y).all()
        assert np.allclose(y[:, :9], enc(x2, causal=True)[:, :9], atol=1e-5)
